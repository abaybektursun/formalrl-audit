"""Machine verification for THM-D8: tests impl/d8_topk_distill_head.py against a dense binary64 oracle (explicit
student softmax and teacher bucket probabilities), complex-step derivatives, the precision fix (direct tail sums and
log Z_tail oracle vs subtraction forms in binary32), SRAM and the MAC / teacher-byte table.
Run:  OMP_NUM_THREADS=1 python -m pytest verify/test_thm_d8_topk_distill_head.py -q
"""
import json
import pathlib
import sys

import numpy as np
import pytest

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "impl"))
sys.path.insert(0, str(ROOT / "verify"))
import d8_topk_distill_head as D8  # noqa: E402
from float_formats import rn_1_8_7  # noqa: E402

BENCH = ROOT / "benchmarks" / "d8_topk_head"


def lse(a, axis=-1):
    m = np.max(a.real, axis=axis, keepdims=True)
    return (m + np.log(np.sum(np.exp(a - m), axis=axis, keepdims=True))).squeeze(axis)


def teacher(N, M, K, seed, tail_shift=0.0, scale=3.0):
    """Teacher logits; the tail is shifted down by tail_shift to control eps."""
    rng = np.random.default_rng(seed)
    y = rng.normal(0, scale, (N, M))
    I = np.argsort(-y, 1)[:, :K]
    mask = np.zeros((N, M), bool)
    np.put_along_axis(mask, I, True, 1)
    y = np.where(mask, y, y - tail_shift)
    yI = np.take_along_axis(y, I, 1)
    return y, I, yI, lse(y), lse(np.where(mask, -np.inf, y))


def oracle_loss(h, W, b, I, yI, logZq, logZtq, tau, weight=None):
    """Dense bucket KL(q || p) per row (complex-safe), mean over rows."""
    u = h @ W.T + b
    z = tau * np.tanh(u / tau) if tau is not None else u
    logp = z - lse(z)[:, None]
    N, M = z.shape
    mask = np.zeros((N, M), bool)
    np.put_along_axis(mask, I, True, 1)
    pI = np.take_along_axis(logp, I, 1)
    logpT = lse(np.where(mask, -np.inf, logp))
    logq = yI - logZq[:, None]
    logeps = logZtq - logZq
    eps = np.exp(logeps)
    kl = np.sum(np.exp(logq) * (logq - pI), 1) + np.where(eps.real > 0, eps * (np.where(eps.real > 0, logeps, 0) - logpT), 0)
    w = np.full(N, 1.0 / N) if weight is None else weight
    return np.sum(w * kl)


def problem(N, M, H, K, seed=0, tail_shift=0.0, close=None, rep=False):
    rng = np.random.default_rng(seed + 1)
    h, W, b = rng.normal(0, 1, (N, H)), rng.normal(0, 1 / np.sqrt(H), (M, H)), rng.normal(0, 0.3, M)
    y, I, yI, lZ, lZt = teacher(N, M, K, seed, tail_shift)
    if close is not None:                                 # teacher = student logits (+ small noise), tail shifted
        z = 30.0 * np.tanh((h @ W.T + b) / 30.0)
        y = z + close * rng.normal(0, 1, z.shape)
        I = np.argsort(-y, 1)[:, :K]
        mask = np.zeros(y.shape, bool)
        np.put_along_axis(mask, I, True, 1)
        y = np.where(mask, y, y - tail_shift)
        yI, lZ, lZt = np.take_along_axis(y, I, 1), lse(y), lse(np.where(mask, -np.inf, y))
    if rep:
        h, W, b = (rn_1_8_7(a).astype(np.float64) for a in (h, W, b))
    return h, W, b, I, yI, lZ, lZt


CASES = [(70, 1500, 24, 8, 30.0), (5, 300, 16, 1, 30.0), (64, 1024, 32, 32, None), (3, 2050, 8, 100, 10.0)]


@pytest.mark.parametrize("N,M,H,K,tau", CASES)
def test_forward_matches_dense_oracle(N, M, H, K, tau):
    h, W, b, I, yI, lZ, lZt = problem(N, M, H, K, seed=N + M)
    loss, *_ = D8.topk_kd(h, W, b, I, yI, lZ, lZt, tau)
    ref = oracle_loss(h, W, b, I, yI, lZ, lZt, tau)
    assert abs(loss - ref) < 1e-11 * max(1, abs(ref))


@pytest.mark.parametrize("N,M,H,K,tau", CASES)
def test_backward_matches_complex_step(N, M, H, K, tau):
    """dz_j = p_j - q_hat_j (student-shaped tail) through the softcap into h, W, b: vs complex-step < 1e-11."""
    h, W, b, I, yI, lZ, lZt = problem(N, M, H, K, seed=2 * N + M)
    _, gh, gW, gb, _ = D8.topk_kd(h, W, b, I, yI, lZ, lZt, tau)
    rng = np.random.default_rng(3)
    for name, g in (("h", gh), ("W", gW), ("b", gb)):
        args = dict(h=h, W=W, b=b)
        V = rng.normal(0, 1, args[name].shape)
        args[name] = args[name] + 1e-30j * V
        ref = float(np.imag(oracle_loss(args["h"], args["W"], args["b"], I, yI, lZ, lZt, tau)) / 1e-30)
        assert abs(float(np.sum(g * V)) - ref) <= 1e-11 * max(1, abs(ref)), name


def test_input_validation_and_full_vocabulary_topk():
    h, W, b, I, yI, lZ, lZt = problem(4, 50, 8, 5)
    bad = I.copy(); bad[0, 1] = bad[0, 0]
    with pytest.raises(ValueError):
        D8.topk_kd(h, W, b, bad, yI, lZ, lZt)
    bad = I.copy(); bad[1, 0] = 50
    with pytest.raises(ValueError):
        D8.topk_kd(h, W, b, bad, yI, lZ, lZt)
    h, W, b, I, yI, lZ, lZt = problem(3, 20, 8, 20)                  # K = M: empty tail, eps = 0, s_T = 0
    loss, gh, gW, gb, rows = D8.topk_kd(h, W, b, I, yI, lZ, np.full(3, -np.inf))
    ref = oracle_loss(h, W, b, I, yI, lZ, np.full(3, -np.inf) + 0 * lZ, 30.0) if False else None
    p = np.exp(30 * np.tanh((h @ W.T + b) / 30) - lse(30 * np.tanh((h @ W.T + b) / 30))[:, None])
    q = np.zeros_like(p); np.put_along_axis(q, I, np.exp(yI - lZ[:, None]), 1)
    assert abs(loss - np.mean(np.sum(q * np.log(q / p), 1))) < 1e-12
    assert all(np.all(np.isfinite(a)) for a in (gh, gW, gb))


def naive_bucket_kl_f32(z, I, yI, logZq):
    """Subtraction forms in binary32: eps = 1 - sum_I q_i, p_T = 1 - sum_I p_i (what common implementations do)."""
    z = z.astype(np.float32)
    m = z.max(1, keepdims=True)
    s = np.exp(z - m).sum(1, keepdims=True, dtype=np.float32)
    logp = (z - m - np.log(s)).astype(np.float32)
    pI = np.exp(np.take_along_axis(logp, I, 1))
    q = np.exp((yI - logZq[:, None]).astype(np.float32))
    eps = np.float32(1) - q.sum(1, dtype=np.float32)
    pT = np.float32(1) - pI.sum(1, dtype=np.float32)
    with np.errstate(all="ignore"):
        kl = np.sum(q * (np.log(q) - np.log(pI)), 1) + eps * (np.log(eps) - np.log(pT))
    return float(np.mean(kl))


@pytest.mark.parametrize("shift", [0.0, 2.0, 12.0, 20.0])
def test_precision_direct_tail_vs_subtraction_binary32(shift):
    """Same binary32 logits (representable h, W, b, H = 16: the logit GEMM is exact up to binary32 accumulation): the
    module's direct tail sum + log Z_tail oracle keeps the loss relative error at the binary32 level for every tail
    mass, while the subtraction forms lose all digits once eps is tiny (shift 20: eps ~ 1e-7 and below)."""
    h, W, b, I, yI, lZ, lZt = problem(32, 4000, 16, 32, seed=5, tail_shift=shift, close=0.05, rep=True)
    ref = oracle_loss(h, W, b, I, yI, lZ, lZt, 30.0)
    got, *_ = D8.topk_kd(h, W, b, I, yI, lZ, lZt, 30.0, prec="bf16")
    z32 = (30.0 * np.tanh((h @ W.T + b) / 30.0)).astype(np.float32)
    naive = naive_bucket_kl_f32(z32, I, yI, lZ)
    eps = float(np.mean(np.exp(lZt - lZ)))
    err_d, err_n = abs(got - ref) / abs(ref), abs(naive - ref) / abs(ref)
    assert err_d < 2e-4, (shift, eps, err_d)
    if shift == 0.0:                                     # student close to teacher (KL ~ 1e-4): phi form 30x better
        assert err_d < err_n / 10, (err_d, err_n)
    if shift >= 20:
        assert err_n > 100 * err_d or not np.isfinite(naive), (eps, err_n, err_d)


def test_sram_and_cost_table():
    assert [D8.row_tile(K) for K in (32, 64, 128)] == [64, 32, 32]
    for K in (32, 64, 128):
        sb = D8.sram_bytes(K, D8.row_tile(K))
        assert sb["fwd"] <= sb["limit"] and sb["bwd"] <= sb["limit"], (K, sb)
    assert D8.sram_bytes(128, 64)["bwd"] > D8.SRAM_LIMIT                    # 64 rows would not fit at K = 128
    rows = []
    for N in (1024, 2048, 4096, 8192, 16384, 32768):
        for M in (131072, 262144):
            c = D8.cost(N, M, 4096, 64)
            c.update(N=N, M=M, teacher_ratio=c["teacher_dense_bytes"] / c["teacher_oracle_bytes"])
            rows.append(c)
    BENCH.mkdir(parents=True, exist_ok=True)
    (BENCH / "thm_d8_cost.json").write_text(json.dumps(rows, indent=1))
    for r in rows:
        assert r["staged"] and r["macs"] == r["N"] * r["M"] * 4096 * 3      # D7 staged count: logits, h-bar, W-bar
        assert r["teacher_ratio"] > 500


def test_precision_student_tail_tiny():
    """Student puts almost all mass on K tokens (biases +20 / -20: student tail mass ~1e-14), teacher close to the student.
    1 - sum_I p_i rounds to 0 in binary32 (log -> -inf); the directly accumulated tail sum s_T keeps the loss exact to
    the binary32 level."""
    rng = np.random.default_rng(11)
    N, M, H, K = 16, 3000, 16, 32
    h = rn_1_8_7(rng.normal(0, 1, (N, H))).astype(np.float64)
    W = rn_1_8_7(rng.normal(0, 0.05, (M, H))).astype(np.float64)
    S = rng.choice(M, K, replace=False)
    b = np.full(M, -20.0); b[S] = 20.0
    z = 30.0 * np.tanh((h @ W.T + b) / 30.0)
    y = z + 0.05 * rng.normal(0, 1, z.shape)
    I = np.argsort(-y, 1)[:, :K]
    mask = np.zeros(y.shape, bool); np.put_along_axis(mask, I, True, 1)
    yI, lZ, lZt = np.take_along_axis(y, I, 1), lse(y), lse(np.where(mask, -np.inf, y))
    ref = oracle_loss(h, W, b, I, yI, lZ, lZt, 30.0)
    got, gh, gW, gb, rows = D8.topk_kd(h, W, b, I, yI, lZ, lZt, 30.0, prec="bf16")
    assert np.max(np.exp(rows["logpT"])) < 1e-10                          # the student tail really is tiny
    assert abs(got - ref) / abs(ref) < 1e-4, (got, ref)
    naive = naive_bucket_kl_f32(z.astype(np.float32), I, yI, lZ)
    assert not np.isfinite(naive) or abs(naive - ref) / abs(ref) > 1e-2


@pytest.mark.parametrize("eta,tail,tol", [(1e-6, 6.0, 1e-2), (1e-6, 12.0, 1e-4), (1e-4, 6.0, 2e-4), (1e-2, 12.0, 2e-6),
                                          (0.0, 0.0, None)])
def test_centred_form_near_the_teacher(eta, tail, tol):
    """Student within eta of the teacher (logit gap 1e-6): the gradient dz = p - q_hat is tiny and the per-cell relative
    error of a form built from log P_c - log Q_c with separately computed log-partitions is O(1) (literature scout's
    measurement; 'softmax cancellation'). The centred bucket form (logit differences centred under Q) keeps the top-K
    gradient relative error small and gives dz ~ 0 when student == teacher. One row, no softcap, representable logits
    (z is exact in binary32), oracle scalars rounded to binary32; reference: binary64 on the same wire values.
    Floor: delta_T carries ~ulp(|log Z_tail|) absolute error (binary32 wire value and student tail log-sum), entering t_i
    through mu with weight eps; near the teacher with a large tail (eps ~ 7e-3, eta = 1e-6) this gives ~1e-3."""
    rng = np.random.default_rng(int(1e6 * eta) + int(tail))
    M, K = 4096, 32
    u = rn_1_8_7(rng.normal(0, 2.0, M)).astype(np.float64)
    order = np.argsort(-u)
    I = order[:K][None, :]
    mask = np.zeros(M, bool); mask[I[0]] = True
    u = rn_1_8_7(np.where(mask, u, u - tail)).astype(np.float64)         # small tail for student AND teacher
    y = u + eta * rng.normal(0, 1, M)                                    # teacher = student + eta everywhere
    yI32 = y[I].astype(np.float32).astype(np.float64)
    lZ32 = np.array([lse(y)], np.float32).astype(np.float64)
    lZt32 = np.array([lse(np.where(mask, -np.inf, y))], np.float32).astype(np.float64)
    h, W = np.ones((1, 4)), np.zeros((M, 4))
    _, _, _, gb, _ = D8.topk_kd(h, W, u, I, yI32, lZ32, lZt32, tau=None, prec="bf16")
    p = np.exp(u - lse(u))
    pT = p[~mask].sum()
    eps = np.exp(lZt32[0] - lZ32[0])
    q_hat = np.where(mask, 0.0, eps * p / pT)
    q_hat[I[0]] = np.exp(yI32[0] - lZ32[0])
    S_Q = q_hat[I[0]].sum() + eps                                        # wire Q sums to 1 only up to rounding
    ref = S_Q * p - q_hat                                                # exact cotangent of sum_c Q_c phi(t_c)
    errI = np.linalg.norm(gb[I[0]] - ref[I[0]]) / np.linalg.norm(ref[I[0]])   # relative L2 over the top-K cells
    if eta > 0:                                       # 20-seed max (centred / uncentred median): THM-D8 §4 table
        assert errI < tol, (eta, tail, errI)
    else:
        assert np.max(np.abs(gb[I[0]])) < 1e-6 * np.max(p)                # student == teacher on the top-K: dz ~ 0



def test_empty_teacher_tail_is_the_true_bucket_kl():
    """eps = 0 (log Z_tail^q = -inf, K < M): the loss is the bucket KL with Q_T = 0 — the student tail still normalises P
    (not the renormalised top-K loss KL + log(1 - p_T)); value and gradients vs the dense oracle / complex-step."""
    h, W, b, I, yI, lZ, _ = problem(3, 37, 8, 4, seed=4)
    lZ = lse(np.take_along_axis(np.zeros((3, 37)), I, 1) + yI)          # teacher mass only on I
    lZt = np.full(3, -np.inf)
    loss, gh, gW, gb, _ = D8.topk_kd(h, W, b, I, yI, lZ, lZt, 30.0)
    ref = oracle_loss(h, W, b, I, yI, lZ, lZt, 30.0)
    assert abs(loss - ref) < 1e-11 * max(1, abs(ref))
    rng = np.random.default_rng(0)
    for name, g in (("h", gh), ("W", gW), ("b", gb)):
        args = dict(h=h, W=W, b=b)
        V = rng.normal(0, 1, args[name].shape)
        args[name] = args[name] + 1e-30j * V
        r = float(np.imag(oracle_loss(args["h"], args["W"], args["b"], I, yI, lZ, lZt, 30.0)) / 1e-30)
        assert abs(float(np.sum(g * V)) - r) <= 1e-11 * max(1, abs(r)), name


def _exact_row(z, I, yI, lZ, lZt):
    """Bucket KL of one row (binary64, 0 log 0 := 0, Q_c = 0 cells contribute P_c) and its gradient S_Q p - qhat."""
    M = z.size
    logp = z - lse(z)
    mask = np.zeros(M, bool); mask[I] = True
    p = np.exp(logp)
    logQ = np.append(np.asarray(yI, float) - lZ, lZt - lZ)
    logP = np.append(logp[I], lse(np.where(mask, -np.inf, logp)) if not mask.all() else -np.inf)
    Q = np.exp(logQ)
    with np.errstate(invalid="ignore", divide="ignore"):
        kl = np.sum(np.where(Q > 0, Q * (logQ - logP) + np.exp(logP) - Q, np.exp(logP)))
    qhat = np.zeros(M)
    qhat[I] = Q[:-1]
    if Q[-1] > 0:
        qhat[~mask] = Q[-1] * p[~mask] / p[~mask].sum()
    return kl, Q.sum() * p - qhat


def _one_row(u, I, yI, lZ, lZt, tau, prec):
    M = u.size
    loss, _, _, gb, _ = D8.topk_kd(np.ones((1, 1)), u.reshape(M, 1), np.zeros(M), np.array([I]), np.array([yI], float),
                                   np.array([lZ], float), np.array([lZt], float), tau=tau, prec=prec)
    return loss, gb


@pytest.mark.parametrize("prec", ["fp64", "bf16"])
def test_adversarial_rows(prec):
    """Counterexample-hunter rows (each broke an earlier version): (a) eps = 0 with student tail mass; (b) tau = 30
    student flipped against the teacher (centred exponents > 88.7: must fall back, not overflow); (c) a -inf teacher logit
    on I (its cell contributes P_c, cotangent S_Q p_c); (d) student tail 110 below its max with tau = None (binary32
    underflow of a shared-max tail sum); (e) wire Q with S_Q = 1 + 1e-3 (exact cotangent S_Q p - qhat)."""
    rng = np.random.default_rng(1)
    M, cases = 100, []
    u = rn_1_8_7(rng.normal(0, 2, M)).astype(float)
    I = list(np.argsort(-u)[:4]); yI = list(u[I] + rng.normal(0, .3, 4))
    cases.append(("eps=0", u, I, yI, lse(np.array(yI)), -np.inf, None))
    u = np.full(M, 10.0); u[0], u[1] = -120.0, 120.0
    lZt = -25.0 + np.log(M - 2)
    cases.append(("flipped", u, [0, 1], [29.0, -20.0], np.logaddexp(lse(np.array([29.0, -20.0])), lZt), lZt, 30.0))
    u = rn_1_8_7(rng.normal(0, 2, M)).astype(float)
    cases.append(("-inf y", u, [3, 7, 9], [2.0, 1.0, -np.inf], np.logaddexp(lse(np.array([2.0, 1.0])), 0.5), 0.5, None))
    u = np.full(M, -110.0); u[:4] = 0.0
    yI = [0.5, 0.2, -0.1, -0.3]; lZt = 0.0 + np.log(M - 4)
    cases.append(("tail underflow", u, [0, 1, 2, 3], yI, np.logaddexp(lse(np.array(yI)), lZt), lZt, None))
    u = rn_1_8_7(rng.normal(0, 2, M)).astype(float)
    I = list(np.argsort(-u)[:8]); yI = list(u[I] + rng.normal(0, .1, 8)); lZt = lse(np.delete(u, I)) + 0.05
    cases.append(("S_Q != 1", u, I, yI, np.logaddexp(lse(np.array(yI)), lZt) - 1e-3, lZt, None))
    for tag, u, I, yI, lZ, lZt, tau in cases:
        ur = rn_1_8_7(u).astype(float) if prec == "bf16" else u              # the bf16 engine casts the logit operands
        z = 30.0 * np.tanh(ur / 30.0) if tau else ur
        kl, gz = _exact_row(z, np.array(I), yI, lZ, lZt)
        dref = gz * ((1 - np.tanh(ur / 30.0) ** 2) if tau else 1)
        loss, gb = _one_row(u, I, yI, lZ, lZt, tau, prec)
        assert np.isfinite(loss) and np.all(np.isfinite(gb)), (tag, prec, loss)
        tol_l, tol_g = (1e-11, 1e-11) if prec == "fp64" else (1e-2, 1e-2)      # bf16: (1,8,7) cast of du (§4)
        assert abs(loss - kl) <= tol_l * max(1.0, abs(kl)), (tag, prec, loss, kl)
        assert np.max(np.abs(gb - dref)) <= tol_g * max(np.max(np.abs(dref)), 1e-300), (tag, prec)


def test_inactive_rows_staging_and_d7_mac_parity():
    """Weight-0 rows (NaN hidden state) and I = -1 rows are skipped; staged and recomputed backward are bitwise equal;
    MACs equal the D7 CE head's guarded count at every production N (no x4/3 recompute)."""
    import d7_fused_head_kernels as D7
    h, W, b, I, yI, lZ, lZt = problem(5, 61, 8, 4, seed=7)
    h2, I2 = h.copy(), I.copy()
    h2[1] = np.nan; I2[3] = -1
    wt = np.array([0.3, 0.0, 0.2, 0.1, 0.4])
    out = D8.topk_kd(h2, W, b, I2, yI, lZ, lZt, 30.0, weight=wt)
    keep = np.array([0, 2, 4])
    ref = D8.topk_kd(h[keep], W, b, I[keep], yI[keep], lZ[keep], lZt[keep], 30.0, weight=wt[keep])
    assert abs(out[0] - ref[0]) < 1e-14 and np.allclose(out[2], ref[2], rtol=0, atol=1e-14)
    assert np.all(np.isfinite(out[1][keep])) and np.all(out[1][[1, 3]] == 0)
    for prec in ("fp64", "bf16"):
        a = D8.topk_kd(h, W, b, I, yI, lZ, lZt, 30.0, prec=prec, stage=True)
        r = D8.topk_kd(h, W, b, I, yI, lZ, lZt, 30.0, prec=prec, stage=False)
        assert all(np.array_equal(x, y) for x, y in zip(a[1:4], r[1:4])) and a[0] == r[0]
    for N in (1024, 2048, 4096, 8192, 16384, 32768):
        for M in (131072, 262144):
            assert D8.cost(N, M, 4096, 64)["macs"] * 2 == D7.plan(N, M, 4096)["flops"]
    with pytest.raises(ValueError):
        D8.row_tile(640)
