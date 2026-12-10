"""Machine verification for THM-D9: impl/d9_clipped_tail_head.py against an independent dense binary64 oracle (full
softmax, exact water-filling for q = clip(lam p_tail, l, c) by bisection + linear solve on the frozen pattern + KKT check),
complex-step derivatives through lam(z), bitwise parity with impl/d8 where the cap does not bind, the certificate /
Newton paths, adversarial rows, the gradient-error benefit vs the unclipped tail, SRAM and cost.
Run:  OMP_NUM_THREADS=1 python -m pytest verify/test_thm_d9_clipped_tail_head.py -q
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
import d9_clipped_tail_head as D9  # noqa: E402
from float_formats import rn_1_8_7  # noqa: E402

BENCH = ROOT / "benchmarks" / "d9_clipped_tail"


def lse(a, axis=-1):
    m = np.max(a.real, axis=axis, keepdims=True)
    return (m + np.log(np.sum(np.exp(a - m), axis=axis, keepdims=True))).squeeze(axis)


def waterfill(p, c, l, eps):
    """Exact clip(lam p, l, c) with sum = eps (real p). Returns lam, capped mask, floored mask."""
    lo, hi = -800.0, 800.0
    G = lambda L: np.sum(np.clip(np.exp(L) * p, l, c))
    for _ in range(3000):
        mid = 0.5 * (lo + hi)
        lo, hi = (mid, hi) if G(mid) <= eps else (lo, mid)
        if hi - lo < 1e-13:
            break
    for L in (lo, hi):                                            # exact linear solve on the pattern at L
        lam = np.exp(L)
        cap, flo = lam * p >= c, (lam * p <= l) & (lam * p < c)
        free = ~cap & ~flo
        if free.any():
            lam2 = (eps - cap.sum() * c - flo.sum() * l) / p[free].sum()
            if np.array_equal(lam2 * p >= c, cap) and np.array_equal((lam2 * p <= l) & (lam2 * p < c), flo):
                return lam2, cap, flo
    return np.exp(hi), cap, flo


def oracle_rows(z, I, yI, lZ, lZt, tau_q, patterns=None):
    """Per-row clipped-tail loss sum_c Q_c phi(t_c) (complex-safe in z with the pattern frozen); returns losses, patterns."""
    N, M = z.shape
    out, pats = [], []
    for r in range(N):
        logp = z[r] - lse(z[r])
        mask = np.zeros(M, bool); mask[I[r]] = True
        fin = np.isfinite(yI[r])
        c = np.exp(np.min(yI[r][fin]) - lZ[r])
        l = 0.0 if tau_q is None else np.exp(-tau_q - lZ[r])
        eps = np.exp(lZt[r] - lZ[r])
        p_t = np.exp(logp[~mask])
        if patterns is None:
            lam, cap, flo = waterfill(p_t.real, c, l, eps)
        else:
            cap, flo = patterns[r]
        free = ~cap & ~flo
        lam = (eps - cap.sum() * c - flo.sum() * l) / np.sum(p_t[free]) if free.any() else 1.0
        q_t = np.where(cap, c, np.where(flo, l, lam * p_t))
        Qi = np.exp(yI[r] - lZ[r])
        phi = lambda Q, lp: np.where(Q.real > 0, np.exp(lp) - Q - Q * (lp - np.log(np.where(Q.real > 0, Q, 1))), np.exp(lp))
        out.append(np.sum(phi(Qi, logp[I[r]])) + np.sum(phi(q_t, logp[~mask]) if eps > 0 else np.exp(logp[~mask])))
        pats.append((cap, flo))
    return np.array(out), pats


def student(h, W, b, tau):
    u = h @ W.T + b
    return tau * np.tanh(u / tau) if tau is not None else u


def problem(N, M, H, K, seed=0, noise=1.5, scale=3.0, tail_shift=0.0, rep=False, tau_q=None):
    """Teacher y ~ N(0, scale) (softcapped at tau_q if given) with its top-K; student logits h W^T + b independent."""
    rng = np.random.default_rng(seed)
    y = rng.normal(0, scale, (N, M))
    y = y if tau_q is None else tau_q * np.tanh(y / tau_q)
    I = np.argsort(-y, 1)[:, :K]
    mask = np.zeros((N, M), bool); np.put_along_axis(mask, I, True, 1)
    y = np.where(mask, y, y - tail_shift)
    h = rng.normal(0, 1, (N, H))
    W = rng.normal(0, 1 / np.sqrt(H), (M, H))
    if rep:
        h, W = rn_1_8_7(h).astype(np.float64), rn_1_8_7(W).astype(np.float64)
    b = rng.normal(0, noise, M)
    yI = np.take_along_axis(y, I, 1)
    return h, W, b, I, yI, lse(y), lse(np.where(mask, -np.inf, y)), y


def oracle_loss(h, W, b, I, yI, lZ, lZt, tau, tau_q=None, patterns=None):
    z = student(h, W, b, tau)
    out, pats = oracle_rows(z, I, yI, lZ, lZt, tau_q, patterns)
    return np.mean(out), pats


@pytest.mark.parametrize("N,M,H,K,tau,tau_q,mc,noise", [(5, 300, 8, 4, 30.0, None, None, 1.5),
                                                        (7, 517, 12, 16, None, None, None, 1.5),
                                                        (4, 300, 8, 8, 30.0, None, 2, 1.5),
                                                        (3, 257, 8, 4, 30.0, 2.0, None, 4.0)])
def test_forward_and_gradients_match_dense_oracle(N, M, H, K, tau, tau_q, mc, noise):
    """Certified rows (mc large), Newton rows (mc = 2 forces the fallback), floors (tau_q = 6): loss vs the dense
    water-filling oracle < 1e-11, and h, W, b gradients vs complex-step of the oracle with the clip pattern frozen."""
    h, W, b, I, yI, lZ, lZt, _ = problem(N, M, H, K, seed=N + M, noise=noise, tau_q=tau_q)
    loss, gh, gW, gb, rows = D9.clipped_kd(h, W, b, I, yI, lZ, lZt, tau, tau_q=tau_q, mc=mc)
    ref, pats = oracle_loss(h, W, b, I, yI, lZ, lZt, tau, tau_q)
    assert rows["clipped"].any() and sum(int(p[0].sum()) for p in pats) > 0
    if mc == 2:
        assert not rows["certified"][rows["clipped"]].any() and rows["passes"] >= 1
    if tau_q is not None:                                               # floors bind -> no certificate, Newton rows
        assert sum(int(p[1].sum()) for p in pats) > 0 and rows["passes"] >= 1
    assert abs(loss - ref) < 1e-11 * max(1, abs(ref)), (loss, ref)
    rng = np.random.default_rng(0)
    for name, g in (("h", gh), ("W", gW), ("b", gb)):
        args = dict(h=h, W=W, b=b)
        V = rng.normal(0, 1, args[name].shape)
        args[name] = args[name] + 1e-30j * V
        r = float(np.imag(oracle_loss(args["h"], args["W"], args["b"], I, yI, lZ, lZt, tau, tau_q, pats)[0]) / 1e-30)
        assert abs(float(np.sum(g * V)) - r) <= 1e-11 * max(1, abs(r)), (name, float(np.sum(g * V)), r)


@pytest.mark.parametrize("prec", ["fp64", "bf16"])
def test_bitwise_equal_to_d8_when_the_cap_does_not_bind(prec):
    """Teacher tail far below the head (tail shift 8) and a close student: no row clips; loss and every gradient are
    bitwise those of impl/d8 (same pass-1 arithmetic, same row tiles, same pass-2 expressions)."""
    rng = np.random.default_rng(3)
    N, M, H, K = 9, 700, 16, 32
    h = rn_1_8_7(rng.normal(0, 1, (N, H))).astype(np.float64)
    W = rn_1_8_7(rng.normal(0, 0.25, (M, H))).astype(np.float64)
    b = np.zeros(M)
    z = student(h, W, b, 30.0)
    I = np.argsort(-z, 1)[:, :K]
    mask = np.zeros((N, M), bool); np.put_along_axis(mask, I, True, 1)
    y = z + 0.01 * rng.normal(0, 1, z.shape)
    y = np.where(mask, y, y - 0.5)
    yI = np.take_along_axis(y, I, 1)
    a = D9.clipped_kd(h, W, b, I, yI, lse(y), lse(np.where(mask, -np.inf, y)), 30.0, prec=prec)
    r = D8.topk_kd(h, W, b, I, yI, lse(y), lse(np.where(mask, -np.inf, y)), 30.0, prec=prec)
    assert not a[4]["clipped"].any()
    assert a[0] == r[0] and all(np.array_equal(x, y_) for x, y_ in zip(a[1:4], r[1:4]))


def test_certificate_rate_and_newton_exactness():
    """Production-like ratio (M = 4096, K = 32, student noise 1.5): every clipped row is certified with the default mc;
    with mc = 4 the uncertified rows go to Newton and the result is unchanged (same loss to 1e-12, same log lam)."""
    h, W, b, I, yI, lZ, lZt, _ = problem(12, 4096, 16, 32, seed=21)
    a = D9.clipped_kd(h, W, b, I, yI, lZ, lZt, 30.0)
    f = D9.clipped_kd(h, W, b, I, yI, lZ, lZt, 30.0, mc=4)
    cl = a[4]["clipped"]
    assert cl.sum() >= 6 and a[4]["certified"][cl].all()
    assert not f[4]["certified"][cl].all() and f[4]["passes"] >= 1
    assert abs(a[0] - f[0]) <= 1e-12 * abs(a[0])
    assert np.max(np.abs(a[4]["loglam"][cl] - f[4]["loglam"][cl])) < 1e-12
    for x, y_ in zip(a[1:4], f[1:4]):
        assert np.max(np.abs(x - y_)) <= 1e-13 * max(1.0, np.max(np.abs(y_)))


def test_adversarial_rows():
    """Ties at the cap boundary (integer logits), all tail tokens capped (n c <= eps), a -inf teacher logit (cap from the
    finite ones), eps = 0, inactive rows: finite, = oracle."""
    M, K = 60, 4
    rng = np.random.default_rng(5)
    u = np.round(rng.normal(0, 2, (4, M)))                                # many exact ties
    I = np.argsort(-u, 1)[:, :K]
    yI = np.take_along_axis(u, I, 1) + 0.3
    lZt = lse(np.where(np.isin(np.arange(M)[None, :], I), -np.inf, u)) + np.array([0.0, 2.5, 0.5, 0.0])
    lZt[3] = -np.inf                                                      # eps = 0
    lZ = np.logaddexp(lse(yI), lZt)
    h, W = np.eye(4), np.zeros((M, 4))
    loss, gh, gW, gb, rows = D9.clipped_kd(np.eye(4), u.T.copy(), np.zeros(M), I, yI, lZ, lZt, None)
    ref, _ = oracle_loss(np.eye(4), u.T.copy(), np.zeros(M), I, yI, lZ, lZt, None)
    assert np.isfinite(loss) and np.all(np.isfinite(gW)) and abs(loss - ref) < 1e-11 * max(1, abs(ref))
    I2 = I.copy(); I2[2] = -1
    h2 = np.eye(4); h2[2] = np.nan
    l2 = D9.clipped_kd(h2, u.T.copy(), np.zeros(M), I2, yI, lZ, lZt, None)
    assert np.isfinite(l2[0]) and np.all(np.isfinite(l2[2]))


def test_sram_and_cost():
    for K in (32, 64, 128):
        BT, mc = D9.mc_for(K)
        sb = D9.sram_bytes(K, BT, mc)
        assert sb["fwd"] <= sb["limit"] and sb["bwd"] <= sb["limit"]
        assert BT == D8.row_tile(K) and mc == (64 if K == 32 else 128)
    for K in (59, 60, 250, 251):                         # D8's tile within 1 KiB of the limit: next smaller tile
        BT, mc = D9.mc_for(K)
        assert BT < D8.row_tile(K) and max(D9.sram_bytes(K, BT, mc)[k] for k in ("fwd", "bwd")) <= D8.SRAM_LIMIT
    rows = []
    for N in (1024, 2048, 4096, 8192, 16384, 32768):
        c = D9.cost(N, 262144, 4096, 64)
        assert c["extra_macs"] == 0 and c["macs"] == D8.cost(N, 262144, 4096, 64)["macs"]
        c.update(N=N, M=262144)
        rows.append(c)
    BENCH.mkdir(parents=True, exist_ok=True)
    (BENCH / "thm_d9_cost.json").write_text(json.dumps(rows, indent=1))


def test_degenerate_and_tiny_tail_rows():
    """K = M - 1 and mc = 1 (no candidate pattern: Newton / D8 route), and degenerate teachers whose consistent tail is a
    single point (flat tail tied with y_K: every tail token capped, eps = n c) solved in closed form with 0 passes."""
    rng = np.random.default_rng(7)
    M = 50
    u = rng.normal(0, 2, (2, M))
    for K, mc in ((M - 1, None), (8, 1)):
        y = rng.normal(0, 2, (2, M))
        I = np.argsort(-y, 1)[:, :K]
        mask = np.zeros((2, M), bool); np.put_along_axis(mask, I, True, 1)
        yI, lZ, lZt = np.take_along_axis(y, I, 1), lse(y), lse(np.where(mask, -np.inf, y))
        loss = D9.clipped_kd(np.eye(2), u.T.copy(), np.zeros(M), I, yI, lZ, lZt, None, mc=mc)[0]
        assert abs(loss - oracle_loss(np.eye(2), u.T.copy(), np.zeros(M), I, yI, lZ, lZt, None)[0]) < 1e-11
    y = np.where(np.arange(M) < 4, np.array([3.0, 2.0, 1.5, 1.0])[np.minimum(np.arange(M), 3)], 1.0)[None, :].repeat(2, 0)
    I = np.tile(np.arange(4), (2, 1))
    yI, lZ, lZt = y[:, :4], lse(y), lse(y[:, 4:])
    loss, _, gW, _, rows = D9.clipped_kd(np.eye(2), u.T.copy(), np.zeros(M), I, yI, lZ, lZt, None)
    ref, pats = oracle_loss(np.eye(2), u.T.copy(), np.zeros(M), I, yI, lZ, lZt, None)
    assert rows["clipped"].all() and rows["passes"] <= 1 and abs(loss - ref) < 1e-11
    V = np.random.default_rng(1).normal(0, 1, (M, 2))                 # degenerate rows: pass-2 thresholds set too
    r = float(np.imag(oracle_loss(np.eye(2), u.T + 1e-30j * V, np.zeros(M), I, yI, lZ, lZt, None, patterns=pats)[0]) / 1e-30)
    assert abs(float(np.sum(gW * V)) - r) <= 1e-11 * max(1, abs(r))


def test_low_mantissa_engine():
    """(1,8,7) operands / binary32 statistics on a cap-binding production-like row tile: same clip decisions as binary64
    on the same rounded operands, loss within 1e-5 relative, gradients at the (1,8,7) cast level of du (as D8)."""
    h, W, b, I, yI, lZ, lZt, _ = problem(16, 3000, 16, 32, seed=11, rep=True)
    b = rn_1_8_7(b).astype(np.float64)
    a = D9.clipped_kd(h, W, b, I, yI, lZ, lZt, 30.0, prec="bf16")
    r = D9.clipped_kd(h, W, b, I, yI, lZ, lZt, 30.0, prec="fp64")
    assert np.array_equal(a[4]["clipped"], r[4]["clipped"]) and a[4]["clipped"].sum() >= 8
    assert abs(a[0] - r[0]) < 1e-5 * abs(r[0])
    for x, y_ in zip(a[1:4], r[1:4]):
        assert np.linalg.norm(x - y_) <= 8e-3 * np.linalg.norm(y_)


def _family(M, n, seed, teacher, student):
    """THEO-W4 production-like rows at small M (THEO-D2 families): teacher logits (softcapped at tau_q) and student logits."""
    rng = np.random.default_rng(seed)
    Y, U = np.empty((n, M)), np.empty((n, M))
    tau_q = {"zipf": None, "s10_mid": 10.0}.get(teacher, 30.0)
    for r in range(n):
        if teacher == "zipf":
            t = -1.1 * np.log(rng.permutation(M) + 1.0)
        else:
            s, frac = {"llm_mid": (2.0, 0.995), "llm_high": (1.2, 0.9), "s10_mid": (2.0, 0.995)}[teacher]
            t = 2.0 * rng.standard_normal(M)
            idx = rng.choice(M, M // 64, replace=False)
            head = -s * np.log(np.arange(1, M // 64 + 1)) + 0.3 * rng.standard_normal(M // 64)
            t[idx] = lse(t) + np.log(frac / (1 - frac)) - lse(head) + head
        U[r] = float(student[4:]) * t + 0.3 * rng.standard_normal(M) if student.startswith("temp") \
            else t + float(student[3:]) * rng.standard_normal(M)
        Y[r] = t if tau_q is None else tau_q * np.tanh(t / tau_q)
    return Y, U, tau_q


@pytest.mark.parametrize("teacher,student,binding", [("llm_high", "iid1.5", True), ("zipf", "iid1.5", True),
                                                     ("zipf", "temp1.25", True), ("llm_mid", "temp0.8", False),
                                                     ("s10_mid", "iid1.5", False)])
def test_gradient_error_vs_true_teacher(teacher, student, binding):
    """THEO-W4 metric: logit-gradient error e = dz - (p - q) against the TRUE teacher q. Clipped (D9) vs unclipped (D8)
    tail, per row: l1 never higher (theorem: clip is closer in l1 to every consistent teacher tail), l2 at most 0.5 %
    higher; rows where nothing clips are bitwise D8; on cap-binding families median and pooled l2 ratio <= 0.80
    (> 20 % lower; THEO-W4 measured 0.46-0.72 at this seed, 300/300 seeds pass)."""
    M, K, n = 16384, 64, 8
    Y, U, tau_q = _family(M, n, 20261203 + sum(map(ord, teacher + student)), teacher, student)
    I = np.argsort(-Y, 1, kind="stable")[:, :K]
    mask = np.zeros(Y.shape, bool); np.put_along_axis(mask, I, True, 1)
    yI, lZ, lZt = np.take_along_axis(Y, I, 1), lse(Y), lse(np.where(mask, -np.inf, Y))
    args = (np.eye(n), np.ascontiguousarray(U.T), np.zeros(M), I, yI, lZ, lZt, None)
    dz8 = D8.topk_kd(*args, weight=np.ones(n))[2].T
    o9 = D9.clipped_kd(*args, tau_q=tau_q, weight=np.ones(n))
    dz9 = o9[2].T
    g = np.exp(U - lse(U)[:, None]) - np.exp(Y - lZ[:, None])
    e8, e9 = dz8 - g, dz9 - g
    r1 = np.abs(e9).sum(1) / np.abs(e8).sum(1)
    E2_8, E2_9 = np.sqrt((e8 ** 2).sum(1)), np.sqrt((e9 ** 2).sum(1))
    r2 = E2_9 / E2_8
    cl = o9[4]["clipped"]
    assert np.all(r1 <= 1 + 1e-9) and np.all(r2 <= 1.005)
    assert all(np.array_equal(dz9[r], dz8[r]) for r in np.flatnonzero(~cl))
    if binding:
        assert cl.all()
        assert np.median(r2) <= 0.80 and np.sqrt(np.sum(E2_9 ** 2) / np.sum(E2_8 ** 2)) <= 0.80, (np.median(r2),)


@pytest.mark.parametrize("eta,tol", [(1e-2, 1e-5), (1e-3, 1e-4)])
def test_projected_coefficients_near_the_teacher(eta, tol):
    """Clipped rows NEAR the teacher (16-token teacher tie at the top-K cut, student = teacher + eta * noise, so capped
    tokens exist with KL ~ 5e-5 / 5e-7): binary32 coefficients with the projected S = 1 - sum(p - q) (ALG-W4) vs binary64
    on the same operands, read through gb (binary32 accumulation of du, no (1,8,7) cast). Without the projection the
    common-mode rounding of sh = lse - log Z_q enters every coefficient: max 4.3e-5 / 2.9e-4 (measured 1.9e-6 / 1.8e-5 with).
    The student logits are fed exactly through the bf16 engine as 3 (1,8,7) slices (h = [1, 2^-8, 2^-16])."""
    M, K = 8192, 32
    for seed in range(4):
        rng = np.random.default_rng(seed)
        y = rn_1_8_7(rng.normal(0, 2, M)).astype(np.float64)
        order = np.argsort(-y, kind="stable")
        y[order[K - 8:K + 8]] = y[order[K - 8]]
        y[order[K + 8:]] -= 6.0
        I = np.argsort(-y, kind="stable")[:K][None, :]
        mask = np.zeros(M, bool); mask[I[0]] = True
        U = (y + eta * rng.normal(0, 1, M)).astype(np.float32).astype(np.float64)
        hi = rn_1_8_7(U).astype(np.float64); r1 = (U - hi) * 256
        mid = rn_1_8_7(r1).astype(np.float64); lo = rn_1_8_7((r1 - mid) * 256).astype(np.float64)
        W, h = np.stack([hi, mid, lo], 1), np.array([[1.0, 2.0 ** -8, 2.0 ** -16]])
        f32 = lambda a: np.array([a], np.float32).astype(np.float64)
        args = (h, W, np.zeros(M), I, y[I].astype(np.float32).astype(np.float64), f32(lse(y)), f32(lse(y[~mask])), None)
        a, r = D9.clipped_kd(*args, prec="bf16"), D9.clipped_kd(*args, prec="fp64")
        assert a[4]["clipped"][0] and r[4]["clipped"][0]
        assert np.linalg.norm(a[3] - r[3]) <= tol * np.linalg.norm(r[3]), (seed, np.linalg.norm(a[3] - r[3]) / np.linalg.norm(r[3]))


def test_newton_extreme_span_is_exact_or_loud():
    """hunt-w4: one row whose geometric student tail caps thousands of tokens. At a 60-nat span (reachable with softcap 30)
    the Newton fallback converges and equals the oracle; at a 1164-nat span without softcap, monotone Newton would need
    ~#capped passes: impl/d9 raises instead of returning an inexact lambda (it used to return one, loss off by 4.9e-2)."""
    n = 5000
    for span, ok in ((60.0, True), (1164.0, False)):
        Z = np.concatenate([[5.0], -(span / n) * np.arange(n)])[None]
        lZ, lZt = np.array([0.0]), np.array([np.log(0.6)])
        yI, I = np.array([[np.log(0.6) - np.log(n) + 1.0]]), np.array([[0]])
        args = (np.eye(1), Z.T.copy(), np.zeros(n + 1), I, yI, lZ, lZt, None)
        if ok:
            loss, *_ , rows = D9.clipped_kd(*args, weight=np.ones(1))
            assert rows["passes"] >= 1 and abs(loss - oracle_loss(*args)[0]) < 1e-11 * abs(loss)
        else:
            with pytest.raises(RuntimeError):
                D9.clipped_kd(*args, weight=np.ones(1))
