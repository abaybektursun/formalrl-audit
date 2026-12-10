"""D7 machine verification: impl/d7_fused_head_kernels.py against a dense binary64 single-node oracle."""
import os
import sys

import mpmath
import numpy as np
import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "impl"))
sys.path.insert(0, os.path.join(ROOT, "verify"))
import d7_fused_head_kernels as K          # noqa: E402
import d3_shard_protocols_ref as D3        # noqa: E402
from float_formats import rn_1_8_7         # noqa: E402

U = 2.0 ** -8
pytestmark = pytest.mark.filterwarnings("ignore:overflow encountered:RuntimeWarning")   # oracle cosh(u/tau) -> inf


# ---------------------------------------------------------------- dense binary64 oracle (complex-safe)
def oracle(h, W, b, y, tau, lam=0.0, g_lp=None, g_H=None):
    u = h @ W.T + b
    z = u if tau is None else tau * np.tanh(u / tau)
    m = np.max(z.real, axis=1, keepdims=True)
    lse = (m + np.log(np.sum(np.exp(z - m), axis=1, keepdims=True)))[:, 0]
    p = np.exp(z - lse[:, None])
    N, M = z.shape
    act = y != -1
    yy = np.where(act, y, 0)
    logp = np.where(act, z[np.arange(N), yy] - lse, 0)
    ent = np.where(act, lse - np.sum(p * z, axis=1), 0)
    nA = max(int(act.sum()), 1)
    zbar = z.sum(1) / M
    loss = np.sum(np.where(act, -logp + (lam * zbar ** 2 if lam else 0), 0)) / nA
    onehot = np.zeros((N, M))
    onehot[np.arange(N), yy] = 1.0
    if g_lp is None:                                  # CE (+ softcapped mean penalty), mean over active rows
        dz = ((p - onehot) + (2 * lam * zbar[:, None] / M if lam else 0)) / nA
    else:                                             # cotangents of (logp_y, H)
        mu = np.sum(p * z, axis=1, keepdims=True)
        dz = g_lp[:, None] * (onehot - p) - g_H[:, None] * p * (z - mu)
    dz = np.where(act[:, None], dz, 0)
    du = dz if tau is None else dz / np.cosh(u / tau) ** 2      # sech^2 from the pre-cap u
    return {"loss": loss, "logp": logp, "ent": ent, "gh": du @ W, "gW": du.T @ h, "gb": du.sum(0)}


def problem(N, M, H, seed=0, wscale=3.0, mask_frac=0.25):
    rng = np.random.default_rng(seed)
    h = rng.normal(size=(N, H))
    W = rng.normal(size=(M, H)) * wscale / np.sqrt(H)
    b = rng.normal(size=M) * 0.5
    y = rng.integers(0, M, N)
    y[rng.random(N) < mask_frac] = -1
    return h, W, b, y


def close(a, b, tol=1e-11):
    return np.max(np.abs(np.asarray(a) - np.asarray(b)), initial=0.0) / max(1.0, np.max(np.abs(b), initial=0.0)) < tol


def rel_l2(a, b):
    return np.linalg.norm(np.ravel(a) - np.ravel(b)) / max(np.linalg.norm(np.ravel(b)), 1e-300)


# ---------------------------------------------------------------- budgets and helpers
def test_sram_budget_and_cast():
    s = K.sram_bytes()
    assert s["fwd"] == 149760 and s["bwd"] == 165632 and max(s["fwd"], s["bwd"]) <= s["limit"] == 196608
    assert 64 * 1024 * 4 > s["limit"]       # a literal [BT, BV] fp32 accumulator alone would not fit
    x = np.random.default_rng(0).normal(size=4096) * 10.0 ** np.random.default_rng(1).integers(-30, 30, 4096)
    assert np.array_equal(K.rn_1_8_7(x), rn_1_8_7(x))


def test_oracle_gradients_vs_complex_step():
    h, W, b, y = problem(5, 13, 7, seed=1)
    lam, eps = 0.3, 1e-30
    o = oracle(h, W, b, y, 4.0, lam)
    rng = np.random.default_rng(2)
    for name, X in (("gh", h), ("gW", W), ("gb", b)):
        V = rng.normal(size=X.shape)
        args = {"gh": h, "gW": W, "gb": b}
        args[name] = X + 1j * eps * V
        cs = oracle(args["gh"], args["gW"], args["gb"], y, 4.0, lam)["loss"].imag / eps
        assert abs(cs - np.sum(o[name] * V)) < 1e-12 * max(1, abs(cs))
    g_lp, g_H = rng.normal(size=5), rng.normal(size=5)
    o = oracle(h, W, b, y, 4.0, g_lp=g_lp, g_H=g_H)
    V = rng.normal(size=h.shape)
    f = lambda hh: oracle(hh, W, b, y, 4.0)
    oc = f(h + 1j * eps * V)
    cs = np.sum(g_lp * oc["logp"].imag + g_H * oc["ent"].imag) / eps
    assert abs(cs - np.sum(o["gh"] * V)) < 1e-12 * max(1, abs(cs))


# ---------------------------------------------------------------- (a) fused CE, fp64
@pytest.mark.parametrize("tau", [None, 30.0, 2.0])
@pytest.mark.parametrize("stage", [True, False])
@pytest.mark.parametrize("shape", [(70, 2500, 200), (64, 1024, 128), (1, 1025, 129), (130, 333, 17)])
def test_fused_ce_fp64_matches_oracle(shape, stage, tau):
    N, M, H = shape
    h, W, b, y = problem(N, M, H, seed=N + M)
    y[0] = M - 1 if N > 1 else y[0]               # a target in the ragged last V tile
    loss, gh, gW, gb = K.fused_ce(h, W, b, y, tau=tau, stage=stage)
    o = oracle(h, W, b, y, tau)
    assert close(loss, o["loss"]) and close(gh, o["gh"]) and close(gW, o["gW"]) and close(gb, o["gb"])


def test_all_masked_rows_and_softcap_saturation():
    h, W, b, y = problem(20, 700, 40, seed=3)
    loss, gh, gW, gb = K.fused_ce(h, W, b, np.full(20, -1), tau=30.0)
    assert loss == 0.0 and not gh.any() and not gW.any() and not gb.any()
    y[::2] = -1
    loss, gh, gW, gb = K.fused_ce(h * 1e3, W, b, y, tau=1.5)      # tanh saturated: du -> 0
    o = oracle(h * 1e3, W, b, y, 1.5)
    assert close(loss, o["loss"]) and close(gh, o["gh"]) and close(gW, o["gW"]) and not gh[::2].any()


@pytest.mark.parametrize("M", [202048, 262144])
def test_full_M_few_tokens(M):
    h, W, b, y = problem(3, M, 16, seed=4, mask_frac=0.0)
    y[2] = M - 1                                   # 202048 = 197*1024 + 320: ragged last tile
    loss, gh, gW, gb = K.fused_ce(h, W, b, y, tau=30.0)
    o = oracle(h, W, b, y, 30.0)
    assert close(loss, o["loss"]) and close(gh, o["gh"]) and close(gW, o["gW"]) and close(gb, o["gb"])


def test_softcapped_mean_penalty_fused():
    h, W, b, y = problem(37, 1500, 33, seed=5)
    loss, gh, gW, gb = K.fused_ce(h, W, b, y, tau=5.0, mean_pen=0.7)
    o = oracle(h, W, b, y, 5.0, lam=0.7)
    assert close(loss, o["loss"]) and close(gh, o["gh"]) and close(gW, o["gW"]) and close(gb, o["gb"])


# ---------------------------------------------------------------- (1,8,7) operands, binary32 accumulators
@pytest.mark.parametrize("shape", [(130, 3000, 300), (8, 4096, 2880), (4, 2048, 6656)])
def test_bf16_relative_l2_parity(shape):
    """Measured (seed 6): total rel-L2 of grads 0.52u..0.60u, loss <= 0.23u; kernel-only grads 0.19u..0.35u
    (the (1,8,7) cast of du before the dW/dh MMAs), kernel-only loss/bbar ~1e-8..2e-7 (binary32)."""
    h, W, b, y = problem(*shape, seed=6)
    loss, gh, gW, gb = K.fused_ce(h, W, b, y, tau=30.0, prec="bf16")
    assert gh.dtype == np.float32 and gW.dtype == np.float32
    o = oracle(h, W, b, y, 30.0)
    hq, Wq, bq = (rn_1_8_7(a).astype(np.float64) for a in (h, W, b))
    oq = oracle(hq, Wq, bq, y, 30.0)
    # total error vs binary64 on unrounded operands (operand rounding to u = 2^-8 dominates)
    errs = {"loss": abs(loss - o["loss"]) / abs(o["loss"]), "gh": rel_l2(gh, o["gh"]), "gW": rel_l2(gW, o["gW"]),
            "gb": rel_l2(gb, o["gb"])}
    assert errs["loss"] < 0.5 * U and max(errs["gh"], errs["gW"], errs["gb"]) < 1.0 * U, errs
    # kernel arithmetic alone (same rounded operands): binary32-level, plus one u-cast of du for the MMAs
    assert abs(loss - oq["loss"]) / abs(oq["loss"]) < 1e-6 and rel_l2(gb, oq["gb"]) < 1e-6
    assert max(rel_l2(gh, oq["gh"]), rel_l2(gW, oq["gW"])) < 0.5 * U


# ---------------------------------------------------------------- (b) selective log-prob + entropy
@pytest.mark.parametrize("tau", [None, 30.0])
def test_logprob_entropy_forward_backward(tau):
    h, W, b, y = problem(70, 2100, 150, seed=7)
    out = K.logprob_entropy(h, W, b, y, tau)
    o = oracle(h, W, b, y, tau)
    assert close(out["logp"], o["logp"]) and close(out["ent"], o["ent"])
    rng = np.random.default_rng(8)
    g_lp, g_H = rng.normal(size=70), rng.normal(size=70)
    gh, gW, gb = K.logprob_entropy_bwd(h, W, b, y, tau, out, g_lp, g_H)
    o = oracle(h, W, b, y, tau, g_lp=g_lp, g_H=g_H)
    assert close(gh, o["gh"]) and close(gW, o["gW"]) and close(gb, o["gb"])
    hq = K.logprob_entropy(h, W, b, y, tau, prec="bf16")
    assert rel_l2(hq["ent"], o["ent"]) < 2 * U and rel_l2(hq["logp"], o["logp"]) < 2 * U


# ---------------------------------------------------------------- (c) shards + collapse
@pytest.mark.parametrize("P", [2, 4, 8])
def test_sharded_ce_any_shard_target(P):
    h, W, b, y = problem(66, 2049, 70, seed=9)
    o = oracle(h, W, b, y, 30.0)
    rng = np.random.default_rng(P)
    for bounds in ([(s * 2049) // P for s in range(P + 1)], sorted([0, 2049, 2049] + list(rng.integers(0, 2050, P - 2)))):
        y2 = y.copy()
        y2[:P] = [bounds[s] for s in range(P)]    # a target on every shard (first column of each)
        y2[:P] = np.minimum(y2[:P], 2048)
        o = oracle(h, W, b, y2, 30.0)
        loss, gh, gW, gb, wire = K.sharded_ce(h, W, b, y2, P_shard=P, tau=30.0, bounds=bounds)
        assert close(loss, o["loss"]) and close(gh, o["gh"]) and close(gW, o["gW"]) and close(gb, o["gb"])
        assert wire["fwd_collective_k"] == 3 and wire["bwd_hbar_k"] == 70
    # the same 3-scalar (m, s, z_y) element in the D3 protocol: CE with value everywhere, explicit (max,sum)
    ce = D3.make_loss("ce", target=np.zeros(1, int), value_everywhere=True)
    assert D3.wire_model(ce, P, "maxsum")["k_per_collective"] == [3]


def test_mean_collapse_exact_pre_softcap():
    h, W, b, y = problem(40, 3001, 50, seed=10)
    M = W.shape[0]
    val, gh, g, gbc = K.mean_collapse(h, W, b, lam=0.4)
    u = h @ W.T + b
    assert close(val, 0.4 * u.mean(1) ** 2, 1e-12)
    du = np.broadcast_to(2 * 0.4 * u.mean(1, keepdims=True) / M, u.shape)
    assert close(gh, du @ W, 1e-12) and close(np.ones((M, 1)) * g[None, :] / M, du.T @ h, 1e-12)
    assert close(gbc * np.ones(M), du.sum(0), 1e-12)
    shards = np.array_split(W, 4)
    v2, *_ = K.mean_collapse(h, W, b, lam=0.4, W_shards=shards)
    assert close(v2, val, 1e-13)
    z = 30.0 * np.tanh(u / 30.0)                   # softcapped mean is NOT collapsible (differs)
    assert np.max(np.abs(z.mean(1) - u.mean(1))) > 1e-6


def test_plan_guard_zero_regression():
    for N in (1024, 2048, 4096, 8192, 16384, 32768):
        for M in (131072, 202048, 262144):
            for H in (2880, 4096, 6656):
                p = K.plan(N, M, H)
                assert p["stage"] and p["flops"] == p["naive_flops"] and p["workspace_bytes"] <= p["naive_workspace_bytes"]
    assert not K.plan(1024, 262144, 4096, stage_budget=1 << 20)["stage"]


# ---------------------------------------------------------------- hardening: KILL-D7-1..5, D3-4 (each runs the impl)
def head_from_logits(u):
    """H = 1, h = 1, W = 0, b = u: the kernel's pre-cap logits are exactly u (u on the (1,8,7) grid)."""
    N, M = u.shape
    assert N == 1
    return np.ones((1, 1)), np.zeros((M, 1)), u[0].copy()


def mp_entropy(z):
    mpmath.mp.dps = 50
    zz = [mpmath.mpf(float(v)) for v in z]
    m = max(zz)
    S = mpmath.fsum(mpmath.e ** (v - m) for v in zz)
    return float(mpmath.log(S) - mpmath.fsum(mpmath.e ** (v - m) / S * (v - m) for v in zz))


@pytest.mark.parametrize("gap,M", [(25.0, 1024), (20.0, 1024), (18.0, 4096), (30.0, 3000)])
def test_kill_D7_4_entropy_near_one_hot_vs_mpmath(gap, M):
    """Excess-mass s' and centred t: relative error O(u32) down to H ~ 1e-11 (the log s - t/s form had ~6e5 u32)."""
    rng = np.random.default_rng(11)
    z = rn_1_8_7(np.full(M, 29.9 - gap) + 0.01 * rng.standard_normal(M)).astype(np.float64)
    z[3] = float(rn_1_8_7(np.float32(29.9)))
    h, W, b = head_from_logits(z[None, :])
    H_true = mp_entropy(z)
    for prec, tol in (("fp64", 1e-12), ("bf16", 32 * 2.0 ** -24)):
        out = K.logprob_entropy(h, W, b, np.array([3]), tau=None, prec=prec)
        assert abs(out["ent"][0] - H_true) <= tol * H_true, (prec, out["ent"][0], H_true)


@pytest.mark.parametrize("prec,tol", [("fp64", 1e-10), ("bf16", 1e-4)])
def test_kill_D7_1_ragged_last_tile_confident_row(prec, tol):
    """M = 202048 = 197*1024 + 320: confident row x_t = 12, others -60; a 0-filled pad would give CE 7.9e-3."""
    M = 202048
    for t in (7, M - 1):                                       # target in a full tile and in the ragged one
        u = np.full((1, M), -60.0)
        u[0, t] = 12.0
        h, W, b = head_from_logits(u)
        z = 30.0 * np.tanh(u[0] / 30.0)
        ce_true = np.log1p(np.sum(np.exp(np.delete(z, t) - z[t])))
        loss, gh, gW, gb = K.fused_ce(h, W, b, np.array([t]), tau=30.0, prec=prec)
        assert abs(loss - ce_true) <= tol * ce_true, (t, loss, ce_true)
        g_true = np.expm1(-ce_true) / np.cosh(12.0 / 30.0) ** 2   # d/du_t = (p_t - 1) sech^2
        assert gb.shape == (M,) and abs(gb[t] - g_true) <= tol * abs(g_true), (gb[t], g_true)


def test_kill_D7_2_masked_rows_garbage_and_no_minus_one_index():
    h, W, b, y = problem(30, 777, 21, seed=12, mask_frac=0.0)
    y[y == W.shape[0] - 1] = 0
    y[::3] = -1
    h[0], h[3] = np.nan, np.inf                               # garbage hidden states on masked rows
    for prec in ("fp64", "bf16"):
        loss, gh, gW, gb = K.fused_ce(h, W, b, y, tau=30.0, prec=prec)
        assert np.isfinite(loss) and np.all(np.isfinite(gh)) and np.all(np.isfinite(gW)) and np.all(np.isfinite(gb))
        assert not gh[::3].any()
        hc = np.where(np.isfinite(h), h, 0.0)
        o = oracle(hc, W, b, y, 30.0)
        if prec == "fp64":                                     # column M-1 is never anyone's target: matches oracle
            assert close(loss, o["loss"]) and close(gW, o["gW"]) and close(gb[-1], o["gb"][-1])
        out = K.logprob_entropy(h, W, b, y, 30.0, prec=prec)
        assert np.all(np.isfinite(out["logp"])) and not out["logp"][::3].any() and not out["ent"][::3].any()
    loss, gh, gW, gb = K.fused_ce(h, W, b, np.full(30, -1), tau=30.0, prec="bf16")
    assert loss == 0.0 and not gh.any() and not gW.any() and not gb.any()


def test_kill_D7_3_softcap_saturation_stable_tanh_and_sech2():
    u = np.array([[300.0, 0.0, 1.0, 600.0, 1344.0, -1344.0, 1e30, -1e30]])   # all on the (1,8,7) grid
    h, W, b = head_from_logits(u)
    for prec, tol in (("fp64", 1e-12), ("bf16", 1e-5)):
        loss, gh, gW, gb = K.fused_ce(h, W, b, np.array([1]), tau=30.0, prec=prec)
        o = oracle(h, W, b, np.array([1]), 30.0)
        assert np.isfinite(loss) and np.all(np.isfinite(gb))
        for i in (0, 3):                                       # sech^2(10) = 8.2e-9, sech^2(20) = 1.7e-17: relative
            assert abs(gb[i] - o["gb"][i]) <= tol * abs(o["gb"][i]), (prec, i, gb[i], o["gb"][i])
    z, jac = K._cap(np.array([1340.0, -1340.0, 300.0], np.float32), 30.0)
    assert np.all(np.abs(z) == np.float32(30.0)) and jac[2] > 8e-9 and z.dtype == np.float32


def test_kill_D7_5_empty_and_vocab_masked_shards_masked_targets():
    h, W, b, y = problem(20, 640, 12, seed=13)
    b[160:240] = -np.inf                                       # shard 2 fully vocabulary-masked (no softcap)
    y[(y >= 160) & (y < 240)] = 5
    bounds = [0, 0, 160, 240, 240, 400, 640, 640, 640]         # empty shards 0, 3, 6, 7
    loss, gh, gW, gb, wire = K.sharded_ce(h, W, b, y, P_shard=8, tau=None, bounds=bounds)
    o = oracle(h, W, b, y, None)
    assert np.isfinite(loss) and np.all(np.isfinite(gh)) and np.all(np.isfinite(gW)) and np.all(np.isfinite(gb))
    assert close(loss, o["loss"]) and close(gh, o["gh"]) and close(gW, o["gW"]) and close(gb, o["gb"])
    out = K.logprob_entropy(h, W, b, y, None, bounds=bounds)
    assert np.all(np.isfinite(out["ent"])) and close(out["logp"], o["logp"])
    loss, gh, gW, gb, _ = K.sharded_ce(h, W, b, np.full(20, -1), P_shard=8, tau=None, bounds=bounds)
    assert loss == 0.0 and not gh.any()


def test_kill_D3_4_small_ce_relative_accuracy():
    """x = (150, 7 x 15), target = argmax: CE = 1.363e-9.  zy - m = 0 exactly, so CE = log1p(s') and
    1 - p_y = -expm1(e_y): relative accuracy in binary32 (stored (m, s) statistics gave 2e8 u)."""
    u = np.r_[150.0, np.full(15, 7.0)][None, :]
    h, W, b = head_from_logits(u)
    z = 30.0 * np.tanh(u[0] / 30.0)
    ce = np.log1p(np.sum(np.exp(z[1:] - z[0])))
    for prec, tol in (("fp64", 1e-12), ("bf16", 1e-5)):
        loss, gh, gW, gb = K.fused_ce(h, W, b, np.array([0]), tau=30.0, prec=prec)
        assert abs(loss - ce) <= tol * ce, (prec, loss, ce)
        g0 = np.expm1(-ce) / np.cosh(5.0) ** 2
        assert abs(gb[0] - g0) <= tol * abs(g0), (prec, gb[0], g0)


@pytest.mark.parametrize("gap,M", [(25.0, 1024), (20.0, 4096), (14.0, 4096)])
def test_kill_D7_4_entropy_distinct_logits_binary32(gap, M):
    """Same as above with ~10^3 distinct fp32 logits (z = w1 + w2, one exact fp32 add): measured <= 0.5 u32."""
    rng = np.random.default_rng(5)
    w1 = rn_1_8_7(np.full(M, 29.9 - gap) + 0.01 * rng.standard_normal(M)).astype(np.float64)
    w2 = rn_1_8_7(1e-3 * rng.standard_normal(M)).astype(np.float64)
    w1[3] = float(rn_1_8_7(np.float32(29.9)))
    z = (w1.astype(np.float32) + w2.astype(np.float32)).astype(np.float64)
    out = K.logprob_entropy(np.ones((1, 2)), np.stack([w1, w2], 1), np.zeros(M), np.array([3]), tau=None, prec="bf16")
    H_true = mp_entropy(z)
    assert out["ent"].dtype == np.float32 and abs(float(out["ent"][0]) - H_true) <= 4 * 2.0 ** -24 * H_true
