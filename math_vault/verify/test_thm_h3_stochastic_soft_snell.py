"""H3: stochastic soft-Snell halting -- impl/h3_stochastic_soft_snell.py against a 40-digit mpmath oracle, Monte Carlo
unbiasedness of the pathwise and score-function gate gradients (correlated noise), Snell-target bias correction,
variance table, (1,8,7) state floor, edge cases, and the zero-regression halting guard."""
import os
import sys

import mpmath as mp
import numpy as np
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "impl"))
import h3_stochastic_soft_snell as h  # noqa: E402

mp.mp.dps = 40


# ----------------------------------------------------------------------------------------------- mpmath oracle
def mp_snell(ell, beta, lam0):
    """W_l = -beta log Z_l by direct summation, q*, a*; 40 digits."""
    P, b, l0 = len(ell), mp.mpf(beta), mp.mpf(lam0)
    E = [mp.exp(-mp.mpf(x) / b) for x in ell]
    Z = [mp.fsum([(l0 * (1 - l0) ** (j - l) if j < P - 1 else (1 - l0) ** (P - 1 - l)) * E[j] for j in range(l, P)])
         for l in range(P)]
    W = [-b * mp.log(z) for z in Z]
    p0 = [l0 * (1 - l0) ** l if l < P - 1 else (1 - l0) ** (P - 1) for l in range(P)]
    q = [p0[l] * E[l] / Z[0] for l in range(P)]
    a0 = mp.log(l0) - mp.log(1 - l0)
    A = [a0 + (W[l + 1] - mp.mpf(ell[l])) / b for l in range(P - 1)]
    return W, q, A


def mp_policy_value(ell, a, beta, lam0):
    P, b, l0 = len(ell), mp.mpf(beta), mp.mpf(lam0)
    V = mp.mpf(ell[-1])
    for l in range(P - 2, -1, -1):
        lam = 1 / (1 + mp.exp(-a[l]))
        kl = lam * mp.log(lam / l0) + (1 - lam) * mp.log((1 - lam) / (1 - l0))
        V = lam * mp.mpf(ell[l]) + b * kl + (1 - lam) * V
    return V


CASES = [  # (ell, beta, lam0)
    (np.array([2.0, 1.2, 0.9, 0.8, 0.75, 0.74]), 0.2, 0.3),
    (np.array([0.3, 2.5, -1.0, 4.0, 0.0]), 1.0, 0.05),
    (np.array([1.0, 0.5, 0.2, 0.9]), 1e-3, 0.5),
    (np.array([1.0, 0.5, 0.2, 0.9, 3.0]), 1e3, 0.5),
    (np.array([1e4, -3e3, 5e3, 0.0]), 0.7, 0.2),                       # huge spread
    (np.array([0.4, 0.1, 0.3]), 0.5, 1e-12),                            # lam0 -> 0
    (np.array([0.4, 0.1, 0.3]), 0.5, 1 - 1e-12),                        # lam0 -> 1
    (np.array([1.7]), 0.3, 0.4),                                        # P = 1
]


@pytest.mark.parametrize("ell,beta,lam0", CASES)
def test_soft_snell_vs_mpmath(ell, beta, lam0):
    W, q, A = h.soft_snell(ell[None], beta, lam0)
    Wm, qm, Am = mp_snell(ell, beta, lam0)
    sc = max(1.0, np.abs(ell).max())
    assert np.max(np.abs(W[0] - np.array(Wm, float))) <= 1e-11 * sc
    assert np.max(np.abs(q[0] - np.array(qm, float))) <= 1e-11
    for x, y in zip(A[0], Am):                                          # logits up to |a| ~ Delta/beta
        assert abs(x - float(y)) <= 1e-11 * max(1.0, abs(float(y)))
    assert abs(q.sum() - 1) < 1e-12 and np.all(np.isfinite(W))


@pytest.mark.parametrize("ell,beta,lam0", CASES[:4] + CASES[5:7])
def test_adjoints_vs_mpmath(ell, beta, lam0):
    """A6.3: dW_1/d ell = q*; dL/d ell = q; dL/da (b) -- all vs 40-digit mpmath derivatives, and dL/da(a*) = 0."""
    P, rng = len(ell), np.random.default_rng(3)
    _, q, A = h.soft_snell(ell[None], beta, lam0)
    el = [mp.mpf(x) for x in ell]
    for l in range(P):
        d = mp.diff(lambda x: mp_snell(el[:l] + [x] + el[l + 1:], beta, lam0)[0][0], el[l])
        assert abs(q[0, l] - float(d)) < 1e-11
    a = rng.normal(0, 2, P - 1)
    V, qa, ga = h.policy_value_and_grad(ell[None], a[None], beta, lam0)
    am = [mp.mpf(x) for x in a]
    assert abs(V[0] - float(mp_policy_value(ell, am, beta, lam0))) < 1e-11 * max(1, np.abs(ell).max())
    for l in range(P - 1):
        d = mp.diff(lambda x: mp_policy_value(ell, am[:l] + [x] + am[l + 1:], beta, lam0), am[l])
        assert abs(ga[0, l] - float(d)) < 1e-11 * max(1, abs(float(d)))
    for l in range(P):
        d = mp.diff(lambda x: mp_policy_value(el[:l] + [x] + el[l + 1:], am, beta, lam0), el[l])
        assert abs(qa[0, l] - float(d)) < 1e-11
    if beta >= 0.05:                                                    # envelope: optimal gate gets no gradient
        assert np.max(np.abs(h.policy_value_and_grad(ell[None], A, beta, lam0)[2])) < 1e-11
        assert abs(h.policy_value_and_grad(ell[None], A, beta, lam0)[0][0] - h.soft_snell(ell[None], beta, lam0)[0][0, 0]) < 1e-11


# ------------------------------------------------------------------------------------------ Monte Carlo setup
P_MC, BETA, LAM0 = 6, 0.3, 0.25
ELL = np.array([1.6, 1.1, 0.85, 0.7, 0.66, 0.65])
A_MC = np.array([-1.0, -0.4, 0.3, 0.8, 1.5])
SIG = np.array([0.5, 0.4, 0.35, 0.3, 0.3, 0.3])


def noise(rng, shape, rho):
    """Gaussian per-depth noise with equicorrelation rho across depths (one sampled continuation per draw)."""
    C = SIG[:, None] * SIG[None] * (rho + (1 - rho) * np.eye(P_MC))
    return rng.standard_normal(shape + (P_MC,)) @ np.linalg.cholesky(C).T


def within(est, exact, nsig=4.0):
    m, se = est.mean(0), est.std(0, ddof=1) / np.sqrt(len(est))
    return np.all(np.abs(m - exact) <= nsig * se + 1e-14), (m - exact) / se


@pytest.mark.parametrize("rho", [0.0, 0.9])
def test_pathwise_unbiased(rho):
    rng = np.random.default_rng(10)
    M = 200_000
    _, _, g = h.policy_value_and_grad(ELL[None], A_MC[None], BETA, LAM0)
    V1, gh = h.pathwise_gate_grad(ELL + noise(rng, (M,), rho), np.broadcast_to(A_MC, (M, P_MC - 1)), BETA, LAM0)
    ok, z = within(gh, g[0])
    assert ok, z
    ok, z = within(V1[:, None], h.policy_value_and_grad(ELL[None], A_MC[None], BETA, LAM0)[0])
    assert ok, z


def sf_draws(rng, M, K, rho, baseline):
    """K-first: halts t (K, M), one sampled continuation (all depths, shared noise) per halt."""
    a = np.broadcast_to(A_MC, (M, P_MC - 1))
    t, Y = h.sample_halts(a, K, rng), ELL + noise(rng, (K, M), rho)
    if baseline == "stopvalue":
        return h.stopvalue_gate_grad(t, Y, a, BETA, LAM0)
    y = np.take_along_axis(Y, (t - 1)[..., None], -1)[..., 0]
    return h.score_function_grad(t, y, a, BETA, LAM0, baseline)


@pytest.mark.parametrize("baseline", ["none", "loo", "loo_togo", "stopvalue"])
@pytest.mark.parametrize("K", [2, 4])
def test_score_function_unbiased(baseline, K):
    rng = np.random.default_rng(20 + K)
    _, _, g = h.policy_value_and_grad(ELL[None], A_MC[None], BETA, LAM0)
    ok, z = within(sf_draws(rng, 150_000, K, 0.9, baseline), g[0])
    assert ok, z


def test_loo_needs_two_halts():
    a = np.broadcast_to(A_MC, (5, P_MC - 1))
    t = np.full((1, 5), 3)
    for bl in ("loo", "loo_togo"):
        with pytest.raises(ValueError, match="K >= 2"):
            h.score_function_grad(t, np.ones((1, 5)), a, BETA, LAM0, bl)
    assert np.all(np.isfinite(h.score_function_grad(t, np.ones((1, 5)), a, BETA, LAM0, "none")))


def test_sample_halts_law():
    rng = np.random.default_rng(5)
    t = h.sample_halts(A_MC[None], 400_000, rng)[:, 0]
    q = h.hazards_to_q(A_MC[None])[0]
    f = np.bincount(t, minlength=P_MC + 1)[1:] / len(t)
    assert np.all(np.abs(f - q) <= 4 * np.sqrt(q * (1 - q) / len(t)) + 1e-12)


def test_variance_table():
    """Measured trace-variance x compute (blocks + loss heads) per row; LOO baselines <= none (loo_togo vs loo is
    workload-dependent: better here at P = 6, worse at P = 48 in benchmarks/h3_halting); pathwise wins var x cost."""
    rng = np.random.default_rng(7)
    M, q = 60_000, h.hazards_to_q(A_MC[None])[0]
    Et, rows = float(np.sum(q * np.arange(1, P_MC + 1))), []
    V1, gh = h.pathwise_gate_grad(ELL + noise(rng, (M,), 0.9), np.broadcast_to(A_MC, (M, P_MC - 1)), BETA, LAM0)
    rows.append(("pathwise", 1, gh.var(0).sum(), P_MC * 2.0))
    v = {}
    for K in (2, 4, 8):
        for bl in ("none", "loo", "loo_togo", "stopvalue"):
            v[K, bl] = sf_draws(rng, M, K, 0.9, bl).var(0).sum()
            rows.append((f"sf/{bl}", K, v[K, bl], K * Et * 2.0 if bl == "stopvalue" else K * (Et + 1.0)))
    print("\nestimator   K  tr Var      cost (blocks, head = 1 block; stopvalue: head at every visited depth)  Var x cost")
    for n, K, var, c in rows:
        print(f"{n:12s}{K:2d}  {var:.4e}  {c:6.2f}  {var * c:.4e}")
    for K in (2, 4, 8):
        assert v[K, "loo"] <= v[K, "none"] and v[K, "loo_togo"] <= v[K, "none"]
        assert v[K, "loo"] * K * (Et + 1.0) > rows[0][2] * rows[0][3]


# --------------------------------------------------------------------------------------------- Snell target
def test_snell_target_bias_correction():
    rng = np.random.default_rng(11)
    M, K = 100_000, 4
    W_true = h.soft_snell(ELL[None], BETA, LAM0)[0][0, 0]
    Wt, _, At = h.soft_snell(ELL[None], BETA, LAM0)
    x = ELL + noise(rng, (K, M), 0.5)                                   # (K, M, P), sample axis first
    Wd, Ad, Wp = h.snell_target_biascorr(x, BETA, LAM0, "delta")
    Wj, Aj, _ = h.snell_target_biascorr(x, BETA, LAM0)                  # default jackknife
    Wavg = h.soft_snell(x, BETA, LAM0)[0][..., 0].mean(0)               # per-sample plug-in, averaged
    se = lambda w: w.std(ddof=1) / np.sqrt(M)                           # noqa: E731
    bp, bd, bj, ba = (w[..., 0].mean() - W_true for w in (Wp, Wd, Wj, Wavg[:, None]))
    print(f"\nbias: plug-in {bp:.3e} (se {se(Wp[:, 0]):.1e}), per-sample avg {ba:.3e}, delta {bd:.3e}, jackknife {bj:.3e}")
    assert bp < -10 * se(Wp[:, 0]) and ba < bp                          # naive targets are biased low, visibly
    assert abs(bd) < 0.2 * abs(bp) and abs(bj) < 0.2 * abs(bp)
    bP, bD, bJ = (np.abs(w.mean(0) - Wt[0]) for w in (Wp, Wd, Wj))     # every depth l < P (W_P = mean is unbiased)
    assert np.all(bD[:-1] < 0.3 * bP[:-1]) and np.all(bJ[:-1] < 0.3 * bP[:-1]) and bJ[-1] < 4 * se(Wj[:, -1])
    m = x.mean(0)                                                       # target logits use the corrected W_{l+1}
    assert np.allclose(Aj, h._prior(BETA, LAM0, np.float64)[1] + (Wj[:, 1:] - m[:, :-1]) / BETA)


# ---------------------------------------------------------------------------------------- (1,8,7) state floor
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import h3_precision_checks as pc  # noqa: E402


@pytest.mark.parametrize("P", [8, 16, 48])
@pytest.mark.parametrize("mode", ["sr", "rn"])
def test_f187_state_vs_rigorous_bounds(P, mode):
    """impl store paths vs the rigorous running bounds bound_Z / bound_W (Thm Z1 / W1, h3_precision.md) on the
    precision grid (beta 1e-3..1e3, lam0, spreads 1e-3..1e3, offsets 1e3): logits and W (logit units)."""
    ell, beta, lam0 = pc.instances(P)
    ref, okZ = pc.reference(ell, beta, lam0), pc.guard_Z(ell, beta, lam0)
    r = np.ptp(ell.astype(np.float64), -1) / beta - np.log(lam0)
    for store, (EW, Ea) in (("f187Z", pc.bound_Z(ref, mode)[:2]), ("f187W", pc.bound_W(ref, mode))):
        W, _, A = h.soft_snell(ell, beta, lam0, np.float32, store, mode, rng=P)
        ok = okZ if store == "f187Z" else np.ones_like(okZ)
        ea = np.abs(A.astype(np.float64) - ref["a"])
        eW = np.abs((W.astype(np.float64) - ref["m"] - ref["w"]) / ref["b"])
        fin = 2 * h.U32 * (np.abs(W) + np.abs(ref["m"])) / ref["b"]    # final fp32 un-recentring of W only
        assert np.all(ea[ok] <= Ea[ok]) and np.all(eW[ok] <= EW[ok] + fin[ok])
    W, _, A = h.soft_snell(ell, beta, lam0, np.float32, "f187", mode)   # auto rule = the bounded form per row
    Wz, _, Az = h.soft_snell(ell, beta, lam0, np.float32, "f187Z", mode)
    Ww, _, Aw = h.soft_snell(ell, beta, lam0, np.float32, "f187W", mode)
    W32, _, A32 = h.soft_snell(ell, beta, lam0, np.float32)
    pick = np.where((r <= 1)[:, None], Aw, np.where((r <= h.Z_RANGE)[:, None], Az, A32))
    assert np.array_equal(A, pick) and np.all(np.isfinite(A)) and np.all(np.isfinite(W))
    assert np.array_equal(r <= h.Z_RANGE, okZ)


def test_sr_store_unbiased_rn_biased():
    """8192 identical tokens: SR-stored Z~_1 averages to the exact Z_1 (4 SE); RN repeats one rounding error."""
    ell = np.tile(0.5 + 2 * 0.7 ** np.arange(1, 49) + 0.01 * np.sin(np.arange(48)), (8192, 1))
    Z1 = np.exp(-(h.soft_snell(ell[:1], 0.05, 0.3)[0][0, 0] - ell.min()) / 0.05)
    z = {m: np.exp(-(h.soft_snell(ell, 0.05, 0.3, np.float64, "f187Z", m, rng=7)[0][:, 0] - ell.min()) / 0.05)
         for m in ("sr", "rn")}
    se = z["sr"].std(ddof=1) / np.sqrt(len(ell))
    assert abs(z["sr"].mean() - Z1) <= 4 * se and abs(z["rn"].mean() - Z1) > 10 * se and z["rn"].std() == 0
    a_sr, a_rn = (h.soft_snell(ell, 0.05, 0.3, np.float64, "f187Z", m, rng=7)[2] for m in ("sr", "rn"))
    a_ex = h.soft_snell(ell[:1], 0.05, 0.3)[2]
    assert np.abs(a_sr.mean(0) - a_ex).max() < 0.2 * np.abs(a_rn.mean(0) - a_ex).max()  # batch-mean logit bias


def test_q_star_state_free():
    ell, beta, lam0 = pc.instances(48, n_per=2)
    for store in (None, "f187", "f187Z"):                               # q* never built from stored hazards
        q = h.soft_snell(ell, beta, lam0, np.float32, store)[1].astype(np.float64)
        lim = pc.reference(ell, beta, lam0)["logq"] > -30
        assert np.abs(np.log(np.maximum(q, 1e-300)) - pc.reference(ell, beta, lam0)["logq"])[lim].max() < 1e-4


def test_exact_identities():
    """Theory note: J 1 = 0 (common shift of all depths has no effect on dL/da), the exact pathwise identity
    W_1(ell + eps) = W_1(ell) - beta log sum q*_l e^{-eps_l/beta}, and |W_JK - W(mean)| <= mean_k |ell^k - mean|_inf."""
    rng = np.random.default_rng(4)
    ell, a, eps = rng.uniform(0, 2, (64, 7)), rng.normal(0, 2, (64, 6)), rng.normal(0, 0.3, (64, 7))
    g0 = h.policy_value_and_grad(ell, a, 0.2, 0.3)[2]
    assert np.abs(h.policy_value_and_grad(ell + rng.normal(0, 5, (64, 1)), a, 0.2, 0.3)[2] - g0).max() < 1e-12
    W, q, _ = h.soft_snell(ell, 0.2, 0.3)
    rhs = W[:, 0] - 0.2 * np.log(np.sum(q * np.exp(-eps / 0.2), -1))
    assert np.abs(h.soft_snell(ell + eps, 0.2, 0.3)[0][:, 0] - rhs).max() < 1e-12
    for beta in (1e-3, 0.2, 1e3):
        x = ell + rng.normal(0, 0.3, (5, 64, 7))
        Wj, _, Wp = h.snell_target_biascorr(x, beta, 0.3)
        assert np.all(np.abs(Wj - Wp) <= np.abs(x - x.mean(0)).max(-1).mean(0)[:, None] + 1e-12)


# ------------------------------------------------------------------------------------------------ edge cases
def test_edge_cases_batch():
    rng = np.random.default_rng(2)
    for N, P in [(1000, 1), (1027, 3), (33, 48)]:
        ell = rng.normal(0, 1, (N, P)) * rng.choice([1e-3, 1, 1e4], (N, 1))
        beta = rng.choice([1e-3, 1.0, 1e3], N)
        lam0 = rng.choice([1e-9, 0.3, 1 - 1e-9], N)
        W, q, A = h.soft_snell(ell, beta, lam0)
        assert np.all(np.isfinite(W)) and np.all(np.isfinite(A)) and np.allclose(q.sum(-1), 1, atol=1e-12)
        a = rng.normal(0, 3, (N, P - 1))
        V, qa, ga = h.policy_value_and_grad(ell, a, beta, lam0)
        assert np.all(np.isfinite(V)) and np.all(np.isfinite(ga)) and ga.shape == (N, P - 1)
        t = h.sample_halts(a, 3, rng)
        g = h.score_function_grad(t, rng.normal(size=(3, N)), a, beta, lam0, "loo_togo")
        assert g.shape == (N, P - 1) and np.all(np.isfinite(g))
        g = h.stopvalue_gate_grad(t, rng.normal(size=(3, N, P)), a, beta, lam0)
        assert g.shape == (N, P - 1) and np.all(np.isfinite(g))
        for i in rng.choice(N, 4, replace=False):                      # spot-check vs oracle
            Wm = mp_snell(ell[i], beta[i], lam0[i])[0]
            assert abs(W[i, 0] - float(Wm[0])) <= 1e-11 * max(1, np.abs(ell[i]).max())
    W1 = h.soft_snell(np.array([[3.0]]), 0.1, 0.5)
    assert W1[0][0, 0] == 3.0 and W1[1][0, 0] == 1.0 and W1[2].shape == (1, 0)


def test_beta_limits():
    ell = np.array([[1.0, 0.4, 0.6, 0.2, 0.3]])
    W0 = h.soft_snell(ell, 1e-3, 0.5)[0][0]
    assert np.allclose(W0, np.minimum.accumulate(ell[0][::-1])[::-1], atol=1e-2)   # hard Snell envelope
    Winf, qinf, _ = h.soft_snell(ell, 1e3, 0.5)
    p0 = np.r_[0.5 ** np.arange(1, 5), 0.5 ** 4]
    assert np.allclose(qinf[0], p0, atol=1e-3)


# ------------------------------------------------------------------------------------------------ halting guard
def test_halting_guard_zero_regression():
    q_snell = h.soft_snell(0.5 + 2 * 0.6 ** np.arange(1, 9)[None], 0.05, 1 - np.exp(-0.05 / 0.05))[1][0]
    for N in (1024, 2048, 4096, 8192, 16384, 32768):
        for H in (2048, 2880, 4096, 6656):
            for P in (8, 16, 48):
                q = np.r_[np.zeros(P - 1), 1.0] * 0.97 + 0.03 / P        # almost never halts early
                g = h.halting_guard(P, H, q=q, N=N)
                assert not g["use_gate"] and g["saving"] == 0.0
                qe = np.full(P, 1 / P)                                  # E[depth] ~ P/2
                g = h.halting_guard(P, H, q=qe, N=N)
                assert g["saving"] >= 0 and (g["saving"] > 0.2 or N == 1024)
    g = h.halting_guard(8, 4096, q=q_snell, N=1024)
    assert g["saving"] >= 0 and g["t_halt"] > 0
    for bm in (64, 128, 256):                                           # synchronous batch: P = 8 never pays
        for N in (1024, 32768):
            for q in (q_snell, np.full(8, 1 / 8)):
                assert not h.halting_guard(8, 4096, q=q, N=N, hw=dict(block_m=bm), compact=False)["use_gate"]
    for N in (1024, 32768):                                             # no compaction: never better, never < 0
        for q in (np.full(48, 1 / 48), np.r_[np.full(47, 0.5 / 47), 0.5]):
            gc, gn = h.halting_guard(48, 4096, q=q, N=N), h.halting_guard(48, 4096, q=q, N=N, compact=False)
            assert 0 <= gn["saving"] <= gc["saving"] + 1e-12


# ----------------------------------------------------------------------------------------------
# (1,8,7) state-tape bounds (notes/coord-4/h3_precision.md; checks raise AssertionError on failure)
# ----------------------------------------------------------------------------------------------
def test_precision_bounds_gated():
    import os as _os, sys as _sys
    _sys.path.insert(0, _os.path.join(_os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))), "verify"))
    import h3_precision_checks as pc
    assert pc.check_storage_units()["rn_max_rel_over_u"] <= 1.0
    assert pc.check_floor()["rel_ratio_max"] <= 1.0
    for P, r in pc.check_sr_rms().items():
        assert r["rms_over_bound_max"] <= 1.0
    for P, r in pc.check_q_star().items():
        assert r["direct_max_dlogq"] < 1e-4 < r["hazard_max_dlogq"]          # q* must be computed directly
    assert all(v["max_ratio"] <= 1.0 for v in pc.check_worst_case_bounds().values() if isinstance(v, dict))
    rr = pc.check_range_and_amplification()
    assert rr["Z187_logit_err_at_Delta_over_beta_2"] < 0.01 < rr["W187_logit_err_at_Delta_over_beta_1e3"]
    pc.check_closed_forms()
    pc.check_mc_crossover()
