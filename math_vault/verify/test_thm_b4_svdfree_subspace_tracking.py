"""Gate-2 verification for THM-B4 (SVD-free top-k singular subspaces, binary32 + (1,8,7) contractions).

    OMP_NUM_THREADS=1 python -m pytest -q verify/test_thm_b4_svdfree_subspace_tracking.py

Tests impl/b4_svdfree_subspace_tracking.py directly against a binary64 SVD oracle of the binary32 input G
(the oracle is never called by the implementation).  sin-theta = ||(I - U U^T) U_hat||_2 in binary64.
Also records production-shape timing and the cost table into benchmarks/b4_subspace/results.json.
"""
import json
import os
import sys
import time

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path[:0] = [os.path.join(ROOT, "impl"), os.path.join(ROOT, "benchmarks", "b4_subspace"), HERE]

import numpy as np  # noqa: E402
import pytest  # noqa: E402

import b4_svdfree_subspace_tracking as B4  # noqa: E402
from cost_model import run_cost, table  # noqa: E402
from float_formats import rn_1_8_7  # noqa: E402

TOL = 1e-6
RESULTS = {}


def make(m, n, k, gap, kt, kappa=1e4, rank=None, flat=0, seed=0):
    """G = A diag(s) B^T rounded to binary32: top-k log-spaced over [1, 1/kt], s_{k+1} = gap s_k, then a geometric
    tail down to 1/kappa (flat: first `flat` tail values equal s_{k+1}); rank < min(m, n) -> exact zero tail."""
    rng = np.random.default_rng(seed)
    r = min(m, n) if rank is None else rank
    top = float(kt) ** (-np.arange(k) / max(k - 1, 1))
    s1, nt = top[-1] * gap, r - k
    tail = s1 * ((1.0 / kappa) / s1) ** (np.arange(nt - flat) / max(nt - flat - 1, 1))
    s = np.concatenate([top, np.full(flat, s1), tail])
    A = np.linalg.qr(rng.standard_normal((m, r)))[0]
    Bm = np.linalg.qr(rng.standard_normal((n, r)))[0]
    return ((A * s) @ Bm.T).astype(np.float32)


def sint(Ue, Uh):
    Uh = Uh.astype(np.float64)
    return float(np.linalg.norm(Uh - Ue @ (Ue.T @ Uh), 2))


def oracle(G, k):
    Uo, so, Vto = np.linalg.svd(G.astype(np.float64), full_matrices=False)
    return Uo[:, :k], so, Vto[:k].T


def check(G, k, **kw):
    kw.setdefault("seed", 0)                          # production default: fresh OS entropy; tests pin it
    Ue, so, Ve = oracle(G, k)
    U, V, s, info = B4.topk_subspace(G, k, **kw)
    eu, ev = sint(Ue, U), sint(Ve, V)
    return eu, ev, so, s, info


# ----------------------------------------------------------------------------------------------- engine claims
def test_slices_are_187_exact_and_tile_products_exact():
    rng = np.random.default_rng(1)
    G = (rng.standard_normal((300, 700)) * np.exp(3 * rng.standard_normal((300, 700)))).astype(np.float32)
    V = rng.standard_normal((700, 20)).astype(np.float32)
    for S in (3, 4, 5):
        Gs, Vs = B4._slices(G, S, B4.TK, B4.TK), B4._slices(V, S, B4.TK, 1)
        for X in Gs + Vs:
            assert np.array_equal(rn_1_8_7(X), X)                                    # (1,8,7)-representable
        res = G.astype(np.float64) - sum(x.astype(np.float64) for x in Gs)[:300, :700]
        blk = np.abs(np.pad(G, ((0, 212), (0, 68)))).reshape(2, 256, 3, 256).max(axis=(1, 3))
        bound = 2.0 ** (1 - 9 * S) * np.repeat(np.repeat(blk, 256, 0), 256, 1)[:300, :700]
        assert np.all(np.abs(res) <= bound)                                          # |A - sum| <= 2^(1-9S) blkmax
        for a in range(S):                                                           # every K-tile product exact
            for b in range(S - a):
                At, Bt = Gs[a][:, :256], Vs[b][:256]
                assert np.array_equal(np.matmul(At, Bt).astype(np.float64), At.astype(np.float64) @ Bt)
        hi, lo = B4._mm_fine(Gs, Vs, 300, 20)
        exact = G.astype(np.float64) @ V.astype(np.float64)
        BG = np.repeat(np.repeat(blk, 256, 0), 256, 1)[:300, :700]                   # block maxima, expanded
        BV = np.repeat(np.abs(np.pad(V, ((0, 68), (0, 0)))).reshape(3, 256, 20).max(1), 256, 0)[:700]
        aG, aV = np.abs(G).astype(np.float64), np.abs(V).astype(np.float64)
        bnd = 2.0 ** (1 - 9 * S) * (BG @ aV + aG @ BV) + (2 * S * (S - 1) + 1) * 2.0 ** (-9 * S) * (BG @ BV)
        err = np.max(np.abs(hi.astype(np.float64) + lo - exact) / bnd)
        assert err <= 1.0, (S, err)                                                  # PROVEN bound (L2)
        RESULTS[f"mm_fine_relerr_S{S}"] = float(err)


def test_mm32_is_binary32_accurate():
    rng = np.random.default_rng(2)
    A, Bm = rng.standard_normal((200, 500)).astype(np.float32), rng.standard_normal((500, 30)).astype(np.float32)
    ref = A.astype(np.float64) @ Bm.astype(np.float64)
    err = np.max(np.abs(B4._mm32(A, Bm) - ref) / (np.abs(A).astype(np.float64) @ np.abs(Bm)))
    assert err < 500 * B4.U32


# ----------------------------------------------------------------------------------------------- accuracy
@pytest.mark.parametrize("k", [4, 16])
@pytest.mark.parametrize("gap", [0.5, 0.8, 0.95])
def test_cold_start_gaps(k, gap):
    eu, ev, so, s, info = check(make(300, 700, k, gap, kt=10, kappa=1e4, seed=k), k)
    RESULTS[f"cold_k{k}_gap{gap}"] = dict(sinU=eu, sinV=ev, est=info["est"], iters=info["iters"])
    assert max(eu, ev) < TOL
    assert info["certified"] and info["est"] >= 0.5 * max(eu, ev)                  # est is an upper-type estimate
    assert np.max(np.abs(s / so[:k] - 1)) < 1e-6


@pytest.mark.parametrize("kt,gap", [(1e2, 0.95), (1e4, 0.8)])
def test_kappa_up_to_1e4_in_top_block(kt, gap):
    eu, ev, so, s, info = check(make(300, 700, 4, gap, kt=kt, kappa=kt * 1e2, seed=5), 4)
    RESULTS[f"kappa_top{kt:.0e}_gap{gap}"] = dict(sinU=eu, sinV=ev, est=info["est"], S=info["slices"])
    assert max(eu, ev) < TOL and info["slices"] >= 4


def test_three_slices_are_not_enough_at_high_kappa():                                 # MEASURED kill of S = 3
    eu, ev, *_ = check(make(300, 700, 16, 0.8, kt=1e3, seed=7), 16, slices=3)
    eu4, ev4, *_ = check(make(300, 700, 16, 0.8, kt=1e3, seed=7), 16)
    RESULTS["S3_vs_auto_kt1e3"] = dict(S3=max(eu, ev), auto=max(eu4, ev4))
    assert max(eu, ev) > TOL > max(eu4, ev4)


def test_nondivisible_shapes():
    for m, n in ((257, 1031), (129, 300)):
        eu, ev, *_ = check(make(m, n, 4, 0.8, kt=100, seed=m), 4)
        assert max(eu, ev) < TOL, (m, n, eu, ev)


@pytest.mark.parametrize("rank", [17, 20])
def test_rank_deficient_tail(rank):
    eu, ev, so, s, info = check(make(300, 700, 16, 0.8, kt=10, rank=rank, seed=rank), 16)
    assert max(eu, ev) < TOL and info["certified"]


def test_incremental_update():
    G = make(300, 700, 16, 0.8, kt=10, seed=11)
    U, V, s, info = B4.topk_subspace(G, 16, seed=0)
    rng = np.random.default_rng(3)
    for rel in (1e-5, 1e-3, 1e-1):
        E = rng.standard_normal(G.shape)
        G1 = (G + E * (rel * s[-1] / np.linalg.norm(E, 2))).astype(np.float32)
        Ue, so, Ve = oracle(G1, 16)
        U1, V1, s1, inf1 = B4.update_subspace(G1, info["U_block"], info["V_block"], 16, seed=0)
        e = max(sint(Ue, U1), sint(Ve, V1))
        RESULTS[f"update_rel{rel:.0e}"] = dict(sin0=sint(Ve, V), sin=e, iters=inf1["iters"], cold=info["iters"])
        assert e < TOL and inf1["certified"] and inf1["iters"] < info["iters"]
        assert inf1["iters"] <= B4.iterations_needed(so[15], so[16], sint(Ve, V)) + 3    # gap guard bounds it


def test_failure_mode_no_gap_is_reported():
    G = make(300, 700, 4, 1.0, kt=10, seed=13)                                      # s_5 = s_4: no gap
    eu, ev, so, s, info = check(G, 4, max_iter=40)
    RESULTS["no_gap"] = dict(sinU=eu, est=info["est"], certified=info["certified"], q_guard=info["q_guard"])
    assert not info["certified"] and info["est"] > TOL and info["q_guard"] == B4.MAX_ITER


def test_flat_tail_needs_oversampling_beyond_cluster():                              # MEASURED
    G = make(300, 700, 16, 0.95, kt=10, flat=24, seed=17)
    eu, ev, so, s, info = check(G, 16, p=32)
    RESULTS["flat24_p32"] = dict(sin=max(eu, ev), est=info["est"], iters=info["iters"])
    assert max(eu, ev) < TOL


# ----------------------------------------------------------------------------------------------- timing + table
def test_warm_update_probe_wrapper_kills_false_certificate():
    """Hunter W4-K1c: dG = sigma u v^T (v in null(G), u perp U_block, sigma = 1.5 s_k) leaves the warm block an
    invariant pair of G1: raw update_subspace certifies sin-theta = 1.  The documented warm entry point
    impl/subspace_probe.update_subspace_probed detects the hidden direction (complement probe) and returns the right subspace;
    on an ordinary update the probe passes (mu <= tau) at <= 10% extra (1,8,7) FLOPs."""
    import subspace_probe as P
    k = 4
    G = make(300, 700, k, 0.8, 10, 1e4, seed=5)
    info = B4.topk_subspace(G, k, seed=0)[3]
    Vt = np.linalg.svd(G.astype(np.float64), full_matrices=True)[2]
    Ub = info["U_block"].astype(np.float64)
    u = np.random.default_rng(1).standard_normal(300)
    u -= Ub @ np.linalg.lstsq(Ub, u, rcond=None)[0]
    G1 = (G + 1.5 * info["sigma"][k - 1] * np.outer(u / np.linalg.norm(u), Vt[303])).astype(np.float32)
    Ue, so, Ve = oracle(G1, k)
    U, V, s, i = B4.update_subspace(G1, None, info["V_block"], k, seed=0)
    assert i["certified"] and sint(Ue, U) > 0.5                                  # the inherited false certificate
    U, V, s, i = P.update_subspace_probed(G1, None, info["V_block"], k, seed=0)
    assert i["certified"] and max(sint(Ue, U), sint(Ve, V)) < TOL and not i["probe"][0][2]
    E = np.random.default_rng(3).standard_normal(G.shape)
    G2 = (G + E * (1e-3 * info["sigma"][k - 1] / np.linalg.norm(E, 2))).astype(np.float32)
    i0 = B4.update_subspace(G2, None, info["V_block"], k, seed=0)[3]
    U, V, s, i = P.update_subspace_probed(G2, None, info["V_block"], k, seed=0)
    Ue, so, Ve = oracle(G2, k)
    assert i["certified"] and i["probe"][0][2] and max(sint(Ue, U), sint(Ve, V)) < TOL
    assert i["gemm_flops_187"] <= 1.10 * i0["gemm_flops_187"]


_FLAT = {}


def flat_complement(alpha=1.02, beta=0.95, J=190, vseed=3005, orth_fixed=False, m=300, n=700, k=4, R=100):
    """Hunter wave-5 B4-K5/K6 construction at suite size (kills/wave5_hunter/break_B4_probe_flat.py): rank-R base G0
    (top 1..0.1, shoulder .09-.085, geometric tail), previous state = its exact top-l pair (l = 20); G1 = G0 + alpha
    theta_k u1 v1^T + sum_{j>=2} beta tau u_j v_j^T, u_j in null(G0^T), v_j in null(G0): a hidden direction above
    theta_k behind a flat complement cluster just below tau.  orth_fixed: v1 orthogonal to the wave-4 probe's fixed
    start blocks (K6).  Wave-4 code: false certificates (sin-theta = 1) in 12/16 vseeds for B4/B10/B12, incl. 3005."""
    if not _FLAT:
        rng = np.random.default_rng(11)
        top = 10.0 ** (-np.arange(k) / (k - 1))
        sh = np.linspace(0.9, 0.85, 20) * top[-1]
        tail = sh[-1] * 0.98 * (1e-4 / (sh[-1] * 0.98)) ** (np.arange(R - k - 20) / (R - k - 21))
        s = np.concatenate([top, sh, tail])
        A, Bm = np.linalg.qr(rng.standard_normal((m, m)))[0], np.linalg.qr(rng.standard_normal((n, n)))[0]
        G0 = ((A[:, :R] * s) @ Bm[:, :R].T).astype(np.float32)
        info = dict(U_block=A[:, :20].astype(np.float32), V_block=Bm[:, :20].astype(np.float32),
                    sigma=s[:20].astype(np.float32))
        _FLAT.update(G0=G0, info=info, UL=A[:, R:], VR=Bm[:, R:])
    G0, info, UL, VR = _FLAT["G0"], _FLAT["info"], _FLAT["UL"], _FLAT["VR"]
    sig = info["sigma"].astype(np.float64)
    r2 = np.random.default_rng(vseed)
    Uj = UL @ np.linalg.qr(r2.standard_normal((UL.shape[1], J)))[0]
    C = r2.standard_normal((VR.shape[1], J))
    if orth_fixed:
        Om = np.concatenate([np.random.default_rng(a + 7919).standard_normal((n, 6)) for a in range(3)], axis=1)
        Qc = np.linalg.qr(VR.T @ Om)[0]
        C[:, 0] -= Qc @ (Qc.T @ C[:, 0])
    w = np.full(J, beta * 0.5 * (sig[k - 1] + sig[-1]))
    w[0] = alpha * sig[k - 1]
    return G0, info, (G0.astype(np.float64) + (Uj * w) @ (VR @ np.linalg.qr(C)[0]).T).astype(np.float32)


def rotated_tail(m=300, n=700, k=4, g=0.9, decay=0.999, seed=914):
    """Hunter wave-5 B10-K7 case (B) (kills/wave5_hunter/break_B10_warm_floor.py): top-k shared, fresh tail vectors."""
    rng = np.random.default_rng(seed)
    r = min(m, n)
    s = np.concatenate([np.ones(k), np.maximum(g * decay ** np.arange(r - k), 1e-4)])
    A, Bm = np.linalg.qr(rng.standard_normal((m, m)))[0], np.linalg.qr(rng.standard_normal((n, n)))[0]
    G0 = (A[:, :r] * s) @ Bm[:, :r].T
    A[:, k:] = A[:, k:] @ np.linalg.qr(rng.standard_normal((m - k, m - k)))[0]
    Bm[:, k:] = Bm[:, k:] @ np.linalg.qr(rng.standard_normal((n - k, n - k)))[0]
    return G0.astype(np.float32), ((A[:, :r] * s) @ Bm[:, :r].T).astype(np.float32)


def test_probe_miss_bound_lemma_and_beta_tail():
    """THM-B4 probe lemma (PROVEN, exact arithmetic, gap-free): lambda_1(B) >= theta^2 and a degree-j block-Krylov top
    Ritz value mu imply cos^2(v_1, range Omega) <= miss_eps(mu^2/theta^2, j).  Checked as a deterministic implication on
    float64 Krylov runs (B = diag, hidden top + flat cluster just below); eps_star against the exact Beta cdf."""
    import subspace_probe as P
    from scipy.stats import beta as beta_dist
    for N, r in ((240, 6), (700, 6), (1011, 6), (300, 4)):
        assert beta_dist.cdf(P.eps_star(N, r, 1e-6), r / 2, (N - r) / 2) <= 1e-6
    rng, N, r, worst = np.random.default_rng(0), 240, 6, 0.0
    for w, lc in ((150, 0.93), (30, 0.97), (1, 0.5)):
        lam = np.concatenate([[1.0], np.full(w, lc * lc), rng.uniform(0, lc * lc, N - 1 - w)])
        for _ in range(12):
            K = np.linalg.qr(rng.standard_normal((N, r)))[0]
            cos2 = float(np.sum(K[0] ** 2))                                          # v_1 = e_1
            for j in range(1, 9):
                W = lam[:, None] * K[:, -r:]
                for _ in range(2):
                    W -= K @ (K.T @ W)
                K = np.hstack([K, np.linalg.qr(W)[0]])
                mu2 = np.linalg.eigvalsh(K.T @ (lam[:, None] * K))[-1]
                worst = max(worst, cos2 / P.miss_eps(mu2, j))
    RESULTS["probe_lemma_worst_ratio"] = worst
    assert worst <= 1.0


def test_probe_flat_complement_cluster_k5():
    """Kill B4-K5: hidden direction at 1.02 theta_k behind 189 complement directions at 0.95 tau (both in the old null
    spaces).  The raw warm update certifies sin-theta = 1; the wave-4 probe (q = 4 block power, fixed seed) passed it.
    The certified probe (block Krylov + gap-free miss bound) must not pass: it fails (mu > tau) at degree <= 16."""
    import subspace_probe as P
    k = 4
    G0, info, G1 = flat_complement()
    Ue, so, Ve = oracle(G1, k)
    U, V, s, raw = B4.update_subspace(G1, None, info["V_block"], k, seed=0)
    assert raw["certified"] and sint(Ue, U) > 0.5                                    # the break exists for raw B4
    d = {}
    mu, tau, Y, pf = P.complement_probe(G1, raw["V_block"], raw["sigma"][k - 1], raw["sigma"][-1], sigma=raw["sigma"],
                                        detail=d)                                    # production default: OS entropy
    assert d["verdict"] == "fail" and mu > tau, d
    U, V, s, i = P.update_subspace_probed(G1, None, info["V_block"], k, seed=0)
    e = max(sint(Ue, U), sint(Ve, V))
    RESULTS["k5_flat"] = dict(e=e, certified=i["certified"], probe=i["probe"], detail=i["probe_detail"])
    assert not i["probe"][0][2] and (e < TOL if i["certified"] else (e < TOL or i["est"] == np.inf)), RESULTS["k5_flat"]


def test_probe_fresh_entropy_and_seed_aware_input_k6():
    """Kill B4-K6: the wave-4 probe drew Omega = default_rng(seed + attempt + 7919), seed = 0: v1 orthogonal to those
    blocks was certified with sin-theta = 1.  Now Omega comes from fresh OS entropy per call (seed=None); explicit seeds
    reproduce.  The miss probability is over the probe's randomness for inputs chosen independently of it."""
    import subspace_probe as P
    k = 4
    G0, info, G1 = flat_complement(alpha=1.5, J=1, vseed=7, orth_fixed=True)
    Ue, so, Ve = oracle(G1, k)
    U, V, s, i = P.update_subspace_probed(G1, None, info["V_block"], k)             # default: fresh entropy
    e = max(sint(Ue, U), sint(Ve, V))
    RESULTS["k6_seed_aware"] = dict(e=e, certified=i["certified"], probe=i["probe"])
    assert not i["probe"][0][2] and i["certified"] and e < TOL, RESULTS["k6_seed_aware"]
    th = (info["sigma"][k - 1], info["sigma"][-1])
    Ys = [P.complement_probe(G0, info["V_block"], *th, q=1, seed=sd)[2] for sd in (None, None, 7, 7)]
    assert not np.array_equal(Ys[0], Ys[1]) and np.array_equal(Ys[2], Ys[3])


def test_probe_uncertified_branch_recovers():
    """Hunter wave-5 recovery gap: the raw warm update stops UNcertified with est = 1.1e-6 <= 100 tol on a wrong block;
    the probe fails early (j = 1, mu = 0.98 theta_k: above tau, not yet above theta_k).  That branch used to return the
    wrong subspace with est = inf; it now takes the certified branch's recovery (probe directions -> rerun -> cold)."""
    import subspace_probe as P
    k = 4
    G0, info, G1 = flat_complement(alpha=1.5, orth_fixed=True)
    Ue, so, Ve = oracle(G1, k)
    U, V, s, raw = B4.update_subspace(G1, None, info["V_block"], k, seed=0)
    assert not raw["certified"] and raw["est"] <= P.EST_PROBE * TOL and sint(Ue, U) > 0.5
    U, V, s, i = P.update_subspace_probed(G1, None, info["V_block"], k, seed=0)
    e = max(sint(Ue, U), sint(Ve, V))
    RESULTS["uncertified_recovery"] = dict(e=e, certified=i["certified"], probe=i["probe"], cold=i["cold_restart"])
    assert not i["probe"][0][2] and i["probe_detail"][0]["mu_obs"] < raw["sigma"][k - 1]       # the early fail
    assert e < TOL and i["certified"] and (len(i["probe"]) >= 2 or i["cold_restart"]), RESULTS["uncertified_recovery"]


def test_production_timing_and_cost_table():
    m, n, k = 1024, 4096, 16
    G = make(m, n, k, 0.8, kt=10, seed=3)
    t = time.perf_counter()
    Uo, so, Vto = np.linalg.svd(G.astype(np.float64), full_matrices=False)
    t_svd = time.perf_counter() - t
    t = time.perf_counter()
    U, V, s, info = B4.topk_subspace(G, k, seed=0)
    t_ours = time.perf_counter() - t
    e = max(sint(Uo[:, :k], U), sint(Vto[:k].T, V))
    model = run_cost(m, n, k, info["iters_coarse"], info["iters"] - info["iters_coarse"], info["slices"])
    assert e < TOL and abs(model["gemm187_flops"] / info["gemm_flops_187"] - 1) < 0.35
    tab = table()
    guard = {(r["n"], r["k"]): r["use_svdfree"] for r in tab}
    assert guard[(1024, 4)] and guard[(1024, 16)] and not guard[(1024, 64)]          # zero-regression guard
    out = dict(problem="B4", machine_note="shared CPU, OMP_NUM_THREADS=1, numpy simulation of (1,8,7) engine",
               production=dict(m=m, n=n, k=k, t_svd64_s=t_svd, t_svdfree_s=t_ours, sin_theta=e,
                               iters=info["iters"], iters_coarse=info["iters_coarse"], slices=info["slices"],
                               gemm187_flops_measured=info["gemm_flops_187"], model=model),
               cost_table_cold_q8_18=tab, cost_table_warm_q0_11=table(0, 11, (16,)), accuracy=RESULTS)
    path = os.path.join(ROOT, "benchmarks", "b4_subspace", "results.json")
    with open(path, "w") as f:
        json.dump(out, f, indent=1, default=float)
