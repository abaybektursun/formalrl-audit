"""Gate-2 verification for THM-B10 (Chebyshev-filtered fine phase for SVD-free top-k subspaces, on top of THM-B4).

    OMP_NUM_THREADS=1 python -m pytest -q verify/test_thm_b10_chebyshev_subspace_tracking.py

Tests impl/b10_chebyshev_subspace_tracking.py directly against a binary64 SVD oracle of the binary32 input G and
against impl/b4 (GEMM counts from the info counters: gemm_flops_187 = all (1,8,7) G-product FLOPs, both phases).
Writes measured accuracy/ratios + the N = 1024..32768 cost table to benchmarks/b10_subspace/results.json.
"""
import json
import os
import sys

os.environ["OMP_NUM_THREADS"] = os.environ["OPENBLAS_NUM_THREADS"] = "1"   # B4 iteration counts depend on BLAS threads
HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path[:0] = [os.path.join(ROOT, "impl"), os.path.join(ROOT, "benchmarks", "b10_subspace"), HERE]

import numpy as np  # noqa: E402
import pytest  # noqa: E402

import b4_svdfree_subspace_tracking as B4  # noqa: E402
import b10_chebyshev_subspace_tracking as B10  # noqa: E402
import subspace_probe as P  # noqa: E402
from cost_table import table  # noqa: E402
from test_thm_b4_svdfree_subspace_tracking import (flat_complement, make, oracle, rotated_tail,  # noqa: E402
                                                   sint)  # shared spectra + oracle

TOL = 1e-6
RESULTS = {}
_COLD = {}


def cold11():                                           # one shared cold run (update + large-update tests)
    if not _COLD:
        G = make(300, 700, 16, 0.8, kt=10, seed=11)
        _COLD["v"] = (G, B10.topk_subspace_cheb(G, 16, seed=0))
    return _COLD["v"]


def both(G, k, **kw):
    kw.setdefault("seed", 0)                          # production default: fresh OS entropy; tests pin it
    Ue, so, Ve = oracle(G, k)
    U4, V4, s4, i4 = B4.topk_subspace(G, k, **kw)
    U, V, s, i = B10.topk_subspace_cheb(G, k, **kw)
    e4, e = max(sint(Ue, U4), sint(Ve, V4)), max(sint(Ue, U), sint(Ve, V))
    l = len(i4["sigma"])
    return dict(e4=e4, e=e, it4=i4["iters"], it=i["iters"], est=i["est"], S=i["slices"], cyc=i["cycles"],
                rho_eff=float((so[l] / so[k - 1]) ** 2), method=i["method"], stalled=i["stalled"],
                certified4=i4["certified"],
                ratio=i4["gemm_flops_187"] / i["gemm_flops_187"], relS=float(np.max(np.abs(s / so[:k] - 1))),
                certified=i["certified"], qg=B10.degrees_needed(so[k - 1], so[len(i["sigma"])], 1.0, TOL))


# ----------------------------------------------------------------------------------------------- PROVEN floor
def test_fejer_identity_noisy_floor_equals_plain_floor():
    """(x - 1)[d + 2 sum_{j<d} (d - j) T_j(x)] = T_d(x) - 1  =>  F_d = delta/(1 - b/s_k^2) for every d (THM-B10 L2);
    storage-type noise: sum_j (d - j) T_{j+1}(g)/(T_d(g) - 1) <= 1/(1 - rho)."""
    for x in np.linspace(1.001, 60.0, 41):
        for d in range(1, 17):
            T = [np.cosh(j * np.arccosh(x)) for j in range(d + 2)]
            lhs = (x - 1) * (d + 2 * sum((d - j) * T[j] for j in range(1, d)))
            assert abs(lhs - (T[d] - 1)) <= 1e-11 * T[d]
            rho = 2 / (x + 1)
            assert sum((d - j) * T[j + 1] for j in range(d)) / (T[d] - 1) <= 1 / (1 - rho) * (1 + 1e-12)


def test_degree_guard_beats_plain_count():
    for rho in (0.3, 0.5, 0.64, 0.81, 0.9, 0.95):
        q4, q10 = B4.iterations_needed(1, np.sqrt(rho)), B10.degrees_needed(1, np.sqrt(rho))
        assert q4 >= 1.5 * q10 if rho >= 0.5 else q4 >= 1.3 * q10, (rho, q4, q10)
    assert B10.degrees_needed(1, 1) == B4.MAX_ITER


# ----------------------------------------------------------------------------------------------- accuracy + ratio
@pytest.mark.parametrize("k", [4, 16])
@pytest.mark.parametrize("gap", [0.8, 0.9, 0.95])
def test_cold_start_gaps_ratio(k, gap):
    r = both(make(300, 700, k, gap, kt=10, kappa=1e4, seed=k), k)
    RESULTS[f"cold_k{k}_gap{gap}_kappa1e4"] = r
    assert r["e"] < TOL and r["relS"] < 1e-6 and r["certified"] and r["est"] >= 0.5 * r["e"]
    assert r["ratio"] >= 1.5, r                                                       # >= 1.5x fewer GEMM FLOPs
    assert r["it"] <= r["qg"] + 4                                                     # degree guard (+ est lag/floor)


@pytest.mark.parametrize("gap", [0.8, 0.95])
def test_production_like_tail(gap):                     # kappa = 1e2 at 300x700 ~ tail decay of N = 4096, kappa = 1e4
    r = both(make(300, 700, 16, gap, kt=10, kappa=1e2, seed=16), 16)
    RESULTS[f"cold_k16_gap{gap}_kappa1e2"] = r
    assert r["e"] < TOL and r["ratio"] >= 1.8, r


@pytest.mark.parametrize("kt,gap", [(1e4, 0.8)])         # kappa_top = 1e2, gap 0.95: 2.13 (results_measured.json)
def test_kappa_top_up_to_1e4(kt, gap):                  # pair rotation keeps columns Ritz-aligned: no blow-up
    r = both(make(300, 700, 4, gap, kt=kt, kappa=kt * 1e2, seed=5), 4)
    RESULTS[f"kappa_top{kt:.0e}_gap{gap}"] = r
    assert r["e"] < TOL and r["S"] >= 4 and r["ratio"] >= 1.5, r


def test_flat_tail_without_extra_oversampling():
    """24 values equal to s_{k+1}, gap 0.95, p = 16 < cluster: B4 reaches only 2e-6 in 127 iterations (KILL B4-K3);
    B10 reaches < 1e-6 with p = 16 and beats B4's passing configuration (p = 32) in GEMM FLOPs."""
    G = make(300, 700, 16, 0.95, kt=10, flat=24, seed=17)
    Ue, so, Ve = oracle(G, 16)
    U, V, s, i = B10.topk_subspace_cheb(G, 16, seed=0)
    e = max(sint(Ue, U), sint(Ve, V))
    U4, V4, s4, i4 = B4.topk_subspace(G, 16, p=32, seed=0)
    RESULTS["flat24"] = dict(e_b10_p16=e, it_b10=i["iters"], est=i["est"], it_b4_p32=i4["iters"],
                             ratio_vs_b4_p32=i4["gemm_flops_187"] / i["gemm_flops_187"])
    assert e < TOL and i["iters"] <= 40 and RESULTS["flat24"]["ratio_vs_b4_p32"] >= 1.0


def test_nondivisible_shapes():
    for m, n in ((257, 1031), (129, 300)):
        r = both(make(m, n, 4, 0.8, kt=100, seed=m), 4)
        RESULTS[f"nondiv_{m}x{n}"] = r                 # 129x300: est lands at 2.6e-7 vs tol/4 -> 1 extra degree
        assert r["e"] < TOL and r["ratio"] >= (1.5 if m > 200 else 1.3), (m, n, r)


@pytest.mark.parametrize("k,rank", [(4, 6), (16, 17), (16, 20)])
def test_rank_deficient_block_is_exactly_b4(k, rank):   # theta_l = 0 after B4's iteration 0 -> B4's loop continued
    G = make(300, 700, k, 0.8, kt=10, rank=rank, seed=4 if rank == 6 else rank)    # (4, 6) = hunter K4 case (b)
    U4, V4, s4, i4 = B4.topk_subspace(G, k, seed=0)
    U, V, s, i = B10.topk_subspace_cheb(G, k, seed=0)
    assert i["method"] == "b4" and np.array_equal(U, U4) and np.array_equal(V, V4) and np.array_equal(s, s4)
    assert i["gemm_flops_187"] == i4["gemm_flops_187"] and i["iters"] == i4["iters"] and i["est"] == i4["est"]
    Ue, so, Ve = oracle(G, k)
    RESULTS[f"rank{rank}_k{k}"] = dict(e=max(sint(Ue, U), sint(Ve, V)), ratio=1.0, it=i["iters"])
    assert RESULTS[f"rank{rank}_k{k}"]["e"] < TOL and i["certified"]


def spec_mk(kind, m, n, k, gap, kt, kappa, r, extra, seed):   # hunter W4 spectra (cliff / flat), exact copy
    top = float(kt) ** (-np.arange(k) / max(k - 1, 1))
    s1 = top[-1] * gap
    if kind == "flat":
        tail = np.concatenate([np.full(extra, s1), s1 * ((1 / kappa) / s1) ** (np.arange(r - k - extra)
                                                                                 / max(r - k - extra - 1, 1))])
    else:
        tail = np.concatenate([s1 * 0.999 ** np.arange(extra), np.full(r - k - extra, kappa)])
    s, rng = np.concatenate([top, tail]), np.random.default_rng(seed)
    A, Bm = np.linalg.qr(rng.standard_normal((m, len(s))))[0], np.linalg.qr(rng.standard_normal((n, len(s))))[0]
    return ((A * s) @ Bm.T).astype(np.float32)


def test_never_more_products_than_b4_cliff_nogap_giveup():
    """Hunter W4: cliff (block filled by a cluster below s_{k+1}, tail 1e-6: rho_eff ~1e-10 << rho_hat), no-gap rank-l
    flat (K1d ii), give-up flat30 (gap 0.99).  B4's iterations 0-2 run verbatim; the filter is taken only if the observed
    plain contraction exceeds cheb_rate(rho_hat) with > 4 plain iterations to go; fine cycles must deliver >= 75% of
    their predicted log T_d gain; stall exit after 3 fine degrees (Z-side estimate)."""
    for name, G, k in (("cliff_k4", spec_mk("cliff", 300, 700, 4, 0.8, 10, 1e-6, 300, 16, 1), 4),
                       ("nogap_rank32_k16", spec_mk("flat", 257, 1031, 16, 0.98, 10, 100, 32, 15, 204), 16),
                       ("giveup_flat30", make(300, 700, 4, 0.99, kt=10, flat=30, seed=9), 4)):
        r = both(G, k)
        RESULTS[name] = r
        assert r["ratio"] >= 1.0 and not (r["certified"] and r["e"] > TOL), (name, r)
        assert r["e"] <= max(TOL, 1.05 * r["e4"]) and (r["certified"] or not r["certified4"]), (name, r)
    for k, gap, amp in ((4, 0.8, 0.1), (4, 0.9, 0.3)):            # hunter K1b warm cliff vs B4's (probed) warm path
        G = spec_mk("cliff", 300, 700, k, gap, 10, 1e-6, 300, 16, 1)
        i0 = B4.topk_subspace(G, k, seed=0)[3]
        dG = np.random.default_rng(100).standard_normal(G.shape)
        G1 = (G + dG * (amp * i0["sigma"][k] / np.linalg.norm(dG, 2))).astype(np.float32)
        i4 = P.update_subspace_probed(G1, None, i0["V_block"], k, seed=0)[3]
        U, V, s, i = B10.update_subspace_cheb(G1, None, i0["V_block"], k, seed=0)
        Ue, so, Ve = oracle(G1, k)
        RESULTS[f"cliff_warm_k{k}_amp{amp}"] = dict(ratio=i4["gemm_flops_187"] / i["gemm_flops_187"], it=i["iters"],
                                                     it4=i4["iters"], e=max(sint(Ue, U), sint(Ve, V)))
        assert RESULTS[f"cliff_warm_k{k}_amp{amp}"]["ratio"] >= 1.0 and RESULTS[f"cliff_warm_k{k}_amp{amp}"]["e"] < TOL


def test_warm_probe_kills_false_certificate():
    """Hunter K1c: dG = sigma u v^T, v in null(G), u perp U_block, sigma = 1.5 / 1.1 s_k: the warm block is an invariant
    pair of G1 (est ~u32) but misses the new top direction.  The complement probe (subspace_probe) detects it, the update is
    rerun with the probe directions in the block: correct subspace, certified; B4's documented entry point likewise."""
    for k, gap, sig in ((4, 0.8, 1.5), (4, 0.95, 1.1)):
        G = make(300, 700, k, gap, 10, 1e4, seed=5)
        info = B10.topk_subspace_cheb(G, k, seed=0)[3]
        Vt = np.linalg.svd(G.astype(np.float64), full_matrices=True)[2]
        Ub = info["U_block"].astype(np.float64)
        u = np.random.default_rng(1).standard_normal(300)
        u -= Ub @ np.linalg.lstsq(Ub, u, rcond=None)[0]
        G1 = (G + sig * info["sigma"][k - 1] * np.outer(u / np.linalg.norm(u), Vt[303])).astype(np.float32)
        Ue, so, Ve = oracle(G1, k)
        for name, f in (("b10", B10.update_subspace_cheb), ("b4_probed", P.update_subspace_probed)):
            U1, V1, s1, i1 = f(G1, info["U_block"], info["V_block"], k, seed=0)
            e = max(sint(Ue, U1), sint(Ve, V1))
            RESULTS[f"spike_{name}_k{k}_gap{gap}"] = dict(e=e, cert=i1["certified"], probe=i1["probe"])
            assert e < TOL and i1["certified"] and i1["probe"] and not i1["probe"][0][2], (name, e, i1["probe"])
    k = 16                                              # hunter k = 16 (wave 4: est = inf; wave 5: certified)
    G = make(300, 700, k, 0.8, 10, 1e4, seed=5)
    info = B10.topk_subspace_cheb(G, k, seed=0)[3]
    Vt = np.linalg.svd(G.astype(np.float64), full_matrices=True)[2]
    Ub = info["U_block"].astype(np.float64)
    u = np.random.default_rng(1).standard_normal(300)
    u -= Ub @ np.linalg.lstsq(Ub, u, rcond=None)[0]
    G1 = (G + 1.5 * info["sigma"][k - 1] * np.outer(u / np.linalg.norm(u), Vt[303])).astype(np.float32)
    Ue, so, Ve = oracle(G1, k)
    U1, V1, s1, i1 = B10.update_subspace_cheb(G1, info["U_block"], info["V_block"], k, seed=0)
    e = max(sint(Ue, U1), sint(Ve, V1))
    RESULTS["spike_b10_k16"] = dict(e=e, est=i1["est"], probe=i1["probe"], certified=i1["certified"])
    assert e < TOL if i1["certified"] else (e < TOL or (i1["probe_failed"] and i1["est"] == np.inf)), (e, i1["est"])


def test_warm_floor_guard_k7_and_flat_complement_k5():
    """Kill B10-K7: a warm update at the precision floor (est_2/est_1 = 0.92, est_2 = 0.9 tol): the wave-4 regime
    decision filtered, cost 0.908 of probed B4 and lost B4's certificate (est 1.23e-6).  Guard est_2 > EST_ROOM tol ->
    B4's loop: bit-identical run and cost, same certificate.  Kill B4-K5 through B10's entry point: no false
    certificate."""
    k = 4
    G0, G1 = rotated_tail()
    i0 = B4.topk_subspace(G0, k, seed=0)[3]
    i4 = P.update_subspace_probed(G1, i0["U_block"], i0["V_block"], k, seed=0)[3]
    U, V, s, i = B10.update_subspace_cheb(G1, i0["U_block"], i0["V_block"], k, seed=0)
    RESULTS["k7_rotated_tail"] = dict(ratio=i4["gemm_flops_187"] / i["gemm_flops_187"], cert4=i4["certified"],
                                      cert=i["certified"], method=i["method"], est_hist=i["est_hist"][:3])
    assert i["method"] == "b4" and i["est_hist"][1] <= B10.EST_ROOM * TOL, RESULTS["k7_rotated_tail"]
    assert i["gemm_flops_187"] == i4["gemm_flops_187"] and i["certified"] == i4["certified"] and i4["certified"]
    G0, info, G1 = flat_complement()
    Ue, so, Ve = oracle(G1, k)
    assert B10._update_raw(G1, None, info["V_block"], k, seed=0)[3]["certified"]   # raw B10: certifies sin-theta = 1
    U, V, s, i = B10.update_subspace_cheb(G1, None, info["V_block"], k, seed=0)
    e = max(sint(Ue, U), sint(Ve, V))
    RESULTS["k5_flat_b10"] = dict(e=e, certified=i["certified"], probe=i["probe"])
    assert not i["probe"][0][2] and (e < TOL if i["certified"] else i["est"] == np.inf or e < TOL), i


def test_incremental_update():
    G, (U, V, s, info) = cold11()
    rng = np.random.default_rng(3)
    for rel in (1e-5, 1e-3, 1e-1):
        E = rng.standard_normal(G.shape)
        G1 = (G + E * (rel * s[-1] / np.linalg.norm(E, 2))).astype(np.float32)
        Ue, so, Ve = oracle(G1, 16)
        U1, V1, s1, i1 = B10.update_subspace_cheb(G1, info["U_block"], info["V_block"], 16, seed=0)
        U4, V4, s4, i4 = P.update_subspace_probed(G1, info["U_block"], info["V_block"], 16, seed=0)   # B4 warm entry
        e, e0 = max(sint(Ue, U1), sint(Ve, V1)), sint(Ve, V)
        RESULTS[f"update_rel{rel:.0e}"] = dict(sin0=e0, sin=e, iters=i1["iters"], iters_b4=i4["iters"],
                                              ratio=i4["gemm_flops_187"] / i1["gemm_flops_187"])
        assert e < TOL and i1["certified"] and i1["iters"] < info["iters"]
        assert i1["iters"] <= B10.degrees_needed(so[15], so[32], e0) + 4
        assert i4["gemm_flops_187"] >= i1["gemm_flops_187"] * (1.0 if rel < 1e-2 else 1.2)


def test_guard_fallback_is_exactly_b4_and_small_gap_no_regression():
    G = make(100, 300, 16, 0.8, kt=10, seed=2)          # l = 32 > m/4: shape guard delegates to B4
    assert not B10.use_filter(100, 300, 16)
    U, V, s, i = B10.topk_subspace_cheb(G, 16, seed=0)
    U4, V4, s4, i4 = B4.topk_subspace(G, 16, seed=0)
    assert i["method"] == "b4" and np.array_equal(U, U4) and i["gemm_flops_187"] == i4["gemm_flops_187"]
    r = both(make(300, 700, 4, 0.5, kt=10, seed=4), 4)  # gap 0.5: plain iteration already fast, filter still >= 1
    RESULTS["cold_k4_gap0.5"] = r                       # (k = 16: 1.28, benchmarks/b10_subspace/results_measured.json)
    assert r["e"] < TOL and r["ratio"] >= 1.0, r


def test_adversarial_cluster_rankdef_kappa_and_large_update():           # hunter K4 checklist
    k, top = 4, 10.0 ** (-np.arange(4) / 3)
    s = np.concatenate([top, top[-1] * (1 - 1e-3) * np.ones(3), top[-1] * 0.8 * 0.977 ** np.arange(293)])
    rng = np.random.default_rng(0)
    A, Bm = np.linalg.qr(rng.standard_normal((300, 300)))[0], np.linalg.qr(rng.standard_normal((700, 300)))[0]
    r = both(((A * s) @ Bm.T).astype(np.float32), k, max_iter=60)    # relgap 1e-3: floor ~u32/relgap > tol
    RESULTS["cluster_relgap1e-3"] = r
    assert not r["certified"] and r["e"] < 3e-5 and r["ratio"] >= 1.3   # reported (not claimed), no worse than B4
    r = both(make(300, 700, 4, 0.8, kt=1e4, kappa=1e6, rank=20, seed=3), 4)   # theta_l = 0 -> b floor guard
    RESULTS["kt1e4_rank20"] = r
    assert r["e"] < TOL and r["certified"]
    G, (U, V, s0, inf) = cold11()
    E = np.random.default_rng(4).standard_normal(G.shape)
    G1 = (G + E * (0.5 * s0[-1] / np.linalg.norm(E, 2))).astype(np.float32)   # ||dG|| = 2.5 (s_k - s_k+1)
    Ue, so, Ve = oracle(G1, 16)
    U1, V1, s1, i1 = B10.update_subspace_cheb(G1, inf["U_block"], inf["V_block"], 16, seed=0)
    i4 = P.update_subspace_probed(G1, inf["U_block"], inf["V_block"], 16, seed=0)[3]
    RESULTS["update_dG_0.5sk"] = dict(e=max(sint(Ue, U1), sint(Ve, V1)), ratio=i4["gemm_flops_187"] / i1["gemm_flops_187"])
    assert RESULTS["update_dG_0.5sk"]["e"] < TOL and RESULTS["update_dG_0.5sk"]["ratio"] >= 1.4


def test_speedup_scope_is_rho_eff():
    """Ratio vs rho_eff = (s_{l+1}/s_k)^2 (MEASURED threshold B4/B10 >= 1.5 for rho_eff >= 0.5), incl. the flat-top
    blocks (kappa_top = 1), the slow family below it (hunter K4 (a): rho_eff 0.23 -> 1.29, results_measured.json)."""
    extra = [(16, 0.95, 1, 1e2, 0)]                    # flat top above the threshold; full table: results_measured.json
    if not any(n.startswith("cold_k") for n in RESULTS):                      # run in isolation: graded spectra too
        extra += [(k, g, 10, 1e4, 0) for k in (4, 16) for g in (0.8, 0.9, 0.95)]
    for k, gap, kt, kappa, flat in extra:
        RESULTS[f"scope_k{k}_gap{gap}_kt{kt}_kappa{kappa:.0e}_flat{flat}"] = both(
            make(300, 700, k, gap, kt, kappa, flat=flat, seed=0 if kt == 1 and kappa > 1e3 else k + (kt == 1)), k)
    tab = sorted((r["rho_eff"], r["ratio"], name) for name, r in RESULTS.items()
                 if "rho_eff" in r and r["method"] == "cheb" and not r["stalled"])
    RESULTS["rho_eff_table"] = [dict(rho_eff=a, ratio=b, case=c) for a, b, c in tab]
    assert len(tab) >= 12 and all(b >= 1.5 for a, b, c in tab if a >= 0.5), tab
    assert all(b >= 1.1 for a, b, c in tab), tab                              # never a regression below it



# ----------------------------------------------------------------------------------------------- cost table
def test_cost_table_and_write_results():
    tab = table()
    for r in tab:
        assert r["units_ratio"] >= 1.0 - 1e-12                                       # zero regression, incl. N=1024
        if r["N"] >= 2048 and r["k"] in (4, 16):                                   # N = 2048, gap 0.8: 1.48-1.49
            assert r["gemm_ratio"] >= (1.5 if r["N"] >= 4096 or r["gap"] >= 0.9 else 1.45), r
        if r["N"] == 1024 and r["k"] == 64:
            assert r["gemm_ratio"] == 1.0                                             # l = m/2: delegated to B4
    out = dict(problem="B10", machine_note="shared CPU, OMP_NUM_THREADS=1, numpy simulation of the (1,8,7) engine",
               accuracy_and_ratio=RESULTS, cost_table=tab)
    path = os.path.join(ROOT, "benchmarks", "b10_subspace", "results.json")
    with open(path, "w") as f:
        json.dump(out, f, indent=1, default=lambda x: x.tolist() if hasattr(x, "tolist") else float(x))
