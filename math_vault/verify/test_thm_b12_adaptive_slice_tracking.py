"""Gate-2 verification for THM-B12 (adaptive per-degree slice count for the exact-tile fine phase, on top of THM-B10).

    OMP_NUM_THREADS=1 python -m pytest -q verify/test_thm_b12_adaptive_slice_tracking.py

Tests impl/b12_adaptive_slice_tracking.py directly against a binary64 SVD oracle of the binary32 input G and against
fixed-S B10 (exact_tile_gemms = slice-pair GEMMs of the fine-phase G / G^T products; gemm_flops_187 = all G products).
Writes measured ratios + the N = 1024..32768 cost table to benchmarks/b12_subspace/results.json.
"""
import json
import os
import sys

os.environ["OMP_NUM_THREADS"] = os.environ["OPENBLAS_NUM_THREADS"] = "1"   # B4 iteration counts depend on BLAS threads
HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path[:0] = [os.path.join(ROOT, "impl"), HERE]

import numpy as np  # noqa: E402
import pytest  # noqa: E402

import b10_chebyshev_subspace_tracking as B10  # noqa: E402
import b12_adaptive_slice_tracking as B12  # noqa: E402
import subspace_probe as P  # noqa: E402
from b4_svdfree_subspace_tracking import choose_slices  # noqa: E402
from test_thm_b4_svdfree_subspace_tracking import flat_complement, make, oracle, rotated_tail, sint  # noqa: E402

TOL = 1e-6
RESULTS = {}


def both(G, k, **kw):
    kw.setdefault("seed", 0)                          # production default: fresh OS entropy; tests pin it
    Ue, so, Ve = oracle(G, k)
    U0, V0, s0, i0 = B10.topk_subspace_cheb(G, k, seed=0)
    U, V, s, i = B12.topk_subspace_adaptive(G, k, **kw)
    t0, t = i0["exact_tile_gemms"], i["exact_tile_gemms"]
    return dict(e10=max(sint(Ue, U0), sint(Ve, V0)), e=max(sint(Ue, U), sint(Ve, V)), it10=i0["iters"], it=i["iters"],
                S10=i0["slices"], S=i["slices"], cert10=i0["certified"], cert=i["certified"],
                tiles_ratio=(t0 / t) if t else 1.0, flops_ratio=i0["gemm_flops_187"] / i["gemm_flops_187"],
                relS=float(np.max(np.abs(s / so[:k] - 1))), relS10=float(np.max(np.abs(s0 / so[:k] - 1))),
                method=i["method"])


# ----------------------------------------------------------------------------------------------- PROVEN rule
def test_rule_floor_fraction_monotone_and_clamp():
    """S_t in [2, S_tol]; non-increasing in est; S_t < S_tol => 2^(1-9 S_t) c ||G||_F/(s_k est (1-rho)) <= 1 (floor
    F(S_t) <= (64/c) est_t at B4's calibration); est r(rho) <= 4 tol => S_tol (certificate products)."""
    for fro in (3.0, 30.0, 300.0):
        for rho in (0.05, 0.3, 0.6, 0.9, 0.99):
            s_tol = choose_slices(fro, 1.0, rho, TOL)
            for est in np.geomspace(1e-7, 1.0, 60):
                S = B12.adaptive_slices(fro, 1.0, rho, TOL, est)
                assert B12.S_LO <= S <= s_tol
                if est * B10.cheb_rate(rho) <= B12.CLAMP * TOL:
                    assert S == s_tol
                elif B12.S_LO < S < s_tol:
                    assert 2.0 ** (1 - 9 * S) * B12.C_ADAPT * fro / (est * (1 - rho)) <= 1.0
            ests = np.geomspace(1e-7, 1.0, 60)
            Ss = [B12.adaptive_slices(fro, 1.0, rho, TOL, e) for e in ests]
            assert all(a >= b for a, b in zip(Ss, Ss[1:])), Ss
            Sp = [B12.adaptive_slices(fro, 1.0, rho, TOL, e, "proven") for e in ests]
            assert all(p >= s for p, s in zip(Sp, Ss))                   # proven c_t >= 64: never fewer slices


def test_fejer_weights_give_d_squared_slowdown():
    """Noise delta_j = theta (1-rho) e_j, e_j = e_0/T_j: sum_j w_j delta_j = theta 2(1-rho)/rho d^2 e_0/T_d exactly
    (w_0 = (gamma+1) d/T_d, w_j = 2 (gamma+1)(d-j) T_j/T_d) -> proven_c(q = d) keeps it <= kappa0 e_0/T_d."""
    for rho in (0.1, 0.4, 0.8, 0.95):
        g = 2 / rho - 1
        for d in range(1, 13):
            T = [np.cosh(j * np.arccosh(g)) for j in range(d + 1)]
            w = [(g + 1) * (d - j) * T[j] * (1 if j == 0 else 2) / T[d] for j in range(d)]
            theta = 0.37
            tot = sum(wj * theta * (1 - rho) / T[j] for j, wj in enumerate(w))
            assert abs(tot - theta * 2 * (1 - rho) / rho * d * d / T[d]) <= 1e-9 * tot
            th_p = 64.0 / (128.0 * d * d * (1 - rho) / (B12.KAPPA0 * rho))
            assert th_p * 2 * (1 - rho) / rho * d * d <= B12.KAPPA0 * (1 + 1e-12)


# ----------------------------------------------------------------------------------------------- accuracy + savings
CASES = [(4, 0.95, 10, 1e4), (16, 0.8, 10, 1e4), (16, 0.95, 10, 1e4), (16, 0.95, 10, 1e2), (4, 0.8, 1e4, 1e6),
         (16, 0.8, 1, 1e4)]


def test_cold_start_accuracy_and_slice_pair_gemms():
    rs = []
    for k, gap, kt, kappa in CASES:
        r = both(make(300, 700, k, gap, kt, kappa, seed=k + 5), k)
        RESULTS[f"cold_k{k}_gap{gap}_kt{kt:g}_kappa{kappa:g}"] = r
        assert r["e"] < TOL and r["relS"] < max(1e-6, 1.2 * r["relS10"]) and r["cert"] == r["cert10"], r
        assert r["it"] <= r["it10"] + 1 and r["S"] == r["S10"], r       # final products at S_tol: same certificate
        assert r["tiles_ratio"] >= 1.0 and r["flops_ratio"] >= 1.0, r
        if kt >= 10:                                                  # scope: graded top block, threshold switch
            rs.append(r["tiles_ratio"])
    gm = float(np.exp(np.mean(np.log(rs))))
    RESULTS["cold_graded_tiles_ratio_geomean"] = gm
    assert gm >= 1.25 and min(rs) >= 1.25, rs                         # MEASURED target: >= 1.25x fewer exact-tile GEMMs


def test_stall_switch_and_give_up_are_exactly_b10():
    """est >= thr at the switch (stall-triggered: no gap / flat top) -> S_tol, then B10's rule (hunter K2)."""
    for name, G, k in (("flat_top_kt1", make(300, 700, 16, 0.8, 1, 1e4, seed=21), 16),
                       ("giveup_flat30", make(300, 700, 4, 0.99, 10, flat=30, seed=9), 4)):
        U0, V0, s0, i0 = B10.topk_subspace_cheb(G, k, seed=0)
        U, V, s, i = B12.topk_subspace_adaptive(G, k, seed=0)
        Ue, so, Ve = oracle(G, k)
        r = RESULTS[name] = dict(tiles_ratio=i0["exact_tile_gemms"] / max(i["exact_tile_gemms"], 1), it=i["iters"],
                                 e=max(sint(Ue, U), sint(Ve, V)), e10=max(sint(Ue, U0), sint(Ve, V0)))
        assert r["tiles_ratio"] >= 1.0 and r["e"] <= max(TOL, 1.05 * r["e10"]) and i["certified"] == i0["certified"]
        if name.startswith("giveup"):                                 # switch is always stall-triggered there
            assert np.array_equal(U, U0) and i["gemm_flops_187"] == i0["gemm_flops_187"], name


def test_kappa_top_1e4_and_nondivisible_shapes():
    for name, G, k in (("kt1e4_gap0.95", make(300, 700, 4, 0.95, 1e4, 1e6, seed=3), 4),
                       ("nondiv_257x1031", make(257, 1031, 4, 0.8, 100, seed=257), 4),
                       ("nondiv_129x300", make(129, 300, 4, 0.8, 100, seed=129), 4)):
        r = both(G, k)
        RESULTS[name] = r
        assert r["e"] < TOL and r["it"] <= r["it10"] + 1 and r["tiles_ratio"] >= 1.0, (name, r)


def test_no_regression_where_rule_cannot_help():
    r = both(make(300, 700, 4, 0.5, 10, seed=4), 4)                  # short fine phase
    RESULTS["gap0.5"] = r
    assert r["e"] < TOL and r["flops_ratio"] >= 1.0
    G = make(300, 700, 16, 0.8, 10, rank=17, seed=17)                # delegated (rank-deficient block): = B10 = B4
    U0, V0, s0, i0 = B10.topk_subspace_cheb(G, 16, seed=0)
    U, V, s, i = B12.topk_subspace_adaptive(G, 16, seed=0)
    assert np.array_equal(U, U0) and i["gemm_flops_187"] == i0["gemm_flops_187"]
    G = make(100, 300, 16, 0.8, 10, seed=2)                          # shape guard l > m/4: B4 verbatim
    assert B12.topk_subspace_adaptive(G, 16, seed=0)[3]["method"] == "b4"
    G = make(300, 700, 16, 0.8, 10, seed=11)                         # warm update: S starts at 4, only grows
    U, V, s, info = B10.topk_subspace_cheb(G, 16, seed=0)
    E = np.random.default_rng(3).standard_normal(G.shape)
    G1 = (G + E * (1e-3 * s[-1] / np.linalg.norm(E, 2))).astype(np.float32)
    Ue, so, Ve = oracle(G1, 16)
    U1, V1, s1, i1 = B12.update_subspace_adaptive(G1, None, info["V_block"], 16, seed=0)
    i0 = B10.update_subspace_cheb(G1, None, info["V_block"], 16, seed=0)[3]
    RESULTS["update_1e-3"] = dict(e=max(sint(Ue, U1), sint(Ve, V1)), ratio=i0["gemm_flops_187"] / i1["gemm_flops_187"])
    assert RESULTS["update_1e-3"]["e"] < TOL and RESULTS["update_1e-3"]["ratio"] >= 1.0


def test_warm_probe_kills_false_certificate():
    """Hunter K2 (= K1c through update_subspace_adaptive): hidden new top direction (v in null(G), u perp U_block)."""
    k = 4
    G = make(300, 700, k, 0.8, 10, 1e4, seed=5)
    info = B12.topk_subspace_adaptive(G, k, seed=0)[3]
    Vt = np.linalg.svd(G.astype(np.float64), full_matrices=True)[2]
    Ub = info["U_block"].astype(np.float64)
    u = np.random.default_rng(1).standard_normal(300)
    u -= Ub @ np.linalg.lstsq(Ub, u, rcond=None)[0]
    G1 = (G + 1.5 * info["sigma"][k - 1] * np.outer(u / np.linalg.norm(u), Vt[303])).astype(np.float32)
    Ue, so, Ve = oracle(G1, k)
    U, V, s, i = B12.update_subspace_adaptive(G1, info["U_block"], info["V_block"], k, seed=0)
    RESULTS["spike_k4"] = dict(e=max(sint(Ue, U), sint(Ve, V)), cert=i["certified"], probe=i["probe"])
    assert RESULTS["spike_k4"]["e"] < TOL and i["certified"] and not i["probe"][0][2]


def test_warm_floor_guard_k7_and_flat_complement_k5():
    """Kill B10-K7 through B12 (B10's regime decision): at the warm precision floor B12 = B10 = B4's loop, same cost and
    certificate as probed B4.  Kill B4-K5 through B12's entry point: no false certificate (raw B12 certifies sin 1)."""
    k = 4
    G0, G1 = rotated_tail()
    i0 = B10.B4.topk_subspace(G0, k, seed=0)[3]
    i4 = P.update_subspace_probed(G1, i0["U_block"], i0["V_block"], k, seed=0)[3]
    i = B12.update_subspace_adaptive(G1, i0["U_block"], i0["V_block"], k, seed=0)[3]
    RESULTS["k7_rotated_tail"] = dict(ratio=i4["gemm_flops_187"] / i["gemm_flops_187"], cert=i["certified"])
    assert i["method"] == "adaptive-b4" and i["gemm_flops_187"] == i4["gemm_flops_187"], RESULTS["k7_rotated_tail"]
    assert i["certified"] == i4["certified"] and i4["certified"]
    G0, info, G1 = flat_complement()
    Ue, so, Ve = oracle(G1, k)
    assert B12._update_raw(G1, None, info["V_block"], k, seed=0)[3]["certified"]
    U, V, s, i = B12.update_subspace_adaptive(G1, None, info["V_block"], k, seed=0)
    e = max(sint(Ue, U), sint(Ve, V))
    RESULTS["k5_flat_b12"] = dict(e=e, certified=i["certified"], probe=i["probe"])
    assert not i["probe"][0][2] and (e < TOL if i["certified"] else i["est"] == np.inf or e < TOL), i


@pytest.mark.parametrize("k,gap", [(16, 0.9)])
def test_proven_mode(k, gap):
    r = both(make(300, 700, k, gap, 10, seed=k + 5), k, c="proven")
    RESULTS[f"proven_k{k}_gap{gap}"] = r
    assert r["e"] < TOL and r["it"] <= r["it10"] + 1 and r["tiles_ratio"] >= 1.0


# ----------------------------------------------------------------------------------------------- cost table
def test_cost_table_and_write_results():
    import importlib.util                                            # by path: B10's suite also has a cost_table
    spec = importlib.util.spec_from_file_location("b12_cost_table", os.path.join(ROOT, "benchmarks", "b12_subspace",
                                                                                  "cost_table.py"))
    ct = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(ct)
    tab = ct.table()
    for row in tab:
        assert row["units_ratio"] >= 1.0 - 1e-12 and row["tiles_ratio"] >= 1.0      # zero regression incl. N = 1024
    out = dict(problem="B12", machine_note="shared CPU, OMP_NUM_THREADS=1, numpy simulation of the (1,8,7) engine",
               accuracy_and_ratio=RESULTS, cost_table=tab)
    with open(os.path.join(ROOT, "benchmarks", "b12_subspace", "results.json"), "w") as f:
        json.dump(out, f, indent=1, default=lambda x: x.tolist() if hasattr(x, "tolist") else float(x))
