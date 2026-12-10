"""THM-B14 measured table: B10 / B12 / B14 (residual degrees, S_RES = 3) on the B10-suite spectra, the wave-4/5 hunter
adversarial spectra and warm updates.  Counts, not wall time (2 shared cores): exact-tile slice-pair GEMMs of the fine
G / G^T products (`tiles`), all G-product slice-pair GEMMs incl. the 3-GEMM coarse products (`sp`), (1,8,7) G-product
FLOPs, B4 units (G products + rotation side work).  Seeds fixed (seed=0); OMP=1.

    python benchmarks/b14_subspace/measured.py   ->  benchmarks/b14_subspace/results_measured.json
"""
import json
import os
import sys

os.environ["OMP_NUM_THREADS"] = os.environ["OPENBLAS_NUM_THREADS"] = "1"
HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path[:0] = [os.path.join(ROOT, "impl"), os.path.join(ROOT, "verify")]
import numpy as np  # noqa: E402

import b4_svdfree_subspace_tracking as B4  # noqa: E402
import b10_chebyshev_subspace_tracking as B10  # noqa: E402
import b12_adaptive_slice_tracking as B12  # noqa: E402
import b14_residual_chebyshev_tracking as B14  # noqa: E402
import subspace_probe as P  # noqa: E402
from test_thm_b4_svdfree_subspace_tracking import make, oracle, sint  # noqa: E402


def spec_mk(kind, m, n, k, gap, kt, kappa, r, extra, seed):   # hunter W4 spectra (exact copy of the B10 suite's)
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


def stats(i, Ue, Ve, U, V):
    sp = (i["exact_tile_gemms"] or 0) + 3 * (i["coarse_products"] or 0) if i.get("coarse_products") is not None \
        else None
    return dict(e=max(sint(Ue, U), sint(Ve, V)), cert=bool(i["certified"]), est=float(i["est"]), it=i["iters"],
                tiles=i.get("exact_tile_gemms"), sp=sp, flops=i["gemm_flops_187"],
                units=i["gemm_flops_187"] + i.get("side_flops_187", 0.0), method=i.get("method", "b4"),
                kinds=i.get("kinds", ""))


def cold(G, k, **kw):
    Ue, so, Ve = oracle(G, k)
    out = {}
    for nm, f in (("b10", B10.topk_subspace_cheb), ("b12", B12.topk_subspace_adaptive), ("b14", B14.topk_subspace_res)):
        U, V, s, i = f(G, k, seed=0, **kw)
        out[nm] = stats(i, Ue, Ve, U, V)
    l = min(k + max(16, k), G.shape[0])
    out["rho_eff"] = float((so[l] / so[k - 1]) ** 2)
    return out


def warm(G1, Ub, Vb, k):
    Ue, so, Ve = oracle(G1, k)
    out = {}
    for nm, f in (("b4p", P.update_subspace_probed), ("b10", B10.update_subspace_cheb),
                  ("b12", B12.update_subspace_adaptive), ("b14", B14.update_subspace_res)):
        U, V, s, i = f(G1, Ub, Vb, k, seed=0)
        out[nm] = stats(i, Ue, Ve, U, V)
        out[nm]["probe_failed"] = bool(i.get("probe_failed", False))
    return out


COLD = [("k4_gap0.8", (300, 700, 4, 0.8, 10, 1e4), 4), ("k4_gap0.9", (300, 700, 4, 0.9, 10, 1e4), 4),
        ("k4_gap0.95", (300, 700, 4, 0.95, 10, 1e4), 4), ("k16_gap0.8", (300, 700, 16, 0.8, 10, 1e4), 16),
        ("k16_gap0.9", (300, 700, 16, 0.9, 10, 1e4), 16), ("k16_gap0.95", (300, 700, 16, 0.95, 10, 1e4), 16),
        ("k16_gap0.8_kappa1e2", (300, 700, 16, 0.8, 10, 1e2), 16), ("k16_gap0.95_kappa1e2", (300, 700, 16, 0.95, 10, 1e2), 16),
        ("k4_gap0.8_ktop1e4", (300, 700, 4, 0.8, 1e4, 1e6), 5), ("k4_gap0.95_ktop1e2", (300, 700, 4, 0.95, 1e2, 1e4), 5),
        ("nondiv_257x1031", (257, 1031, 4, 0.8, 100, 1e4), 257), ("nondiv_129x300", (129, 300, 4, 0.8, 100, 1e4), 129),
        ("k4_gap0.5", (300, 700, 4, 0.5, 10, 1e4), 4)]


def main():
    res = {"cold": {}, "adversarial": {}, "warm": {}}
    for name, a, seed in COLD:
        res["cold"][name] = cold(make(*a, seed=seed), a[2])
        print(name, {m: (round(r["e"], 9), r["cert"], r["tiles"]) for m, r in res["cold"][name].items() if m != "rho_eff"},
              flush=True)
    adv = [("cliff_k4", spec_mk("cliff", 300, 700, 4, 0.8, 10, 1e-6, 300, 16, 1), 4),
           ("cliff_k16", spec_mk("cliff", 300, 700, 16, 0.8, 10, 1e-6, 300, 32, 1), 16),
           ("flat_top_k16_gap0.8", make(300, 700, 16, 0.8, 1, 1e4, seed=17), 16),
           ("flat_top_k16_gap0.95_kappa1e2", make(300, 700, 16, 0.95, 1, 1e2, seed=0), 16),
           ("flat_tail24_k16_gap0.95", make(300, 700, 16, 0.95, 10, flat=24, seed=17), 16),
           ("nogap_rank32_k16", spec_mk("flat", 257, 1031, 16, 0.98, 10, 100, 32, 15, 204), 16),
           ("giveup_flat30_gap0.99", make(300, 700, 4, 0.99, 10, flat=30, seed=9), 4),
           ("rank6_k4", make(300, 700, 4, 0.8, 10, rank=6, seed=4), 4),
           ("rank17_k16", make(300, 700, 16, 0.8, 10, rank=17, seed=17), 16),
           ("ktop1e4_rank20", make(300, 700, 4, 0.8, 1e4, 1e6, rank=20, seed=3), 4)]
    k, top = 4, 10.0 ** (-np.arange(4) / 3)
    s = np.concatenate([top, top[-1] * (1 - 1e-3) * np.ones(3), top[-1] * 0.8 * 0.977 ** np.arange(293)])
    rng = np.random.default_rng(0)
    A, Bm = np.linalg.qr(rng.standard_normal((300, 300)))[0], np.linalg.qr(rng.standard_normal((700, 300)))[0]
    adv.append(("cluster_relgap1e-3", ((A * s) @ Bm.T).astype(np.float32), 4))
    for name, G, k in adv:
        res["adversarial"][name] = cold(G, k)
        print(name, {m: (round(r["e"], 9), r["cert"], r["tiles"]) for m, r in res["adversarial"][name].items()
                     if m != "rho_eff"}, flush=True)
    G = make(300, 700, 16, 0.8, kt=10, seed=11)
    i0 = B14.topk_subspace_res(G, 16, seed=0)[3]
    for rel in (1e-5, 1e-3, 1e-1, 0.5):
        E = np.random.default_rng(3 if rel < 0.5 else 4).standard_normal(G.shape)
        G1 = (G + E * (rel * i0["sigma"][15] / np.linalg.norm(E, 2))).astype(np.float32)
        res["warm"][f"update_rel{rel:g}"] = warm(G1, i0["U_block"], i0["V_block"], 16)
    for k, gap, amp in ((4, 0.8, 0.1), (4, 0.9, 0.3)):
        G = spec_mk("cliff", 300, 700, k, gap, 10, 1e-6, 300, 16, 1)
        ic = B4.topk_subspace(G, k, seed=0)[3]
        dG = np.random.default_rng(100).standard_normal(G.shape)
        G1 = (G + dG * (amp * ic["sigma"][k] / np.linalg.norm(dG, 2))).astype(np.float32)
        res["warm"][f"cliff_k{k}_amp{amp}"] = warm(G1, ic["U_block"], ic["V_block"], k)
    for k, gap, sig in ((4, 0.8, 1.5), (4, 0.95, 1.1), (16, 0.8, 1.5)):          # hunter K1c: hidden new direction
        G = make(300, 700, k, gap, 10, 1e4, seed=5)
        info = B14.topk_subspace_res(G, k, seed=0)[3]
        Vt = np.linalg.svd(G.astype(np.float64), full_matrices=True)[2]
        Ub = info["U_block"].astype(np.float64)
        u = np.random.default_rng(1).standard_normal(300)
        u -= Ub @ np.linalg.lstsq(Ub, u, rcond=None)[0]
        G1 = (G + sig * info["sigma"][k - 1] * np.outer(u / np.linalg.norm(u), Vt[303])).astype(np.float32)
        res["warm"][f"hidden_k{k}_gap{gap}_sig{sig}"] = warm(G1, info["U_block"], info["V_block"], k)
    for name, r in res["warm"].items():
        print(name, {m: (round(v["e"], 9), v["cert"], v["it"], f"{v['flops']:.3g}") for m, v in r.items()}, flush=True)
    with open(os.path.join(HERE, "results_measured.json"), "w") as f:
        json.dump(res, f, indent=1)


if __name__ == "__main__":
    main()
