"""THM-B10 measured table (numbers moved out of the < 20 s Gate-2 suite): B4/B10 (1,8,7) FLOP ratio vs
rho_eff = (s_{l+1}/s_k)^2 on 30 cold spectra, the give-up sweep (no-progress exit), kappa_top = 1e2, k = 16 gap 0.5.

    OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 python benchmarks/b10_subspace/measured.py  ->  results_measured.json
"""
import itertools
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path[:0] = [os.path.join(ROOT, "impl"), os.path.join(ROOT, "verify")]
import b4_svdfree_subspace_tracking as B4  # noqa: E402
import b10_chebyshev_subspace_tracking as B10  # noqa: E402
from test_thm_b4_svdfree_subspace_tracking import make, oracle, sint  # noqa: E402


def run(G, k, **kw):
    Ue, so, Ve = oracle(G, k)
    U4, V4, _, i4 = B4.topk_subspace(G, k, **kw)
    U, V, _, i = B10.topk_subspace_cheb(G, k, **kw)
    l = len(i4["sigma"])
    return dict(rho_eff=float((so[l] / so[k - 1]) ** 2), ratio=i4["gemm_flops_187"] / i["gemm_flops_187"],
                it_b4=i4["iters"], it_b10=i["iters"], e_b4=max(sint(Ue, U4), sint(Ve, V4)),
                e_b10=max(sint(Ue, U), sint(Ve, V)), cert_b4=bool(i4["certified"]), cert_b10=bool(i["certified"]),
                method=i["method"], stalled=bool(i["stalled"]))


if __name__ == "__main__":
    out = dict(rho_eff=[], giveup=[])
    specs = [(k, g, kt, kap, 0, k) for k in (4, 16) for g in (0.5, 0.7, 0.8, 0.9, 0.95)
             for kt, kap in ((1, 1e4), (10, 1e4), (10, 1e2))]
    specs += [(k, g, 10, 1e4, f, k) for k, g, f in ((4, 0.8, 16), (4, 0.9, 16), (16, 0.85, 16), (16, 0.9, 16))]
    specs += [(16, 0.8, 1, 1e2, 0, 17), (16, 0.95, 1, 1e2, 0, 17), (4, 0.95, 1e2, 1e4, 0, 5), (16, 0.8, 1, 1e4, 0, 0)]
    for k, g, kt, kap, fl, seed in specs:
        r = dict(k=k, gap=g, kt=kt, kappa=kap, flat=fl, seed=seed, **run(make(300, 700, k, g, kt, kap, flat=fl, seed=seed), k))
        out["rho_eff"].append(r)
        print(r)
    for k, gap, flat, seed in itertools.product((4, 16), (0.99, 0.995), (30, 40), (9, 10)):
        flat = 34 if (k, flat) == (16, 30) else flat
        r = dict(k=k, gap=gap, flat=flat, seed=seed, **run(make(300, 700, k, gap, kt=10, flat=flat, seed=seed), k))
        out["giveup"].append(r)
        print(r)
    rows = sorted(out["rho_eff"], key=lambda r: r["rho_eff"])
    out["threshold_rho_eff_1p5"] = min(r["rho_eff"] for r in rows if all(q["ratio"] >= 1.5 for q in rows
                                                                          if q["rho_eff"] >= r["rho_eff"]))
    with open(os.path.join(HERE, "results_measured.json"), "w") as f:
        json.dump(out, f, indent=1)
    print("threshold", out["threshold_rho_eff_1p5"], "giveup min ratio", min(r["ratio"] for r in out["giveup"]))
