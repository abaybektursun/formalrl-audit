"""B10 (and B12) after the B4-first guard, wave 5: on WARM updates whose estimate sits at the precision floor in
(tol/4, tol], B10 costs more (1,8,7) GEMM FLOPs than the probed B4 entry point while B4 certifies, and can lose B4's
certificate.  THM-B10 claims warm updates are >= 1.0x vs probed B4 and that B10 > B4 only when B4 is uncertified.

Mechanism: _run's regime decision after B4's iterations 0..2 uses c = est_2/est_1 and q4 = log(4 est/tol)/log(1/c).
At the floor est stagnates (c ~ 0.9 .. 1.1): q4 > Q_PLAIN = 4 (q4 = inf for c >= 1) and c > cheb_rate(rho_hat), so the
filter starts on a run that has nothing left to gain; its Z-side stall exit takes one more product than B4's stall stop
(10 vs 9 products: ratio 0.905), and the filter's estimate at the floor can end above tol where B4's was below.
Cases: (A) the THM-B4 test generator make(300, 700, 16, 0.5, kt=1) + random dG of norm 1e-6 s_k (warm from the cold block);
(B) rotated tail (top-k shared, new tail singular vectors), k = 4, s_{k+1} = 0.9 s_k, flat top.
All entry points are called with seed=0 (the defaults became seed=None = OS entropy at 05:35-05:40; B14 inherits the
same regime decision).  Exit 0 = BROKEN (B4 certified and B10/B12/B14 more expensive, in some case)."""
import os
import sys

os.environ["OMP_NUM_THREADS"] = os.environ["OPENBLAS_NUM_THREADS"] = "1"
sys.path[:0] = ["/workspace/claude-work/impl", "/workspace/claude-work/verify"]
import numpy as np  # noqa: E402

import b4_svdfree_subspace_tracking as B4  # noqa: E402
import b10_chebyshev_subspace_tracking as B10  # noqa: E402
import b12_adaptive_slice_tracking as B12  # noqa: E402
import b14_residual_chebyshev_tracking as B14  # noqa: E402
import subspace_probe as P  # noqa: E402
from test_thm_b4_svdfree_subspace_tracking import make, oracle, sint  # noqa: E402


def case_a():
    k = 16
    G = make(300, 700, k, 0.5, 1, 1e4, seed=3)
    dG = np.random.default_rng(5).standard_normal(G.shape)
    so = np.linalg.svd(G.astype(np.float64), compute_uv=False)
    return G, (G + 1e-6 * so[k - 1] * dG / np.linalg.norm(dG, 2)).astype(np.float32), k


def case_b(m=300, n=700, k=4, g=0.9, decay=0.999, seed=914):
    rng = np.random.default_rng(seed)
    r = min(m, n)
    s = np.concatenate([np.ones(k), np.maximum(g * decay ** np.arange(r - k), 1e-4)])
    A, Bm = np.linalg.qr(rng.standard_normal((m, m)))[0], np.linalg.qr(rng.standard_normal((n, n)))[0]
    G0 = (A[:, :r] * s) @ Bm[:, :r].T
    A[:, k:] = A[:, k:] @ np.linalg.qr(rng.standard_normal((m - k, m - k)))[0]
    Bm[:, k:] = Bm[:, k:] @ np.linalg.qr(rng.standard_normal((n - k, n - k)))[0]
    return G0.astype(np.float32), ((A[:, :r] * s) @ Bm[:, :r].T).astype(np.float32), k


if __name__ == "__main__":
    broken = 0
    for name, mk in (("A make k=16 gap=0.5 kt=1 dG=1e-6 s_k", case_a), ("B rotated tail k=4 g=0.9", case_b)):
        G0, G1, k = mk()
        i0 = B4.topk_subspace(G0, k, seed=0)[3]                      # explicit seeds: defaults are OS entropy now
        Ue, so, Ve = oracle(G1, k)
        res = {}
        for nm, f in (("B4 probed", P.update_subspace_probed), ("B10", B10.update_subspace_cheb),
                      ("B12", B12.update_subspace_adaptive), ("B14", B14.update_subspace_res)):
            U, V, s, i = f(G1, i0["U_block"], i0["V_block"], k, seed=0)
            res[nm] = i
            print("%s | %-9s certified=%s est=%.2e sin-theta=%.1e iters=%d gemm_flops_187=%.4g method=%s est_hist=%s" % (
                name, nm, i["certified"], i["est"], max(sint(Ue, U), sint(Ve, V)), i["iters"], i["gemm_flops_187"],
                i.get("method", "b4"), ["%.2e" % h for h in i["est_hist"]]))
        b4 = res["B4 probed"]
        for nm in ("B10", "B12", "B14"):
            r = b4["gemm_flops_187"] / res[nm]["gemm_flops_187"]
            bad = b4["certified"] and r < 1.0
            broken += bad
            print("   B4/%s cost ratio %.3f, B4 certified=%s, %s certified=%s %s" % (
                nm, r, b4["certified"], nm, res[nm]["certified"],
                "<- BROKEN (B4 certifies, %s costs more%s)" % (nm, ", certificate lost" if not res[nm]["certified"]
                                                                else "") if bad else ""))
    print("BROKEN (%d)" % broken if broken else "NOT reproduced")
    sys.exit(0 if broken else 1)
