"""B10-K1 (wave4; FIXED at 03:48 -- kept as a regression check): the rank-deficient delegation path of impl/b10 is NOT 'exactly B4's product sequence'.
G = make(300, 700, k=4, gap 0.8, kt 10, kappa 1e4, rank = k + 2): after B4's iteration 0 the Ritz ratio
rho_hat = (theta_l/theta_k)^2 ~ 6e-8 < RHO_FILTER, so _start calls B4._run(G, V_block, ...) afresh.  That restarted
B4 loop has S = None in its first iteration, so the estimate B4 computes at its iteration 1 (which triggers the
coarse -> fine switch there) is lost: B10 switches one iteration later (iters_coarse 2 vs 1) and spends one extra
iteration in total (4 vs 3) -> B4/B10 gemm_flops_187 = 0.87 < 1 (B10 MORE expensive).  Accuracy and the certificate
survive (sin-theta 8e-8, certified).  Exits 0 when the cost regression reproduces."""
import os, sys
os.environ["OMP_NUM_THREADS"] = os.environ["OPENBLAS_NUM_THREADS"] = "1"   # counters depend on BLAS threading
sys.path[:0] = ["/workspace/claude-work/impl", "/workspace/claude-work/verify"]
import numpy as np
import b4_svdfree_subspace_tracking as B4
import b10_chebyshev_subspace_tracking as B10
from test_thm_b4_svdfree_subspace_tracking import make, oracle, sint

if __name__ == "__main__":
    bad = 0
    for k, rank, seed in ((4, 6, 4), (4, 5, 1), (16, 18, 2)):
        G = make(300, 700, k, 0.8, 10, 1e4, rank=rank, seed=seed)
        Ue, so, Ve = oracle(G, k)
        U4, V4, _, i4 = B4.topk_subspace(G, k)
        U, V, _, i = B10.topk_subspace_cheb(G, k)
        e = max(sint(Ue, U), sint(Ve, V))
        ratio = i4["gemm_flops_187"] / i["gemm_flops_187"]
        print("k=%2d rank=%2d  method=%-12s iters B10/B4 = %d/%d  coarse %d/%d  sin=%.1e cert=%s  B4/B10 FLOPs = %.3f"
              % (k, rank, i["method"], i["iters"], i4["iters"], i["iters_coarse"], i4["iters_coarse"], e,
                 i["certified"], ratio))
        bad += ratio < 1.0
        assert not (i["certified"] and e > 1e-6)
    print("REPRODUCED (%d cost regressions)" % bad if bad else "NOT reproduced")
    sys.exit(0 if bad else 1)
