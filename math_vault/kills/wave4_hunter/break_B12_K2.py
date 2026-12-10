"""B12-K2 (wave4, = B10-K1c through impl/b12 update_subspace_adaptive): FALSE CERTIFICATE on the warm-update path (inherited from B4's warm start, but inside K1's scope).
Previous state: info = topk_subspace_cheb(G, k) on a full-rank 300 x 700 G (make(..., gap, kt 10, kappa)).
Update: dG = sigma u v^T, sigma = 1.1 .. 1.5 s_k, v in null(G) (exists since n > m), u perp info['U_block'].
update_subspace_cheb(G1, U_block, V_block, k) -- the documented usage ('pass info["V_block"] to keep the oversampled
columns') -- leaves NO Gaussian column in the start block, the block and G1^T G1 V are orthogonal to v up to
rounding, so the new top direction is never seen: est ~ 2e-7 <= tol, certified = True, true sin-theta = 1.0.
Exits 0 when certified=True with sin-theta > 1e-6 reproduces."""
import os, sys
os.environ["OMP_NUM_THREADS"] = os.environ["OPENBLAS_NUM_THREADS"] = "1"   # counters depend on BLAS threading
sys.path[:0] = ["/workspace/claude-work/impl", "/workspace/claude-work/verify"]
import numpy as np
import b10_chebyshev_subspace_tracking as B10
import b12_adaptive_slice_tracking as B12
from test_thm_b4_svdfree_subspace_tracking import make, oracle, sint

if __name__ == "__main__":
    false = 0
    for k, gap, sig_rel, kappa in ((4, 0.8, 1.5, 1e4), (16, 0.8, 1.5, 1e4), (4, 0.95, 1.1, 1e4)):
        G = make(300, 700, k, gap, 10, kappa, seed=5)
        info = B10.topk_subspace_cheb(G, k)[3]
        Gd = G.astype(np.float64)
        _, so, Vt = np.linalg.svd(Gd, full_matrices=True)
        v = Vt[300 + 3]                                            # null(G)
        Ub = info["U_block"].astype(np.float64)
        u = np.random.default_rng(1).standard_normal(300)
        u -= Ub @ np.linalg.lstsq(Ub, u, rcond=None)[0]
        u /= np.linalg.norm(u)
        G1 = (Gd + sig_rel * so[k - 1] * np.outer(u, v)).astype(np.float32)
        Ue, _, Ve = oracle(G1, k)
        U1, V1, s1, i1 = B12.update_subspace_adaptive(G1, info["U_block"], info["V_block"], k)
        e = max(sint(Ue, U1), sint(Ve, V1))
        bad = i1["certified"] and e > 1e-6
        false += bad
        print("k=%2d gap=%.2f sigma=%.2f s_k: iters=%d est=%.1e certified=%s true sin-theta=%.2e %s"
              % (k, gap, sig_rel, i1["iters"], i1["est"], i1["certified"], e, "FALSE CERTIFICATE" if bad else ""))
    print("REPRODUCED (%d false certificates)" % false if false else "NOT reproduced")
    sys.exit(0 if false else 1)
