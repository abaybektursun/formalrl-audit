"""B10-K1e (wave4): the stated scope 'B4/B10 >= 1.5x for rho_eff = (s_{l+1}/s_k)^2 >= RHO_EFF_15 = 0.45' fails on the
warm-update path (the tracking use case): G = make(300, 700, k, gap 0.8, kt 10, kappa 1e2) has rho_eff ~ 0.5, the
previous state is a converged B10 run on G, and G1 = G + E with ||E|| = rel * s_k (rel = 1e-5, 1e-3, 1e-1, the
sibling's own test_incremental_update magnitudes).  Measured ratios are well below 1.5 (warm runs take only 3-8
degrees, so the per-degree gain cannot show).  Accuracy and certificates survive.  Exits 0 when some case with
rho_eff >= RHO_EFF_15 has ratio < 1.5."""
import os, sys
os.environ["OMP_NUM_THREADS"] = os.environ["OPENBLAS_NUM_THREADS"] = "1"   # counters depend on BLAS threading
sys.path[:0] = ["/workspace/claude-work/impl", "/workspace/claude-work/verify"]
import numpy as np
import b4_svdfree_subspace_tracking as B4
import b10_chebyshev_subspace_tracking as B10
from test_thm_b4_svdfree_subspace_tracking import make, oracle, sint

THR = getattr(B10, "RHO_EFF_15", 0.45)

if __name__ == "__main__":
    hits = 0
    for k in (4, 16):
        G = make(300, 700, k, 0.8, 10, 1e2, seed=11)
        U, V, s, info = B10.topk_subspace_cheb(G, k)
        l = info["V_block"].shape[1]
        rng = np.random.default_rng(3)
        for rel in (1e-5, 1e-3, 1e-1):
            E = rng.standard_normal(G.shape)
            G1 = (G + E * (rel * s[-1] / np.linalg.norm(E, 2))).astype(np.float32)
            Ue, so, Ve = oracle(G1, k)
            rho_eff = float((so[l] / so[k - 1]) ** 2)
            U1, V1, s1, i1 = B10.update_subspace_cheb(G1, info["U_block"], info["V_block"], k)
            i4 = B4.update_subspace(G1, info["U_block"], info["V_block"], k)[3]
            e = max(sint(Ue, U1), sint(Ve, V1))
            r = i4["gemm_flops_187"] / i1["gemm_flops_187"]
            bad = rho_eff >= THR and r < 1.5
            hits += bad
            print("k=%2d rel=%.0e rho_eff=%.3f  iters B10/B4=%2d/%2d  sin=%.1e cert=%s  B4/B10=%.2f %s"
                  % (k, rel, rho_eff, i1["iters"], i4["iters"], e, i1["certified"], r, "< 1.5 VIOLATES" if bad else ""))
            assert not (i1["certified"] and e > 1e-6)
    print("REPRODUCED (%d violations of the rho_eff >= %.2f -> 1.5x scope)" % (hits, THR) if hits else "NOT reproduced")
    sys.exit(0 if hits else 1)
