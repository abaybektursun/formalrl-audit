"""B12-K2b (wave4): '>= 1.25x fewer slice-pair GEMMs than fixed-S B10' (info['exact_tile_gemms']) fails on full-rank
cold starts with a flat top (kt = 1): 257 x 1031, k = 16, gap 0.95, kappa 1e6 -> 1.03x (B12 one degree more);
300 x 700, k = 4, flat tail at s_{k+1} = 0.5 s_k -> 1.03x; and on a give-up case (no effective gap: kt = 1e4 top,
cliff tail above s_k) B12 spends 1.7x MORE tiles than B10 (both uncertified).  (Warm updates are 1.00x by design and
rank-deficient blocks delegate to B4: 1.00x.)  Accuracy/certificates survive in all three.  Exits 0 on reproduction."""
import os, sys
os.environ["OMP_NUM_THREADS"] = os.environ["OPENBLAS_NUM_THREADS"] = "1"
sys.path[:0] = ["/workspace/claude-work/impl", "/workspace/claude-work/verify",
                "/workspace/claude-work/scratch/math-swarm-2/wave4/hunter"]
import warnings
import numpy as np
import b10_chebyshev_subspace_tracking as B10
import b12_adaptive_slice_tracking as B12
from break_B10_K1d import spec, mk
from test_thm_b4_svdfree_subspace_tracking import oracle, sint
warnings.simplefilter("ignore")


def geo(k, gap, kt, kappa, r):
    top = float(kt) ** (-np.arange(k) / max(k - 1, 1))
    s1 = top[-1] * gap
    return np.concatenate([top, s1 * ((1 / kappa) / s1) ** (np.arange(r - k) / max(r - k - 1, 1))])


CASES = [("flat top, gap 0.95", geo(16, 0.95, 1.0, 1e6, 257), 257, 1031, 16, 974, 1.25),
         ("flat tail at 0.5 s_k", spec("flat", 4, 0.5, 1.0, 1e4, 300, 6), 300, 700, 4, 58, 1.25),
         ("give-up (no gap)", spec("cliff", 16, 0.9, 1e4, 1e2, 257, 21), 257, 1031, 16, 107, 1.0)]

if __name__ == "__main__":
    hits = 0
    for name, s, m, n, k, seed, need in CASES:
        G = mk(s, m, n, seed)
        Ue, so, Ve = oracle(G, k)
        U0, V0, _, i0 = B10.topk_subspace_cheb(G, k)
        U, V, _, i = B12.topk_subspace_adaptive(G, k)
        e0, e = max(sint(Ue, U0), sint(Ve, V0)), max(sint(Ue, U), sint(Ve, V))
        rt = i0["exact_tile_gemms"] / i["exact_tile_gemms"]
        bad = rt < need
        hits += bad
        print("%-22s tiles B10/B12 = %d/%d = %.2f (need >= %.2f)  degrees %d/%d  sin %.1e/%.1e  cert %s/%s %s"
              % (name, i0["exact_tile_gemms"], i["exact_tile_gemms"], rt, need, i0["iters"], i["iters"], e0, e,
                 i0["certified"], i["certified"], "VIOLATES" if bad else ""))
        assert not (i["certified"] and e > 1e-6)
    print("REPRODUCED (%d/3)" % hits if hits else "NOT reproduced")
    sys.exit(0 if hits else 1)
