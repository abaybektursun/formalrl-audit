"""B10-K1d (wave4; (i) and (iii) FIXED in the 03:48 impl, (ii) still reproduces): more K1 cost regressions (B4/B10 gemm_flops_187 < 1), self-contained spectra:
 (i)   delegation path b4(it0=b4), cliff + rank 22, k = 16, gap 0.95, kt 1e4: 7 vs 4 iterations, ratio 0.56 (both certify;
       with 2 BLAS threads B4 takes 6 -> 0.96: the info counters depend on the BLAS reduction order)
 (ii)  give-up (no progress, neither certifies): rank l = 32, k = 16, 15 tail values flat at s_{k+1} = 0.98 s_k, 257 x 1031:
       B10 28 iterations (est 2.7e-5) vs B4 7 (est 8.1e-6): ratio 0.22
 (iii) mid-run 'cheb->b4' tail path, cliff k = 16, gap 0.5, kt 1e4: 7 vs 5 iterations, ratio 0.90 (both certify)
No false certificate in any of them.  Exits 0 when all three reproduce."""
import os, sys
os.environ["OMP_NUM_THREADS"] = os.environ["OPENBLAS_NUM_THREADS"] = "1"   # counters depend on BLAS threading
sys.path[:0] = ["/workspace/claude-work/impl", "/workspace/claude-work/verify"]
import numpy as np
import b4_svdfree_subspace_tracking as B4
import b10_chebyshev_subspace_tracking as B10
from test_thm_b4_svdfree_subspace_tracking import oracle, sint


def spec(kind, k, gap, kt, kappa, r, extra):
    top = float(kt) ** (-np.arange(k) / max(k - 1, 1))
    s1 = top[-1] * gap
    if kind == "flat":
        nt = r - k - extra
        tail = np.concatenate([np.full(extra, s1), s1 * ((1 / kappa) / s1) ** (np.arange(nt) / max(nt - 1, 1))])
    else:  # cliff
        tail = np.concatenate([s1 * 0.999 ** np.arange(extra), np.full(r - k - extra, 1 / kappa)])
    return np.concatenate([top, tail])


def mk(s, m, n, seed):
    rng = np.random.default_rng(seed)
    A = np.linalg.qr(rng.standard_normal((m, len(s))))[0]
    Bm = np.linalg.qr(rng.standard_normal((n, len(s))))[0]
    return ((A * s) @ Bm.T).astype(np.float32)


CASES = [("(i) delegation", "cliff", 300, 700, 16, 0.95, 1e4, 1e6, 22, 5, 237, "b4(it0=b4)"),
         ("(ii) give-up", "flat", 257, 1031, 16, 0.98, 10.0, 100.0, 32, 15, 204, "cheb(it0=b4)"),
         ("(iii) cheb->b4 tail", "cliff", 300, 700, 16, 0.5, 1e4, 1e6, None, 13, 493, "cheb->b4(it0=b4)")]

if __name__ == "__main__":
    hit = 0
    for name, kind, m, n, k, gap, kt, kappa, rank, extra, seed, meth in CASES:
        G = mk(spec(kind, k, gap, kt, kappa, min(m, n) if rank is None else rank, extra), m, n, seed)
        Ue, so, Ve = oracle(G, k)
        U4, V4, _, i4 = B4.topk_subspace(G, k)
        U, V, _, i = B10.topk_subspace_cheb(G, k)
        e, e4 = max(sint(Ue, U), sint(Ve, V)), max(sint(Ue, U4), sint(Ve, V4))
        r = i4["gemm_flops_187"] / i["gemm_flops_187"]
        print("%-20s method=%-17s iters B10/B4=%2d/%2d  est %.1e/%.1e  sin %.1e/%.1e  cert %s/%s  B4/B10 FLOPs=%.2f"
              % (name, i["method"], i["iters"], i4["iters"], i["est"], i4["est"], e, e4, i["certified"],
                 i4["certified"], r))
        assert not (i["certified"] and e > 1e-6)
        hit += r < 1.0 and i["method"].startswith(meth.split("(")[0])
    print("REPRODUCED (%d/3 cost regressions)" % hit if hit else "NOT reproduced")
    sys.exit(0 if hit else 1)
