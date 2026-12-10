"""B10-K1b (wave4): the Chebyshev path itself (method 'cheb(it0=b4)', not the delegation artifact of break_B10_K1.py)
is MORE expensive than B4 on 'cliff' spectra: the l - k oversampling columns are filled by a cluster just below
s_{k+1} = gap s_k and everything outside the block sits at 1e-6 (rho_eff = (s_{l+1}/s_k)^2 ~ 1e-10).  The Ritz ratio
rho_hat = theta_l^2/theta_k^2 ~ 0.6 selects the filter on [0, b = theta_l^2], whose out-of-block damping is only
1/T_d(gamma) per cycle (|T_d(L(0))| = 1) while B4's plain step damps by (s_{l+1}/s_k)^2 ~ 1e-10 per iteration.
Cold k = 4 / 16, gap 0.8: B10 8 vs B4 6 iterations (ratio 0.75); warm (||dG|| = 0.1 s_{k+1}) k = 4: 9 vs 5 (0.50);
warm 0.3, gap 0.9: 13 vs 7 (0.50).  Both methods certify and reach sin-theta ~1e-7 (accuracy survives).
Exits 0 when B4/B10 gemm_flops_187 < 1 reproduces on the Chebyshev path."""
import os, sys
os.environ["OMP_NUM_THREADS"] = os.environ["OPENBLAS_NUM_THREADS"] = "1"   # counters depend on BLAS threading
sys.path[:0] = ["/workspace/claude-work/impl", "/workspace/claude-work/verify"]
import numpy as np
import b4_svdfree_subspace_tracking as B4
import b10_chebyshev_subspace_tracking as B10
from test_thm_b4_svdfree_subspace_tracking import oracle, sint


def cliff(m, n, k, gap, kt, ncl, seed):
    top = float(kt) ** (-np.arange(k) / max(k - 1, 1))
    s = np.concatenate([top, top[-1] * gap * 0.999 ** np.arange(ncl), np.full(min(m, n) - k - ncl, 1e-6)])
    rng = np.random.default_rng(seed)
    A = np.linalg.qr(rng.standard_normal((m, len(s))))[0]
    Bm = np.linalg.qr(rng.standard_normal((n, len(s))))[0]
    return ((A * s) @ Bm.T).astype(np.float32), s


def run(k, gap, amp):
    G, s = cliff(300, 700, k, gap, 10.0, max(16, k), 1)
    if amp is None:
        Ue, so, Ve = oracle(G, k)
        i4 = B4.topk_subspace(G, k)[3]
        U, V, _, i = B10.topk_subspace_cheb(G, k)
    else:
        i0 = B4.topk_subspace(G, k)[3]
        dG = np.random.default_rng(100).standard_normal(G.shape)
        G = (G + dG * (amp * s[k] / np.linalg.norm(dG, 2))).astype(np.float32)
        Ue, so, Ve = oracle(G, k)
        i4 = B4.update_subspace(G, None, i0["V_block"], k)[3]
        U, V, _, i = B10.update_subspace_cheb(G, None, i0["V_block"], k)
    e = max(sint(Ue, U), sint(Ve, V))
    r = i4["gemm_flops_187"] / i["gemm_flops_187"]
    print("k=%2d gap=%.1f warm=%-5s method=%-13s iters B10/B4=%2d/%2d  sin=%.1e cert=%s/%s  B4/B10 FLOPs=%.3f"
          % (k, gap, amp, i["method"], i["iters"], i4["iters"], e, i["certified"], i4["certified"], r))
    assert not (i["certified"] and e > 1e-6)
    return r < 1.0 and i["method"].startswith("cheb")


if __name__ == "__main__":
    hits = [run(4, 0.8, None), run(16, 0.8, None), run(4, 0.8, 0.1), run(4, 0.9, 0.3)]
    print("REPRODUCED (%d/4 Chebyshev-path cost regressions)" % sum(hits) if any(hits) else "NOT reproduced")
    sys.exit(0 if any(hits) else 1)
