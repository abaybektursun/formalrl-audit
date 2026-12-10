"""B14 (impl/b14_residual_chebyshev_tracking.py, 05:58 version), wave 5: large kappa_top.  On the same sketch (seed=0)
B10 certifies, while B14's residual cycle perturbs the trajectory.  B14 then stops on B10's stall rule
(est 2.4e-5 -> 4.8e-5 inside the next cycle, it - it_c > 2) far above the floor.  It returns a subspace 50-150x less
accurate than B10's, uncertified (est honest, ~5e-5).  THM-B14: "correct and certified wherever B10 certifies".
s_res=None (B10 bit-for-bit) is the control.  Spectrum: 300 x 700, top-4 log-spaced [1, 1/kt], s_5 = g s_4, slow decay
g -> 0.985 g up to l = 20, then a geometric tail from 0.95 * 0.98 g s_4 down to 1e-4 (impl-independent generator below).
Exit 0 = BROKEN (B10 sin-theta <= 1e-6 and B14 sin-theta > 1e-6 on the same seed, in some case)."""
import os
import sys

os.environ["OMP_NUM_THREADS"] = os.environ["OPENBLAS_NUM_THREADS"] = "1"
sys.path[:0] = ["/workspace/claude-work/impl"]
import numpy as np  # noqa: E402

import b10_chebyshev_subspace_tracking as B10  # noqa: E402
import b14_residual_chebyshev_tracking as B14  # noqa: E402


def spec_G(m, n, k, kt, g, td, seed):
    rng = np.random.default_rng(seed)
    r = min(m, n)
    top = float(kt) ** (-np.arange(k) / max(k - 1, 1))
    sk, l = top[-1], k + max(16, k)
    pre = np.linspace(g, g * 0.985, l - k) * sk
    nt = r - l
    tail = g * 0.98 * sk * td * (1e-4 / td) ** (np.arange(nt) / max(nt - 1, 1))
    s = np.concatenate([top, pre, tail])[:r]
    A = np.linalg.qr(rng.standard_normal((m, r)))[0]
    B = np.linalg.qr(rng.standard_normal((n, r)))[0]
    return ((A * s) @ B.T).astype(np.float32)


def sin_theta(G, k, U, V):
    Uo, so, Vto = np.linalg.svd(G.astype(np.float64), full_matrices=False)
    f = lambda E, X: float(np.linalg.norm(X.astype(np.float64) - E @ (E.T @ X.astype(np.float64)), 2))
    return max(f(Uo[:, :k], U), f(Vto[:k].T, V))


if __name__ == "__main__":
    bad = 0
    for kt, g, gseed in ((1e5, 0.85, 12), (3e4, 0.9, 6)):
        G = spec_G(300, 700, 4, kt, g, 0.95, gseed)
        res = {}
        for nm, f in (("B10", B10.topk_subspace_cheb), ("B14", B14.topk_subspace_res),
                      ("B14 s_res=None", lambda G_, k_, **kw: B14.topk_subspace_res(G_, k_, s_res=None, **kw))):
            U, V, s, i = f(G, 4, seed=0)
            res[nm] = (sin_theta(G, 4, U, V), i)
            print("kt=%g g=%.2f %-15s sin-theta=%.2e est=%.2e certified=%s iters=%d gemm=%.3g kinds=%s est_hist[-4:]=%s" % (
                kt, g, nm, res[nm][0], i["est"], i["certified"], i["iters"], i["gemm_flops_187"], i.get("kinds", ""),
                ["%.1e" % h for h in i["est_hist"][-4:]]))
        hit = res["B10"][0] <= 1e-6 and res["B14"][0] > 1e-6
        bad += hit
        print("   -> B14/B10 sin-theta ratio %.0fx%s" % (res["B14"][0] / res["B10"][0], "  <- BROKEN" if hit else ""))
    print("BROKEN (%d)" % bad if bad else "NOT reproduced")
    sys.exit(0 if bad else 1)
