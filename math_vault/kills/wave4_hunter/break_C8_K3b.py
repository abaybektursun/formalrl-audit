"""C8-K3b (wave4, re-attack of the 04:14 fix): the up-offset rule o_j = 0 only if |ZU| <= |ZU - u_j| on EVERY row of
the bucket column is defeated by ONE row per bucket that prefers the split.  Same up-bias cancellation as
break_C8_K3.py (x = c + small, U_j c = alpha, u = -alpha -> zu = O(0.3), A_u = alpha) plus a single row per bucket
with x perpendicular to c (A_u ~ 0, zu ~ -alpha): that row has |zu| > |zu - u|, so every column falls back to o = u and
the cancellation rows again store rn(A_u) with error u' alpha.  Exits 0 when the error ratio vs the f32-state engine
exceeds 2 on some cotangent for up16 or auto."""
import os, sys
os.environ["OMP_NUM_THREADS"] = os.environ["OPENBLAS_NUM_THREADS"] = "1"
sys.path[:0] = ["/workspace/claude-work/impl", "/workspace/claude-work/scratch/math-swarm-2/wave4/hunter"]
import numpy as np
from break_C8_K3 import base, ratios, KEYS


def mixed_offset(alpha=4.0, n_odd=1):
    s, rng = base(2)
    x, ops, GU, gu = s[0], s[2], s[4], s[5]
    d, M = x.shape[1], GU[0].shape[0] // 2
    c = rng.standard_normal(d); c /= np.linalg.norm(c)
    x[:] = c + 0.0125 * rng.standard_normal(x.shape)
    for e in np.unique(ops):                                  # n_odd rows per bucket orthogonal to c
        for i in np.flatnonzero(ops == e)[:n_odd]:
            v = rng.standard_normal(d); v -= (v @ c) * c
            x[i] = 0.2 * v / np.linalg.norm(v)
    for g in GU:
        g[M:] = alpha * c + 0.3 * rng.standard_normal((M, d)) / np.sqrt(d)
    gu[:, M:] = -alpha
    return s


if __name__ == "__main__":
    ok = False
    for n_odd in (0, 1):
        for sd in ("up16", "auto"):
            r, gated = ratios(mixed_offset(n_odd=n_odd), sd)
            worst = max(r, key=r.get)
            print("odd rows/bucket=%d %-4s gated=%s  " % (n_odd, sd, gated) + " ".join("%s:%.2f" % (k, r[k]) for k in KEYS)
                  + "  worst %s %.2fx" % (worst, r[worst]))
            ok |= n_odd == 1 and r[worst] > 2
    print("REPRODUCED" if ok else "NOT reproduced")
    sys.exit(0 if ok else 1)
