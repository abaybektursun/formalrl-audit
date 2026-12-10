"""C8-K3c quantified (wave 5): column-structured upstream gradients break the measured 2x of BOTH state_dtype="auto"
(impl/c1_packed_gated_bilinear.py, ungated bucket -> rn(ZG - g)) and state_dtype="up16" (the mode THM-C8's guard recommends
"when upstream gradients may be adversarially column-structured").  Generic binary64 data (NOT (1,8,7)-exact: not C6-K1).

Construction (per bucket, E = 2, n = 128 rows, d = p = 1024, M = 256, SiLU):
  * 13 rows per bucket have x_t = c (unit vector; repeated token).  Gate row J: G_J = z0 c + spread (perp c), g_J = 0, so
    zg_tJ = z0, the SiLU phi'-zero (beta set so z0 is a (1,8,7) rounding midpoint), carried coherently by G_J x_t: the
    engine's own zg error is ~||c o c|| u' << u'|z0|.  Up row J: U_J = zuJ c (zuJ on a (1,8,7) midpoint).
  * Every other gate/up row is orthogonal to c (bias-carried on these rows: A = ZG - g = 0), so the forward-only gate
    statistic of the row is q0/q1 = 0.078 zuJ^2 / sum_gen (phi' zu)^2; zuJ is chosen to make it 1.99 < KAPPA_GATE^2 = 2.25:
    no bucket is gated.
  * Upstream: ybar_t = s D[:, J] with D having orthonormal columns -> Hbar0_t = ybar_t^T D = s e_J: the row's whole gate
    cotangent sits on the phi'-zero column.  s = 100, i.e. ||ybar_t|| = 100 vs ~32 for the generic rows (3x, not 1000x).
Metric: THM-C8's (relative L2 error vs the binary64 drop-in) / (same for the f32-state engine), per key.
Exit 0 = BROKEN (some key > 2x for auto with the f32 state < 2u AND the 16-bit state > 2u, and up16 w_bar > 2x)."""
import os
import sys

os.environ["OMP_NUM_THREADS"] = os.environ["OPENBLAS_NUM_THREADS"] = "1"
sys.path[:0] = ["/workspace/claude-work/impl"]
import numpy as np  # noqa: E402
from scipy.optimize import brentq  # noqa: E402

import c1_packed_gated_bilinear as C  # noqa: E402

KEYS, U8 = ("x", "w", "G", "U", "g", "u", "D", "dv"), 2.0 ** -8


def mid_below(v):                                       # largest (1,8,7) rounding midpoint <= v > 0
    sp = 2.0 ** (np.floor(np.log2(v)) - 7)
    return (np.floor(v / sp - 0.5) + 0.5) * sp


def silu_dzero(beta):
    return brentq(lambda z: (lambda s: s * (1 + beta * z * (1 - s)))(1 / (1 + np.exp(-beta * z))), -3, -0.5)


def build(seed=0, E=2, d=1024, p=1024, M=256, n=128, nbad=13, s_bad=100.0, kappa2=2.0, J=7):
    z1 = silu_dzero(1.0)
    beta = abs(z1) / mid_below(abs(z1))
    z0 = silu_dzero(beta)
    a = {"phi": "silu", "beta": beta, "tau": 1.0}
    rng = np.random.default_rng(seed)
    c = rng.standard_normal(d)
    c /= np.linalg.norm(c)
    P = np.eye(d) - np.outer(c, c)
    GU, gu, D = [], np.zeros((E, 2 * M)), []
    for r in range(E):
        G = rng.standard_normal((M, d)) / np.sqrt(d) @ P
        U = rng.standard_normal((M, d)) / np.sqrt(d) @ P
        G[J] = z0 * c + 0.3 * rng.standard_normal(d) / np.sqrt(d) @ P
        gu[r, :M], gu[r, M:] = rng.standard_normal(M), 0.3 * rng.standard_normal(M)
        gu[r, J] = gu[r, M + J] = 0.0
        zg, zu = G @ c + gu[r, :M], U @ c + gu[r, M:]                     # the bad rows' pre-activations
        f, df = C._act(zg, a)
        m = np.arange(M) != J
        coef = (C._d2(zg, a) * (G @ c))[J] ** 2
        zuJ = np.sqrt((kappa2 * np.sum((df * zu)[m] ** 2) - np.sum((C._d2(zg, a) * (G @ c) * zu)[m] ** 2)) / coef)
        U[J] = mid_below(zuJ) * c
        GU.append(np.concatenate([G, U]))
        D.append(np.linalg.qr(rng.standard_normal((p, M)))[0])
    N, ops = n * E, np.repeat(np.arange(E), n)
    x = rng.standard_normal((N, d))
    bad = np.zeros(N, bool)
    for r in range(E):
        bad[np.flatnonzero(ops == r)[:nbad]] = True
    x[bad] = c
    ybar = rng.standard_normal((N, p))
    for t in np.flatnonzero(bad):
        ybar[t] = s_bad * D[ops[t]][:, J]                                  # D^T ybar_t = s e_J
    return [x, np.arange(N), ops, rng.uniform(0.2, 1.0, N), GU, gu, D, 0.3 * rng.standard_normal((E, p)), ybar], a


def grads(s, a, eng, sd):
    x, rows, ops, w, GU, gu, D, dv, ybar = s
    _, c = C.forward(x, rows, ops, w, GU, gu, D, dv, engine=eng, state_dtype=sd, **a)
    gated, g, M = sorted(c.get("gated", [])), C.backward(c, ybar), GU[0].shape[0] // 2
    return dict(x=g["x"], w=g["w"], dv=g["dv"], D=np.concatenate([v.ravel() for v in g["D"] if v is not None]),
                G=np.concatenate([v[:M].ravel() for v in g["GU"] if v is not None]), g=g["gu"][:, :M],
                U=np.concatenate([v[M:].ravel() for v in g["GU"] if v is not None]), u=g["gu"][:, M:]), gated


if __name__ == "__main__":
    s, a = build()
    rel = lambda u, v: float(np.linalg.norm(np.asarray(u, float) - v) / np.linalg.norm(v))
    g64, gf = grads(s, a, False, "f32")[0], grads(s, a, True, "f32")[0]
    ef = {k: rel(gf[k], g64[k]) for k in KEYS}
    print("f32 state err/u:  " + " ".join("%s:%.2f" % (k, ef[k] / U8) for k in KEYS))
    res = {}
    for sd in ("auto", "up16"):
        gs, gated = grads(s, a, True, sd)
        e = {k: rel(gs[k], g64[k]) for k in KEYS}
        res[sd] = (e, gated)
        print("%-4s gated=%s ratio: " % (sd, gated) + " ".join("%s:%.2fx" % (k, e[k] / ef[k]) for k in KEYS)
              + " | err/u: " + " ".join("%s:%.2f" % (k, e[k] / U8) for k in KEYS))
    ea, ga = res["auto"]
    eu = res["up16"][0]
    auto_bad = [k for k in KEYS if ea[k] > 2 * ef[k] and ef[k] < 2 * U8 and ea[k] > 2 * U8]
    up_bad = [k for k in KEYS if eu[k] > 2 * ef[k]]
    print("auto keys > 2x with f32 < 2u and auto > 2u: %s (ungated: %s); up16 keys > 2x: %s" % (auto_bad, not ga, up_bad))
    ok = bool(auto_bad) and not ga and "w" in up_bad
    print("BROKEN" if ok else "NOT reproduced")
    sys.exit(0 if ok else 1)
