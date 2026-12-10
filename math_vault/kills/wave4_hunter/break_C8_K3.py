"""C8-K3 (wave4): state_dtype="up16"/"auto" (impl/c1_packed_gated_bilinear.py, 03:52) is NOT within 2x of the
binary32-state engine error on every cotangent.
 (1) up16 AND auto, up-bias cancellation: rows share a direction c (x = c + small), U_j c = alpha, bias u = -alpha, so
     zu = A_u + u is O(0.3) while the stored value rn(zu - u) = rn(A_u) carries u'|alpha|: the relative zu error is
     ~alpha/|zu| times u'.  dZG = hb phi' zu, H = phi zu and w_bar inherit it: at alpha = 4, w 8.0x, G 6.8x, g 6.7x,
     D 6.8x, x 2.0x (f32-state engine 0.1-1 u).  The C6 bias split, kept for the up half, fails here; the
     auto gate does not look at ZU at all.  (A learned bias that cancels a large shared activation direction.)
 (2) auto only, the gate statistic sees phi, phi', A, zu but not the row weights hb = w * (ybar D): a bucket with
     10% rows at the SiLU phi' zero (the C6-K3 construction) has gate kappa^2 below KAPPA_GATE^2 -> bf187; when those
     rows carry a 1000x larger upstream ybar, g_bar is 4.7x the f32-state error (G_bar up to 3.8x at 1e4x).
Exits 0 when both reproduce."""
import os, sys
os.environ["OMP_NUM_THREADS"] = os.environ["OPENBLAS_NUM_THREADS"] = "1"
sys.path[:0] = ["/workspace/claude-work/impl"]
import numpy as np
import c1_packed_gated_bilinear as C

U, KEYS = 2.0 ** -8, ("x", "w", "G", "U", "g", "u", "D", "dv")
SILU = dict(phi="silu", beta=1.3, tau=1.0)


def grads(s, eng, sd):
    x, rows, ops, w, GU, gu, D, dv, ybar = s
    _, c = C.forward(x, rows, ops, w, GU, gu, D, dv, engine=eng, state_dtype=sd, **SILU)
    gated, g, M = sorted(c.get("gated", [])), C.backward(c, ybar), GU[0].shape[0] // 2
    return dict(x=g["x"], w=g["w"], dv=g["dv"], D=np.concatenate([v.ravel() for v in g["D"] if v is not None]),
                G=np.concatenate([v[:M].ravel() for v in g["GU"] if v is not None]), g=g["gu"][:, :M],
                U=np.concatenate([v[M:].ravel() for v in g["GU"] if v is not None]), u=g["gu"][:, M:]), gated


def ratios(s, sd):
    rel = lambda a, b: float(np.linalg.norm(np.asarray(a, float) - b) / np.linalg.norm(b))
    g64, gf, (gs, gated) = grads(s, False, "f32")[0], grads(s, True, "f32")[0], grads(s, True, sd)
    return {k: rel(gs[k], g64[k]) / rel(gf[k], g64[k]) for k in KEYS}, gated


def base(seed, E=2, d=256, M=256, p=256, n=128):
    rng = np.random.default_rng(seed)
    GU = [rng.standard_normal((2 * M, d)) / np.sqrt(d) for _ in range(E)]
    D = [rng.standard_normal((p, M)) / np.sqrt(M) for _ in range(E)]
    gu, dv = 0.3 * rng.standard_normal((E, 2 * M)), 0.3 * rng.standard_normal((E, p))
    N = n * E
    return [rng.standard_normal((N, d)), np.arange(N), np.repeat(np.arange(E), n), rng.uniform(0.2, 1.0, N),
            GU, gu, D, dv, rng.standard_normal((N, p))], rng


def up_bias_cancel(alpha=4.0):
    s, rng = base(2)
    x, GU, gu = s[0], s[4], s[5]
    d, M = x.shape[1], GU[0].shape[0] // 2
    c = rng.standard_normal(d); c /= np.linalg.norm(c)
    x[:] = c + 0.0125 * rng.standard_normal(x.shape)
    for g in GU:
        g[M:] = alpha * c + 0.3 * rng.standard_normal((M, d)) / np.sqrt(d)
    gu[:, M:] = -alpha
    return s


def mixed_gate(frac=0.1, ybad=1e3, z0=-1.27846 / 1.3):
    s, rng = base(3)
    x, ops, GU, gu, ybar = s[0], s[2], s[4], s[5], s[8]
    d, M = x.shape[1], GU[0].shape[0] // 2
    c = rng.standard_normal(d); c /= np.linalg.norm(c)
    bad = np.zeros(len(ops), bool)
    for e in np.unique(ops):
        idx = np.flatnonzero(ops == e)
        bad[idx[: int(round(frac * len(idx)))]] = True
    x[bad] = c + 0.02 * rng.standard_normal((bad.sum(), d)) / np.sqrt(d)
    xb = rng.standard_normal(((~bad).sum(), d)); x[~bad] = xb - np.outer(xb @ c, c)
    for g in GU:
        g[:M] = z0 * c + 0.05 * rng.standard_normal((M, d)) / np.sqrt(d) + rng.standard_normal((M, d)) / np.sqrt(d)
    gu[:, :M] = 0.0
    ybar[bad] *= ybad
    return s


if __name__ == "__main__":
    ok = True
    for sd in ("up16", "auto"):
        r, gated = ratios(up_bias_cancel(), sd)
        print("(1) up-bias cancel %-4s gated=%s  " % (sd, gated) + " ".join("%s:%.2f" % (k, r[k]) for k in KEYS))
        ok &= max(r.values()) > 2
    r, gated = ratios(mixed_gate(), "auto")
    print("(2) mixed bucket auto gated=%s  " % gated + " ".join("%s:%.2f" % (k, r[k]) for k in KEYS))
    ok &= max(r.values()) > 2 and not gated
    print("REPRODUCED (error ratio vs f32-state engine > 2)" if ok else "NOT reproduced")
    sys.exit(0 if ok else 1)
