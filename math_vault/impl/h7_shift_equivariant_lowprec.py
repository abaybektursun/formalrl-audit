"""Shift-equivariant (1,8,7) advantage pipeline + exact / midpoint-threshold hard decisions for the E-track estimators
-- drop-in (H7; scratch/coord-3/wave4/h7/PART_H7.md).  Wraps impl/e1, e3, e5, e9 (imported, never modified).
(1) SHIFT x = R - c, c fixed BEFORE the batch (prior / previous pooled mean / per-context prior, constant per group);
    LOO / EWS on store(x), A = store(store(x) - store(b_x)): ||A^ - A||_2 <= K ||A||_2 (H7.1/2; exact A, unrounded R),
    K = u_s + (1+u_s)[(1+u_s)(u_s + g'(1+u_s)) sqrt(1+rho^2) + u_s sqrt(Gmin^-2+rho^2)], g' = gamma^op_{2ceil(lgG)+1},
    rho^2 = sum_q (G_q/(G_q-1))^2 G_q (mean_q R - c_q)^2/||A||^2; baseline exactly unbiased (H7.3).  EWS exact=True: all
    coefficients / decisions exact on (R, W).  Stores: rn7 (one rounding).  Tie-safe midpoints; exact decisions."""
from __future__ import annotations
import math, os, sys  # noqa: E401
from fractions import Fraction
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from e1_unbiased_baselines_shrinkage_tilt import fmt_ops, loo_mean, loo_sum, rn_1_8_7  # noqa: E402
from e3_stale_replay_cov_gate import C_BAR, GATE_FRACTION, GATE_OMEGA, SIGMA2_MAX  # noqa: E402
from e5_ews_crossfit_shrinkage import (C_NEAR, FILL, N_MIN_OTHER, R_OUT, SPLIT, Z_GUARD, context_stats, csr,  # noqa
                                       ews_coefficients, exclusive_sums, outlier, peer_minmax, peer_stats, _lam)
from e9_estimator_toolkit import DT, L0, L1, _st, length_reg  # noqa: E402

# Tie-safe midpoints ('y > m' needs RN(m) < m, 'y < m' needs RN(m) > m); exp(m) - 1 = the effective eps.
CLIP_HI_F7, CLIP_LO_F7 = 0.18212890625, -0.22314453125   # 186.5, -228.5 * 2^-10: 1 + eps = 1.19976884, 0.79999922
CLIP_HI_B32, CLIP_LO_B32 = 0.18232155591249466, -0.2231435552239418     # 24470785 / 2^27, -29949821 / 2^27
LOG_CBAR_F7 = 0.689453125            # 176.5 * 2^-8: truncation flag zl > m, cbar = 1.99262552 (177.5 is NOT tie-safe)
TRUNC_GUARD_F7 = 0.0499267578125     # 204.5 * 2^-12: KmaxGuard running mean > m
SIGMA2_MAX_F7 = 0.3564453125         # 182.5 * 2^-9: cache-law guard k v <= m (fail test 'k v > m')
SPLIT_F7 = 0.501953125               # 0.5 + 2^-9: v2.1 split on F7-rounded rewards (0.5 itself is a grid point)

def rn7(x):
    """CORRECTLY rounded binary64 -> (1,8,7) (RN-even): round-to-odd to binary32, then rn_1_8_7 (24 >= 8 + 2 bits)."""
    t = (x := np.asarray(x, np.float64)).astype(np.float32)
    t = np.where(np.abs(t.astype(np.float64)) > np.abs(x), np.nextafter(t, np.float32(0)), t)     # truncate
    t = (t.view(np.uint32) | (t.astype(np.float64) != x).astype(np.uint32)).view(np.float32)    # sticky bit: odd
    return rn_1_8_7(t).reshape(x.shape)
def _store(fmt, correct=True):       # ONE correct rounding into fmt (rn7: e7 / f7); correct=False: impl/e1's store
    return (lambda v: rn7(v).astype(np.float64)) if correct and fmt in ("e7", "f7") else fmt_ops(fmt)[0]

def midpoint(x, fmt="f7", test=">"):
    """Nearest tie-safe cell boundary m of fmt ("f7" | "b32") to x: RN(y) > m <=> y > m (">"; "<" alike) for real y
    under ONE correct rounding (rn7); rn_1_8_7 of binary64 flips (m, m + ulp32(m)/2] (">"), [m - ulp32(m)/2, m) "<"."""
    p, r = (8, lambda v: float(rn7([v])[0])) if fmt == "f7" else (24, lambda v: float(np.float32(v)))
    pts = sorted({r(x * (1 + j * 2.0 ** -(p + 2))) for j in range(-24, 25)})
    ok = [(a + b) / 2 for a, b in zip(pts, pts[1:]) if (r((a + b) / 2) < (a + b) / 2) == (test == ">")]
    return min(ok, key=lambda m: abs(m - x))

def two_sum(a, b, fmt="b64"):
    """Knuth TwoSum in the arithmetic of fmt (b64 | b32 | f7): s = fl(a + b), e = a + b - s EXACTLY (RN, finite)."""
    bb = (r := fmt_ops(fmt)[1])((s := r(a + b)) - a)
    return s, r(r(a - r(s - bb)) + r(b - bb))

def gt_sum(a, b, thr, fmt="b64"):
    """Exact a + b > thr; thr in the arithmetic's grid, or (f7) a tie-safe F7 midpoint (Thm H7.5)."""
    with np.errstate(invalid="ignore"):
        s, e = two_sum(np.asarray(a, np.float64), np.asarray(b, np.float64), fmt)
        return (s > thr) | ((s == thr) & (e > 0))

def _cvec(c, o=None):                # scalar c stays a scalar (no O(N) pass); arrays are per sample
    return float(c) if np.ndim(c) == 0 else np.asarray(c, np.float64)[slice(None) if o is None else o]

def ews_baseline_shift(x, W, off, c=0.0, fmt="b64", n_min=N_MIN_OTHER, z=Z_GUARD, r_out=R_OUT, fill=FILL,
                       split=SPLIT, c_near=C_NEAR, exact=False, R=None, correct=True):
    """impl/e5 ews_baseline on x = R - c (CSR; c constant per group) -> (b - c stored, lam, t - c); split / c_near see
    unshifted values.  exact: (lam, t) = ews_coefficients_exact(R (default x + c), W), shift / fmt invariant (H7.9).
    correct: binary64 -> (1,8,7) stores by rn7 (single rounding); correct=False, c = 0: e5 bit for bit."""
    store, off, cg = _store(fmt, correct), np.asarray(off, np.int64), _cvec(c)
    grp, Rs = np.repeat(np.arange(len(n := np.diff(off))), n), store(np.asarray(x, np.float64))
    loo = loo_mean(Rs, off, fill=store(fill - cg), fmt=fmt)
    if len(n) <= n_min:
        return loo, np.zeros(len(Rs)), np.zeros(len(n))
    if exact:
        lg, t, _ = ews_coefficients_exact(x + cg if R is None else R, W, off, n_min, z, r_out, fill, split, c_near)
        t = t - (cg if np.ndim(cg) == 0 else cg[off[:-1]])
        return store(np.where(lg > 0, loo + lg * (t[grp] - loo), loo)), lg, t
    Ws, loo64 = store(np.ones_like(Rs) if W is None else np.asarray(W, np.float64)), loo_mean(Rs, off, fill=fill - cg)
    lam, t, _, _ = ews_coefficients(E := exclusive_sums(context_stats(Rs, Ws, loo64, off)), n_min, z)
    lg, tg = lam[grp] * (n[grp] >= 2), t[grp]
    lg = lg if r_out is None else np.where(outlier(Ws, off, E, r_out, fill), 0.0, lg)
    pmin, pmax = peer_minmax(Rs, off)
    if split is not None:
        st = np.where(pmin == pmax, np.where(gt_sum(pmin, cg, split), 2, 1), 0)
        X = exclusive_sums(peer_stats(Rs, Ws, loo64, off, st))
        for side in (1, 2):
            ext = _lam(t, E[:, 0], *X[:, 8 * side - 8:8 * side].T, E[:, 0] >= n_min, z)
            lg = np.where(st == side, np.minimum(lg, ext[grp]), lg)
    if c_near is not None:
        sw, swr = loo_sum(Ws, off), loo_sum(Ws * Rs, off)
        ew, lu, dlt = np.where(sw > 0, swr / np.where(sw > 0, sw, 1.0), loo64), loo64 + cg, tg - loo64
        se = np.sqrt(np.maximum(lu * (1 - lu), 0.0) / np.maximum(n[grp] - 1, 1))
        lg = np.where((pmin != pmax) & ~((dlt * (ew - loo64) > 0) | (np.abs(dlt) <= c_near * se)), 0.0, lg)
    return store(np.where(lg > 0, loo + lg * (tg - loo), loo)), lg, t

def shift_advantages(R, gid, c=0.0, W=None, L=None, beta_rel=0.0, L_max=None, stein=False, fmt="b64",
                     with_baseline=False, exact=False, correct=True):
    """impl/e9 `advantages` on x = R - c (input order); length price via l0 -> L0 + L1 c (p = LOO(x) + c), exact in
    real arithmetic.  with_baseline: also b = b_x + c.  exact / correct: as ews_baseline_shift (correct=False, c = 0:
    impl/e9 bit for bit)."""
    if len(R) == 0:
        return np.zeros(0, DT[fmt])
    o, off, inv = csr(gid)
    R, cg = np.asarray(R, np.float64)[o], _cvec(c, o)
    if np.ndim(cg) and np.any(cg != np.repeat(cg[off[:-1]], np.diff(off))):
        raise ValueError("c must be constant within each context (else the LOO algebra is not shift invariant)")
    b = ews_baseline_shift(x := R - cg, None if W is None else np.asarray(W, np.float64)[o], off, cg, fmt,
                           n_min=N_MIN_OTHER if stein else 10 ** 18, exact=exact, R=R, correct=correct)[0]
    xs, Ls = _store(fmt, correct)(x), None if beta_rel == 0 else np.asarray(L, np.float64)[o]
    A = _st(_st(xs, fmt) - _st(b, fmt), fmt) if beta_rel == 0 else length_reg(xs, Ls, off, b, beta_rel / (
        Ls.max() if L_max is None else L_max), l0=np.asarray(L0 + L1 * cg, DT[fmt]), fmt=fmt)
    return (A[inv], (np.asarray(b, np.float64) + cg)[inv]) if with_baseline else A[inv]

def clip_flags(lp_new, lp_old, A, lo=CLIP_LO_F7, hi=CLIP_HI_F7, fmt="b64"):
    """PPO-clip 'gradient off' flags (A > 0 & Delta > hi, A < 0 & Delta < lo), Delta = lp_new - lp_old, EXACT: same
    output for fmt b64 / b32 / f7 on F7 inputs and b64 / b32 on b32 inputs (Thm H7.5)."""
    a, b, A = (np.asarray(v, np.float64) for v in (lp_new, lp_old, A))
    return (A > 0) & gt_sum(a, -b, hi, fmt), (A < 0) & gt_sum(-a, b, -lo, fmt)

def gate_select(coef, logp, ent, mask=None, fraction=GATE_FRACTION, omega=GATE_OMEGA, shard=None, fmt="b64"):
    """impl/e3 cov_gate(on, 'nat') ranked EXACTLY (Thm H7.6): C = (hi, lo) = TwoSum(A lp, A H), exact products (b64:
    b32 inputs; b32: F7 inputs, products 0 or in [2^-133, 2^128)); exact ties -> lower index; k as e3 (binary64)."""
    if fraction <= 0:
        return coef, np.zeros(np.shape(coef), bool)
    A, lp, H = (np.asarray(x, np.float64).ravel() for x in (coef, logp, ent))
    v = np.ones(A.size, bool) if mask is None else np.asarray(mask, bool).ravel()
    s = np.zeros(A.size, np.int64) if shard is None else np.unique(np.ravel(shard), return_inverse=True)[1]
    hi, lo = two_sum((r := fmt_ops(fmt)[1])(A * np.where(v, lp, 0.0)), r(A * np.where(v, H, 0.0)), fmt)
    hi, lo = np.where(v, hi, -np.inf), np.where(v, lo, 0.0)
    o, rank = np.lexsort((np.arange(A.size), -lo, -hi, s)), np.empty(A.size, np.int64)
    rank[o] = np.arange(A.size) - np.searchsorted(s[o], s[o])
    k = np.floor(fraction * np.bincount(s, v)).astype(np.int64)      # e3's IEEE expression (deterministic)
    det = (rank < k[s]) & ((hi > omega) | ((hi == omega) & (lo > 0))) & v
    return np.where(det, 0.0, A).reshape(np.shape(coef)).astype(np.asarray(coef).dtype), det.reshape(np.shape(coef))

def trunc_flags(ell, jhat, c_bar=C_BAR):
    """Exact e3 truncation flags ell + log jhat > log c_bar (jhat NaN / <= 0: False): binary64 outside the rigorous
    band 32u(|ell| + |log jhat| + |log c_bar|), interval arithmetic (mpmath.iv) inside it (Thm H7.7)."""
    import mpmath
    ell, jh = np.asarray(ell, np.float64), np.asarray(jhat, np.float64)
    lj = np.log(np.where(ok := jh > 0, jh, 1.0))
    d, band = ell + lj - math.log(c_bar), 32 * 2.0 ** -53 * (np.abs(ell) + np.abs(lj) + abs(math.log(c_bar)))
    out = ok & (d > band)
    for i in np.flatnonzero(ok & (np.abs(d) <= band)):     # tie only if c_bar == jhat (Hermite-Lindemann)
        e, j, dd = float(ell.flat[i]), float(jh.flat[i]), None
        for prec in (80, 160, 320, 640, 1280, 2560) if c_bar != j else ():
            mpmath.iv.prec = prec
            dd = mpmath.iv.mpf(e) - mpmath.iv.log(mpmath.iv.mpf(c_bar) / mpmath.iv.mpf(j))
            if dd.a > 0 or dd.b < 0:
                break
        out.flat[i] = e > 0 if dd is None else bool(dd.a > 0)
    return out

def _s2(a, b):                       # exact sign of a + b sqrt2 (a, b rational)
    sa, sb = (a > 0) - (a < 0), (b > 0) - (b < 0)
    return (sa or sb) if sa * sb >= 0 else sa * ((a * a > 2 * b * b) - (a * a < 2 * b * b))
def _s6(a, b, c, d):                 # exact sign of a + b sqrt2 + c sqrt3 + d sqrt6 = P + Q sqrt3
    p, q = _s2(a, b), _s2(c, d)
    return (p or q) if (p == q or p * q == 0) else p * _s2(a * a + 2 * b * b - 3 * c * c - 6 * d * d,
                                                           2 * a * b - 6 * c * d)

def stale_guard(ell, age, ctx, pool, sigma2_max=SIGMA2_MAX):
    """Exact e3 cache-law guard per entry: k_j v_q <= sigma2_max, k = max(age, 1), v_q = sample variance of ell/sqrt(k)
    over the pool entries of q (>= 2, all finite; else False as e3's NaN); Q(sqrt2, sqrt3): integer pool ages <= 4."""
    k, ell, ctx = np.maximum(np.asarray(age, np.float64), 1), np.asarray(ell, np.float64), np.asarray(ctx)
    pool, out = np.asarray(pool, bool), np.zeros(len(k), bool)
    if sigma2_max != np.inf and np.any((k[pool] > 4) | (k[pool] != np.round(k[pool]))):
        raise ValueError("exact guard needs integer pool ages <= 4")
    for q in np.unique(ctx) if sigma2_max != np.inf else ():
        P = np.flatnonzero(pool & (ctx == q))
        if len(P) < 2 or not np.isfinite(ell[P]).all():
            continue
        f, nn = {i: Fraction(float(ell[i])) for i in P}, len(P)
        T = {j: sum((f[i] for i in P if k[i] == j), Fraction(0)) for j in (1, 2, 3, 4)}
        a0, b0, c0 = T[1] + T[4] / 2, T[2] / 2, T[3] / 3          # sum x = a0 + b0 sqrt2 + c0 sqrt3
        base = nn * sum(f[i] ** 2 / int(k[i]) for i in P) - a0 * a0 - 2 * b0 * b0 - 3 * c0 * c0   # = n(n-1)v - surds
        for i in np.flatnonzero(ctx == q):          # k_i v <= s2  <=>  s2 n(n-1) - k_i (base - surd part) >= 0
            out[i] = _s6(Fraction(sigma2_max) * nn * (nn - 1) - (kq := Fraction(float(k[i]))) * base,
                         *(2 * kq * v for v in (a0 * b0, a0 * c0, b0 * c0))) >= 0
    return out | (sigma2_max == np.inf)

def _ints(x):
    """Finite values -> (python ints m (object array), E) with x = m / 2^E exactly (ValueError if not finite)."""
    if not np.all(np.isfinite(x)):
        raise ValueError("exact EWS decisions need finite R, W (e5 propagates NaN into every other context's sums)")
    fr = [float(v).as_integer_ratio() for v in np.ravel(x)]
    E = max((d.bit_length() - 1 for _, d in fr), default=0)
    return np.array([p << (E - d.bit_length() + 1) for p, d in fr], dtype=object), E

def outlier_exact(Ws, off, r_out=R_OUT, fill=FILL):
    """impl/e5 `outlier` decided EXACTLY for any stored W (e5's int64 path covers integer W only): G_q >= 2:
    ng sum_{h!=g} W_h > r_out (G_q - 1) s0 (ng = 0: False, as e5's int path); G_q = 1: fill > r_out wbar (H7.8)."""
    n, (w, E), (rn, rd) = np.diff(off := np.asarray(off, np.int64)), _ints(Ws), Fraction(r_out).as_integer_ratio()
    S, two = [int(w[a:b].sum()) if b > a else 0 for a, b in zip(off[:-1], off[1:])], n >= 2
    S0, NG, out = sum(s for s, t in zip(S, two) if t), int((n * two).sum()), np.zeros(len(w), bool)
    for q, (a, b) in enumerate(zip(off[:-1], off[1:])):
        s0, ng = (S0 - S[q], NG - int(n[q])) if two[q] else (S0, NG)
        out[a:b] = (ng * rd * (S[q] - w[a:b]) > rn * int(n[q] - 1) * s0 if n[q] >= 2
                    else Fraction(fill) > (Fraction(rn * s0, rd * ng * 2 ** E) if ng > 0 else 0))
    return out

def _rows(r, w, ER, EW, off, keep):
    """EXCLUSIVE (total - own) exact sums per context [cnt, s0, s1, s2, s3, al, be, al^2, al be, be^2, ng] of e5
    context_stats (keep all) / peer_stats (keep = stratum): W masked by keep and G_q >= 2, LOO over the context."""
    n, rows = np.diff(off), []
    for q, (a, b) in enumerate(zip(off[:-1], off[1:])):
        kk, rq, two = max(int(n[q]) - 1, 1), r[a:b], int(n[q] >= 2)
        wq, e = w[a:b] * keep[a:b] * two, kk * rq - (L := int(rq.sum()) - rq)   # L, e: (G-1) LOO_g, (G-1)(R_g - LOO_g)
        F1, F2 = (lambda v: Fraction(int(v), kk << (EW + ER))), (lambda v: Fraction(int(v), kk * kk << (EW + 2 * ER)))
        al, be = F1((wq * e).sum()), F2((wq * e * L).sum())
        rows.append([two, Fraction(int(wq.sum()), 1 << EW), Fraction(int((wq * rq).sum()), 1 << (EW + ER)),
                     F1((wq * L).sum()), F2((wq * L * L).sum()), al, be, al * al, al * be, be * be, two * int(n[q])])
    tot = [sum(col, Fraction(0)) for col in zip(*rows)] if rows else []
    return [[T - v for T, v in zip(tot, row)] for row in rows]
def _lam_exact(t, cnt, s0, s2, s3, al, be, al2, ab, be2, ok, z):
    """e5 _lam in rationals -> (clip(N/Q, 0, 1) or 0, guard passed): N > z sqrt(m var) <=> N > 0, N^2 > z^2 m var."""
    N, Q, m = t * al - be, t * t * s0 - 2 * t * s2 + s3, max(cnt, 2)
    var = max(t * t * al2 - 2 * t * ab + be2 - N * N / m, 0) / (m - 1)
    ok = ok and Q > 0 and (z is None or (cnt >= 2 and math.isfinite(z) and N > 0
                                         and N * N > Fraction(z) ** 2 * m * var))
    return (min(max(N / Q, Fraction(0)), Fraction(1)) if ok else Fraction(0)), ok

def ews_coefficients_exact(R, W, off, n_min=N_MIN_OTHER, z=Z_GUARD, r_out=R_OUT, fill=FILL, split=SPLIT,
                           c_near=C_NEAR):
    """e5 EWS v2.2 rule in EXACT rationals on (R, W) (CSR, finite) -> (lam (N,), t (B,), CI guard (B,)), lam and t
    rounded once.  Every decision (active, Q > 0, CI, outlier, v2.1 strata, v2.2 sign / band) is exact (H7.9)."""
    off, R = np.asarray(off, np.int64), np.asarray(R, np.float64)
    n, W = np.diff(off), np.ones(len(R)) if W is None else np.asarray(W, np.float64)
    (r, ER), (w, EW), grp = _ints(R), _ints(W), np.repeat(np.arange(len(n)), n)
    E = _rows(r, w, ER, EW, off, np.ones(len(R), bool))
    t = [e[2] / e[1] if e[0] >= n_min and e[1] > 0 else Fraction(0) for e in E]
    lo = [_lam_exact(t[q], e[0], e[1], *e[3:10], e[0] >= n_min and e[1] > 0, z) for q, e in enumerate(E)]
    lg = [lo[q][0] if n[q] >= 2 else Fraction(0) for q in grp]
    if r_out is not None:
        lg = [Fraction(0) if f else v for v, f in zip(lg, outlier_exact(W, off, r_out, fill))]
    pmin, pmax = peer_minmax(R, off)
    if split is not None:                                           # v2.1 strata: exact compares of the input R
        st = np.where(pmin == pmax, np.where(pmin > split, 2, 1), 0)
        for side in (1, 2):
            X = _rows(r, w, ER, EW, off, st == side)
            ext = [_lam_exact(t[q], E[q][0], x[1], *x[3:10], E[q][0] >= n_min, z)[0] for q, x in enumerate(X)]
            lg = [min(v, ext[q]) if s_ == side else v for v, q, s_ in zip(lg, grp, st)]
    if c_near is not None:                                          # v2.2: exact signs and binomial band
        S3 = [(int(r[a:b].sum()), int(w[a:b].sum()), int((w[a:b] * r[a:b]).sum())) for a, b in zip(off[:-1], off[1:])]
        for g in np.flatnonzero(np.array([v > 0 for v in lg], bool) & (pmin != pmax)):
            q, kk, rg, wg = grp[g], int(n[grp[g]] - 1), int(r[g]), int(w[g])
            ll, sw, swr = Fraction(S3[q][0] - rg, kk << ER), S3[q][1] - wg, S3[q][2] - wg * rg
            d, ew = t[q] - ll, Fraction(swr, sw << ER) if sw > 0 else ll
            if not (d * (ew - ll) > 0 or d * d * kk <= Fraction(c_near) ** 2 * max(ll * (1 - ll), 0)):
                lg[g] = Fraction(0)
    return np.array([float(v) for v in lg]), np.array([float(v) for v in t]), np.array([v[1] for v in lo], bool)

def ci_guard_exact(Rs, Ws, off, n_min=N_MIN_OTHER, z=Z_GUARD):
    """Exact e5 v2 guard per context: cnt >= n_min, s0 > 0, Q > 0, N > z sqrt(m var) (z None: no CI test) (H7.9)."""
    return ews_coefficients_exact(Rs, Ws, off, n_min, z, None, FILL, None, None)[2]
