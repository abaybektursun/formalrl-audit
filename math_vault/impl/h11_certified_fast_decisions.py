"""Certified fast exact decisions, low-precision advantage pipeline (H11; scratch/coord-3/wave5/h11/PART_H11.md); imports
impl/h7 read-only.  (1) ews_coefficients_fast = h7.ews_coefficients_exact with IDENTICAL decisions (Thm H11.2) at binary64
cost: ball arithmetic + grid certificates, exact rationals only for ambiguous contexts; ews_baseline_fast = exact=True bit
for bit in e7/f7/b32 (H11.3).  (2) ShiftPrior: tau-free per-context shift table (H11.4).  (3) sr7 / advantages(rng=):
exactly unbiased stochastic-rounded (1,8,7) store of the exact y = R - c - b_x (H11.5); decisions only on the RN A."""
from __future__ import annotations
import os, sys  # noqa: E401
from contextlib import suppress
from fractions import Fraction
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import h7_shift_equivariant_lowprec as h7  # noqa: E402
from h7_shift_equivariant_lowprec import (C_NEAR, FILL, N_MIN_OTHER, R_OUT, SPLIT, Z_GUARD, _ints, _lam_exact,  # noqa
                                          csr, loo_mean, peer_minmax, rn7, two_sum)

U, RUP = 2.0 ** -53, 1.0 + 2.0 ** -46                      # unit roundoff; radius round-up (absorbs RN in radii)
STATS = {"fast": 0, "fallback_ctx": 0, "full_exact": 0}     # counters for tests / monitoring (not thread-safe)
def _g(n): return n * U / (1 - n * U) * RUP                 # gamma_n, rounded up
def _mul(a, b):                                             # balls (mid, rad): exact x y in [m - r, m + r]
    return (m := a[0] * b[0]), (np.abs(a[0]) * (np.abs(b[0]) * U + b[1]) + a[1] * (np.abs(b[0]) + b[1])) * RUP
def _add(a, b, s=1.0): return (m := a[0] + s * b[0]), (a[1] + b[1] + U * np.abs(m)) * RUP
def _lohi(a): return a[0] - a[1] - (w := (np.abs(a[0]) + a[1]) * (4 * U)), a[0] + a[1] + w    # rigorous endpoints
def _div(nl, nu, dl, du):                                   # n / d for n in [nl, nu], d in [dl, du] > 0 (monotone)
    return (lo := np.minimum(nl / du, nl / dl)) - 4 * U * np.abs(lo), (hi := np.maximum(nu / dl, nu / du)) + 4 * U * np.abs(hi)
def _excl(X):                                               # exclusive prefix + suffix sums along axis 1 (e5 order)
    (out := np.zeros_like(X))[:, 1:] = np.cumsum(X[:, :-1], 1); out[:, :-1] += np.cumsum(X[:, :0:-1], 1)[:, ::-1]; return out
def _grid(x):                                               # least g with x * 2^g integral for all (finite) x
    m, e = np.frexp(np.asarray(x, np.float64)[np.asarray(x) != 0]); M = (np.abs(m) * 2.0 ** 53).astype(np.int64)
    return int((53 - e - np.frexp((M & -M).astype(np.float64))[1] + 1).max(initial=-1074))
def _segsum(M, off, G):                                     # per-context sums along axis 1 (any order is covered)
    return (M.reshape(-1, G) @ np.ones(G)).reshape(len(M), -1) if G else np.add.reduceat(M, off[:-1], axis=1)
def _peers(R, off, G):                                      # e5 peer_minmax (exclusive min / max); reshape if uniform G
    if not G: return peer_minmax(R, off)  # noqa: E701
    P = np.pad(R.reshape(-1, G), ((0, 0), (1, 1)))
    def ex(f, s):
        P[:, [0, -1]] = s; return f(f.accumulate(P, 1)[:, :-2], f.accumulate(P[:, ::-1], 1)[:, ::-1][:, 2:]).ravel()
    return ex(np.minimum, np.inf), ex(np.maximum, -np.inf)
def _fast(R, W, off, n_min, z, r_out, split, c_near):    # -> lam, lam_lo, lam_hi, t, t_lo, t_hi, guard, flag, st, mixed
    n = np.diff(off); B, N = len(n), len(R); two, Gm = n >= 2, int(n.max()); G = Gm if n.min() == Gm else 0
    grp = np.repeat(np.arange(B), n); k = np.maximum(n - 1, 1).astype(np.float64); kg = k[grp]
    gT, Wm, rho, Wx = _g(Gm + B + 8), (W if two.all() else W * two[grp]), float(np.abs(R).max()), float(W.max())
    eta, sides, inf = 3 * _g(Gm + 2) * rho, ((1, 2) if split is not None else ()), 1 + 2 * _g(Gm + B + 8)
    pmin, pmax = _peers(R, off, G) if split is not None or c_near is not None else (np.full(N, np.inf), -np.full(N, np.inf))
    eq, mixed = pmin == pmax, pmin != pmax                  # (peers unused by v2 / v1: skip the min / max pass)
    st = (eq * (1 + (pmin > split))).astype(np.int64) if split is not None else np.zeros(N, np.int64)
    L = _segsum(R[None], off, G)[0][grp] - R                # (G-1) LOO; equal peers: LOO = pmin EXACTLY (eta = 0)
    l = L / kg; np.copyto(l, pmin, where=eq)
    M = np.empty((14 + 8 * len(sides), N)); M[0] = Wm; ne = Wm * ~eq                                 # Lemma H11.1
    np.multiply(Wm, R, out=M[1]); np.multiply(Wm, l, out=M[2]); np.multiply(M[2], l, out=M[3])
    np.multiply(Wm, R - l, out=M[4]); np.multiply(M[4], l, out=M[5])
    np.abs(M[[1, 2, 4, 5]], out=M[6:10]); M[10] = ne; np.multiply(ne, np.abs(l), out=M[11])
    np.multiply(M[8], ~eq, out=M[12]); M[13] = Wm > 0
    for i, s in enumerate(sides):
        np.multiply(M[[0, 2, 3, 4, 5, 7, 8, 9]], st == s, out=M[14 + 8 * i:22 + 8 * i])
    C = _segsum(M, off, G); gu = gT + np.array([0.0, U, U, 2.01 * U, 2.01 * U, 3.1 * U])
    Er = [gu[0] * C[0], gu[1] * C[6], gu[2] * C[7] + eta * C[10], gu[3] * C[3] + 2 * eta * (C[11] + eta * C[10]),
          gu[4] * C[8] + eta * C[10], gu[5] * C[9] + eta * (1.01 * C[12] + C[11] + eta * C[10])]
    def sq(al, be):                                         # per-context al^2, al be, be^2 balls -> mids, errors
        S3 = [_mul(al, al), _mul(al, be), _mul(be, be)]; return [v[0] for v in S3], [v[1] + gT * np.abs(v[0]) for v in S3]
    m3, e3 = sq((C[4], Er[4] * inf), (C[5], Er[5] * inf))
    Xv, Xe = [C[0], C[2], C[3], C[4], C[5], *m3, C[1], two, n * two], [Er[0], Er[2], Er[3], Er[4], Er[5], *e3, Er[1]]
    for i in range(len(sides)):                             # stratum rows: masked [s0, s2, s3, al, be] (eta = 0)
        es = [gu[0] * (c := C[14 + 8 * i:22 + 8 * i])[0], gu[2] * c[5], gu[3] * c[2], gu[4] * c[6], gu[5] * c[7]]
        m3, e3 = sq((c[3], es[3] * inf), (c[4], es[4] * inf)); Xv += [*c[:5], *m3]; Xe += [*es, *e3]
    E = _excl(np.array(Xv + Xe, np.float64)); Rr = E[len(Xv):] * inf                # exclusive values and radii
    S_ = 1 + len(sides); cnt, ng, m = E[9], E[10], np.maximum(E[9], 2)
    V, Rv = E[np.r_[0:8, 11:11 + 8 * len(sides)]].reshape(S_, 8, -1), Rr[np.r_[0:8, 9:9 + 8 * len(sides)]].reshape(S_, 8, -1)
    s0g, s1g = (E[0], Rr[0]), (E[8], Rr[8]); s1sq, s1s0, s0sq = _mul(s1g, s1g), _mul(s1g, s0g), _mul(s0g, s0g)
    act, zf = (cnt >= n_min) & (s0g[0] > 0), z is not None and np.isfinite(z)   # sums of W >= 0: exact zero test
    Zl, Zh = (z * z * (1 - 4 * U), z * z * (1 + 4 * U)) if zf else (0.0, 0.0)
    def dec(s0, s2, s3, al, be, al2, ab, be2, okc):         # -> guard T/F, lam > 0 T/F, lam_lo, lam_hi, lam
        Nh = _add(_mul(s1g, al), _mul(s0g, be), -1)                                             # N s0
        Qh = _add(_add(_mul(s1sq, s0), _mul(_mul(s1s0, s2), (2.0, 0.0)), -1), _mul(s0sq, s3))   # Q s0^2
        Vh = _add(_mul(_add(_add(_mul(s1sq, al2), _mul(_mul(s1s0, ab), (2.0, 0.0)), -1), _mul(s0sq, be2)), (m, 0.0)),
                  _mul(Nh, Nh), -1)                                                              # m (m-1) var s0^2
        (Nl, Nu), (Ql, Qu), (Vl, Vu) = _lohi(Nh), _lohi(Qh), _lohi(Vh)
        qT, qF = Qh[0] > Qh[1], Qh[0] <= -Qh[1]
        cT = (cnt >= 2) & (Nl > 0) & ((m - 1) * Nl * Nl * (1 - 4 * U) > Zh * np.maximum(Vu, 0) * (1 + 4 * U)) & zf | (z is None)
        cF = ((cnt < 2) | (Nu <= 0) | ((m - 1) * np.maximum(Nl * Nl, Nu * Nu) * (1 + 4 * U) <= Zl * np.maximum(Vl, 0)
                                       * (1 - 4 * U))) & (z is not None) | (z is not None and not zf)
        lo, hi = _div(*_lohi(Pb := _mul(Nh, s0g)), np.where(qT, Ql, 1.0), np.where(qT, Qu, 1.0))
        lo, hi, mid = np.clip(lo, 0, 1), np.clip(hi, 0, 1), np.clip(Pb[0] / np.where(qT, Qh[0], 1.0), 0, 1)
        gT_, gF_ = okc & qT & cT, ~okc | qF | cF
        return gT_, gF_, gT_ & (Nl > 0) & (lo > 0), gF_ | (Nu <= 0), lo, hi, mid
    Gt, Gf, TT, FF, LO, HI, MID = dec(*((V[:, j], Rv[:, j]) for j in range(8)), np.array([act] + [cnt >= n_min] * len(sides)))
    Gt, Gf = Gt[0], Gf[0]; TT[0] &= two; FF[0] |= ~two      # side 0 = main rule, 1, 2 = v2.1 strata (lam_ext)
    (s1l, s1u), (s0l, s0u) = _lohi(s1g), _lohi(s0g); ok0 = act & (s0l > 0)
    tl, tu = _div(s1l, s1u, np.where(ok0, s0l, 1.0), np.where(ok0, s0u, 1.0))
    t, tl, tu = (np.where(act, v, 0.0) for v in (s1g[0] / np.where(act, s0g[0], 1.0), tl, tu))
    flag, j = (act & ~ok0) | (~Gt & ~Gf), st * B + grp
    pT, pF = TT[0][grp] & TT.ravel()[j], FF[0][grp] | FF.ravel()[j]     # lam_g > 0 certainly true / false
    gR, gW = _grid(R), _grid(W)
    if r_out is not None:                                   # outlier <=> A_q = ng SW_q - r_out (G-1) s0 > ng W_g
        A = _add(_mul((ng, 0.0), (C[0], Er[0] * inf)), _mul((float(r_out), 0.0), _mul((k, 0.0), s0g)), -1)
        cert = (ng.max() * Gm * Wx + abs(r_out) * Gm * s0g[0].max() * inf) * 2.0 ** (gW + _grid([r_out])) < 2.0 ** 52
        (Al, Au), e, P = (A[0], A[0]) if cert else _lohi(A), 0.0 if cert else 4 * U, ng[grp] * W   # cert: all exact
        pT, pF = pT & (Au[grp] <= P * (1 - e)), pF | (Al[grp] > P * (1 + e))
    if c_near is not None:                                  # v2.2 (mixed peers, lam may be > 0)
        idx = np.flatnonzero(mixed & two[grp] & ~pF); q, Lb, Ws = grp[idx], (L[idx], _g(Gm + 1) * (Gm + 1) * rho), W[idx]
        kq, s0x, p1 = (k[q], 0.0), (s0g[0][q], s0g[1][q]), Ws * R[idx]
        Td = _add(_mul(kq, (s1g[0][q], s1g[1][q])), _mul(s0x, Lb), -1)                     # k s0 (t - l)
        sw = _add((C[0][q], Er[0][q] * inf), (Ws, 0.0), -1)                               # peers' W sum
        Te = _add(_mul(kq, _add((C[1][q], Er[1][q] * inf), (p1, U * np.abs(p1)), -1)), _mul(sw, Lb), -1)  # k sw (ew - l)
        rd = 0.0 if 2 * Gm * s0g[0].max() * inf * rho * 2.0 ** (gW + gR) < 2.0 ** 52 else Td[1]   # grid certificates
        nq = (np.maximum.reduceat(W, off[:-1]) != np.minimum.reduceat(W, off[:-1]))[q]   # all W of q equal: ew = l EXACTLY
        re = (0.0 if 2 * Gm * Gm * Wx * rho * 2.0 ** (gW + gR) < 2.0 ** 52 else Te[1]) * nq; Te = (Te[0] * nq, re)
        spos = (C[13][q] - (Ws > 0)) > 0                    # some peer has W > 0 (else ew = l)
        t1T = spos & (((Td[0] > rd) & (Te[0] > re)) | ((Td[0] < -rd) & (Te[0] < -re)))
        t1F = ~spos | ((Td[0] == 0) & (rd == 0)) | ((Te[0] == 0) & (re == 0))           # an exact zero factor
        t1F |= ((Td[0] >= rd) & (Te[0] <= -re)) | ((Td[0] <= -rd) & (Te[0] >= re))
        a_, b_ = (np.maximum(v, 0) for v in _lohi(_mul(Lb, _add(kq, Lb, -1))))           # max(L (k - L), 0)
        Y = _mul(_mul((c_near * c_near, 2 * U * c_near * c_near), _mul(s0x, s0x)), ((a_ + b_) / 2, ((b_ - a_) / 2 + 2 * U * b_) * RUP))
        df = _add(Y, _mul(_mul(Td, Td), kq), -1)             # c^2 s0^2 L (k - L) - k (k s0 (t - l))^2
        pT[idx] &= t1T | (df[0] >= df[1]) | ((Td[0] == 0) & (rd == 0)); pF[idx] |= t1F & (df[0] < -df[1])
    flag[np.unique(grp[~pT & ~pF])] = True
    llo, lhi, lmid = (np.minimum(X_[0][grp], X_.ravel()[j]) * ~pF for X_ in (LO, HI, MID))
    return lmid, llo, lhi, t, tl, tu, Gt, flag, st, mixed
def _exact_ctx(R, W, off, qs, st, mixed, n_min, z, r_out, split, c_near):    # h7 exact rule on contexts qs only
    n = np.diff(off); grp = np.repeat(np.arange(len(n)), n); two = n >= 2; k = np.maximum(n - 1, 1)
    (r, ER), (w, EW) = _ints(R), _ints(W)
    S, Sw, Swr = (np.add.reduceat(v, off[:-1]) for v in (r, w, w * r))
    L = S[grp] - r; e = k[grp] * r - L; F1, F2 = EW + ER, EW + 2 * ER
    def dens(q): return (1 << EW, 1 << F1, q << F1, q * q << F2, q << F1, q * q << F2, q ** 2 << 2 * F1,
                         q ** 3 << F1 + F2, q ** 4 << 2 * F2)
    def rows(keep):                                          # exclusive rows [cnt, s0, ..., be2, ng] of h7 _rows
        wq = np.where(keep & two[grp], w, 0)
        nm = [np.add.reduceat(v, off[:-1]) for v in (wq, wq * r, wq * L, wq * L * L, wq * e, wq * e * L)]
        nm += [nm[4] * nm[4], nm[4] * nm[5], nm[5] * nm[5]]
        tot = [Fraction(0)] * 9
        for kv in np.unique(k[two]):
            tot = [T + Fraction(int(v[two & (k == kv)].sum()), d) for T, v, d in zip(tot, nm, dens(int(kv)))]
        c0, g0 = int(two.sum()), int((n * two).sum())
        return lambda q: [c0 - int(two[q]), *(T - Fraction(int(v[q]), d) for T, v, d in zip(tot, nm, dens(int(k[q])))),
                          g0 - int(two[q] * n[q])]
    Er, Xs = rows(np.ones(len(r), bool)), {s: rows(st == s) for s in ((1, 2) if split is not None else ())}
    S0, NG, out = int(Sw[two].sum()), int((n * two).sum()), {}
    rn, rd = Fraction(r_out).as_integer_ratio() if r_out is not None else (0, 1)
    for q in qs:
        E = Er(q); act = E[0] >= n_min and E[1] > 0; t = E[2] / E[1] if act else Fraction(0)
        lam, ok = _lam_exact(t, E[0], E[1], *E[3:10], act, z)
        ext = {s: _lam_exact(t, E[0], X(q)[1], *X(q)[3:10], E[0] >= n_min, z)[0] for s, X in Xs.items()}
        out[q] = (float(t), ok, lg := [])
        for g in range(off[q], off[q + 1]):
            v = lam if n[q] >= 2 else Fraction(0)
            if r_out is not None and n[q] >= 2 and (NG - int(n[q])) * rd * (Sw[q] - w[g]) > rn * int(n[q] - 1) * (S0 - Sw[q]):
                v = Fraction(0)                              # outlier fallback (h7 outlier_exact)
            v = min(v, ext[st[g]]) if split is not None and st[g] else v
            if c_near is not None and v > 0 and mixed[g]:
                kk, sw, ll = int(n[q] - 1), Sw[q] - w[g], Fraction(S[q] - r[g], int(n[q] - 1) << ER)
                d, ew = t - ll, (Fraction(Swr[q] - w[g] * r[g], sw << ER) if sw > 0 else ll)
                if not (d * (ew - ll) > 0 or d * d * kk <= Fraction(c_near) ** 2 * max(ll * (1 - ll), 0)):
                    v = Fraction(0)
            lg.append(float(v))
    return out
def ews_coefficients_fast(R, W, off, n_min=N_MIN_OTHER, z=Z_GUARD, r_out=R_OUT, fill=FILL, split=SPLIT,
                          c_near=C_NEAR, force=(), bounds=False):
    """Drop-in for h7.ews_coefficients_exact -> (lam (N,), t (B,), guard (B,)), identical decisions (Thm H11.2);
    bounds: also (lam_lo, lam_hi, t_lo, t_hi) enclosing float(exact) (= them on redone contexts).  force: redo exactly."""
    off, R, res = np.asarray(off, np.int64), np.asarray(R, np.float64), None
    W = np.ones(len(R)) if W is None else np.asarray(W, np.float64)
    if len(R) and len(off) > 1 and np.isfinite(R).all() and np.isfinite(W).all() and W.min() >= 0:
        with np.errstate(under="raise", over="raise", invalid="raise", divide="raise"), suppress(FloatingPointError):
            res = list(_fast(R, W, off, n_min, z, r_out, split, c_near))   # under/overflow: standard model may fail
    if res is None:                                          # also W < 0 and non-finite inputs (h7 raises)
        STATS["full_exact"] += 1; lam, t, g = h7.ews_coefficients_exact(R, W, off, n_min, z, r_out, fill, split, c_near)
        return (lam, t, g, lam, lam, t, t) if bounds else (lam, t, g)
    (lam, llo, lhi, t, tl, tu, guard, flag, st, mixed), STATS["fast"] = res, STATS["fast"] + 1
    flag[list(force)] = True; STATS["fallback_ctx"] += len(qs := np.flatnonzero(flag))
    for q, (tq, ok, lg) in (_exact_ctx(R, W, off, qs, st, mixed, n_min, z, r_out, split, c_near).items() if len(qs) else ()):
        lam[(sl := slice(off[q], off[q + 1]))] = llo[sl] = lhi[sl] = lg; t[q] = tl[q] = tu[q] = tq; guard[q] = ok
    return (lam, t, guard, llo, lhi, tl, tu) if bounds else (lam, t, guard)
def ews_baseline_fast(x, W, off, c=0.0, fmt="b64", n_min=N_MIN_OTHER, fill=FILL, R=None, correct=True, bitwise=None, **rule):
    """h7.ews_baseline_shift(..., exact=True) at binary64 cost -> (b - c stored, lam, t - c); rule: z, r_out, split,
    c_near.  bitwise (default fmt != b64): contexts whose stored b is not certified = exact mode's are redone exactly."""
    store, off, cg = h7._store(fmt, correct), np.asarray(off, np.int64), h7._cvec(c)
    n = np.diff(off); grp = np.repeat(np.arange(len(n)), n); Rs = store(np.asarray(x, np.float64))
    loo = loo_mean(Rs, off, fill=store(fill - cg), fmt=fmt)
    if len(n) <= n_min: return loo, np.zeros(len(Rs)), np.zeros(len(n))  # noqa: E701
    a, kw = (np.asarray(x, np.float64) + cg if R is None else np.asarray(R, np.float64), W, off, n_min), dict(fill=fill, **rule)
    lam, t, _, lo, hi, tl, tu = ews_coefficients_fast(*a, bounds=True, **kw)
    cq = cg if np.ndim(cg) == 0 else cg[off[:-1]]
    def b_of(lg, tt): return loo + lg * ((tt - cq)[grp] - loo)                            # exact mode's formula
    if bitwise if bitwise is not None else fmt != "b64":   # b monotone in (lam, t): corners bound it (Thm H11.3)
        bl, bu = (store(np.where(lam > 0, f(b_of(lo, tt), b_of(hi, tt)), loo)) for f, tt in ((np.minimum, tl), (np.maximum, tu)))
        if not len(bad := np.unique(grp[bl != bu])):
            return bl, lam, t - cq
        lam, t = ews_coefficients_fast(*a, force=bad, **kw)[:2]
    return store(np.where(lam > 0, b_of(lam, t), loo)), lam, t - cq
class ShiftPrior:
    """tau-free per-context shift (H11.4): c_p = EMA(alpha) of prompt p's past pooled means, unseen prompts: global EMA of
    past batch means (c0 first).  lookup() BEFORE the batch is drawn, update() only AFTER its advantages are computed."""
    def __init__(self, alpha=0.5, c0=0.0): self.alpha, self.glob, self.tab, self.nb = float(alpha), float(c0), {}, 0  # noqa
    def lookup(self, pid):                                  # per-sample c, a snapshot (later updates do not touch it)
        u, inv = np.unique(np.asarray(pid), return_inverse=True)
        return np.array([self.tab.get(p, self.glob) for p in u.tolist()], np.float64)[inv]
    def update(self, pid, R):
        (u, inv), a = np.unique(np.asarray(pid), return_inverse=True), self.alpha
        for p, v in zip(u.tolist(), (np.bincount(inv, R) / np.bincount(inv)).tolist()):
            self.tab[p] = (1 - a) * self.tab[p] + a * v if p in self.tab else v
        self.glob, self.nb = (1 - a) * self.glob + a * float(np.mean(R)) if self.nb else float(np.mean(R)), self.nb + 1
def _bern(p, rng):                                          # exact Bernoulli(p), p a dyadic Fraction in [0, 1]
    D = p.denominator.bit_length() - 1; nb = (D + 7) // 8
    return (int.from_bytes(rng.bytes(nb), "little") >> (8 * nb - D) if D else 0) < p.numerator
def sr7_split(y, ylo=0.0):
    """SR thresholds of the real y + ylo (y = fl(y + ylo)) -> (lo, hi, F, ph, slow): up iff k < F or (k == F and
    Bern(ph)) for k uniform in [0, 2^53), so P(up) = (y + ylo - lo) / (hi - lo) EXACTLY (lo, hi: |.| F7 bracket)."""
    y = np.asarray(y, np.float64); H, Lh = np.abs(y), np.broadcast_to(np.asarray(ylo, np.float64), y.shape) * np.sign(y)
    tf = (t := rn7(H)).astype(np.float64)
    b = t.view(np.uint32) - (((tf > H) | ((tf == H) & (Lh < 0))) * 0x10000).astype(np.uint32)
    lo, hi = b.view(np.float32).astype(np.float64), (b + np.uint32(0x10000)).view(np.float32).astype(np.float64)
    with np.errstate(invalid="ignore", over="ignore"):
        F1, ph = (H - lo) / (hi - lo) * 2.0 ** 53, Lh / (hi - lo) * 2.0 ** 53
    slow = np.isfinite(y) & (((H > 0) & (H < 2.0 ** -134)) | (H >= 2.0 ** 60))    # F1 not integral / ph inexact
    return lo, hi, F1 + np.floor(ph), ph - np.floor(ph), slow
def sr7(y, rng, ylo=0.0, yex=None):
    """Exactly unbiased stochastic rounding of the real y + ylo to (1,8,7) (|.| <= max F7; float32 out; NaN / inf pass;
    beyond max F7 it saturates).  yex: {i: Fraction} exact values overriding y + ylo (slow path)."""
    y = np.asarray(y, np.float64); lo, hi, F, ph, slow = sr7_split(y, ylo); sg = np.sign(y)
    up = (k := rng.integers(0, 2 ** 53, size=y.shape, dtype=np.int64)) < F
    yl = np.broadcast_to(np.asarray(ylo, np.float64), y.shape)
    for i in np.flatnonzero((k == F) & ~slow):              # probability 2^-53 per entry
        up.flat[i] = _bern(Fraction(float(ph.flat[i])), rng)
    for i, v in ({i: Fraction(float(y.flat[i])) + Fraction(float(yl.flat[i])) for i in np.flatnonzero(slow)}
                 | dict(yex or {})).items():                # exact rational SR (tiny, huge, non-double-double y)
        a, b = (float(w) for w in sr7_split(float(v), float(v - Fraction(float(v))))[:2])
        fr = (abs(v) - Fraction(a)) / Fraction(b - a) if np.isfinite(b) else Fraction(0)
        lo.flat[i], hi.flat[i], sg.flat[i], up.flat[i] = a, b, (v > 0) - (v < 0), _bern(fr, rng)
    return (np.where(up, hi, lo) * sg).astype(np.float32)
def advantages(R, gid, c=0.0, W=None, fmt="e7", stein=True, mode="fast", rng=None, **kw):
    """h7.shift_advantages (beta_rel = 0) with EWS mode "fast" (certified, = exact) | "exact" | "b64" -> (A, A_sr | None,
    b_x) in input order; the baseline is c + b_x (b_x stored).  A: deterministic RN store (H7): EVERY decision (clip,
    gate, stats) uses A.  A_sr (rng given, fmt e7 / f7): SR store of the exact y = R - c - b_x, E[A_sr | data] = y."""
    (o, off, inv), R = csr(gid), np.asarray(R, np.float64); R, cg = R[o], h7._cvec(c, o)
    if np.ndim(cg) and np.any(cg != np.repeat(cg[off[:-1]], np.diff(off))):
        raise ValueError("c must be constant within each context")
    Wo, nm = None if W is None else np.asarray(W, np.float64)[o], N_MIN_OTHER if stein else 10 ** 18
    f = ews_baseline_fast if mode == "fast" else lambda *a, **k: h7.ews_baseline_shift(*a, exact=mode == "exact", **k)
    b = f(x := R - cg, Wo, off, cg, fmt, n_min=nm, R=R, **kw)[0]
    A = h7._st(h7._st(h7._store(fmt)(x), fmt) - h7._st(b, fmt), fmt)
    if rng is not None and fmt not in ("e7", "f7"): raise ValueError("the SR store targets (1,8,7): e7 or f7")  # noqa
    return A[inv], None if rng is None else sr_store(R, cg, b, rng)[inv], b[inv]
def sr_store(R, c, b, rng):
    """Stochastic-rounded (1,8,7) store of the EXACT y = R - c - b (float32): E[out | R, c, b] = y (Thm H11.5)."""
    yh, yl, yex = residual(R, c, b); return sr7(yh, rng, yl, yex)
def residual(R, c, b):
    """y = R - c - b EXACTLY: y = yh + yl (TwoSum chain, yh = fl(y)), or yex[i] (Fraction) where 3 terms are needed."""
    (xh, xl), cb = two_sum(R, -c), np.broadcast_to(c, np.shape(R))
    (h1, l1) = two_sum(xh, -b); (l, l2) = two_sum(l1, xl); (yh, yl) = two_sum(h1, l)     # y = yh + yl + l2 exactly
    return yh, yl, {i: Fraction(R[i]) - Fraction(float(cb[i])) - Fraction(b[i]) for i in np.flatnonzero(l2 != 0)}
