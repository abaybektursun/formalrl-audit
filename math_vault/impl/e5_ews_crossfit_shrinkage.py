"""Cross-fitted energy-weighted shrinkage baseline (EWS v2.2) for group policy gradients  --  drop-in (E5; THM-E5 in
scratch/coord-3/wave3/e5/PART_E5.md, Thm E5.1 / E5.3 / E5.4 / E5.6, defaults §6, rounding Prop E5.9).  OPT-IN: the E9
toolkit default is constant LOO (stein=False), as impl/e1 crossfit_coeffs(rule="loo").

    b_{q,g} = LOO_g + lam_{q,g} (t_q - LOO_g),   A = R - b;   G_q = 1: b = fill (the constant-LOO value)

LOO_g = mean R of the OTHER members of g's context (impl/e1 inside-outside tree, tau_g-free).  (lam_q, t_q, wbar_q) come
from exclusive prefix + suffix scans (never total-minus-self) of 11 per-context statistics over the OTHER contexts only:
  t_q   = s1 / s0                             pooled energy-weighted reward mean of the other contexts
  N, Q  = t al - be,  t^2 s0 - 2 t s2 + s3    W-weighted LS fit of (R - LOO) on (t - LOO) over the other contexts
  lam_q = clip(N / Q, 0, 1)  iff  n >= N_MIN_OTHER, Q > 0 and N > Z_GUARD sqrt(n var)   (else 0 = constant LOO)
  v2 energy-outlier fallback: lam_{q,g} = 0 if wloo_g > R_OUT wbar_q, wloo_g = mean W of the OTHER samples of q
  (inside-outside), wbar_q = s0 / ng of the other contexts (v1 lost 1.26-1.45x LOO with 2 of 64-128 contexts at
  32-128x energy).
  v2.1 all-equal-peers gate (split=None: off): if the G_q - 1 OTHER rewards of q are all equal to v
  (prefix/suffix min == max, exact), s_g = 1 + [v > SPLIT] and lam_{q,g} = min(lam^{v2}_{q,g}, lam^ext_{q,s_g}), with
  lam^ext fitted by the same N/Q/CI formulas (global t_q, n) on the other contexts' samples of stratum s only (16 more
  additive scalars per context).  v2 lost up to 7.85x LOO on cx3's instance (near-solved contexts plus one
  always-failing context of typical energy; PART_E5 §5b).
  v2.2 peer-plausibility gate (default; c_near=None: off), samples with MIXED peers only: lam_{q,g} = 0 unless
  (t_q - LOO_g)(ew_g - LOO_g) > 0 or |t_q - LOO_g| <= C_NEAR sqrt(LOO_g (1 - LOO_g)/(G_q - 1)), ew_g = peers' W-weighted
  mean (inside-outside sums; LOO_g if the peers' W sum is 0).  v2.1 lost 1.5x LOO with a nearly-dead context among
  near-solved ones (cx3).  The rule stays OPT-IN; the training default is constant LOO.
lam_{q,g} reads only the other samples of q and the other contexts, also after rounding: exactly unbiased in every
format (Thm E5.1(b), E1 Cor 1.3).  Thm E5.4: for b = a + c LOO with (a, c) independent of q,
G TrCov = E[W (R - b)^2] - (1 - c^2/(G-1)) |mu|^2 exactly, W = |S|^2 = sum_t (1 - 2 pi_t(z_t) + |pi_t|^2)
(forward-computable, impl/e1 score_energy);
W = L is an allowed proxy (still exactly unbiased).  B < 32 can regress (1.11x at B = 16), hence N_MIN_OTHER = 31.

    b, lam, t = ews_baseline(R, W, off, fmt="b64")          # v2.2, CSR order; lam per SAMPLE, t per context
    b, lam, t = ews_baseline(R, W, off, c_near=None)        # v2.1;  split=None, c_near=None: v2
    b, lam, t = ews_baseline(R, W, off, n_min=N_MIN_OTHER_V1, r_out=None, split=None, c_near=None)   # v1
    A = ews_advantages(R, gid, W=None, fmt="b64")           # any order, ragged, G = 1 allowed; W = None -> 1
Single implementation of the E5 rule: impl/e1 `ews_baseline` / `ews_coeffs` delegate here.  z = None: no CI test.
Integer W (e.g. W = L): the outlier decision is exact in int64 (`outlier`).  No shift c: the coefficient path is
binary64 (fp3's binary32 cancellation, |dlam| = 0.99, is 3e-9 in binary64; FP_E5).

Formats (impl/e1): R, W stored in fmt (b64 | b32 | e7 = (1,8,7) storage + binary32 ops | f7); per-sample LOO in fmt; the
coefficient and outlier-decision path ALWAYS binary64 on the stored data (Prop E5.9; fp3: never store lam or 1 - lam in
(1,8,7), rn(0.99) = 0.988 is a 17 % lam error at lam = 0.01); b = LOO + lam (t - LOO) in binary64 from the stored LOO,
stored once; lam = 0 returns the impl/e1 constant-LOO baseline BIT FOR BIT.
Cost (PART_E5 §7, v2): B (25 G + 46) - 66 flops (LOO alone B (5 G - 6)); workspace 8 (24 B + N) bytes; wire 22 scalars
per shard per scan pair, independent of N.  v2.1 adds O(N) compares and masked sums and 16 scalars per context.
"""
from __future__ import annotations

import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from e1_unbiased_baselines_shrinkage_tilt import fmt_ops, loo_mean, loo_sum  # noqa: E402

N_MIN_OTHER = 31          # v2: active only with >= 31 other contexts with G_q >= 2 (B >= 32); else LOO, bit for bit
N_MIN_OTHER_V1 = 63       # v1 guard (B >= 64)
LAM_CLIP = (0.0, 1.0)
Z_GUARD = 1.645           # one-sided 95% CI on sum_{q' != q} X_q' (X = t al - be) must exclude 0, else lam = 0
R_OUT = 4.0               # v2 energy-outlier ratio; r_out = None gives v1
SPLIT = 0.5               # v2.1 peer-gate split (fixed, data-independent); split = None turns the gate off
C_NEAR = 2.0              # v2.2 plausibility band in binomial standard errors; c_near = None gives v2.1
FILL = 0.0                # baseline where no other member exists (any tau_g-free constant is unbiased)


def csr(gid):
    """Stable sort by context: x[o] is CSR with offsets off; y[inv] restores the input order.  Empty gid: off = [0]."""
    gid = np.asarray(gid)
    o = np.argsort(gid, kind="stable")
    inv = np.empty_like(o)
    inv[o] = np.arange(len(o))
    if len(o) == 0:                                          # cx3: np.r_[True, <empty>, True] would give off = [0, 1]
        return o, np.zeros(1, np.int64), inv
    return o, np.flatnonzero(np.r_[True, gid[o][1:] != gid[o][:-1], True]), inv


def context_stats(R, W, loo, off):
    """(B, 11) per-context statistics [cnt, s0, s1, s2, s3, al, be, al^2, al be, be^2, ng] in binary64; d = W (R - LOO)
    formed directly; contexts with G_q = 1 contribute zeros (they never enter the sums)."""
    n = np.diff(off)
    grp = np.repeat(np.arange(len(n)), n)
    W = np.asarray(W, np.float64) * (n[grp] >= 2)
    d = W * (R - loo)
    st = [np.bincount(grp, x, len(n)) for x in (W, W * R, W * loo, W * loo * loo, d, d * loo)]
    two = (n >= 2).astype(np.float64)
    return np.stack([two] + st + [st[4] ** 2, st[4] * st[5], st[5] ** 2, n * two], 1)


def exclusive_sums(S):
    """E_q = pre_{<q} + suf_{>q} along axis 0: never reads row q (bitwise a function of the other rows)."""
    z = np.zeros((1,) + S.shape[1:])
    pre = np.concatenate([z, np.cumsum(S, 0)[:-1]])
    suf = np.concatenate([np.cumsum(S[::-1], 0)[::-1][1:], z])
    return pre + suf


def _lam(t, cnt, s0, s2, s3, al, be, al2, ab, be2, ok, z):
    """clip(N / Q, 0, 1) where ok, Q > 0 and the one-sided CI test passes (z None: no test, else needs cnt >= 2)."""
    N, Q, m = t * al - be, t * t * s0 - 2 * t * s2 + s3, np.maximum(cnt, 2.0)
    var = np.maximum(t * t * al2 - 2 * t * ab + be2 - N * N / m, 0.0) / (m - 1)
    with np.errstate(invalid="ignore"):                          # z = inf with var = 0: nan -> test fails
        ok = ok & (Q > 0) & (True if z is None else (cnt >= 2) & (N > z * np.sqrt(m * var)))
    return np.where(ok, np.clip(N / np.where(Q > 0, Q, 1.0), *LAM_CLIP), 0.0)


def ews_coefficients(E, n_min=N_MIN_OTHER, z=Z_GUARD):
    """(lam, t, active, wbar) per context from its exclusive sums E (B, 11); binary64 (PART_E5 §1 step 4)."""
    cnt, s0, s1, s2, s3, al, be, al2, ab, be2, ng = np.asarray(E, np.float64).T
    active = (cnt >= n_min) & (s0 > 0)
    t = np.where(active, s1 / np.where(s0 > 0, s0, 1.0), 0.0)
    lam = _lam(t, cnt, s0, s2, s3, al, be, al2, ab, be2, active, z)
    return lam, t, active, np.where(ng > 0, s0 / np.where(ng > 0, ng, 1.0), 0.0)


def peer_minmax(R, off):
    """(pmin, pmax) per sample over the OTHER rewards of its context (exclusive prefix/suffix min and max, never reads
    sample g); G_q = 1: (inf, -inf).  Shared by the v2.1 strata and any later mixed-peer gate (pmin != pmax)."""
    off = np.asarray(off, np.int64)
    n = np.diff(off)
    grp = np.repeat(np.arange(len(n)), n)
    col = np.arange(off[-1]) - off[:-1][grp] + 1                 # column of each sample; columns 0, P+1 are sentinels
    lo = np.full((len(n), max(int(n.max(initial=0)), 1) + 2), np.inf)
    hi = -lo
    lo[grp, col], hi[grp, col] = R, R

    def excl(f, X):                                               # f over the samples strictly left / right of g
        return f(f.accumulate(X, 1)[grp, col - 1], f.accumulate(X[:, ::-1], 1)[:, ::-1][grp, col + 1])
    return excl(np.minimum, lo), excl(np.maximum, hi)


def peer_strata(R, off, split=SPLIT):
    """v2.1 stratum per sample: 0 if the OTHER rewards of q differ (or G_q = 1), else 1 + [common value > split];
    pmin == pmax is an exact floating-point test."""
    pmin, pmax = peer_minmax(R, off)
    return np.where(pmin == pmax, np.where(pmin > split, 2, 1), 0)


def peer_stats(R, W, loo, off, strat):
    """(B, 16) per-context sums [s0, s2, s3, al, be, al^2, al be, be^2] over the samples of stratum 1, then 2
    (d = W (R - LOO), no shift); contexts with G_q = 1 contribute zeros."""
    n = np.diff(off)
    grp = np.repeat(np.arange(len(n)), n)
    W = np.asarray(W, np.float64) * (n[grp] >= 2)
    d, cols = W * (R - loo), []
    for side in (1, 2):
        m = strat == side
        st = [np.bincount(grp, x * m, len(n)) for x in (W, W * loo, W * loo * loo, d, d * loo)]
        cols += st + [st[3] ** 2, st[3] * st[4], st[4] ** 2]
    return np.stack(cols, 1)


def ews_baseline(R, W, off, fmt="b64", n_min=N_MIN_OTHER, z=Z_GUARD, r_out=R_OUT, fill=FILL, split=SPLIT,
                 c_near=C_NEAR):
    """EWS v2.2 baseline in CSR order -> (b (N,), lam per sample (N,), t (B,)).  c_near = None: v2.1; also split =
    None: v2; also r_out = None, n_min = N_MIN_OTHER_V1: v1.  lam = 0 everywhere -> b is impl/e1 loo_mean, bitwise."""
    store, _ = fmt_ops(fmt)
    off = np.asarray(off, np.int64)
    n = np.diff(off)
    grp = np.repeat(np.arange(len(n)), n)
    Rs = store(np.asarray(R, np.float64))
    loo = loo_mean(Rs, off, fill=fill, fmt=fmt)
    if len(n) <= n_min:                                      # guard: not enough other contexts -> constant LOO
        return loo, np.zeros(len(Rs)), np.zeros(len(n))
    Ws = store(np.ones_like(Rs) if W is None else np.asarray(W, np.float64))
    loo64 = loo_mean(Rs, off, fill=fill)                     # binary64 coefficient path on the stored data
    E = exclusive_sums(context_stats(Rs, Ws, loo64, off))
    lam, t, active, wbar = ews_coefficients(E, n_min, z)
    lg, tg = lam[grp] * (n[grp] >= 2), t[grp]
    if r_out is not None:                                    # per-sample energy-outlier fallback (v2)
        lg = np.where(outlier(Ws, off, E, r_out, fill), 0.0, lg)
    pmin, pmax = peer_minmax(Rs, off)
    if split is not None:                                    # v2.1 all-equal-peers gate, strata 1 and 2
        st = np.where(pmin == pmax, np.where(pmin > split, 2, 1), 0)
        X = exclusive_sums(peer_stats(Rs, Ws, loo64, off, st))
        for side in (1, 2):
            ext = _lam(t, E[:, 0], *X[:, 8 * side - 8:8 * side].T, E[:, 0] >= n_min, z)
            lg = np.where(st == side, np.minimum(lg, ext[grp]), lg)
    if c_near is not None:                                   # v2.2 plausibility gate on mixed peers (G = 1: lam = 0)
        sw, swr = loo_sum(Ws, off), loo_sum(Ws * Rs, off)
        ew = np.where(sw > 0, swr / np.where(sw > 0, sw, 1.0), loo64)
        se = np.sqrt(np.maximum(loo64 * (1 - loo64), 0.0) / np.maximum(n[grp] - 1, 1))
        dlt = tg - loo64
        lg = np.where((pmin != pmax) & ~((dlt * (ew - loo64) > 0) | (np.abs(dlt) <= c_near * se)), 0.0, lg)
    b = np.where(lg > 0, loo + lg * (tg - loo), loo)
    return store(b), lg, t


def outlier(Ws, off, E, r_out=R_OUT, fill=FILL):
    """v2 fallback test per sample: mean W of the OTHER samples of q > r_out * s0 / ng of the other contexts (E = the
    exclusive sums).  Integer W and r_out (e.g. W = L): decided EXACTLY in int64 as ng * sum_{h!=g} W_h > r_out
    (G_q - 1) s0 (FP_E5 Prop 3.6: order- and platform-independent, ties keep lam; W <= 2^15, G <= 2^10, N <= 2^24
    keep both sides < 2^52).  Real W: binary64 inside-outside LOO of W (flip band ~1e-13 relative).  Never reads g."""
    n = np.diff(off)
    grp = np.repeat(np.arange(len(n)), n)
    ng, s0 = E[:, 10][grp], E[:, 1][grp]
    if (float(r_out).is_integer() and 0 <= r_out <= 2 ** 10 and np.all(Ws == np.round(Ws)) and Ws.min(initial=0) >= 0
            and Ws.max(initial=0) <= 2 ** 15 and n.max(initial=0) <= 2 ** 10 and len(Ws) <= 2 ** 24):
        Wi = Ws.astype(np.int64)
        others = np.bincount(grp, Wi, len(n)).astype(np.int64)[grp] - Wi              # exact integer LOO sum
        return ng.astype(np.int64) * others > int(r_out) * (n[grp] - 1) * s0.astype(np.int64)
    return loo_mean(Ws, off, fill=fill) > r_out * np.where(ng > 0, s0 / np.where(ng > 0, ng, 1.0), 0.0)


def ews_advantages(R, gid, W=None, fmt="b64", n_min=N_MIN_OTHER, z=Z_GUARD, r_out=R_OUT, fill=FILL, split=SPLIT,
                   c_near=C_NEAR):
    """A = R - b in input order (any gid order; ragged; G = 1 allowed).  One rounding of R - b in fmt."""
    store, _ = fmt_ops(fmt)
    o, off, inv = csr(gid)
    R = np.asarray(R, np.float64)[o]
    W = None if W is None else np.asarray(W, np.float64)[o]
    b = ews_baseline(R, W, off, fmt, n_min, z, r_out, fill, split, c_near)[0]
    return store(store(R) - b)[inv]


def ews_flops(N, G, v2=True):
    """PART_E5 §7 operation counts (instrumented reference): (LOO path, EWS path) flops and workspace bytes (binary64).
    v1: B (20 G + 47) - 60 flops, 8 * 22 * B bytes; v2 adds B (5 G - 1) - 6 flops and 8 (2 B + N) bytes."""
    B = N // G
    if not v2:
        return B * (5 * G - 6), B * (20 * G + 47) - 60, 8 * 22 * B
    return B * (5 * G - 6), B * (25 * G + 46) - 66, 8 * (24 * B + N)
