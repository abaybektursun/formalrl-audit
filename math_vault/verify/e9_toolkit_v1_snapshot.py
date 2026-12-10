# Frozen v1 of impl/e9_estimator_toolkit.py, kept ONLY as a byte-identity oracle for verify/test_thm_e9_estimator_toolkit.py.
"""Drop-in GRPO-family advantage toolkit (E9): energy-weighted Stein LOO baseline (E5), prefix-tree LOO-sibling TD and
clipped entropy shaping (THM-E2), stale replay into all-zero groups + covariance gate (E3), solve-rate-adaptive
length price (THM-E1 Thm 4 / E9 Thm LP).  Loss, A held fixed:  -(1/B) sum_q (1/G_q) sum_{g in q} sum_t A_{g,t} log pi.

    A = advantages(R, gid, W=W, L=L, beta_rel=0.25)          # (1) EWS baseline (+ (4) length price), per sample
    cf, cr, (pg, pv, Af, Ar) = tree_td(parent, leaf, R, R - A)  # (2) radix forest, root baseline = EWS / LOO
    At = shape_entropy(A_tok, H_tok, alpha)                   # (2) A + min(alpha H, |A| / KAPPA_CLIP)
    A, sel, wr = replay(A, R, gid, c_gid, c_R, c_dlogp, c_age)  # (3) loss += (1/G) wr * log pi(cache[sel])
    off_mask = cov_gate(A_tok, logp_tok, H_tok, frac)         # (3) tokens to detach (biased; off by default)

gid: context ids (any order, ragged, G = 1 allowed); W: forward score energy (impl/e1 score_energy; None -> 1);
fmt in {b64, b32, e7 (F7 storage, binary32 ops), f7} as impl/e1.  Exactly unbiased parts: EWS, LOO, tree TD, and
(for grad U) the length price: every baseline / multiplier of sample g reads only the OTHER samples / contexts, also
after rounding (inside-outside sums).  Deliberate reweightings: entropy (omega(h) in [1 -+ 1/kappa]), replay (ascends
sum_q Phi(J_q), Phi' >= 1), gate.  Not offered (kills/): inclusive subtree TD, own-length / inclusive-mean length
normalisation, own-length regression baselines, unclipped A + alpha sign(A) H (not a gradient field, can descend).
Bit-identical fallbacks: B <= N_MIN_OTHER -> LOO; alpha = 0; beta_rel = 0; no all-zero group with a cache hit; frac = 0.
"""
from __future__ import annotations

import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from e1_unbiased_baselines_shrinkage_tilt import loo_mean, loo_sum, rn_1_8_7, shrink  # noqa: E402

N_MIN_OTHER, Z_GUARD = 63, 1.645  # E5: EWS active iff >= 63 other contexts and the one-sided 95% gain test passes
KAPPA_CLIP, ALPHA_ENT = 2.0, 0.0  # THM-E2 S.5: omega in [0.5, 1.5], <F, grad J> >= |grad J|^2 / 2; alpha 0 = off
BETA_REL, L0, L1 = 0.0, 0.0, 1.0  # price beta (L0 + L1 J), beta = BETA_REL / L_max; BETA_REL < 1 => dU/dJ > 0
RHO_CLIP, SIG2_MAX = 2.0, 0.35737  # E3: w = min(rho, 2); bias <= 5% iff Var log rho <= SIG2_MAX for MEAN-ONE lognormal
#   rho only; NOT for success-conditioned caches (E_c rho = J/J_old > 1: exact bias to 75% at k = 4, PART_E9 GAP-R1)
K_CAP, M_INJECT, A_REPLAY, GATE_FRAC = 8, 2, 1.0, 0.0  # E3: staleness cap, injected per group, replay scale, gate
DT = {"b64": np.float64, "b32": np.float32, "e7": np.float32, "f7": np.float32}


def _st(x, fmt):
    return rn_1_8_7(x) if fmt in ("e7", "f7") else np.asarray(x, DT[fmt])


def csr(gid):
    """Stable sort by context: x[o] is CSR with offsets off; y[inv] restores the input order."""
    gid = np.asarray(gid)
    o = np.argsort(gid, kind="stable")
    inv = np.empty_like(o)
    inv[o] = np.arange(len(o))
    return o, np.flatnonzero(np.r_[True, gid[o][1:] != gid[o][:-1], True]), inv


def ews_baseline(R, W, off, fmt="b64", n_min=N_MIN_OTHER, z=Z_GUARD):
    """E5 energy-weighted Stein LOO (CSR): b = LOO + lam_q (t_q - LOO), t_q = sum W R / sum W, lam_q = clip(N/Q, 0, 1)
    the energy-weighted least-squares gain, both from exclusive (inside-outside) sums over the OTHER contexts only:
    exactly unbiased with the conditional risk identity of THM-E1 Thm 3.2.  lam = 0 unless the gain is significant."""
    n = np.diff(off)
    grp = np.repeat(np.arange(len(n)), n)
    loo = np.asarray(loo_mean(R, off, fmt=fmt), np.float64)
    if len(n) <= n_min:
        return loo
    R, W = np.asarray(_st(R, fmt), np.float64), np.asarray(_st(W, fmt), np.float64) * (n[grp] >= 2)
    d = W * (R - loo)
    st = [np.bincount(grp, x, len(n)) for x in (W, W * R, W * loo, W * loo * loo, d, d * loo)]
    st = np.stack([n >= 2.0] + st + [st[4] ** 2, st[4] * st[5], st[5] ** 2], 1)
    cnt, s0, s1, s2, s3, al, be, al2, ab, be2 = loo_sum(st, np.array([0, len(n)])).T   # O(B) path: binary64
    t = np.where(s0 > 0, s1 / np.where(s0 > 0, s0, 1), 0)
    N, Q, m = t * al - be, t * t * s0 - 2 * t * s2 + s3, np.maximum(cnt, 2)
    var = np.maximum(t * t * al2 - 2 * t * ab + be2 - N * N / m, 0) / (m - 1)
    lam = np.where((cnt >= n_min) & (Q > 0) & (N > z * np.sqrt(m * var)), np.clip(N / np.where(Q > 0, Q, 1), 0, 1), 0)
    return shrink(loo, t, 1 - lam, off, fmt=fmt)


def tree_td(parent, leaf, R, b_root=None, fmt="b64", pairs=True):
    """LOO-sibling subtree-mean TD with nearest-shared-ancestor fallback (THM-E2 A Thm 3, exactly unbiased) on a radix
    forest in pre-order (parent[v] < v, roots -1, non-root internal nodes shared by >= 2 samples); sample g ends at
    leaf[g].  Root baseline b_root[g] (default LOO), deeper: mean R of the OTHER samples through the node.  Two passes,
    O(#nodes) (A §9).  cf / cr: loss weight (already / G) of the first / each further token of the edge into v (cr = 0
    on shared unary steps, Thm 3(2)); pairs: per-(sample, node) advantages of the first / further tokens.  Node sums
    are subtracted (sum - own R): exact for binary R (counts <= 2^24); real R in b32/e7: O(u) bias (THM-E2 C P4(d))."""
    par, leaf, dt = np.asarray(parent, np.int64), np.asarray(leaf, np.int64), DT[fmt]
    R, V = _st(R, fmt).astype(dt), len(par)
    depth, root, a = np.zeros(V, np.int64), np.arange(V), par.copy()
    while (a >= 0).any():                                   # pointer walk: depth and root of every node
        m = a >= 0
        depth, root, a = depth + m, np.where(m, a, root), np.where(m, par[np.maximum(a, 0)], -1)
    if b_root is None:
        Gs = np.bincount(root[leaf], minlength=V)[root[leaf]]
        b_root = (np.bincount(root[leaf], R, minlength=V)[root[leaf]] - R) / np.maximum(Gs - 1, 1)
    b_root = _st(b_root, fmt).astype(dt)
    acc = np.zeros((3, V), dt)                              # pass 1, by level: count, sum R, sum b_root
    for i, w in enumerate((np.ones_like(R), R, b_root)):
        np.add.at(acc[i], leaf, w)
    for k in range(int(depth.max()), 0, -1):
        v = np.nonzero(depth == k)[0]
        np.add.at(acc, (slice(None), par[v]), acc[:, v])
    cnt, sm, sb = acc
    v = np.nonzero(par >= 0)[0]                             # pass 2, all edges in parallel
    u = par[v]
    cf = np.zeros(V, dt)
    cf[v] = np.where(par[u] < 0, sm[v] - sb[v], (sm[v] * cnt[u] - cnt[v] * sm[u]) / np.maximum(cnt[u] - 1, 1))
    cf[v] /= cnt[root[v]]
    cr = np.where(cnt == 1, cf, 0).astype(dt)
    if not pairs:
        return cf, cr
    pg, pv = [np.arange(len(leaf))], [leaf]                 # (sample, node) pairs along each path, root excluded
    while (par[pv[-1]] >= 0).any():
        k = par[pv[-1]] >= 0
        pg.append(pg[-1][k]), pv.append(par[pv[-1][k]])
    pg, pv = np.concatenate(pg), np.concatenate(pv)
    pg, pv = pg[par[pv] >= 0], pv[par[pv] >= 0]
    u, r = par[pv], R[pg]
    bF = np.where(par[u] < 0, b_root[pg], (sm[u] - r) / np.maximum(cnt[u] - 1, 1))
    bR = np.where(cnt[pv] >= 2, (sm[pv] - r) / np.maximum(cnt[pv] - 1, 1), bF)
    return cf, cr, (pg, pv, r - bF, r - bR)


def shape_entropy(A, H, alpha=ALPHA_ENT, kappa=KAPPA_CLIP):
    """A + min(alpha H_detached, |A|/kappa) (THM-E2 S.5, B §6b).  Binary R, baseline independent of tau_g: E[update] =
    sum_h pi(h) omega(h) grad_h, omega in [1 - 1/kappa, 1 + 1/kappa]; up-weights high-entropy histories iff J < 1/2."""
    return A if alpha == 0 else (A + np.minimum(alpha * H, np.abs(A) / kappa)).astype(np.asarray(A).dtype)


def length_reg(R, L, off, b, beta, l0=L0, l1=L1, fmt="b64"):
    """A_g = (1 - beta l1 Lb_g)(R_g - b_g) - beta (l0 + l1 p_g)(L_g - Lb_g), p_g / Lb_g = LOO means of R / L (CSR).
    E9 Thm LP: E[(1/G) sum_g A_g S_g] = grad U_q, U_q = J_q - beta (l0 + l1 J_q) E_q[L], for any b independent of tau_g.
    Without the (1 - beta l1 Lb) factor the field grad J - beta (l0 + l1 J) grad E L is not a gradient field."""
    beta = np.where(np.repeat(np.diff(off), np.diff(off)) > 1, beta, 0.0)   # G = 1: no LOO solve rate, no price
    p, Lb = loo_mean(R, off, fmt=fmt), loo_mean(L, off, fmt=fmt)
    p, Lb, R, L, b, beta = (np.asarray(x, DT[fmt]) for x in (p, Lb, _st(R, fmt), _st(L, fmt), _st(b, fmt), beta))
    return _st((1 - beta * l1 * Lb) * (R - b) - beta * (l0 + l1 * p) * (L - Lb), fmt)


def replay(A, R, gid, cg, cR, cdl, cage, s2=None, m=M_INJECT, a=A_REPLAY, c=RHO_CLIP):
    """E3 variant W.  In each all-zero group with cache hits, inject the m freshest cached successes (age <= k_max =
    min(K_CAP, SIG2_MAX / s2), s2 = per-update Var log rho) with weight min(rho, c), rho = exp(cdl), cdl = sequence
    log pi - log mu accumulated in binary32 (not F7).  Combined LOO over G + m - 1: fresh A = -sum R'/(G+m-1).
    Binary R: E[update] = (1 + c_q P0^G + beta P0^(G-1)) grad J_q (no truncation) = grad Phi(J_q), Phi' >= 1."""
    u, q, G = np.unique(gid, return_inverse=True, return_counts=True)
    cq = np.minimum(np.searchsorted(u, cg), len(u) - 1)
    kmax = K_CAP if s2 is None else min(K_CAP, int(SIG2_MAX // s2))
    ok = (u[cq] == cg) & (np.bincount(q, np.asarray(R) != 0, len(u)) == 0)[cq] & (cR > 0) & (cage <= kmax)
    o = np.lexsort((cage, cq))[ok[np.lexsort((cage, cq))]]  # eligible entries by (context, age)
    rank = np.arange(len(o)) - np.searchsorted(cq[o], cq[o])
    sel = o[rank < m]
    if sel.size == 0:
        return A, sel, np.zeros(0)
    mq, sR = np.bincount(cq[sel], minlength=len(u)), np.bincount(cq[sel], cR[sel], len(u))
    n, A = np.maximum(G + mq - 1, 1), np.array(A, copy=True)
    hit = (mq > 0)[q]
    A[hit] = (np.asarray(R) - sR[q] / n[q])[hit]
    k = cq[sel]
    w = np.exp(np.minimum(cdl[sel], np.log(c)))             # truncated ratio in log space: never overflows
    return A, sel, a * G[k] / mq[k] * w * (cR[sel] - (sR[k] - cR[sel]) / n[k])


def cov_gate(A, logp, H, frac=GATE_FRAC):
    """Detach mask (E3 T4): the top `frac` of tokens by C = A (log p + H) > 0, the first-order natural-gradient entropy
    decrease (E[C | h] = pi(h) Cov_p(log p, Q)).  Biased and NOT a history reweighting; frac = 0 detaches nothing."""
    C = np.asarray(A) * (np.asarray(logp) + np.asarray(H))
    k = int(frac * C.size)
    return np.zeros(C.shape, bool) if k == 0 else (C > 0) & (C >= np.partition(C.ravel(), -k)[-k])


def advantages(R, gid, W=None, L=None, beta_rel=BETA_REL, L_max=None, stein=True, fmt="b64"):
    """Per-sample advantages in input order: EWS baseline (stein=True; LOO for B <= N_MIN_OTHER) and, if beta_rel > 0,
    the length price with beta = beta_rel / L_max."""
    o, off, inv = csr(gid)
    R = np.asarray(R, np.float64)[o]
    b = loo_mean(R, off, fmt=fmt)
    if stein and len(off) - 1 > N_MIN_OTHER:
        b = ews_baseline(R, np.ones_like(R) if W is None else np.asarray(W, np.float64)[o], off, fmt)
    if beta_rel == 0:
        return _st(_st(R, fmt) - _st(b, fmt), fmt)[inv]
    L = np.asarray(L, np.float64)[o]
    return length_reg(R, L, off, b, beta_rel / (L.max() if L_max is None else L_max), fmt=fmt)[inv]
