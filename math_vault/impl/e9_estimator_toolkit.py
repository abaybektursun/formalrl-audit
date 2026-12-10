"""Drop-in GRPO-family advantage toolkit (E9): constant LOO (default) or opt-in energy-weighted Stein LOO (impl/e5,
EWS v2), prefix-tree LOO-sibling TD with an arbitrary root baseline and clipped entropy shaping (THM-E2), replay
into all-zero groups (impl/e3: advantage-only by default, scaled IS opt-in) + covariance gate (off), and the
solve-rate-adaptive length price (E9 Thm LP, PART_E9 §3.4).  Loss with A held fixed (stop-gradient):
    -(1/B) sum_q (1/G_q) [sum_{g in q} sum_t A_{g,t} log pi(z_{g,t} | z_{g,<t}) + sum_{j injected} wr_j log pi(tau'_j)].

    A = advantages(R, gid, W=W, L=L, beta_rel=0.25, stein=True)   # (1) LOO / EWS baseline (+ (4) length price)
    cf, cr, (pg, pv, Af, Ar) = tree_td(parent, leaf, R, R - A)    # (2) radix forest, root baseline = EWS / LOO
    At = shape_entropy(A_tok, H_tok, alpha)                       # (2) A + min(alpha H, |A| / KAPPA_CLIP)
    A, sel, wr, info = replay(A, R, gid, c_gid, c_R, c_ell, c_age, c_jhat)   # (3) impl/e3, default "adv_only"
    coef, detached = cov_gate(coef_tok, logp_tok, H_tok, on=True)            # (3) impl/e3, exact-count top-k

gid: context ids (any order, ragged, G = 1 allowed); W: forward score energy (impl/e1 score_energy; None -> 1);
fmt in {b64, b32, e7 ((1,8,7) storage, binary32 ops), f7} as impl/e1; outputs carry the DT[fmt] dtype.
Exactly unbiased, also after rounding (every baseline / multiplier of sample g reads only the OTHER samples / contexts:
inside-outside LOO, exclusive scans, tau_g-free tree sums): LOO, EWS, tree TD (pair form), and the length price for
grad U = grad[J - beta (l0 + l1 J) E L].  Deliberate reweightings: entropy (omega(h) in [1 -+ 1/kappa]), replay
(adv_only: (1 + beta P0^(G-1)) grad J_q; is_scaled: T1.4, scale <= 3), gate.  OPT-IN and why: EWS (v1 lost 1.26-1.45x
LOO under rare high-energy contexts; v2 fixes it, PART_E5), scaled IS (calibrated, not certified: E3 R1-imp), entropy,
length price, gate.  Not offered (kills/): inclusive subtree TD, own-length / inclusive-mean length normalisation,
own-length regression baselines, unclipped A + alpha sign(A) H (not a gradient field, can descend), naive-rho replay.
Bit-identical fallbacks: stein=False / B <= 31 -> LOO; alpha = 0; beta_rel = 0; replay / gate guards of impl/e3.
"""
from __future__ import annotations

import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from e1_unbiased_baselines_shrinkage_tilt import fmt_ops, loo_mean, loo_sum, rn_1_8_7  # noqa: E402
from e3_stale_replay_cov_gate import KmaxGuard, cov_gate, replay, seq_logratio  # noqa: E402,F401
from e5_ews_crossfit_shrinkage import N_MIN_OTHER, csr, ews_baseline  # noqa: E402,F401

KAPPA_CLIP, ALPHA_ENT = 2.0, 0.0  # THM-E2 S.5: omega in [0.5, 1.5], <F, grad J> >= |grad J|^2 / 2; alpha 0 = off
BETA_REL, L0, L1 = 0.0, 0.0, 1.0  # price beta (L0 + L1 J), beta = BETA_REL / L_max; BETA_REL < 1 => dU/dJ > 0
STEIN = False                     # EWS v2 opt-in (as impl/e1 crossfit_coeffs(rule="loo") default)
DT = {"b64": np.float64, "b32": np.float32, "e7": np.float32, "f7": np.float32}


def _st(x, fmt):
    return rn_1_8_7(x) if fmt in ("e7", "f7") else np.asarray(x, DT[fmt])


def tree_pairs(parent, leaf, R, b_root=None, fmt="b64"):
    """Per-(sample g, node v) baselines of the first (bF) and each further (bR) token of the edge into v, plus counts.
    X(g, u) = sum of R over the OTHER samples through u is built WITHOUT R_g in any format: inside-outside exclusive
    sums over the items of each node (its children's subtree sums and the samples ending there; impl/e1 loo_sum), then
    X(g, parent v) = X(g, v) + excl(v) along g's path -- every addend is tau_g-free (E1 FP Thm 1.1), so the rounded
    baselines are exactly unbiased also for real rewards in b32 / e7 / f7 (no node-sum-minus-own)."""
    store, op = fmt_ops(fmt)
    par, leaf, R = np.asarray(parent, np.int64), np.asarray(leaf, np.int64), store(np.asarray(R, np.float64))
    V, N = len(par), len(leaf)
    depth, root, a = np.zeros(V, np.int64), np.arange(V), par.copy()
    while (a >= 0).any():                                   # pointer walk: depth and root of every node
        m = a >= 0
        depth, root, a = depth + m, np.where(m, a, root), np.where(m, par[np.maximum(a, 0)], -1)
    acc = np.zeros((2, V))                                  # pass 1, by level: count, subtree sum of R
    np.add.at(acc, (slice(None), leaf), np.stack([np.ones(N), R]))
    for k in range(int(depth.max(initial=0)), 0, -1):       # initial=0: zero-node forest (empty batch) is valid
        v = np.nonzero(depth == k)[0]
        np.add.at(acc, (slice(None), par[v]), acc[:, v])
    cnt, sm = acc[0], op(acc[1])
    ch = np.nonzero(par >= 0)[0]                            # items of node u: children (sm) and samples ending at u (R)
    own, val = np.r_[par[ch], leaf], np.r_[sm[ch], R]
    o = np.argsort(own, kind="stable")
    ex = np.empty(len(own))
    ex[o] = loo_sum(val[o], np.r_[0, np.cumsum(np.bincount(own, minlength=V))], fmt=fmt)
    exc = np.zeros(V)
    exc[ch] = ex[:len(ch)]
    X, cur, g = ex[len(ch):].copy(), leaf.copy(), np.arange(N)
    pg, pv, xv, xu = [], [], [], []
    while (par[cur] >= 0).any():                            # pass 2: up each path, pairs leaf-first by level
        k = par[cur] >= 0
        v, Xu = cur[k], op(X[k] + exc[cur[k]])
        pg.append(g[k]), pv.append(v), xv.append(X[k]), xu.append(Xu)
        X[k], cur[k] = Xu, par[v]
    G = cnt[root[leaf]]
    if b_root is None:                                      # default root baseline: LOO of the group
        b_root = np.where(G > 1, op(X / np.maximum(G - 1, 1)), 0.0)
    b_root = store(np.asarray(b_root, np.float64))
    pg, pv, xv, xu = (np.concatenate(z) if z else np.zeros(0) for z in (pg, pv, xv, xu))
    pg, pv, u = pg.astype(np.int64), pv.astype(np.int64), par[pv.astype(np.int64)]
    bF = np.where(par[u] < 0, b_root[pg], op(xu / np.maximum(cnt[u] - 1, 1)))
    bR = np.where(cnt[pv] >= 2, op(xv / np.maximum(cnt[pv] - 1, 1)), bF)
    return pg, pv, bF, bR, cnt, root, R


def tree_td(parent, leaf, R, b_root=None, fmt="b64", pairs=True):
    """LOO-sibling subtree-mean TD with nearest-shared-ancestor fallback (THM-E2 A Thm 3, exactly unbiased) on a radix
    forest in pre-order (parent[v] < v, roots -1, non-root internal nodes shared by >= 2 samples); sample g ends at
    leaf[g].  Root baseline b_root[g] (default LOO; any function of the other samples / contexts keeps exactness,
    Lemma 0), deeper: mean R of the OTHER samples through the node (tree_pairs: tau_g-free in every format).
    O(#nodes + sum of path lengths).  cf / cr: loss weight (already / G) of the first / each further token of the edge
    into v (node form = sum of the pair advantages; cr = 0 on shared unary steps, Thm 3(2)); pairs: per-(sample, node)
    advantages (pg, pv, A_first, A_rest), the exactly unbiased per-sample form (feed it to shape_entropy).
    Samples that END at an internal node count among those sharing it (termination is part of tau); impl/e2
    token_advantages excludes them and carries the last baseline forward: both exactly unbiased, different estimators
    (seqs [[0], [1], [0, 0]], R = (0, 1, 0), sample 2 token 1: tree_td 0.0, e2 -0.5)."""
    store, op = fmt_ops(fmt)
    pg, pv, bF, bR, cnt, root, R = tree_pairs(parent, leaf, R, b_root, fmt)
    Af, Ar, dt = op(R[pg] - bF), op(R[pg] - bR), DT[fmt]
    cf = (np.bincount(pv, Af / cnt[root[pv]], len(cnt))).astype(dt)
    cr = np.where(cnt == 1, cf, 0).astype(dt)
    return (cf, cr, (pg, pv, Af.astype(dt), Ar.astype(dt))) if pairs else (cf, cr)


def shape_entropy(A, H, alpha=ALPHA_ENT, kappa=KAPPA_CLIP, mask=None):
    """A + min(alpha H_detached, |A|/kappa) (THM-E2 S.5, B §6b; = impl/e2 clipped_entropy_shaping in binary64).  Binary
    R, baseline independent of tau_g: E[update] = sum_h pi(h) omega(h) grad_h, omega in [1 - 1/kappa, 1 + 1/kappa];
    up-weights high-entropy histories iff J < 1/2.  alpha = 0 returns A itself (bit-identical, no copy).  mask: pads get
    H = 0 (a fully masked logit row gives H = NaN, which a multiplicative loss mask would turn into a NaN loss)."""
    H = H if mask is None else np.where(mask, H, 0.0)
    return A if alpha == 0 else (A + np.minimum(alpha * H, np.abs(A) / kappa)).astype(np.asarray(A).dtype)


def length_reg(R, L, off, b, beta, l0=L0, l1=L1, fmt="b64"):
    """A_g = (1 - beta l1 Lb_g)(R_g - b_g) - beta (l0 + l1 p_g)(L_g - Lb_g), p_g / Lb_g = LOO means of R / L (CSR).
    E9 Thm LP: E[(1/G) sum_g A_g S_g] = grad U_q, U_q = J_q - beta (l0 + l1 J_q) E_q[L], for any b independent of tau_g
    (= lit3's U-statistic recipe for p - beta p E L at l0 = 0).  Without the (1 - beta l1 Lb) factor the expectation is
    grad U + beta l1 E[L] grad J, not a gradient field (ALP-type prices with frozen solve-rate weights)."""
    beta = np.where(np.repeat(np.diff(off), np.diff(off)) > 1, beta, 0.0)   # G = 1: no LOO solve rate, no price
    p, Lb = loo_mean(R, off, fmt=fmt), loo_mean(L, off, fmt=fmt)
    p, Lb, R, L, b, beta = (np.asarray(x, DT[fmt]) for x in (p, Lb, _st(R, fmt), _st(L, fmt), _st(b, fmt), beta))
    return _st((1 - beta * l1 * Lb) * (R - b) - beta * (l0 + l1 * p) * (L - Lb), fmt)


def advantages(R, gid, W=None, L=None, beta_rel=BETA_REL, L_max=None, stein=STEIN, fmt="b64"):
    """Per-sample advantages in input order: constant LOO (default) or, stein=True, EWS v2 (impl/e5; LOO bit for bit
    when B <= 31) and, if beta_rel > 0, the length price, beta = beta_rel / L_max.  = impl/e5 ews_advantages bitwise."""
    if len(R) == 0:                                         # empty batch (csr of an empty gid is not CSR-valid)
        return np.zeros(0, DT[fmt])
    o, off, inv = csr(gid)
    R = np.asarray(R, np.float64)[o]
    b = ews_baseline(R, None if W is None else np.asarray(W, np.float64)[o], off, fmt,
                     n_min=N_MIN_OTHER if stein else 10 ** 18)[0]
    if beta_rel == 0:
        return _st(_st(R, fmt) - _st(b, fmt), fmt)[inv]
    L = np.asarray(L, np.float64)[o]
    return length_reg(R, L, off, b, beta_rel / (L.max() if L_max is None else L_max), fmt=fmt)[inv]
