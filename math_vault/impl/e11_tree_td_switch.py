"""Node-level BLUP credibility shrinkage of prefix-tree LOO-sibling TD: the help-or-hurt switch made continuous (E11;
spec e11-theorist, scratch/coord-3/wave4/e11).  Builds on impl/e9 tree_pairs / tree_td (imported, not copied).

At a shared radix node w on sample g's path, n = cnt[w] - 1 OTHER samples pass through w and m = G_g - 1 - n do not.
The impl/e9 sibling mean V_w (= X(g, w) / n) is replaced by the credibility (BLUP) blend of V_w and the group pool:
    b = Z V_w + (1 - Z) mu,   Z = n / (n + k),   mu = (X_out + n (1 - Z) V_w) / (m + n (1 - Z))   (GLS pool)
      = V_w + aL (LOO_g - V_w) + zb (b_root[g] - LOO_g),   aL = k (G-1) / (k (G-1) + m n),   zb = k / (n + k),
with weights (1 - aL, aL - zb, zb) >= 0 summing to 1 (aL >= zb since m <= G - 1).  First token of the edge u -> v:
b_root[g] if u is a root (as impl/e9), else b at w = u; further tokens: b at w = v if cnt[v] >= 2, else the first-
token baseline (nearest-shared-ancestor fallback).  k = 0: impl/e9 tree_td (bit for bit with g_min <= 1); k = inf
(or non-finite): b_root (default constant LOO) on every token; m = 0: LOO.  Defaults K_CRED = 2.0, G_MIN_CRED = 8.

Exactness (THM-E2 Lemma 0): every baseline of g is built from g's prefix, counts, the OTHER samples' tau_g-free sums
(V_w, LOO_g from impl/e9 tree_pairs) and b_root[g] -- never R_g, in every format -- so E[update] = grad J exactly for
every k >= 0 and every b_root built from the other samples / contexts.  k may be a scalar, a per-node array
k[w] = f(cnt[w], G, other contexts, earlier iterations), or a callable k(cnt) (safe by construction).  It must NOT read
this group's rewards, nor the depth / #children / leaf status of radix nodes: further tokens of the edge u -> v read
k[v] of the LOWER node, whose shape depends on g's own current or future tokens (THM-E2 Cor 0(iii); bias 2e-4 to
1.4e-2 |grad J|, kills/KILL-E11-structural-k.md).  cnt of the node actually read = 1 + #others sharing g's history,
so it is safe.  k < 0 is rejected.

Unlike impl/e9, the node coefficient cr on a shared unary step is NOT zero for k > 0 (sum over the node's samples of
R_g - b_g = wout (m S_v - (n + 1) S_out)); cr is summed from the pairs.

Gradient MSE / MSE_LOO (E9 tabular world, B = 64, Lmax = 4, MC 2000 replicates; early / late / endog / real):
    G = 4    k = 2: 0.939 / 1.003 / 0.994 / 0.993    impl/e9 tree_td: 0.928 / 1.147 / 1.115 / 1.113
    G = 8    k = 2: 0.837 / 1.000 / 0.966 / 0.970    tree_td: 0.815 / 1.181 / 1.100 / 1.119
    G = 16   k = 2: 0.752 / 0.991 / 0.931 / 0.942    tree_td: 0.739 / 1.141 / 1.029 / 1.059
    G = 16   k = 4: 0.80 / 0.98 / 0.94 / 0.94
    opt-in EWS root (b_root = impl/e5 EWS): G = 8: 0.697 / 0.859 / 0.903 / 0.888; G = 16: 0.670 / 0.906 / 0.902 / 0.895
Late-decided rewards: the batch ratio 0.99-1.00 holds in the E9 world ONLY (impl/e9 tree_td 1.14-1.18).  On realistic
late-decided batches (16 contexts, standard-normal or flatter logits, reward set by the last token) it is 1.02-1.07x LOO
(G = 8: 1.037-1.052, 77 % of scanned batches lose; G = 16: up to 1.066; kills/KILL-E11-batch-late-no-loss.md), still
3.6-6x below tree_td's late excess (1.16-1.30 there).  Per context up to +4.1 % (G = 8) / +6.0 % (G = 16) in the E9
world (k = 4: +2.9 %, tree_td: +24.9 %).  NOT a no-regression rule (kills/KILL-E11-node-credibility-no-
regression.md): the exact adversary (K = 2, Lmax = 3; V(h) and b*(h) = E[R |s|^2 | h] / E[|s|^2 | h] on opposite sides
of J) gives 1.30x LOO at k = 2, G = 8 (tree_td 1.99x), growing with G (lower bounds 1.10 / 1.30 / 1.59 / 1.92 at
G = 4 / 8 / 16 / 32); 1.085x at G = 4 (pinned in the tests).  G_MIN_CRED = 8: at G = 4 the gain is capped near 6 %
while the worst case remains, so groups with G < 8 take b_root (default constant LOO) on every token, bit for bit the
k = inf path (g_min=0 disables).  K_CRED = 4 is the option for late-decided-dominant workloads (about halves the
realistic late loss: worst 1.023 at G = 8, 1.034 at G = 16).

Formats as impl/e1 (b64 | b32 | e7 = (1,8,7) storage + binary32 ops | f7): V_w, LOO_g in fmt (impl/e9 tree_pairs),
b_root stored in fmt; weights (aL, zb) from counts and k in binary64; b = convex mix in binary64 from the stored
inputs, stored once; A = op(R - b).  Cost: impl/e9 tree_pairs + ~28 flops per (sample, node) pair, no extra pass.

    cf, cr, (pg, pv, Af, Ar) = tree_td_cred(parent, leaf, R, k=K_CRED, b_root=None, fmt="b64", g_min=G_MIN_CRED)
    pg, pv, bF, bR, cnt, root, Rs = cred_pairs(parent, leaf, R, k, b_root, fmt, g_min)  # baselines (impl/e9 layout)
"""
from __future__ import annotations

import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from e1_unbiased_baselines_shrinkage_tilt import fmt_ops  # noqa: E402
from e9_estimator_toolkit import DT, tree_pairs, tree_td  # noqa: E402

K_CRED = 2.0        # credibility constant: Z = n / (n + K_CRED); 0 -> impl/e9 tree_td, inf -> constant LOO / b_root
                    # K_CRED = 4.0: option for late-decided-dominant workloads (G = 16: 0.80 / 0.98 / 0.94 / 0.94)
G_MIN_CRED = 8      # groups with G < G_MIN_CRED take b_root (default constant LOO) on every token (= the k = inf path)


def cred_weights(n, m, k):
    """(aL, zb) of b = V + aL (LOO - V) + zb (b_root - LOO) for n >= 1 others in the node, m outside (binary64).
    k = 0: (0, 0); non-finite k: (1, 1); m = 0, k > 0: aL = 1."""
    n, m, k = np.broadcast_arrays(*(np.asarray(x, np.float64) for x in (n, m, k)))
    fin = np.isfinite(k)
    kf = np.where(fin, k, 0.0)
    den = kf * (n + m) + m * n
    aL = np.where(fin, np.where(den > 0, kf * (n + m) / np.where(den > 0, den, 1.0), 0.0), 1.0)
    zb = np.where(fin, kf / np.maximum(n + kf, 1e-300), 1.0)
    return aL, zb


def _node_b(V, loo, b0, aL, zb, store):
    """Convex mix in binary64 from the stored inputs, stored once; exact endpoints (aL = 0: V, aL = zb = 1: b0)."""
    mix = store(V + aL * (loo - V) + zb * (b0 - loo))
    return np.where(aL == 0.0, V, np.where((aL == 1.0) & (zb == 1.0), b0, mix))


def _plain(k, g_min):
    """Scalar k = 0 with no small-group fallback: the result is impl/e9 tree_td itself."""
    return not callable(k) and np.ndim(k) == 0 and float(k) == 0 and g_min <= 1


def cred_pairs(parent, leaf, R, k=K_CRED, b_root=None, fmt="b64", g_min=G_MIN_CRED):
    """impl/e9 tree_pairs layout with credibility baselines: (pg, pv, bF, bR, cnt, root, R_stored)."""
    if _plain(k, g_min):
        return tree_pairs(parent, leaf, R, b_root, fmt)
    store, _ = fmt_ops(fmt)
    pg, pv, bF, bR, cnt, root, Rs = tree_pairs(parent, leaf, R, None, fmt)   # V_w and the default root LOO
    karr = np.asarray(k(cnt) if callable(k) else k, np.float64)
    if np.any(karr < 0):
        raise ValueError("tree_td_cred: k must be >= 0")
    par, leaf = np.asarray(parent, np.int64), np.asarray(leaf, np.int64)
    u = par[pv]
    top = par[u] < 0                                         # u is a root: bF is the LOO of g's group
    loo = np.zeros(len(leaf))
    loo[pg[top]] = bF[top]
    b0 = loo if b_root is None else store(np.asarray(b_root, np.float64))
    loo, b0 = loo[pg], b0[pg]
    G1 = cnt[root[leaf]][pg] - 1.0                           # others in g's group
    kv = np.where(cnt[root] < g_min, np.inf, np.broadcast_to(karr, par.shape))   # small groups: b_root everywhere
    nu, nv = cnt[u] - 1.0, cnt[pv] - 1.0
    aF, zF = cred_weights(nu, G1 - nu, kv[u])
    bF2 = np.where(top, b0, _node_b(bF, loo, b0, aF, zF, store))
    aR, zR = cred_weights(np.maximum(nv, 1.0), G1 - np.maximum(nv, 1.0), kv[pv])
    bR2 = np.where(cnt[pv] >= 2, _node_b(bR, loo, b0, aR, zR, store), bF2)
    return pg, pv, bF2, bR2, cnt, root, Rs


def tree_td_cred(parent, leaf, R, k=K_CRED, b_root=None, fmt="b64", pairs=True, g_min=G_MIN_CRED):
    """Credibility tree TD on a radix forest in pre-order (parent[v] < v, roots -1, sample g ends at leaf[g]).
    Returns (cf, cr[, (pg, pv, Af, Ar)]) in impl/e9 tree_td layout: cf / cr = loss weight (already / G) of the first /
    each further token of the edge into v; pairs = the per-(sample, node) advantages.  Scalar k = 0: impl/e9 tree_td."""
    if len(parent) == 0:                                     # zero-node forest (impl/e9 tree_pairs needs >= 1 node)
        e, z = np.zeros(0, DT[fmt]), np.zeros(0, np.int64)
        return (e, e, (z, z, e, e)) if pairs else (e, e)
    if _plain(k, g_min):
        return tree_td(parent, leaf, R, b_root, fmt, pairs)
    _, op = fmt_ops(fmt)
    pg, pv, bF, bR, cnt, root, Rs = cred_pairs(parent, leaf, R, k, b_root, fmt, g_min)
    dt = DT[fmt]
    Af, Ar = op(Rs[pg] - bF), op(Rs[pg] - bR)
    Gq = cnt[root[pv]]
    cf = np.bincount(pv, Af / Gq, len(cnt)).astype(dt)
    cr = np.bincount(pv, Ar / Gq, len(cnt)).astype(dt)
    return (cf, cr, (pg, pv, Af.astype(dt), Ar.astype(dt))) if pairs else (cf, cr)
