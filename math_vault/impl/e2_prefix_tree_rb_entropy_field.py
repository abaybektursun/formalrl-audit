"""Prefix-tree score estimators: LOO-sibling TD on a radix tree, distinct-set Rao-Blackwell / Horvitz-Thompson
weights, stable entropy and clipped entropy shaping  --  drop-in (THM-E2).

Model I: the G i.i.d. sequences of one context merged into a radix tree.  Per-edge surrogate (frozen coefficients):
    loss = -sum_v coef[v] * (logp(first token of edge v) + tail[v] * logp(remaining tokens of edge v))
scores every shared token once (A §9).  LOO-sibling TD with nearest-shared-ancestor fallback is EXACTLY unbiased
(A Thm 3); a shared unary step has coefficient exactly 0.  The inclusive subtree-mean TD (biased=True) has mean
sum_h pi(h) w_G(pi(h)) grad_h (A Thm 2): a history reweighting, not grad J.  LOO-sibling means are recomputed from
the m siblings by the inside-outside tree (C §1(e); gamma_{h + 2 ceil(log2 m)}, no cancellation), never parent - child.

    tree = build_radix(seqs)                  # G int sequences (ragged, empty allowed) -> pre-order arrays
    coef, tail = sibling_td(tree, R)          # O(#radix nodes) two-pass, (1/G)-scaled per-edge coefficients
    use_tree = tree_guard(tree)               # A §9 crossover: else score the flat per-token form below
    A = token_advantages(tree, R)             # (G, Tmax) per-token R_g - b_{g,t}, tau_g-free (flat surrogate)
    w, h = rb_weights(logp_D, G), ht_weights(logp_D, G)  # E[N_tau | D]/G (RBW); Horvitz-Thompson (A Thm 6(b))
    H = entropy_from_logits(z)                # Algorithm H (log1p form, pairwise sums)
    A2 = clipped_entropy_shaping(A, H, alpha, kappa_clip)
"""
from __future__ import annotations

from collections import namedtuple

import numpy as np

try:
    from .e1_unbiased_baselines_shrinkage_tilt import fmt_ops, loo_sum
except ImportError:
    from e1_unbiased_baselines_shrinkage_tilt import fmt_ops, loo_sum

RB_SUM_MAX = 690.0        # prescale sum_j q_j = min(m, 690) (m/2 in binary32): every RBW coefficient <= e^690 < 2^1024
RB_LOWP_MAX_M = 120       # binary32 accumulation only for m = G - k <= this (else binary64)
TREE_GUARD = 9            # A §9 guard: tree form iff 8 E_r + 3 I + T_tail <= 9 * cells, else flat form

RadixTree = namedtuple("RadixTree", "parent depth cnt_end leaf rep node_of")


def build_radix(seqs):
    """Radix (path-compressed) trie of G token sequences, nodes in pre-order (parent[v] < v, root 0, depth[0] = 0).
    Edge into v carries tokens at positions depth[parent[v]] .. depth[v]-1 of sample rep[v] (and of every sample
    below v).  cnt_end[v] = #samples ending at v, leaf[g] = node where sample g ends, node_of[g, t] (int32) = node
    whose in-edge carries token t of g (-1 past the end; needed only by the per-token form and the guard).
    Lexicographic sort + LCP stack: O(G T) integer work, O(G) Python steps."""
    G = len(seqs)
    if G == 0:                                                    # root only
        return RadixTree(*(np.array([a]) for a in (-1, 0, 0)), np.zeros(0, np.int64), np.array([-1]),
                         np.zeros((0, 1), np.int32))
    lens = np.array([len(s) for s in seqs], np.int64)
    T = max(int(lens.max(initial=0)), 1)
    P = np.full((G, T), -1, np.int64)
    for g, s in enumerate(seqs):
        P[g, :lens[g]] = s
    order = np.lexsort(P.T[::-1])
    S, Ls = P[order], lens[order]
    lcp = np.r_[0, np.cumprod((S[1:] == S[:-1]) & (S[1:] >= 0), axis=1).sum(1)]
    depth, par, first, stack, at = [0], [-1], [0], [0], np.zeros(G, np.int64)
    for i in range(G):
        l, last = int(lcp[i]), -1
        while depth[stack[-1]] > l:
            last = stack.pop()
        if depth[stack[-1]] < l:                                  # split the edge into `last` at depth l
            par.append(stack[-1]), depth.append(l), first.append(first[last])
            par[last] = len(depth) - 1
            stack.append(len(depth) - 1)
        if Ls[i] > l:
            par.append(stack[-1]), depth.append(int(Ls[i])), first.append(i), stack.append(len(depth) - 1)
        at[i] = stack[-1]
    depth, par, first = np.array(depth), np.array(par), np.array(first)
    inv = np.argsort(perm := np.lexsort((depth, first)))         # pre-order permutation and its inverse
    parent, depth, first = np.where(par[perm] >= 0, inv[np.maximum(par[perm], 0)], -1), depth[perm], first[perm]
    last = np.full(len(perm), -1)
    np.maximum.at(last, inv[at], np.arange(G))
    for v in range(len(perm) - 1, 0, -1):
        last[parent[v]] = max(last[parent[v]], last[v])
    nos = np.full((G, T), -1, np.int32)
    for v in range(1, len(perm)):
        nos[first[v]:last[v] + 1, depth[parent[v]]:depth[v]] = v
    leaf, node_of = np.empty(G, np.int64), np.empty((G, T), np.int32)
    leaf[order], node_of[order] = inv[at], nos
    return RadixTree(parent, depth, np.bincount(leaf, minlength=len(perm)), leaf, order[first], node_of)


def sibling_td(tree, R, fill=0.0, biased=False, fmt="b64"):
    """Two-pass LOO-sibling TD (A Thm 3, §9): coef[v] = (1/G) sum over samples through edge v of (R_g - b_g) at the
    edge's first token, = cnt_v N_sib (Vbar_v - Vbar_sib) / ((N_u - 1) G) with N_u = #samples emitting at parent u;
    tail[v] (singleton edge) => the same coefficient multiplies every token of the edge, else the tail sums to 0.
    Fallback (N_u = 1): baseline of the deepest shared history (`fill` if none).  biased=True: inclusive TD,
    coef * (N_u - 1)/N_u, tails 0, mean sum_h pi w_G(pi) grad_h."""
    store, op = fmt_ops(fmt)
    par, dep, G, V = tree.parent, tree.depth, max(len(tree.leaf), 1), len(tree.parent)
    end, cnt = tree.cnt_end, tree.cnt_end.copy()
    sm = (endsum := op(np.bincount(tree.leaf, store(R), V))).copy()
    for v in range(V - 1, 0, -1):                                 # pass 1: subtree (count, sum), post-order
        cnt[par[v]] += cnt[v]
        sm[par[v]] = op(sm[par[v]] + sm[v])
    no = cnt - end                                                # samples emitting a token at each node's endpoint
    ch, off = np.argsort(par[1:], kind="stable") + 1, np.r_[0, np.cumsum(np.bincount(par[1:], minlength=V))]
    ssib = np.zeros(V)
    ssib[ch] = loo_sum(sm[ch], off, fmt)                          # sibling sums, recomputed (never sm[u] - sm[v])
    u = np.maximum(par, 0)
    nsib = np.where(par >= 0, no[u] - cnt, 0)
    vsib = op(ssib / np.maximum(nsib, 1))
    binner = np.full(V, float(fill))
    for v in range(1, V):                                         # pass 2: fallback baselines, pre-order
        bfirst = vsib[v] if no[par[v]] >= 2 else binner[par[v]]
        if cnt[v] == 1 or no[v] != 1:
            binner[v] = bfirst
        elif dep[v] - dep[par[v]] >= 2:                           # shared edge interior: the others end at v
            binner[v] = op(endsum[v] / end[v])
        else:
            binner[v] = op(op(ssib[v] + endsum[v]) / (nsib[v] + end[v]))
    shared = no[u] >= 2
    td = op(op(op(sm / np.maximum(cnt, 1)) - vsib) * op(cnt * nsib))
    coef = np.where(shared, np.where(nsib > 0, op(td / op(np.maximum(no[u] - 1, 1) * G)), 0.0),
                    op(op(sm - binner[u]) / G))
    coef[0], tail = 0.0, (cnt == 1) & (par >= 0)
    if biased:
        bessel = op((no[u] - 1) / np.maximum(no[u], 1))
        return store(np.where(shared & (par >= 0), op(coef * bessel), 0.0)), np.zeros(V, bool)
    return store(coef), tail


def token_advantages(tree, R, fill=0.0, biased=False, fmt="b64"):
    """Per-token advantages A[g, t] = R_g - b_{g,t}, b = mean R of the OTHER samples sharing the history z_{g,<t}
    (inside-outside tree per history: tau_g-free, so exactly unbiased for every fmt), carried forward from the
    deepest shared history when the sample is alone (`fill` if never shared).  biased=True: R_g - Vbar_incl(h) =
    (1 - 1/N)(R_g - b) (0 when N = 1).  Zero past each sample's end.  Matches sibling_td summed over each edge.
    b is rounded/stored in fmt, A = R - b is formed in binary64: rounding A to nearest would add the bias of
    THM-E1 B Thm 1.3 (<= u/2 |grad p|); use stochastic rounding if a low-precision advantage is required.
    Samples that END at h emit no token there and are not among those sharing h (impl/e9 tree_td counts them, STOP
    as an action: a different, also exactly unbiased estimator)."""
    store, op = fmt_ops(fmt)
    G, T = tree.node_of.shape
    R, alive, V = store(R), tree.node_of >= 0, len(tree.parent)
    if not alive.any():                                           # only empty sequences (or G = 0): no tokens
        return np.zeros((G, T))
    hist = np.zeros((G, T), np.int64)
    hist[:, 1:] = tree.node_of[:, :-1]                            # history of token t = edge carrying token t-1
    gi, ti = np.nonzero(alive)
    key = ti * V + hist[gi, ti]
    o = np.argsort(key, kind="stable")
    ks = key[o]
    off = np.flatnonzero(np.r_[True, ks[1:] != ks[:-1], True])
    n = np.repeat(np.diff(off), np.diff(off))
    s = loo_sum(R[gi[o]], off, fmt)
    B, N = np.full((G, T), np.nan), np.zeros((G, T), np.int64)
    B[gi[o], ti[o]] = np.where(n >= 2, store(op(s / op(np.maximum(n - 1, 1)))), np.nan)
    N[gi[o], ti[o]] = n
    if biased:
        return np.where(alive & (N >= 2), (1.0 - 1.0 / np.maximum(N, 1)) * (R[:, None] - B), 0.0)
    lastt = np.maximum.accumulate(np.where(N >= 2, np.arange(T)[None, :], -1), axis=1)
    b = np.where(lastt >= 0, B[np.arange(G)[:, None], np.maximum(lastt, 0)], fill)
    return np.where(alive, R[:, None] - b, 0.0)


def tree_guard(tree):
    """A §9 crossover guard: True iff the tree form (8 E_r + 3 I + T_tail flops) beats the flat form (9 * cells)."""
    par, dep = tree.parent, tree.depth
    Er, I = len(par) - 1, int(np.unique(par[1:]).size)
    cells = int((tree.node_of >= 0).sum())
    cnt = np.bincount(tree.node_of[tree.node_of >= 0], minlength=len(par))   # tokens of each edge over samples
    seg = dep - dep[np.maximum(par, 0)]
    T_tail = int(np.sum(np.where((cnt == seg) & (par >= 0), seg - 1, 0)))     # singleton edges: cnt == seg
    return 8 * Er + 3 * I + T_tail <= TREE_GUARD * cells


def w_incl(pi, G):
    """Inclusive TD weight law w_G(pi) = 1 - (1 - (1-pi)^G)/(G pi) (A Thm 2) in the cancellation-free Horner form
    (pi/G) sum_{i=0}^{G-2} (G-1-i) (1-pi)^i (rel. err <= gamma_{3G}); w_G(1) = 1 - 1/G, w_G(pi) ~ (G-1) pi / 2."""
    pi = np.asarray(pi, np.float64)
    x, acc = 1.0 - pi, np.zeros_like(pi)
    for i in range(G - 2, -1, -1):
        acc = acc * x + (G - 1 - i)
    return pi * acc / G


def rb_weights(logp, G, fmt="b64"):
    """E[N_tau | D]/G for the k = len(logp) distinct trajectories of a size-G i.i.d. sample (A Thm 5(b), sums to 1):
    w_i = [x^m] e^{q_i x} prod_{j!=i} phi(q_j x) / (G [x^m] prod_j phi(q_j x)), phi(y) = (e^y - 1)/y, m = G - k.
    Algorithm RBW (C §2): only ratios q_j = p_j/p_max matter; prescale sum q = min(m, RB_SUM_MAX); prefix/suffix
    truncated products of nonnegative series -- never the raw formula (prod p_j underflows).  Rel. err <=
    gamma_{2(k+1)m+2k} (+ one rounding per q).  binary64 range: m <= ~2400 on every tested family (cx3: the old
    power-of-two prescale returned NaN from m ~ 1090); outside it raises ValueError, never a silent NaN.
    fmt "b32"/"f7"/"e7": binary32 accumulation (for m <= RB_LOWP_MAX_M), output stored in the format."""
    store, _ = fmt_ops(fmt)
    lp = np.asarray(logp, np.float64)
    k, m = len(lp), G - len(lp)
    if m < 0:
        raise ValueError(f"rb_weights: k = {k} distinct trajectories cannot come from G = {G} samples")
    if m == 0:
        return store(np.full(k, 1.0 / G))
    dt = np.float32 if fmt != "b64" and m <= RB_LOWP_MAX_M else np.float64
    q = store(np.exp(lp - lp.max()))                             # ratios (data stage, Prop 5.2)
    q = q * ((0.5 * m if dt is np.float32 else min(m, RB_SUM_MAX)) / q.sum())
    n = np.arange(1, m + 1)
    phi = np.cumprod(np.c_[np.ones(k), q[:, None] / (n + 1)], axis=1).astype(dt)
    eps = np.cumprod(np.c_[np.ones(k), q[:, None] / n], axis=1).astype(dt)
    pre, suf = [np.r_[1.0, np.zeros(m)].astype(dt)], [np.r_[1.0, np.zeros(m)].astype(dt)]
    for j in range(k):
        pre.append(np.convolve(pre[-1], phi[j])[:m + 1])
        suf.append(np.convolve(suf[-1], phi[k - 1 - j])[:m + 1])
    num = np.array([np.dot(np.convolve(pre[i], eps[i])[:m + 1], suf[k - 1 - i][::-1]) for i in range(k)], dt)
    Z = float(pre[k][m])
    if not (np.isfinite(num).all() and np.isfinite(Z) and Z > (1e-250 if dt is np.float64 else 1e-30)):
        raise ValueError(f"rb_weights: m = G - k = {m} is outside the binary64 range of the series recurrence")
    return store(num.astype(np.float64) / (G * Z))


def ht_weights(logp, G):
    """Horvitz-Thompson weights p/(1 - (1-p)^G) for distinct trajectories (A Thm 6(b): unbiased, admissible; use as
    sum_{tau in D} w_tau (R_tau - b) S_tau).  1-(1-p)^G = -expm1(G log1p(-p)); -> 1/G as p -> 0 (tiny p: 1/G)."""
    p = np.exp(np.asarray(logp, np.float64))
    with np.errstate(divide="ignore"):
        P = -np.expm1(G * np.log1p(-p))
    return np.where(p > 1e-200, p / np.where(P > 0, P, 1.0), 1.0 / G)


def _psum(x, op):
    while x.shape[-1] > 1:
        if x.shape[-1] % 2:
            x = np.concatenate([x, np.zeros(x.shape[:-1] + (1,))], -1)
        x = op(x[..., 0::2] + x[..., 1::2])
    return x[..., 0]


def entropy_from_logits(z, fmt="b64"):
    """H(softmax(z)), last axis, Algorithm H (C §3): t = z - z_max, r = sum_{i!=i*} e^t, w = sum_{i!=i*} e^t (-t),
    H = log1p(r) + w/(1+r) (two nonnegative terms; the max logit's 1 never enters the log; pairwise sums): |H^ - H(t^)|
    <= gamma_{2 ceil(log2(K-1)) + 2 c_f + 4} H uniformly as H -> 0.  -inf logits are masked; an all -inf row gives 0."""
    store, op = fmt_ops(fmt)
    z = store(z)
    i = np.argmax(z, -1)[..., None]
    t = op(z - np.where((zm := np.take_along_axis(z, i, -1)) == -np.inf, 0.0, zm))
    e = op(np.exp(t))
    np.put_along_axis(e, i, 0.0, -1)
    r, w = _psum(e, op), _psum(op(e * -np.maximum(t, -1e300)), op)          # masked logits (-inf) give 0
    return store(op(op(np.log1p(r)) + op(w / op(1.0 + r))))


def clipped_entropy_shaping(A, H, alpha, kappa_clip):
    """A_{g,t} + min(alpha H_{g,t}, |A_g| / kappa_clip), entropy detached (Cheng et al. 2506.14758).  Mean update =
    sum_h pi(h) omega(h) grad_h with omega in [1 - 1/kappa_clip, 1 + 1/kappa_clip] for binary rewards (S.5): same
    zeros as grad J in tabular softmax; the unclipped bonus alone has zero mean.  alpha = 0: A, bit-identically."""
    H = np.asarray(H, np.float64)
    A = np.asarray(A, np.float64)
    A = np.broadcast_to(A if A.ndim == H.ndim else A[:, None], H.shape)
    if alpha == 0:
        return A.copy()
    assert kappa_clip > 1
    return A + np.minimum(alpha * H, np.abs(A) / kappa_clip)
