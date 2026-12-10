"""Reward-free energy-dispersion guard for node-credibility tree TD (E14; spec e14-theorist, PART_E14 Sec. 9):
    Z(h, n) = n/(n + K0) / (1 + C cv2(h))  <=>  k = K0 (1 + C cv2) + C n cv2  (impl/e11 Z = n/(n + k)),  1.5, 0.5
cv2(h) = CV_e(h)^2 of the logit-space score energy e(z) = |onehot(z) - p|^2, z ~ p = pi(.|h): 4 Var_p(p_z)/(1 - S2)^2 =
chi^2(p e/kappa || p) (binary fork (1-2q)^2/(q(1-q)), uniform 0, one-hot inf).  |b*(h) - V(h)| <= sigma_Q CV_e; guard
B caps Z cv2 < 1/C uniformly in n and G (target-term excess <= pi kappa sigma_Q^2/(G C), Prop E14.3).  The task's
guard A, k = k0 (1 + c cv2), is NOT shipped (worst case grows with G).  Exact, node-local (PART_E14 Sec. 6-7), k = 2
-> guard: searched worst case 1.336 / 1.718 / 2.289 / 2.904 -> 1.176 / 1.200 / 1.222 / 1.218 at G = 8 / 16 / 32 / 64
(excess cut 47.6 / 72.2 / 82.8 / 88.5 %); E9 early (B = 64) 0.8716 / 0.7829 -> 0.8774 / 0.7972 (95.5 / 93.4 % of the
gain kept; 97.5 / 94.6 % with this ancestor fallback, MC); E11-K1 adversary 1.299 -> 1.032; E11-K3 late worst 1.049 /
1.066 -> 1.046 / 1.058; E11-K4 loud 1.090 / 1.072 -> 1.048 / 1.038.  NOT a no-regression rule: own worst case 1.16-
1.22x LOO (cv2 = 0 forks, where the guard is k = K0; moderate cv2 at G >= 16).  Options: (2, 0.25) late-safe (<= k = 2
on 99-100 % of late batches, 91-92 % early gain), (2, 2) late-heavy.  Reads only the policy at h and counts: EXACTLY
unbiased in every format (E14.1).

LAYOUT (binding, kills/KILL-E11-structural-k.md, PART_E14 E14.1-radix): PER TREE TOKEN, never per radix node.  Tree
token i = token j of edge v (i = tok_off[v] + j, tok_off = [0, cumsum(seg)]) reads cv2_tok[i] = cv2 of ITS OWN
predicting distribution (sibling first tokens share the row of path(u)).  With impl/e11 ingredients (V_w, LOO_g from
impl/e9 tree_pairs):
    first token (j = 0): w = u, n = cnt[u] - 1; b_root if u is a root                           (impl/e11 bF)
    further (j >= 1):    w = v, n = cnt[v] - 1 if cnt[v] >= 2; else tail="counts" (default): w = u with the token's
                         own cv2 (b_root if u is a root); tail="carry": the first-token baseline (impl/e11 bR)
    b = V_w + aL (LOO - V_w) + zb (b_root - LOO),   (aL, zb) = impl/e11 cred_weights(n, G-1-n, k(cv2_tok[i], n))
c = 0 or cv2 = 0: impl/e11 tree_td_cred(k = k0) bit for bit (advantages and loss weights, every fmt, k0 > 0, both
tails); k0 = inf or cv2 = inf: b_root (default LOO); G < g_min: the same.  Biased (never do it): the lower node's cv2
or any per-edge aggregate for further tokens (8.2e-4 / 6.9e-4 |grad J|).  NaN cv2 -> b_root; k0, c, cv2 < 0 raise.

    cv2 = energy_cv2(logits)                                    # (..., M) -> (...), online V-tiled, 3 accumulators
    need = cv2_mask(parent, leaf, seg)                          # tree tokens whose cv2 is read (others: any value)
    cv2_tok = cv2_tok_from_branch(parent, seg, cv2_branch, cv2_rest)   # optional: per-node branch + CSR rest layout
    c_tok, adv = tree_td_energy(parent, leaf, R, seg, cv2_tok, k0=K0_E, c=C_E, b_root=None, fmt="b64", g_min=8)
    loss = -(1/B) sum_i c_tok[i] logp_tok[i]                    # c_tok already / G, one weight per distinct tree token
    adv = (pg, pv, Af, ep, et, Ae): first-token advantage per (sample, node) pair, and every further token as (pair
          ep, tree token et, Ae), pair-major; dense_advantages(adv, seg) -> (sample, tree token, A) per sample token.

Formats as impl/e11 (b64 | b32 | e7 | f7).  Cost on top of impl/e11: ~30 flops per (sample, further token)
(cred_weights + mix); energy_cv2 fuses into the log-softmax pass (4 extra flops per logit, 0.049 % of the LM head at
H = 4096); state (max, argmax, rest, s2, s3) per row, BLOCK_V = 8192 binary32 logits = 32 KiB per row tile, zero host
synchronisation.
"""
from __future__ import annotations

import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from e1_unbiased_baselines_shrinkage_tilt import fmt_ops  # noqa: E402
from e9_estimator_toolkit import DT, tree_pairs  # noqa: E402
from e11_tree_td_switch import G_MIN_CRED, K_CRED, _node_b, cred_weights, tree_td_cred  # noqa: E402,F401

K0_E = 1.5          # guard B count credibility Z_count = n/(n + K0); cv2 = 0 -> impl/e11 with K_CRED = K0_E
C_E = 0.5           # guard B strength: Z cv2 < 1/C; 0 -> impl/e11 tree_td_cred(k = K0_E) bit for bit
TAIL = "counts"     # unshared further tokens: node u with their own cv2 (spec); "carry": impl/e11 first-token baseline
BLOCK_V = 8192      # vocabulary tile of energy_cv2 (binary32: 32 KiB per row)


def energy_cv2(logits, block_v=BLOCK_V, dtype=np.float64):
    """CV_e^2 per row (last axis = vocabulary), one online pass over V-tiles (fused log-softmax schedule).  State per
    row: running max m, argmax value excluded, rest = sum_{z != argmax} e^{x_z - m}, s2, s3 (rescaled by a, a^2,
    a^3 when m grows; the old argmax entry joins the others).  Cancellation-free closed form (p_* = 1/Z, dl = rest/Z,
    T = s2/Z^2, S3 = s3/Z^3):  1 - S2 = p_* dl + (dl - T),  Var_p(p_z) = p_* (p_* dl - T)^2 + [S3 - 2 S2 T + S2^2 dl]_+.
    One-hot rows (1 - S2 = 0: the score is 0, any baseline is exact) and rows without a finite logit return inf (->
    LOO).  The streaming form 4 (S1 S3 - S2^2)/(S1^2 - S2)^2 (PART_E14 E14.0) cancels for near-one-hot rows."""
    x = np.asarray(logits)
    shp, V = x.shape[:-1], x.shape[-1]
    x = x.reshape(-1, V)
    n = x.shape[0]
    m = np.full(n, -np.inf, dtype)
    rest, s2, s3 = (np.zeros(n, dtype) for _ in range(3))
    with np.errstate(invalid="ignore", over="ignore"):
        for j in range(0, V, block_v):
            t = x[:, j:j + block_v].astype(dtype)
            ti = np.argmax(t, -1)
            tm = t[np.arange(n), ti]
            new = tm > m                                            # strict: the first maximum stays the argmax
            mn = np.where(new, tm, m)
            a = np.where(np.isfinite(m), np.exp(m - mn), 0.0).astype(dtype)
            e = np.exp(t - np.where(np.isfinite(mn), mn, 0.0)[:, None]).astype(dtype)
            e[np.arange(n)[new], ti[new]] = 0.0                     # the new argmax is not an "other"
            old = np.where(new, a, 0.0)                             # the old argmax (value 1 -> a) joins the others
            rest = rest * a + old + e.sum(-1)
            s2 = s2 * a * a + old * old + (e * e).sum(-1)
            s3 = s3 * a * a * a + old * old * old + (e * e * e).sum(-1)
            m = mn
        Z = 1.0 + rest
        pm, dl, T, S3 = 1.0 / Z, rest / Z, s2 / (Z * Z), s3 / (Z * Z * Z)
        S2 = pm * pm + T
        var = pm * (pm * dl - T) ** 2 + np.maximum(S3 - 2.0 * S2 * T + S2 * S2 * dl, 0.0)
        den = pm * dl + (dl - T)
        dd = np.where(den > 0, den, 1.0)
        cv2 = np.where((den > 0) & np.isfinite(m), 4.0 * (var / dd) / dd, np.inf)   # no den^2 underflow
    return cv2.astype(dtype).reshape(shp)


def guard_k(cv2, n, k0=K0_E, c=C_E):
    """Guard B: k = k0 (1 + c cv2) + c n cv2 (binary64), n = #other samples sharing the history.  c = 0 or cv2 = 0
    returns k0 exactly; cv2 = inf (c > 0) or k0 = inf -> inf."""
    if not (k0 >= 0 and c >= 0):
        raise ValueError("energy guard: need k0 >= 0 and c >= 0")
    cv2 = np.asarray(cv2, np.float64)
    if np.any(cv2 < 0):
        raise ValueError("energy guard: cv2 must be >= 0")
    cv2, n = np.broadcast_arrays(cv2, np.asarray(n, np.float64))
    if c == 0:
        return np.full(cv2.shape, float(k0))
    with np.errstate(invalid="ignore", over="ignore"):
        k = k0 * (1.0 + c * cv2) + c * n * cv2
        return np.where(cv2 == 0, float(k0), np.where(cv2 == np.inf, np.inf, k))


def cv2_mask(parent, leaf, seg, g_min=G_MIN_CRED, tail=TAIL):
    """Tree tokens whose cv2 is READ (others may hold anything, e.g. 0): first tokens of edges out of non-root nodes,
    further tokens of shared edges (cnt >= 2) and, for tail="counts", of unshared edges below a non-root node; groups
    with G >= g_min only.  Sibling first tokens share one logit row (h_u)."""
    par, seg = np.asarray(parent, np.int64), np.asarray(seg, np.int64)
    cnt, root = np.bincount(np.asarray(leaf, np.int64), minlength=len(par)).astype(np.int64), np.arange(len(par))
    for v in range(len(par) - 1, -1, -1):                            # pre-order: children after parents
        if par[v] >= 0:
            cnt[par[v]] += cnt[v]
    for v in range(len(par)):
        if par[v] >= 0:
            root[v] = root[par[v]]
    tok_off, m = np.r_[0, np.cumsum(seg)], np.zeros(int(seg.sum()), bool)
    v = np.flatnonzero((par >= 0) & (seg > 0) & (cnt[root] >= g_min))
    deep = par[np.maximum(par[v], 0)] >= 0
    m[tok_off[v][deep]] = True
    f = v[(cnt[v] >= 2) | (deep & (tail == "counts"))]
    j = np.repeat(f, seg[f] - 1)
    m[tok_off[j] + 1 + (np.arange(len(j)) - np.repeat(np.cumsum(seg[f] - 1) - (seg[f] - 1), seg[f] - 1))] = True
    return m


def energy_pairs(parent, leaf, R, seg, cv2_tok, k0=K0_E, c=C_E, b_root=None, fmt="b64", g_min=G_MIN_CRED, tail=TAIL):
    """Baselines: (pg, pv, bF, ep, et, be, cnt, root, tok_off, Rs).  bF: first-token baseline per (sample, node) pair;
    (ep, et, be): every further token (pair, tree token, baseline), pair-major with j ascending."""
    if tail not in ("counts", "carry"):
        raise ValueError(f"energy guard: unknown tail {tail!r}")
    store, _ = fmt_ops(fmt)
    par, leaf, seg = np.asarray(parent, np.int64), np.asarray(leaf, np.int64), np.asarray(seg, np.int64)
    tok_off, cv2_tok = np.r_[0, np.cumsum(seg)], np.asarray(cv2_tok, np.float64)
    if cv2_tok.shape != (int(tok_off[-1]),):
        raise ValueError(f"energy guard: cv2_tok must have sum(seg) = {int(tok_off[-1])} entries")
    guard_k(cv2_tok, 0.0, k0, c)                                      # validate (k0, c, cv2 >= 0)
    pg, pv, bF, bR, cnt, root, Rs = tree_pairs(par, leaf, R, None, fmt)  # V_u (bF), V_v (bR), default root LOO
    u = par[pv]
    top = par[u] < 0
    loo = np.zeros(len(leaf))
    loo[pg[top]] = bF[top]
    b0 = loo if b_root is None else store(np.asarray(b_root, np.float64))
    loo, b0 = loo[pg], b0[pg]
    G1 = cnt[root[leaf]][pg] - 1.0
    small = cnt[root[pv]] < g_min                                     # impl/e11 guard: b_root everywhere
    nu = cnt[u] - 1.0
    aF, zF = cred_weights(nu, G1 - nu, np.where(small, np.inf, guard_k(cv2_tok[tok_off[pv]], nu, k0, c)))
    bF2 = np.where(top, b0, _node_b(bF, loo, b0, aF, zF, store))
    nrest = np.maximum(seg[pv] - 1, 0)                                # every further token, pair-major
    ep = np.repeat(np.arange(len(pv)), nrest)
    et = tok_off[pv][ep] + 1 + (np.arange(len(ep)) - np.repeat(np.cumsum(nrest) - nrest, nrest))
    sh = cnt[pv][ep] >= 2
    use = sh | (~top[ep] & (tail == "counts"))                        # per-token weights; else carry bF2 (b0 at root)
    nn = np.where(sh, cnt[pv][ep] - 1.0, nu[ep])
    ke = np.where(small[ep], np.inf, guard_k(cv2_tok[et], nn, k0, c))
    aR, zR = cred_weights(nn, G1[ep] - nn, ke)
    be = np.where(use, _node_b(np.where(sh, bR[ep], bF[ep]), loo[ep], b0[ep], aR, zR, store), bF2[ep])
    return pg, pv, bF2, ep, et, be, cnt, root, tok_off, Rs


def tree_td_energy(parent, leaf, R, seg, cv2_tok, k0=K0_E, c=C_E, b_root=None, fmt="b64", pairs=True,
                   g_min=G_MIN_CRED, tail=TAIL):
    """Energy-guarded credibility tree TD on a radix forest in pre-order (parent[v] < v, roots -1, seg[v] tokens on the
    edge into v, roots 0; sample g ends at leaf[g]).  Returns c_tok (sum(seg),) loss weights (already / G) and, if
    pairs, adv = (pg, pv, Af, ep, et, Ae).  See the module docstring for the layout and the invariant."""
    dt = DT[fmt]
    if len(parent) == 0:
        e, z = np.zeros(0, dt), np.zeros(0, np.int64)
        return (e, (z, z, e, z, z, e)) if pairs else e
    _, op = fmt_ops(fmt)
    pg, pv, bF, ep, et, be, cnt, root, tok_off, Rs = energy_pairs(parent, leaf, R, seg, cv2_tok, k0, c, b_root, fmt,
                                                                  g_min, tail)
    Af, Ae = op(Rs[pg] - bF), op(Rs[pg][ep] - be)
    Gq = cnt[root[pv]]
    T = int(tok_off[-1])                                              # bins never mix first / further tokens, and
    c_tok = (np.bincount(tok_off[pv], Af / Gq, T) + np.bincount(et, Ae / Gq[ep], T)).astype(dt)   # follow pair order
    return (c_tok, (pg, pv, Af.astype(dt), ep, et, Ae.astype(dt))) if pairs else c_tok


def cv2_tok_from_branch(parent, seg, cv2_branch, cv2_rest):
    """e14-theorist's input layout -> cv2_tok: cv2_branch (V,) = cv2 of p(.|path(u)) at each node (read by the first
    tokens of u's child edges ONLY); cv2_rest = the cv2 of every further token, CSR over nodes in order
    (rest_ptr = [0, cumsum(max(seg - 1, 0))])."""
    par, seg = np.asarray(parent, np.int64), np.asarray(seg, np.int64)
    tok_off, nr = np.r_[0, np.cumsum(seg)], np.maximum(seg - 1, 0)
    out = np.zeros(int(tok_off[-1]))
    v = np.flatnonzero((par >= 0) & (seg > 0))
    out[tok_off[v]] = np.asarray(cv2_branch, np.float64)[par[v]]
    j = np.repeat(np.arange(len(seg)), nr)
    out[tok_off[j] + 1 + np.arange(len(j)) - np.repeat(np.cumsum(nr) - nr, nr)] = np.asarray(cv2_rest, np.float64)
    return out


def dense_advantages(adv, seg):
    """Expand adv to (sample, tree token, A) for every token of every sample (first tokens, then further tokens)."""
    pg, pv, Af, ep, et, Ae = adv
    tok_off = np.r_[0, np.cumsum(np.asarray(seg, np.int64))]
    return np.r_[pg, pg[ep]], np.r_[tok_off[pv], et], np.r_[Af, Ae]
