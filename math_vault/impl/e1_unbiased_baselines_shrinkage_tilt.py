"""Unbiased group baselines under endogenous lengths: inside-outside LOO, cross-fitted shrinkage, tilt-free
length normaliser  --  drop-in (THM-E1).      ghat = (1/N) sum_q sum_g sum_t (R_qg - b_qgt) s_qgt / D_qg

Every baseline / normaliser is computed by a graph that never reads sample g (nor context q for cross-context terms):
EXACTLY unbiased in binary64, binary32 and (1,8,7) alike (B Thm 1.1).  LOO sums: inside-outside tree (B §2, gamma_{2
ceil(log2 G) - 1}); sum-minus-self (biased for real rewards, broken in (1,8,7) at G = 1024) only where exact.  Groups
are CSR x[off[q]:off[q+1]] (empty, G = 1 allowed; `fill` where no other member exists).  fmt: "b64" | "b32" | "f7"
(every op rn_1_8_7 of the binary32 op, u = 2^-8) | "e7" (F7 storage of inputs/outputs, binary32 ops).

    b, D = loo_mean(R, off), length_normaliser(L, off)  # constant LOO (direct G <= 3, else tree); LOO mean length
    bLW, bAR = weighted_loo(R, L, off), at_risk_baseline(R, L, off)  # length-weighted LOO; (N, Tmax) at-risk set
    b   = ews_baseline(R, score_energy(...), off) # E5 v2 cross-fitted shrinkage (constant LOO below 32 contexts)
    m, c = crossfit_coeffs(R, off, "zeng")        # other (m, c) rules; shrink(loo_mean(R, off), m, c, off)
"""
from __future__ import annotations

import numpy as np

CROSSOVER_G = 4                                   # A §6: direct loop for G <= 3, monoid / tree for G >= 4
PREC = {"b64": 53, "b32": 24, "e7": 24, "f7": 8}  # significand bits of the ARITHMETIC format (exact-integer limit 2^p)


def rn_1_8_7(x):
    """Round-to-nearest-even binary32 -> (1,8,7) (bit trick, NaN preserved); same as verify/float_formats."""
    b = (x32 := np.ascontiguousarray(x, dtype=np.float32)).view(np.uint32)
    r = ((b + np.uint32(0x7FFF) + ((b >> np.uint32(16)) & np.uint32(1))) & np.uint32(0xFFFF0000)).view(np.float32)
    return np.where(np.isnan(x32), np.float32(np.nan), r)


_RD = {"b64": lambda x: np.asarray(x, np.float64),
       "b32": lambda x: np.asarray(x, np.float64).astype(np.float32).astype(np.float64),
       "f7": lambda x: rn_1_8_7(np.asarray(x, np.float64)).astype(np.float64).reshape(np.shape(x))}
_FMT = {"b64": ("b64", "b64"), "b32": ("b32", "b32"), "f7": ("f7", "f7"), "e7": ("f7", "b32")}


def fmt_ops(fmt):
    """(store, op) rounding maps for inputs/outputs and every op result (float64 carrier; Lemma 0.2 for f7)."""
    return _RD[_FMT[fmt][0]], _RD[_FMT[fmt][1]]


def _groups(off):
    n = np.diff(off := np.asarray(off, np.int64))
    return off, n, np.repeat(np.arange(len(n)), n)


def _pad(x, off):
    """CSR (N, ...) -> zero-padded (B, P, ...), P = max group size (adding an exact 0 never rounds)."""
    off, n, grp = _groups(off)
    col = np.arange(off[-1]) - off[:-1][grp]
    X = np.zeros((len(n), max(int(n.max(initial=0)), 1)) + x.shape[1:])
    X[grp, col] = x
    return X, grp, col


def _direct(X, op):
    """out[:, j] = sum_{i != j} X[:, i], left to right (G(G-2) flops; cheapest for G <= 3, bitwise = tree there)."""
    out = np.zeros_like(X)
    for j in range(X.shape[1]):
        for k, i in enumerate([i for i in range(X.shape[1]) if i != j]):
            out[:, j] = X[:, i] if k == 0 else op(out[:, j] + X[:, i])
    return out


def _sms(X, op):
    """Sum-minus-self (recursive total, 2G - 1 flops).  tau_g-free ONLY when every partial sum is exact."""
    T = X[:, 0]
    for i in range(1, X.shape[1]):
        T = op(T + X[:, i])
    return op(T[:, None] - X)


def _tree(X, op):
    """Inside-outside LOO along axis 1: up-sweep of pairwise sums, down-sweep out(child) = out(parent) + S(sibling).
    No partial sum on leaf j's path contains X[:, j]: exactly tau_g-free; 3P - 5 flops per group (P = 2^D)."""
    G, P = X.shape[1], 1 << (X.shape[1] - 1).bit_length()
    lev = [np.concatenate([X, np.zeros((X.shape[0], P - G) + X.shape[2:])], axis=1)]
    while lev[-1].shape[1] > 1:
        lev.append(op(lev[-1][:, 0::2] + lev[-1][:, 1::2]))
    out = np.zeros_like(lev[-1])
    for Y in lev[-2::-1]:
        o = np.empty_like(Y)
        o[:, 0::2] = op(out + Y[:, 1::2])
        o[:, 1::2] = op(out + Y[:, 0::2])
        out = o
    return out[:, :G]


def loo_flops(G, method):
    """Flops for all G leave-one-out sums of one group (the crossover guard compares these)."""
    P = 1 << max(G - 1, 0).bit_length()
    return {"direct": G * max(G - 2, 0), "sms": max(2 * G - 1, 0), "tree": max(3 * P - 5, 0)}[method]


def _loo(x, off, op, prec, method="auto"):
    X, grp, col = _pad(x, off)
    if method == "auto":
        exact = bool(np.all(x == np.round(x))) and np.abs(X).sum(1).max(initial=0.0) <= 2.0 ** prec
        method = "direct" if X.shape[1] < CROSSOVER_G else ("sms" if exact else "tree")
    return {"direct": _direct, "sms": _sms, "tree": _tree}[method](X, op)[grp, col]


def loo_sum(x, off, fmt="b64", method="auto"):
    """Per sample g: sum of x over the OTHER members of g's group.  x may carry trailing dims (N, ...)."""
    return _loo(fmt_ops(fmt)[0](x), off, fmt_ops(fmt)[1], PREC[fmt], method)


def loo_mean(R, off, fill=0.0, fmt="b64", method="auto"):
    """Constant LOO baseline Rbar_{-g}; `fill` for singleton groups."""
    store, op = fmt_ops(fmt)
    k = np.repeat(np.diff(off), np.diff(off)) - 1                   # number of others, exact integer
    s = _loo(store(R), off, op, PREC[fmt], method)
    return store(np.where(k > 0, op(s / op(np.maximum(k, 1))), fill))


def weighted_loo(R, w, off, fill=0.0, fmt="b64"):
    """sum_{h!=g} w_h R_h / sum_{h!=g} w_h (w >= 0).  w = L: length-weighted LOO; w = W: energy-weighted LOO (b^EW,
    target b* = E[R|S|^2]/E|S|^2).  `fill` where all other weights are 0.  Rel. err <= gamma_{4 ceil(log2 G)-2}."""
    store, op = fmt_ops(fmt)
    w = store(w)
    num, den = _loo(op(w * store(R)), off, op, PREC[fmt]), _loo(w, off, op, PREC[fmt])
    return store(np.where(den > 0, op(num / np.where(den > 0, den, 1.0)), fill))


def score_energy(logits, tokens, lengths):
    """W_g = sum_{t<L_g} (1 - 2 pi_t(z_t) + |pi_t|^2) = |S_g|^2 (S.6), forward only, as (sum_{z!=z_t} pi_z)^2 + sum_{z!=
    z_t} pi_z^2 (no cancellation).  logits (N, T, V), tokens (N, T) (padding arbitrary), lengths (N,); chunk over T."""
    z = np.asarray(logits, np.float64)
    p = np.exp(z - z.max(-1, keepdims=True))
    p /= p.sum(-1, keepdims=True)
    tok = np.clip(np.asarray(tokens, np.int64), 0, z.shape[-1] - 1)
    np.put_along_axis(p, tok[..., None], 0.0, axis=-1)
    Wt = p.sum(-1) ** 2 + (p * p).sum(-1)
    return (Wt * (np.arange(Wt.shape[1])[None, :] < np.asarray(lengths)[:, None])).sum(1)


def at_risk_baseline(R, L, off, fill=0.0, fmt="b64"):
    """b_{g,t} (t = 1..Tmax) = mean R over the other group members with L_h >= t; LOO mean if none is still running.
    A function of (t, tau_{-g}) only (Cor 1.3): exactly unbiased.  Returns (N, Tmax); entries t > L_g are unused."""
    (store, op), (off, n, grp) = fmt_ops(fmt), _groups(off)
    R, L = store(R), np.asarray(L, np.int64)
    alive = L[:, None] >= np.arange(1, int(L.max(initial=1)) + 1)[None, :]
    num = _loo(np.where(alive, R[:, None], 0.0), off, op, PREC[fmt])
    cnt = np.array([np.bincount(grp, a, len(n)) for a in alive.T], np.int64).T[grp] - alive   # exact count of others
    return store(np.where(cnt > 0, op(num / op(np.maximum(cnt, 1))), loo_mean(R, off, fill, fmt)[:, None]))


def _context_sums(R, off, W):
    """Additive per-context sums (B, 9): 0 [n>=1], 1 [n>=2], 2 n, 3 sum R, 4 mean, 5 mean^2, 6 v = sum (R - mean)^2 /
    (n(n-1)) (Zeng), 7 sum W, 8 sum WR."""
    off, n, grp = _groups(off)
    R, W = np.asarray(R, np.float64), (np.ones(len(R)) if W is None else np.asarray(W, np.float64))
    sR, sW, sWR = (np.bincount(grp, x, len(n)) for x in (R, W, W * R))
    mu = sR / np.maximum(n, 1)
    v = np.where(n >= 2, np.bincount(grp, (R - mu[grp]) ** 2, len(n)) / np.maximum(n * (n - 1), 1), 0.0)
    return np.c_[n >= 1, n >= 2, n, sR, mu, mu * mu, v, sW, sWR], n


def crossfit_coeffs(R, off, rule="loo", W=None):
    """Per-context (m_q, c_q) for b_qg = (1 - c_q) m_q + c_q LOO_qg from the OTHER contexts only (inside-outside tree
    over contexts): exactly unbiased, conditional risk of Thm 3.2; (0, 1) if no other context.  "loo" (0, 1); float c
    (pooled mean of the others, c), beats LOO iff 1 - c < 2 N1/Q (dominance); "pooled_ew" (sum WR / sum W, 0) (§3.8);
    "zeng" (2511.03710 eqs. 10, 13-16; minimises the UNWEIGHTED baseline MSE, can lose to LOO, S.6); callable rule(O),
    O = (B, 9) other-context sums.  The E5 rule has per-sample coefficients: `ews_coeffs` / `ews_baseline`."""
    S, n = _context_sums(R, off, W)
    O = _tree(S[None], _RD["b64"])[0]                               # other-context sums, never reads context q
    nb, one, zero = O[:, 0], np.ones(len(n)), np.zeros(len(n))
    t = O[:, 8] / np.where(O[:, 7] > 0, O[:, 7], 1.0)              # pooled energy-weighted mean of the others
    if callable(rule):
        m, c = rule(O)
    elif rule == "zeng":
        mbar = O[:, 4] / np.maximum(nb, 1)
        s, v = np.maximum(O[:, 5] / np.maximum(nb, 1) - mbar ** 2, 0.0), O[:, 6] / np.maximum(O[:, 1], 1)
        m, c = mbar, 1.0 - np.where(v + s > 0, nb / (nb + 1) * v / np.where(v + s > 0, v + s, 1.0), 0.0)
    else:
        m, c = ((zero, one) if rule == "loo" else (t, zero) if rule == "pooled_ew"
                else (O[:, 3] / np.maximum(O[:, 2], 1), one * float(rule)))
    ok = nb > 0
    return np.where(ok, m, 0.0), np.where(ok, c, 1.0)


def _e5():
    """The single EWS implementation: impl/e5_ews_crossfit_shrinkage.py (lazy import, since it imports this module)."""
    try:
        from . import e5_ews_crossfit_shrinkage as m
    except ImportError:
        import e5_ews_crossfit_shrinkage as m
    return m


def ews_coeffs(R, W, off, **kw):
    """E5 rule, delegated to impl/e5: (t_q (B,), lam_qg (N,)) for b = LOO + lam (t - LOO); kw n_min, z, r_out, fill
    (r_out=None: v1).  Coefficients read only the other samples of q and the other contexts: exactly unbiased."""
    _, lam, t = _e5().ews_baseline(R, W, off, **kw)
    return t, lam


def ews_baseline(R, W, off, fmt="b64", **kw):
    """Per-sample E5 baseline, delegated to impl/e5 (v2; LOO below 32 contexts).  Opt-in: refuted as a default (cx3)."""
    return _e5().ews_baseline(R, W, off, fmt, **kw)[0]


def shrink(b, m, c, off, form="A", fmt="b64"):
    """Per sample s = (1 - c_q) m_q + c_q b_g (B §3).  form "A" fl(fl(fl(1-c) m) + fl(c b)): |err| <= gamma_3 s always;
    form "B" fl(m + fl(c fl(b - m))): |err| <= u s + gamma_2 c |b - m|, better when b ~ m (1.03u vs 2.26u in f7)."""
    (store, op), grp = fmt_ops(fmt), _groups(off)[2]
    m, c, b = store(np.asarray(m, np.float64)[grp]), store(np.asarray(c, np.float64)[grp]), store(b)
    return store(op(op(op(1.0 - c) * m) + op(c * b)) if form == "A" else op(m + op(c * op(b - m))))


def dominance(G, p, bstar, eps, sig2, mu2, musum2=None):
    """Thm 3.4 (population moments per context, B >= 2): Risk(c) = Risk(1) + (1-c)[(1-c) Q - 2 N1] for fixed-c
    shrinkage to the cross-fitted grand mean.  Returns N1, Q, lam_grad = N1/Q (gradient-MSE-optimal 1 - c), lam_zeng
    (Zeng oracle, minimises the UNWEIGHTED baseline MSE), beats_loo(c) <=> (1-c)((1-c) Q - 2 N1) < 0 (c < 1: 1 - c <
    2 N1/Q).  musum2 = |sum mu_q|^2: shared-parameter covariance term."""
    p, bstar, eps, sig2, mu2 = (np.asarray(a, np.float64) for a in (p, bstar, eps, sig2, mu2))
    B = len(p)
    m, v = (p.sum() - p) / (B - 1), (sig2.sum() - sig2) / ((B - 1) ** 2 * G)
    N1 = float(np.sum(eps * (sig2 / (G - 1) - (p - bstar) * (m - p)) + mu2 / (G - 1)))
    Q = float(np.sum(eps * ((m - p) ** 2 + v + sig2 / (G - 1)) + mu2 / (G - 1)))
    Q += 0.0 if musum2 is None else (musum2 - mu2.sum()) / ((B - 1) ** 2 * G)
    v2, s2 = np.mean(sig2) / (G - 1), np.var(p, ddof=1)
    return {"N1": N1, "Q": Q, "lam_grad": N1 / Q, "lam_zeng": (B - 1) / B * v2 / (s2 + v2),
            "beats_loo": lambda c: (1 - np.asarray(c)) * ((1 - np.asarray(c)) * Q - 2 * N1) < 0}


def length_normaliser(L, off, mode="loo", biased=False, fill=1.0, fmt="b64"):
    """Divisor D_g of sample g's term.  "loo": mean length of the OTHER samples -- direction kept, context weight
    E[1/D_{-g}] (Thm 4b).  Biased (need biased=True): "inclusive" group mean incl. g, direction error O(1/G) and,
    failures 3x longer, easy/hard tilt (3G-2)/(G+2) (Thm 4d); "per_sample" L_g ascends E[R/L] - b grad E[1/L] (4a)."""
    if mode != "loo" and not biased:
        raise ValueError(f"normaliser {mode!r} tilts the gradient (THM-E1 Thm 4); pass biased=True to use it")
    store, op = fmt_ops(fmt)
    if mode in ("loo", "per_sample"):
        return loo_mean(L, off, fill, fmt) if mode == "loo" else store(L)
    return store(op(op(loo_sum(L, off, fmt) + store(L)) / op(np.maximum(np.repeat(np.diff(off), np.diff(off)), 1))))
