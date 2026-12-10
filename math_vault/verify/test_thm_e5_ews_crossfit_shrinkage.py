"""Gate-2 machine verification for THM-E5 — energy-weighted cross-fitted shrinkage baseline (EWS v1/v2).

Merged by coordinator math-swarm-3-stochastic-dynamical from self-contained part files (sources listed in the
PART banners below; colliding top-level helper names are prefixed with the part tag). Theory part: exact enumeration
(< 1e-11) plus one labelled fixed-seed Rao-Blackwellised MC check; precision part: exact rationals; implementation parts:
impl/e5_ews_crossfit_shrinkage.py against the theory reference (_e5_ews_baseline, defined in this file) and naive loops.
Run: pytest -q verify/test_thm_e5_ews_crossfit_shrinkage.py
"""
from __future__ import annotations


# ====================================================================================================
# PART [e5t]  (merged from scratch/coord-3/wave3/e5/test_e5_shrinkage.py)
# ====================================================================================================
"""E5 - gradient-MSE-optimal cross-fitted energy-weighted shrinkage baseline (EWS) for group policy gradients.

FINAL (wave 3).  References: v1 / v2 _e5_ews_baseline (r_out=None gives v1), v2.1 _e5_ews21_baseline, v2.2 (the opt-in rule)
_e5_ews22_baseline; default in training is constant LOO.  No rule here is claimed to dominate LOO (PART_E5 S-table rows 9, 13).

Machine verification for scratch/coord-3/wave3/e5/PART_E5.md.  Self-contained (helpers copied from the E1 test file
and prefixed _e5_); only verify/float_formats.py is imported, for the (1,8,7) rounding.  Every identity is checked by
EXACT enumeration (all B*G-tuples of a tabular softmax model, or exact binomial sums in the two-point world); the
fast-rate inequality is checked against exact Bayes risks.  One test is a fixed-seed Rao-Blackwellised Monte Carlo
regression check (conditional risks exact, only the other contexts are sampled), labelled as such.

Run:  pytest -q scratch/coord-3/wave3/e5/test_e5_shrinkage.py          (target < 6 s)
      python scratch/coord-3/wave3/e5/test_e5_shrinkage.py tables      (prints the PART_E5 tables; about 1-2 min)
"""

import itertools
import os
import sys
from math import comb, exp, sqrt

import numpy as np

_e5t_d = os.path.dirname(os.path.abspath(__file__))
while not os.path.exists(os.path.join(_e5t_d, "verify", "float_formats.py")):
    _e5t_d = os.path.dirname(_e5t_d)
sys.path.insert(0, os.path.join(_e5t_d, "verify"))
from float_formats import rn_1_8_7  # noqa: E402

TOL_BIAS = 1e-12
TOL_VAR = 1e-11
N_MIN_OTHER = 31          # v2 default: rule active only when the batch has B >= 32 contexts (v1 used 63)
N_MIN_V1 = 63             # v1 default (B >= 64), kept for comparison
Z_GUARD = 1.645           # one-sided 95 % guard on the gain coefficient N1
R_OUT = 4.0               # v2 energy-outlier fallback: lam_{q,g} = 0 if mean W of the other samples of q > R_OUT * wbar_{-q}
C_NEAR = 2.0              # v2.2 peer-plausibility gate: |t - LOO_g| <= C_NEAR * sqrt(LOO_g (1 - LOO_g)/(G-1)), or peers' energy tilt toward t


# ============================================================================== tabular softmax model (from E1)
class _e5_Tab:
    """Tabular softmax sequence model: tokens 0..n_tok-1 and STOP; trajectory ends at STOP or after L_max actions."""

    def __init__(self, n_tok, L_max, logits=None, seed=0, scale=1.0):
        self.n_tok, self.L_max, self.nA, self.STOP = n_tok, L_max, n_tok + 1, n_tok
        self.hist = [h for k in range(L_max) for h in itertools.product(range(n_tok), repeat=k)]
        self.hidx = {h: i for i, h in enumerate(self.hist)}
        self.nH = len(self.hist)
        self.d = self.nH * self.nA
        if logits is None:
            logits = scale * np.random.default_rng(seed).standard_normal((self.nH, self.nA))
        self.set_logits(logits)

    def set_logits(self, logits):
        self.logits = np.asarray(logits, dtype=float).reshape(self.nH, self.nA)
        P = np.exp(self.logits - self.logits.max(axis=1, keepdims=True))
        self.P = P / P.sum(axis=1, keepdims=True)
        trajs = []
        for k in range(self.L_max):
            for h in itertools.product(range(self.n_tok), repeat=k):
                trajs.append([(self.hidx[h[:t]], h[t]) for t in range(k)] + [(self.hidx[h], self.STOP)])
        for h in itertools.product(range(self.n_tok), repeat=self.L_max):
            trajs.append([(self.hidx[h[:t]], h[t]) for t in range(self.L_max)])
        self.trajs, self.n = trajs, len(trajs)
        self.prob = np.ones(self.n)
        self.L = np.zeros(self.n, dtype=int)
        self.S = np.zeros((self.n, self.d))
        self.Wfwd = np.zeros(self.n)                      # forward score energy sum_t (1 - 2 pi_t(z_t) + |pi_t|^2)
        for i, steps in enumerate(trajs):
            self.L[i] = len(steps)
            for hi, a in steps:
                self.prob[i] *= self.P[hi, a]
                self.S[i, hi * self.nA:(hi + 1) * self.nA] -= self.P[hi]
                self.S[i, hi * self.nA + a] += 1.0
                self.Wfwd[i] += 1.0 - 2.0 * self.P[hi, a] + (self.P[hi] ** 2).sum()
        self.S2 = (self.S ** 2).sum(axis=1)


def _e5_basic(model, R, W=None):
    """Exact per-context constants; W defaults to the true score energy |S|^2."""
    W = model.S2 if W is None else W
    pr = model.prob
    p = pr @ R
    mu = (pr * R) @ model.S
    eps = pr @ W
    bstar = (pr * R) @ W / eps
    return dict(p=p, mu=mu, mu2=mu @ mu, ES2=eps, bstar=bstar, sig2=pr @ (R - p) ** 2,
                Vstar=pr @ ((R - bstar) ** 2 * W) - mu @ mu, covRW=pr @ (R * W) - p * eps)


def _e5_tuples(n, G):
    return np.indices((n,) * G).reshape(G, -1)


# ============================================================================== two-point (root-stop) world (from E1)
def _e5_mom_A(p, f=1.0):
    """Type A: R = 1{stop at root}; success energy e1, failure energy e0 (deterministic given R)."""
    e1, e0 = 1.5 * (1 - p) ** 2, 0.5 + 1.5 * p * p + f
    ES2 = p * e1 + (1 - p) * e0
    return dict(p=p, e1=e1, e0=e0, ES2=ES2, bstar=p * e1 / ES2, sig2=p * (1 - p), mu2=1.5 * p * p * (1 - p) ** 2,
                Vstar=p * (1 - p) * e0 * e1 / ES2 - 1.5 * p * p * (1 - p) ** 2)


def _e5_mom_B(p, f=1.0):
    """Type B = type A with R -> 1 - R (success is the LONG outcome)."""
    a = _e5_mom_A(1 - p, f)
    return dict(p=p, e1=a['e0'], e0=a['e1'], ES2=a['ES2'], bstar=1 - a['bstar'], sig2=a['sig2'], mu2=a['mu2'],
                Vstar=a['Vstar'])


def _e5_mom_u2(L, depth, nsucc):
    """No-endogeneity context: 2 uniform tokens, exactly L steps, R = 1{first `depth` bits read as binary < nsucc}.
    |S|^2 = L/2 pathwise (b* = p).  |mu|^2 = sum_h P(h)^2 sum_a p(a|h)^2 (Q(h,a) - V(h))^2 (tabular coordinates)."""
    def V(pre):
        k = len(pre)
        lo = (int("".join(map(str, pre)), 2) << (depth - k)) if k else 0
        return max(0, min(lo + (1 << (depth - k)), nsucc) - lo) / (1 << (depth - k))
    mu2 = sum((0.5 ** k) ** 2 * 0.25 * (V(h + (a,)) - V(h)) ** 2
              for k in range(depth) for h in itertools.product((0, 1), repeat=k) for a in (0, 1))
    p = nsucc / 2 ** depth
    return dict(p=p, e1=L / 2, e0=L / 2, ES2=L / 2, bstar=p, sig2=p * (1 - p), mu2=mu2, Vstar=L / 2 * p * (1 - p) - mu2)


def _e5_binom(n, p):
    return np.array([comb(n, k) * p ** k * (1 - p) ** (n - k) for k in range(n + 1)])


def _e5_cond_risk(G, mo, a, c):
    """G * E[|ghat_q - mu_q|^2 | a, c] for b = a + c * LOO-mean, (a, c) independent of context q (E1 Thm 3.1/3.2)."""
    return (mo['Vstar'] + mo['ES2'] * ((a + c * mo['p'] - mo['bstar']) ** 2 + c * c * mo['sig2'] / (G - 1))
            + c * c * mo['mu2'] / (G - 1))


# ============================================================================== the EWS rule
def _e5_loo_sum(X):
    """Sum over the OTHER samples (axis 0) by exclusive prefix + suffix: a function of the other samples only."""
    pre = np.concatenate([np.zeros_like(X[:1]), np.cumsum(X, axis=0)[:-1]], axis=0)
    suf = np.concatenate([np.cumsum(X[::-1], axis=0)[::-1][1:], np.zeros_like(X[:1])], axis=0)
    return pre + suf


def _e5_stats_from_samples(R, W, c=0.0):
    """Per-context statistics (10 scalars + the sample count ng) from a context's samples R, W of shape (G, ...).
    LOO by prefix + suffix (a function of the other samples only).  c is a data-independent shift (fp3, FP_E5 Sec. 4):
    s2, s3, be are taken about a = LOO - c, which removes the cancellation of the expanded square Q when LOO ~ t ~ c;
    c = 0 is the unshifted form.  Exact arithmetic does not depend on c."""
    G = R.shape[0]
    pre = np.concatenate([np.zeros_like(R[:1]), np.cumsum(R, axis=0)[:-1]], axis=0)
    suf = np.concatenate([np.cumsum(R[::-1], axis=0)[::-1][1:], np.zeros_like(R[:1])], axis=0)
    loo = (pre + suf) / (G - 1)
    d = W * (R - loo)
    a = loo - c
    al, be = d.sum(0), (d * a).sum(0)
    return np.stack([np.ones_like(al), W.sum(0), (W * R).sum(0), (W * a).sum(0), (W * a * a).sum(0),
                     al, be, al * al, al * be, be * be, np.full_like(al, G)])


def _e5_stats_tp(G, mo, k):
    """The same 11 statistics in the two-point world, as a function of the success count k (W = e_R)."""
    k = np.asarray(k, dtype=float)
    e1, e0, l1, l0 = mo['e1'], mo['e0'], (k - 1) / (G - 1), k / (G - 1)
    n1, n0 = k, G - k
    al = n1 * e1 * (1 - l1) - n0 * e0 * l0
    be = n1 * e1 * (1 - l1) * l1 - n0 * e0 * l0 * l0
    return np.stack([np.ones_like(k), n1 * e1 + n0 * e0, n1 * e1, n1 * e1 * l1 + n0 * e0 * l0,
                     n1 * e1 * l1 ** 2 + n0 * e0 * l0 ** 2, al, be, al * al, al * be, be * be, np.full_like(k, G)])


def _e5_rule(E, n_min=N_MIN_OTHER, z=Z_GUARD, t_fixed=None, lam_max=1.0, c=0.0):
    """EWS coefficient from the EXCLUSIVE sums E (10, ...) of the other contexts.  Returns (lam, t); the baseline is
    b_g = LOO_g + lam (t - LOO_g), i.e. (a, c) = (lam t, 1 - lam).  z = None disables the CI guard; t_fixed replaces
    the pooled energy-weighted target by a constant (used for the fixed-target theorem)."""
    cnt, s0, s1, s2, s3, al, be, al2, ab, be2 = E[:10]
    active = (cnt >= n_min) & (s0 > 0)
    t = np.where(s0 > 0, s1 / np.where(s0 > 0, s0, 1.0), 0.0) if t_fixed is None else np.full(np.shape(s0), t_fixed)
    tau = t - c                                    # c = 0: tau = t (unshifted statistics)
    N = tau * al - be
    Q = tau * tau * s0 - 2 * tau * s2 + s3
    ok = active & (Q > 0)
    if z is not None:
        n = np.maximum(cnt, 2.0)
        var = np.maximum(tau * tau * al2 - 2 * tau * ab + be2 - N * N / n, 0.0) / (n - 1)
        ok = ok & (cnt >= 2) & (N > z * np.sqrt(n * var))
    lam = np.where(ok, np.clip(N / np.where(Q > 0, Q, 1.0), 0.0, lam_max), 0.0)
    return lam, np.where(active, t, 0.0)


def _e5_exclusive(stats, add=np.add):
    """Exclusive prefix + suffix sums over the context axis (axis 1): E_q = pre_{<q} + suf_{>q}; each E_q is a
    function of the OTHER contexts only, also after rounding (never total-minus-self)."""
    B = stats.shape[1]
    zero = np.zeros_like(stats[:, 0])
    pre, suf = [zero], [zero]
    for q in range(B - 1):
        pre.append(add(pre[-1], stats[:, q]))
        suf.append(add(suf[-1], stats[:, B - 1 - q]))
    suf = suf[::-1]
    return np.stack([add(pre[q], suf[q]) for q in range(B)], axis=1)


def _e5_ews_baseline(R, W, n_min=N_MIN_OTHER, z=Z_GUARD, r_out=R_OUT, dt=np.float64, store187=False, c=0.0):
    """Reference implementation on a (B, G) batch: returns (b, lam_per_sample, t).  Coefficient path in dt.
    r_out = None gives v1 (one coefficient per context); otherwise v2: sample g of context q falls back to plain LOO
    when the mean energy of the OTHER samples of q exceeds r_out * (mean per-sample energy of the other contexts)."""
    R, W = np.asarray(R, dt), np.asarray(W, dt)
    if store187:
        R, W = rn_1_8_7(R).astype(dt), rn_1_8_7(W).astype(dt)
    G = R.shape[1]
    st = _e5_stats_from_samples(R.T, W.T, c=dt(c)).astype(dt)     # (11, B)
    E = _e5_exclusive(st)
    lam, t = _e5_rule(E, n_min=n_min, z=z, c=dt(c))
    loo = _e5_loo_sum(R.T).T / dt(G - 1)
    lam_s = np.broadcast_to(lam[:, None], R.shape).astype(dt)
    if r_out is not None:
        wloo = _e5_loo_sum(W.T).T / dt(G - 1)
        wbar = np.where(E[10] > 0, E[1] / np.where(E[10] > 0, E[10], 1), 0.0).astype(dt)
        lam_s = np.where(wloo > dt(r_out) * wbar[:, None], dt(0), lam_s)
    b = loo + lam_s * (t[:, None].astype(dt) - loo)
    return b, lam_s, t


def _e5_stratum(loo, G):
    """LOO-measurable stratum of a sample: rint(LOO (G-1)) in 0..G-1 (= successes among the other G-1 samples for
    binary rewards; a G-bin quantisation of LOO for real rewards)."""
    return np.clip(np.rint(loo * (G - 1)), 0, G - 1).astype(int)


def _e5_ews3_baseline(R, W, n_min=N_MIN_OTHER, z=Z_GUARD, r_out=R_OUT, dt=np.float64, c=0.0):
    """EWS v3 on a (B, G) batch: the cross-fitted coefficient is fitted separately for every LOO stratum s
    (other contexts' samples with the same stratum), lam_{q,g} = lam_{q, s(g)}, then the v2 energy gate.
    Returns (b, lam_per_sample, t)."""
    R, W = np.asarray(R, dt), np.asarray(W, dt)
    B, G = R.shape
    loo = _e5_loo_sum(R.T).T / dt(G - 1)
    strat = _e5_stratum(loo, G)
    st = _e5_stats_from_samples(R.T, W.T, c=dt(c)).astype(dt)
    E = _e5_exclusive(st)
    t = np.where(E[1] > 0, E[2] / np.where(E[1] > 0, E[1], 1), 0.0).astype(dt)
    a = loo - dt(c)
    d = W * (R - loo)
    per = np.zeros((8, G, B), dt)                       # per context, per stratum
    for sidx in range(G):
        m = (strat == sidx).astype(dt)
        al, be = (m * d).sum(1), (m * d * a).sum(1)
        per[:, sidx] = np.stack([(m * W).sum(1), (m * W * a).sum(1), (m * W * a * a).sum(1), al, be,
                                 al * al, al * be, be * be])
    Es = np.stack([_e5_exclusive(per[:, sidx]) for sidx in range(G)], axis=1)    # (8, G, B)
    s0, s2, s3, al, be, al2, ab, be2 = Es
    n = E[0][None, :]
    tau = (t - dt(c))[None, :]
    N = tau * al - be
    Q = tau * tau * s0 - 2 * tau * s2 + s3
    ok = (n >= n_min) & (Q > 0)
    if z is not None:
        nn = np.maximum(n, 2)
        var = np.maximum(tau * tau * al2 - 2 * tau * ab + be2 - N * N / nn, 0) / (nn - 1)
        ok &= (n >= 2) & (N > z * np.sqrt(nn * var))
    lam_s = np.where(ok, np.clip(N / np.where(Q > 0, Q, 1), 0, 1), 0.0)          # (G strata, B)
    lam = lam_s[strat, np.arange(B)[:, None]]                                    # (B, G samples)
    if r_out is not None:
        wloo = _e5_loo_sum(W.T).T / dt(G - 1)
        wbar = np.where(E[10] > 0, E[1] / np.where(E[10] > 0, E[10], 1), 0.0)
        lam = np.where(wloo > dt(r_out) * wbar[:, None], 0.0, lam)
    lam = lam.astype(dt)
    return loo + lam * (t[:, None] - loo), lam, t


def _e5_peer_gate(R, W, t, G):
    """v2.2 peer-plausibility gate on a (B, G) batch (functions of the peers and of t only): True where shrinking toward t
    is allowed for a sample with MIXED peers: the peers' energy-weighted mean lies on the t side of LOO (endogeneity points
    to t), or t is within C_NEAR binomial standard errors of LOO."""
    loo = _e5_loo_sum(R.T).T / (G - 1)
    sw, swr = _e5_loo_sum(W.T).T, _e5_loo_sum((W * R).T).T
    ew = np.where(sw > 0, swr / np.where(sw > 0, sw, 1), loo)
    se = np.sqrt(np.maximum(loo * (1 - loo), 0) / (G - 1))
    dt_ = t[:, None] - loo
    return (dt_ * (ew - loo) > 0) | (np.abs(dt_) <= C_NEAR * se)


def _e5_ews22_baseline(R, W, n_min=N_MIN_OTHER, z=Z_GUARD, r_out=R_OUT, dt=np.float64, split=0.5):
    """EWS v2.2 = v2.1 plus the peer-plausibility gate on samples with mixed peers.  Returns (b, lam, t)."""
    R, W = np.asarray(R, dt), np.asarray(W, dt)
    B, G = R.shape
    _, lam, t = _e5_ews21_baseline(R, W, n_min=n_min, z=z, r_out=r_out, dt=dt, split=split)
    pmin = np.stack([np.delete(R, g, axis=1).min(1) for g in range(G)], axis=1)
    pmax = np.stack([np.delete(R, g, axis=1).max(1) for g in range(G)], axis=1)
    mixed = pmin != pmax
    lam = np.where(mixed & ~_e5_peer_gate(R, W, t, G), dt(0), lam)
    loo = _e5_loo_sum(R.T).T / dt(G - 1)
    return loo + lam * (t[:, None] - loo), lam, t


def _e5_strata_tp(G, o, k):
    """Two-point world: per stratum s (rows) the per-context sums s0, s1 (W-weighted) of samples with K_{-g} = s."""
    k = np.asarray(k, float)
    S0 = np.zeros((G,) + k.shape)
    S1 = np.zeros((G,) + k.shape)
    for sidx in range(G):
        succ = (k - 1 == sidx) * k * o['e1']
        S0[sidx] = succ + (k == sidx) * (G - k) * o['e0']
        S1[sidx] = succ
    return S0, S1


def _e5_ews3_f(G, mo, oth, ks, E, n_min, z, r_out, return_lam=False):
    """v3 baseline table f(K) (M, G) for the excluded context mo in the two-point world (or its lam table)."""
    n = len(oth)
    t = E[2] / E[1]
    ss = [_e5_strata_tp(G, o, ks[i]) for i, o in enumerate(oth)]
    S0 = np.stack([x for x, _ in ss], axis=1)                                     # (G, n, M)
    S1 = np.stack([y for _, y in ss], axis=1)
    ell = np.arange(G) / (G - 1)
    X = (t[None, None, :] - ell[:, None, None]) * (S1 - ell[:, None, None] * S0)
    N = X.sum(1)
    Q = (t[None, :] - ell[:, None]) ** 2 * S0.sum(1)
    ok = (Q > 0) & (n >= n_min)
    if z is not None:
        var = np.maximum((X ** 2).sum(1) - N ** 2 / n, 0) / max(n - 1, 1)
        ok &= (n >= 2) & (N > z * np.sqrt(n * var))
    lam = np.where(ok, np.clip(N / np.where(Q > 0, Q, 1), 0, 1), 0.0).T          # (M, G), column = stratum K
    if r_out is not None:
        K = np.arange(G)
        wloo = (K * mo['e1'] + (G - 1 - K) * mo['e0']) / (G - 1)
        lam = np.where(wloo[None, :] > r_out * (E[1] / E[10])[:, None], 0.0, lam)
    if return_lam:
        return lam
    return ell[None, :] + lam * (t[:, None] - ell[None, :])


def _e5_ews21_baseline(R, W, n_min=N_MIN_OTHER, z=Z_GUARD, r_out=R_OUT, dt=np.float64, split=0.5):
    """EWS v2.1 on a (B, G) batch: v2, plus an all-equal-peers gate.  A sample whose G-1 peers all have the same
    reward v gets lam_{q,g} = min(lam^{v2}_{q,g}, lam^{ext}_{q,s}), where s = [v > split] and lam^{ext}_{q,s} is the
    cross-fitted coefficient fitted only on the other contexts' samples with all-equal peers in the same stratum s
    (same N/Q/CI formulas).  Returns (b, lam_per_sample, t)."""
    R, W = np.asarray(R, dt), np.asarray(W, dt)
    B, G = R.shape
    _, lam2, t = _e5_ews_baseline(R, W, n_min=n_min, z=z, r_out=r_out, dt=dt)
    loo = _e5_loo_sum(R.T).T / dt(G - 1)
    pmin = np.stack([np.delete(R, g, axis=1).min(1) for g in range(G)], axis=1)
    pmax = np.stack([np.delete(R, g, axis=1).max(1) for g in range(G)], axis=1)
    alleq = pmin == pmax
    strat = np.where(alleq, np.where(pmin > split, 2, 1), 0)                  # 0 mixed, 1 all-equal low, 2 high
    st = _e5_stats_from_samples(R.T, W.T).astype(dt)
    E = _e5_exclusive(st)
    d = W * (R - loo)
    lam = np.array(lam2, dt)
    for sidx in (1, 2):
        m = (strat == sidx).astype(dt)
        al, be = (m * d).sum(1), (m * d * loo).sum(1)
        per = np.stack([(m * W).sum(1), (m * W * loo).sum(1), (m * W * loo * loo).sum(1), al, be,
                        al * al, al * be, be * be])
        s0, s2, s3, al, be, al2, ab, be2 = _e5_exclusive(per)
        n = E[0]
        N = t * al - be
        Q = t * t * s0 - 2 * t * s2 + s3
        ok = (n >= n_min) & (Q > 0)
        if z is not None:
            nn = np.maximum(n, 2)
            var = np.maximum(t * t * al2 - 2 * t * ab + be2 - N * N / nn, 0) / (nn - 1)
            ok &= (n >= 2) & (N > z * np.sqrt(nn * var))
        lext = np.where(ok, np.clip(N / np.where(Q > 0, Q, 1), 0, 1), 0.0).astype(dt)
        lam = np.where(strat == sidx, np.minimum(lam, lext[:, None]), lam)
    return loo + lam * (t[:, None] - loo), lam, t


# ============================================================================== exact aggregate risks (two-point world)
def _e5_N1Q_plain(G, moms):
    """Thm 3.4 (E1) coefficients for the plain-mean target: Risk(lam) = Risk(LOO) - 2 lam N1 + lam^2 Q."""
    B = len(moms)
    N1 = Q = 0.0
    for q, mo in enumerate(moms):
        oth = [moms[r] for r in range(B) if r != q]
        m = np.mean([o['p'] for o in oth])
        vm = sum(o['sig2'] for o in oth) / ((B - 1) ** 2 * G)
        N1 += mo['ES2'] * (mo['sig2'] / (G - 1) - (mo['p'] - mo['bstar']) * (m - mo['p'])) + mo['mu2'] / (G - 1)
        Q += mo['ES2'] * ((m - mo['p']) ** 2 + vm + mo['sig2'] / (G - 1)) + mo['mu2'] / (G - 1)
    return N1, Q


def _e5_zeng_lam_oracle(G, moms):
    B = len(moms)
    v2 = np.mean([mo['sig2'] for mo in moms]) / (G - 1)
    s2 = np.var([mo['p'] for mo in moms], ddof=1)
    return (B - 1) / B * v2 / (s2 + v2)


def _e5_risk_fK(G, mo, f):
    """Exact G * E[|ghat_q - mu_q|^2 | F_{-q}] in the two-point world for a LOO-type baseline b_g = f(K_{-g}),
    K_{-g} = successes among the other G - 1 samples of the context (E1 Sec. 2.7 / Thm 2.3):
    V* + eps E(f(K) - b*)^2 + (G-1) |mu|^2 E(f(K'+1) - f(K'))^2,  K ~ Bin(G-1, p), K' ~ Bin(G-2, p).  f: (..., G)."""
    return (mo['Vstar'] + mo['ES2'] * ((f - mo['bstar']) ** 2 @ _e5_binom(G - 1, mo['p']))
            + (G - 1) * mo['mu2'] * ((np.diff(f, axis=-1) ** 2) @ _e5_binom(G - 2, mo['p'])))


def _e5_affine_f(G, a, c):
    return np.asarray(a)[..., None] + np.asarray(c)[..., None] * np.arange(G) / (G - 1)


def _e5_tp_arrays(G, mo, k):
    """Per-context additive arrays in the two-point world (success count k): the 11 EWS statistics, the all-equal-peer
    strata (s0, a, a^2) for K_{-g} = 0 (ell = 0) and K_{-g} = G-1 (ell = 1), a = sum W (R - ell), and Zeng's (ph, ph^2,
    ph(1-ph))."""
    k = np.asarray(k, dtype=float)
    st = _e5_stats_tp(G, mo, k)
    s0a = (k == 1) * mo['e1'] + (k == 0) * G * mo['e0']
    a0 = (k == 1) * mo['e1']
    s0b = (k == G) * G * mo['e1'] + (k == G - 1) * mo['e0']
    a1 = -1.0 * (k == G - 1) * mo['e0']
    ext = np.stack([s0a, a0, a0 * a0, s0b, a1, a1 * a1])
    ph = k / G
    return st, ext, np.stack([ph, ph * ph, ph * (1 - ph)])


def _e5_rules_core(G, mo, E, X6, Z3, n, n_min, z, r_out):
    """Baseline tables f(K) (M, G) of every compared rule for one excluded context mo, from the SUMS over the n other
    contexts of the per-context arrays of _e5_tp_arrays (E: 11 stats, X6: strata, Z3: Zeng)."""
    out = {}
    nc = n + 1
    mbar = Z3[0] / n
    v = Z3[2] / n / (G - 1)
    s_ = np.maximum(Z3[1] / n - mbar * mbar, 0.0)
    lam = np.where(v + s_ > 0, (nc - 1) / nc * v / np.where(v + s_ > 0, v + s_, 1.0), 0.0)
    out['zeng_plugin'] = _e5_affine_f(G, lam * mbar, 1 - lam)
    t = E[2] / E[1]
    out['pooled_ew'] = _e5_affine_f(G, t, np.zeros_like(t))
    lam, t = _e5_rule(E, n_min=1, z=None)
    out['ews_raw'] = _e5_affine_f(G, lam * t, 1 - lam)
    lam, t = _e5_rule(E, n_min=N_MIN_V1, z=z)
    out['ews1'] = _e5_affine_f(G, lam * t, 1 - lam)
    lam, t = _e5_rule(E, n_min=n_min, z=z)
    K = np.arange(G)
    wloo = (K * mo['e1'] + (G - 1 - K) * mo['e0']) / (G - 1)                  # mean energy of the other samples
    wbar = E[1] / E[10]
    lam_s = np.where(wloo[None, :] > r_out * wbar[:, None], 0.0, lam[:, None])
    ph = K / (G - 1)
    out['ews'] = ph[None, :] + lam_s * (t[:, None] - ph[None, :])
    lam21 = lam_s.copy()
    for j, ell, (S0, A, A2) in ((0, 0.0, X6[0:3]), (G - 1, 1.0, X6[3:6])):   # all-equal peers: K_{-g} = 0 or G-1
        dt_ = t - ell
        N, Q = dt_ * A, dt_ * dt_ * S0
        ok = (Q > 0) & (n >= n_min)
        if z is not None:
            var = np.maximum(dt_ * dt_ * A2 - N * N / n, 0.0) / max(n - 1, 1)
            ok &= (n >= 2) & (N > z * np.sqrt(n * var))
        lext = np.where(ok, np.clip(N / np.where(Q > 0, Q, 1.0), 0.0, 1.0), 0.0)
        lam21[:, j] = np.minimum(lam21[:, j], lext)
    out['ews21'] = ph[None, :] + lam21 * (t[:, None] - ph[None, :])
    den = K * mo['e1'] + (G - 1 - K) * mo['e0']
    ew = np.where(den > 0, K * mo['e1'] / np.where(den > 0, den, 1.0), ph)     # peers' energy-weighted mean
    se = np.sqrt(ph * (1 - ph) / (G - 1))
    dt_ = t[:, None] - ph[None, :]
    allow = (dt_ * (ew - ph)[None, :] > 0) | (np.abs(dt_) <= C_NEAR * se[None, :])
    allow[:, 0] = allow[:, G - 1] = True                                       # all-equal peers: v2.1 cap only
    out['ews22'] = ph[None, :] + np.where(allow, lam21, 0.0) * dt_
    return out


def _e5_rules_from_others(G, mo, oth, ks, n_min, z, r_out=R_OUT):
    """Baseline tables f(K) (shape (M, G), K = successes among the other G-1 samples of context q) of every compared
    data-driven rule for one excluded context mo, vectorised over draws.  oth: moments of the other contexts;
    ks: (B-1, M) success counts of the other contexts."""
    arr = [_e5_tp_arrays(G, o, ks[i]) for i, o in enumerate(oth)]
    E = sum(a[0] for a in arr)
    X6 = sum(a[1] for a in arr)
    Z3 = sum(a[2] for a in arr)
    return _e5_rules_core(G, mo, E, X6, Z3, len(oth), n_min, z, r_out)


RULES = ('zeng_plugin', 'pooled_ew', 'ews_raw', 'ews1', 'ews', 'ews21', 'ews22')


def _e5_aggregate(G, moms, n_min=N_MIN_OTHER, z=Z_GUARD, M=None, seed=0, exact_max=6000, r_out=R_OUT):
    """sum_q G * E|ghat_q - mu_q|^2 (disjoint parameter blocks) for constant LOO, the fixed-coefficient oracles and
    the data-driven rules ('ews1' = v1 default, 'ews' = v2 default).  Exact (enumeration of the other contexts'
    counts) when (G+1)^(B-1) <= exact_max, else Rao-Blackwellised Monte Carlo: the other contexts' counts are sampled,
    the conditional risk is exact (_e5_risk_fK).  Returns (dict of risks, dict of MC standard errors or None)."""
    B = len(moms)
    loo = sum(_e5_cond_risk(G, mo, 0.0, 1.0) for mo in moms)
    N1, Q = _e5_N1Q_plain(G, moms)
    lz = _e5_zeng_lam_oracle(G, moms)
    res = dict(loo=loo, lam_grad=loo - N1 * N1 / Q if N1 > 0 else loo, zeng_oracle=loo + lz * (lz * Q - 2 * N1))
    for r in RULES:
        res[r] = 0.0
    se = None
    if M is None and (G + 1) ** (B - 1) <= exact_max:
        for q, mo in enumerate(moms):
            oth = [moms[r] for r in range(B) if r != q]
            grid = np.array(list(itertools.product(range(G + 1), repeat=B - 1)), dtype=float).T.reshape(B - 1, -1)
            w = np.ones(grid.shape[1])
            for i, o in enumerate(oth):
                w = w * _e5_binom(G, o['p'])[grid[i].astype(int)]
            for r, f in _e5_rules_from_others(G, mo, oth, grid, n_min, z, r_out).items():
                res[r] += w @ _e5_risk_fK(G, mo, f)
        return res, se
    M = M or 4000
    rng = np.random.default_rng(seed)
    ks = np.stack([rng.binomial(G, mo['p'], size=M) for mo in moms]).astype(float)
    tot = {r: np.zeros(M) for r in RULES}
    arr = [_e5_tp_arrays(G, mo, ks[i]) for i, mo in enumerate(moms)]            # evaluation only: totals - self
    Et, Xt, Zt = (sum(a[c] for a in arr) for c in range(3))
    for q, mo in enumerate(moms):
        fs = _e5_rules_core(G, mo, Et - arr[q][0], Xt - arr[q][1], Zt - arr[q][2], B - 1, n_min, z, r_out)
        for r, f in fs.items():
            tot[r] += _e5_risk_fK(G, mo, f)
    se = {}
    for r in RULES:
        res[r], se[r] = tot[r].mean(), tot[r].std() / sqrt(M)
    return res, se


def _e5_alloc(B, weights):
    """Largest-remainder allocation of B contexts to types, at least one per type."""
    w = np.asarray(weights, float) / np.sum(weights)
    n = np.maximum(np.floor(w * B).astype(int), 1)
    while n.sum() < B:
        n[np.argmax(w * B - n)] += 1
    while n.sum() > B:
        n[np.argmax(n)] -= 1
    return n


def _e5_instances():
    sh, lo, hi = _e5_mom_u2(1, 1, 1), _e5_mom_u2(8, 3, 1), _e5_mom_u2(8, 3, 7)
    A = _e5_mom_A
    return {
        'A p=.5': ([A(.5)], [1]),
        'A (.3,.5,.7)': ([A(.3), A(.5), A(.7)], [1, 1, 1]),
        'A (.05,.5,.95)': ([A(.05), A(.5), A(.95)], [1, 1, 1]),
        'A (.6,.8,.95,.95)': ([A(.6), A(.8), A(.95)], [1, 1, 2]),
        'A (.5,.7,.9)': ([A(.5), A(.7), A(.9)], [1, 1, 1]),
        'exceptional A(1/3)+B(2/3), f=2': ([_e5_mom_A(1 / 3, 2.0), _e5_mom_B(2 / 3, 2.0)], [1, 1]),
        'A(.5)+B(.5), f=1': ([A(.5), _e5_mom_B(.5)], [1, 1]),
        'no endogeneity 10:1:1': ([sh, lo, hi], [10, 1, 1]),
    }


# ============================================================================== population quantities for the theory
def _e5_pop(G, prior, t):
    """Per-context population coefficients for a fixed target t under i.i.d. contexts x ~ prior = [(w, mo), ...]:
    rho_t(lam) = rho_t(0) - 2 lam Nbar + lam^2 Qbar;  primes = forward-computable parts (|mu|^2 dropped)."""
    Np = Qp = m = r0 = 0.0
    for w, mo in prior:
        Np += w * (mo['ES2'] * mo['sig2'] / (G - 1) + mo['ES2'] * (mo['bstar'] - mo['p']) * (t - mo['p']))
        Qp += w * mo['ES2'] * ((t - mo['p']) ** 2 + mo['sig2'] / (G - 1))
        m += w * mo['mu2'] / (G - 1)
        r0 += w * _e5_cond_risk(G, mo, 0.0, 1.0)
    return dict(Np=Np, Qp=Qp, N=Np + m, Q=Qp + m, m=m, r0=r0)


def _e5_XY_law(G, prior, t):
    """Exact law of the per-context pair (X, Y) = (sum_g W (R-LOO)(t-LOO), sum_g W (t-LOO)^2): support and weights."""
    X, Y, P = [], [], []
    for w, mo in prior:
        k = np.arange(G + 1)
        st = _e5_stats_tp(G, mo, k)
        X.append(t * st[5] - st[6])
        Y.append(t * t * st[1] - 2 * t * st[3] + st[4])
        P.append(w * _e5_binom(G, mo['p']))
    return np.concatenate(X), np.concatenate(Y), np.concatenate(P)


def _e5_fast_rate_bound(G, prior, t, n):
    """RHS of Theorem E5.5 for the unguarded rule with fixed target t and n other contexts."""
    pp = _e5_pop(G, prior, t)
    X, Y, P = _e5_XY_law(G, prior, t)
    muX, muY, EY2 = P @ X, P @ Y, P @ Y ** 2
    lamp = muX / muY
    sZ2 = P @ (X - lamp * Y) ** 2
    lam_u = pp['N'] / pp['Q']
    lam_o = min(max(lam_u, 0.0), 1.0)
    rho = lambda lam: pp['r0'] - 2 * lam * pp['N'] + lam * lam * pp['Q']
    dmax = max(rho(0.0), rho(1.0)) - rho(lam_o)
    delta = lamp - lam_u
    fac = 1.0 if 0.0 <= lam_u <= 1.0 else 2.0
    main = fac * pp['Q'] * (sqrt(4 * sZ2 / (n * muY ** 2)) + abs(delta)) ** 2
    return dict(bound=main + dmax * exp(-n * muY ** 2 / (8 * EY2)), main=main, tail=dmax * exp(-n * muY ** 2 / (8 * EY2)),
                rho=rho, lam_o=lam_o, lam_u=lam_u, lamp=lamp, muX=muX, muY=muY, dmax=dmax, pp=pp)


def _e5_exact_bayes_excess(G, prior, t, n, z=None):
    """Exact E[rho_t(lamhat)] - rho_t(lam_o) for the fixed-target rule from n i.i.d. other contexts (enumeration).
    With z: also returns the guarded excess and E[1_fail (rho(0) - rho(lam_o))] (Cor E5.7)."""
    fr = _e5_fast_rate_bound(G, prior, t, n)
    sts, P = [], []
    for w, mo in prior:
        k = np.arange(G + 1)
        sts.append(_e5_stats_tp(G, mo, k))
        P.append(w * _e5_binom(G, mo['p']))
    st, P = np.concatenate(sts, axis=1), np.concatenate(P)
    K = st.shape[1]
    idx = np.indices((K,) * n).reshape(n, -1)
    E = st[:, idx].sum(axis=1)
    w = np.prod(P[idx], axis=0)
    rho = np.vectorize(fr['rho'])
    lam_u, _ = _e5_rule(E, n_min=1, z=None, t_fixed=t)
    ex = w @ rho(lam_u) - fr['rho'](fr['lam_o'])
    if z is None:
        return ex, fr
    lam_g, _ = _e5_rule(E, n_min=1, z=z, t_fixed=t)
    fail = (lam_g == 0) & (lam_u != 0)
    exg = w @ rho(lam_g) - fr['rho'](fr['lam_o'])
    assert abs(exg - ex - w @ (fail * (fr['rho'](0.0) - rho(lam_u)))) < 1e-13          # exact decomposition
    return ex, fr, exg, w @ (fail * (fr['rho'](0.0) - fr['rho'](fr['lam_o'])))


# ============================================================================== TESTS
def test_e5_forward_energy_and_forward_risk_identity():
    """Lemma E5.2: for b = a + c LOO with (a, c) fixed,  G TrCov(ghat_q) = E[W_g (R_g - b_g)^2] - (1 - c^2/(G-1)) |mu|^2,
    W = |S|^2 = sum_t (1 - 2 pi_t(z_t) + |pi_t|^2) pathwise.  Exact enumeration, generic Tab(2,3), G = 3."""
    m = _e5_Tab(2, 3, seed=1, scale=0.8)
    assert np.abs(m.Wfwd - m.S2).max() < 1e-13
    G = 3
    idx = _e5_tuples(m.n, G)
    Wt = np.prod(m.prob[idx], axis=0)
    for R in (np.random.default_rng(7).random(m.n), (m.L <= 2).astype(float)):
        st = _e5_basic(m, R)
        Rs = R[idx]
        loo = (Rs.sum(0, keepdims=True) - Rs) / (G - 1)
        for a, c in [(0.0, 1.0), (0.3, 0.0), (0.2, 0.5), (-0.1, 1.4), (st['bstar'], 0.0)]:
            b = a + c * loo
            gh = sum((Rs[g] - b[g])[:, None] * m.S[idx[g]] for g in range(G)) / G
            assert np.abs(Wt @ gh - st['mu']).max() < TOL_BIAS
            trcov = Wt @ (gh ** 2).sum(1) - st['mu2']
            ew = Wt @ (m.Wfwd[idx[0]] * (Rs[0] - b[0]) ** 2)                     # E[W_g (R_g - b_g)^2]
            assert abs(G * trcov - (ew - (1 - c * c / (G - 1)) * st['mu2'])) < TOL_VAR
            assert abs(G * trcov - _e5_cond_risk(G, st, a, c)) < TOL_VAR           # agrees with E1 Thm 3.1


def test_e5_estimating_equations_are_exactly_unbiased():
    """Thm E5.4: X_q(t) = sum_g W (R - LOO)(t - LOO) and Y_q(t) = sum_g W (t - LOO)^2 have
    E X = G [eps sig^2/(G-1) + Cov(R, W)(t - p)] = G N1'(t),  E Y = G eps [(t - p)^2 + sig^2/(G-1)] = G Q'(t),
    for every fixed t; and Risk(lam) - Risk(LOO) = -2 lam N1(t) + lam^2 Q(t), N1 = N1' + |mu|^2/(G-1), Q = Q' + |mu|^2/(G-1)."""
    m = _e5_Tab(2, 3, seed=1, scale=0.8)
    for G in (2, 3, 4):
        idx = _e5_tuples(m.n, G)
        Wt = np.prod(m.prob[idx], axis=0)
        for R in (np.random.default_rng(7).random(m.n), (m.L <= 2).astype(float)):
            st = _e5_basic(m, R)
            s = _e5_stats_from_samples(R[idx], m.Wfwd[idx])
            for t in (0.0, 0.37, st['bstar'], 1.0):
                X, Y = t * s[5] - s[6], t * t * s[1] - 2 * t * s[3] + s[4]
                N1p = st['ES2'] * st['sig2'] / (G - 1) + st['covRW'] * (t - st['p'])
                Q1p = st['ES2'] * ((t - st['p']) ** 2 + st['sig2'] / (G - 1))
                assert abs(Wt @ X - G * N1p) < 1e-12 and abs(Wt @ Y - G * Q1p) < 1e-12
                assert abs(st['covRW'] - st['ES2'] * (st['bstar'] - st['p'])) < 1e-14
                for lam in (0.0, 0.4, 1.0, 1.3):
                    r = _e5_cond_risk(G, st, lam * t, 1 - lam)
                    r0 = _e5_cond_risk(G, st, 0.0, 1.0)
                    mm = st['mu2'] / (G - 1)
                    assert abs(r - (r0 - 2 * lam * (N1p + mm) + lam * lam * (Q1p + mm))) < 1e-12


def _e5_multi_enum(models, Rs, G, n_min, z, r_out=None):
    """All B*G-tuples of B tabular contexts with SHARED parameters; EWS coefficients from the other contexts only.
    r_out = None: v1 (lam per context); else v2 per-sample energy-outlier fallback (returns lam per sample)."""
    B, n = len(models), models[0].n
    idx = _e5_tuples(n, B * G)
    Wt = np.ones(idx.shape[1])
    for q in range(B):
        for g in range(G):
            Wt = Wt * models[q].prob[idx[q * G + g]]
    Rd = np.stack([np.stack([Rs[q][idx[q * G + g]] for g in range(G)]) for q in range(B)])     # (B, G, T)
    Wd = np.stack([np.stack([models[q].Wfwd[idx[q * G + g]] for g in range(G)]) for q in range(B)])
    st = np.stack([_e5_stats_from_samples(Rd[q], Wd[q]) for q in range(B)], axis=1)            # (11, B, T)
    E = _e5_exclusive(st)
    lam, t = _e5_rule(E, n_min=n_min, z=z)                                                    # (B, T)
    if r_out is not None:
        lam = np.stack([np.where(_e5_loo_sum(Wd[q]) / (G - 1) > r_out * E[1, q] / E[10, q], 0.0, lam[q][None])
                        for q in range(B)])                                                   # (B, G, T)
    gh = []
    for q in range(B):
        loo = (Rd[q].sum(0, keepdims=True) - Rd[q]) / (G - 1)
        b = loo + lam[q] * (t[q] - loo)
        gh.append(sum((Rd[q][g] - b[g])[:, None] * models[q].S[idx[q * G + g]] for g in range(G)) / G)
    return gh, Wt, lam, t


def test_e5_ews_exactly_unbiased_with_exact_conditional_risk():
    """Thm E5.1 + Cor E5.3: full enumeration (B = 3 contexts, G = 2, shared parameters, binary and continuous
    rewards, forward energies), EWS with data-driven target and coefficient (guard on and off):
    E[ghat_q] = mu_q exactly, and E|ghat_q - mu_q|^2 = E[r_q(lam_q t_q, 1 - lam_q)]/G exactly."""
    base = _e5_Tab(2, 2, seed=5, scale=0.7)
    rng = np.random.default_rng(105)
    models, Rs = [], []
    for q in range(3):
        mq = _e5_Tab(2, 2, logits=base.logits + 0.8 * rng.standard_normal(base.logits.shape))
        models.append(mq)
        Rs.append((rng.random(mq.n) < 0.5).astype(float) if q % 2 == 0 else rng.random(mq.n))
    sts = [_e5_basic(models[q], Rs[q]) for q in range(3)]
    for z in (None, 0.3):
        gh, Wt, lam, t = _e5_multi_enum(models, Rs, 2, n_min=1, z=z)
        assert lam.max() > 0.2 and lam.min() == 0.0 and np.ptp(t) > 0.3             # the rule is non-trivial
        for q in range(3):
            s = sts[q]
            assert np.abs(Wt @ gh[q] - s['mu']).max() < TOL_BIAS
            pred = Wt @ _e5_cond_risk(2, s, lam[q] * t[q], 1 - lam[q]) / 2
            assert abs(Wt @ (gh[q] ** 2).sum(1) - s['mu2'] - pred) < TOL_VAR
    # v2: per-sample energy-outlier fallback (r_out small enough that both branches occur): still exactly unbiased
    for r_out in (0.8, 1.2):
        gh, Wt, lam, t = _e5_multi_enum(models, Rs, 2, n_min=1, z=None, r_out=r_out)
        assert 0.0 < (lam == 0).mean() < 1.0 and lam.max() > 0.2
        for q in range(3):
            assert np.abs(Wt @ gh[q] - sts[q]['mu']).max() < TOL_BIAS
    # the default guard (B >= 32) makes the rule exactly constant LOO at B = 3
    gh, Wt, lam, t = _e5_multi_enum(models, Rs, 2, n_min=N_MIN_OTHER, z=Z_GUARD, r_out=R_OUT)
    assert lam.max() == 0.0


def test_e5_exclusive_scan_is_a_function_of_the_other_contexts_bitwise():
    """Thm E5.1 in floating point: the rounded (lam_q, t_q) do not change when context q's data change (binary64,
    binary32, (1,8,7)-stored inputs); the v2 coefficient of sample g does not change when sample g changes;
    lam = 0 reproduces constant LOO bit for bit."""
    rng = np.random.default_rng(11)
    B, G = 80, 8
    R = (rng.random((B, G)) < rng.random((B, 1))).astype(float)
    W = rng.uniform(0.2, 6.0, (B, G)) * (1 + 2 * (1 - R))
    W[5] *= 40.0                                                      # one energy-outlier context
    for dt, s187 in ((np.float64, False), (np.float32, False), (np.float32, True)):
        b0, lam0, t0 = _e5_ews_baseline(R, W, dt=dt, store187=s187)
        assert lam0[5].max() == 0.0 and np.delete(lam0, 5, axis=0).min() > 0.0      # v2 fallback only on context 5
        for q in (0, 37, B - 1):
            R2, W2 = R.copy(), W.copy()
            R2[q] = 1 - R2[q]
            W2[q] = rng.uniform(0.1, 9.0, G)
            b1, lam1, t1 = _e5_ews_baseline(R2, W2, dt=dt, store187=s187)
            assert np.array_equal(lam1[q], lam0[q]) and t1[q] == t0[q]          # bitwise
            assert np.any(lam1 != lam0)                               # ... while other contexts' coefficients move
        for q, g in ((11, 0), (23, 3)):                               # v2: sample g's coefficient ignores sample g
            W3 = W.copy()
            W3[q, g] *= 1e3
            _, lam3, _ = _e5_ews_baseline(R, W3, dt=dt, store187=s187)
            assert lam3[q, g] == lam0[q, g] and np.any(lam3[q] != lam0[q])
        bl, laml, _ = _e5_ews_baseline(R[:20], W[:20], dt=dt, store187=s187)     # B = 20 < 32: constant LOO
        Rr = R[:20].astype(dt) if not s187 else rn_1_8_7(R[:20]).astype(dt)
        pre = np.concatenate([np.zeros((20, 1), dt), np.cumsum(Rr, axis=1)[:, :-1]], axis=1)
        suf = np.concatenate([np.cumsum(Rr[:, ::-1], axis=1)[:, ::-1][:, 1:], np.zeros((20, 1), dt)], axis=1)
        assert laml.max() == 0.0 and np.array_equal(bl, (pre + suf) / dt(G - 1))
    # coefficient error of the binary32 path relative to binary64 is tiny
    _, l64, t64 = _e5_ews_baseline(R, W, dt=np.float64, r_out=None)
    _, l32, t32 = _e5_ews_baseline(R, W, dt=np.float32, r_out=None)
    assert np.abs(l32 - l64).max() < 1e-5 and np.abs(t32 - t64).max() < 1e-6          # observed 3.6e-7, 7.7e-8


def test_e5_exact_tables_reproduce_e1_and_rank_the_rules():
    """Exact aggregate risks (B = 3, 4 contexts; E1 S.6 instances): constant LOO, Zeng oracle and plug-in,
    gradient-optimal lam, pooled energy-weighted mean reproduce E1; the unguarded EWS rule (frozen values) beats
    constant LOO, Zeng's plug-in and lam_grad on every endogenous row; the default rule is LOO at B < 64."""
    rows = {(4, (0.5, 0.5, 0.5)): (0.93750, 0.65104, 0.69809, 0.64482, 0.24514, 0.26195),
            (4, (0.3, 0.5, 0.7)): (0.92150, 0.69291, 0.71935, 0.66332, 0.26251, 0.28389),
            (4, (0.05, 0.5, 0.95)): (0.52744, 0.48711, 0.54682, 0.46617, 0.26639, 0.36071),
            (4, (0.6, 0.8, 0.95, 0.95)): (0.91369, 0.91615, 0.89746, 0.90149, 0.29865, 0.18796),
            (8, (0.5, 0.5, 0.5)): (0.72321, 0.60379, 0.62088, 0.60221, 0.20878, 0.21165),
            (8, (0.2, 0.5, 0.8)): (0.71010, 0.64920, 0.64290, 0.60539, 0.22406, 0.23554),
            (8, (0.5, 0.7, 0.9)): (0.75767, 0.74713, 0.76605, 0.74655, 0.12416, 0.11084)}
    for (G, ps), ref in rows.items():
        r, _ = _e5_aggregate(G, [_e5_mom_A(p) for p in ps])
        got = (r['loo'], r['zeng_oracle'], r['zeng_plugin'], r['lam_grad'], r['pooled_ew'], r['ews_raw'])
        assert np.abs(np.array(got) - np.array(ref)).max() < 5e-6, (G, ps, got)
        assert r['ews_raw'] < min(r['loo'], r['zeng_plugin'], r['lam_grad'], r['zeng_oracle'])
        assert abs(r['ews'] - r['loo']) < 1e-14                                    # default guard: B < 64 -> LOO
    # exceptional configuration (E1 Thm 3.5(c), G = 8): every lam in (0, 1] loses on the plain-mean path; the
    # unguarded EWS also loses at B = 4 (cross-fitting from 3 contexts); the guard is what protects LOO here
    exc = [_e5_mom_A(1 / 3, 2.0), _e5_mom_B(2 / 3, 2.0)] * 2
    r, _ = _e5_aggregate(8, exc)
    assert abs(r['loo'] - 32 / 27) < 1e-12 and r['ews_raw'] > 1.3 * r['loo']
    assert abs(_e5_aggregate(8, exc, n_min=1)[0]['ews'] / r['loo'] - 1.08739) < 1e-5   # z-guard alone: +8.7 % at B = 4


def test_e5_exceptional_set_of_the_energy_weighted_path():
    """Prop E5.7: at the population target t* = E[eps b*]/E[eps],  lam'_u = N1'/Q' = 1 - Cov_eps(b*, p)/Q'(t*).
    (a) no endogeneity: lam'_u = (s2/(G-1)) / (Var_eps(p) + s2/(G-1)) in (0, 1] (James-Stein); (b) type A only:
    lam'_u >= 1 when Cov_eps(b*, p) <= 0; (c) the exceptional configuration has N1' < 0 at G = 8 and > 0 at G = 4."""
    def check(G, prior):
        w = np.array([a for a, _ in prior])
        eps = np.array([mo['ES2'] for _, mo in prior])
        bs = np.array([mo['bstar'] for _, mo in prior])
        p = np.array([mo['p'] for _, mo in prior])
        ts = (w * eps) @ bs / (w @ eps)
        pp = _e5_pop(G, prior, ts)
        we = w * eps / (w @ eps)
        cov = we @ ((bs - we @ bs) * (p - we @ p))
        assert abs(pp['Np'] / pp['Qp'] - (1 - cov * (w @ eps) / pp['Qp'])) < 1e-13
        return pp, cov, we, p
    sh, lo, hi = _e5_mom_u2(1, 1, 1), _e5_mom_u2(8, 3, 1), _e5_mom_u2(8, 3, 7)
    for G in (4, 8, 16):
        pp, cov, we, p = check(G, [(10 / 12, sh), (1 / 12, lo), (1 / 12, hi)])
        s2 = we @ np.array([mo['sig2'] for mo in (sh, lo, hi)])
        varp = we @ (p - we @ p) ** 2
        assert abs(pp['Np'] / pp['Qp'] - (s2 / (G - 1)) / (varp + s2 / (G - 1))) < 1e-13
        pp, cov, _, _ = check(G, [(1 / 3, _e5_mom_A(x)) for x in (0.6, 0.8, 0.95)])
        assert cov < 0 and pp['Np'] / pp['Qp'] > 1
    exc = [(0.5, _e5_mom_A(1 / 3, 2.0)), (0.5, _e5_mom_B(2 / 3, 2.0))]
    assert check(8, exc)[0]['Np'] < 0 < check(4, exc)[0]['Np']
    # Prop E5.5 geometry: the a-optimal intercept is a(c) = t* - c pbar_eps, so the (a, c) oracle w* lies on the EWS
    # segment {(lam t*, 1 - lam)} iff c* (t* - pbar_eps) = 0; symmetric priors: EWS population oracle = rho(w*)
    for G in (4, 8, 16):
        for prior, on_segment in (([(1.0, _e5_mom_A(0.5))], True), (exc, True), ([(0.5, _e5_mom_A(.5)), (0.5, _e5_mom_B(.5))], True),
                                  ([(10 / 12, sh), (1 / 12, lo), (1 / 12, hi)], True),
                                  ([(1 / 3, _e5_mom_A(x)) for x in (0.5, 0.7, 0.9)], False)):
            H, h = np.zeros((2, 2)), np.zeros(2)
            for w, mo in prior:
                p_, e = mo['p'], mo['ES2']
                H += w * (e * np.array([[1, p_], [p_, p_ * p_ + mo['sig2'] / (G - 1)]]) + np.diag([0, mo['mu2'] / (G - 1)]))
                h += w * e * mo['bstar'] * np.array([1, p_])
            a_s, c_s = np.linalg.solve(H, h)
            ew = sum(w * mo['ES2'] for w, mo in prior)
            ts = sum(w * mo['ES2'] * mo['bstar'] for w, mo in prior) / ew
            pe = sum(w * mo['ES2'] * mo['p'] for w, mo in prior) / ew
            assert abs(a_s - (ts - c_s * pe)) < 1e-13
            assert (abs(c_s * (ts - pe)) < 1e-13) == on_segment
            if on_segment and 0 <= c_s <= 1:
                pp = _e5_pop(G, prior, ts)
                lo_ = min(max(pp['N'] / pp['Q'], 0.0), 1.0)
                r_seg = pp['r0'] - 2 * lo_ * pp['N'] + lo_ * lo_ * pp['Q']
                assert abs(r_seg - sum(w * _e5_cond_risk(G, mo, a_s, c_s) for w, mo in prior)) < 1e-13


def test_e5_fast_rate_oracle_inequality_holds_exactly():
    """Thm E5.5: for i.i.d. contexts, fixed target t and n other contexts, the exact Bayes excess risk of the
    unguarded cross-fitted coefficient is at most  fac Qbar (2 sigma_Z/(sqrt(n) muY) + |delta|)^2 + Dmax exp(-n muY^2/(8 E Y^2)).
    Checked exactly (enumeration of the n other contexts) on four priors; the guarded rule obeys the guard corollary."""
    sh, lo, hi = _e5_mom_u2(1, 1, 1), _e5_mom_u2(4, 2, 1), _e5_mom_u2(4, 2, 3)
    priors = [(4, [(1.0, _e5_mom_A(0.5))], 0.16),
              (4, [(0.5, _e5_mom_A(0.3)), (0.5, _e5_mom_A(0.8))], 0.12),
              (4, [(0.5, _e5_mom_A(1 / 3, 2.0)), (0.5, _e5_mom_B(2 / 3, 2.0))], 0.5),
              (3, [(0.6, sh), (0.2, lo), (0.2, hi)], 0.5)]
    for G, prior, t in priors:
        prev = None
        for n in (2, 3, 4):
            ex, fr = _e5_exact_bayes_excess(G, prior, t, n)
            assert -1e-13 <= ex <= fr['bound'] + 1e-13, (G, n, ex, fr['bound'])
            pp = fr['pp']
            assert abs(fr['muX'] - G * pp['Np']) < 1e-12 and abs(fr['muY'] - G * pp['Qp']) < 1e-12
            assert fr['lamp'] <= fr['lam_u'] + 1e-15 or fr['lam_u'] >= 1           # |mu|^2 drop is conservative
            _, _, exg, failcost = _e5_exact_bayes_excess(G, prior, t, n, z=0.5)      # guarded: Cor E5.7
            assert -1e-13 <= exg <= ex + failcost + 1e-13
            prev = ex
        assert prev is not None


def test_e5_mc_regression_large_B():
    """NUMERICAL (fixed-seed Rao-Blackwellised MC; conditional risks exact): at B = 64 the default rule cuts the
    gradient MSE of constant LOO by > 75 % on the type-A p = .5 prior (G = 4), does not regress on the exceptional
    configuration (G = 8, where Zeng's plug-in loses 5 %) and cuts > 5 % on 62 short + 2 long contexts (cf. PART_E5 Table 2)."""
    A = _e5_mom_A
    r, se = _e5_aggregate(4, [A(.5)] * 64, M=80, seed=1)
    assert r['ews'] < 0.25 * r['loo'] and r['ews'] < 0.75 * r['zeng_plugin']
    exc = [_e5_mom_A(1 / 3, 2.0), _e5_mom_B(2 / 3, 2.0)] * 32
    r, se = _e5_aggregate(8, exc, M=80, seed=2)
    assert r['ews'] < r['loo'] * (1 + 3e-3) and r['zeng_plugin'] > 1.03 * r['loo']
    sh, lo, hi = _e5_mom_u2(1, 1, 1), _e5_mom_u2(8, 3, 1), _e5_mom_u2(8, 3, 7)
    r, se = _e5_aggregate(16, [sh] * 62 + [lo, hi], M=80, seed=3)
    assert r['ews'] < 0.95 * r['loo']
    # v1 breaks on rare contexts with 32x / 128x the score energy (62 + 1 + 1, B = 64, G = 8); v2 does not
    for L, v1min in ((32, 1.15), (128, 1.2)):
        lo, hi = _e5_mom_u2(L, 3, 1), _e5_mom_u2(L, 3, 7)
        r, se = _e5_aggregate(8, [sh] * 62 + [lo, hi], M=80, seed=4)
        assert r['ews1'] > v1min * r['loo'] and r['ews'] < 0.99 * r['loo']
    # v2 at B = 32 keeps the type-A gain that v1 (B >= 64) gives up
    r, se = _e5_aggregate(8, [A(.3), A(.5), A(.7)] * 10 + [A(.5)] * 2, M=80, seed=5)
    assert abs(r['ews1'] - r['loo']) < 1e-12 * r['loo'] and r['ews'] < 0.3 * r['loo']


def _e5_rootstop(s, L_max=3):
    """Tab(2, L_max), STOP only at the root (prob s), uniform tokens elsewhere (E1 root-stop world, type A)."""
    m = _e5_Tab(2, L_max, seed=0)
    lg = np.zeros((m.nH, m.nA))
    lg[:, m.STOP] = -np.inf
    lg[0] = np.log([(1 - s) / 2, (1 - s) / 2, s])
    m.set_logits(lg)
    return m


def test_e5_two_point_risk_formula_for_per_sample_coefficients():
    """The exact risk used for v2 (per-sample coefficient => nonlinear LOO baseline b_g = f(K_{-g})):
    G E|ghat - mu|^2 = V* + eps E(f(K) - b*)^2 + (G-1)|mu|^2 E(f(K'+1) - f(K'))^2, checked against full enumeration of
    G-tuples of the realisable root-stop model (G = 3, 4), including the v2 energy-outlier fallback pattern."""
    for p, Lm in ((0.3, 3), (0.6, 3), (0.5, 4)):
        m = _e5_rootstop(p, Lm)
        R = (m.L == 1).astype(float)
        st = _e5_basic(m, R)
        mo = _e5_mom_A(p, (Lm - 1) / 2)
        for key in ('p', 'ES2', 'bstar', 'sig2', 'mu2', 'Vstar'):
            assert abs(st[key] - mo[key]) < 1e-13
        for G in (3, 4):
            idx = _e5_tuples(m.n, G)
            keep = np.prod(m.prob[idx], axis=0) > 0
            idx = idx[:, keep]
            Wt = np.prod(m.prob[idx], axis=0)
            K = np.arange(G)
            wloo = (K * mo['e1'] + (G - 1 - K) * mo['e0']) / (G - 1)
            for t, lam, thr in ((0.15, 0.9, 1.0), (0.4, 0.6, 0.7 * wloo.max()), (0.1, 1.0, 1e9)):
                lam_s = np.where(wloo > thr, 0.0, lam)
                f = K / (G - 1) + lam_s * (t - K / (G - 1))
                Rs = R[idx]
                Kmg = Rs.sum(0, keepdims=True) - Rs
                b = f[Kmg.astype(int)]
                gh = sum((Rs[g] - b[g])[:, None] * m.S[idx[g]] for g in range(G)) / G
                assert np.abs(Wt @ gh - st['mu']).max() < TOL_BIAS
                assert abs(G * (Wt @ (gh ** 2).sum(1) - st['mu2']) - _e5_risk_fK(G, mo, f)) < TOL_VAR


def test_e5_context_level_impossibility_and_v2_single_outlier_bound():
    """Prop E5.11: any context-level cross-fitted rule with P((a_q,c_q) != (0,1)) > 0 loses to LOO by a margin linear
    in the energy of one constant-reward context (here: v1 and Zeng's plug-in, 63 type-A contexts + 1 always-failing
    context of length L).  Prop E5.12: v2's excess over LOO in context q is at most
    eps P + 2|mu| sqrt((G-1) r0 wbar P) + (G-1)^2 r0 wbar P,  P = P(mean energy of the other samples <= r0 wbar),
    checked exactly (two-point world) for every draw of the other contexts."""
    A = _e5_mom_A
    prev = 0.0
    for L in (64, 512, 2048):
        dead = _e5_mom_u2(L, 3, 0)                                     # R = 0 always, |S|^2 = L/2
        assert dead['p'] == 0 and dead['sig2'] == 0 and dead['mu2'] == 0 and dead['Vstar'] == 0
        r, _ = _e5_aggregate(4, [A(.5)] * 63 + [dead], M=120, seed=3)
        assert r['ews1'] / r['loo'] > prev and r['ews'] < 0.25 * r['loo']
        prev = r['ews1'] / r['loo']
    assert prev > 1.5 and r['zeng_plugin'] > 3 * r['loo']             # L = 2048: v1 1.64x, Zeng 3.9x
    # Prop E5.12, exact per draw: outlier contexts of growing energy among type-A / u2 contexts
    rng = np.random.default_rng(8)
    for G in (3, 4, 8):
        oth = [A(.5)] * 20 + [_e5_mom_u2(1, 1, 1)] * 20
        ks = np.stack([rng.binomial(G, o['p'], size=200) for o in oth]).astype(float)
        for mo in (_e5_mom_A(0.3, 6.0), _e5_mom_B(0.6, 9.0), _e5_mom_u2(16, 3, 1), _e5_mom_u2(64, 3, 0), A(.5)):
            fs = _e5_rules_from_others(G, mo, oth, ks, n_min=1, z=Z_GUARD)
            exc = _e5_risk_fK(G, mo, fs['ews']) - _e5_cond_risk(G, mo, 0.0, 1.0)
            st = np.stack([_e5_stats_tp(G, o, ks[i]) for i, o in enumerate(oth)], axis=1).sum(axis=1)
            wbar = st[1] / st[10]
            K = np.arange(G)
            wloo = (K * mo['e1'] + (G - 1 - K) * mo['e0']) / (G - 1)
            P = ((wloo[None, :] <= R_OUT * wbar[:, None]) * _e5_binom(G - 1, mo['p'])[None, :]).sum(1)
            bound = mo['ES2'] * P + 2 * sqrt(mo['mu2']) * np.sqrt((G - 1) * R_OUT * wbar * P) + (G - 1) ** 2 * R_OUT * wbar * P
            assert np.all(exc <= bound + 1e-12)


def test_e5_fp3_failing_input_and_shift_fix():
    """fp3 FI-E5-1 (FP_E5.md): real rewards with small spread, binary32 coefficient path.  Unshifted (c = 0), the expanded
    square Q = t^2 s0 - 2 t s2 + s3 cancels catastrophically (kappa_Q ~ 1e7): the coefficient is wrong by > 0.5 in some
    contexts.  A data-independent shift c (here a fixed prior value 0.7) restores |dlam| < 1e-3; binary64 is unaffected.
    The shift does not change the exact rule (binary64, any c, agrees to 1e-7) and keeps bitwise independence."""
    rng = np.random.default_rng(0)
    B, G = 64, 8
    R = 0.7 + 1e-3 * rng.standard_normal((B, G))
    W = 500.0 * rng.uniform(0.9, 1.1, (B, G))
    _, lref, _ = _e5_ews_baseline(R, W, dt=np.float64, c=0.7, z=None)
    for c in (0.0, 0.3, 0.7):
        _, l64, _ = _e5_ews_baseline(R, W, dt=np.float64, c=c, z=None)
        assert np.abs(l64 - lref).max() < 1e-7          # binary64 c = 0 is off by 3e-9 here (kappa_Q ~ 1e7)
    _, l32u, _ = _e5_ews_baseline(R, W, dt=np.float32, c=0.0, z=None)
    _, l32s, _ = _e5_ews_baseline(R, W, dt=np.float32, c=0.7, z=None)
    assert np.abs(l32u - lref).max() > 0.5 and np.abs(l32s - lref).max() < 1e-3
    # the shifted float32 path keeps the bitwise "function of the others" property
    R2 = R.copy()
    R2[9] += 0.01
    _, l2, _ = _e5_ews_baseline(R2, W, dt=np.float32, c=0.7, z=None)
    assert np.array_equal(l2[9], l32s[9])


def _e5_ews3_enum(Rd, Wd, n_min, z, r_out):
    """v3 per-sample coefficients vectorised over enumeration tuples: Rd, Wd of shape (B, G, T).  Same arithmetic as
    _e5_ews3_baseline (prefix/suffix LOO, exclusive sums over the other contexts).  Returns (lam (B, G, T), t (B, T))."""
    B, G, T_ = Rd.shape
    loo = np.moveaxis(_e5_loo_sum(np.moveaxis(Rd, 1, 0)), 0, 1) / (G - 1)
    wloo = np.moveaxis(_e5_loo_sum(np.moveaxis(Wd, 1, 0)), 0, 1) / (G - 1)
    strat = _e5_stratum(loo, G)
    d = Wd * (Rd - loo)
    glob = np.stack([np.ones((B, T_)), Wd.sum(1), (Wd * Rd).sum(1), np.full((B, T_), float(G))])   # cnt, s0, s1, ng
    Eg = _e5_exclusive(glob)
    t = Eg[2] / Eg[1]
    lam = np.zeros((B, G, T_))
    per = np.zeros((8, G, B, T_))
    for sidx in range(G):
        m = (strat == sidx).astype(float)
        al, be = (m * d).sum(1), (m * d * loo).sum(1)
        per[:, sidx] = np.stack([(m * Wd).sum(1), (m * Wd * loo).sum(1), (m * Wd * loo * loo).sum(1), al, be,
                                 al * al, al * be, be * be])
    for sidx in range(G):
        s0, s2, s3, al, be, al2, ab, be2 = _e5_exclusive(per[:, sidx])
        N = t * al - be
        Q = t * t * s0 - 2 * t * s2 + s3
        n = Eg[0]
        ok = (n >= n_min) & (Q > 0)
        if z is not None:
            var = np.maximum(t * t * al2 - 2 * t * ab + be2 - N * N / n, 0) / np.maximum(n - 1, 1)
            ok &= (n >= 2) & (N > z * np.sqrt(n * var))
        ls = np.where(ok, np.clip(N / np.where(Q > 0, Q, 1), 0, 1), 0.0)              # (B, T)
        lam = np.where(strat == sidx, ls[:, None, :], lam)
    if r_out is not None:
        lam = np.where(wloo > r_out * (Eg[1] / Eg[3])[:, None, :], 0.0, lam)
    return lam, t, loo


def _e5_ews21_enum(Rd, Wd, n_min, z, r_out, split=0.5):
    """v2.1 per-sample coefficients vectorised over enumeration tuples (Rd, Wd of shape (B, G, T))."""
    B, G, T_ = Rd.shape
    loo = np.moveaxis(_e5_loo_sum(np.moveaxis(Rd, 1, 0)), 0, 1) / (G - 1)
    wloo = np.moveaxis(_e5_loo_sum(np.moveaxis(Wd, 1, 0)), 0, 1) / (G - 1)
    st = np.stack([_e5_stats_from_samples(Rd[q], Wd[q]) for q in range(B)], axis=1)            # (11, B, T)
    E = _e5_exclusive(st)
    lamq, t = _e5_rule(E, n_min=n_min, z=z)                                                  # (B, T)
    lam = np.broadcast_to(lamq[:, None, :], Rd.shape).copy()
    if r_out is not None:
        lam = np.where(wloo > r_out * (E[1] / E[10])[:, None, :], 0.0, lam)
    pmin = np.stack([np.delete(Rd, g, axis=1).min(1) for g in range(G)], axis=1)
    pmax = np.stack([np.delete(Rd, g, axis=1).max(1) for g in range(G)], axis=1)
    strat = np.where(pmin == pmax, np.where(pmin > split, 2, 1), 0)
    d = Wd * (Rd - loo)
    for sidx in (1, 2):
        m = (strat == sidx).astype(float)
        al, be = (m * d).sum(1), (m * d * loo).sum(1)
        per = np.stack([(m * Wd).sum(1), (m * Wd * loo).sum(1), (m * Wd * loo * loo).sum(1), al, be,
                        al * al, al * be, be * be])
        s0, s2, s3, al, be, al2, ab, be2 = _e5_exclusive(per)
        N, Q, n = t * al - be, t * t * s0 - 2 * t * s2 + s3, E[0]
        ok = (n >= n_min) & (Q > 0)
        if z is not None:
            var = np.maximum(t * t * al2 - 2 * t * ab + be2 - N * N / n, 0) / np.maximum(n - 1, 1)
            ok &= (n >= 2) & (N > z * np.sqrt(n * var))
        lext = np.where(ok, np.clip(N / np.where(Q > 0, Q, 1), 0, 1), 0.0)
        lam = np.where(strat == sidx, np.minimum(lam, lext[:, None, :]), lam)
    return lam, t, loo


def test_e5_v21_all_equal_peer_gate_unbiased_consistent_and_fixes_cx3():
    """EWS v2.1 (v2 + all-equal-peers gate; cx3's kill of v2):
    (a) exactly unbiased, full enumeration (B = 3, G = 2: every sample has all-equal peers, so the gate always acts),
        binary and continuous rewards, shared parameters;
    (b) v3 (coefficient fitted per LOO stratum everywhere) is exactly unbiased too (negative result kept in PART_E5);
    (c) the sample-level reference _e5_ews21_baseline equals the two-point table sample by sample;
    (d) cx3's counterexample: v2 loses (> 1.5x LOO), v2.1 does not (NUMERICAL, fixed-seed RB-MC)."""
    base = _e5_Tab(2, 2, seed=5, scale=0.7)
    rng = np.random.default_rng(105)
    models, Rs = [], []
    for q in range(3):
        mq = _e5_Tab(2, 2, logits=base.logits + 0.8 * rng.standard_normal(base.logits.shape))
        models.append(mq)
        Rs.append((rng.random(mq.n) < 0.5).astype(float) if q % 2 == 0 else rng.random(mq.n))
    G, B, n = 2, 3, models[0].n
    idx = _e5_tuples(n, B * G)
    Wt = np.ones(idx.shape[1])
    for q in range(B):
        for g in range(G):
            Wt = Wt * models[q].prob[idx[q * G + g]]
    Rd = np.stack([np.stack([Rs[q][idx[q * G + g]] for g in range(G)]) for q in range(B)])
    Wd = np.stack([np.stack([models[q].Wfwd[idx[q * G + g]] for g in range(G)]) for q in range(B)])
    mus = [_e5_basic(models[q], Rs[q])['mu'] for q in range(B)]
    for fn, kw in ((_e5_ews21_enum, dict(n_min=1, z=None, r_out=1.2)), (_e5_ews21_enum, dict(n_min=1, z=0.3, r_out=None)),
                   (_e5_ews3_enum, dict(n_min=1, z=None, r_out=1.2))):
        lam, t, loo = fn(Rd, Wd, **kw)
        assert lam.max() > 0.2 and (lam == 0).mean() > 0.05
        for q in range(B):
            b = loo[q] + lam[q] * (t[q][None] - loo[q])
            gh = sum((Rd[q][g] - b[g])[:, None] * models[q].S[idx[q * G + g]] for g in range(G)) / G
            assert np.abs(Wt @ gh - mus[q]).max() < TOL_BIAS
    # (c) sample-level reference == two-point table
    moms = [_e5_mom_A(.3), _e5_mom_A(.95), _e5_mom_B(.5), _e5_mom_u2(4, 2, 1), _e5_mom_u2(4, 4, 0)] * 8
    for G in (4, 8):
        ks = np.array([rng.binomial(G, mo['p']) for mo in moms], dtype=float)
        R = np.array([[1.0] * int(k) + [0.0] * (G - int(k)) for k in ks])
        W = np.array([[mo['e1'] if x else mo['e0'] for x in row] for mo, row in zip(moms, R)])
        b, lam, t = _e5_ews21_baseline(R, W, n_min=1)
        assert np.any((lam == 0) & (_e5_ews_baseline(R, W, n_min=1)[1] > 0))            # the gate acts
        for q, mo in enumerate(moms):
            oth = [moms[i] for i in range(len(moms)) if i != q]
            ko = np.delete(ks, q)[:, None]
            f = _e5_rules_from_others(G, mo, oth, ko, n_min=1, z=Z_GUARD)['ews21'][0]
            K = (ks[q] - R[q]).astype(int)
            assert np.abs(b[q] - f[K]).max() < 1e-12
    # (d) cx3: near-solved contexts + one always-failing context of the same energy
    near, dead = _e5_mom_u2(6, 6, 63), _e5_mom_u2(6, 6, 0)
    r, _ = _e5_aggregate(16, [near] * 63 + [dead], M=60, seed=1)
    assert r['ews'] > 1.5 * r['loo'] and r['ews21'] < r['loo']
    r, _ = _e5_aggregate(4, [near] * 31 + [dead], M=60, seed=2)
    assert r['ews'] > 1.3 * r['loo'] and r['ews21'] < r['loo']


def test_e5_v22_peer_plausibility_gate():
    """EWS v2.2 (cx3's second kill: a NEARLY-dead context among near-solved ones breaks v2.1):
    (a) exactly unbiased, full enumeration with G = 3 (mixed peers occur), B = 3, shared parameters, binary and continuous
        rewards (tabular model with one token + STOP, 3 trajectories);
    (b) sample-level reference == two-point table, sample by sample;
    (c) cx3's instance (p = 8/64 among p = 63/64, same energy): v2.1 > 1.4x LOO, v2.2 <= LOO; type-A gain unchanged."""
    base = _e5_Tab(1, 2, seed=3, scale=0.9)
    rng = np.random.default_rng(23)
    models, Rs = [], []
    for q in range(3):
        mq = _e5_Tab(1, 2, logits=base.logits + 0.7 * rng.standard_normal(base.logits.shape))
        models.append(mq)
        Rs.append((rng.random(mq.n) < 0.5).astype(float) if q != 1 else rng.random(mq.n))
    G, B, n = 3, 3, models[0].n
    idx = _e5_tuples(n, B * G)
    Wt = np.ones(idx.shape[1])
    for q in range(B):
        for g in range(G):
            Wt = Wt * models[q].prob[idx[q * G + g]]
    Rd = np.stack([np.stack([Rs[q][idx[q * G + g]] for g in range(G)]) for q in range(B)])
    Wd = np.stack([np.stack([models[q].Wfwd[idx[q * G + g]] for g in range(G)]) for q in range(B)])
    lam, t, loo = _e5_ews21_enum(Rd, Wd, n_min=1, z=None, r_out=None)
    sw = np.moveaxis(_e5_loo_sum(np.moveaxis(Wd, 1, 0)), 0, 1)
    swr = np.moveaxis(_e5_loo_sum(np.moveaxis(Wd * Rd, 1, 0)), 0, 1)
    ew = np.where(sw > 0, swr / np.where(sw > 0, sw, 1), loo)
    se = np.sqrt(np.maximum(loo * (1 - loo), 0) / (G - 1))
    dt_ = t[:, None, :] - loo
    pmin = np.stack([np.delete(Rd, g, axis=1).min(1) for g in range(G)], axis=1)
    pmax = np.stack([np.delete(Rd, g, axis=1).max(1) for g in range(G)], axis=1)
    c_test = 0.3                                    # any data-independent c keeps unbiasedness; small c exercises the gate
    block = (pmin != pmax) & ~((dt_ * (ew - loo) > 0) | (np.abs(dt_) <= c_test * se))
    lam22 = np.where(block, 0.0, lam)
    assert block.mean() > 0.02 and lam22.max() > 0.2
    for q in range(B):
        b = loo[q] + lam22[q] * (t[q][None] - loo[q])
        gh = sum((Rd[q][g] - b[g])[:, None] * models[q].S[idx[q * G + g]] for g in range(G)) / G
        assert np.abs(Wt @ gh - _e5_basic(models[q], Rs[q])['mu']).max() < TOL_BIAS
    # (b) sample-level reference == two-point table
    moms = [_e5_mom_A(.3), _e5_mom_u2(6, 6, 63), _e5_mom_u2(6, 6, 8), _e5_mom_B(.5), _e5_mom_u2(4, 2, 1)] * 8
    for G in (4, 8):
        ks = np.array([rng.binomial(G, mo['p']) for mo in moms], dtype=float)
        R = np.array([[1.0] * int(k) + [0.0] * (G - int(k)) for k in ks])
        W = np.array([[mo['e1'] if x else mo['e0'] for x in row] for mo, row in zip(moms, R)])
        b, lam, _ = _e5_ews22_baseline(R, W, n_min=1)
        for q, mo in enumerate(moms):
            oth = [moms[i] for i in range(len(moms)) if i != q]
            ko = np.delete(ks, q)[:, None]
            f = _e5_rules_from_others(G, mo, oth, ko, n_min=1, z=Z_GUARD)['ews22'][0]
            K = (ks[q] - R[q]).astype(int)
            assert np.abs(b[q] - f[K]).max() < 1e-12
    # (c) cx3's nearly-dead context; type-A unchanged
    near, hard = _e5_mom_u2(6, 6, 63), _e5_mom_u2(6, 6, 8)
    r, _ = _e5_aggregate(16, [near] * 63 + [hard], M=60, seed=1)
    assert r['ews21'] > 1.4 * r['loo'] and r['ews22'] <= r['loo'] * (1 + 1e-9)
    r, _ = _e5_aggregate(8, [_e5_mom_A(.3), _e5_mom_A(.5), _e5_mom_A(.7)] * 10 + [_e5_mom_A(.5)] * 2, M=60, seed=5)
    assert abs(r['ews22'] - r['ews21']) < 1e-12 * r['loo'] and r['ews22'] < 0.4 * r['loo']


class _e5_Ctr:
    """Scalar-op counter (add/sub/mul/div/sqrt/compare each count 1)."""

    def __init__(self):
        self.n = 0

    def __call__(self, k=1):
        self.n += k


def _e5_counted_ews(R, W, z=Z_GUARD, r_out=None):
    """Scalar reference implementation of LOO + EWS on a (B, G) batch with op counting (n_min = 1).
    r_out = None: v1; else v2 (11-scalar monoid incl. the sample count, per-sample energy-outlier fallback).
    Returns (b_loo, b_ews, ops_loo, ops_ews_extra)."""
    B, G = R.shape
    c_loo, c_ext = _e5_Ctr(), _e5_Ctr()
    loo = np.zeros((B, G))
    for q in range(B):                                    # within-context exclusive prefix + suffix
        pre, suf = [0.0] * G, [0.0] * G
        for g in range(1, G):
            pre[g] = R[q, 0] if g == 1 else pre[g - 1] + R[q, g - 1]
            c_loo(0 if g == 1 else 1)
        for g in range(G - 2, -1, -1):
            suf[g] = R[q, G - 1] if g == G - 2 else suf[g + 1] + R[q, g + 1]
            c_loo(0 if g == G - 2 else 1)
        for g in range(G):
            s = suf[g] if g == 0 else (pre[g] if g == G - 1 else pre[g] + suf[g])
            c_loo(0 if g in (0, G - 1) else 1)
            loo[q, g] = s * (1.0 / (G - 1))
            c_loo(1)
    c_loo(B * G)                                          # advantage R - b (counted in both paths)
    D = 10 if r_out is None else 11
    st = np.zeros((D, B))
    for q in range(B):
        acc = np.zeros(6)
        for g in range(G):
            r = R[q, g] - loo[q, g]
            d = W[q, g] * r
            v = np.array([W[q, g], W[q, g] * R[q, g], W[q, g] * loo[q, g], 0.0, d, d * loo[q, g]])
            v[3] = v[2] * loo[q, g]
            c_ext(6)
            acc = v if g == 0 else acc + v
            c_ext(0 if g == 0 else 6)
        al, be = acc[4], acc[5]
        st[:10, q] = [1.0, acc[0], acc[1], acc[2], acc[3], al, be, al * al, al * be, be * be]
        if D == 11:
            st[10, q] = G                                 # constant, no flop
        c_ext(3)
    pre = [None] * B
    suf = [None] * B
    for q in range(1, B):
        pre[q] = st[:, 0].copy() if q == 1 else pre[q - 1] + st[:, q - 1]
        c_ext(0 if q == 1 else D)
    for q in range(B - 2, -1, -1):
        suf[q] = st[:, B - 1].copy() if q == B - 2 else suf[q + 1] + st[:, q + 1]
        c_ext(0 if q == B - 2 else D)
    b = np.zeros((B, G))
    for q in range(B):
        E = suf[q] if q == 0 else (pre[q] if q == B - 1 else pre[q] + suf[q])
        c_ext(0 if q in (0, B - 1) else D)
        cnt, s0, s1, s2, s3, al, be, al2, ab, be2 = E[:10]
        t = s1 / s0
        N = t * al - be
        t2, tt = t * t, 2 * t
        Q = t2 * s0 - tt * s2 + s3
        SX2 = t2 * al2 - tt * ab + be2
        var = max(SX2 - N * N / cnt, 0.0) / (cnt - 1)
        thr = z * sqrt(cnt * var)
        lam = min(max(N / Q, 0.0), 1.0) if (Q > 0 and N > thr) else 0.0
        c_ext(26)
        lam_s = [lam] * G
        if r_out is not None:
            thr = r_out * (s0 / E[10])                    # 2 flops per context
            c_ext(2)
            pw, sw = [0.0] * G, [0.0] * G                 # within-context exclusive prefix / suffix of W
            for g in range(1, G):
                pw[g] = W[q, 0] if g == 1 else pw[g - 1] + W[q, g - 1]
                c_ext(0 if g == 1 else 1)
            for g in range(G - 2, -1, -1):
                sw[g] = W[q, G - 1] if g == G - 2 else sw[g + 1] + W[q, g + 1]
                c_ext(0 if g == G - 2 else 1)
            for g in range(G):
                wl = (sw[g] if g == 0 else (pw[g] if g == G - 1 else pw[g] + sw[g])) * (1.0 / (G - 1))
                c_ext((0 if g in (0, G - 1) else 1) + 1 + 1)      # combine, scale, compare
                if wl > thr:
                    lam_s[g] = 0.0
        for g in range(G):
            b[q, g] = loo[q, g] + lam_s[g] * (t - loo[q, g])
        c_ext(3 * G)
    return loo, b, c_loo.n, c_ext.n


def _e5_flops(N, G, v2=True):
    """Closed-form counts (B = N/G >= 3, G >= 2): LOO path, EWS extra (v1: B(15G+53)-60; v2 adds B(5G-1)-6 for
    the sample-count monoid entry and the per-sample energy-outlier test), workspace bytes (binary64), wire scalars."""
    B = N // G
    loo = B * (5 * G - 6)
    extra = B * (15 * G + 53) - 60 + ((B * (5 * G - 1) - 6) if v2 else 0)
    D = 11 if v2 else 10
    return dict(B=B, loo=loo, ews=loo + extra, extra=extra, ratio=(loo + extra) / loo,
                bytes=8 * (2 * D + 2) * B + (8 * N if v2 else 0), wire=2 * 8 * D)


def test_e5_complexity_counts_match_instrumented_reference():
    """Exact op counts of the instrumented scalar implementation equal the closed forms B(5G-6) (LOO path incl.
    advantage), B(15G+53)-60 (EWS v1 extra) and B(20G+52)-66 (EWS v2 extra); output equals the reference to 1e-13."""
    rng = np.random.default_rng(4)
    for B, G in ((5, 3), (7, 4), (9, 8), (4, 16)):
        R = (rng.random((B, G)) < 0.4).astype(float)
        W = rng.uniform(0.5, 3.0, (B, G))
        W[1] *= 30.0                                      # make the v2 fallback fire somewhere
        for r_out in (None, R_OUT):
            loo, b, n_loo, n_ext = _e5_counted_ews(R, W, r_out=r_out)
            f = _e5_flops(B * G, G, v2=r_out is not None)
            assert n_loo == f['loo'] and n_ext == f['extra'], (B, G, n_loo, n_ext, f)
            bref, _, _ = _e5_ews_baseline(R, W, n_min=1, r_out=r_out)
            assert np.abs(b - bref).max() < 1e-13


# ============================================================================== table generation (not a test)
def _e5_adversarial_instances():
    """Rare high-energy contexts (no endogeneity, success rates 1/8 and 7/8) among short p = 1/2 contexts."""
    sh = _e5_mom_u2(1, 1, 1)
    out = {}
    for L in (4, 8, 32, 128):
        lo, hi = _e5_mom_u2(L, 3, 1), _e5_mom_u2(L, 3, 7)
        for ns in ((30, 1, 1), (62, 1, 1), (126, 1, 1)):
            out[f"{ns[0]} short + 2 long (L={L})"] = [sh] * ns[0] + [lo] * ns[1] + [hi] * ns[2]
    return out


def _e5_reward_outlier_instances():
    """cx3's kill of v2 and relatives: near-solved / near-dead contexts plus constant-reward contexts of typical energy."""
    u2, A = _e5_mom_u2, _e5_mom_A
    out = {}
    for (L, dpt, ns) in ((6, 6, 63), (4, 4, 15)):
        near = u2(L, dpt, ns)
        for em in (1.0, 3.99):
            dead = dict(u2(L, dpt, 0))
            dead.update(e0=near['ES2'] * em, e1=near['ES2'] * em, ES2=near['ES2'] * em)
            for B in (32, 64, 128):
                out[f"near p={ns}/{2 ** dpt} + 1 dead (energy x{em}), B={B}"] = [near] * (B - 1) + [dead]
            out[f"near p={ns}/{2 ** dpt} + 4 dead (energy x{em}), B=64"] = [near] * 60 + [dead] * 4
    nsv, ndv = u2(6, 6, 63), u2(6, 6, 1)
    for B in (32, 64):
        out[f"90% near-solved + 10% near-dead + 1 dead, B={B}"] = [nsv] * (B - 1 - B // 10) + [ndv] * (B // 10) + [u2(6, 6, 0)]
        out[f"near-dead + 1 solved, B={B}"] = [ndv] * (B - 1) + [u2(6, 6, 64)]
    for L in (64, 2048):
        out[f"63 A(.5) + 1 dead of length {L}, B=64"] = [A(.5)] * 63 + [u2(L, 3, 0)]
    return out


def _e5_print_tables(M16=20000, M64=6000, Madv=2000):
    print("Table 2: risk / constant-LOO risk.  exact for B = 4, Rao-Blackwellised MC otherwise (max SE in brackets)")
    print("instance | G | B | Zeng lam* | Zeng plug-in | lam_grad | pooled EW | EWS raw | EWS v1 | EWS v2 | EWS v2.1 | LOO risk")
    for name, (types, wts) in _e5_instances().items():
        for G in (4, 8, 16):
            for B in (32, 64):
                n = _e5_alloc(B, wts)
                moms = sum([[t] * k for t, k in zip(types, n)], [])
                r, se = _e5_aggregate(G, moms, M=M16 if B <= 32 else M64, seed=G * 1000 + B)
                L = r['loo']
                print(f"{name} | {G} | {B} | {r['zeng_oracle'] / L:.3f} | {r['zeng_plugin'] / L:.3f} | "
                      f"{r['lam_grad'] / L:.3f} | {r['pooled_ew'] / L:.3f} | {r['ews_raw'] / L:.3f} | "
                      f"{r['ews1'] / L:.3f} | {r['ews'] / L:.3f} | {r['ews21'] / L:.3f} | {L:.4f} [{max(se.values()) / L:.4f}]",
                      flush=True)
    for title, inst in (("Table 5: rare high-energy contexts", _e5_adversarial_instances()),
                        ("Table 6: constant-reward contexts of typical energy (cx3)", _e5_reward_outlier_instances())):
        print(title)
        print("instance | B | G | Zeng plug-in | lam_grad | pooled EW | EWS raw | EWS v1 | EWS v2 | EWS v2.1")
        for name, moms in inst.items():
            for G in (4, 8, 16):
                r, se = _e5_aggregate(G, moms, M=Madv if len(moms) <= 64 else Madv // 2, seed=7 + G)
                L = r['loo']
                print(f"{name} | {len(moms)} | {G} | {r['zeng_plugin'] / L:.3f} | {r['lam_grad'] / L:.3f} | "
                      f"{r['pooled_ew'] / L:.3f} | {r['ews_raw'] / L:.3f} | {r['ews1'] / L:.3f} | {r['ews'] / L:.3f} | "
                      f"{r['ews21'] / L:.3f} [{max(se.values()) / L:.4f}]", flush=True)


# ====================================================================================================
# PART [e5fp]  (merged from scratch/coord-3/wave3/fp/test_fp_e5.py)
# ====================================================================================================
"""FP-E5: rounding of the EWS shrinkage coefficient lam = clip(N/Q, 0, 1) (FP_E5.md).

Op order of scratch/coord-3/wave3/e5/test_e5_shrinkage.py (_e5_stats_from_samples / _e5_exclusive / _e5_rule), with an
optional tau-free shift c (c = 0 reproduces the E5 code).  Reference: exact rationals.  Self-contained.
u = 2^-8 for (1,8,7) (unit roundoff), 2^-24 binary32, 2^-53 binary64.
"""
import os
import sys
from fractions import Fraction as Fr

import numpy as np

_e5fp_d = os.path.dirname(os.path.abspath(__file__))
while not os.path.exists(os.path.join(_e5fp_d, "verify", "float_formats.py")):
    _e5fp_d = os.path.dirname(_e5fp_d)
sys.path.insert(0, os.path.join(_e5fp_d, "verify"))
from float_formats import rn_1_8_7  # noqa: E402


class _E5fpFmt:
    def __init__(self, name):
        self.name = name
        self.u = {"b64": 2.0 ** -53, "b32": 2.0 ** -24, "f7": 2.0 ** -8}[name]

    def R(self, x):
        if self.name == "f7":
            return rn_1_8_7(np.asarray(x, dtype=np.float32)).astype(np.float64)
        if self.name == "b32":
            return np.asarray(x, dtype=np.float32).astype(np.float64)
        return np.asarray(x, dtype=np.float64)

    def op(self, f, a, b):
        if self.name == "b64":
            return np.asarray(f(np.float64(a) if np.isscalar(a) else a, b), dtype=np.float64)
        with np.errstate(all="ignore"):
            return self.R(f(np.asarray(a, dtype=np.float32), np.asarray(b, dtype=np.float32)))

    def gamma(self, n):
        return n * self.u / (1 - n * self.u) if n * self.u < 1 else np.inf


_E5FP = {k: _E5fpFmt(k) for k in ("b64", "b32", "f7")}


def _e5fp_inv(x):
    return 1.0 / (1.0 - x) if x < 1 else np.inf


def _e5fp_world(kind, B=64, G=8, seed=0):
    rng = np.random.default_rng(seed)
    if kind == "homog":
        R = (rng.random((B, G)) < 0.5).astype(float)
        W = 400 * rng.uniform(0.5, 1.5, (B, G))
    elif kind == "endog":
        p = rng.uniform(0.1, 0.9, B)
        R = (rng.random((B, G)) < p[:, None]).astype(float)
        W = np.where(R > 0, 300.0, 900.0) * rng.uniform(0.8, 1.2, (B, G))
    elif kind == "saturated":
        p = rng.uniform(0.95, 1.0, B)
        R = (rng.random((B, G)) < p[:, None]).astype(float)
        W = np.where(R > 0, 300.0, 900.0) * rng.uniform(0.8, 1.2, (B, G))
    elif kind == "realR_tight":                        # reward-model scores 0.7 +- 1e-3
        R = 0.7 + 1e-3 * rng.standard_normal((B, G))
        W = 500 * rng.uniform(0.9, 1.1, (B, G))
    elif kind == "exceptional":
        p = np.where(np.arange(B) % 2 == 0, 1 / 3, 2 / 3)
        R = (rng.random((B, G)) < p[:, None]).astype(float)
        A = (np.arange(B) % 2 == 0)[:, None]
        W = np.where(A, np.where(R > 0, 1.0, 3.0), np.where(R > 0, 3.0, 1.0)) * 100
    return R, W


def _e5fp_path(F, R, W, c=0.0):
    """Computed t, N, Q (shift c; c = 0 is the E5 code) and the computable bounds E_Q (Thm 3.1), E_N (Thm 3.2)."""
    B, G = R.shape
    u, g = F.u, F.gamma
    add, sub, mul, div = (lambda a, b: F.op(np.add, a, b)), (lambda a, b: F.op(np.subtract, a, b)), \
        (lambda a, b: F.op(np.multiply, a, b)), (lambda a, b: F.op(np.divide, a, b))
    st, ing = [], []
    for q in range(B):
        Rq, Wq = F.R(R[q]), F.R(W[q])
        pre, suf = [0.0], [0.0]
        for i in range(G - 1):
            pre.append(float(add(pre[-1], Rq[i])))
            suf.append(float(add(suf[-1], Rq[G - 1 - i])))
        suf = suf[::-1]
        l = np.array([float(div(add(pre[i], suf[i]), G - 1)) for i in range(G)])
        a = sub(l, c)
        d = mul(Wq, sub(Rq, l))
        terms = [Wq, mul(Wq, Rq), mul(Wq, a), mul(mul(Wq, a), a), d, mul(d, a)]
        row = []
        for x in terms:                                  # recursive sum over the context's samples
            acc = x[0]
            for v in x[1:]:
                acc = float(add(acc, v))
            row.append(float(acc))
        st.append(row)
        ing.append([np.sum(Wq * np.abs(a)), np.sum(Wq * l), np.sum(Wq * l * np.abs(a)), np.sum(Wq * l * l),
                    np.sum(np.abs(d)), np.sum(np.abs(d * a)), np.sum(np.abs(d) * l)])
    S, X = np.array(st), np.array(ing)
    zero = np.zeros(S.shape[1])
    pre, suf = [zero], [zero]
    for q in range(B - 1):                               # exclusive prefix + suffix over contexts
        pre.append(add(pre[-1], S[q]))
        suf.append(add(suf[-1], S[B - 1 - q]))
    suf = suf[::-1]
    E = np.array([add(pre[q], suf[q]) for q in range(B)])
    s0, sR, s1, s2, al, bec = E.T
    t = div(sR, s0)
    tau = sub(t, c)
    N = sub(mul(tau, al), bec)
    Q = add(sub(mul(mul(tau, tau), s0), mul(mul(2.0, tau), s1)), s2)
    # ---- bounds (ingredients: exclusive binary64 sums of computed quantities, inflated) ----
    m = G + B - 2
    gp = g(G - 1) * _e5fp_inv(g(G - 1))
    A1, L1, LA, L2, D1, DA, DL = (X.sum(0)[None, :] - X).T * _e5fp_inv(g(m + 3)) * (1 + 1e-12)
    A2, S0 = s2 * _e5fp_inv(g(m + 2)), s0 * _e5fp_inv(g(m))
    et = u * np.abs(tau) + g(2 * m + 2) * t * _e5fp_inv(g(2 * m + 2))
    EQ = (g(4) * (tau * tau * s0 + 2 * np.abs(tau) * np.abs(s1) + s2)
          + tau * tau * g(m) * S0 + 2 * np.abs(tau) * g(m + 1) * A1 + g(m + 2) * A2
          + et * (2 * np.abs(tau) + et) * S0 + 2 * et * A1
          + (2 * np.abs(tau) + 2 * et) * (u * A1 + gp * L1) + 2 * (u * A2 + gp * LA) + 2 * u * u * A2 + 2 * gp * gp * L2)
    sd = 2 * u / (1 - u) * D1 + gp * L1
    sda = 2 * u / (1 - u) * DA + gp * LA
    sdh = u * DA + gp * DL
    EN = (g(2) * (np.abs(tau) * np.abs(al) + np.abs(bec)) + np.abs(tau) * g(m) * D1 + g(m + 1) * DA
          + np.abs(tau) * sd + sda + et * (D1 + sd) + sdh + 2 * u / (1 - u) * sdh + gp * (u * LA + gp * L2))
    return dict(t=t, N=N, Q=Q, EQ=np.nan_to_num(EQ, nan=np.inf), EN=np.nan_to_num(EN, nan=np.inf), u=u)


def _e5fp_exact(R, W):
    """exact (N, Q) per context from the rationals of the (binary64) inputs."""
    B, G = R.shape
    per = []
    for q in range(B):
        Rq = [Fr(float(x)) for x in R[q]]
        Wq = [Fr(float(x)) for x in W[q]]
        T = sum(Rq)
        l = [(T - r) / (G - 1) for r in Rq]
        d = [w * (r - li) for w, r, li in zip(Wq, Rq, l)]
        per.append([sum(Wq), sum(w * r for w, r in zip(Wq, Rq)), sum(w * li for w, li in zip(Wq, l)),
                    sum(w * li * li for w, li in zip(Wq, l)), sum(d), sum(di * li for di, li in zip(d, l))])
    tot = [sum(p[i] for p in per) for i in range(6)]
    N, Q = [], []
    for q in range(B):
        s0, sR, s2, s3, al, be = [tot[i] - per[q][i] for i in range(6)]
        t = sR / s0
        N.append(t * al - be)
        Q.append(t * t * s0 - 2 * t * s2 + s3)
    return N, Q


def _e5fp_inputs(F, R, W):
    """inputs as the format stores them (so the exact reference sees the same data)."""
    return F.R(R), F.R(W)


def _e5fp_guarded(p):
    """Thm 3.3 rounding guard: lam = 0 unless Q > E_Q and N > tau_N; else min(1, N/Q)."""
    u, N, Q, EN, EQ = p["u"], p["N"], p["Q"], p["EN"], p["EQ"]
    with np.errstate(all="ignore"):
        den = Q * (1 - u) - (1 + u) * EQ
        tauN = np.where(den > 0, 2 * Q * EN / np.where(den > 0, den, 1.0), np.inf)
        ok = (Q > EQ) & (den > 0) & (N > tauN)
        return np.where(ok, np.minimum(1.0, N / np.where(Q > 0, Q, 1.0)), 0.0), ok


_E5FP_WORLDS = ("homog", "endog", "saturated", "realR_tight", "exceptional")


def test_e5fp_Q_and_N_bounds_thm31_thm32():
    for kind in _E5FP_WORLDS:
        for fn in ("b64", "b32", "f7"):
            F = _E5FP[fn]
            R, W = _e5fp_inputs(F, *_e5fp_world(kind, B=32, G=8))
            N, Q = _e5fp_exact(R, W)
            for c in (0.0, 0.7):
                p = _e5fp_path(F, R, W, c)
                dQ = np.array([abs(Fr(float(x)) - y) for x, y in zip(p["Q"], Q)], dtype=float)
                dN = np.array([abs(Fr(float(x)) - y) for x, y in zip(p["N"], N)], dtype=float)
                assert np.all(dQ <= p["EQ"]), (kind, fn, c, np.max(dQ / p["EQ"]))
                assert np.all(dN <= p["EN"]), (kind, fn, c, np.max(dN / p["EN"]))


def _e5fp_lost_gain(lam_hat, N, Q):
    """fraction of the optimal gain N^2/Q (over LOO) lost by lam_hat, per context with N > 0 (exact)."""
    out = []
    for lh, n, q in zip(lam_hat, N, Q):
        if n > 0 and q > 0:
            L, ls = Fr(float(lh)), min(n / q, Fr(1))
            out.append(float((L * (L * q - 2 * n) - ls * (ls * q - 2 * n)) / (n * n / q)))
    return np.array(out)


def test_e5fp_expanded_Q_failing_inputs():
    """(a) binary32, reward-model scores 0.7 +- 1e-3 (kappa_Q ~ 1e7): the E5 code's expanded Q is <= 0 in several
    contexts, lam is garbage and whole contexts lose 100 % of the shrinkage gain; the tau-free shift c = 0.7 is
    accurate; the rounding guard on the unshifted form refuses (LOO) instead of returning garbage.
    (b) (1,8,7) coefficient path, exceptional world: the unguarded coefficient is strictly WORSE than LOO."""
    F = _E5FP["b32"]
    R, W = _e5fp_inputs(F, *_e5fp_world("realR_tight"))
    N, Q = _e5fp_exact(R, W)
    lam = np.array([float(min(max(n / q, 0), 1)) for n, q in zip(N, Q)])
    unguarded = lambda p: np.where(p["Q"] > 0, np.clip(p["N"] / np.where(p["Q"] > 0, p["Q"], 1), 0, 1), 0.0)
    p0 = _e5fp_path(F, R, W, 0.0)
    lam0 = unguarded(p0)
    assert np.sum(p0["Q"] <= 0) >= 5                                 # true Q > 0 in every context
    assert np.max(np.abs(lam0 - lam)) > 0.5
    assert _e5fp_lost_gain(lam0, N, Q).max() >= 0.99
    p7 = _e5fp_path(F, R, W, 0.7)
    assert np.max(np.abs(unguarded(p7) - lam)) < 1e-3
    assert _e5fp_lost_gain(unguarded(p7), N, Q).max() < 1e-5
    lg, ok = _e5fp_guarded(p0)
    assert ok.sum() == 0
    lg7, ok7 = _e5fp_guarded(p7)
    assert ok7.mean() > 0.9 and _e5fp_lost_gain(lg7, N, Q).max() < 1e-5
    # (b)
    F7 = _E5FP["f7"]
    R, W = _e5fp_inputs(F7, *_e5fp_world("exceptional", B=64, G=8, seed=1))
    N, Q = _e5fp_exact(R, W)
    p = _e5fp_path(F7, R, W, 0.0)
    lu = unguarded(p)
    assert sum(Fr(float(l)) * (Fr(float(l)) * q - 2 * n) > 0 for l, n, q in zip(lu, N, Q)) >= 1
    lg, ok = _e5fp_guarded(p)
    assert all(Fr(float(l)) * (Fr(float(l)) * q - 2 * n) <= 0 for l, n, q in zip(lg, N, Q))


def test_e5fp_guarded_rule_never_worse_than_loo_thm33():
    for kind in _E5FP_WORLDS:
        for fn in ("b64", "b32", "f7"):
            F = _E5FP[fn]
            R, W = _e5fp_inputs(F, *_e5fp_world(kind, B=32, G=8, seed=1))
            N, Q = _e5fp_exact(R, W)
            for c in (0.0, 0.7):
                lam, ok = _e5fp_guarded(_e5fp_path(F, R, W, c))
                for lh, n, q, o in zip(lam, N, Q, ok):
                    if o:
                        L = Fr(float(lh))
                        assert n > 0 and q > 0 and L * (L * q - 2 * n) < 0     # Risk(lam) < Risk(LOO), exactly
                    else:
                        assert lh == 0.0
                if fn == "b64" and kind != "exceptional":
                    pos = np.array([n > 0 for n in N])
                    assert np.all(ok[pos])                     # binary64 certifies every context with N > 0


def test_e5fp_conditioning_N_vs_Q():
    """N is well conditioned (sum |d| (|t| + l) / |N| small) for binary rewards; Q is the cancellation hotspot."""
    for kind, kQmin in (("homog", 10), ("saturated", 100), ("realR_tight", 1e6)):
        R, W = _e5fp_world(kind, B=32, G=8, seed=2)
        N, Q = _e5fp_exact(R, W)
        G = R.shape[1]
        loo = (R.sum(1, keepdims=True) - R) / (G - 1)
        d = W * (R - loo)
        totW, totWR = W.sum(), (W * R).sum()
        kN, kQ = [], []
        for q in range(R.shape[0]):
            msk = np.arange(R.shape[0]) != q
            t = (totWR - (W[q] * R[q]).sum()) / (totW - W[q].sum())
            magN = np.sum(np.abs(d[msk]) * (t + loo[msk]))
            magQ = np.sum(W[msk] * (t * t + 2 * t * loo[msk] + loo[msk] ** 2))
            kN.append(magN / abs(float(N[q])))
            kQ.append(magQ / float(Q[q]))
        if kind != "realR_tight":
            assert np.median(kN) < 50
        assert np.median(kQ) > kQmin


def test_e5fp_f7_coefficient_path_is_refused():
    """(1,8,7) arithmetic for the coefficient path: the expanded Q goes non-positive (saturated world) and the
    computable bounds are vacuous, so the guard returns LOO for (almost) every context."""
    F = _E5FP["f7"]
    R, W = _e5fp_inputs(F, *_e5fp_world("saturated", B=64, G=8, seed=3))
    N, Q = _e5fp_exact(R, W)
    p = _e5fp_path(F, R, W, 0.0)
    assert np.sum(p["Q"] <= 0) >= 5
    lam, ok = _e5fp_guarded(p)
    assert ok.mean() <= 0.1


def test_e5fp_excess_risk_is_quadratic_in_coefficient_error():
    """Risk(lam) - Risk(LOO) = lam (lam Q - 2 N) (E1 Thm 3.4), so Risk(lamhat) - Risk(lam*) = Q (lamhat - lam*)^2 and
    the fraction of the optimal gain N^2/Q that is lost equals ((lamhat - lam*)/lam*)^2."""
    F = _E5FP["b32"]
    R, W = _e5fp_inputs(F, *_e5fp_world("endog", B=32, G=8, seed=4))
    N, Q = _e5fp_exact(R, W)
    p = _e5fp_path(F, R, W, 0.0)
    lam, ok = _e5fp_guarded(p)
    for lh, n, q in zip(lam, N, Q):
        if n > 0 and n < q:
            ls, L = n / q, Fr(float(lh))
            risk = lambda x: x * (x * q - 2 * n)
            assert risk(L) - risk(ls) == q * (L - ls) ** 2
            assert float((risk(L) - risk(ls)) / (n * n / q)) <= 1e-8   # binary32: lost gain <= 1e-8


def _e5fp_var_path(F, R, W, c, p, z=1.645):
    """Guard variance var = max(tau^2 al2 - 2 tau ab + be2 - N^2/n, 0)/(n-1) in F (shift c; c = 0 is the E5 code) and
    the computable bound E_var (Thm 3.5), plus the certified CI decision."""
    B, G = R.shape
    u, g = F.u, F.gamma
    add, sub, mul, div = (lambda a, b: F.op(np.add, a, b)), (lambda a, b: F.op(np.subtract, a, b)), \
        (lambda a, b: F.op(np.multiply, a, b)), (lambda a, b: F.op(np.divide, a, b))
    gp = g(G - 1) * _e5fp_inv(g(G - 1))
    al, be, dal, dbe, prods = [], [], [], [], []
    for q in range(B):
        Rq, Wq = F.R(R[q]), F.R(W[q])
        pre, suf = [0.0], [0.0]
        for i in range(G - 1):
            pre.append(float(add(pre[-1], Rq[i])))
            suf.append(float(add(suf[-1], Rq[G - 1 - i])))
        suf = suf[::-1]
        l = np.array([float(div(add(pre[i], suf[i]), G - 1)) for i in range(G)])
        a = sub(l, c)
        d = mul(Wq, sub(Rq, l))
        da = mul(d, a)
        acc_a, acc_b = d[0], da[0]
        for i in range(1, G):
            acc_a, acc_b = float(add(acc_a, d[i])), float(add(acc_b, da[i]))
        dl = 2 * u / (1 - u) * np.abs(d) + gp * Wq * l                    # >= |d^ - d|
        h = u * np.abs(a) + gp * l                                         # >= |a^ - a|
        dal.append(g(G - 1) * np.sum(np.abs(d)) * (1 + 1e-12) + dl.sum())
        dbe.append(g(G) * np.sum(np.abs(d * a)) * (1 + 1e-12) + np.sum(dl * np.abs(a) + (np.abs(d) + dl) * h))
        al.append(acc_a)
        be.append(acc_b)
        prods.append([float(mul(acc_a, acc_a)), float(mul(acc_a, acc_b)), float(mul(acc_b, acc_b))])
    al, be, dal, dbe, P = map(np.array, (al, be, dal, dbe, prods))
    zero = np.zeros(3)
    pre, suf = [zero], [zero]
    for q in range(B - 1):
        pre.append(add(pre[-1], P[q]))
        suf.append(add(suf[-1], P[B - 1 - q]))
    suf = suf[::-1]
    Ex = np.array([add(pre[q], suf[q]) for q in range(B)])
    tau, N, EN = sub(p["t"], c), p["N"], p["EN"]
    n = float(B - 1)
    V1 = add(sub(mul(mul(tau, tau), Ex[:, 0]), mul(mul(2.0, tau), Ex[:, 1])), Ex[:, 2])
    V = sub(V1, div(mul(N, N), n))
    var = div(np.maximum(V, 0.0), n - 1)
    # ---- bound ----
    et = u * np.abs(tau) + g(2 * (G + B - 2) + 2) * p["t"] * _e5fp_inv(g(2 * (G + B - 2) + 2))
    excl = lambda x: x.sum() - x                                          # binary64 exclusive sums of ingredients
    infl = _e5fp_inv(g(B + 2)) * (1 + 1e-12)
    A2, AB, B2 = excl(al ** 2) * infl, excl(np.abs(al * be)) * infl, excl(be ** 2) * infl
    ta = np.abs(tau) + et
    MV = tau * tau * A2 + 2 * np.abs(tau) * AB + B2
    cross = 2 * (np.abs(tau) * (et * A2 + ta * excl(np.abs(al) * dal) + excl(np.abs(al) * dbe))
                 + et * AB + ta * excl(np.abs(be) * dal) + excl(np.abs(be) * dbe))
    sq = 3 * (et * et * A2 + ta * ta * excl(dal ** 2) + excl(dbe ** 2))
    EV = g(B + 4) * MV + cross + sq + (g(2) * N * N + 2 * np.abs(N) * EN + EN * EN) / n + u * np.abs(V)
    Evar = EV / (n - 1) + u * var
    thr_hi = z * np.sqrt(n * (var + Evar))
    thr_lo = z * np.sqrt(n * np.maximum(var - Evar, 0.0))
    cert_pass = (N - EN) > thr_hi
    cert_fail = (N + EN) < thr_lo
    return dict(var=var, Evar=np.nan_to_num(Evar, nan=np.inf), cert_pass=cert_pass, cert_fail=cert_fail,
                naive_pass=N > z * np.sqrt(n * var))


def _e5fp_exact_var(R, W):
    B, G = R.shape
    per, ab = [], []
    for q in range(B):
        Rq = [Fr(float(x)) for x in R[q]]
        Wq = [Fr(float(x)) for x in W[q]]
        T = sum(Rq)
        l = [(T - r) / (G - 1) for r in Rq]
        d = [w * (r - li) for w, r, li in zip(Wq, Rq, l)]
        per.append((sum(Wq), sum(w * r for w, r in zip(Wq, Rq))))
        ab.append((sum(d), sum(di * li for di, li in zip(d, l))))
    S0, S1 = sum(x for x, _ in per), sum(y for _, y in per)
    out = []
    n = B - 1
    for q in range(B):
        t = (S1 - per[q][1]) / (S0 - per[q][0])
        X = [t * a - b for j, (a, b) in enumerate(ab) if j != q]
        N = sum(X)
        out.append((max(sum(x * x for x in X) - N * N / n, Fr(0)) / (n - 1), N))
    return out


def test_e5fp_guard_variance_bound_and_certified_ci_thm35():
    """Hazard (iii): the one-pass guard variance has a computable bound (Thm 3.5); the CI decision N > z sqrt(n var)
    is certified equal to the exact-arithmetic decision whenever it is outside the band, and the band is empty in
    binary64 and small in binary32 for binary rewards."""
    z = 1.645
    for kind in ("homog", "saturated", "realR_tight", "exceptional"):
        for fn in ("b64", "b32", "f7"):
            F = _E5FP[fn]
            R, W = _e5fp_inputs(F, *_e5fp_world(kind, B=32, G=8, seed=6))
            ex = _e5fp_exact_var(R, W)
            for c in (0.0, 0.7):
                p = _e5fp_path(F, R, W, c)
                v = _e5fp_var_path(F, R, W, c, p, z)
                for i, (var_ex, N_ex) in enumerate(ex):
                    assert abs(Fr(float(v["var"][i])) - var_ex) <= Fr(float(v["Evar"][i])) * (1 + Fr(1, 10 ** 9)), \
                        (kind, fn, c, i)
                    exact_pass = N_ex > 0 and N_ex * N_ex > Fr(z) ** 2 * (len(ex) - 1) * var_ex
                    if v["cert_pass"][i]:
                        assert exact_pass
                    if v["cert_fail"][i]:
                        assert not exact_pass
                if fn == "b64":
                    assert np.all(v["cert_pass"] | v["cert_fail"]), (kind, c)   # binary64: no ambiguous context


# ====================================================================================================
# PART [e5i]  (merged from scratch/coord-3/wave3/e9/test_impl_e5.py)
# ====================================================================================================
"""Gate-2 tests for impl/e5_ews_crossfit_shrinkage.py (owned by impl-e1e2; the v2 / v1 rule is pinned via _PIN,
the v2.1 default is covered by scratch/coord-3/wave3/impl-e1e2/test_impl_e5_v2.py): naive binary64 loop oracle, exact
unbiasedness by enumeration, bitwise tau-freeness of the rounded coefficients, LOO bit-identity at lam = 0, derived
(1,8,7) / binary32 parity bound, ragged / non-divisible / G = 1 edge cases, PART_E5 §7 operation counts.
Self-contained; target < 4 s."""

import itertools
import math
import os
import sys

import numpy as np
import pytest


def _impl_dir():
    d = os.path.dirname(os.path.abspath(__file__))
    while d != os.path.dirname(d):
        if os.path.isfile(os.path.join(d, "impl", "e5_ews_crossfit_shrinkage.py")):
            return os.path.join(d, "impl")
        d = os.path.dirname(d)
    raise RuntimeError("impl/ not found")


sys.path.insert(0, _impl_dir())
import e5_ews_crossfit_shrinkage as E5  # noqa: E402
from e1_unbiased_baselines_shrinkage_tilt import loo_mean  # noqa: E402

TOL = 1e-11
_PIN = {k: None for k in ("split", "c_near") if k in __import__("inspect").signature(E5.ews_baseline).parameters}
# pins the v2 / v1 rule (v2.1 split gate and v2.2 c_near gate off); the e5 default rule is impl-e1e2's suite
U = {"b32": (2.0 ** -24, 2.0 ** -24), "e7": (2.0 ** -24, 2.0 ** -8), "f7": (2.0 ** -8, 2.0 ** -8)}   # (u_op, u_store)


def naive_ews(R, W, gid, n_min=E5.N_MIN_OTHER, z=E5.Z_GUARD, r_out=E5.R_OUT, fill=0.0):
    """PART_E5 §1 (v2: per-sample energy-outlier fallback; r_out = None -> v1): explicit binary64 loops."""
    ctx = sorted(set(gid.tolist()))
    loo, wloo, st = {}, {}, {}
    for q in ctx:
        idx = [i for i in range(len(R)) if gid[i] == q]
        G = len(idx)
        for i in idx:
            loo[i] = sum(R[j] for j in idx if j != i) / (G - 1) if G > 1 else fill
            wloo[i] = sum(W[j] for j in idx if j != i) / (G - 1) if G > 1 else fill
        if G < 2:
            st[q] = [0.0] * 11
            continue
        al = sum(W[i] * (R[i] - loo[i]) for i in idx)
        be = sum(W[i] * (R[i] - loo[i]) * loo[i] for i in idx)
        st[q] = [1.0, sum(W[i] for i in idx), sum(W[i] * R[i] for i in idx), sum(W[i] * loo[i] for i in idx),
                 sum(W[i] * loo[i] ** 2 for i in idx), al, be, al * al, al * be, be * be, float(G)]
    b = np.zeros(len(R))
    for q in ctx:
        cnt, s0, s1, s2, s3, al, be, al2, ab, be2, ng = [sum(st[r][k] for r in ctx if r != q) for k in range(11)]
        active = len(ctx) > n_min and cnt >= n_min and s0 > 0
        t = s1 / s0 if active else 0.0
        lam = 0.0
        if active:
            N, Q, m = t * al - be, t * t * s0 - 2 * t * s2 + s3, max(cnt, 2)
            var = max(t * t * al2 - 2 * t * ab + be2 - N * N / m, 0) / (m - 1)
            if Q > 0 and N > z * math.sqrt(m * var):
                lam = min(max(N / Q, 0.0), 1.0)
        wbar = s0 / ng if ng > 0 else 0.0
        idx = [i for i in range(len(R)) if gid[i] == q]
        for i in idx:
            lg = 0.0 if (len(idx) == 1 or (r_out is not None and wloo[i] > r_out * wbar)) else lam
            b[i] = loo[i] + lg * (t - loo[i])
    return R - b


def fixture(rng, B, Gmax, binary=False, wint=False):
    n = rng.integers(1, Gmax + 1, B)
    gid = rng.permutation(np.repeat(rng.choice(10 ** 6, B, replace=False), n))
    diff = rng.random(B)[np.searchsorted(np.unique(gid), gid)]
    R = (rng.random(len(gid)) < diff).astype(float)
    if not binary:
        R = R * (0.4 + 0.6 * rng.random(len(gid)))
    W = rng.integers(1, 257, len(gid)).astype(float) if wint else rng.integers(1, 300, len(gid)) * (1.5 - R)
    return R, W, gid


@pytest.mark.parametrize("B,Gmax,z,r_out", [(66, 9, E5.Z_GUARD, E5.R_OUT), (100, 17, 0.0, E5.R_OUT),
                                            (32, 4, 0.0, E5.R_OUT), (70, 1, 0.0, E5.R_OUT), (31, 8, 0.0, E5.R_OUT),
                                            (80, 9, 0.0, None)])
def test_ews_matches_naive_loop_ragged(B, Gmax, z, r_out):
    rng = np.random.default_rng(B + Gmax)
    R, W, gid = fixture(rng, B, Gmax)
    W[gid == gid[0]] *= 64.0                                  # one high-energy context: exercises the v2 fallback
    A = E5.ews_advantages(R, gid, W, z=z, r_out=r_out, **_PIN)   # v2 / v1
    ref = naive_ews(R, W, gid, z=z, r_out=r_out)
    assert np.abs(A - ref).max() < TOL
    if z == 0.0 and B > 32 and Gmax > 1:                     # shrinkage genuinely active
        assert np.abs(A - E5.ews_advantages(R, gid, W, n_min=10 ** 9, **_PIN)).max() > 1e-3


def test_ews_matches_e5_theorist_reference():
    """Cross-check against _e5_ews_baseline (scratch/coord-3/wave3/e5/test_e5_shrinkage.py), v2 and v1, when present."""
    # merged file: _e5_ews_baseline is the theory part's reference, defined above in this module
    rng = np.random.default_rng(41)
    for B, G, r_out in [(40, 4, 4.0), (64, 8, 4.0), (100, 16, None), (33, 8, 4.0)]:
        R = (rng.random((B, G)) < rng.random((B, 1))).astype(float)
        W = rng.integers(1, 200, (B, G)) * (1.5 - R)
        W[:2] *= 64.0
        b_ref = _e5_ews_baseline(R, W, r_out=r_out)[0]
        b = E5.ews_baseline(R.ravel(), W.ravel(), np.arange(0, B * G + 1, G), r_out=r_out, **_PIN)[0].reshape(B, G)
        assert np.abs(b - b_ref).max() < TOL


@pytest.mark.parametrize("fmt", ["b64", "b32", "e7", "f7"])
def test_lam_zero_is_loo_bit_for_bit(fmt):
    rng = np.random.default_rng(3)
    for B, kw in [(31, {}), (200, dict(z=np.inf)), (128, dict(n_min=10 ** 6)), (90, dict(r_out=0.0))]:
        R, W, gid = fixture(rng, B, 16)
        o, off, inv = E5.csr(gid)
        b, lam, t = E5.ews_baseline(R[o], W[o], off, fmt=fmt, **kw)
        assert not lam.any() and b.tobytes() == loo_mean(R[o], off, fmt=fmt).tobytes()


@pytest.mark.parametrize("sizes", [(2, 2, 2), (2, 2, 2, 1)])
def test_ews_exactly_unbiased_by_enumeration(sizes):
    """One-step 3-armed bandit contexts, rule forced active (n_min = 1, z = 0): E[ghat] = mean_q grad J_q (Thm E5.1)."""
    rng = np.random.default_rng(22)
    B, K = len(sizes), 3
    P = np.exp(rng.standard_normal((B, K)))
    P /= P.sum(1, keepdims=True)
    r = rng.random((B, K))
    Wa = 1 - 2 * P + (P ** 2).sum(1, keepdims=True)
    q = np.repeat(np.arange(B), sizes)
    off = np.r_[0, np.cumsum(sizes)]
    gJ = np.stack([P[k] * (r[k] - P[k] @ r[k]) for k in range(B)])
    Eg, moved = np.zeros((B, K)), 0
    for t in itertools.product(range(K), repeat=len(q)):
        a = np.array(t)
        R, W = r[q, a], Wa[q, a]
        b, lam, _ = E5.ews_baseline(R, W, off, n_min=1, z=0.0)
        moved += lam.any()
        w = np.prod(P[q, a])
        for i in range(len(q)):
            Eg[q[i]] += w * (R[i] - b[i]) * (np.eye(K)[a[i]] - P[q[i]]) / sizes[q[i]]
    assert np.abs(Eg - gJ).max() < 1e-13 and moved > 50


@pytest.mark.parametrize("fmt", ["b64", "b32", "e7", "f7"])
def test_rounded_coefficients_are_functions_of_the_other_contexts(fmt):
    """Thm E5.1(b): (lam_q, t_q, wbar_q) bitwise invariant to context q's data; b_g invariant to (R_g, W_g)."""
    rng = np.random.default_rng(5)
    R, W, gid = fixture(rng, 90, 8)
    o, off, inv = E5.csr(gid)
    R, W = R[o], W[o]
    store = E5.fmt_ops(fmt)[0]

    def coefs(R, W):
        Rs, Ws = store(R), store(W)
        return E5.ews_coefficients(E5.exclusive_sums(E5.context_stats(Rs, Ws, loo_mean(Rs, off), off)), z=0.0)

    c0 = coefs(R, W)
    b0 = E5.ews_baseline(R, W, off, fmt=fmt, z=0.0)[0]
    assert c0[0].any()
    for q in (0, 17, 89):
        R2, W2 = R.copy(), W.copy()
        R2[off[q]:off[q + 1]] = rng.random(off[q + 1] - off[q])
        W2[off[q]:off[q + 1]] *= 3.7
        c2 = coefs(R2, W2)
        for x, y in zip(c0, c2):
            assert x[q].tobytes() == y[q].tobytes()
        if off[q + 1] - off[q] >= 2:                          # the other contexts do see a G >= 2 context change
            assert np.abs(c2[0] - c0[0]).max() > 0
    for g in (off[5], off[40] + 1, off[77]):
        R2, W2 = R.copy(), W.copy()
        R2[g], W2[g] = 0.123456789, W2[g] * 9.0
        assert E5.ews_baseline(R2, W2, off, fmt=fmt, z=0.0)[0][g].tobytes() == b0[g].tobytes()


@pytest.mark.parametrize("fmt", ["b32", "e7", "f7"])
def test_low_precision_parity_derived_bound(fmt):
    """Binary R and integer W <= 256 are exact in every format, so (lam, t) are identical to binary64 (asserted) and the
    error is per sample (fp3 mixed bound, specialised to this path; no fudge factor):
      |A_hat - A| <= u_s |A| + (1 + u_s) db,  db = (1-lam) beta_L LOO + u_s (|b| + (1-lam) beta_L LOO) + 1e-13 (LOO+t),
      beta_L = (1 + gamma_{2D+1}(u_op)) (1 + u_s) - 1,  D = ceil(log2 G_max)  (inside-outside LOO, THM-E1 B §2)."""
    u_op, u_s = U[fmt]
    rng = np.random.default_rng(7)
    for G in (4, 8, 16):
        B = 1024 // G + 3
        gid = np.repeat(np.arange(B), G)[: B * G - 5]           # non-divisible: last context ragged
        diff = rng.random(B)[gid]
        R = (rng.random(len(gid)) < diff).astype(float)
        W = rng.integers(1, 257, len(gid)).astype(float)
        o, off, inv = E5.csr(gid)
        b64, lam64, t64 = E5.ews_baseline(R, W, off, z=0.0)
        blo, lamlo, tlo = E5.ews_baseline(R, W, off, fmt=fmt, z=0.0)
        assert lam64.tobytes() == lamlo.tobytes() and t64.tobytes() == tlo.tobytes() and lam64.any()
        loo = loo_mean(R, off)
        D = math.ceil(math.log2(G))
        gam = (2 * D + 1) * u_op / (1 - (2 * D + 1) * u_op)
        betaL = (1 + gam) * (1 + u_s) - 1
        cg = np.repeat(np.arange(len(off) - 1), np.diff(off))
        lg = lam64
        tg = t64[cg]
        bL = (1 - lg) * betaL * loo
        db = bL + u_s * (np.abs(b64) + bL) + 1e-13 * (loo + tg)
        A64 = E5.ews_advantages(R, gid, W, z=0.0)
        Alo = E5.ews_advantages(R, gid, W, fmt=fmt, z=0.0)
        assert np.all(np.abs(Alo - A64) <= u_s * np.abs(A64) + (1 + u_s) * db)
        assert np.all(np.abs(blo - b64) <= db)


def test_operation_counts_match_part_e5_v2():
    assert E5.ews_flops(1024, 4) == (3584, 256 * 146 - 66, 8 * (24 * 256 + 1024))
    assert E5.ews_flops(32768, 16)[:2] == (151552, 2048 * 446 - 66)


# ====================================================================================================
# PART [e5v2]  (merged from scratch/coord-3/wave3/impl-e1e2/test_impl_e5_v2.py)
# ====================================================================================================
"""Gate-4 tests for impl/e5_ews_crossfit_shrinkage.py (EWS v2.2 default; v2.1, v2, v1 kept as options) and the impl/e1
wrappers that delegate to it.  (1) v2.2, v2.1, v2 and v1 against e5-theorist's references `_e5_ews22_baseline` /
`_e5_ews21_baseline` / `_e5_ews_baseline` (imported from scratch/coord-3/wave3/e5/test_e5_shrinkage.py) to < 1e-11, (2) ragged / G = 1 /
empty contexts against an independent loop oracle, (3) exact unbiasedness by enumeration (b64 and (1,8,7)),
(4) bitwise independence of t_q from context q and of lam_qg, b_g from sample g, (5) the constant-LOO fallback bit for
bit, (6) PART_E5 §7 counts.  Target < 5 s.
"""
import importlib.util
import itertools
from fractions import Fraction
import math
import pathlib
import sys

import numpy as np
import pytest

for _p in pathlib.Path(__file__).resolve().parents:
    if (_p / "impl" / "e5_ews_crossfit_shrinkage.py").exists():
        sys.path.insert(0, str(_p / "impl"))
        _REF = _p / "scratch" / "coord-3" / "wave3" / "e5" / "test_e5_shrinkage.py"
        break
import e1_unbiased_baselines_shrinkage_tilt as e1  # noqa: E402
import e5_ews_crossfit_shrinkage as E5  # noqa: E402

REF = sys.modules[__name__]   # merged file: the theory part above defines _e5_ews_baseline
V1 = dict(n_min=E5.N_MIN_OTHER_V1, r_out=None, split=None, c_near=None)
V2 = dict(split=None, c_near=None)
V21 = dict(c_near=None)


def ref(R, W, **kw):
    """e5's reference for the impl call with the same keywords: v2.2 (`_e5_ews22_baseline`, C_NEAR = 2.0) by default,
    v2.1 (`_e5_ews21_baseline`) for c_near=None, v2 / v1 (`_e5_ews_baseline`) for c_near=None and split=None."""
    kw = dict(kw)
    if "c_near" not in kw:
        return REF._e5_ews22_baseline(R, W, **kw)
    assert kw.pop("c_near") is None
    if "split" in kw and kw["split"] is None:
        return REF._e5_ews_baseline(R, W, **{k: v for k, v in kw.items() if k != "split"})
    return REF._e5_ews21_baseline(R, W, **kw)
FMTS = ("b64", "b32", "e7", "f7")


def batch(rng, B, G, binary=True, outliers=0, endo=True):
    p = rng.beta(0.5, 0.5, B)[:, None]
    R = (rng.random((B, G)) < p).astype(float) if binary else rng.random((B, G))
    W = (1.0 + (2.0 if endo else 0.0) * (R < 0.5)) * rng.gamma(4.0, 1.0, (B, G))
    W[:outliers] *= 64.0                                               # rare long, high-energy contexts
    return R, W, np.arange(0, B * G + 1, G)


def naive(R, W, off, n_min=E5.N_MIN_OTHER, z=E5.Z_GUARD, r_out=E5.R_OUT, fill=0.0, split=0.5, c_near=2.0):
    """PART_E5 §1 v2 (r_out=None: no outlier test) plus the v2.1 all-equal-peers gate (split=None: off) and the v2.2
    mixed-peer plausibility gate (c_near=None: off), by explicit loops over contexts and samples."""
    B = len(off) - 1
    ctx = [list(range(off[q], off[q + 1])) for q in range(B)]
    loo = np.array([math.fsum(R[j] for j in c if j != i) / (len(c) - 1) if len(c) > 1 else fill
                    for c in ctx for i in c])
    st = []
    for c in ctx:
        if len(c) < 2:
            st.append([0.0] * 11)
            continue
        d = [W[i] * (R[i] - loo[i]) for i in c]
        al, be = sum(d), sum(di * loo[i] for di, i in zip(d, c))
        st.append([1.0, sum(W[i] for i in c), sum(W[i] * R[i] for i in c), sum(W[i] * loo[i] for i in c),
                   sum(W[i] * loo[i] ** 2 for i in c), al, be, al * al, al * be, be * be, len(c)])
    strat = np.zeros(len(R), int)                                     # v2.1 strata from the OTHER rewards only
    for c in ctx:
        for i in c:
            peers = [R[j] for j in c if j != i]
            if peers and min(peers) == max(peers) and split is not None:
                strat[i] = 2 if peers[0] > split else 1
    ext = {}
    for side in (1, 2):
        rows = []
        for c in ctx:
            m = [i for i in c if strat[i] == side and len(c) >= 2]
            al_ = sum(W[i] * (R[i] - loo[i]) for i in m)
            be_ = sum(W[i] * (R[i] - loo[i]) * loo[i] for i in m)
            rows.append([sum(W[i] for i in m), sum(W[i] * loo[i] for i in m), sum(W[i] * loo[i] ** 2 for i in m),
                         al_, be_, al_ * al_, al_ * be_, be_ * be_])
        ext[side] = rows
    b = loo.copy()
    for q, c in enumerate(ctx):
        cnt, s0, s1, s2, s3, al, be, al2, ab, be2, ng = [sum(st[r][k] for r in range(B) if r != q) for k in range(11)]
        if cnt < n_min or s0 <= 0 or len(c) < 2:
            continue
        t = s1 / s0
        N, Q, m = t * al - be, t * t * s0 - 2 * t * s2 + s3, max(cnt, 2.0)
        var = max(t * t * al2 - 2 * t * ab + be2 - N * N / m, 0.0) / (m - 1)
        if Q <= 0 or (z is not None and (cnt < 2 or N <= z * math.sqrt(m * var))):
            continue
        lam = min(max(N / Q, 0.0), 1.0)
        lext = {}
        for side in (1, 2):
            e0, e2, e3, eal, ebe, eal2, eab, ebe2 = [sum(ext[side][r][k] for r in range(B) if r != q) for k in range(8)]
            eN, eQ = t * eal - ebe, t * t * e0 - 2 * t * e2 + e3
            ev = max(t * t * eal2 - 2 * t * eab + ebe2 - eN * eN / m, 0.0) / (m - 1)
            ok = eQ > 0 and (z is None or (cnt >= 2 and eN > z * math.sqrt(m * ev)))
            lext[side] = min(max(eN / eQ, 0.0), 1.0) if ok else 0.0
        for i in c:
            wloo = math.fsum(W[j] for j in c if j != i) / (len(c) - 1)
            if r_out is None or wloo <= r_out * s0 / ng:
                lg = lam if strat[i] == 0 else min(lam, lext[strat[i]])
                peers = [j for j in c if j != i]
                if c_near is not None and min(R[j] for j in peers) != max(R[j] for j in peers):
                    sw = math.fsum(W[j] for j in peers)
                    ew = math.fsum(W[j] * R[j] for j in peers) / sw if sw > 0 else loo[i]
                    se = math.sqrt(max(loo[i] * (1 - loo[i]), 0.0) / (len(c) - 1))
                    if not ((t - loo[i]) * (ew - loo[i]) > 0 or abs(t - loo[i]) <= c_near * se):
                        lg = 0.0
                b[i] = loo[i] + lg * (t - loo[i])
    return b


def test_v1_v2_match_e5_reference_and_e1_wrappers():
    rng = np.random.default_rng(1)
    seen = dict(active=0, outlier=0, guard=0)
    cases = [(20, 8, True, 0), (31, 8, True, 0), (32, 16, True, 0), (40, 4, False, 0), (63, 8, True, 2),
             (64, 8, True, 2), (128, 8, False, 2), (80, 8, True, 0), (48, 2, True, 0), (36, 2, False, 0)]
    for B, G, binary, outl in cases:
        R, W, off = batch(rng, B, G, binary, outl)
        for kw in ({}, V21, V2, V1, dict(z=None), dict(z=None, c_near=None), dict(z=None, split=None, c_near=None)):
            b, lam, t = E5.ews_baseline(R.ravel(), W.ravel(), off, **kw)
            rb, rl, rt = ref(R, W, **kw)
            assert np.abs(b - rb.ravel()).max() < 1e-11 and np.abs(lam - rl.ravel()).max() < 1e-11
            assert np.abs(t - rt).max() < 1e-11
            assert np.array_equal(e1.ews_baseline(R.ravel(), W.ravel(), off, **kw), b)          # delegation, bytes
            te, le = e1.ews_coeffs(R.ravel(), W.ravel(), off, **kw)
            assert np.array_equal(te, t) and np.array_equal(le, lam)
            seen["active"] += lam.max() > 0
        if outl and B >= 32:                           # v2 switches the 64x-energy contexts off, v1 does not
            l2 = E5.ews_baseline(R.ravel(), W.ravel(), off, **V2)[1].reshape(B, G)
            l1 = E5.ews_baseline(R.ravel(), W.ravel(), off, r_out=None, **V2)[1].reshape(B, G)
            assert np.all(l2[:outl] == 0) and l1[:outl].max() > 0
            seen["outlier"] += 1
    rng2 = np.random.default_rng(100)                  # near-deterministic contexts: the CI guard binds although N > 0
    R = (rng2.random((80, 32)) < np.where(np.arange(80) % 2 == 0, 0.03, 0.97)[:, None]).astype(float)
    W, off = rng2.gamma(4.0, 1.0, (80, 32)), np.arange(0, 80 * 32 + 1, 32)
    assert np.all(REF._e5_ews_baseline(R, W)[1] == 0) and np.all(REF._e5_ews_baseline(R, W, z=None)[1] > 0)
    assert np.all(E5.ews_baseline(R.ravel(), W.ravel(), off, **V2)[1] == 0)
    for kw in (dict(z=None, **V2), dict(z=None, c_near=None), dict(z=None)):
        assert np.abs(E5.ews_baseline(R.ravel(), W.ravel(), off, **kw)[1] - ref(R, W, **kw)[1].ravel()).max() < 1e-11
    assert seen["active"] >= 28 and seen["outlier"] == 3
    for B in (2, 3):                                   # n_min = 1: the CI test needs >= 2 other contexts (reference)
        R, W, off = batch(rng, B, 6, binary=False)
        for kw in (dict(n_min=1, z=0.0), dict(n_min=1, z=None), dict(n_min=1, z=None, c_near=None),
                   dict(n_min=1, z=None, split=None, c_near=None)):
            lam, rl = E5.ews_baseline(R.ravel(), W.ravel(), off, **kw)[1], ref(R, W, **kw)[1]
            assert np.abs(lam - rl.ravel()).max() < 1e-11 and ((B == 2 and kw["z"] == 0.0) <= (not lam.any()))


def test_v21_peer_gate_fixes_cx3_instance():
    """cx3's v2 failure: near-solved contexts plus one always-failing context of typical energy.  v2.1 caps lam on the
    samples whose peers are all equal by the stratum-fitted lam^ext; matches the reference and only ever lowers lam."""
    rng = np.random.default_rng(9)
    for B, G in [(64, 16), (64, 8), (40, 2)]:
        R = (rng.random((B, G)) < 0.97).astype(float)
        R[0] = 0.0                                                     # the always-failing context
        W = rng.gamma(4.0, 1.0, (B, G))
        off = np.arange(0, B * G + 1, G)
        b21, l21, _ = E5.ews_baseline(R.ravel(), W.ravel(), off, z=None, c_near=None)
        l2 = E5.ews_baseline(R.ravel(), W.ravel(), off, z=None, **V2)[1]
        rb, rl, _ = ref(R, W, z=None, c_near=None)
        assert np.abs(b21 - rb.ravel()).max() < 1e-11 and np.abs(l21 - rl.ravel()).max() < 1e-11
        st = E5.peer_strata(R.ravel(), off)
        assert np.all(l21 <= l2) and np.all(l21[st == 0] == l2[st == 0]) and np.any(l21 < l2)
        assert np.all(st.reshape(B, G)[0] == 1)                        # failing context: all peers equal 0 -> stratum 1
    R = rng.choice([0.0, 0.5, 1.0], (48, 3), p=[0.2, 0.6, 0.2])        # peers exactly at the split: stratum 1 (v > 0.5)
    W, off = rng.gamma(4.0, 1.0, (48, 3)), np.arange(0, 48 * 3 + 1, 3)
    st = E5.peer_strata(R.ravel(), off)
    half = np.array([np.all(np.delete(R[q], g) == 0.5) for q in range(48) for g in range(3)])
    assert np.all(st[half] == 1) and half.any() and np.any(st == 2)
    for kw in (dict(z=None, c_near=None), V21, dict(z=None), {}):
        assert np.abs(E5.ews_baseline(R.ravel(), W.ravel(), off, **kw)[1] - ref(R, W, **kw)[1].ravel()).max() < 1e-11


def test_v22_plausibility_gate_fixes_cx3_second_instance():
    """cx3's v2.1 failure: a NEARLY-dead context (p = 8/64) among near-solved ones (p = 63/64), same energy.  v2.2 zeroes
    lam only on mixed-peer samples whose target is implausible; matches the reference; never raises lam."""
    rng = np.random.default_rng(12)
    for B, G in [(64, 16), (64, 8), (48, 3)]:
        R = (rng.random((B, G)) < 63 / 64).astype(float)
        R[0] = (rng.random(G) < 8 / 64)
        R[0, :2] = [1.0, 0.0]                                          # make sure context 0 has mixed peers
        W = rng.gamma(4.0, 1.0, (B, G))
        off = np.arange(0, B * G + 1, G)
        b22, l22, _ = E5.ews_baseline(R.ravel(), W.ravel(), off, z=None)
        l21 = E5.ews_baseline(R.ravel(), W.ravel(), off, z=None, c_near=None)[1]
        rb, rl, _ = ref(R, W, z=None)
        assert np.abs(b22 - rb.ravel()).max() < 1e-11 and np.abs(l22 - rl.ravel()).max() < 1e-11
        pmin, pmax = E5.peer_minmax(R.ravel(), off)
        assert np.all(l22 <= l21) and np.all(l22[pmin == pmax] == l21[pmin == pmax])
        assert G == 3 or np.any(l22.reshape(B, G)[0] < l21.reshape(B, G)[0])   # the nearly-dead context is blocked


@pytest.mark.parametrize("fmt", FMTS)
def test_v22_edge_cases_unit_and_zero_energy_and_format_independent_coefficients(fmt):
    """Unit W (ew == LOO exactly, so only the standard-error band can allow), zero-energy peers (ew falls back to LOO),
    and lam(fmt) == lam(binary64 on the stored data): every gate decision is made on the binary64 path."""
    rng = np.random.default_rng(31)
    B, G = 48, 4
    R = (rng.random((B, G)) < rng.random((B, 1))).astype(float)
    W = rng.gamma(4.0, 1.0, (B, G)) * (1 + (R < 0.5))
    W[:6, 1:] = 0.0                                                    # sample 0 of contexts 0-5: peers carry no energy
    off = np.arange(0, B * G + 1, G)
    for Wx in (np.ones_like(W), W):
        for kw in ({}, dict(z=None)):
            lam = E5.ews_baseline(R.ravel(), Wx.ravel(), off, **kw)[1]
            assert np.abs(lam - ref(R, Wx, **kw)[1].ravel()).max() < 1e-11
    R8 = (rng.random((48, 8)) < 0.05).astype(float)                    # near-dead contexts: t ~ 0.05 ...
    R8[0] = [1, 1, 1, 1, 1, 1, 0, 1]                                    # ... and one with mixed peers, LOO ~ 6/7
    W8 = rng.gamma(4.0, 1.0, (48, 8))
    W8[0] = [5, 0, 0, 0, 0, 0, 0, 0]                                    # sample 0: peers carry no energy, ew = LOO
    off8 = np.arange(0, 48 * 8 + 1, 8)
    l22 = E5.ews_baseline(R8.ravel(), W8.ravel(), off8, z=None)[1]
    l21 = E5.ews_baseline(R8.ravel(), W8.ravel(), off8, z=None, c_near=None)[1]
    assert np.abs(l22 - ref(R8, W8, z=None)[1].ravel()).max() < 1e-11
    assert l21[0] > 0 and l22[0] == 0                                  # product exactly 0 and outside the band: blocked
    st = e1.fmt_ops(fmt)[0]
    Rr = rng.random((B, G))
    for Rx in (R, Rr):
        l_f = E5.ews_baseline(Rx.ravel(), W.ravel(), off, fmt=fmt, z=None)[1]
        l_64 = E5.ews_baseline(st(Rx.ravel()), st(W.ravel()), off, z=None)[1]
        assert np.array_equal(l_f, l_64)
    # a band boundary placed between |t - LOO64| and |t - LOO_fmt|: the decision must follow the binary64 LOO
    Rs, Ws = st(Rr.ravel()), st(W.ravel())
    t = E5.ews_baseline(Rs, Ws, off, z=None, c_near=None)[2][np.repeat(np.arange(B), G)]
    l64, lf = e1.loo_mean(Rs, off), e1.loo_mean(Rs, off, fmt=fmt)
    se = np.sqrt(l64 * (1 - l64) / (G - 1))
    g = int(np.argmax(np.abs(np.abs(t - lf) - np.abs(t - l64)) / se))
    if fmt != "b64" and abs(abs(t[g] - lf[g]) - abs(t[g] - l64[g])) > 0:
        c = 0.5 * (abs(t[g] - lf[g]) + abs(t[g] - l64[g])) / se[g]
        l_f = E5.ews_baseline(Rr.ravel(), W.ravel(), off, fmt=fmt, z=None, c_near=c)[1]
        assert np.array_equal(l_f, E5.ews_baseline(Rs, Ws, off, z=None, c_near=c)[1])


def test_ragged_singletons_empty_vs_loop_oracle():
    rng = np.random.default_rng(2)
    for B, Gmax in [(45, 9), (70, 5), (36, 17)]:
        sizes = rng.integers(0, Gmax + 1, B)
        sizes[:3] = [1, 0, 1]
        off = np.r_[0, np.cumsum(sizes)]
        R = (rng.random(off[-1]) < 0.4) * (0.4 + 0.6 * rng.random(off[-1]))
        W = rng.gamma(3.0, 1.0, off[-1]) * (1.5 - R)
        W[off[5]:off[6]] *= 50.0                                       # one outlier context
        for kw in ({}, V21, V2, V1, dict(z=0.0), dict(z=0.0, c_near=None), dict(z=0.0, **V2),
                   dict(n_min=5, z=0.0, r_out=None), dict(n_min=5, z=0.0, c_near=0.3)):
            b = E5.ews_baseline(R, W, off, **kw)[0]
            assert np.abs(b - naive(R, W, off, **kw)).max() < 1e-11
            assert np.all(b[off[0]:off[1]] == 0.0) and np.all(b[off[2]:off[3]] == 0.0)          # G = 1 -> fill
        assert np.abs(E5.ews_baseline(R, W, off, n_min=5, z=0.0)[0] - e1.loo_mean(R, off)).max() > 1e-3   # active


@pytest.mark.parametrize("sizes,K", [((2, 2, 2), 2), ((2, 2, 1), 3), ((3, 2, 1), 3), ((3, 3), 2)])
def test_exactly_unbiased_by_enumeration_b64_and_f7(sizes, K):
    """One-step K-armed softmax bandit contexts, rule forced active (n_min = 1, z = None, tight r_out = 1.0):
    v2.2 (c_near = 0.3, so the plausibility gate fires on mixed peers), v2.1 and v2 give E[(1/G_q) sum_g (R_g - b_g) s_g]
    = grad J_q exactly, in b64 (all three) and (1,8,7) (v2.2).  G_q = 2 contexts: peers are trivially equal, every
    sample is v2.1-gated and the v2.2 gate is inert; G_q = 3 contexts: mixed peers occur and v2.2 blocks some."""
    rng = np.random.default_rng(22)
    B = len(sizes)
    P = np.exp(rng.standard_normal((B, K)))
    P /= P.sum(1, keepdims=True)
    r = e1.fmt_ops("f7")[0](rng.random((B, K)))                        # rewards exact in every format
    Wa = 1 - 2 * P + (P ** 2).sum(1, keepdims=True)                    # score energy of each arm
    q = np.repeat(np.arange(B), sizes)
    off = np.r_[0, np.cumsum(sizes)]
    gJ = np.stack([P[k] * (r[k] - P[k] @ r[k]) for k in range(B)])
    S = np.eye(K)[None, :, :] - P[q][:, None, :]                       # score of arm a for sample i: S[i, a]
    variants = [("b64", "v2.2", dict(c_near=0.3)), ("b64", "v2.1", dict(c_near=None)),
                ("b64", "v2", dict(split=None, c_near=None)), ("f7", "v2.2", dict(c_near=0.3))]
    Eg = {(f, v): np.zeros((B, K)) for f, v, _ in variants}
    gated = blocked = 0
    two = np.asarray(sizes)[q] == 2
    for a in itertools.product(range(K), repeat=len(q)):
        a = np.array(a)
        lam = {}
        for fmt, name, kw in variants:
            R, W, w = r[q, a], e1.fmt_ops(fmt)[0](Wa[q, a]), np.prod(P[q, a])
            b, lam[fmt, name], _ = E5.ews_baseline(R, W, off, fmt=fmt, n_min=1, z=None, r_out=1.0, **kw)
            np.add.at(Eg[fmt, name], q, w * ((R - b) / np.asarray(sizes)[q])[:, None] * S[np.arange(len(q)), a])
        l22, l21, l2 = lam["b64", "v2.2"], lam["b64", "v2.1"], lam["b64", "v2"]
        assert np.array_equal(l22[two], l21[two])                     # G = 2: the v2.2 gate is inert
        gated += np.sum(l21 < l2)
        blocked += np.sum(l22 < l21)
    assert max(np.abs(Eg[k] - gJ).max() for k in Eg) < 1e-13
    assert gated > 0 and (blocked > 0) == (max(sizes) == 3)


@pytest.mark.parametrize("fmt", FMTS)
def test_bitwise_independence(fmt):
    rng = np.random.default_rng(5)
    R, W, off = batch(rng, 72, 8, binary=False, outliers=3)
    R, W = R.ravel(), W.ravel()
    b0, l0, t0 = E5.ews_baseline(R, W, off, fmt=fmt, z=0.0)
    assert l0.max() > 0 and l0.min() == 0
    for q in (0, 17, 71):                              # t_q never reads context q
        R2, W2 = R.copy(), W.copy()
        R2[off[q]:off[q + 1]] = rng.random(8)
        W2[off[q]:off[q + 1]] *= 37.0
        t2 = E5.ews_baseline(R2, W2, off, fmt=fmt, z=0.0)[2]
        assert t2[q].tobytes() == t0[q].tobytes() and np.abs(t2 - t0).max() > 0
    for g in (off[1] + 2, off[40]):                    # lam_qg and b_g never read sample g (R and W)
        R2, W2 = R.copy(), W.copy()
        R2[g], W2[g] = 0.987654321, W[g] * 1e3
        b2, l2, _ = E5.ews_baseline(R2, W2, off, fmt=fmt, z=0.0)
        assert b2[g].tobytes() == b0[g].tobytes() and l2[g].tobytes() == l0[g].tobytes()
        assert np.abs(b2 - b0).max() > 0


@pytest.mark.parametrize("fmt", FMTS)
def test_constant_loo_fallback_bit_for_bit(fmt):
    rng = np.random.default_rng(3)
    for B, kw in [(31, {}), (63, V1), (80, dict(z=np.inf)), (80, dict(r_out=0.0)), (80, dict(n_min=10 ** 6))]:
        R, W, off = batch(rng, B, 8, binary=False)
        b, lam, _ = E5.ews_baseline(R.ravel(), W.ravel(), off, fmt=fmt, **kw)
        assert not lam.any() and b.tobytes() == e1.loo_mean(R.ravel(), off, fmt=fmt).tobytes()
    R, W, off = batch(rng, 32, 8)
    assert E5.ews_baseline(R.ravel(), W.ravel(), off, fmt=fmt)[1].max() > 0                 # B = 32 is active (v2)
    assert not E5.ews_baseline(R.ravel(), W.ravel(), off, fmt=fmt, **V1)[1].any()             # ... v1 is not


def test_integer_energy_outlier_gate_is_exact_int64():
    """FP_E5 Prop 3.6: for integer W the fallback is decided exactly, ng * sum_{h!=g} W_h > 4 (G_q - 1) s0 in int64."""
    rng = np.random.default_rng(8)
    B, G = 48, 6
    R = (rng.random((B, G)) < rng.random((B, 1))).astype(float)
    W = rng.integers(1, 4097, (B, G)).astype(float)
    W[:2] *= 8                                                         # integer outliers (<= 2^15)
    off = np.arange(0, B * G + 1, G)
    for kw in (dict(z=None, **V2), dict(z=None, c_near=None), dict(z=None)):   # v2, v2.1, v2.2, integer W
        b, lam, t = E5.ews_baseline(R.ravel(), W.ravel(), off, **kw)
        rb, rl, _ = ref(R, W, **kw)
        assert np.abs(b - rb.ravel()).max() < 1e-11 and np.abs(lam - rl.ravel()).max() < 1e-11
    E = E5.exclusive_sums(E5.context_stats(R.ravel(), W.ravel(), e1.loo_mean(R.ravel(), off), off))
    dec = E5.outlier(W.ravel(), off, E)
    exact = [Fraction(int(E[q, 10])) * int(W[q].sum() - W[q, g]) > 4 * (G - 1) * Fraction(int(E[q, 1]))
             for q in range(B) for g in range(G)]
    assert dec.tolist() == exact and any(exact) and not all(exact)
    perm = rng.permutation(B)                                          # order-independent: permute the contexts
    Ep = E5.exclusive_sums(E5.context_stats(R[perm].ravel(), W[perm].ravel(), e1.loo_mean(R[perm].ravel(), off), off))
    assert np.array_equal(E5.outlier(W[perm].ravel(), off, Ep).reshape(B, G), dec.reshape(B, G)[perm])
    Wt = np.zeros((40, 4))                                             # exact tie: wloo = 7/3 = 4 s0 / ng, keeps lam
    Wt.ravel()[rng.permutation(156)[:91] + 4] = 1.0
    Wt[0] = [1, 3, 3, 1]
    Rt = np.random.default_rng(0).random(160)
    bt, lt, _ = E5.ews_baseline(Rt, Wt.ravel(), np.arange(0, 161, 4), z=None, **V2)
    assert lt[0] > 0 and lt[0] == lt[3] == lt[1]                       # samples 0 and 3 sit exactly on the tie
    Wt[0] = [1, 3, 3, 2]                                               # sample 0 one unit above the tie: falls back
    lt = E5.ews_baseline(Rt, Wt.ravel(), np.arange(0, 161, 4), z=None, **V2)[1]
    assert lt[0] == 0 and lt[3] > 0 and lt[1] > 0
    Wr = W + 0.25                                                      # real W: binary64 path, same as the reference
    for kw in (dict(z=None, **V2), dict(z=None, c_near=None), dict(z=None)):
        assert np.abs(E5.ews_baseline(R.ravel(), Wr.ravel(), off, **kw)[1] - ref(R, Wr, **kw)[1].ravel()).max() < 1e-11


@pytest.mark.parametrize("fmt", FMTS)
def test_empty_and_degenerate_batches(fmt):
    """cx3 BUG-2 (csr on an empty gid gave off = [0, 1]): N = 0, all-singleton and all-empty-energy batches."""
    o, off, inv = E5.csr(np.zeros(0, int))
    assert off.tolist() == [0] and len(o) == len(inv) == 0
    assert E5.ews_advantages(np.zeros(0), np.zeros(0, int), fmt=fmt).shape == (0,)
    b, lam, t = E5.ews_baseline(np.zeros(0), None, np.array([0]), fmt=fmt)
    assert b.shape == lam.shape == t.shape == (0,)
    gid = np.arange(40)                                                # 40 singleton contexts: b = fill, A = R
    R = np.random.default_rng(4).random(40)
    assert np.array_equal(E5.ews_advantages(R, gid, fmt=fmt), e1.fmt_ops(fmt)[0](R))
    assert np.array_equal(e1.ews_baseline(np.zeros(0), None, np.array([0]), fmt=fmt), np.zeros(0))


def test_operation_counts_part_e5_table():
    assert E5.ews_flops(1024, 4, v2=False)[:2] == (3584, 32452) and E5.ews_flops(1024, 4)[1] == 37310
    assert E5.ews_flops(32768, 8) == (139264, 1007550, 8 * (24 * 4096 + 32768))
    assert E5.ews_flops(32768, 8, v2=False) == (139264, 847812, 720896)
