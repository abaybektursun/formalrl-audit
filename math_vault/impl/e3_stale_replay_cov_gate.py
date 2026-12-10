"""Replay into all-zero groups (advantage-only default; scaled-IS opt-in) + covariance (entropy) gate  --  drop-in
(E3; scratch/coord-3/wave3/e3/PART_E3.md: T1 / T1.3 / T1.4 gate algebra, T2a truncation, §4b corrected guard, R1-beta,
R1-imp, F0/F3/F9 frontier, G0-G4 gate, defaults §6).

A context is DEGENERATE iff max_g R_g == 0 (exact compare; all-one groups untouched).  From the cache of past
SUCCESSES of the same context (R' > 0), the m_q = min(M_INJECT, #cached) freshest are COUNTED (ties: seeded rng;
option Gumbel-top-m on -LAMBDA_SOFT k).  Combined-group LOO, n = G + m_q - 1:  fresh A_g = -beta,
injected A'_j = R'_j - (sum R' - R'_j)/n.
  "adv_only" (DEFAULT, a = 0): no stale score term; beta = min(sum R'/n, JHAT) (R1-beta cap; JHAT = trainer estimate of
      the prompt's success rate, freshest counted entry; NaN / None = no cap).  E[U_q] = (1 + beta P0^(G-1)) grad J_q:
      direction exact, ZERO staleness bias, scale <= 1 + 1/G  (AR3PO "advantage-only reuse").
  "is_scaled" (opt-in): a counted entry also gets a score term iff age <= K_MAX (2 with the LOO-rate JHAT, 4 with a
      tracked JHAT; hard cap, R1-imp), JHAT > 0, and the cache-law guard k_j s2_q <= SIGMA2_MAX, s2_q = sample variance
      of ell / sqrt(k) over the context's cached successes with k <= K_MAX (>= 2 needed).  Weight (never the naive rho):
      omega = exp(min(ell + log JHAT, log C_BAR)), ell = seq_logratio (binary32; (1,8,7) log-probs FORBIDDEN).
      PRECONDITION: generator and trainer log-probs from IDENTICAL logit precision (one-sided bf16 logits give median
      |ell| = 0.76 nat at L = 1024 at zero staleness; FP_E3 §6).  JHAT: NaN = unknown (no score term, no cap); an empty
      success counter must be passed as 0 (no score term; cap -> no push-down).
      T1.4: E[U_q] = (1 + A_REP (G/n) P0^G kappa_q + (m/n) P0^(G-1)) grad J_q, kappa_q = E JHAT / J_old (scale <= 3).
      Calibrated, not certified: no sample-based guard is uniformly valid (R1-imp); info["n_truncated"] == 0 is the
      exact pathwise certificate (realised update = untruncated one); KmaxGuard lowers K_MAX on the T2a certificate.
  The naive weight rho = pi/mu with a success cache is NOT offered: E_c rho = J/J_old gives a 1/J_old tilt (factor
  up to 440, 4-42x LOO MSE in the E9 ablation) and the log-normal behaviour-law guard fails (exact bias 0.75 at
  k = 4, GAP-R1).
Loss convention as the base estimator:  -(1/G) [sum_g A_g log pi(tau_g) + sum_j wr_j log pi(tau'_j)],
wr_j = A_REP (G/m_q) omega_j A'_j  (per-sample coefficient A_REP omega_j A'_j / m_q, PART_E3 §1).

Gate (G0-G4; default OFF -> identity).  C_t = A_t (ell_t + H_t) ("nat": -eta C_t = first-order natural-gradient entropy
change at h_t) or (ell - mean ell)(A - mean A) ("batchcov", Clip-Cov).  Detach (coef = 0) EXACTLY floor(GATE_FRACTION *
n_tokens) tokens -- the top ones by C among C > GATE_OMEGA, stable index tie-break (never tie-inclusive) -- per shard
(zero wire).  Biased, NOT a history reweighting (G0); pathwise logit change <= sum_T |A_t| sqrt(1 - 2 p_t + |p|^2) (G4).

    ell = seq_logratio(lp_new, lp_old, mask)                                  # (n_cache,) binary32
    A, sel, wr, info = replay(A, R, gid, c_gid, c_R, ell, c_age, c_jhat)      # loss += -(1/G) wr * log pi(cache[sel])
    coef, detached = cov_gate(coef_tok, logp_tok, ent_tok, on=True)
Guards (bit-identical, no float op on the input): no degenerate group; no cached success for one; gate off.
Cost (§7): adv_only needs no extra forward pass; is_scaled N f_D m Lbar / G extra tokens; 2 flops per injected token +
1 exp per entry; 0 wire scalars (per-shard selection).
"""
from __future__ import annotations

import math
import warnings

import numpy as np

REPLAY_MODE, M_INJECT, A_REP, C_BAR = "adv_only", 2, 1.0, 2.0  # default advantage-only; is_scaled opt-in
K_MAX, SIGMA2_MAX = 2, 0.3574          # is_scaled: hard staleness cap (2: LOO-rate JHAT; 4: tracked); cache-law guard
SELECT, LAMBDA_SOFT = "freshest", 2.0  # freshest-first is optimal (F3); soft Gumbel-top-m on -2 k keeps >= 98.6 %
TRUNC_GUARD = 0.05                     # KmaxGuard: running trunc_excess / mean omega above this -> K_MAX - 1 (>= 1)
GATE_ON, GATE_STAT, GATE_FRACTION, GATE_OMEGA = False, "nat", 2e-3, 0.0


def seq_logratio(lp_new, lp_old, mask=None):
    """ell = sum_t mask (lp_new - lp_old): per-token difference FIRST, then pairwise binary32 sum along the last axis
    (|err| <= u sum(|lp_new| + |lp_old|) + gamma_{ceil log2 L} sum |Delta|, u = 2^-24)."""
    if np.asarray(lp_new).dtype != np.asarray(lp_old).dtype:
        warnings.warn("seq_logratio: log-prob dtypes differ; ratios must come from identical logit precision")
    a, b = np.asarray(lp_new, np.float32), np.asarray(lp_old, np.float32)
    m = np.ones(np.broadcast(a, b).shape, bool) if mask is None else np.broadcast_to(np.asarray(mask, bool), a.shape)
    d = np.zeros(m.shape, np.float32)
    np.subtract(a, b, out=d, where=m)                       # pads (-inf / NaN) never enter (cx3 BUG-3)
    return np.sum(d, axis=-1, dtype=np.float32)


class KmaxGuard:
    """Model-free staleness guard (PART_E3 §6): running mean of info["trunc_ratio"] over calls with score terms;
    above TRUNC_GUARD the effective K_MAX drops by one (never below 1) and the running mean restarts."""

    def __init__(self, k_max=K_MAX, thr=TRUNC_GUARD):
        self.k_max, self.thr, self.s, self.n = k_max, thr, 0.0, 0

    def update(self, info):
        if info["n_inject"]:
            self.s, self.n = self.s + info["trunc_ratio"], self.n + 1
            if self.s / self.n > self.thr and self.k_max > 1:
                self.k_max, self.s, self.n = self.k_max - 1, 0.0, 0
        return self.k_max


def replay(A, R, gid, c_gid, c_R, c_ell=None, c_age=None, c_jhat=None, mode=REPLAY_MODE, k_max=K_MAX, m=M_INJECT,
           a=A_REP, c_bar=C_BAR, sigma2_max=SIGMA2_MAX, select=SELECT, lam=LAMBDA_SOFT, seed=0, allow_graded=False,
           graded=None):
    """Per-sample advantages A (any order, any base baseline), fresh rewards R, context ids gid; cache arrays c_* (ell,
    age, jhat may be None in adv_only mode).  Returns (A', sel, wr, info); A' is A itself when nothing triggers.
    BINARY REWARDS ONLY by default: the push is E[beta] P0^(G-1) grad P(R > 0), = grad J only for R in {0, 1} (T1.1 (i));
    graded rewards can REVERSE the update (KILL-E3-replay-unbiased-up-to-staleness part 2: -5.66 |grad J|^2).  A
    context is skipped unless all its fresh and cached rewards are in {0, 1}; graded=True (caller-declared graded
    reward function) skips all, and should be passed when known: a cache holding only {0, 1} entries cannot reveal a
    graded task (cx3's instance with one such entry still gives -4.33).  allow_graded=True disables both checks."""
    R = np.asarray(R, np.float64)
    u, q, G = np.unique(gid, return_inverse=True, return_counts=True)
    mx = np.full(len(u), -np.inf)
    np.maximum.at(mx, q, R)
    cg, cR = np.asarray(c_gid), np.asarray(c_R, np.float64)
    cq = np.minimum(np.searchsorted(u, cg), len(u) - 1)
    bad = np.full(len(u), bool(graded) and not allow_graded)
    if not allow_graded:                                    # graded-reward guard (lead decision after cx3's kill)
        np.logical_or.at(bad, q, (R != 0) & (R != 1))
        inc = u[cq] == cg if len(cg) else np.zeros(0, bool)
        np.logical_or.at(bad, cq[inc], (cR[inc] != 0) & (cR[inc] != 1))
    deg = (mx == 0) & ~bad
    info = dict(n_degenerate=int(deg.sum()), n_graded_skipped=int(((mx == 0) & bad).sum()), n_groups_hit=0,
                n_counted=0, n_inject=0, n_adv_only=0, n_truncated=0, trunc_excess=0.0, trunc_ratio=0.0)
    none = (A, np.zeros(0, np.int64), np.zeros(0), info)
    if not deg.any() or len(c_gid) == 0:
        return none
    age = np.zeros(len(cg)) if c_age is None else np.asarray(c_age, np.float64)
    succ = (u[cq] == cg) & deg[cq] & (cR > 0)
    rng = np.random.default_rng(seed)
    key = age if select == "freshest" else lam * age - rng.gumbel(size=len(cg))
    o = np.lexsort((rng.random(len(cg)), key, cq))          # by context, then key, then seeded random tie
    o = o[succ[o]]
    cnt = o[np.arange(len(o)) - np.searchsorted(cq[o], cq[o]) < m]  # counted entries (any age), freshest first
    if cnt.size == 0:
        return none
    mq, sR = np.bincount(cq[cnt], minlength=len(u)), np.bincount(cq[cnt], cR[cnt], len(u))
    n = np.maximum(G + mq - 1, 1)
    jh = None if c_jhat is None else np.asarray(c_jhat, np.float64)
    ok = np.zeros(len(cg), bool)
    if mode == "is_scaled" and jh is not None and c_ell is not None:
        ell = np.asarray(c_ell, np.float64)
        pool = succ & (age <= k_max)
        x = ell / np.sqrt(np.maximum(age, 1.0))
        ns = np.bincount(cq[pool], minlength=len(u))         # two-pass sample variance (FP_E3 §6.11)
        mu = np.bincount(cq[pool], x[pool], len(u)) / np.maximum(ns, 1)
        ss = np.bincount(cq[pool], (x[pool] - mu[cq[pool]]) ** 2, len(u))
        v = np.where(ns >= 2, ss / np.maximum(ns - 1, 1), np.inf)
        guard = (np.maximum(age, 1.0) * v[cq] <= sigma2_max) | (sigma2_max == np.inf)
        ok = pool & (jh > 0) & guard
    sel = cnt[ok[cnt]]
    beta = sR / n
    if jh is not None:                                      # R1-beta cap on pure advantage-only groups
        first = cnt[np.unique(cq[cnt], return_index=True)[1]]
        cap = np.full(len(u), np.inf)
        cap[cq[first]] = np.where(np.isnan(jh[first]), np.inf, jh[first])
        beta = np.where(np.bincount(cq[sel], minlength=len(u)) > 0, beta, np.minimum(beta, cap))
    A = np.array(A, dtype=np.float64, copy=True)
    hit = (mq > 0)[q]
    A[hit] = (R - beta[q])[hit]
    info.update(n_groups_hit=int((mq > 0).sum()), n_counted=int(cnt.size), n_inject=int(sel.size),
                n_adv_only=int(((mq > 0) & (np.bincount(cq[sel], minlength=len(u)) == 0)).sum()))
    if sel.size == 0:
        return A, sel, np.zeros(0), info
    k, zl = cq[sel], np.asarray(c_ell, np.float64)[sel] + np.log(jh[sel])
    w = np.exp(np.minimum(zl, math.log(c_bar)))             # truncated scaled weight, log space: never overflows
    wr = a * G[k] / mq[k] * w * (cR[sel] - (sR[k] - cR[sel]) / n[k])
    ex = np.maximum(c_bar * np.expm1(np.minimum(zl - math.log(c_bar), 700.0)), 0.0)   # (omega_raw - cbar)^+, stable
    info.update(n_truncated=int((zl > math.log(c_bar)).sum()), trunc_excess=float(ex.mean()),
                trunc_ratio=float(ex.mean() / w.mean()))
    return A, sel, wr, info


def cov_gate(coef, logp, ent, mask=None, fraction=GATE_FRACTION, omega=GATE_OMEGA, stat=GATE_STAT, shard=None,
             on=GATE_ON):
    """Returns (coef', detached).  Off (default) or fraction <= 0: coef itself and an all-False mask.  logp and ent must
    share one log-sum-exp (else use log p_y + H = sum_j p_j |s_j| - |s_y|, s = z - max z; FP_E3 §6)."""
    shape = np.shape(coef)
    if not on or fraction <= 0:
        return coef, np.zeros(shape, bool)
    A, lp, H = (np.asarray(x, np.float64).ravel() for x in (coef, logp, ent))
    v = np.ones(A.size, bool) if mask is None else np.asarray(mask, bool).ravel()
    s = np.zeros(A.size, np.int64) if shard is None else np.unique(np.ravel(shard), return_inverse=True)[1]
    nt = np.bincount(s, v)
    lp, H = np.where(v, lp, 0.0), np.where(v, H, 0.0)       # masked pads may hold -inf / NaN (cx3 BUG-1)
    if stat == "nat":
        C = A * (lp + H)
    else:
        mean = lambda x: (np.bincount(s, np.where(v, x, 0.0)) / np.maximum(nt, 1))[s]  # noqa: E731
        C = (lp - mean(lp)) * (A - mean(A))
    C = np.where(v, C, -np.inf)
    o = np.lexsort((np.arange(A.size), -C, s))
    rank = np.empty(A.size, np.int64)
    rank[o] = np.arange(A.size) - np.searchsorted(s[o], s[o])
    det = (rank < np.floor(fraction * nt).astype(np.int64)[s]) & (C > omega) & v
    out = np.where(det, 0.0, A).reshape(shape)
    return out.astype(np.asarray(coef).dtype), det.reshape(shape)


def replay_cost(N, G, f_D, m=M_INJECT, Lbar=1, mode=REPLAY_MODE):
    """Extra forward tokens and scalar flops of replay (PART_E3 §7); N fresh samples, f_D degenerate-group fraction."""
    entries = N / G * f_D * m * (mode == "is_scaled")
    return dict(extra_fwd_tokens=entries * Lbar, extra_flops=2 * entries * Lbar + entries + 2 * N * f_D, wire_scalars=0)
