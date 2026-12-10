"""Energy-aware IS-corrected selection and a bias-budgeted entropy gate -- drop-in update of impl/e3 (E13; spec
e13-theorist, scratch/coord-3/wave4/e13).  impl/e3 replay / cov_gate / seq_logratio / KmaxGuard are re-exported
UNCHANGED (advantage-only default, freshest-first, allow_graded=False graded-reward guard, gate off).

(1) energy_select(A, W, m, w=None, gid=None): keep <= m rows per pool so that sum_sel mult_j X_j, X_j = A_j w_j S_j, is
    EXACTLY unbiased for the pool mean (1/N) sum_j X_j given the pool, for any q > 0 on the nonzero rows (THM-E3 F10:
    variance-optimal q* ~ |A| |S| w, |S| -> sqrt(W), W = forward score energy, impl/e1 score_energy).
    q_j = (1 - EPS_MIX) pi_j / sum pi + EPS_MIX / Nnz, pi_j = |A_j w_j| sqrt(W_j): second moment <= 1/(1 - eps) = 1.11x
    the pure rule, weights <= 10x uniform (measured cost median +1 %, max +6 %).
    "priority" (Duffield-Lund-Thorup, without replacement): u ~ U(0,1], top m of q/u, tau = (m+1)-th largest,
    mult = max(q, tau) / (q N); E c_j = 1, Cov(c_i, c_j) = 0 (m >= 2), so E|est - mean|^2 = (1/N^2) sum |X_j|^2 Var c_j
    exactly and info["var_hat"] (priority pools) is unbiased in the logit metric.  Infinite variance at m = 1.
    "hh" (Hansen-Hurwitz, i.i.d. draws ~ q): mult = (#draws of j) / (N m q_j), duplicates merged (backward <= m rows).
    "auto" (default), per pool: priority iff m >= 2 and m^2 >= N (priority / HH variance 1.1-1.9x at m = 2, 1.2-1.34x at
    m = 4 for N >= 64; below 1 once m >= sqrt N), else HH; Nnz <= m gives the exact pool mean.
    Loss coefficient of a selected row: A_j w_j mult_j (it replaces A_j w_j / N of the full-pool mean).
    The energy priority needs the CURRENT IS weight w (and W from a forward under the current theta).  WHERE TO USE:
    (i) backward subsampling of fresh rollouts (w = 1, W from the trainer's forward) -- the main use; (ii) is_scaled
    replay pools ONLY if forwarded under the current theta (w = omega, W current).  The pre-forward proxy
    |A| sqrt(W_gen) without w is UNSAFE: TrCov up to 10.3x that of the best fixed |A|^gamma e^(-lambda k) on IS
    pools, 7-24 % worse than freshest-first on binary success caches.  (iii) NOT binary success caches: impl/e3
    replay stays as is (adv_only / freshest-first).
(2) budget_gate: impl/e3 "nat" statistic C_t = A_t (logp_t + H_t); cost_t = |A_t| |s_t| tok_scale_t / n_norm,
    |s_t|^2 = tok_energy (cancellation-free (sum_{z != z_t} p_z)^2 + sum_{z != z_t} p_z^2, as impl/e1 score_energy per
    token); candidates C > omega, cost > 0; detach the LONGEST PREFIX in key order ("stat": C desc, default; "ratio":
    C / cost desc, formed as sign(A)(logp + H)/(|s| tok_scale) so equal ratios tie exactly; stable index tie-break)
    whose binary64 cumulative cost is <= B_s (1 + TIE_RTOL), B_s = rho g_norm n_valid_s / n_valid (zero-wire shard
    budgets summing to rho g_norm; ties are mathematical in lattice cases, so tie-inclusive); optional frac_cap.
    g_norm MUST be the exact GLOBAL |ghat| of the UNGATED update in the metric of cost (exact for shared-logit /
    tabular models, ghat = (1/n_norm) sum_t A_t s_t).  NEVER pass the forward logit-stack norm sqrt(sum A^2 W)/N as
    g_norm: with shared parameters it can reverse the update pathwise (-1.10 at N = 8192, rho = 0.02; cx4);
    per-shard norms are not a certificate either.  Exact deployable route: tok_scale_t = |h_t| (final hidden norm),
    g_norm = |GLOBAL ungated unembedding gradient| (mid-backward, after the unembedding GEMM and its all-reduce, before
    the trunk backward), then subtract the detached rank-|T| terms.  A lagged g_norm is a regulariser knob, not a
    certificate.
    PROVEN: (P1) pathwise |U_gate - ghat| <= rho |ghat| (x (1 + TIE_RTOL)): angle <= asin rho (5.74 deg at 0.1);
    (P2) <E U_gate, grad J> >= |grad J| (|grad J| - rho E[|ghat| 1{fires}]); (P3) RMSE grows by <= rho sqrt(E|ghat|^2).
    NOT direction-safe in general: the expected update CAN reverse when |grad J| < rho E|ghat| (impossible to avoid for
    any gate that is biased at flat rewards).  cx3 instance (pi = (.9, .1), q = (.51, .49), G = 4, "stat", exact): proj
    is a step function of rho, +1 on (0, .05), .9730 on [.05, .1), .2341 on [.1, .2), -.0189 on [.2, .3), -.0290 on
    [.3, .45), -.8092 on [.45, .6), -11.85 at rho = 1 (fraction gate -17.32); it keeps 4.2 % of the fraction gate's
    entropy benefit at rho = .1 (cap 5.46 % for any reversal-free gate).  Paper fraction +0.46 / +0.50 at N = 1024 /
    8192 (fraction gate -7.49 / -7.65); high SNR 0.90-0.92 with 0.85-1.05x the benefit.
Guards (bit-identical): energy_select not called; budget_gate off, rho <= 0, g_norm <= 0 or non-finite -> coef itself.
NaN W -> that row gets only the eps floor (info n_nonfinite_W); a NaN cost never detaches, +inf ends the shard prefix.
Precision: inputs in any storage format (e.g. (1,8,7)); q, mult, costs, budgets and decisions in binary64.
"""
from __future__ import annotations

import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from e3_stale_replay_cov_gate import (GATE_OMEGA, KmaxGuard, cov_gate, replay, replay_cost,  # noqa: E402,F401
                                      seq_logratio)

EPS_MIX, SELECT_METHOD = 0.1, "auto"       # defensive uniform share of q; per pool priority iff m^2 >= N, else HH
RHO_GATE, GATE_ORDER = 0.1, "stat"         # bias budget |U_gate - ghat| <= RHO_GATE |ghat|; "ratio" optional
TIE_RTOL = 1e-12                           # cum <= B (1 + TIE_RTOL): real-arithmetic ties fit (P1 to 1 + 1e-12)


def _seg(grp, B):
    """Stable sort by group: order o, group start of each sorted row, rank within the group."""
    o = np.argsort(grp, kind="stable")
    st = np.searchsorted(grp[o], np.arange(B))
    return o, st, np.arange(len(grp)) - st[grp[o]]


def energy_select(A, W, m, w=None, eps=EPS_MIX, method=SELECT_METHOD, seed=0, gid=None, rng=None):
    """Returns (sel, mult, info): unique row indices (ascending) and binary64 multipliers (HH duplicates merged, mult
    summed: the same estimator, backward over <= m rows per pool).  m rows per pool; gid (any order, ragged) gives one
    pool per group, None one pool.  method "auto" (default): per pool, "priority" iff m >= 2 and m^2 >= N_q, else
    "hh"; "auto" / "priority" take the exact pool mean when Nnz_q <= m; "hh" is pure HH (= rng.choice per pool).
    rng: object with .random(n) (default np.random.default_rng(seed)); priority pools consume N uniforms first, then HH
    pools m per pool."""
    if method not in ("auto", "priority", "hh"):
        raise ValueError(f"energy_select: unknown method {method!r}")
    A = np.asarray(A, np.float64).ravel()
    N = A.size
    X0 = A if w is None else A * np.asarray(w, np.float64).ravel()
    W = np.asarray(W, np.float64).ravel()
    grp = np.zeros(N, np.int64) if gid is None else np.unique(np.asarray(gid), return_inverse=True)[1].ravel()
    B = int(grp.max(initial=-1)) + 1
    Ng = np.bincount(grp, minlength=B)
    with np.errstate(invalid="ignore", over="ignore"):
        nz = np.isfinite(X0) & (X0 != 0)
        pi = np.abs(X0) * np.sqrt(np.maximum(W, 0.0))
    pi = np.where(np.isfinite(pi) & nz, pi, 0.0)
    nnz, S = np.bincount(grp, nz, B), np.bincount(grp, pi, B)
    ok, d = (S > 0) & np.isfinite(S), np.maximum(nnz, 1)[grp]
    q = np.where(nz, np.where(ok[grp], (1 - eps) * pi / np.where(ok, S, 1.0)[grp] + eps / d, 1.0 / d), 0.0)
    cand = nz & (q > 0)
    rule = {"auto": (m >= 2) & (m * m >= Ng), "priority": np.full(B, m >= 2), "hh": np.zeros(B, bool)}[method]
    pri = rule | ((nnz <= m) & (method != "hh"))                       # per pool: priority (or exact mean) vs HH
    rng = np.random.default_rng(seed) if rng is None else rng
    tau, sels, mults, vh = np.zeros(B), [], [], 0.0
    if pri.any():
        u = 1.0 - rng.random(N)                                        # (0, 1]
        Qp = np.where(cand, q / u, 0.0)
        o = np.lexsort((np.arange(N), -Qp, grp))
        rank = np.empty(N, np.int64)
        rank[o] = np.arange(N) - np.searchsorted(grp[o], grp[o])
        small = (nnz <= m)[grp]
        at = (rank == m) & ~small & pri[grp]
        tau[grp[at]] = Qp[at]                                          # (m+1)-th largest priority of the pool
        sel = np.flatnonzero(pri[grp] & np.where(small, nz, cand & (rank < m)))
        qs, ts, ns = q[sel], tau[grp[sel]], Ng[grp[sel]]
        sels.append(sel)
        mults.append(np.where(small[sel], 1.0 / ns, np.maximum(qs, ts) / np.where(qs > 0, qs * ns, 1.0)))
        r = np.where(small[sel], 0.0, ts / np.where(qs > 0, qs, 1.0))
        Wf = np.where(np.isfinite(W[sel]), np.maximum(W[sel], 0.0), 0.0)
        vh = float(np.sum(X0[sel] ** 2 * Wf * r * np.maximum(r - 1.0, 0.0) / ns ** 2))
    hh = ~pri & (nnz > 0)
    if hh.any():
        o, st, col = _seg(grp, B)
        CM = np.zeros((B, int(Ng.max(initial=1))))
        CM[grp[o], col] = q[o]                                         # per-pool cumulative q (as rng.choice)
        CM = np.cumsum(CM, axis=1)
        dq = np.repeat(np.nonzero(hh)[0], m)
        cdf = CM[dq] / CM[dq, -1:]
        x = rng.random(dq.size)
        dr = o[st[dq] + np.minimum((cdf <= x[:, None]).sum(1), Ng[dq] - 1)]   # first row with cdf > x
        ur, inv = np.unique(dr, return_inverse=True)
        sels.append(ur)
        mults.append(np.bincount(inv, 1.0 / (Ng[dq] * m * q[dr]), len(ur)))   # merged duplicates
    sel = np.concatenate(sels) if sels else np.zeros(0, np.int64)
    mult = np.concatenate(mults) if mults else np.zeros(0)
    o = np.argsort(sel, kind="stable")
    meth = "priority" if pri.all() else "hh" if not pri.any() else "mixed"
    info = dict(method=meth, priority_pool=pri, Nnz=int(nz.sum()), n_sel=int(sel.size), tau=tau, var_hat=vh,
                n_unreachable=int((nz & ~cand).sum()), n_nonfinite_W=int((nz & ~np.isfinite(W)).sum()))
    return sel[o], mult[o], info


def budget_gate(coef, logp, ent, tok_energy, g_norm, rho=RHO_GATE, order=GATE_ORDER, mask=None, shard=None,
                omega=GATE_OMEGA, tok_scale=None, frac_cap=None, n_norm=None, on=True):
    """Returns (coef', detached, info{budget, used, n_detached}); coef' keeps the input dtype."""
    shape = np.shape(coef)
    info = dict(budget=0.0, used=0.0, n_detached=0)
    g = float(g_norm) if np.ndim(g_norm) == 0 else np.nan
    if not on or not rho > 0 or not np.isfinite(g) or g <= 0:
        return coef, np.zeros(shape, bool), info
    A, lp, H, w = (np.asarray(x, np.float64).ravel() for x in (coef, logp, ent, tok_energy))
    v = np.ones(A.size, bool) if mask is None else np.asarray(mask, bool).ravel()
    s = np.zeros(A.size, np.int64) if shard is None else np.unique(np.ravel(shard), return_inverse=True)[1].ravel()
    nvs = np.bincount(s, v, int(s.max(initial=-1)) + 1)
    nv = nvs.sum()
    if nv == 0:
        return coef, np.zeros(shape, bool), info
    sc = 1.0 if tok_scale is None else np.abs(np.asarray(tok_scale, np.float64).ravel())
    with np.errstate(invalid="ignore", divide="ignore", over="ignore"):
        C = np.where(v, A * (np.where(v, lp, 0.0) + np.where(v, H, 0.0)), -np.inf)
        cost = np.abs(A) * np.sqrt(np.maximum(w, 0.0)) * sc / (nv if n_norm is None else n_norm)
        cand = v & (C > omega) & (cost > 0)                         # NaN cost: never a candidate
        key = C if order == "stat" else np.sign(A) * (lp + H) / (np.sqrt(np.maximum(w, 0.0)) * sc)   # = n_norm C /
        #   cost with |A| cancelled analytically: equal ratios tie EXACTLY (index tie-break), not by rounding noise
    if order not in ("stat", "ratio"):
        raise ValueError(f"budget_gate: unknown order {order!r}")
    key = np.where(cand, key, -np.inf)
    o = np.lexsort((np.arange(A.size), -key, s))
    so = s[o]
    rank = np.arange(A.size) - np.searchsorted(so, so)
    B = rho * g
    Bs = B * nvs / nv                                              # zero-wire shard budgets, sum = B
    co, cut = np.where(cand[o], cost[o], 0.0), np.searchsorted(so, np.arange(len(nvs) + 1))
    width = int(np.diff(cut).max(initial=0))
    if len(nvs) * width <= 4 * A.size + 4096:                      # exact per-shard cumsum, no cross-shard carry
        M = np.zeros((len(nvs), width))                            # (an inf cost in one shard cannot reach another)
        M[so, rank] = co
        cum = np.cumsum(M, axis=1)[so, rank]
    else:
        cum = np.concatenate([np.cumsum(co[a:b]) for a, b in zip(cut[:-1], cut[1:])])
    cap = np.inf if frac_cap is None else np.floor(frac_cap * nvs)[so]
    stop = ~cand[o] | ~(cum <= Bs[so] * (1 + TIE_RTOL)) | (rank >= cap)  # first misfit ends the prefix (inf: stop)
    first = np.full(len(nvs), A.size)
    np.minimum.at(first, so[stop], rank[stop])
    det = np.zeros(A.size, bool)
    det[o] = rank < first[so]
    info.update(budget=float(B), used=float(cost[det].sum()), n_detached=int(det.sum()))
    out = np.where(det, 0.0, A).reshape(shape)
    return out.astype(np.asarray(coef).dtype), det.reshape(shape), info
