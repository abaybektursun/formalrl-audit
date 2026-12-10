"""H3 drop-in: stochastic soft-Snell halting -- exact adjoints, unbiased gate gradients from noisy per-depth losses,
bias-corrected Snell targets, (1,8,7) state storage, and the halting cost guard.  numpy only, vectorised over rows.

Shapes: ell (..., P) per-depth losses, a (..., P-1) gate logits (lam_P = 1), beta > 0, lam0 = prior hazard in (0, 1)
(scalars or (...)-shaped).  a0 = logit lam0, L0 = softplus(-a0) = -log lam0, L1 = softplus(a0) = -log(1 - lam0),
p0(l) = lam0 (1-lam0)^{l-1} (l < P), p0(P) = (1-lam0)^{P-1}.  Objective L(q) = sum_l q_l ell_l + beta KL(q || p0).
(1) soft_snell: g_l = log p0(l) - (ell_l - min ell)/beta, R_l = logsumexp_{j>=l} g_j (one reverse logaddexp scan, no
    P-loop), W_l = -beta (R_l + (l-1) L1) + min ell, hazard logits a*_l = g_l - R_{l+1}, q*_l = exp(g_l - R_1).
    (1,8,7) state tape (notes/coord-4/h3_precision.md S0; rigorous bound_Z / bound_W in verify/h3_precision_checks),
    per row r = Delta/beta + L0:  r <= 1: w = W - m;  1 < r <= Z_RANGE: Z~ = e^{-(W - m)/beta} (affine recursion, logit
    error ~u7 E[remaining depth], beta-free);  r > Z_RANGE: w in binary32 (no (1,8,7)).  SR by default (RN batch-mean
    logit bias 4.6e-3 does not average out; SR 9.5e-5).  q* = state-free softmax of g, never from stored hazards.
(2) policy_value_and_grad: V_1, dL/d ell = q, dL/da_l = q_l (1-lam_l) [ell_l - V_{l+1} + beta (a_l - a0)] (A6.3(b)).
(3) pathwise_gate_grad: (2) at ell_hat.  dL/da is AFFINE in ell, so E[grad(ell_hat)] = grad(E ell_hat) for any
    cross-depth noise correlation; needs ell_hat at all P depths (P loss heads per row).
(4) Sample axis K FIRST.  score_function_grad: K halts tau_k ~ q per row, only depths <= tau_k run;
    c_k = ell_hat_k + beta log(q/p0)(tau_k), d log q_tau / d a_j = -lam_j (j < tau), 1 - lam_tau (j = tau < P).
    baseline: "loo" (mean of the other K-1 costs; default), "loo_togo" (causal cost-to-go from j, LOO among the other
    halts that reached j), "none".  Exactly unbiased: every baseline reads only the other samples (THM-E2 Lemma 0).
    stopvalue_gate_grad: K >= 1 halts, losses at visited depths <= tau (stop-value baseline); unbiased.
(5) snell_target_biascorr: W_l is concave in ell (Hessian -(diag r - r r^T)/beta), so the plug-in W(mean) is biased
    DOWN by ~v_l/(2 beta K) (second-order approximation, NOT a bound); "jackknife" = K W(mean) - (K-1) mean_k
    W(mean_{-k}) (default), "delta" adds vhat/(2 beta K).  Valid while sigma/sqrt(K) <~ beta (beta -> 0: hard min).
    The jackknife removes PERSISTENT bias but can raise one-shot MSE (up to 2.4x): use it for targets averaged over
    steps, not for a single-shot estimate.
(6) halting_guard: roofline per depth; enable the gate only if t_halt < (1 - GUARD_MARGIN) t_fixed (zero regression).
"""
import os
import sys

import numpy as np

try:
    sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "verify"))
    from float_formats import rn_1_8_7, sr_1_8_7  # noqa: E402
except ImportError:                                                     # bit-identical fallbacks (finite inputs)
    def rn_1_8_7(x):
        b = np.asarray(x, np.float32).view(np.uint32)
        return ((b + np.uint32(0x7FFF) + ((b >> 16) & np.uint32(1))) & np.uint32(0xFFFF0000)).view(np.float32)

    def sr_1_8_7(x, rng):
        b = np.asarray(x, np.float32).view(np.uint32)
        return ((b + rng.integers(0, 0x10000, b.shape, dtype=np.uint32)) & np.uint32(0xFFFF0000)).view(np.float32)

U7, U32, U64 = 2.0 ** -8, 2.0 ** -24, 2.0 ** -53                       # unit roundoffs (RN): (1,8,7), b32, b64
# halting_guard hardware model (dense (1,8,7)-operand GEMM engine, HBM): 989 TFLOP/s, 3.35 TB/s, 128-row tiles
HW = dict(peak_flops=989e12, hbm_bw=3.35e12, block_m=128, launch_s=3e-6)
BLOCK_PARAMS_PER_H2 = 12          # attention 4H^2 + 4x MLP 8H^2 -> 24 H^2 flops/row, 24 H^2 bytes/depth in (1,8,7)
GATE_OVERHEAD_S = 3e-6            # one extra launch per depth (gate + exclusive scan + gather, device-side count)
Z_RANGE = 80.0                    # Z-state needs log Z in [-80, 0] (b32/(1,8,7) normal range, e^-87 = 2^-126)
GUARD_MARGIN = 0.02               # require >= 2% predicted saving (covers Jensen gap of E[max(.)] at N >= 1024)


def softplus(x):
    return np.logaddexp(0, x)


def sigmoid(x):
    with np.errstate(over="ignore"):
        return 1 / (1 + np.exp(-np.asarray(x)))


def _prior(beta, lam0, dt):
    """beta, a0, L0, L1 with a trailing axis; prior constants in binary64, then cast (fp32(lam0) may round to 1)."""
    lam0 = np.asarray(lam0, np.float64)[..., None]
    L0, L1 = -np.log(lam0), -np.log1p(-lam0)
    return np.asarray(beta, dt)[..., None], (L1 - L0).astype(dt), L0.astype(dt), L1.astype(dt)


def log_p0(P, L0, L1):
    l = np.arange(P, dtype=L0.dtype)
    return np.where(l < P - 1, -L0 - l * L1, -(P - 1) * L1)


def hazards_to_q(a):
    """log q_l = -softplus(-a_l) - sum_{j<l} softplus(a_j) (lam_P = 1); never forms 1 - sigmoid(a) (F1 P9)."""
    z = np.zeros(a.shape[:-1] + (1,), a.dtype)
    logS = np.concatenate([z, -np.cumsum(softplus(a), -1)], -1)
    return np.exp(logS - np.concatenate([softplus(-a), z], -1))


def kappa(Delta, beta, lam0):
    """F1 A6.5(b) contraction modulus of W -> softmin on losses with spread Delta: 1 - lam* <= kappa < 1."""
    r = (1 - lam0) / ((1 - lam0) + lam0 * np.exp(-np.asarray(Delta) / beta))
    return np.minimum(r, 1.0)


def soft_snell(ell, beta, lam0, dtype=np.float64, store=None, rounding="sr", rng=0):
    """Optimal halting.  Returns W (..., P) (W_1 = min_q L), q* (..., P), hazard logits a* (..., P-1).
    store=None: loop-free reverse logaddexp scan in `dtype`.  store="f187" (state rule above) | "f187Z" | "f187W":
    static P-loop in `dtype`, state rounded to (1,8,7) after every step by `rounding` "sr" (sr_1_8_7 with
    np.random.default_rng(rng): seed or Generator) | "rn".  Z~ / w recursions as verify/h3_precision_checks.run."""
    ell = np.asarray(ell, dtype)
    P, sh = ell.shape[-1], ell.min(-1, keepdims=True)
    e = ell - sh
    b, a0, L0, L1 = _prior(beta, lam0, dtype)
    g = log_p0(P, L0, L1) - e / b
    R = np.flip(np.logaddexp.accumulate(np.flip(g, -1), -1), -1)
    lz = R + np.arange(P, dtype=dtype) * L1                             # log Z~_l = -(W_l - m)/beta
    if store is not None:
        gen = np.random.default_rng(rng)
        st = (lambda x: rn_1_8_7(x).astype(dtype)) if rounding == "rn" else (lambda x: sr_1_8_7(x, gen).astype(dtype))
        bb, Lr, mu0 = b[..., 0], L0[..., 0], (1 - np.asarray(lam0, np.float64)).astype(dtype)  # b64-exact, 1 rounding
        WW, Z = [st(e[..., -1])], [st(np.exp(-(e[..., -1] / bb)))]
        for l in range(P - 2, -1, -1):                                  # static loop, both states, no branches
            x, y = e[..., l] + bb * Lr, WW[-1] + bb * L1[..., 0]
            WW.append(st(np.minimum(x, y) - bb * np.log1p(np.exp(-np.abs(x - y) / bb))))
            Z.append(st(np.exp(-(e[..., l] / bb + Lr)) + mu0 * Z[-1]))
        r = (e.max(-1) / bb + Lr)[..., None]
        with np.errstate(divide="ignore"):
            lzZ = np.log(np.stack(Z[::-1], -1))
        lzW = -np.stack(WW[::-1], -1) / b
        lz = {"f187Z": lzZ, "f187W": lzW}.get(store, np.where(r <= 1, lzW, np.where(r <= Z_RANGE, lzZ, lz)))
    return sh - b * lz, np.exp(g - R[..., :1]), (a0 - e[..., :-1] / b) - lz[..., 1:]


def policy_value_and_grad(ell, a, beta, lam0, dtype=np.float64):
    """Arbitrary gate logits a (..., P-1): returns V_1, dL/d ell = q (..., P), dL/da (..., P-1); exact (A6.3(b)).
    V_l = lam_l ell_l + beta kl(lam_l || lam0) + (1 - lam_l) V_{l+1}, kl in softplus form (never 1 - sigmoid)."""
    ell, a = np.asarray(ell, dtype), np.asarray(a, dtype)
    sh = ell.min(-1, keepdims=True)
    e = ell - sh
    b, a0, L0, L1 = _prior(beta, lam0, dtype)
    lam, mu = sigmoid(a), sigmoid(-a)
    kl = lam * (L0 - softplus(-a)) + mu * (L1 - softplus(a))
    V = [e[..., -1]]
    for l in range(e.shape[-1] - 2, -1, -1):
        V.append(lam[..., l] * e[..., l] + b[..., 0] * kl[..., l] + mu[..., l] * V[-1])
    V = np.stack(V[::-1], -1)
    q = hazards_to_q(a)
    grad_a = q[..., :-1] * mu * (e[..., :-1] - V[..., 1:] + b * (a - a0))
    return V[..., 0] + sh[..., 0], q, grad_a


def pathwise_gate_grad(ell_hat, a, beta, lam0, dtype=np.float64):
    """Unbiased (V_1, dL/da) estimates from noisy losses at ALL P depths (affine-in-ell objective, any correlation),
    ONLY if the noise in ell_hat does not also choose the policy (gate logits a independent of the draw).
    ell_hat may carry extra leading sample axes; average them outside."""
    V1, _, ga = policy_value_and_grad(ell_hat, a, beta, lam0, dtype)
    return V1, ga


def sample_halts(a, K, rng):
    """(K, ...) i.i.d. halting depths in 1..P from the gate law q(a) (inverse CDF; the forward pass draws the same law
    with one Bernoulli(lam_l) per visited depth).  Sample axis FIRST throughout."""
    c = np.cumsum(hazards_to_q(np.asarray(a, np.float64)), -1)[..., :-1]
    return 1 + np.sum(rng.random((K,) + c.shape[:-1] + (1,)) >= c, -1)


def _halt_terms(t, a, L0, L1):
    """Masks j < tau, j == tau over gates j = 1..P-1, per-step log-ratios rho_j of q/p0, cost-to-go sum_{i>=j} rho_i."""
    j = np.arange(1, a.shape[-1] + 1)
    before, at = j < t[..., None], j == t[..., None]
    rho = np.where(before, L1 - softplus(a), 0) + np.where(at, L0 - softplus(-a), 0)
    return before, at, np.flip(np.cumsum(np.flip(rho, -1), -1), -1)


def score_function_grad(halt_depths, ell_hat_at_halt, a, beta, lam0, baseline="loo", dtype=np.float64):
    """Unbiased dL/da (..., P-1) from K >= 2 halts per row: halt_depths (K, ...) in 1..P, ell_hat_at_halt (K, ...)
    noisy loss at the halt depth ONLY (E[ell_hat | tau] = ell_tau, halting coins independent of the noise).  LOO
    baselines are unbiased only for INDEPENDENTLY drawn halts: not for sampling without replacement, and not with
    std-normalised advantages.  K = 1 raises unless baseline="none"."""
    t, y, a = np.asarray(halt_depths), np.asarray(ell_hat_at_halt, dtype), np.asarray(a, dtype)
    K, P = t.shape[0], a.shape[-1] + 1
    if K < 2 and baseline != "none":
        raise ValueError(f"baseline={baseline!r} needs K >= 2 halts per row (got K={K}); use baseline='none'")
    if P == 1:
        return np.zeros(a.shape, dtype)
    b, a0, L0, L1 = _prior(beta, lam0, dtype)
    before, at, togo = _halt_terms(t, a, L0, L1)                        # (K, ..., P-1)
    lam = sigmoid(a)
    s = np.where(before, -lam, 0) + np.where(at, 1 - lam, 0)          # d log q_tau / d a_j
    c = y + b[..., 0] * togo[..., 0]                                    # total cost c_k = ell_hat + beta log(q/p0)
    if baseline == "none":
        return np.mean(c[..., None] * s, 0)
    bl = (c.sum(0) - c) / (K - 1)                                       # LOO of total cost
    if baseline == "loo":
        return np.mean((c - bl)[..., None] * s, 0)
    ctg = y[..., None] + b * togo                                       # cost-to-go from gate j
    vis = (before | at).astype(dtype)                                   # sample reached gate j
    n_o, s_o = vis.sum(0) - vis, (vis * ctg).sum(0) - vis * ctg         # other samples that reached j
    return np.mean(vis * (ctg - np.where(n_o > 0, s_o / np.maximum(n_o, 1), bl[..., None])) * s, 0)


def stopvalue_gate_grad(halt_depths, ell_hat, a, beta, lam0, dtype=np.float64):
    """Unbiased dL/da from K >= 1 halts per row with losses at the VISITED depths <= tau (ell_hat (K, ..., P); entries
    past tau are never read): g_l = lam_l 1[tau > l] (ell_hat_l - ell_hat_tau + beta (a_l - a0) - beta R_{l+1}(tau)),
    R_{l+1} = sum_{l < j <= min(tau, P-1)} rho_j  (E[. | tau > l] = V_{l+1}; stop value ell_hat_l is the baseline)."""
    t, y, a = np.asarray(halt_depths), np.asarray(ell_hat, dtype), np.asarray(a, dtype)
    if a.shape[-1] == 0:
        return np.zeros(a.shape, dtype)
    b, a0, L0, L1 = _prior(beta, lam0, dtype)
    before, _, togo = _halt_terms(t, a, L0, L1)
    nxt = np.concatenate([togo[..., 1:], np.zeros_like(togo[..., :1])], -1)
    yt = np.take_along_axis(y, t[..., None] - 1, -1)
    g = np.where(before, y[..., :-1] - yt + b * (a - a0) - b * nxt, 0)
    return np.mean(sigmoid(a) * g, 0)


def snell_target_biascorr(ell_samples, beta, lam0, method="jackknife", dtype=np.float64):
    """Soft-Snell targets from K >= 2 joint samples, ell_samples (K, ..., P).  Returns (W_corr (..., P), target logits
    a0 + (W_corr_{l+1} - mean_l)/beta (..., P-1), W_plugin (..., P) = W(sample mean)).  Plug-in bias at depth l:
    -v_l/(2 beta K) + O(K^-2), v_l = Var under the depth-l sub-problem Gibbs law r^(l) (r^(l) = lam*_l delta_l +
    (1 - lam*_l) r^(l+1)).  "jackknife" (default: bounded as beta -> 0) or "delta" (adds vhat/(2 beta K), ~1/beta)."""
    x = np.asarray(ell_samples, dtype)
    K, m = x.shape[0], x.mean(0)
    W, _, A = soft_snell(m, beta, lam0, dtype)
    b, a0 = _prior(beta, lam0, dtype)[:2]
    if method == "delta":
        d, lam, mu = x - m, sigmoid(A), sigmoid(-A)                     # d (K, ..., P)
        M1, M2, v = d[..., -1], d[..., -1] ** 2, [np.zeros(m.shape[:-1], dtype)]
        for l in range(m.shape[-1] - 2, -1, -1):                        # r^(l)-moments of each deviation
            M1, M2 = lam[..., l] * d[..., l] + mu[..., l] * M1, lam[..., l] * d[..., l] ** 2 + mu[..., l] * M2
            v.append(np.sum(M2 - M1 ** 2, 0) / (K - 1))
        Wc = W + np.stack(v[::-1], -1) / (2 * b * K)
    else:
        Wc = K * W - (K - 1) * soft_snell((K * m - x) / (K - 1), beta, lam0, dtype)[0].mean(0)
    return Wc, a0 + (Wc[..., 1:] - m[..., :-1]) / b, W


def halting_guard(P, H, overhead=GATE_OVERHEAD_S, q=None, N=1024, hw=None, compact=True):
    """Roofline cost of fixed depth P vs gated halting with stop law q ((P,) or (N, P); default: run to P).
    Depth l runs on n_l = N P(tau >= l) rows padded to block_m: T(n) = max(24 H^2 n_pad / F, 24 H^2 / BW) + launch.
    Gate after depths 1..P-1: logits fused into the block epilogue (2H flops/row), exclusive scan of N flags (8N B)
    and gather of the surviving (1,8,7) state (4H B/row) + `overhead`.  Grid stays ceil(N/block_m); tiles past the
    device-side count exit (no host sync).  compact=False (synchronous batch, rows stay in place): a tile runs at
    full cost while any row is active, E tiles = (N/block_m)(1 - (1 - P(tau>=l))^block_m); no scan / gather.
    Returns dict(E_depth, t_fixed, t_halt, saving, use_gate)."""
    hw = dict(HW, **(hw or {}))
    q = np.full(P, 0.0) if q is None else np.asarray(q, np.float64).reshape(-1, P).mean(0)
    if q.sum() == 0:
        q[-1] = 1.0
    reach = np.flip(np.cumsum(np.flip(q)))                              # P(tau >= l), l = 1..P
    F, BW, bm = hw["peak_flops"], hw["hbm_bw"], hw["block_m"]
    fl = 2 * BLOCK_PARAMS_PER_H2 * H * H

    def T(n, rows):                                                     # weights read iff >= 1 row (Poisson)
        return np.maximum(fl * rows / F, -np.expm1(-n) * fl / BW) + hw["launch_s"]

    n = N * reach
    rows = np.ceil(n / bm) * bm if compact else N * -np.expm1(bm * np.log1p(-np.minimum(reach, 1 - 1e-16)))
    t_fixed = P * T(N, np.ceil(N / bm) * bm)
    gate = (compact * (8 * N + 4 * H * n[1:])) / BW + 2 * H * n[:-1] / F + overhead
    t_halt = float(np.sum(T(n, rows)) + np.sum(gate))
    use = t_halt < (1 - GUARD_MARGIN) * t_fixed
    return dict(E_depth=float(reach.sum()), t_fixed=float(t_fixed), t_halt=t_halt, use_gate=bool(use),
                saving=float(1 - (t_halt if use else t_fixed) / t_fixed))
