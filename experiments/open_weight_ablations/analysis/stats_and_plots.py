#!/usr/bin/env python3
"""Pre-registered statistical protocol & Paper P6 §7 JSON/LaTeX table generator.

Pure Python + NumPy (zero exotic dependencies):
  - `bca_paired_bootstrap`: Exact Bias-Corrected & Accelerated (BCa) paired bootstrap
    (optional stratification) + paired sign-flip permutation two-sided p-value (`10,000` draws).
  - `difference_in_differences`: Standardized Binary-vs-Graded DiD interaction `Δ_DiD` with
    BCa 95% CI and permutation p-value (Exp A1).
  - `greens_theorem_phase_metrics`: Signed Green's-theorem enclosed loop area `A_loop`,
    cumulative phase-plane winding number `W`, tortuosity `T`, and step-order permutation test
    (Exp A2).
  - `mcnemar_exact_test` & `cmh_stratified_test`: Exact two-sided binomial McNemar test on
    discordant `(W, L)` pairs and Cochran–Mantel–Haenszel 3-seed stratified aggregation.
  - `holm_bonferroni`: Exact step-down Holm–Bonferroni family-wise error correction (`H1`–`H4`).
  - `evaluate_stage_gate`: Quantitative Go/No-Go Stop Gate checker matching `PREREGISTRATION.md`.
  - `generate_p6_section7_artifacts`: Produces `p6_section7_summary.json` and camera-ready
    LaTeX `booktabs` tables (`tab_a1_contact.tex` .. `tab_a4_gates.tex`).
"""

from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass
import json
import math
from pathlib import Path
from typing import Any, Sequence

import numpy as np

__all__ = [
    "BootstrapResult",
    "DiDResult",
    "PhasePlaneResult",
    "McNemarResult",
    "CMHResult",
    "HolmResult",
    "bca_paired_bootstrap",
    "difference_in_differences",
    "greens_theorem_phase_metrics",
    "mcnemar_exact_test",
    "cmh_stratified_test",
    "holm_bonferroni",
    "evaluate_stage_gate",
    "generate_p6_section7_artifacts",
]


# ===========================================================================
# Exact Pure-Math Normal CDF / Inverse CDF (Acklam's Rational Approximation)
# ===========================================================================


def _norm_cdf(x: float) -> float:
    return 0.5 * math.erfc(-x / math.sqrt(2.0))


def _norm_ppf(p: float) -> float:
    """Inverse standard normal CDF accurate to < 1.15e-9 across (0, 1)."""
    if not (0.0 < p < 1.0):
        if p <= 0.0:
            return -math.inf
        if p >= 1.0:
            return math.inf
        return math.nan

    a = (
        -3.969683028665376e01,
        2.209460984245205e02,
        -2.759285104469687e02,
        1.383577518672690e02,
        -3.066479806614716e01,
        2.506628277459239e00,
    )
    b = (
        -5.447609879822406e01,
        1.615858368580409e02,
        -1.556989798598866e02,
        6.680131188771972e01,
        -1.328068155288572e01,
    )
    c = (
        -7.784894002430293e-03,
        -3.223964580411365e-01,
        -2.400758277161838e00,
        -2.549732539343734e00,
        4.374664141464968e00,
        2.938163982698783e00,
    )
    d = (
        7.784695709041462e-03,
        3.224671290700398e-01,
        2.445134137142996e00,
        3.754408661907416e00,
    )
    plow = 0.02425
    phigh = 1.0 - plow

    if p < plow:
        q = math.sqrt(-2.0 * math.log(p))
        return (((((c[0] * q + c[1]) * q + c[2]) * q + c[3]) * q + c[4]) * q + c[5]) / (
            (((d[0] * q + d[1]) * q + d[2]) * q + d[3]) * q + 1.0
        )
    if p <= phigh:
        q = p - 0.5
        r = q * q
        return (
            (((((a[0] * r + a[1]) * r + a[2]) * r + a[3]) * r + a[4]) * r + a[5]) * q
            / (((((b[0] * r + b[1]) * r + b[2]) * r + b[3]) * r + b[4]) * r + 1.0)
        )
    q = math.sqrt(-2.0 * math.log(1.0 - p))
    return -(((((c[0] * q + c[1]) * q + c[2]) * q + c[3]) * q + c[4]) * q + c[5]) / (
        (((d[0] * q + d[1]) * q + d[2]) * q + d[3]) * q + 1.0
    )


def _bca_quantiles(boot_vals: np.ndarray, theta_hat: float, accel: float, alpha: float) -> tuple[float, float, float]:
    """Compute (ci_low, ci_high, z0) from bootstrap distribution and jackknife acceleration."""
    b_cnt = len(boot_vals)
    if b_cnt == 0 or float(np.std(boot_vals)) == 0.0:
        return float(theta_hat), float(theta_hat), 0.0

    # Continuity-guarded proportion strictly below theta_hat
    prop_lt = float(np.mean(boot_vals < theta_hat))
    eps = 0.5 / float(b_cnt)
    prop_lt = min(1.0 - eps, max(eps, prop_lt))
    z0 = _norm_ppf(prop_lt)

    z_lo = _norm_ppf(alpha / 2.0)
    z_hi = _norm_ppf(1.0 - alpha / 2.0)

    def _adj_prob(z_a: float) -> float:
        denom = 1.0 - accel * (z0 + z_a)
        if denom <= 1e-12:
            return 1.0 - eps if z_a > 0 else eps
        p_adj = _norm_cdf(z0 + (z0 + z_a) / denom)
        return min(1.0 - eps, max(eps, p_adj))

    p_lo = _adj_prob(z_lo)
    p_hi = _adj_prob(z_hi)
    ci_lo, ci_hi = np.quantile(boot_vals, [p_lo, p_hi])
    return float(ci_lo), float(ci_hi), float(z0)


# ===========================================================================
# 1. BCa Paired Bootstrap (Optional Stratification) + Paired Sign-Flip Test
# ===========================================================================


@dataclass(frozen=True)
class BootstrapResult:
    estimate: float
    se: float
    ci_low: float
    ci_high: float
    p_value: float
    z0: float
    acceleration: float
    n: int
    n_resamples: int
    alpha: float

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def bca_paired_bootstrap(
    x_treat: Sequence[float] | np.ndarray,
    x_ctrl: Sequence[float] | np.ndarray,
    *,
    n_resamples: int = 10000,
    alpha: float = 0.05,
    seed: int = 0,
    strata: Sequence[Any] | np.ndarray | None = None,
) -> BootstrapResult:
    """Stratified or unstratified BCa paired bootstrap + exact paired sign-flip permutation test."""
    xt = np.asarray(x_treat, dtype=np.float64).ravel()
    xc = np.asarray(x_ctrl, dtype=np.float64).ravel()
    if xt.shape != xc.shape:
        raise ValueError(f"x_treat shape {xt.shape} must match x_ctrl shape {xc.shape}")
    n = xt.size
    if n < 2:
        raise ValueError(f"bca_paired_bootstrap requires n >= 2 pairs, got {n}")

    diffs = xt - xc
    theta_hat = float(np.mean(diffs))
    rng = np.random.default_rng(seed)

    # Bootstrap resamples (stratified if strata provided)
    if strata is None:
        idx = rng.integers(0, n, size=(n_resamples, n))
        boot_vals = diffs[idx].mean(axis=1)
    else:
        st_arr = np.asarray(strata).ravel()
        if st_arr.size != n:
            raise ValueError(f"strata length ({st_arr.size}) must equal sample size ({n})")
        uniq = np.unique(st_arr)
        boot_sum = np.zeros(n_resamples, dtype=np.float64)
        for u in uniq:
            pos = np.flatnonzero(st_arr == u)
            k = pos.size
            sub_idx = rng.integers(0, k, size=(n_resamples, k))
            boot_sum += diffs[pos[sub_idx]].sum(axis=1)
        boot_vals = boot_sum / float(n)

    # Exact leave-one-out jackknife for sample mean: theta_(-i) = (sum - d_i) / (n - 1)
    total = float(np.sum(diffs))
    jack = (total - diffs) / float(n - 1)
    jack_dot = float(np.mean(jack))
    u = jack_dot - jack
    denom = float(np.sum(u * u))
    accel = (float(np.sum(u**3)) / (6.0 * (denom**1.5))) if denom > 0.0 else 0.0

    ci_lo, ci_hi, z0 = _bca_quantiles(boot_vals, theta_hat, accel, alpha)

    # Exact paired sign-flip permutation two-sided p-value (Phipson-Smyth)
    signs = rng.choice(np.array([-1.0, 1.0]), size=(n_resamples, n))
    perm_means = (signs * diffs[None, :]).mean(axis=1)
    extreme = int(np.sum(np.abs(perm_means) >= abs(theta_hat) - 1e-12))
    p_val = float(extreme + 1) / float(n_resamples + 1)

    return BootstrapResult(
        estimate=theta_hat,
        se=float(np.std(boot_vals, ddof=1)),
        ci_low=ci_lo,
        ci_high=ci_hi,
        p_value=p_val,
        z0=z0,
        acceleration=float(accel),
        n=int(n),
        n_resamples=int(n_resamples),
        alpha=float(alpha),
    )


# ===========================================================================
# 2. Difference-in-Differences (Exp A1 Binary-to-Graded Interaction Δ_DiD)
# ===========================================================================


@dataclass(frozen=True)
class DiDResult:
    delta_did: float
    graded_diff_std: float
    binary_diff_std: float
    se: float
    ci_low: float
    ci_high: float
    p_value: float
    n_graded: int
    n_binary: int

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def difference_in_differences(
    graded_treat: Sequence[float] | np.ndarray,
    graded_ctrl: Sequence[float] | np.ndarray,
    binary_treat: Sequence[float] | np.ndarray,
    binary_ctrl: Sequence[float] | np.ndarray,
    *,
    graded_scale: float = 1.0,
    binary_scale: float = 1.0,
    n_resamples: int = 10000,
    alpha: float = 0.05,
    seed: int = 0,
) -> DiDResult:
    """Standardized paired Difference-in-Differences interaction `Δ_DiD` with BCa CI & permutation p."""
    dg = (np.asarray(graded_treat, dtype=np.float64).ravel() - np.asarray(graded_ctrl, dtype=np.float64).ravel()) / float(graded_scale)
    db = (np.asarray(binary_treat, dtype=np.float64).ravel() - np.asarray(binary_ctrl, dtype=np.float64).ravel()) / float(binary_scale)
    ng, nb = dg.size, db.size
    if ng < 2 or nb < 2:
        raise ValueError(f"DiD requires >= 2 paired samples in each regime, got ng={ng}, nb={nb}")

    mean_g = float(np.mean(dg))
    mean_b = float(np.mean(db))
    did_hat = mean_g - mean_b

    rng = np.random.default_rng(seed)
    idx_g = rng.integers(0, ng, size=(n_resamples, ng))
    idx_b = rng.integers(0, nb, size=(n_resamples, nb))
    boot_did = dg[idx_g].mean(axis=1) - db[idx_b].mean(axis=1)

    # Two-sample leave-one-out jackknife for BCa acceleration
    sum_g, sum_b = float(np.sum(dg)), float(np.sum(db))
    jack_g = ((sum_g - dg) / float(ng - 1)) - mean_b
    jack_b = mean_g - ((sum_b - db) / float(nb - 1))
    jack_all = np.concatenate([jack_g, jack_b])
    u = float(np.mean(jack_all)) - jack_all
    denom = float(np.sum(u * u))
    accel = (float(np.sum(u**3)) / (6.0 * (denom**1.5))) if denom > 0.0 else 0.0

    ci_lo, ci_hi, _ = _bca_quantiles(boot_did, did_hat, accel, alpha)

    # Two-sided permutation test exchanging graded vs binary regime labels of standardized diffs
    pooled = np.concatenate([dg, db])
    n_tot = pooled.size
    extreme = 0
    for _ in range(n_resamples):
        perm = rng.permutation(n_tot)
        d_perm = float(pooled[perm[:ng]].mean() - pooled[perm[ng:]].mean())
        if abs(d_perm) >= abs(did_hat) - 1e-12:
            extreme += 1
    p_val = float(extreme + 1) / float(n_resamples + 1)

    return DiDResult(
        delta_did=did_hat,
        graded_diff_std=mean_g,
        binary_diff_std=mean_b,
        se=float(np.std(boot_did, ddof=1)),
        ci_low=ci_lo,
        ci_high=ci_hi,
        p_value=p_val,
        n_graded=int(ng),
        n_binary=int(nb),
    )


# ===========================================================================
# 3. Green's-Theorem Signed Phase-Plane Loop Area & Winding Permutation (Exp A2)
# ===========================================================================


@dataclass(frozen=True)
class PhasePlaneResult:
    signed_loop_area: float
    abs_loop_area: float
    winding_number: float
    path_length: float
    net_displacement: float
    tortuosity: float
    perm_p_value: float
    n_steps: int
    n_permutations: int

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        if not math.isfinite(d["tortuosity"]):
            d["tortuosity"] = None
        return d


def _loop_area_from_points(j_pts: np.ndarray, l_pts: np.ndarray) -> tuple[float, float]:
    """Compute exact Green's-theorem signed loop area & winding number for trajectory (J_t, L_t)."""
    # Avoid double-counting endpoint when computing centroid of an explicitly closed loop
    is_closed = bool(math.hypot(float(j_pts[-1] - j_pts[0]), float(l_pts[-1] - l_pts[0])) <= 1e-12)
    cx = float(np.mean(j_pts[:-1])) if (is_closed and j_pts.size > 1) else float(np.mean(j_pts))
    cy = float(np.mean(l_pts[:-1])) if (is_closed and l_pts.size > 1) else float(np.mean(l_pts))
    x = j_pts - cx
    y = l_pts - cy
    dx = np.diff(x)
    dy = np.diff(y)
    # Note: x_t * dy_t - y_t * dx_t == x_t * y_{t+1} - y_t * x_{t+1} identically
    cross = x[:-1] * dy - y[:-1] * dx
    area = 0.5 * float(np.sum(cross))
    dot = x[:-1] * x[1:] + y[:-1] * y[1:]
    r_prod = np.hypot(x[:-1], y[:-1]) * np.hypot(x[1:], y[1:])
    # Guard atan2(±0, -|v|^2) = ±pi branch-cut artifact when a collinear straight path crosses its centroid
    collinear_origin = (np.abs(cross) <= 1e-12 * np.maximum(r_prod, 1e-30)) & (dot <= 0.0)
    dtheta = np.where(collinear_origin, 0.0, np.arctan2(cross, dot))
    winding = float(np.sum(dtheta)) / (2.0 * math.pi)
    return area, winding


def greens_theorem_phase_metrics(
    accuracy_series: Sequence[float] | np.ndarray,
    length_series: Sequence[float] | np.ndarray,
    *,
    n_permutations: int = 10000,
    seed: int = 0,
) -> PhasePlaneResult:
    """Green's-theorem signed loop area `A_loop`, winding number `W`, tortuosity, & step-order test."""
    j = np.asarray(accuracy_series, dtype=np.float64).ravel()
    lv = np.asarray(length_series, dtype=np.float64).ravel()
    if j.shape != lv.shape:
        raise ValueError(f"accuracy_series shape {j.shape} must match length_series shape {lv.shape}")
    if j.size < 3:
        raise ValueError(f"Phase-plane metrics require >= 3 points, got {j.size}")

    area, winding = _loop_area_from_points(j, lv)
    dj = np.diff(j)
    dl = np.diff(lv)
    path_len = float(np.sum(np.hypot(dj, dl)))
    net_disp = float(math.hypot(float(j[-1] - j[0]), float(lv[-1] - lv[0])))
    tort = (path_len / net_disp) if net_disp > 1e-12 else math.inf

    # Step-order permutation test: shuffles increment order while preserving marginal step vectors
    n_inc = dj.size
    rng = np.random.default_rng(seed)
    obs_abs = abs(area)
    if obs_abs <= 1e-15 or n_permutations <= 0:
        perm_p = 1.0
    else:
        extreme = 0
        zeros = np.zeros(1, dtype=np.float64)
        for _ in range(n_permutations):
            p = rng.permutation(n_inc)
            jp = np.concatenate([zeros, np.cumsum(dj[p])])
            lp = np.concatenate([zeros, np.cumsum(dl[p])])
            a_perm, _ = _loop_area_from_points(jp, lp)
            if abs(a_perm) >= obs_abs - 1e-12:
                extreme += 1
        perm_p = float(extreme + 1) / float(n_permutations + 1)

    return PhasePlaneResult(
        signed_loop_area=area,
        abs_loop_area=obs_abs,
        winding_number=winding,
        path_length=path_len,
        net_displacement=net_disp,
        tortuosity=tort,
        perm_p_value=perm_p,
        n_steps=int(n_inc),
        n_permutations=int(n_permutations),
    )


# ===========================================================================
# 4. Exact Two-Sided McNemar Test & Cochran–Mantel–Haenszel Stratified Test
# ===========================================================================


@dataclass(frozen=True)
class McNemarResult:
    wins_treat_only: int
    wins_ctrl_only: int
    n_discordant: int
    odds_ratio: float
    p_value: float

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        if not math.isfinite(d["odds_ratio"]):
            d["odds_ratio"] = None
        return d


def _exact_binomial_two_sided_half(k: int, n: int) -> float:
    """Exact two-sided P(Bin(n, 0.5) <= k or >= n - k) for k <= n // 2 without overflow."""
    if n <= 0:
        return 1.0
    k = min(k, n - k)
    if 2 * k == n:
        return 1.0
    if n <= 1000:
        tail_num = sum(math.comb(n, i) for i in range(k + 1))
        p_one_tail = math.ldexp(float(tail_num), -n)
        return min(1.0, 2.0 * p_one_tail)
    # Log-sum-exp via lgamma for arbitrarily large n
    log_n_fact = math.lgamma(n + 1)
    log2_n = n * math.log(2.0)
    log_terms = [log_n_fact - math.lgamma(i + 1) - math.lgamma(n - i + 1) - log2_n for i in range(k + 1)]
    m = max(log_terms)
    p_one_tail = math.exp(m) * sum(math.exp(lt - m) for lt in log_terms)
    return min(1.0, 2.0 * p_one_tail)


def mcnemar_exact_test(wins_treat_only: int, wins_ctrl_only: int) -> McNemarResult:
    """Exact two-sided McNemar test on discordant prompt outcomes `(W, L)`."""
    w, l = int(wins_treat_only), int(wins_ctrl_only)
    if w < 0 or l < 0:
        raise ValueError(f"Discordant counts must be non-negative, got W={w}, L={l}")
    n = w + l
    if n == 0:
        return McNemarResult(w, l, 0, 1.0, 1.0)
    odds = (float(w) / float(l)) if l > 0 else math.inf
    p_val = _exact_binomial_two_sided_half(min(w, l), n)
    return McNemarResult(w, l, n, odds, p_val)


@dataclass(frozen=True)
class CMHResult:
    n_strata: int
    total_wins_treat_only: int
    total_wins_ctrl_only: int
    cmh_chi2: float
    p_value_cmh: float
    p_value_exact_pooled: float
    pooled_odds_ratio: float

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        if not math.isfinite(d["pooled_odds_ratio"]):
            d["pooled_odds_ratio"] = None
        return d


def cmh_stratified_test(paired_strata: Sequence[tuple[int, int]]) -> CMHResult:
    """Cochran–Mantel–Haenszel stratified test aggregating matched `(W_s, L_s)` pairs across seeds."""
    if len(paired_strata) == 0:
        raise ValueError("cmh_stratified_test requires at least one stratum")
    w_tot = 0
    l_tot = 0
    for w_s, l_s in paired_strata:
        if w_s < 0 or l_s < 0:
            raise ValueError(f"Negative discordant count in stratum: ({w_s}, {l_s})")
        w_tot += int(w_s)
        l_tot += int(l_s)
    n_disc = w_tot + l_tot
    if n_disc == 0:
        return CMHResult(len(paired_strata), 0, 0, 0.0, 1.0, 1.0, 1.0)

    # Continuity-corrected Mantel-Haenszel chi^2 (1 df) for matched pairs across K strata
    diff = max(abs(w_tot - l_tot) - 1.0, 0.0)
    chi2 = (diff * diff) / float(n_disc)
    # 1-df chi-square survival function: P(Chi2_1 >= x) = erfc(sqrt(x / 2))
    p_cmh = math.erfc(math.sqrt(chi2 / 2.0))
    p_exact = _exact_binomial_two_sided_half(min(w_tot, l_tot), n_disc)
    odds = (float(w_tot) / float(l_tot)) if l_tot > 0 else math.inf
    return CMHResult(
        n_strata=len(paired_strata),
        total_wins_treat_only=w_tot,
        total_wins_ctrl_only=l_tot,
        cmh_chi2=chi2,
        p_value_cmh=p_cmh,
        p_value_exact_pooled=p_exact,
        pooled_odds_ratio=odds,
    )


# ===========================================================================
# 5. Step-Down Holm–Bonferroni Family-Wise Error Control
# ===========================================================================


@dataclass(frozen=True)
class HolmResult:
    raw_p_values: list[float]
    adjusted_p_values: list[float]
    rejected: list[bool]
    alpha: float

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def holm_bonferroni(p_values: Sequence[float], *, alpha: float = 0.05) -> HolmResult:
    """Exact step-down Holm–Bonferroni family-wise error control."""
    raw = [float(p) for p in p_values]
    m = len(raw)
    if m == 0:
        return HolmResult([], [], [], float(alpha))
    for p in raw:
        if not (0.0 <= p <= 1.0):
            raise ValueError(f"p-value must be in [0, 1], got {p}")

    order = sorted(range(m), key=lambda i: raw[i])
    adj = [0.0] * m
    running_max = 0.0
    for rank, idx in enumerate(order):
        scaled = (m - rank) * raw[idx]
        running_max = max(running_max, scaled)
        adj[idx] = min(1.0, running_max)
    rejected = [a < float(alpha) for a in adj]
    return HolmResult(raw_p_values=raw, adjusted_p_values=adj, rejected=rejected, alpha=float(alpha))


# ===========================================================================
# 6. Pre-Registered Quantitative Go/No-Go Stop Gate Evaluator
# ===========================================================================


def evaluate_stage_gate(experiment: str, metrics: dict[str, Any]) -> dict[str, Any]:
    """Evaluate quantitative Go/No-Go stop gates locked in `PREREGISTRATION.md`."""
    exp = experiment.strip().lower()
    triggered: list[str] = []

    if exp in ("stage0b", "stage0b_frozen_oracle"):
        mse_r = float(metrics.get("max_mse_ratio_vs_loo", 1.0))
        rev_r = float(metrics.get("max_sign_reversal_rate", 0.0))
        if mse_r > 1.5:
            triggered.append(f"max_mse_ratio_vs_loo={mse_r:.3f} > 1.50")
        if rev_r > 0.02:
            triggered.append(f"max_sign_reversal_rate={rev_r:.4f} > 0.02")
        advance = len(triggered) > 0
        return {
            "experiment": exp,
            "advance": advance,
            "decision": "TRIGGER_EXP_A4" if advance else "SKIP_EXP_A4_SAVE_BUDGET",
            "triggered_rules": triggered,
        }

    if exp in ("a1", "exp_a1", "exp_a1_binary_vs_graded"):
        rel_j = abs(float(metrics.get("rel_reward_delta_heavytail", 0.0)))
        fast_pp = abs(float(metrics.get("fast_rate_delta_pp", 0.0)))
        did_pct = abs(float(metrics.get("did_delta_pct", 0.0)))
        neg_cos = bool(metrics.get("any_negative_grad_cos", False))
        if rel_j >= 0.025:
            triggered.append(f"|rel_reward_delta_heavytail|={rel_j:.4f} >= 0.025")
        if fast_pp >= 2.0:
            triggered.append(f"|fast_rate_delta_pp|={fast_pp:.2f} >= 2.0")
        if did_pct >= 2.0:
            triggered.append(f"|did_delta_pct|={did_pct:.2f} >= 2.0")
        if neg_cos:
            triggered.append("negative_online_grad_cos_detected")
        advance = len(triggered) > 0
        return {
            "experiment": exp,
            "advance": advance,
            "decision": "ADVANCE_TO_3SEED_LOCK" if advance else "STOP_PILOT_REPORT_NULL_HONESTLY",
            "triggered_rules": triggered,
        }

    if exp in ("a2", "exp_a2", "exp_a2_alp_vs_thm_e9"):
        du_lp = float(metrics.get("u_lp_delta", 0.0))
        loop_ratio = float(metrics.get("loop_area_ratio_naive_over_e9", 0.0))
        loop_p = float(metrics.get("loop_perm_p", 1.0))
        tok_save = float(metrics.get("iso_accuracy_token_saving_frac", 0.0))
        if du_lp >= 0.005:
            triggered.append(f"u_lp_delta={du_lp:.4f} >= 0.005")
        if loop_ratio >= 2.0 and loop_p < 0.10:
            triggered.append(f"loop_ratio={loop_ratio:.2f} >= 2.0 (p={loop_p:.4f} < 0.10)")
        if tok_save >= 0.08:
            triggered.append(f"iso_accuracy_token_saving={tok_save:.3f} >= 0.08")
        advance = len(triggered) > 0
        return {
            "experiment": exp,
            "advance": advance,
            "decision": "ADVANCE_TO_3SEED_LOCK" if advance else "STOP_PILOT_REPORT_NULL_HONESTLY",
            "triggered_rules": triggered,
        }

    if exp in ("a3", "exp_a3", "exp_a3_bf16_vs_keyed_sr"):
        kl_ratio = float(metrics.get("kl_reduction_ratio", 0.0))
        surv_lift = float(metrics.get("weight_survival_lift_ratio", 0.0))
        curl_ratio = float(metrics.get("curl_2form_reduction_ratio", 0.0))
        speedup = float(metrics.get("steps_to_90pct_speedup_frac", 0.0))
        if kl_ratio >= 1.5:
            triggered.append(f"kl_reduction_ratio={kl_ratio:.2f} >= 1.5")
        if surv_lift >= 1.5:
            triggered.append(f"weight_survival_lift_ratio={surv_lift:.2f} >= 1.5")
        if curl_ratio >= 5.0:
            triggered.append(f"curl_2form_reduction_ratio={curl_ratio:.2f} >= 5.0")
        if speedup >= 0.10:
            triggered.append(f"steps_to_90pct_speedup={speedup:.3f} >= 0.10")
        advance = len(triggered) > 0
        return {
            "experiment": exp,
            "advance": advance,
            "decision": "ADVANCE_TO_3SEED_LOCK" if advance else "STOP_PILOT_REPORT_NULL_HONESTLY",
            "triggered_rules": triggered,
        }

    if exp in ("a4", "exp_a4", "exp_a4_outlier_shrinkage"):
        mse_r = float(metrics.get("training_mse_ratio", 0.0))
        rev_cut = float(metrics.get("reversal_reduction_pp", 0.0))
        rel_j = float(metrics.get("rel_reward_delta", 0.0))
        if mse_r >= 1.3:
            triggered.append(f"training_mse_ratio={mse_r:.2f} >= 1.3")
        if rev_cut >= 1.5:
            triggered.append(f"reversal_reduction_pp={rev_cut:.2f} >= 1.5")
        if rel_j >= 0.015:
            triggered.append(f"rel_reward_delta={rel_j:.4f} >= 0.015")
        advance = len(triggered) > 0
        return {
            "experiment": exp,
            "advance": advance,
            "decision": "ADVANCE_TO_3SEED_LOCK" if advance else "STOP_PILOT_REPORT_NULL_HONESTLY",
            "triggered_rules": triggered,
        }

    raise ValueError(f"Unknown stage-gate experiment identifier: {experiment!r}")


# ===========================================================================
# 7. Paper P6 §7 Summary JSON & Camera-Ready LaTeX Table Generator
# ===========================================================================


def _fmt_num(val: Any, fmt: str = ".3f", fallback: str = "--") -> str:
    if val is None:
        return fallback
    try:
        fv = float(val)
        if not math.isfinite(fv):
            return fallback
        return format(fv, fmt)
    except (TypeError, ValueError):
        return str(val)


def _fmt_p(p: Any) -> str:
    if p is None:
        return "--"
    pv = float(p)
    if pv < 1e-4:
        return "$<10^{-4}$"
    return f"${pv:.4f}$"


def _tex_escape(text: str) -> str:
    return text.replace("_", "\\_").replace("%", "\\%")


def _build_booktabs_table(caption: str, label: str, headers: list[str], rows: list[list[str]]) -> str:
    col_spec = "l" + "c" * (len(headers) - 1)
    lines = [
        "% Auto-generated by experiments/open_weight_ablations/analysis/stats_and_plots.py",
        "\\begin{table}[t]",
        "\\centering",
        f"\\caption{{{caption}}}",
        f"\\label{{{label}}}",
        f"\\begin{{tabular}}{{{col_spec}}}",
        "\\toprule",
        " & ".join(headers) + " \\\\",
        "\\midrule",
    ]
    for r in rows:
        lines.append(" & ".join(r) + " \\\\")
    lines.extend(["\\bottomrule", "\\end{tabular}", "\\end{table}", ""])
    return "\n".join(lines)


def generate_p6_section7_artifacts(
    results_bundle: dict[str, Any],
    output_dir: str | Path,
    *,
    n_resamples: int = 10000,
    seed: int = 42,
) -> dict[str, Any]:
    """Compute pre-registered stats and emit Paper P6 §7 JSON summary + 4 LaTeX booktabs tables."""
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    summary: dict[str, Any] = {"experiments": {}, "holm_bonferroni": None, "generated_files": []}
    primary_p_labels: list[str] = []
    primary_p_vals: list[float] = []

    # --- Exp A1: Binary-vs-Graded Contact Cliff ---
    a1 = results_bundle.get("exp_a1")
    a1_rows: list[list[str]] = []
    if isinstance(a1, dict):
        a1_out: dict[str, Any] = {}
        if all(k in a1 for k in ("graded_loo", "graded_std", "binary_loo", "binary_std")):
            boot_bin = bca_paired_bootstrap(a1["binary_loo"], a1["binary_std"], n_resamples=n_resamples, seed=seed)
            boot_grd = bca_paired_bootstrap(a1["graded_loo"], a1["graded_std"], n_resamples=n_resamples, seed=seed + 1)
            did = difference_in_differences(
                a1["graded_loo"],
                a1["graded_std"],
                a1["binary_loo"],
                a1["binary_std"],
                graded_scale=float(a1.get("graded_scale", 10.0)),
                binary_scale=float(a1.get("binary_scale", 1.0)),
                n_resamples=n_resamples,
                seed=seed + 2,
            )
            a1_out = {"binary": boot_bin.to_dict(), "graded": boot_grd.to_dict(), "did": did.to_dict()}
            primary_p_labels.append("H1_exp_a1_did")
            primary_p_vals.append(did.p_value)
            a1_rows.append(
                [
                    "Binary $\\{0,1\\}$",
                    _fmt_num(boot_bin.estimate, "+.4f"),
                    f"[{_fmt_num(boot_bin.ci_low, '+.4f')}, {_fmt_num(boot_bin.ci_high, '+.4f')}]",
                    _fmt_p(boot_bin.p_value),
                ]
            )
            a1_rows.append(
                [
                    "Heavy-Tail Graded",
                    _fmt_num(boot_grd.estimate, "+.4f"),
                    f"[{_fmt_num(boot_grd.ci_low, '+.4f')}, {_fmt_num(boot_grd.ci_high, '+.4f')}]",
                    _fmt_p(boot_grd.p_value),
                ]
            )
            a1_rows.append(
                [
                    "$\\Delta_{\\mathrm{DiD}}$ (std.)",
                    _fmt_num(did.delta_did, "+.4f"),
                    f"[{_fmt_num(did.ci_low, '+.4f')}, {_fmt_num(did.ci_high, '+.4f')}]",
                    _fmt_p(did.p_value),
                ]
            )
        summary["experiments"]["exp_a1"] = a1_out
    if not a1_rows:
        a1_rows = [["Pending GPU run", "--", "--", "--"]]
    tab_a1 = _build_booktabs_table(
        "Exp A1: Binary-to-Graded Contact Cliff on \\texttt{Qwen3-4B-Base} (Exact LOO $-$ GRPO std-norm).",
        "tab:p6_a1_contact",
        ["Regime", "$\\Delta J$", "95\\% BCa CI", "$p$-value"],
        a1_rows,
    )
    p_a1 = out_dir / "tab_a1_contact.tex"
    p_a1.write_text(tab_a1, encoding="utf-8")
    summary["generated_files"].append(str(p_a1))

    # --- Exp A2: Multi-Prompt Length Cycling ---
    a2 = results_bundle.get("exp_a2")
    a2_rows: list[list[str]] = []
    if isinstance(a2, dict):
        a2_out: dict[str, Any] = {}
        if "u_lp_thm_e9" in a2 and "u_lp_naive_alp" in a2:
            boot_u = bca_paired_bootstrap(a2["u_lp_thm_e9"], a2["u_lp_naive_alp"], n_resamples=n_resamples, seed=seed + 3)
            a2_out["u_lp_delta"] = boot_u.to_dict()
            primary_p_labels.append("H2_exp_a2_u_lp")
            primary_p_vals.append(boot_u.p_value)
        for arm_key in ("naive_loo_alp", "thm_e9_lp"):
            traj = a2.get("trajectories", {}).get(arm_key)
            if isinstance(traj, dict) and "accuracy" in traj and "length" in traj:
                pp = greens_theorem_phase_metrics(traj["accuracy"], traj["length"], n_permutations=n_resamples, seed=seed + 4)
                a2_out[f"phase_{arm_key}"] = pp.to_dict()
                a2_rows.append(
                    [
                        _tex_escape(arm_key),
                        _fmt_num(pp.signed_loop_area, "+.5f"),
                        _fmt_num(pp.winding_number, "+.3f"),
                        _fmt_p(pp.perm_p_value),
                    ]
                )
        summary["experiments"]["exp_a2"] = a2_out
    if not a2_rows:
        a2_rows = [["Pending GPU run", "--", "--", "--"]]
    tab_a2 = _build_booktabs_table(
        "Exp A2: Multi-Prompt Phase-Plane Circulation ($\\mathcal{A}_{\\mathrm{loop}}$, Winding $W$) and $U_{\\mathrm{LP}}$.",
        "tab:p6_a2_length",
        ["Arm", "$\\mathcal{A}_{\\mathrm{loop}}$", "Winding $W$", "Perm $p$"],
        a2_rows,
    )
    p_a2 = out_dir / "tab_a2_length.tex"
    p_a2.write_text(tab_a2, encoding="utf-8")
    summary["generated_files"].append(str(p_a2))

    # --- Exp A3: BF16 Curl vs Weight Sticking vs THM-H10 Keyed SR ---
    a3 = results_bundle.get("exp_a3")
    a3_rows: list[list[str]] = []
    if isinstance(a3, dict):
        a3_out: dict[str, Any] = {}
        if "a3_3_reward" in a3 and "a3_2_reward" in a3:
            boot_sr = bca_paired_bootstrap(a3["a3_3_reward"], a3["a3_2_reward"], n_resamples=n_resamples, seed=seed + 5)
            a3_out["sr_vs_rtn_export"] = boot_sr.to_dict()
            primary_p_labels.append("H3_exp_a3_sr")
            primary_p_vals.append(boot_sr.p_value)
        for arm_name, arm_stats in a3.get("arms_summary", {}).items():
            a3_rows.append(
                [
                    _tex_escape(str(arm_name)),
                    _fmt_num(arm_stats.get("forward_kl_vs_fp32"), ".4f"),
                    _fmt_num(arm_stats.get("survival_fraction"), ".3f"),
                    _fmt_num(arm_stats.get("curl_2form_proxy"), ".2e"),
                ]
            )
        summary["experiments"]["exp_a3"] = a3_out
    if not a3_rows:
        a3_rows = [["Pending GPU run", "--", "--", "--"]]
    tab_a3 = _build_booktabs_table(
        "Exp A3: Decoupling BF16 Advantage Curl ($W4.1$) from Weight-Export Sticking vs.\\ \\texttt{THM-H10} Keyed SR.",
        "tab:p6_a3_quant",
        ["Arm", "$D_{\\mathrm{KL}}(\\pi_{\\mathrm{FP32}} \\| \\pi)$", "Update Survival", "$\\widehat{\\Omega}(u,v)$"],
        a3_rows,
    )
    p_a3 = out_dir / "tab_a3_quant.tex"
    p_a3.write_text(tab_a3, encoding="utf-8")
    summary["generated_files"].append(str(p_a3))

    # --- Exp A4 / Stage 0b: Shrinkage & Budget Gates ---
    a4 = results_bundle.get("exp_a4") or results_bundle.get("stage0b")
    a4_rows: list[list[str]] = []
    if isinstance(a4, dict):
        a4_out: dict[str, Any] = {}
        if "ews_reward" in a4 and "zeng_reward" in a4:
            boot_a4 = bca_paired_bootstrap(a4["ews_reward"], a4["zeng_reward"], n_resamples=n_resamples, seed=seed + 6)
            a4_out["ews_vs_zeng"] = boot_a4.to_dict()
            primary_p_labels.append("H4_exp_a4_ews")
            primary_p_vals.append(boot_a4.p_value)
        for est_name, est_m in a4.get("estimators", {}).items():
            a4_rows.append(
                [
                    _tex_escape(str(est_name)),
                    _fmt_num(est_m.get("mse_ratio_vs_loo"), ".3f"),
                    _fmt_num(100.0 * float(est_m.get("sign_reversal_rate", 0.0)), ".1f") + "\\%",
                    _fmt_num(est_m.get("mean_cos_vs_oracle"), ".4f"),
                ]
            )
        summary["experiments"]["exp_a4"] = a4_out
    if not a4_rows:
        a4_rows = [["Pending Stage 0b / A4", "--", "--", "--"]]
    tab_a4 = _build_booktabs_table(
        "Stage 0b / Exp A4: Heterogeneous $60+4$ Outlier Gradient-MSE Ratios and Batch Sign-Reversal Rates.",
        "tab:p6_a4_gates",
        ["Estimator", "MSE / LOO", "Sign Rev.", "Mean $\\cos$"],
        a4_rows,
    )
    p_a4 = out_dir / "tab_a4_gates.tex"
    p_a4.write_text(tab_a4, encoding="utf-8")
    summary["generated_files"].append(str(p_a4))

    # Family-wise Holm-Bonferroni across all primary hypotheses present
    if primary_p_vals:
        hb = holm_bonferroni(primary_p_vals, alpha=0.05)
        summary["holm_bonferroni"] = {
            "hypotheses": primary_p_labels,
            **hb.to_dict(),
        }

    summary_path = out_dir / "p6_section7_summary.json"
    summary_path.write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    summary["generated_files"].append(str(summary_path))
    return summary


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Pre-registered statistical analysis & Paper P6 §7 LaTeX generator.")
    parser.add_argument("--results-json", type=Path, required=True, help="Input JSON bundle of raw experiment arrays.")
    parser.add_argument("--output-dir", type=Path, required=True, help="Directory for JSON summary and LaTeX tables.")
    parser.add_argument("--n-resamples", type=int, default=10000, help="BCa bootstrap / permutation resamples.")
    parser.add_argument("--seed", type=int, default=42, help="Deterministic RNG seed.")
    args = parser.parse_args(argv)

    bundle = json.loads(args.results_json.read_text(encoding="utf-8"))
    out = generate_p6_section7_artifacts(bundle, args.output_dir, n_resamples=args.n_resamples, seed=args.seed)
    print(f"Generated {len(out['generated_files'])} Paper P6 §7 artifacts in {args.output_dir}")
    if out["holm_bonferroni"] is not None:
        hb = out["holm_bonferroni"]
        for hyp, raw_p, adj_p, rej in zip(hb["hypotheses"], hb["raw_p_values"], hb["adjusted_p_values"], hb["rejected"]):
            print(f"  {hyp:18s} | raw_p={raw_p:.4f} | holm_adj_p={adj_p:.4f} | reject@0.05={rej}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
