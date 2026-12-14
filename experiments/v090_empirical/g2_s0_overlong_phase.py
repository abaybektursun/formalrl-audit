#!/usr/bin/env python3
"""Wave A Track G2-S0: Exact 2x2 Phase Diagram for OverlongSoftAmplification.

Tests whether the Lean-proved OverlongSoftAmplification distortion
(scale_rewards="none", L_cache=0 in ComparatorChallenges/OverlongSoftAmplification/Challenge.lean)
persists, amplifies, or attenuates under:
  - TRL's default scale_rewards="group" (divide by std(ddof=1) + 1e-4; plus ddof=0 check)
  - DAPO's piecewise-linear soft overlong ramp (L_cache = 0.25 * L_max)

CPU-only, deterministic seed=42, 200,000 independent groups per cell.
"""

from __future__ import annotations

import json
import math
import os
import platform
import time
from fractions import Fraction
from pathlib import Path
from typing import Any

# Respect single-node CPU thread budget before importing numpy/torch if unset.
for _env_k in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ.setdefault(_env_k, "3")

import numpy as np
import torch


SCRIPT_PATH = Path(__file__).resolve()
REPO_ROOT = SCRIPT_PATH.parents[2]
OUTPUT_JSON = (
    REPO_ROOT
    / "experiments"
    / "v090_empirical"
    / "results"
    / "wave_a"
    / "g2_s0_overlong_phase.json"
)

SEED = 42
N_GROUPS = 200_000
STD_EPS = 1e-4
POS_TOL = 1e-12

# Normalized length parameters for DAPO soft linear ramp (L_max = 1.0, L_cache = 0.25)
L_MAX = 1.0
L_CACHE_SOFT = 0.25
RAMP_START = L_MAX - L_CACHE_SOFT  # 0.75
LEN_MU_SUCCESS = 0.45
LEN_SD_SUCCESS = 0.15
LEN_MU_FAILURE = 0.75
LEN_SD_FAILURE = 0.20

REGIMES: dict[str, dict[str, Any]] = {
    "F3_GSM8K_step0": {
        "p_s": 79.0 / 128.0,
        "p_f": 32.0 / 128.0,
        "p_tr": 17.0 / 128.0,
        "p_s_frac": Fraction(79, 128),
        "p_f_frac": Fraction(32, 128),
        "p_tr_frac": Fraction(17, 128),
    },
    "MATH_hard": {
        "p_s": 0.25,
        "p_f": 0.45,
        "p_tr": 0.30,
        "p_s_frac": Fraction(1, 4),
        "p_f_frac": Fraction(9, 20),
        "p_tr_frac": Fraction(3, 10),
    },
    "DAPO_high_trunc": {
        "p_s": 0.35,
        "p_f": 0.25,
        "p_tr": 0.40,
        "p_s_frac": Fraction(7, 20),
        "p_f_frac": Fraction(1, 4),
        "p_tr_frac": Fraction(2, 5),
    },
}

GROUP_SIZES = [4, 8, 16]
PENALTY_STRENGTHS = [0.0, 0.5, 1.0, 2.0]
RAMP_MODES = ["hard_cutoff_Lcache0", "soft_linear_ramp_Lcache025"]
SCALE_MODES = ["none", "group"]
ARMS = [
    "keep_plus_sop",
    "keep_only",
    "unmasked_plus_sop",
    "drop_from_mean_plus_sop",
]


# =============================================================================
# 1. Exact Closed-Form & Multinomial Verification Against Challenge.lean
# =============================================================================

def lean_weight_keep(p_s: float, p_tr: float, c: float, cls: int) -> float:
    mean_keep = p_s - c * p_tr
    if cls == 2:
        return 0.0
    pay = 1.0 if cls == 0 else 0.0
    return pay - mean_keep


def lean_weight_drop(p_s: float, p_tr: float, cls: int) -> float:
    if cls == 2:
        return 0.0
    mean_drop = p_s / (1.0 - p_tr)
    pay = 1.0 if cls == 0 else 0.0
    return pay - mean_drop


def lean_drop_inv_count(G: int, p_tr: float) -> float:
    return (1.0 - (p_tr ** G)) / (G * (1.0 - p_tr))


def exact_multinomial_hard_cutoff(
    p_s: float,
    p_f: float,
    p_tr: float,
    G: int,
    c: float,
    scale_mode: str,
    ddof: int = 1,
    eps: float = STD_EPS,
) -> dict[str, dict[str, float]]:
    """Exact finite-G population expectation via multinomial state enumeration.

    Enumerates all (G+1)(G+2)/2 count triples (n_s, n_f, n_tr) summing to G.
    Exact for both scale_rewards="none" and scale_rewards="group" (ddof=1 or 0)
    when L_cache = 0 (hard cutoff).
    """
    assert scale_mode in ("none", "group")
    log_fact = [math.lgamma(k + 1) for k in range(G + 1)]
    log_ps = math.log(p_s)
    log_pf = math.log(p_f)
    log_ptr = math.log(p_tr)

    acc: dict[str, dict[str, float]] = {}
    for arm in ARMS:
        acc[arm] = {
            "sum_ws": 0.0,
            "sum_wf": 0.0,
            "sum_wtr": 0.0,
            "sum_w_net": 0.0,
            "sum_w_surv": 0.0,
            "p_groups_pos_fail": 0.0,
            "p_groups_has_fail": 0.0,
            "p_fail_pos": 0.0,
        }

    def eval_group_weights(n_s: int, n_f: int, n_tr: int, c_eff: float, is_drop: bool) -> tuple[float, float, float]:
        if is_drop:
            n_act = n_s + n_f
            if n_act <= 1:
                return 0.0, 0.0, 0.0
            mean_a = n_s / n_act
            ds = 1.0 - mean_a
            df = 0.0 - mean_a
            if scale_mode == "none":
                return ds, df, 0.0
            ss = n_s * (ds ** 2) + n_f * (df ** 2)
            denom_n = (n_act - 1) if ddof == 1 else n_act
            std_a = math.sqrt(ss / denom_n)
            inv = 1.0 / (std_a + eps)
            return ds * inv, df * inv, 0.0

        mean_r = (n_s * 1.0 + n_tr * (-c_eff)) / G
        ds = 1.0 - mean_r
        df = 0.0 - mean_r
        dtr = -c_eff - mean_r
        if scale_mode == "none":
            return ds, df, dtr
        ss = n_s * (ds ** 2) + n_f * (df ** 2) + n_tr * (dtr ** 2)
        denom_n = (G - 1) if ddof == 1 else G
        std_r = math.sqrt(ss / denom_n)
        inv = 1.0 / (std_r + eps)
        return ds * inv, df * inv, dtr * inv

    prob_total = 0.0
    for n_s in range(G + 1):
        for n_f in range(G - n_s + 1):
            n_tr = G - n_s - n_f
            log_prob = (
                log_fact[G]
                - log_fact[n_s]
                - log_fact[n_f]
                - log_fact[n_tr]
                + n_s * log_ps
                + n_f * log_pf
                + n_tr * log_ptr
            )
            prob = math.exp(log_prob)
            prob_total += prob

            ws_sop, wf_sop, wtr_sop = eval_group_weights(n_s, n_f, n_tr, c, is_drop=False)
            ws_c0, wf_c0, wtr_c0 = eval_group_weights(n_s, n_f, n_tr, 0.0, is_drop=False)
            ws_drp, wf_drp, wtr_drp = eval_group_weights(n_s, n_f, n_tr, c, is_drop=True)

            arm_tuples = {
                "keep_plus_sop": (ws_sop, wf_sop, 0.0),
                "keep_only": (ws_c0, wf_c0, 0.0),
                "unmasked_plus_sop": (ws_sop, wf_sop, wtr_sop),
                "drop_from_mean_plus_sop": (ws_drp, wf_drp, 0.0),
            }

            frac_s = n_s / G
            frac_f = n_f / G
            frac_tr = n_tr / G
            has_f = 1.0 if n_f > 0 else 0.0

            for arm, (ws, wf, wtr) in arm_tuples.items():
                d = acc[arm]
                d["sum_ws"] += prob * frac_s * ws
                d["sum_wf"] += prob * frac_f * wf
                d["sum_wtr"] += prob * frac_tr * wtr
                d["sum_w_net"] += prob * (frac_s * ws + frac_f * wf + frac_tr * wtr)
                d["sum_w_surv"] += prob * (frac_s * ws + frac_f * wf)
                d["p_groups_has_fail"] += prob * has_f
                if n_f > 0 and wf > POS_TOL:
                    d["p_groups_pos_fail"] += prob
                    d["p_fail_pos"] += prob * frac_f

    assert abs(prob_total - 1.0) < 1e-13, f"Multinomial probability sum drift: {prob_total}"

    out: dict[str, dict[str, float]] = {}
    keep_c0_net = acc["keep_only"]["sum_w_net"]
    keep_c0_surv = acc["keep_only"]["sum_w_surv"] / (1.0 - p_tr)

    for arm in ARMS:
        d = acc[arm]
        ew_s = d["sum_ws"] / p_s
        ew_f = d["sum_wf"] / p_f
        ew_tr = d["sum_wtr"] / p_tr
        ew_net = d["sum_w_net"]
        ew_surv = d["sum_w_surv"] / (1.0 - p_tr)
        out[arm] = {
            "E_w_given_success": ew_s,
            "E_w_given_failure": ew_f,
            "E_w_given_truncated": ew_tr,
            "E_w_net": ew_net,
            "E_w_surviving": ew_surv,
            "bdy_score": -ew_f + ew_tr,
            "failure_sign_flip": bool(ew_f > POS_TOL),
            "amp_ratio_vs_keep_c0": (
                abs(ew_net) / abs(keep_c0_net) if abs(keep_c0_net) > 1e-15 else None
            ),
            "amp_ratio_surviving_vs_keep_c0": (
                abs(ew_surv) / abs(keep_c0_surv) if abs(keep_c0_surv) > 1e-15 else None
            ),
            "frac_groups_pos_failure": d["p_groups_pos_fail"],
            "frac_groups_pos_failure_given_has_failure": (
                d["p_groups_pos_fail"] / d["p_groups_has_fail"]
                if d["p_groups_has_fail"] > 0
                else 0.0
            ),
            "frac_failures_positive": d["p_fail_pos"] / p_f,
        }
    return out


def verify_lean_theorems() -> dict[str, Any]:
    """Exact verification of Challenge.lean Theorems 1, 2, 3 against multinomial enumeration."""
    max_thm1_err = 0.0
    max_thm2_err = 0.0
    max_thm3_err = 0.0
    sign_flip_checks: dict[str, Any] = {}
    f3_witness_by_G: dict[str, Any] = {}

    # Exact rational F3 witness (Theorem 2(iii)): p_s=79/128, p_f=32/128, p_tr=17/128, c=1
    ps_f = Fraction(79, 128)
    pf_f = Fraction(32, 128)
    ptr_f = Fraction(17, 128)
    assert ps_f + pf_f + ptr_f == 1
    exact_f3_ratio = 1 + Fraction(1, 1) * (1 - ptr_f) / ps_f
    assert exact_f3_ratio == Fraction(190, 79), f"Expected 190/79, got {exact_f3_ratio}"
    assert Fraction(240, 100) < exact_f3_ratio
    assert Fraction(2405, 1000) < exact_f3_ratio < Fraction(2406, 1000)

    # Verify across G in {2, 4, 8, 16} for all 3 regimes
    for reg_name, reg in REGIMES.items():
        p_s, p_f, p_tr = reg["p_s"], reg["p_f"], reg["p_tr"]
        c_star = p_s / p_tr
        c_star_frac = reg["p_s_frac"] / reg["p_tr_frac"]
        reg_flip_checks = {}

        for G in [2, 4, 8, 16]:
            # Check standard c grid + exact sign-flip threshold c* and c* +/- 0.1
            for c_val in PENALTY_STRENGTHS + [c_star - 0.1, c_star, c_star + 0.1]:
                if c_val < 0:
                    continue
                ex = exact_multinomial_hard_cutoff(p_s, p_f, p_tr, G, c_val, scale_mode="none")
                kp = ex["keep_plus_sop"]
                un = ex["unmasked_plus_sop"]
                dr = ex["drop_from_mean_plus_sop"]

                # Theorem 1(i): condExpWeightKeep(a) = ((G-1)/G) * weightKeep(a)
                pred_s = ((G - 1) / G) * lean_weight_keep(p_s, p_tr, c_val, 0)
                pred_f = ((G - 1) / G) * lean_weight_keep(p_s, p_tr, c_val, 1)
                max_thm1_err = max(
                    max_thm1_err,
                    abs(kp["E_w_given_success"] - pred_s),
                    abs(kp["E_w_given_failure"] - pred_f),
                )

                # Theorem 1(iii): boundary scores
                pred_bdy_k = ((G - 1) / G) * (p_s - c_val * p_tr)
                pred_bdy_u = ((G - 1) / G) * (-c_val)
                max_thm1_err = max(
                    max_thm1_err,
                    abs(kp["bdy_score"] - pred_bdy_k),
                    abs(un["bdy_score"] - pred_bdy_u),
                )
                if 0.0 < c_val < c_star - 1e-12:
                    assert kp["bdy_score"] * un["bdy_score"] < 0.0

                # Theorem 2(i): expectedWeightKeep and ratio
                pred_net = ((G - 1) / G) * p_tr * (p_s + c_val * (1.0 - p_tr))
                pred_ratio = 1.0 + c_val * (1.0 - p_tr) / p_s
                max_thm2_err = max(
                    max_thm2_err,
                    abs(kp["E_w_net"] - pred_net),
                    abs(kp["amp_ratio_vs_keep_c0"] - pred_ratio),
                )

                # Theorem 3: DROP zero net bias, conditional formula, invariance to c
                e_G = lean_drop_inv_count(G, p_tr)
                pred_dr_s = (1.0 - e_G) * lean_weight_drop(p_s, p_tr, 0)
                pred_dr_f = (1.0 - e_G) * lean_weight_drop(p_s, p_tr, 1)
                max_thm3_err = max(
                    max_thm3_err,
                    abs(dr["E_w_net"]),
                    abs(dr["E_w_surviving"]),
                    abs(dr["E_w_given_success"] - pred_dr_s),
                    abs(dr["E_w_given_failure"] - pred_dr_f),
                )
                assert dr["E_w_given_success"] > 0.0
                assert dr["E_w_given_failure"] < 0.0

                # Theorem 3(iv): finite-G KEEP-minus-DROP shift identity
                pred_shift_f = (
                    ((G - 1) / G) * p_tr * (p_s / (1.0 - p_tr) + c_val)
                    + (e_G - 1.0 / G) * lean_weight_drop(p_s, p_tr, 1)
                )
                actual_shift_f = kp["E_w_given_failure"] - dr["E_w_given_failure"]
                max_thm3_err = max(max_thm3_err, abs(actual_shift_f - pred_shift_f))
                if G == 2 and c_val == 0.0:
                    assert abs(actual_shift_f) < 1e-15

                if reg_name == "F3_GSM8K_step0" and c_val == 1.0:
                    f3_witness_by_G[f"G={G}"] = {
                        "E_w_KEEP_c1": kp["E_w_net"],
                        "E_w_KEEP_c0": ex["keep_only"]["E_w_net"],
                        "amp_ratio_float": kp["amp_ratio_vs_keep_c0"],
                        "exact_190_over_79": float(exact_f3_ratio),
                        "abs_diff_from_190_over_79": abs(
                            kp["amp_ratio_vs_keep_c0"] - float(exact_f3_ratio)
                        ),
                        "E_w_DROP": dr["E_w_net"],
                    }

            # Verify exact threshold behavior at G=8 (representative; theorem is G-independent)
            if G == 8:
                ex_below = exact_multinomial_hard_cutoff(p_s, p_f, p_tr, G, c_star - 0.1, "none")
                ex_at = exact_multinomial_hard_cutoff(p_s, p_f, p_tr, G, c_star, "none")
                ex_above = exact_multinomial_hard_cutoff(p_s, p_f, p_tr, G, c_star + 0.1, "none")
                assert ex_below["keep_plus_sop"]["E_w_given_failure"] < 0.0
                assert abs(ex_at["keep_plus_sop"]["E_w_given_failure"]) < 1e-15
                assert ex_above["keep_plus_sop"]["E_w_given_failure"] > 0.0
                reg_flip_checks = {
                    "c_star_exact_fraction": f"{c_star_frac.numerator}/{c_star_frac.denominator}",
                    "c_star_float": c_star,
                    "G_tested": G,
                    "E_w_fail_at_c_star_minus_0p1": ex_below["keep_plus_sop"]["E_w_given_failure"],
                    "E_w_fail_at_c_star": ex_at["keep_plus_sop"]["E_w_given_failure"],
                    "E_w_fail_at_c_star_plus_0p1": ex_above["keep_plus_sop"]["E_w_given_failure"],
                    "c_1_exceeds_threshold": bool(1.0 > c_star),
                    "c_2_exceeds_threshold": bool(2.0 > c_star),
                }

        sign_flip_checks[reg_name] = reg_flip_checks

    verified = (
        max_thm1_err < 1e-14
        and max_thm2_err < 1e-14
        and max_thm3_err < 1e-14
    )
    assert verified, f"Lean verification failed: {max_thm1_err}, {max_thm2_err}, {max_thm3_err}"

    return {
        "verified": verified,
        "max_abs_err_theorem1_sign_flips": max_thm1_err,
        "max_abs_err_theorem2_amplification": max_thm2_err,
        "max_abs_err_theorem3_drop_restoration": max_thm3_err,
        "f3_step0_exact_rational_ratio": f"{exact_f3_ratio.numerator}/{exact_f3_ratio.denominator}",
        "f3_step0_exact_float_ratio": float(exact_f3_ratio),
        "f3_bounds_verified": {
            "gt_2p40": float(exact_f3_ratio) > 2.40,
            "gt_2p405": float(exact_f3_ratio) > 2.405,
            "lt_2p406": float(exact_f3_ratio) < 2.406,
        },
        "f3_witness_by_G": f3_witness_by_G,
        "failure_sign_flip_thresholds": sign_flip_checks,
    }


# =============================================================================
# 2. Vectorized TRL Advantage & Masking Engine + PyTorch Parity Assertions
# =============================================================================

def compute_advantages_full_group(
    rewards: np.ndarray,
    scale_mode: str,
    ddof: int = 1,
    eps: float = STD_EPS,
) -> np.ndarray:
    """Compute TRL full-group centered / std-normalized advantages on shape (N, G)."""
    mean_r = rewards.mean(axis=1, keepdims=True)
    centered = rewards - mean_r
    if scale_mode == "none":
        return centered
    if scale_mode == "group":
        std_r = rewards.std(axis=1, ddof=ddof, keepdims=True)
        return centered / (std_r + eps)
    raise ValueError(f"Unknown scale_mode: {scale_mode}")


def compute_advantages_drop_from_mean(
    rewards: np.ndarray,
    is_trunc: np.ndarray,
    scale_mode: str,
    ddof: int = 1,
    eps: float = STD_EPS,
) -> np.ndarray:
    """Exclude truncated rollouts from BOTH loss mask AND group mean/std.

    If <= 1 non-truncated rollout survives in a group, returns 0.0 advantage for all items.
    """
    active = ~is_trunc
    n_active = active.sum(axis=1, keepdims=True)
    valid = n_active >= 2
    n_safe = np.where(valid, n_active, 1)

    sum_act = np.where(active, rewards, 0.0).sum(axis=1, keepdims=True)
    mean_act = sum_act / n_safe
    diff = np.where(active & valid, rewards - mean_act, 0.0)

    if scale_mode == "none":
        return diff
    if scale_mode == "group":
        denom_n = np.where(valid, n_active - 1, 1) if ddof == 1 else n_safe
        var_act = (diff * diff).sum(axis=1, keepdims=True) / denom_n
        std_act = np.sqrt(var_act)
        return np.where(active & valid, diff / (std_act + eps), 0.0)
    raise ValueError(f"Unknown scale_mode: {scale_mode}")


def run_torch_parity_assertions() -> dict[str, float]:
    """Assert vectorized NumPy matches PyTorch torch.std(unbiased=True) and per-group loops."""
    rng = np.random.default_rng(12345)
    N_test, G_test = 256, 8
    rewards = rng.normal(0.0, 0.7, size=(N_test, G_test))
    is_trunc = rng.random(size=(N_test, G_test)) < 0.35
    # Force edge cases: 0 active, 1 active, identical rewards
    is_trunc[0, :] = True
    is_trunc[1, :] = True
    is_trunc[1, 3] = False
    rewards[2, :] = 0.0
    is_trunc[2, :] = False

    # 1. Full group parity vs torch.std(dim=-1, unbiased=True)
    adv_np = compute_advantages_full_group(rewards, "group", ddof=1, eps=STD_EPS)
    r_t = torch.tensor(rewards, dtype=torch.float64)
    adv_torch = ((r_t - r_t.mean(dim=-1, keepdim=True)) / (r_t.std(dim=-1, unbiased=True, keepdim=True) + STD_EPS)).numpy()
    max_diff_full_ddof1 = float(np.max(np.abs(adv_np - adv_torch)))

    # 2. Full group ddof=0 parity vs torch.std(dim=-1, unbiased=False)
    adv_np0 = compute_advantages_full_group(rewards, "group", ddof=0, eps=STD_EPS)
    adv_torch0 = ((r_t - r_t.mean(dim=-1, keepdim=True)) / (r_t.std(dim=-1, unbiased=False, keepdim=True) + STD_EPS)).numpy()
    max_diff_full_ddof0 = float(np.max(np.abs(adv_np0 - adv_torch0)))

    # 3. DROP-from-mean parity vs explicit per-group PyTorch loop
    drop_np = compute_advantages_drop_from_mean(rewards, is_trunc, "group", ddof=1, eps=STD_EPS)
    drop_ref = np.zeros_like(rewards)
    for i in range(N_test):
        idx = np.where(~is_trunc[i])[0]
        if idx.size >= 2:
            sub = torch.tensor(rewards[i, idx], dtype=torch.float64)
            drop_ref[i, idx] = ((sub - sub.mean()) / (sub.std(unbiased=True) + STD_EPS)).numpy()
    max_diff_drop_ddof1 = float(np.max(np.abs(drop_np - drop_ref)))
    max_drop_row_sum = float(np.max(np.abs(drop_np.sum(axis=1))))

    assert max_diff_full_ddof1 < 1e-13, max_diff_full_ddof1
    assert max_diff_full_ddof0 < 1e-13, max_diff_full_ddof0
    assert max_diff_drop_ddof1 < 1e-13, max_diff_drop_ddof1
    assert max_drop_row_sum < 1e-13, max_drop_row_sum

    return {
        "max_diff_full_group_ddof1_vs_torch": max_diff_full_ddof1,
        "max_diff_full_group_ddof0_vs_torch": max_diff_full_ddof0,
        "max_diff_drop_from_mean_ddof1_vs_torch_loop": max_diff_drop_ddof1,
        "max_abs_pointwise_group_sum_drop": max_drop_row_sum,
    }


# =============================================================================
# 3. Metric Extraction (Cluster-Robust SEs across N Independent Groups)
# =============================================================================

def cluster_ratio_mean_se(weights: np.ndarray, mask: np.ndarray) -> tuple[float, float]:
    """Mean E[w | mask] and exact cluster-robust SE across N independent groups."""
    s_k = np.where(mask, weights, 0.0).sum(axis=1)
    c_k = mask.sum(axis=1).astype(np.float64)
    total_c = float(c_k.sum())
    if total_c == 0.0:
        return 0.0, 0.0
    mu = float(s_k.sum()) / total_c
    resid = s_k - mu * c_k
    se = math.sqrt(float(np.dot(resid, resid))) / total_c
    return mu, se


def summarize_arm_metrics(
    w: np.ndarray,
    cls: np.ndarray,
    is_soft: bool,
    len_norm: np.ndarray | None,
) -> dict[str, Any]:
    """Compute all required metrics for a single (N, G) weight matrix."""
    N = w.shape[0]
    m_s = cls == 0
    m_f = cls == 1
    m_tr = cls == 2
    m_surv = ~m_tr

    ew_s, se_s = cluster_ratio_mean_se(w, m_s)
    ew_f, se_f = cluster_ratio_mean_se(w, m_f)
    ew_tr, se_tr = cluster_ratio_mean_se(w, m_tr)
    ew_surv, se_surv = cluster_ratio_mean_se(w, m_surv)

    # Net weight across all rollouts (exact Lean expectedWeightKeep / expectedWeightDrop)
    g_mean = w.mean(axis=1)
    ew_net = float(g_mean.mean())
    se_net = float(g_mean.std(ddof=1)) / math.sqrt(N)

    # Positive-advantage failure rates
    pos_fail_mask = m_f & (w > POS_TOL)
    group_has_pos_fail = pos_fail_mask.any(axis=1)
    group_has_fail = m_f.any(axis=1)
    frac_groups_pos_fail = float(group_has_pos_fail.mean())
    n_groups_with_fail = int(group_has_fail.sum())
    frac_groups_pos_fail_cond = (
        float(group_has_pos_fail.sum()) / n_groups_with_fail
        if n_groups_with_fail > 0
        else 0.0
    )
    total_f = int(m_f.sum())
    frac_fail_pos = float(pos_fail_mask.sum()) / total_f if total_f > 0 else 0.0

    res: dict[str, Any] = {
        "E_w_given_success": ew_s,
        "se_success": se_s,
        "E_w_given_failure": ew_f,
        "se_failure": se_f,
        "failure_sign_flip": bool(ew_f > POS_TOL),
        "E_w_given_truncated": ew_tr,
        "se_truncated": se_tr,
        "E_w_net": ew_net,
        "se_net": se_net,
        "E_w_surviving": ew_surv,
        "se_surviving": se_surv,
        "bdy_score": -ew_f + ew_tr,
        "frac_groups_pos_failure": frac_groups_pos_fail,
        "frac_groups_pos_failure_given_has_failure": frac_groups_pos_fail_cond,
        "frac_failures_positive": frac_fail_pos,
    }

    if is_soft and len_norm is not None:
        m_f_short = m_f & (len_norm <= RAMP_START)
        m_f_ramp = m_f & (len_norm > RAMP_START)
        ew_fs, se_fs = cluster_ratio_mean_se(w, m_f_short)
        ew_fr, se_fr = cluster_ratio_mean_se(w, m_f_ramp)
        n_fs = int(m_f_short.sum())
        frac_fs_pos = float((m_f_short & (w > POS_TOL)).sum()) / n_fs if n_fs > 0 else 0.0
        res["E_w_given_failure_short"] = ew_fs
        res["se_failure_short"] = se_fs
        res["failure_short_sign_flip"] = bool(ew_fs > POS_TOL)
        res["E_w_given_failure_ramp"] = ew_fr
        res["se_failure_ramp"] = se_fr
        res["frac_short_failures_positive"] = frac_fs_pos

    return res


def attach_amplification_ratios(arm_metrics: dict[str, dict[str, Any]]) -> None:
    """Attach |E[w_arm]| / |E[w_KEEP(c=0)]| ratios in-place."""
    base_net = abs(arm_metrics["keep_only"]["E_w_net"])
    base_surv = abs(arm_metrics["keep_only"]["E_w_surviving"])
    for arm, m in arm_metrics.items():
        m["amp_ratio_vs_keep_c0"] = (
            abs(m["E_w_net"]) / base_net if base_net > 1e-15 else None
        )
        m["amp_ratio_surviving_vs_keep_c0"] = (
            abs(m["E_w_surviving"]) / base_surv if base_surv > 1e-15 else None
        )


# =============================================================================
# 4. Main 2x2 Monte Carlo Phase Sweep
# =============================================================================

def run_phase_sweep() -> dict[str, Any]:
    t0 = time.perf_counter()

    # Unit & Lean verification first
    torch_parity = run_torch_parity_assertions()
    lean_verification = verify_lean_theorems()

    # Pre-spawn independent deterministic child streams per (ramp_mode, regime, G, c) cell
    cell_keys = [
        (ramp_mode, reg_name, G, c_val)
        for ramp_mode in RAMP_MODES
        for reg_name in REGIMES
        for G in GROUP_SIZES
        for c_val in PENALTY_STRENGTHS
    ]
    master_ss = np.random.SeedSequence(SEED)
    child_seeds = master_ss.spawn(len(cell_keys))

    phase_results: dict[str, Any] = {
        scale_mode: {
            ramp_mode: {
                reg_name: {f"G={G}": {} for G in GROUP_SIZES}
                for reg_name in REGIMES
            }
            for ramp_mode in RAMP_MODES
        }
        for scale_mode in SCALE_MODES
    }

    # Exact multinomial reference for hard_cutoff_Lcache0 (both none and group ddof=1)
    exact_hard_cutoff_ref: dict[str, Any] = {
        scale_mode: {
            reg_name: {f"G={G}": {} for G in GROUP_SIZES}
            for reg_name in REGIMES
        }
        for scale_mode in SCALE_MODES
    }

    # Track MC-vs-exact z-scores on hard_cutoff_Lcache0
    mc_vs_exact_checks = {
        "max_abs_diff_E_w_net": 0.0,
        "max_abs_diff_E_w_failure": 0.0,
        "max_z_score_E_w_net": 0.0,
        "max_z_score_E_w_failure": 0.0,
        "num_checked_arm_cells": 0,
    }

    # Track ddof=0 vs ddof=1 sensitivity across ALL 72 cells x 4 arms
    ddof0_cells: dict[str, Any] = {
        ramp_mode: {
            reg_name: {f"G={G}": {} for G in GROUP_SIZES}
            for reg_name in REGIMES
        }
        for ramp_mode in RAMP_MODES
    }
    ddof0_summary = {
        "max_abs_diff_E_w_net": 0.0,
        "max_abs_diff_E_w_failure": 0.0,
        "max_abs_diff_amp_ratio": 0.0,
        "max_abs_diff_frac_groups_pos_failure": 0.0,
        "total_arm_cells": 0,
        "failure_sign_flip_agreements": 0,
        "keep_plus_sop_amp_ratio_comparison_c1": [],
    }

    # Track soft-ramp empirical length/penalty diagnostics
    soft_ramp_diagnostics: dict[str, Any] = {}

    for cell_idx, (ramp_mode, reg_name, G, c_val) in enumerate(cell_keys):
        rng = np.random.default_rng(child_seeds[cell_idx])
        reg = REGIMES[reg_name]
        p_s, p_f, p_tr = reg["p_s"], reg["p_f"], reg["p_tr"]
        is_soft = ramp_mode == "soft_linear_ramp_Lcache025"

        # Draw N_GROUPS x G i.i.d. class labels: 0=success, 1=failure, 2=truncated
        u_cls = rng.random(size=(N_GROUPS, G))
        cls = np.empty((N_GROUPS, G), dtype=np.int8)
        cls[:] = 2
        cls[u_cls < p_s + p_f] = 1
        cls[u_cls < p_s] = 0
        is_trunc = cls == 2

        # Base binary rewards (for keep_only c=0)
        r_c0 = np.where(cls == 0, 1.0, 0.0)

        # SOP rewards
        len_norm: np.ndarray | None = None
        if not is_soft:
            r_sop = np.where(cls == 0, 1.0, np.where(cls == 2, -c_val, 0.0))
        else:
            len_norm = np.ones((N_GROUPS, G), dtype=np.float64)
            m_s = cls == 0
            m_f = cls == 1
            n_s_tot = int(m_s.sum())
            n_f_tot = int(m_f.sum())
            len_norm[m_s] = np.clip(
                rng.normal(LEN_MU_SUCCESS, LEN_SD_SUCCESS, size=n_s_tot), 0.0, 1.0
            )
            len_norm[m_f] = np.clip(
                rng.normal(LEN_MU_FAILURE, LEN_SD_FAILURE, size=n_f_tot), 0.0, 1.0
            )
            # Piecewise linear penalty: 0 for u <= 0.75, -c*(u - 0.75)/0.25 for u in (0.75, 1.0]
            ramp_frac = np.maximum(0.0, (len_norm - RAMP_START) / L_CACHE_SOFT)
            penalty = -c_val * ramp_frac
            r_sop = np.where(cls == 0, 1.0, 0.0) + penalty

            if G == 8 and c_val == 1.0 and reg_name not in soft_ramp_diagnostics:
                soft_ramp_diagnostics[reg_name] = {
                    "G_ref": G,
                    "c_ref": c_val,
                    "frac_success_in_ramp": float((len_norm[m_s] > RAMP_START).mean()),
                    "frac_failure_in_ramp": float((len_norm[m_f] > RAMP_START).mean()),
                    "mean_len_success": float(len_norm[m_s].mean()),
                    "mean_len_failure": float(len_norm[m_f].mean()),
                    "mean_penalty_success_at_c1": float(penalty[m_s].mean()),
                    "mean_penalty_failure_at_c1": float(penalty[m_f].mean()),
                    "mean_penalty_trunc_at_c1": float(penalty[is_trunc].mean()),
                }

        c_key = f"c={c_val:.1f}"
        g_key = f"G={G}"

        # Evaluate scale_rewards in {"none", "group"} (ddof=1)
        for scale_mode in SCALE_MODES:
            adv_sop = compute_advantages_full_group(r_sop, scale_mode, ddof=1)
            adv_c0 = compute_advantages_full_group(r_c0, scale_mode, ddof=1)
            w_drop = compute_advantages_drop_from_mean(r_sop, is_trunc, scale_mode, ddof=1)

            w_keep_sop = np.where(is_trunc, 0.0, adv_sop)
            w_keep_only = np.where(is_trunc, 0.0, adv_c0)
            w_unmasked = adv_sop

            arm_weights = {
                "keep_plus_sop": w_keep_sop,
                "keep_only": w_keep_only,
                "unmasked_plus_sop": w_unmasked,
                "drop_from_mean_plus_sop": w_drop,
            }
            arm_metrics = {
                arm: summarize_arm_metrics(w_arr, cls, is_soft, len_norm)
                for arm, w_arr in arm_weights.items()
            }
            attach_amplification_ratios(arm_metrics)
            phase_results[scale_mode][ramp_mode][reg_name][g_key][c_key] = arm_metrics

            # Cross-check hard_cutoff_Lcache0 against exact multinomial!
            if not is_soft:
                ex = exact_multinomial_hard_cutoff(p_s, p_f, p_tr, G, c_val, scale_mode, ddof=1)
                exact_hard_cutoff_ref[scale_mode][reg_name][g_key][c_key] = ex
                for arm in ARMS:
                    m_mc = arm_metrics[arm]
                    m_ex = ex[arm]
                    d_net = abs(m_mc["E_w_net"] - m_ex["E_w_net"])
                    d_fail = abs(m_mc["E_w_given_failure"] - m_ex["E_w_given_failure"])
                    mc_vs_exact_checks["max_abs_diff_E_w_net"] = max(
                        mc_vs_exact_checks["max_abs_diff_E_w_net"], d_net
                    )
                    mc_vs_exact_checks["max_abs_diff_E_w_failure"] = max(
                        mc_vs_exact_checks["max_abs_diff_E_w_failure"], d_fail
                    )
                    if m_mc["se_net"] > 1e-12:
                        mc_vs_exact_checks["max_z_score_E_w_net"] = max(
                            mc_vs_exact_checks["max_z_score_E_w_net"], d_net / m_mc["se_net"]
                        )
                    if m_mc["se_failure"] > 1e-12:
                        mc_vs_exact_checks["max_z_score_E_w_failure"] = max(
                            mc_vs_exact_checks["max_z_score_E_w_failure"],
                            d_fail / m_mc["se_failure"],
                        )
                    mc_vs_exact_checks["num_checked_arm_cells"] += 1

        # Evaluate ddof=0 sensitivity on the exact same draws for scale_rewards="group"
        adv_sop_0 = compute_advantages_full_group(r_sop, "group", ddof=0)
        adv_c0_0 = compute_advantages_full_group(r_c0, "group", ddof=0)
        w_drop_0 = compute_advantages_drop_from_mean(r_sop, is_trunc, "group", ddof=0)
        arm_weights_0 = {
            "keep_plus_sop": np.where(is_trunc, 0.0, adv_sop_0),
            "keep_only": np.where(is_trunc, 0.0, adv_c0_0),
            "unmasked_plus_sop": adv_sop_0,
            "drop_from_mean_plus_sop": w_drop_0,
        }
        arm_metrics_0 = {
            arm: summarize_arm_metrics(w_arr, cls, is_soft, len_norm)
            for arm, w_arr in arm_weights_0.items()
        }
        attach_amplification_ratios(arm_metrics_0)
        ddof0_cells[ramp_mode][reg_name][g_key][c_key] = arm_metrics_0

        ref_ddof1 = phase_results["group"][ramp_mode][reg_name][g_key][c_key]
        for arm in ARMS:
            m1 = ref_ddof1[arm]
            m0 = arm_metrics_0[arm]
            ddof0_summary["total_arm_cells"] += 1
            if m1["failure_sign_flip"] == m0["failure_sign_flip"]:
                ddof0_summary["failure_sign_flip_agreements"] += 1
            ddof0_summary["max_abs_diff_E_w_net"] = max(
                ddof0_summary["max_abs_diff_E_w_net"], abs(m1["E_w_net"] - m0["E_w_net"])
            )
            ddof0_summary["max_abs_diff_E_w_failure"] = max(
                ddof0_summary["max_abs_diff_E_w_failure"],
                abs(m1["E_w_given_failure"] - m0["E_w_given_failure"]),
            )
            ddof0_summary["max_abs_diff_frac_groups_pos_failure"] = max(
                ddof0_summary["max_abs_diff_frac_groups_pos_failure"],
                abs(m1["frac_groups_pos_failure"] - m0["frac_groups_pos_failure"]),
            )
            if m1["amp_ratio_vs_keep_c0"] is not None and m0["amp_ratio_vs_keep_c0"] is not None:
                ddof0_summary["max_abs_diff_amp_ratio"] = max(
                    ddof0_summary["max_abs_diff_amp_ratio"],
                    abs(m1["amp_ratio_vs_keep_c0"] - m0["amp_ratio_vs_keep_c0"]),
                )
        if c_val == 1.0:
            ddof0_summary["keep_plus_sop_amp_ratio_comparison_c1"].append(
                {
                    "ramp_mode": ramp_mode,
                    "regime": reg_name,
                    "G": G,
                    "ddof1_amp_ratio": ref_ddof1["keep_plus_sop"]["amp_ratio_vs_keep_c0"],
                    "ddof0_amp_ratio": arm_metrics_0["keep_plus_sop"]["amp_ratio_vs_keep_c0"],
                    "ddof1_E_w_net": ref_ddof1["keep_plus_sop"]["E_w_net"],
                    "ddof0_E_w_net": arm_metrics_0["keep_plus_sop"]["E_w_net"],
                    "ddof1_E_w_failure": ref_ddof1["keep_plus_sop"]["E_w_given_failure"],
                    "ddof0_E_w_failure": arm_metrics_0["keep_plus_sop"]["E_w_given_failure"],
                }
            )

    # =========================================================================
    # 5. Build 2x2 Quadrant Summary Table (at c=1.0 and c=2.0, G=8 + G-range)
    # =========================================================================
    quadrant_summary_c1: dict[str, Any] = {}
    quadrant_summary_c2: dict[str, Any] = {}
    for scale_mode in SCALE_MODES:
        for ramp_mode in RAMP_MODES:
            q_key = f"scale={scale_mode}__ramp={ramp_mode}"
            quadrant_summary_c1[q_key] = {}
            quadrant_summary_c2[q_key] = {}
            for reg_name in REGIMES:
                quadrant_summary_c1[q_key][reg_name] = {}
                quadrant_summary_c2[q_key][reg_name] = {}
                for G in GROUP_SIZES:
                    g_key = f"G={G}"
                    c1_cell = phase_results[scale_mode][ramp_mode][reg_name][g_key]["c=1.0"]
                    c2_cell = phase_results[scale_mode][ramp_mode][reg_name][g_key]["c=2.0"]
                    for target, cell in ((quadrant_summary_c1[q_key][reg_name], c1_cell), (quadrant_summary_c2[q_key][reg_name], c2_cell)):
                        kp = cell["keep_plus_sop"]
                        ko = cell["keep_only"]
                        un = cell["unmasked_plus_sop"]
                        dr = cell["drop_from_mean_plus_sop"]
                        entry = {
                            "keep_sop_E_w_success": kp["E_w_given_success"],
                            "keep_sop_E_w_failure": kp["E_w_given_failure"],
                            "keep_sop_failure_sign_flip": kp["failure_sign_flip"],
                            "keep_sop_E_w_net": kp["E_w_net"],
                            "keep_sop_E_w_surviving": kp["E_w_surviving"],
                            "keep_sop_amp_ratio": kp["amp_ratio_vs_keep_c0"],
                            "keep_sop_frac_groups_pos_fail": kp["frac_groups_pos_failure"],
                            "keep_only_E_w_net": ko["E_w_net"],
                            "keep_only_E_w_failure": ko["E_w_given_failure"],
                            "keep_only_frac_groups_pos_fail": ko["frac_groups_pos_failure"],
                            "drop_sop_E_w_net": dr["E_w_net"],
                            "drop_sop_E_w_failure": dr["E_w_given_failure"],
                            "drop_sop_frac_groups_pos_fail": dr["frac_groups_pos_failure"],
                            "unmasked_sop_E_w_net": un["E_w_net"],
                            "unmasked_sop_E_w_failure": un["E_w_given_failure"],
                            "unmasked_sop_E_w_trunc": un["E_w_given_truncated"],
                            "keep_sop_bdy_score": kp["bdy_score"],
                            "unmasked_sop_bdy_score": un["bdy_score"],
                        }
                        if "E_w_given_failure_short" in kp:
                            entry["keep_sop_E_w_failure_short"] = kp["E_w_given_failure_short"]
                            entry["keep_sop_failure_short_sign_flip"] = kp["failure_short_sign_flip"]
                            entry["drop_sop_E_w_failure_short"] = dr["E_w_given_failure_short"]
                        target[g_key] = entry

    # =========================================================================
    # 6. Pre-Registered Kill Gate Verdict (TRL Default: group + L_cache=0.25)
    # =========================================================================
    trl_def = phase_results["group"]["soft_linear_ramp_Lcache025"]

    # Gate 1: Lean exact verification + MC-vs-exact calibration
    gate1_pass = bool(
        lean_verification["verified"]
        and mc_vs_exact_checks["max_z_score_E_w_net"] < 5.0
        and mc_vs_exact_checks["max_z_score_E_w_failure"] < 5.0
    )

    # Gate 2: Net positive surviving drift persists in TRL default (c=1.0, all 9 regime x G cells)
    c1_net_drifts = []
    c1_amp_ratios = []
    c1_drop_max_abs_net = 0.0
    c1_unmasked_max_abs_net = 0.0
    for reg_name in REGIMES:
        for G in GROUP_SIZES:
            cell = trl_def[reg_name][f"G={G}"]["c=1.0"]
            c1_net_drifts.append(cell["keep_plus_sop"]["E_w_net"])
            c1_amp_ratios.append(cell["keep_plus_sop"]["amp_ratio_vs_keep_c0"])
            c1_drop_max_abs_net = max(
                c1_drop_max_abs_net, abs(cell["drop_from_mean_plus_sop"]["E_w_net"])
            )
            c1_unmasked_max_abs_net = max(
                c1_unmasked_max_abs_net, abs(cell["unmasked_plus_sop"]["E_w_net"])
            )
    gate2_net_drift_pass = bool(
        min(c1_net_drifts) > 0.05
        and c1_drop_max_abs_net < 1e-12
        and c1_unmasked_max_abs_net < 1e-12
    )
    gate2b_amplification_pass = bool(min(c1_amp_ratios) > 1.20)

    # Gate 3: Failure sign-flip & positive-failure group injection in high-trunc regimes
    ht_regimes = ["MATH_hard", "DAPO_high_trunc"]
    c1_ht_pos_fail_rates = []
    c1_ht_pos_fail_excess_vs_drop = []
    c1_ht_ew_fail_overall = []
    c1_ht_ew_fail_short = []
    c2_ht_ew_fail_overall = []
    c2_ht_pos_fail_rates = []
    for reg_name in ht_regimes:
        for G in GROUP_SIZES:
            c1 = trl_def[reg_name][f"G={G}"]["c=1.0"]
            c2 = trl_def[reg_name][f"G={G}"]["c=2.0"]
            c1_ht_pos_fail_rates.append(c1["keep_plus_sop"]["frac_groups_pos_failure"])
            c1_ht_pos_fail_excess_vs_drop.append(
                c1["keep_plus_sop"]["frac_groups_pos_failure"]
                - c1["drop_from_mean_plus_sop"]["frac_groups_pos_failure"]
            )
            c1_ht_ew_fail_overall.append(c1["keep_plus_sop"]["E_w_given_failure"])
            c1_ht_ew_fail_short.append(c1["keep_plus_sop"]["E_w_given_failure_short"])
            c2_ht_ew_fail_overall.append(c2["keep_plus_sop"]["E_w_given_failure"])
            c2_ht_pos_fail_rates.append(c2["keep_plus_sop"]["frac_groups_pos_failure"])

    gate3_pos_fail_injection_pass = bool(
        min(c1_ht_pos_fail_rates) > 0.25
        and min(c1_ht_pos_fail_excess_vs_drop) >= 0.10
        and min(c1_ht_ew_fail_short) > 0.0
    )
    gate3_c1_overall_fail_flip_all_ht = bool(min(c1_ht_ew_fail_overall) > 0.0)
    gate3_c2_overall_fail_flip_all_ht = bool(min(c2_ht_ew_fail_overall) > 0.0)
    gate3_pass = bool(gate3_pos_fail_injection_pass and gate3_c2_overall_fail_flip_all_ht)

    # Gate 4: ddof=0 vs ddof=1 insensitivity
    ddof_agree_rate = (
        ddof0_summary["failure_sign_flip_agreements"] / ddof0_summary["total_arm_cells"]
    )
    gate4_ddof_pass = bool(
        ddof0_summary["max_abs_diff_frac_groups_pos_failure"] < 1e-12
        and ddof_agree_rate >= 0.95
    )

    kill_gate_pass = bool(
        gate1_pass
        and gate2_net_drift_pass
        and gate2b_amplification_pass
        and gate3_pass
        and gate4_ddof_pass
    )

    # Representative G=8 numbers for cold verdict summary
    f3_g8_c1 = trl_def["F3_GSM8K_step0"]["G=8"]["c=1.0"]
    mh_g8_c1 = trl_def["MATH_hard"]["G=8"]["c=1.0"]
    mh_g8_c2 = trl_def["MATH_hard"]["G=8"]["c=2.0"]
    dp_g8_c1 = trl_def["DAPO_high_trunc"]["G=8"]["c=1.0"]
    dp_g8_c2 = trl_def["DAPO_high_trunc"]["G=8"]["c=2.0"]

    verdict_summary = (
        f"KILL GATE {'PASS' if kill_gate_pass else 'FAIL'} "
        f"(sub-gates: lean={gate1_pass}, net_drift={gate2_net_drift_pass}, "
        f"sop_amp={gate2b_amplification_pass}, fail_sign_flip_injection={gate3_pass} "
        f"[c=1 overall_fail_flip_all_ht={gate3_c1_overall_fail_flip_all_ht}, "
        f"c=2 overall_fail_flip_all_ht={gate3_c2_overall_fail_flip_all_ht}], "
        f"ddof0_insensitive={gate4_ddof_pass}). "
        f"Under TRL default scale_rewards='group' (ddof=1, std+1e-4) + DAPO soft ramp L_cache=0.25*L_max at G=8, c=1.0: "
        f"KEEP+SOP injects net positive drift E[w_net]=+{f3_g8_c1['keep_plus_sop']['E_w_net']:.4f} "
        f"(F3, amp={f3_g8_c1['keep_plus_sop']['amp_ratio_vs_keep_c0']:.3f}x vs KEEP c=0), "
        f"+{mh_g8_c1['keep_plus_sop']['E_w_net']:.4f} (MATH_hard, amp={mh_g8_c1['keep_plus_sop']['amp_ratio_vs_keep_c0']:.3f}x), "
        f"+{dp_g8_c1['keep_plus_sop']['E_w_net']:.4f} (DAPO_high_trunc, amp={dp_g8_c1['keep_plus_sop']['amp_ratio_vs_keep_c0']:.3f}x), "
        f"vs exact 0.0000 for DROP+SOP and unmasked+SOP (max |E[w_net]| <= {max(c1_drop_max_abs_net, c1_unmasked_max_abs_net):.2e}). "
        f"Surviving failure expected weights E[w|fail] at G=8, c=1.0: "
        f"MATH_hard={mh_g8_c1['keep_plus_sop']['E_w_given_failure']:+.4f} "
        f"(short-fail={mh_g8_c1['keep_plus_sop']['E_w_given_failure_short']:+.4f}, "
        f"pos-fail groups={100*mh_g8_c1['keep_plus_sop']['frac_groups_pos_failure']:.2f}% vs "
        f"DROP={100*mh_g8_c1['drop_from_mean_plus_sop']['frac_groups_pos_failure']:.2f}%, "
        f"KEEP(c=0)={100*mh_g8_c1['keep_only']['frac_groups_pos_failure']:.2f}%); "
        f"DAPO_high_trunc={dp_g8_c1['keep_plus_sop']['E_w_given_failure']:+.4f} "
        f"(short-fail={dp_g8_c1['keep_plus_sop']['E_w_given_failure_short']:+.4f}, "
        f"pos-fail groups={100*dp_g8_c1['keep_plus_sop']['frac_groups_pos_failure']:.2f}% vs "
        f"DROP={100*dp_g8_c1['drop_from_mean_plus_sop']['frac_groups_pos_failure']:.2f}%, "
        f"KEEP(c=0)={100*dp_g8_c1['keep_only']['frac_groups_pos_failure']:.2f}%). "
        f"At G=8, c=2.0: MATH_hard E[w|fail]={mh_g8_c2['keep_plus_sop']['E_w_given_failure']:+.4f} "
        f"(pos-fail groups={100*mh_g8_c2['keep_plus_sop']['frac_groups_pos_failure']:.2f}%), "
        f"DAPO_high_trunc E[w|fail]={dp_g8_c2['keep_plus_sop']['E_w_given_failure']:+.4f} "
        f"(pos-fail groups={100*dp_g8_c2['keep_plus_sop']['frac_groups_pos_failure']:.2f}%). "
        f"ddof=0 vs ddof=1 sign-flip agreement={ddof0_summary['failure_sign_flip_agreements']}/{ddof0_summary['total_arm_cells']} "
        f"({100*ddof_agree_rate:.2f}%), max |diff frac_groups_pos_failure|={ddof0_summary['max_abs_diff_frac_groups_pos_failure']:.2e}."
    )

    elapsed_s = time.perf_counter() - t0

    receipt: dict[str, Any] = {
        "track": "G2-S0",
        "theorem_family": "OverlongSoftAmplification",
        "lean_source": "lean/ComparatorChallenges/OverlongSoftAmplification/Challenge.lean",
        "kill_gate_pass": kill_gate_pass,
        "verdict_summary": verdict_summary,
        "kill_gate_verdict": {
            "definition": (
                "kill_gate_pass=True iff OverlongSoftAmplification distortion persists under "
                "TRL default scale_rewards='group' (ddof=1, std+1e-4) + DAPO soft linear ramp "
                "L_cache=0.25*L_max across all 5 pre-registered sub-gates: "
                "(1) Lean exact verification + MC calibration, "
                "(2a) net positive drift E[w_net]>0.05 across all 9 (regime,G) cells at c=1.0 vs 0 for DROP/unmasked, "
                "(2b) SOP amplification ratio >1.20x over KEEP(c=0) across all 9 cells at c=1.0, "
                "(3) high-truncation surviving-failure positive injection (>25% groups, >=+10pp over DROP, "
                "short-failure E[w|fail_short]>0 at c=1.0) and overall E[w|fail]>0 at c=2.0, "
                "(4) ddof=0 vs ddof=1 insensitivity (>=95% sign-flip agreement, exact pos-fail group match)."
            ),
            "sub_gates": {
                "gate1_lean_and_mc_calibration": {
                    "pass": gate1_pass,
                    "lean_verified": lean_verification["verified"],
                    "mc_vs_exact_max_z_net": mc_vs_exact_checks["max_z_score_E_w_net"],
                    "mc_vs_exact_max_z_failure": mc_vs_exact_checks["max_z_score_E_w_failure"],
                },
                "gate2a_trl_default_net_positive_drift_c1": {
                    "pass": gate2_net_drift_pass,
                    "threshold": "min E[w_net(KEEP+SOP)] > 0.05 and max |E[w_net(DROP/unmasked)]| < 1e-12",
                    "min_keep_sop_E_w_net_across_9_cells": min(c1_net_drifts),
                    "max_keep_sop_E_w_net_across_9_cells": max(c1_net_drifts),
                    "max_abs_drop_E_w_net": c1_drop_max_abs_net,
                    "max_abs_unmasked_E_w_net": c1_unmasked_max_abs_net,
                },
                "gate2b_trl_default_sop_amplification_c1": {
                    "pass": gate2b_amplification_pass,
                    "threshold": "min amp_ratio_vs_keep_c0 > 1.20 across all 9 (regime,G) cells at c=1.0",
                    "min_amp_ratio_c1": min(c1_amp_ratios),
                    "max_amp_ratio_c1": max(c1_amp_ratios),
                },
                "gate3_trl_default_failure_sign_flip_and_pos_injection": {
                    "pass": gate3_pass,
                    "pass_c1_pos_fail_injection_and_short_flip": gate3_pos_fail_injection_pass,
                    "c1_overall_E_w_fail_positive_all_ht_cells": gate3_c1_overall_fail_flip_all_ht,
                    "c2_overall_E_w_fail_positive_all_ht_cells": gate3_c2_overall_fail_flip_all_ht,
                    "min_c1_ht_frac_groups_pos_fail": min(c1_ht_pos_fail_rates),
                    "max_c1_ht_frac_groups_pos_fail": max(c1_ht_pos_fail_rates),
                    "min_c1_ht_excess_pos_fail_vs_drop": min(c1_ht_pos_fail_excess_vs_drop),
                    "min_c1_ht_E_w_failure_overall": min(c1_ht_ew_fail_overall),
                    "max_c1_ht_E_w_failure_overall": max(c1_ht_ew_fail_overall),
                    "min_c1_ht_E_w_failure_short": min(c1_ht_ew_fail_short),
                    "min_c2_ht_E_w_failure_overall": min(c2_ht_ew_fail_overall),
                    "max_c2_ht_E_w_failure_overall": max(c2_ht_ew_fail_overall),
                    "min_c2_ht_frac_groups_pos_fail": min(c2_ht_pos_fail_rates),
                },
                "gate4_ddof0_insensitivity": {
                    "pass": gate4_ddof_pass,
                    "sign_flip_agreement_rate": ddof_agree_rate,
                    "sign_flip_agreements": ddof0_summary["failure_sign_flip_agreements"],
                    "total_arm_cells": ddof0_summary["total_arm_cells"],
                    "max_abs_diff_frac_groups_pos_failure": ddof0_summary[
                        "max_abs_diff_frac_groups_pos_failure"
                    ],
                    "max_abs_diff_E_w_net": ddof0_summary["max_abs_diff_E_w_net"],
                    "max_abs_diff_E_w_failure": ddof0_summary["max_abs_diff_E_w_failure"],
                    "max_abs_diff_amp_ratio": ddof0_summary["max_abs_diff_amp_ratio"],
                },
            },
        },
        "metadata": {
            "seed": SEED,
            "n_groups_per_cell": N_GROUPS,
            "std_eps": STD_EPS,
            "pos_tol": POS_TOL,
            "soft_ramp_model": {
                "L_max": L_MAX,
                "L_cache": L_CACHE_SOFT,
                "ramp_start": RAMP_START,
                "success_len_dist": f"clip(N({LEN_MU_SUCCESS}, {LEN_SD_SUCCESS}), 0, 1)",
                "failure_len_dist": f"clip(N({LEN_MU_FAILURE}, {LEN_SD_FAILURE}), 0, 1)",
                "truncated_len": 1.0,
                "penalty_formula": "-c * max(0, (L - 0.75*L_max) / (0.25*L_max))",
            },
            "regimes": {
                k: {"p_s": v["p_s"], "p_f": v["p_f"], "p_tr": v["p_tr"]}
                for k, v in REGIMES.items()
            },
            "group_sizes": GROUP_SIZES,
            "penalty_strengths": PENALTY_STRENGTHS,
            "ramp_modes": RAMP_MODES,
            "scale_modes": SCALE_MODES,
            "arms": ARMS,
            "env": {
                "python": platform.python_version(),
                "numpy": np.__version__,
                "torch": torch.__version__,
                "OMP_NUM_THREADS": os.environ.get("OMP_NUM_THREADS"),
                "MKL_NUM_THREADS": os.environ.get("MKL_NUM_THREADS"),
                "OPENBLAS_NUM_THREADS": os.environ.get("OPENBLAS_NUM_THREADS"),
            },
            "runtime_seconds": elapsed_s,
        },
        "torch_parity_assertions": torch_parity,
        "lean_exact_verification": lean_verification,
        "mc_vs_exact_hard_cutoff_checks": mc_vs_exact_checks,
        "soft_ramp_empirical_diagnostics": soft_ramp_diagnostics,
        "quadrant_summary_c1": quadrant_summary_c1,
        "quadrant_summary_c2": quadrant_summary_c2,
        "ddof0_sensitivity_summary": ddof0_summary,
        "phase_diagram_mc": phase_results,
        "exact_multinomial_hard_cutoff": exact_hard_cutoff_ref,
        "phase_diagram_mc_group_ddof0": ddof0_cells,
    }
    return receipt


def main() -> None:
    receipt = run_phase_sweep()
    OUTPUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    with OUTPUT_JSON.open("w", encoding="utf-8") as f:
        json.dump(receipt, f, indent=2)
    print(f"Wrote receipt: {OUTPUT_JSON} ({OUTPUT_JSON.stat().st_size:,} bytes)")
    print(f"Runtime: {receipt['metadata']['runtime_seconds']:.2f}s")
    print(f"kill_gate_pass: {receipt['kill_gate_pass']}")
    print(receipt["verdict_summary"])


if __name__ == "__main__":
    main()
