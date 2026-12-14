#!/usr/bin/env python3
"""v1.0.0 Track G3-S2: Confound-Free 6-Arm Heterogeneous-Prompt Real MATH RLVR Benchmark
on Dual-LoRA `Qwen/Qwen2.5-3B-Instruct`.

Confound-free heterogeneous MATH L1-5 RLVR comparison of
critic-using `U-Stein RL v2` directly against FAITHFUL critic-free `Zeng (arXiv:2511.03710)`,
FAITHFUL critic-free `EBPO (arXiv:2602.05165)`, and plain critic-free `mc_100` (GRPO/MC) on
REAL heterogeneous `MATH` prompts spanning ALL 5 difficulty levels (Levels 1-5):

  - Train pool : `DigitalLearningGmbH/MATH-lighteval:train` Levels 1-5, strictly deduplicated
                 against ALL 500 `HuggingFaceH4/MATH-500:test` problems and internally
                 deduplicated by normalized problem text.
  - Strictly disjoint prompt splits (verified by explicit assertion, 0 overlap):
      * Warm-start train : `train_recs[0:48]`   (48 prompts = 6 x 8)
      * Warm-start val   : `train_recs[48:64]`  (16 prompts = 2 x 8)
      * RL training      : `train_recs[64:]`    (160 prompts = 20 steps x 8 prompts/step)
  - Held-out eval : `HuggingFaceH4/MATH-500:test` stratified across Levels 1-5 (`n_eval = 256`
                    greedy), saving per-item `0/1` correctness flags at steps `0, 10, 20` for
                    exact two-sided paired McNemar p-values + 95% paired bootstrap CIs across
                    all pairwise arm comparisons.

6 Confound-Free Arms (matched `beta_kl=0.01`, `G=8`, `8` prompts/step = `64` rollouts/step,
`L_max=512`, `20` steps = `1,280` rollouts/arm, `lr_actor=1e-5`, `lr_critic=5e-5`, Dual-LoRA
`r=16`, `alpha=32`, `mu=4`, clip `(0.20, 0.28)`, decoupled MC critic target `lam_v=1.0`):
  1. `gae_095`                     : Standard actor-critic PPO with `GAE(lam=0.95)`, warm-started
                                     dedicated LoRA critic (`lam_v=1.0`).
  2. `mc_100`                      : Plain critic-free GRPO/MC (`A_{q,i} = R_{q,i} - bar_r_q`).
                                     Critic adapters & value head are DETACHED from GPU and NO
                                     critic optimizer is created (0 critic compute, 0 critic VRAM).
  3. `zeng2025_criticfree_js`      : Faithful critic-free James-Stein prompt-group baseline
                                     (`arXiv:2511.03710`): NO critic; shrinks each prompt mean
                                     `bar_r_q` toward batch grand mean `mu_glob` via
                                     `w_JS = clip(1 - (Q - 3) * mean(s_q^2 / G) / sum((bar_r_q - mu_glob)^2), 0, 1)`,
                                     `b_q = (1 - w_JS) * mu_glob + w_JS * bar_r_q`,
                                     `A_{q,i} = R_{q,i} - b_q`.
  4. `ebpo2026_criticfree_welford` : Faithful critic-free Empirical-Bayes Welford baseline
                                     (`arXiv:2602.05165`): NO critic; maintains cross-step decayed
                                     parallel Welford global prior `(mu_glob, tau2_glob, mean_v_glob)`
                                     with explicit unbiased between-prompt variance
                                     `tau2_between = max(0, tau2_glob - mean_v_glob)` and precision
                                     shrinkage `S_q = s_q^2 / (G * tau2_between + s_q^2)`,
                                     `b_q = (1 - S_q) * bar_r_q + S_q * mu_glob`,
                                     `A_{q,i} = R_{q,i} - b_q`.
  5. `ustein_v2_insample`          : Warm-started critic + U-Stein RL v2 damped AdamW `P^{-2}`
                                     2-stratum (`early [0, 0.15T)` / `late [0.15T, T)`) controller
                                     blending `A_MC (lam=1.0)` <-> `A_GAE (lam=0.95)` (zero
                                     base-estimator confound vs `gae_095`), exact `0.0 MiB`
                                     persistent / `~7P` transient flat buffer freed before PPO.
  6. `ustein_v2_strict_crossfit`   : Warm-started critic + FIXED strictly independent 2-fold `X3`
                                     cross-fit (`K/2=4` + `K/2=4` shards, `Y >= t_min = 1e-4`),
                                     independent per-fold advantage normalization (`0.0` cross-fold
                                     leak verified by unit test) and fold-pure PPO minibatches.

Safety & Portability:
  - Zero machine-specific hardcoded paths; pure-PyTorch `--smoke` fallback needs zero `transformers`.
  - Hopper cuDNN SDPA NaN guard (`enable_cudnn_sdp(False)`), right-repacked zero-leading-pad
    sequences (`full_attn[:, 0] == 1`), explicit `(max_tot - 1) % 128 != 64` guard, NaN-safe
    `torch.where` masking, strict `0`-NaN assertion, and atomic incremental JSON persistence
    after EVERY eval checkpoint and EVERY completed arm.
"""

from __future__ import annotations

import argparse
from contextlib import contextmanager
from fractions import Fraction
import gc
import json
import math
import os
from pathlib import Path
import random
import re
import sys
import time
from types import SimpleNamespace
from typing import Any, Iterator, Sequence

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

# Hopper cuDNN SDPA backward NaN guard (pytorch/pytorch#196678, L % 128 == 64)
if torch.cuda.is_available() and hasattr(torch.backends.cuda, "enable_cudnn_sdp"):
    torch.backends.cuda.enable_cudnn_sdp(False)

SCRIPT_DIR = Path(__file__).resolve().parent
F2_DIR = SCRIPT_DIR.parent / "cooperative_empirical" / "tier2_flagships"
for _p in (str(SCRIPT_DIR), str(F2_DIR)):
    if Path(_p).exists() and _p not in sys.path:
        sys.path.insert(0, _p)

from ustein_v2 import (  # noqa: E402
    StratumEMAState,
    StreamingWelfordUStein,
    blend_advantages_unconfounded,
    build_horizon_strata_masks,
    compute_adamw_metric_stats,
    run_ustein_unit_tests,
)


ARMS_G3_S2 = (
    "gae_095",
    "mc_100",
    "zeng2025_criticfree_js",
    "ebpo2026_criticfree_welford",
    "ustein_v2_insample",
    "ustein_v2_strict_crossfit",
)

CRITIC_FREE_ARMS = frozenset({
    "mc_100",
    "zeng2025_criticfree_js",
    "ebpo2026_criticfree_welford",
})

CRITIC_USING_ARMS = frozenset({
    "gae_095",
    "ustein_v2_insample",
    "ustein_v2_strict_crossfit",
})

T_MIN_FLOOR = 1e-4  # Strict Lean X3 variance trace floor Y >= tMin > 0
EBPO_WELFORD_DECAY = 0.75  # Exponential retention factor per step (effective window ~4 steps)
MATH_LEVELS = (1, 2, 3, 4, 5)

ARM_SPECS_G3_S2: dict[str, dict[str, Any]] = {
    "gae_095": {
        "uses_critic": True,
        "lam_v": 1.0,
        "lam_pi": 0.95,
        "persistent_controller_vram_mib": 0.0,
        "transient_controller_buffer": "0P (none)",
        "description": "Standard actor-critic PPO with GAE(lam=0.95) and warm-started Dual-LoRA critic (lam_v=1.0).",
    },
    "mc_100": {
        "uses_critic": False,
        "lam_v": None,
        "lam_pi": 1.0,
        "persistent_controller_vram_mib": 0.0,
        "transient_controller_buffer": "0P (none)",
        "description": (
            "Plain critic-free GRPO/MC: A_{q,i} = R_{q,i} - mean_group(R_q) with critic adapters & "
            "value head physically detached from GPU and zero critic optimizer/compute/VRAM."
        ),
    },
    "zeng2025_criticfree_js": {
        "uses_critic": False,
        "lam_v": None,
        "lam_pi": 1.0,
        "persistent_controller_vram_mib": 0.0,
        "transient_controller_buffer": "0P (none)",
        "description": (
            "Faithful critic-free James-Stein prompt-group baseline (arXiv:2511.03710): zero critic; "
            "w_JS = clip(1 - (Q-3)*mean(s_q^2/G)/sum((bar_r_q - mu_glob)^2), 0, 1), "
            "b_q = (1 - w_JS)*mu_glob + w_JS*bar_r_q, A_{q,i} = R_{q,i} - b_q."
        ),
    },
    "ebpo2026_criticfree_welford": {
        "uses_critic": False,
        "lam_v": None,
        "lam_pi": 1.0,
        "welford_decay": EBPO_WELFORD_DECAY,
        "persistent_controller_vram_mib": 0.0,
        "transient_controller_buffer": "0P (none)",
        "description": (
            "Faithful critic-free Empirical-Bayes Welford baseline (arXiv:2602.05165): zero critic; "
            "cross-step decayed parallel Welford prior (mu_glob, tau2_glob, mean_v_glob) with unbiased "
            "between-prompt variance tau2_between = max(0, tau2_glob - mean_v_glob) and shrinkage "
            "S_q = s_q^2 / (G * tau2_between + s_q^2), b_q = (1 - S_q)*bar_r_q + S_q*mu_glob."
        ),
    },
    "ustein_v2_insample": {
        "uses_critic": True,
        "lam_v": 1.0,
        "lam_pi": "adaptive_ustein_v2_damp_p2_2str_mc_vs_gae095",
        "persistent_controller_vram_mib": 0.0,
        "transient_controller_buffer": "~7P FP32 (~800 MiB on 29.93M LoRA params), freed before PPO backward",
        "description": (
            "Warm-started critic + U-Stein RL v2 damped AdamW P^{-2} 2-stratum controller blending "
            "unbiased A_MC (lam=1.0) <-> A_GAE (lam=0.95) across K=8 prompt-disjoint shards "
            "(zero base-estimator confound vs gae_095; 0.0 MiB persistent / ~7P transient flat buffer)."
        ),
    },
    "ustein_v2_strict_crossfit": {
        "uses_critic": True,
        "lam_v": 1.0,
        "lam_pi": "adaptive_ustein_v2_x3_crossfit_indep_norm_mc_vs_gae095",
        "persistent_controller_vram_mib": 0.0,
        "transient_controller_buffer": "~7P FP32 (~800 MiB on 29.93M LoRA params), freed before PPO backward",
        "description": (
            "Warm-started critic + FIXED strictly independent 2-fold X3 cross-fit (Fold A=4 shards, "
            "Fold B=4 shards, Y >= t_min=1e-4, independent per-fold advantage normalization with 0.0 "
            "cross-fold leak verified by unit test, fold-pure PPO minibatches, A_MC <-> A_GAE(0.95))."
        ),
    },
}


# =============================================================================
# 1. Core Utilities, Exact Paired McNemar Test, Bootstrap CIs & True R^2
# =============================================================================


def atomic_write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    os.replace(tmp, path)


def masked_where_zero(mask: torch.Tensor, val: torch.Tensor) -> torch.Tensor:
    """NaN-safe masking blocking `0.0 * NaN` in forward and backward."""
    return torch.where(mask > 0.5, val, torch.zeros_like(val))


def compute_true_r2(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Exact coefficient of determination R^2 = 1 - MSE / Var(y) in FP64 (unclipped)."""
    yt = np.asarray(y_true, dtype=np.float64)
    yp = np.asarray(y_pred, dtype=np.float64)
    if yt.size == 0:
        return 0.0
    var_y = float(np.var(yt))
    if var_y <= 1e-12:
        return 0.0
    mse = float(np.mean((yt - yp) ** 2))
    return float(1.0 - mse / var_y)


def compute_eval_auc(eval_trajectory: list[dict[str, Any]], key: str = "pass_at_1") -> float:
    """Normalized trapezoidal AUC across held-out eval checkpoints (steps 0, 10, 20)."""
    if not eval_trajectory:
        return 0.0
    if len(eval_trajectory) == 1:
        return float(eval_trajectory[0][key])
    xs = [float(e["step"]) for e in eval_trajectory]
    ys = [float(e[key]) for e in eval_trajectory]
    span = xs[-1] - xs[0]
    if span <= 0.0:
        return float(np.mean(ys))
    area = 0.0
    for i in range(len(xs) - 1):
        area += 0.5 * (ys[i] + ys[i + 1]) * (xs[i + 1] - xs[i])
    return float(area / span)


def wilson_ci95(n_correct: int, n_total: int, z: float = 1.959963984540054) -> tuple[float, float]:
    """95% Wilson score confidence interval for a binomial proportion."""
    if n_total <= 0:
        return 0.0, 0.0
    p = float(n_correct) / float(n_total)
    z2 = z * z
    denom = 1.0 + z2 / float(n_total)
    center = (p + z2 / (2.0 * float(n_total))) / denom
    half = (z * math.sqrt((p * (1.0 - p) + z2 / (4.0 * float(n_total))) / float(n_total))) / denom
    return max(0.0, center - half), min(1.0, center + half)


def exact_mcnemar_test(flags_a: Sequence[int], flags_b: Sequence[int]) -> dict[str, Any]:
    """Exact two-sided McNemar test on paired 0/1 correctness flags (zero scipy dependency).

    Uses arbitrary-precision `math.comb` + `Fraction` so the exact binomial two-sided tail
    `min(1, 2 * sum_{j=0}^{min(n10, n01)} C(n_disc, j) / 2^{n_disc})` is overflow-free for any N.
    """
    a = np.asarray(flags_a, dtype=np.int64)
    b = np.asarray(flags_b, dtype=np.int64)
    assert a.shape == b.shape and a.ndim == 1, f"Mismatched flag shapes: {a.shape} vs {b.shape}"
    n = int(a.size)
    n11 = int(np.sum((a == 1) & (b == 1)))
    n10 = int(np.sum((a == 1) & (b == 0)))
    n01 = int(np.sum((a == 0) & (b == 1)))
    n00 = int(np.sum((a == 0) & (b == 0)))
    n_disc = n10 + n01

    if n_disc == 0:
        p_val = 1.0
    else:
        k = min(n10, n01)
        tail_int = sum(math.comb(n_disc, j) for j in range(k + 1))
        p_exact = Fraction(2 * tail_int, 1 << n_disc)
        p_val = min(1.0, float(p_exact))

    acc_a = float(np.mean(a)) if n > 0 else 0.0
    acc_b = float(np.mean(b)) if n > 0 else 0.0
    return {
        "n": n,
        "acc_a": round(acc_a, 5),
        "acc_b": round(acc_b, 5),
        "delta_a_minus_b": round(acc_a - acc_b, 5),
        "n11": n11,
        "n10_a_only": n10,
        "n01_b_only": n01,
        "n00": n00,
        "n_discordant": n_disc,
        "mcnemar_exact_p": float(p_val),
    }


def paired_bootstrap_ci(
    flags_a: Sequence[int],
    flags_b: Sequence[int],
    *,
    n_boot: int = 10_000,
    seed: int = 202605,
) -> dict[str, Any]:
    """Paired percentile 95% bootstrap CI for `acc(A) - acc(B)` on identical held-out items."""
    a = np.asarray(flags_a, dtype=np.float64)
    b = np.asarray(flags_b, dtype=np.float64)
    assert a.shape == b.shape and a.ndim == 1
    diff = a - b
    n = int(diff.size)
    point = float(np.mean(diff)) if n > 0 else 0.0
    if n == 0 or n_boot <= 0:
        return {
            "delta_a_minus_b": round(point, 5),
            "ci95_low": round(point, 5),
            "ci95_high": round(point, 5),
            "boot_se": 0.0,
            "n_boot": int(n_boot),
            "ci95_excludes_zero": False,
        }

    rng = np.random.default_rng(seed)
    # Chunk bootstrap draws to keep peak RAM tiny even for large N / n_boot
    boot_means = np.empty(n_boot, dtype=np.float64)
    chunk = 2000
    for b0 in range(0, n_boot, chunk):
        b1 = min(n_boot, b0 + chunk)
        idx = rng.integers(0, n, size=(b1 - b0, n))
        boot_means[b0:b1] = diff[idx].mean(axis=1)

    lo, hi = np.quantile(boot_means, [0.025, 0.975])
    se = float(np.std(boot_means, ddof=1)) if n_boot > 1 else 0.0
    return {
        "delta_a_minus_b": round(point, 5),
        "ci95_low": round(float(lo), 5),
        "ci95_high": round(float(hi), 5),
        "boot_se": round(se, 5),
        "n_boot": int(n_boot),
        "ci95_excludes_zero": bool(float(lo) > 0.0 or float(hi) < 0.0),
    }


def paired_mcnemar_and_bootstrap(
    flags_a: Sequence[int],
    flags_b: Sequence[int],
    *,
    n_boot: int = 10_000,
    seed: int = 202605,
) -> dict[str, Any]:
    mc = exact_mcnemar_test(flags_a, flags_b)
    bs = paired_bootstrap_ci(flags_a, flags_b, n_boot=n_boot, seed=seed)
    return {
        **mc,
        "bootstrap_ci95": [bs["ci95_low"], bs["ci95_high"]],
        "bootstrap_se": bs["boot_se"],
        "bootstrap_n": bs["n_boot"],
        "ci95_excludes_zero": bs["ci95_excludes_zero"],
    }


def build_all_pairwise_mcnemar(
    arm_flags_map: dict[str, list[int]],
    ordered_arms: Sequence[str],
    *,
    n_boot: int = 10_000,
    seed: int = 202605,
) -> dict[str, dict[str, Any]]:
    """Compute exact two-sided McNemar p-values + 95% bootstrap CIs for all completed pairs."""
    present = [a for a in ordered_arms if a in arm_flags_map and arm_flags_map[a]]
    out: dict[str, dict[str, Any]] = {}
    pair_idx = 0
    for i in range(len(present)):
        for j in range(i + 1, len(present)):
            arm_a, arm_b = present[i], present[j]
            key = f"{arm_a}__vs__{arm_b}"
            out[key] = paired_mcnemar_and_bootstrap(
                arm_flags_map[arm_a],
                arm_flags_map[arm_b],
                n_boot=n_boot,
                seed=seed + pair_idx * 97,
            )
            pair_idx += 1
    return out


# =============================================================================
# 2. Critic-Free Prompt-Group Estimators (MC-100, Zeng 2511.03710, EBPO 2602.05165)
#    & Critic-Using GAE
# =============================================================================


def compute_prompt_heterogeneity_stats(
    rewards: Sequence[float],
    group_size: int,
) -> dict[str, float]:
    """Decompose batch reward variance into within-prompt sampling noise vs between-prompt heterogeneity."""
    n_seq = len(rewards)
    assert n_seq % group_size == 0 and n_seq > 0
    Q = n_seq // group_size
    r = np.asarray(rewards, dtype=np.float64).reshape(Q, group_size)
    bar_r = r.mean(axis=1)
    s2 = r.var(axis=1, ddof=1) if group_size > 1 else np.zeros(Q, dtype=np.float64)
    mean_within_var = float(np.mean(s2))
    mean_s2_over_g = float(np.mean(s2 / float(group_size)))
    mu_glob = float(np.mean(bar_r))
    var_bar_r = float(np.var(bar_r, ddof=1)) if Q > 1 else 0.0
    ss_between = float(np.sum((bar_r - mu_glob) ** 2))
    unbiased_between_var = max(0.0, var_bar_r - mean_s2_over_g)
    return {
        "Q": float(Q),
        "G": float(group_size),
        "mu_glob": mu_glob,
        "var_bar_r": var_bar_r,
        "ss_between": ss_between,
        "mean_within_var": mean_within_var,
        "mean_s2_over_g": mean_s2_over_g,
        "unbiased_between_var": unbiased_between_var,
        "frac_zero_var_prompts": float(np.mean(s2 <= 1e-12)),
    }


def compute_mc100_prompt_group_advantages(
    rewards: Sequence[float],
    group_size: int,
) -> tuple[np.ndarray, dict[str, float]]:
    """Plain critic-free GRPO/MC advantage: `A_{q,i} = R_{q,i} - mean_group(R_q)`."""
    n_seq = len(rewards)
    assert n_seq % group_size == 0 and n_seq > 0
    Q = n_seq // group_size
    r = np.asarray(rewards, dtype=np.float64).reshape(Q, group_size)
    bar_r = r.mean(axis=1)
    adv = (r - bar_r[:, None]).reshape(-1)
    h = compute_prompt_heterogeneity_stats(rewards, group_size)
    diag = {
        "batch_mu_glob": round(h["mu_glob"], 5),
        "between_prompt_var": round(h["var_bar_r"], 6),
        "within_prompt_var": round(h["mean_within_var"], 6),
        "unbiased_between_var": round(h["unbiased_between_var"], 6),
        "frac_zero_var_prompts": round(h["frac_zero_var_prompts"], 4),
    }
    return adv, diag


def compute_zeng2025_criticfree_js_advantages(
    rewards: Sequence[float],
    group_size: int,
) -> tuple[np.ndarray, dict[str, float]]:
    """FAITHFUL critic-free James-Stein prompt-group baseline (`arXiv:2511.03710`).

    ZERO critic model / compute / VRAM!
    Given `Q` prompt groups of size `G` with empirical prompt means `bar_r_q`, within-group
    unbiased variances `s_q^2` (`ddof=1`), and batch grand mean `mu_glob = mean(bar_r_q)`:
      w_JS = clip(1 - (Q - 3) * mean(s_q^2 / G) / sum((bar_r_q - mu_glob)^2), 0, 1)
      b_q  = (1 - w_JS) * mu_glob + w_JS * bar_r_q
      A_{q,i} = R_{q,i} - b_q.
    """
    n_seq = len(rewards)
    assert n_seq % group_size == 0 and n_seq > 0
    Q = n_seq // group_size
    assert group_size >= 2, f"zeng2025_criticfree_js requires G >= 2, got {group_size}"
    r = np.asarray(rewards, dtype=np.float64).reshape(Q, group_size)
    bar_r = r.mean(axis=1)
    s2 = r.var(axis=1, ddof=1)
    mean_s2_over_g = float(np.mean(s2 / float(group_size)))
    mu_glob = float(np.mean(bar_r))
    ss_between = float(np.sum((bar_r - mu_glob) ** 2))
    var_bar_r = float(np.var(bar_r, ddof=1)) if Q > 1 else 0.0
    unbiased_between_var = max(0.0, var_bar_r - mean_s2_over_g)

    if Q <= 3:
        w_js = 1.0
    elif ss_between <= 1e-12:
        # All prompt means equal mu_glob -> b_q == mu_glob == bar_r_q; w_js = 0.0 (pure pooling)
        w_js = 0.0
    else:
        raw_w = 1.0 - (float(Q - 3) * mean_s2_over_g) / ss_between
        w_js = float(max(0.0, min(1.0, raw_w)))

    b_q = (1.0 - w_js) * mu_glob + w_js * bar_r
    adv = (r - b_q[:, None]).reshape(-1)
    diag = {
        "zeng_w_js": round(w_js, 5),
        "zeng_shrink_to_glob": round(1.0 - w_js, 5),
        "batch_mu_glob": round(mu_glob, 5),
        "between_prompt_var": round(var_bar_r, 6),
        "within_prompt_var": round(float(np.mean(s2)), 6),
        "unbiased_between_var": round(unbiased_between_var, 6),
        "frac_zero_var_prompts": round(float(np.mean(s2 <= 1e-12)), 4),
    }
    return adv, diag


class EBPOCriticFreeWelfordBaseline:
    """FAITHFUL critic-free Empirical-Bayes Welford prompt-group baseline (`arXiv:2602.05165`).

    ZERO critic model / compute / VRAM!
    Maintains an exponentially decayed parallel Welford global prior `(weight, mu_glob, m2_glob,
    mean_v_glob)` across RL steps over prompt group means `bar_r_q`:
      tau2_glob    = m2_glob / max(weight - 1, 1)
      tau2_between = max(0, tau2_glob - mean_v_glob)    (exact unbiased between-prompt variance!)
      S_q          = s_q^2 / (G * tau2_between + s_q^2) (clamped [0, 1]; 0 if denom <= 1e-12)
      b_q          = (1 - S_q) * bar_r_q + S_q * mu_glob
      A_{q,i}      = R_{q,i} - b_q.

    On step 1 (cold start), `tau2_glob == var(bar_r_q, ddof=1)` and `mean_v_glob == mean(s_q^2 / G)`,
    so `tau2_between == max(0, var(bar_r_q) - mean(s_q^2 / G))` identically!
    """

    def __init__(self, decay: float = EBPO_WELFORD_DECAY) -> None:
        self.decay = float(decay)
        self.weight: float = 0.0
        self.mu_glob: float = 0.0
        self.m2_glob: float = 0.0
        self.mean_v_glob: float = 0.0

    def compute_advantages(
        self,
        rewards: Sequence[float],
        group_size: int,
    ) -> tuple[np.ndarray, dict[str, float]]:
        n_seq = len(rewards)
        assert n_seq % group_size == 0 and n_seq > 0
        Q = n_seq // group_size
        assert group_size >= 2, f"ebpo2026_criticfree_welford requires G >= 2, got {group_size}"

        r = np.asarray(rewards, dtype=np.float64).reshape(Q, group_size)
        bar_r = r.mean(axis=1)
        s2 = r.var(axis=1, ddof=1)
        v_batch = float(np.mean(s2 / float(group_size)))
        batch_mean = float(np.mean(bar_r))
        batch_m2 = float(np.sum((bar_r - batch_mean) ** 2))
        var_bar_r_batch = float(np.var(bar_r, ddof=1)) if Q > 1 else 0.0

        # Exact exponentially decayed Chan-Golub-LeVeque parallel Welford merge
        w_prev = self.decay * self.weight
        m2_prev = self.decay * self.m2_glob
        q_f = float(Q)
        w_new = w_prev + q_f
        if w_prev > 0.0:
            delta = batch_mean - self.mu_glob
            mu_new = self.mu_glob + delta * (q_f / w_new)
            m2_new = m2_prev + batch_m2 + (delta * delta) * (w_prev * q_f / w_new)
            v_new = (w_prev * self.mean_v_glob + q_f * v_batch) / w_new
        else:
            mu_new = batch_mean
            m2_new = batch_m2
            v_new = v_batch

        self.weight = w_new
        self.mu_glob = mu_new
        self.m2_glob = m2_new
        self.mean_v_glob = v_new

        tau2_glob = m2_new / max(w_new - 1.0, 1.0)
        tau2_between = max(0.0, tau2_glob - v_new)

        denom = float(group_size) * tau2_between + s2
        shrink_q = np.where(denom > 1e-12, s2 / np.maximum(denom, 1e-12), 0.0)
        shrink_q = np.clip(shrink_q, 0.0, 1.0)

        b_q = (1.0 - shrink_q) * bar_r + shrink_q * mu_new
        adv = (r - b_q[:, None]).reshape(-1)
        diag = {
            "ebpo_mean_shrink": round(float(np.mean(shrink_q)), 5),
            "ebpo_mu_glob": round(mu_new, 5),
            "ebpo_tau2_glob": round(tau2_glob, 6),
            "ebpo_mean_v_glob": round(v_new, 6),
            "ebpo_tau2_between": round(tau2_between, 6),
            "batch_mu_glob": round(batch_mean, 5),
            "between_prompt_var": round(var_bar_r_batch, 6),
            "within_prompt_var": round(float(np.mean(s2)), 6),
            "unbiased_between_var": round(max(0.0, var_bar_r_batch - v_batch), 6),
            "frac_zero_var_prompts": round(float(np.mean(s2 <= 1e-12)), 4),
        }
        return adv, diag


def compute_gae_sequence(
    values_seq: np.ndarray,
    reward: float,
    lam_scalar: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Exact terminal-reward trajectory GAE (gamma = 1.0) in FP64 returning `(adv, deltas)`."""
    L = int(values_seq.shape[0])
    assert L >= 1
    next_v = np.empty(L, dtype=np.float64)
    if L > 1:
        next_v[:-1] = values_seq[1:]
    next_v[-1] = 0.0
    rews = np.zeros(L, dtype=np.float64)
    rews[-1] = float(reward)
    deltas = rews + next_v - values_seq

    adv = np.zeros(L, dtype=np.float64)
    running = 0.0
    lam = float(lam_scalar)
    for t in range(L - 1, -1, -1):
        running = deltas[t] + lam * running
        adv[t] = running
    return adv, deltas


# =============================================================================
# 3. Fast Zero-Sync Flat GPU Welford + U-Stein v2 + Fixed X3 2-Fold Cross-Fit
# =============================================================================


class FlooredX3StratumEMAState(StratumEMAState):
    """Exact Lean X3 variant of StratumEMAState enforcing strict variance trace floor
    `Y >= tMin = 1e-4` and explicit `k_apply` scaling matching the held-out fold size."""

    def update_and_weight_x3(
        self,
        stats: dict[str, float],
        *,
        metric_active: bool,
        k_apply: int,
        t_min: float = T_MIN_FLOOR,
        alpha_ema: float = 0.35,
        n_eff: int = 10,
        z_B: float = 1.5,
        z_U: float = 1.5,
    ) -> dict[str, float]:
        stats_floored = dict(stats)
        stats_floored["V_delta"] = max(float(stats["V_delta"]), t_min)
        stats_floored["K"] = float(k_apply)
        out = super().update_and_weight(
            stats_floored,
            metric_active=metric_active,
            alpha_ema=alpha_ema,
            n_eff=n_eff,
            z_B=z_B,
            z_U=z_U,
        )
        bar_vd_floored = max(self.bar_Vd, t_min)
        num = max(-self.bar_C, 0.0)
        den = bar_vd_floored + float(k_apply) * out["B2_sig"]
        w_js = float(max(0.0, min(1.0, num / max(den, 1e-30))))
        w_final = float(max(0.0, min(1.0, w_js * out["z_gate"])))
        out["w_js"] = w_js
        out["w"] = w_final
        out["bar_Vd_floored"] = bar_vd_floored
        return out


def compute_flat_adamw_metric(
    params: Sequence[nn.Parameter],
    optimizer: torch.optim.Optimizer | None,
    *,
    metric_mode: str = "damp_p2",
    damp_rel: float = 1e-2,
) -> tuple[torch.Tensor | None, dict[str, Any]]:
    """Compute transient flat `[P]` FP32 metric vector reusing `optimizer.state[p]['exp_avg_sq']`.

    Uses strictly 0.0 MiB persistent GPU state and at most ONE CPU sync for `rms_s`.
    """
    total_dim = sum(int(p.numel()) for p in params)
    if metric_mode == "euclidean" or optimizer is None or total_dim == 0:
        return None, {"metric_mode": metric_mode, "has_state": False, "rms_s": 0.0, "eps_damp": 1e-8}

    hp_map: dict[int, tuple[float, float]] = {}
    default_eps = 1e-8
    for grp in optimizer.param_groups:
        betas = grp.get("betas", (0.9, 0.999))
        beta2 = float(betas[1]) if isinstance(betas, (tuple, list)) and len(betas) >= 2 else 0.999
        eps = float(grp.get("eps", 1e-8))
        default_eps = eps
        for p in grp.get("params", ()):
            hp_map[id(p)] = (beta2, eps)

    dev = params[0].device
    buf = torch.zeros(total_dim, device=dev, dtype=torch.float32)
    any_state = False
    offset = 0
    with torch.no_grad():
        for p in params:
            n = int(p.numel())
            st = optimizer.state.get(p, None)
            if st and "exp_avg_sq" in st:
                step_raw = st.get("step", 0)
                step_val = float(step_raw.item() if torch.is_tensor(step_raw) else step_raw)
                if step_val >= 1.0:
                    beta2, _ = hp_map.get(id(p), (0.999, default_eps))
                    bc2 = max(1.0 - (beta2 ** step_val), 1e-12)
                    v_hat = st["exp_avg_sq"].detach().reshape(-1).float().clamp_min(0.0)
                    buf[offset : offset + n].copy_(v_hat).div_(bc2)
                    any_state = True
            offset += n

        if not any_state:
            del buf
            return None, {"metric_mode": metric_mode, "has_state": False, "rms_s": 0.0, "eps_damp": default_eps}

        v_hat_mean = float(buf.sum(dtype=torch.float64).item()) / float(total_dim)
        if v_hat_mean <= 0.0:
            del buf
            return None, {"metric_mode": metric_mode, "has_state": False, "rms_s": 0.0, "eps_damp": default_eps}

        rms_s = math.sqrt(v_hat_mean)
        eps_damp = max(default_eps, damp_rel * rms_s)
        ref = rms_s + eps_damp

        buf.sqrt_().add_(eps_damp)
        if metric_mode == "damp_p2":
            buf.reciprocal_().mul_(ref).square_()
        elif metric_mode == "damp_p1":
            buf.reciprocal_().mul_(ref)
        else:
            raise ValueError(f"Unknown metric_mode='{metric_mode}'")

    return buf, {
        "metric_mode": metric_mode,
        "has_state": True,
        "rms_s": rms_s,
        "eps_damp": eps_damp,
    }


def copy_grads_to_flat_and_zero(params: Sequence[nn.Parameter], out_flat: torch.Tensor) -> None:
    offset = 0
    with torch.no_grad():
        for p in params:
            n = int(p.numel())
            if p.grad is not None:
                out_flat[offset : offset + n].copy_(p.grad.detach().reshape(-1).float())
                p.grad = None
            else:
                out_flat[offset : offset + n].zero_()
            offset += n


class FastFlatWelfordAccumulator:
    """Zero-sync flat GPU Welford U-statistic engine (transient, deleted before PPO backward!)."""

    def __init__(self, total_dim: int, device: torch.device) -> None:
        self.total_dim = total_dim
        self.device = device
        self.mean_r = torch.zeros(total_dim, device=device, dtype=torch.float32)
        self.mean_d = torch.zeros(total_dim, device=device, dtype=torch.float32)
        self.k: int = 0
        self._M_rr = torch.zeros((), device=device, dtype=torch.float64)
        self._M_dd = torch.zeros((), device=device, dtype=torch.float64)
        self._M_rd = torch.zeros((), device=device, dtype=torch.float64)
        self._cos_euc = torch.zeros((), device=device, dtype=torch.float64)
        self._cos_m = torch.zeros((), device=device, dtype=torch.float64)

    def reset(self) -> None:
        with torch.no_grad():
            self.mean_r.zero_()
            self.mean_d.zero_()
            self._M_rr.zero_()
            self._M_dd.zero_()
            self._M_rd.zero_()
            self._cos_euc.zero_()
            self._cos_m.zero_()
        self.k = 0

    def accumulate_inplace(
        self,
        r_buf: torch.Tensor,
        d_buf: torch.Tensor,
        m_flat: torch.Tensor | None,
    ) -> None:
        self.k += 1
        k_f = float(self.k)
        c_k = (k_f - 1.0) / k_f
        inv_k = 1.0 / k_f

        with torch.no_grad():
            s_rr_euc = (r_buf * r_buf).sum(dtype=torch.float64)
            s_rd_euc = (r_buf * d_buf).sum(dtype=torch.float64)
            s_dd_euc = (d_buf * d_buf).sum(dtype=torch.float64)
            s_re_euc = s_rr_euc + s_rd_euc
            s_ee_euc = s_rr_euc + 2.0 * s_rd_euc + s_dd_euc

            if m_flat is None:
                s_rr_m, s_re_m, s_ee_m = s_rr_euc, s_re_euc, s_ee_euc
            else:
                mr_tmp = m_flat * r_buf
                s_rr_m = (mr_tmp * r_buf).sum(dtype=torch.float64)
                s_rd_m = (mr_tmp * d_buf).sum(dtype=torch.float64)
                del mr_tmp
                s_dd_m = ((m_flat * d_buf) * d_buf).sum(dtype=torch.float64)
                s_re_m = s_rr_m + s_rd_m
                s_ee_m = s_rr_m + 2.0 * s_rd_m + s_dd_m

            denom_euc = torch.sqrt((s_rr_euc * s_ee_euc).clamp_min(0.0)) + 1e-30
            denom_m = torch.sqrt((s_rr_m * s_ee_m).clamp_min(0.0)) + 1e-30
            self._cos_euc.add_(s_re_euc / denom_euc)
            self._cos_m.add_(s_re_m / denom_m)

            r_buf.sub_(self.mean_r)
            d_buf.sub_(self.mean_d)
            self.mean_r.add_(r_buf, alpha=inv_k)
            self.mean_d.add_(d_buf, alpha=inv_k)

            if self.k > 1:
                if m_flat is None:
                    d_rr = (r_buf * r_buf).sum(dtype=torch.float64)
                    d_dd = (d_buf * d_buf).sum(dtype=torch.float64)
                    d_rd = (r_buf * d_buf).sum(dtype=torch.float64)
                else:
                    mr_d = m_flat * r_buf
                    d_rr = (mr_d * r_buf).sum(dtype=torch.float64)
                    d_rd = (mr_d * d_buf).sum(dtype=torch.float64)
                    del mr_d
                    d_dd = ((m_flat * d_buf) * d_buf).sum(dtype=torch.float64)
                self._M_rr.add_(d_rr, alpha=c_k)
                self._M_dd.add_(d_dd, alpha=c_k)
                self._M_rd.add_(d_rd, alpha=c_k)

    def finalize(self, m_flat: torch.Tensor | None) -> dict[str, float]:
        K = self.k
        if K < 2:
            raise RuntimeError(f"FastFlatWelfordAccumulator requires K >= 2 shards, got K={K}")
        with torch.no_grad():
            if m_flat is None:
                S_rr_t = (self.mean_r * self.mean_r).sum(dtype=torch.float64)
                S_dd_t = (self.mean_d * self.mean_d).sum(dtype=torch.float64)
                S_rd_t = (self.mean_r * self.mean_d).sum(dtype=torch.float64)
            else:
                mr_m = m_flat * self.mean_r
                S_rr_t = (mr_m * self.mean_r).sum(dtype=torch.float64)
                S_rd_t = (mr_m * self.mean_d).sum(dtype=torch.float64)
                del mr_m
                S_dd_t = ((m_flat * self.mean_d) * self.mean_d).sum(dtype=torch.float64)

            vals = torch.stack([
                S_rr_t, S_dd_t, S_rd_t,
                self._M_rr, self._M_dd, self._M_rd,
                self._cos_euc, self._cos_m,
            ]).cpu().tolist()

        S_rr, S_dd, S_rd, M_rr, M_dd, M_rd, cos_euc_sum, cos_m_sum = [float(x) for x in vals]
        km1 = float(K - 1)
        kf = float(K)
        V_ref = M_rr / km1
        V_delta = M_dd / km1
        C = M_rd / km1

        B2 = S_dd - (V_delta / kf)
        U_rr = S_rr - (V_ref / kf)
        U_rd = S_rd - (C / kf)
        U12 = U_rr + U_rd
        V_est = V_ref + 2.0 * C + V_delta

        return {
            "K": kf,
            "V_ref": V_ref,
            "V_delta": V_delta,
            "V_est": V_est,
            "C": C,
            "B2": B2,
            "U12": U12,
            "U_rr": U_rr,
            "U_rd": U_rd,
            "S_rr": S_rr,
            "S_dd": S_dd,
            "S_rd": S_rd,
            "same_batch_cos_euc": cos_euc_sum / kf,
            "same_batch_cos_metric": cos_m_sum / kf,
        }


# =============================================================================
# 4. Detachable Dual-LoRA Backbone (True 0-VRAM Critic-Free vs Dual-LoRA Critic)
# =============================================================================


class DualLoRALinear(nn.Module):
    """Frozen base linear + actor LoRA + DETACHABLE critic LoRA (0.0 MiB critic VRAM when detached)."""

    def __init__(
        self,
        base: nn.Linear,
        r_actor: int = 16,
        alpha_actor: float = 32.0,
        r_critic: int = 16,
        alpha_critic: float = 32.0,
    ) -> None:
        super().__init__()
        self.base = base
        for p in self.base.parameters():
            p.requires_grad_(False)
        dev = base.weight.device
        self.mode: str = "actor"
        self.in_features = int(base.in_features)
        self.out_features = int(base.out_features)
        self.r_critic = int(r_critic)
        self.alpha_critic = float(alpha_critic)

        self.actor_scaling = float(alpha_actor) / float(r_actor)
        self.actor_A = nn.Parameter(torch.empty((r_actor, self.in_features), device=dev, dtype=torch.float32))
        self.actor_B = nn.Parameter(torch.zeros((self.out_features, r_actor), device=dev, dtype=torch.float32))
        nn.init.kaiming_uniform_(self.actor_A, a=math.sqrt(5))

        self.critic_scaling = float(alpha_critic) / float(r_critic)
        self.critic_A: nn.Parameter | None = nn.Parameter(
            torch.empty((r_critic, self.in_features), device=dev, dtype=torch.float32)
        )
        self.critic_B: nn.Parameter | None = nn.Parameter(
            torch.zeros((self.out_features, r_critic), device=dev, dtype=torch.float32)
        )
        nn.init.kaiming_uniform_(self.critic_A, a=math.sqrt(5))

    def detach_critic(self) -> None:
        """Physically drop critic LoRA tensors so critic-free arms carry 0 bytes of critic VRAM."""
        self.critic_A = None
        self.critic_B = None

    def attach_critic(self, snap_a: torch.Tensor, snap_b: torch.Tensor, device: torch.device) -> tuple[nn.Parameter, nn.Parameter]:
        """Re-materialize critic LoRA tensors on `device` from a CPU snapshot."""
        pa = nn.Parameter(snap_a.detach().to(device=device, dtype=torch.float32).clone())
        pb = nn.Parameter(snap_b.detach().to(device=device, dtype=torch.float32).clone())
        self.critic_A = pa
        self.critic_B = pb
        return pa, pb

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.base(x)
        if self.mode == "base":
            return out
        dt = x.dtype
        if self.mode == "actor":
            delta = F.linear(F.linear(x, self.actor_A.to(dt)), self.actor_B.to(dt)) * self.actor_scaling
            return out + delta.to(out.dtype)
        if self.mode == "critic":
            if self.critic_A is None or self.critic_B is None:
                raise RuntimeError("DualLoRALinear critic forward called while critic is detached (critic-free arm)!")
            delta = F.linear(F.linear(x, self.critic_A.to(dt)), self.critic_B.to(dt)) * self.critic_scaling
            return out + delta.to(out.dtype)
        raise ValueError(f"Unknown DualLoRALinear mode: {self.mode}")


def inject_dual_lora(
    model: nn.Module,
    *,
    target_suffixes: tuple[str, ...] = ("q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"),
    r_actor: int = 16,
    alpha_actor: float = 32.0,
    r_critic: int = 16,
    alpha_critic: float = 32.0,
) -> tuple[list[nn.Parameter], list[nn.Parameter], list[DualLoRALinear]]:
    """Freeze base model and inject separate actor + detachable critic LoRA adapters."""
    for p in model.parameters():
        p.requires_grad_(False)
    actor_params: list[nn.Parameter] = []
    critic_lora_params: list[nn.Parameter] = []
    wrapped_mods: list[DualLoRALinear] = []

    targets: list[tuple[nn.Module, str, nn.Linear]] = []
    for name, module in model.named_modules():
        for child_name, child in module.named_children():
            full = f"{name}.{child_name}" if name else child_name
            if isinstance(child, nn.Linear) and any(full.endswith(s) for s in target_suffixes):
                targets.append((module, child_name, child))

    for parent, cname, linear in targets:
        wrapped = DualLoRALinear(
            linear, r_actor=r_actor, alpha_actor=alpha_actor, r_critic=r_critic, alpha_critic=alpha_critic
        )
        setattr(parent, cname, wrapped)
        wrapped_mods.append(wrapped)
        actor_params.extend([wrapped.actor_A, wrapped.actor_B])
        assert wrapped.critic_A is not None and wrapped.critic_B is not None
        critic_lora_params.extend([wrapped.critic_A, wrapped.critic_B])
    return actor_params, critic_lora_params, wrapped_mods


@contextmanager
def adapter_mode(lora_mods: list[DualLoRALinear], mode: str) -> Iterator[None]:
    """Zero-VRAM toggle between 'actor' (pi_theta), 'critic' (V_phi), and 'base' (frozen pi_ref)."""
    prev = [m.mode for m in lora_mods]
    try:
        for m in lora_mods:
            m.mode = mode
        yield
    finally:
        for m, st in zip(lora_mods, prev):
            m.mode = st


class LinearValueHead(nn.Module):
    """FP32 linear value head attached to the dedicated LoRA critic backbone."""

    def __init__(self, hidden_size: int) -> None:
        super().__init__()
        self.head = nn.Linear(hidden_size, 1)
        nn.init.normal_(self.head.weight, mean=0.0, std=0.01)
        nn.init.zeros_(self.head.bias)

    def forward(self, h_last: torch.Tensor) -> torch.Tensor:
        return self.head(h_last.float()).squeeze(-1)


def detach_critic_completely(
    lora_mods: list[DualLoRALinear],
    value_head: LinearValueHead | None,
    device: torch.device,
) -> None:
    """Physically detach critic LoRA adapters and offload/clear value_head for critic-free arms."""
    for m in lora_mods:
        m.detach_critic()
    if value_head is not None:
        for p in value_head.parameters():
            p.grad = None
        value_head.to("cpu")
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()


def attach_critic_from_snapshot(
    lora_mods: list[DualLoRALinear],
    hidden_size: int,
    critic_snap: Sequence[torch.Tensor],
    device: torch.device,
) -> tuple[LinearValueHead, list[nn.Parameter]]:
    """Attach fresh critic LoRA parameters + LinearValueHead on `device` from exact CPU snapshot."""
    expected = 2 * len(lora_mods) + 2
    assert len(critic_snap) == expected, f"Expected {expected} critic snapshot tensors, got {len(critic_snap)}"
    critic_params: list[nn.Parameter] = []
    idx = 0
    for m in lora_mods:
        pa, pb = m.attach_critic(critic_snap[idx], critic_snap[idx + 1], device=device)
        critic_params.extend([pa, pb])
        idx += 2
    vh = LinearValueHead(hidden_size).to(device)
    with torch.no_grad():
        for p in vh.parameters():
            p.copy_(critic_snap[idx].to(device=device, dtype=p.dtype))
            p.grad = None
            idx += 1
    critic_params.extend(list(vh.parameters()))
    return vh, critic_params


def measure_critic_footprint(
    lora_mods: list[DualLoRALinear],
    value_head: LinearValueHead | None,
) -> tuple[int, float]:
    """Return `(attached_param_count, gpu_param_mib)` for critic LoRA + value head."""
    n_params = 0
    gpu_bytes = 0
    for m in lora_mods:
        for p in (m.critic_A, m.critic_B):
            if p is not None:
                n_params += int(p.numel())
                if p.is_cuda:
                    gpu_bytes += int(p.numel()) * int(p.element_size())
    if value_head is not None:
        for p in value_head.parameters():
            n_params += int(p.numel())
            if p.is_cuda:
                gpu_bytes += int(p.numel()) * int(p.element_size())
    return n_params, round(float(gpu_bytes) / (1024.0 ** 2), 4)


def _make_position_ids(input_ids: torch.Tensor) -> torch.Tensor:
    b, l = input_ids.shape
    return torch.arange(l, dtype=torch.long, device=input_ids.device).unsqueeze(0).expand(b, -1)


def forward_actor_logp(
    model: nn.Module,
    lora_mods: list[DualLoRALinear],
    input_ids: torch.Tensor,
    attention_mask: torch.Tensor,
    targets: torch.Tensor,
    *,
    mode: str = "actor",
    need_grad: bool = True,
    active_mask_for_nodiff: torch.Tensor | None = None,
    lm_chunk_tokens: int = 1024,
) -> torch.Tensor:
    pos_ids = _make_position_ids(input_ids)
    with adapter_mode(lora_mods, mode):
        if need_grad:
            h_last = model.model(
                input_ids=input_ids, attention_mask=attention_mask, position_ids=pos_ids, use_cache=False
            ).last_hidden_state
            logits = model.lm_head(h_last)
            b, t, v = logits.shape
            return -F.cross_entropy(logits.float().reshape(b * t, v), targets.reshape(b * t), reduction="none").view(b, t)
        with torch.no_grad():
            h_last = model.model(
                input_ids=input_ids, attention_mask=attention_mask, position_ids=pos_ids, use_cache=False
            ).last_hidden_state
            b, t, _h = h_last.shape
            if active_mask_for_nodiff is not None:
                lp_out = torch.zeros((b, t), device=h_last.device, dtype=torch.float32)
                sel = active_mask_for_nodiff > 0.5
                if sel.any():
                    h_act = h_last[sel]
                    tgt_act = targets[sel]
                    n_act = h_act.shape[0]
                    lp_act = torch.empty(n_act, device=h_last.device, dtype=torch.float32)
                    for c0 in range(0, n_act, lm_chunk_tokens):
                        c1 = min(n_act, c0 + lm_chunk_tokens)
                        lg = model.lm_head(h_act[c0:c1]).float()
                        lp_act[c0:c1] = -F.cross_entropy(lg, tgt_act[c0:c1], reduction="none")
                    lp_out[sel] = lp_act
                return lp_out
            logits = model.lm_head(h_last)
            v = logits.shape[-1]
            return -F.cross_entropy(logits.float().reshape(b * t, v), targets.reshape(b * t), reduction="none").view(b, t)


def compute_active_lm_head_lp_and_gnll(
    model: nn.Module,
    h_last: torch.Tensor,
    targets: torch.Tensor,
    active_mask: torch.Tensor,
    *,
    lm_chunk_tokens: int = 1024,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Exact active-token chunked `lm_head` log-probs + per-token FP32 Jacobian `g_nll = d(-logp)/dh_last`."""
    b, t, h_dim = h_last.shape
    dev = h_last.device
    sel = active_mask > 0.5
    lp_out = torch.zeros((b, t), device=dev, dtype=torch.float32)
    if not sel.any():
        return lp_out, sel, torch.zeros((0, h_dim), device=dev, dtype=torch.float32)

    h_act_src = h_last[sel].detach()
    tgt_act = targets[sel]
    n_act = h_act_src.shape[0]
    lm_dtype = model.lm_head.weight.dtype

    lp_act = torch.empty(n_act, device=dev, dtype=torch.float32)
    g_nll_act = torch.empty((n_act, h_dim), device=dev, dtype=torch.float32)

    for c0 in range(0, n_act, lm_chunk_tokens):
        c1 = min(n_act, c0 + lm_chunk_tokens)
        h_c = h_act_src[c0:c1].float().requires_grad_(True)
        with torch.enable_grad():
            logits_c = model.lm_head(h_c.to(lm_dtype)).float()
            nll_c = F.cross_entropy(logits_c, tgt_act[c0:c1], reduction="none")
            g_c = torch.autograd.grad(nll_c.sum(), h_c, retain_graph=False, create_graph=False)[0]
        lp_act[c0:c1] = -nll_c.detach()
        g_nll_act[c0:c1] = g_c.detach()

    lp_out[sel] = lp_act
    return lp_out, sel, g_nll_act


def backward_from_active_gnll(
    h_last: torch.Tensor,
    sel: torch.Tensor,
    g_nll_act: torch.Tensor,
    coeff_bt: torch.Tensor,
    actor_params: Sequence[nn.Parameter],
    out_flat: torch.Tensor,
    *,
    retain_graph: bool,
) -> None:
    if not sel.any():
        out_flat.zero_()
        return
    c_act = coeff_bt[sel].float()
    if float(c_act.abs().max().item()) == 0.0:
        out_flat.zero_()
        return
    grad_h = torch.zeros_like(h_last)
    grad_h[sel] = (g_nll_act * c_act.unsqueeze(-1)).to(h_last.dtype)
    for p in actor_params:
        p.grad = None
    h_last.backward(gradient=grad_h, retain_graph=retain_graph)
    copy_grads_to_flat_and_zero(actor_params, out_flat)


def forward_critic_value(
    model: nn.Module,
    value_head: LinearValueHead | None,
    lora_mods: list[DualLoRALinear],
    input_ids: torch.Tensor,
    attention_mask: torch.Tensor,
    *,
    need_grad: bool = True,
) -> torch.Tensor:
    if value_head is None:
        raise RuntimeError("forward_critic_value called with value_head=None (critic-free arm)!")
    pos_ids = _make_position_ids(input_ids)
    with adapter_mode(lora_mods, "critic"):
        if need_grad:
            h_last = model.model(
                input_ids=input_ids, attention_mask=attention_mask, position_ids=pos_ids, use_cache=False
            ).last_hidden_state
            return value_head(h_last)
        with torch.no_grad():
            h_last = model.model(
                input_ids=input_ids, attention_mask=attention_mask, position_ids=pos_ids, use_cache=False
            ).last_hidden_state
            return value_head(h_last)


def snapshot_params_cpu(params: Sequence[nn.Parameter]) -> list[torch.Tensor]:
    return [p.detach().cpu().clone() for p in params]


def restore_params_cpu(params: Sequence[nn.Parameter], snap: Sequence[torch.Tensor]) -> None:
    with torch.no_grad():
        for p, s in zip(params, snap):
            p.copy_(s.to(device=p.device, dtype=p.dtype))
            p.grad = None


def resolve_eos_ids(model: nn.Module, tokenizer: Any) -> list[int]:
    ids: set[int] = set()
    for src in (
        getattr(tokenizer, "eos_token_id", None) if tokenizer is not None else None,
        getattr(getattr(model, "generation_config", None), "eos_token_id", None),
        getattr(getattr(model, "config", None), "eos_token_id", None),
    ):
        if isinstance(src, int):
            ids.add(src)
        elif isinstance(src, (list, tuple, set)):
            for x in src:
                if isinstance(x, int):
                    ids.add(x)
    return sorted(ids) if ids else [2]


# ---- Pure-PyTorch Tiny Qwen2 Smoke Fallback (runs with ZERO transformers installed!) ----


class _SmokeRMSNorm(nn.Module):
    def __init__(self, hidden_size: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.ones(hidden_size))
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x32 = x.float()
        inv_rms = torch.rsqrt(x32.pow(2).mean(dim=-1, keepdim=True) + self.eps)
        return (x32 * inv_rms).to(x.dtype) * self.weight


class _SmokeQwen2Attention(nn.Module):
    def __init__(self, hidden_size: int, num_heads: int, num_kv_heads: int) -> None:
        super().__init__()
        self.num_heads = num_heads
        self.num_kv_heads = num_kv_heads
        self.head_dim = hidden_size // num_heads
        self.kv_repeat = num_heads // num_kv_heads
        self.q_proj = nn.Linear(hidden_size, num_heads * self.head_dim, bias=True)
        self.k_proj = nn.Linear(hidden_size, num_kv_heads * self.head_dim, bias=True)
        self.v_proj = nn.Linear(hidden_size, num_kv_heads * self.head_dim, bias=True)
        self.o_proj = nn.Linear(num_heads * self.head_dim, hidden_size, bias=False)

    def forward(self, x: torch.Tensor, attn_allow: torch.Tensor) -> torch.Tensor:
        bsz, seq_len, _ = x.shape
        q = self.q_proj(x).view(bsz, seq_len, self.num_heads, self.head_dim).transpose(1, 2)
        k = self.k_proj(x).view(bsz, seq_len, self.num_kv_heads, self.head_dim).transpose(1, 2)
        v = self.v_proj(x).view(bsz, seq_len, self.num_kv_heads, self.head_dim).transpose(1, 2)
        if self.kv_repeat > 1:
            k = k.repeat_interleave(self.kv_repeat, dim=1)
            v = v.repeat_interleave(self.kv_repeat, dim=1)
        out = F.scaled_dot_product_attention(q, k, v, attn_mask=attn_allow)
        out = out.transpose(1, 2).contiguous().view(bsz, seq_len, self.num_heads * self.head_dim)
        return self.o_proj(out)


class _SmokeQwen2MLP(nn.Module):
    def __init__(self, hidden_size: int, intermediate_size: int) -> None:
        super().__init__()
        self.gate_proj = nn.Linear(hidden_size, intermediate_size, bias=False)
        self.up_proj = nn.Linear(hidden_size, intermediate_size, bias=False)
        self.down_proj = nn.Linear(intermediate_size, hidden_size, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.down_proj(F.silu(self.gate_proj(x)) * self.up_proj(x))


class _SmokeQwen2Layer(nn.Module):
    def __init__(self, hidden_size: int, intermediate_size: int, num_heads: int, num_kv_heads: int) -> None:
        super().__init__()
        self.input_layernorm = _SmokeRMSNorm(hidden_size)
        self.self_attn = _SmokeQwen2Attention(hidden_size, num_heads, num_kv_heads)
        self.post_attention_layernorm = _SmokeRMSNorm(hidden_size)
        self.mlp = _SmokeQwen2MLP(hidden_size, intermediate_size)

    def forward(self, x: torch.Tensor, attn_allow: torch.Tensor) -> torch.Tensor:
        x = x + self.self_attn(self.input_layernorm(x), attn_allow)
        x = x + self.mlp(self.post_attention_layernorm(x))
        return x


class _SmokeQwen2Backbone(nn.Module):
    def __init__(
        self,
        vocab_size: int,
        hidden_size: int,
        intermediate_size: int,
        num_hidden_layers: int,
        num_heads: int,
        num_kv_heads: int,
        max_pos: int,
    ) -> None:
        super().__init__()
        self.max_pos = max_pos
        self.embed_tokens = nn.Embedding(vocab_size, hidden_size)
        self.pos_embed = nn.Embedding(max_pos, hidden_size)
        self.layers = nn.ModuleList(
            [_SmokeQwen2Layer(hidden_size, intermediate_size, num_heads, num_kv_heads) for _ in range(num_hidden_layers)]
        )
        self.norm = _SmokeRMSNorm(hidden_size)

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
        position_ids: torch.Tensor | None = None,
        use_cache: bool = False,
    ) -> SimpleNamespace:
        del use_cache
        bsz, seq_len = input_ids.shape
        device = input_ids.device
        if position_ids is None:
            if attention_mask is not None:
                position_ids = (attention_mask.long().cumsum(dim=-1) - 1).clamp(min=0)
            else:
                position_ids = torch.arange(seq_len, dtype=torch.long, device=device).unsqueeze(0).expand(bsz, -1)
        pos_clamped = position_ids.clamp(0, self.max_pos - 1)
        h = self.embed_tokens(input_ids) + 0.1 * self.pos_embed(pos_clamped)

        causal = torch.tril(torch.ones((seq_len, seq_len), dtype=torch.bool, device=device))
        if attention_mask is not None:
            key_ok = attention_mask[:, None, None, :].bool()
            diag = torch.eye(seq_len, dtype=torch.bool, device=device)[None, None, :, :]
            attn_allow = (causal[None, None, :, :] & key_ok) | diag
        else:
            attn_allow = causal[None, None, :, :].expand(bsz, 1, seq_len, seq_len)

        for layer in self.layers:
            h = layer(h, attn_allow)
        h = self.norm(h)
        return SimpleNamespace(last_hidden_state=h)


class _TinySmokeQwen2ForCausalLM(nn.Module):
    """Pure-PyTorch Qwen2-compatible tiny causal LM fallback when `transformers` is absent."""

    def __init__(
        self,
        *,
        vocab_size: int = 32,
        hidden_size: int = 64,
        intermediate_size: int = 128,
        num_hidden_layers: int = 2,
        num_attention_heads: int = 4,
        num_key_value_heads: int = 2,
        max_position_embeddings: int = 256,
        bos_token_id: int = 1,
        eos_token_id: int = 2,
        pad_token_id: int = 0,
    ) -> None:
        super().__init__()
        self.config = SimpleNamespace(
            vocab_size=vocab_size,
            hidden_size=hidden_size,
            intermediate_size=intermediate_size,
            num_hidden_layers=num_hidden_layers,
            num_attention_heads=num_attention_heads,
            num_key_value_heads=num_key_value_heads,
            max_position_embeddings=max_position_embeddings,
            bos_token_id=bos_token_id,
            eos_token_id=eos_token_id,
            pad_token_id=pad_token_id,
        )
        self.model = _SmokeQwen2Backbone(
            vocab_size=vocab_size,
            hidden_size=hidden_size,
            intermediate_size=intermediate_size,
            num_hidden_layers=num_hidden_layers,
            num_heads=num_attention_heads,
            num_kv_heads=num_key_value_heads,
            max_pos=max_position_embeddings,
        )
        self.lm_head = nn.Linear(hidden_size, vocab_size, bias=False)
        with torch.no_grad():
            for p in self.parameters():
                if p.ndim >= 2:
                    nn.init.normal_(p, mean=0.0, std=0.08)

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
        position_ids: torch.Tensor | None = None,
        use_cache: bool = False,
    ) -> SimpleNamespace:
        out = self.model(
            input_ids=input_ids,
            attention_mask=attention_mask,
            position_ids=position_ids,
            use_cache=use_cache,
        )
        return SimpleNamespace(logits=self.lm_head(out.last_hidden_state))

    @torch.no_grad()
    def generate(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
        *,
        max_new_tokens: int = 16,
        num_return_sequences: int = 1,
        do_sample: bool = True,
        temperature: float | None = 1.0,
        top_p: float | None = 1.0,
        top_k: int | None = None,
        pad_token_id: int = 0,
        eos_token_id: int | list[int] = 2,
    ) -> torch.Tensor:
        del top_k
        eos_list = [eos_token_id] if isinstance(eos_token_id, int) else list(eos_token_id)
        eos_set = set(int(e) for e in eos_list)
        cur_ids = input_ids.repeat_interleave(num_return_sequences, dim=0)
        if attention_mask is None:
            cur_attn = torch.ones_like(cur_ids)
        else:
            cur_attn = attention_mask.repeat_interleave(num_return_sequences, dim=0)
        bsz = cur_ids.shape[0]
        finished = torch.zeros(bsz, dtype=torch.bool, device=cur_ids.device)
        temp = 1.0 if temperature is None else max(float(temperature), 1e-5)
        tp = 1.0 if top_p is None else float(top_p)

        for _ in range(int(max_new_tokens)):
            out = self.forward(input_ids=cur_ids, attention_mask=cur_attn, use_cache=False)
            next_logits = out.logits[:, -1, :].float()
            if do_sample:
                scaled = next_logits / temp
                if tp < 1.0:
                    sorted_logits, sorted_idx = torch.sort(scaled, descending=True, dim=-1)
                    probs_s = F.softmax(sorted_logits, dim=-1)
                    cum_p = probs_s.cumsum(dim=-1)
                    remove = cum_p > tp
                    remove[:, 1:] = remove[:, :-1].clone()
                    remove[:, 0] = False
                    sorted_logits = sorted_logits.masked_fill(remove, float("-inf"))
                    scaled = torch.empty_like(scaled).scatter_(-1, sorted_idx, sorted_logits)
                probs = F.softmax(scaled, dim=-1)
                next_tok = torch.multinomial(probs, num_samples=1).squeeze(-1)
            else:
                next_tok = next_logits.argmax(dim=-1)
            next_tok = torch.where(finished, torch.full_like(next_tok, pad_token_id), next_tok)
            cur_ids = torch.cat([cur_ids, next_tok.unsqueeze(-1)], dim=-1)
            cur_attn = torch.cat([cur_attn, (~finished).long().unsqueeze(-1)], dim=-1)
            for eid in eos_set:
                finished = finished | (next_tok == eid)
            if bool(finished.all().item()):
                break
        return cur_ids


def build_smoke_qwen2(seed: int) -> tuple[nn.Module, int, list[int]]:
    torch.manual_seed(seed)
    try:
        from transformers import Qwen2Config, Qwen2ForCausalLM

        cfg = Qwen2Config(
            vocab_size=32,
            hidden_size=64,
            intermediate_size=128,
            num_hidden_layers=2,
            num_attention_heads=4,
            num_key_value_heads=2,
            max_position_embeddings=256,
            bos_token_id=1,
            eos_token_id=2,
            pad_token_id=0,
        )
        return Qwen2ForCausalLM(cfg), 0, [2]
    except ImportError:
        model = _TinySmokeQwen2ForCausalLM(
            vocab_size=32,
            hidden_size=64,
            intermediate_size=128,
            num_hidden_layers=2,
            num_attention_heads=4,
            num_key_value_heads=2,
            max_position_embeddings=256,
            bos_token_id=1,
            eos_token_id=2,
            pad_token_id=0,
        )
        return model, 0, [2]


# =============================================================================
# 5. Right-Repacking (L % 128 != 64), MATH Verifier v2 & Heterogeneous L1-5 Splits
# =============================================================================


def repack_right_padded(
    seq_token_lists: list[list[int]],
    seq_act_masks: list[list[float]],
    seq_p_lens: list[int],
    *,
    pad_id: int,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, list[int]]:
    """Strip ALL leading left padding and pack trajectories right-padded.

    Enforces:
      1. `full_attn[:, 0] == 1` for every sequence (zero leading pad -> zero left-pad SDPA NaNs!).
      2. `(max_tot - 1) % 128 != 64` (belt-and-suspenders guard against Hopper cuDNN SDPA #196678!).
    """
    n_seq = len(seq_token_lists)
    max_tot = max(len(s) for s in seq_token_lists)
    assert max_tot >= 2, "Trajectories must have length >= 2"
    if (max_tot - 1) % 128 == 64:
        max_tot += 1
    assert (max_tot - 1) % 128 != 64, "Input length violates L % 128 != 64 guard!"

    gen_ids = torch.full((n_seq, max_tot), pad_id, dtype=torch.long, device=device)
    full_attn = torch.zeros((n_seq, max_tot), dtype=torch.long, device=device)
    action_mask = torch.zeros((n_seq, max_tot - 1), dtype=torch.float32, device=device)
    val_mask = torch.zeros((n_seq, max_tot - 1), dtype=torch.float32, device=device)
    lengths: list[int] = []

    for i in range(n_seq):
        toks = seq_token_lists[i]
        act_m = seq_act_masks[i]
        p_l = int(seq_p_lens[i])
        L_tot = len(toks)
        rlen = max(1, L_tot - p_l)
        gen_ids[i, :L_tot] = torch.tensor(toks, dtype=torch.long, device=device)
        full_attn[i, :L_tot] = 1
        action_mask[i, : L_tot - 1] = torch.tensor(act_m[1:L_tot], dtype=torch.float32, device=device)
        val_mask[i, p_l - 1 : p_l - 1 + rlen] = 1.0
        lengths.append(rlen)

    assert bool((full_attn[:, 0] == 1).all().item()), "Right-repacked sequences must have zero leading pad!"
    return gen_ids, full_attn, action_mask, val_mask, lengths


def normalize_problem_text(text: str) -> str:
    return re.sub(r"\s+", " ", str(text)).strip().lower()


def extract_last_boxed(text: str) -> str | None:
    for marker in ("\\boxed{", "\\fbox{"):
        idx = text.rfind(marker)
        if idx == -1:
            continue
        i = idx + len(marker)
        depth = 1
        chars: list[str] = []
        while i < len(text) and depth > 0:
            ch = text[i]
            if ch == "{":
                depth += 1
                chars.append(ch)
            elif ch == "}":
                depth -= 1
                if depth > 0:
                    chars.append(ch)
            else:
                chars.append(ch)
            i += 1
        if depth == 0:
            return "".join(chars).strip()
    return None


def normalize_latex_answer(s: str) -> str:
    s = s.strip()
    if len(s) >= 2 and s[0] == "$" and s[-1] == "$":
        s = s[1:-1].strip()
    s = s.replace("\\left", "").replace("\\right", "")
    s = s.replace("\\dfrac", "\\frac").replace("\\tfrac", "\\frac")
    s = s.replace("\\$", "").replace("$", "")
    s = s.replace("\\,", "").replace("\\!", "").replace("\\;", "").replace("\\:", "").replace("\\quad", "")
    s = s.replace("\\cdot", "*").replace("\\times", "*")
    s = re.sub(r"\\frac\s*([0-9])\s*([0-9])", r"\\frac{\1}{\2}", s)
    s = re.sub(r"\\sqrt\s*([0-9])", r"\\sqrt{\1}", s)
    s = re.sub(r"\\(?:text|mathrm|mathbf|mbox)\{([^}]*)\}", r"\1", s)
    s = re.sub(r"\s+", "", s)
    s = s.rstrip(".")
    if s.startswith("."):
        s = "0" + s
    elif s.startswith("-."):
        s = "-0" + s[1:]
    return s


def parse_numeric_expr(raw: str) -> float | None:
    s = normalize_latex_answer(raw).replace(",", "").replace("\\%", "").replace("%", "")
    m_frac = re.fullmatch(r"([-+]?)\\frac\{([-+]?[0-9.]+)\}\{([-+]?[0-9.]+)\}", s)
    if m_frac:
        try:
            sign = -1.0 if m_frac.group(1) == "-" else 1.0
            num, den = float(m_frac.group(2)), float(m_frac.group(3))
            return sign * num / den if abs(den) > 1e-12 else None
        except ValueError:
            return None
    m_slash = re.fullmatch(r"([-+]?[0-9.]+)/([-+]?[0-9.]+)", s)
    if m_slash:
        try:
            num, den = float(m_slash.group(1)), float(m_slash.group(2))
            return num / den if abs(den) > 1e-12 else None
        except ValueError:
            return None
    m_sqrt = re.fullmatch(r"([-+]?[0-9.]*)\*?\\sqrt\{([0-9.]+)\}", s)
    if m_sqrt:
        try:
            c_str = m_sqrt.group(1)
            coeff = 1.0 if c_str in ("", "+") else (-1.0 if c_str == "-" else float(c_str))
            rad = float(m_sqrt.group(2))
            return coeff * math.sqrt(rad) if rad >= 0.0 else None
        except ValueError:
            return None
    m_num = re.fullmatch(r"[-+]?[0-9]+(?:\.[0-9]+)?", s)
    if m_num:
        try:
            return float(m_num.group(0))
        except ValueError:
            return None
    return None


def extract_numeric_answer(text: str) -> float | None:
    boxed = extract_last_boxed(text)
    if boxed is not None:
        v = parse_numeric_expr(boxed)
        if v is not None:
            return v
        m = re.search(r"[-+]?[0-9][0-9,]*(?:\.[0-9]+)?", boxed)
        if m:
            try:
                return float(m.group(0).replace(",", ""))
            except ValueError:
                pass
    m_hash = re.search(r"####\s*\$?\s*([-+]?[0-9][0-9,]*(?:\.[0-9]+)?)", text)
    if m_hash:
        try:
            return float(m_hash.group(1).replace(",", ""))
        except ValueError:
            pass
    nums = re.findall(r"[-+]?[0-9][0-9,]*(?:\.[0-9]+)?", text)
    if nums:
        try:
            return float(nums[-1].replace(",", ""))
        except ValueError:
            pass
    return None


def verify_math_answer_v2(
    text: str,
    gold_str: str,
    gold_num: float | None,
    *,
    is_truncated: bool = False,
) -> float:
    """Strict verifiable binary reward supporting numeric & symbolic LaTeX MATH answers."""
    if is_truncated:
        return 0.0
    boxed = extract_last_boxed(text)
    if boxed is not None:
        pred_raw = boxed
        pred_num = parse_numeric_expr(boxed)
    else:
        pred_num = extract_numeric_answer(text)
        pred_raw = str(pred_num) if pred_num is not None else None

    if pred_raw is None and pred_num is None:
        return 0.0

    g_num = gold_num if (gold_num is not None and not math.isnan(gold_num)) else parse_numeric_expr(gold_str)
    if g_num is not None and pred_num is not None:
        if abs(pred_num - g_num) <= 1e-4 * max(1.0, abs(g_num)):
            return 1.0
    if pred_raw is not None:
        if normalize_latex_answer(pred_raw) == normalize_latex_answer(gold_str):
            return 1.0
    return 0.0


MATH_SYS_PROMPT = (
    "You are a careful mathematical problem solver. Show your step-by-step reasoning concisely "
    "and place your final answer inside \\boxed{}."
)


def format_chat_prompt(tokenizer: Any, system_msg: str, user_msg: str) -> str:
    if tokenizer is not None and hasattr(tokenizer, "apply_chat_template") and getattr(tokenizer, "chat_template", None):
        msgs = [
            {"role": "system", "content": system_msg},
            {"role": "user", "content": user_msg},
        ]
        try:
            return str(tokenizer.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True))
        except Exception:
            pass
    return f"{system_msg}\n\nProblem: {user_msg}\n\nResponse:\n"


def _parse_math_level(raw_level: Any) -> int | None:
    if isinstance(raw_level, (int, np.integer)):
        v = int(raw_level)
        return v if 1 <= v <= 5 else None
    m = re.search(r"([1-5])", str(raw_level))
    return int(m.group(1)) if m else None


def _hamilton_stratified_quotas(counts: dict[int, int], target: int) -> dict[int, int]:
    """Exact largest-remainder apportionment across levels summing to `min(target, sum(counts))`."""
    total = sum(counts.values())
    if total <= target:
        return dict(counts)
    raw = {k: (target * float(v) / float(total)) for k, v in counts.items()}
    quotas = {k: min(counts[k], int(math.floor(raw[k]))) for k in counts}
    rem = target - sum(quotas.values())
    order = sorted(counts.keys(), key=lambda k: (raw[k] - quotas[k], counts[k], -k), reverse=True)
    for k in order:
        if rem <= 0:
            break
        if quotas[k] < counts[k]:
            quotas[k] += 1
            rem -= 1
    assert sum(quotas.values()) == target
    return quotas


def _count_levels(recs: Sequence[dict[str, Any]]) -> dict[str, int]:
    return {f"L{lvl}": sum(1 for r in recs if int(r.get("level", 0)) == lvl) for lvl in MATH_LEVELS}


def verify_split_disjointness(
    ws_train_recs: Sequence[dict[str, Any]],
    ws_val_recs: Sequence[dict[str, Any]],
    rl_train_recs: Sequence[dict[str, Any]],
    eval_recs: Sequence[dict[str, Any]],
    all_math500_norm_set: set[str] | None = None,
) -> dict[str, Any]:
    """Assert strictly 0 prompt overlap (both ID and normalized question text) across all 4 splits
    AND strictly 0 overlap between any training split and ALL 500 `MATH-500:test` problems."""
    splits = {
        "ws_train": ws_train_recs,
        "ws_val": ws_val_recs,
        "rl_train": rl_train_recs,
        "eval": eval_recs,
    }
    id_sets = {name: {str(r["id"]) for r in recs} for name, recs in splits.items()}
    txt_sets = {name: {normalize_problem_text(r["question"]) for r in recs} for name, recs in splits.items()}

    # Verify internal uniqueness within each split too
    internal_dups: dict[str, int] = {}
    for name, recs in splits.items():
        internal_dups[name] = len(recs) - len(txt_sets[name])
        assert internal_dups[name] == 0, f"Duplicate normalized problem texts inside split '{name}': {internal_dups[name]}"

    names = list(splits.keys())
    pairwise_overlaps: dict[str, dict[str, int]] = {}
    for i in range(len(names)):
        for j in range(i + 1, len(names)):
            na, nb = names[i], names[j]
            id_ov = len(id_sets[na] & id_sets[nb])
            txt_ov = len(txt_sets[na] & txt_sets[nb])
            pairwise_overlaps[f"{na}_vs_{nb}"] = {"id_overlap": id_ov, "text_overlap": txt_ov}
            assert id_ov == 0 and txt_ov == 0, (
                f"Prompt overlap detected between '{na}' and '{nb}': id_ov={id_ov}, txt_ov={txt_ov}"
            )

    train_all_txt = txt_sets["ws_train"] | txt_sets["ws_val"] | txt_sets["rl_train"]
    math500_overlap = 0
    if all_math500_norm_set is not None:
        math500_overlap = len(train_all_txt & all_math500_norm_set)
        assert math500_overlap == 0, (
            f"Train split overlaps {math500_overlap} problem(s) from the full 500-problem MATH-500 test set!"
        )

    return {
        "disjointness_verified": True,
        "internal_duplicates": internal_dups,
        "pairwise_overlaps": pairwise_overlaps,
        "train_vs_all_math500_overlap": math500_overlap,
        "all_math500_checked": len(all_math500_norm_set) if all_math500_norm_set is not None else 0,
    }


def load_math_hetero_l1to5_splits(
    tokenizer: Any,
    *,
    n_train: int,
    n_eval: int,
    seed: int,
    allow_synthetic_fallback: bool = False,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], set[str], dict[str, Any]]:
    """Load `DigitalLearningGmbH/MATH-lighteval:train` (ALL Levels 1-5) strictly deduplicated
    against ALL 500 `HuggingFaceH4/MATH-500:test` problems, plus stratified `n_eval=256` L1-5 eval."""
    eval_items: list[dict[str, Any]] = []
    train_items: list[dict[str, Any]] = []
    all_math500_norm_set: set[str] = set()
    meta: dict[str, Any] = {}

    try:
        from datasets import load_dataset  # type: ignore[import-not-found]

        # 1) Load ALL 500 HuggingFaceH4/MATH-500:test problems and add ALL 500 to dedup set!
        ds_ev = load_dataset("HuggingFaceH4/MATH-500", split="test")
        ev_by_lvl: dict[int, list[dict[str, Any]]] = {lvl: [] for lvl in MATH_LEVELS}
        for idx, row in enumerate(ds_ev):
            prob = str(row["problem"]).strip()
            all_math500_norm_set.add(normalize_problem_text(prob))
            lvl = _parse_math_level(row.get("level"))
            if lvl not in MATH_LEVELS:
                continue
            ans_str = str(row.get("answer", "")).strip()
            if not ans_str:
                ans_str = extract_last_boxed(str(row.get("solution", ""))) or ""
            if not ans_str:
                continue
            uid = str(row.get("unique_id", f"math500_{idx}"))
            g_num = parse_numeric_expr(ans_str)
            ev_by_lvl[lvl].append({
                "id": uid,
                "question": prob,
                "gold": g_num if g_num is not None else float("nan"),
                "gold_str": ans_str,
                "level": lvl,
                "subject": str(row.get("subject", "")),
                "prompt": format_chat_prompt(tokenizer, MATH_SYS_PROMPT, prob),
            })

        ev_rng = random.Random(202605)
        for lvl in MATH_LEVELS:
            ev_by_lvl[lvl].sort(key=lambda r: r["id"])
            ev_rng.shuffle(ev_by_lvl[lvl])

        lvl_counts = {lvl: len(ev_by_lvl[lvl]) for lvl in MATH_LEVELS}
        quotas = _hamilton_stratified_quotas(lvl_counts, n_eval)
        pool_ev: list[dict[str, Any]] = []
        for lvl in MATH_LEVELS:
            pool_ev.extend(ev_by_lvl[lvl][: quotas[lvl]])
        ev_rng.shuffle(pool_ev)
        eval_items = pool_ev[:n_eval]
        assert len(eval_items) == n_eval, f"Expected {n_eval} MATH-500 eval items, got {len(eval_items)}"

        # 2) Load DigitalLearningGmbH/MATH-lighteval:train across ALL Levels 1-5,
        #    strictly deduplicated against ALL 500 MATH-500 problems AND internally deduplicated!
        ds_tr = load_dataset("DigitalLearningGmbH/MATH-lighteval", split="train")
        tr_pool: list[dict[str, Any]] = []
        seen_tr_norm: set[str] = set()
        dropped_vs_math500 = 0
        dropped_internal = 0
        for idx, row in enumerate(ds_tr):
            lvl = _parse_math_level(row.get("level"))
            if lvl not in MATH_LEVELS:
                continue
            prob = str(row["problem"]).strip()
            prob_norm = normalize_problem_text(prob)
            if prob_norm in all_math500_norm_set:
                dropped_vs_math500 += 1
                continue
            if prob_norm in seen_tr_norm:
                dropped_internal += 1
                continue
            ans_str = extract_last_boxed(str(row.get("solution", "")))
            if not ans_str:
                continue
            seen_tr_norm.add(prob_norm)
            g_num = parse_numeric_expr(ans_str)
            tr_pool.append({
                "id": f"math_le_l{lvl}_{idx}",
                "question": prob,
                "gold": g_num if g_num is not None else float("nan"),
                "gold_str": ans_str,
                "level": lvl,
                "subject": str(row.get("type", "")),
                "prompt": format_chat_prompt(tokenizer, MATH_SYS_PROMPT, prob),
            })

        tr_rng = random.Random(seed)
        tr_rng.shuffle(tr_pool)
        assert len(tr_pool) >= n_train, f"Need {n_train} unique MATH train problems, only {len(tr_pool)} available"
        train_items = tr_pool[:n_train]

        meta = {
            "train_source": "DigitalLearningGmbH/MATH-lighteval:train(L1-5)",
            "eval_source": "HuggingFaceH4/MATH-500:test(L1-5,stratified)",
            "all_math500_dedup_set_size": len(all_math500_norm_set),
            "train_dedup_dropped_vs_math500": dropped_vs_math500,
            "train_dedup_dropped_internal": dropped_internal,
            "train_pool_size": len(tr_pool),
            "train_selected_size": len(train_items),
            "eval_selected_size": len(eval_items),
            "eval_level_counts": _count_levels(eval_items),
            "train_level_counts": _count_levels(train_items),
        }
        return train_items, eval_items, all_math500_norm_set, meta
    except Exception as exc:
        if not allow_synthetic_fallback:
            raise RuntimeError(
                f"Failed to load HuggingFace MATH-lighteval / MATH-500 datasets ({exc}). "
                "Pass --smoke for $0 synthetic CPU verification or --allow-synthetic-fallback to override."
            ) from exc
        print(f"[WARN] HF MATH load failed ({exc}); using synthetic heterogeneous L1-5 fallback.", flush=True)
        return build_synthetic_hetero_math_splits(tokenizer, n_train=n_train, n_eval=n_eval, seed=seed)


def build_synthetic_hetero_math_splits(
    tokenizer: Any,
    *,
    n_train: int,
    n_eval: int,
    seed: int,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], set[str], dict[str, Any]]:
    """Deterministic heterogeneous L1-5 synthetic dataset for `--smoke` (0 HF / network access)."""
    rng = random.Random(seed + 777)
    train_items: list[dict[str, Any]] = []
    eval_items: list[dict[str, Any]] = []
    all_math500_norm_set: set[str] = set()

    for i in range(n_train):
        lvl = (i % 5) + 1
        a, b, c = rng.randint(2, 19), rng.randint(3, 41), rng.randint(2, 17)
        q = f"[Train L{lvl} #{i}] Solve for integer x: {a}x + {b} = {a * c + b}."
        train_items.append({
            "id": f"syn_tr_l{lvl}_{i}",
            "question": q,
            "gold": float(c),
            "gold_str": str(c),
            "level": lvl,
            "subject": "SyntheticAlgebra",
            "prompt": format_chat_prompt(tokenizer, MATH_SYS_PROMPT, q),
        })

    for i in range(n_eval):
        lvl = (i % 5) + 1
        a, b, c = rng.randint(3, 21), rng.randint(5, 45), rng.randint(3, 19)
        q = f"[Eval L{lvl} #{i}] Find integer x satisfying {a}x - {b} = {a * c - b}."
        all_math500_norm_set.add(normalize_problem_text(q))
        eval_items.append({
            "id": f"syn_ev_l{lvl}_{i}",
            "question": q,
            "gold": float(c),
            "gold_str": str(c),
            "level": lvl,
            "subject": "SyntheticAlgebra",
            "prompt": format_chat_prompt(tokenizer, MATH_SYS_PROMPT, q),
        })

    meta = {
        "train_source": "smoke_synthetic_hetero(L1-5)",
        "eval_source": "smoke_synthetic_hetero(L1-5)",
        "all_math500_dedup_set_size": len(all_math500_norm_set),
        "train_dedup_dropped_vs_math500": 0,
        "train_dedup_dropped_internal": 0,
        "train_pool_size": len(train_items),
        "train_selected_size": len(train_items),
        "eval_selected_size": len(eval_items),
        "eval_level_counts": _count_levels(eval_items),
        "train_level_counts": _count_levels(train_items),
    }
    return train_items, eval_items, all_math500_norm_set, meta


# =============================================================================
# 6. Single-Turn MATH Rollout Engine (with Deterministic Smoke Heterogeneity)
# =============================================================================


def _encode_smoke_prompts(
    recs: Sequence[dict[str, Any]],
    *,
    pad_id: int,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Encode deterministic prompt tokens in `--smoke` carrying explicit difficulty level signal
    and record-intrinsic variable lengths (so left-pad stripping is exercised without batch-order dependence)."""
    p_len_pad = 8
    bsz = len(recs)
    in_ids = torch.full((bsz, p_len_pad), pad_id, dtype=torch.long, device=device)
    in_attn = torch.zeros((bsz, p_len_pad), dtype=torch.long, device=device)
    for b_i, rec in enumerate(recs):
        lvl = int(rec.get("level", 3))
        h = sum((idx + 1) * ord(ch) for idx, ch in enumerate(str(rec["id"])))
        g = torch.Generator(device="cpu").manual_seed(100003 + h)
        rec_len = 6 if (h % 2 == 0) else 8
        toks = torch.randint(9, 30, (rec_len,), generator=g, dtype=torch.long)
        # First two real tokens encode level in {4..8} so a tiny smoke critic can predict E[R|prompt]
        toks[0] = 3 + lvl
        toks[1] = 3 + lvl
        in_ids[b_i, p_len_pad - rec_len :] = toks.to(device)
        in_attn[b_i, p_len_pad - rec_len :] = 1
    return in_ids, in_attn


def generate_singleturn_math_rollouts(
    model: nn.Module,
    lora_mods: list[DualLoRALinear],
    tokenizer: Any,
    batch_recs: Sequence[dict[str, Any]],
    *,
    group_size: int,
    max_new_tokens: int,
    temperature: float,
    pad_id: int,
    eos_ids: list[int],
    device: torch.device,
    is_smoke: bool,
    step_seed: int,
    gen_bs: int = 128,
) -> dict[str, Any]:
    """Generate single-turn MATH rollouts and right-repack every sequence (0 leading pad!)."""
    model.eval()
    torch.manual_seed(step_seed)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(step_seed)

    bsz = len(batch_recs)
    eos_t = torch.tensor(eos_ids, device=device, dtype=torch.long)

    seq_token_lists: list[list[int]] = []
    seq_act_masks: list[list[float]] = []
    seq_p_lens: list[int] = []
    rewards: list[float] = []
    truncated_flags: list[bool] = []
    levels: list[int] = []

    prompts_per_chunk = max(1, gen_bs // max(group_size, 1))

    with adapter_mode(lora_mods, "actor"), torch.no_grad():
        for p0 in range(0, bsz, prompts_per_chunk):
            sub_recs = batch_recs[p0 : p0 + prompts_per_chunk]
            if is_smoke:
                in_ids, in_attn = _encode_smoke_prompts(sub_recs, pad_id=pad_id, device=device)
                p_len_pad = int(in_ids.shape[1])
            else:
                enc = tokenizer([r["prompt"] for r in sub_recs], return_tensors="pt", padding=True).to(device)
                in_ids, in_attn = enc["input_ids"], enc["attention_mask"]
                p_len_pad = int(in_ids.shape[1])

            gen_kwargs: dict[str, Any] = {
                "input_ids": in_ids,
                "attention_mask": in_attn,
                "do_sample": (temperature > 0.0),
                "max_new_tokens": max_new_tokens,
                "num_return_sequences": group_size,
                "pad_token_id": pad_id,
                "eos_token_id": eos_ids if len(eos_ids) > 1 else eos_ids[0],
            }
            if temperature > 0.0:
                gen_kwargs["temperature"] = max(temperature, 1e-5)
                gen_kwargs["top_p"] = 0.95
            else:
                gen_kwargs["temperature"] = None
                gen_kwargs["top_p"] = None
                gen_kwargs["top_k"] = None

            gen_out = model.generate(**gen_kwargs)
            n_sub = gen_out.shape[0]
            for i in range(n_sub):
                b_local = i // group_size
                rec = sub_recs[b_local]
                lvl = int(rec.get("level", 3))
                pm = in_attn[b_local].bool()
                p_toks = in_ids[b_local][pm].tolist()
                rt = gen_out[i, p_len_pad:]
                hits = torch.isin(rt, eos_t).nonzero(as_tuple=False)
                if hits.numel() > 0:
                    is_tr = False
                    rlen = int(hits[0].item()) + 1
                else:
                    is_tr = True
                    rlen = max(1, int((rt != pad_id).sum().item()))
                r_toks = rt[:rlen].tolist() or [eos_ids[0]]

                full_toks = p_toks + r_toks
                act_m = [0.0] * len(p_toks) + [1.0] * len(r_toks)
                if is_smoke:
                    # Level-dependent heterogeneous solve rate + response-token dependence
                    thresh = {1: 85, 2: 70, 3: 50, 4: 30, 5: 15}.get(lvl, 50)
                    tok_score = (sum(r_toks) * 29 + r_toks[-1] * 17 + (i % group_size) * 19) % 100
                    rew = 1.0 if tok_score < thresh else 0.0
                else:
                    txt = tokenizer.decode(r_toks, skip_special_tokens=True)
                    g_val = rec.get("gold", float("nan"))
                    g_num = float(g_val) if isinstance(g_val, (int, float)) and not math.isnan(float(g_val)) else None
                    rew = verify_math_answer_v2(txt, str(rec.get("gold_str", "")), g_num, is_truncated=is_tr)
                seq_token_lists.append(full_toks)
                seq_act_masks.append(act_m)
                seq_p_lens.append(len(p_toks))
                rewards.append(float(rew))
                truncated_flags.append(bool(is_tr))
                levels.append(lvl)

    gen_ids, full_attn, action_mask, val_mask, lengths = repack_right_padded(
        seq_token_lists, seq_act_masks, seq_p_lens, pad_id=pad_id, device=device
    )
    return {
        "gen_ids": gen_ids,
        "full_attn": full_attn,
        "action_mask": action_mask,
        "val_mask": val_mask,
        "p_lens": seq_p_lens,
        "lengths": lengths,
        "rewards": rewards,
        "truncated": truncated_flags,
        "levels": levels,
        "seq_token_lists": seq_token_lists,
        "seq_act_masks": seq_act_masks,
    }


def slice_rollout_repacked(
    roll: dict[str, Any],
    start: int,
    end: int,
    *,
    pad_id: int,
    device: torch.device,
) -> dict[str, Any]:
    """Extract `[start:end]` trajectories from a larger rollout and right-repack cleanly."""
    sub_toks = roll["seq_token_lists"][start:end]
    sub_act = roll["seq_act_masks"][start:end]
    sub_pl = roll["p_lens"][start:end]
    gen_ids, full_attn, action_mask, val_mask, lengths = repack_right_padded(
        sub_toks, sub_act, sub_pl, pad_id=pad_id, device=device
    )
    return {
        "gen_ids": gen_ids,
        "full_attn": full_attn,
        "action_mask": action_mask,
        "val_mask": val_mask,
        "p_lens": sub_pl,
        "lengths": lengths,
        "rewards": roll["rewards"][start:end],
        "truncated": roll["truncated"][start:end],
        "levels": roll["levels"][start:end],
    }


# =============================================================================
# 7. Advantage Computation & Zero-Extra-Forward U-Stein Controller
# =============================================================================


def compute_batch_advantages_g3_s2(
    values_all: torch.Tensor | None,
    roll: dict[str, Any],
    arm: str,
    *,
    group_size: int,
    gae_lam: float = 0.95,
    ebpo_baseline: EBPOCriticFreeWelfordBaseline | None = None,
) -> tuple[torch.Tensor, torch.Tensor | None, torch.Tensor | None, torch.Tensor | None, dict[str, float]]:
    """Compute RAW UNNORMALIZED `(adv_arm, adv_mc, adv_est, ret_critic, audit)`.

    - Critic-free arms (`mc_100`, `zeng2025_criticfree_js`, `ebpo2026_criticfree_welford`):
      Assert `values_all is None`! Return `(adv_arm_raw, None, None, None, audit)`.
    - Critic-using arms (`gae_095`, `ustein_v2_insample`, `ustein_v2_strict_crossfit`):
      All share identical decoupled MC critic target `ret_critic = R` (`lam_v = 1.0`).
      `ustein_v2_*` blends unbiased `A_MC (lam=1.0)` with `A_GAE (lam=0.95)` (exact match to
      `gae_095`, zero base-estimator confound!).
    """
    amask = roll["action_mask"]
    dev = amask.device
    n_seq, seq_m1 = amask.shape
    lengths = roll["lengths"]
    p_lens = roll["p_lens"]
    rewards = roll["rewards"]

    if arm in CRITIC_FREE_ARMS:
        assert values_all is None, f"Critic-free arm '{arm}' must receive values_all=None!"
        if arm == "mc_100":
            adv_seq, diag = compute_mc100_prompt_group_advantages(rewards, group_size)
        elif arm == "zeng2025_criticfree_js":
            adv_seq, diag = compute_zeng2025_criticfree_js_advantages(rewards, group_size)
        elif arm == "ebpo2026_criticfree_welford":
            assert ebpo_baseline is not None
            adv_seq, diag = ebpo_baseline.compute_advantages(rewards, group_size)
        else:
            raise ValueError(f"Unknown critic-free arm: {arm}")

        adv_seq_t = torch.from_numpy(adv_seq.astype(np.float32)).to(dev).unsqueeze(1)
        adv_arm_raw = adv_seq_t * amask
        return adv_arm_raw, None, None, None, diag

    # Critic-using arms (`gae_095`, `ustein_v2_insample`, `ustein_v2_strict_crossfit`)
    assert values_all is not None, f"Critic-using arm '{arm}' requires values_all!"
    v_np = values_all.detach().float().cpu().numpy()

    adv_arm_out = np.zeros((n_seq, seq_m1), dtype=np.float32)
    adv_mc_out = np.zeros((n_seq, seq_m1), dtype=np.float32)
    adv_est_out = np.zeros((n_seq, seq_m1), dtype=np.float32)
    ret_critic_out = np.zeros((n_seq, seq_m1), dtype=np.float32)

    val_preds: list[float] = []
    val_targets: list[float] = []

    for i in range(n_seq):
        p_l = p_lens[i]
        rlen = lengths[i]
        v_seq = v_np[i, p_l - 1 : p_l - 1 + rlen].astype(np.float64)
        rew = float(rewards[i])

        adv_mc, _ = compute_gae_sequence(v_seq, rew, 1.0)
        adv_gae, _ = compute_gae_sequence(v_seq, rew, gae_lam)
        ret_use = np.full(rlen, rew, dtype=np.float64)

        adv_arm_out[i, p_l - 1 : p_l - 1 + rlen] = adv_gae.astype(np.float32)
        adv_mc_out[i, p_l - 1 : p_l - 1 + rlen] = adv_mc.astype(np.float32)
        adv_est_out[i, p_l - 1 : p_l - 1 + rlen] = adv_gae.astype(np.float32)
        ret_critic_out[i, p_l - 1 : p_l - 1 + rlen] = ret_use.astype(np.float32)

        val_preds.extend(v_seq.tolist())
        val_targets.extend([rew] * rlen)

    critic_r2 = compute_true_r2(np.asarray(val_targets, dtype=np.float64), np.asarray(val_preds, dtype=np.float64))
    h = compute_prompt_heterogeneity_stats(rewards, group_size)
    audit: dict[str, float] = {
        "critic_r2": round(critic_r2, 5),
        "batch_mu_glob": round(h["mu_glob"], 5),
        "between_prompt_var": round(h["var_bar_r"], 6),
        "within_prompt_var": round(h["mean_within_var"], 6),
        "unbiased_between_var": round(h["unbiased_between_var"], 6),
        "frac_zero_var_prompts": round(h["frac_zero_var_prompts"], 4),
    }
    return (
        torch.from_numpy(adv_arm_out).to(dev),
        torch.from_numpy(adv_mc_out).to(dev),
        torch.from_numpy(adv_est_out).to(dev),
        torch.from_numpy(ret_critic_out).to(dev),
        audit,
    )


def run_ustein_controller_g3_s2(
    arm: str,
    model: nn.Module,
    lora_mods: list[DualLoRALinear],
    actor_params: list[nn.Parameter],
    opt_actor: torch.optim.Optimizer,
    roll: dict[str, Any],
    adv_mc_raw: torch.Tensor,
    adv_est_raw: torch.Tensor,
    *,
    batch_prompts: int,
    group_size: int,
    K_shards: int,
    ema_state: dict[str, Any],
    t_min: float = T_MIN_FLOOR,
    lm_chunk_tokens: int = 1024,
) -> tuple[torch.Tensor, torch.Tensor, dict[str, float]]:
    """Run exact U-Stein RL v2 (`ustein_v2_insample` or FIXED `ustein_v2_strict_crossfit`) on PPO
    Epoch 0 (ratio == 1), reusing the shard forward for `old_lp_all` and freeing ALL transient
    Welford buffers (`~7P`) strictly before returning."""
    gen_ids = roll["gen_ids"]
    full_attn = roll["full_attn"]
    amask = roll["action_mask"]
    n_seq, seq_m1 = amask.shape
    dev = gen_ids.device
    total_dim = sum(int(p.numel()) for p in actor_params)

    assert K_shards >= 4 and K_shards % 2 == 0, f"K_shards must be even >= 4, got {K_shards}"
    shard_ranges: list[tuple[int, int]] = []
    if batch_prompts >= K_shards:
        p_per_sh = batch_prompts // K_shards
        for k_i in range(K_shards):
            p_s = k_i * p_per_sh
            p_e = batch_prompts if k_i == K_shards - 1 else (k_i + 1) * p_per_sh
            shard_ranges.append((p_s * group_size, p_e * group_size))
    else:
        s_per_sh = max(1, n_seq // K_shards)
        for k_i in range(K_shards):
            s_s = k_i * s_per_sh
            s_e = n_seq if k_i == K_shards - 1 else (k_i + 1) * s_per_sh
            shard_ranges.append((s_s, s_e))

    adv_delta_raw = adv_est_raw - adv_mc_raw
    old_lp_all = torch.zeros((n_seq, seq_m1), device=dev, dtype=torch.float32)

    early_mask, late_mask = build_horizon_strata_masks(
        amask, early_frac=0.15, time_dim=1, lengths=roll["lengths"], prompt_lens=roll["p_lens"]
    )
    m_flat, metric_info = compute_flat_adamw_metric(actor_params, opt_actor, metric_mode="damp_p2")
    metric_active = bool(metric_info["has_state"])

    # Transient ~7P FP32 buffers (mean_r/mean_d x 2 + tmp_r + tmp_d + m_flat); deleted before PPO!
    tmp_r = torch.zeros(total_dim, device=dev, dtype=torch.float32)
    tmp_d = torch.zeros(total_dim, device=dev, dtype=torch.float32)
    wf_e = FastFlatWelfordAccumulator(total_dim, dev)
    wf_l = FastFlatWelfordAccumulator(total_dim, dev)

    model.train()

    def _process_shards_into_welford(shard_indices: Sequence[int], denom_e: float, denom_l: float) -> None:
        with adapter_mode(lora_mods, "actor"):
            for k_i in shard_indices:
                s0, s1 = shard_ranges[k_i]
                ids_k = gen_ids[s0:s1, :-1]
                att_k = full_attn[s0:s1, :-1]
                tgt_k = gen_ids[s0:s1, 1:]
                pos_k = _make_position_ids(ids_k)
                mk_all = amask[s0:s1]
                mk_e = early_mask[s0:s1]
                mk_l = late_mask[s0:s1]

                h_last = model.model(
                    input_ids=ids_k, attention_mask=att_k, position_ids=pos_k, use_cache=False
                ).last_hidden_state
                lp_k, sel_k, g_nll_k = compute_active_lm_head_lp_and_gnll(
                    model, h_last, tgt_k, mk_all, lm_chunk_tokens=lm_chunk_tokens
                )
                old_lp_all[s0:s1] = lp_k

                amc_k = adv_mc_raw[s0:s1].detach()
                adel_k = adv_delta_raw[s0:s1].detach()

                nz_e = (mk_e > 0.5).nonzero(as_tuple=False)
                max_e = int(nz_e[:, 1].max().item()) + 1 if nz_e.numel() > 0 else 0
                if max_e > 0 and (max_e % 128 == 64):
                    max_e = min(seq_m1, max_e + 1)

                if 0 < max_e < int(0.45 * seq_m1):
                    c_lr = (mk_l * amc_k) / denom_l
                    c_ld = (mk_l * adel_k) / denom_l
                    backward_from_active_gnll(h_last, sel_k, g_nll_k, c_lr, actor_params, tmp_r, retain_graph=True)
                    backward_from_active_gnll(h_last, sel_k, g_nll_k, c_ld, actor_params, tmp_d, retain_graph=False)
                    wf_l.accumulate_inplace(tmp_r, tmp_d, m_flat)

                    sel_e_full = sel_k[:, :max_e]
                    col_idx = torch.arange(seq_m1, device=dev).unsqueeze(0).expand_as(sel_k)
                    g_nll_e_act = g_nll_k[col_idx[sel_k] < max_e]
                    del h_last, g_nll_k, col_idx

                    h_e = model.model(
                        input_ids=ids_k[:, :max_e],
                        attention_mask=att_k[:, :max_e],
                        position_ids=pos_k[:, :max_e],
                        use_cache=False,
                    ).last_hidden_state

                    c_er = (mk_e[:, :max_e] * amc_k[:, :max_e]) / denom_e
                    c_ed = (mk_e[:, :max_e] * adel_k[:, :max_e]) / denom_e
                    backward_from_active_gnll(h_e, sel_e_full, g_nll_e_act, c_er, actor_params, tmp_r, retain_graph=True)
                    backward_from_active_gnll(h_e, sel_e_full, g_nll_e_act, c_ed, actor_params, tmp_d, retain_graph=False)
                    wf_e.accumulate_inplace(tmp_r, tmp_d, m_flat)
                    del h_e, g_nll_e_act
                else:
                    c_er = (mk_e * amc_k) / denom_e
                    c_ed = (mk_e * adel_k) / denom_e
                    c_lr = (mk_l * amc_k) / denom_l
                    c_ld = (mk_l * adel_k) / denom_l
                    backward_from_active_gnll(h_last, sel_k, g_nll_k, c_er, actor_params, tmp_r, retain_graph=True)
                    backward_from_active_gnll(h_last, sel_k, g_nll_k, c_ed, actor_params, tmp_d, retain_graph=True)
                    wf_e.accumulate_inplace(tmp_r, tmp_d, m_flat)

                    backward_from_active_gnll(h_last, sel_k, g_nll_k, c_lr, actor_params, tmp_r, retain_graph=True)
                    backward_from_active_gnll(h_last, sel_k, g_nll_k, c_ld, actor_params, tmp_d, retain_graph=False)
                    wf_l.accumulate_inplace(tmp_r, tmp_d, m_flat)
                    del h_last, g_nll_k

    if arm == "ustein_v2_insample":
        denom_e = max(float(early_mask.sum().item()) / float(K_shards), 1.0)
        denom_l = max(float(late_mask.sum().item()) / float(K_shards), 1.0)
        _process_shards_into_welford(list(range(K_shards)), denom_e, denom_l)
        raw_e = wf_e.finalize(m_flat)
        raw_l = wf_l.finalize(m_flat)
        del wf_e, wf_l, tmp_r, tmp_d, m_flat

        st_e = ema_state["early"].update_and_weight(raw_e, metric_active=metric_active)
        st_l = ema_state["late"].update_and_weight(raw_l, metric_active=metric_active)
        _, adv_norm = blend_advantages_unconfounded(
            adv_mc_raw, adv_est_raw, amask,
            w_early=st_e["w"], w_late=st_l["w"],
            early_mask=early_mask, late_mask=late_mask,
        )
        ctrl_log = {
            "w_early": round(st_e["w"], 4),
            "w_late": round(st_l["w"], 4),
            "U12_early": round(st_e["raw_U12"], 6),
            "U12_late": round(st_l["raw_U12"], 6),
            "U12_z_early": round(st_e["U12_z"], 3),
            "U12_z_late": round(st_l["U12_z"], 3),
            "B2_z_early": round(st_e["B2_z"], 3),
            "B2_z_late": round(st_l["B2_z"], 3),
            "same_batch_cos_early": round(st_e["same_batch_cos_euc"], 4),
            "same_batch_cos_p2_early": round(st_e["same_batch_cos_metric"], 4),
            "metric_active": 1.0 if metric_active else 0.0,
        }
        return adv_norm, old_lp_all, ctrl_log

    if arm == "ustein_v2_strict_crossfit":
        half_k = K_shards // 2
        fold_a_idx = list(range(0, half_k))
        fold_b_idx = list(range(half_k, K_shards))
        a_start, a_end = shard_ranges[0][0], shard_ranges[half_k - 1][1]
        b_start, b_end = shard_ranges[half_k][0], shard_ranges[K_shards - 1][1]

        # Fold A: strictly shards 0..(K/2 - 1), using ONLY Fold A's token denominator
        denom_e_a = max(float(early_mask[a_start:a_end].sum().item()) / float(half_k), 1.0)
        denom_l_a = max(float(late_mask[a_start:a_end].sum().item()) / float(half_k), 1.0)
        _process_shards_into_welford(fold_a_idx, denom_e_a, denom_l_a)
        raw_e_a = wf_e.finalize(m_flat)
        raw_l_a = wf_l.finalize(m_flat)

        # Reuse exact same transient Welford buffers in-place for Fold B
        wf_e.reset()
        wf_l.reset()
        denom_e_b = max(float(early_mask[b_start:b_end].sum().item()) / float(half_k), 1.0)
        denom_l_b = max(float(late_mask[b_start:b_end].sum().item()) / float(half_k), 1.0)
        _process_shards_into_welford(fold_b_idx, denom_e_b, denom_l_b)
        raw_e_b = wf_e.finalize(m_flat)
        raw_l_b = wf_l.finalize(m_flat)
        del wf_e, wf_l, tmp_r, tmp_d, m_flat

        st_e_a = ema_state["fold_a"]["early"].update_and_weight_x3(
            raw_e_a, metric_active=metric_active, k_apply=half_k, t_min=t_min
        )
        st_l_a = ema_state["fold_a"]["late"].update_and_weight_x3(
            raw_l_a, metric_active=metric_active, k_apply=half_k, t_min=t_min
        )
        st_e_b = ema_state["fold_b"]["early"].update_and_weight_x3(
            raw_e_b, metric_active=metric_active, k_apply=half_k, t_min=t_min
        )
        st_l_b = ema_state["fold_b"]["late"].update_and_weight_x3(
            raw_l_b, metric_active=metric_active, k_apply=half_k, t_min=t_min
        )

        # Strictly INDEPENDENT per-fold advantage normalization (0.0 cross-fold coupling!)
        w_e_a, w_l_a = float(st_e_a["w"]), float(st_l_a["w"])
        w_e_b, w_l_b = float(st_e_b["w"]), float(st_l_b["w"])

        _, adv_norm_a = blend_advantages_unconfounded(
            adv_mc_raw[a_start:a_end],
            adv_est_raw[a_start:a_end],
            amask[a_start:a_end],
            w_early=w_e_b,
            w_late=w_l_b,
            early_mask=early_mask[a_start:a_end],
            late_mask=late_mask[a_start:a_end],
        )
        _, adv_norm_b = blend_advantages_unconfounded(
            adv_mc_raw[b_start:b_end],
            adv_est_raw[b_start:b_end],
            amask[b_start:b_end],
            w_early=w_e_a,
            w_late=w_l_a,
            early_mask=early_mask[b_start:b_end],
            late_mask=late_mask[b_start:b_end],
        )
        adv_norm = torch.zeros_like(adv_mc_raw)
        adv_norm[a_start:a_end] = adv_norm_a
        adv_norm[b_start:b_end] = adv_norm_b

        ctrl_log = {
            "w_early": round(0.5 * (w_e_a + w_e_b), 4),
            "w_late": round(0.5 * (w_l_a + w_l_b), 4),
            "w_early_foldA": round(w_e_a, 4),
            "w_early_foldB": round(w_e_b, 4),
            "w_late_foldA": round(w_l_a, 4),
            "w_late_foldB": round(w_l_b, 4),
            "U12_early": round(0.5 * (st_e_a["raw_U12"] + st_e_b["raw_U12"]), 6),
            "U12_late": round(0.5 * (st_l_a["raw_U12"] + st_l_b["raw_U12"]), 6),
            "metric_active": 1.0 if metric_active else 0.0,
        }
        return adv_norm, old_lp_all, ctrl_log

    raise ValueError(f"Unsupported U-Stein arm: {arm}")


def summarize_math_rollout(roll: dict[str, Any], *, include_flags: bool = False) -> dict[str, Any]:
    r = np.asarray(roll["rewards"], dtype=np.float64)
    ln = np.asarray(roll["lengths"], dtype=np.float64)
    tr = np.asarray(roll["truncated"], dtype=np.float64)
    lvls = np.asarray(roll["levels"], dtype=np.int64)
    n_tot = int(r.size)
    n_corr = int(np.sum(r >= 0.5))
    ci_lo, ci_hi = wilson_ci95(n_corr, n_tot)

    by_lvl: dict[str, float] = {}
    for lvl in MATH_LEVELS:
        m = lvls == lvl
        if m.any():
            by_lvl[f"L{lvl}"] = round(float(r[m].mean()), 5)

    out: dict[str, Any] = {
        "accuracy": round(float(r.mean()), 5) if n_tot > 0 else 0.0,
        "pass_at_1": round(float(r.mean()), 5) if n_tot > 0 else 0.0,
        "n_correct": n_corr,
        "n_eval": n_tot,
        "wilson_ci95": [round(ci_lo, 5), round(ci_hi, 5)],
        "mean_length": round(float(ln.mean()), 2) if n_tot > 0 else 0.0,
        "truncation_rate": round(float(tr.mean()), 5) if n_tot > 0 else 0.0,
        "pass_at_1_by_level": by_lvl,
    }
    if include_flags:
        out["eval_correct_flags"] = [int(x >= 0.5) for x in r.tolist()]
    return out


# =============================================================================
# 8. Built-In Verification Suite (`run_g3_s2_unit_tests`)
# =============================================================================


def run_g3_s2_unit_tests(seed: int = 42) -> dict[str, Any]:
    """Comprehensive unit-test suite proving EVERY G3-S2 invariant before any GPU dollar is spent:
      1. Exact `crossfit_fold_isolation_max_diff == 0.0` (both Fold A and Fold B directions!).
      2. Faithful critic-free `zeng2025_criticfree_js`, `ebpo2026_criticfree_welford`, & `mc_100`
         zero-critic-usage enforcement + exact shrinkage behavior on heterogeneous vs homogeneous groups.
      3. Strictly zero prompt overlap across warm-start train `[0:48]`, warm-start val `[48:64]`,
         RL train `[64:224]`, eval (`256`), and all `500` MATH-500 test problems (+ negative leak test!).
      4. Flat Welford vs reference `ustein_v2`, bypassed `lm_head` Jacobian, causal prefix slice,
         Hopper `L % 128 != 64` guard, exact McNemar + bootstrap CI, true unclipped R^2, MATH verifier v2.
    """
    t0 = time.perf_counter()
    ustein_rcpt = run_ustein_unit_tests(seed=seed)

    # ---- Test 1: Flat Welford matches StreamingWelfordUStein under Damp(P^{-2}) ----
    torch.manual_seed(seed)
    p1 = nn.Parameter(torch.randn(16, 8))
    p2 = nn.Parameter(torch.randn(32))
    params = [p1, p2]
    opt = torch.optim.AdamW(params, lr=1e-3)
    p1.grad = torch.randn_like(p1) * 100.0
    p2.grad = torch.randn_like(p2) * 0.01
    opt.step()
    opt.zero_grad(set_to_none=True)

    ref_wf = StreamingWelfordUStein(params)
    ref_ms = compute_adamw_metric_stats(params, opt, metric_mode="damp_p2")
    m_flat, fast_ms = compute_flat_adamw_metric(params, opt, metric_mode="damp_p2")
    assert fast_ms["has_state"] and abs(fast_ms["rms_s"] - ref_ms["rms_s"]) < 1e-4

    P = sum(p.numel() for p in params)
    fast_wf = FastFlatWelfordAccumulator(P, torch.device("cpu"))
    for _k in range(8):
        r_vecs = [torch.randn_like(p) for p in params]
        d_vecs = [torch.randn_like(p) for p in params]
        ref_wf.accumulate_shard_vectors(r_vecs, d_vecs, opt, ref_ms)
        r_f = torch.cat([x.reshape(-1) for x in r_vecs]).float()
        d_f = torch.cat([x.reshape(-1) for x in d_vecs]).float()
        fast_wf.accumulate_inplace(r_f, d_f, m_flat)

    s_ref = ref_wf.finalize(opt, ref_ms)
    s_fast = fast_wf.finalize(m_flat)
    max_wf_rel = max(
        abs(s_fast[key] - s_ref[key]) / max(abs(s_ref[key]), 1e-8)
        for key in ("V_ref", "V_delta", "C", "B2", "U12", "S_rr", "S_dd", "S_rd")
    )
    assert max_wf_rel < 1e-4, f"Flat Welford mismatch: {max_wf_rel}"

    # ---- Test 2: Bypassed lm_head Jacobian + Prefix Slice + Exact Cross-Fit Fold Isolation == 0.0 ----
    tiny_m, _pad_id, _ = build_smoke_qwen2(seed)
    a_params, c_lora_params, l_mods = inject_dual_lora(tiny_m, r_actor=4, alpha_actor=8.0, r_critic=4, alpha_critic=8.0)
    vh_tiny = LinearValueHead(int(tiny_m.config.hidden_size))
    c_snap = snapshot_params_cpu(c_lora_params + list(vh_tiny.parameters()))
    with torch.no_grad():
        for m in l_mods:
            m.actor_B.normal_(0.0, 0.05)

    ids = torch.randint(3, 30, (4, 25), dtype=torch.long)
    att = torch.ones_like(ids)
    amask = torch.zeros((4, 24), dtype=torch.float32)
    amask[:, 6:22] = 1.0
    coeff = torch.randn((4, 24), dtype=torch.float32) * amask

    for p in a_params:
        p.grad = None
    lp_naive = forward_actor_logp(tiny_m, l_mods, ids[:, :-1], att[:, :-1], ids[:, 1:], mode="actor", need_grad=True)
    (-(lp_naive * coeff).sum()).backward()
    g_naive = torch.cat([p.grad.detach().reshape(-1).float() for p in a_params])

    for p in a_params:
        p.grad = None
    pos = _make_position_ids(ids[:, :-1])
    with adapter_mode(l_mods, "actor"):
        h_last = tiny_m.model(input_ids=ids[:, :-1], attention_mask=att[:, :-1], position_ids=pos, use_cache=False).last_hidden_state
        lp_fast, sel_f, g_nll_f = compute_active_lm_head_lp_and_gnll(tiny_m, h_last, ids[:, 1:], amask, lm_chunk_tokens=16)
        g_fast = torch.zeros(g_naive.shape[0], dtype=torch.float32)
        backward_from_active_gnll(h_last, sel_f, g_nll_f, coeff, a_params, g_fast, retain_graph=False)
    lp_err = float((lp_fast[amask > 0.5] - lp_naive.detach()[amask > 0.5]).abs().max().item())
    grad_err = float((g_fast - g_naive).abs().max().item())
    assert lp_err < 1e-5 and grad_err < 1e-4, f"Bypassed lm_head mismatch: lp={lp_err}, grad={grad_err}"

    # Causal prefix slice + controller end-to-end + strict cross-fit isolation (both Fold A & Fold B!)
    ids_long = torch.randint(3, 30, (8, 51), dtype=torch.long)
    att_long = torch.ones_like(ids_long)
    amask_long = torch.zeros((8, 50), dtype=torch.float32)
    amask_long[:, 3:49] = 1.0  # triggers < 0.45 * seq_m1 causal prefix branch!
    roll_long = {
        "gen_ids": ids_long, "full_attn": att_long, "action_mask": amask_long,
        "p_lens": [4] * 8, "lengths": [46] * 8,
    }
    amc_l = torch.randn((8, 50), dtype=torch.float32) * amask_long
    aest_l = torch.randn((8, 50), dtype=torch.float32) * amask_long
    opt_tiny = torch.optim.AdamW(a_params, lr=1e-3)
    for p in a_params:
        p.grad = torch.randn_like(p) * 0.1
    opt_tiny.step()
    opt_tiny.zero_grad(set_to_none=True)

    ema_ins = {"early": StratumEMAState(), "late": StratumEMAState()}
    adv_ins, oldlp_ins, clog_ins = run_ustein_controller_g3_s2(
        "ustein_v2_insample", tiny_m, l_mods, a_params, opt_tiny, roll_long, amc_l, aest_l,
        batch_prompts=4, group_size=2, K_shards=4, ema_state=ema_ins, lm_chunk_tokens=32,
    )
    assert torch.isfinite(adv_ins).all() and torch.isfinite(oldlp_ins).all()
    assert 0.0 <= clog_ins["w_early"] <= 1.0 and 0.0 <= clog_ins["w_late"] <= 1.0
    lp_ref_long = forward_actor_logp(tiny_m, l_mods, ids_long[:, :-1], att_long[:, :-1], ids_long[:, 1:], mode="actor", need_grad=False)
    oldlp_err = float((oldlp_ins[amask_long > 0.5] - lp_ref_long[amask_long > 0.5]).abs().max().item())
    assert oldlp_err < 1e-5, f"Reused old_lp mismatch: {oldlp_err}"

    # Perturb Fold B (with Fold B delta=0 so held-out Fold B weight is fixed 0.0) -> Fold A diff == 0.0!
    amc_cf1, aest_cf1 = amc_l.clone(), aest_l.clone()
    aest_cf1[4:8] = amc_cf1[4:8]
    amc_cf2, aest_cf2 = amc_cf1.clone(), aest_cf1.clone()
    amc_cf2[4:8] = amc_cf2[4:8] * 50.0 + 100.0
    aest_cf2[4:8] = amc_cf2[4:8]

    def _fresh_cf_ema() -> dict[str, Any]:
        return {
            "fold_a": {"early": FlooredX3StratumEMAState(), "late": FlooredX3StratumEMAState()},
            "fold_b": {"early": FlooredX3StratumEMAState(), "late": FlooredX3StratumEMAState()},
        }

    adv_cf1, _, clog_cf1 = run_ustein_controller_g3_s2(
        "ustein_v2_strict_crossfit", tiny_m, l_mods, a_params, opt_tiny, roll_long, amc_cf1, aest_cf1,
        batch_prompts=4, group_size=2, K_shards=4, ema_state=_fresh_cf_ema(), lm_chunk_tokens=32,
    )
    adv_cf2, _, clog_cf2 = run_ustein_controller_g3_s2(
        "ustein_v2_strict_crossfit", tiny_m, l_mods, a_params, opt_tiny, roll_long, amc_cf2, aest_cf2,
        batch_prompts=4, group_size=2, K_shards=4, ema_state=_fresh_cf_ema(), lm_chunk_tokens=32,
    )
    assert clog_cf1["w_early_foldB"] == 0.0 and clog_cf1["w_late_foldB"] == 0.0
    assert clog_cf2["w_early_foldB"] == 0.0 and clog_cf2["w_late_foldB"] == 0.0
    fold_a_diff = float((adv_cf1[:4] - adv_cf2[:4]).abs().max().item())

    # Symmetric direction: perturb Fold A (with Fold A delta=0) -> Fold B diff == 0.0!
    amc_cf3, aest_cf3 = amc_l.clone(), aest_l.clone()
    aest_cf3[:4] = amc_cf3[:4]
    amc_cf4, aest_cf4 = amc_cf3.clone(), aest_cf3.clone()
    amc_cf4[:4] = amc_cf4[:4] * 37.0 - 80.0
    aest_cf4[:4] = amc_cf4[:4]
    adv_cf3, _, _ = run_ustein_controller_g3_s2(
        "ustein_v2_strict_crossfit", tiny_m, l_mods, a_params, opt_tiny, roll_long, amc_cf3, aest_cf3,
        batch_prompts=4, group_size=2, K_shards=4, ema_state=_fresh_cf_ema(), lm_chunk_tokens=32,
    )
    adv_cf4, _, _ = run_ustein_controller_g3_s2(
        "ustein_v2_strict_crossfit", tiny_m, l_mods, a_params, opt_tiny, roll_long, amc_cf4, aest_cf4,
        batch_prompts=4, group_size=2, K_shards=4, ema_state=_fresh_cf_ema(), lm_chunk_tokens=32,
    )
    fold_b_diff = float((adv_cf3[4:8] - adv_cf4[4:8]).abs().max().item())
    crossfit_fold_isolation_max_diff = max(fold_a_diff, fold_b_diff)
    assert crossfit_fold_isolation_max_diff == 0.0, (
        f"Cross-fold leak detected! fold_a_diff={fold_a_diff}, fold_b_diff={fold_b_diff}"
    )

    # ---- Test 3: Critic-Free Zero-Critic Enforcement + Exact Zeng & EBPO Shrinkage Behavior ----
    # 3a) Physical critic detachment + hard runtime guard against any critic call
    detach_critic_completely(l_mods, vh_tiny, torch.device("cpu"))
    n_crit_attached, crit_gpu_mib = measure_critic_footprint(l_mods, None)
    assert n_crit_attached == 0 and crit_gpu_mib == 0.0
    critic_blocked = False
    try:
        forward_critic_value(tiny_m, None, l_mods, ids[:, :-1], att[:, :-1], need_grad=False)
    except RuntimeError:
        critic_blocked = True
    assert critic_blocked, "Critic forward MUST fail when value_head=None!"
    adapter_blocked = False
    try:
        with adapter_mode(l_mods, "critic"):
            tiny_m.model(input_ids=ids[:, :-1], attention_mask=att[:, :-1], use_cache=False)
    except RuntimeError:
        adapter_blocked = True
    assert adapter_blocked, "DualLoRALinear critic mode MUST fail when critic is detached!"
    # Re-attach from snapshot cleanly
    vh_re, c_re = attach_critic_from_snapshot(l_mods, int(tiny_m.config.hidden_size), c_snap, torch.device("cpu"))
    assert len(c_re) == len(c_snap) and measure_critic_footprint(l_mods, vh_re)[0] > 0

    # 3b) Synthetic Homogeneous vs Heterogeneous prompt groups (Q=8, G=8)
    # Homogeneous: all 8 prompts have 4 ones and 4 zeros (bar_r_q = 0.5 exactly, s_q^2 = 4/7)
    r_homo_exact = ([1.0, 1.0, 1.0, 1.0, 0.0, 0.0, 0.0, 0.0] * 8)
    # Noisy homogeneous: 8 prompts with bar_r_q in {3/8, 4/8, 5/8, ...} (pure sampling noise, true tau2_between = 0)
    r_homo_noisy = (
        [1, 1, 1, 0, 0, 0, 0, 0] +  # 0.375
        [1, 1, 1, 1, 0, 0, 0, 0] +  # 0.500
        [1, 1, 1, 1, 1, 0, 0, 0] +  # 0.625
        [1, 1, 1, 1, 0, 0, 0, 0] +  # 0.500
        [1, 1, 1, 0, 0, 0, 0, 0] +  # 0.375
        [1, 1, 1, 1, 1, 0, 0, 0] +  # 0.625
        [1, 1, 1, 1, 0, 0, 0, 0] +  # 0.500
        [1, 1, 1, 1, 0, 0, 0, 0]    # 0.500
    )
    # Strongly heterogeneous (MATH L1..L5 mix): easy (1.0, 0.875), medium (0.5), hard (0.125, 0.0)
    r_hetero = (
        [1, 1, 1, 1, 1, 1, 1, 1] +  # 1.000 (L1)
        [1, 1, 1, 1, 1, 1, 1, 0] +  # 0.875 (L1)
        [1, 1, 1, 1, 1, 1, 1, 0] +  # 0.875 (L2)
        [1, 1, 1, 1, 0, 0, 0, 0] +  # 0.500 (L3)
        [1, 1, 1, 1, 0, 0, 0, 0] +  # 0.500 (L3)
        [1, 0, 0, 0, 0, 0, 0, 0] +  # 0.125 (L4)
        [1, 0, 0, 0, 0, 0, 0, 0] +  # 0.125 (L5)
        [0, 0, 0, 0, 0, 0, 0, 0]    # 0.000 (L5)
    )

    # Check MC-100 exact zero-sum per group
    adv_mc_het, _ = compute_mc100_prompt_group_advantages(r_hetero, group_size=8)
    assert float(np.abs(adv_mc_het.reshape(8, 8).sum(axis=1)).max()) < 1e-12

    # Check Zeng (arXiv:2511.03710) exact analytical formula + hetero vs homo separation
    adv_z_he, d_z_he = compute_zeng2025_criticfree_js_advantages(r_hetero, group_size=8)
    adv_z_hn, d_z_hn = compute_zeng2025_criticfree_js_advantages(r_homo_noisy, group_size=8)
    adv_z_hx, d_z_hx = compute_zeng2025_criticfree_js_advantages(r_homo_exact, group_size=8)

    # Hand-verify Zeng on r_hetero to < 1e-12
    rh_mat = np.asarray(r_hetero, dtype=np.float64).reshape(8, 8)
    rh_bar = rh_mat.mean(axis=1)
    rh_s2 = rh_mat.var(axis=1, ddof=1)
    rh_mu = float(rh_bar.mean())
    rh_ss = float(np.sum((rh_bar - rh_mu) ** 2))
    expected_w_js = max(0.0, min(1.0, 1.0 - 5.0 * float(np.mean(rh_s2 / 8.0)) / rh_ss))
    expected_b_z = (1.0 - expected_w_js) * rh_mu + expected_w_js * rh_bar
    expected_adv_z = (rh_mat - expected_b_z[:, None]).reshape(-1)
    zeng_formula_err = float(np.max(np.abs(adv_z_he - expected_adv_z)))
    assert zeng_formula_err < 1e-12, f"Zeng formula mismatch: {zeng_formula_err}"
    assert d_z_hx["zeng_w_js"] == 0.0, f"Exact homogeneous Zeng must pool (w_js=0), got {d_z_hx}"
    assert d_z_hn["zeng_w_js"] < 0.15, f"Noisy homogeneous Zeng should shrink strongly: {d_z_hn}"
    assert d_z_he["zeng_w_js"] > 0.85, f"Heterogeneous Zeng should preserve group means: {d_z_he}"
    assert d_z_he["zeng_w_js"] - d_z_hn["zeng_w_js"] > 0.70

    # Check EBPO (arXiv:2602.05165) exact analytical formula + hetero vs homo separation + cross-step Welford
    ebpo_he = EBPOCriticFreeWelfordBaseline(decay=EBPO_WELFORD_DECAY)
    adv_e_he, d_e_he = ebpo_he.compute_advantages(r_hetero, group_size=8)
    expected_tau2_glob = float(np.var(rh_bar, ddof=1))
    expected_v = float(np.mean(rh_s2 / 8.0))
    expected_tau2_bet = max(0.0, expected_tau2_glob - expected_v)
    expected_sq = rh_s2 / (8.0 * expected_tau2_bet + rh_s2)
    expected_adv_e = (rh_mat - ((1.0 - expected_sq) * rh_bar + expected_sq * rh_mu)[:, None]).reshape(-1)
    ebpo_formula_err = float(np.max(np.abs(adv_e_he - expected_adv_e)))
    assert ebpo_formula_err < 1e-12, f"EBPO formula mismatch: {ebpo_formula_err}"

    ebpo_hn = EBPOCriticFreeWelfordBaseline(decay=EBPO_WELFORD_DECAY)
    _, d_e_hn = ebpo_hn.compute_advantages(r_homo_noisy, group_size=8)
    assert d_e_hn["ebpo_tau2_between"] == 0.0, f"Homogeneous noisy EBPO must give tau2_between=0: {d_e_hn}"
    assert abs(d_e_hn["ebpo_mean_shrink"] - 1.0) < 1e-5, f"Homogeneous EBPO must shrink 1.0 to mu_glob: {d_e_hn}"
    assert d_e_he["ebpo_tau2_between"] > 0.12 and d_e_he["ebpo_mean_shrink"] < 0.20, f"Hetero EBPO mismatch: {d_e_he}"
    assert d_e_hn["ebpo_mean_shrink"] - d_e_he["ebpo_mean_shrink"] > 0.80

    # Cross-step Welford adaptation test: step 2 shifts reward mean upward from 0.5 to 0.75
    r_step2 = [1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 0.0, 0.0] * 8  # mean 0.75
    _, d_e_s2 = ebpo_he.compute_advantages(r_step2, group_size=8)
    expected_mu2 = (0.75 * 8.0 * 0.5 + 8.0 * 0.75) / (0.75 * 8.0 + 8.0)
    assert abs(d_e_s2["ebpo_mu_glob"] - expected_mu2) < 1e-5, f"EBPO step-2 Welford mu mismatch: {d_e_s2}"

    # Verify critic-free arms reject non-None values_all in compute_batch_advantages_g3_s2
    dummy_roll = {
        "action_mask": torch.ones((64, 10), dtype=torch.float32),
        "p_lens": [2] * 64,
        "lengths": [8] * 64,
        "rewards": list(r_hetero),
    }
    for cf_arm in CRITIC_FREE_ARMS:
        rejected = False
        try:
            compute_batch_advantages_g3_s2(
                torch.zeros((64, 10)), dummy_roll, cf_arm, group_size=8, ebpo_baseline=EBPOCriticFreeWelfordBaseline()
            )
        except AssertionError:
            rejected = True
        assert rejected, f"Critic-free arm {cf_arm} must assert values_all is None!"

    # ---- Test 4: Strictly Zero Prompt Overlap (Positive & Negative Leak Detection) ----
    syn_tr, syn_ev, syn_m500, _ = build_synthetic_hetero_math_splits(None, n_train=240, n_eval=256, seed=seed)
    disj_rcpt = verify_split_disjointness(syn_tr[0:48], syn_tr[48:64], syn_tr[64:224], syn_ev, syn_m500)
    assert disj_rcpt["disjointness_verified"] is True
    # Negative test: inject normalized-whitespace duplicate from ws_train into rl_train -> MUST raise AssertionError!
    leaked_rl = list(syn_tr[64:224])
    leaked_rl[0] = {**leaked_rl[0], "question": "  " + syn_tr[0]["question"].upper() + "  "}
    leak_caught = False
    try:
        verify_split_disjointness(syn_tr[0:48], syn_tr[48:64], leaked_rl, syn_ev, syn_m500)
    except AssertionError:
        leak_caught = True
    assert leak_caught, "verify_split_disjointness failed to catch a ws_train <-> rl_train prompt leak!"

    # ---- Test 5: Exact McNemar + Paired 95% Bootstrap CI + True R^2 + Hopper Guard + Verifier ----
    mc_10_0 = exact_mcnemar_test([1] * 10 + [0] * 10, [0] * 20)
    assert abs(mc_10_0["mcnemar_exact_p"] - (2.0 / 1024.0)) < 1e-12
    mc_6_4 = exact_mcnemar_test([1] * 6 + [0] * 4, [0] * 6 + [1] * 4)
    assert abs(mc_6_4["mcnemar_exact_p"] - (772.0 / 1024.0)) < 1e-12
    mc_5_5 = exact_mcnemar_test([1] * 5 + [0] * 5, [0] * 5 + [1] * 5)
    assert mc_5_5["mcnemar_exact_p"] == 1.0
    bs_pos = paired_bootstrap_ci([1] * 40 + [0] * 10, [0] * 25 + [1] * 15 + [0] * 10, n_boot=2000, seed=seed)
    assert bs_pos["ci95_low"] <= bs_pos["delta_a_minus_b"] <= bs_pos["ci95_high"] and bs_pos["ci95_excludes_zero"]

    assert abs(compute_true_r2(np.array([0.0, 1.0, 0.0, 1.0]), np.array([0.0, 1.0, 0.0, 1.0])) - 1.0) < 1e-12
    assert abs(compute_true_r2(np.array([0.0, 1.0, 0.0, 1.0]), np.array([0.5, 0.5, 0.5, 0.5])) - 0.0) < 1e-12
    assert abs(compute_true_r2(np.array([0.0, 1.0, 0.0, 1.0]), np.array([1.0, 0.0, 1.0, 0.0])) - (-3.0)) < 1e-12

    g65, a65, _, _, _ = repack_right_padded(
        [[5] * 65, [5] * 10], [[0.0] * 10 + [1.0] * 55, [0.0] * 4 + [1.0] * 6], [10, 4], pad_id=0, device=torch.device("cpu")
    )
    assert (g65.shape[1] - 1) % 128 != 64 and bool((a65[:, 0] == 1).all())

    x3_st = FlooredX3StratumEMAState()
    out_x3 = x3_st.update_and_weight_x3(
        {"K": 4.0, "V_ref": 1e-9, "V_delta": 0.0, "V_est": 1e-9, "C": -1e-7, "B2": 0.0, "U12": 1e-9,
         "same_batch_cos_euc": 1.0, "same_batch_cos_metric": 1.0},
        metric_active=True, k_apply=4, t_min=T_MIN_FLOOR,
    )
    assert out_x3["bar_Vd_floored"] >= T_MIN_FLOOR and 0.0 <= out_x3["w"] <= 1e-2

    assert verify_math_answer_v2("Therefore \\boxed{\\frac{3}{4}}.", "0.75", 0.75) == 1.0
    assert verify_math_answer_v2("Answer: \\boxed{\\left( 3, \\frac{\\pi}{2} \\right)}", "(3, \\frac{\\pi}{2})", None) == 1.0
    assert verify_math_answer_v2("Result \\boxed{42}", "42", 42.0, is_truncated=True) == 0.0

    return {
        "passed": True,
        "ustein_v2_core_tests": ustein_rcpt,
        "flat_welford_vs_ref_max_rel_err": round(max_wf_rel, 8),
        "bypassed_lm_head_grad_max_err": round(grad_err, 8),
        "reused_oldlp_max_err": round(oldlp_err, 8),
        "crossfit_fold_isolation_max_diff": crossfit_fold_isolation_max_diff,
        "zeng_formula_max_err": zeng_formula_err,
        "zeng_w_js_hetero": d_z_he["zeng_w_js"],
        "zeng_w_js_homo_noisy": d_z_hn["zeng_w_js"],
        "ebpo_formula_max_err": ebpo_formula_err,
        "ebpo_mean_shrink_hetero": d_e_he["ebpo_mean_shrink"],
        "ebpo_mean_shrink_homo_noisy": d_e_hn["ebpo_mean_shrink"],
        "critic_free_detachment_verified": True,
        "prompt_disjointness_and_leak_detector_verified": True,
        "mcnemar_and_bootstrap_verified": True,
        "true_r2_verified": True,
        "hopper_l_mod_128_guard_verified": True,
        "x3_tmin_floor_verified": True,
        "math_verifier_v2_verified": True,
        "elapsed_seconds": round(time.perf_counter() - t0, 4),
    }


# =============================================================================
# 9. Controlled Matched-Batch Peak VRAM Probe (Critic-Free vs Critic-Using vs U-Stein)
# =============================================================================


def run_matched_batch_vram_probe(
    model: nn.Module,
    hidden_size: int,
    lora_mods: list[DualLoRALinear],
    actor_params: list[nn.Parameter],
    actor_init_snap: list[torch.Tensor],
    critic_warm_snap: list[torch.Tensor],
    probe_roll: dict[str, Any],
    *,
    batch_prompts: int,
    group_size: int,
    K_shards: int,
    mb_size: int,
    mu_minibatches: int,
    lr_actor: float,
    lr_critic: float,
    beta_kl: float,
    gae_lam: float,
    device: torch.device,
) -> dict[str, Any]:
    """Controlled matched-batch peak VRAM probe on IDENTICAL rollout tensor contrasting:
      - `mc_100` (critic-free: critic detached, 0 critic VRAM / 0 critic optimizer)
      - `gae_095` (critic-using: Dual-LoRA + value head + opt_critic)
      - `ustein_v2_insample` & `ustein_v2_strict_crossfit` (live Damp(P^{-2}) flat Welford)."""
    if device.type != "cuda":
        return {
            "device": "cpu",
            "mc_100_criticfree_mib": 0.0,
            "gae_095_mib": 0.0,
            "ustein_v2_insample_mib": 0.0,
            "ustein_v2_strict_crossfit_mib": 0.0,
            "critic_overhead_gae_vs_mc100_mib": 0.0,
            "delta_insample_vs_gae_mib": 0.0,
            "delta_crossfit_vs_gae_mib": 0.0,
            "persistent_controller_vram_mib": 0.0,
            "adamw_exp_avg_sq_reused": True,
        }

    gen_ids = probe_roll["gen_ids"]
    full_attn = probe_roll["full_attn"]
    amask = probe_roll["action_mask"]
    vmask = probe_roll["val_mask"]
    n_seq = gen_ids.shape[0]
    clip_low, clip_high = 0.20, 0.28

    results: dict[str, float] = {}
    critic_param_mibs: dict[str, float] = {}

    for probe_arm in ("mc_100", "gae_095", "ustein_v2_insample", "ustein_v2_strict_crossfit"):
        uses_critic = probe_arm in CRITIC_USING_ARMS
        restore_params_cpu(actor_params, actor_init_snap)
        opt_a = torch.optim.AdamW(actor_params, lr=lr_actor, betas=(0.9, 0.999), weight_decay=0.0)

        value_head: LinearValueHead | None = None
        critic_params: list[nn.Parameter] = []
        opt_c: torch.optim.Optimizer | None = None
        if uses_critic:
            value_head, critic_params = attach_critic_from_snapshot(lora_mods, hidden_size, critic_warm_snap, device)
            opt_c = torch.optim.AdamW(critic_params, lr=lr_critic, betas=(0.9, 0.999), weight_decay=0.0)
        else:
            detach_critic_completely(lora_mods, None, device)

        n_cp, cp_mib = measure_critic_footprint(lora_mods, value_head)
        critic_param_mibs[probe_arm] = cp_mib
        if not uses_critic:
            assert n_cp == 0 and cp_mib == 0.0

        # Populate AdamW `exp_avg` + `exp_avg_sq` cleanly so steady-state VRAM & Damp(P^{-2}) are LIVE
        with torch.no_grad():
            for p in actor_params:
                p.grad = torch.full_like(p, 1e-4)
        opt_a.step()
        opt_a.zero_grad(set_to_none=True)
        restore_params_cpu(actor_params, actor_init_snap)
        if uses_critic and opt_c is not None:
            with torch.no_grad():
                for p in critic_params:
                    p.grad = torch.full_like(p, 1e-4)
            opt_c.step()
            opt_c.zero_grad(set_to_none=True)
            restore_params_cpu(critic_params, critic_warm_snap)

        ema_state: dict[str, Any] = {}
        if probe_arm == "ustein_v2_insample":
            ema_state = {"early": StratumEMAState(), "late": StratumEMAState()}
        elif probe_arm == "ustein_v2_strict_crossfit":
            ema_state = {
                "fold_a": {"early": FlooredX3StratumEMAState(), "late": FlooredX3StratumEMAState()},
                "fold_b": {"early": FlooredX3StratumEMAState(), "late": FlooredX3StratumEMAState()},
            }

        gc.collect()
        torch.cuda.empty_cache()
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()

        model.eval()
        if value_head is not None:
            value_head.eval()
        ref_parts, val_parts = [], []
        for m0 in range(0, n_seq, mb_size):
            m1 = min(n_seq, m0 + mb_size)
            ref_parts.append(
                forward_actor_logp(
                    model, lora_mods, gen_ids[m0:m1, :-1], full_attn[m0:m1, :-1], gen_ids[m0:m1, 1:],
                    mode="base", need_grad=False, active_mask_for_nodiff=amask[m0:m1],
                )
            )
            if uses_critic:
                val_parts.append(
                    forward_critic_value(model, value_head, lora_mods, gen_ids[m0:m1, :-1], full_attn[m0:m1, :-1], need_grad=False)
                )
        ref_lp_all = torch.cat(ref_parts, dim=0)
        vals_all = torch.cat(val_parts, dim=0) if uses_critic else None

        adv_arm_raw, adv_mc_raw, adv_est_raw, ret_critic, _ = compute_batch_advantages_g3_s2(
            vals_all, probe_roll, probe_arm, group_size=group_size, gae_lam=gae_lam
        )
        if probe_arm in ("ustein_v2_insample", "ustein_v2_strict_crossfit"):
            assert adv_mc_raw is not None and adv_est_raw is not None
            adv_norm, old_lp_all, _ = run_ustein_controller_g3_s2(
                probe_arm, model, lora_mods, actor_params, opt_a, probe_roll, adv_mc_raw, adv_est_raw,
                batch_prompts=batch_prompts, group_size=group_size, K_shards=K_shards, ema_state=ema_state,
            )
        else:
            old_parts = []
            for m0 in range(0, n_seq, mb_size):
                m1 = min(n_seq, m0 + mb_size)
                old_parts.append(
                    forward_actor_logp(
                        model, lora_mods, gen_ids[m0:m1, :-1], full_attn[m0:m1, :-1], gen_ids[m0:m1, 1:],
                        mode="actor", need_grad=False, active_mask_for_nodiff=amask[m0:m1],
                    )
                )
            old_lp_all = torch.cat(old_parts, dim=0)
            sel = amask > 0.5
            av = adv_arm_raw[sel]
            adv_norm = ((adv_arm_raw - av.mean()) / (av.std(unbiased=False) + 1e-6)) * amask

        eff_mu = min(mu_minibatches, max(1, n_seq // 2))
        chunk = list(range(0, n_seq, eff_mu))
        c_idx = torch.tensor(chunk, dtype=torch.long, device=device)
        tot_a = float(max(1.0, amask[c_idx].sum().item()))

        model.train()
        opt_a.zero_grad(set_to_none=True)
        for m0 in range(0, len(chunk), mb_size):
            sub_i = c_idx[m0 : min(len(chunk), m0 + mb_size)]
            lp_mb = forward_actor_logp(
                model, lora_mods, gen_ids[sub_i, :-1], full_attn[sub_i, :-1], gen_ids[sub_i, 1:],
                mode="actor", need_grad=True,
            )
            am_mb = amask[sub_i]
            ratio = torch.exp((lp_mb - old_lp_all[sub_i].detach()).clamp(-8.0, 8.0))
            surr = torch.minimum(ratio * adv_norm[sub_i].detach(), torch.clamp(ratio, 1.0 - clip_low, 1.0 + clip_high) * adv_norm[sub_i].detach())
            log_r = (ref_lp_all[sub_i].detach() - lp_mb).clamp(-20.0, 20.0)
            kl_tok = torch.exp(log_r) - log_r - 1.0
            loss_pi = -masked_where_zero(am_mb, surr).sum() / tot_a + beta_kl * masked_where_zero(am_mb, kl_tok).sum() / tot_a
            loss_pi.backward()
        nn.utils.clip_grad_norm_(actor_params, 1.0)
        opt_a.step()

        if uses_critic:
            assert value_head is not None and opt_c is not None and ret_critic is not None
            value_head.train()
            tot_v = float(max(1.0, vmask[c_idx].sum().item()))
            opt_c.zero_grad(set_to_none=True)
            for m0 in range(0, len(chunk), mb_size):
                sub_i = c_idx[m0 : min(len(chunk), m0 + mb_size)]
                v_mb = forward_critic_value(
                    model, value_head, lora_mods, gen_ids[sub_i, :-1], full_attn[sub_i, :-1], need_grad=True
                )
                vm_mb = vmask[sub_i]
                loss_v = 0.5 * masked_where_zero(vm_mb, (v_mb - ret_critic[sub_i].detach()) ** 2).sum() / tot_v
                loss_v.backward()
            nn.utils.clip_grad_norm_(critic_params, 1.0)
            opt_c.step()

        torch.cuda.synchronize()
        results[probe_arm] = round(float(torch.cuda.max_memory_allocated()) / (1024.0 ** 2), 2)
        del opt_a, opt_c, value_head, critic_params, ref_lp_all, vals_all, old_lp_all, adv_arm_raw, adv_mc_raw, adv_est_raw, ret_critic, adv_norm
        detach_critic_completely(lora_mods, None, device)

    restore_params_cpu(actor_params, actor_init_snap)
    return {
        "device": torch.cuda.get_device_name(0),
        "mc_100_criticfree_mib": results["mc_100"],
        "gae_095_mib": results["gae_095"],
        "ustein_v2_insample_mib": results["ustein_v2_insample"],
        "ustein_v2_strict_crossfit_mib": results["ustein_v2_strict_crossfit"],
        "critic_param_gpu_mib_by_probe_arm": critic_param_mibs,
        "critic_overhead_gae_vs_mc100_mib": round(results["gae_095"] - results["mc_100"], 2),
        "delta_insample_vs_gae_mib": round(results["ustein_v2_insample"] - results["gae_095"], 2),
        "delta_crossfit_vs_gae_mib": round(results["ustein_v2_strict_crossfit"] - results["gae_095"], 2),
        "persistent_controller_vram_mib": 0.0,
        "adamw_exp_avg_sq_reused": True,
    }


# =============================================================================
# 10. Main Heterogeneous MATH RLVR Benchmark Runner
# =============================================================================


def run_g3_s2_benchmark(
    model: nn.Module,
    hidden_size: int,
    lora_mods: list[DualLoRALinear],
    actor_params: list[nn.Parameter],
    actor_init_snap: list[torch.Tensor],
    critic_init_snap: list[torch.Tensor],
    tokenizer: Any,
    ws_train_recs: list[dict[str, Any]],
    ws_val_recs: list[dict[str, Any]],
    rl_train_recs: list[dict[str, Any]],
    eval_recs: list[dict[str, Any]],
    *,
    dataset_meta: dict[str, Any],
    steps: int,
    warmstart_steps: int,
    batch_prompts: int,
    group_size: int,
    K_shards: int,
    mu_minibatches: int,
    eval_every: int,
    mb_size: int,
    gen_bs: int,
    eval_gen_bs: int,
    lr_actor: float,
    lr_critic_warm: float,
    lr_critic: float,
    beta_kl: float,
    gae_lam: float,
    ebpo_decay: float,
    max_new_tokens: int,
    pad_id: int,
    eos_ids: list[int],
    device: torch.device,
    is_smoke: bool,
    seed: int,
    n_boot: int,
    arms_to_run: list[str],
    receipt: dict[str, Any],
    out_path: Path,
) -> dict[str, Any]:
    t_bench = time.perf_counter()
    clip_low, clip_high = 0.20, 0.28

    def _gen(recs: Sequence[dict[str, Any]], g_sz: int, temp: float, s_seed: int, g_bs: int = gen_bs) -> dict[str, Any]:
        return generate_singleturn_math_rollouts(
            model, lora_mods, tokenizer, recs,
            group_size=g_sz, max_new_tokens=max_new_tokens,
            temperature=temp, pad_id=pad_id, eos_ids=eos_ids, device=device,
            is_smoke=is_smoke, step_seed=s_seed, gen_bs=g_bs,
        )

    def _eval(eval_seed: int) -> dict[str, Any]:
        bs = len(eval_recs) if is_smoke else min(len(eval_recs), eval_gen_bs)
        n_ev = len(eval_recs)
        # Length-sort chunks to avoid long Asymptote prompts padding short prompts, then restore exact order!
        order = sorted(range(n_ev), key=lambda idx: len(eval_recs[idx]["prompt"]))
        rewards_out: list[float] = [0.0] * n_ev
        lengths_out: list[int] = [0] * n_ev
        trunc_out: list[bool] = [False] * n_ev
        levels_out: list[int] = [0] * n_ev
        for e0 in range(0, n_ev, bs):
            chunk_idx = order[e0 : e0 + bs]
            sub = [eval_recs[idx] for idx in chunk_idx]
            roll = _gen(sub, 1, 0.0, eval_seed + e0, g_bs=bs)
            for local_i, orig_i in enumerate(chunk_idx):
                rewards_out[orig_i] = roll["rewards"][local_i]
                lengths_out[orig_i] = roll["lengths"][local_i]
                trunc_out[orig_i] = roll["truncated"][local_i]
                levels_out[orig_i] = roll["levels"][local_i]
        return summarize_math_rollout(
            {"rewards": rewards_out, "lengths": lengths_out, "truncated": trunc_out, "levels": levels_out},
            include_flags=True,
        )

    # ---- Step 1: Shared Dedicated LoRA Critic Warm-Start on Strictly Disjoint [0:48] / [48:64] ----
    any_critic_arm = any(a in CRITIC_USING_ARMS for a in arms_to_run)
    restore_params_cpu(actor_params, actor_init_snap)
    warm_train_r2 = 0.0
    warm_val_r2 = 0.0
    warm_r2_hist: list[dict[str, float]] = []
    actual_ws_steps = 0
    best_ws_step = 0
    critic_warm_snap = [t.clone() for t in critic_init_snap]
    probe_roll: dict[str, Any] | None = None

    if any_critic_arm:
        t_ws = time.perf_counter()
        value_head_ws, critic_params_ws = attach_critic_from_snapshot(lora_mods, hidden_size, critic_init_snap, device)
        print(
            f"\n[G3-S2] Collecting warm-start rollouts on {len(ws_train_recs)} train [0:{len(ws_train_recs)}] + "
            f"{len(ws_val_recs)} val [{len(ws_train_recs)}:{len(ws_train_recs)+len(ws_val_recs)}] prompts (G={group_size})...",
            flush=True,
        )
        ws_train_full = _gen(ws_train_recs, group_size, 1.0, seed + 40000, g_bs=gen_bs)
        ws_val_full = _gen(ws_val_recs, group_size, 1.0, seed + 49999, g_bs=gen_bs)

        # Slice warm-start train into prompt-aligned batches of `batch_prompts * group_size` on CPU
        seqs_per_batch = batch_prompts * group_size
        ws_train_buf: list[dict[str, Any]] = []
        for s0 in range(0, len(ws_train_full["rewards"]), seqs_per_batch):
            s1 = min(len(ws_train_full["rewards"]), s0 + seqs_per_batch)
            sub_r = slice_rollout_repacked(ws_train_full, s0, s1, pad_id=pad_id, device=torch.device("cpu"))
            ws_train_buf.append({
                "gen_ids": sub_r["gen_ids"],
                "full_attn": sub_r["full_attn"],
                "val_mask": sub_r["val_mask"],
                "rewards": torch.tensor(sub_r["rewards"], dtype=torch.float32),
            })
        ws_all_rews = ws_train_full["rewards"]
        del ws_train_full

        # Prepare exact 1-step matched-batch probe rollout from val slice (len = batch_prompts * group_size)
        probe_n = min(seqs_per_batch, len(ws_val_full["rewards"]))
        probe_roll = slice_rollout_repacked(ws_val_full, 0, probe_n, pad_id=pad_id, device=device)

        ws_val_cpu = {
            "gen_ids": ws_val_full["gen_ids"].cpu(),
            "full_attn": ws_val_full["full_attn"].cpu(),
            "val_mask": ws_val_full["val_mask"].cpu(),
            "rewards": torch.tensor(ws_val_full["rewards"], dtype=torch.float32),
        }
        del ws_val_full

        mean_ws_rew = float(np.mean(ws_all_rews)) if ws_all_rews else 0.5
        with torch.no_grad():
            value_head_ws.head.bias.fill_(mean_ws_rew)

        opt_warm = torch.optim.AdamW(critic_params_ws, lr=lr_critic_warm, betas=(0.9, 0.999), weight_decay=0.0)
        ws_rng = random.Random(seed + 777)
        ws_minibatches = 1 if is_smoke else 4
        max_ws_steps = warmstart_steps if is_smoke else int(round(warmstart_steps * 1.25))

        def _eval_critic_r2_on_items(items: Sequence[dict[str, Any]]) -> float:
            vp_all, vt_all = [], []
            model.eval()
            value_head_ws.eval()
            for item in items:
                g_ids = item["gen_ids"].to(device)
                f_attn = item["full_attn"].to(device)
                vmask = item["val_mask"].to(device)
                r_t = item["rewards"].to(device).unsqueeze(-1)
                for m0 in range(0, g_ids.shape[0], mb_size):
                    m1 = min(g_ids.shape[0], m0 + mb_size)
                    v_mb = forward_critic_value(
                        model, value_head_ws, lora_mods, g_ids[m0:m1, :-1], f_attn[m0:m1, :-1], need_grad=False
                    )
                    sel_m = vmask[m0:m1] > 0.5
                    if sel_m.any():
                        vp_all.append(v_mb[sel_m].cpu())
                        vt_all.append(r_t[m0:m1].expand_as(v_mb)[sel_m].cpu())
            if not vp_all:
                return 0.0
            return compute_true_r2(torch.cat(vt_all).numpy(), torch.cat(vp_all).numpy())

        best_val_r2 = -1e9
        best_snap = snapshot_params_cpu(critic_params_ws)
        check_every = 1 if is_smoke else 6

        for ws in range(1, max_ws_steps + 1):
            actual_ws_steps = ws
            model.train()
            value_head_ws.train()
            buf_item = ws_train_buf[(ws - 1) % len(ws_train_buf)]
            g_ids = buf_item["gen_ids"].to(device)
            f_attn = buf_item["full_attn"].to(device)
            vmask = buf_item["val_mask"].to(device)
            rew_t = buf_item["rewards"].to(device).unsqueeze(-1)
            n_seq = g_ids.shape[0]
            perm = list(range(n_seq))
            ws_rng.shuffle(perm)
            chunks_ws = [perm[c::ws_minibatches] for c in range(ws_minibatches)]

            for ch in chunks_ws:
                if not ch:
                    continue
                ch_idx = torch.tensor(ch, dtype=torch.long, device=device)
                opt_warm.zero_grad(set_to_none=True)
                tot_v_toks = float(max(1.0, vmask[ch_idx].sum().item()))
                for m0 in range(0, len(ch), mb_size):
                    sel_idx = ch_idx[m0 : min(len(ch), m0 + mb_size)]
                    v_mb = forward_critic_value(
                        model, value_head_ws, lora_mods, g_ids[sel_idx, :-1], f_attn[sel_idx, :-1], need_grad=True
                    )
                    vm_mb = vmask[sel_idx]
                    r_mb = rew_t[sel_idx].expand_as(v_mb)
                    loss_v = 0.5 * masked_where_zero(vm_mb, (v_mb - r_mb) ** 2).sum() / tot_v_toks
                    loss_v.backward()
                nn.utils.clip_grad_norm_(critic_params_ws, 1.0)
                opt_warm.step()

            if ws % check_every == 0 or ws == warmstart_steps or ws == max_ws_steps:
                cur_val_r2 = _eval_critic_r2_on_items([ws_val_cpu])
                warm_r2_hist.append({"ws_step": ws, "val_r2": round(cur_val_r2, 4)})
                if cur_val_r2 > best_val_r2:
                    best_val_r2 = cur_val_r2
                    best_ws_step = ws
                    best_snap = snapshot_params_cpu(critic_params_ws)
                if ws >= warmstart_steps and (is_smoke or cur_val_r2 >= 0.45):
                    break

        # Restore best held-out val-R^2 warm-start critic and evaluate EXACT true train & val R^2
        restore_params_cpu(critic_params_ws, best_snap)
        warm_train_r2 = _eval_critic_r2_on_items(ws_train_buf)
        warm_val_r2 = _eval_critic_r2_on_items([ws_val_cpu])
        critic_warm_snap = best_snap
        ws_elapsed_s = round(time.perf_counter() - t_ws, 2)

        del opt_warm, ws_train_buf, ws_val_cpu, value_head_ws, critic_params_ws
        detach_critic_completely(lora_mods, None, device)
        print(
            f"[G3-S2] Warm-start critic saved (steps={actual_ws_steps}, best_step={best_ws_step}, {ws_elapsed_s}s) | "
            f"true warm_train_r2={warm_train_r2:.4f} | true warm_val_r2={warm_val_r2:.4f}",
            flush=True,
        )
    else:
        ws_elapsed_s = 0.0
        detach_critic_completely(lora_mods, None, device)

    # ---- Step 2: Controlled Matched-Batch Peak VRAM Probe (Critic-Free vs Critic-Using vs U-Stein) ----
    if probe_roll is not None:
        vram_probe = run_matched_batch_vram_probe(
            model, hidden_size, lora_mods, actor_params, actor_init_snap, critic_warm_snap, probe_roll,
            batch_prompts=batch_prompts, group_size=group_size, K_shards=K_shards,
            mb_size=mb_size, mu_minibatches=mu_minibatches, lr_actor=lr_actor, lr_critic=lr_critic,
            beta_kl=beta_kl, gae_lam=gae_lam, device=device,
        )
        del probe_roll
        if device.type == "cuda":
            torch.cuda.empty_cache()
    else:
        vram_probe = {"skipped": True, "reason": "no_critic_arms_requested"}

    print(
        f"[G3-S2] Matched-Batch Peak VRAM Probe | MC-100(critic-free)={vram_probe.get('mc_100_criticfree_mib', 0.0):.1f} MiB | "
        f"GAE={vram_probe.get('gae_095_mib', 0.0):.1f} MiB (critic_ovh={vram_probe.get('critic_overhead_gae_vs_mc100_mib', 0.0):+.2f}) | "
        f"UStein-in={vram_probe.get('ustein_v2_insample_mib', 0.0):.1f} (d={vram_probe.get('delta_insample_vs_gae_mib', 0.0):+.2f}) | "
        f"UStein-X3={vram_probe.get('ustein_v2_strict_crossfit_mib', 0.0):.1f} (d={vram_probe.get('delta_crossfit_vs_gae_mib', 0.0):+.2f})",
        flush=True,
    )

    # ---- Step 3: Shared Step-0 Greedy Held-Out Eval (n_eval=256 stratified L1-5, temp=0.0) ----
    restore_params_cpu(actor_params, actor_init_snap)
    detach_critic_completely(lora_mods, None, device)
    t_ev0 = time.perf_counter()
    ev0 = _eval(seed + 9000)
    ev0_wall_s = round(time.perf_counter() - t_ev0, 2)
    step0_flags = list(ev0["eval_correct_flags"])
    print(
        f"[G3-S2 Step-0 Greedy Eval (n={len(eval_recs)}, {ev0_wall_s}s)] pass@1={ev0['pass_at_1']:.4f} "
        f"({ev0['n_correct']}/{ev0['n_eval']}) len={ev0['mean_length']:.1f} trunc={ev0['truncation_rate']:.3f} "
        f"by_level={ev0['pass_at_1_by_level']}",
        flush=True,
    )

    receipt["dataset_meta"] = dataset_meta
    receipt["eval_item_ids"] = [str(r["id"]) for r in eval_recs]
    receipt["eval_item_levels"] = [int(r["level"]) for r in eval_recs]
    receipt["warm_start"] = {
        "warm_train_prompts": len(ws_train_recs),
        "warm_val_prompts": len(ws_val_recs),
        "warm_critic_steps": actual_ws_steps,
        "warm_critic_best_val_step": best_ws_step,
        "warm_train_r2": round(warm_train_r2, 5),
        "warm_val_r2": round(warm_val_r2, 5),
        "warm_val_r2_history": warm_r2_hist,
        "warm_start_wall_s": ws_elapsed_s,
    }
    receipt["matched_batch_vram_probe"] = vram_probe
    receipt["step0_eval"] = ev0
    receipt["arms"] = {}
    receipt["pairwise_mcnemar_final"] = {}
    receipt["pairwise_mcnemar_by_step"] = {}
    atomic_write_json(out_path, receipt)

    arm_resource_stats: dict[str, dict[str, float]] = {}
    flags_by_step: dict[int, dict[str, list[int]]] = {}
    final_flags_by_arm: dict[str, list[int]] = {}

    # ---- Step 4: Execute All 6 Arms Cleanly from Identical Snapshots ----
    for arm in arms_to_run:
        t_arm = time.perf_counter()
        uses_critic = arm in CRITIC_USING_ARMS
        restore_params_cpu(actor_params, actor_init_snap)
        opt_actor = torch.optim.AdamW(actor_params, lr=lr_actor, betas=(0.9, 0.999), weight_decay=0.0)

        value_head: LinearValueHead | None = None
        critic_params: list[nn.Parameter] = []
        opt_critic: torch.optim.Optimizer | None = None
        if uses_critic:
            value_head, critic_params = attach_critic_from_snapshot(lora_mods, hidden_size, critic_warm_snap, device)
            opt_critic = torch.optim.AdamW(critic_params, lr=lr_critic, betas=(0.9, 0.999), weight_decay=0.0)
        else:
            detach_critic_completely(lora_mods, None, device)

        critic_attached_params, critic_gpu_param_mib = measure_critic_footprint(lora_mods, value_head)
        if not uses_critic:
            assert critic_attached_params == 0 and critic_gpu_param_mib == 0.0, (
                f"Critic-free arm '{arm}' leaked critic params: {critic_attached_params}, {critic_gpu_param_mib} MiB"
            )

        ebpo_baseline = EBPOCriticFreeWelfordBaseline(decay=ebpo_decay) if arm == "ebpo2026_criticfree_welford" else None
        ema_state: dict[str, Any] = {}
        if arm == "ustein_v2_insample":
            ema_state = {"early": StratumEMAState(), "late": StratumEMAState()}
        elif arm == "ustein_v2_strict_crossfit":
            ema_state = {
                "fold_a": {"early": FlooredX3StratumEMAState(), "late": FlooredX3StratumEMAState()},
                "fold_b": {"early": FlooredX3StratumEMAState(), "late": FlooredX3StratumEMAState()},
            }

        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()

        arm_rec: dict[str, Any] = {
            "arm": arm,
            "uses_critic": uses_critic,
            "critic_attached_params": critic_attached_params,
            "critic_gpu_param_mib": critic_gpu_param_mib,
            "critic_forward_calls": 0,
            "critic_backward_calls": 0,
            "persistent_controller_vram_mib": 0.0,
            "adamw_exp_avg_sq_reused": arm in ("ustein_v2_insample", "ustein_v2_strict_crossfit"),
            "status": "running",
            "nan_steps": 0,
            "step_logs": [],
            "w_early_trajectory": [],
            "w_late_trajectory": [],
            "eval_trajectory": [{"step": 0, **ev0}],
        }
        receipt["arms"][arm] = arm_rec
        atomic_write_json(out_path, receipt)

        step1_peak_vram_mib = 0.0
        step_times_s: list[float] = []
        gen_times_s: list[float] = []
        ref_val_times_s: list[float] = []
        ctrl_or_oldlp_times_s: list[float] = []
        ppo_times_s: list[float] = []
        eval_wall_s_total = 0.0

        for step in range(1, steps + 1):
            if device.type == "cuda":
                torch.cuda.synchronize()
            t_step0 = time.perf_counter()
            step_nan = False

            step_seed = seed + step * 1009
            # Strictly sample ONLY from `rl_train_recs` (`train_recs[64:]`), zero overlap with warm-start!
            s_off = ((step - 1) * batch_prompts) % len(rl_train_recs)
            b_recs = [rl_train_recs[(s_off + b) % len(rl_train_recs)] for b in range(batch_prompts)]

            # 1) Rollout generation (identical prompts + step_seed across all 6 arms!)
            t_g0 = time.perf_counter()
            roll = _gen(b_recs, group_size, 1.0, step_seed, g_bs=gen_bs)
            t_gen_s = time.perf_counter() - t_g0

            gen_ids = roll["gen_ids"]
            full_attn = roll["full_attn"]
            amask = roll["action_mask"]
            vmask = roll["val_mask"]
            n_seq = gen_ids.shape[0]
            assert (gen_ids.shape[1] - 1) % 128 != 64, "Hopper L % 128 != 64 invariant violated!"

            # 2) Frozen ref_lp (`base`, 0 VRAM) and (ONLY for critic-using arms!) critic values
            t_rv0 = time.perf_counter()
            model.eval()
            if value_head is not None:
                value_head.eval()
            ref_lp_parts, val_parts = [], []
            for m0 in range(0, n_seq, mb_size):
                m1 = min(n_seq, m0 + mb_size)
                ids_mb = gen_ids[m0:m1, :-1]
                att_mb = full_attn[m0:m1, :-1]
                tgt_mb = gen_ids[m0:m1, 1:]
                ref_lp_parts.append(
                    forward_actor_logp(
                        model, lora_mods, ids_mb, att_mb, tgt_mb,
                        mode="base", need_grad=False, active_mask_for_nodiff=amask[m0:m1],
                    )
                )
                if uses_critic:
                    val_parts.append(forward_critic_value(model, value_head, lora_mods, ids_mb, att_mb, need_grad=False))
                    arm_rec["critic_forward_calls"] += 1
            ref_lp_all = torch.cat(ref_lp_parts, dim=0)
            vals_all = torch.cat(val_parts, dim=0) if uses_critic else None
            if not torch.isfinite(ref_lp_all).all():
                step_nan = True
            if vals_all is not None and not torch.isfinite(vals_all).all():
                step_nan = True
            t_ref_val_s = time.perf_counter() - t_rv0

            # 3) Raw UNNORMALIZED advantages
            adv_arm_raw, adv_mc_raw, adv_est_raw, ret_critic, adv_audit = compute_batch_advantages_g3_s2(
                vals_all, roll, arm, group_size=group_size, gae_lam=gae_lam, ebpo_baseline=ebpo_baseline
            )

            # 4) U-Stein Controller (reusing forward for `old_lp_all`!) OR plain `old_lp_all`
            if device.type == "cuda":
                torch.cuda.synchronize()
            t_c0 = time.perf_counter()
            ctrl_log: dict[str, float] = {}
            if arm in ("ustein_v2_insample", "ustein_v2_strict_crossfit"):
                assert adv_mc_raw is not None and adv_est_raw is not None
                adv_norm, old_lp_all, ctrl_log = run_ustein_controller_g3_s2(
                    arm, model, lora_mods, actor_params, opt_actor, roll, adv_mc_raw, adv_est_raw,
                    batch_prompts=batch_prompts, group_size=group_size, K_shards=K_shards,
                    ema_state=ema_state, t_min=T_MIN_FLOOR,
                )
            else:
                old_lp_parts = []
                model.eval()
                for m0 in range(0, n_seq, mb_size):
                    m1 = min(n_seq, m0 + mb_size)
                    old_lp_parts.append(
                        forward_actor_logp(
                            model, lora_mods, gen_ids[m0:m1, :-1], full_attn[m0:m1, :-1], gen_ids[m0:m1, 1:],
                            mode="actor", need_grad=False, active_mask_for_nodiff=amask[m0:m1],
                        )
                    )
                old_lp_all = torch.cat(old_lp_parts, dim=0)
                act_sel = amask > 0.5
                if act_sel.any():
                    a_vals = adv_arm_raw[act_sel]
                    adv_norm = ((adv_arm_raw - a_vals.mean()) / (a_vals.std(unbiased=False) + 1e-6)) * amask
                else:
                    adv_norm = adv_arm_raw * amask
                w_default = 1.0 if arm == "gae_095" else 0.0
                ctrl_log = {"w_early": w_default, "w_late": w_default}
            if device.type == "cuda":
                torch.cuda.synchronize()
            t_ctrl_s = time.perf_counter() - t_c0

            if not (torch.isfinite(old_lp_all).all() and torch.isfinite(adv_norm).all()):
                step_nan = True

            arm_rec["w_early_trajectory"].append(round(float(ctrl_log.get("w_early", 0.0)), 4))
            arm_rec["w_late_trajectory"].append(round(float(ctrl_log.get("w_late", 0.0)), 4))

            # 5) `mu = 4` Disjoint Mini-Batch PPO Updates (Asymmetric Clip-Higher + Schulman k3 KL)
            #    For `ustein_v2_strict_crossfit`, keep minibatches strictly fold-pure (2 from Fold A, 2 from Fold B)!
            t_p0 = time.perf_counter()
            eff_mu = min(mu_minibatches, max(1, n_seq // 2))
            perm_rng = random.Random(step_seed + 555)
            if arm == "ustein_v2_strict_crossfit" and eff_mu >= 2 and (eff_mu % 2 == 0):
                half_n = n_seq // 2
                idx_a = list(range(0, half_n))
                idx_b = list(range(half_n, n_seq))
                perm_rng.shuffle(idx_a)
                perm_rng.shuffle(idx_b)
                half_mu = eff_mu // 2
                chunks_a = [idx_a[k::half_mu] for k in range(half_mu)]
                chunks_b = [idx_b[k::half_mu] for k in range(half_mu)]
                chunks = [c for pair in zip(chunks_a, chunks_b) for c in pair]
            else:
                seq_indices = list(range(n_seq))
                perm_rng.shuffle(seq_indices)
                chunks = [seq_indices[k::eff_mu] for k in range(eff_mu)]

            clip_frac_num = 0.0
            clip_frac_den = 0.0
            kl_sum = 0.0
            gn_actor_list: list[float] = []
            gn_critic_list: list[float] = []

            model.train()
            if value_head is not None:
                value_head.train()
            for chunk in chunks:
                if not chunk:
                    continue
                c_idx = torch.tensor(chunk, dtype=torch.long, device=device)
                tot_a_c = float(max(1.0, amask[c_idx].sum().item()))

                opt_actor.zero_grad(set_to_none=True)
                actor_ok = True
                for m0 in range(0, len(chunk), mb_size):
                    sub_i = c_idx[m0 : min(len(chunk), m0 + mb_size)]
                    lp_mb = forward_actor_logp(
                        model, lora_mods,
                        gen_ids[sub_i, :-1], full_attn[sub_i, :-1], gen_ids[sub_i, 1:],
                        mode="actor", need_grad=True,
                    )
                    am_mb = amask[sub_i]
                    adv_mb = adv_norm[sub_i].detach()
                    old_mb = old_lp_all[sub_i].detach()
                    ref_mb = ref_lp_all[sub_i].detach()

                    ratio = torch.exp((lp_mb - old_mb).clamp(-8.0, 8.0))
                    surr1 = ratio * adv_mb
                    surr2 = torch.clamp(ratio, 1.0 - clip_low, 1.0 + clip_high) * adv_mb
                    loss_pg = -masked_where_zero(am_mb, torch.minimum(surr1, surr2)).sum() / tot_a_c

                    log_r = (ref_mb - lp_mb).clamp(-20.0, 20.0)
                    kl_tok = torch.exp(log_r) - log_r - 1.0
                    loss_kl = beta_kl * masked_where_zero(am_mb, kl_tok).sum() / tot_a_c
                    loss_pi = loss_pg + loss_kl
                    if not torch.isfinite(loss_pi):
                        actor_ok = False
                        step_nan = True
                        break
                    loss_pi.backward()
                    with torch.no_grad():
                        clipped = ((ratio < 1.0 - clip_low) | (ratio > 1.0 + clip_high)).float()
                        clip_frac_num += float(masked_where_zero(am_mb, clipped).sum().item())
                        clip_frac_den += float(am_mb.sum().item())
                        kl_sum += float(masked_where_zero(am_mb, kl_tok).sum().item())

                if actor_ok:
                    gn_a = float(nn.utils.clip_grad_norm_(actor_params, 1.0).item())
                    if math.isfinite(gn_a):
                        opt_actor.step()
                        gn_actor_list.append(gn_a)
                    else:
                        step_nan = True
                        opt_actor.zero_grad(set_to_none=True)
                else:
                    opt_actor.zero_grad(set_to_none=True)

                # Critic update runs ONLY for critic-using arms!
                if uses_critic:
                    assert opt_critic is not None and value_head is not None and ret_critic is not None
                    tot_v_c = float(max(1.0, vmask[c_idx].sum().item()))
                    opt_critic.zero_grad(set_to_none=True)
                    critic_ok = True
                    for m0 in range(0, len(chunk), mb_size):
                        sub_i = c_idx[m0 : min(len(chunk), m0 + mb_size)]
                        v_mb = forward_critic_value(
                            model, value_head, lora_mods,
                            gen_ids[sub_i, :-1], full_attn[sub_i, :-1], need_grad=True,
                        )
                        arm_rec["critic_forward_calls"] += 1
                        vm_mb = vmask[sub_i]
                        loss_v = 0.5 * masked_where_zero(vm_mb, (v_mb - ret_critic[sub_i].detach()) ** 2).sum() / tot_v_c
                        if not torch.isfinite(loss_v):
                            critic_ok = False
                            step_nan = True
                            break
                        loss_v.backward()
                        arm_rec["critic_backward_calls"] += 1
                    if critic_ok:
                        gn_c = float(nn.utils.clip_grad_norm_(critic_params, 1.0).item())
                        if math.isfinite(gn_c):
                            opt_critic.step()
                            gn_critic_list.append(gn_c)
                        else:
                            step_nan = True
                            opt_critic.zero_grad(set_to_none=True)
                    else:
                        opt_critic.zero_grad(set_to_none=True)

            if device.type == "cuda":
                torch.cuda.synchronize()
            t_ppo_s = time.perf_counter() - t_p0
            t_step_s = time.perf_counter() - t_step0

            step_times_s.append(t_step_s)
            gen_times_s.append(t_gen_s)
            ref_val_times_s.append(t_ref_val_s)
            ctrl_or_oldlp_times_s.append(t_ctrl_s)
            ppo_times_s.append(t_ppo_s)

            if step == 1 and device.type == "cuda":
                step1_peak_vram_mib = round(float(torch.cuda.max_memory_allocated()) / (1024.0 ** 2), 2)

            if step_nan:
                arm_rec["nan_steps"] += 1

            roll_stats = summarize_math_rollout(roll, include_flags=False)
            step_kl = kl_sum / max(clip_frac_den, 1.0)
            step_rec = {
                "step": step,
                "batch_level_counts": _count_levels(b_recs),
                **roll_stats,
                **adv_audit,
                **ctrl_log,
                "clip_frac": round(clip_frac_num / max(clip_frac_den, 1.0), 5),
                "mean_kl": round(step_kl, 5),
                "actor_grad_norm": round(float(np.mean(gn_actor_list)) if gn_actor_list else 0.0, 5),
                "critic_grad_norm": round(float(np.mean(gn_critic_list)) if gn_critic_list else 0.0, 5),
                "step_time_s": round(t_step_s, 3),
                "gen_time_s": round(t_gen_s, 3),
                "ref_val_time_s": round(t_ref_val_s, 3),
                "ctrl_or_oldlp_time_s": round(t_ctrl_s, 3),
                "ppo_time_s": round(t_ppo_s, 3),
            }
            arm_rec["step_logs"].append(step_rec)

            if step % eval_every == 0 or step == steps:
                t_ev = time.perf_counter()
                ev = _eval(seed + 9000)
                eval_wall_s_total += time.perf_counter() - t_ev
                vs_step0 = paired_mcnemar_and_bootstrap(
                    ev["eval_correct_flags"], step0_flags, n_boot=n_boot, seed=seed + step * 31
                )
                ev_entry = {"step": step, **ev, "vs_step0_mcnemar": vs_step0}
                arm_rec["eval_trajectory"].append(ev_entry)
                flags_by_step.setdefault(step, {})[arm] = list(ev["eval_correct_flags"])

                aux_str = ""
                if arm == "zeng2025_criticfree_js":
                    aux_str = f"w_JS={adv_audit['zeng_w_js']:.3f}"
                elif arm == "ebpo2026_criticfree_welford":
                    aux_str = f"S_ebpo={adv_audit['ebpo_mean_shrink']:.3f} tau2_b={adv_audit['ebpo_tau2_between']:.4f}"
                elif arm in ("ustein_v2_insample", "ustein_v2_strict_crossfit"):
                    aux_str = f"w=({ctrl_log['w_early']:.2f},{ctrl_log['w_late']:.2f}) R2={adv_audit['critic_r2']:.3f}"
                elif arm == "gae_095":
                    aux_str = f"R2={adv_audit['critic_r2']:.3f}"
                else:
                    aux_str = "critic=OFF"

                print(
                    f"  [G3-S2 | {arm:27s}] step {step:2d}/{steps} | "
                    f"pass@1={ev['pass_at_1']:.4f} ({ev['n_correct']}/{ev['n_eval']}, "
                    f"d={ev['pass_at_1']-ev0['pass_at_1']:+.4f}, p0={vs_step0['mcnemar_exact_p']:.4g}) | "
                    f"{aux_str} | kl={step_rec['mean_kl']:.4f} | "
                    f"t={t_step_s:.2f}s (ctrl={t_ctrl_s:.2f}s) nan={arm_rec['nan_steps']}",
                    flush=True,
                )
                atomic_write_json(out_path, receipt)

            del roll, old_lp_all, ref_lp_all, vals_all, adv_arm_raw, adv_mc_raw, adv_est_raw, ret_critic, adv_norm
            if device.type == "cuda" and step % 4 == 0:
                torch.cuda.empty_cache()

        # Verify strict zero-critic invariant for critic-free arms!
        if not uses_critic:
            assert arm_rec["critic_forward_calls"] == 0 and arm_rec["critic_backward_calls"] == 0, (
                f"Critic-free arm '{arm}' executed critic calls: fwd={arm_rec['critic_forward_calls']}, "
                f"bwd={arm_rec['critic_backward_calls']}"
            )

        peak_vram_mib = round(float(torch.cuda.max_memory_allocated()) / (1024.0 ** 2), 2) if device.type == "cuda" else 0.0
        mean_step_s = float(np.mean(step_times_s)) if step_times_s else 0.0
        mean_gen_s = float(np.mean(gen_times_s)) if gen_times_s else 0.0
        mean_rv_s = float(np.mean(ref_val_times_s)) if ref_val_times_s else 0.0
        mean_ctrl_s = float(np.mean(ctrl_or_oldlp_times_s)) if ctrl_or_oldlp_times_s else 0.0
        mean_ppo_s = float(np.mean(ppo_times_s)) if ppo_times_s else 0.0
        total_arm_wall_s = round(time.perf_counter() - t_arm, 2)
        rl_only_wall_s = round(float(np.sum(step_times_s)), 2)

        arm_resource_stats[arm] = {
            "mean_step_s": mean_step_s,
            "mean_ctrl_s": mean_ctrl_s,
            "peak_vram_mib": peak_vram_mib,
        }

        ev_traj = arm_rec["eval_trajectory"]
        ev_first = ev_traj[0]
        ev_last = ev_traj[-1]
        final_flags_by_arm[arm] = list(ev_last["eval_correct_flags"])

        kl_series = [float(s["mean_kl"]) for s in arm_rec["step_logs"]]
        final_kl = kl_series[-1] if kl_series else 0.0
        mean_kl = float(np.mean(kl_series)) if kl_series else 0.0
        peak_kl = float(np.max(kl_series)) if kl_series else 0.0
        peak_kl_step = int(np.argmax(kl_series) + 1) if kl_series else 0
        tail_logs = arm_rec["step_logs"][-max(1, min(5, len(arm_rec["step_logs"]))) :]

        arm_summary: dict[str, Any] = {
            "arm": arm,
            "uses_critic": uses_critic,
            "critic_forward_calls": arm_rec["critic_forward_calls"],
            "critic_backward_calls": arm_rec["critic_backward_calls"],
            "critic_gpu_param_mib": critic_gpu_param_mib,
            "initial_pass_at_1": round(float(ev_first["pass_at_1"]), 5),
            "final_pass_at_1": round(float(ev_last["pass_at_1"]), 5),
            "final_n_correct": int(ev_last["n_correct"]),
            "n_eval": int(ev_last["n_eval"]),
            "delta_pass_at_1": round(float(ev_last["pass_at_1"]) - float(ev_first["pass_at_1"]), 5),
            "peak_pass_at_1": round(max(float(e["pass_at_1"]) for e in ev_traj), 5),
            "auc_pass_at_1": round(compute_eval_auc(ev_traj, key="pass_at_1"), 5),
            "eval_checkpoints": {str(e["step"]): round(float(e["pass_at_1"]), 5) for e in ev_traj},
            "final_pass_at_1_by_level": ev_last["pass_at_1_by_level"],
            "final_vs_step0_mcnemar": ev_last.get("vs_step0_mcnemar", {}),
            "final_mean_length": round(float(ev_last["mean_length"]), 2),
            "final_truncation_rate": round(float(ev_last["truncation_rate"]), 5),
            "final_kl": round(final_kl, 5),
            "mean_kl": round(mean_kl, 5),
            "peak_kl": round(peak_kl, 5),
            "peak_kl_step": peak_kl_step,
            "mean_clip_frac": round(float(np.mean([s["clip_frac"] for s in arm_rec["step_logs"]])), 5),
            "warm_train_r2": round(warm_train_r2, 5) if uses_critic else None,
            "warm_val_r2": round(warm_val_r2, 5) if uses_critic else None,
            "tail_critic_r2": round(float(np.mean([s["critic_r2"] for s in tail_logs])), 5) if uses_critic else None,
            "mean_w_early": round(float(np.mean(arm_rec["w_early_trajectory"])), 4),
            "mean_w_late": round(float(np.mean(arm_rec["w_late_trajectory"])), 4),
            "peak_vram_mib": peak_vram_mib,
            "peak_cuda_vram_mib": peak_vram_mib,
            "step1_peak_vram_mib": step1_peak_vram_mib,
            "persistent_controller_vram_mib": 0.0,
            "mean_step_time_s": round(mean_step_s, 3),
            "mean_gen_time_s": round(mean_gen_s, 3),
            "mean_ref_val_time_s": round(mean_rv_s, 3),
            "ctrl_or_oldlp_time_s": round(mean_ctrl_s, 3),
            "mean_ctrl_or_oldlp_time_s": round(mean_ctrl_s, 3),
            "mean_ppo_time_s": round(mean_ppo_s, 3),
            "rl_only_wall_s": rl_only_wall_s,
            "eval_wall_s": round(eval_wall_s_total, 2),
            "total_arm_wall_s": total_arm_wall_s,
            "peak_vram_delta_vs_gae_mib": None,
            "peak_vram_delta_vs_mc100_mib": None,
            "e2e_step_overhead_vs_gae_pct": None,
            "e2e_step_overhead_vs_mc100_pct": None,
            "mean_net_ctrl_extra_vs_gae_s": None,
            "mean_step_ctrl_share_pct": None,
            "nan_steps": arm_rec["nan_steps"],
        }
        if arm == "zeng2025_criticfree_js":
            arm_summary["mean_zeng_w_js"] = round(float(np.mean([s["zeng_w_js"] for s in arm_rec["step_logs"]])), 4)
            arm_summary["mean_zeng_shrink_to_glob"] = round(
                float(np.mean([s["zeng_shrink_to_glob"] for s in arm_rec["step_logs"]])), 4
            )
        if arm == "ebpo2026_criticfree_welford":
            arm_summary["mean_ebpo_shrink"] = round(
                float(np.mean([s["ebpo_mean_shrink"] for s in arm_rec["step_logs"]])), 4
            )
            arm_summary["mean_ebpo_tau2_between"] = round(
                float(np.mean([s["ebpo_tau2_between"] for s in arm_rec["step_logs"]])), 6
            )

        arm_rec["status"] = "completed"
        arm_rec["total_arm_wall_s"] = total_arm_wall_s
        arm_rec["summary"] = arm_summary

        # Recompute vs-GAE and vs-MC100 resource deltas cleanly across all completed arms
        gae_st = arm_resource_stats.get("gae_095")
        mc_st = arm_resource_stats.get("mc_100")
        for prev_arm, prev_st in arm_resource_stats.items():
            prev_sum = receipt["arms"][prev_arm]["summary"]
            if gae_st is not None:
                net_extra = max(0.0, prev_st["mean_ctrl_s"] - gae_st["mean_ctrl_s"])
                prev_sum["peak_vram_delta_vs_gae_mib"] = round(prev_st["peak_vram_mib"] - gae_st["peak_vram_mib"], 2)
                prev_sum["mean_net_ctrl_extra_vs_gae_s"] = round(net_extra, 3)
                prev_sum["mean_step_ctrl_share_pct"] = round(
                    100.0 * net_extra / max(prev_st["mean_step_s"], 1e-6), 3
                )
                prev_sum["e2e_step_overhead_vs_gae_pct"] = round(
                    100.0 * (prev_st["mean_step_s"] - gae_st["mean_step_s"]) / max(gae_st["mean_step_s"], 1e-6), 3
                )
            if mc_st is not None:
                prev_sum["peak_vram_delta_vs_mc100_mib"] = round(prev_st["peak_vram_mib"] - mc_st["peak_vram_mib"], 2)
                prev_sum["e2e_step_overhead_vs_mc100_pct"] = round(
                    100.0 * (prev_st["mean_step_s"] - mc_st["mean_step_s"]) / max(mc_st["mean_step_s"], 1e-6), 3
                )

        # Update pairwise McNemar + 95% bootstrap CIs incrementally after EVERY completed arm!
        receipt["pairwise_mcnemar_final"] = build_all_pairwise_mcnemar(
            final_flags_by_arm, arms_to_run, n_boot=n_boot, seed=seed + 202605
        )
        receipt["pairwise_mcnemar_by_step"] = {
            str(st): build_all_pairwise_mcnemar(fmap, arms_to_run, n_boot=n_boot, seed=seed + 202605 + st * 17)
            for st, fmap in sorted(flags_by_step.items())
            if len(fmap) >= 2
        }
        receipt["comparison_table"] = {
            a: receipt["arms"][a]["summary"] for a in arms_to_run if "summary" in receipt["arms"].get(a, {})
        }
        atomic_write_json(out_path, receipt)

        print(
            f"[G3-S2] Finished {arm:27s} | final={arm_summary['final_pass_at_1']:.4f} "
            f"({arm_summary['final_n_correct']}/{arm_summary['n_eval']}) AUC={arm_summary['auc_pass_at_1']:.4f} | "
            f"KL(fin/mean/pk)=({arm_summary['final_kl']:.4f}/{arm_summary['mean_kl']:.4f}/{arm_summary['peak_kl']:.4f}) | "
            f"step={arm_summary['mean_step_time_s']:.2f}s VRAM={arm_summary['peak_vram_mib']:.1f}MiB wall={total_arm_wall_s:.1f}s",
            flush=True,
        )

        del opt_actor, opt_critic, value_head, critic_params
        detach_critic_completely(lora_mods, None, device)

    receipt["benchmark_runtime_seconds"] = round(time.perf_counter() - t_bench, 2)
    return receipt


# =============================================================================
# 11. CLI Entrypoint
# =============================================================================


def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "v1.0.0 G3-S2: Confound-free 6-arm heterogeneous-prompt MATH (L1-5) RLVR benchmark "
            "comparing U-Stein RL v2 vs faithful critic-free Zeng (2511.03710), EBPO (2602.05165), "
            "plain critic-free mc_100, and GAE(0.95) on Dual-LoRA Qwen2.5-3B-Instruct."
        )
    )
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--smoke", action="store_true", help="Fast $0 pure-PyTorch CPU smoke test (no transformers needed)")
    mode.add_argument("--full", action="store_true", help="Full H200 GPU run on Qwen2.5-3B-Instruct (default if --smoke unset)")
    parser.add_argument("--model", type=str, default="Qwen/Qwen2.5-3B-Instruct")
    parser.add_argument("--out-dir", type=str, default="experiments/v100_empirical/results")
    parser.add_argument("--out", type=str, default=None, help="Explicit output JSON path (overrides --out-dir)")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--steps", type=int, default=0, help="RL steps per arm (default: 20 full, 2 smoke)")
    parser.add_argument("--warmstart-steps", type=int, default=0, help="Critic warm-start steps (default: 36 full, 2 smoke)")
    parser.add_argument("--ws-train-prompts", type=int, default=48, help="Disjoint warm-start train slice [0:48] (default: 48)")
    parser.add_argument("--ws-val-prompts", type=int, default=16, help="Disjoint warm-start val slice [48:64] (default: 16)")
    parser.add_argument("--batch-prompts", type=int, default=8, help="Prompts per RL step Q (default: 8 => K=8 shards)")
    parser.add_argument("--group-size", type=int, default=0, help="Rollouts per prompt G (default: 8 full, 4 smoke)")
    parser.add_argument("--k-shards", type=int, default=8, help="Cross-shard U-stat shards K (default: 8)")
    parser.add_argument("--n-eval", type=int, default=0, help="Stratified MATH-500 eval count (default: 256 full, 16 smoke)")
    parser.add_argument("--eval-every", type=int, default=0, help="Eval cadence (default: 10 full => 0,10,20; 1 smoke => 0,1,2)")
    parser.add_argument("--gen-bs", type=int, default=0, help="Rollout generation batch size (default: 128 full, 32 smoke)")
    parser.add_argument("--eval-gen-bs", type=int, default=0, help="Greedy eval batch size (default: 128 full, 16 smoke)")
    parser.add_argument("--microbatch-size", type=int, default=0, help="PPO microbatch size (default: 8 full GPU for H200 long-prompt headroom, 4 smoke)")
    parser.add_argument("--max-new-tokens", type=int, default=0, help="Max new response tokens L_max (default: 512 full, 10 smoke)")
    parser.add_argument("--lr-actor", type=float, default=1e-5)
    parser.add_argument("--lr-critic-warm", type=float, default=3e-4)
    parser.add_argument("--lr-critic", "--lr-critic-rl", dest="lr_critic", type=float, default=5e-5)
    parser.add_argument("--beta-kl", type=float, default=0.01)
    parser.add_argument("--gae-lam", type=float, default=0.95)
    parser.add_argument("--ebpo-decay", type=float, default=EBPO_WELFORD_DECAY)
    parser.add_argument("--bootstrap-iters", type=int, default=0, help="Paired bootstrap resamples (default: 10000 full, 1000 smoke)")
    parser.add_argument("--allow-synthetic-fallback", action="store_true", help="Allow synthetic fallback if HF MATH load fails")
    parser.add_argument("--arms", nargs="*", default=None, help=f"Optional subset of {ARMS_G3_S2}")
    args = parser.parse_args()

    t_all = time.perf_counter()
    print("[G3-S2] Running built-in unit tests (cross-fit isolation, Zeng/EBPO critic-free shrinkage, prompt disjointness, McNemar, Hopper guard)...", flush=True)
    unit_receipt = run_g3_s2_unit_tests(seed=args.seed)
    print(
        f"[G3-S2] Unit tests PASS ({unit_receipt['elapsed_seconds']}s) | "
        f"crossfit_leak={unit_receipt['crossfit_fold_isolation_max_diff']:.1e} | "
        f"zeng_w(het/hom)=({unit_receipt['zeng_w_js_hetero']:.3f}/{unit_receipt['zeng_w_js_homo_noisy']:.3f}) | "
        f"ebpo_S(het/hom)=({unit_receipt['ebpo_mean_shrink_hetero']:.3f}/{unit_receipt['ebpo_mean_shrink_homo_noisy']:.3f})",
        flush=True,
    )

    is_smoke = bool(args.smoke)
    arms_to_run = list(args.arms) if args.arms else list(ARMS_G3_S2)
    for a in arms_to_run:
        if a not in ARMS_G3_S2:
            raise ValueError(f"Unknown arm '{a}'; valid arms: {ARMS_G3_S2}")

    ws_train_n = int(args.ws_train_prompts)
    ws_val_n = int(args.ws_val_prompts)
    rl_offset = ws_train_n + ws_val_n
    batch_prompts = int(args.batch_prompts)
    K_shards = int(args.k_shards)
    assert batch_prompts >= 4, f"Need batch_prompts >= 4 for James-Stein (Q-3 >= 1), got {batch_prompts}"

    if is_smoke:
        device = torch.device("cpu")
        model, pad_id, eos_ids = build_smoke_qwen2(args.seed)
        model.to(device)
        tokenizer = None
        model_name = "Qwen2ForCausalLM(smoke:2L,H64,V32)"
        hidden_size = int(model.config.hidden_size)
        r_actor, a_actor, r_critic, a_critic = 4, 8.0, 4, 8.0

        steps = args.steps if args.steps > 0 else 2
        warmstart_steps = args.warmstart_steps if args.warmstart_steps > 0 else 2
        group_size = args.group_size if args.group_size > 0 else 4
        n_eval = args.n_eval if args.n_eval > 0 else 16
        eval_every = args.eval_every if args.eval_every > 0 else 1
        gen_bs = args.gen_bs if args.gen_bs > 0 else 32
        eval_gen_bs = args.eval_gen_bs if args.eval_gen_bs > 0 else 16
        mb_size = args.microbatch_size if args.microbatch_size > 0 else 4
        max_new_tokens = args.max_new_tokens if args.max_new_tokens > 0 else 10
        lr_actor = 5e-4
        lr_critic_warm = 3e-3
        lr_critic = 1e-3
        n_boot = args.bootstrap_iters if args.bootstrap_iters > 0 else 1000

        n_train_needed = rl_offset + steps * batch_prompts
        train_recs, eval_recs, all_math500_norm, dataset_meta = build_synthetic_hetero_math_splits(
            tokenizer, n_train=n_train_needed, n_eval=n_eval, seed=args.seed
        )
    else:
        if not torch.cuda.is_available():
            raise RuntimeError("Full GPU run requires CUDA; pass --smoke for $0 local CPU verification.")
        from transformers import AutoModelForCausalLM, AutoTokenizer

        device = torch.device("cuda")
        if hasattr(torch.backends.cuda, "enable_cudnn_sdp"):
            torch.backends.cuda.enable_cudnn_sdp(False)
        model_name = args.model
        gpu_name = torch.cuda.get_device_name(0)
        vram_gb = round(torch.cuda.get_device_properties(0).total_memory / (1024 ** 3), 2)
        print(f"=== [G3-S2] Loading {model_name} on {gpu_name} ({vram_gb} GiB) | cudnn_sdp=False ===", flush=True)

        tokenizer = AutoTokenizer.from_pretrained(model_name, trust_remote_code=False)
        tokenizer.padding_side = "left"
        if tokenizer.pad_token_id is None:
            tokenizer.pad_token = tokenizer.eos_token
        pad_id = int(tokenizer.pad_token_id)

        model = AutoModelForCausalLM.from_pretrained(
            model_name,
            dtype=torch.bfloat16,
            attn_implementation="sdpa",
        ).to(device)
        eos_ids = resolve_eos_ids(model, tokenizer)
        hidden_size = int(model.config.hidden_size)
        r_actor, a_actor, r_critic, a_critic = 16, 32.0, 16, 32.0

        steps = args.steps if args.steps > 0 else 20
        warmstart_steps = args.warmstart_steps if args.warmstart_steps > 0 else 36
        group_size = args.group_size if args.group_size > 0 else 8
        n_eval = args.n_eval if args.n_eval > 0 else 256
        eval_every = args.eval_every if args.eval_every > 0 else 10
        gen_bs = args.gen_bs if args.gen_bs > 0 else 128
        eval_gen_bs = args.eval_gen_bs if args.eval_gen_bs > 0 else 128
        mb_size = args.microbatch_size if args.microbatch_size > 0 else 8
        max_new_tokens = args.max_new_tokens if args.max_new_tokens > 0 else 512
        lr_actor = float(args.lr_actor)
        lr_critic_warm = float(args.lr_critic_warm)
        lr_critic = float(args.lr_critic)
        n_boot = args.bootstrap_iters if args.bootstrap_iters > 0 else 10_000

        n_train_needed = rl_offset + steps * batch_prompts
        train_recs, eval_recs, all_math500_norm, dataset_meta = load_math_hetero_l1to5_splits(
            tokenizer,
            n_train=n_train_needed,
            n_eval=n_eval,
            seed=args.seed,
            allow_synthetic_fallback=bool(args.allow_synthetic_fallback),
        )
        print(f"[G3-S2] Heterogeneous MATH L1-5 loaded | {dataset_meta}", flush=True)

    # Strictly slice train_recs into disjoint warm-start train [0:48], val [48:64], RL [64:64+steps*Q]
    ws_train_recs = train_recs[0:ws_train_n]
    ws_val_recs = train_recs[ws_train_n:rl_offset]
    rl_train_recs = train_recs[rl_offset : rl_offset + steps * batch_prompts]
    assert len(ws_train_recs) == ws_train_n and len(ws_val_recs) == ws_val_n
    assert len(rl_train_recs) == steps * batch_prompts

    disj_audit = verify_split_disjointness(ws_train_recs, ws_val_recs, rl_train_recs, eval_recs, all_math500_norm)
    dataset_meta["ws_train_slice"] = [0, ws_train_n]
    dataset_meta["ws_val_slice"] = [ws_train_n, rl_offset]
    dataset_meta["rl_train_slice"] = [rl_offset, rl_offset + len(rl_train_recs)]
    dataset_meta["ws_train_level_counts"] = _count_levels(ws_train_recs)
    dataset_meta["ws_val_level_counts"] = _count_levels(ws_val_recs)
    dataset_meta["rl_train_level_counts"] = _count_levels(rl_train_recs)
    dataset_meta["disjointness_audit"] = disj_audit
    print(
        f"[G3-S2] Split disjointness VERIFIED (0 overlaps across ws_train[0:{ws_train_n}], "
        f"ws_val[{ws_train_n}:{rl_offset}], rl_train[{rl_offset}:{rl_offset + len(rl_train_recs)}], "
        f"eval[{len(eval_recs)}], and {disj_audit['all_math500_checked']} MATH-500 problems)",
        flush=True,
    )

    actor_params, critic_lora_params, lora_mods = inject_dual_lora(
        model, r_actor=r_actor, alpha_actor=a_actor, r_critic=r_critic, alpha_critic=a_critic
    )
    value_head_init = LinearValueHead(hidden_size).to(device)
    critic_init_params = critic_lora_params + list(value_head_init.parameters())

    actor_n_params = sum(int(p.numel()) for p in actor_params)
    critic_n_params = sum(int(p.numel()) for p in critic_init_params)
    actor_init_snap = snapshot_params_cpu(actor_params)
    critic_init_snap = snapshot_params_cpu(critic_init_params)
    del value_head_init, critic_init_params
    detach_critic_completely(lora_mods, None, device)

    print(
        f"[G3-S2] Detachable DualLoRA(r={r_actor}) ready | actor_params={actor_n_params:,} | "
        f"critic_params={critic_n_params:,} (0 bytes on critic-free arms!) | base_ref_extra_vram=0.0 MiB",
        flush=True,
    )

    out_path = Path(args.out) if args.out else (Path(args.out_dir) / f"g3_s2_math_hetero_rlvr_s{args.seed}.json")
    receipt: dict[str, Any] = {
        "experiment": "G3_S2_math_hetero_rlvr",
        "version": "v1.0.0",
        "track": "G3-S2",
        "mode": "smoke" if is_smoke else "full",
        "model_name": model_name,
        "device": str(device),
        "gpu_name": torch.cuda.get_device_name(0) if device.type == "cuda" else "cpu",
        "actor_trainable_params": actor_n_params,
        "critic_trainable_params_when_attached": critic_n_params,
        "arms_requested": arms_to_run,
        "arm_specs": ARM_SPECS_G3_S2,
        "config": {
            "seed": args.seed,
            "steps": steps,
            "rollouts_per_arm": steps * batch_prompts * group_size,
            "warmstart_steps": warmstart_steps,
            "ws_train_prompts": ws_train_n,
            "ws_val_prompts": ws_val_n,
            "rl_prompt_offset": rl_offset,
            "batch_prompts": batch_prompts,
            "group_size": group_size,
            "K_shards": K_shards,
            "mu_minibatches": 4,
            "lora_r_actor": r_actor,
            "lora_r_critic": r_critic,
            "lora_alpha": a_actor,
            "critic_target_lam": 1.0,
            "gae_lam": args.gae_lam,
            "clip_eps_low": 0.20,
            "clip_eps_high": 0.28,
            "beta_kl": args.beta_kl,
            "ebpo_welford_decay": args.ebpo_decay,
            "x3_t_min_floor": T_MIN_FLOOR,
            "lr_actor": lr_actor,
            "lr_critic_warm": lr_critic_warm,
            "lr_critic": lr_critic,
            "max_new_tokens": max_new_tokens,
            "n_eval": n_eval,
            "eval_every": eval_every,
            "eval_temperature": 0.0,
            "gen_bs": gen_bs,
            "eval_gen_bs": eval_gen_bs,
            "mb_size": mb_size,
            "bootstrap_iters": n_boot,
            "cudnn_sdp_disabled": True,
            "l_mod_128_ne_64_guard": True,
            "right_repacked": True,
            "separate_advantage_zscoring": False,
            "crossfit_independent_per_fold_norm": True,
            "crossfit_fold_pure_minibatches": True,
            "critic_free_physical_gpu_detach": True,
        },
        "unit_tests": unit_receipt,
        "started_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "status": "running",
    }
    atomic_write_json(out_path, receipt)

    run_g3_s2_benchmark(
        model, hidden_size, lora_mods, actor_params, actor_init_snap, critic_init_snap, tokenizer,
        ws_train_recs, ws_val_recs, rl_train_recs, eval_recs,
        dataset_meta=dataset_meta,
        steps=steps,
        warmstart_steps=warmstart_steps,
        batch_prompts=batch_prompts,
        group_size=group_size,
        K_shards=K_shards,
        mu_minibatches=4,
        eval_every=eval_every,
        mb_size=mb_size,
        gen_bs=gen_bs,
        eval_gen_bs=eval_gen_bs,
        lr_actor=lr_actor,
        lr_critic_warm=lr_critic_warm,
        lr_critic=lr_critic,
        beta_kl=args.beta_kl,
        gae_lam=args.gae_lam,
        ebpo_decay=args.ebpo_decay,
        max_new_tokens=max_new_tokens,
        pad_id=pad_id,
        eos_ids=eos_ids,
        device=device,
        is_smoke=is_smoke,
        seed=args.seed,
        n_boot=n_boot,
        arms_to_run=arms_to_run,
        receipt=receipt,
        out_path=out_path,
    )

    total_nan_steps = sum(int(arm_d.get("nan_steps", 0)) for arm_d in receipt.get("arms", {}).values())
    receipt["total_nan_steps"] = total_nan_steps
    receipt["zero_nan_assertion_passed"] = (total_nan_steps == 0)
    receipt["status"] = "completed"
    receipt["completed_utc"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    receipt["elapsed_seconds"] = round(time.perf_counter() - t_all, 2)
    atomic_write_json(out_path, receipt)

    print(
        f"\n[G3-S2] COMPLETED -> {out_path} ({receipt['elapsed_seconds']}s | total_nan_steps={total_nan_steps})",
        flush=True,
    )
    assert total_nan_steps == 0, f"G3-S2 0-NaN assertion FAILED: detected {total_nan_steps} NaN steps!"


if __name__ == "__main__":
    main()
