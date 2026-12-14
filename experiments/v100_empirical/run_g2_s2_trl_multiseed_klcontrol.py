#!/usr/bin/env python3
"""v1.0.0 GPU Track G2-S2 (PR_01): Multi-Seed Statistical Power + KL-Masking Orthogonal Control.

Validates `OverlongSoftAmplification` / `PR_01` on full-weight BF16 `Qwen/Qwen2.5-3B-Instruct`
in the high-truncation regime (`L_max=512`, `L_cache=128`, `G=8`, `4` prompts/step, `20` steps = `640`
rollouts/arm/seed, `lr=3e-6`, `beta_kl=0.01`, TRL default `scale_rewards="group"` with `ddof=1, std+1e-4`,
`loss_type="dr_grpo"` constant `1 / (N_seq * L_max)`):

  - Replicated 3-Seed Design (`--seeds 101,102,103` default):
    Trains on `DigitalLearningGmbH/MATH-lighteval:train` (Levels 3-5, deduplicated against ALL 500
    `HuggingFaceH4/MATH-500` items) and evaluates deterministically (`T=0.0` greedy) on a fixed
    `n_eval=200` stratified Level 3-5 slice of `HuggingFaceH4/MATH-500:test` -> `3 x 200 = 600` pooled
    paired problem evaluations per arm.

  - 5 Strictly Orthogonal Arms:
      1. `A1_keep_plus_sop`              : TRL exact `mask_truncated_completions=True` (masks BOTH PG
                                           and `beta_kl * KL` on truncated rows) + DAPO soft ramp (`c=1.0`).
      2. `A1b_keep_plus_sop_kl_unmasked` : NEW orthogonal control — masks ONLY the PG term on truncated
                                           rows (identical PG mask & advantages to `A1`), while anchoring
                                           `beta_kl * KL` on ALL rows identically to `A3`. Decomposes `A1`'s
                                           KL blowup and Pass@1 degradation into pure PG
                                           `OverlongSoftAmplification` drift (`A3 vs A1b`) vs KL-unanchoring
                                           (`A1b vs A1`).
      3. `A2_keep_only`                  : `mask_truncated_completions=True` (`c=0.0`, masks PG + KL on
                                           truncated rows).
      4. `A3_unmasked_plus_sop`          : `mask_truncated_completions=False` + DAPO soft ramp (`c=1.0`,
                                           PG & KL active on all rows).
      5. `A4_drop_from_mean_plus_sop`    : Exact DROP-from-mean (exclude truncated from group mean/std &
                                           PG + KL loss; `<=1` survivor -> zero adv) + DAPO soft ramp
                                           (`c=1.0`, `adv_surv_net == 0.0000` exact).

  - Exact Statistical Rigor:
      - Saves per-item `0/1` correctness (`eval_correct_flags`), truncation (`eval_trunc_flags`), and
        completion length (`eval_lengths`) arrays for every arm & seed.
      - Computes exact two-sided McNemar test `p`-values (exact binomial on discordant pairs `b, c`,
        zero SciPy dependency), 95% paired bootstrap CIs (`10,000` resamples, plus item-clustered CIs on
        pooled `n=600`), and mean ± SE across seeds for every key pair (`A3 vs A1`, `A3 vs A1b`,
        `A1b vs A1`, `A3 vs A2`, `A4 vs A1`, `A4 vs A2`, plus secondary contrasts) both per-seed and pooled.

  - Proven Hopper Engineering Invariants (inherited from `run_g2_s1_trl_group_soft_ramp.py`):
      - `torch.backends.cuda.enable_cudnn_sdp(False)` + `(L - 1) % 128 != 64` guard (`pytorch/pytorch#196678`).
      - Left-padding ONLY inside `model.generate()`; immediately stripped and repacked strictly
        RIGHT-PADDED with explicit `position_ids` and `torch.where(mask > 0.5, val, 0.0)` NaN-safe masking.
      - Full-weight BF16 with `FP32MasterAdamW` and hard `0`-NaN assertions on every backward step.
      - Atomic incremental JSON saves after every eval checkpoint and every arm (zero lost work on SPOT).
      - Pure-PyTorch `$0` CPU `--smoke` mode (runs without `transformers` or `scipy`).
"""

from __future__ import annotations

import argparse
from collections import Counter
import copy
from dataclasses import dataclass
from fractions import Fraction
import gc
import hashlib
import json
import math
import os
from pathlib import Path
import platform
import random
import re
import time
from types import SimpleNamespace
from typing import Any, Iterable, Sequence

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

# Guard against PyTorch 2.11 / cuDNN <=9.25.1 SDPA backward NaN (pytorch/pytorch#196678)
# when 4D boolean attn_mask has seq_len % 128 == 64 on Hopper (H100/H200).
if torch.cuda.is_available() and hasattr(torch.backends.cuda, "enable_cudnn_sdp"):
    torch.backends.cuda.enable_cudnn_sdp(False)


# =============================================================================
# 1. Exact 5-Arm Orthogonal Specification (with A1b KL-Unmasked Control)
# =============================================================================

STD_EPS = 1e-4
POS_ADV_TOL = 1e-6


@dataclass(frozen=True)
class ArmSpecG2S2:
    name: str
    mask_mode: str                  # "keep" | "unmasked" | "drop"
    mask_truncated_pg: bool         # True -> zero PG loss on truncated completions
    mask_truncated_kl: bool         # True -> zero beta_kl * KL loss on truncated completions
    use_sop: bool                   # True -> c = sop_c (default 1.0); False -> c = 0.0
    description: str


ARMS_G2_S2: tuple[ArmSpecG2S2, ...] = (
    ArmSpecG2S2(
        name="A1_keep_plus_sop",
        mask_mode="keep",
        mask_truncated_pg=True,
        mask_truncated_kl=True,
        use_sop=True,
        description=(
            "TRL exact mask_truncated_completions=True (masks BOTH PG and beta_kl*KL on truncated rows) "
            "+ DAPO soft ramp (c=1.0)"
        ),
    ),
    ArmSpecG2S2(
        name="A1b_keep_plus_sop_kl_unmasked",
        mask_mode="keep",
        mask_truncated_pg=True,
        mask_truncated_kl=False,
        use_sop=True,
        description=(
            "Orthogonal KL-anchoring control: masks ONLY PG on truncated rows (identical to A1) while "
            "anchoring beta_kl*KL on ALL rows (identical to A3) + DAPO soft ramp (c=1.0)"
        ),
    ),
    ArmSpecG2S2(
        name="A2_keep_only",
        mask_mode="keep",
        mask_truncated_pg=True,
        mask_truncated_kl=True,
        use_sop=False,
        description="TRL mask_truncated_completions=True (c=0.0, masks BOTH PG and KL on truncated rows)",
    ),
    ArmSpecG2S2(
        name="A3_unmasked_plus_sop",
        mask_mode="unmasked",
        mask_truncated_pg=False,
        mask_truncated_kl=False,
        use_sop=True,
        description="Unmasked completions (PG & KL anchored on ALL rows) + DAPO soft ramp (c=1.0)",
    ),
    ArmSpecG2S2(
        name="A4_drop_from_mean_plus_sop",
        mask_mode="drop",
        mask_truncated_pg=True,
        mask_truncated_kl=True,
        use_sop=True,
        description=(
            "Exact DROP-from-mean (exclude truncated from group mean/std & PG+KL loss; adv_surv_net==0.0000) "
            "+ DAPO soft ramp (c=1.0)"
        ),
    ),
)
ARM_SPEC_MAP: dict[str, ArmSpecG2S2] = {spec.name: spec for spec in ARMS_G2_S2}

# Primary + secondary pairwise comparisons (label, arm_hi, arm_lo -> computes arm_hi - arm_lo)
KEY_PAIRS_G2_S2: tuple[tuple[str, str, str], ...] = (
    ("A3_vs_A1", "A3_unmasked_plus_sop", "A1_keep_plus_sop"),
    ("A3_vs_A1b", "A3_unmasked_plus_sop", "A1b_keep_plus_sop_kl_unmasked"),
    ("A1b_vs_A1", "A1b_keep_plus_sop_kl_unmasked", "A1_keep_plus_sop"),
    ("A3_vs_A2", "A3_unmasked_plus_sop", "A2_keep_only"),
    ("A4_vs_A1", "A4_drop_from_mean_plus_sop", "A1_keep_plus_sop"),
    ("A4_vs_A2", "A4_drop_from_mean_plus_sop", "A2_keep_only"),
    # Secondary decomposition & reference contrasts
    ("A4_vs_A3", "A4_drop_from_mean_plus_sop", "A3_unmasked_plus_sop"),
    ("A4_vs_A1b", "A4_drop_from_mean_plus_sop", "A1b_keep_plus_sop_kl_unmasked"),
    ("A1_vs_A2", "A1_keep_plus_sop", "A2_keep_only"),
)


# =============================================================================
# 2. DAPO Soft Ramp & Exact TRL scale_rewards="group" / DROP Advantage Engine
# =============================================================================


def dapo_soft_overlong_penalty(
    length: int,
    is_truncated: bool,
    *,
    l_max: int,
    l_cache: int,
    c: float,
) -> float:
    """Exact DAPO piecewise-linear soft overlong punishment in [-c, 0].

    - If truncated (`not finished_with_eos`): `-c`
    - Else if `length > l_max - l_cache`: `-c * (length - (l_max - l_cache)) / l_cache` (clamped at `-c`)
    - Else (`length <= l_max - l_cache`): `0.0`
    """
    if c == 0.0:
        return 0.0
    if is_truncated:
        return -float(c)
    if l_cache <= 0:
        return -float(c) if length >= l_max else 0.0
    threshold = l_max - l_cache
    if length <= threshold:
        return 0.0
    if length >= l_max:
        return -float(c)
    return -float(c) * float(length - threshold) / float(l_cache)


def compute_group_advantages_and_masks(
    rewards: Sequence[float],
    truncated: Sequence[bool],
    spec: ArmSpecG2S2,
    *,
    eps: float = STD_EPS,
) -> tuple[list[float], list[float], list[float]]:
    """Compute exact `(advantages, pg_seq_mask, kl_seq_mask)` for one prompt group of size `G`.

    Matches `trl/trainer/grpo_trainer.py` (`scale_rewards="group"`):
      - `std = group.std(unbiased=True)` (`ddof=1`), dividing centered rewards by `std + 1e-4`.
      - Explicitly zeroes advantages when `std == 0` (<= 1e-12) or when `<= 1` valid completion exists.
      - For `A1b_keep_plus_sop_kl_unmasked`: `pg_seq_mask` masks truncated rows identically to `A1`,
        while `kl_seq_mask` is all `1.0`s identically to `A3`.
      - For `A4_drop_from_mean_plus_sop` (`mask_mode == "drop"`): excludes truncated completions
        from BOTH the loss mask AND group mean/std; if `<= 1` non-truncated survives, sets all
        advantages and masks in the group to `0.0`.
    """
    g = len(rewards)
    assert g == len(truncated)
    if g <= 1:
        kl_zero = [0.0 if (spec.mask_truncated_kl and bool(t)) else 1.0 for t in truncated]
        if spec.mask_mode == "drop":
            kl_zero = [0.0] * g
        return [0.0] * g, [0.0] * g, kl_zero

    r = np.asarray(rewards, dtype=np.float64)
    tr = np.asarray(truncated, dtype=bool)

    if spec.mask_mode == "drop":
        surv_idx = np.where(~tr)[0]
        if surv_idx.size <= 1:
            kl_mask = [0.0] * g if spec.mask_truncated_kl else [1.0] * g
            return [0.0] * g, [0.0] * g, kl_mask
        r_surv = r[surv_idx]
        mean_s = float(r_surv.mean())
        std_s = float(r_surv.std(ddof=1))
        adv = [0.0] * g
        pg_mask = [0.0] * g
        for idx in surv_idx.tolist():
            pg_mask[idx] = 1.0
            if std_s > 1e-12:
                adv[idx] = float((r[idx] - mean_s) / (std_s + eps))
        kl_mask = list(pg_mask) if spec.mask_truncated_kl else [1.0] * g
        return adv, pg_mask, kl_mask

    # Non-DROP arms (A1, A1b, A2, A3): full-group mean & sample std(ddof=1)
    mean_r = float(r.mean())
    std_r = float(r.std(ddof=1))
    if std_r <= 1e-12:
        adv = [0.0] * g
    else:
        adv = [float((val - mean_r) / (std_r + eps)) for val in r.tolist()]

    if spec.mask_mode == "unmasked":
        pg_mask = [1.0] * g
        kl_mask = [1.0] * g
    elif spec.mask_mode == "keep":
        pg_mask = [0.0 if (spec.mask_truncated_pg and bool(t)) else 1.0 for t in tr.tolist()]
        kl_mask = [0.0 if (spec.mask_truncated_kl and bool(t)) else 1.0 for t in tr.tolist()]
    else:
        raise ValueError(f"Unknown mask_mode: {spec.mask_mode}")
    return adv, pg_mask, kl_mask


# =============================================================================
# 3. Exact Statistical Engine (Zero-SciPy Exact McNemar, Paired Bootstrap, Mean±SE)
# =============================================================================


def exact_two_sided_binomial_p_half(k: int, m: int) -> float:
    """Exact two-sided `Binomial(m, 0.5)` tail probability `min(1, 2 * P(X <= min(k, m - k)))`.

    Uses exact arbitrary-precision `math.comb` + `Fraction` for `m <= 1000` (53-bit exact IEEE-754)
    and log-space `lgamma` log-sum-exp for `m > 1000` (zero overflow, zero SciPy dependency).
    """
    if m <= 0:
        return 1.0
    k_lo = min(int(k), int(m) - int(k))
    if k_lo < 0:
        return 0.0
    if 2 * k_lo >= m:
        return 1.0

    if m <= 1000:
        tail_num = 2 * sum(math.comb(m, j) for j in range(k_lo + 1))
        denom = 1 << m
        if tail_num >= denom:
            return 1.0
        return float(Fraction(tail_num, denom))

    # Overflow-safe log-space computation for very large m > 1000
    log_m_fact = math.lgamma(m + 1)
    log_terms = [
        log_m_fact - math.lgamma(j + 1) - math.lgamma(m - j + 1) - m * math.log(2.0)
        for j in range(k_lo + 1)
    ]
    max_lt = max(log_terms)
    log_tail = max_lt + math.log(sum(math.exp(lt - max_lt) for lt in log_terms))
    p = 2.0 * math.exp(log_tail)
    return float(min(1.0, max(0.0, p)))


def exact_mcnemar_test(flags_hi: Sequence[int], flags_lo: Sequence[int]) -> dict[str, Any]:
    """Exact two-sided McNemar test on paired binary arrays `(flags_hi, flags_lo)`."""
    a = np.asarray(flags_hi, dtype=np.int64)
    b = np.asarray(flags_lo, dtype=np.int64)
    if a.shape != b.shape or a.ndim != 1:
        raise ValueError(f"Mismatched binary flag shapes: {a.shape} vs {b.shape}")
    if a.size == 0:
        return {
            "n_pairs": 0,
            "n11": 0,
            "n10_hi_only": 0,
            "n01_lo_only": 0,
            "n00": 0,
            "n_discordant": 0,
            "rate_hi": 0.0,
            "rate_lo": 0.0,
            "delta": 0.0,
            "p_exact_two_sided": 1.0,
        }
    n11 = int(np.sum((a == 1) & (b == 1)))
    n10 = int(np.sum((a == 1) & (b == 0)))
    n01 = int(np.sum((a == 0) & (b == 1)))
    n00 = int(np.sum((a == 0) & (b == 0)))
    n_disc = n10 + n01
    p_val = exact_two_sided_binomial_p_half(min(n10, n01), n_disc)
    r_hi = float(a.mean())
    r_lo = float(b.mean())
    return {
        "n_pairs": int(a.size),
        "n11": n11,
        "n10_hi_only": n10,
        "n01_lo_only": n01,
        "n00": n00,
        "n_discordant": n_disc,
        "rate_hi": round(r_hi, 6),
        "rate_lo": round(r_lo, 6),
        "delta": round(r_hi - r_lo, 6),
        "p_exact_two_sided": float(p_val),
    }


def paired_bootstrap_ci(
    vals_hi: Sequence[float | int],
    vals_lo: Sequence[float | int],
    *,
    n_boot: int = 10_000,
    seed: int = 202601,
    alpha: float = 0.05,
) -> dict[str, Any]:
    """Deterministic 95% paired percentile bootstrap CI on `mean(vals_hi - vals_lo)`."""
    a = np.asarray(vals_hi, dtype=np.float64)
    b = np.asarray(vals_lo, dtype=np.float64)
    if a.shape != b.shape or a.ndim != 1:
        raise ValueError(f"Mismatched paired shapes: {a.shape} vs {b.shape}")
    n = int(a.size)
    if n == 0:
        return {
            "n_pairs": 0,
            "n_boot": int(n_boot),
            "delta": 0.0,
            "se": 0.0,
            "ci95_low": 0.0,
            "ci95_high": 0.0,
            "p_boot_two_sided": 1.0,
        }
    diff = a - b
    obs_delta = float(diff.mean())
    if float(np.max(diff) - np.min(diff)) == 0.0:
        return {
            "n_pairs": n,
            "n_boot": int(n_boot),
            "delta": round(obs_delta, 6),
            "se": 0.0,
            "ci95_low": round(obs_delta, 6),
            "ci95_high": round(obs_delta, 6),
            "p_boot_two_sided": 1.0 if abs(obs_delta) == 0.0 else 0.0,
        }

    rng = np.random.default_rng(int(seed))
    boot_means = np.empty(int(n_boot), dtype=np.float64)
    chunk = 2000
    for start in range(0, int(n_boot), chunk):
        end = min(int(n_boot), start + chunk)
        idx = rng.integers(0, n, size=(end - start, n))
        boot_means[start:end] = diff[idx].mean(axis=1)

    lo_q = 100.0 * (alpha / 2.0)
    hi_q = 100.0 * (1.0 - alpha / 2.0)
    ci_lo, ci_hi = np.percentile(boot_means, [lo_q, hi_q])
    se = float(boot_means.std(ddof=1)) if int(n_boot) > 1 else 0.0
    p_le0 = float(np.mean(boot_means <= 0.0))
    p_ge0 = float(np.mean(boot_means >= 0.0))
    p_two = float(min(1.0, 2.0 * min(p_le0, p_ge0)))
    return {
        "n_pairs": n,
        "n_boot": int(n_boot),
        "delta": round(obs_delta, 6),
        "se": round(se, 6),
        "ci95_low": round(float(ci_lo), 6),
        "ci95_high": round(float(ci_hi), 6),
        "p_boot_two_sided": round(p_two, 6),
    }


def item_clustered_paired_bootstrap_ci(
    per_seed_hi: Sequence[Sequence[float | int]],
    per_seed_lo: Sequence[Sequence[float | int]],
    *,
    n_boot: int = 10_000,
    seed: int = 202602,
    alpha: float = 0.05,
) -> dict[str, Any]:
    """Item-clustered paired bootstrap CI across `S` seeds sharing `N_items` fixed benchmark items.

    Resamples the `N_items` problem clusters with replacement (keeping all `S` seeds per sampled
    problem together) to account for cross-seed correlation on shared MATH-500 items.
    """
    n_seeds = len(per_seed_hi)
    if n_seeds == 0 or n_seeds != len(per_seed_lo):
        return {
            "n_items": 0,
            "n_seeds": 0,
            "n_boot": int(n_boot),
            "delta": 0.0,
            "se": 0.0,
            "ci95_low": 0.0,
            "ci95_high": 0.0,
        }
    mat_hi = np.asarray(per_seed_hi, dtype=np.float64)  # [S, N_items]
    mat_lo = np.asarray(per_seed_lo, dtype=np.float64)  # [S, N_items]
    if mat_hi.shape != mat_lo.shape or mat_hi.ndim != 2:
        raise ValueError(f"Mismatched clustered shapes: {mat_hi.shape} vs {mat_lo.shape}")
    # Mean across seeds per item -> resampling items gives exact mean over S * N_items
    item_mean_diff = (mat_hi - mat_lo).mean(axis=0)  # [N_items]
    res = paired_bootstrap_ci(
        item_mean_diff,
        np.zeros_like(item_mean_diff),
        n_boot=n_boot,
        seed=seed,
        alpha=alpha,
    )
    return {
        "n_items": int(mat_hi.shape[1]),
        "n_seeds": int(n_seeds),
        "n_boot": int(n_boot),
        "delta": res["delta"],
        "se": res["se"],
        "ci95_low": res["ci95_low"],
        "ci95_high": res["ci95_high"],
        "p_boot_two_sided": res["p_boot_two_sided"],
    }


def summarize_across_seeds(values: Sequence[float | None]) -> dict[str, Any] | None:
    """Compute exact `{n_seeds, values, mean, sd, se}` across completed seeds."""
    clean = [float(v) for v in values if v is not None and math.isfinite(float(v))]
    if not clean:
        return None
    arr = np.asarray(clean, dtype=np.float64)
    mean_v = float(arr.mean())
    if arr.size >= 2:
        sd_v = float(arr.std(ddof=1))
        se_v = sd_v / math.sqrt(float(arr.size))
    else:
        sd_v = 0.0
        se_v = 0.0
    return {
        "n_seeds": int(arr.size),
        "values": [round(x, 6) for x in clean],
        "mean": round(mean_v, 6),
        "sd": round(sd_v, 6),
        "se": round(se_v, 6),
    }


def _stable_boot_seed(tag: str) -> int:
    digest = hashlib.sha256(tag.encode("utf-8")).digest()
    return int.from_bytes(digest[:4], "little")


# =============================================================================
# 4. Atomic I/O, Model Helpers & Tiny Pure-PyTorch Fallback for CPU Smoke
# =============================================================================


def atomic_write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    os.replace(tmp, path)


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


def clone_frozen_ref_model(model: nn.Module) -> nn.Module:
    """Create a strictly frozen same-dtype reference model `pi_ref` (also serves as exact reset source)."""
    ref = copy.deepcopy(model)
    ref.eval()
    for p in ref.parameters():
        p.requires_grad_(False)
    return ref


def restore_model_from_ref(model: nn.Module, ref_model: nn.Module) -> None:
    """Restore every trainable parameter of `model` identically from frozen `ref_model`."""
    with torch.no_grad():
        for p, pr in zip(model.parameters(), ref_model.parameters()):
            p.copy_(pr.to(device=p.device, dtype=p.dtype))
            p.grad = None


def check_model_finite(model: nn.Module) -> bool:
    for p in model.parameters():
        if not torch.isfinite(p.detach()).all():
            return False
    return True


def count_trainable_params(model: nn.Module) -> int:
    return sum(int(p.numel()) for p in model.parameters() if p.requires_grad)


class _TinyRMSNorm(nn.Module):
    def __init__(self, hidden_size: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.ones(hidden_size))
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x32 = x.float()
        var = x32.pow(2).mean(dim=-1, keepdim=True)
        out = x32 * torch.rsqrt(var + self.eps)
        return (out * self.weight.float()).to(x.dtype)


def _apply_rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    d2 = x.shape[-1] // 2
    x1 = x[..., :d2]
    x2 = x[..., d2:]
    return torch.cat([x1 * cos - x2 * sin, x2 * cos + x1 * sin], dim=-1)


class _TinyQwen2Block(nn.Module):
    def __init__(
        self,
        hidden_size: int,
        intermediate_size: int,
        num_attention_heads: int,
        num_key_value_heads: int,
    ) -> None:
        super().__init__()
        self.n_heads = num_attention_heads
        self.n_kv_heads = num_key_value_heads
        self.head_dim = hidden_size // num_attention_heads
        self.n_rep = self.n_heads // self.n_kv_heads

        self.input_layernorm = _TinyRMSNorm(hidden_size)
        self.q_proj = nn.Linear(hidden_size, self.n_heads * self.head_dim, bias=True)
        self.k_proj = nn.Linear(hidden_size, self.n_kv_heads * self.head_dim, bias=True)
        self.v_proj = nn.Linear(hidden_size, self.n_kv_heads * self.head_dim, bias=True)
        self.o_proj = nn.Linear(self.n_heads * self.head_dim, hidden_size, bias=False)

        self.post_attention_layernorm = _TinyRMSNorm(hidden_size)
        self.gate_proj = nn.Linear(hidden_size, intermediate_size, bias=False)
        self.up_proj = nn.Linear(hidden_size, intermediate_size, bias=False)
        self.down_proj = nn.Linear(intermediate_size, hidden_size, bias=False)

    def forward(
        self,
        x: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        attn_mask_4d: torch.Tensor,
    ) -> torch.Tensor:
        b, t, _ = x.shape
        h = self.input_layernorm(x)
        q = self.q_proj(h).view(b, t, self.n_heads, self.head_dim).transpose(1, 2)
        k = self.k_proj(h).view(b, t, self.n_kv_heads, self.head_dim).transpose(1, 2)
        v = self.v_proj(h).view(b, t, self.n_kv_heads, self.head_dim).transpose(1, 2)

        q = _apply_rope(q, cos, sin)
        k = _apply_rope(k, cos, sin)
        if self.n_rep > 1:
            k = k.repeat_interleave(self.n_rep, dim=1)
            v = v.repeat_interleave(self.n_rep, dim=1)

        attn_out = F.scaled_dot_product_attention(q, k, v, attn_mask=attn_mask_4d, is_causal=False)
        attn_out = attn_out.transpose(1, 2).contiguous().view(b, t, self.n_heads * self.head_dim)
        x = x + self.o_proj(attn_out)

        h2 = self.post_attention_layernorm(x)
        mlp_out = self.down_proj(F.silu(self.gate_proj(h2)) * self.up_proj(h2))
        return x + mlp_out


class TinyQwen2ForCausalLM(nn.Module):
    """Pure-PyTorch 2-layer Qwen2-architecture fallback used ONLY in `--smoke` when `transformers` is absent."""

    def __init__(
        self,
        vocab_size: int = 256,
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
        self.head_dim = hidden_size // num_attention_heads
        self.embed_tokens = nn.Embedding(vocab_size, hidden_size)
        self.layers = nn.ModuleList(
            [
                _TinyQwen2Block(hidden_size, intermediate_size, num_attention_heads, num_key_value_heads)
                for _ in range(num_hidden_layers)
            ]
        )
        self.norm = _TinyRMSNorm(hidden_size)
        self.lm_head = nn.Linear(hidden_size, vocab_size, bias=False)
        inv_freq = 1.0 / (10000.0 ** (torch.arange(0, self.head_dim, 2, dtype=torch.float32) / self.head_dim))
        self.register_buffer("inv_freq", inv_freq, persistent=False)

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
        position_ids: torch.Tensor | None = None,
        use_cache: bool = False,
    ) -> SimpleNamespace:
        del use_cache
        b, t = input_ids.shape
        device = input_ids.device
        if position_ids is None:
            if attention_mask is not None:
                position_ids = (attention_mask.long().cumsum(dim=-1) - 1).clamp(min=0)
            else:
                position_ids = torch.arange(t, dtype=torch.long, device=device).unsqueeze(0).expand(b, -1)

        x = self.embed_tokens(input_ids)
        freqs = position_ids.float().unsqueeze(-1) * self.inv_freq.to(device=device).view(1, 1, -1)
        cos = freqs.cos().to(x.dtype).unsqueeze(1)
        sin = freqs.sin().to(x.dtype).unsqueeze(1)

        causal = torch.tril(torch.ones((t, t), dtype=torch.bool, device=device)).view(1, 1, t, t)
        if attention_mask is not None:
            key_ok = attention_mask.bool().view(b, 1, 1, t)
            allow = causal & key_ok
            row_has_any = allow.any(dim=-1, keepdim=True)
            diag = torch.eye(t, dtype=torch.bool, device=device).view(1, 1, t, t)
            allow = torch.where(row_has_any, allow, diag)
        else:
            allow = causal.expand(b, 1, t, t)

        for layer in self.layers:
            x = layer(x, cos, sin, allow)
        logits = self.lm_head(self.norm(x))
        return SimpleNamespace(logits=logits)

    @torch.no_grad()
    def generate(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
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
        eos_t = torch.tensor(eos_list, dtype=torch.long, device=input_ids.device)

        cur_ids = input_ids.repeat_interleave(num_return_sequences, dim=0)
        if attention_mask is None:
            cur_attn = torch.ones_like(cur_ids)
        else:
            cur_attn = attention_mask.repeat_interleave(num_return_sequences, dim=0)

        finished = torch.zeros(cur_ids.shape[0], dtype=torch.bool, device=cur_ids.device)
        for _ in range(max_new_tokens):
            out = self.forward(cur_ids, attention_mask=cur_attn, use_cache=False)
            next_logits = out.logits[:, -1, :].float()
            if do_sample:
                temp = max(float(temperature if temperature is not None else 1.0), 1e-5)
                probs = F.softmax(next_logits / temp, dim=-1)
                if top_p is not None and 0.0 < float(top_p) < 1.0:
                    sorted_p, sorted_idx = torch.sort(probs, descending=True, dim=-1)
                    cdf = sorted_p.cumsum(dim=-1)
                    drop = cdf - sorted_p > float(top_p)
                    sorted_p = torch.where(drop, torch.zeros_like(sorted_p), sorted_p)
                    sorted_p = sorted_p / sorted_p.sum(dim=-1, keepdim=True).clamp(min=1e-12)
                    sampled = torch.multinomial(sorted_p, num_samples=1)
                    next_tok = sorted_idx.gather(-1, sampled).squeeze(-1)
                else:
                    next_tok = torch.multinomial(probs, num_samples=1).squeeze(-1)
            else:
                next_tok = next_logits.argmax(dim=-1)

            next_tok = torch.where(finished, torch.full_like(next_tok, pad_token_id), next_tok)
            cur_ids = torch.cat([cur_ids, next_tok.unsqueeze(1)], dim=1)
            cur_attn = torch.cat([cur_attn, (~finished).long().unsqueeze(1)], dim=1)
            finished = finished | torch.isin(next_tok, eos_t)
            if bool(finished.all().item()):
                break
        return cur_ids


def build_smoke_qwen2(
    seed: int,
    *,
    dtype: torch.dtype = torch.bfloat16,
    vocab_size: int = 256,
    hidden_size: int = 64,
    intermediate_size: int = 128,
    num_hidden_layers: int = 2,
) -> tuple[nn.Module, int, list[int], str]:
    """Tiny 2-layer Qwen2ForCausalLM (hidden=64, layers=2, vocab=256) for $0 CPU smoke tests.

    Uses a 12-token EOS set (`[2..13]`) out of `vocab=256` so an untrained tiny model produces a
    realistic ~45% high-truncation rate at `L_max=16` (`(244/256)^16 ≈ 0.46`).
    """
    torch.manual_seed(seed)
    smoke_eos_ids = list(range(2, 14))
    try:
        from transformers import Qwen2Config, Qwen2ForCausalLM

        cfg = Qwen2Config(
            vocab_size=vocab_size,
            hidden_size=hidden_size,
            intermediate_size=intermediate_size,
            num_hidden_layers=num_hidden_layers,
            num_attention_heads=4,
            num_key_value_heads=2,
            max_position_embeddings=256,
            bos_token_id=1,
            eos_token_id=2,
            pad_token_id=0,
        )
        model: nn.Module = Qwen2ForCausalLM(cfg).to(dtype=dtype)
        backend = "transformers.Qwen2ForCausalLM"
    except ImportError:
        model = TinyQwen2ForCausalLM(
            vocab_size=vocab_size,
            hidden_size=hidden_size,
            intermediate_size=intermediate_size,
            num_hidden_layers=num_hidden_layers,
            num_attention_heads=4,
            num_key_value_heads=2,
            max_position_embeddings=256,
            bos_token_id=1,
            eos_token_id=2,
            pad_token_id=0,
        ).to(dtype=dtype)
        backend = "torch_tiny_qwen2_fallback"
    return model, 0, smoke_eos_ids, backend


# =============================================================================
# 5. Invariant 1: Right-Padded Repacking & NaN-Free SDPA Forward Helpers
# =============================================================================


def repack_right_padded(
    prompt_seqs: Sequence[torch.Tensor],
    comp_seqs: Sequence[torch.Tensor],
    *,
    pad_id: int,
    device: torch.device,
) -> dict[str, torch.Tensor]:
    """Strip ALL left padding and pack `[prompt_i, comp_i]` strictly RIGHT-PADDED ONLY.

    Guarantees:
      1. Every row starts at position 0 with `plen_i >= 1` active prompt tokens followed by
         `rlen_i >= 1` active completion tokens (`attention_mask == 1` on `[0:tot_i]`).
      2. `(max_tot - 1) % 128 != 64` (belt-and-suspenders guard against pytorch/pytorch#196678).
    """
    n_seq = len(prompt_seqs)
    assert n_seq == len(comp_seqs) and n_seq > 0
    plens = [int(p.numel()) for p in prompt_seqs]
    rlens = [int(c.numel()) for c in comp_seqs]
    tots = [p + r for p, r in zip(plens, rlens)]
    max_tot = max(max(tots), 2)
    if (max_tot - 1) % 128 == 64:
        max_tot += 1

    packed_ids = torch.full((n_seq, max_tot), int(pad_id), dtype=torch.long, device=device)
    packed_attn = torch.zeros((n_seq, max_tot), dtype=torch.long, device=device)
    rmask = torch.zeros((n_seq, max_tot - 1), dtype=torch.float32, device=device)

    for i in range(n_seq):
        p_t = prompt_seqs[i].to(device=device, dtype=torch.long).reshape(-1)
        c_t = comp_seqs[i].to(device=device, dtype=torch.long).reshape(-1)
        pl = int(p_t.numel())
        rl = int(c_t.numel())
        tot = pl + rl
        packed_ids[i, :pl] = p_t
        packed_ids[i, pl:tot] = c_t
        packed_attn[i, :tot] = 1
        rmask[i, pl - 1 : pl - 1 + rl] = 1.0

    pos_ids = torch.arange(max_tot - 1, dtype=torch.long, device=device).unsqueeze(0).expand(n_seq, -1)
    return {
        "packed_ids": packed_ids,
        "packed_attn": packed_attn,
        "position_ids": pos_ids,
        "rmask": rmask,
        "prompt_lens": torch.tensor(plens, dtype=torch.long, device=device),
        "resp_lens": torch.tensor(rlens, dtype=torch.long, device=device),
        "tot_lens": torch.tensor(tots, dtype=torch.long, device=device),
    }


def masked_select_zero(rmask: torch.Tensor, val: torch.Tensor) -> torch.Tensor:
    """NaN-safe masking via `torch.where(rmask > 0.5, val, 0.0)` (blocks `0.0 * NaN` in backward)."""
    return torch.where(rmask > 0.5, val, torch.zeros_like(val))


def token_logprobs_from_logits(logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
    """Exact FP32 per-token log-probabilities `-cross_entropy(logits, targets)`."""
    b, t, v = logits.shape
    return -F.cross_entropy(logits.float().reshape(b * t, v), targets.reshape(b * t), reduction="none").view(b, t)


def forward_right_padded_logprobs(
    model: nn.Module,
    packed_ids: torch.Tensor,
    packed_attn: torch.Tensor,
    *,
    position_ids: torch.Tensor | None = None,
) -> torch.Tensor:
    """Forward pass on strictly RIGHT-PADDED `[B, L]` tensors with Hopper `L_in % 128 != 64` assertion."""
    inp = packed_ids[:, :-1]
    tgt = packed_ids[:, 1:]
    attn = packed_attn[:, :-1]
    assert inp.shape[1] % 128 != 64, (
        f"Hopper cuDNN SDPA backward guard violated: seq_len={inp.shape[1]} (% 128 == 64)"
    )
    if position_ids is None:
        position_ids = torch.arange(inp.shape[1], dtype=torch.long, device=inp.device).unsqueeze(0).expand(inp.shape[0], -1)
    out = model(input_ids=inp, attention_mask=attn, position_ids=position_ids, use_cache=False)
    return token_logprobs_from_logits(out.logits, tgt)


def compute_batched_logprobs_nodiff(
    model: nn.Module,
    packed_ids: torch.Tensor,
    packed_attn: torch.Tensor,
    *,
    mb_size: int = 8,
    tot_lens: torch.Tensor | None = None,
) -> torch.Tensor:
    """Compute detached per-token log-probabilities across right-padded sequences in micro-batches.

    When `tot_lens` is provided, trims each micro-batch to its exact local max length (with the
    same `(L-1) % 128 != 64` guard as `train_one_step`) so BF16 SDPA execution matches the
    training micro-batch forward pass bit-for-bit.
    """
    was_training = model.training
    model.eval()
    n_seq, max_pack_len = int(packed_ids.shape[0]), int(packed_ids.shape[1])
    if tot_lens is None:
        parts: list[torch.Tensor] = []
        with torch.no_grad():
            for m0 in range(0, n_seq, mb_size):
                m1 = min(n_seq, m0 + mb_size)
                lp = forward_right_padded_logprobs(model, packed_ids[m0:m1], packed_attn[m0:m1])
                parts.append(lp.detach())
        out = torch.cat(parts, dim=0)
    else:
        out = torch.zeros((n_seq, max_pack_len - 1), dtype=torch.float32, device=packed_ids.device)
        with torch.no_grad():
            for m0 in range(0, n_seq, mb_size):
                m1 = min(n_seq, m0 + mb_size)
                mb_max_tot = max(2, int(tot_lens[m0:m1].max().item()))
                if (mb_max_tot - 1) % 128 == 64:
                    mb_max_tot = min(max_pack_len, mb_max_tot + 1)
                mb_t = mb_max_tot - 1
                mb_pos = torch.arange(mb_t, dtype=torch.long, device=packed_ids.device).unsqueeze(0).expand(m1 - m0, -1)
                lp = forward_right_padded_logprobs(
                    model,
                    packed_ids[m0:m1, :mb_max_tot],
                    packed_attn[m0:m1, :mb_max_tot],
                    position_ids=mb_pos,
                )
                out[m0:m1, :mb_t] = lp.detach()
    if was_training:
        model.train()
    return out


def schulman_k3_kl(lp: torch.Tensor, ref_lp: torch.Tensor, rmask: torch.Tensor) -> torch.Tensor:
    """Exact non-negative Schulman k3 per-token KL estimator masked via `torch.where`."""
    log_ratio = (ref_lp - lp).clamp(-10.0, 10.0)
    kl_raw = torch.exp(log_ratio) - log_ratio - 1.0
    return masked_select_zero(rmask, kl_raw)


def verify_right_pad_invariance(model: nn.Module, pad_id: int, device: torch.device) -> float:
    """Verify right-padded batched forward matches unpadded single-sequence forward & is NaN-free."""
    was_training = model.training
    model.eval()
    with torch.no_grad():
        p1 = torch.tensor([25, 27, 29, 31], dtype=torch.long, device=device)
        c1 = torch.tensor([33, 35, 2], dtype=torch.long, device=device)
        p2 = torch.tensor([24, 26, 28, 30, 32, 34, 36], dtype=torch.long, device=device)
        c2 = torch.tensor([37, 39, 41, 43, 2], dtype=torch.long, device=device)
        pack = repack_right_padded([p1, p2], [c1, c2], pad_id=pad_id, device=device)
        lp_batch = forward_right_padded_logprobs(
            model, pack["packed_ids"], pack["packed_attn"], position_ids=pack["position_ids"]
        )
        assert torch.isfinite(lp_batch).all(), "Right-padded batched logprobs contain non-finite values!"

        max_err = 0.0
        for i, (ps, cs) in enumerate([(p1, c1), (p2, c2)]):
            single = torch.cat([ps, cs]).unsqueeze(0)
            single_attn = torch.ones_like(single)
            lp_single = forward_right_padded_logprobs(model, single, single_attn)[0]
            pl, rl = int(ps.numel()), int(cs.numel())
            err = float((lp_batch[i, pl - 1 : pl - 1 + rl] - lp_single[pl - 1 : pl - 1 + rl]).abs().max().item())
            max_err = max(max_err, err)
    if was_training:
        model.train()
    tol = 0.25 if next(model.parameters()).dtype == torch.bfloat16 else 1e-4
    assert max_err < tol, f"Right-padded logit mismatch vs unpadded single forward: {max_err}"
    return max_err


def generate_and_repack_rollouts(
    model: nn.Module,
    tokenizer: Any,
    batch_recs: list[dict[str, Any]],
    *,
    group_size: int,
    max_new_tokens: int,
    temperature: float,
    top_p: float,
    pad_id: int,
    eos_ids: list[int],
    device: torch.device,
    is_smoke: bool,
    step_seed: int,
    smoke_vocab_size: int = 256,
) -> dict[str, Any]:
    """Generate `B * G` rollouts using left-padded prompts, then strip left padding & repack right-padded."""
    model.eval()
    torch.manual_seed(step_seed)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(step_seed)

    bsz = len(batch_recs)
    if is_smoke:
        rng_p = torch.Generator(device="cpu").manual_seed(step_seed)
        raw_prompt_seqs: list[torch.Tensor] = []
        lo_tok = max(eos_ids) + 1 if eos_ids else 3
        hi_tok = max(lo_tok + 16, smoke_vocab_size)
        for b in range(bsz):
            pl = 6 + (b % 4)
            raw_prompt_seqs.append(torch.randint(lo_tok, hi_tok, (pl,), generator=rng_p, dtype=torch.long))
        max_p = max(int(t.numel()) for t in raw_prompt_seqs)
        in_ids = torch.full((bsz, max_p), pad_id, dtype=torch.long, device=device)
        in_attn = torch.zeros((bsz, max_p), dtype=torch.long, device=device)
        for b, pt in enumerate(raw_prompt_seqs):
            pl = int(pt.numel())
            in_ids[b, max_p - pl :] = pt.to(device)
            in_attn[b, max_p - pl :] = 1
        p_len = max_p
    else:
        prev_side = getattr(tokenizer, "padding_side", "left")
        tokenizer.padding_side = "left"
        enc = tokenizer([r["prompt"] for r in batch_recs], return_tensors="pt", padding=True).to(device)
        tokenizer.padding_side = prev_side
        in_ids = enc["input_ids"]
        in_attn = enc["attention_mask"]
        p_len = int(in_ids.shape[1])

    gen_kwargs: dict[str, Any] = {
        "input_ids": in_ids,
        "attention_mask": in_attn,
        "max_new_tokens": max_new_tokens,
        "num_return_sequences": group_size,
        "pad_token_id": pad_id,
        "eos_token_id": eos_ids if len(eos_ids) > 1 else eos_ids[0],
    }
    if temperature > 0.0:
        gen_kwargs["do_sample"] = True
        gen_kwargs["temperature"] = max(float(temperature), 1e-5)
        gen_kwargs["top_p"] = float(top_p)
    else:
        gen_kwargs["do_sample"] = False
        gen_kwargs["temperature"] = None
        gen_kwargs["top_p"] = None
        gen_kwargs["top_k"] = None

    with torch.no_grad():
        gen_ids = model.generate(**gen_kwargs)

    n_seq, seq_len = gen_ids.shape
    in_ids_rep = in_ids.repeat_interleave(group_size, dim=0)
    in_attn_rep = in_attn.repeat_interleave(group_size, dim=0)
    eos_t = torch.tensor(eos_ids, device=device, dtype=gen_ids.dtype)

    prompt_seqs: list[torch.Tensor] = []
    comp_seqs: list[torch.Tensor] = []
    truncated: list[bool] = []
    lengths: list[int] = []
    texts: list[str] = []

    for i in range(n_seq):
        pmask_i = in_attn_rep[i].bool()
        p_toks = in_ids_rep[i][pmask_i]
        if p_toks.numel() == 0:
            p_toks = in_ids_rep[i, -1:]

        rt = gen_ids[i, p_len:]
        eos_hits = torch.isin(rt, eos_t).nonzero(as_tuple=False)
        if eos_hits.numel() > 0:
            is_tr = False
            rlen = int(eos_hits[0].item()) + 1
        else:
            is_tr = True
            non_pad = int((rt != pad_id).sum().item())
            rlen = max(1, non_pad)
        rlen = max(1, min(rlen, max(1, seq_len - p_len)))
        c_toks = rt[:rlen]

        prompt_seqs.append(p_toks)
        comp_seqs.append(c_toks)
        truncated.append(bool(is_tr))
        lengths.append(int(rlen))
        if is_smoke:
            texts.append("")
        else:
            texts.append(tokenizer.decode(c_toks, skip_special_tokens=True))

    repacked = repack_right_padded(prompt_seqs, comp_seqs, pad_id=pad_id, device=device)
    repacked["truncated"] = truncated
    repacked["lengths"] = lengths
    repacked["texts"] = texts
    repacked["comp_seqs"] = comp_seqs
    return repacked


# =============================================================================
# 6. Full-Weight BF16 Optimizer (`FP32MasterAdamW` + Optional `bf16_adamw`)
# =============================================================================


class FP32MasterAdamW:
    """Full-Weight BF16 AdamW backed by exact FP32 master weights (zero BF16-RTN update sticking)."""

    def __init__(
        self,
        named_params: Iterable[tuple[str, nn.Parameter]],
        *,
        lr: float = 3e-6,
        betas: tuple[float, float] = (0.9, 0.999),
        eps: float = 1e-8,
        weight_decay: float = 0.0,
    ) -> None:
        self.lr = float(lr)
        self.beta1 = float(betas[0])
        self.beta2 = float(betas[1])
        self.eps = float(eps)
        self.weight_decay = float(weight_decay)
        self.step_count = 0

        self.params: list[nn.Parameter] = []
        self.masters: list[torch.Tensor] = []
        self.exp_avg: list[torch.Tensor] = []
        self.exp_avg_sq: list[torch.Tensor] = []
        for _, p in named_params:
            if not p.requires_grad:
                continue
            self.params.append(p)
            self.masters.append(p.detach().float().clone())
            self.exp_avg.append(torch.zeros_like(p, dtype=torch.float32))
            self.exp_avg_sq.append(torch.zeros_like(p, dtype=torch.float32))

    def zero_grad(self, set_to_none: bool = True) -> None:
        for p in self.params:
            if set_to_none:
                p.grad = None
            elif p.grad is not None:
                p.grad.zero_()

    @torch.no_grad()
    def step(self) -> None:
        self.step_count += 1
        bc1 = 1.0 - (self.beta1 ** self.step_count) if self.beta1 > 0.0 else 1.0
        bc2 = 1.0 - (self.beta2 ** self.step_count)
        step_size = self.lr / bc1
        inv_sqrt_bc2 = 1.0 / math.sqrt(bc2)

        for p, master, m, v in zip(self.params, self.masters, self.exp_avg, self.exp_avg_sq):
            if p.grad is None:
                continue
            g = p.grad.detach().float()
            if self.weight_decay != 0.0:
                master.mul_(1.0 - self.lr * self.weight_decay)
            if self.beta1 > 0.0:
                m.mul_(self.beta1).add_(g, alpha=1.0 - self.beta1)
                m_eff = m
            else:
                m_eff = g
            v.mul_(self.beta2).addcmul_(g, g, value=1.0 - self.beta2)
            denom = v.sqrt().mul_(inv_sqrt_bc2).add_(self.eps)
            master.addcdiv_(m_eff, denom, value=-step_size)
            p.data.copy_(master.to(p.dtype))


def build_optimizer(model: nn.Module, *, opt_name: str, lr: float) -> Any:
    if opt_name == "fp32_master_adamw":
        return FP32MasterAdamW(model.named_parameters(), lr=lr, betas=(0.9, 0.999), eps=1e-8, weight_decay=0.0)
    if opt_name == "bf16_adamw":
        return torch.optim.AdamW(
            [p for p in model.parameters() if p.requires_grad],
            lr=lr,
            betas=(0.9, 0.999),
            eps=1e-8,
            weight_decay=0.0,
        )
    raise ValueError(f"Unknown optimizer: {opt_name}")


# =============================================================================
# 7. Robust Boxed-Answer Extraction & SymPy / Numeric Equivalence Math Grader
# =============================================================================

try:
    import sympy as _sp
    from sympy.parsing.sympy_parser import (
        convert_xor as _sp_convert_xor,
        implicit_multiplication_application as _sp_implicit_mul,
        parse_expr as _sp_parse_expr,
        standard_transformations as _sp_std_transforms,
    )

    _SYMPY_AVAILABLE = True
    _SYMPY_TRANSFORMS = _sp_std_transforms + (_sp_implicit_mul, _sp_convert_xor)
    _SYMPY_LOCALS: dict[str, Any] = {
        "pi": _sp.pi,
        "oo": _sp.oo,
        "i": _sp.I,
        "I": _sp.I,
        "e": _sp.E,
        "sqrt": _sp.sqrt,
        "sin": _sp.sin,
        "cos": _sp.cos,
        "tan": _sp.tan,
        "log": _sp.log,
        "ln": _sp.log,
        "exp": _sp.exp,
        "Abs": _sp.Abs,
    }
except Exception:
    _SYMPY_AVAILABLE = False
    _sp = None  # type: ignore[assignment]
    _SYMPY_TRANSFORMS = ()
    _SYMPY_LOCALS = {}


def _extract_brace_content(text: str, start_after_open_brace: int) -> tuple[str | None, int]:
    """Extract balanced `{...}` content starting right after `{`."""
    i = start_after_open_brace
    depth = 1
    chars: list[str] = []
    n = len(text)
    while i < n and depth > 0:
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
    if depth != 0:
        return None, i
    return "".join(chars).strip(), i


def extract_last_boxed(text: str) -> str | None:
    """Extract the last `\\boxed{...}`, `\\fbox{...}`, or `\\boxed <tok>` answer cleanly."""
    best_pos = -1
    best_val: str | None = None

    for cmd in ("\\boxed{", "\\fbox{"):
        pos = text.rfind(cmd)
        if pos > best_pos:
            val, _ = _extract_brace_content(text, pos + len(cmd))
            if val is not None:
                best_pos = pos
                best_val = val

    for m in re.finditer(r"\\boxed\s+([^\s$}]+)", text):
        if m.start() > best_pos:
            best_pos = m.start()
            best_val = m.group(1).strip().rstrip(".,;")

    return best_val


def _strip_latex_wrapper_cmd(s: str, cmd: str) -> str:
    """Replace `\\cmd{body}` with `body` using brace balancing."""
    target = f"\\{cmd}{{"
    while True:
        idx = s.find(target)
        if idx == -1:
            break
        body, end = _extract_brace_content(s, idx + len(target))
        if body is None:
            break
        s = s[:idx] + body + s[end:]
    return s


def _expand_nested_frac_shorthand(s: str) -> str:
    """Expand balanced `\\frac{...}b` (including nested braces like `\\frac{\\sqrt{3}}2`) -> `\\frac{...}{b}`."""
    pos = 0
    while True:
        idx = s.find("\\frac", pos)
        if idx == -1:
            break
        j = idx + len("\\frac")
        while j < len(s) and s[j].isspace():
            j += 1
        if j < len(s) and s[j] == "{":
            body, after_num = _extract_brace_content(s, j + 1)
            if body is not None:
                k = after_num
                while k < len(s) and s[k].isspace():
                    k += 1
                if k < len(s) and s[k] != "{" and re.match(r"[0-9a-zA-Z]", s[k]):
                    s = s[:after_num] + "{" + s[k] + "}" + s[k + 1 :]
                    pos = after_num + 3
                    continue
                pos = after_num
                continue
        pos = idx + len("\\frac")
    return s


def _expand_shorthand_latex(s: str) -> str:
    """Normalize shorthand LaTeX like `\\frac12`, `\\frac{a}b`, `\\frac{\\sqrt{3}}2`, and `\\sqrt2`."""
    s = re.sub(r"\\frac\s*([0-9a-zA-Z])\s*([0-9a-zA-Z])", r"\\frac{\1}{\2}", s)
    s = re.sub(r"\\frac\s*([0-9a-zA-Z])\s*\{", r"\\frac{\1}{", s)
    s = re.sub(r"\\frac\s*(\{[^{}]+\})\s*([0-9a-zA-Z])", r"\\frac\1{\2}", s)
    s = _expand_nested_frac_shorthand(s)
    s = re.sub(r"\\sqrt\s*([0-9a-zA-Z])", r"\\sqrt{\1}", s)
    return s


def normalize_latex_answer(raw: str) -> str:
    """Canonicalize LaTeX math answer strings for exact string + downstream symbolic grading."""
    s = raw.strip()
    for l_del, r_del in (("$$", "$$"), ("$", "$"), ("\\(", "\\)"), ("\\[", "\\]")):
        if s.startswith(l_del) and s.endswith(r_del) and len(s) >= len(l_del) + len(r_del):
            s = s[len(l_del) : len(s) - len(r_del)].strip()
    for cmd in ("text", "textbf", "textrm", "mathrm", "mathbf", "mbox", "operatorname", "displaystyle"):
        s = _strip_latex_wrapper_cmd(s, cmd)
    s = s.replace("\\displaystyle", "")
    s = s.replace("\\left", "").replace("\\right", "")
    s = s.replace("\\big", "").replace("\\Big", "").replace("\\bigg", "").replace("\\Bigg", "")
    s = s.replace("\\dfrac", "\\frac").replace("\\tfrac", "\\frac").replace("\\cfrac", "\\frac")
    s = s.replace("\\$", "").replace("$", "")
    s = s.replace("\\%", "").replace("%", "")
    s = s.replace("^{\\circ}", "").replace("^\\circ", "").replace("\\circ", "").replace("°", "")
    s = s.replace("\\,", "").replace("\\;", "").replace("\\:", "").replace("\\!", "")
    s = s.replace("\\quad", "").replace("\\qquad", "").replace("~", "")
    s = s.replace("\\cdot", "*").replace("\\times", "*").replace("\\div", "/")
    s = s.replace("−", "-").replace("–", "-")
    s = _expand_shorthand_latex(s)
    s = re.sub(r"\s+", "", s)
    s = s.rstrip(".")
    return s


def _strip_single_lhs_var(s: str) -> str:
    m = re.fullmatch(r"[a-zA-Z](?:_[0-9a-zA-Z]+|\([a-zA-Z]\))?=(.+)", s)
    return m.group(1) if m else s


def parse_numeric_expr(raw: str) -> float | None:
    """Fast deterministic numeric parser for integers, decimals, and simple fractions."""
    s = normalize_latex_answer(raw).replace(",", "")
    if not s:
        return None
    m_frac = re.fullmatch(r"([-+]?)\\frac\{([-+]?[0-9]+(?:\.[0-9]+)?)\}\{([-+]?[0-9]+(?:\.[0-9]+)?)\}", s)
    if m_frac:
        try:
            sign = -1.0 if m_frac.group(1) == "-" else 1.0
            num, den = float(m_frac.group(2)), float(m_frac.group(3))
            return sign * num / den if abs(den) > 1e-12 else None
        except ValueError:
            return None
    m_slash = re.fullmatch(r"([-+]?[0-9]+(?:\.[0-9]+)?)/([-+]?[0-9]+(?:\.[0-9]+)?)", s)
    if m_slash:
        try:
            num, den = float(m_slash.group(1)), float(m_slash.group(2))
            return num / den if abs(den) > 1e-12 else None
        except ValueError:
            return None
    m_num = re.fullmatch(r"[-+]?(?:[0-9]+(?:\.[0-9]+)?|\.[0-9]+)(?:[eE][-+]?[0-9]+)?", s)
    if m_num:
        try:
            val = float(m_num.group(0))
            return val if math.isfinite(val) else None
        except ValueError:
            return None
    return None


def _latex_to_sympy_expr_str(s: str) -> str:
    """Convert normalized LaTeX math string into a SymPy-parseable expression string."""
    out = s
    for _ in range(16):
        idx = out.find("\\frac{")
        if idx == -1:
            break
        num, after_num = _extract_brace_content(out, idx + len("\\frac{"))
        if num is None or after_num >= len(out) or out[after_num] != "{":
            break
        den, after_den = _extract_brace_content(out, after_num + 1)
        if den is None:
            break
        out = out[:idx] + f"(({num})/({den}))" + out[after_den:]

    for _ in range(16):
        m_n = re.search(r"\\sqrt\[([^\]]+)\]\{", out)
        if not m_n:
            break
        body, after_b = _extract_brace_content(out, m_n.end())
        if body is None:
            break
        out = out[: m_n.start()] + f"(({body})**(1/({m_n.group(1)})))" + out[after_b:]

    for _ in range(16):
        idx = out.find("\\sqrt{")
        if idx == -1:
            break
        body, after_b = _extract_brace_content(out, idx + len("\\sqrt{"))
        if body is None:
            break
        out = out[:idx] + f"sqrt({body})" + out[after_b:]

    out = out.replace("\\pi", "pi")
    out = out.replace("\\infty", "oo")
    for fn in ("sin", "cos", "tan", "log", "ln", "exp"):
        out = out.replace(f"\\{fn}", fn)
    out = re.sub(r"(?<=[0-9]),(?=[0-9]{3}(?:[^0-9]|$))", "", out)
    out = out.replace("^{", "**(").replace("{", "(").replace("}", ")")
    return out


def _split_top_level_commas(s: str) -> list[str]:
    parts: list[str] = []
    buf: list[str] = []
    depth = 0
    for ch in s:
        if ch in "([{":
            depth += 1
            buf.append(ch)
        elif ch in ")]}":
            depth = max(0, depth - 1)
            buf.append(ch)
        elif ch == "," and depth == 0:
            parts.append("".join(buf))
            buf = []
        else:
            buf.append(ch)
    parts.append("".join(buf))
    return parts


def _sympy_atom_equiv(a_norm: str, b_norm: str) -> bool:
    if a_norm == b_norm:
        return True
    na = parse_numeric_expr(a_norm)
    nb = parse_numeric_expr(b_norm)
    if na is not None and nb is not None:
        return abs(na - nb) <= 1e-4 * max(1.0, abs(nb))
    if not _SYMPY_AVAILABLE:
        return False
    if len(a_norm) > 180 or len(b_norm) > 180:
        return False
    ea_s = _latex_to_sympy_expr_str(a_norm)
    eb_s = _latex_to_sympy_expr_str(b_norm)
    if "\\" in ea_s or "\\" in eb_s or not ea_s or not eb_s:
        return False
    try:
        ea = _sp_parse_expr(ea_s, local_dict=_SYMPY_LOCALS, transformations=_SYMPY_TRANSFORMS, evaluate=True)
        eb = _sp_parse_expr(eb_s, local_dict=_SYMPY_LOCALS, transformations=_SYMPY_TRANSFORMS, evaluate=True)
        if ea == eb:
            return True
        diff = ea - eb
        if not diff.free_symbols:
            try:
                va = complex(ea.evalf())
                vb = complex(eb.evalf())
                if math.isfinite(va.real) and math.isfinite(va.imag) and math.isfinite(vb.real) and math.isfinite(vb.imag):
                    if abs(va - vb) <= 1e-4 * max(1.0, abs(vb)):
                        return True
            except Exception:
                pass
        try:
            if _sp.simplify(diff) == 0:
                return True
        except Exception:
            pass
    except Exception:
        return False
    return False


def math_answers_equivalent(pred_raw: str, gold_raw: str) -> bool:
    """Robust equivalence grader supporting exact LaTeX, numeric, SymPy algebraic, tuples, and sets."""
    p = normalize_latex_answer(pred_raw)
    g = normalize_latex_answer(gold_raw)
    if not p or not g:
        return False
    if p == g:
        return True

    if ("=" in p) != ("=" in g):
        p = _strip_single_lhs_var(p)
        g = _strip_single_lhs_var(g)
        if p == g:
            return True

    if p.replace(",", "") == g.replace(",", ""):
        return True

    if len(p) >= 2 and len(g) >= 2 and p[0] == g[0] and p[-1] == g[-1] and p[0] in "([{" and p[-1] in ")]}":
        p_parts = _split_top_level_commas(p[1:-1])
        g_parts = _split_top_level_commas(g[1:-1])
        if len(p_parts) == len(g_parts) and len(p_parts) > 1:
            return all(_sympy_atom_equiv(pa, ga) for pa, ga in zip(p_parts, g_parts))

    if "," in p and "," in g:
        p_no_th = re.sub(r"(?<=[0-9]),(?=[0-9]{3}(?:[^0-9]|$))", "", p)
        g_no_th = re.sub(r"(?<=[0-9]),(?=[0-9]{3}(?:[^0-9]|$))", "", g)
        p_parts = _split_top_level_commas(p_no_th)
        g_parts = _split_top_level_commas(g_no_th)
        if len(p_parts) == len(g_parts) and len(p_parts) > 1:
            used = [False] * len(g_parts)
            matched_all = True
            for pa in p_parts:
                found = False
                for j, ga in enumerate(g_parts):
                    if (not used[j]) and _sympy_atom_equiv(pa, ga):
                        used[j] = True
                        found = True
                        break
                if not found:
                    matched_all = False
                    break
            if matched_all:
                return True

    return _sympy_atom_equiv(p, g)


def extract_math_prediction(text: str) -> str | None:
    """Extract final answer candidate from model completion (`\\boxed{...}`, `\\fbox{...}`, `####`, or explicit final phrase)."""
    boxed = extract_last_boxed(text)
    if boxed is not None:
        return boxed
    m_hash = re.search(r"####\s*([^\n]+)", text)
    if m_hash:
        return m_hash.group(1).strip()
    m_fin = re.search(r"(?:final answer|the answer)\s*(?:is|=|:)\s*\$?([^\n.$]+)\$?", text, flags=re.IGNORECASE)
    if m_fin:
        return m_fin.group(1).strip().rstrip(".,;")
    return None


def verify_math_answer(text: str, gold_str: str, is_truncated: bool) -> float:
    """Strict verifiable binary reward `R_correct in {0.0, 1.0}` (truncated completions -> 0.0)."""
    if is_truncated:
        return 0.0
    pred = extract_math_prediction(text)
    if pred is None:
        return 0.0
    return 1.0 if math_answers_equivalent(pred, gold_str) else 0.0


# =============================================================================
# 8. Dataset Loaders (`MATH-lighteval` L3-5 Deduplicated vs ALL 500 `MATH-500`)
# =============================================================================

SYSTEM_PROMPT_MATH = (
    "You are a careful mathematical problem solver. Show your complete step-by-step reasoning "
    "with clear intermediate equations, and put your final answer inside \\boxed{}."
)


def format_prompt_chat(tokenizer: Any, question: str) -> str:
    if tokenizer is not None and hasattr(tokenizer, "apply_chat_template") and getattr(tokenizer, "chat_template", None):
        msgs = [
            {"role": "system", "content": SYSTEM_PROMPT_MATH},
            {"role": "user", "content": f"Solve the following problem step by step:\n\n{question}"},
        ]
        try:
            return str(tokenizer.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True))
        except Exception:
            pass
    return f"{SYSTEM_PROMPT_MATH}\n\nProblem: {question}\n\nSolution:\n"


def load_g2_s2_base_datasets(
    tokenizer: Any,
    *,
    n_eval: int = 200,
    eval_slice_seed: int = 2026,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], dict[str, Any]]:
    """Load `MATH-lighteval:train` (L3-5, deduplicated against ALL 500 `MATH-500` items) and fixed `n_eval=200` eval."""
    from datasets import load_dataset  # type: ignore[import-not-found]

    ds_tr = load_dataset("DigitalLearningGmbH/MATH-lighteval", "default", split="train")
    train_items: list[dict[str, Any]] = []
    skipped_no_boxed = 0
    target_train_levels = {"Level 3": 3, "Level 4": 4, "Level 5": 5}
    for idx, row in enumerate(ds_tr):
        lvl_str = str(row.get("level", "")).strip()
        if lvl_str not in target_train_levels:
            continue
        sol = str(row.get("solution", ""))
        gold_str = extract_last_boxed(sol)
        if not gold_str:
            skipped_no_boxed += 1
            continue
        q = str(row["problem"]).strip()
        train_items.append(
            {
                "id": f"math_le_tr_{idx}",
                "question": q,
                "gold_str": gold_str,
                "level": target_train_levels[lvl_str],
                "type": str(row.get("type", "")),
                "source": "DigitalLearningGmbH/MATH-lighteval:train:L3-5",
            }
        )

    ds_ev = load_dataset("HuggingFaceH4/MATH-500", split="test")
    by_level: dict[int, list[dict[str, Any]]] = {3: [], 4: [], 5: []}
    full_math500_q_raw: set[str] = set()
    full_math500_q_norm: set[str] = set()
    total_math500_count = 0
    for idx, row in enumerate(ds_ev):
        total_math500_count += 1
        q = str(row["problem"]).strip()
        full_math500_q_raw.add(q)
        full_math500_q_norm.add(re.sub(r"\s+", " ", q).strip())
        lvl = int(row.get("level", 0))
        if lvl not in by_level:
            continue
        ans_str = str(row.get("answer", "")).strip()
        if not ans_str:
            ans_str = extract_last_boxed(str(row.get("solution", ""))) or ""
        if not ans_str:
            continue
        by_level[lvl].append(
            {
                "id": str(row.get("unique_id", f"math500_ev_{idx}")),
                "question": q,
                "gold_str": ans_str,
                "level": lvl,
                "subject": str(row.get("subject", "")),
                "source": "HuggingFaceH4/MATH-500:test:L3-5",
            }
        )

    # Deterministic proportional stratified slice across levels 3-5 (seed-independent fixed eval benchmark)
    total_avail = sum(len(v) for v in by_level.values())
    n_eval_eff = min(int(n_eval), total_avail)
    raw_alloc = {lvl: n_eval_eff * len(by_level[lvl]) / float(total_avail) for lvl in (3, 4, 5)}
    alloc = {lvl: min(len(by_level[lvl]), int(math.floor(raw_alloc[lvl]))) for lvl in (3, 4, 5)}
    rem = n_eval_eff - sum(alloc.values())
    for lvl in sorted((3, 4, 5), key=lambda k: raw_alloc[k] - alloc[k], reverse=True):
        if rem <= 0:
            break
        if alloc[lvl] < len(by_level[lvl]):
            alloc[lvl] += 1
            rem -= 1

    rng_ev = random.Random(eval_slice_seed)
    eval_items: list[dict[str, Any]] = []
    for lvl in (3, 4, 5):
        bucket = sorted(by_level[lvl], key=lambda r: r["id"])
        rng_ev.shuffle(bucket)
        eval_items.extend(bucket[: alloc[lvl]])
    rng_ev.shuffle(eval_items)

    # Deduplicate against ALL 500 MATH-500 test items (exact raw + normalized whitespace)
    eval_q_raw = full_math500_q_raw | {r["question"] for r in eval_items}
    eval_q_norm = full_math500_q_norm | {re.sub(r"\s+", " ", r["question"]).strip() for r in eval_items}
    clean_train = [
        r for r in train_items
        if (r["question"] not in eval_q_raw)
        and (re.sub(r"\s+", " ", r["question"]).strip() not in eval_q_norm)
    ]
    overlap_cnt = len(train_items) - len(clean_train)
    train_items = clean_train

    # Hard assertion: zero residual MATH-500 overlap in train pool
    residual_overlap = sum(
        1 for r in train_items
        if (r["question"] in full_math500_q_raw) or (re.sub(r"\s+", " ", r["question"]).strip() in full_math500_q_norm)
    )
    assert residual_overlap == 0, f"MATH-500 deduplication failed: {residual_overlap} items still overlap!"

    for rec in train_items:
        rec["prompt"] = format_prompt_chat(tokenizer, rec["question"])
    for rec in eval_items:
        rec["prompt"] = format_prompt_chat(tokenizer, rec["question"])

    eval_id_hash = hashlib.sha256(",".join(r["id"] for r in eval_items).encode("utf-8")).hexdigest()[:16]
    info = {
        "train_source": "DigitalLearningGmbH/MATH-lighteval (default, train, Level 3-5)",
        "train_pool_size": len(train_items),
        "train_skipped_no_boxed": skipped_no_boxed,
        "train_level_counts": {str(k): int(v) for k, v in sorted(Counter(r["level"] for r in train_items).items())},
        "eval_source": "HuggingFaceH4/MATH-500 (test, Level 3-5 stratified)",
        "eval_size": len(eval_items),
        "eval_slice_seed": eval_slice_seed,
        "eval_level_counts": {str(k): int(v) for k, v in sorted(Counter(r["level"] for r in eval_items).items())},
        "eval_ids_sha256_16": eval_id_hash,
        "eval_item_ids": [r["id"] for r in eval_items],
        "math500_total_checked_for_dedup": total_math500_count,
        "train_eval_overlap_removed": overlap_cnt,
        "verified_zero_math500_in_train": True,
    }
    return train_items, eval_items, info


def build_smoke_base_datasets(
    *,
    n_train: int = 32,
    n_eval: int = 16,
    eval_slice_seed: int = 2026,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], dict[str, Any]]:
    rng = random.Random(eval_slice_seed)
    train_items: list[dict[str, Any]] = []
    for i in range(n_train):
        a = rng.randint(10, 99)
        b = rng.randint(2, 19)
        lvl = 3 + (i % 3)
        train_items.append(
            {
                "id": f"smoke_tr_{i}",
                "question": f"Compute {a} * {b} + {lvl}.",
                "prompt": f"smoke_prompt_tr_{i}",
                "gold_str": str(a * b + lvl),
                "level": lvl,
                "source": "synthetic_smoke",
            }
        )
    eval_items: list[dict[str, Any]] = []
    for i in range(n_eval):
        lvl = 3 + (i % 3)
        eval_items.append(
            {
                "id": f"smoke_ev_{i}",
                "question": f"Evaluate ({i + 5})^2 - {lvl}.",
                "prompt": f"smoke_prompt_ev_{i}",
                "gold_str": str((i + 5) ** 2 - lvl),
                "level": lvl,
                "source": "synthetic_smoke",
            }
        )
    eval_id_hash = hashlib.sha256(",".join(r["id"] for r in eval_items).encode("utf-8")).hexdigest()[:16]
    info = {
        "train_source": "synthetic_smoke",
        "train_pool_size": len(train_items),
        "train_level_counts": {str(k): int(v) for k, v in sorted(Counter(r["level"] for r in train_items).items())},
        "eval_source": "synthetic_smoke",
        "eval_size": len(eval_items),
        "eval_slice_seed": eval_slice_seed,
        "eval_level_counts": {str(k): int(v) for k, v in sorted(Counter(r["level"] for r in eval_items).items())},
        "eval_ids_sha256_16": eval_id_hash,
        "eval_item_ids": [r["id"] for r in eval_items],
        "math500_total_checked_for_dedup": 0,
        "train_eval_overlap_removed": 0,
        "verified_zero_math500_in_train": True,
    }
    return train_items, eval_items, info


def score_rollouts(
    roll: dict[str, Any],
    batch_recs: list[dict[str, Any]],
    *,
    group_size: int,
    is_smoke: bool,
) -> list[float]:
    """Compute binary verifiable correctness reward `R_correct in {0.0, 1.0}` (truncated -> 0.0)."""
    rewards: list[float] = []
    n_seq = len(roll["lengths"])
    for i in range(n_seq):
        b_idx = i // group_size
        is_tr = roll["truncated"][i]
        if is_tr:
            rewards.append(0.0)
            continue
        if is_smoke:
            tok_sum = int(roll["comp_seqs"][i].sum().item())
            rewards.append(1.0 if (tok_sum % 3 == 0) else 0.0)
        else:
            rec = batch_recs[b_idx]
            rewards.append(verify_math_answer(roll["texts"][i], rec["gold_str"], is_tr))
    return rewards


# =============================================================================
# 9. Live Step Diagnostics & Held-Out Greedy Eval (with Per-Item Binary Flags)
# =============================================================================


def compute_step_diagnostics(
    *,
    acc_rewards: Sequence[float],
    sop_penalties: Sequence[float],
    advantages: Sequence[float],
    pg_seq_mask: Sequence[float],
    kl_seq_mask: Sequence[float],
    truncated: Sequence[bool],
    lengths: Sequence[int],
    prompts_per_step: int,
    group_size: int,
    l_max: int,
    l_cache: int,
) -> dict[str, Any]:
    """Compute live step diagnostics using `pg_seq_mask` for PG advantage signal and `kl_seq_mask` for KL coverage."""
    n = len(acc_rewards)
    assert n == prompts_per_step * group_size
    ramp_thresh = l_max - l_cache

    surv_advs: list[float] = []
    unmasked_advs: list[float] = []
    short_fail_advs: list[float] = []
    surv_fail_advs: list[float] = []
    success_advs: list[float] = []
    trunc_eff_advs: list[float] = []

    n_success = 0
    n_surv_fail = 0
    n_short_fail = 0
    n_ramp_fail = 0
    n_trunc = 0

    for i in range(n):
        is_tr = bool(truncated[i])
        is_ok = acc_rewards[i] > 0.5
        a_i = float(advantages[i])
        m_i = float(pg_seq_mask[i])
        ln_i = int(lengths[i])

        if m_i > 0.5:
            unmasked_advs.append(a_i)
        if is_tr:
            n_trunc += 1
            trunc_eff_advs.append(m_i * a_i)
        else:
            if m_i > 0.5:
                surv_advs.append(a_i)
            if is_ok:
                n_success += 1
                success_advs.append(a_i)
            else:
                n_surv_fail += 1
                surv_fail_advs.append(a_i)
                if ln_i <= ramp_thresh:
                    n_short_fail += 1
                    short_fail_advs.append(a_i)
                else:
                    n_ramp_fail += 1

    n_groups_pos_fail = 0
    n_groups_has_surv_fail = 0
    max_group_surv_sum_abs = 0.0

    for p_idx in range(prompts_per_step):
        s0 = p_idx * group_size
        s1 = s0 + group_size
        has_surv_fail = False
        has_pos_surv_fail = False
        grp_surv_sum = 0.0
        for i in range(s0, s1):
            if not truncated[i]:
                if pg_seq_mask[i] > 0.5:
                    grp_surv_sum += float(advantages[i])
                if acc_rewards[i] <= 0.5:
                    has_surv_fail = True
                    if pg_seq_mask[i] > 0.5 and advantages[i] > POS_ADV_TOL:
                        has_pos_surv_fail = True
        if has_surv_fail:
            n_groups_has_surv_fail += 1
        if has_pos_surv_fail:
            n_groups_pos_fail += 1
        max_group_surv_sum_abs = max(max_group_surv_sum_abs, abs(grp_surv_sum))

    mean_adv_surv_net = float(np.mean(surv_advs)) if surv_advs else 0.0
    mean_adv_unmasked_net = float(np.mean(unmasked_advs)) if unmasked_advs else 0.0
    mean_adv_all_net = float(np.mean([m * a for m, a in zip(pg_seq_mask, advantages)])) if n > 0 else 0.0

    return {
        "train_pass1": round(float(n_success) / float(max(1, n)), 6),
        "train_trunc_rate": round(float(n_trunc) / float(max(1, n)), 6),
        "train_mean_len": round(float(np.mean(lengths)) if lengths else 0.0, 2),
        "pg_active_frac": round(float(np.mean(pg_seq_mask)) if pg_seq_mask else 0.0, 6),
        "kl_active_frac": round(float(np.mean(kl_seq_mask)) if kl_seq_mask else 0.0, 6),
        "pos_fail_grp_frac": round(float(n_groups_pos_fail) / float(max(1, prompts_per_step)), 6),
        "mean_adv_short_fail": round(float(np.mean(short_fail_advs)), 6) if short_fail_advs else None,
        "mean_adv_surv_fail": round(float(np.mean(surv_fail_advs)), 6) if surv_fail_advs else None,
        "mean_adv_surv_net": round(mean_adv_surv_net, 8),
        "mean_adv_unmasked_net": round(mean_adv_unmasked_net, 8),
        "mean_adv_all_net": round(mean_adv_all_net, 8),
        "mean_adv_success": round(float(np.mean(success_advs)), 6) if success_advs else None,
        "mean_adv_trunc_effective": round(float(np.mean(trunc_eff_advs)), 6) if trunc_eff_advs else None,
        "mean_sop_penalty": round(float(np.mean(sop_penalties)) if sop_penalties else 0.0, 6),
        "max_group_surv_sum_abs": float(max_group_surv_sum_abs),
        "counts": {
            "n_total": n,
            "n_success": n_success,
            "n_surv_fail": n_surv_fail,
            "n_short_fail": n_short_fail,
            "n_ramp_fail": n_ramp_fail,
            "n_trunc": n_trunc,
            "n_unmasked_surv": len(surv_advs),
            "n_groups": prompts_per_step,
            "n_groups_pos_fail": n_groups_pos_fail,
            "n_groups_has_surv_fail": n_groups_has_surv_fail,
        },
        "_sums": {
            "short_fail_sum": float(sum(short_fail_advs)),
            "surv_fail_sum": float(sum(surv_fail_advs)),
            "surv_net_sum": float(sum(surv_advs)),
            "all_net_sum": float(sum(m * a for m, a in zip(pg_seq_mask, advantages))),
            "success_sum": float(sum(success_advs)),
        },
    }


def evaluate_greedy(
    model: nn.Module,
    ref_model: nn.Module,
    tokenizer: Any,
    eval_recs: list[dict[str, Any]],
    *,
    max_new_tokens: int,
    pad_id: int,
    eos_ids: list[int],
    device: torch.device,
    is_smoke: bool,
    eval_seed: int,
    eval_batch_size: int,
    mb_size: int,
) -> dict[str, Any]:
    """Deterministic greedy (`T=0.0`, `do_sample=False`) held-out MATH-500 evaluation with per-item binary flags."""
    t0 = time.perf_counter()
    all_r: list[float] = []
    all_tr: list[bool] = []
    all_len: list[int] = []
    by_lvl_r: dict[int, list[float]] = {3: [], 4: [], 5: []}
    kl_num = 0.0
    kl_den = 0.0

    bs = len(eval_recs) if is_smoke else max(1, int(eval_batch_size))
    eval_lp_mb = max(int(mb_size), 16) if not is_smoke else max(int(mb_size), 8)
    for e0 in range(0, len(eval_recs), bs):
        sub = eval_recs[e0 : e0 + bs]
        roll = generate_and_repack_rollouts(
            model,
            tokenizer,
            sub,
            group_size=1,
            max_new_tokens=max_new_tokens,
            temperature=0.0,
            top_p=1.0,
            pad_id=pad_id,
            eos_ids=eos_ids,
            device=device,
            is_smoke=is_smoke,
            step_seed=eval_seed + e0,
        )
        rews = score_rollouts(roll, sub, group_size=1, is_smoke=is_smoke)
        all_r.extend(rews)
        all_tr.extend(roll["truncated"])
        all_len.extend(roll["lengths"])
        for rec, rv in zip(sub, rews):
            lvl = int(rec.get("level", 3))
            if lvl in by_lvl_r:
                by_lvl_r[lvl].append(rv)

        lp_cur = compute_batched_logprobs_nodiff(
            model, roll["packed_ids"], roll["packed_attn"], mb_size=eval_lp_mb, tot_lens=roll["tot_lens"]
        )
        lp_ref = compute_batched_logprobs_nodiff(
            ref_model, roll["packed_ids"], roll["packed_attn"], mb_size=eval_lp_mb, tot_lens=roll["tot_lens"]
        )
        kl_tok = schulman_k3_kl(lp_cur, lp_ref, roll["rmask"])
        kl_num += float(kl_tok.sum().item())
        kl_den += float(roll["rmask"].sum().item())

    n_ev = max(1, len(all_r))
    correct_flags = [1 if rv > 0.5 else 0 for rv in all_r]
    trunc_flags = [1 if bool(t) else 0 for t in all_tr]
    return {
        "pass1": round(float(sum(correct_flags)) / float(n_ev), 6),
        "trunc_rate": round(float(sum(trunc_flags)) / float(n_ev), 6),
        "mean_len": round(float(np.mean(all_len)) if all_len else 0.0, 2),
        "p50_len": round(float(np.percentile(all_len, 50)) if all_len else 0.0, 2),
        "p90_len": round(float(np.percentile(all_len, 90)) if all_len else 0.0, 2),
        "kl_to_ref": round(kl_num / max(1.0, kl_den), 6),
        "n_eval": len(correct_flags),
        "level_pass1": {
            str(lvl): (round(float(np.mean(vals)), 5) if vals else None) for lvl, vals in by_lvl_r.items()
        },
        "eval_correct_flags": correct_flags,
        "eval_trunc_flags": trunc_flags,
        "eval_lengths": [int(x) for x in all_len],
        "eval_seconds": round(time.perf_counter() - t0, 2),
    }


# =============================================================================
# 10. Training Step (Exact Dr. GRPO `1 / L_max`, Decoupled PG vs KL Masks)
# =============================================================================


def compute_decoupled_dr_grpo_token_loss(
    lp_mb: torch.Tensor,
    ref_lp_mb: torch.Tensor,
    pg_rmask_mb: torch.Tensor,
    kl_rmask_mb: torch.Tensor,
    adv_mb: torch.Tensor,
    beta_kl: float,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Compute exact on-policy Dr. GRPO per-token loss with decoupled PG and KL masks.

    Returns `(tok_loss, tok_pg, tok_kl_act)`:
      - `tok_pg` is strictly masked by `pg_rmask_mb` via `torch.where` (zero PG grad where masked).
      - `tok_kl_act` is strictly masked by `kl_rmask_mb` via `torch.where` (zero KL grad where masked).
      - In `A1b_keep_plus_sop_kl_unmasked`, truncated completion tokens have `pg_rmask=0` and
        `kl_rmask=1`, so they contribute ZERO PG gradient (identical to `A1`) and FULL `beta_kl * k3`
        anchoring gradient (identical to `A3`).
    """
    old_lp_mb = lp_mb.detach()
    log_ratio = masked_select_zero(pg_rmask_mb, (lp_mb - old_lp_mb).clamp(-8.0, 8.0))
    ratio = torch.exp(log_ratio)
    adv_tok = adv_mb.unsqueeze(-1)
    surr1 = ratio * adv_tok
    surr2 = torch.clamp(ratio, 0.8, 1.2) * adv_tok
    tok_pg = masked_select_zero(pg_rmask_mb, -torch.minimum(surr1, surr2))
    tok_kl_act = schulman_k3_kl(lp_mb, ref_lp_mb, kl_rmask_mb)
    tok_loss = tok_pg + float(beta_kl) * tok_kl_act
    return tok_loss, tok_pg, tok_kl_act


def train_one_step(
    model: nn.Module,
    ref_model: nn.Module,
    opt: Any,
    roll: dict[str, Any],
    *,
    advantages: list[float],
    pg_seq_mask: list[float],
    kl_seq_mask: list[float],
    truncated: list[bool],
    l_max: int,
    beta_kl: float,
    grad_clip: float,
    mb_size: int,
    device: torch.device,
) -> dict[str, float | int]:
    """Execute one exact on-policy Dr. GRPO (`1 / (N_seq * L_max)`) + beta_KL step across microbatches.

    Supports decoupled `pg_seq_mask` and `kl_seq_mask` (for `A1b_keep_plus_sop_kl_unmasked`).
    Enforces `0` NaNs on every forward/backward/step via hard assertions.
    """
    packed_ids = roll["packed_ids"]
    packed_attn = roll["packed_attn"]
    rmask = roll["rmask"]
    tot_lens = roll["tot_lens"]

    n_seq = int(packed_ids.shape[0])
    adv_t = torch.tensor(advantages, dtype=torch.float32, device=device)
    pg_mask_t = torch.tensor(pg_seq_mask, dtype=torch.float32, device=device)
    kl_mask_t = torch.tensor(kl_seq_mask, dtype=torch.float32, device=device)
    trunc_t = torch.tensor([1.0 if bool(t) else 0.0 for t in truncated], dtype=torch.float32, device=device)

    eff_pg_rmask = rmask * pg_mask_t.unsqueeze(-1)
    eff_kl_rmask = rmask * kl_mask_t.unsqueeze(-1)
    trunc_rmask = rmask * trunc_t.unsqueeze(-1)
    surv_rmask = rmask * (1.0 - trunc_t).unsqueeze(-1)

    total_active_pg_toks = float(eff_pg_rmask.sum().item())
    total_active_kl_toks = float(eff_kl_rmask.sum().item())
    denom_val = float(n_seq * l_max)  # Exact Dr. GRPO constant 1 / (N_seq * L_max) across ALL 5 arms!

    ref_lp_all = compute_batched_logprobs_nodiff(
        ref_model, packed_ids, packed_attn, mb_size=mb_size, tot_lens=tot_lens
    )

    has_pg_grad = total_active_pg_toks >= 1.0
    has_kl_grad = (float(beta_kl) != 0.0) and (total_active_kl_toks >= 1.0)
    if (not has_pg_grad) and (not has_kl_grad):
        cur_lp_all = compute_batched_logprobs_nodiff(
            model, packed_ids, packed_attn, mb_size=mb_size, tot_lens=tot_lens
        )
        kl_all = float(schulman_k3_kl(cur_lp_all, ref_lp_all, rmask).sum().item() / max(1.0, float(rmask.sum().item())))
        kl_tr = float(
            schulman_k3_kl(cur_lp_all, ref_lp_all, trunc_rmask).sum().item() / max(1.0, float(trunc_rmask.sum().item()))
        )
        kl_sv = float(
            schulman_k3_kl(cur_lp_all, ref_lp_all, surv_rmask).sum().item() / max(1.0, float(surv_rmask.sum().item()))
        )
        return {
            "kl_to_ref": kl_all,
            "kl_to_ref_active": 0.0,
            "kl_to_ref_pg_active": 0.0,
            "kl_to_ref_trunc": kl_tr,
            "kl_to_ref_surv": kl_sv,
            "grad_norm": 0.0,
            "loss": 0.0,
            "nan_detected": 0,
        }

    opt.zero_grad(set_to_none=True)
    model.train()

    kl_all_num = 0.0
    kl_all_den = 0.0
    kl_act_num = 0.0
    kl_act_den = 0.0
    kl_pg_num = 0.0
    kl_pg_den = 0.0
    kl_tr_num = 0.0
    kl_tr_den = 0.0
    kl_sv_num = 0.0
    kl_sv_den = 0.0
    total_loss_val = 0.0

    max_pack_len = int(packed_ids.shape[1])
    for m0 in range(0, n_seq, mb_size):
        m1 = min(n_seq, m0 + mb_size)
        mb_max_tot = max(2, int(tot_lens[m0:m1].max().item()))
        if (mb_max_tot - 1) % 128 == 64:
            mb_max_tot = min(max_pack_len, mb_max_tot + 1)
        mb_t = mb_max_tot - 1

        mb_ids = packed_ids[m0:m1, :mb_max_tot]
        mb_attn = packed_attn[m0:m1, :mb_max_tot]
        mb_pos = torch.arange(mb_t, dtype=torch.long, device=device).unsqueeze(0).expand(m1 - m0, -1)
        mb_rmask = rmask[m0:m1, :mb_t]
        mb_pg_rmask = eff_pg_rmask[m0:m1, :mb_t]
        mb_kl_rmask = eff_kl_rmask[m0:m1, :mb_t]
        mb_tr_rmask = trunc_rmask[m0:m1, :mb_t]
        mb_sv_rmask = surv_rmask[m0:m1, :mb_t]
        mb_ref_lp = ref_lp_all[m0:m1, :mb_t]
        mb_adv = adv_t[m0:m1]

        lp_mb = forward_right_padded_logprobs(model, mb_ids, mb_attn, position_ids=mb_pos)
        assert torch.isfinite(lp_mb).all(), "Non-finite logprobs in forward pass!"

        tok_loss, _, tok_kl_act = compute_decoupled_dr_grpo_token_loss(
            lp_mb, mb_ref_lp, mb_pg_rmask, mb_kl_rmask, mb_adv, beta_kl
        )
        loss_mb = tok_loss.sum() / denom_val

        assert torch.isfinite(loss_mb), f"Non-finite loss detected: {loss_mb.item()}"
        loss_mb.backward()
        total_loss_val += float(loss_mb.detach().item())

        with torch.no_grad():
            lp_det = lp_mb.detach()
            tok_kl_all = schulman_k3_kl(lp_det, mb_ref_lp, mb_rmask)
            tok_kl_pg = schulman_k3_kl(lp_det, mb_ref_lp, mb_pg_rmask)
            tok_kl_tr = schulman_k3_kl(lp_det, mb_ref_lp, mb_tr_rmask)
            tok_kl_sv = schulman_k3_kl(lp_det, mb_ref_lp, mb_sv_rmask)
            kl_all_num += float(tok_kl_all.sum().item())
            kl_all_den += float(mb_rmask.sum().item())
            kl_act_num += float(tok_kl_act.detach().sum().item())
            kl_act_den += float(mb_kl_rmask.sum().item())
            kl_pg_num += float(tok_kl_pg.sum().item())
            kl_pg_den += float(mb_pg_rmask.sum().item())
            kl_tr_num += float(tok_kl_tr.sum().item())
            kl_tr_den += float(mb_tr_rmask.sum().item())
            kl_sv_num += float(tok_kl_sv.sum().item())
            kl_sv_den += float(mb_sv_rmask.sum().item())

    for name, p in model.named_parameters():
        if p.grad is not None and not torch.isfinite(p.grad).all():
            raise RuntimeError(f"Non-finite gradient detected in parameter `{name}`!")

    grad_norm = float(torch.nn.utils.clip_grad_norm_(model.parameters(), float(grad_clip)).item())
    assert math.isfinite(grad_norm), f"Non-finite grad_norm detected: {grad_norm}"

    opt.step()
    opt.zero_grad(set_to_none=True)
    assert check_model_finite(model), "Non-finite model weights detected after optimizer.step()!"

    return {
        "kl_to_ref": kl_all_num / max(1.0, kl_all_den),
        "kl_to_ref_active": kl_act_num / max(1.0, kl_act_den),
        "kl_to_ref_pg_active": kl_pg_num / max(1.0, kl_pg_den),
        "kl_to_ref_trunc": kl_tr_num / max(1.0, kl_tr_den) if kl_tr_den > 0.0 else 0.0,
        "kl_to_ref_surv": kl_sv_num / max(1.0, kl_sv_den) if kl_sv_den > 0.0 else 0.0,
        "grad_norm": grad_norm,
        "loss": total_loss_val,
        "nan_detected": 0,
    }


# =============================================================================
# 11. Unit Assertions (A1b Orthogonal Parity & Autograd, Stats, TRL, DROP, Grader)
# =============================================================================


def run_g2_s2_unit_assertions() -> dict[str, Any]:
    """Fast preflight assertions verifying A1b exact KL/PG orthogonality, McNemar/bootstrap, TRL, DROP, & grader."""
    t0 = time.perf_counter()

    # 1. Exact DAPO soft linear ramp checks (L_max=512, L_cache=128, c=1.0 AND L_max=1024, L_cache=256)
    assert dapo_soft_overlong_penalty(300, False, l_max=512, l_cache=128, c=1.0) == 0.0
    assert dapo_soft_overlong_penalty(384, False, l_max=512, l_cache=128, c=1.0) == 0.0
    assert abs(dapo_soft_overlong_penalty(448, False, l_max=512, l_cache=128, c=1.0) - (-0.5)) < 1e-12
    assert abs(dapo_soft_overlong_penalty(512, False, l_max=512, l_cache=128, c=1.0) - (-1.0)) < 1e-12
    assert abs(dapo_soft_overlong_penalty(512, True, l_max=512, l_cache=128, c=1.0) - (-1.0)) < 1e-12
    assert dapo_soft_overlong_penalty(512, True, l_max=512, l_cache=128, c=0.0) == 0.0
    assert abs(dapo_soft_overlong_penalty(896, False, l_max=1024, l_cache=256, c=1.0) - (-0.5)) < 1e-12

    # 2. Exact TRL `scale_rewards="group"` parity & A1b orthogonal mask parity
    r_ex = [1.0, 0.0, 0.0, -0.5, -1.0, -1.0, 0.0, -1.0]
    tr_ex = [False, False, False, False, True, True, False, True]
    r_t = torch.tensor(r_ex, dtype=torch.float64)
    trl_adv = ((r_t - r_t.mean()) / (r_t.std(unbiased=True) + STD_EPS)).tolist()

    adv_a1, pg_a1, kl_a1 = compute_group_advantages_and_masks(r_ex, tr_ex, ARM_SPEC_MAP["A1_keep_plus_sop"])
    adv_a1b, pg_a1b, kl_a1b = compute_group_advantages_and_masks(
        r_ex, tr_ex, ARM_SPEC_MAP["A1b_keep_plus_sop_kl_unmasked"]
    )
    adv_a3, pg_a3, kl_a3 = compute_group_advantages_and_masks(r_ex, tr_ex, ARM_SPEC_MAP["A3_unmasked_plus_sop"])
    adv_a4, pg_a4, kl_a4 = compute_group_advantages_and_masks(r_ex, tr_ex, ARM_SPEC_MAP["A4_drop_from_mean_plus_sop"])

    trl_parity_err = float(np.max(np.abs(np.asarray(adv_a1) - np.asarray(trl_adv))))
    assert trl_parity_err < 1e-13, f"TRL group advantage mismatch: {trl_parity_err}"
    assert np.allclose(adv_a1, adv_a1b, atol=1e-13)
    assert np.allclose(adv_a1, adv_a3, atol=1e-13)

    # STRICT A1b ORTHOGONAL CONTROL ASSERTIONS:
    # A1b has IDENTICAL PG-mask to A1 AND IDENTICAL KL-mask (all 1s) to A3!
    assert pg_a1 == [1.0, 1.0, 1.0, 1.0, 0.0, 0.0, 1.0, 0.0]
    assert kl_a1 == pg_a1
    assert pg_a1b == pg_a1, f"A1b PG-mask != A1 PG-mask: {pg_a1b} vs {pg_a1}"
    assert kl_a1b == [1.0] * 8, f"A1b KL-mask != all 1s: {kl_a1b}"
    assert kl_a1b == kl_a3, f"A1b KL-mask != A3 KL-mask: {kl_a1b} vs {kl_a3}"
    assert pg_a3 == [1.0] * 8 and kl_a3 == [1.0] * 8
    assert pg_a4 == pg_a1 and kl_a4 == kl_a1

    # 3. Real PyTorch autograd gradient decomposition test for A1b vs A1 vs A3
    torch.manual_seed(777)
    lp_base = torch.randn((8, 6), dtype=torch.float64) * 0.5 - 2.0
    ref_lp_base = lp_base + torch.randn((8, 6), dtype=torch.float64) * 0.3
    rmask_base = torch.ones((8, 6), dtype=torch.float64)
    rmask_base[:, -1] = 0.0  # Simulate 1 right-pad position
    beta_test = 0.05

    def _grad_for(adv_list: list[float], pg_list: list[float], kl_list: list[float], beta: float) -> torch.Tensor:
        lp = lp_base.clone().detach().requires_grad_(True)
        pg_rm = rmask_base * torch.tensor(pg_list, dtype=torch.float64).unsqueeze(-1)
        kl_rm = rmask_base * torch.tensor(kl_list, dtype=torch.float64).unsqueeze(-1)
        adv_t = torch.tensor(adv_list, dtype=torch.float64)
        tok_loss, _, _ = compute_decoupled_dr_grpo_token_loss(lp, ref_lp_base, pg_rm, kl_rm, adv_t, beta)
        tok_loss.sum().backward()
        assert lp.grad is not None
        return lp.grad.detach().clone()

    g_a1 = _grad_for(adv_a1, pg_a1, kl_a1, beta_test)
    g_a1b = _grad_for(adv_a1b, pg_a1b, kl_a1b, beta_test)
    g_a3 = _grad_for(adv_a3, pg_a3, kl_a3, beta_test)
    g_pg_a1_only = _grad_for(adv_a1, pg_a1, kl_a1, 0.0)
    g_kl_a3_only = _grad_for([0.0] * 8, pg_a3, kl_a3, beta_test)

    # Exact identity: grad(A1b) == grad_PG(A1) + grad_KL(A3) everywhere!
    a1b_decomp_err = float((g_a1b - (g_pg_a1_only + g_kl_a3_only)).abs().max().item())
    assert a1b_decomp_err < 1e-12, f"A1b autograd decomposition failed: err={a1b_decomp_err}"

    # On surviving rows (not truncated): A1, A1b, A3 have IDENTICAL gradients
    surv_rows = [i for i, t in enumerate(tr_ex) if not t]
    trunc_rows = [i for i, t in enumerate(tr_ex) if t]
    assert float((g_a1b[surv_rows] - g_a1[surv_rows]).abs().max().item()) < 1e-12
    assert float((g_a1b[surv_rows] - g_a3[surv_rows]).abs().max().item()) < 1e-12
    # On truncated rows: A1 == 0, A1b == pure KL gradient of A3 (nonzero!), A3 == PG + KL
    assert float(g_a1[trunc_rows].abs().max().item()) == 0.0
    assert float((g_a1b[trunc_rows] - g_kl_a3_only[trunc_rows]).abs().max().item()) < 1e-12
    assert float(g_a1b[trunc_rows, :-1].abs().max().item()) > 1e-4
    # On right-padded token col (-1): strictly zero everywhere
    assert float(g_a1b[:, -1].abs().max().item()) == 0.0

    # 4. DROP zero-sum & edge cases
    assert adv_a1[1] > 0.0
    drop_surv_sum = abs(sum(adv_a4[i] for i in range(8) if not tr_ex[i]))
    assert drop_surv_sum < 1e-12, f"DROP zero-sum violated: {drop_surv_sum}"
    assert all(adv_a4[i] == 0.0 for i in range(8) if tr_ex[i])

    adv_1s, pg_1s, kl_1s = compute_group_advantages_and_masks(
        [1.0, -1.0, -1.0, -1.0], [False, True, True, True], ARM_SPEC_MAP["A4_drop_from_mean_plus_sop"]
    )
    assert adv_1s == [0.0, 0.0, 0.0, 0.0] and pg_1s == [0.0, 0.0, 0.0, 0.0] and kl_1s == [0.0, 0.0, 0.0, 0.0]

    adv_z, _, _ = compute_group_advantages_and_masks(
        [0.0, 0.0, 0.0, 0.0], [False, False, False, False], ARM_SPEC_MAP["A1_keep_plus_sop"]
    )
    assert adv_z == [0.0, 0.0, 0.0, 0.0]

    # 5. Exact McNemar & Paired Bootstrap unit tests
    assert exact_two_sided_binomial_p_half(0, 0) == 1.0
    assert exact_two_sided_binomial_p_half(0, 1) == 1.0
    assert exact_two_sided_binomial_p_half(5, 10) == 1.0
    assert abs(exact_two_sided_binomial_p_half(0, 10) - (1.0 / 512.0)) < 1e-15
    assert abs(exact_two_sided_binomial_p_half(2, 14) - (212.0 / 16384.0)) < 1e-15
    assert abs(exact_two_sided_binomial_p_half(5, 25) - (136812.0 / 33554432.0)) < 1e-15

    mc_hi = [1] * 12 + [0] * 2 + [1] * 10 + [0] * 6
    mc_lo = [0] * 12 + [1] * 2 + [1] * 10 + [0] * 6
    mc_res = exact_mcnemar_test(mc_hi, mc_lo)
    mc_rev = exact_mcnemar_test(mc_lo, mc_hi)
    assert mc_res["n10_hi_only"] == 12 and mc_res["n01_lo_only"] == 2 and mc_res["n_discordant"] == 14
    assert abs(mc_res["p_exact_two_sided"] - (212.0 / 16384.0)) < 1e-15
    assert abs(mc_res["p_exact_two_sided"] - mc_rev["p_exact_two_sided"]) < 1e-15

    b_eq = paired_bootstrap_ci([1, 0, 1, 0], [1, 0, 1, 0], n_boot=2000, seed=1)
    assert b_eq["delta"] == 0.0 and b_eq["ci95_low"] == 0.0 and b_eq["ci95_high"] == 0.0
    b_res = paired_bootstrap_ci(mc_hi, mc_lo, n_boot=5000, seed=42)
    assert b_res["ci95_low"] > 0.0 and b_res["ci95_low"] < b_res["delta"] < b_res["ci95_high"]

    # 6. Hopper L % 128 != 64 repack guard test
    dummy_p = torch.arange(10, 30, dtype=torch.long)
    dummy_c = torch.arange(30, 75, dtype=torch.long)  # tot = 65 -> tot - 1 = 64 (% 128 == 64!)
    repacked_64 = repack_right_padded([dummy_p], [dummy_c], pad_id=0, device=torch.device("cpu"))
    assert (repacked_64["packed_ids"].shape[1] - 1) % 128 != 64

    # 7. Math answer extraction & SymPy/numeric equivalence grader tests (including \frac{...}b)
    assert extract_last_boxed("Work... \\boxed{\\frac{14}{3}}.") == "\\frac{14}{3}"
    assert extract_last_boxed("Answer is $\\boxed 9$.") == "9"
    assert verify_math_answer("Therefore \\boxed{\\frac{14}{3}}", "14/3", False) == 1.0
    assert verify_math_answer("Therefore \\boxed{\\frac{3}4}", "0.75", False) == 1.0
    assert verify_math_answer("Therefore \\boxed{\\frac12}", "0.5", False) == 1.0
    assert verify_math_answer("Therefore \\boxed{14/3}", "\\dfrac{14}{3}", False) == 1.0
    assert verify_math_answer("Therefore \\boxed{14/3}", "\\frac{14}{3}", True) == 0.0
    assert verify_math_answer("So \\boxed{90}", "90^\\circ", False) == 1.0
    assert verify_math_answer("So \\boxed{5}", "x = 5", False) == 1.0
    assert verify_math_answer("So \\boxed{(3, \\pi/2)}", "\\left( 3, \\frac{\\pi}{2} \\right)", False) == 1.0
    assert verify_math_answer("So \\boxed{-2, 1}", "1,-2", False) == 1.0
    assert verify_math_answer("So \\boxed{42}", "43", False) == 0.0
    if _SYMPY_AVAILABLE:
        assert verify_math_answer("So \\boxed{\\frac{\\sqrt{3}}2}", "\\frac{\\sqrt{3}}{2}", False) == 1.0
        assert verify_math_answer("So \\boxed{\\sqrt{117}}", "3\\sqrt{13}", False) == 1.0
        assert verify_math_answer("So \\boxed{-q + p}", "p - q", False) == 1.0
        assert verify_math_answer("So \\boxed{-5i + 6}", "6 - 5i", False) == 1.0

    return {
        "passed": True,
        "sympy_available": _SYMPY_AVAILABLE,
        "trl_group_adv_max_err": trl_parity_err,
        "a1b_autograd_decomp_max_err": a1b_decomp_err,
        "a1b_pg_mask_matches_a1": True,
        "a1b_kl_mask_matches_a3_all_ones": True,
        "drop_zero_sum_residual": drop_surv_sum,
        "mcnemar_exact_b12_c2_p": mc_res["p_exact_two_sided"],
        "hopper_l64_repack_padded_len": int(repacked_64["packed_ids"].shape[1] - 1),
        "elapsed_seconds": round(time.perf_counter() - t0, 4),
    }


# =============================================================================
# 12. Per-Seed Contrasts & Pooled Multi-Seed Statistical Analysis
# =============================================================================


def _get_arm_final_eval(arm_rec: dict[str, Any]) -> dict[str, Any] | None:
    if arm_rec.get("status") != "completed":
        return None
    ckpts = arm_rec.get("eval_checkpoints", {})
    if not ckpts:
        return None
    last_step = str(max(int(k) for k in ckpts.keys()))
    return ckpts[last_step]


def compute_per_seed_pairwise_stats(
    arms_dict: dict[str, Any],
    *,
    seed: int,
    n_boot: int,
) -> dict[str, Any]:
    """Compute exact two-sided McNemar + 95% paired bootstrap CIs for all key pairs on one seed."""
    pairwise: dict[str, Any] = {}
    for label, arm_hi, arm_lo in KEY_PAIRS_G2_S2:
        if arm_hi not in arms_dict or arm_lo not in arms_dict:
            continue
        ev_hi = _get_arm_final_eval(arms_dict[arm_hi])
        ev_lo = _get_arm_final_eval(arms_dict[arm_lo])
        if ev_hi is None or ev_lo is None:
            continue

        s_hi = arms_dict[arm_hi]["summary"]
        s_lo = arms_dict[arm_lo]["summary"]
        sf_hi = s_hi.get("pooled_mean_adv_short_fail")
        sf_lo = s_lo.get("pooled_mean_adv_short_fail")

        c_hi = ev_hi["eval_correct_flags"]
        c_lo = ev_lo["eval_correct_flags"]
        t_hi = ev_hi["eval_trunc_flags"]
        t_lo = ev_lo["eval_trunc_flags"]
        l_hi = ev_hi["eval_lengths"]
        l_lo = ev_lo["eval_lengths"]

        mc_pass1 = exact_mcnemar_test(c_hi, c_lo)
        bs_pass1 = paired_bootstrap_ci(c_hi, c_lo, n_boot=n_boot, seed=_stable_boot_seed(f"s{seed}:{label}:pass1"))
        mc_trunc = exact_mcnemar_test(t_hi, t_lo)
        bs_trunc = paired_bootstrap_ci(t_hi, t_lo, n_boot=n_boot, seed=_stable_boot_seed(f"s{seed}:{label}:trunc"))
        bs_len = paired_bootstrap_ci(l_hi, l_lo, n_boot=n_boot, seed=_stable_boot_seed(f"s{seed}:{label}:len"))

        pairwise[label] = {
            "arm_hi": arm_hi,
            "arm_lo": arm_lo,
            "pass1": {
                "rate_hi": mc_pass1["rate_hi"],
                "rate_lo": mc_pass1["rate_lo"],
                "delta": mc_pass1["delta"],
                "mcnemar": mc_pass1,
                "bootstrap_ci95": bs_pass1,
            },
            "trunc_rate": {
                "rate_hi": mc_trunc["rate_hi"],
                "rate_lo": mc_trunc["rate_lo"],
                "delta": mc_trunc["delta"],
                "mcnemar": mc_trunc,
                "bootstrap_ci95": bs_trunc,
            },
            "mean_len": {
                "mean_hi": round(float(np.mean(l_hi)), 2),
                "mean_lo": round(float(np.mean(l_lo)), 2),
                "delta": round(float(np.mean(l_hi) - np.mean(l_lo)), 2),
                "bootstrap_ci95": bs_len,
            },
            "delta_eval_final_kl_to_ref": round(s_hi["eval_final_kl_to_ref"] - s_lo["eval_final_kl_to_ref"], 6),
            "delta_pos_fail_grp_frac": round(s_hi["pooled_pos_fail_grp_frac"] - s_lo["pooled_pos_fail_grp_frac"], 6),
            "delta_pooled_mean_adv_surv_net": round(s_hi["pooled_mean_adv_surv_net"] - s_lo["pooled_mean_adv_surv_net"], 6),
            "delta_pooled_mean_adv_all_net": round(s_hi["pooled_mean_adv_all_net"] - s_lo["pooled_mean_adv_all_net"], 6),
            "delta_pooled_mean_adv_short_fail": (
                round(sf_hi - sf_lo, 6) if (sf_hi is not None and sf_lo is not None) else None
            ),
        }

    # Explicit KL-unanchoring vs pure PG-drift decomposition block
    if all(
        k in arms_dict and arms_dict[k].get("status") == "completed"
        for k in ("A1_keep_plus_sop", "A1b_keep_plus_sop_kl_unmasked", "A3_unmasked_plus_sop")
    ):
        s_a1 = arms_dict["A1_keep_plus_sop"]["summary"]
        s_a1b = arms_dict["A1b_keep_plus_sop_kl_unmasked"]["summary"]
        s_a3 = arms_dict["A3_unmasked_plus_sop"]["summary"]
        pairwise["kl_masking_decomposition"] = {
            "eval_final_kl_A1": s_a1["eval_final_kl_to_ref"],
            "eval_final_kl_A1b": s_a1b["eval_final_kl_to_ref"],
            "eval_final_kl_A3": s_a3["eval_final_kl_to_ref"],
            "kl_ratio_A1_over_A3": (
                round(s_a1["eval_final_kl_to_ref"] / s_a3["eval_final_kl_to_ref"], 4)
                if s_a3["eval_final_kl_to_ref"] > 1e-12
                else None
            ),
            "kl_ratio_A1b_over_A3": (
                round(s_a1b["eval_final_kl_to_ref"] / s_a3["eval_final_kl_to_ref"], 4)
                if s_a3["eval_final_kl_to_ref"] > 1e-12
                else None
            ),
            "kl_ratio_A1_over_A1b": (
                round(s_a1["eval_final_kl_to_ref"] / s_a1b["eval_final_kl_to_ref"], 4)
                if s_a1b["eval_final_kl_to_ref"] > 1e-12
                else None
            ),
            "pass1_gap_total_A3_minus_A1": round(s_a3["eval_final_pass1"] - s_a1["eval_final_pass1"], 6),
            "pass1_gap_pure_pg_drift_A3_minus_A1b": round(s_a3["eval_final_pass1"] - s_a1b["eval_final_pass1"], 6),
            "pass1_gap_pure_kl_unmask_A1b_minus_A1": round(s_a1b["eval_final_pass1"] - s_a1["eval_final_pass1"], 6),
            "len_gap_total_A3_minus_A1": round(s_a3["eval_final_mean_len"] - s_a1["eval_final_mean_len"], 2),
            "len_gap_pure_pg_drift_A3_minus_A1b": round(s_a3["eval_final_mean_len"] - s_a1b["eval_final_mean_len"], 2),
            "len_gap_pure_kl_unmask_A1b_minus_A1": round(s_a1b["eval_final_mean_len"] - s_a1["eval_final_mean_len"], 2),
        }

    if (
        "A1_keep_plus_sop" in arms_dict
        and "A2_keep_only" in arms_dict
        and arms_dict["A1_keep_plus_sop"].get("status") == "completed"
        and arms_dict["A2_keep_only"].get("status") == "completed"
    ):
        a1_net = arms_dict["A1_keep_plus_sop"]["summary"]["pooled_mean_adv_all_net"]
        a2_net = arms_dict["A2_keep_only"]["summary"]["pooled_mean_adv_all_net"]
        pairwise["sop_amplification_ratio_A1_over_A2_all_net"] = (
            round(abs(a1_net) / abs(a2_net), 4) if abs(a2_net) > 1e-12 else None
        )
    return pairwise


def compute_pooled_multiseed_stats(
    per_seed_receipts: dict[str, dict[str, Any]],
    *,
    seeds_order: Sequence[int],
    n_boot: int,
) -> dict[str, Any]:
    """Compute pooled `n = S * n_eval` exact McNemar, 95% paired bootstrap CIs, and mean ± SE across seeds."""
    ordered_skeys = [str(s) for s in seeds_order if str(s) in per_seed_receipts]

    # 1. Per-arm multi-seed summary (mean ± SE across seeds + pooled rates)
    arm_summary: dict[str, Any] = {}
    scalar_metrics = (
        "eval_final_pass1",
        "eval_delta_pass1",
        "eval_final_trunc_rate",
        "eval_delta_trunc_rate",
        "eval_final_mean_len",
        "eval_final_kl_to_ref",
        "train_mean_pass1",
        "train_mean_trunc_rate",
        "train_mean_len",
        "pooled_pos_fail_grp_frac",
        "pooled_mean_adv_short_fail",
        "pooled_mean_adv_surv_net",
        "pooled_mean_adv_all_net",
        "mean_kl_to_ref",
        "final_kl_to_ref",
        "mean_grad_norm",
    )

    for spec in ARMS_G2_S2:
        aname = spec.name
        comp_seeds: list[int] = []
        summaries: list[dict[str, Any]] = []
        pooled_c: list[int] = []
        pooled_t: list[int] = []
        pooled_l: list[int] = []

        for sk in ordered_skeys:
            arec = per_seed_receipts[sk].get("arms", {}).get(aname)
            if arec is None or arec.get("status") != "completed":
                continue
            ev_fin = _get_arm_final_eval(arec)
            if ev_fin is None:
                continue
            comp_seeds.append(int(sk))
            summaries.append(arec["summary"])
            pooled_c.extend(ev_fin["eval_correct_flags"])
            pooled_t.extend(ev_fin["eval_trunc_flags"])
            pooled_l.extend(ev_fin["eval_lengths"])

        if not comp_seeds:
            continue

        n_pool = len(pooled_c)
        arm_entry: dict[str, Any] = {
            "completed_seeds": comp_seeds,
            "n_seeds": len(comp_seeds),
            "pooled_n_eval": n_pool,
            "pooled_correct_count": int(sum(pooled_c)),
            "pooled_trunc_count": int(sum(pooled_t)),
            "pooled_pass1": round(float(sum(pooled_c)) / float(max(1, n_pool)), 6),
            "pooled_trunc_rate": round(float(sum(pooled_t)) / float(max(1, n_pool)), 6),
            "pooled_mean_len": round(float(np.mean(pooled_l)) if pooled_l else 0.0, 2),
            "across_seeds": {},
        }
        for mkey in scalar_metrics:
            arm_entry["across_seeds"][mkey] = summarize_across_seeds([s.get(mkey) for s in summaries])
        arm_summary[aname] = arm_entry

    # 2. Pooled pairwise exact McNemar + 95% paired bootstrap + item-clustered bootstrap + across-seed mean ± SE
    pairwise_pooled: dict[str, Any] = {}
    for label, arm_hi, arm_lo in KEY_PAIRS_G2_S2:
        shared_seeds: list[int] = []
        per_seed_c_hi: list[list[int]] = []
        per_seed_c_lo: list[list[int]] = []
        per_seed_t_hi: list[list[int]] = []
        per_seed_t_lo: list[list[int]] = []
        per_seed_l_hi: list[list[int]] = []
        per_seed_l_lo: list[list[int]] = []
        seed_d_pass1: list[float] = []
        seed_d_trunc: list[float] = []
        seed_d_len: list[float] = []
        seed_d_kl: list[float] = []
        seed_d_surv_net: list[float] = []
        seed_d_all_net: list[float] = []

        for sk in ordered_skeys:
            arms_d = per_seed_receipts[sk].get("arms", {})
            if arm_hi not in arms_d or arm_lo not in arms_d:
                continue
            ev_hi = _get_arm_final_eval(arms_d[arm_hi])
            ev_lo = _get_arm_final_eval(arms_d[arm_lo])
            if ev_hi is None or ev_lo is None:
                continue
            shared_seeds.append(int(sk))
            per_seed_c_hi.append(list(ev_hi["eval_correct_flags"]))
            per_seed_c_lo.append(list(ev_lo["eval_correct_flags"]))
            per_seed_t_hi.append(list(ev_hi["eval_trunc_flags"]))
            per_seed_t_lo.append(list(ev_lo["eval_trunc_flags"]))
            per_seed_l_hi.append(list(ev_hi["eval_lengths"]))
            per_seed_l_lo.append(list(ev_lo["eval_lengths"]))

            s_hi = arms_d[arm_hi]["summary"]
            s_lo = arms_d[arm_lo]["summary"]
            seed_d_pass1.append(s_hi["eval_final_pass1"] - s_lo["eval_final_pass1"])
            seed_d_trunc.append(s_hi["eval_final_trunc_rate"] - s_lo["eval_final_trunc_rate"])
            seed_d_len.append(s_hi["eval_final_mean_len"] - s_lo["eval_final_mean_len"])
            seed_d_kl.append(s_hi["eval_final_kl_to_ref"] - s_lo["eval_final_kl_to_ref"])
            seed_d_surv_net.append(s_hi["pooled_mean_adv_surv_net"] - s_lo["pooled_mean_adv_surv_net"])
            seed_d_all_net.append(s_hi["pooled_mean_adv_all_net"] - s_lo["pooled_mean_adv_all_net"])

        if not shared_seeds:
            continue

        flat_c_hi = [x for row in per_seed_c_hi for x in row]
        flat_c_lo = [x for row in per_seed_c_lo for x in row]
        flat_t_hi = [x for row in per_seed_t_hi for x in row]
        flat_t_lo = [x for row in per_seed_t_lo for x in row]
        flat_l_hi = [x for row in per_seed_l_hi for x in row]
        flat_l_lo = [x for row in per_seed_l_lo for x in row]

        mc_p1 = exact_mcnemar_test(flat_c_hi, flat_c_lo)
        bs_p1 = paired_bootstrap_ci(
            flat_c_hi, flat_c_lo, n_boot=n_boot, seed=_stable_boot_seed(f"pooled:{label}:pass1")
        )
        cl_p1 = item_clustered_paired_bootstrap_ci(
            per_seed_c_hi, per_seed_c_lo, n_boot=n_boot, seed=_stable_boot_seed(f"clustered:{label}:pass1")
        )

        mc_tr = exact_mcnemar_test(flat_t_hi, flat_t_lo)
        bs_tr = paired_bootstrap_ci(
            flat_t_hi, flat_t_lo, n_boot=n_boot, seed=_stable_boot_seed(f"pooled:{label}:trunc")
        )
        cl_tr = item_clustered_paired_bootstrap_ci(
            per_seed_t_hi, per_seed_t_lo, n_boot=n_boot, seed=_stable_boot_seed(f"clustered:{label}:trunc")
        )

        bs_len = paired_bootstrap_ci(
            flat_l_hi, flat_l_lo, n_boot=n_boot, seed=_stable_boot_seed(f"pooled:{label}:len")
        )

        pairwise_pooled[label] = {
            "arm_hi": arm_hi,
            "arm_lo": arm_lo,
            "shared_seeds": shared_seeds,
            "n_seeds": len(shared_seeds),
            "pooled_n_pairs": len(flat_c_hi),
            "pass1": {
                "rate_hi": mc_p1["rate_hi"],
                "rate_lo": mc_p1["rate_lo"],
                "delta": mc_p1["delta"],
                "mcnemar_exact": mc_p1,
                "paired_bootstrap_ci95": bs_p1,
                "item_clustered_bootstrap_ci95": cl_p1,
                "across_seeds_delta": summarize_across_seeds(seed_d_pass1),
            },
            "trunc_rate": {
                "rate_hi": mc_tr["rate_hi"],
                "rate_lo": mc_tr["rate_lo"],
                "delta": mc_tr["delta"],
                "mcnemar_exact": mc_tr,
                "paired_bootstrap_ci95": bs_tr,
                "item_clustered_bootstrap_ci95": cl_tr,
                "across_seeds_delta": summarize_across_seeds(seed_d_trunc),
            },
            "mean_len": {
                "mean_hi": round(float(np.mean(flat_l_hi)), 2),
                "mean_lo": round(float(np.mean(flat_l_lo)), 2),
                "delta": round(float(np.mean(flat_l_hi) - np.mean(flat_l_lo)), 2),
                "paired_bootstrap_ci95": bs_len,
                "across_seeds_delta": summarize_across_seeds(seed_d_len),
            },
            "across_seeds_delta_eval_kl": summarize_across_seeds(seed_d_kl),
            "across_seeds_delta_adv_surv_net": summarize_across_seeds(seed_d_surv_net),
            "across_seeds_delta_adv_all_net": summarize_across_seeds(seed_d_all_net),
        }

    # 3. Pooled KL-masking orthogonal decomposition summary
    kl_decomp: dict[str, Any] = {}
    if all(k in arm_summary for k in ("A1_keep_plus_sop", "A1b_keep_plus_sop_kl_unmasked", "A3_unmasked_plus_sop")):
        kl_a1 = arm_summary["A1_keep_plus_sop"]["across_seeds"]["eval_final_kl_to_ref"]
        kl_a1b = arm_summary["A1b_keep_plus_sop_kl_unmasked"]["across_seeds"]["eval_final_kl_to_ref"]
        kl_a3 = arm_summary["A3_unmasked_plus_sop"]["across_seeds"]["eval_final_kl_to_ref"]
        p1_a1 = arm_summary["A1_keep_plus_sop"]["pooled_pass1"]
        p1_a1b = arm_summary["A1b_keep_plus_sop_kl_unmasked"]["pooled_pass1"]
        p1_a3 = arm_summary["A3_unmasked_plus_sop"]["pooled_pass1"]
        ln_a1 = arm_summary["A1_keep_plus_sop"]["pooled_mean_len"]
        ln_a1b = arm_summary["A1b_keep_plus_sop_kl_unmasked"]["pooled_mean_len"]
        ln_a3 = arm_summary["A3_unmasked_plus_sop"]["pooled_mean_len"]
        kl_decomp = {
            "mean_eval_kl_A1": kl_a1,
            "mean_eval_kl_A1b": kl_a1b,
            "mean_eval_kl_A3": kl_a3,
            "kl_ratio_A1_over_A3": (
                round(kl_a1["mean"] / kl_a3["mean"], 4) if (kl_a1 and kl_a3 and kl_a3["mean"] > 1e-12) else None
            ),
            "kl_ratio_A1b_over_A3": (
                round(kl_a1b["mean"] / kl_a3["mean"], 4) if (kl_a1b and kl_a3 and kl_a3["mean"] > 1e-12) else None
            ),
            "kl_ratio_A1_over_A1b": (
                round(kl_a1["mean"] / kl_a1b["mean"], 4) if (kl_a1 and kl_a1b and kl_a1b["mean"] > 1e-12) else None
            ),
            "pooled_pass1_gap_total_A3_minus_A1": round(p1_a3 - p1_a1, 6),
            "pooled_pass1_gap_pure_pg_drift_A3_minus_A1b": round(p1_a3 - p1_a1b, 6),
            "pooled_pass1_gap_pure_kl_unmask_A1b_minus_A1": round(p1_a1b - p1_a1, 6),
            "pooled_len_gap_total_A3_minus_A1": round(ln_a3 - ln_a1, 2),
            "pooled_len_gap_pure_pg_drift_A3_minus_A1b": round(ln_a3 - ln_a1b, 2),
            "pooled_len_gap_pure_kl_unmask_A1b_minus_A1": round(ln_a1b - ln_a1, 2),
        }

    return {
        "n_seeds_configured": len(seeds_order),
        "n_seeds_present": len(ordered_skeys),
        "arms_multiseed_summary": arm_summary,
        "pairwise_pooled": pairwise_pooled,
        "kl_masking_decomposition": kl_decomp,
    }


# =============================================================================
# 13. Per-Seed Runner & Master Multi-Seed Orchestrator
# =============================================================================


def resolve_hyperparams(args: argparse.Namespace, *, is_smoke: bool, vram_gb: float | None) -> dict[str, Any]:
    steps = args.steps if args.steps > 0 else (2 if is_smoke else 20)
    prompts_per_step = args.prompts_per_step if args.prompts_per_step > 0 else 4
    group_size = args.group_size if args.group_size > 0 else 8
    l_max = args.max_new_tokens if args.max_new_tokens > 0 else (16 if is_smoke else 512)
    l_cache = args.l_cache if args.l_cache >= 0 else (max(1, l_max // 4) if is_smoke else 128)
    sop_c = float(args.sop_c)
    lr = args.lr if args.lr > 0 else (5e-4 if is_smoke else 3e-6)
    beta_kl = float(args.beta_kl)
    grad_clip = float(args.grad_clip)
    eval_every = args.eval_every if args.eval_every > 0 else (2 if is_smoke else 10)
    n_eval = args.n_eval if args.n_eval > 0 else (16 if is_smoke else 200)
    high_vram = (vram_gb is not None) and (vram_gb >= 110.0)
    eval_batch_size = (
        args.eval_batch_size
        if args.eval_batch_size > 0
        else (n_eval if is_smoke else (100 if high_vram else 64))
    )
    mb_size = (
        args.microbatch_size
        if args.microbatch_size > 0
        else (8 if is_smoke else 4)
    )
    eval_steps = sorted({0, steps, *[s for s in range(eval_every, steps + 1, eval_every)]})
    return {
        "steps": steps,
        "prompts_per_step": prompts_per_step,
        "group_size": group_size,
        "completions_per_step": prompts_per_step * group_size,
        "rollouts_per_arm_per_seed": steps * prompts_per_step * group_size,
        "L_max": l_max,
        "L_cache": l_cache,
        "ramp_start": l_max - l_cache,
        "sop_c": sop_c,
        "scale_rewards": "group",
        "std_unbiased": True,
        "std_eps": STD_EPS,
        "loss_type": "dr_grpo",
        "token_normalizer": f"1 / ({prompts_per_step * group_size} * {l_max})",
        "lr": lr,
        "beta_kl": beta_kl,
        "grad_clip": grad_clip,
        "temperature": float(args.temperature),
        "top_p": float(args.top_p),
        "eval_every": eval_every,
        "eval_steps": eval_steps,
        "n_eval": n_eval,
        "eval_batch_size": eval_batch_size,
        "microbatch_size": mb_size,
        "n_bootstrap": int(args.n_bootstrap),
        "grad_checkpointing": bool(args.grad_checkpointing),
    }


def run_seed(
    model: nn.Module,
    ref_model: nn.Module,
    tokenizer: Any,
    *,
    seed: int,
    base_train_recs: list[dict[str, Any]],
    eval_recs: list[dict[str, Any]],
    dataset_info: dict[str, Any],
    ev0: dict[str, Any],
    arms_to_run: list[ArmSpecG2S2],
    hp: dict[str, Any],
    args: argparse.Namespace,
    device: torch.device,
    pad_id: int,
    eos_ids: list[int],
    is_smoke: bool,
    model_name: str,
    smoke_backend: str | None,
    unit_rec: dict[str, Any],
    right_pad_err: float,
    existing_arms: dict[str, Any],
    seed_out_path: Path | None,
    master_receipt: dict[str, Any],
    master_out_path: Path,
    seeds_order: Sequence[int],
) -> dict[str, Any]:
    t_seed = time.perf_counter()

    steps = hp["steps"]
    prompts_per_step = hp["prompts_per_step"]
    group_size = hp["group_size"]
    l_max = hp["L_max"]
    l_cache = hp["L_cache"]
    sop_c = hp["sop_c"]
    lr = hp["lr"]
    beta_kl = hp["beta_kl"]
    grad_clip = hp["grad_clip"]
    eval_every = hp["eval_every"]
    eval_batch_size = hp["eval_batch_size"]
    mb_size = hp["microbatch_size"]
    n_boot = hp["n_bootstrap"]

    # Deterministic per-seed train prompt order (shared identically across all 5 arms!)
    train_recs = list(base_train_recs)
    rng_tr = random.Random(seed)
    rng_tr.shuffle(train_recs)

    receipt: dict[str, Any] = {
        "experiment": "G2_S2_trl_multiseed_klcontrol",
        "track": "G2-S2",
        "mode": "smoke" if is_smoke else "gpu",
        "seed": seed,
        "model": model_name,
        "smoke_model_backend": smoke_backend,
        "device": str(device),
        "gpu_name": torch.cuda.get_device_name(0) if device.type == "cuda" else "cpu",
        "gpu_vram_gb": (
            round(torch.cuda.get_device_properties(0).total_memory / (1024**3), 2) if device.type == "cuda" else None
        ),
        "dtype": str(next(model.parameters()).dtype),
        "optimizer": args.optimizer,
        "trainable_params": count_trainable_params(model),
        "right_pad_invariance_max_err": right_pad_err,
        "cudnn_sdp_disabled": bool(device.type == "cuda"),
        "hyperparams": dict(hp),
        "dataset_info": dataset_info,
        "unit_assertions": unit_rec,
        "step0_eval": ev0,
        "arms": dict(existing_arms),
        "pairwise_stats": {},
        "total_nan_steps": 0,
        "peak_gpu_memory_gb": None,
        "status": "running",
    }

    def _persist() -> None:
        receipt["pairwise_stats"] = compute_per_seed_pairwise_stats(receipt["arms"], seed=seed, n_boot=n_boot)
        receipt["total_nan_steps"] = sum(int(a.get("nan_steps", 0)) for a in receipt["arms"].values())
        if device.type == "cuda":
            receipt["peak_gpu_memory_gb"] = round(torch.cuda.max_memory_allocated(device) / (1024**3), 2)
        if seed_out_path is not None:
            atomic_write_json(seed_out_path, receipt)
        master_receipt["per_seed"][str(seed)] = receipt
        master_receipt["pooled_stats"] = compute_pooled_multiseed_stats(
            master_receipt["per_seed"], seeds_order=seeds_order, n_boot=n_boot
        )
        master_receipt["total_nan_steps"] = sum(
            int(sr.get("total_nan_steps", 0)) for sr in master_receipt["per_seed"].values()
        )
        if device.type == "cuda":
            master_receipt["peak_gpu_memory_gb"] = round(torch.cuda.max_memory_allocated(device) / (1024**3), 2)
        atomic_write_json(master_out_path, master_receipt)

    _persist()

    for spec in arms_to_run:
        if spec.name in existing_arms and existing_arms[spec.name].get("status") == "completed":
            print(f"  [G2-S2 s{seed} | {spec.name}] Skipping already-completed arm (--resume).", flush=True)
            continue

        t_arm = time.perf_counter()
        restore_model_from_ref(model, ref_model)
        opt = build_optimizer(model, opt_name=args.optimizer, lr=lr)
        c_eff = sop_c if spec.use_sop else 0.0
        nan_steps = 0
        max_drop_residual = 0.0

        arm_rec: dict[str, Any] = {
            "arm": spec.name,
            "spec": {
                "mask_mode": spec.mask_mode,
                "mask_truncated_pg": spec.mask_truncated_pg,
                "mask_truncated_kl": spec.mask_truncated_kl,
                "use_sop": spec.use_sop,
                "sop_c": c_eff,
                "L_max": l_max,
                "L_cache": l_cache,
                "scale_rewards": "group",
                "loss_type": "dr_grpo",
                "beta_kl": beta_kl,
                "description": spec.description,
            },
            "status": "running",
            "nan_steps": 0,
            "max_drop_zero_sum_residual": 0.0,
            "eval_checkpoints": {"0": ev0},
            "step_logs": [],
        }
        receipt["arms"][spec.name] = arm_rec
        _persist()

        pool_n_total = 0
        pool_n_success = 0
        pool_n_trunc = 0
        pool_n_surv_fail = 0
        pool_n_short_fail = 0
        pool_n_unmasked_surv = 0
        pool_n_groups = 0
        pool_n_groups_pos_fail = 0
        pool_short_fail_sum = 0.0
        pool_surv_fail_sum = 0.0
        pool_surv_net_sum = 0.0
        pool_all_net_sum = 0.0
        pool_success_sum = 0.0

        for step in range(1, steps + 1):
            t_st = time.perf_counter()
            step_seed = seed * 10007 + step * 1009
            batch_recs = [
                train_recs[((step - 1) * prompts_per_step + b) % len(train_recs)]
                for b in range(prompts_per_step)
            ]

            roll = generate_and_repack_rollouts(
                model,
                tokenizer,
                batch_recs,
                group_size=group_size,
                max_new_tokens=l_max,
                temperature=float(args.temperature),
                top_p=float(args.top_p),
                pad_id=pad_id,
                eos_ids=eos_ids,
                device=device,
                is_smoke=is_smoke,
                step_seed=step_seed,
            )

            acc_rewards = score_rollouts(roll, batch_recs, group_size=group_size, is_smoke=is_smoke)
            truncated = roll["truncated"]
            lengths = roll["lengths"]

            sop_pens: list[float] = []
            tot_rewards: list[float] = []
            for r_acc, is_tr, rlen in zip(acc_rewards, truncated, lengths):
                pen = dapo_soft_overlong_penalty(rlen, is_tr, l_max=l_max, l_cache=l_cache, c=c_eff)
                sop_pens.append(pen)
                tot_rewards.append(r_acc + pen)

            all_adv: list[float] = []
            all_pg_mask: list[float] = []
            all_kl_mask: list[float] = []
            for p_idx in range(prompts_per_step):
                s0 = p_idx * group_size
                s1 = s0 + group_size
                g_adv, g_pg_m, g_kl_m = compute_group_advantages_and_masks(
                    tot_rewards[s0:s1], truncated[s0:s1], spec, eps=STD_EPS
                )
                all_adv.extend(g_adv)
                all_pg_mask.extend(g_pg_m)
                all_kl_mask.extend(g_kl_m)

            # Live orthogonal mask invariant checks on every step
            if not spec.mask_truncated_kl:
                assert all(m == 1.0 for m in all_kl_mask), f"{spec.name} KL mask must be all 1s!"

            diag = compute_step_diagnostics(
                acc_rewards=acc_rewards,
                sop_penalties=sop_pens,
                advantages=all_adv,
                pg_seq_mask=all_pg_mask,
                kl_seq_mask=all_kl_mask,
                truncated=truncated,
                lengths=lengths,
                prompts_per_step=prompts_per_step,
                group_size=group_size,
                l_max=l_max,
                l_cache=l_cache,
            )

            if spec.mask_mode == "drop":
                res = max(abs(diag["mean_adv_surv_net"]), diag["max_group_surv_sum_abs"])
                max_drop_residual = max(max_drop_residual, res)
                assert res < 1e-6, f"DROP zero-sum invariant violated on step {step}: residual={res}"

            train_out = train_one_step(
                model,
                ref_model,
                opt,
                roll,
                advantages=all_adv,
                pg_seq_mask=all_pg_mask,
                kl_seq_mask=all_kl_mask,
                truncated=truncated,
                l_max=l_max,
                beta_kl=beta_kl,
                grad_clip=grad_clip,
                mb_size=mb_size,
                device=device,
            )
            nan_steps += int(train_out["nan_detected"])
            assert nan_steps == 0, f"Hard 0-NaN assertion failed on {spec.name} step {step}!"

            cnts = diag["counts"]
            sums = diag.pop("_sums")
            pool_n_total += cnts["n_total"]
            pool_n_success += cnts["n_success"]
            pool_n_trunc += cnts["n_trunc"]
            pool_n_surv_fail += cnts["n_surv_fail"]
            pool_n_short_fail += cnts["n_short_fail"]
            pool_n_unmasked_surv += cnts["n_unmasked_surv"]
            pool_n_groups += cnts["n_groups"]
            pool_n_groups_pos_fail += cnts["n_groups_pos_fail"]
            pool_short_fail_sum += sums["short_fail_sum"]
            pool_surv_fail_sum += sums["surv_fail_sum"]
            pool_surv_net_sum += sums["surv_net_sum"]
            pool_all_net_sum += sums["all_net_sum"]
            pool_success_sum += sums["success_sum"]

            step_entry = {
                "step": step,
                "train_pass1": diag["train_pass1"],
                "train_trunc_rate": diag["train_trunc_rate"],
                "train_mean_len": diag["train_mean_len"],
                "pg_active_frac": diag["pg_active_frac"],
                "kl_active_frac": diag["kl_active_frac"],
                "pos_fail_grp_frac": diag["pos_fail_grp_frac"],
                "mean_adv_short_fail": diag["mean_adv_short_fail"],
                "mean_adv_surv_fail": diag["mean_adv_surv_fail"],
                "mean_adv_surv_net": diag["mean_adv_surv_net"],
                "mean_adv_unmasked_net": diag["mean_adv_unmasked_net"],
                "mean_adv_all_net": diag["mean_adv_all_net"],
                "mean_adv_success": diag["mean_adv_success"],
                "mean_adv_trunc_effective": diag["mean_adv_trunc_effective"],
                "mean_sop_penalty": diag["mean_sop_penalty"],
                "max_group_surv_sum_abs": diag["max_group_surv_sum_abs"],
                "kl_to_ref": round(float(train_out["kl_to_ref"]), 6),
                "kl_to_ref_active": round(float(train_out["kl_to_ref_active"]), 6),
                "kl_to_ref_pg_active": round(float(train_out["kl_to_ref_pg_active"]), 6),
                "kl_to_ref_trunc": round(float(train_out["kl_to_ref_trunc"]), 6),
                "kl_to_ref_surv": round(float(train_out["kl_to_ref_surv"]), 6),
                "grad_norm": round(float(train_out["grad_norm"]), 6),
                "loss": round(float(train_out["loss"]), 6),
                "nan_steps": nan_steps,
                "step_seconds": round(time.perf_counter() - t_st, 2),
                "counts": cnts,
            }
            arm_rec["step_logs"].append(step_entry)
            arm_rec["nan_steps"] = nan_steps
            arm_rec["max_drop_zero_sum_residual"] = max_drop_residual

            sf_disp = (
                f"{step_entry['mean_adv_short_fail']:+.3f}" if step_entry["mean_adv_short_fail"] is not None else "  n/a"
            )
            print(
                f"  [G2-S2 s{seed} | {spec.name:29s}] step {step:2d}/{steps} | "
                f"tr_p1={step_entry['train_pass1']:.3f} trunc={step_entry['train_trunc_rate']:.3f} "
                f"len={step_entry['train_mean_len']:5.1f} | kl_cov={step_entry['kl_active_frac']:.2f} "
                f"posF={step_entry['pos_fail_grp_frac']:.2f} adv_sF={sf_disp} "
                f"adv_sv={step_entry['mean_adv_surv_net']:+.4f} | "
                f"KL={step_entry['kl_to_ref']:.4f} gn={step_entry['grad_norm']:.3f} nan={nan_steps}",
                flush=True,
            )

            if step % eval_every == 0 or step == steps:
                ev = evaluate_greedy(
                    model,
                    ref_model,
                    tokenizer,
                    eval_recs,
                    max_new_tokens=l_max,
                    pad_id=pad_id,
                    eos_ids=eos_ids,
                    device=device,
                    is_smoke=is_smoke,
                    eval_seed=9000,
                    eval_batch_size=eval_batch_size,
                    mb_size=mb_size,
                )
                arm_rec["eval_checkpoints"][str(step)] = ev
                print(
                    f"    -> [EVAL step {step:2d} | {spec.name:29s}] "
                    f"pass@1={ev['pass1']:.4f} trunc={ev['trunc_rate']:.4f} len={ev['mean_len']:.1f} "
                    f"KL={ev['kl_to_ref']:.4f} ({ev['eval_seconds']:.1f}s)",
                    flush=True,
                )
                _persist()

            del roll
            if device.type == "cuda" and step % 4 == 0:
                torch.cuda.empty_cache()

        ev_final = arm_rec["eval_checkpoints"][str(steps)]
        arm_rec["status"] = "completed"
        arm_rec["nan_steps"] = nan_steps
        arm_rec["max_drop_zero_sum_residual"] = max_drop_residual
        arm_rec["runtime_seconds"] = round(time.perf_counter() - t_arm, 2)
        arm_rec["summary"] = {
            "eval_step0_pass1": ev0["pass1"],
            "eval_final_pass1": ev_final["pass1"],
            "eval_delta_pass1": round(ev_final["pass1"] - ev0["pass1"], 6),
            "eval_step0_trunc_rate": ev0["trunc_rate"],
            "eval_final_trunc_rate": ev_final["trunc_rate"],
            "eval_delta_trunc_rate": round(ev_final["trunc_rate"] - ev0["trunc_rate"], 6),
            "eval_step0_mean_len": ev0["mean_len"],
            "eval_final_mean_len": ev_final["mean_len"],
            "eval_final_kl_to_ref": ev_final["kl_to_ref"],
            "eval_correct_flags": ev_final["eval_correct_flags"],
            "eval_trunc_flags": ev_final["eval_trunc_flags"],
            "train_mean_pass1": round(pool_n_success / float(max(1, pool_n_total)), 6),
            "train_mean_trunc_rate": round(pool_n_trunc / float(max(1, pool_n_total)), 6),
            "train_mean_len": round(float(np.mean([s["train_mean_len"] for s in arm_rec["step_logs"]])), 2),
            "mean_pg_active_frac": round(float(np.mean([s["pg_active_frac"] for s in arm_rec["step_logs"]])), 6),
            "mean_kl_active_frac": round(float(np.mean([s["kl_active_frac"] for s in arm_rec["step_logs"]])), 6),
            "pooled_pos_fail_grp_frac": round(pool_n_groups_pos_fail / float(max(1, pool_n_groups)), 6),
            "pooled_mean_adv_short_fail": (
                round(pool_short_fail_sum / float(pool_n_short_fail), 6) if pool_n_short_fail > 0 else None
            ),
            "pooled_mean_adv_surv_fail": (
                round(pool_surv_fail_sum / float(pool_n_surv_fail), 6) if pool_n_surv_fail > 0 else None
            ),
            "pooled_mean_adv_surv_net": round(pool_surv_net_sum / float(max(1, pool_n_unmasked_surv)), 8),
            "pooled_mean_adv_all_net": round(pool_all_net_sum / float(max(1, pool_n_total)), 8),
            "pooled_mean_adv_success": (
                round(pool_success_sum / float(pool_n_success), 6) if pool_n_success > 0 else None
            ),
            "mean_kl_to_ref": round(float(np.mean([s["kl_to_ref"] for s in arm_rec["step_logs"]])), 6),
            "mean_kl_to_ref_trunc": round(float(np.mean([s["kl_to_ref_trunc"] for s in arm_rec["step_logs"]])), 6),
            "mean_kl_to_ref_surv": round(float(np.mean([s["kl_to_ref_surv"] for s in arm_rec["step_logs"]])), 6),
            "final_kl_to_ref": arm_rec["step_logs"][-1]["kl_to_ref"],
            "mean_grad_norm": round(float(np.mean([s["grad_norm"] for s in arm_rec["step_logs"]])), 6),
            "max_drop_zero_sum_residual": max_drop_residual,
            "nan_steps": nan_steps,
            "runtime_seconds": arm_rec["runtime_seconds"],
        }

        if spec.mask_mode == "drop":
            assert abs(arm_rec["summary"]["pooled_mean_adv_surv_net"]) < 1e-6, (
                f"DROP pooled mean_adv_surv_net not zero: {arm_rec['summary']['pooled_mean_adv_surv_net']}"
            )
            assert max_drop_residual < 1e-6, f"DROP max zero-sum residual >= 1e-6: {max_drop_residual}"
        if not spec.mask_truncated_kl:
            assert abs(arm_rec["summary"]["mean_kl_active_frac"] - 1.0) < 1e-9, (
                f"{spec.name} expected mean_kl_active_frac == 1.0, got {arm_rec['summary']['mean_kl_active_frac']}"
            )
        assert nan_steps == 0, f"Arm {spec.name} had nan_steps={nan_steps}"

        _persist()

        del opt
        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()

    receipt["status"] = "completed"
    receipt["total_runtime_seconds"] = round(time.perf_counter() - t_seed, 2)
    _persist()
    assert receipt["total_nan_steps"] == 0, f"Total NaN steps nonzero on seed {seed}: {receipt['total_nan_steps']}"
    print(
        f"\n=== [G2-S2 s{seed} COMPLETE] total_nan_steps={receipt['total_nan_steps']} | "
        f"{receipt['total_runtime_seconds']}s ===",
        flush=True,
    )
    return receipt


# =============================================================================
# 14. CLI Entrypoint
# =============================================================================


def _parse_int_csv(raw_items: Sequence[str]) -> list[int]:
    out: list[int] = []
    for item in raw_items:
        for tok in str(item).split(","):
            tok = tok.strip()
            if tok:
                out.append(int(tok))
    if not out:
        raise ValueError("Expected at least one integer seed.")
    return out


def _parse_arm_filter(raw_items: Sequence[str] | None) -> list[ArmSpecG2S2]:
    if not raw_items:
        return list(ARMS_G2_S2)
    names: list[str] = []
    for item in raw_items:
        for tok in str(item).split(","):
            tok = tok.strip()
            if tok:
                names.append(tok)
    unknown = [n for n in names if n not in ARM_SPEC_MAP]
    if unknown:
        raise ValueError(f"Unknown arm(s): {unknown}. Valid arms: {[a.name for a in ARMS_G2_S2]}")
    selected = set(names)
    return [spec for spec in ARMS_G2_S2 if spec.name in selected]


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description=(
            "v1.0.0 G2-S2 (PR_01): Multi-Seed TRL scale_rewards='group' + DAPO Soft Ramp "
            "+ KL-Masking Orthogonal Control (5 Arms x 3 Seeds)"
        )
    )
    p.add_argument(
        "--smoke",
        action="store_true",
        help="Fast $0 CPU smoke verification (tiny 2L H64 V256 Qwen2, 5 arms x 3 seeds x 2 steps, no transformers needed)",
    )
    p.add_argument("--cpu-smoke", action="store_true", help="Alias for --smoke")
    p.add_argument("--model", type=str, default="Qwen/Qwen2.5-3B-Instruct")
    p.add_argument(
        "--seeds",
        nargs="+",
        type=str,
        default=["101,102,103"],
        help="Replicated seed list (default: 101,102,103 -> 3 x 200 = 600 pooled paired evals/arm)",
    )
    p.add_argument(
        "--seed",
        type=str,
        default=None,
        help="Optional single-seed or comma-separated alias overriding --seeds",
    )
    p.add_argument(
        "--arms",
        nargs="+",
        type=str,
        default=None,
        help="Optional subset of arms: " + ", ".join(a.name for a in ARMS_G2_S2),
    )
    p.add_argument("--steps", type=int, default=0, help="Training steps per arm per seed (default: 20 GPU, 2 smoke)")
    p.add_argument("--prompts-per-step", type=int, default=0, help="Prompts per step (default: 4)")
    p.add_argument("--group-size", type=int, default=0, help="Completions G per prompt (default: 8)")
    p.add_argument("--max-new-tokens", type=int, default=0, help="L_max completion budget (default: 512 GPU, 16 smoke)")
    p.add_argument("--l-cache", type=int, default=-1, help="DAPO soft ramp window L_cache (default: 128 GPU, 4 smoke)")
    p.add_argument("--sop-c", type=float, default=1.0, help="DAPO soft overlong penalty strength c (default: 1.0)")
    p.add_argument("--lr", type=float, default=0.0, help="Learning rate (default: 3e-6 GPU, 5e-4 smoke)")
    p.add_argument("--beta-kl", type=float, default=0.01, help="Frozen-ref Schulman k3 KL penalty beta (default: 0.01)")
    p.add_argument("--grad-clip", type=float, default=1.0, help="Max L2 grad norm clip (default: 1.0)")
    p.add_argument("--temperature", type=float, default=1.0, help="Training rollout sampling temperature (default: 1.0)")
    p.add_argument("--top-p", type=float, default=1.0, help="Training rollout nucleus top-p (default: 1.0)")
    p.add_argument("--eval-every", type=int, default=0, help="Eval checkpoint cadence in steps (default: 10 GPU, 2 smoke)")
    p.add_argument("--n-eval", type=int, default=0, help="Held-out MATH-500 L3-5 eval size (default: 200 GPU, 16 smoke)")
    p.add_argument(
        "--eval-batch-size",
        type=int,
        default=0,
        help="Greedy eval batch size (default: auto 100 on H200 >=110GiB, 64 on smaller GPU, n_eval smoke)",
    )
    p.add_argument(
        "--microbatch-size",
        type=int,
        default=0,
        help="Training microbatch size in sequences (default: 4 full GPU for H200 long-prompt headroom, 8 smoke)",
    )
    p.add_argument("--n-bootstrap", type=int, default=10_000, help="Paired bootstrap resamples (default: 10000)")
    p.add_argument(
        "--optimizer",
        choices=("fp32_master_adamw", "bf16_adamw"),
        default="fp32_master_adamw",
        help="Optimizer (default: fp32_master_adamw)",
    )
    p.add_argument("--grad-checkpointing", action="store_true", help="Enable gradient checkpointing for smaller VRAM")
    p.add_argument("--resume", action="store_true", help="Skip arms already marked completed in existing JSON receipt")
    p.add_argument(
        "--out-dir",
        type=Path,
        default=Path(__file__).resolve().parent / "results" / "gpu",
        help="Output directory for per-seed and pooled JSON receipts",
    )
    p.add_argument(
        "--out",
        type=Path,
        default=None,
        help="Optional explicit master JSON output path (writes self-contained multi-seed + pooled receipt only)",
    )
    return p


def main(argv: Sequence[str] | None = None) -> None:
    t_total = time.perf_counter()
    args = build_arg_parser().parse_args(argv)
    seeds = _parse_int_csv([args.seed] if args.seed is not None else args.seeds)
    arms_to_run = _parse_arm_filter(args.arms)
    is_smoke = bool(args.smoke or args.cpu_smoke)

    unit_rec = run_g2_s2_unit_assertions()
    print(
        f"[G2-S2 Unit Assertions] PASS ("
        f"trl_err={unit_rec['trl_group_adv_max_err']:.2e}, "
        f"a1b_decomp_err={unit_rec['a1b_autograd_decomp_max_err']:.2e}, "
        f"drop_res={unit_rec['drop_zero_sum_residual']:.2e}, "
        f"mcnemar_b12c2_p={unit_rec['mcnemar_exact_b12_c2_p']:.6f}, "
        f"sympy={unit_rec['sympy_available']})",
        flush=True,
    )

    smoke_backend: str | None = None
    vram_gb: float | None = None
    if is_smoke:
        device = torch.device("cpu")
        model, pad_id, eos_ids, smoke_backend = build_smoke_qwen2(
            seeds[0], dtype=torch.bfloat16, vocab_size=256, hidden_size=64, intermediate_size=128, num_hidden_layers=2
        )
        model.to(device)
        tokenizer = None
        model_name = f"Qwen2ForCausalLM(smoke:2L,H64,V256,BF16,{smoke_backend})"
    else:
        if not torch.cuda.is_available():
            raise RuntimeError("Non-smoke mode requires a CUDA GPU; pass --smoke for $0 CPU verification.")
        from transformers import AutoModelForCausalLM, AutoTokenizer

        device = torch.device("cuda")
        model_name = args.model
        gpu_name = torch.cuda.get_device_name(0)
        vram_gb = round(torch.cuda.get_device_properties(0).total_memory / (1024**3), 2)
        print(f"=== [G2-S2] Loading Full-Weight BF16 {model_name} on {gpu_name} ({vram_gb} GiB) ===", flush=True)
        tokenizer = AutoTokenizer.from_pretrained(model_name, trust_remote_code=False)
        tokenizer.padding_side = "left"
        if tokenizer.pad_token_id is None:
            tokenizer.pad_token = tokenizer.eos_token
        pad_id = int(tokenizer.pad_token_id)
        model = AutoModelForCausalLM.from_pretrained(
            model_name, torch_dtype=torch.bfloat16, attn_implementation="sdpa"
        ).to(device)
        eos_ids = resolve_eos_ids(model, tokenizer)
        if args.grad_checkpointing and hasattr(model, "gradient_checkpointing_enable"):
            model.gradient_checkpointing_enable()

    for p in model.parameters():
        p.requires_grad_(True)
    right_pad_err = verify_right_pad_invariance(model, pad_id, device)
    ref_model = clone_frozen_ref_model(model)
    hp = resolve_hyperparams(args, is_smoke=is_smoke, vram_gb=vram_gb)

    print(
        f"[G2-S2] Model={model_name} | trainable_params={count_trainable_params(model):,} | "
        f"right_pad_max_err={right_pad_err:.2e} | L_max={hp['L_max']} L_cache={hp['L_cache']} "
        f"steps={hp['steps']} n_eval={hp['n_eval']} eval_bs={hp['eval_batch_size']} mb={hp['microbatch_size']} | "
        f"arms={[a.name for a in arms_to_run]} | seeds={seeds}",
        flush=True,
    )

    if is_smoke:
        base_train_recs, eval_recs, dataset_info = build_smoke_base_datasets(
            n_train=max(32, hp["steps"] * hp["prompts_per_step"]),
            n_eval=hp["n_eval"],
        )
    else:
        base_train_recs, eval_recs, dataset_info = load_g2_s2_base_datasets(
            tokenizer,
            n_eval=hp["n_eval"],
        )

    master_out_path = args.out if args.out is not None else (args.out_dir / "g2_s2_trl_multiseed_klcontrol_pooled.json")

    # Optional resume from existing master/per-seed receipts
    existing_per_seed: dict[str, dict[str, Any]] = {}
    existing_ev0: dict[str, Any] | None = None
    if args.resume:
        if master_out_path.exists():
            try:
                prev_master = json.loads(master_out_path.read_text(encoding="utf-8"))
                existing_ev0 = prev_master.get("step0_eval")
                for sk, srec in prev_master.get("per_seed", {}).items():
                    existing_per_seed[str(sk)] = srec
            except Exception as exc:
                print(f"[WARN] Failed to load existing master {master_out_path} ({exc}).", flush=True)
        if args.out is None:
            for s in seeds:
                sp = args.out_dir / f"g2_s2_trl_multiseed_klcontrol_s{s}.json"
                if sp.exists() and str(s) not in existing_per_seed:
                    try:
                        srec = json.loads(sp.read_text(encoding="utf-8"))
                        existing_per_seed[str(s)] = srec
                        if existing_ev0 is None:
                            existing_ev0 = srec.get("step0_eval")
                    except Exception as exc:
                        print(f"[WARN] Failed to load existing {sp} ({exc}).", flush=True)

    # Compute deterministic Step-0 greedy eval ONCE (shared across all seeds & arms!)
    restore_model_from_ref(model, ref_model)
    if existing_ev0 is not None and len(existing_ev0.get("eval_correct_flags", [])) == len(eval_recs):
        ev0 = existing_ev0
        print(f"[G2-S2] Reusing cached Step-0 greedy eval (N={ev0['n_eval']}).", flush=True)
    else:
        ev0 = evaluate_greedy(
            model,
            ref_model,
            tokenizer,
            eval_recs,
            max_new_tokens=hp["L_max"],
            pad_id=pad_id,
            eos_ids=eos_ids,
            device=device,
            is_smoke=is_smoke,
            eval_seed=9000,
            eval_batch_size=hp["eval_batch_size"],
            mb_size=hp["microbatch_size"],
        )
    print(
        f"\n[G2-S2 | Shared Step-0 Greedy Eval (N={ev0['n_eval']}, L_max={hp['L_max']})] "
        f"pass@1={ev0['pass1']:.4f} trunc={ev0['trunc_rate']:.4f} len={ev0['mean_len']:.1f} "
        f"KL={ev0['kl_to_ref']:.6f} levels={ev0['level_pass1']} ({ev0['eval_seconds']:.1f}s)",
        flush=True,
    )

    master_receipt: dict[str, Any] = {
        "experiment": "G2_S2_trl_multiseed_klcontrol",
        "track": "G2-S2",
        "track": "G2-S2 (PR_01 multi-seed statistical power + KL-masking orthogonal control)",
        "mode": "smoke" if is_smoke else "gpu",
        "seeds": seeds,
        "arms_configured": [a.name for a in arms_to_run],
        "model": model_name,
        "smoke_model_backend": smoke_backend,
        "device": str(device),
        "gpu_name": torch.cuda.get_device_name(0) if device.type == "cuda" else "cpu",
        "gpu_vram_gb": vram_gb,
        "dtype": str(next(model.parameters()).dtype),
        "optimizer": args.optimizer,
        "trainable_params": count_trainable_params(model),
        "right_pad_invariance_max_err": right_pad_err,
        "cudnn_sdp_disabled": bool(device.type == "cuda"),
        "env": {
            "python": platform.python_version(),
            "torch": torch.__version__,
            "numpy": np.__version__,
            "sympy_available": _SYMPY_AVAILABLE,
        },
        "hyperparams": hp,
        "dataset_info": dataset_info,
        "unit_assertions": unit_rec,
        "step0_eval": ev0,
        "per_seed": dict(existing_per_seed),
        "pooled_stats": {},
        "total_nan_steps": 0,
        "peak_gpu_memory_gb": None,
        "status": "running",
    }
    atomic_write_json(master_out_path, master_receipt)

    for seed in seeds:
        prev_arms: dict[str, Any] = {}
        if args.resume and str(seed) in existing_per_seed:
            for aname, arec in existing_per_seed[str(seed)].get("arms", {}).items():
                if arec.get("status") == "completed":
                    prev_arms[aname] = arec
            if prev_arms:
                print(
                    f"[G2-S2 s{seed}] Resuming with {len(prev_arms)} completed arm(s): {sorted(prev_arms)}",
                    flush=True,
                )

        seed_out_path = None if args.out is not None else (args.out_dir / f"g2_s2_trl_multiseed_klcontrol_s{seed}.json")
        run_seed(
            model,
            ref_model,
            tokenizer,
            seed=seed,
            base_train_recs=base_train_recs,
            eval_recs=eval_recs,
            dataset_info=dataset_info,
            ev0=ev0,
            arms_to_run=arms_to_run,
            hp=hp,
            args=args,
            device=device,
            pad_id=pad_id,
            eos_ids=eos_ids,
            is_smoke=is_smoke,
            model_name=model_name,
            smoke_backend=smoke_backend,
            unit_rec=unit_rec,
            right_pad_err=right_pad_err,
            existing_arms=prev_arms,
            seed_out_path=seed_out_path,
            master_receipt=master_receipt,
            master_out_path=master_out_path,
            seeds_order=seeds,
        )

    master_receipt["pooled_stats"] = compute_pooled_multiseed_stats(
        master_receipt["per_seed"], seeds_order=seeds, n_boot=hp["n_bootstrap"]
    )
    master_receipt["total_nan_steps"] = sum(
        int(sr.get("total_nan_steps", 0)) for sr in master_receipt["per_seed"].values()
    )
    assert master_receipt["total_nan_steps"] == 0, f"Nonzero total NaN steps: {master_receipt['total_nan_steps']}"
    if device.type == "cuda":
        master_receipt["peak_gpu_memory_gb"] = round(torch.cuda.max_memory_allocated(device) / (1024**3), 2)
    master_receipt["status"] = "completed"
    master_receipt["total_runtime_seconds"] = round(time.perf_counter() - t_total, 2)
    atomic_write_json(master_out_path, master_receipt)

    # Print concise pooled statistical summary
    pooled = master_receipt["pooled_stats"]
    print(
        f"\n=== [G2-S2 ALL {len(seeds)} SEEDS COMPLETE] {master_out_path} | "
        f"total_nan_steps={master_receipt['total_nan_steps']} | {master_receipt['total_runtime_seconds']}s ===",
        flush=True,
    )
    for aname, ainfo in pooled.get("arms_multiseed_summary", {}).items():
        p1_s = ainfo["across_seeds"]["eval_final_pass1"]
        kl_s = ainfo["across_seeds"]["eval_final_kl_to_ref"]
        sv_s = ainfo["across_seeds"]["pooled_mean_adv_surv_net"]
        print(
            f"  [ARM {aname:29s}] pooled_pass1={ainfo['pooled_pass1']:.4f} "
            f"({p1_s['mean']:.4f} ± {p1_s['se']:.4f}, N={ainfo['pooled_n_eval']}) | "
            f"trunc={ainfo['pooled_trunc_rate']:.4f} len={ainfo['pooled_mean_len']:.1f} | "
            f"KL={kl_s['mean']:.5f} ± {kl_s['se']:.5f} | adv_surv={sv_s['mean']:+.5f}",
            flush=True,
        )
    for label in ("A3_vs_A1", "A3_vs_A1b", "A1b_vs_A1", "A3_vs_A2", "A4_vs_A1", "A4_vs_A2"):
        pinfo = pooled.get("pairwise_pooled", {}).get(label)
        if not pinfo:
            continue
        p1 = pinfo["pass1"]
        mc = p1["mcnemar_exact"]
        bs = p1["paired_bootstrap_ci95"]
        as_d = p1["across_seeds_delta"]
        print(
            f"  [PAIR {label:10s}] delta={p1['delta']:+.4f} "
            f"(seed mean±SE={as_d['mean']:+.4f}±{as_d['se']:.4f}) | "
            f"McNemar b={mc['n10_hi_only']} c={mc['n01_lo_only']} p={mc['p_exact_two_sided']:.5g} | "
            f"boot95=[{bs['ci95_low']:+.4f}, {bs['ci95_high']:+.4f}] (N={pinfo['pooled_n_pairs']})",
            flush=True,
        )


if __name__ == "__main__":
    main()
