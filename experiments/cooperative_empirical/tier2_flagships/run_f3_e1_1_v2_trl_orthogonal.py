#!/usr/bin/env python3
"""Flagship 3 (F3 / E1.1 v2): 100%-Confound-Free Full-Weight BF16 TRL Overlong Masking Orthogonal Suite.

Eliminates EVERY Tier-1 confound via 7 strictly single-factor orthogonal arms on Full-Weight BF16
with FP32 master weights (`FP32MasterAdamW`), right-padded repacking (`nan_steps == 0`), `mu = 2`
disjoint mini-batches with PPO Clip-Higher (`eps_low=0.2, eps_high=0.28`), `L_cache = L_max // 8`
calibrated at `p85` (never punishing median CoTs), frozen Step-0 `L_0` & `c_0`, frozen BF16 `pi_ref`
KL telemetry, and high-power greedy `N_eval = 128` + `2x L_max` evaluation:

  1. `A1_unmasked_std_const`      : mask=False, binary R, group_std, denom=B_mb*G*L_max
  2. `A2_trl_keep_std_const`      : Delta vs A1: ONLY KEEP masking (`mask=True`)
  3. `A3_drop_std_const`          : Delta vs A2: ONLY KEEP -> DROP baseline
  4. `A4_trl_keep_sop_std_const`  : Delta vs A2: ONLY add DAPO SOP reward
  5. `A5_trl_keep_sop_std_active` : Delta vs A4: ONLY denom const -> `eff_rmask.sum()` (exact TRL DAPO recipe!)
  6. `A6_unmasked_sop_std_const`  : Delta vs A4: ONLY KEEP -> unmasked (1-variable cooperative fix!)
  7. `A7_unmasked_sop_loo_const`  : Delta vs A6: ONLY `group_std -> c_0 * exclusive_loo` (exact Level-0 on SOP!)

Supports:
  --bench gsm8k | math_hard | both
  --arms ...
  --seeds 42 123
  --verify-upstream-trl  (imports real `trl.GRPOTrainer` / `GRPOConfig` if installed & verifies parity vs A2 & A5)
  --smoke / --cpu-smoke  ($0 local CPU verification, asserts nan_steps == 0)
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import gc
import itertools
import math
from pathlib import Path
import sys
import time
from typing import Any

import numpy as np
import torch
import torch.nn as nn

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from tier2_common import (  # noqa: E402
    FP32MasterAdamW,
    atomic_write_json,
    build_smoke_qwen2,
    calibrate_step0_scale_constants,
    check_model_finite,
    clone_frozen_ref_model,
    compute_batched_logprobs_nodiff,
    count_trainable_params,
    exclusive_loo_advantages_1d,
    forward_right_padded_logprobs,
    generate_and_repack_rollouts,
    load_gsm8k_datasets,
    load_math_hard_datasets,
    masked_select_zero,
    repack_right_padded,
    resolve_eos_ids,
    restore_model_from_ref,
    schulman_k3_kl,
    soft_overlong_punishment,
    verify_math_answer,
    verify_right_pad_invariance,
)


# =============================================================================
# 1. Exact 7-Arm Single-Factor Specification & Advantage / Loss Formulas
# =============================================================================


@dataclass(frozen=True)
class ArmSpecF3:
    name: str
    mask_mode: str     # "unmasked" | "keep" | "drop"
    use_sop: bool      # False (binary R) | True (R + SOP)
    adv_mode: str      # "group_std" | "drop_std" | "c0_exclusive_loo"
    denom_mode: str    # "const" | "active"
    delta_note: str


ARMS_F3: tuple[ArmSpecF3, ...] = (
    ArmSpecF3("A1_unmasked_std_const", "unmasked", False, "group_std", "const", "Baseline: unmasked, binary, group_std, const"),
    ArmSpecF3("A2_trl_keep_std_const", "keep", False, "group_std", "const", "Delta vs A1: ONLY KEEP masking (mask=True)"),
    ArmSpecF3("A3_drop_std_const", "drop", False, "drop_std", "const", "Delta vs A2: ONLY KEEP -> DROP baseline"),
    ArmSpecF3("A4_trl_keep_sop_std_const", "keep", True, "group_std", "const", "Delta vs A2: ONLY add DAPO SOP reward"),
    ArmSpecF3("A5_trl_keep_sop_std_active", "keep", True, "group_std", "active", "Delta vs A4: ONLY denom const -> eff_rmask.sum()"),
    ArmSpecF3("A6_unmasked_sop_std_const", "unmasked", True, "group_std", "const", "Delta vs A4: ONLY KEEP -> unmasked"),
    ArmSpecF3("A7_unmasked_sop_loo_const", "unmasked", True, "c0_exclusive_loo", "const", "Delta vs A6: ONLY group_std -> c_0 * exclusive_loo"),
)
ARM_SPEC_MAP: dict[str, ArmSpecF3] = {spec.name: spec for spec in ARMS_F3}


def compute_group_adv_and_mask_f3(
    rewards: list[float],
    truncated: list[bool],
    spec: ArmSpecF3,
    *,
    c_0: float = 2.0,
    eps: float = 1e-4,
) -> tuple[list[float], list[float]]:
    """Compute exact `(advantages, seq_loss_mask)` for a single prompt group of size `G`."""
    g = len(rewards)
    r = np.asarray(rewards, dtype=np.float64)
    tr = np.asarray(truncated, dtype=bool)

    if spec.adv_mode == "group_std":
        mean_r = float(r.mean())
        std_r = float(r.std(ddof=1)) if g > 1 else 0.0
        adv = ((r - mean_r) / (std_r + eps)).tolist()
    elif spec.adv_mode == "drop_std":
        fin_idx = np.where(~tr)[0]
        if fin_idx.size < 2:
            return [0.0] * g, [0.0] * g
        r_fin = r[fin_idx]
        mean_f = float(r_fin.mean())
        std_f = float(r_fin.std(ddof=1))
        adv = [0.0] * g
        mask = [0.0] * g
        for idx in fin_idx.tolist():
            adv[idx] = float((r[idx] - mean_f) / (std_f + eps))
            mask[idx] = 1.0
        return adv, mask
    elif spec.adv_mode == "c0_exclusive_loo":
        adv = (float(c_0) * exclusive_loo_advantages_1d(rewards)).tolist()
    else:
        raise ValueError(f"Unknown adv_mode: {spec.adv_mode}")

    if spec.mask_mode == "unmasked":
        mask = [1.0] * g
    elif spec.mask_mode == "keep":
        mask = [0.0 if t else 1.0 for t in tr]
    else:
        raise ValueError(f"Unsupported mask_mode={spec.mask_mode} with adv_mode={spec.adv_mode}")
    return adv, mask


def compute_f3_ppo_loss_mb(
    lp: torch.Tensor,
    old_lp: torch.Tensor,
    eff_rmask: torch.Tensor,
    adv: torch.Tensor,
    *,
    denom_val: float,
    eps_low: float = 0.2,
    eps_high: float = 0.28,
) -> tuple[torch.Tensor, float, float]:
    """Exact NaN-safe PPO Clip-Higher surrogate loss using `torch.where(eff_rmask > 0.5, val, 0.0)`."""
    log_ratio = masked_select_zero(eff_rmask, (lp - old_lp).clamp(-8.0, 8.0))
    ratio = torch.exp(log_ratio)
    adv_tok = adv.unsqueeze(-1)
    surr1 = ratio * adv_tok
    surr2 = torch.clamp(ratio, 1.0 - eps_low, 1.0 + eps_high) * adv_tok
    tok_obj = masked_select_zero(eff_rmask, torch.minimum(surr1, surr2))
    loss = -tok_obj.sum() / float(max(1.0, denom_val))

    with torch.no_grad():
        active_b = eff_rmask > 0.5
        oob = ((ratio < 1.0 - eps_low) | (ratio > 1.0 + eps_high)) & active_b
        act_clip = (((adv_tok > 0.0) & (ratio > 1.0 + eps_high)) | ((adv_tok < 0.0) & (ratio < 1.0 - eps_low))) & active_b
        oob_cnt = float(oob.sum().item())
        act_clip_cnt = float(act_clip.sum().item())
    return loss, oob_cnt, act_clip_cnt


# =============================================================================
# 2. Unit Assertions & Optional Upstream TRL `GRPOTrainer` Parity Check
# =============================================================================


def run_f3_unit_assertions() -> dict[str, Any]:
    """Verify exact Theorem T1, Theorem D3 ordering, orthogonal arm matrix, and LOO Level-0 identities."""
    t0 = time.perf_counter()

    # 1. Verify exact single-factor orthogonal design matrix
    def _diff_fields(a: ArmSpecF3, b: ArmSpecF3) -> list[str]:
        fields = ("mask_mode", "use_sop", "adv_mode", "denom_mode")
        return [f for f in fields if getattr(a, f) != getattr(b, f)]

    assert _diff_fields(ARM_SPEC_MAP["A1_unmasked_std_const"], ARM_SPEC_MAP["A2_trl_keep_std_const"]) == ["mask_mode"]
    assert _diff_fields(ARM_SPEC_MAP["A2_trl_keep_std_const"], ARM_SPEC_MAP["A4_trl_keep_sop_std_const"]) == ["use_sop"]
    assert _diff_fields(ARM_SPEC_MAP["A4_trl_keep_sop_std_const"], ARM_SPEC_MAP["A5_trl_keep_sop_std_active"]) == ["denom_mode"]
    assert _diff_fields(ARM_SPEC_MAP["A4_trl_keep_sop_std_const"], ARM_SPEC_MAP["A6_unmasked_sop_std_const"]) == ["mask_mode"]
    assert _diff_fields(ARM_SPEC_MAP["A6_unmasked_sop_std_const"], ARM_SPEC_MAP["A7_unmasked_sop_loo_const"]) == ["adv_mode"]

    # 2. Exact KEEP vs Unmasked vs DROP advantage checks
    r_test = [1.0, 0.0, 1.0, 0.0]
    tr_test = [False, True, False, True]
    adv_a1, mask_a1 = compute_group_adv_and_mask_f3(r_test, tr_test, ARM_SPEC_MAP["A1_unmasked_std_const"])
    adv_a2, mask_a2 = compute_group_adv_and_mask_f3(r_test, tr_test, ARM_SPEC_MAP["A2_trl_keep_std_const"])
    adv_a3, mask_a3 = compute_group_adv_and_mask_f3(r_test, tr_test, ARM_SPEC_MAP["A3_drop_std_const"])
    assert np.allclose(adv_a1, adv_a2, atol=1e-12)
    assert mask_a1 == [1.0, 1.0, 1.0, 1.0]
    assert mask_a2 == [1.0, 0.0, 1.0, 0.0]
    assert mask_a3 == [1.0, 0.0, 1.0, 0.0] and np.allclose(adv_a3, 0.0, atol=1e-12)

    # 3. Exact Theorem T1 closed-form residual on 3-mode distribution (S, L, T) with c_L > c_S
    G = 4
    eps = 1e-4
    c_S, c_L = 0.45, 0.95
    pi = np.array([0.35, 0.40, 0.25], dtype=np.float64)
    atom_r = np.array([1.0, 0.0, 1.0, 0.0, 0.0], dtype=np.float64)
    atom_tr = np.array([False, False, False, False, True], dtype=bool)
    atom_mode = np.array([0, 0, 1, 1, 2], dtype=np.int64)

    def _exact_grad(spec_name: str, probs_pi: np.ndarray) -> np.ndarray:
        ap = np.array(
            [probs_pi[0] * c_S, probs_pi[0] * (1 - c_S), probs_pi[1] * c_L, probs_pi[1] * (1 - c_L), probs_pi[2]],
            dtype=np.float64,
        )
        w_mode = np.zeros(3, dtype=np.float64)
        sp = ARM_SPEC_MAP[spec_name]
        for tup in itertools.product(range(5), repeat=G):
            pt = 1.0
            for idx in tup:
                pt *= ap[idx]
            rs = [float(atom_r[idx]) for idx in tup]
            trs = [bool(atom_tr[idx]) for idx in tup]
            advs, masks = compute_group_adv_and_mask_f3(rs, trs, sp, eps=eps)
            w_mode[atom_mode[tup[0]]] += pt * advs[0] * masks[0]
        return w_mode - probs_pi * float(w_mode.sum())

    J = pi[0] * c_S + pi[1] * c_L
    a1 = 0.0
    for k in range(G - 1):
        m = k + 1
        prob = math.comb(G - 1, k) * (J ** k) * ((1.0 - J) ** (G - 1 - k))
        sd = math.sqrt(m * (G - m) / (G * (G - 1)))
        a1 += prob * (1.0 - m / G) / (sd + eps)
    Q_G = a1 / (1.0 - J)
    grad_J = pi * (np.array([c_S, c_L, 0.0]) - J)
    grad_Pt = pi * (np.array([0.0, 0.0, 1.0]) - pi[2])

    g_keep = _exact_grad("A2_trl_keep_std_const", pi)
    g_keep_thm = Q_G * J * (grad_J / J + grad_Pt)
    keep_res = float(np.max(np.abs(g_keep - g_keep_thm)))
    assert keep_res < 1e-12, f"KEEP theorem residual too large: {keep_res}"

    g_drop = _exact_grad("A3_drop_std_const", pi)
    grad_q = (grad_J * (1.0 - pi[2]) + J * grad_Pt) / ((1.0 - pi[2]) ** 2)
    ratio_drop = g_drop[0] / grad_q[0]
    drop_res = float(np.max(np.abs(g_drop - ratio_drop * grad_q)))
    assert drop_res < 1e-12 and ratio_drop > 0.0, f"DROP theorem residual too large: {drop_res}"

    # 4. Verify A7 exclusive LOO exact zero-sum & zero cancellation
    adv_a7, mask_a7 = compute_group_adv_and_mask_f3([1.0, 0.6, -0.4, -1.0], [False, False, False, True], ARM_SPEC_MAP["A7_unmasked_sop_loo_const"], c_0=1.5)
    assert abs(sum(adv_a7)) < 1e-12 and mask_a7 == [1.0, 1.0, 1.0, 1.0]

    # 5. Verify SOP L_cache = L_max // 8 never punishes median CoTs when p50 < L_max - L_cache
    assert soft_overlong_punishment(200, 400, 50) == 0.0
    assert soft_overlong_punishment(350, 400, 50) == 0.0
    assert abs(soft_overlong_punishment(375, 400, 50) - (-0.5)) < 1e-12
    assert abs(soft_overlong_punishment(400, 400, 50) - (-1.0)) < 1e-12

    return {
        "passed": True,
        "orthogonal_single_factor_verified": True,
        "keep_theorem_residual": keep_res,
        "drop_theorem_residual": drop_res,
        "elapsed_seconds": round(time.perf_counter() - t0, 4),
    }


def verify_upstream_trl_parity() -> dict[str, Any]:
    """Import real `trl.GRPOTrainer` / `GRPOConfig` (if installed) and verify bit-for-bit parity vs A2 & A5."""
    t0 = time.perf_counter()
    try:
        from datasets import Dataset  # type: ignore[import-not-found]
        import trl  # type: ignore[import-not-found]
        from trl import GRPOConfig, GRPOTrainer  # type: ignore[import-not-found]
        from transformers import PreTrainedTokenizerFast
        from tokenizers import Tokenizer
        from tokenizers.models import WordLevel
        from tokenizers.pre_tokenizers import Whitespace
    except Exception as exc:
        return {
            "available": False,
            "skipped": True,
            "reason": f"trl not installed in current Python env ({exc})",
        }

    # Build tiny deterministic tokenizer & 2-layer Qwen2 model
    vocab = {f"tok{i}": i for i in range(32)}
    vocab["<pad>"] = 0
    vocab["<bos>"] = 1
    vocab["<eos>"] = 2
    tok_backend = Tokenizer(WordLevel(vocab=vocab, unk_token="<pad>"))
    tok_backend.pre_tokenizer = Whitespace()
    tok = PreTrainedTokenizerFast(
        tokenizer_object=tok_backend,
        pad_token="<pad>",
        bos_token="<bos>",
        eos_token="<eos>",
    )
    model, pad_id, eos_ids = build_smoke_qwen2(seed=7, dtype=torch.float32)
    device = torch.device("cpu")
    model.to(device)

    # Synthetic 1-prompt x G=4 group with 2 finished (ends with eos=2) and 2 truncated (no eos)
    prompt_ids = torch.tensor([[5, 6, 7, 8]] * 4, dtype=torch.long)
    prompt_mask = torch.ones_like(prompt_ids)
    # Max completion length = 6
    completion_ids = torch.tensor(
        [
            [10, 11, 12, 2, 0, 0],     # finished len=4
            [13, 14, 15, 16, 17, 18],  # truncated len=6
            [19, 20, 2, 0, 0, 0],      # finished len=3
            [21, 22, 23, 24, 25, 26],  # truncated len=6
        ],
        dtype=torch.long,
    )
    completion_mask_raw = torch.tensor(
        [
            [1, 1, 1, 1, 0, 0],
            [1, 1, 1, 1, 1, 1],
            [1, 1, 1, 0, 0, 0],
            [1, 1, 1, 1, 1, 1],
        ],
        dtype=torch.long,
    )
    truncated = [False, True, False, True]
    is_trunc_t = torch.tensor(truncated, dtype=torch.bool)
    # Exact TRL line 2554: completion_mask = completion_mask * (~is_truncated).unsqueeze(1).int()
    trl_eff_mask = completion_mask_raw * (~is_trunc_t).unsqueeze(1).long()

    # Verify both A2 (dr_grpo const denom + KEEP + binary R) and A5 (dapo active denom + KEEP + SOP R)
    checks: dict[str, Any] = {}
    cases = [
        ("A2_trl_keep_std_const", "dr_grpo", [1.0, 0.0, 0.0, 0.0]),
        ("A5_trl_keep_sop_std_active", "dapo", [1.0, -1.0, 0.0, -1.0]),
    ]

    for arm_name, trl_loss_type, raw_rewards in cases:
        spec = ARM_SPEC_MAP[arm_name]
        # TRL exact group advantage (grpo_trainer.py:L2836-2853)
        r_t = torch.tensor(raw_rewards, dtype=torch.float32)
        trl_adv = (r_t - r_t.mean()) / (r_t.std(unbiased=True) + 1e-4)

        our_adv_list, our_seq_mask = compute_group_adv_and_mask_f3(raw_rewards, truncated, spec, eps=1e-4)
        our_adv = torch.tensor(our_adv_list, dtype=torch.float32)
        adv_max_diff = float((trl_adv - our_adv).abs().max().item())

        our_tok_mask = completion_mask_raw.float() * torch.tensor(our_seq_mask, dtype=torch.float32).unsqueeze(1)
        mask_max_diff = float((trl_eff_mask.float() - our_tok_mask).abs().max().item())

        # Instantiate real upstream TRL GRPOConfig + GRPOTrainer and invoke real `_compute_loss`!
        cfg = GRPOConfig(
            output_dir="/tmp/trl_parity_unused",
            per_device_train_batch_size=4,
            gradient_accumulation_steps=1,
            num_generations=4,
            max_completion_length=6,
            mask_truncated_completions=True,
            scale_rewards="group",
            loss_type=trl_loss_type,
            epsilon=0.2,
            epsilon_high=0.28,
            beta=0.0,
            use_cpu=True,
            report_to="none",
        )
        dummy_ds = Dataset.from_dict({"prompt": ["tok5 tok6 tok7 tok8"] * 4})
        trainer = GRPOTrainer(
            model=model,
            args=cfg,
            processing_class=tok,
            train_dataset=dummy_ds,
            reward_funcs=[lambda completions, **kw: [0.0] * len(completions)],
        )
        trainer.current_gradient_accumulation_steps = 1

        # Compute old_per_token_logps slightly perturbed so PPO ratio != 1 (exercises clip-higher path too!)
        model.eval()
        with torch.no_grad():
            full_ids = torch.cat([prompt_ids, completion_ids], dim=1)
            full_attn = torch.cat([prompt_mask, trl_eff_mask], dim=1)
            lp_all = forward_right_padded_logprobs(model, full_ids, full_attn)
            p_l = prompt_ids.shape[1]
            lp_comp_det = lp_all[:, p_l - 1 : p_l - 1 + completion_ids.shape[1]].detach()
            old_lp_comp = lp_comp_det - 0.05  # non-trivial ratio ~ exp(0.05) = 1.0513

        inputs = {
            "prompt_ids": prompt_ids,
            "prompt_mask": prompt_mask,
            "completion_ids": completion_ids,
            "completion_mask": trl_eff_mask,
            "advantages": trl_adv,
            "old_per_token_logps": old_lp_comp,
            "num_items_in_batch": trl_eff_mask.sum().float(),
        }
        model.train()
        trl_loss = trainer._compute_loss(model, inputs)

        # Compute our exact F3 loss on the same right-padded tensors!
        lp_ours_full = forward_right_padded_logprobs(model, full_ids, full_attn)
        lp_ours_comp = lp_ours_full[:, p_l - 1 : p_l - 1 + completion_ids.shape[1]]
        denom = float(4 * 6) if spec.denom_mode == "const" else float(our_tok_mask.sum().clamp(min=1.0).item())
        our_loss, _, _ = compute_f3_ppo_loss_mb(
            lp_ours_comp, old_lp_comp, our_tok_mask, our_adv, denom_val=denom, eps_low=0.2, eps_high=0.28
        )
        loss_diff = float(abs(trl_loss.item() - our_loss.item()))

        assert adv_max_diff < 1e-6, f"TRL adv mismatch for {arm_name}: {adv_max_diff}"
        assert mask_max_diff == 0.0, f"TRL mask mismatch for {arm_name}: {mask_max_diff}"
        assert loss_diff < 1e-5, f"TRL loss mismatch for {arm_name}: trl={trl_loss.item()} ours={our_loss.item()}"
        checks[arm_name] = {
            "trl_loss_type": trl_loss_type,
            "adv_max_diff": adv_max_diff,
            "mask_max_diff": mask_max_diff,
            "trl_loss": round(float(trl_loss.item()), 8),
            "our_loss": round(float(our_loss.item()), 8),
            "loss_abs_diff": loss_diff,
            "passed": True,
        }

    return {
        "available": True,
        "trl_version": getattr(trl, "__version__", "unknown"),
        "passed": True,
        "checks": checks,
        "elapsed_seconds": round(time.perf_counter() - t0, 4),
    }


# =============================================================================
# 3. Diagnostics, Calibration & High-Power Greedy Eval
# =============================================================================


def score_f3_rollouts(
    roll: dict[str, Any],
    batch_recs: list[dict[str, Any]],
    *,
    group_size: int,
    max_new_tokens: int,
    bench_name: str,
    is_smoke: bool,
) -> list[float]:
    """Compute strict binary verifiable rewards for F3 (truncated -> 0.0)."""
    rewards: list[float] = []
    n_seq = len(roll["lengths"])
    for i in range(n_seq):
        b_idx = i // group_size
        is_tr = roll["truncated"][i]
        rlen = roll["lengths"][i]
        if is_smoke:
            if is_tr:
                rew = 0.0
            else:
                tok_sum = int(roll["comp_seqs"][i].sum().item())
                if bench_name == "math_hard":
                    # Realistic hard-math c_L > c_S regime (longer finished chains much more accurate!)
                    rew = (1.0 if (tok_sum % 4 != 0) else 0.0) if rlen >= max_new_tokens // 2 else (1.0 if (tok_sum % 4 == 0) else 0.0)
                else:
                    # Realistic gsm8k c_S >= c_L regime
                    rew = (1.0 if (tok_sum % 3 != 0) else 0.0) if rlen <= max_new_tokens // 2 else (1.0 if (tok_sum % 2 == 0) else 0.0)
        else:
            rec = batch_recs[b_idx]
            rew = verify_math_answer(roll["texts"][i], rec["gold"], is_tr, gold_str=rec.get("gold_str"))
        rewards.append(float(rew))
    return rewards


def summarize_f3_metrics(
    rewards: list[float],
    truncated: list[bool],
    lengths: list[int],
) -> dict[str, float]:
    """Compute Theorem T1 & Theorem D3 diagnostics: J, P_trunc, phi_keep, q_drop, c_S, c_L, delta_d3, lengths."""
    r = np.asarray(rewards, dtype=np.float64)
    tr = np.asarray(truncated, dtype=bool)
    ln = np.asarray(lengths, dtype=np.float64)

    J = float(r.mean()) if r.size else 0.0
    P_trunc = float(tr.mean()) if tr.size else 0.0
    phi_keep = float(math.log(max(J, 1e-4)) + P_trunc)
    q_drop = float(J / max(1.0 - P_trunc, 1e-4))
    mean_len = float(ln.mean()) if ln.size else 0.0
    p50_len = float(np.percentile(ln, 50)) if ln.size else 0.0
    p85_len = float(np.percentile(ln, 85)) if ln.size else 0.0
    p90_len = float(np.percentile(ln, 90)) if ln.size else 0.0

    corr_m = r > 0.5
    wrong_m = ~corr_m
    corr_len = float(ln[corr_m].mean()) if corr_m.any() else 0.0
    wrong_len = float(ln[wrong_m].mean()) if wrong_m.any() else 0.0

    fin_m = ~tr
    if int(fin_m.sum()) >= 2:
        fin_l = ln[fin_m]
        fin_r = r[fin_m]
        med_l = float(np.median(fin_l))
        s_m = fin_l <= med_l
        l_m = fin_l > med_l
        c_S = float(fin_r[s_m].mean()) if s_m.any() else float(fin_r.mean())
        c_L = float(fin_r[l_m].mean()) if l_m.any() else c_S
    else:
        c_S = 0.0
        c_L = 0.0

    return {
        "J": round(J, 5),
        "P_trunc": round(P_trunc, 5),
        "phi_keep": round(phi_keep, 5),
        "q_drop": round(q_drop, 5),
        "mean_length": round(mean_len, 2),
        "p50_length": round(p50_len, 2),
        "p85_length": round(p85_len, 2),
        "p90_length": round(p90_len, 2),
        "correct_len": round(corr_len, 2),
        "wrong_len": round(wrong_len, 2),
        "c_S": round(c_S, 5),
        "c_L": round(c_L, 5),
        "delta_d3": round(c_L - c_S, 5),
    }


def evaluate_f3_greedy(
    model: nn.Module,
    ref_model: nn.Module,
    tokenizer: Any,
    eval_recs: list[dict[str, Any]],
    *,
    max_new_tokens: int,
    pad_id: int,
    eos_ids: list[int],
    device: torch.device,
    bench_name: str,
    is_smoke: bool,
    eval_seed: int,
    eval_batch_size: int = 16,
    mb_size: int = 8,
) -> dict[str, float]:
    """High-power GREEDY (`temp=0.0`, `do_sample=False`) held-out eval + exact `KL(pi_t || pi_ref)`."""
    all_r: list[float] = []
    all_tr: list[bool] = []
    all_len: list[int] = []
    kl_num = 0.0
    kl_den = 0.0

    bs = len(eval_recs) if is_smoke else eval_batch_size
    for e0 in range(0, len(eval_recs), bs):
        sub = eval_recs[e0 : e0 + bs]
        roll = generate_and_repack_rollouts(
            model, tokenizer, sub,
            group_size=1, max_new_tokens=max_new_tokens,
            temperature=0.0, top_p=1.0,
            pad_id=pad_id, eos_ids=eos_ids, device=device,
            is_smoke=is_smoke, step_seed=eval_seed + e0,
        )
        rews = score_f3_rollouts(roll, sub, group_size=1, max_new_tokens=max_new_tokens, bench_name=bench_name, is_smoke=is_smoke)
        all_r.extend(rews)
        all_tr.extend(roll["truncated"])
        all_len.extend(roll["lengths"])

        # Exact KL(pi_t || pi_ref) on eval completions
        lp_cur = compute_batched_logprobs_nodiff(model, roll["packed_ids"], roll["packed_attn"], mb_size=mb_size)
        lp_ref = compute_batched_logprobs_nodiff(ref_model, roll["packed_ids"], roll["packed_attn"], mb_size=mb_size)
        kl_tok = schulman_k3_kl(lp_cur, lp_ref, roll["rmask"])
        kl_num += float(kl_tok.sum().item())
        kl_den += float(roll["rmask"].sum().item())

    m = summarize_f3_metrics(all_r, all_tr, all_len)
    m["pass_at_1"] = m["J"]
    m["eval_kl_from_ref"] = round(kl_num / max(1.0, kl_den), 6)
    m["n_eval"] = len(eval_recs)
    return m


def calibrate_f3_step0(
    model: nn.Module,
    tokenizer: Any,
    calib_recs: list[dict[str, Any]],
    *,
    group_size: int,
    pad_id: int,
    eos_ids: list[int],
    device: torch.device,
    bench_name: str,
    is_smoke: bool,
    explicit_lmax: int,
    seed: int,
) -> dict[str, Any]:
    """Calibrate `L_max`, `L_cache = L_max // 8` (above median CoT, p85-aligned), and frozen Step-0 `L_0, c_0`."""
    if is_smoke:
        l_max = explicit_lmax if explicit_lmax > 0 else 14
        l_cache = max(3, l_max // 8)
        pilot = generate_and_repack_rollouts(
            model, tokenizer, calib_recs[:4],
            group_size=group_size, max_new_tokens=l_max,
            temperature=1.0, top_p=1.0,
            pad_id=pad_id, eos_ids=eos_ids, device=device, is_smoke=True, step_seed=seed + 777,
        )
        r_bin = score_f3_rollouts(pilot, calib_recs[:4], group_size=group_size, max_new_tokens=l_max, bench_name=bench_name, is_smoke=True)
        r_sop = [
            ra + soft_overlong_punishment(l_max if tr else ln, l_max, l_cache)
            for ra, tr, ln in zip(r_bin, pilot["truncated"], pilot["lengths"])
        ]
        scale_bin = calibrate_step0_scale_constants(r_bin, pilot["lengths"], group_size)
        scale_sop = calibrate_step0_scale_constants(r_sop, pilot["lengths"], group_size)
        return {
            "calibrated": False,
            "chosen_lmax": l_max,
            "chosen_lcache": l_cache,
            "sop_threshold": l_max - l_cache,
            "L_0": scale_bin["L_0"],
            "c_0_binary": scale_bin["c_0"],
            "c_0_sop": scale_sop["c_0"],
            "probe_baseline_stats": summarize_f3_metrics(r_bin, pilot["truncated"], pilot["lengths"]),
        }

    probe_cap = 896 if bench_name == "math_hard" else 768
    target_ptrunc = 0.25
    print(f"[F3 Calib | {bench_name}] Probing Step-0 CoT quantiles on {len(calib_recs)} prompts x 2 (cap={probe_cap})...", flush=True)
    all_lens: list[int] = []
    all_r: list[float] = []
    all_tr: list[bool] = []
    for s0 in range(0, len(calib_recs), 12):
        sub = calib_recs[s0 : s0 + 12]
        roll = generate_and_repack_rollouts(
            model, tokenizer, sub,
            group_size=2, max_new_tokens=probe_cap,
            temperature=1.0, top_p=1.0,
            pad_id=pad_id, eos_ids=eos_ids, device=device, is_smoke=False, step_seed=seed + 777 + s0,
        )
        rews = score_f3_rollouts(roll, sub, group_size=2, max_new_tokens=probe_cap, bench_name=bench_name, is_smoke=False)
        all_lens.extend(roll["lengths"])
        all_r.extend(rews)
        all_tr.extend(roll["truncated"])

    arr = np.asarray(all_lens, dtype=np.float64)
    p50 = float(np.percentile(arr, 50))
    p75 = float(np.percentile(arr, 75))
    p85 = float(np.percentile(arr, 85))
    p90 = float(np.percentile(arr, 90))
    if explicit_lmax > 0:
        l_max = explicit_lmax
    else:
        raw_lmax = float(np.percentile(arr, 100.0 * (1.0 - target_ptrunc)))
        l_max = int(round(raw_lmax / 16.0) * 16)
        min_cap = 320 if bench_name == "math_hard" else 288
        max_cap = 768 if bench_name == "math_hard" else 576
        l_max = max(min_cap, min(max_cap, l_max))

    # Calibrate L_cache = L_max // 8 (and ensure sop_threshold = L_max - L_cache strictly exceeds p50 and targets p85!)
    l_cache = max(16, int(round((l_max / 8.0) / 8.0) * 8))
    if l_max - l_cache <= p50:
        l_cache = max(16, int(max(16, (l_max - p50) // 2)))

    # Pilot batch at chosen (l_max, l_cache) to freeze exact Step-0 constants (L_0, c_0_binary, c_0_sop)
    pilot_recs = calib_recs[: min(16, len(calib_recs))]
    pilot_roll = generate_and_repack_rollouts(
        model, tokenizer, pilot_recs,
        group_size=group_size, max_new_tokens=l_max,
        temperature=1.0, top_p=1.0,
        pad_id=pad_id, eos_ids=eos_ids, device=device, is_smoke=False, step_seed=seed + 1777,
    )
    pilot_r_bin = score_f3_rollouts(pilot_roll, pilot_recs, group_size=group_size, max_new_tokens=l_max, bench_name=bench_name, is_smoke=False)
    pilot_r_sop = [
        ra + soft_overlong_punishment(l_max if tr else ln, l_max, l_cache)
        for ra, tr, ln in zip(pilot_r_bin, pilot_roll["truncated"], pilot_roll["lengths"])
    ]
    scale_bin = calibrate_step0_scale_constants(pilot_r_bin, pilot_roll["lengths"], group_size)
    scale_sop = calibrate_step0_scale_constants(pilot_r_sop, pilot_roll["lengths"], group_size)
    median_sop_pen_frac = float(np.mean([ln > (l_max - l_cache) for ln in pilot_roll["lengths"] if ln <= p50])) if any(ln <= p50 for ln in pilot_roll["lengths"]) else 0.0

    stats = summarize_f3_metrics(all_r, all_tr, all_lens)
    info = {
        "calibrated": True,
        "probe_cap": probe_cap,
        "p50": round(p50, 1),
        "p75": round(p75, 1),
        "p85": round(p85, 1),
        "p90": round(p90, 1),
        "chosen_lmax": l_max,
        "chosen_lcache": l_cache,
        "sop_threshold": l_max - l_cache,
        "median_cot_sop_penalized_frac": round(median_sop_pen_frac, 5),
        "estimated_step0_ptrunc": round(float(np.mean(arr >= l_max)), 4),
        "L_0": scale_bin["L_0"],
        "c_0_binary": scale_bin["c_0"],
        "c_0_sop": scale_sop["c_0"],
        "probe_baseline_stats": stats,
    }
    print(
        f"[F3 Calib | {bench_name}] p50={info['p50']} p75={info['p75']} p85={info['p85']} -> "
        f"L_max={l_max} L_cache={l_cache} (thresh={l_max - l_cache}) | "
        f"L_0={info['L_0']} c_0_sop={info['c_0_sop']:.4f} | c_S={stats['c_S']:.3f} c_L={stats['c_L']:.3f}",
        flush=True,
    )
    return info


# =============================================================================
# 4. Main Single-Benchmark, Multi-Seed Orthogonal Runner
# =============================================================================


def run_benchmark_seed(
    model: nn.Module,
    ref_model: nn.Module,
    tokenizer: Any,
    bench_name: str,
    seed: int,
    args: argparse.Namespace,
    device: torch.device,
    pad_id: int,
    eos_ids: list[int],
    is_smoke: bool,
    receipt: dict[str, Any],
    out_path: Path,
) -> dict[str, Any]:
    t_b = time.perf_counter()
    steps = args.steps if args.steps > 0 else (2 if is_smoke else 48)
    batch_prompts = args.batch_prompts if args.batch_prompts > 0 else (4 if is_smoke else 16)
    group_size = args.group_size if args.group_size > 0 else (4 if is_smoke else 8)
    ppo_mbs = max(1, int(args.ppo_minibatches))
    assert batch_prompts % ppo_mbs == 0, f"batch_prompts ({batch_prompts}) must be divisible by ppo_minibatches ({ppo_mbs})"
    prompts_per_mb = batch_prompts // ppo_mbs
    eval_every = args.eval_every if args.eval_every > 0 else (2 if is_smoke else 12)
    n_eval = args.n_eval if args.n_eval > 0 else (8 if is_smoke else 128)
    mb_size = args.microbatch_size
    lr = args.lr if args.lr > 0 else (5e-4 if is_smoke else 2e-6)

    if is_smoke:
        train_recs = [{"id": f"{bench_name}_tr_{i}", "question": f"q{i}", "prompt": f"p{i}", "gold": float(i)} for i in range(24)]
        eval_recs = [{"id": f"{bench_name}_ev_{i}", "question": f"eq{i}", "prompt": f"ep{i}", "gold": float(i)} for i in range(n_eval)]
        run_2x_eval = True
    else:
        n_train_need = max(512, steps * batch_prompts)
        if bench_name == "math_hard":
            train_recs, eval_recs = load_math_hard_datasets(tokenizer, n_train=n_train_need, n_eval=n_eval, seed=seed)
        else:
            train_recs, eval_recs = load_gsm8k_datasets(tokenizer, n_train=n_train_need, n_eval=n_eval, seed=seed)
        run_2x_eval = True

    restore_model_from_ref(model, ref_model)
    calib = calibrate_f3_step0(
        model, tokenizer, train_recs[:24],
        group_size=group_size, pad_id=pad_id, eos_ids=eos_ids, device=device,
        bench_name=bench_name, is_smoke=is_smoke, explicit_lmax=args.max_new_tokens, seed=seed,
    )
    l_max = int(calib["chosen_lmax"])
    l_cache = int(calib["chosen_lcache"])
    c_0_sop = float(calib["c_0_sop"])

    ev0 = evaluate_f3_greedy(
        model, ref_model, tokenizer, eval_recs,
        max_new_tokens=l_max, pad_id=pad_id, eos_ids=eos_ids, device=device,
        bench_name=bench_name, is_smoke=is_smoke, eval_seed=seed + 9000, mb_size=mb_size,
    )
    ev0_2x = (
        evaluate_f3_greedy(
            model, ref_model, tokenizer, eval_recs[: min(2 if is_smoke else 64, len(eval_recs))],
            max_new_tokens=(l_max * 2 if is_smoke else min(1024, l_max * 2)),
            pad_id=pad_id, eos_ids=eos_ids, device=device,
            bench_name=bench_name, is_smoke=is_smoke, eval_seed=seed + 9500, mb_size=mb_size,
        )
        if run_2x_eval
        else None
    )
    print(
        f"\n[F3 | {bench_name} seed={seed} Step 0 Greedy Eval (N={len(eval_recs)})] "
        f"pass@1={ev0['pass_at_1']:.4f} P_trunc={ev0['P_trunc']:.4f} len={ev0['mean_length']:.1f} "
        f"c_S={ev0['c_S']:.3f} c_L={ev0['c_L']:.3f} delta_d3={ev0['delta_d3']:+.3f}",
        flush=True,
    )

    run_key = f"{bench_name}__seed{seed}"
    run_rec: dict[str, Any] = {
        "benchmark": bench_name,
        "seed": seed,
        "hyperparams": {
            "steps": steps,
            "batch_prompts": batch_prompts,
            "group_size": group_size,
            "ppo_disjoint_minibatches_mu": ppo_mbs,
            "prompts_per_minibatch": prompts_per_mb,
            "eps_low": 0.2,
            "eps_high": 0.28,
            "L_max": l_max,
            "L_cache": l_cache,
            "L_0": calib["L_0"],
            "c_0_sop": c_0_sop,
            "lr": lr,
            "n_eval_greedy": len(eval_recs),
            "eval_temperature": 0.0,
        },
        "calibration": calib,
        "step0_eval": ev0,
        "step0_eval_2x_lmax": ev0_2x,
        "arms": {},
        "status": "running",
    }
    receipt["runs"][run_key] = run_rec
    atomic_write_json(out_path, receipt)

    arms_to_run = [spec for spec in ARMS_F3 if (not args.arms or spec.name in args.arms)]

    for spec in arms_to_run:
        t_arm = time.perf_counter()
        restore_model_from_ref(model, ref_model)
        opt = FP32MasterAdamW(model.named_parameters(), lr=lr, betas=(0.9, 0.999), weight_decay=0.0)
        nan_steps = 0

        arm_rec: dict[str, Any] = {
            "arm": spec.name,
            "spec": {
                "mask_mode": spec.mask_mode,
                "use_sop": spec.use_sop,
                "adv_mode": spec.adv_mode,
                "denom_mode": spec.denom_mode,
                "delta_note": spec.delta_note,
            },
            "status": "running",
            "nan_steps": 0,
            "step_logs": [],
            "eval_trajectory": [{"step": 0, **ev0}],
        }
        run_rec["arms"][spec.name] = arm_rec
        atomic_write_json(out_path, receipt)

        for step in range(1, steps + 1):
            step_seed = seed + step * 1009
            batch_recs = [train_recs[((step - 1) * batch_prompts + b) % len(train_recs)] for b in range(batch_prompts)]

            roll = generate_and_repack_rollouts(
                model, tokenizer, batch_recs,
                group_size=group_size, max_new_tokens=l_max,
                temperature=1.0, top_p=1.0,
                pad_id=pad_id, eos_ids=eos_ids, device=device,
                is_smoke=is_smoke, step_seed=step_seed,
            )
            acc_rewards = score_f3_rollouts(roll, batch_recs, group_size=group_size, max_new_tokens=l_max, bench_name=bench_name, is_smoke=is_smoke)
            truncated = roll["truncated"]
            lengths = roll["lengths"]

            # Apply SOP penalty only when spec.use_sop is True
            eff_rewards: list[float] = []
            sop_pens: list[float] = []
            for ra, is_tr, rlen in zip(acc_rewards, truncated, lengths):
                pen = soft_overlong_punishment(l_max if is_tr else rlen, l_max, l_cache)
                sop_pens.append(pen)
                eff_rewards.append(ra + pen if spec.use_sop else ra)

            # Group-wise advantages & sequence loss masks
            all_adv: list[float] = []
            all_seq_mask: list[float] = []
            for p_idx in range(batch_prompts):
                s0 = p_idx * group_size
                s1 = s0 + group_size
                g_adv, g_mask = compute_group_adv_and_mask_f3(
                    eff_rewards[s0:s1], truncated[s0:s1], spec, c_0=c_0_sop, eps=1e-4
                )
                all_adv.extend(g_adv)
                all_seq_mask.extend(g_mask)

            adv_t = torch.tensor(all_adv, dtype=torch.float32, device=device)
            seq_mask_t = torch.tensor(all_seq_mask, dtype=torch.float32, device=device)
            packed_ids = roll["packed_ids"]
            packed_attn = roll["packed_attn"]
            pos_ids = roll["position_ids"]
            rmask = roll["rmask"]
            eff_rmask = rmask * seq_mask_t.unsqueeze(-1)

            # Frozen old_lp (policy before mu=2 disjoint mini-batch updates) AND ref_lp (exact KL telemetry)
            old_lp_all = compute_batched_logprobs_nodiff(model, packed_ids, packed_attn, mb_size=mb_size)
            ref_lp_all = compute_batched_logprobs_nodiff(ref_model, packed_ids, packed_attn, mb_size=mb_size)
            step_kl = float(
                schulman_k3_kl(old_lp_all, ref_lp_all, rmask).sum().item() / max(1.0, float(rmask.sum().item()))
            )

            # Execute mu=2 DISJOINT mini-batch PPO Clip-Higher updates!
            mb_gns: list[float] = []
            mb_oob_fracs: list[float] = []
            mb_act_clip_fracs: list[float] = []

            seqs_per_disjoint_mb = prompts_per_mb * group_size
            for mb_idx in range(ppo_mbs):
                d0 = mb_idx * seqs_per_disjoint_mb
                d1 = d0 + seqs_per_disjoint_mb
                mb_eff_rmask = eff_rmask[d0:d1]
                mb_adv = adv_t[d0:d1]
                mb_active_toks = float(mb_eff_rmask.sum().item())

                if mb_active_toks < 1.0 or float(mb_adv.abs().max().item()) == 0.0:
                    mb_gns.append(0.0)
                    mb_oob_fracs.append(0.0)
                    mb_act_clip_fracs.append(0.0)
                    continue

                denom_val = float(seqs_per_disjoint_mb * l_max) if spec.denom_mode == "const" else float(max(1.0, mb_active_toks))
                opt.zero_grad(set_to_none=True)
                model.train()

                tot_oob = 0.0
                tot_act_clip = 0.0
                nonfinite_loss = False

                for m0 in range(d0, d1, mb_size):
                    m1 = min(d1, m0 + mb_size)
                    lp_mb = forward_right_padded_logprobs(
                        model, packed_ids[m0:m1], packed_attn[m0:m1], position_ids=pos_ids[m0:m1]
                    )
                    loss_mb, oob_c, act_c = compute_f3_ppo_loss_mb(
                        lp_mb, old_lp_all[m0:m1], eff_rmask[m0:m1], adv_t[m0:m1],
                        denom_val=denom_val, eps_low=0.2, eps_high=0.28,
                    )
                    if not torch.isfinite(loss_mb):
                        nonfinite_loss = True
                        break
                    loss_mb.backward()
                    tot_oob += oob_c
                    tot_act_clip += act_c

                gn = float(torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0).item())
                if (not nonfinite_loss) and math.isfinite(gn):
                    opt.step(track_telemetry=False)
                    if not check_model_finite(model):
                        nan_steps += 1
                        raise RuntimeError(f"Non-finite weights detected in {spec.name} step {step} mb {mb_idx}")
                else:
                    nan_steps += 1
                    opt.zero_grad(set_to_none=True)

                mb_gns.append(round(gn, 6) if math.isfinite(gn) else float("nan"))
                mb_oob_fracs.append(round(tot_oob / max(1.0, mb_active_toks), 5))
                mb_act_clip_fracs.append(round(tot_act_clip / max(1.0, mb_active_toks), 5))

            stats = summarize_f3_metrics(acc_rewards, truncated, lengths)
            stats["step"] = step
            stats["mean_sop_penalty"] = round(float(np.mean(sop_pens)), 5)
            stats["active_seq_frac"] = round(float(np.mean(all_seq_mask)), 5)
            stats["kl_from_ref"] = round(step_kl, 6)
            stats["grad_norm_per_mb"] = mb_gns
            finite_gns = [g for g in mb_gns if math.isfinite(g)]
            stats["grad_norm_mean"] = round(float(np.mean(finite_gns)), 5) if finite_gns else 0.0
            stats["oob_clip_frac_mb1"] = mb_oob_fracs[1] if len(mb_oob_fracs) > 1 else mb_oob_fracs[0]
            stats["active_clip_frac_mb1"] = mb_act_clip_fracs[1] if len(mb_act_clip_fracs) > 1 else mb_act_clip_fracs[0]
            arm_rec["step_logs"].append(stats)
            arm_rec["nan_steps"] = nan_steps

            if step % eval_every == 0 or step == steps:
                ev = evaluate_f3_greedy(
                    model, ref_model, tokenizer, eval_recs,
                    max_new_tokens=l_max, pad_id=pad_id, eos_ids=eos_ids, device=device,
                    bench_name=bench_name, is_smoke=is_smoke, eval_seed=seed + 9000, mb_size=mb_size,
                )
                arm_rec["eval_trajectory"].append({"step": step, **ev})
                print(
                    f"  [F3 {bench_name} s{seed} | {spec.name:27s}] step {step:2d}/{steps} | "
                    f"eval pass@1={ev['pass_at_1']:.4f} P_tr={ev['P_trunc']:.4f} len={ev['mean_length']:5.1f} "
                    f"KL={step_kl:.4f} gn={stats['grad_norm_mean']:.4f} nan={nan_steps}",
                    flush=True,
                )
                atomic_write_json(out_path, receipt)

            del roll, old_lp_all, ref_lp_all
            if device.type == "cuda" and step % 6 == 0:
                torch.cuda.empty_cache()

        ev_final_2x = (
            evaluate_f3_greedy(
                model, ref_model, tokenizer, eval_recs[: min(2 if is_smoke else 64, len(eval_recs))],
                max_new_tokens=(l_max * 2 if is_smoke else min(1024, l_max * 2)),
                pad_id=pad_id, eos_ids=eos_ids, device=device,
                bench_name=bench_name, is_smoke=is_smoke, eval_seed=seed + 9500, mb_size=mb_size,
            )
            if run_2x_eval
            else None
        )
        ev_last = arm_rec["eval_trajectory"][-1]
        tail = arm_rec["step_logs"][-max(1, min(6, len(arm_rec["step_logs"]))) :]
        step1 = arm_rec["step_logs"][0]
        arm_rec["status"] = "completed"
        arm_rec["nan_steps"] = nan_steps
        arm_rec["runtime_seconds"] = round(time.perf_counter() - t_arm, 2)
        arm_rec["eval_final_2x_lmax"] = ev_final_2x
        arm_rec["summary"] = {
            "eval_initial_pass1": ev0["pass_at_1"],
            "eval_final_pass1": ev_last["pass_at_1"],
            "eval_delta_pass1": round(ev_last["pass_at_1"] - ev0["pass_at_1"], 5),
            "eval_initial_p_trunc": ev0["P_trunc"],
            "eval_final_p_trunc": ev_last["P_trunc"],
            "eval_final_q_drop": ev_last["q_drop"],
            "eval_final_mean_len": ev_last["mean_length"],
            "eval_final_kl": ev_last["eval_kl_from_ref"],
            "eval_2x_lmax_pass1": ev_final_2x["pass_at_1"] if ev_final_2x else None,
            "step1_grad_norm_mb0": step1["grad_norm_per_mb"][0] if step1["grad_norm_per_mb"] else 0.0,
            "train_tail_J": round(float(np.mean([s["J"] for s in tail])), 5),
            "train_tail_P_trunc": round(float(np.mean([s["P_trunc"] for s in tail])), 5),
            "train_tail_len": round(float(np.mean([s["mean_length"] for s in tail])), 2),
            "train_tail_kl": round(float(np.mean([s["kl_from_ref"] for s in tail])), 6),
            "nan_steps": nan_steps,
        }
        if is_smoke:
            assert nan_steps == 0, f"Smoke assertion failed: nan_steps={nan_steps} on {spec.name}"
        atomic_write_json(out_path, receipt)
        del opt
        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()

    # Single-factor orthogonal contrast table
    contrasts: dict[str, Any] = {}
    contrast_pairs = (
        ("pure_keep_masking_A2_minus_A1", "A2_trl_keep_std_const", "A1_unmasked_std_const"),
        ("pure_drop_vs_keep_A3_minus_A2", "A3_drop_std_const", "A2_trl_keep_std_const"),
        ("pure_add_sop_under_keep_A4_minus_A2", "A4_trl_keep_sop_std_const", "A2_trl_keep_std_const"),
        ("pure_active_denom_A5_minus_A4", "A5_trl_keep_sop_std_active", "A4_trl_keep_sop_std_const"),
        ("pure_unmask_fix_A6_minus_A4", "A6_unmasked_sop_std_const", "A4_trl_keep_sop_std_const"),
        ("pure_loo_vs_std_A7_minus_A6", "A7_unmasked_sop_loo_const", "A6_unmasked_sop_std_const"),
    )
    for label, a_hi, a_lo in contrast_pairs:
        if a_hi in run_rec["arms"] and a_lo in run_rec["arms"]:
            s_hi = run_rec["arms"][a_hi]["summary"]
            s_lo = run_rec["arms"][a_lo]["summary"]
            contrasts[label] = {
                "delta_eval_pass1": round(s_hi["eval_final_pass1"] - s_lo["eval_final_pass1"], 5),
                "delta_eval_p_trunc": round(s_hi["eval_final_p_trunc"] - s_lo["eval_final_p_trunc"], 5),
                "delta_eval_len": round(s_hi["eval_final_mean_len"] - s_lo["eval_final_mean_len"], 2),
                "delta_train_tail_J": round(s_hi["train_tail_J"] - s_lo["train_tail_J"], 5),
                "delta_train_tail_p_trunc": round(s_hi["train_tail_P_trunc"] - s_lo["train_tail_P_trunc"], 5),
            }

    run_rec["orthogonal_contrasts"] = contrasts
    run_rec["total_nan_steps"] = sum(int(run_rec["arms"][a]["nan_steps"]) for a in run_rec["arms"])
    run_rec["status"] = "completed"
    run_rec["runtime_seconds"] = round(time.perf_counter() - t_b, 2)
    atomic_write_json(out_path, receipt)
    return run_rec


def run_f3_experiment(args: argparse.Namespace) -> dict[str, Any]:
    t_all = time.perf_counter()
    unit_rec = run_f3_unit_assertions()
    print(
        f"[F3 Unit Assertions] PASS (keep_res={unit_rec['keep_theorem_residual']:.2e}, "
        f"drop_res={unit_rec['drop_theorem_residual']:.2e})",
        flush=True,
    )

    trl_parity: dict[str, Any] | None = None
    if args.verify_upstream_trl:
        trl_parity = verify_upstream_trl_parity()
        print(f"[F3 Upstream TRL Parity] {trl_parity}", flush=True)
        if args.verify_upstream_trl_only:
            out_path = args.out_dir / args.out_name
            atomic_write_json(out_path, {"unit_assertions": unit_rec, "upstream_trl_parity": trl_parity, "status": "completed"})
            return trl_parity

    is_smoke = bool(args.smoke or args.cpu_smoke)
    if is_smoke:
        device = torch.device("cpu")
        model, pad_id, eos_ids = build_smoke_qwen2(args.seeds[0], dtype=torch.bfloat16)
        model.to(device)
        tokenizer = None
        model_name = "Qwen2ForCausalLM(smoke:2L,H64,V32,BF16)"
    else:
        if not torch.cuda.is_available():
            raise RuntimeError("Non-smoke mode requires CUDA GPU; pass --smoke for CPU verification.")
        from transformers import AutoModelForCausalLM, AutoTokenizer

        device = torch.device("cuda")
        model_name = args.model
        gpu_name = torch.cuda.get_device_name(0)
        vram_gb = round(torch.cuda.get_device_properties(0).total_memory / (1024**3), 2)
        print(f"=== [F3 E1.1 v2] Loading Full-Weight BF16 {model_name} on {gpu_name} ({vram_gb} GiB) ===", flush=True)
        tokenizer = AutoTokenizer.from_pretrained(model_name, trust_remote_code=False)
        tokenizer.padding_side = "left"
        if tokenizer.pad_token_id is None:
            tokenizer.pad_token = tokenizer.eos_token
        pad_id = int(tokenizer.pad_token_id)
        model = AutoModelForCausalLM.from_pretrained(
            model_name, torch_dtype=torch.bfloat16, attn_implementation="sdpa"
        ).to(device)
        eos_ids = resolve_eos_ids(model, tokenizer)

    for p in model.parameters():
        p.requires_grad_(True)
    right_pad_err = verify_right_pad_invariance(model, pad_id, device)
    ref_model = clone_frozen_ref_model(model)
    n_trainable = count_trainable_params(model)
    print(f"[F3] Full-weight trainable params={n_trainable:,} | right_pad_max_err={right_pad_err:.2e}", flush=True)

    benches = ["gsm8k", "math_hard"] if args.bench == "both" else [args.bench]
    out_path = args.out_dir / args.out_name
    receipt: dict[str, Any] = {
        "experiment": "F3_e1_1_v2_trl_orthogonal_fullweight_bf16",
        "mode": "smoke" if is_smoke else "flagship",
        "model": model_name,
        "device": str(device),
        "gpu_name": torch.cuda.get_device_name(0) if device.type == "cuda" else "cpu",
        "full_weight_bf16": True,
        "fp32_master_weights": True,
        "trainable_params": n_trainable,
        "right_pad_invariance_max_err": right_pad_err,
        "benchmarks": benches,
        "seeds": list(args.seeds),
        "unit_assertions": unit_rec,
        "upstream_trl_parity": trl_parity,
        "runs": {},
        "status": "running",
    }
    atomic_write_json(out_path, receipt)

    for bench_name in benches:
        for seed in args.seeds:
            run_benchmark_seed(
                model, ref_model, tokenizer, bench_name, seed, args, device, pad_id, eos_ids, is_smoke, receipt, out_path
            )

    total_nan = sum(int(r.get("total_nan_steps", 0)) for r in receipt["runs"].values())
    receipt["total_nan_steps"] = total_nan
    receipt["status"] = "completed"
    receipt["total_runtime_seconds"] = round(time.perf_counter() - t_all, 2)
    atomic_write_json(out_path, receipt)
    if is_smoke:
        assert total_nan == 0, f"Smoke failed: total_nan_steps={total_nan}"
    print(f"\n=== [F3 COMPLETE] {out_path} | total_nan_steps={total_nan} | {receipt['total_runtime_seconds']}s ===", flush=True)
    return receipt


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="F3: 100%-Confound-Free Full-Weight BF16 TRL Overlong Masking Orthogonal Suite")
    p.add_argument("--smoke", action="store_true", help="Fast $0 CPU smoke test on tiny BF16 Qwen2")
    p.add_argument("--cpu-smoke", action="store_true", help="Alias for --smoke")
    p.add_argument("--bench", choices=("gsm8k", "math_hard", "both"), default="gsm8k")
    p.add_argument("--arms", nargs="*", default=None, choices=[a.name for a in ARMS_F3])
    p.add_argument("--seeds", nargs="+", type=int, default=[42])
    p.add_argument("--model", type=str, default="Qwen/Qwen2.5-1.5B-Instruct")
    p.add_argument("--steps", type=int, default=0)
    p.add_argument("--batch-prompts", type=int, default=0)
    p.add_argument("--group-size", type=int, default=0)
    p.add_argument("--ppo-minibatches", type=int, default=2)
    p.add_argument("--max-new-tokens", type=int, default=0)
    p.add_argument("--eval-every", type=int, default=0)
    p.add_argument("--n-eval", type=int, default=0)
    p.add_argument("--microbatch-size", type=int, default=8)
    p.add_argument("--lr", type=float, default=0.0)
    p.add_argument("--verify-upstream-trl", action="store_true", help="Verify bit-for-bit parity vs installed trl.GRPOTrainer")
    p.add_argument("--verify-upstream-trl-only", action="store_true", help="Exit after upstream TRL parity check")
    p.add_argument("--out-dir", type=Path, default=Path(__file__).resolve().parents[1] / "results" / "tier2_flagships")
    p.add_argument("--out-name", type=str, default="f3_e1_1_v2_trl_orthogonal.json")
    return p


if __name__ == "__main__":
    run_f3_experiment(build_arg_parser().parse_args())
