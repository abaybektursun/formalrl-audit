#!/usr/bin/env python3
"""Flagship 4 (F4): Full-Weight BF16 ExactRLVR Orthogonal Ladder + THM-H10 Keyed SR + Converged AdamW/RMSProp/Muon Split.

Three modular parts (`--part part_a | part_b_h10 | part_c_opt | all`) sharing all mandatory
Tier-2 confound-free invariants (Full-Weight BF16 + FP32 master / Keyed SR / MuonHybrid,
right-padded repacking with exact `position_ids` and `torch.where` masking -> `nan_steps == 0`,
frozen Step-0 `L_0` & `c_0`, frozen BF16 `pi_ref` KL telemetry, and `N_eval = 128` greedy eval):

  Part A — `ExactRLVR` Orthogonal Ladder (`mu = 4` DISJOINT mini-batches, 4-tier graded math + binary pass@1):
    `B_rollout = 32` prompts x `G = 8` = `256` seqs split into `4` disjoint mini-batches (`64` seqs/step),
    `lr = 1.0e-6`, `32` rollout rounds (= `128` opt steps), logging BOTH `oob_frac`, `active_clip_frac`,
    and `[gn_mb0..gn_mb3]`:
      1. `B0_grpo_tok_std`         : 1/|o_i|, tok clip (0.2/0.2), group_std
      2. `B2_dr_grpo_const_loo`    : 1/L_0,   tok clip (0.2/0.2), c_0 * exclusive_loo
      3. `B3_gspo_seq_std`         : 1/|y_i|, GSPO seq clip (3e-4/4e-4), group_std
      4. `B4_luspo_const_std`      : sg(|y_i|/L_0) true Level-0 LUSPO-Const (Delta vs B3: ONLY 1/|y_i| -> 1/L_0)
      5. `B5_exact_rlvr_core`      : LUSPO-Const + c_0 * exclusive_loo (Delta vs B4: ONLY std -> LOO)
      6. `B6_exact_rlvr_thm_e9_lp` : B5 + exact THM-E9 Theorem LP length price

  Part B — `THM-H10` Full-Weight BF16 Precision Sub-Ladder on top of `B5` (ZERO LoRA confound!):
    4 matched-seed arms (`lr = 1.5e-6`, `24` rounds = `96` opt steps):
      - `B7a_pure_bf16_rtn`        : Pure-BF16 weights + RTN AdamW (demonstrates 97-99% sticking collapse)
      - `B7b_thm_h10_keyed_sr`     : `KeyedSRAdamW`, ZERO FP32 master bytes -> restores full learning
      - `B7c_thm_h10_sr_fp32_down` : `KeyedSRAdamW` + FP32 master on `down_proj` only
      - `B7d_fp32_master_oracle`   : Full FP32 master upper-bound oracle

  Part C — Real Full-Weight `Qwen2.5-1.5B` Converged Contact Optimizer-Split:
    C(i)  : Exact-expectation `{ExactRLVR (loo_const), Contact GRPO (grpo_1_over_L)}` x
            `{AdamW, RMSProp(betas=(0.0,0.999)), Muon}` directly on real full-weight model logits/weights
            from `pi_0 = pi_ref` + real multi-token matrix `kappa(G)` & `<grad U, Polar(v)>` spectral probe!
    C(ii) : Online Full-Weight BF16 2x3 factorial on 4-tier graded math (`beta_KL = 0.08`, frozen Step-0 `c_0, L_0`,
            1-shot exact Fisher/KL LR calibration for Muon & RMSProp matching AdamW Step-1 KL within +/-15%,
            `steps = 40, B = 16, G = 4, N_eval = 128` greedy).
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import gc
import math
from pathlib import Path
import sys
import time
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from tier2_common import (  # noqa: E402
    FP32MasterAdamW,
    KeyedSRAdamW,
    MuonHybrid,
    PureBF16RTNAdamW,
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
    is_muon_2d_param,
    keyed_sr_fp32_to_bf16_torch,
    load_gsm8k_datasets,
    masked_select_zero,
    newton_schulz5_orthogonalize,
    resolve_eos_ids,
    restore_model_from_ref,
    schulman_k3_kl,
    score_binary_and_4tier,
    thm_e9_length_advantages_1d,
    verify_right_pad_invariance,
)


# =============================================================================
# 1. Part A Exact 6-Arm Specification, Surrogates & Unit Assertions
# =============================================================================


@dataclass(frozen=True)
class ArmSpecF4A:
    name: str
    loss_family: str   # "grpo_tok" | "const_tok" | "gspo_seq" | "luspo_const"
    adv_mode: str      # "group_std" | "c0_exclusive_loo" | "c0_thm_e9_lp"
    delta_note: str


ARMS_F4_PART_A: tuple[ArmSpecF4A, ...] = (
    ArmSpecF4A("B0_grpo_tok_std", "grpo_tok", "group_std", "1/|o_i|, tok clip 0.2/0.2, group_std [Contact]"),
    ArmSpecF4A("B2_dr_grpo_const_loo", "const_tok", "c0_exclusive_loo", "1/L_0, tok clip 0.2/0.2, c_0 * exclusive_loo [Level-0]"),
    ArmSpecF4A("B3_gspo_seq_std", "gspo_seq", "group_std", "1/|y_i|, GSPO seq clip 3e-4/4e-4, group_std [Contact]"),
    ArmSpecF4A("B4_luspo_const_std", "luspo_const", "group_std", "Delta vs B3: ONLY 1/|y_i| -> 1/L_0 via sg(|y_i|/L_0)"),
    ArmSpecF4A("B5_exact_rlvr_core", "luspo_const", "c0_exclusive_loo", "Delta vs B4: ONLY group_std -> c_0 * exclusive_loo [ExactRLVR]"),
    ArmSpecF4A("B6_exact_rlvr_thm_e9_lp", "luspo_const", "c0_thm_e9_lp", "Delta vs B5: ONLY add THM-E9 Theorem LP exact length price"),
)
ARM_F4A_MAP: dict[str, ArmSpecF4A] = {s.name: s for s in ARMS_F4_PART_A}

ARMS_F4_PART_B: tuple[str, ...] = (
    "B7a_pure_bf16_rtn",
    "B7b_thm_h10_keyed_sr",
    "B7c_thm_h10_sr_fp32_down",
    "B7d_fp32_master_oracle",
)


def compute_advantages_f4(
    rewards: list[float],
    lengths: list[int],
    group_size: int,
    adv_mode: str,
    *,
    c_0: float,
    l_0: float,
    beta_lp: float = 0.05,
    eps: float = 1e-4,
) -> np.ndarray:
    """Compute group-wise advantages (`group_std`, `c0_exclusive_loo`, or `c0_thm_e9_lp`)."""
    n = len(rewards)
    assert n % group_size == 0
    r = np.asarray(rewards, dtype=np.float64)
    l_norm = np.asarray(lengths, dtype=np.float64) / float(max(1.0, l_0))
    adv = np.zeros(n, dtype=np.float64)
    for s0 in range(0, n, group_size):
        grp_r = r[s0 : s0 + group_size]
        grp_l = l_norm[s0 : s0 + group_size]
        if adv_mode == "group_std":
            sd = float(grp_r.std(ddof=1)) if group_size > 1 else 0.0
            adv[s0 : s0 + group_size] = (grp_r - grp_r.mean()) / (sd + eps)
        elif adv_mode == "c0_exclusive_loo":
            adv[s0 : s0 + group_size] = float(c_0) * exclusive_loo_advantages_1d(grp_r.tolist())
        elif adv_mode == "c0_thm_e9_lp":
            adv[s0 : s0 + group_size] = float(c_0) * thm_e9_length_advantages_1d(
                grp_r.tolist(), grp_l.tolist(), beta=beta_lp, l0=0.0, l1=1.0
            )
        else:
            raise ValueError(f"Unknown adv_mode: {adv_mode}")
    return adv.astype(np.float32)


def compute_f4_surrogate_loss(
    lp: torch.Tensor,
    old_lp: torch.Tensor,
    rmask: torch.Tensor,
    adv: torch.Tensor,
    loss_family: str,
    *,
    mb_seqs: int,
    l_0: float,
) -> tuple[torch.Tensor, float, float, float, float]:
    """NaN-safe surrogate loss for F4 Part A/B using `torch.where(rmask > 0.5, val, 0.0)`.

    Returns `(loss, oob_num, active_clip_num, clip_denom, is_p95)`.
    """
    seq_lens = rmask.sum(dim=-1).clamp(min=1.0)
    l0_safe = float(max(1.0, l_0))

    if loss_family in ("grpo_tok", "const_tok"):
        eps_low, eps_high = 0.2, 0.2
        log_ratio = masked_select_zero(rmask, (lp - old_lp).clamp(-8.0, 8.0))
        ratio = torch.exp(log_ratio)
        adv_tok = adv.unsqueeze(-1)
        surr1 = ratio * adv_tok
        surr2 = torch.clamp(ratio, 1.0 - eps_low, 1.0 + eps_high) * adv_tok
        tok_obj = masked_select_zero(rmask, torch.minimum(surr1, surr2))

        if loss_family == "grpo_tok":
            loss = -(tok_obj.sum(dim=-1) / seq_lens).sum() / float(mb_seqs)
        else:
            loss = -tok_obj.sum() / float(mb_seqs * l0_safe)

        with torch.no_grad():
            act_b = rmask > 0.5
            oob = ((ratio < 1.0 - eps_low) | (ratio > 1.0 + eps_high)) & act_b
            act_clip = (((adv_tok > 0.0) & (ratio > 1.0 + eps_high)) | ((adv_tok < 0.0) & (ratio < 1.0 - eps_low))) & act_b
            act_ratios = ratio[act_b]
            p95 = float(torch.quantile((act_ratios - 1.0).abs(), 0.95).item()) if act_ratios.numel() > 0 else 0.0
            return loss, float(oob.sum().item()), float(act_clip.sum().item()), float(act_b.sum().item()), p95

    if loss_family in ("gspo_seq", "luspo_const"):
        eps_low, eps_high = 3e-4, 4e-4
        tok_diff = masked_select_zero(rmask, lp - old_lp)
        seq_log_ratio = (tok_diff.sum(dim=-1) / seq_lens).clamp(-8.0, 8.0)
        s_i = torch.exp(seq_log_ratio)
        surr1 = s_i * adv
        surr2 = torch.clamp(s_i, 1.0 - eps_low, 1.0 + eps_high) * adv
        seq_obj = torch.minimum(surr1, surr2)

        if loss_family == "gspo_seq":
            loss = -seq_obj.sum() / float(mb_seqs)
        else:
            # True Level-0 LUSPO-Const: sg(|y_i| / L_0) cancels 1/|y_i| to exact frozen 1/L_0 (`d omega = 0`)!
            const_w = (seq_lens / l0_safe).detach()
            loss = -(const_w * seq_obj).sum() / float(mb_seqs)

        with torch.no_grad():
            oob_s = (s_i < 1.0 - eps_low) | (s_i > 1.0 + eps_high)
            act_clip_s = ((adv > 0.0) & (s_i > 1.0 + eps_high)) | ((adv < 0.0) & (s_i < 1.0 - eps_low))
            p95 = float(torch.quantile((s_i - 1.0).abs(), 0.95).item()) if s_i.numel() > 0 else 0.0
            return loss, float(oob_s.sum().item()), float(act_clip_s.sum().item()), float(s_i.numel()), p95

    raise ValueError(f"Unknown loss_family: {loss_family}")


def run_f4_unit_assertions() -> dict[str, Any]:
    """Verify exact on-policy equivalences, THM-E9 LP zero-curl, THM-H10 keyed SR parity, & Muon NS5."""
    t0 = time.perf_counter()
    torch.manual_seed(0)
    B, T, V = 4, 10, 16
    logits = torch.randn(B, T, V)
    targets = torch.randint(0, V, (B, T))
    rmask = torch.zeros(B, T)
    lens = [3, 6, 8, 10]
    for i, lv in enumerate(lens):
        rmask[i, :lv] = 1.0
    l_0 = 7.0
    adv = torch.tensor([0.9, -0.5, 1.1, -1.5], dtype=torch.float32)

    def _grad(fam: str) -> torch.Tensor:
        z = logits.clone().requires_grad_(True)
        lp = -F.cross_entropy(z.reshape(-1, V), targets.reshape(-1), reduction="none").view(B, T)
        loss, _, _, _, _ = compute_f4_surrogate_loss(lp, lp.detach(), rmask, adv, fam, mb_seqs=B, l_0=l_0)
        loss.backward()
        assert z.grad is not None
        return z.grad.detach().clone()

    g_grpo = _grad("grpo_tok")
    g_gspo = _grad("gspo_seq")
    g_const = _grad("const_tok")
    g_luspo = _grad("luspo_const")

    diff_gspo_grpo = float((g_gspo - g_grpo).abs().max().item())
    diff_luspo_const = float((g_luspo - g_const).abs().max().item())
    diff_contact_exact = float((g_grpo - g_const).abs().max().item())
    assert diff_gspo_grpo < 1e-6, f"On-policy GSPO != GRPO: {diff_gspo_grpo}"
    assert diff_luspo_const < 1e-6, f"On-policy LUSPO-Const != 1/L_0 exact: {diff_luspo_const}"
    assert diff_contact_exact > 1e-3, "Contact 1/L must differ from exact 1/L_0"

    # Verify THM-H10 row-chunk invariance & unbiasedness vs RTN sticking
    w_test = torch.full((64, 64), 0.125, dtype=torch.bfloat16)
    dw_tiny = torch.full((64, 64), 1.5e-5, dtype=torch.float32)  # << 0.5 * ULP(0.125)=4.88e-4
    x_upd = w_test.float() + dw_tiny
    rtn_out = x_upd.to(torch.bfloat16)
    rtn_survival = float(((rtn_out.float() - w_test.float()) * dw_tiny).sum().item() / (dw_tiny * dw_tiny).sum().item())
    assert rtn_survival == 0.0, f"Expected 100% RTN sticking on tiny step, got {rtn_survival}"

    sr_chunk_small = keyed_sr_fp32_to_bf16_torch(x_upd, seed=42, depth=3, max_chunk_elems=256)
    sr_chunk_full = keyed_sr_fp32_to_bf16_torch(x_upd, seed=42, depth=3, max_chunk_elems=10_000_000)
    assert torch.equal(sr_chunk_small, sr_chunk_full), "Keyed SR row-chunking must be bit-for-bit invariant!"

    # Average keyed SR across 128 seeds to verify unbiasedness (~1.0 survival vs 0.0 RTN)
    sr_mean_dw = torch.zeros_like(dw_tiny)
    for sd in range(128):
        r_bf = keyed_sr_fp32_to_bf16_torch(x_upd, seed=100 + sd, depth=3)
        sr_mean_dw += r_bf.float() - w_test.float()
    sr_mean_dw /= 128.0
    sr_mean_survival = float((sr_mean_dw * dw_tiny).sum().item() / (dw_tiny * dw_tiny).sum().item())
    assert 0.7 < sr_mean_survival < 1.3, f"Keyed SR expectation drifted: {sr_mean_survival}"

    # Verify bit-for-bit match against rl_audit.fixes.keyed_sr_fp32_to_bf16 if repo root is importable
    rl_audit_parity: bool | None = None
    repo_root = SCRIPT_DIR.parents[2]
    if (repo_root / "rl_audit" / "fixes.py").exists():
        if str(repo_root) not in sys.path:
            sys.path.insert(0, str(repo_root))
        from rl_audit.fixes import keyed_sr_fp32_to_bf16  # type: ignore[import-not-found]

        probe_mat = torch.randn(4, 7, dtype=torch.float32)
        sr_t = keyed_sr_fp32_to_bf16_torch(probe_mat, seed=12345, row_offset=2, depth=5, col_offset=1, stream=3)
        for r in range(4):
            for c in range(7):
                ref_v = keyed_sr_fp32_to_bf16(float(probe_mat[r, c].item()), (12345, 2 + r, 5, 1 + c, 3))
                assert float(sr_t[r, c].item()) == ref_v, f"Bit mismatch vs rl_audit.fixes at ({r},{c})"
        rl_audit_parity = True

    # Verify Muon 5-step Newton-Schulz produces near-orthogonal factor
    M_test = torch.randn(16, 24)
    Q_ns = newton_schulz5_orthogonalize(M_test, steps=5)
    sv = torch.linalg.svdvals(Q_ns)
    assert float(sv.max().item()) < 1.35 and float(sv.min().item()) > 0.55

    return {
        "passed": True,
        "on_policy_max_diff_gspo_vs_grpo": diff_gspo_grpo,
        "on_policy_max_diff_luspo_const_vs_1_over_L0": diff_luspo_const,
        "contact_vs_exact_max_diff": round(diff_contact_exact, 6),
        "rtn_tiny_step_survival": rtn_survival,
        "keyed_sr_128seed_survival": round(sr_mean_survival, 4),
        "rl_audit_splitmix1_bit_exact": rl_audit_parity,
        "elapsed_seconds": round(time.perf_counter() - t0, 4),
    }


# =============================================================================
# 2. 4-Tier Scoring, Rollout Telemetry & High-Power Greedy Eval
# =============================================================================


def score_f4_rollouts(
    roll: dict[str, Any],
    batch_recs: list[dict[str, Any]],
    *,
    group_size: int,
    concise_thresh: int,
    is_smoke: bool,
) -> tuple[list[float], list[float], list[int]]:
    """Return `(r_binary, r_graded_4tier, tier_idx)`."""
    r_bin: list[float] = []
    r_grad: list[float] = []
    tiers: list[int] = []
    n_seq = len(roll["lengths"])
    for i in range(n_seq):
        b_idx = i // group_size
        is_tr = roll["truncated"][i]
        rlen = roll["lengths"][i]
        if is_smoke:
            t0_v = int(roll["comp_seqs"][i][0].item())
            if is_tr:
                rb, rg, ti = 0.0, 0.0, 0
            elif t0_v < 11 and rlen <= concise_thresh:
                rb, rg, ti = 1.0, 1.0, 3
            elif t0_v < 17:
                rb, rg, ti = 1.0, 0.60, 2
            elif t0_v < 24:
                rb, rg, ti = 0.0, 0.25, 1
            else:
                rb, rg, ti = 0.0, 0.0, 0
        else:
            rec = batch_recs[b_idx]
            rb, rg, ti = score_binary_and_4tier(
                roll["texts"][i], rec["gold"], rlen, is_tr, concise_thresh=concise_thresh, gold_str=rec.get("gold_str")
            )
        r_bin.append(rb)
        r_grad.append(rg)
        tiers.append(ti)
    return r_bin, r_grad, tiers


def summarize_f4_metrics(
    r_bin: list[float],
    r_grad: list[float],
    tiers: list[int],
    lengths: list[int],
    group_size: int = 1,
) -> dict[str, Any]:
    rb = np.asarray(r_bin, dtype=np.float64)
    rg = np.asarray(r_grad, dtype=np.float64)
    ln = np.asarray(lengths, dtype=np.float64)
    inv_l = 1.0 / np.maximum(ln, 1.0)

    cov_batch = float(np.mean((rg - rg.mean()) * (inv_l - inv_l.mean()))) if rg.size >= 2 else 0.0
    within_covs: list[float] = []
    if group_size >= 2 and rg.size % group_size == 0:
        for s0 in range(0, rg.size, group_size):
            g_r = rg[s0 : s0 + group_size]
            g_il = inv_l[s0 : s0 + group_size]
            within_covs.append(float(np.mean((g_r - g_r.mean()) * (g_il - g_il.mean()))))
    cov_within = float(np.mean(within_covs)) if within_covs else cov_batch

    corr_m = rb > 0.5
    wrong_m = ~corr_m
    corr_len = float(ln[corr_m].mean()) if corr_m.any() else 0.0
    wrong_len = float(ln[wrong_m].mean()) if wrong_m.any() else 0.0
    tot = max(1, len(tiers))
    tier_dist = [round(sum(1 for t in tiers if t == k) / tot, 5) for k in range(4)]

    return {
        "binary_acc": round(float(rb.mean()), 5),
        "pass_at_1": round(float(rb.mean()), 5),
        "graded_reward": round(float(rg.mean()), 5),
        "mean_length": round(float(ln.mean()), 2),
        "correct_len": round(corr_len, 2),
        "wrong_len": round(wrong_len, 2),
        "len_gap_w_minus_c": round(wrong_len - corr_len, 2),
        "cov_r_inv_l_within": round(cov_within, 6),
        "tier_dist": tier_dist,
    }


def evaluate_f4_greedy(
    model: nn.Module,
    ref_model: nn.Module,
    tokenizer: Any,
    eval_recs: list[dict[str, Any]],
    *,
    max_new_tokens: int,
    concise_thresh: int,
    pad_id: int,
    eos_ids: list[int],
    device: torch.device,
    is_smoke: bool,
    eval_seed: int,
    mb_size: int = 8,
) -> dict[str, Any]:
    rb_all: list[float] = []
    rg_all: list[float] = []
    t_all: list[int] = []
    l_all: list[int] = []
    kl_num = 0.0
    kl_den = 0.0

    bs = len(eval_recs) if is_smoke else 16
    for e0 in range(0, len(eval_recs), bs):
        sub = eval_recs[e0 : e0 + bs]
        roll = generate_and_repack_rollouts(
            model, tokenizer, sub,
            group_size=1, max_new_tokens=max_new_tokens,
            temperature=0.0, top_p=1.0,
            pad_id=pad_id, eos_ids=eos_ids, device=device,
            is_smoke=is_smoke, step_seed=eval_seed + e0,
        )
        rb, rg, ti = score_f4_rollouts(roll, sub, group_size=1, concise_thresh=concise_thresh, is_smoke=is_smoke)
        rb_all.extend(rb)
        rg_all.extend(rg)
        t_all.extend(ti)
        l_all.extend(roll["lengths"])

        lp_cur = compute_batched_logprobs_nodiff(model, roll["packed_ids"], roll["packed_attn"], mb_size=mb_size)
        lp_ref = compute_batched_logprobs_nodiff(ref_model, roll["packed_ids"], roll["packed_attn"], mb_size=mb_size)
        kl_num += float(schulman_k3_kl(lp_cur, lp_ref, roll["rmask"]).sum().item())
        kl_den += float(roll["rmask"].sum().item())

    m = summarize_f4_metrics(rb_all, rg_all, t_all, l_all, group_size=1)
    m["eval_kl_from_ref"] = round(kl_num / max(1.0, kl_den), 6)
    m["n_eval"] = len(eval_recs)
    return m


# =============================================================================
# 3. Part A (`ExactRLVR` 6-Arm Orthogonal Ladder, mu=4 Disjoint Mini-Batches)
# =============================================================================


def run_f4_part_a(
    model: nn.Module,
    ref_model: nn.Module,
    tokenizer: Any,
    train_recs: list[dict[str, Any]],
    eval_recs: list[dict[str, Any]],
    *,
    args: argparse.Namespace,
    pad_id: int,
    eos_ids: list[int],
    device: torch.device,
    is_smoke: bool,
    seed: int,
    receipt: dict[str, Any],
    out_path: Path,
) -> dict[str, Any]:
    t_p = time.perf_counter()
    rounds = args.steps_a if args.steps_a > 0 else (2 if is_smoke else 32)
    b_rollout = 8 if is_smoke else 32
    group_size = 4 if is_smoke else 8
    mu_disjoint = 4
    prompts_per_mb = b_rollout // mu_disjoint
    seqs_per_mb = prompts_per_mb * group_size
    max_new_tokens = 16 if is_smoke else 384
    eval_every = 2 if is_smoke else 8
    mb_size = args.microbatch_size
    lr = args.lr_a if args.lr_a > 0 else (4e-4 if is_smoke else 1.0e-6)
    beta_lp = float(args.beta_lp)

    # Step-0 pilot to freeze exact constants L_0 = median(lengths), c_0 = 1/mean(group_std), concise_thresh = L_0
    restore_model_from_ref(model, ref_model)
    pilot_recs = train_recs[: min(16, len(train_recs))]
    pilot_roll = generate_and_repack_rollouts(
        model, tokenizer, pilot_recs,
        group_size=group_size, max_new_tokens=max_new_tokens,
        temperature=1.0, top_p=1.0,
        pad_id=pad_id, eos_ids=eos_ids, device=device,
        is_smoke=is_smoke, step_seed=seed + 501,
    )
    concise_thresh = int(max(8, round(float(np.median(pilot_roll["lengths"])))))
    _, pilot_rg, _ = score_f4_rollouts(pilot_roll, pilot_recs, group_size=group_size, concise_thresh=concise_thresh, is_smoke=is_smoke)
    scale_c = calibrate_step0_scale_constants(pilot_rg, pilot_roll["lengths"], group_size)
    l_0 = float(scale_c["L_0"])
    c_0 = float(scale_c["c_0"])

    ev0 = evaluate_f4_greedy(
        model, ref_model, tokenizer, eval_recs,
        max_new_tokens=max_new_tokens, concise_thresh=concise_thresh,
        pad_id=pad_id, eos_ids=eos_ids, device=device, is_smoke=is_smoke, eval_seed=seed + 9000, mb_size=mb_size,
    )
    ev0_2x = evaluate_f4_greedy(
        model, ref_model, tokenizer, eval_recs[: min(4 if is_smoke else 64, len(eval_recs))],
        max_new_tokens=(max_new_tokens * 2 if is_smoke else min(1024, max_new_tokens * 2)),
        concise_thresh=concise_thresh, pad_id=pad_id, eos_ids=eos_ids,
        device=device, is_smoke=is_smoke, eval_seed=seed + 9500, mb_size=mb_size,
    )
    print(
        f"\n[F4 Part A Step 0 Greedy Eval] graded={ev0['graded_reward']:.4f} pass@1={ev0['pass_at_1']:.4f} "
        f"len={ev0['mean_length']:.1f} | frozen L_0={l_0:.1f} c_0={c_0:.4f} concise_thresh={concise_thresh}",
        flush=True,
    )

    part_a_rec: dict[str, Any] = {
        "status": "running",
        "hyperparams": {
            "rollout_rounds": rounds,
            "total_opt_steps": rounds * mu_disjoint,
            "B_rollout": b_rollout,
            "G": group_size,
            "mu_disjoint_minibatches": mu_disjoint,
            "seqs_per_minibatch": seqs_per_mb,
            "lr": lr,
            "max_new_tokens": max_new_tokens,
            "concise_thresh": concise_thresh,
            "L_0": l_0,
            "c_0": c_0,
            "beta_lp": beta_lp,
            "n_eval_greedy": len(eval_recs),
        },
        "step0_eval": ev0,
        "step0_eval_2x_lmax": ev0_2x,
        "arms": {},
    }
    receipt["part_a_exactrlvr"] = part_a_rec
    atomic_write_json(out_path, receipt)

    arms_use = [s for s in ARMS_F4_PART_A if (not args.arms or s.name in args.arms)]
    for spec in arms_use:
        t_arm = time.perf_counter()
        restore_model_from_ref(model, ref_model)
        opt = FP32MasterAdamW(model.named_parameters(), lr=lr, betas=(0.9, 0.999), weight_decay=0.0)
        nan_steps = 0

        arm_rec: dict[str, Any] = {
            "arm": spec.name,
            "spec": {"loss_family": spec.loss_family, "adv_mode": spec.adv_mode, "delta_note": spec.delta_note},
            "status": "running",
            "nan_steps": 0,
            "step_logs": [],
            "eval_trajectory": [{"round": 0, "opt_step": 0, **ev0}],
        }
        part_a_rec["arms"][spec.name] = arm_rec
        atomic_write_json(out_path, receipt)

        for rnd in range(1, rounds + 1):
            step_seed = seed + rnd * 1009
            b_recs = [train_recs[((rnd - 1) * b_rollout + b) % len(train_recs)] for b in range(b_rollout)]
            roll = generate_and_repack_rollouts(
                model, tokenizer, b_recs,
                group_size=group_size, max_new_tokens=max_new_tokens,
                temperature=1.0, top_p=1.0,
                pad_id=pad_id, eos_ids=eos_ids, device=device,
                is_smoke=is_smoke, step_seed=step_seed,
            )
            r_bin, r_grad, tiers = score_f4_rollouts(roll, b_recs, group_size=group_size, concise_thresh=concise_thresh, is_smoke=is_smoke)
            adv_np = compute_advantages_f4(
                r_grad, roll["lengths"], group_size, spec.adv_mode, c_0=c_0, l_0=l_0, beta_lp=beta_lp
            )
            adv_t = torch.from_numpy(adv_np).to(device)

            packed_ids = roll["packed_ids"]
            packed_attn = roll["packed_attn"]
            pos_ids = roll["position_ids"]
            rmask = roll["rmask"]

            old_lp_all = compute_batched_logprobs_nodiff(model, packed_ids, packed_attn, mb_size=mb_size)
            ref_lp_all = compute_batched_logprobs_nodiff(ref_model, packed_ids, packed_attn, mb_size=mb_size)
            rnd_kl = float(schulman_k3_kl(old_lp_all, ref_lp_all, rmask).sum().item() / max(1.0, float(rmask.sum().item())))

            gn_per_mb: list[float] = []
            oob_per_mb: list[float] = []
            act_clip_per_mb: list[float] = []
            p95_per_mb: list[float] = []

            for mb_idx in range(mu_disjoint):
                d0 = mb_idx * seqs_per_mb
                d1 = d0 + seqs_per_mb
                mb_adv = adv_t[d0:d1]
                if float(mb_adv.abs().max().item()) == 0.0:
                    gn_per_mb.append(0.0)
                    oob_per_mb.append(0.0)
                    act_clip_per_mb.append(0.0)
                    p95_per_mb.append(0.0)
                    continue

                opt.zero_grad(set_to_none=True)
                model.train()
                oob_sum = 0.0
                act_sum = 0.0
                den_sum = 0.0
                p95s: list[float] = []
                nonfinite = False

                for m0 in range(d0, d1, mb_size):
                    m1 = min(d1, m0 + mb_size)
                    lp_mb = forward_right_padded_logprobs(
                        model, packed_ids[m0:m1], packed_attn[m0:m1], position_ids=pos_ids[m0:m1]
                    )
                    loss_mb, oob_n, act_n, den_n, p95_v = compute_f4_surrogate_loss(
                        lp_mb, old_lp_all[m0:m1], rmask[m0:m1], adv_t[m0:m1], spec.loss_family,
                        mb_seqs=seqs_per_mb, l_0=l_0,
                    )
                    if not torch.isfinite(loss_mb):
                        nonfinite = True
                        break
                    loss_mb.backward()
                    oob_sum += oob_n
                    act_sum += act_n
                    den_sum += den_n
                    p95s.append(p95_v)

                gn = float(torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0).item())
                if (not nonfinite) and math.isfinite(gn):
                    opt.step(track_telemetry=False)
                    if not check_model_finite(model):
                        nan_steps += 1
                        raise RuntimeError(f"Non-finite weights in {spec.name} round {rnd} mb {mb_idx}")
                else:
                    nan_steps += 1
                    opt.zero_grad(set_to_none=True)

                gn_per_mb.append(round(gn, 6) if math.isfinite(gn) else float("nan"))
                oob_per_mb.append(round(oob_sum / max(1.0, den_sum), 5))
                act_clip_per_mb.append(round(act_sum / max(1.0, den_sum), 5))
                p95_per_mb.append(round(float(np.mean(p95s)) if p95s else 0.0, 6))

            stats = summarize_f4_metrics(r_bin, r_grad, tiers, roll["lengths"], group_size=group_size)
            stats["round"] = rnd
            stats["opt_step"] = rnd * mu_disjoint
            stats["kl_from_ref"] = round(rnd_kl, 6)
            stats["gn_per_mb"] = gn_per_mb
            stats["oob_frac_per_mb"] = oob_per_mb
            stats["active_clip_frac_per_mb"] = act_clip_per_mb
            stats["oob_frac_offpolicy"] = round(float(np.mean(oob_per_mb[1:])), 5)
            stats["active_clip_frac_offpolicy"] = round(float(np.mean(act_clip_per_mb[1:])), 5)
            stats["is_p95_offpolicy"] = round(float(np.mean(p95_per_mb[1:])), 6)
            arm_rec["step_logs"].append(stats)
            arm_rec["nan_steps"] = nan_steps

            if rnd % eval_every == 0 or rnd == rounds:
                ev = evaluate_f4_greedy(
                    model, ref_model, tokenizer, eval_recs,
                    max_new_tokens=max_new_tokens, concise_thresh=concise_thresh,
                    pad_id=pad_id, eos_ids=eos_ids, device=device, is_smoke=is_smoke, eval_seed=seed + 9000, mb_size=mb_size,
                )
                arm_rec["eval_trajectory"].append({"round": rnd, "opt_step": rnd * mu_disjoint, **ev})
                print(
                    f"  [F4-A | {spec.name:24s}] rnd {rnd:2d}/{rounds} | "
                    f"graded={ev['graded_reward']:.4f} pass@1={ev['pass_at_1']:.4f} len={ev['mean_length']:5.1f} | "
                    f"oob={stats['oob_frac_offpolicy']:.3f} act_clip={stats['active_clip_frac_offpolicy']:.3f} "
                    f"KL={rnd_kl:.4f} gn0={gn_per_mb[0]:.4f} nan={nan_steps}",
                    flush=True,
                )
                atomic_write_json(out_path, receipt)

            del roll, old_lp_all, ref_lp_all
            if device.type == "cuda" and rnd % 4 == 0:
                torch.cuda.empty_cache()

        ev_final_2x = evaluate_f4_greedy(
            model, ref_model, tokenizer, eval_recs[: min(4 if is_smoke else 64, len(eval_recs))],
            max_new_tokens=(max_new_tokens * 2 if is_smoke else min(1024, max_new_tokens * 2)),
            concise_thresh=concise_thresh, pad_id=pad_id, eos_ids=eos_ids,
            device=device, is_smoke=is_smoke, eval_seed=seed + 9500, mb_size=mb_size,
        )
        ev_last = arm_rec["eval_trajectory"][-1]
        arm_rec["status"] = "completed"
        arm_rec["nan_steps"] = nan_steps
        arm_rec["runtime_seconds"] = round(time.perf_counter() - t_arm, 2)
        arm_rec["eval_final_2x_lmax"] = ev_final_2x
        arm_rec["summary"] = {
            "eval_initial_graded": ev0["graded_reward"],
            "eval_final_graded": ev_last["graded_reward"],
            "eval_delta_graded": round(ev_last["graded_reward"] - ev0["graded_reward"], 5),
            "eval_initial_pass1": ev0["pass_at_1"],
            "eval_final_pass1": ev_last["pass_at_1"],
            "eval_delta_pass1": round(ev_last["pass_at_1"] - ev0["pass_at_1"], 5),
            "eval_final_len": ev_last["mean_length"],
            "eval_final_len_gap_w_minus_c": ev_last["len_gap_w_minus_c"],
            "eval_final_kl": ev_last["eval_kl_from_ref"],
            "eval_2x_lmax_pass1": ev_final_2x["pass_at_1"],
            "step1_gn_per_mb": arm_rec["step_logs"][0]["gn_per_mb"],
            "mean_oob_frac_offpolicy": round(float(np.mean([s["oob_frac_offpolicy"] for s in arm_rec["step_logs"]])), 5),
            "mean_active_clip_frac_offpolicy": round(float(np.mean([s["active_clip_frac_offpolicy"] for s in arm_rec["step_logs"]])), 5),
            "nan_steps": nan_steps,
        }
        if is_smoke:
            assert nan_steps == 0
        atomic_write_json(out_path, receipt)
        del opt
        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()

    part_a_rec["total_nan_steps"] = sum(int(a["nan_steps"]) for a in part_a_rec["arms"].values())
    part_a_rec["status"] = "completed"
    part_a_rec["runtime_seconds"] = round(time.perf_counter() - t_p, 2)
    atomic_write_json(out_path, receipt)
    return part_a_rec


# =============================================================================
# 4. Part B (`THM-H10` Full-Weight BF16 Precision Sub-Ladder on top of `B5`)
# =============================================================================


def run_f4_part_b_h10(
    model: nn.Module,
    ref_model: nn.Module,
    tokenizer: Any,
    train_recs: list[dict[str, Any]],
    eval_recs: list[dict[str, Any]],
    *,
    args: argparse.Namespace,
    pad_id: int,
    eos_ids: list[int],
    device: torch.device,
    is_smoke: bool,
    seed: int,
    receipt: dict[str, Any],
    out_path: Path,
) -> dict[str, Any]:
    """Full-Weight BF16 precision sub-ladder on top of `B5_exact_rlvr_core` (ZERO LoRA confound!)."""
    t_p = time.perf_counter()
    rounds = args.steps_b if args.steps_b > 0 else (2 if is_smoke else 24)
    b_rollout = 8 if is_smoke else 32
    group_size = 4 if is_smoke else 8
    mu_disjoint = 4
    prompts_per_mb = b_rollout // mu_disjoint
    seqs_per_mb = prompts_per_mb * group_size
    max_new_tokens = 16 if is_smoke else 384
    eval_every = 2 if is_smoke else 6
    mb_size = args.microbatch_size
    lr = args.lr_b if args.lr_b > 0 else (5.0e-5 if is_smoke else 1.5e-6)

    restore_model_from_ref(model, ref_model)
    pilot_recs = train_recs[: min(16, len(train_recs))]
    pilot_roll = generate_and_repack_rollouts(
        model, tokenizer, pilot_recs,
        group_size=group_size, max_new_tokens=max_new_tokens,
        temperature=1.0, top_p=1.0,
        pad_id=pad_id, eos_ids=eos_ids, device=device,
        is_smoke=is_smoke, step_seed=seed + 601,
    )
    concise_thresh = int(max(8, round(float(np.median(pilot_roll["lengths"])))))
    _, pilot_rg, _ = score_f4_rollouts(pilot_roll, pilot_recs, group_size=group_size, concise_thresh=concise_thresh, is_smoke=is_smoke)
    scale_c = calibrate_step0_scale_constants(pilot_rg, pilot_roll["lengths"], group_size)
    l_0 = float(scale_c["L_0"])
    c_0 = float(scale_c["c_0"])

    ev0 = evaluate_f4_greedy(
        model, ref_model, tokenizer, eval_recs,
        max_new_tokens=max_new_tokens, concise_thresh=concise_thresh,
        pad_id=pad_id, eos_ids=eos_ids, device=device, is_smoke=is_smoke, eval_seed=seed + 9100, mb_size=mb_size,
    )
    print(
        f"\n[F4 Part B (THM-H10) Step 0 Greedy Eval] graded={ev0['graded_reward']:.4f} "
        f"pass@1={ev0['pass_at_1']:.4f} | lr={lr} (BF16 full-weight, ZERO LoRA)",
        flush=True,
    )

    part_b_rec: dict[str, Any] = {
        "status": "running",
        "base_algorithm": "B5_exact_rlvr_core",
        "hyperparams": {
            "rollout_rounds": rounds,
            "total_opt_steps": rounds * mu_disjoint,
            "B_rollout": b_rollout,
            "G": group_size,
            "mu_disjoint_minibatches": mu_disjoint,
            "lr": lr,
            "L_0": l_0,
            "c_0": c_0,
            "concise_thresh": concise_thresh,
            "n_eval_greedy": len(eval_recs),
        },
        "step0_eval": ev0,
        "arms": {},
    }
    receipt["part_b_thm_h10"] = part_b_rec
    atomic_write_json(out_path, receipt)

    arms_use = [a for a in ARMS_F4_PART_B if (not args.arms or a in args.arms)]
    for arm in arms_use:
        t_arm = time.perf_counter()
        restore_model_from_ref(model, ref_model)
        if arm == "B7a_pure_bf16_rtn":
            opt: Any = PureBF16RTNAdamW(model.named_parameters(), lr=lr, betas=(0.9, 0.999), weight_decay=0.0)
        elif arm == "B7b_thm_h10_keyed_sr":
            opt = KeyedSRAdamW(model.named_parameters(), lr=lr, betas=(0.9, 0.999), weight_decay=0.0, seed=seed)
        elif arm == "B7c_thm_h10_sr_fp32_down":
            opt = KeyedSRAdamW(
                model.named_parameters(),
                lr=lr, betas=(0.9, 0.999), weight_decay=0.0, seed=seed,
                fp32_param_substrings=("down_proj",),
            )
        elif arm == "B7d_fp32_master_oracle":
            opt = FP32MasterAdamW(model.named_parameters(), lr=lr, betas=(0.9, 0.999), weight_decay=0.0)
        else:
            raise ValueError(arm)

        nan_steps = 0
        master_mb = round(opt.fp32_master_bytes / (1024.0 * 1024.0), 2)
        arm_rec: dict[str, Any] = {
            "arm": arm,
            "fp32_master_mb": master_mb,
            "status": "running",
            "nan_steps": 0,
            "step_logs": [],
            "eval_trajectory": [{"round": 0, "opt_step": 0, **ev0}],
        }
        part_b_rec["arms"][arm] = arm_rec
        atomic_write_json(out_path, receipt)

        for rnd in range(1, rounds + 1):
            step_seed = seed + 30000 + rnd * 1009
            b_recs = [train_recs[((rnd - 1) * b_rollout + b) % len(train_recs)] for b in range(b_rollout)]
            roll = generate_and_repack_rollouts(
                model, tokenizer, b_recs,
                group_size=group_size, max_new_tokens=max_new_tokens,
                temperature=1.0, top_p=1.0,
                pad_id=pad_id, eos_ids=eos_ids, device=device,
                is_smoke=is_smoke, step_seed=step_seed,
            )
            r_bin, r_grad, tiers = score_f4_rollouts(roll, b_recs, group_size=group_size, concise_thresh=concise_thresh, is_smoke=is_smoke)
            adv_np = compute_advantages_f4(r_grad, roll["lengths"], group_size, "c0_exclusive_loo", c_0=c_0, l_0=l_0)
            adv_t = torch.from_numpy(adv_np).to(device)

            packed_ids = roll["packed_ids"]
            packed_attn = roll["packed_attn"]
            pos_ids = roll["position_ids"]
            rmask = roll["rmask"]

            old_lp_all = compute_batched_logprobs_nodiff(model, packed_ids, packed_attn, mb_size=mb_size)
            ref_lp_all = compute_batched_logprobs_nodiff(ref_model, packed_ids, packed_attn, mb_size=mb_size)
            rnd_kl = float(schulman_k3_kl(old_lp_all, ref_lp_all, rmask).sum().item() / max(1.0, float(rmask.sum().item())))

            surv_list: list[float] = []
            chg_list: list[float] = []
            dp_surv_list: list[float] = []
            dp_cos_list: list[float] = []
            sr_ms_list: list[float] = []

            for mb_idx in range(mu_disjoint):
                d0 = mb_idx * seqs_per_mb
                d1 = d0 + seqs_per_mb
                if float(adv_t[d0:d1].abs().max().item()) == 0.0:
                    continue
                opt.zero_grad(set_to_none=True)
                model.train()
                nonfinite = False
                for m0 in range(d0, d1, mb_size):
                    m1 = min(d1, m0 + mb_size)
                    lp_mb = forward_right_padded_logprobs(
                        model, packed_ids[m0:m1], packed_attn[m0:m1], position_ids=pos_ids[m0:m1]
                    )
                    loss_mb, _, _, _, _ = compute_f4_surrogate_loss(
                        lp_mb, old_lp_all[m0:m1], rmask[m0:m1], adv_t[m0:m1], "luspo_const",
                        mb_seqs=seqs_per_mb, l_0=l_0,
                    )
                    if not torch.isfinite(loss_mb):
                        nonfinite = True
                        break
                    loss_mb.backward()

                gn = float(torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0).item())
                if (not nonfinite) and math.isfinite(gn):
                    tel = opt.step(track_telemetry=True)
                    surv_list.append(tel["weight_survival_frac"])
                    chg_list.append(tel["weight_changed_frac"])
                    dp_surv_list.append(tel["down_proj_survival_frac"])
                    dp_cos_list.append(tel["down_proj_update_cos"])
                    sr_ms_list.append(tel["sr_overhead_ms"])
                    if not check_model_finite(model):
                        nan_steps += 1
                        raise RuntimeError(f"Non-finite weights in {arm} round {rnd} mb {mb_idx}")
                else:
                    nan_steps += 1
                    opt.zero_grad(set_to_none=True)

            stats = summarize_f4_metrics(r_bin, r_grad, tiers, roll["lengths"], group_size=group_size)
            stats["round"] = rnd
            stats["opt_step"] = rnd * mu_disjoint
            stats["kl_from_ref"] = round(rnd_kl, 6)
            stats["weight_survival_frac"] = round(float(np.mean(surv_list)) if surv_list else 0.0, 5)
            stats["weight_changed_frac"] = round(float(np.mean(chg_list)) if chg_list else 0.0, 6)
            stats["down_proj_survival_frac"] = round(float(np.mean(dp_surv_list)) if dp_surv_list else 0.0, 5)
            stats["down_proj_update_cos"] = round(float(np.mean(dp_cos_list)) if dp_cos_list else 0.0, 5)
            stats["sr_overhead_ms"] = round(float(np.mean(sr_ms_list)) if sr_ms_list else 0.0, 3)
            arm_rec["step_logs"].append(stats)
            arm_rec["nan_steps"] = nan_steps

            if rnd % eval_every == 0 or rnd == rounds:
                ev = evaluate_f4_greedy(
                    model, ref_model, tokenizer, eval_recs,
                    max_new_tokens=max_new_tokens, concise_thresh=concise_thresh,
                    pad_id=pad_id, eos_ids=eos_ids, device=device, is_smoke=is_smoke, eval_seed=seed + 9100, mb_size=mb_size,
                )
                arm_rec["eval_trajectory"].append({"round": rnd, "opt_step": rnd * mu_disjoint, **ev})
                print(
                    f"  [F4-B | {arm:25s}] rnd {rnd:2d}/{rounds} | "
                    f"pass@1={ev['pass_at_1']:.4f} graded={ev['graded_reward']:.4f} KL={rnd_kl:.5f} | "
                    f"surv={stats['weight_survival_frac']:.3f} dp_surv={stats['down_proj_survival_frac']:.3f} "
                    f"dp_cos={stats['down_proj_update_cos']:.3f} sr_ms={stats['sr_overhead_ms']:.1f} nan={nan_steps}",
                    flush=True,
                )
                atomic_write_json(out_path, receipt)

            del roll, old_lp_all, ref_lp_all
            if device.type == "cuda" and rnd % 4 == 0:
                torch.cuda.empty_cache()

        # Total parameter L2 movement from initialization (direct smoking gun for RTN sticking vs Keyed SR!)
        with torch.no_grad():
            tot_disp_sq = 0.0
            dp_disp_sq = 0.0
            for (nm, p), pr in zip(model.named_parameters(), ref_model.parameters()):
                d2 = float((p.detach().float() - pr.detach().float()).pow(2).sum().item())
                tot_disp_sq += d2
                if "down_proj" in nm:
                    dp_disp_sq += d2

        ev_last = arm_rec["eval_trajectory"][-1]
        arm_rec["status"] = "completed"
        arm_rec["nan_steps"] = nan_steps
        arm_rec["runtime_seconds"] = round(time.perf_counter() - t_arm, 2)
        arm_rec["summary"] = {
            "fp32_master_mb": master_mb,
            "eval_initial_pass1": ev0["pass_at_1"],
            "eval_final_pass1": ev_last["pass_at_1"],
            "eval_delta_pass1": round(ev_last["pass_at_1"] - ev0["pass_at_1"], 5),
            "eval_final_graded": ev_last["graded_reward"],
            "eval_final_kl": ev_last["eval_kl_from_ref"],
            "mean_weight_survival_frac": round(float(np.mean([s["weight_survival_frac"] for s in arm_rec["step_logs"]])), 5),
            "mean_weight_changed_frac": round(float(np.mean([s["weight_changed_frac"] for s in arm_rec["step_logs"]])), 6),
            "mean_down_proj_survival_frac": round(float(np.mean([s["down_proj_survival_frac"] for s in arm_rec["step_logs"]])), 5),
            "mean_down_proj_update_cos": round(float(np.mean([s["down_proj_update_cos"] for s in arm_rec["step_logs"]])), 5),
            "mean_sr_overhead_ms": round(float(np.mean([s["sr_overhead_ms"] for s in arm_rec["step_logs"]])), 3),
            "total_weight_l2_move": round(math.sqrt(tot_disp_sq), 6),
            "down_proj_l2_move": round(math.sqrt(dp_disp_sq), 6),
            "nan_steps": nan_steps,
        }
        if is_smoke:
            assert nan_steps == 0
        atomic_write_json(out_path, receipt)
        del opt
        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()

    part_b_rec["total_nan_steps"] = sum(int(a["nan_steps"]) for a in part_b_rec["arms"].values())
    part_b_rec["status"] = "completed"
    part_b_rec["runtime_seconds"] = round(time.perf_counter() - t_p, 2)
    atomic_write_json(out_path, receipt)
    return part_b_rec


# =============================================================================
# 5. Part C — Real Full-Weight Converged Contact Optimizer-Split (`C(i)` & `C(ii)`)
# =============================================================================


def _contact_expected_logit_grad(
    pi: np.ndarray,
    pi_ref: np.ndarray,
    R: np.ndarray,
    L: np.ndarray,
    mode: str,
    *,
    G: int = 8,
    beta_kl: float = 0.085,
    eps: float = 1e-4,
) -> np.ndarray:
    """Exact analytical expected logit gradient for `loo_const` vs `grpo_1_over_L` at group size `G`."""
    p = float(np.dot(pi, R))
    if mode == "loo_const":
        c = R - p
    elif mode == "grpo_1_over_L":
        a1 = 0.0
        for k in range(G - 1):
            m = k + 1
            prob = math.comb(G - 1, k) * (p ** k) * ((1.0 - p) ** (G - 1 - k))
            sd = math.sqrt(m * (G - m) / (G * (G - 1)))
            a1 += prob * (1.0 - m / G) / (sd + eps)
        q_g = a1 / max(1.0 - p, 1e-15)
        c = q_g * (R - p) / L
    else:
        raise ValueError(mode)
    c = c - beta_kl * np.log(np.clip(pi, 1e-30, 1.0) / np.clip(pi_ref, 1e-30, 1.0))
    return pi * (c - float(np.dot(pi, c)))


def _make_part_c_optimizer(model: nn.Module, opt_name: str, lr: float) -> Any:
    if opt_name == "AdamW":
        return FP32MasterAdamW(model.named_parameters(), lr=lr, betas=(0.9, 0.999), weight_decay=0.0)
    if opt_name == "RMSProp":
        return FP32MasterAdamW(model.named_parameters(), lr=lr, betas=(0.0, 0.999), weight_decay=0.0)
    if opt_name == "Muon":
        return MuonHybrid(model.named_parameters(), lr=lr, adam_lr=lr, momentum=0.95, nesterov=True, ns_steps=5, weight_decay=0.0)
    raise ValueError(opt_name)


def run_f4_part_c_i_exact_llm_and_spectral_probe(
    model: nn.Module,
    ref_model: nn.Module,
    tokenizer: Any,
    train_recs: list[dict[str, Any]],
    *,
    pad_id: int,
    eos_ids: list[int],
    device: torch.device,
    is_smoke: bool,
    seed: int,
    mb_size: int = 8,
) -> dict[str, Any]:
    """Part C(i): Exact-expectation `{ExactRLVR, Contact GRPO}` x `{AdamW, RMSProp, Muon}` directly on real
    full-weight model logits/weights from `pi_0 = pi_ref` + real multi-token matrix `kappa(G)` & `<grad U, Polar(v)>` probe!
    """
    t0 = time.perf_counter()
    G = 8
    beta_kl = 0.085
    R = np.array([1.0, 1.0, 0.0, 0.0], dtype=np.float64)
    L = np.array([4.0, 36.0, 2.5, 12.0], dtype=np.float64)
    pi_ref_np = np.array([0.0002, 0.0200, 0.9500, 0.0298], dtype=np.float64)

    # Analytic optimum of ExactRLVR (`loo_const + beta_kl * KL`)
    log_star = np.log(pi_ref_np) + R / beta_kl
    log_star -= np.max(log_star)
    pi_star = np.exp(log_star) / np.sum(np.exp(log_star))
    j_star = float(np.dot(pi_star, R))
    el_star = float(np.dot(pi_star, L) * 100.0)

    # Prepare real prompt input tensor on model
    restore_model_from_ref(model, ref_model)
    if is_smoke:
        in_ids = torch.tensor([[3, 5, 7, 9, 11, 13, 15, 17]], dtype=torch.long, device=device)
        in_attn = torch.ones_like(in_ids)
        cand_ids = torch.tensor([4, 8, 12, 16], dtype=torch.long, device=device)
    else:
        enc = tokenizer([train_recs[0]["prompt"]], return_tensors="pt", padding=False).to(device)
        in_ids = enc["input_ids"]
        in_attn = enc["attention_mask"]
        # Pick 4 distinct high-rank token IDs from vocabulary
        cand_ids = torch.tensor([16, 17, 18, 19], dtype=torch.long, device=device)
    pos_ids = torch.arange(in_ids.shape[1], dtype=torch.long, device=device).unsqueeze(0)

    # Freeze exact logit offset so softmax(model(x).logits[0, -1, cand_ids] + z_offset) == pi_ref_np at theta_0!
    model.eval()
    with torch.no_grad():
        z0_raw = model(input_ids=in_ids, attention_mask=in_attn, position_ids=pos_ids, use_cache=False).logits[0, -1, cand_ids].float()
        z_offset = torch.tensor(np.log(pi_ref_np), dtype=torch.float32, device=device) - z0_raw

    # Calibrate initial logit step magnitude across AdamW / RMSProp / Muon on ExactRLVR step 1
    target_dz = 0.85
    cal_lrs: dict[str, float] = {}
    for opt_name in ("AdamW", "RMSProp", "Muon"):
        restore_model_from_ref(model, ref_model)
        trial_lr = 1.5e-3 if is_smoke else 2.5e-5
        opt_cal = _make_part_c_optimizer(model, opt_name, trial_lr)
        model.train()
        z_cur = model(input_ids=in_ids, attention_mask=in_attn, position_ids=pos_ids, use_cache=False).logits[0, -1, cand_ids].float() + z_offset
        pi_cur = F.softmax(z_cur, dim=0).detach().cpu().numpy().astype(np.float64)
        gz = _contact_expected_logit_grad(pi_cur, pi_ref_np, R, L, "loo_const", G=G, beta_kl=beta_kl)
        loss_cal = -(z_cur * torch.tensor(gz, dtype=torch.float32, device=device)).sum()
        opt_cal.zero_grad(set_to_none=True)
        loss_cal.backward()
        opt_cal.step()
        with torch.no_grad():
            z_after = model(input_ids=in_ids, attention_mask=in_attn, position_ids=pos_ids, use_cache=False).logits[0, -1, cand_ids].float() + z_offset
            dz = float((z_after - z_cur.detach()).norm().item())
        lr_scaled = trial_lr * (target_dz / max(dz, 1e-6))
        cal_lrs[opt_name] = float(max(1e-7, min(5e-2, lr_scaled)))
        del opt_cal

    eq_steps = 120 if is_smoke else 300
    eq_results: dict[str, Any] = {
        "analytic_exact_optimum": {"J_star": round(j_star, 5), "E_L_star_tokens": round(el_star, 2)},
        "calibrated_lrs": {k: round(v, 8) for k, v in cal_lrs.items()},
        "fields": {},
    }

    for field in ("loo_const", "grpo_1_over_L"):
        opt_map: dict[str, Any] = {}
        for opt_name in ("AdamW", "RMSProp", "Muon"):
            restore_model_from_ref(model, ref_model)
            opt = _make_part_c_optimizer(model, opt_name, cal_lrs[opt_name])
            nan_steps = 0
            last_gn = 0.0
            pi_final = pi_ref_np.copy()
            steps_done = 0

            for st in range(1, eq_steps + 1):
                steps_done = st
                model.train()
                z_cur = model(input_ids=in_ids, attention_mask=in_attn, position_ids=pos_ids, use_cache=False).logits[0, -1, cand_ids].float() + z_offset
                pi_cur = F.softmax(z_cur, dim=0).detach().cpu().numpy().astype(np.float64)
                pi_final = pi_cur
                gz = _contact_expected_logit_grad(pi_cur, pi_ref_np, R, L, field, G=G, beta_kl=beta_kl)
                last_gn = float(np.linalg.norm(gz))
                if last_gn < 2e-4:
                    break
                loss_eq = -(z_cur * torch.tensor(gz, dtype=torch.float32, device=device)).sum()
                opt.zero_grad(set_to_none=True)
                loss_eq.backward()
                gn_p = float(torch.nn.utils.clip_grad_norm_(model.parameters(), 10.0).item())
                if math.isfinite(gn_p):
                    opt.step()
                else:
                    nan_steps += 1
                    opt.zero_grad(set_to_none=True)

            j_val = float(np.dot(pi_final, R))
            el_val = float(np.dot(pi_final, L) * 100.0)
            opt_map[opt_name] = {
                "J": round(j_val, 5),
                "E_L_tokens": round(el_val, 2),
                "pi": [round(float(x), 5) for x in pi_final],
                "final_logit_grad_norm": round(last_gn, 6),
                "steps_done": steps_done,
                "nan_steps": nan_steps,
            }
            del opt
        js = [v["J"] for v in opt_map.values()]
        ls = [v["E_L_tokens"] for v in opt_map.values()]
        eq_results["fields"][field] = {
            "optimizers": opt_map,
            "J_spread": round(max(js) - min(js), 5),
            "E_L_spread_tokens": round(max(ls) - min(ls), 2),
        }

    # Real Multi-Token Matrix `kappa(G)` & `<grad U, Polar(v)>` Spectral Probe on Real Model 2D Layers!
    restore_model_from_ref(model, ref_model)
    probe_b = 4 if is_smoke else 8
    probe_g = 4
    probe_recs = train_recs[:probe_b]
    probe_roll = generate_and_repack_rollouts(
        model, tokenizer, probe_recs,
        group_size=probe_g, max_new_tokens=(20 if is_smoke else 192),
        temperature=1.0, top_p=1.0,
        pad_id=pad_id, eos_ids=eos_ids, device=device,
        is_smoke=is_smoke, step_seed=seed + 7123,
    )
    ct = int(max(8, round(float(np.median(probe_roll["lengths"])))))
    _, probe_rg, _ = score_f4_rollouts(probe_roll, probe_recs, group_size=probe_g, concise_thresh=ct, is_smoke=is_smoke)
    sc_p = calibrate_step0_scale_constants(probe_rg, probe_roll["lengths"], probe_g)

    def _collect_2d_grads(field_mode: str) -> dict[str, torch.Tensor]:
        for p in model.parameters():
            p.grad = None
        adv_m = "c0_exclusive_loo" if field_mode == "loo_const" else "group_std"
        adv_np = compute_advantages_f4(probe_rg, probe_roll["lengths"], probe_g, adv_m, c_0=sc_p["c_0"], l_0=sc_p["L_0"])
        adv_t = torch.from_numpy(adv_np).to(device)
        p_ids = probe_roll["packed_ids"]
        p_attn = probe_roll["packed_attn"]
        p_pos = probe_roll["position_ids"]
        rm = probe_roll["rmask"]
        n_s = p_ids.shape[0]
        fam = "const_tok" if field_mode == "loo_const" else "grpo_tok"
        model.train()
        for m0 in range(0, n_s, mb_size):
            m1 = min(n_s, m0 + mb_size)
            lp_m = forward_right_padded_logprobs(model, p_ids[m0:m1], p_attn[m0:m1], position_ids=p_pos[m0:m1])
            loss_m, _, _, _, _ = compute_f4_surrogate_loss(
                lp_m, lp_m.detach(), rm[m0:m1], adv_t[m0:m1], fam, mb_seqs=n_s, l_0=sc_p["L_0"]
            )
            loss_m.backward()
        out: dict[str, torch.Tensor] = {}
        # Sample up to 14 representative 2D layers (first, middle, last transformer blocks) for fast exact SVD
        cand_2d = [(n, p) for n, p in model.named_parameters() if is_muon_2d_param(n, p) and p.grad is not None]
        stride = max(1, len(cand_2d) // 14)
        for n, p in cand_2d[::stride]:
            out[n] = p.grad.detach().float().cpu().clone()
        for p in model.parameters():
            p.grad = None
        return out

    grads_exact = _collect_2d_grads("loo_const")
    grads_contact = _collect_2d_grads("grpo_1_over_L")

    layer_probes: list[dict[str, Any]] = []
    for lname in grads_exact:
        if lname not in grads_contact:
            continue
        g_u = grads_exact[lname]
        g_v = grads_contact[lname]
        sv = torch.linalg.svdvals(g_v)
        sv_pos = sv[sv > 1e-7 * max(float(sv[0].item()), 1e-12)]
        k_top10 = min(10, int(sv_pos.numel()))
        kappa_top10 = float(sv_pos[0].item() / max(float(sv_pos[k_top10 - 1].item()), 1e-12)) if k_top10 >= 2 else 1.0
        kappa_full = float(sv_pos[0].item() / max(float(sv_pos[-1].item()), 1e-12)) if sv_pos.numel() >= 2 else 1.0
        p_sv = (sv_pos ** 2) / max(float((sv_pos ** 2).sum().item()), 1e-30)
        eff_rank = float(math.exp(-float((p_sv * torch.log(p_sv.clamp(min=1e-30))).sum().item())))

        polar_v = newton_schulz5_orthogonalize(g_v, steps=5)
        adam_v = g_v / (g_v.abs() + 1e-8)

        def _cos(a: torch.Tensor, b: torch.Tensor) -> float:
            return float((a * b).sum().item() / max(float(a.norm().item() * b.norm().item()), 1e-30))

        inner_u_polar = float((g_u * polar_v).sum().item())
        layer_probes.append(
            {
                "layer": lname,
                "shape": list(g_v.shape),
                "kappa_top10": round(kappa_top10, 3),
                "kappa_full": round(kappa_full, 2),
                "effective_rank": round(eff_rank, 2),
                "inner_gradU_polarV": round(inner_u_polar, 6),
                "cos_gradU_v": round(_cos(g_u, g_v), 5),
                "cos_gradU_adamV": round(_cos(g_u, adam_v), 5),
                "cos_gradU_polarV": round(_cos(g_u, polar_v), 5),
                "cos_adamV_polarV": round(_cos(adam_v, polar_v), 5),
            }
        )

    spectral_summary = {
        "n_layers_probed": len(layer_probes),
        "median_kappa_top10": round(float(np.median([x["kappa_top10"] for x in layer_probes])), 3) if layer_probes else 0.0,
        "median_effective_rank": round(float(np.median([x["effective_rank"] for x in layer_probes])), 2) if layer_probes else 0.0,
        "mean_cos_gradU_v": round(float(np.mean([x["cos_gradU_v"] for x in layer_probes])), 5) if layer_probes else 0.0,
        "mean_cos_gradU_adamV": round(float(np.mean([x["cos_gradU_adamV"] for x in layer_probes])), 5) if layer_probes else 0.0,
        "mean_cos_gradU_polarV": round(float(np.mean([x["cos_gradU_polarV"] for x in layer_probes])), 5) if layer_probes else 0.0,
        "mean_cos_adamV_polarV": round(float(np.mean([x["cos_adamV_polarV"] for x in layer_probes])), 5) if layer_probes else 0.0,
        "layers": layer_probes,
    }

    print(
        f"[F4 Part C(i) Exact Real-LLM Split] loo_const J_spread={eq_results['fields']['loo_const']['J_spread']:.5f} | "
        f"grpo_1_over_L J_spread={eq_results['fields']['grpo_1_over_L']['J_spread']:.5f} | "
        f"med kappa_10={spectral_summary['median_kappa_top10']} cos(Adam,Polar)={spectral_summary['mean_cos_adamV_polarV']:.3f}",
        flush=True,
    )
    return {
        "status": "completed",
        "exact_real_llm_split": eq_results,
        "spectral_matrix_probe": spectral_summary,
        "runtime_seconds": round(time.perf_counter() - t0, 2),
    }


def run_f4_part_c_opt(
    model: nn.Module,
    ref_model: nn.Module,
    tokenizer: Any,
    train_recs: list[dict[str, Any]],
    eval_recs: list[dict[str, Any]],
    *,
    args: argparse.Namespace,
    pad_id: int,
    eos_ids: list[int],
    device: torch.device,
    is_smoke: bool,
    seed: int,
    receipt: dict[str, Any],
    out_path: Path,
) -> dict[str, Any]:
    """Part C: C(i) Real-LLM Exact Split + Spectral Probe AND C(ii) Online Full-Weight BF16 2x3 Factorial."""
    t_all = time.perf_counter()
    part_c_rec: dict[str, Any] = {"status": "running"}
    receipt["part_c_contact_opt"] = part_c_rec
    atomic_write_json(out_path, receipt)

    # C(i): Guaranteed Real-LLM Exact Equilibrium Split + Matrix Spectral Probe
    ci_rec = run_f4_part_c_i_exact_llm_and_spectral_probe(
        model, ref_model, tokenizer, train_recs,
        pad_id=pad_id, eos_ids=eos_ids, device=device, is_smoke=is_smoke, seed=seed, mb_size=args.microbatch_size,
    )
    part_c_rec["part_c_i_exact_llm_and_spectral"] = ci_rec
    atomic_write_json(out_path, receipt)

    # C(ii): Online Full-Weight BF16 2x3 Factorial: {ExactRLVR (B5), Contact GRPO (B0)} x {AdamW, RMSProp, Muon}
    t_cii = time.perf_counter()
    steps = args.steps_c if args.steps_c > 0 else (2 if is_smoke else 40)
    batch_prompts = 4 if is_smoke else 16
    group_size = 4
    max_new_tokens = 16 if is_smoke else 320
    eval_every = 2 if is_smoke else 10
    mb_size = args.microbatch_size
    beta_kl = float(args.beta_kl)
    lr_adam = args.lr_c if args.lr_c > 0 else (4e-4 if is_smoke else 2.0e-6)

    restore_model_from_ref(model, ref_model)
    pilot_recs = train_recs[:batch_prompts]
    pilot_roll = generate_and_repack_rollouts(
        model, tokenizer, pilot_recs,
        group_size=group_size, max_new_tokens=max_new_tokens,
        temperature=1.0, top_p=1.0,
        pad_id=pad_id, eos_ids=eos_ids, device=device,
        is_smoke=is_smoke, step_seed=seed + 7777,
    )
    concise_thresh = int(max(8, round(float(np.median(pilot_roll["lengths"])))))
    _, pilot_rg, _ = score_f4_rollouts(pilot_roll, pilot_recs, group_size=group_size, concise_thresh=concise_thresh, is_smoke=is_smoke)
    scale_c = calibrate_step0_scale_constants(pilot_rg, pilot_roll["lengths"], group_size)
    l_0 = float(scale_c["L_0"])
    c_0 = float(scale_c["c_0"])

    ev0 = evaluate_f4_greedy(
        model, ref_model, tokenizer, eval_recs,
        max_new_tokens=max_new_tokens, concise_thresh=concise_thresh,
        pad_id=pad_id, eos_ids=eos_ids, device=device, is_smoke=is_smoke, eval_seed=seed + 9200, mb_size=mb_size,
    )
    print(
        f"\n[F4 Part C(ii) Step 0 Greedy Eval] graded={ev0['graded_reward']:.4f} pass@1={ev0['pass_at_1']:.4f} "
        f"len={ev0['mean_length']:.1f} | beta_KL={beta_kl} L_0={l_0:.1f} c_0={c_0:.4f}",
        flush=True,
    )

    def _compute_field_grad(field: str, roll: dict[str, Any], r_grad: list[float]) -> tuple[float, float]:
        packed_ids = roll["packed_ids"]
        packed_attn = roll["packed_attn"]
        pos_ids = roll["position_ids"]
        rmask = roll["rmask"]
        n_seq = packed_ids.shape[0]
        adv_m = "c0_exclusive_loo" if field == "ExactRLVR" else "group_std"
        adv_np = compute_advantages_f4(r_grad, roll["lengths"], group_size, adv_m, c_0=c_0, l_0=l_0)
        adv_t = torch.from_numpy(adv_np).to(device)
        ref_lp_all = compute_batched_logprobs_nodiff(ref_model, packed_ids, packed_attn, mb_size=mb_size)

        model.train()
        tot_kl = 0.0
        tot_tok = float(max(1.0, rmask.sum().item()))
        for m0 in range(0, n_seq, mb_size):
            m1 = min(n_seq, m0 + mb_size)
            lp_mb = forward_right_padded_logprobs(model, packed_ids[m0:m1], packed_attn[m0:m1], position_ids=pos_ids[m0:m1])
            rm_mb = rmask[m0:m1]
            adv_mb = adv_t[m0:m1]
            kl_mb = schulman_k3_kl(lp_mb, ref_lp_all[m0:m1], rm_mb)
            seq_lens = rm_mb.sum(dim=-1).clamp(min=1.0)
            if field == "ExactRLVR":
                # Matched PG-to-KL ratio via frozen 1/L_0 on BOTH PG and KL!
                denom = float(n_seq * max(1.0, l_0))
                loss_pg = -(masked_select_zero(rm_mb, lp_mb * adv_mb.unsqueeze(-1)).sum()) / denom
                loss_kl = beta_kl * kl_mb.sum() / denom
            else:
                # Contact GRPO 1/|o_i| + group_std + matched 1/|o_i| beta_KL
                loss_pg = -((masked_select_zero(rm_mb, lp_mb).sum(dim=-1) / seq_lens) * adv_mb).sum() / float(n_seq)
                loss_kl = beta_kl * (kl_mb.sum(dim=-1) / seq_lens).sum() / float(n_seq)
            (loss_pg + loss_kl).backward()
            with torch.no_grad():
                tot_kl += float(kl_mb.sum().item())
        gn = float(torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0).item())
        return gn, tot_kl / tot_tok

    def _measure_post_step_kl(roll: dict[str, Any], ref_lp_pilot: torch.Tensor) -> float:
        lp_new = compute_batched_logprobs_nodiff(model, roll["packed_ids"], roll["packed_attn"], mb_size=mb_size)
        return float(schulman_k3_kl(lp_new, ref_lp_pilot, roll["rmask"]).sum().item() / max(1.0, float(roll["rmask"].sum().item())))

    # 1-Shot Exact Fisher/KL LR Calibration for RMSProp & Muon (matching AdamW Step-1 KL within +/-15%!)
    ref_lp_pilot = compute_batched_logprobs_nodiff(ref_model, pilot_roll["packed_ids"], pilot_roll["packed_attn"], mb_size=mb_size)
    calibrated_lrs: dict[str, dict[str, Any]] = {}
    for field in ("ExactRLVR", "ContactGRPO"):
        calibrated_lrs[field] = {}
        # Reference AdamW Step-1 KL
        restore_model_from_ref(model, ref_model)
        opt_a = _make_part_c_optimizer(model, "AdamW", lr_adam)
        opt_a.zero_grad(set_to_none=True)
        _compute_field_grad(field, pilot_roll, pilot_rg)
        opt_a.step()
        kl_target = max(1e-7, _measure_post_step_kl(pilot_roll, ref_lp_pilot))
        calibrated_lrs[field]["AdamW"] = {"lr": lr_adam, "step1_kl": round(kl_target, 7), "rel_err_vs_adam": 0.0}
        del opt_a

        for opt_name in ("RMSProp", "Muon"):
            # Quadratic Fisher law: KL(theta_0 + eta d || theta_0) ~ 0.5 * eta^2 * d^T F d
            eta = lr_adam
            kl_cur = kl_target
            for _refine in range(2):
                restore_model_from_ref(model, ref_model)
                opt_t = _make_part_c_optimizer(model, opt_name, eta)
                opt_t.zero_grad(set_to_none=True)
                _compute_field_grad(field, pilot_roll, pilot_rg)
                opt_t.step()
                kl_cur = _measure_post_step_kl(pilot_roll, ref_lp_pilot)
                del opt_t
                rel_err = abs(kl_cur - kl_target) / max(kl_target, 1e-12)
                if rel_err <= 0.12:
                    break
                scale = math.sqrt(kl_target / max(kl_cur, 1e-12))
                eta = float(max(lr_adam * 0.05, min(lr_adam * 40.0, eta * scale)))
            # Final verification pass at calibrated eta
            restore_model_from_ref(model, ref_model)
            opt_v = _make_part_c_optimizer(model, opt_name, eta)
            opt_v.zero_grad(set_to_none=True)
            _compute_field_grad(field, pilot_roll, pilot_rg)
            opt_v.step()
            kl_final = _measure_post_step_kl(pilot_roll, ref_lp_pilot)
            del opt_v
            calibrated_lrs[field][opt_name] = {
                "lr": round(eta, 9),
                "step1_kl": round(kl_final, 7),
                "rel_err_vs_adam": round((kl_final - kl_target) / max(kl_target, 1e-12), 4),
            }

    print(f"[F4 Part C(ii)] 1-Shot Fisher/KL Calibrated LRs: {calibrated_lrs}", flush=True)

    cii_rec: dict[str, Any] = {
        "status": "running",
        "hyperparams": {
            "steps": steps,
            "batch_prompts": batch_prompts,
            "group_size": group_size,
            "beta_kl": beta_kl,
            "L_0": l_0,
            "c_0": c_0,
            "concise_thresh": concise_thresh,
            "n_eval_greedy": len(eval_recs),
        },
        "fisher_kl_calibrated_lrs": calibrated_lrs,
        "step0_eval": ev0,
        "arms": {},
    }
    part_c_rec["part_c_ii_online_2x3"] = cii_rec
    atomic_write_json(out_path, receipt)

    pairs_2x3 = [
        (field, opt_name)
        for field in ("ExactRLVR", "ContactGRPO")
        for opt_name in ("AdamW", "RMSProp", "Muon")
    ]
    for field, opt_name in pairs_2x3:
        arm_key = f"{field}__{opt_name}"
        if args.arms and arm_key not in args.arms:
            continue
        t_arm = time.perf_counter()
        restore_model_from_ref(model, ref_model)
        lr_use = float(calibrated_lrs[field][opt_name]["lr"])
        opt = _make_part_c_optimizer(model, opt_name, lr_use)
        nan_steps = 0

        arm_rec: dict[str, Any] = {
            "arm": arm_key,
            "field": field,
            "optimizer": opt_name,
            "lr": lr_use,
            "status": "running",
            "nan_steps": 0,
            "step_logs": [],
            "eval_trajectory": [{"step": 0, **ev0}],
        }
        cii_rec["arms"][arm_key] = arm_rec
        atomic_write_json(out_path, receipt)

        for step in range(1, steps + 1):
            step_seed = seed + 50000 + step * 1009
            b_recs = [train_recs[((step - 1) * batch_prompts + b) % len(train_recs)] for b in range(batch_prompts)]
            roll = generate_and_repack_rollouts(
                model, tokenizer, b_recs,
                group_size=group_size, max_new_tokens=max_new_tokens,
                temperature=1.0, top_p=1.0,
                pad_id=pad_id, eos_ids=eos_ids, device=device,
                is_smoke=is_smoke, step_seed=step_seed,
            )
            r_bin, r_grad, tiers = score_f4_rollouts(roll, b_recs, group_size=group_size, concise_thresh=concise_thresh, is_smoke=is_smoke)
            opt.zero_grad(set_to_none=True)
            gn, mean_kl = _compute_field_grad(field, roll, r_grad)
            if math.isfinite(gn):
                opt.step()
                if not check_model_finite(model):
                    nan_steps += 1
                    raise RuntimeError(f"Non-finite weights in {arm_key} step {step}")
            else:
                nan_steps += 1
                opt.zero_grad(set_to_none=True)

            stats = summarize_f4_metrics(r_bin, r_grad, tiers, roll["lengths"], group_size=group_size)
            stats["step"] = step
            stats["kl_from_ref"] = round(mean_kl, 6)
            stats["grad_norm"] = round(gn, 5) if math.isfinite(gn) else float("nan")
            arm_rec["step_logs"].append(stats)
            arm_rec["nan_steps"] = nan_steps

            if step % eval_every == 0 or step == steps:
                ev = evaluate_f4_greedy(
                    model, ref_model, tokenizer, eval_recs,
                    max_new_tokens=max_new_tokens, concise_thresh=concise_thresh,
                    pad_id=pad_id, eos_ids=eos_ids, device=device, is_smoke=is_smoke, eval_seed=seed + 9200, mb_size=mb_size,
                )
                arm_rec["eval_trajectory"].append({"step": step, **ev})
                print(
                    f"  [F4-C(ii) | {arm_key:20s}] step {step:2d}/{steps} | "
                    f"graded={ev['graded_reward']:.4f} pass@1={ev['pass_at_1']:.4f} len={ev['mean_length']:5.1f} "
                    f"KL={mean_kl:.5f} nan={nan_steps}",
                    flush=True,
                )
                atomic_write_json(out_path, receipt)

            del roll
            if device.type == "cuda" and step % 5 == 0:
                torch.cuda.empty_cache()

        ev_last = arm_rec["eval_trajectory"][-1]
        tail = arm_rec["step_logs"][-max(1, min(5, len(arm_rec["step_logs"]))) :]
        arm_rec["status"] = "completed"
        arm_rec["nan_steps"] = nan_steps
        arm_rec["runtime_seconds"] = round(time.perf_counter() - t_arm, 2)
        arm_rec["summary"] = {
            "eval_final_graded": ev_last["graded_reward"],
            "eval_final_pass1": ev_last["pass_at_1"],
            "eval_final_len": ev_last["mean_length"],
            "eval_final_kl": ev_last["eval_kl_from_ref"],
            "eval_final_tier_dist": ev_last["tier_dist"],
            "train_tail_graded": round(float(np.mean([s["graded_reward"] for s in tail])), 5),
            "train_tail_len": round(float(np.mean([s["mean_length"] for s in tail])), 2),
            "train_tail_kl": round(float(np.mean([s["kl_from_ref"] for s in tail])), 6),
            "nan_steps": nan_steps,
        }
        if is_smoke:
            assert nan_steps == 0
        atomic_write_json(out_path, receipt)
        del opt
        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()

    # 3-Optimizer Cross-Optimizer Dispersion Summary
    disp: dict[str, Any] = {}
    for field in ("ExactRLVR", "ContactGRPO"):
        sums = [cii_rec["arms"][f"{field}__{o}"]["summary"] for o in ("AdamW", "RMSProp", "Muon") if f"{field}__{o}" in cii_rec["arms"]]
        if len(sums) >= 2:
            g_vals = [s["eval_final_graded"] for s in sums]
            p_vals = [s["eval_final_pass1"] for s in sums]
            l_vals = [s["eval_final_len"] for s in sums]
            k_vals = [s["train_tail_kl"] for s in sums]
            disp[field] = {
                "spread_eval_graded": round(max(g_vals) - min(g_vals), 5),
                "spread_eval_pass1": round(max(p_vals) - min(p_vals), 5),
                "spread_eval_len": round(max(l_vals) - min(l_vals), 2),
                "min_train_tail_kl": round(min(k_vals), 6),
                "max_train_tail_kl": round(max(k_vals), 6),
            }
    if "ExactRLVR" in disp and "ContactGRPO" in disp:
        disp["contact_over_exact_ratios"] = {
            "ratio_eval_graded_spread": round(disp["ContactGRPO"]["spread_eval_graded"] / max(disp["ExactRLVR"]["spread_eval_graded"], 1e-6), 3),
            "ratio_eval_len_spread": round(disp["ContactGRPO"]["spread_eval_len"] / max(disp["ExactRLVR"]["spread_eval_len"], 1e-6), 3),
        }

    cii_rec["dispersion_summary"] = disp
    cii_rec["total_nan_steps"] = sum(int(a["nan_steps"]) for a in cii_rec["arms"].values())
    cii_rec["status"] = "completed"
    cii_rec["runtime_seconds"] = round(time.perf_counter() - t_cii, 2)

    part_c_rec["total_nan_steps"] = cii_rec["total_nan_steps"]
    part_c_rec["status"] = "completed"
    part_c_rec["runtime_seconds"] = round(time.perf_counter() - t_all, 2)
    atomic_write_json(out_path, receipt)
    return part_c_rec


# =============================================================================
# 6. CLI Entrypoint
# =============================================================================


def run_f4_experiment(args: argparse.Namespace) -> dict[str, Any]:
    t_all = time.perf_counter()
    unit_rec = run_f4_unit_assertions()
    print(
        f"[F4 Unit Assertions] PASS (GSPO==GRPO={unit_rec['on_policy_max_diff_gspo_vs_grpo']:.2e}, "
        f"LUSPO-Const==1/L0={unit_rec['on_policy_max_diff_luspo_const_vs_1_over_L0']:.2e}, "
        f"RTN_surv={unit_rec['rtn_tiny_step_survival']}, SR_surv={unit_rec['keyed_sr_128seed_survival']})",
        flush=True,
    )

    is_smoke = bool(args.smoke or args.cpu_smoke)
    seed = int(args.seed)
    n_eval = args.n_eval if args.n_eval > 0 else (8 if is_smoke else 128)

    if is_smoke:
        device = torch.device("cpu")
        # Use genuine BF16 weights even on CPU smoke so BF16 RTN vs Keyed SR & FP32 master paths are tested live!
        model, pad_id, eos_ids = build_smoke_qwen2(seed, dtype=torch.bfloat16)
        model.to(device)
        tokenizer = None
        model_name = "Qwen2ForCausalLM(smoke:2L,H64,V32,BF16)"
        train_recs = [{"id": f"s_tr_{i}", "question": f"q{i}", "prompt": f"p{i}", "gold": float(i)} for i in range(32)]
        eval_recs = [{"id": f"s_ev_{i}", "question": f"eq{i}", "prompt": f"ep{i}", "gold": float(i)} for i in range(n_eval)]
    else:
        if not torch.cuda.is_available():
            raise RuntimeError("Non-smoke mode requires CUDA GPU; pass --smoke for CPU verification.")
        from transformers import AutoModelForCausalLM, AutoTokenizer

        device = torch.device("cuda")
        model_name = args.model
        gpu_name = torch.cuda.get_device_name(0)
        vram_gb = round(torch.cuda.get_device_properties(0).total_memory / (1024**3), 2)
        print(f"=== [F4] Loading Full-Weight BF16 {model_name} on {gpu_name} ({vram_gb} GiB) ===", flush=True)
        tokenizer = AutoTokenizer.from_pretrained(model_name, trust_remote_code=False)
        tokenizer.padding_side = "left"
        if tokenizer.pad_token_id is None:
            tokenizer.pad_token = tokenizer.eos_token
        pad_id = int(tokenizer.pad_token_id)
        model = AutoModelForCausalLM.from_pretrained(
            model_name, torch_dtype=torch.bfloat16, attn_implementation="sdpa"
        ).to(device)
        eos_ids = resolve_eos_ids(model, tokenizer)
        train_recs, eval_recs = load_gsm8k_datasets(tokenizer, n_train=1024, n_eval=n_eval, seed=seed)

    for p in model.parameters():
        p.requires_grad_(True)
    right_pad_err = verify_right_pad_invariance(model, pad_id, device)
    ref_model = clone_frozen_ref_model(model)
    n_trainable = count_trainable_params(model)
    print(f"[F4] Full-weight BF16 trainable params={n_trainable:,} | right_pad_max_err={right_pad_err:.2e}", flush=True)

    out_path = args.out_dir / args.out_name
    receipt: dict[str, Any] = {
        "experiment": "F4_exactrlvr_thm_h10_and_contact_opt_fullweight_bf16",
        "mode": "smoke" if is_smoke else "flagship",
        "part": args.part,
        "model": model_name,
        "device": str(device),
        "gpu_name": torch.cuda.get_device_name(0) if device.type == "cuda" else "cpu",
        "seed": seed,
        "full_weight_bf16": True,
        "trainable_params": n_trainable,
        "right_pad_invariance_max_err": right_pad_err,
        "unit_assertions": unit_rec,
        "status": "running",
    }
    atomic_write_json(out_path, receipt)

    total_nan = 0
    if args.part in ("part_a", "all"):
        res_a = run_f4_part_a(
            model, ref_model, tokenizer, train_recs, eval_recs,
            args=args, pad_id=pad_id, eos_ids=eos_ids, device=device,
            is_smoke=is_smoke, seed=seed, receipt=receipt, out_path=out_path,
        )
        total_nan += int(res_a.get("total_nan_steps", 0))

    if args.part in ("part_b_h10", "all"):
        res_b = run_f4_part_b_h10(
            model, ref_model, tokenizer, train_recs, eval_recs,
            args=args, pad_id=pad_id, eos_ids=eos_ids, device=device,
            is_smoke=is_smoke, seed=seed, receipt=receipt, out_path=out_path,
        )
        total_nan += int(res_b.get("total_nan_steps", 0))

    if args.part in ("part_c_opt", "all"):
        res_c = run_f4_part_c_opt(
            model, ref_model, tokenizer, train_recs, eval_recs,
            args=args, pad_id=pad_id, eos_ids=eos_ids, device=device,
            is_smoke=is_smoke, seed=seed, receipt=receipt, out_path=out_path,
        )
        total_nan += int(res_c.get("total_nan_steps", 0))

    receipt["total_nan_steps"] = total_nan
    receipt["status"] = "completed"
    receipt["total_runtime_seconds"] = round(time.perf_counter() - t_all, 2)
    atomic_write_json(out_path, receipt)
    if is_smoke:
        assert total_nan == 0, f"Smoke assertion failed: total_nan_steps={total_nan}"
    print(f"\n=== [F4 COMPLETE] {out_path} | total_nan_steps={total_nan} | {receipt['total_runtime_seconds']}s ===", flush=True)
    return receipt


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="F4: Full-Weight BF16 ExactRLVR + THM-H10 Keyed SR + Converged Contact Opt Split")
    p.add_argument("--smoke", action="store_true", help="Fast $0 CPU smoke test on tiny BF16 Qwen2")
    p.add_argument("--cpu-smoke", action="store_true", help="Alias for --smoke")
    p.add_argument("--part", choices=("part_a", "part_b_h10", "part_c_opt", "all"), default="all")
    p.add_argument("--arms", nargs="*", default=None, help="Optional arm name filter")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--model", type=str, default="Qwen/Qwen2.5-1.5B-Instruct")
    p.add_argument("--steps-a", type=int, default=0, help="Override Part A rollout rounds (default 32)")
    p.add_argument("--steps-b", type=int, default=0, help="Override Part B rollout rounds (default 24)")
    p.add_argument("--steps-c", type=int, default=0, help="Override Part C(ii) steps (default 40)")
    p.add_argument("--lr-a", type=float, default=0.0)
    p.add_argument("--lr-b", type=float, default=0.0)
    p.add_argument("--lr-c", type=float, default=0.0)
    p.add_argument("--beta-lp", type=float, default=0.05)
    p.add_argument("--beta-kl", type=float, default=0.08)
    p.add_argument("--n-eval", type=int, default=0)
    p.add_argument("--microbatch-size", type=int, default=8)
    p.add_argument("--out-dir", type=Path, default=Path(__file__).resolve().parents[1] / "results" / "tier2_flagships")
    p.add_argument("--out-name", type=str, default="f4_exactrlvr_and_h10.json")
    return p


if __name__ == "__main__":
    run_f4_experiment(build_arg_parser().parse_args())
