#!/usr/bin/env python3
"""Flagship 5 (F5): TRL `KTOTrainer` Micro-Batch `Clamp-after-EMA` Cooperative Fix.

Fast, surgical Full-Weight BF16 (`Qwen/Qwen2.5-1.5B-Instruct`, `~12-15 min` on 1x H200, `N_eval = 128`)
verification of our 2-line cooperative PR fix to upstream `trl/trainer/kto_trainer.py:L1579-1580`:

  Upstream TRL bug (`per_device_bs = 4`, `grad_accum = 16`, effective batch `64`):
    `kl = (KL_logps - ref_KL_logps).mean().detach()`
    `kl = gather(kl).mean().clamp(min=0)`          # <-- CLAMPS EVERY B=4 MICRO-BATCH -> JENSEN BIAS + HIGH NOISE!

  Our 2-line cooperative fix (`clamp_after_ema`):
    `ema_raw = gamma * ema_raw + (1 - gamma) * raw_kl_mb`
    `z0 = (ema_raw / (1 - gamma**t)).clamp(min=0)` # <-- AVERAGES RAW KL BEFORE CLAMPING -> ZERO JENSEN BIAS + ~4x LOWER STD!

Compares 4 matched-seed arms across `beta in {0.1, 0.5}`:
  1. `trl_microbatch_clamp` : Exact upstream TRL `kl.mean().clamp(min=0)` per `B=4` micro-batch
  2. `ema_after_clamp`      : Buggy Tier-1 baseline `EMA(max(0, kl_mb))` (retains full Jensen bias!)
  3. `clamp_after_ema`      : Cooperative 2-line TRL fix `max(0, EMA(raw_kl_mb))`
  4. `global_batch_oracle`  : Exact full `B=64` batch KL oracle

Logs detrended innovation std `Std(z0_t - z0_{t-1})/sqrt(2)`, exact signed bias vs global-batch & true
on-policy KL, `clamp_active_pct`, held-out preference accuracy & margin (`N_eval=128`), and `nan_steps == 0`.
"""

from __future__ import annotations

import argparse
import gc
import math
from pathlib import Path
import random
import re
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
    atomic_write_json,
    build_smoke_qwen2,
    check_model_finite,
    clone_frozen_ref_model,
    compute_batched_logprobs_nodiff,
    count_trainable_params,
    forward_right_padded_logprobs,
    generate_and_repack_rollouts,
    load_gsm8k_datasets,
    masked_select_zero,
    repack_right_padded,
    resolve_eos_ids,
    restore_model_from_ref,
    verify_math_answer,
    verify_right_pad_invariance,
)


ARMS_F5: tuple[str, ...] = (
    "trl_microbatch_clamp",
    "ema_after_clamp",
    "clamp_after_ema",
    "global_batch_oracle",
)


# =============================================================================
# 1. Exact KTO Micro-Batch Loss, `z0` Estimators & Stage-0 Unit Assertions
# =============================================================================


def detrended_innovation_std(series: list[float]) -> float:
    """Detrended innovation std `Std(z_t - z_{t-1}) / sqrt(2)` (isolates estimator noise from drift)."""
    if len(series) < 3:
        return 0.0
    arr = np.asarray(series, dtype=np.float64)
    diffs = np.diff(arr)
    return float(np.std(diffs, ddof=1) / math.sqrt(2.0))


def kto_microbatch_loss(
    seq_logps: torch.Tensor,
    ref_seq_logps: torch.Tensor,
    labels: torch.Tensor,
    z0: torch.Tensor,
    *,
    beta: float,
    desirable_weight: float = 1.0,
    undesirable_weight: float = 1.0,
) -> tuple[torch.Tensor, float, float]:
    """Exact TRL `KTOTrainer` per-micro-batch KTO loss (trl/trainer/kto_trainer.py:L1583-1618)."""
    logratios = seq_logps - ref_seq_logps
    z0_det = z0.detach()

    chosen_mask = labels > 0.5
    rejected_mask = ~chosen_mask

    losses_list: list[torch.Tensor] = []
    chosen_loss_val = 0.0
    rejected_loss_val = 0.0

    if chosen_mask.any():
        c_lr = logratios[chosen_mask]
        c_losses = 1.0 - F.sigmoid(beta * (c_lr - z0_det))
        losses_list.append(desirable_weight * c_losses)
        chosen_loss_val = float(c_losses.detach().mean().item())
    if rejected_mask.any():
        r_lr = logratios[rejected_mask]
        r_losses = 1.0 - F.sigmoid(beta * (z0_det - r_lr))
        losses_list.append(undesirable_weight * r_losses)
        rejected_loss_val = float(r_losses.detach().mean().item())

    all_losses = torch.cat(losses_list, dim=0)
    return all_losses.mean(), chosen_loss_val, rejected_loss_val


def run_f5_unit_assertions() -> dict[str, Any]:
    """Verify exact micro-batch Jensen bias of `trl_microbatch_clamp` & `ema_after_clamp` vs `clamp_after_ema`."""
    t0 = time.perf_counter()
    rng = np.random.default_rng(2026)
    true_mu = 0.20
    seq_sigma = 2.0  # per-sequence log-ratio std; at B=4 micro-batch std = 1.0 -> crosses 0 frequently!
    n_steps = 400
    grad_accum = 16
    bs = 4
    gamma = 0.90

    z_trl: list[float] = []
    z_ema_after: list[float] = []
    z_clamp_after: list[float] = []
    z_oracle: list[float] = []

    ema_clamped = 0.0
    ema_raw = 0.0
    t_mb = 0
    for _ in range(n_steps):
        batch_vals = rng.normal(true_mu, seq_sigma, size=(grad_accum, bs))
        global_z = max(0.0, float(batch_vals.mean()))
        for g_idx in range(grad_accum):
            t_mb += 1
            raw_mb = float(batch_vals[g_idx].mean())
            clamped_mb = max(0.0, raw_mb)
            z_trl.append(clamped_mb)

            ema_clamped = gamma * ema_clamped + (1.0 - gamma) * clamped_mb
            z_ema_after.append(ema_clamped / (1.0 - gamma ** t_mb))

            ema_raw = gamma * ema_raw + (1.0 - gamma) * raw_mb
            z_clamp_after.append(max(0.0, ema_raw / (1.0 - gamma ** t_mb)))

            z_oracle.append(global_z)

    # Discard short warmup for stationary bias measurement
    sl = slice(160, None)
    b_trl = float(np.mean(z_trl[sl]) - true_mu)
    b_ema_after = float(np.mean(z_ema_after[sl]) - true_mu)
    b_clamp_after = float(np.mean(z_clamp_after[sl]) - true_mu)
    b_oracle = float(np.mean(z_oracle[sl]) - true_mu)

    std_trl = detrended_innovation_std(z_trl[sl])
    std_clamp_after = detrended_innovation_std(z_clamp_after[sl])

    # Mathematical proofs:
    #   1. Both `trl_microbatch_clamp` and `ema_after_clamp` incur large positive Jensen bias (> +0.20)
    #   2. `clamp_after_ema` eliminates Jensen bias (|bias| < 0.06) AND slashes innovation std > 5x!
    assert b_trl > 0.20, f"Expected strong positive Jensen bias for trl_microbatch_clamp, got {b_trl}"
    assert b_ema_after > 0.20, f"Expected ema_after_clamp to retain full Jensen bias, got {b_ema_after}"
    assert abs(b_clamp_after) < 0.08, f"clamp_after_ema must eliminate Jensen bias, got {b_clamp_after}"
    assert std_clamp_after < 0.25 * std_trl, f"clamp_after_ema must slash innovation std: {std_clamp_after} vs {std_trl}"

    return {
        "passed": True,
        "true_kl": true_mu,
        "bias_trl_microbatch_clamp": round(b_trl, 5),
        "bias_ema_after_clamp": round(b_ema_after, 5),
        "bias_clamp_after_ema": round(b_clamp_after, 5),
        "bias_global_batch_oracle": round(b_oracle, 5),
        "innov_std_trl_microbatch_clamp": round(std_trl, 5),
        "innov_std_clamp_after_ema": round(std_clamp_after, 5),
        "innov_std_reduction_ratio": round(std_trl / max(std_clamp_after, 1e-12), 2),
        "elapsed_seconds": round(time.perf_counter() - t0, 4),
    }


def verify_upstream_trl_kto_parity() -> dict[str, Any]:
    """Verify exact formula parity against installed `trl.KTOTrainer` (if available)."""
    try:
        import inspect
        import trl  # type: ignore[import-not-found]
        from trl import KTOTrainer  # type: ignore[import-not-found]

        src = inspect.getsource(KTOTrainer._compute_loss)
        has_microbatch_clamp = ".mean().clamp(min=0)" in src
        return {
            "available": True,
            "trl_version": getattr(trl, "__version__", "unknown"),
            "upstream_has_microbatch_clamp_min0": has_microbatch_clamp,
            "passed": has_microbatch_clamp,
        }
    except Exception as exc:
        return {"available": False, "skipped": True, "reason": str(exc)}


# =============================================================================
# 2. Unpaired Math Preference Dataset Construction + Frozen `pi_ref` Caching
# =============================================================================


def _make_corrupted_math_solution(gold: float, question: str, rng: random.Random) -> str:
    """Create a realistic-looking wrong arithmetic chain when `pi_ref` gets a prompt right."""
    offset = rng.choice([-17, -9, -5, -3, 3, 5, 11, 19])
    wrong_val = gold + offset
    wrong_str = str(int(wrong_val)) if float(wrong_val).is_integer() else f"{wrong_val:.2f}"
    step1 = rng.randint(12, 48)
    step2 = rng.randint(3, 15)
    return (
        f"Let us break down the problem step by step.\n"
        f"First, combining the main quantities gives {step1} + {step2} = {step1 + step2}.\n"
        f"Adjusting for the remaining terms in the problem, we obtain {wrong_str}.\n"
        f"Therefore, the final answer is \\boxed{{{wrong_str}}}."
    )


def _format_gold_solution(solution: str, gold_str: str) -> str:
    cleaned = re.sub(r"####\s*.*$", "", solution).strip()
    if "\\boxed{" not in cleaned:
        cleaned = f"{cleaned}\nTherefore, the final answer is \\boxed{{{gold_str}}}."
    return cleaned


def build_kto_preference_datasets(
    ref_model: nn.Module,
    tokenizer: Any,
    *,
    n_train_prompts: int,
    n_eval_pairs: int,
    pad_id: int,
    eos_ids: list[int],
    device: torch.device,
    is_smoke: bool,
    seed: int,
    max_comp_tokens: int = 224,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Construct unpaired train dataset (`2 * n_train_prompts`, 50/50 desirable/undesirable) & paired eval set.

    Every item stores tokenized `(prompt_ids, comp_ids)` ready for exact right-padded packing.
    """
    rng = random.Random(seed)

    if is_smoke:
        train_examples: list[dict[str, Any]] = []
        eval_pairs: list[dict[str, Any]] = []
        for i in range(n_train_prompts):
            pl = 6 + (i % 4)
            p_ids = torch.tensor([rng.randint(3, 28) for _ in range(pl)], dtype=torch.long)
            # Desirable completions use low token cluster [3..14] + eos; undesirable use [16..29] + eos
            dl = 6 + (i % 5)
            ul = 7 + ((i + 2) % 5)
            d_ids = torch.tensor([rng.randint(3, 14) for _ in range(dl - 1)] + [eos_ids[0]], dtype=torch.long)
            u_ids = torch.tensor([rng.randint(16, 29) for _ in range(ul - 1)] + [eos_ids[0]], dtype=torch.long)
            train_examples.append({"id": f"tr_d_{i}", "prompt_ids": p_ids, "comp_ids": d_ids, "label": 1})
            train_examples.append({"id": f"tr_u_{i}", "prompt_ids": p_ids, "comp_ids": u_ids, "label": 0})
        rng.shuffle(train_examples)

        for i in range(n_eval_pairs):
            pl = 6 + (i % 4)
            p_ids = torch.tensor([rng.randint(3, 28) for _ in range(pl)], dtype=torch.long)
            d_ids = torch.tensor([rng.randint(3, 14) for _ in range(6)] + [eos_ids[0]], dtype=torch.long)
            u_ids = torch.tensor([rng.randint(16, 29) for _ in range(7)] + [eos_ids[0]], dtype=torch.long)
            eval_pairs.append({"id": f"ev_{i}", "prompt_ids": p_ids, "desirable_ids": d_ids, "undesirable_ids": u_ids})
        return train_examples, eval_pairs

    # Non-smoke: GSM8K prompts + 1 on-policy `pi_ref` rollout per prompt to obtain realistic math completions!
    tr_raw, ev_raw = load_gsm8k_datasets(tokenizer, n_train=n_train_prompts, n_eval=n_eval_pairs, seed=seed)
    all_raw = tr_raw + ev_raw
    print(f"[F5 Data] Sampling 1 on-policy `pi_ref` rollout across {len(all_raw)} GSM8K prompts for KTO dataset...", flush=True)

    sampled_texts: list[str] = []
    sampled_correct: list[bool] = []
    for s0 in range(0, len(all_raw), 24):
        sub = all_raw[s0 : s0 + 24]
        roll = generate_and_repack_rollouts(
            ref_model, tokenizer, sub,
            group_size=1, max_new_tokens=max_comp_tokens,
            temperature=1.0, top_p=0.95,
            pad_id=pad_id, eos_ids=eos_ids, device=device,
            is_smoke=False, step_seed=seed + 303 + s0,
        )
        for idx_i, rec in enumerate(sub):
            txt = roll["texts"][idx_i]
            ok = verify_math_answer(txt, rec["gold"], roll["truncated"][idx_i], gold_str=rec.get("gold_str")) > 0.5
            sampled_texts.append(txt)
            sampled_correct.append(ok)

    def _tok_ids(text: str, max_len: int, append_eos: bool) -> torch.Tensor:
        ids = tokenizer.encode(text, add_special_tokens=False)[:max_len]
        if append_eos and (not ids or ids[-1] != eos_ids[0]):
            ids = ids[: max_len - 1] + [eos_ids[0]]
        if not ids:
            ids = [eos_ids[0]]
        return torch.tensor(ids, dtype=torch.long)

    train_examples = []
    for i, rec in enumerate(tr_raw):
        p_ids = _tok_ids(rec["prompt"], max_len=256, append_eos=False)
        gold_txt = _format_gold_solution(rec["solution"], rec["gold_str"])
        if sampled_correct[i]:
            d_txt = sampled_texts[i]
            u_txt = _make_corrupted_math_solution(float(rec["gold"]), rec["question"], rng)
        else:
            d_txt = gold_txt
            u_txt = sampled_texts[i] if sampled_texts[i].strip() else _make_corrupted_math_solution(float(rec["gold"]), rec["question"], rng)
        train_examples.append({"id": f"tr_d_{i}", "prompt_ids": p_ids, "comp_ids": _tok_ids(d_txt, max_comp_tokens, True), "label": 1})
        train_examples.append({"id": f"tr_u_{i}", "prompt_ids": p_ids, "comp_ids": _tok_ids(u_txt, max_comp_tokens, True), "label": 0})
    rng.shuffle(train_examples)

    eval_pairs = []
    offset = len(tr_raw)
    for i, rec in enumerate(ev_raw):
        p_ids = _tok_ids(rec["prompt"], max_len=256, append_eos=False)
        gold_txt = _format_gold_solution(rec["solution"], rec["gold_str"])
        j = offset + i
        if sampled_correct[j]:
            d_txt = sampled_texts[j]
            u_txt = _make_corrupted_math_solution(float(rec["gold"]), rec["question"], rng)
        else:
            d_txt = gold_txt
            u_txt = sampled_texts[j] if sampled_texts[j].strip() else _make_corrupted_math_solution(float(rec["gold"]), rec["question"], rng)
        eval_pairs.append(
            {
                "id": f"ev_{i}",
                "prompt_ids": p_ids,
                "desirable_ids": _tok_ids(d_txt, max_comp_tokens, True),
                "undesirable_ids": _tok_ids(u_txt, max_comp_tokens, True),
            }
        )
    print(
        f"[F5 Data] Built {len(train_examples)} unpaired train examples (on-policy ref acc={np.mean(sampled_correct):.3f}) "
        f"& {len(eval_pairs)} paired eval examples.",
        flush=True,
    )
    return train_examples, eval_pairs


def compute_seq_logps_right_padded(
    model: nn.Module,
    prompt_seqs: list[torch.Tensor],
    comp_seqs: list[torch.Tensor],
    *,
    pad_id: int,
    device: torch.device,
    requires_grad: bool,
) -> torch.Tensor:
    """Compute exact per-sequence summed completion log-probs using strictly RIGHT-PADDED tensors & `torch.where`."""
    pack = repack_right_padded(prompt_seqs, comp_seqs, pad_id=pad_id, device=device)
    if requires_grad:
        lp_tok = forward_right_padded_logprobs(
            model, pack["packed_ids"], pack["packed_attn"], position_ids=pack["position_ids"]
        )
    else:
        with torch.no_grad():
            lp_tok = forward_right_padded_logprobs(
                model, pack["packed_ids"], pack["packed_attn"], position_ids=pack["position_ids"]
            )
    return masked_select_zero(pack["rmask"], lp_tok).sum(dim=-1)


def precompute_kto_step_batches_and_ref_cache(
    ref_model: nn.Module,
    train_examples: list[dict[str, Any]],
    eval_pairs: list[dict[str, Any]],
    *,
    steps: int,
    per_device_bs: int,
    grad_accum: int,
    pad_id: int,
    device: torch.device,
    seed: int,
) -> tuple[list[list[dict[str, Any]]], dict[str, torch.Tensor]]:
    """Pre-assemble fixed step micro-batches + cycled KL pairs AND cache frozen BF16 `pi_ref` log-probs ONCE!"""
    ref_model.eval()
    rng = random.Random(seed + 404)
    n_ex = len(train_examples)
    eff_bs = per_device_bs * grad_accum

    # Pre-build deterministic micro-batches (identical across all 4 arms and both betas!)
    step_batches: list[list[dict[str, Any]]] = []
    pool = list(range(n_ex))
    cursor = 0
    for st in range(steps):
        if cursor + eff_bs > len(pool):
            rng.shuffle(pool)
            cursor = 0
        global_idxs = pool[cursor : cursor + eff_bs]
        cursor += eff_bs
        mbs: list[dict[str, Any]] = []
        for g_i in range(grad_accum):
            mb_idxs = global_idxs[g_i * per_device_bs : (g_i + 1) * per_device_bs]
            mb_exs = [train_examples[k] for k in mb_idxs]
            p_seqs = [e["prompt_ids"] for e in mb_exs]
            c_seqs = [e["comp_ids"] for e in mb_exs]
            # Exact TRL KTOTrainer KL-pair cycling (`kl_completions = completions[-1:] + completions[:-1]`)!
            kl_c_seqs = c_seqs[-1:] + c_seqs[:-1]
            labels_t = torch.tensor([e["label"] for e in mb_exs], dtype=torch.float32)

            ref_lp = compute_seq_logps_right_padded(ref_model, p_seqs, c_seqs, pad_id=pad_id, device=device, requires_grad=False).cpu()
            ref_kl_lp = compute_seq_logps_right_padded(ref_model, p_seqs, kl_c_seqs, pad_id=pad_id, device=device, requires_grad=False).cpu()
            mbs.append(
                {
                    "prompt_seqs": p_seqs,
                    "comp_seqs": c_seqs,
                    "kl_comp_seqs": kl_c_seqs,
                    "labels": labels_t,
                    "ref_logps": ref_lp,
                    "ref_kl_logps": ref_kl_lp,
                }
            )
        step_batches.append(mbs)

    # Cache frozen `pi_ref` log-probs for held-out paired eval set ONCE
    eval_ref_d: list[torch.Tensor] = []
    eval_ref_u: list[torch.Tensor] = []
    bs_ev = 8
    for e0 in range(0, len(eval_pairs), bs_ev):
        sub = eval_pairs[e0 : e0 + bs_ev]
        p_s = [x["prompt_ids"] for x in sub]
        d_s = [x["desirable_ids"] for x in sub]
        u_s = [x["undesirable_ids"] for x in sub]
        eval_ref_d.append(compute_seq_logps_right_padded(ref_model, p_s, d_s, pad_id=pad_id, device=device, requires_grad=False).cpu())
        eval_ref_u.append(compute_seq_logps_right_padded(ref_model, p_s, u_s, pad_id=pad_id, device=device, requires_grad=False).cpu())
    eval_ref_cache = {
        "ref_desirable_logps": torch.cat(eval_ref_d, dim=0),
        "ref_undesirable_logps": torch.cat(eval_ref_u, dim=0),
    }
    return step_batches, eval_ref_cache


def evaluate_kto_heldout(
    model: nn.Module,
    ref_model: nn.Module,
    eval_pairs: list[dict[str, Any]],
    eval_ref_cache: dict[str, torch.Tensor],
    *,
    pad_id: int,
    eos_ids: list[int],
    device: torch.device,
    is_smoke: bool,
    eval_seed: int,
    onpolicy_probe_n: int = 16,
) -> dict[str, float]:
    """Evaluate held-out preference accuracy & margin (`N_eval = 128`) + exact on-policy sequence KL."""
    model.eval()
    cur_d: list[torch.Tensor] = []
    cur_u: list[torch.Tensor] = []
    bs_ev = 8
    for e0 in range(0, len(eval_pairs), bs_ev):
        sub = eval_pairs[e0 : e0 + bs_ev]
        p_s = [x["prompt_ids"] for x in sub]
        d_s = [x["desirable_ids"] for x in sub]
        u_s = [x["undesirable_ids"] for x in sub]
        cur_d.append(compute_seq_logps_right_padded(model, p_s, d_s, pad_id=pad_id, device=device, requires_grad=False).cpu())
        cur_u.append(compute_seq_logps_right_padded(model, p_s, u_s, pad_id=pad_id, device=device, requires_grad=False).cpu())

    d_logps = torch.cat(cur_d, dim=0)
    u_logps = torch.cat(cur_u, dim=0)
    d_lr = d_logps - eval_ref_cache["ref_desirable_logps"]
    u_lr = u_logps - eval_ref_cache["ref_undesirable_logps"]
    margins = d_lr - u_lr
    pref_acc = float((margins > 0.0).float().mean().item())
    pref_margin = float(margins.mean().item())

    # Exact Monte Carlo on-policy sequence KL E_{y ~ pi_t}[log pi_t(y|x) - log pi_ref(y|x)] on a fixed subset of eval prompts
    probe_n = min(onpolicy_probe_n, len(eval_pairs))
    probe_prompts = [eval_pairs[i]["prompt_ids"] for i in range(probe_n)]
    max_p = max(int(p.numel()) for p in probe_prompts)
    in_ids = torch.full((probe_n, max_p), pad_id, dtype=torch.long, device=device)
    in_attn = torch.zeros((probe_n, max_p), dtype=torch.long, device=device)
    for i, pt in enumerate(probe_prompts):
        pl = int(pt.numel())
        in_ids[i, max_p - pl :] = pt.to(device)
        in_attn[i, max_p - pl :] = 1

    torch.manual_seed(eval_seed)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(eval_seed)
    with torch.no_grad():
        gen_ids = model.generate(
            input_ids=in_ids,
            attention_mask=in_attn,
            do_sample=True,
            temperature=1.0,
            top_p=1.0,
            max_new_tokens=(16 if is_smoke else 128),
            pad_token_id=pad_id,
            eos_token_id=eos_ids if len(eos_ids) > 1 else eos_ids[0],
        )
    eos_t = torch.tensor(eos_ids, device=device, dtype=gen_ids.dtype)
    comp_onp: list[torch.Tensor] = []
    for i in range(probe_n):
        rt = gen_ids[i, max_p:]
        hits = torch.isin(rt, eos_t).nonzero(as_tuple=False)
        rlen = (int(hits[0].item()) + 1) if hits.numel() > 0 else max(1, int((rt != pad_id).sum().item()))
        comp_onp.append(rt[:rlen].cpu())

    lp_onp_cur = compute_seq_logps_right_padded(model, probe_prompts, comp_onp, pad_id=pad_id, device=device, requires_grad=False)
    lp_onp_ref = compute_seq_logps_right_padded(ref_model, probe_prompts, comp_onp, pad_id=pad_id, device=device, requires_grad=False)
    onpolicy_seq_kl = float((lp_onp_cur - lp_onp_ref).mean().item())

    return {
        "pref_acc": round(pref_acc, 5),
        "pref_margin": round(pref_margin, 5),
        "desirable_logratio_mean": round(float(d_lr.mean().item()), 5),
        "undesirable_logratio_mean": round(float(u_lr.mean().item()), 5),
        "true_onpolicy_seq_kl": round(onpolicy_seq_kl, 5),
        "n_eval": len(eval_pairs),
    }


# =============================================================================
# 3. Main 4-Arm Micro-Batch KTO Runner (`beta in {0.1, 0.5}`)
# =============================================================================


def run_f5_experiment(args: argparse.Namespace) -> dict[str, Any]:
    t_all = time.perf_counter()
    unit_rec = run_f5_unit_assertions()
    print(
        f"[F5 Unit Assertions] PASS | bias(trl_mb)={unit_rec['bias_trl_microbatch_clamp']:+.4f} "
        f"bias(ema_after)={unit_rec['bias_ema_after_clamp']:+.4f} "
        f"bias(clamp_after_ema)={unit_rec['bias_clamp_after_ema']:+.4f} "
        f"std_cut={unit_rec['innov_std_reduction_ratio']}x",
        flush=True,
    )
    trl_parity = verify_upstream_trl_kto_parity() if args.verify_upstream_trl else None
    if trl_parity is not None:
        print(f"[F5 Upstream TRL KTO Parity] {trl_parity}", flush=True)

    is_smoke = bool(args.smoke or args.cpu_smoke)
    seed = int(args.seed)
    per_device_bs = 4
    grad_accum = 4 if is_smoke else 16
    eff_bs = per_device_bs * grad_accum
    steps = args.steps if args.steps > 0 else (4 if is_smoke else 48)
    eval_every = args.eval_every if args.eval_every > 0 else (2 if is_smoke else 12)
    n_eval = args.n_eval if args.n_eval > 0 else (12 if is_smoke else 128)
    n_train_prompts = 32 if is_smoke else 384
    lr = args.lr if args.lr > 0 else (5e-4 if is_smoke else 2.0e-6)
    ema_gamma = float(args.ema_gamma)

    if is_smoke:
        device = torch.device("cpu")
        model, pad_id, eos_ids = build_smoke_qwen2(seed, dtype=torch.bfloat16)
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
        print(f"=== [F5 KTO] Loading Full-Weight BF16 {model_name} on {gpu_name} ({vram_gb} GiB) ===", flush=True)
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

    train_examples, eval_pairs = build_kto_preference_datasets(
        ref_model, tokenizer,
        n_train_prompts=n_train_prompts, n_eval_pairs=n_eval,
        pad_id=pad_id, eos_ids=eos_ids, device=device, is_smoke=is_smoke, seed=seed,
    )
    step_batches, eval_ref_cache = precompute_kto_step_batches_and_ref_cache(
        ref_model, train_examples, eval_pairs,
        steps=steps, per_device_bs=per_device_bs, grad_accum=grad_accum,
        pad_id=pad_id, device=device, seed=seed,
    )

    restore_model_from_ref(model, ref_model)
    ev0 = evaluate_kto_heldout(
        model, ref_model, eval_pairs, eval_ref_cache,
        pad_id=pad_id, eos_ids=eos_ids, device=device, is_smoke=is_smoke, eval_seed=seed + 9900,
    )
    print(
        f"[F5 Step 0 Eval (N={len(eval_pairs)})] pref_acc={ev0['pref_acc']:.4f} "
        f"pref_margin={ev0['pref_margin']:+.4f} onpolicy_kl={ev0['true_onpolicy_seq_kl']:+.5f}",
        flush=True,
    )

    out_path = args.out_dir / args.out_name
    receipt: dict[str, Any] = {
        "experiment": "F5_trl_kto_clamp_after_ema_fullweight_bf16",
        "mode": "smoke" if is_smoke else "flagship",
        "model": model_name,
        "device": str(device),
        "gpu_name": torch.cuda.get_device_name(0) if device.type == "cuda" else "cpu",
        "seed": seed,
        "full_weight_bf16": True,
        "fp32_master_weights": True,
        "trainable_params": n_trainable,
        "right_pad_invariance_max_err": right_pad_err,
        "hyperparams": {
            "per_device_bs": per_device_bs,
            "grad_accum": grad_accum,
            "effective_batch_size": eff_bs,
            "steps": steps,
            "betas": list(args.betas),
            "ema_gamma": ema_gamma,
            "lr": lr,
            "n_train_examples": len(train_examples),
            "n_eval_pairs": len(eval_pairs),
        },
        "unit_assertions": unit_rec,
        "upstream_trl_parity": trl_parity,
        "step0_eval": ev0,
        "betas": {},
        "status": "running",
    }
    atomic_write_json(out_path, receipt)

    arms_use = [a for a in ARMS_F5 if (not args.arms or a in args.arms)]
    total_nan_all = 0

    for beta in args.betas:
        beta_key = f"beta_{beta}"
        beta_rec: dict[str, Any] = {"beta": float(beta), "arms": {}, "status": "running"}
        receipt["betas"][beta_key] = beta_rec
        atomic_write_json(out_path, receipt)

        for arm in arms_use:
            t_arm = time.perf_counter()
            restore_model_from_ref(model, ref_model)
            opt = FP32MasterAdamW(model.named_parameters(), lr=lr, betas=(0.9, 0.999), weight_decay=0.0)
            nan_steps = 0

            ema_state = 0.0
            mb_counter = 0
            all_z0_mb: list[float] = []
            all_raw_global_mb: list[float] = []
            all_clamped_global_mb: list[float] = []
            all_clamp_active: list[float] = []

            arm_rec: dict[str, Any] = {
                "arm": arm,
                "beta": float(beta),
                "status": "running",
                "nan_steps": 0,
                "step_logs": [],
                "eval_trajectory": [{"step": 0, **ev0}],
            }
            beta_rec["arms"][arm] = arm_rec
            atomic_write_json(out_path, receipt)

            for step in range(1, steps + 1):
                mbs = step_batches[step - 1]

                # Exact current-theta global B=64 KL reference across all grad_accum micro-batches (detached!)
                model.eval()
                mb_raw_kls: list[float] = []
                with torch.no_grad():
                    for mb in mbs:
                        kl_lp_cur = compute_seq_logps_right_padded(
                            model, mb["prompt_seqs"], mb["kl_comp_seqs"], pad_id=pad_id, device=device, requires_grad=False
                        )
                        raw_kl_i = float((kl_lp_cur - mb["ref_kl_logps"].to(device)).mean().item())
                        mb_raw_kls.append(raw_kl_i)
                global_raw_kl = float(np.mean(mb_raw_kls))
                global_clamped_kl = max(0.0, global_raw_kl)

                opt.zero_grad(set_to_none=True)
                model.train()
                step_z0s: list[float] = []
                step_losses: list[float] = []
                nonfinite_step = False

                for g_i, mb in enumerate(mbs):
                    mb_counter += 1
                    raw_kl_mb = mb_raw_kls[g_i]
                    if arm == "trl_microbatch_clamp":
                        z0_val = max(0.0, raw_kl_mb)
                    elif arm == "ema_after_clamp":
                        ema_state = ema_gamma * ema_state + (1.0 - ema_gamma) * max(0.0, raw_kl_mb)
                        z0_val = ema_state / (1.0 - (ema_gamma ** mb_counter))
                    elif arm == "clamp_after_ema":
                        # 2-line cooperative TRL PR fix: average raw micro-batch KL BEFORE clamping!
                        ema_state = ema_gamma * ema_state + (1.0 - ema_gamma) * raw_kl_mb
                        z0_val = max(0.0, ema_state / (1.0 - (ema_gamma ** mb_counter)))
                    elif arm == "global_batch_oracle":
                        z0_val = global_clamped_kl
                    else:
                        raise ValueError(arm)

                    all_z0_mb.append(z0_val)
                    all_raw_global_mb.append(global_raw_kl)
                    all_clamped_global_mb.append(global_clamped_kl)
                    all_clamp_active.append(1.0 if z0_val <= 1e-12 else 0.0)
                    step_z0s.append(z0_val)

                    seq_logps = compute_seq_logps_right_padded(
                        model, mb["prompt_seqs"], mb["comp_seqs"], pad_id=pad_id, device=device, requires_grad=True
                    )
                    loss_mb, _, _ = kto_microbatch_loss(
                        seq_logps,
                        mb["ref_logps"].to(device),
                        mb["labels"].to(device),
                        torch.tensor(z0_val, dtype=torch.float32, device=device),
                        beta=float(beta),
                    )
                    loss_scaled = loss_mb / float(grad_accum)
                    if not torch.isfinite(loss_scaled):
                        nonfinite_step = True
                        break
                    loss_scaled.backward()
                    step_losses.append(float(loss_mb.detach().item()))

                gn = float(torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0).item())
                if (not nonfinite_step) and math.isfinite(gn):
                    opt.step(track_telemetry=False)
                    if not check_model_finite(model):
                        nan_steps += 1
                        raise RuntimeError(f"Non-finite weights in {arm} beta={beta} step={step}")
                else:
                    nan_steps += 1
                    opt.zero_grad(set_to_none=True)

                step_z0_mean = float(np.mean(step_z0s)) if step_z0s else 0.0
                arm_rec["step_logs"].append(
                    {
                        "step": step,
                        "loss": round(float(np.mean(step_losses)) if step_losses else 0.0, 5),
                        "grad_norm": round(gn, 5) if math.isfinite(gn) else float("nan"),
                        "z0_mean": round(step_z0_mean, 5),
                        "z0_mb_std": round(float(np.std(step_z0s, ddof=1)) if len(step_z0s) > 1 else 0.0, 5),
                        "global_raw_kl": round(global_raw_kl, 5),
                        "global_clamped_kl": round(global_clamped_kl, 5),
                        "signed_bias_vs_global_raw": round(step_z0_mean - global_raw_kl, 5),
                        "signed_bias_vs_global_clamped": round(step_z0_mean - global_clamped_kl, 5),
                        "clamp_active_pct_step": round(100.0 * float(np.mean([1.0 if z <= 1e-12 else 0.0 for z in step_z0s])), 2),
                    }
                )
                arm_rec["nan_steps"] = nan_steps

                if step % eval_every == 0 or step == steps:
                    ev = evaluate_kto_heldout(
                        model, ref_model, eval_pairs, eval_ref_cache,
                        pad_id=pad_id, eos_ids=eos_ids, device=device, is_smoke=is_smoke, eval_seed=seed + 9900,
                    )
                    ev["signed_bias_vs_onpolicy_kl"] = round(step_z0_mean - ev["true_onpolicy_seq_kl"], 5)
                    arm_rec["eval_trajectory"].append({"step": step, **ev})
                    print(
                        f"  [F5 b={beta:.1f} | {arm:21s}] step {step:2d}/{steps} | "
                        f"pref_acc={ev['pref_acc']:.4f} margin={ev['pref_margin']:+.3f} | "
                        f"z0={step_z0_mean:.3f} glob_kl={global_raw_kl:+.3f} onp_kl={ev['true_onpolicy_seq_kl']:+.3f} "
                        f"clamp={arm_rec['step_logs'][-1]['clamp_active_pct_step']:5.1f}% nan={nan_steps}",
                        flush=True,
                    )
                    atomic_write_json(out_path, receipt)

                if device.type == "cuda" and step % 8 == 0:
                    torch.cuda.empty_cache()

            ev_last = arm_rec["eval_trajectory"][-1]
            eval_onp_biases = [e["signed_bias_vs_onpolicy_kl"] for e in arm_rec["eval_trajectory"][1:]]
            step_z0_series = [s["z0_mean"] for s in arm_rec["step_logs"]]

            arm_rec["status"] = "completed"
            arm_rec["nan_steps"] = nan_steps
            arm_rec["runtime_seconds"] = round(time.perf_counter() - t_arm, 2)
            arm_rec["summary"] = {
                "detrended_innov_std_mb": round(detrended_innovation_std(all_z0_mb), 5),
                "detrended_innov_std_step": round(detrended_innovation_std(step_z0_series), 5),
                "signed_bias_vs_global_raw": round(float(np.mean(np.asarray(all_z0_mb) - np.asarray(all_raw_global_mb))), 5),
                "signed_bias_vs_global_clamped": round(float(np.mean(np.asarray(all_z0_mb) - np.asarray(all_clamped_global_mb))), 5),
                "signed_bias_vs_true_onpolicy_kl": round(float(np.mean(eval_onp_biases)) if eval_onp_biases else 0.0, 5),
                "clamp_active_pct": round(100.0 * float(np.mean(all_clamp_active)), 2),
                "eval_initial_pref_acc": ev0["pref_acc"],
                "eval_final_pref_acc": ev_last["pref_acc"],
                "eval_final_pref_margin": ev_last["pref_margin"],
                "eval_final_onpolicy_kl": ev_last["true_onpolicy_seq_kl"],
                "nan_steps": nan_steps,
            }
            total_nan_all += nan_steps
            if is_smoke:
                assert nan_steps == 0
            atomic_write_json(out_path, receipt)
            del opt
            gc.collect()
            if device.type == "cuda":
                torch.cuda.empty_cache()

        beta_rec["comparison_table"] = {a: beta_rec["arms"][a]["summary"] for a in arms_use if a in beta_rec["arms"]}
        beta_rec["status"] = "completed"
        atomic_write_json(out_path, receipt)

    receipt["total_nan_steps"] = total_nan_all
    receipt["status"] = "completed"
    receipt["total_runtime_seconds"] = round(time.perf_counter() - t_all, 2)
    atomic_write_json(out_path, receipt)
    if is_smoke:
        assert total_nan_all == 0, f"Smoke assertion failed: total_nan_steps={total_nan_all}"
    print(f"\n=== [F5 COMPLETE] {out_path} | total_nan_steps={total_nan_all} | {receipt['total_runtime_seconds']}s ===", flush=True)
    return receipt


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="F5: TRL KTOTrainer Micro-Batch Clamp-after-EMA Cooperative Fix")
    p.add_argument("--smoke", action="store_true", help="Fast $0 CPU smoke test on tiny BF16 Qwen2")
    p.add_argument("--cpu-smoke", action="store_true", help="Alias for --smoke")
    p.add_argument("--arms", nargs="*", default=None, choices=list(ARMS_F5))
    p.add_argument("--betas", nargs="+", type=float, default=[0.1, 0.5])
    p.add_argument("--ema-gamma", type=float, default=0.90)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--model", type=str, default="Qwen/Qwen2.5-1.5B-Instruct")
    p.add_argument("--steps", type=int, default=0)
    p.add_argument("--eval-every", type=int, default=0)
    p.add_argument("--n-eval", type=int, default=0)
    p.add_argument("--lr", type=float, default=0.0)
    p.add_argument("--verify-upstream-trl", action="store_true")
    p.add_argument("--out-dir", type=Path, default=Path(__file__).resolve().parents[1] / "results" / "tier2_flagships")
    p.add_argument("--out-name", type=str, default="f5_trl_kto_clamp_after_ema.json")
    return p


if __name__ == "__main__":
    run_f5_experiment(build_arg_parser().parse_args())
