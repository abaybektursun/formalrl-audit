#!/usr/bin/env python3
"""Wave C GPU Experiment G4-S1: Live Full-Weight BF16 Qwen2.5-1.5B Validation of
`GradedGRPOFrobenius` (`E1`, `V1_3`, `X2 Part A`) at BOTH `G = 8` and `G = 32`.

Validates the differential-geometric non-integrability & large-G scaling theorems
of `lean/ComparatorChallenges/GradedGRPOFrobenius/Challenge.lean` directly on full-weight
BF16 `Qwen/Qwen2.5-1.5B-Instruct` trained on a verifiable 5-tier (4+ levels) graded,
variable-length GSM8K + MATH (Levels 3-5) partial-credit rubric:
  - Tier 0 (`0.00`): wrong / no format / truncated (`>= L_max`)
  - Tier 1 (`0.25`): wrong, valid arithmetic / partial intermediate steps
  - Tier 2 (`0.50`): wrong exact, extracted final candidate answer within `<= 10%` relative
                     tolerance, exact sign flip, or exact `10^k` scaling error (no CoT scan)
  - Tier 3 (`0.75`): exact correct, verbose (`> concise_thresh`) or missing clean format/steps
  - Tier 4 (`1.00`): exact correct, clean `\\boxed{}` format, reasoning steps, concise (`<= concise_thresh`)

Zero-Confound Experimental Design:
  - Full-weight BF16 `Qwen/Qwen2.5-1.5B-Instruct` (`FP32MasterAdamW`, ZERO LoRA excuse!)
    + frozen BF16 reference model `pi_ref` (`beta_KL = 0.02`, constant-normalized exact KL).
  - Strict Benchmark Hygiene (ZERO training on `MATH-500:test`):
      * MATH train strictly from `DigitalLearningGmbH/MATH-lighteval` (`default`, `train`, Levels 3-5)
      * MATH eval strictly from `HuggingFaceH4/MATH-500` (`test`, Levels 3-5, stratified, verified 0 text overlap)
      * GSM8K train strictly from `openai/gsm8k:train`, eval strictly from `openai/gsm8k:test`.
  - Hopper cuDNN SDPA backward disabled/guarded + strict right-padded repacking
    (`repack_right_padded`, explicit `position_ids`, `torch.where` masking -> 0 NaNs).
  - Matched `b_prompts = 4` prompts/step (EXACT SAME 2 GSM8K + 2 MATH per step) across BOTH
    `G = 8` (1 micro-step of `4 prompts x 8 = 32` completions) AND `G = 32` (4 gradient-accumulated
    micro-steps of `1 prompt x 32 = 32` completions, loss divided by `4` -> identical peak VRAM!):
      1. `std_grpo_invL`       : std-normalized graded GRPO with per-sample `1/|o_i|`
                                 (Level-2 contact, non-decaying curl & Frobenius at `G = 32`)
      2. `batch_mean_len_loo`  : exclusive LOO advantages divided by empirical group-mean
                                 length `L_bar_G` (`X2 Part A` — non-decaying curl at `G = 32`)
      3. `std_grpo_const_len`  : std-normalized graded GRPO with constant `1/L_max`
                                 (`V1_3` — `O(1/G)` helicity decay, persistent Vandermonde curl)
      4. `exact_loo_const_len` : exclusive LOO + constant `1/L_max`
                                 (Dr. GRPO — Level-0 exact, `0.0000` curl at every `G`)
  - Step-0 Matched Scale Normalization on `n_pilot_prompts = 8` (2 full 4-prompt batches, disjoint
    from training prompts) at BOTH `G = 8` and `G = 32`, logging `alpha_clamp_bound_hit: bool`.
  - Dual Comparison & Dual Measurement (< 15s CPU `--smoke`):
      Part A: Online Full-Weight BF16 Training at BOTH `G = 8` and `G = 32` recording BOTH
              `equal_step` (matched steps & identical unique prompts) AND `matched_rollout_budget`
              (intermediate checkpoint `step = (steps * G_min) // G_max`, e.g., `step=4` at 16 steps
              = 512 completions or `step=3` at 12 steps = 384 completions) comparisons!
      Part B: Exact pullback of the 4-outcome simplex 1-form onto real `Qwen2.5-1.5B` `lm_head`
              6D LoRA subspace (FP64 autograd curl & Frobenius + FD verification) and Layer-27
              SwiGLU + `lm_head` optimizer-split check (`AdamW`, `RMSProp`, `Muon`) at `G = 8` vs `G = 32`.
  - Atomic incremental JSON save after every `(G, arm)` to
    `<out-dir>/g4_s1_graded_curl_llm_s{seed}.json`.
"""

from __future__ import annotations

import argparse
from collections import Counter
from dataclasses import dataclass
import gc
import hashlib
import math
import os
from pathlib import Path
import random
import re
import sys
import time
from types import SimpleNamespace
from typing import Any, Sequence

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

# Guard against PyTorch / cuDNN SDPA backward NaN on Hopper (H100/H200)
if torch.cuda.is_available() and hasattr(torch.backends.cuda, "enable_cudnn_sdp"):
    torch.backends.cuda.enable_cudnn_sdp(False)

SCRIPT_DIR = Path(__file__).resolve().parent
TIER2_DIR = SCRIPT_DIR.parent / "cooperative_empirical" / "tier2_flagships"
if str(TIER2_DIR) not in sys.path:
    sys.path.insert(0, str(TIER2_DIR))

from tier2_common import (  # noqa: E402
    FP32MasterAdamW,
    MuonHybrid,
    atomic_write_json,
    build_smoke_qwen2,
    check_model_finite,
    clone_frozen_ref_model,
    compute_batched_logprobs_nodiff,
    count_trainable_params,
    exclusive_loo_advantages_1d,
    extract_gsm8k_gold,
    extract_math_prediction,
    format_prompt_chat,
    forward_right_padded_logprobs,
    generate_and_repack_rollouts,
    masked_select_zero,
    normalize_latex_answer,
    parse_numeric_expr,
    resolve_eos_ids,
    restore_model_from_ref,
    schulman_k3_kl,
    verify_math_answer,
    verify_right_pad_invariance,
)

LOG_FACT = np.array([math.lgamma(k + 1) for k in range(129)], dtype=np.float64)


# =============================================================================
# 1. Exact 4-Arm Specification & Pure-PyTorch Smoke Qwen2 Fallback
# =============================================================================


@dataclass(frozen=True)
class ArmSpecG4S1:
    name: str
    adv_mode: str       # "std_eps" | "exclusive_loo"
    len_mode: str       # "per_sample_invL" | "batch_mean_len" | "const_lmax"
    geometry_class: str
    theorem_ref: str


ARMS_G4_S1: tuple[ArmSpecG4S1, ...] = (
    ArmSpecG4S1(
        "std_grpo_invL",
        "std_eps",
        "per_sample_invL",
        "Level-2 contact (non-decaying curl & Frobenius at G=32)",
        "E1",
    ),
    ArmSpecG4S1(
        "batch_mean_len_loo",
        "exclusive_loo",
        "batch_mean_len",
        "X2 Part A non-exact 1/L_bar_G (non-decaying curl at G=32)",
        "X2_Part_A",
    ),
    ArmSpecG4S1(
        "std_grpo_const_len",
        "std_eps",
        "const_lmax",
        "V1_3 Vandermonde curl (O(1/G) helicity decay, persistent curl)",
        "V1_3",
    ),
    ArmSpecG4S1(
        "exact_loo_const_len",
        "exclusive_loo",
        "const_lmax",
        "Level-0 exact Dr. GRPO (0.0000 curl at every G)",
        "Exact_Level0",
    ),
)
ARM_MAP_G4_S1: dict[str, ArmSpecG4S1] = {s.name: s for s in ARMS_G4_S1}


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
        self.embed_tokens = nn.Embedding(vocab_size, hidden_size)
        self.pos_embed = nn.Embedding(max_pos, hidden_size)
        self.layers = nn.ModuleList(
            [_SmokeQwen2Layer(hidden_size, intermediate_size, num_heads, num_kv_heads) for _ in range(num_hidden_layers)]
        )
        self.norm = _SmokeRMSNorm(hidden_size)


class TinySmokeQwen2ForCausalLM(nn.Module):
    """Pure-PyTorch Qwen2-compatible tiny causal LM fallback when `transformers` is absent in CPU venv."""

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
        # Mild scaling so initial logits are well-conditioned in BF16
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
        output_hidden_states: bool = False,
    ) -> SimpleNamespace:
        del use_cache
        bsz, seq_len = input_ids.shape
        device = input_ids.device
        if position_ids is None:
            if attention_mask is not None:
                position_ids = (attention_mask.long().cumsum(dim=-1) - 1).clamp(min=0)
            else:
                position_ids = torch.arange(seq_len, dtype=torch.long, device=device).unsqueeze(0).expand(bsz, -1)
        pos_clamped = position_ids.clamp(0, self.config.max_position_embeddings - 1)
        h = self.model.embed_tokens(input_ids) + 0.1 * self.model.pos_embed(pos_clamped)

        causal = torch.tril(torch.ones((seq_len, seq_len), dtype=torch.bool, device=device))
        if attention_mask is not None:
            key_ok = attention_mask[:, None, None, :].bool()
            diag = torch.eye(seq_len, dtype=torch.bool, device=device)[None, None, :, :]
            attn_allow = (causal[None, None, :, :] & key_ok) | diag
        else:
            attn_allow = causal[None, None, :, :].expand(bsz, 1, seq_len, seq_len)

        all_hs: list[torch.Tensor] = [h] if output_hidden_states else []
        for layer in self.model.layers:
            h = layer(h, attn_allow)
            if output_hidden_states:
                all_hs.append(h)
        h = self.model.norm(h)
        if output_hidden_states:
            all_hs[-1] = h
        logits = self.lm_head(h)
        return SimpleNamespace(logits=logits, hidden_states=tuple(all_hs) if output_hidden_states else None)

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


def build_smoke_qwen2_safe(seed: int, *, dtype: torch.dtype = torch.bfloat16) -> tuple[nn.Module, int, list[int], str]:
    """Use real HF `Qwen2ForCausalLM` when `transformers` is available, else pure-PyTorch fallback."""
    try:
        model, pad_id, eos_ids = build_smoke_qwen2(seed, dtype=dtype)
        return model, pad_id, eos_ids, "Qwen2ForCausalLM(smoke:HF,2L,H64,V32,BF16)"
    except ImportError:
        torch.manual_seed(seed)
        model = TinySmokeQwen2ForCausalLM(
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
        ).to(dtype=dtype)
        return model, 0, [2], "TinySmokeQwen2ForCausalLM(smoke:PyTorch,2L,H64,V32,BF16)"


# =============================================================================
# 2. Tracked Full-Weight BF16 AdamW (Exact Parameter Path-Length Ratio `PLR`)
# =============================================================================


class TrackedFP32MasterAdamW(FP32MasterAdamW):
    """`FP32MasterAdamW` with zero-overhead exact full-model step norm & PLR tracking."""

    def __init__(self, named_params: Sequence[tuple[str, nn.Parameter]], **kwargs: Any) -> None:
        super().__init__(named_params, **kwargs)
        self.cum_path_len_master = 0.0
        self.cum_path_len_bf16 = 0.0
        # Lightweight probe subset (`lm_head` + final block) for step-to-step direction cosine
        self._probe_indices: list[int] = []
        max_layer = -1
        for nm in self.names:
            m = re.search(r"layers\.(\d+)\.", nm)
            if m:
                max_layer = max(max_layer, int(m.group(1)))
        target_tag = f"layers.{max_layer}." if max_layer >= 0 else ""
        for idx, nm in enumerate(self.names):
            if "lm_head" in nm or (target_tag and target_tag in nm):
                self._probe_indices.append(idx)
        self._prev_probe_dw: dict[int, torch.Tensor] = {}

    @torch.no_grad()
    def step_tracked(self) -> dict[str, float]:
        self.step_count += 1
        bc1 = 1.0 - (self.beta1 ** self.step_count) if self.beta1 > 0.0 else 1.0
        bc2 = 1.0 - (self.beta2 ** self.step_count)
        step_size = self.lr / bc1
        inv_sqrt_bc2 = 1.0 / math.sqrt(bc2)

        step_sq_master = 0.0
        step_sq_bf16 = 0.0
        probe_dot = 0.0
        probe_cur_sq = 0.0
        probe_prev_sq = 0.0
        has_prev_probe = len(self._prev_probe_dw) > 0
        probe_set = set(self._probe_indices)

        for idx, (p, master, m, v) in enumerate(zip(self.params, self.masters, self.exp_avg, self.exp_avg_sq)):
            if p.grad is None:
                continue
            g = p.grad.detach().float()
            old_master_wd = 0.0
            if self.weight_decay != 0.0:
                old_master = master.clone()
                master.mul_(1.0 - self.lr * self.weight_decay)
            else:
                old_master = None
            if self.beta1 > 0.0:
                m.mul_(self.beta1).add_(g, alpha=1.0 - self.beta1)
                m_eff = m
            else:
                m_eff = g
            v.mul_(self.beta2).addcmul_(g, g, value=1.0 - self.beta2)
            denom = v.sqrt().mul_(inv_sqrt_bc2).add_(self.eps)
            intended_dw = (-step_size) * (m_eff / denom)

            old_bf16_f = p.data.detach().float()
            master.add_(intended_dw)
            p.data.copy_(master.to(p.dtype))

            actual_master_dw = (master - old_master) if old_master is not None else intended_dw
            del old_master_wd
            step_sq_master += float((actual_master_dw * actual_master_dw).sum().item())
            realized_bf16_dw = p.data.detach().float() - old_bf16_f
            step_sq_bf16 += float((realized_bf16_dw * realized_bf16_dw).sum().item())

            if idx in probe_set:
                dw_cpu = actual_master_dw.detach().to(dtype=torch.bfloat16, device="cpu")
                if has_prev_probe and idx in self._prev_probe_dw:
                    prev_f = self._prev_probe_dw[idx].float()
                    cur_f = dw_cpu.float()
                    probe_dot += float((cur_f * prev_f).sum().item())
                    probe_cur_sq += float((cur_f * cur_f).sum().item())
                    probe_prev_sq += float((prev_f * prev_f).sum().item())
                self._prev_probe_dw[idx] = dw_cpu

        step_norm_master = math.sqrt(max(0.0, step_sq_master))
        step_norm_bf16 = math.sqrt(max(0.0, step_sq_bf16))
        self.cum_path_len_master += step_norm_master
        self.cum_path_len_bf16 += step_norm_bf16
        step_cos = (
            probe_dot / max(math.sqrt(probe_cur_sq * probe_prev_sq), 1e-30)
            if (has_prev_probe and probe_cur_sq > 0.0 and probe_prev_sq > 0.0)
            else float("nan")
        )
        return {
            "step_l2_master": step_norm_master,
            "step_l2_bf16": step_norm_bf16,
            "cum_path_len_master": self.cum_path_len_master,
            "cum_path_len_bf16": self.cum_path_len_bf16,
            "step_cos_probe": step_cos,
        }

    @torch.no_grad()
    def compute_plr_from_ref(self, ref_model: nn.Module) -> dict[str, float]:
        ref_map = {nm: p for nm, p in ref_model.named_parameters()}
        disp_sq_master = 0.0
        disp_sq_bf16 = 0.0
        for nm, p, master in zip(self.names, self.params, self.masters):
            pr_f = ref_map[nm].detach().float().to(device=master.device)
            dm = master - pr_f
            db = p.data.detach().float() - pr_f
            disp_sq_master += float((dm * dm).sum().item())
            disp_sq_bf16 += float((db * db).sum().item())
        net_master = math.sqrt(max(0.0, disp_sq_master))
        net_bf16 = math.sqrt(max(0.0, disp_sq_bf16))
        return {
            "net_disp_master": net_master,
            "net_disp_bf16": net_bf16,
            "cum_path_len_master": self.cum_path_len_master,
            "cum_path_len_bf16": self.cum_path_len_bf16,
            "plr_master": self.cum_path_len_master / max(net_master, 1e-12),
            "plr_bf16": self.cum_path_len_bf16 / max(net_bf16, 1e-12),
        }


# =============================================================================
# 3. 5-Tier Verifiable Graded Partial-Credit Math Rubric & Mixed Dataset Loader
# =============================================================================

TIER_REWARDS_5 = (0.0, 0.25, 0.50, 0.75, 1.0)

RUBRIC_LENGTH_REWARD_COUPLING_NOTE = (
    "By design, the 5-tier partial-credit rubric couples completion length to reward at the Tier 3 "
    "(0.75: exact correct, verbose > concise_thresh or missing clean format/steps) vs Tier 4 "
    "(1.00: exact correct, clean format + reasoning steps + concise <= concise_thresh) boundary, "
    "and truncated rollouts (>= L_max) receive Tier 0 (0.00). This intentional multi-tier "
    "reward-length correlation induces the non-degenerate 4+ outcome graded regime (nonzero "
    "Cov(R, 1/L) and rank-3 contact determinant) needed to test E1, V1_3, and X2_Part_A empirically. "
    "Tier 2 (0.50) evaluates strictly the extracted final candidate answer (<= 10% relative error, "
    "exact sign flip, or exact 10^k scaling error) with zero arbitrary chain-of-thought scanning."
)

PART_B_RESTRICTED_4OUTCOME_SIMPLEX_SCOPE = (
    "Part B(i) computes the exact FP64 second-order autograd curl C = J - J^T and Frobenius 3-form "
    "||omega ^ d omega||_F of the exact pullback of the 4-outcome multinomial simplex 1-form onto "
    "a 6D orthonormal LoRA subspace of real Qwen2.5-1.5B full-vocabulary lm_head weights evaluated "
    "on 4 real pilot rollouts (with z_offset pinning the induced 4-outcome distribution to an "
    "interior simplex point p_eval). Part B(ii) integrates exact expected-gradient trajectories of "
    "the same 4-outcome simplex pullback through real Qwen2.5-1.5B Layer-27 SwiGLU (rank-64 "
    "subspace) + lm_head projections under AdamW, RMSProp, and Muon. Both Part B probes are exact "
    "restricted 4-outcome simplex pullbacks on real LLM weights, not full autoregressive "
    "sequence-space Jacobian integration over all V^L trajectories."
)


def _check_close_sign_or_units(
    pred_num: float | None,
    pred_raw: str | None,
    gold: float | str,
    gold_str: str | None,
) -> bool:
    """Tightened Tier-2 (0.50) partial-credit check strictly on the extracted final candidate answer.

    Awards Tier-2 ONLY if the extracted final candidate answer satisfies one of:
      1. Exact opposite-sign error (`pred_num == -gold_num` within `1e-4` relative tolerance),
      2. Exact `10^k` (`k in {-3, -2, -1, 1, 2, 3}`) scaling / decimal-place error,
      3. Numerically close within `10%` relative tolerance (`|pred_num - gold_num| <= 0.10 * |gold_num|`),
      4. Exact symbolic sign flip (`-gold_str`) on the normalized LaTeX final candidate.
    Never scans arbitrary intermediate numbers appearing in the chain-of-thought.
    """
    g_num: float | None = None
    if isinstance(gold, (int, float)) and not math.isnan(float(gold)):
        g_num = float(gold)
    elif gold_str is not None:
        g_num = parse_numeric_expr(gold_str)
    elif isinstance(gold, str):
        g_num = parse_numeric_expr(gold)

    if pred_num is not None and g_num is not None and math.isfinite(pred_num) and math.isfinite(g_num):
        if abs(g_num) > 1e-9:
            # 1. Exact opposite-sign error on final candidate
            if abs(pred_num + g_num) <= 1e-4 * max(1.0, abs(g_num)):
                return True
            # 2. Exact 10^k scaling / decimal-place error on final candidate
            for fac in (1e-3, 1e-2, 1e-1, 10.0, 100.0, 1000.0):
                if abs(pred_num - g_num * fac) <= 1e-4 * max(1.0, abs(g_num * fac)):
                    return True
            # 3. Numerically close within strictly 10% relative tolerance on final candidate
            if abs(pred_num - g_num) <= 0.10 * abs(g_num):
                return True

    # 4. Exact symbolic sign flip on extracted final candidate
    g_s = gold_str if gold_str is not None else (str(gold) if isinstance(gold, str) else None)
    if pred_raw is not None and g_s is not None:
        np_s = normalize_latex_answer(pred_raw)
        ng_s = normalize_latex_answer(g_s)
        if np_s and ng_s and (np_s == "-" + ng_s or ng_s == "-" + np_s):
            return True
    return False


def score_graded_partial_credit(
    text: str,
    gold: float | str,
    rlen: int,
    is_truncated: bool,
    *,
    concise_thresh: int = 224,
    gold_str: str | None = None,
) -> tuple[float, float, int]:
    """Deterministic verifiable binary & 5-tier partial-credit rubric `{0.0, 0.25, 0.50, 0.75, 1.0}`.

    Returns `(r_binary, r_graded, tier_idx)` where `tier_idx in {0, 1, 2, 3, 4}`:
      - 4 (`1.00`): exact correct + clean `\\boxed{}`/format + reasoning steps + concise (`<= concise_thresh`)
      - 3 (`0.75`): exact correct, verbose (`> concise_thresh`) or missing clean format/steps
      - 2 (`0.50`): not truncated, extracted final candidate within `<= 10%` relative tolerance,
                    exact sign flip, or exact `10^k` scaling error (zero CoT scanning)
      - 1 (`0.25`): not truncated, valid arithmetic / partial steps (`>=2` equations or clean format + step)
      - 0 (`0.00`): truncated OR wrong with no valid format / arithmetic
    """
    pred_num, pred_raw, clean_fmt, has_step = extract_math_prediction(text)
    correct = verify_math_answer(text, gold, is_truncated, gold_str=gold_str) > 0.5
    if correct:
        if clean_fmt and has_step and rlen <= concise_thresh:
            return 1.0, 1.00, 4
        return 1.0, 0.75, 3
    if is_truncated:
        return 0.0, 0.00, 0
    if _check_close_sign_or_units(pred_num, pred_raw, gold, gold_str):
        return 0.0, 0.50, 2
    n_eqs = len(re.findall(r"[0-9]+\s*[+\-*/×÷=]\s*[0-9]+", text))
    if (clean_fmt and has_step) or (n_eqs >= 2):
        return 0.0, 0.25, 1
    return 0.0, 0.00, 0


def score_g4_s1_rollouts(
    roll: dict[str, Any],
    batch_recs: list[dict[str, Any]],
    *,
    group_size: int,
    concise_thresh: int,
    is_smoke: bool,
) -> tuple[list[float], list[float], list[int]]:
    """Score `B * G` rollouts under the 5-tier partial-credit rubric (with rich synthetic tiers in `--smoke`)."""
    r_bin: list[float] = []
    r_grad: list[float] = []
    tiers: list[int] = []
    n_seq = len(roll["lengths"])
    for i in range(n_seq):
        b_idx = i // group_size
        is_tr = bool(roll["truncated"][i])
        rlen = int(roll["lengths"][i])
        if is_smoke:
            toks = roll["comp_seqs"][i]
            t0_v = int(toks[0].item())
            t1_v = int(toks[min(1, toks.numel() - 1)].item())
            code = (t0_v * 7 + t1_v * 3 + rlen) % 32
            if is_tr and code >= 20:
                rb, rg, ti = 0.0, 0.00, 0
            elif code < 6 and rlen <= concise_thresh:
                rb, rg, ti = 1.0, 1.00, 4
            elif code < 11:
                rb, rg, ti = 1.0, 0.75, 3
            elif code < 18:
                rb, rg, ti = 0.0, 0.50, 2
            elif code < 25:
                rb, rg, ti = 0.0, 0.25, 1
            else:
                rb, rg, ti = 0.0, 0.00, 0
        else:
            rec = batch_recs[b_idx]
            rb, rg, ti = score_graded_partial_credit(
                roll["texts"][i],
                rec["gold"],
                rlen,
                is_tr,
                concise_thresh=concise_thresh,
                gold_str=rec.get("gold_str"),
            )
        r_bin.append(rb)
        r_grad.append(rg)
        tiers.append(ti)
    return r_bin, r_grad, tiers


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


def extract_last_boxed_robust(text: str) -> str | None:
    """Extract the last `\\boxed{...}`, `\\fbox{...}`, or space-delimited `\\boxed <tok>` (for MATH-lighteval)."""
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


def _norm_question_text(text: str) -> str:
    return re.sub(r"\s+", " ", text.strip().lower())


def load_mixed_gsm8k_math_datasets(
    tokenizer: Any,
    n_train: int,
    n_eval: int,
    *,
    seed: int = 42,
    eval_slice_seed: int = 2026,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], dict[str, Any]]:
    """Load strictly hygienic, zero-overlap 50/50 interleaved GSM8K + MATH (Levels 3-5) pools.

    Benchmark hygiene invariants:
      - MATH train strictly from `DigitalLearningGmbH/MATH-lighteval` (`default`, `train`, Levels 3-5).
      - MATH eval strictly from `HuggingFaceH4/MATH-500` (`test`, Levels 3-5, proportional stratified).
      - GSM8K train strictly from `openai/gsm8k` (`main`, `train`), eval strictly from `openai/gsm8k` (`main`, `test`).
      - Zero raw OR normalized question text overlap between train and eval (verified by assertion).
      - Strictly 50/50 interleaved `[GSM8K, MATH, GSM8K, MATH, ...]` so every 4-prompt batch has
        EXACTLY 2 GSM8K + 2 MATH prompts.
    """
    from datasets import load_dataset  # type: ignore[import-not-found]

    n_math_tr = n_train // 2
    n_gsm_tr = n_train - n_math_tr
    n_math_ev = n_eval // 2
    n_gsm_ev = n_eval - n_math_ev

    # 1. GSM8K train & test (strict official splits)
    ds_gsm_tr = load_dataset("openai/gsm8k", "main", split="train")
    gsm_tr_pool: list[dict[str, Any]] = []
    for idx, row in enumerate(ds_gsm_tr):
        ans = str(row["answer"])
        g = extract_gsm8k_gold(ans)
        if g is None:
            continue
        gsm_tr_pool.append(
            {
                "id": f"gsm8k_tr_{idx}",
                "question": str(row["question"]).strip(),
                "gold": float(g),
                "gold_str": str(int(g)) if float(g).is_integer() else str(g),
                "source": "openai/gsm8k:train",
            }
        )

    ds_gsm_ev = load_dataset("openai/gsm8k", "main", split="test")
    gsm_ev_pool: list[dict[str, Any]] = []
    for idx, row in enumerate(ds_gsm_ev):
        ans = str(row["answer"])
        g = extract_gsm8k_gold(ans)
        if g is None:
            continue
        gsm_ev_pool.append(
            {
                "id": f"gsm8k_ev_{idx}",
                "question": str(row["question"]).strip(),
                "gold": float(g),
                "gold_str": str(int(g)) if float(g).is_integer() else str(g),
                "source": "openai/gsm8k:test",
            }
        )

    rng_gsm_ev = random.Random(eval_slice_seed + 17)
    rng_gsm_ev.shuffle(gsm_ev_pool)
    gsm_ev = gsm_ev_pool[:n_gsm_ev]
    assert len(gsm_ev) == n_gsm_ev, f"Insufficient GSM8K test rows: {len(gsm_ev)} < {n_gsm_ev}"

    # 2. MATH train strictly from DigitalLearningGmbH/MATH-lighteval (default, train, Levels 3-5)
    ds_math_tr = load_dataset("DigitalLearningGmbH/MATH-lighteval", "default", split="train")
    math_tr_pool: list[dict[str, Any]] = []
    skipped_no_boxed = 0
    target_train_levels = {"Level 3": 3, "Level 4": 4, "Level 5": 5}
    for idx, row in enumerate(ds_math_tr):
        lvl_str = str(row.get("level", "")).strip()
        if lvl_str not in target_train_levels:
            continue
        sol = str(row.get("solution", ""))
        gold_str = extract_last_boxed_robust(sol)
        if not gold_str:
            skipped_no_boxed += 1
            continue
        g_num = parse_numeric_expr(gold_str)
        math_tr_pool.append(
            {
                "id": f"math_le_tr_{idx}",
                "question": str(row["problem"]).strip(),
                "gold": g_num if g_num is not None else float("nan"),
                "gold_str": gold_str,
                "level": target_train_levels[lvl_str],
                "type": str(row.get("type", "")),
                "source": "DigitalLearningGmbH/MATH-lighteval:train:L3-5",
            }
        )

    # 3. MATH eval strictly from HuggingFaceH4/MATH-500 (test, Levels 3-5, proportional stratified)
    ds_math_ev = load_dataset("HuggingFaceH4/MATH-500", split="test")
    by_level: dict[int, list[dict[str, Any]]] = {3: [], 4: [], 5: []}
    for idx, row in enumerate(ds_math_ev):
        lvl = int(row.get("level", 0))
        if lvl not in by_level:
            continue
        ans_str = str(row.get("answer", "")).strip()
        if not ans_str:
            ans_str = extract_last_boxed_robust(str(row.get("solution", ""))) or ""
        if not ans_str:
            continue
        g_num = parse_numeric_expr(ans_str)
        by_level[lvl].append(
            {
                "id": str(row.get("unique_id", f"math500_ev_{idx}")),
                "question": str(row["problem"]).strip(),
                "gold": g_num if g_num is not None else float("nan"),
                "gold_str": ans_str,
                "level": lvl,
                "subject": str(row.get("subject", "")),
                "source": "HuggingFaceH4/MATH-500:test:L3-5",
            }
        )

    total_avail = sum(len(v) for v in by_level.values())
    assert total_avail >= n_math_ev, f"Insufficient MATH-500 L3-5 rows: {total_avail} < {n_math_ev}"
    raw_alloc = {lvl: n_math_ev * len(by_level[lvl]) / float(total_avail) for lvl in (3, 4, 5)}
    alloc = {lvl: min(len(by_level[lvl]), int(math.floor(raw_alloc[lvl]))) for lvl in (3, 4, 5)}
    rem = n_math_ev - sum(alloc.values())
    for lvl in sorted((3, 4, 5), key=lambda k: raw_alloc[k] - alloc[k], reverse=True):
        if rem <= 0:
            break
        if alloc[lvl] < len(by_level[lvl]):
            alloc[lvl] += 1
            rem -= 1

    rng_math_ev = random.Random(eval_slice_seed)
    math_ev: list[dict[str, Any]] = []
    for lvl in (3, 4, 5):
        bucket = sorted(by_level[lvl], key=lambda r: r["id"])
        rng_math_ev.shuffle(bucket)
        math_ev.extend(bucket[: alloc[lvl]])
    rng_math_ev.shuffle(math_ev)
    assert len(math_ev) == n_math_ev

    # 4. Strict text-overlap decontamination (both raw and normalized question text)
    eval_recs_raw: list[dict[str, Any]] = []
    for a, b in zip(gsm_ev, math_ev):
        eval_recs_raw.extend([a, b])
    if len(gsm_ev) > len(math_ev):
        eval_recs_raw.extend(gsm_ev[len(math_ev) :])
    elif len(math_ev) > len(gsm_ev):
        eval_recs_raw.extend(math_ev[len(gsm_ev) :])

    eval_q_raw = {r["question"] for r in eval_recs_raw}
    eval_q_norm = {_norm_question_text(r["question"]) for r in eval_recs_raw}
    eval_ids = {r["id"] for r in eval_recs_raw}

    gsm_tr_clean = [
        r for r in gsm_tr_pool
        if (r["id"] not in eval_ids)
        and (r["question"] not in eval_q_raw)
        and (_norm_question_text(r["question"]) not in eval_q_norm)
    ]
    gsm_overlap_removed = len(gsm_tr_pool) - len(gsm_tr_clean)

    math_tr_clean = [
        r for r in math_tr_pool
        if (r["id"] not in eval_ids)
        and (r["question"] not in eval_q_raw)
        and (_norm_question_text(r["question"]) not in eval_q_norm)
    ]
    math_overlap_removed = len(math_tr_pool) - len(math_tr_clean)

    random.Random(seed).shuffle(gsm_tr_clean)
    random.Random(seed + 101).shuffle(math_tr_clean)
    gsm_tr = gsm_tr_clean[:n_gsm_tr]
    math_tr = math_tr_clean[:n_math_tr]
    assert len(gsm_tr) == n_gsm_tr, f"Insufficient clean GSM8K train rows: {len(gsm_tr)} < {n_gsm_tr}"
    assert len(math_tr) == n_math_tr, f"Insufficient clean MATH-lighteval train rows: {len(math_tr)} < {n_math_tr}"

    # 5. Strictly 50/50 interleave `[GSM8K, MATH, GSM8K, MATH, ...]`
    train_recs: list[dict[str, Any]] = []
    for a, b in zip(gsm_tr, math_tr):
        train_recs.extend([a, b])
    if len(gsm_tr) > len(math_tr):
        train_recs.extend(gsm_tr[len(math_tr) :])
    elif len(math_tr) > len(gsm_tr):
        train_recs.extend(math_tr[len(gsm_tr) :])

    eval_recs = eval_recs_raw[:n_eval]
    train_recs = train_recs[:n_train]

    for rec in train_recs:
        rec["prompt"] = format_prompt_chat(tokenizer, rec["question"])
    for rec in eval_recs:
        rec["prompt"] = format_prompt_chat(tokenizer, rec["question"])

    # Hard benchmark hygiene assertions
    tr_ids = {r["id"] for r in train_recs}
    ev_ids = {r["id"] for r in eval_recs}
    tr_q_raw = {r["question"] for r in train_recs}
    ev_q_raw = {r["question"] for r in eval_recs}
    tr_q_norm = {_norm_question_text(r["question"]) for r in train_recs}
    ev_q_norm = {_norm_question_text(r["question"]) for r in eval_recs}
    assert tr_ids.isdisjoint(ev_ids), "Train/eval ID overlap detected!"
    assert tr_q_raw.isdisjoint(ev_q_raw), "Train/eval raw question overlap detected!"
    assert tr_q_norm.isdisjoint(ev_q_norm), "Train/eval normalized question overlap detected!"
    assert all("MATH-500" not in str(r.get("source", "")) for r in train_recs), "MATH-500 leaked into train!"

    tr_src = dict(Counter(r["source"] for r in train_recs))
    ev_src = dict(Counter(r["source"] for r in eval_recs))
    math_tr_levels = {str(k): int(v) for k, v in sorted(Counter(r["level"] for r in math_tr).items())}
    math_ev_levels = {str(k): int(v) for k, v in sorted(Counter(r["level"] for r in math_ev).items())}
    eval_id_hash = hashlib.sha256(",".join(r["id"] for r in eval_recs).encode("utf-8")).hexdigest()[:16]

    info = {
        "n_train": len(train_recs),
        "n_eval": len(eval_recs),
        "train_sources": tr_src,
        "eval_sources": ev_src,
        "math_train_pool_total_L3_5": len(math_tr_clean),
        "math_train_skipped_no_boxed": skipped_no_boxed,
        "math_train_level_counts": math_tr_levels,
        "math_eval_level_counts": math_ev_levels,
        "eval_slice_seed": eval_slice_seed,
        "eval_ids_sha256_16": eval_id_hash,
        "gsm8k_train_eval_overlap_removed": gsm_overlap_removed,
        "math_train_eval_overlap_removed": math_overlap_removed,
        "verified_zero_train_eval_text_overlap": True,
        "verified_zero_math500_test_in_train": True,
    }
    return train_recs, eval_recs, info


# =============================================================================
# 4. Exact 4-Arm Sequence Weights, Loss & Step-0 Matched Scale Calibration
# =============================================================================


def compute_arm_seq_weights(
    rewards: Sequence[float],
    lengths: Sequence[int],
    group_size: int,
    arm: ArmSpecG4S1,
    *,
    l_max: float,
    eps: float = 1e-4,
) -> np.ndarray:
    """Compute exact per-sequence multiplier `w_i` for `L_pg = -(1/N) sum_i w_i * sum_t log pi(o_{i,t})`.

    Matches `Challenge.lean` (`epsVarStdProfile`, `batchScoreFieldG`) & `g4_s0_curl_scaling.py` verbatim.
    """
    n = len(rewards)
    assert n % group_size == 0 and group_size >= 2
    r = np.asarray(rewards, dtype=np.float64)
    l_arr = np.maximum(1.0, np.asarray(lengths, dtype=np.float64))
    w = np.zeros(n, dtype=np.float64)
    l_max_safe = float(max(1.0, l_max))

    for s0 in range(0, n, group_size):
        grp_r = r[s0 : s0 + group_size]
        grp_l = l_arr[s0 : s0 + group_size]
        r_bar = float(grp_r.mean())
        var_pop = float(max(0.0, np.mean((grp_r - r_bar) ** 2)))

        if arm.adv_mode == "std_eps":
            adv = (grp_r - r_bar) / math.sqrt(var_pop + eps)
        elif arm.adv_mode == "exclusive_loo":
            adv = exclusive_loo_advantages_1d(grp_r.tolist())
        else:
            raise ValueError(f"Unknown adv_mode: {arm.adv_mode}")

        if arm.len_mode == "per_sample_invL":
            len_inv = 1.0 / grp_l
        elif arm.len_mode == "batch_mean_len":
            len_inv = np.full(group_size, 1.0 / float(grp_l.mean()), dtype=np.float64)
        elif arm.len_mode == "const_lmax":
            len_inv = np.full(group_size, 1.0 / l_max_safe, dtype=np.float64)
        else:
            raise ValueError(f"Unknown len_mode: {arm.len_mode}")

        w[s0 : s0 + group_size] = adv * len_inv
    return w.astype(np.float32)


def _resolve_microstep_plan(b_prompts: int, group_size: int, max_seqs_per_microstep: int) -> tuple[int, int]:
    """Return `(prompts_per_microstep, n_microsteps)` dividing `b_prompts` evenly within memory budget."""
    assert b_prompts >= 1 and group_size >= 2
    max_p = max(1, min(b_prompts, max_seqs_per_microstep // group_size))
    p_micro = 1
    for cand in range(max_p, 0, -1):
        if b_prompts % cand == 0:
            p_micro = cand
            break
    return p_micro, b_prompts // p_micro


def accumulate_arm_loss_and_grad(
    model: nn.Module,
    ref_lp_all: torch.Tensor | None,
    roll: dict[str, Any],
    seq_weights: torch.Tensor,
    *,
    alpha_scale: float,
    beta_kl: float,
    l_0_kl: float,
    mb_size: int,
    include_kl: bool = True,
    loss_divisor: float = 1.0,
) -> dict[str, float]:
    """Exact micro-batched on-policy PG + constant-normalized Schulman k3 KL backward pass.

    Supports exact gradient accumulation across `loss_divisor = n_micro` prompt micro-steps so
    accumulating `n_micro` chunks of `(b_prompts / n_micro) x G` sequences produces the EXACT
    gradient of the full `b_prompts x G` optimizer-step loss while keeping peak memory bounded
    to a single micro-step (`<= 32` completions).

    Using identical constant `1 / (N_total * L_0)` normalization on `L_kl` across all 4 arms
    ensures KL itself introduces ZERO curl and identical regularization pressure across all 4 arms.
    """
    packed_ids = roll["packed_ids"]
    packed_attn = roll["packed_attn"]
    pos_ids = roll["position_ids"]
    rmask = roll["rmask"]
    n_seq = int(packed_ids.shape[0])
    eff_n_seq = float(n_seq) * float(loss_divisor)
    kl_denom = eff_n_seq * float(max(1.0, l_0_kl))
    use_kl = bool(include_kl and beta_kl > 0.0)
    if use_kl:
        assert ref_lp_all is not None, "ref_lp_all is required when include_kl=True and beta_kl > 0"

    model.train()
    tot_pg = 0.0
    tot_kl_loss = 0.0
    tot_kl_sum = 0.0
    tot_tok = float(rmask.sum().item())
    nonfinite = False

    for m0 in range(0, n_seq, mb_size):
        m1 = min(n_seq, m0 + mb_size)
        lp_mb = forward_right_padded_logprobs(
            model, packed_ids[m0:m1], packed_attn[m0:m1], position_ids=pos_ids[m0:m1]
        )
        rm_mb = rmask[m0:m1]
        w_mb = seq_weights[m0:m1]
        seq_logp = masked_select_zero(rm_mb, lp_mb).sum(dim=-1)
        loss_pg = -float(alpha_scale) * (w_mb * seq_logp).sum() / eff_n_seq

        if use_kl and ref_lp_all is not None:
            kl_mb = schulman_k3_kl(lp_mb, ref_lp_all[m0:m1], rm_mb)
            loss_kl = float(beta_kl) * kl_mb.sum() / kl_denom
            kl_sum_mb = float(kl_mb.sum().item())
        else:
            loss_kl = torch.zeros_like(loss_pg)
            kl_sum_mb = 0.0

        loss_mb = loss_pg + loss_kl
        if not torch.isfinite(loss_mb):
            nonfinite = True
            break
        loss_mb.backward()
        with torch.no_grad():
            tot_pg += float(loss_pg.item())
            tot_kl_loss += float(loss_kl.item())
            tot_kl_sum += kl_sum_mb

    return {
        "loss_pg": tot_pg,
        "loss_kl": tot_kl_loss,
        "kl_sum": tot_kl_sum,
        "tok_count": tot_tok,
        "mean_tok_kl": tot_kl_sum / max(1.0, tot_tok),
        "nonfinite": 1.0 if nonfinite else 0.0,
    }


def compute_total_grad_norm(model: nn.Module) -> float:
    sq = 0.0
    for p in model.parameters():
        if p.grad is not None:
            g = p.grad.detach().float()
            if not torch.isfinite(g).all():
                return float("nan")
            sq += float((g * g).sum().item())
    return math.sqrt(max(0.0, sq))


ALPHA_CLAMP_MIN = 0.05
ALPHA_CLAMP_MAX = 100.0


def calibrate_step0_matched_scales(
    model: nn.Module,
    ref_model: nn.Module,
    pilot_step_chunks: list[list[tuple[dict[str, Any], list[float]]]],
    *,
    group_size: int,
    b_prompts: int,
    pilot_prompt_ids: list[str],
    l_max: float,
    l_0_kl: float,
    mb_size: int,
    device: torch.device,
) -> dict[str, Any]:
    """Compute exact frozen Step-0 scalar multipliers `alpha_arm` matching initial expected PG grad norm.

    Each element of `pilot_step_chunks` is one full `b_prompts`-prompt optimizer-step batch split
    into `n_micro` micro-chunks `(roll_u, r_grad_u)`. Gradients are accumulated across all `n_micro`
    chunks (with `loss_divisor = n_micro`) before measuring the full optimizer-step L2 gradient norm,
    matching online training identically across BOTH `G = 8` and `G = 32`.
    """
    restore_model_from_ref(model, ref_model)
    raw_norms: dict[str, list[float]] = {arm.name: [] for arm in ARMS_G4_S1}

    for step_chunks in pilot_step_chunks:
        n_micro = len(step_chunks)
        assert n_micro >= 1
        for arm in ARMS_G4_S1:
            for p in model.parameters():
                p.grad = None
            for roll, r_grad in step_chunks:
                w_np = compute_arm_seq_weights(r_grad, roll["lengths"], group_size, arm, l_max=l_max)
                w_t = torch.from_numpy(w_np).to(device)
                res = accumulate_arm_loss_and_grad(
                    model,
                    None,
                    roll,
                    w_t,
                    alpha_scale=1.0,
                    beta_kl=0.0,
                    l_0_kl=l_0_kl,
                    mb_size=mb_size,
                    include_kl=False,
                    loss_divisor=float(n_micro),
                )
                assert res["nonfinite"] == 0.0, f"Non-finite pilot grad in {arm.name}"
            gn = compute_total_grad_norm(model)
            assert math.isfinite(gn), f"Non-finite pilot grad norm in {arm.name}"
            raw_norms[arm.name].append(gn)
        for p in model.parameters():
            p.grad = None

    mean_raw = {k: float(np.mean(v)) for k, v in raw_norms.items()}
    # Anchor to `std_grpo_invL` (natural unit scale ~ O(1) matching mean-token KL at beta_KL=0.02)
    g_target = mean_raw["std_grpo_invL"]
    if g_target < 1e-8:
        g_target = max(max(mean_raw.values()), 1e-4)

    alphas_raw: dict[str, float] = {}
    alphas: dict[str, float] = {}
    clamp_hits: dict[str, bool] = {}
    matched_norms: dict[str, float] = {}
    max_rel_err = 0.0
    for arm in ARMS_G4_S1:
        g0 = mean_raw[arm.name]
        alpha_raw = (g_target / g0) if g0 > 1e-12 else 1.0
        hit = bool(alpha_raw < ALPHA_CLAMP_MIN or alpha_raw > ALPHA_CLAMP_MAX)
        alpha = float(max(ALPHA_CLAMP_MIN, min(ALPHA_CLAMP_MAX, alpha_raw)))
        alphas_raw[arm.name] = alpha_raw
        alphas[arm.name] = alpha
        clamp_hits[arm.name] = hit
        matched = alpha * g0
        matched_norms[arm.name] = matched
        if g0 > 1e-12:
            max_rel_err = max(max_rel_err, abs(matched - g_target) / max(g_target, 1e-12))

    n_pilot_batches = len(pilot_step_chunks)
    n_pilot_prompts = n_pilot_batches * b_prompts
    return {
        "group_size": group_size,
        "b_prompts_per_batch": b_prompts,
        "n_pilot_batches": n_pilot_batches,
        "n_pilot_prompts": n_pilot_prompts,
        "n_pilot_completions": n_pilot_prompts * group_size,
        "pilot_prompt_ids": list(pilot_prompt_ids),
        "target_step0_grad_norm": round(g_target, 6),
        "raw_step0_grad_norms": {k: round(v, 6) for k, v in mean_raw.items()},
        "alpha_clamp_bounds": [ALPHA_CLAMP_MIN, ALPHA_CLAMP_MAX],
        "alpha_raw_unclamped": {k: round(v, 6) for k, v in alphas_raw.items()},
        "alpha_multipliers": {k: round(v, 6) for k, v in alphas.items()},
        "alpha_clamp_bound_hit_by_arm": clamp_hits,
        "alpha_clamp_bound_hit": bool(any(clamp_hits.values())),
        "matched_step0_grad_norms": {k: round(v, 6) for k, v in matched_norms.items()},
        "max_relative_match_err": float(f"{max_rel_err:.2e}"),
    }


# =============================================================================
# 5. Metrics Summary & High-Power Greedy Evaluation
# =============================================================================


def summarize_g4_s1_metrics(
    r_bin: Sequence[float],
    r_grad: Sequence[float],
    tiers: Sequence[int],
    lengths: Sequence[int],
    group_size: int = 1,
) -> dict[str, Any]:
    rb = np.asarray(r_bin, dtype=np.float64)
    rg = np.asarray(r_grad, dtype=np.float64)
    ln = np.asarray(lengths, dtype=np.float64)
    inv_l = 1.0 / np.maximum(ln, 1.0)

    within_cov_invl: list[float] = []
    within_cov_len: list[float] = []
    within_r_std: list[float] = []
    within_l_std: list[float] = []
    within_distinct_tiers: list[int] = []

    if group_size >= 2 and rg.size % group_size == 0:
        for s0 in range(0, rg.size, group_size):
            g_r = rg[s0 : s0 + group_size]
            g_l = ln[s0 : s0 + group_size]
            g_il = inv_l[s0 : s0 + group_size]
            g_t = tiers[s0 : s0 + group_size]
            within_cov_invl.append(float(np.mean((g_r - g_r.mean()) * (g_il - g_il.mean()))))
            within_cov_len.append(float(np.mean((g_r - g_r.mean()) * (g_l - g_l.mean()))))
            within_r_std.append(float(np.std(g_r)))
            within_l_std.append(float(np.std(g_l)))
            within_distinct_tiers.append(len(set(g_t)))
    else:
        within_cov_invl.append(float(np.mean((rg - rg.mean()) * (inv_l - inv_l.mean()))) if rg.size >= 2 else 0.0)
        within_cov_len.append(float(np.mean((rg - rg.mean()) * (ln - ln.mean()))) if rg.size >= 2 else 0.0)
        within_r_std.append(float(np.std(rg)))
        within_l_std.append(float(np.std(ln)))
        within_distinct_tiers.append(len(set(tiers)))

    corr_m = rb > 0.5
    wrong_m = ~corr_m
    corr_len = float(ln[corr_m].mean()) if corr_m.any() else 0.0
    wrong_len = float(ln[wrong_m].mean()) if wrong_m.any() else 0.0
    tot = max(1, len(tiers))
    tier_dist = [round(sum(1 for t in tiers if t == k) / tot, 5) for k in range(5)]
    tier_mean_lens = [
        round(float(ln[np.asarray(tiers) == k].mean()), 2) if any(t == k for t in tiers) else 0.0 for k in range(5)
    ]

    return {
        "graded_reward": round(float(rg.mean()), 5),
        "pass_at_1": round(float(rb.mean()), 5),
        "mean_length": round(float(ln.mean()), 2),
        "std_length": round(float(ln.std()), 2),
        "correct_len": round(corr_len, 2),
        "wrong_len": round(wrong_len, 2),
        "len_gap_w_minus_c": round(wrong_len - corr_len, 2),
        "cov_r_inv_l_within": round(float(np.mean(within_cov_invl)), 6),
        "cov_r_len_within": round(float(np.mean(within_cov_len)), 4),
        "within_group_reward_std": round(float(np.mean(within_r_std)), 5),
        "within_group_len_std": round(float(np.mean(within_l_std)), 2),
        "mean_distinct_tiers_per_group": round(float(np.mean(within_distinct_tiers)), 3),
        "tier_dist_5": tier_dist,
        "tier_mean_lens_5": tier_mean_lens,
    }


def evaluate_g4_s1_greedy(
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
    eval_batch_size: int = 32,
) -> dict[str, Any]:
    rb_all: list[float] = []
    rg_all: list[float] = []
    t_all: list[int] = []
    l_all: list[int] = []
    kl_num = 0.0
    kl_den = 0.0

    bs = len(eval_recs) if is_smoke else eval_batch_size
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
        rb, rg, ti = score_g4_s1_rollouts(roll, sub, group_size=1, concise_thresh=concise_thresh, is_smoke=is_smoke)
        rb_all.extend(rb)
        rg_all.extend(rg)
        t_all.extend(ti)
        l_all.extend(roll["lengths"])

        lp_cur = compute_batched_logprobs_nodiff(model, roll["packed_ids"], roll["packed_attn"], mb_size=mb_size)
        lp_ref = compute_batched_logprobs_nodiff(ref_model, roll["packed_ids"], roll["packed_attn"], mb_size=mb_size)
        kl_num += float(schulman_k3_kl(lp_cur, lp_ref, roll["rmask"]).sum().item())
        kl_den += float(roll["rmask"].sum().item())

    m = summarize_g4_s1_metrics(rb_all, rg_all, t_all, l_all, group_size=1)
    m["eval_kl_from_ref"] = round(kl_num / max(1.0, kl_den), 6)
    m["n_eval"] = len(eval_recs)
    return m


# =============================================================================
# 6. Part A: Online Full-Weight BF16 Training at G=8 and G=32 (4 Arms Each)
# =============================================================================


def run_part_a_online_training(
    model: nn.Module,
    ref_model: nn.Module,
    tokenizer: Any,
    train_recs: list[dict[str, Any]],
    eval_recs: list[dict[str, Any]],
    *,
    args: argparse.Namespace,
    g_values: list[int],
    pad_id: int,
    eos_ids: list[int],
    device: torch.device,
    is_smoke: bool,
    seed: int,
    receipt: dict[str, Any],
    out_path: Path,
) -> tuple[dict[str, Any], dict[str, Any], dict[str, torch.Tensor] | None]:
    """Run Part A online full-weight BF16 training across `g_values x 4 arms` with matched `b_prompts = 4`."""
    t_part_a = time.perf_counter()
    steps = args.steps if args.steps > 0 else (2 if is_smoke else 16)
    b_prompts = args.prompts_per_step if args.prompts_per_step > 0 else 4
    n_pilot_batches = 2
    n_pilot_prompts = n_pilot_batches * b_prompts  # 8 prompts (2 full 4-prompt batches) at BOTH G=8 and G=32
    max_seqs_per_microstep = args.max_seqs_per_microstep if args.max_seqs_per_microstep > 0 else (16 if is_smoke else 32)
    max_new_tokens = args.max_new_tokens if args.max_new_tokens > 0 else (14 if is_smoke else 384)
    mb_size = args.microbatch_size
    beta_kl = float(args.beta_kl)
    lr = args.lr if args.lr > 0 else (4.0e-4 if is_smoke else 3.0e-6)
    g_min = min(g_values)
    g_max = max(g_values)

    required_train_prompts = n_pilot_prompts + steps * b_prompts
    assert len(train_recs) >= required_train_prompts, (
        f"Need >= {required_train_prompts} unique train prompts ({n_pilot_prompts} pilot + {steps}x{b_prompts} train), "
        f"got {len(train_recs)}"
    )
    pilot_recs_all = train_recs[:n_pilot_prompts]
    pilot_prompt_ids = [r["id"] for r in pilot_recs_all]

    # Shared Step-0 pilot on first `b_prompts` pilot prompts at `g_min` to freeze `concise_thresh` & `L_0_kl`
    restore_model_from_ref(model, ref_model)
    init_p_micro, init_n_micro = _resolve_microstep_plan(b_prompts, g_min, max_seqs_per_microstep)
    init_recs = pilot_recs_all[:b_prompts]
    init_lengths: list[int] = []
    init_roll_first: dict[str, Any] | None = None
    for u in range(init_n_micro):
        u_recs = init_recs[u * init_p_micro : (u + 1) * init_p_micro]
        u_roll = generate_and_repack_rollouts(
            model,
            tokenizer,
            u_recs,
            group_size=g_min,
            max_new_tokens=max_new_tokens,
            temperature=1.0,
            top_p=1.0,
            pad_id=pad_id,
            eos_ids=eos_ids,
            device=device,
            is_smoke=is_smoke,
            step_seed=seed + 501 + u * 29,
        )
        init_lengths.extend(u_roll["lengths"])
        if init_roll_first is None:
            init_roll_first = u_roll
    assert init_roll_first is not None
    l_0_kl = float(max(4.0, round(float(np.median(init_lengths)), 2)))
    concise_thresh = int(max(4, round(l_0_kl)))

    ev0 = evaluate_g4_s1_greedy(
        model,
        ref_model,
        tokenizer,
        eval_recs,
        max_new_tokens=max_new_tokens,
        concise_thresh=concise_thresh,
        pad_id=pad_id,
        eos_ids=eos_ids,
        device=device,
        is_smoke=is_smoke,
        eval_seed=seed + 9000,
        mb_size=mb_size,
        eval_batch_size=args.eval_batch_size,
    )
    print(
        f"\n[G4-S1 Part A Step-0 Shared Eval] graded={ev0['graded_reward']:.4f} pass@1={ev0['pass_at_1']:.4f} "
        f"len={ev0['mean_length']:.1f} | frozen L_0_kl={l_0_kl:.1f} concise_thresh={concise_thresh} "
        f"L_max={max_new_tokens} beta_KL={beta_kl} | matched b_prompts={b_prompts} across G={g_values}",
        flush=True,
    )

    part_a_rec: dict[str, Any] = {
        "status": "running",
        "hyperparams": {
            "g_values": g_values,
            "steps_per_arm": steps,
            "prompts_per_step": b_prompts,
            "unique_train_prompts_per_arm": steps * b_prompts,
            "n_pilot_batches": n_pilot_batches,
            "n_pilot_prompts": n_pilot_prompts,
            "pilot_prompt_ids": pilot_prompt_ids,
            "max_seqs_per_microstep": max_seqs_per_microstep,
            "max_new_tokens_L_max": max_new_tokens,
            "frozen_L_0_kl": l_0_kl,
            "concise_thresh": concise_thresh,
            "beta_kl": beta_kl,
            "lr": lr,
            "n_eval_greedy": len(eval_recs),
            "eval_batch_size": args.eval_batch_size,
            "microbatch_size": mb_size,
            "rubric_length_reward_coupling_note": RUBRIC_LENGTH_REWARD_COUPLING_NOTE,
        },
        "step0_shared_eval": ev0,
        "by_G": {},
    }
    receipt["part_a_online_training"] = part_a_rec
    atomic_write_json(out_path, receipt)

    # Keep lightweight CPU snapshot of trained `exact_loo_const_len` at largest G for Part B post-training check
    trained_probe_state: dict[str, torch.Tensor] | None = None
    probe_rollout_pack: dict[str, Any] = {
        "init_roll": init_roll_first,
        "init_recs": init_recs,
        "concise_thresh": concise_thresh,
        "l_0_kl": l_0_kl,
        "max_new_tokens": max_new_tokens,
    }

    arms_use = [s for s in ARMS_G4_S1 if (not args.arms or s.name in args.arms)]
    total_nan_a = 0

    for G in g_values:
        prompts_per_microstep, n_micro = _resolve_microstep_plan(b_prompts, G, max_seqs_per_microstep)
        g_key = f"G={G}"
        t_g = time.perf_counter()

        # Matched-rollout-budget checkpoint against G_min final step (e.g., G=32 step=4 matches G=8 step=16 = 512)
        matched_rollout_step: int | None = None
        if G > g_min and (steps * g_min) % G == 0:
            cand_ms = (steps * g_min) // G
            if 1 <= cand_ms < steps:
                matched_rollout_step = cand_ms

        eval_steps_set: set[int] = {steps}
        if is_smoke:
            eval_steps_set.update(range(1, steps + 1))
        else:
            mid = steps // 2
            if 1 <= mid < steps:
                eval_steps_set.add(mid)
        if matched_rollout_step is not None:
            eval_steps_set.add(matched_rollout_step)
        eval_steps_sorted = sorted(eval_steps_set)

        # Step-0 Matched Scale Calibration on n_pilot_prompts = 8 (2 full 4-prompt batches) at THIS G
        restore_model_from_ref(model, ref_model)
        pilot_step_chunks: list[list[tuple[dict[str, Any], list[float]]]] = []
        for p_idx in range(n_pilot_batches):
            p_batch_recs = pilot_recs_all[p_idx * b_prompts : (p_idx + 1) * b_prompts]
            step_chunks: list[tuple[dict[str, Any], list[float]]] = []
            for u in range(n_micro):
                u_recs = p_batch_recs[u * prompts_per_microstep : (u + 1) * prompts_per_microstep]
                p_roll = generate_and_repack_rollouts(
                    model,
                    tokenizer,
                    u_recs,
                    group_size=G,
                    max_new_tokens=max_new_tokens,
                    temperature=1.0,
                    top_p=1.0,
                    pad_id=pad_id,
                    eos_ids=eos_ids,
                    device=device,
                    is_smoke=is_smoke,
                    step_seed=seed + G * 700 + p_idx * 97 + u * 31,
                )
                _, p_rg, _ = score_g4_s1_rollouts(
                    p_roll, u_recs, group_size=G, concise_thresh=concise_thresh, is_smoke=is_smoke
                )
                step_chunks.append((p_roll, p_rg))
            pilot_step_chunks.append(step_chunks)

        scale_cal = calibrate_step0_matched_scales(
            model,
            ref_model,
            pilot_step_chunks,
            group_size=G,
            b_prompts=b_prompts,
            pilot_prompt_ids=pilot_prompt_ids,
            l_max=float(max_new_tokens),
            l_0_kl=l_0_kl,
            mb_size=mb_size,
            device=device,
        )
        # Save one rich pilot chunk (largest G preferred) for Part B real completion extraction
        if G == g_max:
            probe_rollout_pack["pilot_Gmax_roll"] = pilot_step_chunks[0][0][0]
            probe_rollout_pack["pilot_Gmax_rg"] = pilot_step_chunks[0][0][1]
            probe_rollout_pack["pilot_Gmax_recs"] = pilot_recs_all[:prompts_per_microstep]
            probe_rollout_pack["pilot_Gmax_G"] = G
        del pilot_step_chunks

        g_target = float(scale_cal["target_step0_grad_norm"])
        # Emergency clip only well above matched Step-0 norm so clipping never distorts matched scale!
        grad_clip_val = float(max(5.0, 5.0 * g_target))

        print(
            f"\n=== [G4-S1 Part A | {g_key}] B={b_prompts} prompts/step x G={G} = {b_prompts * G} seqs/step "
            f"({n_micro} micro-step(s) of {prompts_per_microstep}x{G}={prompts_per_microstep * G}) | "
            f"eval_steps={eval_steps_sorted} (matched_rollout_step={matched_rollout_step}) | "
            f"pilot={n_pilot_prompts} prompts | Step-0 matched gn={g_target:.4f} "
            f"(err={scale_cal['max_relative_match_err']}, clamp_hit={scale_cal['alpha_clamp_bound_hit']}) | "
            f"alphas={scale_cal['alpha_multipliers']} ===",
            flush=True,
        )

        g_rec: dict[str, Any] = {
            "G": G,
            "prompts_per_step": b_prompts,
            "prompts_per_microstep": prompts_per_microstep,
            "n_microsteps_per_step": n_micro,
            "seqs_per_microstep": prompts_per_microstep * G,
            "completions_per_step": b_prompts * G,
            "total_completions_per_arm": steps * b_prompts * G,
            "eval_steps": eval_steps_sorted,
            "matched_rollout_step": matched_rollout_step,
            "matched_rollout_completions": (
                matched_rollout_step * b_prompts * G if matched_rollout_step is not None else None
            ),
            "grad_clip_norm": round(grad_clip_val, 3),
            "step0_scale_calibration": scale_cal,
            "status": "running",
            "arms": {},
        }
        part_a_rec["by_G"][g_key] = g_rec
        atomic_write_json(out_path, receipt)

        for spec in arms_use:
            t_arm = time.perf_counter()
            restore_model_from_ref(model, ref_model)
            opt = TrackedFP32MasterAdamW(
                list(model.named_parameters()), lr=lr, betas=(0.9, 0.999), weight_decay=0.0
            )
            alpha_arm = float(scale_cal["alpha_multipliers"][spec.name])
            nan_steps = 0
            zero_adv_steps = 0

            arm_rec: dict[str, Any] = {
                "arm": spec.name,
                "G": G,
                "spec": {
                    "adv_mode": spec.adv_mode,
                    "len_mode": spec.len_mode,
                    "geometry_class": spec.geometry_class,
                    "theorem_ref": spec.theorem_ref,
                },
                "alpha_scale": alpha_arm,
                "status": "running",
                "nan_steps": 0,
                "zero_adv_steps": 0,
                "step_logs": [],
                "eval_trajectory": [
                    {"step": 0, "cumulative_completions": 0, "is_matched_rollout_checkpoint": False, **ev0}
                ],
                "matched_rollout_checkpoint": None,
            }
            g_rec["arms"][spec.name] = arm_rec
            atomic_write_json(out_path, receipt)

            for step in range(1, steps + 1):
                # Identical 4 prompts (2 GSM8K + 2 MATH), strictly disjoint from Step-0 pilot, across BOTH G & all 4 arms!
                step_start = n_pilot_prompts + (step - 1) * b_prompts
                b_recs = [train_recs[(step_start + b) % len(train_recs)] for b in range(b_prompts)]

                opt.zero_grad(set_to_none=True)
                step_r_bin: list[float] = []
                step_r_grad: list[float] = []
                step_tiers: list[int] = []
                step_lengths: list[int] = []
                step_loss_pg = 0.0
                step_loss_kl = 0.0
                step_kl_sum = 0.0
                step_tok_count = 0.0
                step_max_abs_w = 0.0
                step_nonfinite = False

                for u in range(n_micro):
                    u_recs = b_recs[u * prompts_per_microstep : (u + 1) * prompts_per_microstep]
                    micro_seed = seed + G * 10000 + step * 1009 + u * 131
                    roll = generate_and_repack_rollouts(
                        model,
                        tokenizer,
                        u_recs,
                        group_size=G,
                        max_new_tokens=max_new_tokens,
                        temperature=1.0,
                        top_p=1.0,
                        pad_id=pad_id,
                        eos_ids=eos_ids,
                        device=device,
                        is_smoke=is_smoke,
                        step_seed=micro_seed,
                    )
                    r_bin_u, r_grad_u, tiers_u = score_g4_s1_rollouts(
                        roll, u_recs, group_size=G, concise_thresh=concise_thresh, is_smoke=is_smoke
                    )
                    w_np = compute_arm_seq_weights(
                        r_grad_u, roll["lengths"], G, spec, l_max=float(max_new_tokens)
                    )
                    w_t = torch.from_numpy(w_np).to(device)
                    step_max_abs_w = max(step_max_abs_w, float(w_t.abs().max().item()))

                    ref_lp_all = compute_batched_logprobs_nodiff(
                        ref_model, roll["packed_ids"], roll["packed_attn"], mb_size=mb_size
                    )
                    loss_info = accumulate_arm_loss_and_grad(
                        model,
                        ref_lp_all,
                        roll,
                        w_t,
                        alpha_scale=alpha_arm,
                        beta_kl=beta_kl,
                        l_0_kl=l_0_kl,
                        mb_size=mb_size,
                        include_kl=True,
                        loss_divisor=float(n_micro),
                    )
                    step_r_bin.extend(r_bin_u)
                    step_r_grad.extend(r_grad_u)
                    step_tiers.extend(tiers_u)
                    step_lengths.extend(roll["lengths"])
                    step_loss_pg += loss_info["loss_pg"]
                    step_loss_kl += loss_info["loss_kl"]
                    step_kl_sum += loss_info["kl_sum"]
                    step_tok_count += loss_info["tok_count"]

                    del roll, ref_lp_all, w_t
                    if loss_info["nonfinite"] != 0.0:
                        step_nonfinite = True
                        break

                is_zero_adv = step_max_abs_w == 0.0
                if is_zero_adv:
                    zero_adv_steps += 1

                gn_pre_clip = compute_total_grad_norm(model) if not step_nonfinite else float("nan")
                gn_clipped = (
                    float(torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip_val).item())
                    if (not step_nonfinite and math.isfinite(gn_pre_clip))
                    else float("nan")
                )

                step_trk = {
                    "step_l2_master": 0.0,
                    "step_l2_bf16": 0.0,
                    "cum_path_len_master": opt.cum_path_len_master,
                    "cum_path_len_bf16": opt.cum_path_len_bf16,
                    "step_cos_probe": float("nan"),
                }
                if (not step_nonfinite) and math.isfinite(gn_pre_clip) and math.isfinite(gn_clipped):
                    step_trk = opt.step_tracked()
                    if not check_model_finite(model):
                        nan_steps += 1
                        raise RuntimeError(f"Non-finite weights after update in ({g_key}, {spec.name}) step {step}")
                else:
                    nan_steps += 1
                    opt.zero_grad(set_to_none=True)

                plr_now = opt.compute_plr_from_ref(ref_model)
                cum_completions = step * b_prompts * G
                mean_tok_kl = step_kl_sum / max(1.0, step_tok_count)
                stats = summarize_g4_s1_metrics(step_r_bin, step_r_grad, step_tiers, step_lengths, group_size=G)
                stats.update(
                    {
                        "step": step,
                        "cumulative_prompts": step * b_prompts,
                        "cumulative_completions": cum_completions,
                        "n_microsteps": n_micro,
                        "prompt_ids": [r["id"] for r in b_recs],
                        "prompt_sources": [r.get("source", "unknown") for r in b_recs],
                        "loss_pg": round(step_loss_pg, 6),
                        "loss_kl": round(step_loss_kl, 6),
                        "kl_from_ref": round(mean_tok_kl, 6),
                        "grad_norm_pre_clip": round(gn_pre_clip, 6) if math.isfinite(gn_pre_clip) else float("nan"),
                        "step_l2_master": round(step_trk["step_l2_master"], 6),
                        "step_l2_bf16": round(step_trk["step_l2_bf16"], 6),
                        "net_disp_master": round(plr_now["net_disp_master"], 6),
                        "plr_master": round(plr_now["plr_master"], 4),
                        "plr_bf16": round(plr_now["plr_bf16"], 4),
                        "step_cos_probe": (
                            round(step_trk["step_cos_probe"], 5)
                            if math.isfinite(step_trk["step_cos_probe"])
                            else None
                        ),
                        "zero_adv": is_zero_adv,
                    }
                )
                arm_rec["step_logs"].append(stats)
                arm_rec["nan_steps"] = nan_steps
                arm_rec["zero_adv_steps"] = zero_adv_steps

                if step in eval_steps_set:
                    ev = evaluate_g4_s1_greedy(
                        model,
                        ref_model,
                        tokenizer,
                        eval_recs,
                        max_new_tokens=max_new_tokens,
                        concise_thresh=concise_thresh,
                        pad_id=pad_id,
                        eos_ids=eos_ids,
                        device=device,
                        is_smoke=is_smoke,
                        eval_seed=seed + 9000,
                        mb_size=mb_size,
                        eval_batch_size=args.eval_batch_size,
                    )
                    is_m_ckpt = bool(matched_rollout_step is not None and step == matched_rollout_step)
                    arm_rec["eval_trajectory"].append(
                        {
                            "step": step,
                            "cumulative_completions": cum_completions,
                            "is_matched_rollout_checkpoint": is_m_ckpt,
                            **ev,
                        }
                    )
                    if is_m_ckpt:
                        arm_rec["matched_rollout_checkpoint"] = {
                            "step": step,
                            "cumulative_prompts": step * b_prompts,
                            "cumulative_completions": cum_completions,
                            "matches_G": g_min,
                            "matches_G_step": steps,
                            "eval_graded_reward": ev["graded_reward"],
                            "eval_delta_graded": round(ev["graded_reward"] - ev0["graded_reward"], 5),
                            "eval_pass_at_1": ev["pass_at_1"],
                            "eval_delta_pass1": round(ev["pass_at_1"] - ev0["pass_at_1"], 5),
                            "eval_mean_length": ev["mean_length"],
                            "eval_kl_from_ref": ev["eval_kl_from_ref"],
                            "eval_tier_dist_5": ev["tier_dist_5"],
                            "plr_master": round(plr_now["plr_master"], 4),
                            "plr_bf16": round(plr_now["plr_bf16"], 4),
                            "cum_path_len_master": round(plr_now["cum_path_len_master"], 6),
                            "net_disp_master": round(plr_now["net_disp_master"], 6),
                            "train_mean_kl_to_step": round(
                                float(np.mean([s["kl_from_ref"] for s in arm_rec["step_logs"]])), 6
                            ),
                            "train_mean_graded_to_step": round(
                                float(np.mean([s["graded_reward"] for s in arm_rec["step_logs"]])), 5
                            ),
                        }
                    tag = " [MATCHED-ROLLOUT CKPT]" if is_m_ckpt else ""
                    print(
                        f"  [G4-S1 | {g_key:4s} | {spec.name:20s}] step {step:2d}/{steps} ({cum_completions:4d} seqs){tag} | "
                        f"graded={ev['graded_reward']:.4f} pass@1={ev['pass_at_1']:.4f} "
                        f"len={ev['mean_length']:5.1f} KL={ev['eval_kl_from_ref']:.5f} | "
                        f"PLR={plr_now['plr_master']:.3f} gn={gn_pre_clip:.4f} nan={nan_steps}",
                        flush=True,
                    )
                    atomic_write_json(out_path, receipt)

                if device.type == "cuda" and step % 2 == 0:
                    torch.cuda.empty_cache()

            # Snapshot trained checkpoint (`exact_loo_const_len` at max G) for Part B post-training check
            if G == g_max and spec.name == "exact_loo_const_len":
                trained_probe_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

            final_plr = opt.compute_plr_from_ref(ref_model)
            ev_last = arm_rec["eval_trajectory"][-1]
            cos_vals = [s["step_cos_probe"] for s in arm_rec["step_logs"] if s["step_cos_probe"] is not None]
            arm_rec["status"] = "completed"
            arm_rec["nan_steps"] = nan_steps
            arm_rec["runtime_seconds"] = round(time.perf_counter() - t_arm, 2)
            arm_rec["summary"] = {
                "alpha_scale": alpha_arm,
                "steps_completed": steps,
                "total_prompts_seen": steps * b_prompts,
                "total_completions_seen": steps * b_prompts * G,
                "step1_grad_norm": arm_rec["step_logs"][0]["grad_norm_pre_clip"],
                "eval_initial_graded": ev0["graded_reward"],
                "eval_final_graded": ev_last["graded_reward"],
                "eval_delta_graded": round(ev_last["graded_reward"] - ev0["graded_reward"], 5),
                "eval_initial_pass1": ev0["pass_at_1"],
                "eval_final_pass1": ev_last["pass_at_1"],
                "eval_delta_pass1": round(ev_last["pass_at_1"] - ev0["pass_at_1"], 5),
                "eval_final_len": ev_last["mean_length"],
                "eval_final_kl": ev_last["eval_kl_from_ref"],
                "eval_final_tier_dist_5": ev_last["tier_dist_5"],
                "train_mean_kl": round(float(np.mean([s["kl_from_ref"] for s in arm_rec["step_logs"]])), 6),
                "train_mean_graded": round(float(np.mean([s["graded_reward"] for s in arm_rec["step_logs"]])), 5),
                "plr_master": round(final_plr["plr_master"], 4),
                "plr_bf16": round(final_plr["plr_bf16"], 4),
                "cum_path_len_master": round(final_plr["cum_path_len_master"], 6),
                "net_disp_master": round(final_plr["net_disp_master"], 6),
                "mean_step_cos_probe": round(float(np.mean(cos_vals)), 5) if cos_vals else None,
                "matched_rollout_checkpoint": arm_rec["matched_rollout_checkpoint"],
                "zero_adv_steps": zero_adv_steps,
                "nan_steps": nan_steps,
            }
            total_nan_a += nan_steps
            if is_smoke:
                assert nan_steps == 0, f"Smoke NaN in ({g_key}, {spec.name})"
            # Incremental save after EVERY (G, arm)!
            atomic_write_json(out_path, receipt)

            del opt
            gc.collect()
            if device.type == "cuda":
                torch.cuda.empty_cache()

        g_rec["status"] = "completed"
        g_rec["runtime_seconds"] = round(time.perf_counter() - t_g, 2)
        atomic_write_json(out_path, receipt)

    # Assemble clean equal-step AND matched-rollout-budget comparison tables between G_min and G_max
    matched_comparisons: dict[str, Any] = {}
    g_lo_k = f"G={g_min}"
    g_hi_k = f"G={g_max}"
    if g_min != g_max and g_lo_k in part_a_rec["by_G"] and g_hi_k in part_a_rec["by_G"]:
        eq_step_arms: dict[str, Any] = {}
        eq_roll_arms: dict[str, Any] = {}
        ms_hi = part_a_rec["by_G"][g_hi_k].get("matched_rollout_step")
        for spec in arms_use:
            if spec.name in part_a_rec["by_G"][g_lo_k]["arms"] and spec.name in part_a_rec["by_G"][g_hi_k]["arms"]:
                s_lo = part_a_rec["by_G"][g_lo_k]["arms"][spec.name]["summary"]
                s_hi = part_a_rec["by_G"][g_hi_k]["arms"][spec.name]["summary"]
                eq_step_arms[spec.name] = {
                    g_lo_k: {
                        "step": steps,
                        "completions": s_lo["total_completions_seen"],
                        "eval_graded": s_lo["eval_final_graded"],
                        "eval_pass1": s_lo["eval_final_pass1"],
                        "eval_len": s_lo["eval_final_len"],
                        "eval_kl": s_lo["eval_final_kl"],
                        "plr_master": s_lo["plr_master"],
                    },
                    g_hi_k: {
                        "step": steps,
                        "completions": s_hi["total_completions_seen"],
                        "eval_graded": s_hi["eval_final_graded"],
                        "eval_pass1": s_hi["eval_final_pass1"],
                        "eval_len": s_hi["eval_final_len"],
                        "eval_kl": s_hi["eval_final_kl"],
                        "plr_master": s_hi["plr_master"],
                    },
                }
                ckpt_hi = part_a_rec["by_G"][g_hi_k]["arms"][spec.name].get("matched_rollout_checkpoint")
                if ckpt_hi is not None:
                    eq_roll_arms[spec.name] = {
                        g_lo_k: {
                            "step": steps,
                            "completions": s_lo["total_completions_seen"],
                            "eval_graded": s_lo["eval_final_graded"],
                            "eval_pass1": s_lo["eval_final_pass1"],
                            "eval_len": s_lo["eval_final_len"],
                            "eval_kl": s_lo["eval_final_kl"],
                            "plr_master": s_lo["plr_master"],
                        },
                        g_hi_k: {
                            "step": ckpt_hi["step"],
                            "completions": ckpt_hi["cumulative_completions"],
                            "eval_graded": ckpt_hi["eval_graded_reward"],
                            "eval_pass1": ckpt_hi["eval_pass_at_1"],
                            "eval_len": ckpt_hi["eval_mean_length"],
                            "eval_kl": ckpt_hi["eval_kl_from_ref"],
                            "plr_master": ckpt_hi["plr_master"],
                        },
                    }
        matched_comparisons["equal_step"] = {
            "steps": steps,
            "prompts_per_step": b_prompts,
            "unique_prompts": steps * b_prompts,
            "arms": eq_step_arms,
        }
        if eq_roll_arms and ms_hi is not None:
            matched_comparisons["matched_rollout_budget"] = {
                "G_small": g_min,
                "G_small_step": steps,
                "G_large": g_max,
                "G_large_step": ms_hi,
                "matched_total_completions": steps * b_prompts * g_min,
                "arms": eq_roll_arms,
            }
    part_a_rec["matched_comparisons"] = matched_comparisons

    part_a_rec["total_nan_steps"] = total_nan_a
    part_a_rec["status"] = "completed"
    part_a_rec["runtime_seconds"] = round(time.perf_counter() - t_part_a, 2)
    atomic_write_json(out_path, receipt)
    return part_a_rec, probe_rollout_pack, trained_probe_state


# =============================================================================
# 7. Part B: Direct Frozen-Policy `lm_head` LoRA-Subspace Exact Autograd Curl
#    & Real Layer-27 SwiGLU/`lm_head` Optimizer-Split Check (`G=8` vs `G=32`)
# =============================================================================


def _compositions_4(n: int) -> np.ndarray:
    """All nonnegative 4-tuples (m0, m1, m2, m3) summing to n. Size C(n+3, 3)."""
    rows = []
    for m0 in range(n + 1):
        rem0 = n - m0
        for m1 in range(rem0 + 1):
            rem1 = rem0 - m1
            m2 = np.arange(rem1 + 1, dtype=np.int32)
            m3 = rem1 - m2
            blk = np.empty((rem1 + 1, 4), dtype=np.int32)
            blk[:, 0] = m0
            blk[:, 1] = m1
            blk[:, 2] = m2
            blk[:, 3] = m3
            rows.append(blk)
    return np.vstack(rows)


def _build_exact_multinomial_f_table(
    G: int,
    R: np.ndarray,
    L: np.ndarray,
    arm: ArmSpecG4S1,
    eps: float = 1e-4,
    l_max_override: float | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Exact multinomial composition table `(m [K,4], log_mult_coeff [K], f [K,4])` matching Challenge.lean."""
    m = _compositions_4(G - 1)
    log_coeff = (
        LOG_FACT[G - 1]
        - LOG_FACT[m[:, 0]]
        - LOG_FACT[m[:, 1]]
        - LOG_FACT[m[:, 2]]
        - LOG_FACT[m[:, 3]]
    )
    K = m.shape[0]
    f = np.zeros((K, 4), dtype=np.float64)
    l_max = float(l_max_override) if l_max_override is not None else float(np.max(L))
    m_f = m.astype(np.float64)

    for i in range(4):
        n = m_f.copy()
        n[:, i] += 1.0
        r_bar = (n @ R) / float(G)
        r2_bar = (n @ (R * R)) / float(G)
        var_pop = np.maximum(0.0, r2_bar - r_bar * r_bar)
        l_bar = (n @ L) / float(G)

        if arm.adv_mode == "std_eps":
            adv = (R[i] - r_bar) / np.sqrt(var_pop + eps)
        elif arm.adv_mode == "exclusive_loo":
            loo_mean = (m_f @ R) / float(G - 1)
            adv = R[i] - loo_mean
        else:
            raise ValueError(arm.adv_mode)

        if arm.len_mode == "per_sample_invL":
            w = 1.0 / L[i]
        elif arm.len_mode == "batch_mean_len":
            w = 1.0 / l_bar
        elif arm.len_mode == "const_lmax":
            w = 1.0 / l_max
        else:
            raise ValueError(arm.len_mode)
        f[:, i] = w * adv
    return m, log_coeff, f


def _interp_first_crossing(
    traj_kl: list[float], traj_p: list[np.ndarray], target_kl: float
) -> tuple[np.ndarray, float]:
    """Linearly interpolate policy along trajectory at first crossing of target_kl."""
    for i in range(len(traj_kl) - 1):
        k0, k1 = traj_kl[i], traj_kl[i + 1]
        if (k0 <= target_kl <= k1) or (k1 <= target_kl <= k0):
            if abs(k1 - k0) < 1e-12:
                return traj_p[i], k0
            alpha = (target_kl - k0) / (k1 - k0)
            return (1.0 - alpha) * traj_p[i] + alpha * traj_p[i + 1], target_kl
    best_i = int(np.argmin([abs(k - target_kl) for k in traj_kl]))
    return traj_p[best_i], traj_kl[best_i]


def _gibbs_at_matched_kl(
    pi_ref_np: np.ndarray, R_np: np.ndarray, target_kl: float
) -> tuple[np.ndarray, float, float]:
    """Exact global Gibbs optimum maximizing mean_s E[R_s] subject to mean_s KL(p_s || pi_ref_s) = target_kl."""
    log_ref = np.log(np.clip(pi_ref_np, 1e-30, 1.0))

    def eval_inv_b(inv_b: float) -> tuple[np.ndarray, float, float]:
        logits = log_ref + inv_b * R_np
        logits = logits - logits.max(axis=-1, keepdims=True)
        e = np.exp(logits)
        p = e / e.sum(axis=-1, keepdims=True)
        kl = float(np.sum(p * (np.log(np.clip(p, 1e-30, 1.0)) - log_ref), axis=-1).mean())
        j_val = float(np.sum(p * R_np, axis=-1).mean())
        return p, kl, j_val

    if target_kl <= 1e-12:
        return eval_inv_b(0.0)
    lo, hi = 0.0, 1.0
    while eval_inv_b(hi)[1] < target_kl and hi < 250.0:
        hi *= 2.0
    for _ in range(60):
        mid = 0.5 * (lo + hi)
        if eval_inv_b(mid)[1] < target_kl:
            lo = mid
        else:
            hi = mid
    return eval_inv_b(0.5 * (lo + hi))


def _contact_determinant_4(R_4: Sequence[float], L_4: Sequence[float]) -> float:
    R = np.asarray(R_4, dtype=np.float64)
    L = np.maximum(1.0, np.asarray(L_4, dtype=np.float64))
    du = R[:3] / L[:3] - R[3] / L[3]
    dJ = R[:3] - R[3]
    dv = 1.0 / L[:3] - 1.0 / L[3]
    return float(abs(np.linalg.det(np.vstack([du, dJ, dv]))))


def _select_4_real_probe_rollouts(
    probe_pack: dict[str, Any],
    *,
    is_smoke: bool,
) -> tuple[list[int], list[float], list[float], dict[str, Any]]:
    """Select 4 real completions from pilot rollouts spanning 4 genuinely distinct lengths for Part B(i)."""
    roll = probe_pack.get("pilot_Gmax_roll", probe_pack["init_roll"])
    n_seq = len(roll["lengths"])
    lens = [int(x) for x in roll["lengths"]]
    R_4 = [0.0, 0.25, 0.50, 1.0]

    # Group rollout indices by unique length so we select 4 genuinely distinct real lengths
    by_len: dict[int, int] = {}
    for idx, lv in enumerate(lens):
        if lv not in by_len:
            by_len[lv] = idx
    uniq_lens = sorted(by_len.keys())

    use_empirical = False
    if len(uniq_lens) >= 4 and (float(uniq_lens[-1]) / max(1.0, float(uniq_lens[0]))) >= 2.5:
        pick_lens = [
            uniq_lens[0],
            uniq_lens[len(uniq_lens) // 3],
            uniq_lens[(2 * len(uniq_lens)) // 3],
            uniq_lens[-1],
        ]
        # Choose ordering (ascending vs descending) with larger normalized contact determinant
        cand_asc = [float(x) for x in pick_lens]
        cand_desc = list(reversed(cand_asc))
        det_asc = _contact_determinant_4(R_4, cand_asc)
        det_desc = _contact_determinant_4(R_4, cand_desc)
        if det_asc >= det_desc:
            L_cand, q_cand, det_cand = cand_asc, [by_len[int(x)] for x in pick_lens], det_asc
        else:
            L_cand, q_cand, det_cand = cand_desc, [by_len[int(x)] for x in reversed(pick_lens)], det_desc
        if det_cand * (float(np.mean(L_cand)) ** 2) >= 0.15:
            L_4, q_idx = L_cand, q_cand
            len_note = "exact_empirical_rollout_lengths"
            use_empirical = True

    if not use_empirical:
        # Tiny smoke rollouts (max_new_tokens=14) or near-collinear quantiles:
        # keep the 4 real rollout hidden states & token IDs, and assign realistic 1:2:4:8 length spread!
        order = sorted(range(n_seq), key=lambda idx: (lens[idx], idx))
        q_idx = [
            order[0],
            order[len(order) // 3],
            order[(2 * len(order)) // 3],
            order[-1],
        ]
        base_l = max(4.0, round(float(np.min(lens)) * 0.5, 1)) if is_smoke else 48.0
        L_4 = [round(base_l * m, 2) for m in (1.0, 2.0, 4.0, 8.0)]
        len_note = "real_rollout_hidden_states_with_1_2_4_8_length_profile"

    return q_idx, R_4, L_4, {
        "roll": roll,
        "len_source": len_note,
        "contact_det": _contact_determinant_4(R_4, L_4),
    }


def _extract_lm_head_lora_probe_tensors(
    model: nn.Module,
    roll: dict[str, Any],
    sel_indices: list[int],
    L_4: list[float],
    *,
    d_lora: int,
    max_pos_per_seq: int,
    device: torch.device,
    seed: int,
) -> dict[str, Any]:
    """Extract REAL `Qwen2.5-1.5B` post-norm hidden states `H_k` & full-vocab `lm_head` base logits in FP64."""
    model.eval()
    packed_ids = roll["packed_ids"][sel_indices].to(device)
    packed_attn = roll["packed_attn"][sel_indices].to(device)
    pos_ids = roll["position_ids"][sel_indices].to(device)
    rmask = roll["rmask"][sel_indices].to(device)

    with torch.no_grad():
        inp = packed_ids[:, :-1]
        tgt = packed_ids[:, 1:]
        attn = packed_attn[:, :-1]
        out = model(
            input_ids=inp,
            attention_mask=attn,
            position_ids=pos_ids,
            use_cache=False,
            output_hidden_states=True,
        )
        h_last = out.hidden_states[-1]  # [4, T-1, d_model] (post-norm, verified exact input to lm_head!)
        w_lm = model.lm_head.weight.detach()  # [V, d_model]
        vocab_size, d_model = int(w_lm.shape[0]), int(w_lm.shape[1])

        H_list: list[torch.Tensor] = []
        Y_list: list[torch.Tensor] = []
        base_logits_list: list[torch.Tensor] = []
        scale_factors: list[float] = []

        for k in range(4):
            act_pos = (rmask[k] > 0.5).nonzero(as_tuple=False).squeeze(-1)
            if act_pos.numel() == 0:
                act_pos = torch.tensor([0], dtype=torch.long, device=device)
            if act_pos.numel() > max_pos_per_seq:
                lin = torch.linspace(0, act_pos.numel() - 1, max_pos_per_seq, device=device).long()
                act_pos = act_pos[lin]
            h_k = h_last[k, act_pos, :].detach().float()  # [M_k, d_model]
            y_k = tgt[k, act_pos].detach().long()  # [M_k]
            # Exact full-vocab base logits computed cleanly without copying W_lm to FP64
            base_lg = (h_k @ w_lm.float().T).double()  # [M_k, V]
            H_list.append(h_k.double())
            Y_list.append(y_k)
            base_logits_list.append(base_lg)
            scale_factors.append(float(L_4[k]) / float(act_pos.numel()))

        # Construct orthonormal real LoRA subspace A [d_lora, d_model] from real SVD of H_k
        H_stack = torch.cat(H_list, dim=0)  # [M_tot, d_model]
        _, _, vh = torch.linalg.svd(H_stack, full_matrices=False)
        if vh.shape[0] >= d_lora:
            A_mat = vh[:d_lora].clone()
        else:
            gen = torch.Generator(device="cpu").manual_seed(seed + 4242)
            pad_r = torch.randn((d_lora, d_model), generator=gen, dtype=torch.float64).to(device)
            comb = torch.cat([vh, pad_r], dim=0)[:d_lora]
            A_mat, _ = torch.linalg.qr(comb.T)
            A_mat = A_mat.T[:d_lora].contiguous()

        # Construct orthonormal real vocab basis B [d_lora, V] aligned with real completion tokens + top logits
        B_raw = torch.zeros((d_lora, vocab_size), dtype=torch.float64, device=device)
        for k in range(min(4, d_lora)):
            for tid in Y_list[k].tolist():
                B_raw[k, int(tid)] += 1.0
            # Ensure non-zero distinct support even if two short smoke seqs share tokens
            top_v = base_logits_list[k].mean(dim=0).topk(min(8, vocab_size)).indices.tolist()
            B_raw[k, int(top_v[k % len(top_v)])] += 0.5
        gen_b = torch.Generator(device="cpu").manual_seed(seed + 7331)
        for j in range(4, d_lora):
            # Contrast across top-32 active vocab tokens so rank is guaranteed full
            mean_lg = torch.stack([bl.mean(dim=0) for bl in base_logits_list], dim=0).mean(dim=0)
            top_k = mean_lg.topk(min(32, vocab_size)).indices
            w_rand = torch.randn((top_k.numel(),), generator=gen_b, dtype=torch.float64).to(device)
            B_raw[j, top_k] = w_rand
        # Tiny seeded jitter on a few columns prevents exact collinearity in tiny vocab smoke tests
        B_raw += 1e-3 * torch.randn((d_lora, vocab_size), generator=gen_b, dtype=torch.float64).to(device)
        Q_b, _ = torch.linalg.qr(B_raw.T)  # [V, d_lora]
        B_mat = Q_b.T.contiguous()  # [d_lora, V]

        # Precompute hidden projections proj_a_k = H_k @ A^T ([M_k, d_lora])
        proj_a_list = [h_k @ A_mat.T for h_k in H_list]
        # Scale B_mat slightly so sequence-summed logit Jacobian has clean O(1) entries
        mean_h_norm = float(torch.stack([pa.norm() for pa in proj_a_list]).mean().item())
        mean_scale = float(np.mean(scale_factors))
        lora_gain = 1.0 / max(mean_h_norm * mean_scale * 0.25, 1e-3)
        B_mat = B_mat * lora_gain

    return {
        "vocab_size": vocab_size,
        "d_model": d_model,
        "d_lora": d_lora,
        "Y_list": Y_list,
        "base_logits_list": base_logits_list,
        "proj_a_list": proj_a_list,
        "scale_factors": scale_factors,
        "B_mat": B_mat,
    }


def _run_exact_lm_head_autograd_curl_on_model(
    model: nn.Module,
    probe_tensors: dict[str, Any],
    *,
    g_values: list[int],
    R_4: list[float],
    L_4: list[float],
    p_eval: list[float],
    p_ref: list[float],
    beta_kl_eval: float,
    device: torch.device,
    do_fd_check: bool = True,
) -> dict[str, Any]:
    """Direct FP64 second-order PyTorch autograd curl `C = J - J^T` & Frobenius 3-form `||omega ^ d omega||_F`
    on real `Qwen2.5-1.5B` full-vocabulary `lm_head` LoRA subspace `u in R^d`!
    """
    del model
    d = int(probe_tensors["d_lora"])
    Y_list = probe_tensors["Y_list"]
    base_logits_list = probe_tensors["base_logits_list"]
    proj_a_list = probe_tensors["proj_a_list"]
    scale_factors = probe_tensors["scale_factors"]
    B_mat = probe_tensors["B_mat"]

    p_eval_t = torch.tensor(p_eval, dtype=torch.float64, device=device)
    p_ref_t = torch.tensor(p_ref, dtype=torch.float64, device=device)
    log_p_ref_t = torch.log(p_ref_t)

    def _raw_seq_lp(u: torch.Tensor) -> torch.Tensor:
        out_s: list[torch.Tensor] = []
        for k in range(4):
            coeff = proj_a_list[k] * u.unsqueeze(0)  # [M_k, d]
            logits_k = base_logits_list[k] + (coeff @ B_mat)  # [M_k, V] exact full-vocab!
            log_z = torch.logsumexp(logits_k, dim=-1)
            tgt_lg = logits_k.gather(-1, Y_list[k].unsqueeze(-1)).squeeze(-1)
            lp_k = (tgt_lg - log_z).sum() * scale_factors[k]
            out_s.append(lp_k)
        return torch.stack(out_s, dim=0)

    with torch.no_grad():
        lp0 = _raw_seq_lp(torch.zeros(d, dtype=torch.float64, device=device))
        z_offset = torch.log(p_eval_t) - lp0

    def eval_s(u: torch.Tensor) -> torch.Tensor:
        return _raw_seq_lp(u) + z_offset

    # Verify full rank 3 of centered sequence log-likelihood Jacobian ds/du on Delta^3
    u_chk = torch.zeros(d, dtype=torch.float64, device=device, requires_grad=True)
    s_chk = eval_s(u_chk)
    jac_s = torch.stack(
        [torch.autograd.grad(s_chk[k], u_chk, retain_graph=(k < 3))[0] for k in range(4)], dim=0
    )  # [4, d]
    jac_s_centered = jac_s[:3] - jac_s[3:4]
    sv_js = torch.linalg.svdvals(jac_s_centered).detach().cpu().tolist()
    assert sv_js[2] > 1e-5, f"lm_head LoRA subspace Jacobian collapsed on Delta^3: sv={sv_js}"

    R_np = np.asarray(R_4, dtype=np.float64)
    L_np = np.asarray(L_4, dtype=np.float64)
    R_t = torch.tensor(R_np, dtype=torch.float64, device=device)
    L_t = torch.tensor(L_np, dtype=torch.float64, device=device)
    l_max_f = float(np.max(L_np))
    results_by_G: dict[str, Any] = {}
    max_fd_err = 0.0

    def _measure_from_field_fn(field_fn) -> tuple[dict[str, float], torch.Tensor]:
        u0 = torch.zeros(d, dtype=torch.float64, device=device, requires_grad=True)
        F0 = field_fn(u0)
        J_cols = []
        for b in range(d):
            (jb,) = torch.autograd.grad(F0[b], u0, retain_graph=(b < d - 1))
            J_cols.append(jb)
        J = torch.stack(J_cols, dim=1)  # J[a, b] = d F_b / d u_a
        curl = J - J.T
        om_norm = float(F0.detach().norm().item())
        j_frob = float(J.detach().norm().item())
        c_frob = float(curl.detach().norm().item())
        rel_c = c_frob / max(j_frob, 1e-30)
        c_over_om = c_frob / max(om_norm, 1e-30)

        # Exact Frobenius 3-form norm ||omega ^ d omega||_F across all C(d, 3) triples
        f3_sq = 0.0
        F_np = F0.detach().cpu().numpy()
        C_np = curl.detach().cpu().numpy()
        for a in range(d):
            for b in range(a + 1, d):
                for c_i in range(b + 1, d):
                    val = F_np[a] * C_np[b, c_i] + F_np[b] * C_np[c_i, a] + F_np[c_i] * C_np[a, b]
                    f3_sq += val * val
        frob3_norm = math.sqrt(max(0.0, f3_sq))
        frob3_over_om3 = frob3_norm / max(om_norm ** 3, 1e-30)
        return (
            {
                "norm_omega": round(om_norm, 10),
                "jac_frob": round(j_frob, 10),
                "curl_frob": float(f"{c_frob:.10e}"),
                "rel_curl": float(f"{rel_c:.10e}"),
                "curl_over_norm_omega": float(f"{c_over_om:.10e}"),
                "frob3_norm": float(f"{frob3_norm:.10e}"),
                "frob3_over_norm_omega_cubed": float(f"{frob3_over_om3:.10e}"),
            },
            curl.detach(),
        )

    for G in g_values:
        g_key = f"G={G}"
        arm_out: dict[str, Any] = {}
        for arm in ARMS_G4_S1:
            m_np, log_c_np, f_np = _build_exact_multinomial_f_table(G, R_np, L_np, arm, eps=1e-4)
            m_t = torch.tensor(m_np, dtype=torch.float64, device=device)
            log_c_t = torch.tensor(log_c_np, dtype=torch.float64, device=device)
            f_t = torch.tensor(f_np, dtype=torch.float64, device=device)

            def _field_F(u: torch.Tensor, bk: float, m_t_=m_t, log_c_t_=log_c_t, f_t_=f_t) -> torch.Tensor:
                s_u = eval_s(u)
                log_p = F.log_softmax(s_u, dim=0)
                p = log_p.exp()
                P = torch.exp(log_c_t_ + m_t_ @ log_p)
                c = P @ f_t_
                if bk > 0.0:
                    c = c - bk * (log_p - log_p_ref_t)
                g_s = p * (c - torch.dot(p, c))
                (grad_u,) = torch.autograd.grad(s_u, u, grad_outputs=g_s, create_graph=True)
                return grad_u

            m_pg, curl_pg = _measure_from_field_fn(lambda u: _field_F(u, 0.0))
            entry: dict[str, Any] = {"pure_pg": m_pg}
            if beta_kl_eval > 0.0:
                m_kl, _ = _measure_from_field_fn(lambda u: _field_F(u, beta_kl_eval))
                entry["with_beta_kl"] = m_kl

            # Independent central finite-difference verification on first G for std_grpo_invL & batch_mean_len_loo
            if do_fd_check and G == g_values[0] and arm.name in ("std_grpo_invL", "batch_mean_len_loo"):
                h_fd = 1e-6
                J_fd = torch.zeros((d, d), dtype=torch.float64, device=device)
                for a in range(d):
                    e_a = torch.zeros(d, dtype=torch.float64, device=device)
                    e_a[a] = h_fd
                    up = e_a.clone().requires_grad_(True)
                    um = (-e_a).clone().requires_grad_(True)
                    Fp = _field_F(up, 0.0).detach()
                    Fm = _field_F(um, 0.0).detach()
                    J_fd[a, :] = (Fp - Fm) / (2.0 * h_fd)
                curl_fd = J_fd - J_fd.T
                fd_err = float((curl_pg - curl_fd).abs().max().item())
                max_fd_err = max(max_fd_err, fd_err)
                entry["fd_verify_max_err"] = float(f"{fd_err:.2e}")
                assert fd_err < 1e-5, f"Autograd vs FD curl mismatch on {arm.name}: {fd_err}"

            arm_out[arm.name] = entry
        results_by_G[g_key] = arm_out

    # Exact G -> inf asymptotic pullback on the SAME real Qwen2.5-1.5B lm_head LoRA subspace!
    arm_inf_out: dict[str, Any] = {}
    for arm in ARMS_G4_S1:
        def _field_F_inf(u: torch.Tensor, bk: float, arm_=arm) -> torch.Tensor:
            s_u = eval_s(u)
            log_p = F.log_softmax(s_u, dim=0)
            p = log_p.exp()
            J_val = torch.dot(p, R_t)
            Var_val = torch.dot(p, (R_t - J_val) ** 2)
            mL_val = torch.dot(p, L_t)
            if arm_.adv_mode == "std_eps":
                adv = (R_t - J_val) / torch.sqrt(Var_val + 1e-4)
            else:
                adv = R_t - J_val
            if arm_.len_mode == "per_sample_invL":
                c = adv / L_t
            elif arm_.len_mode == "batch_mean_len":
                c = adv / mL_val
            else:
                c = adv / l_max_f
            if bk > 0.0:
                c = c - bk * (log_p - log_p_ref_t)
            g_s = p * (c - torch.dot(p, c))
            (grad_u,) = torch.autograd.grad(s_u, u, grad_outputs=g_s, create_graph=True)
            return grad_u

        m_inf_pg, _ = _measure_from_field_fn(lambda u: _field_F_inf(u, 0.0))
        ent_inf: dict[str, Any] = {"pure_pg": m_inf_pg}
        if beta_kl_eval > 0.0:
            m_inf_kl, _ = _measure_from_field_fn(lambda u: _field_F_inf(u, beta_kl_eval))
            ent_inf["with_beta_kl"] = m_inf_kl
        arm_inf_out[arm.name] = ent_inf
    results_by_G["G=inf"] = arm_inf_out

    # Compute exact G_large / G_small retention ratios & G=inf asymptotes across all 4 arms
    g_lo_k = f"G={min(g_values)}"
    g_hi_k = f"G={max(g_values)}"
    ratios: dict[str, Any] = {}
    for arm in ARMS_G4_S1:
        lo = results_by_G[g_lo_k][arm.name]["pure_pg"]
        hi = results_by_G[g_hi_k][arm.name]["pure_pg"]
        inf_m = results_by_G["G=inf"][arm.name]["pure_pg"]
        ratios[arm.name] = {
            "curl_frob_G_small": lo["curl_frob"],
            "curl_frob_G_large": hi["curl_frob"],
            "curl_frob_G_inf": inf_m["curl_frob"],
            "curl_frob_ratio_large_over_small": (
                round(hi["curl_frob"] / lo["curl_frob"], 5) if lo["curl_frob"] > 1e-12 else 0.0
            ),
            "frob3_ratio_G_small": lo["frob3_over_norm_omega_cubed"],
            "frob3_ratio_G_large": hi["frob3_over_norm_omega_cubed"],
            "frob3_ratio_G_inf": inf_m["frob3_over_norm_omega_cubed"],
            "frob3_ratio_large_over_small": (
                round(hi["frob3_over_norm_omega_cubed"] / lo["frob3_over_norm_omega_cubed"], 5)
                if lo["frob3_over_norm_omega_cubed"] > 1e-12
                else 0.0
            ),
        }

    return {
        "d_lora": d,
        "vocab_size": probe_tensors["vocab_size"],
        "d_model": probe_tensors["d_model"],
        "R_4": R_4,
        "L_4": L_4,
        "p_eval": p_eval,
        "p_ref": p_ref,
        "beta_kl_eval": beta_kl_eval,
        "jac_s_centered_svdvals": [round(x, 6) for x in sv_js],
        "max_autograd_vs_fd_err": float(f"{max_fd_err:.2e}") if do_fd_check else None,
        "by_G": results_by_G,
        "scaling_ratios_G_large_over_G_small": ratios,
    }


class RealQwenLayer27SubspaceHead(nn.Module):
    """Real `Qwen2.5-1.5B` Layer-27 SwiGLU 2D subspace + real `lm_head` projection for exact optimizer split."""

    def __init__(
        self,
        gate_init: torch.Tensor,
        up_init: torch.Tensor,
        down_init: torch.Tensor,
        head_init: torch.Tensor,
        z_offset: torch.Tensor,
        residual_scale: float = 0.25,
    ) -> None:
        super().__init__()
        self.mlp_gate_proj = nn.Parameter(gate_init.clone())
        self.mlp_up_proj = nn.Parameter(up_init.clone())
        self.mlp_down_proj = nn.Parameter(down_init.clone())
        self.lm_head_proj = nn.Parameter(head_init.clone())
        self.lm_head_bias = nn.Parameter(torch.zeros(head_init.shape[0], dtype=head_init.dtype, device=head_init.device))
        self.register_buffer("z_offset", z_offset.clone())
        self.residual_scale = float(residual_scale)

    def forward(self, h_prompts: torch.Tensor) -> torch.Tensor:
        gate = F.silu(F.linear(h_prompts, self.mlp_gate_proj))
        up = F.linear(h_prompts, self.mlp_up_proj)
        h_out = h_prompts + self.residual_scale * F.linear(gate * up, self.mlp_down_proj)
        return F.linear(h_out, self.lm_head_proj, self.lm_head_bias) + self.z_offset


def _make_part_b_optimizer(module: nn.Module, opt_name: str, lr: float) -> Any:
    named = list(module.named_parameters())
    if opt_name == "AdamW":
        return FP32MasterAdamW(named, lr=lr, betas=(0.9, 0.999), weight_decay=0.0)
    if opt_name == "RMSProp":
        return FP32MasterAdamW(named, lr=lr, betas=(0.0, 0.999), weight_decay=0.0)
    if opt_name == "Muon":
        # Lower Muon 2D LR vs auxiliary lm_head AdamW LR matches Moonlight RMS step on residual SwiGLU
        return MuonHybrid(
            named,
            lr=0.15 * lr,
            adam_lr=lr,
            momentum=0.85,
            nesterov=True,
            ns_steps=5,
            weight_decay=0.0,
        )
    raise ValueError(opt_name)


def run_part_b_ii_optimizer_split(
    model: nn.Module,
    tokenizer: Any,
    eval_recs: list[dict[str, Any]],
    *,
    g_values: list[int],
    pad_id: int,
    device: torch.device,
    is_smoke: bool,
    seed: int,
) -> dict[str, Any]:
    """Exact-expectation `{4 arms} x {AdamW, RMSProp, Muon}` at `G = 8` & `G = 32` directly on
    real `Qwen2.5-1.5B` hidden states + Layer-27 SwiGLU 2D weights + `lm_head`!
    """
    t0 = time.perf_counter()
    model.eval()
    n_prompts = 4
    r_sub = 16 if is_smoke else 64
    opt_steps = 160 if is_smoke else 320

    # Extract 4 real prompt last-token hidden states from frozen Qwen2.5-1.5B
    with torch.no_grad():
        if is_smoke:
            rng = torch.Generator(device="cpu").manual_seed(seed + 888)
            in_ids = torch.randint(3, 30, (n_prompts, 8), generator=rng, dtype=torch.long).to(device)
            in_attn = torch.ones_like(in_ids)
            pos_ids = torch.arange(8, dtype=torch.long, device=device).unsqueeze(0).expand(n_prompts, -1)
            cand_ids = torch.tensor([4, 8, 12, 16], dtype=torch.long, device=device)
        else:
            prev_side = getattr(tokenizer, "padding_side", "left")
            tokenizer.padding_side = "right"
            enc = tokenizer([r["prompt"] for r in eval_recs[:n_prompts]], return_tensors="pt", padding=True).to(device)
            tokenizer.padding_side = prev_side
            in_ids = enc["input_ids"]
            in_attn = enc["attention_mask"]
            pos_ids = torch.arange(in_ids.shape[1], dtype=torch.long, device=device).unsqueeze(0).expand(n_prompts, -1)
            cand_ids = torch.tensor([16, 17, 18, 19], dtype=torch.long, device=device)

        out = model(
            input_ids=in_ids,
            attention_mask=in_attn,
            position_ids=pos_ids,
            use_cache=False,
            output_hidden_states=True,
        )
        h_all = out.hidden_states[-1]  # [S, T, d_model]
        last_idx = (in_attn.sum(dim=-1) - 1).clamp(min=0)
        h_prompts = torch.stack([h_all[s, last_idx[s], :] for s in range(n_prompts)], dim=0).detach().float()
        h_prompts = h_prompts / h_prompts.norm(dim=-1, keepdim=True).clamp(min=1e-6)

        last_mlp = model.model.layers[-1].mlp
        r_use = min(r_sub, int(last_mlp.gate_proj.weight.shape[0]))
        gate_w0 = last_mlp.gate_proj.weight[:r_use, :].detach().float().clone()
        up_w0 = last_mlp.up_proj.weight[:r_use, :].detach().float().clone()
        down_w0 = last_mlp.down_proj.weight[:, :r_use].detach().float().clone()
        head_w0 = model.lm_head.weight[cand_ids, :].detach().float().clone()

    # 4-prompt multi-length graded setup (2 short-CoT + 2 long-CoT, 4 distinct graded tiers [0.0, 0.25, 0.50, 1.0])
    R_np = np.array([[0.0, 0.25, 0.50, 1.0]] * n_prompts, dtype=np.float64)
    L_np = np.array(
        [
            [1.0, 1.5, 2.5, 4.0],
            [1.0, 2.0, 3.0, 4.0],
            [1.0, 2.0, 4.0, 14.0],
            [1.0, 2.0, 6.0, 16.0],
        ],
        dtype=np.float64,
    )
    l_max_global = float(np.max(L_np))  # STRICT global constant L_max across all prompts (Dr. GRPO!)
    pi_ref_np = np.array(
        [
            [0.56, 0.26, 0.14, 0.04],
            [0.60, 0.24, 0.12, 0.04],
            [0.68, 0.20, 0.095, 0.025],
            [0.72, 0.18, 0.080, 0.020],
        ],
        dtype=np.float64,
    )
    log_pi_ref_np = np.log(pi_ref_np)

    # Compute exact z_offset so initial logits give pi_ref_np identically at theta_0
    with torch.no_grad():
        tmp_head = RealQwenLayer27SubspaceHead(
            gate_w0, up_w0, down_w0, head_w0, torch.zeros((n_prompts, 4), dtype=torch.float32, device=device)
        ).to(device)
        z_raw0 = tmp_head(h_prompts)
        z_offset = torch.tensor(log_pi_ref_np, dtype=torch.float32, device=device) - z_raw0
        del tmp_head

    def _fresh_head() -> RealQwenLayer27SubspaceHead:
        return RealQwenLayer27SubspaceHead(gate_w0, up_w0, down_w0, head_w0, z_offset).to(device)

    # Interior KL regime (~1.3-1.9 nats): alpha_pg matched at Step 0 + beta_kl = 0.075
    beta_kl_opt = 0.075
    optimizers = ("AdamW", "RMSProp", "Muon")

    # 1-shot LR calibration matching Step-1 logit displacement across AdamW / RMSProp / Muon on exact_loo_const_len
    target_dz = 0.35
    cal_lrs: dict[str, float] = {}
    m_cal, lc_cal, f_cal = _build_exact_multinomial_f_table(
        g_values[-1], R_np[0], L_np[0], ARM_MAP_G4_S1["exact_loo_const_len"], l_max_override=l_max_global
    )
    for opt_name in optimizers:
        head = _fresh_head()
        trial_lr = 5e-3 if is_smoke else 2.0e-3
        opt_c = _make_part_b_optimizer(head, opt_name, trial_lr)
        z0 = head(h_prompts)
        p0_np = F.softmax(z0, dim=-1).detach().cpu().numpy().astype(np.float64)
        gz = np.zeros_like(p0_np)
        for s in range(n_prompts):
            P_s = np.exp(lc_cal + m_cal @ np.log(np.clip(p0_np[s], 1e-30, 1.0)))
            c_s = P_s @ f_cal
            gz[s] = p0_np[s] * (c_s - float(np.dot(p0_np[s], c_s)))
        gz = gz / max(float(np.linalg.norm(gz)), 1e-12)
        loss_c = -(z0 * torch.tensor(gz, dtype=torch.float32, device=device)).sum() / float(n_prompts)
        opt_c.zero_grad(set_to_none=True)
        loss_c.backward()
        opt_c.step()
        with torch.no_grad():
            z1 = head(h_prompts)
            dz = float((z1 - z0.detach()).norm().item())
        cal_lrs[opt_name] = float(max(1e-5, min(5e-2, trial_lr * (target_dz / max(dz, 1e-6)))))
        del head, opt_c

    results_by_G: dict[str, Any] = {}
    for G in g_values:
        g_key = f"G={G}"
        arm_res: dict[str, Any] = {}
        for arm in ARMS_G4_S1:
            # Precompute exact per-prompt multinomial tables with STRICT GLOBAL L_max for const_lmax arms!
            tables_s = [
                _build_exact_multinomial_f_table(G, R_np[s], L_np[s], arm, eps=1e-4, l_max_override=l_max_global)
                for s in range(n_prompts)
            ]

            def _eval_expected_logit_grad(p_arr: np.ndarray, alpha_pg: float) -> np.ndarray:
                gz_out = np.zeros_like(p_arr)
                for s in range(n_prompts):
                    m_s, lc_s, f_s = tables_s[s]
                    lp_s = np.log(np.clip(p_arr[s], 1e-30, 1.0))
                    P_s = np.exp(lc_s + m_s @ lp_s)
                    c_s = alpha_pg * (P_s @ f_s) - beta_kl_opt * (lp_s - log_pi_ref_np[s])
                    gz_out[s] = p_arr[s] * (c_s - float(np.dot(p_arr[s], c_s)))
                return gz_out

            # Match initial logit gradient norm at pi_ref across all 4 arms (zero scale confound!)
            # Targets interior KL ~ 1.3-2.2 nats on exact_loo_const_len (far from corner saturation)
            g0_raw = _eval_expected_logit_grad(pi_ref_np, alpha_pg=1.0)
            alpha_pg = 0.08 / max(float(np.linalg.norm(g0_raw)), 1e-12)

            per_opt: dict[str, Any] = {}
            p_finals: dict[str, np.ndarray] = {}
            kl_finals: dict[str, float] = {}
            traj_kls: dict[str, list[float]] = {}
            traj_ps: dict[str, list[np.ndarray]] = {}
            for opt_name in optimizers:
                head = _fresh_head()
                opt = _make_part_b_optimizer(head, opt_name, cal_lrs[opt_name])
                th0 = torch.cat([p.detach().float().reshape(-1) for p in head.parameters()]).clone()
                th_prev = th0.clone()
                path_len = 0.0
                last_gn = 0.0
                p_cur = pi_ref_np.copy()
                t_kl = [0.0]
                t_p = [pi_ref_np.copy()]

                for st in range(opt_steps):
                    cos_mult = 0.08 + 0.92 * 0.5 * (1.0 + math.cos(math.pi * st / max(1, opt_steps - 1)))
                    cur_lr = cal_lrs[opt_name] * cos_mult
                    if opt_name == "Muon":
                        opt.lr = 0.15 * cur_lr
                        opt.adam_aux.lr = cur_lr
                    else:
                        opt.lr = cur_lr

                    z = head(h_prompts)
                    p_cur = F.softmax(z, dim=-1).detach().cpu().numpy().astype(np.float64)
                    gz = _eval_expected_logit_grad(p_cur, alpha_pg=alpha_pg)
                    last_gn = float(np.linalg.norm(gz))
                    if last_gn < 5e-5:
                        break
                    loss = -(z * torch.tensor(gz, dtype=torch.float32, device=device)).sum() / float(n_prompts)
                    opt.zero_grad(set_to_none=True)
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(head.parameters(), 5.0)
                    opt.step()

                    th_now = torch.cat([p.detach().float().reshape(-1) for p in head.parameters()])
                    path_len += float((th_now - th_prev).norm().item())
                    th_prev = th_now
                    with torch.no_grad():
                        p_after = F.softmax(head(h_prompts), dim=-1).detach().cpu().numpy().astype(np.float64)
                        kl_after = float(
                            np.sum(p_after * (np.log(np.clip(p_after, 1e-30, 1.0)) - log_pi_ref_np), axis=-1).mean()
                        )
                    t_kl.append(kl_after)
                    t_p.append(p_after)

                with torch.no_grad():
                    p_fin = F.softmax(head(h_prompts), dim=-1).detach().cpu().numpy().astype(np.float64)
                p_finals[opt_name] = p_fin
                kl_fin = float(
                    np.sum(p_fin * (np.log(np.clip(p_fin, 1e-30, 1.0)) - log_pi_ref_np), axis=-1).mean()
                )
                kl_finals[opt_name] = kl_fin
                traj_kls[opt_name] = t_kl
                traj_ps[opt_name] = t_p
                j_fin = float(np.sum(p_fin * R_np, axis=-1).mean())
                p_star, _, j_star = _gibbs_at_matched_kl(pi_ref_np, R_np, kl_fin)
                dist_opt = float(np.linalg.norm(p_fin - p_star, axis=-1).mean())
                disp = float((th_prev - th0).norm().item())
                plr = path_len / max(disp, 1e-12)

                per_opt[opt_name] = {
                    "J_final": round(j_fin, 5),
                    "KL_final": round(kl_fin, 5),
                    "J_star_matched_kl": round(j_star, 5),
                    "J_suboptimality_gap_matched_kl": round(j_star - j_fin, 5),
                    "dist_to_matched_kl_global_opt": round(dist_opt, 5),
                    "path_length_ratio": round(plr, 4),
                    "final_logit_grad_norm": round(last_gn, 6),
                }
                del head, opt

            js = [per_opt[o]["J_final"] for o in optimizers]
            gaps = [per_opt[o]["J_suboptimality_gap_matched_kl"] for o in optimizers]
            dists = [per_opt[o]["dist_to_matched_kl_global_opt"] for o in optimizers]
            s_am = float(np.linalg.norm(p_finals["AdamW"] - p_finals["Muon"], axis=-1).mean())
            s_ar = float(np.linalg.norm(p_finals["AdamW"] - p_finals["RMSProp"], axis=-1).mean())
            s_mr = float(np.linalg.norm(p_finals["Muon"] - p_finals["RMSProp"], axis=-1).mean())

            # Trajectory-interpolated matched-KL optimizer split at 75% of min final KL (zero KL-progress confound!)
            kl_mid_am = 0.75 * min(kl_finals["AdamW"], kl_finals["Muon"])
            pA_m, _ = _interp_first_crossing(traj_kls["AdamW"], traj_ps["AdamW"], kl_mid_am)
            pM_m, _ = _interp_first_crossing(traj_kls["Muon"], traj_ps["Muon"], kl_mid_am)
            traj_s_am = float(np.linalg.norm(pA_m - pM_m, axis=-1).mean())

            kl_mid_ar = 0.75 * min(kl_finals["AdamW"], kl_finals["RMSProp"])
            pA_r, _ = _interp_first_crossing(traj_kls["AdamW"], traj_ps["AdamW"], kl_mid_ar)
            pR_r, _ = _interp_first_crossing(traj_kls["RMSProp"], traj_ps["RMSProp"], kl_mid_ar)
            traj_s_ar = float(np.linalg.norm(pA_r - pR_r, axis=-1).mean())

            arm_res[arm.name] = {
                "alpha_pg_matched": round(alpha_pg, 5),
                "optimizers": per_opt,
                "mean_J_suboptimality_gap_matched_kl": round(float(np.mean(gaps)), 5),
                "mean_dist_to_matched_kl_global_opt": round(float(np.mean(dists)), 5),
                "J_spread_across_optimizers": round(max(js) - min(js), 5),
                "policy_split_adamw_vs_muon": round(s_am, 5),
                "policy_split_adamw_vs_rmsprop": round(s_ar, 5),
                "policy_split_muon_vs_rmsprop": round(s_mr, 5),
                "max_policy_split": round(max(s_am, s_ar, s_mr), 5),
                "traj_split_adamw_vs_muon_matched_kl": round(traj_s_am, 5),
                "traj_split_adamw_vs_rmsprop_matched_kl": round(traj_s_ar, 5),
                "max_traj_split_matched_kl": round(max(traj_s_am, traj_s_ar), 5),
            }
        results_by_G[g_key] = arm_res

    return {
        "subspace": f"Real Layer-27 SwiGLU(r={r_use}) + lm_head(4) on {n_prompts} real prompts",
        "beta_kl": beta_kl_opt,
        "opt_steps": opt_steps,
        "calibrated_lrs": {k: round(v, 7) for k, v in cal_lrs.items()},
        "by_G": results_by_G,
        "runtime_seconds": round(time.perf_counter() - t0, 2),
    }


def run_part_b_frozen_policy_curl_and_split(
    model: nn.Module,
    ref_model: nn.Module,
    tokenizer: Any,
    eval_recs: list[dict[str, Any]],
    probe_pack: dict[str, Any],
    trained_state: dict[str, torch.Tensor] | None,
    *,
    g_values: list[int],
    beta_kl: float,
    pad_id: int,
    device: torch.device,
    is_smoke: bool,
    seed: int,
    receipt: dict[str, Any],
    out_path: Path,
) -> dict[str, Any]:
    """Run Part B(i) direct `lm_head` LoRA-subspace exact FP64 autograd curl & Part B(ii) optimizer split."""
    t0 = time.perf_counter()
    d_lora = 6
    max_pos = 8 if is_smoke else 16
    sel_indices, R_4, L_4, meta = _select_4_real_probe_rollouts(probe_pack, is_smoke=is_smoke)
    roll = meta["roll"]

    p_base = [0.40, 0.25, 0.20, 0.15]
    p_trained_shifted = [0.22, 0.23, 0.25, 0.30]

    # 1. Base frozen `ref_model` (`Qwen2.5-1.5B` at theta_0) exact autograd curl
    restore_model_from_ref(model, ref_model)
    base_tensors = _extract_lm_head_lora_probe_tensors(
        model, roll, sel_indices, L_4, d_lora=d_lora, max_pos_per_seq=max_pos, device=device, seed=seed
    )
    curl_base = _run_exact_lm_head_autograd_curl_on_model(
        model,
        base_tensors,
        g_values=g_values,
        R_4=R_4,
        L_4=L_4,
        p_eval=p_base,
        p_ref=p_base,
        beta_kl_eval=0.0,
        device=device,
        do_fd_check=True,
    )
    del base_tensors

    # 2. Trained checkpoint (or shifted interior policy on base if Part A skipped) with both pure PG & beta_KL=0.02
    if trained_state is not None:
        model.load_state_dict({k: v.to(device=device) for k, v in trained_state.items()})
        trained_label = f"trained_exact_loo_const_len_G{max(g_values)}"
    else:
        restore_model_from_ref(model, ref_model)
        trained_label = "base_ref_shifted_interior_eval"

    tr_tensors = _extract_lm_head_lora_probe_tensors(
        model, roll, sel_indices, L_4, d_lora=d_lora, max_pos_per_seq=max_pos, device=device, seed=seed + 11
    )
    curl_trained = _run_exact_lm_head_autograd_curl_on_model(
        model,
        tr_tensors,
        g_values=g_values,
        R_4=R_4,
        L_4=L_4,
        p_eval=p_trained_shifted,
        p_ref=p_base,
        beta_kl_eval=beta_kl,
        device=device,
        do_fd_check=False,
    )
    del tr_tensors

    # 3. Part B(ii): Exact-expectation Real Layer-27 SwiGLU + lm_head Optimizer Split (`AdamW`, `RMSProp`, `Muon`)
    restore_model_from_ref(model, ref_model)
    opt_split = run_part_b_ii_optimizer_split(
        model,
        tokenizer,
        eval_recs,
        g_values=g_values,
        pad_id=pad_id,
        device=device,
        is_smoke=is_smoke,
        seed=seed,
    )

    g_hi_k = f"G={max(g_values)}"
    print(
        f"\n[G4-S1 Part B(i) Exact Autograd Curl ({g_hi_k}, base lm_head LoRA d={d_lora})] "
        f"exact_loo={curl_base['by_G'][g_hi_k]['exact_loo_const_len']['pure_pg']['curl_frob']:.2e} | "
        f"batch_mean_len={curl_base['by_G'][g_hi_k]['batch_mean_len_loo']['pure_pg']['curl_frob']:.4e} "
        f"(ratio={curl_base['scaling_ratios_G_large_over_G_small']['batch_mean_len_loo']['curl_frob_ratio_large_over_small']:.3f}) | "
        f"std_invL={curl_base['by_G'][g_hi_k]['std_grpo_invL']['pure_pg']['curl_frob']:.4e} "
        f"(frob3_ratio={curl_base['scaling_ratios_G_large_over_G_small']['std_grpo_invL']['frob3_ratio_large_over_small']:.3f}) | "
        f"std_const={curl_base['by_G'][g_hi_k]['std_grpo_const_len']['pure_pg']['curl_frob']:.4e} "
        f"(frob3_ratio={curl_base['scaling_ratios_G_large_over_G_small']['std_grpo_const_len']['frob3_ratio_large_over_small']:.3f}) | "
        f"FD_err={curl_base['max_autograd_vs_fd_err']}",
        flush=True,
    )
    print(
        f"[G4-S1 Part B(ii) Real Layer-27+lm_head Opt Split ({g_hi_k})] "
        f"exact_loo gap={opt_split['by_G'][g_hi_k]['exact_loo_const_len']['mean_J_suboptimality_gap_matched_kl']:.5f} "
        f"split={opt_split['by_G'][g_hi_k]['exact_loo_const_len']['max_policy_split']:.5f} | "
        f"batch_mean_len gap={opt_split['by_G'][g_hi_k]['batch_mean_len_loo']['mean_J_suboptimality_gap_matched_kl']:.5f} "
        f"split={opt_split['by_G'][g_hi_k]['batch_mean_len_loo']['max_policy_split']:.5f} | "
        f"std_invL gap={opt_split['by_G'][g_hi_k]['std_grpo_invL']['mean_J_suboptimality_gap_matched_kl']:.5f} "
        f"split={opt_split['by_G'][g_hi_k]['std_grpo_invL']['max_policy_split']:.5f}",
        flush=True,
    )

    part_b_rec: dict[str, Any] = {
        "status": "completed",
        "part_b_restricted_4outcome_simplex_scope": PART_B_RESTRICTED_4OUTCOME_SIMPLEX_SCOPE,
        "probe_len_source": meta["len_source"],
        "part_b_i_lm_head_autograd_curl_base": curl_base,
        "part_b_i_lm_head_autograd_curl_trained": {"checkpoint": trained_label, **curl_trained},
        "part_b_ii_real_layer27_optimizer_split": opt_split,
        "runtime_seconds": round(time.perf_counter() - t0, 2),
    }
    receipt["part_b_frozen_policy_curl_and_split"] = part_b_rec
    atomic_write_json(out_path, receipt)
    return part_b_rec


# =============================================================================
# 8. Unit Assertions & Verification Summary
# =============================================================================


def run_g4_s1_unit_assertions() -> dict[str, Any]:
    """Verify tightened 5-tier rubric, 4-arm weights, 4-microstep grad-accum parity, and zero-curl identity."""
    t0 = time.perf_counter()

    # 1. Verify all 5 tiers {0.0, 0.25, 0.50, 0.75, 1.0} AND tightened Tier-2 anti-CoT-leakage checks
    cases: list[tuple[str, float | str, str | None, int, bool, float, float, int]] = [
        ("just guessing stuff", 42.0, "42", 100, False, 0.0, 0.00, 0),
        ("Step 1: 6 * 7 = 42. Answer \\boxed{42}", 42.0, "42", 384, True, 0.0, 0.00, 0),
        ("Step 1: 3 * 5 = 15, then 15 + 4 = 19. Answer \\boxed{19}", 42.0, "42", 90, False, 0.0, 0.25, 1),
        # Negative Tier-2 checks (must NOT earn 0.50!)
        ("Step 1: 6 * 7 = 42, then 42 + 100 = 142. Answer \\boxed{142}", 42.0, "42", 90, False, 0.0, 0.25, 1),
        ("Step 1: 42 * 2 = 84. Answer \\boxed{84}", 42.0, "42", 90, False, 0.0, 0.25, 1),
        ("Step 1: 2 + 1 = 3. Answer \\boxed{3}", 2.0, "2", 90, False, 0.0, 0.25, 1),
        ("Step 1: 100 + 12 = 112. Answer \\boxed{112}", 100.0, "100", 90, False, 0.0, 0.25, 1),
        ("Step 1: 1 + 2 = 3. Answer \\boxed{\\frac{99}{2}}", float("nan"), "\\frac{1}{2}", 90, False, 0.0, 0.25, 1),
        # Positive Tier-2 checks (strictly on extracted final candidate answer!)
        ("Step 1: 6 * 7 = 42, flip sign -> \\boxed{-42}", 42.0, "42", 90, False, 0.0, 0.50, 2),
        ("Step 1: 6 * 70 = 420. Answer \\boxed{420}", 42.0, "42", 90, False, 0.0, 0.50, 2),
        ("Step 1: 42 / 100 = 0.42. Answer \\boxed{0.42}", 42.0, "42", 90, False, 0.0, 0.50, 2),
        ("Step 1: 40 + 4 = 44. Answer \\boxed{44}", 42.0, "42", 90, False, 0.0, 0.50, 2),
        ("Step 1: 1 + 1 = 2. Answer \\boxed{-\\sqrt{2}}", float("nan"), "\\sqrt{2}", 90, False, 0.0, 0.50, 2),
        # Tier 3 & Tier 4
        ("Step 1: 6 * 7 = 42. Long explanation... \\boxed{42}", 42.0, "42", 260, False, 1.0, 0.75, 3),
        ("Step 1: 6 * 7 = 42. Final answer: \\boxed{42}", 42.0, "42", 80, False, 1.0, 1.00, 4),
    ]
    for txt, g, gs, rl, tr, exp_b, exp_g, exp_t in cases:
        rb, rg, ti = score_graded_partial_credit(txt, g, rl, tr, concise_thresh=150, gold_str=gs)
        assert (rb, rg, ti) == (exp_b, exp_g, exp_t), f"Rubric mismatch for {txt!r}: got {(rb, rg, ti)}"

    # 2. Verify 4-arm weight formulas & zero-sum / exact LOO scaling
    r_test = [0.0, 0.25, 0.50, 1.0, 0.0, 0.75, 0.25, 1.0]
    l_test = [320, 180, 140, 90, 384, 240, 160, 100]
    for arm in ARMS_G4_S1:
        w = compute_arm_seq_weights(r_test, l_test, 8, arm, l_max=384.0)
        assert np.isfinite(w).all() and np.max(np.abs(w)) > 0.0
        if arm.len_mode != "per_sample_invL":
            # Constant or group-mean length divisor preserves zero-sum weights within group
            assert abs(float(w.sum())) < 1e-6, f"Zero-sum violated for {arm.name}: {w.sum()}"

    # 3. Verify exact 4-microstep gradient accumulation parity (4 x [1 prompt x G] == 1 x [4 prompts x G])
    from tier2_common import repack_right_padded

    torch.manual_seed(12345)
    m_acc = TinySmokeQwen2ForCausalLM(vocab_size=32, hidden_size=32, intermediate_size=64, num_hidden_layers=1)
    ref_acc = clone_frozen_ref_model(m_acc)
    with torch.no_grad():
        for p in m_acc.parameters():
            p.add_(0.02 * torch.randn_like(p))
    rng_acc = torch.Generator(device="cpu").manual_seed(54321)
    g_u = 4
    n_p = 4
    p_seqs_all: list[torch.Tensor] = []
    c_seqs_all: list[torch.Tensor] = []
    rew_all: list[float] = []
    len_all: list[int] = []
    for p_i in range(n_p):
        p_tok = torch.randint(3, 30, (5 + p_i,), generator=rng_acc, dtype=torch.long)
        for j in range(g_u):
            cl = 4 + ((p_i * 3 + j * 2) % 6)
            c_tok = torch.randint(3, 30, (cl,), generator=rng_acc, dtype=torch.long)
            p_seqs_all.append(p_tok)
            c_seqs_all.append(c_tok)
            rew_all.append(float(TIER_REWARDS_5[(p_i + j) % 5]))
            len_all.append(cl)

    arm_chk = ARM_MAP_G4_S1["std_grpo_invL"]
    full_roll = repack_right_padded(p_seqs_all, c_seqs_all, pad_id=0, device=torch.device("cpu"))
    full_roll["lengths"] = len_all
    w_full = compute_arm_seq_weights(rew_all, len_all, g_u, arm_chk, l_max=16.0)
    ref_lp_full = compute_batched_logprobs_nodiff(ref_acc, full_roll["packed_ids"], full_roll["packed_attn"], mb_size=8)
    for p in m_acc.parameters():
        p.grad = None
    res_full = accumulate_arm_loss_and_grad(
        m_acc,
        ref_lp_full,
        full_roll,
        torch.from_numpy(w_full),
        alpha_scale=1.7,
        beta_kl=0.02,
        l_0_kl=8.0,
        mb_size=8,
        include_kl=True,
        loss_divisor=1.0,
    )
    grads_full = [p.grad.detach().clone() for p in m_acc.parameters() if p.grad is not None]

    for p in m_acc.parameters():
        p.grad = None
    pg_acc_sum = 0.0
    kl_acc_sum = 0.0
    w_chunks: list[np.ndarray] = []
    for p_i in range(n_p):
        s0, s1 = p_i * g_u, (p_i + 1) * g_u
        u_roll = repack_right_padded(p_seqs_all[s0:s1], c_seqs_all[s0:s1], pad_id=0, device=torch.device("cpu"))
        u_roll["lengths"] = len_all[s0:s1]
        w_u = compute_arm_seq_weights(rew_all[s0:s1], len_all[s0:s1], g_u, arm_chk, l_max=16.0)
        w_chunks.append(w_u)
        ref_lp_u = compute_batched_logprobs_nodiff(ref_acc, u_roll["packed_ids"], u_roll["packed_attn"], mb_size=8)
        res_u = accumulate_arm_loss_and_grad(
            m_acc,
            ref_lp_u,
            u_roll,
            torch.from_numpy(w_u),
            alpha_scale=1.7,
            beta_kl=0.02,
            l_0_kl=8.0,
            mb_size=8,
            include_kl=True,
            loss_divisor=float(n_p),
        )
        pg_acc_sum += res_u["loss_pg"]
        kl_acc_sum += res_u["loss_kl"]
    grads_acc = [p.grad.detach().clone() for p in m_acc.parameters() if p.grad is not None]
    w_concat = np.concatenate(w_chunks)
    assert float(np.max(np.abs(w_concat - w_full))) < 1e-7, "Microstep weight mismatch!"
    pg_diff = abs(pg_acc_sum - res_full["loss_pg"])
    kl_diff = abs(kl_acc_sum - res_full["loss_kl"])
    grad_max_diff = max(float((ga - gf).abs().max().item()) for ga, gf in zip(grads_acc, grads_full))
    assert pg_diff < 1e-5 and kl_diff < 1e-5 and grad_max_diff < 1e-5, (
        f"4-microstep grad-accum parity failed: pg_diff={pg_diff}, kl_diff={kl_diff}, grad_max_diff={grad_max_diff}"
    )

    # 4. Verify multinomial exact zero-curl for exact_loo_const_len vs nonzero for all 3 non-exact arms
    R4 = np.array([0.0, 0.25, 0.50, 1.0], dtype=np.float64)
    L4 = np.array([320.0, 180.0, 140.0, 80.0], dtype=np.float64)
    p4 = np.array([0.40, 0.25, 0.20, 0.15], dtype=np.float64)
    lp4 = np.log(p4)
    curls_check: dict[str, float] = {}
    for arm in ARMS_G4_S1:
        m, lc, f = _build_exact_multinomial_f_table(8, R4, L4, arm, eps=1e-4)
        P = np.exp(lc + m @ lp4)
        dc = np.zeros((3, 4), dtype=np.float64)
        for a in range(3):
            sc = m[:, a] / p4[a] - m[:, 3] / p4[3]
            dc[a] = (P * sc) @ f
        dom = dc[:, :3] - dc[:, 3:4]
        curls_check[arm.name] = float(np.linalg.norm(dom - dom.T, "fro"))
    assert curls_check["exact_loo_const_len"] < 1e-13
    assert curls_check["std_grpo_invL"] > 1e-3
    assert curls_check["batch_mean_len_loo"] > 1e-4
    assert curls_check["std_grpo_const_len"] > 1e-4

    return {
        "passed": True,
        "rubric_5_tiers_and_tight_tier2_verified": True,
        "microstep_4x_grad_accum_max_err": float(f"{grad_max_diff:.2e}"),
        "simplex_G8_curl_check": {k: float(f"{v:.4e}") for k, v in curls_check.items()},
        "elapsed_seconds": round(time.perf_counter() - t0, 4),
    }


def evaluate_g4_s1_checks(
    part_a: dict[str, Any] | None,
    part_b: dict[str, Any] | None,
    dataset_summary: dict[str, Any],
    g_values: list[int],
    total_nan: int,
) -> dict[str, Any]:
    checks: dict[str, Any] = {
        "zero_nan_steps": {"pass": total_nan == 0, "total_nan_steps": total_nan},
        "dataset_benchmark_hygiene": {
            "pass": bool(
                dataset_summary.get("verified_zero_train_eval_text_overlap", False)
                and dataset_summary.get("verified_zero_math500_test_in_train", False)
            ),
            "verified_zero_train_eval_text_overlap": bool(
                dataset_summary.get("verified_zero_train_eval_text_overlap", False)
            ),
            "verified_zero_math500_test_in_train": bool(
                dataset_summary.get("verified_zero_math500_test_in_train", False)
            ),
        },
    }

    if part_a is not None:
        g_keys_present = [f"G={G}" for G in g_values if f"G={G}" in part_a["by_G"]]
        max_match_err = max(
            float(part_a["by_G"][gk]["step0_scale_calibration"]["max_relative_match_err"])
            for gk in g_keys_present
        )
        clamp_hits_by_g = {
            gk: bool(part_a["by_G"][gk]["step0_scale_calibration"]["alpha_clamp_bound_hit"])
            for gk in g_keys_present
        }
        any_clamp_hit = any(clamp_hits_by_g.values())
        checks["step0_scale_matched"] = {
            "pass": (max_match_err < 1e-3) and (not any_clamp_hit),
            "max_relative_match_err": float(f"{max_match_err:.2e}"),
            "alpha_clamp_bound_hit_by_G": clamp_hits_by_g,
            "any_alpha_clamp_bound_hit": any_clamp_hit,
        }

        # Verify Confound #1 fix: identical b_prompts, identical n_pilot_prompts, identical per-step prompt_ids across G
        b_prompts_set = {int(part_a["by_G"][gk]["prompts_per_step"]) for gk in g_keys_present}
        n_pilot_set = {int(part_a["by_G"][gk]["step0_scale_calibration"]["n_pilot_prompts"]) for gk in g_keys_present}
        pilot_ids_set = set(part_a["hyperparams"]["pilot_prompt_ids"])
        ref_schedule: list[list[str]] | None = None
        schedule_identical = True
        pilot_train_disjoint = True
        for gk in g_keys_present:
            for arm_d in part_a["by_G"][gk]["arms"].values():
                sched = [list(s["prompt_ids"]) for s in arm_d["step_logs"]]
                if ref_schedule is None:
                    ref_schedule = sched
                elif sched != ref_schedule:
                    schedule_identical = False
                for pids in sched:
                    if not pilot_ids_set.isdisjoint(pids):
                        pilot_train_disjoint = False
        checks["matched_b_prompts_across_G"] = {
            "pass": (
                len(b_prompts_set) == 1
                and len(n_pilot_set) == 1
                and schedule_identical
                and pilot_train_disjoint
            ),
            "prompts_per_step_values": sorted(b_prompts_set),
            "n_pilot_prompts_values": sorted(n_pilot_set),
            "identical_prompt_schedule_across_G_and_arms": schedule_identical,
            "pilot_train_prompts_disjoint": pilot_train_disjoint,
        }

        # Verify matched-rollout-budget checkpoint whenever divisible
        g_min, g_max = min(g_values), max(g_values)
        steps_a = int(part_a["hyperparams"]["steps_per_arm"])
        if g_min != g_max and (steps_a * g_min) % g_max == 0:
            mrb = part_a.get("matched_comparisons", {}).get("matched_rollout_budget")
            mrb_ok = bool(mrb is not None and len(mrb.get("arms", {})) > 0)
            if mrb_ok and mrb is not None:
                expected_c = steps_a * int(part_a["hyperparams"]["prompts_per_step"]) * g_min
                for arm_cmp in mrb["arms"].values():
                    if (
                        arm_cmp[f"G={g_min}"]["completions"] != expected_c
                        or arm_cmp[f"G={g_max}"]["completions"] != expected_c
                    ):
                        mrb_ok = False
            checks["matched_rollout_checkpoint_verified"] = {
                "pass": mrb_ok,
                "matched_total_completions": mrb.get("matched_total_completions") if mrb else None,
                "G_large_checkpoint_step": mrb.get("G_large_step") if mrb else None,
            }

    if part_b is not None:
        cb = part_b["part_b_i_lm_head_autograd_curl_base"]
        g_lo = f"G={min(g_values)}"
        g_hi = f"G={max(g_values)}"
        loo_hi = cb["by_G"][g_hi]["exact_loo_const_len"]["pure_pg"]["curl_frob"]
        loo_lo = cb["by_G"][g_lo]["exact_loo_const_len"]["pure_pg"]["curl_frob"]
        loo_inf = cb["by_G"]["G=inf"]["exact_loo_const_len"]["pure_pg"]["curl_frob"]
        bml_r = cb["scaling_ratios_G_large_over_G_small"]["batch_mean_len_loo"]
        invl_r = cb["scaling_ratios_G_large_over_G_small"]["std_grpo_invL"]
        std_c_r = cb["scaling_ratios_G_large_over_G_small"]["std_grpo_const_len"]
        fd_err = float(cb["max_autograd_vs_fd_err"] or 0.0)

        checks["part_b_exact_loo_zero_curl"] = {
            "pass": (loo_lo < 1e-11) and (loo_hi < 1e-11) and (loo_inf < 1e-11),
            "curl_G_small": loo_lo,
            "curl_G_large": loo_hi,
            "curl_G_inf": loo_inf,
        }
        checks["part_b_batch_mean_len_nondecay_curl"] = {
            "pass": (
                bml_r["curl_frob_G_large"] > 1e-5
                and bml_r["curl_frob_G_inf"] > 1e-5
                and bml_r["curl_frob_ratio_large_over_small"] > 0.50
            ),
            **bml_r,
        }
        checks["part_b_invL_nondecay_curl_and_frob"] = {
            "pass": (
                invl_r["curl_frob_G_large"] > 1e-5
                and invl_r["curl_frob_G_inf"] > 1e-5
                and invl_r["curl_frob_ratio_large_over_small"] > 0.50
                and invl_r["frob3_ratio_G_large"] > 1e-3
                and invl_r["frob3_ratio_G_inf"] > 1e-3
            ),
            **invl_r,
        }
        checks["part_b_std_const_vandermonde_and_helicity_decay"] = {
            "pass": (
                std_c_r["curl_frob_G_large"] > 1e-5
                and std_c_r["curl_frob_G_inf"] > 1e-5
                and std_c_r["frob3_ratio_large_over_small"] < 0.75
                and std_c_r["frob3_ratio_G_inf"] < 1e-11
            ),
            **std_c_r,
        }
        checks["part_b_autograd_vs_fd_verified"] = {
            "pass": fd_err < 1e-5,
            "max_err": fd_err,
        }

    all_pass = all(bool(v["pass"]) for v in checks.values())
    return {"all_checks_pass": all_pass, "checks": checks}


# =============================================================================
# 9. CLI Entrypoint
# =============================================================================


def run_g4_s1_experiment(args: argparse.Namespace) -> dict[str, Any]:
    t_all = time.perf_counter()
    unit_rec = run_g4_s1_unit_assertions()
    print(
        f"[G4-S1 Unit Assertions] PASS | tightened 5-tier rubric ok | "
        f"4x grad-accum err={unit_rec['microstep_4x_grad_accum_max_err']} | "
        f"G=8 simplex curls={unit_rec['simplex_G8_curl_check']}",
        flush=True,
    )

    is_smoke = bool(args.smoke or args.cpu_smoke)
    seed = int(args.seed)
    g_values = list(args.g_values) if args.g_values else ([4, 8] if is_smoke else [8, 32])
    n_eval = args.n_eval if args.n_eval > 0 else (4 if is_smoke else 128)

    if is_smoke:
        device = torch.device("cpu")
        model, pad_id, eos_ids, model_name = build_smoke_qwen2_safe(seed, dtype=torch.bfloat16)
        model.to(device)
        tokenizer = None
        train_recs = [
            {
                "id": f"smoke_tr_{i}",
                "question": f"smoke_train_q_{i}",
                "prompt": f"p{i}",
                "gold": float(i + 10),
                "gold_str": str(i + 10),
                "source": "smoke_gsm8k:train" if (i % 2 == 0) else "smoke_math_lighteval:train:L3-5",
            }
            for i in range(64)
        ]
        eval_recs = [
            {
                "id": f"smoke_ev_{i}",
                "question": f"smoke_eval_q_{i}",
                "prompt": f"ep{i}",
                "gold": float(i + 100),
                "gold_str": str(i + 100),
                "source": "smoke_gsm8k:test" if (i % 2 == 0) else "smoke_math500:test:L3-5",
            }
            for i in range(n_eval)
        ]
        dataset_summary = {
            "source": "synthetic_cpu_smoke",
            "n_train": len(train_recs),
            "n_eval": len(eval_recs),
            "train_sources": dict(Counter(r["source"] for r in train_recs)),
            "eval_sources": dict(Counter(r["source"] for r in eval_recs)),
            "verified_zero_train_eval_text_overlap": True,
            "verified_zero_math500_test_in_train": True,
        }
    else:
        if not torch.cuda.is_available():
            raise RuntimeError("Non-smoke mode requires CUDA GPU; pass --smoke for $0 CPU verification.")
        import transformers
        from transformers import AutoModelForCausalLM, AutoTokenizer

        device = torch.device("cuda")
        model_name = args.model
        gpu_name = torch.cuda.get_device_name(0)
        vram_gb = round(torch.cuda.get_device_properties(0).total_memory / (1024**3), 2)
        print(f"=== [G4-S1] Loading Full-Weight BF16 {model_name} on {gpu_name} ({vram_gb} GiB) ===", flush=True)
        tokenizer = AutoTokenizer.from_pretrained(model_name, trust_remote_code=False)
        tokenizer.padding_side = "left"
        if tokenizer.pad_token_id is None:
            tokenizer.pad_token = tokenizer.eos_token
        pad_id = int(tokenizer.pad_token_id)

        major_ver = int(str(getattr(transformers, "__version__", "4.0")).split(".")[0])
        load_kw: dict[str, Any] = {"attn_implementation": "sdpa"}
        if major_ver >= 5:
            load_kw["dtype"] = torch.bfloat16
        else:
            load_kw["torch_dtype"] = torch.bfloat16
        model = AutoModelForCausalLM.from_pretrained(model_name, **load_kw).to(device)
        eos_ids = resolve_eos_ids(model, tokenizer)
        train_recs, eval_recs, dataset_summary = load_mixed_gsm8k_math_datasets(
            tokenizer, n_train=256, n_eval=n_eval, seed=seed
        )
        print(
            f"[G4-S1 Datasets] train={dataset_summary['train_sources']} | "
            f"eval={dataset_summary['eval_sources']} | "
            f"overlap_removed=(gsm:{dataset_summary['gsm8k_train_eval_overlap_removed']}, "
            f"math:{dataset_summary['math_train_eval_overlap_removed']})",
            flush=True,
        )

    for p in model.parameters():
        p.requires_grad_(True)
    right_pad_err = verify_right_pad_invariance(model, pad_id, device)
    ref_model = clone_frozen_ref_model(model)
    n_trainable = count_trainable_params(model)
    cudnn_sdp_disabled = (
        not bool(torch.backends.cuda.cudnn_sdp_enabled())
        if (device.type == "cuda" and hasattr(torch.backends.cuda, "cudnn_sdp_enabled"))
        else True
    )
    print(
        f"[G4-S1] Full-weight BF16 trainable params={n_trainable:,} | "
        f"right_pad_max_err={right_pad_err:.2e} | cudnn_sdp_disabled={cudnn_sdp_disabled}",
        flush=True,
    )

    out_name = args.out_name if args.out_name else f"g4_s1_graded_curl_llm_s{seed}.json"
    out_path = args.out_dir / out_name
    receipt: dict[str, Any] = {
        "track": "G4-S1",
        "challenge": "ComparatorChallenges.GradedGRPOFrobenius",
        "theorems": ["E1", "V1_3", "X2_Part_A"],
        "mode": "smoke" if is_smoke else "gpu_fullweight_bf16",
        "part": args.part,
        "model": model_name,
        "device": str(device),
        "gpu_name": torch.cuda.get_device_name(0) if device.type == "cuda" else "cpu",
        "seed": seed,
        "g_values": g_values,
        "full_weight_bf16": True,
        "trainable_params": n_trainable,
        "cudnn_sdp_disabled": cudnn_sdp_disabled,
        "right_pad_invariance_max_err": right_pad_err,
        "rubric_tiers": list(TIER_REWARDS_5),
        "rubric_length_reward_coupling_note": RUBRIC_LENGTH_REWARD_COUPLING_NOTE,
        "part_b_restricted_4outcome_simplex_scope": PART_B_RESTRICTED_4OUTCOME_SIMPLEX_SCOPE,
        "dataset": dataset_summary,
        "unit_assertions": unit_rec,
        "status": "running",
    }
    atomic_write_json(out_path, receipt)

    part_a_res: dict[str, Any] | None = None
    part_b_res: dict[str, Any] | None = None
    probe_pack: dict[str, Any] | None = None
    trained_state: dict[str, torch.Tensor] | None = None
    total_nan = 0

    if args.part in ("part_a", "all"):
        part_a_res, probe_pack, trained_state = run_part_a_online_training(
            model,
            ref_model,
            tokenizer,
            train_recs,
            eval_recs,
            args=args,
            g_values=g_values,
            pad_id=pad_id,
            eos_ids=eos_ids,
            device=device,
            is_smoke=is_smoke,
            seed=seed,
            receipt=receipt,
            out_path=out_path,
        )
        total_nan += int(part_a_res.get("total_nan_steps", 0))

    if args.part in ("part_b", "all"):
        if probe_pack is None:
            restore_model_from_ref(model, ref_model)
            max_nt = args.max_new_tokens if args.max_new_tokens > 0 else (14 if is_smoke else 384)
            p_roll = generate_and_repack_rollouts(
                model,
                tokenizer,
                train_recs[:2],
                group_size=min(g_values),
                max_new_tokens=max_nt,
                temperature=1.0,
                top_p=1.0,
                pad_id=pad_id,
                eos_ids=eos_ids,
                device=device,
                is_smoke=is_smoke,
                step_seed=seed + 555,
            )
            probe_pack = {"init_roll": p_roll, "pilot_Gmax_roll": p_roll}

        part_b_res = run_part_b_frozen_policy_curl_and_split(
            model,
            ref_model,
            tokenizer,
            eval_recs,
            probe_pack,
            trained_state,
            g_values=g_values,
            beta_kl=float(args.beta_kl),
            pad_id=pad_id,
            device=device,
            is_smoke=is_smoke,
            seed=seed,
            receipt=receipt,
            out_path=out_path,
        )

    verdict = evaluate_g4_s1_checks(part_a_res, part_b_res, dataset_summary, g_values, total_nan)
    receipt["verification_checks"] = verdict
    receipt["total_nan_steps"] = total_nan
    receipt["status"] = "completed"
    receipt["total_runtime_seconds"] = round(time.perf_counter() - t_all, 2)
    atomic_write_json(out_path, receipt)

    assert total_nan == 0, f"0-NaN assertion failed: total_nan_steps={total_nan}"
    if is_smoke:
        assert verdict["all_checks_pass"], f"Smoke verification checks failed: {verdict}"

    print(
        f"\n=== [G4-S1 COMPLETE] {out_path} | total_nan_steps={total_nan} | "
        f"all_checks_pass={verdict['all_checks_pass']} | {receipt['total_runtime_seconds']}s ===",
        flush=True,
    )
    return receipt


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="G4-S1: Full-Weight BF16 Qwen2.5-1.5B GradedGRPOFrobenius Validation (G=8 & G=32)"
    )
    p.add_argument("--smoke", action="store_true", help="Fast $0 CPU smoke test (<15s) on tiny BF16 Qwen2")
    p.add_argument("--cpu-smoke", action="store_true", help="Alias for --smoke")
    p.add_argument("--part", choices=("part_a", "part_b", "all"), default="all")
    p.add_argument("--g-values", type=int, nargs="+", default=None, help="Group sizes (default: [8, 32]; smoke: [4, 8])")
    p.add_argument("--arms", nargs="*", default=None, help="Optional subset of arm names to run in Part A")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--model", type=str, default="Qwen/Qwen2.5-1.5B-Instruct")
    p.add_argument("--steps", type=int, default=0, help="Part A steps per arm (default: 16 GPU, 2 smoke)")
    p.add_argument("--prompts-per-step", type=int, default=4, help="Matched prompts per optimizer step across all G (default: 4)")
    p.add_argument(
        "--max-seqs-per-microstep",
        type=int,
        default=0,
        help="Max sequences generated/accumulated per micro-step (default: 32 GPU -> 4x 1x32 at G=32; 16 smoke)",
    )
    p.add_argument("--max-new-tokens", type=int, default=0, help="Max new tokens L_max (default: 384 GPU, 14 smoke)")
    p.add_argument("--lr", type=float, default=0.0, help="Learning rate (default: 3e-6 GPU, 4e-4 smoke)")
    p.add_argument("--beta-kl", type=float, default=0.02, help="KL coefficient to frozen BF16 ref (default: 0.02)")
    p.add_argument("--n-eval", type=int, default=0, help="Held-out greedy eval size (default: 128 GPU, 4 smoke)")
    p.add_argument("--eval-batch-size", type=int, default=64, help="Greedy eval generation batch size on GPU (default: 64)")
    p.add_argument("--microbatch-size", type=int, default=8, help="Forward/backward microbatch size")
    p.add_argument(
        "--out-dir",
        type=Path,
        default=SCRIPT_DIR / "results" / "wave_c",
        help="Output directory for incremental JSON receipt",
    )
    p.add_argument(
        "--out-name",
        type=str,
        default="",
        help="Optional override filename (default: g4_s1_graded_curl_llm_s{seed}.json)",
    )
    return p


if __name__ == "__main__":
    run_g4_s1_experiment(build_arg_parser().parse_args())
