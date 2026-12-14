#!/usr/bin/env python3
"""Wave B GPU Track G2-S1: TRL scale_rewards="group" + DAPO Soft Overlong Ramp Verification.

Directly tests Wave A Track G2-S0's live predictions on full-weight BF16 `Qwen/Qwen2.5-3B-Instruct`
trained on `DigitalLearningGmbH/MATH-lighteval` (Levels 3-5) and evaluated on a deterministic
128-problem stratified slice of `HuggingFaceH4/MATH-500` (Levels 3-5).

Zero-confound 4-arm orthogonal design (all 4 arms share identical initial weights per seed,
identical prompt order & rollout RNG seeds, `scale_rewards="group"` with `std(unbiased=True)+1e-4`,
constant Dr. GRPO token normalizer `1 / (N_seq * L_max)`, `L_max=1024`, `L_cache=256`,
`G=8`, `prompts_per_step=4`, `steps=24`, `lr=1e-6`, `beta_KL=0.01`, grad clip `1.0`):

  1. `A1_keep_plus_sop`           : `mask_truncated_completions=True`  + DAPO linear soft ramp (`c=1.0`)
  2. `A2_keep_only`               : `mask_truncated_completions=True`  + no soft penalty (`c=0.0`)
  3. `A3_unmasked_plus_sop`       : `mask_truncated_completions=False` + DAPO linear soft ramp (`c=1.0`)
  4. `A4_drop_from_mean_plus_sop` : Exact DROP-from-mean (exclude truncated from BOTH loss mask AND
                                    group mean/std; <=1 survivor -> zero adv) + DAPO soft ramp (`c=1.0`)

Inherited Tier-2 Hopper Engineering Invariants (from `tier2_common.py` & `run_f3_e1_1_v2_trl_orthogonal.py`):
  - Hopper cuDNN SDPA backward `L % 128 != 64` guard (`pytorch/pytorch#196678`): disables cuDNN SDPA
    on CUDA AND pads right-packed sequences off `(L - 1) % 128 == 64` (asserted every forward).
  - Left-padding ONLY inside `model.generate()`; immediately stripped and repacked strictly RIGHT-PADDED
    with explicit `position_ids = arange(L - 1)` and `torch.where(mask > 0.5, val, 0.0)` NaN-safe masking.
  - Full-weight BF16 with `FP32MasterAdamW` (eliminates BF16-RTN small-step sticking at `lr=1e-6`)
    and hard `0`-NaN assertions on every backward step.
  - Incremental atomic JSON saves to `<out-dir>/g2_s1_trl_group_soft_ramp_s{seed}.json` after every arm
    (and every eval checkpoint).
  - Mandatory `$0` CPU `--smoke` mode (`<15s`, synthetic 2-layer H64 V256 Qwen2, all 4 arms x 2 steps,
    verifying exact DROP zero-sum residual `< 1e-6`, `0` NaNs, and valid JSON output).
"""

from __future__ import annotations

import argparse
from collections import Counter
import copy
from dataclasses import dataclass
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
# 1. Exact 4-Arm Orthogonal Specification
# =============================================================================

STD_EPS = 1e-4
POS_ADV_TOL = 1e-6


@dataclass(frozen=True)
class ArmSpecG2S1:
    name: str
    mask_mode: str                  # "keep" | "unmasked" | "drop"
    mask_truncated_completions: bool
    use_sop: bool                   # True -> c = sop_c (default 1.0); False -> c = 0.0
    description: str


ARMS_G2_S1: tuple[ArmSpecG2S1, ...] = (
    ArmSpecG2S1(
        name="A1_keep_plus_sop",
        mask_mode="keep",
        mask_truncated_completions=True,
        use_sop=True,
        description="Exact TRL+DAPO stack: KEEP masking + DAPO linear soft ramp (L_cache=256, c=1.0)",
    ),
    ArmSpecG2S1(
        name="A2_keep_only",
        mask_mode="keep",
        mask_truncated_completions=True,
        use_sop=False,
        description="KEEP masking only (c=0.0, no soft ramp)",
    ),
    ArmSpecG2S1(
        name="A3_unmasked_plus_sop",
        mask_mode="unmasked",
        mask_truncated_completions=False,
        use_sop=True,
        description="Unmasked completions + DAPO linear soft ramp (L_cache=256, c=1.0)",
    ),
    ArmSpecG2S1(
        name="A4_drop_from_mean_plus_sop",
        mask_mode="drop",
        mask_truncated_completions=True,
        use_sop=True,
        description="Exact DROP-from-mean (exclude truncated from mean/std & loss) + DAPO soft ramp (c=1.0)",
    ),
)
ARM_SPEC_MAP: dict[str, ArmSpecG2S1] = {spec.name: spec for spec in ARMS_G2_S1}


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


def compute_group_advantages_and_mask(
    rewards: Sequence[float],
    truncated: Sequence[bool],
    spec: ArmSpecG2S1,
    *,
    eps: float = STD_EPS,
) -> tuple[list[float], list[float]]:
    """Compute exact `(advantages, seq_loss_mask)` for one prompt group of size `G`.

    Matches `trl/trainer/grpo_trainer.py` (`scale_rewards="group"`):
      - `std = group.std(unbiased=True)` (`ddof=1`), dividing centered rewards by `std + 1e-4`.
      - Explicitly zeroes advantages when `std == 0` (<= 1e-12) or when `<= 1` valid completion exists.
      - For `A4_drop_from_mean_plus_sop` (`mask_mode == "drop"`): excludes truncated completions
        from BOTH the loss mask AND group mean/std; if `<= 1` non-truncated survives, sets all
        advantages and masks in the group to `0.0`.
    """
    g = len(rewards)
    assert g == len(truncated)
    if g <= 1:
        return [0.0] * g, [0.0] * g

    r = np.asarray(rewards, dtype=np.float64)
    tr = np.asarray(truncated, dtype=bool)

    if spec.mask_mode == "drop":
        surv_idx = np.where(~tr)[0]
        if surv_idx.size <= 1:
            return [0.0] * g, [0.0] * g
        r_surv = r[surv_idx]
        mean_s = float(r_surv.mean())
        std_s = float(r_surv.std(ddof=1))
        adv = [0.0] * g
        mask = [0.0] * g
        for idx in surv_idx.tolist():
            mask[idx] = 1.0
            if std_s > 1e-12:
                adv[idx] = float((r[idx] - mean_s) / (std_s + eps))
        return adv, mask

    # Non-DROP arms (A1, A2, A3): full-group mean & sample std(ddof=1)
    mean_r = float(r.mean())
    std_r = float(r.std(ddof=1))
    if std_r <= 1e-12:
        adv = [0.0] * g
    else:
        adv = [float((val - mean_r) / (std_r + eps)) for val in r.tolist()]

    if spec.mask_mode == "unmasked":
        mask = [1.0] * g
    elif spec.mask_mode == "keep":
        mask = [0.0 if bool(t) else 1.0 for t in tr.tolist()]
    else:
        raise ValueError(f"Unknown mask_mode: {spec.mask_mode}")
    return adv, mask


# =============================================================================
# 3. Atomic I/O, Model Helpers & Tiny Pure-PyTorch Fallback for CPU Smoke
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
    # x: [B, H, T, D], cos/sin: [B, 1, T, D//2]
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
            # Guard any left-padded query row during generation from all-False rows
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

    Uses a 20-token EOS set (`[2..21]`) out of `vocab=256` so an untrained tiny model produces a
    realistic ~25-30% truncation rate at `L_max=16`, exercising mixed truncated/ramp/short-fail groups.
    """
    torch.manual_seed(seed)
    # 20 EOS tokens out of 256 -> P(trunc at L_max=16) ≈ (236/256)^16 ≈ 0.27 (realistic MATH_hard regime!)
    smoke_eos_ids = list(range(2, 22))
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
# 4. Invariant 1: Right-Padded Repacking & NaN-Free SDPA Forward Helpers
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
            # Vary prompt lengths deliberately to exercise left-pad -> right-pad stripping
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
# 5. Full-Weight BF16 Optimizer (`FP32MasterAdamW` + Optional `bf16_adamw`)
# =============================================================================


class FP32MasterAdamW:
    """Full-Weight BF16 AdamW backed by exact FP32 master weights (zero BF16-RTN update sticking at lr=1e-6)."""

    def __init__(
        self,
        named_params: Iterable[tuple[str, nn.Parameter]],
        *,
        lr: float = 1e-6,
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
# 6. Robust Boxed-Answer Extraction & SymPy / Numeric Equivalence Math Grader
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

    # Handle space-delimited `\boxed 2` (present in MATH-lighteval train solutions)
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


def _expand_shorthand_latex(s: str) -> str:
    """Normalize shorthand LaTeX like `\\frac12` -> `\\frac{1}{2}` and `\\sqrt2` -> `\\sqrt{2}`."""
    # \frac ab -> \frac{a}{b}, \frac{a}b -> \frac{a}{b}, \frac a{b} -> \frac{a}{b}
    s = re.sub(r"\\frac\s*([0-9a-zA-Z])\s*([0-9a-zA-Z])", r"\\frac{\1}{\2}", s)
    s = re.sub(r"\\frac\s*([0-9a-zA-Z])\s*\{", r"\\frac{\1}{", s)
    s = re.sub(r"\\frac\s*(\{[^{}]+\})\s*([0-9a-zA-Z])", r"\\frac\1{\2}", s)
    s = re.sub(r"\\sqrt\s*([0-9a-zA-Z])", r"\\sqrt{\1}", s)
    return s


def normalize_latex_answer(raw: str) -> str:
    """Canonicalize LaTeX math answer strings for exact string + downstream symbolic grading."""
    s = raw.strip()
    # Strip enclosing math delimiters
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
    """Strip simple leading `x=` or `f(x)=` assignment when comparing against a bare value."""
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
    # Replace \frac{A}{B} recursively using balanced brace parsing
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

    # Replace \sqrt[n]{A} -> ((A)**(1/(n))) and \sqrt{A} -> sqrt(A)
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

    # Standard LaTeX math symbols
    out = out.replace("\\pi", "pi")
    out = out.replace("\\infty", "oo")
    for fn in ("sin", "cos", "tan", "log", "ln", "exp"):
        out = out.replace(f"\\{fn}", fn)
    # Remove thousands commas inside integers like 1,000 -> 1000 (not list commas!)
    out = re.sub(r"(?<=[0-9]),(?=[0-9]{3}(?:[^0-9]|$))", "", out)
    # Convert ^{...} to **(...) and {...} to (...)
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
    # Reject leftover unparsed backslashes that can confuse sympy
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

    # Strip simple LHS assignment if only one side has `=` (e.g., `x=5` vs `5`)
    if ("=" in p) != ("=" in g):
        p = _strip_single_lhs_var(p)
        g = _strip_single_lhs_var(g)
        if p == g:
            return True

    # Strip thousands commas for plain numbers
    if p.replace(",", "") == g.replace(",", ""):
        return True

    # Ordered tuple / interval `(a, b)` or `[a, b]`
    if len(p) >= 2 and len(g) >= 2 and p[0] == g[0] and p[-1] == g[-1] and p[0] in "([{" and p[-1] in ")]}":
        p_parts = _split_top_level_commas(p[1:-1])
        g_parts = _split_top_level_commas(g[1:-1])
        if len(p_parts) == len(g_parts) and len(p_parts) > 1:
            return all(_sympy_atom_equiv(pa, ga) for pa, ga in zip(p_parts, g_parts))

    # Unordered comma-separated root list `1,-2` vs `-2,1` (avoid splitting thousands like `1,000`)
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
# 7. Dataset Loaders (`MATH-lighteval` L3-5 Train + Stratified `MATH-500` L3-5 Eval)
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


def load_g2_s1_datasets(
    tokenizer: Any,
    *,
    seed: int,
    n_eval: int = 128,
    eval_slice_seed: int = 2026,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], dict[str, Any]]:
    """Load `DigitalLearningGmbH/MATH-lighteval` (Levels 3-5 train) & stratified `HuggingFaceH4/MATH-500` (Levels 3-5 eval)."""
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
    for idx, row in enumerate(ds_ev):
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

    # Guard against any overlap with the FULL MATH-500 test set (all 500 problems, not only the eval slice)
    eval_q_raw = full_math500_q_raw | {r["question"] for r in eval_items}
    eval_q_norm = full_math500_q_norm | {re.sub(r"\s+", " ", r["question"]).strip() for r in eval_items}
    clean_train = [
        r for r in train_items
        if (r["question"] not in eval_q_raw)
        and (re.sub(r"\s+", " ", r["question"]).strip() not in eval_q_norm)
    ]
    overlap_cnt = len(train_items) - len(clean_train)
    train_items = clean_train

    # Deterministic train prompt order per seed (shared identically across all 4 arms!)
    rng_tr = random.Random(seed)
    rng_tr.shuffle(train_items)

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
        "train_eval_overlap_removed": overlap_cnt,
    }
    return train_items, eval_items, info


def build_smoke_datasets(seed: int, *, n_train: int = 32, n_eval: int = 8) -> tuple[list[dict[str, Any]], list[dict[str, Any]], dict[str, Any]]:
    rng = random.Random(seed)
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
    info = {
        "train_source": "synthetic_smoke",
        "train_pool_size": len(train_items),
        "train_level_counts": {str(k): int(v) for k, v in sorted(Counter(r["level"] for r in train_items).items())},
        "eval_source": "synthetic_smoke",
        "eval_size": len(eval_items),
        "eval_level_counts": {str(k): int(v) for k, v in sorted(Counter(r["level"] for r in eval_items).items())},
        "train_eval_overlap_removed": 0,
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
            # Deterministic synthetic correctness (~33% on surviving completions, matching MATH_hard ~25-35%)
            tok_sum = int(roll["comp_seqs"][i].sum().item())
            rewards.append(1.0 if (tok_sum % 3 == 0) else 0.0)
        else:
            rec = batch_recs[b_idx]
            rewards.append(verify_math_answer(roll["texts"][i], rec["gold_str"], is_tr))
    return rewards


# =============================================================================
# 8. Live Step Diagnostics & Held-Out Greedy Eval
# =============================================================================


def compute_step_diagnostics(
    *,
    acc_rewards: Sequence[float],
    sop_penalties: Sequence[float],
    advantages: Sequence[float],
    seq_mask: Sequence[float],
    truncated: Sequence[bool],
    lengths: Sequence[int],
    prompts_per_step: int,
    group_size: int,
    l_max: int,
    l_cache: int,
) -> dict[str, Any]:
    """Compute all G2-S0 live verification diagnostics for a training step."""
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
        m_i = float(seq_mask[i])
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
                if seq_mask[i] > 0.5:
                    grp_surv_sum += float(advantages[i])
                if acc_rewards[i] <= 0.5:
                    has_surv_fail = True
                    if seq_mask[i] > 0.5 and advantages[i] > POS_ADV_TOL:
                        has_pos_surv_fail = True
        if has_surv_fail:
            n_groups_has_surv_fail += 1
        if has_pos_surv_fail:
            n_groups_pos_fail += 1
        max_group_surv_sum_abs = max(max_group_surv_sum_abs, abs(grp_surv_sum))

    mean_adv_surv_net = float(np.mean(surv_advs)) if surv_advs else 0.0
    mean_adv_unmasked_net = float(np.mean(unmasked_advs)) if unmasked_advs else 0.0
    mean_adv_all_net = float(np.mean([m * a for m, a in zip(seq_mask, advantages)])) if n > 0 else 0.0

    return {
        "train_pass1": round(float(n_success) / float(max(1, n)), 6),
        "train_trunc_rate": round(float(n_trunc) / float(max(1, n)), 6),
        "train_mean_len": round(float(np.mean(lengths)) if lengths else 0.0, 2),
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
        # Unrounded sums for exact pooled aggregation across steps
        "_sums": {
            "short_fail_sum": float(sum(short_fail_advs)),
            "surv_fail_sum": float(sum(surv_fail_advs)),
            "surv_net_sum": float(sum(surv_advs)),
            "all_net_sum": float(sum(m * a for m, a in zip(seq_mask, advantages))),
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
    """Deterministic greedy (`T=0.0`, `do_sample=False`) held-out MATH-500 evaluation."""
    t0 = time.perf_counter()
    all_r: list[float] = []
    all_tr: list[bool] = []
    all_len: list[int] = []
    by_lvl_r: dict[int, list[float]] = {3: [], 4: [], 5: []}
    kl_num = 0.0
    kl_den = 0.0

    bs = len(eval_recs) if is_smoke else max(1, int(eval_batch_size))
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

        lp_cur = compute_batched_logprobs_nodiff(model, roll["packed_ids"], roll["packed_attn"], mb_size=mb_size)
        lp_ref = compute_batched_logprobs_nodiff(ref_model, roll["packed_ids"], roll["packed_attn"], mb_size=mb_size)
        kl_tok = schulman_k3_kl(lp_cur, lp_ref, roll["rmask"])
        kl_num += float(kl_tok.sum().item())
        kl_den += float(roll["rmask"].sum().item())

    n_ev = max(1, len(all_r))
    return {
        "pass1": round(float(sum(all_r)) / float(n_ev), 6),
        "trunc_rate": round(float(sum(1 for t in all_tr if t)) / float(n_ev), 6),
        "mean_len": round(float(np.mean(all_len)) if all_len else 0.0, 2),
        "p50_len": round(float(np.percentile(all_len, 50)) if all_len else 0.0, 2),
        "p90_len": round(float(np.percentile(all_len, 90)) if all_len else 0.0, 2),
        "kl_to_ref": round(kl_num / max(1.0, kl_den), 6),
        "n_eval": len(all_r),
        "level_pass1": {
            str(lvl): (round(float(np.mean(vals)), 5) if vals else None) for lvl, vals in by_lvl_r.items()
        },
        "eval_seconds": round(time.perf_counter() - t0, 2),
    }


# =============================================================================
# 9. Unit Assertions (Exact TRL Parity, DROP Zero-Sum, Ramp, Math Grader, Guard)
# =============================================================================


def run_g2_s1_unit_assertions() -> dict[str, Any]:
    """Fast preflight assertions verifying exact advantage math, DROP zero-sum, ramp, and math grader."""
    t0 = time.perf_counter()

    # 1. Exact DAPO soft linear ramp checks (L_max=1024, L_cache=256, c=1.0)
    assert dapo_soft_overlong_penalty(500, False, l_max=1024, l_cache=256, c=1.0) == 0.0
    assert dapo_soft_overlong_penalty(768, False, l_max=1024, l_cache=256, c=1.0) == 0.0
    assert abs(dapo_soft_overlong_penalty(896, False, l_max=1024, l_cache=256, c=1.0) - (-0.5)) < 1e-12
    assert abs(dapo_soft_overlong_penalty(1024, False, l_max=1024, l_cache=256, c=1.0) - (-1.0)) < 1e-12
    assert abs(dapo_soft_overlong_penalty(1024, True, l_max=1024, l_cache=256, c=1.0) - (-1.0)) < 1e-12
    assert dapo_soft_overlong_penalty(1024, True, l_max=1024, l_cache=256, c=0.0) == 0.0

    # 2. Exact TRL `scale_rewards="group"` parity vs torch.std(unbiased=True) + 1e-4
    r_ex = [1.0, 0.0, 0.0, -0.5, -1.0, -1.0, 0.0, -1.0]
    tr_ex = [False, False, False, False, True, True, False, True]
    r_t = torch.tensor(r_ex, dtype=torch.float64)
    trl_adv = ((r_t - r_t.mean()) / (r_t.std(unbiased=True) + STD_EPS)).tolist()

    adv_a1, mask_a1 = compute_group_advantages_and_mask(r_ex, tr_ex, ARM_SPEC_MAP["A1_keep_plus_sop"])
    adv_a3, mask_a3 = compute_group_advantages_and_mask(r_ex, tr_ex, ARM_SPEC_MAP["A3_unmasked_plus_sop"])
    adv_a4, mask_a4 = compute_group_advantages_and_mask(r_ex, tr_ex, ARM_SPEC_MAP["A4_drop_from_mean_plus_sop"])

    trl_parity_err = float(np.max(np.abs(np.asarray(adv_a1) - np.asarray(trl_adv))))
    assert trl_parity_err < 1e-13, f"TRL group advantage mismatch: {trl_parity_err}"
    assert np.allclose(adv_a1, adv_a3, atol=1e-13)
    assert mask_a3 == [1.0] * 8
    assert mask_a1 == [1.0, 1.0, 1.0, 1.0, 0.0, 0.0, 1.0, 0.0]
    assert mask_a4 == mask_a1

    # Verify G2-S0 live phenomenon on this example:
    # Mean of r_ex = -2.5 / 8 = -0.3125 < 0 => unpenalized short failures (r=0.0) get POSITIVE advantage in A1!
    assert adv_a1[1] > 0.0, f"Expected positive short-failure advantage under KEEP+SOP, got {adv_a1[1]}"
    surv_mean_a1 = float(np.mean([adv_a1[i] for i in range(8) if not tr_ex[i]]))
    assert surv_mean_a1 > 0.0, f"Expected positive surviving drift under KEEP+SOP, got {surv_mean_a1}"

    # Verify exact DROP zero-sum (< 1e-12) and edge cases (std==0, <=1 survivor)
    drop_surv_sum = abs(sum(adv_a4[i] for i in range(8) if not tr_ex[i]))
    assert drop_surv_sum < 1e-12, f"DROP zero-sum violated: {drop_surv_sum}"
    assert all(adv_a4[i] == 0.0 for i in range(8) if tr_ex[i])

    # <= 1 survivor edge case
    adv_1s, mask_1s = compute_group_advantages_and_mask(
        [1.0, -1.0, -1.0, -1.0], [False, True, True, True], ARM_SPEC_MAP["A4_drop_from_mean_plus_sop"]
    )
    assert adv_1s == [0.0, 0.0, 0.0, 0.0] and mask_1s == [0.0, 0.0, 0.0, 0.0]

    # std == 0 edge case
    adv_z, _ = compute_group_advantages_and_mask(
        [0.0, 0.0, 0.0, 0.0], [False, False, False, False], ARM_SPEC_MAP["A1_keep_plus_sop"]
    )
    assert adv_z == [0.0, 0.0, 0.0, 0.0]
    adv_dz, _ = compute_group_advantages_and_mask(
        [0.0, 0.0, -1.0, -1.0], [False, False, True, True], ARM_SPEC_MAP["A4_drop_from_mean_plus_sop"]
    )
    assert adv_dz == [0.0, 0.0, 0.0, 0.0]

    # 3. Hopper L % 128 != 64 repack guard test
    dummy_p = torch.arange(10, 30, dtype=torch.long)  # len 20
    dummy_c = torch.arange(30, 75, dtype=torch.long)  # len 45 -> tot = 65, tot - 1 = 64 (% 128 == 64!)
    repacked_64 = repack_right_padded([dummy_p], [dummy_c], pad_id=0, device=torch.device("cpu"))
    assert (repacked_64["packed_ids"].shape[1] - 1) % 128 != 64

    # 4. Robust math answer extraction & SymPy/numeric equivalence grader tests
    assert extract_last_boxed("Work... \\boxed{\\frac{14}{3}}.") == "\\frac{14}{3}"
    assert extract_last_boxed("Answer is $\\boxed 9$.") == "9"
    assert verify_math_answer("Therefore \\boxed{\\frac{14}{3}}", "14/3", False) == 1.0
    assert verify_math_answer("Therefore \\boxed{\\frac{3}4}", "0.75", False) == 1.0
    assert verify_math_answer("Therefore \\boxed{14/3}", "\\dfrac{14}{3}", False) == 1.0
    assert verify_math_answer("Therefore \\boxed{14/3}", "\\frac{14}{3}", True) == 0.0  # truncated -> 0
    assert verify_math_answer("So \\boxed{90}", "90^\\circ", False) == 1.0
    assert verify_math_answer("So \\boxed{5}", "x = 5", False) == 1.0
    assert verify_math_answer("So \\boxed{(3, \\pi/2)}", "\\left( 3, \\frac{\\pi}{2} \\right)", False) == 1.0
    assert verify_math_answer("So \\boxed{-2, 1}", "1,-2", False) == 1.0
    assert verify_math_answer("So \\boxed{42}", "43", False) == 0.0
    if _SYMPY_AVAILABLE:
        assert verify_math_answer("So \\boxed{\\sqrt{117}}", "3\\sqrt{13}", False) == 1.0
        assert verify_math_answer("So \\boxed{-q + p}", "p - q", False) == 1.0
        assert verify_math_answer("So \\boxed{-5i + 6}", "6 - 5i", False) == 1.0

    return {
        "passed": True,
        "sympy_available": _SYMPY_AVAILABLE,
        "trl_group_adv_max_err": trl_parity_err,
        "drop_zero_sum_residual": drop_surv_sum,
        "hopper_l64_repack_padded_len": int(repacked_64["packed_ids"].shape[1] - 1),
        "elapsed_seconds": round(time.perf_counter() - t0, 4),
    }


# =============================================================================
# 10. Training Step (Exact Dr. GRPO Constant `1 / L_max` + Schulman k3 KL)
# =============================================================================


def train_one_step(
    model: nn.Module,
    ref_model: nn.Module,
    opt: Any,
    roll: dict[str, Any],
    *,
    advantages: list[float],
    seq_mask: list[float],
    l_max: int,
    beta_kl: float,
    grad_clip: float,
    mb_size: int,
    device: torch.device,
) -> dict[str, float | int]:
    """Execute one exact on-policy Dr. GRPO (`1 / (N_seq * L_max)`) + beta_KL step across microbatches.

    Enforces `0` NaNs on every forward/backward/step via hard assertions.
    """
    packed_ids = roll["packed_ids"]
    packed_attn = roll["packed_attn"]
    rmask = roll["rmask"]
    tot_lens = roll["tot_lens"]

    n_seq = int(packed_ids.shape[0])
    adv_t = torch.tensor(advantages, dtype=torch.float32, device=device)
    seq_mask_t = torch.tensor(seq_mask, dtype=torch.float32, device=device)
    eff_rmask = rmask * seq_mask_t.unsqueeze(-1)

    total_active_toks = float(eff_rmask.sum().item())
    denom_val = float(n_seq * l_max)  # Exact Dr. GRPO constant 1 / (N_seq * L_max) across ALL 4 arms!

    # Compute exact reference logprobs once (detached), using matched microbatch trimming!
    ref_lp_all = compute_batched_logprobs_nodiff(
        ref_model, packed_ids, packed_attn, mb_size=mb_size, tot_lens=tot_lens
    )

    if total_active_toks < 1.0:
        # All completions truncated in a masked arm -> zero gradient step, still measure KL cleanly
        cur_lp_all = compute_batched_logprobs_nodiff(
            model, packed_ids, packed_attn, mb_size=mb_size, tot_lens=tot_lens
        )
        kl_all = float(schulman_k3_kl(cur_lp_all, ref_lp_all, rmask).sum().item() / max(1.0, float(rmask.sum().item())))
        return {
            "kl_to_ref": kl_all,
            "kl_to_ref_active": 0.0,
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
    total_loss_val = 0.0

    max_pack_len = int(packed_ids.shape[1])
    for m0 in range(0, n_seq, mb_size):
        m1 = min(n_seq, m0 + mb_size)
        # Right-trim microbatch cleanly to its local max length while preserving (L-1) % 128 != 64
        mb_max_tot = max(2, int(tot_lens[m0:m1].max().item()))
        if (mb_max_tot - 1) % 128 == 64:
            mb_max_tot = min(max_pack_len, mb_max_tot + 1)
        mb_t = mb_max_tot - 1

        mb_ids = packed_ids[m0:m1, :mb_max_tot]
        mb_attn = packed_attn[m0:m1, :mb_max_tot]
        mb_pos = torch.arange(mb_t, dtype=torch.long, device=device).unsqueeze(0).expand(m1 - m0, -1)
        mb_rmask = rmask[m0:m1, :mb_t]
        mb_eff_rmask = eff_rmask[m0:m1, :mb_t]
        mb_ref_lp = ref_lp_all[m0:m1, :mb_t]
        mb_adv = adv_t[m0:m1]

        lp_mb = forward_right_padded_logprobs(model, mb_ids, mb_attn, position_ids=mb_pos)
        assert torch.isfinite(lp_mb).all(), "Non-finite logprobs in forward pass!"

        # On-policy TRL GRPO (`num_iterations=1`): old_lp = lp.detach() -> ratio=1, exact PG grad = -adv * d(lp)
        old_lp_mb = lp_mb.detach()
        log_ratio = masked_select_zero(mb_eff_rmask, (lp_mb - old_lp_mb).clamp(-8.0, 8.0))
        ratio = torch.exp(log_ratio)
        adv_tok = mb_adv.unsqueeze(-1)
        surr1 = ratio * adv_tok
        surr2 = torch.clamp(ratio, 0.8, 1.2) * adv_tok
        tok_pg = -torch.minimum(surr1, surr2)

        tok_kl_act = schulman_k3_kl(lp_mb, mb_ref_lp, mb_eff_rmask)
        tok_loss = masked_select_zero(mb_eff_rmask, tok_pg + float(beta_kl) * tok_kl_act)
        loss_mb = tok_loss.sum() / denom_val

        assert torch.isfinite(loss_mb), f"Non-finite loss detected: {loss_mb.item()}"
        loss_mb.backward()
        total_loss_val += float(loss_mb.detach().item())

        with torch.no_grad():
            tok_kl_all = schulman_k3_kl(lp_mb.detach(), mb_ref_lp, mb_rmask)
            kl_all_num += float(tok_kl_all.sum().item())
            kl_all_den += float(mb_rmask.sum().item())
            kl_act_num += float(tok_kl_act.detach().sum().item())
            kl_act_den += float(mb_eff_rmask.sum().item())

    # Assert every parameter gradient is finite BEFORE clipping/stepping
    for name, p in model.named_parameters():
        if p.grad is not None and not torch.isfinite(p.grad).all():
            raise RuntimeError(f"Non-finite gradient detected in parameter `{name}`!")

    grad_norm = float(torch.nn.utils.clip_grad_norm_(model.parameters(), float(grad_clip)).item())
    assert math.isfinite(grad_norm), f"Non-finite grad_norm detected: {grad_norm}"

    opt.step()
    assert check_model_finite(model), "Non-finite model weights detected after optimizer.step()!"

    return {
        "kl_to_ref": kl_all_num / max(1.0, kl_all_den),
        "kl_to_ref_active": kl_act_num / max(1.0, kl_act_den),
        "grad_norm": grad_norm,
        "loss": total_loss_val,
        "nan_detected": 0,
    }


# =============================================================================
# 11. Per-Seed Runner & Pairwise Contrasts
# =============================================================================


def compute_arm_contrasts(arms_dict: dict[str, Any]) -> dict[str, Any]:
    """Compute direct orthogonal contrasts matching G2-S0 predictions."""
    contrasts: dict[str, Any] = {}
    pairs = (
        ("A1_minus_A4_keep_vs_drop_under_sop", "A1_keep_plus_sop", "A4_drop_from_mean_plus_sop"),
        ("A1_minus_A3_keep_vs_unmasked_under_sop", "A1_keep_plus_sop", "A3_unmasked_plus_sop"),
        ("A1_minus_A2_sop_effect_under_keep", "A1_keep_plus_sop", "A2_keep_only"),
        ("A4_minus_A3_drop_vs_unmasked_under_sop", "A4_drop_from_mean_plus_sop", "A3_unmasked_plus_sop"),
    )
    for label, a_hi, a_lo in pairs:
        if a_hi in arms_dict and a_lo in arms_dict:
            if arms_dict[a_hi].get("status") != "completed" or arms_dict[a_lo].get("status") != "completed":
                continue
            s_hi = arms_dict[a_hi]["summary"]
            s_lo = arms_dict[a_lo]["summary"]
            sf_hi = s_hi["pooled_mean_adv_short_fail"]
            sf_lo = s_lo["pooled_mean_adv_short_fail"]
            contrasts[label] = {
                "delta_eval_final_pass1": round(s_hi["eval_final_pass1"] - s_lo["eval_final_pass1"], 6),
                "delta_eval_final_trunc_rate": round(s_hi["eval_final_trunc_rate"] - s_lo["eval_final_trunc_rate"], 6),
                "delta_eval_final_mean_len": round(s_hi["eval_final_mean_len"] - s_lo["eval_final_mean_len"], 2),
                "delta_pos_fail_grp_frac": round(s_hi["pooled_pos_fail_grp_frac"] - s_lo["pooled_pos_fail_grp_frac"], 6),
                "delta_pooled_mean_adv_surv_net": round(s_hi["pooled_mean_adv_surv_net"] - s_lo["pooled_mean_adv_surv_net"], 6),
                "delta_pooled_mean_adv_all_net": round(s_hi["pooled_mean_adv_all_net"] - s_lo["pooled_mean_adv_all_net"], 6),
                "delta_pooled_mean_adv_short_fail": (
                    round(sf_hi - sf_lo, 6) if (sf_hi is not None and sf_lo is not None) else None
                ),
            }

    if (
        "A1_keep_plus_sop" in arms_dict
        and "A2_keep_only" in arms_dict
        and arms_dict["A1_keep_plus_sop"].get("status") == "completed"
        and arms_dict["A2_keep_only"].get("status") == "completed"
    ):
        a1_net = arms_dict["A1_keep_plus_sop"]["summary"]["pooled_mean_adv_all_net"]
        a2_net = arms_dict["A2_keep_only"]["summary"]["pooled_mean_adv_all_net"]
        contrasts["sop_amplification_ratio_A1_over_A2_all_net"] = (
            round(abs(a1_net) / abs(a2_net), 4) if abs(a2_net) > 1e-12 else None
        )
    return contrasts


def run_seed(
    model: nn.Module,
    ref_model: nn.Module,
    tokenizer: Any,
    *,
    seed: int,
    arms_to_run: list[ArmSpecG2S1],
    args: argparse.Namespace,
    device: torch.device,
    pad_id: int,
    eos_ids: list[int],
    is_smoke: bool,
    model_name: str,
    smoke_backend: str | None,
    unit_rec: dict[str, Any],
    right_pad_err: float,
) -> dict[str, Any]:
    t_seed = time.perf_counter()

    steps = args.steps if args.steps > 0 else (2 if is_smoke else 24)
    prompts_per_step = args.prompts_per_step if args.prompts_per_step > 0 else 4
    group_size = args.group_size if args.group_size > 0 else 8
    l_max = args.max_new_tokens if args.max_new_tokens > 0 else (16 if is_smoke else 1024)
    l_cache = args.l_cache if args.l_cache >= 0 else (max(1, l_max // 4) if is_smoke else 256)
    sop_c = float(args.sop_c)
    lr = args.lr if args.lr > 0 else (5e-4 if is_smoke else 1e-6)
    beta_kl = float(args.beta_kl)
    grad_clip = float(args.grad_clip)
    eval_every = args.eval_every if args.eval_every > 0 else (2 if is_smoke else 8)
    n_eval = args.n_eval if args.n_eval > 0 else (8 if is_smoke else 128)
    eval_batch_size = args.eval_batch_size if args.eval_batch_size > 0 else (8 if is_smoke else 64)
    mb_size = args.microbatch_size if args.microbatch_size > 0 else (8 if is_smoke else 4)

    out_path = args.out if getattr(args, "out", None) is not None else (args.out_dir / f"g2_s1_trl_group_soft_ramp_s{seed}.json")

    if is_smoke:
        train_recs, eval_recs, dataset_info = build_smoke_datasets(seed, n_train=max(32, steps * prompts_per_step), n_eval=n_eval)
    else:
        train_recs, eval_recs, dataset_info = load_g2_s1_datasets(tokenizer, seed=seed, n_eval=n_eval)

    eval_steps = sorted({0, steps, *[s for s in range(eval_every, steps + 1, eval_every)]})

    # Optional resume from existing seed JSON
    existing_arms: dict[str, Any] = {}
    existing_ev0: dict[str, Any] | None = None
    if args.resume and out_path.exists():
        try:
            prev = json.loads(out_path.read_text(encoding="utf-8"))
            for aname, arec in prev.get("arms", {}).items():
                if arec.get("status") == "completed":
                    existing_arms[aname] = arec
            existing_ev0 = prev.get("step0_eval")
            print(f"[G2-S1 s{seed}] Resuming with {len(existing_arms)} completed arm(s): {sorted(existing_arms)}", flush=True)
        except Exception as exc:
            print(f"[WARN] Failed to load existing {out_path} for resume ({exc}); starting fresh.", flush=True)

    restore_model_from_ref(model, ref_model)
    if existing_ev0 is not None:
        ev0 = existing_ev0
    else:
        ev0 = evaluate_greedy(
            model,
            ref_model,
            tokenizer,
            eval_recs,
            max_new_tokens=l_max,
            pad_id=pad_id,
            eos_ids=eos_ids,
            device=device,
            is_smoke=is_smoke,
            eval_seed=seed + 9000,
            eval_batch_size=eval_batch_size,
            mb_size=mb_size,
        )
    print(
        f"\n[G2-S1 s{seed} | Step 0 Greedy Eval (N={ev0['n_eval']}, L_max={l_max})] "
        f"pass@1={ev0['pass1']:.4f} trunc={ev0['trunc_rate']:.4f} len={ev0['mean_len']:.1f} "
        f"levels={ev0['level_pass1']} ({ev0['eval_seconds']:.1f}s)",
        flush=True,
    )

    receipt: dict[str, Any] = {
        "experiment": "G2_S1_trl_group_soft_ramp",
        "track": "G2-S1",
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
        "env": {
            "python": platform.python_version(),
            "torch": torch.__version__,
            "numpy": np.__version__,
            "sympy_available": _SYMPY_AVAILABLE,
        },
        "hyperparams": {
            "steps": steps,
            "prompts_per_step": prompts_per_step,
            "group_size": group_size,
            "completions_per_step": prompts_per_step * group_size,
            "rollouts_per_arm": steps * prompts_per_step * group_size,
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
            "n_eval": len(eval_recs),
            "eval_batch_size": eval_batch_size,
            "microbatch_size": mb_size,
            "grad_checkpointing": bool(args.grad_checkpointing),
        },
        "dataset_info": dataset_info,
        "unit_assertions": unit_rec,
        "step0_eval": ev0,
        "arms": dict(existing_arms),
        "arm_contrasts": {},
        "total_nan_steps": 0,
        "peak_gpu_memory_gb": None,
        "status": "running",
    }
    atomic_write_json(out_path, receipt)

    for spec in arms_to_run:
        if spec.name in existing_arms:
            print(f"  [G2-S1 s{seed} | {spec.name}] Skipping already-completed arm (--resume).", flush=True)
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
                "mask_truncated_completions": spec.mask_truncated_completions,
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
        atomic_write_json(out_path, receipt)

        # Pooled accumulators for exact rollout-weighted arm summary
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
            all_seq_mask: list[float] = []
            for p_idx in range(prompts_per_step):
                s0 = p_idx * group_size
                s1 = s0 + group_size
                g_adv, g_mask = compute_group_advantages_and_mask(
                    tot_rewards[s0:s1], truncated[s0:s1], spec, eps=STD_EPS
                )
                all_adv.extend(g_adv)
                all_seq_mask.extend(g_mask)

            diag = compute_step_diagnostics(
                acc_rewards=acc_rewards,
                sop_penalties=sop_pens,
                advantages=all_adv,
                seq_mask=all_seq_mask,
                truncated=truncated,
                lengths=lengths,
                prompts_per_step=prompts_per_step,
                group_size=group_size,
                l_max=l_max,
                l_cache=l_cache,
            )

            # Enforce exact DROP zero-sum residual < 1e-6 on every step!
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
                seq_mask=all_seq_mask,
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
                "grad_norm": round(float(train_out["grad_norm"]), 6),
                "loss": round(float(train_out["loss"]), 6),
                "nan_steps": nan_steps,
                "step_seconds": round(time.perf_counter() - t_st, 2),
                "counts": cnts,
            }
            arm_rec["step_logs"].append(step_entry)
            arm_rec["nan_steps"] = nan_steps
            arm_rec["max_drop_zero_sum_residual"] = max_drop_residual

            sf_disp = f"{step_entry['mean_adv_short_fail']:+.3f}" if step_entry["mean_adv_short_fail"] is not None else "  n/a"
            print(
                f"  [G2-S1 s{seed} | {spec.name:26s}] step {step:2d}/{steps} | "
                f"tr_p1={step_entry['train_pass1']:.3f} trunc={step_entry['train_trunc_rate']:.3f} "
                f"len={step_entry['train_mean_len']:5.1f} | posF_grp={step_entry['pos_fail_grp_frac']:.2f} "
                f"adv_sF={sf_disp} adv_surv={step_entry['mean_adv_surv_net']:+.4f} | "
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
                    eval_seed=seed + 9000,
                    eval_batch_size=eval_batch_size,
                    mb_size=mb_size,
                )
                arm_rec["eval_checkpoints"][str(step)] = ev
                print(
                    f"    -> [EVAL step {step:2d} | {spec.name:26s}] "
                    f"pass@1={ev['pass1']:.4f} trunc={ev['trunc_rate']:.4f} len={ev['mean_len']:.1f} "
                    f"KL={ev['kl_to_ref']:.4f} ({ev['eval_seconds']:.1f}s)",
                    flush=True,
                )
                atomic_write_json(out_path, receipt)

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
            "train_mean_pass1": round(pool_n_success / float(max(1, pool_n_total)), 6),
            "train_mean_trunc_rate": round(pool_n_trunc / float(max(1, pool_n_total)), 6),
            "train_mean_len": round(float(np.mean([s["train_mean_len"] for s in arm_rec["step_logs"]])), 2),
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
        assert nan_steps == 0, f"Arm {spec.name} had nan_steps={nan_steps}"

        receipt["arm_contrasts"] = compute_arm_contrasts(receipt["arms"])
        receipt["total_nan_steps"] = sum(int(a.get("nan_steps", 0)) for a in receipt["arms"].values())
        if device.type == "cuda":
            receipt["peak_gpu_memory_gb"] = round(torch.cuda.max_memory_allocated(device) / (1024**3), 2)
        atomic_write_json(out_path, receipt)

        del opt
        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()

    receipt["arm_contrasts"] = compute_arm_contrasts(receipt["arms"])
    receipt["total_nan_steps"] = sum(int(a.get("nan_steps", 0)) for a in receipt["arms"].values())
    assert receipt["total_nan_steps"] == 0, f"Total NaN steps nonzero: {receipt['total_nan_steps']}"
    if device.type == "cuda":
        receipt["peak_gpu_memory_gb"] = round(torch.cuda.max_memory_allocated(device) / (1024**3), 2)
    receipt["status"] = "completed"
    receipt["total_runtime_seconds"] = round(time.perf_counter() - t_seed, 2)
    atomic_write_json(out_path, receipt)
    print(
        f"\n=== [G2-S1 s{seed} COMPLETE] {out_path} | total_nan_steps={receipt['total_nan_steps']} | "
        f"{receipt['total_runtime_seconds']}s ===",
        flush=True,
    )
    return receipt


# =============================================================================
# 12. CLI Entrypoint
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


def _parse_arm_filter(raw_items: Sequence[str] | None) -> list[ArmSpecG2S1]:
    if not raw_items:
        return list(ARMS_G2_S1)
    names: list[str] = []
    for item in raw_items:
        for tok in str(item).split(","):
            tok = tok.strip()
            if tok:
                names.append(tok)
    unknown = [n for n in names if n not in ARM_SPEC_MAP]
    if unknown:
        raise ValueError(f"Unknown arm(s): {unknown}. Valid arms: {[a.name for a in ARMS_G2_S1]}")
    selected = set(names)
    return [spec for spec in ARMS_G2_S1 if spec.name in selected]


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="Wave B G2-S1: TRL scale_rewards='group' + DAPO Soft Ramp 4-Arm Orthogonal Experiment"
    )
    p.add_argument("--smoke", action="store_true", help="Fast $0 CPU smoke verification (tiny 2L H64 V256 Qwen2, 4 arms x 2 steps)")
    p.add_argument("--cpu-smoke", action="store_true", help="Alias for --smoke")
    p.add_argument("--model", type=str, default="Qwen/Qwen2.5-3B-Instruct")
    p.add_argument("--seeds", nargs="+", type=str, default=["42"], help="Seed(s), e.g. --seeds 42 or --seeds 42,43")
    p.add_argument(
        "--arms",
        nargs="+",
        type=str,
        default=None,
        help="Optional subset of arms (comma or space separated): " + ", ".join(a.name for a in ARMS_G2_S1),
    )
    p.add_argument("--steps", type=int, default=0, help="Training steps per arm (default: 24 GPU, 2 smoke)")
    p.add_argument("--prompts-per-step", type=int, default=0, help="Prompts per step (default: 4)")
    p.add_argument("--group-size", type=int, default=0, help="Completions G per prompt (default: 8)")
    p.add_argument("--max-new-tokens", type=int, default=0, help="L_max completion budget (default: 1024 GPU, 16 smoke)")
    p.add_argument("--l-cache", type=int, default=-1, help="DAPO soft ramp cache window L_cache (default: 256 GPU, 4 smoke)")
    p.add_argument("--sop-c", type=float, default=1.0, help="DAPO soft overlong penalty strength c (default: 1.0)")
    p.add_argument("--lr", type=float, default=0.0, help="Learning rate (default: 1e-6 GPU, 5e-4 smoke)")
    p.add_argument("--beta-kl", type=float, default=0.01, help="Frozen-ref Schulman k3 KL penalty beta (default: 0.01)")
    p.add_argument("--grad-clip", type=float, default=1.0, help="Max L2 grad norm clip (default: 1.0)")
    p.add_argument("--temperature", type=float, default=1.0, help="Training rollout sampling temperature (default: 1.0)")
    p.add_argument("--top-p", type=float, default=1.0, help="Training rollout nucleus top-p (default: 1.0)")
    p.add_argument("--eval-every", type=int, default=0, help="Eval checkpoint cadence in steps (default: 8 GPU, 2 smoke)")
    p.add_argument("--n-eval", type=int, default=0, help="Held-out MATH-500 L3-5 eval size (default: 128 GPU, 8 smoke)")
    p.add_argument("--eval-batch-size", type=int, default=0, help="Greedy eval batch size (default: 64 GPU, 8 smoke)")
    p.add_argument("--microbatch-size", type=int, default=0, help="Training microbatch size in sequences (default: 4 GPU, 8 smoke)")
    p.add_argument(
        "--optimizer",
        choices=("fp32_master_adamw", "bf16_adamw"),
        default="fp32_master_adamw",
        help="Optimizer (default: fp32_master_adamw to prevent BF16-RTN update sticking at lr=1e-6)",
    )
    p.add_argument("--grad-checkpointing", action="store_true", help="Enable gradient checkpointing for smaller-VRAM GPUs")
    p.add_argument("--resume", action="store_true", help="Skip arms already marked completed in existing seed JSON")
    p.add_argument(
        "--out-dir",
        type=Path,
        default=Path(__file__).resolve().parent / "results" / "wave_b",
        help="Output directory for per-seed JSON receipts",
    )
    p.add_argument(
        "--out",
        type=Path,
        default=None,
        help="Optional explicit output JSON path (overrides --out-dir)",
    )
    return p


def main(argv: Sequence[str] | None = None) -> None:
    args = build_arg_parser().parse_args(argv)
    seeds = _parse_int_csv(args.seeds)
    arms_to_run = _parse_arm_filter(args.arms)
    is_smoke = bool(args.smoke or args.cpu_smoke)

    unit_rec = run_g2_s1_unit_assertions()
    print(
        f"[G2-S1 Unit Assertions] PASS (trl_err={unit_rec['trl_group_adv_max_err']:.2e}, "
        f"drop_res={unit_rec['drop_zero_sum_residual']:.2e}, sympy={unit_rec['sympy_available']})",
        flush=True,
    )

    smoke_backend: str | None = None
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
        print(f"=== [G2-S1] Loading Full-Weight BF16 {model_name} on {gpu_name} ({vram_gb} GiB) ===", flush=True)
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
    print(
        f"[G2-S1] Model={model_name} | trainable_params={count_trainable_params(model):,} | "
        f"right_pad_max_err={right_pad_err:.2e} | arms={[a.name for a in arms_to_run]} | seeds={seeds}",
        flush=True,
    )

    for seed in seeds:
        run_seed(
            model,
            ref_model,
            tokenizer,
            seed=seed,
            arms_to_run=arms_to_run,
            args=args,
            device=device,
            pad_id=pad_id,
            eos_ids=eos_ids,
            is_smoke=is_smoke,
            model_name=model_name,
            smoke_backend=smoke_backend,
            unit_rec=unit_rec,
            right_pad_err=right_pad_err,
        )


if __name__ == "__main__":
    main()
