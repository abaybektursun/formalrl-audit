#!/usr/bin/env python3
"""Flagship 5 v2 (F5-v2): Confound-Free UltraFeedback KTO Clamp-after-EMA Verification.

Self-contained H200 GPU harness (with pure-PyTorch CPU `--smoke` fallback requiring no `transformers`/`scipy`)
validating the PR_02 finite-guarded detached FP64 scalar-tensor Clamp-after-EMA fix (`trl_kto_clamp_after_ema.patch`)
on real, non-saturated unpaired preference data from `HuggingFaceH4/ultrafeedback_binarized`:

  1. Real Non-Saturated Unpaired KTO Dataset (`HuggingFaceH4/ultrafeedback_binarized`):
     - `train_prefs` split strictly into disjoint-prompt 50/50 desirable/undesirable unpaired examples
       (each training prompt appears at most once with either chosen or rejected).
     - `test_prefs` held-out paired evaluation (`N_eval = 256` pairs), with verified EXACT ZERO normalized
       prompt / `prompt_id` overlap against `train_prefs`.
     - Strict `max_len <= 384` tokens (`max_prompt_len <= 160`, `max_comp_len <= 224` so even cycled KL pairs
       `(prompt_i, comp_{(i-1) % B})` never exceed `384` tokens).
  2. Full-Weight BF16 `Qwen/Qwen2.5-1.5B-Instruct` + FP32 Master AdamW:
     - `micro_bs = 4`, `grad_accum = 16` (`effective_bs = 64`), `24` optimizer steps (`1,536` unpaired examples/arm),
       `lr = 1e-6`, `beta in {0.1, 0.5}`, 2 seeds (`42, 43` default -> 16 runs total, ~20-25 min on 1x H200).
     - Strict Hopper NaN guard: `enable_cudnn_sdp(False)`, `seq_len % 128 != 64` guard on both packed and shifted
       tensors, explicit right-padding + `position_ids = arange(L-1)`, `torch.where` masking, and startup
       right-padding invariance check.
  3. Four Orthogonal Arms:
     - `trl_microbatch_clamp` : stock TRL per-microbatch `raw_kl.clamp(min=0)`
     - `ema_after_clamp`      : detached FP64 tensor EMA applied AFTER per-microbatch clamp (retains Jensen bias)
     - `clamp_after_ema`      : EXACT PR_02 finite-guarded detached FP64 scalar tensor EMA (`gamma = 0.9`,
                                zero `.item()` syncs, non-finite `nan`/`-inf`/`+inf` immunity)
     - `global_batch_oracle`  : exact global 64-example batch KL clamped once per optimizer step
  4. Strictly Non-Negative KL & Statistical Rigor:
     - Strictly non-negative Schulman `k3` KL `(exp(-log_ratio) - 1) + log_ratio >= 0` (`log_ratio = log_pi - log_ref`)
       computed in FP64 via `expm1(-lr) + lr` (both token-level and sequence-level).
     - Exact full-vocabulary forward token-level KL `sum_v p(v) (log p(v) - log p_ref(v)) >= 0` on held-out
       `test_prefs` (`n = 256` pairs, zero Monte Carlo variance).
     - Per-item correctness booleans & margins saved for exact two-sided McNemar `p`-values + 95% bootstrap CIs
       (per-seed and pooled across seeds, pure Python + NumPy).
     - Full `z0` micro-batch & step innovation std, `signed_bias_vs_global_clamped`, `signed_bias_vs_global_raw`,
       `nan_steps`, and unit assertions verifying non-finite `raw_kl` immunity + zero `.item()` syncs.
"""

from __future__ import annotations

import argparse
import ast
import copy
import gc
import hashlib
import inspect
import json
import math
import os
from pathlib import Path
import random
import re
import time
from types import SimpleNamespace
from typing import Any, Iterable, Sequence

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

# Strict Hopper (H100/H200) cuDNN SDPA backward NaN guard (pytorch/pytorch#196678)
if torch.cuda.is_available() and hasattr(torch.backends.cuda, "enable_cudnn_sdp"):
    torch.backends.cuda.enable_cudnn_sdp(False)


ARMS_F5: tuple[str, ...] = (
    "trl_microbatch_clamp",
    "ema_after_clamp",
    "clamp_after_ema",
    "global_batch_oracle",
)


# =============================================================================
# 1. Atomic JSON I/O, Pure-PyTorch Smoke Model & Hopper-Safe Right-Padding
# =============================================================================


def atomic_write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    os.replace(tmp, path)


def _parse_int_list(raw: str) -> list[int]:
    vals = [int(x.strip()) for x in str(raw).replace(" ", ",").split(",") if x.strip()]
    if not vals:
        raise ValueError(f"Expected non-empty integer list, got {raw!r}")
    return vals


def _parse_float_list(raw: str) -> list[float]:
    vals = [float(x.strip()) for x in str(raw).replace(" ", ",").split(",") if x.strip()]
    if not vals:
        raise ValueError(f"Expected non-empty float list, got {raw!r}")
    return vals


def _parse_str_list(raw: str | None) -> list[str] | None:
    if raw is None or not str(raw).strip():
        return None
    vals = [x.strip() for x in str(raw).replace(" ", ",").split(",") if x.strip()]
    return vals or None


def resolve_eos_ids(model: nn.Module, tokenizer: Any) -> list[int]:
    """Return EOS token IDs preserving priority order (tokenizer.eos_token_id first)."""
    ids: list[int] = []
    seen: set[int] = set()
    for src in (
        getattr(tokenizer, "eos_token_id", None) if tokenizer is not None else None,
        getattr(getattr(model, "generation_config", None), "eos_token_id", None),
        getattr(getattr(model, "config", None), "eos_token_id", None),
    ):
        if isinstance(src, int):
            if src not in seen:
                ids.append(src)
                seen.add(src)
        elif isinstance(src, (list, tuple, set)):
            for x in src:
                if isinstance(x, int) and x not in seen:
                    ids.append(x)
                    seen.add(x)
    return ids if ids else [2]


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
    """Pure-PyTorch Qwen2-compatible tiny causal LM fallback when `transformers` is unavailable in CPU smoke."""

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


def build_smoke_qwen2_safe(seed: int, *, dtype: torch.dtype = torch.bfloat16) -> tuple[nn.Module, int, list[int], str]:
    """Use HF `Qwen2ForCausalLM` if `transformers` is installed, else pure-PyTorch tiny fallback."""
    try:
        from transformers import Qwen2Config, Qwen2ForCausalLM  # type: ignore[import-not-found]

        torch.manual_seed(seed)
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
        model = Qwen2ForCausalLM(cfg).to(dtype=dtype)
        return model, 0, [2], "Qwen2ForCausalLM(smoke:HF,2L,H64,V32,BF16)"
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


def clone_frozen_ref_model(model: nn.Module) -> nn.Module:
    ref = copy.deepcopy(model)
    ref.eval()
    for p in ref.parameters():
        p.requires_grad_(False)
    return ref


def restore_model_from_ref(model: nn.Module, ref_model: nn.Module) -> None:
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


def repack_right_padded(
    prompt_seqs: Sequence[torch.Tensor],
    comp_seqs: Sequence[torch.Tensor],
    *,
    pad_id: int,
    device: torch.device,
) -> dict[str, torch.Tensor]:
    """Pack `[prompt_i, comp_i]` strictly RIGHT-PADDED with Hopper `seq_len % 128 != 64` guard & explicit `position_ids`."""
    n_seq = len(prompt_seqs)
    assert n_seq == len(comp_seqs) and n_seq > 0
    plens = [int(p.numel()) for p in prompt_seqs]
    rlens = [int(c.numel()) for c in comp_seqs]
    tots = [p + r for p, r in zip(plens, rlens)]
    max_tot = max(max(tots), 2)
    # Guard both packed length and shifted forward length (max_tot - 1) against Hopper cuDNN SDPA % 128 == 64 bug
    while ((max_tot - 1) % 128 == 64) or (max_tot % 128 == 64):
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
    assert (pos_ids.shape[1] % 128) != 64, "Shifted seq_len violated Hopper % 128 != 64 guard!"
    return {
        "packed_ids": packed_ids,
        "packed_attn": packed_attn,
        "position_ids": pos_ids,
        "rmask": rmask,
        "prompt_lens": torch.tensor(plens, dtype=torch.long, device=device),
        "resp_lens": torch.tensor(rlens, dtype=torch.long, device=device),
    }


def masked_select_zero(rmask: torch.Tensor, val: torch.Tensor) -> torch.Tensor:
    return torch.where(rmask > 0.5, val, torch.zeros_like(val))


def token_logprobs_from_logits(logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
    b, t, v = logits.shape
    return -F.cross_entropy(logits.float().reshape(b * t, v), targets.reshape(b * t), reduction="none").view(b, t)


def forward_right_padded_logits(
    model: nn.Module,
    packed_ids: torch.Tensor,
    packed_attn: torch.Tensor,
    *,
    position_ids: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    inp = packed_ids[:, :-1]
    tgt = packed_ids[:, 1:]
    attn = packed_attn[:, :-1]
    assert (inp.shape[1] % 128) != 64, f"Forward seq_len={inp.shape[1]} hit Hopper %128==64!"
    if position_ids is None:
        position_ids = torch.arange(inp.shape[1], dtype=torch.long, device=inp.device).unsqueeze(0).expand(inp.shape[0], -1)
    out = model(input_ids=inp, attention_mask=attn, position_ids=position_ids, use_cache=False)
    return out.logits, tgt


def forward_right_padded_logprobs(
    model: nn.Module,
    packed_ids: torch.Tensor,
    packed_attn: torch.Tensor,
    *,
    position_ids: torch.Tensor | None = None,
) -> torch.Tensor:
    logits, tgt = forward_right_padded_logits(model, packed_ids, packed_attn, position_ids=position_ids)
    return token_logprobs_from_logits(logits, tgt)


def compute_seq_logps_right_padded(
    model: nn.Module,
    prompt_seqs: Sequence[torch.Tensor],
    comp_seqs: Sequence[torch.Tensor],
    *,
    pad_id: int,
    device: torch.device,
    requires_grad: bool,
) -> torch.Tensor:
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


def verify_right_pad_invariance(model: nn.Module, pad_id: int, device: torch.device) -> float:
    was_training = model.training
    model.eval()
    with torch.no_grad():
        p1 = torch.tensor([3, 5, 7, 9], dtype=torch.long, device=device)
        c1 = torch.tensor([11, 13, 2], dtype=torch.long, device=device)
        p2 = torch.tensor([4, 6, 8, 10, 12, 14, 16], dtype=torch.long, device=device)
        c2 = torch.tensor([15, 17, 19, 21, 2], dtype=torch.long, device=device)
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


class FP32MasterAdamW:
    """Full-Weight BF16 AdamW backed by exact FP32 master weights and FP32 first/second moments."""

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

        self.names: list[str] = []
        self.params: list[nn.Parameter] = []
        self.masters: list[torch.Tensor] = []
        self.exp_avg: list[torch.Tensor] = []
        self.exp_avg_sq: list[torch.Tensor] = []
        for name, p in named_params:
            if not p.requires_grad:
                continue
            self.names.append(name)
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


# =============================================================================
# 2. Exact PR_02 Clamp-after-EMA Estimator, KTO Loss & Unit Assertions
# =============================================================================


class KTOClampAfterEMAEstimator:
    """EXACT PR_02 finite-guarded detached FP64 scalar tensor EMA (`trl_kto_clamp_after_ema.patch`).

    Matches `KTOTrainer._estimate_kl` line-for-line:
      - Zero `.item()` host-device synchronizations
      - Detached FP64 scalar tensor `_kl_ema_state` and int64 `_kl_ema_steps` on `raw_kl.device`
      - Non-finite (`nan`, `-inf`, `+inf`) micro-batches match `raw_kl.detach().clamp(min=0)` and leave
        EMA state and step counter completely untouched (both on step 0 and mid-stream)
      - Eval mode (`mode != "train"`) never mutates EMA state.
    """

    def __init__(self, kl_ema_decay: float | None = 0.9) -> None:
        if kl_ema_decay is not None and not (0.0 < kl_ema_decay < 1.0):
            raise ValueError(
                f"`kl_ema_decay` must be strictly between 0 and 1 (or None to disable), got {kl_ema_decay}."
            )
        self.kl_ema_decay = kl_ema_decay
        self._kl_ema_state: torch.Tensor | None = None
        self._kl_ema_steps: torch.Tensor | int = 0

    def estimate_kl(self, raw_kl: torch.Tensor, mode: str = "train") -> torch.Tensor:
        if self.kl_ema_decay is not None and mode == "train":
            gamma = self.kl_ema_decay
            raw_fp64 = raw_kl.detach().to(dtype=torch.float64)
            is_finite = torch.isfinite(raw_fp64)
            if self._kl_ema_state is None:
                self._kl_ema_state = torch.zeros_like(raw_fp64)
            elif (
                not isinstance(self._kl_ema_state, torch.Tensor)
                or self._kl_ema_state.device != raw_fp64.device
                or self._kl_ema_state.dtype != torch.float64
            ):
                self._kl_ema_state = torch.as_tensor(
                    self._kl_ema_state, dtype=torch.float64, device=raw_fp64.device
                ).detach()
            if self._kl_ema_steps is None or (isinstance(self._kl_ema_steps, int) and self._kl_ema_steps == 0):
                self._kl_ema_steps = torch.zeros((), dtype=torch.long, device=raw_fp64.device)
            elif not isinstance(self._kl_ema_steps, torch.Tensor) or self._kl_ema_steps.device != raw_fp64.device:
                self._kl_ema_steps = torch.as_tensor(
                    self._kl_ema_steps, dtype=torch.long, device=raw_fp64.device
                ).detach()
            safe_raw = torch.where(is_finite, raw_fp64, torch.zeros_like(raw_fp64))
            new_steps = self._kl_ema_steps + is_finite.to(dtype=torch.long)
            new_state = torch.where(
                is_finite,
                gamma * self._kl_ema_state + (1.0 - gamma) * safe_raw,
                self._kl_ema_state,
            )
            self._kl_ema_steps = new_steps.detach()
            self._kl_ema_state = new_state.detach()
            denom = 1.0 - (gamma ** self._kl_ema_steps.clamp(min=1).to(dtype=torch.float64))
            debiased = torch.clamp(self._kl_ema_state / denom, min=0.0).to(dtype=raw_kl.dtype)
            return torch.where(is_finite, debiased, raw_kl.detach().clamp(min=0))
        return raw_kl.clamp(min=0)


class KTOEMAAfterClampEstimator:
    """Ablation baseline: identical finite-guarded FP64 tensor EMA applied AFTER per-microbatch clamping."""

    def __init__(self, kl_ema_decay: float = 0.9) -> None:
        self.kl_ema_decay = float(kl_ema_decay)
        self._ema_state: torch.Tensor | None = None
        self._ema_steps: torch.Tensor | int = 0

    def estimate_kl(self, raw_kl: torch.Tensor, mode: str = "train") -> torch.Tensor:
        clamped = raw_kl.detach().clamp(min=0)
        if mode != "train":
            return clamped
        gamma = self.kl_ema_decay
        val_fp64 = clamped.to(dtype=torch.float64)
        is_finite = torch.isfinite(val_fp64)
        if self._ema_state is None or self._ema_state.device != val_fp64.device:
            self._ema_state = torch.zeros_like(val_fp64)
        if not isinstance(self._ema_steps, torch.Tensor) or self._ema_steps.device != val_fp64.device:
            self._ema_steps = torch.zeros((), dtype=torch.long, device=val_fp64.device)
        safe_val = torch.where(is_finite, val_fp64, torch.zeros_like(val_fp64))
        self._ema_steps = (self._ema_steps + is_finite.to(dtype=torch.long)).detach()
        self._ema_state = torch.where(
            is_finite,
            gamma * self._ema_state + (1.0 - gamma) * safe_val,
            self._ema_state,
        ).detach()
        denom = 1.0 - (gamma ** self._ema_steps.clamp(min=1).to(dtype=torch.float64))
        debiased = (self._ema_state / denom).to(dtype=raw_kl.dtype)
        return torch.where(is_finite, debiased, clamped)


def detrended_innovation_std(series: Sequence[float]) -> float:
    """Detrended innovation std `Std(z_t - z_{t-1}) / sqrt(2)`."""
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
) -> torch.Tensor:
    """Exact TRL `KTOTrainer._compute_loss` per-microbatch KTO loss (zero host syncs)."""
    logratios = seq_logps - ref_seq_logps
    z0_det = z0.detach().to(device=logratios.device, dtype=logratios.dtype)
    chosen_mask = labels > 0.5
    # Branchless single-tensor formula matching TRL's chosen/rejected concatenation & mean identically!
    signed_arg = torch.where(chosen_mask, logratios - z0_det, z0_det - logratios)
    weights = torch.where(
        chosen_mask,
        torch.full_like(logratios, float(desirable_weight)),
        torch.full_like(logratios, float(undesirable_weight)),
    )
    losses = weights * (1.0 - torch.sigmoid(float(beta) * signed_arg))
    return losses.mean()


def run_f5_v2_unit_assertions() -> dict[str, Any]:
    """Verify: (1) Jensen bias elimination & >8x innovation std cut, (2) PR_02 non-finite immunity
    (nan/-inf/+inf both step 0 and mid-stream), (3) zero `.item()`/`.cpu()`/`.tolist()` syncs in
    `KTOClampAfterEMAEstimator.estimate_kl` (AST + runtime checks), (4) exact non-negativity of Schulman k3 KL."""
    t0 = time.perf_counter()

    # 1. Static AST audit: ZERO host-device sync calls inside PR_02 estimate_kl
    src = inspect.getsource(KTOClampAfterEMAEstimator.estimate_kl)
    # Dedent before parsing
    lines = src.splitlines()
    indent = min((len(ln) - len(ln.lstrip()) for ln in lines if ln.strip()), default=0)
    tree = ast.parse("\n".join(ln[indent:] for ln in lines))
    forbidden_attrs = {"item", "tolist", "numpy", "cpu"}
    found_syncs: list[str] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute) and node.func.attr in forbidden_attrs:
            found_syncs.append(node.func.attr)
    assert not found_syncs, f"Forbidden host-device sync calls found in estimate_kl: {found_syncs}"

    # 2. Invalid decay rejection
    for bad_decay in (-0.1, 0.0, 1.0, 1.5):
        raised = False
        try:
            KTOClampAfterEMAEstimator(kl_ema_decay=bad_decay)
        except ValueError:
            raised = True
        assert raised, f"Expected ValueError for invalid kl_ema_decay={bad_decay}"

    # 3. Stationary Jensen bias & innovation std verification (exact PR_02 test protocol)
    est = KTOClampAfterEMAEstimator(kl_ema_decay=0.9)
    est_post = KTOEMAAfterClampEstimator(kl_ema_decay=0.9)
    gen = torch.Generator().manual_seed(42)
    true_kl = 0.2
    raw_stream = true_kl + 1.0 * torch.randn(4000, generator=gen)

    mb_clamped: list[float] = []
    ema_after: list[float] = []
    clamp_after: list[float] = []
    for raw in raw_stream:
        mb_clamped.append(float(raw.clamp(min=0).item()))
        ema_after.append(float(est_post.estimate_kl(raw, mode="train").item()))
        out_pre = est.estimate_kl(raw, mode="train")
        assert isinstance(out_pre, torch.Tensor) and not out_pre.requires_grad and out_pre.device == raw.device
        clamp_after.append(float(out_pre.item()))

    burn = 200
    mb_t = torch.tensor(mb_clamped[burn:])
    post_t = torch.tensor(ema_after[burn:])
    pre_t = torch.tensor(clamp_after[burn:])
    bias_mb = float(mb_t.mean().item() - true_kl)
    bias_post = float(post_t.mean().item() - true_kl)
    bias_pre = float(pre_t.mean().item() - true_kl)
    innov_mb = detrended_innovation_std(mb_clamped[burn:])
    innov_pre = detrended_innovation_std(clamp_after[burn:])

    assert abs(bias_pre) < abs(bias_mb) / 10.0, f"Expected >10x bias cut vs TRL clamp: {bias_pre} vs {bias_mb}"
    assert abs(bias_pre) < abs(bias_post) / 10.0, f"Expected >10x bias cut vs EMA-after-clamp: {bias_pre} vs {bias_post}"
    assert innov_pre < innov_mb / 8.0, f"Expected >8x innovation std cut: {innov_pre} vs {innov_mb}"

    # Eval mode must not mutate EMA state
    assert est._kl_ema_state is not None and isinstance(est._kl_ema_steps, torch.Tensor)
    prev_state = est._kl_ema_state.clone()
    prev_steps = est._kl_ema_steps.clone()
    eval_val = est.estimate_kl(torch.tensor(-5.0), mode="eval")
    assert float(eval_val.item()) == 0.0
    assert not est._kl_ema_state.requires_grad
    assert torch.equal(est._kl_ema_state, prev_state)
    assert torch.equal(est._kl_ema_steps, prev_steps)

    # 4. Exact non-finite immunity for nan, -inf, +inf (both mid-stream and step 0)
    nonfinite_checks: dict[str, bool] = {}
    for label, bad_val, check_fn in (
        ("nan", float("nan"), lambda t: bool(torch.isnan(t))),
        ("-inf", float("-inf"), lambda t: bool(torch.isfinite(t)) and float(t.item()) == 0.0),
        ("+inf", float("inf"), lambda t: bool(torch.isposinf(t))),
    ):
        e_test = KTOClampAfterEMAEstimator(kl_ema_decay=0.9)
        e_ref = KTOClampAfterEMAEstimator(kl_ema_decay=0.9)
        for x in (0.4, -0.2, 0.8, 0.1):
            t_x = torch.tensor(x, dtype=torch.float32)
            e_test.estimate_kl(t_x, mode="train")
            e_ref.estimate_kl(t_x, mode="train")

        st_before = e_test._kl_ema_state.clone()  # type: ignore[union-attr]
        sp_before = e_test._kl_ema_steps.clone()  # type: ignore[union-attr]
        bad_t = torch.tensor(bad_val, dtype=torch.float32)
        bad_out = e_test.estimate_kl(bad_t, mode="train")
        assert check_fn(bad_out) and check_fn(bad_t.clamp(min=0))
        assert torch.equal(e_test._kl_ema_state, st_before)  # type: ignore[arg-type]
        assert torch.equal(e_test._kl_ema_steps, sp_before)  # type: ignore[arg-type]

        for x in (0.3, -0.5, 0.6):
            t_x = torch.tensor(x, dtype=torch.float32)
            got = e_test.estimate_kl(t_x, mode="train")
            want = e_ref.estimate_kl(t_x, mode="train")
            assert bool(torch.isfinite(got))
            torch.testing.assert_close(got, want, rtol=0.0, atol=0.0)

        # Very first step (_kl_ema_steps == 0)
        fresh = KTOClampAfterEMAEstimator(kl_ema_decay=0.9)
        first_out = fresh.estimate_kl(bad_t, mode="train")
        assert check_fn(first_out)
        assert int(fresh._kl_ema_steps.item()) == 0  # type: ignore[union-attr]
        assert float(fresh._kl_ema_state.item()) == 0.0  # type: ignore[union-attr]
        next_val = fresh.estimate_kl(torch.tensor(0.42, dtype=torch.float32), mode="train")
        assert int(fresh._kl_ema_steps.item()) == 1  # type: ignore[union-attr]
        torch.testing.assert_close(next_val, torch.tensor(0.42, dtype=torch.float32), rtol=1e-6, atol=1e-6)
        nonfinite_checks[label] = True

    # 5. Schulman k3 non-negativity across extreme log-ratios
    test_lr = torch.linspace(-50.0, 50.0, 2001, dtype=torch.float64)
    lr_c = test_lr.clamp(-30.0, 30.0)
    k3_vals = torch.expm1(-lr_c) + lr_c
    assert float(k3_vals.min().item()) >= -1e-15, f"Schulman k3 dipped negative: {k3_vals.min().item()}"

    # 6. Branchless kto_microbatch_loss matches reference chosen/rejected split identically
    slp = torch.tensor([-10.2, -8.5, -12.1, -9.4], dtype=torch.float32)
    rlp = torch.tensor([-10.0, -9.0, -11.8, -9.1], dtype=torch.float32)
    lbl = torch.tensor([1.0, 0.0, 1.0, 0.0], dtype=torch.float32)
    z0_t = torch.tensor(0.35, dtype=torch.float32)
    l_new = kto_microbatch_loss(slp, rlp, lbl, z0_t, beta=0.5)
    c_l = 1.0 - torch.sigmoid(0.5 * ((slp[lbl > 0.5] - rlp[lbl > 0.5]) - z0_t))
    r_l = 1.0 - torch.sigmoid(0.5 * (z0_t - (slp[lbl <= 0.5] - rlp[lbl <= 0.5])))
    l_ref = torch.cat([c_l, r_l], dim=0).mean()
    torch.testing.assert_close(l_new, l_ref, rtol=1e-6, atol=1e-6)

    # 7. Exact two-sided McNemar binomial p-value verification on analytical test cases
    mc1 = exact_mcnemar_test([True] * 10 + [False] * 5, [False] * 10 + [False] * 5)
    assert mc1["n10_a_only"] == 10 and mc1["n01_b_only"] == 0
    assert abs(mc1["exact_p_value"] - (2.0 / 1024.0)) < 1e-11, f"McNemar case 1 wrong: {mc1}"
    mc2 = exact_mcnemar_test([True] * 8 + [False] * 2, [False] * 8 + [True] * 2)
    assert abs(mc2["exact_p_value"] - (112.0 / 1024.0)) < 1e-11, f"McNemar case 2 wrong: {mc2}"
    mc3 = exact_mcnemar_test([True] * 5 + [False] * 5, [False] * 5 + [True] * 5)
    assert abs(mc3["exact_p_value"] - 1.0) < 1e-11, f"McNemar case 3 wrong: {mc3}"

    return {
        "passed": True,
        "zero_item_syncs_ast_verified": True,
        "nonfinite_immunity_verified": nonfinite_checks,
        "mcnemar_exact_verified": True,
        "true_kl": true_kl,
        "signed_bias_trl_microbatch_clamp": round(bias_mb, 5),
        "signed_bias_ema_after_clamp": round(bias_post, 5),
        "signed_bias_clamp_after_ema": round(bias_pre, 5),
        "innov_std_trl_microbatch_clamp": round(innov_mb, 5),
        "innov_std_clamp_after_ema": round(innov_pre, 5),
        "innov_std_reduction_ratio": round(innov_mb / max(innov_pre, 1e-12), 2),
        "elapsed_seconds": round(time.perf_counter() - t0, 4),
    }


def verify_upstream_trl_kto_parity() -> dict[str, Any]:
    try:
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
# 3. Real UltraFeedback Unpaired KTO Dataset Loader (Zero Prompt Overlap)
# =============================================================================


def _norm_prompt(text: str) -> str:
    return re.sub(r"\s+", " ", text.strip().lower())


def _prompt_hash(text: str) -> str:
    return hashlib.sha256(_norm_prompt(text).encode("utf-8")).hexdigest()


def _extract_uf_prompt_and_responses(row: dict[str, Any]) -> tuple[list[dict[str, str]], str, str, str]:
    """Extract `(prompt_messages, raw_prompt_text, chosen_response, rejected_response)` from UltraFeedback row."""
    chosen = row.get("chosen")
    rejected = row.get("rejected")
    raw_prompt = str(row.get("prompt", "")).strip()

    if isinstance(chosen, list) and len(chosen) >= 2 and isinstance(rejected, list) and len(rejected) >= 2:
        prompt_msgs = [
            {"role": str(m.get("role", "user")), "content": str(m.get("content", ""))}
            for m in chosen[:-1]
        ]
        chosen_resp = str(chosen[-1].get("content", "")).strip()
        rejected_resp = str(rejected[-1].get("content", "")).strip()
        if not raw_prompt:
            raw_prompt = "\n".join(m["content"] for m in prompt_msgs).strip()
    else:
        prompt_msgs = [{"role": "user", "content": raw_prompt}]
        chosen_resp = str(chosen or "").strip()
        rejected_resp = str(rejected or "").strip()
    return prompt_msgs, raw_prompt, chosen_resp, rejected_resp


def _format_uf_prompt(tokenizer: Any, prompt_msgs: list[dict[str, str]]) -> str:
    if hasattr(tokenizer, "apply_chat_template") and getattr(tokenizer, "chat_template", None):
        return str(tokenizer.apply_chat_template(prompt_msgs, tokenize=False, add_generation_prompt=True))
    parts = [f"{m['role'].capitalize()}: {m['content']}" for m in prompt_msgs]
    return "\n".join(parts) + "\nAssistant:"


def build_ultrafeedback_kto_datasets(
    tokenizer: Any,
    *,
    n_train_examples: int,
    n_eval_pairs: int,
    eos_id: int,
    max_len: int,
    is_smoke: bool,
    train_seed: int,
    eval_seed: int = 2026,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], dict[str, Any]]:
    """Build strictly unpaired 50/50 train set & held-out paired eval set with ZERO prompt overlap.

    Every sequence satisfies `len(prompt_ids) <= max_prompt_len` and `len(comp_ids) <= max_comp_len`
    with `max_prompt_len + max_comp_len == max_len` (default `160 + 224 = 384`), guaranteeing that BOTH
    `(prompt_i, comp_i)` AND cycled KL pairs `(prompt_i, comp_{(i-1)%B})` strictly respect `<= max_len`.
    """
    assert n_train_examples % 2 == 0, f"n_train_examples must be even for 50/50 split, got {n_train_examples}"
    max_prompt_len = max(4, (max_len * 5) // 12)
    max_comp_len = max(4, max_len - max_prompt_len)

    if is_smoke:
        rng_ev = random.Random(eval_seed)
        rng_tr = random.Random(train_seed)
        eval_pairs: list[dict[str, Any]] = []
        eval_prompt_sigs: set[tuple[int, ...]] = set()
        for i in range(n_eval_pairs):
            pl = min(max_prompt_len, 5 + (i % 4))
            # Disjoint prompt token space for eval ([3..15] prefix) vs train ([16..29] prefix) -> exact 0 overlap!
            p_list = [3 + ((i + j) % 13) for j in range(pl)]
            while tuple(p_list) in eval_prompt_sigs:
                p_list[-1] = 3 + ((p_list[-1] + 1) % 13)
            eval_prompt_sigs.add(tuple(p_list))
            dl = min(max_comp_len, 6 + (i % 4))
            ul = min(max_comp_len, 6 + ((i + 1) % 4))
            # Partially overlapping token clusters so smoke preference accuracy is non-saturated!
            d_toks = [rng_ev.randint(3, 17) if rng_ev.random() < 0.72 else rng_ev.randint(12, 26) for _ in range(dl - 1)]
            u_toks = [rng_ev.randint(15, 29) if rng_ev.random() < 0.72 else rng_ev.randint(6, 20) for _ in range(ul - 1)]
            if d_toks == u_toks:
                u_toks[-1] = 29 if u_toks[-1] != 29 else 28
            eval_pairs.append(
                {
                    "id": f"smoke_ev_{i}",
                    "prompt_hash": _prompt_hash(str(p_list)),
                    "prompt_ids": torch.tensor(p_list, dtype=torch.long),
                    "desirable_ids": torch.tensor(d_toks + [eos_id], dtype=torch.long),
                    "undesirable_ids": torch.tensor(u_toks + [eos_id], dtype=torch.long),
                }
            )

        train_examples: list[dict[str, Any]] = []
        train_prompt_hashes: set[str] = set()
        half = n_train_examples // 2
        for i in range(n_train_examples):
            pl = min(max_prompt_len, 5 + (i % 4))
            p_list = [16 + ((i * 3 + j + train_seed) % 14) for j in range(pl)]
            p_hash = _prompt_hash(str(p_list))
            train_prompt_hashes.add(p_hash)
            label = 1 if i < half else 0
            cl = min(max_comp_len, 6 + (i % 5))
            if label == 1:
                c_toks = [rng_tr.randint(3, 17) if rng_tr.random() < 0.72 else rng_tr.randint(12, 26) for _ in range(cl - 1)]
            else:
                c_toks = [rng_tr.randint(15, 29) if rng_tr.random() < 0.72 else rng_tr.randint(6, 20) for _ in range(cl - 1)]
            train_examples.append(
                {
                    "id": f"smoke_tr_{i}",
                    "prompt_hash": p_hash,
                    "prompt_ids": torch.tensor(p_list, dtype=torch.long),
                    "comp_ids": torch.tensor(c_toks + [eos_id], dtype=torch.long),
                    "label": label,
                }
            )
        rng_tr.shuffle(train_examples)
        eval_hashes = {e["prompt_hash"] for e in eval_pairs}
        overlap = len(train_prompt_hashes & eval_hashes)
        assert overlap == 0, f"Smoke train/eval prompt overlap detected: {overlap}"
        meta = {
            "dataset": "smoke_synthetic_unpaired_preferences",
            "max_len": max_len,
            "max_prompt_len": max_prompt_len,
            "max_comp_len": max_comp_len,
            "n_train_examples": len(train_examples),
            "n_train_desirable": sum(e["label"] for e in train_examples),
            "n_train_undesirable": sum(1 - e["label"] for e in train_examples),
            "n_eval_pairs": len(eval_pairs),
            "train_eval_prompt_overlap": overlap,
            "n_untruncated_train": len(train_examples),
            "n_untruncated_eval": len(eval_pairs),
        }
        return train_examples, eval_pairs, meta

    # Non-smoke: real HuggingFaceH4/ultrafeedback_binarized (`train_prefs` & `test_prefs`)
    from datasets import load_dataset  # type: ignore[import-not-found]

    ds_test = load_dataset("HuggingFaceH4/ultrafeedback_binarized", split="test_prefs")
    ds_train = load_dataset("HuggingFaceH4/ultrafeedback_binarized", split="train_prefs")

    # Collect ALL test_prefs prompt hashes and prompt_ids to guarantee ZERO train/eval leakage
    all_test_hashes: set[str] = set()
    all_test_pids: set[str] = set()
    for row in ds_test:
        _, raw_p, _, _ = _extract_uf_prompt_and_responses(row)
        if raw_p:
            all_test_hashes.add(_prompt_hash(raw_p))
        pid = row.get("prompt_id")
        if pid is not None:
            all_test_pids.add(str(pid))

    def _tokenize_pair(row: dict[str, Any], allow_truncate_comp: bool) -> dict[str, Any] | None:
        prompt_msgs, raw_p, chosen_txt, rejected_txt = _extract_uf_prompt_and_responses(row)
        if not raw_p or not chosen_txt or not rejected_txt or chosen_txt == rejected_txt:
            return None
        formatted_p = _format_uf_prompt(tokenizer, prompt_msgs)
        p_ids = tokenizer.encode(formatted_p, add_special_tokens=False)
        if len(p_ids) < 4 or len(p_ids) > max_prompt_len:
            return None
        c_raw = tokenizer.encode(chosen_txt, add_special_tokens=False)
        r_raw = tokenizer.encode(rejected_txt, add_special_tokens=False)
        if len(c_raw) < 8 or len(r_raw) < 8:
            return None

        c_untrunc = len(c_raw) + 1 <= max_comp_len
        r_untrunc = len(r_raw) + 1 <= max_comp_len
        if not allow_truncate_comp and not (c_untrunc and r_untrunc):
            return None

        c_toks = c_raw[: max_comp_len - 1] if c_untrunc else c_raw[:max_comp_len]
        r_toks = r_raw[: max_comp_len - 1] if r_untrunc else r_raw[:max_comp_len]
        if c_untrunc and (not c_toks or c_toks[-1] != eos_id):
            c_toks = c_toks + [eos_id]
        if r_untrunc and (not r_toks or r_toks[-1] != eos_id):
            r_toks = r_toks + [eos_id]
        if c_toks == r_toks:
            return None
        assert len(p_ids) + len(c_toks) <= max_len and len(p_ids) + len(r_toks) <= max_len
        return {
            "prompt_hash": _prompt_hash(raw_p),
            "prompt_id": str(row.get("prompt_id", "")),
            "prompt_ids": torch.tensor(p_ids, dtype=torch.long),
            "desirable_ids": torch.tensor(c_toks, dtype=torch.long),
            "undesirable_ids": torch.tensor(r_toks, dtype=torch.long),
            "untruncated": bool(c_untrunc and r_untrunc),
        }

    # Build held-out eval pairs from test_prefs (untruncated preferred first, unique prompts)
    test_indices = list(range(len(ds_test)))
    random.Random(eval_seed).shuffle(test_indices)
    eval_pairs = []
    eval_hashes_used: set[str] = set()
    for allow_trunc in (False, True):
        if len(eval_pairs) >= n_eval_pairs:
            break
        for idx in test_indices:
            if len(eval_pairs) >= n_eval_pairs:
                break
            item = _tokenize_pair(ds_test[idx], allow_truncate_comp=allow_trunc)
            if item is None or item["prompt_hash"] in eval_hashes_used:
                continue
            eval_hashes_used.add(item["prompt_hash"])
            item["id"] = f"uf_test_{idx}"
            eval_pairs.append(item)
    assert len(eval_pairs) == n_eval_pairs, f"Insufficient UltraFeedback test_prefs pairs: {len(eval_pairs)} < {n_eval_pairs}"

    # Build unpaired train examples from train_prefs (strictly disjoint from ALL test_prefs prompts & unique per train prompt)
    train_indices = list(range(len(ds_train)))
    random.Random(train_seed).shuffle(train_indices)
    train_candidates: list[dict[str, Any]] = []
    train_hashes_used: set[str] = set()
    for allow_trunc in (False, True):
        if len(train_candidates) >= n_train_examples:
            break
        for idx in train_indices:
            if len(train_candidates) >= n_train_examples:
                break
            row = ds_train[idx]
            pid = str(row.get("prompt_id", ""))
            if pid and pid in all_test_pids:
                continue
            item = _tokenize_pair(row, allow_truncate_comp=allow_trunc)
            if item is None:
                continue
            if item["prompt_hash"] in all_test_hashes or item["prompt_hash"] in train_hashes_used:
                continue
            train_hashes_used.add(item["prompt_hash"])
            item["src_idx"] = idx
            train_candidates.append(item)
    assert len(train_candidates) == n_train_examples, (
        f"Insufficient UltraFeedback train_prefs rows: {len(train_candidates)} < {n_train_examples}"
    )

    # Strictly unpaired 50/50 split: first half keeps ONLY chosen (label=1), second half keeps ONLY rejected (label=0)
    rng_split = random.Random(train_seed + 101)
    rng_split.shuffle(train_candidates)
    half = n_train_examples // 2
    train_examples = []
    for k, item in enumerate(train_candidates):
        if k < half:
            train_examples.append(
                {
                    "id": f"uf_tr_d_{item['src_idx']}",
                    "prompt_hash": item["prompt_hash"],
                    "prompt_ids": item["prompt_ids"],
                    "comp_ids": item["desirable_ids"],
                    "label": 1,
                    "untruncated": item["untruncated"],
                }
            )
        else:
            train_examples.append(
                {
                    "id": f"uf_tr_u_{item['src_idx']}",
                    "prompt_hash": item["prompt_hash"],
                    "prompt_ids": item["prompt_ids"],
                    "comp_ids": item["undesirable_ids"],
                    "label": 0,
                    "untruncated": item["untruncated"],
                }
            )
    rng_split.shuffle(train_examples)

    overlap_eval = len(train_hashes_used & eval_hashes_used)
    overlap_all_test = len(train_hashes_used & all_test_hashes)
    assert overlap_eval == 0 and overlap_all_test == 0, f"Prompt leakage detected: {overlap_eval}/{overlap_all_test}"

    meta = {
        "dataset": "HuggingFaceH4/ultrafeedback_binarized",
        "train_split": "train_prefs (strictly disjoint-prompt unpaired 50/50)",
        "eval_split": "test_prefs (paired)",
        "max_len": max_len,
        "max_prompt_len": max_prompt_len,
        "max_comp_len": max_comp_len,
        "n_train_examples": len(train_examples),
        "n_train_unique_prompts": len(train_hashes_used),
        "n_train_desirable": sum(e["label"] for e in train_examples),
        "n_train_undesirable": sum(1 - e["label"] for e in train_examples),
        "n_eval_pairs": len(eval_pairs),
        "train_eval_prompt_overlap": overlap_eval,
        "train_full_test_split_overlap": overlap_all_test,
        "n_untruncated_train": sum(1 for e in train_examples if e["untruncated"]),
        "n_untruncated_eval": sum(1 for e in eval_pairs if e["untruncated"]),
        "mean_train_total_tokens": round(
            float(np.mean([int(e["prompt_ids"].numel() + e["comp_ids"].numel()) for e in train_examples])), 2
        ),
        "max_train_total_tokens": max(int(e["prompt_ids"].numel() + e["comp_ids"].numel()) for e in train_examples),
    }
    return train_examples, eval_pairs, meta


def precompute_kto_step_batches(
    ref_model: nn.Module,
    train_examples: list[dict[str, Any]],
    *,
    steps: int,
    micro_bs: int,
    grad_accum: int,
    pad_id: int,
    device: torch.device,
    seed: int,
) -> list[list[dict[str, Any]]]:
    """Pre-assemble fixed step micro-batches + cycled TRL KL pairs and cache frozen `pi_ref` log-probs once."""
    ref_model.eval()
    rng = random.Random(seed + 404)
    n_ex = len(train_examples)
    eff_bs = micro_bs * grad_accum

    step_batches: list[list[dict[str, Any]]] = []
    pool = list(range(n_ex))
    cursor = 0
    for _ in range(steps):
        if cursor + eff_bs > len(pool):
            rng.shuffle(pool)
            cursor = 0
        global_idxs = pool[cursor : cursor + eff_bs]
        cursor += eff_bs
        mbs: list[dict[str, Any]] = []
        for g_i in range(grad_accum):
            mb_idxs = global_idxs[g_i * micro_bs : (g_i + 1) * micro_bs]
            mb_exs = [train_examples[k] for k in mb_idxs]
            p_seqs = [e["prompt_ids"] for e in mb_exs]
            c_seqs = [e["comp_ids"] for e in mb_exs]
            # Exact TRL KTOTrainer KL-pair cycling (`kl_completions = completions[-1:] + completions[:-1]`)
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
    return step_batches


# =============================================================================
# 4. Strictly Non-Negative KL & Statistical Evaluation (McNemar + Bootstrap)
# =============================================================================


def exact_mcnemar_test(a_correct: Sequence[bool], b_correct: Sequence[bool]) -> dict[str, Any]:
    """Exact two-sided McNemar binomial test (pure Python, arbitrary precision, no scipy required)."""
    assert len(a_correct) == len(b_correct) and len(a_correct) > 0
    n10 = sum(1 for a, b in zip(a_correct, b_correct) if a and not b)
    n01 = sum(1 for a, b in zip(a_correct, b_correct) if (not a) and b)
    n_disc = n10 + n01
    if n_disc == 0:
        p_val = 1.0
    else:
        k = min(n10, n01)
        if n_disc <= 1000:
            # Python arbitrary-precision int division handles exact binomial tail without overflow
            tail_num = sum(math.comb(n_disc, j) for j in range(k + 1))
            p_val = min(1.0, 2.0 * (tail_num / (1 << n_disc)))
        else:
            # Log-sum-exp exact binomial tail for large n_disc
            log_n_fact = math.lgamma(n_disc + 1)
            log2 = math.log(2.0)
            log_terms = [
                log_n_fact - math.lgamma(j + 1) - math.lgamma(n_disc - j + 1) - n_disc * log2
                for j in range(k + 1)
            ]
            m = max(log_terms)
            tail = math.exp(m) * sum(math.exp(lt - m) for lt in log_terms)
            p_val = min(1.0, 2.0 * tail)
    return {
        "n": len(a_correct),
        "n10_a_only": n10,
        "n01_b_only": n01,
        "n_discordant": n_disc,
        "exact_p_value": float(f"{p_val:.12g}"),
    }


def bootstrap_mean_ci95(values: Sequence[float], *, n_boot: int = 2000, seed: int = 2026) -> list[float]:
    arr = np.asarray(values, dtype=np.float64)
    if arr.size == 0:
        return [0.0, 0.0]
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, arr.size, size=(n_boot, arr.size))
    means = arr[idx].mean(axis=1)
    lo, hi = np.percentile(means, [2.5, 97.5])
    return [round(float(lo), 5), round(float(hi), 5)]


def paired_bootstrap_diff_ci95(
    a_vals: Sequence[float],
    b_vals: Sequence[float],
    *,
    n_boot: int = 2000,
    seed: int = 2026,
) -> dict[str, Any]:
    a = np.asarray(a_vals, dtype=np.float64)
    b = np.asarray(b_vals, dtype=np.float64)
    diffs = a - b
    mean_diff = float(diffs.mean())
    ci = bootstrap_mean_ci95(diffs, n_boot=n_boot, seed=seed)
    return {"mean_diff": round(mean_diff, 5), "ci95": ci}


def _eval_batch_kl_and_logps(
    model: nn.Module,
    ref_model: nn.Module,
    prompt_seqs: Sequence[torch.Tensor],
    comp_seqs: Sequence[torch.Tensor],
    *,
    pad_id: int,
    device: torch.device,
    vocab_chunk_tokens: int = 256,
) -> dict[str, Any]:
    """Compute exact per-sequence logps, strictly non-negative Schulman `k3` KL, and exact forward token KL.

    All KL quantities are guaranteed `>= 0.0` pointwise:
      - Schulman `k3`: `expm1(-lr) + lr >= 0` in FP64 where `lr = (log_pi - log_ref).clamp(-30, 30)`
      - Exact forward token KL: `sum_v p(v) (log p(v) - log p_ref(v)) >= 0` in FP32 over the full vocabulary.
    """
    pack = repack_right_padded(prompt_seqs, comp_seqs, pad_id=pad_id, device=device)
    rmask = pack["rmask"]  # [B, T-1]
    rlens = pack["resp_lens"].to(dtype=torch.float64)  # [B]

    with torch.no_grad():
        logits_cur, tgt = forward_right_padded_logits(
            model, pack["packed_ids"], pack["packed_attn"], position_ids=pack["position_ids"]
        )
        logits_ref, _ = forward_right_padded_logits(
            ref_model, pack["packed_ids"], pack["packed_attn"], position_ids=pack["position_ids"]
        )
        lp_cur = token_logprobs_from_logits(logits_cur, tgt).double()
        lp_ref = token_logprobs_from_logits(logits_ref, tgt).double()

        mask_bool = rmask > 0.5
        seq_lp_cur = torch.where(mask_bool, lp_cur, torch.zeros_like(lp_cur)).sum(dim=-1)
        seq_lp_ref = torch.where(mask_bool, lp_ref, torch.zeros_like(lp_ref)).sum(dim=-1)
        mean_lp_cur = seq_lp_cur / rlens.clamp(min=1.0)

        # Strictly non-negative Schulman k3 per token: (exp(-lr) - 1) + lr >= 0 where lr = log_pi - log_ref
        lr_tok = (lp_cur - lp_ref).clamp(-30.0, 30.0)
        k3_tok_raw = torch.expm1(-lr_tok) + lr_tok
        assert float(k3_tok_raw.min().item()) >= -1e-12, f"Schulman k3 token KL negative: {k3_tok_raw.min().item()}"
        k3_tok = torch.where(mask_bool, k3_tok_raw.clamp(min=0.0), torch.zeros_like(k3_tok_raw))
        k3_seq_sum = k3_tok.sum(dim=-1)  # [B]

        # Sequence-level direct k3 on summed sequence log-ratio
        lr_seq = (seq_lp_cur - seq_lp_ref).clamp(-30.0, 30.0)
        k3_seq_direct = (torch.expm1(-lr_seq) + lr_seq).clamp(min=0.0)

        # Exact full-vocabulary forward KL sum_v p(v) (log p(v) - log p_ref(v)) >= 0 over active completion tokens
        active_idx = mask_bool.nonzero(as_tuple=False)  # [N_act, 2] -> (b, t)
        n_act = int(active_idx.shape[0])
        b_idx = active_idx[:, 0]
        t_idx = active_idx[:, 1]
        fwd_kl_active = torch.empty((n_act,), dtype=torch.float64, device=device)
        for c0 in range(0, n_act, vocab_chunk_tokens):
            c1 = min(n_act, c0 + vocab_chunk_tokens)
            lc = logits_cur[b_idx[c0:c1], t_idx[c0:c1], :].float()
            lr_v = logits_ref[b_idx[c0:c1], t_idx[c0:c1], :].float()
            log_p = F.log_softmax(lc, dim=-1)
            log_q = F.log_softmax(lr_v, dim=-1)
            p = log_p.exp()
            kl_chunk = (p * (log_p - log_q)).sum(dim=-1, dtype=torch.float64)
            assert float(kl_chunk.min().item()) >= -1e-4, f"Exact forward KL negative: {kl_chunk.min().item()}"
            fwd_kl_active[c0:c1] = kl_chunk.clamp(min=0.0)

        fwd_kl_seq_sum = torch.zeros((len(prompt_seqs),), dtype=torch.float64, device=device)
        fwd_kl_seq_sum.scatter_add_(0, b_idx, fwd_kl_active)

    return {
        "seq_lp_cur": seq_lp_cur.cpu(),
        "seq_lp_ref": seq_lp_ref.cpu(),
        "mean_lp_cur": mean_lp_cur.cpu(),
        "k3_tok_sum": float(k3_tok.sum().item()),
        "k3_seq_sum": k3_seq_sum.cpu(),
        "k3_seq_direct": k3_seq_direct.cpu(),
        "fwd_kl_tok_sum": float(fwd_kl_active.sum().item()),
        "fwd_kl_seq_sum": fwd_kl_seq_sum.cpu(),
        "n_active_tokens": n_act,
    }


def evaluate_kto_heldout(
    model: nn.Module,
    ref_model: nn.Module,
    eval_pairs: list[dict[str, Any]],
    *,
    pad_id: int,
    device: torch.device,
    eval_bs: int = 16,
    include_item_details: bool = False,
    boot_seed: int = 2026,
) -> dict[str, Any]:
    """Evaluate held-out `test_prefs` (`n = 256` pairs) with strictly non-negative Schulman `k3` & exact forward KL."""
    model.eval()
    ref_model.eval()

    d_cur_l, d_ref_l, d_mean_l = [], [], []
    u_cur_l, u_ref_l, u_mean_l = [], [], []
    k3_seq_all, k3_dir_all, fwd_seq_all = [], [], []
    tot_k3_tok = 0.0
    tot_fwd_tok = 0.0
    tot_tokens = 0

    for e0 in range(0, len(eval_pairs), eval_bs):
        sub = eval_pairs[e0 : e0 + eval_bs]
        p_s = [x["prompt_ids"] for x in sub]
        d_s = [x["desirable_ids"] for x in sub]
        u_s = [x["undesirable_ids"] for x in sub]

        res_d = _eval_batch_kl_and_logps(model, ref_model, p_s, d_s, pad_id=pad_id, device=device)
        res_u = _eval_batch_kl_and_logps(model, ref_model, p_s, u_s, pad_id=pad_id, device=device)

        d_cur_l.append(res_d["seq_lp_cur"])
        d_ref_l.append(res_d["seq_lp_ref"])
        d_mean_l.append(res_d["mean_lp_cur"])
        u_cur_l.append(res_u["seq_lp_cur"])
        u_ref_l.append(res_u["seq_lp_ref"])
        u_mean_l.append(res_u["mean_lp_cur"])

        k3_seq_all.extend([res_d["k3_seq_sum"], res_u["k3_seq_sum"]])
        k3_dir_all.extend([res_d["k3_seq_direct"], res_u["k3_seq_direct"]])
        fwd_seq_all.extend([res_d["fwd_kl_seq_sum"], res_u["fwd_kl_seq_sum"]])

        tot_k3_tok += res_d["k3_tok_sum"] + res_u["k3_tok_sum"]
        tot_fwd_tok += res_d["fwd_kl_tok_sum"] + res_u["fwd_kl_tok_sum"]
        tot_tokens += res_d["n_active_tokens"] + res_u["n_active_tokens"]

    d_cur = torch.cat(d_cur_l, dim=0)
    d_ref = torch.cat(d_ref_l, dim=0)
    d_mean = torch.cat(d_mean_l, dim=0)
    u_cur = torch.cat(u_cur_l, dim=0)
    u_ref = torch.cat(u_ref_l, dim=0)
    u_mean = torch.cat(u_mean_l, dim=0)

    d_lr = d_cur - d_ref
    u_lr = u_cur - u_ref
    margins = (d_lr - u_lr).numpy()
    raw_margins = (d_cur - u_cur).numpy()
    lennorm_margins = (d_mean - u_mean).numpy()

    correct_implicit = [bool(m > 0.0) for m in margins.tolist()]
    correct_raw = [bool(m > 0.0) for m in raw_margins.tolist()]
    correct_lennorm = [bool(m > 0.0) for m in lennorm_margins.tolist()]
    n_ties_implicit = int(np.sum(margins == 0.0))

    pref_acc = float(np.mean(correct_implicit))
    pref_acc_raw = float(np.mean(correct_raw))
    pref_acc_lennorm = float(np.mean(correct_lennorm))
    pref_margin = float(np.mean(margins))

    k3_tok_kl = tot_k3_tok / max(1, tot_tokens)
    k3_seq_kl = float(torch.cat(k3_seq_all, dim=0).mean().item())
    k3_seq_direct_kl = float(torch.cat(k3_dir_all, dim=0).mean().item())
    exact_fwd_tok_kl = tot_fwd_tok / max(1, tot_tokens)
    exact_fwd_seq_kl = float(torch.cat(fwd_seq_all, dim=0).mean().item())

    # Strict non-negativity assertions for Schulman k3 and exact forward KL
    assert k3_tok_kl >= 0.0 and math.isfinite(k3_tok_kl)
    assert k3_seq_kl >= 0.0 and math.isfinite(k3_seq_kl)
    assert k3_seq_direct_kl >= 0.0 and math.isfinite(k3_seq_direct_kl)
    assert exact_fwd_tok_kl >= 0.0 and math.isfinite(exact_fwd_tok_kl)
    assert exact_fwd_seq_kl >= 0.0 and math.isfinite(exact_fwd_seq_kl)

    out: dict[str, Any] = {
        "n_eval": len(eval_pairs),
        "n_eval_tokens": tot_tokens,
        "pref_acc": round(pref_acc, 5),
        "pref_acc_ci95": bootstrap_mean_ci95([1.0 if c else 0.0 for c in correct_implicit], seed=boot_seed),
        "pref_margin": round(pref_margin, 5),
        "pref_margin_ci95": bootstrap_mean_ci95(margins.tolist(), seed=boot_seed + 1),
        "n_ties_implicit": n_ties_implicit,
        "pref_acc_raw": round(pref_acc_raw, 5),
        "pref_acc_lennorm": round(pref_acc_lennorm, 5),
        "desirable_logratio_mean": round(float(d_lr.mean().item()), 5),
        "undesirable_logratio_mean": round(float(u_lr.mean().item()), 5),
        "schulman_k3_tok_kl": round(k3_tok_kl, 6),
        "schulman_k3_seq_kl": round(k3_seq_kl, 6),
        "schulman_k3_seq_direct_kl": round(k3_seq_direct_kl, 6),
        "exact_forward_tok_kl": round(exact_fwd_tok_kl, 6),
        "exact_forward_seq_kl": round(exact_fwd_seq_kl, 6),
    }
    if include_item_details:
        out["item_correct_implicit"] = correct_implicit
        out["item_correct_raw"] = correct_raw
        out["item_margins"] = [round(float(m), 6) for m in margins.tolist()]
    return out


# =============================================================================
# 5. Pairwise Statistical Analysis & Main Multi-Seed Multi-Beta Runner
# =============================================================================


PAIRWISE_COMPARISONS: tuple[tuple[str, str], ...] = (
    ("clamp_after_ema", "trl_microbatch_clamp"),
    ("clamp_after_ema", "ema_after_clamp"),
    ("clamp_after_ema", "global_batch_oracle"),
    ("global_batch_oracle", "trl_microbatch_clamp"),
    ("global_batch_oracle", "ema_after_clamp"),
    ("ema_after_clamp", "trl_microbatch_clamp"),
)


def compute_pairwise_arm_stats(
    arm_items: dict[str, dict[str, Any]],
    *,
    boot_seed: int = 2026,
) -> dict[str, Any]:
    stats: dict[str, Any] = {}
    for idx, (a_name, b_name) in enumerate(PAIRWISE_COMPARISONS):
        if a_name not in arm_items or b_name not in arm_items:
            continue
        a_rec = arm_items[a_name]
        b_rec = arm_items[b_name]
        key = f"{a_name}__vs__{b_name}"
        a_imp = a_rec["item_correct_implicit"]
        b_imp = b_rec["item_correct_implicit"]
        a_raw = a_rec["item_correct_raw"]
        b_raw = b_rec["item_correct_raw"]
        a_mrg = a_rec["item_margins"]
        b_mrg = b_rec["item_margins"]
        stats[key] = {
            "mcnemar_implicit_pref_acc": exact_mcnemar_test(a_imp, b_imp),
            "mcnemar_raw_pref_acc": exact_mcnemar_test(a_raw, b_raw),
            "paired_boot_delta_pref_acc": paired_bootstrap_diff_ci95(
                [1.0 if x else 0.0 for x in a_imp],
                [1.0 if x else 0.0 for x in b_imp],
                seed=boot_seed + 10 * idx,
            ),
            "paired_boot_delta_pref_margin": paired_bootstrap_diff_ci95(
                a_mrg, b_mrg, seed=boot_seed + 10 * idx + 1
            ),
        }
    return stats


def _build_cross_seed_summary(receipt: dict[str, Any], arms_use: list[str], betas: list[float]) -> dict[str, Any]:
    agg: dict[str, Any] = {}
    for beta in betas:
        beta_key = f"beta_{beta}"
        per_arm_summaries: dict[str, list[dict[str, Any]]] = {a: [] for a in arms_use}
        pooled_items: dict[str, dict[str, list[Any]]] = {
            a: {"item_correct_implicit": [], "item_correct_raw": [], "item_margins": []} for a in arms_use
        }

        for seed_key, s_rec in receipt["seeds"].items():
            del seed_key
            b_rec = s_rec.get("betas", {}).get(beta_key, {})
            for a in arms_use:
                arm_d = b_rec.get("arms", {}).get(a)
                if not arm_d or arm_d.get("status") != "completed":
                    continue
                per_arm_summaries[a].append(arm_d["summary"])
                fin = arm_d.get("final_eval_items", {})
                if fin:
                    pooled_items[a]["item_correct_implicit"].extend(fin["item_correct_implicit"])
                    pooled_items[a]["item_correct_raw"].extend(fin["item_correct_raw"])
                    pooled_items[a]["item_margins"].extend(fin["item_margins"])

        arm_agg: dict[str, Any] = {}
        scalar_keys = (
            "detrended_innov_std_mb",
            "detrended_innov_std_step",
            "signed_bias_vs_global_clamped",
            "signed_bias_vs_global_raw",
            "abs_bias_vs_global_clamped",
            "clamp_active_pct",
            "eval_final_pref_acc",
            "eval_final_pref_acc_raw",
            "eval_final_pref_acc_lennorm",
            "eval_final_pref_margin",
            "eval_final_schulman_k3_tok_kl",
            "eval_final_schulman_k3_seq_kl",
            "eval_final_exact_forward_tok_kl",
            "eval_final_exact_forward_seq_kl",
        )
        for a in arms_use:
            recs = per_arm_summaries[a]
            if not recs:
                continue
            row: dict[str, Any] = {"n_seeds": len(recs), "total_nan_steps": sum(int(r["nan_steps"]) for r in recs)}
            for k in scalar_keys:
                vals = [float(r[k]) for r in recs]
                row[f"{k}_mean"] = round(float(np.mean(vals)), 6)
                row[f"{k}_std"] = round(float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0, 6)
            if pooled_items[a]["item_correct_implicit"]:
                imp_f = [1.0 if x else 0.0 for x in pooled_items[a]["item_correct_implicit"]]
                row["pooled_n_eval"] = len(imp_f)
                row["pooled_pref_acc_ci95"] = bootstrap_mean_ci95(imp_f, seed=7001)
                row["pooled_pref_margin_ci95"] = bootstrap_mean_ci95(pooled_items[a]["item_margins"], seed=7002)
            arm_agg[a] = row

        valid_pooled = {a: d for a, d in pooled_items.items() if d["item_correct_implicit"]}
        agg[beta_key] = {
            "beta": float(beta),
            "arms": arm_agg,
            "pooled_pairwise_stats": compute_pairwise_arm_stats(valid_pooled, boot_seed=8001),
        }
    return agg


def run_f5_v2_experiment(args: argparse.Namespace) -> dict[str, Any]:
    t_all = time.perf_counter()
    unit_rec = run_f5_v2_unit_assertions()
    print(
        f"[F5-v2 Unit Assertions] PASS | zero_sync_ast={unit_rec['zero_item_syncs_ast_verified']} "
        f"nonfinite={unit_rec['nonfinite_immunity_verified']} | "
        f"bias(trl)={unit_rec['signed_bias_trl_microbatch_clamp']:+.4f} "
        f"bias(ema_after)={unit_rec['signed_bias_ema_after_clamp']:+.4f} "
        f"bias(clamp_after)={unit_rec['signed_bias_clamp_after_ema']:+.4f} "
        f"std_cut={unit_rec['innov_std_reduction_ratio']}x",
        flush=True,
    )
    trl_parity = verify_upstream_trl_kto_parity() if args.verify_upstream_trl else None

    is_smoke = bool(args.smoke or args.cpu_smoke)
    seeds = _parse_int_list(args.seeds)
    betas = _parse_float_list(args.betas)
    arms_req = _parse_str_list(args.arms)
    arms_use = [a for a in ARMS_F5 if (arms_req is None or a in arms_req)]
    assert arms_use, f"No valid arms selected from {arms_req!r}; choices={ARMS_F5}"

    micro_bs = int(args.micro_bs)
    grad_accum = int(args.grad_accum) if args.grad_accum > 0 else (4 if is_smoke else 16)
    eff_bs = micro_bs * grad_accum
    steps = int(args.steps) if args.steps > 0 else (3 if is_smoke else 24)
    eval_every = int(args.eval_every) if args.eval_every > 0 else (steps if is_smoke else 8)
    n_eval = int(args.n_eval) if args.n_eval > 0 else (16 if is_smoke else 256)
    max_len = int(args.max_len) if args.max_len > 0 else (24 if is_smoke else 384)
    lr = float(args.lr) if args.lr > 0 else (5e-4 if is_smoke else 1e-6)
    ema_gamma = float(args.ema_gamma)
    eval_bs = 8
    n_train_examples = steps * eff_bs

    if is_smoke:
        device = torch.device("cpu")
        model, pad_id, eos_ids, model_name = build_smoke_qwen2_safe(seeds[0], dtype=torch.bfloat16)
        model.to(device)
        tokenizer = None
    else:
        if not torch.cuda.is_available():
            raise RuntimeError("Non-smoke mode requires CUDA GPU; pass --smoke for local CPU verification.")
        from transformers import AutoModelForCausalLM, AutoTokenizer  # type: ignore[import-not-found]

        device = torch.device("cuda")
        model_name = str(args.model)
        gpu_name = torch.cuda.get_device_name(0)
        vram_gb = round(torch.cuda.get_device_properties(0).total_memory / (1024**3), 2)
        print(f"=== [F5-v2 KTO] Loading Full-Weight BF16 {model_name} on {gpu_name} ({vram_gb} GiB) ===", flush=True)
        tokenizer = AutoTokenizer.from_pretrained(model_name, trust_remote_code=False)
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

    out_path = Path(args.out)
    receipt: dict[str, Any] = {
        "experiment": "F5_v2_kto_ultrafeedback_clamp_after_ema",
        "track": "F5-v2",
        "mode": "smoke" if is_smoke else "flagship",
        "model": model_name,
        "device": str(device),
        "gpu_name": torch.cuda.get_device_name(0) if device.type == "cuda" else "cpu",
        "full_weight_bf16": True,
        "fp32_master_weights": True,
        "trainable_params": n_trainable,
        "right_pad_invariance_max_err": round(right_pad_err, 6),
        "hopper_guards": {
            "cudnn_sdp_disabled": bool(
                torch.cuda.is_available() and hasattr(torch.backends.cuda, "cudnn_sdp_enabled")
                and not torch.backends.cuda.cudnn_sdp_enabled()
            ),
            "seq_len_mod128_ne64_enforced": True,
            "explicit_right_padding_and_position_ids": True,
        },
        "hyperparams": {
            "seeds": seeds,
            "betas": betas,
            "arms": arms_use,
            "micro_bs": micro_bs,
            "grad_accum": grad_accum,
            "effective_batch_size": eff_bs,
            "steps": steps,
            "unpaired_examples_per_arm": n_train_examples,
            "eval_every": eval_every,
            "n_eval_pairs": n_eval,
            "max_len": max_len,
            "lr": lr,
            "ema_gamma": ema_gamma,
        },
        "unit_assertions": unit_rec,
        "upstream_trl_parity": trl_parity,
        "seeds": {},
        "cross_seed_summary": {},
        "status": "running",
    }
    atomic_write_json(out_path, receipt)

    total_nan_all = 0
    cached_eval_pairs: list[dict[str, Any]] | None = None
    cached_ev0: dict[str, Any] | None = None

    for seed in seeds:
        seed_key = f"seed_{seed}"
        train_examples, eval_pairs, data_meta = build_ultrafeedback_kto_datasets(
            tokenizer,
            n_train_examples=n_train_examples,
            n_eval_pairs=n_eval,
            eos_id=eos_ids[0],
            max_len=max_len,
            is_smoke=is_smoke,
            train_seed=seed,
            eval_seed=2026,
        )
        if cached_eval_pairs is None:
            cached_eval_pairs = eval_pairs
            restore_model_from_ref(model, ref_model)
            cached_ev0 = evaluate_kto_heldout(
                model, ref_model, cached_eval_pairs,
                pad_id=pad_id, device=device, eval_bs=eval_bs, include_item_details=False, boot_seed=2026,
            )
            print(
                f"[F5-v2 Step 0 Eval (N={len(cached_eval_pairs)})] "
                f"pref_acc_raw={cached_ev0['pref_acc_raw']:.4f} pref_acc_lennorm={cached_ev0['pref_acc_lennorm']:.4f} "
                f"k3_tok_kl={cached_ev0['schulman_k3_tok_kl']:.6f} exact_fwd_tok_kl={cached_ev0['exact_forward_tok_kl']:.6f}",
                flush=True,
            )
        else:
            eval_pairs = cached_eval_pairs
        assert cached_ev0 is not None

        step_batches = precompute_kto_step_batches(
            ref_model, train_examples,
            steps=steps, micro_bs=micro_bs, grad_accum=grad_accum,
            pad_id=pad_id, device=device, seed=seed,
        )

        seed_rec: dict[str, Any] = {
            "seed": seed,
            "dataset_meta": data_meta,
            "step0_eval": cached_ev0,
            "betas": {},
            "status": "running",
        }
        receipt["seeds"][seed_key] = seed_rec
        atomic_write_json(out_path, receipt)

        for beta in betas:
            beta_key = f"beta_{beta}"
            beta_rec: dict[str, Any] = {"beta": float(beta), "arms": {}, "pairwise_stats": {}, "status": "running"}
            seed_rec["betas"][beta_key] = beta_rec
            atomic_write_json(out_path, receipt)
            arm_final_items: dict[str, dict[str, Any]] = {}

            for arm in arms_use:
                t_arm = time.perf_counter()
                restore_model_from_ref(model, ref_model)
                torch.manual_seed(seed)
                if device.type == "cuda":
                    torch.cuda.manual_seed_all(seed)
                opt = FP32MasterAdamW(model.named_parameters(), lr=lr, betas=(0.9, 0.999), weight_decay=0.0)
                nan_steps = 0

                est_clamp_after = KTOClampAfterEMAEstimator(kl_ema_decay=ema_gamma)
                est_ema_after = KTOEMAAfterClampEstimator(kl_ema_decay=ema_gamma)

                all_z0_mb: list[float] = []
                all_raw_global_mb: list[float] = []
                all_clamped_global_mb: list[float] = []
                all_clamp_active: list[float] = []

                arm_rec: dict[str, Any] = {
                    "arm": arm,
                    "seed": seed,
                    "beta": float(beta),
                    "status": "running",
                    "nan_steps": 0,
                    "step_logs": [],
                    "eval_trajectory": [{"step": 0, **cached_ev0}],
                }
                beta_rec["arms"][arm] = arm_rec
                atomic_write_json(out_path, receipt)

                for step in range(1, steps + 1):
                    mbs = step_batches[step - 1]

                    # Compute current-theta micro-batch raw KL tensors (detached, zero host syncs!)
                    model.eval()
                    mb_raw_kl_tensors: list[torch.Tensor] = []
                    with torch.no_grad():
                        for mb in mbs:
                            kl_lp_cur = compute_seq_logps_right_padded(
                                model, mb["prompt_seqs"], mb["kl_comp_seqs"],
                                pad_id=pad_id, device=device, requires_grad=False,
                            )
                            raw_kl_t = (kl_lp_cur - mb["ref_kl_logps"].to(device)).mean().detach()
                            mb_raw_kl_tensors.append(raw_kl_t)
                    global_raw_t = torch.stack(mb_raw_kl_tensors).mean().detach()
                    global_clamped_t = global_raw_t.clamp(min=0.0).detach()

                    opt.zero_grad(set_to_none=True)
                    model.train()
                    step_z0_tensors: list[torch.Tensor] = []
                    step_loss_tensors: list[torch.Tensor] = []

                    for g_i, mb in enumerate(mbs):
                        raw_kl_t = mb_raw_kl_tensors[g_i]
                        if arm == "trl_microbatch_clamp":
                            z0_t = raw_kl_t.clamp(min=0.0)
                        elif arm == "ema_after_clamp":
                            z0_t = est_ema_after.estimate_kl(raw_kl_t, mode="train")
                        elif arm == "clamp_after_ema":
                            z0_t = est_clamp_after.estimate_kl(raw_kl_t, mode="train")
                        elif arm == "global_batch_oracle":
                            z0_t = global_clamped_t
                        else:
                            raise ValueError(arm)

                        step_z0_tensors.append(z0_t.detach())
                        seq_logps = compute_seq_logps_right_padded(
                            model, mb["prompt_seqs"], mb["comp_seqs"],
                            pad_id=pad_id, device=device, requires_grad=True,
                        )
                        loss_mb = kto_microbatch_loss(
                            seq_logps,
                            mb["ref_logps"].to(device),
                            mb["labels"].to(device),
                            z0_t,
                            beta=float(beta),
                        )
                        step_loss_tensors.append(loss_mb.detach())
                        (loss_mb / float(grad_accum)).backward()

                    gn_t = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                    losses_finite = bool(torch.isfinite(torch.stack(step_loss_tensors)).all().item())
                    gn = float(gn_t.item())
                    if losses_finite and math.isfinite(gn):
                        opt.step()
                        if not check_model_finite(model):
                            nan_steps += 1
                            raise RuntimeError(f"Non-finite weights in seed={seed} beta={beta} arm={arm} step={step}")
                    else:
                        nan_steps += 1
                        opt.zero_grad(set_to_none=True)

                    # Single post-step host read for logging
                    step_z0s = torch.stack(step_z0_tensors).float().cpu().tolist()
                    step_losses = torch.stack(step_loss_tensors).float().cpu().tolist()
                    global_raw_kl = float(global_raw_t.item())
                    global_clamped_kl = float(global_clamped_t.item())

                    for z_v in step_z0s:
                        all_z0_mb.append(float(z_v))
                        all_raw_global_mb.append(global_raw_kl)
                        all_clamped_global_mb.append(global_clamped_kl)
                        all_clamp_active.append(1.0 if z_v <= 1e-12 else 0.0)

                    step_z0_mean = float(np.mean(step_z0s))
                    arm_rec["step_logs"].append(
                        {
                            "step": step,
                            "loss": round(float(np.mean(step_losses)), 5),
                            "grad_norm": round(gn, 5) if math.isfinite(gn) else None,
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
                        is_final = step == steps
                        ev = evaluate_kto_heldout(
                            model, ref_model, eval_pairs,
                            pad_id=pad_id, device=device, eval_bs=eval_bs,
                            include_item_details=is_final, boot_seed=seed * 100 + step,
                        )
                        if is_final:
                            item_payload = {
                                "item_correct_implicit": ev.pop("item_correct_implicit"),
                                "item_correct_raw": ev.pop("item_correct_raw"),
                                "item_margins": ev.pop("item_margins"),
                            }
                            arm_final_items[arm] = item_payload
                            arm_rec["final_eval_items"] = item_payload
                        arm_rec["eval_trajectory"].append({"step": step, **ev})
                        print(
                            f"  [F5-v2 s={seed} b={beta:.1f} | {arm:20s}] step {step:2d}/{steps} | "
                            f"acc={ev['pref_acc']:.4f} raw={ev['pref_acc_raw']:.4f} mrg={ev['pref_margin']:+.3f} | "
                            f"k3_tok={ev['schulman_k3_tok_kl']:.5f} fwd_tok={ev['exact_forward_tok_kl']:.5f} | "
                            f"z0={step_z0_mean:.3f} glob={global_raw_kl:+.3f} nan={nan_steps}",
                            flush=True,
                        )
                        atomic_write_json(out_path, receipt)

                    if device.type == "cuda" and step % 8 == 0:
                        torch.cuda.empty_cache()

                ev_last = arm_rec["eval_trajectory"][-1]
                step_z0_series = [s["z0_mean"] for s in arm_rec["step_logs"]]
                bias_clamped_arr = np.asarray(all_z0_mb) - np.asarray(all_clamped_global_mb)
                bias_raw_arr = np.asarray(all_z0_mb) - np.asarray(all_raw_global_mb)

                arm_rec["status"] = "completed"
                arm_rec["runtime_seconds"] = round(time.perf_counter() - t_arm, 2)
                arm_rec["summary"] = {
                    "detrended_innov_std_mb": round(detrended_innovation_std(all_z0_mb), 6),
                    "detrended_innov_std_step": round(detrended_innovation_std(step_z0_series), 6),
                    "signed_bias_vs_global_clamped": round(float(np.mean(bias_clamped_arr)), 6),
                    "signed_bias_vs_global_raw": round(float(np.mean(bias_raw_arr)), 6),
                    "abs_bias_vs_global_clamped": round(float(np.mean(np.abs(bias_clamped_arr))), 6),
                    "clamp_active_pct": round(100.0 * float(np.mean(all_clamp_active)), 2),
                    "eval_final_pref_acc": ev_last["pref_acc"],
                    "eval_final_pref_acc_ci95": ev_last["pref_acc_ci95"],
                    "eval_final_pref_acc_raw": ev_last["pref_acc_raw"],
                    "eval_final_pref_acc_lennorm": ev_last["pref_acc_lennorm"],
                    "eval_final_pref_margin": ev_last["pref_margin"],
                    "eval_final_pref_margin_ci95": ev_last["pref_margin_ci95"],
                    "eval_final_schulman_k3_tok_kl": ev_last["schulman_k3_tok_kl"],
                    "eval_final_schulman_k3_seq_kl": ev_last["schulman_k3_seq_kl"],
                    "eval_final_exact_forward_tok_kl": ev_last["exact_forward_tok_kl"],
                    "eval_final_exact_forward_seq_kl": ev_last["exact_forward_seq_kl"],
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
            beta_rec["pairwise_stats"] = compute_pairwise_arm_stats(arm_final_items, boot_seed=seed * 1000 + int(beta * 100))
            beta_rec["status"] = "completed"
            atomic_write_json(out_path, receipt)

        seed_rec["status"] = "completed"
        atomic_write_json(out_path, receipt)

    receipt["cross_seed_summary"] = _build_cross_seed_summary(receipt, arms_use, betas)
    receipt["total_nan_steps"] = total_nan_all
    receipt["status"] = "completed"
    receipt["total_runtime_seconds"] = round(time.perf_counter() - t_all, 2)
    atomic_write_json(out_path, receipt)
    if is_smoke:
        assert total_nan_all == 0, f"Smoke failed: total_nan_steps={total_nan_all}"
    print(
        f"\n=== [F5-v2 COMPLETE] {out_path} | seeds={seeds} betas={betas} "
        f"total_nan_steps={total_nan_all} | {receipt['total_runtime_seconds']}s ===",
        flush=True,
    )
    return receipt


def build_arg_parser() -> argparse.ArgumentParser:
    default_out = Path(__file__).resolve().parent / "results" / "f5_v2_kto_ultrafeedback.json"
    p = argparse.ArgumentParser(description="F5-v2: UltraFeedback KTO Clamp-after-EMA")
    p.add_argument("--smoke", action="store_true", help="Fast $0 CPU smoke test (no transformers/scipy needed)")
    p.add_argument("--cpu-smoke", action="store_true", help="Alias for --smoke")
    p.add_argument("--out", type=Path, default=default_out, help="Output JSON receipt path")
    p.add_argument("--model", type=str, default="Qwen/Qwen2.5-1.5B-Instruct")
    p.add_argument("--seeds", type=str, default="42,43", help="Comma-separated random seeds (default: 42,43)")
    p.add_argument("--betas", type=str, default="0.1,0.5", help="Comma-separated KTO betas (default: 0.1,0.5)")
    p.add_argument("--arms", type=str, default=None, help="Optional comma-separated subset of arms")
    p.add_argument("--micro-bs", type=int, default=4)
    p.add_argument("--grad-accum", type=int, default=0, help="0 -> auto (4 smoke, 16 full)")
    p.add_argument("--steps", type=int, default=0, help="0 -> auto (3 smoke, 24 full)")
    p.add_argument("--eval-every", type=int, default=0, help="0 -> auto (steps smoke, 8 full)")
    p.add_argument("--n-eval", type=int, default=0, help="0 -> auto (16 smoke, 256 full)")
    p.add_argument("--max-len", type=int, default=0, help="0 -> auto (24 smoke, 384 full)")
    p.add_argument("--lr", type=float, default=0.0, help="0 -> auto (5e-4 smoke, 1e-6 full)")
    p.add_argument("--ema-gamma", type=float, default=0.9)
    p.add_argument("--verify-upstream-trl", action="store_true")
    return p


if __name__ == "__main__":
    run_f5_v2_experiment(build_arg_parser().parse_args())
