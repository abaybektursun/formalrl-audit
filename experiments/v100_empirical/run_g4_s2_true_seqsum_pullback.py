#!/usr/bin/env python3
"""G4-S2: TRUE Unaveraged Autoregressive Sequence-Sum Neural Pullback Curl & Frobenius (Paper 1 Sec. 5).

Self-contained H200 GPU harness (with pure-PyTorch CPU `--smoke` fallback requiring no `transformers`/`scipy`)
that replaces the per-token-mean surrogate chart of v0.9 Paper 1 Section 5 with the EXACT UNAVERAGED
autoregressive sequence log-probability pullback on real `Qwen/Qwen2.5-1.5B-Instruct` `lm_head.weight`:

    log pi_theta(y_i | x) = sum_{t=1}^{|y_i|} log softmax(W_lm_head h_{i,t})[y_{i,t}]

with cached frozen post-RMSNorm final hidden states `h_{i,t}` (ZERO subsampling, ZERO `1/|y_i|` averaging),
plus a direct side-by-side comparison against the per-token-mean surrogate `(1/|y_i|) sum_t log pi(y_{i,t})`.

Key Experimental & Mathematical Design:
  1. Real GSM8K Prompts (`4` prompts default: `1` canonical + `3` multi-prompt validation) under TWO regimes:
     - Regime A (`variable_length`): 4 distinct real model-generated completions with strictly distinct token
       lengths `|y_0| != |y_1| != |y_2| != |y_3|` (ordered so BOTH binary classes `{0, 1}` have two distinct
       lengths, maximizing `|dp ^ dA ^ dC| > 0` for Theorem 3.1 / `E1`).
     - Regime B (`length_matched`): 4 distinct real model-generated completions of IDENTICAL exact token length
       `|y_0| = |y_1| = |y_2| = |y_3| = L_match` (eliminating ALL length confounds!) selected from an on-policy
       pool so the natural unaveraged conditional softmax has `min(p_i(0)) > 0.01` (genuinely interior!).
  2. Dual Chart Calibration (both preserving the EXACT unaveraged sequence-sum Jacobian):
     - Chart 1 (`seqsum_natural`): exact unaveraged `p_i(alpha) = softmax_i(sum_t log pi_alpha(y_{i,t} | x, y_{i,<t}))`
       with ZERO logit offset (`c_i = 0`), guaranteed interior (`min(p_i) > 0.01`) on length-matched completions
       (and evaluated on variable-length whenever `min(p_i) > 0.01`).
     - Chart 2 (`seqsum_offset_interior`): exact unaveraged sequence-sum with fixed constant offsets `c_i`
       (`d_alpha c_i == 0` identically!) centering `p(0) = [0.40, 0.25, 0.20, 0.15]` without altering the exact
       unaveraged Jacobian `d_alpha log pi_alpha(y_i | x) = sum_t d_alpha log pi_alpha(y_{i,t} | x, y_{i,<t})`.
     - Chart 3 (`tokmean_surrogate_offset` & `tokmean_surrogate_natural`): side-by-side per-token-mean surrogate
       so Paper 1 Section 5 reports BOTH true unaveraged sequence-sum AND per-token-mean surrogate verbatim!
  3. Orthonormal 3D & 6D `lm_head.weight` LoRA Subspaces in FP64 + 6th-Order Central FD Verification:
     - Exact rank-1 Frobenius-orthonormal perturbations `W(alpha) = W_0 + sum_m alpha_m (u_m outer w_m)` with
       `||Delta W(alpha)||_F == ||alpha||_2` over the full `V = 151,936` vocabulary.
     - 6th-order central finite-difference verification (`max_autograd_vs_fd_err < 1e-9` across 3D & 6D!).
  4. Complete Estimator Suite (exact multinomial compositions for every `G` + `G -> inf` asymptote):
     - Length-free Binary GRPO (`G = 2, 4, 8, inf`): exact `0.0000` curl & `0.0000` Frobenius (`LEVEL_0_EXACT`)
     - Binary `1/|o_i|` GRPO/GSPO & Binary `1/|o_i|` LOO (`G = 2, 4, 8, 32, inf`): persistent `LEVEL_2_FROBENIUS`
       on variable-length sequences, exact `0.0000` on length-matched sequences
     - Graded `std`-GRPO (population-std & Bessel-std, `G = 2, 3, 4, 8, 32, inf`): `W10_1`/`W10_2` binary-vs-graded
       phase transition (`LEVEL_2_FROBENIUS` at finite `G`, persistent curl + decaying helicity at `G = 32 -> inf`)
       under TRUE unaveraged sequence-sum Jacobians on BOTH length-matched and variable-length regimes
     - Graded `std`-GRPO with `1/|o_i|` & Batch-Mean-Length LOO (`G = 2, 4, 8, 32, inf`)
     - Exact LOO (`exact_loo_const_len`, `G = 2, 4, 8, 32, inf`): exact `0.0000` (`~1e-18`) curl & Frobenius.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import gc
import json
import math
import os
from pathlib import Path
import random
import re
import time
from types import SimpleNamespace
from typing import Any, Callable, Sequence

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

# Strict Hopper (H100/H200) cuDNN SDPA backward NaN guard (pytorch/pytorch#196678)
if torch.cuda.is_available() and hasattr(torch.backends.cuda, "enable_cudnn_sdp"):
    torch.backends.cuda.enable_cudnn_sdp(False)


LOG_FACT = np.array([math.lgamma(k + 1) for k in range(129)], dtype=np.float64)

# Canonical 4-outcome reward profiles matching Paper 1 (graded_grpo_contact.tex)
# Binary uses [0, 0, 1, 1] so BOTH reward classes have 2 distinct lengths for Theorem 3.1 (eq:length-face-det)
R_BINARY_4: tuple[float, float, float, float] = (0.0, 0.0, 1.0, 1.0)
R_GRADED_4: tuple[float, float, float, float] = (0.0, 0.49, 2.0, 10.0)
P_INTERIOR_TARGET: tuple[float, float, float, float] = (0.40, 0.25, 0.20, 0.15)


# =============================================================================
# 1. Atomic JSON I/O & Pure-PyTorch Smoke Qwen2 Fallback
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
        vocab_size: int = 48,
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
                    nn.init.normal_(p, mean=0.0, std=0.12)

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
        min_new_tokens: int = 0,
        max_new_tokens: int = 24,
        num_return_sequences: int = 1,
        do_sample: bool = True,
        temperature: float = 1.0,
        top_p: float = 1.0,
        pad_token_id: int = 0,
        eos_token_id: int | list[int] | None = 2,
    ) -> torch.Tensor:
        if eos_token_id is None:
            eos_set: set[int] = set()
        elif isinstance(eos_token_id, int):
            eos_set = {eos_token_id}
        else:
            eos_set = {int(e) for e in eos_token_id}

        cur_ids = input_ids.repeat_interleave(num_return_sequences, dim=0)
        cur_attn = (
            torch.ones_like(cur_ids)
            if attention_mask is None
            else attention_mask.repeat_interleave(num_return_sequences, dim=0)
        )
        bsz = cur_ids.shape[0]
        finished = torch.zeros(bsz, dtype=torch.bool, device=cur_ids.device)
        temp = max(float(temperature), 1e-5)

        for step_t in range(int(max_new_tokens)):
            out = self.forward(input_ids=cur_ids, attention_mask=cur_attn, use_cache=False)
            next_logits = out.logits[:, -1, :].float()
            # Suppress pad always, and suppress eos while step_t < min_new_tokens
            next_logits[:, pad_token_id] = float("-inf")
            if step_t < int(min_new_tokens):
                for eid in eos_set:
                    next_logits[:, eid] = float("-inf")
            if do_sample:
                scaled = next_logits / temp
                if top_p < 1.0:
                    sorted_logits, sorted_idx = torch.sort(scaled, descending=True, dim=-1)
                    cum_p = F.softmax(sorted_logits, dim=-1).cumsum(dim=-1)
                    remove = cum_p > top_p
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
            if step_t >= int(min_new_tokens):
                for eid in eos_set:
                    finished = finished | (next_tok == eid)
            if bool(finished.all().item()):
                break
        return cur_ids


def build_smoke_qwen2_safe(seed: int, *, dtype: torch.dtype = torch.bfloat16) -> tuple[nn.Module, int, list[int], str]:
    try:
        from transformers import Qwen2Config, Qwen2ForCausalLM  # type: ignore[import-not-found]

        torch.manual_seed(seed)
        cfg = Qwen2Config(
            vocab_size=48,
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
        return model, 0, [2], "Qwen2ForCausalLM(smoke:HF,2L,H64,V48,BF16)"
    except ImportError:
        torch.manual_seed(seed)
        model = TinySmokeQwen2ForCausalLM(
            vocab_size=48,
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
        return model, 0, [2], "TinySmokeQwen2ForCausalLM(smoke:PyTorch,2L,H64,V48,BF16)"


# =============================================================================
# 2. Estimator Specifications & Exact Multinomial Composition Tables
# =============================================================================


@dataclass(frozen=True)
class EstimatorSpec:
    name: str
    reward_kind: str    # "binary" | "graded"
    adv_mode: str       # "pop_std" | "bessel_std" | "exclusive_loo"
    len_mode: str       # "none" | "per_sample_invL" | "const_lmax" | "batch_mean_len"
    g_values: tuple[int, ...]
    eps: float
    theorem_ref: str


ESTIMATOR_SPECS: tuple[EstimatorSpec, ...] = (
    EstimatorSpec(
        name="exact_loo_const_len",
        reward_kind="graded",
        adv_mode="exclusive_loo",
        len_mode="const_lmax",
        g_values=(2, 4, 8, 32),
        eps=1e-6,
        theorem_ref="Exact_Level0_DrGRPO",
    ),
    EstimatorSpec(
        name="binary_grpo_length_free",
        reward_kind="binary",
        adv_mode="pop_std",
        len_mode="none",
        g_values=(2, 4, 8),
        eps=1e-6,
        theorem_ref="Prop_BinaryExact_W10_2_M2_1",
    ),
    EstimatorSpec(
        name="binary_grpo_invL",
        reward_kind="binary",
        adv_mode="pop_std",
        len_mode="per_sample_invL",
        g_values=(2, 4, 8, 32),
        eps=1e-6,
        theorem_ref="Thm_LengthContact_E1_GSPO",
    ),
    EstimatorSpec(
        name="binary_loo_invL",
        reward_kind="binary",
        adv_mode="exclusive_loo",
        len_mode="per_sample_invL",
        g_values=(2, 4, 8, 32),
        eps=1e-6,
        theorem_ref="Thm_LengthContact_RLOO_invL",
    ),
    EstimatorSpec(
        name="graded_std_grpo",
        reward_kind="graded",
        adv_mode="pop_std",
        len_mode="none",
        g_values=(2, 3, 4, 8, 32),
        eps=1e-6,
        theorem_ref="W4_2a_W10_1_W10_2_PopStd",
    ),
    EstimatorSpec(
        name="graded_bessel_std_grpo",
        reward_kind="graded",
        adv_mode="bessel_std",
        len_mode="none",
        g_values=(2, 3, 4, 8, 32),
        eps=1e-6,
        theorem_ref="W10_2_BesselStd",
    ),
    EstimatorSpec(
        name="graded_std_grpo_invL",
        reward_kind="graded",
        adv_mode="pop_std",
        len_mode="per_sample_invL",
        g_values=(2, 4, 8, 32),
        eps=1e-6,
        theorem_ref="E1_Graded_invL",
    ),
    EstimatorSpec(
        name="batch_mean_len_loo",
        reward_kind="graded",
        adv_mode="exclusive_loo",
        len_mode="batch_mean_len",
        g_values=(2, 4, 8, 32),
        eps=1e-6,
        theorem_ref="Rem_BatchMeanCurl_X2_Part_A",
    ),
)

_COMP_CACHE: dict[int, tuple[np.ndarray, np.ndarray]] = {}


def _compositions_4_with_logcoeff(n: int) -> tuple[np.ndarray, np.ndarray]:
    if n in _COMP_CACHE:
        return _COMP_CACHE[n]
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
    m = np.vstack(rows)
    log_coeff = LOG_FACT[n] - LOG_FACT[m[:, 0]] - LOG_FACT[m[:, 1]] - LOG_FACT[m[:, 2]] - LOG_FACT[m[:, 3]]
    _COMP_CACHE[n] = (m, log_coeff)
    return m, log_coeff


def build_exact_multinomial_f_table(
    G: int,
    R: np.ndarray,
    L: np.ndarray,
    spec: EstimatorSpec,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Exact multinomial composition table `(m [K,4], log_coeff [K], f [K,4])` for `K = C(G+2, 3)` peer counts."""
    m, log_coeff = _compositions_4_with_logcoeff(G - 1)
    K = m.shape[0]
    f = np.zeros((K, 4), dtype=np.float64)
    l_max = float(np.max(L))
    m_f = m.astype(np.float64)

    for i in range(4):
        n = m_f.copy()
        n[:, i] += 1.0
        r_bar = (n @ R) / float(G)
        r2_bar = (n @ (R * R)) / float(G)
        var_pop = np.maximum(0.0, r2_bar - r_bar * r_bar)
        l_bar = (n @ L) / float(G)

        if spec.adv_mode == "pop_std":
            adv = (R[i] - r_bar) / (np.sqrt(var_pop) + spec.eps)
        elif spec.adv_mode == "bessel_std":
            var_bessel = var_pop * (float(G) / float(G - 1))
            adv = (R[i] - r_bar) / (np.sqrt(var_bessel) + spec.eps)
        elif spec.adv_mode == "exclusive_loo":
            loo_mean = (m_f @ R) / float(G - 1)
            adv = R[i] - loo_mean
        else:
            raise ValueError(spec.adv_mode)

        if spec.len_mode == "none":
            w = 1.0
        elif spec.len_mode == "per_sample_invL":
            w = 1.0 / L[i]
        elif spec.len_mode == "const_lmax":
            w = 1.0 / l_max
        elif spec.len_mode == "batch_mean_len":
            w = 1.0 / l_bar
        else:
            raise ValueError(spec.len_mode)
        f[:, i] = w * adv
    return m, log_coeff, f


def _binary_contact_factor(L_4: Sequence[float]) -> float:
    """Exact `|(1/L_2 - 1/L_3) * (1/L_0 - 1/L_1)|` from Theorem 3.1 Eq. (eq:length-face-det) for R=(0,0,1,1)."""
    L = [float(x) for x in L_4]
    return abs((1.0 / L[2] - 1.0 / L[3]) * (1.0 / L[0] - 1.0 / L[1]))


# =============================================================================
# 3. Real GSM8K Prompt Loading & Dual-Regime Real Candidate Selection
# =============================================================================


def load_gsm8k_prompts(tokenizer: Any, n_prompts: int, *, seed: int, is_smoke: bool) -> list[dict[str, Any]]:
    if is_smoke:
        rng = random.Random(seed)
        out: list[dict[str, Any]] = []
        for i in range(n_prompts):
            pl = 8 + (i % 4)
            p_ids = torch.tensor([rng.randint(3, 45) for _ in range(pl)], dtype=torch.long)
            out.append({"id": f"smoke_gsm8k_{i}", "question": f"Smoke math prompt #{i}", "prompt_ids": p_ids})
        return out

    from datasets import load_dataset  # type: ignore[import-not-found]

    ds = load_dataset("openai/gsm8k", "main", split="test")
    idxs = list(range(len(ds)))
    random.Random(seed).shuffle(idxs)
    out = []
    for idx in idxs:
        if len(out) >= n_prompts:
            break
        q = str(ds[idx]["question"]).strip()
        ans = str(ds[idx]["answer"])
        m = re.search(r"####\s*([^\n]+)", ans)
        gold_str = m.group(1).strip() if m else ""
        msgs = [
            {
                "role": "system",
                "content": "You are a helpful math assistant. Solve the problem step by step and place the final numeric answer in \\boxed{}.",
            },
            {"role": "user", "content": q},
        ]
        if hasattr(tokenizer, "apply_chat_template") and getattr(tokenizer, "chat_template", None):
            prompt_txt = str(tokenizer.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True))
        else:
            prompt_txt = f"Question: {q}\nLet's solve step by step.\nAnswer:"
        p_ids = tokenizer.encode(prompt_txt, add_special_tokens=False)
        if len(p_ids) < 8 or len(p_ids) > 256:
            continue
        out.append(
            {
                "id": f"gsm8k_test_{idx}",
                "question": q,
                "gold_str": gold_str,
                "prompt_text": prompt_txt,
                "prompt_ids": torch.tensor(p_ids, dtype=torch.long),
            }
        )
    assert len(out) == n_prompts, f"Failed to load {n_prompts} GSM8K prompts"
    return out


@torch.no_grad()
def _score_unaveraged_seq_logps(
    model: nn.Module,
    prompt_ids: torch.Tensor,
    comp_list: list[torch.Tensor],
    *,
    pad_id: int,
    device: torch.device,
    batch_size: int = 16,
) -> list[float]:
    """Compute exact unaveraged sequence log-probs `sum_{t=1}^{|y|} log pi(y_t | x, y_{<t})` in FP64."""
    model.eval()
    p_len = int(prompt_ids.numel())
    scores: list[float] = []
    for b0 in range(0, len(comp_list), batch_size):
        sub = comp_list[b0 : b0 + batch_size]
        rlens = [int(c.numel()) for c in sub]
        max_tot = p_len + max(rlens)
        while ((max_tot - 1) % 128 == 64) or (max_tot % 128 == 64):
            max_tot += 1
        packed = torch.full((len(sub), max_tot), pad_id, dtype=torch.long, device=device)
        attn = torch.zeros((len(sub), max_tot), dtype=torch.long, device=device)
        for i, c in enumerate(sub):
            tot = p_len + int(c.numel())
            packed[i, :p_len] = prompt_ids.to(device)
            packed[i, p_len:tot] = c.to(device)
            attn[i, :tot] = 1
        inp = packed[:, :-1]
        tgt = packed[:, 1:]
        pos_ids = torch.arange(inp.shape[1], dtype=torch.long, device=device).unsqueeze(0).expand(len(sub), -1)
        out = model(input_ids=inp, attention_mask=attn[:, :-1], position_ids=pos_ids, use_cache=False)
        logits = out.logits.float()
        for i, rl in enumerate(rlens):
            lg_i = logits[i, p_len - 1 : p_len - 1 + rl, :].double()
            tg_i = tgt[i, p_len - 1 : p_len - 1 + rl]
            lp_i = F.log_softmax(lg_i, dim=-1).gather(-1, tg_i.unsqueeze(-1)).squeeze(-1).sum()
            scores.append(float(lp_i.item()))
    return scores


@torch.no_grad()
def _generate_candidate_pool(
    model: nn.Module,
    prompt_ids: torch.Tensor,
    *,
    n_samples: int,
    min_new_tokens: int,
    max_new_tokens: int,
    temperature: float,
    top_p: float,
    pad_id: int,
    eos_ids: list[int],
    device: torch.device,
    seed: int,
    suppress_eos_exact_len: bool = False,
) -> list[torch.Tensor]:
    """Generate `n_samples` real autoregressive completions from `model` for a single prompt."""
    model.eval()
    torch.manual_seed(seed)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(seed)

    in_ids = prompt_ids.to(device=device, dtype=torch.long).unsqueeze(0)
    in_attn = torch.ones_like(in_ids)
    p_len = int(in_ids.shape[1])

    gen_kwargs: dict[str, Any] = {
        "input_ids": in_ids,
        "attention_mask": in_attn,
        "do_sample": True,
        "temperature": float(temperature),
        "top_p": float(top_p),
        "max_new_tokens": int(max_new_tokens),
        "num_return_sequences": int(n_samples),
        "pad_token_id": int(pad_id),
    }
    if min_new_tokens > 0:
        gen_kwargs["min_new_tokens"] = int(min_new_tokens)
    # Pass explicit eos_token_id even when suppress_eos_exact_len=True so HF transformers'
    # MinNewTokensLengthLogitsProcessor suppresses EOS cleanly through `min_new_tokens == max_new_tokens`!
    gen_kwargs["eos_token_id"] = eos_ids if len(eos_ids) > 1 else eos_ids[0]

    gen_ids = model.generate(**gen_kwargs)
    eos_t = torch.tensor(eos_ids, device=device, dtype=gen_ids.dtype)
    comps: list[torch.Tensor] = []
    for i in range(gen_ids.shape[0]):
        rt = gen_ids[i, p_len:]
        if suppress_eos_exact_len:
            c = rt[:max_new_tokens].detach().cpu()
        else:
            hits = torch.isin(rt, eos_t).nonzero(as_tuple=False)
            if hits.numel() > 0:
                rlen = int(hits[0].item()) + 1
            else:
                non_pad = int((rt != pad_id).sum().item())
                rlen = max(1, non_pad)
            c = rt[:rlen].detach().cpu()
        comps.append(c)
    return comps


def _softmax_np(x: Sequence[float]) -> np.ndarray:
    arr = np.asarray(x, dtype=np.float64)
    arr = arr - np.max(arr)
    e = np.exp(arr)
    return e / np.sum(e)


def select_dual_regime_real_completions(
    model: nn.Module,
    prompt_rec: dict[str, Any],
    *,
    pad_id: int,
    eos_ids: list[int],
    device: torch.device,
    is_smoke: bool,
    seed: int,
    max_new_tokens: int,
    matched_len: int,
) -> dict[str, dict[str, Any]]:
    """Construct BOTH real completion regimes (`variable_length` and `length_matched`) for one GSM8K prompt."""
    prompt_ids = prompt_rec["prompt_ids"]
    n_pool = 32 if is_smoke else 48

    # -------------------------------------------------------------------------
    # Regime 1: Variable-length real completions (`|y_0| != |y_1| != |y_2| != |y_3|`)
    # -------------------------------------------------------------------------
    var_pool = _generate_candidate_pool(
        model,
        prompt_ids,
        n_samples=n_pool,
        min_new_tokens=0,
        max_new_tokens=max_new_tokens,
        temperature=0.95,
        top_p=0.95,
        pad_id=pad_id,
        eos_ids=eos_ids,
        device=device,
        seed=seed + 101,
        suppress_eos_exact_len=False,
    )
    # Deduplicate by exact token sequence
    uniq_var: list[torch.Tensor] = []
    seen_var: set[tuple[int, ...]] = set()
    for c in var_pool:
        key = tuple(c.tolist())
        if len(key) >= 4 and key not in seen_var:
            seen_var.add(key)
            uniq_var.append(c)

    # Check if we already have >= 4 genuinely distinct lengths with healthy spread
    by_len: dict[int, list[torch.Tensor]] = {}
    for c in uniq_var:
        by_len.setdefault(int(c.numel()), []).append(c)

    # If natural EOS termination didn't yield 4 well-separated lengths (common in tiny random smoke models
    # or very uniform prompts), generate exact real model continuations at 4 staggered lengths!
    if len(by_len) < 4 or (max(by_len.keys()) / max(1, min(by_len.keys()))) < 1.5:
        stagger = (
            [6, 10, 15, 22]
            if is_smoke
            else [
                max(16, max_new_tokens // 6),
                max(32, max_new_tokens // 3),
                max(64, (2 * max_new_tokens) // 3),
                max_new_tokens,
            ]
        )
        for s_idx, tgt_len in enumerate(stagger):
            extra = _generate_candidate_pool(
                model,
                prompt_ids,
                n_samples=8,
                min_new_tokens=tgt_len,
                max_new_tokens=tgt_len,
                temperature=0.9,
                top_p=0.95,
                pad_id=pad_id,
                eos_ids=eos_ids,
                device=device,
                seed=seed + 200 + s_idx * 17,
                suppress_eos_exact_len=True,
            )
            for c in extra:
                key = tuple(c.tolist())
                if key not in seen_var:
                    seen_var.add(key)
                    by_len.setdefault(int(c.numel()), []).append(c)

    uniq_lens = sorted(by_len.keys())
    assert len(uniq_lens) >= 4, f"Need >= 4 distinct completion lengths, got {uniq_lens}"
    # Select 4 well-spread distinct lengths a < b < c < d
    pick_4_lens = [
        uniq_lens[0],
        uniq_lens[len(uniq_lens) // 3],
        uniq_lens[(2 * len(uniq_lens)) // 3],
        uniq_lens[-1],
    ]
    # Guarantee strictly distinct indices even if len(uniq_lens) == 4
    if len(set(pick_4_lens)) < 4:
        pick_4_lens = uniq_lens[:4]
    a_l, b_l, c_l, d_l = sorted(pick_4_lens)
    # Order as [a, c, b, d] so binary classes R=[0,0,1,1] maximize |(1/a - 1/c)(1/b - 1/d)| > 0!
    ordered_lens = [a_l, c_l, b_l, d_l]
    # Among candidates at each chosen length, pick the ones with closest natural log-probs!
    cand_groups = [by_len[lv] for lv in ordered_lens]
    group_scores = [
        _score_unaveraged_seq_logps(model, prompt_ids, grp, pad_id=pad_id, device=device) for grp in cand_groups
    ]
    # Pick representative from each length bucket closest to the median score across buckets
    anchor_s = float(np.median([s[0] for s in group_scores]))
    var_selected: list[torch.Tensor] = []
    var_scores: list[float] = []
    for grp, scs in zip(cand_groups, group_scores):
        best_j = int(np.argmin([abs(s - anchor_s) for s in scs]))
        var_selected.append(grp[best_j])
        var_scores.append(scs[best_j])
    var_lens = [int(c.numel()) for c in var_selected]
    assert len(set(var_lens)) == 4, f"Variable-length completions must have 4 distinct lengths: {var_lens}"
    assert _binary_contact_factor(var_lens) > 0.0

    # -------------------------------------------------------------------------
    # Regime 2: Length-matched real completions (`|y_0| = |y_1| = |y_2| = |y_3| = L_match`)
    # Guaranteed `min(p_nat(0)) > 0.01` under exact unaveraged sequence-sum softmax!
    # -------------------------------------------------------------------------
    lm_selected: list[torch.Tensor] | None = None
    lm_scores: list[float] | None = None
    lm_min_p = -1.0
    lm_used_len = matched_len

    for try_idx, (try_len, try_temp) in enumerate(
        [(matched_len, 1.0), (matched_len, 1.2), (max(8, (2 * matched_len) // 3), 1.0), (max(6, matched_len // 2), 1.0)]
    ):
        pool_lm = _generate_candidate_pool(
            model,
            prompt_ids,
            n_samples=n_pool,
            min_new_tokens=try_len,
            max_new_tokens=try_len,
            temperature=try_temp,
            top_p=0.95,
            pad_id=pad_id,
            eos_ids=eos_ids,
            device=device,
            seed=seed + 501 + try_idx * 37,
            suppress_eos_exact_len=True,
        )
        uniq_lm: list[torch.Tensor] = []
        seen_lm: set[tuple[int, ...]] = set()
        for c in pool_lm:
            if int(c.numel()) != try_len:
                continue
            key = tuple(c.tolist())
            if key not in seen_lm:
                seen_lm.add(key)
                uniq_lm.append(c)
        if len(uniq_lm) < 4:
            continue
        scs = _score_unaveraged_seq_logps(model, prompt_ids, uniq_lm, pad_id=pad_id, device=device)
        order = sorted(range(len(uniq_lm)), key=lambda i: scs[i])
        best_win: tuple[float, list[int]] = (-1.0, order[:4])
        for start in range(len(order) - 3):
            win = order[start : start + 4]
            probs_w = _softmax_np([scs[i] for i in win])
            mp = float(np.min(probs_w))
            if mp > best_win[0]:
                best_win = (mp, win)
        if best_win[0] > lm_min_p:
            lm_min_p = best_win[0]
            lm_selected = [uniq_lm[i] for i in best_win[1]]
            lm_scores = [scs[i] for i in best_win[1]]
            lm_used_len = try_len
        if lm_min_p > 0.05:
            break

    assert lm_selected is not None and lm_scores is not None
    assert len({int(c.numel()) for c in lm_selected}) == 1, "Length-matched completions must have identical lengths!"
    assert lm_min_p > 0.01, f"Length-matched natural conditional softmax failed min(p) > 0.01: min_p={lm_min_p}"

    var_nat_p = _softmax_np(var_scores).tolist()
    lm_nat_p = _softmax_np(lm_scores).tolist()

    return {
        "variable_length": {
            "regime": "variable_length",
            "comp_ids": var_selected,
            "lengths": var_lens,
            "natural_seqsum_logps": [round(s, 6) for s in var_scores],
            "natural_softmax_p0": [round(float(x), 6) for x in var_nat_p],
            "natural_min_p0": round(float(min(var_nat_p)), 6),
            "natural_is_interior": bool(min(var_nat_p) > 0.01),
            "binary_contact_factor": round(_binary_contact_factor(var_lens), 8),
        },
        "length_matched": {
            "regime": "length_matched",
            "comp_ids": lm_selected,
            "lengths": [lm_used_len] * 4,
            "natural_seqsum_logps": [round(s, 6) for s in lm_scores],
            "natural_softmax_p0": [round(float(x), 6) for x in lm_nat_p],
            "natural_min_p0": round(float(min(lm_nat_p)), 6),
            "natural_is_interior": bool(min(lm_nat_p) > 0.01),
            "binary_contact_factor": 0.0,
        },
    }


# =============================================================================
# 4. Cached Hidden States, Orthonormal 3D/6D `lm_head` Subspace & Exact FP64 Curl
# =============================================================================


@torch.no_grad()
def extract_true_seqsum_lm_head_tensors(
    model: nn.Module,
    prompt_ids: torch.Tensor,
    comp_ids_list: list[torch.Tensor],
    *,
    pad_id: int,
    device: torch.device,
) -> dict[str, Any]:
    """Extract ALL completion post-RMSNorm hidden states `H_k` (`[L_k, d_model]`, ZERO subsampling!)
    and exact full-vocab FP64 base logits `H_k @ W_lm^T` (+ optional bias), asserting exact match to `model.logits`."""
    model.eval()
    assert len(comp_ids_list) == 4
    p_len = int(prompt_ids.numel())
    rlens = [int(c.numel()) for c in comp_ids_list]
    max_tot = p_len + max(rlens)
    while ((max_tot - 1) % 128 == 64) or (max_tot % 128 == 64):
        max_tot += 1

    packed = torch.full((4, max_tot), pad_id, dtype=torch.long, device=device)
    attn = torch.zeros((4, max_tot), dtype=torch.long, device=device)
    for k, c in enumerate(comp_ids_list):
        tot = p_len + int(c.numel())
        packed[k, :p_len] = prompt_ids.to(device)
        packed[k, p_len:tot] = c.to(device)
        attn[k, :tot] = 1

    inp = packed[:, :-1]
    tgt = packed[:, 1:]
    pos_ids = torch.arange(inp.shape[1], dtype=torch.long, device=device).unsqueeze(0).expand(4, -1)
    out = model(
        input_ids=inp,
        attention_mask=attn[:, :-1],
        position_ids=pos_ids,
        use_cache=False,
        output_hidden_states=True,
    )
    h_last = out.hidden_states[-1]  # [4, T-1, d_model]
    w_lm = model.lm_head.weight.detach()  # [V, d_model]
    b_lm = model.lm_head.bias.detach() if getattr(model.lm_head, "bias", None) is not None else None
    vocab_size, d_model = int(w_lm.shape[0]), int(w_lm.shape[1])

    # Runtime invariant: confirm `hidden_states[-1]` is the EXACT post-norm input to `lm_head`!
    check_logits = F.linear(h_last, w_lm, b_lm)
    h_to_logits_err = float((check_logits.float() - out.logits.float()).abs().max().item())
    assert h_to_logits_err < 0.25, f"hidden_states[-1] does not match lm_head input! max_err={h_to_logits_err}"

    H_list: list[torch.Tensor] = []
    Y_list: list[torch.Tensor] = []
    base_logits_list: list[torch.Tensor] = []
    w_lm_f32 = w_lm.float()
    b_lm_f64 = b_lm.float().double() if b_lm is not None else None

    for k in range(4):
        rl = rlens[k]
        h_k = h_last[k, p_len - 1 : p_len - 1 + rl, :].detach().float()  # [L_k, d_model]
        y_k = tgt[k, p_len - 1 : p_len - 1 + rl].detach().long()         # [L_k]
        base_lg = (h_k @ w_lm_f32.T).double()                            # [L_k, V] exact full vocab!
        if b_lm_f64 is not None:
            base_lg = base_lg + b_lm_f64.unsqueeze(0)
        H_list.append(h_k.double())
        Y_list.append(y_k)
        base_logits_list.append(base_lg)

    return {
        "vocab_size": vocab_size,
        "d_model": d_model,
        "lengths": rlens,
        "H_list": H_list,
        "Y_list": Y_list,
        "base_logits_list": base_logits_list,
        "h_to_logits_max_err": round(h_to_logits_err, 8),
    }


@torch.no_grad()
def build_orthonormal_lm_head_subspace(
    tensors: dict[str, Any],
    *,
    d_sub: int,
    seed: int,
    device: torch.device,
) -> dict[str, Any]:
    """Construct exact Frobenius-orthonormal `d_sub`-D rank-1 LoRA subspace `W(alpha) = W_0 + sum_m alpha_m (u_m outer w_m)`
    where `U_sub @ U_sub^T = I_d` and `W_sub @ W_sub^T = I_d`, so `||Delta W(alpha)||_F == ||alpha||_2` identically!"""
    vocab_size = int(tensors["vocab_size"])
    d_model = int(tensors["d_model"])
    H_list: list[torch.Tensor] = tensors["H_list"]
    Y_list: list[torch.Tensor] = tensors["Y_list"]
    base_logits_list: list[torch.Tensor] = tensors["base_logits_list"]
    assert d_sub <= min(vocab_size, d_model), f"d_sub={d_sub} exceeds min(V={vocab_size}, d_model={d_model})"

    # 1. Orthonormal hidden directions W_sub [d_sub, d_model] from SVD of real completion hidden states
    H_stack = torch.cat(H_list, dim=0)  # [sum L_k, d_model]
    _, _, vh = torch.linalg.svd(H_stack, full_matrices=False)
    if vh.shape[0] >= d_sub:
        W_sub = vh[:d_sub].clone()
    else:
        gen_w = torch.Generator(device="cpu").manual_seed(seed + 111)
        pad_w = torch.randn((d_sub, d_model), generator=gen_w, dtype=torch.float64).to(device)
        comb = torch.cat([vh, pad_w], dim=0)[:d_sub]
        q_w, _ = torch.linalg.qr(comb.T)
        W_sub = q_w.T[:d_sub].contiguous()
    # Re-orthonormalize strictly in FP64
    q_w, _ = torch.linalg.qr(W_sub.T)
    W_sub = q_w.T[:d_sub].contiguous()

    # 2. Orthonormal vocabulary directions U_sub [d_sub, V] aligned with real completion target tokens + top logits
    U_raw = torch.zeros((d_sub, vocab_size), dtype=torch.float64, device=device)
    gen_u = torch.Generator(device="cpu").manual_seed(seed + 7331 + d_sub * 19)
    for k in range(min(4, d_sub)):
        y_k = Y_list[k]
        # Contrast completion k's active target tokens against the other completions' tokens
        inv_l = 1.0 / float(max(1, int(y_k.numel())))
        for tid in y_k.tolist():
            U_raw[k, int(tid)] += inv_l
        top_v = base_logits_list[k].mean(dim=0).topk(min(8, vocab_size)).indices.tolist()
        U_raw[k, int(top_v[k % len(top_v)])] += 0.25
    mean_lg_all = torch.stack([bl.mean(dim=0) for bl in base_logits_list], dim=0).mean(dim=0)
    top_pool = mean_lg_all.topk(min(48, vocab_size)).indices
    for j in range(4, d_sub):
        w_rand = torch.randn((top_pool.numel(),), generator=gen_u, dtype=torch.float64).to(device)
        U_raw[j, top_pool] = w_rand
    U_raw += 1e-4 * torch.randn((d_sub, vocab_size), generator=gen_u, dtype=torch.float64).to(device)
    q_u, _ = torch.linalg.qr(U_raw.T)  # [V, d_sub]
    U_sub = q_u.T[:d_sub].contiguous()  # [d_sub, V]

    # Verify EXACT Frobenius orthonormality: <u_a outer w_a, u_b outer w_b>_F = (u_a.u_b)(w_a.w_b) = delta_{ab}
    gram_u = U_sub @ U_sub.T
    gram_w = W_sub @ W_sub.T
    frob_gram = gram_u * gram_w
    eye_d = torch.eye(d_sub, dtype=torch.float64, device=device)
    ortho_err = float((frob_gram - eye_d).abs().max().item())
    assert ortho_err < 1e-12, f"LoRA subspace failed Frobenius orthonormality: err={ortho_err}"

    proj_h_list = [h_k @ W_sub.T for h_k in H_list]  # each [L_k, d_sub]
    return {
        "d_sub": d_sub,
        "W_sub": W_sub,
        "U_sub": U_sub,
        "proj_h_list": proj_h_list,
        "frobenius_orthonormality_err": float(f"{ortho_err:.2e}"),
    }


def _compute_differential_geometry_metrics(
    F0: torch.Tensor,
    J: torch.Tensor,
) -> tuple[dict[str, Any], torch.Tensor]:
    """Compute exact exterior derivative 2-form `d omega`, 3D curl/helicity, and general d-D Frobenius 3-form `omega ^ d omega`.

    Convention:
      - `J[a, b] = d omega_b / d alpha_a`
      - `C = J - J^T`, so `C[a, b] = d omega_b / d alpha_a - d omega_a / d alpha_b = (d omega)_{ab}`
      - `curl_2form_norm = sqrt(sum_{a<b} C_{ab}^2)` (in 3D, identically equals `||nabla x omega||_2`!)
      - `curl_frob = ||C||_F = sqrt(2) * curl_2form_norm`
      - `frob3_norm = sqrt(sum_{a<b<c} (omega_a C_{bc} + omega_b C_{ca} + omega_c C_{ab})^2)`
        (in 3D, identically equals `|omega . (nabla x omega)|`!)
      - `normalized_frob3 = frob3_norm / (||omega||_2 * curl_2form_norm) in [0, 1]`
        (in 3D, identically equals `|h_hat|`, uniformly scale-invariant!).
    """
    d = int(F0.shape[0])
    curl = J - J.T
    om_norm = float(F0.detach().norm().item())
    j_frob = float(J.detach().norm().item())
    c_frob = float(curl.detach().norm().item())
    curl_2form_norm = c_frob / math.sqrt(2.0)

    F_np = F0.detach().cpu().numpy()
    C_np = curl.detach().cpu().numpy()
    f3_sq = 0.0
    for a in range(d):
        for b in range(a + 1, d):
            for c_i in range(b + 1, d):
                val = F_np[a] * C_np[b, c_i] + F_np[b] * C_np[c_i, a] + F_np[c_i] * C_np[a, b]
                f3_sq += val * val
    frob3_norm = math.sqrt(max(0.0, f3_sq))

    rel_curl = c_frob / max(j_frob, 1e-30)
    curl_over_om = curl_2form_norm / max(om_norm, 1e-30)
    norm_frob3 = frob3_norm / max(om_norm * curl_2form_norm, 1e-30) if curl_2form_norm > 1e-12 else 0.0
    frob3_over_om3 = frob3_norm / max(om_norm ** 3, 1e-30)

    # Geometric level classification (scale-aware tolerance against FP64 ~1e-15 noise)
    curl_tol = max(1e-10, 1e-10 * max(j_frob, om_norm, 1.0))
    frob_tol = max(1e-10, 1e-10 * max(om_norm * curl_2form_norm, om_norm ** 3, 1.0))
    if frob3_norm > frob_tol:
        level = "LEVEL_2_FROBENIUS"
    elif curl_2form_norm > curl_tol:
        level = "LEVEL_1_CURL"
    else:
        level = "LEVEL_0_EXACT"

    rec: dict[str, Any] = {
        "norm_omega": float(f"{om_norm:.10e}"),
        "jac_frob": float(f"{j_frob:.10e}"),
        "curl_2form_norm": float(f"{curl_2form_norm:.10e}"),
        "curl_frob": float(f"{c_frob:.10e}"),
        "rel_curl": float(f"{rel_curl:.10e}"),
        "curl_over_norm_omega": float(f"{curl_over_om:.10e}"),
        "frob3_norm": float(f"{frob3_norm:.10e}"),
        "normalized_frob3": float(f"{norm_frob3:.10e}"),
        "frob3_over_norm_omega_cubed": float(f"{frob3_over_om3:.10e}"),
        "level": level,
    }
    if d == 3:
        # Exact 3D vector helicity omega . (nabla x omega) and signed normalized helicity h_hat in [-1, 1]
        helicity_3d = float(F_np[0] * C_np[1, 2] + F_np[1] * C_np[2, 0] + F_np[2] * C_np[0, 1])
        h_hat_3d = helicity_3d / max(om_norm * curl_2form_norm, 1e-30) if curl_2form_norm > 1e-12 else 0.0
        rec["helicity_3d"] = float(f"{helicity_3d:.10e}")
        rec["normalized_helicity_3d"] = float(f"{h_hat_3d:.10e}")
    return rec, curl.detach()


def _sixth_order_central_fd_jacobian(
    field_fn: Callable[[torch.Tensor], torch.Tensor],
    d: int,
    h: float,
    device: torch.device,
) -> torch.Tensor:
    """6th-order central finite-difference Jacobian `J_fd[a, b] = d F_b / d alpha_a` with O(h^6) truncation error."""
    J_fd = torch.zeros((d, d), dtype=torch.float64, device=device)
    for a in range(d):
        e_a = torch.zeros(d, dtype=torch.float64, device=device)
        e_a[a] = h

        def _eval(mult: float) -> torch.Tensor:
            u = (mult * e_a).clone().detach().requires_grad_(True)
            return field_fn(u).detach()

        d1 = _eval(1.0) - _eval(-1.0)
        d2 = _eval(2.0) - _eval(-2.0)
        d3 = _eval(3.0) - _eval(-3.0)
        J_fd[a, :] = (45.0 * d1 - 9.0 * d2 + d3) / (60.0 * h)
    return J_fd


def probe_chart_exact_pullback(
    tensors: dict[str, Any],
    subspace: dict[str, Any],
    *,
    chart_mode: str,    # "seqsum_natural" | "seqsum_offset_interior" | "tokmean_surrogate_offset" | "tokmean_surrogate_natural"
    lengths: list[int],
    device: torch.device,
    do_fd_check: bool = True,
    specs: Sequence[EstimatorSpec] = ESTIMATOR_SPECS,
) -> dict[str, Any]:
    """Evaluate exact FP64 second-order autograd curl & Frobenius across ALL estimators and group sizes `G`."""
    d = int(subspace["d_sub"])
    Y_list: list[torch.Tensor] = tensors["Y_list"]
    base_logits_list: list[torch.Tensor] = tensors["base_logits_list"]
    proj_h_list: list[torch.Tensor] = subspace["proj_h_list"]
    U_sub: torch.Tensor = subspace["U_sub"]
    use_tokmean = chart_mode.startswith("tokmean_")
    use_offset = chart_mode.endswith("_offset") or chart_mode.endswith("_offset_interior")

    def _raw_chart_s(alpha: torch.Tensor) -> torch.Tensor:
        out_s: list[torch.Tensor] = []
        for k in range(4):
            coeff = proj_h_list[k] * alpha.unsqueeze(0)        # [L_k, d]
            logits_k = base_logits_list[k] + (coeff @ U_sub)   # [L_k, V] exact full vocabulary!
            log_z = torch.logsumexp(logits_k, dim=-1)
            tgt_lg = logits_k.gather(-1, Y_list[k].unsqueeze(-1)).squeeze(-1)
            tok_lps = tgt_lg - log_z
            if use_tokmean:
                out_s.append(tok_lps.mean())
            else:
                # TRUE UNAVERAGED conditional sequence log-probability: sum_{t=1}^{|y_k|} log pi(y_{k,t} | x, y_{k,<t})
                out_s.append(tok_lps.sum())
        return torch.stack(out_s, dim=0)

    with torch.no_grad():
        s0_raw = _raw_chart_s(torch.zeros(d, dtype=torch.float64, device=device))
        if use_offset:
            p_tgt = torch.tensor(P_INTERIOR_TARGET, dtype=torch.float64, device=device)
            c_offset = s0_raw - torch.log(p_tgt)
        else:
            c_offset = torch.zeros(4, dtype=torch.float64, device=device)

    def eval_s(alpha: torch.Tensor) -> torch.Tensor:
        return _raw_chart_s(alpha) - c_offset

    # Verify rank-3 submersion Jacobian & exact zero Jacobian change from constant offset `c_offset`!
    u_chk = torch.zeros(d, dtype=torch.float64, device=device, requires_grad=True)
    s_chk = eval_s(u_chk)
    p0_vec = F.softmax(s_chk.detach(), dim=0)
    jac_s = torch.stack(
        [torch.autograd.grad(s_chk[k], u_chk, retain_graph=(k < 3))[0] for k in range(4)], dim=0
    )  # [4, d]
    jac_s_centered = jac_s[:3] - jac_s[3:4]
    sv_js = torch.linalg.svdvals(jac_s_centered).detach().cpu().tolist()
    jac_s_norm = float(jac_s.detach().norm().item())
    assert sv_js[2] > 1e-7, f"Subspace Jacobian collapsed on Delta^3 in {chart_mode}: sv={sv_js}"

    # Verify exact preservation of unaveraged Jacobian when constant offset c_offset is applied
    offset_jac_err = 0.0
    if use_offset and not use_tokmean:
        u_raw = torch.zeros(d, dtype=torch.float64, device=device, requires_grad=True)
        s_raw = _raw_chart_s(u_raw)
        jac_raw = torch.stack(
            [torch.autograd.grad(s_raw[k], u_raw, retain_graph=(k < 3))[0] for k in range(4)], dim=0
        )
        offset_jac_err = float((jac_s.detach() - jac_raw.detach()).abs().max().item())
        assert offset_jac_err < 1e-13, f"Constant offset altered unaveraged Jacobian: err={offset_jac_err}"

    L_np = np.asarray(lengths, dtype=np.float64)
    L_t = torch.tensor(L_np, dtype=torch.float64, device=device)
    l_max_f = float(np.max(L_np))

    estimators_out: dict[str, Any] = {}
    max_fd_abs_err = 0.0
    max_fd_rel_err = 0.0
    fd_checks_detail: dict[str, Any] = {}
    h_fd = 2.0e-2 / max(1.0, jac_s_norm)

    def _measure(field_fn: Callable[[torch.Tensor], torch.Tensor]) -> tuple[dict[str, Any], torch.Tensor, torch.Tensor]:
        u0 = torch.zeros(d, dtype=torch.float64, device=device, requires_grad=True)
        F0 = field_fn(u0)
        J_cols = []
        for b in range(d):
            (jb,) = torch.autograd.grad(F0[b], u0, retain_graph=(b < d - 1))
            J_cols.append(jb)
        J = torch.stack(J_cols, dim=1)  # J[a, b] = d F_b / d alpha_a
        metrics, curl = _compute_differential_geometry_metrics(F0, J)
        return metrics, J.detach(), curl

    for spec in specs:
        R_np = np.asarray(R_BINARY_4 if spec.reward_kind == "binary" else R_GRADED_4, dtype=np.float64)
        R_t = torch.tensor(R_np, dtype=torch.float64, device=device)
        by_G: dict[str, Any] = {}

        for G in spec.g_values:
            m_np, log_c_np, f_np = build_exact_multinomial_f_table(G, R_np, L_np, spec)
            m_t = torch.tensor(m_np, dtype=torch.float64, device=device)
            log_c_t = torch.tensor(log_c_np, dtype=torch.float64, device=device)
            f_t = torch.tensor(f_np, dtype=torch.float64, device=device)

            def _field_G(u: torch.Tensor, m_t_=m_t, log_c_t_=log_c_t, f_t_=f_t) -> torch.Tensor:
                s_u = eval_s(u)
                log_p = F.log_softmax(s_u, dim=0)
                p = log_p.exp()
                P = torch.exp(log_c_t_ + m_t_ @ log_p)
                c = P @ f_t_
                g_s = p * (c - torch.dot(p, c))
                (grad_u,) = torch.autograd.grad(s_u, u, grad_outputs=g_s, create_graph=True)
                return grad_u

            m_rec, J_ag, curl_ag = _measure(_field_G)
            by_G[f"G={G}"] = m_rec

            if do_fd_check and (
                (spec.name == "graded_std_grpo" and G in (2, 4))
                or (spec.name == "binary_grpo_invL" and G == 4)
                or (spec.name == "exact_loo_const_len" and G == 4)
            ):
                J_fd = _sixth_order_central_fd_jacobian(_field_G, d, h_fd, device)
                curl_fd = J_fd - J_fd.T
                abs_err_j = float((J_ag - J_fd).abs().max().item())
                abs_err_c = float((curl_ag - curl_fd).abs().max().item())
                denom_c = max(1.0, float(curl_ag.abs().max().item()), float(J_ag.abs().max().item()))
                rel_err_c = abs_err_c / denom_c
                rel_err_j = abs_err_j / denom_c
                max_fd_abs_err = max(max_fd_abs_err, abs_err_c)
                max_fd_rel_err = max(max_fd_rel_err, rel_err_c)
                fd_checks_detail[f"{spec.name}_G={G}"] = {
                    "h_fd": float(f"{h_fd:.3e}"),
                    "curl_fd_abs_err": float(f"{abs_err_c:.3e}"),
                    "curl_fd_rel_err": float(f"{rel_err_c:.3e}"),
                    "jac_fd_abs_err": float(f"{abs_err_j:.3e}"),
                    "jac_fd_rel_err": float(f"{rel_err_j:.3e}"),
                }
                assert rel_err_c < 1e-6 and rel_err_j < 1e-6, (
                    f"Autograd vs 6th-order FD mismatch on {chart_mode}/{spec.name}/G={G}: "
                    f"rel_curl={rel_err_c:.3e}, abs_curl={abs_err_c:.3e}, rel_jac={rel_err_j:.3e}, abs_jac={abs_err_j:.3e}"
                )

        # Exact G -> inf asymptotic limit on the SAME chart and subspace
        def _field_inf(u: torch.Tensor, spec_=spec, R_t_=R_t) -> torch.Tensor:
            s_u = eval_s(u)
            log_p = F.log_softmax(s_u, dim=0)
            p = log_p.exp()
            J_val = torch.dot(p, R_t_)
            Var_val = torch.dot(p, (R_t_ - J_val) ** 2)
            mL_val = torch.dot(p, L_t)
            if spec_.adv_mode in ("pop_std", "bessel_std"):
                adv = (R_t_ - J_val) / (torch.sqrt(Var_val.clamp(min=0.0)) + spec_.eps)
            else:
                adv = R_t_ - J_val
            if spec_.len_mode == "none":
                c = adv
            elif spec_.len_mode == "per_sample_invL":
                c = adv / L_t
            elif spec_.len_mode == "const_lmax":
                c = adv / l_max_f
            elif spec_.len_mode == "batch_mean_len":
                c = adv / mL_val
            else:
                raise ValueError(spec_.len_mode)
            g_s = p * (c - torch.dot(p, c))
            (grad_u,) = torch.autograd.grad(s_u, u, grad_outputs=g_s, create_graph=True)
            return grad_u

        m_inf, _, _ = _measure(_field_inf)
        by_G["G=inf"] = m_inf

        estimators_out[spec.name] = {
            "reward_kind": spec.reward_kind,
            "adv_mode": spec.adv_mode,
            "len_mode": spec.len_mode,
            "theorem_ref": spec.theorem_ref,
            "by_G": by_G,
        }

    return {
        "chart_mode": chart_mode,
        "uses_per_token_averaging": use_tokmean,
        "uses_constant_logit_offset": use_offset,
        "d_sub": d,
        "p0": [round(float(x), 6) for x in p0_vec.detach().cpu().tolist()],
        "min_p0": round(float(p0_vec.min().item()), 6),
        "s0_raw": [round(float(x), 6) for x in s0_raw.detach().cpu().tolist()],
        "c_offset": [round(float(x), 6) for x in c_offset.detach().cpu().tolist()],
        "offset_jacobian_max_diff": float(f"{offset_jac_err:.2e}"),
        "jac_s_frob": round(jac_s_norm, 6),
        "jac_s_centered_svdvals": [round(float(x), 6) for x in sv_js],
        "max_autograd_vs_fd_abs_err": float(f"{max_fd_abs_err:.3e}") if do_fd_check else None,
        "max_autograd_vs_fd_rel_err": float(f"{max_fd_rel_err:.3e}") if do_fd_check else None,
        "fd_checks": fd_checks_detail if do_fd_check else {},
        "estimators": estimators_out,
    }


# =============================================================================
# 5. Stage-0 Mathematical Unit Assertions & Cross-Prompt Verification Checks
# =============================================================================


def run_g4_s2_unit_assertions(model: nn.Module, pad_id: int, device: torch.device) -> dict[str, Any]:
    """Verify: (1) rank-1 fast logit formula matches explicit W_0 + sum alpha_m (u_m outer w_m) to < 1e-12,
    (2) exact Frobenius orthonormality, (3) Paper 1 hand-checkable rational witness for Theorem 3.1."""
    t0 = time.perf_counter()

    # 1. Exact fast-logit vs explicit W(alpha) equivalence on real model lm_head (256-row slice keeps VRAM tiny)
    V_full, d_model = int(model.lm_head.weight.shape[0]), int(model.lm_head.weight.shape[1])
    v_chk = min(V_full, 256)
    w_slice = model.lm_head.weight.detach()[:v_chk, :].float().double()
    gen = torch.Generator(device="cpu").manual_seed(999)
    h_test = torch.randn((5, d_model), generator=gen, dtype=torch.float64).to(device)
    q_u, _ = torch.linalg.qr(torch.randn((v_chk, 3), generator=gen, dtype=torch.float64).to(device))
    q_w, _ = torch.linalg.qr(torch.randn((d_model, 3), generator=gen, dtype=torch.float64).to(device))
    U_t = q_u.T  # [3, v_chk]
    W_t = q_w.T  # [3, d_model]
    alpha_t = torch.tensor([0.13, -0.27, 0.09], dtype=torch.float64, device=device)

    delta_W = sum(alpha_t[m] * torch.outer(U_t[m], W_t[m]) for m in range(3))
    explicit_logits = h_test @ (w_slice + delta_W).T
    fast_logits = (h_test @ w_slice.T) + ((h_test @ W_t.T) * alpha_t.unsqueeze(0)) @ U_t
    logit_equiv_err = float((explicit_logits - fast_logits).abs().max().item())
    assert logit_equiv_err < 1e-12, f"Fast rank-1 logit formula diverged from explicit W(alpha): {logit_equiv_err}"

    # 2. Paper 1 hand-checkable rational witness (graded_grpo_contact.tex line 318):
    #    R = (1, 1, 0, 0), L = (1, 2, 1, 3), p = (1/5, 1/5, 3/10, 3/10) -> omega ^ d omega coeff = -1/3 * Q_G(2/5)^2
    #    For RLOO (exclusive_loo + invL), Q_G = 1 -> exact coefficient = -1/3 on d pi_1 ^ d pi_2 ^ d pi_3!
    R_w = np.array([1.0, 1.0, 0.0, 0.0], dtype=np.float64)
    L_w = np.array([1.0, 2.0, 1.0, 3.0], dtype=np.float64)
    spec_rloo = EstimatorSpec("rloo_witness", "binary", "exclusive_loo", "per_sample_invL", (2,), 0.0, "Thm3.1_Witness")
    m_np, lc_np, f_np = build_exact_multinomial_f_table(2, R_w, L_w, spec_rloo)
    m_t = torch.tensor(m_np, dtype=torch.float64, device=device)
    lc_t = torch.tensor(lc_np, dtype=torch.float64, device=device)
    f_t = torch.tensor(f_np, dtype=torch.float64, device=device)

    u_w = torch.tensor([0.2, 0.2, 0.3], dtype=torch.float64, device=device, requires_grad=True)

    def _omega_simplex(u3: torch.Tensor) -> torch.Tensor:
        p4 = torch.cat([u3, (1.0 - u3.sum()).unsqueeze(0)], dim=0)
        log_p = torch.log(p4)
        P = torch.exp(lc_t + m_t @ log_p)
        c = P @ f_t
        return c[:3] - c[3]

    om_w = _omega_simplex(u_w)
    J_w = torch.stack([torch.autograd.grad(om_w[b], u_w, retain_graph=(b < 2))[0] for b in range(3)], dim=1)
    C_w = J_w - J_w.T
    frob_w = float((om_w[0] * C_w[1, 2] + om_w[1] * C_w[2, 0] + om_w[2] * C_w[0, 1]).item())
    # Exact analytical value is -1/3 (up to orientation sign = |-1/3| = 1/3)
    witness_err = abs(abs(frob_w) - (1.0 / 3.0))
    assert witness_err < 1e-13, f"Paper 1 rational witness failed: got {frob_w}, expected +-1/3"

    del w_slice
    return {
        "passed": True,
        "fast_rank1_logit_max_err": float(f"{logit_equiv_err:.2e}"),
        "paper1_rational_witness_frob3": round(frob_w, 12),
        "paper1_rational_witness_err": float(f"{witness_err:.2e}"),
        "elapsed_seconds": round(time.perf_counter() - t0, 4),
    }


def verify_scientific_invariants(receipt: dict[str, Any]) -> dict[str, Any]:
    """Assert ALL core Paper 1 Section 5 theoretical invariants across prompts, dims, regimes, and charts."""
    checks: dict[str, Any] = {
        "all_exact_loo_zero_curl_and_frob": True,
        "all_binary_length_free_zero_curl_and_frob": True,
        "all_binary_invL_varlen_level2_frobenius": True,
        "all_binary_invL_lenmatched_level0_exact": True,
        "all_graded_std_level2_frobenius_finite_G": True,
        "all_lenmatched_natural_min_p_gt_001": True,
        "all_lenmatched_exact_L_scaling_vs_tokmean": True,
        "all_fd_checks_lt_1e6": True,
        "max_exact_loo_curl": 0.0,
        "max_binary_length_free_curl": 0.0,
        "min_binary_invL_varlen_frob3": float("inf"),
        "min_graded_std_G2_frob3": float("inf"),
        "max_lenmatched_scaling_rel_err": 0.0,
        "max_fd_abs_err": 0.0,
        "max_fd_rel_err": 0.0,
    }

    for p_rec in receipt["prompts"]:
        # Verify length-matched natural softmax min_p > 0.01
        if not (p_rec["regimes"]["length_matched"]["natural_min_p0"] > 0.01):
            checks["all_lenmatched_natural_min_p_gt_001"] = False

        for regime_name, reg_d in p_rec["regimes"].items():
            L_val = float(reg_d["lengths"][0])
            for dim_key, dim_d in reg_d["by_dim"].items():
                del dim_key
                charts = dim_d["charts"]

                # Verify exact L-scaling identity on length_matched between seqsum_offset_interior & tokmean_surrogate_offset!
                if regime_name == "length_matched" and "seqsum_offset_interior" in charts and "tokmean_surrogate_offset" in charts:
                    s_g2 = charts["seqsum_offset_interior"]["estimators"]["graded_std_grpo"]["by_G"]["G=2"]
                    t_g2 = charts["tokmean_surrogate_offset"]["estimators"]["graded_std_grpo"]["by_G"]["G=2"]
                    err_om = abs(s_g2["norm_omega"] / max(t_g2["norm_omega"], 1e-30) - L_val) / L_val
                    err_c = abs(s_g2["curl_2form_norm"] / max(t_g2["curl_2form_norm"], 1e-30) - (L_val ** 2)) / (L_val ** 2)
                    err_f = abs(s_g2["frob3_norm"] / max(t_g2["frob3_norm"], 1e-30) - (L_val ** 3)) / (L_val ** 3)
                    err_h = abs(s_g2["normalized_frob3"] - t_g2["normalized_frob3"])
                    m_err = max(err_om, err_c, err_f, err_h)
                    checks["max_lenmatched_scaling_rel_err"] = max(checks["max_lenmatched_scaling_rel_err"], m_err)
                    if m_err >= 1e-8:
                        checks["all_lenmatched_exact_L_scaling_vs_tokmean"] = False

                for chart_name, ch_d in charts.items():
                    if ch_d.get("max_autograd_vs_fd_rel_err") is not None:
                        checks["max_fd_abs_err"] = max(checks["max_fd_abs_err"], float(ch_d["max_autograd_vs_fd_abs_err"]))
                        checks["max_fd_rel_err"] = max(checks["max_fd_rel_err"], float(ch_d["max_autograd_vs_fd_rel_err"]))
                        if float(ch_d["max_autograd_vs_fd_rel_err"]) >= 1e-6:
                            checks["all_fd_checks_lt_1e6"] = False

                    ests = ch_d["estimators"]

                    # 1. Exact LOO must be LEVEL_0_EXACT everywhere
                    for gk, mv in ests["exact_loo_const_len"]["by_G"].items():
                        del gk
                        checks["max_exact_loo_curl"] = max(checks["max_exact_loo_curl"], float(mv["curl_2form_norm"]))
                        if mv["level"] != "LEVEL_0_EXACT":
                            checks["all_exact_loo_zero_curl_and_frob"] = False

                    # 2. Length-free binary GRPO must be LEVEL_0_EXACT everywhere
                    for gk, mv in ests["binary_grpo_length_free"]["by_G"].items():
                        del gk
                        checks["max_binary_length_free_curl"] = max(
                            checks["max_binary_length_free_curl"], float(mv["curl_2form_norm"])
                        )
                        if mv["level"] != "LEVEL_0_EXACT":
                            checks["all_binary_length_free_zero_curl_and_frob"] = False

                    # 3. Binary 1/|o_i| GRPO/GSPO: persistent LEVEL_2_FROBENIUS on variable_length, LEVEL_0_EXACT on length_matched
                    for gk, mv in ests["binary_grpo_invL"]["by_G"].items():
                        del gk
                        if regime_name == "variable_length":
                            checks["min_binary_invL_varlen_frob3"] = min(
                                checks["min_binary_invL_varlen_frob3"], float(mv["frob3_norm"])
                            )
                            if mv["level"] != "LEVEL_2_FROBENIUS":
                                checks["all_binary_invL_varlen_level2_frobenius"] = False
                        else:
                            if mv["level"] != "LEVEL_0_EXACT":
                                checks["all_binary_invL_lenmatched_level0_exact"] = False

                    # 4. Graded std-GRPO: LEVEL_2_FROBENIUS at finite G in BOTH regimes (on true seqsum & tokmean charts)
                    if chart_name in ("seqsum_natural", "seqsum_offset_interior", "tokmean_surrogate_offset"):
                        for g_check in ("G=2", "G=3", "G=4", "G=8"):
                            mv = ests["graded_std_grpo"]["by_G"][g_check]
                            if g_check == "G=2":
                                checks["min_graded_std_G2_frob3"] = min(
                                    checks["min_graded_std_G2_frob3"], float(mv["frob3_norm"])
                                )
                            if mv["level"] != "LEVEL_2_FROBENIUS":
                                checks["all_graded_std_level2_frobenius_finite_G"] = False

    if checks["min_binary_invL_varlen_frob3"] == float("inf"):
        checks["min_binary_invL_varlen_frob3"] = 0.0
    if checks["min_graded_std_G2_frob3"] == float("inf"):
        checks["min_graded_std_G2_frob3"] = 0.0

    for k in (
        "max_exact_loo_curl",
        "max_binary_length_free_curl",
        "min_binary_invL_varlen_frob3",
        "min_graded_std_G2_frob3",
        "max_lenmatched_scaling_rel_err",
        "max_fd_abs_err",
        "max_fd_rel_err",
    ):
        checks[k] = float(f"{checks[k]:.3e}")

    all_passed = all(
        checks[k]
        for k in (
            "all_exact_loo_zero_curl_and_frob",
            "all_binary_length_free_zero_curl_and_frob",
            "all_binary_invL_varlen_level2_frobenius",
            "all_binary_invL_lenmatched_level0_exact",
            "all_graded_std_level2_frobenius_finite_G",
            "all_lenmatched_natural_min_p_gt_001",
            "all_lenmatched_exact_L_scaling_vs_tokmean",
            "all_fd_checks_lt_1e6",
        )
    )
    checks["all_invariants_passed"] = bool(all_passed)
    assert all_passed, f"G4-S2 scientific invariants failed: {checks}"
    return checks


# =============================================================================
# 6. Main Experiment Runner
# =============================================================================


def run_g4_s2_experiment(args: argparse.Namespace) -> dict[str, Any]:
    t_all = time.perf_counter()
    is_smoke = bool(args.smoke or args.cpu_smoke)
    seed = int(args.seed)
    dims = _parse_int_list(args.dims)
    n_prompts = int(args.n_prompts) if args.n_prompts > 0 else (2 if is_smoke else 4)
    max_new_tokens = int(args.max_new_tokens) if args.max_new_tokens > 0 else (24 if is_smoke else 192)
    matched_len = int(args.matched_len) if args.matched_len > 0 else (10 if is_smoke else 48)

    if is_smoke:
        device = torch.device("cpu")
        model, pad_id, eos_ids, model_name = build_smoke_qwen2_safe(seed, dtype=torch.bfloat16)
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
        print(f"=== [G4-S2 True Seq-Sum Pullback] Loading {model_name} on {gpu_name} ({vram_gb} GiB) ===", flush=True)
        tokenizer = AutoTokenizer.from_pretrained(model_name, trust_remote_code=False)
        if tokenizer.pad_token_id is None:
            tokenizer.pad_token = tokenizer.eos_token
        pad_id = int(tokenizer.pad_token_id)
        model = AutoModelForCausalLM.from_pretrained(
            model_name, torch_dtype=torch.bfloat16, attn_implementation="sdpa"
        ).to(device)
        eos_ids = resolve_eos_ids(model, tokenizer)

    model.eval()
    unit_rec = run_g4_s2_unit_assertions(model, pad_id, device)
    print(
        f"[G4-S2 Unit Assertions] PASS | logit_equiv_err={unit_rec['fast_rank1_logit_max_err']} "
        f"rational_witness_err={unit_rec['paper1_rational_witness_err']}",
        flush=True,
    )

    prompts = load_gsm8k_prompts(tokenizer, n_prompts=n_prompts, seed=seed, is_smoke=is_smoke)
    out_path = Path(args.out)

    receipt: dict[str, Any] = {
        "experiment": "G4_S2_true_unaveraged_seqsum_lm_head_pullback",
        "track": ["G4-S2", "Paper1_Section5"],
        "mode": "smoke" if is_smoke else "flagship",
        "model": model_name,
        "device": str(device),
        "gpu_name": torch.cuda.get_device_name(0) if device.type == "cuda" else "cpu",
        "vocab_size": int(model.lm_head.weight.shape[0]),
        "d_model": int(model.lm_head.weight.shape[1]),
        "seed": seed,
        "dims": dims,
        "n_prompts": n_prompts,
        "max_new_tokens": max_new_tokens,
        "matched_len": matched_len,
        "reward_profiles": {
            "binary": list(R_BINARY_4),
            "graded": list(R_GRADED_4),
        },
        "interior_offset_target_p0": list(P_INTERIOR_TARGET),
        "unit_assertions": unit_rec,
        "prompts": [],
        "paper1_canonical_summary": {},
        "scientific_invariants": {},
        "status": "running",
    }
    atomic_write_json(out_path, receipt)

    for p_idx, p_rec in enumerate(prompts):
        t_p = time.perf_counter()
        role_tag = "canonical" if p_idx == 0 else f"multi_prompt_check_{p_idx}"
        dual = select_dual_regime_real_completions(
            model,
            p_rec,
            pad_id=pad_id,
            eos_ids=eos_ids,
            device=device,
            is_smoke=is_smoke,
            seed=seed + p_idx * 1009,
            max_new_tokens=max_new_tokens,
            matched_len=matched_len,
        )

        prompt_entry: dict[str, Any] = {
            "prompt_index": p_idx,
            "role": role_tag,
            "prompt_id": p_rec["id"],
            "prompt_len_tokens": int(p_rec["prompt_ids"].numel()),
            "regimes": {},
        }

        for regime_name in ("length_matched", "variable_length"):
            reg_info = dual[regime_name]
            tensors = extract_true_seqsum_lm_head_tensors(
                model, p_rec["prompt_ids"], reg_info["comp_ids"], pad_id=pad_id, device=device
            )

            reg_entry: dict[str, Any] = {
                "regime": regime_name,
                "lengths": reg_info["lengths"],
                "natural_seqsum_logps": reg_info["natural_seqsum_logps"],
                "natural_softmax_p0": reg_info["natural_softmax_p0"],
                "natural_min_p0": reg_info["natural_min_p0"],
                "natural_is_interior": reg_info["natural_is_interior"],
                "binary_contact_factor": reg_info["binary_contact_factor"],
                "h_to_logits_max_err": tensors["h_to_logits_max_err"],
                "by_dim": {},
            }

            for d_sub in dims:
                subspace = build_orthonormal_lm_head_subspace(
                    tensors, d_sub=d_sub, seed=seed + p_idx * 97 + (0 if regime_name == "length_matched" else 53), device=device
                )

                # Decide charts to evaluate for this (regime, dim)
                chart_list: list[str] = ["seqsum_offset_interior", "tokmean_surrogate_offset"]
                if reg_info["natural_is_interior"]:
                    chart_list.insert(0, "seqsum_natural")
                if regime_name == "variable_length":
                    chart_list.append("tokmean_surrogate_natural")

                charts_out: dict[str, Any] = {}
                for ch_mode in chart_list:
                    # Run full 6th-order FD verification on canonical prompt (all dims & primary seqsum charts)
                    # AND on every prompt's 3D seqsum_offset_interior!
                    run_fd = (p_idx == 0 and ch_mode in ("seqsum_natural", "seqsum_offset_interior")) or (
                        d_sub == dims[0] and ch_mode == "seqsum_offset_interior"
                    )
                    ch_res = probe_chart_exact_pullback(
                        tensors,
                        subspace,
                        chart_mode=ch_mode,
                        lengths=reg_info["lengths"],
                        device=device,
                        do_fd_check=run_fd,
                    )
                    charts_out[ch_mode] = ch_res

                # Side-by-side comparison summary: true unaveraged seqsum vs per-token-mean surrogate
                s_ch = charts_out["seqsum_offset_interior"]
                t_ch = charts_out["tokmean_surrogate_offset"]
                s_g2 = s_ch["estimators"]["graded_std_grpo"]["by_G"]["G=2"]
                t_g2 = t_ch["estimators"]["graded_std_grpo"]["by_G"]["G=2"]
                s_g4 = s_ch["estimators"]["graded_std_grpo"]["by_G"]["G=4"]
                t_g4 = t_ch["estimators"]["graded_std_grpo"]["by_G"]["G=4"]
                s_bin_invL = s_ch["estimators"]["binary_grpo_invL"]["by_G"]["G=32"]
                t_bin_invL = t_ch["estimators"]["binary_grpo_invL"]["by_G"]["G=32"]

                reg_entry["by_dim"][f"{d_sub}D"] = {
                    "d_sub": d_sub,
                    "frobenius_orthonormality_err": subspace["frobenius_orthonormality_err"],
                    "charts": charts_out,
                    "seqsum_vs_tokmean_comparison": {
                        "graded_std_G2_seqsum_curl": s_g2["curl_2form_norm"],
                        "graded_std_G2_tokmean_curl": t_g2["curl_2form_norm"],
                        "graded_std_G2_seqsum_frob3": s_g2["frob3_norm"],
                        "graded_std_G2_tokmean_frob3": t_g2["frob3_norm"],
                        "graded_std_G2_seqsum_norm_frob3": s_g2["normalized_frob3"],
                        "graded_std_G2_tokmean_norm_frob3": t_g2["normalized_frob3"],
                        "graded_std_G4_seqsum_norm_frob3": s_g4["normalized_frob3"],
                        "graded_std_G4_tokmean_norm_frob3": t_g4["normalized_frob3"],
                        "binary_invL_G32_seqsum_level": s_bin_invL["level"],
                        "binary_invL_G32_tokmean_level": t_bin_invL["level"],
                    },
                }

                del subspace

            del tensors
            gc.collect()
            if device.type == "cuda":
                torch.cuda.empty_cache()

            prompt_entry["regimes"][regime_name] = reg_entry

        prompt_entry["runtime_seconds"] = round(time.perf_counter() - t_p, 2)
        receipt["prompts"].append(prompt_entry)

        # Print concise diagnostic per prompt
        lm_3d = prompt_entry["regimes"]["length_matched"]["by_dim"]["3D"]["charts"]["seqsum_natural"]
        vl_3d = prompt_entry["regimes"]["variable_length"]["by_dim"]["3D"]["charts"]["seqsum_offset_interior"]
        print(
            f"  [G4-S2 Prompt {p_idx} ({role_tag}) | {prompt_entry['runtime_seconds']}s] "
            f"LM(L={prompt_entry['regimes']['length_matched']['lengths'][0]}, min_p={lm_3d['min_p0']:.3f}): "
            f"bin_free={lm_3d['estimators']['binary_grpo_length_free']['by_G']['G=4']['curl_2form_norm']:.1e}, "
            f"graded_G2_h={lm_3d['estimators']['graded_std_grpo']['by_G']['G=2']['normalized_helicity_3d']:+.4f}, "
            f"loo={lm_3d['estimators']['exact_loo_const_len']['by_G']['G=4']['curl_2form_norm']:.1e} | "
            f"VL(L={prompt_entry['regimes']['variable_length']['lengths']}): "
            f"bin_invL_G32_h={vl_3d['estimators']['binary_grpo_invL']['by_G']['G=32']['normalized_helicity_3d']:+.4f}, "
            f"graded_G2_h={vl_3d['estimators']['graded_std_grpo']['by_G']['G=2']['normalized_helicity_3d']:+.4f}, "
            f"FD_rel={vl_3d['max_autograd_vs_fd_rel_err']}",
            flush=True,
        )
        atomic_write_json(out_path, receipt)

    # Build clean Paper 1 Section 5 canonical summary table from Prompt 0 (3D & 6D, both regimes & both charts)
    p0 = receipt["prompts"][0]
    receipt["paper1_canonical_summary"] = {
        "prompt_id": p0["prompt_id"],
        "length_matched_3D_seqsum_natural": p0["regimes"]["length_matched"]["by_dim"]["3D"]["charts"]["seqsum_natural"]["estimators"],
        "length_matched_3D_seqsum_offset": p0["regimes"]["length_matched"]["by_dim"]["3D"]["charts"]["seqsum_offset_interior"]["estimators"],
        "length_matched_3D_tokmean_offset": p0["regimes"]["length_matched"]["by_dim"]["3D"]["charts"]["tokmean_surrogate_offset"]["estimators"],
        "variable_length_3D_seqsum_offset": p0["regimes"]["variable_length"]["by_dim"]["3D"]["charts"]["seqsum_offset_interior"]["estimators"],
        "variable_length_3D_tokmean_offset": p0["regimes"]["variable_length"]["by_dim"]["3D"]["charts"]["tokmean_surrogate_offset"]["estimators"],
        "variable_length_6D_seqsum_offset": (
            p0["regimes"]["variable_length"]["by_dim"]["6D"]["charts"]["seqsum_offset_interior"]["estimators"]
            if "6D" in p0["regimes"]["variable_length"]["by_dim"]
            else None
        ),
    }

    invariants = verify_scientific_invariants(receipt)
    receipt["scientific_invariants"] = invariants
    receipt["status"] = "completed"
    receipt["total_runtime_seconds"] = round(time.perf_counter() - t_all, 2)
    atomic_write_json(out_path, receipt)

    print(
        f"\n=== [G4-S2 COMPLETE] {out_path} | all_invariants_passed={invariants['all_invariants_passed']} "
        f"| max_fd_rel_err={invariants['max_fd_rel_err']} | max_fd_abs_err={invariants['max_fd_abs_err']} "
        f"| {receipt['total_runtime_seconds']}s ===",
        flush=True,
    )
    return receipt


def build_arg_parser() -> argparse.ArgumentParser:
    default_out = Path(__file__).resolve().parent / "results" / "g4_s2_true_seqsum_pullback.json"
    p = argparse.ArgumentParser(description="G4-S2: True Unaveraged Seq-Sum lm_head Pullback (Paper 1 Sec. 5)")
    p.add_argument("--smoke", action="store_true", help="Fast $0 CPU smoke test (no transformers/scipy needed)")
    p.add_argument("--cpu-smoke", action="store_true", help="Alias for --smoke")
    p.add_argument("--out", type=Path, default=default_out, help="Output JSON receipt path")
    p.add_argument("--model", type=str, default="Qwen/Qwen2.5-1.5B-Instruct")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--dims", type=str, default="3,6", help="Comma-separated orthonormal LoRA subspace dims (default: 3,6)")
    p.add_argument("--n-prompts", type=int, default=0, help="0 -> auto (2 smoke, 4 full: 1 canonical + 3 multi-prompt)")
    p.add_argument("--max-new-tokens", type=int, default=0, help="0 -> auto (24 smoke, 192 full)")
    p.add_argument("--matched-len", type=int, default=0, help="0 -> auto (10 smoke, 48 full)")
    return p


if __name__ == "__main__":
    run_g4_s2_experiment(build_arg_parser().parse_args())
