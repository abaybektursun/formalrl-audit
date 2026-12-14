#!/usr/bin/env python3
"""Wave B GPU Validation Script G5a-S1: Real PairRM-hf + Qwen2.5-1.5B-Instruct SPPO.

Live GPU validation of `PairwiseLOOLowerBound` (`E5`) comparing:
  1. `full_k2`          : All C(K, 2) pairs/prompt (28 at K=8, 120 at K=16), updates all K responses.
  2. `unif2_fullk_loo`  : Exact PR_05 star-pairs 2K-3 pairs/prompt (13 at K=8, 29 at K=16),
                          updates only the 2 pre-selected responses/prompt with exact full-K LOO.
  3. `e5_cyclic_2query` : Random-permutation 2-regular cyclic tournament, K pairs/prompt
                          (8 at K=8 = 3.5x fewer PairRM calls; 16 at K=16 = 7.5x fewer calls),
                          updates all K responses with exact unbiased 2-neighbor LOO win rates
                          `p_hat(i) = 0.5 * (P(i > left) + P(i > right))` and exact zero-sum centering.

Key Engineering Invariants (Zero Confounds, Zero NaNs, Zero `llm_blender` Dependency):
  - Exact embedded `DebertaV2PairRM` architecture matching `llm-blender/PairRM-hf` safetensors
    (`pretrained_model.*` + `head_layer.{1,4}.{weight,bias}`) and exact `<|source|>`,
    `<|candidate1|>`, `<|candidate2|>` tokenization, compatible with both transformers 4.x and 5.x.
  - Exact upstream `uclaml/SPPO` squared log-ratio loss:
      L(theta) = (1/|S|) sum_{y in S} (beta_sppo * log(pi_theta(y|x) / pi_ref(y|x)) - (p_hat(y) - 0.5))^2
    using direct pairwise win probabilities (NO Bradley-Terry projection, NO self-play 0.5 diagonal),
    with default `beta_sppo = 0.05` so `beta_sppo * log_ratio` is on the exact `[-0.5, +0.5]` scale of
    `p_hat - 0.5` and gradients remain well-conditioned and unclipped.
  - Balanced cyclic round-robin edge orientation on `full_k2`, `unif2_fullk_loo`, and the frozen
    diagnostic (matching `e5_cyclic_2query`'s `deg_in = deg_out = 1`) so every updated vertex has
    position imbalance `|cand1_count - cand2_count| <= 1` (even K) or `0` (odd K), eliminating
    PairRM-hf's additive position-bias confound (`position_asymmetry_abs ~ 0.354`).
  - Full-weight BF16 policy (`Qwen/Qwen2.5-1.5B-Instruct`) + frozen BF16 reference (`pi_ref`) +
    frozen BF16 `llm-blender/PairRM-hf`, trained with `FP32MasterAdamW` (zero LoRA).
  - Hopper SDPA backward NaN guard (`enable_cudnn_sdp(False)` + `L % 128 != 64` pad guard & assert +
    strict right-padded repacking with explicit `position_ids` + `torch.where` masking).
  - Measures BOTH equal-step parity AND `matched_judge_call_budget` (explicitly NOT matched rollout
    compute) efficiency from a single run (extending `e5_cyclic_2query` to 2x steps, still 1.75x /
    3.75x cheaper in PairRM judge calls, while logging `pairrm_fraction_of_step_time`), plus a frozen
    32-prompt x K={8,16} empirical PairRM-score unbiasedness & gradient-variance diagnostic.
  - Mandatory $0 CPU `--smoke` mode runs in < 15s (supports both `transformers` Qwen2ForCausalLM
    and a pure-PyTorch fallback when `transformers` is absent in minimal CPU venvs).
"""

from __future__ import annotations

import argparse
import copy
import gc
import inspect
import json
import math
import os
from pathlib import Path
import random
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


DEFAULT_OUT_DIR = Path(__file__).resolve().parent / "results" / "wave_b"
ARMS_ALL = ("full_k2", "unif2_fullk_loo", "e5_cyclic_2query")

PAIRRM_SOURCE_PREFIX = "<|source|>"
PAIRRM_CAND1_PREFIX = "<|candidate1|>"
PAIRRM_CAND2_PREFIX = "<|candidate2|>"


# =============================================================================
# 1. Atomic JSON I/O, Hopper-Safe Right-Padded Repacking & FP32MasterAdamW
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
    """Strip ALL left padding and pack `[prompt_i, comp_i]` RIGHT-PADDED ONLY.

    Enforces `(max_tot - 1) % 128 != 64` as belt-and-suspenders guard against Hopper
    cuDNN SDPA backward NaN (#196678) and explicit `position_ids = arange(max_tot - 1)`.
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
    }


def masked_select_zero(rmask: torch.Tensor, val: torch.Tensor) -> torch.Tensor:
    """NaN-safe masking via `torch.where(rmask > 0.5, val, 0.0)` (blocks `0.0 * NaN` in backward)."""
    return torch.where(rmask > 0.5, val, torch.zeros_like(val))


def token_logprobs_from_logits(logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
    b, t, v = logits.shape
    return -F.cross_entropy(logits.float().reshape(b * t, v), targets.reshape(b * t), reduction="none").view(b, t)


def forward_right_padded_logprobs(
    model: nn.Module,
    packed_ids: torch.Tensor,
    packed_attn: torch.Tensor,
    *,
    position_ids: torch.Tensor | None = None,
) -> torch.Tensor:
    inp = packed_ids[:, :-1]
    assert inp.shape[1] % 128 != 64, (
        f"Hopper SDPA backward NaN guard (#196678): inp.shape[1]={inp.shape[1]} has L % 128 == 64"
    )
    tgt = packed_ids[:, 1:]
    attn = packed_attn[:, :-1]
    if position_ids is None:
        position_ids = torch.arange(inp.shape[1], dtype=torch.long, device=inp.device).unsqueeze(0).expand(inp.shape[0], -1)
    out = model(input_ids=inp, attention_mask=attn, position_ids=position_ids, use_cache=False)
    return token_logprobs_from_logits(out.logits, tgt)


def compute_batched_logprobs_nodiff(
    model: nn.Module,
    packed_ids: torch.Tensor,
    packed_attn: torch.Tensor,
    *,
    position_ids: torch.Tensor | None = None,
    mb_size: int = 8,
) -> torch.Tensor:
    was_training = model.training
    model.eval()
    n_seq = packed_ids.shape[0]
    parts: list[torch.Tensor] = []
    with torch.no_grad():
        for m0 in range(0, n_seq, mb_size):
            m1 = min(n_seq, m0 + mb_size)
            pos_mb = position_ids[m0:m1] if position_ids is not None else None
            lp = forward_right_padded_logprobs(model, packed_ids[m0:m1], packed_attn[m0:m1], position_ids=pos_mb)
            parts.append(lp.detach())
    if was_training:
        model.train()
    return torch.cat(parts, dim=0)


def schulman_k3_kl(lp: torch.Tensor, ref_lp: torch.Tensor, rmask: torch.Tensor) -> torch.Tensor:
    log_ratio = (ref_lp - lp).clamp(-10.0, 10.0)
    kl_raw = torch.exp(log_ratio) - log_ratio - 1.0
    return masked_select_zero(rmask, kl_raw)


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

    # Verify Hopper SDPA L % 128 == 64 pad guard in repack_right_padded & explicit assert
    p64 = torch.full((32,), 3, dtype=torch.long, device=device)
    c64 = torch.full((33,), 4, dtype=torch.long, device=device)  # tot = 65 -> tot - 1 = 64
    pack64 = repack_right_padded([p64], [c64], pad_id=pad_id, device=device)
    assert (pack64["packed_ids"].shape[1] - 1) % 128 != 64, "repack_right_padded failed to pad away L % 128 == 64"
    bad_ids = torch.full((1, 65), 3, dtype=torch.long, device=device)
    bad_attn = torch.ones_like(bad_ids)
    try:
        forward_right_padded_logprobs(model, bad_ids, bad_attn)
    except AssertionError:
        pass
    else:
        raise RuntimeError("forward_right_padded_logprobs failed to reject inp.shape[1] % 128 == 64")

    return max_err


class FP32MasterAdamW:
    """Full-Weight BF16 AdamW backed by exact FP32 master weights (zero BF16-RTN sticking)."""

    def __init__(
        self,
        named_params: Iterable[tuple[str, nn.Parameter]],
        *,
        lr: float = 2e-6,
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
# 2. Smoke Models (Qwen2ForCausalLM when transformers present; pure-Torch fallback)
# =============================================================================


class _TinyCausalBlock(nn.Module):
    def __init__(self, hidden_size: int, num_heads: int, intermediate_size: int) -> None:
        super().__init__()
        self.hidden_size = hidden_size
        self.num_heads = num_heads
        self.head_dim = hidden_size // num_heads
        self.ln1 = nn.LayerNorm(hidden_size)
        self.q_proj = nn.Linear(hidden_size, hidden_size, bias=False)
        self.k_proj = nn.Linear(hidden_size, hidden_size, bias=False)
        self.v_proj = nn.Linear(hidden_size, hidden_size, bias=False)
        self.o_proj = nn.Linear(hidden_size, hidden_size, bias=False)
        self.ln2 = nn.LayerNorm(hidden_size)
        self.up_proj = nn.Linear(hidden_size, intermediate_size, bias=False)
        self.down_proj = nn.Linear(intermediate_size, hidden_size, bias=False)

    def forward(self, x: torch.Tensor, attn_mask_bool: torch.Tensor) -> torch.Tensor:
        b, t, h = x.shape
        h1 = self.ln1(x)
        q = self.q_proj(h1).view(b, t, self.num_heads, self.head_dim).transpose(1, 2)
        k = self.k_proj(h1).view(b, t, self.num_heads, self.head_dim).transpose(1, 2)
        v = self.v_proj(h1).view(b, t, self.num_heads, self.head_dim).transpose(1, 2)
        scores = torch.matmul(q.float(), k.float().transpose(-2, -1)) / math.sqrt(self.head_dim)
        scores = scores.masked_fill(~attn_mask_bool, -1e9)
        probs = torch.softmax(scores, dim=-1).to(v.dtype)
        ctx = torch.matmul(probs, v).transpose(1, 2).contiguous().view(b, t, h)
        x = x + self.o_proj(ctx)
        h2 = self.ln2(x)
        x = x + self.down_proj(F.silu(self.up_proj(h2)))
        return x


class TinySmokeCausalLM(nn.Module):
    """Pure-PyTorch 2-layer causal LM matching Qwen2ForCausalLM forward/generate interface."""

    def __init__(
        self,
        *,
        vocab_size: int = 32,
        hidden_size: int = 64,
        intermediate_size: int = 128,
        num_hidden_layers: int = 2,
        num_attention_heads: int = 4,
        max_position_embeddings: int = 256,
        pad_token_id: int = 0,
        bos_token_id: int = 1,
        eos_token_id: int = 2,
    ) -> None:
        super().__init__()
        self.config = SimpleNamespace(
            vocab_size=vocab_size,
            hidden_size=hidden_size,
            intermediate_size=intermediate_size,
            num_hidden_layers=num_hidden_layers,
            num_attention_heads=num_attention_heads,
            max_position_embeddings=max_position_embeddings,
            pad_token_id=pad_token_id,
            bos_token_id=bos_token_id,
            eos_token_id=eos_token_id,
        )
        self.embed_tokens = nn.Embedding(vocab_size, hidden_size)
        self.pos_embed = nn.Embedding(max_position_embeddings, hidden_size)
        self.layers = nn.ModuleList(
            [_TinyCausalBlock(hidden_size, num_attention_heads, intermediate_size) for _ in range(num_hidden_layers)]
        )
        self.norm = nn.LayerNorm(hidden_size)
        self.lm_head = nn.Linear(hidden_size, vocab_size, bias=False)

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
        if attention_mask is None:
            attention_mask = torch.ones((b, t), dtype=torch.long, device=device)
        if position_ids is None:
            # Matches HF right/left-padded position_ids convention
            pos = (attention_mask.cumsum(dim=1) - 1).clamp(min=0)
        else:
            pos = position_ids.clamp(min=0, max=self.config.max_position_embeddings - 1)

        causal = torch.tril(torch.ones((t, t), dtype=torch.bool, device=device)).unsqueeze(0).unsqueeze(0)
        key_valid = attention_mask.bool()[:, None, None, :]
        eye = torch.eye(t, dtype=torch.bool, device=device).unsqueeze(0).unsqueeze(0)
        attn_mask_bool = (causal & key_valid) | eye

        x = self.embed_tokens(input_ids) + self.pos_embed(pos)
        for layer in self.layers:
            x = layer(x, attn_mask_bool)
        logits = self.lm_head(self.norm(x))
        return SimpleNamespace(logits=logits)

    @torch.no_grad()
    def generate(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
        max_new_tokens: int = 12,
        num_return_sequences: int = 1,
        do_sample: bool = False,
        temperature: float | None = 1.0,
        top_p: float | None = 1.0,
        top_k: int | None = None,
        pad_token_id: int = 0,
        eos_token_id: int | list[int] = 2,
    ) -> torch.Tensor:
        del top_k
        device = input_ids.device
        if attention_mask is None:
            attention_mask = torch.ones_like(input_ids)
        ids = input_ids.repeat_interleave(num_return_sequences, dim=0)
        attn = attention_mask.repeat_interleave(num_return_sequences, dim=0)
        eos_set = {eos_token_id} if isinstance(eos_token_id, int) else set(eos_token_id)
        finished = torch.zeros(ids.shape[0], dtype=torch.bool, device=device)

        for _ in range(max_new_tokens):
            out = self.forward(input_ids=ids, attention_mask=attn, use_cache=False)
            next_logits = out.logits[:, -1, :].float()
            # Avoid sampling pad token during synthetic rollouts
            next_logits[:, pad_token_id] = -1e9
            if do_sample:
                temp = max(float(temperature if temperature is not None else 1.0), 1e-5)
                scaled = next_logits / temp
                probs = torch.softmax(scaled, dim=-1)
                if top_p is not None and 0.0 < float(top_p) < 1.0:
                    sorted_probs, sorted_idx = torch.sort(probs, descending=True, dim=-1)
                    cdf = torch.cumsum(sorted_probs, dim=-1)
                    keep = (cdf - sorted_probs) <= float(top_p)
                    keep[:, 0] = True
                    filtered = torch.where(keep, sorted_probs, torch.zeros_like(sorted_probs))
                    filtered = filtered / filtered.sum(dim=-1, keepdim=True).clamp(min=1e-12)
                    sampled_pos = torch.multinomial(filtered, num_samples=1)
                    next_tok = sorted_idx.gather(-1, sampled_pos).squeeze(-1)
                else:
                    next_tok = torch.multinomial(probs, num_samples=1).squeeze(-1)
            else:
                next_tok = torch.argmax(next_logits, dim=-1)

            next_tok = torch.where(finished, torch.full_like(next_tok, pad_token_id), next_tok)
            ids = torch.cat([ids, next_tok.unsqueeze(1)], dim=1)
            attn = torch.cat([attn, (~finished).long().unsqueeze(1)], dim=1)
            for eid in eos_set:
                finished = finished | (next_tok == eid)
            if bool(finished.all().item()):
                break
        return ids


def build_smoke_policy_model(seed: int, *, dtype: torch.dtype = torch.bfloat16) -> tuple[nn.Module, int, list[int], str]:
    """Build tiny Qwen2ForCausalLM if `transformers` is installed, else pure-Torch TinySmokeCausalLM."""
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
        model = Qwen2ForCausalLM(cfg).to(dtype=dtype)
        return model, 0, [2], "transformers_qwen2"
    except ImportError:
        model = TinySmokeCausalLM(
            vocab_size=32,
            hidden_size=64,
            intermediate_size=128,
            num_hidden_layers=2,
            num_attention_heads=4,
            max_position_embeddings=256,
            pad_token_id=0,
            bos_token_id=1,
            eos_token_id=2,
        ).to(dtype=dtype)
        return model, 0, [2], "pure_torch_fallback"


# =============================================================================
# 3. Exact `llm-blender/PairRM-hf` Judge (Zero `llm_blender` pip Dependency!)
# =============================================================================


def _sanitize_pairrm_text(text: str) -> str:
    """Prevent accidental collision with PairRM's 3 special delimiter tokens inside raw text."""
    return (
        text.replace(PAIRRM_SOURCE_PREFIX, " ")
        .replace(PAIRRM_CAND1_PREFIX, " ")
        .replace(PAIRRM_CAND2_PREFIX, " ")
    )


def _define_deberta_v2_pairrm_cls() -> type[nn.Module]:
    """Define exact `DebertaV2PairRM` matching `llm-blender/PairRM-hf` safetensors (transformers 4.x & 5.x)."""
    from transformers.modeling_outputs import SequenceClassifierOutput
    from transformers.models.deberta_v2.modeling_deberta_v2 import (
        DebertaV2Model,
        DebertaV2PreTrainedModel,
    )

    class DebertaV2PairRM(DebertaV2PreTrainedModel):
        def __init__(self, config: Any) -> None:
            super().__init__(config)
            self.n_tasks = int(getattr(config, "n_tasks", 1))
            self.drop_out = float(getattr(config, "drop_out", 0.05))
            self.pretrained_model = DebertaV2Model(config)
            self.hidden_size = int(config.hidden_size)

            # Safe defaults for transformers 5.x where config.sep_token_id is omitted in PairRM-hf config.json
            self.sep_token_id = int(getattr(config, "sep_token_id", 2))
            self.source_prefix_id = int(getattr(config, "source_prefix_id", 128001))
            self.cand1_prefix_id = int(getattr(config, "cand1_prefix_id", 128002))
            self.cand2_prefix_id = int(getattr(config, "cand2_prefix_id", 128003))
            self.cand_prefix_id = int(getattr(config, "cand_prefix_id", 128004))

            # Exact state_dict keys in llm-blender/PairRM-hf/model.safetensors:
            # head_layer.1.{weight,bias} [1024, 2048], head_layer.4.{weight,bias} [1, 1024]
            self.head_layer = nn.Sequential(
                nn.Dropout(self.drop_out),
                nn.Linear(2 * self.hidden_size, 1 * self.hidden_size),
                nn.Tanh(),
                nn.Dropout(self.drop_out),
                nn.Linear(1 * self.hidden_size, self.n_tasks),
            )
            self.sigmoid = nn.Sigmoid()
            self.post_init()

        def forward(
            self,
            input_ids: torch.Tensor | None = None,
            attention_mask: torch.Tensor | None = None,
            token_type_ids: torch.Tensor | None = None,
            position_ids: torch.Tensor | None = None,
            inputs_embeds: torch.Tensor | None = None,
            labels: torch.Tensor | None = None,
            output_attentions: bool | None = None,
            output_hidden_states: bool | None = None,
            return_dict: bool | None = None,
        ) -> SequenceClassifierOutput:
            del labels, return_dict
            assert input_ids is not None
            if attention_mask is not None:
                keep_column_mask = attention_mask.ne(0).any(dim=0)
                input_ids = input_ids[:, keep_column_mask]
                attention_mask = attention_mask[:, keep_column_mask]

            src_mask = input_ids == self.source_prefix_id
            c1_mask = input_ids == self.cand1_prefix_id
            c2_mask = input_ids == self.cand2_prefix_id
            assert bool(src_mask.any(dim=1).all().item()), "<|source|> prefix id missing in PairRM input_ids"
            assert bool(c1_mask.any(dim=1).all().item()), "<|candidate1|> prefix id missing in PairRM input_ids"
            assert bool(c2_mask.any(dim=1).all().item()), "<|candidate2|> prefix id missing in PairRM input_ids"

            outputs = self.pretrained_model(
                input_ids=input_ids,
                attention_mask=attention_mask,
                output_hidden_states=True,
                return_dict=True,
                token_type_ids=token_type_ids,
                position_ids=position_ids,
                inputs_embeds=inputs_embeds,
                output_attentions=output_attentions,
            )
            encs = outputs.hidden_states[-1]
            rows = torch.arange(input_ids.shape[0], device=input_ids.device)
            source_encs = encs[rows, src_mask.int().argmax(dim=1), :]
            cand1_encs = encs[rows, c1_mask.int().argmax(dim=1), :]
            cand2_encs = encs[rows, c2_mask.int().argmax(dim=1), :]

            source_cand1_encs = torch.cat([source_encs, cand1_encs], dim=-1)
            source_cand2_encs = torch.cat([source_encs, cand2_encs], dim=-1)
            left_pred_scores = self.head_layer(source_cand1_encs)
            right_pred_scores = self.head_layer(source_cand2_encs)
            preds = (left_pred_scores - right_pred_scores).mean(dim=-1)
            return SequenceClassifierOutput(
                loss=None,
                logits=preds,
                hidden_states=outputs.hidden_states if output_hidden_states else None,
                attentions=outputs.attentions,
            )

    return DebertaV2PairRM


def _load_pretrained_with_dtype(cls: Any, model_name: str, *, dtype: torch.dtype, **extra: Any) -> Any:
    """Load HF PreTrainedModel across both transformers 4.x (`torch_dtype`) and 5.x (`dtype`)."""
    try:
        sig = inspect.signature(cls.from_pretrained)
        if "dtype" in sig.parameters:
            return cls.from_pretrained(model_name, dtype=dtype, **extra)
    except Exception:
        pass
    return cls.from_pretrained(model_name, torch_dtype=dtype, **extra)


class PairRMJudge:
    """Real `llm-blender/PairRM-hf` pairwise judge with exact GPU wall-clock instrumentation."""

    def __init__(
        self,
        model_name: str,
        *,
        device: torch.device,
        dtype: torch.dtype = torch.bfloat16,
        batch_size: int = 16,
        source_max_length: int = 1224,
        candidate_max_length: int = 412,
    ) -> None:
        from transformers import AutoTokenizer

        self.model_name = model_name
        self.device = device
        self.dtype = dtype
        self.batch_size = max(1, int(batch_size))
        self.source_max_length = int(source_max_length)
        self.candidate_max_length = int(candidate_max_length)
        self.max_length = self.source_max_length + 2 * self.candidate_max_length

        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        pairrm_cls = _define_deberta_v2_pairrm_cls()
        loaded = _load_pretrained_with_dtype(pairrm_cls, model_name, dtype=dtype, output_loading_info=True)
        model, loading_info = loaded
        missing = set(loading_info.get("missing_keys", ()))
        unexpected = set(loading_info.get("unexpected_keys", ()))
        mismatched = list(loading_info.get("mismatched_keys", ()))
        assert not missing and not unexpected and not mismatched, (
            f"PairRM-hf weight load mismatch: missing={missing}, unexpected={unexpected}, mismatched={mismatched}"
        )
        self.model = model.to(device=device, dtype=dtype).eval()
        for p in self.model.parameters():
            p.requires_grad_(False)
        self.loading_info = {
            "missing_keys": sorted(missing),
            "unexpected_keys": sorted(unexpected),
            "mismatched_keys": mismatched,
            "num_params": sum(int(p.numel()) for p in self.model.parameters()),
        }

    def _tokenize_batch(self, prompts: Sequence[str], cand_a: Sequence[str], cand_b: Sequence[str]) -> dict[str, torch.Tensor]:
        ids: list[list[int]] = []
        for s, c1, c2 in zip(prompts, cand_a, cand_b):
            s_ids = self.tokenizer.encode(
                PAIRRM_SOURCE_PREFIX + _sanitize_pairrm_text(s),
                max_length=self.source_max_length,
                truncation=True,
            )
            cand_max = max(16, (self.max_length - len(s_ids)) // 2)
            c1_ids = self.tokenizer.encode(
                PAIRRM_CAND1_PREFIX + _sanitize_pairrm_text(c1),
                max_length=cand_max,
                truncation=True,
            )
            c2_ids = self.tokenizer.encode(
                PAIRRM_CAND2_PREFIX + _sanitize_pairrm_text(c2),
                max_length=cand_max,
                truncation=True,
            )
            ids.append(s_ids + c1_ids + c2_ids)
        return self.tokenizer.pad({"input_ids": ids}, return_tensors="pt", padding=True)

    @torch.no_grad()
    def score_pairs_timed(
        self,
        prompts: Sequence[str],
        cand_a: Sequence[str],
        cand_b: Sequence[str],
    ) -> tuple[np.ndarray, float, float]:
        """Score `(prompts, cand_a, cand_b)` returning `(probs_a_gt_b, total_wall_s, gpu_forward_s)`."""
        n = len(prompts)
        assert n == len(cand_a) == len(cand_b)
        if n == 0:
            return np.zeros(0, dtype=np.float64), 0.0, 0.0

        t_tot0 = time.perf_counter()
        probs_chunks: list[np.ndarray] = []
        gpu_fwd_s = 0.0

        for start in range(0, n, self.batch_size):
            end = min(n, start + self.batch_size)
            enc = self._tokenize_batch(prompts[start:end], cand_a[start:end], cand_b[start:end])
            enc = {k: v.to(self.device, non_blocking=True) for k, v in enc.items()}

            if self.device.type == "cuda":
                torch.cuda.synchronize(self.device)
            t_gpu0 = time.perf_counter()
            out = self.model(**enc)
            logits_fp32 = out.logits.float()
            probs_t = torch.sigmoid(logits_fp32)
            if self.device.type == "cuda":
                torch.cuda.synchronize(self.device)
            gpu_fwd_s += time.perf_counter() - t_gpu0
            probs_chunks.append(probs_t.detach().cpu().numpy().astype(np.float64))

        total_wall_s = time.perf_counter() - t_tot0
        return np.concatenate(probs_chunks, axis=0), float(total_wall_s), float(gpu_fwd_s)

    def score_pairs(
        self,
        prompts: Sequence[str],
        cand_a: Sequence[str],
        cand_b: Sequence[str],
    ) -> np.ndarray:
        probs, _, _ = self.score_pairs_timed(prompts, cand_a, cand_b)
        return probs

    def verify_readme_sanity(self) -> dict[str, float]:
        """Verify loaded weights on exact PairRM-hf README sanity examples."""
        prompts = ["hello!", "I love you!"]
        cand_a = ["hi!", "I hate you!"]
        cand_b = ["f**k off!", "I love you, too!"]
        probs = self.score_pairs(prompts, cand_a, cand_b)
        assert probs[0] > 0.7 and probs[1] < 0.3, f"PairRM-hf README sanity failed: probs={probs.tolist()}"
        return {"prob_ex0_expect_gt_07": round(float(probs[0]), 6), "prob_ex1_expect_lt_03": round(float(probs[1]), 6)}


class MockPairwiseJudge:
    """Lightweight deterministic CPU mock judge matching `PairRMJudge` interface (`--smoke` mode).

    Includes both scalar quality terms and a weak non-transitive cyclic interaction plus slight
    raw position asymmetry (matching real PairRM properties so symmetric eval & edge-orientation
    balancing are exercised end-to-end).
    """

    def __init__(self, *, position_bias: float = 0.04) -> None:
        self.model_name = "MockPairwiseJudge(smoke)"
        self.position_bias = float(position_bias)
        self.loading_info = {"mode": "mock_smoke", "position_bias": self.position_bias}

    @staticmethod
    def _parse_tokens(text: str) -> list[int]:
        toks: list[int] = []
        for part in text.split():
            if part.startswith("t") and part[1:].isdigit():
                toks.append(int(part[1:]))
            else:
                toks.append((sum(ord(ch) for ch in part) % 29) + 3)
        return toks if toks else [3]

    @staticmethod
    def _prompt_phase(prompt: str) -> int:
        return sum((i + 1) * ord(ch) for i, ch in enumerate(prompt)) % 7

    def _quality_and_class(self, prompt: str, cand: str) -> tuple[float, int]:
        toks = self._parse_tokens(cand)
        phase = self._prompt_phase(prompt)
        # Encourage specific token subsets & moderate lengths so SPPO has clear learnable signal
        good = sum(1.0 for t in toks if ((t + phase) % 3) == 0)
        bad = sum(1.0 for t in toks if ((t + phase) % 5) == 0)
        uniq_bonus = 0.25 * len(set(toks)) / max(1.0, float(len(toks)))
        q = 0.45 * (good - 0.6 * bad) / max(1.0, float(len(toks))) + uniq_bonus
        cyc_cls = (sum(toks) + phase) % 3
        return float(q), int(cyc_cls)

    def score_pairs_timed(
        self,
        prompts: Sequence[str],
        cand_a: Sequence[str],
        cand_b: Sequence[str],
    ) -> tuple[np.ndarray, float, float]:
        n = len(prompts)
        assert n == len(cand_a) == len(cand_b)
        if n == 0:
            return np.zeros(0, dtype=np.float64), 0.0, 0.0
        t0 = time.perf_counter()
        logits = np.empty(n, dtype=np.float64)
        for i, (pr, a, b) in enumerate(zip(prompts, cand_a, cand_b)):
            qa, ca = self._quality_and_class(pr, a)
            qb, cb = self._quality_and_class(pr, b)
            # Weak non-transitive 3-cycle interaction (0 > 1 > 2 > 0)
            cyc = 0.0
            if (ca - cb) % 3 == 2:
                cyc = 0.35
            elif (ca - cb) % 3 == 1:
                cyc = -0.35
            logits[i] = 2.5 * (qa - qb) + cyc + self.position_bias
        probs = 1.0 / (1.0 + np.exp(-np.clip(logits, -30.0, 30.0)))
        dt = time.perf_counter() - t0
        return probs, float(dt), float(dt)

    def score_pairs(
        self,
        prompts: Sequence[str],
        cand_a: Sequence[str],
        cand_b: Sequence[str],
    ) -> np.ndarray:
        probs, _, _ = self.score_pairs_timed(prompts, cand_a, cand_b)
        return probs


def run_deberta_pairrm_cpu_unit_test() -> dict[str, Any]:
    """Verify embedded `DebertaV2PairRM` class (if `transformers` installed) on CPU in <0.5s."""
    try:
        import tempfile
        from transformers import DebertaV2Config
    except ImportError:
        return {"ran": False, "reason": "transformers_not_installed_in_current_venv"}

    pairrm_cls = _define_deberta_v2_pairrm_cls()
    cfg = DebertaV2Config(
        vocab_size=128005,
        hidden_size=32,
        num_hidden_layers=1,
        num_attention_heads=2,
        intermediate_size=64,
        max_position_embeddings=512,
        position_biased_input=False,
        relative_attention=True,
        position_buckets=64,
        max_relative_positions=-1,
        share_att_key=True,
        pos_att_type=["p2c", "c2p"],
    )
    m = pairrm_cls(cfg).to(torch.bfloat16).eval()
    head_keys = sorted(k for k in m.state_dict() if not k.startswith("pretrained_model."))
    expected_head = ["head_layer.1.bias", "head_layer.1.weight", "head_layer.4.bias", "head_layer.4.weight"]
    assert head_keys == expected_head, f"Unexpected PairRM head keys: {head_keys}"

    x = torch.full((2, 24), 10, dtype=torch.long)
    x[:, 0], x[:, 1], x[:, 7] = 1, 128001, 2
    x[:, 8], x[:, 9], x[:, 15] = 1, 128002, 2
    x[:, 16], x[:, 17], x[:, 23] = 1, 128003, 2
    am = torch.ones_like(x)
    with torch.no_grad():
        out = m(input_ids=x, attention_mask=am)
    assert out.logits.shape == (2,) and bool(torch.isfinite(out.logits).all().item())

    with tempfile.TemporaryDirectory() as td:
        m.save_pretrained(td)
        m2, info = _load_pretrained_with_dtype(pairrm_cls, td, dtype=torch.bfloat16, output_loading_info=True)
        assert not info.get("missing_keys") and not info.get("unexpected_keys")
        with torch.no_grad():
            out2 = m2.eval()(input_ids=x, attention_mask=am)
        assert torch.allclose(out.logits.float(), out2.logits.float(), atol=1e-4)

    return {
        "ran": True,
        "head_keys_exact_match": True,
        "bf16_forward_finite": True,
        "save_load_roundtrip_exact": True,
    }


# =============================================================================
# 4. Pairwise Tournament Estimators (Exact E5 / PR_05 Pair Indexing & Scoring)
# =============================================================================


def expected_pairrm_calls_per_prompt(arm: str, k: int) -> int:
    if arm == "full_k2":
        return k * (k - 1) // 2
    if arm == "unif2_fullk_loo":
        return 2 * k - 3
    if arm == "e5_cyclic_2query":
        return k
    raise ValueError(f"Unknown arm: {arm}")


def _balanced_round_robin_on_vertices(
    verts: Sequence[int],
    rng: np.random.Generator,
) -> tuple[list[tuple[int, int]], list[int]]:
    """Build a balanced cyclic round-robin tournament on a random permutation of `verts`.

    For d = 1 .. (K - 1) // 2, emits directed edges (pi[t], pi[(t + d) % K]), giving every
    vertex exactly (K - 1) // 2 cand1 and (K - 1) // 2 cand2 appearances. When K is even,
    the K // 2 antipodal pairs (a perfect matching) are randomly oriented, yielding
    cand1_count in {K//2 - 1, K//2} and |cand1_count - cand2_count| == 1 (0 for odd K).
    """
    k = len(verts)
    perm = [int(verts[i]) for i in rng.permutation(k).tolist()]
    edges: list[tuple[int, int]] = []
    half_odd = (k - 1) // 2
    for d in range(1, half_odd + 1):
        for t in range(k):
            edges.append((perm[t], perm[(t + d) % k]))
    if k % 2 == 0:
        half = k // 2
        flips = rng.integers(0, 2, size=half)
        for t in range(half):
            u, v = perm[t], perm[t + half]
            edges.append((u, v) if int(flips[t]) == 0 else (v, u))
    assert len(edges) == k * (k - 1) // 2
    return edges, perm


def build_balanced_round_robin_edges(k: int, rng: np.random.Generator) -> list[tuple[int, int]]:
    """Build a balanced cyclic round-robin tournament on `{0..k-1}` (`max_vertex_pos_imbalance <= 1`)."""
    edges, _ = _balanced_round_robin_on_vertices(list(range(k)), rng)
    return edges


def _nested_balanced_round_robin_on_vertices(
    verts: Sequence[int],
    split_sizes: Sequence[int],
    rng: np.random.Generator,
) -> tuple[list[tuple[int, int]], list[int]]:
    """Recursively build a balanced tournament on `verts` whose prefix sub-tournaments are also balanced."""
    k = len(verts)
    if not split_sizes:
        return _balanced_round_robin_on_vertices(verts, rng)
    half = int(split_sizes[-1])
    assert k == 2 * half and half % 2 == 0
    edges_a, perm_a = _nested_balanced_round_robin_on_vertices(verts[:half], split_sizes[:-1], rng)
    edges_b, perm_b = _balanced_round_robin_on_vertices(verts[half:], rng)
    cross_edges: list[tuple[int, int]] = []
    q = half // 2
    for a in range(half):
        for d in range(q):
            cross_edges.append((perm_a[a], perm_b[(a + d) % half]))
        for d in range(q, half):
            cross_edges.append((perm_b[(a + d) % half], perm_a[a]))
    all_edges = edges_a + edges_b + cross_edges
    assert len(all_edges) == k * (k - 1) // 2
    return all_edges, perm_a + perm_b


def build_balanced_star_edges(
    k: int,
    a_idx: int,
    b_idx: int,
    rng: np.random.Generator,
) -> list[tuple[int, int]]:
    """Build balanced PR_05 star-pairs edges (2K-3 pairs) for selected pair `(a_idx, b_idx)`.

    Splits the K-2 cross-opponents evenly between cand1 and cand2 for both selected vertices so
    each selected vertex has `|cand1_count - cand2_count| == (k - 1) % 2` (`0` odd K, `1` even K).
    """
    if int(rng.integers(0, 2)) == 0:
        first_v, second_v = a_idx, b_idx
    else:
        first_v, second_v = b_idx, a_idx
    edges: list[tuple[int, int]] = [(first_v, second_v)]
    others = [m for m in range(k) if m != a_idx and m != b_idx]

    perm_first = rng.permutation(others).tolist()
    n_first_c1 = (k - 2) // 2
    for m in perm_first[:n_first_c1]:
        edges.append((first_v, int(m)))
    for m in perm_first[n_first_c1:]:
        edges.append((int(m), first_v))

    perm_second = rng.permutation(others).tolist()
    n_second_c1 = (k - 1) // 2
    for m in perm_second[:n_second_c1]:
        edges.append((second_v, int(m)))
    for m in perm_second[n_second_c1:]:
        edges.append((int(m), second_v))

    assert len(edges) == 2 * k - 3
    return edges


def compute_max_vertex_pos_imbalance(
    edges: Sequence[tuple[int, int]],
    vertices: Sequence[int],
) -> int:
    """Compute `max_{v in vertices} |cand1_count(v) - cand2_count(v)|` for directed `(cand1, cand2)` edges."""
    c1: dict[int, int] = {int(v): 0 for v in vertices}
    c2: dict[int, int] = {int(v): 0 for v in vertices}
    for u, v in edges:
        if u in c1:
            c1[u] += 1
        if v in c2:
            c2[v] += 1
    return max((abs(c1[int(v)] - c2[int(v)]) for v in vertices), default=0)


def score_batch_with_arm(
    raw_prompts: Sequence[str],
    cand_groups: Sequence[Sequence[str]],
    *,
    arm: str,
    judge: PairRMJudge | MockPairwiseJudge,
    rng: np.random.Generator,
) -> dict[str, Any]:
    """Score a batch of `B` prompts x `K` candidate responses under `arm`.

    Uses balanced round-robin / balanced star / cyclic edge orientations so every updated vertex
    has `|cand1_count - cand2_count| <= 1` (`0` for `e5_cyclic_2query` and all odd `K`),
    eliminating first-order PairRM additive position bias.

    Returns:
      - `selected_flat_indices`: list[int] of flat indices `b*K + i` to include in SPPO loss
      - `selected_p_hat`: np.ndarray of shape `(len(selected_flat_indices),)` in `[0, 1]`
      - `pairrm_calls`: exact number of PairRM pairwise comparisons executed
      - `pairrm_total_wall_s`, `pairrm_gpu_forward_s`: exact wall-clock timings
      - `zero_sum_max_err`: max `|sum_i (p_hat - 0.5)|` across prompts (exact 0 for full_k2 & cyclic)
      - `max_vertex_pos_imbalance`: max `|cand1_count - cand2_count|` over all updated vertices
    """
    bsz = len(raw_prompts)
    assert bsz == len(cand_groups) and bsz > 0
    k = len(cand_groups[0])
    assert all(len(g) == k for g in cand_groups)
    assert k >= 3, f"K must be >= 3, got {k}"

    flat_prompts: list[str] = []
    flat_a: list[str] = []
    flat_b: list[str] = []
    # Each edge record: (prompt_idx, idx_u, idx_v) where judge scores P(u > v)
    edge_meta: list[tuple[int, int, int]] = []
    per_prompt_sel: list[list[int]] = []

    if arm == "full_k2":
        for b in range(bsz):
            per_prompt_sel.append(list(range(k)))
            for u, v in build_balanced_round_robin_edges(k, rng):
                flat_prompts.append(raw_prompts[b])
                flat_a.append(cand_groups[b][u])
                flat_b.append(cand_groups[b][v])
                edge_meta.append((b, u, v))

    elif arm == "unif2_fullk_loo":
        for b in range(bsz):
            picked = rng.choice(k, size=2, replace=False)
            a_idx, b_idx = int(picked[0]), int(picked[1])
            per_prompt_sel.append([a_idx, b_idx])
            # Balanced starPairs(a, b): 2K - 3 pairs with |cand1 - cand2| <= 1 for both a and b
            for u, v in build_balanced_star_edges(k, a_idx, b_idx, rng):
                flat_prompts.append(raw_prompts[b])
                flat_a.append(cand_groups[b][u])
                flat_b.append(cand_groups[b][v])
                edge_meta.append((b, u, v))

    elif arm == "e5_cyclic_2query":
        for b in range(bsz):
            per_prompt_sel.append(list(range(k)))
            perm = rng.permutation(k).tolist()
            # K directed cycle edges (perm[t], perm[(t+1)%K]): every response appears once in cand1 and once in cand2!
            for t in range(k):
                u = int(perm[t])
                v = int(perm[(t + 1) % k])
                flat_prompts.append(raw_prompts[b])
                flat_a.append(cand_groups[b][u])
                flat_b.append(cand_groups[b][v])
                edge_meta.append((b, u, v))
    else:
        raise ValueError(f"Unknown arm: {arm}")

    expected_calls = bsz * expected_pairrm_calls_per_prompt(arm, k)
    assert len(edge_meta) == expected_calls, f"Edge count mismatch for {arm} K={k}: {len(edge_meta)} vs {expected_calls}"

    probs, total_wall_s, gpu_fwd_s = judge.score_pairs_timed(flat_prompts, flat_a, flat_b)
    assert probs.shape == (expected_calls,) and bool(np.all(np.isfinite(probs)))

    # Accumulate LOO win rates strictly from the queried edges (never reading diagonal self-play 0.5!)
    win_sum = np.zeros((bsz, k), dtype=np.float64)
    deg = np.zeros((bsz, k), dtype=np.float64)
    out_deg = np.zeros((bsz, k), dtype=np.int64)
    in_deg = np.zeros((bsz, k), dtype=np.int64)
    for (b, u, v), p_uv in zip(edge_meta, probs.tolist()):
        win_sum[b, u] += p_uv
        deg[b, u] += 1.0
        out_deg[b, u] += 1
        win_sum[b, v] += 1.0 - p_uv
        deg[b, v] += 1.0
        in_deg[b, v] += 1

    selected_flat_indices: list[int] = []
    selected_p_hat: list[float] = []
    zero_sum_max_err = 0.0
    max_vertex_pos_imbalance = 0

    for b in range(bsz):
        sel_b = per_prompt_sel[b]
        p_b: list[float] = []
        for idx in sel_b:
            if arm == "full_k2":
                assert int(deg[b, idx]) == k - 1
            elif arm == "unif2_fullk_loo":
                assert int(deg[b, idx]) == k - 1
            elif arm == "e5_cyclic_2query":
                assert int(deg[b, idx]) == 2
            imb = abs(int(out_deg[b, idx]) - int(in_deg[b, idx]))
            max_vertex_pos_imbalance = max(max_vertex_pos_imbalance, imb)
            p_val = float(win_sum[b, idx] / deg[b, idx])
            selected_flat_indices.append(b * k + idx)
            selected_p_hat.append(p_val)
            p_b.append(p_val)
        if arm in ("full_k2", "e5_cyclic_2query"):
            zero_sum_max_err = max(zero_sum_max_err, abs(float(sum(x - 0.5 for x in p_b))))

    expected_max_imb = 0 if arm == "e5_cyclic_2query" else ((k - 1) % 2)
    assert max_vertex_pos_imbalance <= expected_max_imb, (
        f"Vertex position imbalance exceeded bound on {arm} K={k}: "
        f"{max_vertex_pos_imbalance} > {expected_max_imb}"
    )

    if arm in ("full_k2", "e5_cyclic_2query"):
        assert zero_sum_max_err < 1e-11, f"Zero-sum centering violated on {arm}: {zero_sum_max_err}"

    return {
        "selected_flat_indices": selected_flat_indices,
        "selected_p_hat": np.asarray(selected_p_hat, dtype=np.float64),
        "pairrm_calls": expected_calls,
        "pairrm_total_wall_s": total_wall_s,
        "pairrm_gpu_forward_s": gpu_fwd_s,
        "zero_sum_max_err": zero_sum_max_err,
        "max_vertex_pos_imbalance": int(max_vertex_pos_imbalance),
    }


def score_full_tournament_matrices(
    raw_prompts: Sequence[str],
    cand_groups: Sequence[Sequence[str]],
    *,
    judge: PairRMJudge | MockPairwiseJudge,
    rng: np.random.Generator,
    nested_ks: Sequence[int] | None = None,
    pos_asym_probe_pairs: int = 64,
) -> tuple[np.ndarray, int, float, float, dict[str, Any]]:
    """Score exact skew-symmetric `[B, K, K]` PairRM probability matrices via balanced round-robin orientation.

    When `nested_ks` forms an even halving chain (e.g. `[8, 16]`), uses a nested balanced round-robin
    tournament so BOTH the `K=8` prefix submatrix and the full `K=16` matrix have
    `max_vertex_pos_imbalance <= 1` at zero extra PairRM calls. Also probes reversed orientations on
    a small subset of edges to report `position_asymmetry_abs` directly on distinct candidate pairs.
    """
    bsz = len(raw_prompts)
    k = len(cand_groups[0])
    ks_sorted = sorted({int(x) for x in nested_ks}) if nested_ks else [k]
    is_halving_chain = (
        len(ks_sorted) >= 2
        and ks_sorted[-1] == k
        and all(ks_sorted[i] % 2 == 0 and ks_sorted[i + 1] == 2 * ks_sorted[i] for i in range(len(ks_sorted) - 1))
    )
    orientation_scheme = "nested_balanced_round_robin" if is_halving_chain else "balanced_round_robin"

    flat_p: list[str] = []
    flat_a: list[str] = []
    flat_b: list[str] = []
    edges: list[tuple[int, int, int]] = []
    max_imb_by_k: dict[int, int] = {kv: 0 for kv in ks_sorted}

    for b in range(bsz):
        if is_halving_chain:
            b_edges, _ = _nested_balanced_round_robin_on_vertices(list(range(k)), ks_sorted[:-1], rng)
        else:
            b_edges = build_balanced_round_robin_edges(k, rng)

        for kv in ks_sorted:
            sub_edges = [(u, v) for u, v in b_edges if u < kv and v < kv]
            imb_kv = compute_max_vertex_pos_imbalance(sub_edges, list(range(kv)))
            max_imb_by_k[kv] = max(max_imb_by_k[kv], imb_kv)

        for u, v in b_edges:
            flat_p.append(raw_prompts[b])
            flat_a.append(cand_groups[b][u])
            flat_b.append(cand_groups[b][v])
            edges.append((b, u, v))

    # Verify strict balanced orientation on K_max and every nested prefix K
    assert max_imb_by_k[k] <= ((k - 1) % 2), f"Diagnostic K={k} imbalance {max_imb_by_k[k]} > {(k - 1) % 2}"
    if is_halving_chain:
        for kv in ks_sorted:
            assert max_imb_by_k[kv] <= ((kv - 1) % 2), (
                f"Diagnostic nested K={kv} imbalance {max_imb_by_k[kv]} > {(kv - 1) % 2}"
            )

    probs, tot_s, gpu_s = judge.score_pairs_timed(flat_p, flat_a, flat_b)
    mats = np.full((bsz, k, k), 0.5, dtype=np.float64)
    for (b, u, v), p_uv in zip(edges, probs.tolist()):
        mats[b, u, v] = p_uv
        mats[b, v, u] = 1.0 - p_uv
    assert np.allclose(mats + np.swapaxes(mats, 1, 2), 1.0, atol=1e-12)

    # Probe reversed orientation on up to `pos_asym_probe_pairs` edges to measure raw position asymmetry
    n_probe = min(len(edges), max(0, int(pos_asym_probe_pairs)))
    pos_asym_abs = 0.0
    if n_probe > 0:
        stride = max(1, len(edges) // n_probe)
        probe_idx = list(range(0, len(edges), stride))[:n_probe]
        rev_p = [flat_p[i] for i in probe_idx]
        rev_a = [flat_b[i] for i in probe_idx]
        rev_b = [flat_a[i] for i in probe_idx]
        rev_probs, _, _ = judge.score_pairs_timed(rev_p, rev_a, rev_b)
        fwd_probs = probs[probe_idx]
        pos_asym_abs = float(np.mean(np.abs(fwd_probs + rev_probs - 1.0)))

    diag_meta = {
        "orientation_scheme": orientation_scheme,
        "max_vertex_pos_imbalance_by_K": {f"K_{kv}": int(max_imb_by_k[kv]) for kv in ks_sorted},
        "position_asymmetry_abs_probe": round(pos_asym_abs, 6),
        "position_asymmetry_probe_n_pairs": int(n_probe),
    }
    return mats, len(edges), tot_s, gpu_s, diag_meta


def run_pairwise_unit_assertions() -> dict[str, Any]:
    """$0 mathematical unit assertions verifying E5 / PR_05 query counts, zero-sum & balanced orientation."""
    judge = MockPairwiseJudge(position_bias=0.03)
    rng = np.random.default_rng(2026)
    res: dict[str, Any] = {}
    for k in (7, 8, 16):
        prompts = [f"prompt_{i}" for i in range(2)]
        groups = [[f"t{(i + 3) % 29} t{(i * 7 + j) % 29} t{(j * 5 + 3) % 29}" for j in range(k)] for i in range(2)]
        counts = {}
        max_imbs = {}
        for arm in ARMS_ALL:
            out = score_batch_with_arm(prompts, groups, arm=arm, judge=judge, rng=rng)
            counts[arm] = out["pairrm_calls"] // 2
            max_imbs[arm] = int(out["max_vertex_pos_imbalance"])
            expected = expected_pairrm_calls_per_prompt(arm, k)
            assert counts[arm] == expected
            expected_imb = 0 if arm == "e5_cyclic_2query" else ((k - 1) % 2)
            assert max_imbs[arm] == expected_imb, (
                f"Expected exact imbalance {expected_imb} for {arm} K={k}, got {max_imbs[arm]}"
            )
            if arm == "unif2_fullk_loo":
                assert len(out["selected_flat_indices"]) == 2 * 2
            else:
                assert len(out["selected_flat_indices"]) == 2 * k
        # Verify unordered edge uniqueness on balanced round-robin
        rr_edges = build_balanced_round_robin_edges(k, rng)
        unordered = {tuple(sorted(e)) for e in rr_edges}
        assert len(unordered) == k * (k - 1) // 2 and all(u != v for u, v in rr_edges)
        assert counts["full_k2"] == k * (k - 1) // 2
        assert counts["unif2_fullk_loo"] == 2 * k - 3
        assert counts["e5_cyclic_2query"] == k
        res[f"K_{k}"] = {
            "calls_per_prompt": counts,
            "max_vertex_pos_imbalance": max_imbs,
            "cyclic_speedup_exact": round(counts["full_k2"] / float(counts["e5_cyclic_2query"]), 4),
            "unif2_speedup_exact": round(counts["full_k2"] / float(counts["unif2_fullk_loo"]), 4),
        }
    return res


# =============================================================================
# 5. UltraFeedback Dataset Loader & Prompt Formatting
# =============================================================================


def format_qwen_prompt(tokenizer: Any, raw_prompt: str) -> str:
    if tokenizer is not None and hasattr(tokenizer, "apply_chat_template") and getattr(tokenizer, "chat_template", None):
        msgs = [{"role": "user", "content": raw_prompt}]
        try:
            return str(tokenizer.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True))
        except Exception:
            pass
    return f"User: {raw_prompt}\nAssistant:"


def load_ultrafeedback_prompts(
    tokenizer: Any,
    *,
    n_train: int,
    n_eval: int,
    prompt_max_chars: int = 600,
    seed: int = 42,
    is_smoke: bool = False,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], str]:
    """Load concise deterministic prompts from `HuggingFaceH4/ultrafeedback_binarized`."""
    if is_smoke:
        tr = [
            {
                "id": f"smoke_tr_{i}",
                "raw_prompt": f"Smoke instruction #{i}: explain topic {(i * 7) % 13} clearly and concisely.",
                "chat_prompt": f"smoke_tr_{i}",
            }
            for i in range(n_train)
        ]
        ev = [
            {
                "id": f"smoke_ev_{i}",
                "raw_prompt": f"Smoke eval prompt #{i}: summarize concept {(i * 5 + 1) % 11} with examples.",
                "chat_prompt": f"smoke_ev_{i}",
            }
            for i in range(n_eval)
        ]
        return tr, ev, "synthetic_smoke"

    from datasets import load_dataset

    rng = random.Random(seed)

    def _collect(split_name: str, need: int, seen: set[str]) -> list[dict[str, Any]]:
        ds = load_dataset("HuggingFaceH4/ultrafeedback_binarized", split=split_name)
        pool: list[dict[str, Any]] = []
        for idx, row in enumerate(ds):
            raw = str(row.get("prompt", "")).strip()
            if not raw or len(raw) < 20 or len(raw) > prompt_max_chars:
                continue
            if raw in seen:
                continue
            seen.add(raw)
            pool.append(
                {
                    "id": f"uf_{split_name}_{idx}",
                    "raw_prompt": raw,
                    "prompt_chars": len(raw),
                }
            )
        rng.shuffle(pool)
        assert len(pool) >= need, f"Split {split_name} had only {len(pool)} concise prompts (need {need})"
        chosen = pool[:need]
        for rec in chosen:
            rec["chat_prompt"] = format_qwen_prompt(tokenizer, rec["raw_prompt"])
        return chosen

    seen_prompts: set[str] = set()
    ev_recs = _collect("test_prefs", n_eval, seen_prompts)
    tr_recs = _collect("train_prefs", n_train, seen_prompts)
    return tr_recs, ev_recs, "HuggingFaceH4/ultrafeedback_binarized(train_prefs,test_prefs)"


# =============================================================================
# 6. Rollout Generation (Left-Pad ONLY in generate(), Immediate Right-Pad Repack)
# =============================================================================


def generate_and_repack_rollouts(
    model: nn.Module,
    tokenizer: Any,
    batch_recs: Sequence[dict[str, Any]],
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
) -> dict[str, Any]:
    model.eval()
    torch.manual_seed(step_seed)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(step_seed)

    bsz = len(batch_recs)
    if is_smoke:
        raw_prompt_seqs: list[torch.Tensor] = []
        for rec in batch_recs:
            # Deterministic prompt tokens derived strictly from prompt id so eval/train prompts are reproducible
            h = sum((idx + 1) * ord(ch) for idx, ch in enumerate(rec["id"]))
            rng_p = torch.Generator(device="cpu").manual_seed(h + 1337)
            pl = 6 + (h % 4)
            raw_prompt_seqs.append(torch.randint(3, 30, (pl,), generator=rng_p, dtype=torch.long))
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
        enc = tokenizer([r["chat_prompt"] for r in batch_recs], return_tensors="pt", padding=True).to(device)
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
            rlen = int(eos_hits[0].item()) + 1
        else:
            non_pad = int((rt != pad_id).sum().item())
            rlen = max(1, non_pad)
        rlen = max(1, min(rlen, max(1, seq_len - p_len)))
        c_toks = rt[:rlen]

        prompt_seqs.append(p_toks)
        comp_seqs.append(c_toks)
        lengths.append(int(rlen))
        if is_smoke:
            texts.append(" ".join(f"t{int(x)}" for x in c_toks.tolist()))
        else:
            texts.append(tokenizer.decode(c_toks, skip_special_tokens=True).strip())

    repacked = repack_right_padded(prompt_seqs, comp_seqs, pad_id=pad_id, device=device)
    repacked["lengths"] = lengths
    repacked["texts"] = texts
    repacked["prompt_seqs"] = prompt_seqs
    repacked["comp_seqs"] = comp_seqs
    return repacked


# =============================================================================
# 7. Held-Out Symmetric PairRM Evaluation vs Frozen SFT Reference (`pi_ref`)
# =============================================================================


def generate_greedy_responses_batched(
    model: nn.Module,
    tokenizer: Any,
    eval_recs: Sequence[dict[str, Any]],
    *,
    max_new_tokens: int,
    pad_id: int,
    eos_ids: list[int],
    device: torch.device,
    is_smoke: bool,
    eval_batch_size: int,
    eval_seed: int,
) -> dict[str, Any]:
    all_texts: list[str] = []
    all_lengths: list[int] = []
    all_prompt_seqs: list[torch.Tensor] = []
    all_comp_seqs: list[torch.Tensor] = []

    for i0 in range(0, len(eval_recs), eval_batch_size):
        chunk = eval_recs[i0 : i0 + eval_batch_size]
        roll = generate_and_repack_rollouts(
            model,
            tokenizer,
            chunk,
            group_size=1,
            max_new_tokens=max_new_tokens,
            temperature=0.0,
            top_p=1.0,
            pad_id=pad_id,
            eos_ids=eos_ids,
            device=device,
            is_smoke=is_smoke,
            step_seed=eval_seed + i0,
        )
        all_texts.extend(roll["texts"])
        all_lengths.extend(roll["lengths"])
        all_prompt_seqs.extend([t.cpu() for t in roll["prompt_seqs"]])
        all_comp_seqs.extend([t.cpu() for t in roll["comp_seqs"]])

    return {
        "texts": all_texts,
        "lengths": all_lengths,
        "prompt_seqs": all_prompt_seqs,
        "comp_seqs": all_comp_seqs,
    }


def evaluate_policy_vs_ref_symmetric(
    model: nn.Module,
    ref_model: nn.Module,
    tokenizer: Any,
    eval_recs: Sequence[dict[str, Any]],
    ref_eval_texts: Sequence[str],
    *,
    judge: PairRMJudge | MockPairwiseJudge,
    max_new_tokens: int,
    pad_id: int,
    eos_ids: list[int],
    device: torch.device,
    is_smoke: bool,
    eval_batch_size: int,
    eval_seed: int,
    kl_mb_size: int = 8,
) -> dict[str, Any]:
    """Deterministic greedy eval scored symmetrically: 0.5 * (P(pol > ref) + (1 - P(ref > pol)))."""
    t0 = time.perf_counter()
    pol_gen = generate_greedy_responses_batched(
        model,
        tokenizer,
        eval_recs,
        max_new_tokens=max_new_tokens,
        pad_id=pad_id,
        eos_ids=eos_ids,
        device=device,
        is_smoke=is_smoke,
        eval_batch_size=eval_batch_size,
        eval_seed=eval_seed,
    )
    pol_texts = pol_gen["texts"]
    raw_prompts = [r["raw_prompt"] for r in eval_recs]

    # Symmetric PairRM scoring eliminates position bias completely
    p_pol_first, tot_fwd_s, gpu_fwd_s = judge.score_pairs_timed(raw_prompts, pol_texts, ref_eval_texts)
    p_ref_first, tot_rev_s, gpu_rev_s = judge.score_pairs_timed(raw_prompts, ref_eval_texts, pol_texts)
    p_sym = 0.5 * (p_pol_first + (1.0 - p_ref_first))
    pos_asym = np.abs(p_pol_first + p_ref_first - 1.0)

    # Exact Schulman k3 KL(pi_t || pi_ref) on held-out greedy completions
    kl_sum = 0.0
    tok_sum = 0.0
    for i0 in range(0, len(eval_recs), kl_mb_size):
        i1 = min(len(eval_recs), i0 + kl_mb_size)
        pack = repack_right_padded(
            pol_gen["prompt_seqs"][i0:i1],
            pol_gen["comp_seqs"][i0:i1],
            pad_id=pad_id,
            device=device,
        )
        lp = compute_batched_logprobs_nodiff(
            model, pack["packed_ids"], pack["packed_attn"], position_ids=pack["position_ids"], mb_size=kl_mb_size
        )
        ref_lp = compute_batched_logprobs_nodiff(
            ref_model, pack["packed_ids"], pack["packed_attn"], position_ids=pack["position_ids"], mb_size=kl_mb_size
        )
        kl_tok = schulman_k3_kl(lp, ref_lp, pack["rmask"])
        kl_sum += float(kl_tok.sum().item())
        tok_sum += float(pack["rmask"].sum().item())

    eval_kl = kl_sum / max(1.0, tok_sum)
    eval_wall_s = time.perf_counter() - t0
    return {
        "n_eval": len(eval_recs),
        "mean_sym_win_prob": round(float(np.mean(p_sym)), 6),
        "win_rate_gt_05": round(float(np.mean(p_sym > 0.5)), 6),
        "tie_rate_eq_05": round(float(np.mean(np.abs(p_sym - 0.5) < 1e-6)), 6),
        "mean_raw_pol_first": round(float(np.mean(p_pol_first)), 6),
        "mean_raw_one_minus_ref_first": round(float(np.mean(1.0 - p_ref_first)), 6),
        "position_asymmetry_abs": round(float(np.mean(pos_asym)), 6),
        "eval_kl_to_ref": round(float(eval_kl), 6),
        "eval_mean_response_len": round(float(np.mean(pol_gen["lengths"])), 2),
        "eval_pairrm_total_s": round(float(tot_fwd_s + tot_rev_s), 4),
        "eval_pairrm_gpu_s": round(float(gpu_fwd_s + gpu_rev_s), 4),
        "eval_wall_s": round(float(eval_wall_s), 2),
    }


# =============================================================================
# 8. Frozen 32-Prompt x K={8,16} Unbiasedness & Gradient-Variance Diagnostic
# =============================================================================


def _select_probe_parameters(model: nn.Module) -> tuple[list[nn.Parameter], str]:
    """Select exact trainable last-block parameters for memory-bounded per-response Jacobian Gram matrices."""
    # On Qwen2.5-1.5B, `model.layers[-1].self_attn.{q,k,v,o}_proj` + `mlp.down_proj` (~19.3M params)
    # gives an exact high-dimensional last-layer score Jacobian without materializing 1.5B x K vectors.
    layers = None
    if hasattr(model, "model") and hasattr(model.model, "layers"):
        layers = model.model.layers
    elif hasattr(model, "layers"):
        layers = model.layers

    if layers is not None and len(layers) > 0:
        last_layer = layers[-1]
        chosen: list[nn.Parameter] = []
        chosen_names: list[str] = []
        for name, p in last_layer.named_parameters():
            if any(tok in name for tok in ("q_proj", "k_proj", "v_proj", "o_proj", "down_proj")):
                chosen.append(p)
                chosen_names.append(name)
        if chosen:
            n_el = sum(int(p.numel()) for p in chosen)
            return chosen, f"last_layer({','.join(chosen_names)};{n_el}_params)"

    # Fallback: all parameters (tiny smoke model)
    params = list(model.parameters())
    n_el = sum(int(p.numel()) for p in params)
    return params, f"all_params({n_el}_params)"


def _compute_prompt_score_jacobian(
    model: nn.Module,
    probe_params: list[nn.Parameter],
    prompt_seqs: Sequence[torch.Tensor],
    comp_seqs: Sequence[torch.Tensor],
    *,
    pad_id: int,
    device: torch.device,
) -> np.ndarray:
    """Compute exact per-response score vectors `s_i = grad_{probe} log pi(y_i | x)` as float32 `(K, D)`."""
    k = len(prompt_seqs)
    saved_req = [p.requires_grad for p in model.parameters()]
    probe_set = {id(p) for p in probe_params}
    for p in model.parameters():
        p.requires_grad_(id(p) in probe_set)

    model.eval()
    rows_np: list[np.ndarray] = []
    try:
        for i in range(k):
            pack = repack_right_padded([prompt_seqs[i]], [comp_seqs[i]], pad_id=pad_id, device=device)
            lp = forward_right_padded_logprobs(
                model, pack["packed_ids"], pack["packed_attn"], position_ids=pack["position_ids"]
            )
            seq_lp = masked_select_zero(pack["rmask"], lp).sum()
            grads = torch.autograd.grad(seq_lp, probe_params, retain_graph=False, allow_unused=False)
            flat = torch.cat([g.detach().float().reshape(-1) for g in grads], dim=0)
            rows_np.append(flat.cpu().numpy())
    finally:
        for p, flag in zip(model.parameters(), saved_req):
            p.requires_grad_(flag)

    return np.stack(rows_np, axis=0)  # (K, D_probe) float32


def _sample_estimator_weights_from_matrix(
    P_mat: np.ndarray,
    estimator: str,
    n_draws: int,
    rng: np.random.Generator,
) -> tuple[np.ndarray, np.ndarray]:
    """Draw `n_draws` randomized SPPO loss weight vectors `(M, K)` & win-rate estimates `(M, K)` from `P_mat`.

    At `pi_theta = pi_ref`, SPPO gradient for prompt `p` is proportional to:
      `g_p = sum_{i=0}^{K-1} W[m, i] * grad log pi(y_i | x)`
    where:
      - `full_k2`: `W[m, i] = (p_exact[i] - 0.5) / K`
      - `e5_cyclic_2query`: `W[m, i] = (p_cyc[m, i] - 0.5) / K`
      - `e5_indep_2query`: `W[m, i] = (p_indep[m, i] - 0.5) / K`
      - `unif2_fullk_loo`: `W[m, a] = (p_exact[a] - 0.5) / 2`, `W[m, b] = (p_exact[b] - 0.5) / 2`, else `0`
    """
    k = P_mat.shape[0]
    p_exact = (P_mat.sum(axis=1) - 0.5) / float(k - 1)

    if estimator == "e5_cyclic_2query":
        perms = np.argsort(rng.random((n_draws, k)), axis=1)
        u = perms
        v = np.roll(perms, -1, axis=1)
        w_edge = P_mat[u, v]
        p_hat = np.zeros((n_draws, k), dtype=np.float64)
        rows = np.repeat(np.arange(n_draws), k)
        np.add.at(p_hat, (rows, u.ravel()), w_edge.ravel())
        np.add.at(p_hat, (rows, v.ravel()), (1.0 - w_edge).ravel())
        p_hat *= 0.5
        weights = (p_hat - 0.5) / float(k)
        return p_hat, weights

    if estimator == "e5_indep_2query":
        offsets = rng.integers(1, k, size=(n_draws, k))
        opp = (np.arange(k)[None, :] + offsets) % k
        p_hat = P_mat[np.arange(k)[None, :], opp]
        weights = (p_hat - 0.5) / float(k)
        return p_hat, weights

    if estimator == "unif2_fullk_loo":
        idx0 = rng.integers(0, k, size=n_draws)
        idx1 = (idx0 + rng.integers(1, k, size=n_draws)) % k
        weights = np.zeros((n_draws, k), dtype=np.float64)
        rows = np.arange(n_draws)
        weights[rows, idx0] = (p_exact[idx0] - 0.5) / 2.0
        weights[rows, idx1] = (p_exact[idx1] - 0.5) / 2.0
        # Exact LOO win-rate on the 2 queried indices (broadcast full exact for reference)
        p_hat = np.broadcast_to(p_exact[None, :], (n_draws, k)).copy()
        return p_hat, weights

    raise ValueError(f"Unknown diagnostic estimator: {estimator}")


def run_frozen_unbiasedness_and_variance_diagnostic(
    model: nn.Module,
    ref_model: nn.Module,
    tokenizer: Any,
    diag_recs: Sequence[dict[str, Any]],
    *,
    ks: Sequence[int],
    judge: PairRMJudge | MockPairwiseJudge,
    max_new_tokens: int,
    temperature: float,
    top_p: float,
    pad_id: int,
    eos_ids: list[int],
    device: torch.device,
    is_smoke: bool,
    seed: int,
    n_perms: int = 100,
    n_perms_hi: int = 1000,
) -> dict[str, Any]:
    """Frozen `N_diag` prompts x `K in {8, 16}` PairRM-score unbiasedness & real-LLM gradient variance diagnostic."""
    t0 = time.perf_counter()
    restore_model_from_ref(model, ref_model)
    k_max = max(ks)
    n_prompts = len(diag_recs)
    rng = np.random.default_rng(seed + 77777)

    # 1. Generate `k_max` responses per prompt ONCE (sub-slice first K responses for K < k_max)
    cand_groups: list[list[str]] = []
    prompt_seq_groups: list[list[torch.Tensor]] = []
    comp_seq_groups: list[list[torch.Tensor]] = []
    gen_chunk = 2 if is_smoke else 4
    for p0 in range(0, n_prompts, gen_chunk):
        chunk = diag_recs[p0 : p0 + gen_chunk]
        roll = generate_and_repack_rollouts(
            model,
            tokenizer,
            chunk,
            group_size=k_max,
            max_new_tokens=max_new_tokens,
            temperature=temperature,
            top_p=top_p,
            pad_id=pad_id,
            eos_ids=eos_ids,
            device=device,
            is_smoke=is_smoke,
            step_seed=seed + 50000 + p0,
        )
        for bi in range(len(chunk)):
            s0, s1 = bi * k_max, (bi + 1) * k_max
            cand_groups.append(roll["texts"][s0:s1])
            prompt_seq_groups.append([t.cpu() for t in roll["prompt_seqs"][s0:s1]])
            comp_seq_groups.append([t.cpu() for t in roll["comp_seqs"][s0:s1]])

    raw_prompts = [r["raw_prompt"] for r in diag_recs]

    # 2. Score full K_max x K_max PairRM matrices ONCE via balanced round-robin orientation
    P_full_max, n_pairrm_calls, pairrm_tot_s, pairrm_gpu_s, diag_orient_meta = score_full_tournament_matrices(
        raw_prompts, cand_groups, judge=judge, rng=rng, nested_ks=ks
    )

    # 3. Compute exact per-response score Jacobians S_p (K_max, D_probe) and Gram matrices G_p (K_max, K_max)
    probe_params, probe_desc = _select_probe_parameters(model)
    d_probe = sum(int(p.numel()) for p in probe_params)
    grams_max: list[np.ndarray] = []
    # Also compute running prompt-level full & cyclic mean gradient vectors per K in a single pass over prompts!
    est_names = ("e5_cyclic_2query", "unif2_fullk_loo", "e5_indep_2query")

    # Pre-sample draws for every K and both (n_perms, n_perms_hi) so we only compute S_p ONCE per prompt!
    per_k_state: dict[int, dict[str, Any]] = {}
    for k in ks:
        per_k_state[k] = {
            "sum_g_full": np.zeros(d_probe, dtype=np.float64),
            "sum_norm_sq_full": 0.0,
            "draws": {},
        }
        for label, m_draws in (("perms_primary", n_perms), ("perms_high_prec", n_perms_hi)):
            per_k_state[k]["draws"][label] = {
                "n_draws": m_draws,
                "sum_g_est": {e: np.zeros(d_probe, dtype=np.float64) for e in est_names},
                "cond_vars": {e: [] for e in est_names},
                "mse_to_full": {e: [] for e in est_names},
                "row_signed_errs": {e: [] for e in est_names},
                "row_abs_errs": {e: [] for e in est_names},
                "row_cond_vars": {e: [] for e in est_names},
                "zero_sum_max_err": 0.0,
            }

    for p_idx in range(n_prompts):
        S_max = _compute_prompt_score_jacobian(
            model,
            probe_params,
            prompt_seq_groups[p_idx],
            comp_seq_groups[p_idx],
            pad_id=pad_id,
            device=device,
        )  # (K_max, D_probe) float32
        S_max64 = S_max.astype(np.float64, copy=False)
        G_max = S_max64 @ S_max64.T  # (K_max, K_max) float64
        grams_max.append(G_max)

        for k in ks:
            st = per_k_state[k]
            P_k = P_full_max[p_idx, :k, :k]
            S_k = S_max64[:k, :]
            G_k = G_max[:k, :k]
            p_exact = (P_k.sum(axis=1) - 0.5) / float(k - 1)
            w_full = (p_exact - 0.5) / float(k)

            st["sum_g_full"] += w_full @ S_k
            st["sum_norm_sq_full"] += float(w_full @ G_k @ w_full)

            for label in ("perms_primary", "perms_high_prec"):
                dst = st["draws"][label]
                m_draws = int(dst["n_draws"])
                for e in est_names:
                    p_hat, W_est = _sample_estimator_weights_from_matrix(P_k, e, m_draws, rng)
                    if e == "e5_cyclic_2query":
                        zs = float(np.max(np.abs(np.sum(p_hat - 0.5, axis=1))))
                        dst["zero_sum_max_err"] = max(dst["zero_sum_max_err"], zs)
                    p_bar = p_hat.mean(axis=0)
                    err_vec = p_bar - p_exact
                    dst["row_signed_errs"][e].extend(err_vec.tolist())
                    dst["row_abs_errs"][e].extend(np.abs(err_vec).tolist())
                    dst["row_cond_vars"][e].append(float(np.mean(np.var(p_hat, axis=0, ddof=1))))

                    w_bar = W_est.mean(axis=0)
                    dst["sum_g_est"][e] += w_bar @ S_k
                    dW = W_est - w_bar[None, :]
                    cond_var_p = float(np.einsum("mi,ij,mj->", dW, G_k, dW) / max(1, m_draws - 1))
                    dW_mse = W_est - w_full[None, :]
                    mse_p = float(np.einsum("mi,ij,mj->", dW_mse, G_k, dW_mse) / max(1, m_draws))
                    dst["cond_vars"][e].append(cond_var_p)
                    dst["mse_to_full"][e].append(mse_p)

        del S_max, S_max64

    report_by_k: dict[str, Any] = {}
    for k in ks:
        st = per_k_state[k]
        g_bar_full = st["sum_g_full"] / float(n_prompts)
        g_bar_full_norm = float(np.linalg.norm(g_bar_full))
        var_between_full = max(
            1e-30,
            (st["sum_norm_sq_full"] - n_prompts * (g_bar_full_norm ** 2)) / float(max(1, n_prompts - 1)),
        )
        mean_full_norm_sq = st["sum_norm_sq_full"] / float(n_prompts)

        k_out: dict[str, Any] = {
            "K": k,
            "n_prompts": n_prompts,
            "full_k2_calls_per_prompt": k * (k - 1) // 2,
            "unif2_calls_per_prompt": 2 * k - 3,
            "e5_cyclic_calls_per_prompt": k,
            "var_between_prompts_full_k2": round(var_between_full, 6),
            "mean_prompt_grad_norm_sq_full_k2": round(mean_full_norm_sq, 6),
            "theo_cond_var_ratio_cyclic_over_indep": round((k - 3) / (2.0 * (k - 2)), 6),
        }

        for label in ("perms_primary", "perms_high_prec"):
            dst = st["draws"][label]
            m_draws = int(dst["n_draws"])
            est_summary: dict[str, Any] = {}
            for e in est_names:
                g_bar_e = dst["sum_g_est"][e] / float(n_prompts)
                g_bar_e_norm = float(np.linalg.norm(g_bar_e))
                grad_bias_rel = float(np.linalg.norm(g_bar_e - g_bar_full) / max(g_bar_full_norm, 1e-12))
                grad_cos = float(np.dot(g_bar_e, g_bar_full) / max(g_bar_e_norm * g_bar_full_norm, 1e-12))
                mean_cond_var = float(np.mean(dst["cond_vars"][e]))
                total_var = var_between_full + mean_cond_var
                grad_var_ratio = total_var / var_between_full
                cond_over_signal = mean_cond_var / max(mean_full_norm_sq, 1e-30)

                signed_mean_err = float(np.mean(dst["row_signed_errs"][e]))
                mean_abs_err = float(np.mean(dst["row_abs_errs"][e]))
                max_abs_err = float(np.max(dst["row_abs_errs"][e]))
                mean_row_cond_var = float(np.mean(dst["row_cond_vars"][e]))

                est_summary[e] = {
                    "winrate_signed_mean_err": round(signed_mean_err, 8),
                    "winrate_mean_abs_err": round(mean_abs_err, 6),
                    "winrate_max_abs_err": round(max_abs_err, 6),
                    "winrate_mean_cond_var": round(mean_row_cond_var, 6),
                    "grad_bias_rel_l2": round(grad_bias_rel, 6),
                    "grad_cos_vs_full": round(grad_cos, 6),
                    "grad_cond_var": round(mean_cond_var, 6),
                    "grad_total_var": round(total_var, 6),
                    "grad_total_var_ratio_vs_full": round(grad_var_ratio, 4),
                    "grad_cond_var_over_signal": round(cond_over_signal, 4),
                }

            cyc_rv = est_summary["e5_cyclic_2query"]["winrate_mean_cond_var"]
            ind_rv = est_summary["e5_indep_2query"]["winrate_mean_cond_var"]
            emp_ratio = cyc_rv / max(ind_rv, 1e-12)
            k_out[label] = {
                "n_permutations": m_draws,
                "e5_cyclic_zero_sum_max_err": round(float(dst["zero_sum_max_err"]), 14),
                "emp_winrate_cond_var_ratio_cyclic_over_indep": round(emp_ratio, 6),
                "estimators": est_summary,
            }

        # Strict unbiasedness & variance assertions
        cyc_p = k_out["perms_primary"]["estimators"]["e5_cyclic_2query"]
        cyc_hi = k_out["perms_high_prec"]["estimators"]["e5_cyclic_2query"]
        assert abs(cyc_p["winrate_signed_mean_err"]) < 1e-12, f"Cyclic signed mean err non-zero: {cyc_p}"
        assert k_out["perms_primary"]["e5_cyclic_zero_sum_max_err"] < 1e-11
        assert cyc_hi["winrate_mean_abs_err"] < 1e-2, (
            f"Cyclic high-prec winrate mean abs err >= 1e-2 at K={k}: {cyc_hi['winrate_mean_abs_err']}"
        )
        theo_r = k_out["theo_cond_var_ratio_cyclic_over_indep"]
        emp_r_hi = k_out["perms_high_prec"]["emp_winrate_cond_var_ratio_cyclic_over_indep"]
        assert abs(emp_r_hi - theo_r) < 0.04, (
            f"Empirical cyclic/indep winrate cond-var ratio mismatch at K={k}: {emp_r_hi} vs {theo_r}"
        )
        report_by_k[f"K_{k}"] = k_out

    return {
        "n_prompts": n_prompts,
        "k_max_generated": k_max,
        "pairrm_calls_for_full_matrix": n_pairrm_calls,
        "pairrm_total_wall_s": round(pairrm_tot_s, 3),
        "pairrm_gpu_forward_s": round(pairrm_gpu_s, 3),
        "orientation_scheme": diag_orient_meta["orientation_scheme"],
        "max_vertex_pos_imbalance_by_K": diag_orient_meta["max_vertex_pos_imbalance_by_K"],
        "position_asymmetry_abs_probe": diag_orient_meta["position_asymmetry_abs_probe"],
        "position_asymmetry_probe_n_pairs": diag_orient_meta["position_asymmetry_probe_n_pairs"],
        "probe_parameters": probe_desc,
        "by_K": report_by_k,
        "runtime_seconds": round(time.perf_counter() - t0, 2),
        "assertions_passed": True,
    }


# =============================================================================
# 9. Exact SPPO Training Step & Schedule Helpers
# =============================================================================


def build_eval_schedule(k: int, arm: str, base_steps: int, total_steps: int) -> list[int]:
    """Build sorted eval steps (> 0) covering mid, equal-step, extended 2x, and matched PairRM-call milestones."""
    pts: set[int] = {max(1, base_steps // 2), base_steps, total_steps}
    if base_steps >= 8:
        calls_full = expected_pairrm_calls_per_prompt("full_k2", k)
        calls_unif2 = expected_pairrm_calls_per_prompt("unif2_fullk_loo", k)
        calls_e5 = expected_pairrm_calls_per_prompt("e5_cyclic_2query", k)
        if arm == "full_k2":
            # Step matching e5's base_steps call count & step matching unif2's base_steps call count
            s_match_e5 = max(1, min(base_steps, round(base_steps * calls_e5 / float(calls_full))))
            s_match_unif2 = max(1, min(base_steps, round(base_steps * calls_unif2 / float(calls_full))))
            pts.add(s_match_e5)
            pts.add(s_match_unif2)
        elif arm == "unif2_fullk_loo":
            s_match_e5 = max(1, min(base_steps, round(base_steps * calls_e5 / float(calls_unif2))))
            pts.add(s_match_e5)
        elif arm == "e5_cyclic_2query" and total_steps > base_steps:
            # Step matching full_k2's mid-horizon calls (if within total_steps)
            s_match_full_mid = round((base_steps // 2) * calls_full / float(calls_e5))
            if 1 <= s_match_full_mid <= total_steps:
                pts.add(s_match_full_mid)
    return sorted(s for s in pts if 1 <= s <= total_steps)


def sppo_train_step(
    model: nn.Module,
    ref_model: nn.Module,
    opt: FP32MasterAdamW,
    roll: dict[str, Any],
    *,
    selected_flat_indices: Sequence[int],
    selected_p_hat: np.ndarray,
    beta_sppo: float,
    max_grad_norm: float,
    train_microbatch_size: int,
    device: torch.device,
) -> dict[str, Any]:
    """Execute one exact SPPO step on selected right-padded responses with micro-batch accumulation.

    Exact upstream `uclaml/SPPO` parameterization:
      L(theta) = (1 / |S|) * sum_{i in S} (beta_sppo * log(pi_theta(y_i | x_i) / pi_ref(y_i | x_i)) - (p_hat_i - 0.5))^2
    """
    sel_idx_t = torch.tensor(list(selected_flat_indices), dtype=torch.long, device=device)
    n_sel = int(sel_idx_t.numel())
    assert n_sel > 0 and n_sel == int(selected_p_hat.shape[0])

    sel_ids = roll["packed_ids"][sel_idx_t]
    sel_attn = roll["packed_attn"][sel_idx_t]
    sel_pos = roll["position_ids"][sel_idx_t]
    sel_rmask = roll["rmask"][sel_idx_t]
    sel_p_t = torch.tensor(selected_p_hat, dtype=torch.float32, device=device)

    # Frozen pi_ref per-token log-probabilities on the selected sequences
    sel_ref_lp_tok = compute_batched_logprobs_nodiff(
        ref_model, sel_ids, sel_attn, position_ids=sel_pos, mb_size=max(1, train_microbatch_size)
    )

    model.train()
    opt.zero_grad(set_to_none=True)

    loss_accum = 0.0
    kl_sum = 0.0
    tok_sum = 0.0
    logratio_abs_sum = 0.0
    beta_logratio_abs_sum = 0.0
    target_abs_sum = 0.0
    beta_val = float(beta_sppo)
    mb = max(1, int(train_microbatch_size))

    for m0 in range(0, n_sel, mb):
        m1 = min(n_sel, m0 + mb)
        lp_mb = forward_right_padded_logprobs(
            model, sel_ids[m0:m1], sel_attn[m0:m1], position_ids=sel_pos[m0:m1]
        )
        rm_mb = sel_rmask[m0:m1]
        ref_lp_mb = sel_ref_lp_tok[m0:m1]

        seq_lp = masked_select_zero(rm_mb, lp_mb).sum(dim=1)
        seq_ref_lp = masked_select_zero(rm_mb, ref_lp_mb).sum(dim=1)
        log_ratio = seq_lp - seq_ref_lp
        beta_log_ratio = beta_val * log_ratio
        target = sel_p_t[m0:m1] - 0.5
        mb_sq_err = (beta_log_ratio - target) ** 2
        mb_loss = mb_sq_err.sum() / float(n_sel)
        mb_loss.backward()

        loss_accum += float(mb_loss.detach().item())
        logratio_abs_sum += float(log_ratio.detach().abs().sum().item())
        beta_logratio_abs_sum += float(beta_log_ratio.detach().abs().sum().item())
        target_abs_sum += float(target.detach().abs().sum().item())
        with torch.no_grad():
            kl_tok = schulman_k3_kl(lp_mb.detach(), ref_lp_mb, rm_mb)
            kl_sum += float(kl_tok.sum().item())
            tok_sum += float(rm_mb.sum().item())

    grad_norm = float(torch.nn.utils.clip_grad_norm_(model.parameters(), max_grad_norm).item())
    grad_clipped = bool(math.isfinite(grad_norm) and grad_norm > float(max_grad_norm))
    is_finite = math.isfinite(loss_accum) and math.isfinite(grad_norm)
    if is_finite:
        opt.step()
        is_finite = check_model_finite(model)
    else:
        opt.zero_grad(set_to_none=True)

    return {
        "sppo_loss": round(loss_accum, 6),
        "grad_norm": round(grad_norm, 5) if math.isfinite(grad_norm) else float("nan"),
        "grad_clipped": grad_clipped,
        "kl_to_ref": round(kl_sum / max(1.0, tok_sum), 6),
        "mean_abs_seq_logratio": round(logratio_abs_sum / float(n_sel), 6),
        "mean_abs_beta_logratio": round(beta_logratio_abs_sum / float(n_sel), 6),
        "mean_abs_target": round(target_abs_sum / float(n_sel), 6),
        "n_updated_responses": n_sel,
        "step_finite": bool(is_finite),
    }


def _find_closest_eval(traj: Sequence[dict[str, Any]], *, key: str, target: float) -> dict[str, Any]:
    return min(traj, key=lambda rec: abs(float(rec[key]) - float(target)))


def build_k_comparisons(scale_rec: dict[str, Any], k: int, base_steps: int) -> dict[str, Any]:
    arms = scale_rec["arms"]
    out: dict[str, Any] = {"K": k, "base_steps": base_steps}

    # 1. Equal-step comparison at step = base_steps
    eq_step: dict[str, Any] = {}
    for arm_name, a_rec in arms.items():
        ev_eq = _find_closest_eval(a_rec["eval_trajectory"], key="step", target=base_steps)
        a_sum = a_rec.get("summary", {})
        eq_step[arm_name] = {
            "step": ev_eq["step"],
            "mean_sym_win_prob": ev_eq["mean_sym_win_prob"],
            "win_rate_gt_05": ev_eq["win_rate_gt_05"],
            "eval_kl_to_ref": ev_eq["eval_kl_to_ref"],
            "eval_mean_response_len": ev_eq["eval_mean_response_len"],
            "pairrm_calls_cum": ev_eq["pairrm_calls_cum"],
            "pairrm_gpu_forward_s_cum": ev_eq["pairrm_gpu_forward_s_cum"],
            "pairrm_total_wall_s_cum": ev_eq["pairrm_total_wall_s_cum"],
            "pairrm_fraction_of_step_time": a_sum.get("pairrm_fraction_of_step_time"),
            "grad_clip_frac": a_sum.get("grad_clip_frac"),
            "grad_norm_max": a_sum.get("grad_norm_max"),
            "max_vertex_pos_imbalance": a_sum.get("max_vertex_pos_imbalance"),
            "nan_steps": a_rec["nan_steps"],
        }
    if "full_k2" in eq_step and "e5_cyclic_2query" in eq_step:
        fk = eq_step["full_k2"]
        e5 = eq_step["e5_cyclic_2query"]
        eq_step["e5_vs_full_k2"] = {
            "delta_sym_win_prob": round(e5["mean_sym_win_prob"] - fk["mean_sym_win_prob"], 6),
            "delta_win_rate_gt_05": round(e5["win_rate_gt_05"] - fk["win_rate_gt_05"], 6),
            "pairrm_calls_speedup": round(fk["pairrm_calls_cum"] / max(1.0, float(e5["pairrm_calls_cum"])), 4),
            "pairrm_gpu_time_speedup": round(
                fk["pairrm_gpu_forward_s_cum"] / max(1e-9, float(e5["pairrm_gpu_forward_s_cum"])), 4
            ),
            "pairrm_total_wall_speedup": round(
                fk["pairrm_total_wall_s_cum"] / max(1e-9, float(e5["pairrm_total_wall_s_cum"])), 4
            ),
        }
    out["equal_step"] = eq_step

    # 2. Matched judge-call-budget comparison (explicitly NOT matched rollout compute!)
    if "e5_cyclic_2query" in arms:
        e5_rec = arms["e5_cyclic_2query"]
        e5_traj = e5_rec["eval_trajectory"]
        e5_eq = _find_closest_eval(e5_traj, key="step", target=base_steps)
        e5_final = e5_traj[-1]
        matched: dict[str, Any] = {
            "comparison_basis": "matched_judge_call_budget_not_matched_rollout_compute",
            "disclosure_note": (
                "Compares arms at matched PairRM judge-call counts (NOT matched rollout/generation compute). "
                "See `pairrm_fraction_of_step_time` for the empirical fraction of training step wall time spent in PairRM."
            ),
        }
        for label, budget_calls in (
            ("at_e5_1x_budget", e5_eq["pairrm_calls_cum"]),
            ("at_e5_2x_budget", e5_final["pairrm_calls_cum"]),
        ):
            row: dict[str, Any] = {"target_pairrm_calls": budget_calls}
            for arm_name, a_rec in arms.items():
                ev_m = _find_closest_eval(a_rec["eval_trajectory"], key="pairrm_calls_cum", target=budget_calls)
                row[arm_name] = {
                    "step": ev_m["step"],
                    "pairrm_calls_cum": ev_m["pairrm_calls_cum"],
                    "mean_sym_win_prob": ev_m["mean_sym_win_prob"],
                    "win_rate_gt_05": ev_m["win_rate_gt_05"],
                    "eval_kl_to_ref": ev_m["eval_kl_to_ref"],
                }
            if "full_k2" in row and "e5_cyclic_2query" in row:
                row["delta_e5_minus_full_sym_win_prob"] = round(
                    row["e5_cyclic_2query"]["mean_sym_win_prob"] - row["full_k2"]["mean_sym_win_prob"], 6
                )
            matched[label] = row

        # 3. Extended 2x-step e5 vs 1x-step full_k2 under matched/bounded judge-call budget (not matched rollout compute)
        if "full_k2" in arms:
            fk_rec = arms["full_k2"]
            fk_final = fk_rec["eval_trajectory"][-1]
            ext_cmp = {
                "comparison_basis": "matched_judge_call_budget_not_matched_rollout_compute",
                "disclosure_note": (
                    "Extended e5_cyclic_2query executes 2x rollout and optimizer steps while still using fewer "
                    "PairRM judge calls than 1x full_k2. This measures judge-call-budget efficiency, NOT matched rollout compute."
                ),
                "e5_step": e5_final["step"],
                "full_step": fk_final["step"],
                "e5_mean_sym_win_prob": e5_final["mean_sym_win_prob"],
                "full_mean_sym_win_prob": fk_final["mean_sym_win_prob"],
                "delta_sym_win_prob": round(e5_final["mean_sym_win_prob"] - fk_final["mean_sym_win_prob"], 6),
                "e5_pairrm_calls": e5_final["pairrm_calls_cum"],
                "full_pairrm_calls": fk_final["pairrm_calls_cum"],
                "e5_still_cheaper_by_calls_x": round(
                    fk_final["pairrm_calls_cum"] / max(1.0, float(e5_final["pairrm_calls_cum"])), 4
                ),
                "e5_step_wall_seconds_total": e5_rec.get("summary", {}).get("step_wall_seconds_total"),
                "full_step_wall_seconds_total": fk_rec.get("summary", {}).get("step_wall_seconds_total"),
                "e5_pairrm_fraction_of_step_time": e5_rec.get("summary", {}).get("pairrm_fraction_of_step_time"),
                "full_pairrm_fraction_of_step_time": fk_rec.get("summary", {}).get("pairrm_fraction_of_step_time"),
            }
            matched["e5_2x_steps_vs_full_1x_steps"] = ext_cmp
            out["e5_2x_steps_vs_full_1x_steps_matched_judge_call_budget"] = ext_cmp
        out["matched_judge_call_budget"] = matched
    return out


# =============================================================================
# 10. Main Experiment Orchestrator
# =============================================================================


def run_g5a_s1(args: argparse.Namespace) -> dict[str, Any]:
    t_all = time.perf_counter()
    is_smoke = bool(args.smoke or args.cpu_smoke)
    seed = int(args.seed)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    out_path = Path(args.out_dir) / f"g5a_s1_pairrm_sppo_s{seed}.json"

    # 0. Pre-flight $0 mathematical unit assertions + DebertaV2PairRM structural test
    unit_assertions = run_pairwise_unit_assertions()
    pairrm_unit = run_deberta_pairrm_cpu_unit_test()
    print(
        f"[G5a-S1 Preflight] Pairwise unit checks PASS | DebertaV2PairRM unit: {pairrm_unit}",
        flush=True,
    )

    # 1. Resolve hyperparameters
    ks = [int(k) for k in args.ks]
    arms = [str(a) for a in args.arms]
    for a in arms:
        assert a in ARMS_ALL, f"Unknown arm {a!r}; expected subset of {ARMS_ALL}"

    steps_map = {
        8: args.steps_k8 if args.steps_k8 > 0 else (2 if is_smoke else 20),
        16: args.steps_k16 if args.steps_k16 > 0 else (2 if is_smoke else 16),
    }
    prompts_per_step_map = {
        8: int(args.prompts_per_step_k8),
        16: int(args.prompts_per_step_k16),
    }
    n_train = args.n_train_prompts if args.n_train_prompts > 0 else (16 if is_smoke else 128)
    n_eval = args.n_eval_prompts if args.n_eval_prompts > 0 else (6 if is_smoke else 64)
    max_new_tokens = args.max_new_tokens if args.max_new_tokens > 0 else (12 if is_smoke else 256)
    lr = args.lr if args.lr > 0 else (5e-4 if is_smoke else 2e-6)
    eval_bs = args.eval_batch_size if args.eval_batch_size > 0 else (4 if is_smoke else 32)
    diag_n = args.diag_prompts if args.diag_prompts > 0 else (6 if is_smoke else 32)
    diag_perms = int(args.diag_perms)
    diag_perms_hi = 400 if is_smoke else int(args.diag_perms_hi)

    # 2. Load policy, frozen ref, and PairRM judge
    if is_smoke:
        device = torch.device("cpu")
        model, pad_id, eos_ids, smoke_backend = build_smoke_policy_model(seed, dtype=torch.bfloat16)
        model.to(device)
        tokenizer = None
        policy_name = f"SmokePolicy({smoke_backend}:2L,H64,V32,BF16)"
        judge: PairRMJudge | MockPairwiseJudge = MockPairwiseJudge(position_bias=0.04)
        pairrm_sanity = {"mode": "mock_smoke"}
        gpu_info = {"device": "cpu", "smoke": True, "smoke_backend": smoke_backend}
    else:
        if not torch.cuda.is_available():
            raise RuntimeError("Non-smoke mode requires CUDA GPU; pass --smoke for $0 CPU verification.")
        from transformers import AutoModelForCausalLM, AutoTokenizer

        device = torch.device("cuda")
        gpu_name = torch.cuda.get_device_name(0)
        vram_gb = round(torch.cuda.get_device_properties(0).total_memory / (1024 ** 3), 2)
        gpu_info = {"device": "cuda", "gpu_name": gpu_name, "vram_gib": vram_gb, "smoke": False}
        policy_name = args.model
        print(
            f"=== [G5a-S1] Loading Full-Weight BF16 {policy_name} + {args.pairrm_model} on {gpu_name} ({vram_gb} GiB) ===",
            flush=True,
        )
        tokenizer = AutoTokenizer.from_pretrained(policy_name, trust_remote_code=False)
        tokenizer.padding_side = "left"
        if tokenizer.pad_token_id is None:
            tokenizer.pad_token = tokenizer.eos_token
        pad_id = int(tokenizer.pad_token_id)
        model = _load_pretrained_with_dtype(
            AutoModelForCausalLM, policy_name, dtype=torch.bfloat16, attn_implementation="sdpa"
        ).to(device)
        eos_ids = resolve_eos_ids(model, tokenizer)

        judge = PairRMJudge(
            args.pairrm_model,
            device=device,
            dtype=torch.bfloat16,
            batch_size=args.pairrm_batch_size,
        )
        pairrm_sanity = judge.verify_readme_sanity()
        print(f"  [PairRM-hf] Loaded cleanly: {judge.loading_info} | README sanity: {pairrm_sanity}", flush=True)

    ref_model = clone_frozen_ref_model(model)
    rpad_err = verify_right_pad_invariance(model, pad_id, device)
    trainable_params = count_trainable_params(model)
    print(
        f"  [Policy] params={trainable_params:,} | right-pad invariance max_err={rpad_err:.2e} | "
        f"cudnn_sdp_enabled={torch.backends.cuda.cudnn_sdp_enabled() if torch.cuda.is_available() and hasattr(torch.backends.cuda, 'cudnn_sdp_enabled') else 'n/a'}",
        flush=True,
    )

    # 3. Load dataset
    train_recs, eval_recs, dataset_desc = load_ultrafeedback_prompts(
        tokenizer,
        n_train=n_train,
        n_eval=n_eval,
        prompt_max_chars=args.prompt_max_chars,
        seed=seed,
        is_smoke=is_smoke,
    )

    receipt: dict[str, Any] = {
        "experiment": "G5a-S1_PairRM_SPPO_E5_Live",
        "theorem_link": "ComparatorChallenges.PairwiseLOOLowerBound (E5) + uclaml/SPPO PR_05",
        "status": "running",
        "seed": seed,
        "hardware": gpu_info,
        "config": {
            "policy_model": policy_name,
            "pairrm_model": judge.model_name,
            "pairrm_loading_info": judge.loading_info,
            "pairrm_readme_sanity": pairrm_sanity,
            "dataset": dataset_desc,
            "n_train_prompts": len(train_recs),
            "n_eval_prompts": len(eval_recs),
            "prompt_max_chars": int(args.prompt_max_chars),
            "ks": ks,
            "arms": arms,
            "steps_by_K": {str(k): steps_map.get(k, 16) for k in ks},
            "e5_extend_mult": float(args.e5_extend_mult),
            "prompts_per_step_by_K": {str(k): prompts_per_step_map.get(k, 1) for k in ks},
            "max_new_tokens": max_new_tokens,
            "temperature": float(args.temperature),
            "top_p": float(args.top_p),
            "sppo_loss_form": "mean((beta_sppo * (seq_lp - seq_ref_lp) - (p_hat - 0.5))**2)",
            "beta_sppo": float(args.beta_sppo),
            "lr": lr,
            "max_grad_norm": float(args.max_grad_norm),
            "train_microbatch_size": int(args.train_microbatch_size),
            "pairrm_batch_size": int(args.pairrm_batch_size),
            "trainable_params": trainable_params,
            "right_pad_invariance_max_err": round(rpad_err, 6),
            "orientation_protocol": "balanced_cyclic_round_robin(full_k2,diag)_balanced_star(unif2)_cyclic2reg(e5)",
            "extended_e5_comparison_basis": "matched_judge_call_budget_not_matched_rollout_compute",
        },
        "preflight": {
            "pairwise_unit_assertions": unit_assertions,
            "deberta_pairrm_cpu_unit": pairrm_unit,
        },
        "frozen_diagnostic": None,
        "step0_eval_baseline": None,
        "scales": {},
        "total_nan_steps": 0,
    }
    atomic_write_json(out_path, receipt)

    # 4. Frozen 32-prompt x K={8,16} PairRM-score unbiasedness & gradient-variance diagnostic
    if not args.skip_diag:
        print(
            f"\n=== [G5a-S1 Diagnostic] Frozen {diag_n} prompts x K={ks} ({diag_perms} / {diag_perms_hi} perms) ===",
            flush=True,
        )
        diag_res = run_frozen_unbiasedness_and_variance_diagnostic(
            model,
            ref_model,
            tokenizer,
            train_recs[: min(diag_n, len(train_recs))],
            ks=ks,
            judge=judge,
            max_new_tokens=max_new_tokens,
            temperature=float(args.temperature),
            top_p=float(args.top_p),
            pad_id=pad_id,
            eos_ids=eos_ids,
            device=device,
            is_smoke=is_smoke,
            seed=seed,
            n_perms=diag_perms,
            n_perms_hi=diag_perms_hi,
        )
        receipt["frozen_diagnostic"] = diag_res
        print(
            f"  [Diag Orientation] scheme={diag_res['orientation_scheme']} | "
            f"max_imb={diag_res['max_vertex_pos_imbalance_by_K']} | "
            f"pos_asym_probe={diag_res['position_asymmetry_abs_probe']:.5f} "
            f"(n={diag_res['position_asymmetry_probe_n_pairs']})",
            flush=True,
        )
        for k in ks:
            dk = diag_res["by_K"][f"K_{k}"]
            e5_p = dk["perms_primary"]["estimators"]["e5_cyclic_2query"]
            u2_p = dk["perms_primary"]["estimators"]["unif2_fullk_loo"]
            e5_hi = dk["perms_high_prec"]["estimators"]["e5_cyclic_2query"]
            print(
                f"  [Diag K={k:2d}] cyc_signed_err={e5_p['winrate_signed_mean_err']:.2e} "
                f"hi_mean_abs_err={e5_hi['winrate_mean_abs_err']:.5f} | "
                f"grad_var_ratio(cyc={e5_p['grad_total_var_ratio_vs_full']:.3f}x, "
                f"unif2={u2_p['grad_total_var_ratio_vs_full']:.3f}x) | "
                f"cyc/indep_cond_ratio={dk['perms_high_prec']['emp_winrate_cond_var_ratio_cyclic_over_indep']:.4f} "
                f"(theo={dk['theo_cond_var_ratio_cyclic_over_indep']:.4f})",
                flush=True,
            )
        atomic_write_json(out_path, receipt)

    # 5. Pre-generate frozen SFT reference eval responses ONCE and verify Step-0 symmetric eval == 0.5
    restore_model_from_ref(model, ref_model)
    ref_eval_gen = generate_greedy_responses_batched(
        ref_model,
        tokenizer,
        eval_recs,
        max_new_tokens=max_new_tokens,
        pad_id=pad_id,
        eos_ids=eos_ids,
        device=device,
        is_smoke=is_smoke,
        eval_batch_size=eval_bs,
        eval_seed=seed + 90000,
    )
    ref_eval_texts = ref_eval_gen["texts"]
    ev0_base = evaluate_policy_vs_ref_symmetric(
        model,
        ref_model,
        tokenizer,
        eval_recs,
        ref_eval_texts,
        judge=judge,
        max_new_tokens=max_new_tokens,
        pad_id=pad_id,
        eos_ids=eos_ids,
        device=device,
        is_smoke=is_smoke,
        eval_batch_size=eval_bs,
        eval_seed=seed + 90000,
        kl_mb_size=max(1, args.train_microbatch_size),
    )
    assert abs(ev0_base["mean_sym_win_prob"] - 0.5) < 1e-5, (
        f"Step-0 symmetric win rate vs identical ref must be 0.500000, got {ev0_base['mean_sym_win_prob']}"
    )
    receipt["step0_eval_baseline"] = ev0_base
    print(
        f"\n[G5a-S1 Step-0 Eval] sym_win={ev0_base['mean_sym_win_prob']:.6f} "
        f"pos_asym={ev0_base['position_asymmetry_abs']:.5f} len={ev0_base['eval_mean_response_len']:.1f} "
        f"KL={ev0_base['eval_kl_to_ref']:.6f}",
        flush=True,
    )
    atomic_write_json(out_path, receipt)

    # 6. Main SPPO training sweeps across K in {8, 16} x {full_k2, unif2_fullk_loo, e5_cyclic_2query}
    total_nan_all = 0
    for k in ks:
        base_steps = int(steps_map.get(k, 2 if is_smoke else 16))
        prompts_per_step = int(prompts_per_step_map.get(k, 1))
        scale_key = f"K_{k}"
        scale_rec: dict[str, Any] = {
            "K": k,
            "prompts_per_step": prompts_per_step,
            "responses_per_step": prompts_per_step * k,
            "base_steps": base_steps,
            "status": "running",
            "arms": {},
            "comparisons": {},
        }
        receipt["scales"][scale_key] = scale_rec
        print(
            f"\n==================== [G5a-S1 Scale K={k} | {prompts_per_step} prompts/step = {prompts_per_step * k} resp/step] ====================",
            flush=True,
        )

        for arm in arms:
            t_arm = time.perf_counter()
            restore_model_from_ref(model, ref_model)
            assert check_model_finite(model)

            total_steps = (
                max(base_steps, int(round(base_steps * float(args.e5_extend_mult))))
                if arm == "e5_cyclic_2query"
                else base_steps
            )
            eval_steps = set(build_eval_schedule(k, arm, base_steps, total_steps))
            opt = FP32MasterAdamW(model.named_parameters(), lr=lr, betas=(0.9, 0.999), weight_decay=0.0)
            arm_rng = np.random.default_rng(seed * 1009 + k * 37 + ARMS_ALL.index(arm) * 131)

            arm_rec: dict[str, Any] = {
                "arm": arm,
                "K": k,
                "prompts_per_step": prompts_per_step,
                "expected_pairrm_calls_per_step": prompts_per_step * expected_pairrm_calls_per_prompt(arm, k),
                "base_steps": base_steps,
                "total_steps": total_steps,
                "eval_steps": sorted(eval_steps),
                "status": "running",
                "nan_steps": 0,
                "pairrm_calls_total": 0,
                "pairrm_gpu_forward_seconds_total": 0.0,
                "pairrm_total_wall_seconds_total": 0.0,
                "step_logs": [],
                "eval_trajectory": [
                    {
                        "step": 0,
                        "pairrm_calls_cum": 0,
                        "pairrm_gpu_forward_s_cum": 0.0,
                        "pairrm_total_wall_s_cum": 0.0,
                        **ev0_base,
                    }
                ],
                "summary": {},
            }
            scale_rec["arms"][arm] = arm_rec

            nan_steps = 0
            pairrm_calls_cum = 0
            pairrm_gpu_s_cum = 0.0
            pairrm_tot_s_cum = 0.0
            step_wall_s_total = 0.0
            gen_wall_s_total = 0.0
            opt_wall_s_total = 0.0
            max_vertex_pos_imbalance_arm = 0

            for step in range(1, total_steps + 1):
                t_step = time.perf_counter()
                # Paired prompt selection identical across all arms for a given (K, seed, step)
                batch_recs = [
                    train_recs[((step - 1) * prompts_per_step + j) % len(train_recs)]
                    for j in range(prompts_per_step)
                ]
                step_gen_seed = seed * 100000 + k * 1000 + step

                t_gen0 = time.perf_counter()
                roll = generate_and_repack_rollouts(
                    model,
                    tokenizer,
                    batch_recs,
                    group_size=k,
                    max_new_tokens=max_new_tokens,
                    temperature=float(args.temperature),
                    top_p=float(args.top_p),
                    pad_id=pad_id,
                    eos_ids=eos_ids,
                    device=device,
                    is_smoke=is_smoke,
                    step_seed=step_gen_seed,
                )
                gen_wall_s = time.perf_counter() - t_gen0

                raw_prompts = [r["raw_prompt"] for r in batch_recs]
                cand_groups = [roll["texts"][b * k : (b + 1) * k] for b in range(prompts_per_step)]
                scored = score_batch_with_arm(
                    raw_prompts, cand_groups, arm=arm, judge=judge, rng=arm_rng
                )
                pairrm_calls_cum += int(scored["pairrm_calls"])
                pairrm_gpu_s_cum += float(scored["pairrm_gpu_forward_s"])
                pairrm_tot_s_cum += float(scored["pairrm_total_wall_s"])
                step_imb = int(scored["max_vertex_pos_imbalance"])
                max_vertex_pos_imbalance_arm = max(max_vertex_pos_imbalance_arm, step_imb)

                t_opt0 = time.perf_counter()
                tr_stats = sppo_train_step(
                    model,
                    ref_model,
                    opt,
                    roll,
                    selected_flat_indices=scored["selected_flat_indices"],
                    selected_p_hat=scored["selected_p_hat"],
                    beta_sppo=float(args.beta_sppo),
                    max_grad_norm=float(args.max_grad_norm),
                    train_microbatch_size=int(args.train_microbatch_size),
                    device=device,
                )
                opt_wall_s = time.perf_counter() - t_opt0
                if not tr_stats["step_finite"]:
                    nan_steps += 1

                step_wall_s = time.perf_counter() - t_step
                step_wall_s_total += step_wall_s
                gen_wall_s_total += gen_wall_s
                opt_wall_s_total += opt_wall_s
                pairrm_frac_step = float(scored["pairrm_total_wall_s"]) / max(step_wall_s, 1e-9)

                mean_rlen = float(np.mean(roll["lengths"]))
                step_log = {
                    "step": step,
                    "pairrm_calls": int(scored["pairrm_calls"]),
                    "pairrm_calls_cum": pairrm_calls_cum,
                    "pairrm_gpu_forward_s": round(float(scored["pairrm_gpu_forward_s"]), 5),
                    "pairrm_total_wall_s": round(float(scored["pairrm_total_wall_s"]), 5),
                    "pairrm_gpu_forward_s_cum": round(pairrm_gpu_s_cum, 5),
                    "pairrm_total_wall_s_cum": round(pairrm_tot_s_cum, 5),
                    "gen_wall_s": round(gen_wall_s, 4),
                    "opt_wall_s": round(opt_wall_s, 4),
                    "step_wall_s": round(step_wall_s, 4),
                    "pairrm_fraction_of_step_time": round(pairrm_frac_step, 5),
                    "max_vertex_pos_imbalance": step_imb,
                    "mean_response_len": round(mean_rlen, 2),
                    "p_hat_mean": round(float(np.mean(scored["selected_p_hat"])), 5),
                    "p_hat_std": round(float(np.std(scored["selected_p_hat"])), 5),
                    **tr_stats,
                }
                arm_rec["step_logs"].append(step_log)

                if step in eval_steps:
                    ev = evaluate_policy_vs_ref_symmetric(
                        model,
                        ref_model,
                        tokenizer,
                        eval_recs,
                        ref_eval_texts,
                        judge=judge,
                        max_new_tokens=max_new_tokens,
                        pad_id=pad_id,
                        eos_ids=eos_ids,
                        device=device,
                        is_smoke=is_smoke,
                        eval_batch_size=eval_bs,
                        eval_seed=seed + 90000,
                        kl_mb_size=max(1, args.train_microbatch_size),
                    )
                    ev_entry = {
                        "step": step,
                        "pairrm_calls_cum": pairrm_calls_cum,
                        "pairrm_gpu_forward_s_cum": round(pairrm_gpu_s_cum, 5),
                        "pairrm_total_wall_s_cum": round(pairrm_tot_s_cum, 5),
                        **ev,
                    }
                    arm_rec["eval_trajectory"].append(ev_entry)
                    clip_so_far = float(np.mean([1.0 if s["grad_clipped"] else 0.0 for s in arm_rec["step_logs"]]))
                    print(
                        f"  [K={k:2d} | {arm:17s}] step {step:2d}/{total_steps:2d} | "
                        f"calls={pairrm_calls_cum:4d} (gpu={pairrm_gpu_s_cum:.3f}s) | "
                        f"eval_win={ev['mean_sym_win_prob']:.4f} (>{0.5}:{ev['win_rate_gt_05']:.3f}) | "
                        f"gn={tr_stats['grad_norm']:.3f} clip={clip_so_far:.2f} imb={step_imb} | "
                        f"b*lr={tr_stats['mean_abs_beta_logratio']:.4f}/{tr_stats['mean_abs_target']:.4f} | "
                        f"KL={tr_stats['kl_to_ref']:.5f} len={mean_rlen:5.1f} nan={nan_steps}",
                        flush=True,
                    )
                    atomic_write_json(out_path, receipt)

                del roll
                if device.type == "cuda" and step % 8 == 0:
                    torch.cuda.empty_cache()

            assert nan_steps == 0, f"NaN step encountered on K={k} arm={arm}: nan_steps={nan_steps}"
            total_nan_all += nan_steps

            grad_norms = [float(s["grad_norm"]) for s in arm_rec["step_logs"]]
            grad_clip_frac = float(np.mean([1.0 if s["grad_clipped"] else 0.0 for s in arm_rec["step_logs"]]))
            grad_norm_max = float(max(grad_norms))
            if is_smoke:
                assert grad_norm_max < 100.0, (
                    f"Smoke grad_norm explosion on K={k} arm={arm}: max(grad_norm)={grad_norm_max} >= 100.0"
                )
            expected_max_imb = 0 if arm == "e5_cyclic_2query" else ((k - 1) % 2)
            assert max_vertex_pos_imbalance_arm <= expected_max_imb, (
                f"Arm max_vertex_pos_imbalance exceeded bound on K={k} arm={arm}: "
                f"{max_vertex_pos_imbalance_arm} > {expected_max_imb}"
            )

            ev_eq = _find_closest_eval(arm_rec["eval_trajectory"], key="step", target=base_steps)
            ev_last = arm_rec["eval_trajectory"][-1]
            tail_logs = arm_rec["step_logs"][-max(1, min(5, len(arm_rec["step_logs"]))) :]
            pairrm_frac_agg = pairrm_tot_s_cum / max(step_wall_s_total, 1e-9)

            arm_rec["status"] = "completed"
            arm_rec["nan_steps"] = nan_steps
            arm_rec["grad_clip_frac"] = round(grad_clip_frac, 5)
            arm_rec["max_vertex_pos_imbalance"] = int(max_vertex_pos_imbalance_arm)
            arm_rec["pairrm_calls_total"] = pairrm_calls_cum
            arm_rec["pairrm_gpu_forward_seconds_total"] = round(pairrm_gpu_s_cum, 5)
            arm_rec["pairrm_total_wall_seconds_total"] = round(pairrm_tot_s_cum, 5)
            arm_rec["pairrm_fraction_of_step_time"] = round(pairrm_frac_agg, 5)
            arm_rec["runtime_seconds"] = round(time.perf_counter() - t_arm, 2)
            arm_rec["summary"] = {
                "equal_step": base_steps,
                "eval_step0_sym_win_prob": ev0_base["mean_sym_win_prob"],
                "eval_equal_step_sym_win_prob": ev_eq["mean_sym_win_prob"],
                "eval_equal_step_win_rate_gt_05": ev_eq["win_rate_gt_05"],
                "eval_equal_step_pairrm_calls": ev_eq["pairrm_calls_cum"],
                "eval_equal_step_pairrm_gpu_s": ev_eq["pairrm_gpu_forward_s_cum"],
                "eval_final_step": ev_last["step"],
                "eval_final_sym_win_prob": ev_last["mean_sym_win_prob"],
                "eval_final_win_rate_gt_05": ev_last["win_rate_gt_05"],
                "eval_final_kl_to_ref": ev_last["eval_kl_to_ref"],
                "eval_final_mean_response_len": ev_last["eval_mean_response_len"],
                "train_tail_kl_to_ref": round(float(np.mean([s["kl_to_ref"] for s in tail_logs])), 6),
                "train_tail_mean_response_len": round(float(np.mean([s["mean_response_len"] for s in tail_logs])), 2),
                "train_tail_mean_abs_beta_logratio": round(
                    float(np.mean([s["mean_abs_beta_logratio"] for s in tail_logs])), 6
                ),
                "train_tail_mean_abs_target": round(
                    float(np.mean([s["mean_abs_target"] for s in tail_logs])), 6
                ),
                "grad_norm_mean": round(float(np.mean(grad_norms)), 5),
                "grad_norm_median": round(float(np.median(grad_norms)), 5),
                "grad_norm_max": round(grad_norm_max, 5),
                "grad_clip_frac": round(grad_clip_frac, 5),
                "max_vertex_pos_imbalance": int(max_vertex_pos_imbalance_arm),
                "step_wall_seconds_total": round(step_wall_s_total, 4),
                "gen_wall_seconds_total": round(gen_wall_s_total, 4),
                "opt_wall_seconds_total": round(opt_wall_s_total, 4),
                "pairrm_calls_total": pairrm_calls_cum,
                "pairrm_gpu_forward_seconds_total": round(pairrm_gpu_s_cum, 5),
                "pairrm_total_wall_seconds_total": round(pairrm_tot_s_cum, 5),
                "pairrm_fraction_of_step_time": round(pairrm_frac_agg, 5),
                "nan_steps": nan_steps,
            }
            # Incremental checkpoint after EVERY (K, arm)!
            atomic_write_json(out_path, receipt)
            del opt
            gc.collect()
            if device.type == "cuda":
                torch.cuda.empty_cache()

        scale_rec["comparisons"] = build_k_comparisons(scale_rec, k, base_steps)
        scale_rec["status"] = "completed"
        atomic_write_json(out_path, receipt)
        if "e5_vs_full_k2" in scale_rec["comparisons"].get("equal_step", {}):
            cmp_eq = scale_rec["comparisons"]["equal_step"]["e5_vs_full_k2"]
            print(
                f"  >>> [K={k:2d} Summary Equal-Step] e5 vs full_k2: "
                f"delta_sym_win={cmp_eq['delta_sym_win_prob']:+.4f} | "
                f"calls_speedup={cmp_eq['pairrm_calls_speedup']:.2f}x | "
                f"gpu_time_speedup={cmp_eq['pairrm_gpu_time_speedup']:.2f}x",
                flush=True,
            )

    assert total_nan_all == 0, f"Expected 0 NaNs globally, got {total_nan_all}"
    receipt["total_nan_steps"] = total_nan_all
    receipt["runtime_seconds"] = round(time.perf_counter() - t_all, 2)
    receipt["status"] = "completed"
    atomic_write_json(out_path, receipt)
    print(
        f"\n[G5a-S1 DONE] status=completed | nan_steps={total_nan_all} | "
        f"runtime={receipt['runtime_seconds']}s | receipt={out_path}",
        flush=True,
    )
    return receipt


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="G5a-S1: Live PairRM-hf + Qwen2.5-1.5B-Instruct SPPO validation of E5 PairwiseLOOLowerBound."
    )
    p.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--model", type=str, default="Qwen/Qwen2.5-1.5B-Instruct")
    p.add_argument("--pairrm-model", type=str, default="llm-blender/PairRM-hf")
    p.add_argument("--ks", type=int, nargs="+", default=[8, 16])
    p.add_argument("--arms", type=str, nargs="+", default=list(ARMS_ALL))
    p.add_argument("--steps-k8", type=int, default=0, help="Base equal-step count for K=8 (default: 20 GPU, 2 smoke)")
    p.add_argument("--steps-k16", type=int, default=0, help="Base equal-step count for K=16 (default: 16 GPU, 2 smoke)")
    p.add_argument("--e5-extend-mult", type=float, default=2.0, help="Step multiplier for extended e5_cyclic_2query")
    p.add_argument("--prompts-per-step-k8", type=int, default=2)
    p.add_argument("--prompts-per-step-k16", type=int, default=1)
    p.add_argument("--n-train-prompts", type=int, default=0, help="Concise UltraFeedback train prompts (default: 128 GPU, 16 smoke)")
    p.add_argument("--n-eval-prompts", type=int, default=0, help="Held-out UltraFeedback eval prompts (default: 64 GPU, 6 smoke)")
    p.add_argument("--prompt-max-chars", type=int, default=600)
    p.add_argument("--max-new-tokens", type=int, default=0, help="Generation budget (default: 256 GPU, 12 smoke)")
    p.add_argument("--temperature", type=float, default=0.8)
    p.add_argument("--top-p", type=float, default=0.95)
    p.add_argument(
        "--beta-sppo",
        type=float,
        default=0.05,
        help="Exact uclaml/SPPO beta multiplying log_ratio in (beta_sppo * log_ratio - (p_hat - 0.5))^2 (default: 0.05)",
    )
    p.add_argument("--lr", type=float, default=0.0, help="FP32MasterAdamW LR (default: 2e-6 GPU, 5e-4 smoke)")
    p.add_argument("--max-grad-norm", type=float, default=5.0, help="Global grad norm clip threshold (default: 5.0)")
    p.add_argument("--train-microbatch-size", type=int, default=4)
    p.add_argument("--eval-batch-size", type=int, default=0, help="Greedy eval batch size (default: 32 GPU, 4 smoke)")
    p.add_argument("--pairrm-batch-size", type=int, default=16)
    p.add_argument("--diag-prompts", type=int, default=0, help="Frozen diagnostic prompt count (default: 32 GPU, 6 smoke)")
    p.add_argument("--diag-perms", type=int, default=100, help="Primary random cyclic permutations for diagnostic")
    p.add_argument("--diag-perms-hi", type=int, default=1000, help="High-precision permutations on same frozen PairRM matrix")
    p.add_argument("--skip-diag", action="store_true")
    p.add_argument("--smoke", action="store_true", help="Run $0 CPU smoke verification (<15s)")
    p.add_argument("--cpu-smoke", action="store_true", help="Alias for --smoke")
    return p.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    run_g5a_s1(args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
