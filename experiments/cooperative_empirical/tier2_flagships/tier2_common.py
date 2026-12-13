#!/usr/bin/env python3
"""Shared Tier-2 Flagship Engineering Invariants & Optimizers (F3, F4, F5).

Enforces all four mandatory Tier-2 confound-free invariants across Flagships 3, 4 & 5:
  1. ZERO STEP-9 SDPA NaNs: `padding_side="left"` is used ONLY inside `model.generate()`.
     Every rollout is immediately stripped of left padding and re-packed RIGHT-PADDED ONLY
     as `[prompt_i, completion_i[:rlen_i]]` with exact `position_ids = arange(seq_len)` and
     `torch.where(rmask > 0.5, val, 0.0)` masking on every training forward/backward pass.
  2. FULL-WEIGHT BF16 + FP32 MASTER / KEYED-SR / MUON OPTIMIZERS (zero LoRA excuse!):
       - `FP32MasterAdamW`  : FP32 master weights + FP32 moments (supports AdamW & RMSProp `beta1=0.0`)
       - `PureBF16RTNAdamW` : Pure BF16 weights + FP32 moments + deterministic RTN (no FP32 master)
       - `KeyedSRAdamW`     : FP32 moments + ZERO FP32 master on BF16 params + injective THM-H10
                              `splitmix1` keyed 16-bit unbiased SR (+ optional FP32 `down_proj` list)
       - `MuonHybrid`       : Moonlight-scaled 5-step Newton-Schulz orthogonalized momentum on 2D
                              hidden weights + `FP32MasterAdamW` on `embed`/`lm_head`/1D norms
  3. SCALE-MATCHING & FROZEN BF16 `pi_ref` KL TELEMETRY:
       - Frozen Step-0 constants `L_0 = median(lengths)` and `c_0 = 1.0 / mean(group_std)` (`d omega = 0`)
       - Exact Schulman k3 KL `KL(pi_t || pi_ref)` computed against a frozen BF16 reference model
  4. HIGH-POWER GREEDY EVAL (`temperature=0.0`, `do_sample=False`, `N_eval=128` + `2x L_max`).
"""

from __future__ import annotations

import copy
import json
import math
import os
from pathlib import Path
import random
import re
import time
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
# 1. Atomic JSON I/O & Basic Model / Device Helpers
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


def build_smoke_qwen2(
    seed: int,
    *,
    dtype: torch.dtype = torch.float32,
    vocab_size: int = 32,
    hidden_size: int = 64,
    intermediate_size: int = 128,
    num_hidden_layers: int = 2,
) -> tuple[nn.Module, int, list[int]]:
    """Tiny 2-layer Qwen2ForCausalLM for $0 local CPU smoke tests."""
    from transformers import Qwen2Config, Qwen2ForCausalLM

    torch.manual_seed(seed)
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
    model = Qwen2ForCausalLM(cfg).to(dtype=dtype)
    return model, 0, [2]


def clone_frozen_ref_model(model: nn.Module) -> nn.Module:
    """Create a strictly frozen BF16/same-dtype reference model `pi_ref` (also serves as fast reset source)."""
    ref = copy.deepcopy(model)
    ref.eval()
    for p in ref.parameters():
        p.requires_grad_(False)
    return ref


def restore_model_from_ref(model: nn.Module, ref_model: nn.Module) -> None:
    """Restore every trainable parameter of `model` directly from frozen `ref_model`."""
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


# =============================================================================
# 2. Invariant 1: Right-Padded Repacking & NaN-Free SDPA Forward Helpers
# =============================================================================


def repack_right_padded(
    prompt_seqs: Sequence[torch.Tensor],
    comp_seqs: Sequence[torch.Tensor],
    *,
    pad_id: int,
    device: torch.device,
) -> dict[str, torch.Tensor]:
    """Strip ALL left padding and pack `[prompt_i, comp_i]` RIGHT-PADDED ONLY.

    Guarantees every row `i` starts at position 0 with `plen_i >= 1` active prompt tokens
    followed by `rlen_i >= 1` active completion tokens (`attention_mask == 1` on `[0 : tot_i]`,
    `0` on `[tot_i : max_tot]`). Every query row in causal SDPA has >= 1 unmasked key,
    eliminating left-pad softmax(-inf) backward NaNs 100% deterministically.
    """
    n_seq = len(prompt_seqs)
    assert n_seq == len(comp_seqs) and n_seq > 0
    plens = [int(p.numel()) for p in prompt_seqs]
    rlens = [int(c.numel()) for c in comp_seqs]
    tots = [p + r for p, r in zip(plens, rlens)]
    max_tot = max(max(tots), 2)
    # Belt-and-suspenders guard against PyTorch 2.11 cuDNN SDPA backward NaN (#196678) at L % 128 == 64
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
        # Target token at index t in packed_ids[:, 1:] corresponds to position t+1 in packed_ids.
        # Completion tokens live at packed_ids indices [pl, pl+rl-1] -> shifted indices [pl-1, pl+rl-2].
        rmask[i, pl - 1 : pl - 1 + rl] = 1.0

    # Exact causal position_ids = arange(seq_len) for right-padded sequences (input slice is :-1)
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
    """Memory-efficient exact token log-probabilities `-cross_entropy(logits, targets)` in FP32."""
    b, t, v = logits.shape
    return -F.cross_entropy(logits.float().reshape(b * t, v), targets.reshape(b * t), reduction="none").view(b, t)


def forward_right_padded_logprobs(
    model: nn.Module,
    packed_ids: torch.Tensor,
    packed_attn: torch.Tensor,
    *,
    position_ids: torch.Tensor | None = None,
) -> torch.Tensor:
    """Forward pass on strictly RIGHT-PADDED `[B, L]` tensors with explicit `position_ids = arange(L-1)`."""
    inp = packed_ids[:, :-1]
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
    mb_size: int = 8,
) -> torch.Tensor:
    """Compute detached per-token log-probabilities across right-padded sequences in micro-batches."""
    was_training = model.training
    model.eval()
    n_seq = packed_ids.shape[0]
    parts: list[torch.Tensor] = []
    with torch.no_grad():
        for m0 in range(0, n_seq, mb_size):
            m1 = min(n_seq, m0 + mb_size)
            lp = forward_right_padded_logprobs(model, packed_ids[m0:m1], packed_attn[m0:m1])
            parts.append(lp.detach())
    if was_training:
        model.train()
    return torch.cat(parts, dim=0)


def schulman_k3_kl(lp: torch.Tensor, ref_lp: torch.Tensor, rmask: torch.Tensor) -> torch.Tensor:
    """Exact Schulman k3 non-negative per-token KL estimator masked via `torch.where`."""
    log_ratio = (ref_lp - lp).clamp(-10.0, 10.0)
    kl_raw = torch.exp(log_ratio) - log_ratio - 1.0
    return masked_select_zero(rmask, kl_raw)


def verify_right_pad_invariance(model: nn.Module, pad_id: int, device: torch.device) -> float:
    """Unit check: verify right-padded batched forward matches unpadded single-sequence forward & is NaN-free."""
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
    # On 28-layer BF16 LLMs, random-token log-probs are ~[-25, -10] (1 BF16 ULP = 0.125)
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
) -> dict[str, Any]:
    """Generate `B * G` rollouts using left-padded prompts, then IMMEDIATELY strip left pad & repack right-padded.

    Returns right-padded `packed_ids`, `packed_attn`, `position_ids`, `rmask`, plus decoded `texts`,
    `truncated`, `lengths`, and raw completion token slices.
    """
    model.eval()
    torch.manual_seed(step_seed)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(step_seed)

    bsz = len(batch_recs)
    if is_smoke:
        rng_p = torch.Generator(device="cpu").manual_seed(step_seed)
        # Deliberately vary prompt lengths in smoke mode to exercise left-pad -> right-pad stripping!
        raw_prompt_seqs: list[torch.Tensor] = []
        for b in range(bsz):
            pl = 6 + (b % 4)
            raw_prompt_seqs.append(torch.randint(3, 30, (pl,), generator=rng_p, dtype=torch.long))
        max_p = max(int(t.numel()) for t in raw_prompt_seqs)
        in_ids = torch.full((bsz, max_p), pad_id, dtype=torch.long, device=device)
        in_attn = torch.zeros((bsz, max_p), dtype=torch.long, device=device)
        for b, pt in enumerate(raw_prompt_seqs):
            pl = int(pt.numel())
            # Left-pad for generation!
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
        # Avoid transformers warning about unused sampling params when do_sample=False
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
        # Strip left padding strictly using original prompt attention mask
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
# 3. THM-H10 Pure-PyTorch Vectorized `splitmix1` Keyed Stochastic Rounding
# =============================================================================


def _u64_to_i64(u: int) -> int:
    return u - (1 << 64) if u >= (1 << 63) else u


_I64_GOLDEN = _u64_to_i64(0x9E3779B97F4A7C15)
_I64_FMIX_C1 = _u64_to_i64(0xBF58476D1CE4E5B9)
_I64_FMIX_C2 = _u64_to_i64(0x94D049BB133111EB)


def _lshr64(z: torch.Tensor, shift: int) -> torch.Tensor:
    mask = (1 << (64 - shift)) - 1
    return (z >> shift) & mask


def _fmix64_torch(z: torch.Tensor) -> torch.Tensor:
    z = (z ^ _lshr64(z, 30)) * _I64_FMIX_C1
    z = (z ^ _lshr64(z, 27)) * _I64_FMIX_C2
    return z ^ _lshr64(z, 31)


def _sr16_bit_round_torch(bits: torch.Tensor, r16: torch.Tensor) -> torch.Tensor:
    """Exact IEEE-754 FP32 -> BF16 16-bit unbiased SR bit kernel (`(bits + r16) & 0xFFFF0000`)."""
    dev = bits.device
    mask_hi = torch.tensor(-65536, dtype=torch.int32, device=dev)
    qnan_bit = torch.tensor(0x00400000, dtype=torch.int32, device=dev)
    zero_i32 = torch.tensor(0, dtype=torch.int32, device=dev)

    is_special = (bits & 0x7F800000) == 0x7F800000
    is_nan = is_special & ((bits & 0x007FFFFF) != 0)
    special_out = (bits & mask_hi) | torch.where(is_nan, qnan_bit, zero_i32)
    normal_out = (bits + r16) & mask_hi
    out_u32 = torch.where(is_special, special_out, normal_out)
    return out_u32.view(torch.float32).to(torch.bfloat16)


def keyed_sr_fp32_to_bf16_torch(
    x: torch.Tensor,
    *,
    seed: int = 0,
    row_offset: int = 0,
    depth: int = 0,
    col_offset: int = 0,
    stream: int = 0,
    max_chunk_elems: int = 8_388_608,
) -> torch.Tensor:
    """Row-chunked vectorized THM-H10 `splitmix1` keyed 16-bit unbiased SR (FP32 -> BF16).

    Matches `rl_audit.fixes.keyed_sr_fp32_to_bf16` and `rl_audit.torch_probe.keyed_sr_fp32_to_bf16_torch`
    BIT-FOR-BIT across all 1D/2D tensors while bounding peak int64 scratch RAM via row chunking
    (invariant by THM-H10 row-sharding invariance!).
    """
    if not (0 <= depth < (1 << 13)):
        raise ValueError(f"depth={depth} outside injective splitmix1 range [0, {1 << 13})")
    if not (0 <= stream < 8):
        raise ValueError(f"stream={stream} outside injective splitmix1 range [0, 8)")

    orig_shape = x.shape
    x32 = x.to(torch.float32).contiguous()
    if x32.ndim == 0:
        x2d = x32.reshape(1, 1)
    elif x32.ndim == 1:
        if x32.numel() <= ((1 << 16) * 4):
            x2d = x32.unsqueeze(0)
        else:
            # Split long 1D tensor cleanly across rows of width 65536 (stays strictly injective)
            w = 65536
            pad_n = (w - (x32.numel() % w)) % w
            x_pad = F.pad(x32, (0, pad_n)) if pad_n > 0 else x32
            out_2d = keyed_sr_fp32_to_bf16_torch(
                x_pad.view(-1, w),
                seed=seed,
                row_offset=row_offset,
                depth=depth,
                col_offset=col_offset,
                stream=stream,
                max_chunk_elems=max_chunk_elems,
            )
            return out_2d.reshape(-1)[: x32.numel()].reshape(orig_shape)
    else:
        x2d = x32.reshape(-1, x32.shape[-1])

    n_rows, n_cols = x2d.shape
    dev = x2d.device
    if row_offset < 0 or row_offset + n_rows > (1 << 32):
        raise ValueError("row indices outside injective splitmix1 range [0, 2^32)")
    if col_offset < 0 or col_offset + n_cols > ((1 << 16) * 4):
        raise ValueError("col indices outside injective splitmix1 range [0, 2^18)")

    ds_bits = ((int(depth) << 3) | int(stream)) << 16
    seed_i64 = torch.tensor(_u64_to_i64(int(seed) & 0xFFFFFFFFFFFFFFFF), dtype=torch.int64, device=dev)
    seed_mix = _fmix64_torch(seed_i64 * _I64_GOLDEN + _I64_GOLDEN)

    cols = (torch.arange(n_cols, dtype=torch.int64, device=dev) + int(col_offset)).unsqueeze(0)
    blk = cols // 4
    lane = cols % 4
    lane_shift = 16 * lane

    chunk_rows = max(1, int(max_chunk_elems // max(1, n_cols)))
    out_bf16 = torch.empty((n_rows, n_cols), dtype=torch.bfloat16, device=dev)

    for r0 in range(0, n_rows, chunk_rows):
        r1 = min(n_rows, r0 + chunk_rows)
        rows = (torch.arange(r0, r1, dtype=torch.int64, device=dev) + int(row_offset)).unsqueeze(1)
        pack = (rows << 32) | ds_bits | blk
        word = _fmix64_torch(pack * _I64_GOLDEN + seed_mix)
        r16 = ((word >> lane_shift) & 0xFFFF).to(torch.int32)
        bits = x2d[r0:r1].view(torch.int32)
        out_bf16[r0:r1] = _sr16_bit_round_torch(bits, r16)

    return out_bf16.reshape(orig_shape)


# =============================================================================
# 4. Invariant 2: Full-Weight BF16 Optimizers (FP32Master, RTN, KeyedSR, Muon)
# =============================================================================


class FP32MasterAdamW:
    """Full-Weight BF16 AdamW / RMSProp (`beta1=0.0`) backed by exact FP32 master weights.

    Eliminates BF16-RTN update sticking 100% cleanly on full-weight models while matching
    PyTorch AdamW / RMSProp mathematics identically.
    """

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

    @property
    def fp32_master_bytes(self) -> int:
        return sum(int(m.numel()) * 4 for m in self.masters)

    def zero_grad(self, set_to_none: bool = True) -> None:
        for p in self.params:
            if set_to_none:
                p.grad = None
            elif p.grad is not None:
                p.grad.zero_()

    @torch.no_grad()
    def step(self, *, track_telemetry: bool = False) -> dict[str, float]:
        self.step_count += 1
        bc1 = 1.0 - (self.beta1 ** self.step_count) if self.beta1 > 0.0 else 1.0
        bc2 = 1.0 - (self.beta2 ** self.step_count)
        step_size = self.lr / bc1
        inv_sqrt_bc2 = 1.0 / math.sqrt(bc2)

        dot_all = 0.0
        norm_int_sq_all = 0.0
        changed_all = 0
        total_all = 0
        dot_down = 0.0
        norm_int_sq_down = 0.0
        norm_real_sq_down = 0.0

        for name, p, master, m, v in zip(self.names, self.params, self.masters, self.exp_avg, self.exp_avg_sq):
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
            intended_dw = (-step_size) * (m_eff / denom)
            old_w = p.data.detach().float() if track_telemetry else None
            old_raw = p.data.detach().clone() if track_telemetry else None

            master.add_(intended_dw)
            p.data.copy_(master.to(p.dtype))

            if track_telemetry and old_w is not None and old_raw is not None:
                realized_dw = p.data.detach().float() - old_w
                d_val = float((realized_dw * intended_dw).sum().item())
                ni2 = float((intended_dw * intended_dw).sum().item())
                dot_all += d_val
                norm_int_sq_all += ni2
                changed_all += int((p.data != old_raw).sum().item())
                total_all += int(p.numel())
                if "down_proj" in name:
                    dot_down += d_val
                    norm_int_sq_down += ni2
                    norm_real_sq_down += float((realized_dw * realized_dw).sum().item())

        if not track_telemetry:
            return {}
        return {
            "weight_survival_frac": dot_all / max(norm_int_sq_all, 1e-30),
            "weight_changed_frac": float(changed_all) / float(max(1, total_all)),
            "down_proj_survival_frac": dot_down / max(norm_int_sq_down, 1e-30),
            "down_proj_update_cos": dot_down / max(math.sqrt(norm_real_sq_down * norm_int_sq_down), 1e-30),
            "sr_overhead_ms": 0.0,
        }


class PureBF16RTNAdamW:
    """Pure-BF16 weight AdamW with FP32 moments and NO FP32 master copy (deterministic RTN rounding).

    Reproduces the classic ~97-99% BF16-RTN small-step sticking collapse on full-weight RLVR!
    """

    def __init__(
        self,
        named_params: Iterable[tuple[str, nn.Parameter]],
        *,
        lr: float = 1.5e-6,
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
        self.exp_avg: list[torch.Tensor] = []
        self.exp_avg_sq: list[torch.Tensor] = []
        for name, p in named_params:
            if not p.requires_grad:
                continue
            self.names.append(name)
            self.params.append(p)
            self.exp_avg.append(torch.zeros_like(p, dtype=torch.float32))
            self.exp_avg_sq.append(torch.zeros_like(p, dtype=torch.float32))

    @property
    def fp32_master_bytes(self) -> int:
        return 0

    def zero_grad(self, set_to_none: bool = True) -> None:
        for p in self.params:
            if set_to_none:
                p.grad = None
            elif p.grad is not None:
                p.grad.zero_()

    @torch.no_grad()
    def step(self, *, track_telemetry: bool = True) -> dict[str, float]:
        self.step_count += 1
        bc1 = 1.0 - (self.beta1 ** self.step_count) if self.beta1 > 0.0 else 1.0
        bc2 = 1.0 - (self.beta2 ** self.step_count)
        step_size = self.lr / bc1
        inv_sqrt_bc2 = 1.0 / math.sqrt(bc2)

        dot_all = 0.0
        norm_int_sq_all = 0.0
        changed_all = 0
        total_all = 0
        dot_down = 0.0
        norm_int_sq_down = 0.0
        norm_real_sq_down = 0.0

        for name, p, m, v in zip(self.names, self.params, self.exp_avg, self.exp_avg_sq):
            if p.grad is None:
                continue
            g = p.grad.detach().float()
            w32 = p.data.detach().float()
            old_raw = p.data.detach().clone() if track_telemetry else None

            if self.weight_decay != 0.0:
                w32.mul_(1.0 - self.lr * self.weight_decay)
            m.mul_(self.beta1).add_(g, alpha=1.0 - self.beta1)
            v.mul_(self.beta2).addcmul_(g, g, value=1.0 - self.beta2)
            denom = v.sqrt().mul_(inv_sqrt_bc2).add_(self.eps)
            intended_dw = (-step_size) * (m / denom)
            updated_fp32 = w32 + intended_dw

            # Deterministic RTN straight to BF16 (NO FP32 master weight!)
            p.data.copy_(updated_fp32.to(torch.bfloat16).to(p.dtype))

            if track_telemetry and old_raw is not None:
                realized_dw = p.data.detach().float() - w32
                d_val = float((realized_dw * intended_dw).sum().item())
                ni2 = float((intended_dw * intended_dw).sum().item())
                dot_all += d_val
                norm_int_sq_all += ni2
                changed_all += int((p.data != old_raw).sum().item())
                total_all += int(p.numel())
                if "down_proj" in name:
                    dot_down += d_val
                    norm_int_sq_down += ni2
                    norm_real_sq_down += float((realized_dw * realized_dw).sum().item())

        if not track_telemetry:
            return {}
        return {
            "weight_survival_frac": dot_all / max(norm_int_sq_all, 1e-30),
            "weight_changed_frac": float(changed_all) / float(max(1, total_all)),
            "down_proj_survival_frac": dot_down / max(norm_int_sq_down, 1e-30),
            "down_proj_update_cos": dot_down / max(math.sqrt(norm_real_sq_down * norm_int_sq_down), 1e-30),
            "sr_overhead_ms": 0.0,
        }


class KeyedSRAdamW:
    """THM-H10 Full-Weight BF16 AdamW with ZERO FP32 master copy on BF16 params + `splitmix1` Keyed SR.

    Supports optional `fp32_param_substrings` (e.g., `("down_proj",)` for `B7c_thm_h10_sr_fp32_down`)
    which keeps an FP32 master copy ONLY on matching parameters while applying injective counter-keyed
    16-bit unbiased stochastic rounding (`keyed_sr_fp32_to_bf16_torch`) on all other BF16 parameters.
    """

    def __init__(
        self,
        named_params: Iterable[tuple[str, nn.Parameter]],
        *,
        lr: float = 1.5e-6,
        betas: tuple[float, float] = (0.9, 0.999),
        eps: float = 1e-8,
        weight_decay: float = 0.0,
        seed: int = 42,
        fp32_param_substrings: tuple[str, ...] = (),
    ) -> None:
        self.lr = float(lr)
        self.beta1 = float(betas[0])
        self.beta2 = float(betas[1])
        self.eps = float(eps)
        self.weight_decay = float(weight_decay)
        self.base_seed = int(seed)
        self.fp32_param_substrings = tuple(fp32_param_substrings)
        self.step_count = 0

        self.names: list[str] = []
        self.params: list[nn.Parameter] = []
        self.masters: list[torch.Tensor | None] = []
        self.exp_avg: list[torch.Tensor] = []
        self.exp_avg_sq: list[torch.Tensor] = []
        for name, p in named_params:
            if not p.requires_grad:
                continue
            keep_fp32 = any(sub in name for sub in self.fp32_param_substrings)
            self.names.append(name)
            self.params.append(p)
            self.masters.append(p.detach().float().clone() if keep_fp32 else None)
            self.exp_avg.append(torch.zeros_like(p, dtype=torch.float32))
            self.exp_avg_sq.append(torch.zeros_like(p, dtype=torch.float32))

    @property
    def fp32_master_bytes(self) -> int:
        return sum(int(m.numel()) * 4 for m in self.masters if m is not None)

    def zero_grad(self, set_to_none: bool = True) -> None:
        for p in self.params:
            if set_to_none:
                p.grad = None
            elif p.grad is not None:
                p.grad.zero_()

    @torch.no_grad()
    def step(self, *, track_telemetry: bool = True) -> dict[str, float]:
        self.step_count += 1
        bc1 = 1.0 - (self.beta1 ** self.step_count) if self.beta1 > 0.0 else 1.0
        bc2 = 1.0 - (self.beta2 ** self.step_count)
        step_size = self.lr / bc1
        inv_sqrt_bc2 = 1.0 / math.sqrt(bc2)
        step_seed = (self.base_seed * 1000003 + self.step_count * 9176) & 0xFFFFFFFFFFFFFFFF

        dot_all = 0.0
        norm_int_sq_all = 0.0
        changed_all = 0
        total_all = 0
        dot_down = 0.0
        norm_int_sq_down = 0.0
        norm_real_sq_down = 0.0
        sr_time_s = 0.0

        for depth_idx, (name, p, master, m, v) in enumerate(
            zip(self.names, self.params, self.masters, self.exp_avg, self.exp_avg_sq)
        ):
            if p.grad is None:
                continue
            g = p.grad.detach().float()
            old_w = p.data.detach().float()
            old_raw = p.data.detach().clone() if track_telemetry else None

            m.mul_(self.beta1).add_(g, alpha=1.0 - self.beta1)
            v.mul_(self.beta2).addcmul_(g, g, value=1.0 - self.beta2)
            denom = v.sqrt().mul_(inv_sqrt_bc2).add_(self.eps)
            intended_dw = (-step_size) * (m / denom)

            if master is not None:
                if self.weight_decay != 0.0:
                    master.mul_(1.0 - self.lr * self.weight_decay)
                master.add_(intended_dw)
                p.data.copy_(master.to(p.dtype))
            else:
                w_base = old_w * (1.0 - self.lr * self.weight_decay) if self.weight_decay != 0.0 else old_w
                updated_fp32 = w_base + intended_dw
                t_sr0 = time.perf_counter()
                rounded_bf16 = keyed_sr_fp32_to_bf16_torch(
                    updated_fp32,
                    seed=step_seed,
                    row_offset=0,
                    depth=depth_idx % (1 << 13),
                    col_offset=0,
                    stream=0,
                )
                if p.device.type == "cuda":
                    torch.cuda.synchronize(p.device)
                sr_time_s += time.perf_counter() - t_sr0
                p.data.copy_(rounded_bf16.to(p.dtype))

            if track_telemetry and old_raw is not None:
                realized_dw = p.data.detach().float() - old_w
                d_val = float((realized_dw * intended_dw).sum().item())
                ni2 = float((intended_dw * intended_dw).sum().item())
                dot_all += d_val
                norm_int_sq_all += ni2
                changed_all += int((p.data != old_raw).sum().item())
                total_all += int(p.numel())
                if "down_proj" in name:
                    dot_down += d_val
                    norm_int_sq_down += ni2
                    norm_real_sq_down += float((realized_dw * realized_dw).sum().item())

        if not track_telemetry:
            return {}
        return {
            "weight_survival_frac": dot_all / max(norm_int_sq_all, 1e-30),
            "weight_changed_frac": float(changed_all) / float(max(1, total_all)),
            "down_proj_survival_frac": dot_down / max(norm_int_sq_down, 1e-30),
            "down_proj_update_cos": dot_down / max(math.sqrt(norm_real_sq_down * norm_int_sq_down), 1e-30),
            "sr_overhead_ms": round(sr_time_s * 1000.0, 3),
        }


def newton_schulz5_orthogonalize(G: torch.Tensor, steps: int = 5, eps: float = 1e-7) -> torch.Tensor:
    """5-step Newton-Schulz polar orthogonalization (`Polar(G) = U V^T`, Jordan Muon coefficients)."""
    assert G.ndim == 2
    a, b, c = 3.4445, -4.7750, 2.0315
    X = G.float()
    transposed = False
    if X.size(0) > X.size(1):
        X = X.T
        transposed = True
    norm = X.norm()
    if float(norm.item()) < eps:
        return torch.zeros_like(G, dtype=torch.float32)
    X = X / (norm + eps)
    for _ in range(steps):
        A = X @ X.T
        B = b * A + c * (A @ A)
        X = a * X + B @ X
    if transposed:
        X = X.T
    return X


def is_muon_2d_param(name: str, p: nn.Parameter) -> bool:
    if p.ndim != 2:
        return False
    lname = name.lower()
    if any(tok in lname for tok in ("embed", "lm_head", "wte", "wpe", "norm")):
        return False
    return True


class MuonHybrid:
    """Moonlight-scaled 5-step Newton-Schulz Muon on 2D hidden weights + FP32MasterAdamW on embed/lm_head/1D."""

    def __init__(
        self,
        named_params: Iterable[tuple[str, nn.Parameter]],
        *,
        lr: float = 2e-6,
        adam_lr: float | None = None,
        momentum: float = 0.95,
        nesterov: bool = True,
        ns_steps: int = 5,
        weight_decay: float = 0.0,
        adam_betas: tuple[float, float] = (0.9, 0.999),
        adam_eps: float = 1e-8,
    ) -> None:
        self.lr = float(lr)
        self.adam_lr = float(adam_lr if adam_lr is not None else lr)
        self.momentum = float(momentum)
        self.nesterov = bool(nesterov)
        self.ns_steps = int(ns_steps)
        self.weight_decay = float(weight_decay)

        self.muon_names: list[str] = []
        self.muon_params: list[nn.Parameter] = []
        self.muon_masters: list[torch.Tensor] = []
        self.muon_bufs: list[torch.Tensor] = []
        adam_pairs: list[tuple[str, nn.Parameter]] = []

        for name, p in named_params:
            if not p.requires_grad:
                continue
            if is_muon_2d_param(name, p):
                self.muon_names.append(name)
                self.muon_params.append(p)
                self.muon_masters.append(p.detach().float().clone())
                self.muon_bufs.append(torch.zeros_like(p, dtype=torch.float32))
            else:
                adam_pairs.append((name, p))

        self.adam_aux = FP32MasterAdamW(
            adam_pairs, lr=self.adam_lr, betas=adam_betas, eps=adam_eps, weight_decay=weight_decay
        )

    def zero_grad(self, set_to_none: bool = True) -> None:
        for p in self.muon_params:
            if set_to_none:
                p.grad = None
            elif p.grad is not None:
                p.grad.zero_()
        self.adam_aux.zero_grad(set_to_none=set_to_none)

    @torch.no_grad()
    def step(self) -> dict[str, float]:
        for p, master, buf in zip(self.muon_params, self.muon_masters, self.muon_bufs):
            if p.grad is None:
                continue
            g = p.grad.detach().float()
            buf.mul_(self.momentum).add_(g)
            u_in = g.add(buf, alpha=self.momentum) if self.nesterov else buf
            orth = newton_schulz5_orthogonalize(u_in, steps=self.ns_steps)
            # Moonlight RMS scale: 0.2 * sqrt(max(rows, cols)) matches AdamW RMS step magnitude!
            rms_scale = 0.2 * math.sqrt(float(max(p.shape[0], p.shape[1])))
            if self.weight_decay != 0.0:
                master.mul_(1.0 - self.lr * self.weight_decay)
            master.add_(orth, alpha=-self.lr * rms_scale)
            p.data.copy_(master.to(p.dtype))
        self.adam_aux.step(track_telemetry=False)
        return {}


# =============================================================================
# 5. Exact Certified Advantage Estimators (THM-E9 Cor 6, THM-E9 LP, SOP)
# =============================================================================


def soft_overlong_punishment(length: int, max_len: int, cache_len: int) -> float:
    """Exact DAPO / TRL `get_soft_overlong_punishment(max_len, cache_len)` penalty in [-1, 0]."""
    if cache_len <= 0:
        return -1.0 if length >= max_len else 0.0
    threshold = max_len - cache_len
    if length <= threshold:
        return 0.0
    if length >= max_len:
        return -1.0
    return float(threshold - length) / float(cache_len)


def exclusive_loo_means_1d(values: Sequence[float]) -> np.ndarray:
    """Exclusive prefix/suffix LOO means (never reads own element; THM-E9 Cor 6 / THM-E1 FP Thm 1.1)."""
    n = len(values)
    if n <= 1:
        return np.zeros(n, dtype=np.float64)
    xs = np.asarray(values, dtype=np.float64)
    pref = np.zeros(n, dtype=np.float64)
    for i in range(1, n):
        pref[i] = pref[i - 1] + xs[i - 1]
    suff = np.zeros(n, dtype=np.float64)
    for i in range(n - 2, -1, -1):
        suff[i] = suff[i + 1] + xs[i + 1]
    return (pref + suff) / float(n - 1)


def exclusive_loo_advantages_1d(rewards: Sequence[float]) -> np.ndarray:
    xs = np.asarray(rewards, dtype=np.float64)
    if xs.size <= 1:
        return np.zeros_like(xs)
    return xs - exclusive_loo_means_1d(xs.tolist())


def thm_e9_length_advantages_1d(
    rewards: Sequence[float],
    lengths_norm: Sequence[float],
    *,
    beta: float = 0.05,
    l0: float = 0.0,
    l1: float = 1.0,
) -> np.ndarray:
    """Exact THM-E9 Theorem LP dual-channel zero-curl adaptive length-penalized advantages."""
    rs = np.asarray(rewards, dtype=np.float64)
    ls = np.asarray(lengths_norm, dtype=np.float64)
    if rs.size <= 1:
        return np.zeros_like(rs)
    p_loo = exclusive_loo_means_1d(rs.tolist())
    l_loo = exclusive_loo_means_1d(ls.tolist())
    return (1.0 - beta * l1 * l_loo) * (rs - p_loo) - beta * (l0 + l1 * p_loo) * (ls - l_loo)


def calibrate_step0_scale_constants(
    rewards: Sequence[float],
    lengths: Sequence[int],
    group_size: int,
    *,
    eps: float = 1e-4,
) -> dict[str, float]:
    """Compute frozen Step-0 constants `L_0 = median(lengths)` and `c_0 = 1.0 / mean(group_std)` (`d omega = 0`)."""
    ln = np.asarray(lengths, dtype=np.float64)
    r = np.asarray(rewards, dtype=np.float64)
    l_0 = float(max(1.0, np.median(ln))) if ln.size > 0 else 1.0

    stds: list[float] = []
    if group_size > 1 and r.size >= group_size:
        for s0 in range(0, r.size - (r.size % group_size), group_size):
            grp = r[s0 : s0 + group_size]
            sd = float(grp.std(ddof=1))
            if sd > 1e-6:
                stds.append(sd)
    if stds:
        mean_std = float(np.mean(stds))
        c_0 = float(1.0 / max(mean_std + eps, 0.05))
    else:
        mean_std = 0.5
        c_0 = 2.0
    # Clamp c_0 into a safe numerical band so degenerate pilot batches can't explode step sizes
    c_0 = float(max(0.25, min(10.0, c_0)))
    return {
        "L_0": round(l_0, 2),
        "c_0": round(c_0, 6),
        "pilot_mean_nonzero_group_std": round(mean_std, 6),
        "pilot_n_nonzero_groups": len(stds),
    }


# =============================================================================
# 6. Exact Math Verifiers (GSM8K + MATH-500 + 4-Tier Graded Rubric) & Loaders
# =============================================================================


def extract_gsm8k_gold(answer_str: str) -> float | None:
    m = re.search(r"####\s*([-+]?[0-9][0-9,]*(?:\.[0-9]+)?)", answer_str)
    if not m:
        return None
    try:
        return float(m.group(1).replace(",", ""))
    except ValueError:
        return None


def extract_last_boxed(text: str) -> str | None:
    idx = text.rfind("\\boxed{")
    if idx == -1:
        return None
    i = idx + len("\\boxed{")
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
    return "".join(chars).strip() if depth == 0 else None


def normalize_latex_answer(s: str) -> str:
    s = s.strip()
    s = s.replace("\\left", "").replace("\\right", "").replace("\\$", "").replace("$", "")
    s = s.replace("\\dfrac", "\\frac").replace("\\tfrac", "\\frac")
    s = s.replace("\\,", "").replace("\\!", "").replace(" ", "")
    s = s.rstrip(".")
    return s


def parse_numeric_expr(raw: str) -> float | None:
    s = normalize_latex_answer(raw).replace(",", "").replace("\\%", "").replace("%", "")
    m_frac = re.fullmatch(r"([-+]?)\\frac\{\s*([-+]?[0-9.]+)\s*\}\{\s*([-+]?[0-9.]+)\s*\}", s)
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
    m_num = re.fullmatch(r"[-+]?[0-9]+(?:\.[0-9]+)?", s)
    if m_num:
        try:
            return float(m_num.group(0))
        except ValueError:
            return None
    return None


def extract_math_prediction(text: str) -> tuple[float | None, str | None, bool, bool]:
    """Return `(numeric_val, raw_str, has_clean_format, has_intermediate_step)`."""
    has_step = bool(re.search(r"[0-9]+\s*[+\-*/×÷=]\s*[0-9]+", text))
    boxed = extract_last_boxed(text)
    if boxed is not None:
        return parse_numeric_expr(boxed), boxed, True, has_step
    m_hash = re.search(r"####\s*\$?\s*([-+]?[0-9][0-9,]*(?:\.[0-9]+)?)", text)
    if m_hash:
        raw = m_hash.group(1)
        return parse_numeric_expr(raw), raw, True, has_step
    nums = re.findall(r"[-+]?[0-9][0-9,]*(?:\.[0-9]+)?", text)
    if nums:
        raw = nums[-1]
        return parse_numeric_expr(raw), raw, False, has_step
    return None, None, False, has_step


def verify_math_answer(
    text: str,
    gold: float | str,
    is_truncated: bool,
    *,
    gold_str: str | None = None,
) -> float:
    """Strict verifiable binary reward (supports both GSM8K numeric & MATH-500 symbolic/numeric answers)."""
    if is_truncated:
        return 0.0
    pred_num, pred_raw, _, _ = extract_math_prediction(text)
    if isinstance(gold, (int, float)) and not math.isnan(float(gold)):
        if pred_num is not None and abs(pred_num - float(gold)) <= 1e-4 * max(1.0, abs(float(gold))):
            return 1.0
    g_str = gold_str if gold_str is not None else (str(gold) if isinstance(gold, str) else None)
    if g_str is not None and pred_raw is not None:
        g_num = parse_numeric_expr(g_str)
        if g_num is not None and pred_num is not None:
            if abs(pred_num - g_num) <= 1e-4 * max(1.0, abs(g_num)):
                return 1.0
        if normalize_latex_answer(pred_raw) == normalize_latex_answer(g_str):
            return 1.0
    return 0.0


def score_binary_and_4tier(
    text: str,
    gold: float | str,
    rlen: int,
    is_truncated: bool,
    *,
    concise_thresh: int = 224,
    gold_str: str | None = None,
) -> tuple[float, float, int]:
    """Deterministic verifiable binary & 4-tier graded math rubric `{0.0, 0.25, 0.60, 1.00}`."""
    pred_num, pred_raw, clean_fmt, has_step = extract_math_prediction(text)
    correct = verify_math_answer(text, gold, is_truncated, gold_str=gold_str) > 0.5
    if correct:
        if clean_fmt and rlen <= concise_thresh:
            return 1.0, 1.0, 3
        return 1.0, 0.60, 2
    if (not is_truncated) and clean_fmt and has_step:
        return 0.0, 0.25, 1
    return 0.0, 0.0, 0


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


def _synthetic_math_fallback(n: int, seed: int, prefix: str = "synth") -> list[dict[str, Any]]:
    rng = random.Random(seed)
    items: list[dict[str, Any]] = []
    for i in range(n):
        a = rng.randint(14, 89)
        b = rng.randint(12, 47)
        c = rng.randint(5, 29)
        d = rng.randint(2, 9)
        mode = i % 3
        if mode == 0:
            q = (
                f"A factory builds {a} crates each day for {b} days. Each crate holds {d} motors. "
                f"On the final day, {c * d} motors fail inspection and are discarded, and the remaining "
                f"motors are packed into boxes of {d}. How many full boxes are shipped?"
            )
            gold = float(a * b - c)
        elif mode == 1:
            q = (
                f"Elena buys {a} shares at ${b} each and {c} bonds at ${d * 10} each. "
                f"After one year, each share gains ${d} and each bond pays ${b // 2} interest. "
                f"What is the total final value of her portfolio in dollars?"
            )
            gold = float(a * (b + d) + c * (d * 10 + (b // 2)))
        else:
            q = (
                f"Two trains start {a * d * 10} miles apart traveling toward each other at {a} mph and {b} mph. "
                f"After {d} hours, how many miles apart are they?"
            )
            gold = float(abs(a * d * 10 - (a + b) * d))
        items.append(
            {
                "id": f"{prefix}_{i}",
                "question": q,
                "gold": gold,
                "gold_str": str(int(gold)),
                "solution": f"Step 1: compute carefully. Final answer: \\boxed{{{int(gold)}}}",
                "source": f"{prefix}_fallback",
            }
        )
    return items


def load_gsm8k_datasets(
    tokenizer: Any,
    n_train: int,
    n_eval: int,
    *,
    seed: int = 42,
    top_quartile_long: bool = False,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Load `openai/gsm8k` train & test splits (optional top-quartile multi-step long filter)."""
    rng = random.Random(seed)
    tr: list[dict[str, Any]] = []
    ev: list[dict[str, Any]] = []
    try:
        from datasets import load_dataset  # type: ignore[import-not-found]

        ds_tr = load_dataset("openai/gsm8k", "main", split="train")
        raw_tr = []
        for idx, row in enumerate(ds_tr):
            ans = str(row["answer"])
            g = extract_gsm8k_gold(ans)
            if g is not None:
                raw_tr.append(
                    {
                        "id": f"gsm8k_tr_{idx}",
                        "question": str(row["question"]).strip(),
                        "gold": g,
                        "gold_str": str(int(g)) if float(g).is_integer() else str(g),
                        "solution": ans,
                        "ans_chars": len(ans),
                        "source": "openai/gsm8k:train",
                    }
                )
        if top_quartile_long:
            raw_tr.sort(key=lambda r: r["ans_chars"], reverse=True)
            pool = raw_tr[: max(n_train, len(raw_tr) // 4)]
        else:
            pool = raw_tr
        rng.shuffle(pool)
        tr = pool[:n_train]

        ds_ev = load_dataset("openai/gsm8k", "main", split="test")
        raw_ev = []
        for idx, row in enumerate(ds_ev):
            ans = str(row["answer"])
            g = extract_gsm8k_gold(ans)
            if g is not None:
                raw_ev.append(
                    {
                        "id": f"gsm8k_ev_{idx}",
                        "question": str(row["question"]).strip(),
                        "gold": g,
                        "gold_str": str(int(g)) if float(g).is_integer() else str(g),
                        "solution": ans,
                        "ans_chars": len(ans),
                        "source": "openai/gsm8k:test",
                    }
                )
        if top_quartile_long:
            raw_ev.sort(key=lambda r: r["ans_chars"], reverse=True)
            ev_pool = raw_ev[: max(n_eval * 2, len(raw_ev) // 3)]
        else:
            ev_pool = raw_ev
        rng.shuffle(ev_pool)
        ev = ev_pool[:n_eval]
    except Exception as exc:
        print(f"[WARN] load_dataset('openai/gsm8k') failed ({exc}); using synthetic fallback.", flush=True)

    if len(tr) < n_train:
        tr.extend(_synthetic_math_fallback(n_train - len(tr), seed + 17, prefix="gsm_tr_syn"))
    if len(ev) < n_eval:
        ev.extend(_synthetic_math_fallback(n_eval - len(ev), seed + 31, prefix="gsm_ev_syn"))

    for rec in tr:
        rec["prompt"] = format_prompt_chat(tokenizer, rec["question"])
    for rec in ev:
        rec["prompt"] = format_prompt_chat(tokenizer, rec["question"])
    return tr[:n_train], ev[:n_eval]


def load_math_hard_datasets(
    tokenizer: Any,
    n_train: int,
    n_eval: int,
    *,
    seed: int = 42,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Load `HuggingFaceH4/MATH-500` Level 3-5 (tests `c_L > c_S` D3 regime), with GSM8K top-quartile fallback."""
    rng = random.Random(seed)
    tr: list[dict[str, Any]] = []
    ev: list[dict[str, Any]] = []

    try:
        from datasets import load_dataset  # type: ignore[import-not-found]

        ds = load_dataset("HuggingFaceH4/MATH-500", split="test")
        hard_items: list[dict[str, Any]] = []
        for idx, row in enumerate(ds):
            lvl = int(row.get("level", 3))
            if lvl < 3:
                continue
            ans_str = str(row.get("answer", "")).strip()
            g_num = parse_numeric_expr(ans_str)
            hard_items.append(
                {
                    "id": f"math500_l{lvl}_{idx}",
                    "question": str(row["problem"]).strip(),
                    "gold": g_num if g_num is not None else float("nan"),
                    "gold_str": ans_str,
                    "solution": str(row.get("solution", "")),
                    "level": lvl,
                    "source": "HuggingFaceH4/MATH-500:L3-5",
                }
            )
        rng.shuffle(hard_items)
        if len(hard_items) >= n_eval + 32:
            ev = hard_items[:n_eval]
            tr_math = hard_items[n_eval:]
            # Cycle MATH-500 Level 3-5 train items cleanly if more unique prompts requested
            tr = list(tr_math)
            if len(tr) < n_train:
                gsm_tr, _ = load_gsm8k_datasets(tokenizer, n_train=n_train - len(tr), n_eval=8, seed=seed + 7, top_quartile_long=True)
                # Interleave MATH-500 hard items heavily with GSM8K top-quartile multi-step prompts
                tr.extend(gsm_tr)
                rng.shuffle(tr)
        else:
            print(
                f"[WARN] MATH-500 Level 3-5 had only {len(hard_items)} rows; falling back to GSM8K top-quartile.",
                flush=True,
            )
    except Exception as exc:
        print(f"[WARN] load_dataset('HuggingFaceH4/MATH-500') failed ({exc}); using GSM8K top-quartile long.", flush=True)

    if len(ev) < n_eval or len(tr) < n_train:
        gsm_tr, gsm_ev = load_gsm8k_datasets(
            tokenizer, n_train=n_train, n_eval=n_eval, seed=seed + 13, top_quartile_long=True
        )
        if len(tr) < n_train:
            tr.extend(gsm_tr[: n_train - len(tr)])
        if len(ev) < n_eval:
            ev.extend(gsm_ev[: n_eval - len(ev)])

    for rec in tr:
        if "prompt" not in rec:
            rec["prompt"] = format_prompt_chat(tokenizer, rec["question"])
    for rec in ev:
        if "prompt" not in rec:
            rec["prompt"] = format_prompt_chat(tokenizer, rec["question"])
    return tr[:n_train], ev[:n_eval]
