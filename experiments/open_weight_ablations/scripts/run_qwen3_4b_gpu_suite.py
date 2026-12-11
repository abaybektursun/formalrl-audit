#!/usr/bin/env python3
"""Unified Zero-Waste Open-Weight GPU Verification Suite for FormalRL-Audit (Paper P6).

Runs three tightly packed, zero-OOM, real-autograd neural validations on `Qwen/Qwen3-4B-Base`
(or a compact 2-layer causal Transformer in `--cpu-smoke` mode for $0 pre-launch verification):

  Part 1 — Frozen-Checkpoint Multi-Layer Neural Gradient Oracle (Real GSM8K Rollouts):
    Generates `G_total = 48` real verifiable math CoT rollouts per prompt across `64` GSM8K
    prompts (`3,072` completions), caches bottom frozen hidden states once, and runs exact
    PyTorch autograd backward passes through the top 2 Transformer blocks + RMSNorm + `lm_head`
    (~490M real parameters!) on `M = 8` independent `G = 4` replicates against an independent
    `G_oracle = 16` LOO reference gradient — comparing Binary `{0,1}` vs Graded `{0,0.49,2,10}`,
    BF16-RTN vs Keyed-SR (plus real `down_proj` BF16 washout), Naive ALP vs THM-E9 Theorem LP,
    Literal ExGRPO mixed-group `W(o*)` vs Decoupled-Baseline, AR3PO/Clip-Cov vs THM-E13
    `budget_gate`, and EBPO/Zeng JS vs EWS v2.2.

  Part 2 — Direct 3D Neural Parameter-Space Curl & Frobenius Helicity Probe (`W10_1` Pullback):
    Evaluates exact Jacobian `dω` and Frobenius 3-form `ω ∧ dω` along 3 orthogonal principal
    weight directions in `lm_head.weight` directly on `Qwen3-4B-Base`'s real multi-prompt
    completion log-probabilities for Exact LOO, GRPO-std (Binary vs Graded `G=2,3,4`),
    BF16-RTN vs Keyed-SR, and Naive ALP vs THM-E9 Theorem LP.

  Part 3 — Paired Live On-Policy RLVR LoRA Training Ablations (`Qwen3-4B-Base`):
    Runs matched-seed, matched-prompt-order on-policy (`ppo_epochs=1`, Dr. GRPO constant-length
    loss normalization) LoRA (`r=16`) training arms on real GSM8K:
      (A) Graded Safe-vs-Fast: `GRPO-std (Bessel)` vs `Exact LOO (Dr. GRPO)`
      (B) Length-Penalized (`β=0.5`): `Naive ALP` vs `THM-E9 Theorem LP` (tracking `(J_t, L_t)`
          phase-plane trajectory, signed Green's-theorem loop area `A_loop`, and `U_LP`).
"""

from __future__ import annotations

import argparse
import copy
import gc
import json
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

_SCRIPT_DIR = Path(__file__).resolve().parent
_ABLATION_ROOT = _SCRIPT_DIR.parent
_REPO_ROOT = _ABLATION_ROOT.parent.parent
for _p in (str(_REPO_ROOT), str(_ABLATION_ROOT)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from rl_audit.curl_probe import _sr16_expected_bf16  # noqa: E402
from rl_audit.fixes import keyed_sr_fp32_to_bf16  # noqa: E402
from rl_audit.torch_probe import keyed_sr_fp32_to_bf16_torch  # noqa: E402
from rewards.graded_verifiers import (  # noqa: E402
    ar3po_graded_advantage,
    bf16_rtn_loo_advantage,
    budget_gate_advantage,
    clip_cov_mask_advantage,
    ebpo_shrinkage_advantage,
    ews_v22_shrinkage_advantage,
    exact_loo_advantage,
    grpo_std_advantage,
    keyed_sr_loo_advantage,
    naive_loo_alp_advantage,
    thm_e9_lp_advantage,
    zeng_js_advantage,
)


# ===========================================================================
# 1. Real GSM8K Verifiable Math Prompts & Deterministic Dual Verifiers
# ===========================================================================

FEW_SHOT_PREFIX = (
    "Solve each math problem step by step and put ONLY the final numeric answer after ####.\n\n"
    "Question: Natalia sold clips to 48 of her friends in April, and then she sold half as many clips in May. "
    "How many clips did Natalia sell altogether in April and May?\n"
    "Answer: Natalia sold 48/2 = 24 clips in May. Altogether she sold 48 + 24 = 72 clips.\n#### 72\n\n"
    "Question: Weng earns $12 an hour for babysitting. Yesterday, she just did 50 minutes of babysitting. "
    "How much did she earn?\n"
    "Answer: Weng earns 12/60 = $0.20 per minute. For 50 minutes she earned 50 * 0.20 = $10.\n#### 10\n\n"
)


def _extract_gsm8k_gold(answer_str: str) -> float | None:
    m = re.search(r"####\s*([-+]?[0-9][0-9,]*(?:\.[0-9]+)?)", answer_str)
    if not m:
        return None
    return float(m.group(1).replace(",", ""))


def extract_pred_number(text: str) -> tuple[float | None, bool]:
    """Extract numeric final answer and whether clean `####` or `\\boxed{}` formatting was used."""
    # Stop at next "Question:" if base model continues generating
    cut = text.split("\nQuestion:")[0]
    m_hash = re.search(r"####\s*\$?\s*([-+]?[0-9][0-9,]*(?:\.[0-9]+)?)", cut)
    if m_hash:
        try:
            return float(m_hash.group(1).replace(",", "")), True
        except ValueError:
            pass
    m_box = re.search(r"\\boxed\{\s*\$?\s*([-+]?[0-9][0-9,]*(?:\.[0-9]+)?)\s*\}", cut)
    if m_box:
        try:
            return float(m_box.group(1).replace(",", "")), True
        except ValueError:
            pass
    nums = re.findall(r"[-+]?[0-9][0-9,]*(?:\.[0-9]+)?", cut)
    if nums:
        try:
            return float(nums[-1].replace(",", "")), False
        except ValueError:
            pass
    return None, False


def score_completion_dual(
    text: str,
    gold: float,
    n_tokens: int,
    *,
    fast_thresh: int = 80,
    med_thresh: int = 140,
) -> tuple[float, float]:
    """Deterministic prompt-independent dual verifier: `(r_binary, r_graded)` on `{0, 0.49, 2.0, 10.0}`."""
    pred, clean_fmt = extract_pred_number(text)
    if pred is None or abs(pred - gold) > 1e-4:
        return 0.0, 0.0
    if clean_fmt and n_tokens <= fast_thresh:
        return 1.0, 10.0
    if clean_fmt and n_tokens <= med_thresh:
        return 1.0, 2.0
    return 1.0, 0.49


def load_gsm8k_prompts(n_total: int = 240, seed: int = 42) -> list[dict[str, Any]]:
    """Load real `openai/gsm8k` problems via `datasets` or HF parquet, with deterministic fallback."""
    rng = random.Random(seed)
    items: list[dict[str, Any]] = []
    try:
        from datasets import load_dataset  # type: ignore[import-not-found]

        ds = load_dataset("openai/gsm8k", "main", split="test")
        for idx, row in enumerate(ds):
            gold = _extract_gsm8k_gold(str(row["answer"]))
            if gold is not None:
                q = str(row["question"]).strip()
                items.append(
                    {
                        "id": f"gsm8k_test_{idx}",
                        "question": q,
                        "prompt": f"{FEW_SHOT_PREFIX}Question: {q}\nAnswer:",
                        "gold": gold,
                        "source": "openai/gsm8k:test",
                    }
                )
    except Exception as exc:
        print(f"[WARN] datasets gsm8k load failed ({exc}); using deterministic synthetic math fallback.", flush=True)

    if len(items) < n_total:
        # Built-in deterministic multi-step arithmetic word problems (always verifiable)
        for idx in range(n_total - len(items)):
            a = rng.randint(12, 95)
            b = rng.randint(3, 18)
            c = rng.randint(5, 40)
            mode = idx % 3
            if mode == 0:
                q = f"A workshop packs {a} boxes with {b} bolts each, then removes {c} defective bolts. How many good bolts remain?"
                gold = float(a * b - c)
            elif mode == 1:
                q = f"Maya buys {b} notebooks at ${a} each and receives a ${c} discount on the total. How many dollars does she pay?"
                gold = float(a * b - c)
            else:
                q = f"A baker makes {a} trays of {b} rolls and bakes {c} extra rolls. How many rolls are there in total?"
                gold = float(a * b + c)
            items.append(
                {
                    "id": f"arith_{idx}",
                    "question": q,
                    "prompt": f"{FEW_SHOT_PREFIX}Question: {q}\nAnswer:",
                    "gold": gold,
                    "source": "synthetic_arith",
                }
            )

    rng.shuffle(items)
    return items[:n_total]


# ===========================================================================
# 2. Compact TinyCausalLM + Minimal LoRA Wrapper (Zero External PEFT Dep!)
# ===========================================================================


class LoRALinear(nn.Module):
    """Self-contained zero-dependency LoRA adapter wrapping any `nn.Linear`."""

    def __init__(self, base: nn.Linear, r: int = 16, alpha: float = 32.0) -> None:
        super().__init__()
        self.base = base
        for p in self.base.parameters():
            p.requires_grad_(False)
        self.r = r
        self.scaling = alpha / float(r)
        dev = base.weight.device
        dtype = torch.float32
        self.lora_A = nn.Parameter(torch.empty((r, base.in_features), device=dev, dtype=dtype))
        self.lora_B = nn.Parameter(torch.zeros((base.out_features, r), device=dev, dtype=dtype))
        nn.init.kaiming_uniform_(self.lora_A, a=math.sqrt(5))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.base(x)
        x_f = x.to(self.lora_A.dtype)
        delta = F.linear(F.linear(x_f, self.lora_A), self.lora_B) * self.scaling
        return out + delta.to(out.dtype)


def inject_lora(model: nn.Module, target_suffixes: tuple[str, ...], r: int = 16, alpha: float = 32.0) -> list[nn.Parameter]:
    """Replace matching `nn.Linear` submodules with `LoRALinear` and return trainable params."""
    for p in model.parameters():
        p.requires_grad_(False)
    trainable: list[nn.Parameter] = []
    targets: list[tuple[nn.Module, str, nn.Linear]] = []
    for name, module in model.named_modules():
        for child_name, child in module.named_children():
            full = f"{name}.{child_name}" if name else child_name
            if isinstance(child, nn.Linear) and any(full.endswith(s) for s in target_suffixes):
                targets.append((module, child_name, child))
    for parent, cname, linear in targets:
        wrapped = LoRALinear(linear, r=r, alpha=alpha)
        setattr(parent, cname, wrapped)
        trainable.extend([wrapped.lora_A, wrapped.lora_B])
    return trainable


def snapshot_lora_state(params: list[nn.Parameter]) -> list[torch.Tensor]:
    return [p.detach().clone() for p in params]


def restore_lora_state(params: list[nn.Parameter], snap: list[torch.Tensor]) -> None:
    with torch.no_grad():
        for p, s in zip(params, snap):
            p.copy_(s)


class TinySmokeLM(nn.Module):
    """Minimal HF-compatible CausalLM (with `.model.layers`, `.model.norm`, `.lm_head`) for `--cpu-smoke`."""

    class _Block(nn.Module):
        def __init__(self, d: int) -> None:
            super().__init__()
            self.norm1 = nn.LayerNorm(d)
            self.q_proj = nn.Linear(d, d, bias=False)
            self.v_proj = nn.Linear(d, d, bias=False)
            self.o_proj = nn.Linear(d, d, bias=False)
            self.norm2 = nn.LayerNorm(d)
            self.up_proj = nn.Linear(d, d * 2, bias=False)
            self.down_proj = nn.Linear(d * 2, d, bias=False)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            h = self.norm1(x)
            # Causal running mean attention proxy (fast on CPU)
            q = self.q_proj(h)
            v = self.v_proj(h)
            t = x.shape[1]
            mask = torch.tril(torch.ones((t, t), device=x.device, dtype=x.dtype))
            att = torch.softmax(torch.matmul(q, q.transpose(-1, -2)) / math.sqrt(x.shape[-1]) + (1.0 - mask) * -1e4, dim=-1)
            x = x + self.o_proj(torch.matmul(att, v))
            h2 = self.norm2(x)
            x = x + self.down_proj(F.silu(self.up_proj(h2)))
            return x

    class _Backbone(nn.Module):
        def __init__(self, vocab: int, d: int, n_layers: int, max_len: int) -> None:
            super().__init__()
            self.embed_tokens = nn.Embedding(vocab, d)
            self.pos_emb = nn.Embedding(max_len, d)
            self.layers = nn.ModuleList([TinySmokeLM._Block(d) for _ in range(n_layers)])
            self.norm = nn.LayerNorm(d)

    def __init__(self, vocab: int = 32, d: int = 32, n_layers: int = 4, max_len: int = 128) -> None:
        super().__init__()
        self.vocab_size = vocab
        self.d_model = d
        self.model = TinySmokeLM._Backbone(vocab, d, n_layers, max_len)
        self.lm_head = nn.Linear(d, vocab, bias=False)

    def forward_logits(self, input_ids: torch.Tensor) -> torch.Tensor:
        t = input_ids.shape[1]
        pos = torch.arange(t, device=input_ids.device).unsqueeze(0)
        h = self.model.embed_tokens(input_ids) + self.model.pos_emb(pos)
        for blk in self.model.layers:
            h = blk(h)
        return self.lm_head(self.model.norm(h))

    def forward_bottom(self, input_ids: torch.Tensor, n_top: int = 2) -> torch.Tensor:
        t = input_ids.shape[1]
        pos = torch.arange(t, device=input_ids.device).unsqueeze(0)
        h = self.model.embed_tokens(input_ids) + self.model.pos_emb(pos)
        for blk in self.model.layers[:-n_top]:
            h = blk(h)
        return h

    def forward_top(self, h_in: torch.Tensor, n_top: int = 2) -> torch.Tensor:
        h = h_in
        for blk in self.model.layers[-n_top:]:
            h = blk(h)
        return self.lm_head(self.model.norm(h))


# ===========================================================================
# 3. Token-Level Exact Score Energy & Literal ExGRPO / Decoupled Advantages
# ===========================================================================


def token_logp_ent_energy(logits: torch.Tensor, targets: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Exact token log-prob, Shannon entropy `H_t`, and cancellation-free score energy `W_t = |s_t|^2`."""
    z = logits.to(torch.float32)
    log_p = F.log_softmax(z, dim=-1)
    p = log_p.exp()
    idx = targets.unsqueeze(-1)
    logp_t = log_p.gather(-1, idx).squeeze(-1)
    ent_t = -(p * log_p).sum(dim=-1)
    p_t = p.gather(-1, idx).squeeze(-1)
    sum_p2 = (p * p).sum(dim=-1)
    # Exact identity: (1 - p_t)^2 + (sum_z p_z^2 - p_t^2) = 1 - 2 p_t + sum_z p_z^2
    w_t = (1.0 - p_t).clamp(min=0.0).pow(2) + (sum_p2 - p_t * p_t).clamp(min=0.0)
    return logp_t, ent_t, w_t


def literal_exgrpo_mixed_advantages(
    rewards_fresh: list[float],
    stale_reward: float,
    stale_is_weight: float,
    *,
    eps: float = 1e-6,
    decoupled: bool = False,
) -> tuple[float, list[float]]:
    """Literal ExGRPO mixed-group estimator `(W(o*) A(o*, G), [A(o_i, G)])` vs decoupled LOO fix (`W10_4`).

    Returns `(replayed_effective_weight, fresh_weights)` matching `G_exp = (1/K)(W(o*)A_0 + sum_{i=1}^{K-1} A_i)`.
    """
    if not decoupled:
        group = [stale_reward] + list(rewards_fresh)
        advs = grpo_std_advantage(group, eps=eps)
        return float(stale_is_weight * advs[0]), [float(a) for a in advs[1:]]
    # Decoupled baseline fix (`W10_4.M4_5`): fresh members use ONLY fresh LOO peers;
    # replayed member uses independent fresh mean baseline!
    fresh_advs = exact_loo_advantage(rewards_fresh) if len(rewards_fresh) >= 2 else [0.0 for _ in rewards_fresh]
    fresh_mean = float(np.mean(rewards_fresh)) if rewards_fresh else 0.0
    rep_adv = float(stale_is_weight * (stale_reward - fresh_mean))
    return rep_adv, [float(a) for a in fresh_advs]


def green_loop_area(j_traj: list[float], l_traj: list[float]) -> float:
    """Signed Green's-theorem enclosed loop area in the `(J, L)` phase plane."""
    if len(j_traj) < 3:
        return 0.0
    j = np.asarray(j_traj, dtype=np.float64)
    l = np.asarray(l_traj, dtype=np.float64)
    jc = j - j.mean()
    lc = l - l.mean()
    dj = np.diff(j)
    dl = np.diff(l)
    return float(0.5 * np.sum(jc[:-1] * dl - lc[:-1] * dj))


def cosine_sim(a: torch.Tensor, b: torch.Tensor) -> float:
    na = float(a.norm().item())
    nb = float(b.norm().item())
    if na == 0.0 or nb == 0.0:
        return 0.0
    return float(torch.dot(a, b).item() / (na * nb))


# ===========================================================================
# 4. HF Model Top-K-Layer Fast Exact Autograd Helper (Zero OOM!)
# ===========================================================================


class TopBlocksWrapper:
    """Caches frozen bottom hidden states once and executes exact PyTorch autograd on the top `n_top` blocks + `lm_head`."""

    def __init__(self, model: nn.Module, n_top: int = 2, is_tiny: bool = False) -> None:
        self.model = model
        self.n_top = n_top
        self.is_tiny = is_tiny
        for p in self.model.parameters():
            p.requires_grad_(False)
        self.top_params: list[nn.Parameter] = []
        for blk in self.model.model.layers[-n_top:]:
            for p in blk.parameters():
                p.requires_grad_(True)
                self.top_params.append(p)
        for p in self.model.model.norm.parameters():
            p.requires_grad_(True)
            self.top_params.append(p)
        for p in self.model.lm_head.parameters():
            p.requires_grad_(True)
            self.top_params.append(p)
        self.param_count = sum(p.numel() for p in self.top_params)

    def _run_bottom_and_meta(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, Any]:
        """Run bottom frozen layers once under `no_grad()`, returning `(h_base, logits, position_embeddings)`."""
        with torch.no_grad():
            if self.is_tiny:
                h_base = self.model.forward_bottom(input_ids, n_top=self.n_top)
                logits = self.model.forward_top(h_base, n_top=self.n_top)
                return h_base, logits, None

            backbone = self.model.model
            bsz, seqlen = input_ids.shape
            dev = input_ids.device
            # Use HF model's own forward for 100% version-proof hidden states & logits!
            out_full = self.model(
                input_ids=input_ids,
                attention_mask=attention_mask,
                output_hidden_states=True,
                use_cache=False,
            )
            h_base = out_full.hidden_states[-self.n_top - 1].detach()
            logits = out_full.logits.detach()
            pos_ids = torch.arange(seqlen, device=dev).unsqueeze(0).expand(bsz, seqlen)
            cache_pos = torch.arange(seqlen, device=dev)
            pos_emb = backbone.rotary_emb(h_base, pos_ids) if hasattr(backbone, "rotary_emb") else None
            # Build 4D causal+padding mask matching HF SDPA (handles both left and right padding cleanly)
            min_val = torch.finfo(h_base.dtype).min
            causal = torch.triu(torch.full((seqlen, seqlen), min_val, device=dev, dtype=h_base.dtype), diagonal=1)
            causal_4d = causal.unsqueeze(0).unsqueeze(0).expand(bsz, 1, seqlen, seqlen)
            pad_mask = (1.0 - attention_mask.to(h_base.dtype)).unsqueeze(1).unsqueeze(2) * min_val
            mask_4d = torch.minimum(causal_4d, pad_mask)
            return h_base, logits, (pos_ids, cache_pos, pos_emb, mask_4d)

    def exact_weighted_grad(
        self,
        h_chunks: list[torch.Tensor],
        target_chunks: list[torch.Tensor],
        resp_mask_chunks: list[torch.Tensor],
        weight_chunks: list[torch.Tensor],
        meta_chunks: list[Any],
        denom: float,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        """Compute exact FP32 autograd vector over all `top_params` (plus separate `down_proj` grad tensor)."""
        for p in self.top_params:
            p.grad = None

        for h_b, tgt_b, rmask_b, w_b, meta_b in zip(h_chunks, target_chunks, resp_mask_chunks, weight_chunks, meta_chunks):
            if float(w_b.abs().max().item()) == 0.0:
                continue
            dev = self.top_params[0].device
            h_in = h_b.to(dev)
            tgt = tgt_b.to(dev)
            rmask = rmask_b.to(dev)
            w = w_b.to(dev)
            if self.is_tiny:
                logits = self.model.forward_top(h_in, n_top=self.n_top)
            else:
                pos_ids, cache_pos, pos_emb, mask_4d = meta_b
                pos_ids = pos_ids.to(dev)
                cache_pos = cache_pos.to(dev)
                pos_emb = tuple(t.to(dev) for t in pos_emb) if isinstance(pos_emb, tuple) else (pos_emb.to(dev) if pos_emb is not None else None)
                mask_4d = mask_4d.to(dev)
                h_cur = h_in
                for layer in self.model.model.layers[-self.n_top :]:
                    layer_out = layer(
                        h_cur,
                        attention_mask=mask_4d,
                        position_ids=pos_ids,
                        position_embeddings=pos_emb,
                        cache_position=cache_pos,
                    )
                    h_cur = layer_out[0] if isinstance(layer_out, tuple) else layer_out
                logits = self.model.lm_head(self.model.model.norm(h_cur))

            # Shift logits[:, :-1] -> predict targets[:, 1:]
            log_p = F.log_softmax(logits[:, :-1, :].float(), dim=-1)
            tok_lp = log_p.gather(-1, tgt[:, 1:].unsqueeze(-1)).squeeze(-1)
            # w can be (B,) sequence weights or (B, T-1) token weights
            if w.ndim == 1:
                loss = (tok_lp * rmask.float() * w.float().unsqueeze(-1)).sum() / float(denom)
            else:
                loss = (tok_lp * rmask.float() * w.float()).sum() / float(denom)
            loss.backward()

        flat_parts = []
        for p in self.top_params:
            if p.grad is None:
                flat_parts.append(torch.zeros(p.numel(), dtype=torch.float32, device="cpu"))
            else:
                flat_parts.append(p.grad.detach().float().reshape(-1).cpu())

        down_grad = None
        last_blk = self.model.model.layers[-1]
        if hasattr(last_blk, "mlp") and hasattr(last_blk.mlp, "down_proj") and last_blk.mlp.down_proj.weight.grad is not None:
            down_grad = last_blk.mlp.down_proj.weight.grad.detach().float().cpu().clone()
        elif hasattr(last_blk, "down_proj") and last_blk.down_proj.weight.grad is not None:
            down_grad = last_blk.down_proj.weight.grad.detach().float().cpu().clone()

        for p in self.top_params:
            p.grad = None
        return torch.cat(flat_parts, dim=0), down_grad


# ===========================================================================
# 5. Part 1: Frozen-Checkpoint Multi-Layer Neural Oracle Probe
# ===========================================================================


def run_part1_frozen_oracle(
    model: nn.Module,
    tokenizer: Any,
    prompts: list[dict[str, Any]],
    *,
    device: torch.device,
    is_tiny: bool,
    n_prompts: int = 48,
    g_oracle: int = 16,
    m_replicates: int = 8,
    g_eval: int = 4,
    max_new_tokens: int = 224,
    gen_batch_size: int = 64,
    alp_beta: float = 0.5,
    seed: int = 42,
) -> dict[str, Any]:
    t0 = time.perf_counter()
    g_total = g_oracle + m_replicates * g_eval
    prompts_use = prompts[:n_prompts]
    top = TopBlocksWrapper(model, n_top=2, is_tiny=is_tiny)

    print(
        f"[Part 1] Generating {n_prompts} prompts x {g_total} rollouts = {n_prompts * g_total} completions "
        f"(top-2 blocks + lm_head = {top.param_count:,} exact neural params)...",
        flush=True,
    )

    all_ids: list[torch.Tensor] = []
    all_attn: list[torch.Tensor] = []
    all_rmask: list[torch.Tensor] = []
    all_r_bin: list[float] = []
    all_r_grad: list[float] = []
    all_len_norm: list[float] = []
    all_energies: list[float] = []
    all_tok_lp: list[torch.Tensor] = []
    all_tok_ent: list[torch.Tensor] = []
    all_tok_en: list[torch.Tensor] = []
    all_stale_logp_diff: list[float] = []  # log pi_theta(y) - log pi_stale(y) for literal ExGRPO W(o*)

    # Cached bottom states per prompt (kept in BF16 on CPU to guarantee zero OOM even on 24GB GPUs!)
    h_chunks_all: list[torch.Tensor] = []
    tgt_chunks_all: list[torch.Tensor] = []
    rmask_chunks_all: list[torch.Tensor] = []
    meta_chunks_all: list[Any] = []
    chunk_ranges: list[tuple[int, int]] = []

    torch.manual_seed(seed)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(seed)

    cur_idx = 0
    for q, rec in enumerate(prompts_use):
        if is_tiny:
            rng_cpu = torch.Generator(device="cpu").manual_seed(seed + q * 97)
            p_len = 6
            p_ids = torch.randint(0, model.vocab_size, (1, p_len), generator=rng_cpu, device=device)
            cur = p_ids.repeat(g_total, 1)
            with torch.no_grad():
                for _ in range(max_new_tokens):
                    lg = model.forward_logits(cur)[:, -1, :]
                    nxt = torch.multinomial(F.softmax(lg, dim=-1), num_samples=1)
                    cur = torch.cat([cur, nxt], dim=1)
            gen_ids = cur
            attn = torch.ones_like(gen_ids)
            eos_id = -1
        else:
            enc = tokenizer(rec["prompt"], return_tensors="pt").to(device)
            p_len = int(enc["input_ids"].shape[1])
            gen_parts = []
            with torch.no_grad():
                rem = g_total
                while rem > 0:
                    bs = min(gen_batch_size, rem)
                    out_g = model.generate(
                        **enc,
                        do_sample=True,
                        temperature=0.8,
                        top_p=0.95,
                        max_new_tokens=max_new_tokens,
                        num_return_sequences=bs,
                        pad_token_id=tokenizer.pad_token_id,
                        eos_token_id=tokenizer.eos_token_id,
                    )
                    gen_parts.append(out_g)
                    rem -= bs
            # Pad generated parts to common max length for this prompt
            max_l = max(gp.shape[1] for gp in gen_parts)
            padded = []
            for gp in gen_parts:
                if gp.shape[1] < max_l:
                    pad_t = torch.full((gp.shape[0], max_l - gp.shape[1]), tokenizer.pad_token_id, dtype=gp.dtype, device=device)
                    gp = torch.cat([gp, pad_t], dim=1)
                padded.append(gp)
            gen_ids = torch.cat(padded, dim=0)
            eos_id = tokenizer.eos_token_id
            attn = (gen_ids != tokenizer.pad_token_id).long()
            attn[:, :p_len] = 1

        seq_len = gen_ids.shape[1]
        # Build response mask aligned with shifted target `gen_ids[:, 1:]` (shape `(g_total, seq_len - 1)`)
        rmask = torch.zeros((g_total, seq_len - 1), dtype=torch.float32, device=device)
        resp_lens = []
        for g in range(g_total):
            resp_toks = gen_ids[g, p_len:]
            if not is_tiny and eos_id is not None:
                eos_pos = (resp_toks == eos_id).nonzero(as_tuple=False)
                rlen = int(eos_pos[0].item()) + 1 if eos_pos.numel() > 0 else int((resp_toks != tokenizer.pad_token_id).sum().item())
            else:
                rlen = int(resp_toks.numel())
            rlen = max(1, min(rlen, seq_len - p_len))
            rmask[g, p_len - 1 : p_len - 1 + rlen] = 1.0
            resp_lens.append(rlen)

        # Forward pass in mini-batches through bottom frozen layers -> cache `h_base` + compute exact token stats
        sub_bs = min(24, g_total) if not is_tiny else g_total
        for s0 in range(0, g_total, sub_bs):
            s1 = min(g_total, s0 + sub_bs)
            ids_s = gen_ids[s0:s1]
            att_s = attn[s0:s1]
            rm_s = rmask[s0:s1]
            h_b, logits_s, meta_s = top._run_bottom_and_meta(ids_s, att_s)

            # Compute exact token logp, entropy, score energy on shifted response tokens
            lp_t, ent_t, en_t = token_logp_ent_energy(logits_s[:, :-1, :], ids_s[:, 1:])
            # Stale reference policy logp at temperature T_stale = 1.25 (genuine shifted-temperature policy!)
            lp_stale_t = F.log_softmax(logits_s[:, :-1, :].float() / 1.25, dim=-1).gather(-1, ids_s[:, 1:].unsqueeze(-1)).squeeze(-1)

            for loc in range(s1 - s0):
                g_abs = s0 + loc
                m_loc = rm_s[loc] > 0.5
                rlen = resp_lens[g_abs]
                if is_tiny:
                    t0_v = int(ids_s[loc, p_len].item())
                    t1_v = int(ids_s[loc, min(p_len + 1, seq_len - 1)].item())
                    if t0_v < 3:
                        rb, rg = 1.0, 10.0
                    elif t0_v < 8:
                        rb, rg = 1.0, 2.0
                    elif t0_v < 16:
                        rb, rg = 1.0, 0.49
                    else:
                        rb, rg = 0.0, 0.0
                else:
                    txt = tokenizer.decode(ids_s[loc, p_len : p_len + rlen], skip_special_tokens=True)
                    rb, rg = score_completion_dual(txt, float(rec["gold"]), rlen)

                all_r_bin.append(rb)
                all_r_grad.append(rg)
                all_len_norm.append(float(rlen) / float(max_new_tokens))
                all_energies.append(float((en_t[loc] * rm_s[loc]).sum().item()))
                all_tok_lp.append((lp_t[loc] * rm_s[loc]).detach().cpu())
                all_tok_ent.append((ent_t[loc] * rm_s[loc]).detach().cpu())
                all_tok_en.append((en_t[loc] * rm_s[loc]).detach().cpu())
                # Clamped seq log-ratio for well-conditioned finite variance check
                log_ratio = float(((lp_t[loc] - lp_stale_t[loc]) * rm_s[loc]).sum().item())
                all_stale_logp_diff.append(max(-4.0, min(4.0, log_ratio)))

            h_chunks_all.append(h_b.to(torch.bfloat16 if device.type == "cuda" else torch.float32).cpu())
            tgt_chunks_all.append(ids_s.cpu())
            rmask_chunks_all.append(rm_s.cpu())
            if meta_s is not None:
                p_ids_m, c_pos_m, p_emb_m, m4d_m = meta_s
                p_emb_cpu = tuple(t.cpu() for t in p_emb_m) if isinstance(p_emb_m, tuple) else (p_emb_m.cpu() if p_emb_m is not None else None)
                meta_chunks_all.append((p_ids_m.cpu(), c_pos_m.cpu(), p_emb_cpu, m4d_m.cpu()))
            else:
                meta_chunks_all.append(None)
            chunk_ranges.append((cur_idx, cur_idx + (s1 - s0)))
            cur_idx += s1 - s0

        if (q + 1) % 16 == 0 or q == n_prompts - 1:
            print(
                f"  [Part 1] Prompt {q+1}/{n_prompts} done ({time.perf_counter()-t0:.1f}s) | "
                f"bin_acc={np.mean(all_r_bin):.3f} | graded_mean={np.mean(all_r_grad):.3f}",
                flush=True,
            )

    r_bin_arr = np.asarray(all_r_bin, dtype=np.float64)
    r_grad_arr = np.asarray(all_r_grad, dtype=np.float64)
    len_arr = np.asarray(all_len_norm, dtype=np.float64)
    en_arr = np.asarray(all_energies, dtype=np.float64)
    logw_arr = np.asarray(all_stale_logp_diff, dtype=np.float64)

    def _compute_grad_for_weights(
        seq_weights: np.ndarray | None = None,
        tok_weights_map: dict[int, torch.Tensor] | None = None,
        active_count: int = 1,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        w_chunks: list[torch.Tensor] = []
        for (c0, c1), rm_c in zip(chunk_ranges, rmask_chunks_all):
            if tok_weights_map is not None:
                wc = torch.zeros_like(rm_c)
                for loc, g_i in enumerate(range(c0, c1)):
                    if g_i in tok_weights_map:
                        wc[loc] = tok_weights_map[g_i]
                w_chunks.append(wc)
            else:
                assert seq_weights is not None
                w_chunks.append(torch.from_numpy(seq_weights[c0:c1].astype(np.float32)))
        return top.exact_weighted_grad(h_chunks_all, tgt_chunks_all, rmask_chunks_all, w_chunks, meta_chunks_all, denom=float(max(1, active_count)))

    # ---- Step 1A: Compute exact independent Oracle Reference Gradients (`g_oracle` per prompt) ----
    print("[Part 1] Computing independent G_oracle LOO reference gradients (Binary, Graded, Theorem LP)...", flush=True)
    n_total_seqs = n_prompts * g_total
    w_ora_bin = np.zeros(n_total_seqs, dtype=np.float64)
    w_ora_grad = np.zeros(n_total_seqs, dtype=np.float64)
    w_ora_alp = np.zeros(n_total_seqs, dtype=np.float64)
    for q in range(n_prompts):
        base = q * g_total
        sl = slice(base, base + g_oracle)
        w_ora_bin[sl] = exact_loo_advantage(r_bin_arr[sl].tolist())
        w_ora_grad[sl] = exact_loo_advantage(r_grad_arr[sl].tolist())
        w_ora_alp[sl] = thm_e9_lp_advantage(r_bin_arr[sl].tolist(), len_arr[sl].tolist(), beta=alp_beta)

    g_star_bin, _ = _compute_grad_for_weights(w_ora_bin, active_count=n_prompts * g_oracle)
    g_star_grad, down_grad_star = _compute_grad_for_weights(w_ora_grad, active_count=n_prompts * g_oracle)
    g_star_alp, _ = _compute_grad_for_weights(w_ora_alp, active_count=n_prompts * g_oracle)

    # ---- Step 1B: Evaluate M independent G=4 replicates across ALL estimators ----
    print(f"[Part 1] Evaluating {m_replicates} independent G={g_eval} replicates across 13 estimators...", flush=True)
    est_specs: list[tuple[str, str]] = [
        ("bin_exact_loo", "bin"),
        ("bin_grpo_std_bessel", "bin"),
        ("graded_exact_loo", "grad"),
        ("graded_grpo_std_bessel", "grad"),
        ("graded_bf16_rtn_loo", "grad"),
        ("graded_keyed_sr_loo", "grad"),
        ("graded_exgrpo_literal_is", "grad"),
        ("graded_exgrpo_decoupled_fix", "grad"),
        ("graded_ar3po_reuse", "grad"),
        ("graded_clip_cov_5pct", "grad"),
        ("graded_thm_e13_budget_gate", "grad"),
        ("graded_ebpo_shrinkage", "grad"),
        ("graded_zeng_js", "grad"),
        ("graded_ews_v22", "grad"),
        ("alp_naive_loo", "alp"),
        ("alp_thm_e9_lp_fix", "alp"),
    ]
    oracle_map = {"bin": g_star_bin, "grad": g_star_grad, "alp": g_star_alp}
    per_est_mses: dict[str, list[float]] = {k: [] for k, _ in est_specs}
    per_est_cos: dict[str, list[float]] = {k: [] for k, _ in est_specs}
    per_est_rev: dict[str, list[int]] = {k: [] for k, _ in est_specs}
    per_est_gnorm: dict[str, list[float]] = {k: [] for k, _ in est_specs}

    for rep in range(m_replicates):
        # Gather replicate indices: for each prompt q, indices [q*g_total + g_oracle + rep*g_eval : + g_eval]
        rep_idxs: list[int] = []
        rep_gids: list[int] = []
        rep_r_bin: list[float] = []
        rep_r_grad: list[float] = []
        rep_len: list[float] = []
        rep_en: list[float] = []
        for q in range(n_prompts):
            s0 = q * g_total + g_oracle + rep * g_eval
            for o in range(g_eval):
                gi = s0 + o
                rep_idxs.append(gi)
                rep_gids.append(q)
                rep_r_bin.append(float(r_bin_arr[gi]))
                rep_r_grad.append(float(r_grad_arr[gi]))
                rep_len.append(float(len_arr[gi]))
                rep_en.append(float(en_arr[gi]))

        n_rep_seqs = len(rep_idxs)
        rep_r_grad_arr = np.asarray(rep_r_grad, dtype=np.float64)

        # Compute sequence-level advantage vectors on this replicate
        adv_map: dict[str, np.ndarray] = {}
        for name in (
            "bin_exact_loo",
            "bin_grpo_std_bessel",
            "graded_exact_loo",
            "graded_grpo_std_bessel",
            "graded_bf16_rtn_loo",
            "graded_keyed_sr_loo",
            "graded_exgrpo_literal_is",
            "graded_exgrpo_decoupled_fix",
            "alp_naive_loo",
            "alp_thm_e9_lp_fix",
        ):
            adv_map[name] = np.zeros(n_total_seqs, dtype=np.float64)

        fresh_loo_rep = np.zeros(n_rep_seqs, dtype=np.float64)
        for q in range(n_prompts):
            loc_sl = slice(q * g_eval, (q + 1) * g_eval)
            idxs_q = rep_idxs[loc_sl]
            rb_q = rep_r_bin[loc_sl]
            rg_q = rep_r_grad[loc_sl]
            ln_q = rep_len[loc_sl]

            b_loo = exact_loo_advantage(rb_q)
            b_std = grpo_std_advantage(rb_q)
            g_loo = exact_loo_advantage(rg_q)
            g_std = grpo_std_advantage(rg_q)
            g_bf16 = bf16_rtn_loo_advantage(rg_q)
            g_sr = keyed_sr_loo_advantage(rg_q, seed=seed + rep * 1009, row_id=q)
            a_naive = naive_loo_alp_advantage(rb_q, ln_q, beta=alp_beta)
            a_lp = thm_e9_lp_advantage(rb_q, ln_q, beta=alp_beta)

            # Literal ExGRPO: slot 0 acts as stale replayed draw o* with genuine W(o*) = exp(logp_theta - logp_stale)
            w_is = math.exp(float(logw_arr[idxs_q[0]]))
            rep_ex_w, fr_ex_w = literal_exgrpo_mixed_advantages(rg_q[1:], rg_q[0], w_is, decoupled=False)
            rep_dc_w, fr_dc_w = literal_exgrpo_mixed_advantages(rg_q[1:], rg_q[0], w_is, decoupled=True)

            fresh_loo_rep[loc_sl] = g_loo
            for k_loc, gi in enumerate(idxs_q):
                adv_map["bin_exact_loo"][gi] = b_loo[k_loc]
                adv_map["bin_grpo_std_bessel"][gi] = b_std[k_loc]
                adv_map["graded_exact_loo"][gi] = g_loo[k_loc]
                adv_map["graded_grpo_std_bessel"][gi] = g_std[k_loc]
                adv_map["graded_bf16_rtn_loo"][gi] = g_bf16[k_loc]
                adv_map["graded_keyed_sr_loo"][gi] = g_sr[k_loc]
                adv_map["graded_exgrpo_literal_is"][gi] = rep_ex_w if k_loc == 0 else fr_ex_w[k_loc - 1]
                adv_map["graded_exgrpo_decoupled_fix"][gi] = rep_dc_w if k_loc == 0 else fr_dc_w[k_loc - 1]
                adv_map["alp_naive_loo"][gi] = a_naive[k_loc]
                adv_map["alp_thm_e9_lp_fix"][gi] = a_lp[k_loc]

        # Batch-coupled sequence estimators (AR3PO, EBPO, Zeng JS, EWS v2.2)
        ar3po_rep = ar3po_graded_advantage(rep_r_grad_arr, rep_gids, cached_success_reward=0.49)
        ebpo_rep = ebpo_shrinkage_advantage(rep_r_grad_arr, rep_gids)
        zeng_rep = zeng_js_advantage(rep_r_grad_arr, rep_gids)
        ews_rep = ews_v22_shrinkage_advantage(rep_r_grad_arr, rep_gids, energies=np.asarray(rep_en, dtype=np.float64))
        for name, arr in (
            ("graded_ar3po_reuse", ar3po_rep),
            ("graded_ebpo_shrinkage", ebpo_rep),
            ("graded_zeng_js", zeng_rep),
            ("graded_ews_v22", ews_rep),
        ):
            full = np.zeros(n_total_seqs, dtype=np.float64)
            for k_i, gi in enumerate(rep_idxs):
                full[gi] = float(arr[k_i])
            adv_map[name] = full

        # Token-level Clip-Cov (top 5% covariance detachment) & THM-E13 budget_gate
        flat_adv_tok = []
        flat_lp_tok = []
        flat_ent_tok = []
        flat_en_tok = []
        tok_slices: list[tuple[int, int, int]] = []
        t_cur = 0
        for k_i, gi in enumerate(rep_idxs):
            rm = rmask_chunks_all[0]  # unused; derive active length from all_tok_lp[gi]
            lp_v = all_tok_lp[gi]
            ent_v = all_tok_ent[gi]
            en_v = all_tok_en[gi]
            active_idx = (en_v > 0.0).nonzero(as_tuple=False).squeeze(-1)
            n_act = int(active_idx.numel())
            if n_act == 0:
                continue
            flat_adv_tok.append(np.full(n_act, float(fresh_loo_rep[k_i]), dtype=np.float64))
            flat_lp_tok.append(lp_v[active_idx].numpy().astype(np.float64))
            flat_ent_tok.append(ent_v[active_idx].numpy().astype(np.float64))
            flat_en_tok.append(en_v[active_idx].numpy().astype(np.float64))
            tok_slices.append((gi, t_cur, t_cur + n_act))
            t_cur += n_act

        clip_tok_map: dict[int, torch.Tensor] = {}
        bg_tok_map: dict[int, torch.Tensor] = {}
        if flat_adv_tok:
            f_adv = np.concatenate(flat_adv_tok)
            f_lp = np.concatenate(flat_lp_tok)
            f_ent = np.concatenate(flat_ent_tok)
            f_en = np.concatenate(flat_en_tok)
            cc_adv = clip_cov_mask_advantage(f_adv, f_lp, f_ent, ratio=0.05)
            bg_adv = budget_gate_advantage(
                f_adv,
                cc_adv - f_adv,
                rho=0.10,
                is_delta=True,
                logprobs=f_lp,
                entropies=f_ent,
                tok_energies=f_en,
            )
            for gi, a0, a1 in tok_slices:
                en_v = all_tok_en[gi]
                active_idx = (en_v > 0.0).nonzero(as_tuple=False).squeeze(-1)
                c_vec = torch.zeros_like(en_v, dtype=torch.float32)
                b_vec = torch.zeros_like(en_v, dtype=torch.float32)
                c_vec[active_idx] = torch.from_numpy(np.asarray(cc_adv[a0:a1], dtype=np.float32))
                b_vec[active_idx] = torch.from_numpy(np.asarray(bg_adv[a0:a1], dtype=np.float32))
                clip_tok_map[gi] = c_vec
                bg_tok_map[gi] = b_vec

        # Execute exact multi-layer autograd for each estimator on this replicate
        for est_name, regime in est_specs:
            g_ref = oracle_map[regime]
            if est_name == "graded_clip_cov_5pct":
                g_est, _ = _compute_grad_for_weights(tok_weights_map=clip_tok_map, active_count=n_rep_seqs)
            elif est_name == "graded_thm_e13_budget_gate":
                g_est, _ = _compute_grad_for_weights(tok_weights_map=bg_tok_map, active_count=n_rep_seqs)
            else:
                g_est, _ = _compute_grad_for_weights(seq_weights=adv_map[est_name], active_count=n_rep_seqs)

            mse = float((g_est - g_ref).pow(2).mean().item())
            cos = cosine_sim(g_est, g_ref)
            rev = 1 if float(torch.dot(g_est, g_ref).item()) < 0.0 else 0
            per_est_mses[est_name].append(mse)
            per_est_cos[est_name].append(cos)
            per_est_rev[est_name].append(rev)
            per_est_gnorm[est_name].append(float(g_est.norm().item()))

    # ---- Step 1C: Real `down_proj` BF16-RTN Washout vs THM-H10 Keyed-SR Measurement ----
    bf16_washout: dict[str, Any] = {}
    if down_grad_star is not None:
        last_blk = model.model.layers[-1]
        w_param = last_blk.mlp.down_proj.weight if hasattr(last_blk, "mlp") else last_blk.down_proj.weight
        w32 = w_param.detach().float().cpu().reshape(-1)
        g32 = down_grad_star.reshape(-1)
        # Subsample up to 262,144 elements deterministically for fast exact washout + keyed-SR measurement
        n_el = min(w32.numel(), 262144)
        w_sub = w32[:n_el]
        g_sub = g32[:n_el]
        w_bf16 = w_sub.to(torch.bfloat16).float()
        for lr_val in (1e-6, 1e-5, 1e-4):
            upd = -lr_val * g_sub
            nz = upd.abs() > 0
            n_nz = int(nz.sum().item())
            if n_nz == 0:
                continue
            rtn_delta = (w_bf16 + upd).to(torch.bfloat16).float() - w_bf16
            zeroed_frac = float(((rtn_delta == 0.0) & nz).sum().item()) / float(n_nz)
            rtn_norm_ratio = float(rtn_delta.norm().item() / (upd.norm().item() + 1e-30))
            rtn_cos = cosine_sim(rtn_delta, upd)
            # Average 16 independent THM-H10 keyed-SR draws (unbiased expectation check)
            sr_sum = torch.zeros_like(w_sub)
            for s_idx in range(16):
                sr_w = keyed_sr_fp32_to_bf16_torch(w_bf16 + upd, seed=100 + s_idx, row_offset=0, depth=35, stream=0).float()
                sr_sum += sr_w - w_bf16
            sr_mean_delta = sr_sum / 16.0
            sr_cos = cosine_sim(sr_mean_delta, upd)
            sr_norm_ratio = float(sr_mean_delta.norm().item() / (upd.norm().item() + 1e-30))
            bf16_washout[f"lr_{lr_val:.0e}"] = {
                "nonzero_entries": n_nz,
                "bf16_rtn_zeroed_frac": round(zeroed_frac, 6),
                "bf16_rtn_norm_retention": round(rtn_norm_ratio, 6),
                "bf16_rtn_cosine": round(rtn_cos, 6),
                "keyed_sr_16draw_mean_cosine": round(sr_cos, 6),
                "keyed_sr_16draw_norm_retention": round(sr_norm_ratio, 6),
            }

    # Summarize per-estimator metrics relative to each regime's Exact LOO baseline
    loo_mse_by_regime = {
        "bin": max(float(np.mean(per_est_mses["bin_exact_loo"])), 1e-30),
        "grad": max(float(np.mean(per_est_mses["graded_exact_loo"])), 1e-30),
        "alp": max(float(np.mean(per_est_mses["alp_thm_e9_lp_fix"])), 1e-30),
    }
    est_summary: dict[str, Any] = {}
    for est_name, regime in est_specs:
        mean_mse = float(np.mean(per_est_mses[est_name]))
        cos_arr = np.asarray(per_est_cos[est_name], dtype=np.float64)
        est_summary[est_name] = {
            "regime": regime,
            "mean_mse": mean_mse,
            "mse_ratio_vs_exact_ref": round(mean_mse / loo_mse_by_regime[regime], 4),
            "sign_reversal_rate": round(float(np.mean(per_est_rev[est_name])), 4),
            "mean_cos_vs_oracle": round(float(cos_arr.mean()), 5),
            "min_cos_vs_oracle": round(float(cos_arr.min()), 5),
            "p05_cos_vs_oracle": round(float(np.percentile(cos_arr, 5)), 5),
            "mean_grad_norm": round(float(np.mean(per_est_gnorm[est_name])), 5),
        }

    # Free cached bottom states before Part 2 & Part 3!
    del h_chunks_all, tgt_chunks_all, rmask_chunks_all, meta_chunks_all
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()

    return {
        "n_prompts": n_prompts,
        "g_oracle": g_oracle,
        "m_replicates": m_replicates,
        "g_eval": g_eval,
        "total_completions": n_total_seqs,
        "exact_autograd_param_count": top.param_count,
        "binary_accuracy_mean": round(float(r_bin_arr.mean()), 4),
        "graded_reward_mean": round(float(r_grad_arr.mean()), 4),
        "graded_tier_counts": {
            "0.0_fail": int((r_grad_arr == 0.0).sum()),
            "0.49_slow": int((r_grad_arr == 0.49).sum()),
            "2.0_med": int((r_grad_arr == 2.0).sum()),
            "10.0_fast": int((r_grad_arr == 10.0).sum()),
        },
        "oracle_grad_norms": {
            "binary": round(float(g_star_bin.norm().item()), 6),
            "graded": round(float(g_star_grad.norm().item()), 6),
            "alp_lp": round(float(g_star_alp.norm().item()), 6),
        },
        "estimators": est_summary,
        "down_proj_bf16_washout": bf16_washout,
        "runtime_seconds": round(time.perf_counter() - t0, 2),
    }


# ===========================================================================
# 6. Part 2: Direct 3D Neural Subspace Curl & Frobenius Helicity (`W10_1`)
# ===========================================================================


def run_part2_neural_pullback_curl(
    model: nn.Module,
    tokenizer: Any,
    prompts: list[dict[str, Any]],
    *,
    device: torch.device,
    is_tiny: bool,
    seed: int = 42,
) -> dict[str, Any]:
    """Directly measure `dω` and Frobenius `ω ∧ dω` along a 3D neural weight subspace in `lm_head.weight`.

    Uses `B = 2` real GSM8K prompts, each with 4 real candidate responses carrying graded rewards
    `R = (0.0, 0.49, 2.0, 10.0)` (and binary `(0, 1, 1, 1)`) and distinct lengths `L`, evaluating
    the exact neural conditional softmax `p_c(α) = softmax_k(log π_{θ₀ + Σ α_j v_j}(y_{c,k} | x_c))`
    and differentiating `ω(α) ∈ ℝ³` via exact PyTorch autograd (`float64`) at `α = (0, 0, 0)`.
    """
    t0 = time.perf_counter()
    print("[Part 2] Probing 3D neural parameter-space curl & Frobenius helicity in lm_head.weight...", flush=True)

    # Extract exact last-layer hidden-state sums `H_{c,k} ∈ ℝ^d` and target token IDs for 2 prompts x 4 responses
    torch.manual_seed(seed)
    B = 2
    K = 4
    R_graded = [0.0, 0.49, 2.0, 10.0]
    R_binary = [0.0, 1.0, 1.0, 1.0]
    L_ctx = [[0.25, 0.50, 0.75, 1.00], [1.00, 0.25, 0.50, 0.75]]

    # Build 2 real prompts x 4 concrete candidate responses (distinct token sequences & lengths)
    ctx_resp_h: list[list[torch.Tensor]] = []
    ctx_resp_t: list[list[torch.Tensor]] = []
    ctx_base_lp: list[torch.Tensor] = []

    W0 = model.lm_head.weight.detach().float()  # (V, d)
    V, d = W0.shape

    for c in range(B):
        rec = prompts[c]
        gold_str = str(int(rec["gold"])) if float(rec["gold"]).is_integer() else str(rec["gold"])
        wrong_str = str(int(rec["gold"]) + 7)
        cand_texts = [
            f" We estimate the value roughly as {wrong_str}.\n#### {wrong_str}",
            f" Let us carefully write out every intermediate arithmetic step in detail before reaching the final result. Computing step by step we verify the total equals {gold_str}.\n#### {gold_str}",
            f" Computing directly from the numbers in the problem gives {gold_str}.\n#### {gold_str}",
            f" {gold_str}.\n#### {gold_str}",
        ]
        h_list = []
        t_list = []
        lp_list = []
        for k in range(K):
            if is_tiny:
                rng_c = torch.Generator(device="cpu").manual_seed(seed + c * 31 + k * 7)
                p_len = 4
                r_len = 3 + k * 2
                ids = torch.randint(0, V, (1, p_len + r_len), generator=rng_c, device=device)
                with torch.no_grad():
                    h_all = model.model.norm(model.forward_bottom(ids[:, :-1], n_top=0))
                    # Forward full tiny backbone
                    t_s = ids[:, :-1].shape[1]
                    pos = torch.arange(t_s, device=device).unsqueeze(0)
                    h_cur = model.model.embed_tokens(ids[:, :-1]) + model.model.pos_emb(pos)
                    for blk in model.model.layers:
                        h_cur = blk(h_cur)
                    h_resp = model.model.norm(h_cur)[0, p_len - 1 :, :].float()
                tgts = ids[0, p_len:]
            else:
                p_ids = tokenizer(rec["prompt"], return_tensors="pt")["input_ids"].to(device)
                r_ids = tokenizer(cand_texts[k], add_special_tokens=False, return_tensors="pt")["input_ids"].to(device)
                p_len = int(p_ids.shape[1])
                ids = torch.cat([p_ids, r_ids], dim=1)
                with torch.no_grad():
                    out = model(input_ids=ids[:, :-1], output_hidden_states=True, use_cache=False)
                    h_resp = out.hidden_states[-1][0, p_len - 1 :, :].float()
                tgts = ids[0, p_len:]
            with torch.no_grad():
                logits_r = F.linear(h_resp, W0)
                lp = F.log_softmax(logits_r, dim=-1).gather(-1, tgts.unsqueeze(-1)).squeeze(-1).sum()
            h_list.append(h_resp.cpu())
            t_list.append(tgts.cpu())
            lp_list.append(lp.cpu())
        ctx_resp_h.append(h_list)
        ctx_resp_t.append(t_list)
        ctx_base_lp.append(torch.stack(lp_list))

    # Construct 3 orthonormal neural weight directions `v0, v1, v2` in `lm_head.weight` directly from
    # the real score gradients `d(log pi(y_{c,k})) / dW` (so the 3D subspace is guaranteed full-rank submersion!)
    grad_vecs: list[torch.Tensor] = []
    # Restrict to the active subset of unique tokens appearing in the candidates + top-64 logit rows for exact speed!
    # Actually we can compute exact score gradient of `log pi(y_{c,k}) = sum_t (W[y_t] . h_t - logsumexp(W h_t))`!
    # Even cleaner & 100% exact on FULL V x d `lm_head.weight`: represent `W(α) = W0 + α_0 V_0 + α_1 V_1 + α_2 V_2`
    # where `V_m = u_m outer w_m` are rank-1 perturbations supported on real active rows of `lm_head.weight`!
    # Wait: `logits(α) = logits_0 + Σ_m α_m (h . w_m) u_m` is 100% EXACT on the FULL `(V, d)` vocabulary!
    # Let's build 3 orthogonal `(u_m, w_m)` pairs from actual response tokens & actual hidden states of `Qwen3-4B-Base`!
    active_toks_per_ctx = [
        [int(ctx_resp_t[c][k][0].item()) for k in range(K)] for c in range(B)
    ]
    # Collect distinct target tokens across all 8 responses and build orthonormal `u_0, u_1, u_2 ∈ ℝ^V` and `w_0, w_1, w_2 ∈ ℝ^d`
    all_u = []
    all_w = []
    # Precompute base logits `(L_ck, V)` only via exact `(W0 @ h.T)` in fp64 on GPU -> super fast (`8` tiny sequences!)
    base_logits_gpu: list[list[torch.Tensor]] = []
    h_gpu: list[list[torch.Tensor]] = []
    t_gpu: list[list[torch.Tensor]] = []
    for c in range(B):
        bl_c, hg_c, tg_c = [], [], []
        for k in range(K):
            hk = ctx_resp_h[c][k].to(device=device, dtype=torch.float32)
            tk = ctx_resp_t[c][k].to(device=device)
            with torch.no_grad():
                bl_c.append(F.linear(hk, W0).double())
            hg_c.append(hk.double())
            tg_c.append(tk)
        base_logits_gpu.append(bl_c)
        h_gpu.append(hg_c)
        t_gpu.append(tg_c)

    # Create 3 orthonormal rank-1 weight directions in `lm_head.weight` aligned with real response tokens & hidden states:
    # Direction 0 couples ctx 0 response 0 vs 3; Direction 1 couples BOTH ctx 0 & ctx 1 (shared parameter!); Direction 2 couples ctx 1 response 1 vs 2.
    u_vecs: list[torch.Tensor] = []
    w_vecs: list[torch.Tensor] = []
    for m_idx in range(3):
        u = torch.zeros(V, dtype=torch.float64, device=device)
        if m_idx == 0:
            u[t_gpu[0][0]] += 1.0
            u[t_gpu[0][3]] -= 1.0
            w_raw = h_gpu[0][0].mean(dim=0) + h_gpu[0][3].mean(dim=0)
        elif m_idx == 1:
            u[t_gpu[0][1]] += 1.0
            u[t_gpu[1][0]] += 1.0
            u[t_gpu[1][3]] -= 1.0
            w_raw = h_gpu[0][1].mean(dim=0) + h_gpu[1][0].mean(dim=0)
        else:
            u[t_gpu[1][1]] += 1.0
            u[t_gpu[1][2]] -= 1.0
            w_raw = h_gpu[1][1].mean(dim=0) + h_gpu[1][2].mean(dim=0)
        # Gram-Schmidt orthonormalize `u` and normalize `w`
        for prev_u in u_vecs:
            u = u - torch.dot(u, prev_u) * prev_u
        if float(u.norm().item()) < 1e-8:
            u = torch.zeros(V, dtype=torch.float64, device=device)
            u[m_idx] = 1.0
        u = u / u.norm()
        w = w_raw / (w_raw.norm() + 1e-12)
        u_vecs.append(u)
        w_vecs.append(w)

    # Precompute scalar projections `s_{c,k,m} = h_{c,k} @ w_m` (shape `(L_{c,k},)`) for exact full-V logit updates!
    proj_h = [[[h_gpu[c][k] @ w_vecs[m] for m in range(3)] for k in range(K)] for c in range(B)]

    def ctx_logps(c: int, alpha: torch.Tensor) -> torch.Tensor:
        """Exact `log π_{θ₀ + Σ α_m (u_m ⊗ w_m)}(y_{c,k} | x_c)` for `k = 0..3`."""
        lps = []
        for k in range(K):
            logits_ck = base_logits_gpu[c][k]
            for m in range(3):
                logits_ck = logits_ck + alpha[m] * proj_h[c][k][m].unsqueeze(-1) * u_vecs[m].unsqueeze(0)
            lp_tok = F.log_softmax(logits_ck, dim=-1).gather(-1, t_gpu[c][k].unsqueeze(-1)).squeeze(-1)
            # Length-normalize logp slightly only for balancing base softmax temperatures (so all 4 candidates have non-trivial mass)
            lps.append(lp_tok.mean())
        return torch.stack(lps)

    # Precompute exact `A_1(i, peers)` tables for each estimator on 4 outcomes
    import itertools

    sr_cache: dict[int, float] = {}

    def make_adv_table(R_vals: list[float], L_vals: list[float], mode: str, G: int) -> list[list[float]]:
        # table[i][peer_idx] -> A_1(i, peers)
        out = []
        for i in range(K):
            row = []
            for peers in itertools.product(range(K), repeat=G - 1):
                rs = [R_vals[i]] + [R_vals[p] for p in peers]
                ls = [L_vals[i]] + [L_vals[p] for p in peers]
                if mode == "exact_loo":
                    a = exact_loo_advantage(rs)[0]
                elif mode == "grpo_std":
                    a = grpo_std_advantage(rs, eps=1e-6)[0]
                elif mode == "bf16_rtn_loo":
                    a = bf16_rtn_loo_advantage(rs)[0]
                elif mode == "keyed_sr_loo":
                    # Actual 65,536-dither expectation through the 16-bit BF16 SR bit-rounding kernel
                    a = _sr16_expected_bf16(exact_loo_advantage(rs)[0], sr_cache)
                elif mode == "naive_alp":
                    a = naive_loo_alp_advantage(rs, ls, beta=0.5)[0]
                elif mode == "thm_e9_lp":
                    a = thm_e9_lp_advantage(rs, ls, beta=0.5)[0]
                else:
                    raise ValueError(mode)
                row.append(float(a))
            out.append(row)
        return out

    def probe_neural_1form(mode: str, binary: bool, G: int, multi_ctx: bool) -> dict[str, Any]:
        R_use = R_binary if binary else R_graded
        ctxs = [0, 1] if multi_ctx else [0]
        tables = [torch.tensor(make_adv_table(R_use, L_ctx[c], mode, G), dtype=torch.float64, device=device) for c in ctxs]
        peer_tups = list(itertools.product(range(K), repeat=G - 1))
        peer_idx_t = torch.tensor(peer_tups, dtype=torch.long, device=device)  # (K^(G-1), G-1)

        def eval_omega(alpha: torch.Tensor) -> torch.Tensor:
            w_total = torch.zeros(3, dtype=torch.float64, device=device)
            for c_pos, c in enumerate(ctxs):
                lps = ctx_logps(c, alpha)
                # Center lps at base so all 4 real responses have interior probabilities on the simplex!
                lps_centered = lps - lps.detach().mean()
                probs = F.softmax(lps_centered, dim=0)
                # Peer probabilities: prod_{slot} probs[peer_idx_t[:, slot]]
                peer_probs = probs[peer_idx_t].prod(dim=1)  # (K^(G-1),)
                # Expected advantage mu_i(alpha) = sum_{peers} P(peers) * A_1(i, peers)
                mu = tables[c_pos] @ peer_probs  # (K,)
                # Expected 1-form ω(α) = Σ_i mu_i(α) ∇_α p_i(α)
                # Compute ∇_α p_i(α) directly with create_graph=True so we can differentiate ω(α)!
                dp_list = []
                for i in range(K):
                    (g_pi,) = torch.autograd.grad(probs[i], alpha, create_graph=True)
                    dp_list.append(g_pi)
                dp = torch.stack(dp_list, dim=0)  # (K, 3)
                w_total = w_total + (mu.unsqueeze(-1) * dp).sum(dim=0) / float(len(ctxs))
            return w_total

        alpha0 = torch.zeros(3, dtype=torch.float64, device=device, requires_grad=True)
        w0 = eval_omega(alpha0)
        J_rows = []
        for j in range(3):
            (row_j,) = torch.autograd.grad(w0[j], alpha0, retain_graph=(j < 2))
            J_rows.append(row_j.detach())
        # J[j, i] = ∂ ω_j / ∂ α_i
        J = torch.stack(J_rows, dim=0)
        c12 = float((J[2, 1] - J[1, 2]).item())
        c20 = float((J[0, 2] - J[2, 0]).item())
        c01 = float((J[1, 0] - J[0, 1]).item())
        curl_norm = math.sqrt(c12 * c12 + c20 * c20 + c01 * c01)
        w_np = w0.detach().cpu().numpy()
        helicity = float(w_np[0] * c12 + w_np[1] * c20 + w_np[2] * c01)
        w_norm = float(np.linalg.norm(w_np))
        return {
            "omega_norm": round(w_norm, 8),
            "curl_norm": round(curl_norm, 8),
            "curl_relative": round(curl_norm / (w_norm + 1e-30), 8),
            "frobenius_helicity": round(helicity, 8),
            "level": (
                "LEVEL_2_FROBENIUS"
                if abs(helicity) > 1e-7
                else ("LEVEL_1_CURL" if curl_norm > 1e-7 else "LEVEL_0_EXACT")
            ),
        }

    probes = {
        "exact_loo_graded_G4": probe_neural_1form("exact_loo", binary=False, G=4, multi_ctx=False),
        "grpo_std_binary_G2": probe_neural_1form("grpo_std", binary=True, G=2, multi_ctx=False),
        "grpo_std_binary_G4": probe_neural_1form("grpo_std", binary=True, G=4, multi_ctx=False),
        "grpo_std_graded_G2": probe_neural_1form("grpo_std", binary=False, G=2, multi_ctx=False),
        "grpo_std_graded_G3": probe_neural_1form("grpo_std", binary=False, G=3, multi_ctx=False),
        "grpo_std_graded_G4": probe_neural_1form("grpo_std", binary=False, G=4, multi_ctx=False),
        "bf16_rtn_loo_graded_G4": probe_neural_1form("bf16_rtn_loo", binary=False, G=4, multi_ctx=False),
        "keyed_sr_loo_graded_G4": probe_neural_1form("keyed_sr_loo", binary=False, G=4, multi_ctx=False),
        "naive_alp_multi_ctx_B2": probe_neural_1form("naive_alp", binary=True, G=2, multi_ctx=True),
        "thm_e9_lp_multi_ctx_B2": probe_neural_1form("thm_e9_lp", binary=True, G=2, multi_ctx=True),
    }

    del base_logits_gpu, h_gpu, t_gpu, u_vecs, w_vecs
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()

    return {"probes": probes, "runtime_seconds": round(time.perf_counter() - t0, 2)}


# ===========================================================================
# 7. Part 3: Paired Live On-Policy RLVR LoRA Training Ablations
# ===========================================================================


def run_part3_paired_lora_ablations(
    model: nn.Module,
    tokenizer: Any,
    train_prompts: list[dict[str, Any]],
    eval_prompts: list[dict[str, Any]],
    *,
    device: torch.device,
    is_tiny: bool,
    n_steps: int = 24,
    batch_prompts: int = 8,
    group_size: int = 4,
    max_new_tokens: int = 192,
    eval_every: int = 6,
    lr: float = 2e-5,
    alp_beta: float = 0.5,
    seed: int = 42,
) -> dict[str, Any]:
    """Run paired on-policy (`ppo_epochs=1`, Dr. GRPO constant-length loss) LoRA RLVR arms."""
    t0 = time.perf_counter()
    print(
        f"[Part 3] Injecting LoRA r=16 & running 4 paired on-policy RLVR arms "
        f"({n_steps} steps x {batch_prompts} prompts x G={group_size} each)...",
        flush=True,
    )
    suffixes = ("q_proj", "v_proj", "o_proj", "up_proj", "down_proj") if is_tiny else (
        "q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"
    )
    trainable = inject_lora(model, suffixes, r=16, alpha=32.0)
    init_snap = snapshot_lora_state(trainable)
    n_lora_params = sum(p.numel() for p in trainable)
    print(f"  [Part 3] Trainable LoRA parameters: {n_lora_params:,}", flush=True)

    def eval_probe(eval_seed: int) -> dict[str, float]:
        model.eval()
        torch.manual_seed(eval_seed)
        if device.type == "cuda":
            torch.cuda.manual_seed_all(eval_seed)
        rb_all, rg_all, ln_all = [], [], []
        with torch.no_grad():
            if is_tiny:
                for rec in eval_prompts:
                    p_ids = torch.randint(0, model.vocab_size, (1, 6), device=device)
                    cur = p_ids.repeat(2, 1)
                    for _ in range(max_new_tokens):
                        nxt = torch.multinomial(F.softmax(model.forward_logits(cur)[:, -1, :], dim=-1), 1)
                        cur = torch.cat([cur, nxt], dim=1)
                    for g in range(2):
                        t0_v = int(cur[g, 6].item())
                        rb_all.append(1.0 if t0_v < 16 else 0.0)
                        rg_all.append(10.0 if t0_v < 3 else (2.0 if t0_v < 8 else (0.49 if t0_v < 16 else 0.0)))
                        ln_all.append(0.5 + 0.01 * (t0_v % 10))
            else:
                # Batched generation: all eval prompts in 1-2 GPU calls (15x faster!)
                ev_bs = 16
                for e0 in range(0, len(eval_prompts), ev_bs):
                    sub = eval_prompts[e0 : e0 + ev_bs]
                    enc = tokenizer([r["prompt"] for r in sub], return_tensors="pt", padding=True).to(device)
                    p_len = int(enc["input_ids"].shape[1])
                    out = model.generate(
                        **enc,
                        do_sample=True,
                        temperature=0.8,
                        top_p=0.95,
                        max_new_tokens=max_new_tokens,
                        num_return_sequences=2,
                        pad_token_id=tokenizer.pad_token_id,
                        eos_token_id=tokenizer.eos_token_id,
                    )
                    for idx_r, rec in enumerate(sub):
                        for g in range(2):
                            rt = out[idx_r * 2 + g, p_len:]
                            ep = (rt == tokenizer.eos_token_id).nonzero(as_tuple=False)
                            rlen = int(ep[0].item()) + 1 if ep.numel() > 0 else int((rt != tokenizer.pad_token_id).sum().item())
                            rlen = max(1, rlen)
                            txt = tokenizer.decode(rt[:rlen], skip_special_tokens=True)
                            rb, rg = score_completion_dual(txt, float(rec["gold"]), rlen)
                            rb_all.append(rb)
                            rg_all.append(rg)
                            ln_all.append(float(rlen) / float(max_new_tokens))
        j_bin = float(np.mean(rb_all))
        j_grad = float(np.mean(rg_all))
        l_mean = float(np.mean(ln_all))
        u_lp = j_bin * (1.0 - alp_beta * l_mean)
        return {
            "binary_acc": round(j_bin, 5),
            "graded_reward": round(j_grad, 5),
            "mean_len_norm": round(l_mean, 5),
            "u_lp_target": round(u_lp, 5),
        }

    def run_arm(arm_name: str, mode: str) -> dict[str, Any]:
        t_arm = time.perf_counter()
        restore_lora_state(trainable, init_snap)
        opt = torch.optim.AdamW(trainable, lr=lr, betas=(0.9, 0.999), weight_decay=0.0)
        traj: list[dict[str, Any]] = []
        step_logs: list[dict[str, Any]] = []

        # Step 0 frozen probe evaluation (identical across paired arms!)
        ev0 = eval_probe(seed + 9000)
        traj.append({"step": 0, **ev0})

        for step in range(1, n_steps + 1):
            step_seed = seed + step * 1009
            torch.manual_seed(step_seed)
            if device.type == "cuda":
                torch.cuda.manual_seed_all(step_seed)

            batch_recs = [train_prompts[((step - 1) * batch_prompts + b) % len(train_prompts)] for b in range(batch_prompts)]
            model.eval()
            opt.zero_grad(set_to_none=True)

            step_rb, step_rg, step_ln = [], [], []
            step_adv_abs = []
            # Accumulate exact on-policy gradient across the batch (constant-length Dr. GRPO norm: / (B * G * max_new_tokens))
            norm_denom = float(batch_prompts * group_size * max_new_tokens)

            # Batched rollout generation across all `batch_prompts` in ONE GPU call (6x faster!)
            if not is_tiny:
                with torch.no_grad():
                    enc_b = tokenizer([r["prompt"] for r in batch_recs], return_tensors="pt", padding=True).to(device)
                    p_len_b = int(enc_b["input_ids"].shape[1])
                    gen_b = model.generate(
                        **enc_b,
                        do_sample=True,
                        temperature=0.8,
                        top_p=0.95,
                        max_new_tokens=max_new_tokens,
                        num_return_sequences=group_size,
                        pad_token_id=tokenizer.pad_token_id,
                        eos_token_id=tokenizer.eos_token_id,
                    )
                    attn_b = (gen_b != tokenizer.pad_token_id).long()
                    # Preserve original prompt padding mask on left!
                    orig_pmask = enc_b["attention_mask"].repeat_interleave(group_size, dim=0)
                    attn_b[:, :p_len_b] = orig_pmask

            for b_idx, rec in enumerate(batch_recs):
                if is_tiny:
                    with torch.no_grad():
                        p_len = 6
                        p_ids = torch.randint(0, model.vocab_size, (1, p_len), device=device)
                        cur = p_ids.repeat(group_size, 1)
                        for _ in range(max_new_tokens):
                            nxt = torch.multinomial(F.softmax(model.forward_logits(cur)[:, -1, :], dim=-1), 1)
                            cur = torch.cat([cur, nxt], dim=1)
                        gen = cur
                        attn = torch.ones_like(gen)
                else:
                    p_len = p_len_b
                    gen = gen_b[b_idx * group_size : (b_idx + 1) * group_size]
                    attn = attn_b[b_idx * group_size : (b_idx + 1) * group_size]

                seq_len = gen.shape[1]
                rmask = torch.zeros((group_size, seq_len - 1), dtype=torch.float32, device=device)
                rb_q, rg_q, ln_q = [], [], []
                for g in range(group_size):
                    rt = gen[g, p_len:]
                    if not is_tiny and tokenizer.eos_token_id is not None:
                        ep = (rt == tokenizer.eos_token_id).nonzero(as_tuple=False)
                        rlen = int(ep[0].item()) + 1 if ep.numel() > 0 else int((rt != tokenizer.pad_token_id).sum().item())
                    else:
                        rlen = int(rt.numel())
                    rlen = max(1, min(rlen, seq_len - p_len))
                    rmask[g, p_len - 1 : p_len - 1 + rlen] = 1.0
                    if is_tiny:
                        t0_v = int(gen[g, p_len].item())
                        rb = 1.0 if t0_v < 16 else 0.0
                        rg = 10.0 if t0_v < 3 else (2.0 if t0_v < 8 else (0.49 if t0_v < 16 else 0.0))
                    else:
                        txt = tokenizer.decode(rt[:rlen], skip_special_tokens=True)
                        rb, rg = score_completion_dual(txt, float(rec["gold"]), rlen)
                    rb_q.append(rb)
                    rg_q.append(rg)
                    ln_q.append(float(rlen) / float(max_new_tokens))

                if mode == "graded_exact_loo":
                    adv_q = exact_loo_advantage(rg_q)
                elif mode == "graded_grpo_std":
                    adv_q = grpo_std_advantage(rg_q)
                elif mode == "alp_naive":
                    adv_q = naive_loo_alp_advantage(rb_q, ln_q, beta=alp_beta)
                elif mode == "alp_thm_e9_lp":
                    adv_q = thm_e9_lp_advantage(rb_q, ln_q, beta=alp_beta)
                else:
                    raise ValueError(mode)

                step_rb.extend(rb_q)
                step_rg.extend(rg_q)
                step_ln.extend(ln_q)
                step_adv_abs.extend([abs(a) for a in adv_q])

                if max(abs(a) for a in adv_q) == 0.0:
                    continue

                # Exact on-policy backward pass (microbatch over group_size = 4 -> tiny VRAM!)
                model.train()
                logits = model.forward_logits(gen[:, :-1]) if is_tiny else model(input_ids=gen[:, :-1], attention_mask=attn[:, :-1], use_cache=False).logits
                lp = F.log_softmax(logits.float(), dim=-1).gather(-1, gen[:, 1:].unsqueeze(-1)).squeeze(-1)
                adv_t = torch.tensor(adv_q, dtype=torch.float32, device=device).unsqueeze(-1)
                # Policy gradient ascent -> minimize -(adv * sum_t logp_t) / norm_denom
                loss = -(lp * rmask * adv_t).sum() / norm_denom
                loss.backward()

            torch.nn.utils.clip_grad_norm_(trainable, 1.0)
            opt.step()
            step_logs.append(
                {
                    "step": step,
                    "train_bin_acc": round(float(np.mean(step_rb)), 4),
                    "train_graded": round(float(np.mean(step_rg)), 4),
                    "train_len_norm": round(float(np.mean(step_ln)), 4),
                    "mean_abs_adv": round(float(np.mean(step_adv_abs)), 4),
                }
            )

            if step % eval_every == 0 or step == n_steps:
                ev = eval_probe(seed + 9000)
                traj.append({"step": step, **ev})
                print(
                    f"  [Part 3 | {arm_name}] step {step:2d}/{n_steps} | "
                    f"eval_bin={ev['binary_acc']:.3f} eval_grad={ev['graded_reward']:.3f} "
                    f"eval_len={ev['mean_len_norm']:.3f} U_LP={ev['u_lp_target']:.4f}",
                    flush=True,
                )

        j_seq = [pt["binary_acc"] for pt in traj]
        l_seq = [pt["mean_len_norm"] for pt in traj]
        return {
            "arm": arm_name,
            "mode": mode,
            "initial_eval": traj[0],
            "final_eval": traj[-1],
            "delta_binary_acc": round(traj[-1]["binary_acc"] - traj[0]["binary_acc"], 5),
            "delta_graded_reward": round(traj[-1]["graded_reward"] - traj[0]["graded_reward"], 5),
            "delta_u_lp_target": round(traj[-1]["u_lp_target"] - traj[0]["u_lp_target"], 5),
            "phase_plane_green_loop_area": round(green_loop_area(j_seq, l_seq), 6),
            "eval_trajectory": traj,
            "train_step_logs": step_logs,
            "runtime_seconds": round(time.perf_counter() - t_arm, 2),
        }

    arms = {
        "exp_a1_graded_exact_loo": run_arm("ExpA1_ExactLOO", "graded_exact_loo"),
        "exp_a1_graded_grpo_std": run_arm("ExpA1_GRPO_Std", "graded_grpo_std"),
        "exp_a2_alp_naive": run_arm("ExpA2_NaiveALP", "alp_naive"),
        "exp_a2_alp_thm_e9_lp": run_arm("ExpA2_TheoremLP", "alp_thm_e9_lp"),
    }
    return {
        "lora_r": 16,
        "trainable_params": n_lora_params,
        "n_steps": n_steps,
        "batch_prompts": batch_prompts,
        "group_size": group_size,
        "arms": arms,
        "runtime_seconds": round(time.perf_counter() - t0, 2),
    }


# ===========================================================================
# 8. CLI Entrypoint
# ===========================================================================


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Unified Qwen3-4B-Base Zero-Waste GPU Verification Suite (Paper P6).")
    parser.add_argument("--cpu-smoke", action="store_true", help="Run full 3-part end-to-end smoke test on CPU (< 5s).")
    parser.add_argument("--model", type=str, default="Qwen/Qwen3-4B-Base", help="HuggingFace CausalLM ID.")
    parser.add_argument("--out-dir", type=Path, required=True, help="Output directory for JSON receipts.")
    parser.add_argument("--seed", type=int, default=42, help="Master RNG seed.")
    parser.add_argument("--p1-prompts", type=int, default=48, help="Part 1 GSM8K prompt count.")
    parser.add_argument("--p1-g-oracle", type=int, default=16, help="Part 1 independent oracle group size.")
    parser.add_argument("--p1-replicates", type=int, default=8, help="Part 1 disjoint G=4 MC replicates.")
    parser.add_argument("--p3-steps", type=int, default=24, help="Part 3 on-policy RLVR steps per arm.")
    parser.add_argument("--skip-part3", action="store_true", help="Skip Part 3 training ablations.")
    args = parser.parse_args(argv)

    args.out_dir.mkdir(parents=True, exist_ok=True)
    t_all = time.perf_counter()

    if args.cpu_smoke:
        device = torch.device("cpu")
        is_tiny = True
        torch.manual_seed(args.seed)
        model: nn.Module = TinySmokeLM(vocab=32, d=32, n_layers=4, max_len=96).to(device)
        tokenizer = None
        prompts = [
            {"id": f"smoke_{i}", "question": f"q{i}", "prompt": f"p{i}", "gold": float(i + 1), "source": "smoke"}
            for i in range(64)
        ]
        p1 = run_part1_frozen_oracle(
            model, tokenizer, prompts, device=device, is_tiny=True,
            n_prompts=8, g_oracle=4, m_replicates=3, g_eval=4, max_new_tokens=10, seed=args.seed,
        )
        p2 = run_part2_neural_pullback_curl(model, tokenizer, prompts, device=device, is_tiny=True, seed=args.seed)
        p3 = (
            {}
            if args.skip_part3
            else run_part3_paired_lora_ablations(
                model, tokenizer, prompts[:16], prompts[16:20], device=device, is_tiny=True,
                n_steps=4, batch_prompts=2, group_size=4, max_new_tokens=8, eval_every=2, seed=args.seed,
            )
        )
        gpu_info = {"device": "cpu_smoke", "model": "TinySmokeLM(V=32,d=32,L=4)"}
    else:
        if not torch.cuda.is_available():
            raise RuntimeError("GPU mode requires CUDA; pass --cpu-smoke for CPU verification.")
        from transformers import AutoModelForCausalLM, AutoTokenizer  # type: ignore[import-not-found]

        device = torch.device("cuda")
        is_tiny = False
        gpu_name = torch.cuda.get_device_name(0)
        vram_gb = round(torch.cuda.get_device_properties(0).total_memory / (1024**3), 2)
        print(f"=== GPU Suite Start: {args.model} on {gpu_name} ({vram_gb} GiB) ===", flush=True)

        tokenizer = AutoTokenizer.from_pretrained(args.model, trust_remote_code=False)
        tokenizer.padding_side = "left"
        if tokenizer.pad_token_id is None:
            tokenizer.pad_token = tokenizer.eos_token
        model = AutoModelForCausalLM.from_pretrained(
            args.model,
            torch_dtype=torch.bfloat16,
            attn_implementation="sdpa",
        ).to(device)
        model.eval()

        prompts = load_gsm8k_prompts(n_total=240, seed=args.seed)
        p1_prompts = prompts[: args.p1_prompts]
        eval_prompts = prompts[args.p1_prompts : args.p1_prompts + 32]
        train_prompts = prompts[args.p1_prompts + 32 :]

        # Save intermediate receipts after EACH part (preemption-safe!)
        p1 = run_part1_frozen_oracle(
            model, tokenizer, p1_prompts, device=device, is_tiny=False,
            n_prompts=args.p1_prompts, g_oracle=args.p1_g_oracle, m_replicates=args.p1_replicates,
            g_eval=4, max_new_tokens=224, gen_batch_size=48, seed=args.seed,
        )
        (args.out_dir / "part1_frozen_oracle.json").write_text(json.dumps(p1, indent=2) + "\n")

        p2 = run_part2_neural_pullback_curl(model, tokenizer, p1_prompts, device=device, is_tiny=False, seed=args.seed)
        (args.out_dir / "part2_neural_pullback_curl.json").write_text(json.dumps(p2, indent=2) + "\n")

        p3 = (
            {}
            if args.skip_part3
            else run_part3_paired_lora_ablations(
                model, tokenizer, train_prompts, eval_prompts, device=device, is_tiny=False,
                n_steps=args.p3_steps, batch_prompts=8, group_size=4, max_new_tokens=192,
                eval_every=6, lr=2e-5, alp_beta=0.5, seed=args.seed,
            )
        )
        if p3:
            (args.out_dir / "part3_paired_lora_ablations.json").write_text(json.dumps(p3, indent=2) + "\n")

        gpu_info = {
            "device": gpu_name,
            "vram_gib": vram_gb,
            "torch_version": torch.__version__,
            "cuda_version": torch.version.cuda,
            "model": args.model,
            "prompt_source": prompts[0]["source"],
        }

    report = {
        "gpu_info": gpu_info,
        "seed": args.seed,
        "part1_frozen_oracle": p1,
        "part2_neural_pullback_curl": p2,
        "part3_paired_lora_ablations": p3,
        "total_runtime_seconds": round(time.perf_counter() - t_all, 2),
    }
    out_file = args.out_dir / "qwen3_4b_gpu_suite_results.json"
    out_file.write_text(json.dumps(report, indent=2) + "\n")
    print(f"\n=== ALL PARTS COMPLETE in {report['total_runtime_seconds']:.2f}s -> {out_file} ===", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
