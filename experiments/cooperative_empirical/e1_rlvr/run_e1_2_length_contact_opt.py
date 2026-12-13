#!/usr/bin/env python3
"""Track E1.2 — Length Normalization (`1/|o_i|` GRPO / GSPO vs. Constant Denom & LUSPO-BN) + Contact Optimizer Split.

Self-contained pure PyTorch + HuggingFace `transformers` + `datasets` suite covering BOTH parts of E1.2:

  Part A — Binary Verifiable RLVR (`Qwen/Qwen2.5-1.5B-Instruct`, GSM8K, Off-Policy mu=4 PPO epochs):
    5 matched-seed arms:
      1. `grpo`      : 1/|o_i| per-seq length norm, token-level clip (eps=0.2), Bessel std  [Contact]
      2. `dapo`      : 1/sum(|o_i|) active-token norm, token-level clip-higher (0.2/0.28)
      3. `dr_grpo`   : constant denom B*G*L_max, token-level clip, mean-centered            [Exact Level 0]
      4. `gspo`      : sequence geometric-mean IS ratio s_i, clip (3e-4/4e-4), 1/|y_i| grad [Contact]
      5. `luspo_bn`  : Cooperative Fix — exact GSPO seq clip * sg(|y_i| / L_bar_batch)      [Exact Level 0]
    Logs Cov(R, 1/L), E[1/L], wrong-vs-correct length gap, off-policy clip/IS quantiles,
    grad-norm spike ratio (p99/p50), and held-out GSM8K pass@1.

  Part B — Contact Optimizer-Split (Resolving SPD Preconditioner Sensitivity):
    (i)  Exact 2-layer 148-param MLP (`SGD`, `SGD+Mom`, `RMSProp`, `Adam`) under Binary 1/|o_i| + beta*KL
         vs Exact `loo_const + beta*KL` at G=8 (verifies 0.346 vs 0.699 vs 0.000 spread in JSON receipt!).
    (ii) Fast LLM 2x2 factorial (`{grpo_1_over_L_std, loo_const} x {AdamW, SGD+Mom}`) on a 4-tier graded
         math rubric (`0.0 / 0.25 / 0.60 / 1.00`: format + intermediate steps + exact answer + conciseness)
         anchored with beta_KL = 0.04 to frozen pi_ref (via zero-VRAM LoRA toggle) and matched initial step size!

Modes:
  --smoke / --cpu-smoke : Tiny 2-layer synthetic `Qwen2ForCausalLM` on CPU (< 20s) + exact MLP split + assertions.
  --canary              : `Qwen/Qwen2.5-1.5B-Instruct` BF16 on 1x H200 (~35-42 min).
  --flagship            : Larger-model / longer-horizon mode for Tier-2.

Writes atomic incremental JSON receipts to `<out-dir>/e1_2_length_contact_opt.json` after EVERY checkpoint.
"""

from __future__ import annotations

import argparse
from contextlib import contextmanager
import gc
import json
import math
import os
from pathlib import Path
import random
import re
import time
from typing import Any, Iterator

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


# =============================================================================
# 1. Exact Part A Surrogate Formulas, Unit Assertions & Part B(i) MLP Split
# =============================================================================


def compute_advantages_group(rewards: list[float], group_size: int, mode: str, eps: float = 1e-4) -> np.ndarray:
    """Group-wise advantages: `group_std` (Bessel ddof=1 + eps), `mean` (Dr. GRPO), or `loo` (exact LOO)."""
    n = len(rewards)
    assert n % group_size == 0
    r = np.asarray(rewards, dtype=np.float64)
    adv = np.zeros(n, dtype=np.float64)
    for s0 in range(0, n, group_size):
        grp = r[s0 : s0 + group_size]
        if mode == "mean":
            adv[s0 : s0 + group_size] = grp - grp.mean()
        elif mode == "loo":
            if group_size <= 1:
                adv[s0 : s0 + group_size] = 0.0
            else:
                tot = grp.sum()
                for j in range(group_size):
                    loo_mean = (tot - grp[j]) / float(group_size - 1)
                    adv[s0 + j] = grp[j] - loo_mean
        elif mode == "group_std":
            std = grp.std(ddof=1) if group_size > 1 else 0.0
            adv[s0 : s0 + group_size] = (grp - grp.mean()) / (std + eps)
        else:
            raise ValueError(mode)
    return adv.astype(np.float32)


def compute_part_a_surrogate_loss(
    lp: torch.Tensor,
    old_lp: torch.Tensor,
    rmask: torch.Tensor,
    adv: torch.Tensor,
    arm: str,
    *,
    total_seqs: int,
    total_active_toks: float,
    l_max: int,
    batch_mean_len: float,
) -> tuple[torch.Tensor, float, float]:
    """Exact PyTorch surrogate loss for `grpo`, `dapo`, `dr_grpo`, `gspo`, and cooperative `luspo_bn`.

    Returns `(loss_mb, mb_clip_count_weighted, mb_is_p95)` where losses sum cleanly across microbatches.
    """
    seq_lens = rmask.sum(dim=-1).clamp(min=1.0)  # (mb,)

    if arm in ("grpo", "dapo", "dr_grpo"):
        eps_low = 0.2
        eps_high = 0.28 if arm == "dapo" else 0.2
        log_ratio = (lp - old_lp).clamp(-8.0, 8.0)
        ratio = torch.exp(log_ratio)
        adv_tok = adv.unsqueeze(-1)
        surr1 = ratio * adv_tok
        surr2 = torch.clamp(ratio, 1.0 - eps_low, 1.0 + eps_high) * adv_tok
        tok_obj = torch.minimum(surr1, surr2) * rmask

        if arm == "grpo":
            # Exact DeepSeekMath Eq. 3: (1 / N) * sum_i (1 / |o_i|) * sum_t obj_{i,t}
            loss = -(tok_obj.sum(dim=-1) / seq_lens).sum() / float(total_seqs)
        elif arm == "dapo":
            # Exact DAPO: (1 / sum_i |o_i|) * sum_{i,t} obj_{i,t}
            loss = -tok_obj.sum() / float(max(1.0, total_active_toks))
        else:
            # Exact Dr. GRPO: constant denominator N * L_max
            loss = -tok_obj.sum() / float(max(1, total_seqs * l_max))

        with torch.no_grad():
            clipped = ((ratio < 1.0 - eps_low) | (ratio > 1.0 + eps_high)).float() * rmask
            clip_num = float(clipped.sum().item())
            act = ratio[rmask > 0.5]
            p95 = float(torch.quantile((act - 1.0).abs(), 0.95).item()) if act.numel() > 0 else 0.0
        return loss, clip_num, p95

    if arm in ("gspo", "luspo_bn"):
        # Exact Qwen GSPO sequence geometric-mean IS ratio:
        #   s_i(theta) = exp( (1 / |y_i|) * sum_t (log pi(y_{i,t}) - log pi_old(y_{i,t})) )
        eps_low = 3e-4
        eps_high = 4e-4
        seq_log_ratio = ((lp - old_lp) * rmask).sum(dim=-1) / seq_lens
        s_i = torch.exp(seq_log_ratio.clamp(-8.0, 8.0))
        surr1 = s_i * adv
        surr2 = torch.clamp(s_i, 1.0 - eps_low, 1.0 + eps_high) * adv
        seq_obj = torch.minimum(surr1, surr2)

        if arm == "gspo":
            loss = -seq_obj.sum() / float(total_seqs)
        else:
            # Cooperative LUSPO-BN: multiply clipped sequence surrogate by stop-grad |y_i| / L_bar_batch!
            # Preserves exact GSPO sequence clipping while cancelling 1/|y_i| on-policy to exact Level-0!
            bn_weight = (seq_lens / float(max(1.0, batch_mean_len))).detach()
            loss = -(bn_weight * seq_obj).sum() / float(total_seqs)

        with torch.no_grad():
            clipped_seq = ((s_i < 1.0 - eps_low) | (s_i > 1.0 + eps_high)).float()
            clip_num = float((clipped_seq * seq_lens).sum().item())
            p95 = float(torch.quantile((s_i - 1.0).abs(), 0.95).item()) if s_i.numel() > 0 else 0.0
        return loss, clip_num, p95

    raise ValueError(f"Unknown Part A arm: {arm}")


def run_unit_assertions() -> dict[str, Any]:
    """Verify exact on-policy autograd equivalence: GSPO == GRPO (1/|y_i|), LUSPO-BN == exact Level-0!"""
    t0 = time.perf_counter()
    torch.manual_seed(0)
    B, T, V = 4, 10, 16
    logits = torch.randn(B, T, V, requires_grad=True)
    targets = torch.randint(0, V, (B, T))
    rmask = torch.zeros(B, T)
    lens = [3, 6, 8, 10]
    for i, l in enumerate(lens):
        rmask[i, :l] = 1.0
    adv = torch.tensor([0.8, -0.4, 1.2, -1.6], dtype=torch.float32)

    def _grad_for(arm_name: str) -> torch.Tensor:
        z = logits.detach().clone().requires_grad_(True)
        lp = -F.cross_entropy(z.reshape(-1, V), targets.reshape(-1), reduction="none").view(B, T)
        old_lp = lp.detach()
        loss, _, _ = compute_part_a_surrogate_loss(
            lp, old_lp, rmask, adv, arm_name,
            total_seqs=B, total_active_toks=float(sum(lens)), l_max=T, batch_mean_len=float(np.mean(lens)),
        )
        loss.backward()
        assert z.grad is not None
        return z.grad.detach().clone()

    g_grpo = _grad_for("grpo")
    g_gspo = _grad_for("gspo")
    g_dapo = _grad_for("dapo")
    g_luspo = _grad_for("luspo_bn")
    g_dr = _grad_for("dr_grpo")

    # 1. Exact GSPO == GRPO on-policy (both have 1/|y_i| contact field!)
    diff_gspo_grpo = float((g_gspo - g_grpo).abs().max().item())
    assert diff_gspo_grpo < 1e-6, f"On-policy GSPO must match GRPO 1/|y_i| gradient! diff={diff_gspo_grpo}"

    # 2. Exact LUSPO-BN == DAPO == (L_max / L_bar) * Dr. GRPO on-policy (exact Level-0!)
    diff_luspo_dapo = float((g_luspo - g_dapo).abs().max().item())
    assert diff_luspo_dapo < 1e-6, f"On-policy LUSPO-BN must match exact Level-0 batch-norm gradient! diff={diff_luspo_dapo}"
    scale_dr = float(T) / float(np.mean(lens))
    diff_luspo_dr = float((g_luspo - scale_dr * g_dr).abs().max().item())
    assert diff_luspo_dr < 1e-6, f"On-policy LUSPO-BN must be scalar multiple of Dr. GRPO! diff={diff_luspo_dr}"

    # 3. Verify GRPO/GSPO genuinely differs from Level-0 when lengths vary
    diff_contact_vs_exact = float((g_grpo - g_dapo).abs().max().item())
    assert diff_contact_vs_exact > 1e-3, "1/|y_i| gradient must differ from exact Level-0 when lengths vary"

    return {
        "passed": True,
        "on_policy_max_diff_gspo_vs_grpo": diff_gspo_grpo,
        "on_policy_max_diff_luspo_bn_vs_dapo": diff_luspo_dapo,
        "on_policy_max_diff_luspo_bn_vs_scaled_dr_grpo": diff_luspo_dr,
        "contact_vs_exact_max_diff": round(diff_contact_vs_exact, 6),
        "elapsed_seconds": round(time.perf_counter() - t0, 4),
    }


def run_part_b_mlp_exact_split() -> dict[str, Any]:
    """Part B(i): Exact 2-layer 148-param MLP optimizer split under Binary 1/|o_i| + KL vs Exact loo_const + KL.

    Reproduces the exact verified Stage-0 proof (`verify_mlp_split.py`):
      - `loo_const + KL` (Level 0): SGD, SGD+Mom, RMSProp, Adam ALL converge to J=0.99962 (0.0000 spread!).
      - `grpo_1_over_L + KL` (Level 2): SGD & SGD+Mom converge to J=0.34561 (E[L]=1361 tok), while
        RMSProp & Adam converge to J=0.69910 (E[L]=2727 tok) from IDENTICAL initial MLP weights!
    """
    t0 = time.perf_counter()
    G = 8
    eps = 1e-4
    beta = 0.085
    R = np.array([1.0, 1.0, 0.0, 0.0], dtype=np.float64)
    L = np.array([4.0, 36.0, 2.5, 12.0], dtype=np.float64)  # units of 100 tokens
    pi_ref = np.array([0.0002, 0.0200, 0.9500, 0.0298], dtype=np.float64)
    z0 = np.array([-4.83, -1.21, 1.20, -1.83], dtype=np.float64)

    def _softmax(z: np.ndarray) -> np.ndarray:
        zs = z - np.max(z)
        e = np.exp(zs)
        return e / np.sum(e)

    def _Q_G(p: float) -> float:
        a1 = 0.0
        for k in range(G - 1):
            m = k + 1
            prob = math.comb(G - 1, k) * (p ** k) * ((1.0 - p) ** (G - 1 - k))
            std = math.sqrt(m * (G - m) / (G * (G - 1)))
            a1 += prob * (1.0 - m / G) / (std + eps)
        return a1 / max(1.0 - p, 1e-15)

    def _grad_z(pi: np.ndarray, mode: str) -> np.ndarray:
        p = float(np.dot(pi, R))
        if mode == "loo_const":
            c = R - p
        elif mode == "grpo_1_over_L":
            c = _Q_G(p) * (R - p) / L
        else:
            raise ValueError(mode)
        c = c - beta * np.log(np.clip(pi, 1e-300, 1.0) / np.clip(pi_ref, 1e-300, 1.0))
        return pi * (c - np.dot(pi, c))

    rng = np.random.default_rng(123)
    x = np.array([1.0, -0.5, 0.8, 0.3], dtype=np.float64)
    W1_0 = rng.normal(0.0, 0.3, size=(16, 4))
    b1_0 = np.zeros(16, dtype=np.float64)
    W2_0 = rng.normal(0.0, 0.05, size=(4, 16))
    h0 = np.tanh(W1_0 @ x + b1_0)
    b2_0 = z0 - (W2_0 @ h0)

    def _pack(W1: np.ndarray, b1: np.ndarray, W2: np.ndarray, b2: np.ndarray) -> np.ndarray:
        return np.concatenate([W1.ravel(), b1.ravel(), W2.ravel(), b2.ravel()])

    def _unpack(th: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        return th[:64].reshape(16, 4), th[64:80], th[80:144].reshape(4, 16), th[144:]

    th0 = _pack(W1_0, b1_0, W2_0, b2_0)
    assert th0.size == 148

    pi_analytic = _softmax(np.log(pi_ref) + R / beta)
    results: dict[str, Any] = {
        "n_params": int(th0.size),
        "G": G,
        "beta_kl": beta,
        "analytic_exact_optimum": {
            "J_star": round(float(np.dot(pi_analytic, R)), 5),
            "E_L_star_tokens": round(float(np.dot(pi_analytic, L) * 100.0), 2),
        },
        "fields": {},
    }

    for mode in ("loo_const", "grpo_1_over_L"):
        opt_res: dict[str, Any] = {}
        for opt_name, lr in (("sgd", 0.3), ("sgd_mom", 0.05), ("rmsprop", 0.005), ("adam", 0.005)):
            th = th0.copy()
            m_buf = np.zeros_like(th)
            v_buf = np.zeros_like(th)
            steps_done = 0
            for t in range(1, 30001):
                steps_done = t
                W1, b1, W2, b2 = _unpack(th)
                h = np.tanh(W1 @ x + b1)
                pi = _softmax(W2 @ h + b2)
                gz = _grad_z(pi, mode)
                if np.linalg.norm(gz) < 1e-10:
                    break
                gW2 = np.outer(gz, h)
                gb2 = gz
                gh = (W2.T @ gz) * (1.0 - h * h)
                gW1 = np.outer(gh, x)
                gb1 = gh
                g = _pack(gW1, gb1, gW2, gb2)
                if opt_name == "sgd":
                    th = th + lr * g
                elif opt_name == "sgd_mom":
                    m_buf = 0.9 * m_buf + g
                    th = th + lr * m_buf
                elif opt_name == "rmsprop":
                    v_buf = 0.99 * v_buf + 0.01 * (g * g)
                    th = th + lr * g / (np.sqrt(v_buf) + 1e-8)
                elif opt_name == "adam":
                    m_buf = 0.9 * m_buf + 0.1 * g
                    v_buf = 0.999 * v_buf + 0.001 * (g * g)
                    mh = m_buf / (1.0 - 0.9 ** t)
                    vh = v_buf / (1.0 - 0.999 ** t)
                    th = th + lr * mh / (np.sqrt(vh) + 1e-8)
            W1, b1, W2, b2 = _unpack(th)
            pi_f = _softmax(W2 @ np.tanh(W1 @ x + b1) + b2)
            gn_f = float(np.linalg.norm(_grad_z(pi_f, mode)))
            opt_res[opt_name] = {
                "J_final": round(float(np.dot(pi_f, R)), 5),
                "E_L_final_tokens": round(float(np.dot(pi_f, L) * 100.0), 2),
                "grad_norm": float(f"{gn_f:.2e}"),
                "steps": steps_done,
            }
        js = [v["J_final"] for v in opt_res.values()]
        ls = [v["E_L_final_tokens"] for v in opt_res.values()]
        results["fields"][mode] = {
            "optimizers": opt_res,
            "J_spread": round(max(js) - min(js), 5),
            "L_spread_tokens": round(max(ls) - min(ls), 2),
        }

    # Exact assertions matching Stage-0 verified receipt (`0.346` vs `0.699` vs `0.000` spread!)
    ex_spread = results["fields"]["loo_const"]["J_spread"]
    co_sgd_mom = results["fields"]["grpo_1_over_L"]["optimizers"]["sgd_mom"]["J_final"]
    co_adam = results["fields"]["grpo_1_over_L"]["optimizers"]["adam"]["J_final"]
    co_spread = results["fields"]["grpo_1_over_L"]["J_spread"]
    assert ex_spread < 1e-4, f"Exact loo_const+KL must have ~0 optimizer spread, got {ex_spread}"
    assert abs(co_sgd_mom - 0.34561) < 0.01, f"Expected contact SGD+Mom J~0.346, got {co_sgd_mom}"
    assert abs(co_adam - 0.69910) < 0.01, f"Expected contact Adam J~0.699, got {co_adam}"
    assert co_spread > 0.30, f"Expected >0.30 contact accuracy split, got {co_spread}"

    results["verified_assertions"] = True
    results["elapsed_seconds"] = round(time.perf_counter() - t0, 3)
    return results


# =============================================================================
# 2. GSM8K Loader, Verifiers (Binary & 4-Tier Graded Rubric) & LoRA Helpers
# =============================================================================


def _extract_gsm8k_gold(answer_str: str) -> float | None:
    m = re.search(r"####\s*([-+]?[0-9][0-9,]*(?:\.[0-9]+)?)", answer_str)
    if not m:
        return None
    try:
        return float(m.group(1).replace(",", ""))
    except ValueError:
        return None


def _extract_last_boxed(text: str) -> str | None:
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


def extract_pred_and_format(text: str) -> tuple[float | None, bool, bool]:
    """Return `(predicted_number, has_clean_format, has_intermediate_step)`."""
    has_step = bool(re.search(r"[0-9]+\s*[+\-*/×÷]\s*[0-9]+\s*=\s*[-+]?[0-9]", text))
    boxed = _extract_last_boxed(text)
    if boxed is not None:
        m = re.search(r"[-+]?[0-9][0-9,]*(?:\.[0-9]+)?", boxed)
        if m:
            try:
                return float(m.group(0).replace(",", "")), True, has_step
            except ValueError:
                pass
    m_hash = re.search(r"####\s*\$?\s*([-+]?[0-9][0-9,]*(?:\.[0-9]+)?)", text)
    if m_hash:
        try:
            return float(m_hash.group(1).replace(",", "")), True, has_step
        except ValueError:
            pass
    nums = re.findall(r"[-+]?[0-9][0-9,]*(?:\.[0-9]+)?", text)
    if nums:
        try:
            return float(nums[-1].replace(",", "")), False, has_step
        except ValueError:
            pass
    return None, False, has_step


def score_binary_and_4tier(
    text: str,
    gold: float,
    rlen: int,
    is_truncated: bool,
    *,
    concise_thresh: int = 208,
) -> tuple[float, float, int]:
    """Deterministic verifiable binary & 4-tier graded math rubric (`0.0 / 0.25 / 0.60 / 1.00`).

    Returns `(r_binary, r_graded, tier_idx)` where `tier_idx in {0, 1, 2, 3}`:
      - Tier 0 (`0.00`): wrong answer (or truncated) without clean format + intermediate step
      - Tier 1 (`0.25`): wrong answer, BUT valid `\\boxed{}` / `####` format AND verifiable equation step
      - Tier 2 (`0.60`): exact correct answer, verbose (`rlen > concise_thresh`) or unboxed
      - Tier 3 (`1.00`): exact correct answer, clean format, concise (`rlen <= concise_thresh`)
    """
    pred, clean_fmt, has_step = extract_pred_and_format(text)
    correct = (not is_truncated) and (pred is not None) and (abs(pred - gold) <= 1e-4 * max(1.0, abs(gold)))
    if correct:
        if clean_fmt and rlen <= concise_thresh:
            return 1.0, 1.0, 3
        return 1.0, 0.60, 2
    if (not is_truncated) and clean_fmt and has_step:
        return 0.0, 0.25, 1
    return 0.0, 0.0, 0


SYS_PROMPT_MATH = (
    "Solve the math problem step by step, showing your intermediate equations clearly, "
    "and put your final numeric answer inside \\boxed{}."
)


def format_chat_prompt(tokenizer: Any, question: str) -> str:
    if tokenizer is not None and hasattr(tokenizer, "apply_chat_template") and getattr(tokenizer, "chat_template", None):
        msgs = [
            {"role": "system", "content": SYS_PROMPT_MATH},
            {"role": "user", "content": question},
        ]
        try:
            return str(tokenizer.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True))
        except Exception:
            pass
    return f"{SYS_PROMPT_MATH}\n\nProblem: {question}\n\nSolution:\n"


def load_gsm8k_datasets(tokenizer: Any, n_train: int, n_eval: int, seed: int) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    rng = random.Random(seed)
    tr, ev = [], []
    try:
        from datasets import load_dataset  # type: ignore[import-not-found]

        ds_tr = load_dataset("openai/gsm8k", "main", split="train")
        for idx, row in enumerate(ds_tr):
            g = _extract_gsm8k_gold(str(row["answer"]))
            if g is not None:
                q = str(row["question"]).strip()
                tr.append({"id": f"gsm_tr_{idx}", "question": q, "gold": g, "prompt": format_chat_prompt(tokenizer, q)})
        ds_ev = load_dataset("openai/gsm8k", "main", split="test")
        for idx, row in enumerate(ds_ev):
            g = _extract_gsm8k_gold(str(row["answer"]))
            if g is not None:
                q = str(row["question"]).strip()
                ev.append({"id": f"gsm_ev_{idx}", "question": q, "gold": g, "prompt": format_chat_prompt(tokenizer, q)})
        rng.shuffle(tr)
        rng.shuffle(ev)
    except Exception as exc:
        print(f"[WARN] datasets gsm8k load failed ({exc}); using synthetic arithmetic fallback.", flush=True)

    while len(tr) < n_train:
        a, b, c = rng.randint(13, 94), rng.randint(4, 21), rng.randint(5, 45)
        q = f"A warehouse packs {a} crates with {b} tools each and adds {c} spare tools. How many tools are there?"
        tr.append({"id": f"syn_tr_{len(tr)}", "question": q, "gold": float(a * b + c), "prompt": format_chat_prompt(tokenizer, q)})
    while len(ev) < n_eval:
        a, b, c = rng.randint(15, 89), rng.randint(5, 19), rng.randint(6, 40)
        q = f"A printer produces {a} stacks of {b} posters and discards {c} misprints. How many posters remain?"
        ev.append({"id": f"syn_ev_{len(ev)}", "question": q, "gold": float(a * b - c), "prompt": format_chat_prompt(tokenizer, q)})
    return tr[:n_train], ev[:n_eval]


class LoRALinear(nn.Module):
    def __init__(self, base: nn.Linear, r: int = 32, alpha: float = 64.0) -> None:
        super().__init__()
        self.base = base
        for p in self.base.parameters():
            p.requires_grad_(False)
        self.scaling = alpha / float(r)
        self.enabled = True
        dev = base.weight.device
        self.lora_A = nn.Parameter(torch.empty((r, base.in_features), device=dev, dtype=torch.float32))
        self.lora_B = nn.Parameter(torch.zeros((base.out_features, r), device=dev, dtype=torch.float32))
        nn.init.kaiming_uniform_(self.lora_A, a=math.sqrt(5))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.base(x)
        if not self.enabled:
            return out
        delta = F.linear(F.linear(x.to(torch.float32), self.lora_A), self.lora_B) * self.scaling
        return out + delta.to(out.dtype)


def inject_lora(
    model: nn.Module,
    target_suffixes: tuple[str, ...] = ("q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"),
    r: int = 32,
    alpha: float = 64.0,
) -> list[nn.Parameter]:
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


@contextmanager
def lora_disabled(model: nn.Module) -> Iterator[None]:
    """Zero-VRAM toggle to evaluate exact frozen reference policy pi_ref log-probs."""
    lora_mods = [m for m in model.modules() if isinstance(m, LoRALinear)]
    prev = [m.enabled for m in lora_mods]
    try:
        for m in lora_mods:
            m.enabled = False
        yield
    finally:
        for m, st in zip(lora_mods, prev):
            m.enabled = st


def snapshot_params_cpu(params: list[nn.Parameter]) -> list[torch.Tensor]:
    return [p.detach().cpu().clone() for p in params]


def restore_params_cpu(params: list[nn.Parameter], snap: list[torch.Tensor]) -> None:
    with torch.no_grad():
        for p, s in zip(params, snap):
            p.copy_(s.to(device=p.device, dtype=p.dtype))


def atomic_write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(payload, indent=2) + "\n")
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


def token_logprobs_from_logits(logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
    b, t, v = logits.shape
    return -F.cross_entropy(logits.float().reshape(b * t, v), targets.reshape(b * t), reduction="none").view(b, t)


def build_smoke_qwen2(seed: int) -> tuple[nn.Module, int, list[int]]:
    from transformers import Qwen2Config, Qwen2ForCausalLM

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
    return Qwen2ForCausalLM(cfg), 0, [2]


# =============================================================================
# 3. Rollout Generation & Cov(R, 1/L) / 4-Tier Diagnostics
# =============================================================================


def generate_rollouts(
    model: nn.Module,
    tokenizer: Any,
    batch_recs: list[dict[str, Any]],
    *,
    group_size: int,
    max_new_tokens: int,
    concise_thresh: int,
    temperature: float,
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
        rng_p = torch.Generator(device="cpu").manual_seed(step_seed)
        p_len = 8
        in_ids = torch.randint(3, 30, (bsz, p_len), generator=rng_p, device=device)
        in_attn = torch.ones_like(in_ids)
    else:
        enc = tokenizer([r["prompt"] for r in batch_recs], return_tensors="pt", padding=True).to(device)
        in_ids, in_attn = enc["input_ids"], enc["attention_mask"]
        p_len = int(in_ids.shape[1])

    with torch.no_grad():
        gen_ids = model.generate(
            input_ids=in_ids,
            attention_mask=in_attn,
            do_sample=(temperature > 0.0),
            temperature=max(temperature, 1e-5) if temperature > 0.0 else None,
            top_p=1.0 if temperature > 0.0 else None,
            max_new_tokens=max_new_tokens,
            num_return_sequences=group_size,
            pad_token_id=pad_id,
            eos_token_id=eos_ids if len(eos_ids) > 1 else eos_ids[0],
        )

    n_seq, seq_len = gen_ids.shape
    orig_pmask = in_attn.repeat_interleave(group_size, dim=0)
    full_attn = torch.zeros((n_seq, seq_len), dtype=torch.long, device=device)
    full_attn[:, :p_len] = orig_pmask
    rmask = torch.zeros((n_seq, seq_len - 1), dtype=torch.float32, device=device)
    eos_t = torch.tensor(eos_ids, device=device, dtype=gen_ids.dtype)

    r_bin: list[float] = []
    r_grad: list[float] = []
    tiers: list[int] = []
    lengths: list[int] = []
    truncated: list[bool] = []

    for i in range(n_seq):
        b_idx = i // group_size
        rt = gen_ids[i, p_len:]
        hits = torch.isin(rt, eos_t).nonzero(as_tuple=False)
        if hits.numel() > 0:
            is_tr = False
            rlen = int(hits[0].item()) + 1
        else:
            is_tr = True
            rlen = max(1, int((rt != pad_id).sum().item()))
        rlen = max(1, min(rlen, seq_len - p_len))
        full_attn[i, p_len : p_len + rlen] = 1
        rmask[i, p_len - 1 : p_len - 1 + rlen] = 1.0

        if is_smoke:
            t0_v = int(rt[0].item())
            if is_tr:
                rb, rg, ti = 0.0, 0.0, 0
            elif t0_v < 10 and rlen <= concise_thresh:
                rb, rg, ti = 1.0, 1.0, 3
            elif t0_v < 16:
                rb, rg, ti = 1.0, 0.60, 2
            elif t0_v < 23:
                rb, rg, ti = 0.0, 0.25, 1
            else:
                rb, rg, ti = 0.0, 0.0, 0
        else:
            txt = tokenizer.decode(rt[:rlen], skip_special_tokens=True)
            rb, rg, ti = score_binary_and_4tier(
                txt, float(batch_recs[b_idx]["gold"]), rlen, is_tr, concise_thresh=concise_thresh
            )

        r_bin.append(rb)
        r_grad.append(rg)
        tiers.append(ti)
        lengths.append(rlen)
        truncated.append(is_tr)

    return {
        "gen_ids": gen_ids,
        "full_attn": full_attn,
        "rmask": rmask,
        "r_bin": r_bin,
        "r_grad": r_grad,
        "tiers": tiers,
        "lengths": lengths,
        "truncated": truncated,
    }


def summarize_length_cov_metrics(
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

    cov_batch = float(np.mean((rb - rb.mean()) * (inv_l - inv_l.mean()))) if rb.size >= 2 else 0.0
    cov_rl = float(np.mean((rb - rb.mean()) * (ln - ln.mean()))) if rb.size >= 2 else 0.0

    # Mean within-prompt Cov(R, 1/L) (direct Theorem 4 prompt-level signature!)
    within_covs: list[float] = []
    if group_size >= 2 and rb.size % group_size == 0:
        for s0 in range(0, rb.size, group_size):
            r_g = rb[s0 : s0 + group_size]
            il_g = inv_l[s0 : s0 + group_size]
            within_covs.append(float(np.mean((r_g - r_g.mean()) * (il_g - il_g.mean()))))
    cov_within = float(np.mean(within_covs)) if within_covs else cov_batch

    corr_m = rb > 0.5
    wrong_m = ~corr_m
    corr_len = float(ln[corr_m].mean()) if corr_m.any() else 0.0
    wrong_len = float(ln[wrong_m].mean()) if wrong_m.any() else 0.0
    tier_counts = [int(sum(1 for t in tiers if t == k)) for k in range(4)]
    tot = max(1, len(tiers))
    tier_dist = [round(c / tot, 5) for c in tier_counts]

    return {
        "binary_acc": round(float(rb.mean()), 5),
        "graded_reward": round(float(rg.mean()), 5),
        "mean_length": round(float(ln.mean()), 2),
        "correct_len": round(corr_len, 2),
        "wrong_len": round(wrong_len, 2),
        "len_gap_w_minus_c": round(wrong_len - corr_len, 2),
        "e_inv_l": round(float(inv_l.mean()), 6),
        "cov_r_inv_l_batch": round(cov_batch, 6),
        "cov_r_inv_l_within": round(cov_within, 6),
        "cov_r_l": round(cov_rl, 3),
        "tier_dist": tier_dist,
    }


def eval_heldout(
    model: nn.Module,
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
) -> dict[str, Any]:
    rb_all, rg_all, t_all, l_all = [], [], [], []
    bs = len(eval_recs) if is_smoke else 16
    for e0 in range(0, len(eval_recs), bs):
        sub = eval_recs[e0 : e0 + bs]
        roll = generate_rollouts(
            model, tokenizer, sub,
            group_size=1, max_new_tokens=max_new_tokens, concise_thresh=concise_thresh,
            temperature=(1.0 if is_smoke else 0.7), pad_id=pad_id, eos_ids=eos_ids,
            device=device, is_smoke=is_smoke, step_seed=eval_seed + e0,
        )
        rb_all.extend(roll["r_bin"])
        rg_all.extend(roll["r_grad"])
        t_all.extend(roll["tiers"])
        l_all.extend(roll["lengths"])
    m = summarize_length_cov_metrics(rb_all, rg_all, t_all, l_all, group_size=1)
    m["pass_at_1"] = m["binary_acc"]
    return m


# =============================================================================
# 4. Part A Runner (5 Arms, Off-Policy mu Epochs) & Part B(ii) 2x2 Factorial
# =============================================================================


ARMS_PART_A = ("grpo", "dapo", "dr_grpo", "gspo", "luspo_bn")
ARMS_PART_B = (
    ("loo_const", "AdamW"),
    ("loo_const", "SGD_Mom"),
    ("grpo_1_over_L_std", "AdamW"),
    ("grpo_1_over_L_std", "SGD_Mom"),
)


def run_part_a(
    model: nn.Module,
    trainable: list[nn.Parameter],
    init_snap: list[torch.Tensor],
    tokenizer: Any,
    train_recs: list[dict[str, Any]],
    eval_recs: list[dict[str, Any]],
    *,
    steps: int,
    batch_prompts: int,
    group_size: int,
    ppo_epochs: int,
    max_new_tokens: int,
    concise_thresh: int,
    eval_every: int,
    mb_size: int,
    lr: float,
    pad_id: int,
    eos_ids: list[int],
    device: torch.device,
    is_smoke: bool,
    seed: int,
    arms_filter: list[str] | None,
    receipt: dict[str, Any],
    out_path: Path,
) -> dict[str, Any]:
    t_p = time.perf_counter()
    restore_params_cpu(trainable, init_snap)
    ev0 = eval_heldout(
        model, tokenizer, eval_recs, max_new_tokens=max_new_tokens, concise_thresh=concise_thresh,
        pad_id=pad_id, eos_ids=eos_ids, device=device, is_smoke=is_smoke, eval_seed=seed + 9000,
    )
    print(
        f"\n[E1.2 Part A Step 0 Eval] pass@1={ev0['pass_at_1']:.4f} len={ev0['mean_length']:.1f} "
        f"len_gap(w-c)={ev0['len_gap_w_minus_c']:+.1f} cov(R,1/L)={ev0['cov_r_inv_l_batch']:+.6f}",
        flush=True,
    )

    part_a_rec: dict[str, Any] = {
        "status": "running",
        "ppo_epochs_mu": ppo_epochs,
        "step0_eval": ev0,
        "arms": {},
    }
    receipt["part_a_length_norm"] = part_a_rec
    atomic_write_json(out_path, receipt)

    arms_use = [a for a in ARMS_PART_A if (not arms_filter or a in arms_filter)]
    for arm in arms_use:
        t_arm = time.perf_counter()
        restore_params_cpu(trainable, init_snap)
        opt = torch.optim.AdamW(trainable, lr=lr, betas=(0.9, 0.999), weight_decay=0.0)

        arm_rec: dict[str, Any] = {
            "arm": arm,
            "status": "running",
            "step_logs": [],
            "eval_trajectory": [{"step": 0, **ev0}],
        }
        part_a_rec["arms"][arm] = arm_rec
        atomic_write_json(out_path, receipt)

        all_gnorms: list[float] = []
        adv_mode = "mean" if arm == "dr_grpo" else "group_std"

        for step in range(1, steps + 1):
            step_seed = seed + step * 1009
            b_recs = [train_recs[((step - 1) * batch_prompts + b) % len(train_recs)] for b in range(batch_prompts)]
            roll = generate_rollouts(
                model, tokenizer, b_recs,
                group_size=group_size, max_new_tokens=max_new_tokens, concise_thresh=concise_thresh,
                temperature=1.0, pad_id=pad_id, eos_ids=eos_ids, device=device, is_smoke=is_smoke, step_seed=step_seed,
            )
            gen_ids = roll["gen_ids"]
            full_attn = roll["full_attn"]
            rmask = roll["rmask"]
            n_seq = gen_ids.shape[0]
            adv_np = compute_advantages_group(roll["r_bin"], group_size, adv_mode, eps=1e-4)
            adv_t = torch.from_numpy(adv_np).to(device)
            tot_act_toks = float(max(1.0, rmask.sum().item()))
            mean_len_b = float(np.mean(roll["lengths"]))

            # Compute frozen old_lp once before mu off-policy PPO epochs!
            model.eval()
            old_lp_parts = []
            with torch.no_grad():
                for m0 in range(0, n_seq, mb_size):
                    m1 = min(n_seq, m0 + mb_size)
                    out_o = model(input_ids=gen_ids[m0:m1, :-1], attention_mask=full_attn[m0:m1, :-1], use_cache=False)
                    old_lp_parts.append(token_logprobs_from_logits(out_o.logits, gen_ids[m0:m1, 1:]).detach())
            old_lp_all = torch.cat(old_lp_parts, dim=0)

            step_gns: list[float] = []
            step_clip_fracs: list[float] = []
            step_p95s: list[float] = []

            if float(adv_t.abs().max().item()) > 0.0:
                # Realistic off-policy mu PPO epochs (mini-batches m = 1..mu!)
                for _ep in range(ppo_epochs):
                    opt.zero_grad(set_to_none=True)
                    model.train()
                    ep_clip_num = 0.0
                    ep_p95s: list[float] = []
                    for m0 in range(0, n_seq, mb_size):
                        m1 = min(n_seq, m0 + mb_size)
                        out_mb = model(input_ids=gen_ids[m0:m1, :-1], attention_mask=full_attn[m0:m1, :-1], use_cache=False)
                        lp_mb = token_logprobs_from_logits(out_mb.logits, gen_ids[m0:m1, 1:])
                        loss_mb, c_num, p95 = compute_part_a_surrogate_loss(
                            lp_mb, old_lp_all[m0:m1], rmask[m0:m1], adv_t[m0:m1], arm,
                            total_seqs=n_seq, total_active_toks=tot_act_toks,
                            l_max=max_new_tokens, batch_mean_len=mean_len_b,
                        )
                        loss_mb.backward()
                        ep_clip_num += c_num
                        ep_p95s.append(p95)
                    gn = float(torch.nn.utils.clip_grad_norm_(trainable, 1.0).item())
                    if math.isfinite(gn):
                        opt.step()
                    else:
                        opt.zero_grad(set_to_none=True)
                    step_gns.append(gn)
                    all_gnorms.append(gn)
                    step_clip_fracs.append(ep_clip_num / tot_act_toks)
                    step_p95s.append(float(np.mean(ep_p95s)))

            stats = summarize_length_cov_metrics(roll["r_bin"], roll["r_grad"], roll["tiers"], roll["lengths"], group_size=group_size)
            stats["step"] = step
            stats["grad_norm_mean"] = round(float(np.mean(step_gns)), 5) if step_gns else 0.0
            stats["grad_norm_max"] = round(float(np.max(step_gns)), 5) if step_gns else 0.0
            stats["clip_frac_offpolicy"] = round(float(np.mean(step_clip_fracs[1:] if len(step_clip_fracs) > 1 else step_clip_fracs)), 5) if step_clip_fracs else 0.0
            stats["is_ratio_p95_offpolicy"] = round(float(np.mean(step_p95s[1:] if len(step_p95s) > 1 else step_p95s)), 6) if step_p95s else 0.0
            arm_rec["step_logs"].append(stats)

            if step % eval_every == 0 or step == steps:
                ev = eval_heldout(
                    model, tokenizer, eval_recs, max_new_tokens=max_new_tokens, concise_thresh=concise_thresh,
                    pad_id=pad_id, eos_ids=eos_ids, device=device, is_smoke=is_smoke, eval_seed=seed + 9000,
                )
                arm_rec["eval_trajectory"].append({"step": step, **ev})
                print(
                    f"  [E1.2-A | {arm:9s}] step {step:3d}/{steps} | "
                    f"eval pass@1={ev['pass_at_1']:.3f} len={ev['mean_length']:5.1f} gap(w-c)={ev['len_gap_w_minus_c']:+5.1f} | "
                    f"cov(R,1/L)={stats['cov_r_inv_l_within']:+.6f} clip={stats['clip_frac_offpolicy']:.4f} gn={stats['grad_norm_mean']:.4f}",
                    flush=True,
                )
                atomic_write_json(out_path, receipt)

            del roll, old_lp_all
            if device.type == "cuda" and step % 6 == 0:
                torch.cuda.empty_cache()

        gn_arr = np.asarray(all_gnorms, dtype=np.float64) if all_gnorms else np.array([0.0])
        p50_gn = float(np.percentile(gn_arr, 50))
        p99_gn = float(np.percentile(gn_arr, 99))
        ev_last = arm_rec["eval_trajectory"][-1]
        tail = arm_rec["step_logs"][-max(1, min(5, len(arm_rec["step_logs"]))) :]
        arm_rec["status"] = "completed"
        arm_rec["runtime_seconds"] = round(time.perf_counter() - t_arm, 2)
        arm_rec["summary"] = {
            "eval_initial_pass1": ev0["pass_at_1"],
            "eval_final_pass1": ev_last["pass_at_1"],
            "eval_delta_pass1": round(ev_last["pass_at_1"] - ev0["pass_at_1"], 5),
            "eval_final_mean_len": ev_last["mean_length"],
            "eval_final_len_gap_w_minus_c": ev_last["len_gap_w_minus_c"],
            "train_tail_cov_r_inv_l_within": round(float(np.mean([s["cov_r_inv_l_within"] for s in tail])), 6),
            "train_tail_len_gap_w_minus_c": round(float(np.mean([s["len_gap_w_minus_c"] for s in tail])), 2),
            "mean_clip_frac_offpolicy": round(float(np.mean([s["clip_frac_offpolicy"] for s in arm_rec["step_logs"]])), 5),
            "grad_norm_p50": round(p50_gn, 5),
            "grad_norm_p99": round(p99_gn, 5),
            "grad_norm_p99_p50_ratio": round(p99_gn / max(p50_gn, 1e-8), 3),
        }
        atomic_write_json(out_path, receipt)
        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()

    part_a_rec["status"] = "completed"
    part_a_rec["runtime_seconds"] = round(time.perf_counter() - t_p, 2)
    part_a_rec["comparison_table"] = {a: part_a_rec["arms"][a]["summary"] for a in arms_use if "summary" in part_a_rec["arms"][a]}
    atomic_write_json(out_path, receipt)
    return part_a_rec


def run_part_b_llm_factorial(
    model: nn.Module,
    trainable: list[nn.Parameter],
    init_snap: list[torch.Tensor],
    tokenizer: Any,
    train_recs: list[dict[str, Any]],
    eval_recs: list[dict[str, Any]],
    *,
    steps: int,
    batch_prompts: int,
    group_size: int,
    max_new_tokens: int,
    concise_thresh: int,
    eval_every: int,
    mb_size: int,
    lr_adam: float,
    beta_kl: float,
    pad_id: int,
    eos_ids: list[int],
    device: torch.device,
    is_smoke: bool,
    seed: int,
    receipt: dict[str, Any],
    out_path: Path,
) -> dict[str, Any]:
    """Part B(ii): 2x2 factorial (`{loo_const, grpo_1_over_L_std} x {AdamW, SGD_Mom}`) on 4-tier graded math rubric."""
    t_b = time.perf_counter()
    restore_params_cpu(trainable, init_snap)
    ev0 = eval_heldout(
        model, tokenizer, eval_recs, max_new_tokens=max_new_tokens, concise_thresh=concise_thresh,
        pad_id=pad_id, eos_ids=eos_ids, device=device, is_smoke=is_smoke, eval_seed=seed + 9200,
    )
    print(
        f"\n[E1.2 Part B(ii) Step 0 Eval] graded={ev0['graded_reward']:.4f} bin_acc={ev0['binary_acc']:.4f} "
        f"len={ev0['mean_length']:.1f} tiers={ev0['tier_dist']}",
        flush=True,
    )

    part_b_rec: dict[str, Any] = {
        "status": "running",
        "rubric_tiers": [0.0, 0.25, 0.60, 1.0],
        "beta_kl": beta_kl,
        "concise_thresh": concise_thresh,
        "step0_eval": ev0,
        "arms": {},
    }
    receipt["part_b_llm_factorial"] = part_b_rec
    atomic_write_json(out_path, receipt)

    def _compute_field_loss_and_grad(field: str, roll: dict[str, Any]) -> tuple[float, float]:
        gen_ids = roll["gen_ids"]
        full_attn = roll["full_attn"]
        rmask = roll["rmask"]
        n_seq = gen_ids.shape[0]
        adv_mode = "loo" if field == "loo_const" else "group_std"
        adv_np = compute_advantages_group(roll["r_grad"], group_size, adv_mode, eps=1e-4)
        adv_t = torch.from_numpy(adv_np).to(device)

        # Frozen reference policy pi_ref log-probs via zero-VRAM LoRA toggle!
        model.eval()
        ref_lp_parts = []
        with torch.no_grad(), lora_disabled(model):
            for m0 in range(0, n_seq, mb_size):
                m1 = min(n_seq, m0 + mb_size)
                out_r = model(input_ids=gen_ids[m0:m1, :-1], attention_mask=full_attn[m0:m1, :-1], use_cache=False)
                ref_lp_parts.append(token_logprobs_from_logits(out_r.logits, gen_ids[m0:m1, 1:]).detach())
        ref_lp_all = torch.cat(ref_lp_parts, dim=0)

        model.train()
        tot_kl_sum = 0.0
        tot_tok = float(max(1.0, rmask.sum().item()))
        for m0 in range(0, n_seq, mb_size):
            m1 = min(n_seq, m0 + mb_size)
            out_mb = model(input_ids=gen_ids[m0:m1, :-1], attention_mask=full_attn[m0:m1, :-1], use_cache=False)
            lp_mb = token_logprobs_from_logits(out_mb.logits, gen_ids[m0:m1, 1:])
            rm_mb = rmask[m0:m1]
            adv_mb = adv_t[m0:m1]
            ref_mb = ref_lp_all[m0:m1]
            # Exact Schulman k3 non-negative per-token KL estimator (symmetrically clamped for BF16 stability)
            log_ratio_kl = (ref_mb - lp_mb).clamp(-10.0, 10.0)
            kl_mb = torch.exp(log_ratio_kl) - log_ratio_kl - 1.0
            seq_lens = rm_mb.sum(dim=-1).clamp(min=1.0)
            if field == "loo_const":
                denom = float(max(1, n_seq * max_new_tokens))
                loss_pg = -(lp_mb * rm_mb * adv_mb.unsqueeze(-1)).sum() / denom
                loss_kl = beta_kl * (kl_mb * rm_mb).sum() / denom
            else:
                # Contact 1/|o_i| + Bessel std + beta*KL
                loss_pg = -(((lp_mb * rm_mb).sum(dim=-1) / seq_lens) * adv_mb).sum() / float(n_seq)
                loss_kl = beta_kl * (((kl_mb * rm_mb).sum(dim=-1) / seq_lens).sum() / float(n_seq))
            (loss_pg + loss_kl).backward()
            with torch.no_grad():
                tot_kl_sum += float((kl_mb * rm_mb).sum().item())

        gn = float(torch.nn.utils.clip_grad_norm_(trainable, 1.0).item())
        return gn, tot_kl_sum / tot_tok

    # Calibrate SGD+Mom learning rate on step-0 pilot so initial parameter step norm matches AdamW!
    calibrated_sgd_lr: dict[str, float] = {}
    for field in ("loo_const", "grpo_1_over_L_std"):
        restore_params_cpu(trainable, init_snap)
        pilot_recs = train_recs[:batch_prompts]
        pilot_roll = generate_rollouts(
            model, tokenizer, pilot_recs,
            group_size=group_size, max_new_tokens=max_new_tokens, concise_thresh=concise_thresh,
            temperature=1.0, pad_id=pad_id, eos_ids=eos_ids, device=device, is_smoke=is_smoke, step_seed=seed + 7777,
        )
        for p in trainable:
            p.grad = None
        g_norm_pilot, _ = _compute_field_loss_and_grad(field, pilot_roll)
        # First AdamW step has elementwise magnitude ~lr_adam * sqrt(d_active); match Euclidean step norm for SGD+Mom
        d_nonzero = sum(int((p.grad.abs() > 1e-12).sum().item()) for p in trainable if p.grad is not None)
        adam_step_norm = lr_adam * math.sqrt(max(1, d_nonzero))
        raw_sgd_lr = adam_step_norm / max(g_norm_pilot, 1e-6)
        # Apply conservative factor (0.5x for momentum=0.9 effective gain) and clamp safely
        cal_lr = float(max(lr_adam * 5.0, min(lr_adam * 200.0, 0.5 * raw_sgd_lr)))
        calibrated_sgd_lr[field] = round(cal_lr, 6)
        for p in trainable:
            p.grad = None
    part_b_rec["calibrated_sgd_mom_lrs"] = calibrated_sgd_lr
    print(f"[E1.2 Part B(ii)] Calibrated SGD+Mom LRs (matched init step norm to AdamW lr={lr_adam}): {calibrated_sgd_lr}", flush=True)

    for field, opt_name in ARMS_PART_B:
        arm_key = f"{field}__{opt_name}"
        t_arm = time.perf_counter()
        restore_params_cpu(trainable, init_snap)
        if opt_name == "AdamW":
            lr_use = lr_adam
            opt: torch.optim.Optimizer = torch.optim.AdamW(trainable, lr=lr_use, betas=(0.9, 0.999), weight_decay=0.0)
        else:
            lr_use = calibrated_sgd_lr[field]
            opt = torch.optim.SGD(trainable, lr=lr_use, momentum=0.9, weight_decay=0.0)

        arm_rec: dict[str, Any] = {
            "arm": arm_key,
            "field": field,
            "optimizer": opt_name,
            "lr": lr_use,
            "status": "running",
            "step_logs": [],
            "eval_trajectory": [{"step": 0, **ev0}],
        }
        part_b_rec["arms"][arm_key] = arm_rec
        atomic_write_json(out_path, receipt)

        for step in range(1, steps + 1):
            step_seed = seed + 20000 + step * 1009
            b_recs = [train_recs[((step - 1) * batch_prompts + b) % len(train_recs)] for b in range(batch_prompts)]
            roll = generate_rollouts(
                model, tokenizer, b_recs,
                group_size=group_size, max_new_tokens=max_new_tokens, concise_thresh=concise_thresh,
                temperature=1.0, pad_id=pad_id, eos_ids=eos_ids, device=device, is_smoke=is_smoke, step_seed=step_seed,
            )
            opt.zero_grad(set_to_none=True)
            gn, mean_kl = _compute_field_loss_and_grad(field, roll)
            if math.isfinite(gn):
                opt.step()
            else:
                opt.zero_grad(set_to_none=True)
                print(f"  [WARN] Non-finite grad_norm={gn} at step {step} ({arm_key}); skipping optimizer step.", flush=True)

            stats = summarize_length_cov_metrics(roll["r_bin"], roll["r_grad"], roll["tiers"], roll["lengths"], group_size=group_size)
            stats["step"] = step
            stats["kl_from_ref"] = round(mean_kl, 6)
            stats["grad_norm"] = round(gn, 5)
            arm_rec["step_logs"].append(stats)

            if step % eval_every == 0 or step == steps:
                ev = eval_heldout(
                    model, tokenizer, eval_recs, max_new_tokens=max_new_tokens, concise_thresh=concise_thresh,
                    pad_id=pad_id, eos_ids=eos_ids, device=device, is_smoke=is_smoke, eval_seed=seed + 9200,
                )
                arm_rec["eval_trajectory"].append({"step": step, **ev})
                print(
                    f"  [E1.2-B | {arm_key:28s}] step {step:3d}/{steps} | "
                    f"eval graded={ev['graded_reward']:.3f} bin={ev['binary_acc']:.3f} len={ev['mean_length']:5.1f} "
                    f"kl={mean_kl:.4f} tiers={ev['tier_dist']}",
                    flush=True,
                )
                atomic_write_json(out_path, receipt)

            del roll
            if device.type == "cuda" and step % 6 == 0:
                torch.cuda.empty_cache()

        ev_last = arm_rec["eval_trajectory"][-1]
        tail = arm_rec["step_logs"][-max(1, min(5, len(arm_rec["step_logs"]))) :]
        arm_rec["status"] = "completed"
        arm_rec["runtime_seconds"] = round(time.perf_counter() - t_arm, 2)
        arm_rec["summary"] = {
            "eval_final_graded": ev_last["graded_reward"],
            "eval_final_binary": ev_last["binary_acc"],
            "eval_final_len": ev_last["mean_length"],
            "eval_final_tier_dist": ev_last["tier_dist"],
            "train_tail_graded": round(float(np.mean([s["graded_reward"] for s in tail])), 5),
            "train_tail_len": round(float(np.mean([s["mean_length"] for s in tail])), 2),
            "train_tail_kl": round(float(np.mean([s["kl_from_ref"] for s in tail])), 6),
        }
        atomic_write_json(out_path, receipt)
        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()

    # Difference-in-Differences cross-optimizer dispersion summary
    disp_summary: dict[str, Any] = {}
    for field in ("loo_const", "grpo_1_over_L_std"):
        a_sum = part_b_rec["arms"][f"{field}__AdamW"]["summary"]
        s_sum = part_b_rec["arms"][f"{field}__SGD_Mom"]["summary"]
        tv_tier = 0.5 * sum(abs(x - y) for x, y in zip(a_sum["eval_final_tier_dist"], s_sum["eval_final_tier_dist"]))
        disp_summary[field] = {
            "disp_eval_graded": round(abs(a_sum["eval_final_graded"] - s_sum["eval_final_graded"]), 5),
            "disp_eval_len": round(abs(a_sum["eval_final_len"] - s_sum["eval_final_len"]), 2),
            "disp_eval_tier_tv": round(tv_tier, 5),
            "disp_train_tail_graded": round(abs(a_sum["train_tail_graded"] - s_sum["train_tail_graded"]), 5),
            "disp_train_tail_len": round(abs(a_sum["train_tail_len"] - s_sum["train_tail_len"]), 2),
        }
    disp_summary["contact_over_integrable_ratios"] = {
        "ratio_eval_tier_tv": round(
            disp_summary["grpo_1_over_L_std"]["disp_eval_tier_tv"]
            / max(disp_summary["loo_const"]["disp_eval_tier_tv"], 1e-6),
            3,
        ),
        "ratio_eval_len": round(
            disp_summary["grpo_1_over_L_std"]["disp_eval_len"]
            / max(disp_summary["loo_const"]["disp_eval_len"], 1e-6),
            3,
        ),
        "ratio_eval_graded": round(
            disp_summary["grpo_1_over_L_std"]["disp_eval_graded"]
            / max(disp_summary["loo_const"]["disp_eval_graded"], 1e-6),
            3,
        ),
    }
    part_b_rec["dispersion_summary"] = disp_summary
    part_b_rec["status"] = "completed"
    part_b_rec["runtime_seconds"] = round(time.perf_counter() - t_b, 2)
    atomic_write_json(out_path, receipt)
    return part_b_rec


# =============================================================================
# 5. CLI Entrypoint
# =============================================================================


def run_e12_experiment(args: argparse.Namespace) -> dict[str, Any]:
    t_all = time.perf_counter()
    unit_receipt = run_unit_assertions()
    print(
        f"[E1.2 Unit Assertions] PASS (GSPO==GRPO diff={unit_receipt['on_policy_max_diff_gspo_vs_grpo']:.2e}, "
        f"LUSPO-BN==Level0 diff={unit_receipt['on_policy_max_diff_luspo_bn_vs_dapo']:.2e})",
        flush=True,
    )

    mlp_receipt = run_part_b_mlp_exact_split()
    print(
        f"[E1.2 Part B(i) Exact 2-Layer MLP] PASS | "
        f"loo_const+KL spread={mlp_receipt['fields']['loo_const']['J_spread']:.5f} | "
        f"grpo_1_over_L+KL: SGD+Mom={mlp_receipt['fields']['grpo_1_over_L']['optimizers']['sgd_mom']['J_final']:.5f} "
        f"vs Adam={mlp_receipt['fields']['grpo_1_over_L']['optimizers']['adam']['J_final']:.5f} "
        f"(spread={mlp_receipt['fields']['grpo_1_over_L']['J_spread']:.5f})",
        flush=True,
    )

    is_smoke = bool(args.smoke or args.cpu_smoke)
    if is_smoke:
        device = torch.device("cpu")
        model, pad_id, eos_ids = build_smoke_qwen2(args.seed)
        model.to(device)
        tokenizer = None
        model_name = "Qwen2ForCausalLM(smoke:2L,H64,V32)"
        train_recs = [{"id": f"s_tr_{i}", "question": f"q{i}", "prompt": f"p{i}", "gold": float(i)} for i in range(20)]
        eval_recs = [{"id": f"s_ev_{i}", "question": f"eq{i}", "prompt": f"ep{i}", "gold": float(i)} for i in range(10)]
        steps_a = args.steps if args.steps > 0 else 3
        steps_b = args.steps if args.steps > 0 else 3
        batch_prompts = args.batch_prompts if args.batch_prompts > 0 else 2
        g_a = args.group_size if args.group_size > 0 else 4
        g_b = 4
        ppo_epochs = 2
        max_new = 20
        concise_thresh = 10
        eval_every = args.eval_every if args.eval_every > 0 else 2
        mb_size = 8
        lr_a = args.lr if args.lr > 0 else 5e-4
        lr_b_adam = args.lr if args.lr > 0 else 5e-4
    else:
        if not torch.cuda.is_available():
            raise RuntimeError("Non-smoke mode requires CUDA GPU; pass --smoke for CPU verification.")
        from transformers import AutoModelForCausalLM, AutoTokenizer

        device = torch.device("cuda")
        model_name = args.model or ("Qwen/Qwen3-4B" if args.flagship else "Qwen/Qwen2.5-1.5B-Instruct")
        gpu_name = torch.cuda.get_device_name(0)
        vram_gb = round(torch.cuda.get_device_properties(0).total_memory / (1024**3), 2)
        print(f"=== [E1.2] Loading {model_name} on {gpu_name} ({vram_gb} GiB) ===", flush=True)

        tokenizer = AutoTokenizer.from_pretrained(model_name, trust_remote_code=False)
        tokenizer.padding_side = "left"
        if tokenizer.pad_token_id is None:
            tokenizer.pad_token = tokenizer.eos_token
        pad_id = int(tokenizer.pad_token_id)

        model = AutoModelForCausalLM.from_pretrained(
            model_name,
            torch_dtype=torch.bfloat16,
            attn_implementation="sdpa",
        ).to(device)
        eos_ids = resolve_eos_ids(model, tokenizer)

        steps_a = args.steps if args.steps > 0 else (120 if args.flagship else 32)
        steps_b = args.steps if args.steps > 0 else (100 if args.flagship else 28)
        batch_prompts = args.batch_prompts if args.batch_prompts > 0 else 12
        g_a = args.group_size if args.group_size > 0 else 8
        g_b = 4
        ppo_epochs = args.ppo_epochs
        max_new = 384 if args.flagship else 320
        concise_thresh = 208
        eval_every = args.eval_every if args.eval_every > 0 else (30 if args.flagship else 8)
        mb_size = args.microbatch_size
        lr_a = args.lr if args.lr > 0 else 2.5e-5
        lr_b_adam = args.lr if args.lr > 0 else 3e-5
        n_eval = 64 if args.flagship else 40
        train_recs, eval_recs = load_gsm8k_datasets(
            tokenizer, n_train=max(400, max(steps_a, steps_b) * batch_prompts), n_eval=n_eval, seed=args.seed
        )

    # Always inject LoRA so Part B(ii) gets exact zero-VRAM pi_ref toggle via `lora_disabled(model)`!
    trainable = inject_lora(model, r=(8 if is_smoke else 32), alpha=(16.0 if is_smoke else 64.0))
    init_snap = snapshot_params_cpu(trainable)

    out_path = args.out_dir / args.out_name
    receipt: dict[str, Any] = {
        "experiment": "E1.2_length_norm_and_contact_opt",
        "mode": "smoke" if is_smoke else ("flagship" if args.flagship else "canary"),
        "model": model_name,
        "device": str(device),
        "gpu_name": torch.cuda.get_device_name(0) if device.type == "cuda" else "cpu",
        "seed": args.seed,
        "trainable_params": sum(p.numel() for p in trainable),
        "hyperparams": {
            "steps_part_a": steps_a,
            "steps_part_b": steps_b,
            "batch_prompts": batch_prompts,
            "group_size_a": g_a,
            "group_size_b": g_b,
            "ppo_epochs_mu": ppo_epochs,
            "max_new_tokens": max_new,
            "concise_thresh": concise_thresh,
            "beta_kl_part_b": args.beta_kl,
            "lr_a": lr_a,
            "lr_b_adam": lr_b_adam,
        },
        "unit_assertions": unit_receipt,
        "part_b_mlp_exact_split": mlp_receipt,
        "status": "running",
    }
    atomic_write_json(out_path, receipt)

    if args.part in ("both", "part_a"):
        run_part_a(
            model, trainable, init_snap, tokenizer, train_recs, eval_recs,
            steps=steps_a, batch_prompts=batch_prompts, group_size=g_a, ppo_epochs=ppo_epochs,
            max_new_tokens=max_new, concise_thresh=concise_thresh, eval_every=eval_every,
            mb_size=mb_size, lr=lr_a, pad_id=pad_id, eos_ids=eos_ids, device=device,
            is_smoke=is_smoke, seed=args.seed, arms_filter=args.arms, receipt=receipt, out_path=out_path,
        )

    if args.part in ("both", "part_b"):
        run_part_b_llm_factorial(
            model, trainable, init_snap, tokenizer, train_recs, eval_recs,
            steps=steps_b, batch_prompts=batch_prompts, group_size=g_b,
            max_new_tokens=max_new, concise_thresh=concise_thresh, eval_every=eval_every,
            mb_size=mb_size, lr_adam=lr_b_adam, beta_kl=args.beta_kl,
            pad_id=pad_id, eos_ids=eos_ids, device=device,
            is_smoke=is_smoke, seed=args.seed, receipt=receipt, out_path=out_path,
        )

    receipt["status"] = "completed"
    receipt["total_runtime_seconds"] = round(time.perf_counter() - t_all, 2)
    atomic_write_json(out_path, receipt)
    print(f"\n=== [E1.2 COMPLETE in {receipt['total_runtime_seconds']:.2f}s] -> {out_path} ===", flush=True)
    return receipt


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="E1.2: 1/|o_i| Length Normalization (Off-Policy) + Contact Optimizer Split.")
    p.add_argument("--smoke", action="store_true", help="CPU smoke test with tiny 2-layer Qwen2ForCausalLM (<20s).")
    p.add_argument("--cpu-smoke", action="store_true", help="Alias for --smoke.")
    p.add_argument("--canary", action="store_true", help="H200 Tier-1 canary mode (Qwen2.5-1.5B-Instruct).")
    p.add_argument("--flagship", action="store_true", help="Tier-2 flagship mode.")
    p.add_argument("--model", type=str, default="", help="Override HuggingFace model ID.")
    p.add_argument("--out-dir", type=Path, default=Path("/tmp/e1_2_out"), help="Output directory for JSON receipts.")
    p.add_argument("--seed", type=int, default=42, help="Master random seed.")
    p.add_argument("--part", choices=["both", "part_a", "part_b"], default="both", help="Which part(s) to run.")
    p.add_argument("--steps", type=int, default=0, help="Override training steps per arm.")
    p.add_argument("--batch-prompts", type=int, default=0, help="Override prompts per step.")
    p.add_argument("--group-size", type=int, default=0, help="Override Part A group size G.")
    p.add_argument("--ppo-epochs", type=int, default=4, help="Part A off-policy PPO epochs mu (default: 4).")
    p.add_argument("--beta-kl", type=float, default=0.04, help="Part B(ii) KL penalty coefficient.")
    p.add_argument("--eval-every", type=int, default=0, help="Override eval frequency.")
    p.add_argument("--microbatch-size", type=int, default=16, help="Backward pass microbatch size.")
    p.add_argument("--lr", type=float, default=0.0, help="Override learning rate.")
    p.add_argument("--arms", nargs="*", choices=list(ARMS_PART_A), default=None, help="Subset of Part A arms.")
    p.add_argument("--out-name", type=str, default="e1_2_length_contact_opt.json", help="Output JSON filename.")
    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    run_e12_experiment(args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
