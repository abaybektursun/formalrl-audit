#!/usr/bin/env python3
"""Track E1.1 — Overlong Truncation Masking in RLVR (TRL KEEP / DROP / SOP / Cooperative Unmasked SOP).

Self-contained pure PyTorch + HuggingFace `transformers` + `datasets` implementation (zero `trl`/`vllm`
API fragility) verifying Theorem T1 & Theorem D3 from FormalRL-Audit:

  Arms (matched prompt order, matched initial weights, matched step seeds):
    1. `unmasked`      : mask_truncated=False, truncated R=0, Dr. GRPO constant denom (exact J)
    2. `trl_keep`      : mask_truncated=True, truncated R=0 KEPT in group mean/std (log J + P_trunc)
    3. `trl_keep_sop`  : KEEP masking + DAPO Soft Overlong Punishment + DAPO active-token norm
                         (exact mirror of TRL `docs/source/paper_index.md` DAPO recipe)
    4. `drop`          : mask_truncated=True, truncated EXCLUDED from group mean/std (J / (1 - P_trunc))
    5. `unmasked_sop`  : Cooperative Fix — unmasked constant-denominator + smooth Soft Overlong Punishment

Modes:
  --smoke / --cpu-smoke : Tiny 2-layer synthetic `Qwen2ForCausalLM` on CPU (< 20s) + exact unit assertions.
  --canary              : `Qwen/Qwen2.5-1.5B-Instruct` BF16 on 1x H200 (~30-40 min, auto-calibrated L_max).
  --flagship            : Multi-seed larger-model / longer-horizon mode for Tier-2.

Writes atomic incremental JSON receipts to `<out-dir>/e1_1_overlong_masking.json` after EVERY eval checkpoint.
"""

from __future__ import annotations

import argparse
import gc
import json
import math
import os
from pathlib import Path
import random
import re
import time
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


# =============================================================================
# 1. Exact Mathematical Formulas (TRL KEEP / DROP / DAPO SOP) & Unit Assertions
# =============================================================================


def soft_overlong_punishment(length: int, max_len: int, cache_len: int) -> float:
    """Exact DAPO / TRL `get_soft_overlong_punishment(max_len, cache_len)` scalar penalty in [-1, 0]."""
    if cache_len <= 0:
        return -1.0 if length >= max_len else 0.0
    threshold = max_len - cache_len
    if length <= threshold:
        return 0.0
    if length >= max_len:
        return -1.0
    return float(threshold - length) / float(cache_len)


def compute_group_advantages_e11(
    rewards: list[float],
    truncated: list[bool],
    mode: str,
    *,
    eps: float = 1e-4,
) -> tuple[list[float], list[float]]:
    """Compute `(advantages, seq_loss_mask)` matching exact TRL KEEP, DROP, and Unmasked formulas.

    Returns:
      advantages    : length-G list of scalar advantages (matching Bessel ddof=1 std + 1e-4)
      seq_loss_mask : length-G list of 0.0 / 1.0 sequence masks applied before backward
    """
    g = len(rewards)
    r = np.asarray(rewards, dtype=np.float64)
    tr = np.asarray(truncated, dtype=bool)

    if mode == "unmasked":
        mean_r = float(r.mean())
        std_r = float(r.std(ddof=1)) if g > 1 else 0.0
        adv = ((r - mean_r) / (std_r + eps)).tolist()
        mask = [1.0] * g
        return adv, mask

    if mode == "unmasked_sop":
        # Cooperative Improvement: unmasked + exact mean-centered (Dr. GRPO scale_rewards="none")
        # Fixed constant scale 2.0 matches unit-variance arm step sizes while remaining 100% EXACT Level-0!
        mean_r = float(r.mean())
        adv = (2.0 * (r - mean_r)).tolist()
        mask = [1.0] * g
        return adv, mask

    if mode in ("trl_keep", "trl_keep_sop"):
        # Exact TRL `GRPOTrainer(mask_truncated_completions=True)`:
        # ALL G rewards remain in group mean & Bessel std; loss mask zeroed on truncated sequences.
        mean_r = float(r.mean())
        std_r = float(r.std(ddof=1)) if g > 1 else 0.0
        adv = ((r - mean_r) / (std_r + eps)).tolist()
        mask = [0.0 if t else 1.0 for t in tr]
        return adv, mask

    if mode == "drop":
        # Exact DROP (`masked_reward_policy: exclude`):
        # Truncated completions excluded from BOTH group mean/std AND loss mask.
        fin_idx = np.where(~tr)[0]
        if fin_idx.size < 2:
            return [0.0] * g, [0.0] * g
        r_fin = r[fin_idx]
        mean_f = float(r_fin.mean())
        std_f = float(r_fin.std(ddof=1))
        adv = [0.0] * g
        mask = [0.0] * g
        for idx in fin_idx.tolist():
            adv[idx] = float((r[idx] - mean_f) / (std_f + eps))
            mask[idx] = 1.0
        return adv, mask

    raise ValueError(f"Unknown E1.1 mode: {mode}")


def run_unit_assertions() -> dict[str, Any]:
    """Verify exact closed-form TRL KEEP / DROP / SOP identities and 3-mode ordering before training."""
    t0 = time.perf_counter()

    # 1. Exact KEEP vs DROP advantage check
    r_test = [1.0, 0.0, 1.0, 0.0]
    tr_test = [False, True, False, True]
    adv_unm, mask_unm = compute_group_advantages_e11(r_test, tr_test, "unmasked")
    adv_keep, mask_keep = compute_group_advantages_e11(r_test, tr_test, "trl_keep")
    adv_drop, mask_drop = compute_group_advantages_e11(r_test, tr_test, "drop")
    assert np.allclose(adv_unm, adv_keep, atol=1e-12), "KEEP advantages must equal unmasked advantages"
    assert mask_unm == [1.0, 1.0, 1.0, 1.0]
    assert mask_keep == [1.0, 0.0, 1.0, 0.0], "KEEP must zero loss mask on truncated completions"
    assert mask_drop == [1.0, 0.0, 1.0, 0.0]
    assert np.allclose(adv_drop, [0.0, 0.0, 0.0, 0.0], atol=1e-12), "DROP on all-correct finished subset has 0 adv"

    r_test2 = [1.0, 0.0, 0.0, 0.0]
    tr_test2 = [False, False, True, True]
    adv_drop2, mask_drop2 = compute_group_advantages_e11(r_test2, tr_test2, "drop")
    expected_std = math.sqrt(0.5)
    assert abs(adv_drop2[0] - (0.5 / (expected_std + 1e-4))) < 1e-12
    assert abs(adv_drop2[1] - (-0.5 / (expected_std + 1e-4))) < 1e-12
    assert adv_drop2[2] == 0.0 and adv_drop2[3] == 0.0 and mask_drop2 == [1.0, 1.0, 0.0, 0.0]

    # 2. Exact DAPO SOP boundary check
    assert soft_overlong_punishment(0, 400, 100) == 0.0
    assert soft_overlong_punishment(300, 400, 100) == 0.0
    assert abs(soft_overlong_punishment(350, 400, 100) - (-0.5)) < 1e-12
    assert abs(soft_overlong_punishment(400, 400, 100) - (-1.0)) < 1e-12
    assert abs(soft_overlong_punishment(450, 400, 100) - (-1.0)) < 1e-12

    # 3. Exact closed-form Theorem T1 verification on 3-mode distribution (S, L, T):
    #    Mode 0 (Short finished, R ~ Bern(c_S)), Mode 1 (Long finished, R ~ Bern(c_L)),
    #    Mode 2 (Truncated, R = 0). Check exact expected logit gradient against
    #    KEEP: Q_G(J) * J * grad(log J + P_trunc) and DROP: F_G(1 - P_trunc) * grad(J / (1 - P_trunc)).
    G = 4
    eps = 1e-4
    c_S, c_L = 0.5, 1.0
    pi = np.array([0.35, 0.40, 0.25], dtype=np.float64)
    # 5 atomic outcomes: (S,1), (S,0), (L,1), (L,0), (T,0)
    atom_p = np.array([pi[0] * c_S, pi[0] * (1 - c_S), pi[1] * c_L, pi[1] * (1 - c_L), pi[2]], dtype=np.float64)
    atom_r = np.array([1.0, 0.0, 1.0, 0.0, 0.0], dtype=np.float64)
    atom_tr = np.array([False, False, False, False, True], dtype=bool)
    atom_mode = np.array([0, 0, 1, 1, 2], dtype=np.int64)

    import itertools

    def exact_expected_logit_grad(mode_name: str, probs_pi: np.ndarray) -> np.ndarray:
        ap = np.array(
            [probs_pi[0] * c_S, probs_pi[0] * (1 - c_S), probs_pi[1] * c_L, probs_pi[1] * (1 - c_L), probs_pi[2]],
            dtype=np.float64,
        )
        # Expected weight w_a for atom a in slot 0 over all 5^(G-1) peer tuples
        w_mode = np.zeros(3, dtype=np.float64)
        for tup in itertools.product(range(5), repeat=G):
            p_tup = 1.0
            for idx in tup:
                p_tup *= ap[idx]
            rs = [float(atom_r[idx]) for idx in tup]
            trs = [bool(atom_tr[idx]) for idx in tup]
            advs, masks = compute_group_advantages_e11(rs, trs, mode_name, eps=eps)
            # Symmetric across G slots -> slot 0 equals average over slots
            m0 = atom_mode[tup[0]]
            w_mode[m0] += p_tup * advs[0] * masks[0]
        # Convert E[w * 1_{mode=m}] = pi_m * c_m -> logit grad g_m = pi_m * (c_m - sum_j pi_j c_j)
        # Note: w_mode[m] already equals pi_m * c_m!
        total_w = float(w_mode.sum())
        return w_mode - probs_pi * total_w

    # Analytical KEEP: Q_G(J) * J * d/dz (log J + P_trunc)
    J = pi[0] * c_S + pi[1] * c_L
    # Q_G(J) from binary binomial expectation (matches exact Bessel ddof=1 + eps):
    a1 = 0.0
    for k in range(G - 1):
        m = k + 1
        prob = math.comb(G - 1, k) * (J ** k) * ((1.0 - J) ** (G - 1 - k))
        std = math.sqrt(m * (G - m) / (G * (G - 1)))
        a1 += prob * (1.0 - m / G) / (std + eps)
    Q_G = a1 / (1.0 - J)
    grad_J = pi * (np.array([c_S, c_L, 0.0]) - J)
    grad_Pt = pi * (np.array([0.0, 0.0, 1.0]) - pi[2])
    g_keep_num = exact_expected_logit_grad("trl_keep", pi)
    g_keep_thm = Q_G * J * (grad_J / J + grad_Pt)
    keep_res = float(np.max(np.abs(g_keep_num - g_keep_thm)))
    assert keep_res < 1e-12, f"KEEP theorem residual too large: {keep_res}"

    # Analytical DROP: proportional to grad(J / (1 - P_trunc))!
    g_drop_num = exact_expected_logit_grad("drop", pi)
    q = J / (1.0 - pi[2])
    grad_q = (grad_J * (1.0 - pi[2]) + J * grad_Pt) / ((1.0 - pi[2]) ** 2)
    ratio_drop = g_drop_num[0] / grad_q[0]
    drop_res = float(np.max(np.abs(g_drop_num - ratio_drop * grad_q)))
    assert drop_res < 1e-12 and ratio_drop > 0.0, f"DROP theorem residual too large: {drop_res}"

    # 4. 3-mode softmax trajectory ordering check (c_S=0.5, c_L=1.0, initial P_trunc=0.60 matching tau=0.6)
    def sim_3mode(mode_name: str, steps: int = 120, lr: float = 0.5) -> tuple[float, float, float]:
        z = np.log(np.array([0.24, 0.16, 0.60], dtype=np.float64))
        phi_start = None
        phi_mono = True
        prev_phi = -1e9
        for _ in range(steps):
            ez = np.exp(z - z.max())
            p_cur = ez / ez.sum()
            J_cur = float(p_cur[0] * c_S + p_cur[1] * c_L)
            phi_cur = math.log(max(J_cur, 1e-8)) + float(p_cur[2])
            if phi_start is None:
                phi_start = phi_cur
            if phi_cur < prev_phi - 1e-9:
                phi_mono = False
            prev_phi = phi_cur
            if mode_name == "unmasked_sop":
                # Smooth SOP penalizes truncated mode with -1.0 (and long mode with -0.1)
                ap = np.array(
                    [p_cur[0] * c_S, p_cur[0] * (1 - c_S), p_cur[1] * c_L, p_cur[1] * (1 - c_L), p_cur[2]],
                    dtype=np.float64,
                )
                sop_r = np.array([1.0, 0.0, 0.9, -0.1, -1.0], dtype=np.float64)
                w_m = np.zeros(3, dtype=np.float64)
                for tup in itertools.product(range(5), repeat=G):
                    pt = 1.0
                    for idx in tup:
                        pt *= ap[idx]
                    rs = [float(sop_r[idx]) for idx in tup]
                    advs, masks = compute_group_advantages_e11(rs, [False] * G, "unmasked_sop", eps=eps)
                    w_m[atom_mode[tup[0]]] += pt * advs[0] * masks[0]
                g = w_m - p_cur * float(w_m.sum())
            else:
                g = exact_expected_logit_grad(mode_name, p_cur)
            z = z + lr * g
            z -= z.mean()
        ez = np.exp(z - z.max())
        p_end = ez / ez.sum()
        J_end = float(p_end[0] * c_S + p_end[1] * c_L)
        return float(p_end[2]), J_end, float(phi_mono)

    pt_unm_sop, j_unm_sop, _ = sim_3mode("unmasked_sop")
    pt_unm, j_unm, _ = sim_3mode("unmasked")
    pt_keep, j_keep, keep_mono = sim_3mode("trl_keep")
    pt_drop, j_drop, _ = sim_3mode("drop")
    assert pt_unm_sop <= pt_unm + 1e-6 < pt_keep < pt_drop, (
        f"Expected ordering P_trunc(unm_sop <= unm < keep < drop), got "
        f"{pt_unm_sop:.4f}, {pt_unm:.4f}, {pt_keep:.4f}, {pt_drop:.4f}"
    )
    assert keep_mono == 1.0, "phi_KEEP should ascend monotonically in 3-mode exact test"

    return {
        "passed": True,
        "keep_theorem_residual": keep_res,
        "drop_theorem_residual": drop_res,
        "sim3_p_trunc_ordering": {
            "unmasked_sop": round(pt_unm_sop, 5),
            "unmasked": round(pt_unm, 5),
            "trl_keep": round(pt_keep, 5),
            "drop": round(pt_drop, 5),
        },
        "sim3_keep_phi_monotone": bool(keep_mono),
        "elapsed_seconds": round(time.perf_counter() - t0, 4),
    }


# =============================================================================
# 2. Exact Verifiable Math Parser & Dataset Loader (GSM8K + Hard Multi-Step)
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


def _parse_numeric_expr(raw: str) -> float | None:
    s = raw.strip().replace(",", "").replace("$", "").replace("\\%", "").replace("%", "")
    # Handle \frac{a}{b} or \dfrac{a}{b}
    m_frac = re.fullmatch(r"\\d?frac\{\s*([-+]?[0-9.]+)\s*\}\{\s*([-+]?[0-9.]+)\s*\}", s)
    if m_frac:
        try:
            num, den = float(m_frac.group(1)), float(m_frac.group(2))
            return num / den if abs(den) > 1e-12 else None
        except ValueError:
            return None
    m_num = re.search(r"[-+]?[0-9]+(?:\.[0-9]+)?", s)
    if m_num:
        try:
            return float(m_num.group(0))
        except ValueError:
            return None
    return None


def extract_math_prediction(text: str) -> tuple[float | None, bool]:
    """Deterministic exact answer extractor for `\\boxed{...}`, `#### <num>`, or fallback final number."""
    boxed = _extract_last_boxed(text)
    if boxed is not None:
        val = _parse_numeric_expr(boxed)
        if val is not None:
            return val, True
    m_hash = re.search(r"####\s*\$?\s*([-+]?[0-9][0-9,]*(?:\.[0-9]+)?)", text)
    if m_hash:
        try:
            return float(m_hash.group(1).replace(",", "")), True
        except ValueError:
            pass
    nums = re.findall(r"[-+]?[0-9][0-9,]*(?:\.[0-9]+)?", text)
    if nums:
        try:
            return float(nums[-1].replace(",", "")), False
        except ValueError:
            pass
    return None, False


def verify_math_answer(text: str, gold: float, is_truncated: bool) -> float:
    """Strict verifiable binary reward: truncated completions receive 0.0 (standard RLVR verifier)."""
    if is_truncated:
        return 0.0
    pred, _ = extract_math_prediction(text)
    if pred is None:
        return 0.0
    return 1.0 if abs(pred - gold) <= 1e-4 * max(1.0, abs(gold)) else 0.0


SYSTEM_PROMPT_MATH = (
    "You are a careful mathematical problem solver. Show your complete step-by-step reasoning, "
    "verify your arithmetic at each step, and put your final numeric answer inside \\boxed{}."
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


def _synthetic_hard_arith(n: int, seed: int) -> list[dict[str, Any]]:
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
                f"Elena invests in {a} shares at ${b} each and {c} bonds at ${d * 10} each. "
                f"After a year, each share gains ${d} and each bond pays ${b // 2} interest. "
                f"What is the total final value of her portfolio in dollars?"
            )
            gold = float(a * (b + d) + c * (d * 10 + (b // 2)))
        else:
            q = (
                f"Two trains leave stations {a * d * 10} miles apart heading toward each other at {a} mph and {b} mph. "
                f"After {d} hours, how many miles apart are they? (If they passed each other, give the distance between them.)"
            )
            gold = float(abs(a * d * 10 - (a + b) * d))
        items.append({"id": f"synth_hard_{i}", "question": q, "gold": gold, "difficulty": "hard", "source": "synthetic_hard"})
    return items


def load_e11_datasets(
    tokenizer: Any,
    n_train: int,
    n_eval: int,
    seed: int = 42,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Load `openai/gsm8k` train & test splits (prioritizing multi-step harder problems so lengths straddle L_max)."""
    rng = random.Random(seed)
    train_items: list[dict[str, Any]] = []
    eval_items: list[dict[str, Any]] = []

    try:
        from datasets import load_dataset  # type: ignore[import-not-found]

        ds_train = load_dataset("openai/gsm8k", "main", split="train")
        raw_train = []
        for idx, row in enumerate(ds_train):
            gold = _extract_gsm8k_gold(str(row["answer"]))
            if gold is not None:
                ans_len = len(str(row["answer"]))
                raw_train.append(
                    {
                        "id": f"gsm8k_train_{idx}",
                        "question": str(row["question"]).strip(),
                        "gold": gold,
                        "ans_chars": ans_len,
                        "difficulty": "hard" if ans_len >= 320 else "easy",
                        "source": "openai/gsm8k:train",
                    }
                )
        # Prioritize upper 65% longest ground-truth GSM8K solutions so natural CoT lengths straddle L_max!
        raw_train.sort(key=lambda r: r["ans_chars"], reverse=True)
        hard_pool = raw_train[: max(n_train * 2, int(0.65 * len(raw_train)))]
        rng.shuffle(hard_pool)
        train_items = hard_pool[:n_train]

        ds_test = load_dataset("openai/gsm8k", "main", split="test")
        raw_eval = []
        for idx, row in enumerate(ds_test):
            gold = _extract_gsm8k_gold(str(row["answer"]))
            if gold is not None:
                ans_len = len(str(row["answer"]))
                raw_eval.append(
                    {
                        "id": f"gsm8k_test_{idx}",
                        "question": str(row["question"]).strip(),
                        "gold": gold,
                        "ans_chars": ans_len,
                        "difficulty": "hard" if ans_len >= 320 else "easy",
                        "source": "openai/gsm8k:test",
                    }
                )
        rng.shuffle(raw_eval)
        eval_items = raw_eval[:n_eval]
    except Exception as exc:
        print(f"[WARN] HF datasets load_dataset('openai/gsm8k') failed ({exc}); using synthetic hard math.", flush=True)

    if len(train_items) < n_train:
        train_items.extend(_synthetic_hard_arith(n_train - len(train_items), seed + 11))
    if len(eval_items) < n_eval:
        eval_items.extend(_synthetic_hard_arith(n_eval - len(eval_items), seed + 29))

    for rec in train_items:
        rec["prompt"] = format_prompt_chat(tokenizer, rec["question"])
    for rec in eval_items:
        rec["prompt"] = format_prompt_chat(tokenizer, rec["question"])

    return train_items[:n_train], eval_items[:n_eval]


# =============================================================================
# 3. Zero-Dependency LoRA + Weight Snapshot Helpers + Atomic JSON Receipt I/O
# =============================================================================


class LoRALinear(nn.Module):
    def __init__(self, base: nn.Linear, r: int = 32, alpha: float = 64.0) -> None:
        super().__init__()
        self.base = base
        for p in self.base.parameters():
            p.requires_grad_(False)
        self.r = r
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
        x_f = x.to(torch.float32)
        delta = F.linear(F.linear(x_f, self.lora_A), self.lora_B) * self.scaling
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
    """Memory-efficient exact token log-probabilities `-cross_entropy(logits, targets)` in FP32."""
    b, t, v = logits.shape
    return -F.cross_entropy(logits.float().reshape(b * t, v), targets.reshape(b * t), reduction="none").view(b, t)


# =============================================================================
# 4. Rollout Generation, Truncation Detection & Diagnostic Aggregation
# =============================================================================


def build_smoke_qwen2(seed: int) -> tuple[nn.Module, int, list[int]]:
    from transformers import Qwen2Config, Qwen2ForCausalLM

    torch.manual_seed(seed)
    # vocab_size=32, eos_token_id=2, pad_token_id=0 -> at max_new_tokens=28, natural P_trunc ≈ (31/32)^28 ≈ 41%!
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
    model = Qwen2ForCausalLM(cfg)
    return model, 0, [2]


def generate_batch_rollouts(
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
    """Generate `B * G` completions with exact EOS/truncation detection and verifier rewards."""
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
        in_ids = enc["input_ids"]
        in_attn = enc["attention_mask"]
        p_len = int(in_ids.shape[1])

    with torch.no_grad():
        gen_ids = model.generate(
            input_ids=in_ids,
            attention_mask=in_attn,
            do_sample=(temperature > 0.0),
            temperature=max(temperature, 1e-5) if temperature > 0.0 else None,
            top_p=top_p if temperature > 0.0 else None,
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
    rewards: list[float] = []
    truncated: list[bool] = []
    lengths: list[int] = []

    for i in range(n_seq):
        b_idx = i // group_size
        rt = gen_ids[i, p_len:]
        eos_hits = torch.isin(rt, eos_t).nonzero(as_tuple=False)
        if eos_hits.numel() > 0:
            is_tr = False
            rlen = int(eos_hits[0].item()) + 1
        else:
            is_tr = True
            non_pad = int((rt != pad_id).sum().item())
            rlen = max(1, non_pad)
        rlen = max(1, min(rlen, seq_len - p_len))
        full_attn[i, p_len : p_len + rlen] = 1
        rmask[i, p_len - 1 : p_len - 1 + rlen] = 1.0

        if is_smoke:
            # Synthetic verifiable grader with realistic c_L > c_S (longer finished CoTs more accurate!)
            if is_tr:
                rew = 0.0
            else:
                tok_sum = int(rt[:rlen].sum().item())
                if rlen >= max_new_tokens // 2:
                    rew = 1.0 if (tok_sum % 4 != 0) else 0.0  # ~75% accurate when long finished
                else:
                    rew = 1.0 if (tok_sum % 3 == 0) else 0.0  # ~33% accurate when short finished
        else:
            txt = tokenizer.decode(rt[:rlen], skip_special_tokens=True)
            rew = verify_math_answer(txt, float(batch_recs[b_idx]["gold"]), is_tr)

        rewards.append(float(rew))
        truncated.append(bool(is_tr))
        lengths.append(int(rlen))

    return {
        "gen_ids": gen_ids,
        "full_attn": full_attn,
        "rmask": rmask,
        "rewards": rewards,
        "truncated": truncated,
        "lengths": lengths,
        "p_len": p_len,
    }


def summarize_rollout_metrics(
    rewards: list[float],
    truncated: list[bool],
    lengths: list[int],
) -> dict[str, float]:
    """Compute exact Theorem T1 & Theorem D3 diagnostics: J, P_trunc, log J + P_trunc, q, c_S, c_L, lengths."""
    r = np.asarray(rewards, dtype=np.float64)
    tr = np.asarray(truncated, dtype=bool)
    ln = np.asarray(lengths, dtype=np.float64)

    J = float(r.mean()) if r.size else 0.0
    P_trunc = float(tr.mean()) if tr.size else 0.0
    phi_keep = float(math.log(max(J, 1e-4)) + P_trunc)
    q_drop = float(J / max(1.0 - P_trunc, 1e-4))
    mean_len = float(ln.mean()) if ln.size else 0.0
    p90_len = float(np.percentile(ln, 90)) if ln.size else 0.0

    corr_mask = r > 0.5
    wrong_mask = ~corr_mask
    correct_len = float(ln[corr_mask].mean()) if corr_mask.any() else 0.0
    wrong_len = float(ln[wrong_mask].mean()) if wrong_mask.any() else 0.0

    # Theorem D3 empirical phase-diagram split on finished completions
    fin_mask = ~tr
    if int(fin_mask.sum()) >= 2:
        fin_l = ln[fin_mask]
        fin_r = r[fin_mask]
        med_l = float(np.median(fin_l))
        short_m = fin_l <= med_l
        long_m = fin_l > med_l
        c_S = float(fin_r[short_m].mean()) if short_m.any() else float(fin_r.mean())
        c_L = float(fin_r[long_m].mean()) if long_m.any() else c_S
    else:
        c_S = 0.0
        c_L = 0.0

    return {
        "J": round(J, 5),
        "P_trunc": round(P_trunc, 5),
        "phi_keep": round(phi_keep, 5),
        "q_drop": round(q_drop, 5),
        "mean_length": round(mean_len, 2),
        "correct_len": round(correct_len, 2),
        "wrong_len": round(wrong_len, 2),
        "p90_length": round(p90_len, 2),
        "c_S": round(c_S, 5),
        "c_L": round(c_L, 5),
        "delta_d3": round(c_L - c_S, 5),
    }


def calibrate_lmax_step0(
    model: nn.Module,
    tokenizer: Any,
    calib_recs: list[dict[str, Any]],
    *,
    pad_id: int,
    eos_ids: list[int],
    device: torch.device,
    is_smoke: bool,
    target_ptrunc: float = 0.28,
    probe_cap: int = 768,
    min_lmax: int = 256,
    max_lmax: int = 640,
    seed: int = 42,
) -> dict[str, Any]:
    """Measure Step-0 response length quantiles and pick L_max so P_trunc(0) starts in the 20%-35% active zone."""
    if is_smoke:
        return {"calibrated": False, "chosen_lmax": 28, "note": "smoke fixed L_max=28 (natural P_trunc ~35-45%)"}

    print(
        f"[Calib] Probing Step-0 CoT length distribution on {len(calib_recs)} prompts x 2 rollouts (cap={probe_cap})...",
        flush=True,
    )
    all_lens: list[int] = []
    all_r: list[float] = []
    all_tr: list[bool] = []
    bs = 12
    for s0 in range(0, len(calib_recs), bs):
        sub = calib_recs[s0 : s0 + bs]
        roll = generate_batch_rollouts(
            model, tokenizer, sub,
            group_size=2, max_new_tokens=probe_cap, temperature=1.0, top_p=1.0,
            pad_id=pad_id, eos_ids=eos_ids, device=device, is_smoke=False, step_seed=seed + 777 + s0,
        )
        all_lens.extend(roll["lengths"])
        all_r.extend(roll["rewards"])
        all_tr.extend(roll["truncated"])

    arr = np.asarray(all_lens, dtype=np.float64)
    q_target = 100.0 * (1.0 - target_ptrunc)
    raw_lmax = float(np.percentile(arr, q_target))
    # Round to nearest multiple of 16 and clamp cleanly
    chosen = int(round(raw_lmax / 16.0) * 16)
    chosen = max(min_lmax, min(max_lmax, chosen))
    est_ptrunc = float(np.mean(arr >= chosen))
    stats = summarize_rollout_metrics(all_r, all_tr, all_lens)
    info = {
        "calibrated": True,
        "probe_cap": probe_cap,
        "n_samples": len(all_lens),
        "p25": round(float(np.percentile(arr, 25)), 1),
        "p50": round(float(np.percentile(arr, 50)), 1),
        "p70": round(float(np.percentile(arr, 70)), 1),
        "p75": round(float(np.percentile(arr, 75)), 1),
        "p90": round(float(np.percentile(arr, 90)), 1),
        "chosen_lmax": chosen,
        "estimated_step0_ptrunc": round(est_ptrunc, 4),
        "probe_baseline_stats": stats,
    }
    print(
        f"[Calib] Quantiles p50={info['p50']} p70={info['p70']} p90={info['p90']} -> "
        f"chosen L_max={chosen} (est step-0 P_trunc={est_ptrunc:.3f}, c_S={stats['c_S']:.3f}, c_L={stats['c_L']:.3f})",
        flush=True,
    )
    return info


# =============================================================================
# 5. Main 5-Arm E1.1 Training & Held-Out Eval Loop
# =============================================================================


ARMS_E11 = ("unmasked", "trl_keep", "trl_keep_sop", "drop", "unmasked_sop")


def evaluate_heldout(
    model: nn.Module,
    tokenizer: Any,
    eval_recs: list[dict[str, Any]],
    *,
    max_new_tokens: int,
    pad_id: int,
    eos_ids: list[int],
    device: torch.device,
    is_smoke: bool,
    eval_seed: int,
    eval_batch_size: int = 16,
) -> dict[str, float]:
    """Deterministic held-out GSM8K pass@1 evaluation at specified completion cap."""
    all_r: list[float] = []
    all_tr: list[bool] = []
    all_len: list[int] = []
    bs = len(eval_recs) if is_smoke else eval_batch_size
    for e0 in range(0, len(eval_recs), bs):
        sub = eval_recs[e0 : e0 + bs]
        roll = generate_batch_rollouts(
            model, tokenizer, sub,
            group_size=1, max_new_tokens=max_new_tokens,
            temperature=(1.0 if is_smoke else 0.7), top_p=0.95,
            pad_id=pad_id, eos_ids=eos_ids, device=device, is_smoke=is_smoke,
            step_seed=eval_seed + e0,
        )
        all_r.extend(roll["rewards"])
        all_tr.extend(roll["truncated"])
        all_len.extend(roll["lengths"])
    m = summarize_rollout_metrics(all_r, all_tr, all_len)
    m["pass_at_1"] = m["J"]
    return m


def run_e11_experiment(args: argparse.Namespace) -> dict[str, Any]:
    t_all = time.perf_counter()
    unit_receipt = run_unit_assertions()
    print(
        f"[E1.1 Unit Assertions] PASS (keep_res={unit_receipt['keep_theorem_residual']:.2e}, "
        f"drop_res={unit_receipt['drop_theorem_residual']:.2e}, "
        f"sim3_P_trunc={unit_receipt['sim3_p_trunc_ordering']})",
        flush=True,
    )

    is_smoke = bool(args.smoke or args.cpu_smoke)
    if is_smoke:
        device = torch.device("cpu")
        model, pad_id, eos_ids = build_smoke_qwen2(args.seed)
        model.to(device)
        tokenizer = None
        train_recs = [{"id": f"s_tr_{i}", "question": f"q{i}", "prompt": f"p{i}", "gold": float(i)} for i in range(24)]
        eval_recs = [{"id": f"s_ev_{i}", "question": f"eq{i}", "prompt": f"ep{i}", "gold": float(i)} for i in range(12)]
        model_name = "Qwen2ForCausalLM(smoke:2L,H64,V32)"
        steps = args.steps if args.steps > 0 else 4
        batch_prompts = args.batch_prompts if args.batch_prompts > 0 else 4
        group_size = args.group_size if args.group_size > 0 else 4
        eval_every = args.eval_every if args.eval_every > 0 else 2
        mb_size = 8
        lr = args.lr if args.lr > 0 else 5e-4
        l_max = args.max_new_tokens if args.max_new_tokens > 0 else 28
        calib_info = calibrate_lmax_step0(
            model, tokenizer, train_recs[:8], pad_id=pad_id, eos_ids=eos_ids, device=device, is_smoke=True, seed=args.seed
        )
        run_2x_eval = False
    else:
        if not torch.cuda.is_available():
            raise RuntimeError("Non-smoke mode requires CUDA GPU; pass --smoke for CPU verification.")
        from transformers import AutoModelForCausalLM, AutoTokenizer

        device = torch.device("cuda")
        model_name = args.model or ("Qwen/Qwen3-4B" if args.flagship else "Qwen/Qwen2.5-1.5B-Instruct")
        gpu_name = torch.cuda.get_device_name(0)
        vram_gb = round(torch.cuda.get_device_properties(0).total_memory / (1024**3), 2)
        print(f"=== [E1.1] Loading {model_name} on {gpu_name} ({vram_gb} GiB) ===", flush=True)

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

        steps = args.steps if args.steps > 0 else (160 if args.flagship else 48)
        batch_prompts = args.batch_prompts if args.batch_prompts > 0 else (16 if not args.flagship else 16)
        group_size = args.group_size if args.group_size > 0 else 8
        eval_every = args.eval_every if args.eval_every > 0 else (40 if args.flagship else 12)
        mb_size = args.microbatch_size
        lr = args.lr if args.lr > 0 else (3e-5 if args.train_mode == "lora" else 2e-6)
        n_eval = 96 if args.flagship else 48
        train_recs, eval_recs = load_e11_datasets(tokenizer, n_train=max(400, steps * batch_prompts), n_eval=n_eval, seed=args.seed)

        if args.max_new_tokens > 0:
            l_max = args.max_new_tokens
            calib_info = {"calibrated": False, "chosen_lmax": l_max, "note": "explicit --max-new-tokens"}
        else:
            calib_info = calibrate_lmax_step0(
                model, tokenizer, train_recs[:24],
                pad_id=pad_id, eos_ids=eos_ids, device=device, is_smoke=False,
                target_ptrunc=0.28, probe_cap=768, min_lmax=288, max_lmax=576, seed=args.seed,
            )
            l_max = int(calib_info["chosen_lmax"])
        run_2x_eval = True

    l_cache = max(4, l_max // 4)

    if args.train_mode == "lora":
        trainable = inject_lora(model, r=(8 if is_smoke else 32), alpha=(16.0 if is_smoke else 64.0))
    else:
        for p in model.parameters():
            p.requires_grad_(True)
        trainable = list(model.parameters())

    init_snap = snapshot_params_cpu(trainable)
    n_trainable = sum(p.numel() for p in trainable)
    print(
        f"[E1.1] Mode={'smoke' if is_smoke else ('flagship' if args.flagship else 'canary')} | "
        f"train_mode={args.train_mode} ({n_trainable:,} trainable params) | "
        f"steps={steps} B={batch_prompts} G={group_size} L_max={l_max} L_cache={l_cache} lr={lr}",
        flush=True,
    )

    out_path = args.out_dir / args.out_name
    receipt: dict[str, Any] = {
        "experiment": "E1.1_trl_overlong_masking",
        "mode": "smoke" if is_smoke else ("flagship" if args.flagship else "canary"),
        "model": model_name,
        "device": str(device),
        "gpu_name": torch.cuda.get_device_name(0) if device.type == "cuda" else "cpu",
        "seed": args.seed,
        "train_mode": args.train_mode,
        "trainable_params": n_trainable,
        "hyperparams": {
            "steps": steps,
            "batch_prompts": batch_prompts,
            "group_size": group_size,
            "L_max": l_max,
            "L_cache": l_cache,
            "lr": lr,
            "eval_every": eval_every,
            "temperature": 1.0,
            "top_p": 1.0,
            "beta_kl": 0.0,
            "eps_std": 1e-4,
        },
        "calibration": calib_info,
        "unit_assertions": unit_receipt,
        "arms": {},
        "status": "running",
    }
    atomic_write_json(out_path, receipt)

    # Shared step-0 held-out eval (identical across all 5 arms!)
    restore_params_cpu(trainable, init_snap)
    ev0 = evaluate_heldout(
        model, tokenizer, eval_recs, max_new_tokens=l_max, pad_id=pad_id, eos_ids=eos_ids,
        device=device, is_smoke=is_smoke, eval_seed=args.seed + 9000,
    )
    ev0_2x = (
        evaluate_heldout(
            model, tokenizer, eval_recs[: min(32, len(eval_recs))], max_new_tokens=min(1024, l_max * 2),
            pad_id=pad_id, eos_ids=eos_ids, device=device, is_smoke=is_smoke, eval_seed=args.seed + 9500,
        )
        if run_2x_eval
        else None
    )
    print(
        f"[E1.1 Step 0 Eval] pass@1={ev0['pass_at_1']:.4f} P_trunc={ev0['P_trunc']:.4f} "
        f"phi_keep={ev0['phi_keep']:.4f} q_drop={ev0['q_drop']:.4f} len={ev0['mean_length']:.1f}",
        flush=True,
    )

    arms_to_run = [a for a in ARMS_E11 if (not args.arms or a in args.arms)]

    for arm in arms_to_run:
        t_arm = time.perf_counter()
        restore_params_cpu(trainable, init_snap)
        opt = torch.optim.AdamW(trainable, lr=lr, betas=(0.9, 0.999), weight_decay=0.0)

        arm_data: dict[str, Any] = {
            "arm": arm,
            "status": "running",
            "step_logs": [],
            "eval_trajectory": [{"step": 0, **ev0, **({"eval_2x_lmax": ev0_2x} if ev0_2x else {})}],
        }
        receipt["arms"][arm] = arm_data
        atomic_write_json(out_path, receipt)

        for step in range(1, steps + 1):
            step_seed = args.seed + step * 1009
            batch_recs = [train_recs[((step - 1) * batch_prompts + b) % len(train_recs)] for b in range(batch_prompts)]

            roll = generate_batch_rollouts(
                model, tokenizer, batch_recs,
                group_size=group_size, max_new_tokens=l_max, temperature=1.0, top_p=1.0,
                pad_id=pad_id, eos_ids=eos_ids, device=device, is_smoke=is_smoke, step_seed=step_seed,
            )

            acc_rewards = roll["rewards"]
            truncated = roll["truncated"]
            lengths = roll["lengths"]

            # Apply DAPO Soft Overlong Punishment for `trl_keep_sop` and `unmasked_sop`
            eff_rewards: list[float] = []
            sop_penalties: list[float] = []
            for r_acc, is_tr, rlen in zip(acc_rewards, truncated, lengths):
                pen = soft_overlong_punishment(l_max if is_tr else rlen, l_max, l_cache)
                sop_penalties.append(pen)
                if arm in ("trl_keep_sop", "unmasked_sop"):
                    eff_rewards.append(r_acc + pen)
                else:
                    eff_rewards.append(r_acc)

            # Group-wise advantage & loss mask matching exact TRL KEEP / DROP / Unmasked formulas
            n_seq = len(acc_rewards)
            adv_all = np.zeros(n_seq, dtype=np.float32)
            seq_mask_all = np.zeros(n_seq, dtype=np.float32)
            for b in range(batch_prompts):
                s0 = b * group_size
                s1 = s0 + group_size
                adv_g, mask_g = compute_group_advantages_e11(eff_rewards[s0:s1], truncated[s0:s1], arm, eps=1e-4)
                adv_all[s0:s1] = adv_g
                seq_mask_all[s0:s1] = mask_g

            adv_t = torch.from_numpy(adv_all).to(device)
            smask_t = torch.from_numpy(seq_mask_all).to(device)
            eff_rmask = roll["rmask"] * smask_t.unsqueeze(-1)

            # Normalization denominator: DAPO active-token sum for `trl_keep_sop`, Dr. GRPO constant denom otherwise
            if arm == "trl_keep_sop":
                denom = float(max(1.0, eff_rmask.sum().item()))
            else:
                denom = float(batch_prompts * group_size * l_max)

            opt.zero_grad(set_to_none=True)
            model.train()
            active_weights = (adv_t * smask_t).abs()
            grad_norm_val = 0.0

            if float(active_weights.max().item()) > 0.0 and float(eff_rmask.sum().item()) > 0.0:
                gen_ids = roll["gen_ids"]
                full_attn = roll["full_attn"]
                for m0 in range(0, n_seq, mb_size):
                    m1 = min(n_seq, m0 + mb_size)
                    w_mb = adv_t[m0:m1] * smask_t[m0:m1]
                    rm_mb = eff_rmask[m0:m1]
                    if float(w_mb.abs().max().item()) == 0.0 or float(rm_mb.sum().item()) == 0.0:
                        continue
                    out_mb = model(
                        input_ids=gen_ids[m0:m1, :-1],
                        attention_mask=full_attn[m0:m1, :-1],
                        use_cache=False,
                    )
                    lp_mb = token_logprobs_from_logits(out_mb.logits, gen_ids[m0:m1, 1:])
                    loss_mb = -(lp_mb * rm_mb * w_mb.unsqueeze(-1)).sum() / denom
                    loss_mb.backward()

                grad_norm_val = float(torch.nn.utils.clip_grad_norm_(trainable, 1.0).item())
                opt.step()

            step_stats = summarize_rollout_metrics(acc_rewards, truncated, lengths)
            step_stats["step"] = step
            step_stats["mean_sop_penalty"] = round(float(np.mean(sop_penalties)), 4)
            step_stats["active_seq_frac"] = round(float(seq_mask_all.mean()), 4)
            step_stats["grad_norm"] = round(grad_norm_val, 5)
            arm_data["step_logs"].append(step_stats)

            if step % eval_every == 0 or step == steps:
                ev = evaluate_heldout(
                    model, tokenizer, eval_recs, max_new_tokens=l_max, pad_id=pad_id, eos_ids=eos_ids,
                    device=device, is_smoke=is_smoke, eval_seed=args.seed + 9000,
                )
                ev_entry: dict[str, Any] = {"step": step, **ev}
                if run_2x_eval and step == steps:
                    ev_entry["eval_2x_lmax"] = evaluate_heldout(
                        model, tokenizer, eval_recs[: min(32, len(eval_recs))], max_new_tokens=min(1024, l_max * 2),
                        pad_id=pad_id, eos_ids=eos_ids, device=device, is_smoke=is_smoke, eval_seed=args.seed + 9500,
                    )
                arm_data["eval_trajectory"].append(ev_entry)
                print(
                    f"  [E1.1 | {arm:13s}] step {step:3d}/{steps} | "
                    f"train J={step_stats['J']:.3f} P_tr={step_stats['P_trunc']:.3f} len={step_stats['mean_length']:5.1f} | "
                    f"eval pass@1={ev['pass_at_1']:.3f} P_tr={ev['P_trunc']:.3f} phi={ev['phi_keep']:.3f} q={ev['q_drop']:.3f}",
                    flush=True,
                )
                # Incremental atomic flush after every eval checkpoint!
                atomic_write_json(out_path, receipt)

            del roll
            if device.type == "cuda" and step % 8 == 0:
                torch.cuda.empty_cache()

        tr_tail = arm_data["step_logs"][-max(1, min(5, len(arm_data["step_logs"]))) :]
        ev_first = arm_data["eval_trajectory"][0]
        ev_last = arm_data["eval_trajectory"][-1]
        arm_data["status"] = "completed"
        arm_data["runtime_seconds"] = round(time.perf_counter() - t_arm, 2)
        arm_data["summary"] = {
            "eval_initial_pass1": ev_first["pass_at_1"],
            "eval_final_pass1": ev_last["pass_at_1"],
            "eval_delta_pass1": round(ev_last["pass_at_1"] - ev_first["pass_at_1"], 5),
            "eval_initial_p_trunc": ev_first["P_trunc"],
            "eval_final_p_trunc": ev_last["P_trunc"],
            "eval_delta_p_trunc": round(ev_last["P_trunc"] - ev_first["P_trunc"], 5),
            "eval_final_phi_keep": ev_last["phi_keep"],
            "eval_final_q_drop": ev_last["q_drop"],
            "train_tail_J": round(float(np.mean([s["J"] for s in tr_tail])), 5),
            "train_tail_P_trunc": round(float(np.mean([s["P_trunc"] for s in tr_tail])), 5),
            "train_tail_mean_len": round(float(np.mean([s["mean_length"] for s in tr_tail])), 2),
        }
        atomic_write_json(out_path, receipt)
        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()

    receipt["status"] = "completed"
    receipt["total_runtime_seconds"] = round(time.perf_counter() - t_all, 2)
    receipt["comparison_table"] = {
        arm: receipt["arms"][arm]["summary"] for arm in arms_to_run if "summary" in receipt["arms"][arm]
    }
    atomic_write_json(out_path, receipt)
    print(f"\n=== [E1.1 COMPLETE in {receipt['total_runtime_seconds']:.2f}s] -> {out_path} ===", flush=True)
    return receipt


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="E1.1: TRL Overlong Truncation Masking (5-Arm RLVR Suite).")
    p.add_argument("--smoke", action="store_true", help="CPU smoke test with tiny 2-layer Qwen2ForCausalLM (<20s).")
    p.add_argument("--cpu-smoke", action="store_true", help="Alias for --smoke.")
    p.add_argument("--canary", action="store_true", help="H200 Tier-1 canary mode (Qwen2.5-1.5B-Instruct).")
    p.add_argument("--flagship", action="store_true", help="Tier-2 flagship mode (Qwen3-4B, longer steps).")
    p.add_argument("--model", type=str, default="", help="Override HuggingFace model ID.")
    p.add_argument("--out-dir", type=Path, default=Path("/tmp/e1_1_out"), help="Output directory for JSON receipts.")
    p.add_argument("--seed", type=int, default=42, help="Master random seed.")
    p.add_argument("--train-mode", choices=["lora", "full"], default="lora", help="LoRA r=32 or full-weight BF16.")
    p.add_argument("--steps", type=int, default=0, help="Override training steps per arm.")
    p.add_argument("--batch-prompts", type=int, default=0, help="Override prompts per step.")
    p.add_argument("--group-size", type=int, default=0, help="Override rollouts per prompt G.")
    p.add_argument("--max-new-tokens", type=int, default=0, help="Override L_max (0 = auto-calibrate in canary).")
    p.add_argument("--eval-every", type=int, default=0, help="Override held-out eval frequency.")
    p.add_argument("--microbatch-size", type=int, default=16, help="Backward pass microbatch size.")
    p.add_argument("--lr", type=float, default=0.0, help="Override learning rate.")
    p.add_argument("--arms", nargs="*", choices=list(ARMS_E11), default=None, help="Subset of arms to run.")
    p.add_argument("--out-name", type=str, default="e1_1_overlong_masking.json", help="Output JSON filename.")
    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    run_e11_experiment(args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
