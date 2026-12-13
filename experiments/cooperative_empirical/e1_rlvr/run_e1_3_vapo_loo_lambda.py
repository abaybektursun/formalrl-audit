#!/usr/bin/env python3
"""Track E1.3 — VAPO Future-Anticipating lambda(l_i) vs. Cooperative Causal LOO lambda(bar_l_{-i}).

Self-contained pure PyTorch + HuggingFace `transformers` + `datasets` Actor-Critic PPO/VAPO suite
verifying FormalRL-Audit's VAPO GAE unbiasedness theorem on TWO benchmarks:

  Benchmark A — `gsm8k_parity`:
    Deterministic verifiable math (`openai/gsm8k`) confirming that replacing VAPO's anticipating
    `lambda(l_i)` with zero-bias causal LOO `lambda(bar_l_{-i})` preserves or improves math pass@1
    while eliminating prefix future-length covariance bias.

  Benchmark B — `toolmath_flaky_repl`:
    Stochastic multi-turn Python-REPL math benchmark (`p_env = 0.45` flaky sandbox timeout) where
    choosing `<tool>` gives short, high-accuracy completions on success (~55%) and long fallback
    reasoning trajectories on sandbox timeout (~45%), directly triggering VAPO's theoretical failure
    regime (negative prefix advantage bias suppressing `<tool>` adoption) — cleanly repaired by
    causal LOO `lambda(bar_l_{-i})` and causal prefix `lambda_t`.

  4 Arms (identical prompt order, shared warm-started critic snapshot, matched seeds):
    1. `const_lambda_095`     : Fixed lambda = 0.95
    2. `vapo_total_len`       : VAPO lambda(l_i) = clip(1 - 1 / (alpha * l_i), 0, 1)  [BIASED]
    3. `causal_loo_lambda`    : Cooperative LOO lambda(bar_l_{-i})                     [EXACT 0 BIAS]
    4. `causal_prefix_lambda` : Cooperative causal prefix lambda_t (G=1 compatible)    [EXACT 0 BIAS]

Modes:
  --smoke / --cpu-smoke : Tiny 2-layer synthetic `Qwen2ForCausalLM` + value head on CPU (< 20s).
  --canary              : `Qwen/Qwen2.5-1.5B-Instruct` BF16 on 1x H200 (~30-40 min).
  --flagship            : Multi-seed / larger-model mode for Tier-2.

Writes atomic incremental JSON receipts to `<out-dir>/e1_3_vapo_loo_lambda.json` after EVERY eval checkpoint.
"""

from __future__ import annotations

import argparse
import ast
from fractions import Fraction
import gc
import io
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
# 1. Exact VAPO / LOO / Prefix GAE Formulas & Rational Stage-0 Unit Assertions
# =============================================================================


def vapo_lambda_scalar(length: float, alpha: float = 0.05) -> float:
    denom = alpha * max(float(length), 1e-8)
    if denom <= 1.0:
        return 0.0
    return float(max(0.0, min(1.0, 1.0 - 1.0 / denom)))


def compute_loo_lengths(lengths: list[int], group_size: int) -> list[float]:
    """Exact leave-one-out group mean length `bar_l_{-i} = (sum_j l_j - l_i) / (G - 1)`."""
    n = len(lengths)
    assert n % group_size == 0
    out: list[float] = []
    for s0 in range(0, n, group_size):
        grp = lengths[s0 : s0 + group_size]
        tot = float(sum(grp))
        if group_size <= 1:
            out.extend([float(x) for x in grp])
        else:
            denom = float(group_size - 1)
            for x in grp:
                out.append((tot - float(x)) / denom)
    return out


def compute_gae_sequence(
    values_seq: np.ndarray,
    reward: float,
    mode: str,
    *,
    loo_length: float | None = None,
    alpha: float = 0.05,
    const_lambda: float = 0.95,
    prefix_t0: int = 25,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute exact GAE advantages `(adv, deltas, lam_per_step)` for one trajectory (gamma = 1.0).

    `values_seq` has shape `(L,)` containing `V(s_0), ..., V(s_{L-1})`.
    Terminal reward `reward` is delivered at step `L - 1` with `V(s_L) = 0`.
    """
    L = int(values_seq.shape[0])
    assert L >= 1
    next_v = np.empty(L, dtype=np.float64)
    if L > 1:
        next_v[:-1] = values_seq[1:]
    next_v[-1] = 0.0
    rews = np.zeros(L, dtype=np.float64)
    rews[-1] = float(reward)
    deltas = rews + next_v - values_seq

    if mode == "const_lambda_095":
        lams = np.full(L, float(const_lambda), dtype=np.float64)
    elif mode == "vapo_total_len":
        lams = np.full(L, vapo_lambda_scalar(float(L), alpha=alpha), dtype=np.float64)
    elif mode == "causal_loo_lambda":
        assert loo_length is not None
        lams = np.full(L, vapo_lambda_scalar(float(loo_length), alpha=alpha), dtype=np.float64)
    elif mode == "causal_prefix_lambda":
        t_idx = np.maximum(np.arange(1, L + 1, dtype=np.float64), float(prefix_t0))
        lams = np.clip(1.0 - 1.0 / np.maximum(alpha * t_idx, 1e-8), 0.0, 1.0)
    else:
        raise ValueError(f"Unknown E1.3 lambda mode: {mode}")

    adv = np.zeros(L, dtype=np.float64)
    running = 0.0
    for t in range(L - 1, -1, -1):
        running = deltas[t] + lams[t] * running
        adv[t] = running
    return adv, deltas, lams


def safe_eval_python_math(code: str) -> tuple[bool, str]:
    """Strictly sandboxed AST-validated safe Python math evaluator (zero subprocess overhead, zero IO/imports)."""
    code = code.strip()
    if not code or len(code) > 1500:
        return False, "Error: empty or overly long code block."

    # Strip markdown fences if present
    code = re.sub(r"^```(?:python)?\s*", "", code, flags=re.IGNORECASE)
    code = re.sub(r"\s*```$", "", code)

    try:
        tree = ast.parse(code, mode="exec")
    except SyntaxError as exc:
        return False, f"SyntaxError: {exc.msg}"

    # Whitelist safe AST nodes (arithmetic, assignments, comprehensions, simple for-loops, math calls, print)
    allowed_nodes = (
        ast.Module, ast.Expr, ast.Assign, ast.AugAssign, ast.Name, ast.Load, ast.Store,
        ast.Constant, ast.BinOp, ast.UnaryOp, ast.BoolOp, ast.Compare, ast.IfExp, ast.If,
        ast.For, ast.Call, ast.List, ast.Tuple, ast.Set, ast.Dict, ast.Subscript, ast.Slice,
        ast.ListComp, ast.GeneratorExp, ast.comprehension, ast.Attribute,
        ast.Add, ast.Sub, ast.Mult, ast.Div, ast.FloorDiv, ast.Mod, ast.Pow,
        ast.UAdd, ast.USub, ast.Eq, ast.NotEq, ast.Lt, ast.LtE, ast.Gt, ast.GtE,
        ast.And, ast.Or, ast.Not, ast.In, ast.NotIn,
    )
    for node in ast.walk(tree):
        if not isinstance(node, allowed_nodes):
            return False, f"Disallowed syntax: {type(node).__name__}"
        if isinstance(node, ast.Attribute) and node.attr.startswith("_"):
            return False, "Disallowed private attribute"
        if isinstance(node, ast.Name) and node.id.startswith("_"):
            return False, "Disallowed private name"
        if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Pow):
            if isinstance(node.right, ast.Constant) and isinstance(node.right.value, (int, float)):
                if abs(node.right.value) > 200:
                    return False, "Exponent too large"

    # Safe bounded range to avoid accidental infinite / huge loops
    def safe_range(*r_args: int) -> range:
        r = range(*r_args)
        if len(r) > 5000:
            raise ValueError("range exceeds safe limit 5000")
        return r

    buf = io.StringIO()

    def safe_print(*p_args: Any, **p_kwargs: Any) -> None:
        print(*p_args, file=buf, **{k: v for k, v in p_kwargs.items() if k in ("sep", "end")})

    safe_globals: dict[str, Any] = {
        "__builtins__": {},
        "abs": abs,
        "min": min,
        "max": max,
        "sum": sum,
        "len": len,
        "int": int,
        "float": float,
        "round": round,
        "pow": pow,
        "divmod": divmod,
        "range": safe_range,
        "list": list,
        "tuple": tuple,
        "set": set,
        "sorted": sorted,
        "enumerate": enumerate,
        "zip": zip,
        "print": safe_print,
        "math": math,
        "gcd": math.gcd,
        "lcm": math.lcm,
        "factorial": lambda n: math.factorial(n) if 0 <= n <= 50 else (_ for _ in ()).throw(ValueError("n>50")),
        "comb": math.comb,
        "isqrt": math.isqrt,
        "Fraction": Fraction,
    }
    safe_locals: dict[str, Any] = {}

    try:
        # If last statement is a bare expression, capture its value too
        last_val = None
        if tree.body and isinstance(tree.body[-1], ast.Expr):
            init_mod = ast.Module(body=tree.body[:-1], type_ignores=[])
            if init_mod.body:
                exec(compile(init_mod, "<repl>", "exec"), safe_globals, safe_locals)
            last_expr = ast.Expression(body=tree.body[-1].value)
            last_val = eval(compile(last_expr, "<repl>", "eval"), safe_globals, safe_locals)
        else:
            exec(compile(tree, "<repl>", "exec"), safe_globals, safe_locals)
    except Exception as exc:
        return False, f"RuntimeError: {type(exc).__name__}: {exc}"

    out_str = buf.getvalue().strip()
    if not out_str and last_val is not None:
        out_str = str(last_val)
    if not out_str:
        # Fallback: look for `ans` or `result` variable
        for k in ("ans", "answer", "result", "res", "total"):
            if k in safe_locals:
                out_str = str(safe_locals[k])
                break
    if not out_str:
        return False, "Error: code produced no output."
    return True, out_str[:120]


def run_unit_assertions() -> dict[str, Any]:
    """Exact Stage-0 rational VAPO vs LOO vs Prefix unbiasedness + GAE & sandbox checks."""
    t0 = time.perf_counter()
    alpha_f = Fraction(1, 20)

    def vapo_lam_f(L: Fraction | int) -> Fraction:
        val = Fraction(1, 1) - Fraction(1, 1) / (alpha_f * L)
        return max(Fraction(0, 1), min(Fraction(1, 1), val))

    def root_gae_gap(
        lam_c: Fraction, lam_e: Fraction, lam_y: Fraction,
        rho: Fraction, u: Fraction, v: Fraction, k: int, prefix_mode: bool = False,
    ) -> tuple[Fraction, Fraction]:
        V0 = rho * u + (1 - rho) * v
        if not prefix_mode:
            A0_xc = (u - V0) + (lam_c ** k) * (1 - u)
            A0_xe = (u - V0) + (lam_e ** k) * (-u)
            A0_yw = (v - V0) + lam_y * (1 - v)
            A0_yl = (v - V0) + lam_y * (-v)
        else:
            W_k = Fraction(1, 1)
            for j in range(k):
                t_eff = max(j + 1, 25)
                W_k *= Fraction(1, 1) - Fraction(1, 1) / (alpha_f * t_eff)
            W_1 = Fraction(1, 1) - Fraction(1, 1) / (alpha_f * 25)
            A0_xc = (u - V0) + W_k * (1 - u)
            A0_xe = (u - V0) + W_k * (-u)
            A0_yw = (v - V0) + W_1 * (1 - v)
            A0_yl = (v - V0) + W_1 * (-v)
        E_x = u * A0_xc + (1 - u) * A0_xe
        E_y = v * A0_yw + (1 - v) * A0_yl
        return (u - v), (E_x - E_y)

    witnesses = [
        ("toy_k1", Fraction(1, 2), Fraction(1, 2), Fraction(23, 50), 1, 100, 1000, 100),
        ("realistic_k100", Fraction(1, 2), Fraction(1, 2), Fraction(2, 5), 100, 1000, 4000, 1000),
        ("env_random_k500", Fraction(1, 2), Fraction(1, 2), Fraction(9, 20), 500, 2000, 8000, 2000),
    ]
    witness_receipts: dict[str, Any] = {}
    for wname, rho, u, v, k, lc, le, ly in witnesses:
        tg, eg_vapo = root_gae_gap(vapo_lam_f(lc), vapo_lam_f(le), vapo_lam_f(ly), rho, u, v, k)
        _, eg_pref = root_gae_gap(Fraction(0), Fraction(0), Fraction(0), rho, u, v, k, prefix_mode=True)
        assert tg > 0 and eg_vapo < 0, f"Expected VAPO sign reversal on {wname}"
        assert eg_pref == tg, f"Causal prefix not exact 0 bias on {wname}"
        probs = [rho * u, rho * (1 - u), 1 - rho]
        for G in (2, 4, 8):
            Gm1 = G - 1
            E_loo = Fraction(0, 1)
            for nc in range(Gm1 + 1):
                for ne in range(Gm1 - nc + 1):
                    ny = Gm1 - nc - ne
                    coeff = math.comb(Gm1, nc) * math.comb(Gm1 - nc, ne)
                    p_cfg = coeff * (probs[0] ** nc) * (probs[1] ** ne) * (probs[2] ** ny)
                    l_bar = Fraction(nc * lc + ne * le + ny * ly, Gm1)
                    lam_loo = vapo_lam_f(l_bar)
                    _, eg_cfg = root_gae_gap(lam_loo, lam_loo, lam_loo, rho, u, v, k)
                    E_loo += p_cfg * eg_cfg
            assert E_loo == tg, f"LOO failed exact zero bias for G={G} on {wname}: {E_loo} != {tg}"
        witness_receipts[wname] = {
            "true_q_gap": round(float(tg), 6),
            "vapo_gap": round(float(eg_vapo), 6),
            "vapo_bias": round(float(eg_vapo - tg), 6),
            "loo_bias_G2_4_8": 0.0,
            "prefix_bias": 0.0,
        }

    # Check GAE telescoping identity at lambda=1.0 -> adv[t] == R - V[t]
    v_test = np.array([0.2, 0.4, 0.55, 0.7, 0.9], dtype=np.float64)
    adv_mc, _, _ = compute_gae_sequence(v_test, 1.0, "const_lambda_095", const_lambda=1.0)
    assert np.allclose(adv_mc, 1.0 - v_test, atol=1e-12), "GAE at lambda=1 must equal exact R - V(s_t)"

    # Check LOO excludes self length
    loo_l = compute_loo_lengths([100, 200, 300, 600], group_size=4)
    assert np.allclose(loo_l, [1100 / 3, 1000 / 3, 900 / 3, 600 / 3], atol=1e-12)

    # Check safe Python math sandbox
    ok1, res1 = safe_eval_python_math("x = 17**3 + 23 * 41\nprint(x)")
    assert ok1 and res1 == str(17**3 + 23 * 41), f"Sandbox eval failed: {ok1}, {res1}"
    ok2, _ = safe_eval_python_math("import os\nos.system('echo hi')")
    assert not ok2, "Sandbox must block imports"

    return {
        "passed": True,
        "rational_witnesses": witness_receipts,
        "gae_telescoping_checked": True,
        "sandbox_checked": True,
        "elapsed_seconds": round(time.perf_counter() - t0, 4),
    }


# =============================================================================
# 2. Math Parser, GSM8K Loader & ToolMath-FlakyREPL Problem Generator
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


def extract_numeric_answer(text: str) -> float | None:
    boxed = _extract_last_boxed(text)
    if boxed is not None:
        m = re.search(r"[-+]?[0-9][0-9,]*(?:\.[0-9]+)?", boxed)
        if m:
            try:
                return float(m.group(0).replace(",", ""))
            except ValueError:
                pass
    m_hash = re.search(r"####\s*\$?\s*([-+]?[0-9][0-9,]*(?:\.[0-9]+)?)", text)
    if m_hash:
        try:
            return float(m_hash.group(1).replace(",", ""))
        except ValueError:
            pass
    nums = re.findall(r"[-+]?[0-9][0-9,]*(?:\.[0-9]+)?", text)
    if nums:
        try:
            return float(nums[-1].replace(",", ""))
        except ValueError:
            pass
    return None


def verify_exact_answer(text: str, gold: float) -> float:
    pred = extract_numeric_answer(text)
    if pred is None:
        return 0.0
    return 1.0 if abs(pred - gold) <= 1e-4 * max(1.0, abs(gold)) else 0.0


GSM8K_SYS_PROMPT = (
    "Solve the math problem step by step and place your final numeric answer inside \\boxed{}."
)

TOOLMATH_SYS_PROMPT = (
    "You are solving an exact integer math problem. You have TWO strategies:\n"
    "1. `<tool>`: Write a concise Python expression inside `<code>...</code>` to compute the exact value "
    "(e.g. `<tool><code>print(347 * 289 - 194)</code></tool>`). The environment executes it and returns `<obs>...</obs>`.\n"
    "2. `<direct>`: Solve directly without Python and give `\\boxed{answer}`.\n"
    "Begin your response with either `<tool>` or `<direct>`, and end with your final integer inside `\\boxed{}`."
)


def format_chat_prompt(tokenizer: Any, system_msg: str, user_msg: str) -> str:
    if tokenizer is not None and hasattr(tokenizer, "apply_chat_template") and getattr(tokenizer, "chat_template", None):
        msgs = [
            {"role": "system", "content": system_msg},
            {"role": "user", "content": user_msg},
        ]
        try:
            return str(tokenizer.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True))
        except Exception:
            pass
    return f"{system_msg}\n\nProblem: {user_msg}\n\nResponse:\n"


def load_gsm8k_split(tokenizer: Any, n_train: int, n_eval: int, seed: int) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    rng = random.Random(seed)
    tr, ev = [], []
    try:
        from datasets import load_dataset  # type: ignore[import-not-found]

        ds_tr = load_dataset("openai/gsm8k", "main", split="train")
        for idx, row in enumerate(ds_tr):
            g = _extract_gsm8k_gold(str(row["answer"]))
            if g is not None:
                q = str(row["question"]).strip()
                tr.append({"id": f"gsm_tr_{idx}", "question": q, "gold": g, "prompt": format_chat_prompt(tokenizer, GSM8K_SYS_PROMPT, q)})
        ds_ev = load_dataset("openai/gsm8k", "main", split="test")
        for idx, row in enumerate(ds_ev):
            g = _extract_gsm8k_gold(str(row["answer"]))
            if g is not None:
                q = str(row["question"]).strip()
                ev.append({"id": f"gsm_ev_{idx}", "question": q, "gold": g, "prompt": format_chat_prompt(tokenizer, GSM8K_SYS_PROMPT, q)})
        rng.shuffle(tr)
        rng.shuffle(ev)
    except Exception as exc:
        print(f"[WARN] datasets gsm8k load failed ({exc}); using synthetic arithmetic fallback.", flush=True)

    while len(tr) < n_train:
        a, b, c = rng.randint(12, 85), rng.randint(4, 19), rng.randint(5, 45)
        q = f"A shop sells {a} packs of {b} cards and gives away {c} bonus cards. How many cards in total?"
        tr.append({"id": f"s_gsm_tr_{len(tr)}", "question": q, "gold": float(a * b + c), "prompt": format_chat_prompt(tokenizer, GSM8K_SYS_PROMPT, q)})
    while len(ev) < n_eval:
        a, b, c = rng.randint(15, 92), rng.randint(5, 22), rng.randint(6, 48)
        q = f"A bakery makes {a} trays of {b} muffins and removes {c} broken muffins. How many muffins remain?"
        ev.append({"id": f"s_gsm_ev_{len(ev)}", "question": q, "gold": float(a * b - c), "prompt": format_chat_prompt(tokenizer, GSM8K_SYS_PROMPT, q)})
    return tr[:n_train], ev[:n_eval]


def generate_toolmath_problems(tokenizer: Any, n_total: int, seed: int) -> list[dict[str, Any]]:
    """Deterministic multi-step integer problems where exact Python REPL beats mental arithmetic."""
    rng = random.Random(seed)
    items: list[dict[str, Any]] = []
    for i in range(n_total):
        kind = i % 4
        if kind == 0:
            a, b = rng.randint(123, 897), rng.randint(114, 789)
            c, d = rng.randint(105, 654), rng.randint(43, 289)
            e, f = rng.randint(19, 173), rng.randint(17, 149)
            gold = float(a * b - c * d + e * f)
            q = f"Compute the exact integer value of ({a} * {b}) - ({c} * {d}) + ({e} * {f})."
        elif kind == 1:
            base = rng.randint(11, 37)
            exp = rng.randint(3, 5)
            m1, m2 = rng.randint(127, 689), rng.randint(31, 197)
            mod = rng.randint(53, 199)
            gold = float((pow(base, exp) + m1 * m2) % mod)
            q = f"Find the exact remainder when {base}^{exp} + {m1} * {m2} is divided by {mod}."
        elif kind == 2:
            lo = rng.randint(11, 29)
            hi = lo + rng.randint(18, 42)
            coef = rng.randint(3, 11)
            gold = float(sum(k * k + coef * k for k in range(lo, hi + 1)))
            q = f"Compute the exact sum of (k^2 + {coef}*k) for all integers k from {lo} to {hi} inclusive."
        else:
            start = rng.randint(1200, 4800)
            cycles = rng.randint(14, 37)
            add_u = rng.randint(185, 495)
            sub_u = rng.randint(95, 180)
            div = rng.randint(13, 31)
            rem_stock = start + cycles * (add_u - sub_u)
            q_val, r_val = divmod(rem_stock, div)
            gold = float(7 * q_val + r_val)
            q = (
                f"A depot starts with {start} crates. Over {cycles} days it adds {add_u} crates and ships {sub_u} crates each day. "
                f"Let Q and R be the quotient and remainder when the final crate count is divided by {div}. Compute 7*Q + R."
            )
        items.append(
            {
                "id": f"toolmath_{i}",
                "question": q,
                "gold": gold,
                "prompt": format_chat_prompt(tokenizer, TOOLMATH_SYS_PROMPT, q),
            }
        )
    return items


# =============================================================================
# 3. Actor-Critic Model Wrapper (Zero-Dependency LoRA + Decoupled Value Head)
# =============================================================================


class LoRALinear(nn.Module):
    def __init__(self, base: nn.Linear, r: int = 32, alpha: float = 64.0) -> None:
        super().__init__()
        self.base = base
        for p in self.base.parameters():
            p.requires_grad_(False)
        self.scaling = alpha / float(r)
        dev = base.weight.device
        self.lora_A = nn.Parameter(torch.empty((r, base.in_features), device=dev, dtype=torch.float32))
        self.lora_B = nn.Parameter(torch.zeros((base.out_features, r), device=dev, dtype=torch.float32))
        nn.init.kaiming_uniform_(self.lora_A, a=math.sqrt(5))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.base(x)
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


class ValueHead(nn.Module):
    """Decoupled FP32 value head mapping final transformer hidden state to scalar V(s_t)."""

    def __init__(self, hidden_size: int) -> None:
        super().__init__()
        mid = max(32, hidden_size // 4)
        self.net = nn.Sequential(
            nn.LayerNorm(hidden_size),
            nn.Linear(hidden_size, mid),
            nn.SiLU(),
            nn.Linear(mid, 1),
        )
        nn.init.normal_(self.net[-1].weight, mean=0.0, std=0.01)
        nn.init.zeros_(self.net[-1].bias)

    def forward(self, h_last: torch.Tensor) -> torch.Tensor:
        return self.net(h_last.float()).squeeze(-1)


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


def forward_logp_and_value(
    model: nn.Module,
    value_head: ValueHead,
    input_ids: torch.Tensor,
    attention_mask: torch.Tensor,
    targets: torch.Tensor,
    *,
    need_actor_grad: bool,
    need_critic_grad: bool,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute exact shifted token log-probs & state values without caching all layer hidden states."""
    if need_actor_grad:
        backbone_out = model.model(input_ids=input_ids, attention_mask=attention_mask, use_cache=False)
        h_last = backbone_out.last_hidden_state
        logits = model.lm_head(h_last)
        b, t, v = logits.shape
        lp = -F.cross_entropy(logits.float().reshape(b * t, v), targets.reshape(b * t), reduction="none").view(b, t)
    else:
        with torch.no_grad():
            backbone_out = model.model(input_ids=input_ids, attention_mask=attention_mask, use_cache=False)
            h_last = backbone_out.last_hidden_state
            logits = model.lm_head(h_last)
            b, t, v = logits.shape
            lp = -F.cross_entropy(logits.float().reshape(b * t, v), targets.reshape(b * t), reduction="none").view(b, t)

    if need_critic_grad:
        vals = value_head(h_last.detach())
    else:
        with torch.no_grad():
            vals = value_head(h_last.detach())
    return lp, vals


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
# 4. Rollout Generators (Single-Turn GSM8K & Multi-Turn ToolMath-FlakyREPL)
# =============================================================================


def generate_singleturn_rollouts(
    model: nn.Module,
    tokenizer: Any,
    batch_recs: list[dict[str, Any]],
    *,
    group_size: int,
    max_new_tokens: int,
    temperature: float,
    pad_id: int,
    eos_ids: list[int],
    device: torch.device,
    is_smoke: bool,
    step_seed: int,
) -> dict[str, Any]:
    """Generate single-turn GSM8K rollouts formatted as unified trajectories."""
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
            top_p=0.95 if temperature > 0.0 else None,
            max_new_tokens=max_new_tokens,
            num_return_sequences=group_size,
            pad_token_id=pad_id,
            eos_token_id=eos_ids if len(eos_ids) > 1 else eos_ids[0],
        )

    n_seq, seq_len = gen_ids.shape
    orig_pmask = in_attn.repeat_interleave(group_size, dim=0)
    full_attn = torch.zeros((n_seq, seq_len), dtype=torch.long, device=device)
    full_attn[:, :p_len] = orig_pmask
    action_mask = torch.zeros((n_seq, seq_len - 1), dtype=torch.float32, device=device)
    val_mask = torch.zeros((n_seq, seq_len - 1), dtype=torch.float32, device=device)
    eos_t = torch.tensor(eos_ids, device=device, dtype=gen_ids.dtype)

    rewards: list[float] = []
    lengths: list[int] = []
    p_lens = [p_len] * n_seq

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
        action_mask[i, p_len - 1 : p_len - 1 + rlen] = 1.0
        val_mask[i, p_len - 1 : p_len - 1 + rlen] = 1.0

        if is_smoke:
            tok_sum = int(rt[:rlen].sum().item())
            rew = 0.0 if is_tr else (1.0 if tok_sum % 2 == 0 else 0.0)
        else:
            txt = tokenizer.decode(rt[:rlen], skip_special_tokens=True)
            rew = 0.0 if is_tr else verify_exact_answer(txt, float(batch_recs[b_idx]["gold"]))
        rewards.append(float(rew))
        lengths.append(int(rlen))

    return {
        "gen_ids": gen_ids,
        "full_attn": full_attn,
        "action_mask": action_mask,
        "val_mask": val_mask,
        "p_lens": p_lens,
        "lengths": lengths,
        "rewards": rewards,
        "is_tool": [False] * n_seq,
        "tool_timed_out": [False] * n_seq,
        "turn1_lens": lengths[:],
    }


def _extract_code_block(text: str) -> str | None:
    m = re.search(r"<code>(.*?)</code>", text, flags=re.DOTALL | re.IGNORECASE)
    if m:
        return m.group(1).strip()
    m2 = re.search(r"```(?:python)?\s*(.*?)```", text, flags=re.DOTALL | re.IGNORECASE)
    if m2:
        return m2.group(1).strip()
    return None


def generate_toolmath_flaky_rollouts(
    model: nn.Module,
    tokenizer: Any,
    batch_recs: list[dict[str, Any]],
    *,
    group_size: int,
    p_env: float,
    turn1_max_tokens: int,
    turn2_ok_tokens: int,
    turn2_fail_tokens: int,
    temperature: float,
    pad_id: int,
    eos_ids: list[int],
    device: torch.device,
    is_smoke: bool,
    step_seed: int,
) -> dict[str, Any]:
    """Stochastic multi-turn `ToolMath-FlakyREPL` rollout engine (`p_env = 0.45` sandbox timeout).

    - `<direct>` trajectories stay single-turn with deterministic environment.
    - `<tool>` trajectories branch stochastically:
        * With prob `1 - p_env`: Python code executes in safe AST sandbox -> `<obs>Result: ...</obs>` -> short Turn-2.
        * With prob `p_env`: Flaky timeout -> `<obs>RuntimeTimeoutError...</obs>` -> long fallback Turn-2!
    - `<obs>...</obs>` tokens receive `action_mask = 0` (env tokens excluded from PG) and `val_mask = 1`
      (so GAE propagates TD errors cleanly from Turn-2 back to Turn-1 `<tool>` decision tokens!).
    """
    model.eval()
    torch.manual_seed(step_seed)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(step_seed)
    env_rng = random.Random(step_seed + 31337)

    bsz = len(batch_recs)
    n_seq = bsz * group_size
    eos_t = torch.tensor(eos_ids, device=device, dtype=torch.long)

    # --- Turn 1 generation ---
    if is_smoke:
        rng_p = torch.Generator(device="cpu").manual_seed(step_seed)
        p_len = 8
        in_ids = torch.randint(3, 30, (bsz, p_len), generator=rng_p, device=device)
        in_attn = torch.ones_like(in_ids)
        with torch.no_grad():
            t1_ids = model.generate(
                input_ids=in_ids,
                attention_mask=in_attn,
                do_sample=True,
                temperature=1.0,
                max_new_tokens=turn1_max_tokens,
                num_return_sequences=group_size,
                pad_token_id=pad_id,
                eos_token_id=eos_ids[0],
            )
        # Build synthetic multi-turn trajectories directly on Qwen2ForCausalLM token space!
        prompt_seqs = in_ids.repeat_interleave(group_size, dim=0)
        seq_token_lists: list[list[int]] = []
        seq_act_masks: list[list[float]] = []
        seq_p_lens: list[int] = []
        rewards: list[float] = []
        is_tool_list: list[bool] = []
        timed_out_list: list[bool] = []
        turn1_lens: list[int] = []

        for i in range(n_seq):
            p_toks = prompt_seqs[i].tolist()
            t1_resp = t1_ids[i, p_len:].tolist()
            # Trim at first EOS if present
            if eos_ids[0] in t1_resp:
                t1_resp = t1_resp[: t1_resp.index(eos_ids[0]) + 1]
            t1_resp = t1_resp if t1_resp else [3]
            # First generated token parity selects `<tool>` (even) vs `<direct>` (odd)
            chose_tool = (t1_resp[0] % 2 == 0)
            is_tool_list.append(chose_tool)
            turn1_lens.append(len(t1_resp))

            if not chose_tool:
                timed_out_list.append(False)
                # Direct strategy: steady lower EV (~0.40)
                rew = 1.0 if env_rng.random() < 0.40 else 0.0
                full_toks = p_toks + t1_resp
                act_m = [0.0] * len(p_toks) + [1.0] * len(t1_resp)
                rewards.append(rew)
            else:
                flaky = env_rng.random() < p_env
                timed_out_list.append(flaky)
                if not flaky:
                    # Clean tool success: short obs (3 tok) + short turn-2 (turn2_ok_tokens), high acc (~0.88)
                    obs_toks = [4, 5, 6]
                    prefix_t = torch.tensor([p_toks + t1_resp + obs_toks], dtype=torch.long, device=device)
                    with torch.no_grad():
                        t2_out = model.generate(
                            input_ids=prefix_t,
                            attention_mask=torch.ones_like(prefix_t),
                            do_sample=True,
                            max_new_tokens=turn2_ok_tokens,
                            pad_token_id=pad_id,
                            eos_token_id=eos_ids[0],
                        )
                    t2_resp = t2_out[0, prefix_t.shape[1] :].tolist() or [7]
                    full_toks = p_toks + t1_resp + obs_toks + t2_resp
                    act_m = [0.0] * len(p_toks) + [1.0] * len(t1_resp) + [0.0] * len(obs_toks) + [1.0] * len(t2_resp)
                    rew = 1.0 if env_rng.random() < 0.88 else 0.0
                    rewards.append(rew)
                else:
                    # Flaky timeout: obs (4 tok) + long fallback turn-2 (turn2_fail_tokens), low recovery (~0.15)
                    obs_toks = [8, 9, 10, 11]
                    prefix_t = torch.tensor([p_toks + t1_resp + obs_toks], dtype=torch.long, device=device)
                    with torch.no_grad():
                        t2_out = model.generate(
                            input_ids=prefix_t,
                            attention_mask=torch.ones_like(prefix_t),
                            do_sample=True,
                            min_new_tokens=max(4, turn2_fail_tokens // 2),
                            max_new_tokens=turn2_fail_tokens,
                            pad_token_id=pad_id,
                            eos_token_id=eos_ids[0],
                        )
                    t2_resp = t2_out[0, prefix_t.shape[1] :].tolist() or [12]
                    full_toks = p_toks + t1_resp + obs_toks + t2_resp
                    act_m = [0.0] * len(p_toks) + [1.0] * len(t1_resp) + [0.0] * len(obs_toks) + [1.0] * len(t2_resp)
                    rew = 1.0 if env_rng.random() < 0.15 else 0.0
                    rewards.append(rew)

            seq_token_lists.append(full_toks)
            seq_act_masks.append(act_m)
            seq_p_lens.append(len(p_toks))
    else:
        # Real LLM batched multi-turn execution
        enc = tokenizer([r["prompt"] for r in batch_recs], return_tensors="pt", padding=True).to(device)
        in_ids, in_attn = enc["input_ids"], enc["attention_mask"]
        p_len_pad = int(in_ids.shape[1])

        with torch.no_grad():
            t1_gen = model.generate(
                input_ids=in_ids,
                attention_mask=in_attn,
                do_sample=(temperature > 0.0),
                temperature=max(temperature, 1e-5) if temperature > 0.0 else None,
                top_p=0.95 if temperature > 0.0 else None,
                max_new_tokens=turn1_max_tokens,
                num_return_sequences=group_size,
                pad_token_id=pad_id,
                eos_token_id=eos_ids if len(eos_ids) > 1 else eos_ids[0],
            )

        # Unpad prompt tokens per sequence and parse Turn-1 tool vs direct decisions
        orig_p_toks: list[list[int]] = []
        t1_toks_list: list[list[int]] = []
        is_tool_list = []
        timed_out_list = []
        turn1_lens = []

        ok_indices: list[int] = []
        ok_prompts: list[list[int]] = []
        ok_obs_lens: list[int] = []

        fail_indices: list[int] = []
        fail_prompts: list[list[int]] = []
        fail_obs_lens: list[int] = []

        direct_cont_indices: list[int] = []
        direct_cont_prompts: list[list[int]] = []

        for i in range(n_seq):
            b_idx = i // group_size
            pm = in_attn[b_idx].bool()
            p_toks = in_ids[b_idx][pm].tolist()
            orig_p_toks.append(p_toks)

            rt = t1_gen[i, p_len_pad:]
            hits = torch.isin(rt, eos_t).nonzero(as_tuple=False)
            if hits.numel() > 0:
                t1_finished = True
                r1 = int(hits[0].item()) + 1
            else:
                t1_finished = False
                r1 = max(1, int((rt != pad_id).sum().item()))
            t1_toks = rt[:r1].tolist()
            t1_text = tokenizer.decode(t1_toks, skip_special_tokens=True)

            code_block = _extract_code_block(t1_text)
            chose_tool = ("<tool>" in t1_text.lower()) or (code_block is not None)
            is_tool_list.append(chose_tool)

            # If tool call ended with </tool> or </code>, trim Turn-1 right after closing tag if extra text followed
            if chose_tool:
                if "</code>" in t1_text.lower() or "</tool>" in t1_text.lower():
                    cut_m = re.search(r"</(?:tool|code)>", t1_text, flags=re.IGNORECASE)
                    if cut_m:
                        t1_trimmed_txt = t1_text[: cut_m.end()]
                        t1_toks = tokenizer.encode(t1_trimmed_txt, add_special_tokens=False) or t1_toks
                # Strip any trailing EOS tokens before appending environment <obs>...</obs>
                while len(t1_toks) > 1 and t1_toks[-1] in eos_ids:
                    t1_toks = t1_toks[:-1]

            t1_toks_list.append(t1_toks)
            turn1_lens.append(len(t1_toks))

            if chose_tool:
                flaky = env_rng.random() < p_env
                timed_out_list.append(flaky)
                if not flaky:
                    if code_block is not None:
                        ok_exec, exec_out = safe_eval_python_math(code_block)
                        obs_str = (
                            f"\n<obs>Result: {exec_out}</obs>\nNow state the final integer answer concisely inside \\boxed{{}}.\n"
                            if ok_exec
                            else f"\n<obs>ExecutionError: {exec_out}</obs>\nFix the arithmetic concisely and give \\boxed{{}}.\n"
                        )
                    else:
                        obs_str = "\n<obs>ExecutionError: missing <code>...</code> block.</obs>\nCompute concisely and give \\boxed{}.\n"
                    obs_toks = tokenizer.encode(obs_str, add_special_tokens=False)
                    ok_indices.append(i)
                    ok_prompts.append(p_toks + t1_toks + obs_toks)
                    ok_obs_lens.append(len(obs_toks))
                else:
                    obs_str = (
                        "\n<obs>RuntimeTimeoutError: Python sandbox busy (timeout after 5.0s). "
                        "Fallback required: do NOT call the tool again. Solve the problem completely by hand, "
                        "showing every single digit-by-digit multiplication, addition, division, and an independent verification check "
                        "before writing the final answer inside \\boxed{}.</obs>\n"
                    )
                    obs_toks = tokenizer.encode(obs_str, add_special_tokens=False)
                    fail_indices.append(i)
                    fail_prompts.append(p_toks + t1_toks + obs_toks)
                    fail_obs_lens.append(len(obs_toks))
            else:
                timed_out_list.append(False)
                if not t1_finished:
                    direct_cont_indices.append(i)
                    direct_cont_prompts.append(p_toks + t1_toks)

        def _batched_gen_from_token_lists(prompts_tok: list[list[int]], max_new: int) -> list[list[int]]:
            if not prompts_tok:
                return []
            results: list[list[int]] = []
            gen_bs = 24
            for g0 in range(0, len(prompts_tok), gen_bs):
                sub = prompts_tok[g0 : g0 + gen_bs]
                max_p = max(len(x) for x in sub)
                in_t = torch.full((len(sub), max_p), pad_id, dtype=torch.long, device=device)
                am_t = torch.zeros((len(sub), max_p), dtype=torch.long, device=device)
                for r_i, toks in enumerate(sub):
                    in_t[r_i, max_p - len(toks) :] = torch.tensor(toks, dtype=torch.long, device=device)
                    am_t[r_i, max_p - len(toks) :] = 1
                with torch.no_grad():
                    out_t = model.generate(
                        input_ids=in_t,
                        attention_mask=am_t,
                        do_sample=(temperature > 0.0),
                        temperature=max(temperature, 1e-5) if temperature > 0.0 else None,
                        top_p=0.95 if temperature > 0.0 else None,
                        max_new_tokens=max_new,
                        pad_token_id=pad_id,
                        eos_token_id=eos_ids if len(eos_ids) > 1 else eos_ids[0],
                    )
                for r_i in range(len(sub)):
                    rt = out_t[r_i, max_p:]
                    hits = torch.isin(rt, eos_t).nonzero(as_tuple=False)
                    rlen = int(hits[0].item()) + 1 if hits.numel() > 0 else max(1, int((rt != pad_id).sum().item()))
                    results.append(rt[:rlen].tolist())
            return results

        ok_t2 = _batched_gen_from_token_lists(ok_prompts, turn2_ok_tokens)
        fail_t2 = _batched_gen_from_token_lists(fail_prompts, turn2_fail_tokens)
        dir_t2 = _batched_gen_from_token_lists(direct_cont_prompts, turn2_ok_tokens * 2)

        ok_map = {idx: (obs_l, t2) for idx, obs_l, t2 in zip(ok_indices, ok_obs_lens, ok_t2)}
        fail_map = {idx: (obs_l, t2) for idx, obs_l, t2 in zip(fail_indices, fail_obs_lens, fail_t2)}
        dir_map = {idx: t2 for idx, t2 in zip(direct_cont_indices, dir_t2)}

        seq_token_lists = []
        seq_act_masks = []
        seq_p_lens = []
        rewards = []

        for i in range(n_seq):
            b_idx = i // group_size
            p_toks = orig_p_toks[i]
            t1_toks = t1_toks_list[i]
            if i in ok_map:
                obs_l, t2_toks = ok_map[i]
                full_p = ok_prompts[ok_indices.index(i)]
                obs_toks = full_p[len(p_toks) + len(t1_toks) :]
                full_toks = p_toks + t1_toks + obs_toks + t2_toks
                act_m = [0.0] * len(p_toks) + [1.0] * len(t1_toks) + [0.0] * len(obs_toks) + [1.0] * len(t2_toks)
                final_txt = tokenizer.decode(t2_toks, skip_special_tokens=True)
            elif i in fail_map:
                obs_l, t2_toks = fail_map[i]
                full_p = fail_prompts[fail_indices.index(i)]
                obs_toks = full_p[len(p_toks) + len(t1_toks) :]
                full_toks = p_toks + t1_toks + obs_toks + t2_toks
                act_m = [0.0] * len(p_toks) + [1.0] * len(t1_toks) + [0.0] * len(obs_toks) + [1.0] * len(t2_toks)
                final_txt = tokenizer.decode(t2_toks, skip_special_tokens=True)
            else:
                t2_toks = dir_map.get(i, [])
                full_toks = p_toks + t1_toks + t2_toks
                act_m = [0.0] * len(p_toks) + [1.0] * (len(t1_toks) + len(t2_toks))
                final_txt = tokenizer.decode(t1_toks + t2_toks, skip_special_tokens=True)

            rew = verify_exact_answer(final_txt, float(batch_recs[b_idx]["gold"]))
            seq_token_lists.append(full_toks)
            seq_act_masks.append(act_m)
            seq_p_lens.append(len(p_toks))
            rewards.append(float(rew))

    # Pack ragged multi-turn sequences into right-padded tensors
    max_tot = max(len(s) for s in seq_token_lists)
    gen_ids = torch.full((n_seq, max_tot), pad_id, dtype=torch.long, device=device)
    full_attn = torch.zeros((n_seq, max_tot), dtype=torch.long, device=device)
    action_mask = torch.zeros((n_seq, max_tot - 1), dtype=torch.float32, device=device)
    val_mask = torch.zeros((n_seq, max_tot - 1), dtype=torch.float32, device=device)
    lengths: list[int] = []

    for i in range(n_seq):
        toks = seq_token_lists[i]
        act_m = seq_act_masks[i]
        p_l = seq_p_lens[i]
        L_tot = len(toks)
        rlen = max(1, L_tot - p_l)
        gen_ids[i, :L_tot] = torch.tensor(toks, dtype=torch.long, device=device)
        full_attn[i, :L_tot] = 1
        # Shifted target index j predicts token toks[j + 1]; action_mask[i, j] = act_m[j + 1]
        action_mask[i, : L_tot - 1] = torch.tensor(act_m[1:L_tot], dtype=torch.float32, device=device)
        val_mask[i, p_l - 1 : p_l - 1 + rlen] = 1.0
        lengths.append(rlen)

    return {
        "gen_ids": gen_ids,
        "full_attn": full_attn,
        "action_mask": action_mask,
        "val_mask": val_mask,
        "p_lens": seq_p_lens,
        "lengths": lengths,
        "rewards": rewards,
        "is_tool": is_tool_list,
        "tool_timed_out": timed_out_list,
        "turn1_lens": turn1_lens,
    }


# =============================================================================
# 5. PPO / VAPO Training & Empirical Bias Audit Engine
# =============================================================================


ARMS_E13 = ("const_lambda_095", "vapo_total_len", "causal_loo_lambda", "causal_prefix_lambda")


def compute_batch_gae_and_bias_audit(
    values_all: torch.Tensor,
    roll: dict[str, Any],
    mode: str,
    *,
    group_size: int,
    alpha: float = 0.05,
    prefix_window: int = 32,
) -> tuple[torch.Tensor, torch.Tensor, dict[str, float]]:
    """Compute per-token GAE advantages, MC returns, and exact VAPO vs MC/LOO empirical bias audits."""
    v_np = values_all.detach().float().cpu().numpy()
    n_seq, seq_m1 = v_np.shape
    lengths = roll["lengths"]
    p_lens = roll["p_lens"]
    rewards = roll["rewards"]
    is_tool = roll["is_tool"]
    loo_lens = compute_loo_lengths(lengths, group_size)

    adv_out = np.zeros((n_seq, seq_m1), dtype=np.float32)
    ret_out = np.zeros((n_seq, seq_m1), dtype=np.float32)

    prefix_bias_vs_mc: list[float] = []
    prefix_diff_vs_loo: list[float] = []
    prefix_sign_flip: list[float] = []
    tool_t1_advs: list[float] = []
    tool_t1_mc_bias: list[float] = []
    direct_t1_advs: list[float] = []
    val_preds: list[float] = []
    val_targets: list[float] = []

    # Collect per-sequence TD errors and step lambdas for direct future-length covariance audit
    seq_deltas: list[np.ndarray] = []
    seq_lams: list[np.ndarray] = []

    for i in range(n_seq):
        p_l = p_lens[i]
        rlen = lengths[i]
        v_seq = v_np[i, p_l - 1 : p_l - 1 + rlen].astype(np.float64)
        rew = float(rewards[i])

        adv_arm, deltas, lams = compute_gae_sequence(v_seq, rew, mode, loo_length=loo_lens[i], alpha=alpha)
        adv_loo, _, _ = compute_gae_sequence(v_seq, rew, "causal_loo_lambda", loo_length=loo_lens[i], alpha=alpha)
        adv_mc = rew - v_seq  # Exact unbiased Monte-Carlo advantage at gamma=1.0!

        adv_out[i, p_l - 1 : p_l - 1 + rlen] = adv_arm.astype(np.float32)
        ret_out[i, p_l - 1 : p_l - 1 + rlen] = rew
        seq_deltas.append(deltas)
        seq_lams.append(lams)

        w_end = min(rlen, prefix_window)
        mean_arm_p = float(adv_arm[:w_end].mean())
        mean_mc_p = float(adv_mc[:w_end].mean())
        mean_loo_p = float(adv_loo[:w_end].mean())
        prefix_bias_vs_mc.append(mean_arm_p - mean_mc_p)
        prefix_diff_vs_loo.append(mean_arm_p - mean_loo_p)
        prefix_sign_flip.append(1.0 if (mean_arm_p * mean_loo_p < 0.0) else 0.0)

        t1_end = min(rlen, max(1, roll["turn1_lens"][i]))
        if is_tool[i]:
            tool_t1_advs.append(float(adv_arm[:t1_end].mean()))
            tool_t1_mc_bias.append(float((adv_arm[:t1_end] - adv_mc[:t1_end]).mean()))
        else:
            direct_t1_advs.append(float(adv_arm[:t1_end].mean()))

        val_preds.extend(v_seq.tolist())
        val_targets.extend([rew] * rlen)

    # Direct empirical future-length covariance estimator:
    # B_0 = mean_i sum_{k=1}^{l_i-1} (W_{i,k} - mean_j W_{j,k}) * delta_{i,k}
    max_k = min(64, max(lengths))
    w_mat = np.zeros((n_seq, max_k), dtype=np.float64)
    d_mat = np.zeros((n_seq, max_k), dtype=np.float64)
    valid_mat = np.zeros((n_seq, max_k), dtype=np.float64)
    for i in range(n_seq):
        L_i = min(lengths[i], max_k)
        cum = 1.0
        for k in range(L_i):
            w_mat[i, k] = cum
            d_mat[i, k] = seq_deltas[i][k]
            valid_mat[i, k] = 1.0
            cum *= seq_lams[i][k]
    cov_bias = 0.0
    for k in range(1, max_k):
        cnt = valid_mat[:, k].sum()
        if cnt >= 2:
            w_mean_k = (w_mat[:, k] * valid_mat[:, k]).sum() / cnt
            cov_bias += float(((w_mat[:, k] - w_mean_k) * d_mat[:, k] * valid_mat[:, k]).sum() / n_seq)

    vp = np.asarray(val_preds, dtype=np.float64)
    vt = np.asarray(val_targets, dtype=np.float64)
    var_t = float(np.var(vt))
    critic_r2 = float(1.0 - np.var(vt - vp) / (var_t + 1e-8)) if var_t > 1e-8 else 0.0
    critic_mae = float(np.mean(np.abs(vt - vp)))

    audit = {
        "emp_bias_vs_mc_prefix": round(float(np.mean(prefix_bias_vs_mc)), 5),
        "emp_abs_bias_vs_mc_prefix": round(float(np.mean(np.abs(prefix_bias_vs_mc))), 5),
        "emp_diff_vs_loo_prefix": round(float(np.mean(prefix_diff_vs_loo)), 5),
        "emp_future_len_cov_bias": round(cov_bias, 5),
        "prefix_sign_flip_vs_loo": round(float(np.mean(prefix_sign_flip)), 5),
        "critic_r2": round(critic_r2, 5),
        "critic_mae": round(critic_mae, 5),
        "mean_tool_t1_adv": round(float(np.mean(tool_t1_advs)), 5) if tool_t1_advs else 0.0,
        "mean_tool_t1_bias_vs_mc": round(float(np.mean(tool_t1_mc_bias)), 5) if tool_t1_mc_bias else 0.0,
        "mean_direct_t1_adv": round(float(np.mean(direct_t1_advs)), 5) if direct_t1_advs else 0.0,
    }
    return torch.from_numpy(adv_out).to(values_all.device), torch.from_numpy(ret_out).to(values_all.device), audit


def summarize_benchmark_rollout(roll: dict[str, Any]) -> dict[str, float]:
    r = np.asarray(roll["rewards"], dtype=np.float64)
    ln = np.asarray(roll["lengths"], dtype=np.float64)
    tool = np.asarray(roll["is_tool"], dtype=bool)
    tout = np.asarray(roll["tool_timed_out"], dtype=bool)
    ok_tool = tool & (~tout)
    direct = ~tool
    return {
        "accuracy": round(float(r.mean()), 5),
        "mean_length": round(float(ln.mean()), 2),
        "tool_rate": round(float(tool.mean()), 5),
        "tool_acc": round(float(r[tool].mean()), 5) if tool.any() else 0.0,
        "direct_acc": round(float(r[direct].mean()), 5) if direct.any() else 0.0,
        "tool_ok_len": round(float(ln[ok_tool].mean()), 2) if ok_tool.any() else 0.0,
        "tool_fail_len": round(float(ln[tout].mean()), 2) if tout.any() else 0.0,
        "direct_len": round(float(ln[direct].mean()), 2) if direct.any() else 0.0,
        "len_fail_over_ok": round(
            float(ln[tout].mean() / max(ln[ok_tool].mean(), 1.0)), 3
        ) if (tout.any() and ok_tool.any()) else 0.0,
    }


def run_benchmark_suite(
    bench_name: str,
    model: nn.Module,
    value_head: ValueHead,
    actor_params: list[nn.Parameter],
    actor_init_snap: list[torch.Tensor],
    critic_init_snap: list[torch.Tensor],
    tokenizer: Any,
    train_recs: list[dict[str, Any]],
    eval_recs: list[dict[str, Any]],
    *,
    is_toolmath: bool,
    steps: int,
    warmstart_steps: int,
    batch_prompts: int,
    group_size: int,
    eval_every: int,
    mb_size: int,
    lr_actor: float,
    lr_critic: float,
    p_env: float,
    max_new_tokens: int,
    turn1_tokens: int,
    turn2_ok_tokens: int,
    turn2_fail_tokens: int,
    pad_id: int,
    eos_ids: list[int],
    device: torch.device,
    is_smoke: bool,
    seed: int,
    arms_to_run: list[str],
    receipt: dict[str, Any],
    out_path: Path,
) -> dict[str, Any]:
    t_b = time.perf_counter()
    critic_params = list(value_head.parameters())

    def _gen(recs: list[dict[str, Any]], g_sz: int, temp: float, s_seed: int) -> dict[str, Any]:
        if is_toolmath:
            return generate_toolmath_flaky_rollouts(
                model, tokenizer, recs,
                group_size=g_sz, p_env=p_env,
                turn1_max_tokens=turn1_tokens, turn2_ok_tokens=turn2_ok_tokens, turn2_fail_tokens=turn2_fail_tokens,
                temperature=temp, pad_id=pad_id, eos_ids=eos_ids, device=device, is_smoke=is_smoke, step_seed=s_seed,
            )
        return generate_singleturn_rollouts(
            model, tokenizer, recs,
            group_size=g_sz, max_new_tokens=max_new_tokens,
            temperature=temp, pad_id=pad_id, eos_ids=eos_ids, device=device, is_smoke=is_smoke, step_seed=s_seed,
        )

    def _eval(eval_seed: int) -> dict[str, float]:
        bs = len(eval_recs) if is_smoke else 12
        agg: dict[str, list[Any]] = {"rewards": [], "lengths": [], "is_tool": [], "tool_timed_out": []}
        for e0 in range(0, len(eval_recs), bs):
            sub = eval_recs[e0 : e0 + bs]
            roll = _gen(sub, 1, 1.0 if is_smoke else 0.7, eval_seed + e0)
            for k in agg:
                agg[k].extend(roll[k])
        stats = summarize_benchmark_rollout(agg)
        stats["pass_at_1"] = stats["accuracy"]
        return stats

    # ---- Step 1: Shared Decoupled MC Value-Head Warm-Start (VAPO §3.1, lambda_critic = 1.0) ----
    restore_params_cpu(actor_params, actor_init_snap)
    restore_params_cpu(critic_params, critic_init_snap)
    opt_warm = torch.optim.AdamW(critic_params, lr=lr_critic, betas=(0.9, 0.999), weight_decay=0.0)
    warm_r2_hist: list[float] = []
    print(f"\n[{bench_name}] Running shared {warmstart_steps}-step MC critic warm-start (lambda_critic=1.0)...", flush=True)
    for ws in range(1, warmstart_steps + 1):
        b_recs = [train_recs[((ws - 1) * batch_prompts + b) % len(train_recs)] for b in range(batch_prompts)]
        roll = _gen(b_recs, group_size, 1.0, seed + 50000 + ws * 131)
        gen_ids, full_attn, vmask = roll["gen_ids"], roll["full_attn"], roll["val_mask"]
        n_seq = gen_ids.shape[0]
        rew_t = torch.tensor(roll["rewards"], dtype=torch.float32, device=device).unsqueeze(-1)

        opt_warm.zero_grad(set_to_none=True)
        model.eval()
        value_head.train()
        tot_v_toks = float(max(1.0, vmask.sum().item()))
        v_preds_all, v_tgts_all = [], []
        for m0 in range(0, n_seq, mb_size):
            m1 = min(n_seq, m0 + mb_size)
            _, vals_mb = forward_logp_and_value(
                model, value_head, gen_ids[m0:m1, :-1], full_attn[m0:m1, :-1], gen_ids[m0:m1, 1:],
                need_actor_grad=False, need_critic_grad=True,
            )
            vm_mb = vmask[m0:m1]
            r_mb = rew_t[m0:m1].expand_as(vals_mb)
            loss_v = 0.5 * (((vals_mb - r_mb) ** 2) * vm_mb).sum() / tot_v_toks
            loss_v.backward()
            sel = vm_mb > 0.5
            if sel.any():
                v_preds_all.append(vals_mb[sel].detach().cpu())
                v_tgts_all.append(r_mb[sel].detach().cpu())
        torch.nn.utils.clip_grad_norm_(critic_params, 1.0)
        opt_warm.step()
        if v_preds_all:
            vp = torch.cat(v_preds_all).numpy()
            vt = torch.cat(v_tgts_all).numpy()
            r2 = float(1.0 - np.var(vt - vp) / (np.var(vt) + 1e-8)) if np.var(vt) > 1e-8 else 0.0
            warm_r2_hist.append(round(r2, 4))
    critic_warm_snap = snapshot_params_cpu(critic_params)
    print(f"[{bench_name}] Critic warm-start done | final_R2={warm_r2_hist[-1] if warm_r2_hist else 0.0:.4f}", flush=True)

    # Shared step-0 eval
    ev0 = _eval(seed + 9000)
    print(
        f"[{bench_name} Step 0 Eval] pass@1={ev0['pass_at_1']:.4f} len={ev0['mean_length']:.1f} "
        f"tool_rate={ev0['tool_rate']:.3f} L_fail/L_ok={ev0['len_fail_over_ok']:.2f}",
        flush=True,
    )

    bench_receipt: dict[str, Any] = {
        "benchmark": bench_name,
        "p_env": p_env if is_toolmath else 0.0,
        "warmstart_steps": warmstart_steps,
        "warmstart_r2_history": warm_r2_hist,
        "step0_eval": ev0,
        "arms": {},
        "status": "running",
    }
    receipt["benchmarks"][bench_name] = bench_receipt
    atomic_write_json(out_path, receipt)

    # ---- Step 2: Run all 4 Actor-Critic PPO/VAPO Arms from Identical Post-Warmstart Snapshot ----
    clip_eps = 0.2
    for arm in arms_to_run:
        t_arm = time.perf_counter()
        restore_params_cpu(actor_params, actor_init_snap)
        restore_params_cpu(critic_params, critic_warm_snap)
        opt_actor = torch.optim.AdamW(actor_params, lr=lr_actor, betas=(0.9, 0.999), weight_decay=0.0)
        opt_critic = torch.optim.AdamW(critic_params, lr=lr_critic, betas=(0.9, 0.999), weight_decay=0.0)

        arm_rec: dict[str, Any] = {
            "arm": arm,
            "status": "running",
            "step_logs": [],
            "eval_trajectory": [{"step": 0, **ev0}],
        }
        bench_receipt["arms"][arm] = arm_rec
        atomic_write_json(out_path, receipt)

        for step in range(1, steps + 1):
            step_seed = seed + step * 1009
            b_recs = [train_recs[((step - 1) * batch_prompts + b) % len(train_recs)] for b in range(batch_prompts)]
            roll = _gen(b_recs, group_size, 1.0, step_seed)
            gen_ids = roll["gen_ids"]
            full_attn = roll["full_attn"]
            amask = roll["action_mask"]
            vmask = roll["val_mask"]
            n_seq = gen_ids.shape[0]

            # 1) Frozen old_lp and values under no_grad
            model.eval()
            value_head.eval()
            old_lp_parts, val_parts = [], []
            for m0 in range(0, n_seq, mb_size):
                m1 = min(n_seq, m0 + mb_size)
                lp_mb, v_mb = forward_logp_and_value(
                    model, value_head, gen_ids[m0:m1, :-1], full_attn[m0:m1, :-1], gen_ids[m0:m1, 1:],
                    need_actor_grad=False, need_critic_grad=False,
                )
                old_lp_parts.append(lp_mb.detach())
                val_parts.append(v_mb.detach())
            old_lp_all = torch.cat(old_lp_parts, dim=0)
            vals_all = torch.cat(val_parts, dim=0)

            # 2) Exact GAE advantages + empirical bias audit
            raw_adv, mc_ret, bias_audit = compute_batch_gae_and_bias_audit(
                vals_all, roll, arm, group_size=group_size, alpha=0.05
            )
            # Standardize advantages across active action tokens (fair step scale across lambda arms)
            act_sel = amask > 0.5
            if act_sel.any():
                a_vals = raw_adv[act_sel]
                adv_norm = (raw_adv - a_vals.mean()) / (a_vals.std(unbiased=False) + 1e-6)
            else:
                adv_norm = raw_adv

            # 3) PPO Clipped Actor Update + Decoupled MC Critic Update
            opt_actor.zero_grad(set_to_none=True)
            opt_critic.zero_grad(set_to_none=True)
            model.train()
            value_head.train()
            tot_a_toks = float(max(1.0, amask.sum().item()))
            tot_v_toks = float(max(1.0, vmask.sum().item()))

            clip_frac_sum = 0.0
            for m0 in range(0, n_seq, mb_size):
                m1 = min(n_seq, m0 + mb_size)
                lp_mb, v_mb = forward_logp_and_value(
                    model, value_head, gen_ids[m0:m1, :-1], full_attn[m0:m1, :-1], gen_ids[m0:m1, 1:],
                    need_actor_grad=True, need_critic_grad=True,
                )
                am_mb = amask[m0:m1]
                vm_mb = vmask[m0:m1]
                adv_mb = adv_norm[m0:m1]
                ratio = torch.exp((lp_mb - old_lp_all[m0:m1]).clamp(-8.0, 8.0))
                surr1 = ratio * adv_mb
                surr2 = torch.clamp(ratio, 1.0 - clip_eps, 1.0 + clip_eps) * adv_mb
                loss_pi = -(torch.minimum(surr1, surr2) * am_mb).sum() / tot_a_toks
                loss_v = 0.5 * (((v_mb - mc_ret[m0:m1]) ** 2) * vm_mb).sum() / tot_v_toks
                (loss_pi + loss_v).backward()
                with torch.no_grad():
                    clip_frac_sum += float((((ratio - 1.0).abs() > clip_eps).float() * am_mb).sum().item())

            gn_actor = float(torch.nn.utils.clip_grad_norm_(actor_params, 1.0).item())
            gn_critic = float(torch.nn.utils.clip_grad_norm_(critic_params, 1.0).item())
            opt_actor.step()
            opt_critic.step()

            roll_stats = summarize_benchmark_rollout(roll)
            step_rec = {
                "step": step,
                **roll_stats,
                **bias_audit,
                "clip_frac": round(clip_frac_sum / tot_a_toks, 5),
                "actor_grad_norm": round(gn_actor, 5),
                "critic_grad_norm": round(gn_critic, 5),
            }
            arm_rec["step_logs"].append(step_rec)

            if step % eval_every == 0 or step == steps:
                ev = _eval(seed + 9000)
                arm_rec["eval_trajectory"].append({"step": step, **ev})
                print(
                    f"  [{bench_name} | {arm:20s}] step {step:3d}/{steps} | "
                    f"eval pass@1={ev['pass_at_1']:.3f} tool={ev['tool_rate']:.3f} len={ev['mean_length']:5.1f} | "
                    f"bias_mc={bias_audit['emp_bias_vs_mc_prefix']:+.4f} cov_bias={bias_audit['emp_future_len_cov_bias']:+.4f} R2={bias_audit['critic_r2']:.3f}",
                    flush=True,
                )
                atomic_write_json(out_path, receipt)

            del roll, old_lp_all, vals_all, raw_adv, mc_ret
            if device.type == "cuda" and step % 6 == 0:
                torch.cuda.empty_cache()

        tail = arm_rec["step_logs"][-max(1, min(5, len(arm_rec["step_logs"]))) :]
        ev_first = arm_rec["eval_trajectory"][0]
        ev_last = arm_rec["eval_trajectory"][-1]
        arm_rec["status"] = "completed"
        arm_rec["runtime_seconds"] = round(time.perf_counter() - t_arm, 2)
        arm_rec["summary"] = {
            "eval_initial_pass1": ev_first["pass_at_1"],
            "eval_final_pass1": ev_last["pass_at_1"],
            "eval_delta_pass1": round(ev_last["pass_at_1"] - ev_first["pass_at_1"], 5),
            "eval_final_tool_rate": ev_last["tool_rate"],
            "eval_delta_tool_rate": round(ev_last["tool_rate"] - ev_first["tool_rate"], 5),
            "eval_final_mean_len": ev_last["mean_length"],
            "mean_emp_bias_vs_mc": round(float(np.mean([s["emp_bias_vs_mc_prefix"] for s in arm_rec["step_logs"]])), 5),
            "mean_abs_bias_vs_mc": round(float(np.mean([s["emp_abs_bias_vs_mc_prefix"] for s in arm_rec["step_logs"]])), 5),
            "mean_future_len_cov_bias": round(float(np.mean([s["emp_future_len_cov_bias"] for s in arm_rec["step_logs"]])), 5),
            "mean_tool_t1_bias_vs_mc": round(float(np.mean([s["mean_tool_t1_bias_vs_mc"] for s in arm_rec["step_logs"]])), 5),
            "tail_critic_r2": round(float(np.mean([s["critic_r2"] for s in tail])), 4),
        }
        atomic_write_json(out_path, receipt)
        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()

    bench_receipt["status"] = "completed"
    bench_receipt["runtime_seconds"] = round(time.perf_counter() - t_b, 2)
    bench_receipt["comparison_table"] = {
        a: bench_receipt["arms"][a]["summary"] for a in arms_to_run if "summary" in bench_receipt["arms"][a]
    }
    atomic_write_json(out_path, receipt)
    return bench_receipt


# =============================================================================
# 6. CLI Entrypoint
# =============================================================================


def run_e13_experiment(args: argparse.Namespace) -> dict[str, Any]:
    t_all = time.perf_counter()
    unit_receipt = run_unit_assertions()
    print(
        f"[E1.3 Unit Assertions] PASS (rational LOO G=2,4,8 bias=0, Prefix bias=0, "
        f"VAPO flips sign on all 3 witnesses, sandbox & GAE OK)",
        flush=True,
    )

    is_smoke = bool(args.smoke or args.cpu_smoke)
    if is_smoke:
        device = torch.device("cpu")
        model, pad_id, eos_ids = build_smoke_qwen2(args.seed)
        model.to(device)
        tokenizer = None
        model_name = "Qwen2ForCausalLM(smoke:2L,H64,V32)"
        hidden_size = int(model.config.hidden_size)
        gsm_train = [{"id": f"sg_tr_{i}", "question": f"q{i}", "prompt": f"p{i}", "gold": float(i)} for i in range(16)]
        gsm_eval = [{"id": f"sg_ev_{i}", "question": f"eq{i}", "prompt": f"ep{i}", "gold": float(i)} for i in range(8)]
        tool_train = [{"id": f"st_tr_{i}", "question": f"tq{i}", "prompt": f"tp{i}", "gold": float(i)} for i in range(16)]
        tool_eval = [{"id": f"st_ev_{i}", "question": f"teq{i}", "prompt": f"tep{i}", "gold": float(i)} for i in range(8)]

        steps_gsm = args.steps if args.steps > 0 else 3
        steps_tool = args.steps if args.steps > 0 else 3
        warmstart = 2
        batch_prompts = args.batch_prompts if args.batch_prompts > 0 else 2
        group_size = args.group_size if args.group_size > 0 else 4
        eval_every = args.eval_every if args.eval_every > 0 else 2
        mb_size = 8
        lr_actor = args.lr if args.lr > 0 else 5e-4
        lr_critic = 5e-3
        max_new_gsm = 18
        t1_tok, t2_ok, t2_fail = 8, 6, 22
    else:
        if not torch.cuda.is_available():
            raise RuntimeError("Non-smoke mode requires CUDA GPU; pass --smoke for CPU verification.")
        from transformers import AutoModelForCausalLM, AutoTokenizer

        device = torch.device("cuda")
        model_name = args.model or ("Qwen/Qwen3-4B" if args.flagship else "Qwen/Qwen2.5-1.5B-Instruct")
        gpu_name = torch.cuda.get_device_name(0)
        vram_gb = round(torch.cuda.get_device_properties(0).total_memory / (1024**3), 2)
        print(f"=== [E1.3] Loading {model_name} on {gpu_name} ({vram_gb} GiB) ===", flush=True)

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
        hidden_size = int(model.config.hidden_size)

        steps_gsm = args.steps if args.steps > 0 else (80 if args.flagship else 24)
        steps_tool = args.steps if args.steps > 0 else (100 if args.flagship else 32)
        warmstart = 20 if args.flagship else 12
        batch_prompts = args.batch_prompts if args.batch_prompts > 0 else 12
        group_size = args.group_size if args.group_size > 0 else 8
        eval_every = args.eval_every if args.eval_every > 0 else (20 if args.flagship else 8)
        mb_size = args.microbatch_size
        lr_actor = args.lr if args.lr > 0 else (3e-5 if args.train_mode == "lora" else 2e-6)
        lr_critic = 1e-3
        max_new_gsm = 320 if not args.flagship else 512
        t1_tok = 144
        t2_ok = 64
        t2_fail = 448 if not args.flagship else 640

        n_eval = 64 if args.flagship else 36
        gsm_train, gsm_eval = load_gsm8k_split(tokenizer, n_train=max(300, steps_gsm * batch_prompts), n_eval=n_eval, seed=args.seed)
        tool_all = generate_toolmath_problems(tokenizer, n_total=max(400, steps_tool * batch_prompts) + n_eval, seed=args.seed + 77)
        tool_eval = tool_all[:n_eval]
        tool_train = tool_all[n_eval:]

    if args.train_mode == "lora":
        actor_params = inject_lora(model, r=(8 if is_smoke else 32), alpha=(16.0 if is_smoke else 64.0))
    else:
        for p in model.parameters():
            p.requires_grad_(True)
        actor_params = list(model.parameters())

    value_head = ValueHead(hidden_size).to(device)
    actor_init_snap = snapshot_params_cpu(actor_params)
    critic_init_snap = snapshot_params_cpu(list(value_head.parameters()))

    out_path = args.out_dir / "e1_3_vapo_loo_lambda.json"
    receipt: dict[str, Any] = {
        "experiment": "E1.3_vapo_loo_lambda",
        "mode": "smoke" if is_smoke else ("flagship" if args.flagship else "canary"),
        "model": model_name,
        "device": str(device),
        "gpu_name": torch.cuda.get_device_name(0) if device.type == "cuda" else "cpu",
        "seed": args.seed,
        "train_mode": args.train_mode,
        "actor_trainable_params": sum(p.numel() for p in actor_params),
        "critic_trainable_params": sum(p.numel() for p in value_head.parameters()),
        "hyperparams": {
            "steps_gsm8k": steps_gsm,
            "steps_toolmath": steps_tool,
            "warmstart_steps": warmstart,
            "batch_prompts": batch_prompts,
            "group_size": group_size,
            "p_env": args.p_env,
            "alpha": 0.05,
            "gamma": 1.0,
            "lr_actor": lr_actor,
            "lr_critic": lr_critic,
        },
        "unit_assertions": unit_receipt,
        "benchmarks": {},
        "status": "running",
    }
    atomic_write_json(out_path, receipt)

    arms_to_run = [a for a in ARMS_E13 if (not args.arms or a in args.arms)]

    if args.benchmark in ("both", "gsm8k"):
        run_benchmark_suite(
            "gsm8k_parity",
            model, value_head, actor_params, actor_init_snap, critic_init_snap,
            tokenizer, gsm_train, gsm_eval,
            is_toolmath=False, steps=steps_gsm, warmstart_steps=warmstart,
            batch_prompts=batch_prompts, group_size=group_size, eval_every=eval_every,
            mb_size=mb_size, lr_actor=lr_actor, lr_critic=lr_critic, p_env=0.0,
            max_new_tokens=max_new_gsm, turn1_tokens=t1_tok, turn2_ok_tokens=t2_ok, turn2_fail_tokens=t2_fail,
            pad_id=pad_id, eos_ids=eos_ids, device=device, is_smoke=is_smoke, seed=args.seed,
            arms_to_run=arms_to_run, receipt=receipt, out_path=out_path,
        )

    if args.benchmark in ("both", "toolmath"):
        run_benchmark_suite(
            "toolmath_flaky_repl",
            model, value_head, actor_params, actor_init_snap, critic_init_snap,
            tokenizer, tool_train, tool_eval,
            is_toolmath=True, steps=steps_tool, warmstart_steps=warmstart,
            batch_prompts=batch_prompts, group_size=group_size, eval_every=eval_every,
            mb_size=mb_size, lr_actor=lr_actor, lr_critic=lr_critic, p_env=args.p_env,
            max_new_tokens=max_new_gsm, turn1_tokens=t1_tok, turn2_ok_tokens=t2_ok, turn2_fail_tokens=t2_fail,
            pad_id=pad_id, eos_ids=eos_ids, device=device, is_smoke=is_smoke, seed=args.seed + 1000,
            arms_to_run=arms_to_run, receipt=receipt, out_path=out_path,
        )

    receipt["status"] = "completed"
    receipt["total_runtime_seconds"] = round(time.perf_counter() - t_all, 2)
    atomic_write_json(out_path, receipt)
    print(f"\n=== [E1.3 COMPLETE in {receipt['total_runtime_seconds']:.2f}s] -> {out_path} ===", flush=True)
    return receipt


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="E1.3: VAPO Anticipating lambda(l_i) vs Causal LOO lambda(bar_l_{-i}).")
    p.add_argument("--smoke", action="store_true", help="CPU smoke test with tiny 2-layer Qwen2ForCausalLM (<20s).")
    p.add_argument("--cpu-smoke", action="store_true", help="Alias for --smoke.")
    p.add_argument("--canary", action="store_true", help="H200 Tier-1 canary mode (Qwen2.5-1.5B-Instruct).")
    p.add_argument("--flagship", action="store_true", help="Tier-2 flagship mode.")
    p.add_argument("--model", type=str, default="", help="Override HuggingFace model ID.")
    p.add_argument("--out-dir", type=Path, default=Path("/tmp/e1_3_out"), help="Output directory for JSON receipts.")
    p.add_argument("--seed", type=int, default=42, help="Master random seed.")
    p.add_argument("--train-mode", choices=["lora", "full"], default="lora", help="LoRA r=32 or full-weight BF16.")
    p.add_argument("--benchmark", choices=["both", "gsm8k", "toolmath"], default="both", help="Which benchmark(s) to run.")
    p.add_argument("--p-env", type=float, default=0.45, help="Flaky sandbox timeout probability on ToolMath-FlakyREPL.")
    p.add_argument("--steps", type=int, default=0, help="Override PPO steps per arm.")
    p.add_argument("--batch-prompts", type=int, default=0, help="Override prompts per step.")
    p.add_argument("--group-size", type=int, default=0, help="Override rollouts per prompt G.")
    p.add_argument("--eval-every", type=int, default=0, help="Override eval frequency.")
    p.add_argument("--microbatch-size", type=int, default=16, help="Backward pass microbatch size.")
    p.add_argument("--lr", type=float, default=0.0, help="Override actor learning rate.")
    p.add_argument("--arms", nargs="*", choices=list(ARMS_E13), default=None, help="Subset of arms to run.")
    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    run_e13_experiment(args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
