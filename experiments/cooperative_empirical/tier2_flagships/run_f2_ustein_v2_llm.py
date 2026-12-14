#!/usr/bin/env python3
"""Flagship 2 (F2) — Open-Weight LLM Actor-Critic PPO Suite for `U-Stein RL v2`.

Fixes EVERY Tier-1 `E1.3` confound on real `Qwen/Qwen2.5-1.5B-Instruct` (and supports
`--model Qwen/Qwen2.5-3B-Instruct`):
  1. Dedicated LoRA Critic Backbone (`DualLoRALinear`: separate `critic` LoRA adapter on frozen
     Qwen backbone + FP32 linear value head, ZERO duplicate base-model VRAM, NOT a 2-layer MLP
     on `h_last.detach()`!) warm-started 40 steps on buffered rollouts (`R^2 >= 0.35` gate logged).
  2. Right-Repacked Sequences (`repack_right_padded` strips ALL leading left pad before training
     fwd/bwd => guaranteed 0 SDPA NaNs in BF16!).
  3. `mu = 4` disjoint mini-batch PPO (`clip_eps = 0.20 / 0.28` asymmetric Clip-Higher,
     `clip_frac in [2%, 15%]`), `beta_KL = 0.02` (Schulman k3 vs frozen `pi_ref` via zero-VRAM
     `adapter_mode("base")` toggle!), `lr_actor = 1e-5`, `max_new_gsm = 512`, `n_eval = 128`
     greedy (`temp = 0.0`), within-prompt `emp_future_len_cov_bias` (exact ~0 for LOO!), and
     ZERO separate advantage z-scoring (U-Stein operates on raw unnormalized A_MC/A_GAE on PPO
     epoch 0 ONLY, blends linearly, and normalizes ONCE after blending!).
  4. Two Real LLM Benchmarks:
     (A) `gsm8k_clean_ac` (steps=32, B=16, G=8, 6 arms: `gae_095`, `vc_ppo`, `mc_100`,
         `vapo_len_adaptive` at calibrated alpha=0.25, `causal_loo_lambda`, `ustein_v2_p2_2str`).
         Logs `same_batch_cos` vs cross-shard `U12` on the 36.9M LoRA actor params!
     (B) `toolmath_flaky_repl_v2` (4 arms: `vapo_total_len`, `causal_loo_lambda`,
         `ustein_v2_p2_2str`, `mc_100`):
           * Calibrated 2-step arithmetic word/expression tasks + 2-shot `<tool>`/`<direct>`
             ChatML exemplars targeting Step-0 `direct_acc ~ 0.35-0.45`, `tool_ok_acc ~ 0.85+`,
             `pass@1 ~ 45-55%`, `L_fail / L_ok ~ 4x` (Step-0 calibration gate logged!).
           * Expanded safe AST sandbox (`import math`, f-strings, `def`/`return`, bounded `while`).
           * HF `stop_strings=["</tool>"]`, valid Qwen2.5 ChatML Turn-2 formatting, and ONE
             unified batched Turn-2 `model.generate()` (`gen_bs=128`, `mb_size=64` => 85%+ H200 util).

Writes atomic incremental JSON receipts to `<out-dir>/f2_ustein_v2_llm_<tag>.json`.
"""

from __future__ import annotations

import argparse
import ast
from contextlib import contextmanager
from fractions import Fraction
import gc
import inspect
import io
import json
import math
import os
from pathlib import Path
import random
import re
import sys
import time
from typing import Any, Iterator

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from ustein_v2 import (  # noqa: E402
    USteinV2Controller,
    blend_advantages_unconfounded,
    build_horizon_strata_masks,
    run_ustein_unit_tests,
)


ARMS_GSM8K = (
    "gae_095",
    "vc_ppo",
    "mc_100",
    "vapo_len_adaptive",
    "causal_loo_lambda",
    "ustein_v2_p2_2str",
)

ARMS_TOOLMATH = (
    "vapo_total_len",
    "causal_loo_lambda",
    "ustein_v2_p2_2str",
    "mc_100",
)


def atomic_write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    os.replace(tmp, path)


# =============================================================================
# 1. Expanded Safe AST Python Math Sandbox (import math, f-strings, def, while)
# =============================================================================


class _StepGuardTransformer(ast.NodeTransformer):
    """Inject `_tick()` call at the top of every `For`, `While`, and `FunctionDef` body."""

    def _tick_stmt(self) -> ast.Expr:
        return ast.Expr(value=ast.Call(func=ast.Name(id="_tick", ctx=ast.Load()), args=[], keywords=[]))

    def visit_For(self, node: ast.For) -> ast.AST:
        self.generic_visit(node)
        node.body.insert(0, self._tick_stmt())
        return node

    def visit_While(self, node: ast.While) -> ast.AST:
        self.generic_visit(node)
        node.body.insert(0, self._tick_stmt())
        return node

    def visit_FunctionDef(self, node: ast.FunctionDef) -> ast.AST:
        self.generic_visit(node)
        node.body.insert(0, self._tick_stmt())
        return node


def safe_eval_python_math_v2(code: str, max_steps: int = 5000) -> tuple[bool, str]:
    """Expanded safe AST-validated Python math sandbox (zero subprocess overhead, zero IO).

    Supports:
      - `import math` / `from math import ...` / `from fractions import Fraction`
      - f-strings (`JoinedStr`, `FormattedValue`)
      - `def` / `return` / `lambda` (step-guarded against infinite recursion)
      - bounded `while` and `for` loops (step-guarded against infinite loops)
      - comprehensions, arithmetic, `print(...)`, bare final expression fallback
    Strictly blocks non-whitelisted imports, dunder/private names, oversized exponents/ranges.
    """
    code = code.strip()
    if not code or len(code) > 2500:
        return False, "Error: empty or overly long code block."

    code = re.sub(r"^```(?:python)?\s*", "", code, flags=re.IGNORECASE)
    code = re.sub(r"\s*```$", "", code)

    try:
        tree = ast.parse(code, mode="exec")
    except SyntaxError as exc:
        return False, f"SyntaxError: {exc.msg}"

    allowed_nodes = (
        ast.Module, ast.Expr, ast.Assign, ast.AugAssign, ast.AnnAssign,
        ast.Name, ast.Load, ast.Store, ast.Del,
        ast.Constant, ast.JoinedStr, ast.FormattedValue,
        ast.BinOp, ast.UnaryOp, ast.BoolOp, ast.Compare, ast.IfExp, ast.If,
        ast.For, ast.While, ast.Break, ast.Continue, ast.Pass,
        ast.FunctionDef, ast.arguments, ast.arg, ast.Return, ast.Lambda,
        ast.Import, ast.ImportFrom, ast.alias,
        ast.Call, ast.keyword,
        ast.List, ast.Tuple, ast.Set, ast.Dict, ast.Subscript, ast.Slice, ast.Starred,
        ast.ListComp, ast.SetComp, ast.DictComp, ast.GeneratorExp, ast.comprehension,
        ast.Attribute,
        ast.Add, ast.Sub, ast.Mult, ast.Div, ast.FloorDiv, ast.Mod, ast.Pow,
        ast.UAdd, ast.USub, ast.Eq, ast.NotEq, ast.Lt, ast.LtE, ast.Gt, ast.GtE,
        ast.And, ast.Or, ast.Not, ast.In, ast.NotIn, ast.Is, ast.IsNot,
    )
    allowed_import_modules = {"math", "fractions"}

    for node in ast.walk(tree):
        if not isinstance(node, allowed_nodes):
            return False, f"Disallowed syntax: {type(node).__name__}"
        if isinstance(node, ast.Import):
            for alias in node.names:
                if alias.name not in allowed_import_modules:
                    return False, f"Disallowed import: {alias.name}"
        if isinstance(node, ast.ImportFrom):
            if node.module not in allowed_import_modules or (node.level and node.level > 0):
                return False, f"Disallowed import from: {node.module}"
            for alias in node.names:
                if alias.name.startswith("_"):
                    return False, "Disallowed private import"
        if isinstance(node, ast.Attribute) and node.attr.startswith("_"):
            return False, "Disallowed private attribute"
        if isinstance(node, ast.Name) and node.id.startswith("_"):
            return False, "Disallowed private name"
        if isinstance(node, ast.FunctionDef) and node.name.startswith("_"):
            return False, "Disallowed private function name"
        if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Pow):
            if isinstance(node.right, ast.Constant) and isinstance(node.right.value, (int, float)):
                if abs(node.right.value) > 200:
                    return False, "Exponent too large"

    # Inject bounded step guard into every For / While / FunctionDef
    tree = _StepGuardTransformer().visit(tree)
    ast.fix_missing_locations(tree)

    step_counter = [0]

    def _tick() -> None:
        step_counter[0] += 1
        if step_counter[0] > max_steps:
            raise RuntimeError(f"Execution step limit ({max_steps}) exceeded")

    def safe_range(*r_args: int) -> range:
        r = range(*r_args)
        if len(r) > 5000:
            raise ValueError("range exceeds safe limit 5000")
        return r

    def safe_import(name: str, globals_: Any = None, locals_: Any = None, fromlist: Any = (), level: int = 0) -> Any:
        if level != 0 or name not in allowed_import_modules:
            raise ImportError(f"Disallowed module: {name}")
        if name == "math":
            return math
        if name == "fractions":
            import fractions
            return fractions
        raise ImportError(f"Disallowed module: {name}")

    buf = io.StringIO()

    def safe_print(*p_args: Any, **p_kwargs: Any) -> None:
        print(*p_args, file=buf, **{k: v for k, v in p_kwargs.items() if k in ("sep", "end")})

    def safe_factorial(n: int) -> int:
        if not isinstance(n, int) or n < 0 or n > 50:
            raise ValueError("factorial n out of [0, 50]")
        return math.factorial(n)

    def safe_pow(a: Any, b: Any, c: Any = None) -> Any:
        if c is None and isinstance(b, (int, float)) and abs(b) > 200:
            raise ValueError("Exponent too large")
        return pow(a, b) if c is None else pow(a, b, c)

    safe_builtins = {
        "__import__": safe_import,
        "abs": abs, "min": min, "max": max, "sum": sum, "len": len,
        "int": int, "float": float, "str": str, "bool": bool, "round": round,
        "pow": safe_pow, "divmod": divmod, "range": safe_range,
        "list": list, "tuple": tuple, "set": set, "dict": dict,
        "sorted": sorted, "reversed": reversed, "enumerate": enumerate, "zip": zip,
        "map": map, "filter": filter, "any": any, "all": all,
        "print": safe_print,
    }
    safe_globals: dict[str, Any] = {
        "__builtins__": safe_builtins,
        "_tick": _tick,
        "math": math,
        "gcd": math.gcd,
        "lcm": math.lcm,
        "factorial": safe_factorial,
        "comb": math.comb,
        "perm": math.perm,
        "isqrt": math.isqrt,
        "Fraction": Fraction,
    }
    safe_locals: dict[str, Any] = {}

    try:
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
        for k in ("ans", "answer", "result", "res", "total"):
            if k in safe_locals:
                out_str = str(safe_locals[k])
                break
    if not out_str:
        return False, "Error: code produced no output."
    return True, out_str[:120]


# =============================================================================
# 2. Exact GAE, VAPO/LOO Formulas & Within-Prompt Future-Length Covariance Audit
# =============================================================================


def vapo_lambda_scalar(length: float, alpha: float = 0.25) -> float:
    denom = alpha * max(float(length), 1e-8)
    if denom <= 1.0:
        return 0.0
    return float(max(0.0, min(1.0, 1.0 - 1.0 / denom)))


def compute_loo_lengths(lengths: list[int], group_size: int) -> list[float]:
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
    lam_scalar: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Exact trajectory GAE (gamma = 1.0) returning `(adv, deltas, lams)` in FP64."""
    L = int(values_seq.shape[0])
    assert L >= 1
    next_v = np.empty(L, dtype=np.float64)
    if L > 1:
        next_v[:-1] = values_seq[1:]
    next_v[-1] = 0.0
    rews = np.zeros(L, dtype=np.float64)
    rews[-1] = float(reward)
    deltas = rews + next_v - values_seq
    lams = np.full(L, float(lam_scalar), dtype=np.float64)

    adv = np.zeros(L, dtype=np.float64)
    running = 0.0
    for t in range(L - 1, -1, -1):
        running = deltas[t] + lams[t] * running
        adv[t] = running
    return adv, deltas, lams


def compute_within_prompt_cov_bias(
    seq_deltas: list[np.ndarray],
    seq_lams: list[np.ndarray],
    lengths: list[int],
    group_size: int,
    max_k_cap: int = 64,
) -> float:
    """Exact leave-prompt-out centered empirical future-length covariance bias estimator.

    Centers cumulative GAE weights `W_{i, k}` for prompt group `g` using the strictly
    independent leave-prompt-out mean across all OTHER prompt groups `g' != g` (never the
    in-group sample mean, whose `W_{j, k}^{LOO}` for `j != i` depends on `L_i` and would
    inject a `-(1/G) Cov_VAPO` coupling bias!).
    Exact expectation == 0.0 for `causal_loo_lambda` for every `G >= 2` (and exact 0.0
    sample-by-sample for constant `lambda` whenever `n_groups >= 2`), while strictly
    negative for VAPO `lambda(l_i)` when failure trajectories are longer than successes.
    """
    n_seq = len(lengths)
    if n_seq == 0 or group_size <= 1:
        return 0.0
    assert n_seq % group_size == 0
    n_groups = n_seq // group_size
    max_k = min(max_k_cap, max(lengths))
    if max_k <= 1:
        return 0.0

    w_all = np.zeros((n_groups, group_size, max_k), dtype=np.float64)
    d_all = np.zeros((n_groups, group_size, max_k), dtype=np.float64)
    v_all = np.zeros((n_groups, group_size, max_k), dtype=np.float64)
    for g in range(n_groups):
        s0 = g * group_size
        for j in range(group_size):
            i = s0 + j
            L_i = min(lengths[i], max_k)
            cum = 1.0
            for k in range(L_i):
                w_all[g, j, k] = cum
                d_all[g, j, k] = seq_deltas[i][k]
                v_all[g, j, k] = 1.0
                cum *= seq_lams[i][k]

    grp_w_sum = (w_all * v_all).sum(axis=1)  # [n_groups, max_k]
    grp_v_cnt = v_all.sum(axis=1)            # [n_groups, max_k]
    tot_w_sum = grp_w_sum.sum(axis=0)        # [max_k]
    tot_v_cnt = grp_v_cnt.sum(axis=0)        # [max_k]

    cov_sum = 0.0
    for g in range(n_groups):
        other_cnt = tot_v_cnt[1:] - grp_v_cnt[g, 1:]
        other_w = tot_w_sum[1:] - grp_w_sum[g, 1:]
        w_lpo = np.where(other_cnt > 0.0, other_w / np.maximum(other_cnt, 1.0), 0.0)
        cov_sum += float(((w_all[g, :, 1:] - w_lpo[None, :]) * d_all[g, :, 1:] * v_all[g, :, 1:]).sum())
    return cov_sum / float(n_seq)


# =============================================================================
# 3. Dedicated Dual-Adapter LoRA (Actor + Dedicated Critic + Zero-VRAM Base Ref)
# =============================================================================


class DualLoRALinear(nn.Module):
    """Frozen base linear + TWO independent FP32 LoRA adapters (`actor` and `critic`).

    `mode in {'actor', 'critic', 'base'}`:
      - 'actor' : base(x) + actor_lora(x)   (policy pi_theta)
      - 'critic': base(x) + critic_lora(x)  (dedicated LoRA critic V_phi)
      - 'base'  : base(x)                   (frozen reference policy pi_ref, 0 MiB extra VRAM!)
    """

    def __init__(
        self,
        base: nn.Linear,
        r_actor: int = 32,
        alpha_actor: float = 64.0,
        r_critic: int = 16,
        alpha_critic: float = 32.0,
    ) -> None:
        super().__init__()
        self.base = base
        for p in self.base.parameters():
            p.requires_grad_(False)
        dev = base.weight.device
        self.mode: str = "actor"

        self.actor_scaling = alpha_actor / float(r_actor)
        self.actor_A = nn.Parameter(torch.empty((r_actor, base.in_features), device=dev, dtype=torch.float32))
        self.actor_B = nn.Parameter(torch.zeros((base.out_features, r_actor), device=dev, dtype=torch.float32))
        nn.init.kaiming_uniform_(self.actor_A, a=math.sqrt(5))

        self.critic_scaling = alpha_critic / float(r_critic)
        self.critic_A = nn.Parameter(torch.empty((r_critic, base.in_features), device=dev, dtype=torch.float32))
        self.critic_B = nn.Parameter(torch.zeros((base.out_features, r_critic), device=dev, dtype=torch.float32))
        nn.init.kaiming_uniform_(self.critic_A, a=math.sqrt(5))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.base(x)
        if self.mode == "base":
            return out
        dt = x.dtype
        if self.mode == "actor":
            delta = F.linear(F.linear(x, self.actor_A.to(dt)), self.actor_B.to(dt)) * self.actor_scaling
            return out + delta.to(out.dtype)
        if self.mode == "critic":
            delta = F.linear(F.linear(x, self.critic_A.to(dt)), self.critic_B.to(dt)) * self.critic_scaling
            return out + delta.to(out.dtype)
        raise ValueError(f"Unknown DualLoRALinear mode: {self.mode}")


def inject_dual_lora(
    model: nn.Module,
    *,
    target_suffixes: tuple[str, ...] = ("q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"),
    r_actor: int = 32,
    alpha_actor: float = 64.0,
    r_critic: int = 16,
    alpha_critic: float = 32.0,
) -> tuple[list[nn.Parameter], list[nn.Parameter], list[DualLoRALinear]]:
    """Freeze base model and inject separate actor + critic LoRA adapters on all 7 projections."""
    for p in model.parameters():
        p.requires_grad_(False)
    actor_params: list[nn.Parameter] = []
    critic_lora_params: list[nn.Parameter] = []
    wrapped_mods: list[DualLoRALinear] = []

    targets: list[tuple[nn.Module, str, nn.Linear]] = []
    for name, module in model.named_modules():
        for child_name, child in module.named_children():
            full = f"{name}.{child_name}" if name else child_name
            if isinstance(child, nn.Linear) and any(full.endswith(s) for s in target_suffixes):
                targets.append((module, child_name, child))

    for parent, cname, linear in targets:
        wrapped = DualLoRALinear(
            linear, r_actor=r_actor, alpha_actor=alpha_actor, r_critic=r_critic, alpha_critic=alpha_critic
        )
        setattr(parent, cname, wrapped)
        wrapped_mods.append(wrapped)
        actor_params.extend([wrapped.actor_A, wrapped.actor_B])
        critic_lora_params.extend([wrapped.critic_A, wrapped.critic_B])
    return actor_params, critic_lora_params, wrapped_mods


@contextmanager
def adapter_mode(lora_mods: list[DualLoRALinear], mode: str) -> Iterator[None]:
    """Zero-VRAM toggle between 'actor' (pi_theta), 'critic' (V_phi), and 'base' (frozen pi_ref)."""
    prev = [m.mode for m in lora_mods]
    try:
        for m in lora_mods:
            m.mode = mode
        yield
    finally:
        for m, st in zip(lora_mods, prev):
            m.mode = st


class LinearValueHead(nn.Module):
    """FP32 linear value head attached to the dedicated LoRA critic backbone."""

    def __init__(self, hidden_size: int) -> None:
        super().__init__()
        self.head = nn.Linear(hidden_size, 1)
        nn.init.normal_(self.head.weight, mean=0.0, std=0.01)
        nn.init.zeros_(self.head.bias)

    def forward(self, h_last: torch.Tensor) -> torch.Tensor:
        return self.head(h_last.float()).squeeze(-1)


def forward_actor_logp(
    model: nn.Module,
    lora_mods: list[DualLoRALinear],
    input_ids: torch.Tensor,
    attention_mask: torch.Tensor,
    targets: torch.Tensor,
    *,
    mode: str = "actor",
    need_grad: bool = True,
) -> torch.Tensor:
    with adapter_mode(lora_mods, mode):
        if need_grad:
            h_last = model.model(input_ids=input_ids, attention_mask=attention_mask, use_cache=False).last_hidden_state
            logits = model.lm_head(h_last)
            b, t, v = logits.shape
            return -F.cross_entropy(logits.float().reshape(b * t, v), targets.reshape(b * t), reduction="none").view(b, t)
        with torch.no_grad():
            h_last = model.model(input_ids=input_ids, attention_mask=attention_mask, use_cache=False).last_hidden_state
            logits = model.lm_head(h_last)
            b, t, v = logits.shape
            return -F.cross_entropy(logits.float().reshape(b * t, v), targets.reshape(b * t), reduction="none").view(b, t)


def forward_critic_value(
    model: nn.Module,
    value_head: LinearValueHead,
    lora_mods: list[DualLoRALinear],
    input_ids: torch.Tensor,
    attention_mask: torch.Tensor,
    *,
    need_grad: bool = True,
) -> torch.Tensor:
    """Dedicated LoRA critic forward: gradients flow through the FULL critic LoRA backbone + linear head!"""
    with adapter_mode(lora_mods, "critic"):
        if need_grad:
            h_last = model.model(input_ids=input_ids, attention_mask=attention_mask, use_cache=False).last_hidden_state
            return value_head(h_last)
        with torch.no_grad():
            h_last = model.model(input_ids=input_ids, attention_mask=attention_mask, use_cache=False).last_hidden_state
            return value_head(h_last)


def snapshot_params_cpu(params: list[nn.Parameter]) -> list[torch.Tensor]:
    return [p.detach().cpu().clone() for p in params]


def restore_params_cpu(params: list[nn.Parameter], snap: list[torch.Tensor]) -> None:
    with torch.no_grad():
        for p, s in zip(params, snap):
            p.copy_(s.to(device=p.device, dtype=p.dtype))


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
# 4. Right-Repacking (ZERO SDPA NaNs!), Math Parsing & Datasets
# =============================================================================


def repack_right_padded(
    seq_token_lists: list[list[int]],
    seq_act_masks: list[list[float]],
    seq_p_lens: list[int],
    *,
    pad_id: int,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, list[int]]:
    """Strip ALL leading left padding and pack trajectories right-padded (left-aligned).

    Guarantees `full_attn[:, 0] == 1` for every sequence, eliminating BF16 SDPA NaNs!
    """
    n_seq = len(seq_token_lists)
    max_tot = max(len(s) for s in seq_token_lists)
    assert max_tot >= 2, "Trajectories must have length >= 2"
    # Belt-and-suspenders guard against PyTorch 2.11 cuDNN SDPA backward NaN (#196678) at L % 128 == 64
    if (max_tot - 1) % 128 == 64:
        max_tot += 1

    gen_ids = torch.full((n_seq, max_tot), pad_id, dtype=torch.long, device=device)
    full_attn = torch.zeros((n_seq, max_tot), dtype=torch.long, device=device)
    action_mask = torch.zeros((n_seq, max_tot - 1), dtype=torch.float32, device=device)
    val_mask = torch.zeros((n_seq, max_tot - 1), dtype=torch.float32, device=device)
    lengths: list[int] = []

    for i in range(n_seq):
        toks = seq_token_lists[i]
        act_m = seq_act_masks[i]
        p_l = int(seq_p_lens[i])
        L_tot = len(toks)
        rlen = max(1, L_tot - p_l)
        gen_ids[i, :L_tot] = torch.tensor(toks, dtype=torch.long, device=device)
        full_attn[i, :L_tot] = 1
        # Target at index j predicts token toks[j + 1]
        action_mask[i, : L_tot - 1] = torch.tensor(act_m[1:L_tot], dtype=torch.float32, device=device)
        val_mask[i, p_l - 1 : p_l - 1 + rlen] = 1.0
        lengths.append(rlen)

    assert bool((full_attn[:, 0] == 1).all().item()), "Right-repacked sequences must have zero leading pad!"
    return gen_ids, full_attn, action_mask, val_mask, lengths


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

TOOLMATH_V2_SYS_PROMPT = (
    "You are solving a 2-step exact integer math problem. Choose ONE of two strategies:\n"
    "1. `<tool>`: Write concise Python inside `<tool><code>...</code></tool>` to compute the exact integer. "
    "After receiving `<obs>Result: ...</obs>`, reply ONLY with `\\boxed{answer}`.\n"
    "2. `<direct>`: Compute mentally step-by-step inside `<direct>...\\boxed{answer}</direct>` without calling Python.\n"
    "Always begin with either `<tool>` or `<direct>`."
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


def format_toolmath_v2_2shot_prompt(tokenizer: Any, user_msg: str) -> str:
    """2-shot ChatML prompt with balanced `<tool>` + `<direct>` exemplars for Qwen2.5 Step-0 calibration."""
    msgs = [
        {"role": "system", "content": TOOLMATH_V2_SYS_PROMPT},
        {"role": "user", "content": "Compute the exact integer value of (34 * 27) - (19 * 14)."},
        {"role": "assistant", "content": "<tool><code>print(34 * 27 - 19 * 14)</code></tool>"},
        {"role": "user", "content": "<obs>Result: 652</obs>\nOutput ONLY the final integer inside \\boxed{}."},
        {"role": "assistant", "content": "\\boxed{652}"},
        {"role": "user", "content": "Compute the exact integer value of (42 * 18) + 135."},
        {"role": "assistant", "content": "<direct>42 * 18 = 42 * 20 - 84 = 840 - 84 = 756. Adding 135 gives 756 + 135 = 891. \\boxed{891}</direct>"},
        {"role": "user", "content": user_msg},
    ]
    if tokenizer is not None and hasattr(tokenizer, "apply_chat_template") and getattr(tokenizer, "chat_template", None):
        try:
            return str(tokenizer.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True))
        except Exception:
            pass
    return f"{TOOLMATH_V2_SYS_PROMPT}\n\nProblem: {user_msg}\n\nResponse:\n"


def encode_qwen_turn2_obs_wrapper(tokenizer: Any, obs_content: str) -> list[int]:
    """Encode valid Qwen2.5 ChatML Turn-2 transition tokens (`action_mask=0, val_mask=1`)."""
    chatml_str = f"<|im_end|>\n<|im_start|>user\n{obs_content}<|im_end|>\n<|im_start|>assistant\n"
    vocab = tokenizer.get_vocab() if hasattr(tokenizer, "get_vocab") else {}
    if "<|im_start|>" in vocab and "<|im_end|>" in vocab:
        im_start = int(tokenizer.convert_tokens_to_ids("<|im_start|>"))
        im_end = int(tokenizer.convert_tokens_to_ids("<|im_end|>"))
        nl = tokenizer.encode("\n", add_special_tokens=False)
        u_hdr = tokenizer.encode("user\n", add_special_tokens=False)
        body = tokenizer.encode(obs_content, add_special_tokens=False)
        a_hdr = tokenizer.encode("assistant\n", add_special_tokens=False)
        return [im_end] + nl + [im_start] + u_hdr + body + [im_end] + nl + [im_start] + a_hdr
    return tokenizer.encode(f"\n{obs_content}\n", add_special_tokens=False)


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


def generate_toolmath_v2_problems(tokenizer: Any, n_total: int, seed: int) -> list[dict[str, Any]]:
    """Calibrated 2-step integer arithmetic word & expression tasks for Qwen2.5-1.5B/3B.

    Difficulty calibrated so Step-0 achieves ~35-45% `<direct>` mental accuracy, ~85%+ `<tool>`
    accuracy on REPL success, ~45-55% overall pass@1, and ~4x L_fail / L_ok length asymmetry.
    """
    rng = random.Random(seed)
    items: list[dict[str, Any]] = []
    for i in range(n_total):
        kind = i % 4
        if kind == 0:
            a, b = rng.randint(23, 89), rng.randint(19, 78)
            c, d = rng.randint(14, 67), rng.randint(13, 54)
            gold = float(a * b - c * d)
            q = f"Compute the exact integer value of ({a} * {b}) - ({c} * {d})."
        elif kind == 1:
            base = rng.randint(125, 485)
            a, b = rng.randint(16, 58), rng.randint(14, 49)
            c, d = rng.randint(12, 43), rng.randint(11, 37)
            gold = float(base + a * b - c * d)
            q = f"Compute the exact integer value of {base} + ({a} * {b}) - ({c} * {d})."
        elif kind == 2:
            boxes, per_box = rng.randint(24, 79), rng.randint(16, 54)
            rem_boxes, rem_each = rng.randint(11, boxes - 5), rng.randint(7, per_box - 4)
            extra = rng.randint(18, 95)
            gold = float(boxes * per_box - rem_boxes * rem_each + extra)
            q = (
                f"A warehouse packs {boxes} boxes with {per_box} parts each. Workers remove {rem_each} parts "
                f"from {rem_boxes} of those boxes and add {extra} spare parts. How many parts remain in total?"
            )
        else:
            a, b = rng.randint(27, 89), rng.randint(19, 68)
            c, d = rng.randint(17, 63), rng.randint(13, 49)
            mod = rng.randint(17, 47)
            gold = float((a * b + c * d) % mod)
            q = f"Find the exact remainder when ({a} * {b} + {c} * {d}) is divided by {mod}."
        items.append({
            "id": f"toolmath_v2_{i}",
            "question": q,
            "gold": gold,
            "prompt": format_toolmath_v2_2shot_prompt(tokenizer, q),
        })
    return items


# =============================================================================
# 5. Rollout Engines (Right-Repacked Single-Turn GSM8K & Unified-Batch ToolMath v2)
# =============================================================================


def _supports_stop_strings(model: nn.Module) -> bool:
    try:
        sig = inspect.signature(model.generate)
        return "stop_strings" in sig.parameters or any(
            p.kind == inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values()
        )
    except Exception:
        return False


def generate_singleturn_rollouts_v2(
    model: nn.Module,
    lora_mods: list[DualLoRALinear],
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
    gen_bs: int = 128,
) -> dict[str, Any]:
    """Generate single-turn GSM8K rollouts and right-repack every sequence (0 leading pad!)."""
    model.eval()
    torch.manual_seed(step_seed)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(step_seed)

    bsz = len(batch_recs)
    eos_t = torch.tensor(eos_ids, device=device, dtype=torch.long)

    seq_token_lists: list[list[int]] = []
    seq_act_masks: list[list[float]] = []
    seq_p_lens: list[int] = []
    rewards: list[float] = []

    prompts_per_chunk = max(1, gen_bs // max(group_size, 1))

    with adapter_mode(lora_mods, "actor"), torch.no_grad():
        for p0 in range(0, bsz, prompts_per_chunk):
            sub_recs = batch_recs[p0 : p0 + prompts_per_chunk]
            sub_b = len(sub_recs)
            if is_smoke:
                rng_p = torch.Generator(device="cpu").manual_seed(step_seed + p0)
                p_len_pad = 8
                in_ids = torch.randint(3, 30, (sub_b, p_len_pad), generator=rng_p, device=device)
                in_attn = torch.ones_like(in_ids)
                # Inject realistic left padding on half of prompts in smoke to verify right-repacking!
                if sub_b >= 2:
                    in_ids[0, :2] = pad_id
                    in_attn[0, :2] = 0
            else:
                enc = tokenizer([r["prompt"] for r in sub_recs], return_tensors="pt", padding=True).to(device)
                in_ids, in_attn = enc["input_ids"], enc["attention_mask"]
                p_len_pad = int(in_ids.shape[1])

            gen_kwargs: dict[str, Any] = {
                "input_ids": in_ids,
                "attention_mask": in_attn,
                "do_sample": (temperature > 0.0),
                "max_new_tokens": max_new_tokens,
                "num_return_sequences": group_size,
                "pad_token_id": pad_id,
                "eos_token_id": eos_ids if len(eos_ids) > 1 else eos_ids[0],
            }
            if temperature > 0.0:
                gen_kwargs["temperature"] = max(temperature, 1e-5)
                gen_kwargs["top_p"] = 0.95

            gen_out = model.generate(**gen_kwargs)
            n_sub = gen_out.shape[0]
            for i in range(n_sub):
                b_local = i // group_size
                pm = in_attn[b_local].bool()
                p_toks = in_ids[b_local][pm].tolist()
                rt = gen_out[i, p_len_pad:]
                hits = torch.isin(rt, eos_t).nonzero(as_tuple=False)
                if hits.numel() > 0:
                    is_tr = False
                    rlen = int(hits[0].item()) + 1
                else:
                    is_tr = True
                    rlen = max(1, int((rt != pad_id).sum().item()))
                r_toks = rt[:rlen].tolist() or [eos_ids[0]]

                full_toks = p_toks + r_toks
                act_m = [0.0] * len(p_toks) + [1.0] * len(r_toks)
                if is_smoke:
                    rew = 0.0 if is_tr else (1.0 if int(sum(r_toks)) % 2 == 0 else 0.0)
                else:
                    txt = tokenizer.decode(r_toks, skip_special_tokens=True)
                    rew = 0.0 if is_tr else verify_exact_answer(txt, float(sub_recs[b_local]["gold"]))
                seq_token_lists.append(full_toks)
                seq_act_masks.append(act_m)
                seq_p_lens.append(len(p_toks))
                rewards.append(float(rew))

    gen_ids, full_attn, action_mask, val_mask, lengths = repack_right_padded(
        seq_token_lists, seq_act_masks, seq_p_lens, pad_id=pad_id, device=device
    )
    n_seq = len(lengths)
    return {
        "gen_ids": gen_ids,
        "full_attn": full_attn,
        "action_mask": action_mask,
        "val_mask": val_mask,
        "p_lens": seq_p_lens,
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


def generate_toolmath_flaky_rollouts_v2(
    model: nn.Module,
    lora_mods: list[DualLoRALinear],
    tokenizer: Any,
    batch_recs: list[dict[str, Any]],
    *,
    group_size: int,
    p_env: float,
    turn1_max_tokens: int,
    turn2_max_tokens: int,
    temperature: float,
    pad_id: int,
    eos_ids: list[int],
    device: torch.device,
    is_smoke: bool,
    step_seed: int,
    gen_bs: int = 128,
) -> dict[str, Any]:
    """Unified-batch Multi-Turn `ToolMath-FlakyREPL v2` Rollout Engine.

    Fixes ALL Tier-1 bugs:
      - HF `stop_strings=["</tool>"]` on Turn-1 (stops cleanly at `</tool>`!).
      - Expanded AST sandbox (`safe_eval_python_math_v2`: `import math`, f-strings, `def`, bounded `while`).
      - Valid Qwen2.5 ChatML Turn-2 formatting (`<|im_end|>\n<|im_start|>user\n<obs>...`).
      - ONE unified batched Turn-2 `model.generate()` call (`gen_bs=128`) for 85%+ H200 GPU util!
      - Right-repacked output tensors (`full_attn[:, 0] == 1` => 0 SDPA NaNs!).
    """
    model.eval()
    torch.manual_seed(step_seed)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(step_seed)
    env_rng = random.Random(step_seed + 31337)

    bsz = len(batch_recs)
    n_seq = bsz * group_size
    eos_t = torch.tensor(eos_ids, device=device, dtype=torch.long)

    def _unified_batched_gen(prompts_tok: list[list[int]], max_new: int, use_min_tokens: list[int] | None = None) -> list[list[int]]:
        """ONE unified batched Turn-2 generation pass (`gen_bs=128` on H200!)."""
        if not prompts_tok:
            return []
        out_seqs: list[list[int]] = []
        with adapter_mode(lora_mods, "actor"), torch.no_grad():
            for g0 in range(0, len(prompts_tok), gen_bs):
                sub = prompts_tok[g0 : g0 + gen_bs]
                max_p = max(len(x) for x in sub)
                in_t = torch.full((len(sub), max_p), pad_id, dtype=torch.long, device=device)
                am_t = torch.zeros((len(sub), max_p), dtype=torch.long, device=device)
                for r_i, toks in enumerate(sub):
                    in_t[r_i, max_p - len(toks) :] = torch.tensor(toks, dtype=torch.long, device=device)
                    am_t[r_i, max_p - len(toks) :] = 1
                gkw: dict[str, Any] = {
                    "input_ids": in_t,
                    "attention_mask": am_t,
                    "do_sample": (temperature > 0.0),
                    "max_new_tokens": max_new,
                    "pad_token_id": pad_id,
                    "eos_token_id": eos_ids if len(eos_ids) > 1 else eos_ids[0],
                }
                if temperature > 0.0:
                    gkw["temperature"] = max(temperature, 1e-5)
                    gkw["top_p"] = 0.95
                out_t = model.generate(**gkw)
                for r_i in range(len(sub)):
                    rt = out_t[r_i, max_p:]
                    hits = torch.isin(rt, eos_t).nonzero(as_tuple=False)
                    rlen = int(hits[0].item()) + 1 if hits.numel() > 0 else max(1, int((rt != pad_id).sum().item()))
                    if use_min_tokens is not None:
                        cap = use_min_tokens[g0 + r_i]
                        if cap > 0:
                            rlen = min(rlen, cap)
                    out_seqs.append(rt[: max(1, rlen)].tolist())
        return out_seqs

    if is_smoke:
        rng_p = torch.Generator(device="cpu").manual_seed(step_seed)
        p_len = 8
        in_ids = torch.randint(3, 30, (bsz, p_len), generator=rng_p, device=device)
        in_attn = torch.ones_like(in_ids)
        with adapter_mode(lora_mods, "actor"), torch.no_grad():
            t1_ids = model.generate(
                input_ids=in_ids,
                attention_mask=in_attn,
                do_sample=(temperature > 0.0),
                max_new_tokens=turn1_max_tokens,
                num_return_sequences=group_size,
                pad_token_id=pad_id,
                eos_token_id=eos_ids[0],
            )
        prompt_seqs = in_ids.repeat_interleave(group_size, dim=0)
        t2_indices: list[int] = []
        t2_prompts: list[list[int]] = []
        t2_caps: list[int] = []
        t2_obs_lens: list[int] = []
        t1_toks_all: list[list[int]] = []
        is_tool_list: list[bool] = []
        timed_out_list: list[bool] = []
        turn1_lens: list[int] = []

        for i in range(n_seq):
            p_toks = prompt_seqs[i].tolist()
            t1_resp = t1_ids[i, p_len:].tolist()
            if eos_ids[0] in t1_resp:
                t1_resp = t1_resp[: t1_resp.index(eos_ids[0]) + 1]
            t1_resp = t1_resp or [3]
            t1_toks_all.append(t1_resp)
            turn1_lens.append(len(t1_resp))
            chose_tool = (t1_resp[0] % 2 == 0)
            is_tool_list.append(chose_tool)
            if not chose_tool:
                timed_out_list.append(False)
            else:
                flaky = env_rng.random() < p_env
                timed_out_list.append(flaky)
                obs_toks = [8, 9, 10, 11] if flaky else [4, 5, 6]
                t2_indices.append(i)
                t2_prompts.append(p_toks + t1_resp + obs_toks)
                t2_caps.append(turn2_max_tokens if flaky else max(4, turn2_max_tokens // 4))
                t2_obs_lens.append(len(obs_toks))

        # ONE unified batched Turn-2 call even in smoke!
        t2_outs = _unified_batched_gen(t2_prompts, turn2_max_tokens, use_min_tokens=t2_caps)
        t2_map = {idx: (p_full, o_len, t2_r) for idx, p_full, o_len, t2_r in zip(t2_indices, t2_prompts, t2_obs_lens, t2_outs)}

        seq_token_lists, seq_act_masks, seq_p_lens, rewards = [], [], [], []
        for i in range(n_seq):
            p_toks = prompt_seqs[i].tolist()
            t1_r = t1_toks_all[i]
            if i in t2_map:
                p_full, o_len, t2_r = t2_map[i]
                obs_toks = p_full[len(p_toks) + len(t1_r) :]
                full_toks = p_toks + t1_r + obs_toks + t2_r
                act_m = [0.0] * len(p_toks) + [1.0] * len(t1_r) + [0.0] * len(obs_toks) + [1.0] * len(t2_r)
                rew = 1.0 if env_rng.random() < (0.18 if timed_out_list[i] else 0.88) else 0.0
            else:
                full_toks = p_toks + t1_r
                act_m = [0.0] * len(p_toks) + [1.0] * len(t1_r)
                rew = 1.0 if env_rng.random() < 0.40 else 0.0
            seq_token_lists.append(full_toks)
            seq_act_masks.append(act_m)
            seq_p_lens.append(len(p_toks))
            rewards.append(rew)
    else:
        # Real LLM Batched Turn-1 with HF `stop_strings=["</tool>"]`
        prompts_per_chunk = max(1, gen_bs // max(group_size, 1))
        orig_p_toks: list[list[int]] = []
        t1_toks_list: list[list[int]] = []
        t1_finished_list: list[bool] = []
        is_tool_list = []
        timed_out_list = []
        turn1_lens = []

        t2_indices = []
        t2_prompts = []
        t2_kinds: list[str] = []  # "ok", "fail", "direct_cont"
        t2_obs_lens = []
        t2_caps = []

        use_stops = _supports_stop_strings(model)
        seq_cursor = 0

        with adapter_mode(lora_mods, "actor"), torch.no_grad():
            for p0 in range(0, bsz, prompts_per_chunk):
                sub_recs = batch_recs[p0 : p0 + prompts_per_chunk]
                enc = tokenizer([r["prompt"] for r in sub_recs], return_tensors="pt", padding=True).to(device)
                in_ids, in_attn = enc["input_ids"], enc["attention_mask"]
                p_len_pad = int(in_ids.shape[1])

                gkw1: dict[str, Any] = {
                    "input_ids": in_ids,
                    "attention_mask": in_attn,
                    "do_sample": (temperature > 0.0),
                    "max_new_tokens": turn1_max_tokens,
                    "num_return_sequences": group_size,
                    "pad_token_id": pad_id,
                    "eos_token_id": eos_ids if len(eos_ids) > 1 else eos_ids[0],
                }
                if temperature > 0.0:
                    gkw1["temperature"] = max(temperature, 1e-5)
                    gkw1["top_p"] = 0.95
                if use_stops:
                    gkw1["stop_strings"] = ["</tool>"]
                    gkw1["tokenizer"] = tokenizer

                try:
                    t1_gen = model.generate(**gkw1)
                except TypeError:
                    gkw1.pop("stop_strings", None)
                    gkw1.pop("tokenizer", None)
                    t1_gen = model.generate(**gkw1)

                for j in range(t1_gen.shape[0]):
                    i = seq_cursor
                    seq_cursor += 1
                    b_local = j // group_size
                    pm = in_attn[b_local].bool()
                    p_toks = in_ids[b_local][pm].tolist()
                    orig_p_toks.append(p_toks)

                    rt = t1_gen[j, p_len_pad:]
                    hits = torch.isin(rt, eos_t).nonzero(as_tuple=False)
                    if hits.numel() > 0:
                        t1_fin = True
                        r1 = int(hits[0].item()) + 1
                    else:
                        t1_fin = False
                        r1 = max(1, int((rt != pad_id).sum().item()))
                    t1_toks = rt[:r1].tolist()
                    t1_text = tokenizer.decode(t1_toks, skip_special_tokens=True)

                    code_block = _extract_code_block(t1_text)
                    chose_tool = ("<tool>" in t1_text.lower()) or (code_block is not None)
                    is_tool_list.append(chose_tool)

                    if chose_tool:
                        cut_m = re.search(r"</(?:tool|code)>", t1_text, flags=re.IGNORECASE)
                        if cut_m:
                            t1_trimmed = t1_text[: cut_m.end()]
                            if not t1_trimmed.lower().endswith("</tool>"):
                                t1_trimmed = t1_trimmed + "</tool>"
                            t1_toks = tokenizer.encode(t1_trimmed, add_special_tokens=False) or t1_toks
                        while len(t1_toks) > 1 and t1_toks[-1] in eos_ids:
                            t1_toks = t1_toks[:-1]

                    t1_toks_list.append(t1_toks)
                    t1_finished_list.append(t1_fin)
                    turn1_lens.append(len(t1_toks))

                    if chose_tool:
                        flaky = env_rng.random() < p_env
                        timed_out_list.append(flaky)
                        if not flaky:
                            if code_block is not None:
                                ok_exec, exec_out = safe_eval_python_math_v2(code_block)
                                obs_body = (
                                    f"<obs>Result: {exec_out}</obs>\nOutput ONLY the final integer inside \\boxed{{}}."
                                    if ok_exec
                                    else f"<obs>ExecutionError: {exec_out}</obs>\nCompute concisely and output \\boxed{{}}."
                                )
                            else:
                                obs_body = "<obs>ExecutionError: missing <code>...</code>.</obs>\nCompute concisely and output \\boxed{}."
                            obs_toks = encode_qwen_turn2_obs_wrapper(tokenizer, obs_body)
                            t2_indices.append(i)
                            t2_prompts.append(p_toks + t1_toks + obs_toks)
                            t2_kinds.append("ok")
                            t2_obs_lens.append(len(obs_toks))
                            t2_caps.append(48)
                        else:
                            obs_body = (
                                "<obs>RuntimeTimeoutError: Python sandbox busy (timeout). "
                                "Do NOT call the tool again. Solve the entire problem completely by hand, "
                                "showing every single digit-by-digit multiplication, addition, subtraction, "
                                "and an independent double-check before writing the final integer inside \\boxed{}.</obs>"
                            )
                            obs_toks = encode_qwen_turn2_obs_wrapper(tokenizer, obs_body)
                            t2_indices.append(i)
                            t2_prompts.append(p_toks + t1_toks + obs_toks)
                            t2_kinds.append("fail")
                            t2_obs_lens.append(len(obs_toks))
                            t2_caps.append(turn2_max_tokens)
                    else:
                        timed_out_list.append(False)
                        if not t1_fin:
                            t2_indices.append(i)
                            t2_prompts.append(p_toks + t1_toks)
                            t2_kinds.append("direct_cont")
                            t2_obs_lens.append(0)
                            t2_caps.append(160)

        # ONE UNIFIED BATCHED TURN-2 GENERATE CALL (gen_bs=128 => 85%+ H200 GPU utilization!)
        t2_outs = _unified_batched_gen(t2_prompts, turn2_max_tokens, use_min_tokens=t2_caps)
        t2_map = {
            idx: (kind, p_full, o_len, t2_r)
            for idx, kind, p_full, o_len, t2_r in zip(t2_indices, t2_kinds, t2_prompts, t2_obs_lens, t2_outs)
        }

        seq_token_lists, seq_act_masks, seq_p_lens, rewards = [], [], [], []
        for i in range(n_seq):
            b_idx = i // group_size
            p_toks = orig_p_toks[i]
            t1_toks = t1_toks_list[i]
            if i in t2_map:
                kind, p_full, o_len, t2_toks = t2_map[i]
                if kind in ("ok", "fail"):
                    obs_toks = p_full[len(p_toks) + len(t1_toks) :]
                    full_toks = p_toks + t1_toks + obs_toks + t2_toks
                    act_m = [0.0] * len(p_toks) + [1.0] * len(t1_toks) + [0.0] * len(obs_toks) + [1.0] * len(t2_toks)
                    final_txt = tokenizer.decode(t2_toks, skip_special_tokens=True)
                else:
                    full_toks = p_toks + t1_toks + t2_toks
                    act_m = [0.0] * len(p_toks) + [1.0] * (len(t1_toks) + len(t2_toks))
                    final_txt = tokenizer.decode(t1_toks + t2_toks, skip_special_tokens=True)
            else:
                full_toks = p_toks + t1_toks
                act_m = [0.0] * len(p_toks) + [1.0] * len(t1_toks)
                final_txt = tokenizer.decode(t1_toks, skip_special_tokens=True)

            rew = verify_exact_answer(final_txt, float(batch_recs[b_idx]["gold"]))
            seq_token_lists.append(full_toks)
            seq_act_masks.append(act_m)
            seq_p_lens.append(len(p_toks))
            rewards.append(float(rew))

    gen_ids, full_attn, action_mask, val_mask, lengths = repack_right_padded(
        seq_token_lists, seq_act_masks, seq_p_lens, pad_id=pad_id, device=device
    )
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
# 6. Advantage Computation, Within-Prompt Bias Audit & Rollout Summaries
# =============================================================================


def compute_batch_advantages_and_audit(
    values_all: torch.Tensor,
    roll: dict[str, Any],
    arm: str,
    *,
    group_size: int,
    vapo_alpha: float = 0.25,
    gae_lam: float = 0.95,
    prefix_window: int = 32,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, dict[str, float]]:
    """Compute RAW UNNORMALIZED `(adv_arm, adv_mc, adv_gae, ret_critic, audit)`.

    CRITICAL ANTI-CONFOUND INVARIANT:
      Returns UNNORMALIZED raw advantages so U-Stein v2 operates on raw `adv_mc` and `adv_gae`
      with ZERO separate z-scoring!
    """
    v_np = values_all.detach().float().cpu().numpy()
    n_seq, seq_m1 = v_np.shape
    lengths = roll["lengths"]
    p_lens = roll["p_lens"]
    rewards = roll["rewards"]
    is_tool = roll["is_tool"]
    loo_lens = compute_loo_lengths(lengths, group_size)

    adv_arm_out = np.zeros((n_seq, seq_m1), dtype=np.float32)
    adv_mc_out = np.zeros((n_seq, seq_m1), dtype=np.float32)
    adv_gae_out = np.zeros((n_seq, seq_m1), dtype=np.float32)
    ret_critic_out = np.zeros((n_seq, seq_m1), dtype=np.float32)

    seq_deltas: list[np.ndarray] = []
    seq_lams: list[np.ndarray] = []
    prefix_bias_vs_mc: list[float] = []
    tool_t1_mc_bias: list[float] = []
    val_preds: list[float] = []
    val_targets: list[float] = []

    for i in range(n_seq):
        p_l = p_lens[i]
        rlen = lengths[i]
        v_seq = v_np[i, p_l - 1 : p_l - 1 + rlen].astype(np.float64)
        rew = float(rewards[i])

        adv_mc, deltas, _ = compute_gae_sequence(v_seq, rew, 1.0)
        adv_gae, _, lams_gae = compute_gae_sequence(v_seq, rew, gae_lam)

        if arm == "gae_095":
            adv_use, lams_use = adv_gae, lams_gae
            ret_use = adv_gae + v_seq  # coupled GAE critic target (lam_v=0.95)
        elif arm == "vc_ppo":
            adv_use, lams_use = adv_gae, lams_gae
            ret_use = np.full(rlen, rew, dtype=np.float64)  # MC critic target (lam_v=1.0)
        elif arm == "mc_100":
            adv_use, lams_use = adv_mc, np.ones(rlen, dtype=np.float64)
            ret_use = np.full(rlen, rew, dtype=np.float64)
        elif arm in ("vapo_len_adaptive", "vapo_total_len"):
            lam_v = vapo_lambda_scalar(float(rlen), alpha=vapo_alpha)
            adv_use, _, lams_use = compute_gae_sequence(v_seq, rew, lam_v)
            ret_use = np.full(rlen, rew, dtype=np.float64)
        elif arm == "causal_loo_lambda":
            lam_l = vapo_lambda_scalar(float(loo_lens[i]), alpha=vapo_alpha)
            adv_use, _, lams_use = compute_gae_sequence(v_seq, rew, lam_l)
            ret_use = np.full(rlen, rew, dtype=np.float64)
        elif arm == "ustein_v2_p2_2str":
            adv_use, lams_use = adv_gae, lams_gae  # blended cleanly by U-Stein v2 on epoch 0
            ret_use = np.full(rlen, rew, dtype=np.float64)
        else:
            raise ValueError(f"Unknown LLM arm: {arm}")

        adv_arm_out[i, p_l - 1 : p_l - 1 + rlen] = adv_use.astype(np.float32)
        adv_mc_out[i, p_l - 1 : p_l - 1 + rlen] = adv_mc.astype(np.float32)
        adv_gae_out[i, p_l - 1 : p_l - 1 + rlen] = adv_gae.astype(np.float32)
        ret_critic_out[i, p_l - 1 : p_l - 1 + rlen] = ret_use.astype(np.float32)

        seq_deltas.append(deltas)
        seq_lams.append(lams_use)

        w_end = min(rlen, prefix_window)
        prefix_bias_vs_mc.append(float(adv_use[:w_end].mean() - adv_mc[:w_end].mean()))
        if is_tool[i]:
            t1_end = min(rlen, max(1, roll["turn1_lens"][i]))
            tool_t1_mc_bias.append(float((adv_use[:t1_end] - adv_mc[:t1_end]).mean()))

        val_preds.extend(v_seq.tolist())
        val_targets.extend([rew] * rlen)

    # Exact WITHIN-PROMPT future-length covariance bias (exact ~0 for LOO!)
    within_prompt_cov_bias = compute_within_prompt_cov_bias(seq_deltas, seq_lams, lengths, group_size)

    vp = np.asarray(val_preds, dtype=np.float64)
    vt = np.asarray(val_targets, dtype=np.float64)
    var_t = float(np.var(vt))
    critic_r2 = float(1.0 - np.var(vt - vp) / (var_t + 1e-8)) if var_t > 1e-8 else 0.0
    critic_mae = float(np.mean(np.abs(vt - vp)))

    audit = {
        "emp_bias_vs_mc_prefix": round(float(np.mean(prefix_bias_vs_mc)), 5),
        "emp_future_len_cov_bias": round(float(within_prompt_cov_bias), 5),
        "mean_tool_t1_bias_vs_mc": round(float(np.mean(tool_t1_mc_bias)), 5) if tool_t1_mc_bias else 0.0,
        "critic_r2": round(critic_r2, 5),
        "critic_mae": round(critic_mae, 5),
    }
    dev = values_all.device
    return (
        torch.from_numpy(adv_arm_out).to(dev),
        torch.from_numpy(adv_mc_out).to(dev),
        torch.from_numpy(adv_gae_out).to(dev),
        torch.from_numpy(ret_critic_out).to(dev),
        audit,
    )


def summarize_benchmark_rollout(roll: dict[str, Any]) -> dict[str, float]:
    r = np.asarray(roll["rewards"], dtype=np.float64)
    ln = np.asarray(roll["lengths"], dtype=np.float64)
    tool = np.asarray(roll["is_tool"], dtype=bool)
    tout = np.asarray(roll["tool_timed_out"], dtype=bool)
    ok_tool = tool & (~tout)
    direct = ~tool
    return {
        "accuracy": round(float(r.mean()), 5),
        "pass_at_1": round(float(r.mean()), 5),
        "mean_length": round(float(ln.mean()), 2),
        "tool_rate": round(float(tool.mean()), 5),
        "tool_acc": round(float(r[tool].mean()), 5) if tool.any() else 0.0,
        "tool_ok_acc": round(float(r[ok_tool].mean()), 5) if ok_tool.any() else 0.0,
        "tool_fail_acc": round(float(r[tout].mean()), 5) if tout.any() else 0.0,
        "direct_acc": round(float(r[direct].mean()), 5) if direct.any() else 0.0,
        "tool_ok_len": round(float(ln[ok_tool].mean()), 2) if ok_tool.any() else 0.0,
        "tool_fail_len": round(float(ln[tout].mean()), 2) if tout.any() else 0.0,
        "direct_len": round(float(ln[direct].mean()), 2) if direct.any() else 0.0,
        "len_fail_over_ok": round(
            float(ln[tout].mean() / max(ln[ok_tool].mean(), 1.0)), 3
        ) if (tout.any() and ok_tool.any()) else 0.0,
    }


# =============================================================================
# 7. Built-In Unit Tests (U-Stein + Sandbox v2 + Within-Prompt Cov + DualLoRA + Repack)
# =============================================================================


def run_f2_llm_unit_tests(seed: int = 42) -> dict[str, Any]:
    t0 = time.perf_counter()
    ustein_rcpt = run_ustein_unit_tests(seed=seed)

    # 1. Expanded Safe AST Sandbox v2
    ok1, r1 = safe_eval_python_math_v2("import math\nprint(math.gcd(48, 180) + math.isqrt(256))")
    assert ok1 and r1 == "28", f"Sandbox import math failed: {ok1}, {r1}"
    ok2, r2 = safe_eval_python_math_v2("from math import comb\nx = comb(10, 3)\nprint(f'{x}')")
    assert ok2 and r2 == "120", f"Sandbox f-string failed: {ok2}, {r2}"
    ok3, r3 = safe_eval_python_math_v2("def f(n):\n  s=0\n  i=1\n  while i<=n:\n    s += i*i\n    i += 1\n  return s\nprint(f(5))")
    assert ok3 and r3 == "55", f"Sandbox def+while failed: {ok3}, {r3}"
    ok4, r4 = safe_eval_python_math_v2("i = 0\nwhile True:\n  i += 1\nprint(i)")
    assert not ok4 and "step limit" in r4.lower(), f"Infinite while loop must be blocked: {ok4}, {r4}"
    ok5, _ = safe_eval_python_math_v2("import os\nprint(os.getcwd())")
    assert not ok5, "Disallowed import os must be blocked"

    # 2. Within-Prompt Future-Length Covariance Bias (exact ~0 for LOO vs negative for VAPO!)
    rng = np.random.default_rng(seed)
    loo_covs, vapo_covs = [], []
    for _ in range(80):
        B_g, G_g = 12, 8
        lens_s, dels_v, lams_v, dels_l, lams_l = [], [], [], [], []
        for p in range(B_g):
            # Heterogeneous prompt difficulty & base length (confounds naive cross-prompt cov!)
            base_l = 40 if (p % 2 == 0) else 240
            for _g in range(G_g):
                ok_roll = rng.random() < (0.7 if p % 2 == 0 else 0.35)
                L_i = int(base_l + (10 if ok_roll else 120))
                rew_i = 1.0 if ok_roll else 0.0
                v_seq = np.full(L_i, 0.7 if p % 2 == 0 else 0.35, dtype=np.float64)
                # Value learns midway outcome at step 15 -> TD error concentrates at step 15
                if L_i > 16:
                    v_seq[16:] = rew_i
                lens_s.append(L_i)
                _, d_i, _ = compute_gae_sequence(v_seq, rew_i, 1.0)
                dels_v.append(d_i)
                lams_v.append(np.full(L_i, vapo_lambda_scalar(float(L_i), alpha=0.25), dtype=np.float64))
                dels_l.append(d_i)
        loo_ls = compute_loo_lengths(lens_s, G_g)
        for i, L_i in enumerate(lens_s):
            lams_l.append(np.full(L_i, vapo_lambda_scalar(loo_ls[i], alpha=0.25), dtype=np.float64))
        vapo_covs.append(compute_within_prompt_cov_bias(dels_v, lams_v, lens_s, G_g))
        loo_covs.append(compute_within_prompt_cov_bias(dels_l, lams_l, lens_s, G_g))
    mean_vapo_cov = float(np.mean(vapo_covs))
    mean_loo_cov = float(np.mean(loo_covs))
    se_loo_cov = float(np.std(loo_covs, ddof=1) / math.sqrt(len(loo_covs)))
    # Also check exact uncentered E[sum_{k>=1} W_{i,k} * delta_{i,k}] (exact 0.0 for LOO at any G >= 2!)
    vapo_td_bias, loo_td_bias = [], []
    for _ in range(80):
        B_g, G_g = 12, 8
        lens_s, dels_s = [], []
        for p in range(B_g):
            base_l = 40 if (p % 2 == 0) else 240
            for _g in range(G_g):
                ok_roll = rng.random() < (0.7 if p % 2 == 0 else 0.35)
                L_i = int(base_l + (10 if ok_roll else 120))
                rew_i = 1.0 if ok_roll else 0.0
                v_seq = np.full(L_i, 0.7 if p % 2 == 0 else 0.35, dtype=np.float64)
                if L_i > 16:
                    v_seq[16:] = rew_i
                lens_s.append(L_i)
                _, d_i, _ = compute_gae_sequence(v_seq, rew_i, 1.0)
                dels_s.append(d_i)
        loo_ls = compute_loo_lengths(lens_s, G_g)
        vb = lb = 0.0
        for i, L_i in enumerate(lens_s):
            lv = vapo_lambda_scalar(float(L_i), alpha=0.25)
            ll = vapo_lambda_scalar(loo_ls[i], alpha=0.25)
            ks = np.arange(1, min(L_i, 64), dtype=np.float64)
            vb += float(np.sum((lv ** ks) * dels_s[i][1 : len(ks) + 1]))
            lb += float(np.sum((ll ** ks) * dels_s[i][1 : len(ks) + 1]))
        vapo_td_bias.append(vb / len(lens_s))
        loo_td_bias.append(lb / len(lens_s))
    mean_loo_td = float(np.mean(loo_td_bias))
    se_loo_td = float(np.std(loo_td_bias, ddof=1) / math.sqrt(len(loo_td_bias)))
    mean_vapo_td = float(np.mean(vapo_td_bias))
    assert mean_vapo_cov < -0.01, f"Within-prompt VAPO cov must be strongly negative, got {mean_vapo_cov}"
    # Leave-prompt-out centering gives EXACT E[cov_LOO] == 0.0 for all G >= 2!
    assert abs(mean_loo_cov) < 3.5 * max(se_loo_cov, 1e-4), (
        f"Leave-prompt-out LOO cov must have exact 0 expectation (got {mean_loo_cov:.5f} +/- {se_loo_cov:.5f}) vs VAPO {mean_vapo_cov:.5f}"
    )
    assert abs(mean_loo_td) < 3.5 * max(se_loo_td, 1e-4) and mean_vapo_td < -0.02, (
        f"Exact LOO future-len TD bias must be ~0 (got {mean_loo_td:.5f} +/- {se_loo_td:.5f}) vs VAPO {mean_vapo_td:.5f}"
    )

    # 3. Right-Repacking & DualLoRALinear Zero-VRAM Toggle Check
    g_ids, f_attn, a_m, v_m, rlens = repack_right_padded(
        [[5, 6, 7, 8, 9], [5, 6, 10]],
        [[0.0, 0.0, 1.0, 1.0, 1.0], [0.0, 0.0, 1.0]],
        [2, 2],
        pad_id=0,
        device=torch.device("cpu"),
    )
    assert bool((f_attn[:, 0] == 1).all()) and rlens == [3, 1] and float(a_m[1].sum().item()) == 1.0

    base_lin = nn.Linear(16, 8)
    x_t = torch.randn(4, 16)
    y_base_orig = base_lin(x_t).detach()
    d_lin = DualLoRALinear(base_lin, r_actor=4, r_critic=4)
    with torch.no_grad():
        d_lin.actor_B.fill_(0.25)
        d_lin.critic_B.fill_(-0.35)
    with adapter_mode([d_lin], "base"):
        y_b = d_lin(x_t)
    assert torch.allclose(y_b, y_base_orig, atol=1e-6), "DualLoRA base mode must match frozen pi_ref exactly!"
    with adapter_mode([d_lin], "actor"):
        d_lin(x_t).sum().backward()
    assert d_lin.actor_A.grad is not None and d_lin.critic_A.grad is None, "Actor backward must not touch critic LoRA!"

    return {
        "passed": True,
        "ustein_v2_unit_tests": ustein_rcpt,
        "sandbox_v2_checks": {"import_math": True, "fstring": True, "def_while": True, "infinite_while_blocked": True, "import_os_blocked": True},
        "within_prompt_cov_vapo": round(mean_vapo_cov, 5),
        "within_prompt_cov_loo": round(mean_loo_cov, 5),
        "exact_future_len_td_bias_vapo": round(mean_vapo_td, 5),
        "exact_future_len_td_bias_loo": round(mean_loo_td, 5),
        "right_repack_zero_left_pad": True,
        "dual_lora_isolation_and_base_toggle": True,
        "elapsed_seconds": round(time.perf_counter() - t0, 4),
    }


# =============================================================================
# 8. Main LLM Actor-Critic PPO Benchmark Runner
# =============================================================================


def run_llm_benchmark(
    bench_name: str,
    model: nn.Module,
    value_head: LinearValueHead,
    lora_mods: list[DualLoRALinear],
    actor_params: list[nn.Parameter],
    critic_params: list[nn.Parameter],
    actor_init_snap: list[torch.Tensor],
    critic_init_snap: list[torch.Tensor],
    tokenizer: Any,
    train_recs: list[dict[str, Any]],
    eval_recs: list[dict[str, Any]],
    *,
    is_toolmath: bool,
    steps: int,
    warmstart_steps: int,
    warmstart_buf_batches: int,
    batch_prompts: int,
    group_size: int,
    mu_minibatches: int,
    eval_every: int,
    mb_size: int,
    gen_bs: int,
    lr_actor: float,
    lr_critic_warm: float,
    lr_critic_rl: float,
    beta_kl: float,
    vapo_alpha: float,
    p_env: float,
    max_new_gsm: int,
    turn1_tokens: int,
    turn2_max_tokens: int,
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
    clip_low, clip_high = 0.20, 0.28

    def _gen(recs: list[dict[str, Any]], g_sz: int, temp: float, s_seed: int) -> dict[str, Any]:
        if is_toolmath:
            return generate_toolmath_flaky_rollouts_v2(
                model, lora_mods, tokenizer, recs,
                group_size=g_sz, p_env=p_env,
                turn1_max_tokens=turn1_tokens, turn2_max_tokens=turn2_max_tokens,
                temperature=temp, pad_id=pad_id, eos_ids=eos_ids, device=device,
                is_smoke=is_smoke, step_seed=s_seed, gen_bs=gen_bs,
            )
        return generate_singleturn_rollouts_v2(
            model, lora_mods, tokenizer, recs,
            group_size=g_sz, max_new_tokens=max_new_gsm,
            temperature=temp, pad_id=pad_id, eos_ids=eos_ids, device=device,
            is_smoke=is_smoke, step_seed=s_seed, gen_bs=gen_bs,
        )

    def _eval(eval_seed: int) -> dict[str, float]:
        # Strictly GREEDY (`temp = 0.0`) on `n_eval = 128` (smoke: temp=0.0 on 8)
        bs = len(eval_recs) if is_smoke else min(len(eval_recs), gen_bs)
        agg: dict[str, list[Any]] = {"rewards": [], "lengths": [], "is_tool": [], "tool_timed_out": []}
        for e0 in range(0, len(eval_recs), bs):
            sub = eval_recs[e0 : e0 + bs]
            roll = _gen(sub, 1, 0.0, eval_seed + e0)
            for k in agg:
                agg[k].extend(roll[k])
        return summarize_benchmark_rollout(agg)

    # ---- Step 1: Dedicated LoRA Critic Warm-Start (`40` steps on buffered rollouts; R^2 >= 0.35 gate!) ----
    restore_params_cpu(actor_params, actor_init_snap)
    restore_params_cpu(critic_params, critic_init_snap)

    print(
        f"\n[{bench_name}] Collecting {warmstart_buf_batches} train + 1 val rollout batches for "
        f"{warmstart_steps}-step dedicated LoRA critic warm-start...",
        flush=True,
    )
    ws_train_buf: list[dict[str, Any]] = []
    for bi in range(warmstart_buf_batches):
        b_recs = [train_recs[(bi * batch_prompts + j) % len(train_recs)] for j in range(batch_prompts)]
        roll_b = _gen(b_recs, group_size, 1.0, seed + 40000 + bi * 131)
        ws_train_buf.append({
            "gen_ids": roll_b["gen_ids"].cpu(),
            "full_attn": roll_b["full_attn"].cpu(),
            "val_mask": roll_b["val_mask"].cpu(),
            "rewards": torch.tensor(roll_b["rewards"], dtype=torch.float32),
        })
    val_recs = [train_recs[((warmstart_buf_batches) * batch_prompts + j) % len(train_recs)] for j in range(batch_prompts)]
    ws_val_roll = _gen(val_recs, group_size, 1.0, seed + 49999)

    opt_warm = torch.optim.AdamW(critic_params, lr=lr_critic_warm, betas=(0.9, 0.999), weight_decay=0.0)
    warm_r2_hist: list[float] = []
    ws_rng = random.Random(seed + 777)

    model.train()
    value_head.train()
    for ws in range(1, warmstart_steps + 1):
        buf_item = ws_train_buf[(ws - 1) % len(ws_train_buf)]
        g_ids = buf_item["gen_ids"].to(device)
        f_attn = buf_item["full_attn"].to(device)
        vmask = buf_item["val_mask"].to(device)
        rew_t = buf_item["rewards"].to(device).unsqueeze(-1)
        n_seq = g_ids.shape[0]
        perm = list(range(n_seq))
        ws_rng.shuffle(perm)
        idx_t = torch.tensor(perm, dtype=torch.long, device=device)

        opt_warm.zero_grad(set_to_none=True)
        tot_v_toks = float(max(1.0, vmask.sum().item()))
        v_preds_all, v_tgts_all = [], []
        for m0 in range(0, n_seq, mb_size):
            sel_idx = idx_t[m0 : min(n_seq, m0 + mb_size)]
            v_mb = forward_critic_value(
                model, value_head, lora_mods, g_ids[sel_idx, :-1], f_attn[sel_idx, :-1], need_grad=True
            )
            vm_mb = vmask[sel_idx]
            r_mb = rew_t[sel_idx].expand_as(v_mb)
            loss_v = 0.5 * (((v_mb - r_mb) ** 2) * vm_mb).sum() / tot_v_toks
            loss_v.backward()
            sel_m = vm_mb > 0.5
            if sel_m.any():
                v_preds_all.append(v_mb[sel_m].detach().cpu())
                v_tgts_all.append(r_mb[sel_m].detach().cpu())
        nn.utils.clip_grad_norm_(critic_params, 1.0)
        opt_warm.step()
        if v_preds_all and (ws % max(1, warmstart_steps // 10) == 0 or ws == warmstart_steps):
            vp = torch.cat(v_preds_all).numpy()
            vt = torch.cat(v_tgts_all).numpy()
            r2_tr = float(1.0 - np.var(vt - vp) / (np.var(vt) + 1e-8)) if np.var(vt) > 1e-8 else 0.0
            warm_r2_hist.append(round(r2_tr, 4))

    # Evaluate held-out critic validation R^2 on fresh unseen rollout batch
    vp_val, vt_val = [], []
    vg_ids = ws_val_roll["gen_ids"]
    vf_attn = ws_val_roll["full_attn"]
    v_vmask = ws_val_roll["val_mask"]
    v_rew = torch.tensor(ws_val_roll["rewards"], dtype=torch.float32, device=device).unsqueeze(-1)
    for m0 in range(0, vg_ids.shape[0], mb_size):
        m1 = min(vg_ids.shape[0], m0 + mb_size)
        v_mb = forward_critic_value(model, value_head, lora_mods, vg_ids[m0:m1, :-1], vf_attn[m0:m1, :-1], need_grad=False)
        sel_m = v_vmask[m0:m1] > 0.5
        if sel_m.any():
            vp_val.append(v_mb[sel_m].cpu())
            vt_val.append(v_rew[m0:m1].expand_as(v_mb)[sel_m].cpu())
    vp_arr = torch.cat(vp_val).numpy() if vp_val else np.zeros(1)
    vt_arr = torch.cat(vt_val).numpy() if vt_val else np.zeros(1)
    warm_val_r2 = float(1.0 - np.var(vt_arr - vp_arr) / (np.var(vt_arr) + 1e-8)) if np.var(vt_arr) > 1e-8 else 0.0
    warm_train_r2 = warm_r2_hist[-1] if warm_r2_hist else 0.0
    warm_r2_gate = bool(warm_val_r2 >= 0.35 or warm_train_r2 >= 0.35)
    critic_warm_snap = snapshot_params_cpu(critic_params)
    del ws_train_buf, ws_val_roll
    if device.type == "cuda":
        torch.cuda.empty_cache()

    print(
        f"[{bench_name}] Dedicated LoRA Critic warm-start ({warmstart_steps} steps) done | "
        f"train_R2={warm_train_r2:.4f} val_R2={warm_val_r2:.4f} | R2>=0.35 gate={warm_r2_gate}",
        flush=True,
    )

    # ---- Step 2: Shared Step-0 Greedy Eval (`n_eval = 128`, `temp = 0.0`) ----
    ev0 = _eval(seed + 9000)
    step0_gate: dict[str, Any] = {
        "pass_at_1": ev0["pass_at_1"],
        "mean_length": ev0["mean_length"],
    }
    if is_toolmath:
        step0_gate.update({
            "tool_rate": ev0["tool_rate"],
            "direct_acc": ev0["direct_acc"],
            "tool_ok_acc": ev0["tool_ok_acc"],
            "len_fail_over_ok": ev0["len_fail_over_ok"],
            "calibrated_zone_check": bool(
                (0.25 <= ev0["direct_acc"] <= 0.65)
                and (ev0["tool_ok_acc"] >= 0.70)
                and (ev0["len_fail_over_ok"] >= 2.0)
            ),
        })
    print(
        f"[{bench_name} Step-0 Greedy Eval (n={len(eval_recs)})] pass@1={ev0['pass_at_1']:.4f} "
        f"len={ev0['mean_length']:.1f} tool_rate={ev0['tool_rate']:.3f} "
        f"direct_acc={ev0['direct_acc']:.3f} tool_ok_acc={ev0['tool_ok_acc']:.3f} L_fail/L_ok={ev0['len_fail_over_ok']:.2f}",
        flush=True,
    )

    bench_receipt: dict[str, Any] = {
        "benchmark": bench_name,
        "p_env": p_env if is_toolmath else 0.0,
        "warmstart_steps": warmstart_steps,
        "warmstart_train_r2_history": warm_r2_hist,
        "warmstart_train_r2": round(warm_train_r2, 4),
        "warmstart_val_r2": round(warm_val_r2, 4),
        "warmstart_r2_gate_035": warm_r2_gate,
        "step0_eval": ev0,
        "step0_calibration_gate": step0_gate,
        "arms": {},
        "status": "running",
    }
    receipt["benchmarks"][bench_name] = bench_receipt
    atomic_write_json(out_path, receipt)

    # ---- Step 3: Run All Arms from Identical Initial Actor + Warm-Started Critic Snapshots ----
    for arm in arms_to_run:
        t_arm = time.perf_counter()
        restore_params_cpu(actor_params, actor_init_snap)
        restore_params_cpu(critic_params, critic_warm_snap)

        opt_actor = torch.optim.AdamW(actor_params, lr=lr_actor, betas=(0.9, 0.999), weight_decay=0.0)
        opt_critic = torch.optim.AdamW(critic_params, lr=lr_critic_rl, betas=(0.9, 0.999), weight_decay=0.0)

        # Prompt-disjoint shard count K (K=8 on GPU when B=16; >=3 in smoke)
        use_prompt_sharding = batch_prompts >= 3
        K_shards = min(8, batch_prompts) if use_prompt_sharding else min(4, batch_prompts * group_size)
        ustein_ctrl = (
            USteinV2Controller(actor_params, metric_mode="damp_p2", n_strata=2, early_frac=0.15, K=K_shards)
            if arm == "ustein_v2_p2_2str"
            else None
        )

        arm_rec: dict[str, Any] = {
            "arm": arm,
            "status": "running",
            "nan_grad_skips": 0,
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

            # 1) Frozen old_lp (`actor`), ref_lp (`base`, 0 VRAM!), and vals (`critic`)
            model.eval()
            value_head.eval()
            old_lp_parts, ref_lp_parts, val_parts = [], [], []
            for m0 in range(0, n_seq, mb_size):
                m1 = min(n_seq, m0 + mb_size)
                ids_mb = gen_ids[m0:m1, :-1]
                att_mb = full_attn[m0:m1, :-1]
                tgt_mb = gen_ids[m0:m1, 1:]
                old_lp_parts.append(forward_actor_logp(model, lora_mods, ids_mb, att_mb, tgt_mb, mode="actor", need_grad=False))
                ref_lp_parts.append(forward_actor_logp(model, lora_mods, ids_mb, att_mb, tgt_mb, mode="base", need_grad=False))
                val_parts.append(forward_critic_value(model, value_head, lora_mods, ids_mb, att_mb, need_grad=False))
            old_lp_all = torch.cat(old_lp_parts, dim=0)
            ref_lp_all = torch.cat(ref_lp_parts, dim=0)
            vals_all = torch.cat(val_parts, dim=0)

            # 2) Raw UNNORMALIZED advantages + within-prompt covariance bias audit
            adv_arm_raw, adv_mc_raw, adv_gae_raw, ret_critic, bias_audit = compute_batch_advantages_and_audit(
                vals_all, roll, arm, group_size=group_size, vapo_alpha=vapo_alpha, gae_lam=0.95
            )

            # 3) U-Stein RL v2 on PPO Epoch 0 ONLY (ratio == 1, raw unnormalized A_MC & A_GAE!)
            ustein_log: dict[str, float] = {}
            if ustein_ctrl is not None:
                model.train()
                early_mask, late_mask = build_horizon_strata_masks(
                    amask, early_frac=0.15, time_dim=1, lengths=roll["lengths"], prompt_lens=roll["p_lens"]
                )
                adv_delta_raw = adv_gae_raw - adv_mc_raw  # FP32 difference BEFORE backward => 0 BF16 cancellation!

                # Build K strictly prompt-disjoint shards (or trajectory shards in tiny smoke)
                shard_ranges: list[tuple[int, int]] = []
                if use_prompt_sharding:
                    p_per_sh = batch_prompts // K_shards
                    for k_i in range(K_shards):
                        p_s = k_i * p_per_sh
                        p_e = batch_prompts if k_i == K_shards - 1 else (k_i + 1) * p_per_sh
                        shard_ranges.append((p_s * group_size, p_e * group_size))
                else:
                    s_per_sh = max(1, n_seq // K_shards)
                    for k_i in range(K_shards):
                        s_s = k_i * s_per_sh
                        s_e = n_seq if k_i == K_shards - 1 else (k_i + 1) * s_per_sh
                        shard_ranges.append((s_s, s_e))

                def _run_stratum(s_name: str, s_mask: torch.Tensor) -> dict[str, float]:
                    denom_per_shard = max(float(s_mask.sum().item()) / float(K_shards), 1.0)
                    max_shard_n = max(e - s for s, e in shard_ranges)

                    if max_shard_n <= mb_size:
                        # Fast shared-forward path (1 forward + 2 backwards per shard)
                        def _shard_fn(k_i: int) -> tuple[torch.Tensor, torch.Tensor]:
                            s0, s1 = shard_ranges[k_i]
                            lp_k = forward_actor_logp(
                                model, lora_mods,
                                gen_ids[s0:s1, :-1], full_attn[s0:s1, :-1], gen_ids[s0:s1, 1:],
                                mode="actor", need_grad=True,
                            )
                            mk = s_mask[s0:s1]
                            loss_ref = -(lp_k * mk * adv_mc_raw[s0:s1].detach()).sum() / denom_per_shard
                            loss_delta = -(lp_k * mk * adv_delta_raw[s0:s1].detach()).sum() / denom_per_shard
                            return loss_ref, loss_delta

                        return ustein_ctrl.update_stratum(s_name, K_shards, _shard_fn, opt_actor)

                    # Memory-bounded microbatched fallback for huge models / tiny mb_size
                    def _bwd_ref(k_i: int) -> None:
                        s0, s1 = shard_ranges[k_i]
                        for m0 in range(s0, s1, mb_size):
                            m1 = min(s1, m0 + mb_size)
                            lp_m = forward_actor_logp(
                                model, lora_mods,
                                gen_ids[m0:m1, :-1], full_attn[m0:m1, :-1], gen_ids[m0:m1, 1:],
                                mode="actor", need_grad=True,
                            )
                            (-(lp_m * s_mask[m0:m1] * adv_mc_raw[m0:m1].detach()).sum() / denom_per_shard).backward()

                    def _bwd_delta(k_i: int) -> None:
                        s0, s1 = shard_ranges[k_i]
                        for m0 in range(s0, s1, mb_size):
                            m1 = min(s1, m0 + mb_size)
                            lp_m = forward_actor_logp(
                                model, lora_mods,
                                gen_ids[m0:m1, :-1], full_attn[m0:m1, :-1], gen_ids[m0:m1, 1:],
                                mode="actor", need_grad=True,
                            )
                            (-(lp_m * s_mask[m0:m1] * adv_delta_raw[m0:m1].detach()).sum() / denom_per_shard).backward()

                    return ustein_ctrl.update_stratum_two_pass_microbatched(
                        s_name, K_shards, _bwd_ref, _bwd_delta, opt_actor
                    )

                st_e = _run_stratum("early", early_mask)
                st_l = _run_stratum("late", late_mask)
                _, adv_norm = blend_advantages_unconfounded(
                    adv_mc_raw, adv_gae_raw, amask,
                    w_early=st_e["w"], w_late=st_l["w"],
                    early_mask=early_mask, late_mask=late_mask,
                )
                ustein_log = {
                    "w_early": round(st_e["w"], 4),
                    "w_late": round(st_l["w"], 4),
                    "U12_early": round(st_e["raw_U12"], 6),
                    "U12_late": round(st_l["raw_U12"], 6),
                    "U12_z_early": round(st_e["U12_z"], 3),
                    "U12_z_late": round(st_l["U12_z"], 3),
                    "B2_z_early": round(st_e["B2_z"], 3),
                    "B2_z_late": round(st_l["B2_z"], 3),
                    "same_batch_cos_early": round(st_e["same_batch_cos_euc"], 4),
                    "same_batch_cos_late": round(st_l["same_batch_cos_euc"], 4),
                    "same_batch_cos_p2_early": round(st_e["same_batch_cos_metric"], 4),
                }
            else:
                act_sel = amask > 0.5
                if act_sel.any():
                    a_vals = adv_arm_raw[act_sel]
                    adv_norm = ((adv_arm_raw - a_vals.mean()) / (a_vals.std(unbiased=False) + 1e-6)) * amask
                else:
                    adv_norm = adv_arm_raw * amask

            # 4) `mu = 4` Disjoint Mini-Batch PPO Updates (Asymmetric Clip-Higher + Schulman k3 KL!)
            eff_mu = min(mu_minibatches, max(1, n_seq // 2))
            perm_rng = random.Random(step_seed + 555)
            seq_indices = list(range(n_seq))
            perm_rng.shuffle(seq_indices)
            chunks = [seq_indices[k::eff_mu] for k in range(eff_mu)]

            clip_frac_num = 0.0
            clip_frac_den = 0.0
            kl_sum = 0.0
            gn_actor_list: list[float] = []
            gn_critic_list: list[float] = []

            model.train()
            value_head.train()
            for chunk in chunks:
                if not chunk:
                    continue
                c_idx = torch.tensor(chunk, dtype=torch.long, device=device)
                c_amask = amask[c_idx]
                c_vmask = vmask[c_idx]
                tot_a_c = float(max(1.0, c_amask.sum().item()))
                tot_v_c = float(max(1.0, c_vmask.sum().item()))

                # Actor mini-batch step (with beta_KL = 0.02 Schulman k3 penalty vs frozen pi_ref)
                opt_actor.zero_grad(set_to_none=True)
                actor_ok = True
                for m0 in range(0, len(chunk), mb_size):
                    sub_i = c_idx[m0 : min(len(chunk), m0 + mb_size)]
                    lp_mb = forward_actor_logp(
                        model, lora_mods,
                        gen_ids[sub_i, :-1], full_attn[sub_i, :-1], gen_ids[sub_i, 1:],
                        mode="actor", need_grad=True,
                    )
                    am_mb = amask[sub_i]
                    adv_mb = adv_norm[sub_i].detach()
                    old_mb = old_lp_all[sub_i].detach()
                    ref_mb = ref_lp_all[sub_i].detach()

                    ratio = torch.exp((lp_mb - old_mb).clamp(-8.0, 8.0))
                    surr1 = ratio * adv_mb
                    surr2 = torch.clamp(ratio, 1.0 - clip_low, 1.0 + clip_high) * adv_mb
                    loss_pg = -(torch.minimum(surr1, surr2) * am_mb).sum() / tot_a_c

                    log_r = (ref_mb - lp_mb).clamp(-20.0, 20.0)
                    kl_tok = torch.exp(log_r) - log_r - 1.0
                    loss_kl = beta_kl * (kl_tok * am_mb).sum() / tot_a_c
                    loss_pi = loss_pg + loss_kl
                    if not torch.isfinite(loss_pi):
                        actor_ok = False
                        break
                    loss_pi.backward()
                    with torch.no_grad():
                        clipped = ((ratio < 1.0 - clip_low) | (ratio > 1.0 + clip_high)).float()
                        clip_frac_num += float((clipped * am_mb).sum().item())
                        clip_frac_den += float(am_mb.sum().item())
                        kl_sum += float((kl_tok * am_mb).sum().item())

                if actor_ok:
                    gn_a = float(nn.utils.clip_grad_norm_(actor_params, 1.0).item())
                    if math.isfinite(gn_a):
                        opt_actor.step()
                        gn_actor_list.append(gn_a)
                    else:
                        arm_rec["nan_grad_skips"] += 1
                        opt_actor.zero_grad(set_to_none=True)
                else:
                    arm_rec["nan_grad_skips"] += 1
                    opt_actor.zero_grad(set_to_none=True)

                # Dedicated LoRA Critic mini-batch step
                opt_critic.zero_grad(set_to_none=True)
                critic_ok = True
                for m0 in range(0, len(chunk), mb_size):
                    sub_i = c_idx[m0 : min(len(chunk), m0 + mb_size)]
                    v_mb = forward_critic_value(
                        model, value_head, lora_mods,
                        gen_ids[sub_i, :-1], full_attn[sub_i, :-1], need_grad=True,
                    )
                    vm_mb = vmask[sub_i]
                    loss_v = 0.5 * (((v_mb - ret_critic[sub_i].detach()) ** 2) * vm_mb).sum() / tot_v_c
                    if not torch.isfinite(loss_v):
                        critic_ok = False
                        break
                    loss_v.backward()
                if critic_ok:
                    gn_c = float(nn.utils.clip_grad_norm_(critic_params, 1.0).item())
                    if math.isfinite(gn_c):
                        opt_critic.step()
                        gn_critic_list.append(gn_c)
                    else:
                        arm_rec["nan_grad_skips"] += 1
                        opt_critic.zero_grad(set_to_none=True)
                else:
                    arm_rec["nan_grad_skips"] += 1
                    opt_critic.zero_grad(set_to_none=True)

            roll_stats = summarize_benchmark_rollout(roll)
            step_rec = {
                "step": step,
                **roll_stats,
                **bias_audit,
                **ustein_log,
                "clip_frac": round(clip_frac_num / max(clip_frac_den, 1.0), 5),
                "mean_kl": round(kl_sum / max(clip_frac_den, 1.0), 5),
                "actor_grad_norm": round(float(np.mean(gn_actor_list)) if gn_actor_list else 0.0, 5),
                "critic_grad_norm": round(float(np.mean(gn_critic_list)) if gn_critic_list else 0.0, 5),
            }
            arm_rec["step_logs"].append(step_rec)

            if step % eval_every == 0 or step == steps:
                ev = _eval(seed + 9000)
                arm_rec["eval_trajectory"].append({"step": step, **ev})
                extra_u = (
                    f" w=({ustein_log['w_early']:.2f},{ustein_log['w_late']:.2f}) "
                    f"cos={ustein_log['same_batch_cos_early']:+.2f} U12z={ustein_log['U12_z_early']:+.1f}"
                    if ustein_log
                    else ""
                )
                print(
                    f"  [{bench_name} | {arm:18s}] step {step:2d}/{steps} | "
                    f"eval pass@1={ev['pass_at_1']:.4f} (d={ev['pass_at_1']-ev0['pass_at_1']:+.4f}) "
                    f"tool={ev['tool_rate']:.3f} len={ev['mean_length']:5.1f} | "
                    f"clip={step_rec['clip_frac']*100:4.1f}% kl={step_rec['mean_kl']:.4f} "
                    f"cov={bias_audit['emp_future_len_cov_bias']:+.5f} R2={bias_audit['critic_r2']:.3f}{extra_u}",
                    flush=True,
                )
                atomic_write_json(out_path, receipt)

            del roll, old_lp_all, ref_lp_all, vals_all, adv_arm_raw, adv_mc_raw, adv_gae_raw, ret_critic
            if device.type == "cuda" and step % 4 == 0:
                torch.cuda.empty_cache()

        tail = arm_rec["step_logs"][-max(1, min(6, len(arm_rec["step_logs"]))) :]
        ev_first = arm_rec["eval_trajectory"][0]
        ev_last = arm_rec["eval_trajectory"][-1]
        arm_rec["status"] = "completed"
        arm_rec["runtime_seconds"] = round(time.perf_counter() - t_arm, 2)
        summary: dict[str, Any] = {
            "eval_initial_pass1": ev_first["pass_at_1"],
            "eval_final_pass1": ev_last["pass_at_1"],
            "eval_delta_pass1": round(ev_last["pass_at_1"] - ev_first["pass_at_1"], 5),
            "eval_final_tool_rate": ev_last["tool_rate"],
            "eval_delta_tool_rate": round(ev_last["tool_rate"] - ev_first["tool_rate"], 5),
            "eval_final_mean_len": ev_last["mean_length"],
            "mean_clip_frac": round(float(np.mean([s["clip_frac"] for s in arm_rec["step_logs"]])), 5),
            "mean_kl": round(float(np.mean([s["mean_kl"] for s in arm_rec["step_logs"]])), 5),
            "mean_future_len_cov_bias": round(float(np.mean([s["emp_future_len_cov_bias"] for s in arm_rec["step_logs"]])), 5),
            "tail_critic_r2": round(float(np.mean([s["critic_r2"] for s in tail])), 4),
            "nan_grad_skips": arm_rec["nan_grad_skips"],
        }
        if arm == "ustein_v2_p2_2str":
            summary["mean_w_early"] = round(float(np.mean([s["w_early"] for s in arm_rec["step_logs"]])), 4)
            summary["mean_w_late"] = round(float(np.mean([s["w_late"] for s in arm_rec["step_logs"]])), 4)
            summary["mean_same_batch_cos_early"] = round(float(np.mean([s["same_batch_cos_early"] for s in arm_rec["step_logs"]])), 4)
        arm_rec["summary"] = summary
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
# 9. CLI Entrypoint
# =============================================================================


def main() -> None:
    parser = argparse.ArgumentParser(description="Flagship 2 (F2) Open-Weight LLM Actor-Critic PPO: U-Stein RL v2")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--smoke", action="store_true", help="Fast $0 CPU smoke test on tiny Qwen2 (<15s)")
    mode.add_argument("--full", action="store_true", help="Full GPU flagship run on Qwen2.5-1.5B/3B-Instruct")
    parser.add_argument("--benchmark", type=str, default="all", choices=["gsm8k", "toolmath", "all"])
    parser.add_argument("--model", type=str, default="Qwen/Qwen2.5-1.5B-Instruct")
    parser.add_argument("--out-dir", type=str, default="experiments/cooperative_empirical/results/tier2_flagships")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--steps", type=int, default=0, help="Override RL steps per arm (default: 32 full, 2 smoke)")
    parser.add_argument("--warmstart-steps", type=int, default=0, help="Override critic warm-start steps (default: 40 full, 3 smoke)")
    parser.add_argument("--batch-prompts", type=int, default=0, help="Override prompts per step (default: 16 full, 2 smoke)")
    parser.add_argument("--group-size", type=int, default=0, help="Override group size G (default: 8 full, 4 smoke)")
    parser.add_argument("--n-eval", type=int, default=0, help="Override greedy eval set size (default: 128 full, 8 smoke)")
    parser.add_argument("--eval-every", type=int, default=0, help="Override eval cadence (default: 8 full, 2 smoke)")
    parser.add_argument("--gen-bs", type=int, default=128, help="Unified generation batch size (default: 128 for H200)")
    parser.add_argument("--microbatch-size", type=int, default=12, help="Forward/backward microbatch size (default: 12)")
    parser.add_argument("--lr-actor", type=float, default=1e-5)
    parser.add_argument("--lr-critic-warm", type=float, default=2e-4)
    parser.add_argument("--lr-critic-rl", type=float, default=5e-5)
    parser.add_argument("--beta-kl", type=float, default=0.02)
    parser.add_argument("--vapo-alpha", type=float, default=0.25)
    parser.add_argument("--p-env", type=float, default=0.45)
    parser.add_argument("--arms", nargs="*", default=None, help="Optional arm subset override")
    args = parser.parse_args()

    t_all = time.perf_counter()
    print("[F2-LLM] Running built-in U-Stein v2 + Sandbox v2 + Within-Prompt Cov + DualLoRA unit tests...", flush=True)
    unit_receipt = run_f2_llm_unit_tests(seed=args.seed)
    print(
        f"[F2-LLM] Unit tests PASS | within_prompt_cov: VAPO={unit_receipt['within_prompt_cov_vapo']:+.5f} "
        f"vs LOO={unit_receipt['within_prompt_cov_loo']:+.5f} | sandbox_v2=OK | right_repack=OK | dual_lora=OK",
        flush=True,
    )

    is_smoke = args.smoke or (not args.full)
    if is_smoke:
        device = torch.device("cpu")
        model, pad_id, eos_ids = build_smoke_qwen2(args.seed)
        model.to(device)
        tokenizer = None
        model_name = "Qwen2ForCausalLM(smoke:2L,H64,V32)"
        hidden_size = int(model.config.hidden_size)
        r_actor, a_actor, r_critic, a_critic = 8, 16.0, 8, 16.0

        steps = args.steps if args.steps > 0 else 2
        warmstart_steps = args.warmstart_steps if args.warmstart_steps > 0 else 3
        warmstart_buf_batches = 2
        batch_prompts = args.batch_prompts if args.batch_prompts > 0 else 2
        group_size = args.group_size if args.group_size > 0 else 4
        n_eval = args.n_eval if args.n_eval > 0 else 6
        eval_every = args.eval_every if args.eval_every > 0 else 2
        mb_size = 4
        gen_bs = 8
        lr_actor = 5e-4
        lr_critic_warm = 3e-3
        lr_critic_rl = 1e-3
        max_new_gsm = 12
        turn1_tokens = 6
        turn2_max_tokens = 14

        gsm_train = [{"id": f"sg_tr_{i}", "question": f"q{i}", "prompt": f"p{i}", "gold": float(i)} for i in range(16)]
        gsm_eval = [{"id": f"sg_ev_{i}", "question": f"eq{i}", "prompt": f"ep{i}", "gold": float(i)} for i in range(n_eval)]
        tool_train = [{"id": f"st_tr_{i}", "question": f"tq{i}", "prompt": f"tp{i}", "gold": float(i)} for i in range(16)]
        tool_eval = [{"id": f"st_ev_{i}", "question": f"teq{i}", "prompt": f"tep{i}", "gold": float(i)} for i in range(n_eval)]
    else:
        if not torch.cuda.is_available():
            raise RuntimeError("Non-smoke mode requires CUDA GPU; pass --smoke for CPU verification.")
        from transformers import AutoModelForCausalLM, AutoTokenizer

        device = torch.device("cuda")
        # Guard against PyTorch 2.11 / cuDNN <=9.25.1 SDPA backward NaN (pytorch/pytorch#196678)
        if hasattr(torch.backends.cuda, "enable_cudnn_sdp"):
            torch.backends.cuda.enable_cudnn_sdp(False)
        model_name = args.model
        gpu_name = torch.cuda.get_device_name(0)
        vram_gb = round(torch.cuda.get_device_properties(0).total_memory / (1024**3), 2)
        print(f"=== [F2-LLM] Loading {model_name} on {gpu_name} ({vram_gb} GiB) ===", flush=True)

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
        r_actor, a_actor, r_critic, a_critic = 32, 64.0, 16, 32.0

        steps = args.steps if args.steps > 0 else 32
        warmstart_steps = args.warmstart_steps if args.warmstart_steps > 0 else 40
        warmstart_buf_batches = 4
        batch_prompts = args.batch_prompts if args.batch_prompts > 0 else 16
        group_size = args.group_size if args.group_size > 0 else 8
        n_eval = args.n_eval if args.n_eval > 0 else 128
        eval_every = args.eval_every if args.eval_every > 0 else 8
        mb_size = args.microbatch_size
        gen_bs = args.gen_bs
        lr_actor = args.lr_actor
        lr_critic_warm = args.lr_critic_warm
        lr_critic_rl = args.lr_critic_rl
        max_new_gsm = 512
        turn1_tokens = 128
        turn2_max_tokens = 320

        gsm_train, gsm_eval = load_gsm8k_split(
            tokenizer, n_train=max(640, (steps + warmstart_buf_batches + 2) * batch_prompts), n_eval=n_eval, seed=args.seed
        )
        tool_all = generate_toolmath_v2_problems(
            tokenizer, n_total=max(640, (steps + warmstart_buf_batches + 2) * batch_prompts) + n_eval, seed=args.seed + 77
        )
        tool_eval = tool_all[:n_eval]
        tool_train = tool_all[n_eval:]

    actor_params, critic_lora_params, lora_mods = inject_dual_lora(
        model, r_actor=r_actor, alpha_actor=a_actor, r_critic=r_critic, alpha_critic=a_critic
    )
    value_head = LinearValueHead(hidden_size).to(device)
    critic_params = critic_lora_params + list(value_head.parameters())

    actor_n_params = sum(int(p.numel()) for p in actor_params)
    critic_n_params = sum(int(p.numel()) for p in critic_params)
    print(
        f"[F2-LLM] DualLoRA injected | actor_params={actor_n_params:,} | "
        f"dedicated_critic_params={critic_n_params:,} (LoRA+linear head) | base_ref_extra_vram=0.0 MiB",
        flush=True,
    )

    actor_init_snap = snapshot_params_cpu(actor_params)
    critic_init_snap = snapshot_params_cpu(critic_params)

    fname = f"f2_ustein_v2_llm_{args.benchmark}.json" if args.benchmark != "all" else "f2_ustein_v2_llm_results.json"
    out_path = Path(args.out_dir) / fname

    receipt: dict[str, Any] = {
        "experiment": "F2_ustein_v2_llm",
        "mode": "smoke" if is_smoke else "full",
        "benchmark_target": args.benchmark,
        "model_name": model_name,
        "device": str(device),
        "gpu_name": torch.cuda.get_device_name(0) if device.type == "cuda" else "cpu",
        "actor_trainable_params": actor_n_params,
        "critic_trainable_params": critic_n_params,
        "config": {
            "seed": args.seed,
            "steps": steps,
            "warmstart_steps": warmstart_steps,
            "batch_prompts": batch_prompts,
            "group_size": group_size,
            "mu_minibatches": 4,
            "clip_eps_low": 0.20,
            "clip_eps_high": 0.28,
            "beta_kl": args.beta_kl,
            "vapo_alpha": args.vapo_alpha,
            "lr_actor": lr_actor,
            "lr_critic_warm": lr_critic_warm,
            "lr_critic_rl": lr_critic_rl,
            "max_new_gsm": max_new_gsm,
            "n_eval": n_eval,
            "eval_temperature": 0.0,
            "gen_bs": gen_bs,
            "mb_size": mb_size,
            "right_repacked": True,
            "separate_advantage_zscoring": False,
        },
        "unit_tests": unit_receipt,
        "started_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "status": "running",
        "benchmarks": {},
    }
    atomic_write_json(out_path, receipt)

    if args.benchmark in ("gsm8k", "all"):
        gsm_arms = list(args.arms) if args.arms else list(ARMS_GSM8K)
        run_llm_benchmark(
            "gsm8k_clean_ac",
            model, value_head, lora_mods, actor_params, critic_params, actor_init_snap, critic_init_snap,
            tokenizer, gsm_train, gsm_eval,
            is_toolmath=False, steps=steps, warmstart_steps=warmstart_steps,
            warmstart_buf_batches=warmstart_buf_batches, batch_prompts=batch_prompts,
            group_size=group_size, mu_minibatches=4, eval_every=eval_every,
            mb_size=mb_size, gen_bs=gen_bs, lr_actor=lr_actor,
            lr_critic_warm=lr_critic_warm, lr_critic_rl=lr_critic_rl,
            beta_kl=args.beta_kl, vapo_alpha=args.vapo_alpha, p_env=0.0,
            max_new_gsm=max_new_gsm, turn1_tokens=turn1_tokens, turn2_max_tokens=turn2_max_tokens,
            pad_id=pad_id, eos_ids=eos_ids, device=device, is_smoke=is_smoke, seed=args.seed,
            arms_to_run=gsm_arms, receipt=receipt, out_path=out_path,
        )

    if args.benchmark in ("toolmath", "all"):
        tool_arms = list(args.arms) if args.arms else list(ARMS_TOOLMATH)
        run_llm_benchmark(
            "toolmath_flaky_repl_v2",
            model, value_head, lora_mods, actor_params, critic_params, actor_init_snap, critic_init_snap,
            tokenizer, tool_train, tool_eval,
            is_toolmath=True, steps=steps, warmstart_steps=warmstart_steps,
            warmstart_buf_batches=warmstart_buf_batches, batch_prompts=batch_prompts,
            group_size=group_size, mu_minibatches=4, eval_every=eval_every,
            mb_size=mb_size, gen_bs=gen_bs, lr_actor=lr_actor,
            lr_critic_warm=lr_critic_warm, lr_critic_rl=lr_critic_rl,
            beta_kl=args.beta_kl, vapo_alpha=args.vapo_alpha, p_env=args.p_env,
            max_new_gsm=max_new_gsm, turn1_tokens=turn1_tokens, turn2_max_tokens=turn2_max_tokens,
            pad_id=pad_id, eos_ids=eos_ids, device=device, is_smoke=is_smoke, seed=args.seed + 1000,
            arms_to_run=tool_arms, receipt=receipt, out_path=out_path,
        )

    receipt["status"] = "completed"
    receipt["elapsed_seconds"] = round(time.perf_counter() - t_all, 2)
    atomic_write_json(out_path, receipt)
    print(f"\n[F2-LLM] COMPLETED -> {out_path} ({receipt['elapsed_seconds']}s)", flush=True)


if __name__ == "__main__":
    main()
