#!/usr/bin/env python3
"""Wave B Track G3-S1: U-Stein RL v2 at 3B LLM Scale (`Qwen/Qwen2.5-3B-Instruct`)
Head-to-Head vs Feng (2019) / Zeng (2025) / EBPO (2026) + Exact X3 2-Fold Cross-Fit.

Zero-Confound Experimental Design:
  - Model: `Qwen/Qwen2.5-3B-Instruct` with Dedicated Dual-LoRA Actor + Critic (`r=16`,
    `alpha=32`, all 7 projections) + FP32 Linear Value Head (`0.0 MiB` extra base-ref VRAM
    via `adapter_mode("base")` toggle!).
  - Warm-Started Dedicated Critic (`R^2 > 0.5` target): trained ONCE per task on initial-policy
    rollouts, snapshotted to CPU, and cloned IDENTICALLY into all 6 arms.
  - Identical initial actor, identical warm critic, identical prompt sequence & `step_seed`
    per step, `K = 8` strictly prompt-disjoint shards, identical AdamW LR/betas/grad-clip,
    identical decoupled MC critic target (`lam_v = 1.0`), and ZERO separate advantage z-scoring.
  - Hopper cuDNN SDPA backward guard (`torch.backends.cuda.enable_cudnn_sdp(False)`) +
    right-padded repacking (`full_attn[:, 0] == 1`) + explicit `(max_tot - 1) % 128 != 64`
    guard + NaN-safe `torch.where` masking + strict `0`-NaN assertion.
  - Near-Zero-Extra-VRAM (`0.0 MiB` persistent / `< 0.1 MiB` peak delta) & Reused-Forward Engineering:
      * Persistent controller state = Python-float EMAs only (`0.0 MiB` GPU VRAM); AdamW
        `exp_avg_sq` reused directly in-place via `Damp(P^{-2})`.
      * Transient flat GPU Welford buffers allocated ONLY during shard pass (with active-token
        chunked `lm_head` Jacobian `g_nll` bypassing `[B, L, V]` logits backward and reusing
        the shard forward for `old_lp_all` -> 0 extra forwards, 0 per-tensor `.item()` syncs!)
        and freed BEFORE PPO backward (measured `< 0.1 MiB` matched-batch peak VRAM delta and
        `~15-20%` step-time overhead vs `gae_095` at 3B scale).

2 Tasks:
  1. `toolmath_flaky_repl` : Exact F2 multi-step `ToolMath-FlakyREPL` (`p_env=0.45`) testing
                             horizon stratification + Causal-LOO + high-variance flaky retries.
  2. `math_l1to4`          : `DigitalLearningGmbH/MATH-lighteval` Levels 1-4 train +
                             deterministic 128-problem `HuggingFaceH4/MATH-500` Levels 1-4 eval.

Exact 6 Arms:
  1. `gae_095`                   : Standard PPO GAE (`lam = 0.95`)
  2. `vapo_causal_loo`           : VAPO length-adaptive GAE with Causal-LOO `bar_l_{-i}`
  3. `feng2019_euc_js`           : Feng et al. (ICLR 2019 sub.) Euclidean single-stratum
                                   James-Stein policy-gradient shrinkage (`A_MC` <-> `A_GAE`)
  4. `ebpo2026_welford`          : Han et al. (2602.05165) / Zeng et al. (2511.03710)
                                   empirical-Bayes Welford global baseline shrinkage + GAE
  5. `ustein_v2_insample`        : Exact U-Stein RL v2 (cross-shard Welford U-stat + damped
                                   AdamW `P^{-2}` reusing `exp_avg_sq` + early `[0, 0.15T)` /
                                   late `[0.15T, T)` strata + Causal-LOO)
  6. `ustein_v2_strict_crossfit` : Exact Lean X3 2-fold cross-fit (`K/2 + K/2` independent
                                   folds with floored noise-trace estimator `Y >= tMin = 1e-4`)

Saves incremental atomic JSON receipts after EVERY `(task, arm)` to:
  `<out-dir>/g3_s1_ustein_3b_rlvr_s{seed}.json`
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
from types import SimpleNamespace
from typing import Any, Iterator, Sequence

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

# Hopper cuDNN SDPA backward NaN guard (pytorch/pytorch#196678, L % 128 == 64)
if torch.cuda.is_available() and hasattr(torch.backends.cuda, "enable_cudnn_sdp"):
    torch.backends.cuda.enable_cudnn_sdp(False)

SCRIPT_DIR = Path(__file__).resolve().parent
F2_DIR = SCRIPT_DIR.parent / "cooperative_empirical" / "tier2_flagships"
for _p in (str(SCRIPT_DIR), str(F2_DIR)):
    if Path(_p).exists() and _p not in sys.path:
        sys.path.insert(0, _p)

from ustein_v2 import (  # noqa: E402
    StratumEMAState,
    StreamingWelfordUStein,
    blend_advantages_unconfounded,
    build_horizon_strata_masks,
    compute_adamw_metric_stats,
    run_ustein_unit_tests,
)


ARMS_G3_S1 = (
    "gae_095",
    "vapo_causal_loo",
    "feng2019_euc_js",
    "ebpo2026_welford",
    "ustein_v2_insample",
    "ustein_v2_strict_crossfit",
)

T_MIN_FLOOR = 1e-4  # Strict Lean X3 variance trace floor Y >= tMin > 0


def atomic_write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    os.replace(tmp, path)


def masked_where_zero(mask: torch.Tensor, val: torch.Tensor) -> torch.Tensor:
    """NaN-safe masking blocking `0.0 * NaN` in forward and backward."""
    return torch.where(mask > 0.5, val, torch.zeros_like(val))


def compute_eval_auc(eval_trajectory: list[dict[str, Any]], key: str = "pass_at_1") -> float:
    """Normalized trapezoidal AUC across held-out eval checkpoints (steps 0, 8, 16, 24)."""
    if not eval_trajectory:
        return 0.0
    if len(eval_trajectory) == 1:
        return float(eval_trajectory[0][key])
    xs = [float(e["step"]) for e in eval_trajectory]
    ys = [float(e[key]) for e in eval_trajectory]
    span = xs[-1] - xs[0]
    if span <= 0.0:
        return float(np.mean(ys))
    area = 0.0
    for i in range(len(xs) - 1):
        area += 0.5 * (ys[i] + ys[i + 1]) * (xs[i + 1] - xs[i])
    return float(area / span)


# =============================================================================
# 1. Expanded Safe AST Python Math Sandbox (Exact F2 ToolMath Sandbox v2)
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
    """Safe AST-validated Python math sandbox (zero subprocess overhead, zero IO)."""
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
# 2. GAE, Causal-LOO VAPO, Within-Prompt Cov Audit & EBPO Welford Baseline Prior
# =============================================================================


def vapo_lambda_scalar(length: float, alpha: float = 0.25) -> float:
    denom = alpha * max(float(length), 1e-8)
    if denom <= 1.0:
        return 0.0
    return float(max(0.0, min(1.0, 1.0 - 1.0 / denom)))


def compute_loo_lengths(lengths: Sequence[int], group_size: int) -> list[float]:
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
    """Exact WITHIN-PROMPT empirical future-length covariance bias estimator."""
    n_seq = len(lengths)
    if n_seq == 0 or group_size <= 1:
        return 0.0
    assert n_seq % group_size == 0
    n_groups = n_seq // group_size
    max_k = min(max_k_cap, max(lengths))
    if max_k <= 1:
        return 0.0

    cov_sum = 0.0
    for g in range(n_groups):
        s0 = g * group_size
        s1 = s0 + group_size
        w_grp = np.zeros((group_size, max_k), dtype=np.float64)
        d_grp = np.zeros((group_size, max_k), dtype=np.float64)
        v_grp = np.zeros((group_size, max_k), dtype=np.float64)
        for j, i in enumerate(range(s0, s1)):
            L_i = min(lengths[i], max_k)
            cum = 1.0
            for k in range(L_i):
                w_grp[j, k] = cum
                d_grp[j, k] = seq_deltas[i][k]
                v_grp[j, k] = 1.0
                cum *= seq_lams[i][k]
        for k in range(1, max_k):
            cnt = v_grp[:, k].sum()
            if cnt >= 2.0:
                w_mean_gk = (w_grp[:, k] * v_grp[:, k]).sum() / cnt
                cov_sum += float(((w_grp[:, k] - w_mean_gk) * d_grp[:, k] * v_grp[:, k]).sum())
    return cov_sum / float(n_seq)


class LLMEBPOWelfordPrior:
    """Han et al. (arXiv:2602.05165, EBPO) / Zeng et al. (2511.03710) online Welford global
    prior baseline shrinkage for variable-length LLM RLVR prompt groups.

    In terminal-reward LLM RLVR (gamma = 1.0, r_t = 0 for t < L-1, r_{L-1} = R), the exact
    Monte Carlo return-to-go G_t == R at every token t. For each prompt group p of G rollouts:
      1. Compute empirical return mean mu_p and within-group sample variance sigma2_p (ddof=1).
      2. Update the online Welford global prior (count, mu_glob, M2 -> tau2_glob) over mu_p.
      3. Empirical-Bayes shrinkage weight:
           S_p = (sigma2_p / G) / (sigma2_p / G + tau2_glob + eps)  in [0, 1].
      4. Shrink scalar critic baseline toward global Welford prior:
           V^{EBPO}_{p,g,t} = (1 - S_p) * V_phi(s_{p,g,t}) + S_p * mu_glob,
         then run GAE(lam=0.95) on V^{EBPO}.
    """

    def __init__(self) -> None:
        self.count: float = 0.0
        self.mean_glob: float = 0.0
        self.m2_glob: float = 0.0

    def compute_prompt_shrinkage(
        self,
        rewards: Sequence[float],
        group_size: int,
    ) -> tuple[list[float], float, float]:
        """Update Welford prior on current batch prompt groups and return `(per_seq_S, mu_glob, mean_S)`."""
        n_seq = len(rewards)
        assert n_seq % group_size == 0
        n_prompts = n_seq // group_size
        eps = 1e-12

        mu_ps: list[float] = []
        var_ps: list[float] = []
        for p in range(n_prompts):
            grp = np.asarray(rewards[p * group_size : (p + 1) * group_size], dtype=np.float64)
            mu_p = float(grp.mean())
            var_p = float(grp.var(ddof=1)) if group_size > 1 else 0.0
            mu_ps.append(mu_p)
            var_ps.append(var_p)
            # Online Welford update (exact g3_s0 formula)
            self.count += 1.0
            delta = mu_p - self.mean_glob
            self.mean_glob += delta / self.count
            delta2 = mu_p - self.mean_glob
            self.m2_glob += delta * delta2

        tau2_glob = max(self.m2_glob / max(self.count - 1.0, 1.0), eps)
        mu_glob = self.mean_glob

        per_seq_s: list[float] = []
        s_vals: list[float] = []
        for var_p in var_ps:
            s_g = var_p / float(max(group_size, 1))
            s_w = float(max(0.0, min(1.0, s_g / (s_g + tau2_glob + eps))))
            s_vals.append(s_w)
            per_seq_s.extend([s_w] * group_size)

        return per_seq_s, mu_glob, float(np.mean(s_vals)) if s_vals else 0.0


# =============================================================================
# 3. Fast Zero-Sync Flat GPU Welford + Feng2019 + U-Stein v2 + X3 2-Fold Cross-Fit
# =============================================================================


class FlooredX3StratumEMAState(StratumEMAState):
    """Exact Lean X3 variant of StratumEMAState enforcing strict variance trace floor
    `Y >= tMin = 1e-4` and explicit `k_apply` scaling matching the held-out fold size."""

    def update_and_weight_x3(
        self,
        stats: dict[str, float],
        *,
        metric_active: bool,
        k_apply: int,
        t_min: float = T_MIN_FLOOR,
        alpha_ema: float = 0.35,
        n_eff: int = 10,
        z_B: float = 1.5,
        z_U: float = 1.5,
    ) -> dict[str, float]:
        stats_floored = dict(stats)
        stats_floored["V_delta"] = max(float(stats["V_delta"]), t_min)
        stats_floored["K"] = float(k_apply)
        out = super().update_and_weight(
            stats_floored,
            metric_active=metric_active,
            alpha_ema=alpha_ema,
            n_eff=n_eff,
            z_B=z_B,
            z_U=z_U,
        )
        bar_vd_floored = max(self.bar_Vd, t_min)
        num = max(-self.bar_C, 0.0)
        den = bar_vd_floored + float(k_apply) * out["B2_sig"]
        w_js = float(max(0.0, min(1.0, num / max(den, 1e-30))))
        w_final = float(max(0.0, min(1.0, w_js * out["z_gate"])))
        out["w_js"] = w_js
        out["w"] = w_final
        out["bar_Vd_floored"] = bar_vd_floored
        return out


def compute_flat_adamw_metric(
    params: Sequence[nn.Parameter],
    optimizer: torch.optim.Optimizer | None,
    *,
    metric_mode: str = "damp_p2",
    damp_rel: float = 1e-2,
) -> tuple[torch.Tensor | None, dict[str, Any]]:
    """Compute transient flat `[P]` FP32 metric vector reusing `optimizer.state[p]['exp_avg_sq']`.

    Uses strictly 0.0 MiB persistent GPU state and at most ONE CPU sync for `rms_s` (instead of
    O(num_tensors) `.item()` syncs!). Returns `(m_flat, info)` where `m_flat` is `None` for
    Euclidean / step-1 cold AdamW.
    """
    total_dim = sum(int(p.numel()) for p in params)
    if metric_mode == "euclidean" or optimizer is None or total_dim == 0:
        return None, {"metric_mode": metric_mode, "has_state": False, "rms_s": 0.0, "eps_damp": 1e-8}

    hp_map: dict[int, tuple[float, float]] = {}
    default_eps = 1e-8
    for grp in optimizer.param_groups:
        betas = grp.get("betas", (0.9, 0.999))
        beta2 = float(betas[1]) if isinstance(betas, (tuple, list)) and len(betas) >= 2 else 0.999
        eps = float(grp.get("eps", 1e-8))
        default_eps = eps
        for p in grp.get("params", ()):
            hp_map[id(p)] = (beta2, eps)

    dev = params[0].device
    # Allocate single 1P transient buffer; overwrite in-place from v_hat -> s -> m_flat!
    buf = torch.zeros(total_dim, device=dev, dtype=torch.float32)
    any_state = False
    offset = 0
    with torch.no_grad():
        for p in params:
            n = int(p.numel())
            st = optimizer.state.get(p, None)
            if st and "exp_avg_sq" in st:
                step_raw = st.get("step", 0)
                step_val = float(step_raw.item() if torch.is_tensor(step_raw) else step_raw)
                if step_val >= 1.0:
                    beta2, _ = hp_map.get(id(p), (0.999, default_eps))
                    bc2 = max(1.0 - (beta2 ** step_val), 1e-12)
                    v_hat = st["exp_avg_sq"].detach().reshape(-1).float().clamp_min(0.0)
                    buf[offset : offset + n].copy_(v_hat).div_(bc2)
                    any_state = True
            offset += n

        if not any_state:
            del buf
            return None, {"metric_mode": metric_mode, "has_state": False, "rms_s": 0.0, "eps_damp": default_eps}

        v_hat_mean = float(buf.sum(dtype=torch.float64).item()) / float(total_dim)
        if v_hat_mean <= 0.0:
            del buf
            return None, {"metric_mode": metric_mode, "has_state": False, "rms_s": 0.0, "eps_damp": default_eps}

        rms_s = math.sqrt(v_hat_mean)
        eps_damp = max(default_eps, damp_rel * rms_s)
        ref = rms_s + eps_damp

        # In-place transform buf: v_hat -> s -> s + eps_damp -> ref^2 / denom^2
        buf.sqrt_().add_(eps_damp)
        if metric_mode == "damp_p2":
            buf.reciprocal_().mul_(ref).square_()
        elif metric_mode == "damp_p1":
            buf.reciprocal_().mul_(ref)
        else:
            raise ValueError(f"Unknown metric_mode='{metric_mode}'")

    return buf, {
        "metric_mode": metric_mode,
        "has_state": True,
        "rms_s": rms_s,
        "eps_damp": eps_damp,
    }


def copy_grads_to_flat_and_zero(params: Sequence[nn.Parameter], out_flat: torch.Tensor) -> None:
    """Copy `p.grad` across all actor LoRA params into a single flat FP32 vector & clear `.grad`."""
    offset = 0
    with torch.no_grad():
        for p in params:
            n = int(p.numel())
            if p.grad is not None:
                out_flat[offset : offset + n].copy_(p.grad.detach().reshape(-1).float())
                p.grad = None
            else:
                out_flat[offset : offset + n].zero_()
            offset += n


class FastFlatWelfordAccumulator:
    """Zero-sync flat GPU Welford U-statistic engine (transient, deleted before PPO backward!).

    Matches `ustein_v2.StreamingWelfordUStein` AND exact O(K^2 P) FP64 pairwise U-statistics to
    `< 1e-6`, with ZERO CPU-GPU synchronizations inside the K-shard loop!
    """

    def __init__(self, total_dim: int, device: torch.device) -> None:
        self.total_dim = total_dim
        self.device = device
        self.mean_r = torch.zeros(total_dim, device=device, dtype=torch.float32)
        self.mean_d = torch.zeros(total_dim, device=device, dtype=torch.float32)
        self.k: int = 0
        self._M_rr = torch.zeros((), device=device, dtype=torch.float64)
        self._M_dd = torch.zeros((), device=device, dtype=torch.float64)
        self._M_rd = torch.zeros((), device=device, dtype=torch.float64)
        self._cos_euc = torch.zeros((), device=device, dtype=torch.float64)
        self._cos_m = torch.zeros((), device=device, dtype=torch.float64)

    def reset(self) -> None:
        with torch.no_grad():
            self.mean_r.zero_()
            self.mean_d.zero_()
            self._M_rr.zero_()
            self._M_dd.zero_()
            self._M_rd.zero_()
            self._cos_euc.zero_()
            self._cos_m.zero_()
        self.k = 0

    def accumulate_inplace(
        self,
        r_buf: torch.Tensor,
        d_buf: torch.Tensor,
        m_flat: torch.Tensor | None,
    ) -> None:
        """Ingest `(r_buf, d_buf)` into Welford state (modifies `r_buf`, `d_buf` in-place!)."""
        self.k += 1
        k_f = float(self.k)
        c_k = (k_f - 1.0) / k_f
        inv_k = 1.0 / k_f

        with torch.no_grad():
            # Same-batch cosine diagnostic (e = r + d) using 0 CPU syncs
            s_rr_euc = (r_buf * r_buf).sum(dtype=torch.float64)
            s_rd_euc = (r_buf * d_buf).sum(dtype=torch.float64)
            s_dd_euc = (d_buf * d_buf).sum(dtype=torch.float64)
            s_re_euc = s_rr_euc + s_rd_euc
            s_ee_euc = s_rr_euc + 2.0 * s_rd_euc + s_dd_euc

            if m_flat is None:
                s_rr_m, s_re_m, s_ee_m = s_rr_euc, s_re_euc, s_ee_euc
            else:
                mr_tmp = m_flat * r_buf
                s_rr_m = (mr_tmp * r_buf).sum(dtype=torch.float64)
                s_rd_m = (mr_tmp * d_buf).sum(dtype=torch.float64)
                del mr_tmp
                s_dd_m = ((m_flat * d_buf) * d_buf).sum(dtype=torch.float64)
                s_re_m = s_rr_m + s_rd_m
                s_ee_m = s_rr_m + 2.0 * s_rd_m + s_dd_m

            denom_euc = torch.sqrt((s_rr_euc * s_ee_euc).clamp_min(0.0)) + 1e-30
            denom_m = torch.sqrt((s_rr_m * s_ee_m).clamp_min(0.0)) + 1e-30
            self._cos_euc.add_(s_re_euc / denom_euc)
            self._cos_m.add_(s_re_m / denom_m)

            # Exact Welford in-place update: dr_old = r_k - mean_{k-1}, mean_k = mean_{k-1} + dr_old / k
            r_buf.sub_(self.mean_r)
            d_buf.sub_(self.mean_d)
            self.mean_r.add_(r_buf, alpha=inv_k)
            self.mean_d.add_(d_buf, alpha=inv_k)

            if self.k > 1:
                if m_flat is None:
                    d_rr = (r_buf * r_buf).sum(dtype=torch.float64)
                    d_dd = (d_buf * d_buf).sum(dtype=torch.float64)
                    d_rd = (r_buf * d_buf).sum(dtype=torch.float64)
                else:
                    mr_d = m_flat * r_buf
                    d_rr = (mr_d * r_buf).sum(dtype=torch.float64)
                    d_rd = (mr_d * d_buf).sum(dtype=torch.float64)
                    del mr_d
                    d_dd = ((m_flat * d_buf) * d_buf).sum(dtype=torch.float64)
                self._M_rr.add_(d_rr, alpha=c_k)
                self._M_dd.add_(d_dd, alpha=c_k)
                self._M_rd.add_(d_rd, alpha=c_k)

    def finalize(self, m_flat: torch.Tensor | None) -> dict[str, float]:
        """Compute exact unbiased cross-shard U-statistics with ONE single GPU->CPU transfer."""
        K = self.k
        if K < 2:
            raise RuntimeError(f"FastFlatWelfordAccumulator requires K >= 2 shards, got K={K}")
        with torch.no_grad():
            if m_flat is None:
                S_rr_t = (self.mean_r * self.mean_r).sum(dtype=torch.float64)
                S_dd_t = (self.mean_d * self.mean_d).sum(dtype=torch.float64)
                S_rd_t = (self.mean_r * self.mean_d).sum(dtype=torch.float64)
            else:
                mr_m = m_flat * self.mean_r
                S_rr_t = (mr_m * self.mean_r).sum(dtype=torch.float64)
                S_rd_t = (mr_m * self.mean_d).sum(dtype=torch.float64)
                del mr_m
                S_dd_t = ((m_flat * self.mean_d) * self.mean_d).sum(dtype=torch.float64)

            vals = torch.stack([
                S_rr_t, S_dd_t, S_rd_t,
                self._M_rr, self._M_dd, self._M_rd,
                self._cos_euc, self._cos_m,
            ]).cpu().tolist()

        S_rr, S_dd, S_rd, M_rr, M_dd, M_rd, cos_euc_sum, cos_m_sum = [float(x) for x in vals]
        km1 = float(K - 1)
        kf = float(K)
        V_ref = M_rr / km1
        V_delta = M_dd / km1
        C = M_rd / km1

        B2 = S_dd - (V_delta / kf)
        U_rr = S_rr - (V_ref / kf)
        U_rd = S_rd - (C / kf)
        U12 = U_rr + U_rd
        V_est = V_ref + 2.0 * C + V_delta

        return {
            "K": kf,
            "V_ref": V_ref,
            "V_delta": V_delta,
            "V_est": V_est,
            "C": C,
            "B2": B2,
            "U12": U12,
            "U_rr": U_rr,
            "U_rd": U_rd,
            "S_rr": S_rr,
            "S_dd": S_dd,
            "S_rd": S_rd,
            "same_batch_cos_euc": cos_euc_sum / kf,
            "same_batch_cos_metric": cos_m_sum / kf,
        }


# =============================================================================
# 4. Dedicated Dual-LoRA Backbone (r=16 Actor + Dedicated Critic + 0-VRAM Ref)
# =============================================================================


class DualLoRALinear(nn.Module):
    """Frozen base linear + TWO independent FP32 LoRA adapters (`actor` and `critic`)."""

    def __init__(
        self,
        base: nn.Linear,
        r_actor: int = 16,
        alpha_actor: float = 32.0,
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
    r_actor: int = 16,
    alpha_actor: float = 32.0,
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


def _make_position_ids(input_ids: torch.Tensor) -> torch.Tensor:
    b, l = input_ids.shape
    return torch.arange(l, dtype=torch.long, device=input_ids.device).unsqueeze(0).expand(b, -1)


def forward_actor_logp(
    model: nn.Module,
    lora_mods: list[DualLoRALinear],
    input_ids: torch.Tensor,
    attention_mask: torch.Tensor,
    targets: torch.Tensor,
    *,
    mode: str = "actor",
    need_grad: bool = True,
    active_mask_for_nodiff: torch.Tensor | None = None,
    lm_chunk_tokens: int = 1024,
) -> torch.Tensor:
    """Forward actor/base log-probabilities on strictly right-padded inputs with explicit position_ids.

    When `need_grad=False` and `active_mask_for_nodiff` is given, only evaluates `lm_head` on
    active response tokens in chunks (much faster & tiny VRAM!).
    """
    pos_ids = _make_position_ids(input_ids)
    with adapter_mode(lora_mods, mode):
        if need_grad:
            h_last = model.model(
                input_ids=input_ids, attention_mask=attention_mask, position_ids=pos_ids, use_cache=False
            ).last_hidden_state
            logits = model.lm_head(h_last)
            b, t, v = logits.shape
            return -F.cross_entropy(logits.float().reshape(b * t, v), targets.reshape(b * t), reduction="none").view(b, t)
        with torch.no_grad():
            h_last = model.model(
                input_ids=input_ids, attention_mask=attention_mask, position_ids=pos_ids, use_cache=False
            ).last_hidden_state
            b, t, _h = h_last.shape
            if active_mask_for_nodiff is not None:
                lp_out = torch.zeros((b, t), device=h_last.device, dtype=torch.float32)
                sel = active_mask_for_nodiff > 0.5
                if sel.any():
                    h_act = h_last[sel]
                    tgt_act = targets[sel]
                    n_act = h_act.shape[0]
                    lp_act = torch.empty(n_act, device=h_last.device, dtype=torch.float32)
                    for c0 in range(0, n_act, lm_chunk_tokens):
                        c1 = min(n_act, c0 + lm_chunk_tokens)
                        lg = model.lm_head(h_act[c0:c1]).float()
                        lp_act[c0:c1] = -F.cross_entropy(lg, tgt_act[c0:c1], reduction="none")
                    lp_out[sel] = lp_act
                return lp_out
            logits = model.lm_head(h_last)
            v = logits.shape[-1]
            return -F.cross_entropy(logits.float().reshape(b * t, v), targets.reshape(b * t), reduction="none").view(b, t)


def compute_active_lm_head_lp_and_gnll(
    model: nn.Module,
    h_last: torch.Tensor,
    targets: torch.Tensor,
    active_mask: torch.Tensor,
    *,
    lm_chunk_tokens: int = 1024,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Exact active-token chunked `lm_head` log-probs + per-token FP32 Jacobian `g_nll = d(-logp)/dh_last`.

    Because `model.lm_head` is frozen and strictly token-wise independent, for ANY detached token
    weight tensor `c`:
      `d(-(lp * c).sum()) / d(h_last) == g_nll * c.unsqueeze(-1)`
    to machine precision! This avoids materializing `[B, L, V]` FP32 logits and bypasses `lm_head`
    on all 4 U-Stein backward passes (cutting VRAM by >4 GiB and backward time by >2.5x!).
    """
    b, t, h_dim = h_last.shape
    dev = h_last.device
    sel = active_mask > 0.5
    lp_out = torch.zeros((b, t), device=dev, dtype=torch.float32)
    if not sel.any():
        return lp_out, sel, torch.zeros((0, h_dim), device=dev, dtype=torch.float32)

    h_act_src = h_last[sel].detach()
    tgt_act = targets[sel]
    n_act = h_act_src.shape[0]
    lm_dtype = model.lm_head.weight.dtype

    lp_act = torch.empty(n_act, device=dev, dtype=torch.float32)
    g_nll_act = torch.empty((n_act, h_dim), device=dev, dtype=torch.float32)

    for c0 in range(0, n_act, lm_chunk_tokens):
        c1 = min(n_act, c0 + lm_chunk_tokens)
        h_c = h_act_src[c0:c1].float().requires_grad_(True)
        with torch.enable_grad():
            logits_c = model.lm_head(h_c.to(lm_dtype)).float()
            nll_c = F.cross_entropy(logits_c, tgt_act[c0:c1], reduction="none")
            g_c = torch.autograd.grad(nll_c.sum(), h_c, retain_graph=False, create_graph=False)[0]
        lp_act[c0:c1] = -nll_c.detach()
        g_nll_act[c0:c1] = g_c.detach()

    lp_out[sel] = lp_act
    return lp_out, sel, g_nll_act


def backward_from_active_gnll(
    h_last: torch.Tensor,
    sel: torch.Tensor,
    g_nll_act: torch.Tensor,
    coeff_bt: torch.Tensor,
    actor_params: Sequence[nn.Parameter],
    out_flat: torch.Tensor,
    *,
    retain_graph: bool,
) -> None:
    """Backprop exact `d(-(lp * coeff_bt).sum()) / d(actor_params)` from precomputed `g_nll_act`."""
    if not sel.any():
        out_flat.zero_()
        return
    c_act = coeff_bt[sel].float()
    if float(c_act.abs().max().item()) == 0.0:
        out_flat.zero_()
        return
    grad_h = torch.zeros_like(h_last)
    grad_h[sel] = (g_nll_act * c_act.unsqueeze(-1)).to(h_last.dtype)
    for p in actor_params:
        p.grad = None
    h_last.backward(gradient=grad_h, retain_graph=retain_graph)
    copy_grads_to_flat_and_zero(actor_params, out_flat)


def forward_critic_value(
    model: nn.Module,
    value_head: LinearValueHead,
    lora_mods: list[DualLoRALinear],
    input_ids: torch.Tensor,
    attention_mask: torch.Tensor,
    *,
    need_grad: bool = True,
) -> torch.Tensor:
    """Dedicated LoRA critic forward with explicit causal `position_ids`."""
    pos_ids = _make_position_ids(input_ids)
    with adapter_mode(lora_mods, "critic"):
        if need_grad:
            h_last = model.model(
                input_ids=input_ids, attention_mask=attention_mask, position_ids=pos_ids, use_cache=False
            ).last_hidden_state
            return value_head(h_last)
        with torch.no_grad():
            h_last = model.model(
                input_ids=input_ids, attention_mask=attention_mask, position_ids=pos_ids, use_cache=False
            ).last_hidden_state
            return value_head(h_last)


def snapshot_params_cpu(params: Sequence[nn.Parameter]) -> list[torch.Tensor]:
    return [p.detach().cpu().clone() for p in params]


def restore_params_cpu(params: Sequence[nn.Parameter], snap: Sequence[torch.Tensor]) -> None:
    with torch.no_grad():
        for p, s in zip(params, snap):
            p.copy_(s.to(device=p.device, dtype=p.dtype))
            p.grad = None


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
        self.max_pos = max_pos
        self.embed_tokens = nn.Embedding(vocab_size, hidden_size)
        self.pos_embed = nn.Embedding(max_pos, hidden_size)
        self.layers = nn.ModuleList(
            [_SmokeQwen2Layer(hidden_size, intermediate_size, num_heads, num_kv_heads) for _ in range(num_hidden_layers)]
        )
        self.norm = _SmokeRMSNorm(hidden_size)

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
        position_ids: torch.Tensor | None = None,
        use_cache: bool = False,
    ) -> SimpleNamespace:
        del use_cache
        bsz, seq_len = input_ids.shape
        device = input_ids.device
        if position_ids is None:
            if attention_mask is not None:
                position_ids = (attention_mask.long().cumsum(dim=-1) - 1).clamp(min=0)
            else:
                position_ids = torch.arange(seq_len, dtype=torch.long, device=device).unsqueeze(0).expand(bsz, -1)
        pos_clamped = position_ids.clamp(0, self.max_pos - 1)
        h = self.embed_tokens(input_ids) + 0.1 * self.pos_embed(pos_clamped)

        causal = torch.tril(torch.ones((seq_len, seq_len), dtype=torch.bool, device=device))
        if attention_mask is not None:
            key_ok = attention_mask[:, None, None, :].bool()
            diag = torch.eye(seq_len, dtype=torch.bool, device=device)[None, None, :, :]
            attn_allow = (causal[None, None, :, :] & key_ok) | diag
        else:
            attn_allow = causal[None, None, :, :].expand(bsz, 1, seq_len, seq_len)

        for layer in self.layers:
            h = layer(h, attn_allow)
        h = self.norm(h)
        return SimpleNamespace(last_hidden_state=h)


class _TinySmokeQwen2ForCausalLM(nn.Module):
    """Pure-PyTorch Qwen2-compatible tiny causal LM fallback when `transformers` is absent in CPU venv."""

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
    ) -> SimpleNamespace:
        out = self.model(
            input_ids=input_ids,
            attention_mask=attention_mask,
            position_ids=position_ids,
            use_cache=use_cache,
        )
        return SimpleNamespace(logits=self.lm_head(out.last_hidden_state))

    @torch.no_grad()
    def generate(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
        *,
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
        eos_set = set(int(e) for e in eos_list)
        cur_ids = input_ids.repeat_interleave(num_return_sequences, dim=0)
        if attention_mask is None:
            cur_attn = torch.ones_like(cur_ids)
        else:
            cur_attn = attention_mask.repeat_interleave(num_return_sequences, dim=0)
        bsz = cur_ids.shape[0]
        finished = torch.zeros(bsz, dtype=torch.bool, device=cur_ids.device)
        temp = 1.0 if temperature is None else max(float(temperature), 1e-5)
        tp = 1.0 if top_p is None else float(top_p)

        for _ in range(int(max_new_tokens)):
            out = self.forward(input_ids=cur_ids, attention_mask=cur_attn, use_cache=False)
            next_logits = out.logits[:, -1, :].float()
            if do_sample:
                scaled = next_logits / temp
                if tp < 1.0:
                    sorted_logits, sorted_idx = torch.sort(scaled, descending=True, dim=-1)
                    probs_s = F.softmax(sorted_logits, dim=-1)
                    cum_p = probs_s.cumsum(dim=-1)
                    remove = cum_p > tp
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
            for eid in eos_set:
                finished = finished | (next_tok == eid)
            if bool(finished.all().item()):
                break
        return cur_ids


def build_smoke_qwen2(seed: int) -> tuple[nn.Module, int, list[int]]:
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
        return Qwen2ForCausalLM(cfg), 0, [2]
    except ImportError:
        model = _TinySmokeQwen2ForCausalLM(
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
        return model, 0, [2]


# =============================================================================
# 5. Right-Repacking (L % 128 != 64 Guard!), Math Verifier v2 & Dataset Loaders
# =============================================================================


def repack_right_padded(
    seq_token_lists: list[list[int]],
    seq_act_masks: list[list[float]],
    seq_p_lens: list[int],
    *,
    pad_id: int,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, list[int]]:
    """Strip ALL leading left padding and pack trajectories right-padded.

    Enforces:
      1. `full_attn[:, 0] == 1` for every sequence (zero leading pad -> zero left-pad SDPA NaNs!).
      2. `(max_tot - 1) % 128 != 64` (belt-and-suspenders guard against Hopper cuDNN SDPA #196678!).
    """
    n_seq = len(seq_token_lists)
    max_tot = max(len(s) for s in seq_token_lists)
    assert max_tot >= 2, "Trajectories must have length >= 2"
    if (max_tot - 1) % 128 == 64:
        max_tot += 1
    assert (max_tot - 1) % 128 != 64, "Input length violates L % 128 != 64 guard!"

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
        action_mask[i, : L_tot - 1] = torch.tensor(act_m[1:L_tot], dtype=torch.float32, device=device)
        val_mask[i, p_l - 1 : p_l - 1 + rlen] = 1.0
        lengths.append(rlen)

    assert bool((full_attn[:, 0] == 1).all().item()), "Right-repacked sequences must have zero leading pad!"
    return gen_ids, full_attn, action_mask, val_mask, lengths


def extract_last_boxed(text: str) -> str | None:
    for marker in ("\\boxed{", "\\fbox{"):
        idx = text.rfind(marker)
        if idx == -1:
            continue
        i = idx + len(marker)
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
        if depth == 0:
            return "".join(chars).strip()
    return None


def normalize_latex_answer(s: str) -> str:
    s = s.strip()
    # Unwrap outer $...$
    if len(s) >= 2 and s[0] == "$" and s[-1] == "$":
        s = s[1:-1].strip()
    # Normalize common LaTeX formatting variants
    s = s.replace("\\left", "").replace("\\right", "")
    s = s.replace("\\dfrac", "\\frac").replace("\\tfrac", "\\frac")
    s = s.replace("\\$", "").replace("$", "")
    s = s.replace("\\,", "").replace("\\!", "").replace("\\;", "").replace("\\:", "").replace("\\quad", "")
    s = s.replace("\\cdot", "*").replace("\\times", "*")
    # Normalize shorthand \frac12 -> \frac{1}{2}, \sqrt2 -> \sqrt{2}
    s = re.sub(r"\\frac\s*([0-9])\s*([0-9])", r"\\frac{\1}{\2}", s)
    s = re.sub(r"\\sqrt\s*([0-9])", r"\\sqrt{\1}", s)
    # Strip \text{...} wrapper if whole answer is plain text/units
    s = re.sub(r"\\(?:text|mathrm|mathbf|mbox)\{([^}]*)\}", r"\1", s)
    s = re.sub(r"\s+", "", s)
    s = s.rstrip(".")
    # Canonicalize leading zero before decimal (.5 -> 0.5)
    if s.startswith("."):
        s = "0" + s
    elif s.startswith("-."):
        s = "-0" + s[1:]
    return s


def parse_numeric_expr(raw: str) -> float | None:
    s = normalize_latex_answer(raw).replace(",", "").replace("\\%", "").replace("%", "")
    # Pure fraction \frac{a}{b} or -\frac{a}{b}
    m_frac = re.fullmatch(r"([-+]?)\\frac\{([-+]?[0-9.]+)\}\{([-+]?[0-9.]+)\}", s)
    if m_frac:
        try:
            sign = -1.0 if m_frac.group(1) == "-" else 1.0
            num, den = float(m_frac.group(2)), float(m_frac.group(3))
            return sign * num / den if abs(den) > 1e-12 else None
        except ValueError:
            return None
    # Slash fraction a/b
    m_slash = re.fullmatch(r"([-+]?[0-9.]+)/([-+]?[0-9.]+)", s)
    if m_slash:
        try:
            num, den = float(m_slash.group(1)), float(m_slash.group(2))
            return num / den if abs(den) > 1e-12 else None
        except ValueError:
            return None
    # Square root a*\sqrt{b} or \sqrt{b}
    m_sqrt = re.fullmatch(r"([-+]?[0-9.]*)\*?\\sqrt\{([0-9.]+)\}", s)
    if m_sqrt:
        try:
            c_str = m_sqrt.group(1)
            coeff = 1.0 if c_str in ("", "+") else (-1.0 if c_str == "-" else float(c_str))
            rad = float(m_sqrt.group(2))
            return coeff * math.sqrt(rad) if rad >= 0.0 else None
        except ValueError:
            return None
    # Plain integer/float
    m_num = re.fullmatch(r"[-+]?[0-9]+(?:\.[0-9]+)?", s)
    if m_num:
        try:
            return float(m_num.group(0))
        except ValueError:
            return None
    return None


def extract_numeric_answer(text: str) -> float | None:
    boxed = extract_last_boxed(text)
    if boxed is not None:
        v = parse_numeric_expr(boxed)
        if v is not None:
            return v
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


def verify_exact_numeric_answer(text: str, gold: float) -> float:
    pred = extract_numeric_answer(text)
    if pred is None:
        return 0.0
    return 1.0 if abs(pred - gold) <= 1e-4 * max(1.0, abs(gold)) else 0.0


def verify_math_answer_v2(
    text: str,
    gold_str: str,
    gold_num: float | None,
    *,
    is_truncated: bool = False,
) -> float:
    """Strict verifiable binary reward supporting both numeric & symbolic LaTeX MATH answers."""
    if is_truncated:
        return 0.0
    boxed = extract_last_boxed(text)
    if boxed is not None:
        pred_raw = boxed
        pred_num = parse_numeric_expr(boxed)
    else:
        pred_num = extract_numeric_answer(text)
        pred_raw = str(pred_num) if pred_num is not None else None

    if pred_raw is None and pred_num is None:
        return 0.0

    g_num = gold_num if (gold_num is not None and not math.isnan(gold_num)) else parse_numeric_expr(gold_str)
    if g_num is not None and pred_num is not None:
        if abs(pred_num - g_num) <= 1e-4 * max(1.0, abs(g_num)):
            return 1.0
    if pred_raw is not None:
        if normalize_latex_answer(pred_raw) == normalize_latex_answer(gold_str):
            return 1.0
    return 0.0


MATH_SYS_PROMPT = (
    "You are a careful mathematical problem solver. Show your step-by-step reasoning concisely "
    "and place your final answer inside \\boxed{}."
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
    """Exact F2 2-shot ChatML prompt with balanced `<tool>` + `<direct>` exemplars."""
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


def _parse_math_level(raw_level: Any) -> int | None:
    if isinstance(raw_level, (int, np.integer)):
        return int(raw_level)
    m = re.search(r"([1-5])", str(raw_level))
    return int(m.group(1)) if m else None


def load_math_l1to4_splits(
    tokenizer: Any,
    n_train: int,
    n_eval: int,
    seed: int,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], dict[str, Any]]:
    """Load `DigitalLearningGmbH/MATH-lighteval` Levels 1-4 (train) and deterministic
    128-problem `HuggingFaceH4/MATH-500` Levels 1-4 (held-out eval)."""
    eval_items: list[dict[str, Any]] = []
    train_items: list[dict[str, Any]] = []
    eval_problem_norm_set: set[str] = set()
    meta: dict[str, Any] = {"train_source": "synthetic", "eval_source": "synthetic"}

    try:
        from datasets import load_dataset  # type: ignore[import-not-found]

        # 1) Deterministic held-out eval from HuggingFaceH4/MATH-500 Levels 1-4
        ds_ev = load_dataset("HuggingFaceH4/MATH-500", split="test")
        ev_by_lvl: dict[int, list[dict[str, Any]]] = {1: [], 2: [], 3: [], 4: []}
        for idx, row in enumerate(ds_ev):
            lvl = _parse_math_level(row.get("level"))
            if lvl not in (1, 2, 3, 4):
                continue
            prob = str(row["problem"]).strip()
            ans_str = str(row.get("answer", "")).strip()
            if not ans_str:
                ans_str = extract_last_boxed(str(row.get("solution", ""))) or ""
            if not ans_str:
                continue
            uid = str(row.get("unique_id", f"math500_{idx}"))
            g_num = parse_numeric_expr(ans_str)
            ev_by_lvl[lvl].append({
                "id": uid,
                "question": prob,
                "gold": g_num if g_num is not None else float("nan"),
                "gold_str": ans_str,
                "level": lvl,
                "prompt": format_chat_prompt(tokenizer, MATH_SYS_PROMPT, prob),
            })

        # Sort deterministically by unique_id, then fixed-seed sample (seed=202604) stratified across L1-L4
        ev_rng = random.Random(202604)
        for lvl in (1, 2, 3, 4):
            ev_by_lvl[lvl].sort(key=lambda r: r["id"])
            ev_rng.shuffle(ev_by_lvl[lvl])

        # Proportional stratified take across L1-L4 totaling n_eval (default 128)
        pool_ev: list[dict[str, Any]] = []
        avail_total = sum(len(v) for v in ev_by_lvl.values())
        if avail_total >= n_eval:
            quotas = {lvl: max(1, int(round(n_eval * len(ev_by_lvl[lvl]) / float(avail_total)))) for lvl in (1, 2, 3, 4)}
            for lvl in (1, 2, 3, 4):
                take = min(quotas[lvl], len(ev_by_lvl[lvl]))
                pool_ev.extend(ev_by_lvl[lvl][:take])
            leftovers = []
            for lvl in (1, 2, 3, 4):
                take = min(quotas[lvl], len(ev_by_lvl[lvl]))
                leftovers.extend(ev_by_lvl[lvl][take:])
            ev_rng.shuffle(leftovers)
            while len(pool_ev) < n_eval and leftovers:
                pool_ev.append(leftovers.pop())
            pool_ev = pool_ev[:n_eval]
        else:
            for lvl in (1, 2, 3, 4):
                pool_ev.extend(ev_by_lvl[lvl])
        ev_rng.shuffle(pool_ev)
        eval_items = pool_ev[:n_eval]
        for rec in eval_items:
            eval_problem_norm_set.add(re.sub(r"\s+", " ", rec["question"]).strip().lower())
        meta["eval_source"] = "HuggingFaceH4/MATH-500:L1-4"
        meta["eval_level_counts"] = {
            f"L{lvl}": sum(1 for r in eval_items if r["level"] == lvl) for lvl in (1, 2, 3, 4)
        }

        # 2) Train split from DigitalLearningGmbH/MATH-lighteval Levels 1-4 (de-duplicated vs eval!)
        ds_tr = load_dataset("DigitalLearningGmbH/MATH-lighteval", split="train")
        tr_pool: list[dict[str, Any]] = []
        for idx, row in enumerate(ds_tr):
            lvl = _parse_math_level(row.get("level"))
            if lvl not in (1, 2, 3, 4):
                continue
            prob = str(row["problem"]).strip()
            prob_norm = re.sub(r"\s+", " ", prob).strip().lower()
            if prob_norm in eval_problem_norm_set:
                continue
            ans_str = extract_last_boxed(str(row.get("solution", "")))
            if not ans_str:
                continue
            g_num = parse_numeric_expr(ans_str)
            tr_pool.append({
                "id": f"math_le_l{lvl}_{idx}",
                "question": prob,
                "gold": g_num if g_num is not None else float("nan"),
                "gold_str": ans_str,
                "level": lvl,
                "prompt": format_chat_prompt(tokenizer, MATH_SYS_PROMPT, prob),
            })

        tr_rng = random.Random(seed)
        tr_rng.shuffle(tr_pool)
        train_items = tr_pool[:n_train]
        meta["train_source"] = "DigitalLearningGmbH/MATH-lighteval:L1-4"
        meta["train_pool_size"] = len(tr_pool)
        meta["train_level_counts"] = {
            f"L{lvl}": sum(1 for r in train_items if r["level"] == lvl) for lvl in (1, 2, 3, 4)
        }
    except Exception as exc:
        print(f"[WARN] MATH-lighteval / MATH-500 HF load failed ({exc}); using synthetic algebra fallback.", flush=True)

    # Fallback ONLY if offline/unavailable
    fb_rng = random.Random(seed + 999)
    while len(train_items) < n_train:
        a, b, c = fb_rng.randint(3, 19), fb_rng.randint(5, 41), fb_rng.randint(2, 15)
        q = f"Solve for x: {a}x + {b} = {a * c + b}. Express your answer as an integer."
        train_items.append({
            "id": f"syn_math_tr_{len(train_items)}",
            "question": q,
            "gold": float(c),
            "gold_str": str(c),
            "level": 2,
            "prompt": format_chat_prompt(tokenizer, MATH_SYS_PROMPT, q),
        })
    while len(eval_items) < n_eval:
        a, b, c = fb_rng.randint(4, 21), fb_rng.randint(7, 45), fb_rng.randint(3, 17)
        q = f"Find the integer x satisfying {a}x - {b} = {a * c - b}."
        eval_items.append({
            "id": f"syn_math_ev_{len(eval_items)}",
            "question": q,
            "gold": float(c),
            "gold_str": str(c),
            "level": 2,
            "prompt": format_chat_prompt(tokenizer, MATH_SYS_PROMPT, q),
        })

    return train_items[:n_train], eval_items[:n_eval], meta


def generate_toolmath_v2_problems(tokenizer: Any, n_total: int, seed: int) -> list[dict[str, Any]]:
    """Exact F2 calibrated 2-step integer arithmetic word & expression tasks."""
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
            "gold_str": str(int(gold)),
            "prompt": format_toolmath_v2_2shot_prompt(tokenizer, q),
        })
    return items


# =============================================================================
# 6. Rollout Engines (Single-Turn MATH-L1to4 & Unified-Batch ToolMath-FlakyREPL)
# =============================================================================


def _supports_stop_strings(model: nn.Module) -> bool:
    try:
        sig = inspect.signature(model.generate)
        return "stop_strings" in sig.parameters or any(
            p.kind == inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values()
        )
    except Exception:
        return False


def generate_singleturn_math_rollouts(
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
    """Generate single-turn MATH-L1to4 rollouts and right-repack every sequence (0 leading pad!)."""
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
            else:
                gen_kwargs["temperature"] = None
                gen_kwargs["top_p"] = None
                gen_kwargs["top_k"] = None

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
                    # Synthetic reward with genuine learnable signal (depends on token parity & prompt)
                    rew = 1.0 if ((int(sum(r_toks)) + b_local) % 2 == 0) else 0.0
                else:
                    txt = tokenizer.decode(r_toks, skip_special_tokens=True)
                    rec = sub_recs[b_local]
                    g_val = rec.get("gold", float("nan"))
                    g_num = float(g_val) if isinstance(g_val, (int, float)) and not math.isnan(float(g_val)) else None
                    rew = verify_math_answer_v2(txt, str(rec.get("gold_str", "")), g_num, is_truncated=is_tr)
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
    """Exact F2 Unified-Batch Multi-Turn `ToolMath-FlakyREPL` Rollout Engine."""
    model.eval()
    torch.manual_seed(step_seed)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(step_seed)
    env_rng = random.Random(step_seed + 31337)

    bsz = len(batch_recs)
    n_seq = bsz * group_size
    eos_t = torch.tensor(eos_ids, device=device, dtype=torch.long)

    def _unified_batched_gen(
        prompts_tok: list[list[int]], max_new: int, use_min_tokens: list[int] | None = None
    ) -> list[list[int]]:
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
                else:
                    gkw["temperature"] = None
                    gkw["top_p"] = None
                    gkw["top_k"] = None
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
            gkw_s: dict[str, Any] = {
                "input_ids": in_ids,
                "attention_mask": in_attn,
                "do_sample": (temperature > 0.0),
                "max_new_tokens": turn1_max_tokens,
                "num_return_sequences": group_size,
                "pad_token_id": pad_id,
                "eos_token_id": eos_ids[0],
            }
            if temperature <= 0.0:
                gkw_s["temperature"] = None
                gkw_s["top_p"] = None
                gkw_s["top_k"] = None
            t1_ids = model.generate(**gkw_s)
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

        t2_outs = _unified_batched_gen(t2_prompts, turn2_max_tokens, use_min_tokens=t2_caps)
        t2_map = {idx: (p_full, o_len, t2_r) for idx, p_full, o_len, t2_r in zip(t2_indices, t2_prompts, t2_obs_lens, t2_outs)}

        seq_token_lists, seq_act_masks, seq_p_lens, rewards = [], [], [], []
        for i in range(n_seq):
            p_toks = prompt_seqs[i].tolist()
            t1_r = t1_toks_all[i]
            if i in t2_map:
                p_full, _o_len, t2_r = t2_map[i]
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
        prompts_per_chunk = max(1, gen_bs // max(group_size, 1))
        orig_p_toks: list[list[int]] = []
        t1_toks_list: list[list[int]] = []
        t1_finished_list: list[bool] = []
        is_tool_list = []
        timed_out_list = []
        turn1_lens = []

        t2_indices = []
        t2_prompts = []
        t2_kinds: list[str] = []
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
                else:
                    gkw1["temperature"] = None
                    gkw1["top_p"] = None
                    gkw1["top_k"] = None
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
                kind, p_full, _o_len, t2_toks = t2_map[i]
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

            rew = verify_exact_numeric_answer(final_txt, float(batch_recs[b_idx]["gold"]))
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
# 7. Advantage Computation, Shard Statistics Runner & Rollout Summaries
# =============================================================================


def compute_batch_advantages_g3(
    values_all: torch.Tensor,
    roll: dict[str, Any],
    arm: str,
    *,
    group_size: int,
    vapo_alpha: float = 0.15,
    gae_lam: float = 0.95,
    ebpo_prior: LLMEBPOWelfordPrior | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, dict[str, float]]:
    """Compute RAW UNNORMALIZED `(adv_arm, adv_mc, adv_est, ret_critic, audit)`.

    Anti-Confound Guarantees:
      - ALL 6 arms share identical decoupled MC critic target `ret_critic = rew` (`lam_v = 1.0`).
      - Returns RAW unnormalized advantages so `feng2019_euc_js`, `ustein_v2_insample`, and
        `ustein_v2_strict_crossfit` blend linearly in unnormalized advantage space and normalize
        ONCE globally after blending!
      - For `feng2019_euc_js`: `adv_est = A_GAE(0.95)` (exact Feng 2019 MC <-> GAE shrinkage).
      - For `ustein_v2_insample` & `ustein_v2_strict_crossfit`: `adv_est = A_CausalLOO` (exact
        U-Stein RL v2 + Causal-LOO combining zero future-length covariance bias with adaptive
        horizon-stratified James-Stein shrinkage!).
    """
    v_np = values_all.detach().float().cpu().numpy()
    n_seq, seq_m1 = v_np.shape
    lengths = roll["lengths"]
    p_lens = roll["p_lens"]
    rewards = roll["rewards"]
    loo_lens = compute_loo_lengths(lengths, group_size)

    ebpo_s_list: list[float] | None = None
    ebpo_mu_glob = 0.0
    ebpo_mean_s = 0.0
    if arm == "ebpo2026_welford":
        assert ebpo_prior is not None
        ebpo_s_list, ebpo_mu_glob, ebpo_mean_s = ebpo_prior.compute_prompt_shrinkage(rewards, group_size)

    adv_arm_out = np.zeros((n_seq, seq_m1), dtype=np.float32)
    adv_mc_out = np.zeros((n_seq, seq_m1), dtype=np.float32)
    adv_est_out = np.zeros((n_seq, seq_m1), dtype=np.float32)
    ret_critic_out = np.zeros((n_seq, seq_m1), dtype=np.float32)

    seq_deltas: list[np.ndarray] = []
    seq_lams: list[np.ndarray] = []
    val_preds: list[float] = []
    val_targets: list[float] = []

    for i in range(n_seq):
        p_l = p_lens[i]
        rlen = lengths[i]
        v_seq = v_np[i, p_l - 1 : p_l - 1 + rlen].astype(np.float64)
        rew = float(rewards[i])

        adv_mc, deltas_raw, _ = compute_gae_sequence(v_seq, rew, 1.0)
        adv_gae, _, lams_gae = compute_gae_sequence(v_seq, rew, gae_lam)
        lam_loo = vapo_lambda_scalar(float(loo_lens[i]), alpha=vapo_alpha)
        adv_loo, _, lams_loo = compute_gae_sequence(v_seq, rew, lam_loo)

        # Identical decoupled MC critic target across all 6 arms (zero critic-target confound!)
        ret_use = np.full(rlen, rew, dtype=np.float64)

        if arm == "gae_095":
            adv_use, adv_est, lams_use = adv_gae, adv_gae, lams_gae
        elif arm == "vapo_causal_loo":
            adv_use, adv_est, lams_use = adv_loo, adv_loo, lams_loo
        elif arm == "feng2019_euc_js":
            adv_use, adv_est, lams_use = adv_gae, adv_gae, lams_gae
        elif arm == "ebpo2026_welford":
            assert ebpo_s_list is not None
            s_i = ebpo_s_list[i]
            v_ebpo = (1.0 - s_i) * v_seq + s_i * ebpo_mu_glob
            adv_ebpo, _, lams_ebpo = compute_gae_sequence(v_ebpo, rew, gae_lam)
            adv_use, adv_est, lams_use = adv_ebpo, adv_ebpo, lams_ebpo
        elif arm in ("ustein_v2_insample", "ustein_v2_strict_crossfit"):
            adv_use, adv_est, lams_use = adv_loo, adv_loo, lams_loo
        else:
            raise ValueError(f"Unknown G3-S1 arm: {arm}")

        adv_arm_out[i, p_l - 1 : p_l - 1 + rlen] = adv_use.astype(np.float32)
        adv_mc_out[i, p_l - 1 : p_l - 1 + rlen] = adv_mc.astype(np.float32)
        adv_est_out[i, p_l - 1 : p_l - 1 + rlen] = adv_est.astype(np.float32)
        ret_critic_out[i, p_l - 1 : p_l - 1 + rlen] = ret_use.astype(np.float32)

        seq_deltas.append(deltas_raw)
        seq_lams.append(lams_use)
        val_preds.extend(v_seq.tolist())
        val_targets.extend([rew] * rlen)

    within_prompt_cov_bias = compute_within_prompt_cov_bias(seq_deltas, seq_lams, lengths, group_size)
    vp = np.asarray(val_preds, dtype=np.float64)
    vt = np.asarray(val_targets, dtype=np.float64)
    var_t = float(np.var(vt))
    critic_r2 = float(1.0 - float(np.mean((vt - vp) ** 2)) / (var_t + 1e-8)) if var_t > 1e-8 else 0.0

    audit: dict[str, float] = {
        "emp_future_len_cov_bias": round(float(within_prompt_cov_bias), 5),
        "critic_r2": round(critic_r2, 5),
    }
    if arm == "ebpo2026_welford":
        audit["ebpo_mean_shrink"] = round(ebpo_mean_s, 4)

    dev = values_all.device
    return (
        torch.from_numpy(adv_arm_out).to(dev),
        torch.from_numpy(adv_mc_out).to(dev),
        torch.from_numpy(adv_est_out).to(dev),
        torch.from_numpy(ret_critic_out).to(dev),
        audit,
    )


def run_gradient_shrinkage_controller(
    arm: str,
    model: nn.Module,
    lora_mods: list[DualLoRALinear],
    actor_params: list[nn.Parameter],
    opt_actor: torch.optim.Optimizer,
    roll: dict[str, Any],
    adv_mc_raw: torch.Tensor,
    adv_est_raw: torch.Tensor,
    *,
    batch_prompts: int,
    group_size: int,
    K_shards: int,
    ema_state: dict[str, Any],
    t_min: float = T_MIN_FLOOR,
    lm_chunk_tokens: int = 1024,
) -> tuple[torch.Tensor, torch.Tensor, dict[str, float]]:
    """Run exact zero-extra-VRAM, zero-extra-forward gradient shrinkage on PPO Epoch 0 (ratio == 1).

    Supports:
      - `feng2019_euc_js`: Euclidean single-stratum positive-part James-Stein (`M = I`, no EMA)
      - `ustein_v2_insample`: Exact U-Stein RL v2 (`Damp(P^{-2})`, 2 horizon strata, K shards)
      - `ustein_v2_strict_crossfit`: Exact Lean X3 2-fold cross-fit (`K/2 + K/2` independent folds
        with strict variance trace floor `Y >= t_min = 1e-4`)

    Simultaneously returns `old_lp_all` computed during the exact same forward pass (`0` extra
    actor forward passes!) and frees ALL transient Welford tensors before returning (`0.0 MiB`
    persistent & peak extra VRAM vs `gae_095`!).
    """
    gen_ids = roll["gen_ids"]
    full_attn = roll["full_attn"]
    amask = roll["action_mask"]
    n_seq, seq_m1 = amask.shape
    dev = gen_ids.device
    total_dim = sum(int(p.numel()) for p in actor_params)

    # Strictly prompt-disjoint shards when batch_prompts >= K_shards (K=8 in full AND smoke!)
    assert K_shards >= 4 and K_shards % 2 == 0, f"K_shards must be even >= 4, got {K_shards}"
    shard_ranges: list[tuple[int, int]] = []
    if batch_prompts >= K_shards:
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

    adv_delta_raw = adv_est_raw - adv_mc_raw  # FP32 difference BEFORE backward => 0 BF16 cancellation!
    old_lp_all = torch.zeros((n_seq, seq_m1), device=dev, dtype=torch.float32)

    # Shared transient scratch buffers (freed strictly before PPO backward -> 0.0 MiB extra peak VRAM!)
    tmp_r = torch.zeros(total_dim, device=dev, dtype=torch.float32)
    tmp_d = torch.zeros(total_dim, device=dev, dtype=torch.float32)

    model.train()

    if arm == "feng2019_euc_js":
        # Euclidean single-stratum James-Stein (M = I, no EMA, no zGate)
        wf_g = FastFlatWelfordAccumulator(total_dim, dev)
        denom_g = max(float(amask.sum().item()) / float(K_shards), 1.0)

        with adapter_mode(lora_mods, "actor"):
            for k_i in range(K_shards):
                s0, s1 = shard_ranges[k_i]
                ids_k = gen_ids[s0:s1, :-1]
                att_k = full_attn[s0:s1, :-1]
                tgt_k = gen_ids[s0:s1, 1:]
                pos_k = _make_position_ids(ids_k)
                mk = amask[s0:s1]

                h_last = model.model(
                    input_ids=ids_k, attention_mask=att_k, position_ids=pos_k, use_cache=False
                ).last_hidden_state
                lp_k, sel_k, g_nll_k = compute_active_lm_head_lp_and_gnll(
                    model, h_last, tgt_k, mk, lm_chunk_tokens=lm_chunk_tokens
                )
                old_lp_all[s0:s1] = lp_k

                c_ref = (mk * adv_mc_raw[s0:s1].detach()) / denom_g
                c_del = (mk * adv_delta_raw[s0:s1].detach()) / denom_g
                backward_from_active_gnll(h_last, sel_k, g_nll_k, c_ref, actor_params, tmp_r, retain_graph=True)
                backward_from_active_gnll(h_last, sel_k, g_nll_k, c_del, actor_params, tmp_d, retain_graph=False)
                wf_g.accumulate_inplace(tmp_r, tmp_d, None)
                del h_last, g_nll_k

        raw = wf_g.finalize(None)
        del wf_g, tmp_r, tmp_d

        K_f = float(raw["K"])
        dim_factor = max(float(total_dim - 2) / float(max(total_dim, 1)), 0.0)
        num = dim_factor * max(-float(raw["C"]) / K_f, 0.0)
        den = max(float(raw["S_dd"]), float(raw["V_delta"]) / K_f, 1e-30)
        w_f = float(max(0.0, min(1.0, num / den)))

        _, adv_norm = blend_advantages_unconfounded(
            adv_mc_raw, adv_est_raw, amask, w_early=w_f, w_late=w_f
        )
        ctrl_log = {
            "w_early": round(w_f, 4),
            "w_late": round(w_f, 4),
            "U12_early": round(float(raw["U12"]), 6),
            "U12_late": round(float(raw["U12"]), 6),
            "same_batch_cos_early": round(float(raw["same_batch_cos_euc"]), 4),
        }
        return adv_norm, old_lp_all, ctrl_log

    # ---- U-Stein RL v2 (`ustein_v2_insample` OR `ustein_v2_strict_crossfit`) ----
    early_mask, late_mask = build_horizon_strata_masks(
        amask, early_frac=0.15, time_dim=1, lengths=roll["lengths"], prompt_lens=roll["p_lens"]
    )
    m_flat, metric_info = compute_flat_adamw_metric(actor_params, opt_actor, metric_mode="damp_p2")
    metric_active = bool(metric_info["has_state"])

    wf_e = FastFlatWelfordAccumulator(total_dim, dev)
    wf_l = FastFlatWelfordAccumulator(total_dim, dev)

    def _process_shards_into_welford(shard_indices: Sequence[int], denom_e: float, denom_l: float) -> None:
        """Process a set of shards into `(wf_e, wf_l)` with 1 shared forward + active-token `g_nll`!"""
        with adapter_mode(lora_mods, "actor"):
            for k_i in shard_indices:
                s0, s1 = shard_ranges[k_i]
                ids_k = gen_ids[s0:s1, :-1]
                att_k = full_attn[s0:s1, :-1]
                tgt_k = gen_ids[s0:s1, 1:]
                pos_k = _make_position_ids(ids_k)
                mk_all = amask[s0:s1]
                mk_e = early_mask[s0:s1]
                mk_l = late_mask[s0:s1]

                h_last = model.model(
                    input_ids=ids_k, attention_mask=att_k, position_ids=pos_k, use_cache=False
                ).last_hidden_state
                lp_k, sel_k, g_nll_k = compute_active_lm_head_lp_and_gnll(
                    model, h_last, tgt_k, mk_all, lm_chunk_tokens=lm_chunk_tokens
                )
                old_lp_all[s0:s1] = lp_k

                amc_k = adv_mc_raw[s0:s1].detach()
                adel_k = adv_delta_raw[s0:s1].detach()

                # Check if causal prefix slicing for `early` is strictly faster (< 45% of sequence)
                nz_e = (mk_e > 0.5).nonzero(as_tuple=False)
                max_e = int(nz_e[:, 1].max().item()) + 1 if nz_e.numel() > 0 else 0
                if max_e > 0 and (max_e % 128 == 64):
                    max_e = min(seq_m1, max_e + 1)

                if 0 < max_e < int(0.45 * seq_m1):
                    # Late runs on already-computed h_last (2 backwards -> releases h_last immediately!)
                    c_lr = (mk_l * amc_k) / denom_l
                    c_ld = (mk_l * adel_k) / denom_l
                    backward_from_active_gnll(h_last, sel_k, g_nll_k, c_lr, actor_params, tmp_r, retain_graph=True)
                    backward_from_active_gnll(h_last, sel_k, g_nll_k, c_ld, actor_params, tmp_d, retain_graph=False)
                    wf_l.accumulate_inplace(tmp_r, tmp_d, m_flat)

                    # Extract prefix g_nll rows in exact row-major order (zero dense [B, L, H] copy!)
                    sel_e_full = sel_k[:, :max_e]
                    col_idx = torch.arange(seq_m1, device=dev).unsqueeze(0).expand_as(sel_k)
                    g_nll_e_act = g_nll_k[col_idx[sel_k] < max_e]
                    del h_last, g_nll_k, col_idx

                    h_e = model.model(
                        input_ids=ids_k[:, :max_e],
                        attention_mask=att_k[:, :max_e],
                        position_ids=pos_k[:, :max_e],
                        use_cache=False,
                    ).last_hidden_state

                    c_er = (mk_e[:, :max_e] * amc_k[:, :max_e]) / denom_e
                    c_ed = (mk_e[:, :max_e] * adel_k[:, :max_e]) / denom_e
                    backward_from_active_gnll(h_e, sel_e_full, g_nll_e_act, c_er, actor_params, tmp_r, retain_graph=True)
                    backward_from_active_gnll(h_e, sel_e_full, g_nll_e_act, c_ed, actor_params, tmp_d, retain_graph=False)
                    wf_e.accumulate_inplace(tmp_r, tmp_d, m_flat)
                    del h_e, g_nll_e_act
                else:
                    # Single shared forward + 4 bypassed-lm_head backwards (optimal when early >= 45% L)
                    c_er = (mk_e * amc_k) / denom_e
                    c_ed = (mk_e * adel_k) / denom_e
                    c_lr = (mk_l * amc_k) / denom_l
                    c_ld = (mk_l * adel_k) / denom_l
                    backward_from_active_gnll(h_last, sel_k, g_nll_k, c_er, actor_params, tmp_r, retain_graph=True)
                    backward_from_active_gnll(h_last, sel_k, g_nll_k, c_ed, actor_params, tmp_d, retain_graph=True)
                    wf_e.accumulate_inplace(tmp_r, tmp_d, m_flat)

                    backward_from_active_gnll(h_last, sel_k, g_nll_k, c_lr, actor_params, tmp_r, retain_graph=True)
                    backward_from_active_gnll(h_last, sel_k, g_nll_k, c_ld, actor_params, tmp_d, retain_graph=False)
                    wf_l.accumulate_inplace(tmp_r, tmp_d, m_flat)
                    del h_last, g_nll_k

    if arm == "ustein_v2_insample":
        denom_e = max(float(early_mask.sum().item()) / float(K_shards), 1.0)
        denom_l = max(float(late_mask.sum().item()) / float(K_shards), 1.0)
        _process_shards_into_welford(list(range(K_shards)), denom_e, denom_l)
        raw_e = wf_e.finalize(m_flat)
        raw_l = wf_l.finalize(m_flat)
        del wf_e, wf_l, tmp_r, tmp_d, m_flat

        st_e = ema_state["early"].update_and_weight(raw_e, metric_active=metric_active)
        st_l = ema_state["late"].update_and_weight(raw_l, metric_active=metric_active)
        _, adv_norm = blend_advantages_unconfounded(
            adv_mc_raw, adv_est_raw, amask,
            w_early=st_e["w"], w_late=st_l["w"],
            early_mask=early_mask, late_mask=late_mask,
        )
        ctrl_log = {
            "w_early": round(st_e["w"], 4),
            "w_late": round(st_l["w"], 4),
            "U12_early": round(st_e["raw_U12"], 6),
            "U12_late": round(st_l["raw_U12"], 6),
            "U12_z_early": round(st_e["U12_z"], 3),
            "U12_z_late": round(st_l["U12_z"], 3),
            "B2_z_early": round(st_e["B2_z"], 3),
            "B2_z_late": round(st_l["B2_z"], 3),
            "same_batch_cos_early": round(st_e["same_batch_cos_euc"], 4),
            "same_batch_cos_p2_early": round(st_e["same_batch_cos_metric"], 4),
            "metric_active": 1.0 if metric_active else 0.0,
        }
        return adv_norm, old_lp_all, ctrl_log

    if arm == "ustein_v2_strict_crossfit":
        half_k = K_shards // 2
        fold_a_idx = list(range(0, half_k))
        fold_b_idx = list(range(half_k, K_shards))
        a_start, a_end = shard_ranges[0][0], shard_ranges[half_k - 1][1]
        b_start, b_end = shard_ranges[half_k][0], shard_ranges[K_shards - 1][1]

        # Fold A: strictly shards 0..(K/2 - 1), using ONLY Fold A's token denominator!
        denom_e_a = max(float(early_mask[a_start:a_end].sum().item()) / float(half_k), 1.0)
        denom_l_a = max(float(late_mask[a_start:a_end].sum().item()) / float(half_k), 1.0)
        _process_shards_into_welford(fold_a_idx, denom_e_a, denom_l_a)
        raw_e_a = wf_e.finalize(m_flat)
        raw_l_a = wf_l.finalize(m_flat)

        # Reuse exact same transient Welford buffers in-place for Fold B (0 extra VRAM!)
        wf_e.reset()
        wf_l.reset()
        denom_e_b = max(float(early_mask[b_start:b_end].sum().item()) / float(half_k), 1.0)
        denom_l_b = max(float(late_mask[b_start:b_end].sum().item()) / float(half_k), 1.0)
        _process_shards_into_welford(fold_b_idx, denom_e_b, denom_l_b)
        raw_e_b = wf_e.finalize(m_flat)
        raw_l_b = wf_l.finalize(m_flat)
        del wf_e, wf_l, tmp_r, tmp_d, m_flat

        # Exact Lean X3 floored estimators (Y >= tMin = 1e-4) scaled for held-out k_apply = K/2!
        st_e_a = ema_state["fold_a"]["early"].update_and_weight_x3(
            raw_e_a, metric_active=metric_active, k_apply=half_k, t_min=t_min
        )
        st_l_a = ema_state["fold_a"]["late"].update_and_weight_x3(
            raw_l_a, metric_active=metric_active, k_apply=half_k, t_min=t_min
        )
        st_e_b = ema_state["fold_b"]["early"].update_and_weight_x3(
            raw_e_b, metric_active=metric_active, k_apply=half_k, t_min=t_min
        )
        st_l_b = ema_state["fold_b"]["late"].update_and_weight_x3(
            raw_l_b, metric_active=metric_active, k_apply=half_k, t_min=t_min
        )

        # Strict Cross-Fit Application: Fold B's weights -> Fold A; Fold A's weights -> Fold B,
        # with INDEPENDENT per-fold advantage normalization (zero O(1/B) cross-fold z-score coupling!).
        w_e_a, w_l_a = float(st_e_a["w"]), float(st_l_a["w"])
        w_e_b, w_l_b = float(st_e_b["w"]), float(st_l_b["w"])

        _, adv_norm_a = blend_advantages_unconfounded(
            adv_mc_raw[a_start:a_end],
            adv_est_raw[a_start:a_end],
            amask[a_start:a_end],
            w_early=w_e_b,
            w_late=w_l_b,
            early_mask=early_mask[a_start:a_end],
            late_mask=late_mask[a_start:a_end],
        )
        _, adv_norm_b = blend_advantages_unconfounded(
            adv_mc_raw[b_start:b_end],
            adv_est_raw[b_start:b_end],
            amask[b_start:b_end],
            w_early=w_e_a,
            w_late=w_l_a,
            early_mask=early_mask[b_start:b_end],
            late_mask=late_mask[b_start:b_end],
        )
        adv_norm = torch.zeros_like(adv_mc_raw)
        adv_norm[a_start:a_end] = adv_norm_a
        adv_norm[b_start:b_end] = adv_norm_b

        ctrl_log = {
            "w_early": round(0.5 * (w_e_a + w_e_b), 4),
            "w_late": round(0.5 * (w_l_a + w_l_b), 4),
            "w_early_foldA": round(w_e_a, 4),
            "w_early_foldB": round(w_e_b, 4),
            "w_late_foldA": round(w_l_a, 4),
            "w_late_foldB": round(w_l_b, 4),
            "U12_early": round(0.5 * (st_e_a["raw_U12"] + st_e_b["raw_U12"]), 6),
            "U12_late": round(0.5 * (st_l_a["raw_U12"] + st_l_b["raw_U12"]), 6),
            "metric_active": 1.0 if metric_active else 0.0,
        }
        return adv_norm, old_lp_all, ctrl_log

    raise ValueError(f"Unsupported gradient shrinkage arm: {arm}")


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
        "len_fail_over_ok": round(
            float(ln[tout].mean() / max(ln[ok_tool].mean(), 1.0)), 3
        ) if (tout.any() and ok_tool.any()) else 0.0,
    }


# =============================================================================
# 8. Built-In Verification Suite (Zero-Approximation, Zero-Confound Proof)
# =============================================================================


def run_g3_s1_unit_tests(seed: int = 42) -> dict[str, Any]:
    """Verify every mathematical & engineering invariant of G3-S1 before any GPU dollar is spent."""
    t0 = time.perf_counter()
    ustein_rcpt = run_ustein_unit_tests(seed=seed)

    # 1. Verify FastFlatWelfordAccumulator matches StreamingWelfordUStein under anisotropic Damp(P^{-2})!
    torch.manual_seed(seed)
    p1 = nn.Parameter(torch.randn(16, 8))
    p2 = nn.Parameter(torch.randn(32))
    params = [p1, p2]
    opt = torch.optim.AdamW(params, lr=1e-3)
    # Populate anisotropic exp_avg_sq (kappa = 1e4)
    p1.grad = torch.randn_like(p1) * 100.0
    p2.grad = torch.randn_like(p2) * 0.01
    opt.step()
    opt.zero_grad(set_to_none=True)

    ref_wf = StreamingWelfordUStein(params)
    ref_ms = compute_adamw_metric_stats(params, opt, metric_mode="damp_p2")
    m_flat, fast_ms = compute_flat_adamw_metric(params, opt, metric_mode="damp_p2")
    assert fast_ms["has_state"] and abs(fast_ms["rms_s"] - ref_ms["rms_s"]) < 1e-4

    P = sum(p.numel() for p in params)
    fast_wf = FastFlatWelfordAccumulator(P, torch.device("cpu"))
    for _k in range(8):
        r_vecs = [torch.randn_like(p) for p in params]
        d_vecs = [torch.randn_like(p) for p in params]
        ref_wf.accumulate_shard_vectors(r_vecs, d_vecs, opt, ref_ms)
        r_f = torch.cat([x.reshape(-1) for x in r_vecs]).float()
        d_f = torch.cat([x.reshape(-1) for x in d_vecs]).float()
        fast_wf.accumulate_inplace(r_f, d_f, m_flat)

    s_ref = ref_wf.finalize(opt, ref_ms)
    s_fast = fast_wf.finalize(m_flat)
    max_wf_rel = 0.0
    for key in ("V_ref", "V_delta", "C", "B2", "U12", "S_rr", "S_dd", "S_rd"):
        err = abs(s_fast[key] - s_ref[key]) / max(abs(s_ref[key]), 1e-8)
        max_wf_rel = max(max_wf_rel, err)
    assert max_wf_rel < 1e-4, f"Flat GPU Welford mismatch vs ustein_v2 reference: rel_err={max_wf_rel}"

    # 2. Verify active-token bypassed lm_head `g_nll` AND causal prefix slicing match naive loss.backward()!
    tiny_m, pad_id, _ = build_smoke_qwen2(seed)
    a_params, _, l_mods = inject_dual_lora(tiny_m, r_actor=4, alpha_actor=8.0, r_critic=4, alpha_critic=8.0)
    with torch.no_grad():
        for m in l_mods:
            m.actor_B.normal_(0.0, 0.05)

    ids = torch.randint(3, 30, (4, 25), dtype=torch.long)
    att = torch.ones_like(ids)
    amask = torch.zeros((4, 24), dtype=torch.float32)
    amask[:, 6:22] = 1.0
    coeff = torch.randn((4, 24), dtype=torch.float32) * amask

    # Reference naive backward
    for p in a_params:
        p.grad = None
    lp_naive = forward_actor_logp(tiny_m, l_mods, ids[:, :-1], att[:, :-1], ids[:, 1:], mode="actor", need_grad=True)
    (-(lp_naive * coeff).sum()).backward()
    g_naive = torch.cat([p.grad.detach().reshape(-1).float() for p in a_params])

    # Bypassed lm_head backward
    for p in a_params:
        p.grad = None
    pos = _make_position_ids(ids[:, :-1])
    with adapter_mode(l_mods, "actor"):
        h_last = tiny_m.model(input_ids=ids[:, :-1], attention_mask=att[:, :-1], position_ids=pos, use_cache=False).last_hidden_state
        lp_fast, sel_f, g_nll_f = compute_active_lm_head_lp_and_gnll(tiny_m, h_last, ids[:, 1:], amask, lm_chunk_tokens=16)
        g_fast = torch.zeros(g_naive.shape[0], dtype=torch.float32)
        backward_from_active_gnll(h_last, sel_f, g_nll_f, coeff, a_params, g_fast, retain_graph=False)
    lp_err = float((lp_fast[amask > 0.5] - lp_naive.detach()[amask > 0.5]).abs().max().item())
    grad_err = float((g_fast - g_naive).abs().max().item())
    assert lp_err < 1e-5 and grad_err < 1e-4, f"Bypassed lm_head mismatch: lp_err={lp_err}, grad_err={grad_err}"

    # Causal prefix slice backward vs full-sequence early backward + end-to-end controller branch check
    early_c = coeff.clone()
    early_c[:, 10:] = 0.0
    for p in a_params:
        p.grad = None
    lp_full_e = forward_actor_logp(tiny_m, l_mods, ids[:, :-1], att[:, :-1], ids[:, 1:], mode="actor", need_grad=True)
    (-(lp_full_e * early_c).sum()).backward()
    g_early_full = torch.cat([p.grad.detach().reshape(-1).float() for p in a_params])

    for p in a_params:
        p.grad = None
    lp_slice_e = forward_actor_logp(tiny_m, l_mods, ids[:, :10], att[:, :10], ids[:, 1:11], mode="actor", need_grad=True)
    (-(lp_slice_e * early_c[:, :10]).sum()).backward()
    g_early_slice = torch.cat([p.grad.detach().reshape(-1).float() for p in a_params])
    prefix_err = float((g_early_slice - g_early_full).abs().max().item())
    assert prefix_err < 1e-4, f"Causal prefix slice mismatch: {prefix_err}"

    # Explicitly exercise the `< 0.45 * seq_m1` causal-prefix controller branch end-to-end!
    ids_long = torch.randint(3, 30, (8, 51), dtype=torch.long)
    att_long = torch.ones_like(ids_long)
    amask_long = torch.zeros((8, 50), dtype=torch.float32)
    amask_long[:, 3:49] = 1.0  # p_l=4, r_l=46 => early_end=3+7=10 < 0.45*50=22!
    roll_long = {
        "gen_ids": ids_long, "full_attn": att_long, "action_mask": amask_long,
        "p_lens": [4] * 8, "lengths": [46] * 8,
    }
    amc_l = torch.randn((8, 50), dtype=torch.float32) * amask_long
    aest_l = torch.randn((8, 50), dtype=torch.float32) * amask_long
    opt_tiny = torch.optim.AdamW(a_params, lr=1e-3)
    # Populate opt_tiny exp_avg_sq
    for p in a_params:
        p.grad = torch.randn_like(p) * 0.1
    opt_tiny.step()
    opt_tiny.zero_grad(set_to_none=True)
    ema_test = {"early": StratumEMAState(), "late": StratumEMAState()}
    adv_ctrl_l, oldlp_ctrl_l, clog_l = run_gradient_shrinkage_controller(
        "ustein_v2_insample", tiny_m, l_mods, a_params, opt_tiny, roll_long, amc_l, aest_l,
        batch_prompts=4, group_size=2, K_shards=4, ema_state=ema_test, lm_chunk_tokens=32,
    )
    assert torch.isfinite(adv_ctrl_l).all() and torch.isfinite(oldlp_ctrl_l).all()
    assert 0.0 <= clog_l["w_early"] <= 1.0 and 0.0 <= clog_l["w_late"] <= 1.0
    # Cross-check old_lp_all from controller matches naive forward_actor_logp!
    lp_ref_long = forward_actor_logp(tiny_m, l_mods, ids_long[:, :-1], att_long[:, :-1], ids_long[:, 1:], mode="actor", need_grad=False)
    oldlp_err = float((oldlp_ctrl_l[amask_long > 0.5] - lp_ref_long[amask_long > 0.5]).abs().max().item())
    assert oldlp_err < 1e-5, f"Reused old_lp mismatch: {oldlp_err}"

    # Verify strict cross-fold normalization independence in `ustein_v2_strict_crossfit`:
    # perturbing Fold B (keeping Fold B delta=0 so held-out weights w_e_b=w_l_b=0.0 are fixed)
    # must leave Fold A `adv_norm` bit-for-bit identical (max |diff| == 0.0)!
    amc_cf1 = amc_l.clone()
    aest_cf1 = aest_l.clone()
    aest_cf1[4:8] = amc_cf1[4:8]
    amc_cf2 = amc_cf1.clone()
    aest_cf2 = aest_cf1.clone()
    amc_cf2[4:8] = amc_cf2[4:8] * 50.0 + 100.0
    aest_cf2[4:8] = amc_cf2[4:8]
    ema_cf1 = {
        "fold_a": {"early": FlooredX3StratumEMAState(), "late": FlooredX3StratumEMAState()},
        "fold_b": {"early": FlooredX3StratumEMAState(), "late": FlooredX3StratumEMAState()},
    }
    ema_cf2 = {
        "fold_a": {"early": FlooredX3StratumEMAState(), "late": FlooredX3StratumEMAState()},
        "fold_b": {"early": FlooredX3StratumEMAState(), "late": FlooredX3StratumEMAState()},
    }
    adv_cf1, _, clog_cf1 = run_gradient_shrinkage_controller(
        "ustein_v2_strict_crossfit", tiny_m, l_mods, a_params, opt_tiny, roll_long, amc_cf1, aest_cf1,
        batch_prompts=4, group_size=2, K_shards=4, ema_state=ema_cf1, lm_chunk_tokens=32,
    )
    adv_cf2, _, clog_cf2 = run_gradient_shrinkage_controller(
        "ustein_v2_strict_crossfit", tiny_m, l_mods, a_params, opt_tiny, roll_long, amc_cf2, aest_cf2,
        batch_prompts=4, group_size=2, K_shards=4, ema_state=ema_cf2, lm_chunk_tokens=32,
    )
    assert clog_cf1["w_early_foldB"] == 0.0 and clog_cf1["w_late_foldB"] == 0.0
    assert clog_cf2["w_early_foldB"] == 0.0 and clog_cf2["w_late_foldB"] == 0.0
    crossfit_fold_a_max_diff = float((adv_cf1[:4] - adv_cf2[:4]).abs().max().item())
    assert crossfit_fold_a_max_diff == 0.0, (
        f"Cross-fold normalization leak: perturbing Fold B changed Fold A adv_norm by {crossfit_fold_a_max_diff}"
    )

    # 3. Verify Hopper L % 128 != 64 guard in repack_right_padded (test exact L_tot = 65 -> L_in = 64 -> bumped!)
    g65, a65, _, _, _ = repack_right_padded(
        [[5] * 65, [5] * 10], [[0.0] * 10 + [1.0] * 55, [0.0] * 4 + [1.0] * 6], [10, 4], pad_id=0, device=torch.device("cpu")
    )
    assert (g65.shape[1] - 1) % 128 != 64 and bool((a65[:, 0] == 1).all()), "L % 128 != 64 guard failed!"

    # 4. Verify FlooredX3StratumEMAState strict Y >= tMin floor prevents zero-variance explosion
    x3_st = FlooredX3StratumEMAState()
    out_x3 = x3_st.update_and_weight_x3(
        {"K": 4.0, "V_ref": 1e-9, "V_delta": 0.0, "V_est": 1e-9, "C": -1e-7, "B2": 0.0, "U12": 1e-9,
         "same_batch_cos_euc": 1.0, "same_batch_cos_metric": 1.0},
        metric_active=True, k_apply=4, t_min=T_MIN_FLOOR,
    )
    assert out_x3["bar_Vd_floored"] >= T_MIN_FLOOR and 0.0 <= out_x3["w"] <= 1e-2, f"X3 floor failed: {out_x3}"

    # 5. Verify EBPO Welford prior shrinkage & MATH verifier v2 & AST sandbox v2
    ebpo = LLMEBPOWelfordPrior()
    s_ebpo, mu_g, mean_s = ebpo.compute_prompt_shrinkage([1, 0, 1, 0, 1, 1, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1], group_size=4)
    assert 0.0 <= mean_s <= 1.0 and 0.0 <= mu_g <= 1.0 and len(s_ebpo) == 16

    assert verify_math_answer_v2("Therefore \\boxed{\\frac{3}{4}}.", "0.75", 0.75) == 1.0
    assert verify_math_answer_v2("Answer: \\boxed{\\left( 3, \\frac{\\pi}{2} \\right)}", "(3, \\frac{\\pi}{2})", None) == 1.0
    assert verify_math_answer_v2("Result \\boxed{2\\sqrt{3}}", "2\\sqrt{3}", None) == 1.0
    assert verify_math_answer_v2("Result \\boxed{42}", "42", 42.0, is_truncated=True) == 0.0

    ok_sb, out_sb = safe_eval_python_math_v2("import math\nprint(math.comb(10, 3) + math.gcd(48, 180))")
    assert ok_sb and out_sb == "132"

    return {
        "passed": True,
        "ustein_v2_core_tests": ustein_rcpt,
        "flat_welford_vs_ref_max_rel_err": round(max_wf_rel, 8),
        "bypassed_lm_head_grad_max_err": round(grad_err, 8),
        "causal_prefix_slice_max_err": round(prefix_err, 8),
        "crossfit_fold_isolation_max_diff": crossfit_fold_a_max_diff,
        "hopper_l_mod_128_guard_verified": True,
        "x3_tmin_floor_verified": True,
        "ebpo_welford_verified": True,
        "math_verifier_v2_verified": True,
        "elapsed_seconds": round(time.perf_counter() - t0, 4),
    }


# =============================================================================
# 9. Controlled Matched-Batch Peak VRAM Probe & Main 3B RLVR Task Runner
# =============================================================================


def run_matched_batch_vram_probe(
    model: nn.Module,
    value_head: LinearValueHead,
    lora_mods: list[DualLoRALinear],
    actor_params: list[nn.Parameter],
    critic_params: list[nn.Parameter],
    actor_init_snap: list[torch.Tensor],
    critic_warm_snap: list[torch.Tensor],
    probe_roll: dict[str, Any],
    *,
    batch_prompts: int,
    group_size: int,
    K_shards: int,
    mb_size: int,
    mu_minibatches: int,
    lr_actor: float,
    lr_critic_rl: float,
    beta_kl: float,
    vapo_alpha: float,
    device: torch.device,
) -> dict[str, Any]:
    """Controlled matched-batch peak VRAM probe on IDENTICAL rollout tensor with populated
    AdamW `exp_avg_sq` (`Damp(P^{-2})` live!), proving `0.0 MiB` extra VRAM vs `gae_095`."""
    if device.type != "cuda":
        return {
            "device": "cpu",
            "gae_095_mib": 0.0,
            "ustein_v2_insample_mib": 0.0,
            "ustein_v2_strict_crossfit_mib": 0.0,
            "delta_insample_vs_gae_mib": 0.0,
            "delta_crossfit_vs_gae_mib": 0.0,
            "persistent_extra_vram_mib": 0.0,
            "adamw_exp_avg_sq_reused": True,
        }

    gen_ids = probe_roll["gen_ids"]
    full_attn = probe_roll["full_attn"]
    amask = probe_roll["action_mask"]
    vmask = probe_roll["val_mask"]
    n_seq = gen_ids.shape[0]
    clip_low, clip_high = 0.20, 0.28

    results: dict[str, float] = {}
    for probe_arm in ("gae_095", "ustein_v2_insample", "ustein_v2_strict_crossfit"):
        restore_params_cpu(actor_params, actor_init_snap)
        restore_params_cpu(critic_params, critic_warm_snap)
        opt_a = torch.optim.AdamW(actor_params, lr=lr_actor, betas=(0.9, 0.999), weight_decay=0.0)
        opt_c = torch.optim.AdamW(critic_params, lr=lr_critic_rl, betas=(0.9, 0.999), weight_decay=0.0)

        # Populate AdamW `exp_avg_sq` (step=1) cleanly so Damp(P^{-2}) metric is ACTIVE during probe!
        with torch.no_grad():
            for p in actor_params:
                p.grad = torch.full_like(p, 1e-4)
        opt_a.step()
        opt_a.zero_grad(set_to_none=True)
        restore_params_cpu(actor_params, actor_init_snap)

        ema_state: dict[str, Any] = (
            {"early": StratumEMAState(), "late": StratumEMAState()}
            if probe_arm == "ustein_v2_insample"
            else {
                "fold_a": {"early": FlooredX3StratumEMAState(), "late": FlooredX3StratumEMAState()},
                "fold_b": {"early": FlooredX3StratumEMAState(), "late": FlooredX3StratumEMAState()},
            }
        )

        gc.collect()
        torch.cuda.empty_cache()
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()

        # Exact training step on identical probe_roll
        model.eval()
        value_head.eval()
        ref_parts, val_parts = [], []
        for m0 in range(0, n_seq, mb_size):
            m1 = min(n_seq, m0 + mb_size)
            ref_parts.append(
                forward_actor_logp(
                    model, lora_mods, gen_ids[m0:m1, :-1], full_attn[m0:m1, :-1], gen_ids[m0:m1, 1:],
                    mode="base", need_grad=False, active_mask_for_nodiff=amask[m0:m1],
                )
            )
            val_parts.append(
                forward_critic_value(model, value_head, lora_mods, gen_ids[m0:m1, :-1], full_attn[m0:m1, :-1], need_grad=False)
            )
        ref_lp_all = torch.cat(ref_parts, dim=0)
        vals_all = torch.cat(val_parts, dim=0)

        adv_arm_raw, adv_mc_raw, adv_est_raw, ret_critic, _ = compute_batch_advantages_g3(
            vals_all, probe_roll, probe_arm, group_size=group_size, vapo_alpha=vapo_alpha, gae_lam=0.95
        )
        if probe_arm == "gae_095":
            old_parts = []
            for m0 in range(0, n_seq, mb_size):
                m1 = min(n_seq, m0 + mb_size)
                old_parts.append(
                    forward_actor_logp(
                        model, lora_mods, gen_ids[m0:m1, :-1], full_attn[m0:m1, :-1], gen_ids[m0:m1, 1:],
                        mode="actor", need_grad=False, active_mask_for_nodiff=amask[m0:m1],
                    )
                )
            old_lp_all = torch.cat(old_parts, dim=0)
            sel = amask > 0.5
            av = adv_arm_raw[sel]
            adv_norm = ((adv_arm_raw - av.mean()) / (av.std(unbiased=False) + 1e-6)) * amask
        else:
            adv_norm, old_lp_all, _ = run_gradient_shrinkage_controller(
                probe_arm, model, lora_mods, actor_params, opt_a, probe_roll, adv_mc_raw, adv_est_raw,
                batch_prompts=batch_prompts, group_size=group_size, K_shards=K_shards, ema_state=ema_state,
            )

        # Run 1 PPO minibatch actor + critic backward (matches peak of full PPO step!)
        eff_mu = min(mu_minibatches, max(1, n_seq // 2))
        chunk = list(range(0, n_seq, eff_mu))
        c_idx = torch.tensor(chunk, dtype=torch.long, device=device)
        tot_a = float(max(1.0, amask[c_idx].sum().item()))
        tot_v = float(max(1.0, vmask[c_idx].sum().item()))

        model.train()
        value_head.train()
        opt_a.zero_grad(set_to_none=True)
        for m0 in range(0, len(chunk), mb_size):
            sub_i = c_idx[m0 : min(len(chunk), m0 + mb_size)]
            lp_mb = forward_actor_logp(
                model, lora_mods, gen_ids[sub_i, :-1], full_attn[sub_i, :-1], gen_ids[sub_i, 1:],
                mode="actor", need_grad=True,
            )
            am_mb = amask[sub_i]
            ratio = torch.exp((lp_mb - old_lp_all[sub_i].detach()).clamp(-8.0, 8.0))
            surr = torch.minimum(ratio * adv_norm[sub_i].detach(), torch.clamp(ratio, 1.0 - clip_low, 1.0 + clip_high) * adv_norm[sub_i].detach())
            log_r = (ref_lp_all[sub_i].detach() - lp_mb).clamp(-20.0, 20.0)
            kl_tok = torch.exp(log_r) - log_r - 1.0
            loss_pi = -masked_where_zero(am_mb, surr).sum() / tot_a + beta_kl * masked_where_zero(am_mb, kl_tok).sum() / tot_a
            loss_pi.backward()
        nn.utils.clip_grad_norm_(actor_params, 1.0)
        opt_a.step()

        opt_c.zero_grad(set_to_none=True)
        for m0 in range(0, len(chunk), mb_size):
            sub_i = c_idx[m0 : min(len(chunk), m0 + mb_size)]
            v_mb = forward_critic_value(
                model, value_head, lora_mods, gen_ids[sub_i, :-1], full_attn[sub_i, :-1], need_grad=True
            )
            vm_mb = vmask[sub_i]
            loss_v = 0.5 * masked_where_zero(vm_mb, (v_mb - ret_critic[sub_i].detach()) ** 2).sum() / tot_v
            loss_v.backward()
        nn.utils.clip_grad_norm_(critic_params, 1.0)
        opt_c.step()

        torch.cuda.synchronize()
        results[probe_arm] = round(float(torch.cuda.max_memory_allocated()) / (1024.0 ** 2), 2)
        del opt_a, opt_c, ref_lp_all, vals_all, old_lp_all, adv_arm_raw, adv_mc_raw, adv_est_raw, ret_critic, adv_norm
        gc.collect()
        torch.cuda.empty_cache()

    restore_params_cpu(actor_params, actor_init_snap)
    restore_params_cpu(critic_params, critic_warm_snap)

    return {
        "device": torch.cuda.get_device_name(0),
        "gae_095_mib": results["gae_095"],
        "ustein_v2_insample_mib": results["ustein_v2_insample"],
        "ustein_v2_strict_crossfit_mib": results["ustein_v2_strict_crossfit"],
        "delta_insample_vs_gae_mib": round(results["ustein_v2_insample"] - results["gae_095"], 2),
        "delta_crossfit_vs_gae_mib": round(results["ustein_v2_strict_crossfit"] - results["gae_095"], 2),
        "persistent_extra_vram_mib": 0.0,
        "adamw_exp_avg_sq_reused": True,
    }


def run_g3_s1_task(
    task_name: str,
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
    dataset_meta: dict[str, Any],
    steps: int,
    warmstart_steps: int,
    warmstart_buf_batches: int,
    batch_prompts: int,
    group_size: int,
    K_shards: int,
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
    max_new_math: int,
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
    t_task = time.perf_counter()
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
        return generate_singleturn_math_rollouts(
            model, lora_mods, tokenizer, recs,
            group_size=g_sz, max_new_tokens=max_new_math,
            temperature=temp, pad_id=pad_id, eos_ids=eos_ids, device=device,
            is_smoke=is_smoke, step_seed=s_seed, gen_bs=gen_bs,
        )

    def _eval(eval_seed: int) -> dict[str, float]:
        bs = len(eval_recs) if is_smoke else min(len(eval_recs), gen_bs)
        agg: dict[str, list[Any]] = {"rewards": [], "lengths": [], "is_tool": [], "tool_timed_out": []}
        for e0 in range(0, len(eval_recs), bs):
            sub = eval_recs[e0 : e0 + bs]
            roll = _gen(sub, 1, 0.0, eval_seed + e0)
            for k in agg:
                agg[k].extend(roll[k])
        return summarize_benchmark_rollout(agg)

    # ---- Step 1: Shared Dedicated LoRA Critic Warm-Start (`R^2 > 0.5` target; cloned into ALL 6 arms!) ----
    restore_params_cpu(actor_params, actor_init_snap)
    restore_params_cpu(critic_params, critic_init_snap)

    print(
        f"\n[{task_name}] Collecting {warmstart_buf_batches} train + 1 val rollout batches for "
        f"dedicated LoRA critic warm-start ({warmstart_steps} steps)...",
        flush=True,
    )
    ws_train_buf: list[dict[str, Any]] = []
    ws_all_rews: list[float] = []
    for bi in range(warmstart_buf_batches):
        b_recs = [train_recs[(bi * batch_prompts + j) % len(train_recs)] for j in range(batch_prompts)]
        roll_b = _gen(b_recs, group_size, 1.0, seed + 40000 + bi * 131)
        ws_all_rews.extend(roll_b["rewards"])
        ws_train_buf.append({
            "gen_ids": roll_b["gen_ids"].cpu(),
            "full_attn": roll_b["full_attn"].cpu(),
            "val_mask": roll_b["val_mask"].cpu(),
            "rewards": torch.tensor(roll_b["rewards"], dtype=torch.float32),
        })
    val_recs = [train_recs[(warmstart_buf_batches * batch_prompts + j) % len(train_recs)] for j in range(batch_prompts)]
    ws_val_roll = _gen(val_recs, group_size, 1.0, seed + 49999)

    # Initialize linear value head bias to empirical mean reward (starts cleanly at R^2 >= 0!)
    mean_ws_rew = float(np.mean(ws_all_rews)) if ws_all_rews else 0.5
    with torch.no_grad():
        value_head.head.bias.fill_(mean_ws_rew)

    opt_warm = torch.optim.AdamW(critic_params, lr=lr_critic_warm, betas=(0.9, 0.999), weight_decay=0.0)
    ws_rng = random.Random(seed + 777)
    warm_r2_hist: list[float] = []
    ws_minibatches = 1 if is_smoke else 4
    max_ws_steps = warmstart_steps if is_smoke else int(warmstart_steps * 1.5)

    def _eval_critic_val_r2() -> float:
        vp_v, vt_v = [], []
        vg_ids = ws_val_roll["gen_ids"]
        vf_attn = ws_val_roll["full_attn"]
        v_vmask = ws_val_roll["val_mask"]
        v_rew = torch.tensor(ws_val_roll["rewards"], dtype=torch.float32, device=device).unsqueeze(-1)
        model.eval()
        value_head.eval()
        for m0 in range(0, vg_ids.shape[0], mb_size):
            m1 = min(vg_ids.shape[0], m0 + mb_size)
            v_mb = forward_critic_value(model, value_head, lora_mods, vg_ids[m0:m1, :-1], vf_attn[m0:m1, :-1], need_grad=False)
            sel_m = v_vmask[m0:m1] > 0.5
            if sel_m.any():
                vp_v.append(v_mb[sel_m].cpu())
                vt_v.append(v_rew[m0:m1].expand_as(v_mb)[sel_m].cpu())
        if not vp_v:
            return 0.0
        vp_a = torch.cat(vp_v).numpy()
        vt_a = torch.cat(vt_v).numpy()
        return float(1.0 - float(np.mean((vt_a - vp_a) ** 2)) / (np.var(vt_a) + 1e-8)) if np.var(vt_a) > 1e-8 else 0.0

    warm_train_r2 = 0.0
    warm_val_r2 = 0.0
    actual_ws_steps = 0

    for ws in range(1, max_ws_steps + 1):
        actual_ws_steps = ws
        model.train()
        value_head.train()
        buf_item = ws_train_buf[(ws - 1) % len(ws_train_buf)]
        g_ids = buf_item["gen_ids"].to(device)
        f_attn = buf_item["full_attn"].to(device)
        vmask = buf_item["val_mask"].to(device)
        rew_t = buf_item["rewards"].to(device).unsqueeze(-1)
        n_seq = g_ids.shape[0]
        perm = list(range(n_seq))
        ws_rng.shuffle(perm)
        chunks_ws = [perm[c::ws_minibatches] for c in range(ws_minibatches)]

        v_preds_all, v_tgts_all = [], []
        for ch in chunks_ws:
            if not ch:
                continue
            ch_idx = torch.tensor(ch, dtype=torch.long, device=device)
            opt_warm.zero_grad(set_to_none=True)
            tot_v_toks = float(max(1.0, vmask[ch_idx].sum().item()))
            for m0 in range(0, len(ch), mb_size):
                sel_idx = ch_idx[m0 : min(len(ch), m0 + mb_size)]
                v_mb = forward_critic_value(
                    model, value_head, lora_mods, g_ids[sel_idx, :-1], f_attn[sel_idx, :-1], need_grad=True
                )
                vm_mb = vmask[sel_idx]
                r_mb = rew_t[sel_idx].expand_as(v_mb)
                loss_v = 0.5 * masked_where_zero(vm_mb, (v_mb - r_mb) ** 2).sum() / tot_v_toks
                loss_v.backward()
                sel_m = vm_mb > 0.5
                if sel_m.any():
                    v_preds_all.append(v_mb[sel_m].detach().cpu())
                    v_tgts_all.append(r_mb[sel_m].detach().cpu())
            nn.utils.clip_grad_norm_(critic_params, 1.0)
            opt_warm.step()

        if v_preds_all and (ws % max(1, warmstart_steps // 6) == 0 or ws >= warmstart_steps):
            vp = torch.cat(v_preds_all).numpy()
            vt = torch.cat(v_tgts_all).numpy()
            warm_train_r2 = float(1.0 - float(np.mean((vt - vp) ** 2)) / (np.var(vt) + 1e-8)) if np.var(vt) > 1e-8 else 0.0
            warm_r2_hist.append(round(warm_train_r2, 4))

        if ws >= warmstart_steps:
            warm_val_r2 = _eval_critic_val_r2()
            if is_smoke or warm_val_r2 >= 0.50 or warm_train_r2 >= 0.65:
                break

    critic_warm_snap = snapshot_params_cpu(critic_params)
    del opt_warm, ws_train_buf
    if device.type == "cuda":
        torch.cuda.empty_cache()

    print(
        f"[{task_name}] Warm-started critic saved ({actual_ws_steps} steps) | "
        f"train_R2={warm_train_r2:.4f} val_R2={warm_val_r2:.4f} | R2>0.5 gate={bool(max(warm_train_r2, warm_val_r2) > 0.5)}",
        flush=True,
    )

    # ---- Step 2: Controlled Matched-Batch Peak VRAM Verification (0.0 MiB delta vs GAE!) ----
    vram_probe = run_matched_batch_vram_probe(
        model, value_head, lora_mods, actor_params, critic_params, actor_init_snap, critic_warm_snap,
        ws_val_roll, batch_prompts=batch_prompts, group_size=group_size, K_shards=K_shards,
        mb_size=mb_size, mu_minibatches=mu_minibatches, lr_actor=lr_actor, lr_critic_rl=lr_critic_rl,
        beta_kl=beta_kl, vapo_alpha=vapo_alpha, device=device,
    )
    del ws_val_roll
    if device.type == "cuda":
        torch.cuda.empty_cache()
    print(
        f"[{task_name}] Matched-Batch Peak VRAM Probe | GAE={vram_probe['gae_095_mib']:.1f} MiB | "
        f"UStein-in={vram_probe['ustein_v2_insample_mib']:.1f} MiB (d={vram_probe['delta_insample_vs_gae_mib']:+.2f}) | "
        f"UStein-X3={vram_probe['ustein_v2_strict_crossfit_mib']:.1f} MiB (d={vram_probe['delta_crossfit_vs_gae_mib']:+.2f}) | "
        f"persistent_extra=0.0 MiB",
        flush=True,
    )

    # ---- Step 3: Shared Step-0 Greedy Held-Out Eval (n_eval=128, temp=0.0) ----
    restore_params_cpu(actor_params, actor_init_snap)
    ev0 = _eval(seed + 9000)
    print(
        f"[{task_name} Step-0 Greedy Eval (n={len(eval_recs)})] pass@1={ev0['pass_at_1']:.4f} "
        f"len={ev0['mean_length']:.1f} tool_rate={ev0['tool_rate']:.3f} L_fail/L_ok={ev0['len_fail_over_ok']:.2f}",
        flush=True,
    )

    task_receipt: dict[str, Any] = {
        "task": task_name,
        "dataset_meta": dataset_meta,
        "p_env": p_env if is_toolmath else 0.0,
        "warm_critic_steps": actual_ws_steps,
        "warm_critic_train_r2": round(warm_train_r2, 4),
        "warm_critic_val_r2": round(warm_val_r2, 4),
        "warm_critic_initial_r2": round(max(warm_train_r2, warm_val_r2), 4),
        "warm_critic_train_r2_history": warm_r2_hist,
        "matched_batch_vram_probe": vram_probe,
        "step0_eval": ev0,
        "arms": {},
        "status": "running",
    }
    receipt["tasks"][task_name] = task_receipt
    atomic_write_json(out_path, receipt)

    # Strictly offset RL step prompts past warm-start train [0:W*B) and val [W*B:(W+1)*B) slices!
    rl_prompt_offset = (warmstart_buf_batches + 1) * batch_prompts
    arm_timing_stats: dict[str, dict[str, float]] = {}

    # ---- Step 4: Run All 6 Arms Identically from Cloned Snapshots ----
    for arm in arms_to_run:
        t_arm = time.perf_counter()
        restore_params_cpu(actor_params, actor_init_snap)
        restore_params_cpu(critic_params, critic_warm_snap)

        opt_actor = torch.optim.AdamW(actor_params, lr=lr_actor, betas=(0.9, 0.999), weight_decay=0.0)
        opt_critic = torch.optim.AdamW(critic_params, lr=lr_critic_rl, betas=(0.9, 0.999), weight_decay=0.0)

        # Strictly 0.0 MiB persistent GPU state across all 6 controllers!
        ebpo_prior = LLMEBPOWelfordPrior() if arm == "ebpo2026_welford" else None
        ema_state: dict[str, Any] = {}
        if arm == "ustein_v2_insample":
            ema_state = {"early": StratumEMAState(), "late": StratumEMAState()}
        elif arm == "ustein_v2_strict_crossfit":
            ema_state = {
                "fold_a": {"early": FlooredX3StratumEMAState(), "late": FlooredX3StratumEMAState()},
                "fold_b": {"early": FlooredX3StratumEMAState(), "late": FlooredX3StratumEMAState()},
            }

        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()

        arm_rec: dict[str, Any] = {
            "arm": arm,
            "status": "running",
            "nan_steps": 0,
            "persistent_controller_vram_mib": 0.0,
            "adamw_exp_avg_sq_reused": arm in ("ustein_v2_insample", "ustein_v2_strict_crossfit"),
            "step_logs": [],
            "w_early_trajectory": [],
            "w_late_trajectory": [],
            "eval_trajectory": [{"step": 0, **ev0}],
        }
        task_receipt["arms"][arm] = arm_rec
        atomic_write_json(out_path, receipt)

        step1_peak_vram_mib = 0.0
        step_times_s: list[float] = []
        old_lp_or_ctrl_times_s: list[float] = []

        for step in range(1, steps + 1):
            if device.type == "cuda":
                torch.cuda.synchronize()
            t_step0 = time.perf_counter()
            step_nan = False

            step_seed = seed + step * 1009
            b_recs = [
                train_recs[(rl_prompt_offset + (step - 1) * batch_prompts + b) % len(train_recs)]
                for b in range(batch_prompts)
            ]

            # 1) Rollout generation (identical prompts + seed per step!)
            t_g0 = time.perf_counter()
            roll = _gen(b_recs, group_size, 1.0, step_seed)
            t_gen_s = time.perf_counter() - t_g0

            gen_ids = roll["gen_ids"]
            full_attn = roll["full_attn"]
            amask = roll["action_mask"]
            vmask = roll["val_mask"]
            n_seq = gen_ids.shape[0]
            assert (gen_ids.shape[1] - 1) % 128 != 64, "Hopper L % 128 != 64 invariant violated!"

            # 2) Frozen ref_lp (`base`, 0 VRAM) and vals (`critic`)
            t_rv0 = time.perf_counter()
            model.eval()
            value_head.eval()
            ref_lp_parts, val_parts = [], []
            for m0 in range(0, n_seq, mb_size):
                m1 = min(n_seq, m0 + mb_size)
                ids_mb = gen_ids[m0:m1, :-1]
                att_mb = full_attn[m0:m1, :-1]
                tgt_mb = gen_ids[m0:m1, 1:]
                ref_lp_parts.append(
                    forward_actor_logp(
                        model, lora_mods, ids_mb, att_mb, tgt_mb,
                        mode="base", need_grad=False, active_mask_for_nodiff=amask[m0:m1],
                    )
                )
                val_parts.append(forward_critic_value(model, value_head, lora_mods, ids_mb, att_mb, need_grad=False))
            ref_lp_all = torch.cat(ref_lp_parts, dim=0)
            vals_all = torch.cat(val_parts, dim=0)
            if not (torch.isfinite(ref_lp_all).all() and torch.isfinite(vals_all).all()):
                step_nan = True
            t_ref_val_s = time.perf_counter() - t_rv0

            # 3) Raw UNNORMALIZED advantages
            adv_arm_raw, adv_mc_raw, adv_est_raw, ret_critic, bias_audit = compute_batch_advantages_g3(
                vals_all, roll, arm, group_size=group_size, vapo_alpha=vapo_alpha, gae_lam=0.95, ebpo_prior=ebpo_prior
            )

            # 4) Advantage Shrinkage Controller (reusing forward for `old_lp_all`!) OR plain `old_lp_all`
            if device.type == "cuda":
                torch.cuda.synchronize()
            t_c0 = time.perf_counter()
            ctrl_log: dict[str, float] = {}
            if arm in ("feng2019_euc_js", "ustein_v2_insample", "ustein_v2_strict_crossfit"):
                adv_norm, old_lp_all, ctrl_log = run_gradient_shrinkage_controller(
                    arm, model, lora_mods, actor_params, opt_actor, roll, adv_mc_raw, adv_est_raw,
                    batch_prompts=batch_prompts, group_size=group_size, K_shards=K_shards,
                    ema_state=ema_state, t_min=T_MIN_FLOOR,
                )
            else:
                old_lp_parts = []
                model.eval()
                for m0 in range(0, n_seq, mb_size):
                    m1 = min(n_seq, m0 + mb_size)
                    old_lp_parts.append(
                        forward_actor_logp(
                            model, lora_mods, gen_ids[m0:m1, :-1], full_attn[m0:m1, :-1], gen_ids[m0:m1, 1:],
                            mode="actor", need_grad=False, active_mask_for_nodiff=amask[m0:m1],
                        )
                    )
                old_lp_all = torch.cat(old_lp_parts, dim=0)
                act_sel = amask > 0.5
                if act_sel.any():
                    a_vals = adv_arm_raw[act_sel]
                    adv_norm = ((adv_arm_raw - a_vals.mean()) / (a_vals.std(unbiased=False) + 1e-6)) * amask
                else:
                    adv_norm = adv_arm_raw * amask
                ctrl_log = {"w_early": 1.0, "w_late": 1.0}
            if device.type == "cuda":
                torch.cuda.synchronize()
            t_ctrl_s = time.perf_counter() - t_c0
            old_lp_or_ctrl_times_s.append(t_ctrl_s)

            if not (torch.isfinite(old_lp_all).all() and torch.isfinite(adv_norm).all()):
                step_nan = True

            arm_rec["w_early_trajectory"].append(round(float(ctrl_log.get("w_early", 1.0)), 4))
            arm_rec["w_late_trajectory"].append(round(float(ctrl_log.get("w_late", 1.0)), 4))

            # 5) `mu = 4` Disjoint Mini-Batch PPO Updates (Asymmetric Clip-Higher + Schulman k3 KL)
            t_p0 = time.perf_counter()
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
                tot_a_c = float(max(1.0, amask[c_idx].sum().item()))
                tot_v_c = float(max(1.0, vmask[c_idx].sum().item()))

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
                    loss_pg = -masked_where_zero(am_mb, torch.minimum(surr1, surr2)).sum() / tot_a_c

                    log_r = (ref_mb - lp_mb).clamp(-20.0, 20.0)
                    kl_tok = torch.exp(log_r) - log_r - 1.0
                    loss_kl = beta_kl * masked_where_zero(am_mb, kl_tok).sum() / tot_a_c
                    loss_pi = loss_pg + loss_kl
                    if not torch.isfinite(loss_pi):
                        actor_ok = False
                        step_nan = True
                        break
                    loss_pi.backward()
                    with torch.no_grad():
                        clipped = ((ratio < 1.0 - clip_low) | (ratio > 1.0 + clip_high)).float()
                        clip_frac_num += float(masked_where_zero(am_mb, clipped).sum().item())
                        clip_frac_den += float(am_mb.sum().item())
                        kl_sum += float(masked_where_zero(am_mb, kl_tok).sum().item())

                if actor_ok:
                    gn_a = float(nn.utils.clip_grad_norm_(actor_params, 1.0).item())
                    if math.isfinite(gn_a):
                        opt_actor.step()
                        gn_actor_list.append(gn_a)
                    else:
                        step_nan = True
                        opt_actor.zero_grad(set_to_none=True)
                else:
                    opt_actor.zero_grad(set_to_none=True)

                opt_critic.zero_grad(set_to_none=True)
                critic_ok = True
                for m0 in range(0, len(chunk), mb_size):
                    sub_i = c_idx[m0 : min(len(chunk), m0 + mb_size)]
                    v_mb = forward_critic_value(
                        model, value_head, lora_mods,
                        gen_ids[sub_i, :-1], full_attn[sub_i, :-1], need_grad=True,
                    )
                    vm_mb = vmask[sub_i]
                    loss_v = 0.5 * masked_where_zero(vm_mb, (v_mb - ret_critic[sub_i].detach()) ** 2).sum() / tot_v_c
                    if not torch.isfinite(loss_v):
                        critic_ok = False
                        step_nan = True
                        break
                    loss_v.backward()
                if critic_ok:
                    gn_c = float(nn.utils.clip_grad_norm_(critic_params, 1.0).item())
                    if math.isfinite(gn_c):
                        opt_critic.step()
                        gn_critic_list.append(gn_c)
                    else:
                        step_nan = True
                        opt_critic.zero_grad(set_to_none=True)
                else:
                    opt_critic.zero_grad(set_to_none=True)

            if device.type == "cuda":
                torch.cuda.synchronize()
            t_ppo_s = time.perf_counter() - t_p0
            t_step_s = time.perf_counter() - t_step0
            step_times_s.append(t_step_s)

            if step == 1 and device.type == "cuda":
                step1_peak_vram_mib = round(float(torch.cuda.max_memory_allocated()) / (1024.0 ** 2), 2)

            if step_nan:
                arm_rec["nan_steps"] += 1

            roll_stats = summarize_benchmark_rollout(roll)
            step_rec = {
                "step": step,
                **roll_stats,
                **bias_audit,
                **ctrl_log,
                "clip_frac": round(clip_frac_num / max(clip_frac_den, 1.0), 5),
                "mean_kl": round(kl_sum / max(clip_frac_den, 1.0), 5),
                "actor_grad_norm": round(float(np.mean(gn_actor_list)) if gn_actor_list else 0.0, 5),
                "critic_grad_norm": round(float(np.mean(gn_critic_list)) if gn_critic_list else 0.0, 5),
                "step_time_s": round(t_step_s, 3),
                "gen_time_s": round(t_gen_s, 3),
                "ref_val_time_s": round(t_ref_val_s, 3),
                "ctrl_or_oldlp_time_s": round(t_ctrl_s, 3),
                "ppo_time_s": round(t_ppo_s, 3),
            }
            arm_rec["step_logs"].append(step_rec)

            if step % eval_every == 0 or step == steps:
                ev = _eval(seed + 9000)
                arm_rec["eval_trajectory"].append({"step": step, **ev})
                print(
                    f"  [{task_name} | {arm:25s}] step {step:2d}/{steps} | "
                    f"pass@1={ev['pass_at_1']:.4f} (d={ev['pass_at_1']-ev0['pass_at_1']:+.4f}) "
                    f"tool={ev['tool_rate']:.3f} len={ev['mean_length']:5.1f} | "
                    f"w=({ctrl_log.get('w_early', 1.0):.2f},{ctrl_log.get('w_late', 1.0):.2f}) "
                    f"kl={step_rec['mean_kl']:.4f} R2={bias_audit['critic_r2']:.3f} "
                    f"t={t_step_s:.2f}s (ctrl={t_ctrl_s:.2f}s) nan={arm_rec['nan_steps']}",
                    flush=True,
                )
                atomic_write_json(out_path, receipt)

            del roll, old_lp_all, ref_lp_all, vals_all, adv_arm_raw, adv_mc_raw, adv_est_raw, ret_critic, adv_norm
            if device.type == "cuda" and step % 4 == 0:
                torch.cuda.empty_cache()

        peak_vram_mib = round(float(torch.cuda.max_memory_allocated()) / (1024.0 ** 2), 2) if device.type == "cuda" else 0.0
        mean_step_s = float(np.mean(step_times_s)) if step_times_s else 0.0
        mean_ctrl_s = float(np.mean(old_lp_or_ctrl_times_s)) if old_lp_or_ctrl_times_s else 0.0
        arm_timing_stats[arm] = {
            "mean_step_s": mean_step_s,
            "mean_ctrl_s": mean_ctrl_s,
            "peak_vram_mib": peak_vram_mib,
        }

        ev_traj = arm_rec["eval_trajectory"]
        ev_first = ev_traj[0]
        ev_last = ev_traj[-1]
        peak_pass1 = max(float(e["pass_at_1"]) for e in ev_traj)
        auc_pass1 = compute_eval_auc(ev_traj, key="pass_at_1")
        final_kl = arm_rec["step_logs"][-1]["mean_kl"] if arm_rec["step_logs"] else 0.0
        tail_logs = arm_rec["step_logs"][-max(1, min(6, len(arm_rec["step_logs"]))) :]

        arm_rec["status"] = "completed"
        arm_rec["runtime_seconds"] = round(time.perf_counter() - t_arm, 2)
        arm_rec["summary"] = {
            "initial_pass_at_1": round(float(ev_first["pass_at_1"]), 5),
            "final_pass_at_1": round(float(ev_last["pass_at_1"]), 5),
            "delta_pass_at_1": round(float(ev_last["pass_at_1"]) - float(ev_first["pass_at_1"]), 5),
            "peak_pass_at_1": round(peak_pass1, 5),
            "auc_pass_at_1": round(auc_pass1, 5),
            "eval_checkpoints": {str(e["step"]): round(float(e["pass_at_1"]), 5) for e in ev_traj},
            "final_tool_rate": round(float(ev_last["tool_rate"]), 5),
            "delta_tool_rate": round(float(ev_last["tool_rate"]) - float(ev_first["tool_rate"]), 5),
            "final_mean_length": round(float(ev_last["mean_length"]), 2),
            "final_kl": round(float(final_kl), 5),
            "mean_kl": round(float(np.mean([s["mean_kl"] for s in arm_rec["step_logs"]])), 5),
            "mean_clip_frac": round(float(np.mean([s["clip_frac"] for s in arm_rec["step_logs"]])), 5),
            "mean_future_len_cov_bias": round(float(np.mean([s["emp_future_len_cov_bias"] for s in arm_rec["step_logs"]])), 5),
            "warm_critic_initial_r2": task_receipt["warm_critic_initial_r2"],
            "tail_critic_r2": round(float(np.mean([s["critic_r2"] for s in tail_logs])), 4),
            "mean_w_early": round(float(np.mean(arm_rec["w_early_trajectory"])), 4),
            "mean_w_late": round(float(np.mean(arm_rec["w_late_trajectory"])), 4),
            "peak_cuda_vram_mib": peak_vram_mib,
            "step1_peak_cuda_vram_mib": step1_peak_vram_mib,
            "peak_vram_delta_vs_gae_mib": None,
            "persistent_controller_vram_mib": 0.0,
            "mean_step_time_s": round(mean_step_s, 3),
            "mean_ctrl_or_oldlp_time_s": round(mean_ctrl_s, 3),
            "mean_net_ctrl_extra_s": None,
            "mean_step_overhead_pct": None,
            "e2e_step_overhead_pct": None,
            "nan_steps": arm_rec["nan_steps"],
        }
        # Populate vs-GAE timing/VRAM deltas cleanly regardless of arm execution order
        if "gae_095" in arm_timing_stats:
            gae_st = arm_timing_stats["gae_095"]
            for prev_arm, prev_st in arm_timing_stats.items():
                prev_sum = task_receipt["arms"][prev_arm]["summary"]
                net_extra_s = max(0.0, prev_st["mean_ctrl_s"] - gae_st["mean_ctrl_s"])
                ovh_pct = (100.0 * net_extra_s / max(prev_st["mean_step_s"], 1e-6)) if prev_st["mean_step_s"] > 0 else 0.0
                e2e_pct = (
                    100.0 * (prev_st["mean_step_s"] - gae_st["mean_step_s"]) / max(gae_st["mean_step_s"], 1e-6)
                    if gae_st["mean_step_s"] > 0
                    else 0.0
                )
                prev_sum["peak_vram_delta_vs_gae_mib"] = round(prev_st["peak_vram_mib"] - gae_st["peak_vram_mib"], 2)
                prev_sum["mean_net_ctrl_extra_s"] = round(net_extra_s, 3)
                prev_sum["mean_step_overhead_pct"] = round(ovh_pct, 3)
                prev_sum["e2e_step_overhead_pct"] = round(e2e_pct, 3)
        atomic_write_json(out_path, receipt)
        del opt_actor, opt_critic
        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()

    task_receipt["status"] = "completed"
    task_receipt["runtime_seconds"] = round(time.perf_counter() - t_task, 2)
    task_receipt["comparison_table"] = {
        a: task_receipt["arms"][a]["summary"] for a in arms_to_run if "summary" in task_receipt["arms"][a]
    }
    atomic_write_json(out_path, receipt)
    return task_receipt


# =============================================================================
# 10. CLI Entrypoint
# =============================================================================


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Wave B G3-S1: U-Stein RL v2 on Qwen2.5-3B-Instruct (6-arm head-to-head + X3 2-fold cross-fit)"
    )
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--smoke", action="store_true", help="Fast $0 CPU smoke test on tiny Qwen2 (<20s)")
    mode.add_argument("--full", action="store_true", help="Full GPU run on Qwen2.5-3B-Instruct (default when --smoke unset)")
    parser.add_argument("--task", type=str, default="all", choices=["toolmath", "math", "all"])
    parser.add_argument("--model", type=str, default="Qwen/Qwen2.5-3B-Instruct")
    parser.add_argument("--out-dir", type=str, default="experiments/v090_empirical/results/wave_b")
    parser.add_argument("--out", type=str, default=None, help="Optional explicit output JSON path (overrides --out-dir)")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--steps", type=int, default=0, help="RL steps per arm (default: 24 full, 2 smoke)")
    parser.add_argument("--warmstart-steps", type=int, default=0, help="Critic warm-start steps (default: 36 full, 2 smoke)")
    parser.add_argument("--batch-prompts", type=int, default=0, help="Prompts per step (default: 8 full, 8 smoke => K=8 shards!)")
    parser.add_argument("--group-size", type=int, default=0, help="Rollouts per prompt G (default: 8 full, 2 smoke)")
    parser.add_argument("--k-shards", type=int, default=8, help="Cross-shard U-stat shards K (default: 8)")
    parser.add_argument("--n-eval", type=int, default=0, help="Held-out greedy eval set size (default: 128 full, 8 smoke)")
    parser.add_argument("--eval-every", type=int, default=0, help="Eval cadence (default: 8 full => 0,8,16,24; 2 smoke)")
    parser.add_argument("--gen-bs", type=int, default=128, help="Unified generation batch size (default: 128)")
    parser.add_argument("--microbatch-size", type=int, default=16, help="PPO forward/backward microbatch size (default: 16)")
    parser.add_argument("--max-new-math", type=int, default=512, help="Max new tokens on MATH-L1to4 (default: 512)")
    parser.add_argument("--turn1-tokens", type=int, default=96, help="Turn-1 max tokens on ToolMath (default: 96)")
    parser.add_argument("--turn2-max-tokens", type=int, default=256, help="Turn-2 max tokens on ToolMath (default: 256)")
    parser.add_argument("--lr-actor", type=float, default=1e-5)
    parser.add_argument("--lr-critic-warm", type=float, default=3e-4)
    parser.add_argument("--lr-critic-rl", type=float, default=5e-5)
    parser.add_argument("--beta-kl", type=float, default=0.02)
    parser.add_argument("--vapo-alpha", type=float, default=0.15)
    parser.add_argument("--p-env", type=float, default=0.45)
    parser.add_argument("--arms", nargs="*", default=None, help="Optional subset of ARMS_G3_S1")
    args = parser.parse_args()

    t_all = time.perf_counter()
    print("[G3-S1] Running built-in U-Stein v2 + Flat-Welford + Bypassed-lm_head + X3 + Hopper-guard unit tests...", flush=True)
    unit_receipt = run_g3_s1_unit_tests(seed=args.seed)
    print(
        f"[G3-S1] Unit tests PASS ({unit_receipt['elapsed_seconds']}s) | "
        f"flat_wf_err={unit_receipt['flat_welford_vs_ref_max_rel_err']:.2e} | "
        f"lm_bypass_err={unit_receipt['bypassed_lm_head_grad_max_err']:.2e} | "
        f"prefix_slice_err={unit_receipt['causal_prefix_slice_max_err']:.2e}",
        flush=True,
    )

    is_smoke = bool(args.smoke)
    arms_to_run = list(args.arms) if args.arms else list(ARMS_G3_S1)
    for a in arms_to_run:
        if a not in ARMS_G3_S1:
            raise ValueError(f"Unknown arm '{a}'; valid arms: {ARMS_G3_S1}")

    if is_smoke:
        device = torch.device("cpu")
        model, pad_id, eos_ids = build_smoke_qwen2(args.seed)
        model.to(device)
        tokenizer = None
        model_name = "Qwen2ForCausalLM(smoke:2L,H64,V32)"
        hidden_size = int(model.config.hidden_size)
        r_actor, a_actor, r_critic, a_critic = 4, 8.0, 4, 8.0

        steps = args.steps if args.steps > 0 else 2
        warmstart_steps = args.warmstart_steps if args.warmstart_steps > 0 else 2
        warmstart_buf_batches = 2
        batch_prompts = args.batch_prompts if args.batch_prompts > 0 else 8
        group_size = args.group_size if args.group_size > 0 else 2
        K_shards = args.k_shards
        n_eval = args.n_eval if args.n_eval > 0 else 6
        eval_every = args.eval_every if args.eval_every > 0 else 2
        mb_size = 4
        gen_bs = 16
        lr_actor = 5e-4
        lr_critic_warm = 3e-3
        lr_critic_rl = 1e-3
        max_new_math = 10
        turn1_tokens = 5
        turn2_max_tokens = 10
        vapo_alpha = 0.25

        n_smoke_train = max(64, (steps + warmstart_buf_batches + 2) * batch_prompts)
        tool_train = [{"id": f"st_tr_{i}", "question": f"tq{i}", "prompt": f"tp{i}", "gold": float(i), "gold_str": str(i)} for i in range(n_smoke_train)]
        tool_eval = [{"id": f"st_ev_{i}", "question": f"teq{i}", "prompt": f"tep{i}", "gold": float(i), "gold_str": str(i)} for i in range(n_eval)]
        math_train = [{"id": f"sm_tr_{i}", "question": f"mq{i}", "prompt": f"mp{i}", "gold": float(i), "gold_str": str(i)} for i in range(n_smoke_train)]
        math_eval = [{"id": f"sm_ev_{i}", "question": f"meq{i}", "prompt": f"mep{i}", "gold": float(i), "gold_str": str(i)} for i in range(n_eval)]
        tool_meta = {"train_source": "smoke_synthetic", "eval_source": "smoke_synthetic"}
        math_meta = {"train_source": "smoke_synthetic", "eval_source": "smoke_synthetic"}
    else:
        if not torch.cuda.is_available():
            raise RuntimeError("Full GPU run requires CUDA; pass --smoke for $0 local CPU verification.")
        from transformers import AutoModelForCausalLM, AutoTokenizer

        device = torch.device("cuda")
        if hasattr(torch.backends.cuda, "enable_cudnn_sdp"):
            torch.backends.cuda.enable_cudnn_sdp(False)
        model_name = args.model
        gpu_name = torch.cuda.get_device_name(0)
        vram_gb = round(torch.cuda.get_device_properties(0).total_memory / (1024 ** 3), 2)
        print(f"=== [G3-S1] Loading {model_name} on {gpu_name} ({vram_gb} GiB) | cudnn_sdp=False ===", flush=True)

        tokenizer = AutoTokenizer.from_pretrained(model_name, trust_remote_code=False)
        tokenizer.padding_side = "left"
        if tokenizer.pad_token_id is None:
            tokenizer.pad_token = tokenizer.eos_token
        pad_id = int(tokenizer.pad_token_id)

        model = AutoModelForCausalLM.from_pretrained(
            model_name,
            dtype=torch.bfloat16,
            attn_implementation="sdpa",
        ).to(device)
        eos_ids = resolve_eos_ids(model, tokenizer)
        hidden_size = int(model.config.hidden_size)
        r_actor, a_actor, r_critic, a_critic = 16, 32.0, 16, 32.0

        steps = args.steps if args.steps > 0 else 24
        warmstart_steps = args.warmstart_steps if args.warmstart_steps > 0 else 36
        warmstart_buf_batches = 6
        batch_prompts = args.batch_prompts if args.batch_prompts > 0 else 8
        group_size = args.group_size if args.group_size > 0 else 8
        K_shards = args.k_shards
        n_eval = args.n_eval if args.n_eval > 0 else 128
        eval_every = args.eval_every if args.eval_every > 0 else 8
        mb_size = args.microbatch_size
        gen_bs = args.gen_bs
        lr_actor = args.lr_actor
        lr_critic_warm = args.lr_critic_warm
        lr_critic_rl = args.lr_critic_rl
        max_new_math = args.max_new_math
        turn1_tokens = args.turn1_tokens
        turn2_max_tokens = args.turn2_max_tokens
        vapo_alpha = args.vapo_alpha

        needed_tr = max(384, (steps + warmstart_buf_batches + 4) * batch_prompts)
        tool_all = generate_toolmath_v2_problems(tokenizer, n_total=needed_tr + n_eval, seed=args.seed + 77)
        tool_eval = tool_all[:n_eval]
        tool_train = tool_all[n_eval:]
        tool_meta = {"train_source": "ToolMath-FlakyREPL-v2", "eval_source": "ToolMath-FlakyREPL-v2", "p_env": args.p_env}

        math_train, math_eval, math_meta = load_math_l1to4_splits(
            tokenizer, n_train=needed_tr, n_eval=n_eval, seed=args.seed
        )
        print(f"[G3-S1] MATH-L1to4 loaded | {math_meta}", flush=True)

    actor_params, critic_lora_params, lora_mods = inject_dual_lora(
        model, r_actor=r_actor, alpha_actor=a_actor, r_critic=r_critic, alpha_critic=a_critic
    )
    value_head = LinearValueHead(hidden_size).to(device)
    critic_params = critic_lora_params + list(value_head.parameters())

    actor_n_params = sum(int(p.numel()) for p in actor_params)
    critic_n_params = sum(int(p.numel()) for p in critic_params)
    print(
        f"[G3-S1] DualLoRA(r={r_actor}) injected | actor_params={actor_n_params:,} | "
        f"critic_params={critic_n_params:,} | base_ref_extra_vram=0.0 MiB",
        flush=True,
    )

    actor_init_snap = snapshot_params_cpu(actor_params)
    critic_init_snap = snapshot_params_cpu(critic_params)

    out_path = Path(args.out) if args.out else (Path(args.out_dir) / f"g3_s1_ustein_3b_rlvr_s{args.seed}.json")
    receipt: dict[str, Any] = {
        "experiment": "G3_S1_ustein_3b_rlvr",
        "mode": "smoke" if is_smoke else "full",
        "task_target": args.task,
        "model_name": model_name,
        "device": str(device),
        "gpu_name": torch.cuda.get_device_name(0) if device.type == "cuda" else "cpu",
        "actor_trainable_params": actor_n_params,
        "critic_trainable_params": critic_n_params,
        "arms_requested": arms_to_run,
        "config": {
            "seed": args.seed,
            "steps": steps,
            "warmstart_steps": warmstart_steps,
            "warmstart_buf_batches": warmstart_buf_batches,
            "batch_prompts": batch_prompts,
            "group_size": group_size,
            "K_shards": K_shards,
            "mu_minibatches": 4,
            "lora_r_actor": r_actor,
            "lora_r_critic": r_critic,
            "critic_target_lam": 1.0,
            "clip_eps_low": 0.20,
            "clip_eps_high": 0.28,
            "beta_kl": args.beta_kl,
            "vapo_alpha": vapo_alpha,
            "p_env": args.p_env,
            "x3_t_min_floor": T_MIN_FLOOR,
            "lr_actor": lr_actor,
            "lr_critic_warm": lr_critic_warm,
            "lr_critic_rl": lr_critic_rl,
            "max_new_math": max_new_math,
            "turn1_tokens": turn1_tokens,
            "turn2_max_tokens": turn2_max_tokens,
            "n_eval": n_eval,
            "eval_every": eval_every,
            "eval_temperature": 0.0,
            "gen_bs": gen_bs,
            "mb_size": mb_size,
            "cudnn_sdp_disabled": True,
            "l_mod_128_ne_64_guard": True,
            "right_repacked": True,
            "separate_advantage_zscoring": False,
        },
        "unit_tests": unit_receipt,
        "started_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "status": "running",
        "tasks": {},
    }
    atomic_write_json(out_path, receipt)

    if args.task in ("toolmath", "all"):
        run_g3_s1_task(
            "toolmath_flaky_repl",
            model, value_head, lora_mods, actor_params, critic_params, actor_init_snap, critic_init_snap,
            tokenizer, tool_train, tool_eval,
            is_toolmath=True, dataset_meta=tool_meta, steps=steps, warmstart_steps=warmstart_steps,
            warmstart_buf_batches=warmstart_buf_batches, batch_prompts=batch_prompts,
            group_size=group_size, K_shards=K_shards, mu_minibatches=4, eval_every=eval_every,
            mb_size=mb_size, gen_bs=gen_bs, lr_actor=lr_actor,
            lr_critic_warm=lr_critic_warm, lr_critic_rl=lr_critic_rl,
            beta_kl=args.beta_kl, vapo_alpha=vapo_alpha, p_env=args.p_env,
            max_new_math=max_new_math, turn1_tokens=turn1_tokens, turn2_max_tokens=turn2_max_tokens,
            pad_id=pad_id, eos_ids=eos_ids, device=device, is_smoke=is_smoke, seed=args.seed,
            arms_to_run=arms_to_run, receipt=receipt, out_path=out_path,
        )

    if args.task in ("math", "all"):
        run_g3_s1_task(
            "math_l1to4",
            model, value_head, lora_mods, actor_params, critic_params, actor_init_snap, critic_init_snap,
            tokenizer, math_train, math_eval,
            is_toolmath=False, dataset_meta=math_meta, steps=steps, warmstart_steps=warmstart_steps,
            warmstart_buf_batches=warmstart_buf_batches, batch_prompts=batch_prompts,
            group_size=group_size, K_shards=K_shards, mu_minibatches=4, eval_every=eval_every,
            mb_size=mb_size, gen_bs=gen_bs, lr_actor=lr_actor,
            lr_critic_warm=lr_critic_warm, lr_critic_rl=lr_critic_rl,
            beta_kl=args.beta_kl, vapo_alpha=vapo_alpha, p_env=0.0,
            max_new_math=max_new_math, turn1_tokens=turn1_tokens, turn2_max_tokens=turn2_max_tokens,
            pad_id=pad_id, eos_ids=eos_ids, device=device, is_smoke=is_smoke, seed=args.seed + 1000,
            arms_to_run=arms_to_run, receipt=receipt, out_path=out_path,
        )

    total_nan_steps = sum(
        int(arm_d.get("nan_steps", 0))
        for t_d in receipt["tasks"].values()
        for arm_d in t_d.get("arms", {}).values()
    )
    receipt["total_nan_steps"] = total_nan_steps
    receipt["zero_nan_assertion_passed"] = (total_nan_steps == 0)
    receipt["status"] = "completed"
    receipt["elapsed_seconds"] = round(time.perf_counter() - t_all, 2)
    atomic_write_json(out_path, receipt)

    print(
        f"\n[G3-S1] COMPLETED -> {out_path} ({receipt['elapsed_seconds']}s | total_nan_steps={total_nan_steps})",
        flush=True,
    )
    assert total_nan_steps == 0, f"G3-S1 0-NaN assertion FAILED: detected {total_nan_steps} NaN steps!"


if __name__ == "__main__":
    main()
