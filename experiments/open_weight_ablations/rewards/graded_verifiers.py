"""Deterministic reward verifiers and verl-compatible advantage hooks.

Pure-Python core with seamless optional PyTorch tensor dispatch so every estimator works
identically under:
  - `rl_audit.curl_probe.probe_estimator` (exact symbolic simplex 1-form analysis)
  - `rl_audit.torch_probe.probe_torch_advantage` (PyTorch autograd Jacobian & Frobenius probe)
  - `verl` FSDP2 + `vLLM v1` RLVR training loops (`verl_compute_advantage_hook`)

All certified fixes delegate directly to `rl_audit.fixes` (and `rl_audit.torch_probe` when
passed PyTorch tensors) so there is zero drift between formal theorems and runtime code.
"""

from __future__ import annotations

import ast
from collections import Counter
from fractions import Fraction
import math
import re
from typing import Any, Sequence

from rl_audit.fixes import (
    exclusive_loo_advantages,
    keyed_sr_fp32_to_bf16,
    thm_e13_budget_gate,
    thm_e9_length_advantages,
)
from rl_audit.quant_voronoi import rn_bf16

try:
    import torch as _torch
except ImportError:  # pragma: no cover - pure-Python fallback
    _torch = None

__all__ = [
    "RUBRIC_4TIER_VALUES",
    "SPEEDUP_DISCRETE_TIERS",
    "NON_DYADIC_TIERS",
    "countdown_binary",
    "rubric_4tier_graded",
    "safe_vs_fast_speedup",
    "non_dyadic_graded",
    "exact_loo_advantage",
    "grpo_std_advantage",
    "thm_e9_lp_advantage",
    "naive_loo_alp_advantage",
    "bf16_rtn_loo_advantage",
    "keyed_sr_loo_advantage",
    "ews_v22_shrinkage_advantage",
    "zeng_js_advantage",
    "ebpo_shrinkage_advantage",
    "clip_cov_mask_advantage",
    "ar3po_graded_advantage",
    "budget_gate_advantage",
    "verl_compute_advantage_hook",
]

RUBRIC_4TIER_VALUES: tuple[float, float, float, float] = (0.0, 0.25, 0.50, 1.0)
SPEEDUP_DISCRETE_TIERS: tuple[float, float, float, float] = (0.0, 0.49, 2.0, 10.0)
NON_DYADIC_TIERS: tuple[float, float, float, float] = (0.0, 0.37, 1.13, 3.71)

_ANSWER_TAG_RE = re.compile(r"<answer>(.*?)</answer>", flags=re.IGNORECASE | re.DOTALL)
_BOXED_RE = re.compile(r"\\boxed\{([^{}]+)\}")


def _is_torch(x: Any) -> bool:
    return _torch is not None and isinstance(x, _torch.Tensor)


def _to_float_list(x: Any) -> list[float]:
    if _is_torch(x):
        return [float(v) for v in x.detach().to(dtype=_torch.float64, device="cpu").reshape(-1).tolist()]
    if hasattr(x, "tolist") and not isinstance(x, (list, tuple)):
        raw = x.tolist()
        if isinstance(raw, list):
            return [float(v) for v in raw]
    return [float(v) for v in x]


def _to_int_list(x: Any) -> list[int]:
    if _is_torch(x):
        return [int(v) for v in x.detach().to(device="cpu").reshape(-1).tolist()]
    if hasattr(x, "tolist") and not isinstance(x, (list, tuple)):
        return [int(v) for v in x.tolist()]
    return [int(v) for v in x]


def _restore_like(values: Sequence[float], template: Any) -> Any:
    if _is_torch(template):
        return _torch.tensor(list(values), dtype=template.dtype, device=template.device).reshape(template.shape)
    return [float(v) for v in values]


# ===========================================================================
# 1. Deterministic Reward Verifiers (Pure Python, Zero Arbitrary eval)
# ===========================================================================


def _extract_countdown_expr(response: str) -> str:
    """Extract the final candidate arithmetic expression from a model response."""
    if not isinstance(response, str) or not response.strip():
        return ""
    matches = _ANSWER_TAG_RE.findall(response)
    if matches:
        candidate = matches[-1].strip()
    else:
        boxed = _BOXED_RE.findall(response)
        if boxed:
            candidate = boxed[-1].strip()
        else:
            lines = [ln.strip() for ln in response.strip().splitlines() if ln.strip()]
            candidate = lines[-1] if lines else ""
    # Normalize unicode math operators commonly produced by LLMs
    candidate = (
        candidate.replace("×", "*")
        .replace("÷", "/")
        .replace("−", "-")
        .replace("–", "-")
        .strip()
        .rstrip(".")
    )
    # Strip trailing "= <target>" if present (e.g. "(10 + 5) * 2 = 30")
    if "=" in candidate:
        lhs, rhs = candidate.split("=", 1)
        lhs_s, rhs_s = lhs.strip(), rhs.strip()
        # Keep whichever side contains arithmetic operators (typically LHS)
        if any(op in lhs_s for op in "+-*/") or not any(op in rhs_s for op in "+-*/"):
            candidate = lhs_s
        else:
            candidate = rhs_s
    return candidate


def _eval_countdown_ast(
    node: ast.AST,
    used: list[Fraction],
    *,
    allow_unary: bool = False,
) -> Fraction:
    """Strictly whitelisted exact-rational AST evaluator for Countdown arithmetic."""
    if isinstance(node, ast.Expression):
        return _eval_countdown_ast(node.body, used, allow_unary=allow_unary)
    if isinstance(node, ast.Constant):
        if isinstance(node.value, bool) or not isinstance(node.value, (int, float)):
            raise ValueError("Non-numeric constant")
        val = Fraction(node.value) if isinstance(node.value, int) else Fraction(str(node.value))
        used.append(val)
        return val
    if isinstance(node, ast.UnaryOp):
        if not allow_unary:
            raise ValueError("Unary operator disallowed")
        operand = _eval_countdown_ast(node.operand, used, allow_unary=allow_unary)
        if isinstance(node.op, ast.UAdd):
            return operand
        if isinstance(node.op, ast.USub):
            return -operand
        raise ValueError("Unsupported unary operator")
    if isinstance(node, ast.BinOp):
        left = _eval_countdown_ast(node.left, used, allow_unary=allow_unary)
        right = _eval_countdown_ast(node.right, used, allow_unary=allow_unary)
        if isinstance(node.op, ast.Add):
            return left + right
        if isinstance(node.op, ast.Sub):
            return left - right
        if isinstance(node.op, ast.Mult):
            return left * right
        if isinstance(node.op, ast.Div):
            if right == 0:
                raise ZeroDivisionError("Division by zero")
            return left / right
        raise ValueError("Unsupported binary operator")
    raise ValueError(f"Disallowed AST node: {type(node).__name__}")


def countdown_binary(
    response: str,
    numbers: Sequence[int | float],
    target: int | float,
    *,
    require_all_numbers: bool = True,
    allow_unary: bool = False,
) -> float:
    """Deterministic binary `{0.0, 1.0}` verifier for Countdown arithmetic tasks (Exp A1-Binary).

    Uses a strictly whitelisted `ast` + `fractions.Fraction` evaluator (zero `eval()`).
    Returns `1.0` iff the extracted expression parses cleanly using only `+, -, *, /`, uses
    the exact multiset of available `numbers` (or a sub-multiset if `require_all_numbers=False`),
    and evaluates identically to `target` in exact rational arithmetic.
    """
    expr = _extract_countdown_expr(response)
    if not expr or len(expr) > 256:
        return 0.0
    try:
        tree = ast.parse(expr, mode="eval")
        used: list[Fraction] = []
        val = _eval_countdown_ast(tree, used, allow_unary=allow_unary)
    except (SyntaxError, ValueError, ZeroDivisionError, RecursionError):
        return 0.0

    avail = Counter(Fraction(n) if isinstance(n, int) else Fraction(str(n)) for n in numbers)
    used_cnt = Counter(used)
    if require_all_numbers:
        if used_cnt != avail:
            return 0.0
    else:
        if not used_cnt or any(used_cnt[k] > avail[k] for k in used_cnt):
            return 0.0

    tgt = Fraction(target) if isinstance(target, int) else Fraction(str(target))
    return 1.0 if val == tgt else 0.0


def _tier_index_from_tests(
    passed_tests: int | None = None,
    total_tests: int | None = None,
    *,
    test_results: Sequence[bool] | None = None,
    syntax_ok: bool = True,
    runtime_ok: bool = True,
) -> int:
    if not syntax_ok or not runtime_ok:
        return 0
    if test_results is not None:
        total = len(test_results)
        passed = sum(1 for r in test_results if bool(r))
    else:
        if passed_tests is None or total_tests is None:
            return 0
        passed, total = int(passed_tests), int(total_tests)
    if total <= 0 or passed <= 0:
        return 0
    passed = min(passed, total)
    if passed == total:
        return 3
    frac = passed / float(total)
    if frac >= 0.50:
        return 2
    if frac >= 0.25:
        return 1
    return 0


def rubric_4tier_graded(
    passed_tests: int | None = None,
    total_tests: int | None = None,
    *,
    test_results: Sequence[bool] | None = None,
    syntax_ok: bool = True,
    runtime_ok: bool = True,
) -> float:
    """Strict 4-tier deterministic partial-credit rubric `R in {0.0, 0.25, 0.50, 1.0}` (Exp A1-Rubric).

    Tiers matching `PLAN_OPEN_WEIGHT_GPU_ABLATIONS.md` §2.2:
      - `0.00`: syntax/runtime failure or `< 25%` hidden tests passed
      - `0.25`: `[25%, 50%)` hidden tests passed
      - `0.50`: `[50%, 100%)` hidden tests passed
      - `1.00`: `100%` hidden tests passed within timeout
    """
    idx = _tier_index_from_tests(
        passed_tests,
        total_tests,
        test_results=test_results,
        syntax_ok=syntax_ok,
        runtime_ok=runtime_ok,
    )
    return RUBRIC_4TIER_VALUES[idx]


def safe_vs_fast_speedup(
    correct: bool,
    speedup: float | None = None,
    *,
    baseline_ms: float | None = None,
    candidate_ms: float | None = None,
    continuous: bool = False,
) -> float:
    """Heavy-tailed Safe-vs-Fast speedup reward `R in {0.0, 0.49, 2.0, 10.0}` (Exp A1-HeavyTail & A4).

    Discrete regime (default):
      - `0.00`: incorrect or invalid execution
      - `0.49`: functionally correct naive/slow implementation (`speedup < 1.5x`)
      - `2.00`: correct and moderately fast (`1.5x <= speedup < 3.5x`)
      - `10.0`: correct and asymptotically optimal/fused (`speedup >= 3.5x`)

    Continuous clipped variant (`continuous=True`):
      `min(10.0, 0.49 + 2.0 * max(0.0, speedup - 1.0)^2)` for correct implementations.
    """
    if not correct:
        return 0.0
    if speedup is None:
        if baseline_ms is None or candidate_ms is None:
            return 0.0
        b_ms = float(baseline_ms)
        c_ms = float(candidate_ms)
        if not (math.isfinite(b_ms) and math.isfinite(c_ms)) or b_ms <= 0.0 or c_ms <= 0.0:
            return 0.0
        sp = b_ms / c_ms
    else:
        sp = float(speedup)
    if not math.isfinite(sp) or sp <= 0.0:
        return 0.0
    if continuous:
        return min(10.0, 0.49 + 2.0 * (max(0.0, sp - 1.0) ** 2))
    if sp >= 3.5:
        return 10.0
    if sp >= 1.5:
        return 2.0
    return 0.49


def non_dyadic_graded(
    passed_tests: int | None = None,
    total_tests: int | None = None,
    *,
    tier: int | None = None,
    test_results: Sequence[bool] | None = None,
    syntax_ok: bool = True,
    runtime_ok: bool = True,
) -> float:
    """Non-dyadic 4-tier graded reward `R in {0.0, 0.37, 1.13, 3.71}` (Exp A3).

    Values are chosen so `1/3` LOO fractions cross BF16 binade boundaries (mirroring Lean `W4_1b/c`
    witnesses) to cleanly expose BF16-RTN advantage curl (`A3.2 - A3.1`) alongside weight sticking.
    """
    if not syntax_ok or not runtime_ok:
        return 0.0
    if tier is not None:
        t = int(tier)
        if not (0 <= t <= 3):
            raise ValueError(f"tier must be in 0..3, got {t}")
        return NON_DYADIC_TIERS[t]
    idx = _tier_index_from_tests(
        passed_tests,
        total_tests,
        test_results=test_results,
        syntax_ok=syntax_ok,
        runtime_ok=runtime_ok,
    )
    return NON_DYADIC_TIERS[idx]


# ===========================================================================
# 2. Group-Level Advantage Estimators (Pure Python + Optional PyTorch)
# ===========================================================================


def _exclusive_loo_means_py(values: Sequence[float]) -> list[float]:
    """Exclusive prefix/suffix leave-one-out means in FP64 (never reads own element)."""
    n = len(values)
    if n <= 1:
        return [0.0] * n
    xs = [float(v) for v in values]
    pref = [0.0] * n
    for i in range(1, n):
        pref[i] = pref[i - 1] + xs[i - 1]
    suff = [0.0] * n
    for i in range(n - 2, -1, -1):
        suff[i] = suff[i + 1] + xs[i + 1]
    inv = 1.0 / float(n - 1)
    return [(pref[i] + suff[i]) * inv for i in range(n)]


def _exclusive_loo_sums_py(values: Sequence[float]) -> list[float]:
    n = len(values)
    if n <= 1:
        return [0.0] * n
    xs = [float(v) for v in values]
    pref = [0.0] * n
    for i in range(1, n):
        pref[i] = pref[i - 1] + xs[i - 1]
    suff = [0.0] * n
    for i in range(n - 2, -1, -1):
        suff[i] = suff[i + 1] + xs[i + 1]
    return [pref[i] + suff[i] for i in range(n)]


def _exclusive_loo_minmax_py(values: Sequence[float]) -> tuple[list[float], list[float]]:
    n = len(values)
    if n <= 1:
        return [math.inf] * n, [-math.inf] * n
    xs = [float(v) for v in values]
    pmin_pre = [math.inf] * n
    pmax_pre = [-math.inf] * n
    for i in range(1, n):
        pmin_pre[i] = min(pmin_pre[i - 1], xs[i - 1])
        pmax_pre[i] = max(pmax_pre[i - 1], xs[i - 1])
    pmin_suf = [math.inf] * n
    pmax_suf = [-math.inf] * n
    for i in range(n - 2, -1, -1):
        pmin_suf[i] = min(pmin_suf[i + 1], xs[i + 1])
        pmax_suf[i] = max(pmax_suf[i + 1], xs[i + 1])
    return (
        [min(pmin_pre[i], pmin_suf[i]) for i in range(n)],
        [max(pmax_pre[i], pmax_suf[i]) for i in range(n)],
    )


def exact_loo_advantage(rewards: Any, lengths: Any = None) -> Any:
    """Certified Level-0 exact exclusive prefix/suffix LOO advantage (THM-E9 Cor 6)."""
    del lengths
    if _is_torch(rewards):
        from rl_audit.torch_probe import exclusive_loo_torch

        return exclusive_loo_torch(rewards)
    return exclusive_loo_advantages(rewards)


def grpo_std_advantage(rewards: Any, lengths: Any = None, *, eps: float = 1e-6) -> Any:
    """Standard GRPO std-normalized advantage `(R_g - mean) / (std + eps)`.

    Level-0 exact on binary rewards (`W4_2b`), Level-2 Frobenius non-integrable contact form
    on graded rewards (`W4_2a`, reversing jackpot bandits to `-137.90 ||grad J||^2`).
    """
    del lengths
    if _is_torch(rewards):
        if rewards.shape[-1] <= 1:
            return _torch.zeros_like(rewards)
        acc_dtype = _torch.float64 if rewards.dtype == _torch.float64 else _torch.float32
        r = rewards.to(acc_dtype)
        mu = r.mean(dim=-1, keepdim=True)
        sd = (r - mu).pow(2).mean(dim=-1, keepdim=True).sqrt()
        if eps > 0.0:
            out = (r - mu) / (sd + float(eps))
        else:
            safe_sd = _torch.where(sd > 0.0, sd, _torch.ones_like(sd))
            out = _torch.where(sd > 0.0, (r - mu) / safe_sd, _torch.zeros_like(r))
        return out.to(rewards.dtype)

    n = len(rewards)
    if n <= 1:
        return [0.0] * n
    rs = [float(r) for r in rewards]
    mu = sum(rs) / float(n)
    sd = math.sqrt(sum((r - mu) ** 2 for r in rs) / float(n))
    denom = sd + float(eps)
    if sd == 0.0 or denom == 0.0:
        return [0.0] * n
    return [(r - mu) / denom for r in rs]


def thm_e9_lp_advantage(
    rewards: Any,
    lengths: Any = None,
    *,
    beta: float = 0.35,
    l0: float = 0.0,
    l1: float = 1.0,
) -> Any:
    """Certified THM-E9 Theorem LP dual-channel exact zero-curl length-penalized advantage.

    Exact formula:
        A_g = (1 - beta * l1 * Lb_{-g}) * (R_g - p_{-g})
              - beta * (l0 + l1 * p_{-g}) * (L_g - Lb_{-g})
    Exact `Level-0` gradient of `U_LP(theta) = J(theta) - beta * (l0 + l1 * J(theta)) * E[L]`.
    """
    if lengths is None:
        return exact_loo_advantage(rewards)
    if _is_torch(rewards):
        from rl_audit.torch_probe import thm_e9_length_advantages_torch

        l_t = lengths if _is_torch(lengths) else _torch.as_tensor(lengths, dtype=rewards.dtype, device=rewards.device)
        return thm_e9_length_advantages_torch(rewards, l_t, beta=beta, l0=l0, l1=l1)
    return thm_e9_length_advantages(rewards, lengths, beta=beta, l0=l0, l1=l1)


setattr(thm_e9_lp_advantage, "_uses_lengths", True)


def naive_loo_alp_advantage(
    rewards: Any,
    lengths: Any = None,
    *,
    beta: float = 0.35,
    l0: float = 0.0,
    l1: float = 1.0,
) -> Any:
    """Exact 1-variable counterfactual Naive LOO ALP omitting the `-beta * l1 * Lb_{-g}` cross-term.

    Formula:
        A_g = (R_g - p_{-g}) - beta * (l0 + l1 * p_{-g}) * (L_g - Lb_{-g})
    Exhibits `LEVEL_1_CONFORMALLY_EXACT` curl on `B=1` and `LEVEL_2_FROBENIUS_NON_INTEGRABLE`
    multi-prompt Hopf cycling on `B >= 2` shared-weight batches.
    """
    if lengths is None:
        return exact_loo_advantage(rewards)
    if _is_torch(rewards):
        from rl_audit.torch_probe import _exclusive_loo_means_torch

        if rewards.shape[-1] <= 1:
            return _torch.zeros_like(rewards)
        l_t = lengths if _is_torch(lengths) else _torch.as_tensor(lengths, dtype=rewards.dtype, device=rewards.device)
        acc_dtype = _torch.float64 if rewards.dtype == _torch.float64 else _torch.float32
        r = rewards.to(acc_dtype)
        l = l_t.to(acc_dtype)
        p_loo = _exclusive_loo_means_torch(r)
        l_loo = _exclusive_loo_means_torch(l)
        adv = (r - p_loo) - float(beta) * (float(l0) + float(l1) * p_loo) * (l - l_loo)
        return adv.to(rewards.dtype)

    n = len(rewards)
    if len(lengths) != n:
        raise ValueError(f"rewards length ({n}) must equal lengths length ({len(lengths)})")
    if n <= 1:
        return [0.0] * n
    rs = [float(r) for r in rewards]
    ls = [float(lv) for lv in lengths]
    p_loo = _exclusive_loo_means_py(rs)
    l_loo = _exclusive_loo_means_py(ls)
    b_val, l0_val, l1_val = float(beta), float(l0), float(l1)
    return [(rs[i] - p_loo[i]) - b_val * (l0_val + l1_val * p_loo[i]) * (ls[i] - l_loo[i]) for i in range(n)]


setattr(naive_loo_alp_advantage, "_uses_lengths", True)


def bf16_rtn_loo_advantage(rewards: Any, lengths: Any = None) -> Any:
    """LOO advantages deterministically rounded to BF16 via round-to-nearest-even (`W4.1b/c`)."""
    del lengths
    if _is_torch(rewards):
        from rl_audit.torch_probe import exclusive_loo_torch

        adv_fp32 = exclusive_loo_torch(rewards.to(_torch.float32))
        return adv_fp32.to(_torch.bfloat16)
    advs = exclusive_loo_advantages(rewards)
    return [float(rn_bf16(a)) for a in advs]


def keyed_sr_loo_advantage(
    rewards: Any,
    lengths: Any = None,
    *,
    seed: int = 0,
    row_id: int = 0,
    depth: int = 0,
    stream: int = 0,
) -> Any:
    """LOO advantages quantized to BF16 via THM-H10 `splitmix1` counter-keyed unbiased SR (`W4.1d`)."""
    del lengths
    if _is_torch(rewards):
        from rl_audit.torch_probe import keyed_sr_loo_torch

        return keyed_sr_loo_torch(rewards, seed=seed, row_offset=row_id, depth=depth, stream=stream)
    advs = exclusive_loo_advantages(rewards)
    return [keyed_sr_fp32_to_bf16(float(a), (seed, row_id, depth, col, stream)) for col, a in enumerate(advs)]


def _expected_keyed_sr_loo(rewards: Any, lengths: Any = None) -> Any:
    """Exact noise-averaged expectation E_xi[SR_BF16(fp32(LOO), xi)] = exact FP32 LOO (W4.1d)."""
    del lengths
    if _is_torch(rewards):
        from rl_audit.torch_probe import exclusive_loo_torch

        return exclusive_loo_torch(rewards.to(_torch.float32))
    return exclusive_loo_advantages(rewards)


# Analytical noise-averaged expectation E_xi[keyed_sr_loo(tau, xi)] = exact FP32 LOO (Lean W4_1d)
setattr(keyed_sr_loo_advantage, "_expected_advantage_fn", _expected_keyed_sr_loo)


# ===========================================================================
# 3. Cross-Context Shrinkage & Energy-Gated Estimators (Exp A4 & Stage 0b)
# ===========================================================================


def _group_indices(group_ids: Sequence[int]) -> tuple[list[int], list[list[int]]]:
    """Stable grouping preserving original order; returns (unique_gids, list_of_member_positions)."""
    gid_to_pos: dict[int, int] = {}
    groups: list[list[int]] = []
    unique_gids: list[int] = []
    for idx, g in enumerate(group_ids):
        gi = int(g)
        pos = gid_to_pos.get(gi)
        if pos is None:
            pos = len(groups)
            gid_to_pos[gi] = pos
            unique_gids.append(gi)
            groups.append([])
        groups[pos].append(idx)
    return unique_gids, groups


def _exclusive_context_sums(rows: list[list[float]]) -> list[list[float]]:
    """Exclusive prefix + suffix sum along context axis (never reads context q)."""
    b = len(rows)
    if b == 0:
        return []
    k = len(rows[0])
    pre = [[0.0] * k for _ in range(b)]
    for q in range(1, b):
        prev_p = pre[q - 1]
        prev_r = rows[q - 1]
        pre[q] = [prev_p[j] + prev_r[j] for j in range(k)]
    suf = [[0.0] * k for _ in range(b)]
    for q in range(b - 2, -1, -1):
        next_s = suf[q + 1]
        next_r = rows[q + 1]
        suf[q] = [next_s[j] + next_r[j] for j in range(k)]
    return [[pre[q][j] + suf[q][j] for j in range(k)] for q in range(b)]


def _ews_lam_scalar(
    t: float,
    cnt: float,
    s0: float,
    s2: float,
    s3: float,
    al: float,
    be: float,
    al2: float,
    ab: float,
    be2: float,
    ok: bool,
    z_guard: float | None,
) -> float:
    if not ok:
        return 0.0
    num = t * al - be
    den = t * t * s0 - 2.0 * t * s2 + s3
    if den <= 0.0:
        return 0.0
    if z_guard is not None:
        if cnt < 2.0:
            return 0.0
        m = cnt
        var = max(t * t * al2 - 2.0 * t * ab + be2 - (num * num) / m, 0.0) / (m - 1.0)
        thresh = z_guard * math.sqrt(m * var)
        if not (num > thresh):
            return 0.0
    return min(1.0, max(0.0, num / den))


def ews_v22_shrinkage_advantage(
    rewards: Any,
    group_ids: Sequence[int] | Any,
    energies: Any = None,
    *,
    n_min: int = 31,
    z_guard: float | None = 1.645,
    r_out: float | None = 4.0,
    split: float | None = 0.5,
    c_near: float | None = 2.0,
    fill: float = 0.0,
    return_info: bool = False,
) -> Any:
    """Certified THM-E5 EWS v2.2 cross-fitted energy-weighted shrinkage advantage.

    Exact port of `impl/e5_ews_crossfit_shrinkage.py`:
      - Exclusive prefix/suffix LOO baseline per group (`b = LOO + lam * (t - LOO)`, `A = R - b`).
      - Exclusive prefix/suffix cross-context statistics (`n_min = 31` -> constant LOO for `B < 32`).
      - One-sided 95% CI guard (`z_guard = 1.645`).
      - v2 energy-outlier fallback (`wloo_g > r_out * wbar_q` -> `lam = 0`, default `r_out = 4.0`).
      - v2.1 all-equal-peers gate (`split = 0.5`).
      - v2.2 mixed-peer plausibility gate (`c_near = 2.0`).

    Strictly unbiased (`Level-0` across all formats) because `(lam_{q,g}, t_q)` reads ONLY other
    samples of context `q` and other contexts `q' != q`.
    """
    r_list = _to_float_list(rewards)
    g_list = _to_int_list(group_ids)
    n_total = len(r_list)
    if len(g_list) != n_total:
        raise ValueError(f"rewards length ({n_total}) must equal group_ids length ({len(g_list)})")
    w_list = [1.0] * n_total if energies is None else _to_float_list(energies)
    if len(w_list) != n_total:
        raise ValueError(f"energies length ({len(w_list)}) must equal rewards length ({n_total})")

    _, groups = _group_indices(g_list)
    b_cnt = len(groups)

    loo = [fill] * n_total
    wloo = [fill] * n_total
    pmin = [math.inf] * n_total
    pmax = [-math.inf] * n_total
    ew_peer = [fill] * n_total
    group_size_of = [0] * n_total
    ctx_of = [0] * n_total

    for q, idxs in enumerate(groups):
        gq = len(idxs)
        rq = [r_list[i] for i in idxs]
        wq = [w_list[i] for i in idxs]
        lq = _exclusive_loo_means_py(rq) if gq >= 2 else [fill] * gq
        wlq = _exclusive_loo_means_py(wq) if gq >= 2 else [fill] * gq
        mnq, mxq = _exclusive_loo_minmax_py(rq)
        sw = _exclusive_loo_sums_py(wq)
        swr = _exclusive_loo_sums_py([wq[k] * rq[k] for k in range(gq)])
        for k, idx in enumerate(idxs):
            loo[idx] = lq[k]
            wloo[idx] = wlq[k]
            pmin[idx] = mnq[k]
            pmax[idx] = mxq[k]
            ew_peer[idx] = (swr[k] / sw[k]) if sw[k] > 0.0 else lq[k]
            group_size_of[idx] = gq
            ctx_of[idx] = q

    lam_sample = [0.0] * n_total
    t_ctx = [0.0] * b_cnt
    outlier_mask = [False] * n_total

    if b_cnt > n_min:
        # 11 per-context additive statistics: [cnt, s0, s1, s2, s3, al, be, al^2, al*be, be^2, ng]
        ctx_rows: list[list[float]] = []
        for q, idxs in enumerate(groups):
            gq = len(idxs)
            if gq < 2:
                ctx_rows.append([0.0] * 11)
                continue
            s0 = s1 = s2 = s3 = al = be = 0.0
            for idx in idxs:
                w = w_list[idx]
                r = r_list[idx]
                lv = loo[idx]
                d = w * (r - lv)
                s0 += w
                s1 += w * r
                s2 += w * lv
                s3 += w * lv * lv
                al += d
                be += d * lv
            ctx_rows.append([1.0, s0, s1, s2, s3, al, be, al * al, al * be, be * be, float(gq)])

        excl = _exclusive_context_sums(ctx_rows)
        lam_ctx = [0.0] * b_cnt
        wbar_ctx = [0.0] * b_cnt
        for q in range(b_cnt):
            cnt, s0, s1, s2, s3, al, be, al2, ab, be2, ng = excl[q]
            active = (cnt >= n_min) and (s0 > 0.0)
            tq = (s1 / s0) if active else 0.0
            t_ctx[q] = tq
            wbar_ctx[q] = (s0 / ng) if ng > 0.0 else 0.0
            lam_ctx[q] = _ews_lam_scalar(tq, cnt, s0, s2, s3, al, be, al2, ab, be2, active, z_guard)

        for idx in range(n_total):
            q = ctx_of[idx]
            if group_size_of[idx] >= 2:
                lam_sample[idx] = lam_ctx[q]

        # v2 energy-outlier fallback
        if r_out is not None:
            for idx in range(n_total):
                q = ctx_of[idx]
                if group_size_of[idx] >= 2 and wloo[idx] > float(r_out) * wbar_ctx[q]:
                    outlier_mask[idx] = True
                    lam_sample[idx] = 0.0

        # v2.1 all-equal-peers gate (strata 1 and 2)
        if split is not None:
            strata = [0] * n_total
            for idx in range(n_total):
                if group_size_of[idx] >= 2 and pmin[idx] == pmax[idx]:
                    strata[idx] = 2 if pmin[idx] > float(split) else 1
            peer_rows: list[list[float]] = []
            for q, idxs in enumerate(groups):
                gq = len(idxs)
                if gq < 2:
                    peer_rows.append([0.0] * 16)
                    continue
                row16: list[float] = []
                for side in (1, 2):
                    ps0 = ps2 = ps3 = pal = pbe = 0.0
                    for idx in idxs:
                        if strata[idx] != side:
                            continue
                        w = w_list[idx]
                        r = r_list[idx]
                        lv = loo[idx]
                        d = w * (r - lv)
                        ps0 += w
                        ps2 += w * lv
                        ps3 += w * lv * lv
                        pal += d
                        pbe += d * lv
                    row16.extend([ps0, ps2, ps3, pal, pbe, pal * pal, pal * pbe, pbe * pbe])
                peer_rows.append(row16)

            excl_peer = _exclusive_context_sums(peer_rows)
            for idx in range(n_total):
                st = strata[idx]
                if st in (1, 2):
                    q = ctx_of[idx]
                    off = 0 if st == 1 else 8
                    ps0, ps2, ps3, pal, pbe, pal2, pab, pbe2 = excl_peer[q][off : off + 8]
                    cnt = excl[q][0]
                    lam_ext = _ews_lam_scalar(
                        t_ctx[q], cnt, ps0, ps2, ps3, pal, pbe, pal2, pab, pbe2, cnt >= n_min, z_guard
                    )
                    lam_sample[idx] = min(lam_sample[idx], lam_ext)

        # v2.2 mixed-peer plausibility gate
        if c_near is not None:
            for idx in range(n_total):
                gq = group_size_of[idx]
                if gq >= 2 and pmin[idx] != pmax[idx]:
                    q = ctx_of[idx]
                    lv = loo[idx]
                    dlt = t_ctx[q] - lv
                    se = math.sqrt(max(lv * (1.0 - lv), 0.0) / float(gq - 1))
                    plausible = (dlt * (ew_peer[idx] - lv) > 0.0) or (abs(dlt) <= float(c_near) * se)
                    if not plausible:
                        lam_sample[idx] = 0.0

    baselines = [
        (loo[i] + lam_sample[i] * (t_ctx[ctx_of[i]] - loo[i])) if lam_sample[i] > 0.0 else loo[i]
        for i in range(n_total)
    ]
    adv = [r_list[i] - baselines[i] for i in range(n_total)]
    out = _restore_like(adv, rewards)
    if not return_info:
        return out
    info = {
        "lam": lam_sample,
        "t_target": t_ctx,
        "outlier_mask": outlier_mask,
        "outlier_fallback_count": sum(1 for m in outlier_mask if m),
        "outlier_fallback_rate": (sum(1 for m in outlier_mask if m) / float(n_total)) if n_total else 0.0,
        "mean_lam": (sum(lam_sample) / float(n_total)) if n_total else 0.0,
        "active": b_cnt > n_min,
    }
    return out, info


def zeng_js_advantage(
    rewards: Any,
    group_ids: Sequence[int] | Any,
    *,
    fill: float = 0.0,
    return_info: bool = False,
) -> Any:
    """Cross-fitted unweighted James–Stein shrinkage baseline (Zeng et al., arXiv:2511.03710).

    Matches `impl/e1_unbiased_baselines_shrinkage_tilt.py:crossfit_coeffs(..., rule='zeng')`.
    Level-0 unbiased, but ignores score energy `W_q` — causing outlier gradient-MSE blowup
    under `W6_1` when a small fraction of long-dead outlier prompts have large `W_q`.
    """
    r_list = _to_float_list(rewards)
    g_list = _to_int_list(group_ids)
    n_total = len(r_list)
    if len(g_list) != n_total:
        raise ValueError(f"rewards length ({n_total}) must equal group_ids length ({len(g_list)})")

    _, groups = _group_indices(g_list)
    b_cnt = len(groups)

    loo = [fill] * n_total
    ctx_of = [0] * n_total
    # Per-context: [n>=1, n>=2, mu, mu^2, v]
    ctx_rows: list[list[float]] = []
    for q, idxs in enumerate(groups):
        gq = len(idxs)
        rq = [r_list[i] for i in idxs]
        lq = _exclusive_loo_means_py(rq) if gq >= 2 else [fill] * gq
        for k, idx in enumerate(idxs):
            loo[idx] = lq[k]
            ctx_of[idx] = q
        mu = sum(rq) / float(gq) if gq >= 1 else 0.0
        v = (sum((x - mu) ** 2 for x in rq) / float(gq * (gq - 1))) if gq >= 2 else 0.0
        ctx_rows.append([1.0 if gq >= 1 else 0.0, 1.0 if gq >= 2 else 0.0, mu, mu * mu, v])

    excl = _exclusive_context_sums(ctx_rows)
    m_ctx = [0.0] * b_cnt
    c_ctx = [1.0] * b_cnt
    for q in range(b_cnt):
        nb, nb2, sum_mu, sum_mu2, sum_v = excl[q]
        if nb <= 0.0:
            m_ctx[q], c_ctx[q] = 0.0, 1.0
            continue
        mbar = sum_mu / nb
        s = max(sum_mu2 / nb - mbar * mbar, 0.0)
        vbar = (sum_v / nb2) if nb2 > 0.0 else 0.0
        denom = vbar + s
        lam_zeng = (nb / (nb + 1.0)) * (vbar / denom) if denom > 0.0 else 0.0
        m_ctx[q] = mbar
        c_ctx[q] = 1.0 - lam_zeng

    baselines = [(1.0 - c_ctx[ctx_of[i]]) * m_ctx[ctx_of[i]] + c_ctx[ctx_of[i]] * loo[i] for i in range(n_total)]
    adv = [r_list[i] - baselines[i] for i in range(n_total)]
    out = _restore_like(adv, rewards)
    if not return_info:
        return out
    lam_ctx = [1.0 - c for c in c_ctx]
    return out, {
        "m_target": m_ctx,
        "c_loo_weight": c_ctx,
        "mean_lam": (sum(lam_ctx) / float(b_cnt)) if b_cnt else 0.0,
    }


def ebpo_shrinkage_advantage(
    rewards: Any,
    group_ids: Sequence[int] | Any,
    *,
    prior_mean: float | None = None,
    prior_var: float | None = None,
    return_info: bool = False,
) -> Any:
    """Empirical Bayes Policy Optimization baseline (arXiv:2602.05165) for Stage 0b / Exp A4.

    Pulls each prompt's sample mean toward a global prior mean with unweighted variance ratio,
    exposing both self-inclusive shrinkage bias and score-energy outlier MSE inflation.
    """
    r_list = _to_float_list(rewards)
    g_list = _to_int_list(group_ids)
    n_total = len(r_list)
    if len(g_list) != n_total:
        raise ValueError(f"rewards length ({n_total}) must equal group_ids length ({len(g_list)})")
    _, groups = _group_indices(g_list)
    b_cnt = len(groups)
    if b_cnt == 0:
        out = _restore_like([], rewards)
        return (out, {"prior_mean": 0.0, "prior_var": 0.0, "mean_lam": 0.0}) if return_info else out

    group_means = [sum(r_list[i] for i in idxs) / float(len(idxs)) for idxs in groups]
    mu_prior = float(prior_mean) if prior_mean is not None else (sum(group_means) / float(b_cnt))
    if prior_var is not None:
        tau2 = max(float(prior_var), 1e-12)
    else:
        tau2 = sum((m - mu_prior) ** 2 for m in group_means) / float(max(b_cnt - 1, 1))

    within_vars = []
    for idxs, gm in zip(groups, group_means):
        if len(idxs) >= 2:
            within_vars.append(sum((r_list[i] - gm) ** 2 for i in idxs) / float(len(idxs) - 1))
    sigma2 = (sum(within_vars) / float(len(within_vars))) if within_vars else 0.0

    adv = [0.0] * n_total
    lams: list[float] = []
    for idxs, gm in zip(groups, group_means):
        gq = len(idxs)
        s_g = sigma2 / float(max(gq, 1))
        denom = s_g + tau2
        lam = (s_g / denom) if denom > 0.0 else 0.0
        lams.append(lam)
        b_eb = (1.0 - lam) * gm + lam * mu_prior
        for idx in idxs:
            adv[idx] = r_list[idx] - b_eb

    out = _restore_like(adv, rewards)
    if not return_info:
        return out
    return out, {
        "prior_mean": mu_prior,
        "prior_var": tau2,
        "within_var": sigma2,
        "mean_lam": (sum(lams) / float(len(lams))) if lams else 0.0,
    }


def clip_cov_mask_advantage(
    advantages: Any,
    logprobs: Any,
    entropies: Any,
    *,
    ratio: float = 0.05,
    omega: float = 0.0,
    return_info: bool = False,
) -> Any:
    """Cui et al. Clip-Cov (arXiv:2505.22617) high-covariance detachment baseline.

    Computes `C_i = A_i * (logp_i + H_i)` and detaches (zeros) the top `floor(ratio * N)`
    entries satisfying `C_i > omega`. Unbudgeted detachment can reverse policy ascent (`Q2`).
    """
    a_list = _to_float_list(advantages)
    lp_list = _to_float_list(logprobs)
    h_list = _to_float_list(entropies)
    n = len(a_list)
    if len(lp_list) != n or len(h_list) != n:
        raise ValueError("advantages, logprobs, and entropies must have equal length")

    k_detach = int(math.floor(max(0.0, min(1.0, float(ratio))) * n))
    covs = [a_list[i] * (lp_list[i] + h_list[i]) for i in range(n)]
    cands = [i for i in range(n) if math.isfinite(covs[i]) and covs[i] > float(omega) and a_list[i] != 0.0]
    cands.sort(key=lambda i: (-covs[i], i))
    detached_set = set(cands[:k_detach])

    out_list = [0.0 if i in detached_set else a_list[i] for i in range(n)]
    out = _restore_like(out_list, advantages)
    if not return_info:
        return out
    return out, {
        "n_detached": len(detached_set),
        "detached_frac": (len(detached_set) / float(n)) if n else 0.0,
        "detached_mask": [i in detached_set for i in range(n)],
    }


def ar3po_graded_advantage(
    rewards: Any,
    group_ids: Sequence[int] | Any,
    *,
    cached_success_reward: float = 0.49,
    return_info: bool = False,
) -> Any:
    """AR3PO Option II advantage-only cached-success injection on all-zero groups (Exp A4 / Stage 0b).

    Exact on binary rewards, but on graded Safe-vs-Fast tasks (`R in {0, 0.49, 2, 10}`), injecting
    a cached safe solution (`R* = 0.49`) into all-zero hard groups shifts the expected gradient
    against the high-EV jackpot arm (`Q2` graded reversal).
    """
    r_list = _to_float_list(rewards)
    g_list = _to_int_list(group_ids)
    n_total = len(r_list)
    if len(g_list) != n_total:
        raise ValueError("rewards and group_ids must have equal length")
    _, groups = _group_indices(g_list)
    adv = [0.0] * n_total
    n_injected = 0
    for idxs in groups:
        rq = [r_list[i] for i in idxs]
        gq = len(idxs)
        if gq <= 1:
            continue
        if max(rq) <= 0.0:
            # All-zero group: AR3PO Option II injects cached success R* into baseline mean
            b_inj = float(cached_success_reward) / float(gq)
            for idx in idxs:
                adv[idx] = -b_inj
            n_injected += 1
        else:
            lq = _exclusive_loo_means_py(rq)
            for k, idx in enumerate(idxs):
                adv[idx] = rq[k] - lq[k]
    out = _restore_like(adv, rewards)
    if not return_info:
        return out
    return out, {"n_groups_injected": n_injected, "n_groups": len(groups)}


def budget_gate_advantage(
    fresh_adv: Any,
    proposed_adv_or_delta: Any = None,
    *,
    rho: float = 0.10,
    is_delta: bool = True,
    logprobs: Any = None,
    entropies: Any = None,
    tok_energies: Any = None,
    g_norm: float | None = None,
    tok_scale: Any = None,
    order: str = "stat",
    omega: float = 0.0,
    frac_cap: float | None = None,
    n_norm: float | None = None,
    return_info: bool = False,
) -> Any:
    """Certified THM-E13 energy-bounded ascent-preserving perturbation gate.

    Supports two exact modes:
      1. **Token-level Clip-Cov budget gate** (when `logprobs`, `entropies`, `tok_energies`, and
         exact global ungated `g_norm` are provided): matches `impl/e13_energy_replay_gate.py:budget_gate`,
         detaching the longest high-covariance prefix whose cumulative gradient-norm perturbation
         cost stays within `B = rho * g_norm * (1 + 1e-12)`.
      2. **Vector-level perturbation budget gate** (default): delegates directly to
         `rl_audit.fixes.thm_e13_budget_gate(fresh_adv, delta, rho=rho)`, guaranteeing pathwise
         `||U_gate - fresh_adv||_2 <= rho * ||fresh_adv||_2` and `cos(U_gate, fresh_adv) >= sqrt(1 - rho^2)`.
    """
    a_list = _to_float_list(fresh_adv)
    n = len(a_list)

    # Mode 1: Exact token-level THM-E13 budget_gate (matches impl/e13_energy_replay_gate.py)
    if (
        logprobs is not None
        and entropies is not None
        and tok_energies is not None
        and g_norm is not None
    ):
        g_val = float(g_norm)
        if not (rho > 0.0 and math.isfinite(g_val) and g_val > 0.0) or n == 0:
            info_noop: dict[str, Any] = {
                "mode": "token_budget_gate",
                "budget": 0.0,
                "used": 0.0,
                "n_detached": 0,
                "detached_mask": [False] * n,
            }
            return (fresh_adv, info_noop) if return_info else fresh_adv

        lp_list = _to_float_list(logprobs)
        h_list = _to_float_list(entropies)
        w_list = _to_float_list(tok_energies)
        sc_list = [1.0] * n if tok_scale is None else [abs(v) for v in _to_float_list(tok_scale)]
        if not (len(lp_list) == len(h_list) == len(w_list) == len(sc_list) == n):
            raise ValueError("fresh_adv, logprobs, entropies, tok_energies, tok_scale must have equal length")

        denom_n = float(n) if n_norm is None else float(n_norm)
        if order not in ("stat", "ratio"):
            raise ValueError(f"Unknown order {order!r}; expected 'stat' or 'ratio'")

        cands: list[tuple[float, int, float]] = []
        for i in range(n):
            ai = a_list[i]
            wi = max(w_list[i], 0.0)
            sci = sc_list[i]
            cov = ai * (lp_list[i] + h_list[i])
            cost = abs(ai) * math.sqrt(wi) * sci / denom_n
            if math.isfinite(cov) and cov > float(omega) and math.isfinite(cost) and cost > 0.0:
                if order == "stat":
                    key = cov
                else:
                    sgn = 1.0 if ai > 0.0 else -1.0
                    key = sgn * (lp_list[i] + h_list[i]) / (math.sqrt(wi) * sci)
                cands.append((key, i, cost))

        cands.sort(key=lambda item: (-item[0], item[1]))
        budget = float(rho) * g_val
        limit = budget * (1.0 + 1e-12)
        cap = n if frac_cap is None else int(math.floor(float(frac_cap) * n))

        cum = 0.0
        detached = [False] * n
        n_det = 0
        for rank, (_, idx, cost) in enumerate(cands):
            if rank >= cap:
                break
            if cum + cost <= limit:
                cum += cost
                detached[idx] = True
                n_det += 1
            else:
                break

        out_list = [0.0 if detached[i] else a_list[i] for i in range(n)]
        out = _restore_like(out_list, fresh_adv)
        info_tok: dict[str, Any] = {
            "mode": "token_budget_gate",
            "budget": budget,
            "used": cum,
            "n_detached": n_det,
            "detached_mask": detached,
        }
        return (out, info_tok) if return_info else out

    # Mode 2: Vector-level THM-E13 perturbation budget gate via rl_audit.fixes
    if proposed_adv_or_delta is None:
        delta_list = [0.0] * n
    else:
        p_list = _to_float_list(proposed_adv_or_delta)
        if len(p_list) != n:
            raise ValueError(f"fresh_adv length ({n}) must equal proposed length ({len(p_list)})")
        delta_list = p_list if is_delta else [p_list[i] - a_list[i] for i in range(n)]

    gated_list, info_vec = thm_e13_budget_gate(a_list, delta_list, rho=float(rho), return_info=True)
    out = _restore_like(gated_list, fresh_adv)
    return (out, info_vec) if return_info else out


# ===========================================================================
# 4. verl-Compatible Advantage Dispatcher
# ===========================================================================


def verl_compute_advantage_hook(
    token_level_rewards: Any,
    response_mask: Any,
    index: Sequence[Any] | Any,
    *,
    norm_adv_by_std_in_grpo: bool = False,
    epsilon: float = 1e-6,
    estimator: str | None = None,
    lengths: Any = None,
    beta: float = 0.35,
    l0: float = 0.0,
    l1: float = 1.0,
    energies: Any = None,
) -> tuple[Any, Any]:
    """Drop-in `verl` advantage hook matching `(token_level_rewards, response_mask, index, ...)`.

    Compatible with `rl_audit.torch_probe.adapt_verl_advantage` (when `estimator=None`, selects
    `grpo_std` if `norm_adv_by_std_in_grpo=True` else `exact_loo`) as well as explicit estimators
    `{'exact_loo', 'grpo_std', 'thm_e9_lp', 'naive_loo_alp', 'bf16_rtn_loo', 'keyed_sr_loo',
    'ews_v22', 'zeng_js', 'ebpo'}`.
    """
    est = estimator or ("grpo_std" if norm_adv_by_std_in_grpo else "exact_loo")
    if _is_torch(token_level_rewards):
        scores = token_level_rewards.sum(dim=-1)
        mask_f = response_mask.to(dtype=token_level_rewards.dtype)
        seq_lens = mask_f.sum(dim=-1) if lengths is None else lengths.to(dtype=token_level_rewards.dtype)
        idx_list = _to_int_list(index)
        _, groups = _group_indices(idx_list)

        if est in ("ews_v22", "thm_e5_ews_v22"):
            adv_1d = ews_v22_shrinkage_advantage(scores, idx_list, energies=energies)
        elif est in ("zeng_js", "zeng_js_2511"):
            adv_1d = zeng_js_advantage(scores, idx_list)
        elif est in ("ebpo", "ebpo_2602"):
            adv_1d = ebpo_shrinkage_advantage(scores, idx_list)
        else:
            # Preserves autograd graph cleanly for probe_torch_advantage!
            adv_parts = _torch.zeros_like(scores)
            for idxs in groups:
                idx_t = _torch.tensor(idxs, dtype=_torch.long, device=scores.device)
                g_scores = scores.index_select(0, idx_t)
                g_lens = seq_lens.index_select(0, idx_t)
                if est == "exact_loo":
                    g_adv = exact_loo_advantage(g_scores)
                elif est == "grpo_std":
                    g_adv = grpo_std_advantage(g_scores, eps=epsilon)
                elif est == "thm_e9_lp":
                    g_adv = thm_e9_lp_advantage(g_scores, g_lens, beta=beta, l0=l0, l1=l1)
                elif est in ("naive_loo_alp", "alp_naive"):
                    g_adv = naive_loo_alp_advantage(g_scores, g_lens, beta=beta, l0=l0, l1=l1)
                elif est == "bf16_rtn_loo":
                    g_adv = bf16_rtn_loo_advantage(g_scores).to(scores.dtype)
                elif est == "keyed_sr_loo":
                    g_adv = keyed_sr_loo_advantage(g_scores).to(scores.dtype)
                else:
                    raise ValueError(f"Unknown verl advantage estimator: {est!r}")
                adv_parts = adv_parts.index_put((idx_t,), g_adv.to(scores.dtype))
            adv_1d = adv_parts

        adv_tok = adv_1d.unsqueeze(-1) * mask_f
        return adv_tok, adv_tok

    # Pure-Python nested list fallback: token_level_rewards is list[list[float]]
    scores_py = [float(sum(row)) for row in token_level_rewards]
    lens_py = (
        [float(sum(row)) for row in response_mask]
        if lengths is None
        else [float(x) for x in lengths]
    )
    idx_py = _to_int_list(index)
    if est in ("ews_v22", "thm_e5_ews_v22"):
        adv_py = ews_v22_shrinkage_advantage(scores_py, idx_py, energies=energies)
    elif est in ("zeng_js", "zeng_js_2511"):
        adv_py = zeng_js_advantage(scores_py, idx_py)
    elif est in ("ebpo", "ebpo_2602"):
        adv_py = ebpo_shrinkage_advantage(scores_py, idx_py)
    else:
        _, groups = _group_indices(idx_py)
        adv_py = [0.0] * len(scores_py)
        for idxs in groups:
            g_r = [scores_py[i] for i in idxs]
            g_l = [lens_py[i] for i in idxs]
            if est == "exact_loo":
                g_a = exact_loo_advantage(g_r)
            elif est == "grpo_std":
                g_a = grpo_std_advantage(g_r, eps=epsilon)
            elif est == "thm_e9_lp":
                g_a = thm_e9_lp_advantage(g_r, g_l, beta=beta, l0=l0, l1=l1)
            elif est in ("naive_loo_alp", "alp_naive"):
                g_a = naive_loo_alp_advantage(g_r, g_l, beta=beta, l0=l0, l1=l1)
            elif est == "bf16_rtn_loo":
                g_a = bf16_rtn_loo_advantage(g_r)
            elif est == "keyed_sr_loo":
                g_a = keyed_sr_loo_advantage(g_r)
            else:
                raise ValueError(f"Unknown verl advantage estimator: {est!r}")
            for k, i in enumerate(idxs):
                adv_py[i] = float(g_a[k])

    adv_tok_py = [[adv_py[r] * float(m) for m in mask_row] for r, mask_row in enumerate(response_mask)]
    return adv_tok_py, adv_tok_py
