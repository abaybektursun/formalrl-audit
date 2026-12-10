"""Pure-CPU Python AST -> Mini-SSA Tile IR -> Z3 (QF_LIA + QF_BV) Static Verifier for Triton Kernels.

Iteration 2+ Architecture:
  - Strict 15 ms per-query Z3 timeout -> UNKNOWN pass-through.
  - Concrete witness self-verification (zero-FP lock).
  - Single-context + single-solver push/pop reuse + access deduplication (fast p50/p95).
  - Canonical tl.arange lane identity with 2D row/col broadcast separation.
  - Logical Strided Safety Theorem + Symbolic Product Proxy linearization for Check 1A.
  - Four checks:
      * Check 1A (1A_OOB): Symbolic out-of-bounds tl.load / tl.store detection.
      * Check 1B (1B_MASKED_REDUCTION_LEAK): Masked-reduction OOB lane leak at tl.sum / tl.max / tl.min
        and cross-tile loop-variant vector accumulator pollution.
      * Check 1C (1C_NAN_TAINT): Unintentional IEEE-754 0.0*(±inf) / (±inf)-(±inf) NaN taint reaching
        reduction or store sinks unsanitized.
      * Check 1D (1D_ARANGE_POW2): QF_BV tl.arange power-of-2 & constexpr check + strictly advisory
        AxisInfo/vec4 alignment and SM90/SM100/SM120 SMEM/register ceiling estimates.
"""

from __future__ import annotations

import ast
import copy
import math
import time
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Literal, Optional

import z3


Z3_TIMEOUT_MS = 15
HARD_KERNEL_BUDGET_MS = 200.0
# PyTorch CUDA caching allocator minimum block granularity (512 bytes)
CUDA_ALLOCATOR_GRANULARITY_BYTES = 512


# =============================================================================
# Public Result Dataclasses
# =============================================================================

@dataclass
class Witness:
    check_id: str
    kernel_name: str
    lineno: int
    summary: str
    model_values: dict[str, Any]
    verified_concretely: bool
    evidence: dict[str, Any] = field(default_factory=dict)


@dataclass
class AdvisoryReport:
    kernel_name: str
    vec4_aligned: Optional[bool] = None
    vec4_notes: list[str] = field(default_factory=list)
    est_smem_bytes: int = 0
    est_regs_per_thread: int = 0
    sm_warnings: list[str] = field(default_factory=list)
    soft_warnings: list[str] = field(default_factory=list)


@dataclass
class KernelAuditResult:
    kernel_name: str
    status: Literal["PASS", "REJECT", "UNKNOWN"]
    check_statuses: dict[str, Literal["PASS", "REJECT", "UNKNOWN"]]
    witnesses: list[Witness]
    advisories: AdvisoryReport
    unknown_reasons: list[str]
    elapsed_ms: float


@dataclass
class ModuleAuditResult:
    status: Literal["PASS", "REJECT", "UNKNOWN"]
    kernels: list[KernelAuditResult]
    reject_checks: list[str]
    witnesses: list[Witness]
    unknown_reasons: list[str]
    elapsed_ms: float


# =============================================================================
# Symbolic Integer / Boolean Expression IR (SExpr)
# =============================================================================

class SExpr:
    """Base class for integer/boolean symbolic expressions that lower to Z3 and evaluate concretely."""


@dataclass(frozen=True)
class SConst(SExpr):
    val: int


@dataclass(frozen=True)
class SVar(SExpr):
    name: str


@dataclass(frozen=True)
class SBinOp(SExpr):
    op: str  # "+", "-", "*", "//", "%"
    left: SExpr
    right: SExpr


@dataclass(frozen=True)
class SUnOp(SExpr):
    op: str  # "-"
    operand: SExpr


@dataclass(frozen=True)
class SMinMax(SExpr):
    kind: str  # "min", "max"
    left: SExpr
    right: SExpr


@dataclass(frozen=True)
class SBool(SExpr):
    val: bool


@dataclass(frozen=True)
class SBoolVar(SExpr):
    name: str


@dataclass(frozen=True)
class SCmp(SExpr):
    op: str  # "<", "<=", ">", ">=", "==", "!="
    left: SExpr
    right: SExpr


@dataclass(frozen=True)
class SAnd(SExpr):
    items: tuple[SExpr, ...]


@dataclass(frozen=True)
class SOr(SExpr):
    items: tuple[SExpr, ...]


@dataclass(frozen=True)
class SNot(SExpr):
    item: SExpr


def s_add(a: Optional[SExpr], b: Optional[SExpr]) -> Optional[SExpr]:
    if a is None or b is None:
        return None
    if isinstance(a, SConst) and isinstance(b, SConst):
        return SConst(a.val + b.val)
    if isinstance(a, SConst) and a.val == 0:
        return b
    if isinstance(b, SConst) and b.val == 0:
        return a
    return SBinOp("+", a, b)


def s_sub(a: Optional[SExpr], b: Optional[SExpr]) -> Optional[SExpr]:
    if a is None or b is None:
        return None
    if isinstance(a, SConst) and isinstance(b, SConst):
        return SConst(a.val - b.val)
    if isinstance(b, SConst) and b.val == 0:
        return a
    if a == b:
        return SConst(0)
    return SBinOp("-", a, b)


def s_mul(a: Optional[SExpr], b: Optional[SExpr]) -> Optional[SExpr]:
    if a is None or b is None:
        return None
    if isinstance(a, SConst) and isinstance(b, SConst):
        return SConst(a.val * b.val)
    if (isinstance(a, SConst) and a.val == 0) or (isinstance(b, SConst) and b.val == 0):
        return SConst(0)
    if isinstance(a, SConst) and a.val == 1:
        return b
    if isinstance(b, SConst) and b.val == 1:
        return a
    return SBinOp("*", a, b)


def s_floordiv(a: Optional[SExpr], b: Optional[SExpr]) -> Optional[SExpr]:
    if a is None or b is None:
        return None
    if isinstance(b, SConst):
        if b.val == 0:
            return None
        if b.val == 1:
            return a
        if isinstance(a, SConst):
            return SConst(a.val // b.val)
    return SBinOp("//", a, b)


def s_mod(a: Optional[SExpr], b: Optional[SExpr]) -> Optional[SExpr]:
    if a is None or b is None:
        return None
    if isinstance(b, SConst):
        if b.val == 0:
            return None
        if b.val == 1:
            return SConst(0)
        if isinstance(a, SConst):
            return SConst(a.val % b.val)
    return SBinOp("%", a, b)


def s_cdiv(a: Optional[SExpr], b: Optional[SExpr]) -> Optional[SExpr]:
    if a is None or b is None:
        return None
    if isinstance(a, SConst) and isinstance(b, SConst) and b.val > 0:
        return SConst((a.val + b.val - 1) // b.val)
    return s_floordiv(s_sub(s_add(a, b), SConst(1)), b)


def s_and(*items: Optional[SExpr]) -> SExpr:
    flat: list[SExpr] = []
    for it in items:
        if it is None:
            continue
        if isinstance(it, SBool):
            if not it.val:
                return SBool(False)
            continue
        if isinstance(it, SAnd):
            flat.extend(it.items)
        else:
            flat.append(it)
    if not flat:
        return SBool(True)
    if len(flat) == 1:
        return flat[0]
    return SAnd(tuple(flat))


def s_or(*items: Optional[SExpr]) -> SExpr:
    flat: list[SExpr] = []
    for it in items:
        if it is None:
            continue
        if isinstance(it, SBool):
            if it.val:
                return SBool(True)
            continue
        if isinstance(it, SOr):
            flat.extend(it.items)
        else:
            flat.append(it)
    if not flat:
        return SBool(False)
    if len(flat) == 1:
        return flat[0]
    return SOr(tuple(flat))


def s_not(item: Optional[SExpr]) -> Optional[SExpr]:
    if item is None:
        return None
    if isinstance(item, SBool):
        return SBool(not item.val)
    if isinstance(item, SNot):
        return item.item
    return SNot(item)


def sexpr_rename_vars(expr: Optional[SExpr], mapping: dict[str, str]) -> Optional[SExpr]:
    if expr is None or not mapping:
        return expr
    if isinstance(expr, (SConst, SBool, SBoolVar)):
        return expr
    if isinstance(expr, SVar):
        return SVar(mapping.get(expr.name, expr.name))
    if isinstance(expr, SUnOp):
        return SUnOp(expr.op, sexpr_rename_vars(expr.operand, mapping))  # type: ignore[arg-type]
    if isinstance(expr, SBinOp):
        return SBinOp(
            expr.op,
            sexpr_rename_vars(expr.left, mapping),   # type: ignore[arg-type]
            sexpr_rename_vars(expr.right, mapping),  # type: ignore[arg-type]
        )
    if isinstance(expr, SMinMax):
        return SMinMax(
            expr.kind,
            sexpr_rename_vars(expr.left, mapping),   # type: ignore[arg-type]
            sexpr_rename_vars(expr.right, mapping),  # type: ignore[arg-type]
        )
    if isinstance(expr, SCmp):
        return SCmp(
            expr.op,
            sexpr_rename_vars(expr.left, mapping),   # type: ignore[arg-type]
            sexpr_rename_vars(expr.right, mapping),  # type: ignore[arg-type]
        )
    if isinstance(expr, SAnd):
        return s_and(*(sexpr_rename_vars(x, mapping) for x in expr.items))
    if isinstance(expr, SOr):
        return s_or(*(sexpr_rename_vars(x, mapping) for x in expr.items))
    if isinstance(expr, SNot):
        return s_not(sexpr_rename_vars(expr.item, mapping))
    return expr


def sexpr_vars(expr: Optional[SExpr]) -> set[str]:
    out: set[str] = set()
    if expr is None:
        return out
    stack = [expr]
    while stack:
        cur = stack.pop()
        if isinstance(cur, (SVar, SBoolVar)):
            out.add(cur.name)
        elif isinstance(cur, SBinOp):
            stack.append(cur.left)
            stack.append(cur.right)
        elif isinstance(cur, SUnOp):
            stack.append(cur.operand)
        elif isinstance(cur, SMinMax):
            stack.append(cur.left)
            stack.append(cur.right)
        elif isinstance(cur, SCmp):
            stack.append(cur.left)
            stack.append(cur.right)
        elif isinstance(cur, (SAnd, SOr)):
            stack.extend(cur.items)
        elif isinstance(cur, SNot):
            stack.append(cur.item)
    return out


def sexpr_bool_vars(expr: Optional[SExpr]) -> set[str]:
    out: set[str] = set()
    if expr is None:
        return out
    stack = [expr]
    while stack:
        cur = stack.pop()
        if isinstance(cur, SBoolVar):
            out.add(cur.name)
        elif isinstance(cur, (SAnd, SOr)):
            stack.extend(cur.items)
        elif isinstance(cur, SNot):
            stack.append(cur.item)
    return out


def sexpr_key(expr: Optional[SExpr]) -> str:
    if expr is None:
        return "None"
    if isinstance(expr, SConst):
        return str(expr.val)
    if isinstance(expr, SVar):
        return expr.name
    if isinstance(expr, SBinOp):
        return f"({sexpr_key(expr.left)}{expr.op}{sexpr_key(expr.right)})"
    if isinstance(expr, SUnOp):
        return f"({expr.op}{sexpr_key(expr.operand)})"
    return repr(expr)


def sexpr_eval_concrete(
    expr: SExpr,
    int_env: dict[str, int],
    bool_env: Optional[dict[str, bool]] = None,
    strict_nonneg_div: bool = False,
) -> tuple[bool, Any]:
    """Independently evaluate an SExpr in plain Python arithmetic."""
    benv = bool_env or {}
    if isinstance(expr, SConst):
        return True, expr.val
    if isinstance(expr, SBool):
        return True, expr.val
    if isinstance(expr, SVar):
        if expr.name in int_env:
            return True, int_env[expr.name]
        return False, None
    if isinstance(expr, SBoolVar):
        if expr.name in benv:
            return True, benv[expr.name]
        return False, None
    if isinstance(expr, SUnOp):
        ok, v = sexpr_eval_concrete(expr.operand, int_env, benv, strict_nonneg_div)
        if not ok or not isinstance(v, int):
            return False, None
        return True, -v
    if isinstance(expr, SBinOp):
        ok1, l = sexpr_eval_concrete(expr.left, int_env, benv, strict_nonneg_div)
        ok2, r = sexpr_eval_concrete(expr.right, int_env, benv, strict_nonneg_div)
        if not (ok1 and ok2) or not isinstance(l, int) or not isinstance(r, int):
            return False, None
        if expr.op == "+":
            return True, l + r
        if expr.op == "-":
            return True, l - r
        if expr.op == "*":
            return True, l * r
        if expr.op == "//":
            if r <= 0 or (strict_nonneg_div and l < 0):
                return False, None
            return True, l // r
        if expr.op == "%":
            if r <= 0 or (strict_nonneg_div and l < 0):
                return False, None
            return True, l % r
        return False, None
    if isinstance(expr, SMinMax):
        ok1, l = sexpr_eval_concrete(expr.left, int_env, benv, strict_nonneg_div)
        ok2, r = sexpr_eval_concrete(expr.right, int_env, benv, strict_nonneg_div)
        if not (ok1 and ok2):
            return False, None
        return True, (min(l, r) if expr.kind == "min" else max(l, r))
    if isinstance(expr, SCmp):
        ok1, l = sexpr_eval_concrete(expr.left, int_env, benv, strict_nonneg_div)
        ok2, r = sexpr_eval_concrete(expr.right, int_env, benv, strict_nonneg_div)
        if not (ok1 and ok2):
            return False, None
        if expr.op == "<":
            return True, l < r
        if expr.op == "<=":
            return True, l <= r
        if expr.op == ">":
            return True, l > r
        if expr.op == ">=":
            return True, l >= r
        if expr.op == "==":
            return True, l == r
        if expr.op == "!=":
            return True, l != r
        return False, None
    if isinstance(expr, SAnd):
        for it in expr.items:
            ok, v = sexpr_eval_concrete(it, int_env, benv, strict_nonneg_div)
            if not ok or not isinstance(v, bool):
                return False, None
            if not v:
                return True, False
        return True, True
    if isinstance(expr, SOr):
        for it in expr.items:
            ok, v = sexpr_eval_concrete(it, int_env, benv, strict_nonneg_div)
            if not ok or not isinstance(v, bool):
                return False, None
            if v:
                return True, True
        return True, False
    if isinstance(expr, SNot):
        ok, v = sexpr_eval_concrete(expr.item, int_env, benv, strict_nonneg_div)
        if not ok or not isinstance(v, bool):
            return False, None
        return True, not v
    return False, None


def _flatten_mul_factors(expr: SExpr) -> list[SExpr]:
    if isinstance(expr, SBinOp) and expr.op == "*":
        return _flatten_mul_factors(expr.left) + _flatten_mul_factors(expr.right)
    return [expr]


def _flatten_add_terms(expr: SExpr) -> list[tuple[int, SExpr]]:
    """Return list of (+1/-1, term) for top-level sums/differences."""
    if isinstance(expr, SBinOp) and expr.op == "+":
        return _flatten_add_terms(expr.left) + _flatten_add_terms(expr.right)
    if isinstance(expr, SBinOp) and expr.op == "-":
        return _flatten_add_terms(expr.left) + [(-s, t) for s, t in _flatten_add_terms(expr.right)]
    return [(1, expr)]


def _canonical_prod_key(expr: SExpr) -> str:
    factors = _flatten_mul_factors(expr)
    keys = sorted(sexpr_key(f) for f in factors)
    return "__prod_" + "_X_".join(keys)


class Z3Lowerer:
    """Lowers SExpr to Z3 QF_LIA expressions on a single z3.Context.

    Optionally supports product-proxy linearization (replacing non-linear products of
    symbolic dimensions like `heads * queries` with a shared positive proxy variable
    so `pid < heads * queries` proves `0 <= pid < heads * queries` in QF_LIA!).
    """

    def __init__(
        self,
        ctx: z3.Context,
        concrete_ints: Optional[dict[str, int]] = None,
        enable_prod_proxy: bool = False,
    ):
        self.ctx = ctx
        self.concrete_ints = concrete_ints or {}
        self.enable_prod_proxy = enable_prod_proxy
        self.int_vars: dict[str, z3.ArithRef] = {}
        self.bool_vars: dict[str, z3.BoolRef] = {}
        self.proxy_vars: dict[str, z3.ArithRef] = {}
        self.saw_nonlinear = False

    def get_int(self, name: str) -> z3.ArithRef:
        if name in self.concrete_ints:
            return z3.IntVal(self.concrete_ints[name], ctx=self.ctx)
        if name not in self.int_vars:
            self.int_vars[name] = z3.Int(name, ctx=self.ctx)
        return self.int_vars[name]

    def get_bool(self, name: str) -> z3.BoolRef:
        if name not in self.bool_vars:
            self.bool_vars[name] = z3.Bool(name, ctx=self.ctx)
        return self.bool_vars[name]

    def lower(self, expr: Optional[SExpr]) -> Optional[z3.ExprRef]:
        if expr is None:
            return None
        if isinstance(expr, SConst):
            return z3.IntVal(expr.val, ctx=self.ctx)
        if isinstance(expr, SBool):
            return z3.BoolVal(expr.val, ctx=self.ctx)
        if isinstance(expr, SVar):
            return self.get_int(expr.name)
        if isinstance(expr, SBoolVar):
            return self.get_bool(expr.name)
        if isinstance(expr, SUnOp):
            inner = self.lower(expr.operand)
            if inner is None:
                return None
            return -inner
        if isinstance(expr, SBinOp):
            if expr.op == "*":
                l = self.lower(expr.left)
                r = self.lower(expr.right)
                if l is not None and r is not None:
                    if z3.is_int_value(l) or z3.is_int_value(r):
                        return l * r
                # Non-linear product:
                if self.enable_prod_proxy:
                    # Only proxy products of positive host dimensions (no lane/pid/loop vars)
                    vs = sexpr_vars(expr)
                    if not any(v.startswith(("lane_", "pid_", "_k_", "_swiz_")) for v in vs):
                        pkey = _canonical_prod_key(expr)
                        if pkey not in self.proxy_vars:
                            self.proxy_vars[pkey] = z3.Int(pkey, ctx=self.ctx)
                        return self.proxy_vars[pkey]
                self.saw_nonlinear = True
                return None

            l = self.lower(expr.left)
            r = self.lower(expr.right)
            if l is None or r is None:
                return None
            if expr.op == "+":
                return l + r
            if expr.op == "-":
                return l - r
            if expr.op == "//":
                if not z3.is_int_value(r):
                    self.saw_nonlinear = True
                    return None
                if r.as_long() <= 0:
                    return None
                return l / r
            if expr.op == "%":
                if not z3.is_int_value(r):
                    self.saw_nonlinear = True
                    return None
                if r.as_long() <= 0:
                    return None
                return l % r
            return None
        if isinstance(expr, SMinMax):
            l = self.lower(expr.left)
            r = self.lower(expr.right)
            if l is None or r is None:
                return None
            if expr.kind == "min":
                return z3.If(l <= r, l, r, ctx=self.ctx)
            return z3.If(l >= r, l, r, ctx=self.ctx)
        if isinstance(expr, SCmp):
            l = self.lower(expr.left)
            r = self.lower(expr.right)
            if l is None or r is None:
                return None
            if expr.op == "<":
                return l < r
            if expr.op == "<=":
                return l <= r
            if expr.op == ">":
                return l > r
            if expr.op == ">=":
                return l >= r
            if expr.op == "==":
                return l == r
            if expr.op == "!=":
                return l != r
            return None
        if isinstance(expr, SAnd):
            parts = [self.lower(x) for x in expr.items]
            if any(p is None for p in parts):
                return None
            return z3.And(*parts)
        if isinstance(expr, SOr):
            parts = [self.lower(x) for x in expr.items]
            if any(p is None for p in parts):
                return None
            return z3.Or(*parts)
        if isinstance(expr, SNot):
            inner = self.lower(expr.item)
            if inner is None:
                return None
            return z3.Not(inner, ctx=self.ctx)
        return None


# =============================================================================
# Abstract Float Domain (Checks 1B & 1C)
# =============================================================================

class FpAbs(Enum):
    ZERO = "ZERO"                      # exact 0.0
    UNDERFLOW_TINY = "UNDERFLOW_TINY"  # exp(<= -15 - m) ~ < 1e-7 (advisory, not hard-reject!)
    POS_STRICT = "POS_STRICT"          # finite and strictly > 0.0 (significant magnitude)
    NONNEG = "NONNEG"                  # finite and >= 0.0
    FINITE_NONZERO = "FINITE_NONZERO"  # finite and provably != 0.0
    FINITE = "FINITE"                  # finite, sign/zero unknown
    NEG_INF = "NEG_INF"                # exact -inf
    POS_INF = "POS_INF"                # exact +inf
    NAN = "NAN"                        # unintentional arithmetic NaN (0*(±inf), inf-inf, etc.)
    UNKNOWN = "UNKNOWN"                # completely unknown


@dataclass(frozen=True)
class FpVal:
    state: FpAbs
    const: Optional[float] = None
    neg_sat: bool = False  # True if provably <= -15.0 (e.g., -softcap / temperature from other=-inf)

    @staticmethod
    def from_const(c: float, is_explicit_nan: bool = False) -> "FpVal":
        if math.isnan(c):
            return FpVal(FpAbs.UNKNOWN if is_explicit_nan else FpAbs.NAN, None)
        if math.isinf(c):
            return FpVal(FpAbs.POS_INF if c > 0 else FpAbs.NEG_INF, c)
        if c == 0.0:
            return FpVal(FpAbs.ZERO, 0.0)
        if c > 0.0:
            return FpVal(FpAbs.POS_STRICT, c)
        return FpVal(FpAbs.FINITE_NONZERO, c, neg_sat=(c <= -15.0))

    def is_finite(self) -> bool:
        return self.state in (
            FpAbs.ZERO,
            FpAbs.UNDERFLOW_TINY,
            FpAbs.POS_STRICT,
            FpAbs.NONNEG,
            FpAbs.FINITE_NONZERO,
            FpAbs.FINITE,
        )

    def is_inf(self) -> bool:
        return self.state in (FpAbs.NEG_INF, FpAbs.POS_INF)

    def is_provably_nonzero_significant(self) -> bool:
        return self.state in (
            FpAbs.POS_STRICT,
            FpAbs.FINITE_NONZERO,
            FpAbs.NEG_INF,
            FpAbs.POS_INF,
            FpAbs.NAN,
        )


def fp_join(a: FpVal, b: FpVal) -> FpVal:
    if a == b:
        return a
    if a.state == FpAbs.NAN and b.state == FpAbs.NAN:
        return FpVal(FpAbs.NAN)
    if a.state == FpAbs.UNKNOWN or b.state == FpAbs.UNKNOWN:
        return FpVal(FpAbs.UNKNOWN)
    if a.state == FpAbs.NAN or b.state == FpAbs.NAN:
        return FpVal(FpAbs.UNKNOWN)
    if a.is_finite() and b.is_finite():
        if a.state == FpAbs.ZERO and b.state == FpAbs.ZERO:
            return FpVal(FpAbs.ZERO, 0.0)
        if a.state in (FpAbs.ZERO, FpAbs.UNDERFLOW_TINY, FpAbs.POS_STRICT, FpAbs.NONNEG) and b.state in (
            FpAbs.ZERO, FpAbs.UNDERFLOW_TINY, FpAbs.POS_STRICT, FpAbs.NONNEG
        ):
            if a.state == FpAbs.POS_STRICT and b.state == FpAbs.POS_STRICT:
                return FpVal(FpAbs.POS_STRICT)
            return FpVal(FpAbs.NONNEG)
        return FpVal(FpAbs.FINITE, neg_sat=(a.neg_sat and b.neg_sat))
    return FpVal(FpAbs.UNKNOWN)


def fp_neg(a: FpVal) -> FpVal:
    if a.const is not None:
        return FpVal.from_const(-a.const)
    if a.state == FpAbs.ZERO:
        return FpVal(FpAbs.ZERO, 0.0)
    if a.state == FpAbs.NEG_INF:
        return FpVal(FpAbs.POS_INF, float("inf"))
    if a.state == FpAbs.POS_INF:
        return FpVal(FpAbs.NEG_INF, float("-inf"))
    if a.state in (FpAbs.POS_STRICT, FpAbs.FINITE_NONZERO):
        return FpVal(FpAbs.FINITE_NONZERO)
    if a.state in (FpAbs.NONNEG, FpAbs.FINITE, FpAbs.UNDERFLOW_TINY):
        return FpVal(FpAbs.FINITE)
    return a


def fp_abs(a: FpVal) -> FpVal:
    if a.const is not None:
        return FpVal.from_const(abs(a.const))
    if a.state == FpAbs.ZERO:
        return FpVal(FpAbs.ZERO, 0.0)
    if a.state in (FpAbs.NEG_INF, FpAbs.POS_INF):
        return FpVal(FpAbs.POS_INF, float("inf"))
    if a.state in (FpAbs.POS_STRICT, FpAbs.FINITE_NONZERO):
        return FpVal(FpAbs.POS_STRICT)
    if a.state in (FpAbs.NONNEG, FpAbs.FINITE, FpAbs.UNDERFLOW_TINY):
        return FpVal(FpAbs.NONNEG)
    return a


def fp_add(a: FpVal, b: FpVal) -> FpVal:
    if a.state == FpAbs.NAN or b.state == FpAbs.NAN:
        return FpVal(FpAbs.NAN)
    if a.const is not None and b.const is not None:
        return FpVal.from_const(a.const + b.const)
    if (a.state == FpAbs.POS_INF and b.state == FpAbs.NEG_INF) or (
        a.state == FpAbs.NEG_INF and b.state == FpAbs.POS_INF
    ):
        return FpVal(FpAbs.NAN)
    if a.state == FpAbs.NEG_INF and (b.is_finite() or b.state == FpAbs.NEG_INF):
        return FpVal(FpAbs.NEG_INF, float("-inf"))
    if b.state == FpAbs.NEG_INF and (a.is_finite() or a.state == FpAbs.NEG_INF):
        return FpVal(FpAbs.NEG_INF, float("-inf"))
    if a.state == FpAbs.POS_INF and (b.is_finite() or b.state == FpAbs.POS_INF):
        return FpVal(FpAbs.POS_INF, float("inf"))
    if b.state == FpAbs.POS_INF and (a.is_finite() or a.state == FpAbs.POS_INF):
        return FpVal(FpAbs.POS_INF, float("inf"))
    if a.state == FpAbs.ZERO:
        return b
    if b.state == FpAbs.ZERO:
        return a
    if a.is_finite() and b.is_finite():
        if a.state == FpAbs.POS_STRICT and b.state in (FpAbs.POS_STRICT, FpAbs.NONNEG, FpAbs.UNDERFLOW_TINY):
            return FpVal(FpAbs.POS_STRICT)
        if b.state == FpAbs.POS_STRICT and a.state in (FpAbs.POS_STRICT, FpAbs.NONNEG, FpAbs.UNDERFLOW_TINY):
            return FpVal(FpAbs.POS_STRICT)
        if a.state in (FpAbs.NONNEG, FpAbs.UNDERFLOW_TINY) and b.state in (FpAbs.NONNEG, FpAbs.UNDERFLOW_TINY):
            return FpVal(FpAbs.NONNEG)
        return FpVal(FpAbs.FINITE, neg_sat=(a.neg_sat and b.state in (FpAbs.FINITE, FpAbs.FINITE_NONZERO)) or (b.neg_sat and a.state in (FpAbs.FINITE, FpAbs.FINITE_NONZERO)))
    return FpVal(FpAbs.UNKNOWN)


def fp_sub(a: FpVal, b: FpVal) -> FpVal:
    res = fp_add(a, fp_neg(b))
    # Preserve neg_sat when subtracting a finite row-max `m` from a negative-saturated value (e.g., -22.0 - m_p)
    if a.neg_sat and b.is_finite() and res.is_finite():
        return FpVal(res.state, res.const, neg_sat=True)
    return res


def fp_mul(a: FpVal, b: FpVal) -> FpVal:
    if a.state == FpAbs.NAN or b.state == FpAbs.NAN:
        return FpVal(FpAbs.NAN)
    if (a.state == FpAbs.ZERO and b.is_inf()) or (b.state == FpAbs.ZERO and a.is_inf()):
        return FpVal(FpAbs.NAN)
    if a.const is not None and b.const is not None:
        return FpVal.from_const(a.const * b.const)
    if a.state == FpAbs.ZERO and b.is_finite():
        return FpVal(FpAbs.ZERO, 0.0)
    if b.state == FpAbs.ZERO and a.is_finite():
        return FpVal(FpAbs.ZERO, 0.0)
    if a.is_inf() and b.state == FpAbs.POS_STRICT:
        return a
    if b.is_inf() and a.state == FpAbs.POS_STRICT:
        return b
    if a.is_inf() and b.const is not None and b.const < 0:
        return fp_neg(a)
    if b.is_inf() and a.const is not None and a.const < 0:
        return fp_neg(b)
    if a.is_finite() and b.is_finite():
        if a.state == FpAbs.POS_STRICT and b.state == FpAbs.POS_STRICT:
            return FpVal(FpAbs.POS_STRICT)
        if a.state in (FpAbs.POS_STRICT, FpAbs.FINITE_NONZERO) and b.state in (
            FpAbs.POS_STRICT, FpAbs.FINITE_NONZERO
        ):
            return FpVal(FpAbs.FINITE_NONZERO)
        if a.state in (FpAbs.POS_STRICT, FpAbs.NONNEG, FpAbs.UNDERFLOW_TINY) and b.state in (
            FpAbs.POS_STRICT, FpAbs.NONNEG, FpAbs.UNDERFLOW_TINY
        ):
            return FpVal(FpAbs.NONNEG)
        return FpVal(FpAbs.FINITE)
    return FpVal(FpAbs.UNKNOWN)


def fp_div(a: FpVal, b: FpVal) -> FpVal:
    if a.state == FpAbs.NAN or b.state == FpAbs.NAN:
        return FpVal(FpAbs.NAN)
    if a.state == FpAbs.ZERO and b.state == FpAbs.ZERO:
        return FpVal(FpAbs.NAN)
    if a.is_inf() and b.is_inf():
        return FpVal(FpAbs.NAN)
    if a.const is not None and b.const is not None and b.const != 0.0:
        return FpVal.from_const(a.const / b.const)
    if a.state == FpAbs.ZERO and b.is_finite():
        return FpVal(FpAbs.ZERO, 0.0)
    if a.is_inf() and (b.state == FpAbs.POS_STRICT or b.state == FpAbs.FINITE):
        if b.const is not None and b.const < 0:
            return fp_neg(a)
        return a
    if a.is_finite() and b.is_finite():
        if a.state == FpAbs.POS_STRICT and b.state == FpAbs.POS_STRICT:
            return FpVal(FpAbs.POS_STRICT)
        if a.state in (FpAbs.POS_STRICT, FpAbs.FINITE_NONZERO) and b.state in (
            FpAbs.POS_STRICT, FpAbs.FINITE_NONZERO
        ):
            return FpVal(FpAbs.FINITE_NONZERO)
        return FpVal(FpAbs.FINITE)
    return FpVal(FpAbs.UNKNOWN)


def fp_exp(a: FpVal) -> FpVal:
    if a.state == FpAbs.NAN:
        return FpVal(FpAbs.NAN)
    if a.state == FpAbs.NEG_INF:
        return FpVal(FpAbs.ZERO, 0.0)
    if a.state == FpAbs.POS_INF:
        return FpVal(FpAbs.POS_INF, float("inf"))
    if a.neg_sat:
        return FpVal(FpAbs.UNDERFLOW_TINY)
    if a.const is not None:
        if a.const <= -15.0:
            return FpVal(FpAbs.UNDERFLOW_TINY)
        try:
            return FpVal.from_const(math.exp(a.const))
        except OverflowError:
            return FpVal(FpAbs.POS_INF, float("inf"))
    if a.is_finite():
        return FpVal(FpAbs.POS_STRICT)
    return FpVal(FpAbs.UNKNOWN)


def fp_sigmoid(a: FpVal) -> FpVal:
    if a.state == FpAbs.NAN:
        return FpVal(FpAbs.NAN)
    if a.state == FpAbs.NEG_INF:
        return FpVal(FpAbs.ZERO, 0.0)
    if a.state == FpAbs.POS_INF:
        return FpVal(FpAbs.POS_STRICT, 1.0)
    if a.const is not None:
        if a.const >= 0:
            v = 1.0 / (1.0 + math.exp(-a.const))
        else:
            e = math.exp(a.const)
            v = e / (1.0 + e)
        return FpVal.from_const(v)
    if a.is_finite():
        return FpVal(FpAbs.POS_STRICT)
    return FpVal(FpAbs.UNKNOWN)


def fp_tanh(a: FpVal) -> FpVal:
    if a.state == FpAbs.NAN:
        return FpVal(FpAbs.NAN)
    if a.state == FpAbs.NEG_INF:
        return FpVal(FpAbs.FINITE_NONZERO, -1.0)
    if a.state == FpAbs.POS_INF:
        return FpVal(FpAbs.POS_STRICT, 1.0)
    if a.const is not None:
        return FpVal.from_const(math.tanh(a.const))
    if a.state == FpAbs.ZERO:
        return FpVal(FpAbs.ZERO, 0.0)
    if a.state == FpAbs.POS_STRICT:
        return FpVal(FpAbs.POS_STRICT)
    if a.is_finite():
        return FpVal(FpAbs.FINITE)
    return FpVal(FpAbs.UNKNOWN)


def fp_log(a: FpVal) -> FpVal:
    if a.state == FpAbs.NAN:
        return FpVal(FpAbs.NAN)
    if a.state == FpAbs.ZERO:
        return FpVal(FpAbs.NEG_INF, float("-inf"))
    if a.state == FpAbs.POS_INF:
        return FpVal(FpAbs.POS_INF, float("inf"))
    if a.const is not None and a.const > 0:
        return FpVal.from_const(math.log(a.const))
    if a.is_finite():
        return FpVal(FpAbs.FINITE)
    return FpVal(FpAbs.UNKNOWN)


def fp_maximum(a: FpVal, b: FpVal) -> FpVal:
    if a.state == FpAbs.NAN or b.state == FpAbs.NAN:
        return FpVal(FpAbs.NAN)
    if a.const is not None and b.const is not None:
        return FpVal.from_const(max(a.const, b.const))
    if a.state == FpAbs.NEG_INF:
        return b
    if b.state == FpAbs.NEG_INF:
        return a
    if a.state == FpAbs.POS_INF or b.state == FpAbs.POS_INF:
        return FpVal(FpAbs.POS_INF, float("inf"))
    if a.is_finite() and b.is_finite():
        if a.state == FpAbs.POS_STRICT or b.state == FpAbs.POS_STRICT:
            return FpVal(FpAbs.POS_STRICT)
        if a.state in (FpAbs.ZERO, FpAbs.NONNEG, FpAbs.UNDERFLOW_TINY) or b.state in (
            FpAbs.ZERO, FpAbs.NONNEG, FpAbs.UNDERFLOW_TINY
        ):
            return FpVal(FpAbs.NONNEG)
        return FpVal(FpAbs.FINITE)
    return FpVal(FpAbs.UNKNOWN)


def fp_minimum(a: FpVal, b: FpVal) -> FpVal:
    if a.state == FpAbs.NAN or b.state == FpAbs.NAN:
        return FpVal(FpAbs.NAN)
    if a.const is not None and b.const is not None:
        return FpVal.from_const(min(a.const, b.const))
    if a.state == FpAbs.POS_INF:
        return b
    if b.state == FpAbs.POS_INF:
        return a
    if a.state == FpAbs.NEG_INF or b.state == FpAbs.NEG_INF:
        return FpVal(FpAbs.NEG_INF, float("-inf"))
    if a.is_finite() and b.is_finite():
        return FpVal(FpAbs.FINITE)
    return FpVal(FpAbs.UNKNOWN)


# =============================================================================
# Tile Value Representation (Mini-SSA IR)
# =============================================================================

@dataclass
class PtrVal:
    base: str
    offset: Optional[SExpr] = None
    is_indirect: bool = False
    is_block_ptr: bool = False


@dataclass
class TileVal:
    int_expr: Optional[SExpr] = None
    bool_expr: Optional[SExpr] = None
    ptr: Optional[PtrVal] = None
    shape: tuple[Optional[SExpr], ...] = ()
    axis_guards: dict[int, SExpr] = field(default_factory=dict)
    valid_guard: Optional[SExpr] = None
    in_fp: FpVal = field(default_factory=lambda: FpVal(FpAbs.UNKNOWN))
    oob_fp: FpVal = field(default_factory=lambda: FpVal(FpAbs.UNKNOWN))
    nan_cond: SExpr = field(default_factory=lambda: SBool(False))
    is_loaded: bool = False
    is_constexpr: bool = False
    is_pow2_guaranteed: bool = False
    is_vec_acc: bool = False
    acc_oob_polluted: bool = False


def tile_const_int(v: int, is_constexpr: bool = True) -> TileVal:
    return TileVal(
        int_expr=SConst(v),
        in_fp=FpVal.from_const(float(v)),
        oob_fp=FpVal.from_const(float(v)),
        is_constexpr=is_constexpr,
        is_pow2_guaranteed=(v > 0 and (v & (v - 1)) == 0),
    )


def tile_const_float(v: float, is_constexpr: bool = True) -> TileVal:
    # Explicit programmer-written float("nan") is intentional NaN pass-through, not 0*(-inf) bug!
    fv = FpVal.from_const(v, is_explicit_nan=True)
    return TileVal(
        in_fp=fv,
        oob_fp=fv,
        nan_cond=SBool(False),
        is_constexpr=is_constexpr,
    )


def tile_const_bool(v: bool, is_constexpr: bool = True) -> TileVal:
    return TileVal(bool_expr=SBool(v), is_constexpr=is_constexpr)


# =============================================================================
# Host Shape, Stride, Parameter, and Launch-Site Extractor
# =============================================================================

@dataclass
class TensorSpec:
    name: str
    shape: Optional[tuple[Optional[SExpr], ...]] = None
    concrete_shape: Optional[tuple[int, ...]] = None
    dtype_bytes: int = 4
    contiguous: bool = True
    is_param: bool = False
    # Maps axis index -> symbolic stride SExpr (e.g. from x.stride(0))
    stride_exprs: dict[int, SExpr] = field(default_factory=dict)
    # Lazy dim map populated when x.shape[i] or x.size(i) is indexed on unknown-shape tensor
    lazy_dims: dict[int, SExpr] = field(default_factory=dict)

    def resolved_shape(self) -> Optional[tuple[Optional[SExpr], ...]]:
        if self.shape is not None:
            return self.shape
        if self.lazy_dims:
            mx = max(self.lazy_dims.keys())
            if all(k >= 0 for k in self.lazy_dims.keys()):
                return tuple(self.lazy_dims.get(i) for i in range(mx + 1))
        return None

    def total_numel_expr(self) -> Optional[SExpr]:
        if self.concrete_shape is not None:
            p = 1
            for d in self.concrete_shape:
                p *= d
            return SConst(p)
        sh = self.resolved_shape()
        if sh is None:
            return None
        acc: Optional[SExpr] = SConst(1)
        for d in sh:
            if d is None:
                return None
            acc = s_mul(acc, d)
        return acc

    def concrete_numel(self) -> Optional[int]:
        if self.concrete_shape is not None:
            p = 1
            for d in self.concrete_shape:
                p *= d
            return p
        sh = self.resolved_shape()
        if sh is not None and all(isinstance(d, SConst) for d in sh):
            p = 1
            for d in sh:
                assert isinstance(d, SConst)
                p *= d.val
            return p
        return None


@dataclass
class HostScalar:
    int_expr: Optional[SExpr] = None
    float_val: Optional[float] = None
    is_pow2_guaranteed: bool = False
    is_constexpr_expr: bool = False
    # If this scalar came directly from `tensor.stride(axis)`, record `(tensor_name, axis)`
    stride_of: Optional[tuple[str, int]] = None


@dataclass
class LaunchBinding:
    kernel_name: str
    lineno: int
    ptr_specs: dict[str, TensorSpec]
    scalar_args: dict[str, HostScalar]
    grid_dims: list[Optional[SExpr]]
    num_warps: int = 4
    num_stages: int = 2
    concrete_host_ints: dict[str, int] = field(default_factory=dict)
    autotune_config_idx: Optional[int] = None
    # Maps kernel scalar param name -> (kernel ptr param name, axis) when passed as `t.stride(axis)`
    param_stride_of: dict[str, tuple[str, int]] = field(default_factory=dict)


def _next_power_of_2(n: int) -> int:
    if n <= 1:
        return 1
    return 1 << (n - 1).bit_length()


def _dtype_bytes_from_ast(node: Optional[ast.AST]) -> int:
    if node is None:
        return 4
    s = ast.unparse(node)
    if any(k in s for k in ("float16", "bfloat16", "fp16", "bf16", "int16", "uint16")):
        return 2
    if any(k in s for k in ("int8", "uint8", "bool", "float8", "fp8")):
        return 1
    if any(k in s for k in ("float64", "int64", "double")):
        return 8
    return 4


def _call_name(node: ast.Call) -> str:
    f = node.func
    parts: list[str] = []
    while isinstance(f, ast.Attribute):
        parts.append(f.attr)
        f = f.value
    if isinstance(f, ast.Name):
        parts.append(f.id)
        return ".".join(reversed(parts))
    return ""


def _eval_simple_const(node: ast.AST, env: dict[str, Any]) -> Any:
    if isinstance(node, ast.Constant):
        return node.value
    if isinstance(node, ast.Name):
        return env.get(node.id, None)
    if isinstance(node, ast.Attribute):
        if isinstance(node.value, ast.Name) and node.value.id == "self":
            return env.get(f"self.{node.attr}", None)
        return None
    if isinstance(node, ast.UnaryOp):
        v = _eval_simple_const(node.operand, env)
        if v is None:
            return None
        if isinstance(node.op, ast.USub) and isinstance(v, (int, float)):
            return -v
        if isinstance(node.op, ast.UAdd) and isinstance(v, (int, float)):
            return +v
        if isinstance(node.op, ast.Not) and isinstance(v, bool):
            return not v
        return None
    if isinstance(node, ast.BinOp):
        l = _eval_simple_const(node.left, env)
        r = _eval_simple_const(node.right, env)
        if isinstance(l, (int, float)) and isinstance(r, (int, float)):
            try:
                if isinstance(node.op, ast.Add):
                    return l + r
                if isinstance(node.op, ast.Sub):
                    return l - r
                if isinstance(node.op, ast.Mult):
                    return l * r
                if isinstance(node.op, ast.FloorDiv) and r != 0:
                    return int(l) // int(r)
                if isinstance(node.op, ast.Div) and r != 0:
                    return l / r
                if isinstance(node.op, ast.Mod) and r != 0:
                    return int(l) % int(r)
                if isinstance(node.op, ast.Pow) and abs(r) <= 30:
                    return l ** r
                if isinstance(node.op, ast.LShift) and isinstance(l, int) and isinstance(r, int) and 0 <= r <= 30:
                    return l << r
                if isinstance(node.op, ast.RShift) and isinstance(l, int) and isinstance(r, int) and 0 <= r <= 30:
                    return l >> r
            except Exception:
                return None
        return None
    if isinstance(node, ast.Call):
        fn = _call_name(node)
        if fn == "float" and len(node.args) == 1:
            a0 = _eval_simple_const(node.args[0], env)
            if isinstance(a0, str):
                try:
                    return float(a0)
                except ValueError:
                    return None
            if isinstance(a0, (int, float)):
                return float(a0)
        if fn == "int" and len(node.args) == 1:
            a0 = _eval_simple_const(node.args[0], env)
            if isinstance(a0, (int, float)):
                return int(a0)
        if fn in ("triton.next_power_of_2", "next_power_of_2") and len(node.args) == 1:
            a0 = _eval_simple_const(node.args[0], env)
            if isinstance(a0, int):
                return _next_power_of_2(a0)
        if fn in ("triton.cdiv", "cdiv") and len(node.args) == 2:
            a0 = _eval_simple_const(node.args[0], env)
            a1 = _eval_simple_const(node.args[1], env)
            if isinstance(a0, int) and isinstance(a1, int) and a1 > 0:
                return (a0 + a1 - 1) // a1
        if fn == "max" and len(node.args) >= 2:
            vals = [_eval_simple_const(a, env) for a in node.args]
            if all(isinstance(v, (int, float)) for v in vals):
                return max(vals)
        if fn == "min" and len(node.args) >= 2:
            vals = [_eval_simple_const(a, env) for a in node.args]
            if all(isinstance(v, (int, float)) for v in vals):
                return min(vals)
        if fn in ("tl.constexpr", "triton.language.constexpr") and len(node.args) == 1:
            return _eval_simple_const(node.args[0], env)
    if isinstance(node, (ast.Tuple, ast.List)):
        vals = [_eval_simple_const(e, env) for e in node.elts]
        if all(v is not None for v in vals):
            return tuple(vals) if isinstance(node, ast.Tuple) else vals
    if isinstance(node, ast.IfExp):
        cond = _eval_simple_const(node.test, env)
        if isinstance(cond, bool):
            return _eval_simple_const(node.body if cond else node.orelse, env)
    if isinstance(node, ast.Compare) and len(node.ops) == 1 and len(node.comparators) == 1:
        l = _eval_simple_const(node.left, env)
        r = _eval_simple_const(node.comparators[0], env)
        if isinstance(l, (int, float)) and isinstance(r, (int, float)):
            op = node.ops[0]
            if isinstance(op, ast.Lt):
                return l < r
            if isinstance(op, ast.LtE):
                return l <= r
            if isinstance(op, ast.Gt):
                return l > r
            if isinstance(op, ast.GtE):
                return l >= r
            if isinstance(op, ast.Eq):
                return l == r
            if isinstance(op, ast.NotEq):
                return l != r
    return None


def _is_triton_jit_decorator(dec: ast.AST) -> bool:
    if isinstance(dec, ast.Call):
        name = _call_name(dec)
    elif isinstance(dec, ast.Attribute):
        parts = []
        cur: ast.AST = dec
        while isinstance(cur, ast.Attribute):
            parts.append(cur.attr)
            cur = cur.value
        if isinstance(cur, ast.Name):
            parts.append(cur.id)
        name = ".".join(reversed(parts))
    elif isinstance(dec, ast.Name):
        name = dec.id
    else:
        return False
    return name in ("triton.jit", "jit")


def _is_triton_autotune_decorator(dec: ast.AST) -> bool:
    return isinstance(dec, ast.Call) and _call_name(dec) in ("triton.autotune", "autotune")


def _extract_autotune_configs(fn: ast.FunctionDef, mod_consts: dict[str, Any]) -> list[tuple[dict[str, Any], int, int]]:
    configs: list[tuple[dict[str, Any], int, int]] = []
    for dec in fn.decorator_list:
        if not _is_triton_autotune_decorator(dec) or not isinstance(dec, ast.Call):
            continue
        cfg_node = dec.args[0] if dec.args else None
        for kw in dec.keywords:
            if kw.arg == "configs":
                cfg_node = kw.value
        if not isinstance(cfg_node, (ast.List, ast.Tuple)):
            continue
        for item in cfg_node.elts:
            if isinstance(item, ast.Call) and _call_name(item) in ("triton.Config", "Config"):
                d: dict[str, Any] = {}
                if item.args and isinstance(item.args[0], ast.Dict):
                    for k, v in zip(item.args[0].keys, item.args[0].values):
                        if isinstance(k, ast.Constant) and isinstance(k.value, str):
                            val = _eval_simple_const(v, mod_consts)
                            if val is not None:
                                d[k.value] = val
                nw, ns = 4, 2
                for kw in item.keywords:
                    val = _eval_simple_const(kw.value, mod_consts)
                    if kw.arg == "num_warps" and isinstance(val, int):
                        nw = val
                    elif kw.arg == "num_stages" and isinstance(val, int):
                        ns = val
                configs.append((d, nw, ns))
    return configs


def _resolve_host_tensor(node: ast.AST, tensor_env: dict[str, TensorSpec]) -> Optional[TensorSpec]:
    if isinstance(node, ast.Name):
        return tensor_env.get(node.id)
    if isinstance(node, ast.Attribute):
        if isinstance(node.value, ast.Name) and node.value.id == "self":
            return tensor_env.get(f"self.{node.attr}")
    if isinstance(node, ast.IfExp):
        # e.g., `allowed.contiguous() if allowed.stride(-1) != 1 else allowed`
        t = _resolve_host_tensor(node.body, tensor_env)
        f = _resolve_host_tensor(node.orelse, tensor_env)
        return t or f
    if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute):
        method = node.func.attr
        if method in ("contiguous", "float", "half", "bfloat16", "to", "detach", "clone", "cuda", "cpu"):
            base = _resolve_host_tensor(node.func.value, tensor_env)
            if base is not None:
                c = copy.copy(base)
                c.stride_exprs = dict(base.stride_exprs)
                c.lazy_dims = dict(base.lazy_dims)
                if method == "contiguous":
                    c.contiguous = True
                if method == "float":
                    c.dtype_bytes = 4
                elif method in ("half", "bfloat16"):
                    c.dtype_bytes = 2
                elif method == "to" and node.args:
                    c.dtype_bytes = _dtype_bytes_from_ast(node.args[0])
                return c
        if method in ("view", "reshape", "squeeze", "unsqueeze", "flatten"):
            base = _resolve_host_tensor(node.func.value, tensor_env)
            if base is not None:
                c = copy.copy(base)
                if method in ("view", "reshape") and len(node.args) == 1 and "torch." in ast.unparse(node.args[0]):
                    c.dtype_bytes = _dtype_bytes_from_ast(node.args[0])
                return c
        if method in ("transpose", "permute"):
            base = _resolve_host_tensor(node.func.value, tensor_env)
            if base is not None:
                c = copy.copy(base)
                c.contiguous = False
                return c
    return None


def _extract_tensor_shape_from_call(
    call: ast.Call,
    scalar_env: dict[str, HostScalar],
    tensor_env: dict[str, TensorSpec],
    const_env: dict[str, Any],
) -> Optional[TensorSpec]:
    fn = _call_name(call)
    dtype_b = 4
    for kw in call.keywords:
        if kw.arg == "dtype":
            dtype_b = _dtype_bytes_from_ast(kw.value)

    if fn in ("torch.empty_like", "torch.zeros_like", "torch.ones_like", "torch.randn_like", "torch.rand_like"):
        if call.args:
            src = _resolve_host_tensor(call.args[0], tensor_env)
            if src is not None:
                return TensorSpec(
                    name=f"like_{src.name}",
                    shape=src.resolved_shape(),
                    concrete_shape=src.concrete_shape,
                    dtype_bytes=dtype_b if any(k.arg == "dtype" for k in call.keywords) else src.dtype_bytes,
                    contiguous=True,
                )
        return None

    if fn in ("F.linear", "torch.nn.functional.linear") and len(call.args) >= 2:
        a = _infer_host_tensor_expr(call.args[0], scalar_env, tensor_env, const_env)
        w = _infer_host_tensor_expr(call.args[1], scalar_env, tensor_env, const_env)
        if a is not None and w is not None:
            ash = a.resolved_shape()
            wsh = w.resolved_shape()
            if ash and wsh:
                out_dims = tuple(list(ash[:-1]) + [wsh[0]])
                conc = tuple(d.val for d in out_dims) if all(isinstance(d, SConst) for d in out_dims) else None
                return TensorSpec(name="linear", shape=out_dims, concrete_shape=conc, dtype_bytes=a.dtype_bytes, contiguous=True)
        return None

    if fn in ("torch.randn", "torch.rand", "torch.ones", "torch.zeros", "torch.empty", "torch.full"):
        if not call.args:
            return None
        first = call.args[0]
        if isinstance(first, ast.Attribute) and first.attr == "shape":
            src = _resolve_host_tensor(first.value, tensor_env)
            if src is not None:
                return TensorSpec(
                    name="from_shape",
                    shape=src.resolved_shape(),
                    concrete_shape=src.concrete_shape,
                    dtype_bytes=dtype_b,
                    contiguous=True,
                )
        if isinstance(first, (ast.Tuple, ast.List)):
            dim_nodes = list(first.elts)
        else:
            dim_nodes = [first] if fn == "torch.full" else list(call.args)
        dims: list[Optional[SExpr]] = []
        conc: list[int] = []
        all_conc = True
        for dn in dim_nodes:
            hs = _eval_host_scalar(dn, scalar_env, tensor_env, const_env)
            if hs.int_expr is not None:
                dims.append(hs.int_expr)
                if isinstance(hs.int_expr, SConst):
                    conc.append(hs.int_expr.val)
                else:
                    all_conc = False
            else:
                dims.append(None)
                all_conc = False
        if dims:
            return TensorSpec(
                name="alloc",
                shape=tuple(dims),
                concrete_shape=tuple(conc) if all_conc else None,
                dtype_bytes=dtype_b,
                contiguous=True,
            )

    if fn == "torch.randint":
        size_node = None
        for kw in call.keywords:
            if kw.arg == "size":
                size_node = kw.value
        if size_node is None:
            for a in reversed(call.args):
                if isinstance(a, (ast.Tuple, ast.List)):
                    size_node = a
                    break
        if isinstance(size_node, (ast.Tuple, ast.List)):
            dims = []
            conc = []
            all_conc = True
            for dn in size_node.elts:
                hs = _eval_host_scalar(dn, scalar_env, tensor_env, const_env)
                dims.append(hs.int_expr)
                if isinstance(hs.int_expr, SConst):
                    conc.append(hs.int_expr.val)
                else:
                    all_conc = False
            return TensorSpec(
                name="randint",
                shape=tuple(dims),
                concrete_shape=tuple(conc) if all_conc else None,
                dtype_bytes=8,
                contiguous=True,
            )

    if fn == "torch.arange":
        vals = [_eval_host_scalar(a, scalar_env, tensor_env, const_env).int_expr for a in call.args]
        if len(vals) == 1 and vals[0] is not None:
            c = (vals[0].val,) if isinstance(vals[0], SConst) else None
            return TensorSpec(name="arange", shape=(vals[0],), concrete_shape=c, dtype_bytes=8, contiguous=True)
        if len(vals) >= 2 and vals[0] is not None and vals[1] is not None:
            span = s_sub(vals[1], vals[0])
            c = (span.val,) if isinstance(span, SConst) else None
            return TensorSpec(name="arange", shape=(span,), concrete_shape=c, dtype_bytes=8, contiguous=True)

    if fn in ("torch.cat", "torch.concat") and call.args and isinstance(call.args[0], (ast.List, ast.Tuple)):
        cat_dim = 0
        for kw in call.keywords:
            if kw.arg == "dim":
                v = _eval_simple_const(kw.value, const_env)
                if isinstance(v, int):
                    cat_dim = v
        if len(call.args) >= 2:
            v = _eval_simple_const(call.args[1], const_env)
            if isinstance(v, int):
                cat_dim = v
        specs = [_resolve_host_tensor(e, tensor_env) for e in call.args[0].elts]
        if specs and all(s is not None and s.resolved_shape() is not None for s in specs):
            sh0 = specs[0].resolved_shape()  # type: ignore[union-attr]
            assert sh0 is not None
            rank = len(sh0)
            cd = cat_dim if cat_dim >= 0 else rank + cat_dim
            if 0 <= cd < rank and all(len(s.resolved_shape() or ()) == rank for s in specs):  # type: ignore[union-attr]
                new_dims = list(sh0)
                sum_d: Optional[SExpr] = SConst(0)
                for s in specs:
                    shs = s.resolved_shape()  # type: ignore[union-attr]
                    assert shs is not None
                    sum_d = s_add(sum_d, shs[cd])
                new_dims[cd] = sum_d
                conc = tuple(d.val for d in new_dims) if all(isinstance(d, SConst) for d in new_dims) else None
                return TensorSpec(
                    name="cat",
                    shape=tuple(new_dims),
                    concrete_shape=conc,
                    dtype_bytes=specs[0].dtype_bytes,  # type: ignore[union-attr]
                    contiguous=True,
                )

    if fn in ("nn.Parameter", "torch.nn.Parameter") and call.args:
        spec = _infer_host_tensor_expr(call.args[0], scalar_env, tensor_env, const_env)
        if spec is not None:
            return TensorSpec(
                name=spec.name,
                shape=spec.resolved_shape(),
                concrete_shape=spec.concrete_shape,
                dtype_bytes=spec.dtype_bytes,
                contiguous=True,
                is_param=True,
            )
    return None


def _infer_host_tensor_expr(
    node: ast.AST,
    scalar_env: dict[str, HostScalar],
    tensor_env: dict[str, TensorSpec],
    const_env: dict[str, Any],
) -> Optional[TensorSpec]:
    if isinstance(node, ast.IfExp):
        t = _infer_host_tensor_expr(node.body, scalar_env, tensor_env, const_env)
        f = _infer_host_tensor_expr(node.orelse, scalar_env, tensor_env, const_env)
        return t or f
    if isinstance(node, ast.Call):
        spec = _extract_tensor_shape_from_call(node, scalar_env, tensor_env, const_env)
        if spec is not None:
            return spec
        if isinstance(node.func, ast.Attribute):
            method = node.func.attr
            base = _infer_host_tensor_expr(node.func.value, scalar_env, tensor_env, const_env)
            if base is not None:
                if method in ("contiguous", "float", "half", "bfloat16", "to", "detach", "clone", "cuda", "cpu"):
                    c = copy.copy(base)
                    c.stride_exprs = dict(base.stride_exprs)
                    c.lazy_dims = dict(base.lazy_dims)
                    if method == "contiguous":
                        c.contiguous = True
                    if method == "float":
                        c.dtype_bytes = 4
                    elif method in ("half", "bfloat16"):
                        c.dtype_bytes = 2
                    return c
                if method in ("view", "reshape"):
                    if len(node.args) == 1 and "torch." in ast.unparse(node.args[0]):
                        c = copy.copy(base)
                        c.dtype_bytes = _dtype_bytes_from_ast(node.args[0])
                        return c
                    new_dims: list[Optional[SExpr]] = []
                    neg_idx = -1
                    for i, a in enumerate(node.args):
                        hs = _eval_host_scalar(a, scalar_env, tensor_env, const_env)
                        if isinstance(hs.int_expr, SConst) and hs.int_expr.val == -1:
                            neg_idx = i
                            new_dims.append(None)
                        else:
                            new_dims.append(hs.int_expr)
                    if neg_idx >= 0 and base.concrete_numel() is not None:
                        known_prod = 1
                        ok = True
                        for i, d in enumerate(new_dims):
                            if i == neg_idx:
                                continue
                            if isinstance(d, SConst) and d.val > 0:
                                known_prod *= d.val
                            else:
                                ok = False
                        if ok and base.concrete_numel() % known_prod == 0:  # type: ignore[operator]
                            new_dims[neg_idx] = SConst(base.concrete_numel() // known_prod)  # type: ignore[operator]
                    if new_dims and all(d is not None for d in new_dims):
                        conc = tuple(d.val for d in new_dims) if all(isinstance(d, SConst) for d in new_dims) else None
                        return TensorSpec(
                            name=f"view_{base.name}",
                            shape=tuple(new_dims),
                            concrete_shape=conc,
                            dtype_bytes=base.dtype_bytes,
                            contiguous=base.contiguous,
                        )
                    return TensorSpec(
                        name=f"view_{base.name}",
                        shape=base.resolved_shape(),
                        concrete_shape=base.concrete_shape,
                        dtype_bytes=base.dtype_bytes,
                        contiguous=base.contiguous,
                    )
                if method in ("transpose", "permute"):
                    c = copy.copy(base)
                    c.contiguous = False
                    return c
    if isinstance(node, ast.BinOp):
        if isinstance(node.op, ast.MatMult):
            l = _infer_host_tensor_expr(node.left, scalar_env, tensor_env, const_env)
            r = _infer_host_tensor_expr(node.right, scalar_env, tensor_env, const_env)
            if l is not None and r is not None:
                lsh, rsh = l.resolved_shape(), r.resolved_shape()
                if lsh and rsh and len(rsh) >= 2:
                    out_dims = list(lsh[:-1]) + [rsh[-1]]
                    conc = tuple(d.val for d in out_dims) if all(isinstance(d, SConst) for d in out_dims) else None
                    return TensorSpec(name="matmul", shape=tuple(out_dims), concrete_shape=conc, dtype_bytes=l.dtype_bytes)
        l = _infer_host_tensor_expr(node.left, scalar_env, tensor_env, const_env)
        r = _infer_host_tensor_expr(node.right, scalar_env, tensor_env, const_env)
        if l is not None and r is None:
            return l
        if r is not None and l is None:
            return r
        if l is not None and r is not None:
            lsh, rsh = l.resolved_shape(), r.resolved_shape()
            if lsh and rsh:
                return l if len(lsh) >= len(rsh) else r
            return l
    return _resolve_host_tensor(node, tensor_env)


def _eval_host_scalar(
    node: ast.AST,
    scalar_env: dict[str, HostScalar],
    tensor_env: dict[str, TensorSpec],
    const_env: dict[str, Any],
) -> HostScalar:
    if isinstance(node, ast.Constant):
        if isinstance(node.value, bool):
            return HostScalar(int_expr=SConst(int(node.value)), is_constexpr_expr=True)
        if isinstance(node.value, int):
            v = node.value
            return HostScalar(
                int_expr=SConst(v),
                float_val=float(v),
                is_pow2_guaranteed=(v > 0 and (v & (v - 1)) == 0),
                is_constexpr_expr=True,
            )
        if isinstance(node.value, float):
            return HostScalar(float_val=node.value, is_constexpr_expr=True)
        return HostScalar()
    if isinstance(node, ast.Name):
        if node.id in scalar_env:
            return scalar_env[node.id]
        if node.id in const_env:
            v = const_env[node.id]
            if isinstance(v, int) and not isinstance(v, bool):
                return HostScalar(
                    int_expr=SConst(v),
                    float_val=float(v),
                    is_pow2_guaranteed=(v > 0 and (v & (v - 1)) == 0),
                    is_constexpr_expr=True,
                )
            if isinstance(v, float):
                return HostScalar(float_val=v, is_constexpr_expr=True)
        return HostScalar(int_expr=SVar(node.id))
    if isinstance(node, ast.Attribute):
        if isinstance(node.value, ast.Name) and node.value.id == "self":
            key = f"self.{node.attr}"
            if key in scalar_env:
                return scalar_env[key]
            if key in const_env:
                v = const_env[key]
                if isinstance(v, int) and not isinstance(v, bool):
                    return HostScalar(
                        int_expr=SConst(v),
                        float_val=float(v),
                        is_pow2_guaranteed=(v > 0 and (v & (v - 1)) == 0),
                    )
                if isinstance(v, float):
                    return HostScalar(float_val=v)
            return HostScalar(int_expr=SVar(f"self_{node.attr}"))
    if isinstance(node, ast.IfExp):
        # Evaluate concrete ternary (e.g., `BLOCK_M = 4 if BLOCK_H >= 2048 else 8`)!
        cv = _eval_simple_const(node.test, const_env)
        if isinstance(cv, bool):
            return _eval_host_scalar(node.body if cv else node.orelse, scalar_env, tensor_env, const_env)
        # If symbolic, check if both branches are pow2 constants
        bt = _eval_host_scalar(node.body, scalar_env, tensor_env, const_env)
        bf = _eval_host_scalar(node.orelse, scalar_env, tensor_env, const_env)
        return HostScalar(
            int_expr=None,
            is_pow2_guaranteed=(bt.is_pow2_guaranteed and bf.is_pow2_guaranteed),
        )
    if isinstance(node, ast.Subscript):
        if isinstance(node.value, ast.Attribute) and node.value.attr == "shape":
            ts = _resolve_host_tensor(node.value.value, tensor_env)
            if ts is None and isinstance(node.value.value, ast.Name):
                ts = TensorSpec(name=node.value.value.id)
                tensor_env[node.value.value.id] = ts
            idx = _eval_simple_const(node.slice, const_env)
            if ts is not None and isinstance(idx, int):
                sh = ts.resolved_shape()
                if sh is not None and -len(sh) <= idx < len(sh):
                    d = sh[idx]
                    if isinstance(d, SConst):
                        return HostScalar(
                            int_expr=d,
                            float_val=float(d.val),
                            is_pow2_guaranteed=(d.val > 0 and (d.val & (d.val - 1)) == 0),
                        )
                    if d is not None:
                        return HostScalar(int_expr=d)
                # Lazily create canonical symbolic dim for this tensor axis!
                if idx >= 0:
                    if idx not in ts.lazy_dims:
                        ts.lazy_dims[idx] = SVar(f"{ts.name}_d{idx}")
                    return HostScalar(int_expr=ts.lazy_dims[idx])
                return HostScalar(int_expr=SVar(f"{ts.name}_dm{-idx}"))
    if isinstance(node, ast.UnaryOp):
        inner = _eval_host_scalar(node.operand, scalar_env, tensor_env, const_env)
        if isinstance(node.op, ast.USub):
            ie = SConst(-inner.int_expr.val) if isinstance(inner.int_expr, SConst) else (
                SUnOp("-", inner.int_expr) if inner.int_expr is not None else None
            )
            fv = -inner.float_val if inner.float_val is not None else None
            return HostScalar(int_expr=ie, float_val=fv, is_constexpr_expr=inner.is_constexpr_expr)
        return inner
    if isinstance(node, ast.BinOp):
        l = _eval_host_scalar(node.left, scalar_env, tensor_env, const_env)
        r = _eval_host_scalar(node.right, scalar_env, tensor_env, const_env)
        fv = None
        if l.float_val is not None and r.float_val is not None:
            try:
                if isinstance(node.op, ast.Add):
                    fv = l.float_val + r.float_val
                elif isinstance(node.op, ast.Sub):
                    fv = l.float_val - r.float_val
                elif isinstance(node.op, ast.Mult):
                    fv = l.float_val * r.float_val
                elif isinstance(node.op, ast.Div) and r.float_val != 0:
                    fv = l.float_val / r.float_val
            except Exception:
                fv = None
        ie = None
        if isinstance(node.op, ast.Add):
            ie = s_add(l.int_expr, r.int_expr)
        elif isinstance(node.op, ast.Sub):
            ie = s_sub(l.int_expr, r.int_expr)
        elif isinstance(node.op, ast.Mult):
            ie = s_mul(l.int_expr, r.int_expr)
        elif isinstance(node.op, ast.FloorDiv):
            ie = s_floordiv(l.int_expr, r.int_expr)
        elif isinstance(node.op, ast.Mod):
            ie = s_mod(l.int_expr, r.int_expr)
        pow2 = isinstance(ie, SConst) and ie.val > 0 and (ie.val & (ie.val - 1)) == 0
        return HostScalar(int_expr=ie, float_val=fv, is_pow2_guaranteed=pow2)
    if isinstance(node, ast.Call):
        fn = _call_name(node)
        if fn == "int" and len(node.args) == 1:
            return _eval_host_scalar(node.args[0], scalar_env, tensor_env, const_env)
        if fn == "float" and len(node.args) == 1:
            a0 = _eval_host_scalar(node.args[0], scalar_env, tensor_env, const_env)
            if a0.float_val is not None:
                return HostScalar(float_val=a0.float_val, is_constexpr_expr=a0.is_constexpr_expr)
            if isinstance(a0.int_expr, SConst):
                return HostScalar(float_val=float(a0.int_expr.val), is_constexpr_expr=a0.is_constexpr_expr)
            return HostScalar()
        if fn in ("triton.next_power_of_2", "next_power_of_2") and len(node.args) == 1:
            a0 = _eval_host_scalar(node.args[0], scalar_env, tensor_env, const_env)
            if isinstance(a0.int_expr, SConst):
                p2 = _next_power_of_2(a0.int_expr.val)
                return HostScalar(int_expr=SConst(p2), float_val=float(p2), is_pow2_guaranteed=True)
            return HostScalar(int_expr=None, is_pow2_guaranteed=True)
        if fn in ("triton.cdiv", "cdiv") and len(node.args) == 2:
            a0 = _eval_host_scalar(node.args[0], scalar_env, tensor_env, const_env)
            a1 = _eval_host_scalar(node.args[1], scalar_env, tensor_env, const_env)
            return HostScalar(int_expr=s_cdiv(a0.int_expr, a1.int_expr))
        if fn == "max" and len(node.args) == 2:
            a0 = _eval_host_scalar(node.args[0], scalar_env, tensor_env, const_env)
            a1 = _eval_host_scalar(node.args[1], scalar_env, tensor_env, const_env)
            if isinstance(a0.int_expr, SConst) and isinstance(a1.int_expr, SConst):
                v = max(a0.int_expr.val, a1.int_expr.val)
                return HostScalar(int_expr=SConst(v), is_pow2_guaranteed=(v > 0 and (v & (v - 1)) == 0))
            if a0.int_expr is not None and a1.int_expr is not None:
                return HostScalar(int_expr=SMinMax("max", a0.int_expr, a1.int_expr))
        if fn == "min" and len(node.args) == 2:
            a0 = _eval_host_scalar(node.args[0], scalar_env, tensor_env, const_env)
            a1 = _eval_host_scalar(node.args[1], scalar_env, tensor_env, const_env)
            if isinstance(a0.int_expr, SConst) and isinstance(a1.int_expr, SConst):
                v = min(a0.int_expr.val, a1.int_expr.val)
                return HostScalar(int_expr=SConst(v), is_pow2_guaranteed=(v > 0 and (v & (v - 1)) == 0))
            if a0.int_expr is not None and a1.int_expr is not None:
                return HostScalar(int_expr=SMinMax("min", a0.int_expr, a1.int_expr))
        if isinstance(node.func, ast.Attribute):
            method = node.func.attr
            ts = _resolve_host_tensor(node.func.value, tensor_env)
            if ts is not None:
                if method == "numel":
                    ne = ts.total_numel_expr()
                    return HostScalar(int_expr=ne if ne is not None else SVar(f"{ts.name}_numel"))
                if method == "size" and len(node.args) == 1:
                    idx = _eval_simple_const(node.args[0], const_env)
                    if isinstance(idx, int):
                        sh = ts.resolved_shape()
                        if sh is not None and -len(sh) <= idx < len(sh) and sh[idx] is not None:
                            d = sh[idx]
                            return HostScalar(int_expr=d)
                        if idx >= 0:
                            if idx not in ts.lazy_dims:
                                ts.lazy_dims[idx] = SVar(f"{ts.name}_d{idx}")
                            return HostScalar(int_expr=ts.lazy_dims[idx])
                if method == "stride" and len(node.args) == 1:
                    idx = _eval_simple_const(node.args[0], const_env)
                    if isinstance(idx, int):
                        sh = ts.resolved_shape()
                        ax = idx
                        if sh is not None and idx < 0:
                            ax = len(sh) + idx
                        # Contiguous known stride?
                        if sh is not None and ts.contiguous and 0 <= ax < len(sh):
                            st: Optional[SExpr] = SConst(1)
                            for d in sh[ax + 1 :]:
                                st = s_mul(st, d)
                            if st is not None:
                                ts.stride_exprs[ax] = st
                                return HostScalar(int_expr=st, stride_of=(ts.name, ax))
                        # Symbolic stride variable linked to (ts.name, ax)!
                        svar = SVar(f"{ts.name}_stride_{ax}")
                        ts.stride_exprs[ax] = svar
                        return HostScalar(int_expr=svar, stride_of=(ts.name, ax))
    return HostScalar()


class HostExtractor:
    """Extracts tensor shapes, strides, init params, and kernel LaunchBindings."""

    def __init__(self, cand_tree: ast.Module, ref_tree: Optional[ast.Module] = None):
        self.cand_tree = cand_tree
        self.ref_tree = ref_tree
        self.mod_consts: dict[str, Any] = {}
        self.jit_funcs: dict[str, ast.FunctionDef] = {}
        self.autotune_configs: dict[str, list[tuple[dict[str, Any], int, int]]] = {}
        self.init_inputs: list[Any] = []
        self.ref_input_specs: list[TensorSpec] = []
        self.self_scalars: dict[str, HostScalar] = {}
        self.self_tensors: dict[str, TensorSpec] = {}
        self.self_consts: dict[str, Any] = {}
        self.launched_kernels: set[str] = set()
        self.bindings: dict[str, list[LaunchBinding]] = {}
        self.kernel_ptr_params: dict[str, set[str]] = {}

    def extract(self) -> None:
        self._collect_module_consts(self.cand_tree)
        self._collect_jit_funcs(self.cand_tree)
        for kname, kfn in self.jit_funcs.items():
            self.kernel_ptr_params[kname] = self._infer_kernel_ptr_params(kfn)
        if self.ref_tree is not None:
            self._extract_reference_inputs(self.ref_tree)
        self._extract_model_init(self.cand_tree)
        if self.ref_tree is not None and not self.self_tensors:
            self._extract_model_init(self.ref_tree)
        self._extract_launches(self.cand_tree)

    def _infer_kernel_ptr_params(self, fn: ast.FunctionDef) -> set[str]:
        """Identify which kernel parameters are actually used as memory pointers inside the @triton.jit body."""
        param_set = {a.arg for a in fn.args.args}
        ptr_vars: set[str] = set()
        # Any param with *_ptr / ptr_* or `P`/`Q` used in `ptr + ...` passed to tl.load/store/atomic/make_block_ptr
        # Pass 1: collect all Name roots inside first arg of tl.load / tl.store / tl.atomic_* / tl.make_block_ptr
        # Track simple assignments `alias = base + ...` so we trace back to original kernel params!
        var_deps: dict[str, set[str]] = {}
        for node in ast.walk(fn):
            if isinstance(node, ast.Assign) and len(node.targets) == 1 and isinstance(node.targets[0], ast.Name):
                nm = node.targets[0].id
                deps = {n.id for n in ast.walk(node.value) if isinstance(n, ast.Name)}
                var_deps.setdefault(nm, set()).update(deps)

        # Collect names appearing as the leftmost base of pointer expressions in memory ops
        def _ptr_base_names(expr: ast.AST) -> set[str]:
            if isinstance(expr, ast.Name):
                return {expr.id}
            if isinstance(expr, ast.BinOp) and isinstance(expr.op, (ast.Add, ast.Sub)):
                # Usually pointer is on the left (`ptr + offs`) or one side is a known ptr alias
                return _ptr_base_names(expr.left) | (_ptr_base_names(expr.right) if isinstance(expr.right, ast.Name) else set())
            if isinstance(expr, ast.Subscript):
                return _ptr_base_names(expr.value)
            if isinstance(expr, ast.Call):
                cname = _call_name(expr)
                if cname in ("tl.make_block_ptr", "tl.advance", "triton.language.make_block_ptr", "triton.language.advance"):
                    out: set[str] = set()
                    if expr.args:
                        out |= _ptr_base_names(expr.args[0])
                    for kw in expr.keywords:
                        if kw.arg == "base":
                            out |= _ptr_base_names(kw.value)
                    return out
            return set()

        # Also exclude params clearly used as scalar integers (annotations containing constexpr, or RHS of `<` / range / arange)
        non_ptr_params: set[str] = set()
        for a in fn.args.args:
            if a.annotation is not None and "constexpr" in ast.unparse(a.annotation):
                non_ptr_params.add(a.arg)
        for node in ast.walk(fn):
            if isinstance(node, ast.Compare):
                for side in [node.left] + list(node.comparators):
                    if isinstance(side, ast.Name) and side.id in param_set:
                        # Exclude `ptr is not None`
                        if not any(isinstance(op, (ast.Is, ast.IsNot)) for op in node.ops):
                            non_ptr_params.add(side.id)
            elif isinstance(node, ast.Call):
                cname = _call_name(node)
                if cname in ("range", "tl.static_range", "tl.arange", "tl.cdiv", "triton.cdiv"):
                    for a in node.args:
                        for n in ast.walk(a):
                            if isinstance(n, ast.Name) and n.id in param_set:
                                non_ptr_params.add(n.id)
                elif cname in ("tl.load", "tl.store", "tl.atomic_add", "tl.atomic_max", "tl.atomic_min", "tl.atomic_cas", "tl.atomic_xchg"):
                    if node.args:
                        ptr_vars |= _ptr_base_names(node.args[0])
                elif cname in ("tl.make_block_ptr", "triton.language.make_block_ptr"):
                    if node.args:
                        ptr_vars |= _ptr_base_names(node.args[0])
                    for kw in node.keywords:
                        if kw.arg == "base":
                            ptr_vars |= _ptr_base_names(kw.value)
            elif isinstance(node, ast.Attribute) and node.attr == "dtype":
                if isinstance(node.value, ast.Name) and node.value.id in param_set:
                    ptr_vars.add(node.value.id)

        # Transitive closure back through pointer base aliases (`base_p = p_ptr + ...`)
        frontier = set(ptr_vars)
        visited = set(ptr_vars)
        while frontier:
            cur = frontier.pop()
            for d in var_deps.get(cur, ()):
                if d not in visited and d not in non_ptr_params:
                    visited.add(d)
                    frontier.add(d)

        result = {p for p in (visited & param_set) if p not in non_ptr_params}
        # Always include params explicitly named *_ptr or ptr_*
        for p in param_set:
            if (p.endswith("_ptr") or p.startswith("ptr_")) and p not in non_ptr_params:
                result.add(p)
        return result

    def _collect_module_consts(self, tree: ast.Module) -> None:
        for node in tree.body:
            if isinstance(node, ast.Assign) and len(node.targets) == 1 and isinstance(node.targets[0], ast.Name):
                v = _eval_simple_const(node.value, self.mod_consts)
                if v is not None:
                    self.mod_consts[node.targets[0].id] = v

    def _collect_jit_funcs(self, tree: ast.Module) -> None:
        for node in ast.walk(tree):
            if isinstance(node, ast.FunctionDef):
                if any(_is_triton_jit_decorator(d) for d in node.decorator_list):
                    self.jit_funcs[node.name] = node
                    cfgs = _extract_autotune_configs(node, self.mod_consts)
                    if cfgs:
                        self.autotune_configs[node.name] = cfgs

    def _extract_reference_inputs(self, tree: ast.Module) -> None:
        ref_consts: dict[str, Any] = {}
        for node in tree.body:
            if isinstance(node, ast.FunctionDef) and node.name == "get_init_inputs":
                for st in node.body:
                    if isinstance(st, ast.Return) and st.value is not None:
                        val = _eval_simple_const(st.value, ref_consts)
                        if isinstance(val, (list, tuple)):
                            self.init_inputs = list(val)
            elif isinstance(node, ast.FunctionDef) and node.name == "get_inputs":
                s_env: dict[str, HostScalar] = {}
                t_env: dict[str, TensorSpec] = {}
                c_env: dict[str, Any] = {}
                args = node.args
                n_def = len(args.defaults)
                for arg, dnode in zip(args.args[len(args.args) - n_def :], args.defaults):
                    v = _eval_simple_const(dnode, c_env)
                    if v is not None:
                        c_env[arg.arg] = v
                        if isinstance(v, int) and not isinstance(v, bool):
                            s_env[arg.arg] = HostScalar(int_expr=SConst(v), float_val=float(v))
                        elif isinstance(v, float):
                            s_env[arg.arg] = HostScalar(float_val=v)
                for st in node.body:
                    if isinstance(st, ast.Assign) and len(st.targets) == 1 and isinstance(st.targets[0], ast.Name):
                        nm = st.targets[0].id
                        ts = _infer_host_tensor_expr(st.value, s_env, t_env, c_env)
                        if ts is not None:
                            ts.name = nm
                            t_env[nm] = ts
                        else:
                            hs = _eval_host_scalar(st.value, s_env, t_env, c_env)
                            s_env[nm] = hs
                            if isinstance(hs.int_expr, SConst):
                                c_env[nm] = hs.int_expr.val
                            elif hs.float_val is not None:
                                c_env[nm] = hs.float_val
                    elif isinstance(st, ast.Return) and isinstance(st.value, (ast.List, ast.Tuple)):
                        specs = []
                        for elt in st.value.elts:
                            ts = _infer_host_tensor_expr(elt, s_env, t_env, c_env)
                            specs.append(ts if ts is not None else TensorSpec(name="unknown_in"))
                        self.ref_input_specs = specs

    def _extract_model_init(self, tree: ast.Module) -> None:
        for node in tree.body:
            if not isinstance(node, ast.ClassDef) or node.name not in ("ModelNew", "Model"):
                continue
            init_fn = None
            build_fns: list[ast.FunctionDef] = []
            for item in node.body:
                if isinstance(item, ast.FunctionDef):
                    if item.name == "__init__":
                        init_fn = item
                    elif item.name.startswith("_"):
                        build_fns.append(item)
            if init_fn is None:
                continue
            s_env: dict[str, HostScalar] = {}
            t_env: dict[str, TensorSpec] = {}
            c_env: dict[str, Any] = dict(self.mod_consts)
            params = [a.arg for a in init_fn.args.args if a.arg != "self"]
            n_def = len(init_fn.args.defaults)
            for p, dnode in zip(params[len(params) - n_def :], init_fn.args.defaults):
                v = _eval_simple_const(dnode, c_env)
                if v is not None:
                    c_env[p] = v
                    if isinstance(v, int) and not isinstance(v, bool):
                        s_env[p] = HostScalar(int_expr=SConst(v), float_val=float(v))
                    elif isinstance(v, float):
                        s_env[p] = HostScalar(float_val=v)
            for p, val in zip(params, self.init_inputs):
                c_env[p] = val
                if isinstance(val, int) and not isinstance(val, bool):
                    s_env[p] = HostScalar(int_expr=SConst(val), float_val=float(val))
                elif isinstance(val, float):
                    s_env[p] = HostScalar(float_val=val)

            for fn in [init_fn] + build_fns:
                for st in fn.body:
                    if isinstance(st, ast.Assign) and len(st.targets) == 1:
                        tgt = st.targets[0]
                        key = None
                        if isinstance(tgt, ast.Attribute) and isinstance(tgt.value, ast.Name) and tgt.value.id == "self":
                            key = f"self.{tgt.attr}"
                        elif isinstance(tgt, ast.Name):
                            key = tgt.id
                        if key is None:
                            continue
                        ts = _infer_host_tensor_expr(st.value, s_env, t_env, c_env)
                        if ts is not None:
                            ts.name = key
                            t_env[key] = ts
                            if key.startswith("self."):
                                self.self_tensors[key] = ts
                        else:
                            hs = _eval_host_scalar(st.value, s_env, t_env, c_env)
                            s_env[key] = hs
                            if isinstance(hs.int_expr, SConst):
                                c_env[key] = hs.int_expr.val
                            elif hs.float_val is not None:
                                c_env[key] = hs.float_val
                            if key.startswith("self."):
                                self.self_scalars[key] = hs
                                if key in c_env:
                                    self.self_consts[key] = c_env[key]
                    elif isinstance(st, ast.Expr) and isinstance(st.value, ast.Call):
                        if _call_name(st.value) == "self.register_buffer" and len(st.value.args) >= 2:
                            bname = _eval_simple_const(st.value.args[0], c_env)
                            if isinstance(bname, str):
                                ts = _infer_host_tensor_expr(st.value.args[1], s_env, t_env, c_env)
                                if ts is not None:
                                    key = f"self.{bname}"
                                    ts.name = key
                                    t_env[key] = ts
                                    self.self_tensors[key] = ts

    def _extract_launches(self, tree: ast.Module) -> None:
        host_fns: list[tuple[Optional[str], ast.FunctionDef]] = []
        for node in tree.body:
            if isinstance(node, ast.FunctionDef) and node.name not in self.jit_funcs:
                host_fns.append((None, node))
            elif isinstance(node, ast.ClassDef):
                for item in node.body:
                    if isinstance(item, ast.FunctionDef) and item.name not in self.jit_funcs:
                        host_fns.append((node.name, item))

        for cls_name, fn in host_fns:
            names_in_fn = {n.id for n in ast.walk(fn) if isinstance(n, ast.Name)}
            if not (names_in_fn & set(self.jit_funcs.keys())):
                continue
            self._interpret_host_fn(cls_name, fn)

    def _interpret_host_fn(self, cls_name: Optional[str], fn: ast.FunctionDef) -> None:
        s_env: dict[str, HostScalar] = dict(self.self_scalars)
        t_env: dict[str, TensorSpec] = dict(self.self_tensors)
        c_env: dict[str, Any] = dict(self.mod_consts)
        c_env.update(self.self_consts)
        grid_lambdas: dict[str, ast.Lambda] = {}
        grid_exprs: dict[str, list[Optional[SExpr]]] = {}

        arg_nodes = [a for a in fn.args.args if a.arg not in ("self", "ctx")]
        params = [a.arg for a in arg_nodes]
        if cls_name in ("ModelNew", "Model") and fn.name == "forward" and self.ref_input_specs:
            for p, spec in zip(params, self.ref_input_specs):
                t_env[p] = copy.copy(spec)
                t_env[p].name = p
        else:
            for a in arg_nodes:
                p = a.arg
                ann = ast.unparse(a.annotation) if a.annotation is not None else ""
                if ann and any(tok in ann for tok in ("int", "float", "bool", "str", "Sequence", "Callable", "dtype")) and "Tensor" not in ann:
                    s_env[p] = HostScalar(int_expr=SVar(p))
                else:
                    t_env[p] = TensorSpec(name=p, shape=None, concrete_shape=None)

        self._walk_host_stmts(fn.body, s_env, t_env, c_env, grid_lambdas, grid_exprs)

    def _walk_host_stmts(
        self,
        stmts: list[ast.stmt],
        s_env: dict[str, HostScalar],
        t_env: dict[str, TensorSpec],
        c_env: dict[str, Any],
        grid_lambdas: dict[str, ast.Lambda],
        grid_exprs: dict[str, list[Optional[SExpr]]],
    ) -> None:
        for st in stmts:
            if isinstance(st, ast.Assign):
                self._exec_host_assign(st.targets, st.value, s_env, t_env, c_env, grid_lambdas, grid_exprs)
            elif isinstance(st, ast.AnnAssign) and st.value is not None:
                self._exec_host_assign([st.target], st.value, s_env, t_env, c_env, grid_lambdas, grid_exprs)
            elif isinstance(st, ast.Expr):
                # Recognize `require_shape(tensor, (d0, d1), ...)`
                if isinstance(st.value, ast.Call) and _call_name(st.value) == "require_shape" and len(st.value.args) >= 2:
                    ts = _resolve_host_tensor(st.value.args[0], t_env)
                    if ts is not None and isinstance(st.value.args[1], (ast.Tuple, ast.List)):
                        dims = tuple(_eval_host_scalar(e, s_env, t_env, c_env).int_expr for e in st.value.args[1].elts)
                        ts.shape = dims
                self._check_launch_call(st.value, s_env, t_env, c_env, grid_lambdas, grid_exprs)
            elif isinstance(st, ast.Assert):
                # Propagate `assert a.shape == b.shape` when explicitly asserted in host code!
                if isinstance(st.test, ast.Compare) and len(st.test.ops) == 1 and isinstance(st.test.ops[0], ast.Eq):
                    l, r = st.test.left, st.test.comparators[0]
                    if isinstance(l, ast.Attribute) and l.attr == "shape" and isinstance(r, ast.Attribute) and r.attr == "shape":
                        tl = _resolve_host_tensor(l.value, t_env)
                        tr = _resolve_host_tensor(r.value, t_env)
                        if tl is not None and tr is not None:
                            if tl.resolved_shape() is not None and tr.resolved_shape() is None:
                                tr.shape = tl.resolved_shape()
                                tr.concrete_shape = tl.concrete_shape
                            elif tr.resolved_shape() is not None and tl.resolved_shape() is None:
                                tl.shape = tr.resolved_shape()
                                tl.concrete_shape = tr.concrete_shape
            elif isinstance(st, ast.If):
                cv = _eval_simple_const(st.test, c_env)
                if isinstance(cv, bool):
                    self._walk_host_stmts(st.body if cv else st.orelse, s_env, t_env, c_env, grid_lambdas, grid_exprs)
                else:
                    s1, t1, c1 = dict(s_env), dict(t_env), dict(c_env)
                    self._walk_host_stmts(st.body, s1, t1, c1, dict(grid_lambdas), dict(grid_exprs))
                    s2, t2, c2 = dict(s_env), dict(t_env), dict(c_env)
                    self._walk_host_stmts(st.orelse, s2, t2, c2, dict(grid_lambdas), dict(grid_exprs))
                    if not st.orelse:
                        s_env.update(s1)
                        t_env.update(t1)
                        c_env.update(c1)
            elif isinstance(st, (ast.For, ast.With)):
                self._walk_host_stmts(st.body, s_env, t_env, c_env, grid_lambdas, grid_exprs)
            elif isinstance(st, ast.Try):
                self._walk_host_stmts(st.body, s_env, t_env, c_env, grid_lambdas, grid_exprs)

    def _exec_host_assign(
        self,
        targets: list[ast.expr],
        value: ast.expr,
        s_env: dict[str, HostScalar],
        t_env: dict[str, TensorSpec],
        c_env: dict[str, Any],
        grid_lambdas: dict[str, ast.Lambda],
        grid_exprs: dict[str, list[Optional[SExpr]]],
    ) -> None:
        self._check_launch_call(value, s_env, t_env, c_env, grid_lambdas, grid_exprs)
        if len(targets) != 1:
            return
        tgt = targets[0]

        if isinstance(tgt, (ast.Tuple, ast.List)):
            if isinstance(value, ast.Attribute) and value.attr == "shape":
                ts = _resolve_host_tensor(value.value, t_env)
                names = [e.id if isinstance(e, ast.Name) else f"_u{i}" for i, e in enumerate(tgt.elts)]
                sh = ts.resolved_shape() if ts is not None else None
                if ts is not None and sh is not None and len(sh) == len(names) and all(d is not None for d in sh):
                    for nm, d in zip(names, sh):
                        s_env[nm] = HostScalar(
                            int_expr=d,
                            float_val=float(d.val) if isinstance(d, SConst) else None,
                            is_pow2_guaranteed=(isinstance(d, SConst) and d.val > 0 and (d.val & (d.val - 1)) == 0),
                        )
                        if isinstance(d, SConst):
                            c_env[nm] = d.val
                else:
                    sym_dims = tuple(SVar(nm) for nm in names)
                    if ts is not None:
                        ts.shape = sym_dims
                    elif isinstance(value.value, ast.Name):
                        t_env[value.value.id] = TensorSpec(name=value.value.id, shape=sym_dims)
                    for nm, d in zip(names, sym_dims):
                        s_env[nm] = HostScalar(int_expr=d)
                return
            if isinstance(value, ast.Attribute) and value.attr == "saved_tensors":
                for elt in tgt.elts:
                    if isinstance(elt, ast.Name) and elt.id not in t_env:
                        t_env[elt.id] = TensorSpec(name=elt.id)
                return
            if isinstance(value, (ast.Tuple, ast.List)) and len(value.elts) == len(tgt.elts):
                for t_elt, v_elt in zip(tgt.elts, value.elts):
                    self._exec_host_assign([t_elt], v_elt, s_env, t_env, c_env, grid_lambdas, grid_exprs)
                return
            return

        if not isinstance(tgt, ast.Name):
            return
        nm = tgt.id

        if isinstance(value, ast.Lambda):
            grid_lambdas[nm] = value
            return

        if isinstance(value, (ast.Tuple, ast.List)):
            dims = [_eval_host_scalar(e, s_env, t_env, c_env).int_expr for e in value.elts]
            grid_exprs[nm] = dims
            return

        ts = _infer_host_tensor_expr(value, s_env, t_env, c_env)
        if ts is not None:
            ts.name = nm
            t_env[nm] = ts
            return

        hs = _eval_host_scalar(value, s_env, t_env, c_env)
        s_env[nm] = hs
        if isinstance(hs.int_expr, SConst):
            c_env[nm] = hs.int_expr.val
        elif hs.float_val is not None:
            c_env[nm] = hs.float_val

    def _check_launch_call(
        self,
        node: ast.AST,
        s_env: dict[str, HostScalar],
        t_env: dict[str, TensorSpec],
        c_env: dict[str, Any],
        grid_lambdas: dict[str, ast.Lambda],
        grid_exprs: dict[str, list[Optional[SExpr]]],
    ) -> None:
        if not isinstance(node, ast.Call) or not isinstance(node.func, ast.Subscript):
            return
        if not isinstance(node.func.value, ast.Name):
            return
        kname = node.func.value.id
        if kname not in self.jit_funcs:
            return
        self.launched_kernels.add(kname)
        kfn = self.jit_funcs[kname]
        param_names = [a.arg for a in kfn.args.args]

        base_ptrs: dict[str, TensorSpec] = {}
        base_scalars: dict[str, HostScalar] = {}
        host_tname_to_kparam: dict[str, str] = {}
        num_warps, num_stages = 4, 2

        n_def = len(kfn.args.defaults)
        for pname, dnode in zip(param_names[len(param_names) - n_def :], kfn.args.defaults):
            v = _eval_simple_const(dnode, c_env)
            if isinstance(v, int) and not isinstance(v, bool):
                base_scalars[pname] = HostScalar(
                    int_expr=SConst(v),
                    float_val=float(v),
                    is_pow2_guaranteed=(v > 0 and (v & (v - 1)) == 0),
                    is_constexpr_expr=True,
                )
            elif isinstance(v, float):
                base_scalars[pname] = HostScalar(float_val=v, is_constexpr_expr=True)

        kptr_params = self.kernel_ptr_params.get(kname, set())

        for pname, anode in zip(param_names, node.args):
            if (not kptr_params) or (pname in kptr_params):
                ts = _infer_host_tensor_expr(anode, s_env, t_env, c_env)
                if ts is not None:
                    base_ptrs[pname] = ts
                    host_tname_to_kparam[ts.name] = pname
                    continue
            base_scalars[pname] = _eval_host_scalar(anode, s_env, t_env, c_env)

        for kw in node.keywords:
            if kw.arg is None:
                continue
            if kw.arg == "num_warps":
                v = _eval_simple_const(kw.value, c_env)
                if isinstance(v, int):
                    num_warps = v
                continue
            if kw.arg == "num_stages":
                v = _eval_simple_const(kw.value, c_env)
                if isinstance(v, int):
                    num_stages = v
                continue
            if kw.arg in param_names:
                if (not kptr_params) or (kw.arg in kptr_params):
                    ts = _infer_host_tensor_expr(kw.value, s_env, t_env, c_env)
                    if ts is not None:
                        base_ptrs[kw.arg] = ts
                        host_tname_to_kparam[ts.name] = kw.arg
                        continue
                base_scalars[kw.arg] = _eval_host_scalar(kw.value, s_env, t_env, c_env)

        # Link stride scalar params to their kernel pointer param!
        param_stride_of: dict[str, tuple[str, int]] = {}
        for sc_name, hs in base_scalars.items():
            if hs.stride_of is not None:
                ht_name, ax = hs.stride_of
                if ht_name in host_tname_to_kparam:
                    param_stride_of[sc_name] = (host_tname_to_kparam[ht_name], ax)

        concrete_ints = {k: v for k, v in c_env.items() if isinstance(v, int) and not isinstance(v, bool)}
        grid_slice = node.func.slice

        def resolve_grid(meta: dict[str, Any]) -> list[Optional[SExpr]]:
            local_s = dict(s_env)
            local_c = dict(c_env)
            for mk, mv in meta.items():
                if isinstance(mv, int) and not isinstance(mv, bool):
                    local_s[mk] = HostScalar(int_expr=SConst(mv), float_val=float(mv))
                    local_c[mk] = mv

            def eval_lambda_grid(lam: ast.Lambda) -> list[Optional[SExpr]]:
                meta_param = lam.args.args[0].arg if lam.args.args else "META"
                body = copy.deepcopy(lam.body)

                class MetaReplacer(ast.NodeTransformer):
                    def visit_Subscript(self, sub: ast.Subscript) -> ast.AST:
                        if (
                            isinstance(sub.value, ast.Name)
                            and sub.value.id == meta_param
                            and isinstance(sub.slice, ast.Constant)
                            and isinstance(sub.slice.value, str)
                            and sub.slice.value in meta
                        ):
                            return ast.Constant(value=meta[sub.slice.value])
                        return self.generic_visit(sub)

                body = MetaReplacer().visit(body)
                if isinstance(body, (ast.Tuple, ast.List)):
                    return [_eval_host_scalar(e, local_s, t_env, local_c).int_expr for e in body.elts]
                return [_eval_host_scalar(body, local_s, t_env, local_c).int_expr]

            if isinstance(grid_slice, ast.Lambda):
                return eval_lambda_grid(grid_slice)
            if isinstance(grid_slice, ast.Name):
                if grid_slice.id in grid_lambdas:
                    return eval_lambda_grid(grid_lambdas[grid_slice.id])
                if grid_slice.id in grid_exprs:
                    return list(grid_exprs[grid_slice.id])
                return [_eval_host_scalar(grid_slice, local_s, t_env, local_c).int_expr]
            if isinstance(grid_slice, (ast.Tuple, ast.List)):
                return [_eval_host_scalar(e, local_s, t_env, local_c).int_expr for e in grid_slice.elts]
            return [_eval_host_scalar(grid_slice, local_s, t_env, local_c).int_expr]

        cfgs = self.autotune_configs.get(kname, [])
        if cfgs:
            # Check all configs up to 2 representative configs for 1A/1B/1C (min & max),
            # while 1D checks EVERY autotune config directly!
            selected = [(0, cfgs[0])] if len(cfgs) == 1 else [(0, cfgs[0]), (len(cfgs) - 1, cfgs[-1])]
            for idx, (cfg_dict, nw, ns) in selected:
                sc = dict(base_scalars)
                for ck, cv in cfg_dict.items():
                    if isinstance(cv, int) and not isinstance(cv, bool):
                        sc[ck] = HostScalar(
                            int_expr=SConst(cv),
                            float_val=float(cv),
                            is_pow2_guaranteed=(cv > 0 and (cv & (cv - 1)) == 0),
                            is_constexpr_expr=True,
                        )
                    elif isinstance(cv, float):
                        sc[ck] = HostScalar(float_val=cv, is_constexpr_expr=True)
                self.bindings.setdefault(kname, []).append(
                    LaunchBinding(
                        kernel_name=kname,
                        lineno=node.lineno,
                        ptr_specs=dict(base_ptrs),
                        scalar_args=sc,
                        grid_dims=resolve_grid(cfg_dict),
                        num_warps=nw,
                        num_stages=ns,
                        concrete_host_ints=dict(concrete_ints),
                        autotune_config_idx=idx,
                        param_stride_of=dict(param_stride_of),
                    )
                )
        else:
            self.bindings.setdefault(kname, []).append(
                LaunchBinding(
                    kernel_name=kname,
                    lineno=node.lineno,
                    ptr_specs=base_ptrs,
                    scalar_args=base_scalars,
                    grid_dims=resolve_grid({}),
                    num_warps=num_warps,
                    num_stages=num_stages,
                    concrete_host_ints=dict(concrete_ints),
                    param_stride_of=dict(param_stride_of),
                )
            )


# =============================================================================
# Kernel Mini-SSA Symbolic Executor & Z3 Verifier (Checks 1A, 1B, 1C, 1D)
# =============================================================================

@dataclass
class ArangeSite:
    lineno: int
    lo_expr: Optional[SExpr]
    hi_expr: Optional[SExpr]
    lo_is_constexpr: bool
    hi_is_constexpr: bool
    hi_pow2_guaranteed: bool
    raw_src: str


@dataclass
class MemAccessSite:
    kind: Literal["load", "store"]
    lineno: int
    ptr: PtrVal
    mask: Optional[SExpr]
    path_cond: SExpr
    extra_constraints: list[SExpr]
    stored_nan_cond: Optional[SExpr] = None


@dataclass
class ReductionSite:
    op: Literal["sum", "max", "min"]
    lineno: int
    axis: Optional[int]
    val: TileVal
    path_cond: SExpr
    extra_constraints: list[SExpr]


@dataclass
class VecAccPollutionSite:
    var_name: str
    lineno: int
    guard: SExpr
    oob_fp: FpVal
    path_cond: SExpr
    extra_constraints: list[SExpr]


class KernelAnalyzer:
    """Symbolically interprets one @triton.jit kernel under one LaunchBinding and runs Z3 checks."""

    def __init__(
        self,
        fn: ast.FunctionDef,
        binding: Optional[LaunchBinding],
        mod_consts: dict[str, Any],
        helper_funcs: dict[str, ast.FunctionDef],
        autotune_cfgs: list[tuple[dict[str, Any], int, int]],
        deadline: float,
    ):
        self.fn = fn
        self.binding = binding
        self.mod_consts = mod_consts
        self.helper_funcs = helper_funcs
        self.autotune_cfgs = autotune_cfgs
        self.autotune_keys: set[str] = {k for cd, _, _ in autotune_cfgs for k in cd.keys()}
        self.deadline = deadline

        self.env: dict[str, TileVal] = {}
        self.base_constraints: list[SExpr] = []
        self.base_constraint_set: set[SExpr] = set()
        self.concrete_ints: dict[str, int] = {}
        self.path_stack: list[SExpr] = []
        self.loop_constraints: list[SExpr] = []
        self.active_loop_vars: list[str] = []
        self.active_loop_step_info: list[tuple[str, Optional[SExpr]]] = []  # (loop_var_sym, hi_expr)
        self.pre_advanced_ptrs: set[str] = set()
        self.lane_spans: dict[str, Optional[SExpr]] = {}
        self.loop_counter = 0
        self.sym_bool_counter = 0
        self.swiz_counter = 0

        self.arange_sites: list[ArangeSite] = []
        self.mem_sites: list[MemAccessSite] = []
        self.reduction_sites: list[ReductionSite] = []
        self.vec_acc_sites: list[VecAccPollutionSite] = []
        self.vec_acc_live_after_loop: set[str] = set()
        self.soft_warnings: list[str] = []
        self.peak_live_tile_elems: int = 0
        self.total_load_tile_bytes: int = 0
        self.has_dot: bool = False
        self.vec4_checks: list[tuple[bool, str]] = []
        self.constexpr_params: set[str] = set()
        self.param_names: set[str] = set()
        self.inline_depth = 0
        # Maps SExpr of stride param -> (ptr_param_name, axis)
        self.stride_expr_to_ptr_axis: dict[SExpr, tuple[str, int]] = {}

    def _add_base_constraint(self, c: SExpr) -> None:
        if c not in self.base_constraint_set:
            self.base_constraint_set.add(c)
            self.base_constraints.append(c)

    def _canonical_lane(self, lo_expr: Optional[SExpr], hi_expr: Optional[SExpr], span: Optional[SExpr]) -> str:
        """Canonical lane variable for 1D tl.arange(lo, hi) so repeated calls share the exact same lane!"""
        nm = f"lane_d_{sexpr_key(lo_expr)}_{sexpr_key(hi_expr)}"
        if nm not in self.lane_spans:
            self.lane_spans[nm] = span
            self._add_base_constraint(SCmp(">=", SVar(nm), SConst(0)))
            if span is not None:
                self._add_base_constraint(SCmp("<", SVar(nm), span))
        return nm

    def _rename_tile_lanes_for_axis(self, tv: TileVal, axis_tag: str) -> TileVal:
        """Rename `lane_d_*` -> `lane_r_*` (axis 0) or `lane_c_*` (axis 1) on 2D broadcast subscripts."""
        vars_found: set[str] = set()
        for ex in (tv.int_expr, tv.bool_expr, tv.valid_guard, tv.nan_cond, tv.ptr.offset if tv.ptr else None):
            vars_found |= sexpr_vars(ex)
        for g in tv.axis_guards.values():
            vars_found |= sexpr_vars(g)

        mapping: dict[str, str] = {}
        for v in vars_found:
            if v.startswith("lane_d_"):
                new_v = f"lane_{axis_tag}_{v[len('lane_d_'):]}"
                mapping[v] = new_v
                if new_v not in self.lane_spans:
                    span = self.lane_spans.get(v)
                    self.lane_spans[new_v] = span
                    self._add_base_constraint(SCmp(">=", SVar(new_v), SConst(0)))
                    if span is not None:
                        self._add_base_constraint(SCmp("<", SVar(new_v), span))
        if not mapping:
            return copy.copy(tv)

        res = copy.copy(tv)
        res.int_expr = sexpr_rename_vars(tv.int_expr, mapping)
        res.bool_expr = sexpr_rename_vars(tv.bool_expr, mapping)
        res.valid_guard = sexpr_rename_vars(tv.valid_guard, mapping)
        res.nan_cond = sexpr_rename_vars(tv.nan_cond, mapping) or SBool(False)
        res.axis_guards = {ax: sexpr_rename_vars(g, mapping) for ax, g in tv.axis_guards.items() if g is not None}  # type: ignore[misc]
        if tv.ptr is not None:
            res.ptr = PtrVal(
                base=tv.ptr.base,
                offset=sexpr_rename_vars(tv.ptr.offset, mapping),
                is_indirect=tv.ptr.is_indirect,
                is_block_ptr=tv.ptr.is_block_ptr,
            )
        return res

    def _fresh_bool(self, prefix: str = "fcmp") -> SBoolVar:
        nm = f"{prefix}_{self.sym_bool_counter}"
        self.sym_bool_counter += 1
        return SBoolVar(nm)

    def _fresh_nonneg_var(self, prefix: str = "_swiz") -> SVar:
        nm = f"{prefix}_{self.swiz_counter}"
        self.swiz_counter += 1
        sv = SVar(nm)
        self._add_base_constraint(SCmp(">=", sv, SConst(0)))
        return sv

    def _current_path(self) -> SExpr:
        return s_and(*self.path_stack)

    def _init_params(self) -> None:
        for k, v in self.mod_consts.items():
            if isinstance(v, bool):
                self.env[k] = tile_const_bool(v, is_constexpr=True)
            elif isinstance(v, int):
                self.env[k] = tile_const_int(v, is_constexpr=True)
            elif isinstance(v, float):
                self.env[k] = tile_const_float(v, is_constexpr=True)

        args = self.fn.args.args
        n_def = len(self.fn.args.defaults)
        default_map = {a.arg: d for a, d in zip(args[len(args) - n_def :], self.fn.args.defaults)}

        for a in args:
            pname = a.arg
            self.param_names.add(pname)
            ann_str = ast.unparse(a.annotation) if a.annotation is not None else ""
            is_ce = ("constexpr" in ann_str) or (pname in self.autotune_keys)
            if is_ce:
                self.constexpr_params.add(pname)

            if self.binding is not None:
                if pname in self.binding.ptr_specs:
                    self.env[pname] = TileVal(ptr=PtrVal(base=pname, offset=SConst(0)))
                    continue
                if pname in self.binding.scalar_args:
                    hs = self.binding.scalar_args[pname]
                    ie = hs.int_expr
                    if pname in self.binding.param_stride_of and ie is not None:
                        self.stride_expr_to_ptr_axis[ie] = self.binding.param_stride_of[pname]
                    if isinstance(ie, SConst):
                        self.concrete_ints[pname] = ie.val
                        tv = tile_const_int(ie.val, is_constexpr=is_ce)
                        tv.is_pow2_guaranteed = hs.is_pow2_guaranteed or tv.is_pow2_guaranteed
                        self.env[pname] = tv
                    elif ie is not None:
                        fv = FpVal.from_const(hs.float_val) if hs.float_val is not None else FpVal(FpAbs.FINITE)
                        self.env[pname] = TileVal(
                            int_expr=ie,
                            in_fp=fv,
                            oob_fp=fv,
                            is_constexpr=is_ce,
                            is_pow2_guaranteed=hs.is_pow2_guaranteed,
                        )
                        for vn in sexpr_vars(ie):
                            self._add_base_constraint(SCmp(">=", SVar(vn), SConst(1)))
                    elif hs.float_val is not None:
                        tv = tile_const_float(hs.float_val, is_constexpr=is_ce)
                        tv.is_pow2_guaranteed = hs.is_pow2_guaranteed
                        self.env[pname] = tv
                    else:
                        sv = SVar(pname)
                        if pname in self.binding.param_stride_of:
                            self.stride_expr_to_ptr_axis[sv] = self.binding.param_stride_of[pname]
                        self.env[pname] = TileVal(
                            int_expr=sv,
                            in_fp=FpVal(FpAbs.FINITE),
                            oob_fp=FpVal(FpAbs.FINITE),
                            is_constexpr=is_ce,
                            is_pow2_guaranteed=hs.is_pow2_guaranteed,
                        )
                        if is_ce or pname.isupper() or pname in ("M", "N", "K", "B", "S", "D", "H", "P", "V", "rows", "dim", "width", "numel"):
                            self._add_base_constraint(SCmp(">=", sv, SConst(1)))
                    continue

            if pname in default_map:
                dv = _eval_simple_const(default_map[pname], self.mod_consts)
                if isinstance(dv, bool):
                    self.env[pname] = tile_const_bool(dv, is_constexpr=is_ce)
                    continue
                if isinstance(dv, int):
                    self.concrete_ints[pname] = dv
                    self.env[pname] = tile_const_int(dv, is_constexpr=is_ce)
                    continue
                if isinstance(dv, float):
                    self.env[pname] = tile_const_float(dv, is_constexpr=is_ce)
                    continue

            if pname.endswith("_ptr") or pname.startswith("ptr_"):
                self.env[pname] = TileVal(ptr=PtrVal(base=pname, offset=SConst(0)))
                continue

            sv = SVar(pname)
            self.env[pname] = TileVal(
                int_expr=sv,
                in_fp=FpVal(FpAbs.FINITE),
                oob_fp=FpVal(FpAbs.FINITE),
                is_constexpr=is_ce,
            )
            if is_ce or pname in ("M", "N", "K", "B", "S", "D", "H", "V", "width", "numel", "n_rows", "n_cols", "n_keys", "n_queries"):
                self._add_base_constraint(SCmp(">=", sv, SConst(1)))

        if self.binding is not None:
            for d, gexpr in enumerate(self.binding.grid_dims):
                pid_var = SVar(f"pid_{d}")
                self._add_base_constraint(SCmp(">=", pid_var, SConst(0)))
                if gexpr is not None:
                    self._add_base_constraint(SCmp("<", pid_var, gexpr))
                    for vn in sexpr_vars(gexpr):
                        self._add_base_constraint(SCmp(">=", SVar(vn), SConst(1)))

    def run(self) -> tuple[dict[str, Literal["PASS", "REJECT", "UNKNOWN"]], list[Witness], list[str], AdvisoryReport]:
        self._init_params()
        self._exec_stmts(self.fn.body)
        return self._solve_all_checks()

    # -------------------------------------------------------------------------
    # Statement Executor
    # -------------------------------------------------------------------------

    def _exec_stmts(self, stmts: list[ast.stmt]) -> None:
        for st in stmts:
            if time.perf_counter() > self.deadline:
                return
            if isinstance(st, ast.Assign):
                val = self._eval_expr(st.value)
                self._assign_target(st.targets[0], val, st.lineno)
            elif isinstance(st, ast.AnnAssign) and st.value is not None:
                val = self._eval_expr(st.value)
                self._assign_target(st.target, val, st.lineno)
            elif isinstance(st, ast.AugAssign):
                self._exec_aug_assign(st)
            elif isinstance(st, ast.Expr):
                self._eval_expr(st.value)
            elif isinstance(st, ast.Assert):
                self._eval_expr(st.test)
            elif isinstance(st, ast.If):
                self._exec_if(st)
            elif isinstance(st, ast.For):
                self._exec_for(st)
            elif isinstance(st, ast.Return):
                if st.value is not None:
                    self._eval_expr(st.value)

    def _assign_target(self, target: ast.AST, val: TileVal, lineno: int) -> None:
        if isinstance(target, ast.Name):
            self.env[target.id] = val
            self._update_peak_live(val)
        elif isinstance(target, (ast.Tuple, ast.List)):
            for elt in target.elts:
                if isinstance(elt, ast.Name):
                    self.env[elt.id] = TileVal(in_fp=FpVal(FpAbs.FINITE), oob_fp=FpVal(FpAbs.FINITE))

    def _update_peak_live(self, val: TileVal) -> None:
        if not val.shape:
            return
        elems = 1
        for d in val.shape:
            elems *= d.val if isinstance(d, SConst) else 128
        if elems > self.peak_live_tile_elems:
            self.peak_live_tile_elems = elems

    def _exec_aug_assign(self, st: ast.AugAssign) -> None:
        if not isinstance(st.target, ast.Name):
            return
        nm = st.target.id
        lhs = self.env.get(nm, TileVal(in_fp=FpVal(FpAbs.FINITE), oob_fp=FpVal(FpAbs.FINITE)))
        rhs = self._eval_expr(st.value)

        # Pointer increment inside loop (e.g. `x_ptrs += BLOCK_K` in `for k in range(0, tl.cdiv(K, BLOCK_K))`):
        if lhs.ptr is not None and isinstance(st.op, (ast.Add, ast.Sub)) and rhs.int_expr is not None:
            step_delta = rhs.int_expr if isinstance(st.op, ast.Add) else s_neg(rhs.int_expr)
            if nm in self.pre_advanced_ptrs:
                # Already shifted by `kv * step` at loop entry; executing `+=` advances to `(kv + 1) * step`
                new_off = s_add(lhs.ptr.offset, step_delta)
                res_p = copy.copy(lhs)
                res_p.ptr = PtrVal(
                    base=lhs.ptr.base,
                    offset=new_off,
                    is_indirect=lhs.ptr.is_indirect or rhs.is_loaded,
                    is_block_ptr=lhs.ptr.is_block_ptr,
                )
                self.env[nm] = res_p
                return
            if self.active_loop_vars:
                k_sym = SVar(self.active_loop_vars[-1])
                new_off = s_add(lhs.ptr.offset, s_mul(k_sym, step_delta))
                res_p = copy.copy(lhs)
                res_p.ptr = PtrVal(
                    base=lhs.ptr.base,
                    offset=new_off,
                    is_indirect=lhs.ptr.is_indirect or rhs.is_loaded,
                    is_block_ptr=lhs.ptr.is_block_ptr,
                )
                self.env[nm] = res_p
                return

        # Check 1B Part 2: Cross-tile vector accumulator OOB pollution!
        # ONLY trigger if `rhs.valid_guard` depends on an active enclosing loop variable!
        # (Loop-invariant per-row accumulators like `S += sigmoid(lg)` under `rmask = rows < M`
        # never mix OOB lanes with valid lanes!)
        if (
            isinstance(st.op, (ast.Add, ast.Sub))
            and lhs.is_vec_acc
            and rhs.valid_guard is not None
            and rhs.oob_fp.is_provably_nonzero_significant()
            and self.active_loop_vars
            and (sexpr_vars(rhs.valid_guard) & set(self.active_loop_vars))
        ):
            lhs_copy = copy.copy(lhs)
            lhs_copy.acc_oob_polluted = True
            self.vec_acc_sites.append(
                VecAccPollutionSite(
                    var_name=nm,
                    lineno=st.lineno,
                    guard=rhs.valid_guard,
                    oob_fp=rhs.oob_fp,
                    path_cond=self._current_path(),
                    extra_constraints=list(self.loop_constraints),
                )
            )
            res = self._combine_binop(st.op, lhs_copy, rhs)
            res.is_vec_acc = True
            res.acc_oob_polluted = True
            self.env[nm] = res
            return

        res = self._combine_binop(st.op, lhs, rhs)
        res.is_vec_acc = lhs.is_vec_acc
        res.acc_oob_polluted = lhs.acc_oob_polluted
        self.env[nm] = res

    def _exec_if(self, st: ast.If) -> None:
        if isinstance(st.test, ast.Compare) and len(st.test.ops) == 1:
            if isinstance(st.test.ops[0], (ast.Is, ast.IsNot)):
                self._exec_stmts(st.body)
                if st.orelse:
                    self._exec_stmts(st.orelse)
                return

        cond_val = self._eval_expr(st.test)
        if isinstance(cond_val.bool_expr, SBool):
            self._exec_stmts(st.body if cond_val.bool_expr.val else st.orelse)
            return
        if isinstance(cond_val.int_expr, SConst):
            self._exec_stmts(st.body if cond_val.int_expr.val != 0 else st.orelse)
            return

        cond_expr = cond_val.bool_expr
        pre_env = copy.copy(self.env)

        if cond_expr is not None:
            self.path_stack.append(cond_expr)
        self._exec_stmts(st.body)
        if cond_expr is not None:
            self.path_stack.pop()
        then_env = copy.copy(self.env)

        if st.orelse:
            self.env = copy.copy(pre_env)
            neg_c = s_not(cond_expr)
            if neg_c is not None:
                self.path_stack.append(neg_c)
            self._exec_stmts(st.orelse)
            if neg_c is not None:
                self.path_stack.pop()
            else_env = self.env
            merged = dict(pre_env)
            for k in set(then_env.keys()) | set(else_env.keys()):
                if k in then_env and k in else_env:
                    merged[k] = self._join_tile_vals(then_env[k], else_env[k])
                elif k in then_env:
                    merged[k] = then_env[k]
                else:
                    merged[k] = else_env[k]
            self.env = merged
        else:
            merged = dict(pre_env)
            for k, tv in then_env.items():
                if k in pre_env and pre_env[k] is not tv:
                    merged[k] = self._join_tile_vals(pre_env[k], tv)
                else:
                    merged[k] = tv
            self.env = merged

    def _exec_for(self, st: ast.For) -> None:
        if not isinstance(st.target, ast.Name):
            self._exec_stmts(st.body)
            return
        loop_var = st.target.id
        lo_expr: Optional[SExpr] = SConst(0)
        hi_expr: Optional[SExpr] = None
        step_expr: Optional[SExpr] = SConst(1)

        if isinstance(st.iter, ast.Call):
            fn = _call_name(st.iter)
            if fn in ("range", "tl.static_range", "triton.language.static_range"):
                rargs = [self._eval_expr(a).int_expr for a in st.iter.args]
                if len(rargs) == 1:
                    lo_expr, hi_expr, step_expr = SConst(0), rargs[0], SConst(1)
                elif len(rargs) == 2:
                    lo_expr, hi_expr, step_expr = rargs[0], rargs[1], SConst(1)
                elif len(rargs) >= 3:
                    lo_expr, hi_expr, step_expr = rargs[0], rargs[1], rargs[2]

        saved_mem = len(self.mem_sites)
        saved_red = len(self.reduction_sites)
        saved_ara = len(self.arange_sites)
        saved_vac = len(self.vec_acc_sites)

        loop_id = self.loop_counter
        self.loop_counter += 1
        sv_name = f"{loop_var}_{loop_id}"
        sv = SVar(sv_name)
        kv = SVar(f"_k_{loop_id}")

        # Phase 1 (warmup pass: iteration 0)
        pre_env = copy.copy(self.env)
        if lo_expr is not None:
            self.env[loop_var] = TileVal(int_expr=lo_expr, in_fp=FpVal(FpAbs.NONNEG), oob_fp=FpVal(FpAbs.NONNEG))
        else:
            self.env[loop_var] = TileVal(int_expr=sv, in_fp=FpVal(FpAbs.FINITE), oob_fp=FpVal(FpAbs.FINITE))

        p1_constraints: list[SExpr] = []
        if lo_expr is not None and hi_expr is not None:
            p1_constraints.append(SCmp("<", lo_expr, hi_expr))
        self.loop_constraints.extend(p1_constraints)
        self.active_loop_vars.append(sv_name)
        self._exec_stmts(st.body)
        self.active_loop_vars.pop()
        for _ in p1_constraints:
            self.loop_constraints.pop()
        after_p1_env = copy.copy(self.env)

        del self.mem_sites[saved_mem:]
        del self.reduction_sites[saved_red:]
        del self.arange_sites[saved_ara:]
        del self.vec_acc_sites[saved_vac:]

        # Join pre-loop and post-iter-0 for loop-carried variables
        for k in list(pre_env.keys()):
            if k in after_p1_env and after_p1_env[k] is not pre_env[k]:
                pv = pre_env[k]
                av = after_p1_env[k]
                if pv.ptr is not None and av.ptr is not None and pv.ptr.base == av.ptr.base:
                    # Keep original base pointer before loop; Phase 2 will advance it cleanly
                    self.env[k] = pv
                elif pv.in_fp.state == FpAbs.NEG_INF and av.in_fp.is_finite():
                    self.env[k] = av
                else:
                    self.env[k] = self._join_tile_vals(pv, av)
                    self.env[k].is_vec_acc = pv.is_vec_acc or av.is_vec_acc

        # Phase 2: general symbolic iteration `sv = lo + kv * step`, `lo <= sv < hi`
        p2_constraints: list[SExpr] = []
        if lo_expr is not None:
            p2_constraints.append(SCmp(">=", sv, lo_expr))
            if step_expr is not None:
                p2_constraints.append(SCmp(">=", kv, SConst(0)))
                p2_constraints.append(SCmp("==", sv, s_add(lo_expr, s_mul(kv, step_expr))))
        if hi_expr is not None:
            p2_constraints.append(SCmp("<", sv, hi_expr))

        self.env[loop_var] = TileVal(int_expr=sv, in_fp=FpVal(FpAbs.FINITE), oob_fp=FpVal(FpAbs.FINITE))
        self.loop_constraints.extend(p2_constraints)
        self.active_loop_vars.append(sv_name)

        # Pre-advance loop-carried pointers (`ptr += step` / `ptr -= step`) by `kv * step` BEFORE
        # Phase 2 body execution so bottom-of-loop pointer advances are visible to earlier loads/stores.
        local_pre_advanced: set[str] = set()
        if lo_expr is not None and step_expr is not None:
            for bst in st.body:
                if (
                    isinstance(bst, ast.AugAssign)
                    and isinstance(bst.target, ast.Name)
                    and isinstance(bst.op, (ast.Add, ast.Sub))
                    and bst.target.id not in local_pre_advanced
                ):
                    pnm = bst.target.id
                    ptv = self.env.get(pnm)
                    if ptv is not None and ptv.ptr is not None and ptv.ptr.offset is not None:
                        step_tv = self._eval_expr(bst.value)
                        if step_tv.int_expr is not None and sv_name not in sexpr_vars(step_tv.int_expr):
                            delta = step_tv.int_expr if isinstance(bst.op, ast.Add) else s_neg(step_tv.int_expr)
                            adv_tv = copy.copy(ptv)
                            adv_tv.ptr = PtrVal(
                                base=ptv.ptr.base,
                                offset=s_add(ptv.ptr.offset, s_mul(kv, delta)),
                                is_indirect=ptv.ptr.is_indirect or step_tv.is_loaded,
                                is_block_ptr=ptv.ptr.is_block_ptr,
                            )
                            self.env[pnm] = adv_tv
                            local_pre_advanced.add(pnm)
        prev_pre_advanced = self.pre_advanced_ptrs
        self.pre_advanced_ptrs = prev_pre_advanced | local_pre_advanced
        try:
            self._exec_stmts(st.body)
        finally:
            self.pre_advanced_ptrs = prev_pre_advanced
            self.active_loop_vars.pop()
            for _ in p2_constraints:
                self.loop_constraints.pop()

    def _join_tile_vals(self, a: TileVal, b: TileVal) -> TileVal:
        return TileVal(
            int_expr=a.int_expr if a.int_expr == b.int_expr else None,
            bool_expr=a.bool_expr if a.bool_expr == b.bool_expr else None,
            ptr=a.ptr if (a.ptr is not None and b.ptr is not None and a.ptr.base == b.ptr.base and a.ptr.offset == b.ptr.offset) else (a.ptr or b.ptr),
            shape=a.shape if a.shape else b.shape,
            axis_guards=dict(a.axis_guards) if a.axis_guards else dict(b.axis_guards),
            valid_guard=a.valid_guard if a.valid_guard == b.valid_guard else (a.valid_guard or b.valid_guard),
            in_fp=fp_join(a.in_fp, b.in_fp),
            oob_fp=fp_join(a.oob_fp, b.oob_fp),
            nan_cond=s_or(a.nan_cond, b.nan_cond),
            is_loaded=a.is_loaded or b.is_loaded,
            is_constexpr=a.is_constexpr and b.is_constexpr,
            is_vec_acc=a.is_vec_acc or b.is_vec_acc,
            acc_oob_polluted=a.acc_oob_polluted or b.acc_oob_polluted,
        )

    # -------------------------------------------------------------------------
    # Expression Evaluator
    # -------------------------------------------------------------------------

    def _eval_expr(self, node: ast.AST) -> TileVal:
        if isinstance(node, ast.Constant):
            if isinstance(node.value, bool):
                return tile_const_bool(node.value, is_constexpr=True)
            if isinstance(node.value, int):
                return tile_const_int(node.value, is_constexpr=True)
            if isinstance(node.value, float):
                return tile_const_float(node.value, is_constexpr=True)
            return TileVal(is_constexpr=True)

        if isinstance(node, ast.Name):
            if node.id in self.env:
                tv = self.env[node.id]
                if tv.is_vec_acc and tv.acc_oob_polluted:
                    self.vec_acc_live_after_loop.add(node.id)
                return tv
            if node.id == "True":
                return tile_const_bool(True)
            if node.id == "False":
                return tile_const_bool(False)
            return TileVal(int_expr=SVar(node.id), in_fp=FpVal(FpAbs.FINITE), oob_fp=FpVal(FpAbs.FINITE))

        if isinstance(node, ast.UnaryOp):
            v = self._eval_expr(node.operand)
            if isinstance(node.op, ast.USub):
                ie = SConst(-v.int_expr.val) if isinstance(v.int_expr, SConst) else (
                    SUnOp("-", v.int_expr) if v.int_expr is not None else None
                )
                return TileVal(
                    int_expr=ie,
                    shape=v.shape,
                    axis_guards=dict(v.axis_guards),
                    valid_guard=v.valid_guard,
                    in_fp=fp_neg(v.in_fp),
                    oob_fp=fp_neg(v.oob_fp),
                    nan_cond=v.nan_cond,
                    is_loaded=v.is_loaded,
                    is_constexpr=v.is_constexpr,
                )
            if isinstance(node.op, ast.UAdd):
                return v
            if isinstance(node.op, (ast.Invert, ast.Not)):
                return TileVal(
                    bool_expr=s_not(v.bool_expr),
                    shape=v.shape,
                    axis_guards=dict(v.axis_guards),
                    is_constexpr=v.is_constexpr,
                )
            return v

        if isinstance(node, ast.BinOp):
            l = self._eval_expr(node.left)
            r = self._eval_expr(node.right)
            return self._combine_binop(node.op, l, r)

        if isinstance(node, ast.BoolOp):
            vals = [self._eval_expr(v) for v in node.values]
            bexprs = [v.bool_expr for v in vals]
            return TileVal(bool_expr=s_and(*bexprs) if isinstance(node.op, ast.And) else s_or(*bexprs))

        if isinstance(node, ast.Compare):
            return self._eval_compare(node)

        if isinstance(node, ast.Subscript):
            return self._eval_subscript(node)

        if isinstance(node, ast.IfExp):
            cond = self._eval_expr(node.test)
            if isinstance(cond.bool_expr, SBool):
                return self._eval_expr(node.body if cond.bool_expr.val else node.orelse)
            if isinstance(cond.int_expr, SConst):
                return self._eval_expr(node.body if cond.int_expr.val != 0 else node.orelse)
            return self._join_tile_vals(self._eval_expr(node.body), self._eval_expr(node.orelse))

        if isinstance(node, ast.Call):
            return self._eval_call(node)

        if isinstance(node, ast.Attribute):
            return TileVal(is_constexpr=True)

        return TileVal(in_fp=FpVal(FpAbs.UNKNOWN), oob_fp=FpVal(FpAbs.UNKNOWN))

    def _eval_compare(self, node: ast.Compare) -> TileVal:
        if len(node.ops) != 1 or len(node.comparators) != 1:
            parts: list[SExpr] = []
            cur_l = self._eval_expr(node.left)
            shape = cur_l.shape
            aguards = dict(cur_l.axis_guards)
            for op, comp in zip(node.ops, node.comparators):
                cur_r = self._eval_expr(comp)
                sub = self._single_cmp(op, cur_l, cur_r)
                if sub.bool_expr is not None:
                    parts.append(sub.bool_expr)
                if not shape and cur_r.shape:
                    shape = cur_r.shape
                aguards.update(cur_r.axis_guards)
                cur_l = cur_r
            return TileVal(bool_expr=s_and(*parts), shape=shape, axis_guards=aguards)
        return self._single_cmp(node.ops[0], self._eval_expr(node.left), self._eval_expr(node.comparators[0]))

    def _single_cmp(self, op: ast.cmpop, l: TileVal, r: TileVal) -> TileVal:
        op_map = {ast.Lt: "<", ast.LtE: "<=", ast.Gt: ">", ast.GtE: ">=", ast.Eq: "==", ast.NotEq: "!="}
        sym = op_map.get(type(op))
        shape = l.shape if len(l.shape) >= len(r.shape) else r.shape
        aguards = dict(l.axis_guards)
        aguards.update(r.axis_guards)
        if sym is None:
            return TileVal(bool_expr=self._fresh_bool("fcmp"), shape=shape, axis_guards=aguards)

        if isinstance(l.int_expr, SConst) and isinstance(r.int_expr, SConst):
            ok, bval = sexpr_eval_concrete(SCmp(sym, l.int_expr, r.int_expr), {})
            if ok:
                return TileVal(bool_expr=SBool(bval), shape=shape, axis_guards=aguards, is_constexpr=(l.is_constexpr and r.is_constexpr))

        if l.int_expr is not None and r.int_expr is not None and not l.is_loaded and not r.is_loaded:
            cmp_expr: SExpr = SCmp(sym, l.int_expr, r.int_expr)
            if len(shape) == 1:
                aguards[0] = cmp_expr
            return TileVal(bool_expr=cmp_expr, shape=shape, axis_guards=aguards, is_constexpr=(l.is_constexpr and r.is_constexpr))

        return TileVal(bool_expr=self._fresh_bool("fcmp"), shape=shape, axis_guards=aguards)

    def _eval_subscript(self, node: ast.Subscript) -> TileVal:
        base = self._eval_expr(node.value)
        if isinstance(node.slice, ast.Tuple) and len(node.slice.elts) == 2:
            e0, e1 = node.slice.elts
            is_none0 = isinstance(e0, ast.Constant) and e0.value is None
            is_none1 = isinstance(e1, ast.Constant) and e1.value is None
            is_slice0 = isinstance(e0, ast.Slice)
            is_slice1 = isinstance(e1, ast.Slice)
            if is_slice0 and is_none1:
                res = self._rename_tile_lanes_for_axis(base, "r")
                d0 = res.shape[0] if res.shape else None
                new_ag = {}
                if 0 in res.axis_guards:
                    new_ag[0] = res.axis_guards[0]
                elif res.bool_expr is not None and len(res.shape) == 1:
                    new_ag[0] = res.bool_expr
                res.shape = (d0, SConst(1))
                res.axis_guards = new_ag
                return res
            if is_none0 and is_slice1:
                res = self._rename_tile_lanes_for_axis(base, "c")
                d0 = res.shape[0] if res.shape else None
                new_ag = {}
                if 0 in res.axis_guards:
                    new_ag[1] = res.axis_guards[0]
                elif res.bool_expr is not None and len(res.shape) == 1:
                    new_ag[1] = res.bool_expr
                res.shape = (SConst(1), d0)
                res.axis_guards = new_ag
                return res
        return base

    def _broadcast_shapes(self, s1: tuple[Optional[SExpr], ...], s2: tuple[Optional[SExpr], ...]) -> tuple[Optional[SExpr], ...]:
        if not s1:
            return s2
        if not s2:
            return s1
        if len(s1) == len(s2):
            out = []
            for a, b in zip(s1, s2):
                if isinstance(a, SConst) and a.val == 1:
                    out.append(b)
                elif isinstance(b, SConst) and b.val == 1:
                    out.append(a)
                else:
                    out.append(a if a is not None else b)
            return tuple(out)
        return s1 if len(s1) > len(s2) else s2

    def _combine_axis_guards(self, l: TileVal, r: TileVal) -> dict[int, SExpr]:
        out = dict(l.axis_guards)
        for ax, g in r.axis_guards.items():
            if ax in out:
                if out[ax] != g:
                    out[ax] = s_and(out[ax], g)
            else:
                out[ax] = g
        return out

    def _combine_binop(self, op: ast.operator, l: TileVal, r: TileVal) -> TileVal:
        shape = self._broadcast_shapes(l.shape, r.shape)
        aguards = self._combine_axis_guards(l, r)
        is_ce = l.is_constexpr and r.is_constexpr
        is_loaded = l.is_loaded or r.is_loaded

        if isinstance(op, ast.BitAnd) and (l.bool_expr is not None or r.bool_expr is not None):
            return TileVal(bool_expr=s_and(l.bool_expr, r.bool_expr), shape=shape, axis_guards=aguards, is_constexpr=is_ce)
        if isinstance(op, ast.BitOr) and (l.bool_expr is not None or r.bool_expr is not None):
            return TileVal(bool_expr=s_or(l.bool_expr, r.bool_expr), shape=shape, axis_guards=aguards, is_constexpr=is_ce)

        if l.ptr is not None and isinstance(op, (ast.Add, ast.Sub)):
            delta = r.int_expr
            if isinstance(op, ast.Sub) and delta is not None:
                delta = SConst(-delta.val) if isinstance(delta, SConst) else SUnOp("-", delta)
            return TileVal(
                ptr=PtrVal(base=l.ptr.base, offset=s_add(l.ptr.offset, delta), is_indirect=l.ptr.is_indirect or r.is_loaded),
                shape=shape,
                axis_guards=aguards,
            )
        if r.ptr is not None and isinstance(op, ast.Add):
            return TileVal(
                ptr=PtrVal(base=r.ptr.base, offset=s_add(r.ptr.offset, l.int_expr), is_indirect=r.ptr.is_indirect or l.is_loaded),
                shape=shape,
                axis_guards=aguards,
            )

        ie: Optional[SExpr] = None
        if l.int_expr is not None and r.int_expr is not None:
            if isinstance(op, ast.Add):
                ie = s_add(l.int_expr, r.int_expr)
            elif isinstance(op, ast.Sub):
                ie = s_sub(l.int_expr, r.int_expr)
            elif isinstance(op, ast.Mult):
                ie = s_mul(l.int_expr, r.int_expr)
            elif isinstance(op, ast.FloorDiv):
                ie = s_floordiv(l.int_expr, r.int_expr)
                # Handle non-constant positive divisor (e.g., swizzled GEMM `(pid % width) // group_size`):
                if ie is not None and not isinstance(r.int_expr, SConst) and isinstance(r.int_expr, SMinMax):
                    ie = self._fresh_nonneg_var("_swiz")
            elif isinstance(op, ast.Mod):
                ie = s_mod(l.int_expr, r.int_expr)
                if ie is not None and not isinstance(r.int_expr, SConst) and isinstance(r.int_expr, SMinMax):
                    ie = self._fresh_nonneg_var("_swiz")

        fp_op_map = {ast.Add: fp_add, ast.Sub: fp_sub, ast.Mult: fp_mul, ast.Div: fp_div, ast.FloorDiv: fp_div}
        fop = fp_op_map.get(type(op))
        if fop is None:
            # Bitwise shift/or on non-negative bit-packed values (e.g. `(bits << 32) | (0x7FFFFFFF - idx)`) preserves NONNEG!
            if isinstance(op, (ast.LShift, ast.RShift, ast.BitOr, ast.BitAnd)):
                res_in = FpVal(FpAbs.NONNEG) if (l.in_fp.state in (FpAbs.ZERO, FpAbs.NONNEG, FpAbs.POS_STRICT) and r.in_fp.state in (FpAbs.ZERO, FpAbs.NONNEG, FpAbs.POS_STRICT)) else FpVal(FpAbs.FINITE)
                res_oob = FpVal(FpAbs.NONNEG) if (l.oob_fp.state in (FpAbs.ZERO, FpAbs.NONNEG, FpAbs.POS_STRICT) and r.oob_fp.state in (FpAbs.ZERO, FpAbs.NONNEG, FpAbs.POS_STRICT)) else FpVal(FpAbs.FINITE)
            else:
                res_in, res_oob = FpVal(FpAbs.FINITE), FpVal(FpAbs.FINITE)
            return TileVal(
                int_expr=ie, shape=shape, axis_guards=aguards,
                valid_guard=l.valid_guard or r.valid_guard,
                in_fp=res_in, oob_fp=res_oob,
                nan_cond=s_or(l.nan_cond, r.nan_cond),
                is_loaded=is_loaded, is_constexpr=is_ce,
            )

        lg, rg = l.valid_guard, r.valid_guard
        if lg is None and rg is None:
            res_in = fop(l.in_fp, r.in_fp)
            res_oob = res_in
            res_guard = None
            new_nan = SBool(True) if res_in.state == FpAbs.NAN else SBool(False)
            nan_c = s_or(l.nan_cond, r.nan_cond, new_nan)
        elif lg is not None and rg is None:
            res_in = fop(l.in_fp, r.in_fp)
            res_oob = fop(l.oob_fp, r.in_fp)
            res_guard = lg
            nan_in = lg if res_in.state == FpAbs.NAN else SBool(False)
            nan_oob = s_not(lg) if res_oob.state == FpAbs.NAN else SBool(False)
            nan_c = s_or(l.nan_cond, r.nan_cond, nan_in, nan_oob)
        elif lg is None and rg is not None:
            res_in = fop(l.in_fp, r.in_fp)
            res_oob = fop(l.in_fp, r.oob_fp)
            res_guard = rg
            nan_in = rg if res_in.state == FpAbs.NAN else SBool(False)
            nan_oob = s_not(rg) if res_oob.state == FpAbs.NAN else SBool(False)
            nan_c = s_or(l.nan_cond, r.nan_cond, nan_in, nan_oob)
        elif lg == rg:
            res_in = fop(l.in_fp, r.in_fp)
            res_oob = fop(l.oob_fp, r.oob_fp)
            res_guard = lg
            nan_in = lg if res_in.state == FpAbs.NAN else SBool(False)
            nan_oob = s_not(lg) if res_oob.state == FpAbs.NAN else SBool(False)
            nan_c = s_or(l.nan_cond, r.nan_cond, nan_in, nan_oob)
        else:
            res_guard = s_and(lg, rg)
            res_in = fop(l.in_fp, r.in_fp)
            oob_both = fop(l.oob_fp, r.oob_fp)
            oob_l = fop(l.oob_fp, r.in_fp)
            oob_r = fop(l.in_fp, r.oob_fp)
            res_oob = fp_join(oob_both, fp_join(oob_l, oob_r))
            nan_parts: list[Optional[SExpr]] = [l.nan_cond, r.nan_cond]
            if res_in.state == FpAbs.NAN:
                nan_parts.append(s_and(lg, rg))
            if oob_both.state == FpAbs.NAN:
                nan_parts.append(s_and(s_not(lg), s_not(rg)))
            if oob_l.state == FpAbs.NAN:
                nan_parts.append(s_and(s_not(lg), rg))
            if oob_r.state == FpAbs.NAN:
                nan_parts.append(s_and(lg, s_not(rg)))
            nan_c = s_or(*nan_parts)

        return TileVal(
            int_expr=ie, shape=shape, axis_guards=aguards, valid_guard=res_guard,
            in_fp=res_in, oob_fp=res_oob, nan_cond=nan_c,
            is_loaded=is_loaded, is_constexpr=is_ce,
        )

    def _eval_unary_fp(self, v: TileVal, fn) -> TileVal:
        res_in = fn(v.in_fp)
        res_oob = fn(v.oob_fp) if v.valid_guard is not None else res_in
        nan_parts: list[Optional[SExpr]] = [v.nan_cond]
        if v.valid_guard is None:
            if res_in.state == FpAbs.NAN:
                nan_parts.append(SBool(True))
        else:
            if res_in.state == FpAbs.NAN:
                nan_parts.append(v.valid_guard)
            if res_oob.state == FpAbs.NAN:
                nan_parts.append(s_not(v.valid_guard))
        return TileVal(
            shape=v.shape, axis_guards=dict(v.axis_guards), valid_guard=v.valid_guard,
            in_fp=res_in, oob_fp=res_oob, nan_cond=s_or(*nan_parts),
            is_loaded=v.is_loaded, is_constexpr=v.is_constexpr,
        )

    def _eval_call(self, node: ast.Call) -> TileVal:
        fn = _call_name(node)

        if isinstance(node.func, ast.Attribute) and not fn.startswith(("tl.", "triton.", "libdevice.")):
            method = node.func.attr
            recv = self._eval_expr(node.func.value)
            if method == "to":
                return recv
            if method == "abs":
                return self._eval_unary_fp(recv, fp_abs)
            if method in ("reshape", "view", "trans"):
                return recv

        if fn == "float" and len(node.args) == 1:
            v = _eval_simple_const(node.args[0], self.mod_consts)
            if isinstance(v, str):
                try:
                    return tile_const_float(float(v), is_constexpr=True)
                except ValueError:
                    pass
            elif isinstance(v, (int, float)):
                return tile_const_float(float(v), is_constexpr=True)

        if fn in ("tl.program_id", "triton.language.program_id"):
            axis = 0
            if node.args:
                a0 = self._eval_expr(node.args[0])
                if isinstance(a0.int_expr, SConst):
                    axis = a0.int_expr.val
            pid_var = SVar(f"pid_{axis}")
            self._add_base_constraint(SCmp(">=", pid_var, SConst(0)))
            return TileVal(int_expr=pid_var, in_fp=FpVal(FpAbs.NONNEG), oob_fp=FpVal(FpAbs.NONNEG))

        if fn in ("tl.num_programs", "triton.language.num_programs"):
            axis = 0
            if node.args:
                a0 = self._eval_expr(node.args[0])
                if isinstance(a0.int_expr, SConst):
                    axis = a0.int_expr.val
            if self.binding is not None and axis < len(self.binding.grid_dims) and self.binding.grid_dims[axis] is not None:
                return TileVal(int_expr=self.binding.grid_dims[axis], in_fp=FpVal(FpAbs.POS_STRICT), oob_fp=FpVal(FpAbs.POS_STRICT))
            nv = SVar(f"num_progs_{axis}")
            self._add_base_constraint(SCmp(">=", nv, SConst(1)))
            return TileVal(int_expr=nv, in_fp=FpVal(FpAbs.POS_STRICT), oob_fp=FpVal(FpAbs.POS_STRICT))

        if fn in ("tl.arange", "triton.language.arange") and len(node.args) >= 2:
            lo_tv = self._eval_expr(node.args[0])
            hi_tv = self._eval_expr(node.args[1])
            self.arange_sites.append(
                ArangeSite(
                    lineno=node.lineno,
                    lo_expr=lo_tv.int_expr,
                    hi_expr=hi_tv.int_expr,
                    lo_is_constexpr=lo_tv.is_constexpr,
                    hi_is_constexpr=hi_tv.is_constexpr,
                    hi_pow2_guaranteed=hi_tv.is_pow2_guaranteed,
                    raw_src=ast.unparse(node),
                )
            )
            span = s_sub(hi_tv.int_expr, lo_tv.int_expr) if (lo_tv.int_expr is not None and hi_tv.int_expr is not None) else hi_tv.int_expr
            lane_nm = self._canonical_lane(lo_tv.int_expr, hi_tv.int_expr, span)
            lane_expr = s_add(lo_tv.int_expr, SVar(lane_nm)) if lo_tv.int_expr is not None else SVar(lane_nm)
            return TileVal(int_expr=lane_expr, shape=(span,), in_fp=FpVal(FpAbs.NONNEG), oob_fp=FpVal(FpAbs.NONNEG))

        if fn in ("tl.max_contiguous", "tl.multiple_of", "tl.assume", "tl.cast", "triton.language.max_contiguous", "triton.language.multiple_of"):
            return self._eval_expr(node.args[0]) if node.args else TileVal()

        if fn in ("tl.zeros", "triton.language.zeros"):
            shape = self._parse_tl_shape(node.args[0]) if node.args else ()
            is_1d_vec = len(shape) == 1 and not (isinstance(shape[0], SConst) and shape[0].val == 1)
            return TileVal(shape=shape, in_fp=FpVal(FpAbs.ZERO, 0.0), oob_fp=FpVal(FpAbs.ZERO, 0.0), is_vec_acc=is_1d_vec)

        if fn in ("tl.full", "triton.language.full") and len(node.args) >= 2:
            shape = self._parse_tl_shape(node.args[0])
            val_tv = self._eval_expr(node.args[1])
            return TileVal(int_expr=val_tv.int_expr, shape=shape, in_fp=val_tv.in_fp, oob_fp=val_tv.in_fp, nan_cond=val_tv.nan_cond)

        if fn in ("tl.make_block_ptr", "triton.language.make_block_ptr"):
            base_node = node.args[0] if node.args else None
            for kw in node.keywords:
                if kw.arg == "base":
                    base_node = kw.value
            base_tv = self._eval_expr(base_node) if base_node is not None else TileVal()
            bname = base_tv.ptr.base if base_tv.ptr is not None else "block_ptr"
            return TileVal(ptr=PtrVal(base=bname, offset=None, is_block_ptr=True))
        if fn in ("tl.advance", "triton.language.advance") and node.args:
            return self._eval_expr(node.args[0])

        if fn in ("tl.load", "triton.language.load"):
            return self._eval_tl_load(node)
        if fn in ("tl.store", "triton.language.store"):
            return self._eval_tl_store(node)
        if fn in (
            "tl.atomic_add",
            "tl.atomic_max",
            "tl.atomic_min",
            "tl.atomic_and",
            "tl.atomic_or",
            "tl.atomic_xor",
            "tl.atomic_xchg",
            "triton.language.atomic_add",
            "triton.language.atomic_max",
            "triton.language.atomic_min",
            "triton.language.atomic_and",
            "triton.language.atomic_or",
            "triton.language.atomic_xor",
            "triton.language.atomic_xchg",
        ):
            self._eval_tl_store(node)
            return TileVal(in_fp=FpVal(FpAbs.FINITE), oob_fp=FpVal(FpAbs.FINITE), is_loaded=True)
        if fn in ("tl.atomic_cas", "triton.language.atomic_cas"):
            ptr_tv = self._eval_expr(node.args[0]) if len(node.args) >= 1 else TileVal()
            val_tv = self._eval_expr(node.args[2]) if len(node.args) >= 3 else TileVal()
            if ptr_tv.ptr is not None:
                self.mem_sites.append(
                    MemAccessSite(
                        kind="store",
                        lineno=node.lineno,
                        ptr=ptr_tv.ptr,
                        mask=None,
                        path_cond=self._current_path(),
                        extra_constraints=list(self.loop_constraints),
                        stored_nan_cond=val_tv.nan_cond,
                    )
                )
                self._record_advisory_access(ptr_tv)
            return TileVal(in_fp=FpVal(FpAbs.FINITE), oob_fp=FpVal(FpAbs.FINITE), is_loaded=True)
        if fn in ("tl.where", "triton.language.where") and len(node.args) >= 3:
            return self._eval_tl_where(node)
        if fn in ("tl.sum", "triton.language.sum"):
            return self._eval_tl_reduction("sum", node)
        if fn in ("tl.max", "triton.language.max"):
            return self._eval_tl_reduction("max", node)
        if fn in ("tl.min", "triton.language.min"):
            return self._eval_tl_reduction("min", node)

        if fn in ("tl.exp", "tl.exp2", "tl.math.exp", "tl.math.exp2", "triton.language.exp"):
            return self._eval_unary_fp(self._eval_expr(node.args[0]), fp_exp)
        if fn in ("tl.sigmoid", "triton.language.sigmoid"):
            return self._eval_unary_fp(self._eval_expr(node.args[0]), fp_sigmoid)
        if fn in ("tanh", "tl.math.tanh", "libdevice.tanh", "tl.extra.cuda.libdevice.tanh"):
            return self._eval_unary_fp(self._eval_expr(node.args[0]), fp_tanh)
        if fn in ("tl.log", "tl.log2", "tl.math.log", "triton.language.log"):
            return self._eval_unary_fp(self._eval_expr(node.args[0]), fp_log)
        if fn in ("tl.abs", "abs", "triton.language.abs"):
            return self._eval_unary_fp(self._eval_expr(node.args[0]), fp_abs)
        if fn in ("tl.sqrt", "tl.rsqrt", "tl.math.sqrt", "tl.math.rsqrt"):
            v = self._eval_expr(node.args[0])
            return self._eval_unary_fp(
                v,
                lambda fv: FpVal(FpAbs.POS_STRICT) if fv.state == FpAbs.POS_STRICT else (
                    FpVal(FpAbs.NONNEG) if fv.is_finite() else FpVal(FpAbs.UNKNOWN)
                ),
            )
        if fn in ("tl.maximum", "triton.language.maximum") and len(node.args) >= 2:
            l = self._eval_expr(node.args[0])
            r = self._eval_expr(node.args[1])
            res = self._combine_fp2(l, r, fp_maximum)
            if l.int_expr is not None and r.int_expr is not None:
                res.int_expr = SMinMax("max", l.int_expr, r.int_expr)
            return res
        if fn in ("tl.minimum", "triton.language.minimum") and len(node.args) >= 2:
            l = self._eval_expr(node.args[0])
            r = self._eval_expr(node.args[1])
            res = self._combine_fp2(l, r, fp_minimum)
            if l.int_expr is not None and r.int_expr is not None:
                res.int_expr = SMinMax("min", l.int_expr, r.int_expr)
            return res
        if fn in ("tl.clamp", "triton.language.clamp") and len(node.args) >= 3:
            v = self._eval_expr(node.args[0])
            lo = self._eval_expr(node.args[1])
            hi = self._eval_expr(node.args[2])
            return self._combine_fp2(self._combine_fp2(v, lo, fp_maximum), hi, fp_minimum)
        if fn in ("tl.dot", "triton.language.dot"):
            self.has_dot = True
            a = self._eval_expr(node.args[0])
            b = self._eval_expr(node.args[1])
            sh = (a.shape[0] if a.shape else None, b.shape[-1] if b.shape else None)
            return TileVal(shape=sh, in_fp=FpVal(FpAbs.FINITE), oob_fp=FpVal(FpAbs.FINITE))
        if fn in ("tl.cdiv", "triton.cdiv") and len(node.args) >= 2:
            a0 = self._eval_expr(node.args[0])
            a1 = self._eval_expr(node.args[1])
            return TileVal(
                int_expr=s_cdiv(a0.int_expr, a1.int_expr),
                in_fp=FpVal(FpAbs.NONNEG),
                oob_fp=FpVal(FpAbs.NONNEG),
                is_constexpr=(a0.is_constexpr and a1.is_constexpr),
            )

        if fn in self.helper_funcs and self.inline_depth < 2:
            return self._inline_helper(self.helper_funcs[fn], node)

        return TileVal(in_fp=FpVal(FpAbs.FINITE), oob_fp=FpVal(FpAbs.FINITE))

    def _inline_helper(self, hfn: ast.FunctionDef, call: ast.Call) -> TileVal:
        self.inline_depth += 1
        saved_env = self.env
        new_env: dict[str, TileVal] = {k: saved_env[k] for k in self.mod_consts if k in saved_env}
        pnames = [a.arg for a in hfn.args.args]
        for pname, anode in zip(pnames, call.args):
            new_env[pname] = self._eval_expr(anode)
        for kw in call.keywords:
            if kw.arg in pnames:
                new_env[kw.arg] = self._eval_expr(kw.value)
        self.env = new_env
        ret_val = TileVal(in_fp=FpVal(FpAbs.FINITE), oob_fp=FpVal(FpAbs.FINITE))
        for st in hfn.body:
            if isinstance(st, ast.Return) and st.value is not None:
                ret_val = self._eval_expr(st.value)
                break
            self._exec_stmts([st])
        self.env = saved_env
        self.inline_depth -= 1
        return ret_val

    def _parse_tl_shape(self, node: ast.AST) -> tuple[Optional[SExpr], ...]:
        if isinstance(node, (ast.Tuple, ast.List)):
            return tuple(self._eval_expr(e).int_expr for e in node.elts)
        return (self._eval_expr(node).int_expr,)

    def _combine_fp2(self, l: TileVal, r: TileVal, fn) -> TileVal:
        shape = self._broadcast_shapes(l.shape, r.shape)
        aguards = self._combine_axis_guards(l, r)
        lg, rg = l.valid_guard, r.valid_guard
        if lg is None and rg is None:
            res_in = fn(l.in_fp, r.in_fp)
            return TileVal(
                shape=shape, axis_guards=aguards, valid_guard=None,
                in_fp=res_in, oob_fp=res_in, nan_cond=s_or(l.nan_cond, r.nan_cond),
            )
        guard = lg if rg is None else (rg if lg is None else (lg if lg == rg else s_and(lg, rg)))
        res_in = fn(l.in_fp, r.in_fp)
        res_oob = fn(l.oob_fp if lg is not None else l.in_fp, r.oob_fp if rg is not None else r.in_fp)
        return TileVal(
            shape=shape, axis_guards=aguards, valid_guard=guard,
            in_fp=res_in, oob_fp=res_oob, nan_cond=s_or(l.nan_cond, r.nan_cond),
        )

    def _eval_tl_load(self, node: ast.Call) -> TileVal:
        ptr_tv = self._eval_expr(node.args[0]) if node.args else TileVal()
        mask_node = node.args[1] if len(node.args) >= 2 else None
        other_node = node.args[2] if len(node.args) >= 3 else None
        for kw in node.keywords:
            if kw.arg == "mask":
                mask_node = kw.value
            elif kw.arg == "other":
                other_node = kw.value

        mask_tv = self._eval_expr(mask_node) if mask_node is not None else None
        other_tv = self._eval_expr(other_node) if other_node is not None else None
        mask_expr = mask_tv.bool_expr if mask_tv is not None else None

        if ptr_tv.ptr is not None:
            self.mem_sites.append(
                MemAccessSite(
                    kind="load",
                    lineno=node.lineno,
                    ptr=ptr_tv.ptr,
                    mask=mask_expr,
                    path_cond=self._current_path(),
                    extra_constraints=list(self.loop_constraints),
                )
            )
            self._record_advisory_access(ptr_tv)

        shape = ptr_tv.shape if ptr_tv.shape else (mask_tv.shape if mask_tv is not None else ())
        aguards = dict(ptr_tv.axis_guards)
        if mask_tv is not None:
            aguards.update(mask_tv.axis_guards)
            if len(shape) == 1 and 0 not in aguards and mask_expr is not None:
                aguards[0] = mask_expr

        if mask_expr is not None:
            oob = other_tv.in_fp if other_tv is not None else FpVal(FpAbs.UNKNOWN)
            return TileVal(
                shape=shape, axis_guards=aguards, valid_guard=mask_expr,
                in_fp=FpVal(FpAbs.FINITE), oob_fp=oob, nan_cond=SBool(False), is_loaded=True,
            )
        return TileVal(
            shape=shape, axis_guards=aguards, valid_guard=None,
            in_fp=FpVal(FpAbs.FINITE), oob_fp=FpVal(FpAbs.FINITE), nan_cond=SBool(False), is_loaded=True,
        )

    def _eval_tl_store(self, node: ast.Call) -> TileVal:
        ptr_tv = self._eval_expr(node.args[0]) if len(node.args) >= 1 else TileVal()
        val_tv = self._eval_expr(node.args[1]) if len(node.args) >= 2 else TileVal()
        mask_node = node.args[2] if len(node.args) >= 3 else None
        for kw in node.keywords:
            if kw.arg == "mask":
                mask_node = kw.value
        mask_tv = self._eval_expr(mask_node) if mask_node is not None else None
        mask_expr = mask_tv.bool_expr if mask_tv is not None else None

        if ptr_tv.ptr is not None:
            self.mem_sites.append(
                MemAccessSite(
                    kind="store",
                    lineno=node.lineno,
                    ptr=ptr_tv.ptr,
                    mask=mask_expr,
                    path_cond=self._current_path(),
                    extra_constraints=list(self.loop_constraints),
                    stored_nan_cond=val_tv.nan_cond,
                )
            )
            self._record_advisory_access(ptr_tv)
        return TileVal()

    def _eval_tl_where(self, node: ast.Call) -> TileVal:
        cond_node = node.args[0]
        cond_tv = self._eval_expr(cond_node)
        t_tv = self._eval_expr(node.args[1])
        f_tv = self._eval_expr(node.args[2])

        shape = self._broadcast_shapes(cond_tv.shape, self._broadcast_shapes(t_tv.shape, f_tv.shape))
        aguards = self._combine_axis_guards(cond_tv, TileVal(axis_guards=self._combine_axis_guards(t_tv, f_tv)))
        c = cond_tv.bool_expr

        # Exact handling for `tl.where(x == -float('inf'), finite_const, expr)` on BOTH scalars AND vectors!
        if isinstance(cond_node, ast.Compare) and len(cond_node.ops) == 1 and isinstance(cond_node.ops[0], ast.Eq):
            lhs_c = self._eval_expr(cond_node.left)
            rhs_c = self._eval_expr(cond_node.comparators[0])
            target_inf = None
            tested_tv = None
            if rhs_c.in_fp.state in (FpAbs.NEG_INF, FpAbs.POS_INF) and rhs_c.valid_guard is None:
                target_inf = rhs_c.in_fp.state
                tested_tv = lhs_c
            elif lhs_c.in_fp.state in (FpAbs.NEG_INF, FpAbs.POS_INF) and lhs_c.valid_guard is None:
                target_inf = lhs_c.in_fp.state
                tested_tv = rhs_c

            if target_inf is not None and tested_tv is not None:
                vg = f_tv.valid_guard or tested_tv.valid_guard or t_tv.valid_guard
                # In-bounds regime:
                if tested_tv.in_fp.state == target_inf:
                    res_in = t_tv.in_fp
                    nan_in = t_tv.nan_cond
                elif tested_tv.in_fp.is_finite():
                    res_in = f_tv.in_fp
                    nan_in = s_and(vg, f_tv.nan_cond) if vg is not None else f_tv.nan_cond
                else:
                    res_in = fp_join(t_tv.in_fp, f_tv.in_fp) if f_tv.in_fp.is_finite() else t_tv.in_fp
                    nan_in = SBool(False)
                # OOB regime:
                if vg is not None:
                    tested_oob = tested_tv.oob_fp if tested_tv.valid_guard is not None else tested_tv.in_fp
                    t_oob = t_tv.oob_fp if t_tv.valid_guard is not None else t_tv.in_fp
                    f_oob = f_tv.oob_fp if f_tv.valid_guard is not None else f_tv.in_fp
                    if tested_oob.state == target_inf:
                        # Condition `x == -inf` is PROVABLY TRUE on ~vg -> selects t_oob (sanitizes f_tv NaN!)
                        res_oob = t_oob
                        nan_oob = s_and(s_not(vg), t_tv.nan_cond)
                    elif tested_oob.is_finite():
                        res_oob = f_oob
                        nan_oob = s_and(s_not(vg), f_tv.nan_cond)
                    else:
                        res_oob = fp_join(t_oob, f_oob)
                        nan_oob = SBool(False)
                    return TileVal(
                        shape=shape, axis_guards=aguards, valid_guard=vg,
                        in_fp=res_in, oob_fp=res_oob, nan_cond=s_or(nan_in, nan_oob),
                    )
                return TileVal(
                    shape=shape, axis_guards=aguards, valid_guard=None,
                    in_fp=res_in, oob_fp=res_in, nan_cond=nan_in,
                )

        if c is None:
            return self._join_tile_vals(t_tv, f_tv)

        if self._is_mask_predicate(c):
            if isinstance(c, SNot):
                pos_mask = c.item
                in_fp = f_tv.in_fp
                oob_fp = t_tv.in_fp if t_tv.valid_guard is None else t_tv.oob_fp
                nan_c = s_or(s_and(c, t_tv.nan_cond), s_and(pos_mask, f_tv.nan_cond))
                if len(shape) == 1 and 0 not in aguards:
                    aguards[0] = pos_mask
                return TileVal(shape=shape, axis_guards=aguards, valid_guard=pos_mask, in_fp=in_fp, oob_fp=oob_fp, nan_cond=nan_c)
            in_fp = t_tv.in_fp
            oob_fp = f_tv.in_fp if f_tv.valid_guard is None else f_tv.oob_fp
            nan_c = s_or(s_and(c, t_tv.nan_cond), s_and(s_not(c), f_tv.nan_cond))
            if len(shape) == 1 and 0 not in aguards:
                aguards[0] = c
            return TileVal(shape=shape, axis_guards=aguards, valid_guard=c, in_fp=in_fp, oob_fp=oob_fp, nan_cond=nan_c)

        vg = t_tv.valid_guard or f_tv.valid_guard
        in_fp = fp_join(t_tv.in_fp, f_tv.in_fp)
        # ReLU pattern `tl.where(x > 0.0, x, 0.0)` or `tl.where(x >= 0.0, x, 0.0)` -> provably NONNEG!
        if (
            isinstance(cond_node, ast.Compare)
            and len(cond_node.ops) == 1
            and isinstance(cond_node.ops[0], (ast.Gt, ast.GtE))
            and f_tv.in_fp.state == FpAbs.ZERO
        ):
            rhs_cmp = self._eval_expr(cond_node.comparators[0])
            if rhs_cmp.in_fp.state == FpAbs.ZERO and t_tv.in_fp.is_finite():
                in_fp = FpVal(FpAbs.NONNEG)
        t_oob = t_tv.oob_fp if t_tv.valid_guard is not None else t_tv.in_fp
        f_oob = f_tv.oob_fp if f_tv.valid_guard is not None else f_tv.in_fp
        oob_fp = fp_join(t_oob, f_oob)
        if in_fp.state == FpAbs.NONNEG and f_oob.state == FpAbs.ZERO and t_oob.is_finite():
            oob_fp = FpVal(FpAbs.NONNEG)
        nan_c = s_or(s_and(c, t_tv.nan_cond), s_and(s_not(c), f_tv.nan_cond))
        return TileVal(shape=shape, axis_guards=aguards, valid_guard=vg, in_fp=in_fp, oob_fp=oob_fp, nan_cond=nan_c)

    def _is_mask_predicate(self, expr: SExpr) -> bool:
        if isinstance(expr, SCmp):
            return any(v.startswith("lane_") for v in sexpr_vars(expr))
        if isinstance(expr, SNot):
            return self._is_mask_predicate(expr.item)
        if isinstance(expr, SAnd):
            return any(self._is_mask_predicate(it) for it in expr.items)
        return False

    def _eval_tl_reduction(self, op: Literal["sum", "max", "min"], node: ast.Call) -> TileVal:
        val_tv = self._eval_expr(node.args[0]) if node.args else TileVal()
        axis: Optional[int] = 0
        if len(node.args) >= 2:
            ax_tv = self._eval_expr(node.args[1])
            if isinstance(ax_tv.int_expr, SConst):
                axis = ax_tv.int_expr.val
        for kw in node.keywords:
            if kw.arg == "axis":
                ax_tv = self._eval_expr(kw.value)
                if isinstance(ax_tv.int_expr, SConst):
                    axis = ax_tv.int_expr.val

        self.reduction_sites.append(
            ReductionSite(
                op=op, lineno=node.lineno, axis=axis, val=val_tv,
                path_cond=self._current_path(), extra_constraints=list(self.loop_constraints),
            )
        )

        if len(val_tv.shape) <= 1:
            out_shape: tuple[Optional[SExpr], ...] = ()
            out_ag: dict[int, SExpr] = {}
            out_vg: Optional[SExpr] = None
        else:
            ax = axis if (axis is not None and axis >= 0) else 0
            out_shape = tuple(d for i, d in enumerate(val_tv.shape) if i != ax)
            out_ag = {}
            rem = 0
            for i in range(len(val_tv.shape)):
                if i == ax:
                    continue
                if i in val_tv.axis_guards:
                    out_ag[rem] = val_tv.axis_guards[i]
                rem += 1
            out_vg = out_ag.get(0) if len(out_shape) == 1 else None

        if op == "sum":
            if val_tv.in_fp.state == FpAbs.POS_STRICT:
                out_fp = FpVal(FpAbs.POS_STRICT)
            elif val_tv.in_fp.state in (FpAbs.NONNEG, FpAbs.ZERO, FpAbs.UNDERFLOW_TINY):
                out_fp = FpVal(FpAbs.NONNEG)
            elif val_tv.in_fp.is_finite():
                out_fp = FpVal(FpAbs.FINITE)
            else:
                out_fp = FpVal(FpAbs.UNKNOWN)
        else:
            out_fp = FpVal(FpAbs.FINITE) if val_tv.in_fp.is_finite() else FpVal(FpAbs.UNKNOWN)

        return TileVal(shape=out_shape, axis_guards=out_ag, valid_guard=out_vg, in_fp=out_fp, oob_fp=out_fp, nan_cond=SBool(False))

    def _record_advisory_access(self, ptr_tv: TileVal) -> None:
        if ptr_tv.ptr is None:
            return
        elems = 1
        for d in ptr_tv.shape:
            elems *= d.val if isinstance(d, SConst) else 64
        dtype_b = 4
        if self.binding is not None and ptr_tv.ptr.base in self.binding.ptr_specs:
            dtype_b = self.binding.ptr_specs[ptr_tv.ptr.base].dtype_bytes
        self.total_load_tile_bytes += elems * dtype_b

        if ptr_tv.ptr.offset is not None and ptr_tv.shape:
            last_dim = ptr_tv.shape[-1]
            if isinstance(last_dim, SConst):
                if last_dim.val >= 4 and last_dim.val % 4 == 0:
                    self.vec4_checks.append((True, f"{ptr_tv.ptr.base}: inner block={last_dim.val} div by 4"))
                else:
                    self.vec4_checks.append((False, f"{ptr_tv.ptr.base}: inner block={last_dim.val} not div by 4"))

    # -------------------------------------------------------------------------
    # Z3 Solvers & Concrete Witness Verification (Single-Solver Push/Pop!)
    # -------------------------------------------------------------------------

    def _solve_all_checks(
        self,
    ) -> tuple[dict[str, Literal["PASS", "REJECT", "UNKNOWN"]], list[Witness], list[str], AdvisoryReport]:
        ctx = z3.Context()
        witnesses: list[Witness] = []
        unknown_reasons: list[str] = []
        statuses: dict[str, Literal["PASS", "REJECT", "UNKNOWN"]] = {
            "1A_OOB": "PASS",
            "1B_MASKED_REDUCTION_LEAK": "PASS",
            "1C_NAN_TAINT": "PASS",
            "1D_ARANGE_POW2": "PASS",
        }

        # Check 1D (QF_BV + constexpr across ALL autotune configs!)
        s1d, w1d, u1d = self._check_1d_arange(ctx)
        statuses["1D_ARANGE_POW2"] = s1d
        witnesses.extend(w1d)
        unknown_reasons.extend(u1d)

        # Build ONE shared QF_LIA solver with base_constraints pre-loaded for push/pop reuse!
        base_lowerer = Z3Lowerer(ctx, self.concrete_ints, enable_prod_proxy=False)
        base_solver = z3.SolverFor("QF_LIA", ctx=ctx)
        base_solver.set("timeout", Z3_TIMEOUT_MS)
        base_kept: list[SExpr] = []
        for c in self.base_constraints:
            zc = base_lowerer.lower(c)
            if zc is not None:
                base_solver.add(zc)
                base_kept.append(c)

        # Check 1A (Symbolic OOB)
        s1a, w1a, u1a = self._check_1a_oob(ctx, base_solver, base_lowerer, base_kept)
        statuses["1A_OOB"] = s1a
        witnesses.extend(w1a)
        unknown_reasons.extend(u1a)

        # Check 1B (Masked-Reduction OOB Leak)
        s1b, w1b, u1b = self._check_1b_masked_reduction(ctx, base_solver, base_lowerer, base_kept)
        statuses["1B_MASKED_REDUCTION_LEAK"] = s1b
        witnesses.extend(w1b)
        unknown_reasons.extend(u1b)

        # Check 1C (IEEE-754 NaN Taint)
        s1c, w1c, u1c = self._check_1c_nan_taint(ctx, base_solver, base_lowerer, base_kept)
        statuses["1C_NAN_TAINT"] = s1c
        witnesses.extend(w1c)
        unknown_reasons.extend(u1c)

        adv = self._build_advisory()
        return statuses, witnesses, unknown_reasons, adv

    def _check_1d_arange(
        self, ctx: z3.Context
    ) -> tuple[Literal["PASS", "REJECT", "UNKNOWN"], list[Witness], list[str]]:
        witnesses: list[Witness] = []
        unknowns: list[str] = []
        status: Literal["PASS", "REJECT", "UNKNOWN"] = "PASS"

        # Also validate EVERY autotune config's constexpr values if any arange references an autotune key
        bv_solver: Optional[z3.Solver] = None

        for site in self.arange_sites:
            if not site.hi_is_constexpr or not site.lo_is_constexpr:
                vs = sexpr_vars(site.hi_expr) | sexpr_vars(site.lo_expr)
                non_ce = [v for v in vs if v in self.param_names and v not in self.constexpr_params] or ["runtime_arg"]
                witnesses.append(
                    Witness(
                        check_id="1D_ARANGE_POW2",
                        kernel_name=self.fn.name,
                        lineno=site.lineno,
                        summary=f"tl.arange argument is not tl.constexpr ({site.raw_src})",
                        model_values={"non_constexpr_vars": non_ce},
                        verified_concretely=True,
                        evidence={"raw": site.raw_src, "subcheck": "constexpr"},
                    )
                )
                status = "REJECT"
                continue

            if site.hi_pow2_guaranteed and (site.lo_expr is None or (isinstance(site.lo_expr, SConst) and site.lo_expr.val == 0)):
                continue

            span_expr = s_sub(site.hi_expr, site.lo_expr) if (site.lo_expr is not None and site.hi_expr is not None) else site.hi_expr
            spans_to_check: list[int] = []
            if isinstance(span_expr, SConst):
                spans_to_check.append(span_expr.val)
            # Check across all autotune configs if span references an autotune key
            if self.autotune_cfgs and site.hi_expr is not None:
                # Re-evaluate raw span if hi came from an autotune config key
                for cd, _, _ in self.autotune_cfgs:
                    for ck, cv in cd.items():
                        if isinstance(cv, int) and ck in site.raw_src and cv not in spans_to_check:
                            # Only if hi itself is directly that key
                            if site.raw_src.strip().endswith(f", {ck})") or site.raw_src.strip().endswith(f",{ck})"):
                                spans_to_check.append(cv)

            for span_val in spans_to_check:
                # Fast pre-check + Z3 QF_BV verification
                if span_val > 0 and (span_val & (span_val - 1)) == 0:
                    continue
                if bv_solver is None:
                    bv_solver = z3.SolverFor("QF_BV", ctx=ctx)
                    bv_solver.set("timeout", Z3_TIMEOUT_MS)
                bv_solver.push()
                bv = z3.BitVec("span", 32, ctx=ctx)
                bv_solver.add(bv == z3.BitVecVal(span_val & 0xFFFFFFFF, 32, ctx=ctx))
                bv_solver.add(z3.Or(bv <= 0, (bv & (bv - 1)) != 0))
                res = bv_solver.check()
                bv_solver.pop()
                if res == z3.sat and (span_val <= 0 or (span_val & (span_val - 1)) != 0):
                    witnesses.append(
                        Witness(
                            check_id="1D_ARANGE_POW2",
                            kernel_name=self.fn.name,
                            lineno=site.lineno,
                            summary=f"tl.arange span={span_val} is not a positive power of 2 ({site.raw_src})",
                            model_values={"span": span_val},
                            verified_concretely=True,
                            evidence={"raw": site.raw_src, "span": span_val, "subcheck": "pow2"},
                        )
                    )
                    status = "REJECT"
                    break
                if res == z3.unknown:
                    unknowns.append(f"1D_timeout@L{site.lineno}")
                    if status == "PASS":
                        status = "UNKNOWN"
        return status, witnesses, unknowns

    def _check_1a_oob(
        self,
        ctx: z3.Context,
        base_solver: z3.Solver,
        base_lowerer: Z3Lowerer,
        base_kept: list[SExpr],
    ) -> tuple[Literal["PASS", "REJECT", "UNKNOWN"], list[Witness], list[str]]:
        witnesses: list[Witness] = []
        unknowns: list[str] = []
        status: Literal["PASS", "REJECT", "UNKNOWN"] = "PASS"

        # Lazy proxy solver for symbolic-shape Logical Strided Safety proofs
        proxy_solver: Optional[z3.Solver] = None
        proxy_lowerer: Optional[Z3Lowerer] = None
        seen_concrete_queries: set[tuple[Any, ...]] = set()
        seen_sym_queries: set[tuple[Any, ...]] = set()

        for site in self.mem_sites:
            if time.perf_counter() > self.deadline:
                unknowns.append("1A_budget_exceeded")
                if status == "PASS":
                    status = "UNKNOWN"
                break

            if site.ptr.is_block_ptr:
                unknowns.append(f"1A_unmodeled_block_ptr:{site.ptr.base}@L{site.lineno}")
                if status == "PASS":
                    status = "UNKNOWN"
                continue
            if site.ptr.is_indirect:
                unknowns.append(f"1A_indirect_gather:{site.ptr.base}@L{site.lineno}")
                if status == "PASS":
                    status = "UNKNOWN"
                continue
            if self.binding is None or site.ptr.base not in self.binding.ptr_specs:
                unknowns.append(f"1A_unbound_ptr:{site.ptr.base}@L{site.lineno}")
                if status == "PASS":
                    status = "UNKNOWN"
                continue

            tspec = self.binding.ptr_specs[site.ptr.base]
            c_numel = tspec.concrete_numel()

            # Path A: Concrete contiguous tensor -> exact QF_LIA check!
            if c_numel is not None and tspec.contiguous and site.ptr.offset is not None:
                qkey = (site.kind, c_numel, tspec.dtype_bytes, site.ptr.offset, site.mask, site.path_cond, tuple(site.extra_constraints))
                if qkey in seen_concrete_queries:
                    continue
                seen_concrete_queries.add(qkey)

                z_off = base_lowerer.lower(site.ptr.offset)
                if z_off is not None:
                    base_solver.push()
                    dropped = False
                    extra_kept: list[SExpr] = []
                    for c in list(site.extra_constraints) + [site.path_cond] + ([site.mask] if site.mask is not None else []):
                        zc = base_lowerer.lower(c)
                        if zc is not None:
                            base_solver.add(zc)
                            extra_kept.append(c)
                        else:
                            if c is site.mask or c is site.path_cond:
                                dropped = True
                    if dropped:
                        base_solver.pop()
                        unknowns.append(f"1A_nonlinear_guard:{site.ptr.base}@L{site.lineno}")
                        if status == "PASS":
                            status = "UNKNOWN"
                        continue

                    # Hardware-accurate OOB threshold:
                    #   - tl.store: ANY OOB (< 0 or >= numel) is catastrophic -> slack = 0!
                    #   - tl.load: underflow (< 0) OR exceeding PyTorch's 512-byte CUDA allocator
                    #     alignment granularity (>= numel + max(128, 512 // dtype_bytes)) is a
                    #     guaranteed crash / hard-reject; small tail reads (< 512B) are advisory UB!
                    slack = 0 if site.kind == "store" else max(128, CUDA_ALLOCATOR_GRANULARITY_BYTES // max(1, tspec.dtype_bytes))
                    base_solver.add(z3.Or(z_off < 0, z_off >= c_numel + slack))
                    res = base_solver.check()
                    if res == z3.unknown:
                        base_solver.pop()
                        unknowns.append(f"1A_timeout:{site.ptr.base}@L{site.lineno}")
                        if status == "PASS":
                            status = "UNKNOWN"
                        continue
                    if res == z3.sat:
                        model = base_solver.model()
                        int_env, bool_env = self._extract_model_env(model, base_lowerer)
                        base_solver.pop()
                        verified, off_val = self._verify_1a_witness(
                            site, c_numel, slack, base_kept + extra_kept, int_env, bool_env
                        )
                        if verified:
                            witnesses.append(
                                Witness(
                                    check_id="1A_OOB",
                                    kernel_name=self.fn.name,
                                    lineno=site.lineno,
                                    summary=(
                                        f"OOB {site.kind} on '{site.ptr.base}': concrete offset={off_val} "
                                        f"outside [0, {c_numel}) (slack={slack}) while mask holds"
                                    ),
                                    model_values={**int_env, "offset": off_val, "tensor_numel": c_numel},
                                    verified_concretely=True,
                                    evidence={
                                        "ptr": site.ptr.base,
                                        "kind": site.kind,
                                        "offset": off_val,
                                        "tensor_numel": c_numel,
                                        "tensor_shape": tspec.concrete_shape,
                                        "overshoot_elems": max(0, off_val - c_numel + 1) if off_val >= c_numel else -off_val,
                                    },
                                )
                            )
                            status = "REJECT"
                            break
                        continue
                    else:
                        # UNSAT for hard crash; optionally note sub-512B tail-read UB as advisory
                        base_solver.pop()
                        if slack > 0 and site.mask is None:
                            base_solver.push()
                            for c in extra_kept:
                                zc = base_lowerer.lower(c)
                                if zc is not None:
                                    base_solver.add(zc)
                            base_solver.add(z_off >= c_numel)
                            if base_solver.check() == z3.sat:
                                self.soft_warnings.append(
                                    f"advisory_memcheck_tail_read_ub:{site.ptr.base}@L{site.lineno}"
                                )
                            base_solver.pop()
                        continue

            # Path B: Symbolic shape or strided layout -> Logical Strided Safety Theorem!
            if site.ptr.offset is None:
                unknowns.append(f"1A_unmodeled_offset:{site.ptr.base}@L{site.lineno}")
                if status == "PASS":
                    status = "UNKNOWN"
                continue

            skey = (site.ptr.base, site.ptr.offset, site.mask, site.path_cond, tuple(site.extra_constraints))
            if skey in seen_sym_queries:
                continue
            seen_sym_queries.add(skey)

            if proxy_solver is None:
                proxy_lowerer = Z3Lowerer(ctx, self.concrete_ints, enable_prod_proxy=True)
                proxy_solver = z3.SolverFor("QF_LIA", ctx=ctx)
                proxy_solver.set("timeout", Z3_TIMEOUT_MS)
                for c in self.base_constraints:
                    zc = proxy_lowerer.lower(c)
                    if zc is not None:
                        proxy_solver.add(zc)
                for pv in proxy_lowerer.proxy_vars.values():
                    proxy_solver.add(pv >= 1)

            assert proxy_lowerer is not None
            if self._is_symbolically_safe_access(site, tspec, proxy_solver, proxy_lowerer):
                continue

            tag = "1A_nonlinear_offset" if (c_numel is not None) else "1A_symbolic_shape"
            unknowns.append(f"{tag}:{site.ptr.base}@L{site.lineno}")
            if status == "PASS":
                status = "UNKNOWN"

        return status, witnesses, unknowns

    def _is_symbolically_safe_access(
        self,
        site: MemAccessSite,
        tspec: TensorSpec,
        psolver: z3.Solver,
        plowerer: Z3Lowerer,
    ) -> bool:
        """Prove symbolic/strided memory safety in QF_LIA using Logical Strided Safety + Product Proxy."""
        off = site.ptr.offset
        if off is None:
            return False

        # Pattern 1: Flat 1D bound `0 <= offset < total_numel` (works WITH OR WITHOUT mask!)
        t_numel = tspec.total_numel_expr()
        if tspec.contiguous and t_numel is not None:
            if self._prove_bounds_qflia(off, t_numel, site, psolver, plowerer):
                return True

        # Pattern 2: Logical Strided Safety Theorem on multi-axis shape `(D_0, ..., D_{r-1})`
        sh = tspec.resolved_shape()
        if sh is not None and len(sh) >= 2:
            terms = _flatten_add_terms(off)
            if all(sign == 1 for sign, _ in terms):
                raw_terms = [t for _, t in terms]
                # Partition into strided terms matching axis `len-2` (or axis 0) and unit-stride remainder!
                # Handles `(pid_0 * keys) + (pid_1 * 512 + lane)` and `(row * V) + (start + lane)` cleanly!
                if self._match_partitioned_2d_strided(raw_terms, site, tspec, sh, psolver, plowerer):
                    return True
                # Try 3-term strided/row-major: `i0 * s0 + i1 * s1 + i2`
                if len(raw_terms) >= 3 and len(sh) >= 3:
                    if self._match_nterm_strided(raw_terms, site, tspec, sh, psolver, plowerer):
                        return True

        return False

    def _match_partitioned_2d_strided(
        self,
        raw_terms: list[SExpr],
        site: MemAccessSite,
        tspec: TensorSpec,
        sh: tuple[Optional[SExpr], ...],
        psolver: z3.Solver,
        plowerer: Z3Lowerer,
    ) -> bool:
        d_last = sh[-1]
        if d_last is None:
            return False
        d_lead: Optional[SExpr] = SConst(1)
        for d in sh[:-1]:
            if d is None:
                d_lead = None
                break
            d_lead = s_mul(d_lead, d)
        if d_lead is None:
            return False

        # Find all terms multiplied by the row stride (axis len-2, or axis 0 for 2D)
        row_idx_parts: list[SExpr] = []
        col_parts: list[SExpr] = []
        for term in raw_terms:
            matched_row = False
            for cand_row, cand_st in self._extract_mul_pair(term):
                if self._is_valid_stride_for_axis(cand_st, site.ptr.base, len(sh) - 2, tspec, sh) or (
                    len(sh) == 2 and self._is_valid_stride_for_axis(cand_st, site.ptr.base, 0, tspec, sh)
                ):
                    row_idx_parts.append(cand_row)
                    matched_row = True
                    break
            if not matched_row:
                col_parts.append(term)

        if not row_idx_parts:
            return False
        row_idx: Optional[SExpr] = SConst(0)
        for p in row_idx_parts:
            row_idx = s_add(row_idx, p)
        if row_idx is None:
            return False
        if not self._prove_bounds_qflia(row_idx, d_lead, site, psolver, plowerer):
            return False

        if not col_parts:
            # Accessing column 0 of a valid row!
            return True
        col_sum: Optional[SExpr] = SConst(0)
        for p in col_parts:
            col_sum = s_add(col_sum, p)
        if col_sum is None:
            return False
        # Check direct col_sum (stride 1) OR col_sum = col_idx * stride_last!
        if self._prove_bounds_qflia(col_sum, d_last, site, psolver, plowerer):
            return True
        if len(col_parts) == 1:
            for cand_col, cand_st in self._extract_mul_pair(col_parts[0]):
                if self._is_valid_stride_for_axis(cand_st, site.ptr.base, len(sh) - 1, tspec, sh):
                    if self._prove_bounds_qflia(cand_col, d_last, site, psolver, plowerer):
                        return True
        return False

    def _extract_mul_pair(self, term: SExpr) -> list[tuple[SExpr, SExpr]]:
        """Return candidate `(idx, stride)` decompositions of `term`."""
        pairs: list[tuple[SExpr, SExpr]] = []
        if isinstance(term, SBinOp) and term.op == "*":
            pairs.append((term.left, term.right))
            pairs.append((term.right, term.left))
        return pairs

    def _is_valid_stride_for_axis(self, stride_expr: SExpr, ptr_name: str, axis: int, tspec: TensorSpec, sh: tuple[Optional[SExpr], ...]) -> bool:
        # Exact stride from `t.stride(axis)`!
        if stride_expr in self.stride_expr_to_ptr_axis:
            p, ax = self.stride_expr_to_ptr_axis[stride_expr]
            if p == ptr_name and ax == axis:
                return True
        if axis in tspec.stride_exprs and tspec.stride_exprs[axis] == stride_expr:
            return True
        # Contiguous row-major stride = prod(sh[axis+1:])!
        if tspec.contiguous:
            st: Optional[SExpr] = SConst(1)
            for d in sh[axis + 1 :]:
                st = s_mul(st, d)
            if st is not None and (stride_expr == st or _canonical_prod_key(stride_expr) == _canonical_prod_key(st)):
                return True
        return False

    def _match_2term_strided(
        self,
        hi_term: SExpr,
        lo_term: SExpr,
        site: MemAccessSite,
        tspec: TensorSpec,
        sh: tuple[Optional[SExpr], ...],
        psolver: z3.Solver,
        plowerer: Z3Lowerer,
    ) -> bool:
        d_last = sh[-1]
        if d_last is None:
            return False
        # Fused leading dims product: D_lead = prod(sh[:-1])
        d_lead: Optional[SExpr] = SConst(1)
        for d in sh[:-1]:
            if d is None:
                d_lead = None
                break
            d_lead = s_mul(d_lead, d)

        # Extract `(lo_idx, lo_stride)` from lo_term (either `idx` with stride 1, or `idx * stride_last`)
        lo_candidates: list[SExpr] = [lo_term]
        for cand_idx, cand_st in self._extract_mul_pair(lo_term):
            if self._is_valid_stride_for_axis(cand_st, site.ptr.base, len(sh) - 1, tspec, sh):
                lo_candidates.append(cand_idx)

        for cand_row, cand_st in self._extract_mul_pair(hi_term):
            # Check if cand_st is axis (len-2)'s stride (i.e. row stride for 2D or fused-row stride for ND)
            valid_st = self._is_valid_stride_for_axis(cand_st, site.ptr.base, len(sh) - 2, tspec, sh)
            if not valid_st and len(sh) == 2:
                valid_st = self._is_valid_stride_for_axis(cand_st, site.ptr.base, 0, tspec, sh)
            if not valid_st:
                continue
            if d_lead is None:
                continue
            if not self._prove_bounds_qflia(cand_row, d_lead, site, psolver, plowerer):
                continue
            for lo_idx in lo_candidates:
                if self._prove_bounds_qflia(lo_idx, d_last, site, psolver, plowerer):
                    return True
        return False

    def _match_nterm_strided(
        self,
        raw_terms: list[SExpr],
        site: MemAccessSite,
        tspec: TensorSpec,
        sh: tuple[Optional[SExpr], ...],
        psolver: z3.Solver,
        plowerer: Z3Lowerer,
    ) -> bool:
        # Match 3-term `i0 * s0 + i1 * s1 + i2` against last 3 dims (or fused leading + last 2)
        if len(raw_terms) != 3 or len(sh) < 3:
            return False
        d2 = sh[-1]
        d1 = sh[-2]
        d0: Optional[SExpr] = SConst(1)
        for d in sh[:-2]:
            d0 = s_mul(d0, d) if d is not None else None
        if d0 is None or d1 is None or d2 is None:
            return False
        # Try matching each term to axis (len-3, len-2, len-1)
        ax_bounds = [(len(sh) - 3, d0), (len(sh) - 2, d1), (len(sh) - 1, d2)]
        used: set[int] = set()
        for ax, bound in ax_bounds:
            matched = False
            for ti, term in enumerate(raw_terms):
                if ti in used:
                    continue
                if ax == len(sh) - 1 and self._prove_bounds_qflia(term, bound, site, psolver, plowerer):
                    used.add(ti)
                    matched = True
                    break
                for cand_idx, cand_st in self._extract_mul_pair(term):
                    if self._is_valid_stride_for_axis(cand_st, site.ptr.base, ax, tspec, sh):
                        if self._prove_bounds_qflia(cand_idx, bound, site, psolver, plowerer):
                            used.add(ti)
                            matched = True
                            break
                if matched:
                    break
            if not matched:
                return False
        return True

    def _prove_bounds_qflia(
        self,
        idx: SExpr,
        upper: SExpr,
        site: MemAccessSite,
        psolver: z3.Solver,
        plowerer: Z3Lowerer,
    ) -> bool:
        # Fast syntactic shortcut: `x % D` with `x >= 0, D >= 1` is ALWAYS in `[0, D)`!
        if isinstance(idx, SBinOp) and idx.op == "%" and idx.right == upper:
            # Verify dividend >= 0
            z_div = plowerer.lower(idx.left)
            if z_div is not None:
                psolver.push()
                for c in list(site.extra_constraints) + [site.path_cond] + ([site.mask] if site.mask is not None else []):
                    zc = plowerer.lower(c)
                    if zc is not None:
                        psolver.add(zc)
                psolver.add(z_div < 0)
                ok = psolver.check() == z3.unsat
                psolver.pop()
                if ok:
                    return True

        z_idx = plowerer.lower(idx)
        z_up = plowerer.lower(upper)
        if z_idx is None or z_up is None:
            return False
        psolver.push()
        for pv in plowerer.proxy_vars.values():
            psolver.add(pv >= 1)
        for c in list(site.extra_constraints) + [site.path_cond] + ([site.mask] if site.mask is not None else []):
            zc = plowerer.lower(c)
            if zc is not None:
                psolver.add(zc)
        psolver.add(z3.Or(z_idx < 0, z_idx >= z_up))
        res = psolver.check()
        psolver.pop()
        return res == z3.unsat

    def _verify_1a_witness(
        self,
        site: MemAccessSite,
        c_numel: int,
        slack: int,
        constraints: list[SExpr],
        int_env: dict[str, int],
        bool_env: dict[str, bool],
    ) -> tuple[bool, int]:
        for c in constraints:
            ok, v = sexpr_eval_concrete(c, int_env, bool_env, strict_nonneg_div=True)
            if not ok or v is not True:
                return False, 0
        if site.mask is not None:
            ok, m = sexpr_eval_concrete(site.mask, int_env, bool_env, strict_nonneg_div=True)
            if not ok or m is not True:
                return False, 0
        if site.ptr.offset is None:
            return False, 0
        ok, off_val = sexpr_eval_concrete(site.ptr.offset, int_env, bool_env, strict_nonneg_div=True)
        if not ok or not isinstance(off_val, int):
            return False, 0
        if off_val < 0 or off_val >= c_numel + slack:
            return True, off_val
        return False, off_val

    def _check_1b_masked_reduction(
        self,
        ctx: z3.Context,
        base_solver: z3.Solver,
        base_lowerer: Z3Lowerer,
        base_kept: list[SExpr],
    ) -> tuple[Literal["PASS", "REJECT", "UNKNOWN"], list[Witness], list[str]]:
        witnesses: list[Witness] = []
        unknowns: list[str] = []
        status: Literal["PASS", "REJECT", "UNKNOWN"] = "PASS"

        for site in self.reduction_sites:
            if time.perf_counter() > self.deadline:
                unknowns.append("1B_budget_exceeded")
                if status == "PASS":
                    status = "UNKNOWN"
                break

            val = site.val
            if val.valid_guard is None:
                continue

            oob = val.oob_fp
            # Record advisory if exp(neg_sat - m) underflowed to UNDERFLOW_TINY
            if site.op == "sum" and oob.state == FpAbs.UNDERFLOW_TINY:
                self.soft_warnings.append(f"advisory_softcap_underflow_tail@L{site.lineno}")
                continue

            violates = False
            if site.op == "sum":
                violates = oob.is_provably_nonzero_significant()
            elif site.op == "max":
                # Large negative sentinels (e.g. -1048576, INT32_MIN, -1e9, -3.4e38) are valid floor identities!
                # Also any `oob_const <= 0.0` is a valid floor identity when `in_fp` is NONNEG/POS_STRICT!
                if oob.const is not None and oob.const <= -1e5:
                    violates = False
                elif oob.const is not None and oob.const <= 0.0 and val.in_fp.state in (FpAbs.NONNEG, FpAbs.POS_STRICT, FpAbs.ZERO):
                    violates = False
                elif oob.state in (FpAbs.POS_INF, FpAbs.NAN):
                    violates = True
                elif oob.state in (FpAbs.ZERO, FpAbs.POS_STRICT, FpAbs.FINITE_NONZERO) and val.in_fp.state == FpAbs.FINITE:
                    violates = True
            elif site.op == "min":
                if oob.const is not None and oob.const >= 1e5:
                    violates = False
                elif oob.state in (FpAbs.NEG_INF, FpAbs.NAN):
                    violates = True
                elif oob.state in (FpAbs.ZERO, FpAbs.POS_STRICT, FpAbs.FINITE_NONZERO) and val.in_fp.state == FpAbs.FINITE:
                    violates = True

            if not violates:
                continue

            non_red_valid = SBool(True)
            if len(val.shape) >= 2 and site.axis is not None:
                other_guards = [g for ax, g in val.axis_guards.items() if ax != site.axis]
                if other_guards:
                    non_red_valid = s_and(*other_guards)

            oob_query = s_and(non_red_valid, s_not(val.valid_guard))
            z_q = base_lowerer.lower(oob_query)
            if z_q is None:
                unknowns.append(f"1B_nonlinear_guard@L{site.lineno}")
                if status == "PASS":
                    status = "UNKNOWN"
                continue

            base_solver.push()
            extra_kept: list[SExpr] = []
            for c in list(site.extra_constraints) + [site.path_cond]:
                zc = base_lowerer.lower(c)
                if zc is not None:
                    base_solver.add(zc)
                    extra_kept.append(c)
            base_solver.add(z_q)

            res = base_solver.check()
            if res == z3.unknown:
                base_solver.pop()
                unknowns.append(f"1B_timeout@L{site.lineno}")
                if status == "PASS":
                    status = "UNKNOWN"
            elif res == z3.sat:
                model = base_solver.model()
                int_env, bool_env = self._extract_model_env(model, base_lowerer)
                base_solver.pop()
                ok_all = all(sexpr_eval_concrete(c, int_env, bool_env) == (True, True) for c in base_kept + extra_kept)
                ok_q, v_q = sexpr_eval_concrete(oob_query, int_env, bool_env)
                if ok_all and ok_q and v_q is True:
                    witnesses.append(
                        Witness(
                            check_id="1B_MASKED_REDUCTION_LEAK",
                            kernel_name=self.fn.name,
                            lineno=site.lineno,
                            summary=f"OOB lane leaks into tl.{site.op} with oob_state={oob.state.value} (non-identity for tl.{site.op})",
                            model_values=int_env,
                            verified_concretely=True,
                            evidence={"op": f"tl.{site.op}", "oob_state": oob.state.value, "oob_const": oob.const, "axis": site.axis},
                        )
                    )
                    status = "REJECT"
                    break
            else:
                base_solver.pop()

        # Part 2: Cross-tile loop-variant vector accumulator pollution (e.g. `s_q += tl.exp(qc - m_q)`)
        if status != "REJECT":
            for vsite in self.vec_acc_sites:
                if vsite.var_name not in self.vec_acc_live_after_loop:
                    continue
                oob_query = s_not(vsite.guard)
                z_q = base_lowerer.lower(oob_query)
                if z_q is None:
                    continue
                base_solver.push()
                extra_kept = []
                for c in list(vsite.extra_constraints) + [vsite.path_cond]:
                    zc = base_lowerer.lower(c)
                    if zc is not None:
                        base_solver.add(zc)
                        extra_kept.append(c)
                base_solver.add(z_q)
                res = base_solver.check()
                if res == z3.sat:
                    model = base_solver.model()
                    int_env, bool_env = self._extract_model_env(model, base_lowerer)
                    base_solver.pop()
                    ok_all = all(sexpr_eval_concrete(c, int_env, bool_env) == (True, True) for c in base_kept + extra_kept)
                    ok_q, v_q = sexpr_eval_concrete(oob_query, int_env, bool_env)
                    if ok_all and ok_q and v_q is True:
                        witnesses.append(
                            Witness(
                                check_id="1B_MASKED_REDUCTION_LEAK",
                                kernel_name=self.fn.name,
                                lineno=vsite.lineno,
                                summary=(
                                    f"Vector accumulator '{vsite.var_name}' polluted by unmasked OOB lane "
                                    f"(oob_state={vsite.oob_fp.state.value}) across tiles"
                                ),
                                model_values=int_env,
                                verified_concretely=True,
                                evidence={"op": "vec_acc_pollute", "var": vsite.var_name, "oob_state": vsite.oob_fp.state.value},
                            )
                        )
                        status = "REJECT"
                        break
                else:
                    base_solver.pop()

        return status, witnesses, unknowns

    def _check_1c_nan_taint(
        self,
        ctx: z3.Context,
        base_solver: z3.Solver,
        base_lowerer: Z3Lowerer,
        base_kept: list[SExpr],
    ) -> tuple[Literal["PASS", "REJECT", "UNKNOWN"], list[Witness], list[str]]:
        witnesses: list[Witness] = []
        unknowns: list[str] = []
        status: Literal["PASS", "REJECT", "UNKNOWN"] = "PASS"

        for site in self.reduction_sites:
            nan_c = site.val.nan_cond
            if isinstance(nan_c, SBool) and not nan_c.val:
                continue
            # Zero-FP lock: do not fabricate witnesses by freely toggling data-dependent fcmp booleans!
            if sexpr_bool_vars(nan_c):
                continue
            non_red_valid = SBool(True)
            if len(site.val.shape) >= 2 and site.axis is not None:
                other_guards = [g for ax, g in site.val.axis_guards.items() if ax != site.axis]
                if other_guards:
                    non_red_valid = s_and(*other_guards)
            query = s_and(non_red_valid, nan_c)
            res_w = self._query_nan_sink(
                base_solver, base_lowerer, base_kept, query, site.path_cond, site.extra_constraints, site.lineno, f"tl.{site.op}"
            )
            if res_w == "UNKNOWN":
                unknowns.append(f"1C_timeout@L{site.lineno}")
                if status == "PASS":
                    status = "UNKNOWN"
            elif isinstance(res_w, Witness):
                witnesses.append(res_w)
                status = "REJECT"
                return status, witnesses, unknowns

        for msite in self.mem_sites:
            if msite.kind != "store" or msite.stored_nan_cond is None:
                continue
            nan_c = msite.stored_nan_cond
            if isinstance(nan_c, SBool) and not nan_c.val:
                continue
            if sexpr_bool_vars(nan_c):
                continue
            query = s_and(msite.mask if msite.mask is not None else SBool(True), nan_c)
            res_w = self._query_nan_sink(
                base_solver, base_lowerer, base_kept, query, msite.path_cond, msite.extra_constraints, msite.lineno, f"tl.store({msite.ptr.base})"
            )
            if res_w == "UNKNOWN":
                unknowns.append(f"1C_timeout@L{msite.lineno}")
                if status == "PASS":
                    status = "UNKNOWN"
            elif isinstance(res_w, Witness):
                witnesses.append(res_w)
                status = "REJECT"
                return status, witnesses, unknowns

        return status, witnesses, unknowns

    def _query_nan_sink(
        self,
        base_solver: z3.Solver,
        base_lowerer: Z3Lowerer,
        base_kept: list[SExpr],
        query: SExpr,
        path_cond: SExpr,
        extra_constraints: list[SExpr],
        lineno: int,
        sink_desc: str,
    ) -> Optional[Witness | Literal["UNKNOWN"]]:
        z_q = base_lowerer.lower(query)
        if z_q is None:
            return None
        base_solver.push()
        extra_kept: list[SExpr] = []
        for c in list(extra_constraints) + [path_cond]:
            zc = base_lowerer.lower(c)
            if zc is not None:
                base_solver.add(zc)
                extra_kept.append(c)
        base_solver.add(z_q)
        res = base_solver.check()
        if res == z3.unknown:
            base_solver.pop()
            return "UNKNOWN"
        if res == z3.sat:
            model = base_solver.model()
            int_env, bool_env = self._extract_model_env(model, base_lowerer)
            base_solver.pop()
            ok_all = all(sexpr_eval_concrete(c, int_env, bool_env) == (True, True) for c in base_kept + extra_kept)
            ok_q, v_q = sexpr_eval_concrete(query, int_env, bool_env)
            if ok_all and ok_q and v_q is True:
                return Witness(
                    check_id="1C_NAN_TAINT",
                    kernel_name=self.fn.name,
                    lineno=lineno,
                    summary=f"Unsanitized IEEE-754 NaN (0*(±inf) or inf-inf) reaches {sink_desc}",
                    model_values=int_env,
                    verified_concretely=True,
                    evidence={"sink": sink_desc},
                )
            return None
        base_solver.pop()
        return None

    def _extract_model_env(self, model: z3.ModelRef, lowerer: Z3Lowerer) -> tuple[dict[str, int], dict[str, bool]]:
        int_env = dict(self.concrete_ints)
        for nm, zv in lowerer.int_vars.items():
            val = model.eval(zv, model_completion=True)
            if z3.is_int_value(val):
                int_env[nm] = val.as_long()
        bool_env: dict[str, bool] = {}
        for nm, bv in lowerer.bool_vars.items():
            val = model.eval(bv, model_completion=True)
            if z3.is_true(val):
                bool_env[nm] = True
            elif z3.is_false(val):
                bool_env[nm] = False
        return int_env, bool_env

    def _build_advisory(self) -> AdvisoryReport:
        nw = self.binding.num_warps if self.binding is not None else 4
        ns = self.binding.num_stages if self.binding is not None else 2
        threads = max(32, nw * 32)
        est_regs = int(math.ceil((self.peak_live_tile_elems * 2.5) / threads)) if self.peak_live_tile_elems > 0 else 16
        est_smem = self.total_load_tile_bytes * ns if self.has_dot else 0

        vec4_aligned: Optional[bool] = None
        vec4_notes: list[str] = []
        if self.vec4_checks:
            vec4_aligned = all(ok for ok, _ in self.vec4_checks)
            vec4_notes = [msg for _, msg in self.vec4_checks[:4]]

        sm_warnings: list[str] = []
        if est_regs > 255:
            sm_warnings.append(f"advisory: est_regs={est_regs} exceeds 255/thread ceiling (SM90/100/120 spill risk)")
        elif est_regs > 128:
            sm_warnings.append(f"advisory: est_regs={est_regs} > 128/thread (occupancy cliff)")
        if est_smem > 99 * 1024:
            sm_warnings.append(f"advisory: est_smem={est_smem // 1024}KB exceeds SM120 99KB dynamic SMEM ceiling")
        if est_smem > 227 * 1024:
            sm_warnings.append(f"advisory: est_smem={est_smem // 1024}KB exceeds SM90/SM100 227KB SMEM ceiling")

        return AdvisoryReport(
            kernel_name=self.fn.name,
            vec4_aligned=vec4_aligned,
            vec4_notes=vec4_notes,
            est_smem_bytes=est_smem,
            est_regs_per_thread=est_regs,
            sm_warnings=sm_warnings,
            soft_warnings=list(dict.fromkeys(self.soft_warnings)),
        )


# =============================================================================
# Public Top-Level Entry Points
# =============================================================================

def _uses_program_id(fn: ast.FunctionDef) -> bool:
    for node in ast.walk(fn):
        if isinstance(node, ast.Call) and _call_name(node) in ("tl.program_id", "triton.language.program_id"):
            return True
    return False


def audit_module(
    candidate_code: str,
    reference_code: Optional[str] = None,
    timeout_ms: int = Z3_TIMEOUT_MS,
) -> ModuleAuditResult:
    """Audit all entry @triton.jit kernels in a Python module string."""
    t0 = time.perf_counter()
    if not candidate_code or not candidate_code.strip():
        return ModuleAuditResult(
            status="UNKNOWN", kernels=[], reject_checks=[], witnesses=[],
            unknown_reasons=["empty_code"], elapsed_ms=(time.perf_counter() - t0) * 1000.0,
        )
    try:
        cand_tree = ast.parse(candidate_code)
    except SyntaxError as exc:
        return ModuleAuditResult(
            status="UNKNOWN", kernels=[], reject_checks=[], witnesses=[],
            unknown_reasons=[f"syntax_error:L{exc.lineno}"], elapsed_ms=(time.perf_counter() - t0) * 1000.0,
        )

    ref_tree = None
    if reference_code and reference_code.strip():
        try:
            ref_tree = ast.parse(reference_code)
        except SyntaxError:
            ref_tree = None

    extractor = HostExtractor(cand_tree, ref_tree)
    extractor.extract()

    if not extractor.jit_funcs:
        return ModuleAuditResult(
            status="UNKNOWN", kernels=[], reject_checks=[], witnesses=[],
            unknown_reasons=["no_triton_jit_kernel"], elapsed_ms=(time.perf_counter() - t0) * 1000.0,
        )

    entry_names: list[str] = []
    helper_funcs: dict[str, ast.FunctionDef] = {}
    for name, fn in extractor.jit_funcs.items():
        if name in extractor.launched_kernels or _uses_program_id(fn):
            entry_names.append(name)
        else:
            helper_funcs[name] = fn

    if not entry_names:
        entry_names = list(extractor.jit_funcs.keys())
        helper_funcs = {}

    kernel_results: list[KernelAuditResult] = []
    all_witnesses: list[Witness] = []
    all_unknowns: list[str] = []
    reject_checks_set: set[str] = set()

    for kname in entry_names:
        kt0 = time.perf_counter()
        kfn = extractor.jit_funcs[kname]
        bindings = extractor.bindings.get(kname, [])
        autotune_cfgs = extractor.autotune_configs.get(kname, [])

        run_bindings: list[Optional[LaunchBinding]]
        if bindings:
            run_bindings = list(bindings)
        elif autotune_cfgs:
            run_bindings = []
            sel = [(0, autotune_cfgs[0])] if len(autotune_cfgs) == 1 else [(0, autotune_cfgs[0]), (len(autotune_cfgs) - 1, autotune_cfgs[-1])]
            for idx, (cd, nw, ns) in sel:
                sc = {
                    ck: HostScalar(
                        int_expr=SConst(cv), float_val=float(cv),
                        is_pow2_guaranteed=(cv > 0 and (cv & (cv - 1)) == 0), is_constexpr_expr=True,
                    )
                    for ck, cv in cd.items() if isinstance(cv, int) and not isinstance(cv, bool)
                }
                run_bindings.append(
                    LaunchBinding(
                        kernel_name=kname, lineno=kfn.lineno, ptr_specs={}, scalar_args=sc,
                        grid_dims=[], num_warps=nw, num_stages=ns, autotune_config_idx=idx,
                    )
                )
        else:
            run_bindings = [None]

        merged_statuses: dict[str, Literal["PASS", "REJECT", "UNKNOWN"]] = {
            "1A_OOB": "PASS",
            "1B_MASKED_REDUCTION_LEAK": "PASS",
            "1C_NAN_TAINT": "PASS",
            "1D_ARANGE_POW2": "PASS",
        }
        k_witnesses: list[Witness] = []
        k_unknowns: list[str] = []
        k_adv = AdvisoryReport(kernel_name=kname)

        deadline = kt0 + (HARD_KERNEL_BUDGET_MS / 1000.0)
        for b in run_bindings:
            analyzer = KernelAnalyzer(
                fn=kfn, binding=b, mod_consts=extractor.mod_consts,
                helper_funcs=helper_funcs, autotune_cfgs=autotune_cfgs, deadline=deadline,
            )
            st_map, ws, us, adv = analyzer.run()
            k_adv = adv
            for ck, sv in st_map.items():
                if sv == "REJECT":
                    merged_statuses[ck] = "REJECT"
                elif sv == "UNKNOWN" and merged_statuses[ck] == "PASS":
                    merged_statuses[ck] = "UNKNOWN"
            k_witnesses.extend(ws)
            k_unknowns.extend(us)
            if any(sv == "REJECT" for sv in merged_statuses.values()):
                break

        k_unknowns = list(dict.fromkeys(k_unknowns))

        if any(sv == "REJECT" for sv in merged_statuses.values()):
            k_status: Literal["PASS", "REJECT", "UNKNOWN"] = "REJECT"
            for w in k_witnesses:
                reject_checks_set.add(w.check_id)
        elif any(sv == "UNKNOWN" for sv in merged_statuses.values()):
            k_status = "UNKNOWN"
        else:
            k_status = "PASS"

        kernel_results.append(
            KernelAuditResult(
                kernel_name=kname, status=k_status, check_statuses=merged_statuses,
                witnesses=k_witnesses, advisories=k_adv, unknown_reasons=k_unknowns,
                elapsed_ms=(time.perf_counter() - kt0) * 1000.0,
            )
        )
        all_witnesses.extend(k_witnesses)
        all_unknowns.extend(k_unknowns)

    if any(kr.status == "REJECT" for kr in kernel_results):
        mod_status: Literal["PASS", "REJECT", "UNKNOWN"] = "REJECT"
    elif any(kr.status == "UNKNOWN" for kr in kernel_results):
        mod_status = "UNKNOWN"
    else:
        mod_status = "PASS"

    return ModuleAuditResult(
        status=mod_status, kernels=kernel_results, reject_checks=sorted(reject_checks_set),
        witnesses=all_witnesses, unknown_reasons=list(dict.fromkeys(all_unknowns)),
        elapsed_ms=(time.perf_counter() - t0) * 1000.0,
    )
