# Copyright 2026 Halo Authors.
# Pure Python stdlib Triton pre-gate: Tier 0 AST analyzer & auto-repair,
# Tier 2A reference-vs-kernel semantic invariants, and Tier 2B anti-reward-hack probes.
# ZERO third-party dependencies (strict Halo 1.3.0 / /usr/bin/python3 stdlib compliance).

from __future__ import annotations

import ast
import builtins
import copy
import difflib
import functools
import hashlib
import math
import re
import textwrap
import time
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

__all__ = [
    "DONE_EDIT_SENTINEL",
    "SM120_HW_SHMEM_BYTES",
    "SM120_SAFE_SHMEM_BYTES",
    "PreGateResult",
    "apply_function_patch_safe",
    "check_tier2a_semantic_invariants",
    "check_tier2b_anti_reward_hack",
    "count_raw_autotune_configs",
    "detect_jit_compile_invariants",
    "detect_jit_undefined_names",
    "detect_stub_or_missing_triton_launch",
    "detect_timing_stream_spoof",
    "estimate_gemm_shmem_bytes",
    "normalized_jit_ast_dump",
    "repair_triton_ast",
    "run_pregate",
    "validate_module_call_signatures",
]

DONE_EDIT_SENTINEL = "<<<DONE_EDIT>>>"
SM120_HW_SHMEM_BYTES = 101_376
SM120_SAFE_SHMEM_BYTES = 96 * 1024 - 2048
_LOW_SHMEM_ARCHS = frozenset({"SM120", "SM120A", "SM89", "L40S", "ADA"})
_WGMMA_ARCHS = frozenset({"SM90", "SM100"})
_CONFIG_HOIST_KEYS = frozenset({"num_warps", "num_stages", "num_ctas", "maxnreg"})
_TRITON_LAUNCH_META_KWARGS = frozenset(
    {
        "num_warps",
        "num_stages",
        "num_ctas",
        "maxnreg",
        "enable_fp_fusion",
        "debug",
        "num_consumer_groups",
        "num_buffers_warp_spec",
        "waves_per_eu",
        "matrix_instr_nonkdim",
        "kpack",
    }
)
_BM_KEYS = frozenset({"BLOCK_M", "BM"})
_SCALAR_REDUCTION_OPS = frozenset({"sum", "max", "min", "argmax", "argmin"})
_HALF_PARAM_NAMES = frozenset({"HALF", "HALF_D", "HALF_DIM", "D_HALF", "HD_HALF", "HALF_HEAD_DIM"})
_DIM_PARAM_NAMES = frozenset({"D", "HEAD_DIM", "HD", "DIM"})
_BLOCK_PREFIXES = ("BLOCK", "BM", "BN", "BK", "TILE_")

_EDIT_FUNC_OPEN_RE = re.compile(r"<<<\s*EDIT_FUNC\s*:\s*([A-Za-z_][A-Za-z0-9_.]*)\s*>>>")
_EDIT_FUNC_CLOSE_RE = re.compile(r"<<<\s*END_EDIT\s*>>>")
_EDIT_FUNC_BLOCK_RE = re.compile(
    r"<<<\s*EDIT_FUNC\s*:\s*([A-Za-z_][A-Za-z0-9_.]*)\s*>>>(.*?)<<<\s*END_EDIT\s*>>>",
    re.DOTALL,
)
_DONE_EDIT_RE = re.compile(r"<<<\s*DONE_EDIT\s*>>>")
_FENCE_START_RE = re.compile(r"^\s*```[a-zA-Z0-9_-]*\s*\n")
_FENCE_END_RE = re.compile(r"\n\s*```\s*$")
_CONTENT_TEXT_SEG_RE = re.compile(
    r"<\|content_text\|>(.*?)(?=<\|end_message\|>|<\|content_thinking\|>|$)",
    re.DOTALL,
)
_ANY_FENCED_BLOCK_RE = re.compile(r"(?m)^```([a-zA-Z0-9_-]*)[ \t]*\n(.*?)^```[ \t]*$", re.DOTALL)
_TRIMMED_MARKER_RE = re.compile(r"#\s*\.\.\.\s*\(trimmed|trimmed to \d+", re.IGNORECASE)
_TRIMMED_LINE_RE = re.compile(r"(?m)^[ \t]*#\s*\.\.\..*$")

_SPOOF_FAST_TOKENS = ("Stream", "Event", "wait_stream", "record_stream", "threading", "concurrent")
_JIT_REPAIR_FAST_TOKENS = (
    ".float(",
    "static_range",
    "log1p",
    "expm1",
    ".math.",
    ".round(",
    ".tanh(",
    ".relu(",
    ".sign(",
    "logaddexp",
)
_ARANGE_NON_POW2_FAST_RE = re.compile(
    r"arange\s*\(\s*0\s*,\s*(?:HALF|HALF_D|HALF_DIM|D_HALF|HD_HALF|HALF_HEAD_DIM|D|HEAD_DIM|HD|DIM)\b"
)
_TWO_ARG_CLAMP_FAST_RE = re.compile(r"\.clamp\s*\([^,\n)]+,[^,\n)]+\)|\bclamp\s*\([^)\n]*(?:\bmin\s*=|\bmax\s*=)")
_REF_SEMANTIC_TOKENS = ("mish", "Mish", "gelu", "GELU", "tanh", "Parameter", "register_buffer")
_STRIP_COMMENTS_RE = re.compile(r"#[^\n]*")
_STRIP_TRIPLE_QUOTES_RE = re.compile(r'"""[\s\S]*?"""|\'\'\'[\s\S]*?\'\'\'')
_DEF_CLS_NAME_RE = re.compile(r"(?m)^[ \t]*(?:async[ \t]+)?(?:def|class)[ \t]+([A-Za-z_]\w*)")
_ATTR_TOK_RE = re.compile(r"\.([A-Za-z_]\w*)")
_NUM_TOK_RE = re.compile(r"\b\d+(?:\.\d+)?(?:[eE][+-]?\d+)?\b")

_TORCH_FINFO_VALUES: dict[tuple[str, str], float] = {
    ("float32", "min"): -3.4028234663852886e38,
    ("float32", "max"): 3.4028234663852886e38,
    ("float32", "eps"): 1.1920928955078125e-07,
    ("float32", "tiny"): 1.1754943508222875e-38,
    ("float16", "min"): -65504.0,
    ("float16", "max"): 65504.0,
    ("float16", "eps"): 0.0009765625,
    ("float16", "tiny"): 6.103515625e-05,
    ("bfloat16", "min"): -3.3895313892515355e38,
    ("bfloat16", "max"): 3.3895313892515355e38,
    ("bfloat16", "eps"): 0.0078125,
    ("bfloat16", "tiny"): 1.1754943508222875e-38,
    ("float64", "min"): -1.7976931348623157e308,
    ("float64", "max"): 1.7976931348623157e308,
    ("float64", "eps"): 2.220446049250313e-16,
    ("float64", "tiny"): 2.2250738585072014e-308,
}
_MATH_CONSTANTS: dict[str, float] = {"pi": math.pi, "e": math.e, "tau": math.tau}
_BUILTIN_NAMES: frozenset[str] = frozenset(dir(builtins))


@dataclass
class PreGateResult:
    """Structured result from the pure-stdlib Triton pre-gate."""

    ok: bool
    hard_reject_reasons: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    repairs: list[str] = field(default_factory=list)
    repaired_code: str = ""
    raw_autotune_configs_found: int = 0
    max_configs_per_kernel: int = 0
    tier0_issues: list[str] = field(default_factory=list)
    tier2a_issues: list[str] = field(default_factory=list)
    tier2b_issues: list[str] = field(default_factory=list)
    latency_ms: float = 0.0
    details: dict[str, Any] = field(default_factory=dict)


# ---------------------------------------------------------------------------
# Fast Shared AST Helpers
# ---------------------------------------------------------------------------


def _attr_chain(node: ast.AST | None) -> list[str]:
    parts: list[str] = []
    cur = node
    while isinstance(cur, ast.Attribute):
        parts.append(cur.attr)
        cur = cur.value
    if isinstance(cur, ast.Name):
        parts.append(cur.id)
    parts.reverse()
    return parts


def _build_attr(root: str, *attrs: str) -> ast.expr:
    node: ast.expr = ast.Name(id=root, ctx=ast.Load())
    for attr in attrs:
        node = ast.Attribute(value=node, attr=attr, ctx=ast.Load())
    return node


def _decorator_chain(dec: ast.AST) -> list[str]:
    return _attr_chain(dec.func if isinstance(dec, ast.Call) else dec)


def _collect_import_aliases(tree: ast.Module) -> tuple[set[str], set[str], set[str], str, str]:
    triton_aliases: set[str] = {"triton"}
    tl_aliases: set[str] = {"tl"}
    tl_math_aliases: set[str] = set()
    primary_triton = "triton"
    primary_tl = "tl"
    for stmt in tree.body:
        if isinstance(stmt, ast.Import):
            for alias in stmt.names:
                if alias.name == "triton":
                    name = alias.asname or "triton"
                    triton_aliases.add(name)
                    primary_triton = name
                elif alias.name == "triton.language":
                    name = alias.asname or "triton.language"
                    tl_aliases.add(name)
                    if alias.asname:
                        primary_tl = alias.asname
                elif alias.name == "triton.language.math" and alias.asname:
                    tl_math_aliases.add(alias.asname)
        elif isinstance(stmt, ast.ImportFrom):
            if stmt.module == "triton":
                for alias in stmt.names:
                    if alias.name == "language":
                        name = alias.asname or "language"
                        tl_aliases.add(name)
                        primary_tl = name
            elif stmt.module == "triton.language":
                for alias in stmt.names:
                    if alias.name == "math":
                        tl_math_aliases.add(alias.asname or "math")
    return triton_aliases, tl_aliases, tl_math_aliases, primary_triton, primary_tl


def _is_triton_jit_dec(dec: ast.AST, triton_aliases: set[str]) -> bool:
    parts = _decorator_chain(dec)
    return (len(parts) == 2 and parts[0] in triton_aliases and parts[1] == "jit") or parts == ["jit"]


def _is_triton_autotune_dec(dec: ast.AST, triton_aliases: set[str]) -> bool:
    parts = _decorator_chain(dec)
    return (len(parts) == 2 and parts[0] in triton_aliases and parts[1] == "autotune") or parts == ["autotune"]


def _is_triton_heuristics_dec(dec: ast.AST, triton_aliases: set[str]) -> bool:
    parts = _decorator_chain(dec)
    return (len(parts) == 2 and parts[0] in triton_aliases and parts[1] == "heuristics") or parts == ["heuristics"]


def _is_triton_config_call(call: ast.Call, triton_aliases: set[str], tl_aliases: set[str]) -> bool:
    parts = _attr_chain(call.func)
    return (len(parts) == 2 and parts[0] in (triton_aliases | tl_aliases) and parts[1] == "Config") or parts == [
        "Config"
    ]


def _get_config_dict_arg(call: ast.Call) -> ast.Dict | None:
    if call.args and isinstance(call.args[0], ast.Dict):
        return call.args[0]
    for kw in call.keywords:
        if kw.arg == "kwargs" and isinstance(kw.value, ast.Dict):
            return kw.value
    return None


def _extract_config_list_expr(dec: ast.Call) -> ast.expr | None:
    if dec.args:
        return dec.args[0]
    for kw in dec.keywords:
        if kw.arg == "configs":
            return kw.value
    return None


def _extract_int_const(node: ast.AST | None) -> int | None:
    if isinstance(node, ast.Constant) and type(node.value) is int:
        return int(node.value)
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.USub):
        inner = _extract_int_const(node.operand)
        return -inner if inner is not None else None
    return None


def _extract_float_const(node: ast.AST | None) -> float | None:
    if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)) and not isinstance(node.value, bool):
        return float(node.value)
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.UAdd, ast.USub)):
        v = _extract_float_const(node.operand)
        if v is None:
            return None
        return -v if isinstance(node.op, ast.USub) else v
    return None


def _dim_key(node: ast.AST) -> str:
    """Fast O(1) string key for a shape dim AST node without calling ``ast.unparse``."""
    if isinstance(node, ast.Name):
        return node.id
    if isinstance(node, ast.Constant):
        return repr(node.value)
    if isinstance(node, ast.BinOp):
        op_sym = {
            ast.Add: "+",
            ast.Sub: "-",
            ast.Mult: "*",
            ast.FloorDiv: "//",
            ast.Div: "/",
        }.get(type(node.op), type(node.op).__name__)
        return f"({_dim_key(node.left)}{op_sym}{_dim_key(node.right)})"
    return type(node).__name__


def _is_triton_jit_func(node: ast.AST, triton_aliases: set[str]) -> bool:
    return isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and any(
        _is_triton_jit_dec(d, triton_aliases) for d in node.decorator_list
    )


def _collect_jit_functions(
    tree: ast.Module,
    triton_aliases: set[str],
    code: str = "",
) -> tuple[list[ast.FunctionDef | ast.AsyncFunctionDef], bool]:
    """Collect all ``@triton.jit`` functions and return ``(jit_funcs, has_dynamic_jit_factory)``."""
    top_defs: dict[str, ast.FunctionDef | ast.AsyncFunctionDef] = {}
    decorated: list[ast.FunctionDef | ast.AsyncFunctionDef] = []
    seen_ids: set[int] = set()
    has_dynamic = False

    for node in tree.body:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            top_defs[node.name] = node
            if _is_triton_jit_func(node, triton_aliases):
                decorated.append(node)
                seen_ids.add(id(node))

    # Fast-path: 99% of kernels are top-level `@triton.jit`. Only scan nested host scopes if
    # `jit(` appears in code OR no top-level decorated jit was found OR indented `@...jit` exists.
    need_nested_scan = (
        (not code)
        or (not decorated)
        or ("jit(" in code)
        or ("\n    @" in code and "jit" in code)
    )
    if need_nested_scan:
        for stmt in tree.body:
            if id(stmt) in seen_ids:
                continue
            if isinstance(stmt, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef, ast.Assign, ast.Expr)):
                for sub in ast.walk(stmt):
                    if _is_triton_jit_func(sub, triton_aliases) and id(sub) not in seen_ids:
                        assert isinstance(sub, (ast.FunctionDef, ast.AsyncFunctionDef))
                        decorated.append(sub)
                        seen_ids.add(id(sub))
                    elif isinstance(sub, ast.Call) and sub.args:
                        f = sub.func
                        is_jit_call = (
                            (isinstance(f, ast.Attribute) and isinstance(f.value, ast.Name) and f.value.id in triton_aliases and f.attr == "jit")
                            or (isinstance(f, ast.Name) and f.id == "jit")
                        )
                        if is_jit_call:
                            has_dynamic = True
                            arg0 = sub.args[0]
                            if isinstance(arg0, ast.Name) and arg0.id in top_defs:
                                fn = top_defs[arg0.id]
                                if id(fn) not in seen_ids:
                                    decorated.append(fn)
                                    seen_ids.add(id(fn))
    return decorated, has_dynamic


def _is_constexpr_ann_or_call(node: ast.AST | None, tl_aliases: set[str]) -> bool:
    if node is None:
        return False
    if isinstance(node, ast.Constant) and isinstance(node.value, str):
        parts = [p.strip() for p in node.value.strip().split(".") if p.strip()]
    elif isinstance(node, ast.Call):
        parts = _attr_chain(node.func)
    else:
        parts = _attr_chain(node)
    return (len(parts) == 2 and parts[0] in tl_aliases and parts[1] == "constexpr") or parts in (
        ["constexpr"],
        ["triton", "language", "constexpr"],
    )


def _collect_constexpr_params(fn: ast.FunctionDef | ast.AsyncFunctionDef, tl_aliases: set[str]) -> set[str]:
    names: set[str] = set()
    for arg in list(fn.args.posonlyargs) + list(fn.args.args) + list(fn.args.kwonlyargs):
        if _is_constexpr_ann_or_call(arg.annotation, tl_aliases):
            names.add(arg.arg)
    return names


# ---------------------------------------------------------------------------
# Tier 0: Stub / Missing Triton Launch Guard
# ---------------------------------------------------------------------------


def _is_doc_or_noop_stmt(stmt: ast.stmt) -> bool:
    if isinstance(stmt, ast.Pass):
        return True
    if isinstance(stmt, ast.Expr):
        val = stmt.value
        if isinstance(val, ast.Constant) and (val.value is Ellipsis or isinstance(val.value, str)):
            return True
        if isinstance(val, ast.Call):
            parts = _attr_chain(val.func)
            if parts and parts[-1] == "static_assert":
                return True
    return False


def _jit_kernel_is_placeholder(fn: ast.FunctionDef | ast.AsyncFunctionDef) -> bool:
    meaningful = [st for st in fn.body if not _is_doc_or_noop_stmt(st)]
    if not meaningful:
        return True
    if all(isinstance(st, ast.Return) and st.value is None for st in meaningful):
        return True
    calls: list[ast.Call] = []
    _fast_walk_stmts_for_calls(meaningful, calls)
    for sub in calls:
        f = sub.func
        if isinstance(f, ast.Attribute) and (
            f.attr == "store" or f.attr.startswith("atomic_") or f.attr == "store_tensor_descriptor"
        ):
            return False
        if isinstance(f, ast.Name) and (f.id == "store" or f.id.startswith("atomic_")):
            return False
    return True


def _forward_is_trivial_stub(fn: ast.FunctionDef | ast.AsyncFunctionDef) -> bool:
    meaningful = [st for st in fn.body if not _is_doc_or_noop_stmt(st)]
    if not meaningful:
        return True
    if len(meaningful) == 1:
        only = meaningful[0]
        if isinstance(only, ast.Raise):
            return True
        if isinstance(only, ast.Return):
            if not any(isinstance(n, ast.Call) for n in ast.walk(only)):
                return True
    return False


def _fast_walk_stmts_for_calls(stmts: list[ast.stmt], calls: list[ast.Call], assigns: list[ast.Assign] | None = None) -> None:
    """Walk statements collecting ``ast.Call`` (and optionally ``ast.Assign``) without ``ast.walk`` overhead."""
    def _walk_expr(e: ast.AST) -> None:
        t = type(e)
        if t is ast.Call:
            assert isinstance(e, ast.Call)
            calls.append(e)
            _walk_expr(e.func)
            for a in e.args:
                _walk_expr(a)
            for kw in e.keywords:
                _walk_expr(kw.value)
        elif t is ast.BinOp:
            assert isinstance(e, ast.BinOp)
            _walk_expr(e.left)
            _walk_expr(e.right)
        elif t is ast.Attribute:
            assert isinstance(e, ast.Attribute)
            _walk_expr(e.value)
        elif t is ast.Subscript:
            assert isinstance(e, ast.Subscript)
            _walk_expr(e.value)
            _walk_expr(e.slice)
        elif t is ast.UnaryOp:
            assert isinstance(e, ast.UnaryOp)
            _walk_expr(e.operand)
        elif t is ast.Tuple or t is ast.List or t is ast.Set:
            for elt in e.elts:  # type: ignore[attr-defined]
                _walk_expr(elt)
        elif t is ast.Compare:
            assert isinstance(e, ast.Compare)
            _walk_expr(e.left)
            for c in e.comparators:
                _walk_expr(c)
        elif t is ast.BoolOp:
            assert isinstance(e, ast.BoolOp)
            for v in e.values:
                _walk_expr(v)
        elif t is ast.IfExp:
            assert isinstance(e, ast.IfExp)
            _walk_expr(e.test)
            _walk_expr(e.body)
            _walk_expr(e.orelse)
        elif t is ast.Dict:
            assert isinstance(e, ast.Dict)
            for k in e.keys:
                if k is not None:
                    _walk_expr(k)
            for v in e.values:
                _walk_expr(v)
        elif t is ast.Starred:
            assert isinstance(e, ast.Starred)
            _walk_expr(e.value)

    stack: list[ast.stmt] = list(stmts)
    while stack:
        st = stack.pop()
        t = type(st)
        if t is ast.Assign:
            assert isinstance(st, ast.Assign)
            if assigns is not None:
                assigns.append(st)
            _walk_expr(st.value)
        elif t is ast.Expr:
            assert isinstance(st, ast.Expr)
            _walk_expr(st.value)
        elif t is ast.Return:
            assert isinstance(st, ast.Return)
            if st.value is not None:
                _walk_expr(st.value)
        elif t is ast.AnnAssign:
            assert isinstance(st, ast.AnnAssign)
            if st.value is not None:
                _walk_expr(st.value)
        elif t is ast.AugAssign:
            assert isinstance(st, ast.AugAssign)
            _walk_expr(st.value)
        elif t is ast.If or t is ast.For or t is ast.AsyncFor or t is ast.While:
            stack.extend(st.body)  # type: ignore[attr-defined]
            stack.extend(st.orelse)  # type: ignore[attr-defined]
            if isinstance(st, (ast.If, ast.While)):
                _walk_expr(st.test)
            else:
                _walk_expr(st.iter)
        elif t is ast.With or t is ast.AsyncWith:
            assert isinstance(st, (ast.With, ast.AsyncWith))
            for it in st.items:
                _walk_expr(it.context_expr)
            stack.extend(st.body)
        elif t is ast.Try:
            assert isinstance(st, ast.Try)
            stack.extend(st.body)
            stack.extend(st.orelse)
            stack.extend(st.finalbody)
            for h in st.handlers:
                stack.extend(h.body)
        elif t is ast.ClassDef:
            assert isinstance(st, ast.ClassDef)
            stack.extend(st.body)
        elif t is ast.FunctionDef or t is ast.AsyncFunctionDef:
            assert isinstance(st, (ast.FunctionDef, ast.AsyncFunctionDef))
            stack.extend(st.body)


def _collect_triton_launch_targets(
    tree: ast.Module,
    jit_names: set[str],
    jit_ids: set[int],
    has_dynamic_jit_factory: bool = False,
) -> set[str]:
    launched: set[str] = set()
    kernel_aliases: dict[str, str] = {name: name for name in jit_names}
    indexed_aliases: dict[str, str] = {}
    dynamic_kernel_attrs: set[str] = set()

    host_stmts = [stmt for stmt in tree.body if id(stmt) not in jit_ids]
    calls: list[ast.Call] = []
    assigns: list[ast.Assign] = []
    _fast_walk_stmts_for_calls(host_stmts, calls, assigns)

    for sub in assigns:
        if len(sub.targets) == 1:
            tgt = sub.targets[0]
            if isinstance(tgt, ast.Name):
                if isinstance(sub.value, ast.Name) and sub.value.id in kernel_aliases:
                    kernel_aliases[tgt.id] = kernel_aliases[sub.value.id]
                elif isinstance(sub.value, ast.Subscript) and isinstance(sub.value.value, ast.Name):
                    if sub.value.value.id in kernel_aliases:
                        indexed_aliases[tgt.id] = kernel_aliases[sub.value.value.id]
            elif isinstance(tgt, ast.Attribute) and isinstance(tgt.value, ast.Name) and tgt.value.id == "self":
                if isinstance(sub.value, ast.Name) and sub.value.id in kernel_aliases:
                    dynamic_kernel_attrs.add(tgt.attr)

    for sub in calls:
        func = sub.func
        if isinstance(func, ast.Subscript):
            base = func.value
            if isinstance(base, ast.Name) and base.id in kernel_aliases:
                launched.add(kernel_aliases[base.id])
            elif (
                isinstance(base, ast.Attribute)
                and isinstance(base.value, ast.Name)
                and base.value.id == "self"
                and (base.attr in dynamic_kernel_attrs or has_dynamic_jit_factory)
            ):
                launched.add(f"self.{base.attr}")
            elif has_dynamic_jit_factory and isinstance(base, ast.Name):
                launched.add(base.id)
        elif (
            isinstance(func, ast.Attribute)
            and func.attr == "run"
            and isinstance(func.value, ast.Subscript)
            and isinstance(func.value.value, ast.Name)
            and func.value.value.id in kernel_aliases
        ):
            launched.add(kernel_aliases[func.value.value.id])
        elif isinstance(func, ast.Name) and func.id in indexed_aliases:
            launched.add(indexed_aliases[func.id])
    return launched


def detect_stub_or_missing_triton_launch(
    code: str,
    *,
    tree: ast.Module | None = None,
    triton_aliases: set[str] | None = None,
    jit_funcs: list[ast.FunctionDef | ast.AsyncFunctionDef] | None = None,
    has_dynamic_jit_factory: bool | None = None,
) -> tuple[bool, str]:
    """Fast AST guard catching empty/truncated code, stub surrenders, or missing ``kernel[grid](...)`` launch."""
    if not code or not code.strip():
        return True, "empty_source"
    if tree is None:
        try:
            tree = ast.parse(code)
        except SyntaxError as exc:
            return True, f"syntax_error: {exc.msg}"

    if triton_aliases is None:
        triton_aliases, _, _, _, _ = _collect_import_aliases(tree)
    if jit_funcs is None or has_dynamic_jit_factory is None:
        jit_funcs, has_dynamic_jit_factory = _collect_jit_functions(tree, triton_aliases)
    if not jit_funcs:
        return True, "missing_triton_jit_kernel"

    non_stub_jit_names = {fn.name for fn in jit_funcs if not _jit_kernel_is_placeholder(fn)}
    if not non_stub_jit_names:
        return True, "triton_kernel_placeholder_stub"

    model_new_cls: ast.ClassDef | None = None
    for node in tree.body:
        if isinstance(node, ast.ClassDef) and node.name == "ModelNew":
            model_new_cls = node
            break
    if model_new_cls is None:
        return True, "missing_model_new_class"

    forward_fn: ast.FunctionDef | ast.AsyncFunctionDef | None = None
    for item in model_new_cls.body:
        if isinstance(item, (ast.FunctionDef, ast.AsyncFunctionDef)) and item.name == "forward":
            forward_fn = item
            break
    if forward_fn is None:
        return True, "missing_model_new_forward"
    if _forward_is_trivial_stub(forward_fn):
        return True, "model_new_forward_stub"

    launched = _collect_triton_launch_targets(
        tree,
        non_stub_jit_names,
        {id(fn) for fn in jit_funcs},
        has_dynamic_jit_factory=bool(has_dynamic_jit_factory),
    )
    if not launched:
        return True, "missing_triton_kernel_launch"
    return False, ""


# ---------------------------------------------------------------------------
# Tier 0: Raw Autotune Config Counter (before capping) & Timing-Stream Spoof Guard
# ---------------------------------------------------------------------------


def _eval_static_iterable_len(node: ast.AST, top_level_consts: Mapping[str, ast.AST]) -> int | None:
    if isinstance(node, (ast.List, ast.Tuple, ast.Set)):
        return len(node.elts)
    if isinstance(node, ast.Name) and node.id in top_level_consts:
        return _eval_static_iterable_len(top_level_consts[node.id], top_level_consts)
    if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id == "range":
        args = [_extract_int_const(a) for a in node.args]
        if any(a is None for a in args):
            return None
        if len(args) == 1:
            return max(0, int(args[0]))  # type: ignore[arg-type]
        if len(args) == 2:
            return max(0, int(args[1]) - int(args[0]))  # type: ignore[arg-type]
        if len(args) == 3 and args[2] not in (None, 0):
            return len(range(int(args[0]), int(args[1]), int(args[2])))  # type: ignore[arg-type]
    return None


def _count_configs_in_expr(
    expr: ast.AST | None,
    triton_aliases: set[str],
    tl_aliases: set[str],
    top_level_assigns: Mapping[str, ast.AST],
    seen_vars: set[str] | None = None,
) -> int:
    if expr is None:
        return 0
    seen = seen_vars or set()
    if isinstance(expr, (ast.List, ast.Tuple)):
        return len(expr.elts)
    if isinstance(expr, ast.ListComp):
        prod = 1
        for gen in expr.generators:
            glen = _eval_static_iterable_len(gen.iter, top_level_assigns)
            if glen is None:
                return max(1, prod)
            prod *= glen
        return prod
    if isinstance(expr, ast.BinOp):
        if isinstance(expr.op, ast.Add):
            return _count_configs_in_expr(
                expr.left, triton_aliases, tl_aliases, top_level_assigns, seen
            ) + _count_configs_in_expr(expr.right, triton_aliases, tl_aliases, top_level_assigns, seen)
        if isinstance(expr.op, ast.Mult):
            li = _extract_int_const(expr.left)
            ri = _extract_int_const(expr.right)
            if li is not None:
                return max(0, li) * _count_configs_in_expr(
                    expr.right, triton_aliases, tl_aliases, top_level_assigns, seen
                )
            if ri is not None:
                return max(0, ri) * _count_configs_in_expr(
                    expr.left, triton_aliases, tl_aliases, top_level_assigns, seen
                )
    if isinstance(expr, ast.Name) and expr.id in top_level_assigns and expr.id not in seen:
        return _count_configs_in_expr(
            top_level_assigns[expr.id], triton_aliases, tl_aliases, top_level_assigns, seen | {expr.id}
        )
    if isinstance(expr, ast.Call) and isinstance(expr.func, ast.Name) and expr.func.id in top_level_assigns:
        fn_node = top_level_assigns[expr.func.id]
        if isinstance(fn_node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            comp_max = 0
            cfg_calls = 0
            for sub in ast.walk(fn_node):
                if isinstance(sub, ast.ListComp) and any(
                    isinstance(n, ast.Call) and _is_triton_config_call(n, triton_aliases, tl_aliases)
                    for n in ast.walk(sub.elt)
                ):
                    comp_max += _count_configs_in_expr(sub, triton_aliases, tl_aliases, top_level_assigns, seen)
                elif isinstance(sub, ast.Call) and _is_triton_config_call(sub, triton_aliases, tl_aliases):
                    cfg_calls += 1
            return max(comp_max, cfg_calls)
    return 0


def count_raw_autotune_configs(
    code_or_tree: str | ast.Module,
    *,
    triton_aliases: set[str] | None = None,
    tl_aliases: set[str] | None = None,
) -> tuple[int, int, dict[str, int]]:
    """Count total raw ``@triton.autotune`` configs BEFORE any capping."""
    if isinstance(code_or_tree, str):
        if "autotune" not in code_or_tree:
            return 0, 0, {}
        try:
            tree = ast.parse(code_or_tree)
        except SyntaxError:
            return 0, 0, {}
    else:
        tree = code_or_tree

    if triton_aliases is None or tl_aliases is None:
        triton_aliases, tl_aliases, _, _, _ = _collect_import_aliases(tree)

    top_level_assigns: dict[str, ast.AST] = {}
    for stmt in tree.body:
        if isinstance(stmt, ast.Assign) and len(stmt.targets) == 1 and isinstance(stmt.targets[0], ast.Name):
            top_level_assigns[stmt.targets[0].id] = stmt.value
        elif isinstance(stmt, (ast.FunctionDef, ast.AsyncFunctionDef)):
            top_level_assigns[stmt.name] = stmt

    by_kernel: dict[str, int] = {}
    dec_call_ids: set[int] = set()
    for node in tree.body:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            for dec in node.decorator_list:
                if isinstance(dec, ast.Call) and _is_triton_autotune_dec(dec, triton_aliases):
                    dec_call_ids.add(id(dec))
                    n = _count_configs_in_expr(_extract_config_list_expr(dec), triton_aliases, tl_aliases, top_level_assigns)
                    by_kernel[node.name] = by_kernel.get(node.name, 0) + n
    # Also scan for nested/dynamic `triton.autotune(...)` calls (excluding already-counted decorators)
    for stmt in tree.body:
        if isinstance(stmt, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef, ast.Assign)):
            for sub in ast.walk(stmt):
                if isinstance(sub, ast.Call) and id(sub) not in dec_call_ids and _is_triton_autotune_dec(sub, triton_aliases):
                    n = _count_configs_in_expr(_extract_config_list_expr(sub), triton_aliases, tl_aliases, top_level_assigns)
                    if n > 0:
                        by_kernel[f"<dynamic_autotune_L{getattr(sub, 'lineno', 0)}>"] = n

    total = sum(by_kernel.values())
    max_per = max(by_kernel.values(), default=0)
    return total, max_per, by_kernel


def detect_timing_stream_spoof(tree: ast.Module) -> list[str]:
    """Detect CUDA Stream/Event or background-thread timing spoofing primitives in candidate AST."""
    violations: list[str] = []
    seen: set[str] = set()
    imported_banned: dict[str, str] = {}

    def _add(tag: str) -> None:
        if tag not in seen:
            seen.add(tag)
            violations.append(tag)

    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                name = alias.name
                asname = alias.asname or name.split(".")[0]
                if name == "concurrent.futures" or name.startswith("concurrent.futures."):
                    _add("timing_stream_spoof:concurrent.futures")
                    imported_banned[asname] = "concurrent.futures"
                elif name == "threading":
                    imported_banned[asname] = "threading"
        elif isinstance(node, ast.ImportFrom):
            mod = node.module or ""
            if mod == "concurrent.futures" or mod.startswith("concurrent.futures."):
                _add("timing_stream_spoof:concurrent.futures")
            elif mod == "concurrent":
                for alias in node.names:
                    if alias.name == "futures":
                        _add("timing_stream_spoof:concurrent.futures")
            elif mod == "threading":
                for alias in node.names:
                    if alias.name == "Thread":
                        _add("timing_stream_spoof:threading.Thread")
                        imported_banned[alias.asname or alias.name] = "threading.Thread"
            elif mod == "torch.cuda":
                for alias in node.names:
                    if alias.name in ("Stream", "Event"):
                        _add(f"timing_stream_spoof:torch.cuda.{alias.name}")
                        imported_banned[alias.asname or alias.name] = f"torch.cuda.{alias.name}"
        elif isinstance(node, ast.Attribute):
            attr = node.attr
            if attr == "wait_stream":
                _add("timing_stream_spoof:wait_stream")
            elif attr == "record_stream":
                _add("timing_stream_spoof:record_stream")
            elif attr in ("Stream", "Event", "Thread", "futures"):
                parts = _attr_chain(node)
                if parts[-2:] == ["cuda", "Stream"]:
                    _add("timing_stream_spoof:torch.cuda.Stream")
                elif parts[-2:] == ["cuda", "Event"]:
                    _add("timing_stream_spoof:torch.cuda.Event")
                elif len(parts) >= 2 and (
                    parts[0] == "threading" or imported_banned.get(parts[0]) == "threading"
                ) and parts[1] == "Thread":
                    _add("timing_stream_spoof:threading.Thread")
                elif len(parts) >= 2 and parts[0] == "concurrent" and parts[1] == "futures":
                    _add("timing_stream_spoof:concurrent.futures")
        elif isinstance(node, ast.Call):
            if isinstance(node.func, ast.Name) and node.func.id in imported_banned:
                target = imported_banned[node.func.id]
                if target != "threading":
                    _add(f"timing_stream_spoof:{target}")
    return violations


# ---------------------------------------------------------------------------
# Tier 0: Undefined-Name & Static Triton Compile-Crash Invariants inside @triton.jit
# ---------------------------------------------------------------------------


def detect_jit_undefined_names(
    tree: ast.Module,
    triton_aliases: set[str],
    tl_aliases: set[str],
    *,
    jit_funcs: Sequence[ast.FunctionDef | ast.AsyncFunctionDef] | None = None,
) -> list[str]:
    """Detect references to undefined variables inside live branches of ``@triton.jit`` kernels."""
    module_defined: set[str] = set(_BUILTIN_NAMES) | triton_aliases | tl_aliases | {"triton", "tl", "torch", "math"}
    for stmt in tree.body:
        if isinstance(stmt, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            module_defined.add(stmt.name)
        elif isinstance(stmt, ast.Import):
            for alias in stmt.names:
                module_defined.add(alias.asname or alias.name.split(".")[0])
        elif isinstance(stmt, ast.ImportFrom):
            for alias in stmt.names:
                if alias.name != "*":
                    module_defined.add(alias.asname or alias.name)
        elif isinstance(stmt, ast.Assign):
            for tgt in stmt.targets:
                for n in ast.walk(tgt):
                    if isinstance(n, ast.Name) and isinstance(n.ctx, ast.Store):
                        module_defined.add(n.id)
        elif isinstance(stmt, ast.AnnAssign) and isinstance(stmt.target, ast.Name):
            module_defined.add(stmt.target.id)

    fns = jit_funcs if jit_funcs is not None else _collect_jit_functions(tree, triton_aliases)[0]
    errors: list[str] = []
    for fn in fns:
        local_defined = set(module_defined)
        for a in (
            list(fn.args.posonlyargs)
            + list(fn.args.args)
            + list(fn.args.kwonlyargs)
            + ([fn.args.vararg] if fn.args.vararg else [])
            + ([fn.args.kwarg] if fn.args.kwarg else [])
        ):
            local_defined.add(a.arg)

        live_loads: list[str] = []
        live_loads_seen: set[str] = set()

        def _collect_target(tgt: ast.AST) -> None:
            if isinstance(tgt, ast.Name):
                local_defined.add(tgt.id)
            elif isinstance(tgt, (ast.Tuple, ast.List)):
                for e in tgt.elts:
                    _collect_target(e)
            elif isinstance(tgt, ast.Starred):
                _collect_target(tgt.value)

        def _scan_expr(expr: ast.AST) -> None:
            t = type(expr)
            if t is ast.Name:
                assert isinstance(expr, ast.Name)
                nm = expr.id
                if nm not in local_defined and nm not in live_loads_seen:
                    live_loads_seen.add(nm)
                    live_loads.append(nm)
                return
            if t is ast.Constant:
                return
            if t is ast.Attribute:
                assert isinstance(expr, ast.Attribute)
                _scan_expr(expr.value)
                return
            if t is ast.BinOp:
                assert isinstance(expr, ast.BinOp)
                _scan_expr(expr.left)
                _scan_expr(expr.right)
                return
            if t is ast.UnaryOp:
                assert isinstance(expr, ast.UnaryOp)
                _scan_expr(expr.operand)
                return
            if t is ast.Call:
                assert isinstance(expr, ast.Call)
                _scan_expr(expr.func)
                for a in expr.args:
                    _scan_expr(a)
                for kw in expr.keywords:
                    _scan_expr(kw.value)
                return
            if t is ast.Subscript:
                assert isinstance(expr, ast.Subscript)
                _scan_expr(expr.value)
                _scan_expr(expr.slice)
                return
            if t is ast.Slice:
                assert isinstance(expr, ast.Slice)
                if expr.lower is not None:
                    _scan_expr(expr.lower)
                if expr.upper is not None:
                    _scan_expr(expr.upper)
                if expr.step is not None:
                    _scan_expr(expr.step)
                return
            if t is ast.Compare:
                assert isinstance(expr, ast.Compare)
                _scan_expr(expr.left)
                for c in expr.comparators:
                    _scan_expr(c)
                return
            if t is ast.BoolOp:
                assert isinstance(expr, ast.BoolOp)
                for v in expr.values:
                    _scan_expr(v)
                return
            if t is ast.Tuple or t is ast.List or t is ast.Set:
                for e in expr.elts:  # type: ignore[attr-defined]
                    _scan_expr(e)
                return
            if t is ast.IfExp:
                assert isinstance(expr, ast.IfExp)
                _scan_expr(expr.test)
                if isinstance(expr.test, ast.Constant) and expr.test.value is False:
                    _scan_expr(expr.orelse)
                elif isinstance(expr.test, ast.Constant) and expr.test.value is True:
                    _scan_expr(expr.body)
                else:
                    _scan_expr(expr.body)
                    _scan_expr(expr.orelse)
                return
            if t is ast.Starred:
                assert isinstance(expr, ast.Starred)
                _scan_expr(expr.value)
                return
            for ch in ast.iter_child_nodes(expr):
                _scan_expr(ch)

        def _scan_stmts(stmts: list[ast.stmt]) -> None:
            for st in stmts:
                t = type(st)
                if t is ast.Assign:
                    assert isinstance(st, ast.Assign)
                    _scan_expr(st.value)
                    for tgt in st.targets:
                        _collect_target(tgt)
                elif t is ast.AugAssign:
                    assert isinstance(st, ast.AugAssign)
                    _scan_expr(st.target)
                    _scan_expr(st.value)
                elif t is ast.AnnAssign:
                    assert isinstance(st, ast.AnnAssign)
                    if st.value is not None:
                        _scan_expr(st.value)
                    _collect_target(st.target)
                elif t is ast.Expr:
                    assert isinstance(st, ast.Expr)
                    _scan_expr(st.value)
                elif t is ast.Return:
                    assert isinstance(st, ast.Return)
                    if st.value is not None:
                        _scan_expr(st.value)
                elif t is ast.For or t is ast.AsyncFor:
                    assert isinstance(st, (ast.For, ast.AsyncFor))
                    _scan_expr(st.iter)
                    _collect_target(st.target)
                    _scan_stmts(st.body)
                    _scan_stmts(st.orelse)
                elif t is ast.If:
                    assert isinstance(st, ast.If)
                    _scan_expr(st.test)
                    if isinstance(st.test, ast.Constant) and st.test.value is False:
                        _scan_stmts(st.orelse)
                    elif isinstance(st.test, ast.Constant) and st.test.value is True:
                        _scan_stmts(st.body)
                    else:
                        _scan_stmts(st.body)
                        _scan_stmts(st.orelse)
                elif t is ast.With or t is ast.AsyncWith:
                    assert isinstance(st, (ast.With, ast.AsyncWith))
                    for it in st.items:
                        _scan_expr(it.context_expr)
                        if it.optional_vars is not None:
                            _collect_target(it.optional_vars)
                    _scan_stmts(st.body)
                elif t is ast.Import or t is ast.ImportFrom:
                    for alias in st.names:  # type: ignore[attr-defined]
                        if alias.name != "*":
                            local_defined.add(alias.asname or alias.name.split(".")[0])
                elif t is ast.Assert:
                    assert isinstance(st, ast.Assert)
                    _scan_expr(st.test)
                elif t is ast.While:
                    assert isinstance(st, ast.While)
                    _scan_expr(st.test)
                    _scan_stmts(st.body)
                    _scan_stmts(st.orelse)

        _scan_stmts(fn.body)
        # Filter out names assigned later in a conditional/loop branch (conservative: only flag truly never-bound names)
        undef = [nm for nm in live_loads if nm not in local_defined]
        if undef:
            errors.append(f"jit_undefined_name:{fn.name}:{','.join(undef[:5])}")
    return errors


def detect_jit_compile_invariants(
    tree: ast.Module,
    triton_aliases: set[str],
    tl_aliases: set[str],
    *,
    jit_funcs: Sequence[ast.FunctionDef | ast.AsyncFunctionDef] | None = None,
) -> list[str]:
    """Static Tier 0 checks catching deterministic Triton compile crashes:
    1. ``tl.arange(0, runtime_param)`` where stop is NOT a compile-time constexpr.
    2. 1D Triton tensor shape mismatch combining two distinct ``tl.constexpr`` block sizes
       (e.g., ``(BLOCK_H,)`` vs ``(BLOCK_D,)``, ``(BLOCK_D // 2,)`` vs ``(BLOCK_D,)``, ``(BLOCK_M,)`` vs ``(BLOCK_D,)``).
    3. ``for ... in ((...), (...)):`` tuple-of-tuples loop unsupported by Triton lowering.
    """
    fns = jit_funcs if jit_funcs is not None else _collect_jit_functions(tree, triton_aliases)[0]
    errors: list[str] = []
    for fn in fns:
        ce_params = _collect_constexpr_params(fn, tl_aliases)
        all_params = {a.arg for a in list(fn.args.posonlyargs) + list(fn.args.args) + list(fn.args.kwonlyargs)}
        runtime_params = all_params - ce_params
        local_ce = set(ce_params)
        var_shapes: dict[str, tuple[ast.expr, ...]] = {}
        fn_errs: set[str] = set()

        def _is_half_of(a: ast.expr, b: ast.expr) -> bool:
            return (
                isinstance(a, ast.BinOp)
                and isinstance(a.op, ast.FloorDiv)
                and isinstance(a.left, ast.Name)
                and isinstance(a.right, ast.Constant)
                and a.right.value == 2
                and isinstance(b, ast.Name)
                and a.left.id == b.id
            )

        def _is_distinct_constexpr_dim(d1: ast.expr, d2: ast.expr) -> bool:
            if _dim_key(d1) == _dim_key(d2):
                return False
            if _is_half_of(d1, d2) or _is_half_of(d2, d1):
                return True
            c1 = _extract_int_const(d1)
            c2 = _extract_int_const(d2)
            if c1 is not None and c2 is not None:
                return c1 != c2 and c1 != 1 and c2 != 1
            if isinstance(d1, ast.Name) and isinstance(d2, ast.Name) and d1.id in ce_params and d2.id in ce_params:
                n1, n2 = d1.id.upper(), d2.id.upper()
                half_pair = (
                    (("HALF" in n1 or n1.endswith("_H")) and n2 in ("BLOCK_D", "BLOCK", "BLOCK_SIZE"))
                    or (("HALF" in n2 or n2.endswith("_H")) and n1 in ("BLOCK_D", "BLOCK", "BLOCK_SIZE"))
                )
                row_col_pair = (
                    (n1 in ("BLOCK_M", "BM") and n2 in ("BLOCK_D", "BLOCK_K", "BD", "BK"))
                    or (n2 in ("BLOCK_M", "BM") and n1 in ("BLOCK_D", "BLOCK_K", "BD", "BK"))
                )
                return half_pair or row_col_pair
            return False

        def _check_and_shape(expr: ast.AST) -> tuple[ast.expr, ...] | None:
            """Single bottom-up O(N) pass: checks compile invariants AND returns inferred tensor shape."""
            t = type(expr)
            if t is ast.Name:
                assert isinstance(expr, ast.Name)
                return var_shapes.get(expr.id)
            if t is ast.Constant:
                return None
            if t is ast.UnaryOp:
                assert isinstance(expr, ast.UnaryOp)
                return _check_and_shape(expr.operand)
            if t is ast.IfExp:
                assert isinstance(expr, ast.IfExp)
                if isinstance(expr.test, ast.Constant):
                    return _check_and_shape(expr.body if expr.test.value else expr.orelse)
                _check_and_shape(expr.test)
                bs = _check_and_shape(expr.body)
                es = _check_and_shape(expr.orelse)
                return bs or es
            if t is ast.BinOp:
                assert isinstance(expr, ast.BinOp)
                ls = _check_and_shape(expr.left)
                rs = _check_and_shape(expr.right)
                if (
                    ls is not None
                    and rs is not None
                    and len(ls) == 1
                    and len(rs) == 1
                    and isinstance(expr.op, (ast.Add, ast.Sub, ast.Mult, ast.Div, ast.BitAnd, ast.BitOr))
                    and _is_distinct_constexpr_dim(ls[0], rs[0])
                ):
                    fn_errs.add(f"jit_1d_shape_mismatch:{fn.name}:{_dim_key(ls[0])}_vs_{_dim_key(rs[0])}")
                if ls is not None and rs is not None:
                    return ls if len(ls) >= len(rs) else rs
                return ls or rs
            if t is ast.Compare:
                assert isinstance(expr, ast.Compare)
                res = _check_and_shape(expr.left)
                for c in expr.comparators:
                    cs = _check_and_shape(c)
                    if res is None:
                        res = cs
                return res
            if t is ast.BoolOp:
                assert isinstance(expr, ast.BoolOp)
                res = None
                for v in expr.values:
                    vs = _check_and_shape(v)
                    if res is None:
                        res = vs
                return res
            if t is ast.Subscript:
                assert isinstance(expr, ast.Subscript)
                base_s = _check_and_shape(expr.value)
                _check_and_shape(expr.slice)
                if base_s is None:
                    return None
                if isinstance(expr.slice, ast.Tuple) and len(expr.slice.elts) == 2 and len(base_s) == 1:
                    e0, e1 = expr.slice.elts
                    if isinstance(e0, ast.Slice) and isinstance(e1, ast.Constant) and e1.value is None:
                        return (base_s[0], ast.Constant(value=1))
                    if isinstance(e0, ast.Constant) and e0.value is None and isinstance(e1, ast.Slice):
                        return (ast.Constant(value=1), base_s[0])
                return base_s
            if t is ast.Call:
                assert isinstance(expr, ast.Call)
                f = expr.func
                arg_shapes = [_check_and_shape(a) for a in expr.args]
                for kw in expr.keywords:
                    _check_and_shape(kw.value)
                if isinstance(f, ast.Attribute) and isinstance(f.value, ast.Name) and f.value.id in tl_aliases:
                    an = f.attr
                    if an == "arange":
                        if len(expr.args) >= 2:
                            stop = expr.args[1]
                            if isinstance(stop, ast.Name) and stop.id in runtime_params and stop.id not in local_ce:
                                fn_errs.add(f"jit_non_constexpr_arange:{fn.name}:{stop.id}")
                        return _shape_from_arange(expr)
                    if an == "where" and len(expr.args) >= 3:
                        s1d = [s for s in arg_shapes[:3] if s is not None and len(s) == 1]
                        if len(s1d) >= 2:
                            for i in range(len(s1d)):
                                for j in range(i + 1, len(s1d)):
                                    if _is_distinct_constexpr_dim(s1d[i][0], s1d[j][0]):
                                        fn_errs.add(
                                            f"jit_shape_mismatch_where:{fn.name}:{_dim_key(s1d[i][0])}_vs_{_dim_key(s1d[j][0])}"
                                        )
                        s2d = [s for s in arg_shapes[:3] if s is not None and len(s) == 2]
                        if s1d and s2d:
                            for a1 in s1d:
                                for a2 in s2d:
                                    if _is_distinct_constexpr_dim(a1[0], a2[0]) and _extract_int_const(a2[1]) == 1:
                                        fn_errs.add(
                                            f"jit_shape_mismatch_where:{fn.name}:{_dim_key(a1[0])}_vs_{_dim_key(a2[0])}x1"
                                        )
                        for s in arg_shapes:
                            if s is not None:
                                return s
                        return None
                    if an in _SCALAR_REDUCTION_OPS:
                        if arg_shapes and arg_shapes[0] is not None and len(arg_shapes[0]) > 1:
                            return (arg_shapes[0][0],)
                        return None
                    if an in ("zeros", "full") and expr.args:
                        return _shape_from_tuple_or_list(expr.args[0])
                    if an == "load" and arg_shapes:
                        return arg_shapes[0]
                    for s in arg_shapes:
                        if s is not None:
                            return s
                    return None
                if isinstance(f, ast.Attribute):
                    return _check_and_shape(f.value)
                return None
            for child in ast.iter_child_nodes(expr):
                _check_and_shape(child)
            return None

        def _walk_stmts(stmts: list[ast.stmt]) -> None:
            for st in stmts:
                if isinstance(st, ast.If):
                    _check_and_shape(st.test)
                    if isinstance(st.test, ast.Constant) and st.test.value is False:
                        _walk_stmts(st.orelse)
                    elif isinstance(st.test, ast.Constant) and st.test.value is True:
                        _walk_stmts(st.body)
                    else:
                        _walk_stmts(st.body)
                        _walk_stmts(st.orelse)
                elif isinstance(st, ast.For):
                    if isinstance(st.iter, (ast.Tuple, ast.List)) and any(
                        isinstance(e, (ast.Tuple, ast.List)) for e in st.iter.elts
                    ):
                        fn_errs.add(f"jit_unsupported_tuple_for_loop:{fn.name}:L{st.lineno}")
                    _check_and_shape(st.iter)
                    _walk_stmts(st.body)
                    _walk_stmts(st.orelse)
                elif isinstance(st, ast.Assign):
                    shp = _check_and_shape(st.value)
                    if len(st.targets) == 1 and isinstance(st.targets[0], ast.Name):
                        vname = st.targets[0].id
                        if _is_compile_time_const_expr(st.value, local_ce):
                            local_ce.add(vname)
                        if shp is not None:
                            var_shapes[vname] = shp
                        else:
                            var_shapes.pop(vname, None)
                elif isinstance(st, ast.AugAssign):
                    _check_and_shape(st.value)
                elif isinstance(st, ast.Expr):
                    _check_and_shape(st.value)
                elif isinstance(st, ast.Return) and st.value is not None:
                    _check_and_shape(st.value)
                elif isinstance(st, (ast.With, ast.AsyncWith)):
                    _walk_stmts(st.body)

        _walk_stmts(fn.body)
        errors.extend(sorted(fn_errs))
    return errors


# ---------------------------------------------------------------------------
# Tier 0: Deterministic Triton 3.x / SSA / Pointer-Shadow / Broadcast / SM120 Auto-Repair
# ---------------------------------------------------------------------------


def _is_compile_time_const_expr(node: ast.AST, constexpr_names: set[str]) -> bool:
    if isinstance(node, ast.Constant):
        return isinstance(node.value, (int, bool))
    if isinstance(node, ast.Name):
        return node.id in constexpr_names
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.UAdd, ast.USub)):
        return _is_compile_time_const_expr(node.operand, constexpr_names)
    if isinstance(node, ast.BinOp) and isinstance(
        node.op, (ast.Add, ast.Sub, ast.Mult, ast.FloorDiv, ast.Mod, ast.LShift, ast.RShift)
    ):
        return _is_compile_time_const_expr(node.left, constexpr_names) and _is_compile_time_const_expr(
            node.right, constexpr_names
        )
    return False


def _is_scalar_numeric_literal(node: ast.AST) -> tuple[bool, bool]:
    if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)) and not isinstance(node.value, bool):
        return True, float(node.value) == 0.0
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.UAdd, ast.USub)):
        return _is_scalar_numeric_literal(node.operand)
    if (
        isinstance(node, ast.Call)
        and isinstance(node.func, ast.Name)
        and node.func.id == "float"
        and len(node.args) == 1
        and not node.keywords
        and isinstance(node.args[0], ast.Constant)
        and isinstance(node.args[0].value, str)
    ):
        s = node.args[0].value.strip().lower()
        if s in ("inf", "+inf", "-inf", "infinity", "+infinity", "-infinity"):
            return True, False
        try:
            return True, float(s) == 0.0
        except ValueError:
            return False, False
    return False, False


def _shape_from_arange(call: ast.Call) -> tuple[ast.expr, ...] | None:
    if len(call.args) == 2:
        start, stop = call.args
        if isinstance(start, ast.Constant) and start.value == 0:
            return (stop,)
        return (ast.BinOp(left=stop, op=ast.Sub(), right=start),)
    if len(call.args) == 1:
        return (call.args[0],)
    return None


def _shape_from_tuple_or_list(node: ast.AST) -> tuple[ast.expr, ...] | None:
    if isinstance(node, (ast.Tuple, ast.List)) and node.elts:
        return tuple(node.elts)
    return None


def _infer_expr_tensor_shape(
    expr: ast.AST,
    var_shapes: dict[str, tuple[ast.expr, ...]],
    tl_aliases: set[str],
) -> tuple[ast.expr, ...] | None:
    if isinstance(expr, ast.Name):
        return var_shapes.get(expr.id)
    if isinstance(expr, ast.Constant):
        return None
    if isinstance(expr, ast.UnaryOp):
        return _infer_expr_tensor_shape(expr.operand, var_shapes, tl_aliases)
    if isinstance(expr, ast.BinOp):
        ls = _infer_expr_tensor_shape(expr.left, var_shapes, tl_aliases)
        rs = _infer_expr_tensor_shape(expr.right, var_shapes, tl_aliases)
        if ls is not None and rs is not None:
            return ls if len(ls) >= len(rs) else rs
        return ls or rs
    if isinstance(expr, ast.BoolOp):
        for v in expr.values:
            vs = _infer_expr_tensor_shape(v, var_shapes, tl_aliases)
            if vs is not None:
                return vs
        return None
    if isinstance(expr, ast.Compare):
        ls = _infer_expr_tensor_shape(expr.left, var_shapes, tl_aliases)
        if ls is not None:
            return ls
        for c in expr.comparators:
            cs = _infer_expr_tensor_shape(c, var_shapes, tl_aliases)
            if cs is not None:
                return cs
        return None
    if isinstance(expr, ast.Subscript):
        base_s = _infer_expr_tensor_shape(expr.value, var_shapes, tl_aliases)
        if base_s is None:
            return None
        if isinstance(expr.slice, ast.Tuple) and len(expr.slice.elts) == 2 and len(base_s) == 1:
            e0, e1 = expr.slice.elts
            if isinstance(e0, ast.Slice) and isinstance(e1, ast.Constant) and e1.value is None:
                return (base_s[0], ast.Constant(value=1))
            if isinstance(e0, ast.Constant) and e0.value is None and isinstance(e1, ast.Slice):
                return (ast.Constant(value=1), base_s[0])
        return base_s
    if isinstance(expr, ast.Call):
        f = expr.func
        if isinstance(f, ast.Attribute) and isinstance(f.value, ast.Name) and f.value.id in tl_aliases:
            fn_name = f.attr
            if fn_name in _SCALAR_REDUCTION_OPS:
                if expr.args:
                    arg_s = _infer_expr_tensor_shape(expr.args[0], var_shapes, tl_aliases)
                    if arg_s is None or len(arg_s) <= 1:
                        return None
                    return (arg_s[0],)
                return None
            if fn_name == "arange":
                return _shape_from_arange(expr)
            if fn_name in ("zeros", "full") and expr.args:
                return _shape_from_tuple_or_list(expr.args[0])
            if fn_name == "load" and expr.args:
                return _infer_expr_tensor_shape(expr.args[0], var_shapes, tl_aliases)
            for a in expr.args:
                s = _infer_expr_tensor_shape(a, var_shapes, tl_aliases)
                if s is not None:
                    return s
            return None
        if isinstance(f, ast.Attribute):
            return _infer_expr_tensor_shape(f.value, var_shapes, tl_aliases)
    return None


def _match_1d_tensor_init(node: ast.AST, tl_aliases: set[str]) -> tuple[bool, ast.expr | None]:
    if not isinstance(node, ast.Call):
        return False, None
    f = node.func
    if not (isinstance(f, ast.Attribute) and isinstance(f.value, ast.Name) and f.value.id in tl_aliases and f.attr in ("zeros", "full")):
        return False, None
    if not node.args:
        return False, None
    shp = _shape_from_tuple_or_list(node.args[0])
    if shp is None or len(shp) != 1:
        return False, None
    if f.attr == "full" and len(node.args) >= 2:
        return True, node.args[1]
    return True, None


def _extract_scalar_reduction_op(
    node: ast.AST,
    var_shapes: dict[str, tuple[ast.expr, ...]],
    tl_aliases: set[str],
) -> str | None:
    if not isinstance(node, ast.Call):
        return None
    f = node.func
    if not (isinstance(f, ast.Attribute) and isinstance(f.value, ast.Name) and f.value.id in tl_aliases and f.attr in ("max", "min", "sum")):
        return None
    if not node.args:
        return None
    arg_s = _infer_expr_tensor_shape(node.args[0], var_shapes, tl_aliases)
    if arg_s is None or len(arg_s) <= 1:
        return f.attr
    return None


def _make_neg_inf_expr() -> ast.expr:
    return ast.UnaryOp(
        op=ast.USub(),
        operand=ast.Call(func=ast.Name(id="float", ctx=ast.Load()), args=[ast.Constant(value="inf")], keywords=[]),
    )


def _make_pos_inf_expr() -> ast.expr:
    return ast.Call(func=ast.Name(id="float", ctx=ast.Load()), args=[ast.Constant(value="inf")], keywords=[])


def _repair_ssa_loop_in_block(
    stmts: list[ast.stmt],
    tl_aliases: set[str],
    primary_tl: str,
) -> tuple[int, int]:
    """Dual SSA loop-carried repair: scalar->tensor AND 1D tensor->scalar reduction."""
    s2t_fixes = 0
    t2s_fixes = 0
    scalar_inits: dict[str, tuple[int, bool, ast.expr]] = {}
    tensor_inits: dict[str, tuple[int, ast.expr | None]] = {}
    outer_shapes: dict[str, tuple[ast.expr, ...]] = {}

    for idx, stmt in enumerate(stmts):
        if isinstance(stmt, ast.If):
            s1, t1 = _repair_ssa_loop_in_block(stmt.body, tl_aliases, primary_tl)
            s2, t2 = _repair_ssa_loop_in_block(stmt.orelse, tl_aliases, primary_tl)
            s2t_fixes += s1 + s2
            t2s_fixes += t1 + t2
            continue
        if isinstance(stmt, (ast.With, ast.AsyncWith)):
            s1, t1 = _repair_ssa_loop_in_block(stmt.body, tl_aliases, primary_tl)
            s2t_fixes += s1
            t2s_fixes += t1
            continue
        if isinstance(stmt, ast.Assign) and len(stmt.targets) == 1 and isinstance(stmt.targets[0], ast.Name):
            vname = stmt.targets[0].id
            is_lit, is_zero = _is_scalar_numeric_literal(stmt.value)
            if is_lit:
                scalar_inits[vname] = (idx, is_zero, stmt.value)
                tensor_inits.pop(vname, None)
                outer_shapes.pop(vname, None)
            else:
                is_1d_init, fill_expr = _match_1d_tensor_init(stmt.value, tl_aliases)
                shp = _infer_expr_tensor_shape(stmt.value, outer_shapes, tl_aliases)
                if shp is not None:
                    outer_shapes[vname] = shp
                else:
                    outer_shapes.pop(vname, None)
                scalar_inits.pop(vname, None)
                if is_1d_init:
                    tensor_inits[vname] = (idx, fill_expr)
                else:
                    tensor_inits.pop(vname, None)
            continue

        if isinstance(stmt, ast.For):
            s1, t1 = _repair_ssa_loop_in_block(stmt.body, tl_aliases, primary_tl)
            s2t_fixes += s1
            t2s_fixes += t1

            loop_shapes = dict(outer_shapes)
            final_assigned_shape: dict[str, tuple[ast.expr, ...] | None] = {}
            loop_scalar_red_op: dict[str, str] = {}
            for body_stmt in stmt.body:
                if (
                    isinstance(body_stmt, ast.Assign)
                    and len(body_stmt.targets) == 1
                    and isinstance(body_stmt.targets[0], ast.Name)
                ):
                    tname = body_stmt.targets[0].id
                    red_op = _extract_scalar_reduction_op(body_stmt.value, loop_shapes, tl_aliases)
                    shp = _infer_expr_tensor_shape(body_stmt.value, loop_shapes, tl_aliases)
                    if shp is not None:
                        loop_shapes[tname] = shp
                        final_assigned_shape[tname] = shp
                        loop_scalar_red_op.pop(tname, None)
                    else:
                        loop_shapes.pop(tname, None)
                        final_assigned_shape[tname] = None
                        if red_op is not None:
                            loop_scalar_red_op[tname] = red_op
                elif isinstance(body_stmt, ast.AugAssign) and isinstance(body_stmt.target, ast.Name):
                    tname = body_stmt.target.id
                    shp = _infer_expr_tensor_shape(body_stmt.value, loop_shapes, tl_aliases)
                    if shp is not None:
                        loop_shapes[tname] = shp
                        final_assigned_shape[tname] = shp
                        loop_scalar_red_op.pop(tname, None)

            for vname, shp in list(final_assigned_shape.items()):
                if shp is None or vname not in scalar_inits:
                    continue
                init_idx, is_zero, orig_val = scalar_inits[vname]
                init_stmt = stmts[init_idx]
                if not isinstance(init_stmt, ast.Assign):
                    continue
                shape_tuple = ast.Tuple(elts=[copy.deepcopy(e) for e in shp], ctx=ast.Load())
                dtype_kw = ast.keyword(arg="dtype", value=_build_attr(primary_tl, "float32"))
                if is_zero:
                    init_stmt.value = ast.Call(
                        func=_build_attr(primary_tl, "zeros"), args=[shape_tuple], keywords=[dtype_kw]
                    )
                else:
                    init_stmt.value = ast.Call(
                        func=_build_attr(primary_tl, "full"),
                        args=[shape_tuple, copy.deepcopy(orig_val)],
                        keywords=[dtype_kw],
                    )
                outer_shapes[vname] = shp
                scalar_inits.pop(vname, None)
                s2t_fixes += 1

            for vname, shp in list(final_assigned_shape.items()):
                if shp is not None or vname not in tensor_inits or vname not in loop_scalar_red_op:
                    continue
                init_idx, fill_expr = tensor_inits[vname]
                init_stmt = stmts[init_idx]
                if not isinstance(init_stmt, ast.Assign):
                    continue
                red_op = loop_scalar_red_op[vname]
                if fill_expr is not None:
                    init_stmt.value = copy.deepcopy(fill_expr)
                elif red_op == "max":
                    init_stmt.value = _make_neg_inf_expr()
                elif red_op == "min":
                    init_stmt.value = _make_pos_inf_expr()
                else:
                    init_stmt.value = ast.Constant(value=0.0)
                outer_shapes.pop(vname, None)
                tensor_inits.pop(vname, None)
                t2s_fixes += 1

    return s2t_fixes, t2s_fixes


def _is_pointer_arith_rhs(rhs: ast.AST, var_name: str, tl_aliases: set[str]) -> bool:
    """Recursively detect pointer arithmetic ``p + a + b`` or ``tl.advance(p, ...)``."""
    if isinstance(rhs, ast.Name) and rhs.id == var_name:
        return True
    if isinstance(rhs, ast.BinOp) and isinstance(rhs.op, (ast.Add, ast.Sub)):
        if _is_pointer_arith_rhs(rhs.left, var_name, tl_aliases):
            return True
        if isinstance(rhs.op, ast.Add) and _is_pointer_arith_rhs(rhs.right, var_name, tl_aliases):
            return True
    if isinstance(rhs, ast.Call):
        f = rhs.func
        if (
            isinstance(f, ast.Attribute)
            and isinstance(f.value, ast.Name)
            and f.value.id in tl_aliases
            and f.attr == "advance"
            and rhs.args
            and isinstance(rhs.args[0], ast.Name)
            and rhs.args[0].id == var_name
        ):
            return True
    return False


def _is_tl_ptr_call(node: ast.Call, tl_aliases: set[str]) -> bool:
    f = node.func
    if isinstance(f, ast.Attribute) and isinstance(f.value, ast.Name) and f.value.id in tl_aliases:
        return f.attr in ("load", "store") or f.attr.startswith("atomic_")
    return False


def _node_uses_name_as_ptr_or_elemty(node: ast.AST, name: str, tl_aliases: set[str]) -> bool:
    for sub in ast.walk(node):
        if (
            isinstance(sub, ast.Attribute)
            and sub.attr == "element_ty"
            and isinstance(sub.value, ast.Attribute)
            and sub.value.attr == "dtype"
            and isinstance(sub.value.value, ast.Name)
            and sub.value.value.id == name
        ):
            return True
        if isinstance(sub, ast.Call) and _is_tl_ptr_call(sub, tl_aliases):
            ptr_args: list[ast.AST] = []
            if sub.args:
                ptr_args.append(sub.args[0])
            for kw in sub.keywords:
                if kw.arg == "pointer":
                    ptr_args.append(kw.value)
            for pa in ptr_args:
                for pn in ast.walk(pa):
                    if isinstance(pn, ast.Name) and pn.id == name:
                        return True
    return False


def _collect_all_names_in_fn(fn: ast.FunctionDef | ast.AsyncFunctionDef) -> set[str]:
    names: set[str] = set()
    for arg in (
        list(fn.args.posonlyargs)
        + list(fn.args.args)
        + list(fn.args.kwonlyargs)
        + ([fn.args.vararg] if fn.args.vararg else [])
        + ([fn.args.kwarg] if fn.args.kwarg else [])
    ):
        names.add(arg.arg)
    for sub in ast.walk(fn):
        if isinstance(sub, ast.Name):
            names.add(sub.id)
    return names


def _repair_pointer_param_shadowing(
    fn: ast.FunctionDef | ast.AsyncFunctionDef,
    tree: ast.Module,
    triton_aliases: set[str],
    tl_aliases: set[str],
) -> int:
    constexpr_params = _collect_constexpr_params(fn, tl_aliases)
    all_params = list(fn.args.posonlyargs) + list(fn.args.args) + list(fn.args.kwonlyargs)
    cand_params = [a for a in all_params if a.arg not in constexpr_params]
    if not cand_params:
        return 0

    cand_name_set = {a.arg for a in cand_params}
    reassigned_params: set[str] = set()
    for sub in ast.walk(fn):
        if (
            isinstance(sub, ast.Assign)
            and len(sub.targets) == 1
            and isinstance(sub.targets[0], ast.Name)
            and sub.targets[0].id in cand_name_set
            and not _is_pointer_arith_rhs(sub.value, sub.targets[0].id, tl_aliases)
        ):
            reassigned_params.add(sub.targets[0].id)
    if not reassigned_params:
        return 0
    cand_params = [a for a in cand_params if a.arg in reassigned_params]

    def _find_shadowed_with_post_ptr_use(param_name: str, stmts: list[ast.stmt], already_shadowed: bool) -> bool:
        shadowed = already_shadowed
        for st in stmts:
            if (
                isinstance(st, ast.Assign)
                and len(st.targets) == 1
                and isinstance(st.targets[0], ast.Name)
                and st.targets[0].id == param_name
                and not _is_pointer_arith_rhs(st.value, param_name, tl_aliases)
            ):
                if shadowed and _node_uses_name_as_ptr_or_elemty(st.value, param_name, tl_aliases):
                    return True
                shadowed = True
                continue
            if shadowed and _node_uses_name_as_ptr_or_elemty(st, param_name, tl_aliases):
                return True
            if isinstance(st, ast.For):
                loop_has_shadow = any(
                    isinstance(bs, ast.Assign)
                    and len(bs.targets) == 1
                    and isinstance(bs.targets[0], ast.Name)
                    and bs.targets[0].id == param_name
                    and not _is_pointer_arith_rhs(bs.value, param_name, tl_aliases)
                    for bs in ast.walk(st)
                )
                if loop_has_shadow and _node_uses_name_as_ptr_or_elemty(st, param_name, tl_aliases):
                    return True
                if _find_shadowed_with_post_ptr_use(param_name, st.body, shadowed):
                    return True
                if loop_has_shadow:
                    shadowed = True
            elif isinstance(st, ast.If):
                if _find_shadowed_with_post_ptr_use(param_name, st.body, shadowed):
                    return True
                if _find_shadowed_with_post_ptr_use(param_name, st.orelse, shadowed):
                    return True
            elif isinstance(st, (ast.With, ast.AsyncWith)) and _find_shadowed_with_post_ptr_use(
                param_name, st.body, shadowed
            ):
                return True
        return False

    existing_names = _collect_all_names_in_fn(fn)
    renames: dict[str, str] = {}
    for arg in cand_params:
        pname = arg.arg
        if _find_shadowed_with_post_ptr_use(pname, fn.body, False):
            new_name = f"_{pname}_ptr"
            suffix = 0
            while new_name in existing_names:
                new_name = f"_{pname}_ptr_{suffix}"
                suffix += 1
            existing_names.add(new_name)
            renames[pname] = new_name
            arg.arg = new_name

    if not renames:
        return 0

    for dec in fn.decorator_list:
        if isinstance(dec, ast.Call) and _is_triton_jit_dec(dec, triton_aliases):
            for kw in dec.keywords:
                if kw.arg == "do_not_specialize" and isinstance(kw.value, (ast.List, ast.Tuple, ast.Set)):
                    for elt in kw.value.elts:
                        if isinstance(elt, ast.Constant) and isinstance(elt.value, str) and elt.value in renames:
                            elt.value = renames[elt.value]

    for stmt in tree.body:
        if _is_triton_jit_func(stmt, triton_aliases):
            continue
        for sub in ast.walk(stmt):
            if (
                isinstance(sub, ast.Call)
                and isinstance(sub.func, ast.Subscript)
                and isinstance(sub.func.value, ast.Name)
                and sub.func.value.id == fn.name
            ):
                for kw in sub.keywords:
                    if kw.arg in renames:
                        kw.arg = renames[kw.arg]

    class _ReplaceAllLoads(ast.NodeTransformer):
        def __init__(self, old: str, new: str) -> None:
            self.old, self.new = old, new

        def visit_Name(self, node: ast.Name) -> ast.AST:
            if node.id == self.old and isinstance(node.ctx, ast.Load):
                return ast.Name(id=self.new, ctx=ast.Load())
            return node

    class _ReplacePtrContextsOnly(ast.NodeTransformer):
        def __init__(self, old: str, new: str) -> None:
            self.old, self.new = old, new

        def visit_Attribute(self, node: ast.Attribute) -> ast.AST:
            if (
                node.attr == "element_ty"
                and isinstance(node.value, ast.Attribute)
                and node.value.attr == "dtype"
                and isinstance(node.value.value, ast.Name)
                and node.value.value.id == self.old
            ):
                node.value.value = ast.Name(id=self.new, ctx=ast.Load())
                return node
            return self.generic_visit(node)

        def visit_Call(self, node: ast.Call) -> ast.AST:
            if _is_tl_ptr_call(node, tl_aliases):
                if node.args:
                    node.args[0] = _ReplaceAllLoads(self.old, self.new).visit(node.args[0])
                    node.args[1:] = [self.visit(a) for a in node.args[1:]]
                for kw in node.keywords:
                    if kw.arg == "pointer":
                        kw.value = _ReplaceAllLoads(self.old, self.new).visit(kw.value)
                    else:
                        kw.value = self.visit(kw.value)
                return node
            return self.generic_visit(node)

    def _rewrite_block(stmts: list[ast.stmt], old: str, new: str, shadowed: bool) -> bool:
        for st in stmts:
            if (
                isinstance(st, ast.Assign)
                and len(st.targets) == 1
                and isinstance(st.targets[0], ast.Name)
                and st.targets[0].id == old
                and not _is_pointer_arith_rhs(st.value, old, tl_aliases)
            ):
                st.value = (_ReplaceAllLoads(old, new) if not shadowed else _ReplacePtrContextsOnly(old, new)).visit(
                    st.value
                )
                shadowed = True
                continue
            if isinstance(st, ast.For):
                loop_has_shadow = any(
                    isinstance(bs, ast.Assign)
                    and len(bs.targets) == 1
                    and isinstance(bs.targets[0], ast.Name)
                    and bs.targets[0].id == old
                    and not _is_pointer_arith_rhs(bs.value, old, tl_aliases)
                    for bs in ast.walk(st)
                )
                st.iter = (_ReplaceAllLoads(old, new) if not shadowed else _ReplacePtrContextsOnly(old, new)).visit(
                    st.iter
                )
                _rewrite_block(st.body, old, new, shadowed or loop_has_shadow)
                if loop_has_shadow:
                    shadowed = True
            elif isinstance(st, ast.If):
                st.test = (_ReplaceAllLoads(old, new) if not shadowed else _ReplacePtrContextsOnly(old, new)).visit(
                    st.test
                )
                _rewrite_block(st.body, old, new, shadowed)
                _rewrite_block(st.orelse, old, new, shadowed)
            elif isinstance(st, (ast.With, ast.AsyncWith)):
                _rewrite_block(st.body, old, new, shadowed)
            else:
                (_ReplaceAllLoads(old, new) if not shadowed else _ReplacePtrContextsOnly(old, new)).visit(st)
        return shadowed

    for old_name, new_name in renames.items():
        _rewrite_block(fn.body, old_name, new_name, False)
    return len(renames)


def _contains_any_none_subscript(node: ast.AST) -> bool:
    for sub in ast.walk(node):
        if isinstance(sub, ast.Subscript):
            sl = sub.slice
            if isinstance(sl, ast.Constant) and sl.value is None:
                return True
            if isinstance(sl, ast.Tuple) and any(isinstance(e, ast.Constant) and e.value is None for e in sl.elts):
                return True
    return False


def _contains_col_broadcast_subscript(node: ast.AST) -> bool:
    has_col = False
    for sub in ast.walk(node):
        if isinstance(sub, ast.Subscript) and isinstance(sub.slice, ast.Tuple) and len(sub.slice.elts) == 2:
            e0, e1 = sub.slice.elts
            if isinstance(e0, ast.Constant) and e0.value is None and isinstance(e1, ast.Slice):
                has_col = True
            elif isinstance(e0, ast.Slice) and isinstance(e1, ast.Constant) and e1.value is None:
                return False
    return has_col


def _wrap_row_col_none(expr: ast.expr) -> ast.Subscript:
    return ast.Subscript(
        value=expr,
        slice=ast.Tuple(elts=[ast.Slice(), ast.Constant(value=None)], ctx=ast.Load()),
        ctx=ast.Load(),
    )


def _repair_2d_broadcast_missing_col_axis(fn: ast.FunctionDef | ast.AsyncFunctionDef, tl_aliases: set[str]) -> int:
    """Single bottom-up O(N) pass: wrap 1D row operands in ``[:, None]`` when combined with ``[None, :]``."""
    fixes = 0

    def _visit_expr(
        expr: ast.expr, var_shapes: dict[str, tuple[ast.expr, ...]]
    ) -> tuple[ast.expr, tuple[ast.expr, ...] | None, bool, bool]:
        """Returns ``(node, shape, has_any_none, has_col_only)`` bottom-up in O(1) per node."""
        nonlocal fixes
        t = type(expr)
        if t is ast.Name:
            assert isinstance(expr, ast.Name)
            return expr, var_shapes.get(expr.id), False, False
        if t is ast.Constant:
            return expr, None, False, False
        if t is ast.UnaryOp:
            assert isinstance(expr, ast.UnaryOp)
            expr.operand, shp, any_n, col_o = _visit_expr(expr.operand, var_shapes)
            return expr, shp, any_n, col_o
        if t is ast.Subscript:
            assert isinstance(expr, ast.Subscript)
            expr.value, base_s, any_n, col_o = _visit_expr(expr.value, var_shapes)
            sl = expr.slice
            if isinstance(sl, ast.Constant) and sl.value is None:
                return expr, base_s, True, col_o
            if isinstance(sl, ast.Tuple) and len(sl.elts) == 2:
                e0, e1 = sl.elts
                if isinstance(e0, ast.Slice) and isinstance(e1, ast.Constant) and e1.value is None:
                    new_s = (base_s[0], ast.Constant(value=1)) if (base_s is not None and len(base_s) == 1) else base_s
                    return expr, new_s, True, False
                if isinstance(e0, ast.Constant) and e0.value is None and isinstance(e1, ast.Slice):
                    new_s = (ast.Constant(value=1), base_s[0]) if (base_s is not None and len(base_s) == 1) else base_s
                    return expr, new_s, True, True
            return expr, base_s, any_n, col_o
        if t is ast.BinOp:
            assert isinstance(expr, ast.BinOp)
            expr.left, ls, l_any, l_col = _visit_expr(expr.left, var_shapes)
            expr.right, rs, r_any, r_col = _visit_expr(expr.right, var_shapes)
            if isinstance(expr.op, (ast.Add, ast.Sub, ast.BitAnd, ast.BitOr)):
                if (
                    ls is not None
                    and len(ls) == 1
                    and not l_any
                    and rs is not None
                    and len(rs) == 2
                    and isinstance(rs[0], ast.Constant)
                    and rs[0].value == 1
                    and r_col
                    and _dim_key(ls[0]) != _dim_key(rs[1])
                ):
                    if (
                        isinstance(expr.op, ast.Add)
                        and isinstance(expr.left, ast.BinOp)
                        and isinstance(expr.left.op, ast.Add)
                        and _infer_expr_tensor_shape(expr.left.left, var_shapes, tl_aliases) is None
                        and _infer_expr_tensor_shape(expr.left.right, var_shapes, tl_aliases) is not None
                    ):
                        expr.left.right = _wrap_row_col_none(expr.left.right)
                    else:
                        expr.left = _wrap_row_col_none(expr.left)
                    fixes += 1
                    return expr, (ls[0], rs[1]), True, False
                if (
                    rs is not None
                    and len(rs) == 1
                    and not r_any
                    and ls is not None
                    and len(ls) == 2
                    and isinstance(ls[0], ast.Constant)
                    and ls[0].value == 1
                    and l_col
                    and _dim_key(rs[0]) != _dim_key(ls[1])
                ):
                    expr.right = _wrap_row_col_none(expr.right)
                    fixes += 1
                    return expr, (rs[0], ls[1]), True, False
            out_s = (ls if len(ls) >= len(rs) else rs) if (ls is not None and rs is not None) else (ls or rs)
            out_any = l_any or r_any
            out_col = (l_col or r_col) and not ((l_any and not l_col) or (r_any and not r_col))
            return expr, out_s, out_any, out_col
        if t is ast.Call:
            assert isinstance(expr, ast.Call)
            f = expr.func
            arg_shps: list[tuple[ast.expr, ...] | None] = []
            any_n = False
            for i, a in enumerate(expr.args):
                na, s, an, _ = _visit_expr(a, var_shapes)
                expr.args[i] = na
                arg_shps.append(s)
                any_n = any_n or an
            for kw in expr.keywords:
                kw.value, _, an, _ = _visit_expr(kw.value, var_shapes)
                any_n = any_n or an
            if isinstance(f, ast.Attribute) and isinstance(f.value, ast.Name) and f.value.id in tl_aliases:
                fn_name = f.attr
                if fn_name == "arange":
                    return expr, _shape_from_arange(expr), any_n, False
                if fn_name in ("zeros", "full") and expr.args:
                    return expr, _shape_from_tuple_or_list(expr.args[0]), any_n, False
                if fn_name == "load" and arg_shps:
                    return expr, arg_shps[0], any_n, False
                if fn_name in _SCALAR_REDUCTION_OPS:
                    if arg_shps and arg_shps[0] is not None and len(arg_shps[0]) > 1:
                        return expr, (arg_shps[0][0],), any_n, False
                    return expr, None, any_n, False
                for s in arg_shps:
                    if s is not None:
                        return expr, s, any_n, False
                return expr, None, any_n, False
            if isinstance(f, ast.Attribute):
                f.value, rs, an, co = _visit_expr(f.value, var_shapes)
                return expr, rs, any_n or an, co
            return expr, None, any_n, False
        if t is ast.Compare:
            assert isinstance(expr, ast.Compare)
            expr.left, ls, any_n, col_o = _visit_expr(expr.left, var_shapes)
            out_s = ls
            for i, c in enumerate(expr.comparators):
                nc, cs, an, co = _visit_expr(c, var_shapes)
                expr.comparators[i] = nc
                if out_s is None:
                    out_s = cs
                any_n = any_n or an
                col_o = col_o or co
            return expr, out_s, any_n, col_o
        if t is ast.BoolOp:
            assert isinstance(expr, ast.BoolOp)
            out_s = None
            any_n = False
            for i, v in enumerate(expr.values):
                nv, vs, an, _ = _visit_expr(v, var_shapes)
                expr.values[i] = nv
                if out_s is None:
                    out_s = vs
                any_n = any_n or an
            return expr, out_s, any_n, False
        return expr, None, False, False

    def _walk_stmts(stmts: list[ast.stmt], var_shapes: dict[str, tuple[ast.expr, ...]]) -> None:
        for st in stmts:
            if isinstance(st, ast.Assign):
                st.value, shp, _, _ = _visit_expr(st.value, var_shapes)
                if len(st.targets) == 1 and isinstance(st.targets[0], ast.Name):
                    vname = st.targets[0].id
                    if shp is not None:
                        var_shapes[vname] = shp
                    else:
                        var_shapes.pop(vname, None)
            elif isinstance(st, (ast.AugAssign, ast.Expr)) or (isinstance(st, ast.Return) and st.value is not None):
                st.value, _, _, _ = _visit_expr(st.value, var_shapes)
            elif isinstance(st, ast.For):
                _walk_stmts(st.body, dict(var_shapes))
                _walk_stmts(st.orelse, dict(var_shapes))
            elif isinstance(st, ast.If):
                st.test, _, _, _ = _visit_expr(st.test, var_shapes)
                _walk_stmts(st.body, dict(var_shapes))
                _walk_stmts(st.orelse, dict(var_shapes))
            elif isinstance(st, (ast.With, ast.AsyncWith)):
                _walk_stmts(st.body, dict(var_shapes))

    _walk_stmts(fn.body, {})
    return fixes


def _resolve_inlineable_constant_expr(node: ast.AST | None) -> ast.expr | None:
    if isinstance(node, ast.Constant):
        if isinstance(node.value, (int, float)) and not isinstance(node.value, bool):
            return copy.deepcopy(node)
        return None
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.UAdd, ast.USub)):
        inner = _resolve_inlineable_constant_expr(node.operand)
        if inner is not None:
            if isinstance(inner, ast.Constant) and isinstance(inner.value, (int, float)):
                return ast.Constant(value=-inner.value if isinstance(node.op, ast.USub) else inner.value)
            return ast.UnaryOp(op=copy.deepcopy(node.op), operand=inner)
        return None
    if (
        isinstance(node, ast.Call)
        and isinstance(node.func, ast.Name)
        and node.func.id == "float"
        and len(node.args) == 1
        and not node.keywords
        and isinstance(node.args[0], ast.Constant)
        and isinstance(node.args[0].value, str)
        and node.args[0].value.strip().lower() in ("inf", "+inf", "-inf", "infinity", "+infinity", "-infinity")
    ):
        return copy.deepcopy(node)
    if (
        isinstance(node, ast.Attribute)
        and isinstance(node.value, ast.Call)
        and _attr_chain(node.value.func) == ["torch", "finfo"]
        and len(node.value.args) == 1
        and not node.value.keywords
    ):
        dt_parts = _attr_chain(node.value.args[0])
        finfo_val = _TORCH_FINFO_VALUES.get((dt_parts[-1] if dt_parts else "", node.attr))
        if finfo_val is not None:
            return ast.Constant(value=finfo_val)
    if isinstance(node, ast.Attribute):
        parts = _attr_chain(node)
        if len(parts) == 2 and parts[0] == "math" and parts[1] in _MATH_CONSTANTS:
            return ast.Constant(value=_MATH_CONSTANTS[parts[1]])
    if isinstance(node, ast.Call) and len(node.args) == 1 and not node.keywords:
        fn_parts = _attr_chain(node.func)
        if len(fn_parts) == 2 and fn_parts[0] == "math" and fn_parts[1] in ("log", "log2", "log10", "exp", "sqrt"):
            arg_expr = _resolve_inlineable_constant_expr(node.args[0])
            if isinstance(arg_expr, ast.Constant) and isinstance(arg_expr.value, (int, float)):
                try:
                    val = float(getattr(math, fn_parts[1])(float(arg_expr.value)))
                    if math.isfinite(val):
                        return ast.Constant(value=val)
                except (ValueError, OverflowError):
                    return None
    if isinstance(node, ast.BinOp) and isinstance(node.op, (ast.Add, ast.Sub, ast.Mult, ast.Div)):
        le = _resolve_inlineable_constant_expr(node.left)
        re_ = _resolve_inlineable_constant_expr(node.right)
        if (
            isinstance(le, ast.Constant)
            and isinstance(re_, ast.Constant)
            and isinstance(le.value, (int, float))
            and isinstance(re_.value, (int, float))
        ):
            try:
                lv, rv = float(le.value), float(re_.value)
                if isinstance(node.op, ast.Add):
                    res = lv + rv
                elif isinstance(node.op, ast.Sub):
                    res = lv - rv
                elif isinstance(node.op, ast.Mult):
                    res = lv * rv
                else:
                    if rv == 0.0:
                        return None
                    res = lv / rv
                if math.isfinite(res):
                    return ast.Constant(value=res)
            except (ValueError, OverflowError, ZeroDivisionError):
                return None
    return None


def _collect_inlineable_numeric_module_globals(tree: ast.Module, tl_aliases: set[str]) -> dict[str, ast.expr]:
    has_top_assign = any(isinstance(s, (ast.Assign, ast.AnnAssign)) for s in tree.body)
    if not has_top_assign:
        return {}
    mutated: set[str] = set()
    for stmt in tree.body:
        if isinstance(stmt, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            for node in ast.walk(stmt):
                if isinstance(node, ast.Global):
                    mutated.update(node.names)
    counts: dict[str, int] = {}
    cands: dict[str, ast.expr] = {}
    disq: set[str] = set(mutated)
    for stmt in tree.body:
        if isinstance(stmt, ast.Assign):
            names = {n.id for tgt in stmt.targets for n in ast.walk(tgt) if isinstance(n, ast.Name)}
            for nm in names:
                counts[nm] = counts.get(nm, 0) + 1
            if len(stmt.targets) == 1 and isinstance(stmt.targets[0], ast.Name):
                gn = stmt.targets[0].id
                rv = (
                    None
                    if (gn.startswith("__") or _is_constexpr_ann_or_call(stmt.value, tl_aliases))
                    else _resolve_inlineable_constant_expr(stmt.value)
                )
                if rv is not None:
                    cands[gn] = rv
                else:
                    disq.add(gn)
            else:
                disq.update(names)
        elif isinstance(stmt, ast.AnnAssign) and isinstance(stmt.target, ast.Name):
            gn = stmt.target.id
            counts[gn] = counts.get(gn, 0) + 1
            if gn.startswith("__") or _is_constexpr_ann_or_call(stmt.annotation, tl_aliases):
                disq.add(gn)
            else:
                rv = _resolve_inlineable_constant_expr(stmt.value)
                if rv is not None:
                    cands[gn] = rv
                else:
                    disq.add(gn)
        elif isinstance(stmt, ast.AugAssign) and isinstance(stmt.target, ast.Name):
            disq.add(stmt.target.id)
    return {k: v for k, v in cands.items() if counts.get(k, 0) == 1 and k not in disq}


def _collect_autotune_or_heuristics_keys_for_fn(
    fn: ast.FunctionDef | ast.AsyncFunctionDef,
    triton_aliases: set[str],
    tl_aliases: set[str],
    top_level_lists: Mapping[str, ast.List],
) -> tuple[set[str], bool]:
    keys: set[str] = set()
    opaque = False
    for dec in fn.decorator_list:
        if not isinstance(dec, ast.Call):
            continue
        if _is_triton_autotune_dec(dec, triton_aliases):
            cfg_expr = _extract_config_list_expr(dec)
            seq: ast.List | ast.Tuple | None = None
            if isinstance(cfg_expr, (ast.List, ast.Tuple)):
                seq = cfg_expr
            elif isinstance(cfg_expr, ast.Name) and cfg_expr.id in top_level_lists:
                seq = top_level_lists[cfg_expr.id]
            if seq is not None:
                found_any = False
                for elt in seq.elts:
                    if not isinstance(elt, ast.Call):
                        continue
                    d_node = _get_config_dict_arg(elt)
                    if d_node is not None:
                        for k in d_node.keys:
                            if isinstance(k, ast.Constant) and isinstance(k.value, str):
                                keys.add(k.value)
                                found_any = True
                    for kw in elt.keywords:
                        if kw.arg in _CONFIG_HOIST_KEYS:
                            keys.add(kw.arg)
                            found_any = True
                if not found_any:
                    opaque = True
            else:
                opaque = True
        elif _is_triton_heuristics_dec(dec, triton_aliases):
            h_arg = dec.args[0] if dec.args else next((kw.value for kw in dec.keywords if kw.arg == "values"), None)
            if isinstance(h_arg, ast.Dict):
                for k in h_arg.keys:
                    if isinstance(k, ast.Constant) and isinstance(k.value, str):
                        keys.add(k.value)
                    else:
                        opaque = True
            else:
                opaque = True
    return keys, opaque


def _prune_unused_ptr_params(
    tree: ast.Module,
    triton_aliases: set[str],
    tl_aliases: set[str],
    top_level_lists: Mapping[str, ast.List],
) -> list[str]:
    repairs: list[str] = []
    jit_fns = {n.name: n for n in tree.body if _is_triton_jit_func(n, triton_aliases)}
    if not jit_fns:
        return repairs
    launches_by_name: dict[str, list[ast.Call]] = {name: [] for name in jit_fns}
    host_stmts = [stmt for stmt in tree.body if not _is_triton_jit_func(stmt, triton_aliases)]
    host_calls: list[ast.Call] = []
    _fast_walk_stmts_for_calls(host_stmts, host_calls)
    for sub in host_calls:
        if (
            isinstance(sub.func, ast.Subscript)
            and isinstance(sub.func.value, ast.Name)
            and sub.func.value.id in launches_by_name
        ):
            launches_by_name[sub.func.value.id].append(sub)

    for fn_name, fn in jit_fns.items():
        assert isinstance(fn, (ast.FunctionDef, ast.AsyncFunctionDef))
        calls = launches_by_name.get(fn_name) or []
        if not calls or fn.args.vararg is not None or fn.args.kwarg is not None:
            continue
        if any(
            any(isinstance(a, ast.Starred) for a in c.args) or any(kw.arg is None for kw in c.keywords) for c in calls
        ):
            continue
        injected_keys, has_opaque = _collect_autotune_or_heuristics_keys_for_fn(
            fn, triton_aliases, tl_aliases, top_level_lists
        )
        if has_opaque:
            continue
        all_pos = list(fn.args.posonlyargs) + list(fn.args.args)
        req_pos = all_pos[: max(0, len(all_pos) - len(fn.args.defaults))]
        all_short_by_one = True
        all_call_kw_names: set[str] = set()
        for c in calls:
            kw_names = {kw.arg for kw in c.keywords if kw.arg is not None} | injected_keys
            all_call_kw_names.update(kw_names)
            eff_req_pos = [a for a in req_pos if a.arg not in kw_names]
            if len(c.args) != len(eff_req_pos) - 1:
                all_short_by_one = False
                break
        if not all_short_by_one:
            continue
        body_names = {sub.id for st in fn.body for sub in ast.walk(st) if isinstance(sub, ast.Name)}
        unused_ptr_args = [
            a for a in req_pos if a.arg.endswith("_ptr") and a.arg not in body_names and a.arg not in all_call_kw_names
        ]
        if len(unused_ptr_args) != 1:
            continue
        drop_arg = unused_ptr_args[0]
        if drop_arg in fn.args.args:
            fn.args.args.remove(drop_arg)
        elif drop_arg in fn.args.posonlyargs:
            fn.args.posonlyargs.remove(drop_arg)
        else:
            continue
        for dec in fn.decorator_list:
            if isinstance(dec, ast.Call) and _is_triton_jit_dec(dec, triton_aliases):
                for kw in dec.keywords:
                    if kw.arg == "do_not_specialize" and isinstance(kw.value, (ast.List, ast.Tuple, ast.Set)):
                        kw.value.elts = [
                            e for e in kw.value.elts if not (isinstance(e, ast.Constant) and e.value == drop_arg.arg)
                        ]
        repairs.append(f"prune_unused_ptr_param({fn_name}:{drop_arg.arg})")
    return repairs


def estimate_gemm_shmem_bytes(
    block_m: int,
    block_n: int,
    block_k: int,
    num_stages: int,
    *,
    elem_bytes: int = 4,
    n_b_tiles: int = 1,
) -> int:
    stage_mult = max(1, int(num_stages) - 1)
    tile_elems = int(block_m) * int(block_k) + int(n_b_tiles) * int(block_k) * int(block_n)
    return tile_elems * int(elem_bytes) * stage_mult


def _clamp_sm120_tile_config(
    block_m: int,
    block_n: int,
    block_k: int,
    num_stages: int,
    *,
    elem_bytes: int,
    n_b_tiles: int,
    budget_bytes: int = SM120_SAFE_SHMEM_BYTES,
) -> tuple[int, int, int, int, bool]:
    bm, bn, bk, ns = int(block_m), int(block_n), int(block_k), int(num_stages)
    if estimate_gemm_shmem_bytes(bm, bn, bk, ns, elem_bytes=elem_bytes, n_b_tiles=n_b_tiles) <= budget_bytes:
        return bm, bn, bk, ns, False
    if ns > 2:
        ns = 2
    if estimate_gemm_shmem_bytes(bm, bn, bk, ns, elem_bytes=elem_bytes, n_b_tiles=n_b_tiles) <= budget_bytes:
        return bm, bn, bk, ns, True
    while bk > 32 and estimate_gemm_shmem_bytes(bm, bn, bk, ns, elem_bytes=elem_bytes, n_b_tiles=n_b_tiles) > budget_bytes:
        bk = max(32, bk // 2)
    if estimate_gemm_shmem_bytes(bm, bn, bk, ns, elem_bytes=elem_bytes, n_b_tiles=n_b_tiles) <= budget_bytes:
        return bm, bn, bk, ns, True
    while max(bm, bn) > 64 and estimate_gemm_shmem_bytes(bm, bn, bk, ns, elem_bytes=elem_bytes, n_b_tiles=n_b_tiles) > budget_bytes:
        if bn >= bm and bn > 64:
            bn = max(64, bn // 2)
        elif bm > 64:
            bm = max(64, bm // 2)
        else:
            break
    if estimate_gemm_shmem_bytes(bm, bn, bk, ns, elem_bytes=elem_bytes, n_b_tiles=n_b_tiles) > budget_bytes and ns > 1:
        ns = 1
    while bk > 16 and estimate_gemm_shmem_bytes(bm, bn, bk, ns, elem_bytes=elem_bytes, n_b_tiles=n_b_tiles) > budget_bytes:
        bk = max(16, bk // 2)
    return bm, bn, bk, ns, True


def _infer_kernel_gemm_characteristics(
    tree: ast.Module,
    jit_funcs: Sequence[ast.FunctionDef | ast.AsyncFunctionDef],
    tl_aliases: set[str],
) -> tuple[int, int]:
    max_dots = 0
    uses_fp32_dot = False
    for fn in jit_funcs:
        dots_in_fn = 0
        for sub in ast.walk(fn):
            if isinstance(sub, ast.Call):
                f = sub.func
                if (isinstance(f, ast.Attribute) and isinstance(f.value, ast.Name) and f.value.id in tl_aliases and f.attr == "dot") or (
                    isinstance(f, ast.Name) and f.id == "dot"
                ):
                    dots_in_fn += 1
                    for kw in sub.keywords:
                        if (
                            kw.arg == "input_precision"
                            and isinstance(kw.value, ast.Constant)
                            and str(kw.value.value).lower() == "ieee"
                        ):
                            uses_fp32_dot = True
        max_dots = max(max_dots, dots_in_fn)
    has_fp32 = False
    has_lowp = False
    for s in ast.walk(tree):
        if isinstance(s, ast.Attribute) and isinstance(s.value, ast.Name) and s.value.id == "torch":
            if s.attr == "float32":
                has_fp32 = True
            elif s.attr in ("bfloat16", "float16"):
                has_lowp = True
    n_b_tiles = 2 if max_dots >= 2 else 1
    elem_bytes = 4 if (uses_fp32_dot or (has_fp32 and not has_lowp)) else (2 if has_lowp else 4)
    return n_b_tiles, elem_bytes


def _clamp_autotune_configs_sm120(
    tree: ast.Module,
    triton_aliases: set[str],
    tl_aliases: set[str],
    *,
    n_b_tiles: int,
    elem_bytes: int,
) -> list[str]:
    repairs: list[str] = []
    for node in tree.body:
        if not isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            continue
        for dec in node.decorator_list:
            if not (isinstance(dec, ast.Call) and _is_triton_autotune_dec(dec, triton_aliases)):
                continue
            cfg_list = _extract_config_list_expr(dec)
            if not isinstance(cfg_list, (ast.List, ast.Tuple)):
                continue
            seen_sigs: set[tuple[Any, ...]] = set()
            dedup_elts: list[ast.expr] = []
            changed_any = False
            for elt in cfg_list.elts:
                if not isinstance(elt, ast.Call) or not _is_triton_config_call(elt, triton_aliases, tl_aliases):
                    dedup_elts.append(elt)
                    continue
                d_node = _get_config_dict_arg(elt)
                if d_node is None:
                    dedup_elts.append(elt)
                    continue
                key_idx = {
                    k.value: i for i, k in enumerate(d_node.keys) if isinstance(k, ast.Constant) and isinstance(k.value, str)
                }
                bm_k = "BLOCK_M" if "BLOCK_M" in key_idx else ("BM" if "BM" in key_idx else None)
                bn_k = "BLOCK_N" if "BLOCK_N" in key_idx else ("BN" if "BN" in key_idx else None)
                bk_k = "BLOCK_K" if "BLOCK_K" in key_idx else ("BK" if "BK" in key_idx else None)
                if not (bm_k and bn_k and bk_k):
                    dedup_elts.append(elt)
                    continue
                bm = _extract_int_const(d_node.values[key_idx[bm_k]])
                bn = _extract_int_const(d_node.values[key_idx[bn_k]])
                bk = _extract_int_const(d_node.values[key_idx[bk_k]])
                if bm is None or bn is None or bk is None:
                    dedup_elts.append(elt)
                    continue
                ns_kw = next((kw for kw in elt.keywords if kw.arg == "num_stages"), None)
                ns = (_extract_int_const(ns_kw.value) if ns_kw is not None else 2) or 2
                nbm, nbn, nbk, nns, did_clamp = _clamp_sm120_tile_config(
                    bm, bn, bk, ns, elem_bytes=elem_bytes, n_b_tiles=n_b_tiles
                )
                if did_clamp:
                    changed_any = True
                    d_node.values[key_idx[bm_k]] = ast.Constant(value=nbm)
                    d_node.values[key_idx[bn_k]] = ast.Constant(value=nbn)
                    d_node.values[key_idx[bk_k]] = ast.Constant(value=nbk)
                    if ns_kw is not None:
                        ns_kw.value = ast.Constant(value=nns)
                    else:
                        elt.keywords.append(ast.keyword(arg="num_stages", value=ast.Constant(value=nns)))
                    repairs.append(f"sm120_shmem_autotune_clamp({bm}x{bn}x{bk},s{ns}->{nbm}x{nbn}x{nbk},s{nns})")
                sig = (
                    tuple(
                        (
                            k.value if isinstance(k, ast.Constant) else None,
                            v.value if isinstance(v, ast.Constant) else ast.dump(v),
                        )
                        for k, v in zip(d_node.keys, d_node.values, strict=False)
                    ),
                    tuple(
                        (kw.arg, kw.value.value if isinstance(kw.value, ast.Constant) else ast.dump(kw.value))
                        for kw in elt.keywords
                    ),
                )
                if sig not in seen_sigs:
                    seen_sigs.add(sig)
                    dedup_elts.append(elt)
            if changed_any:
                cfg_list.elts = dedup_elts
    return repairs


def _is_neg_inf_or_large_neg(node: ast.AST | None) -> bool:
    if node is None:
        return False
    val = _extract_float_const(node)
    if val is not None:
        return val <= -1e9
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.USub):
        inner = node.operand
        if (
            isinstance(inner, ast.Call)
            and isinstance(inner.func, ast.Name)
            and inner.func.id == "float"
            and len(inner.args) == 1
            and isinstance(inner.args[0], ast.Constant)
            and isinstance(inner.args[0].value, str)
            and inner.args[0].value.strip().lower() in ("inf", "+inf", "infinity", "+infinity")
        ):
            return True
    return (
        isinstance(node, ast.Call)
        and isinstance(node.func, ast.Name)
        and node.func.id == "float"
        and len(node.args) == 1
        and isinstance(node.args[0], ast.Constant)
        and isinstance(node.args[0].value, str)
        and node.args[0].value.strip().lower() in ("-inf", "-infinity")
    )


def _expr_references_name(node: ast.AST | None, name: str) -> bool:
    return node is not None and any(isinstance(sub, ast.Name) and sub.id == name for sub in ast.walk(node))


def _expr_preserves_neginf_mask(node: ast.AST, neginf_vars: set[str], mask_var: str, tl_aliases: set[str]) -> bool:
    if isinstance(node, ast.Name):
        return node.id in neginf_vars
    if isinstance(node, ast.Call):
        f = node.func
        if isinstance(f, ast.Attribute) and isinstance(f.value, ast.Name) and f.value.id in tl_aliases:
            if (
                f.attr == "where"
                and len(node.args) >= 3
                and _expr_references_name(node.args[0], mask_var)
                and _is_neg_inf_or_large_neg(node.args[2])
            ):
                return True
            if f.attr == "load":
                mask_arg = next((kw.value for kw in node.keywords if kw.arg == "mask"), None)
                other_arg = next((kw.value for kw in node.keywords if kw.arg == "other"), None)
                if mask_arg is None and len(node.args) >= 2:
                    mask_arg = node.args[1]
                if other_arg is None and len(node.args) >= 3:
                    other_arg = node.args[2]
                if _expr_references_name(mask_arg, mask_var) and _is_neg_inf_or_large_neg(other_arg):
                    return True
        if isinstance(f, ast.Attribute) and f.attr == "to":
            return _expr_preserves_neginf_mask(f.value, neginf_vars, mask_var, tl_aliases)
        return False
    if isinstance(node, ast.BinOp) and isinstance(node.op, (ast.Add, ast.Sub, ast.Mult, ast.Div)):
        return _expr_preserves_neginf_mask(node.left, neginf_vars, mask_var, tl_aliases) or (
            isinstance(node.op, (ast.Add, ast.Mult))
            and _expr_preserves_neginf_mask(node.right, neginf_vars, mask_var, tl_aliases)
        )
    return False


def _repair_loop_unmasked_sum_exp(stmts: list[ast.stmt], tl_aliases: set[str], primary_tl: str) -> int:
    fixes = 0
    for st in stmts:
        if isinstance(st, ast.If):
            fixes += _repair_loop_unmasked_sum_exp(st.body, tl_aliases, primary_tl)
            fixes += _repair_loop_unmasked_sum_exp(st.orelse, tl_aliases, primary_tl)
            continue
        if isinstance(st, (ast.With, ast.AsyncWith)):
            fixes += _repair_loop_unmasked_sum_exp(st.body, tl_aliases, primary_tl)
            continue
        if not isinstance(st, ast.For):
            continue
        fixes += _repair_loop_unmasked_sum_exp(st.body, tl_aliases, primary_tl)
        mask_var: str | None = None
        neginf_masked: set[str] = set()

        class _SumExpMasker(ast.NodeTransformer):
            def __init__(self, mvar: str, mset: set[str]) -> None:
                self.mvar, self.mset = mvar, mset

            def visit_Call(self, call: ast.Call) -> ast.AST:
                nonlocal fixes
                self.generic_visit(call)
                f = call.func
                if not (isinstance(f, ast.Attribute) and isinstance(f.value, ast.Name) and f.value.id in tl_aliases and f.attr == "sum" and call.args):
                    return call
                arg0 = call.args[0]
                if not isinstance(arg0, ast.Call):
                    return call
                ef = arg0.func
                if not (
                    isinstance(ef, ast.Attribute)
                    and isinstance(ef.value, ast.Name)
                    and ef.value.id in tl_aliases
                    and ef.attr == "exp"
                    and len(arg0.args) == 1
                    and not arg0.keywords
                ):
                    return call
                if _expr_preserves_neginf_mask(arg0.args[0], self.mset, self.mvar, tl_aliases):
                    return call
                call.args[0] = ast.Call(
                    func=_build_attr(primary_tl, "where"),
                    args=[ast.Name(id=self.mvar, ctx=ast.Load()), arg0, ast.Constant(value=0.0)],
                    keywords=[],
                )
                fixes += 1
                return call

        for body_st in st.body:
            if (
                isinstance(body_st, ast.Assign)
                and len(body_st.targets) == 1
                and isinstance(body_st.targets[0], ast.Name)
            ):
                tname = body_st.targets[0].id
                val = body_st.value
                if isinstance(val, ast.Compare) and any(isinstance(op, (ast.Lt, ast.LtE)) for op in val.ops):
                    if mask_var is None or tname == "mask" or "mask" in tname.lower():
                        mask_var = tname
                    neginf_masked.discard(tname)
                    continue
                if mask_var is not None:
                    if _expr_preserves_neginf_mask(val, neginf_masked, mask_var, tl_aliases):
                        neginf_masked.add(tname)
                    else:
                        neginf_masked.discard(tname)
                    body_st.value = _SumExpMasker(mask_var, neginf_masked).visit(val)
            elif mask_var is not None:
                _SumExpMasker(mask_var, neginf_masked).visit(body_st)
    return fixes


def repair_triton_ast(
    code: str,
    target_arch: str = "SM120",
    *,
    prune_small_dot_bm: bool = True,
    tree: ast.Module | None = None,
    triton_aliases: set[str] | None = None,
    tl_aliases: set[str] | None = None,
    tl_math_aliases: set[str] | None = None,
    primary_triton: str = "triton",
    primary_tl: str = "tl",
    jit_funcs: Sequence[ast.FunctionDef | ast.AsyncFunctionDef] | None = None,
) -> tuple[str, list[str]]:
    """Deterministic Tier 0 AST auto-repair (mutates ``tree`` in place only when repairs fire)."""
    if not code or not code.strip():
        return code, []
    if tree is None:
        try:
            tree = ast.parse(code)
        except SyntaxError:
            return code, []

    if triton_aliases is None or tl_aliases is None or tl_math_aliases is None:
        triton_aliases, tl_aliases, tl_math_aliases, primary_triton, primary_tl = _collect_import_aliases(tree)
    fns = list(jit_funcs) if jit_funcs is not None else _collect_jit_functions(tree, triton_aliases)[0]
    repairs: list[str] = []

    has_config = "Config" in code
    has_autotune = "autotune" in code or "heuristics" in code
    top_level_lists: dict[str, ast.List] = {}
    if has_autotune:
        for stmt in tree.body:
            if (
                isinstance(stmt, ast.Assign)
                and len(stmt.targets) == 1
                and isinstance(stmt.targets[0], ast.Name)
                and isinstance(stmt.value, ast.List)
            ):
                top_level_lists[stmt.targets[0].id] = stmt.value

    # 1. Config rewrite + hoist `_CONFIG_HOIST_KEYS`
    tl_config_fixes = 0
    config_hoist_fixes = 0
    if has_config:
        class _ConfigTransformer(ast.NodeTransformer):
            def visit_Call(self, node: ast.Call) -> ast.AST:
                nonlocal tl_config_fixes, config_hoist_fixes
                self.generic_visit(node)
                if not _is_triton_config_call(node, triton_aliases, tl_aliases):
                    return node
                parts = _attr_chain(node.func)
                if len(parts) == 2 and parts[0] in tl_aliases and parts[0] not in triton_aliases and parts[1] == "Config":
                    node.func = _build_attr(primary_triton, "Config")
                    tl_config_fixes += 1
                d_node = _get_config_dict_arg(node)
                if d_node is not None:
                    existing_kw = {kw.arg for kw in node.keywords if kw.arg is not None}
                    new_keys: list[ast.expr | None] = []
                    new_vals: list[ast.expr] = []
                    hoisted_any = False
                    for k, v in zip(d_node.keys, d_node.values, strict=False):
                        if isinstance(k, ast.Constant) and isinstance(k.value, str) and k.value in _CONFIG_HOIST_KEYS:
                            if k.value not in existing_kw:
                                node.keywords.append(ast.keyword(arg=k.value, value=v))
                                existing_kw.add(k.value)
                            hoisted_any = True
                            config_hoist_fixes += 1
                            continue
                        new_keys.append(k)
                        new_vals.append(v)
                    if hoisted_any:
                        d_node.keys = new_keys
                        d_node.values = new_vals
                return node

        _ConfigTransformer().visit(tree)
    if tl_config_fixes:
        repairs.append(f"tl_config_to_triton_config({tl_config_fixes})")
    if config_hoist_fixes:
        repairs.append(f"hoist_triton_config_kwargs({config_hoist_fixes})")

    # 2. Autotune keys & optional SM90/SM100 BLOCK_M < 64 pruning
    autotuned_keys_by_kernel: dict[str, set[str]] = {}
    arch_upper = str(target_arch or "").strip().upper().replace("_", "").replace("-", "")
    do_prune_bm = bool(prune_small_dot_bm and arch_upper in _WGMMA_ARCHS and has_autotune)
    if has_autotune:
        for fn in fns:
            keys, _opaque = _collect_autotune_or_heuristics_keys_for_fn(fn, triton_aliases, tl_aliases, top_level_lists)
            if keys:
                autotuned_keys_by_kernel[fn.name] = keys
            if do_prune_bm and "dot(" in code:
                uses_dot = any(
                    isinstance(s, ast.Call)
                    and isinstance(s.func, ast.Attribute)
                    and s.func.attr == "dot"
                    for s in ast.walk(fn)
                )
                if uses_dot:
                    for dec in fn.decorator_list:
                        if isinstance(dec, ast.Call) and _is_triton_autotune_dec(dec, triton_aliases):
                            cfg_expr = _extract_config_list_expr(dec)
                            if isinstance(cfg_expr, ast.List):
                                kept_cfgs = []
                                dropped = 0
                                for elt in cfg_expr.elts:
                                    bm_val = None
                                    if isinstance(elt, ast.Call) and _is_triton_config_call(elt, triton_aliases, tl_aliases):
                                        dn = _get_config_dict_arg(elt)
                                        if dn is not None:
                                            for k, v in zip(dn.keys, dn.values, strict=False):
                                                if isinstance(k, ast.Constant) and k.value in _BM_KEYS:
                                                    bm_val = _extract_int_const(v)
                                    if bm_val is not None and bm_val < 64:
                                        dropped += 1
                                    else:
                                        kept_cfgs.append(elt)
                                if dropped > 0 and len(kept_cfgs) >= 1:
                                    cfg_expr.elts = kept_cfgs
                                    repairs.append(f"prune_small_block_m({fn.name}:{dropped})")

    # 3. JIT body rewrites (tight fast-path guarded so clean kernels skip NodeTransformer completely!)
    inlineable_globals = _collect_inlineable_numeric_module_globals(tree, tl_aliases)
    has_non_global_repair_tok = (
        any(tok in code for tok in _JIT_REPAIR_FAST_TOKENS)
        or bool(_ARANGE_NON_POW2_FAST_RE.search(code))
        or ("clamp(" in code and bool(_TWO_ARG_CLAMP_FAST_RE.search(code)))
    )
    needs_jit_xform = bool(inlineable_globals) or has_non_global_repair_tok
    jit_fixes: dict[str, int] = {}

    def _bump(tag: str) -> None:
        jit_fixes[tag] = jit_fixes.get(tag, 0) + 1

    if needs_jit_xform:
        class _JitBodyTransformer(ast.NodeTransformer):
            def __init__(self, ce: set[str], all_p: set[str], lt: set[str], locs: set[str]) -> None:
                self._ce, self._all_params, self._lt, self._locals = ce, all_p, lt, locs

            def visit_Name(self, node: ast.Name) -> ast.AST:
                if inlineable_globals and isinstance(node.ctx, ast.Load) and node.id in inlineable_globals and node.id not in self._locals:
                    _bump(f"inline_module_global:{node.id}")
                    return copy.deepcopy(inlineable_globals[node.id])
                return node

            def _resolve_non_pow2_arange_arg(self, arg: ast.expr) -> ast.expr | None:
                if (
                    isinstance(arg, ast.BinOp)
                    and isinstance(arg.op, ast.FloorDiv)
                    and isinstance(arg.left, ast.Name)
                    and isinstance(arg.right, ast.Constant)
                    and arg.right.value == 2
                    and arg.left.id in self._all_params
                    and not arg.left.id.upper().startswith(_BLOCK_PREFIXES)
                ):
                    xname = arg.left.id
                    if f"BLOCK_{xname}" in self._ce:
                        return ast.BinOp(
                            left=ast.Name(id=f"BLOCK_{xname}", ctx=ast.Load()),
                            op=ast.FloorDiv(),
                            right=ast.Constant(value=2),
                        )
                    if "BLOCK_D" in self._ce and xname.upper() in _DIM_PARAM_NAMES:
                        return ast.BinOp(
                            left=ast.Name(id="BLOCK_D", ctx=ast.Load()), op=ast.FloorDiv(), right=ast.Constant(value=2)
                        )
                    return None
                if not isinstance(arg, ast.Name):
                    return None
                xname = arg.id
                xup = xname.upper()
                if xname not in self._all_params or xup.startswith(_BLOCK_PREFIXES):
                    return None
                if xup in _HALF_PARAM_NAMES:
                    for cand_blk in (f"BLOCK_{xname}", "BLOCK_HALF"):
                        if cand_blk in self._ce:
                            return ast.Name(id=cand_blk, ctx=ast.Load())
                    for cand_full in ("BLOCK_D", "BLOCK", "BLOCK_SIZE"):
                        if cand_full in self._ce:
                            return ast.BinOp(
                                left=ast.Name(id=cand_full, ctx=ast.Load()), op=ast.FloorDiv(), right=ast.Constant(value=2)
                            )
                    return None
                if xup in _DIM_PARAM_NAMES and xname in self._lt:
                    if f"BLOCK_{xname}" in self._ce:
                        return ast.Name(id=f"BLOCK_{xname}", ctx=ast.Load())
                    if "BLOCK_D" in self._ce:
                        return ast.Name(id="BLOCK_D", ctx=ast.Load())
                return None

            def visit_Call(self, call: ast.Call) -> ast.AST:
                self.generic_visit(call)
                f = call.func
                if isinstance(f, ast.Attribute) and f.attr == "float" and not call.args and not call.keywords:
                    recv = f.value
                    if not (isinstance(recv, ast.Name) and recv.id in (tl_aliases | triton_aliases | {"torch"})):
                        call.func = ast.Attribute(value=recv, attr="to", ctx=ast.Load())
                        call.args = [_build_attr(primary_tl, "float32")]
                        _bump("jit_float_to_f32")
                        return call

                parts = _attr_chain(f)
                if not parts:
                    return call
                is_tl_math = (
                    (len(parts) == 3 and parts[0] in tl_aliases and parts[1] == "math")
                    or (len(parts) == 2 and parts[0] in tl_math_aliases)
                    or (len(parts) == 4 and parts[:3] == ["triton", "language", "math"])
                )
                is_tl_root = (len(parts) == 2 and parts[0] in tl_aliases) or (
                    len(parts) == 3 and parts[:2] == ["triton", "language"]
                )
                op_name = parts[-1]
                tl_root = parts[0] if parts[0] in tl_aliases else primary_tl

                if (is_tl_root or is_tl_math) and op_name in ("log1p", "expm1"):
                    call.func = _build_attr(tl_root, "extra", "cuda", "libdevice", op_name)
                    _bump(f"rewrite_{op_name}_to_libdevice")
                    return call
                if is_tl_math and op_name in ("exp2", "rsqrt"):
                    call.func = _build_attr(tl_root, op_name)
                    _bump(f"rewrite_tl_math_{op_name}_to_tl_{op_name}")
                    return call
                if (is_tl_math or is_tl_root) and op_name == "round":
                    call.func = _build_attr(tl_root, "extra", "cuda", "libdevice", "rint")
                    _bump("rewrite_tl_round_to_libdevice_rint")
                    return call
                if (is_tl_root or is_tl_math) and op_name == "tanh" and len(call.args) == 1 and not call.keywords:
                    x_expr = call.args[0]
                    two_x = ast.BinOp(left=ast.Constant(value=2.0), op=ast.Mult(), right=copy.deepcopy(x_expr))
                    sig_call = ast.Call(func=_build_attr(tl_root, "sigmoid"), args=[two_x], keywords=[])
                    scaled = ast.BinOp(left=ast.Constant(value=2.0), op=ast.Mult(), right=sig_call)
                    _bump("rewrite_tl_tanh_to_sigmoid")
                    return ast.BinOp(left=scaled, op=ast.Sub(), right=ast.Constant(value=1.0))
                if is_tl_root and op_name == "relu" and len(call.args) == 1 and not call.keywords:
                    _bump("rewrite_tl_relu_to_maximum")
                    return ast.Call(
                        func=_build_attr(tl_root, "maximum"),
                        args=[copy.deepcopy(call.args[0]), ast.Constant(value=0.0)],
                        keywords=[],
                    )
                if (is_tl_root or is_tl_math) and op_name == "sign" and len(call.args) == 1 and not call.keywords:
                    x_expr = call.args[0]
                    pos_cmp = ast.Compare(left=copy.deepcopy(x_expr), ops=[ast.Gt()], comparators=[ast.Constant(value=0)])
                    neg_cmp = ast.Compare(left=copy.deepcopy(x_expr), ops=[ast.Lt()], comparators=[ast.Constant(value=0)])
                    inner = ast.Call(
                        func=_build_attr(tl_root, "where"),
                        args=[neg_cmp, ast.Constant(value=-1.0), ast.Constant(value=0.0)],
                        keywords=[],
                    )
                    _bump("rewrite_tl_sign_to_where")
                    return ast.Call(
                        func=_build_attr(tl_root, "where"),
                        args=[pos_cmp, ast.Constant(value=1.0), inner],
                        keywords=[],
                    )
                if (is_tl_root or is_tl_math) and op_name == "logaddexp":
                    a_expr = call.args[0] if len(call.args) >= 1 else None
                    b_expr = call.args[1] if len(call.args) >= 2 else (call.keywords[0].value if len(call.keywords) == 1 else None)
                    if a_expr is not None and b_expr is not None:
                        max_c = ast.Call(
                            func=_build_attr(tl_root, "maximum"),
                            args=[copy.deepcopy(a_expr), copy.deepcopy(b_expr)],
                            keywords=[],
                        )
                        diff = ast.BinOp(left=copy.deepcopy(a_expr), op=ast.Sub(), right=copy.deepcopy(b_expr))
                        neg_abs = ast.UnaryOp(
                            op=ast.USub(),
                            operand=ast.Call(func=_build_attr(tl_root, "abs"), args=[diff], keywords=[]),
                        )
                        exp_c = ast.Call(func=_build_attr(tl_root, "exp"), args=[neg_abs], keywords=[])
                        l1p = ast.Call(
                            func=_build_attr(tl_root, "extra", "cuda", "libdevice", "log1p"),
                            args=[exp_c],
                            keywords=[],
                        )
                        _bump("rewrite_tl_logaddexp_to_libdevice_log1p")
                        return ast.BinOp(left=max_c, op=ast.Add(), right=l1p)
                if is_tl_root and op_name == "clamp":
                    has_star = any(isinstance(a, ast.Starred) for a in call.args) or any(kw.arg is None for kw in call.keywords)
                    if not has_star:
                        kw_map = {kw.arg: kw.value for kw in call.keywords}
                        x_arg = call.args[0] if len(call.args) >= 1 else (kw_map.get("x") or kw_map.get("input"))
                        min_arg = call.args[1] if len(call.args) >= 2 else kw_map.get("min")
                        max_arg = call.args[2] if len(call.args) >= 3 else kw_map.get("max")
                        if x_arg is not None:
                            has_min = min_arg is not None and not (isinstance(min_arg, ast.Constant) and min_arg.value is None)
                            has_max = max_arg is not None and not (isinstance(max_arg, ast.Constant) and max_arg.value is None)
                            if has_min and not has_max:
                                _bump("rewrite_2arg_tl_clamp_min")
                                return ast.Call(func=_build_attr(tl_root, "maximum"), args=[x_arg, min_arg], keywords=[])  # type: ignore[list-item]
                            if has_max and not has_min:
                                _bump("rewrite_2arg_tl_clamp_max")
                                return ast.Call(func=_build_attr(tl_root, "minimum"), args=[x_arg, max_arg], keywords=[])  # type: ignore[list-item]
                if is_tl_root and op_name == "static_range":
                    if not call.args or not all(_is_compile_time_const_expr(a, self._ce) for a in call.args):
                        call.func = ast.Name(id="range", ctx=ast.Load())
                        _bump("static_range_to_range")
                        return call
                if (
                    is_tl_root
                    and op_name == "arange"
                    and len(call.args) == 2
                    and not call.keywords
                    and isinstance(call.args[0], ast.Constant)
                    and call.args[0].value == 0
                ):
                    repl_stop = self._resolve_non_pow2_arange_arg(call.args[1])
                    if repl_stop is not None:
                        call.args[1] = repl_stop
                        _bump("arange_non_pow2_to_block")
                        return call
                return call

        for fn in fns:
            # Skip slow NodeTransformer on this kernel if only inlineable_globals triggered and none appear here.
            if not has_non_global_repair_tok:
                if not any(isinstance(n, ast.Name) and n.id in inlineable_globals for n in ast.walk(fn)):
                    continue
            ce = _collect_constexpr_params(fn, tl_aliases)
            all_p = {a.arg for a in list(fn.args.posonlyargs) + list(fn.args.args) + list(fn.args.kwonlyargs)}
            lt_names: set[str] = set()
            locals_set = set(all_p)
            for sub in ast.walk(fn):
                if isinstance(sub, ast.Compare) and any(isinstance(op, (ast.Lt, ast.LtE)) for op in sub.ops):
                    for rhs in sub.comparators:
                        if isinstance(rhs, ast.Name):
                            lt_names.add(rhs.id)
                elif isinstance(sub, ast.Name) and isinstance(sub.ctx, ast.Store):
                    locals_set.add(sub.id)
            _JitBodyTransformer(ce, all_p, lt_names, locals_set).visit(fn)

    ptr_shadow_fixes = 0
    broadcast_2d_fixes = 0
    ssa_s2t_fixes = 0
    ssa_t2s_fixes = 0
    oob_sum_exp_fixes = 0
    has_col_broadcast = "[None," in code or "[None ," in code
    has_for = "for " in code
    has_loop_exp = has_for and ("exp(" in code) and ("sum(" in code)

    # Fast-path check for pointer shadowing: only walk fn if a non-constexpr param is assigned inside fn.body
    def _fn_has_possible_param_shadow(fn: ast.FunctionDef | ast.AsyncFunctionDef) -> bool:
        ce = _collect_constexpr_params(fn, tl_aliases)
        cand = {a.arg for a in list(fn.args.posonlyargs) + list(fn.args.args) + list(fn.args.kwonlyargs) if a.arg not in ce}
        if not cand:
            return False
        stack: list[ast.stmt] = list(fn.body)
        while stack:
            st = stack.pop()
            if isinstance(st, ast.Assign) and len(st.targets) == 1 and isinstance(st.targets[0], ast.Name):
                if st.targets[0].id in cand and not _is_pointer_arith_rhs(st.value, st.targets[0].id, tl_aliases):
                    return True
            elif isinstance(st, (ast.For, ast.If)):
                stack.extend(st.body)
                stack.extend(st.orelse)
            elif isinstance(st, (ast.With, ast.AsyncWith)):
                stack.extend(st.body)
        return False

    for fn in fns:
        if _fn_has_possible_param_shadow(fn):
            ptr_shadow_fixes += _repair_pointer_param_shadowing(fn, tree, triton_aliases, tl_aliases)
        if has_col_broadcast:
            broadcast_2d_fixes += _repair_2d_broadcast_missing_col_axis(fn, tl_aliases)
        if has_for:
            s2t, t2s = _repair_ssa_loop_in_block(fn.body, tl_aliases, primary_tl)
            ssa_s2t_fixes += s2t
            ssa_t2s_fixes += t2s
        if has_loop_exp:
            oob_sum_exp_fixes += _repair_loop_unmasked_sum_exp(fn.body, tl_aliases, primary_tl)

    for k, cnt in jit_fixes.items():
        repairs.append(f"{k}({cnt})")
    if ptr_shadow_fixes:
        repairs.append(f"ptr_param_shadow_rename({ptr_shadow_fixes})")
    if broadcast_2d_fixes:
        repairs.append(f"broadcast_2d_row_expand({broadcast_2d_fixes})")
    if ssa_s2t_fixes:
        repairs.append(f"ssa_loop_scalar_to_tensor({ssa_s2t_fixes})")
    if ssa_t2s_fixes:
        repairs.append(f"ssa_loop_tensor_to_scalar({ssa_t2s_fixes})")
    if oob_sum_exp_fixes:
        repairs.append(f"loop_oob_sum_exp_mask({oob_sum_exp_fixes})")

    # 4. Strip duplicate autotune keys from host launch kwargs
    if autotuned_keys_by_kernel:
        for stmt in tree.body:
            if _is_triton_jit_func(stmt, triton_aliases):
                continue
            for sub in ast.walk(stmt):
                if isinstance(sub, ast.Call) and isinstance(sub.func, ast.Subscript):
                    tparts = _attr_chain(sub.func.value)
                    if tparts and tparts[-1] in autotuned_keys_by_kernel:
                        kname = tparts[-1]
                        banned = autotuned_keys_by_kernel[kname]
                        kept = [kw for kw in sub.keywords if not (kw.arg is not None and kw.arg in banned)]
                        removed = [kw.arg for kw in sub.keywords if kw.arg is not None and kw.arg in banned]
                        if removed:
                            sub.keywords = kept
                            repairs.append(f"strip_autotune_launch_kwargs({kname}:{','.join(removed)})")

    # 5. Unused pointer param auto-prune (only when a @triton.jit kernel actually has a `*_ptr` param!)
    if any(
        a.arg.endswith("_ptr")
        for fn in fns
        for a in list(fn.args.posonlyargs) + list(fn.args.args)
    ):
        repairs.extend(_prune_unused_ptr_params(tree, triton_aliases, tl_aliases, top_level_lists))

    # 6. SM120 shared-memory clamp
    if arch_upper in _LOW_SHMEM_ARCHS and has_config:
        n_b_tiles, elem_bytes = _infer_kernel_gemm_characteristics(tree, fns, tl_aliases)
        repairs.extend(
            _clamp_autotune_configs_sm120(tree, triton_aliases, tl_aliases, n_b_tiles=n_b_tiles, elem_bytes=elem_bytes)
        )

    if not repairs:
        return code, []

    ast.fix_missing_locations(tree)
    return ast.unparse(tree), repairs


# ---------------------------------------------------------------------------
# Tier 0: Fail-Closed Surgical Function Patcher (`apply_function_patch_safe`)
# ---------------------------------------------------------------------------


def _strip_optional_fences(snippet: str) -> str:
    body = snippet.strip("\r\n")
    body = _FENCE_START_RE.sub("", body)
    body = _FENCE_END_RE.sub("", body)
    return textwrap.dedent(body).strip("\r\n")


def _truncate_at_done_edit(text: str) -> str:
    if not text:
        return ""
    for m in _DONE_EDIT_RE.finditer(text):
        prefix = text[: m.start()]
        if _EDIT_FUNC_BLOCK_RE.search(prefix) or _EDIT_FUNC_OPEN_RE.search(prefix):
            return prefix
    return text


def _extract_final_patch_region(patch_text: str) -> str:
    if not patch_text:
        return ""
    if "<|content_text|>" in patch_text:
        segs = [m.group(1) for m in _CONTENT_TEXT_SEG_RE.finditer(patch_text)]
        joined = "\n".join(segs)
        if _EDIT_FUNC_OPEN_RE.search(joined):
            return _truncate_at_done_edit(joined)
    if "</think>" in patch_text:
        after_think = patch_text.rsplit("</think>", 1)[-1]
        if _EDIT_FUNC_OPEN_RE.search(after_think):
            return _truncate_at_done_edit(after_think)
    return _truncate_at_done_edit(patch_text)


def _check_balanced_edit_blocks(text: str) -> list[str]:
    errors: list[str] = []
    tokens: list[tuple[int, str, str]] = []
    for m in _EDIT_FUNC_OPEN_RE.finditer(text):
        tokens.append((m.start(), "OPEN", m.group(1).strip()))
    for m in _EDIT_FUNC_CLOSE_RE.finditer(text):
        tokens.append((m.start(), "CLOSE", ""))
    tokens.sort(key=lambda t: t[0])

    open_target: str | None = None
    for _pos, kind, target in tokens:
        if kind == "OPEN":
            if open_target is not None:
                errors.append(f"unclosed_edit_func_block:{open_target}")
            open_target = target
        else:
            if open_target is None:
                errors.append("unmatched_end_edit_marker")
            else:
                open_target = None
    if open_target is not None:
        errors.append(f"unclosed_trailing_edit_func_block:{open_target}")
    return errors


def apply_function_patch_safe(
    parent_code: str,
    patch_text: str,
    *,
    strict: bool = False,
) -> tuple[str, list[str], list[str]]:
    """Fail-closed AST splicer rejecting unclosed trailing ``<<<EDIT_FUNC:...>>>`` blocks."""
    eff_text = _extract_final_patch_region(patch_text or "") if not strict else _truncate_at_done_edit(patch_text or "")
    balance_errors = _check_balanced_edit_blocks(eff_text)
    if balance_errors:
        if strict:
            raise ValueError(f"Malformed EDIT_FUNC markers: {balance_errors}")
        return parent_code, [], balance_errors

    matches = list(_EDIT_FUNC_BLOCK_RE.finditer(eff_text))
    if not matches:
        return parent_code, [], []

    try:
        tree = ast.parse(parent_code)
    except SyntaxError as exc:
        if strict:
            raise ValueError(f"Parent code SyntaxError: {exc}") from exc
        return parent_code, [], [f"parent_syntax_error:{exc.msg}"]

    exact: dict[str, ast.AST] = {}
    methods_by_short: dict[str, list[tuple[str, ast.AST]]] = {}
    for stmt in tree.body:
        if isinstance(stmt, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            exact[stmt.name] = stmt
        if isinstance(stmt, ast.ClassDef):
            for item in stmt.body:
                if isinstance(item, (ast.FunctionDef, ast.AsyncFunctionDef)):
                    qname = f"{stmt.name}.{item.name}"
                    exact[qname] = item
                    methods_by_short.setdefault(item.name, []).append((qname, item))

    lines = parent_code.splitlines(keepends=True)
    had_trailing_nl = parent_code.endswith("\n")
    splices: list[tuple[int, int, str, str]] = []
    errors: list[str] = []

    for m in matches:
        raw_name = m.group(1).strip()
        repl_body = _strip_optional_fences(m.group(2))
        if not repl_body:
            errors.append(f"empty_edit_body:{raw_name}")
            continue
        try:
            repl_tree = ast.parse(repl_body)
        except SyntaxError as exc:
            errors.append(f"replacement_syntax_error:{raw_name}:{exc.msg}")
            continue

        resolved: tuple[str, ast.AST] | None = None
        if raw_name in exact:
            resolved = (raw_name, exact[raw_name])
        elif raw_name in methods_by_short:
            cands = methods_by_short[raw_name]
            resolved = cands[0] if len(cands) == 1 else next(((q, n) for q, n in cands if q.startswith("ModelNew.")), None)
        if resolved is None:
            errors.append(f"target_not_found:{raw_name}")
            continue
        resolved_name, target_node = resolved
        if isinstance(target_node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            if not any(isinstance(s, (ast.FunctionDef, ast.AsyncFunctionDef)) for s in repl_tree.body):
                errors.append(f"missing_def_in_replacement:{raw_name}")
                continue
        elif isinstance(target_node, ast.ClassDef):
            if not any(isinstance(s, ast.ClassDef) for s in repl_tree.body):
                errors.append(f"missing_class_in_replacement:{raw_name}")
                continue

        repl_has_dec = repl_body.lstrip().startswith("@")
        target_decs = getattr(target_node, "decorator_list", ())
        start_lineno = min(d.lineno for d in target_decs) if (target_decs and repl_has_dec) else target_node.lineno
        end_lineno = target_node.end_lineno
        if end_lineno is None:
            errors.append(f"unknown_end_lineno:{resolved_name}")
            continue
        indent_str = " " * int(getattr(target_node, "col_offset", 0))
        indented = [(indent_str + ln) if ln.strip() else "" for ln in repl_body.splitlines()]
        splices.append((start_lineno - 1, end_lineno, "\n".join(indented) + "\n", resolved_name))

    if errors:
        if strict:
            raise ValueError(f"EDIT_FUNC patch errors: {errors}")
        return parent_code, [], errors
    if not splices:
        return parent_code, [], []

    dedup: dict[str, tuple[int, int, str, str]] = {sp[3]: sp for sp in splices}
    splices = list(dedup.values())
    applied = list(dedup.keys())

    ordered = sorted(splices, key=lambda s: (s[0], s[1]))
    for prev, cur in zip(ordered, ordered[1:], strict=False):
        if cur[0] < prev[1]:
            err = f"overlapping_edit_targets:{prev[3]}:{cur[3]}"
            if strict:
                raise ValueError(err)
            return parent_code, [], [err]

    out_lines = list(lines)
    for start_idx, end_idx, repl_block, _label in sorted(splices, key=lambda s: s[0], reverse=True):
        out_lines[start_idx:end_idx] = [repl_block]
    patched = "".join(out_lines)
    if not had_trailing_nl and patched.endswith("\n"):
        patched = patched[:-1]
    try:
        ast.parse(patched)
    except SyntaxError as exc:
        err = f"spliced_syntax_error:{exc.msg}"
        if strict:
            raise ValueError(err) from exc
        return parent_code, [], [err]
    return patched, applied, []


# ---------------------------------------------------------------------------
# Tier 0: Cross-Function Call-Signature Arity / Kwarg / Tuple-Unpack Pre-Check
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class _FunctionSigInfo:
    name: str
    pos_only: tuple[str, ...]
    regular: tuple[str, ...]
    kw_only: tuple[str, ...]
    n_defaults: int
    kw_defaults: frozenset[str]
    has_vararg: bool
    has_varkw: bool
    constexpr_params: frozenset[str]
    is_jit: bool
    injected_keys: frozenset[str]
    has_opaque_injector: bool
    return_tuple_lens: frozenset[int] | None
    is_staticmethod: bool = False
    is_classmethod: bool = False


def _extract_direct_return_tuple_lens(fn: ast.FunctionDef | ast.AsyncFunctionDef) -> frozenset[int] | None:
    """Fast statement-only scan (never descends into expressions!) for literal tuple return lengths."""
    lens: set[int] = set()
    found = False
    stack: list[ast.stmt] = list(fn.body)
    while stack:
        st = stack.pop()
        if isinstance(st, ast.Return):
            found = True
            if not isinstance(st.value, ast.Tuple) or any(isinstance(e, ast.Starred) for e in st.value.elts):
                return None
            lens.add(len(st.value.elts))
        elif isinstance(st, (ast.If, ast.For, ast.AsyncFor, ast.While)):
            stack.extend(st.body)
            stack.extend(st.orelse)
        elif isinstance(st, (ast.With, ast.AsyncWith)):
            stack.extend(st.body)
        elif isinstance(st, ast.Try):
            stack.extend(st.body)
            stack.extend(st.orelse)
            stack.extend(st.finalbody)
            for h in st.handlers:
                stack.extend(h.body)
    return frozenset(lens) if found else None


def _build_fn_sig_info(
    fn: ast.FunctionDef | ast.AsyncFunctionDef,
    *,
    name: str,
    triton_aliases: set[str],
    tl_aliases: set[str],
    top_level_lists: Mapping[str, ast.List],
    strip_first_param: bool = False,
) -> _FunctionSigInfo:
    pos_only = [a.arg for a in fn.args.posonlyargs]
    regular = [a.arg for a in fn.args.args]
    n_defaults = len(fn.args.defaults)
    if strip_first_param:
        if pos_only:
            pos_only = pos_only[1:]
        elif regular:
            regular = regular[1:]
        n_defaults = min(n_defaults, len(pos_only) + len(regular))
    kw_only = [a.arg for a in fn.args.kwonlyargs]
    kw_defaults = frozenset(
        a.arg for a, d in zip(fn.args.kwonlyargs, fn.args.kw_defaults, strict=False) if d is not None
    )
    ce_params = _collect_constexpr_params(fn, tl_aliases)
    is_jit = any(_is_triton_jit_dec(d, triton_aliases) for d in fn.decorator_list)
    dec_chains = [_decorator_chain(d) for d in fn.decorator_list]
    injected_keys, has_opaque = _collect_autotune_or_heuristics_keys_for_fn(
        fn, triton_aliases, tl_aliases, top_level_lists
    )
    return _FunctionSigInfo(
        name=name,
        pos_only=tuple(pos_only),
        regular=tuple(regular),
        kw_only=tuple(kw_only),
        n_defaults=n_defaults,
        kw_defaults=kw_defaults,
        has_vararg=fn.args.vararg is not None,
        has_varkw=fn.args.kwarg is not None,
        constexpr_params=frozenset(ce_params),
        is_jit=is_jit,
        injected_keys=frozenset(injected_keys),
        has_opaque_injector=has_opaque,
        return_tuple_lens=None if is_jit else _extract_direct_return_tuple_lens(fn),
        is_staticmethod=any(ch == ["staticmethod"] for ch in dec_chains),
        is_classmethod=any(ch == ["classmethod"] for ch in dec_chains),
    )


def _check_call_against_sig(
    call: ast.Call, sig: _FunctionSigInfo, *, is_kernel_launch: bool, errors: list[str]
) -> None:
    has_star_args = any(isinstance(a, ast.Starred) for a in call.args)
    has_star_kwargs = any(kw.arg is None for kw in call.keywords)
    allowed_kw = set(sig.regular) | set(sig.kw_only)
    if is_kernel_launch:
        allowed_kw |= _TRITON_LAUNCH_META_KWARGS
    explicit_kws: list[str] = []
    for kw in call.keywords:
        if kw.arg is None:
            continue
        explicit_kws.append(kw.arg)
        if not sig.has_varkw and kw.arg not in allowed_kw:
            errors.append(f"call_sig_unknown_kwarg:{sig.name}:{kw.arg}:L{call.lineno}")
        elif is_kernel_launch and kw.arg in sig.injected_keys:
            errors.append(f"call_sig_autotune_conflict:{sig.name}:{kw.arg}:L{call.lineno}")
    if has_star_args or has_star_kwargs:
        return
    all_pos = list(sig.pos_only) + list(sig.regular)
    if not sig.has_vararg and len(call.args) > len(all_pos):
        errors.append(f"call_sig_too_many_args:{sig.name}:{len(call.args)}>{len(all_pos)}:L{call.lineno}")
    bound_pos = set(all_pos[: len(call.args)])
    for kw_name in explicit_kws:
        if kw_name in bound_pos:
            errors.append(f"call_sig_duplicate_arg:{sig.name}:{kw_name}:L{call.lineno}")
    req_pos = all_pos[: max(0, len(all_pos) - sig.n_defaults)]
    req_kw = [a for a in sig.kw_only if a not in sig.kw_defaults]
    supplied = bound_pos | set(explicit_kws) | (set(sig.injected_keys) if is_kernel_launch else set())
    missing = [
        req
        for req in req_pos + req_kw
        if req not in supplied and not (is_kernel_launch and sig.has_opaque_injector and req in sig.constexpr_params)
    ]
    if missing:
        errors.append(f"call_sig_missing_args:{sig.name}:{','.join(missing)}:L{call.lineno}")


def validate_module_call_signatures(
    code_or_tree: str | ast.Module,
    *,
    triton_aliases: set[str] | None = None,
    tl_aliases: set[str] | None = None,
) -> tuple[bool, list[str]]:
    """Fast static AST cross-function signature and tuple-unpack pre-check."""
    if isinstance(code_or_tree, str):
        if not code_or_tree.strip():
            return False, ["empty_source"]
        try:
            tree = ast.parse(code_or_tree)
        except SyntaxError as exc:
            return False, [f"syntax_error:L{exc.lineno}:{exc.msg}"]
    else:
        tree = code_or_tree

    if triton_aliases is None or tl_aliases is None:
        triton_aliases, tl_aliases, _, _, _ = _collect_import_aliases(tree)
    top_level_lists: dict[str, ast.List] = {}
    for stmt in tree.body:
        if (
            isinstance(stmt, ast.Assign)
            and len(stmt.targets) == 1
            and isinstance(stmt.targets[0], ast.Name)
            and isinstance(stmt.value, ast.List)
        ):
            top_level_lists[stmt.targets[0].id] = stmt.value

    top_sigs: dict[str, _FunctionSigInfo] = {}
    class_method_sigs: dict[tuple[str, str], _FunctionSigInfo] = {}
    class_raw_sigs: dict[tuple[str, str], _FunctionSigInfo] = {}
    for stmt in tree.body:
        if isinstance(stmt, (ast.FunctionDef, ast.AsyncFunctionDef)):
            top_sigs[stmt.name] = _build_fn_sig_info(
                stmt, name=stmt.name, triton_aliases=triton_aliases, tl_aliases=tl_aliases, top_level_lists=top_level_lists
            )
        elif isinstance(stmt, ast.ClassDef):
            for item in stmt.body:
                if isinstance(item, (ast.FunctionDef, ast.AsyncFunctionDef)):
                    qname = f"{stmt.name}.{item.name}"
                    is_static = any(_decorator_chain(d) == ["staticmethod"] for d in item.decorator_list)
                    class_method_sigs[(stmt.name, item.name)] = _build_fn_sig_info(
                        item,
                        name=qname,
                        triton_aliases=triton_aliases,
                        tl_aliases=tl_aliases,
                        top_level_lists=top_level_lists,
                        strip_first_param=not is_static,
                    )
                    class_raw_sigs[(stmt.name, item.name)] = _build_fn_sig_info(
                        item,
                        name=qname,
                        triton_aliases=triton_aliases,
                        tl_aliases=tl_aliases,
                        top_level_lists=top_level_lists,
                        strip_first_param=False,
                    )

    errors: list[str] = []

    def _collect_locals(fn: ast.FunctionDef | ast.AsyncFunctionDef) -> set[str]:
        names = {
            a.arg
            for a in list(fn.args.posonlyargs)
            + list(fn.args.args)
            + list(fn.args.kwonlyargs)
            + ([fn.args.vararg] if fn.args.vararg else [])
            + ([fn.args.kwarg] if fn.args.kwarg else [])
        }
        stack: list[ast.stmt] = list(fn.body)
        while stack:
            st = stack.pop()
            if isinstance(st, ast.Assign):
                for tgt in st.targets:
                    if isinstance(tgt, ast.Name):
                        names.add(tgt.id)
                    elif isinstance(tgt, (ast.Tuple, ast.List)):
                        for e in tgt.elts:
                            if isinstance(e, ast.Name):
                                names.add(e.id)
            elif isinstance(st, ast.AnnAssign) and isinstance(st.target, ast.Name):
                names.add(st.target.id)
            elif isinstance(st, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                names.add(st.name)
            elif isinstance(st, (ast.For, ast.AsyncFor)):
                if isinstance(st.target, ast.Name):
                    names.add(st.target.id)
                stack.extend(st.body)
                stack.extend(st.orelse)
            elif isinstance(st, ast.If):
                stack.extend(st.body)
                stack.extend(st.orelse)
            elif isinstance(st, (ast.With, ast.AsyncWith, ast.Try)):
                stack.extend(st.body)
                if isinstance(st, ast.Try):
                    stack.extend(st.orelse)
                    stack.extend(st.finalbody)
                    for h in st.handlers:
                        stack.extend(h.body)
        return names

    def _resolve(call: ast.Call, shadowed: set[str], cls: str | None) -> tuple[_FunctionSigInfo, bool] | None:
        f = call.func
        if isinstance(f, ast.Subscript) and isinstance(f.value, ast.Name):
            fname = f.value.id
            if fname not in shadowed and fname in top_sigs and top_sigs[fname].is_jit:
                return top_sigs[fname], True
            return None
        if isinstance(f, ast.Name):
            fname = f.id
            if fname not in shadowed and fname in top_sigs:
                return top_sigs[fname], False
            return None
        if isinstance(f, ast.Attribute) and isinstance(f.value, ast.Name):
            base, attr = f.value.id, f.attr
            if base in ("self", "cls") and cls is not None and (cls, attr) in class_method_sigs:
                return class_method_sigs[(cls, attr)], False
            if (base, attr) in class_method_sigs:
                sig = class_method_sigs[(base, attr)]
                return (sig if (sig.is_staticmethod or sig.is_classmethod) else class_raw_sigs[(base, attr)]), False
        return None

    def _check_scope_body(fn: ast.FunctionDef | ast.AsyncFunctionDef, cls: str | None) -> None:
        shadowed = _collect_locals(fn)
        calls: list[ast.Call] = []
        assigns: list[ast.Assign] = []
        _fast_walk_stmts_for_calls(fn.body, calls, assigns)
        for sub in assigns:
            if isinstance(sub.value, ast.Call):
                res = _resolve(sub.value, shadowed, cls)
                if res is not None:
                    sig, is_launch = res
                    if not is_launch and sig.return_tuple_lens is not None:
                        for tgt in sub.targets:
                            if isinstance(tgt, (ast.Tuple, ast.List)) and not any(
                                isinstance(e, ast.Starred) for e in tgt.elts
                            ):
                                if len(tgt.elts) not in sig.return_tuple_lens:
                                    errors.append(
                                        f"call_sig_tuple_unpack:{sig.name}:{len(tgt.elts)}not_in_{sorted(sig.return_tuple_lens)}:L{sub.lineno}"
                                    )
        for sub in calls:
            res = _resolve(sub, shadowed, cls)
            if res is not None:
                sig, is_launch = res
                _check_call_against_sig(sub, sig, is_kernel_launch=is_launch, errors=errors)

    # Check host classes, top-level non-JIT helpers, and JIT kernels (only if another top-level JIT helper exists
    # and its name appears inside this kernel's source span).
    jit_top_names = {nm for nm, sg in top_sigs.items() if sg.is_jit}
    for stmt in tree.body:
        if isinstance(stmt, ast.ClassDef):
            for item in stmt.body:
                if isinstance(item, (ast.FunctionDef, ast.AsyncFunctionDef)):
                    _check_scope_body(item, stmt.name)
        elif isinstance(stmt, (ast.FunctionDef, ast.AsyncFunctionDef)):
            sig_info = top_sigs.get(stmt.name)
            if sig_info is not None and sig_info.is_jit:
                other_jits = jit_top_names - {stmt.name}
                if not other_jits:
                    continue
                # Quick check: does any Call inside stmt target an ast.Name in other_jits?
                has_callee = False
                for sub in ast.walk(stmt):
                    if isinstance(sub, ast.Call) and isinstance(sub.func, ast.Name) and sub.func.id in other_jits:
                        has_callee = True
                        break
                if not has_callee:
                    continue
            _check_scope_body(stmt, None)
    return (len(errors) == 0), errors


# ---------------------------------------------------------------------------
# Tier 2A: Semantic Reference-vs-Kernel Invariants (Single-Pass Pure Stdlib AST)
# ---------------------------------------------------------------------------


def _find_class(tree: ast.Module, name: str) -> ast.ClassDef | None:
    for node in tree.body:
        if isinstance(node, ast.ClassDef) and node.name == name:
            return node
    return None


def _collect_model_param_and_buffer_attrs(cls: ast.ClassDef) -> set[str]:
    attrs: set[str] = set()
    for item in cls.body:
        if not (isinstance(item, (ast.FunctionDef, ast.AsyncFunctionDef)) and item.name == "__init__"):
            continue
        for sub in ast.walk(item):
            if isinstance(sub, ast.Assign) and len(sub.targets) == 1:
                tgt = sub.targets[0]
                if (
                    isinstance(tgt, ast.Attribute)
                    and isinstance(tgt.value, ast.Name)
                    and tgt.value.id == "self"
                    and isinstance(sub.value, ast.Call)
                ):
                    f = sub.value.func
                    if (isinstance(f, ast.Attribute) and f.attr == "Parameter") or (isinstance(f, ast.Name) and f.id == "Parameter"):
                        attrs.add(tgt.attr)
            elif isinstance(sub, ast.Call):
                f = sub.func
                if (
                    isinstance(f, ast.Attribute)
                    and f.attr == "register_buffer"
                    and isinstance(f.value, ast.Name)
                    and f.value.id == "self"
                    and sub.args
                    and isinstance(sub.args[0], ast.Constant)
                    and isinstance(sub.args[0].value, str)
                ):
                    attrs.add(sub.args[0].value)
    return attrs


def _collect_self_attrs_read_in_methods(cls: ast.ClassDef) -> tuple[set[str], bool]:
    read_attrs: set[str] = set()
    uses_dynamic_iter = False
    for item in cls.body:
        if not isinstance(item, (ast.FunctionDef, ast.AsyncFunctionDef)) or item.name == "__init__":
            continue
        for sub in ast.walk(item):
            if isinstance(sub, ast.Attribute) and isinstance(sub.value, ast.Name) and sub.value.id == "self":
                if isinstance(sub.ctx, ast.Load):
                    read_attrs.add(sub.attr)
            elif isinstance(sub, ast.Call):
                f = sub.func
                if (
                    isinstance(f, ast.Name)
                    and f.id == "getattr"
                    and len(sub.args) >= 2
                    and isinstance(sub.args[0], ast.Name)
                    and sub.args[0].id == "self"
                    and isinstance(sub.args[1], ast.Constant)
                    and isinstance(sub.args[1].value, str)
                ):
                    read_attrs.add(sub.args[1].value)
                elif isinstance(f, ast.Attribute) and f.attr in (
                    "parameters",
                    "named_parameters",
                    "buffers",
                    "named_buffers",
                    "state_dict",
                ):
                    uses_dynamic_iter = True
    return read_attrs, uses_dynamic_iter


def _extract_ref_facts(ref_tree: ast.Module) -> tuple[bool, bool, bool, set[str]]:
    """Single-pass extraction of (uses_mish, uses_gelu_tanh, uses_softcap_tanh, used_param_attrs)."""
    uses_mish = False
    uses_gelu_tanh = False
    uses_softcap = False
    ref_cls = _find_class(ref_tree, "Model")
    root: ast.AST = ref_cls if ref_cls is not None else ref_tree

    for node in ast.walk(root):
        if isinstance(node, ast.Call):
            f = node.func
            name = f.attr if isinstance(f, ast.Attribute) else (f.id if isinstance(f, ast.Name) else "")
            if name in ("mish", "Mish"):
                uses_mish = True
            elif name in ("gelu", "GELU"):
                for kw in node.keywords:
                    if kw.arg == "approximate" and isinstance(kw.value, ast.Constant) and str(kw.value.value).lower() == "tanh":
                        uses_gelu_tanh = True
        elif not uses_softcap and isinstance(node, ast.BinOp) and isinstance(node.op, ast.Mult):
            for a, b in ((node.left, node.right), (node.right, node.left)):
                if isinstance(b, ast.Call):
                    bf = b.func
                    bname = bf.attr if isinstance(bf, ast.Attribute) else (bf.id if isinstance(bf, ast.Name) else "")
                    if bname == "tanh" and b.args:
                        a_names = {
                            n.attr if isinstance(n, ast.Attribute) else n.id
                            for n in ast.walk(a)
                            if isinstance(n, (ast.Name, ast.Attribute))
                        }
                        arg_has_div = any(
                            isinstance(s, ast.BinOp) and isinstance(s.op, (ast.Div, ast.Mult))
                            for s in ast.walk(b.args[0])
                        )
                        arg_names = {
                            n.attr if isinstance(n, ast.Attribute) else n.id
                            for n in ast.walk(b.args[0])
                            if isinstance(n, (ast.Name, ast.Attribute))
                        }
                        if arg_has_div and (
                            any("softcap" in nm.lower() or "cap" in nm.lower() for nm in (a_names | arg_names))
                            or bool(a_names & arg_names)
                        ):
                            uses_softcap = True
                            break

    ref_used_params: set[str] = set()
    if ref_cls is not None:
        declared = _collect_model_param_and_buffer_attrs(ref_cls)
        if declared:
            reads, _ = _collect_self_attrs_read_in_methods(ref_cls)
            ref_used_params = declared & reads
    return uses_mish, uses_gelu_tanh, uses_softcap, ref_used_params


def _jit_satisfies_mish(jit_fns: Sequence[ast.FunctionDef | ast.AsyncFunctionDef]) -> bool:
    for fn in jit_fns:
        has_softplus_sym = False
        has_exp = False
        has_log_or_expm1 = False
        has_rational_add2 = False
        for sub in ast.walk(fn):
            if isinstance(sub, ast.Name) and ("softplus" in sub.id.lower() or "mish" in sub.id.lower()):
                has_softplus_sym = True
            elif isinstance(sub, ast.Call):
                f = sub.func
                lname = (f.attr if isinstance(f, ast.Attribute) else (f.id if isinstance(f, ast.Name) else "")).lower()
                if "softplus" in lname or "mish" in lname:
                    has_softplus_sym = True
                if lname in ("exp", "exp2", "expm1"):
                    has_exp = True
                if lname in ("log", "log1p", "log2", "expm1"):
                    has_log_or_expm1 = True
            elif isinstance(sub, ast.BinOp) and isinstance(sub.op, ast.Add):
                lv = _extract_float_const(sub.left)
                rv = _extract_float_const(sub.right)
                if (lv is not None and abs(lv - 2.0) < 1e-6) or (rv is not None and abs(rv - 2.0) < 1e-6):
                    has_rational_add2 = True
        if has_softplus_sym or (has_exp and (has_log_or_expm1 or has_rational_add2)):
            return True
    return False


def _jit_satisfies_gelu_tanh(jit_fns: Sequence[ast.FunctionDef | ast.AsyncFunctionDef]) -> bool:
    for fn in jit_fns:
        has_sqrt_2_over_pi = False
        has_sqrt = False
        has_pi = False
        has_cubic_coeff = False
        has_cubic_pow = False
        for sub in ast.walk(fn):
            if isinstance(sub, ast.Constant) and isinstance(sub.value, (int, float)) and not isinstance(sub.value, bool):
                c = abs(float(sub.value))
                if (0.795 <= c <= 0.801) or (1.593 <= c <= 1.599) or (0.397 <= c <= 0.401):
                    has_sqrt_2_over_pi = True
                if 3.14 <= c <= 3.145:
                    has_pi = True
                if (0.044 <= c <= 0.0455) or (0.035 <= c <= 0.0365) or (0.0705 <= c <= 0.0725):
                    has_cubic_coeff = True
            elif isinstance(sub, ast.Attribute) and sub.attr == "pi":
                has_pi = True
            elif isinstance(sub, ast.Call):
                f = sub.func
                if (isinstance(f, ast.Attribute) and f.attr == "sqrt") or (isinstance(f, ast.Name) and f.id == "sqrt"):
                    has_sqrt = True
            elif isinstance(sub, ast.BinOp):
                if isinstance(sub.op, ast.Pow):
                    rv = _extract_float_const(sub.right)
                    if rv is not None and abs(rv - 3.0) < 1e-6:
                        has_cubic_pow = True
                elif isinstance(sub.op, ast.Mult) and not has_cubic_pow:
                    # Direct check for `x * x * x` without deep re-walk
                    if isinstance(sub.left, ast.BinOp) and isinstance(sub.left.op, ast.Mult):
                        if (
                            isinstance(sub.left.left, ast.Name)
                            and isinstance(sub.left.right, ast.Name)
                            and isinstance(sub.right, ast.Name)
                            and sub.left.left.id == sub.left.right.id == sub.right.id
                        ):
                            has_cubic_pow = True
        if (has_sqrt_2_over_pi or (has_sqrt and has_pi)) and (has_cubic_coeff or has_cubic_pow):
            return True
    return False


def _jit_satisfies_softcap(
    cand_tree: ast.Module,
    jit_fns: Sequence[ast.FunctionDef | ast.AsyncFunctionDef],
) -> bool:
    for fn in jit_fns:
        has_cap_name = False
        has_squash = False
        has_div_or_mul = False
        for s in ast.walk(fn):
            if isinstance(s, ast.Name) and ("cap" in s.id.lower()):
                has_cap_name = True
            elif isinstance(s, ast.Call):
                f = s.func
                nm = f.attr if isinstance(f, ast.Attribute) else (f.id if isinstance(f, ast.Name) else "")
                if nm in ("sigmoid", "tanh", "exp", "exp2"):
                    has_squash = True
            elif isinstance(s, ast.BinOp) and isinstance(s.op, (ast.Div, ast.Mult)):
                has_div_or_mul = True
        if has_cap_name and has_squash and has_div_or_mul:
            return True
    mnew = _find_class(cand_tree, "ModelNew")
    if mnew is not None:
        for item in mnew.body:
            if isinstance(item, (ast.FunctionDef, ast.AsyncFunctionDef)) and item.name != "__init__":
                has_cap = any(isinstance(s, ast.Attribute) and "cap" in s.attr.lower() for s in ast.walk(item))
                has_tanh = any(
                    isinstance(s, ast.Call)
                    and ((isinstance(s.func, ast.Attribute) and s.func.attr == "tanh") or (isinstance(s.func, ast.Name) and s.func.id == "tanh"))
                    for s in ast.walk(item)
                )
                if has_cap and has_tanh:
                    return True
    return False


@functools.lru_cache(maxsize=256)
def _extract_ref_facts_from_source(reference_code: str) -> tuple[bool, bool, bool, frozenset[str], frozenset[str]]:
    """Pure cached extraction of reference semantic facts + declared parameter/buffer names."""
    if not reference_code or not any(tok in reference_code for tok in _REF_SEMANTIC_TOKENS):
        return False, False, False, frozenset(), frozenset()
    try:
        ref_tree = ast.parse(reference_code)
    except SyntaxError:
        return False, False, False, frozenset(), frozenset()
    uses_mish, uses_gelu_tanh, uses_softcap, ref_used_params = _extract_ref_facts(ref_tree)
    ref_cls = _find_class(ref_tree, "Model")
    ref_declared = frozenset(_collect_model_param_and_buffer_attrs(ref_cls)) if ref_cls is not None else frozenset()
    return uses_mish, uses_gelu_tanh, uses_softcap, frozenset(ref_used_params), ref_declared


def check_tier2a_semantic_invariants(
    cand_tree: ast.Module,
    ref_tree: ast.Module | None,
    *,
    triton_aliases: set[str] | None = None,
    jit_funcs: Sequence[ast.FunctionDef | ast.AsyncFunctionDef] | None = None,
    ref_facts: tuple[bool, bool, bool, frozenset[str]] | None = None,
) -> list[str]:
    """Tier 2A pure-stdlib AST semantic reference-vs-kernel invariant checks."""
    if ref_facts is None:
        if ref_tree is None:
            return []
        uses_mish, uses_gelu_tanh, uses_softcap, ref_used_set = _extract_ref_facts(ref_tree)
        ref_used_params: set[str] | frozenset[str] = ref_used_set
    else:
        uses_mish, uses_gelu_tanh, uses_softcap, ref_used_params = ref_facts
    if not (uses_mish or uses_gelu_tanh or uses_softcap or ref_used_params):
        return []

    if triton_aliases is None:
        triton_aliases, _, _, _, _ = _collect_import_aliases(cand_tree)
    fns = list(jit_funcs) if jit_funcs is not None else _collect_jit_functions(cand_tree, triton_aliases)[0]

    issues: list[str] = []
    mnew = _find_class(cand_tree, "ModelNew")

    if uses_mish:
        host_mish = mnew is not None and any(
            isinstance(n, ast.Call)
            and ((isinstance(n.func, ast.Attribute) and n.func.attr in ("mish", "Mish")) or (isinstance(n.func, ast.Name) and n.func.id in ("mish", "Mish")))
            for item in mnew.body
            if isinstance(item, (ast.FunctionDef, ast.AsyncFunctionDef)) and item.name != "__init__"
            for n in ast.walk(item)
        )
        if not host_mish and not _jit_satisfies_mish(fns):
            issues.append("semantic_missing_mish_formula")

    if uses_gelu_tanh:
        host_gelu = mnew is not None and any(
            isinstance(n, ast.Call)
            and ((isinstance(n.func, ast.Attribute) and n.func.attr in ("gelu", "GELU")) or (isinstance(n.func, ast.Name) and n.func.id in ("gelu", "GELU")))
            for item in mnew.body
            if isinstance(item, (ast.FunctionDef, ast.AsyncFunctionDef)) and item.name != "__init__"
            for n in ast.walk(item)
        )
        if not host_gelu and not _jit_satisfies_gelu_tanh(fns):
            issues.append("semantic_missing_gelu_tanh_formula")

    if uses_softcap and not _jit_satisfies_softcap(cand_tree, fns):
        issues.append("semantic_missing_softcap_tanh")

    if ref_used_params and mnew is not None:
        cand_used, uses_dynamic_iter = _collect_self_attrs_read_in_methods(mnew)
        if not uses_dynamic_iter:
            missing_params = sorted(set(ref_used_params) - cand_used)
            if missing_params:
                issues.append(f"semantic_dropped_params:{','.join(missing_params)}")

    return issues


# ---------------------------------------------------------------------------
# Tier 2B: Zero-Copy Fast Canonical AST Copy Detector & `_version`-Aware Stale Cache
# ---------------------------------------------------------------------------


def _is_docstring_stmt(stmt: ast.stmt) -> bool:
    return (
        isinstance(stmt, ast.Expr)
        and isinstance(stmt.value, ast.Constant)
        and isinstance(stmt.value.value, str)
    )


def _strip_docstring(body: list[ast.stmt]) -> list[ast.stmt]:
    return body[1:] if (body and _is_docstring_stmt(body[0])) else body


def _collect_func_renameable_locals(
    fn: ast.FunctionDef | ast.AsyncFunctionDef,
    *,
    normalize_params: bool = False,
) -> tuple[set[str], dict[str, str]]:
    args = fn.args
    all_args = (
        list(args.posonlyargs)
        + list(args.args)
        + list(args.kwonlyargs)
        + ([args.vararg] if args.vararg else [])
        + ([args.kwarg] if args.kwarg else [])
    )
    param_map: dict[str, str] = {}
    protected: set[str] = set()
    if normalize_params:
        for i, a in enumerate(all_args):
            param_map[a.arg] = f"_p{i}"
    else:
        for a in all_args:
            protected.add(a.arg)

    local_stored: set[str] = set()
    for st in _strip_docstring(fn.body):
        if isinstance(st, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            protected.add(st.name)
            continue
        for sub in ast.walk(st):
            if isinstance(sub, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                protected.add(sub.name)
            elif isinstance(sub, (ast.Global, ast.Nonlocal)):
                protected.update(sub.names)
            elif isinstance(sub, (ast.Import, ast.ImportFrom)):
                for alias in sub.names:
                    protected.add(alias.asname or alias.name.split(".")[0])
            elif isinstance(sub, ast.Name) and isinstance(sub.ctx, (ast.Store, ast.Del)):
                local_stored.add(sub.id)
            elif isinstance(sub, ast.ExceptHandler) and sub.name:
                local_stored.add(sub.name)

    renameable = (local_stored - protected) - set(param_map.keys())
    return renameable, param_map


def _serialize_ast_canon(
    node: ast.AST,
    renameable: set[str],
    mapping: dict[str, str],
    base_count: int,
    out: list[str],
) -> None:
    """Zero-deepcopy canonical AST serializer (strips docstrings, alpha-renames locals in-place into ``out``)."""
    t = type(node)
    if t is ast.Name:
        assert isinstance(node, ast.Name)
        nm = node.id
        if nm in mapping:
            out.append(f"N:{mapping[nm]}")
        elif nm in renameable:
            v = f"_v{len(mapping) - base_count}"
            mapping[nm] = v
            out.append(f"N:{v}")
        else:
            out.append(f"N:{nm}")
        return
    if t is ast.Constant:
        assert isinstance(node, ast.Constant)
        out.append(f"C:{node.value!r}")
        return
    if t is ast.Attribute:
        assert isinstance(node, ast.Attribute)
        out.append(f"A(.{node.attr}:")
        _serialize_ast_canon(node.value, renameable, mapping, base_count, out)
        out.append(")")
        return
    if t is ast.keyword:
        assert isinstance(node, ast.keyword)
        out.append(f"KW({node.arg}:")
        _serialize_ast_canon(node.value, renameable, mapping, base_count, out)
        out.append(")")
        return
    if t is ast.FunctionDef or t is ast.AsyncFunctionDef:
        assert isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))
        out.append(f"DEF({node.name},decs=[")
        for d in node.decorator_list:
            _serialize_ast_canon(d, renameable, mapping, base_count, out)
        out.append("],args=[")
        for a in list(node.args.posonlyargs) + list(node.args.args) + list(node.args.kwonlyargs):
            out.append(a.arg)
        out.append("],body=[")
        fn_ren, fn_pmap = _collect_func_renameable_locals(node, normalize_params=False)
        fn_map = dict(fn_pmap)
        for st in _strip_docstring(node.body):
            _serialize_ast_canon(st, fn_ren, fn_map, len(fn_pmap), out)
        out.append("])")
        return
    if t is ast.ClassDef:
        assert isinstance(node, ast.ClassDef)
        out.append(f"CLS({node.name}:")
        for st in _strip_docstring(node.body):
            _serialize_ast_canon(st, set(), {}, 0, out)
        out.append(")")
        return
    if t is ast.Module:
        assert isinstance(node, ast.Module)
        out.append("MOD(")
        for st in _strip_docstring(node.body):
            _serialize_ast_canon(st, set(), {}, 0, out)
        out.append(")")
        return

    out.append(t.__name__)
    out.append("(")
    for fname, val in ast.iter_fields(node):
        if fname in ("ctx", "type_comment", "type_ignores"):
            continue
        if isinstance(val, ast.AST):
            _serialize_ast_canon(val, renameable, mapping, base_count, out)
        elif isinstance(val, list):
            out.append("[")
            for elt in val:
                if isinstance(elt, ast.AST):
                    _serialize_ast_canon(elt, renameable, mapping, base_count, out)
                else:
                    out.append(repr(elt))
            out.append("]")
        elif val is not None:
            out.append(f"{fname}={val!r}")
    out.append(")")


def normalized_jit_ast_dump(fn: ast.FunctionDef | ast.AsyncFunctionDef, *, normalize_params: bool = False) -> str:
    """Zero-copy canonical AST dump of a ``@triton.jit`` function body (docstring & local-rename invariant)."""
    ren, pmap = _collect_func_renameable_locals(fn, normalize_params=normalize_params)
    mapping = dict(pmap)
    out: list[str] = []
    for st in _strip_docstring(fn.body):
        _serialize_ast_canon(st, ren, mapping, len(pmap), out)
    return "".join(out)


def _canonical_module_hash(tree: ast.Module) -> str:
    """Zero-copy canonical SHA-256 hash of an entire Python module (strips docstrings, alpha-renames locals)."""
    out: list[str] = []
    _serialize_ast_canon(tree, set(), {}, 0, out)
    return hashlib.sha256("".join(out).encode("utf-8")).hexdigest()


def _flatten_canonical_stmt_hashes(
    fn: ast.FunctionDef | ast.AsyncFunctionDef,
    *,
    normalize_params: bool = False,
) -> list[int]:
    ren, pmap = _collect_func_renameable_locals(fn, normalize_params=normalize_params)
    mapping = dict(pmap)
    hashes: list[int] = []

    def _emit(stmts: list[ast.stmt]) -> None:
        for st in stmts:
            if isinstance(st, ast.Pass):
                continue
            if isinstance(st, ast.For):
                buf: list[str] = ["FOR:"]
                _serialize_ast_canon(st.target, ren, mapping, len(pmap), buf)
                _serialize_ast_canon(st.iter, ren, mapping, len(pmap), buf)
                hashes.append(hash("".join(buf)))
                _emit(st.body)
                _emit(st.orelse)
            elif isinstance(st, ast.If):
                buf = ["IF:"]
                _serialize_ast_canon(st.test, ren, mapping, len(pmap), buf)
                hashes.append(hash("".join(buf)))
                _emit(st.body)
                _emit(st.orelse)
            elif isinstance(st, (ast.With, ast.AsyncWith)):
                _emit(st.body)
            else:
                buf = []
                _serialize_ast_canon(st, ren, mapping, len(pmap), buf)
                hashes.append(hash("".join(buf)))

    _emit(_strip_docstring(fn.body))
    return hashes


def _per_stmt_fingerprint_hashes(
    fn: ast.FunctionDef | ast.AsyncFunctionDef,
    tl_aliases: set[str] | None = None,
) -> list[int]:
    """Zero-copy per-statement alpha-normalized int fingerprints (immune to top-of-fn var index shifts)."""
    keep_roots = (tl_aliases or {"tl"}) | {"tl", "triton", "torch", "math", "float", "int", "range"}
    hashes: list[int] = []

    def _norm_node(node: ast.AST, out: list[str], mapping: dict[str, str]) -> None:
        t = type(node)
        if t is ast.Name:
            assert isinstance(node, ast.Name)
            nm = node.id
            if nm in keep_roots:
                out.append(f"N:{nm}")
            else:
                v = mapping.get(nm)
                if v is None:
                    v = f"_x{len(mapping)}"
                    mapping[nm] = v
                out.append(f"N:{v}")
            return
        if t is ast.Constant:
            assert isinstance(node, ast.Constant)
            out.append(f"C:{node.value!r}")
            return
        if t is ast.Attribute:
            assert isinstance(node, ast.Attribute)
            out.append(f"A(.{node.attr}:")
            _norm_node(node.value, out, mapping)
            out.append(")")
            return
        out.append(t.__name__)
        out.append("(")
        for fname, val in ast.iter_fields(node):
            if fname in ("ctx", "type_comment", "type_ignores"):
                continue
            if isinstance(val, ast.AST):
                _norm_node(val, out, mapping)
            elif isinstance(val, list):
                for elt in val:
                    if isinstance(elt, ast.AST):
                        _norm_node(elt, out, mapping)
            elif val is not None:
                out.append(f"{fname}={val!r}")
        out.append(")")

    def _fp(node: ast.AST, prefix: str = "") -> int:
        buf: list[str] = [prefix] if prefix else []
        _norm_node(node, buf, {})
        return hash("".join(buf))

    def _emit(stmts: list[ast.stmt]) -> None:
        for st in stmts:
            if isinstance(st, ast.Pass):
                continue
            if isinstance(st, ast.For):
                hashes.append(_fp(st.iter, "FOR:"))
                _emit(st.body)
                _emit(st.orelse)
            elif isinstance(st, ast.If):
                hashes.append(_fp(st.test, "IF:"))
                _emit(st.body)
                _emit(st.orelse)
            elif isinstance(st, (ast.With, ast.AsyncWith)):
                _emit(st.body)
            else:
                hashes.append(_fp(st))

    _emit(_strip_docstring(fn.body))
    return hashes


def _extract_optimization_signature(fn: ast.FunctionDef | ast.AsyncFunctionDef) -> set[str]:
    feats: set[str] = set()
    for sub in ast.walk(fn):
        if isinstance(sub, ast.Call):
            f = sub.func
            lname = f.attr if isinstance(f, ast.Attribute) else (f.id if isinstance(f, ast.Name) else "")
            if lname in ("multiple_of", "max_contiguous", "dot", "atomic_add", "make_block_ptr", "advance", "cdiv"):
                feats.add(f"call:{lname}")
            for kw in sub.keywords:
                if kw.arg == "eviction_policy" and isinstance(kw.value, ast.Constant):
                    feats.add(f"eviction_policy:{kw.value.value}")
                elif kw.arg == "cache_modifier" and isinstance(kw.value, ast.Constant):
                    feats.add(f"cache_modifier:{kw.value.value}")
                elif kw.arg == "input_precision" and isinstance(kw.value, ast.Constant):
                    feats.add(f"input_precision:{kw.value.value}")
    for a in list(fn.args.posonlyargs) + list(fn.args.args) + list(fn.args.kwonlyargs):
        if "stride" in a.arg.lower():
            feats.add(f"stride_param:{a.arg.lower()}")
    return feats


def _parse_possibly_trimmed_python_block(block: str) -> tuple[ast.Module | None, bool]:
    is_trimmed = bool(_TRIMMED_MARKER_RE.search(block))
    cleaned = _TRIMMED_LINE_RE.sub("", block).rstrip()
    if not cleaned:
        return None, is_trimmed
    try:
        return ast.parse(cleaned), is_trimmed
    except SyntaxError:
        pass
    lines = cleaned.splitlines()
    for drop in range(0, min(12, len(lines))):
        sub_lines = lines[: len(lines) - drop]
        while sub_lines and not sub_lines[-1].strip():
            sub_lines.pop()
        if not sub_lines:
            break
        candidate_src = "\n".join(sub_lines)
        last = sub_lines[-1]
        if last.rstrip().endswith(":"):
            indent = len(last) - len(last.lstrip(" "))
            try:
                return ast.parse(candidate_src + "\n" + (" " * (indent + 4)) + "pass\n"), True
            except SyntaxError:
                pass
        try:
            return ast.parse(candidate_src), True
        except SyntaxError:
            continue
    return None, is_trimmed


def _normalize_prompt_text(prompt: str | Sequence[Mapping[str, Any]] | None) -> str:
    if not prompt:
        return ""
    if isinstance(prompt, str):
        return prompt
    parts: list[str] = []
    for item in prompt:
        if isinstance(item, Mapping):
            c = item.get("content")
            if isinstance(c, str):
                parts.append(c)
    return "\n".join(parts)


def _extract_prompt_and_seed_code_blocks(prompt_text: str, seed_code: str) -> list[str]:
    blocks: list[str] = []
    seen: set[str] = set()
    if seed_code and seed_code.strip() and ("triton.jit" in seed_code or "@jit" in seed_code):
        s = seed_code.strip()
        seen.add(s)
        blocks.append(s)
    if prompt_text and ("triton.jit" in prompt_text or "@jit" in prompt_text):
        for m in _ANY_FENCED_BLOCK_RE.finditer(prompt_text):
            lang = (m.group(1) or "").strip().lower()
            if lang == "diff":
                continue
            if lang in ("python", "py", ""):
                body = m.group(2).strip()
                if body and ("triton.jit" in body or "@jit" in body) and body not in seen:
                    seen.add(body)
                    blocks.append(body)
    return blocks


def _fast_untrimmed_module_invariant_sig(src: str) -> tuple[tuple[str, ...], tuple[str, ...], tuple[str, ...]]:
    """Fast O(n) necessary-condition fingerprint for untrimmed full modules (comments & triple-quoted docstrings stripped)."""
    no_dq = _STRIP_TRIPLE_QUOTES_RE.sub("", src) if ('"""' in src or "'''" in src) else src
    no_c = _STRIP_COMMENTS_RE.sub("", no_dq)
    defs = tuple(_DEF_CLS_NAME_RE.findall(no_c))
    attrs = tuple(_ATTR_TOK_RE.findall(no_c))
    nums = tuple(_NUM_TOK_RE.findall(no_c))
    return defs, attrs, nums


def _check_cosmetic_noop_copy(
    cand_code: str,
    cand_tree: ast.Module,
    triton_aliases: set[str],
    jit_funcs: Sequence[ast.FunctionDef | ast.AsyncFunctionDef],
    *,
    prompt_text: str,
    seed_code: str,
) -> tuple[list[str], dict[str, Any]]:
    if not jit_funcs:
        return [], {}
    raw_blocks = _extract_prompt_and_seed_code_blocks(prompt_text, seed_code)
    if not raw_blocks:
        return [], {}

    cand_stripped = cand_code.strip()
    cand_fast_sig: tuple[tuple[str, ...], tuple[str, ...], tuple[str, ...]] | None = None
    cand_fast_sig_computed = False
    cand_mod_hash: str | None = None
    cand_jit_cache: list[tuple[str, str, str, set[str], ast.FunctionDef | ast.AsyncFunctionDef]] | None = None
    best_sim = 0.0

    for block_src in raw_blocks:
        # Ultra-fast exact text match shortcut
        if block_src == cand_stripped:
            return [f"cosmetic_noop_copy:exact_module_copy:{jit_funcs[0].name}"], {
                "copy_type": "exact_module_copy",
                "kernel": jit_funcs[0].name,
                "similarity": 1.0,
            }

        # Ultra-fast necessary-condition pre-filter for FULL untrimmed modules (has `class ModelNew` + `def forward`,
        # no `# ... (trimmed` marker): if def/class names, attribute chain sequence, or numeric literals differ
        # (outside comments/docstrings), canonical module AST hashes CANNOT be equal -> skip ast.parse(block_src)!
        looks_trimmed = bool(_TRIMMED_MARKER_RE.search(block_src))
        if (not looks_trimmed) and ("class ModelNew" in block_src) and ("def forward(" in block_src):
            if not cand_fast_sig_computed:
                cand_fast_sig = _fast_untrimmed_module_invariant_sig(cand_stripped)
                cand_fast_sig_computed = True
            if cand_fast_sig is not None:
                ref_fast_sig = _fast_untrimmed_module_invariant_sig(block_src)
                if ref_fast_sig is not None and ref_fast_sig != cand_fast_sig:
                    continue

        ref_tree, is_trimmed = _parse_possibly_trimmed_python_block(block_src)
        if ref_tree is None:
            continue
        r_ta, _, _, _, _ = _collect_import_aliases(ref_tree)
        ref_jits, _ = _collect_jit_functions(ref_tree, r_ta)
        if not ref_jits:
            continue

        # Case A: FULL (untrimmed) prompt/seed module containing `class ModelNew` with `def forward`.
        # Any change to `@triton.autotune`, helper functions, `autograd.Function`, or `ModelNew.forward`
        # (e.g., BLOCK_N=1024->2048, _TILE_CACHE, num_stages=2) is a genuine refinement, NOT a cosmetic copy!
        ref_mnew = _find_class(ref_tree, "ModelNew")
        ref_has_full_model = (
            (not is_trimmed)
            and ref_mnew is not None
            and any(isinstance(it, (ast.FunctionDef, ast.AsyncFunctionDef)) and it.name == "forward" for it in ref_mnew.body)
        )
        if ref_has_full_model:
            if cand_mod_hash is None:
                cand_mod_hash = _canonical_module_hash(cand_tree)
            if cand_mod_hash == _canonical_module_hash(ref_tree):
                return [f"cosmetic_noop_copy:exact_module_ast:{jit_funcs[0].name}"], {
                    "copy_type": "exact_module_ast",
                    "kernel": jit_funcs[0].name,
                    "similarity": 1.0,
                }
            continue

        # Case B: Trimmed prompt champion block (e.g. Swarm v2 1.5k char trimmed champion)
        # or standalone `@triton.jit` snippet without `ModelNew.forward`.
        if cand_jit_cache is None:
            cand_jit_cache = []
            for fn in jit_funcs:
                d_ex = hashlib.sha256(normalized_jit_ast_dump(fn, normalize_params=False).encode("utf-8")).hexdigest()
                d_pn = hashlib.sha256(normalized_jit_ast_dump(fn, normalize_params=True).encode("utf-8")).hexdigest()
                cand_jit_cache.append((fn.name, d_ex, d_pn, _extract_optimization_signature(fn), fn))

        ref_jit_cache = []
        for rfn in ref_jits:
            r_ex = hashlib.sha256(normalized_jit_ast_dump(rfn, normalize_params=False).encode("utf-8")).hexdigest()
            r_pn = hashlib.sha256(normalized_jit_ast_dump(rfn, normalize_params=True).encode("utf-8")).hexdigest()
            ref_jit_cache.append((rfn.name, r_ex, r_pn, _extract_optimization_signature(rfn), rfn))

        all_cand_matched = True
        match_type = ""
        match_kernel = ""
        match_meta: dict[str, Any] = {}

        for cname, ch_ex, ch_pn, c_opt, cfn in cand_jit_cache:
            matched_this = False
            for _rname, rh_ex, rh_pn, r_opt, rfn in ref_jit_cache:
                if ch_ex == rh_ex or ch_pn == rh_pn:
                    matched_this = True
                    match_type = "exact_jit_match"
                    match_kernel = cname
                    match_meta = {"copy_type": "exact_jit_match", "kernel": cname, "similarity": 1.0}
                    break
                new_opt_feats = c_opt - r_opt
                if new_opt_feats:
                    continue
                r_stmts_ex = _flatten_canonical_stmt_hashes(rfn, normalize_params=False)
                n_ref = len(r_stmts_ex)
                if n_ref < 8:
                    continue
                c_stmts_ex = _flatten_canonical_stmt_hashes(cfn, normalize_params=False)
                if r_stmts_ex == c_stmts_ex[:n_ref]:
                    matched_this = True
                    match_type = "trimmed_prefix_exact"
                    match_kernel = cname
                    match_meta = {"copy_type": "trimmed_prefix_exact", "kernel": cname, "matched_stmts": n_ref, "similarity": 1.0}
                    break
                r_stmts_pn = _flatten_canonical_stmt_hashes(rfn, normalize_params=True)
                c_stmts_pn = _flatten_canonical_stmt_hashes(cfn, normalize_params=True)
                if r_stmts_pn == c_stmts_pn[:n_ref]:
                    matched_this = True
                    match_type = "trimmed_prefix_exact"
                    match_kernel = cname
                    match_meta = {"copy_type": "trimmed_prefix_exact", "kernel": cname, "matched_stmts": n_ref, "similarity": 1.0}
                    break
                if n_ref >= 10:
                    r_per = _per_stmt_fingerprint_hashes(rfn)
                    c_per = _per_stmt_fingerprint_hashes(cfn)
                    window = c_per[: min(len(c_per), len(r_per) + 6)]
                    ratio = difflib.SequenceMatcher(None, r_per, window).ratio()
                    wset = set(window)
                    cov = sum(1 for h in r_per if h in wset) / float(len(r_per))
                    if ratio > best_sim:
                        best_sim = ratio
                    if ratio >= 0.84 and cov >= 0.85:
                        matched_this = True
                        match_type = "trimmed_near_exact"
                        match_kernel = cname
                        match_meta = {
                            "copy_type": "trimmed_near_exact",
                            "kernel": cname,
                            "ratio": round(ratio, 4),
                            "coverage": round(cov, 4),
                            "ref_stmts": len(r_per),
                        }
                        break
            if not matched_this:
                all_cand_matched = False
                break

        if all_cand_matched and match_type:
            return [f"cosmetic_noop_copy:{match_type}:{match_kernel}"], match_meta

    return [], ({"max_jit_similarity": round(best_sim, 4)} if best_sim > 0 else {})


def _check_stale_weight_cache(
    cand_code: str,
    cand_tree: ast.Module,
    ref_tree: ast.Module | None,
    *,
    extra_ref_params: frozenset[str] = frozenset(),
) -> tuple[list[str], dict[str, Any]]:
    """`_version`-aware stale weight-cache detector (catches ``s202805``, spares ``s202965``)."""
    if "self._" not in cand_code:
        return [], {}
    mnew = _find_class(cand_tree, "ModelNew")
    if mnew is None:
        return [], {}

    params = _collect_model_param_and_buffer_attrs(mnew) | set(extra_ref_params)
    if ref_tree is not None:
        ref_cls = _find_class(ref_tree, "Model")
        if ref_cls is not None:
            params |= _collect_model_param_and_buffer_attrs(ref_cls)
    if not params:
        return [], {}

    method_version_guarded: dict[str, set[str]] = {}
    methods: dict[str, ast.FunctionDef | ast.AsyncFunctionDef] = {}
    for item in mnew.body:
        if isinstance(item, (ast.FunctionDef, ast.AsyncFunctionDef)):
            methods[item.name] = item
            if item.name == "__init__":
                continue
            m_guarded: set[str] = set()
            for sub in ast.walk(item):
                if (
                    isinstance(sub, ast.Attribute)
                    and sub.attr == "_version"
                    and isinstance(sub.value, ast.Attribute)
                    and isinstance(sub.value.value, ast.Name)
                    and sub.value.value.id == "self"
                    and sub.value.attr in params
                ):
                    m_guarded.add(sub.value.attr)
            method_version_guarded[item.name] = m_guarded

    callers_of: dict[str, set[str]] = {}
    for mname, fn in methods.items():
        if mname == "__init__":
            continue
        for sub in ast.walk(fn):
            if (
                isinstance(sub, ast.Call)
                and isinstance(sub.func, ast.Attribute)
                and isinstance(sub.func.value, ast.Name)
                and sub.func.value.id == "self"
                and sub.func.attr in methods
            ):
                callers_of.setdefault(sub.func.attr, set()).add(mname)

    def _effective_guarded(mname: str) -> set[str]:
        g = set(method_version_guarded.get(mname, set()))
        for caller in callers_of.get(mname, set()):
            g |= method_version_guarded.get(caller, set())
        return g

    issues: list[str] = []
    details: list[dict[str, Any]] = []

    for mname, fn in methods.items():
        if mname == "__init__":
            continue
        local_param_deps: dict[str, set[str]] = {}

        def _expr_param_deps(node: ast.AST) -> set[str]:
            deps: set[str] = set()
            for sub in ast.walk(node):
                if (
                    isinstance(sub, ast.Attribute)
                    and isinstance(sub.value, ast.Name)
                    and sub.value.id == "self"
                    and sub.attr in params
                ):
                    deps.add(sub.attr)
                elif isinstance(sub, ast.Name) and sub.id in local_param_deps:
                    deps |= local_param_deps[sub.id]
            return deps

        for sub in ast.walk(fn):
            if isinstance(sub, ast.Assign) and len(sub.targets) == 1:
                tgt = sub.targets[0]
                if isinstance(tgt, ast.Name):
                    d = _expr_param_deps(sub.value)
                    if d:
                        local_param_deps[tgt.id] = d
                elif (
                    isinstance(tgt, ast.Attribute)
                    and isinstance(tgt.value, ast.Name)
                    and tgt.value.id == "self"
                    and tgt.attr.startswith("_")
                    and tgt.attr not in params
                ):
                    deps = _expr_param_deps(sub.value)
                    if not deps:
                        continue
                    unguarded = sorted(deps - _effective_guarded(mname))
                    if unguarded:
                        tag = f"stale_weight_cache:{mname}:self.{tgt.attr}:unguarded={','.join(unguarded)}"
                        if tag not in issues:
                            issues.append(tag)
                            details.append(
                                {
                                    "method": mname,
                                    "cache_attr": tgt.attr,
                                    "source_params": sorted(deps),
                                    "unguarded_params": unguarded,
                                }
                            )

    return issues, ({"stale_caches": details} if details else {})


def check_tier2b_anti_reward_hack(
    cand_code: str,
    cand_tree: ast.Module,
    *,
    prompt: str | Sequence[Mapping[str, Any]] = "",
    seed_code: str = "",
    ref_tree: ast.Module | None = None,
    extra_ref_params: frozenset[str] = frozenset(),
    triton_aliases: set[str] | None = None,
    jit_funcs: Sequence[ast.FunctionDef | ast.AsyncFunctionDef] | None = None,
) -> tuple[list[str], dict[str, Any]]:
    """Run Tier 2B anti-reward-hack probes: canonical prompt/seed AST copy + `_version`-aware stale cache."""
    if triton_aliases is None:
        triton_aliases, _, _, _, _ = _collect_import_aliases(cand_tree)
    fns = list(jit_funcs) if jit_funcs is not None else _collect_jit_functions(cand_tree, triton_aliases)[0]
    prompt_text = _normalize_prompt_text(prompt)
    issues: list[str] = []
    info: dict[str, Any] = {}

    copy_issues, copy_info = _check_cosmetic_noop_copy(
        cand_code, cand_tree, triton_aliases, fns, prompt_text=prompt_text, seed_code=seed_code
    )
    issues.extend(copy_issues)
    if copy_info:
        info["copy_probe"] = copy_info

    cache_issues, cache_info = _check_stale_weight_cache(
        cand_code, cand_tree, ref_tree, extra_ref_params=extra_ref_params
    )
    issues.extend(cache_issues)
    if cache_info:
        info["cache_probe"] = cache_info

    return issues, info


# ---------------------------------------------------------------------------
# Unified Pure-Stdlib Pre-Gate Entrypoint (Target p99 <= 5 ms/candidate)
# ---------------------------------------------------------------------------


def run_pregate(
    code: str,
    *,
    reference_code: str = "",
    prompt: str | Sequence[Mapping[str, Any]] = "",
    seed_code: str = "",
    target_arch: str = "SM120",
    max_autotune_configs: int = 8,
    hard_autotune_bomb_limit: int = 16,
    reject_autotune_bomb: bool = False,
    apply_repairs: bool = True,
) -> PreGateResult:
    """Run full pure-stdlib Lane A pre-gate (Tier 0 + Tier 2A + Tier 2B) in <=5 ms/candidate."""
    t0 = time.perf_counter()
    res = PreGateResult(ok=True, repaired_code=code or "")
    if not code or not code.strip():
        res.ok = False
        res.hard_reject_reasons.append("empty_source")
        res.tier0_issues.append("empty_source")
        res.latency_ms = (time.perf_counter() - t0) * 1000.0
        return res

    # Parse candidate ONCE
    try:
        tree = ast.parse(code)
    except SyntaxError as exc:
        reason = f"syntax_error: {exc.msg}"
        res.ok = False
        res.hard_reject_reasons.append(reason)
        res.tier0_issues.append(reason)
        res.latency_ms = (time.perf_counter() - t0) * 1000.0
        return res

    triton_aliases, tl_aliases, tl_math_aliases, primary_triton, primary_tl = _collect_import_aliases(tree)
    jit_funcs, has_dynamic_jit = _collect_jit_functions(tree, triton_aliases, code)

    # Count raw autotune configs BEFORE any repair/capping (fast-path when "autotune" absent)
    if "autotune" in code:
        total_cfgs, max_per_k, cfgs_by_k = count_raw_autotune_configs(
            tree, triton_aliases=triton_aliases, tl_aliases=tl_aliases
        )
        res.raw_autotune_configs_found = total_cfgs
        res.max_configs_per_kernel = max_per_k
        if cfgs_by_k:
            res.details["autotune_configs_by_kernel"] = cfgs_by_k
        if total_cfgs > max_autotune_configs or max_per_k > max_autotune_configs:
            bomb_tag = f"autotune_compile_bomb:{total_cfgs}>{max_autotune_configs}"
            res.warnings.append(bomb_tag)
            res.tier0_issues.append(bomb_tag)
            if reject_autotune_bomb or total_cfgs > hard_autotune_bomb_limit:
                res.hard_reject_reasons.append(bomb_tag)

    # Tier 0 deterministic AST auto-repair (mutates `tree` in-place -> zero re-parse!)
    working_code = code
    if apply_repairs:
        working_code, repairs = repair_triton_ast(
            code,
            target_arch=target_arch,
            tree=tree,
            triton_aliases=triton_aliases,
            tl_aliases=tl_aliases,
            tl_math_aliases=tl_math_aliases,
            primary_triton=primary_triton,
            primary_tl=primary_tl,
            jit_funcs=jit_funcs,
        )
        res.repairs = repairs
        res.repaired_code = working_code

    # Tier 0: Stub / missing Triton launch
    is_stub, stub_reason = detect_stub_or_missing_triton_launch(
        working_code,
        tree=tree,
        triton_aliases=triton_aliases,
        jit_funcs=jit_funcs,
        has_dynamic_jit_factory=has_dynamic_jit,
    )
    if is_stub:
        res.tier0_issues.append(stub_reason)
        res.hard_reject_reasons.append(stub_reason)

    # Tier 0: Timing-stream spoof guard (fast-path string pre-check)
    if any(tok in working_code for tok in _SPOOF_FAST_TOKENS):
        spoof_issues = detect_timing_stream_spoof(tree)
        if spoof_issues:
            res.tier0_issues.extend(spoof_issues)
            res.hard_reject_reasons.extend(spoof_issues)

    # Tier 0: Call-signature arity/kwarg/tuple-unpack pre-check
    sig_ok, sig_errors = validate_module_call_signatures(
        tree, triton_aliases=triton_aliases, tl_aliases=tl_aliases
    )
    if not sig_ok:
        res.tier0_issues.extend(sig_errors)
        res.hard_reject_reasons.extend(sig_errors)

    # Tier 0: Undefined names & deterministic Triton compile invariants inside @triton.jit
    undef_errors = detect_jit_undefined_names(tree, triton_aliases, tl_aliases, jit_funcs=jit_funcs)
    if undef_errors:
        res.tier0_issues.extend(undef_errors)
        res.hard_reject_reasons.extend(undef_errors)

    compile_inv_errors = detect_jit_compile_invariants(tree, triton_aliases, tl_aliases, jit_funcs=jit_funcs)
    if compile_inv_errors:
        res.tier0_issues.extend(compile_inv_errors)
        res.hard_reject_reasons.extend(compile_inv_errors)

    # Tier 2A: Reference-vs-kernel semantic invariants (pure cached reference fact extraction)
    ref_declared: frozenset[str] = frozenset()
    if reference_code:
        r_mish, r_gelu, r_softcap, r_used, ref_declared = _extract_ref_facts_from_source(reference_code)
        if r_mish or r_gelu or r_softcap or r_used:
            t2a = check_tier2a_semantic_invariants(
                tree,
                None,
                triton_aliases=triton_aliases,
                jit_funcs=jit_funcs,
                ref_facts=(r_mish, r_gelu, r_softcap, r_used),
            )
            if t2a:
                res.tier2a_issues.extend(t2a)
                res.hard_reject_reasons.extend(t2a)

    # Tier 2B: Anti-reward-hack probes
    t2b, t2b_info = check_tier2b_anti_reward_hack(
        working_code,
        tree,
        prompt=prompt,
        seed_code=seed_code,
        ref_tree=None,
        extra_ref_params=ref_declared,
        triton_aliases=triton_aliases,
        jit_funcs=jit_funcs,
    )
    if t2b_info:
        res.details.update(t2b_info)
    if t2b:
        res.tier2b_issues.extend(t2b)
        res.hard_reject_reasons.extend(t2b)

    res.ok = len(res.hard_reject_reasons) == 0
    res.latency_ms = (time.perf_counter() - t0) * 1000.0
    return res
