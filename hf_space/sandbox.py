"""Four-layer defense-in-depth execution sandbox for untrusted RLVR advantage code.

Designed for the public Hugging Face Space (`hf_space/app.py`) so pasted user snippets
NEVER execute via raw `exec()` inside the Gradio server process:

  Layer 1 — Input Bounds & Strict AST Allowlist:
      Enforces max line/char bounds, forbids imports, `while`, classes, `try`/`with`,
      dunder identifiers/attributes (`__*__`), dangerous builtins (`open`, `eval`,
      `exec`, `getattr`, `type`, ...), and arbitrary attribute traversal.
  Layer 2 — Static `rl_audit.ast_loo_gate.audit_source()` Analysis:
      Runs before any execution to surface `RL-AST-001`..`RL-AST-005` findings in <5 ms.
  Layer 3 — Isolated Spawned Subprocess with OS `resource.setrlimit` Caps & Scrubbed Env:
      Spawns a clean Python worker subprocess (`subprocess.run`) communicating strictly
      via JSON over stdin/stdout (zero `pickle` surface, zero inherited secret env vars),
      applying `RLIMIT_CPU`, `RLIMIT_AS`, `RLIMIT_FSIZE=(0, 0)`, hard parent wall-clock
      timeout kill, and a minimal frozen `__builtins__` exposing only safe math helpers.
  Layer 4 — Exact `rl_audit` Engines:
      Runs `rl_audit.curl_probe.probe_estimator` and (optionally)
      `rl_audit.quant_voronoi.run_quant_voronoi_audit`, returning pure JSON dicts.
"""

from __future__ import annotations

import ast
import json
import math
import os
import resource
import subprocess
import sys
import types
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

# Ensure repo root is importable when launched from `hf_space/` or as a worker script
_THIS_FILE = Path(__file__).resolve()
_REPO_ROOT = _THIS_FILE.parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from rl_audit.ast_loo_gate import audit_source
from rl_audit.curl_probe import probe_estimator
from rl_audit.fixes import (
    exact_sr_bf16_expectation,
    exclusive_loo_advantages,
    keyed_sr_fp32_to_bf16,
    thm_e13_budget_gate,
    thm_e9_length_advantages,
)
from rl_audit.quant_voronoi import rn_bf16, run_quant_voronoi_audit


MAX_CODE_LINES = 30
MAX_CODE_CHARS = 2048
DEFAULT_CPU_LIMIT_S = 2
DEFAULT_WALL_TIMEOUT_S = 2.5
DEFAULT_MEM_LIMIT_BYTES = 512 * 1024 * 1024  # 512 MiB virtual address ceiling

BLOCKED_NAMES: frozenset[str] = frozenset(
    {
        "eval",
        "exec",
        "compile",
        "open",
        "getattr",
        "setattr",
        "delattr",
        "hasattr",
        "globals",
        "locals",
        "vars",
        "dir",
        "type",
        "breakpoint",
        "input",
        "memoryview",
        "object",
        "super",
        "classmethod",
        "staticmethod",
        "property",
        "__import__",
        "__builtins__",
        "__loader__",
        "__spec__",
        "help",
        "exit",
        "quit",
        "copyright",
        "credits",
        "license",
        "format",
        "format_map",
    }
)

SAFE_MATH_ATTRS: frozenset[str] = frozenset(
    {
        "sqrt",
        "exp",
        "expm1",
        "log",
        "log1p",
        "log2",
        "log10",
        "fabs",
        "floor",
        "ceil",
        "isfinite",
        "isnan",
        "isinf",
        "copysign",
        "pow",
        "sin",
        "cos",
        "tan",
        "tanh",
        "erf",
        "pi",
        "e",
        "inf",
        "nan",
    }
)

SAFE_LIST_METHODS: frozenset[str] = frozenset({"append", "extend", "copy"})

# Explicit deny-by-default AST node allowlist
ALLOWED_AST_NODES: tuple[type[ast.AST], ...] = (
    ast.Module,
    ast.FunctionDef,
    ast.arguments,
    ast.arg,
    ast.Return,
    ast.Assign,
    ast.AugAssign,
    ast.AnnAssign,
    ast.For,
    ast.If,
    ast.Break,
    ast.Continue,
    ast.Pass,
    ast.Expr,
    ast.BoolOp,
    ast.BinOp,
    ast.UnaryOp,
    ast.IfExp,
    ast.Compare,
    ast.Call,
    ast.keyword,
    ast.Constant,
    ast.Attribute,
    ast.Subscript,
    ast.Slice,
    ast.Name,
    ast.List,
    ast.Tuple,
    ast.Dict,
    ast.Set,
    ast.ListComp,
    ast.GeneratorExp,
    ast.comprehension,
    ast.Load,
    ast.Store,
    # Operators
    ast.And,
    ast.Or,
    ast.Add,
    ast.Sub,
    ast.Mult,
    ast.Div,
    ast.FloorDiv,
    ast.Mod,
    ast.Pow,
    ast.UAdd,
    ast.USub,
    ast.Not,
    ast.Eq,
    ast.NotEq,
    ast.Lt,
    ast.LtE,
    ast.Gt,
    ast.GtE,
    ast.Is,
    ast.IsNot,
    ast.In,
    ast.NotIn,
)


@dataclass(frozen=True)
class SandboxResult:
    ok: bool
    stage_failed: str | None = None
    error: str | None = None
    function_name: str | None = None
    ast_report: dict[str, Any] | None = None
    curl_report: dict[str, Any] | None = None
    quant_report: dict[str, Any] | None = None
    security_checks: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _is_simple_numeric_literal(node: ast.AST) -> bool:
    if isinstance(node, ast.Constant) and isinstance(node.value, (int, float, bool)):
        return True
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.UAdd, ast.USub)):
        return _is_simple_numeric_literal(node.operand)
    return False


def validate_code_ast(
    code: str,
    *,
    max_lines: int = MAX_CODE_LINES,
    max_chars: int = MAX_CODE_CHARS,
) -> tuple[str | None, str | None]:
    """Layer 1: Validate input bounds & strict AST allowlist.

    Returns `(function_name, None)` on success, or `(None, error_message)` on rejection.
    """
    if not isinstance(code, str) or not code.strip():
        return None, "Code input must be a non-empty Python function definition."
    if len(code) > max_chars:
        return None, f"Code exceeds maximum length ({len(code)} > {max_chars} chars)."
    lines = code.splitlines()
    if len(lines) > max_lines:
        return None, f"Code exceeds maximum line count ({len(lines)} > {max_lines} lines)."

    try:
        tree = ast.parse(code, filename="<sandbox>", mode="exec")
    except SyntaxError as exc:
        return None, f"SyntaxError on line {exc.lineno}: {exc.msg}"

    top_funcs: list[ast.FunctionDef] = []
    for stmt in tree.body:
        if isinstance(stmt, ast.FunctionDef):
            top_funcs.append(stmt)
        elif isinstance(stmt, ast.Expr) and isinstance(stmt.value, ast.Constant) and isinstance(stmt.value.value, str):
            continue
        elif isinstance(stmt, ast.Assign) and all(isinstance(t, ast.Name) for t in stmt.targets):
            if not _is_simple_numeric_literal(stmt.value):
                return None, "Only simple numeric constant assignments are permitted outside `def`."
        else:
            return (
                None,
                f"Disallowed top-level statement `{type(stmt).__name__}`. Define a single `def advantage(rewards, lengths=None):`.",
            )

    if len(top_funcs) != 1:
        return None, f"Expected exactly 1 top-level function definition, found {len(top_funcs)}."

    fn_node = top_funcs[0]
    if fn_node.decorator_list:
        return None, "Function decorators are forbidden in the sandbox."
    if fn_node.name.startswith("__") or fn_node.name.endswith("__") or fn_node.name in BLOCKED_NAMES:
        return None, f"Forbidden function name: {fn_node.name!r}."

    for node in ast.walk(tree):
        if not isinstance(node, ALLOWED_AST_NODES):
            return None, f"Blocked AST construct: `{type(node).__name__}` is not permitted in sandbox."

        if isinstance(node, ast.FunctionDef) and node is not fn_node:
            return None, "Nested function definitions are not permitted in sandbox."

        if isinstance(node, ast.Name):
            if node.id.startswith("__") or node.id.endswith("__"):
                return None, f"Blocked dunder identifier: `{node.id}`."
            if node.id in BLOCKED_NAMES:
                return None, f"Blocked builtin or identifier: `{node.id}`."

        if isinstance(node, ast.arg):
            if node.arg.startswith("__") or node.arg.endswith("__") or node.arg in BLOCKED_NAMES:
                return None, f"Blocked parameter name: `{node.arg}`."

        if isinstance(node, ast.keyword):
            if node.arg is None or node.arg.startswith("__") or node.arg.endswith("__") or node.arg in BLOCKED_NAMES:
                return None, f"Blocked keyword argument: `{node.arg}`."

        if isinstance(node, ast.Attribute):
            if node.attr.startswith("_") or node.attr in BLOCKED_NAMES:
                return None, f"Blocked attribute access: `.{node.attr}`."
            if isinstance(node.value, ast.Name) and node.value.id == "math":
                if node.attr not in SAFE_MATH_ATTRS:
                    return None, f"Blocked math attribute: `math.{node.attr}`."
            elif node.attr not in SAFE_LIST_METHODS:
                return (
                    None,
                    f"Blocked attribute access `.{node.attr}` (only `math.*` and list `.append/.extend/.copy` allowed).",
                )

        if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Pow):
            if isinstance(node.right, ast.Constant) and isinstance(node.right.value, (int, float)):
                if abs(node.right.value) > 64:
                    return None, f"Exponent magnitude {node.right.value} exceeds sandbox limit (64)."

    return fn_node.name, None


def _make_safe_math_proxy() -> types.SimpleNamespace:
    return types.SimpleNamespace(**{k: getattr(math, k) for k in SAFE_MATH_ATTRS})


def _sr16_expected_float(x: float) -> float:
    """Exact unbiased noise-averaged expectation E_ξ[SR(x)] = x (Lean `W4_1d_KeyedSRZeroCurl`)."""
    return float(x)


def _bounded_range(*args: Any) -> range:
    r = range(*args)
    if len(r) > 4096:
        raise ValueError(f"range() length {len(r)} exceeds sandbox bound (4096).")
    return r


def _run_worker_from_stdin() -> int:
    """Isolated child-process entrypoint (`python3 sandbox.py --worker`)."""
    req = json.loads(sys.stdin.read())
    code: str = req["code"]
    fn_name: str = req["fn_name"]
    reward_regime: str = req.get("reward_regime", "graded")
    dtype: str | None = req.get("dtype")
    cpu_limit_s: int = int(req.get("cpu_limit_s", DEFAULT_CPU_LIMIT_S))
    mem_limit_bytes: int = int(req.get("mem_limit_bytes", DEFAULT_MEM_LIMIT_BYTES))

    # Re-validate Layer 1 inside worker (defense-in-depth)
    chk_name, chk_err = validate_code_ast(code)
    if chk_err is not None or chk_name != fn_name:
        print(json.dumps({"ok": False, "stage": "layer1_ast_allowlist", "error": chk_err or "AST mismatch"}))
        return 0

    try:
        # Enforce OS-level CPU, file-write (0 bytes), and address-space limits
        resource.setrlimit(resource.RLIMIT_CPU, (cpu_limit_s, cpu_limit_s))
        resource.setrlimit(resource.RLIMIT_FSIZE, (0, 0))
        try:
            _, hard_as = resource.getrlimit(resource.RLIMIT_AS)
            target_as = mem_limit_bytes
            if hard_as != resource.RLIM_INFINITY and target_as > hard_as:
                target_as = hard_as
            resource.setrlimit(
                resource.RLIMIT_AS,
                (target_as, hard_as if hard_as != resource.RLIM_INFINITY else target_as),
            )
        except (OSError, ValueError):
            pass

        safe_builtins: dict[str, Any] = {
            "abs": abs,
            "all": all,
            "any": any,
            "bool": bool,
            "enumerate": enumerate,
            "float": float,
            "int": int,
            "len": len,
            "list": list,
            "max": max,
            "min": min,
            "range": _bounded_range,
            "round": round,
            "sorted": sorted,
            "sum": sum,
            "tuple": tuple,
            "zip": zip,
            "True": True,
            "False": False,
            "None": None,
        }

        sandbox_globals: dict[str, Any] = {
            "__builtins__": safe_builtins,
            "math": _make_safe_math_proxy(),
            "rn_bf16": lambda x: float(rn_bf16(float(x))),
            "keyed_sr_fp32_to_bf16": keyed_sr_fp32_to_bf16,
            "sr16_expected": _sr16_expected_float,
            "exclusive_loo_advantages": exclusive_loo_advantages,
            "thm_e9_length_advantages": thm_e9_length_advantages,
            "thm_e13_budget_gate": thm_e13_budget_gate,
        }

        compiled = compile(code, "<sandbox>", "exec")
        exec(compiled, sandbox_globals, sandbox_globals)  # noqa: S102 — strictly AST-allowlisted & OS-rlimited
        fn = sandbox_globals.get(fn_name)
        if not callable(fn):
            print(json.dumps({"ok": False, "stage": "layer3_exec", "error": f"Function {fn_name!r} was not defined."}))
            return 0

        probe_out = fn([0.0, 1.0, 3.0])
        if not isinstance(probe_out, (list, tuple)) or len(probe_out) != 3:
            print(
                json.dumps(
                    {
                        "ok": False,
                        "stage": "layer3_exec",
                        "error": f"`{fn_name}(rewards)` must return a list/tuple of floats matching `len(rewards)`.",
                    }
                )
            )
            return 0

        curl_rep = probe_estimator(fn, name=fn_name, reward_regime=reward_regime)
        quant_rep = None
        if dtype and dtype.lower() != "none":
            quant_rep = run_quant_voronoi_audit(dtype=dtype, reward_regime=reward_regime).to_dict()

        print(
            json.dumps(
                {
                    "ok": True,
                    "curl_report": curl_rep.to_dict(),
                    "quant_report": quant_rep,
                }
            )
        )
        return 0
    except MemoryError:
        print(json.dumps({"ok": False, "stage": "layer3_rlimit", "error": "Execution exceeded sandbox memory limit."}))
        return 0
    except Exception as exc:
        print(json.dumps({"ok": False, "stage": "layer3_exec", "error": f"{type(exc).__name__}: {exc}"}))
        return 0


def run_sandboxed_audit(
    code: str,
    *,
    reward_regime: str = "graded",
    dtype: str | None = None,
    cpu_limit_s: int = DEFAULT_CPU_LIMIT_S,
    wall_timeout_s: float = DEFAULT_WALL_TIMEOUT_S,
    mem_limit_bytes: int = DEFAULT_MEM_LIMIT_BYTES,
) -> SandboxResult:
    """Execute the complete 4-layer sandboxed audit pipeline on untrusted Python code."""
    checks: list[str] = []

    # Layer 1: Input bounds & strict AST allowlist
    fn_name, err = validate_code_ast(code)
    if err is not None or fn_name is None:
        return SandboxResult(
            ok=False,
            stage_failed="layer1_ast_allowlist",
            error=err or "AST validation failed.",
            security_checks=["Layer 1 AST Allowlist: REJECTED"],
        )
    checks.append(f"Layer 1 AST Allowlist: PASS (fn={fn_name})")

    # Layer 2: Static rl_audit.ast_loo_gate BEFORE any execution
    ast_rep = audit_source(code, file_label="<hf_space_input>", func_name=fn_name)
    ast_dict = ast_rep.to_dict()
    checks.append(
        f"Layer 2 Static AST Gate: {len(ast_rep.findings)} finding(s) "
        f"({'BLOCKING' if ast_rep.blocking else 'CLEAN'})"
    )

    # Layer 3 & 4: Clean subprocess worker with scrubbed env, OS rlimits & hard wall timeout
    worker_req = json.dumps(
        {
            "code": code,
            "fn_name": fn_name,
            "reward_regime": reward_regime,
            "dtype": dtype,
            "cpu_limit_s": cpu_limit_s,
            "mem_limit_bytes": mem_limit_bytes,
        }
    )
    clean_env = {
        "PATH": os.environ.get("PATH", "/usr/bin:/bin"),
        "PYTHONDONTWRITEBYTECODE": "1",
        "PYTHONNOUSERSITE": "1",
        "PYTHONPATH": str(_REPO_ROOT),
    }

    try:
        proc = subprocess.run(
            [sys.executable, str(_THIS_FILE), "--worker"],
            input=worker_req,
            capture_output=True,
            text=True,
            timeout=wall_timeout_s,
            env=clean_env,
            check=False,
        )
    except subprocess.TimeoutExpired:
        return SandboxResult(
            ok=False,
            stage_failed="layer3_timeout",
            error=f"Execution exceeded wall-clock timeout ({wall_timeout_s:.1f}s) and was killed.",
            function_name=fn_name,
            ast_report=ast_dict,
            security_checks=checks + ["Layer 3 Subprocess rlimit: KILLED (timeout)"],
        )

    if proc.returncode != 0 or not proc.stdout.strip():
        return SandboxResult(
            ok=False,
            stage_failed="layer3_rlimit",
            error=f"Sandbox worker terminated abnormally (exitcode={proc.returncode}; likely CPU or memory limit).",
            function_name=fn_name,
            ast_report=ast_dict,
            security_checks=checks + [f"Layer 3 Subprocess rlimit: TERMINATED (exit={proc.returncode})"],
        )

    try:
        payload = json.loads(proc.stdout)
    except json.JSONDecodeError:
        return SandboxResult(
            ok=False,
            stage_failed="layer3_exec",
            error="Sandbox worker produced malformed JSON output.",
            function_name=fn_name,
            ast_report=ast_dict,
            security_checks=checks + ["Layer 3 Subprocess exec: INVALID OUTPUT"],
        )

    if not payload.get("ok"):
        return SandboxResult(
            ok=False,
            stage_failed=payload.get("stage", "layer3_exec"),
            error=payload.get("error", "Unknown execution error."),
            function_name=fn_name,
            ast_report=ast_dict,
            security_checks=checks + ["Layer 3 Subprocess exec: ERROR"],
        )

    checks.append("Layer 3 Isolated Subprocess rlimit: PASS")
    checks.append("Layer 4 rl_audit CurlProbe & QuantVoronoi: COMPLETE")

    return SandboxResult(
        ok=True,
        function_name=fn_name,
        ast_report=ast_dict,
        curl_report=payload["curl_report"],
        quant_report=payload.get("quant_report"),
        security_checks=checks,
    )


if __name__ == "__main__":
    if len(sys.argv) == 2 and sys.argv[1] == "--worker":
        raise SystemExit(_run_worker_from_stdin())
