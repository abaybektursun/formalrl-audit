"""Pure-stdlib Python AST static analyzer (`ast-loo-gate`) for production RLVR & Triton bugs.

Catches five classes of real bugs previously discovered in frontier post-training stacks:
  - `RL-AST-001`: Self-inclusive group mean/std division without `normalize_std=False` guard
                  (Ref: W4_2a Graded GRPO Contact Form; live BUG-4 in `r3_sspo_switcher.py`).
  - `RL-AST-002`: `(total - self)` total-minus-self catastrophic cancellation in LOO baselines
                  instead of exclusive prefix/suffix sums (Ref: THM-E9 Cor 6 / THM-E1 FP Thm 1.1).
  - `RL-AST-003`: `round(..., k)` applied to advantages (breaks zero-sum & injects curl;
                  Ref: W4_1b / W4_1c).
  - `RL-AST-004`: Uncompensated `p * (log_p - log_q)` / `pt * (lt - mix)` JSD/RKL log-subtraction
                  without Bregman compensation (Ref: THM-D1 Thm 5a; live BUG-3).
  - `RL-AST-005`: Missing `tl.where` mask guards on `tl.max`/`tl.sum(tl.exp(...))` or `0.0 * (-inf)` /
                  unmasked multiplicative NaN traps in Triton kernels (Ref: THM-A8 item 7; live BUG-5).
"""

from __future__ import annotations

import ast
from dataclasses import asdict, dataclass
from pathlib import Path
import re
from typing import Any

__all__ = [
    "AstFinding",
    "AstGateReport",
    "audit_source",
    "audit_file",
    "parse_target_spec",
]

_ADV_IDENT_RE = re.compile(r"(adv|advantage|reward|ret|score|loo|grpo)", re.IGNORECASE)
_TOTAL_IDENT_RE = re.compile(r"^(total|r_sum|sum_r|reward_sum|tot|s_all|group_sum|all_sum)$", re.IGNORECASE)
_STD_IDENT_RE = re.compile(r"(^std$|^sd$|_std$|^sigma$|^r_std$|^adv_std$|^group_std$)", re.IGNORECASE)
_PROB_IDENT_RE = re.compile(r"^(p|pt|ps|q|p_block|prob|probs|p_t|p_s)$", re.IGNORECASE)
_LOG_IDENT_RE = re.compile(r"(^l[tsqpm]?$|^log_|_logp$|^mix$|^log_p$|^log_q$|^logp$|^logq$|^lp$|^lq$)", re.IGNORECASE)
_BREGMAN_RE = re.compile(r"(bregman|expm1|kl_div_compensated)", re.IGNORECASE)
_MASK_IDENT_RE = re.compile(r"(mask|tri_|ml_|valid|alive)", re.IGNORECASE)


@dataclass(frozen=True)
class AstFinding:
    rule_id: str
    severity: str  # "ERROR" or "WARN"
    file: str
    function: str
    line: int
    col: int
    snippet: str
    message: str
    theorem_ref: str
    fix_hint: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class AstGateReport:
    target: str
    functions_scanned: int
    findings: list[AstFinding]
    blocking: bool

    def to_dict(self) -> dict[str, Any]:
        return {
            "target": self.target,
            "functions_scanned": self.functions_scanned,
            "findings": [f.to_dict() for f in self.findings],
            "blocking": self.blocking,
        }


def parse_target_spec(target: str) -> tuple[Path, str | None]:
    """Parse `path/to/file.py` or `path/to/file.py::func_name`."""
    if "::" in target:
        file_part, func_name = target.rsplit("::", 1)
        return Path(file_part), func_name.strip() or None
    return Path(target), None


def _get_attr_chain(node: ast.AST) -> str:
    if isinstance(node, ast.Name):
        return node.id
    if isinstance(node, ast.Attribute):
        parent = _get_attr_chain(node.value)
        return f"{parent}.{node.attr}" if parent else node.attr
    return ""


def _names_in(node: ast.AST) -> set[str]:
    return {n.id for n in ast.walk(node) if isinstance(n, ast.Name)}


def _contains_call(node: ast.AST, suffixes: tuple[str, ...]) -> bool:
    for sub in ast.walk(node):
        if isinstance(sub, ast.Call):
            chain = _get_attr_chain(sub.func)
            if any(chain == s or chain.endswith("." + s) for s in suffixes):
                return True
    return False


def _has_normalize_std_false_default(fn: ast.FunctionDef | ast.AsyncFunctionDef) -> bool:
    """Return True iff function has `normalize_std=False` (or `norm_adv_by_std_in_grpo=False`) default."""
    args = fn.args
    # Positional/keyword args defaults align with the tail of args.args
    n_pos = len(args.args)
    n_def = len(args.defaults)
    for arg, default in zip(args.args[n_pos - n_def :], args.defaults):
        if arg.arg in ("normalize_std", "norm_adv_by_std_in_grpo", "scale_rewards"):
            if isinstance(default, ast.Constant) and default.value is False:
                return True
    # Keyword-only args
    for arg, default in zip(args.kwonlyargs, args.kw_defaults):
        if arg.arg in ("normalize_std", "norm_adv_by_std_in_grpo", "scale_rewards"):
            if isinstance(default, ast.Constant) and default.value is False:
                return True
    return False


def _is_triton_kernel(fn: ast.FunctionDef | ast.AsyncFunctionDef) -> bool:
    for dec in fn.decorator_list:
        chain = _get_attr_chain(dec.func if isinstance(dec, ast.Call) else dec)
        if "triton.jit" in chain or "triton.autotune" in chain or chain.endswith(".jit"):
            return True
    # Also detect Triton helper functions that invoke `tl.*`
    for sub in ast.walk(fn):
        if isinstance(sub, ast.Attribute) and isinstance(sub.value, ast.Name) and sub.value.id == "tl":
            return True
    return False


def _is_inside_tl_where(target: ast.AST, parents: dict[ast.AST, ast.AST]) -> bool:
    cur: ast.AST | None = target
    while cur is not None:
        parent = parents.get(cur)
        if isinstance(parent, ast.Call) and _get_attr_chain(parent.func) == "tl.where":
            return True
        cur = parent
    return False


def _is_neg_inf_expr(node: ast.AST) -> bool:
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.USub):
        if isinstance(node.operand, ast.Call):
            if _get_attr_chain(node.operand.func) == "float" and node.operand.args:
                arg0 = node.operand.args[0]
                if isinstance(arg0, ast.Constant) and str(arg0.value).lower() == "inf":
                    return True
        if isinstance(node.operand, ast.Attribute) and node.operand.attr == "inf":
            return True
        if isinstance(node.operand, ast.Name) and node.operand.id.lower() == "inf":
            return True
    if isinstance(node, ast.Call) and _get_attr_chain(node.func) == "float" and node.args:
        arg0 = node.args[0]
        if isinstance(arg0, ast.Constant) and str(arg0.value).lower() in ("-inf", "inf"):
            return True
    if isinstance(node, ast.Name) and node.id.upper() in ("NEG_INF", "NINF", "INF"):
        return True
    return False


def _is_zero_const(node: ast.AST) -> bool:
    return isinstance(node, ast.Constant) and isinstance(node.value, (int, float)) and node.value == 0


def _collect_parents(tree: ast.AST) -> dict[ast.AST, ast.AST]:
    parents: dict[ast.AST, ast.AST] = {}
    for parent in ast.walk(tree):
        for child in ast.iter_child_nodes(parent):
            parents[child] = parent
    return parents


def _line_snippet(lines: list[str], lineno: int) -> str:
    if 1 <= lineno <= len(lines):
        return lines[lineno - 1].strip()
    return ""


def _check_function(
    fn: ast.FunctionDef | ast.AsyncFunctionDef,
    file_label: str,
    lines: list[str],
    findings: list[AstFinding],
) -> None:
    fn_name = fn.name
    parents = _collect_parents(fn)
    is_triton = _is_triton_kernel(fn)
    has_std_guard = _has_normalize_std_false_default(fn)

    # Track variables assigned from sum(...), std(...)/sqrt(var), and advantage expressions
    sum_vars: set[str] = set()
    std_vars: set[str] = set()
    mean_vars: set[str] = set()
    adv_vars: set[str] = set()
    exp_or_log_vars: set[str] = set()
    has_bregman_in_fn = False

    for node in ast.walk(fn):
        if isinstance(node, ast.Call):
            chain = _get_attr_chain(node.func)
            if _BREGMAN_RE.search(chain):
                has_bregman_in_fn = True
        if isinstance(node, ast.Assign):
            targets = [t.id for t in node.targets if isinstance(t, ast.Name)]
            val = node.value
            if _contains_call(val, ("sum",)):
                sum_vars.update(targets)
            if _contains_call(val, ("std", "sqrt")):
                std_vars.update(targets)
            if _contains_call(val, ("mean",)):
                mean_vars.update(targets)
            if _contains_call(val, ("tl.exp", "exp", "tl.log", "log")):
                exp_or_log_vars.update(targets)
            for t in targets:
                if _ADV_IDENT_RE.search(t):
                    adv_vars.add(t)
                if _STD_IDENT_RE.search(t):
                    std_vars.add(t)
                if _TOTAL_IDENT_RE.search(t):
                    sum_vars.add(t)
                if t in ("L_J", "le_J"):
                    exp_or_log_vars.add(t)

    # Track whether function looks like an advantage computation
    fn_is_adv = bool(_ADV_IDENT_RE.search(fn_name)) or bool(adv_vars) or any(
        _ADV_IDENT_RE.search(a.arg) for a in fn.args.args
    )

    seen_keys: set[tuple[str, int]] = set()

    def _emit(
        rule_id: str,
        severity: str,
        node: ast.AST,
        message: str,
        theorem_ref: str,
        fix_hint: str,
    ) -> None:
        lineno = getattr(node, "lineno", fn.lineno)
        col = getattr(node, "col_offset", 0)
        key = (rule_id, lineno)
        if key in seen_keys:
            return
        seen_keys.add(key)
        findings.append(
            AstFinding(
                rule_id=rule_id,
                severity=severity,
                file=file_label,
                function=fn_name,
                line=lineno,
                col=col,
                snippet=_line_snippet(lines, lineno),
                message=message,
                theorem_ref=theorem_ref,
                fix_hint=fix_hint,
            )
        )

    for node in ast.walk(fn):
        # ------------------------------------------------------------------
        # (a) RL-AST-001: Self-inclusive group mean/std division without guard
        # ------------------------------------------------------------------
        if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Div) and fn_is_adv and not has_std_guard:
            rhs = node.right
            rhs_names = _names_in(rhs)
            rhs_is_std = (
                _contains_call(rhs, ("std", "sqrt"))
                or bool(rhs_names & std_vars)
                or any(_STD_IDENT_RE.search(n) for n in rhs_names)
            )
            lhs = node.left
            lhs_names = _names_in(lhs)
            lhs_is_centered_or_adv = (
                (isinstance(lhs, ast.BinOp) and isinstance(lhs.op, ast.Sub))
                or bool(lhs_names & adv_vars)
                or any(_ADV_IDENT_RE.search(n) for n in lhs_names)
                or bool(lhs_names & {"a", "adv", "r", "x"})
            )
            if rhs_is_std and lhs_is_centered_or_adv:
                _emit(
                    "RL-AST-001",
                    "ERROR",
                    node,
                    "Self-inclusive group std division without `normalize_std=False` default injects "
                    "Level-2 Frobenius non-integrable contact-form curl on graded rewards.",
                    "W4_2a_UniversalRegularizedGRPOContactTheorem",
                    "Set `normalize_std: bool = False` (Dr. GRPO) or use `exclusive_loo_advantages` (THM-E9 Cor 6).",
                )

        # ------------------------------------------------------------------
        # (b) RL-AST-002: (total - self) total-minus-self catastrophic cancellation
        # ------------------------------------------------------------------
        if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Sub):
            left_is_total = (
                (isinstance(node.left, ast.Name) and (node.left.id in sum_vars or bool(_TOTAL_IDENT_RE.search(node.left.id))))
                or _contains_call(node.left, ("sum",))
            )
            right_is_self = isinstance(node.right, (ast.Name, ast.Subscript))
            # Confirm it is divided by (n - 1) / (G - 1) / (len(...) - 1) or used inside LOO context
            parent = parents.get(node)
            in_loo_div = False
            if isinstance(parent, ast.BinOp) and isinstance(parent.op, ast.Div) and parent.left is node:
                if isinstance(parent.right, ast.BinOp) and isinstance(parent.right.op, ast.Sub):
                    if isinstance(parent.right.right, ast.Constant) and parent.right.right.value == 1:
                        in_loo_div = True
                elif isinstance(parent.right, ast.Name) and parent.right.id in ("denom", "n_minus_1", "g_minus_1"):
                    in_loo_div = True
            if left_is_total and right_is_self and (in_loo_div or fn_is_adv):
                # Avoid false-positive on `pref[i] + suff[i]` (which is Add, not Sub) or `r - mean`
                if not (isinstance(node.left, ast.Name) and node.left.id in mean_vars):
                    _emit(
                        "RL-AST-002",
                        "WARN",
                        node,
                        "Total-minus-self subtraction `(total - self)` leaks own reward via floating-point "
                        "catastrophic cancellation (e.g., at 1e16 scale).",
                        "THM-E9 Cor 6 / THM-E1 FP Thm 1.1",
                        "Use exclusive prefix/suffix sums (`exclusive_loo_advantages`) so baseline never reads own sample.",
                    )

        # ------------------------------------------------------------------
        # (c) RL-AST-003: round(..., k) applied to advantages
        # ------------------------------------------------------------------
        if isinstance(node, ast.Call):
            chain = _get_attr_chain(node.func)
            is_round_call = chain in ("round", "np.round", "numpy.round", "torch.round", "math.round") or chain.endswith(
                ".round"
            )
            if is_round_call:
                arg_names: set[str] = set()
                for a in node.args:
                    arg_names.update(_names_in(a))
                if isinstance(node.func, ast.Attribute):
                    arg_names.update(_names_in(node.func.value))
                touches_adv = fn_is_adv or bool(arg_names & adv_vars) or any(_ADV_IDENT_RE.search(n) for n in arg_names)
                if touches_adv:
                    _emit(
                        "RL-AST-003",
                        "ERROR",
                        node,
                        "Deterministic `round(...)` applied to advantages breaks exact zero-sum and injects "
                        "quantization curl (`dω != 0`, `ω ∧ dω != 0`).",
                        "W4_1b_BF16RTNGradedCurlObstruction / W4_1c",
                        "Remove `round(...)` on advantages (keep FP32) or use THM-H10 keyed SR (`keyed_sr_fp32_to_bf16`).",
                    )

        # ------------------------------------------------------------------
        # (d) RL-AST-004: Uncompensated p * (log_p - log_q) JSD/RKL log-subtraction
        # ------------------------------------------------------------------
        if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Mult) and not has_bregman_in_fn:
            pairs = ((node.left, node.right), (node.right, node.left))
            for prob_expr, diff_expr in pairs:
                if isinstance(diff_expr, ast.BinOp) and isinstance(diff_expr.op, ast.Sub):
                    p_names = _names_in(prob_expr)
                    d_left_names = _names_in(diff_expr.left)
                    d_right_names = _names_in(diff_expr.right)
                    prob_ok = any(_PROB_IDENT_RE.search(n) for n in p_names) or _contains_call(
                        prob_expr, ("exp", "tl.exp", "softmax")
                    )
                    log_sub_ok = (
                        (any(_LOG_IDENT_RE.search(n) for n in d_left_names) or _contains_call(diff_expr.left, ("log", "tl.log")))
                        and (
                            any(_LOG_IDENT_RE.search(n) for n in d_right_names)
                            or _contains_call(diff_expr.right, ("log", "tl.log"))
                        )
                    )
                    if prob_ok and log_sub_ok:
                        _emit(
                            "RL-AST-004",
                            "ERROR",
                            node,
                            "Uncompensated JSD/RKL log-subtraction `p * (log_p - log_q)` suffers catastrophic "
                            "cancellation (up to 78%–834,937% relative error & negative rows when p ≈ q).",
                            "THM-D1 Thm 5a (Bregman Compensation)",
                            "Replace with non-negative Bregman generator `p * phi(log_q - log_p)` using `expm1(t) - t`.",
                        )
                        break

        # ------------------------------------------------------------------
        # (e) RL-AST-005: Triton missing tl.where mask guards / 0.0 * (-inf) NaN traps
        # ------------------------------------------------------------------
        if is_triton:
            if isinstance(node, ast.Call):
                chain = _get_attr_chain(node.func)
                # (e1) Unmasked tl.max(x, ...) or tl.sum(tl.exp(...), ...)
                if chain == "tl.max" and node.args:
                    arg0 = node.args[0]
                    if not (isinstance(arg0, ast.Call) and _get_attr_chain(arg0.func) == "tl.where"):
                        # Check if arg0 is a variable that wasn't masked via tl.where directly
                        # Flag when arg0 is not explicitly guarded by tl.where (or is a raw load/expression)
                        if not isinstance(arg0, ast.Name) or not _is_tl_where_assigned(fn, arg0.id):
                            _emit(
                                "RL-AST-005",
                                "ERROR",
                                node,
                                "Triton `tl.max(...)` without `tl.where(mask, ..., -inf)` guard allows OOB/padding "
                                "lanes to corrupt max-reduction.",
                                "THM-A8 item 7 / Triton Tile-SSA Guard",
                                "Wrap operand in `tl.where(mask, x, float('-inf'))` before `tl.max`.",
                            )
                elif chain == "tl.sum" and node.args:
                    arg0 = node.args[0]
                    if isinstance(arg0, ast.Call) and _get_attr_chain(arg0.func) == "tl.exp":
                        _emit(
                            "RL-AST-005",
                            "ERROR",
                            node,
                            "Triton `tl.sum(tl.exp(...))` without `tl.where(mask, tl.exp(...), 0.0)` leaks "
                            "exp(0)=1.0 from masked lanes or NaNs from -inf.",
                            "THM-A8 item 7 / Triton Tile-SSA Guard",
                            "Wrap in `tl.sum(tl.where(mask, tl.exp(...), 0.0), axis=...)`.",
                        )
                    elif isinstance(arg0, ast.Call) and _get_attr_chain(arg0.func) == "tl.cumsum":
                        pass
                elif chain == "tl.cumsum" and node.args:
                    arg0 = node.args[0]
                    if isinstance(arg0, ast.BinOp) and isinstance(arg0.op, ast.Mult):
                        if not _is_inside_tl_where(arg0, parents):
                            _emit(
                                "RL-AST-005",
                                "ERROR",
                                node,
                                "Triton `tl.cumsum(a * b)` without `tl.where(mask, ..., 0.0)` risks `0.0 * inf = NaN` "
                                "poisoning across triangular/masked prefix scans.",
                                "THM-A8 item 7 (Mamba-2 SSD NaN Isolation)",
                                "Guard product with `tl.where(tri_mask, a * b, 0.0)` before `tl.cumsum`.",
                            )

            # (e2) Explicit 0.0 * (-inf) or unguarded multiplicative masking `mask * x` / `L_J * G_J`
            if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Mult):
                if not _is_inside_tl_where(node, parents):
                    l_zero, r_zero = _is_zero_const(node.left), _is_zero_const(node.right)
                    l_inf, r_inf = _is_neg_inf_expr(node.left), _is_neg_inf_expr(node.right)
                    if (l_zero and r_inf) or (r_zero and l_inf):
                        _emit(
                            "RL-AST-005",
                            "ERROR",
                            node,
                            "Explicit `0.0 * (-inf)` produces IEEE-754 `NaN` in Triton kernel.",
                            "THM-A8 item 7",
                            "Use select-based `tl.where(mask, val, 0.0)` instead of multiplicative masking.",
                        )
                    else:
                        lnames = _names_in(node.left)
                        rnames = _names_in(node.right)
                        # Multiplicative masking of exp/log/SSD decay variable without tl.where
                        left_is_mask_cast = any(_MASK_IDENT_RE.search(n) for n in lnames)
                        right_is_mask_cast = any(_MASK_IDENT_RE.search(n) for n in rnames)
                        touches_exp_decay = bool((lnames | rnames) & exp_or_log_vars) or _contains_call(
                            node, ("tl.exp", "tl.log")
                        )
                        if (left_is_mask_cast or right_is_mask_cast) and touches_exp_decay:
                            _emit(
                                "RL-AST-005",
                                "ERROR",
                                node,
                                "Multiplicative mask on `exp`/`log` tensor without `tl.where` creates `0.0 * inf = NaN` trap.",
                                "THM-A8 item 7",
                                "Replace `mask * expr` with `tl.where(mask, expr, 0.0)`.",
                            )
                        elif bool((lnames | rnames) & {"L_J", "le_J"}):
                            _emit(
                                "RL-AST-005",
                                "ERROR",
                                node,
                                "Unguarded SSD decay multiplication (`L_J` / `le_J`) without `tl.where` leaks "
                                "`0.0 * inf = NaN` on masked off-diagonal lanes.",
                                "THM-A8 item 7 (BUG-5 `triton_mamba2_ssd.py`)",
                                "Wrap product in `tl.where(tri_J, L_J * ..., 0.0)` / `tl.where(ml_J, le_J * ..., 0.0)`.",
                            )
        else:
            # Also catch explicit `0.0 * float("-inf")` even outside Triton kernels
            if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Mult):
                if (_is_zero_const(node.left) and _is_neg_inf_expr(node.right)) or (
                    _is_zero_const(node.right) and _is_neg_inf_expr(node.left)
                ):
                    _emit(
                        "RL-AST-005",
                        "ERROR",
                        node,
                        "Explicit `0.0 * (-inf)` produces IEEE-754 `NaN`.",
                        "THM-A8 item 7",
                        "Use branch/select masking (`where(mask, x, 0.0)`) instead of multiplying by 0.0.",
                    )


def _is_tl_where_assigned(fn: ast.AST, var_name: str) -> bool:
    for node in ast.walk(fn):
        if isinstance(node, ast.Assign):
            for t in node.targets:
                if isinstance(t, ast.Name) and t.id == var_name:
                    if isinstance(node.value, ast.Call) and _get_attr_chain(node.value.func) == "tl.where":
                        return True
    return False


def audit_source(
    source: str,
    *,
    file_label: str = "<string>",
    func_name: str | None = None,
    strict: bool = False,
) -> AstGateReport:
    """Run all 5 pure-stdlib AST static rules on Python source code."""
    tree = ast.parse(source, filename=file_label)
    lines = source.splitlines()
    findings: list[AstFinding] = []

    funcs: list[ast.FunctionDef | ast.AsyncFunctionDef] = [
        node for node in ast.walk(tree) if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))
    ]
    if func_name is not None:
        funcs = [f for f in funcs if f.name == func_name]
        if not funcs:
            raise ValueError(f"Function {func_name!r} not found in {file_label}")

    for fn in funcs:
        _check_function(fn, file_label, lines, findings)

    findings.sort(key=lambda f: (f.line, f.col, f.rule_id))
    blocking = any(f.severity == "ERROR" or strict for f in findings)
    target_label = f"{file_label}::{func_name}" if func_name else file_label
    return AstGateReport(
        target=target_label,
        functions_scanned=len(funcs),
        findings=findings,
        blocking=blocking,
    )


def audit_file(target: str | Path, *, strict: bool = False) -> AstGateReport:
    """Audit a `.py` file or `path/to/file.py::func_name` target."""
    path, func_name = parse_target_spec(str(target))
    if not path.is_file():
        raise FileNotFoundError(f"Python target file not found: {path}")
    source = path.read_text(encoding="utf-8")
    return audit_source(source, file_label=str(path), func_name=func_name, strict=strict)
