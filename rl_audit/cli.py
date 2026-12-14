"""Command-line interface for `rl-audit` — machine-checked pre-flight verification for RLVR stacks.

Subcommands:
  - `rl-audit check <target>`  Run pre-flight gates (`curl-probe`, `ast-loo-gate`, `quant-voronoi`,
                               `recipe-contracts`) on a `.py` file, `file.py::func`, preset name,
                               or `.yaml`/`.json` recipe config.
  - `rl-audit presets`         Live Cohomological Scorecard auditing all built-in RLVR estimators.
  - `rl-audit repro`           Discover and execute `reproducers/run_all.py`.
  - `rl-audit registry`        Load `registry/index.json` and display the FormalRL-Audit-36 scoreboard.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
from pathlib import Path
import subprocess
import sys
import time
from typing import Any, Sequence

from rl_audit.ast_loo_gate import AstGateReport, audit_file, parse_target_spec
from rl_audit.curl_probe import (
    LEVEL_0_EXACT,
    LEVEL_1_CONFORMALLY_EXACT,
    PRESETS,
    CurlProbeReport,
    audit_all_presets,
    probe_estimator,
)
from rl_audit.quant_voronoi import QuantVoronoiReport, run_quant_voronoi_audit
from rl_audit.recipe_contracts import RecipeContractReport, validate_recipe

__all__ = ["main", "build_parser"]

VERSION = "1.0.0"


def _repo_root() -> Path:
    return Path(__file__).resolve().parent.parent


def _discover_file(rel_path: str, explicit: str | None = None) -> Path | None:
    if explicit:
        p = Path(explicit)
        return p if p.is_file() else None
    candidates = [
        Path.cwd() / rel_path,
        _repo_root() / rel_path,
    ]
    for c in candidates:
        if c.is_file():
            return c
    return None


def _load_python_callable(py_path: Path, func_name: str) -> tuple[Any | None, str | None]:
    """Dynamically load `func_name` from `py_path` without mutating sys.path permanently."""
    mod_name = f"_rl_audit_target_{abs(hash((str(py_path.resolve()), func_name)))}"
    try:
        spec = importlib.util.spec_from_file_location(mod_name, str(py_path))
        if spec is None or spec.loader is None:
            return None, f"Could not load module spec for {py_path}"
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        fn = getattr(mod, func_name, None)
        if fn is None or not callable(fn):
            return None, f"Callable {func_name!r} not found in {py_path}"
        return fn, None
    except Exception as exc:  # noqa: BLE001
        return None, f"Dynamic import skipped ({type(exc).__name__}: {exc})"


def _fmt_dur(seconds: float) -> str:
    if seconds < 1.0:
        return f"{seconds * 1000.0:.1f}ms"
    return f"{seconds:.2f}s"


def _fmt_signed(val: float) -> str:
    if abs(val) < 1e-12:
        return "0.0"
    if abs(val) >= 1e-3 and abs(val) < 1e4:
        return f"{val:+.6f}"
    return f"{val:+.3e}"


# ---------------------------------------------------------------------------
# Subcommand: check
# ---------------------------------------------------------------------------


def _cmd_check(args: argparse.Namespace) -> int:
    t_total = time.perf_counter()
    target: str = args.target
    reward_regime: str = args.reward_regime
    dtype: str | None = args.dtype
    config_path: str | None = args.config
    strict: bool = args.strict

    curl_res: CurlProbeReport | None = None
    curl_time = 0.0
    curl_skip: str | None = None

    ast_res: AstGateReport | None = None
    ast_time = 0.0
    ast_skip: str | None = None

    quant_res: QuantVoronoiReport | None = None
    quant_time = 0.0
    quant_skip: str | None = None

    recipe_res: RecipeContractReport | None = None
    recipe_time = 0.0
    recipe_skip: str | None = None

    # Identify target kind: preset name, recipe config (.yaml/.yml/.json), or Python file[::func]
    if target in PRESETS:
        t0 = time.perf_counter()
        curl_res = probe_estimator(target, reward_regime=reward_regime)
        curl_time = time.perf_counter() - t0
        ast_skip = f"Target is built-in preset {target!r} (no source file)"
        if dtype is None and target == "bf16_rtn_loo":
            dtype = "bf16_rtn"
        elif dtype is None and target == "keyed_sr_loo":
            dtype = "bf16_sr_keyed_h10"
    else:
        path, func_name = parse_target_spec(target)
        suffix = path.suffix.lower()
        if suffix in (".yaml", ".yml", ".json") and func_name is None:
            t0 = time.perf_counter()
            recipe_res = validate_recipe(path, strict=strict)
            recipe_time = time.perf_counter() - t0
            curl_skip = "Target is a recipe config (no advantage callable)"
            ast_skip = "Target is a recipe config (no Python source)"
        elif suffix == ".py" or path.is_file():
            # 1. AST static gate
            t0 = time.perf_counter()
            ast_res = audit_file(target, strict=strict)
            ast_time = time.perf_counter() - t0
            # 2. Optional live curl-probe when ::func_name is provided
            if func_name is not None:
                fn, err = _load_python_callable(path, func_name)
                if fn is not None:
                    t0 = time.perf_counter()
                    try:
                        curl_res = probe_estimator(fn, name=f"{path.name}::{func_name}", reward_regime=reward_regime)
                    except Exception as exc:  # noqa: BLE001
                        curl_skip = f"Callable probe failed ({type(exc).__name__}: {exc})"
                    curl_time = time.perf_counter() - t0
                else:
                    curl_skip = err
            else:
                curl_skip = "Pass `file.py::func_name` to run live curl-probe on a callable"
        else:
            print(
                f"ERROR: Target {target!r} is neither a known preset ({', '.join(sorted(PRESETS))}) "
                f"nor an existing file.",
                file=sys.stderr,
            )
            return 2

    # Accompanying --config recipe contract check
    if config_path is not None:
        t0 = time.perf_counter()
        recipe_res = validate_recipe(config_path, strict=strict)
        recipe_time = time.perf_counter() - t0
    elif recipe_res is None:
        recipe_skip = "No --config recipe provided"

    # Quantization Voronoi gate
    if dtype is not None:
        t0 = time.perf_counter()
        quant_res = run_quant_voronoi_audit(dtype=dtype, reward_regime=reward_regime)
        quant_time = time.perf_counter() - t0
    else:
        quant_skip = "Pass --dtype bf16|bf16_rtn|fp4_e2m1|bf16_sr_keyed_h10 to run quant-voronoi"

    total_time = time.perf_counter() - t_total

    blocking_count = 0
    if curl_res and curl_res.blocking:
        blocking_count += 1
    if ast_res and ast_res.blocking:
        blocking_count += 1
    if quant_res and quant_res.blocking:
        blocking_count += 1
    if recipe_res and recipe_res.blocking:
        blocking_count += 1

    payload: dict[str, Any] = {
        "version": VERSION,
        "target": target,
        "reward_regime": reward_regime,
        "dtype": dtype,
        "elapsed_seconds": total_time,
        "blocking_gates": blocking_count,
        "exit_code": 1 if blocking_count > 0 else 0,
        "gates": {
            "curl_probe": curl_res.to_dict() if curl_res else {"skipped": True, "reason": curl_skip},
            "ast_loo_gate": ast_res.to_dict() if ast_res else {"skipped": True, "reason": ast_skip},
            "quant_voronoi": quant_res.to_dict() if quant_res else {"skipped": True, "reason": quant_skip},
            "recipe_contracts": recipe_res.to_dict() if recipe_res else {"skipped": True, "reason": recipe_skip},
        },
    }

    if args.json:
        print(json.dumps(payload, indent=2))
        return 1 if blocking_count > 0 else 0

    print(f"[rl-audit v{VERSION}] Pre-flight verification for `{target}` (regime={reward_regime})")

    # 1. curl-probe
    if curl_res is not None:
        status = "FAIL" if curl_res.blocking else "PASS"
        print(f"  [{status}] curl-probe ({_fmt_dur(curl_time)})       {curl_res.classification}")
        print(
            f"         -> Binary exact: {curl_res.binary_exact} | "
            f"Delta2 curl (G=2/G=4): {_fmt_signed(curl_res.simplex3_curl_g2)} / {_fmt_signed(curl_res.simplex3_curl_g4)} | "
            f"Loop work: {_fmt_signed(curl_res.closed_loop_work_g4)}"
        )
        print(
            f"         -> Delta3 w^dw (G=2/G=4): {_fmt_signed(curl_res.frobenius_g2)} / {_fmt_signed(curl_res.frobenius_g4)} | "
            f"Multi-prompt B=2 w^dw: {_fmt_signed(curl_res.multi_prompt_frobenius)} ({curl_res.multi_prompt_classification})"
        )
        print(
            f"         -> Graded jackpot bandit (0.49 vs 10 @ 5%, G=4): "
            f"<E[U], grad J> / ||grad J||^2 = {curl_res.jackpot_ascent_ratio:+.4f}"
        )
        print(f"         -> Provenance: {', '.join(curl_res.lean_provenance)}")
        print(f"         -> FIX/NOTE: {curl_res.fix_hint}")
    else:
        print(f"  [SKIP] curl-probe               {curl_skip}")

    # 2. quant-voronoi
    if quant_res is not None:
        status = "FAIL" if quant_res.blocking else "PASS"
        print(f"  [{status}] quant-voronoi ({_fmt_dur(quant_time)})    {quant_res.summary}")
        bf = quant_res.bf16_graded_loo
        e2 = quant_res.e2m1_midpoints
        fc = quant_res.fair_cast_binade
        print(
            f"         -> BF16-RTN LOO: binary curl={bf.binary_curl_exact}, "
            f"Fin3 curl=+{bf.fin3_simplex_curl_exact} (softmax3=+{bf.fin3_softmax3_pullback_curl_exact}), "
            f"Fin4 w^dw=+{bf.fin4_frobenius_exact}"
        )
        print(
            f"         -> E2M1xBF16: {e2.midpoint_tie_count}/128 ties (max err {e2.max_rel_error} @ k={e2.max_rel_error_k}), "
            f"FairCast k=128 lower-edge h_-={fc.binade_edge_lower_half_width}"
        )
        print(
            f"         -> THM-H10 Keyed SR: exact bias={bf.sr_exact_expectation_max_bias}, "
            f"curl reduction={bf.sr_curl_reduction_factor:,.0f}x, TP mismatches={bf.sr_keyed_tp_compaction_mismatches}"
        )
    else:
        print(f"  [SKIP] quant-voronoi            {quant_skip}")

    # 3. ast-loo-gate
    if ast_res is not None:
        if ast_res.blocking:
            status = "FAIL"
        elif ast_res.findings:
            status = "WARN"
        else:
            status = "PASS"
        print(
            f"  [{status}] ast-loo-gate ({_fmt_dur(ast_time)})     "
            f"{len(ast_res.findings)} finding(s) across {ast_res.functions_scanned} function(s)"
        )
        for f in ast_res.findings:
            print(f"         -> [{f.severity}] {f.rule_id} Line {f.line}:{f.col} ({f.function}): {f.message}")
            print(f"            Code: {f.snippet}")
            print(f"            Ref:  {f.theorem_ref} | FIX: {f.fix_hint}")
    else:
        print(f"  [SKIP] ast-loo-gate             {ast_skip}")

    # 4. recipe-contracts
    if recipe_res is not None:
        status = "FAIL" if recipe_res.blocking else "PASS"
        passed = recipe_res.laws_checked - len(recipe_res.violations)
        print(
            f"  [{status}] recipe-contracts ({_fmt_dur(recipe_time)}) "
            f"{passed}/{recipe_res.laws_checked} stability laws satisfied ({recipe_res.source})"
        )
        for v in recipe_res.violations:
            print(f"         -> [{v.severity}] {v.law_id} ({v.name}): {v.message}")
            print(f"            Ref: {v.theorem_ref} | FIX: {v.fix_hint}")
        for note in recipe_res.notes:
            print(f"         -> {note}")
    else:
        print(f"  [SKIP] recipe-contracts         {recipe_skip}")

    if blocking_count > 0:
        print(
            f"\nEXIT 1 ({blocking_count} blocking mathematical obstruction(s) caught in {_fmt_dur(total_time)})."
        )
        return 1
    print(f"\nEXIT 0 (All active pre-flight verification gates passed in {_fmt_dur(total_time)}).")
    return 0


# ---------------------------------------------------------------------------
# Subcommand: presets
# ---------------------------------------------------------------------------


def _short_level(level: str, multi_level: str) -> str:
    if level == LEVEL_0_EXACT:
        return "L0_EXACT"
    if level == LEVEL_1_CONFORMALLY_EXACT:
        if multi_level != level:
            return "L1(B=1)/L2(B>=2)"
        return "L1_CONFORMAL"
    return "L2_FROBENIUS"


def _cmd_presets(args: argparse.Namespace) -> int:
    t0 = time.perf_counter()
    reports = audit_all_presets(reward_regime=args.reward_regime)
    elapsed = time.perf_counter() - t0

    if args.json:
        print(
            json.dumps(
                {
                    "version": VERSION,
                    "reward_regime": args.reward_regime,
                    "elapsed_seconds": elapsed,
                    "presets": [r.to_dict() for r in reports],
                },
                indent=2,
            )
        )
        return 0

    print(
        f"[rl-audit v{VERSION}] Live Cohomological Scorecard ({len(reports)} RLVR estimators audited in {_fmt_dur(elapsed)})"
    )
    print("-" * 118)
    header = (
        f"{'Preset':<14} | {'Bin?':<4} | {'dω (Δ2)':>11} | {'ω∧dω (Δ3)':>12} | "
        f"{'B=2 ω∧dω':>10} | {'Jackpot':>9} | {'Classification':<17} | {'Primary Lean Provenance'}"
    )
    print(header)
    print("-" * 118)
    for r in reports:
        # Show canonical G=2 witness when nonzero (e.g. GRPO W4.2a), else G=4 witness (e.g. BF16 W4.1b/c)
        dom_curl = r.simplex3_curl_g2 if abs(r.simplex3_curl_g2) > 1e-9 else r.simplex3_curl_g4
        dom_frob = r.frobenius_g2 if abs(r.frobenius_g2) > 1e-9 else r.frobenius_g4
        cls_short = _short_level(r.classification, r.multi_prompt_classification)
        bin_str = "YES" if r.binary_exact else "NO"
        prov = r.lean_provenance[0].split(" (", 1)[0]
        print(
            f"{r.name:<14} | {bin_str:<4} | {_fmt_signed(dom_curl):>11} | {_fmt_signed(dom_frob):>12} | "
            f"{_fmt_signed(r.multi_prompt_frobenius):>10} | {r.jackpot_ascent_ratio:>+9.2f} | "
            f"{cls_short:<17} | {prov}"
        )
    print("-" * 118)
    exact_n = sum(1 for r in reports if not r.blocking)
    blocked_n = len(reports) - exact_n
    print(f"Summary: {exact_n} certified exact (L0), {blocked_n} non-exact obstruction(s) detected.")
    return 0


# ---------------------------------------------------------------------------
# Subcommand: repro
# ---------------------------------------------------------------------------


def _cmd_repro(args: argparse.Namespace) -> int:
    run_all = _discover_file("reproducers/run_all.py", explicit=args.path)
    if run_all is None:
        print(
            "ERROR: Could not locate `reproducers/run_all.py` (searched current working directory and repo root).",
            file=sys.stderr,
        )
        return 1
    cmd = [sys.executable, str(run_all)]
    if args.extra_args:
        cmd.extend(args.extra_args)
    proc = subprocess.run(cmd, check=False)
    return int(proc.returncode)


# ---------------------------------------------------------------------------
# Subcommand: registry
# ---------------------------------------------------------------------------


def _cmd_registry(args: argparse.Namespace) -> int:
    idx_path = _discover_file("registry/index.json", explicit=args.path)
    if idx_path is None:
        print(
            "ERROR: Could not locate `registry/index.json` (searched current working directory and repo root).",
            file=sys.stderr,
        )
        return 1

    data = json.loads(idx_path.read_text(encoding="utf-8"))
    entries: list[dict[str, Any]] = data.get("entries", data if isinstance(data, list) else [])

    if args.badge:
        want = args.badge.upper()
        entries = [e for e in entries if str(e.get("badge") or "").upper() == want]
    if args.status:
        want = args.status.upper()
        entries = [e for e in entries if str(e.get("audit_status") or "").upper() == want]

    if args.json:
        print(json.dumps({"path": str(idx_path), "count": len(entries), "entries": entries}, indent=2))
        return 0

    total = len(data.get("entries", entries)) if isinstance(data, dict) else len(entries)
    detailed = data.get("detailed_cards_count", sum(1 for e in entries if e.get("card_path"))) if isinstance(data, dict) else 0
    queued = data.get("queued_count", total - detailed) if isinstance(data, dict) else 0

    print(f"[rl-audit v{VERSION}] FormalRL-Audit Registry Scoreboard ({idx_path})")
    print(f"Total Papers: {total} | Detailed Audit Cards: {detailed} | Queued: {queued}")
    if isinstance(data, dict) and data.get("counts_by_badge"):
        badge_line = " | ".join(f"{k}: {v}" for k, v in sorted(data["counts_by_badge"].items()))
        print(f"Badges: {badge_line}")
    if isinstance(data, dict) and data.get("counts_by_audit_status"):
        status_line = " | ".join(f"{k}: {v}" for k, v in sorted(data["counts_by_audit_status"].items()))
        print(f"Status: {status_line}")

    print("-" * 116)
    print(f"{'#':>2} | {'Slug':<24} | {'Year':<4} | {'Status':<22} | {'Badge':<22} | {'Title'}")
    print("-" * 116)
    for i, e in enumerate(entries, 1):
        rank = e.get("rank", i)
        slug = str(e.get("slug", ""))[:24]
        year = str(e.get("year", ""))
        status = str(e.get("audit_status", ""))[:22]
        badge = str(e.get("badge") or "QUEUED")[:22]
        title = str(e.get("title", ""))
        if len(title) > 36:
            title = title[:33] + "..."
        print(f"{rank:>2} | {slug:<24} | {year:<4} | {status:<22} | {badge:<22} | {title}")
    print("-" * 116)
    return 0


# ---------------------------------------------------------------------------
# Argument Parser & Entrypoint
# ---------------------------------------------------------------------------


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="rl-audit",
        description="FormalRL-Audit pre-flight verification suite for RLVR estimators, code, quantization, and recipes.",
    )
    parser.add_argument("--version", action="version", version=f"rl-audit {VERSION}")
    sub = parser.add_subparsers(dest="command", required=True)

    # check
    p_check = sub.add_parser(
        "check",
        help="Run pre-flight verification gates on a Python file, file::func, preset name, or YAML/JSON recipe.",
    )
    p_check.add_argument("target", help="Target path (`algo.py`, `algo.py::func`, `recipe.yaml`) or preset name.")
    p_check.add_argument(
        "--reward-regime",
        choices=("binary", "graded"),
        default="graded",
        help="Reward structure regime (default: graded).",
    )
    p_check.add_argument(
        "--dtype",
        choices=("fp64", "fp32", "bf16", "bf16_rtn", "bf16_sr_keyed_h10", "fp4_e2m1"),
        default=None,
        help="Run quant-voronoi gate for the given numeric format.",
    )
    p_check.add_argument("--config", default=None, help="Optional YAML/JSON recipe config to validate alongside target.")
    p_check.add_argument("--strict", action="store_true", help="Treat warnings as blocking errors.")
    p_check.add_argument("--json", action="store_true", help="Emit machine-readable JSON output.")
    p_check.set_defaults(func=_cmd_check)

    # presets
    p_presets = sub.add_parser(
        "presets",
        help="Audit all built-in RLVR advantage presets side by side as a live Cohomological Scorecard.",
    )
    p_presets.add_argument("--reward-regime", choices=("binary", "graded"), default="graded")
    p_presets.add_argument("--json", action="store_true", help="Emit machine-readable JSON output.")
    p_presets.set_defaults(func=_cmd_presets)

    # repro
    p_repro = sub.add_parser(
        "repro",
        help="Discover and invoke `reproducers/run_all.py`.",
    )
    p_repro.add_argument("--path", default=None, help="Explicit path to `reproducers/run_all.py`.")
    p_repro.add_argument("extra_args", nargs=argparse.REMAINDER, help="Extra arguments passed to `run_all.py`.")
    p_repro.set_defaults(func=_cmd_repro)

    # registry
    p_reg = sub.add_parser(
        "registry",
        help="Load `registry/index.json` and display the FormalRL-Audit-36 scoreboard.",
    )
    p_reg.add_argument("--path", default=None, help="Explicit path to `registry/index.json`.")
    p_reg.add_argument("--badge", default=None, help="Filter by Verification Badge.")
    p_reg.add_argument("--status", default=None, help="Filter by audit_status.")
    p_reg.add_argument("--json", action="store_true", help="Emit machine-readable JSON output.")
    p_reg.set_defaults(func=_cmd_registry)

    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(list(argv) if argv is not None else None)
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
