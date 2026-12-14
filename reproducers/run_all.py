#!/usr/bin/env python3
"""Runner for exact rational reproducers in `reproducers/`."""
from __future__ import annotations

import argparse
import importlib
import json
import sys
import time
from pathlib import Path
from typing import Any

_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from reproducers import REPRODUCER_MODULES  # noqa: E402


def _headline_metric(mod_name: str, res: dict[str, Any]) -> str:
    if mod_name == "02_graded_grpo_contact_form":
        c = res["graded_contact_form_simplex3"]
        jp = res["safe_vs_jackpot_bandit"]["grpo_std_projection"]
        return f"ω∧dω={c['eps0_frobenius']} (ε=0), {c['eps_half_frobenius']} (ε=1/2) | jackpot={jp:.2f} vs LOO=+1"
    return "OK"


def run_all() -> dict[str, Any]:
    rows: list[dict[str, Any]] = []
    t_all_start = time.perf_counter()
    all_passed = True

    for mod_name in REPRODUCER_MODULES:
        t0 = time.perf_counter()
        try:
            mod = importlib.import_module(f"reproducers.{mod_name}")
            res = mod.verify()
            elapsed_ms = (time.perf_counter() - t0) * 1000.0
            passed = bool(res.get("passed") is True)
            if not passed:
                all_passed = False
            rows.append(
                {
                    "module": mod_name,
                    "passed": passed,
                    "elapsed_ms": elapsed_ms,
                    "headline": _headline_metric(mod_name, res),
                    "result": res,
                }
            )
        except Exception as exc:  # pragma: no cover
            elapsed_ms = (time.perf_counter() - t0) * 1000.0
            all_passed = False
            rows.append(
                {
                    "module": mod_name,
                    "passed": False,
                    "elapsed_ms": elapsed_ms,
                    "headline": f"ERROR: {type(exc).__name__}: {exc}",
                    "result": None,
                }
            )

    total_ms = (time.perf_counter() - t_all_start) * 1000.0
    return {
        "all_passed": all_passed,
        "n_passed": sum(1 for r in rows if r["passed"]),
        "n_total": len(rows),
        "total_ms": total_ms,
        "reproducers": rows,
    }


def _print_scorecard(summary: dict[str, Any]) -> None:
    print("=" * 112)
    print("FormalRL-Audit — Executable Exact Rational Reproducer")
    print("=" * 112)
    print(f"{'#':>2}  {'Reproducer':<36} {'Status':<6} {'Time (ms)':>10}  Key Verified Exact Witness vs Fix")
    print("-" * 112)
    for idx, row in enumerate(summary["reproducers"], start=1):
        status = "PASS" if row["passed"] else "FAIL"
        print(f"{idx:>2}  {row['module']:<36} {status:<6} {row['elapsed_ms']:>10.1f}  {row['headline']}")
    print("-" * 112)
    if summary["all_passed"]:
        status_str = f"{summary['n_passed']}/{summary['n_total']} ALL PASS"
    else:
        n_failed = summary["n_total"] - summary["n_passed"]
        status_str = f"{n_failed}/{summary['n_total']} FAILED"
    print(
        f"Summary: {status_str} "
        f"| Total wall-clock: {summary['total_ms']:.1f} ms ({summary['total_ms'] / 1000.0:.3f} s)"
    )
    print("=" * 112)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run exact rational reproducers.")
    parser.add_argument("--json", action="store_true", help="Emit full structured JSON output.")
    args = parser.parse_args(argv)

    summary = run_all()
    if args.json:
        print(json.dumps(summary, indent=2))
    else:
        _print_scorecard(summary)
    return 0 if summary["all_passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
