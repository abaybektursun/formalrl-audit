"""Pytest suite for the exact rational graded GRPO contact-form reproducer."""
from __future__ import annotations

import importlib
import json
import math
import subprocess
import sys
import time
from fractions import Fraction
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from reproducers import REPRODUCER_MODULES  # noqa: E402
from reproducers import run_all as run_all_mod  # noqa: E402


def test_02_graded_grpo_contact_form() -> None:
    t0 = time.perf_counter()
    mod = importlib.import_module("reproducers.02_graded_grpo_contact_form")
    res = mod.verify()
    elapsed = time.perf_counter() - t0

    assert elapsed < 1.5
    assert res["passed"] is True

    bm = res["binary_exactness_miracle"]
    assert bm["G2_simplex3"]["eps=0"]["curl"] == ["0", "0", "0"]
    assert bm["G2_simplex3"]["eps=0"]["frobenius"] == "0"
    assert bm["G3_unique_nondeg_variance"] == "2/9"
    assert bm["G3_exact_curl"] == "0"

    gc = res["graded_contact_form_simplex3"]
    assert Fraction(gc["eps0_frobenius"]) == Fraction(-2)
    assert Fraction(gc["eps_half_frobenius"]) == Fraction(-143, 210)
    assert gc["universal_strictly_negative"] is True
    assert gc["fix_dr_grpo_loo_curl"] == ["0", "0", "0"]
    assert Fraction(gc["fix_dr_grpo_loo_frobenius"]) == Fraction(0)

    g3 = res["graded_g3_softmax3_curl"]
    assert g3["exact_curl_Q_sqrt2_sqrt6"] == ["0", "-2/27", "0"]
    assert math.isclose(g3["curl_float"], -2.0 * math.sqrt(2.0) / 27.0, rel_tol=1e-14)

    jp = res["safe_vs_jackpot_bandit"]
    assert -137.91 < jp["grpo_std_projection"] < -137.89
    assert Fraction(jp["fix_dr_grpo_loo_projection"]) == Fraction(1)


def test_run_all_and_runtime_budget() -> None:
    summary = run_all_mod.run_all()
    assert summary["all_passed"] is True
    assert summary["n_passed"] == len(REPRODUCER_MODULES) == 1
    assert summary["total_ms"] < 1500.0
    for row in summary["reproducers"]:
        assert row["passed"] is True
        assert row["elapsed_ms"] < 1500.0


def test_run_all_failure_summary_prints_failed_count(capsys: pytest.CaptureFixture[str]) -> None:
    fake_summary = {
        "all_passed": False,
        "n_passed": 0,
        "n_total": 1,
        "total_ms": 12.3,
        "reproducers": [
            {"module": "02_dummy", "passed": False, "elapsed_ms": 10.0, "headline": "FAIL"},
        ],
    }
    run_all_mod._print_scorecard(fake_summary)
    out = capsys.readouterr().out
    assert "Summary: 1/1 FAILED" in out


@pytest.mark.parametrize("mod_name", REPRODUCER_MODULES)
def test_standalone_cli_execution(mod_name: str) -> None:
    script = REPO_ROOT / "reproducers" / f"{mod_name}.py"
    proc = subprocess.run(
        [sys.executable, str(script)],
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
        check=True,
        timeout=10,
    )
    payload = json.loads(proc.stdout)
    assert payload["reproducer"] == mod_name
    assert payload["passed"] is True


def test_run_all_cli_table_and_json() -> None:
    script = REPO_ROOT / "reproducers" / "run_all.py"
    proc_tbl = subprocess.run(
        [sys.executable, str(script)],
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
        check=True,
        timeout=15,
    )
    assert "1/1 ALL PASS" in proc_tbl.stdout

    proc_json = subprocess.run(
        [sys.executable, str(script), "--json"],
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
        check=True,
        timeout=15,
    )
    data = json.loads(proc_json.stdout)
    assert data["all_passed"] is True
    assert data["n_passed"] == 1
    assert data["total_ms"] < 1500.0
