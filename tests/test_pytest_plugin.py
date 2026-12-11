"""Integration tests for the `pytest-rl-audit` (`rl_audit.pytest_plugin`) pytest11 plugin."""

from __future__ import annotations

import ast
import json
import os
from pathlib import Path
import subprocess
import sys

import pytest

pytest_plugins = ["pytester"]

REPO_ROOT = Path(__file__).resolve().parent.parent


def _run_plugin_pytest(pytester: pytest.Pytester, *args: str) -> pytest.RunResult:
    """Invoke pytest in-process with `rl_audit.pytest_plugin` explicitly loaded."""
    return pytester.runpytest("-p", "rl_audit.pytest_plugin", *args)


def test_plugin_registers_marker_and_fixture(pytester: pytest.Pytester) -> None:
    res_markers = _run_plugin_pytest(pytester, "--markers")
    assert res_markers.ret == 0
    assert "rl_exact_gradient" in res_markers.stdout.str()

    pytester.makepyfile(
        """
        import pytest
        torch = pytest.importorskip("torch")
        from rl_audit.torch_probe import exclusive_loo_torch

        @pytest.mark.rl_exact_gradient(regime="graded", dtype="float32")
        def test_fixture_methods(rl_audit_probe):
            rep_adv = rl_audit_probe.advantage(exclusive_loo_torch)
            assert rep_adv.classification == "LEVEL_0_EXACT"

            def dr_loss(lp, old_lp, r):
                adv = (r - r.mean(dim=-1, keepdim=True)).detach()
                return -(adv * lp).mean()

            rep_loss = rl_audit_probe.loss(dr_loss)
            assert rep_loss.classification == "LEVEL_0_EXACT"

            rep_py = rl_audit_probe.python_estimator("loo")
            assert rep_py.classification == "LEVEL_0_EXACT"

            ast_rep = rl_audit_probe.check_ast("def f(r): return [x - sum(r)/len(r) for x in r]\\n")
            assert ast_rep.blocking is False
        """
    )
    res = _run_plugin_pytest(pytester, "-v")
    assert res.ret == 0
    res.assert_outcomes(passed=1)
    assert "FormalRL-Audit Scorecard" in res.stdout.str()


def test_plugin_fails_on_grpo_std_passes_on_dr_grpo(pytester: pytest.Pytester) -> None:
    pytester.makepyfile(
        """
        import pytest
        torch = pytest.importorskip("torch")

        def dr_grpo(r):
            return r - r.mean(dim=-1, keepdim=True)

        def grpo_std(r):
            mu = r.mean(dim=-1, keepdim=True)
            sd = r.std(dim=-1, unbiased=False, keepdim=True)
            return (r - mu) / (sd + 1e-6)

        @pytest.mark.rl_exact_gradient(regime="graded", dtype="float32", atol_curl=1e-6)
        def test_dr_grpo_passes(rl_audit_probe):
            rep = rl_audit_probe.assert_exact(dr_grpo)
            assert rep.classification == "LEVEL_0_EXACT"

        @pytest.mark.rl_exact_gradient(regime="graded", dtype="float32", atol_curl=1e-6)
        def test_grpo_std_fails(rl_audit_probe):
            rl_audit_probe.assert_exact(grpo_std)
        """
    )
    res = _run_plugin_pytest(pytester, "-v")
    assert res.ret == 1
    res.assert_outcomes(passed=1, failed=1)
    out = res.stdout.str()
    assert "FormalRL-Audit Scorecard" in out
    assert "PASS" in out
    assert "FAIL" in out
    assert "RLAuditAssertionError" in out


def test_plugin_return_callable_decorator_mode(pytester: pytest.Pytester) -> None:
    pytester.makepyfile(
        """
        import pytest
        torch = pytest.importorskip("torch")

        @pytest.mark.rl_exact_gradient(regime="graded", dtype="float32")
        def test_return_dr_grpo():
            return lambda r: r - r.mean(dim=-1, keepdim=True)

        @pytest.mark.rl_exact_gradient(regime="graded", dtype="float32")
        def test_return_grpo_std():
            return lambda r: (r - r.mean(dim=-1, keepdim=True)) / (r.std(dim=-1, unbiased=False, keepdim=True) + 1e-6)
        """
    )
    # Must NOT emit PytestReturnNotNoneWarning!
    res = _run_plugin_pytest(pytester, "-v", "-W", "error::pytest.PytestReturnNotNoneWarning")
    assert res.ret == 1
    res.assert_outcomes(passed=1, failed=1)
    assert "FormalRL-Audit Scorecard" in res.stdout.str()


def test_plugin_cli_dtype_bfloat16_override_catches_rtn(pytester: pytest.Pytester) -> None:
    pytester.makepyfile(
        """
        import pytest
        torch = pytest.importorskip("torch")
        from rl_audit.torch_probe import exclusive_loo_torch

        @pytest.mark.rl_exact_gradient(regime="graded", dtype="float32")
        def test_loo_exact_in_fp32_fails_in_bf16(rl_audit_probe):
            rl_audit_probe.assert_exact(exclusive_loo_torch)
        """
    )
    # Default marker dtype="float32" passes
    res_fp32 = _run_plugin_pytest(pytester, "-v")
    assert res_fp32.ret == 0
    res_fp32.assert_outcomes(passed=1)

    # CLI override `--rl-audit-dtype=bfloat16` overrides marker and catches BF16-RTN curl!
    res_bf16 = _run_plugin_pytest(pytester, "-v", "--rl-audit-dtype=bfloat16")
    assert res_bf16.ret == 1
    res_bf16.assert_outcomes(failed=1)
    assert "bfloat16" in res_bf16.stdout.str()


def test_plugin_cli_regime_binary_override_and_strict(pytester: pytest.Pytester) -> None:
    pytester.makepyfile(
        """
        import pytest
        torch = pytest.importorskip("torch")

        def grpo_std(r):
            mu = r.mean(dim=-1, keepdim=True)
            sd = r.std(dim=-1, unbiased=False, keepdim=True)
            return (r - mu) / (sd + 1e-6)

        @pytest.mark.rl_exact_gradient(regime="graded", dtype="float32")
        def test_grpo_regime_override(rl_audit_probe):
            rl_audit_probe.assert_exact(grpo_std)
        """
    )
    # Binary override passes (W4_2b binary GRPO exactness)
    res_bin = _run_plugin_pytest(pytester, "--rl-audit-regime=binary")
    assert res_bin.ret == 0
    res_bin.assert_outcomes(passed=1)

    # Adding --rl-audit-strict fails even in binary mode
    res_strict = _run_plugin_pytest(pytester, "--rl-audit-regime=binary", "--rl-audit-strict")
    assert res_strict.ret == 1
    res_strict.assert_outcomes(failed=1)


def test_plugin_json_report_output(pytester: pytest.Pytester) -> None:
    report_file = pytester.path / "scorecard.json"
    pytester.makepyfile(
        """
        import pytest
        torch = pytest.importorskip("torch")

        def dr_grpo(r):
            return r - r.mean(dim=-1, keepdim=True)

        def test_emit_json(rl_audit_probe):
            rl_audit_probe.assert_exact(dr_grpo, dtype="float32")
            rl_audit_probe.python_estimator("loo")
        """
    )
    res = _run_plugin_pytest(pytester, f"--rl-audit-report={report_file}")
    assert res.ret == 0
    assert report_file.is_file()
    payload = json.loads(report_file.read_text(encoding="utf-8"))
    assert payload["schema_version"] == "1.0.0"
    assert payload["summary"] == {"total": 2, "passed": 2, "failed": 0}
    assert len(payload["probes"]) == 2
    assert {p["kind"] for p in payload["probes"]} == {"torch_advantage", "python_estimator"}


def test_plugin_zero_dependency_without_torch(tmp_path: Path) -> None:
    """Verify `pytest` boots `rl_audit.pytest_plugin` with `torch` blocked, passes Python tests, and skips Torch tests."""
    test_file = tmp_path / "test_no_torch.py"
    test_file.write_text(
        """
import sys
import pytest

def py_dr_grpo(rewards):
    mu = sum(rewards) / len(rewards)
    return [r - mu for r in rewards]

def torch_like_fn(rewards):
    return rewards - rewards.mean(dim=-1, keepdim=True)

def test_pure_python_probe_works_without_torch(rl_audit_probe):
    assert sys.modules.get("torch") is None
    rep = rl_audit_probe.python_estimator(py_dr_grpo)
    assert rep.classification == "LEVEL_0_EXACT"
    rep2 = rl_audit_probe.assert_exact(py_dr_grpo)
    assert rep2.classification == "LEVEL_0_EXACT"
    rep3 = rl_audit_probe.assert_exact("loo")
    assert rep3.classification == "LEVEL_0_EXACT"

def test_torch_advantage_skips_cleanly_without_torch(rl_audit_probe):
    rl_audit_probe.advantage(torch_like_fn)

def test_torch_assert_exact_skips_cleanly_without_torch(rl_audit_probe):
    rl_audit_probe.assert_exact(torch_like_fn)
""",
        encoding="utf-8",
    )

    runner = (
        "import sys, pytest; "
        "sys.modules['torch'] = None; "
        f"sys.path.insert(0, {str(REPO_ROOT)!r}); "
        f"raise SystemExit(pytest.main(['-p', 'rl_audit.pytest_plugin', '-v', {str(test_file)!r}]))"
    )
    env = dict(os.environ)
    env["PYTHONPATH"] = str(REPO_ROOT) + (os.pathsep + env["PYTHONPATH"] if env.get("PYTHONPATH") else "")
    proc = subprocess.run(
        [sys.executable, "-c", runner],
        capture_output=True,
        text=True,
        env=env,
        check=False,
    )
    assert proc.returncode == 0, proc.stdout + proc.stderr
    assert "1 passed, 2 skipped" in proc.stdout
    assert "FormalRL-Audit Scorecard" in proc.stdout


def test_plugin_and_init_zero_top_level_torch_imports() -> None:
    """Guardrail R1: neither `rl_audit/__init__.py` nor `rl_audit/pytest_plugin.py` may import `torch` at top level."""
    for rel in ("rl_audit/__init__.py", "rl_audit/pytest_plugin.py"):
        src = (REPO_ROOT / rel).read_text(encoding="utf-8")
        tree = ast.parse(src, filename=rel)
        for node in tree.body:
            if isinstance(node, ast.Import):
                for alias in node.names:
                    assert not alias.name.startswith("torch"), f"Top-level torch import in {rel}"
            elif isinstance(node, ast.ImportFrom):
                mod = node.module or ""
                assert not mod.startswith("torch"), f"Top-level from-torch import in {rel}"
                assert mod != "rl_audit.torch_probe", f"Top-level torch_probe import in {rel}"
