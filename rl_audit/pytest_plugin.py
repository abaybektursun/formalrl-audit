"""Zero-overhead `pytest11` plugin (`rl_audit.pytest_plugin`) for FormalRL-Audit.

Strictly preserves zero top-level `torch` imports (and guards `pytest` itself so importing
`rl_audit.pytest_plugin` succeeds even in minimal zero-dependency Python environments).

Features:
  - Fixture `rl_audit_probe`: `.advantage()`, `.loss()`, `.preference_loss()`, `.assert_exact()`,
    `.python_estimator()`, `.assert_python_exact()`, and `.check_ast()`.
  - Marker `@pytest.mark.rl_exact_gradient(...)`: works both alongside `rl_audit_probe` AND
    as a zero-boilerplate return-callable test decorator (`def test_x(): return my_fn`).
  - CLI options: `--rl-audit-regime`, `--rl-audit-dtype`, `--rl-audit-atol-curl`,
    `--rl-audit-strict`, and `--rl-audit-report PATH`.
  - Concise terminal scorecard summary + optional JSON session report export.
"""

from __future__ import annotations

import importlib
import inspect
import json
from pathlib import Path
import time
from typing import Any, Callable

from rl_audit.ast_loo_gate import AstGateReport, audit_file, audit_source
from rl_audit.curl_probe import (
    LEVEL_0_EXACT,
    CurlProbeReport,
    probe_estimator,
)

try:
    import pytest  # type: ignore[import-not-found]
except ImportError:  # pragma: no cover - zero-dependency import check
    pytest = None  # type: ignore[assignment]

__all__ = [
    "RLAuditProbeFixture",
    "pytest_addoption",
    "pytest_configure",
    "pytest_pyfunc_call",
    "pytest_terminal_summary",
    "rl_audit_probe",
]


def _fixture_decorator(fn: Callable[..., Any]) -> Callable[..., Any]:
    return pytest.fixture(fn) if pytest is not None else fn


def _hookimpl_decorator(**kwargs: Any) -> Callable[[Callable[..., Any]], Callable[..., Any]]:
    if pytest is not None:
        return pytest.hookimpl(**kwargs)
    return lambda fn: fn


def _load_torch_probe_or_skip() -> Any:
    """Lazily import `rl_audit.torch_probe`, calling `pytest.skip` if PyTorch is unavailable."""
    try:
        return importlib.import_module("rl_audit.torch_probe")
    except ImportError as exc:
        if pytest is not None:
            pytest.skip(f"PyTorch is not installed; skipping torch rl-audit probe ({exc})")
        raise


def _can_run_as_pure_python_estimator(fn: Callable[..., Any]) -> bool:
    """Return True if `fn` runs cleanly on a plain Python list of floats (no torch required)."""
    try:
        res = fn([0.0, 1.0, 3.0])
        vals = [float(x) for x in res]
        return len(vals) == 3
    except Exception:
        return False


def _cli_overrides(config: Any) -> dict[str, Any]:
    out: dict[str, Any] = {}
    if config is None:
        return out
    regime = config.getoption("--rl-audit-regime", default=None)
    dtype = config.getoption("--rl-audit-dtype", default=None)
    atol_curl = config.getoption("--rl-audit-atol-curl", default=None)
    strict = config.getoption("--rl-audit-strict", default=False)
    if regime is not None:
        out["regime"] = regime
    if dtype is not None:
        out["dtype"] = dtype
    if atol_curl is not None:
        out["atol_curl"] = atol_curl
    if strict:
        out["strict"] = True
    return out


def _marker_kwargs(node: Any) -> dict[str, Any]:
    if node is None:
        return {}
    marker = node.get_closest_marker("rl_exact_gradient")
    if marker is None:
        return {}
    return dict(marker.kwargs)


def _merge_options(
    defaults: dict[str, Any],
    call_kwargs: dict[str, Any],
    marker_kwargs: dict[str, Any],
    cli_kwargs: dict[str, Any],
    *,
    allowed_keys: set[str] | None = None,
) -> dict[str, Any]:
    """Merge options with priority: CLI override > marker kwargs > call kwargs > defaults."""
    merged = {**defaults, **call_kwargs, **marker_kwargs, **cli_kwargs}
    if allowed_keys is not None:
        return {k: v for k, v in merged.items() if k in allowed_keys}
    return merged


def _record_report(
    config: Any,
    *,
    nodeid: str,
    kind: str,
    report: Any,
    passed: bool,
    runtime_seconds: float | None = None,
) -> None:
    if config is None:
        return
    store = getattr(config, "_rl_audit_reports", None)
    if store is None:
        store = []
        setattr(config, "_rl_audit_reports", store)

    r_dict = report.to_dict() if hasattr(report, "to_dict") else {}
    rt = runtime_seconds if runtime_seconds is not None else float(r_dict.get("runtime_seconds", 0.0))

    if isinstance(report, CurlProbeReport):
        max_curl = max(
            abs(report.simplex3_curl_g2),
            abs(report.simplex3_curl_g4),
            abs(report.simplex4_max_curl),
            abs(report.binary_curl),
        )
        max_frob = max(abs(report.frobenius_g2), abs(report.frobenius_g4), abs(report.multi_prompt_frobenius))
        entry = {
            "nodeid": nodeid,
            "kind": kind,
            "name": report.name,
            "dtype": "python/float64",
            "regime": r_dict.get("regime", "graded"),
            "classification": report.classification,
            "multi_prompt_classification": report.multi_prompt_classification,
            "max_curl": max_curl,
            "max_frobenius": max_frob,
            "jackpot_ascent_ratio": report.jackpot_ascent_ratio,
            "passed": bool(passed),
            "runtime_ms": rt * 1000.0,
            "report": r_dict,
        }
    else:
        max_curl = float(getattr(report, "max_curl", r_dict.get("on_policy_max_curl", 0.0)))
        max_frob = float(getattr(report, "max_frobenius", abs(r_dict.get("on_policy_frobenius", 0.0))))
        entry = {
            "nodeid": nodeid,
            "kind": kind,
            "name": str(getattr(report, "name", kind)),
            "dtype": str(getattr(report, "dtype", "unknown")),
            "regime": str(getattr(report, "regime", "graded")),
            "classification": str(getattr(report, "classification", "PREFERENCE")),
            "multi_prompt_classification": str(getattr(report, "multi_prompt_classification", "N/A")),
            "max_curl": max_curl,
            "max_frobenius": max_frob,
            "jackpot_ascent_ratio": r_dict.get("jackpot_ascent_ratio", None),
            "passed": bool(passed),
            "runtime_ms": rt * 1000.0,
            "report": r_dict,
        }
    store.append(entry)


class RLAuditProbeFixture:
    """Per-test helper returned by the `rl_audit_probe` pytest fixture."""

    def __init__(self, request: Any) -> None:
        self._request = request
        self._config = request.config
        self._node = request.node
        self._nodeid = str(request.node.nodeid)

    def _merged(self, defaults: dict[str, Any], call_kwargs: dict[str, Any], allowed: set[str]) -> dict[str, Any]:
        return _merge_options(
            defaults,
            call_kwargs,
            _marker_kwargs(self._node),
            _cli_overrides(self._config),
            allowed_keys=allowed,
        )

    def advantage(self, fn: Callable[..., Any], **kwargs: Any) -> Any:
        """Run `probe_torch_advantage` with merged marker/CLI defaults and record the scorecard entry."""
        tp = _load_torch_probe_or_skip()
        allowed = {
            "regime",
            "dtype",
            "group_size",
            "eps",
            "multi_context",
            "atol_curl",
            "atol_frobenius",
            "device",
            "name",
            "seed",
            "check_lengths",
            "check_batch_coupling",
            "exact_bf16_crosscheck",
        }
        opts = self._merged({"regime": "graded", "dtype": "float32", "group_size": 4}, kwargs, allowed)
        report = tp.probe_torch_advantage(fn, **opts)
        _record_report(
            self._config,
            nodeid=self._nodeid,
            kind="torch_advantage",
            report=report,
            passed=(not report.blocking),
        )
        return report

    def loss(self, loss_fn: Callable[..., Any], **kwargs: Any) -> Any:
        """Run `probe_torch_loss` with merged marker/CLI defaults and record the scorecard entry."""
        tp = _load_torch_probe_or_skip()
        allowed = {
            "regime",
            "dtype",
            "group_size",
            "multi_context",
            "atol_curl",
            "atol_frobenius",
            "off_policy_shift",
            "seq_length",
            "device",
            "name",
        }
        opts = self._merged({"regime": "graded", "dtype": "float32", "group_size": 4}, kwargs, allowed)
        report = tp.probe_torch_loss(loss_fn, **opts)
        _record_report(
            self._config,
            nodeid=self._nodeid,
            kind="torch_loss",
            report=report,
            passed=(not report.blocking),
        )
        return report

    def preference_loss(self, loss_fn: Callable[..., Any], **kwargs: Any) -> Any:
        """Run `probe_torch_preference_loss` and record the scorecard entry."""
        tp = _load_torch_probe_or_skip()
        allowed = {"beta", "dtype", "device", "name"}
        opts = self._merged({"beta": 0.1, "dtype": "float32"}, kwargs, allowed)
        report = tp.probe_torch_preference_loss(loss_fn, **opts)
        _record_report(
            self._config,
            nodeid=self._nodeid,
            kind="torch_preference_loss",
            report=report,
            passed=(not report.blocking),
        )
        return report

    def python_estimator(self, fn_or_preset: str | Callable[..., Any], **kwargs: Any) -> CurlProbeReport:
        """Run pure-Python zero-dependency `curl_probe.probe_estimator` and record the report."""
        allowed = {"name", "reward_regime", "tol"}
        call_kw = dict(kwargs)
        if "regime" in call_kw and "reward_regime" not in call_kw:
            call_kw["reward_regime"] = call_kw.pop("regime")
        if "atol_curl" in call_kw and "tol" not in call_kw:
            call_kw["tol"] = call_kw.pop("atol_curl")

        mk = _marker_kwargs(self._node)
        cli = _cli_overrides(self._config)
        if "regime" in mk:
            mk["reward_regime"] = mk.pop("regime")
        if "atol_curl" in mk:
            mk["tol"] = mk.pop("atol_curl")
        if "regime" in cli:
            cli["reward_regime"] = cli.pop("regime")
        if "atol_curl" in cli:
            cli["tol"] = cli.pop("atol_curl")

        opts = _merge_options({"reward_regime": "graded", "tol": 1e-9}, call_kw, mk, cli, allowed_keys=allowed)
        t0 = time.perf_counter()
        report = probe_estimator(fn_or_preset, **opts)
        elapsed = time.perf_counter() - t0
        _record_report(
            self._config,
            nodeid=self._nodeid,
            kind="python_estimator",
            report=report,
            passed=(not report.blocking),
            runtime_seconds=elapsed,
        )
        return report

    def assert_python_exact(self, fn_or_preset: str | Callable[..., Any], **kwargs: Any) -> CurlProbeReport:
        """Assert Level-0 exactness using the pure-Python zero-dependency `curl_probe` engine."""
        strict = bool(
            _merge_options({"strict": False}, kwargs, _marker_kwargs(self._node), _cli_overrides(self._config)).get(
                "strict", False
            )
        )
        report = self.python_estimator(fn_or_preset, **kwargs)
        failed = report.blocking or (strict and report.classification != LEVEL_0_EXACT)
        if failed:
            # Update recorded pass status to False if strict turned a binary pass into a failure
            store = getattr(self._config, "_rl_audit_reports", [])
            if store:
                store[-1]["passed"] = False
            prov = "; ".join(report.lean_provenance)
            raise AssertionError(
                f"RL-Audit pure-Python exactness check FAILED for {report.name!r}: "
                f"classification={report.classification}, multi_prompt={report.multi_prompt_classification}, "
                f"jackpot={report.jackpot_ascent_ratio:.4f}.\n  Lean provenance: {prov}\n  Fix hint: {report.fix_hint}"
            )
        return report

    def assert_exact(
        self,
        fn: str | Callable[..., Any],
        *,
        backend: str = "auto",
        **kwargs: Any,
    ) -> Any:
        """Assert Level-0 exactness for either a PyTorch callable (`torch_probe`) or pure-Python callable/preset."""
        if isinstance(fn, str) or backend == "python":
            return self.assert_python_exact(fn, **kwargs)

        if backend == "auto":
            try:
                tp = importlib.import_module("rl_audit.torch_probe")
            except ImportError:
                if _can_run_as_pure_python_estimator(fn):
                    return self.assert_python_exact(fn, **kwargs)
                _load_torch_probe_or_skip()
                raise  # unreachable when pytest.skip triggers
        else:
            tp = _load_torch_probe_or_skip()

        allowed = {
            "regime",
            "dtype",
            "group_size",
            "eps",
            "multi_context",
            "atol_curl",
            "atol_frobenius",
            "allow_jackpot_reversal",
            "is_loss",
            "strict",
            "check_batch_coupling",
            "device",
            "name",
        }
        opts = self._merged(
            {"regime": "graded", "dtype": "float32", "group_size": 4, "atol_curl": 1e-6, "multi_context": True},
            kwargs,
            allowed,
        )
        try:
            report = tp.assert_exact_gradient(fn, **opts)
        except tp.RLAuditAssertionError as exc:
            _record_report(
                self._config,
                nodeid=self._nodeid,
                kind="torch_loss" if opts.get("is_loss") else "torch_advantage",
                report=exc.report,
                passed=False,
            )
            raise
        except (TypeError, AttributeError):
            if backend == "auto" and not opts.get("is_loss") and _can_run_as_pure_python_estimator(fn):
                return self.assert_python_exact(fn, **kwargs)
            raise

        _record_report(
            self._config,
            nodeid=self._nodeid,
            kind="torch_loss" if opts.get("is_loss") else "torch_advantage",
            report=report,
            passed=True,
        )
        return report

    def check_ast(self, path_or_source: str | Path, **kwargs: Any) -> AstGateReport:
        """Run the zero-dependency static AST LOO/precision gate on a file path or Python source string."""
        if isinstance(path_or_source, Path) or (
            isinstance(path_or_source, str) and ("\n" not in path_or_source) and ("::" in path_or_source or Path(path_or_source).exists())
        ):
            return audit_file(path_or_source, **kwargs)
        return audit_source(str(path_or_source), **kwargs)


# ---------------------------------------------------------------------------
# Pytest Hooks (`pytest11` Entry Point)
# ---------------------------------------------------------------------------


def pytest_addoption(parser: Any) -> None:
    """Register `rl-audit` CLI options."""
    group = parser.getgroup("rl-audit", "FormalRL-Audit exact gradient & precision verification")
    group.addoption(
        "--rl-audit-regime",
        action="store",
        choices=("graded", "binary"),
        default=None,
        help="Override RL-Audit reward regime (graded|binary).",
    )
    group.addoption(
        "--rl-audit-dtype",
        action="store",
        choices=("float64", "float32", "bfloat16"),
        default=None,
        help="Override RL-Audit PyTorch tensor dtype (float64|float32|bfloat16).",
    )
    group.addoption(
        "--rl-audit-atol-curl",
        action="store",
        type=float,
        default=None,
        help="Override RL-Audit curl absolute tolerance.",
    )
    group.addoption(
        "--rl-audit-strict",
        action="store_true",
        default=False,
        help="Fail on Level-1 conformal warnings or graded obstructions even in binary mode.",
    )
    group.addoption(
        "--rl-audit-report",
        action="store",
        metavar="PATH",
        default=None,
        help="Write JSON scorecard report of all rl-audit probes executed during this session.",
    )


def pytest_configure(config: Any) -> None:
    """Register `@pytest.mark.rl_exact_gradient` marker and session report collector."""
    config.addinivalue_line(
        "markers",
        "rl_exact_gradient(regime='graded', dtype='float32', atol_curl=1e-6, atol_frobenius=1e-6, "
        "group_size=4, multi_context=True, is_loss=False, allow_jackpot_reversal=False, strict=False, "
        "backend='auto'): "
        "Verify that an RL advantage estimator or loss is Level-0 exact (dω == 0, ω ∧ dω == 0).",
    )
    config._rl_audit_reports = []


@_fixture_decorator
def rl_audit_probe(request: Any) -> RLAuditProbeFixture:
    """Pytest fixture providing PyTorch and pure-Python FormalRL-Audit probes."""
    return RLAuditProbeFixture(request)


@_hookimpl_decorator(tryfirst=True)
def pytest_pyfunc_call(pyfuncitem: Any) -> bool | None:
    """Support zero-boilerplate return-callable tests decorated with `@pytest.mark.rl_exact_gradient`."""
    marker = pyfuncitem.get_closest_marker("rl_exact_gradient")
    if marker is None:
        return None

    testfunction = pyfuncitem.obj
    if inspect.iscoroutinefunction(testfunction):
        return None

    funcargs = pyfuncitem.funcargs
    argnames = pyfuncitem._fixtureinfo.argnames
    testargs = {arg: funcargs[arg] for arg in argnames}

    returned = testfunction(**testargs)
    if returned is None:
        return True

    if callable(returned) or isinstance(returned, str):
        # Reuse RLAuditProbeFixture logic cleanly so marker + CLI overrides + reporting are uniform
        class _MiniReq:
            def __init__(self, item: Any) -> None:
                self.config = item.config
                self.node = item

        helper = RLAuditProbeFixture(_MiniReq(pyfuncitem))
        backend = marker.kwargs.get("backend", "auto")
        call_kw = {k: v for k, v in marker.kwargs.items() if k != "backend"}
        helper.assert_exact(returned, backend=backend, **call_kw)
        return True

    raise TypeError(
        f"@pytest.mark.rl_exact_gradient test {pyfuncitem.nodeid!r} returned unsupported object of type "
        f"{type(returned).__name__!r}; return either None or a callable/preset to probe."
    )


def pytest_terminal_summary(terminalreporter: Any, exitstatus: int, config: Any) -> None:
    """Print crisp FormalRL-Audit Scorecard table and optionally write `--rl-audit-report` JSON."""
    del exitstatus
    reports: list[dict[str, Any]] = getattr(config, "_rl_audit_reports", [])
    report_path = config.getoption("--rl-audit-report", default=None)

    if not reports and not report_path:
        return

    if reports:
        terminalreporter.write_sep("=", "FormalRL-Audit Scorecard")
        header = (
            f"{'Estimator':<28} {'Dtype':<14} {'max|dω|':>10} {'|ω∧dω|':>10} "
            f"{'Jackpot':>9} {'Level':<11} {'Status':<6} {'Time':>7}"
        )
        terminalreporter.write_line(header)
        terminalreporter.write_line("-" * len(header))
        for rec in reports:
            est = str(rec["name"])[:27]
            dt = str(rec["dtype"]).removeprefix("torch.")[:13]
            curl_s = f"{float(rec['max_curl']):.2e}"
            frob_s = f"{float(rec['max_frobenius']):.2e}"
            jp = rec.get("jackpot_ascent_ratio")
            jp_s = f"{float(jp):+.2f}x" if jp is not None else "n/a"
            cls_raw = str(rec["classification"])
            lvl = (
                "LEVEL_0"
                if "LEVEL_0" in cls_raw
                else "LEVEL_1"
                if "LEVEL_1" in cls_raw
                else "LEVEL_2"
                if "LEVEL_2" in cls_raw
                else cls_raw[:10]
            )
            status = "PASS" if rec["passed"] else "FAIL"
            ms_s = f"{float(rec['runtime_ms']):.1f}ms"
            terminalreporter.write_line(
                f"{est:<28} {dt:<14} {curl_s:>10} {frob_s:>10} {jp_s:>9} {lvl:<11} {status:<6} {ms_s:>7}"
            )

    if report_path:
        out_p = Path(report_path)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        n_pass = sum(1 for r in reports if r["passed"])
        payload = {
            "schema_version": "1.0.0",
            "summary": {
                "total": len(reports),
                "passed": n_pass,
                "failed": len(reports) - n_pass,
            },
            "probes": reports,
        }
        out_p.write_text(json.dumps(payload, indent=2, sort_keys=False), encoding="utf-8")
        terminalreporter.write_line(f"FormalRL-Audit JSON scorecard written to: {out_p}")
