"""Offline verification test suite for the FormalRL-Audit 5-repo forensic stack audit (`stack_audits/`)."""

from __future__ import annotations

import copy
import json
from pathlib import Path
import re
import subprocess
import sys

import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent
STACK_DIR = REPO_ROOT / "stack_audits"
PR_DIR = STACK_DIR / "pr_drafts"

if str(STACK_DIR) not in sys.path:
    sys.path.insert(0, str(STACK_DIR))

from run_stack_audit import main as audit_cli_main  # noqa: E402
from run_stack_audit import validate_findings_dict  # noqa: E402

EXPECTED_REPOS = {"verl", "trl", "openrlhf", "tinker_cookbook", "cleanrl"}
SHA40_RE = re.compile(r"^[0-9a-f]{40}$")
HUNK_RE = re.compile(r"^@@ -\d+(?:,\d+)? \+\d+(?:,\d+)? @@", re.MULTILINE)


@pytest.fixture(scope="module")
def pinned_doc() -> dict:
    path = STACK_DIR / "pinned_commits.json"
    assert path.is_file(), f"Missing {path}"
    return json.loads(path.read_text(encoding="utf-8"))


@pytest.fixture(scope="module")
def findings_doc() -> dict:
    path = STACK_DIR / "findings.json"
    assert path.is_file(), f"Missing {path}"
    return json.loads(path.read_text(encoding="utf-8"))


def test_required_artifacts_exist() -> None:
    expected = [
        STACK_DIR / "schema.json",
        STACK_DIR / "pinned_commits.json",
        STACK_DIR / "run_stack_audit.py",
        STACK_DIR / "findings.json",
        STACK_DIR / "STACK_AUDIT_REPORT.md",
        PR_DIR / "01_huggingface_trl.diff",
        PR_DIR / "02_volcengine_verl.diff",
        PR_DIR / "03_openrlhf.diff",
        PR_DIR / "README_PRS.md",
    ]
    for path in expected:
        assert path.is_file(), f"Required stack audit artifact missing: {path}"
        assert path.stat().st_size > 0, f"Artifact is empty: {path}"


def test_pinned_commits_complete_and_valid(pinned_doc: dict) -> None:
    assert pinned_doc["schema_version"] == "1.0.0"
    assert "pinned_at_utc" in pinned_doc
    repos = pinned_doc["repos"]
    assert set(repos.keys()) == EXPECTED_REPOS
    for name, meta in repos.items():
        assert SHA40_RE.match(meta["commit_sha"]), f"{name} commit_sha invalid: {meta['commit_sha']}"
        assert meta["url"].startswith("https://github.com/")
        assert meta["web_url"].startswith("https://github.com/")
        assert len(meta["commit_date_utc"]) >= 10
        assert len(meta["checkout_timestamp_utc"]) >= 10
        assert isinstance(meta["sparse_paths"], list) and len(meta["sparse_paths"]) >= 1


def test_findings_validate_against_schema(findings_doc: dict) -> None:
    errs = validate_findings_dict(
        findings_doc,
        schema_path=STACK_DIR / "schema.json",
        pinned_path=STACK_DIR / "pinned_commits.json",
    )
    assert errs == [], f"Schema/governance validation errors:\n" + "\n".join(errs)


def test_cli_validate_only_offline_passes() -> None:
    rc = audit_cli_main(["--validate-only", str(STACK_DIR / "findings.json")])
    assert rc == 0


def test_every_implementation_drift_has_reproduced_numeric_witness(findings_doc: dict) -> None:
    drifts = [f for f in findings_doc["findings"] if f["category"] == "IMPLEMENTATION_DRIFT"]
    assert len(drifts) >= 3, "Expected live IMPLEMENTATION_DRIFT findings (RLOO cancellation, SAC tanh, PPO truncation)"
    for f in drifts:
        assert f["severity"] == "PRECISION_DEFECT"
        w = f["live_witness"]
        assert w["reproduced"] is True, f"{f['id']} must be reproduced live"
        assert isinstance(w["measured_error"], (int, float)) and w["measured_error"] > 0, (
            f"{f['id']} must have strictly positive measured_error, got {w['measured_error']!r}"
        )
        assert f["live_probe"]["executed_upstream_code"] is True


def test_positive_certifications_cover_all_five_repos(findings_doc: dict) -> None:
    certified_repos = {f["repo"] for f in findings_doc["findings"] if f["category"] == "CERTIFIED_EXACT"}
    assert certified_repos == EXPECTED_REPOS, f"Expected CERTIFIED_EXACT in all 5 repos, got {certified_repos}"
    # Tinker Cookbook's default compute_advantages must be CERTIFIED_EXACT
    tinker_cert = [f for f in findings_doc["findings"] if f["id"] == "STACK-TINKER-001"]
    assert len(tinker_cert) == 1 and tinker_cert[0]["category"] == "CERTIFIED_EXACT"


def test_validator_fail_closes_governance_violations(findings_doc: dict) -> None:
    # 1. IMPLEMENTATION_DRIFT with measured_error == 0 MUST fail closed
    bad1 = copy.deepcopy(findings_doc)
    drift_entry = next(f for f in bad1["findings"] if f["category"] == "IMPLEMENTATION_DRIFT")
    drift_entry["live_witness"]["measured_error"] = 0.0
    errs1 = validate_findings_dict(bad1, schema_path=STACK_DIR / "schema.json", pinned_path=STACK_DIR / "pinned_commits.json")
    assert any("measured_error > 0" in e for e in errs1), f"Expected fail-close on zero witness error, got {errs1}"

    # 2. IMPLEMENTATION_DRIFT with reproduced == False MUST fail closed
    bad2 = copy.deepcopy(findings_doc)
    drift_entry2 = next(f for f in bad2["findings"] if f["category"] == "IMPLEMENTATION_DRIFT")
    drift_entry2["live_witness"]["reproduced"] = False
    errs2 = validate_findings_dict(bad2, schema_path=STACK_DIR / "schema.json", pinned_path=STACK_DIR / "pinned_commits.json")
    assert any("reproduced == True" in e for e in errs2), f"Expected fail-close on unreproduced drift, got {errs2}"

    # 3. SCOPE_BOUNDARY_IDENTIFIED calling intentional paper default a "bug" MUST fail closed
    bad3 = copy.deepcopy(findings_doc)
    scope_entry = next(f for f in bad3["findings"] if f["category"] == "SCOPE_BOUNDARY_IDENTIFIED")
    scope_entry["obstruction_summary"] = "This paper default is a bug in the codebase."
    errs3 = validate_findings_dict(bad3, schema_path=STACK_DIR / "schema.json", pinned_path=STACK_DIR / "pinned_commits.json")
    assert any("non-accusatory" in e for e in errs3), f"Expected fail-close on accusatory scope prose, got {errs3}"


@pytest.mark.parametrize(
    ("diff_filename", "repo_name", "expected_files"),
    [
        ("01_huggingface_trl.diff", "trl", ["trl/trainer/rloo_trainer.py", "trl/trainer/grpo_config.py"]),
        ("02_volcengine_verl.diff", "verl", ["verl/trainer/ppo/core_algos.py"]),
        (
            "03_openrlhf.diff",
            "openrlhf",
            ["openrlhf/trainer/ppo_utils/experience_maker.py", "openrlhf/models/loss.py"],
        ),
    ],
)
def test_pr_diffs_well_formed_surgical_and_verified(
    diff_filename: str,
    repo_name: str,
    expected_files: list[str],
) -> None:
    diff_path = PR_DIR / diff_filename
    assert diff_path.is_file()
    content = diff_path.read_text(encoding="utf-8")

    # Well-formed git unified diff structure
    assert content.startswith("diff --git "), f"{diff_filename} must start with 'diff --git '"
    assert HUNK_RE.search(content), f"{diff_filename} missing valid unified diff hunk header"
    for rel_file in expected_files:
        assert f"--- a/{rel_file}" in content, f"{diff_filename} missing --- a/{rel_file}"
        assert f"+++ b/{rel_file}" in content, f"{diff_filename} missing +++ b/{rel_file}"

    # Surgical size constraint: strictly < 40 added LoC
    added_lines = [ln for ln in content.splitlines() if ln.startswith("+") and not ln.startswith("+++")]
    assert 1 <= len(added_lines) < 40, f"{diff_filename} must have < 40 added LoC, got {len(added_lines)}"

    # Attribution check
    assert "Bektursun, 2026" in content, f"{diff_filename} must cite Bektursun, 2026"

    # If the ephemeral local clone sandbox exists, verify live `git apply --check` cleanly!
    sandbox_repo = Path("/tmp/rl_audit_stack_sandbox") / repo_name
    if (sandbox_repo / ".git").exists():
        res = subprocess.run(
            ["git", "-C", str(sandbox_repo), "apply", "--check", str(diff_path)],
            capture_output=True,
            text=True,
        )
        assert res.returncode == 0, f"git apply --check failed for {diff_filename}: {res.stderr}"


def test_report_references_all_pinned_shas_and_pr_diffs(pinned_doc: dict) -> None:
    report_text = (STACK_DIR / "STACK_AUDIT_REPORT.md").read_text(encoding="utf-8")
    for repo, meta in pinned_doc["repos"].items():
        assert meta["commit_sha"] in report_text, f"Report missing pinned SHA for {repo}"
    for diff_name in ("01_huggingface_trl.diff", "02_volcengine_verl.diff", "03_openrlhf.diff"):
        assert diff_name in report_text, f"Report missing reference to {diff_name}"
    assert "CERTIFIED_EXACT" in report_text
    assert "SCOPE_BOUNDARY_IDENTIFIED" in report_text
    assert "IMPLEMENTATION_DRIFT" in report_text
