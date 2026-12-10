"""Unit and regression tests for the FormalRL-Audit-35 living paper registry."""

from __future__ import annotations

import copy
import json
import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "registry"))

import validate_registry as vr  # noqa: E402


EXPECTED_21_SLUGS = {
    "grpo_2402_03300",
    "rloo_2402_14740",
    "dapo_2503_14476",
    "gspo_2507_18071",
    "cispo_2506_13585",
    "clip_cov_2505_22617",
    "exgrpo_2510_02245",
    "ar3po_2509_25808",
    "alp_2506_05256",
    "ddca_2602_02099",
    "tis_mis_2512_23075",
    "tempo_2509_18314",
    "treepo_2508_17445",
    "bpo_2607_14171",
    "rtmc_2604_11037",
    "ebpo_2602_05165",
    "zeng_js_rlvr_2511_03710",
    "fair_cast_2610_41073",
    "nvidia_sr_2611_13545",
    "dpo_2305_18290",
    "nota_thomas_1906_07073",
}


def _load_card(slug: str) -> dict:
    path = vr.CARDS_DIR / f"{slug}.json"
    return json.loads(path.read_text(encoding="utf-8"))


def test_full_registry_passes_validator() -> None:
    ok, errors, _warnings, stats = vr.validate_registry(require_reproducers=True)
    assert ok, f"Registry validation failed: {errors}"
    assert stats["cards_checked"] == 21
    assert stats["lean_certs_loaded"] >= 310
    assert stats["proven_lean_refs_verified"] >= 70
    assert stats["wave6_refs_tracked"] == 0


def test_exact_21_cards_and_35_index_entries() -> None:
    actual_slugs = {p.stem for p in vr.CARDS_DIR.glob("*.json")}
    assert actual_slugs == EXPECTED_21_SLUGS

    index = json.loads(vr.INDEX_PATH.read_text(encoding="utf-8"))
    assert index["total_papers"] == 35
    assert index["detailed_cards_count"] == 21
    assert index["queued_count"] == 14
    assert len(index["entries"]) == 35


def test_non_negotiable_venues_and_arxiv_ids() -> None:
    zeng = _load_card("zeng_js_rlvr_2511_03710")
    assert zeng["arxiv_id"] == "2511.03710"
    assert zeng["venue"] == "ICML 2026"
    assert "ICLR" not in zeng["venue"]

    exgrpo = _load_card("exgrpo_2510_02245")
    assert exgrpo["arxiv_id"] == "2510.02245"
    assert exgrpo["venue"] == "ICLR 2026"

    alp = _load_card("alp_2506_05256")
    assert alp["arxiv_id"] == "2506.05256"
    assert "NeurIPS 2025" in alp["venue"] and "ICLR 2026" in alp["venue"]

    tempo = _load_card("tempo_2509_18314")
    assert tempo["arxiv_id"] == "2509.18314"
    assert tempo["venue"] == "ACL Findings 2026"

    nt = _load_card("nota_thomas_1906_07073")
    assert nt["arxiv_id"] == "1906.07073"
    assert nt["venue"] == "AAMAS 2020"


def test_non_negotiable_attribution_calibrations() -> None:
    # Literal published theorems refuted
    for slug in ("exgrpo_2510_02245", "bpo_2607_14171", "rtmc_2604_11037"):
        card = _load_card(slug)
        assert "LITERAL_THEOREM_REFUTED" in card["finding_tags"], slug
        assert card["claimed_result"]["formal_claim_exists"] is True, slug

    # Heuristics without formal proof claims (never over-tagged as LITERAL_THEOREM_REFUTED)
    for slug in ("alp_2506_05256", "ddca_2602_02099", "clip_cov_2505_22617"):
        card = _load_card(slug)
        assert card["badge"] == "HEURISTIC_NO_PROOF", slug
        assert "IMPLICIT_GUARANTEE_BROKEN" in card["finding_tags"], slug
        assert "LITERAL_THEOREM_REFUTED" not in card["finding_tags"], slug
        assert card["claimed_result"]["formal_claim_exists"] is False, slug

    # Conditionally valid papers with explicit praise of valid scope
    for slug in ("grpo_2402_03300", "ar3po_2509_25808", "fair_cast_2610_41073", "dpo_2305_18290"):
        card = _load_card(slug)
        assert card["badge"] == "CONDITIONALLY_VALID", slug
        assert "SCOPE_BOUNDARY_IDENTIFIED" in card["finding_tags"], slug

    # Fair Cast vs THM-C2 Q1 attribution boundary
    fc = _load_card("fair_cast_2610_41073")
    assert "on-grid" in fc["valid_scope"].lower()
    assert "THM-C2" in fc["obstruction_summary"]
    assert "NOT Fair Cast on-grid" in fc["obstruction_summary"]

    # BPO BLUP(k) attribution honesty
    bpo = _load_card("bpo_2607_14171")
    assert "THM-E11" in bpo["obstruction_summary"]
    assert "Theorem 4.3" in bpo["valid_scope"]


def test_validator_rejects_broken_invariants(tmp_path: Path) -> None:
    schema = json.loads(vr.SCHEMA_PATH.read_text(encoding="utf-8"))
    lean_decls = vr.load_lean_declarations(vr.LEAN_CERTS_PATH)
    base_card = _load_card("clip_cov_2505_22617")

    # 1. HEURISTIC_NO_PROOF cannot carry LITERAL_THEOREM_REFUTED
    bad1 = copy.deepcopy(base_card)
    bad1["finding_tags"] = ["LITERAL_THEOREM_REFUTED"]
    p1 = tmp_path / "clip_cov_2505_22617.json"
    p1.write_text(json.dumps(bad1), encoding="utf-8")
    # validate_card computes relative_to(REPO_ROOT), so test inside tmp dir under REPO_ROOT via monkeypatch
    # Instead, invoke _validate_node & check invariant logic by passing REPO_ROOT override
    orig_root = vr.REPO_ROOT
    try:
        vr.REPO_ROOT = tmp_path
        declared_mods = vr.load_declared_reproducer_modules()
        _, errs1 = vr.validate_card(p1, schema, lean_decls, declared_mods, False, [])
        assert any("LITERAL_THEOREM_REFUTED" in e for e in errs1)

        # 2. Non-existent PROVEN_LEAN declaration rejected
        bad2 = copy.deepcopy(base_card)
        bad2["lean_theorems"][0]["declaration"] = "HaloUnified.NonExistent.FakeTheorem"
        p2 = tmp_path / "clip_cov_2505_22617.json"
        p2.write_text(json.dumps(bad2), encoding="utf-8")
        _, errs2 = vr.validate_card(p2, schema, lean_decls, declared_mods, False, [])
        assert any("not found in lean/certificates.json" in e for e in errs2)

        # 3. Path traversal in reproducer script rejected
        bad3 = copy.deepcopy(base_card)
        bad3["reproducer"]["script"] = "reproducers/../../etc/passwd.py"
        p3 = tmp_path / "clip_cov_2505_22617.json"
        p3.write_text(json.dumps(bad3), encoding="utf-8")
        _, errs3 = vr.validate_card(p3, schema, lean_decls, declared_mods, False, [])
        assert any("path traversal" in e for e in errs3)
    finally:
        vr.REPO_ROOT = orig_root


def test_cli_entrypoint_exits_zero() -> None:
    assert vr.main([]) == 0
