"""Unit and regression tests for the FormalRL-Audit-36 (35+1 closed) living paper registry."""

from __future__ import annotations

import copy
import json
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "registry"))

import validate_registry as vr  # noqa: E402


EXPECTED_36_SLUGS = {
    # Tier 1: Classic RL Canon (8)
    "reinforce_williams_1992",
    "nota_thomas_1906_07073",
    "npg_kakade_2001",
    "trpo_1502_05477",
    "gae_1506_02438",
    "ppo_1707_06347",
    "sac_1801_01290",
    "vtrace_impala_1802_01561",
    # Tier 2: RLHF & Preference Optimization (7 = 6 core + #36 InstructGPT/BT)
    "instructgpt_bt_2203_02155",
    "dpo_2305_18290",
    "ipo_2310_12036",
    "kto_2402_01306",
    "simpo_2405_14734",
    "orpo_2403_07691",
    "nash_md_2312_00886",
    # Tier 3: RLVR & Reasoning RL (13)
    "grpo_2402_03300",
    "rloo_2402_14740",
    "dr_grpo_2503_20783",
    "dapo_2503_14476",
    "gspo_2507_18071",
    "cispo_2506_13585",
    "reinforce_pp_vapo_2501_03262",
    "clip_cov_2505_22617",
    "exgrpo_2510_02245",
    "ar3po_2509_25808",
    "alp_2506_05256",
    "ddca_2602_02099",
    "tis_mis_2512_23075",
    # Tier 4: Tree Credit, Shrinkage & Quantization (8)
    "tempo_2509_18314",
    "treepo_2508_17445",
    "bpo_2607_14171",
    "rtmc_2604_11037",
    "ebpo_2602_05165",
    "zeng_js_rlvr_2511_03710",
    "fair_cast_2610_41073",
    "nvidia_sr_2611_13545",
}


def _load_card(slug: str) -> dict:
    path = vr.CARDS_DIR / f"{slug}.json"
    return json.loads(path.read_text(encoding="utf-8"))


def test_full_registry_passes_validator() -> None:
    ok, errors, _warnings, stats = vr.validate_registry(require_reproducers=True)
    assert ok, f"Registry validation failed: {errors}"
    assert stats["cards_checked"] == 36
    assert stats["lean_certs_loaded"] >= 432
    assert stats["proven_lean_refs_verified"] >= 200
    assert stats["wave6_refs_tracked"] == 0


def test_exact_36_cards_and_zero_queued_or_partial() -> None:
    actual_slugs = {p.stem for p in vr.CARDS_DIR.glob("*.json")}
    assert actual_slugs == EXPECTED_36_SLUGS

    index = json.loads(vr.INDEX_PATH.read_text(encoding="utf-8"))
    assert index["total_papers"] == 36
    assert index["detailed_cards_count"] == 36
    assert index["queued_count"] == 0
    assert len(index["entries"]) == 36
    assert index["counts_by_audit_status"] == {"PROVEN_LEAN": 36}
    assert index["counts_by_badge"] == {
        "CERTIFIED_LEAN": 7,
        "CONDITIONALLY_VALID": 21,
        "HEURISTIC_NO_PROOF": 8,
    }
    assert index["counts_by_tier"] == {
        "tier1_classic": 8,
        "tier2_preference_opt": 7,
        "tier3_rlvr": 13,
        "tier4_tree_shrinkage_quant": 8,
    }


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
    assert alp["venue"] == "NeurIPS 2025 Workshop on Efficient Reasoning (Spotlight)"

    tempo = _load_card("tempo_2509_18314")
    assert tempo["arxiv_id"] == "2509.18314"
    assert tempo["venue"] == "ACL Findings 2026"

    nt = _load_card("nota_thomas_1906_07073")
    assert nt["arxiv_id"] == "1906.07073"
    assert nt["venue"] == "AAMAS 2020"

    bt = _load_card("instructgpt_bt_2203_02155")
    assert bt["arxiv_id"] == "2203.02155"
    assert bt["venue"] == "NeurIPS 2022"


def test_non_negotiable_attribution_calibrations() -> None:
    # ExGRPO: App. D.2 Theorem 1 holds literally; binary is L0_EXACT (Phi(P) potential);
    # App. D.2 Remark is overscoped under std norm at K=2 on graded rewards.
    exgrpo = _load_card("exgrpo_2510_02245")
    assert exgrpo["badge"] == "CONDITIONALLY_VALID"
    assert set(exgrpo["finding_tags"]) == {
        "SCOPE_BOUNDARY_IDENTIFIED",
        "REMARK_OVERSCOPED",
    }
    assert "LITERAL_THEOREM_REFUTED" not in exgrpo["finding_tags"]
    assert "REMARK_REFUTED" not in exgrpo["finding_tags"]
    assert "IMPLEMENTATION_DRIFT" not in exgrpo["finding_tags"]
    assert exgrpo["cohomological_level"]["binary"] == "L0_EXACT"
    assert exgrpo["claimed_result"]["formal_claim_exists"] is True
    assert "replay introduces no bias" in exgrpo["obstruction_summary"].lower()
    assert "sq-exgrpo-clip" in exgrpo["zero_overhead_fix"]["name"].lower()
    assert "no-op" in exgrpo["obstruction_summary"].lower()
    # Ensure AR3PO / KernelForge / Scarf-Lo conflations are removed from ExGRPO's card
    exgrpo_raw = json.dumps(exgrpo).lower()
    assert "-708/125" not in exgrpo_raw
    assert "kernelforge" not in exgrpo_raw
    assert "scarf" not in exgrpo_raw

    # No card uses stale CVD_SCHEDULED or PENDING_AUTHOR_NOTIFICATION status
    for slug in EXPECTED_36_SLUGS:
        card = _load_card(slug)
        assert card["author_disclosure_status"] not in (
            "CVD_SCHEDULED",
            "PENDING_AUTHOR_NOTIFICATION",
        ), slug

    # Heuristics / prose definitions without formal proof claims (never over-tagged as LITERAL_THEOREM_REFUTED)
    for slug in ("alp_2506_05256", "ddca_2602_02099", "clip_cov_2505_22617", "reinforce_pp_vapo_2501_03262", "rtmc_2604_11037"):
        card = _load_card(slug)
        assert card["badge"] == "HEURISTIC_NO_PROOF", slug
        assert "IMPLICIT_GUARANTEE_BROKEN" in card["finding_tags"], slug
        assert "LITERAL_THEOREM_REFUTED" not in card["finding_tags"], slug
        assert card["claimed_result"]["formal_claim_exists"] is False, slug

    # Conditionally valid papers with explicit praise of valid scope
    for slug in (
        "grpo_2402_03300",
        "ar3po_2509_25808",
        "fair_cast_2610_41073",
        "dpo_2305_18290",
        "ipo_2310_12036",
        "kto_2402_01306",
        "ppo_1707_06347",
        "vtrace_impala_1802_01561",
        "ebpo_2602_05165",
        "bpo_2607_14171",
    ):
        card = _load_card(slug)
        assert card["badge"] == "CONDITIONALLY_VALID", slug
        assert "SCOPE_BOUNDARY_IDENTIFIED" in card["finding_tags"], slug
        assert "LITERAL_THEOREM_REFUTED" not in card["finding_tags"], slug

    # Sharp attribution calibrations for EBPO, BPO, and KTO
    ebpo = _load_card("ebpo_2602_05165")
    assert ebpo["finding_tags"] == ["SCOPE_BOUNDARY_IDENTIFIED"]
    assert ebpo["claimed_result"]["formal_claim_exists"] is True
    assert "Theorem 3.3" in ebpo["claimed_result"]["summary"]

    bpo_tags = _load_card("bpo_2607_14171")
    assert set(bpo_tags["finding_tags"]) == {"IMPLEMENTATION_DRIFT", "SCOPE_BOUNDARY_IDENTIFIED"}
    assert bpo_tags["claimed_result"]["formal_claim_exists"] is True

    kto_tags = _load_card("kto_2402_01306")
    assert kto_tags["finding_tags"] == ["SCOPE_BOUNDARY_IDENTIFIED"]
    assert kto_tags["claimed_result"]["formal_claim_exists"] is True

    # Fair Cast vs THM-C2 Q1 attribution boundary
    fc = _load_card("fair_cast_2610_41073")
    assert "on-grid" in fc["valid_scope"].lower()
    assert "THM-C2" in fc["obstruction_summary"]
    assert "NOT Fair Cast on-grid" in fc["obstruction_summary"]

    # BPO BLUP(k) attribution honesty + Wave 7 3-action reversal
    bpo = _load_card("bpo_2607_14171")
    assert "THM-E11" in bpo["obstruction_summary"]
    assert "Theorem 4.3" in bpo["valid_scope"]
    assert "-7/4" in bpo["obstruction_summary"]

    # Wave-1 precision & scoping calibrations (GRPO, GSPO, REINFORCE++, DAPO)
    grpo = _load_card("grpo_2402_03300")
    assert grpo["cohomological_level"]["binary"] == "L2_FROBENIUS_NON_INTEGRABLE"
    assert "1/|o_i|" in grpo["cohomological_level"]["details"]
    assert "length-free" in grpo["valid_scope"].lower()
    assert "2510.13651" in grpo["valid_scope"]
    assert "miracle" not in grpo["valid_scope"].lower()

    gspo = _load_card("gspo_2507_18071")
    assert gspo["cohomological_level"]["binary"] == "L2_FROBENIUS_NON_INTEGRABLE"
    assert "1/|y_i|" in gspo["cohomological_level"]["details"]
    assert "matches the sequence-level policy gradient" not in gspo["cohomological_level"]["details"].lower()

    dapo = _load_card("dapo_2503_14476")
    assert dapo["cohomological_level"]["binary"] == "L2_FROBENIUS_NON_INTEGRABLE"
    assert "integrating factor z" in dapo["cohomological_level"]["details"].lower()
    assert "1 / sum" in dapo["cohomological_level"]["details"].lower()

    # Six Wave 7-9 mathematical trap calibrations (§0.3)
    rpp = _load_card("reinforce_pp_vapo_2501_03262")
    assert rpp["cohomological_level"]["binary"] == "L2_FROBENIUS_NON_INTEGRABLE"
    assert "zero curl" in rpp["valid_scope"].lower()
    assert "token-level" in rpp["cohomological_level"]["details"].lower()
    assert "baseline" in rpp["cohomological_level"]["details"].lower()
    assert "miracle" not in rpp["cohomological_level"]["details"].lower()
    assert "miracle" not in rpp["valid_scope"].lower()

    ipo = _load_card("ipo_2310_12036")
    assert "invariant" in ipo["valid_scope"].lower()
    assert "(1/5, -1/5)" in ipo["obstruction_summary"]

    kto = _load_card("kto_2402_01306")
    assert "detaching" in kto["cohomological_level"]["details"].lower()
    assert "semi-gradient" in kto["obstruction_summary"].lower()

    orpo = _load_card("orpo_2403_07691")
    assert "cancels" in orpo["valid_scope"].lower()
    assert "1/(2*(1-P))" in orpo["obstruction_summary"]

    ppo = _load_card("ppo_1707_06347")
    assert "single-state" in ppo["valid_scope"].lower()
    assert "-3/10" in ppo["obstruction_summary"]

    vt = _load_card("vtrace_impala_1802_01561")
    assert "1 - (1 - gamma)*Z_min" in vt["valid_scope"]
    assert "Scarf/Lo" in vt["obstruction_summary"]


def test_validator_rejects_broken_invariants(tmp_path: Path) -> None:
    schema = json.loads(vr.SCHEMA_PATH.read_text(encoding="utf-8"))
    lean_decls = vr.load_lean_declarations(vr.LEAN_CERTS_PATH)
    base_card = _load_card("clip_cov_2505_22617")

    orig_root = vr.REPO_ROOT
    try:
        vr.REPO_ROOT = tmp_path
        declared_mods = vr.load_declared_reproducer_modules()

        # 1. HEURISTIC_NO_PROOF cannot carry LITERAL_THEOREM_REFUTED
        bad1 = copy.deepcopy(base_card)
        bad1["finding_tags"] = ["LITERAL_THEOREM_REFUTED"]
        p1 = tmp_path / "clip_cov_2505_22617.json"
        p1.write_text(json.dumps(bad1), encoding="utf-8")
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

        # 4. CERTIFIED_LEAN cannot carry REMARK_REFUTED or REMARK_OVERSCOPED
        bad4 = copy.deepcopy(_load_card("rloo_2402_14740"))
        bad4["finding_tags"] = ["REMARK_OVERSCOPED"]
        p4 = tmp_path / "rloo_2402_14740.json"
        p4.write_text(json.dumps(bad4), encoding="utf-8")
        _, errs4 = vr.validate_card(p4, schema, lean_decls, declared_mods, False, [])
        assert any("REMARK_OVERSCOPED" in e for e in errs4)
    finally:
        vr.REPO_ROOT = orig_root


def test_cli_entrypoint_exits_zero() -> None:
    assert vr.main(["--require-reproducers"]) == 0
