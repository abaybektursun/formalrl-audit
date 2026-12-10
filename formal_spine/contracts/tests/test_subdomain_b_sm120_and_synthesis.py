"""Test 2 & Test 3: Vault Bridge, SRAM Cross-Check, SM90->SM120 Overflow & Retiling, Kill-Chains, and Top-3 Synthesis."""

from __future__ import annotations

import os

from audit_vault_sram import run_vault_sram_audit
from halo_contracts.graph.primitives_29 import (
    CORE_29_IDS,
    PILLAR1_LAWS,
    build_auxiliary_morphisms,
    build_primitives_29,
)
from halo_contracts.graph.propagator import CompositionGraph, evaluate_node, retile_for_arch
from halo_contracts.graph.synthesizer import KernelSynthesizer
from halo_contracts.graph.vault_bridge import VaultBridge
from halo_contracts.schemas.kernel_morphism import ARCH_SPECS


def test_vault_bridge_and_29_primitives_grounding() -> None:
    bridge = VaultBridge()
    prims = build_primitives_29(bridge)
    assert len(prims) == 29
    assert tuple(prims.keys()) == CORE_29_IDS
    assert len(PILLAR1_LAWS) == 6

    # Track breakdown: A[8] + C[6] + D[6] + H[6] + I[3] = 29
    counts = {t: sum(1 for m in prims.values() if m.track == t) for t in ("A", "C", "D", "H", "I")}
    assert counts == {"A": 8, "C": 6, "D": 6, "H": 6, "I": 3}

    # Every core primitive links to an existing live vault theorem manuscript
    for tid, m in prims.items():
        assert m.vault_theorem_path and os.path.exists(m.vault_theorem_path), f"Missing theorem path for {tid}"

    # Verify live resolution of key vault kills
    for kid in ("KILL-H9-3", "KILL-G1-P1", "KILL-I4"):
        rec = bridge.resolve_kill(kid)
        assert rec is not None, f"Failed to resolve {kid} from live REGISTRY.json"
        assert rec["doc_path"] and os.path.exists(rec["doc_path"])


def test_vault_sram_ground_truth_audit() -> None:
    report = run_vault_sram_audit()
    assert report["matched_within_5pct"] >= 25
    assert report["mismatches_count"] == 0
    assert report["auxiliary_i4_check"]["exact_match"] is True


def test_sm90_to_sm120_overflow_detection_and_retiling() -> None:
    bridge = VaultBridge()
    prims = build_primitives_29(bridge)
    aux = build_auxiliary_morphisms(bridge)

    sm90_limit = ARCH_SPECS["SM90"].max_smem_bytes
    sm120_limit = ARCH_SPECS["SM120"].max_smem_bytes
    assert sm90_limit == 227 * 1024
    assert sm120_limit == 99 * 1024

    overflowing: list[str] = []
    already_fitting: list[str] = []

    for tid in CORE_29_IDS:
        m = prims[tid]
        ev90 = evaluate_node(m, "SM90")
        assert ev90.sram_bytes <= sm90_limit, f"{tid} unexpectedly exceeds SM90: {ev90.sram_bytes}"
        assert ev90.valid, f"{tid} failed on SM90: {ev90.violations}"

        rt = retile_for_arch(m, target_arch="SM120", source_arch="SM90")
        if rt.overflowed_target:
            overflowing.append(tid)
        else:
            already_fitting.append(tid)

        assert rt.retiled_valid, f"{tid} failed SM120 retiling: {rt.reason}"
        assert rt.retiled_sram_bytes is not None and rt.retiled_sram_bytes <= sm120_limit
        ev120 = evaluate_node(m, "SM120", params=rt.retiled_params)
        assert ev120.valid, f"{tid} retiled config invalid on SM120: {ev120.violations}"

    # Verify the exact set of primitives that naturally fit <= 99 KiB vs overflow SM120
    assert set(already_fitting) == {"C7", "D1", "H2", "H10", "I2", "I3"}
    assert len(overflowing) == 23

    # Verify I4 is rejected on SM90 (KILL-I4-dv-split) but retiles cleanly on SM120 (<= 99 KiB)
    i4 = aux["THM-I4-SM120"]
    ev_i4_sm90 = evaluate_node(i4, "SM90")
    assert not ev_i4_sm90.valid
    assert any(v.kill_ref == "KILL-I4-dv-split" for v in ev_i4_sm90.violations)

    rt_i4_sm120 = retile_for_arch(i4, target_arch="SM120", source_arch="SM90")
    assert rt_i4_sm120.overflowed_target is True
    assert rt_i4_sm120.retiled_valid is True
    assert rt_i4_sm120.retiled_sram_bytes is not None and rt_i4_sm120.retiled_sram_bytes <= sm120_limit


def test_kill_chain_automatic_rejections() -> None:
    bridge = VaultBridge()
    prims = build_primitives_29(bridge)
    aux = build_auxiliary_morphisms(bridge)

    # 1) KILL-H9-3: Slot-keyed SR inside H9 halting compaction MUST be rejected
    cg_bad_h9 = CompositionGraph("bad_h9_slot_sr", arch="SM90")
    k_h9 = cg_bad_h9.add_morphism(prims["H9"])
    k_slot = cg_bad_h9.add_morphism(aux["WITNESS-SLOT-SR"])
    cg_bad_h9.connect(k_h9, k_slot, mode="sequential")
    res_bad_h9 = cg_bad_h9.propagate()
    assert not res_bad_h9.valid
    assert any(v.law_id == "P1-5" and v.kill_ref == "KILL-H9-3" for v in res_bad_h9.violations)

    # Replacing slot-keyed SR with THM-H10 keyed SR PASSES cleanly
    cg_good_h9 = CompositionGraph("good_h9_keyed_h10", arch="SM90")
    k_h9g = cg_good_h9.add_morphism(prims["H9"])
    k_h10 = cg_good_h9.add_morphism(prims["H10"])
    cg_good_h9.connect(k_h9g, k_h10, mode="sequential")
    res_good_h9 = cg_good_h9.propagate()
    assert res_good_h9.valid, f"Unexpected violations: {res_good_h9.violations}"
    assert res_good_h9.unbiased_preserved is True
    assert res_good_h9.propagated_bias_bound == 0.0

    # 2) KILL-G1-P1: Deterministic RTN inside G6 remat planner MUST be rejected
    cg_bad_g6 = CompositionGraph("bad_g6_rtn", arch="SM90")
    k_rtn = cg_bad_g6.add_morphism(aux["WITNESS-RTN-STORAGE"])
    k_g6 = cg_bad_g6.add_morphism(aux["THM-G6"])
    cg_bad_g6.connect(k_rtn, k_g6, mode="sequential")
    res_bad_g6 = cg_bad_g6.propagate()
    assert not res_bad_g6.valid
    assert any(v.law_id == "P1-6" and v.kill_ref == "KILL-G1-P1" for v in res_bad_g6.violations)

    # Replacing RTN with unbiased THM-H10 (or THM-I3) in G6 remat PASSES cleanly
    cg_good_g6 = CompositionGraph("good_g6_h10", arch="SM90")
    k_h10_g6 = cg_good_g6.add_morphism(prims["H10"])
    k_g6_ok = cg_good_g6.add_morphism(aux["THM-G6"])
    cg_good_g6.connect(k_h10_g6, k_g6_ok, mode="sequential")
    res_good_g6 = cg_good_g6.propagate()
    assert res_good_g6.valid, f"Unexpected violations: {res_good_g6.violations}"
    assert res_good_g6.unbiased_preserved is True


def test_fused_composition_smem_propagation() -> None:
    bridge = VaultBridge()
    prims = build_primitives_29(bridge)

    # Naive fused H10 ⊗ I3 with no buffer reuse: 96 + 24.06 = 120.06 KiB > 99 KiB SM120 -> caught!
    cg_ovf = CompositionGraph("fused_h10_i3_no_reuse", arch="SM120")
    a = cg_ovf.add_morphism(prims["H10"])
    b = cg_ovf.add_morphism(prims["I3"])
    cg_ovf.connect(a, b, mode="fused", shared_buffer_savings_bytes=0)
    res_ovf = cg_ovf.propagate()
    assert not res_ovf.valid
    assert any(v.law_id == "P1-1" for v in res_ovf.violations)

    # Fused H10 ⊗ I3 with in-place output buffer reuse (I3's 24.06 KiB aliases inside H10's 32 KiB output tile):
    # effective savings clamped to min(sram(H10), sram(I3)) = 24640 B -> combined peak = 98304 B (96.0 KiB <= 99 KiB) -> PASS!
    cg_ok = CompositionGraph("fused_h10_i3_shared_buf", arch="SM120")
    a2 = cg_ok.add_morphism(prims["H10"])
    b2 = cg_ok.add_morphism(prims["I3"])
    cg_ok.connect(a2, b2, mode="fused", shared_buffer_savings_bytes=32768)
    res_ok = cg_ok.propagate()
    assert res_ok.valid, f"Unexpected violations: {res_ok.violations}"
    assert res_ok.peak_sram_bytes == 98304
    assert res_ok.edges[0]["combined_sram_bytes"] == 98304


def test_top3_target_synthesis_and_backward_synthesis() -> None:
    synth = KernelSynthesizer()

    # Top-3 target compositions on SM120 (99 KiB) AND SM90 (227 KiB)
    for arch in ("SM120", "SM90"):
        top3 = synth.synthesize_top3_targets(arch=arch)  # type: ignore[arg-type]
        assert len(top3) == 3
        for name, pipe in top3.items():
            assert pipe.validation.valid, f"{name} failed on {arch}: {pipe.validation.violations}"
            assert pipe.validation.peak_sram_bytes <= ARCH_SPECS[arch].max_smem_bytes
            assert pipe.validation.all_vec4_aligned is True
            if arch == "SM120" and "target_3" in name:
                assert "THM-I4-SM120" in pipe.stages

    # Backward synthesis: start from G6 remat planner requiring unbiased bitwise-compaction SR on SM120
    bwd = synth.synthesize_backward(
        name="backward_g6_compaction_safe_sm120",
        target_role="remat_planner",
        upstream_roles=["frontend_compaction", "quant_sr"],
        arch="SM120",
        require_unbiased_sr=True,
        require_bitwise_compaction=True,
        prefer_ids=["H9", "H10", "G6"],
        auto_retile=True,
    )
    assert bwd.direction == "backward"
    assert bwd.validation.valid, f"Backward synthesis failed: {bwd.validation.violations}"
    assert "THM-H10" in bwd.stages
    assert bwd.validation.unbiased_preserved is True
    assert bwd.validation.peak_sram_bytes <= ARCH_SPECS["SM120"].max_smem_bytes
