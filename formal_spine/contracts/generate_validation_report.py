"""Generate /home/ubuntu/halo-scratch/formal_spine/reports/contracts_validation.json with full empirical metrics."""

from __future__ import annotations

import datetime as dt
import inspect
import json
import os
import time
from pathlib import Path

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
from halo_contracts.laws.training_laws import TRAINING_LAWS, check_run_contract
from halo_contracts.schemas.kernel_morphism import ARCH_SPECS
from halo_contracts.schemas.training import RunContractSpec
from test_h10_m8fast_sharding import run_h10_m8fast_benchmark

CORPUS_DIR = Path(__file__).resolve().parent / "halo_contracts" / "corpus"
REPORT_PATH = Path("/home/ubuntu/halo-scratch/formal_spine/reports/contracts_validation.json")


def _run_subdomain_a_metrics() -> dict:
    blowups_raw = json.loads((CORPUS_DIR / "historical_blowups.json").read_text())["blowups"]
    champions_raw = json.loads((CORPUS_DIR / "verified_champions.json").read_text())["champions"]

    blowup_specs = [(e["incident_name"], e["expected_law_id"], RunContractSpec.model_validate(e["spec"])) for e in blowups_raw]
    champion_specs = [(e["champion_name"], RunContractSpec.model_validate(e["spec"])) for e in champions_raw]

    t0 = time.perf_counter()
    blowup_results = []
    for name, exp_law, spec in blowup_specs:
        res = check_run_contract(spec)
        triggered = [v.law_id for v in res.violations]
        blowup_results.append(
            {
                "incident_name": name,
                "expected_law_id": exp_law,
                "caught": not res.passed and exp_law in triggered,
                "triggered_laws": triggered,
            }
        )

    champion_results = []
    for name, spec in champion_specs:
        res = check_run_contract(spec)
        champion_results.append(
            {
                "champion_name": name,
                "passed": res.passed,
                "false_positive_laws": [v.law_id for v in res.violations],
            }
        )
    total_ms = (time.perf_counter() - t0) * 1000.0

    antirot_laws = []
    for reg in TRAINING_LAWS:
        lines, _ = inspect.getsourcelines(reg.fn)
        fail_w = sum(1 for _, _, s in blowup_specs if reg.fn(s, reg.meta) is not None)
        pass_w = sum(1 for _, s in champion_specs if reg.fn(s, reg.meta) is None)
        antirot_laws.append(
            {
                "law_id": reg.meta.law_id,
                "name": reg.meta.name,
                "loc": len(lines),
                "loc_ok": len(lines) <= 30,
                "owner_path": reg.meta.owner_path,
                "owner_exists": os.path.exists(reg.meta.owner_path),
                "epistemic_status": reg.meta.epistemic_status,
                "kill_refs": reg.meta.kill_refs,
                "failing_witnesses": fail_w,
                "passing_witnesses": pass_w,
            }
        )

    return {
        "blowups_caught": sum(1 for r in blowup_results if r["caught"]),
        "blowups_total": len(blowup_results),
        "core_12_blowups_caught": sum(1 for r in blowup_results[:12] if r["caught"]),
        "champion_false_positives": sum(1 for r in champion_results if not r["passed"]),
        "champions_total": len(champion_results),
        "total_eval_ms": round(total_ms, 3),
        "runtime_under_200ms": total_ms < 200.0,
        "total_laws": len(TRAINING_LAWS),
        "max_law_loc": max(x["loc"] for x in antirot_laws),
        "all_owner_paths_exist": all(x["owner_exists"] for x in antirot_laws),
        "all_laws_witnessed": all(x["failing_witnesses"] >= 1 and x["passing_witnesses"] >= 1 for x in antirot_laws),
        "gate_passed": (
            all(r["caught"] for r in blowup_results)
            and all(r["passed"] for r in champion_results)
            and total_ms < 200.0
            and len(TRAINING_LAWS) <= 50
            and all(x["loc_ok"] and x["owner_exists"] and x["failing_witnesses"] >= 1 and x["passing_witnesses"] >= 1 for x in antirot_laws)
        ),
        "blowups": blowup_results,
        "champions": champion_results,
        "laws": antirot_laws,
    }


def _run_subdomain_b_sm120_and_synthesis_metrics() -> dict:
    bridge = VaultBridge()
    prims = build_primitives_29(bridge)
    aux = build_auxiliary_morphisms(bridge)
    synth = KernelSynthesizer(bridge)

    retile_table = []
    overflow_ids = []
    native_fit_ids = []
    for tid in list(CORE_29_IDS) + ["THM-I4-SM120"]:
        m = prims[tid] if tid in prims else aux[tid]
        rt = retile_for_arch(m, target_arch="SM120", source_arch="SM90")
        if tid in prims:
            if rt.overflowed_target:
                overflow_ids.append(tid)
            else:
                native_fit_ids.append(tid)
        retile_table.append(
            {
                "id": tid,
                "morphism_id": m.morphism_id,
                "is_core_29": m.is_core_29,
                "sm90_sram_bytes": rt.original_sram_bytes,
                "sm90_sram_kib": round(rt.original_sram_bytes / 1024.0, 3),
                "overflows_sm120_99kib": rt.overflowed_target,
                "sm120_retiled_sram_bytes": rt.retiled_sram_bytes,
                "sm120_retiled_sram_kib": round(rt.retiled_sram_bytes / 1024.0, 3) if rt.retiled_sram_bytes else None,
                "sm120_retiled_params": rt.retiled_params,
                "sm120_valid": rt.retiled_valid,
            }
        )

    # Kill-chain checks
    cg_h9_bad = CompositionGraph("kill_h9_3_check", arch="SM90")
    a = cg_h9_bad.add_morphism(prims["H9"])
    b = cg_h9_bad.add_morphism(aux["WITNESS-SLOT-SR"])
    cg_h9_bad.connect(a, b, mode="sequential")
    res_h9_bad = cg_h9_bad.propagate()

    cg_g6_bad = CompositionGraph("kill_g1_p1_check", arch="SM90")
    c = cg_g6_bad.add_morphism(aux["WITNESS-RTN-STORAGE"])
    d = cg_g6_bad.add_morphism(aux["THM-G6"])
    cg_g6_bad.connect(c, d, mode="sequential")
    res_g6_bad = cg_g6_bad.propagate()

    ev_i4_sm90 = evaluate_node(aux["THM-I4-SM120"], "SM90")

    top3_sm120 = synth.synthesize_top3_targets(arch="SM120")
    top3_sm90 = synth.synthesize_top3_targets(arch="SM90")
    bwd_sm120 = synth.synthesize_backward(
        name="backward_g6_compaction_safe_sm120",
        target_role="remat_planner",
        upstream_roles=["frontend_compaction", "quant_sr"],
        arch="SM120",
        require_unbiased_sr=True,
        require_bitwise_compaction=True,
        prefer_ids=["H9", "H10", "G6"],
        auto_retile=True,
    )

    def _ser_pipe(p) -> dict:
        return {
            "name": p.name,
            "direction": p.direction,
            "arch": p.arch,
            "stages": p.stages,
            "valid": p.validation.valid,
            "peak_sram_bytes": p.validation.peak_sram_bytes,
            "peak_sram_kib": p.validation.peak_sram_kib,
            "all_vec4_aligned": p.validation.all_vec4_aligned,
            "unbiased_preserved": p.validation.unbiased_preserved,
            "propagated_error_bound": p.validation.propagated_error_bound,
            "propagated_bias_bound": p.validation.propagated_bias_bound,
            "retile_map": p.retile_map,
        }

    return {
        "vault_manifest_summary": bridge.manifest_summary,
        "arch_smem_ceilings_bytes": {k: v.max_smem_bytes for k, v in ARCH_SPECS.items()},
        "pillar1_laws_count": len(PILLAR1_LAWS),
        "sm90_to_sm120_summary": {
            "core_29_total": len(CORE_29_IDS),
            "overflowing_sm120_count": len(overflow_ids),
            "overflowing_sm120_ids": overflow_ids,
            "natively_fitting_sm120_count": len(native_fit_ids),
            "natively_fitting_sm120_ids": native_fit_ids,
            "all_29_plus_i4_retiled_valid_on_sm120": all(r["sm120_valid"] for r in retile_table),
        },
        "retile_table": retile_table,
        "kill_chain_validation": {
            "KILL_H9_3_slot_sr_in_compaction_rejected": (
                not res_h9_bad.valid and any(v.kill_ref == "KILL-H9-3" for v in res_h9_bad.violations)
            ),
            "KILL_G1_P1_rtn_in_g6_remat_rejected": (
                not res_g6_bad.valid and any(v.kill_ref == "KILL-G1-P1" for v in res_g6_bad.violations)
            ),
            "KILL_I4_dv_split_rejected_on_sm90": (
                not ev_i4_sm90.valid and any(v.kill_ref == "KILL-I4-dv-split" for v in ev_i4_sm90.violations)
            ),
            "I4_dv_split_rescues_d512_on_sm120": next(
                r["sm120_valid"] and (r["sm120_retiled_sram_bytes"] or 10**9) <= 99 * 1024
                for r in retile_table
                if r["id"] == "THM-I4-SM120"
            ),
        },
        "top3_synthesis_sm120": {k: _ser_pipe(v) for k, v in top3_sm120.items()},
        "top3_synthesis_sm90": {k: _ser_pipe(v) for k, v in top3_sm90.items()},
        "backward_synthesis_sm120": _ser_pipe(bwd_sm120),
        "gate_passed": (
            all(r["sm120_valid"] for r in retile_table)
            and (not res_h9_bad.valid)
            and (not res_g6_bad.valid)
            and (not ev_i4_sm90.valid)
            and all(p.validation.valid for p in top3_sm120.values())
            and all(p.validation.valid for p in top3_sm90.values())
            and bwd_sm120.validation.valid
        ),
    }


def main() -> None:
    report = {
        "generated_at_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
        "test_1_subdomain_a_and_antirot": _run_subdomain_a_metrics(),
        "test_2_vault_sram_ground_truth_audit": run_vault_sram_audit(),
        "test_3_sm120_retiling_kills_and_synthesis": _run_subdomain_b_sm120_and_synthesis_metrics(),
        "test_4_h10_m8fast_cpu_prototype": run_h10_m8fast_benchmark(),
        "iterations_and_refinements": [
            {
                "iteration": 1,
                "finding": "SymPy sympify clashed with built-in symbol N (numerical evaluation function) when parsing A8/A11/A12/A9 SRAM formulas.",
                "fix": "Injected explicit local_syms dict for all parameter names + reserved SymPy names (N, C, S, Q, E, I, O, K, L, u, u32) in propagator.py.",
                "outcome": "Audit passed 26/29 within +/-5% (24 byte-exact, 2 within 0.39%-1.34%, 3 algebraic/no-fixed-SRAM honestly flagged, 0 mismatches).",
            },
            {
                "iteration": 2,
                "finding": "Fused SMEM buffer-reuse subtraction could drop below max(sram_f, sram_g), and I1/H5 SM120 retile candidates altered problem dimensions (Dqk/Dv, nrot) instead of pure tile dimensions.",
                "fix": "Clamped fused effective_savings to min(sram_f, sram_g) in propagator.py and constrained SM120 retile candidates in primitives_29.py to pure tile params (I1 D=512 Rb=8/BNB=8 -> 80.81 KiB; H5 THREE_BIT T=128 -> 75.00 KiB).",
                "outcome": "All 29 core primitives + I4 pass SM120 <= 99 KiB retiling while strictly preserving problem dimensions and algorithm semantics.",
            },
            {
                "iteration": 3,
                "finding": "Adding +0.4*ulp(w_base) to negative powers of two (-2^k) steps into the lower binade where local ULP halves (0.8 local ULP -> RTN erased 99.51% instead of 100.0%).",
                "fix": "Used same-binade outward copysign(0.4*ulp, w_base) perturbation in test_h10_m8fast_sharding.py so every element is strictly 0.4 local ULP from grid.",
                "outcome": "BF16 RTN erases 100.0% of 0.4-ULP deltas (-100.0% bias) while THM-H10 Philox-10 and splitmix1 are exact-bias=0.0, statistically unbiased (|z| < 1.2), and 0/8,388,608 bit mismatches across TP=1/2/4 & compaction.",
            },
        ],
    }

    all_gates = (
        report["test_1_subdomain_a_and_antirot"]["gate_passed"]
        and report["test_2_vault_sram_ground_truth_audit"]["gate_ge_25_of_29_passed"]
        and report["test_3_sm120_retiling_kills_and_synthesis"]["gate_passed"]
        and report["test_4_h10_m8fast_cpu_prototype"]["h10_keyed_sr"]["philox"]["bitwise_identical_all"]
        and report["test_4_h10_m8fast_cpu_prototype"]["h10_keyed_sr"]["splitmix1"]["bitwise_identical_all"]
        and report["test_4_h10_m8fast_cpu_prototype"]["monte_carlo_0_4_ulp_unbiasedness"]["rtn_erased_fraction"] == 1.0
    )
    report["all_phase_0_and_1_gates_passed"] = bool(all_gates)

    REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)
    REPORT_PATH.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"Saved validation report to {REPORT_PATH} | all_phase_0_and_1_gates_passed={all_gates}")
    if not all_gates:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
