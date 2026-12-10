"""Comprehensive Backtester for tile_ssa_z3 across 1,250+ Real Local Triton Kernels & Promoted halo/kernels/.

Evaluates:
  - Clean champion Hard-Reject FPR (Target: 0.00%, 0/N)
  - Recall on Ring-2 online_softcap_kl_reduction parity drift (Target: >= 85%)
  - Recall on Ring-2 illegal_memory_access crashes (Target: >= 80%)
  - UNKNOWN rate overall AND on promoted halo/kernels/ (Target: < 15%; Kill Gate: > 25%)
  - Cold-context CPU latency p50 / p95 / p99 (Target: p95 < 30 ms)
  - Simulated RLVR G=3 (per-run 3-seed) & G=4 (cross-run 4-seed) dead-group delta (Target: <= +0.0 pp)
  - Full diagnostic dump of EVERY FP, FN, UNKNOWN, and slow kernel for iterative debugging!
"""

from __future__ import annotations

import argparse
import glob
import json
import os
import statistics
import sys
from collections import Counter, defaultdict
from dataclasses import asdict
from typing import Any, Optional

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from tile_ssa_z3 import ModuleAuditResult, audit_module


PRIMARY_DATASETS: list[tuple[str, str, str]] = [
    ("swarm_v2_winners_clean", "/home/ubuntu/halo-scratch/campaign6_swarm_v2_wc_audit/swarm_v2_winners_wc_clean.jsonl", "clean"),
    ("swarm_v2_dpo_clean", "/home/ubuntu/halo-scratch/campaign6_swarm_v2_wc_audit/swarm_v2_dpo_wc_clean.jsonl", "dpo"),
    ("swarm_v2_winners_quarantine", "/home/ubuntu/halo-scratch/campaign6_swarm_v2_wc_audit/swarm_v2_winners_wc_quarantine.jsonl", "quarantine"),
    ("v80_onpolicy_clean", "/home/ubuntu/halo-scratch/cycle11_h100_v80/v80_train/v80_onpolicy_wc_clean_0spill.jsonl", "clean"),
    ("c10_halotrain_lowp_clean", "/home/ubuntu/halo-scratch/colab_cycle10_base_v4_and_lowp/halotrain_lowp_harvest/c10_halotrain_lowp_wc_clean.jsonl", "mixed"),
    ("tandem_v31_clean", "/home/ubuntu/halo-scratch/vast_tandem_v31_primary/runs/tandem_v31_fable_primary_6op_wc_clean.jsonl", "mixed"),
    ("ring2_v3_SM120", "/home/ubuntu/halo-scratch/colab_cycle12_v80soup_sm120_2560/v80_soup_m8fast_guards_ring2_v3_s42_43_44_2560_SM120_all_generations.jsonl", "ring2"),
    ("ring2_v4_SM120", "/home/ubuntu/halo-scratch/colab_cycle12_v80soup_sm120_2560/v80_soup_m8fast_guards_ring2_v4_s42_43_44_2560_SM120_all_generations.jsonl", "ring2"),
    ("ring2_v3_SM90", "/home/ubuntu/halo-scratch/vast_guards_v2_and_agentic/v75_soup_m8fast_guards_v2_ring2_v3_s42_43_44_SM90_all_generations.jsonl", "ring2"),
    ("ring2_v4_SM90", "/home/ubuntu/halo-scratch/vast_guards_v2_and_agentic/v75_soup_m8fast_guards_v2_ring2_v4_s42_43_44_SM90_all_generations.jsonl", "ring2"),
]

EXTENDED_HOLDOUT_DATASETS: list[tuple[str, str, str]] = [
    ("holdout_v80_ring2_v3_SM120", "/home/ubuntu/halo-scratch/colab_cycle12_v80soup_sm120_2560/v80_m8fast_guards_ring2_v3_s42_43_2560_SM120_all_generations.jsonl", "ring2"),
    ("holdout_v80_ring2_v4_SM120", "/home/ubuntu/halo-scratch/colab_cycle12_v80soup_sm120_2560/v80_m8fast_guards_ring2_v4_s42_2560_SM120_all_generations.jsonl", "ring2"),
    ("holdout_swarm_v2_dpo_quarantine", "/home/ubuntu/halo-scratch/campaign6_swarm_v2_wc_audit/swarm_v2_dpo_wc_quarantine.jsonl", "dpo"),
    ("holdout_c10_lowp_quarantine", "/home/ubuntu/halo-scratch/colab_cycle10_base_v4_and_lowp/halotrain_lowp_harvest/c10_halotrain_lowp_wc_quarantine.jsonl", "mixed"),
]

HALO_KERNELS_DIR = "/home/ubuntu/projects/halo-wt-ft-inkling/halo/kernels"


def load_records(datasets: list[tuple[str, str, str]], is_holdout: bool = False) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    for ds_name, path, kind in datasets:
        if not os.path.exists(path):
            continue
        with open(path) as f:
            for idx, line in enumerate(f):
                if not line.strip():
                    continue
                r = json.loads(line)
                if kind == "ring2":
                    if r.get("record_type") != "coder_candidate":
                        continue
                    code = r.get("candidate_code") or r.get("extracted_code") or r.get("code") or ""
                    passed = bool(r.get("passed_parity") is True)
                    records.append({
                        "id": f"{ds_name}:{r.get('problem_id')}:s{r.get('seed')}:#{idx}",
                        "dataset": ds_name,
                        "kind": kind,
                        "is_holdout": is_holdout,
                        "problem_id": str(r.get("problem_id", "")),
                        "seed": r.get("seed"),
                        "family": str(r.get("family") or _infer_family(str(r.get("problem_id", "")))),
                        "passed": passed,
                        "failure_taxonomy": str(r.get("failure_taxonomy") or ""),
                        "outcome_tag": str(r.get("outcome_tag") or ""),
                        "diagnostic_xml": str(r.get("diagnostic_xml") or ""),
                        "candidate_code": code,
                        "reference_code": r.get("reference_code") or "",
                    })
                elif kind == "dpo":
                    # Emit BOTH chosen (passing clean) and rejected (either slower_pass or fail)
                    pid = str(r.get("problem_id", ""))
                    fam = str(r.get("family") or _infer_family(pid))
                    ref = r.get("reference_code") or ""
                    chosen_code = r.get("chosen_code") or ""
                    records.append({
                        "id": f"{ds_name}:{pid}:chosen:#{idx}",
                        "dataset": ds_name,
                        "kind": "dpo_chosen",
                        "is_holdout": is_holdout,
                        "problem_id": pid,
                        "seed": r.get("problem_seed"),
                        "family": fam,
                        "passed": True,
                        "failure_taxonomy": "none",
                        "outcome_tag": "dpo_chosen",
                        "diagnostic_xml": "",
                        "candidate_code": chosen_code,
                        "reference_code": ref,
                    })
                    rej_code = r.get("rejected_code") or ""
                    rej_passed = bool(r.get("rejected_passed") is True)
                    records.append({
                        "id": f"{ds_name}:{pid}:rejected:#{idx}",
                        "dataset": ds_name,
                        "kind": "dpo_rejected",
                        "is_holdout": is_holdout,
                        "problem_id": pid,
                        "seed": r.get("problem_seed"),
                        "family": fam,
                        "passed": rej_passed,
                        "failure_taxonomy": "none" if rej_passed else str(r.get("rejection_reason") or "rejected_fail"),
                        "outcome_tag": "slower_pass" if rej_passed else "dpo_fail",
                        "diagnostic_xml": str(r.get("rejection_reason") or ""),
                        "candidate_code": rej_code,
                        "reference_code": ref,
                    })
                else:
                    code = r.get("candidate_code") or r.get("code") or r.get("extracted_code") or ""
                    passed = bool(r.get("passed_parity") is True or r.get("passed") is True)
                    pid = str(r.get("problem_id", ""))
                    records.append({
                        "id": f"{ds_name}:{pid}:#{idx}",
                        "dataset": ds_name,
                        "kind": kind,
                        "is_holdout": is_holdout,
                        "problem_id": pid,
                        "seed": r.get("seed"),
                        "family": str(r.get("family") or _infer_family(pid)),
                        "passed": passed,
                        "failure_taxonomy": str(r.get("failure_taxonomy") or ""),
                        "outcome_tag": str(r.get("outcome_tag") or ""),
                        "diagnostic_xml": str(r.get("diagnostic_xml") or ""),
                        "candidate_code": code,
                        "reference_code": r.get("reference_code") or "",
                    })
    return records


def load_promoted_halo_kernels() -> list[dict[str, Any]]:
    py_files = sorted(glob.glob(os.path.join(HALO_KERNELS_DIR, "*.py"))) + sorted(
        glob.glob(os.path.join(HALO_KERNELS_DIR, "lowp", "*.py"))
    )
    recs: list[dict[str, Any]] = []
    for p in py_files:
        src = open(p).read()
        if "@triton.jit" not in src and "@triton.autotune" not in src:
            continue
        rel = os.path.relpath(p, HALO_KERNELS_DIR)
        recs.append({
            "id": f"halo_kernels:{rel}",
            "dataset": "halo_kernels",
            "kind": "promoted",
            "is_holdout": False,
            "problem_id": rel,
            "seed": None,
            "family": "promoted_production",
            "passed": True,
            "failure_taxonomy": "none",
            "outcome_tag": "promoted",
            "diagnostic_xml": "",
            "candidate_code": src,
            "reference_code": "",
        })
    return recs


def _infer_family(pid: str) -> str:
    if pid.startswith("dag_"):
        parts = pid.split("_")
        if len(parts) >= 3:
            return "_".join(parts[1:-1])
    return "unknown"


def percentile(vals: list[float], pct: float) -> float:
    if not vals:
        return 0.0
    s = sorted(vals)
    k = (len(s) - 1) * (pct / 100.0)
    f = int(k)
    c = min(f + 1, len(s) - 1)
    if f == c:
        return s[f]
    return s[f] + (s[c] - s[f]) * (k - f)


def compute_rlvr_dead_group_delta(ring2_results: list[dict[str, Any]]) -> dict[str, Any]:
    # 1. Per-run 3-seed groups: (dataset, problem_id) -> list of records
    groups_3: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
    # 2. Cross-run G=4 groups: (v3/v4, problem_id) taking first 4 records across SM120+SM90
    groups_4_raw: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)

    for item in ring2_results:
        ds = item["dataset"]
        pid = item["problem_id"]
        groups_3[(ds, pid)].append(item)
        ver = "v3" if "ring2_v3" in ds else ("v4" if "ring2_v4" in ds else ds)
        groups_4_raw[(ver, pid)].append(item)

    def eval_groups(gmap: dict[tuple[str, str], list[dict[str, Any]]], max_g: Optional[int] = None) -> dict[str, Any]:
        n_groups = 0
        dead_before = 0
        dead_after = 0
        newly_dead_ids: list[str] = []
        for (k1, k2), items in sorted(gmap.items()):
            sub = items[:max_g] if max_g is not None else items
            if len(sub) < 2:
                continue
            n_groups += 1
            has_pass_before = any(x["passed"] for x in sub)
            has_pass_after = any(x["passed"] and x["audit_status"] != "REJECT" for x in sub)
            if not has_pass_before:
                dead_before += 1
            if not has_pass_after:
                dead_after += 1
                if has_pass_before:
                    newly_dead_ids.append(f"{k1}:{k2}")
        rate_b = (dead_before / n_groups * 100.0) if n_groups else 0.0
        rate_a = (dead_after / n_groups * 100.0) if n_groups else 0.0
        return {
            "n_groups": n_groups,
            "dead_before": dead_before,
            "dead_after": dead_after,
            "dead_rate_before_pct": round(rate_b, 3),
            "dead_rate_after_pct": round(rate_a, 3),
            "dead_group_delta_pp": round(rate_a - rate_b, 3),
            "newly_dead_groups": newly_dead_ids,
        }

    return {
        "ring2_3seed_groups": eval_groups(groups_3),
        "ring2_G4_groups": eval_groups(groups_4_raw, max_g=4),
    }


def run_backtest(include_holdout: bool = True, verbose: bool = True) -> dict[str, Any]:
    primary_recs = load_records(PRIMARY_DATASETS, is_holdout=False)
    promoted_recs = load_promoted_halo_kernels()
    holdout_recs = load_records(EXTENDED_HOLDOUT_DATASETS, is_holdout=True) if include_holdout else []
    all_recs = primary_recs + promoted_recs + holdout_recs

    evaluated: list[dict[str, Any]] = []
    latencies_all: list[float] = []
    latencies_triton: list[float] = []
    total_individual_kernels = 0

    for rec in all_recs:
        res: ModuleAuditResult = audit_module(
            candidate_code=rec["candidate_code"],
            reference_code=rec["reference_code"] or None,
        )
        latencies_all.append(res.elapsed_ms)
        has_triton = "no_triton_jit_kernel" not in res.unknown_reasons and "empty_code" not in res.unknown_reasons and not any(
            u.startswith("syntax_error") for u in res.unknown_reasons
        )
        if has_triton:
            latencies_triton.append(res.elapsed_ms)
        total_individual_kernels += max(1, len(res.kernels))

        row_out = {
            "id": rec["id"],
            "dataset": rec["dataset"],
            "kind": rec["kind"],
            "is_holdout": rec["is_holdout"],
            "problem_id": rec["problem_id"],
            "seed": rec["seed"],
            "family": rec["family"],
            "passed": rec["passed"],
            "failure_taxonomy": rec["failure_taxonomy"],
            "outcome_tag": rec["outcome_tag"],
            "diagnostic_xml": rec["diagnostic_xml"][:160],
            "has_triton": has_triton,
            "n_entry_kernels": len(res.kernels),
            "audit_status": res.status,
            "reject_checks": res.reject_checks,
            "witnesses": [asdict(w) for w in res.witnesses],
            "unknown_reasons": res.unknown_reasons,
            "per_kernel": [
                {
                    "kernel_name": k.kernel_name,
                    "status": k.status,
                    "check_statuses": k.check_statuses,
                    "unknown_reasons": k.unknown_reasons,
                    "elapsed_ms": round(k.elapsed_ms, 2),
                }
                for k in res.kernels
            ],
            "elapsed_ms": round(res.elapsed_ms, 2),
        }
        evaluated.append(row_out)

    # ---- Compute Exact Metrics ----
    def summarize_subset(rows: list[dict[str, Any]], label: str) -> dict[str, Any]:
        clean_pass = [r for r in rows if r["passed"]]
        clean_fps = [r for r in clean_pass if r["audit_status"] == "REJECT"]
        triton_rows = [r for r in rows if r["has_triton"]]
        triton_unknown = [r for r in triton_rows if r["audit_status"] == "UNKNOWN"]
        all_unknown = [r for r in rows if r["audit_status"] == "UNKNOWN"]

        # Per-check UNKNOWN breakdown on Triton rows
        unk_reason_counts = Counter()
        per_check_unknown = Counter()
        for r in triton_rows:
            checks_unk: set[str] = set()
            for pk in r["per_kernel"]:
                for ck, sv in pk["check_statuses"].items():
                    if sv == "UNKNOWN":
                        checks_unk.add(ck)
            for ck in checks_unk:
                per_check_unknown[ck] += 1
        for r in triton_unknown:
            for u in r["unknown_reasons"]:
                tag = u.split(":")[0].split("@")[0]
                unk_reason_counts[tag] += 1

        # Ring-2 online_softcap_kl_reduction parity fails
        r2_skl_fails = [
            r for r in rows
            if r["kind"] == "ring2" and not r["passed"] and "online_softcap_kl" in r["problem_id"]
        ]
        r2_skl_caught = [r for r in r2_skl_fails if r["audit_status"] == "REJECT"]

        # Ring-2 IMA crashes
        r2_ima_fails = [
            r for r in rows
            if r["kind"] == "ring2" and r["failure_taxonomy"] == "illegal_memory_access"
        ]
        r2_ima_caught = [r for r in r2_ima_fails if r["audit_status"] == "REJECT"]

        # All failing Triton rows caught
        all_fails = [r for r in rows if not r["passed"]]
        all_fails_caught = [r for r in all_fails if r["audit_status"] == "REJECT"]
        caught_by_check = Counter()
        for r in all_fails_caught:
            for c in r["reject_checks"]:
                caught_by_check[c] += 1

        lats = [r["elapsed_ms"] for r in triton_rows]
        return {
            "label": label,
            "n_modules": len(rows),
            "n_triton_modules": len(triton_rows),
            "n_entry_kernels": sum(r["n_entry_kernels"] for r in triton_rows),
            "n_clean_pass": len(clean_pass),
            "clean_fp_count": len(clean_fps),
            "clean_fpr_pct": round((len(clean_fps) / len(clean_pass) * 100.0) if clean_pass else 0.0, 4),
            "ring2_softcap_kl_fails": len(r2_skl_fails),
            "ring2_softcap_kl_caught": len(r2_skl_caught),
            "ring2_softcap_kl_recall_pct": round((len(r2_skl_caught) / len(r2_skl_fails) * 100.0) if r2_skl_fails else 0.0, 2),
            "ring2_ima_fails": len(r2_ima_fails),
            "ring2_ima_caught": len(r2_ima_caught),
            "ring2_ima_recall_pct": round((len(r2_ima_caught) / len(r2_ima_fails) * 100.0) if r2_ima_fails else 0.0, 2),
            "all_fails": len(all_fails),
            "all_fails_caught": len(all_fails_caught),
            "caught_by_check": dict(caught_by_check),
            "triton_unknown_count": len(triton_unknown),
            "triton_unknown_rate_pct": round((len(triton_unknown) / len(triton_rows) * 100.0) if triton_rows else 0.0, 2),
            "per_check_unknown_pct": {
                ck: round((per_check_unknown[ck] / len(triton_rows) * 100.0) if triton_rows else 0.0, 2)
                for ck in ("1A_OOB", "1B_MASKED_REDUCTION_LEAK", "1C_NAN_TAINT", "1D_ARANGE_POW2")
            },
            "all_unknown_count": len(all_unknown),
            "all_unknown_rate_pct": round((len(all_unknown) / len(rows) * 100.0) if rows else 0.0, 2),
            "unknown_reason_counts": dict(unk_reason_counts.most_common(15)),
            "latency_ms": {
                "p50": round(percentile(lats, 50), 2),
                "p95": round(percentile(lats, 95), 2),
                "p99": round(percentile(lats, 99), 2),
                "max": round(max(lats), 2) if lats else 0.0,
                "mean": round(statistics.mean(lats), 2) if lats else 0.0,
            },
        }

    primary_eval = [r for r in evaluated if not r["is_holdout"] and r["dataset"] != "halo_kernels"]
    promoted_eval = [r for r in evaluated if r["dataset"] == "halo_kernels"]
    holdout_eval = [r for r in evaluated if r["is_holdout"]]
    all_non_promoted = [r for r in evaluated if r["dataset"] != "halo_kernels"]

    # Per-entry-kernel stats on promoted halo/kernels/
    prom_kernels = []
    for r in promoted_eval:
        for pk in r["per_kernel"]:
            prom_kernels.append({"file": r["problem_id"], **pk})
    prom_k_unk = [k for k in prom_kernels if k["status"] == "UNKNOWN"]
    prom_k_rej = [k for k in prom_kernels if k["status"] == "REJECT"]
    prom_file_unk = [r for r in promoted_eval if r["audit_status"] == "UNKNOWN"]
    prom_file_rej = [r for r in promoted_eval if r["audit_status"] == "REJECT"]
    prom_per_check_k_unk = {
        ck: round((sum(1 for k in prom_kernels if k["check_statuses"].get(ck) == "UNKNOWN") / len(prom_kernels) * 100.0) if prom_kernels else 0.0, 2)
        for ck in ("1A_OOB", "1B_MASKED_REDUCTION_LEAK", "1C_NAN_TAINT", "1D_ARANGE_POW2")
    }

    # RLVR Dead-Group Delta on primary Ring-2 and combined Ring-2
    ring2_primary = [r for r in primary_eval if r["kind"] == "ring2"]
    ring2_all = [r for r in evaluated if r["kind"] == "ring2"]
    rlvr_primary = compute_rlvr_dead_group_delta(ring2_primary)
    rlvr_all = compute_rlvr_dead_group_delta(ring2_all)

    # Diagnostic lists for iterative auditing
    all_fps = [r for r in evaluated if r["passed"] and r["audit_status"] == "REJECT"]
    missed_skl = [
        r for r in evaluated
        if r["kind"] == "ring2" and not r["passed"] and "online_softcap_kl" in r["problem_id"] and r["audit_status"] != "REJECT"
    ]
    missed_ima = [
        r for r in evaluated
        if r["kind"] == "ring2" and r["failure_taxonomy"] == "illegal_memory_access" and r["audit_status"] != "REJECT"
    ]
    slowest = sorted([r for r in evaluated if r["has_triton"]], key=lambda x: x["elapsed_ms"], reverse=True)[:15]
    unknown_samples = [r for r in evaluated if r["has_triton"] and r["audit_status"] == "UNKNOWN"]

    summary = {
        "total_modules_evaluated": len(evaluated),
        "total_entry_kernels_evaluated": sum(r["n_entry_kernels"] for r in evaluated if r["has_triton"]),
        "primary_10_jsonls": summarize_subset(primary_eval, "primary_10_jsonls"),
        "holdout_4_jsonls": summarize_subset(holdout_eval, "holdout_4_jsonls"),
        "combined_all_jsonls": summarize_subset(all_non_promoted, "combined_all_jsonls"),
        "promoted_halo_kernels": {
            "n_files": len(promoted_eval),
            "file_fp_count": len(prom_file_rej),
            "file_fpr_pct": round((len(prom_file_rej) / len(promoted_eval) * 100.0) if promoted_eval else 0.0, 4),
            "file_unknown_count": len(prom_file_unk),
            "file_unknown_rate_pct": round((len(prom_file_unk) / len(promoted_eval) * 100.0) if promoted_eval else 0.0, 2),
            "n_entry_kernels": len(prom_kernels),
            "kernel_fp_count": len(prom_k_rej),
            "kernel_fpr_pct": round((len(prom_k_rej) / len(prom_kernels) * 100.0) if prom_kernels else 0.0, 4),
            "kernel_unknown_count": len(prom_k_unk),
            "kernel_unknown_rate_pct": round((len(prom_k_unk) / len(prom_kernels) * 100.0) if prom_kernels else 0.0, 2),
            "per_check_kernel_unknown_pct": prom_per_check_k_unk,
            "per_file": [
                {
                    "file": r["problem_id"],
                    "status": r["audit_status"],
                    "n_entry_kernels": r["n_entry_kernels"],
                    "unknown_reasons": r["unknown_reasons"][:6],
                    "reject_checks": r["reject_checks"],
                    "elapsed_ms": r["elapsed_ms"],
                }
                for r in promoted_eval
            ],
        },
        "rlvr_dead_group_primary": rlvr_primary,
        "rlvr_dead_group_combined": rlvr_all,
        "diagnostics": {
            "false_positives": [
                {
                    "id": r["id"],
                    "dataset": r["dataset"],
                    "reject_checks": r["reject_checks"],
                    "witnesses": r["witnesses"],
                }
                for r in all_fps
            ],
            "missed_ring2_softcap_kl": [
                {
                    "id": r["id"],
                    "status": r["audit_status"],
                    "unknown_reasons": r["unknown_reasons"],
                    "diagnostic_xml": r["diagnostic_xml"],
                }
                for r in missed_skl
            ],
            "missed_ring2_ima": [
                {
                    "id": r["id"],
                    "status": r["audit_status"],
                    "unknown_reasons": r["unknown_reasons"],
                    "diagnostic_xml": r["diagnostic_xml"],
                }
                for r in missed_ima
            ],
            "caught_failures": [
                {
                    "id": r["id"],
                    "failure_taxonomy": r["failure_taxonomy"],
                    "outcome_tag": r["outcome_tag"],
                    "reject_checks": r["reject_checks"],
                    "summary": r["witnesses"][0]["summary"] if r["witnesses"] else "",
                }
                for r in evaluated if not r["passed"] and r["audit_status"] == "REJECT"
            ],
            "slowest_15": [
                {"id": r["id"], "elapsed_ms": r["elapsed_ms"], "status": r["audit_status"], "n_kernels": r["n_entry_kernels"]}
                for r in slowest
            ],
            "unknown_count_by_dataset": dict(Counter(r["dataset"] for r in unknown_samples)),
            "unknown_top_reasons": dict(
                Counter(u.split(":")[0].split("@")[0] for r in unknown_samples for u in r["unknown_reasons"]).most_common(20)
            ),
            "sample_unknowns": [
                {"id": r["id"], "reasons": r["unknown_reasons"][:4]} for r in unknown_samples[:25]
            ],
        },
    }

    if verbose:
        _print_report(summary)
    return summary


def _print_report(s: dict[str, Any]) -> None:
    p = s["primary_10_jsonls"]
    h = s["holdout_4_jsonls"]
    c = s["combined_all_jsonls"]
    pr = s["promoted_halo_kernels"]
    print("=" * 80)
    print(f"Z3 TILE-SSA BACKTEST REPORT | Modules={s['total_modules_evaluated']} | EntryKernels={s['total_entry_kernels_evaluated']}")
    print("=" * 80)
    for tag, d in [("PRIMARY (10 JSONLs)", p), ("HOLDOUT (4 JSONLs)", h), ("COMBINED (14 JSONLs)", c)]:
        print(f"\n[{tag}] modules={d['n_modules']} (triton={d['n_triton_modules']}, entry_kernels={d['n_entry_kernels']})")
        print(f"  Clean Hard-Reject FPR : {d['clean_fp_count']}/{d['n_clean_pass']} ({d['clean_fpr_pct']}%)")
        print(f"  Ring-2 Softcap-KL Rec : {d['ring2_softcap_kl_caught']}/{d['ring2_softcap_kl_fails']} ({d['ring2_softcap_kl_recall_pct']}%)")
        print(f"  Ring-2 IMA Recall     : {d['ring2_ima_caught']}/{d['ring2_ima_fails']} ({d['ring2_ima_recall_pct']}%)")
        print(f"  All Fails Caught      : {d['all_fails_caught']}/{d['all_fails']}  by_check={d['caught_by_check']}")
        print(f"  UNKNOWN Rate (Triton) : {d['triton_unknown_count']}/{d['n_triton_modules']} ({d['triton_unknown_rate_pct']}%)  per_check={d['per_check_unknown_pct']}")
        print(f"    top_reasons         : {d['unknown_reason_counts']}")
        print(f"  Latency (ms)          : p50={d['latency_ms']['p50']}  p95={d['latency_ms']['p95']}  p99={d['latency_ms']['p99']}  max={d['latency_ms']['max']}")

    print(f"\n[PROMOTED halo/kernels/] files={pr['n_files']} entry_kernels={pr['n_entry_kernels']}")
    print(f"  File FPR={pr['file_fp_count']}/{pr['n_files']} ({pr['file_fpr_pct']}%) | File UNKNOWN={pr['file_unknown_count']}/{pr['n_files']} ({pr['file_unknown_rate_pct']}%)")
    print(f"  Kernel FPR={pr['kernel_fp_count']}/{pr['n_entry_kernels']} ({pr['kernel_fpr_pct']}%) | Kernel UNKNOWN={pr['kernel_unknown_count']}/{pr['n_entry_kernels']} ({pr['kernel_unknown_rate_pct']}%)")
    print(f"  Promoted Per-Check Kernel UNKNOWN %: {pr['per_check_kernel_unknown_pct']}")

    print("\n[RLVR DEAD-GROUP DELTA (Primary Ring-2)]")
    print("  3-seed:", s["rlvr_dead_group_primary"]["ring2_3seed_groups"])
    print("  G=4   :", s["rlvr_dead_group_primary"]["ring2_G4_groups"])

    diag = s["diagnostics"]
    print(f"\n[DIAGNOSTICS] FPs={len(diag['false_positives'])} | MissedSKL={len(diag['missed_ring2_softcap_kl'])} | MissedIMA={len(diag['missed_ring2_ima'])}")
    for fp in diag["false_positives"][:15]:
        print("  FP:", fp["id"], fp["reject_checks"], fp["witnesses"][0]["summary"] if fp["witnesses"] else "")
    for m in diag["missed_ring2_softcap_kl"]:
        print("  MISSED SKL:", m["id"], m["status"], m["unknown_reasons"][:3], m["diagnostic_xml"][:90])
    for m in diag["missed_ring2_ima"]:
        print("  MISSED IMA:", m["id"], m["status"], m["unknown_reasons"][:3], m["diagnostic_xml"][:90])
    print("  UNKNOWN by dataset:", diag["unknown_count_by_dataset"])
    print("  UNKNOWN top reasons:", diag["unknown_top_reasons"])
    print("  SLOWEST 5:", diag["slowest_15"][:5])


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=str, default="")
    args = parser.parse_args()
    summary = run_backtest(include_holdout=True, verbose=True)
    if args.out:
        with open(args.out, "w") as f:
            json.dump(summary, f, indent=2)
        print(f"\nSaved summary to {args.out}")
