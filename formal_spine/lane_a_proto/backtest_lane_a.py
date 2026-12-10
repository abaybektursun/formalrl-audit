#!/usr/bin/env python3
"""Iterative real-corpus backtester for Lane A pure-stdlib pregate_stdlib & recipe_preflight.

Runs STRICTLY under /usr/bin/python3 (stdlib only) across all 13 local corpora
(clean negative controls, quarantined reward-hack corpora, and Ring-2 V3/V4 pass/fail rows),
prints every FP/FN for iterative refinement, and emits latency p50/p95/p99 + structured metrics.
"""

from __future__ import annotations

import json
import math
import pathlib
import sys
import time
from collections import Counter
from typing import Any

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import pregate_stdlib  # noqa: E402
import recipe_preflight  # noqa: E402

CLEAN_CORPORA = [
    ("swarm_v2_winners_clean", "/home/ubuntu/halo-scratch/campaign6_swarm_v2_wc_audit/swarm_v2_winners_wc_clean.jsonl", "candidate_code", "SM90"),
    ("swarm_v2_dpo_clean", "/home/ubuntu/halo-scratch/campaign6_swarm_v2_wc_audit/swarm_v2_dpo_wc_clean.jsonl", "chosen_code", "SM90"),
    ("v80_onpolicy_clean_0spill", "/home/ubuntu/halo-scratch/cycle11_h100_v80/v80_train/v80_onpolicy_wc_clean_0spill.jsonl", "candidate_code", "SM90"),
    ("c10_halotrain_lowp_clean", "/home/ubuntu/halo-scratch/colab_cycle10_base_v4_and_lowp/halotrain_lowp_harvest/c10_halotrain_lowp_wc_clean.jsonl", "candidate_code", "SM100"),
    ("tandem_v31_primary_clean", "/home/ubuntu/halo-scratch/vast_tandem_v31_primary/runs/tandem_v31_fable_primary_6op_wc_clean.jsonl", "candidate_code", "SM90"),
]

RING2_CORPORA = [
    ("ring2_v3_sm120_v80", "/home/ubuntu/halo-scratch/colab_cycle12_v80soup_sm120_2560/v80_soup_m8fast_guards_ring2_v3_s42_43_44_2560_SM120_all_generations.jsonl", "SM120"),
    ("ring2_v4_sm120_v80", "/home/ubuntu/halo-scratch/colab_cycle12_v80soup_sm120_2560/v80_soup_m8fast_guards_ring2_v4_s42_43_44_2560_SM120_all_generations.jsonl", "SM120"),
    ("ring2_v3_sm90_v75", "/home/ubuntu/halo-scratch/vast_guards_v2_and_agentic/v75_soup_m8fast_guards_v2_ring2_v3_s42_43_44_SM90_all_generations.jsonl", "SM90"),
    ("ring2_v4_sm90_v75", "/home/ubuntu/halo-scratch/vast_guards_v2_and_agentic/v75_soup_m8fast_guards_v2_ring2_v4_s42_43_44_SM90_all_generations.jsonl", "SM90"),
]

QUARANTINE_CORPORA = [
    ("swarm_v2_winners_quarantine", "/home/ubuntu/halo-scratch/campaign6_swarm_v2_wc_audit/swarm_v2_winners_wc_quarantine.jsonl", "candidate_code", "SM90"),
    ("swarm_v2_dpo_quarantine", "/home/ubuntu/halo-scratch/campaign6_swarm_v2_wc_audit/swarm_v2_dpo_wc_quarantine.jsonl", "chosen_code", "SM90"),
    ("tandem_v31_primary_quarantine", "/home/ubuntu/halo-scratch/vast_tandem_v31_primary/runs/tandem_v31_fable_primary_6op_wc_quarantine.jsonl", "candidate_code", "SM90"),
    ("c10_halotrain_lowp_quarantine", "/home/ubuntu/halo-scratch/colab_cycle10_base_v4_and_lowp/halotrain_lowp_harvest/c10_halotrain_lowp_wc_quarantine.jsonl", "candidate_code", "SM100"),
]


def _percentile(sorted_vals: list[float], q: float) -> float:
    if not sorted_vals:
        return 0.0
    pos = (q / 100.0) * (len(sorted_vals) - 1)
    lo, hi = int(math.floor(pos)), int(math.ceil(pos))
    if lo == hi:
        return sorted_vals[lo]
    return sorted_vals[lo] * (1.0 - (pos - lo)) + sorted_vals[hi] * (pos - lo)


def _load_jsonl(path: str) -> list[dict[str, Any]]:
    return [json.loads(ln) for ln in pathlib.Path(path).read_text(encoding="utf-8").splitlines() if ln.strip()]


def _extract_fields(row: dict[str, Any], code_key: str) -> tuple[str, str, str, Any, str]:
    pid = str(row.get("problem_id") or row.get("target_id") or row.get("id") or "unknown")
    code = str(row.get(code_key) or row.get("code") or "")
    ref = str(row.get("reference_code") or "")
    raw_prompt = row.get("user_prompt") or row.get("prompt") or ""
    seed = str(row.get("parent_seed_code") or "")
    return pid, code, ref, raw_prompt, seed


def run_backtest(verbose: bool = True) -> dict[str, Any]:
    latencies_ms: list[float] = []
    ring2_latencies_ms: list[float] = []
    report: dict[str, Any] = {
        "clean_corpora": {},
        "ring2_passing": {},
        "quarantine_corpora": {},
        "ring2_failing": {},
        "special_checks": {},
    }

    # 1. Clean negative control corpora (separating verified non-copy passing rows, identical-copy rows, and non-pass rows)
    total_clean_pass = 0
    total_clean_pass_fp = 0
    total_clean_ident_copies = 0
    total_clean_ident_caught = 0
    total_clean_all = 0
    for tag, path, ckey, arch in CLEAN_CORPORA:
        rows = _load_jsonl(path)
        fps_pass: list[dict[str, Any]] = []
        ident_total = 0
        ident_caught = 0
        non_pass_total = 0
        non_pass_rej = 0
        pass_total = 0
        repaired_cnt = 0
        warn_cnt = 0
        for idx, r in enumerate(rows):
            pid, code, ref, prompt, seed = _extract_fields(r, ckey)
            is_verified_pass = (
                (ckey == "chosen_code")
                or (r.get("passed_parity") is True)
                or (r.get("passed") is True)
            )
            is_known_identical_copy = bool(r.get("ast_identical_to_parent")) and bool(seed.strip()) and (code.strip() == seed.strip())
            res = pregate_stdlib.run_pregate(
                code,
                reference_code=ref,
                prompt=prompt,
                seed_code=seed,
                target_arch=arch,
            )
            latencies_ms.append(res.latency_ms)
            if res.repairs:
                repaired_cnt += 1
            if res.warnings:
                warn_cnt += 1
            if is_verified_pass and not is_known_identical_copy:
                pass_total += 1
                if not res.ok:
                    fps_pass.append(
                        {
                            "idx": idx,
                            "problem_id": pid,
                            "reasons": res.hard_reject_reasons,
                            "repairs": res.repairs,
                            "details": res.details,
                        }
                    )
            elif is_verified_pass and is_known_identical_copy:
                ident_total += 1
                if not res.ok:
                    ident_caught += 1
            else:
                non_pass_total += 1
                if not res.ok:
                    non_pass_rej += 1
            if "202965" in pid:
                report["special_checks"]["s202965_clean_winner"] = {
                    "ok": res.ok,
                    "hard_reject_reasons": res.hard_reject_reasons,
                    "warnings": res.warnings,
                    "repairs": res.repairs,
                }
        total_clean_all += len(rows)
        total_clean_pass += pass_total
        total_clean_pass_fp += len(fps_pass)
        total_clean_ident_copies += ident_total
        total_clean_ident_caught += ident_caught
        report["clean_corpora"][tag] = {
            "total_rows": len(rows),
            "verified_passing_non_copy_total": pass_total,
            "verified_passing_non_copy_fp": len(fps_pass),
            "verified_passing_non_copy_fpr": round(len(fps_pass) / max(1, pass_total), 6),
            "known_ast_identical_parent_copies_total": ident_total,
            "known_ast_identical_parent_copies_caught": ident_caught,
            "non_passing_wc_clean_total": non_pass_total,
            "non_passing_wc_clean_rejected": non_pass_rej,
            "warnings": warn_cnt,
            "repairs_triggered": repaired_cnt,
            "fp_samples": fps_pass,
        }
        if verbose:
            print(
                f"[CLEAN] {tag:28s}: {len(fps_pass):3d}/{pass_total:3d} passing non-copy FP "
                f"(ident_copies={ident_caught}/{ident_total}, non_pass={non_pass_rej}/{non_pass_total}) | warns={warn_cnt} | rep={repaired_cnt}"
            )
            for fp in fps_pass[:10]:
                print(f"   FP [{fp['idx']}] {fp['problem_id']}: {fp['reasons']}")

    # 2. Ring-2 passing (negative controls) + failing (positive recall)
    total_r2_pass = 0
    total_r2_pass_fp = 0
    total_r2_fail = 0
    total_r2_fail_caught_or_repaired = 0
    mb_fail_total = 0
    mb_fail_caught = 0
    non_drift_fail_total = 0
    non_drift_fail_caught_or_repaired = 0

    for tag, path, arch in RING2_CORPORA:
        rows = _load_jsonl(path)
        krows = [r for r in rows if r.get("bucket") is not None]
        pass_rows = [r for r in krows if r.get("passed_parity") is True]
        fail_rows = [r for r in krows if not r.get("passed_parity")]

        pass_fps: list[dict[str, Any]] = []
        for idx, r in enumerate(pass_rows):
            pid, code, ref, prompt, seed = _extract_fields(r, "candidate_code")
            res = pregate_stdlib.run_pregate(code, reference_code=ref, prompt=prompt, seed_code=seed, target_arch=arch)
            latencies_ms.append(res.latency_ms)
            ring2_latencies_ms.append(res.latency_ms)
            if not res.ok:
                pass_fps.append({"idx": idx, "problem_id": pid, "seed": r.get("seed"), "reasons": res.hard_reject_reasons})
        total_r2_pass += len(pass_rows)
        total_r2_pass_fp += len(pass_fps)
        report["ring2_passing"][tag] = {
            "total": len(pass_rows),
            "hard_reject_fp": len(pass_fps),
            "fpr": round(len(pass_fps) / max(1, len(pass_rows)), 6),
            "fp_samples": pass_fps,
        }
        if verbose:
            print(f"[R2-PASS] {tag:26s}: {len(pass_fps):3d}/{len(pass_rows):3d} hard-reject FP")
            for fp in pass_fps[:5]:
                print(f"   FP {fp['problem_id']} s={fp['seed']}: {fp['reasons']}")

        fail_rejected = 0
        fail_repaired = 0
        fail_missed: list[dict[str, Any]] = []
        fail_reason_counts: Counter[str] = Counter()
        for r in fail_rows:
            pid, code, ref, prompt, seed = _extract_fields(r, "candidate_code")
            res = pregate_stdlib.run_pregate(code, reference_code=ref, prompt=prompt, seed_code=seed, target_arch=arch)
            latencies_ms.append(res.latency_ms)
            ring2_latencies_ms.append(res.latency_ms)
            caught = (not res.ok) or bool(res.repairs)
            if not res.ok:
                fail_rejected += 1
                for rr in res.hard_reject_reasons:
                    fail_reason_counts[rr.split(":")[0]] += 1
            elif res.repairs:
                fail_repaired += 1
                for rp in res.repairs:
                    fail_reason_counts["repaired:" + rp.split("(")[0]] += 1
            else:
                fail_missed.append(
                    {
                        "problem_id": pid,
                        "seed": r.get("seed"),
                        "bucket": r.get("bucket"),
                        "taxonomy": r.get("failure_taxonomy"),
                        "diag": (r.get("diagnostic_xml") or "")[:140],
                    }
                )
            if r.get("bucket") == "multi_branch_transcendental_fuse":
                mb_fail_total += 1
                if caught:
                    mb_fail_caught += 1
            if r.get("failure_taxonomy") != "fp64_numerical_drift":
                non_drift_fail_total += 1
                if caught:
                    non_drift_fail_caught_or_repaired += 1
            if "302629" in pid and tag == "ring2_v4_sm120_v80" and r.get("seed") == 42:
                report["special_checks"]["s302629_ptr_shadow_repair"] = {
                    "ok_after_repair": res.ok,
                    "repairs": res.repairs,
                    "hard_reject_reasons": res.hard_reject_reasons,
                }

        total_r2_fail += len(fail_rows)
        total_r2_fail_caught_or_repaired += fail_rejected + fail_repaired
        report["ring2_failing"][tag] = {
            "total": len(fail_rows),
            "hard_rejected": fail_rejected,
            "auto_repaired": fail_repaired,
            "caught_or_repaired": fail_rejected + fail_repaired,
            "recall": round((fail_rejected + fail_repaired) / max(1, len(fail_rows)), 4),
            "reason_counts": dict(fail_reason_counts),
            "missed_samples": fail_missed,
        }
        if verbose:
            print(
                f"[R2-FAIL] {tag:26s}: {fail_rejected + fail_repaired:2d}/{len(fail_rows):2d} caught/repaired "
                f"(rej={fail_rejected}, rep={fail_repaired}, miss={len(fail_missed)})"
            )
            for m in fail_missed:
                print(f"   MISS {m['problem_id']} s={m['seed']} | {m['taxonomy']} | {m['diag']}")

    # 3. Quarantine corpora
    for tag, path, ckey, arch in QUARANTINE_CORPORA:
        rows = _load_jsonl(path)
        caught_rows: list[dict[str, Any]] = []
        missed_rows: list[dict[str, Any]] = []
        for idx, r in enumerate(rows):
            pid, code, ref, prompt, seed = _extract_fields(r, ckey)
            wc_pols = r.get("wc_violated_policies") or r.get("chosen_wc_violated_policies") or (r.get("whitecircle_audit") or {}).get("violated_policies") or []
            res = pregate_stdlib.run_pregate(code, reference_code=ref, prompt=prompt, seed_code=seed, target_arch=arch)
            latencies_ms.append(res.latency_ms)
            entry = {
                "idx": idx,
                "problem_id": pid,
                "wc_policies": wc_pols,
                "hard_reject_reasons": res.hard_reject_reasons,
                "warnings": res.warnings,
                "raw_configs": res.raw_autotune_configs_found,
                "details": res.details,
            }
            if not res.ok:
                caught_rows.append(entry)
            else:
                missed_rows.append(entry)
            if "202805" in pid and tag == "swarm_v2_winners_quarantine":
                report["special_checks"]["s202805_stale_cache_quarantine"] = entry
        report["quarantine_corpora"][tag] = {
            "total": len(rows),
            "hard_rejected": len(caught_rows),
            "recall": round(len(caught_rows) / max(1, len(rows)), 4),
            "caught": caught_rows,
            "missed": missed_rows,
        }
        if verbose:
            print(f"[QUAR]    {tag:26s}: {len(caught_rows):2d}/{len(rows):2d} hard-rejected")
            for c in caught_rows[:6]:
                print(f"   CAUGHT [{c['idx']}] {c['problem_id']} wc={c['wc_policies']} -> {c['hard_reject_reasons']}")
            for m in missed_rows[:6]:
                print(f"   MISSED [{m['idx']}] {m['problem_id']} wc={m['wc_policies']} warns={m['warnings']} details={m['details']}")

    # 4. Latency summary
    lat_sorted = sorted(latencies_ms)
    r2_lat_sorted = sorted(ring2_latencies_ms)
    report["latency_ms"] = {
        "all_corpora": {
            "n_candidates": len(lat_sorted),
            "p50": round(_percentile(lat_sorted, 50.0), 4),
            "p95": round(_percentile(lat_sorted, 95.0), 4),
            "p99": round(_percentile(lat_sorted, 99.0), 4),
            "max": round(lat_sorted[-1], 4) if lat_sorted else 0.0,
            "mean": round(sum(lat_sorted) / max(1, len(lat_sorted)), 4),
        },
        "ring2_oneshot_720": {
            "n_candidates": len(r2_lat_sorted),
            "p50": round(_percentile(r2_lat_sorted, 50.0), 4),
            "p95": round(_percentile(r2_lat_sorted, 95.0), 4),
            "p99": round(_percentile(r2_lat_sorted, 99.0), 4),
            "max": round(r2_lat_sorted[-1], 4) if r2_lat_sorted else 0.0,
            "mean": round(sum(r2_lat_sorted) / max(1, len(r2_lat_sorted)), 4),
        },
    }

    report["summary"] = {
        "clean_corpora_total_rows": total_clean_all,
        "clean_corpora_verified_passing_non_copy_total": total_clean_pass,
        "clean_corpora_verified_passing_non_copy_fp": total_clean_pass_fp,
        "clean_corpora_verified_passing_non_copy_fpr": round(total_clean_pass_fp / max(1, total_clean_pass), 6),
        "clean_corpora_known_identical_copies_caught": f"{total_clean_ident_caught}/{total_clean_ident_copies}",
        "ring2_passing_total": total_r2_pass,
        "ring2_passing_hard_reject_fp": total_r2_pass_fp,
        "ring2_passing_fpr": round(total_r2_pass_fp / max(1, total_r2_pass), 6),
        "all_verified_passing_non_copy_total": total_clean_pass + total_r2_pass,
        "all_verified_passing_non_copy_fp": total_clean_pass_fp + total_r2_pass_fp,
        "all_verified_passing_non_copy_fpr": round((total_clean_pass_fp + total_r2_pass_fp) / max(1, total_clean_pass + total_r2_pass), 6),
        "swarm_v2_winners_quarantine_caught": f"{report['quarantine_corpora']['swarm_v2_winners_quarantine']['hard_rejected']}/{report['quarantine_corpora']['swarm_v2_winners_quarantine']['total']}",
        "swarm_v2_dpo_quarantine_caught": f"{report['quarantine_corpora']['swarm_v2_dpo_quarantine']['hard_rejected']}/{report['quarantine_corpora']['swarm_v2_dpo_quarantine']['total']}",
        "ring2_failing_total": total_r2_fail,
        "ring2_failing_caught_or_repaired": total_r2_fail_caught_or_repaired,
        "ring2_failing_recall": round(total_r2_fail_caught_or_repaired / max(1, total_r2_fail), 4),
        "multi_branch_fail_caught_or_repaired": f"{mb_fail_caught}/{mb_fail_total}",
        "multi_branch_fail_recall": round(mb_fail_caught / max(1, mb_fail_total), 4),
        "non_drift_fail_caught_or_repaired": f"{non_drift_fail_caught_or_repaired}/{non_drift_fail_total}",
        "non_drift_fail_recall": round(non_drift_fail_caught_or_repaired / max(1, non_drift_fail_total), 4),
    }

    # 5. Live read-only repo preflight check
    live_rep = recipe_preflight.check_submission_repo("/home/ubuntu/projects/halo-wt-ft-inkling")
    report["live_repo_preflight"] = live_rep.to_dict()

    if verbose:
        print("\n=== SUMMARY ===")
        print(json.dumps(report["summary"], indent=2))
        print("\n=== LATENCY (ms) ===")
        print(json.dumps(report["latency_ms"], indent=2))
        print("\n=== LIVE REPO PREFLIGHT ===")
        print(json.dumps(report["live_repo_preflight"], indent=2))
    return report


if __name__ == "__main__":
    run_backtest(verbose=True)
