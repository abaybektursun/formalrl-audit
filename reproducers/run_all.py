#!/usr/bin/env python3
"""Master runner for the FormalRL-Audit executable counterexample & verification suite.

Executes all 10 standalone reproducers in order, measures exact wall-clock ms per
reproducer, prints a crisp scorecard table (or JSON with `--json`), and exits `0`
if and only if all 10 reproducers pass.
"""
from __future__ import annotations

import argparse
import importlib
import json
import sys
import time
from pathlib import Path
from typing import Any

# Support invocation both as `python3 reproducers/run_all.py` and `python3 -m reproducers.run_all`
_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from reproducers import REPRODUCER_MODULES  # noqa: E402


def _headline_metric(mod_name: str, res: dict[str, Any]) -> str:
    if mod_name == "01_alp_ddca_hopf_cycle":
        revs = res["hopf_limit_cycle"]["sgd_G4_naive_revs"]
        return f"dω={res['softmax3_curl_beta1_l1_1_naive']} | B=2 ω∧dω={res['b2_frobenius_helicity']['1']['naive_helicity']} | SGD={revs:.2f} orbits vs LP=0"
    if mod_name == "02_graded_grpo_contact_form":
        c = res["graded_contact_form_simplex3"]
        jp = res["safe_vs_jackpot_bandit"]["grpo_std_projection"]
        return f"ω∧dω={c['eps0_frobenius']} (ε=0), {c['eps_half_frobenius']} (ε=1/2) | jackpot={jp:.2f} vs LOO=+1"
    if mod_name == "03_bf16_quant_curl_and_sr":
        return f"dω=+{res['graded_R3_simplex_curl']} | ω∧dω=+{res['graded_R4_frobenius']} | SR16=0"
    if mod_name == "04_exgrpo_clipcov_ar3po":
        cc = res["clipcov_q22"]["proj_float"]
        ar = res["ar3po_exgrpo_q21"]["graded_proj_exact"]
        e13 = res["fix_e13_budget_gate"]["kf_e13_budget_gate_min_cos"]
        return f"ClipCov={cc:.4f} | AR3PO={ar} | E13 min_cos={e13:.4f}"
    if mod_name == "05_prefix_tree_blup_shrinkage":
        lk = res["future_branch_leakage_q33"]["exact_bias_00"]
        js = res["js_outlier_energy_breakdown"]["rb_zeng_full_mse_ratio_vs_loo"]
        return f"sign-flip={res['inclusive_subtree_sign_flip']['inner_incl_gradJ']} | leak={lk} | JS={js:.2f}x"
    if mod_name == "06_fp4_lora_42tie_faircast":
        n_ties = res["q1_1_classification"]["tie_significands_count"]
        f32_h = res["q1_2_tie_flip_and_double_rounding"]["all42_f32_half_ulp_flips"]
        f32_1 = res["q1_2_tie_flip_and_double_rounding"]["all42_f32_1ulp_flips"]
        abs_n = res["fair_cast_2610_41073_audit"]["on_grid_2m9_absorbed_of_256"]
        return f"{n_ties}/128 ties | f32(2^-24)={f32_h}/42 vs f32(2^-23)={f32_1}/42 | FairCast={abs_n}/256"
    if mod_name == "07_wave_a_dapo_gspo_dpo_notathomas":
        dapo_c = res["dapo_dynamic_sampling"]["B2_dapo_pool_rejection_curl"]
        gspo_e = res["gspo_geometric_mean_is"]["M3_2_L2_E_q_s_gspo"]
        ipo_r = res["dpo_vs_ipo"]["ipo_ascent_at_over_3_2_reversed"]
        nt_c = res["nota_thomas_2state_chain"]["origin_checks_by_gamma"]["9/10"]["curl_at_origin"]
        return f"DAPO dω={dapo_c} | GSPO E[s]={gspo_e} | IPO rev={ipo_r} | NT dω={nt_c}"
    if mod_name == "08_wave7_rlvr_partials":
        dr = res["dr_grpo_bessel"]["M1_3b_bessel_reversed_ascent"]
        rpp = res["reinforce_pp_vapo"]["M2_2_hetero_r1_2_r2_1_curls"]["0"]
        bpo = res["bpo_retrospective_fork"]["M5_3_three_action_bpo_reversed"]
        mis = res["tis_mis_cispo"]["M6_2_mis_masked_reversed"]
        return f"DrGRPO={dr} | R++ dω={rpp} | BPO={bpo} | MIS={mis} | Edge=-u/4 vs SR=0"
    if mod_name == "09_wave8_tier2_rlhf":
        bt = res["instructgpt_bt"]["M1_3_condorcet_2_3_odds_product"]
        kto = res["kto_obstructions"]["M2_3_detached_z_curl_at_1_0_exact"]
        nash = res["nash_md_vs_replicator"]["M5_3_replicator_curl_at_center"]
        raz = res["dpo_razin_displacement"]["M6_3_2d_unit_norm_p0_deriv"]
        return f"BT odds={bt} | KTO dω={kto:.4f} | Nash dω={nash} | Razin={raz}"
    if mod_name == "10_wave9_tier1_classics":
        trpo = res["trpo_mean_kl"]["M3_5_eta_diff_true"]
        ppo = res["ppo_wang_2020"]["M5_5_two_state_eta_diff"]
        vt = res["vtrace_impala_scarf"]["M7_4_shifted_bias"]
        rf = res["reinforce_williams_1992"]["M1_5_var_mean_baseline"]
        return f"REINF var={rf}->0 | TRPO={trpo} | PPO={ppo} | V-trace={vt}"
    return "OK"


def run_all() -> dict[str, Any]:
    rows: list[dict[str, Any]] = []
    t_all_start = time.perf_counter()
    all_passed = True

    for mod_name in REPRODUCER_MODULES:
        t0 = time.perf_counter()
        try:
            mod = importlib.import_module(f"reproducers.{mod_name}")
            res = mod.verify()
            elapsed_ms = (time.perf_counter() - t0) * 1000.0
            passed = bool(res.get("passed") is True)
            if not passed:
                all_passed = False
            rows.append(
                {
                    "module": mod_name,
                    "passed": passed,
                    "elapsed_ms": elapsed_ms,
                    "headline": _headline_metric(mod_name, res),
                    "result": res,
                }
            )
        except Exception as exc:  # pragma: no cover
            elapsed_ms = (time.perf_counter() - t0) * 1000.0
            all_passed = False
            rows.append(
                {
                    "module": mod_name,
                    "passed": False,
                    "elapsed_ms": elapsed_ms,
                    "headline": f"ERROR: {type(exc).__name__}: {exc}",
                    "result": None,
                }
            )

    total_ms = (time.perf_counter() - t_all_start) * 1000.0
    return {
        "all_passed": all_passed,
        "n_passed": sum(1 for r in rows if r["passed"]),
        "n_total": len(rows),
        "total_ms": total_ms,
        "reproducers": rows,
    }


def _print_scorecard(summary: dict[str, Any]) -> None:
    print("=" * 112)
    print("FormalRL-Audit — Executable Exact Counterexample & Verification Suite")
    print("=" * 112)
    print(f"{'#':>2}  {'Reproducer':<36} {'Status':<6} {'Time (ms)':>10}  Key Verified Exact Witness vs Fix")
    print("-" * 112)
    for idx, row in enumerate(summary["reproducers"], start=1):
        status = "PASS" if row["passed"] else "FAIL"
        print(f"{idx:>2}  {row['module']:<36} {status:<6} {row['elapsed_ms']:>10.1f}  {row['headline']}")
    print("-" * 112)
    if summary["all_passed"]:
        status_str = f"{summary['n_passed']}/{summary['n_total']} ALL PASS"
    else:
        n_failed = summary["n_total"] - summary["n_passed"]
        status_str = f"{n_failed}/{summary['n_total']} FAILED"
    print(
        f"Summary: {status_str} "
        f"| Total wall-clock: {summary['total_ms']:.1f} ms ({summary['total_ms'] / 1000.0:.3f} s)"
    )
    print("=" * 112)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run all FormalRL-Audit exact reproducers.")
    parser.add_argument("--json", action="store_true", help="Emit full structured JSON output.")
    args = parser.parse_args(argv)

    summary = run_all()
    if args.json:
        print(json.dumps(summary, indent=2))
    else:
        _print_scorecard(summary)
    return 0 if summary["all_passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
