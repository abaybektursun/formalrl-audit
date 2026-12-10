"""Comprehensive pytest suite for the FormalRL-Audit executable reproducers (`01_`..`07_`).

Validates every exact rational witness (matching Lean 4.36 Waves 1–6), every zero-overhead
exact fix, per-reproducer `< 1.5s` latency, `< 5s` total suite wall-clock time, and
standalone CLI execution of both individual reproducers and `run_all.py`.
"""
from __future__ import annotations

import importlib
import json
import math
import subprocess
import sys
import time
from fractions import Fraction
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from reproducers import REPRODUCER_MODULES  # noqa: E402
from reproducers import run_all as run_all_mod  # noqa: E402


def test_01_alp_ddca_hopf_cycle() -> None:
    t0 = time.perf_counter()
    mod = importlib.import_module("reproducers.01_alp_ddca_hopf_cycle")
    res = mod.verify()
    elapsed = time.perf_counter() - t0

    assert elapsed < 1.5
    assert res["passed"] is True
    assert Fraction(res["softmax3_curl_beta1_l1_1_naive"]) == Fraction(1, 27)
    assert Fraction(res["softmax3_curl_beta1_l1_1_thm_lp"]) == Fraction(0)

    sc = res["single_context_inversion"]
    assert sc["integrating_factor_verified"] is True
    assert Fraction(sc["p0_naive"]) == Fraction(7, 12)
    assert Fraction(sc["p0_true"]) == Fraction(1, 8)
    assert Fraction(sc["U_at_p0_true"]) > Fraction(sc["U_at_p0_naive"])

    frob = res["b2_frobenius_helicity"]
    assert Fraction(frob["1"]["naive_helicity"]) == Fraction(1, 324)
    assert Fraction(frob["1/2"]["naive_helicity"]) == Fraction(1, 972)
    assert Fraction(frob["1/4"]["naive_helicity"]) == Fraction(1, 2592)
    assert all(Fraction(v["thm_lp_helicity"]) == Fraction(0) for v in frob.values())

    hopf = res["hopf_limit_cycle"]
    assert hopf["naive_eig_real"] > 0.02
    assert abs(hopf["thm_lp_curl_at_0"]) <= 1e-16
    assert hopf["cycle_work_naive"] > 0.10
    assert hopf["ode_lp_min_dU"] >= -1e-15
    assert hopf["sgd_G4_naive_revs"] > 5.0
    assert hopf["sgd_G4_lp_mean_U"] > hopf["sgd_G4_naive_mean_U"]


def test_02_graded_grpo_contact_form() -> None:
    t0 = time.perf_counter()
    mod = importlib.import_module("reproducers.02_graded_grpo_contact_form")
    res = mod.verify()
    elapsed = time.perf_counter() - t0

    assert elapsed < 1.5
    assert res["passed"] is True

    bm = res["binary_exactness_miracle"]
    assert bm["G2_simplex3"]["eps=0"]["curl"] == ["0", "0", "0"]
    assert bm["G2_simplex3"]["eps=0"]["frobenius"] == "0"
    assert bm["G3_unique_nondeg_variance"] == "2/9"
    assert bm["G3_exact_curl"] == "0"

    gc = res["graded_contact_form_simplex3"]
    assert Fraction(gc["eps0_frobenius"]) == Fraction(-2)
    assert Fraction(gc["eps_half_frobenius"]) == Fraction(-143, 210)
    assert gc["universal_strictly_negative"] is True
    assert gc["fix_dr_grpo_loo_curl"] == ["0", "0", "0"]
    assert Fraction(gc["fix_dr_grpo_loo_frobenius"]) == Fraction(0)

    g3 = res["graded_g3_softmax3_curl"]
    assert g3["exact_curl_Q_sqrt2_sqrt6"] == ["0", "-2/27", "0"]
    assert math.isclose(g3["curl_float"], -2.0 * math.sqrt(2.0) / 27.0, rel_tol=1e-14)

    jp = res["safe_vs_jackpot_bandit"]
    assert -137.91 < jp["grpo_std_projection"] < -137.89
    assert Fraction(jp["fix_dr_grpo_loo_projection"]) == Fraction(1)


def test_03_bf16_quant_curl_and_sr() -> None:
    t0 = time.perf_counter()
    mod = importlib.import_module("reproducers.03_bf16_quant_curl_and_sr")
    res = mod.verify()
    elapsed = time.perf_counter() - t0

    assert elapsed < 1.5
    assert res["passed"] is True
    assert Fraction(res["binary_bf16_rtn_curl"]) == Fraction(0)
    assert res["binary_matches_bernstein_potential"] is True
    assert Fraction(res["graded_R3_simplex_curl"]) == Fraction(1, 256)
    assert Fraction(res["graded_R3_softmax3_curl"]) == Fraction(1, 6912)
    assert Fraction(res["graded_R4_frobenius"]) == Fraction(503637, 16777216)

    # THM-H10 16-bit SR restoration checks
    assert Fraction(res["sr16_exhaustive_65536_bias"]) == Fraction(0)
    assert Fraction(res["sr_cont_R3_curl"]) == Fraction(0)
    assert Fraction(res["sr_cont_R4_frobenius"]) == Fraction(0)
    assert Fraction(res["sr16_on_subgrid_R3_rtn_curl"]) == Fraction(3, 128)
    assert Fraction(res["sr16_on_subgrid_R3_sr16_curl"]) == Fraction(0)
    assert Fraction(res["sr16_on_subgrid_R4_rtn_frobenius"]) == Fraction(-147315, 1048576)
    assert Fraction(res["sr16_on_subgrid_R4_sr16_frobenius"]) == Fraction(0)
    assert res["sr16_R3_reduction_factor"] > 10000.0
    assert res["sr16_R4_reduction_factor"] > 10000.0


def test_04_exgrpo_clipcov_ar3po() -> None:
    t0 = time.perf_counter()
    mod = importlib.import_module("reproducers.04_exgrpo_clipcov_ar3po")
    res = mod.verify()
    elapsed = time.perf_counter() - t0

    assert elapsed < 1.5
    assert res["passed"] is True

    cc = res["clipcov_q22"]
    assert Fraction(cc["proj_exact"]) == Fraction(-4183306709, 400000000)
    assert cc["flat_payoff_drift"] == ["-6381/320000", "6381/320000"]
    assert cc["n_pos_ties_of_256"] == 78

    ar = res["ar3po_exgrpo_q21"]
    assert Fraction(ar["graded_proj_exact"]) == Fraction(-708, 125)
    assert ar["binary_exact_potential_verified"] is True

    sl = res["scarf_lo_q23"]
    assert Fraction(sl["V_split"]) == Fraction(3)
    assert Fraction(sl["branch1_exact_loss"]) == Fraction(1, 3)
    assert Fraction(sl["split_exact_loss"]) == Fraction(1, 2)
    assert Fraction(sl["branch2_exact_loss"]) == Fraction(2, 3)
    assert sl["guard_impossibility"]["trunc_mass_loss"] >= 0.80

    e13 = res["fix_e13_budget_gate"]
    assert e13["cx3_e13_budget_gate_rho0p10_proj"] > 0.20
    assert e13["kf_e13_budget_gate_reversals"] == 0
    assert e13["kf_e13_budget_gate_min_cos"] > 0.99


def test_05_prefix_tree_blup_shrinkage() -> None:
    t0 = time.perf_counter()
    mod = importlib.import_module("reproducers.05_prefix_tree_blup_shrinkage")
    res = mod.verify()
    elapsed = time.perf_counter() - t0

    assert elapsed < 1.5
    assert res["passed"] is True

    e2 = res["inclusive_subtree_sign_flip"]
    assert Fraction(e2["w2_root"]) == Fraction(1, 2)
    assert Fraction(e2["w2_depth1"]) == Fraction(11, 40)
    assert Fraction(e2["inner_incl_gradJ"]) == Fraction(-578259, 640000000)
    assert Fraction(e2["fix_loo_proj_ratio"]) == Fraction(1)

    q32 = res["blup_universal_impossibility"]
    assert Fraction(q32["G3_mse_loo_exact"]) == Fraction(5, 96)
    assert Fraction(q32["G3_exact_64tuple_checks"]["0"]["excess_exact"]) == Fraction(5, 192)
    assert Fraction(q32["G3_exact_64tuple_checks"]["2"]["excess_exact"]) == Fraction(13, 4800)
    assert q32["universal_grid_all_strictly_worse"] is True

    q33 = res["future_branch_leakage_q33"]
    assert Fraction(q33["target_00"]) == Fraction(-1, 9)
    assert Fraction(q33["fix_bLOO_00"]) == Fraction(-1, 9)
    assert Fraction(q33["fix_bSib_00"]) == Fraction(-1, 9)
    assert Fraction(q33["leaky_bStruct_00"]) == Fraction(-7, 54)
    assert Fraction(q33["exact_bias_00"]) == Fraction(-1, 54)

    js = res["js_outlier_energy_breakdown"]
    assert Fraction(js["exact_loo_total_63"]) == Fraction(63, 4)
    assert Fraction(js["exact_pop_zeng_ratio_lb"]) == Fraction(256, 63)
    assert Fraction(js["exact_m1_4_total_risk"]) == Fraction(319, 4)
    assert js["rb_zeng_full_mse_ratio_vs_loo"] > 3.9
    assert Fraction(js["fix_ews_v2_outlier_excess"]) == Fraction(0)


def test_06_fp4_lora_42tie_faircast() -> None:
    t0 = time.perf_counter()
    mod = importlib.import_module("reproducers.06_fp4_lora_42tie_faircast")
    res = mod.verify()
    elapsed = time.perf_counter() - t0

    assert elapsed < 1.5
    assert res["passed"] is True

    q11 = res["q1_1_classification"]
    assert q11["tie_significands_count"] == 42
    assert q11["total_inexact_significands"] == 85
    assert Fraction(q11["max_rel_err"]) == Fraction(1, 261)
    assert q11["max_rel_err_k"] == 174
    assert q11["fix_nvfp4_6bit_inexact_count"] == 0

    q12 = res["q1_2_tie_flip_and_double_rounding"]
    assert Fraction(q12["exact_real_w_bf16"]) == Fraction(388, 256)
    assert Fraction(q12["exact_real_w_minus_2m24_bf16"]) == Fraction(386, 256)
    assert q12["f32_add_w_minus_2m24_rounds_back_to_w"] is True
    assert Fraction(q12["f32_then_bf16_w_minus_2m23"]) == Fraction(386, 256)
    assert q12["all42_exact_real_flips"] == 42
    assert q12["all42_f32_half_ulp_flips"] == 0
    assert q12["all42_f32_1ulp_flips"] == 42
    assert q12["all42_f32_strict_lt_2m24w_flips"] == 42

    fc = res["fair_cast_2610_41073_audit"]
    assert fc["on_grid_2m9_absorbed_of_256"] == 256
    assert fc["arxiv_u_div_2_up_fails_of_128"] == 0
    assert fc["arxiv_u_div_2_dn_fails_of_128"] == 1
    assert Fraction(fc["k128_true_h_minus"]) == Fraction(1, 512)
    assert Fraction(fc["k128_witness_bf16"]) == Fraction(255, 256)
    assert fc["fix_sr16_unbiased_on_grid_and_tie"] is True


def test_07_wave_a_dapo_gspo_dpo_notathomas() -> None:
    t0 = time.perf_counter()
    mod = importlib.import_module("reproducers.07_wave_a_dapo_gspo_dpo_notathomas")
    res = mod.verify()
    elapsed = time.perf_counter() - t0

    assert elapsed < 1.5
    assert res["passed"] is True

    dapo = res["dapo_dynamic_sampling"]
    assert Fraction(dapo["G2_filtered_scale_at_p_1_4"]) == Fraction(8, 3)
    assert Fraction(dapo["M2_2_filtered_deriv"]) == Fraction(-14, 9)
    assert Fraction(dapo["M2_3_shared_denom_curl_at_0"]) == Fraction(1, 4)
    assert Fraction(dapo["B2_dapo_pool_rejection_curl"]) == Fraction(-64, 49)
    assert Fraction(dapo["fix_unweighted_loo_curl"]) == Fraction(0)

    gspo = res["gspo_geometric_mean_is"]
    assert Fraction(gspo["M3_2_L2_E_q_rho_exact_fix"]) == Fraction(1)
    assert Fraction(gspo["M3_2_L2_E_q_s_gspo"]) == Fraction(4, 5)
    assert gspo["M3_4_unclipped_raw_ratio_eps0p1_L128_float"] > 198000.0

    di = res["dpo_vs_ipo"]
    assert di["dpo_beta_collapse_all_betas_verified"] is True
    assert Fraction(di["ipo_ascent_at_over_3_2_reversed"]) == Fraction(-1)
    assert Fraction(di["fix_hinge_ipo_ascent_at_over_3_2"]) == Fraction(0)

    nt = res["nota_thomas_2state_chain"]
    assert Fraction(nt["origin_checks_by_gamma"]["1/2"]["curl_at_origin"]) == Fraction(1, 32)
    assert Fraction(nt["origin_checks_by_gamma"]["9/10"]["curl_at_origin"]) == Fraction(1, 160)
    assert Fraction(nt["origin_checks_by_gamma"]["9/10"]["fix_curl_at_origin"]) == Fraction(0)
    assert Fraction(nt["origin_checks_by_gamma"]["9/10"]["square_loop_work_nt"]) == Fraction(1, 40)
    assert Fraction(nt["origin_checks_by_gamma"]["9/10"]["square_loop_work_fix"]) == Fraction(0)


def test_run_all_and_runtime_budget() -> None:
    summary = run_all_mod.run_all()
    assert summary["all_passed"] is True
    assert summary["n_passed"] == len(REPRODUCER_MODULES) == 7
    assert summary["total_ms"] < 5000.0
    for row in summary["reproducers"]:
        assert row["passed"] is True
        assert row["elapsed_ms"] < 1500.0


@pytest.mark.parametrize("mod_name", REPRODUCER_MODULES)
def test_standalone_cli_execution(mod_name: str) -> None:
    script = REPO_ROOT / "reproducers" / f"{mod_name}.py"
    proc = subprocess.run(
        [sys.executable, str(script)],
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
        check=True,
        timeout=10,
    )
    payload = json.loads(proc.stdout)
    assert payload["reproducer"] == mod_name
    assert payload["passed"] is True


def test_run_all_cli_table_and_json() -> None:
    script = REPO_ROOT / "reproducers" / "run_all.py"
    proc_tbl = subprocess.run(
        [sys.executable, str(script)],
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
        check=True,
        timeout=15,
    )
    assert "7/7 ALL PASS" in proc_tbl.stdout

    proc_json = subprocess.run(
        [sys.executable, str(script), "--json"],
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
        check=True,
        timeout=15,
    )
    data = json.loads(proc_json.stdout)
    assert data["all_passed"] is True
    assert data["n_passed"] == 7
    assert data["total_ms"] < 5000.0
