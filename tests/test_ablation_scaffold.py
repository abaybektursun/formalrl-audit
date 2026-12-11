"""Comprehensive CPU verification test suite for the Open-Weight GPU Ablation Harness.

Verifies every component of `experiments/open_weight_ablations/` with zero GPU spend:
  - `scripts/preflight_cpu_gate.py` (positive + negative misconfiguration rejection)
  - `rewards/graded_verifiers.py` (all 4 deterministic verifiers + all verl advantage hooks)
  - `scripts/frozen_oracle_probe.py --cpu-smoke` (real PyTorch autograd Stage 0b oracle)
  - `analysis/stats_and_plots.py` (BCa, DiD, Green's-theorem circle = pi*r^2, McNemar/CMH, Holm-Bonferroni, P6 LaTeX)
  - `scripts/run_stage_gated.sh` (`bash -n` + `--dry-run` shortest-first ladder & teardown receipt)
"""

from __future__ import annotations

import json
import math
from pathlib import Path
import subprocess
import sys

import numpy as np
import pytest
import torch

REPO_ROOT = Path(__file__).resolve().parent.parent
ABLATION_ROOT = REPO_ROOT / "experiments" / "open_weight_ablations"

for _p in (str(REPO_ROOT), str(ABLATION_ROOT)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from analysis.stats_and_plots import (  # noqa: E402
    bca_paired_bootstrap,
    cmh_stratified_test,
    difference_in_differences,
    evaluate_stage_gate,
    generate_p6_section7_artifacts,
    greens_theorem_phase_metrics,
    holm_bonferroni,
    mcnemar_exact_test,
)
from rewards.graded_verifiers import (  # noqa: E402
    NON_DYADIC_TIERS,
    RUBRIC_4TIER_VALUES,
    SPEEDUP_DISCRETE_TIERS,
    ar3po_graded_advantage,
    bf16_rtn_loo_advantage,
    budget_gate_advantage,
    clip_cov_mask_advantage,
    countdown_binary,
    ebpo_shrinkage_advantage,
    ews_v22_shrinkage_advantage,
    exact_loo_advantage,
    grpo_std_advantage,
    keyed_sr_loo_advantage,
    naive_loo_alp_advantage,
    non_dyadic_graded,
    rubric_4tier_graded,
    safe_vs_fast_speedup,
    thm_e9_lp_advantage,
    verl_compute_advantage_hook,
    zeng_js_advantage,
)
from rl_audit.curl_probe import (  # noqa: E402
    LEVEL_0_EXACT,
    LEVEL_1_CONFORMALLY_EXACT,
    LEVEL_2_FROBENIUS_NON_INTEGRABLE,
    probe_estimator,
)
from rl_audit.torch_probe import adapt_verl_advantage, probe_torch_advantage  # noqa: E402
from scripts.frozen_oracle_probe import run_cpu_smoke  # noqa: E402
from scripts.preflight_cpu_gate import run_preflight  # noqa: E402


# ===========================================================================
# 1. Docs & Preflight CPU Gate Tests
# ===========================================================================


def test_preregistration_and_readme_present() -> None:
    prereg = (ABLATION_ROOT / "PREREGISTRATION.md").read_text(encoding="utf-8")
    readme = (ABLATION_ROOT / "README.md").read_text(encoding="utf-8")
    for token in (
        "Stage 0a",
        "Stage 0b",
        "Exp A1-Fast",
        "Exp A2-Fast",
        "Exp A3-Fast",
        "Exp A4-Fast",
        "Holm",
        "BCa",
        "Green",
        "McNemar",
        "Radical Honesty",
    ):
        assert token in prereg, f"PREREGISTRATION.md missing expected section/token: {token}"
    assert "preflight_cpu_gate.py" in readme
    assert "run_stage_gated.sh" in readme
    assert "--auto-shutdown" in readme


def test_preflight_cpu_gate_passes_and_writes_receipt(tmp_path: Path) -> None:
    receipt_path = tmp_path / "preflight_receipt.json"
    report = run_preflight(json_out=receipt_path)
    assert report["passed"] is True
    assert report["failed_checks"] == 0
    assert report["passed_checks"] == report["total_checks"]
    assert report["total_checks"] >= 50
    assert receipt_path.is_file()
    saved = json.loads(receipt_path.read_text(encoding="utf-8"))
    assert saved["passed"] is True
    assert "PREREGISTRATION.md" in saved["sha256_manifest"]
    for cfg_name in (
        "smoke_15step.yaml",
        "stage0_frozen_oracle.yaml",
        "exp_a1_binary_vs_graded.yaml",
        "exp_a2_alp_vs_thm_e9.yaml",
        "exp_a3_bf16_vs_keyed_sr.yaml",
        "exp_a4_outlier_shrinkage.yaml",
    ):
        assert cfg_name in saved["sha256_manifest"]


def test_preflight_cpu_gate_cli_fails_on_misconfigured_yaml(tmp_path: Path) -> None:
    bad_cfg_dir = tmp_path / "bad_configs"
    bad_cfg_dir.mkdir()
    # Deliberately buggy base config: graded rewards + norm_adv_by_std_in_grpo=True (violates RL-LAW-01!)
    (bad_cfg_dir / "bad_recipe.yaml").write_text(
        """
experiment_id: bad_test
stage: test
model:
  path: Qwen/Qwen3-4B-Base
algorithm:
  adv_estimator: grpo
  norm_adv_by_std_in_grpo: true
rl_audit:
  reward_regime: graded
  dtype: fp32
arms:
  - name: bad_arm
    expected_contract_blocking: false
    expected_violation_laws: []
    overrides: {}
""",
        encoding="utf-8",
    )
    proc = subprocess.run(
        [
            sys.executable,
            str(ABLATION_ROOT / "scripts" / "preflight_cpu_gate.py"),
            "--configs-dir",
            str(bad_cfg_dir),
            "--allow-partial-configs",
            "--quiet",
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 1, f"Expected preflight gate to fail on RL-LAW-01 violation, got rc={proc.returncode}"
    assert "PREFLIGHT_FAIL" in proc.stdout


# ===========================================================================
# 2. Deterministic Reward Verifier Tests
# ===========================================================================


def test_countdown_binary_verifier_exact_and_safe() -> None:
    # Valid answers in multiple formats
    assert countdown_binary("<answer>(10 + 5) * 2</answer>", [10, 5, 2], 30) == 1.0
    assert countdown_binary("Step 1...\n<answer>(10 + 5) * 2 = 30</answer>", [10, 5, 2], 30) == 1.0
    assert countdown_binary(r"Therefore \boxed{(25 - 5) / 4}", [25, 5, 4], 5) == 1.0
    assert countdown_binary("<answer>6 × 7 ÷ 2</answer>", [6, 7, 2], 21) == 1.0
    # Rational intermediate arithmetic: (1 / 3) * 9 = 3 exactly
    assert countdown_binary("<answer>(1 / 3) * 9</answer>", [1, 3, 9], 3) == 1.0

    # Invalid / cheating / security cases must return 0.0 cleanly
    assert countdown_binary("<answer>10 + 10 + 10</answer>", [10, 5, 2], 30) == 0.0  # number reuse
    assert countdown_binary("<answer>10 * 3</answer>", [10, 5, 2], 30) == 0.0  # invented number
    assert countdown_binary("<answer>10 / (5 - 5)</answer>", [10, 5, 5], 0) == 0.0  # div by zero
    assert countdown_binary("<answer>__import__('os').system('id')</answer>", [1, 2], 3) == 0.0
    assert countdown_binary("<answer>9 ** 9 ** 9</answer>", [9, 9, 9], 1) == 0.0
    assert countdown_binary("", [1, 2], 3) == 0.0

    # Subset mode when require_all_numbers=False
    assert countdown_binary("<answer>10 + 5</answer>", [10, 5, 2], 15, require_all_numbers=False) == 1.0
    assert countdown_binary("<answer>10 + 5</answer>", [10, 5, 2], 15, require_all_numbers=True) == 0.0


def test_rubric_4tier_and_speedup_and_non_dyadic_verifiers() -> None:
    # 4-tier rubric {0.0, 0.25, 0.50, 1.0}
    assert rubric_4tier_graded(0, 8) == 0.0
    assert rubric_4tier_graded(1, 8) == 0.0
    assert rubric_4tier_graded(2, 8) == 0.25
    assert rubric_4tier_graded(3, 8) == 0.25
    assert rubric_4tier_graded(4, 8) == 0.50
    assert rubric_4tier_graded(7, 8) == 0.50
    assert rubric_4tier_graded(8, 8) == 1.0
    assert rubric_4tier_graded(test_results=[True, True, False, False]) == 0.50
    assert rubric_4tier_graded(8, 8, syntax_ok=False) == 0.0
    assert rubric_4tier_graded(8, 8, runtime_ok=False) == 0.0
    assert RUBRIC_4TIER_VALUES == (0.0, 0.25, 0.50, 1.0)

    # Heavy-tailed Safe-vs-Fast {0.0, 0.49, 2.0, 10.0}
    assert safe_vs_fast_speedup(False, 5.0) == 0.0
    assert safe_vs_fast_speedup(True, 1.0) == 0.49
    assert safe_vs_fast_speedup(True, 1.49) == 0.49
    assert safe_vs_fast_speedup(True, 1.50) == 2.0
    assert safe_vs_fast_speedup(True, 3.49) == 2.0
    assert safe_vs_fast_speedup(True, 3.50) == 10.0
    assert safe_vs_fast_speedup(True, baseline_ms=40.0, candidate_ms=10.0) == 10.0
    assert safe_vs_fast_speedup(True, baseline_ms=40.0, candidate_ms=0.0) == 0.0
    assert safe_vs_fast_speedup(True, float("nan")) == 0.0
    assert math.isclose(safe_vs_fast_speedup(True, 2.0, continuous=True), 2.49, rel_tol=1e-12)
    assert safe_vs_fast_speedup(True, 10.0, continuous=True) == 10.0
    assert SPEEDUP_DISCRETE_TIERS == (0.0, 0.49, 2.0, 10.0)

    # Non-dyadic graded {0.0, 0.37, 1.13, 3.71}
    assert tuple(non_dyadic_graded(tier=i) for i in range(4)) == NON_DYADIC_TIERS
    assert non_dyadic_graded(0, 8) == 0.0
    assert non_dyadic_graded(2, 8) == 0.37
    assert non_dyadic_graded(5, 8) == 1.13
    assert non_dyadic_graded(8, 8) == 3.71
    assert non_dyadic_graded(tier=3, syntax_ok=False) == 0.0
    with pytest.raises(ValueError):
        non_dyadic_graded(tier=4)


# ===========================================================================
# 3. Advantage Hook Mathematical & Cohomological Tests
# ===========================================================================


def test_group_advantage_hooks_py_and_torch_parity() -> None:
    rewards = [0.0, 0.49, 2.0, 10.0]
    lengths = [0.2, 0.4, 0.6, 0.9]
    r_t = torch.tensor(rewards, dtype=torch.float64)
    l_t = torch.tensor(lengths, dtype=torch.float64)

    # Exact LOO parity & zero-sum
    a_loo_py = exact_loo_advantage(rewards)
    a_loo_pt = exact_loo_advantage(r_t)
    assert np.allclose(a_loo_py, a_loo_pt.numpy(), atol=1e-12)
    assert abs(sum(a_loo_py)) < 1e-12

    # GRPO std parity
    a_std_py = grpo_std_advantage(rewards, eps=1e-6)
    a_std_pt = grpo_std_advantage(r_t, eps=1e-6)
    assert np.allclose(a_std_py, a_std_pt.numpy(), atol=1e-12)

    # THM-E9 LP vs Naive LOO ALP parity & exact cross-term identity
    a_e9_py = thm_e9_lp_advantage(rewards, lengths, beta=0.35, l0=0.0, l1=1.0)
    a_e9_pt = thm_e9_lp_advantage(r_t, l_t, beta=0.35, l0=0.0, l1=1.0)
    a_na_py = naive_loo_alp_advantage(rewards, lengths, beta=0.35, l0=0.0, l1=1.0)
    a_na_pt = naive_loo_alp_advantage(r_t, l_t, beta=0.35, l0=0.0, l1=1.0)
    assert np.allclose(a_e9_py, a_e9_pt.numpy(), atol=1e-12)
    assert np.allclose(a_na_py, a_na_pt.numpy(), atol=1e-12)
    # Exact algebraic cross-term check: a_e9 - a_naive == -beta * l1 * Lb_{-g} * (R_g - Rbar_{-g})
    l_loo = [(sum(lengths) - lengths[i]) / 3.0 for i in range(4)]
    expected_diff = [-0.35 * l_loo[i] * a_loo_py[i] for i in range(4)]
    got_diff = [a_e9_py[i] - a_na_py[i] for i in range(4)]
    assert np.allclose(got_diff, expected_diff, atol=1e-12)

    # BF16 RTN vs THM-H10 keyed SR parity
    a_bf16_py = bf16_rtn_loo_advantage(rewards)
    a_bf16_pt = bf16_rtn_loo_advantage(r_t.float())
    assert np.allclose(a_bf16_py, a_bf16_pt.float().numpy(), atol=1e-6)

    a_sr_py = keyed_sr_loo_advantage(rewards, seed=7, row_id=0, depth=0, stream=0)
    a_sr_pt = keyed_sr_loo_advantage(r_t.float(), seed=7, row_id=0, depth=0, stream=0)
    assert np.allclose(a_sr_py, a_sr_pt.float().numpy(), atol=0.0)


def test_cohomological_levels_and_verl_adapter() -> None:
    assert probe_estimator(exact_loo_advantage).classification == LEVEL_0_EXACT
    assert probe_estimator(thm_e9_lp_advantage).classification == LEVEL_0_EXACT
    assert probe_estimator(keyed_sr_loo_advantage).classification == LEVEL_0_EXACT

    rep_std = probe_estimator(grpo_std_advantage, reward_regime="graded")
    assert rep_std.classification == LEVEL_2_FROBENIUS_NON_INTEGRABLE
    assert rep_std.binary_exact is True
    assert rep_std.jackpot_ascent_ratio < -100.0

    rep_alp = probe_estimator(naive_loo_alp_advantage, reward_regime="graded")
    assert rep_alp.classification == LEVEL_1_CONFORMALLY_EXACT
    assert rep_alp.multi_prompt_classification == LEVEL_2_FROBENIUS_NON_INTEGRABLE

    rep_bf16 = probe_estimator(bf16_rtn_loo_advantage, reward_regime="graded")
    assert rep_bf16.classification == LEVEL_2_FROBENIUS_NON_INTEGRABLE
    assert rep_bf16.binary_exact is True

    # verl adapter check via torch_probe
    verl_loo = adapt_verl_advantage(verl_compute_advantage_hook, norm_adv_by_std_in_grpo=False)
    verl_std = adapt_verl_advantage(verl_compute_advantage_hook, norm_adv_by_std_in_grpo=True)
    assert probe_torch_advantage(verl_loo, dtype="float32", group_size=4).classification == LEVEL_0_EXACT
    assert probe_torch_advantage(verl_std, dtype="float32", group_size=4).classification == LEVEL_2_FROBENIUS_NON_INTEGRABLE


def test_shrinkage_clip_cov_ar3po_and_budget_gate_hooks() -> None:
    # Small batch B=16 < 32: EWS v2.2 must return exact constant LOO bit-for-bit
    r_small = [0.0, 1.0, 0.0, 1.0] * 16
    g_small = [q for q in range(16) for _ in range(4)]
    a_ews_small, info_small = ews_v22_shrinkage_advantage(r_small, g_small, return_info=True)
    assert info_small["active"] is False
    for q in range(16):
        sl = slice(4 * q, 4 * (q + 1))
        assert a_ews_small[sl] == exact_loo_advantage(r_small[sl])

    # Heterogeneous batch B=64 (60 regular W=10 + 4 long-dead outliers W=250)
    r_64: list[float] = []
    g_64: list[int] = []
    w_64: list[float] = []
    for q in range(60):
        r_64.extend([1.0, 0.0, 0.5, 0.0] if q % 2 == 0 else [0.49, 0.0, 2.0, 0.0])
        g_64.extend([q] * 4)
        w_64.extend([10.0] * 4)
    for q in range(60, 64):
        r_64.extend([0.0, 0.0, 0.0, 0.0])
        g_64.extend([q] * 4)
        w_64.extend([250.0] * 4)

    a_ews_64, info_64 = ews_v22_shrinkage_advantage(r_64, g_64, w_64, return_info=True)
    a_zeng_64, zeng_info = zeng_js_advantage(r_64, g_64, return_info=True)
    a_ebpo_64, ebpo_info = ebpo_shrinkage_advantage(r_64, g_64, return_info=True)
    assert info_64["active"] is True
    assert info_64["outlier_fallback_count"] == 16
    # On all 4 long-dead outlier prompts, EWS keeps exact 0.0 advantage while Zeng JS injects nonzero baseline noise!
    assert all(a == 0.0 for a in a_ews_64[60 * 4 :])
    assert all(a < 0.0 for a in a_zeng_64[60 * 4 :])
    assert zeng_info["mean_lam"] > 0.0
    assert ebpo_info["mean_lam"] > 0.0

    # AR3PO injects negative advantage into all-zero groups
    a_ar3po, ar3po_info = ar3po_graded_advantage(r_64, g_64, cached_success_reward=0.49, return_info=True)
    assert ar3po_info["n_groups_injected"] == 4
    assert all(math.isclose(a, -0.49 / 4.0) for a in a_ar3po[60 * 4 :])

    # Clip-Cov detaches top 5% high-covariance entries
    adv_tok = [1.0, 0.8, 0.6, 0.4, -0.5] * 4  # 20 tokens
    lp_tok = [-0.1] * 20
    ent_tok = [1.5] * 20
    clipped, clip_info = clip_cov_mask_advantage(adv_tok, lp_tok, ent_tok, ratio=0.10, return_info=True)
    assert clip_info["n_detached"] == 2
    assert sum(1 for v in clipped if v == 0.0) == 2

    # THM-E13 budget_gate: both vector mode and token mode
    fresh = [1.0, -0.5, 0.25, -0.75]
    delta = [-10.0, 5.0, -2.5, 7.5]
    gated, g_info = budget_gate_advantage(fresh, delta, rho=0.10, is_delta=True, return_info=True)
    assert g_info["clipped"] is True
    assert g_info["cos_vs_fresh"] >= math.sqrt(1.0 - 0.10**2) - 1e-9

    tok_w = [1.0] * 20
    gated_tok, gt_info = budget_gate_advantage(
        adv_tok,
        rho=0.10,
        logprobs=lp_tok,
        entropies=ent_tok,
        tok_energies=tok_w,
        g_norm=2.0,
        n_norm=20.0,
        return_info=True,
    )
    assert gt_info["mode"] == "token_budget_gate"
    assert gt_info["used"] <= gt_info["budget"] * (1.0 + 1e-11)
    assert len(gated_tok) == 20


# ===========================================================================
# 4. Stage 0b Frozen Neural Oracle (--cpu-smoke) Tests
# ===========================================================================


def test_frozen_oracle_probe_cpu_smoke_api_and_cli(tmp_path: Path) -> None:
    res = run_cpu_smoke(seed=42, n_replicates=16)
    assert res["mode"] == "cpu_smoke"
    assert res["autograd_parity_max_err"] < 1e-4
    assert math.isclose(res["estimators"]["exact_loo"]["mse_ratio_vs_loo"], 1.0, rel_tol=1e-12)
    assert len(res["estimators"]) == 8
    for name, m in res["estimators"].items():
        for k, v in m.items():
            assert math.isfinite(v), f"Non-finite metric {name}.{k}={v}"
    assert math.isclose(res["telemetry"]["ews_v22_mean_outlier_fallback_rate"], 4.0 / 64.0, abs_tol=1e-9)
    assert res["telemetry"]["thm_e13_min_cos_vs_fresh"] >= math.sqrt(1.0 - 0.10**2) - 1e-6
    assert res["stage0b_decision"]["recommendation"] in ("TRIGGER_EXP_A4", "SKIP_EXP_A4_SAVE_BUDGET")

    # CLI execution writing JSON receipt
    out_json = tmp_path / "stage0b.json"
    proc = subprocess.run(
        [
            sys.executable,
            str(ABLATION_ROOT / "scripts" / "frozen_oracle_probe.py"),
            "--cpu-smoke",
            "--mc-replicates",
            "8",
            "--output",
            str(out_json),
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr
    assert out_json.is_file()
    loaded = json.loads(out_json.read_text(encoding="utf-8"))
    assert "stage0b_decision" in loaded


# ===========================================================================
# 5. Pre-Registered Statistical Protocol & Paper P6 Table Tests
# ===========================================================================


def test_bca_paired_bootstrap_and_did() -> None:
    rng = np.random.default_rng(123)
    n = 120
    ctrl = rng.normal(0.5, 0.2, size=n)
    treat = ctrl + 0.12 + rng.normal(0.0, 0.1, size=n)
    strata = np.array([i % 3 for i in range(n)])

    res = bca_paired_bootstrap(treat, ctrl, n_resamples=2000, seed=42, strata=strata)
    assert res.ci_low < res.estimate < res.ci_high
    assert res.ci_low > 0.0
    assert res.p_value < 0.01

    # Zero-variance degenerate diffs should never NaN
    deg = bca_paired_bootstrap([1.0, 1.0, 1.0, 1.0], [0.5, 0.5, 0.5, 0.5], n_resamples=500, seed=0)
    assert deg.estimate == 0.5
    assert deg.ci_low == 0.5 and deg.ci_high == 0.5

    # DiD: Binary null (delta ~ 0) vs Graded strong lift (delta ~ +0.15 of range)
    b_ctrl = rng.normal(0.5, 0.1, size=100)
    b_treat = b_ctrl + rng.normal(0.0, 0.05, size=100)
    g_ctrl = rng.normal(2.0, 0.5, size=100)
    g_treat = g_ctrl + 1.5 + rng.normal(0.0, 0.4, size=100)  # +0.15 of scale 10.0

    did = difference_in_differences(
        g_treat, g_ctrl, b_treat, b_ctrl, graded_scale=10.0, binary_scale=1.0, n_resamples=2000, seed=7
    )
    assert did.delta_did > 0.10
    assert did.ci_low > 0.05
    assert did.p_value < 0.01


def test_greens_theorem_circle_exact_area_and_winding() -> None:
    # Closed CCW circle of radius r = 0.25 -> exact enclosed area = +pi * r^2, winding W = +1.0
    r = 0.25
    n_pts = 400
    theta = np.linspace(0.0, 2.0 * math.pi, n_pts + 1)
    cx, cy = 0.55, 0.42
    j_ccw = cx + r * np.cos(theta)
    l_ccw = cy + r * np.sin(theta)

    res_ccw = greens_theorem_phase_metrics(j_ccw, l_ccw, n_permutations=1000, seed=42)
    expected_area = math.pi * (r**2)
    assert math.isclose(res_ccw.signed_loop_area, expected_area, rel_tol=5e-4)
    assert math.isclose(res_ccw.winding_number, 1.0, abs_tol=1e-9)
    assert res_ccw.perm_p_value < 0.01

    # Reversed CW circle -> exact signed area = -pi * r^2, winding W = -1.0
    res_cw = greens_theorem_phase_metrics(j_ccw[::-1], l_ccw[::-1], n_permutations=200, seed=42)
    assert math.isclose(res_cw.signed_loop_area, -expected_area, rel_tol=5e-4)
    assert math.isclose(res_cw.winding_number, -1.0, abs_tol=1e-9)

    # Straight monotone Pareto path -> area == 0, winding == 0, tortuosity == 1.0, perm_p == 1.0
    t = np.linspace(0.0, 1.0, 50)
    res_line = greens_theorem_phase_metrics(0.2 + 0.5 * t, 0.8 - 0.3 * t, n_permutations=500, seed=0)
    assert abs(res_line.signed_loop_area) < 1e-12
    assert abs(res_line.winding_number) < 1e-12
    assert math.isclose(res_line.tortuosity, 1.0, rel_tol=1e-12)
    assert res_line.perm_p_value == 1.0


def test_mcnemar_cmh_and_holm_bonferroni() -> None:
    # Exact two-sided binomial: W=10, L=0 -> 2 * (1/2)^10 = 1/512
    mc_10 = mcnemar_exact_test(10, 0)
    assert math.isclose(mc_10.p_value, 1.0 / 512.0, rel_tol=1e-12)
    assert mc_10.n_discordant == 10

    mc_tie = mcnemar_exact_test(7, 7)
    assert mc_tie.p_value == 1.0
    assert mc_tie.odds_ratio == 1.0

    # Large-n log-sum-exp path (> 1000 discordant pairs)
    mc_big = mcnemar_exact_test(600, 500)
    assert 0.0 < mc_big.p_value < 0.01

    # CMH stratified across 3 matched seeds
    cmh = cmh_stratified_test([(18, 6), (15, 5), (20, 7)])
    assert cmh.n_strata == 3
    assert cmh.total_wins_treat_only == 53
    assert cmh.total_wins_ctrl_only == 18
    assert cmh.p_value_cmh < 1e-4
    assert cmh.p_value_exact_pooled < 1e-4

    # Holm-Bonferroni textbook values: [0.005, 0.02, 0.04, 0.20] -> [0.02, 0.06, 0.08, 0.20]
    hb = holm_bonferroni([0.005, 0.02, 0.04, 0.20], alpha=0.05)
    assert np.allclose(hb.adjusted_p_values, [0.02, 0.06, 0.08, 0.20], atol=1e-12)
    assert hb.rejected == [True, False, False, False]

    # Step-down monotonicity enforcement on unsorted input
    hb2 = holm_bonferroni([0.012, 0.010, 0.011], alpha=0.05)
    # sorted: 0.010*3=0.030, 0.011*2=0.022 -> clamped to 0.030, 0.012*1=0.012 -> clamped to 0.030
    assert np.allclose(hb2.adjusted_p_values, [0.030, 0.030, 0.030], atol=1e-12)
    assert hb2.rejected == [True, True, True]


def test_stage_gates_and_p6_latex_generation(tmp_path: Path) -> None:
    # Quantitative Go/No-Go Stop Gates
    assert evaluate_stage_gate("stage0b", {"max_mse_ratio_vs_loo": 1.8, "max_sign_reversal_rate": 0.0})["advance"] is True
    assert evaluate_stage_gate("stage0b", {"max_mse_ratio_vs_loo": 1.1, "max_sign_reversal_rate": 0.01})["advance"] is False
    assert evaluate_stage_gate("a1", {"rel_reward_delta_heavytail": 0.04})["advance"] is True
    assert evaluate_stage_gate("a1", {"rel_reward_delta_heavytail": 0.005, "fast_rate_delta_pp": 0.2})["advance"] is False
    assert evaluate_stage_gate("a2", {"u_lp_delta": 0.01})["advance"] is True
    assert evaluate_stage_gate("a2", {"u_lp_delta": 0.001, "loop_area_ratio_naive_over_e9": 1.1, "loop_perm_p": 0.5})["advance"] is False
    assert evaluate_stage_gate("a3", {"kl_reduction_ratio": 2.1})["advance"] is True
    assert evaluate_stage_gate("a3", {"kl_reduction_ratio": 1.1, "weight_survival_lift_ratio": 1.0})["advance"] is False
    assert evaluate_stage_gate("a4", {"training_mse_ratio": 1.6})["advance"] is True
    assert evaluate_stage_gate("a4", {"training_mse_ratio": 1.02})["advance"] is False

    # End-to-end Paper P6 §7 JSON & LaTeX booktabs table generation
    rng = np.random.default_rng(7)
    theta = np.linspace(0.0, 2.0 * math.pi, 61)
    bundle = {
        "exp_a1": {
            "binary_loo": rng.normal(0.60, 0.05, 40).tolist(),
            "binary_std": rng.normal(0.60, 0.05, 40).tolist(),
            "graded_loo": rng.normal(3.20, 0.40, 40).tolist(),
            "graded_std": rng.normal(2.20, 0.40, 40).tolist(),
            "graded_scale": 10.0,
            "binary_scale": 1.0,
        },
        "exp_a2": {
            "u_lp_thm_e9": rng.normal(0.55, 0.04, 40).tolist(),
            "u_lp_naive_alp": rng.normal(0.50, 0.04, 40).tolist(),
            "trajectories": {
                "naive_loo_alp": {
                    "accuracy": (0.5 + 0.1 * np.cos(theta)).tolist(),
                    "length": (0.5 + 0.1 * np.sin(theta)).tolist(),
                },
                "thm_e9_lp": {
                    "accuracy": np.linspace(0.4, 0.6, 61).tolist(),
                    "length": np.linspace(0.6, 0.4, 61).tolist(),
                },
            },
        },
        "exp_a3": {
            "a3_3_reward": rng.normal(1.80, 0.15, 40).tolist(),
            "a3_2_reward": rng.normal(1.60, 0.15, 40).tolist(),
            "arms_summary": {
                "a3_1_bf16_rtn_both": {"forward_kl_vs_fp32": 0.085, "survival_fraction": 0.12, "curl_2form_proxy": 1.2e-2},
                "a3_3_fp32_adv_h10_sr_export": {"forward_kl_vs_fp32": 0.030, "survival_fraction": 0.94, "curl_2form_proxy": 1.1e-6},
            },
        },
        "stage0b": run_cpu_smoke(seed=42, n_replicates=4),
    }
    summary = generate_p6_section7_artifacts(bundle, tmp_path / "p6_out", n_resamples=500, seed=42)
    assert summary["holm_bonferroni"] is not None
    assert len(summary["holm_bonferroni"]["hypotheses"]) == 3
    for fname in ("tab_a1_contact.tex", "tab_a2_length.tex", "tab_a3_quant.tex", "tab_a4_gates.tex"):
        tex_path = tmp_path / "p6_out" / fname
        assert tex_path.is_file()
        tex = tex_path.read_text(encoding="utf-8")
        assert "\\toprule" in tex and "\\bottomrule" in tex
    assert (tmp_path / "p6_out" / "p6_section7_summary.json").is_file()


# ===========================================================================
# 6. Master Stage-Gated Shell Runner Tests
# ===========================================================================


def test_run_stage_gated_sh_syntax_and_dry_run(tmp_path: Path) -> None:
    script = ABLATION_ROOT / "scripts" / "run_stage_gated.sh"
    assert script.is_file()

    # 1. Exact bash syntax validation
    syntax = subprocess.run(["bash", "-n", str(script)], capture_output=True, text=True, check=False)
    assert syntax.returncode == 0, f"bash -n failed: {syntax.stderr}"

    # 2. Full shortest-first dry-run with auto-shutdown armed (safe in dry-run)
    res_dir = tmp_path / "dry_run_results"
    dry = subprocess.run(
        [
            "bash",
            str(script),
            "--stage",
            "all",
            "--dry-run",
            "--auto-shutdown",
            "--results-dir",
            str(res_dir),
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert dry.returncode == 0, f"run_stage_gated.sh --dry-run failed:\nSTDOUT:\n{dry.stdout}\nSTDERR:\n{dry.stderr}"
    out = dry.stdout
    assert "PREFLIGHT_PASS" in out

    # Confirm shortest-first execution ordering in dry-run schedule
    pos_0a = out.index("STAGE 0a")
    pos_0b = out.index("STAGE 0b")
    pos_a1 = out.index("exp_a1_binary_vs_graded")
    pos_a2 = out.index("exp_a2_alp_vs_thm_e9")
    pos_a3 = out.index("exp_a3_bf16_vs_keyed_sr")
    pos_a4 = out.index("exp_a4_outlier_shrinkage")
    assert pos_0a < pos_0b < pos_a1 < pos_a2 < pos_a3 < pos_a4

    # Verify receipts created by preflight and EXIT trap
    assert (res_dir / "preflight_receipt.json").is_file()
    teardown = json.loads((res_dir / "teardown_receipt.json").read_text(encoding="utf-8"))
    assert teardown["exit_code"] == 0
    assert teardown["dry_run"] == 1
    assert teardown["auto_shutdown_armed"] == 1
