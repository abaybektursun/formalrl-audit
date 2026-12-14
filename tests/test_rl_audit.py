"""Comprehensive verification test suite for the `rl-audit` package and pure-math sanitizer."""

from __future__ import annotations

from fractions import Fraction
import json
import math
from pathlib import Path
import subprocess
import sys
import time

import pytest

from rl_audit.ast_loo_gate import audit_file, audit_source
from rl_audit.cli import main as cli_main
import rl_audit.curl_probe as curl_probe_mod
from rl_audit.curl_probe import (
    LEVEL_0_EXACT,
    LEVEL_1_CONFORMALLY_EXACT,
    LEVEL_2_FROBENIUS_NON_INTEGRABLE,
    PRESETS,
    SimplexOneForm,
    audit_all_presets,
    make_grpo_std,
    preset_bf16_rtn_loo,
    preset_keyed_sr_loo,
    probe_estimator,
)
from rl_audit.fixes import (
    exact_sr_bf16_expectation,
    exclusive_loo_advantages,
    keyed_sr_fp32_to_bf16,
    keyed_sr_u16_bits,
    splitmix1_noise_16,
    thm_e13_budget_gate,
    thm_e9_length_advantages,
)
from rl_audit.quant_voronoi import (
    audit_bf16_rtn_graded_loo,
    audit_e2m1_bf16_midpoints,
    audit_fair_cast_binade_edge,
    fp32_round,
    rn_bf16,
    rn_bf16_exact,
    rn_bf16_via_fp32,
    run_quant_voronoi_audit,
    verify_tp_sharding_invariance,
)
from rl_audit.recipe_contracts import _simple_yaml_load, validate_recipe

REPO_ROOT = Path(__file__).resolve().parent.parent
SANITIZER_PATH = REPO_ROOT / "tools" / "pure_math_sanitizer.py"


# ===========================================================================
# 1. Certified Zero-Overhead Fixes (`rl_audit/fixes.py`)
# ===========================================================================


class TestFixes:
    def test_exclusive_loo_exact_zero_sum_and_values(self) -> None:
        rewards = [Fraction(0), Fraction(1), Fraction(3), Fraction(7)]
        adv = exclusive_loo_advantages(rewards)
        assert sum(adv) == Fraction(0)
        assert adv == [
            Fraction(0) - Fraction(11, 3),
            Fraction(1) - Fraction(10, 3),
            Fraction(3) - Fraction(8, 3),
            Fraction(7) - Fraction(4, 3),
        ]
        assert exclusive_loo_advantages([]) == []
        assert exclusive_loo_advantages([5.0]) == [0.0]

    def test_exclusive_loo_no_catastrophic_self_leakage(self) -> None:
        # In float64, `(total - r) / (n - 1)` leaks r_1 when r_0 = 1e16 and r_1 varies by 1.0
        # because (1e16 + 1.0) == 1e16 in IEEE-754 binary64!
        # Exclusive prefix/suffix baseline b_1 = (pref[1] + suff[1]) / 2 MUST be bitwise identical
        # regardless of r_1!
        r_a = [1e16, 1.0, 2.0]
        r_b = [1e16, 5.0, 2.0]
        adv_a = exclusive_loo_advantages(r_a)
        adv_b = exclusive_loo_advantages(r_b)
        b1_a = r_a[1] - adv_a[1]
        b1_b = r_b[1] - adv_b[1]
        assert b1_a == b1_b

    def test_thm_e9_length_advantages_exact_and_edge_cases(self) -> None:
        r = [Fraction(0), Fraction(1), Fraction(3)]
        l = [Fraction(1), Fraction(4), Fraction(2)]
        adv = thm_e9_length_advantages(r, l, beta=Fraction(1, 10), l0=Fraction(0), l1=Fraction(1))
        assert len(adv) == 3
        assert all(isinstance(x, Fraction) for x in adv)
        # Reduces identically to LOO when beta == 0
        assert thm_e9_length_advantages(r, l, beta=Fraction(0)) == exclusive_loo_advantages(r)
        # G = 1 returns [0.0]
        assert thm_e9_length_advantages([1.0], [3.0], beta=0.2) == [0.0]
        with pytest.raises(ValueError):
            thm_e9_length_advantages([0.0, 1.0], [1.0], beta=0.1)

    def test_keyed_sr_exhaustive_exact_unbiasedness_and_tp_invariance(self) -> None:
        # Check exact expectation over all 65,536 16-bit noise values for several FP32 inputs
        for raw in (1.0 / 3.0, -7.0 / 3.0, 387.0 / 256.0, 0.49, -0.0012345, 13.7):
            x32 = fp32_round(raw)
            assert exact_sr_bf16_expectation(x32) == Fraction(x32)

        # Direct brute-force average over all 65,536 noise states on 1/3
        import struct

        x32 = fp32_round(1.0 / 3.0)
        bits = struct.unpack(">I", struct.pack(">f", x32))[0]
        acc = Fraction(0)
        for r16 in range(65536):
            out_b = (bits + r16) & 0xFFFF0000
            acc += Fraction(struct.unpack(">f", struct.pack(">I", out_b))[0])
        assert acc / 65536 == Fraction(x32)

        # Bitwise determinism & genuine 2D matrix TP sharding invariance (TP=1,2,4,8 col & row + compaction)
        val = 1.0 / 3.0
        assert keyed_sr_fp32_to_bf16(val, (99, 42, 3, 17, 1)) == keyed_sr_fp32_to_bf16(val, (99, 42, 3, 17, 1))
        assert 0 <= splitmix1_noise_16((7, 1, 2, 3, 4)) < 65536

        tp_audit = verify_tp_sharding_invariance(n_rows=16, n_cols=32, tp_degrees=(1, 2, 4, 8), seed=99, depth=3, stream=1)
        assert tp_audit.tp_degrees == [1, 2, 4, 8]
        assert tp_audit.keyed_col_shard_mismatches == 0
        assert tp_audit.keyed_row_shard_mismatches == 0
        assert tp_audit.keyed_row_compaction_mismatches == 0
        assert tp_audit.keyed_total_mismatches == 0
        # Naive shard-local PRNG counter (using local_col / local_row without persistent coordinates) MUST diverge!
        assert tp_audit.naive_col_shard_mismatches > 0
        assert tp_audit.naive_row_shard_mismatches > 0
        assert tp_audit.naive_row_compaction_mismatches > 0
        assert tp_audit.naive_total_mismatches > 0

        # Non-finite and -0.0 handling
        assert math.isinf(keyed_sr_fp32_to_bf16(float("inf"), (1, 0, 0, 0, 0)))
        assert math.isnan(keyed_sr_fp32_to_bf16(float("nan"), (1, 0, 0, 0, 0)))
        neg_zero = keyed_sr_fp32_to_bf16(-0.0, (1, 0, 0, 0, 0))
        assert neg_zero == 0.0 and math.copysign(1.0, neg_zero) == -1.0

        # Out-of-range key raises ValueError
        with pytest.raises(ValueError):
            keyed_sr_fp32_to_bf16(1.0, (0, 0, 0, 0, 8))  # stream must be < 8

    def test_thm_e13_budget_gate_ascent_guarantee(self) -> None:
        fresh = [1.0, -0.5, 0.25, -0.75]
        # Catastrophic -20x reversal perturbation
        bad_delta = [-20.0 * x for x in fresh]
        gated, info = thm_e13_budget_gate(fresh, bad_delta, rho=0.1, return_info=True)
        g_norm = math.sqrt(sum(x * x for x in fresh))
        diff_norm = math.sqrt(sum((u - a) ** 2 for u, a in zip(gated, fresh)))
        assert diff_norm <= 0.1 * g_norm + 1e-12
        assert info["clipped"] is True
        assert info["cos_vs_fresh"] >= math.sqrt(1.0 - 0.1**2) - 1e-12
        assert sum(u * a for u, a in zip(gated, fresh)) > 0.0

        # Small perturbation passes through unclipped
        small_delta = [0.01 * x for x in fresh]
        gated2, info2 = thm_e13_budget_gate(fresh, small_delta, rho=0.1, return_info=True)
        assert info2["clipped"] is False
        assert gated2 == [a + d for a, d in zip(fresh, small_delta)]

        # rho <= 0 returns bit-identical fresh
        assert thm_e13_budget_gate(fresh, bad_delta, rho=0.0) == fresh


# ===========================================================================
# 2. Quantization Voronoi & BF16-RTN Curl Engine (`rl_audit/quant_voronoi.py`)
# ===========================================================================


class TestQuantVoronoi:
    def test_rn_bf16_exact_tie_to_even(self) -> None:
        assert rn_bf16_exact(Fraction(0)) == Fraction(0)
        assert rn_bf16_exact(Fraction(387, 256)) == Fraction(388, 256)
        assert rn_bf16_exact(Fraction(385, 256)) == Fraction(384, 256)
        assert rn_bf16_exact(Fraction(-387, 256)) == Fraction(-388, 256)
        assert rn_bf16(Fraction(387, 256) - Fraction(1, 1 << 24)) == Fraction(386, 256)

    def test_e2m1_42_ties_and_fp32_double_rounding(self) -> None:
        audit = audit_e2m1_bf16_midpoints()
        assert audit.total_significands == 128
        assert audit.power_of_two_code_errors == 0
        assert audit.inexact_three_type_count == 85
        assert audit.midpoint_tie_count == 42
        assert audit.max_rel_error == "1/261"
        assert audit.max_rel_error_k == 174
        assert audit.six_bit_scale_violations == 0
        # Exact Fraction witness flips at -2^-24
        assert audit.exact_witness_flipped is True
        # Real IEEE float32 double-rounds 387/256 - 2^-24 back to 387/256 (NO flip!)
        assert audit.fp32_double_round_w_minus_2m24_flipped is False
        assert rn_bf16_via_fp32(387 / 256 - 2.0**-24) == rn_bf16_via_fp32(387 / 256)
        # Real IEEE float32 flips at -2^-23 and -(2^-24 + 2^-40)
        assert audit.fp32_w_minus_2m23_flipped is True
        assert audit.fp32_w_minus_2m24_plus_2m40_flipped is True
        assert audit.fp32_all_42_ties_flip_at_minus_2m23 == 42

    def test_fair_cast_k128_binade_lower_edge(self) -> None:
        fc = audit_fair_cast_binade_edge()
        assert fc.on_grid_strict_2m9_violations == 0
        assert fc.binade_edge_k == 128
        assert fc.binade_edge_ulp == "1/128"
        assert fc.binade_edge_half_ulp == "1/256"
        assert fc.binade_edge_lower_half_width == "1/512"
        assert fc.binade_edge_half_ulp_fails_downward is True

    def test_w4_1_bf16_rtn_curl_frobenius_vs_thm_h10_sr(self) -> None:
        bf = audit_bf16_rtn_graded_loo()
        assert bf.binary_exact_holds is True
        assert bf.binary_curl_exact == "0"
        assert bf.fin3_simplex_curl_exact == "1/256"
        assert bf.fin3_softmax3_pullback_curl_exact == "1/6912"
        assert bf.fin4_frobenius_exact == "503637/16777216"
        assert bf.bf16_rtn_is_level2 is True
        assert bf.sr_exact_expectation_max_bias == "0"
        assert bf.sr_curl_reduction_factor > 60_000.0
        assert bf.sr_keyed_tp_compaction_mismatches == 0
        assert bf.sr_naive_local_tp_mismatches > 0
        assert bf.sr_tp_degrees_tested == [1, 2, 4, 8]
        assert bf.sr_restores_zero_curl is True

        rep_block = run_quant_voronoi_audit("bf16_rtn", "graded")
        assert rep_block.blocking is True
        rep_bin = run_quant_voronoi_audit("bf16_rtn", "binary")
        assert rep_bin.blocking is False
        rep_sr = run_quant_voronoi_audit("bf16_sr_keyed_h10", "graded")
        assert rep_sr.blocking is False


# ===========================================================================
# 3. Cohomological 1-Form Probe (`rl_audit/curl_probe.py`)
# ===========================================================================


class TestCurlProbe:
    def test_all_seven_presets_classifications_and_exact_witnesses(self) -> None:
        reports = {r.name: r for r in audit_all_presets("graded")}
        assert set(reports) == set(PRESETS)

        # 1. grpo_std: Binary exact (W4_2b), Graded Level-2 Contact Form (W4_2a: w^dw == -2), Jackpot -137.90
        g = reports["grpo_std"]
        assert g.classification == LEVEL_2_FROBENIUS_NON_INTEGRABLE
        assert g.binary_exact is True
        assert math.isclose(g.simplex3_curl_g2, 2.0, abs_tol=1e-12)
        assert math.isclose(g.frobenius_g2, -2.0, abs_tol=1e-12)
        assert math.isclose(g.jackpot_ascent_ratio, -137.8981185, rel_tol=1e-5)
        assert g.jackpot_reverses_ascent is True
        assert g.blocking is True

        # 2. dr_grpo & loo: Level-0 Exact everywhere
        for name, expected_jackpot in (("dr_grpo", 0.75), ("loo", 1.0)):
            r = reports[name]
            assert r.classification == LEVEL_0_EXACT
            assert r.multi_prompt_classification == LEVEL_0_EXACT
            assert r.binary_exact is True
            assert abs(r.simplex3_curl_g2) < 1e-12
            assert abs(r.frobenius_g2) < 1e-12
            assert abs(r.closed_loop_work_g4) < 1e-12
            assert math.isclose(r.jackpot_ascent_ratio, expected_jackpot, abs_tol=1e-12)
            assert r.blocking is False

        # 3. alp_naive: Single-prompt Level-1 (dω != 0, ω∧dω == 0), Multi-prompt B=2 Level-2 (ω∧dω != 0)
        a = reports["alp_naive"]
        assert a.classification == LEVEL_1_CONFORMALLY_EXACT
        assert a.multi_prompt_classification == LEVEL_2_FROBENIUS_NON_INTEGRABLE
        assert abs(a.simplex3_curl_g2) > 1e-3
        assert abs(a.closed_loop_work_g2) > 1e-3
        assert abs(a.frobenius_g2) < 1e-12
        assert abs(a.frobenius_g4) < 1e-12
        assert abs(a.multi_prompt_frobenius) > 1e-3
        assert a.blocking is True

        # 4. thm_e9_lp: Level-0 Exact on single-prompt AND multi-prompt B=2
        e9 = reports["thm_e9_lp"]
        assert e9.classification == LEVEL_0_EXACT
        assert e9.multi_prompt_classification == LEVEL_0_EXACT
        assert abs(e9.simplex3_curl_g2) < 1e-12
        assert abs(e9.multi_prompt_frobenius) < 1e-12
        assert e9.blocking is False

        # 5. bf16_rtn_loo: Binary exact (W4_1a), Graded Level-2 (W4_1b +1/256, W4_1c +503637/16777216)
        bf = reports["bf16_rtn_loo"]
        assert bf.classification == LEVEL_2_FROBENIUS_NON_INTEGRABLE
        assert bf.binary_exact is True
        assert math.isclose(bf.simplex3_curl_g4, 1.0 / 256.0, abs_tol=1e-12)
        assert math.isclose(bf.softmax3_pullback_curl_g4, 1.0 / 6912.0, abs_tol=1e-12)
        assert math.isclose(bf.frobenius_g4, 503637.0 / 16777216.0, abs_tol=1e-12)
        assert bf.blocking is True

        # 6. keyed_sr_loo: Level-0 Exact (W4_1d) via genuine 65,536-dither bit-rounding expectation
        assert not hasattr(preset_keyed_sr_loo, "_expected_advantage_fn")
        assert "Fraction" not in vars(curl_probe_mod)
        sr = reports["keyed_sr_loo"]
        assert sr.classification == LEVEL_0_EXACT
        assert sr.multi_prompt_classification == LEVEL_0_EXACT
        assert sr.binary_exact is True
        assert abs(sr.simplex3_curl_g2) < 1e-12
        # Honest FP32 input rounding floor (~5.96e-8 / ~8.67e-8) rather than bypassed FP64 0.0:
        assert 1e-9 < abs(sr.simplex3_curl_g4) < 1e-6
        assert abs(sr.frobenius_g4) < 1e-6
        assert sr.blocking is False

    def test_keyed_sr_65536_dither_expectation_exact_zero_on_fp32_subgrid(self) -> None:
        # On FP32-exact graded rewards R = (0, 171/256, 341/128) at G=3, BF16-RTN has curl 3/128,
        # while the exact 65,536-dither bit-rounded average restores literally 0.0 curl!
        r_sub = (0.0, 171.0 / 256.0, 341.0 / 128.0)
        p_unif = (1.0 / 3.0, 1.0 / 3.0, 1.0 / 3.0)
        f_rtn = SimplexOneForm.from_estimator(preset_bf16_rtn_loo, r_sub, None, group_size=3, pass_lengths=False)
        assert math.isclose(f_rtn.domega_matrix(p_unif)[0][1], 3.0 / 128.0, abs_tol=1e-12)

        sr_exp_fn = curl_probe_mod._make_keyed_sr_loo_expectation_fn()
        f_sr = SimplexOneForm.from_estimator(sr_exp_fn, r_sub, None, group_size=3, pass_lengths=False)
        assert abs(f_sr.domega_matrix(p_unif)[0][1]) < 1e-15

    def test_universal_regularized_grpo_eps_half_matches_lean(self) -> None:
        # Lean W4_2a_UniversalRegularizedGRPOContactTheorem explicit witness:
        # R = (0, 1, 3, 7), G = 2, eps = 1/2 => ω_ε ∧ dω_ε == -143/210
        fn = make_grpo_std(eps=0.5)
        rep = probe_estimator(fn)
        assert rep.classification == LEVEL_2_FROBENIUS_NON_INTEGRABLE
        assert math.isclose(rep.frobenius_g2, -143.0 / 210.0, abs_tol=1e-12)

    def test_binary_regime_allows_grpo_and_bf16_loo(self) -> None:
        assert probe_estimator("grpo_std", reward_regime="binary").blocking is False
        assert probe_estimator("bf16_rtn_loo", reward_regime="binary").blocking is False
        assert probe_estimator("alp_naive", reward_regime="binary").blocking is True

    def test_custom_user_callable(self) -> None:
        def my_custom_loo(rewards: list[float]) -> list[float]:
            n = len(rewards)
            m = sum(rewards) / n
            return [2.0 * (r - m) for r in rewards]

        rep = probe_estimator(my_custom_loo)
        assert rep.classification == LEVEL_0_EXACT
        assert rep.blocking is False


# ===========================================================================
# 4. Pure-Stdlib AST Static Analyzer (`rl_audit/ast_loo_gate.py`)
# ===========================================================================


class TestAstLooGate:
    def test_catches_all_five_bug_classes(self) -> None:
        # (a) RL-AST-001: self-inclusive group std division without normalize_std=False
        src_std = """
import math
def compute_grpo_adv(rewards, eps=1e-6):
    mu = sum(rewards) / len(rewards)
    var = sum((r - mu) ** 2 for r in rewards) / len(rewards)
    std = math.sqrt(var)
    return [(r - mu) / (std + eps) for r in rewards]
"""
        rep = audit_source(src_std)
        assert rep.blocking is True
        assert any(f.rule_id == "RL-AST-001" for f in rep.findings)

        # (b) RL-AST-002: (total - self) catastrophic cancellation
        src_tot = """
def compute_loo_bad(rewards):
    n = len(rewards)
    total = sum(rewards)
    return [r - (total - r) / (n - 1) for r in rewards]
"""
        rep2 = audit_source(src_tot)
        assert any(f.rule_id == "RL-AST-002" for f in rep2.findings)

        # (c) RL-AST-003: round(..., k) applied to advantages
        src_round = """
def compute_rounded_adv(rewards):
    mu = sum(rewards) / len(rewards)
    advs = [round(r - mu, 2) for r in rewards]
    return advs
"""
        rep3 = audit_source(src_round)
        assert rep3.blocking is True
        assert any(f.rule_id == "RL-AST-003" for f in rep3.findings)

        # (d) RL-AST-004: uncompensated pt * (lt - mix) JSD/RKL subtraction
        src_jsd = """
def jsd_forward(pt, ps, lt, ls, mix):
    t_term = pt * (lt - mix)
    s_term = ps * (ls - mix)
    return 0.5 * (t_term + s_term)
"""
        rep4 = audit_source(src_jsd)
        assert rep4.blocking is True
        assert any(f.rule_id == "RL-AST-004" for f in rep4.findings)

        # (e) RL-AST-005: Triton missing tl.where mask guards / 0.0 * (-inf) NaN traps
        src_triton = """
@triton.jit
def buggy_kernel(x_ptr, mask):
    x = tl.load(x_ptr)
    m = tl.max(x, axis=0)
    z = tl.sum(tl.exp(x - m), axis=0)
    M_J = L_J * G_J
    bad = 0.0 * float('-inf')
    return z + M_J + bad
"""
        rep5 = audit_source(src_triton)
        assert rep5.blocking is True
        assert sum(1 for f in rep5.findings if f.rule_id == "RL-AST-005") >= 3

    def test_zero_false_positives_on_certified_code(self, tmp_path: Path) -> None:
        clean_src = """
import math

def compute_loo_advantages(rewards, eps=1e-6, *, normalize_std: bool = False):
    n = len(rewards)
    if n <= 1:
        return [0.0] * n
    pref = [0.0] * n
    for i in range(1, n):
        pref[i] = pref[i - 1] + float(rewards[i - 1])
    suff = [0.0] * n
    for i in range(n - 2, -1, -1):
        suff[i] = suff[i + 1] + float(rewards[i + 1])
    denom = float(n - 1)
    advs = [float(rewards[i]) - (pref[i] + suff[i]) / denom for i in range(n)]
    if not normalize_std:
        return advs
    std = math.sqrt(sum(a * a for a in advs) / n)
    return [a / (std + eps) for a in advs]

@triton.jit
def clean_jsd_and_ssd(x, mask, lt, mix, pt, pm, tri_J, L_J, G_J):
    xm = tl.where(mask, x, float('-inf'))
    m = tl.max(xm, axis=0)
    z = tl.sum(tl.where(mask, tl.exp(x - m), 0.0), axis=0)
    M_J = tl.where(tri_J, L_J * G_J, 0.0)
    t_term = tl.where(mask, _triton_phi_bregman(lt, mix, pt, pm), 0.0)
    return z + M_J + t_term
"""
        p = tmp_path / "clean_rlvr.py"
        p.write_text(clean_src, encoding="utf-8")
        rep = audit_file(p)
        assert rep.findings == []
        assert rep.blocking is False

        # Targeted ::func_name audit works cleanly
        rep_fn = audit_file(f"{p}::compute_loo_advantages")
        assert rep_fn.functions_scanned == 1
        assert rep_fn.findings == []

        # Our own fixes.py must have 0 findings!
        fixes_rep = audit_file(REPO_ROOT / "rl_audit" / "fixes.py")
        assert fixes_rep.findings == []


# ===========================================================================
# 5. Deterministic Recipe Stability Contracts (`rl_audit/recipe_contracts.py`)
# ===========================================================================


class TestRecipeContracts:
    def test_clean_certified_recipe_passes(self) -> None:
        good = {
            "reward_regime": "graded",
            "normalize_std": False,
            "dtype": "bf16_sr_keyed_h10",
            "advantage_dtype": "fp32",
            "sr_mode": "keyed_h10",
            "lr": 1e-4,
            "stale_replay": True,
            "budget_gate": True,
            "length_penalty_mode": "thm_e9_lp",
            "length_penalty_beta": 0.1,
            "looped_core_unfrozen": False,
            "self_inclusive_tree_mean": False,
            "optimizer": "muon",
            "target_arch": "SM120",
            "smem_bytes_required": 65536,
        }
        rep = validate_recipe(good)
        assert rep.blocking is False
        assert rep.violations == []
        assert rep.laws_checked == 12

    def test_binary_grpo_allowed_with_note(self) -> None:
        rep = validate_recipe({"reward_regime": "binary", "normalize_std": True, "dtype": "fp32"})
        assert rep.blocking is False
        assert any("W4_2b" in n for n in rep.notes)
        note_text = " ".join(rep.notes)
        assert "length-free" in note_text.lower()
        assert "const_len" in note_text
        assert "B = 1" in note_text
        assert "miracle" not in note_text.lower()

    def test_naive_is_recipe_contract_scoping_wording(self) -> None:
        rep = validate_recipe({"stale_replay": True, "is_correction": "naive_is"})
        assert rep.blocking is True
        law03 = next(v for v in rep.violations if v.law_id == "RL-LAW-03")
        combined = f"{law03.theorem_ref} {law03.message}"
        assert "ExGRPO App. D Thm 1 Refutation" not in combined
        assert "refuting ExGRPO App. D Thm 1" not in combined
        assert "R_i / p_i" in combined
        assert "App. D.2 Remark" in combined
        assert "not refuting App. D.2 Thm 1" in combined
        assert "W(o*)" in combined

    @pytest.mark.parametrize(
        ("cfg", "expected_law"),
        [
            ({"reward_regime": "graded", "normalize_std": True}, "RL-LAW-01"),
            ({"dtype": "bf16_rtn", "lr": 1e-4, "reward_regime": "binary"}, "RL-LAW-02"),
            ({"advantage_dtype": "bf16_rtn", "reward_regime": "graded"}, "RL-LAW-02B"),
            ({"stale_replay": True, "budget_gate": False, "is_correction": False}, "RL-LAW-03"),
            ({"stale_replay": True, "is_correction": "naive_is"}, "RL-LAW-03"),
            ({"ar3po_option2": True, "reward_regime": "graded"}, "RL-LAW-03B"),
            ({"length_penalty_mode": "alp_naive", "length_penalty_beta": 0.1}, "RL-LAW-04"),
            ({"looped_core_unfrozen": True, "duhamel_gamma": 4.26, "delta_w_norm": 0.03}, "RL-LAW-05"),
            ({"bi_orthogonal_svd_soup": True, "delta_norm_ratio": 0.12, "rho_crit": 0.5}, "RL-LAW-06"),
            ({"self_inclusive_tree_mean": True}, "RL-LAW-07"),
            ({"clip_cov_enabled": True, "budget_gate": False}, "RL-LAW-08"),
            ({"quant_format": "fp4_e2m1", "scale_dtype": "bf16", "lora_merge": True}, "RL-LAW-09"),
            ({"schedule_compiled_for_arch": "SM90", "target_arch": "SM120"}, "RL-LAW-10"),
            ({"sr_mode": "positional", "tp_size": 8}, "RL-LAW-11"),
            ({"optimizer": "muon", "normalize_std": True, "reward_regime": "graded"}, "RL-LAW-12"),
        ],
    )
    def test_each_stability_law_triggers_deterministically(self, cfg: dict, expected_law: str) -> None:
        rep = validate_recipe(cfg)
        assert rep.blocking is True
        assert any(v.law_id == expected_law for v in rep.violations)

    def test_yaml_and_json_file_loading_and_stdlib_fallback(self, tmp_path: Path) -> None:
        yaml_text = """
# Nested RLVR config
training:
  reward_regime: graded
  normalize_std: true
  lr: 1.0e-5
precision:
  dtype: bf16_rtn
"""
        parsed_fallback = _simple_yaml_load(yaml_text)
        assert parsed_fallback["training"]["normalize_std"] is True
        assert parsed_fallback["precision"]["dtype"] == "bf16_rtn"

        yp = tmp_path / "bad_recipe.yaml"
        yp.write_text(yaml_text, encoding="utf-8")
        rep_y = validate_recipe(yp)
        assert rep_y.blocking is True
        ids = {v.law_id for v in rep_y.violations}
        assert {"RL-LAW-01", "RL-LAW-02", "RL-LAW-02B"} <= ids

        jp = tmp_path / "good_recipe.json"
        jp.write_text(json.dumps({"reward_regime": "graded", "normalize_std": False, "dtype": "fp32"}), encoding="utf-8")
        assert validate_recipe(jp).blocking is False


# ===========================================================================
# 6. Fail-Closed Pure-Math Sanitizer (`tools/pure_math_sanitizer.py`)
# ===========================================================================


class TestPureMathSanitizer:
    def test_sanitizer_strips_domain_tokens_and_passes_fail_closed(self, tmp_path: Path) -> None:
        dirty = tmp_path / "dirty_rlvr.lean"
        clean = tmp_path / "clean_math.lean"
        dirty.write_text(
            """-- Formalization of GRPO (arXiv:2402.03300) and ALP (2506.05256) by DeepSeek / Kool
-- Ref: THM-E9, KILL-H9-3, HaloUnified BF16 policy gradient reward advantage rollout
theorem softmax3_curl : True := by
  trivial
""",
            encoding="utf-8",
        )

        # --check-only on dirty file MUST fail closed (exit 1)
        res_fail = subprocess.run(
            [sys.executable, str(SANITIZER_PATH), "--input", str(dirty), "--check-only"],
            capture_output=True,
            text=True,
            check=False,
        )
        assert res_fail.returncode == 1
        assert "LEAK" in res_fail.stdout

        # Sanitize dirty -> clean MUST pass zero-leak audit (exit 0)
        res_ok = subprocess.run(
            [sys.executable, str(SANITIZER_PATH), "--input", str(dirty), "--output", str(clean)],
            capture_output=True,
            text=True,
            check=False,
        )
        assert res_ok.returncode == 0, res_ok.stdout + res_ok.stderr
        assert "ZERO-LEAK AUDIT PASS" in res_ok.stdout
        out_text = clean.read_text(encoding="utf-8")
        assert "GRPO" not in out_text
        assert "2402.03300" not in out_text
        assert "DeepSeek" not in out_text
        assert "expSimplex3_curl" in out_text

        # --check-hygiene MUST reject `sorry`
        sorry_file = tmp_path / "with_sorry.lean"
        sorry_file.write_text("theorem t : True := by sorry\n", encoding="utf-8")
        res_hyg = subprocess.run(
            [sys.executable, str(SANITIZER_PATH), "--input", str(sorry_file), "--check-only", "--check-hygiene"],
            capture_output=True,
            text=True,
            check=False,
        )
        assert res_hyg.returncode == 1
        assert "HYGIENE" in res_hyg.stdout


# ===========================================================================
# 7. CLI Subcommands (`rl_audit/cli.py`)
# ===========================================================================


class TestCli:
    def test_cli_presets_fast_and_json(self, capsys: pytest.CaptureFixture[str]) -> None:
        t0 = time.perf_counter()
        rc = cli_main(["presets", "--json"])
        elapsed = time.perf_counter() - t0
        assert rc == 0
        assert elapsed < 2.0
        data = json.loads(capsys.readouterr().out)
        assert len(data["presets"]) == 7

    def test_cli_check_presets_and_files(self, tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
        assert cli_main(["check", "loo"]) == 0
        capsys.readouterr()

        assert cli_main(["check", "grpo_std", "--dtype", "bf16_rtn", "--json"]) == 1
        out = json.loads(capsys.readouterr().out)
        assert out["blocking_gates"] == 2
        assert out["gates"]["curl_probe"]["classification"] == LEVEL_2_FROBENIUS_NON_INTEGRABLE
        assert out["gates"]["quant_voronoi"]["blocking"] is True

        # Python file::func + accompanying YAML config
        algo = tmp_path / "algo.py"
        algo.write_text(
            """import math
def bad_grpo(rewards):
    mu = sum(rewards) / len(rewards)
    sd = math.sqrt(sum((r - mu) ** 2 for r in rewards) / len(rewards))
    return [0.0] * len(rewards) if sd == 0 else [(r - mu) / sd for r in rewards]
""",
            encoding="utf-8",
        )
        cfg = tmp_path / "cfg.yaml"
        cfg.write_text("reward_regime: graded\nnormalize_std: true\n", encoding="utf-8")

        rc = cli_main(["check", f"{algo}::bad_grpo", "--dtype", "bf16_rtn", "--config", str(cfg), "--json"])
        assert rc == 1
        payload = json.loads(capsys.readouterr().out)
        assert payload["blocking_gates"] == 4

    def test_cli_repro_and_registry(self, tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
        # Test repro with explicit mock script
        mock_repro = tmp_path / "run_all.py"
        mock_repro.write_text("print('REPRO_OK')\n", encoding="utf-8")
        assert cli_main(["repro", "--path", str(mock_repro)]) == 0

        # Test registry against live repo registry/index.json if present, or synthetic index
        live_idx = REPO_ROOT / "registry" / "index.json"
        if live_idx.is_file():
            assert cli_main(["registry", "--path", str(live_idx), "--json"]) == 0
            data = json.loads(capsys.readouterr().out)
            assert data["count"] == 36
        else:
            synth = tmp_path / "index.json"
            synth.write_text(
                json.dumps(
                    {
                        "detailed_cards_count": 1,
                        "queued_count": 0,
                        "counts_by_badge": {"CERTIFIED_LEAN": 1},
                        "counts_by_audit_status": {"PROVEN_LEAN": 1},
                        "entries": [
                            {
                                "rank": 1,
                                "slug": "rloo_2402_14740",
                                "title": "Back to Basics: RLOO",
                                "year": 2024,
                                "audit_status": "PROVEN_LEAN",
                                "badge": "CERTIFIED_LEAN",
                                "card_path": "registry/cards/rloo.json",
                            }
                        ],
                    }
                ),
                encoding="utf-8",
            )
            assert cli_main(["registry", "--path", str(synth)]) == 0

    def test_python_dash_m_rl_audit_help_and_version(self) -> None:
        import os

        env = {**os.environ, "COLUMNS": "120"}
        res_help = subprocess.run(
            [sys.executable, "-m", "rl_audit", "--help"],
            cwd=str(REPO_ROOT),
            env=env,
            capture_output=True,
            text=True,
            check=False,
        )
        assert res_help.returncode == 0, res_help.stderr
        assert "rl-audit" in res_help.stdout
        assert "FormalRL-Audit-36" in res_help.stdout
        assert "FormalRL-Audit-35" not in res_help.stdout

        res_ver = subprocess.run(
            [sys.executable, "-m", "rl_audit", "--version"],
            cwd=str(REPO_ROOT),
            env=env,
            capture_output=True,
            text=True,
            check=False,
        )
        assert res_ver.returncode == 0, res_ver.stderr
        assert "1.0.0" in res_ver.stdout
