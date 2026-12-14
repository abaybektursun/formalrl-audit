"""Comprehensive verification test suite for `rl_audit.torch_probe` (PyTorch autograd probe)."""

from __future__ import annotations

from collections import defaultdict
import math
import time

import pytest

torch = pytest.importorskip("torch")
F = torch.nn.functional

import rl_audit
from rl_audit.curl_probe import (
    LEVEL_0_EXACT,
    LEVEL_1_CONFORMALLY_EXACT,
    LEVEL_2_FROBENIUS_NON_INTEGRABLE,
)
from rl_audit.fixes import keyed_sr_u16_bits
from rl_audit.torch_probe import (
    RLAuditAssertionError,
    TorchLossProbeReport,
    TorchPreferenceProbeReport,
    TorchProbeReport,
    adapt_openrlhf_advantage,
    adapt_tinker_advantages,
    adapt_trl_grpo_rewards,
    adapt_verl_advantage,
    assert_exact_gradient,
    exclusive_loo_torch,
    keyed_sr_fp32_to_bf16_torch,
    keyed_sr_loo_torch,
    probe_torch_advantage,
    probe_torch_loss,
    probe_torch_preference_loss,
    thm_e9_length_advantages_torch,
)


# ---------------------------------------------------------------------------
# Reference PyTorch Callables for Testing
# ---------------------------------------------------------------------------


def _make_grpo_std_torch(eps: float = 0.0):
    def _grpo(rewards: torch.Tensor) -> torch.Tensor:
        mu = rewards.mean(dim=-1, keepdim=True)
        sd = rewards.std(dim=-1, unbiased=False, keepdim=True)
        denom = sd + eps
        return torch.where(denom == 0, torch.zeros_like(rewards), (rewards - mu) / denom)

    _grpo.__name__ = f"grpo_std_torch(eps={eps})"
    return _grpo


def _dr_grpo_torch(rewards: torch.Tensor) -> torch.Tensor:
    return rewards - rewards.mean(dim=-1, keepdim=True)


def _alp_naive_torch(
    rewards: torch.Tensor,
    lengths: torch.Tensor,
    *,
    beta: float = 0.1,
    l0: float = 0.0,
    l1: float = 1.0,
) -> torch.Tensor:
    r_adv = exclusive_loo_torch(rewards)
    l_adv = exclusive_loo_torch(lengths)
    p_loo = rewards - r_adv
    return r_adv - beta * (l0 + l1 * p_loo) * l_adv


# ===========================================================================
# 1. Core Cohomological Classification (FP32 & FP64)
# ===========================================================================


class TestCoreTorchAdvantageProbe:
    def test_grpo_std_torch_is_level2_and_reverses_jackpot(self) -> None:
        rep0 = probe_torch_advantage(_make_grpo_std_torch(eps=0.0), dtype="float64")
        assert isinstance(rep0, TorchProbeReport)
        assert rep0.classification == LEVEL_2_FROBENIUS_NON_INTEGRABLE
        assert rep0.multi_prompt_classification == LEVEL_2_FROBENIUS_NON_INTEGRABLE
        assert rep0.binary_exact is True
        assert abs(rep0.binary_curl) < 1e-12
        assert math.isclose(rep0.simplex3_curl_g2, 2.0, abs_tol=1e-12)
        assert math.isclose(rep0.frobenius_g2, -2.0, abs_tol=1e-12)
        assert math.isclose(rep0.jackpot_ascent_ratio, -137.8981185, rel_tol=1e-5)
        assert rep0.jackpot_reverses_ascent is True
        assert rep0.blocking is True
        assert rep0.differentiation_mode == "autograd_jacrev"
        assert rep0.zero_sum_max_violation < 1e-12
        assert "to_dict" and rep0.to_dict()["classification"] == LEVEL_2_FROBENIUS_NON_INTEGRABLE

        # Lean W4_2a explicit witness: R=(0,1,3,7), G=2, eps=0.5 => ω ∧ dω == -143/210
        rep_half = probe_torch_advantage(_make_grpo_std_torch(eps=0.5), dtype="float64")
        assert rep_half.classification == LEVEL_2_FROBENIUS_NON_INTEGRABLE
        assert math.isclose(rep_half.frobenius_g2, -143.0 / 210.0, abs_tol=1e-12)

        # Binary regime permits per-prompt GRPO std-norm (W4_2b)
        rep_bin = probe_torch_advantage(_make_grpo_std_torch(eps=1e-6), regime="binary", dtype="float32")
        assert rep_bin.binary_exact is True
        assert rep_bin.blocking is False

    def test_dr_grpo_torch_is_level0_exact(self) -> None:
        rep = probe_torch_advantage(_dr_grpo_torch, dtype="float64")
        assert rep.classification == LEVEL_0_EXACT
        assert rep.multi_prompt_classification == LEVEL_0_EXACT
        assert rep.binary_exact is True
        assert rep.max_curl < 1e-12
        assert rep.max_frobenius < 1e-12
        assert abs(rep.closed_loop_work) < 1e-12
        assert math.isclose(rep.jackpot_ascent_ratio, 0.75, abs_tol=1e-12)
        assert rep.jackpot_reverses_ascent is False
        assert rep.blocking is False

    def test_exclusive_loo_torch_is_level0_and_cancellation_free(self) -> None:
        rep = probe_torch_advantage(exclusive_loo_torch, dtype="float64")
        assert rep.classification == LEVEL_0_EXACT
        assert rep.multi_prompt_classification == LEVEL_0_EXACT
        assert rep.max_curl < 1e-12
        assert rep.max_frobenius < 1e-12
        assert math.isclose(rep.jackpot_ascent_ratio, 1.0, abs_tol=1e-12)
        assert rep.blocking is False

        # Bit-identical baseline under 1e7 FP32 offset (no self-leakage cancellation)
        r_a = torch.tensor([1e7, 1e7 + 1.0, 1e7 + 2.0, 1e7 + 3.0], dtype=torch.float32)
        r_b = torch.tensor([1e7 + 1e3, 1e7 + 1.0, 1e7 + 2.0, 1e7 + 3.0], dtype=torch.float32)
        b_a = r_a - exclusive_loo_torch(r_a)
        b_b = r_b - exclusive_loo_torch(r_b)
        assert torch.equal(b_a[0], b_b[0])

    def test_alp_naive_torch_escalates_l1_to_l2_multiprompt(self) -> None:
        rep = probe_torch_advantage(_alp_naive_torch, dtype="float64")
        assert rep.length_sensitive is True
        assert rep.classification == LEVEL_1_CONFORMALLY_EXACT
        assert rep.multi_prompt_classification == LEVEL_2_FROBENIUS_NON_INTEGRABLE
        assert abs(rep.simplex3_curl_g2) > 1e-3
        assert abs(rep.closed_loop_work) > 1e-3
        assert abs(rep.frobenius_g2) < 1e-12
        assert abs(rep.frobenius_g_target) < 1e-12
        assert abs(rep.multi_prompt_frobenius) > 1e-3
        assert rep.blocking is True

    def test_thm_e9_lp_torch_restores_level0_b1_and_b2(self) -> None:
        rep = probe_torch_advantage(thm_e9_length_advantages_torch, dtype="float64")
        assert rep.length_sensitive is True
        assert rep.classification == LEVEL_0_EXACT
        assert rep.multi_prompt_classification == LEVEL_0_EXACT
        assert rep.max_curl < 1e-12
        assert rep.max_frobenius < 1e-12
        assert abs(rep.multi_prompt_frobenius) < 1e-12
        assert rep.blocking is False


# ===========================================================================
# 2. BF16 Precision Obstructions (W4.1a–d) & Keyed SR
# ===========================================================================


class TestBF16AndKeyedSR:
    def test_bf16_rtn_loo_torch_matches_lean_exact_rationals(self) -> None:
        rep = probe_torch_advantage(exclusive_loo_torch, dtype="bfloat16", exact_bf16_crosscheck=True)
        assert rep.classification == LEVEL_2_FROBENIUS_NON_INTEGRABLE
        assert rep.binary_exact is True
        assert abs(rep.binary_curl) < 1e-12
        # Exact Lean W4.1b & W4.1c rational witnesses
        assert math.isclose(rep.simplex3_curl_g_target, 1.0 / 256.0, abs_tol=1e-12)
        assert math.isclose(rep.softmax3_pullback_curl, 1.0 / 6912.0, abs_tol=1e-12)
        assert math.isclose(rep.frobenius_g_target, 503637.0 / 16777216.0, abs_tol=1e-12)
        assert rep.output_dtype_observed == "torch.bfloat16"
        assert rep.bf16_precision_loss_detected is True
        assert rep.bf16_upcast_safe is False
        assert rep.differentiation_mode == "exact_rational_crosscheck"
        assert rep.blocking is True

        # Verify genuine exact-rational cross-check populated real Fraction witnesses
        xc = rep.exact_rational_crosscheck
        assert xc is not None
        assert xc["binary_curl_exact"] == "0"
        assert xc["simplex3_curl_exact"] == "1/256"
        assert xc["softmax3_pullback_curl_exact"] == "1/6912"
        assert xc["frobenius_exact"] == "503637/16777216"
        assert xc["matches_bf16_rtn_loo_reference"] is True
        assert xc["max_autograd_vs_rational_err"] < 1e-12
        assert xc["reference_bf16_rtn_loo"]["fin3_simplex_curl_exact"] == "1/256"
        assert xc["reference_bf16_rtn_loo"]["fin4_frobenius_exact"] == "503637/16777216"

        # Non-LOO BF16 estimator also gets genuine exact rational evaluation (distinct from BF16-RTN LOO)
        rep_grpo_bf16 = probe_torch_advantage(
            _make_grpo_std_torch(eps=0.0), dtype="bfloat16", exact_bf16_crosscheck=True
        )
        assert rep_grpo_bf16.differentiation_mode == "exact_rational_crosscheck"
        assert rep_grpo_bf16.exact_rational_crosscheck is not None
        assert rep_grpo_bf16.exact_rational_crosscheck["matches_bf16_rtn_loo_reference"] is False
        assert rep_grpo_bf16.exact_rational_crosscheck["simplex3_curl_exact"] != "0"
        assert rep_grpo_bf16.exact_rational_crosscheck["max_autograd_vs_rational_err"] < 1e-11

        # Non-BF16 dtype MUST NOT emit exact_rational_crosscheck
        rep_fp32 = probe_torch_advantage(exclusive_loo_torch, dtype="float32", exact_bf16_crosscheck=True)
        assert rep_fp32.differentiation_mode == "autograd_jacrev"
        assert rep_fp32.exact_rational_crosscheck is None

    def test_bf16_upcast_safe_loo_certified_exact(self) -> None:
        def fp32_guarded_loo(rewards: torch.Tensor) -> torch.Tensor:
            return exclusive_loo_torch(rewards.float())

        rep = probe_torch_advantage(fp32_guarded_loo, dtype="bfloat16")
        assert rep.classification == LEVEL_0_EXACT
        assert rep.output_dtype_observed == "torch.float32"
        assert rep.bf16_upcast_safe is True
        assert rep.bf16_precision_loss_detected is False
        assert rep.blocking is False

    def test_keyed_sr_loo_torch_restores_zero_curl_and_tp_invariance(self) -> None:
        assert not hasattr(keyed_sr_loo_torch, "_expected_advantage_fn")
        rep = probe_torch_advantage(keyed_sr_loo_torch, dtype="bfloat16")
        assert rep.classification == LEVEL_0_EXACT
        assert rep.multi_prompt_classification == LEVEL_0_EXACT
        assert rep.binary_exact is True
        assert rep.output_dtype_observed == "torch.bfloat16"
        assert rep.blocking is False

        # Bit-exact agreement with pure-stdlib rl_audit.fixes.keyed_sr_u16_bits
        x = torch.linspace(-3.7, 3.7, 128, dtype=torch.float32).reshape(8, 16)
        out_bf16 = keyed_sr_fp32_to_bf16_torch(x, seed=99, depth=2, stream=1)
        assert out_bf16.dtype == torch.bfloat16
        u16_got = out_bf16.view(torch.uint16).to(torch.int32)
        for r in range(8):
            for c in range(16):
                expected = keyed_sr_u16_bits(float(x[r, c].item()), (99, r, 2, c, 1))
                assert int(u16_got[r, c].item()) == expected

        # Genuine multi-TP (TP=2, 4, 8) column & row sharding invariance vs naive shard-local divergence
        for tp in (2, 4, 8):
            shard_c = 16 // tp
            col_keyed = [
                keyed_sr_fp32_to_bf16_torch(x[:, rk * shard_c : (rk + 1) * shard_c], seed=99, depth=2, col_offset=rk * shard_c, stream=1)
                for rk in range(tp)
            ]
            col_naive = [
                keyed_sr_fp32_to_bf16_torch(x[:, rk * shard_c : (rk + 1) * shard_c], seed=99, depth=2, col_offset=0, stream=1)
                for rk in range(tp)
            ]
            assert torch.equal(torch.cat(col_keyed, dim=1), out_bf16)
            assert not torch.equal(torch.cat(col_naive, dim=1), out_bf16)

            shard_r = 8 // tp
            row_keyed = [
                keyed_sr_fp32_to_bf16_torch(x[rk * shard_r : (rk + 1) * shard_r, :], seed=99, depth=2, row_offset=rk * shard_r, stream=1)
                for rk in range(tp)
            ]
            row_naive = [
                keyed_sr_fp32_to_bf16_torch(x[rk * shard_r : (rk + 1) * shard_r, :], seed=99, depth=2, row_offset=0, stream=1)
                for rk in range(tp)
            ]
            assert torch.equal(torch.cat(row_keyed, dim=0), out_bf16)
            assert not torch.equal(torch.cat(row_naive, dim=0), out_bf16)

        # Empirical Monte Carlo unbiasedness over 4,096 distinct keys on 1/3
        val = torch.full((4096, 1), 1.0 / 3.0, dtype=torch.float32)
        rounded = keyed_sr_fp32_to_bf16_torch(val, seed=7).double()
        mc_bias = abs(float(rounded.mean().item()) - (1.0 / 3.0))
        assert mc_bias < 1e-4


# ===========================================================================
# 3. Coupled-Batch Whitening Detection (REINFORCE++ / TRL scale_rewards="batch")
# ===========================================================================


class TestCoupledBatchWhitening:
    def test_batch_whitening_caught_by_coupled_b2_probe(self) -> None:
        def reinforce_pp_whiten(rewards: torch.Tensor) -> torch.Tensor:
            return (rewards - rewards.mean()) / (rewards.std(unbiased=False) + 1e-8)

        rep = probe_torch_advantage(reinforce_pp_whiten, dtype="float32")
        assert rep.batch_coupled_curl > 1e-2
        assert rep.blocking is True

    def test_batch_only_divider_caught_even_when_b1_is_exact(self) -> None:
        def batch_only_scale(rewards: torch.Tensor) -> torch.Tensor:
            adv = rewards - rewards.mean(dim=-1, keepdim=True)
            if rewards.ndim == 2 and rewards.shape[0] > 1:
                return adv / (adv.std(unbiased=False) + 1e-6)
            return adv

        rep = probe_torch_advantage(batch_only_scale, dtype="float32")
        assert rep.classification == LEVEL_0_EXACT  # single prompt B=1 is Dr. GRPO
        assert rep.batch_coupled_curl > 1e-2  # caught on B=2/B=3 coupled-batch curl!
        assert rep.binary_exact is False  # B=3 binary batch whitening breaks exactness!
        assert rep.multi_prompt_classification == LEVEL_2_FROBENIUS_NON_INTEGRABLE
        assert rep.blocking is True
        with pytest.raises(RLAuditAssertionError) as exc_info:
            assert_exact_gradient(batch_only_scale, dtype="float32")
        assert exc_info.value.report.batch_coupled_curl > 1e-2

        # Also caught explicitly under regime="binary" (REINFORCE++-Baseline B=3 obstruction)
        rep_bin = probe_torch_advantage(batch_only_scale, regime="binary", dtype="float32")
        assert rep_bin.binary_exact is False
        assert rep_bin.blocking is True

    def test_reinforce_pp_baseline_breaks_binary_exactness_at_b3(self) -> None:
        def reinforce_pp_baseline(rewards: torch.Tensor) -> torch.Tensor:
            centered = rewards - rewards.mean(dim=-1, keepdim=True)
            return (centered - centered.mean()) / (centered.std(unbiased=True) + 1e-6)

        rep = probe_torch_advantage(reinforce_pp_baseline, dtype="float32")
        assert rep.binary_exact is False
        assert rep.batch_coupled_curl > 0.5
        assert rep.multi_prompt_classification == LEVEL_2_FROBENIUS_NON_INTEGRABLE
        assert rep.blocking is True

        rep_trl_batch = probe_torch_advantage(adapt_trl_grpo_rewards("batch"), dtype="float32")
        assert rep_trl_batch.binary_exact is False
        assert rep_trl_batch.multi_prompt_classification == LEVEL_2_FROBENIUS_NON_INTEGRABLE


# ===========================================================================
# 4. End-to-End PyTorch Loss Probe (`probe_torch_loss`)
# ===========================================================================


class TestTorchLossProbe:
    def test_reinforce_dr_grpo_loss_is_exact(self) -> None:
        def dr_grpo_loss(log_probs: torch.Tensor, old_log_probs: torch.Tensor, rewards: torch.Tensor) -> torch.Tensor:
            del old_log_probs
            adv = (rewards - rewards.mean(dim=-1, keepdim=True)).detach()
            return -(adv * log_probs).mean()

        rep = probe_torch_loss(dr_grpo_loss, dtype="float64")
        assert isinstance(rep, TorchLossProbeReport)
        assert rep.classification == LEVEL_0_EXACT
        assert rep.multi_prompt_classification == LEVEL_0_EXACT
        assert rep.on_policy_max_curl < 1e-10
        assert abs(rep.on_policy_frobenius) < 1e-10
        assert rep.non_diff_ops_detected is False
        assert rep.differentiation_mode == "autograd_jacrev"
        assert math.isclose(rep.jackpot_ascent_ratio, 0.75, abs_tol=1e-6)
        assert rep.blocking is False

    def test_grpo_std_loss_is_level2(self) -> None:
        def grpo_std_loss(log_probs: torch.Tensor, old_log_probs: torch.Tensor, rewards: torch.Tensor) -> torch.Tensor:
            del old_log_probs
            mu = rewards.mean(dim=-1, keepdim=True)
            sd = rewards.std(dim=-1, unbiased=False, keepdim=True)
            adv = torch.where(sd == 0, torch.zeros_like(rewards), (rewards - mu) / (sd + 1e-6)).detach()
            return -(adv * log_probs).mean()

        rep = probe_torch_loss(grpo_std_loss, dtype="float32")
        assert rep.classification == LEVEL_2_FROBENIUS_NON_INTEGRABLE
        assert rep.on_policy_max_curl > 0.1
        assert abs(rep.on_policy_frobenius) > 1.0
        assert rep.jackpot_reverses_ascent is True
        assert rep.blocking is True

    def test_bf16_loo_loss_detects_bf16_frobenius(self) -> None:
        def bf16_loo_loss(log_probs: torch.Tensor, old_log_probs: torch.Tensor, rewards: torch.Tensor) -> torch.Tensor:
            del old_log_probs
            adv = exclusive_loo_torch(rewards).detach()
            return -(adv * log_probs).mean()

        rep = probe_torch_loss(bf16_loo_loss, dtype="bfloat16")
        assert rep.classification == LEVEL_2_FROBENIUS_NON_INTEGRABLE
        assert rep.binary_exact is True
        assert math.isclose(rep.on_policy_frobenius, 503637.0 / 16777216.0, abs_tol=1e-6)
        assert rep.blocking is True

    def test_ppo_clipped_loss_non_diff_fallback(self) -> None:
        def ppo_clipped_loss(log_probs: torch.Tensor, old_log_probs: torch.Tensor, rewards: torch.Tensor) -> torch.Tensor:
            adv = (rewards - rewards.mean(dim=-1, keepdim=True)).detach()
            ratio = (log_probs - old_log_probs).exp()
            clipped = torch.clamp(ratio, 0.8, 1.2)
            return -torch.minimum(ratio * adv, clipped * adv).mean()

        rep = probe_torch_loss(ppo_clipped_loss, dtype="float32")
        assert rep.non_diff_ops_detected is True
        assert rep.differentiation_mode == "hybrid_exact_prob_plus_fd4"
        assert rep.classification == LEVEL_0_EXACT
        assert rep.blocking is False

    def test_cispo_detached_ratio_loss(self) -> None:
        def cispo_loss(log_probs: torch.Tensor, old_log_probs: torch.Tensor, rewards: torch.Tensor) -> torch.Tensor:
            adv = (rewards - rewards.mean(dim=-1, keepdim=True)).detach()
            w = (log_probs - old_log_probs).exp().clamp(0.8, 1.2).detach()
            return -(w * adv * log_probs).mean()

        rep = probe_torch_loss(cispo_loss, dtype="float32", off_policy_shift=0.35)
        assert rep.non_diff_ops_detected is True
        assert rep.differentiation_mode == "hybrid_exact_prob_plus_fd4"
        assert rep.classification == LEVEL_0_EXACT
        assert rep.off_policy_jensen_deficit > 0.0

    def test_gspo_geometric_is_detects_jensen_deficit(self) -> None:
        def gspo_loss(
            token_log_probs: torch.Tensor,
            old_token_log_probs: torch.Tensor,
            advantages: torch.Tensor,
            response_mask: torch.Tensor,
        ) -> torch.Tensor:
            log_ratio = (token_log_probs - old_token_log_probs) * response_mask
            seq_log_ratio = log_ratio.sum(dim=-1) / response_mask.sum(dim=-1).clamp(min=1.0)
            s_i = torch.exp(seq_log_ratio)
            return -(s_i * advantages).mean()

        def exact_seq_is_loss(
            token_log_probs: torch.Tensor,
            old_token_log_probs: torch.Tensor,
            advantages: torch.Tensor,
            response_mask: torch.Tensor,
        ) -> torch.Tensor:
            log_ratio = (token_log_probs - old_token_log_probs) * response_mask
            rho_i = torch.exp(log_ratio.sum(dim=-1))
            return -(rho_i * advantages).mean()

        rep_gspo = probe_torch_loss(gspo_loss, dtype="float64", seq_length=4, off_policy_shift=0.35)
        # Under variable-length response masks, on-policy GSPO carries 1/|y_i| and is Level-2 non-integrable
        assert rep_gspo.classification == LEVEL_2_FROBENIUS_NON_INTEGRABLE
        assert rep_gspo.binary_exact is False
        assert rep_gspo.on_policy_max_curl > 1.0
        assert abs(rep_gspo.on_policy_frobenius) > 0.5
        assert rep_gspo.off_policy_is_weight_mean < 1.0
        assert rep_gspo.off_policy_jensen_deficit > 0.005  # strict Jensen deficit M3_1/M3_2!
        assert any("M3" in ref for ref in rep_gspo.lean_provenance)

        rep_exact = probe_torch_loss(exact_seq_is_loss, dtype="float64", seq_length=4, off_policy_shift=0.35)
        assert rep_exact.classification == LEVEL_0_EXACT
        assert rep_exact.binary_exact is True
        assert rep_exact.on_policy_max_curl < 1e-10
        assert abs(rep_exact.on_policy_frobenius) < 1e-10
        assert math.isclose(rep_exact.off_policy_is_weight_mean, 1.0, abs_tol=1e-10)
        assert abs(rep_exact.off_policy_jensen_deficit) < 1e-10

    def test_seq_mask_variable_length_2d_adv_gspo_vs_constant_divisor(self) -> None:
        # 2D (B, L) advantage signature mirroring verl / OpenRLHF sequence losses
        def gspo_2d_seq_mean_token_mean(
            token_log_probs: torch.Tensor,
            old_token_log_probs: torch.Tensor,
            advantages: torch.Tensor,
            response_mask: torch.Tensor,
        ) -> torch.Tensor:
            lengths = response_mask.sum(dim=-1).clamp(min=1.0)
            seq_log_ratio = ((token_log_probs - old_token_log_probs) * response_mask).sum(dim=-1) / lengths
            ratio = torch.exp(seq_log_ratio).unsqueeze(-1) * response_mask
            per_tok = -advantages * ratio
            return ((per_tok * response_mask).sum(dim=-1) / lengths).mean()

        def dr_grpo_2d_constant_divisor(
            token_log_probs: torch.Tensor,
            old_token_log_probs: torch.Tensor,
            advantages: torch.Tensor,
            response_mask: torch.Tensor,
        ) -> torch.Tensor:
            ratio = torch.exp(token_log_probs - old_token_log_probs)
            per_tok = -advantages * ratio
            return (per_tok * response_mask).sum() / (per_tok.shape[0] * response_mask.shape[-1])

        rep_gspo_2d = probe_torch_loss(gspo_2d_seq_mean_token_mean, dtype="float64", group_size=2)
        assert rep_gspo_2d.classification == LEVEL_2_FROBENIUS_NON_INTEGRABLE
        assert rep_gspo_2d.binary_exact is False
        assert math.isclose(abs(rep_gspo_2d.binary_curl), 0.125, rel_tol=1e-5)
        assert math.isclose(rep_gspo_2d.on_policy_max_curl, 2.225, rel_tol=1e-5)
        assert math.isclose(rep_gspo_2d.on_policy_frobenius, -0.9875, rel_tol=1e-5)
        assert rep_gspo_2d.blocking is True

        rep_dr_2d = probe_torch_loss(dr_grpo_2d_constant_divisor, dtype="float64", group_size=2)
        assert rep_dr_2d.classification == LEVEL_0_EXACT
        assert rep_dr_2d.binary_exact is True
        assert rep_dr_2d.on_policy_max_curl < 1e-10
        assert abs(rep_dr_2d.on_policy_frobenius) < 1e-10
        assert rep_dr_2d.blocking is False


# ===========================================================================
# 5. Preference Loss Probe (`probe_torch_preference_loss`: DPO / IPO / SimPO)
# ===========================================================================


class TestPreferenceLossProbe:
    def test_dpo_vs_ipo_preference_probe(self) -> None:
        def dpo_loss(
            pi_w: torch.Tensor,
            pi_l: torch.Tensor,
            ref_w: torch.Tensor,
            ref_l: torch.Tensor,
            beta: float = 0.1,
        ) -> torch.Tensor:
            margin = (pi_w - ref_w) - (pi_l - ref_l)
            return -F.logsigmoid(beta * margin).mean()

        def ipo_loss(
            pi_w: torch.Tensor,
            pi_l: torch.Tensor,
            ref_w: torch.Tensor,
            ref_l: torch.Tensor,
            beta: float = 0.1,
        ) -> torch.Tensor:
            margin = (pi_w - ref_w) - (pi_l - ref_l)
            return (margin - 1.0 / (2.0 * beta)).pow(2).mean()

        rep_dpo = probe_torch_preference_loss(dpo_loss, beta=0.1, dtype="float64")
        assert isinstance(rep_dpo, TorchPreferenceProbeReport)
        assert rep_dpo.grad_at_small_margin < 0.0
        assert rep_dpo.grad_at_large_margin < 0.0
        assert rep_dpo.unbounded_margin_descent is True
        assert rep_dpo.overshoot_reversal_detected is False
        assert rep_dpo.z_non_cancellation_detected is False
        assert rep_dpo.partition_shift_invariance_error < 1e-12
        assert rep_dpo.blocking is True

        rep_ipo = probe_torch_preference_loss(ipo_loss, beta=0.1, dtype="float64")
        assert rep_ipo.grad_at_small_margin < 0.0
        assert rep_ipo.grad_at_large_margin > 0.0  # reverses sign past Δ* = 1/(2β) = 5.0!
        assert rep_ipo.unbounded_margin_descent is False
        assert rep_ipo.overshoot_reversal_detected is True
        assert rep_ipo.z_non_cancellation_detected is False
        assert rep_ipo.partition_shift_invariance_error < 1e-12
        assert rep_ipo.blocking is False

    def test_simpo_unequal_length_z_non_cancellation(self) -> None:
        def simpo_loss(
            pi_w: torch.Tensor,
            pi_l: torch.Tensor,
            len_w: torch.Tensor,
            len_l: torch.Tensor,
            beta: float = 2.0,
        ) -> torch.Tensor:
            margin = beta * (pi_w / len_w - pi_l / len_l) - 0.5
            return -F.logsigmoid(margin).mean()

        rep_simpo = probe_torch_preference_loss(simpo_loss, beta=2.0, dtype="float64")
        assert rep_simpo.z_non_cancellation_detected is True
        assert rep_simpo.partition_shift_invariance_error > 0.1
        assert rep_simpo.unbounded_margin_descent is True
        assert rep_simpo.blocking is True


# ===========================================================================
# 6. Framework Adapter Tests (`verl`, `TRL`, `OpenRLHF`, `tinker-cookbook`)
# ===========================================================================


class TestFrameworkAdapters:
    def test_verl_grpo_and_rloo_adapter(self) -> None:
        # Mirrors exact verl/trainer/ppo/core_algos.py::compute_grpo_outcome_advantage signature
        def mock_verl_grpo(
            token_level_rewards: torch.Tensor,
            response_mask: torch.Tensor,
            index,
            epsilon: float = 1e-6,
            norm_adv_by_std_in_grpo: bool = True,
        ) -> tuple[torch.Tensor, torch.Tensor]:
            scores = token_level_rewards.sum(dim=-1)
            bsz = scores.shape[0]
            id2scores: dict = defaultdict(list)
            for i in range(bsz):
                id2scores[index[i]].append(scores[i])
            id2mean = {}
            id2std = {}
            for k, vals in id2scores.items():
                t = torch.stack(vals)
                id2mean[k] = t.mean()
                id2std[k] = t.std(unbiased=False)
            out = torch.empty_like(scores)
            for i in range(bsz):
                if norm_adv_by_std_in_grpo:
                    out[i] = (scores[i] - id2mean[index[i]]) / (id2std[index[i]] + epsilon)
                else:
                    out[i] = scores[i] - id2mean[index[i]]
            adv = out.unsqueeze(-1) * response_mask
            return adv, adv

        rep_std = probe_torch_advantage(
            adapt_verl_advantage(mock_verl_grpo, norm_adv_by_std_in_grpo=True, epsilon=1e-6),
            dtype="float32",
        )
        assert rep_std.classification == LEVEL_2_FROBENIUS_NON_INTEGRABLE
        assert rep_std.binary_exact is True
        assert rep_std.jackpot_reverses_ascent is True

        rep_dr = probe_torch_advantage(
            adapt_verl_advantage(mock_verl_grpo, norm_adv_by_std_in_grpo=False),
            dtype="float32",
        )
        assert rep_dr.classification == LEVEL_0_EXACT
        assert rep_dr.blocking is False

    def test_trl_scale_rewards_modes(self) -> None:
        rep_group = probe_torch_advantage(adapt_trl_grpo_rewards("group"), dtype="float32")
        assert rep_group.classification == LEVEL_2_FROBENIUS_NON_INTEGRABLE
        assert rep_group.binary_exact is True

        rep_batch = probe_torch_advantage(adapt_trl_grpo_rewards("batch"), dtype="float32")
        assert rep_batch.batch_coupled_curl > 0.1
        assert rep_batch.blocking is True

        rep_none = probe_torch_advantage(adapt_trl_grpo_rewards("none"), dtype="float32")
        assert rep_none.classification == LEVEL_0_EXACT
        assert rep_none.blocking is False

    def test_openrlhf_estimators_adapter(self) -> None:
        rep_gn = probe_torch_advantage(adapt_openrlhf_advantage("group_norm"), dtype="float32")
        assert rep_gn.classification == LEVEL_2_FROBENIUS_NON_INTEGRABLE

        rep_dr = probe_torch_advantage(adapt_openrlhf_advantage("dr_grpo"), dtype="float32")
        assert rep_dr.classification == LEVEL_0_EXACT

        rep_rf = probe_torch_advantage(adapt_openrlhf_advantage("reinforce"), dtype="float32")
        assert rep_rf.batch_coupled_curl > 0.1

        # OpenRLHF RLOO is Level-0 exact in R, yet total-minus-self leaks r[0] into its own baseline in FP32!
        rloo_fn = adapt_openrlhf_advantage("rloo")
        rep_rloo = probe_torch_advantage(rloo_fn, dtype="float64")
        assert rep_rloo.classification == LEVEL_0_EXACT

        r_a = torch.tensor([1.0, 1e8, 2.0, 3.0], dtype=torch.float32)
        r_b = torch.tensor([12.0, 1e8, 2.0, 3.0], dtype=torch.float32)
        b_naive_a = r_a[0] - rloo_fn(r_a)[0]
        b_naive_b = r_b[0] - rloo_fn(r_b)[0]
        assert not torch.equal(b_naive_a, b_naive_b)
        # Exclusive prefix/suffix LOO baseline is bit-identical regardless of r[0]!
        b_excl_a = r_a[0] - exclusive_loo_torch(r_a)[0]
        b_excl_b = r_b[0] - exclusive_loo_torch(r_b)[0]
        assert torch.equal(b_excl_a, b_excl_b)

    def test_tinker_compute_advantages_adapter(self) -> None:
        rep_default = probe_torch_advantage(adapt_tinker_advantages(), dtype="float32")
        assert rep_default.classification == LEVEL_0_EXACT
        assert rep_default.blocking is False

        # Live wrapper matching tinker_cookbook/rl/data_processing.py::compute_advantages
        def mock_tinker_compute_advantages(trajectory_groups_P):
            out = []
            for tg in trajectory_groups_P:
                rewards_G = torch.tensor(tg.get_total_rewards(), dtype=torch.float32)
                out.append(rewards_G - rewards_G.mean())
            return out

        rep_live = probe_torch_advantage(adapt_tinker_advantages(mock_tinker_compute_advantages), dtype="float32")
        assert rep_live.classification == LEVEL_0_EXACT
        assert rep_live.blocking is False


# ===========================================================================
# 7. Ergonomics, Lazy Exports & `< 0.5 s` Speed Guardrails
# ===========================================================================


class TestErgonomicsAndPerformance:
    def test_assert_exact_gradient_raises_with_lean_provenance(self) -> None:
        rep_ok = assert_exact_gradient(_dr_grpo_torch, dtype="float32")
        assert rep_ok.classification == LEVEL_0_EXACT

        with pytest.raises(RLAuditAssertionError) as exc_info:
            assert_exact_gradient(_make_grpo_std_torch(eps=1e-6), dtype="float32")
        err = exc_info.value
        assert isinstance(err.report, TorchProbeReport)
        assert err.report.classification == LEVEL_2_FROBENIUS_NON_INTEGRABLE
        assert "W4_2a" in str(err)
        assert "Fix hint:" in str(err)

        # Binary mode allows per-prompt GRPO std-norm unless strict=True
        rep_bin = assert_exact_gradient(_make_grpo_std_torch(eps=1e-6), regime="binary", dtype="float32")
        assert rep_bin.binary_exact is True
        with pytest.raises(RLAuditAssertionError):
            assert_exact_gradient(_make_grpo_std_torch(eps=1e-6), regime="binary", dtype="float32", strict=True)

        # is_loss=True dispatch works cleanly
        def bad_loss(lp: torch.Tensor, old_lp: torch.Tensor, r: torch.Tensor) -> torch.Tensor:
            del old_lp
            adv = _make_grpo_std_torch(eps=1e-6)(r).detach()
            return -(adv * lp).mean()

        with pytest.raises(RLAuditAssertionError) as loss_exc:
            assert_exact_gradient(bad_loss, is_loss=True, dtype="float32")
        assert isinstance(loss_exc.value.report, TorchLossProbeReport)

    def test_unbatched_1d_callable_auto_vectorized(self) -> None:
        # Naive `r - r.mean()` without dim=-1
        rep_lambda = probe_torch_advantage(lambda r: r - r.mean(), dtype="float32")
        assert rep_lambda.classification == LEVEL_0_EXACT
        assert rep_lambda.zero_sum_max_violation < 1e-6
        assert math.isclose(rep_lambda.jackpot_ascent_ratio, 0.75, abs_tol=1e-5)

        # Strictly 1D-only callable rejecting 2D batches
        def strictly_1d_loo(r: torch.Tensor) -> torch.Tensor:
            if r.ndim != 1:
                raise ValueError("1D only")
            return exclusive_loo_torch(r)

        rep_1d = probe_torch_advantage(strictly_1d_loo, dtype="float64")
        assert rep_1d.classification == LEVEL_0_EXACT
        assert math.isclose(rep_1d.jackpot_ascent_ratio, 1.0, abs_tol=1e-12)

    def test_group_size_8_symmetric_orbit_fast(self) -> None:
        t0 = time.perf_counter()
        rep_dr = probe_torch_advantage(_dr_grpo_torch, dtype="float32", group_size=8)
        elapsed_dr = time.perf_counter() - t0
        assert rep_dr.classification == LEVEL_0_EXACT
        assert rep_dr.max_curl < 1e-6
        assert elapsed_dr < 0.5

        t1 = time.perf_counter()
        rep_grpo = probe_torch_advantage(_make_grpo_std_torch(eps=1e-6), dtype="float32", group_size=8)
        elapsed_grpo = time.perf_counter() - t1
        assert rep_grpo.classification == LEVEL_2_FROBENIUS_NON_INTEGRABLE
        assert elapsed_grpo < 0.5

    def test_probe_runtime_under_half_second_and_lazy_exports(self) -> None:
        # Verify PEP 562 lazy exports on top-level `rl_audit` resolve identically
        assert rl_audit.probe_torch_advantage is probe_torch_advantage
        assert rl_audit.probe_torch_loss is probe_torch_loss
        assert rl_audit.probe_torch_preference_loss is probe_torch_preference_loss
        assert rl_audit.assert_exact_gradient is assert_exact_gradient
        assert rl_audit.RLAuditAssertionError is RLAuditAssertionError

        # Warm runtime checks (< 0.5 s each on CPU)
        rep_adv = probe_torch_advantage(_make_grpo_std_torch(eps=1e-6), dtype="float32")
        assert rep_adv.runtime_seconds < 0.5

        def dr_grpo_loss(lp: torch.Tensor, old_lp: torch.Tensor, r: torch.Tensor) -> torch.Tensor:
            del old_lp
            adv = (r - r.mean(dim=-1, keepdim=True)).detach()
            return -(adv * lp).mean()

        rep_loss = probe_torch_loss(dr_grpo_loss, dtype="float32")
        assert rep_loss.runtime_seconds < 0.5
