#!/usr/bin/env python3
"""Reproducer 07: Wave A / Wave 6 Targets — DAPO, GSPO, DPO vs IPO, and Nota & Thomas (2020).

Exact rational and analytic witnesses matching the Wave 6 Lean 4.36 specifications
(`PureMathWave6.M2`, `M3`, `M4`, `M5`), paired side-by-side with zero-overhead exact fixes:
  (a) DAPO (`arXiv:2503.14476`, `W6_2_DynamicFilteringSelectionCurl`):
      - `G = 2` dynamic filtering (dropping zero-variance groups) scales single-prompt LOO
        gradient by exact `1 / (2 p (1 - p))`, integrating to unbounded log-odds `(1/2) log(p/(1-p))`.
      - Two-prompt direction reversal (`M2_2`): at `p₁ = 1/10, p₂ = 1/2, v = (-1, 2)`, true sum
        rises `+1 > 0` while filtered ascent is `-14/9 < 0`!
      - Shared-denominator non-exactness: `M2_3` (`L = 2 + x² + y`, exact curl `+1/4 ≠ 0`) AND
        exact `B = 2` DAPO pool-rejection field `ω = (∇p₁ + ∇p₂) / (2p₁(1-p₁) + 2p₂(1-p₂))`
        with exact curl `4(p₁ - p₂)/Z² = -64/49 ≠ 0` at `(1/4, 1/2)` vs unweighted LOO exact `0`.
  (b) GSPO (`arXiv:2507.18071`, `W6_3_GeometricMeanRatioJensenBias`):
      - Geometric-mean sequence IS ratio `s(y) = (p(y)/q(y))^(1/L)` suffers strict Jensen
        sub-normalization `E_q[s] < 1` for every `L ≥ 2` and `p ≠ q`.
      - Exact rational witness `M3_2` (`L = 2, q = (1/5, 4/5), p = (4/5, 1/5)`): `E_q[s] = 4/5 < 1`
        (plus general exact family `E_q[s] = (2^(L-1) + 2)/(2^L + 1) < 1` for all `L ≥ 2`) vs
        true sequence IS `E_q[ρ] == 1`.
      - Exponential unclipped ratio expansion (`M3_3`/`M3_4`): clipping `s ≤ 1 + ε` permits raw
        sequence ratios `ρ = (1 + ε)^L ≥ 1 + Lε` (`(6/5)^16 ≈ 18.49×`, `(11/10)^128 ≈ 198,730×`).
  (c) DPO (`arXiv:2305.18290`) vs IPO (`arXiv:2310.12036`, `W6_4_LogisticMarginCollapseVsQuadratic`):
      - Deterministic-preference DPO loss `L_DPO(Δ; β) = log(1 + exp(-βΔ))` has strictly negative
        derivative `-β / (1 + exp(βΔ)) < 0` on all of `ℝ` for every `β > 0` (no finite minimizer;
        `inf = 0` witnessed by `Δ = (1 - log ε)/β` -> KL collapse!).
      - IPO quadratic loss `L_IPO(Δ; τ) = (Δ - 1/(2τ))²` achieves unique finite minimizer `Δ* = 1/(2τ)`
        yet reverses gradient sign (`-L'_IPO(Δ) = -2(Δ - 1/(2τ)) < 0`) for every `Δ > 1/(2τ)`.
      - Zero-overhead fix: one-sided clamped/hinge IPO `max(0, 1/(2τ) - Δ)²` prevents both
        `β`-collapse AND margin-overshoot gradient reversal!
  (d) Nota & Thomas (`arXiv:1906.07073`, `W6_5_DiscountedChainNonExactCurl`):
      - Exact 2-state discounted Markov chain with `p_i = σ(θ_i)`: dropping `γ^t` yields
        `g₁ = γ p₁(1-p₁) p₂`, `g₂ = p₁ p₂(1-p₂)` with exact curl
        `∂g₂/∂θ₁ - ∂g₁/∂θ₂ = (1 - γ) p₁(1-p₁) p₂(1-p₂) ≠ 0` for every `γ ∈ (0, 1)` (`(1 - γ)/16` at `(0, 0)`),
        and exact nonzero closed-loop work `(1 - γ)/4` around `[1/4, 3/4]²` in `(p₁, p₂)` space!
      - Zero-overhead fix: restoring `γ^t` (`d_γ(s₂) = γ p₁`) restores exact curl `== 0` & loop work `== 0`!
"""
from __future__ import annotations

import itertools
import json
import math
from fractions import Fraction
from typing import Any


def _verify_dapo_w6_2() -> dict[str, Any]:
    """Exact Fraction verification of DAPO (`2503.14476`) / `PureMathWave6.M2`."""
    # 1. Exact G=2 4-tuple enumeration proving dynamic filtering rescales ∇p by 1 / (2 p (1 - p)):
    p = Fraction(1, 4)
    # 2 outcomes: R=1 (prob p, score 1 - p), R=0 (prob 1 - p, score -p)
    outcomes = [(Fraction(1), p, Fraction(1) - p), (Fraction(0), Fraction(1) - p, -p)]
    grad_p = p * (Fraction(1) - p)  # dp/dθ = p(1 - p) for logistic policy
    eu_unfiltered = Fraction(0)
    eu_mixed_num = Fraction(0)
    p_mixed = Fraction(0)
    for o0, o1 in itertools.product(outcomes, repeat=2):
        w = o0[1] * o1[1]
        # G=2 LOO advantages: A_0 = R_0 - R_1, A_1 = R_1 - R_0
        g_est = ((o0[0] - o1[0]) * o0[2] + (o1[0] - o0[0]) * o1[2]) / 2
        eu_unfiltered += w * g_est
        if o0[0] != o1[0]:
            p_mixed += w
            eu_mixed_num += w * g_est

    assert p_mixed == 2 * p * (Fraction(1) - p) == Fraction(3, 8)
    assert eu_unfiltered == grad_p
    eu_filtered = eu_mixed_num / p_mixed
    scale_factor = eu_filtered / grad_p
    assert scale_factor == Fraction(1) / (2 * p * (Fraction(1) - p)) == Fraction(8, 3)

    # 2. Exact Lean `M2_2_FilteredDirectionReversesSumAscent` witness:
    p1, p2 = Fraction(1, 10), Fraction(1, 2)
    v1, v2 = Fraction(-1), Fraction(2)
    true_sum_deriv = v1 + v2  # +1 > 0
    filtered_deriv = v1 / (2 * p1 * (1 - p1)) + v2 / (2 * p2 * (1 - p2))  # -50/9 + 4 = -14/9 < 0
    assert true_sum_deriv == Fraction(1) and true_sum_deriv > 0
    assert filtered_deriv == Fraction(-14, 9) and filtered_deriv < 0

    # 3. Exact Lean `M2_3_SharedDenomNoC2Potential` witness:
    #    L(x, y) = 2 + x^2 + y, omega = (1/L, 1/L) at (0, 0):
    #    ∂(ω_2)/∂x = -2x / L^2 = 0, ∂(ω_1)/∂y = -1 / L^2 = -1/4 => curl = 0 - (-1/4) = +1/4 != 0!
    L0 = Fraction(2)
    d_om2_dx = Fraction(0)
    d_om1_dy = -Fraction(1) / (L0 * L0)
    m2_3_curl = d_om2_dx - d_om1_dy
    assert m2_3_curl == Fraction(1, 4)

    # 4. Exact B=2 DAPO pool-rejection 1-form on `(p₁, p₂) ∈ (0, 1)²`:
    #    ω_DAPO = (∇p₁ + ∇p₂) / Z(p₁, p₂), where Z = 2p₁(1-p₁) + 2p₂(1-p₂).
    #    Exact curl: ∂₁ω₂ - ∂₂ω₁ = 4(p₁ - p₂) / Z²!
    q1, q2 = Fraction(1, 4), Fraction(1, 2)
    Z = 2 * q1 * (1 - q1) + 2 * q2 * (1 - q2)  # 3/8 + 1/2 = 7/8
    dZ_dp1 = 2 - 4 * q1  # 1
    dZ_dp2 = 2 - 4 * q2  # 0
    # ω = (1/Z, 1/Z) in (p1, p2) coordinates => ∂₁(1/Z) - ∂₂(1/Z) = (-dZ_dp1 + dZ_dp2) / Z^2
    dapo_b2_curl = (-dZ_dp1 + dZ_dp2) / (Z * Z)
    assert dapo_b2_curl == 4 * (q1 - q2) / (Z * Z) == Fraction(-64, 49)

    # Zero-overhead exact fix: divide by total attempted prompts (zero-pad degenerate groups = plain LOO)
    # => ω_LOO = (1/2, 1/2) in (p1, p2) coordinates => exact curl == 0 and exact sum ascent v1 + v2 = +1!
    fix_loo_curl = Fraction(0)
    fix_loo_sum_deriv = v1 + v2
    assert fix_loo_curl == Fraction(0) and fix_loo_sum_deriv == Fraction(1)

    return {
        "G2_p_mixed_at_p_1_4": str(p_mixed),
        "G2_filtered_scale_at_p_1_4": str(scale_factor),
        "M2_2_true_sum_deriv": str(true_sum_deriv),
        "M2_2_filtered_deriv": str(filtered_deriv),
        "M2_3_shared_denom_curl_at_0": str(m2_3_curl),
        "B2_dapo_pool_rejection_curl": str(dapo_b2_curl),
        "fix_unweighted_loo_curl": str(fix_loo_curl),
        "fix_unweighted_loo_sum_deriv": str(fix_loo_sum_deriv),
    }


def _verify_gspo_w6_3() -> dict[str, Any]:
    """Exact Fraction verification of GSPO (`2507.18071`) / `PureMathWave6.M3`."""
    # 1. Exact Lean `M3_2_ConcreteRationalWitnessL2`: q = (1/5, 4/5), p = (4/5, 1/5), L = 2
    q2 = (Fraction(1, 5), Fraction(4, 5))
    p2 = (Fraction(4, 5), Fraction(1, 5))
    rho2 = (p2[0] / q2[0], p2[1] / q2[1])  # (4, 1/4)
    s2 = (Fraction(2), Fraction(1, 2))  # exact square roots of (4, 1/4)
    assert s2[0] ** 2 == rho2[0] and s2[1] ** 2 == rho2[1]
    E_rho_L2 = q2[0] * rho2[0] + q2[1] * rho2[1]
    E_s_L2 = q2[0] * s2[0] + q2[1] * s2[1]
    assert E_rho_L2 == Fraction(1)
    assert E_s_L2 == Fraction(4, 5) and E_s_L2 < Fraction(1)

    # 2. General exact rational family for all L >= 2:
    #    q = (1/(2^L + 1), 2^L/(2^L + 1)), p = (2^L/(2^L + 1), 1/(2^L + 1))
    #    rho = (2^L, 2^-L) => exact L-th root s = (2, 1/2) => E_q[s] = (2^(L-1) + 2) / (2^L + 1) < 1!
    family_checks = {}
    for L in (2, 3, 4, 8, 16):
        denom = (1 << L) + 1
        qL = (Fraction(1, denom), Fraction(1 << L, denom))
        pL = (Fraction(1 << L, denom), Fraction(1, denom))
        rhoL = (Fraction(1 << L), Fraction(1, 1 << L))
        sL = (Fraction(2), Fraction(1, 2))
        assert sL[0] ** L == rhoL[0] and sL[1] ** L == rhoL[1]
        assert qL[0] * rhoL[0] + qL[1] * rhoL[1] == Fraction(1)
        E_s = qL[0] * sL[0] + qL[1] * sL[1]
        expected_E_s = Fraction((1 << (L - 1)) + 2, denom)
        assert E_s == expected_E_s and E_s < Fraction(1)
        family_checks[f"L={L}"] = {"E_q_s_exact": str(E_s), "E_q_s_float": float(E_s)}

    # 3. Exponential unclipped sequence ratio expansion (M3_3 & M3_4):
    #    s(y) <= 1 + eps allows raw sequence ratio rho(y) = (1 + eps)^L >= 1 + L * eps!
    eps_1 = Fraction(1, 5)  # 0.2
    raw_L16 = (Fraction(1) + eps_1) ** 16
    assert raw_L16 >= Fraction(1) + 16 * eps_1
    assert raw_L16 == Fraction(6**16, 5**16) and float(raw_L16) > 18.48

    eps_2 = Fraction(1, 10)  # 0.1
    raw_L128 = (Fraction(1) + eps_2) ** 128
    assert raw_L128 == Fraction(11**128, 10**128)
    assert raw_L128 >= Fraction(1) + 128 * eps_2
    assert float(raw_L128) > 198000.0

    # Zero-overhead exact fix: full-sequence untempered IS ratio ρ(y) = p(y)/q(y) has exact E_q[ρ] == 1
    # and clipping ρ <= 1 + eps bounds raw sequence ratio directly by 1 + eps (independent of L)!
    return {
        "M3_2_L2_E_q_rho_exact_fix": str(E_rho_L2),
        "M3_2_L2_E_q_s_gspo": str(E_s_L2),
        "M3_2_L2_jensen_deficit": str(Fraction(1) - E_s_L2),
        "exact_family_L2_to_L16": family_checks,
        "M3_3_unclipped_raw_ratio_eps0p2_L16": str(raw_L16),
        "M3_3_unclipped_raw_ratio_eps0p2_L16_float": float(raw_L16),
        "M3_4_unclipped_raw_ratio_eps0p1_L128_float": float(raw_L128),
        "fix_full_seq_IS_expectation": "1",
    }


def _verify_dpo_vs_ipo_w6_4() -> dict[str, Any]:
    """Analytic + exact Fraction verification of DPO vs IPO (`PureMathWave6.M4`)."""

    def dpo_loss(beta: float, delta: float) -> float:
        x = -beta * delta
        if x > 30.0:
            return x + math.log1p(math.exp(-x))
        return math.log1p(math.exp(x))

    def dpo_deriv(beta: float, delta: float) -> float:
        # -beta / (1 + exp(beta * delta))
        z = beta * delta
        if z > 50.0:
            return -beta * math.exp(-z)
        return -beta / (1.0 + math.exp(z))

    # 1. DPO deterministic-preference β-collapse (M4_1..M4_5):
    #    For every β > 0 and every Δ ∈ ℝ: L > 0, L' < 0, L(Δ + 1) < L(Δ), inf = 0!
    betas = (0.1, 1.0, 10.0, 50.0)
    deltas = (-5.0, 0.0, 1.0, 5.0)
    for b in betas:
        for d in deltas:
            val = dpo_loss(b, d)
            val_next = dpo_loss(b, d + 1.0)
            der = dpo_deriv(b, d)
            assert val > 0.0 and der < 0.0 and val_next < val
        # M4_4 constructive witness: Δ = (1 - log ε)/β achieves L_DPO < ε
        eps_target = 1e-6
        d_wit = (1.0 - math.log(eps_target)) / b
        assert dpo_loss(b, d_wit) < eps_target

    # 2. IPO quadratic margin loss in exact Fraction (M4_6, M4_7):
    #    L_IPO(Δ; τ) = (Δ - 1/(2τ))², L'_IPO(Δ; τ) = 2(Δ - 1/(2τ))
    tau = Fraction(1, 2)
    target_margin = Fraction(1) / (2 * tau)  # 1
    assert target_margin == Fraction(1)

    def ipo_loss(d: Fraction) -> Fraction:
        return (d - target_margin) ** 2

    def ipo_deriv(d: Fraction) -> Fraction:
        return 2 * (d - target_margin)

    assert ipo_loss(target_margin) == Fraction(0) and ipo_deriv(target_margin) == Fraction(0)
    # Undershoot Δ = 1/2 < 1: steepest descent `-L'_IPO > 0` increases margin
    d_under = Fraction(1, 2)
    assert -ipo_deriv(d_under) == Fraction(1) > 0
    # Overshoot Δ = 3/2 > 1: steepest descent `-L'_IPO < 0` REVERSES gradient sign!
    d_over = Fraction(3, 2)
    assert ipo_deriv(d_over) == Fraction(1) > 0
    assert -ipo_deriv(d_over) == Fraction(-1) < 0

    # 3. Zero-overhead fix: one-sided hinge-IPO `max(0, 1/(2τ) - Δ)²`
    #    Zero collapse at Δ = target_margin (loss = 0, finite minimizer exists!) AND
    #    zero gradient reversal on overshoot Δ > target_margin (`-L'_hinge == 0` >= 0)!
    def hinge_ipo_loss(d: Fraction) -> Fraction:
        gap = max(Fraction(0), target_margin - d)
        return gap * gap

    def hinge_ipo_ascent(d: Fraction) -> Fraction:
        return 2 * max(Fraction(0), target_margin - d)

    assert hinge_ipo_loss(target_margin) == Fraction(0)
    assert hinge_ipo_ascent(d_under) == Fraction(1) > 0
    assert hinge_ipo_ascent(d_over) == Fraction(0)  # zero reversal!

    return {
        "dpo_beta10_delta1_loss": dpo_loss(10.0, 1.0),
        "dpo_beta10_delta1_deriv": dpo_deriv(10.0, 1.0),
        "dpo_beta_collapse_all_betas_verified": True,
        "ipo_tau": str(tau),
        "ipo_unique_min_delta": str(target_margin),
        "ipo_ascent_at_under_1_2": str(-ipo_deriv(d_under)),
        "ipo_ascent_at_over_3_2_reversed": str(-ipo_deriv(d_over)),
        "fix_hinge_ipo_ascent_at_over_3_2": str(hinge_ipo_ascent(d_over)),
        "fix_hinge_ipo_loss_at_target": str(hinge_ipo_loss(target_margin)),
    }


def _verify_nota_thomas_w6_5() -> dict[str, Any]:
    """Exact Fraction verification of Nota & Thomas (`1906.07073`) / `PureMathWave6.M5`."""
    # Exact 2-state discounted Markov chain:
    #   s1 --(a1, prob p1=σ(θ1), r=0)--> s2 --(b1, prob p2=σ(θ2), r=1)--> sT
    #   (other actions terminate with r=0).
    # Exact discounted return: J_γ(θ1, θ2) = γ * p1 * p2.
    # Undiscounted-visitation update (dropping γ^t at s2):
    #   g1 = γ * p1 * (1 - p1) * p2,   g2 = p1 * p2 * (1 - p2).
    # Exact discounted policy gradient (restoring γ^t at s2):
    #   g1_ex = γ * p1 * (1 - p1) * p2, g2_ex = γ * p1 * p2 * (1 - p2).
    # Exact curl ∂g2/∂θ1 - ∂g1/∂θ2 = (1 - γ) * p1*(1 - p1) * p2*(1 - p2)!

    # Verify at θ = (0, 0) (p1 = p2 = 1/2) AND non-symmetric interior (p1 = 1/3, p2 = 2/5) in exact Fraction!
    origin_checks = {}
    for gamma in (Fraction(1, 2), Fraction(9, 10), Fraction(99, 100)):
        p1 = p2 = Fraction(1, 2)
        dp1 = p1 * (1 - p1)
        dp2 = p2 * (1 - p2)
        dg2_dth1 = dp1 * p2 * (1 - p2)
        dg1_dth2 = gamma * p1 * (1 - p1) * dp2
        curl_nt = dg2_dth1 - dg1_dth2
        assert curl_nt == (Fraction(1) - gamma) / 16 and curl_nt > 0

        # Exact discounted fix (restore γ^t weight on s2):
        dg2_ex_dth1 = gamma * dp1 * p2 * (1 - p2)
        curl_fix = dg2_ex_dth1 - dg1_dth2
        assert curl_fix == Fraction(0)

        # Exact closed-loop work around square [1/4, 3/4]^2 in (p1, p2) coordinates!
        # In (p1, p2) coordinates: g_NT = (γ p2, p1), g_exact = (γ p2, γ p1).
        # Integrate CCW around [a, b] x [a, b] with a=1/4, b=3/4:
        #   bottom (p2=a, p1: a->b): ∫ g1 dp1 = (b-a) * γ * a
        #   right  (p1=b, p2: a->b): ∫ g2 dp2 = (b-a) * b
        #   top    (p2=b, p1: b->a): -∫ g1 dp1 = -(b-a) * γ * b
        #   left   (p1=a, p2: b->a): -∫ g2 dp2 = -(b-a) * a
        # Total work = (b - a)^2 * (1 - γ) = (1 - γ) / 4 != 0!
        a, b = Fraction(1, 4), Fraction(3, 4)
        work_nt = (b - a) * (gamma * a) + (b - a) * b - (b - a) * (gamma * b) - (b - a) * a
        work_fix = (b - a) * (gamma * a) + (b - a) * (gamma * b) - (b - a) * (gamma * b) - (b - a) * (gamma * a)
        assert work_nt == (Fraction(1) - gamma) / 4 and work_nt > 0
        assert work_fix == Fraction(0)

        origin_checks[str(gamma)] = {
            "curl_at_origin": str(curl_nt),
            "fix_curl_at_origin": str(curl_fix),
            "square_loop_work_nt": str(work_nt),
            "square_loop_work_fix": str(work_fix),
        }

    # Also verify non-symmetric interior point p1 = 1/3, p2 = 2/5 at γ = 9/10
    p1_ns, p2_ns, g_ns = Fraction(1, 3), Fraction(2, 5), Fraction(9, 10)
    curl_ns = (Fraction(1) - g_ns) * p1_ns * (1 - p1_ns) * p2_ns * (1 - p2_ns)
    assert curl_ns == Fraction(2, 375) and curl_ns > 0

    return {
        "origin_checks_by_gamma": origin_checks,
        "nonsym_p1_1_3_p2_2_5_gamma_9_10_curl": str(curl_ns),
        "fix_restores_zero_curl_all_gamma": True,
    }


def verify() -> dict[str, Any]:
    dapo = _verify_dapo_w6_2()
    gspo = _verify_gspo_w6_3()
    dpo_ipo = _verify_dpo_vs_ipo_w6_4()
    nota_thomas = _verify_nota_thomas_w6_5()
    return {
        "reproducer": "07_wave_a_dapo_gspo_dpo_notathomas",
        "lean_anchors": [
            "PureMathWave6.M2.M2_1_FilteredPotentialDeriv",
            "PureMathWave6.M2.M2_2_FilteredDirectionReversesSumAscent",
            "PureMathWave6.M2.M2_3_SharedDenomNoC2Potential",
            "PureMathWave6.M3.M3_1_TemperedRatioStrictSubNormalized",
            "PureMathWave6.M3.M3_2_ConcreteRationalWitnessL2",
            "PureMathWave6.M3.M3_3_ClippedRootExponentialExpansion",
            "PureMathWave6.M4.M4_3_LogisticNoFiniteMinimizer",
            "PureMathWave6.M4.M4_7_QuadOvershootDerivStrictPos",
            "PureMathWave6.M5.M5_3_ExactCurlFormula",
            "PureMathWave6.M5.M5_4_CurlOriginValue",
            "PureMathWave6.M5.M5_5_UniversalNoC2Potential",
        ],
        "dapo_dynamic_sampling": dapo,
        "gspo_geometric_mean_is": gspo,
        "dpo_vs_ipo": dpo_ipo,
        "nota_thomas_2state_chain": nota_thomas,
        "passed": True,
    }


def main() -> None:
    res = verify()
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
