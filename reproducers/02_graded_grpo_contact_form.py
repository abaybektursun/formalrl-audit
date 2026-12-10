#!/usr/bin/env python3
"""Reproducer 02: Graded GRPO Contact Form (`ω ∧ dω ≠ 0`) vs Binary Exactness Miracle & Dr. GRPO Fix.

Verifies exact rational Lean 4.36 theorems (`HaloUnified.Wave4.GRPOContact`, `W4_2a`, `W4_2b`):
  1. Binary Exactness Miracle (`G = 2`, `G = 3`): exact `dω == 0` and `ω ∧ dω == 0`
     (`ω = c · ∇J` with explicit scalar potential).
  2. Universal Graded GRPO Contact Form on `Δ₃°` (`R = (0, 1, 3, 7)`):
     - At `ε = 0`: `dω = 2(dp₀∧dp₁ + dp₀∧dp₂ + dp₁∧dp₂)` and `ω ∧ dω == -2` everywhere on `Δ₃°`.
     - At `ε = 1/2`: `Pf(M_{1/2}) == 143/420` and `ω ∧ dω == -143/210` everywhere on `Δ₃°`.
     - Universal Pfaffian positivity across strictly ordered graded rewards and `ε ≥ 0`.
     - Zero-overhead fix (Dr. GRPO / Unbiased LOO, `normalize_std=False`): `dω == 0, ω ∧ dω == 0`.
  3. Graded `R = (1, 1/2, 0)`, `G = 3` curl at `softmax3(0, 0)`: exact algebraic number
     `-2√2 / 27 ≈ -0.10475656` (zero floating-point approximation via `ℚ(√2, √6)` arithmetic!).
  4. Safe-vs-Jackpot bandit (`0.49` det vs `10` w.p. `0.05`, `G = 4`): GRPO std-norm gives
     `-137.90 ‖∇J‖²` sign reversal vs Dr. GRPO/LOO exact `+1.0 ‖∇J‖²` ascent!
"""
from __future__ import annotations

import itertools
import json
import math
from fractions import Fraction
from typing import Any


def _a_grpo_eps(r1: Fraction, r2: Fraction, eps: Fraction) -> Fraction:
    """Exact G=2 GRPO std-normalized advantage ((r1 - r2)/2) / (|r1 - r2|/2 + eps)."""
    if r1 == r2:
        return Fraction(0)
    half_diff = (r1 - r2) / 2
    denom = abs(half_diff) + eps
    return half_diff / denom


def _pfaffian4(M: list[list[Fraction]]) -> Fraction:
    return M[0][1] * M[2][3] - M[0][2] * M[1][3] + M[0][3] * M[1][2]


def _pair_oneform_and_frobenius_simplex3(
    M: list[list[Fraction]], x: tuple[Fraction, Fraction, Fraction]
) -> tuple[list[Fraction], tuple[Fraction, Fraction, Fraction], Fraction]:
    """Exact Fraction 16-pair enumeration of `ω(x)`, `dω(x)`, and `ω ∧ dω` on `Δ₃°`.

    On `Δ₃°`, `p(x) = (x₀, x₁, x₂, 1 - x₀ - x₁ - x₂)`.
    Expected G=2 gradient for pairwise advantage `M[a][b]` evaluated along coordinate `e_c`:
      ω_c(x) = (1/2) ∑_{a,b} p_a p_b [ M[a][b] (∂_c p_a / p_a) + M[b][a] (∂_c p_b / p_b) ]
             = ∑_b p_b (M[c][b] - M[3][b])  (using `∂_c p_a = δ_{a,c} - δ_{a,3}`).
    We compute directly from the 16-pair rollout sum AND differentiate analytically in `Fraction`.
    """
    p = [x[0], x[1], x[2], Fraction(1) - x[0] - x[1] - x[2]]
    # dp[a][c] = ∂_{x_c} p_a
    dp = [
        [Fraction(1), Fraction(0), Fraction(0)],
        [Fraction(0), Fraction(1), Fraction(0)],
        [Fraction(0), Fraction(0), Fraction(1)],
        [Fraction(-1), Fraction(-1), Fraction(-1)],
    ]

    omega = [Fraction(0), Fraction(0), Fraction(0)]
    # jac[u][v] = ∂_{x_u} ω_v
    jac = [[Fraction(0)] * 3 for _ in range(3)]

    for a in range(4):
        for b in range(4):
            # Pair (a, b) has weight p_a p_b, and score * prob_g cancels p_g:
            # term_v = (1/2) * (M[a][b] * p_b * dp[a][v] + M[b][a] * p_a * dp[b][v])
            for v in range(3):
                omega[v] += (M[a][b] * p[b] * dp[a][v] + M[b][a] * p[a] * dp[b][v]) / 2
                for u in range(3):
                    jac[u][v] += (
                        M[a][b] * dp[b][u] * dp[a][v] + M[b][a] * dp[a][u] * dp[b][v]
                    ) / 2

    c01 = jac[0][1] - jac[1][0]
    c02 = jac[0][2] - jac[2][0]
    c12 = jac[1][2] - jac[2][1]
    c20 = -c02
    frobenius = omega[0] * c12 + omega[1] * c20 + omega[2] * c01
    return omega, (c01, c02, c12), frobenius


def _verify_binary_miracle() -> dict[str, Any]:
    """Exact Fraction verification of Binary GRPO Exactness Miracle at G=2 and G=3."""
    # G = 2 on Fin 4, R = (1, 1, 0, 0), non-uniform point x = (1/5, 1/4, 3/10)
    R_bin4 = [Fraction(1), Fraction(1), Fraction(0), Fraction(0)]
    x_test = (Fraction(1, 5), Fraction(1, 4), Fraction(3, 10))
    g2_results = {}
    for eps in (Fraction(0), Fraction(1, 2)):
        M_bin = [[_a_grpo_eps(R_bin4[i], R_bin4[j], eps) for j in range(4)] for i in range(4)]
        omega, curls, frob = _pair_oneform_and_frobenius_simplex3(M_bin, x_test)
        c_scale = Fraction(1, 2) / (Fraction(1, 2) + eps)
        # True grad J on simplex3: ∂_{x_c} J = R_c - R_3
        grad_J = [R_bin4[c] - R_bin4[3] for c in range(3)]
        assert omega == [c_scale * g for g in grad_J]
        assert curls == (Fraction(0), Fraction(0), Fraction(0))
        assert frob == Fraction(0)
        g2_results[f"eps={eps}"] = {
            "scale_c": str(c_scale),
            "omega": [str(v) for v in omega],
            "curl": [str(v) for v in curls],
            "frobenius": str(frob),
        }

    # G = 3 on Fin 3, R = (1, 0, 0), exact Fraction check over all 3^3 = 27 triples at (1/5, 3/10)!
    # Key miracle: every non-degenerate binary triple has identical variance Var = 2/9 => std = √2/3!
    R_bin3 = (Fraction(1), Fraction(0), Fraction(0))
    x2 = (Fraction(1, 5), Fraction(3, 10))
    p3 = [x2[0], x2[1], Fraction(1) - x2[0] - x2[1]]
    dp3 = [
        [Fraction(1), Fraction(0)],
        [Fraction(0), Fraction(1)],
        [Fraction(-1), Fraction(-1)],
    ]
    nondeg_vars: set[Fraction] = set()
    # Compute σ * ω (exact Fraction!) since σ = √(2/9) is constant across every non-degenerate triple!
    scaled_omega = [Fraction(0), Fraction(0)]
    scaled_jac = [[Fraction(0), Fraction(0)], [Fraction(0), Fraction(0)]]
    for tup in itertools.product(range(3), repeat=3):
        Rs = [R_bin3[a] for a in tup]
        mean_r = sum(Rs) / 3
        var_r = sum((r - mean_r) ** 2 for r in Rs) / 3
        if var_r == 0:
            continue
        nondeg_vars.add(var_r)
        for g in range(3):
            a = tup[g]
            others = [tup[k] for k in range(3) if k != g]
            p_others = p3[others[0]] * p3[others[1]]
            dp_others = [
                dp3[others[0]][u] * p3[others[1]] + p3[others[0]] * dp3[others[1]][u]
                for u in range(2)
            ]
            # (R_a - mean_r) * (dp_a / 3) * p_others
            num_adv = Rs[g] - mean_r
            for v in range(2):
                scaled_omega[v] += num_adv * p_others * dp3[a][v] / 3
                for u in range(2):
                    scaled_jac[u][v] += num_adv * dp_others[u] * dp3[a][v] / 3

    assert nondeg_vars == {Fraction(2, 9)}
    # Since σ = √2/3, ω = (3/√2) * scaled_omega = √2 * ∇J => scaled_omega == (2/3) * ∇J!
    grad_J3 = [R_bin3[0] - R_bin3[2], R_bin3[1] - R_bin3[2]]  # (1, 0)
    assert scaled_omega == [Fraction(2, 3) * g for g in grad_J3]
    curl_g3_bin = scaled_jac[0][1] - scaled_jac[1][0]
    assert curl_g3_bin == Fraction(0)

    return {
        "G2_simplex3": g2_results,
        "G3_unique_nondeg_variance": str(next(iter(nondeg_vars))),
        "G3_sigma_times_omega": [str(v) for v in scaled_omega],
        "G3_exact_curl": str(curl_g3_bin),
    }


def _verify_graded_contact_form() -> dict[str, Any]:
    """Exact Fraction verification of W4_2a Graded GRPO Contact Form & Dr. GRPO exact fix."""
    R4 = [Fraction(0), Fraction(1), Fraction(3), Fraction(7)]
    test_points = [
        (Fraction(1, 4), Fraction(1, 4), Fraction(1, 4)),
        (Fraction(1, 7), Fraction(2, 7), Fraction(3, 7)),
    ]

    # Case 1: ε = 0
    M0 = [[_a_grpo_eps(R4[i], R4[j], Fraction(0)) for j in range(4)] for i in range(4)]
    pf0 = _pfaffian4(M0)
    assert pf0 == Fraction(1)
    for x in test_points:
        om, curls, frob = _pair_oneform_and_frobenius_simplex3(M0, x)
        assert om == [Fraction(-1) - x[1] - x[2], x[0] - x[2] - Fraction(1), x[0] + x[1] - Fraction(1)]
        assert curls == (Fraction(2), Fraction(2), Fraction(2))
        assert frob == Fraction(-2)

    # Case 2: ε = 1/2
    M_half = [[_a_grpo_eps(R4[i], R4[j], Fraction(1, 2)) for j in range(4)] for i in range(4)]
    pf_half = _pfaffian4(M_half)
    assert pf_half == Fraction(143, 420)
    for x in test_points:
        _, _, frob_half = _pair_oneform_and_frobenius_simplex3(M_half, x)
        assert frob_half == Fraction(-143, 210)

    # Case 3: Universal check across extra strictly ordered rewards and ε ≥ 0
    universal_ok = True
    for R_alt in (
        [Fraction(0), Fraction(1, 10), Fraction(1, 2), Fraction(1)],
        [Fraction(-3), Fraction(0), Fraction(2), Fraction(10)],
    ):
        for eps_alt in (Fraction(0), Fraction(1, 100), Fraction(1), Fraction(5)):
            M_alt = [[_a_grpo_eps(R_alt[i], R_alt[j], eps_alt) for j in range(4)] for i in range(4)]
            _, _, frob_alt = _pair_oneform_and_frobenius_simplex3(M_alt, test_points[0])
            if not (frob_alt < 0 and frob_alt == -2 * _pfaffian4(M_alt)):
                universal_ok = False
    assert universal_ok

    # Zero-overhead exact fix: Dr. GRPO / Unbiased LOO (M_loo[i][j] = R_i - R_j)
    M_loo = [[R4[i] - R4[j] for j in range(4)] for i in range(4)]
    om_loo, curls_loo, frob_loo = _pair_oneform_and_frobenius_simplex3(M_loo, test_points[1])
    grad_J4 = [R4[c] - R4[3] for c in range(3)]
    assert om_loo == grad_J4
    assert curls_loo == (Fraction(0), Fraction(0), Fraction(0))
    assert frob_loo == Fraction(0)

    return {
        "R": [str(r) for r in R4],
        "eps0_pfaffian": str(pf0),
        "eps0_curl": ["2", "2", "2"],
        "eps0_frobenius": "-2",
        "eps_half_pfaffian": str(pf_half),
        "eps_half_frobenius": "-143/210",
        "universal_strictly_negative": universal_ok,
        "fix_dr_grpo_loo_curl": [str(c) for c in curls_loo],
        "fix_dr_grpo_loo_frobenius": str(frob_loo),
    }


def _verify_graded_g3_softmax_curl() -> dict[str, Any]:
    """Exact algebraic `ℚ(√2, √6)` verification of `R = (1, 1/2, 0)`, `G = 3` curl = `-2√2/27`."""
    R = (Fraction(1), Fraction(1, 2), Fraction(0))
    p = (Fraction(1, 3), Fraction(1, 3), Fraction(1, 3))
    S = tuple(
        tuple((Fraction(1) if a == j else Fraction(0)) - p[j] for j in range(2))
        for a in range(3)
    )

    # Represent exact numbers a + b*sqrt(2) + c*sqrt(6) as 3-tuples of Fraction.
    # For R = (1, 1/2, 0), G = 3, non-degenerate variances are strictly in {1/18, 2/9, 1/6}:
    #   1 / sqrt(1/18) = 3 * sqrt(2)
    #   1 / sqrt(2/9)  = (3/2) * sqrt(2)
    #   1 / sqrt(1/6)  = sqrt(6)
    inv_std_map: dict[Fraction, tuple[Fraction, Fraction, Fraction]] = {
        Fraction(1, 18): (Fraction(0), Fraction(3), Fraction(0)),
        Fraction(2, 9): (Fraction(0), Fraction(3, 2), Fraction(0)),
        Fraction(1, 6): (Fraction(0), Fraction(0), Fraction(1)),
    }

    # jac[i][j] in ℚ(√2, √6)
    jac = [
        [[Fraction(0), Fraction(0), Fraction(0)] for _ in range(2)]
        for _ in range(2)
    ]

    for tup in itertools.product(range(3), repeat=3):
        Rs = [R[a] for a in tup]
        mean_r = sum(Rs) / 3
        var_r = sum((r - mean_r) ** 2 for r in Rs) / 3
        if var_r == 0:
            continue
        inv_sd = inv_std_map[var_r]
        w = Fraction(1, 27)
        sum_S = [sum(S[a][i] for a in tup) for i in range(2)]
        for g in range(3):
            a = tup[g]
            num = Rs[g] - mean_r
            for j in range(2):
                for i in range(2):
                    d_term = w * num * (sum_S[i] * S[a][j] - p[j] * S[j][i]) / 3
                    for idx in range(3):
                        jac[i][j][idx] += d_term * inv_sd[idx]

    curl_alg = tuple(jac[0][1][idx] - jac[1][0][idx] for idx in range(3))
    assert curl_alg == (Fraction(0), Fraction(-2, 27), Fraction(0))
    curl_float = float(curl_alg[1]) * math.sqrt(2.0)
    assert math.isclose(curl_float, -2.0 * math.sqrt(2.0) / 27.0, rel_tol=1e-15, abs_tol=1e-16)

    return {
        "R": ["1", "1/2", "0"],
        "G": 3,
        "exact_curl_Q_sqrt2_sqrt6": [str(c) for c in curl_alg],
        "exact_symbolic": "-2*sqrt(2)/27",
        "curl_float": curl_float,
    }


def _verify_safe_vs_jackpot_bandit() -> dict[str, Any]:
    """Safe (R=0.49 det) vs Jackpot (R=10 w.p. 0.05, R=0 w.p. 0.95; EV=0.50 > 0.49), G=4."""
    # Exact 3-outcome law with p0 = 1/2
    outcomes = [
        (0, Fraction(49, 100), Fraction(1, 2)),
        (1, Fraction(10), Fraction(1, 2) * Fraction(1, 20)),
        (1, Fraction(0), Fraction(1, 2) * Fraction(19, 20)),
    ]
    # Categorical score vectors S[0] = (1/2, -1/2), S[1] = (-1/2, 1/2)
    S = {0: (Fraction(1, 2), Fraction(-1, 2)), 1: (Fraction(-1, 2), Fraction(1, 2))}
    grad_J = [
        sum(pr * r * S[a][j] for a, r, pr in outcomes) for j in range(2)
    ]
    gJ_sq = sum(g * g for g in grad_J)
    assert grad_J == [Fraction(-1, 400), Fraction(1, 400)]  # points toward Jackpot (action 1)!

    # Exact Fraction verification of Dr. GRPO / LOO fix over all 3^4 = 81 4-tuples
    F_loo = [Fraction(0), Fraction(0)]
    F_grpo = [0.0, 0.0]

    for tup in itertools.product(outcomes, repeat=4):
        w = Fraction(1)
        for o in tup:
            w *= o[2]
        Rs = [o[1] for o in tup]
        acts = [o[0] for o in tup]
        sum_r = sum(Rs)
        mean_r = sum_r / 4
        var_r = sum((r - mean_r) ** 2 for r in Rs) / 4

        # Exact LOO
        for g in range(4):
            a_loo = Rs[g] - (sum_r - Rs[g]) / 3
            for j in range(2):
                F_loo[j] += w * a_loo * S[acts[g]][j] / 4

        # GRPO std-norm
        if var_r > 0:
            sd = math.sqrt(float(var_r))
            wf = float(w)
            for g in range(4):
                a_grpo = float(Rs[g] - mean_r) / sd
                for j in range(2):
                    F_grpo[j] += wf * a_grpo * float(S[acts[g]][j]) / 4.0

    proj_loo = sum(F_loo[j] * grad_J[j] for j in range(2)) / gJ_sq
    assert proj_loo == Fraction(1, 1)

    gJf = [float(g) for g in grad_J]
    proj_grpo = (F_grpo[0] * gJf[0] + F_grpo[1] * gJf[1]) / (gJf[0] ** 2 + gJf[1] ** 2)
    assert -137.91 < proj_grpo < -137.89

    return {
        "grad_J": [str(g) for g in grad_J],
        "grpo_std_projection": proj_grpo,
        "fix_dr_grpo_loo_projection": str(proj_loo),
    }


def verify() -> dict[str, Any]:
    binary_miracle = _verify_binary_miracle()
    graded_contact = _verify_graded_contact_form()
    g3_curl = _verify_graded_g3_softmax_curl()
    jackpot = _verify_safe_vs_jackpot_bandit()
    return {
        "reproducer": "02_graded_grpo_contact_form",
        "lean_anchors": [
            "Wave4GRPOContact.W4_2a_GradedGRPOContactFormTheorem",
            "Wave4GRPOContact.W4_2a_PositiveEpsWitness",
            "Wave4GRPOContact.W4_2a_UniversalRegularizedGRPOContactTheorem",
            "Wave4GRPOContact.W4_2b_BinaryGRPO2ExactMiracle",
            "Wave4GRPOContact.W4_2b_BinaryGRPO3ExactMiracle",
        ],
        "binary_exactness_miracle": binary_miracle,
        "graded_contact_form_simplex3": graded_contact,
        "graded_g3_softmax3_curl": g3_curl,
        "safe_vs_jackpot_bandit": jackpot,
        "passed": True,
    }


def main() -> None:
    res = verify()
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
