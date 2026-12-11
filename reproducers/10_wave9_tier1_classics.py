#!/usr/bin/env python3
"""Reproducer 10: Wave 9 Tier 1 Classic RL Canon (1992-2018, `PureMathWave9.M1..M7`).

Exact rational (`fractions.Fraction`) and analytic witnesses matching every Wave 9
Lean 4.36 module (`W9_1`..`W9_7`):
  (a) REINFORCE (`Williams 1992`, `W9_1`): score-function exactness, endogenous
      length baseline bias `-beta * dE[L]/dtheta`, and Bernoulli(`1/4`) witness
      `b* = 3/4` achieving exact variance `0` vs mean baseline `b = 1/4` variance `4/3`.
  (b) NPG (`Kakade 2001` + `Thomas ICML 2014`, `W9_2`): 2x2 SPD Cauchy-Schwarz &
      exact linear reparameterization invariance vs Thomas undiscounted sign reversal
      (`J'_gamma = -1/2 < 0` vs `g_undisc = +1/2 > 0`, natural step `+1/12 > 0`).
  (c) TRPO (`1502.05477` + `Kakade-Langford 2002`, `W9_3`): finite resolvent PDL,
      TRPO Thm 1 `max_s TV^2` lower bound, Bernoulli Pinsker, and exact 2-state
      mean-KL monotonicity failure (`L_diff = +1/250`, `mean_KL < 1/16`, `eta_diff = -1/50`).
  (d) GAE (`1506.02438` + `Pardo ICML 2018`, `W9_4`): exact `lambda = 1` telescoping,
      Pardo timeout bias `-gamma^T V_true(s_T)`, and imperfect-critic sign reversal
      `gamma*(6*lambda - 4) < 0` for all `lambda < 2/3` vs true `2*gamma > 0`.
  (e) PPO (`1707.06347` + `Wang UAI 2020`, `W9_5`): 1-state `L_CLIP <= J(p) - J(p_old)`,
      universal unbounded ratio `r_1 = M >> 1 + eps`, exact 2-state performance drop
      (`L_CLIP = +1/5 > 0` vs `eta_diff = -3/10 < 0`), and rollback penalty repair.
  (f) SAC (`1801.01290`, `W9_6`): `LSE_alpha` 1-Lipschitz, finite soft Bellman
      `gamma`-contraction, exact `tanh` softplus identity `-log(1 - tanh^2 u) =
      2*(|u| + log(1 + exp(-2|u|)) - log 2)` vs naive float64 underflow to `inf`.
  (g) IMPALA / V-trace (`1802.01561`, `W9_7`): Scarf/Lo mass-loss identity
      `1 - Z = E_mu[(pi/mu - c_bar)^+]`, exact 1-step contraction modulus
      `1 - (1 - gamma) Z_min`, shifted fixed-point bias (`Z = 3/4`, `pi_bar = (2/3,1/3)`,
      bias `-1/12`), and unclipped exact recovery.
"""
from __future__ import annotations

import json
import math
from fractions import Fraction
from typing import Any


def _verify_reinforce_w9_1() -> dict[str, Any]:
    """Exact Fraction verification of `PureMathWave9.M1` (REINFORCE)."""
    # M1_1..M1_3: 2-path Bernoulli(p) with R = (1, 0), L = (4, 1), beta = 1/2
    p = Fraction(1, 4)
    s1 = Fraction(1) / p
    s0 = -Fraction(1) / (Fraction(1) - p)
    R = (Fraction(1), Fraction(0))
    L = (Fraction(4), Fraction(1))
    b_const = Fraction(7)
    beta = Fraction(1, 2)

    score_unbiased = p * s1 * R[0] + (1 - p) * s0 * R[1]
    score_const = p * s1 * (R[0] - b_const) + (1 - p) * s0 * (R[1] - b_const)
    score_len = p * s1 * (R[0] - beta * L[0]) + (1 - p) * s0 * (R[1] - beta * L[1])
    dEL_dp = L[0] - L[1]  # 3
    assert score_unbiased == Fraction(1) and score_const == Fraction(1)
    assert score_len == score_unbiased - beta * dEL_dp == Fraction(-1, 2)

    # M1_4 & M1_5: Bernoulli(1/4) variance-optimal baseline b* = 3/4 vs mean b = 1/4
    E_s2 = p * s1 * s1 + (1 - p) * s0 * s0
    E_s2_R = p * s1 * s1 * R[0] + (1 - p) * s0 * s0 * R[1]
    b_star = E_s2_R / E_s2
    var_mean = p * s1 * s1 * (R[0] - p) ** 2 + (1 - p) * s0 * s0 * (R[1] - p) ** 2 - Fraction(1)
    var_opt = p * s1 * s1 * (R[0] - b_star) ** 2 + (1 - p) * s0 * s0 * (R[1] - b_star) ** 2 - Fraction(1)
    assert E_s2 == Fraction(16, 3)
    assert b_star == Fraction(3, 4)
    assert var_mean == Fraction(4, 3)
    assert var_opt == Fraction(0)
    assert var_mean == var_opt + (p - b_star) ** 2 * E_s2

    return {
        "M1_1_unbiased_score": str(score_unbiased),
        "M1_3_endogenous_length_biased_score": str(score_len),
        "M1_5_bernoulli_b_star": str(b_star),
        "M1_5_var_mean_baseline": str(var_mean),
        "M1_5_var_optimal_baseline": str(var_opt),
    }


def _verify_npg_w9_2() -> dict[str, Any]:
    """Exact Fraction verification of `PureMathWave9.M2` (NPG & Thomas 2014)."""
    # M2_1 & M2_2: 2x2 SPD Cauchy-Schwarz & linear reparameterization invariance
    f11, f12, f22 = Fraction(2), Fraction(1), Fraction(3)
    g1, g2 = Fraction(1), Fraction(2)
    dF = f11 * f22 - f12 * f12  # 5 > 0
    nat1 = (f22 * g1 - f12 * g2) / dF  # 1/5
    nat2 = (-f12 * g1 + f11 * g2) / dF  # 3/5
    inv_quad_g = (f22 * g1 * g1 - 2 * f12 * g1 * g2 + f11 * g2 * g2) / dF
    # Equality at v = F^-1 g:
    lhs_eq = (g1 * nat1 + g2 * nat2) ** 2
    quad_nat = f11 * nat1 * nat1 + 2 * f12 * nat1 * nat2 + f22 * nat2 * nat2
    assert lhs_eq == inv_quad_g * quad_nat
    # Strict inequality at non-collinear v = (1, 0):
    assert (g1 * 1 + g2 * 0) ** 2 < inv_quad_g * f11

    # Invertible linear map A = [[1, 2], [3, 5]] (det = -1)
    a, b, c, d = Fraction(1), Fraction(2), Fraction(3), Fraction(5)
    assert a * d - b * c == Fraction(-1)
    fn11 = f11 * a * a + 2 * f12 * a * c + f22 * c * c
    fn12 = f11 * a * b + f12 * (a * d + b * c) + f22 * c * d
    fn22 = f11 * b * b + 2 * f12 * b * d + f22 * d * d
    gn1, gn2 = a * g1 + c * g2, b * g1 + d * g2
    dFn = fn11 * fn22 - fn12 * fn12
    u1 = (fn22 * gn1 - fn12 * gn2) / dFn
    u2 = (-fn12 * gn1 + fn11 * gn2) / dFn
    assert a * u1 + b * u2 == nat1 and c * u1 + d * u2 == nat2

    # M2_3 & M2_4: Thomas (ICML 2014) undiscounted NPG sign reversal
    gamma, p, r2, r0 = Fraction(1, 2), Fraction(1, 2), Fraction(4), Fraction(5, 2)
    exact_deriv = 2 * gamma * r2 * p - r0
    undisc_field = (1 + gamma) * r2 * p - r0
    info_metric = (1 + p) / (p * (1 - p))
    assert exact_deriv == Fraction(-1, 2) and exact_deriv < 0
    assert undisc_field == Fraction(1, 2) and undisc_field > 0
    assert undisc_field - exact_deriv == (1 - gamma) * r2 * p == Fraction(1)
    assert info_metric == Fraction(6)
    undisc_nat_step = undisc_field / info_metric
    exact_nat_step = exact_deriv / info_metric
    assert undisc_nat_step == Fraction(1, 12) and exact_nat_step == Fraction(-1, 12)

    # M2_5: Boundary Fisher singularity
    p_tiny = Fraction(1, 1000)
    inv_fisher_tiny = Fraction(1) / (p_tiny * (1 - p_tiny))
    assert inv_fisher_tiny == Fraction(1000000, 999) and inv_fisher_tiny > 1000

    return {
        "M2_2_nat_step": [str(nat1), str(nat2)],
        "M2_2_reparam_invariant": True,
        "M2_4_exact_discounted_deriv": str(exact_deriv),
        "M2_4_thomas_undiscounted_field": str(undisc_field),
        "M2_4_thomas_undiscounted_nat_step": str(undisc_nat_step),
        "M2_4_fix_discounted_nat_step": str(exact_nat_step),
        "M2_5_inv_fisher_at_1e_3": str(inv_fisher_tiny),
    }


def _verify_trpo_w9_3() -> dict[str, Any]:
    """Exact Fraction + analytic verification of `PureMathWave9.M3` (TRPO)."""
    # M3_1, M3_5: Concrete 2-state chain witness (s0 -> s1 w.p. p0, r=0; s1 -> term w/ r=+1 w.p. p1, -1 w.p. 1-p1)
    gamma = Fraction(1, 2)
    p0, p1 = Fraction(1, 100), Fraction(9, 10)
    q0, q1 = Fraction(1, 25), Fraction(1, 10)

    # Values & discounted occupancies under p and q
    Vp1 = 2 * p1 - 1  # 4/5
    Vp0 = gamma * p0 * Vp1  # 1/250
    Vq1 = 2 * q1 - 1  # -4/5
    Vq0 = gamma * q0 * Vq1  # -2/125

    # Exact Kakade-Langford PDL verification (M3_1)
    dq0, dq1 = Fraction(1), gamma * q0
    A_p_s0_a1 = gamma * Vp1 - Vp0
    A_p_s0_a0 = -Vp0
    A_p_s1_a1 = Fraction(1) - Vp1
    A_p_s1_a0 = Fraction(-1) - Vp1
    pdl_rhs = dq0 * (q0 * A_p_s0_a1 + (1 - q0) * A_p_s0_a0) + dq1 * (
        q1 * A_p_s1_a1 + (1 - q1) * A_p_s1_a0
    )
    eta_diff = Vq0 - Vp0
    assert pdl_rhs == eta_diff == Fraction(-1, 50)

    # First-order surrogate L_p(q) - eta(p) uses dp = (1, gamma * p0)
    dp0, dp1 = Fraction(1), gamma * p0
    L_diff = dp0 * (q0 * A_p_s0_a1 + (1 - q0) * A_p_s0_a0) + dp1 * (
        q1 * A_p_s1_a1 + (1 - q1) * A_p_s1_a0
    )
    assert L_diff == (q0 - p0) * gamma * (2 * p1 - 1) + (gamma * p0) * (q1 - p1) * 2
    assert L_diff == Fraction(1, 250) and L_diff > 0
    assert eta_diff == Fraction(-1, 50) and eta_diff < 0

    # M3_2 & M3_3: Verify TRPO Thm 1 worst-case TV^2 bound holds (does NOT fail!)
    alpha = max(abs(q0 - p0), abs(q1 - p1))  # 4/5
    eps_adv = max(abs(A_p_s0_a1), abs(A_p_s0_a0), abs(A_p_s1_a1), abs(A_p_s1_a0))  # 9/5
    trpo_penalty = (4 * eps_adv * gamma / (1 - gamma) ** 2) * alpha * alpha
    assert Vp0 + L_diff - trpo_penalty <= Vq0

    # M3_4 & M3_5: Bernoulli Pinsker & mean_KL < 1/16 while max_KL >> mean_KL
    def bern_kl(a: float, b: float) -> float:
        return a * math.log(a / b) + (1.0 - a) * math.log((1.0 - a) / (1.0 - b))

    kl0 = bern_kl(float(p0), float(q0))
    kl1 = bern_kl(float(p1), float(q1))
    assert 2.0 * float(p0 - q0) ** 2 <= kl0
    assert 2.0 * float(p1 - q1) ** 2 <= kl1
    mean_kl = (kl0 + float(gamma * p0) * kl1) / (1.0 + float(gamma * p0))
    assert mean_kl < 1.0 / 16.0

    # M3_6: max_s KL / mean_KL unbounded as low-visitation weight w -> 0+
    w_small = Fraction(1, 1000)
    max_to_mean_ratio = (1 + w_small) / w_small
    assert max_to_mean_ratio == Fraction(1001) and max_to_mean_ratio > 1000

    return {
        "M3_1_pdl_exact_match": True,
        "M3_3_trpo_thm1_max_tv_bound_valid": True,
        "M3_5_L_diff_surrogate": str(L_diff),
        "M3_5_eta_diff_true": str(eta_diff),
        "M3_5_mean_kl": mean_kl,
        "M3_5_max_kl": max(kl0, kl1),
        "M3_6_max_to_mean_ratio_at_w_1e_3": str(max_to_mean_ratio),
    }


def _verify_gae_w9_4() -> dict[str, Any]:
    """Exact Fraction verification of `PureMathWave9.M4` (GAE & Pardo timeout bias)."""
    gamma = Fraction(1, 2)
    r = (Fraction(1), Fraction(2), Fraction(0), Fraction(3))
    V_true = (Fraction(19, 8), Fraction(11, 4), Fraction(3, 2), Fraction(3), Fraction(0))
    # Verify Bellman consistency r_l + gamma * V_true[l+1] == V_true[l] for l=0..2 (with V_true[3]=3, V_true[4]=0 -> check T=3)
    T = 3
    V_true3 = (Fraction(19, 8), Fraction(11, 4), Fraction(3, 2), Fraction(3))
    for l in range(T):
        assert r[l] + gamma * V_true3[l + 1] == V_true3[l]

    V_imp = (Fraction(0), Fraction(1), Fraction(-1), Fraction(2))
    # M4_1: Telescoping at lambda = 1
    gae_lam1 = sum(gamma ** l * (r[l] + gamma * V_imp[l + 1] - V_imp[l]) for l in range(T))
    ret_tele = sum(gamma ** l * r[l] for l in range(T)) + gamma ** T * V_imp[T] - V_imp[0]
    assert gae_lam1 == ret_tele

    # M4_2: General lambda bias identity
    lam = Fraction(1, 2)
    gae_imp = sum((gamma * lam) ** l * (r[l] + gamma * V_imp[l + 1] - V_imp[l]) for l in range(T))
    gae_true = sum((gamma * lam) ** l * (r[l] + gamma * V_true3[l + 1] - V_true3[l]) for l in range(T))
    bias_rhs = sum(
        (gamma * lam) ** l * (gamma * (V_imp[l + 1] - V_true3[l + 1]) - (V_imp[l] - V_true3[l]))
        for l in range(T)
    )
    assert gae_imp - gae_true == bias_rhs

    # M4_3: Pardo (ICML 2018) exact timeout zeroing bias = -gamma^T * V_true(s_T)
    V_trunc = (V_true3[0], V_true3[1], V_true3[2], Fraction(0))
    gae_trunc = sum(gamma ** l * (r[l] + gamma * V_trunc[l + 1] - V_trunc[l]) for l in range(T))
    pardo_bias = gae_trunc - (sum(gamma ** l * r[l] for l in range(T)) + gamma ** T * V_true3[T] - V_true3[0])
    assert pardo_bias == -(gamma ** T) * V_true3[T] == Fraction(-3, 8)

    # M4_4 & M4_5: Imperfect critic sign reversal for all lambda < 2/3
    g_chain = Fraction(9, 10)
    lam_bad = Fraction(1, 2)
    gae_grad_bad = g_chain * (6 * lam_bad - 4)
    gae_grad_lam1 = g_chain * (6 * Fraction(1) - 4)
    true_grad = 2 * g_chain
    assert gae_grad_bad == Fraction(-9, 10) and gae_grad_bad < 0
    assert true_grad == Fraction(9, 5) and gae_grad_lam1 == true_grad

    return {
        "M4_1_telescoping_lam1_exact": True,
        "M4_2_general_lambda_bias_exact": True,
        "M4_3_pardo_timeout_bias": str(pardo_bias),
        "M4_5_true_grad_gamma_9_10": str(true_grad),
        "M4_5_imperfect_critic_gae_lam_1_2": str(gae_grad_bad),
        "M4_5_fix_lam_1_grad": str(gae_grad_lam1),
    }


def _verify_ppo_w9_5() -> dict[str, Any]:
    """Exact Fraction verification of `PureMathWave9.M5` (PPO & Wang UAI 2020)."""

    def clip_term(eps: Fraction, r: Fraction, A: Fraction) -> Fraction:
        c = max(Fraction(1) - eps, min(Fraction(1) + eps, r))
        return min(r * A, c * A)

    # M5_1 & M5_2: 1-state upper bound L_CLIP(p) <= J(p) - J(p_old) always!
    eps = Fraction(1, 5)
    p_old3 = (Fraction(1, 2), Fraction(1, 4), Fraction(1, 4))
    p_new3 = (Fraction(1, 5), Fraction(3, 5), Fraction(1, 5))
    R3 = (Fraction(0), Fraction(2), Fraction(5))
    J_old3 = sum(po * rk for po, rk in zip(p_old3, R3))
    J_new3 = sum(pn * rk for pn, rk in zip(p_new3, R3))
    L_1state = sum(po * clip_term(eps, pn / po, rk - J_old3) for po, pn, rk in zip(p_old3, p_new3, R3))
    assert L_1state <= J_new3 - J_old3
    assert clip_term(eps, Fraction(1), Fraction(3, 7)) == Fraction(3, 7)

    # M5_3 & M5_4: Universal unbounded ratio (Wang et al. UAI 2020)
    M = Fraction(10)
    p_old = eps / (M + eps + 1)  # 1/56
    p_M = M * p_old  # 10/56
    p_edge = (1 + eps) * p_old  # 3/140
    A1, A0 = 1 - p_old, -p_old
    L_fn = lambda q: p_old * clip_term(eps, q / p_old, A1) + (1 - p_old) * clip_term(
        eps, (1 - q) / (1 - p_old), A0
    )
    L_edge, L_M = L_fn(p_edge), L_fn(p_M)
    assert p_M / p_old == M == Fraction(10)
    assert L_edge < L_M
    # Clipped positive plateau zero derivative: clip_term(eps, 2, +1) == clip_term(eps, 10, +1) == 6/5
    assert clip_term(eps, Fraction(2), Fraction(1)) == clip_term(eps, Fraction(10), Fraction(1)) == Fraction(6, 5)

    # M5_5: Exact 2-state strict value drop (L_CLIP = +1/5 > 0 while eta_q - eta_p = -3/10 < 0!)
    gamma = Fraction(1, 2)
    p0, p1 = Fraction(1, 2), Fraction(1, 2)
    q0, q1 = Fraction(3, 5), Fraction(1, 4)
    r0, r1 = Fraction(27), Fraction(20)
    L0 = p0 * clip_term(eps, q0 / p0, r0 * (1 - p0)) + (1 - p0) * clip_term(
        eps, (1 - q0) / (1 - p0), -r0 * p0
    )
    L1 = (gamma * p0) * (
        p1 * clip_term(eps, q1 / p1, r1) + (1 - p1) * clip_term(eps, (1 - q1) / (1 - p1), -r1)
    )
    L_clip_2state = L0 + L1
    eta_p = p0 * r0 + gamma * p0 * r1 * (2 * p1 - 1)
    eta_q = q0 * r0 + gamma * q0 * r1 * (2 * q1 - 1)
    eta_drop = eta_q - eta_p
    assert L_clip_2state == Fraction(1, 5) and L_clip_2state > 0
    assert eta_drop == Fraction(-3, 10) and eta_drop < 0

    # M5_6: Rollback penalty restores upper bound (negative value at r = 10)
    kappa = Fraction(1, 2)
    rb_at_M = ((1 + eps) - kappa * (M - (1 + eps))) * A1
    assert rb_at_M < 0

    return {
        "M5_1_single_state_upper_bound_holds": True,
        "M5_3_unbounded_ratio_M": str(M),
        "M5_3_L_at_edge": str(L_edge),
        "M5_3_L_at_M": str(L_M),
        "M5_5_two_state_L_CLIP": str(L_clip_2state),
        "M5_5_two_state_eta_diff": str(eta_drop),
        "M5_6_rollback_at_M": str(rb_at_M),
    }


def _verify_sac_w9_6() -> dict[str, Any]:
    """Analytic verification of `PureMathWave9.M6` (SAC LSE contraction & tanh softplus)."""

    def lse(alpha: float, xs: tuple[float, ...]) -> float:
        m = max(xs)
        return m + alpha * math.log(sum(math.exp((x - m) / alpha) for x in xs))

    # M6_1 & M6_2: LSE 1-Lipschitz and soft Bellman gamma-contraction
    alpha, gamma = 0.5, 0.9
    Q1 = ((1.0, 2.0), (-0.5, 0.25))
    Q2 = ((1.4, 1.7), (-0.2, 0.65))
    D = max(abs(Q1[s][a] - Q2[s][a]) for s in range(2) for a in range(2))
    assert abs(D - 0.4) < 1e-15
    for s in range(2):
        assert abs(lse(alpha, Q1[s]) - lse(alpha, Q2[s])) <= D + 1e-15

    # Stochastic transition P[s][a] -> (p_s0, p_s1)
    P = (((0.7, 0.3), (0.2, 0.8)), ((0.4, 0.6), (0.9, 0.1)))
    R = ((1.0, 0.0), (0.5, 2.0))
    max_backup_diff = 0.0
    for s in range(2):
        for a in range(2):
            t1 = R[s][a] + gamma * sum(P[s][a][sp] * lse(alpha, Q1[sp]) for sp in range(2))
            t2 = R[s][a] + gamma * sum(P[s][a][sp] * lse(alpha, Q2[sp]) for sp in range(2))
            max_backup_diff = max(max_backup_diff, abs(t1 - t2))
    assert max_backup_diff <= gamma * D + 1e-15

    # M6_3, M6_4, M6_5: Exact tanh Jacobian, softplus identity, and boundary singularity
    max_softplus_err = 0.0
    for u in (-4.0, -2.0, 0.0, 2.0, 4.0):
        jac = 1.0 - math.tanh(u) ** 2
        sech2 = (1.0 / math.cosh(u)) ** 2
        assert abs(jac - sech2) < 1e-14 and jac > 0.0
        lhs = -math.log(sech2)
        rhs = 2.0 * (abs(u) + math.log1p(math.exp(-2.0 * abs(u))) - math.log(2.0))
        max_softplus_err = max(max_softplus_err, abs(lhs - rhs))
    assert max_softplus_err < 1e-13

    # Also show naive `1 - tanh(u)^2` catastrophic cancellation at u=10 and full underflow at u=25!
    u_cancel = 10.0
    naive_u10_err = abs(
        (-math.log(1.0 - math.tanh(u_cancel) ** 2))
        - 2.0 * (abs(u_cancel) + math.log1p(math.exp(-2.0 * abs(u_cancel))) - math.log(2.0))
    )
    assert naive_u10_err > 1e-9

    # At u = 25, naive 1 - tanh(u)^2 underflows to exact 0.0 in float64 while softplus is exact!
    u_big = 25.0
    naive_underflow = (1.0 - math.tanh(u_big) ** 2) == 0.0
    stable_log_det = 2.0 * (abs(u_big) + math.log1p(math.exp(-2.0 * abs(u_big))) - math.log(2.0))
    assert naive_underflow is True
    assert abs(stable_log_det - (50.0 - 2.0 * math.log(2.0))) < 1e-12

    return {
        "M6_2_D": D,
        "M6_2_max_soft_backup_diff": max_backup_diff,
        "M6_2_gamma_D_bound": gamma * D,
        "M6_4_softplus_max_err": max_softplus_err,
        "M6_5_u10_naive_cancellation_err": naive_u10_err,
        "M6_5_u25_naive_underflow_to_zero": naive_underflow,
        "M6_5_u25_stable_softplus_neg_log_det": stable_log_det,
    }


def _verify_vtrace_w9_7() -> dict[str, Any]:
    """Exact Fraction verification of `PureMathWave9.M7` (IMPALA / V-trace)."""
    # M7_1 & M7_4: Exact Scarf/Lo mass-loss identity & shifted fixed-point bias
    mu = (Fraction(1, 2), Fraction(1, 2))
    pi = (Fraction(3, 4), Fraction(1, 4))
    R = (Fraction(1), Fraction(0))
    c_bar = Fraction(1)

    w = tuple(mk * min(c_bar, pk / mk) for pk, mk in zip(pi, mu))
    Z = sum(w)
    scarf_mass_loss = sum(mk * max(pk / mk - c_bar, Fraction(0)) for pk, mk in zip(pi, mu))
    assert w == (Fraction(1, 2), Fraction(1, 4))
    assert Z == Fraction(3, 4)
    assert Fraction(1) - Z == scarf_mass_loss == Fraction(1, 4)

    pi_bar = tuple(wk / Z for wk in w)
    assert pi_bar == (Fraction(2, 3), Fraction(1, 3))
    V_true = sum(pk * rk for pk, rk in zip(pi, R))
    V_shift = sum(pbk * rk for pbk, rk in zip(pi_bar, R))
    bias = V_shift - V_true
    assert V_true == Fraction(3, 4) and V_shift == Fraction(2, 3)
    assert bias == Fraction(-1, 12)

    # M7_2 & M7_3: Exact 1-step contraction modulus 1 - (1 - gamma) * Z_min & fixed point
    gamma = Fraction(1, 2)
    # 1-state self-loop MDP: R_op(V) = V + sum_a w_a * (R_a + gamma*V - V)
    R_op = lambda V: V + sum(wk * (rk + gamma * V - V) for wk, rk in zip(w, R))
    modulus = Fraction(1) - (Fraction(1) - gamma) * Z
    assert modulus == Fraction(5, 8) and gamma < modulus < Fraction(1)
    V1, V2 = Fraction(2), Fraction(0)
    assert abs(R_op(V1) - R_op(V2)) == modulus * abs(V1 - V2)
    V_fp = V_shift / (Fraction(1) - gamma)  # (2/3)/(1/2) = 4/3
    assert R_op(V_fp) == V_fp

    # M7_5: Unclipped exact recovery when c_bar >= max(pi/mu) = 3/2
    c_unclip = Fraction(2)
    w_unclip = tuple(mk * min(c_unclip, pk / mk) for pk, mk in zip(pi, mu))
    assert w_unclip == pi and sum(w_unclip) == Fraction(1)
    V_unclip = sum(wk * rk for wk, rk in zip(w_unclip, R))
    assert V_unclip - V_true == Fraction(0)

    return {
        "M7_1_Z": str(Z),
        "M7_1_scarf_mass_loss": str(scarf_mass_loss),
        "M7_2_contraction_modulus_gamma_half": str(modulus),
        "M7_4_shifted_policy": [str(x) for x in pi_bar],
        "M7_4_shifted_bias": str(bias),
        "M7_5_unclipped_recovery_bias": str(V_unclip - V_true),
    }


def verify() -> dict[str, Any]:
    reinforce = _verify_reinforce_w9_1()
    npg = _verify_npg_w9_2()
    trpo = _verify_trpo_w9_3()
    gae = _verify_gae_w9_4()
    ppo = _verify_ppo_w9_5()
    sac = _verify_sac_w9_6()
    vtrace = _verify_vtrace_w9_7()
    return {
        "reproducer": "10_wave9_tier1_classics",
        "lean_anchors": [
            "PureMathWave9.M1.M1_3_EndogenousLengthCenterBias",
            "PureMathWave9.M1.M1_5_BernoulliOptimalVsMeanCenterWitness",
            "PureMathWave9.M2.M2_2_MetricStepLinearReparamInvariance",
            "PureMathWave9.M2.M2_4_UndiscountedNaturalStepSignReversal",
            "PureMathWave9.M3.M3_1_ResolventPerformanceDifference",
            "PureMathWave9.M3.M3_3_TrustRegionMonotonicLowerBound",
            "PureMathWave9.M3.M3_5_MeanKLBreaksMonotonicity",
            "PureMathWave9.M4.M4_3_HorizonZeroingExactBias",
            "PureMathWave9.M4.M4_5_ImperfectValueSignReversal",
            "PureMathWave9.M5.M5_3_UniversalUnboundedRatio",
            "PureMathWave9.M5.M5_5_TwoStateStrictValueDrop",
            "PureMathWave9.M5.M5_6_RollbackSlopeRestoresUpperBound",
            "PureMathWave9.M6.M6_2_SoftBackupGammaContraction",
            "PureMathWave9.M6.M6_4_TanhLogDetSoftplusIdentity",
            "PureMathWave9.M7.M7_1_TruncatedWeightMassLossIdentity",
            "PureMathWave9.M7.M7_2_OneStepTruncatedBackupContraction",
            "PureMathWave9.M7.M7_4_ShiftedFixedPointBiasWitness",
        ],
        "reinforce_williams_1992": reinforce,
        "npg_kakade_thomas": npg,
        "trpo_mean_kl": trpo,
        "gae_pardo_imperfect": gae,
        "ppo_wang_2020": ppo,
        "sac_soft_bellman_tanh": sac,
        "vtrace_impala_scarf": vtrace,
        "passed": True,
    }


def main() -> None:
    print(json.dumps(verify(), indent=2))


if __name__ == "__main__":
    main()
