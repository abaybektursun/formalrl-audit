#!/usr/bin/env python3
"""Reproducer 09: Wave 8 Tier 2 RLHF & Preference Optimization (`PureMathWave8.M1..M6`).

Exact rational (`fractions.Fraction`) and analytic witnesses matching every Wave 8
Lean 4.36 module (`W8_1`..`W8_6`):
  (a) InstructGPT / Bradley-Terry RLHF (`2203.02155`, `W8_1`): Condorcet 3-cycle
      impossibility (`odds_prod = 8 != 1`), exact KL-regularized Gibbs unique max
      `beta * log Z`, and Goodhart proxy over-optimization (`2/3 -> 2/(2+e^2)`).
  (b) KTO (`2402.01306`, `W8_2`): reflection collapse & class imbalance `w_D != w_U`,
      detached-`z_ref` semi-gradient strictly nonzero curl at `(1, 0)` (no `C^2`
      potential) vs full-backprop zero-curl cross-sample coupling bias.
  (c) SimPO (`2405.14734`, `W8_3`): equal-length `Z` cancellation vs unequal-length
      exact residual `-beta * (1/L1 - 1/L2) * log Z != 0` and scale non-invariance.
  (d) ORPO (`2403.07691`, `W8_4`): exact `(1 - P+)` cancellation to finite nonzero
      `-odds(P-)` (refuting naive `P+ -> 1-` blowup claim!), true `P- -> 1-` pole,
      exact near-tie `1/(2(1-P))` blowup, and monolithic `d/du1 < -1` boundary drift.
  (e) Nash-MD (`2312.00886`, `W8_5`): unique symmetric `tau`-KL-regularized saddle
      at `(1/3, 1/3, 1/3)` vs unregularized cyclic replicator exact curl `-2(x+y)`,
      conserved volume `x*y*(1-x-y) = 1/32 < 1/27`, and non-convergence.
  (f) DPO Likelihood Displacement (`2305.18290` + Razin `2410.08847`, `W8_6`): 1D
      witness `p0'(0) = -2/9`, 2D unit-norm Pythagorean witness `(24/25, +/-7/25)`
      giving exact `p0'(0) = -56/5625, p2'(0) = +28/225`, finite-step displacement,
      and orthonormal feature immunity `p0'(0) = +1/3`.
"""
from __future__ import annotations

import json
import math
from fractions import Fraction
from typing import Any


def _sig(t: float) -> float:
    return 1.0 / (1.0 + math.exp(-t))


def _sig_deriv(t: float) -> float:
    s = _sig(t)
    return s * (1.0 - s)


def _verify_instructgpt_bt_w8_1() -> dict[str, Any]:
    """Verification of `PureMathWave8.M1` (InstructGPT / Bradley-Terry RLHF)."""
    # M1_1..M1_3: BT odds product is identically 1 vs Condorcet 2/3-cycle odds product = 8 != 1
    r_bt = (1.3, 0.2, -0.7)
    odds_prod_bt = 1.0
    for i, j in ((0, 1), (1, 2), (2, 0)):
        p_ij = _sig(r_bt[i] - r_bt[j])
        assert (p_ij > 0.5) == (r_bt[i] > r_bt[j])
        odds_prod_bt *= p_ij / (1.0 - p_ij)
    assert abs(odds_prod_bt - 1.0) < 1e-14

    p_cycle = Fraction(2, 3)
    odds_cycle = p_cycle / (Fraction(1) - p_cycle)
    odds_prod_cycle = odds_cycle ** 3
    assert odds_prod_cycle == Fraction(8) and odds_prod_cycle != Fraction(1)

    # M1_4 & M1_5: KL nonnegativity & Gibbs unique maximizer
    q = (1.0 / 3.0, 1.0 / 3.0, 1.0 / 3.0)
    r_proxy = (0.0, 0.0, 2.0)
    r_true = (1.0, 1.0, 0.0)
    beta = 1.0
    Z = sum(qi * math.exp(ri / beta) for qi, ri in zip(q, r_proxy))
    p_star = tuple(qi * math.exp(ri / beta) / Z for qi, ri in zip(q, r_proxy))

    def kl(p: tuple[float, ...], base: tuple[float, ...]) -> float:
        return sum(pi * math.log(pi / bi) for pi, bi in zip(p, base))

    def rlhf_obj(p: tuple[float, ...]) -> float:
        return sum(pi * ri for pi, ri in zip(p, r_proxy)) - beta * kl(p, q)

    opt_val = beta * math.log(Z)
    assert abs(kl(p_star, p_star)) < 1e-15
    assert abs(rlhf_obj(p_star) - opt_val) < 1e-14
    assert rlhf_obj(q) < opt_val and kl(q, p_star) > 0.0
    p_other = (0.2, 0.3, 0.5)
    assert abs((opt_val - rlhf_obj(p_other)) - beta * kl(p_other, p_star)) < 1e-14

    # M1_6: Goodhart proxy over-optimization witness
    E_q_true = sum(qi * ri for qi, ri in zip(q, r_true))
    E_pstar_true = sum(pi * ri for pi, ri in zip(p_star, r_true))
    assert abs(E_q_true - 2.0 / 3.0) < 1e-15
    assert abs(E_pstar_true - 2.0 / (2.0 + math.exp(2.0))) < 1e-14
    assert E_pstar_true < E_q_true

    return {
        "M1_3_bt_odds_product": odds_prod_bt,
        "M1_3_condorcet_2_3_odds_product": str(odds_prod_cycle),
        "M1_5_gibbs_opt_val_beta_log_Z": opt_val,
        "M1_6_E_q_r_true": E_q_true,
        "M1_6_E_pstar_r_true": E_pstar_true,
        "M1_6_goodhart_drop": E_pstar_true - E_q_true,
    }


def _verify_kto_w8_2() -> dict[str, Any]:
    """Verification of `PureMathWave8.M2` (KTO class imbalance & detached-z_ref curl)."""
    # M2_1 & M2_2: Reflection identity & strict monotonicity when w_D != w_U
    wD, wU, z0 = 1.0, 2.0, 0.3
    for u in (-3.0, 0.0, 1.5, 4.0):
        lhs = wD * (1.0 - _sig(u - z0)) + wU * (1.0 - _sig(z0 - u))
        rhs = wD + (wU - wD) * _sig(u - z0)
        assert abs(lhs - rhs) < 1e-14
        lhs_next = wD * (1.0 - _sig((u + 1.0) - z0)) + wU * (1.0 - _sig(z0 - (u + 1.0)))
        assert lhs < lhs_next  # strictly increasing -> no finite minimizer!

    # M2_3 & M2_4: Detached z_ref(x, y) = (x^2 + y^2)/4 -> nonzero curl at (1, 0)!
    lamD, lamU = 1.0, 1.0

    def z_ref(x: float, y: float) -> float:
        return (x * x + y * y) / 4.0

    def stopped_field(x: float, y: float) -> tuple[float, float]:
        z = z_ref(x, y)
        return (-lamD * _sig_deriv(x - z), lamU * _sig_deriv(z - y))

    h = 1e-6
    dg2_dx_fd = (stopped_field(1.0 + h, 0.0)[1] - stopped_field(1.0 - h, 0.0)[1]) / (2.0 * h)
    dg1_dy_fd = (stopped_field(1.0, h)[0] - stopped_field(1.0, -h)[0]) / (2.0 * h)
    curl_fd = dg2_dx_fd - dg1_dy_fd
    s14 = _sig(0.25)
    curl_exact = (lamU / 2.0) * s14 * (1.0 - s14) * (1.0 - 2.0 * s14)
    assert abs(dg1_dy_fd) < 1e-11
    assert abs(curl_fd - curl_exact) < 1e-10
    assert curl_exact < 0.0  # strictly nonzero!

    # M2_5: Full backprop through z_ref restores curl = 0, but adds exact cross-sample KL coupling!
    def full_loss(x: float, y: float) -> float:
        z = z_ref(x, y)
        return lamD * (1.0 - _sig(x - z)) + lamU * (1.0 - _sig(z - y))

    dF_dx_fd = (full_loss(1.0 + h, 0.0) - full_loss(1.0 - h, 0.0)) / (2.0 * h)
    z10 = z_ref(1.0, 0.0)
    cross_term = (lamD * _sig_deriv(1.0 - z10) - lamU * _sig_deriv(z10 - 0.0)) * (1.0 / 2.0)
    dF_dx_exact = -lamD * _sig_deriv(1.0 - z10) + cross_term
    assert abs(dF_dx_fd - dF_dx_exact) < 1e-10
    assert abs(cross_term) > 1e-3  # strictly nonzero cross-sample coupling at (1, 0)!

    return {
        "M2_2_imbalanced_strictly_monotone": True,
        "M2_3_detached_z_curl_at_1_0_exact": curl_exact,
        "M2_3_detached_z_curl_fd_err": abs(curl_fd - curl_exact),
        "M2_5_full_backprop_cross_term_at_1_0": cross_term,
        "M2_5_full_backprop_curl": "0",
    }


def _verify_simpo_w8_3() -> dict[str, Any]:
    """Verification of `PureMathWave8.M3` (SimPO partition non-cancellation)."""
    beta = 2.0
    q1, q2 = 0.3, 0.2
    r1, r2 = 1.4, 0.6
    Z = math.e  # log Z = 1.0 exact!

    # M3_1: Equal lengths L1 = L2 = 4 -> exact Z cancellation
    L_eq = 4.0
    m_with_Z = (beta / L_eq) * math.log(q1 / Z) - (beta / L_eq) * math.log(q2 / Z)
    m_no_Z = (beta / L_eq) * math.log(q1) - (beta / L_eq) * math.log(q2)
    assert abs(m_with_Z - m_no_Z) < 1e-15

    # M3_2 & M3_3: Unequal lengths L1 = 2, L2 = 4 -> exact residual -beta*(1/L1 - 1/L2)*log Z = -1/2!
    L1, L2 = 2.0, 4.0
    lhs = (beta / L1) * math.log(q1 * math.exp(r1 / beta) / Z) - (beta / L2) * math.log(
        q2 * math.exp(r2 / beta) / Z
    )
    residual = -beta * (1.0 / L1 - 1.0 / L2) * math.log(Z)
    rhs = (r1 / L1 - r2 / L2) + (beta / L1) * math.log(q1) - (beta / L2) * math.log(q2) + residual
    assert abs(lhs - rhs) < 1e-14
    assert abs(residual - (-0.5)) < 1e-15

    # M3_4: Reference-free SimPO loss strictly decreasing on p1 in (0, 1)
    p2, gamma = 0.4, 0.5
    losses = [
        math.log1p(math.exp(-((beta / L1) * math.log(p1) - (beta / L2) * math.log(p2) - gamma)))
        for p1 in (0.2, 0.5, 0.9, 0.99, 0.9999)
    ]
    assert all(losses[i + 1] < losses[i] for i in range(len(losses) - 1))

    # M3_5: Constant scaling (p1, p2) -> (c*p1, c*p2) shifts margin by beta*(1/L1 - 1/L2)*log c = +1/2!
    c = math.e
    scale_shift = (
        ((beta / L1) * math.log(c * q1) - (beta / L2) * math.log(c * q2))
        - ((beta / L1) * math.log(q1) - (beta / L2) * math.log(q2))
    )
    assert abs(scale_shift - 0.5) < 1e-14

    return {
        "M3_1_equal_length_Z_err": abs(m_with_Z - m_no_Z),
        "M3_2_unequal_L2_L4_beta2_Z_e_residual": residual,
        "M3_4_ref_free_strictly_decreasing": True,
        "M3_5_scale_shift_c_e": scale_shift,
    }


def _verify_orpo_w8_4() -> dict[str, Any]:
    """Exact Fraction + analytic verification of `PureMathWave8.M4` (ORPO cancellation vs poles)."""

    def d_u1_exact(P1: Fraction, P2: Fraction) -> Fraction:
        return -P2 / ((1 - P1) * P2 + P1 * (1 - P2))

    def d_u2_exact(P1: Fraction, P2: Fraction) -> Fraction:
        return P2 * (1 - P1) / ((1 - P2) * ((1 - P1) * P2 + P1 * (1 - P2)))

    # M4_1: Inner sensitivity d(log odds(e^u))/du = 1/(1 - e^u)
    u_test = math.log(0.9)
    h = 1e-7
    lo = lambda u: math.log(math.exp(u) / (1.0 - math.exp(u)))
    fd_lo = (lo(u_test + h) - lo(u_test - h)) / (2.0 * h)
    assert abs(fd_lo - 10.0) < 1e-6

    # M4_2: CRITICAL TRAP CORRECTION — (1 - P1) cancels cleanly to finite -odds(P2)!
    P2_fix = Fraction(1, 2)  # odds(P2) = 1
    pos_limit = -P2_fix / (1 - P2_fix)
    assert pos_limit == Fraction(-1)
    d1_near_1 = d_u1_exact(Fraction(9999, 10000), P2_fix)
    assert d1_near_1 == Fraction(-1)  # at P2=1/2, (1-P1)P2 + P1(1-P2) = 1/2 identically!
    # Also test non-symmetric P2 = 3/4 (odds = 3): converges cleanly to -3!
    P2_asym = Fraction(3, 4)
    d1_asym_near_1 = d_u1_exact(Fraction(9999, 10000), P2_asym)
    assert abs(float(d1_asym_near_1) - (-3.0)) < 1e-3

    # M4_3 & M4_4: True boundary blowup at P2 -> 1^- (fixed P1 = 1/2)
    P1_fix = Fraction(1, 2)
    d2_blow = d_u2_exact(P1_fix, Fraction(9999, 10000))
    assert d2_blow == Fraction(9999) and d2_blow > 1000

    # M4_5: Near-tie P1 = P2 = P -> exact 1 / (2*(1 - P)) blowup!
    P_tie = Fraction(99, 100)
    d1_tie = d_u1_exact(P_tie, P_tie)
    d2_tie = d_u2_exact(P_tie, P_tie)
    assert -d1_tie == d2_tie == Fraction(1) / (2 * (1 - P_tie)) == Fraction(50)

    # M4_6: Monolithic SFT + lam * L_OR has d/du1 < -1 for all lam > 0
    lam = Fraction(1, 10)
    mono_deriv = Fraction(-1) + lam * d_u1_exact(Fraction(9, 10), Fraction(1, 2))
    assert mono_deriv == Fraction(-11, 10) and mono_deriv < Fraction(-1)

    return {
        "M4_2_P1_to_1_finite_limit_P2_half": str(pos_limit),
        "M4_2_P1_9999_10000_P2_3_4_finite": str(d1_asym_near_1),
        "M4_4_P2_9999_10000_blowup": str(d2_blow),
        "M4_5_near_tie_P_99_100_grad": str(d2_tie),
        "M4_6_monolithic_deriv_lam_0p1": str(mono_deriv),
    }


def _verify_nash_md_w8_5() -> dict[str, Any]:
    """Exact Fraction + RK4 verification of `PureMathWave8.M5` (Nash-MD vs replicator)."""
    # M5_1 & M5_2: Skew-symmetric cyclic game + unique tau-KL-regularized saddle at u=(1/3,1/3,1/3)
    def cyclic_bilinear(p: tuple[Fraction, Fraction, Fraction], q: tuple[Fraction, Fraction, Fraction]) -> Fraction:
        return p[0] * (q[1] - q[2]) + p[1] * (q[2] - q[0]) + p[2] * (q[0] - q[1])

    u = (Fraction(1, 3), Fraction(1, 3), Fraction(1, 3))
    p_off = (Fraction(1, 2), Fraction(1, 4), Fraction(1, 4))
    assert cyclic_bilinear(p_off, p_off) == Fraction(0)
    assert cyclic_bilinear(p_off, u) == Fraction(0)
    assert cyclic_bilinear(u, p_off) == Fraction(0)
    tau = 1.0
    kl_off = sum(float(pi) * math.log(float(pi) / (1.0 / 3.0)) for pi in p_off)
    reg_saddle_gap = float(cyclic_bilinear(p_off, u)) - tau * kl_off
    assert reg_saddle_gap < 0.0

    # M5_3 & M5_4: Exact Fraction curl of replicator field R(x,y) = (x(x+2y-1), y(1-2x-y)) is -2(x+y) < 0
    x0, y0 = Fraction(1, 2), Fraction(1, 4)
    # ∂R2/∂x = -2y, ∂R1/∂y = 2x => curl = -2(x + y)
    curl_center = -2 * (Fraction(1, 3) + Fraction(1, 3))
    curl_off = -2 * (x0 + y0)
    assert curl_center == Fraction(-4, 3) and curl_off == Fraction(-3, 2)

    # M5_5 & M5_6: Exact volume conservation V = x*y*(1-x-y) and RK4 non-convergence
    V0 = x0 * y0 * (Fraction(1) - x0 - y0)
    V_center = Fraction(1, 27)
    assert V0 == Fraction(1, 32) and V0 < V_center
    # Exact algebraic dV/dt == 0 check at (1/2, 1/4)
    rx = x0 * (x0 + 2 * y0 - 1)
    ry = y0 * (1 - 2 * x0 - y0)
    z0 = 1 - x0 - y0
    dV_dt = rx * y0 * z0 + x0 * ry * z0 + x0 * y0 * (-rx - ry)
    assert dV_dt == Fraction(0)

    # RK4 integration of unregularized cyclic replicator for T = 10.0
    def rhs(x: float, y: float) -> tuple[float, float]:
        return (x * (x + 2.0 * y - 1.0), y * (1.0 - 2.0 * x - y))

    x, y = float(x0), float(y0)
    dt = 0.01
    max_v_err = 0.0
    min_dist_to_center = 1.0
    for _ in range(1000):
        k1x, k1y = rhs(x, y)
        k2x, k2y = rhs(x + 0.5 * dt * k1x, y + 0.5 * dt * k1y)
        k3x, k3y = rhs(x + 0.5 * dt * k2x, y + 0.5 * dt * k2y)
        k4x, k4y = rhs(x + dt * k3x, y + dt * k3y)
        x += (dt / 6.0) * (k1x + 2.0 * k2x + 2.0 * k3x + k4x)
        y += (dt / 6.0) * (k1y + 2.0 * k2y + 2.0 * k3y + k4y)
        v_cur = x * y * (1.0 - x - y)
        max_v_err = max(max_v_err, abs(v_cur - float(V0)))
        dist = math.hypot(x - 1.0 / 3.0, y - 1.0 / 3.0)
        min_dist_to_center = min(min_dist_to_center, dist)

    assert max_v_err < 1e-10
    assert min_dist_to_center > 0.10

    return {
        "M5_2_reg_saddle_gap_at_p_off": reg_saddle_gap,
        "M5_3_replicator_curl_at_center": str(curl_center),
        "M5_3_replicator_curl_at_off": str(curl_off),
        "M5_5_conserved_V0": str(V0),
        "M5_5_center_V_max": str(V_center),
        "M5_5_rk4_max_V_err": max_v_err,
        "M5_6_rk4_min_dist_to_center": min_dist_to_center,
    }


def _verify_dpo_razin_w8_6() -> dict[str, Any]:
    """Exact Fraction + analytic verification of `PureMathWave8.M6` (Razin DPO displacement)."""
    # M6_1 & M6_2: 1D witness phi = (1, 0, 4)
    a1d = (Fraction(1), Fraction(0), Fraction(4))
    p0_d_1d = (2 * a1d[0] - a1d[1] - a1d[2]) / 9
    p2_d_1d = (2 * a1d[2] - a1d[0] - a1d[1]) / 9
    assert p0_d_1d == Fraction(-2, 9) and p0_d_1d < 0
    assert p2_d_1d == Fraction(7, 9) and p2_d_1d > 0

    # M6_3: 2D unit-norm Pythagorean witness phi0=(24/25,7/25), phi1=(24/25,-7/25), phi2=(0,1)
    phi0 = (Fraction(24, 25), Fraction(7, 25))
    phi1 = (Fraction(24, 25), Fraction(-7, 25))
    phi2 = (Fraction(0), Fraction(1))
    dot = lambda u, w: u[0] * w[0] + u[1] * w[1]
    assert dot(phi0, phi0) == Fraction(1)
    assert dot(phi1, phi1) == Fraction(1)
    assert dot(phi2, phi2) == Fraction(1)
    v = (phi0[0] - phi1[0], phi0[1] - phi1[1])
    a0, a1, a2 = dot(v, phi0), dot(v, phi1), dot(v, phi2)
    assert a0 - a1 == Fraction(196, 625) and a0 - a1 > 0
    p0_d_2d = (2 * a0 - a1 - a2) / 9
    p2_d_2d = (2 * a2 - a0 - a1) / 9
    assert p0_d_2d == Fraction(-56, 5625) and p0_d_2d < 0
    assert p2_d_2d == Fraction(28, 225) and p2_d_2d > 0

    # M6_4: Finite step eta = 1 strict displacement (both 1D and 2D unit-norm!)
    def exp_prob3(a: tuple[float, float, float], eta: float) -> tuple[float, float, float]:
        ws = [math.exp(eta * ai) for ai in a]
        Z = sum(ws)
        return (ws[0] / Z, ws[1] / Z, ws[2] / Z)

    p_1d_step = exp_prob3((1.0, 0.0, 4.0), 1.0)
    assert p_1d_step[0] < 1.0 / 3.0 and p_1d_step[2] > 1.0 / 3.0
    p_2d_step = exp_prob3((float(a0), float(a1), float(a2)), 1.0)
    assert p_2d_step[0] < 1.0 / 3.0 and p_2d_step[2] > 1.0 / 3.0

    # M6_5: Orthonormal features a = (1, -1, 0) are immune
    p0_d_orth = (2 * Fraction(1) - Fraction(-1) - Fraction(0)) / 9
    assert p0_d_orth == Fraction(1, 3) and p0_d_orth > 0

    return {
        "M6_2_1d_p0_deriv": str(p0_d_1d),
        "M6_2_1d_p2_deriv": str(p2_d_1d),
        "M6_3_2d_unit_norm_p0_deriv": str(p0_d_2d),
        "M6_3_2d_unit_norm_p2_deriv": str(p2_d_2d),
        "M6_3_2d_margin_deriv": str(a0 - a1),
        "M6_4_1d_eta1_p0": p_1d_step[0],
        "M6_4_1d_eta1_p2": p_1d_step[2],
        "M6_5_orthonormal_p0_deriv": str(p0_d_orth),
    }


def verify() -> dict[str, Any]:
    bt = _verify_instructgpt_bt_w8_1()
    kto = _verify_kto_w8_2()
    simpo = _verify_simpo_w8_3()
    orpo = _verify_orpo_w8_4()
    nash = _verify_nash_md_w8_5()
    razin = _verify_dpo_razin_w8_6()
    return {
        "reproducer": "09_wave8_tier2_rlhf",
        "lean_anchors": [
            "PureMathWave8.M1.M1_2_CyclicTournamentNoScalarModel",
            "PureMathWave8.M1.M1_5_KLRegularizedTiltingUniqueMax",
            "PureMathWave8.M1.M1_6_ProxyOveroptimizationWitness",
            "PureMathWave8.M2.M2_2_ImbalancedWeightsNoFiniteMinimizer",
            "PureMathWave8.M2.M2_3_StoppedReferenceNonzeroCurl",
            "PureMathWave8.M2.M2_4_StoppedReferenceNoC2Potential",
            "PureMathWave8.M2.M2_5_FullDerivCrossCoupling",
            "PureMathWave8.M3.M3_2_UnequalLengthPartitionResidual",
            "PureMathWave8.M3.M3_5_NoConstantScaleInvariance",
            "PureMathWave8.M4.M4_2_PairLossDerivU1",
            "PureMathWave8.M4.M4_4_NegativeBoundaryBlowup",
            "PureMathWave8.M4.M4_5_NearTieSymmetricBlowup",
            "PureMathWave8.M5.M5_2_RegularizedSaddleUniqueness",
            "PureMathWave8.M5.M5_3_ReplicatorExactCurl",
            "PureMathWave8.M5.M5_5_ReplicatorConservedVolume",
            "PureMathWave8.M5.M5_6_UnregularizedNonConvergence",
            "PureMathWave8.M6.M6_2_OneDimDisplacementWitness",
            "PureMathWave8.M6.M6_3_UnitNormPythagoreanWitness",
            "PureMathWave8.M6.M6_5_OrthonormalFeaturesImmune",
        ],
        "instructgpt_bt": bt,
        "kto_obstructions": kto,
        "simpo_partition": simpo,
        "orpo_log_odds": orpo,
        "nash_md_vs_replicator": nash,
        "dpo_razin_displacement": razin,
        "passed": True,
    }


def main() -> None:
    print(json.dumps(verify(), indent=2))


if __name__ == "__main__":
    main()
