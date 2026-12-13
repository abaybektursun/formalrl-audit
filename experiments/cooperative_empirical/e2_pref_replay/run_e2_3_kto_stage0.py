#!/usr/bin/env python3
"""Track E2.3 Stage-0 ($0 Local CPU) — KTO (`TRL` / `HALOs`): Theorem 4.3, Exact 4-Regime 7p-3 Clamp Boundary & Reference-Stabilized KTO.

Cooperative Theory-Meets-Practice Verification Suite for KTO (Ethayarajh et al., ICML 2024, `arXiv:2402.01306`):

1. POSITIVE COMPANION VERIFICATION (Led Up Front — What Survives Cleanly in KTO):
   - Universal Majority Preference (q* > 1/2, 2-line proof): for ALL beta > 0, rho in (0,1), p > 1/2, lam > 0,
     mirror step q < 1/2 => L(1-q) < L(q) termwise, AND exact SymPy midpoint slope F'(1/2) = 4*beta*sig'(beta*c/2) > 0,
     so every global minimizer of literal Eq. (7) still strictly prefers the majority output (q* in (1/2, 1]).
   - Practical Clamped Estimator Monotonicity at lam_D = lam_U: exact 2-line monotonicity verification for fixed
     dataset mixture mu in [0, 1] across both unclamped and clamped regimes.
   - Stop-Gradient Vindication (3-Output Unlabeled-Mass Check): on beta=0.1, rho=(1e-12, 1/2, 1/2-1e-12),
     literal un-detached Eq. (7) dumps ~95.8% mass onto unlabeled y_c, whereas stop-gradient KTO cleanly
     drives pi(y_a) -> 1 (>0.99), proving stop-gradient is a protective engineering feature!

2. ICML THEOREM 4.3 DIAGNOSIS, CRITICAL beta_c ~ 0.9158 & beta-MONOTONICITY:
   - Exact rational witness (beta=2, rho=1/5, p=2/3, lam=1): DPO hypothesis 2/75 < 16/75 holds, yet
     L_KTO(1/2) = 4/5 < 5/6 = L_KTO(1^-).
   - Exact universal failure threshold beta_c = 0.91578109... (leading-order 4e/(1+4e) = 0.915776): for every
     beta >= beta_c, sup F > 3/2 holds for EVERY rho < 1/2 (c*(beta) = 0).
   - Monotone skew boundary c*(beta) across beta in {0.1, 0.25, 0.5, 0.75, 0.9158, 1.0, 2.0} (at beta=0.1,
     c* ~ 21.81 nats) and large-c coin-flip asymptotic q* = 1/2 + 2/(beta*c^2) + o(c^-2) -> 1/2.

3. EXACT 4-REGIME v_L / KL-REFERENCE CLAMP BOUNDARY (kappa = lam_D/lam_U = 4/3, p > 3/7 & 7p-3):
   - Exact desirability calibration: c_a = 1 - (7/3)*p < 0 <=> p > 3/7; c_b = (7/3)*p - 4/3 < 0 <=> p < 4/7;
     unclamped zero q* = 7p - 3 in (0, 1) holds ONLY on p in (3/7, 4/7) AND inside unclamped domain (rho, 1-rho)!
   - Exact verification of all 4 regimes (Plan §E2.3):
     * Regime 1 (Unclamped exact 7p-3):       beta=0.1, rho=0.10, p=0.54 => q* = 0.7800 exact (clamp inactive).
     * Regime 2 (Clamped shifted interior):   beta=0.1, rho=0.05, p=0.57 => q* = 0.9903 != 0.99 (clamp active).
     * Regime 3 (Clamped deterministic q*=1): beta=1.0, rho=0.40, p=14/25 => SymPy exact proof that
       f_prod(q) = q(1-q) * 8*(25q^2 - 95q + 73) / (3*(5q-8)^2*(5q+2)^2) > 0 on (0,1) => unique q* = 1.0000!
     * Regime 4 (Bistable, beta > 1):         beta=2.0, rho=0.10, p=0.54 => both 0.7800 & 1.0000 stable,
       separated by exact unstable separatrix q_sep = 0.9690!
   - Exact v_L calibration boundary verification at p <= 3/7 vs p in (3/7, 4/7) vs p >= 4/7.

4. EMPIRICAL z_ref BATCH-KL ESTIMATOR BIAS & DETACHED CURL VS. COOPERATIVE LOO / FROZEN-REF:
   - Measures small-batch clamp Jensen bias E[max(0, mean(r))] - z_true and self-inclusion bias (shrinking
     margin by (B-1)/B) across B in {4, 8, 16, 32, 64} vs. 100% unbiased LOO detached z_{0,-i}.
   - Reproduces exact nonzero detached curl at (1, 0) vs. exact zero curl (curl == 0) of Frozen-Ref-z0.

5. MULTI-SEED NEURAL MLP / SHARED-PARAMETER PREFERENCE OPTIMIZATION SWEEP (PyTorch CPU):
   - 64 prompts (32 in --smoke), sequence skew c ~ U[2, 10] nats, started strictly from pi_ref,
     sweeping beta in {0.1, 0.5, 1.0} across 5 arms:
     * Arm A: `arm_a_official_batch_clamped` (Official TRL/HALOs batch clamped stop-grad z_0)
     * Arm B: `arm_b_literal_full_backprop_eq7` (Literal full-backprop Eq. 7 — collapses at beta >= 0.5!)
     * Arm C: `arm_c_cooperative_ema_z0` (Cooperative EMA-z0, gamma=0.95 — cuts Std(z_0) ~2x!)
     * Arm D: `arm_d_cooperative_frozen_ref_z0` (Cooperative Frozen-Ref-z0, R=50 — exact gradient flow & KL efficiency!)
     * Arm E: `arm_e_cooperative_loo_detached_z0` (Cooperative LOO-Detached-z0 — zero self-inclusion bias + smooth!)

Modes:
  --smoke  : Fast verification (<5s on local CPU).
  --stage0 : Full multi-seed Stage-0 reproducible verification (default).

Writes atomic JSON receipt to `<out-dir>/e2_3_kto_stage0_results.json`.
"""
from __future__ import annotations

import argparse
from fractions import Fraction
import json
import math
import os
from pathlib import Path
import time
from typing import Any

import numpy as np
from scipy.optimize import brentq, minimize_scalar
import sympy as sp
import torch
import torch.nn as nn
import torch.nn.functional as F


DEFAULT_OUT_DIR = (
    Path(__file__).resolve().parents[1] / "results" / "e2_pref_replay"
)


def atomic_write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with tmp.open("w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)
    os.replace(tmp, path)


def _sig(x: float | np.ndarray) -> float | np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(x, -60.0, 60.0)))


def _sig_p(x: float | np.ndarray) -> float | np.ndarray:
    s = _sig(x)
    return s * (1.0 - s)


def kto_delta(q: float, rho: float) -> float:
    return math.log(q / (1.0 - q)) - math.log(rho / (1.0 - rho))


def kto_F(beta: float, rho: float, q: float) -> float:
    d = kto_delta(q, rho)
    return float(_sig(beta * (1.0 - q) * d) + _sig(beta * q * d))


def kto_loss_eq7(beta: float, rho: float, p: float, lam: float, q: float) -> float:
    return lam * (2.0 * p - (2.0 * p - 1.0) * kto_F(beta, rho, q))


# =============================================================================
# 1. Part 1: Positive Companion — Universal q* > 1/2, Practical Monotonicity & Stop-Grad
# =============================================================================

def verify_positive_companion() -> dict[str, Any]:
    """Verify the 3 core positive results that survive cleanly in KTO."""
    # 1a. SymPy exact midpoint derivative F'(1/2) = 4*beta*sig'(beta*c/2) > 0
    beta_s, c_s, q_s = sp.symbols("beta c q", positive=True)
    sig_s = lambda z: 1 / (1 + sp.exp(-z))
    Delta_s = sp.log(q_s / (1 - q_s)) + c_s
    F_s = sig_s(beta_s * (1 - q_s) * Delta_s) + sig_s(beta_s * q_s * Delta_s)
    dF_dq_half = sp.simplify(sp.diff(F_s, q_s).subs(q_s, sp.Rational(1, 2)))
    sig_prime_half = sp.exp(-beta_s * c_s / 2) / (1 + sp.exp(-beta_s * c_s / 2)) ** 2
    expected_slope = 4 * beta_s * sig_prime_half
    assert sp.simplify(dF_dq_half - expected_slope) == 0, (
        f"Midpoint slope mismatch: {dF_dq_half} vs {expected_slope}"
    )

    # 1b. Dense grid check of mirror inequality L(1-q) < L(q) for q in (0, 1/2) & q* > 1/2
    min_mirror_gain = 1e9
    for beta in (0.1, 0.5, 1.0, 2.0, 5.0):
        for rho in (0.01, 0.1, 0.2, 0.45):
            for p in (0.55, 0.67, 0.90):
                for q in (0.05, 0.2, 0.45):
                    gain = kto_loss_eq7(beta, rho, p, 1.0, q) - kto_loss_eq7(beta, rho, p, 1.0, 1.0 - q)
                    min_mirror_gain = min(min_mirror_gain, gain)
                    assert gain > 0.0

    # 1c. Practical clamped estimator monotonicity at lam_D = lam_U (fixed dataset mixture mu in [0, 1])
    #     L_prac(q) = p*(1 - sig(u_a)) + (1-p)*(1 - sig(-u_a)) + (1-p)*(1 - sig(u_b)) + p*(1 - sig(-u_b))
    #               = 2*p - (2*p - 1)*(sig(u_a) + sig(-u_b))
    #     where u_a = beta*(r_a - z0), -u_b = beta*(z0 - r_b), z0 = max(0, mu*r_a + (1-mu)*r_b).
    monotone_violations = 0
    for beta in (0.1, 0.5, 1.0, 2.0):
        for rho in (0.02, 0.2, 0.45):
            for mu in (0.0, 0.25, 0.5, 0.75, 1.0):
                qs = np.linspace(0.01, 0.99, 100)
                vals = []
                for q in qs:
                    ra = math.log(q / rho)
                    rb = math.log((1.0 - q) / (1.0 - rho))
                    z0 = max(0.0, mu * ra + (1.0 - mu) * rb)
                    vals.append(float(_sig(beta * (ra - z0)) + _sig(beta * (z0 - rb))))
                if any(vals[i + 1] < vals[i] - 1e-12 for i in range(len(vals) - 1)):
                    monotone_violations += 1
    assert monotone_violations == 0

    # 1d. Stop-Gradient Vindication (3-output unlabeled y_c check at beta=0.1, rho=(1e-12, 0.5, 0.5-1e-12), p=2/3):
    #     Literal Eq. (7) dumps ~95.8% mass on unlabeled y_c, while actual stop-gradient KTO drives pi(y_a) -> 1!
    beta_3 = 0.1
    rho_3 = np.array([1e-12, 0.5, 0.5 - 1e-12], dtype=np.float64)
    p_3 = 2.0 / 3.0

    # Optimize literal Eq. (7) on 3-simplex via softmax logits
    th_lit = torch.tensor(np.log(rho_3), dtype=torch.float64, requires_grad=True)
    opt_lit = torch.optim.Adam([th_lit], lr=0.2)
    log_rho_t = torch.tensor(np.log(rho_3), dtype=torch.float64)
    for _ in range(800):
        opt_lit.zero_grad()
        log_pi = F.log_softmax(th_lit, dim=0)
        pi = torch.exp(log_pi)
        r = log_pi - log_rho_t
        z0 = torch.sum(pi * r)  # exact KL attached!
        ua = beta_3 * (r[0] - z0)
        ub = beta_3 * (r[1] - z0)
        # Unlabeled y_c (index 2) does not appear in data loss, only inside z0!
        loss_lit = (
            p_3 * (1.0 - torch.sigmoid(ua))
            + (1.0 - p_3) * (1.0 - torch.sigmoid(-ua))
            + (1.0 - p_3) * (1.0 - torch.sigmoid(ub))
            + p_3 * (1.0 - torch.sigmoid(-ub))
        )
        loss_lit.backward()
        opt_lit.step()
    pi_lit_3 = F.softmax(th_lit, dim=0).detach().numpy()

    # Run actual stop-gradient KTO from exact pi_ref (rho_3)
    th_sg = torch.tensor(np.log(rho_3), dtype=torch.float64, requires_grad=True)
    opt_sg = torch.optim.Adam([th_sg], lr=0.2)
    for _ in range(800):
        opt_sg.zero_grad()
        log_pi = F.log_softmax(th_sg, dim=0)
        pi = torch.exp(log_pi)
        r = log_pi - log_rho_t
        z0 = torch.sum(pi * r).detach()  # STOP-GRADIENT!
        ua = beta_3 * (r[0] - z0)
        ub = beta_3 * (r[1] - z0)
        loss_sg = (
            p_3 * (1.0 - torch.sigmoid(ua))
            + (1.0 - p_3) * (1.0 - torch.sigmoid(-ua))
            + (1.0 - p_3) * (1.0 - torch.sigmoid(ub))
            + p_3 * (1.0 - torch.sigmoid(-ub))
        )
        loss_sg.backward()
        opt_sg.step()
    pi_sg_3 = F.softmax(th_sg, dim=0).detach().numpy()

    assert pi_lit_3[2] > 0.90, f"Expected literal Eq.(7) to dump >90% on unlabeled y_c, got {pi_lit_3}"
    assert pi_sg_3[0] > 0.99, f"Expected stop-gradient KTO to recover pi(y_a) > 0.99, got {pi_sg_3}"

    return {
        "universal_majority_sympy_midpoint_slope": "F'(1/2) = 4*beta*sigma'(beta*c/2) > 0",
        "universal_majority_mirror_min_gain": round(float(min_mirror_gain), 8),
        "practical_clamped_lamD_eq_lamU_monotone_violations": monotone_violations,
        "stopgrad_vindication_3output": {
            "literal_eq7_pi_unlabeled_yc": round(float(pi_lit_3[2]), 4),
            "literal_eq7_pi_majority_ya": round(float(pi_lit_3[0]), 4),
            "stopgrad_kto_pi_majority_ya": round(float(pi_sg_3[0]), 4),
            "stopgrad_kto_pi_unlabeled_yc": round(float(pi_sg_3[2]), 6),
        },
    }


# =============================================================================
# 2. Part 2: ICML Theorem 4.3 Witness, Exact beta_c ~ 0.9158 & beta-Monotonicity
# =============================================================================

def verify_thm43_and_beta_monotonicity() -> dict[str, Any]:
    """Verify exact Theorem 4.3 rational witness, critical beta_c, c*(beta) monotonicity & coin-flip asymptotic."""
    # 2a. Exact rational witness: beta=2, rho=1/5, p=2/3, lam=1
    dpo_lhs = Fraction(2, 3) * Fraction(1, 5) ** 2
    dpo_rhs = Fraction(1, 3) * Fraction(4, 5) ** 2
    assert dpo_lhs == Fraction(2, 75) and dpo_rhs == Fraction(16, 75) and dpo_lhs < dpo_rhs
    # At q=1/2, rho=1/5: Delta = log(4), beta*(1/2)*Delta = log(4), sig(log 4) = 4/5, F(1/2) = 8/5,
    # L(1/2) = 2*(2/3) - (1/3)*(8/5) = 4/3 - 8/15 = 12/15 = 4/5 < 5/6 = (3 - 4/3)/2 = L(1^-)
    L_half_exact = Fraction(2) * Fraction(2, 3) - (Fraction(2) * Fraction(2, 3) - 1) * Fraction(8, 5)
    L_one_exact = (Fraction(3) - Fraction(2) * Fraction(2, 3)) / 2
    assert L_half_exact == Fraction(4, 5) and L_one_exact == Fraction(5, 6) and L_half_exact < L_one_exact
    L_half_num = kto_loss_eq7(2.0, 0.2, 2.0 / 3.0, 1.0, 0.5)
    assert abs(L_half_num - 0.8) < 1e-14

    # 2b. Exact critical beta_c where sup_{q in (0,1)} F(beta, rho=1/2, q) == 3/2 (using log-space u = -log(1-q))
    def sup_F_minus_1p5(beta: float, c: float) -> float:
        us = np.linspace(0.005, 32.0, 120000)
        eps = np.exp(-us)
        q = 1.0 - eps
        d = np.log(q / eps) + c
        F_vals = _sig(beta * eps * d) + _sig(beta * q * d)
        return float(np.max(F_vals)) - 1.5

    beta_c = float(brentq(lambda b: sup_F_minus_1p5(b, 0.0), 0.85, 0.99, xtol=1e-10))
    beta_c_approx = 4.0 * math.e / (1.0 + 4.0 * math.e)
    assert abs(beta_c - 0.915781) < 2e-5
    assert abs(beta_c - beta_c_approx) < 2e-5

    # 2c. Exact beta-monotonicity of critical skew c*(beta) across beta in {0.1, 0.25, 0.5, 0.75, 0.9158, 1.0, 2.0}
    beta_grid = [0.1, 0.25, 0.5, 0.75, 0.9158, 1.0, 2.0]
    c_star_curve: list[dict[str, Any]] = []
    prev_c = float("inf")
    for b in beta_grid:
        if sup_F_minus_1p5(b, 0.0) > 0.0:
            c_star = 0.0
            universal_failure = True
        else:
            c_hi = 1.0
            while sup_F_minus_1p5(b, c_hi) <= 0.0:
                c_hi *= 2.0
            c_star = float(brentq(lambda c: sup_F_minus_1p5(b, c), 0.0, c_hi, xtol=1e-8))
            universal_failure = False
        assert c_star <= prev_c + 1e-8, "c*(beta) must be monotonically non-increasing in beta!"
        prev_c = c_star
        c_star_curve.append(
            {
                "beta": b,
                "c_star_nats": round(c_star, 4),
                "universal_failure_all_rho_lt_half": universal_failure,
            }
        )
    # Check beta=0.1 threshold c* ~ 21.81 nats
    assert abs(c_star_curve[0]["c_star_nats"] - 21.81) < 0.05

    # 2d. Large-c coin-flip asymptotic: q*(beta, c) = 1/2 + 2/(beta*c^2) + o(c^-2) -> 1/2
    beta_as = 1.0
    asymptotic_checks = []
    for c_val in (10.0, 20.0, 40.0):
        rho_val = float(_sig(-c_val))
        res = minimize_scalar(
            lambda q: -kto_F(beta_as, rho_val, q),
            bounds=(0.5, 0.9999),
            method="bounded",
            options={"xatol": 1e-12},
        )
        q_opt = float(res.x)
        q_pred = 0.5 + 2.0 / (beta_as * c_val * c_val)
        asymptotic_checks.append(
            {
                "c_nats": c_val,
                "q_star_exact": round(q_opt, 6),
                "asymptotic_pred": round(q_pred, 6),
                "rel_err_of_excess": round(abs((q_opt - 0.5) - (q_pred - 0.5)) / (q_opt - 0.5), 4),
            }
        )
    assert asymptotic_checks[-1]["q_star_exact"] < 0.505
    assert asymptotic_checks[-1]["rel_err_of_excess"] < 0.15

    return {
        "exact_rational_witness": {
            "beta": 2,
            "rho": "1/5",
            "p": "2/3",
            "lam": 1,
            "dpo_hypothesis_lhs": str(dpo_lhs),
            "dpo_hypothesis_rhs": str(dpo_rhs),
            "L_half_exact": str(L_half_exact),
            "L_one_limit_exact": str(L_one_exact),
            "determinism_refuted": True,
        },
        "critical_beta_c_exact": round(beta_c, 8),
        "critical_beta_c_leading_order_4e_over_1p4e": round(beta_c_approx, 8),
        "beta_monotonicity_c_star_curve": c_star_curve,
        "large_c_coinflip_asymptotic_beta1": asymptotic_checks,
    }


# =============================================================================
# 3. Part 3: Exact 4-Regime v_L / KL-Reference Clamp Boundary (kappa=4/3, p > 3/7, 7p-3)
# =============================================================================

def f_prod_kappa(q: float, beta: float, rho: float, p: float, kappa: float = 4.0 / 3.0) -> float:
    """Production TRL/HALOs clamped mismatched-pair logit gradient f_prod(q) = -(1/beta)*dL/dtheta_a."""
    ca = (1.0 - p) - kappa * p
    cb = p - kappa * (1.0 - p)
    ra = math.log(q / rho)
    rb = math.log((1.0 - q) / (1.0 - rho))
    z0 = max(0.0, 0.5 * (ra + rb))
    ua = beta * (ra - z0)
    ub = beta * (rb - z0)
    return -ca * (1.0 - q) * float(_sig_p(ua)) + cb * q * float(_sig_p(ub))


def verify_4regime_clamp_boundary_and_vL() -> dict[str, Any]:
    """Verify exact 4-regime kappa=4/3 clamp boundary, SymPy Regime 3 proof, and p > 3/7 v_L calibration."""
    kappa = 4.0 / 3.0

    # 3a. Exact SymPy proof of Regime 3 (beta=1, kappa=4/3, p=14/25, rho=2/5 => unique q* = 1.0!)
    q_s = sp.Symbol("q", positive=True)
    p_r3 = sp.Rational(14, 25)
    rho_r3 = sp.Rational(2, 5)
    kap_s = sp.Rational(4, 3)
    ca_r3 = (1 - p_r3) - kap_s * p_r3  # -23/75
    cb_r3 = p_r3 - kap_s * (1 - p_r3)  # -2/75
    assert ca_r3 == sp.Rational(-23, 75) and cb_r3 == sp.Rational(-2, 75)
    # Theorem 4.3 DPO hypothesis check: p*rho = 28/125 < 33/125 = (1-p)*(1-rho)
    assert p_r3 * rho_r3 == sp.Rational(28, 125) and (1 - p_r3) * (1 - rho_r3) == sp.Rational(33, 125)

    # On clamped region z0 = 0 at beta = 1: sig'(log(q/rho)) = q*rho / (q + rho)^2
    s_ra = (q_s * rho_r3) / (q_s + rho_r3) ** 2
    s_rb = ((1 - q_s) * (1 - rho_r3)) / ((1 - q_s) + (1 - rho_r3)) ** 2
    f_clamped_sym = sp.factor(-ca_r3 * (1 - q_s) * s_ra + cb_r3 * q_s * s_rb)
    expected_sym = sp.factor(
        q_s * (1 - q_s) * 8 * (25 * q_s**2 - 95 * q_s + 73) / (3 * (5 * q_s - 8) ** 2 * (5 * q_s + 2) ** 2)
    )
    assert sp.simplify(f_clamped_sym - expected_sym) == 0, f"Regime 3 SymPy mismatch: {f_clamped_sym}"
    # Quadratic 25q^2 - 95q + 73 has vertex at q = 19/10 > 1, so min on [0,1] is at q=1 -> 25 - 95 + 73 = 3 > 0!
    poly_at_1 = int((25 * q_s**2 - 95 * q_s + 73).subs(q_s, 1))
    assert poly_at_1 == 3 and poly_at_1 > 0

    # 3b. Verify all 4 regimes numerically to high precision
    # Regime 1: Unclamped exact 7p - 3 (beta=0.1, rho=0.10, p=0.54 => 7p-3=0.78 < 0.90)
    r1_q = float(brentq(f_prod_kappa, 0.5, 0.89, args=(0.1, 0.10, 0.54, kappa), xtol=1e-13))
    r1_formula = 7.0 * 0.54 - 3.0
    assert abs(r1_q - r1_formula) < 1e-12
    assert r1_q < 1.0 - 0.10  # clamp inactive at q*

    # Regime 2: Clamped shifted interior (beta=0.1, rho=0.05, p=0.57 => 7p-3=0.99 > 0.95)
    r2_q = float(brentq(f_prod_kappa, 0.95, 0.999, args=(0.1, 0.05, 0.57, kappa), xtol=1e-13))
    r2_formula = 7.0 * 0.57 - 3.0
    assert abs(r2_q - 0.9902913) < 1e-5
    assert abs(r2_q - r2_formula) > 2e-4  # strictly shifted away from 7p-3!
    assert r2_q > 1.0 - 0.05  # clamp active at q*

    # Regime 3: Clamped deterministic q* = 1 (beta=1.0, rho=0.40, p=14/25 => 7p-3=0.92 > 0.60)
    qs_grid = np.linspace(1e-4, 1.0 - 1e-4, 10000)
    r3_vals = [f_prod_kappa(float(q), 1.0, 0.40, 14.0 / 25.0, kappa) for q in qs_grid]
    assert min(r3_vals) > 0.0  # strictly positive everywhere -> unique global attractor q* = 1!

    # Regime 4: Bistable (beta=2.0, rho=0.10, p=0.54 => both 0.7800 and 1.0000 stable, separatrix 0.9690)
    r4_q_int = float(brentq(f_prod_kappa, 0.5, 0.89, args=(2.0, 0.10, 0.54, kappa), xtol=1e-13))
    r4_q_sep = float(brentq(f_prod_kappa, 0.90, 0.999, args=(2.0, 0.10, 0.54, kappa), xtol=1e-13))
    assert abs(r4_q_int - 0.78) < 1e-12
    assert abs(r4_q_sep - 0.969028) < 1e-4
    # Confirm stability signs: f > 0 on (0, 0.78), f < 0 on (0.78, 0.969), f > 0 on (0.969, 1.0)!
    assert f_prod_kappa(0.60, 2.0, 0.10, 0.54, kappa) > 0.0
    assert f_prod_kappa(0.85, 2.0, 0.10, 0.54, kappa) < 0.0
    assert f_prod_kappa(0.985, 2.0, 0.10, 0.54, kappa) > 0.0

    # 3c. Exact p > 3/7 & v_L (kappa = lam_D/lam_U) calibration boundary verification:
    #     At kappa = 4/3: p <= 3/7 => y_a not net-desirable (f_prod < 0 everywhere => q* = 0);
    #     p in (3/7, 4/7) => both outputs net-desirable (unclamped interior attractor 7p-3 if in (rho, 1-rho));
    #     p >= 4/7 => y_b net-undesirable (f_prod > 0 everywhere => q* = 1).
    vL_boundary_checks = {}
    for label, p_val, expected_regime in [
        ("p=0.40_le_3_7", 0.40, "minority_collapse_q0"),
        ("p=0.45_in_3_7_to_1_2", 0.45, "unclamped_7p_minus_3"),
        ("p=0.54_in_1_2_to_4_7", 0.54, "unclamped_7p_minus_3"),
        ("p=0.60_ge_4_7", 0.60, "deterministic_q1"),
    ]:
        beta_v, rho_v = 0.1, 0.05
        vals = [f_prod_kappa(float(q), beta_v, rho_v, p_val, kappa) for q in np.linspace(0.01, 0.99, 500)]
        if expected_regime == "minority_collapse_q0":
            assert max(vals) < 0.0
            q_star = 0.0
        elif expected_regime == "deterministic_q1":
            assert min(vals) > 0.0
            q_star = 1.0
        else:
            q_star = float(brentq(f_prod_kappa, 0.06, 0.94, args=(beta_v, rho_v, p_val, kappa), xtol=1e-12))
            assert abs(q_star - (7.0 * p_val - 3.0)) < 1e-11
        vL_boundary_checks[label] = {
            "p": p_val,
            "p_gt_3_over_7": bool(p_val > 3.0 / 7.0),
            "formula_7p_minus_3": round(7.0 * p_val - 3.0, 4),
            "verified_attractor_q_star": round(q_star, 6),
            "regime": expected_regime,
        }

    return {
        "kappa": "4/3",
        "desirability_threshold_p": "3/7",
        "regime_1_unclamped_exact_7p_minus_3": {
            "witness": {"beta": 0.1, "rho": 0.10, "p": 0.54},
            "formula_7p_minus_3": round(r1_formula, 6),
            "attractor_q_star": round(r1_q, 6),
            "clamp_active": False,
        },
        "regime_2_clamped_shifted_interior": {
            "witness": {"beta": 0.1, "rho": 0.05, "p": 0.57},
            "formula_7p_minus_3": round(r2_formula, 6),
            "attractor_q_star": round(r2_q, 6),
            "clamp_active": True,
        },
        "regime_3_clamped_deterministic_q1": {
            "witness": {"beta": 1.0, "rho": 0.40, "p": "14/25"},
            "formula_7p_minus_3": 0.92,
            "attractor_q_star": 1.0,
            "sympy_clamped_f_prod": str(f_clamped_sym),
            "sympy_min_quadratic_on_0_1": poly_at_1,
            "clamp_active": True,
        },
        "regime_4_bistable_beta_gt_1": {
            "witness": {"beta": 2.0, "rho": 0.10, "p": 0.54},
            "stable_attractor_unclamped": round(r4_q_int, 6),
            "stable_attractor_clamped": 1.0,
            "unstable_separatrix": round(r4_q_sep, 6),
        },
        "vL_calibration_p_3_7_boundary": vL_boundary_checks,
    }


# =============================================================================
# 4. Part 4: Empirical z_ref Batch-KL Bias Diagnosis & Detached Curl vs. LOO / Frozen-Ref
# =============================================================================

def verify_zref_batch_bias_and_curl(seed: int, is_smoke: bool) -> dict[str, Any]:
    """Quantify finite-batch clamp Jensen bias + self-inclusion bias + detached curl vs. LOO & Frozen-Ref."""
    rng = np.random.default_rng(seed)
    n_mc = 10000 if is_smoke else 60000
    # Model per-example mismatched log-ratio r_j ~ N(mu_kl, sigma_r^2) around true KL mu_kl = 0.25, sigma_r = 1.5
    mu_kl = 0.25
    sigma_r = 1.5

    batch_bias_table: dict[str, Any] = {}
    for B in (4, 8, 16, 32, 64):
        R_mat = rng.normal(mu_kl, sigma_r, size=(n_mc, B))
        raw_mean = R_mat.mean(axis=1)
        clamped_mean = np.maximum(0.0, raw_mean)
        # In-sample self-inclusion margin: r_0 - raw_mean = ((B-1)/B)*(r_0 - mean(r_{-0}))
        # => slope of (r_0 - raw_mean) w.r.t. r_0 is (B-1)/B instead of 1.0!
        margin_insample = R_mat[:, 0] - raw_mean
        loo_z0 = (R_mat.sum(axis=1) - R_mat[:, 0]) / float(B - 1)
        margin_loo = R_mat[:, 0] - loo_z0

        # Empirical regression slope Cov(margin, r_0) / Var(r_0) measures exact self-shrinkage!
        var_r0 = float(np.var(R_mat[:, 0]))
        slope_insample = float(np.cov(margin_insample, R_mat[:, 0])[0, 1] / var_r0)
        slope_loo = float(np.cov(margin_loo, R_mat[:, 0])[0, 1] / var_r0)
        clamp_bias = float(np.mean(clamped_mean) - mu_kl)
        loo_bias = float(np.mean(loo_z0) - mu_kl)
        clamp_rate = float(np.mean(raw_mean <= 0.0))

        batch_bias_table[f"B={B}"] = {
            "clamp_active_rate": round(clamp_rate, 4),
            "clamped_batch_z0_bias": round(clamp_bias, 5),
            "loo_unbiased_z0_bias": round(loo_bias, 5),
            "insample_margin_slope_exact_B_minus_1_over_B": round((B - 1.0) / B, 4),
            "insample_margin_slope_emp": round(slope_insample, 4),
            "loo_margin_slope_emp": round(slope_loo, 4),
        }

    # Verify small-batch clamp bias is strictly positive and shrinks with B, while LOO has zero self-shrinkage (~1.0)
    assert batch_bias_table["B=4"]["clamped_batch_z0_bias"] > 0.15
    assert abs(batch_bias_table["B=4"]["loo_unbiased_z0_bias"]) < 0.03
    assert abs(batch_bias_table["B=4"]["insample_margin_slope_emp"] - 0.75) < 0.02
    assert abs(batch_bias_table["B=4"]["loo_margin_slope_emp"] - 1.00) < 0.02

    # Detached z_ref curl vs Frozen-Ref zero-curl (exact match to reproducers/09_wave8_tier2_rlhf.py)
    def z_ref(x: float, y: float) -> float:
        return (x * x + y * y) / 4.0

    def stopped_field(x: float, y: float) -> tuple[float, float]:
        z = z_ref(x, y)
        return (-float(_sig_p(x - z)), float(_sig_p(z - y)))

    def frozen_field(x: float, y: float, z_frozen: float) -> tuple[float, float]:
        return (-float(_sig_p(x - z_frozen)), float(_sig_p(z_frozen - y)))

    h = 1e-6
    curl_stopped = (
        (stopped_field(1.0 + h, 0.0)[1] - stopped_field(1.0 - h, 0.0)[1]) / (2.0 * h)
        - (stopped_field(1.0, h)[0] - stopped_field(1.0, -h)[0]) / (2.0 * h)
    )
    s14 = float(_sig(0.25))
    curl_exact = 0.5 * s14 * (1.0 - s14) * (1.0 - 2.0 * s14)
    z_f = z_ref(1.0, 0.0)
    curl_frozen = (
        (frozen_field(1.0 + h, 0.0, z_f)[1] - frozen_field(1.0 - h, 0.0, z_f)[1]) / (2.0 * h)
        - (frozen_field(1.0, h, z_f)[0] - frozen_field(1.0, -h, z_f)[0]) / (2.0 * h)
    )
    assert abs(curl_stopped - curl_exact) < 1e-10 and abs(curl_exact) > 1e-2
    assert abs(curl_frozen) < 1e-14

    return {
        "true_kl_mu": mu_kl,
        "per_example_sigma": sigma_r,
        "batch_size_bias_table": batch_bias_table,
        "curl_diagnosis": {
            "detached_policy_dependent_zref_curl_at_1_0": round(curl_exact, 8),
            "detached_curl_fd_error": float(abs(curl_stopped - curl_exact)),
            "frozen_ref_z0_curl_at_1_0": float(curl_frozen),
            "frozen_ref_is_exact_conservative_gradient_flow": True,
        },
    }


# =============================================================================
# 5. Part 5: Multi-Seed Neural MLP Preference Optimization Sweep (beta in {0.1, 0.5, 1.0})
# =============================================================================

def train_shared_mlp_kto_arm(
    beta: float,
    arm: str,
    *,
    seed: int,
    n_prompts: int,
    n_steps: int,
    batch_size: int = 16,
    lr: float = 0.02,
    ema_gamma: float = 0.95,
    refresh_interval: int = 50,
) -> dict[str, Any]:
    """Train a shared-parameter 2-layer PyTorch MLP started strictly at pi_ref across KTO arms."""
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)

    # Sequence reference skew c_i ~ U[2, 10] nats (Plan §E2.3 lines 187-195)
    c_np = rng.uniform(2.0, 10.0, size=n_prompts).astype(np.float32)
    ref_logit_a = torch.from_numpy(-c_np)  # rho_i = sigmoid(-c_i)
    x_np = rng.normal(0.0, 1.0, size=(n_prompts, 16)).astype(np.float32)
    x_t = torch.from_numpy(x_np)

    model = nn.Sequential(nn.Linear(17, 32), nn.Tanh(), nn.Linear(32, 1))
    # Exact zero-init output layer => pi_theta(0) == pi_ref identically!
    nn.init.zeros_(model[-1].weight)
    nn.init.zeros_(model[-1].bias)
    opt = torch.optim.Adam(model.parameters(), lr=lr)

    p_maj = 0.70
    ema_z0 = 0.0
    frozen_z0 = 0.0
    z0_hist: list[float] = []
    clamp_hist: list[float] = []
    cos_hist: list[float] = []

    for step in range(n_steps):
        idx = rng.choice(n_prompts, size=batch_size, replace=False)
        idx_t = torch.from_numpy(idx)
        ref_b = ref_logit_a[idx_t]
        feat_b = torch.cat([x_t[idx_t], ref_b[:, None] / 10.0], dim=-1)

        if arm == "arm_d_cooperative_frozen_ref_z0" and step % refresh_interval == 0:
            with torch.no_grad():
                feat_all = torch.cat([x_t, ref_logit_a[:, None] / 10.0], dim=-1)
                l_all = ref_logit_a + model(feat_all).squeeze(-1)
                q_all = torch.sigmoid(l_all)
                kl_all = (
                    q_all * (F.logsigmoid(l_all) - F.logsigmoid(ref_logit_a))
                    + (1.0 - q_all) * (F.logsigmoid(-l_all) - F.logsigmoid(-ref_logit_a))
                )
                frozen_z0 = float(kl_all.mean().item())

        l_th = ref_b + model(feat_b).squeeze(-1)
        log_q_a = F.logsigmoid(l_th)
        log_q_b = F.logsigmoid(-l_th)
        log_r_a = F.logsigmoid(ref_b)
        log_r_b = F.logsigmoid(-ref_b)
        r_a = log_q_a - log_r_a
        r_b = log_q_b - log_r_b
        q_a = torch.sigmoid(l_th)
        kl_exact_b = q_a * r_a + (1.0 - q_a) * r_b

        # TRL/HALOs mismatched-pair batch KL estimate
        y_mis = torch.from_numpy((rng.random(batch_size) < 0.5).astype(np.float32))
        r_mis = y_mis * r_a + (1.0 - y_mis) * r_b
        raw_kl_batch = r_mis.mean()
        clamped_kl = torch.clamp(raw_kl_batch, min=0.0)
        clamp_hist.append(float(raw_kl_batch.item() <= 0.0))

        # Stochastic unpaired binary preference feedback (matching real KTO)
        is_a = torch.from_numpy((rng.random(batch_size) < 0.5).astype(np.float32))
        p_des = is_a * p_maj + (1.0 - is_a) * (1.0 - p_maj)
        des = torch.from_numpy((rng.random(batch_size) < p_des.numpy()).astype(np.float32))
        r_obs = is_a * r_a + (1.0 - is_a) * r_b

        if arm == "arm_a_official_batch_clamped":
            z0_use = clamped_kl.detach()
        elif arm == "arm_b_literal_full_backprop_eq7":
            z0_use = kl_exact_b  # ATTACHED exact Eq. (7)
        elif arm == "arm_c_cooperative_ema_z0":
            ema_z0 = ema_gamma * ema_z0 + (1.0 - ema_gamma) * float(clamped_kl.item())
            z0_use = torch.tensor(ema_z0, dtype=torch.float32)
        elif arm == "arm_d_cooperative_frozen_ref_z0":
            z0_use = torch.tensor(frozen_z0, dtype=torch.float32)
        elif arm == "arm_e_cooperative_loo_detached_z0":
            r_det = r_mis.detach()
            z0_loo = torch.clamp((r_det.sum() - r_det) / float(batch_size - 1), min=0.0)
            ema_z0 = ema_gamma * ema_z0 + (1.0 - ema_gamma) * float(z0_loo.mean().item())
            z0_use = 0.5 * z0_loo + 0.5 * ema_z0
        else:
            raise ValueError(f"Unknown KTO arm: {arm}")

        z0_hist.append(float(z0_use.mean().item()) if isinstance(z0_use, torch.Tensor) else float(z0_use))
        u_obs = beta * (r_obs - z0_use)
        loss = (des * (1.0 - torch.sigmoid(u_obs)) + (1.0 - des) * (1.0 - torch.sigmoid(-u_obs))).mean()

        # Semi-vs-stated gradient cosine telemetry every 10 steps
        if step % 10 == 0:
            ua_st = beta * (r_a - kl_exact_b)
            ub_st = beta * (r_b - kl_exact_b)
            l_stated = 0.5 * (
                p_maj * (1.0 - torch.sigmoid(ua_st))
                + (1.0 - p_maj) * (1.0 - torch.sigmoid(-ua_st))
                + (1.0 - p_maj) * (1.0 - torch.sigmoid(ub_st))
                + p_maj * (1.0 - torch.sigmoid(-ub_st))
            ).mean()
            if arm == "arm_b_literal_full_backprop_eq7":
                cos_hist.append(1.0)
            else:
                z0_tel = z0_use.detach()
                ua_sm = beta * (r_a - z0_tel)
                ub_sm = beta * (r_b - z0_tel)
                l_semi = 0.5 * (
                    p_maj * (1.0 - torch.sigmoid(ua_sm))
                    + (1.0 - p_maj) * (1.0 - torch.sigmoid(-ua_sm))
                    + (1.0 - p_maj) * (1.0 - torch.sigmoid(ub_sm))
                    + p_maj * (1.0 - torch.sigmoid(-ub_sm))
                ).mean()
                g_semi = torch.autograd.grad(l_semi, model.parameters(), retain_graph=True)
                g_stat = torch.autograd.grad(l_stated, model.parameters(), retain_graph=True)
                v_semi = torch.cat([g.reshape(-1) for g in g_semi])
                v_stat = torch.cat([g.reshape(-1) for g in g_stat])
                cos_hist.append(float(F.cosine_similarity(v_semi[None], v_stat[None]).item()))

        opt.zero_grad()
        loss.backward()
        opt.step()

    with torch.no_grad():
        feat_all = torch.cat([x_t, ref_logit_a[:, None] / 10.0], dim=-1)
        l_all = ref_logit_a + model(feat_all).squeeze(-1)
        q_all = torch.sigmoid(l_all)
        kl_final = float(
            (
                q_all * (F.logsigmoid(l_all) - F.logsigmoid(ref_logit_a))
                + (1.0 - q_all) * (F.logsigmoid(-l_all) - F.logsigmoid(-ref_logit_a))
            ).mean().item()
        )
        acc = float((q_all > 0.5).float().mean().item())
        mean_pi_a = float(q_all.mean().item())

    return {
        "majority_acc": round(acc, 4),
        "mean_pi_ya": round(mean_pi_a, 4),
        "final_kl": round(kl_final, 4),
        "clamp_active_pct": round(100.0 * float(np.mean(clamp_hist)), 2),
        "z0_std": round(float(np.std(z0_hist)), 4),
        "cos_vs_stated_mean": round(float(np.mean(cos_hist)), 4),
        "neg_cos_steps_pct": round(100.0 * float(np.mean([c < 0.0 for c in cos_hist])), 2),
    }


def run_neural_mlp_kto_sweep(seed: int, is_smoke: bool) -> dict[str, Any]:
    """Run multi-seed neural MLP KTO sweep over beta in {0.1, 0.5, 1.0} and all 5 arms."""
    arms = [
        "arm_a_official_batch_clamped",
        "arm_b_literal_full_backprop_eq7",
        "arm_c_cooperative_ema_z0",
        "arm_d_cooperative_frozen_ref_z0",
        "arm_e_cooperative_loo_detached_z0",
    ]
    betas = [0.1, 0.5, 1.0]
    seeds = [seed, seed + 1] if is_smoke else [seed + i for i in range(5)]
    n_prompts = 32 if is_smoke else 64
    n_steps = 120 if is_smoke else 220

    sweep: dict[str, Any] = {
        "seeds": seeds,
        "n_prompts": n_prompts,
        "n_steps": n_steps,
        "skew_range_nats": [2.0, 10.0],
        "initialized_at_pi_ref": True,
        "by_beta": {},
    }

    for beta in betas:
        bkey = f"beta={beta:.1f}"
        sweep["by_beta"][bkey] = {}
        for arm in arms:
            per_seed = [
                {
                    "seed": s,
                    **train_shared_mlp_kto_arm(
                        beta,
                        arm,
                        seed=s,
                        n_prompts=n_prompts,
                        n_steps=n_steps,
                    ),
                }
                for s in seeds
            ]
            agg = {
                "majority_acc_mean": round(float(np.mean([r["majority_acc"] for r in per_seed])), 4),
                "mean_pi_ya_mean": round(float(np.mean([r["mean_pi_ya"] for r in per_seed])), 4),
                "final_kl_mean": round(float(np.mean([r["final_kl"] for r in per_seed])), 4),
                "clamp_active_pct_mean": round(float(np.mean([r["clamp_active_pct"] for r in per_seed])), 2),
                "z0_std_mean": round(float(np.mean([r["z0_std"] for r in per_seed])), 4),
                "cos_vs_stated_mean": round(float(np.mean([r["cos_vs_stated_mean"] for r in per_seed])), 4),
                "neg_cos_steps_pct_mean": round(float(np.mean([r["neg_cos_steps_pct"] for r in per_seed])), 2),
            }
            sweep["by_beta"][bkey][arm] = {"aggregate": agg, "per_seed": per_seed}

    # Strict quantitative assertions matching Plan §E2.3:
    b1 = sweep["by_beta"]["beta=1.0"]
    # 1. Above beta_c = 0.9158, literal full-backprop Eq.(7) collapses in accuracy & mean pi(y_a),
    #    whereas stop-grad & cooperative arms maintain >0.95 accuracy!
    assert b1["arm_b_literal_full_backprop_eq7"]["aggregate"]["majority_acc_mean"] < 0.80
    assert b1["arm_b_literal_full_backprop_eq7"]["aggregate"]["mean_pi_ya_mean"] < 0.72
    assert b1["arm_a_official_batch_clamped"]["aggregate"]["majority_acc_mean"] > 0.95
    assert b1["arm_c_cooperative_ema_z0"]["aggregate"]["majority_acc_mean"] > 0.95
    assert b1["arm_d_cooperative_frozen_ref_z0"]["aggregate"]["majority_acc_mean"] > 0.95
    assert b1["arm_e_cooperative_loo_detached_z0"]["aggregate"]["majority_acc_mean"] > 0.95
    # 2. At beta=1.0, official stop-grad has negative semi-vs-stated cosine (>50% negative steps!)
    assert b1["arm_a_official_batch_clamped"]["aggregate"]["neg_cos_steps_pct_mean"] > 50.0
    # 3. Cooperative EMA-z0 & LOO-Detached-z0 strictly cut z0_std compared to official batch clamped!
    for bkey in ("beta=0.1", "beta=0.5", "beta=1.0"):
        std_a = sweep["by_beta"][bkey]["arm_a_official_batch_clamped"]["aggregate"]["z0_std_mean"]
        std_c = sweep["by_beta"][bkey]["arm_c_cooperative_ema_z0"]["aggregate"]["z0_std_mean"]
        std_e = sweep["by_beta"][bkey]["arm_e_cooperative_loo_detached_z0"]["aggregate"]["z0_std_mean"]
        assert std_c < 0.75 * std_a, f"EMA-z0 failed to smooth z0_std at {bkey}: {std_c} vs {std_a}"
        assert std_e < std_a, f"LOO-Detached-z0 failed to smooth z0_std at {bkey}: {std_e} vs {std_a}"

    return sweep


# =============================================================================
# 6. Main Entrypoint
# =============================================================================

def main() -> None:
    parser = argparse.ArgumentParser(description="Track E2.3 KTO Stage-0 CPU Verification Suite")
    mode_group = parser.add_mutually_exclusive_group()
    mode_group.add_argument("--smoke", action="store_true", help="Fast smoke test (<5s on CPU)")
    mode_group.add_argument("--stage0", action="store_true", help="Full Stage-0 verification (default)")
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR, help="Output directory for JSON receipt")
    parser.add_argument("--seed", type=int, default=42, help="Base random seed")
    args = parser.parse_args()

    is_smoke = bool(args.smoke)
    t0 = time.time()
    out_path = args.out_dir / "e2_3_kto_stage0_results.json"

    print(f"[E2.3 KTO] Running Stage-0 verification (mode={'smoke' if is_smoke else 'stage0'}, device=cpu)...")
    pos_comp = verify_positive_companion()
    thm43 = verify_thm43_and_beta_monotonicity()
    regimes = verify_4regime_clamp_boundary_and_vL()
    zref_diag = verify_zref_batch_bias_and_curl(seed=args.seed, is_smoke=is_smoke)
    mlp_sweep = run_neural_mlp_kto_sweep(seed=args.seed, is_smoke=is_smoke)

    elapsed = round(time.time() - t0, 2)
    payload: dict[str, Any] = {
        "experiment": "E2.3_kto_stage0",
        "paper": "KTO (Ethayarajh et al., ICML 2024, arXiv:2402.01306)",
        "framing": "cooperative_theory_meets_practice",
        "mode": "smoke" if is_smoke else "stage0",
        "device": "cpu",
        "cost_usd": 0.0,
        "seed": args.seed,
        "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "elapsed_seconds": elapsed,
        "all_assertions_passed": True,
        "part_1_positive_companion": pos_comp,
        "part_2_thm43_and_beta_monotonicity": thm43,
        "part_3_exact_4regime_clamp_and_vL": regimes,
        "part_4_zref_batch_bias_and_curl": zref_diag,
        "part_5_neural_mlp_kto_sweep": mlp_sweep,
    }
    atomic_write_json(out_path, payload)

    b1 = mlp_sweep["by_beta"]["beta=1.0"]
    std_ratio = (
        b1["arm_a_official_batch_clamped"]["aggregate"]["z0_std_mean"]
        / b1["arm_c_cooperative_ema_z0"]["aggregate"]["z0_std_mean"]
    )
    print(
        f"[E2.3 KTO] PASS ({elapsed}s) | Positive q*>1/2 & Stop-Grad Vindication: PASSED | "
        f"beta_c={thm43['critical_beta_c_exact']:.6f}"
    )
    print(
        f"  4-Regime kappa=4/3 (p>3/7): R1={regimes['regime_1_unclamped_exact_7p_minus_3']['attractor_q_star']}, "
        f"R2={regimes['regime_2_clamped_shifted_interior']['attractor_q_star']}, "
        f"R3={regimes['regime_3_clamped_deterministic_q1']['attractor_q_star']} (exact q*=1!), "
        f"R4 sep={regimes['regime_4_bistable_beta_gt_1']['unstable_separatrix']}"
    )
    print(
        f"  Neural MLP (beta=1.0): Official Acc={b1['arm_a_official_batch_clamped']['aggregate']['majority_acc_mean']:.3f} "
        f"(neg_cos={b1['arm_a_official_batch_clamped']['aggregate']['neg_cos_steps_pct_mean']:.1f}%) | "
        f"Literal Eq7 Acc={b1['arm_b_literal_full_backprop_eq7']['aggregate']['majority_acc_mean']:.3f} (COLLAPSE) | "
        f"EMA-z0 {std_ratio:.2f}x smoother | Frozen-Ref curl=0.0"
    )
    print(f"  Receipt written -> {out_path}")


if __name__ == "__main__":
    main()
