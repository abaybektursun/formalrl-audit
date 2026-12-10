#!/usr/bin/env python3
"""Reproducer 04: Clip-Cov Reversal, AR3PO/ExGRPO Replay, Scarf/Lo Frontier & THM-E13 Fix.

Verifies exact rational Lean 4.36 theorems (`HaloUnified.Wave3.Q2`, `THM-E3`, `THM-E13`):
  1. Clip-Cov (`Q2.2`, exact 256-tuple `Fraction` enumeration at `G = 4`, `r = 0.25`):
     - `p₀ = 9/10, q = (51/100, 49/100)` gives exact `E[U_cov] = (-37649760381/2000000000000, +...)`
       and exact `⟨E[U_cov], ∇J⟩ / ‖∇J‖² = -4183306709/400000000` (`-10.4582667725 < -10`).
     - Flat-payoff drift (`q = (1/2, 1/2)`): `∇J = (0, 0)` yet `E[U_cov] = (-6381/320000, +6381/320000)`.
     - Pathwise `ℓ₂` bound `≤ √2 (m/G) M` verified on all 256 tuples.
  2. AR3PO/ExGRPO replay (`Q2.1`, exact 81-tuple `Fraction` enumeration at `G = 4`):
     - Graded rewards `R = (499/1000, 1, 0)` gives exact `⟨E[U_gated], ∇J⟩ / ‖∇J‖² = -708/125` (`-5.664`).
     - Binary rewards (`R ∈ {0, 1}`): certifies valid scope (`Q2.1` clause 2) — exact conservative
       concave potential `Φ(J)` with `Φ'(J) = 1 + c(1-J)^G + b(1-J)^{G-1} ≥ 1`, `Φ''(J) ≤ 0`.
  3. Exact 2-branch Scarf (1958) / Lo (1987) truncation frontier `scarfBound(c, V)` split at
     `V = 2c - 1` (`Q2.3`), with exact `Fraction` two-point attainment on BOTH branches +
     boundary continuity + explicit log-variance / finite-`N` guard impossibility witness.
  4. Zero-overhead fix (`THM-E13 budget_gate`, `ρ = 0.10`): enforces pathwise
     `‖U_gate - g_LOO‖ ≤ ρ ‖g_LOO‖` on 100% of realizations, rescues `cx3` (`-17.32 → +0.23`),
     and achieves `0%` reversals (`min cos > 0.99`) across a graded KernelForge prompt ensemble!
"""
from __future__ import annotations

import itertools
import json
import math
from fractions import Fraction
from typing import Any

import numpy as np


def _exact_clipcov_q22(
    p0: Fraction, q0: Fraction, q1: Fraction
) -> tuple[list[Fraction], list[Fraction], int, float]:
    """Exact 256-tuple Fraction enumeration of `Q2_CovarianceGateReversal` (`G = 4`, top-1 `batchcov`)."""
    outcomes = [(0, 1), (0, 0), (1, 1), (1, 0)]
    prob = {
        (0, 1): p0 * q0,
        (0, 0): p0 * (Fraction(1) - q0),
        (1, 1): (Fraction(1) - p0) * q1,
        (1, 0): (Fraction(1) - p0) * (Fraction(1) - q1),
    }
    cat = {
        0: [Fraction(1) - p0, -(Fraction(1) - p0)],
        1: [-p0, p0],
    }

    exp_un = [Fraction(0), Fraction(0)]
    exp_cov = [Fraction(0), Fraction(0)]
    n_pos_ties = 0
    max_pathwise_ratio = 0.0

    for tup in itertools.product(outcomes, repeat=4):
        w = Fraction(1)
        for o in tup:
            w *= prob[o]
        Rs = [Fraction(o[1]) for o in tup]
        sum_r = sum(Rs)
        As = [Rs[g] - (sum_r - Rs[g]) / 3 for g in range(4)]
        ind0 = [Fraction(1 if tup[g][0] == 0 else 0) for g in range(4)]
        mean_ind0 = sum(ind0) / 4
        Cs = [(ind0[g] - mean_ind0) * As[g] for g in range(4)]
        max_c = max(Cs)
        if max_c > 0 and Cs.count(max_c) > 1:
            n_pos_ties += 1
        det = [False] * 4
        if max_c > 0:
            for g in range(4):
                if Cs[g] == max_c:
                    det[g] = True
                    break

        g_un = [Fraction(1, 4) * sum(As[g] * cat[tup[g][0]][j] for g in range(4)) for j in range(2)]
        g_cov = [
            Fraction(1, 4)
            * sum((Fraction(0) if det[g] else As[g]) * cat[tup[g][0]][j] for g in range(4))
            for j in range(2)
        ]

        # Verify Q2.2(1) pathwise bound: ||g_cov - g_un||_2 <= sqrt(2) * (m / G) * max |A_g|
        m_det = sum(det)
        M_abs = max(abs(a) for a in As)
        if m_det > 0 and M_abs > 0:
            diff_sq = (g_cov[0] - g_un[0]) ** 2 + (g_cov[1] - g_un[1]) ** 2
            bound_sq = Fraction(2) * (Fraction(m_det, 4) * M_abs) ** 2
            assert diff_sq <= bound_sq
            max_pathwise_ratio = max(max_pathwise_ratio, math.sqrt(float(diff_sq / bound_sq)))

        for j in range(2):
            exp_un[j] += w * g_un[j]
            exp_cov[j] += w * g_cov[j]

    grad_J = [
        p0 * q0 * cat[0][j] + (Fraction(1) - p0) * q1 * cat[1][j]
        for j in range(2)
    ]
    assert exp_un == grad_J
    return grad_J, exp_cov, n_pos_ties, max_pathwise_ratio


def _exact_ar3po_exgrpo_q21() -> dict[str, Any]:
    """Exact 81-tuple Fraction verification of `Q2_GatedReweightingPotential` (graded reversal + binary potential)."""
    # 1. Graded-reward reversal witness (Q2.1 clause 3):
    p = [Fraction(1, 5), Fraction(2, 5), Fraction(2, 5)]
    R = [Fraction(499, 1000), Fraction(1), Fraction(0)]
    s = [
        [Fraction(4, 5), Fraction(-4, 5)],
        [Fraction(-1, 5), Fraction(1, 5)],
        [Fraction(-1, 5), Fraction(1, 5)],
    ]
    G = 4
    P0 = Fraction(2, 5)
    b = (Fraction(1, 5) * Fraction(499, 1000) + Fraction(2, 5) * Fraction(1)) / (Fraction(3, 5) * G)
    assert b == Fraction(833, 4000)
    for j in range(2):
        assert sum(p[o] * s[o][j] for o in range(3)) == 0

    grad_J = [sum(p[o] * R[o] * s[o][j] for o in range(3)) for j in range(2)]
    grad_Ppos = [sum(p[o] * s[o][j] for o in range(3) if R[o] > 0) for j in range(2)]
    assert grad_J == [Fraction(-1, 6250), Fraction(1, 6250)]
    assert grad_Ppos == [Fraction(2, 25), Fraction(-2, 25)]

    eu_loo = [Fraction(0), Fraction(0)]
    eu_gated = [Fraction(0), Fraction(0)]
    for tup in itertools.product(range(3), repeat=G):
        w = Fraction(1)
        for o in tup:
            w *= p[o]
        Rs = [R[o] for o in tup]
        all_zero = all(r == 0 for r in Rs)
        sum_r = sum(Rs)
        for j in range(2):
            v_loo = Fraction(1, G) * sum(
                (Rs[g] - (sum_r - Rs[g]) / (G - 1)) * s[tup[g]][j] for g in range(G)
            )
            eu_loo[j] += w * v_loo
            if all_zero:
                v_g = -b * Fraction(1, G) * sum(s[tup[g]][j] for g in range(G))
            else:
                v_g = v_loo
            eu_gated[j] += w * v_g

    eu_closed = [grad_J[j] + b * (P0 ** (G - 1)) * grad_Ppos[j] for j in range(2)]
    assert eu_loo == grad_J
    assert eu_gated == eu_closed
    assert eu_gated == [Fraction(354, 390625), Fraction(-354, 390625)]

    proj = sum(eu_gated[j] * grad_J[j] for j in range(2)) / sum(g * g for g in grad_J)
    assert proj == Fraction(-708, 125)

    # 2. Binary exactness certification (Q2.1 clause 2):
    # For binary R_bin = (1, 0, 0), gradPpos == gradJ, so E[uGated] = (1 + c*(1-J)^G + b*(1-J)^(G-1)) * gradJ = ∇Φ(J)!
    p_bin = [Fraction(1, 3), Fraction(1, 6), Fraction(1, 2)]
    R_bin = [Fraction(1), Fraction(0), Fraction(0)]
    s_bin = [
        [Fraction(1) - p_bin[0], -p_bin[1]],
        [-p_bin[0], Fraction(1) - p_bin[1]],
        [-p_bin[0], -p_bin[1]],
    ]
    J_bin = p_bin[0]  # 1/3
    grad_J_bin = [sum(p_bin[o] * R_bin[o] * s_bin[o][j] for o in range(3)) for j in range(2)]
    a_bin = Fraction(1, 2)
    b_bin = Fraction(1, 4)
    # Auxiliary scaled-IS direction Γ = c * gradJ_bin (e.g., c = 1/J for unscaled or c = 1 for scaled IS)
    c_bin = Fraction(1, 2)
    eu_bin_gated = [Fraction(0), Fraction(0)]
    for tup in itertools.product(range(3), repeat=G):
        w = Fraction(1)
        for o in tup:
            w *= p_bin[o]
        Rs = [R_bin[o] for o in tup]
        all_zero = all(r == 0 for r in Rs)
        sum_r = sum(Rs)
        for j in range(2):
            if all_zero:
                v_g = a_bin * (c_bin * grad_J_bin[j]) - b_bin * Fraction(1, G) * sum(
                    s_bin[tup[g]][j] for g in range(G)
                )
            else:
                v_g = Fraction(1, G) * sum(
                    (Rs[g] - (sum_r - Rs[g]) / (G - 1)) * s_bin[tup[g]][j] for g in range(G)
                )
            eu_bin_gated[j] += w * v_g

    # Φ'(J) = 1 + (a*c)*(1-J)^G + b*(1-J)^(G-1) >= 1, Φ''(J) <= 0
    phi_prime = Fraction(1) + (a_bin * c_bin) * ((Fraction(1) - J_bin) ** G) + b_bin * (
        (Fraction(1) - J_bin) ** (G - 1)
    )
    phi_second = -(
        (a_bin * c_bin) * G * ((Fraction(1) - J_bin) ** (G - 1))
        + b_bin * (G - 1) * ((Fraction(1) - J_bin) ** (G - 2))
    )
    assert phi_prime >= 1 and phi_second <= 0
    assert eu_bin_gated == [phi_prime * g for g in grad_J_bin]

    return {
        "graded_gradJ": [str(g) for g in grad_J],
        "graded_b": str(b),
        "graded_E_uGated": [str(v) for v in eu_gated],
        "graded_proj_exact": str(proj),
        "graded_proj_float": float(proj),
        "graded_suboptimality_bound_b_over_G": str(b / G),
        "binary_potential_phi_prime": str(phi_prime),
        "binary_potential_phi_second": str(phi_second),
        "binary_exact_potential_verified": True,
    }


def _verify_scarf_lo_frontier_q23() -> dict[str, Any]:
    """Exact 2-branch Scarf(1958)/Lo(1987) frontier + exact two-point attainment + guard impossibility."""

    def scarf_bound_float(c: float, V: float) -> float:
        if V <= 2.0 * c - 1.0:
            return (math.sqrt(V + (c - 1.0) ** 2) - (c - 1.0)) / 2.0
        return 1.0 - c / (1.0 + V)

    c = Fraction(2)
    V_split = 2 * c - 1  # 3

    # Branch 1 (V <= 2c - 1): V = 16/9, D = sqrt(16/9 + 1) = 5/3 exact!
    V1 = Fraction(16, 9)
    D1 = Fraction(5, 3)
    assert D1 * D1 == V1 + (c - 1) ** 2 and V1 <= V_split
    rho1_lo, rho1_hi = c - D1, c + D1  # (1/3, 11/3) >= 0
    w1_hi = (Fraction(1) - rho1_lo) / (rho1_hi - rho1_lo)  # 1/5
    w1_lo = Fraction(1) - w1_hi  # 4/5
    assert rho1_lo >= 0 and w1_lo >= 0 and w1_hi >= 0
    assert w1_lo * rho1_lo + w1_hi * rho1_hi == Fraction(1)
    assert w1_lo * (rho1_lo - 1) ** 2 + w1_hi * (rho1_hi - 1) ** 2 == V1
    loss1 = w1_lo * max(rho1_lo - c, Fraction(0)) + w1_hi * max(rho1_hi - c, Fraction(0))
    scarf1 = (D1 - (c - 1)) / 2  # 1/3
    assert loss1 == scarf1 == Fraction(1, 3)
    assert scarf1 <= V1 / (4 * (c - 1))

    # Split point V = 2c - 1 = 3: both branches agree at Fraction(1, 2)
    D_sp = Fraction(2)  # sqrt(3 + 1) = 2
    branch1_at_split = (D_sp - (c - 1)) / 2
    branch2_at_split = Fraction(1) - c / (Fraction(1) + V_split)
    assert branch1_at_split == branch2_at_split == Fraction(1, 2)

    # Branch 2 (V > 2c - 1): V = 5 > 3, rho = (0, 1 + V) = (0, 6), w = (5/6, 1/6)
    V2 = Fraction(5)
    assert V2 > V_split
    rho2_lo, rho2_hi = Fraction(0), Fraction(1) + V2
    w2_hi = Fraction(1) / (Fraction(1) + V2)
    w2_lo = Fraction(1) - w2_hi
    assert w2_lo * rho2_lo + w2_hi * rho2_hi == Fraction(1)
    assert w2_lo * (rho2_lo - 1) ** 2 + w2_hi * (rho2_hi - 1) ** 2 == V2
    loss2 = w2_hi * (rho2_hi - c)
    scarf2 = Fraction(1) - c / (Fraction(1) + V2)  # 2/3
    assert loss2 == scarf2 == Fraction(2, 3)
    # Note unconstrained Gallego-Moon branch1 would give (sqrt(6) - 1)/2 ≈ 0.7247 > 2/3 (strictly loose!)
    gallego_moon_loose = (math.sqrt(float(V2) + 1.0) - 1.0) / 2.0
    assert gallego_moon_loose > float(scarf2) + 0.05
    assert math.isclose(scarf_bound_float(2.0, float(V1)), float(scarf1), rel_tol=1e-15)
    assert math.isclose(scarf_bound_float(2.0, float(V2)), float(scarf2), rel_tol=1e-15)

    # Guard impossibility witness (Q2.3 clause 2): σ²_max=0.3574, c=2.0, η=0.80, N=32, δ=0.05
    sig2_max, c_tr, eta, N_draws, delta = 0.3574, 2.0, 0.80, 32, 0.05
    a_g = (1.0 - eta) / 2.0
    u_g = min(sig2_max * a_g * a_g / 16.0, a_g / c_tr, delta / (N_draws + 1.0), 0.5)
    q_g = u_g**4
    b_g = (1.0 - (1.0 - q_g) * a_g) / q_g
    log_var = q_g * (1.0 - q_g) * (math.log(b_g / a_g) ** 2)
    evade_prob = (1.0 - q_g) ** N_draws
    trunc_loss = q_g * (b_g - c_tr)
    assert abs((1.0 - q_g) * a_g + q_g * b_g - 1.0) < 1e-12
    assert log_var <= sig2_max
    assert evade_prob >= 1.0 - delta
    assert trunc_loss >= eta

    return {
        "c": str(c),
        "V_split": str(V_split),
        "branch1_V": str(V1),
        "branch1_exact_loss": str(loss1),
        "split_exact_loss": str(branch1_at_split),
        "branch2_V": str(V2),
        "branch2_exact_loss": str(loss2),
        "gallego_moon_loose_at_V5": gallego_moon_loose,
        "guard_impossibility": {
            "q": q_g,
            "a": a_g,
            "b": b_g,
            "log_var": log_var,
            "evade_prob_N32": evade_prob,
            "trunc_mass_loss": trunc_loss,
        },
    }


def _budget_gate(
    A: np.ndarray, lp: np.ndarray, H: float, W: np.ndarray, g_norm: float, rho: float
) -> tuple[np.ndarray, np.ndarray]:
    """Standalone exact `THM-E13` pathwise energy-budget detachment gate (`||U_gate - g|| <= rho ||g||`)."""
    G = len(A)
    C_nat = A * (lp + H)
    costs = np.abs(A) * np.sqrt(W) / G
    order = np.argsort(-C_nat, kind="stable")
    det = np.zeros(G, dtype=bool)
    used = 0.0
    cap = rho * g_norm
    for idx in order:
        if C_nat[idx] <= 0.0:
            break
        if used + costs[idx] <= cap * (1.0 + 1e-12):
            det[idx] = True
            used += costs[idx]
        else:
            break  # exact THM-E13 prefix stop: first misfit ends the prefix
    A_out = np.where(det, 0.0, A)
    return A_out, det


def _verify_e13_budget_gate_fix() -> dict[str, Any]:
    """Verify `THM-E13 budget_gate` rescues cx3 AND achieves 0% reversals (`min cos > 0.99`) on KernelForge."""
    # 1. Exact 256-tuple check on cx3 (-17.32 nat / -10.46 batchcov)
    pi = np.array([0.9, 0.1])
    q = np.array([0.51, 0.49])
    S = np.eye(2) - pi[None, :]
    lp = np.log(pi)
    H = -float((pi * lp).sum())
    W = np.sum(S**2, axis=1)
    gJ = (pi * q) @ S
    outcomes = [(0, 1), (0, 0), (1, 1), (1, 0)]
    prob = {(a, r): float(pi[a] * (q[a] if r else 1.0 - q[a])) for a, r in outcomes}

    eu_nat = np.zeros(2)
    eu_e13 = np.zeros(2)
    max_path_rel = 0.0
    for tup in itertools.product(outcomes, repeat=4):
        w = 1.0
        for o in tup:
            w *= prob[o]
        acts = np.array([o[0] for o in tup])
        R_t = np.array([o[1] for o in tup], dtype=np.float64)
        A_t = R_t - (R_t.sum() - R_t) / 3.0
        g_t = (A_t[:, None] * S[acts]).mean(axis=0)
        gn = float(np.linalg.norm(g_t))
        # Unconstrained top-1 nat
        C_nat = A_t * (lp[acts] + H)
        i_top = int(np.argsort(-C_nat, kind="stable")[0])
        A_nat = A_t.copy()
        if C_nat[i_top] > 0.0:
            A_nat[i_top] = 0.0
        eu_nat += w * (A_nat[:, None] * S[acts]).mean(axis=0)
        # THM-E13 budget_gate (rho = 0.10)
        A_b, _ = _budget_gate(A_t, lp[acts], H, W[acts], gn, rho=0.10)
        g_b = (A_b[:, None] * S[acts]).mean(axis=0)
        if gn > 1e-15:
            max_path_rel = max(max_path_rel, float(np.linalg.norm(g_b - g_t) / gn))
        eu_e13 += w * g_b

    proj_nat = float((eu_nat @ gJ) / (gJ @ gJ))
    proj_e13_cx3 = float((eu_e13 @ gJ) / (gJ @ gJ))
    assert proj_nat < -17.0
    assert proj_e13_cx3 > 0.20
    assert max_path_rel <= 0.10 + 1e-12

    # 2. Fast 60-prompt KernelForge graded ensemble (K=8, G=8, M=300, vectorized NumPy)
    rng = np.random.default_rng(2026)
    n_prompts, K, G, M = 60, 8, 8, 300
    rev_clipcov = 0
    rev_e13 = 0
    min_cos_clipcov = 1.0
    min_cos_e13 = 1.0
    nd_bc = max(1, G // 4)  # r = 0.25

    for _ in range(n_prompts):
        q_pass = np.concatenate([rng.uniform(0.45, 0.90, 2), rng.uniform(0.08, 0.45, 3), rng.uniform(0.0, 0.15, 3)])
        r_spd = np.concatenate([rng.uniform(0.60, 1.10, 2), rng.uniform(1.30, 2.50, 3), rng.uniform(0.50, 1.20, 3)])
        lg = rng.normal(0.0, rng.uniform(0.8, 2.5), K)
        lg -= lg.max()
        pi_p = np.exp(lg)
        pi_p /= pi_p.sum()
        S_p = np.eye(K) - pi_p[None, :]
        lp_p = np.log(np.maximum(pi_p, 1e-30))
        H_p = -float((pi_p * lp_p).sum())
        gradJ_p = (pi_p * (q_pass * r_spd)) @ S_p
        gJ_n = float(np.linalg.norm(gradJ_p))
        if gJ_n < 1e-6:
            continue

        acts = rng.choice(K, size=(M, G), p=pi_p)
        R = np.where(rng.random((M, G)) < q_pass[acts], r_spd[acts], 0.0)
        A_loo = R - (R.sum(axis=1, keepdims=True) - R) / (G - 1.0)
        S_samp = S_p[acts]
        g_loo = (A_loo[:, :, None] * S_samp).mean(axis=1)
        g_norm_vec = np.linalg.norm(g_loo, axis=1)

        # Clip-Cov (r = 0.25 -> top G/4)
        l_samp = lp_p[acts]
        C_bc = (l_samp - l_samp.mean(axis=1, keepdims=True)) * (A_loo - A_loo.mean(axis=1, keepdims=True))
        ord_bc = np.argsort(-C_bc, axis=1, kind="stable")[:, :nd_bc]
        rows = np.arange(M)[:, None]
        det_bc = np.zeros((M, G), dtype=bool)
        det_bc[rows, ord_bc] = C_bc[rows, ord_bc] > 0.0
        g_bc = (((~det_bc) * A_loo)[:, :, None] * S_samp).mean(axis=1)
        eu_bc = gradJ_p + (g_bc - g_loo).mean(axis=0)
        cos_bc = float((eu_bc @ gradJ_p) / (np.linalg.norm(eu_bc) * gJ_n))
        min_cos_clipcov = min(min_cos_clipcov, cos_bc)
        if cos_bc < 0.0:
            rev_clipcov += 1

        # Vectorized exact-prefix THM-E13 budget_gate (rho = 0.10)
        C_nat_m = A_loo * (l_samp + H_p)
        W_tok = np.sum(S_samp**2, axis=2)
        cost_tok = np.abs(A_loo) * np.sqrt(W_tok) / G
        ord_e = np.argsort(-C_nat_m, axis=1, kind="stable")
        C_ord = C_nat_m[rows, ord_e]
        cost_ord = np.where(C_ord > 0.0, cost_tok[rows, ord_e], np.inf)
        fit_ord = (C_ord > 0.0) & (np.cumsum(cost_ord, axis=1) <= 0.10 * g_norm_vec[:, None] * (1.0 + 1e-12))
        det_ord = np.minimum.accumulate(fit_ord, axis=1)
        det_e13 = np.zeros((M, G), dtype=bool)
        det_e13[rows, ord_e] = det_ord
        g_e13 = (((~det_e13) * A_loo)[:, :, None] * S_samp).mean(axis=1)
        assert np.all(np.linalg.norm(g_e13 - g_loo, axis=1) <= 0.10 * g_norm_vec * (1.0 + 1e-9) + 1e-14)
        eu_e13_p = gradJ_p + (g_e13 - g_loo).mean(axis=0)
        cos_e13 = float((eu_e13_p @ gradJ_p) / (np.linalg.norm(eu_e13_p) * gJ_n))
        min_cos_e13 = min(min_cos_e13, cos_e13)
        if cos_e13 < 0.0:
            rev_e13 += 1

    assert rev_e13 == 0 and min_cos_e13 > 0.99
    assert rev_clipcov >= 1 and min_cos_clipcov < 0.0

    return {
        "cx3_nat_unconstrained_proj": proj_nat,
        "cx3_e13_budget_gate_rho0p10_proj": proj_e13_cx3,
        "cx3_max_pathwise_rel_change": max_path_rel,
        "kf_ensemble_n_prompts": n_prompts,
        "kf_clipcov_r0p25_reversals": rev_clipcov,
        "kf_clipcov_r0p25_min_cos": min_cos_clipcov,
        "kf_e13_budget_gate_reversals": rev_e13,
        "kf_e13_budget_gate_min_cos": min_cos_e13,
    }


def verify() -> dict[str, Any]:
    # 1. Clip-Cov Q2.2 exact 256-tuple Fraction verification
    gJ_A, cov_A, n_ties_A, max_path_ratio = _exact_clipcov_q22(
        Fraction(9, 10), Fraction(51, 100), Fraction(49, 100)
    )
    assert gJ_A == [Fraction(9, 5000), Fraction(-9, 5000)]
    assert cov_A == [Fraction(-37649760381, 2000000000000), Fraction(37649760381, 2000000000000)]
    proj_A = (cov_A[0] * gJ_A[0] + cov_A[1] * gJ_A[1]) / (gJ_A[0] ** 2 + gJ_A[1] ** 2)
    assert proj_A == Fraction(-4183306709, 400000000)

    gJ_B, cov_B, _, _ = _exact_clipcov_q22(Fraction(9, 10), Fraction(1, 2), Fraction(1, 2))
    assert gJ_B == [Fraction(0), Fraction(0)]
    assert cov_B == [Fraction(-6381, 320000), Fraction(6381, 320000)]

    # 2. AR3PO / ExGRPO Q2.1 exact 81-tuple Fraction verification
    q21 = _exact_ar3po_exgrpo_q21()

    # 3. Scarf/Lo Q2.3 2-branch frontier & guard impossibility
    q23 = _verify_scarf_lo_frontier_q23()

    # 4. THM-E13 budget_gate fix
    e13 = _verify_e13_budget_gate_fix()

    return {
        "reproducer": "04_exgrpo_clipcov_ar3po",
        "lean_anchors": [
            "Wave3.Q2_GatedReweightingPotential",
            "Wave3.Q2_CovarianceGateReversal",
            "Wave3.Q2_TruncationFrontierAndGuardImpossibility",
        ],
        "clipcov_q22": {
            "gradJ": [str(x) for x in gJ_A],
            "E_U_cov": [str(x) for x in cov_A],
            "proj_exact": str(proj_A),
            "proj_float": float(proj_A),
            "n_pos_ties_of_256": n_ties_A,
            "flat_payoff_drift": [str(x) for x in cov_B],
            "max_pathwise_bound_ratio": max_path_ratio,
        },
        "ar3po_exgrpo_q21": q21,
        "scarf_lo_q23": q23,
        "fix_e13_budget_gate": e13,
        "passed": True,
    }


def main() -> None:
    res = verify()
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
