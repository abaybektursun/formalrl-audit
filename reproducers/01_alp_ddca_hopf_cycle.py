#!/usr/bin/env python3
"""Reproducer 01: ALP/DDCA Non-Exact 1-Form, Multi-Context Frobenius Obstruction & Hopf Cycle.

Verifies exact rational Lean 4.36 theorems (`HaloUnified.Wave1.E9`, `THM-E9`) alongside
the zero-overhead exact fix (`THM-E9 Theorem LP`):
  1. Exact `softmax3(0, 0)` curl `dω = +βℓ₁/27` (`Fraction(1, 27)` at `β=ℓ₁=1`) directly
     from G=3 LOO tuple enumeration in exact `Fraction` arithmetic vs Theorem LP `0`.
  2. Single-context integrating factor `ω = Λ(J) dΨ` (`1/Λ(J)`) & equilibrium inversion:
     naive ALP converges to `p₀ = 7/12` (`U = 7/15`) vs true optimum `p₀* = 1/8` (`U = 507/1000`).
  3. Multi-context `B = 2` shared-parameter Frobenius non-integrability:
     `ω ∧ dω = β(2β + 1)/972 ≠ 0` at `θ = (0, 0, 0)` in exact `Fraction` vs Theorem LP `0`.
  4. Constructive `B = 3` supercritical Hopf limit cycle (continuous ODE + discrete `G = 4`
     LOO SGD) vs `THM-E9 Theorem LP` exact `0` curl (`≤ 1e-16`) and monotone ascent.
"""
from __future__ import annotations

import itertools
import json
import math
from fractions import Fraction
from typing import Any

import numpy as np


def _exact_softmax3_curl_from_tuples(
    beta: Fraction, l0: Fraction, l1: Fraction, mode: str, G: int = 3
) -> tuple[tuple[Fraction, Fraction], Fraction]:
    """Exact Fraction expectation and exterior derivative `∂₀F₁ - ∂₁F₀` at `softmax3(0, 0)`.

    Uses analytical differentiation of the G-tuple rollout expectation at `θ = (0, 0)`,
    where `p = (1/3, 1/3, 1/3)` and `∂_i p_a = p_a S_{a,i}`, `∂_i S_{a,j} = -p_j S_{j,i}`.
    """
    R = (Fraction(1), Fraction(0), Fraction(0))
    L = (Fraction(1), Fraction(2), Fraction(3))
    p = (Fraction(1, 3), Fraction(1, 3), Fraction(1, 3))
    # Score vectors S[a][j] = δ_{a,j} - p_j for j in {0, 1}
    S = tuple(
        tuple((Fraction(1) if a == j else Fraction(0)) - p[j] for j in range(2))
        for a in range(3)
    )

    val = [Fraction(0), Fraction(0)]
    # jac[i][j] = ∂_i F_j
    jac = [[Fraction(0), Fraction(0)], [Fraction(0), Fraction(0)]]

    for tup in itertools.product(range(3), repeat=G):
        w = Fraction(1, 3**G)
        Rs = [R[a] for a in tup]
        Ls = [L[a] for a in tup]
        sum_R = sum(Rs)
        sum_L = sum(Ls)
        # Sum of scores across the G samples: ∂_i (∏ p_k) / (∏ p_k) = ∑_k S[tup[k]][i]
        sum_S = [sum(S[a][i] for a in tup) for i in range(2)]

        for g in range(G):
            a = tup[g]
            r_loo = (sum_R - Rs[g]) / (G - 1)
            l_loo = (sum_L - Ls[g]) / (G - 1)
            if mode == "naive":
                adv = (Rs[g] - r_loo) - beta * (l0 + l1 * r_loo) * (Ls[g] - l_loo)
            elif mode == "thm_lp":
                adv = (Fraction(1) - beta * l1 * l_loo) * (Rs[g] - r_loo) - beta * (
                    l0 + l1 * r_loo
                ) * (Ls[g] - l_loo)
            else:
                raise ValueError(mode)
            coeff = w * adv / G
            for j in range(2):
                val[j] += coeff * S[a][j]
                for i in range(2):
                    # ∂_i (w * S[a][j]) = w * (sum_S[i] * S[a][j] - p[j] * S[j][i])
                    jac[i][j] += coeff * (sum_S[i] * S[a][j] - p[j] * S[j][i])

    curl = jac[0][1] - jac[1][0]
    return (val[0], val[1]), curl


def _verify_single_context_inversion() -> dict[str, Any]:
    """Exact Fraction verification of single-context integrating factor & equilibrium inversion."""
    # R = (1, 3/5, 0), L = (4, 1, 2), beta = 4/25 (beta * L_max = 16/25 < 1), l0 = 0, l1 = 1.
    R = (Fraction(1), Fraction(3, 5), Fraction(0))
    L = (Fraction(4), Fraction(1), Fraction(2))
    beta = Fraction(4, 25)

    # 1. Verify exact integrating-factor identity ω = Λ(J) dΨ at softmax3(0, 0):
    # dΨ = dJ / (β J) - dEL, Λ(J) = β J
    p = (Fraction(1, 3), Fraction(1, 3), Fraction(1, 3))
    S = tuple(
        tuple((Fraction(1) if a == j else Fraction(0)) - p[j] for j in range(2))
        for a in range(3)
    )
    J0 = sum(p[a] * R[a] for a in range(3))
    dJ0 = [sum(p[a] * R[a] * S[a][j] for a in range(3)) for j in range(2)]
    dEL0 = [sum(p[a] * L[a] * S[a][j] for a in range(3)) for j in range(2)]
    lam0 = beta * J0
    omega0 = [dJ0[j] - lam0 * dEL0[j] for j in range(2)]
    dPsi0 = [dJ0[j] / lam0 - dEL0[j] for j in range(2)]
    assert all(omega0[j] == lam0 * dPsi0[j] for j in range(2))

    # 2. On edge p_2 = 0 (p = (p0, 1 - p0, 0)):
    # J(p0) = (3 + 2*p0)/5, E[L](p0) = 1 + 3*p0
    def J_edge(p0: Fraction) -> Fraction:
        return p0 * R[0] + (Fraction(1) - p0) * R[1]

    def EL_edge(p0: Fraction) -> Fraction:
        return p0 * L[0] + (Fraction(1) - p0) * L[1]

    def U_edge(p0: Fraction) -> Fraction:
        return J_edge(p0) * (Fraction(1) - beta * EL_edge(p0))

    dJ_dp0 = R[0] - R[1]  # 2/5
    dEL_dp0 = L[0] - L[1]  # 3

    # Exact naive ALP stationary point: dJ/dp0 - beta * J(p0) * dEL/dp0 = 0 => p0 = 7/12
    p0_naive = Fraction(7, 12)
    omega_at_naive = dJ_dp0 - beta * J_edge(p0_naive) * dEL_dp0
    assert omega_at_naive == Fraction(0)

    # Exact Theorem LP stationary point: (1 - beta*EL)*dJ/dp0 - beta*J*dEL/dp0 = 0 => p0 = 1/8
    p0_true = Fraction(1, 8)
    dU_at_true = (Fraction(1) - beta * EL_edge(p0_true)) * dJ_dp0 - beta * J_edge(
        p0_true
    ) * dEL_dp0
    assert dU_at_true == Fraction(0)

    # Check concavity of U_edge: d²U/dp0² = -2 * beta * dJ_dp0 * dEL_dp0 < 0
    d2U = -2 * beta * dJ_dp0 * dEL_dp0
    assert d2U < 0

    U_naive = U_edge(p0_naive)
    U_true = U_edge(p0_true)
    assert U_naive == Fraction(7, 15)
    assert U_true == Fraction(507, 1000)
    assert U_true > U_naive

    # Check direction of naive ALP at p0_true: ω(1/8) > 0 (pushes AWAY from true optimum 1/8 toward 7/12!)
    omega_at_true = dJ_dp0 - beta * J_edge(p0_true) * dEL_dp0
    assert omega_at_true > 0

    return {
        "integrating_factor_verified": True,
        "p0_naive": str(p0_naive),
        "p0_true": str(p0_true),
        "U_at_p0_naive": str(U_naive),
        "U_at_p0_true": str(U_true),
        "U_loss_from_naive": str(U_true - U_naive),
        "omega_at_true_opt": str(omega_at_true),
    }


def _exact_b2_frobenius_at_zero(beta: Fraction, mode: str) -> tuple[list[Fraction], list[Fraction], Fraction]:
    """Exact Fraction `ω_batch`, `curl(ω_batch)`, and `ω_batch ∧ dω_batch` in ℝ³ at θ = (0, 0, 0).

    Context 1: logits (θ₀, θ₁, 0), R₁ = (1, 0, 0), L₁ = (1, 2, 3)
    Context 2: logits (θ₁, θ₂, 0), R₂ = (1, 0, 0), L₂ = (3, 1, 2)
    """
    contexts = [
        # (logit_map_3x3, R, L)
        (
            ((1, 0, 0), (0, 1, 0), (0, 0, 0)),
            (Fraction(1), Fraction(0), Fraction(0)),
            (Fraction(1), Fraction(2), Fraction(3)),
        ),
        (
            ((0, 1, 0), (0, 0, 1), (0, 0, 0)),
            (Fraction(1), Fraction(0), Fraction(0)),
            (Fraction(3), Fraction(1), Fraction(2)),
        ),
    ]
    p = (Fraction(1, 3), Fraction(1, 3), Fraction(1, 3))

    omega = [Fraction(0), Fraction(0), Fraction(0)]
    # jac[i][j] = ∂_i ω_j
    jac = [[Fraction(0)] * 3 for _ in range(3)]

    for M, R, L in contexts:
        M_bar = [sum(p[a] * M[a][i] for a in range(3)) for i in range(3)]
        S = [[Fraction(M[a][i]) - M_bar[i] for i in range(3)] for a in range(3)]

        # J, EL, dJ, dEL, Hess(J), Hess(EL) at θ = 0
        # For any f: ∂_j E[f] = ∑_a p_a f_a S_{a,j}
        # ∂_i ∂_j E[f] = ∑_a p_a f_a (S_{a,i} S_{a,j} - Cov_p(M_i, M_j))
        cov_M = [
            [sum(p[a] * S[a][i] * S[a][j] for a in range(3)) for j in range(3)]
            for i in range(3)
        ]

        J = sum(p[a] * R[a] for a in range(3))
        EL = sum(p[a] * L[a] for a in range(3))
        dJ = [sum(p[a] * R[a] * S[a][j] for a in range(3)) for j in range(3)]
        dEL = [sum(p[a] * L[a] * S[a][j] for a in range(3)) for j in range(3)]
        HJ = [
            [
                sum(p[a] * R[a] * (S[a][i] * S[a][j] - cov_M[i][j]) for a in range(3))
                for j in range(3)
            ]
            for i in range(3)
        ]
        HL = [
            [
                sum(p[a] * L[a] * (S[a][i] * S[a][j] - cov_M[i][j]) for a in range(3))
                for j in range(3)
            ]
            for i in range(3)
        ]

        for j in range(3):
            if mode == "naive":
                omega[j] += (dJ[j] - beta * J * dEL[j]) / 2
            elif mode == "thm_lp":
                omega[j] += ((Fraction(1) - beta * EL) * dJ[j] - beta * J * dEL[j]) / 2
            else:
                raise ValueError(mode)
            for i in range(3):
                if mode == "naive":
                    jac[i][j] += (HJ[i][j] - beta * (dJ[i] * dEL[j] + J * HL[i][j])) / 2
                else:
                    jac[i][j] += (
                        (Fraction(1) - beta * EL) * HJ[i][j]
                        - beta * dEL[i] * dJ[j]
                        - beta * dJ[i] * dEL[j]
                        - beta * J * HL[i][j]
                    ) / 2

    curl3 = [
        jac[1][2] - jac[2][1],
        jac[2][0] - jac[0][2],
        jac[0][1] - jac[1][0],
    ]
    helicity = sum(omega[i] * curl3[i] for i in range(3))
    return omega, curl3, helicity


def _verify_hopf_limit_cycle() -> dict[str, Any]:
    """Constructive B=3 KL-regularized Hopf limit cycle vs THM-E9 Theorem LP (pure NumPy)."""
    B = 3
    beta_v = 0.90
    c_vec = np.array([-0.8, 0.0, 0.0], dtype=np.float64)
    R_a = np.array([1.0, 0.0, 0.0], dtype=np.float64)
    L_a = np.array([0.2, 1.0, 0.0], dtype=np.float64)
    scale = 2.5
    M0 = np.array([[scale, 0.0], [0.0, scale], [0.0, 0.0]], dtype=np.float64)

    lg_ref = c_vec - c_vec.max()
    p_ref = np.exp(lg_ref)
    p_ref /= p_ref.sum()
    log_p_ref = np.log(p_ref)

    Ms = np.empty((B, 3, 2), dtype=np.float64)
    for k in range(B):
        ang = 2.0 * math.pi * k / B
        rot = np.array([[math.cos(ang), -math.sin(ang)], [math.sin(ang), math.cos(ang)]])
        Ms[k] = M0 @ rot

    Ms_l = Ms.tolist()
    c0, c1, c2 = c_vec.tolist()
    lp0, lp1, lp2 = log_p_ref.tolist()
    R_l = [1.0, 0.0, 0.0]
    L_l = [0.2, 1.0, 0.0]

    def eval_field_scalar(tx: float, ty: float, mode: str, kl_beta: float) -> tuple[float, float, float]:
        gx = gy = u_tot = 0.0
        for b in range(3):
            M = Ms_l[b]
            z0 = M[0][0] * tx + M[0][1] * ty + c0
            z1 = M[1][0] * tx + M[1][1] * ty + c1
            z2 = c2
            mz = z0 if z0 > z1 else z1
            if z2 > mz:
                mz = z2
            e0 = math.exp(z0 - mz)
            e1 = math.exp(z1 - mz)
            e2 = math.exp(z2 - mz)
            inv = 1.0 / (e0 + e1 + e2)
            p0 = e0 * inv
            p1 = e1 * inv
            p2 = e2 * inv
            jv = p0
            lv = 0.2 * p0 + p1
            mbx = p0 * M[0][0] + p1 * M[1][0]
            mby = p0 * M[0][1] + p1 * M[1][1]
            sx0, sy0 = M[0][0] - mbx, M[0][1] - mby
            sx1, sy1 = M[1][0] - mbx, M[1][1] - mby
            sx2, sy2 = -mbx, -mby
            gjx, gjy = p0 * sx0, p0 * sy0
            glx = 0.2 * p0 * sx0 + p1 * sx1
            gly = 0.2 * p0 * sy0 + p1 * sy1
            lr0 = math.log(max(p0, 1e-30)) - lp0
            lr1 = math.log(max(p1, 1e-30)) - lp1
            lr2 = math.log(max(p2, 1e-30)) - lp2
            klv = p0 * lr0 + p1 * lr1 + p2 * lr2
            gklx = p0 * lr0 * sx0 + p1 * lr1 * sx1 + p2 * lr2 * sx2
            gkly = p0 * lr0 * sy0 + p1 * lr1 * sy1 + p2 * lr2 * sy2
            u_tot += jv * (1.0 - beta_v * lv) - kl_beta * klv
            if mode == "naive":
                gx += gjx - beta_v * jv * glx - kl_beta * gklx
                gy += gjy - beta_v * jv * gly - kl_beta * gkly
            else:
                fac = 1.0 - beta_v * lv
                gx += fac * gjx - beta_v * jv * glx - kl_beta * gklx
                gy += fac * gjy - beta_v * jv * gly - kl_beta * gkly
        return gx / 3.0, gy / 3.0, u_tot / 3.0

    def eval_field(th: np.ndarray, mode: str, kl_beta: float) -> tuple[np.ndarray, float]:
        gx, gy, uv = eval_field_scalar(float(th[0]), float(th[1]), mode, kl_beta)
        return np.array([gx, gy], dtype=np.float64), uv

    def exact_jac_at_0(mode: str, kl_beta: float) -> np.ndarray:
        """Exact analytical Jacobian at θ = 0 (zero finite-difference noise!)."""
        p = p_ref
        J_mat = np.zeros((2, 2), dtype=np.float64)
        Jv = float(p @ R_a)
        Lv = float(p @ L_a)
        for k in range(B):
            M = Ms[k]
            Mbar = p @ M
            S = M - Mbar[None, :]
            cov_M = (p[:, None] * S).T @ S  # (2, 2)
            gJ = (p * R_a) @ S
            gL = (p * L_a) @ S
            # Hess(E[f]) = sum_a p_a f_a (S_a S_a^T - cov_M)
            HJ = ((p * R_a)[:, None] * S).T @ S - Jv * cov_M
            HL = ((p * L_a)[:, None] * S).T @ S - Lv * cov_M
            # At θ = 0, p == p_ref so log_ratio == 0 and Hess(KL) == Fisher == cov_M!
            HKL = cov_M
            if mode == "naive":
                J_mat += HJ - beta_v * (np.outer(gL, gJ) + Jv * HL) - kl_beta * HKL
            else:
                J_mat += (
                    (1.0 - beta_v * Lv) * HJ
                    - beta_v * (np.outer(gJ, gL) + np.outer(gL, gJ) + Jv * HL)
                    - kl_beta * HKL
                )
        return J_mat / B

    J_raw = exact_jac_at_0("naive", 0.0)
    J_kl1 = exact_jac_at_0("naive", 1.0) - J_raw
    sigma_raw = 0.5 * (J_raw[0, 0] + J_raw[1, 1])
    sigma_kl = -0.5 * (J_kl1[0, 0] + J_kl1[1, 1])
    kl_crit = sigma_raw / sigma_kl
    kl_b = 0.92 * kl_crit

    Jn = exact_jac_at_0("naive", kl_b)
    Jlp = exact_jac_at_0("lp", kl_b)
    en = np.linalg.eigvals(Jn)
    elp = np.linalg.eigvals(Jlp)
    curl_naive_0 = float(Jn[1, 0] - Jn[0, 1])
    curl_lp_0 = float(Jlp[1, 0] - Jlp[0, 1])

    assert en[0].real > 0.01 and abs(en[0].imag) > 0.05
    assert abs(curl_lp_0) <= 1e-16
    assert elp[0].real < 0 and elp[1].real < 0 and abs(elp[0].imag) <= 1e-16

    # RK4 ODE integrator (pure NumPy, fast & accurate)
    def integrate_rk4(y0: np.ndarray, mode: str, dt: float = 0.5, n_steps: int = 1000) -> tuple[np.ndarray, np.ndarray]:
        ys = np.empty((n_steps + 1, 2), dtype=np.float64)
        Us = np.empty(n_steps + 1, dtype=np.float64)
        y = y0.astype(np.float64).copy()
        ys[0] = y
        Us[0] = eval_field(y, mode, kl_b)[1]
        for s in range(n_steps):
            k1, _ = eval_field(y, mode, kl_b)
            k2, _ = eval_field(y + 0.5 * dt * k1, mode, kl_b)
            k3, _ = eval_field(y + 0.5 * dt * k2, mode, kl_b)
            k4, _ = eval_field(y + dt * k3, mode, kl_b)
            y = y + (dt / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)
            ys[s + 1] = y
            Us[s + 1] = eval_field(y, mode, kl_b)[1]
        return ys, Us

    ys_in, U_in = integrate_rk4(np.array([0.15, 0.0]), "naive")
    ys_out, _ = integrate_rk4(np.array([1.20, 0.0]), "naive")
    ys_lp, U_lp = integrate_rk4(np.array([0.15, 0.0]), "lp")

    late_in = ys_in[500:]
    late_out = ys_out[500:]
    r_in = np.linalg.norm(late_in, axis=1)
    r_out = np.linalg.norm(late_out, axis=1)
    ang_in = np.unwrap(np.arctan2(late_in[:, 1], late_in[:, 0]))
    ode_revs = abs(float((ang_in[-1] - ang_in[0]) / (2.0 * math.pi)))

    # Closed-loop work around 1 exact orbit of the limit cycle
    sgn = 1.0 if ang_in[-1] > ang_in[0] else -1.0
    i_per = int(np.searchsorted(sgn * (ang_in - ang_in[0]), 2.0 * math.pi))
    pts = late_in[: i_per + 1]
    work_naive = 0.0
    work_lp = 0.0
    for i in range(pts.shape[0] - 1):
        mid = 0.5 * (pts[i] + pts[i + 1])
        dth = pts[i + 1] - pts[i]
        work_naive += float(eval_field(mid, "naive", kl_b)[0] @ dth)
        work_lp += float(eval_field(mid, "lp", kl_b)[0] @ dth)

    assert ode_revs > 2.0
    assert abs(r_in.min() - r_out.min()) < 1e-2 and abs(r_in.max() - r_out.max()) < 1e-2
    assert work_naive > 0.10
    assert abs(work_lp) < 1e-3
    assert float(np.min(np.diff(U_lp))) >= -1e-15
    assert float(np.linalg.norm(ys_lp[-1])) < 5e-3

    # Fast pure-Python scalar discrete G=4 LOO Stochastic Policy-Gradient SGD (10,000 steps)
    rng = np.random.default_rng(2026)
    G_sgd = 4
    lr = 0.08
    n_steps = 10000
    u_draws_n = rng.random((n_steps, B, G_sgd)).tolist()
    u_draws_lp = rng.random((n_steps, B, G_sgd)).tolist()
    Ms_l = Ms.tolist()
    c0, c1, c2 = c_vec.tolist()
    lp0, lp1, lp2 = log_p_ref.tolist()
    R_l = [1.0, 0.0, 0.0]
    L_l = [0.2, 1.0, 0.0]

    def run_scalar_sgd(mode: str, u_all: list[list[list[float]]]) -> np.ndarray:
        tx, ty = 0.5, 0.0
        traj = np.empty((n_steps, 2), dtype=np.float64)
        for st in range(n_steps):
            u_step = u_all[st]
            gx = gy = 0.0
            for b in range(3):
                M = Ms_l[b]
                z0 = M[0][0] * tx + M[0][1] * ty + c0
                z1 = M[1][0] * tx + M[1][1] * ty + c1
                z2 = c2
                mz = z0 if z0 > z1 else z1
                if z2 > mz:
                    mz = z2
                e0 = math.exp(z0 - mz)
                e1 = math.exp(z1 - mz)
                e2 = math.exp(z2 - mz)
                inv = 1.0 / (e0 + e1 + e2)
                p0 = e0 * inv
                p1 = e1 * inv
                p2 = e2 * inv
                mbx = p0 * M[0][0] + p1 * M[1][0]
                mby = p0 * M[0][1] + p1 * M[1][1]
                sx0, sy0 = M[0][0] - mbx, M[0][1] - mby
                sx1, sy1 = M[1][0] - mbx, M[1][1] - mby
                sx2, sy2 = -mbx, -mby
                sx = (sx0, sx1, sx2)
                sy = (sy0, sy1, sy2)
                p01 = p0 + p1
                ub = u_step[b]
                a0 = 0 if ub[0] < p0 else (1 if ub[0] < p01 else 2)
                a1 = 0 if ub[1] < p0 else (1 if ub[1] < p01 else 2)
                a2 = 0 if ub[2] < p0 else (1 if ub[2] < p01 else 2)
                a3 = 0 if ub[3] < p0 else (1 if ub[3] < p01 else 2)
                acts = (a0, a1, a2, a3)
                r0, r1, r2, r3 = R_l[a0], R_l[a1], R_l[a2], R_l[a3]
                l0v, l1v, l2v, l3v = L_l[a0], L_l[a1], L_l[a2], L_l[a3]
                sr = r0 + r1 + r2 + r3
                sl = l0v + l1v + l2v + l3v
                rs = (r0, r1, r2, r3)
                ls = (l0v, l1v, l2v, l3v)
                pgx = pgy = 0.0
                for g in range(4):
                    rl = (sr - rs[g]) / 3.0
                    ll = (sl - ls[g]) / 3.0
                    if mode == "naive":
                        adv = (rs[g] - rl) - beta_v * rl * (ls[g] - ll)
                    else:
                        adv = (1.0 - beta_v * ll) * (rs[g] - rl) - beta_v * rl * (ls[g] - ll)
                    ag = acts[g]
                    pgx += adv * sx[ag]
                    pgy += adv * sy[ag]
                k0 = p0 * (math.log(max(p0, 1e-30)) - lp0)
                k1 = p1 * (math.log(max(p1, 1e-30)) - lp1)
                k2 = p2 * (math.log(max(p2, 1e-30)) - lp2)
                klx = k0 * sx0 + k1 * sx1 + k2 * sx2
                kly = k0 * sy0 + k1 * sy1 + k2 * sy2
                gx += 0.25 * pgx - kl_b * klx
                gy += 0.25 * pgy - kl_b * kly
            tx += lr * gx / 3.0
            ty += lr * gy / 3.0
            traj[st, 0] = tx
            traj[st, 1] = ty
        return traj

    traj_n = run_scalar_sgd("naive", u_draws_n)
    traj_lp = run_scalar_sgd("lp", u_draws_lp)

    ang_sgd_n = np.unwrap(np.arctan2(traj_n[2000:, 1], traj_n[2000:, 0]))
    sgd_revs_n = abs(float((ang_sgd_n[-1] - ang_sgd_n[0]) / (2.0 * math.pi)))
    ang_sgd_lp = np.unwrap(np.arctan2(traj_lp[2000:, 1], traj_lp[2000:, 0]))
    sgd_revs_lp = abs(float((ang_sgd_lp[-1] - ang_sgd_lp[0]) / (2.0 * math.pi)))
    mean_r_sgd_n = float(np.mean(np.linalg.norm(traj_n[2000:], axis=1)))
    mean_r_sgd_lp = float(np.mean(np.linalg.norm(traj_lp[2000:], axis=1)))
    mean_U_sgd_n = float(np.mean([eval_field(y, "naive", kl_b)[1] for y in traj_n[2000::20]]))
    mean_U_sgd_lp = float(np.mean([eval_field(y, "lp", kl_b)[1] for y in traj_lp[2000::20]]))

    assert sgd_revs_n > 5.0 and sgd_revs_lp < 2.0
    assert mean_r_sgd_n > 0.45 and mean_r_sgd_lp < mean_r_sgd_n - 0.15
    assert mean_U_sgd_lp > mean_U_sgd_n

    return {
        "B": B,
        "beta": beta_v,
        "kl_beta": float(kl_b),
        "naive_eig_real": float(en[0].real),
        "naive_eig_imag": float(abs(en[0].imag)),
        "naive_curl_at_0": curl_naive_0,
        "thm_lp_curl_at_0": curl_lp_0,
        "ode_revs_late": ode_revs,
        "ode_r_in_range": [float(r_in.min()), float(r_in.max())],
        "ode_r_out_range": [float(r_out.min()), float(r_out.max())],
        "cycle_work_naive": work_naive,
        "cycle_work_thm_lp": work_lp,
        "ode_lp_min_dU": float(np.min(np.diff(U_lp))),
        "ode_lp_U_final": float(U_lp[-1]),
        "sgd_G4_naive_revs": sgd_revs_n,
        "sgd_G4_lp_revs": sgd_revs_lp,
        "sgd_G4_naive_mean_r": mean_r_sgd_n,
        "sgd_G4_lp_mean_r": mean_r_sgd_lp,
        "sgd_G4_naive_mean_U": mean_U_sgd_n,
        "sgd_G4_lp_mean_U": mean_U_sgd_lp,
    }


def verify() -> dict[str, Any]:
    # 1. Exact Lean Wave1/E9 softmax3(0,0) curl via G=3 exact Fraction enumeration
    val_naive_1, curl_naive_1 = _exact_softmax3_curl_from_tuples(
        Fraction(1), Fraction(0), Fraction(1), mode="naive", G=3
    )
    val_lp_1, curl_lp_1 = _exact_softmax3_curl_from_tuples(
        Fraction(1), Fraction(0), Fraction(1), mode="thm_lp", G=3
    )
    assert curl_naive_1 == Fraction(1, 27)
    assert curl_lp_1 == Fraction(0)

    # Check scaling law dω = +βℓ₁/27 at non-unit rational parameters
    _, curl_naive_param = _exact_softmax3_curl_from_tuples(
        Fraction(3, 7), Fraction(1, 5), Fraction(2, 3), mode="naive", G=3
    )
    _, curl_lp_param = _exact_softmax3_curl_from_tuples(
        Fraction(3, 7), Fraction(1, 5), Fraction(2, 3), mode="thm_lp", G=3
    )
    assert curl_naive_param == Fraction(3, 7) * Fraction(2, 3) / 27
    assert curl_lp_param == Fraction(0)

    # 2. Single-context integrating factor & equilibrium inversion
    single_ctx = _verify_single_context_inversion()

    # 3. Multi-context B=2 Frobenius non-integrability ω ∧ dω = β(2β+1)/972
    frob_checks = {}
    for beta_f in (Fraction(1, 4), Fraction(1, 2), Fraction(1)):
        _, curl_n, hel_n = _exact_b2_frobenius_at_zero(beta_f, mode="naive")
        _, curl_l, hel_l = _exact_b2_frobenius_at_zero(beta_f, mode="thm_lp")
        expected_hel = beta_f * (2 * beta_f + 1) / 972
        assert hel_n == expected_hel and hel_n != 0
        assert curl_l == [Fraction(0), Fraction(0), Fraction(0)]
        assert hel_l == Fraction(0)
        frob_checks[str(beta_f)] = {
            "naive_helicity": str(hel_n),
            "expected_formula": str(expected_hel),
            "thm_lp_helicity": str(hel_l),
        }

    # 4. Constructive B=3 Hopf limit cycle vs THM-E9 Theorem LP
    hopf = _verify_hopf_limit_cycle()

    return {
        "reproducer": "01_alp_ddca_hopf_cycle",
        "lean_anchors": ["Wave1.E9_TheoremLP", "Wave1.E9_NonExactOneForm", "Wave1.E9_ConcreteWitness"],
        "softmax3_curl_beta1_l1_1_naive": str(curl_naive_1),
        "softmax3_curl_beta1_l1_1_thm_lp": str(curl_lp_1),
        "softmax3_val_naive": [str(x) for x in val_naive_1],
        "softmax3_val_thm_lp": [str(x) for x in val_lp_1],
        "single_context_inversion": single_ctx,
        "b2_frobenius_helicity": frob_checks,
        "hopf_limit_cycle": hopf,
        "passed": True,
    }


def main() -> None:
    res = verify()
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
