#!/usr/bin/env python3
"""
Executable counterexamples for kills/KILL-B3-nulling-conjectures.md  (problem B3).

    OMP_NUM_THREADS=1 python kills/kill_b3_counterexamples.py        (about 1 s; exits non-zero if a
                                                                      counterexample stops working)
Each function refutes one conjecture and returns the numbers quoted in the kill document.
Notation as in theorems/THM-B3-polar-double-sided-nulling.md.
"""
from __future__ import annotations
import json
import os
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "verify"))


def polar(M, tol=1e-12):
    U, s, Vt = np.linalg.svd(M, full_matrices=False)
    r = int((s > tol * max(1.0, s[0] if s.size else 1.0)).sum())
    return U[:, :r] @ Vt[:r]


def k1_post_projection_is_not_the_constrained_polar_factor():
    """B3-K1: N = P_U Polar(G) P_V is in general neither a partial isometry nor equal to Polar(P_U G P_V)."""
    rng = np.random.default_rng(0)
    m, n, k = 6, 9, 2
    G = rng.standard_normal((m, n))
    Uk, _ = np.linalg.qr(rng.standard_normal((m, k)))
    Vk, _ = np.linalg.qr(rng.standard_normal((n, k)))
    PU, PV = np.eye(m) - Uk @ Uk.T, np.eye(n) - Vk @ Vk.T
    N = PU @ polar(G) @ PV
    Qt = polar(PU @ G @ PV)
    sN = np.linalg.svd(N, compute_uv=False)
    s = np.linalg.svd(PU @ polar(G) @ Vk, compute_uv=False)
    pred = np.sort(np.concatenate([np.zeros(k), np.ones(m - 2 * k), np.sqrt(1 - s ** 2)]))[::-1]
    assert np.max(np.abs(sN - pred)) < 1e-12                 # exact spectrum of T4.1
    assert sN[m - k - 1] < 0.999 and np.linalg.norm(N - Qt, 2) > 1e-2
    # even when N IS a partial isometry of rank m-k (V_k orthogonal to row G) it differs from Qt
    G2 = rng.standard_normal((m, n))
    Vk2 = np.linalg.svd(G2)[2][m:m + k].T                    # in the null space of G2
    PV2 = np.eye(n) - Vk2 @ Vk2.T
    N2 = PU @ polar(G2) @ PV2
    s2 = np.linalg.svd(N2, compute_uv=False)
    assert np.max(np.abs(s2[:m - k] - 1)) < 1e-12 and np.linalg.norm(N2 - polar(PU @ G2 @ PV2), 2) > 1e-2
    return {"sigma(N)": sN.round(6).tolist(), "||N - Qt||_2": float(np.linalg.norm(N - Qt, 2)),
            "isometric-but-different ||N2 - Qt2||_2": float(np.linalg.norm(N2 - polar(PU @ G2 @ PV2), 2))}


def k2_full_rank_G_does_not_give_full_rank_H():
    """B3-K2: G = [I_2 0] has sigma = {1, 1}, yet with U_k = e_1, V_k = e_2: P_U G P_V = 0."""
    G = np.array([[1.0, 0, 0], [0, 1.0, 0]])
    Uk = np.array([[1.0], [0.0]])
    Vk = np.array([[0.0], [1.0], [0.0]])
    Gt = (np.eye(2) - Uk @ Uk.T) @ G @ (np.eye(3) - Vk @ Vk.T)
    assert np.all(Gt == 0.0) and np.linalg.matrix_rank(G) == 2
    return {"P_U G P_V": Gt.tolist()}


def k3_not_the_nearest_constrained_partial_isometry_of_free_rank():
    """B3-K3: G = diag(g, 0.2), U_k = V_k = e_1: Qt = e_2 e_2^T is at squared distance g^2 + 0.64,
    the feasible partial isometry Q = 0 at g^2 + 0.04."""
    g = 3.0
    G = np.diag([g, 0.2])
    e1 = np.array([[1.0], [0.0]])
    P = np.eye(2) - e1 @ e1.T
    Qt = polar(P @ G @ P)
    d_polar = np.linalg.norm(G - Qt, "fro") ** 2
    d_zero = np.linalg.norm(G, "fro") ** 2
    assert abs(d_polar - (g * g + 0.64)) < 1e-12 and abs(d_zero - (g * g + 0.04)) < 1e-12 and d_zero < d_polar
    return {"dist^2(G, Qt)": d_polar, "dist^2(G, 0)": d_zero}


def k4_fused_projection_is_not_cheaper():
    """B3-K4: FLOPs (2pqr per product) of forming P_U G P_V."""
    out = {}
    for (m, n, k) in ((256, 1024, 4), (256, 1024, 64), (8192, 32768, 16)):
        two_pass = 8 * k * m * n
        fused_literal = 10 * k * m * n + 4 * k * k * m
        fused_regrouped = 8 * k * m * n + 4 * k * k * m
        assert fused_literal > two_pass and fused_regrouped > two_pass
        out[f"m={m},n={n},k={k}"] = {"two_pass": two_pass, "fused_literal": fused_literal,
                                     "fused_regrouped": fused_regrouped}
    return out


def _stage(X, c):
    A = X @ X.T
    return (c[0] * np.eye(X.shape[0]) + c[1] * A + c[2] * A @ A) @ X


def _stage_bwd(X, c, R):
    A = X @ X.T
    Zs = R @ X.T
    Zs = Zs + Zs.T
    K = c[1] * Zs + c[2] * (Zs @ A + A @ Zs)
    return (c[0] * np.eye(X.shape[0]) + c[1] * A + c[2] * A @ A) @ R + K @ X


def k5_chain_cotangent_is_not_nulled_before_the_final_projection():
    """B3-K5: Xbar_0 of the chain has a component in range(U_k); only P_U Xbar_0 P_V is nulled."""
    rng = np.random.default_rng(1)
    m, n, k = 6, 9, 2
    c = (3.4445, -4.7750, 2.0315)
    G = rng.standard_normal((m, n))
    Uk, _ = np.linalg.qr(rng.standard_normal((m, k)))
    Vk, _ = np.linalg.qr(rng.standard_normal((n, k)))
    PU, PV = np.eye(m) - Uk @ Uk.T, np.eye(n) - Vk @ Vk.T
    X = PU @ G @ PV
    X = X / np.linalg.norm(X, 2)
    tape = []
    for _ in range(3):
        tape.append(X)
        X = _stage(X, c)
    R = rng.standard_normal((m, n))
    for Xt in reversed(tape):
        R = _stage_bwd(Xt, c, R)
    leak = float(np.linalg.norm(Uk.T @ R, 2))
    assert leak > 1e-2 and np.linalg.norm(Uk.T @ (PU @ R @ PV), 2) < 1e-12
    return {"||U_k^T Xbar_0||_2": leak}


def k6_small_forward_error_does_not_imply_small_adjoint_error():
    """B3-K6: scalar picture of T7.6 for f = p o p o p, p = (3.4445, -4.7750, 2.0315):
    max |f - 1| = 0.318 on [0.01, 1] (5 stages) while max |f'| is O(1..10)."""
    c = (3.4445, -4.7750, 2.0315)
    x = np.linspace(0.01, 1.0, 400001)
    out = {}
    for T in (3, 5):
        y, dy = x.copy(), np.ones_like(x)
        for _ in range(T):
            dy = dy * (c[0] + 3 * c[1] * y ** 2 + 5 * c[2] * y ** 4)
            y = c[0] * y + c[1] * y ** 3 + c[2] * y ** 5
        mask = np.abs(y - 1) <= 0.32                        # region where the forward error is 'converged'
        out[f"T={T}"] = {"max|f-1| on converged set": float(np.abs(y[mask] - 1).max()),
                         "max|f'| on converged set": float(np.abs(dy[mask]).max())}
        assert np.abs(dy[mask]).max() > 1.0 > np.abs(y[mask] - 1).max()
    return out


def k7_ambient_round_once_chain_repels_the_nulled_directions():
    """B3-K7: (1,8,7) engine, rigorous THM-B1 S_R chain (16 x 64, rho0 = 0.2), ambient coordinates
    (m, n, k) = (20, 68, 4): the 4 structurally-zero singular values grow to 1e-1 in 6 stages."""
    import b1_engine as eng
    data = json.load(open(os.path.join(ROOT, "benchmarks", "b1_minimax", "npr_chains.json")))
    ch = [c for c in data["rigorous"] if (c["m"], c["n"], c["rho0"], c["scheme"]) == (16, 64, 0.2, "SR")][0]
    rng = np.random.default_rng(0)
    p_, q_, k = 16, 64, 4
    m, n = p_ + k, q_ + k
    Uf, _ = np.linalg.qr(rng.standard_normal((m, m)))
    Vf, _ = np.linalg.qr(rng.standard_normal((n, n)))
    Uk, Up, Vk, Vp = Uf[:, :k], Uf[:, k:], Vf[:, :k], Vf[:, k:]
    s = np.clip(rng.uniform(0.2, 1.0, p_), 0.2 * (1 + 1e-5), 1.0)
    s[0] = 1.0
    A, _ = np.linalg.qr(rng.standard_normal((p_, p_)))
    B, _ = np.linalg.qr(rng.standard_normal((q_, p_)))
    H = (A * (s / (1 + 2e-6))) @ B.T
    amb = eng.run_chain((Up @ H @ Vp.T).astype(np.float32), ch)
    null = [float(np.linalg.svd(X.astype(np.float64), compute_uv=False)[p_]) for X in amb]
    red = eng.run_chain(H.astype(np.float32), ch)[-1].astype(np.float64)
    Q = Up @ red @ Vp.T
    assert null[-1] > 3e-2 and np.linalg.norm(Uk.T @ Q, 2) < 1e-13
    return {"null singular value per stage (ambient)": null,
            "||U_k^T Q||_2 (reduced coordinates)": float(np.linalg.norm(Uk.T @ Q, 2)),
            "orthogonality error (reduced)": float(np.max(np.abs(np.linalg.svd(red, compute_uv=False) - 1)))}


if __name__ == "__main__":
    res = {f.__name__: f() for f in (
        k1_post_projection_is_not_the_constrained_polar_factor,
        k2_full_rank_G_does_not_give_full_rank_H,
        k3_not_the_nearest_constrained_partial_isometry_of_free_rank,
        k4_fused_projection_is_not_cheaper,
        k5_chain_cotangent_is_not_nulled_before_the_final_projection,
        k6_small_forward_error_does_not_imply_small_adjoint_error,
        k7_ambient_round_once_chain_repels_the_nulled_directions)}
    print(json.dumps(res, indent=1))
    print("all 7 B3 counterexamples reproduced")
