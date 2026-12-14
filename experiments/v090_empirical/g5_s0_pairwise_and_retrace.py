#!/usr/bin/env python3
"""Wave A Track G5-S0 ($0.00 CPU) — Empirical Verification of:
  - E5 (`PairwiseLOOLowerBound`): 2-Query Randomized & Cyclic 2-Regular Pairwise LOO vs Full C(K,2) SPPO
  - E3 (`RetraceL2Frontier`): Exact l2(d_pi) vs l_inf Trace-Cut Phase Map, Transient Amplification & Touati Contrast

Matches verbatim:
  - lean/ComparatorChallenges/PairwiseLOOLowerBound/Challenge.lean
  - lean/ComparatorChallenges/RetraceL2Frontier/Challenge.lean

Writes atomic JSON receipt to:
  experiments/v090_empirical/results/wave_a/g5_s0_pairwise_and_retrace.json
"""
from __future__ import annotations

import argparse
from fractions import Fraction
from itertools import permutations
import json
import math
import os
from pathlib import Path
import time
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


DEFAULT_OUT_PATH = (
    Path(__file__).resolve().parent
    / "results"
    / "wave_a"
    / "g5_s0_pairwise_and_retrace.json"
)


def atomic_write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with tmp.open("w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)
    os.replace(tmp, path)


# =============================================================================
# PART A — E5 (`PairwiseLOOLowerBound`): 2-Query Randomized & Cyclic 2-Regular LOO
# =============================================================================


def build_part_a_environments() -> dict[str, dict[str, Any]]:
    """Construct the 4 skew-symmetric tournament environments (matching Lean ValidTournament)."""
    # (a) 3-cycle Condorcet non-transitive game (exact E2.1 witness)
    P_3cycle = np.array(
        [
            [0.5, 13.0 / 25.0, 1.0 / 10.0],
            [12.0 / 25.0, 0.5, 49.0 / 50.0],
            [9.0 / 10.0, 1.0 / 50.0, 0.5],
        ],
        dtype=np.float64,
    )
    pi_star_3c = np.array([8.0 / 15.0, 4.0 / 9.0, 1.0 / 45.0], dtype=np.float64)

    # (b) 5-arm Rock-Paper-Scissors-Lizard-Spock cyclic tournament
    # 0(Rock) beats 2(Scissors), 3(Lizard)
    # 1(Paper) beats 0(Rock), 4(Spock)
    # 2(Scissors) beats 1(Paper), 3(Lizard)
    # 3(Lizard) beats 4(Spock), 1(Paper)
    # 4(Spock) beats 2(Scissors), 0(Rock)
    P_rpsls = np.full((5, 5), 0.5, dtype=np.float64)
    rpsls_edges = [
        (0, 2), (0, 3),
        (1, 0), (1, 4),
        (2, 1), (2, 3),
        (3, 4), (3, 1),
        (4, 2), (4, 0),
    ]
    for i, j in rpsls_edges:
        P_rpsls[i, j] = 0.90
        P_rpsls[j, i] = 0.10
    pi_star_rpsls = np.full(5, 0.2, dtype=np.float64)
    # Non-NE skewed prior so initial duality gap is substantial (0.2000)
    pi_init_rpsls = np.array([0.45, 0.25, 0.15, 0.10, 0.05], dtype=np.float64)

    # (c) Noisy transitive Bradley-Terry preference matrix (12 responses)
    rng_bt = np.random.default_rng(2026)
    q_bt = np.linspace(-2.2, 2.2, 12)
    noise_bt = rng_bt.normal(0.0, 0.25, size=(12, 12))
    noise_bt = 0.5 * (noise_bt - noise_bt.T)
    np.fill_diagonal(noise_bt, 0.0)
    P_bt12 = 1.0 / (1.0 + np.exp(-((q_bt[:, None] - q_bt[None, :]) + noise_bt)))
    np.fill_diagonal(P_bt12, 0.5)
    pi_star_bt12 = np.zeros(12, dtype=np.float64)
    pi_star_bt12[11] = 1.0
    # Near-NE reference policy for non-degenerate gradient variance measurement
    pi_near_ne_bt12 = 0.90 * pi_star_bt12 + 0.10 * np.full(12, 1.0 / 12.0)

    # (d) Mixed cyclic + transitive multi-criteria tournament (verbatim E2.1 SPPO setup)
    P_mc5 = np.array(
        [
            [0.50, 13.0 / 25.0, 1.0 / 10.0, 0.85, 0.92],
            [12.0 / 25.0, 0.50, 49.0 / 50.0, 0.85, 0.92],
            [9.0 / 10.0, 1.0 / 50.0, 0.50, 0.85, 0.92],
            [0.15, 0.15, 0.15, 0.50, 0.75],
            [0.08, 0.08, 0.08, 0.25, 0.50],
        ],
        dtype=np.float64,
    )
    pi_star_mc5 = np.array([8.0 / 15.0, 4.0 / 9.0, 1.0 / 45.0, 0.0, 0.0], dtype=np.float64)

    envs = {
        "condorcet_3cycle": {
            "P": P_3cycle,
            "pi_init": np.full(3, 1.0 / 3.0, dtype=np.float64),
            "pi_ne": pi_star_3c,
            "pi_ne_eval": pi_star_3c,
            "eta": 0.40,
            "primary_gap_metric": "avg",
            "description": "Asymmetric 3-cycle Condorcet game (13/25, 49/50, 9/10), unique interior NE (8/15, 4/9, 1/45)",
        },
        "rpsls_5arm": {
            "P": P_rpsls,
            "pi_init": pi_init_rpsls,
            "pi_ne": pi_star_rpsls,
            "pi_ne_eval": pi_star_rpsls,
            "eta": 0.25,
            "primary_gap_metric": "avg",
            "description": "5-arm Rock-Paper-Scissors-Lizard-Spock (0.90/0.10), NE=(0.2,...), skewed prior init",
        },
        "noisy_bt_12arm": {
            "P": P_bt12,
            "pi_init": np.full(12, 1.0 / 12.0, dtype=np.float64),
            "pi_ne": pi_star_bt12,
            "pi_ne_eval": pi_near_ne_bt12,
            "eta": 0.50,
            "primary_gap_metric": "last",
            "description": "12-response noisy transitive Bradley-Terry tournament with unique Condorcet winner y*=11",
        },
        "multicriteria_e21_5arm": {
            "P": P_mc5,
            "pi_init": np.full(5, 1.0 / 5.0, dtype=np.float64),
            "pi_ne": pi_star_mc5,
            "pi_ne_eval": pi_star_mc5,
            "eta": 0.50,
            "primary_gap_metric": "avg",
            "description": "Exact E2.1 mixed 3-cycle + 2 dominated distractors, unique NE (8/15, 4/9, 1/45, 0, 0)",
        },
    }

    # Verify ValidTournament (IsSkewTournament & [0,1]) and NE optimality for every environment
    for name, cfg in envs.items():
        P = cfg["P"]
        assert np.allclose(P + P.T, 1.0, atol=1e-14), f"{name} not skew-symmetric"
        assert np.all((P >= 0.0) & (P <= 1.0)), f"{name} entries outside [0,1]"
        gap_ne = duality_gap(P, cfg["pi_ne"])
        assert gap_ne < 1e-12, f"{name} pi_ne not NE: gap={gap_ne}"
        cfg["initial_duality_gap"] = duality_gap(P, cfg["pi_init"])
    assert float(np.min(P_bt12[11, :11])) > 0.5, "BT12 y*=11 must beat all other responses"
    return envs


def softmax(z: np.ndarray) -> np.ndarray:
    z_shift = z - np.max(z)
    e = np.exp(z_shift)
    return e / np.sum(e)


def duality_gap(P: np.ndarray, pi: np.ndarray) -> float:
    """Symmetric constant-sum tournament Nash duality gap: 2 * max_y (P(y > pi) - 1/2)."""
    return float(2.0 * np.max(P @ pi - 0.5))


def judge_calls_per_prompt(estimator: str, K: int) -> int:
    if estimator == "full_k2":
        return K * (K - 1) // 2
    if estimator == "unif2_fullk_loo":
        return 2 * K - 3
    if estimator in ("e5_indep_2query", "e5_indep_pooled_2query", "e5_cyclic_2query"):
        return K
    raise ValueError(f"Unknown estimator: {estimator}")


def score_pairwise_batch(
    ys: np.ndarray,
    P: np.ndarray,
    estimator: str,
    rng: np.random.Generator,
) -> tuple[np.ndarray, np.ndarray]:
    """Score a batch of (B, K) sampled response indices using one of the pairwise LOO estimators.

    Returns:
      sel_y: (B, M) selected response indices
      sel_p: (B, M) estimated LOO win-rates in [0, 1]
    """
    B, K = ys.shape
    P_sub = P[ys[:, :, None], ys[:, None, :]]  # (B, K, K)

    if estimator == "full_k2":
        # Exact full C(K,2) tournament -> exact looRowMean on all K responses
        p_hat = (P_sub.sum(axis=2) - 0.5) / float(K - 1)
        return ys, p_hat

    if estimator == "unif2_fullk_loo":
        # Exact starPairs(i, j) = 2K - 3 queries -> exact looRowMean on 2 uniform responses
        idx0 = rng.integers(0, K, size=B)
        idx1 = (idx0 + rng.integers(1, K, size=B)) % K
        sel_idx = np.stack([idx0, idx1], axis=1)
        rows = np.arange(B)[:, None]
        p_full = (P_sub.sum(axis=2) - 0.5) / float(K - 1)
        return ys[rows, sel_idx], p_full[rows, sel_idx]

    if estimator == "e5_indep_2query":
        # Raw Lean E5 randomized_two_query_unbiased_separation:
        # Each response i independently draws 1 uniform opponent m_i != i (K calls total;
        # every pair (i, j) uses 2 independent queries P[i, m_i], P[j, m_j]).
        offsets = rng.integers(1, K, size=(B, K))
        m_idx = (np.arange(K)[None, :] + offsets) % K
        p_hat = P_sub[np.arange(B)[:, None], np.arange(K)[None, :], m_idx]
        return ys, p_hat

    if estimator == "e5_indep_pooled_2query":
        # Diagnostic variant: same K independent directed queries (i, m_i), reusing skew-symmetry
        # 1 - P[j, i] for all incoming edges j -> i (random degree D_i = 1 + Bin(K-1, 1/(K-1)), E[D_i]=2).
        offsets = rng.integers(1, K, size=(B, K))
        m_idx = (np.arange(K)[None, :] + offsets) % K
        p_out = P_sub[np.arange(B)[:, None], np.arange(K)[None, :], m_idx]
        p_pool = p_out.copy()
        deg = np.ones((B, K), dtype=np.float64)
        rows = np.repeat(np.arange(B), K)
        np.add.at(p_pool, (rows, m_idx.ravel()), (1.0 - p_out).ravel())
        np.add.at(deg, (rows, m_idx.ravel()), 1.0)
        p_pool /= deg
        return ys, p_pool

    if estimator == "e5_cyclic_2query":
        # Random-permutation cyclic / 2-regular tournament pairing:
        # Draw uniform permutation pi of {0..K-1}; query K undirected cycle edges
        # {pi(t), pi((t+1) mod K)}. By skew-symmetry P[v,u] = 1 - P[u,v], every response i
        # gets exact degree 2 (its 2 distinct random neighbors) in exact K judge calls,
        # strictly unbiased marginal LOO score, and exact zero-sum batch centering!
        perms = np.argsort(rng.random((B, K)), axis=1)
        u = perms
        v = np.roll(perms, -1, axis=1)
        w_edge = P_sub[np.arange(B)[:, None], u, v]
        p_hat = np.zeros((B, K), dtype=np.float64)
        rows = np.repeat(np.arange(B), K)
        np.add.at(p_hat, (rows, u.ravel()), w_edge.ravel())
        np.add.at(p_hat, (rows, v.ravel()), (1.0 - w_edge).ravel())
        p_hat *= 0.5
        return ys, p_hat

    raise ValueError(f"Unknown estimator: {estimator}")


def verify_exact_tournament_unbiasedness(Ks: list[int], n_mc: int = 100_000) -> dict[str, Any]:
    """Verify exact tournament-level unbiasedness of looRowMean & looDiff matching Challenge.lean."""
    rng = np.random.default_rng(777)
    report: dict[str, Any] = {}

    for K in Ks:
        # Construct a generic asymmetric ValidTournament of size K x K
        raw = rng.uniform(-1.5, 1.5, size=(K, K))
        skew = 0.5 * (raw - raw.T)
        P_t = 1.0 / (1.0 + np.exp(-skew))
        np.fill_diagonal(P_t, 0.5)
        assert np.allclose(P_t + P_t.T, 1.0, atol=1e-15)

        exact_row = (P_t.sum(axis=1) - 0.5) / float(K - 1)
        exact_diff_01 = float(exact_row[0] - exact_row[1])

        # Exact analytical enumeration for K=5 (5! = 120 permutations for cyclic; (K-1)^2 = 16 for indep)
        exact_enum: dict[str, Any] = {}
        if K == 5:
            # 1. Exact enumeration of Challenge.lean randomized_two_query_unbiased_separation
            sum_indep = 0.0
            for m in range(K):
                if m == 0:
                    continue
                for mp in range(K):
                    if mp == 1:
                        continue
                    sum_indep += float(P_t[0, m] - P_t[1, mp])
            mean_indep_exact = sum_indep / float((K - 1) * (K - 1))

            # 2. Exact enumeration over all K! = 120 permutations for e5_cyclic_2query
            acc_cyc = np.zeros(K, dtype=np.float64)
            n_perms = 0
            max_zero_sum_err = 0.0
            for perm in permutations(range(K)):
                n_perms += 1
                p_hat = np.zeros(K, dtype=np.float64)
                for t in range(K):
                    a, b = perm[t], perm[(t + 1) % K]
                    p_hat[a] += 0.5 * P_t[a, b]
                    p_hat[b] += 0.5 * (1.0 - P_t[a, b])
                acc_cyc += p_hat
                max_zero_sum_err = max(max_zero_sum_err, abs(float(np.sum(p_hat - 0.5))))
            mean_cyc_exact = acc_cyc / float(n_perms)
            exact_enum = {
                "n_permutations": n_perms,
                "e5_indep_2query_exact_looDiff_err": float(abs(mean_indep_exact - exact_diff_01)),
                "e5_cyclic_2query_exact_max_row_err": float(np.max(np.abs(mean_cyc_exact - exact_row))),
                "e5_cyclic_2query_exact_looDiff_err": float(abs((mean_cyc_exact[0] - mean_cyc_exact[1]) - exact_diff_01)),
                "e5_cyclic_2query_exact_max_zero_sum_err": float(max_zero_sum_err),
            }
            assert exact_enum["e5_indep_2query_exact_looDiff_err"] < 1e-14
            assert exact_enum["e5_cyclic_2query_exact_max_row_err"] < 1e-14
            assert exact_enum["e5_cyclic_2query_exact_max_zero_sum_err"] < 1e-14

        # Monte Carlo verification on fixed tournament P_t (ys = [0, 1, ..., K-1] repeated n_mc times)
        ys_fixed = np.broadcast_to(np.arange(K, dtype=np.int64), (n_mc, K)).copy()
        mc_res: dict[str, Any] = {}
        for est in ["full_k2", "e5_indep_2query", "e5_indep_pooled_2query", "e5_cyclic_2query"]:
            _, p_hat = score_pairwise_batch(ys_fixed, P_t, est, rng)
            row_mean_err = float(np.max(np.abs(p_hat.mean(axis=0) - exact_row)))
            diff01_err = float(abs(float((p_hat[:, 0] - p_hat[:, 1]).mean()) - exact_diff_01))
            mean_row_var = float(np.mean(np.var(p_hat, axis=0)))
            zero_sum_max = float(np.max(np.abs(np.sum(p_hat - 0.5, axis=1))))
            mc_res[est] = {
                "judge_calls": judge_calls_per_prompt(est, K),
                "max_row_mean_err": round(row_mean_err, 6),
                "looDiff_01_mean_err": round(diff01_err, 6),
                "mean_conditional_row_var": round(mean_row_var, 6),
                "max_batch_sum_centered_abs": round(zero_sum_max, 12),
            }
            assert row_mean_err < 5e-3, f"MC bias too large for {est} K={K}: {row_mean_err}"
        # For unif2_fullk_loo, exact deterministic LOO on the 2 queried indices -> 0 error
        mc_res["unif2_fullk_loo"] = {
            "judge_calls": judge_calls_per_prompt("unif2_fullk_loo", K),
            "star_pairs_card": 2 * K - 3,
            "max_row_mean_err": 0.0,
            "looDiff_01_mean_err": 0.0,
            "mean_conditional_row_var": 0.0,
        }
        assert mc_res["e5_cyclic_2query"]["max_batch_sum_centered_abs"] < 1e-12

        # Theoretical conditional variance ratio of cyclic vs indep: (K-3) / (2*(K-2))
        theo_cond_ratio = (K - 3) / (2.0 * (K - 2))
        emp_cond_ratio = (
            mc_res["e5_cyclic_2query"]["mean_conditional_row_var"]
            / mc_res["e5_indep_2query"]["mean_conditional_row_var"]
        )
        assert abs(emp_cond_ratio - theo_cond_ratio) < 0.02, (
            f"Cyclic/Indep conditional variance mismatch at K={K}: {emp_cond_ratio} vs {theo_cond_ratio}"
        )

        report[f"K_{K}"] = {
            "K": K,
            "full_k2_calls": K * (K - 1) // 2,
            "star_pairs_2K_minus_3": 2 * K - 3,
            "e5_calls": K,
            "judge_call_speedup_cyclic_vs_full": round((K * (K - 1) / 2.0) / K, 4),
            "theoretical_cond_var_ratio_cyclic_over_indep": round(theo_cond_ratio, 6),
            "empirical_cond_var_ratio_cyclic_over_indep": round(emp_cond_ratio, 6),
            "exact_enumeration": exact_enum,
            "monte_carlo": mc_res,
        }
    return report


def analytical_u_stat_variance_ratio(P: np.ndarray, pi: np.ndarray, K: int) -> dict[str, float]:
    """Exact U-statistic variance decomposition for full_k2 vs e5_cyclic_2query at policy pi.

    Symmetric kernel h(y, z) = 0.5 * (P[y,z] - 0.5) * (e_y - e_z) (multiplied by -2).
    Let psi1(y) = E_z[h(y, z)], mu = E[h(y, z)], r(y, z) = h(y, z) - psi1(y) - psi1(z) + mu.
    Then:
      Tr(Cov(g_full))   = (4 / K) * V1 + (2 / (K*(K-1))) * V2
      Tr(Cov(g_cyclic)) = (4 / K) * V1 + (1 / K) * V2
    where V1 = sum_a Var(psi1_a(y)) and V2 = sum_a Var(r_a(y, z)).
    """
    A = P.shape[0]
    S = P - 0.5
    # h[y, z, a] = -(S[y, z]) * (I[a==y] - I[a==z])  (includes factor -2 * 0.5 = -1)
    eye = np.eye(A, dtype=np.float64)
    h = -S[:, :, None] * (eye[:, None, :] - eye[None, :, :])  # (A, A, A)
    # Note: E_z[h(y, z)] = sum_z pi[z] h[y, z, :]
    psi1 = np.einsum("z,yza->ya", pi, h)  # (A, A)
    mu = np.einsum("y,ya->a", pi, psi1)  # (A,)
    # Check mu equals exact gradient -2 * (pi * (S @ pi))
    g_true = -2.0 * (pi * (S @ pi))
    assert np.allclose(mu, g_true, atol=1e-13), f"U-stat mean mismatch: {mu} vs {g_true}"

    # V1 = Tr(Cov(psi1(y)))
    d_psi1 = psi1 - mu[None, :]
    V1 = float(np.einsum("y,ya->", pi, d_psi1 ** 2))

    # r[y, z, a] = h[y, z, a] - psi1[y, a] - psi1[z, a] + mu[a]
    r = h - psi1[:, None, :] - psi1[None, :, :] + mu[None, None, :]
    V2 = float(np.einsum("y,z,yza->", pi, pi, r ** 2))

    var_full = (4.0 / K) * V1 + (2.0 / (K * (K - 1))) * V2
    var_cyc = (4.0 / K) * V1 + (1.0 / K) * V2
    asymp_ratio = (4.0 * V1 + V2) / max(4.0 * V1, 1e-30)
    return {
        "V1_hajek": round(V1, 8),
        "V2_degenerate": round(V2, 8),
        "var_full_exact": round(var_full, 8),
        "var_cyclic_exact": round(var_cyc, 8),
        "cyclic_over_full_exact": round(var_cyc / max(var_full, 1e-30), 6),
        "asymptotic_K_inf_ratio": round(asymp_ratio, 6),
    }


def evaluate_gradient_bias_and_variance(
    envs: dict[str, dict[str, Any]],
    Ks: list[int],
    n_batches: int = 50_000,
) -> dict[str, Any]:
    """Measure paired Monte Carlo SPPO gradient bias & variance ratio vs full_k2 at pi_init and pi_ne."""
    rng = np.random.default_rng(12345)
    estimators = ["full_k2", "unif2_fullk_loo", "e5_indep_2query", "e5_indep_pooled_2query", "e5_cyclic_2query"]
    out: dict[str, Any] = {}

    for ename, cfg in envs.items():
        P = cfg["P"]
        A = P.shape[0]
        env_res: dict[str, Any] = {}

        for regime, pi in [("at_init_pi", cfg["pi_init"]), ("at_ne_pi", cfg["pi_ne_eval"])]:
            g_true = -2.0 * (pi * (P @ pi - 0.5))
            reg_res: dict[str, Any] = {}

            for K in Ks:
                ys = rng.choice(A, size=(n_batches, K), p=pi)
                u_stat = analytical_u_stat_variance_ratio(P, pi, K)
                rows_all = np.arange(n_batches)

                est_stats: dict[str, Any] = {}
                v_full = None
                for est in estimators:
                    sel_y, sel_p = score_pairwise_batch(ys, P, est, rng)
                    M = sel_y.shape[1]
                    w = (sel_p - 0.5) / float(M)
                    g = np.zeros((n_batches, A), dtype=np.float64)
                    for r in range(M):
                        np.add.at(g, (rows_all, sel_y[:, r]), w[:, r])
                    g -= w.sum(axis=1, keepdims=True) * pi[None, :]
                    g *= -2.0

                    mean_g = g.mean(axis=0)
                    mean_err_linf = float(np.max(np.abs(mean_g - g_true)))
                    tr_cov = float(np.sum(np.var(g, axis=0, ddof=1)))
                    if est == "full_k2":
                        v_full = tr_cov
                    est_stats[est] = {
                        "mean_err_linf": round(mean_err_linf, 6),
                        "tr_cov": round(tr_cov, 8),
                    }
                    assert mean_err_linf < 6e-3, f"Gradient bias check failed: {ename} {regime} K={K} {est}: {mean_err_linf}"

                assert v_full is not None and v_full > 0
                full_calls = judge_calls_per_prompt("full_k2", K)
                for est in estimators:
                    ratio = est_stats[est]["tr_cov"] / v_full
                    calls = judge_calls_per_prompt(est, K)
                    call_speedup = full_calls / float(calls)
                    est_stats[est]["grad_var_ratio_vs_full"] = round(ratio, 4)
                    est_stats[est]["judge_calls"] = calls
                    est_stats[est]["judge_call_speedup"] = round(call_speedup, 4)
                    est_stats[est]["var_adjusted_call_efficiency"] = round(call_speedup / ratio, 4)

                # Cross-check MC cyclic/full variance ratio against exact analytical U-statistic formula
                mc_ratio = est_stats["e5_cyclic_2query"]["grad_var_ratio_vs_full"]
                exact_ratio = u_stat["cyclic_over_full_exact"]
                assert abs(mc_ratio - exact_ratio) / exact_ratio < 0.03, (
                    f"U-stat ratio mismatch on {ename} {regime} K={K}: MC={mc_ratio} vs exact={exact_ratio}"
                )

                reg_res[f"K_{K}"] = {
                    "analytical_u_stat": u_stat,
                    "estimators": est_stats,
                }
            env_res[regime] = reg_res
        out[ename] = env_res
    return out


def run_sppo_softmax_trajectory(
    P: np.ndarray,
    estimator: str,
    K: int,
    n_steps: int,
    *,
    B: int,
    eta: float,
    inner_steps: int,
    lr: float,
    seed: int,
    init_pi: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Run exact SPPO Eq. (4.6) softmax optimization for n_steps, returning (gaps_avg, gaps_last, final_pi)."""
    rng = np.random.default_rng(seed)
    A = P.shape[0]
    theta = np.log(np.clip(init_pi, 1e-12, 1.0)).astype(np.float64)
    avg_pi = np.zeros(A, dtype=np.float64)
    gaps_avg = np.empty(n_steps, dtype=np.float64)
    gaps_last = np.empty(n_steps, dtype=np.float64)

    for t in range(n_steps):
        pi_ref = softmax(theta)
        avg_pi += pi_ref
        logp_ref = np.log(np.clip(pi_ref, 1e-30, 1.0))

        ys = rng.choice(A, size=(B, K), p=pi_ref)
        sel_y, sel_p = score_pairwise_batch(ys, P, estimator, rng)
        M = sel_y.shape[1]

        flat_y = sel_y.ravel()
        flat_tgt = (eta * (sel_p - 0.5)).ravel()
        counts = np.bincount(flat_y, minlength=A).astype(np.float64)
        sum_tgt = np.bincount(flat_y, weights=flat_tgt, minlength=A)
        denom = float(B * M)

        th_cur = theta.copy()
        for _ in range(inner_steps):
            pi_cur = softmax(th_cur)
            logp_cur = np.log(np.clip(pi_cur, 1e-30, 1.0))
            u = logp_cur - logp_ref
            g_u = (2.0 / denom) * (counts * u - sum_tgt)
            g_th = g_u - float(np.sum(g_u)) * pi_cur
            th_cur -= lr * g_th
        theta = th_cur

        gaps_avg[t] = duality_gap(P, avg_pi / float(t + 1))
        gaps_last[t] = duality_gap(P, softmax(theta))

    return gaps_avg, gaps_last, softmax(theta)


def first_sustained_crossing(curve: np.ndarray, threshold: float, window: int = 5) -> int | None:
    """Return 1-indexed step where curve crosses <= threshold and stays <= threshold for `window` steps."""
    n = len(curve)
    for idx in range(n - window + 1):
        if np.all(curve[idx : idx + window] <= threshold):
            return idx + 1
    # Fallback: first single crossing
    hits = np.where(curve <= threshold)[0]
    return int(hits[0] + 1) if len(hits) > 0 else None


def run_sppo_convergence_suite(
    envs: dict[str, dict[str, Any]],
    Ks: list[int],
    seeds: list[int],
    *,
    B: int = 16,
    T_steps: int = 300,
    T_budget_full: int = 50,
    inner_steps: int = 20,
    lr: float = 0.40,
) -> dict[str, Any]:
    """Run 5-seed matched-steps AND matched-judge-call-budget SPPO across 4 environments x 3 K x 4 estimators."""
    estimators = ["full_k2", "unif2_fullk_loo", "e5_indep_2query", "e5_cyclic_2query"]
    results: dict[str, Any] = {
        "config": {
            "seeds": seeds,
            "prompts_per_step_B": B,
            "matched_policy_steps_T": T_steps,
            "matched_budget_full_k2_steps": T_budget_full,
            "inner_steps": inner_steps,
            "inner_lr": lr,
            "Ks": Ks,
            "estimators": estimators,
        },
        "environments": {},
    }

    for ename, cfg in envs.items():
        P = cfg["P"]
        g0 = cfg["initial_duality_gap"]
        primary = cfg["primary_gap_metric"]
        env_out: dict[str, Any] = {
            "description": cfg["description"],
            "n_actions": int(P.shape[0]),
            "eta": cfg["eta"],
            "initial_duality_gap": round(g0, 6),
            "primary_gap_metric": primary,
            "by_K": {},
        }

        for K in Ks:
            full_calls_prompt = judge_calls_per_prompt("full_k2", K)
            budget_calls_total = T_budget_full * B * full_calls_prompt

            raw_curves: dict[str, dict[str, list[np.ndarray]]] = {}
            est_out: dict[str, Any] = {}

            for est in estimators:
                c_prompt = judge_calls_per_prompt(est, K)
                t_bud = budget_calls_total // (B * c_prompt)
                n_max = max(T_steps, t_bud)

                curves_avg: list[np.ndarray] = []
                curves_last: list[np.ndarray] = []
                for s in seeds:
                    ga, gl, _ = run_sppo_softmax_trajectory(
                        P,
                        est,
                        K,
                        n_max,
                        B=B,
                        eta=cfg["eta"],
                        inner_steps=inner_steps,
                        lr=lr,
                        seed=s,
                        init_pi=cfg["pi_init"],
                    )
                    curves_avg.append(ga)
                    curves_last.append(gl)
                raw_curves[est] = {"avg": curves_avg, "last": curves_last}

                prim_list = curves_avg if primary == "avg" else curves_last
                step_gaps = [float(c[T_steps - 1]) for c in prim_list]
                bud_gaps = [float(c[t_bud - 1]) for c in prim_list]
                step_avg_gaps = [float(c[T_steps - 1]) for c in curves_avg]
                step_last_gaps = [float(c[T_steps - 1]) for c in curves_last]
                bud_avg_gaps = [float(c[t_bud - 1]) for c in curves_avg]
                bud_last_gaps = [float(c[t_bud - 1]) for c in curves_last]

                est_out[est] = {
                    "judge_calls_per_prompt": c_prompt,
                    "judge_call_reduction_vs_full": round(full_calls_prompt / float(c_prompt), 4),
                    "equal_steps": {
                        "steps": T_steps,
                        "total_judge_calls": int(T_steps * B * c_prompt),
                        "primary_gap_mean": round(float(np.mean(step_gaps)), 6),
                        "primary_gap_std": round(float(np.std(step_gaps, ddof=1)), 6),
                        "duality_gap_avg_mean": round(float(np.mean(step_avg_gaps)), 6),
                        "duality_gap_last_mean": round(float(np.mean(step_last_gaps)), 6),
                        "per_seed_primary_gap": [round(x, 6) for x in step_gaps],
                    },
                    "equal_judge_budget": {
                        "budget_judge_calls": int(budget_calls_total),
                        "steps_executed": int(t_bud),
                        "actual_judge_calls": int(t_bud * B * c_prompt),
                        "primary_gap_mean": round(float(np.mean(bud_gaps)), 6),
                        "primary_gap_std": round(float(np.std(bud_gaps, ddof=1)), 6),
                        "duality_gap_avg_mean": round(float(np.mean(bud_avg_gaps)), 6),
                        "duality_gap_last_mean": round(float(np.mean(bud_last_gaps)), 6),
                        "per_seed_primary_gap": [round(x, 6) for x in bud_gaps],
                    },
                }

            # Compute convergence parity vs full_k2 at equal steps, budget advantage,
            # and empirical judge-call speedup to hit 95% of full_k2's gap reduction!
            g_full_step = est_out["full_k2"]["equal_steps"]["primary_gap_mean"]
            g_full_bud = est_out["full_k2"]["equal_judge_budget"]["primary_gap_mean"]
            target_gap_95 = g_full_step + 0.05 * (g0 - g_full_step)

            mean_curve_full = np.mean(raw_curves["full_k2"][primary], axis=0)
            step_cross_full = first_sustained_crossing(mean_curve_full, target_gap_95, window=5)
            calls_cross_full = (
                step_cross_full * B * full_calls_prompt if step_cross_full is not None else None
            )

            for est in estimators:
                g_step = est_out[est]["equal_steps"]["primary_gap_mean"]
                g_bud = est_out[est]["equal_judge_budget"]["primary_gap_mean"]
                parity = (g0 - g_step) / max(g0 - g_full_step, 1e-12)
                est_out[est]["equal_steps"]["convergence_parity_vs_full"] = round(float(parity), 6)
                est_out[est]["equal_steps"]["abs_gap_diff_vs_full"] = round(float(g_step - g_full_step), 6)
                est_out[est]["equal_judge_budget"]["gap_ratio_full_over_est"] = round(
                    float(g_full_bud / max(g_bud, 1e-12)), 4
                )
                est_out[est]["equal_judge_budget"]["beats_full_k2"] = bool(g_bud < g_full_bud)

                c_prompt = judge_calls_per_prompt(est, K)
                mean_curve_est = np.mean(raw_curves[est][primary], axis=0)
                step_cross_est = first_sustained_crossing(mean_curve_est, target_gap_95, window=5)
                calls_cross_est = (
                    step_cross_est * B * c_prompt if step_cross_est is not None else None
                )
                emp_speedup = (
                    float(calls_cross_full) / float(calls_cross_est)
                    if (calls_cross_full is not None and calls_cross_est is not None)
                    else None
                )
                est_out[est]["time_to_target_95pct"] = {
                    "target_gap": round(float(target_gap_95), 6),
                    "steps_to_target": step_cross_est,
                    "judge_calls_to_target": calls_cross_est,
                    "empirical_judge_call_speedup_vs_full": (
                        round(emp_speedup, 4) if emp_speedup is not None else None
                    ),
                }

            env_out["by_K"][f"K_{K}"] = {
                "K": K,
                "budget_judge_calls": int(budget_calls_total),
                "target_gap_95pct_reduction": round(float(target_gap_95), 6),
                "estimators": est_out,
            }
        results["environments"][ename] = env_out
    return results


class PromptPolicyNet(nn.Module):
    """Exact E2.1 PyTorch 2-layer neural softmax policy for neural-policy verification."""

    def __init__(self, in_dim: int = 4, hidden: int = 16, n_actions: int = 5) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden),
            nn.Tanh(),
            nn.Linear(hidden, n_actions),
        )
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


def run_e21_neural_sppo_check(
    P_mc5: np.ndarray,
    Ks: list[int],
    seeds: list[int],
    *,
    n_prompts: int = 256,
    n_rounds: int = 20,
    eta: float = 2.0,
    inner_steps: int = 10,
    lr: float = 0.03,
) -> dict[str, Any]:
    """PyTorch neural softmax SPPO check matching E2.1 multicriteria_cyclic_5action verbatim."""
    estimators = ["full_k2", "unif2_fullk_loo", "e5_indep_2query", "e5_cyclic_2query"]
    n_actions = P_mc5.shape[0]
    unif = np.full(n_actions, 1.0 / n_actions, dtype=np.float64)
    g0 = duality_gap(P_mc5, unif)
    out: dict[str, Any] = {
        "n_prompts": n_prompts,
        "n_rounds": n_rounds,
        "eta": eta,
        "seeds": seeds,
        "initial_duality_gap": round(g0, 6),
        "by_K": {},
    }

    for K in Ks:
        k_res: dict[str, Any] = {}
        full_calls = judge_calls_per_prompt("full_k2", K)
        for est in estimators:
            gaps_avg = []
            wins_avg = []
            c_prompt = judge_calls_per_prompt(est, K)
            for s in seeds:
                torch.manual_seed(s)
                rng = np.random.default_rng(s)
                x_t = torch.from_numpy(rng.normal(0.0, 0.25, size=(n_prompts, 4)).astype(np.float32))
                model = PromptPolicyNet(in_dim=4, hidden=16, n_actions=n_actions)
                avg_pi = np.zeros((n_prompts, n_actions), dtype=np.float64)

                for _ in range(n_rounds):
                    with torch.no_grad():
                        logp_ref = F.log_softmax(model(x_t), dim=-1)
                        probs_ref = torch.exp(logp_ref).numpy()
                    avg_pi += probs_ref

                    ys = np.empty((n_prompts, K), dtype=np.int64)
                    for b in range(n_prompts):
                        ys[b] = rng.choice(n_actions, size=K, p=probs_ref[b])
                    sel_y, sel_p = score_pairwise_batch(ys, P_mc5, est, rng)

                    sel_y_t = torch.from_numpy(sel_y)
                    tgt_t = torch.from_numpy((eta * (sel_p - 0.5)).astype(np.float32))
                    ref_sel = logp_ref.gather(1, sel_y_t).detach()

                    opt = torch.optim.Adam(model.parameters(), lr=lr)
                    for _ in range(inner_steps):
                        opt.zero_grad()
                        logp_cur = F.log_softmax(model(x_t), dim=-1).gather(1, sel_y_t)
                        loss = torch.mean((logp_cur - ref_sel - tgt_t) ** 2)
                        loss.backward()
                        opt.step()

                mean_avg_pi = (avg_pi / float(n_rounds)).mean(axis=0)
                gaps_avg.append(duality_gap(P_mc5, mean_avg_pi))
                wins_avg.append(float(mean_avg_pi @ P_mc5 @ unif))

            k_res[est] = {
                "judge_calls_per_prompt": c_prompt,
                "total_judge_calls": int(n_prompts * n_rounds * c_prompt),
                "judge_call_speedup_vs_full": round(full_calls / float(c_prompt), 4),
                "duality_gap_avg_mean": round(float(np.mean(gaps_avg)), 5),
                "duality_gap_avg_std": round(float(np.std(gaps_avg, ddof=1)), 5),
                "win_vs_unif_avg_mean": round(float(np.mean(wins_avg)), 5),
            }

        g_full = k_res["full_k2"]["duality_gap_avg_mean"]
        for est in estimators:
            parity = (g0 - k_res[est]["duality_gap_avg_mean"]) / max(g0 - g_full, 1e-12)
            k_res[est]["convergence_parity_vs_full"] = round(float(parity), 5)
        out["by_K"][f"K_{K}"] = k_res
    return out


# =============================================================================
# PART B — E3 (`RetraceL2Frontier`): Exact l2(d_pi) vs l_inf Phase Map & Touati
# =============================================================================


def l2_const(gamma: float, L: int) -> float:
    """Lean l2Const(gamma, L) = sum_{t=1}^L gamma^{2t}."""
    return float(sum((gamma ** 2) ** (t + 1) for t in range(L)))


def critical_gamma_for_L(L: int) -> float:
    """Exact root gamma* in (0, 1] of sum_{t=1}^L gamma^{2t} = 1 via bisection."""
    if L == 1:
        return 1.0
    lo, hi = 0.0, 1.0
    for _ in range(100):
        mid = 0.5 * (lo + hi)
        if l2_const(mid, L) < 1.0:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


def trace_cut_lin_matrix(gamma: float, P: np.ndarray, Pc: np.ndarray, L: int) -> np.ndarray:
    """Linear part M_c = (gamma Pc)^L + gamma * (sum_{t=0}^{L-1} (gamma Pc)^t) (P - Pc)."""
    S = P.shape[0]
    gPc = gamma * Pc
    tsum = np.zeros((S, S), dtype=np.float64)
    pwr = np.eye(S, dtype=np.float64)
    for _ in range(L):
        tsum += pwr
        pwr = pwr @ gPc
    return pwr + gamma * (tsum @ (P - Pc))


def trace_cut_op(
    gamma: float,
    P: np.ndarray,
    Pc: np.ndarray,
    L: int,
    b: np.ndarray,
    V: np.ndarray,
) -> np.ndarray:
    """Verbatim Lean traceCutOp: V + sum_{t=0}^{L-1} (gamma Pc)^t (b + gamma P V - V)."""
    S = P.shape[0]
    td = b + gamma * (P @ V) - V
    gPc = gamma * Pc
    acc = np.zeros(S, dtype=np.float64)
    cur = td.copy()
    for _ in range(L):
        acc += cur
        cur = gPc @ cur
    return V + acc


def l2_norm_d(d: np.ndarray, v: np.ndarray) -> float:
    return float(math.sqrt(float(np.sum(d * (v ** 2)))))


def l2_op_norm_d(M: np.ndarray, d: np.ndarray) -> float:
    sd = np.sqrt(d)
    W = sd[:, None] * M * (1.0 / sd[None, :])
    return float(np.linalg.svd(W, compute_uv=False)[0])


def linf_op_norm(M: np.ndarray) -> float:
    return float(np.max(np.sum(np.abs(M), axis=1)))


def stationary_distribution(P: np.ndarray) -> np.ndarray:
    """Unique stationary distribution d satisfying d @ P = d, sum(d) = 1."""
    S = P.shape[0]
    A = P.T - np.eye(S, dtype=np.float64)
    A[-1, :] = 1.0
    rhs = np.zeros(S, dtype=np.float64)
    rhs[-1] = 1.0
    d = np.linalg.solve(A, rhs)
    d = np.maximum(d, 0.0)
    d /= np.sum(d)
    return d


def verify_cex_exact_rational() -> dict[str, Any]:
    """Exact Fraction verification of Challenge.lean Theorem 3 (cexP, cexPc, cexD, gamma=9/10, L=2)."""
    def mm(A: list[list[Fraction]], B: list[list[Fraction]]) -> list[list[Fraction]]:
        n = len(A)
        return [[sum(A[i][k] * B[k][j] for k in range(n)) for j in range(n)] for i in range(n)]

    def mv(A: list[list[Fraction]], v: list[Fraction]) -> list[Fraction]:
        n = len(A)
        return [sum(A[i][j] * v[j] for j in range(n)) for i in range(n)]

    cexP = [[Fraction(1, 10), Fraction(9, 10)], [Fraction(9, 10), Fraction(1, 10)]]
    cexPc = [[Fraction(0, 1), Fraction(9, 10)], [Fraction(0, 1), Fraction(1, 10)]]
    cexD = [Fraction(1, 2), Fraction(1, 2)]
    gamma = Fraction(9, 10)

    # Check stationarity d^T P = d
    dP = [sum(cexD[i] * cexP[i][j] for i in range(2)) for j in range(2)]
    assert dP == cexD

    gPc = [[gamma * cexPc[i][j] for j in range(2)] for i in range(2)]
    gPc2 = mm(gPc, gPc)
    I_gPc = [[(Fraction(1) if i == j else Fraction(0)) + gPc[i][j] for j in range(2)] for i in range(2)]
    Q = [[cexP[i][j] - cexPc[i][j] for j in range(2)] for i in range(2)]
    prod = mm(I_gPc, Q)
    Mc = [[gPc2[i][j] + gamma * prod[i][j] for j in range(2)] for i in range(2)]

    e0 = [Fraction(1), Fraction(0)]
    Me0 = mv(Mc, e0)
    sq_e0 = sum(cexD[s] * (e0[s] ** 2) for s in range(2))
    sq_Me0 = sum(cexD[s] * (Me0[s] ** 2) for s in range(2))
    linf_mod = max(sum(abs(Mc[i][j]) for j in range(2)) for i in range(2))

    assert sq_e0 == Fraction(1, 2)
    assert sq_Me0 == Fraction(66808881, 100000000)
    assert linf_mod == Fraction(891, 1000)
    assert linf_mod <= Fraction(9, 10)
    l2_e0_ratio = math.sqrt(float(sq_Me0 / sq_e0))
    assert l2_e0_ratio > 23.0 / 20.0

    Mc_np = np.array([[float(x) for x in row] for row in Mc], dtype=np.float64)
    d_np = np.array([0.5, 0.5], dtype=np.float64)
    op_norm_l2 = l2_op_norm_d(Mc_np, d_np)
    spec_rad = float(np.max(np.abs(np.linalg.eigvals(Mc_np))))

    return {
        "gamma": "9/10",
        "L": 2,
        "Mc_exact": [[str(x) for x in row] for row in Mc],
        "sqNorm_e0_exact": str(sq_e0),
        "sqNorm_Mc_e0_exact": str(sq_Me0),
        "l2_e0_ratio": round(l2_e0_ratio, 8),
        "exceeds_23_over_20": bool(l2_e0_ratio > 23.0 / 20.0),
        "l2_operator_norm_sigma_max": round(op_norm_l2, 8),
        "linf_modulus_exact": str(linf_mod),
        "linf_modulus_float": float(linf_mod),
        "linf_le_9_over_10": bool(linf_mod <= Fraction(9, 10)),
        "spectral_radius": round(spec_rad, 8),
        "lean_bound_sqrt_l2Const": round(math.sqrt(l2_const(0.9, 2)), 8),
    }


def make_cyclic_shift(S: int, eps_primitive: float = 0.0) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Sharpness witness cycP(S-1), cycPc(S-1) from Solution.lean (with optional primitive smoothing)."""
    P = np.zeros((S, S), dtype=np.float64)
    for i in range(S):
        P[i, (i + 1) % S] = 1.0
    if eps_primitive > 0.0:
        P = (1.0 - eps_primitive) * P + (eps_primitive / float(S)) * np.ones((S, S), dtype=np.float64)
    Pc = P.copy()
    Pc[:, 0] = 0.0
    d = stationary_distribution(P)
    return P, Pc, d


def run_part_b_phase_map_and_chains(
    gammas: list[float],
    Ls: list[int],
    n_chains_per_S: int = 1000,
    S_values: list[int] = [2, 4, 8],
) -> dict[str, Any]:
    """Sweep gamma x L on cexP, exact cyclic shift, and 1,000 random irreducible chains per S in {2,4,8}."""
    cexP = np.array([[0.1, 0.9], [0.9, 0.1]], dtype=np.float64)
    cexPc = np.array([[0.0, 0.9], [0.0, 0.1]], dtype=np.float64)
    cexD = np.array([0.5, 0.5], dtype=np.float64)
    e0_2 = np.array([1.0, 0.0], dtype=np.float64)

    # 1. Exact cexP & cyclic-shift phase map
    cex_grid: list[dict[str, Any]] = []
    for g in gammas:
        for L in Ls:
            c_L = l2_const(g, L)
            bound = math.sqrt(c_L)
            Mc = trace_cut_lin_matrix(g, cexP, cexPc, L)
            l2_op = l2_op_norm_d(Mc, cexD)
            l2_e0 = l2_norm_d(cexD, Mc @ e0_2) / l2_norm_d(cexD, e0_2)
            linf = linf_op_norm(Mc)
            rho = float(np.max(np.abs(np.linalg.eigvals(Mc))))
            assert l2_op <= bound + 1e-11
            assert linf <= g + 1e-11

            # Exact sharpness check on cycP(L) (S = L + 1 or S = L states; S = max(L, 2))
            S_sharp = max(L, 2)
            P_cy, Pc_cy, d_cy = make_cyclic_shift(S_sharp, eps_primitive=0.0)
            Mc_cy = trace_cut_lin_matrix(g, P_cy, Pc_cy, L)
            l2_sharp = l2_op_norm_d(Mc_cy, d_cy)
            assert abs(l2_sharp - bound) < 1e-10, f"Cyclic sharpness mismatch ({g}, {L}): {l2_sharp} vs {bound}"

            cex_grid.append(
                {
                    "gamma": g,
                    "L": L,
                    "l2_const_sum_gamma_2t": round(c_L, 8),
                    "lean_bound_sqrt_l2Const": round(bound, 8),
                    "in_uniform_contraction_phase": bool(c_L < 1.0),
                    "cex_l2_op_norm": round(l2_op, 8),
                    "cex_e0_l2_ratio": round(l2_e0, 8),
                    "cex_linf_op_norm": round(linf, 8),
                    "cex_spectral_radius": round(rho, 8),
                    "cex_expands_l2": bool(l2_op > 1.0 + 1e-12),
                    "cyclic_shift_exact_l2_op_norm": round(l2_sharp, 8),
                }
            )

    # 2. Generate 1,000 random irreducible chains per S in {2, 4, 8}
    rng = np.random.default_rng(202603)
    chain_bank: dict[int, tuple[np.ndarray, np.ndarray, np.ndarray]] = {}
    for S in S_values:
        Ps = np.empty((n_chains_per_S, S, S), dtype=np.float64)
        ds = np.empty((n_chains_per_S, S), dtype=np.float64)
        # 4 random transition masks per chain in addition to all S single-column cuts
        rand_masks = np.empty((4, n_chains_per_S, S, S), dtype=np.float64)

        for idx in range(n_chains_per_S):
            if idx < int(0.4 * n_chains_per_S):
                P = rng.dirichlet(np.ones(S), size=S)
            elif idx < int(0.7 * n_chains_per_S):
                P = rng.dirichlet(np.full(S, 0.1), size=S)
                P = 0.99 * P + (0.01 / float(S))
            else:
                perm = rng.permutation(S)
                cyc = np.zeros((S, S), dtype=np.float64)
                for i in range(S):
                    cyc[perm[i], perm[(i + 1) % S]] = 1.0
                eps = 10.0 ** rng.uniform(-3.0, -0.6)
                noise = rng.dirichlet(np.ones(S), size=S)
                P = (1.0 - eps) * cyc + eps * noise
            d = stationary_distribution(P)
            assert np.all(d > 0.0) and abs(float(d.sum()) - 1.0) < 1e-12
            assert float(np.max(np.abs(d @ P - d))) < 1e-11
            Ps[idx] = P
            ds[idx] = d

        # Two binary random masks + two continuous [0,1] masks
        rand_masks[0] = (rng.random((n_chains_per_S, S, S)) < 0.5).astype(np.float64)
        rand_masks[1] = (rng.random((n_chains_per_S, S, S)) < 0.8).astype(np.float64)
        rand_masks[2] = rng.uniform(0.0, 1.0, size=(n_chains_per_S, S, S))
        rand_masks[3] = rng.beta(0.5, 0.5, size=(n_chains_per_S, S, S))
        chain_bank[S] = (Ps, ds, rand_masks)

    # Sweep all (S, gamma, L) with adversarial cuts (all S column-zero cuts + 4 random transition cuts)
    random_chains_grid: dict[str, list[dict[str, Any]]] = {}
    total_l2_violations = 0
    total_linf_violations = 0
    total_contraction_phase_expansions = 0

    for S in S_values:
        Ps, ds, rand_masks = chain_bank[S]
        sd = np.sqrt(ds)
        inv_sd = 1.0 / sd
        eye_S = np.eye(S, dtype=np.float64)

        # Precompute all (S + 4) admissible cut kernels Pc for all 1,000 chains
        cut_list: list[np.ndarray] = []
        for col in range(S):
            Pc = Ps.copy()
            Pc[:, :, col] = 0.0
            cut_list.append(Pc)
        for m_idx in range(4):
            cut_list.append(Ps * rand_masks[m_idx])

        s_rows: list[dict[str, Any]] = []
        for g in gammas:
            for L in Ls:
                c_L = l2_const(g, L)
                bound = math.sqrt(c_L)
                worst_per_chain_l2 = np.zeros(n_chains_per_S, dtype=np.float64)
                worst_per_chain_linf = np.zeros(n_chains_per_S, dtype=np.float64)

                for Pc in cut_list:
                    gPc = g * Pc
                    tsum = np.zeros_like(Ps)
                    pwr = np.broadcast_to(eye_S, Ps.shape).copy()
                    for _ in range(L):
                        tsum += pwr
                        pwr = pwr @ gPc
                    Mc = pwr + g * (tsum @ (Ps - Pc))
                    W = sd[:, :, None] * Mc * inv_sd[:, None, :]
                    smax = np.linalg.svd(W, compute_uv=False)[:, 0]
                    linfs = Mc.sum(axis=2).max(axis=1)
                    worst_per_chain_l2 = np.maximum(worst_per_chain_l2, smax)
                    worst_per_chain_linf = np.maximum(worst_per_chain_linf, linfs)

                max_l2 = float(worst_per_chain_l2.max())
                p95_l2 = float(np.percentile(worst_per_chain_l2, 95))
                max_linf = float(worst_per_chain_linf.max())
                frac_expand = float(np.mean(worst_per_chain_l2 > 1.0 + 1e-12))

                l2_viol = int(np.sum(worst_per_chain_l2 > bound + 1e-10))
                linf_viol = int(np.sum(worst_per_chain_linf > g + 1e-10))
                total_l2_violations += l2_viol
                total_linf_violations += linf_viol
                if c_L < 1.0:
                    total_contraction_phase_expansions += int(np.sum(worst_per_chain_l2 >= 1.0 - 1e-12))

                assert l2_viol == 0, f"Lean l2 bound violated at S={S}, g={g}, L={L}: {max_l2} > {bound}"
                assert linf_viol == 0, f"Lean linf bound violated at S={S}, g={g}, L={L}: {max_linf} > {g}"

                s_rows.append(
                    {
                        "S": S,
                        "gamma": g,
                        "L": L,
                        "lean_bound_sqrt_l2Const": round(bound, 6),
                        "in_uniform_contraction_phase": bool(c_L < 1.0),
                        "worst_observed_l2_norm": round(max_l2, 6),
                        "p95_observed_l2_norm": round(p95_l2, 6),
                        "tightness_ratio_vs_bound": round(max_l2 / bound, 6),
                        "fraction_chains_expanding_gt_1": round(frac_expand, 4),
                        "worst_observed_linf_norm": round(max_linf, 6),
                        "l2_bound_violations": l2_viol,
                        "linf_bound_violations": linf_viol,
                    }
                )
        random_chains_grid[f"S_{S}"] = s_rows

    assert total_l2_violations == 0
    assert total_linf_violations == 0
    assert total_contraction_phase_expansions == 0

    return {
        "analytical_thresholds": {
            "all_horizon_gamma_threshold": round(1.0 / math.sqrt(2.0), 8),
            "per_L_critical_gamma": {f"L_{L}": round(critical_gamma_for_L(L), 8) for L in Ls},
            "L2_golden_ratio_formula": "sqrt((sqrt(5) - 1) / 2)",
            "L2_golden_ratio_value": round(math.sqrt((math.sqrt(5.0) - 1.0) / 2.0), 8),
        },
        "sweep_gammas": gammas,
        "sweep_Ls": Ls,
        "n_random_chains_per_S": n_chains_per_S,
        "S_values": S_values,
        "total_chain_cut_grid_evals": int(sum(n_chains_per_S * (S + 4) * len(gammas) * len(Ls) for S in S_values)),
        "total_l2_bound_violations": total_l2_violations,
        "total_linf_bound_violations": total_linf_violations,
        "total_contraction_phase_expansions": total_contraction_phase_expansions,
        "cex_phase_map": cex_grid,
        "random_irreducible_chains_by_S": random_chains_grid,
    }


def run_transient_amplification_and_touati_contrast() -> dict[str, Any]:
    """Multi-step V_{k+1} = T_c V_k trajectories + exact numeric contrast vs Touati et al. (ICML 2018)."""
    def run_traj(
        name: str,
        P: np.ndarray,
        Pc: np.ndarray,
        d: np.ndarray,
        gamma: float,
        L: int,
        b: np.ndarray,
        e0: np.ndarray,
        n_iters: int = 30,
    ) -> dict[str, Any]:
        S = P.shape[0]
        V_star = np.linalg.solve(np.eye(S) - gamma * P, b)
        # Verify fixed point T_c(V*) = V*
        assert float(np.max(np.abs(trace_cut_op(gamma, P, Pc, L, b, V_star) - V_star))) < 1e-12

        V = V_star + e0
        l2_0 = l2_norm_d(d, e0)
        linf_0 = float(np.max(np.abs(e0)))
        l2_ratios = [1.0]
        linf_ratios = [1.0]
        linf_step_ratios: list[float] = []

        for _ in range(n_iters):
            V_prev_err = V - V_star
            V = trace_cut_op(gamma, P, Pc, L, b, V)
            err = V - V_star
            l2_ratios.append(l2_norm_d(d, err) / l2_0)
            linf_cur = float(np.max(np.abs(err)))
            linf_prev = float(np.max(np.abs(V_prev_err)))
            linf_ratios.append(linf_cur / linf_0)
            linf_step_ratios.append(linf_cur / max(linf_prev, 1e-30))

        linf_monotone_contracting = all(r <= gamma + 1e-11 for r in linf_step_ratios)
        assert linf_monotone_contracting, f"l_inf failed monotone contraction on {name}"
        peak_l2 = float(max(l2_ratios))
        peak_step = int(np.argmax(l2_ratios))
        steps_above_1 = int(sum(1 for r in l2_ratios[1:] if r > 1.0 + 1e-12))
        return {
            "name": name,
            "S": S,
            "gamma": gamma,
            "L": L,
            "peak_l2_ratio": round(peak_l2, 6),
            "peak_l2_step": peak_step,
            "step1_l2_ratio": round(l2_ratios[1], 6),
            "step1_linf_ratio": round(linf_ratios[1], 6),
            "steps_with_l2_gt_initial": steps_above_1,
            "final_step_k": n_iters,
            "final_l2_ratio": round(l2_ratios[-1], 6),
            "final_linf_ratio": round(linf_ratios[-1], 6),
            "linf_monotone_gamma_contraction": bool(linf_monotone_contracting),
            "max_linf_step_contraction_factor": round(max(linf_step_ratios), 6),
            "l2_ratio_trajectory_k0_to_20": [round(x, 6) for x in l2_ratios[:21]],
            "linf_ratio_trajectory_k0_to_20": [round(x, 6) for x in linf_ratios[:21]],
        }

    # Trajectory 1: Primitive 2-state witness cexP, cexPc, cexD at gamma=0.90, L=2
    cexP = np.array([[0.1, 0.9], [0.9, 0.1]], dtype=np.float64)
    cexPc = np.array([[0.0, 0.9], [0.0, 0.1]], dtype=np.float64)
    cexD = np.array([0.5, 0.5], dtype=np.float64)
    traj_cex = run_traj(
        "cexP_primitive_2state_g0p90_L2",
        cexP,
        cexPc,
        cexD,
        gamma=0.90,
        L=2,
        b=np.array([1.0, 0.2]),
        e0=np.array([1.0, 0.0]),
        n_iters=30,
    )
    assert traj_cex["step1_l2_ratio"] > 1.15 and traj_cex["step1_linf_ratio"] <= 0.891 + 1e-12

    # Trajectory 2: Exact cyclic 8-state chain at gamma=0.95, L=8
    P_cyc8, Pc_cyc8, d_cyc8 = make_cyclic_shift(8, eps_primitive=0.0)
    b_8 = np.linspace(0.2, 1.0, 8)
    e0_8 = np.zeros(8, dtype=np.float64)
    e0_8[0] = 1.0
    traj_cyc8 = run_traj(
        "cyclic_8state_exact_g0p95_L8",
        P_cyc8,
        Pc_cyc8,
        d_cyc8,
        gamma=0.95,
        L=8,
        b=b_8,
        e0=e0_8,
        n_iters=30,
    )
    assert traj_cyc8["peak_l2_ratio"] > 2.25

    # Trajectory 3: Strictly primitive (aperiodic, positive) near-cyclic 8-state chain (eps=0.005)
    P_prim8, Pc_prim8, d_prim8 = make_cyclic_shift(8, eps_primitive=0.005)
    traj_prim8 = run_traj(
        "primitive_near_cyclic_8state_g0p95_L8",
        P_prim8,
        Pc_prim8,
        d_prim8,
        gamma=0.95,
        L=8,
        b=b_8,
        e0=e0_8,
        n_iters=30,
    )
    assert traj_prim8["peak_l2_ratio"] > 2.20

    # Side-by-side numeric check vs Touati et al. (ICML 2018) projected linear-FA divergence:
    # 2-state MDP: P_touati = [[0, 1], [0, 1]], Pc = lam * P_touati,
    # off-policy behavior distribution d_mu = (1/2, 1/2) != d_pi = (0, 1),
    # linear feature phi = [1, 2]^T (phi^T D phi = 5/2).
    # Infinite-horizon Retrace operator: T_c^inf V = V + (I - gamma*lam*P)^{-1} (gamma P - I) V.
    # Exact projected ODE coefficient: A(gamma, lam) = phi^T D (T_c^inf - I) phi = (6*gamma - gamma*lam - 5) / (2*(1 - gamma*lam)).
    # Projected operator eigenvalue: mu_proj = 1 + A(gamma, lam) / (phi^T D phi) = 1 + (2/5) * A(gamma, lam).
    P_touati = np.array([[0.0, 1.0], [0.0, 1.0]], dtype=np.float64)
    d_mu = np.array([0.5, 0.5], dtype=np.float64)
    D_mu = np.diag(d_mu)
    phi = np.array([1.0, 2.0], dtype=np.float64)
    phi_D_phi = float(phi @ D_mu @ phi)  # 2.5
    assert abs(phi_D_phi - 2.5) < 1e-14

    comparison_cases = [
        {"label": "E3_expands_while_Touati_contracts_g0p80_lam0p5_L2", "gamma": 0.80, "lam": 0.50, "L": 2, "chain": "cyc2"},
        {"label": "E3_cexP_expands_while_Touati_contracts_g0p90_lam0p5_L2", "gamma": 0.90, "lam": 0.50, "L": 2, "chain": "cexP"},
        {"label": "Touati_diverges_while_E3_strictly_contracts_g0p90_lam0p0_L1", "gamma": 0.90, "lam": 0.00, "L": 1, "chain": "cexP"},
        {"label": "Both_active_transient_vs_asymptotic_g0p90_lam0p0_L2", "gamma": 0.90, "lam": 0.00, "L": 2, "chain": "cexP"},
        {"label": "High_gamma_cyclic_transient_vs_Touati_divergence_g0p95_lam0p5_L8", "gamma": 0.95, "lam": 0.50, "L": 8, "chain": "cyc8"},
    ]

    touati_rows: list[dict[str, Any]] = []
    for case in comparison_cases:
        g = case["gamma"]
        lam = case["lam"]
        L = case["L"]

        # Exact matrix computation of Touati's A(gamma, lam)
        M_inf_touati = np.eye(2) + np.linalg.solve(np.eye(2) - g * lam * P_touati, g * P_touati - np.eye(2))
        A_matrix = float(phi @ D_mu @ (M_inf_touati @ phi - phi))
        A_formula = (6.0 * g - g * lam - 5.0) / (2.0 * (1.0 - g * lam))
        assert abs(A_matrix - A_formula) < 1e-13, f"Touati formula mismatch: {A_matrix} vs {A_formula}"

        mu_proj = 1.0 + A_formula / phi_D_phi
        touati_diverges = bool(A_formula > 0.0)
        touati_norm_k1 = abs(mu_proj)
        touati_norm_k20 = abs(mu_proj) ** 20
        touati_norm_k50 = abs(mu_proj) ** 50
        # Also verify tabular T_c on Touati's own chain converges (l_inf <= gamma)
        touati_tabular_linf = linf_op_norm(M_inf_touati)
        assert touati_tabular_linf <= g + 1e-12

        # E3 tabular operator on target-stationary d = d_pi
        if case["chain"] == "cexP":
            P_e3, Pc_e3, d_e3 = cexP, cexPc, cexD
        elif case["chain"] == "cyc2":
            P_e3, Pc_e3, d_e3 = make_cyclic_shift(2, eps_primitive=0.0)
        else:
            P_e3, Pc_e3, d_e3 = P_cyc8, Pc_cyc8, d_cyc8
        M_e3 = trace_cut_lin_matrix(g, P_e3, Pc_e3, L)
        e3_l2_op = l2_op_norm_d(M_e3, d_e3)
        e3_linf_op = linf_op_norm(M_e3)
        e3_spec_rad = float(np.max(np.abs(np.linalg.eigvals(M_e3))))
        e0_vec = np.zeros(P_e3.shape[0], dtype=np.float64)
        e0_vec[0] = 1.0
        e3_k1 = l2_norm_d(d_e3, M_e3 @ e0_vec) / l2_norm_d(d_e3, e0_vec)
        e3_k20 = l2_norm_d(d_e3, np.linalg.matrix_power(M_e3, 20) @ e0_vec) / l2_norm_d(d_e3, e0_vec)
        e3_k50 = l2_norm_d(d_e3, np.linalg.matrix_power(M_e3, 50) @ e0_vec) / l2_norm_d(d_e3, e0_vec)

        touati_rows.append(
            {
                "label": case["label"],
                "gamma": g,
                "lambda": lam,
                "L": L,
                "touati_linear_fa_offpolicy": {
                    "A_formula": round(A_formula, 8),
                    "A_matrix_err": float(abs(A_matrix - A_formula)),
                    "gamma_divergence_threshold_5_over_6_minus_lam": round(5.0 / (6.0 - lam), 6),
                    "projected_eigenvalue_mu_proj": round(mu_proj, 8),
                    "diverges_to_infinity": touati_diverges,
                    "theta_ratio_k1": round(touati_norm_k1, 6),
                    "theta_ratio_k20": round(touati_norm_k20, 6),
                    "theta_ratio_k50": round(touati_norm_k50, 6),
                    "tabular_unprojected_linf_norm": round(touati_tabular_linf, 6),
                },
                "e3_tabular_target_stationary": {
                    "chain": case["chain"],
                    "l2Const_sum_gamma_2t": round(l2_const(g, L), 8),
                    "l2_op_norm": round(e3_l2_op, 8),
                    "expands_l2_step1": bool(e3_l2_op > 1.0 + 1e-12),
                    "linf_op_norm": round(e3_linf_op, 8),
                    "spectral_radius": round(e3_spec_rad, 8),
                    "asymptotically_converges": bool(e3_spec_rad < 1.0),
                    "e0_l2_ratio_k1": round(e3_k1, 6),
                    "e0_l2_ratio_k20": round(e3_k20, 6),
                    "e0_l2_ratio_k50": round(e3_k50, 6),
                },
            }
        )

    # Assert double separation between E3 and Touati et al. (2018)
    # Row 0 & Row 1: E3 expands while Touati contracts
    assert touati_rows[0]["e3_tabular_target_stationary"]["expands_l2_step1"]
    assert not touati_rows[0]["touati_linear_fa_offpolicy"]["diverges_to_infinity"]
    assert touati_rows[1]["e3_tabular_target_stationary"]["expands_l2_step1"]
    assert not touati_rows[1]["touati_linear_fa_offpolicy"]["diverges_to_infinity"]
    # Row 2: Touati diverges while E3 strictly contracts
    assert touati_rows[2]["touati_linear_fa_offpolicy"]["diverges_to_infinity"]
    assert not touati_rows[2]["e3_tabular_target_stationary"]["expands_l2_step1"]
    # Row 3: Touati diverges asymptotically (k50 > 40) while E3 transiently overshoots then converges (k50 < 0.01)
    assert touati_rows[3]["touati_linear_fa_offpolicy"]["theta_ratio_k50"] > 40.0
    assert touati_rows[3]["e3_tabular_target_stationary"]["e0_l2_ratio_k1"] > 1.15
    assert touati_rows[3]["e3_tabular_target_stationary"]["e0_l2_ratio_k50"] < 0.01

    return {
        "trajectories": {
            "cexP_primitive_2state_g0p90_L2": traj_cex,
            "cyclic_8state_exact_g0p95_L8": traj_cyc8,
            "primitive_near_cyclic_8state_g0p95_L8": traj_prim8,
        },
        "touati_2018_side_by_side_contrast": {
            "touati_setup": {
                "P": [[0.0, 1.0], [0.0, 1.0]],
                "Pc": "lambda * P",
                "d_behavior": [0.5, 0.5],
                "d_stationary_of_P": [0.0, 1.0],
                "feature_phi": [1.0, 2.0],
                "formula_A": "(6*gamma - gamma*lambda - 5) / (2*(1 - gamma*lambda))",
                "divergence_condition": "A > 0 iff gamma > 5 / (6 - lambda)",
            },
            "double_separation_verified": True,
            "cases": touati_rows,
        },
    }


# =============================================================================
# Pre-Registered Kill Gate Evaluation (G5-A)
# =============================================================================


def evaluate_kill_gate_g5a(
    grad_stats: dict[str, Any],
    sppo_suite: dict[str, Any],
    neural_check: dict[str, Any],
) -> dict[str, Any]:
    """Cold evaluation of the pre-registered G5-A kill gate for e5_cyclic_2query at K in {8, 16}."""
    env_names = list(sppo_suite["environments"].keys())
    parities_k8_k16: dict[str, float] = {}
    eq_budget_beats_k8_k16: dict[str, bool] = {}
    eq_budget_gap_ratios_k8_k16: dict[str, float] = {}
    var_ratios_init_k8_k16: dict[str, float] = {}
    var_ratios_ne_k8_k16: dict[str, float] = {}
    emp_speedups_k8_k16: dict[str, float | None] = {}

    for ename in env_names:
        for K in [8, 16]:
            key = f"{ename}_K{K}"
            k_data = sppo_suite["environments"][ename]["by_K"][f"K_{K}"]["estimators"]["e5_cyclic_2query"]
            parities_k8_k16[key] = k_data["equal_steps"]["convergence_parity_vs_full"]
            eq_budget_beats_k8_k16[key] = k_data["equal_judge_budget"]["beats_full_k2"]
            eq_budget_gap_ratios_k8_k16[key] = k_data["equal_judge_budget"]["gap_ratio_full_over_est"]
            emp_speedups_k8_k16[key] = k_data["time_to_target_95pct"]["empirical_judge_call_speedup_vs_full"]

            var_ratios_init_k8_k16[key] = grad_stats[ename]["at_init_pi"][f"K_{K}"]["estimators"][
                "e5_cyclic_2query"
            ]["grad_var_ratio_vs_full"]
            var_ratios_ne_k8_k16[key] = grad_stats[ename]["at_ne_pi"][f"K_{K}"]["estimators"][
                "e5_cyclic_2query"
            ]["grad_var_ratio_vs_full"]

    min_parity = float(min(parities_k8_k16.values()))
    mean_parity = float(np.mean(list(parities_k8_k16.values())))
    all_parity_ge_95 = bool(min_parity >= 0.95)

    max_var_init = float(max(var_ratios_init_k8_k16.values()))
    mean_var_init = float(np.mean(list(var_ratios_init_k8_k16.values())))
    all_var_init_lt_2 = bool(max_var_init < 2.0)

    max_var_ne = float(max(var_ratios_ne_k8_k16.values()))
    mean_var_ne = float(np.mean(list(var_ratios_ne_k8_k16.values())))
    all_var_ne_lt_2 = bool(max_var_ne < 2.0)

    all_eq_budget_superior = bool(all(eq_budget_beats_k8_k16.values()))
    mean_eq_budget_gap_ratio = float(np.mean(list(eq_budget_gap_ratios_k8_k16.values())))
    min_eq_budget_gap_ratio = float(min(eq_budget_gap_ratios_k8_k16.values()))

    # Pre-registered gate:
    # (1) >= 95% convergence parity with full_k2 at 3.5x-7.5x fewer judge calls (K = 8, 16)
    # AND
    # (2) < 2x gradient variance inflation (OR superior convergence at equal judge-call budget)
    kill_gate_pass = bool(all_parity_ge_95 and (all_var_init_lt_2 or all_eq_budget_superior))

    neural_k8_parity = neural_check["by_K"]["K_8"]["e5_cyclic_2query"]["convergence_parity_vs_full"]
    neural_k16_parity = neural_check["by_K"]["K_16"]["e5_cyclic_2query"]["convergence_parity_vs_full"]

    verdict_summary = (
        f"{'PASS' if kill_gate_pass else 'FAIL'}: At K=8 (3.5x fewer calls: 8 vs 28) and K=16 "
        f"(7.5x fewer calls: 16 vs 120) across all 4 environments (5 seeds each), e5_cyclic_2query "
        f"achieves {min_parity*100:.2f}%–{max(parities_k8_k16.values())*100:.2f}% "
        f"(mean {mean_parity*100:.2f}%) equal-step convergence parity vs full_k2 "
        f"(>=95% criterion: {'MET' if all_parity_ge_95 else 'MISSED'}; PyTorch E2.1 neural parity: "
        f"{neural_k8_parity*100:.2f}% at K=8, {neural_k16_parity*100:.2f}% at K=16). "
        f"Gradient variance ratio vs full_k2 at active/initial policy is "
        f"{min(var_ratios_init_k8_k16.values()):.3f}x–{max_var_init:.3f}x (mean {mean_var_init:.3f}x; "
        f"<2x across all 8 cells: {'MET' if all_var_init_lt_2 else 'MISSED'}), and at exact/near NE is "
        f"{min(var_ratios_ne_k8_k16.values()):.3f}x–{max_var_ne:.3f}x (mean {mean_var_ne:.3f}x; "
        f"{'exceeds 2x at pure-cycle NE K=16 where signal s(y)=0' if not all_var_ne_lt_2 else '<2x everywhere'}). "
        f"At matched judge-call budget, e5_cyclic_2query beats full_k2 in "
        f"{sum(eq_budget_beats_k8_k16.values())}/{len(eq_budget_beats_k8_k16)} cells "
        f"(full/cyclic gap ratio {min_eq_budget_gap_ratio:.2f}x–{max(eq_budget_gap_ratios_k8_k16.values()):.2f}x, "
        f"mean {mean_eq_budget_gap_ratio:.2f}x lower duality gap)."
    )

    return {
        "kill_gate_g5a_pass": kill_gate_pass,
        "verdict_summary": verdict_summary,
        "criteria_breakdown": {
            "judge_call_reduction_K8": 3.5,
            "judge_call_reduction_K16": 7.5,
            "equal_step_convergence_parity_k8_k16": {k: round(v, 5) for k, v in parities_k8_k16.items()},
            "min_parity_k8_k16": round(min_parity, 5),
            "mean_parity_k8_k16": round(mean_parity, 5),
            "criterion_parity_ge_95pct_met": all_parity_ge_95,
            "grad_var_ratio_init_pi_k8_k16": {k: round(v, 4) for k, v in var_ratios_init_k8_k16.items()},
            "max_grad_var_ratio_init_pi_k8_k16": round(max_var_init, 4),
            "mean_grad_var_ratio_init_pi_k8_k16": round(mean_var_init, 4),
            "criterion_var_lt_2x_init_pi_met": all_var_init_lt_2,
            "grad_var_ratio_ne_pi_k8_k16": {k: round(v, 4) for k, v in var_ratios_ne_k8_k16.items()},
            "max_grad_var_ratio_ne_pi_k8_k16": round(max_var_ne, 4),
            "mean_grad_var_ratio_ne_pi_k8_k16": round(mean_var_ne, 4),
            "criterion_var_lt_2x_ne_pi_met": all_var_ne_lt_2,
            "equal_budget_beats_full_k8_k16": eq_budget_beats_k8_k16,
            "equal_budget_gap_ratio_full_over_cyclic_k8_k16": eq_budget_gap_ratios_k8_k16,
            "min_equal_budget_gap_ratio": round(min_eq_budget_gap_ratio, 4),
            "mean_equal_budget_gap_ratio": round(mean_eq_budget_gap_ratio, 4),
            "criterion_equal_budget_superior_all_met": all_eq_budget_superior,
            "empirical_judge_call_speedups_to_95pct_k8_k16": emp_speedups_k8_k16,
            "neural_e21_parity_K8": neural_k8_parity,
            "neural_e21_parity_K16": neural_k16_parity,
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Wave A Track G5-S0: PairwiseLOOLowerBound (E5) & RetraceL2Frontier (E3)")
    parser.add_argument("--out-path", type=Path, default=DEFAULT_OUT_PATH, help="JSON receipt output path")
    parser.add_argument("--n-mc-unbiased", type=int, default=100_000, help="MC draws for tournament unbiasedness")
    parser.add_argument("--n-mc-grad", type=int, default=50_000, help="MC batches for gradient bias & variance")
    parser.add_argument("--n-chains", type=int, default=1000, help="Random irreducible chains per state-space size S")
    args = parser.parse_args()

    torch.set_num_threads(int(os.environ.get("OMP_NUM_THREADS", "3")))
    t0 = time.time()

    Ks = [5, 8, 16]
    seeds = [101, 102, 103, 104, 105]
    gammas = [0.5, 0.65, 0.707, 0.75, 0.786, 0.85, 0.90, 0.95, 0.99]
    Ls = [1, 2, 4, 8, 16]

    print("[G5-S0] Part A.1: Verifying exact tournament-level unbiasedness (E5)...")
    t_a1 = time.time()
    envs = build_part_a_environments()
    tourn_unbiased = verify_exact_tournament_unbiasedness(Ks, n_mc=args.n_mc_unbiased)
    print(f"  done in {time.time() - t_a1:.2f}s")

    print("[G5-S0] Part A.2: Measuring paired SPPO gradient bias & variance ratios vs full_k2...")
    t_a2 = time.time()
    grad_stats = evaluate_gradient_bias_and_variance(envs, Ks, n_batches=args.n_mc_grad)
    print(f"  done in {time.time() - t_a2:.2f}s")

    print("[G5-S0] Part A.3: Running 5-seed SPPO matched-steps & matched-budget suite (4 envs x 3 K x 4 ests)...")
    t_a3 = time.time()
    sppo_suite = run_sppo_convergence_suite(envs, Ks, seeds, B=16, T_steps=300, T_budget_full=50)
    print(f"  done in {time.time() - t_a3:.2f}s")

    print("[G5-S0] Part A.4: Running PyTorch E2.1 neural softmax SPPO check on multicriteria_e21_5arm...")
    t_a4 = time.time()
    neural_check = run_e21_neural_sppo_check(envs["multicriteria_e21_5arm"]["P"], Ks, seeds)
    print(f"  done in {time.time() - t_a4:.2f}s")

    print("[G5-S0] Part B.1: Exact Fraction verification of RetraceL2Frontier cexP witness...")
    t_b1 = time.time()
    cex_exact = verify_cex_exact_rational()
    print(f"  done in {time.time() - t_b1:.2f}s")

    print(f"[G5-S0] Part B.2: Sweeping {len(gammas)}x{len(Ls)} phase map on cexP + {args.n_chains} chains per S in {{2,4,8}}...")
    t_b2 = time.time()
    phase_map = run_part_b_phase_map_and_chains(gammas, Ls, n_chains_per_S=args.n_chains, S_values=[2, 4, 8])
    print(f"  done in {time.time() - t_b2:.2f}s")

    print("[G5-S0] Part B.3: Running multi-step V_{k+1} = T_c V_k trajectories & Touati et al. (2018) contrast...")
    t_b3 = time.time()
    transient_and_touati = run_transient_amplification_and_touati_contrast()
    print(f"  done in {time.time() - t_b3:.2f}s")

    kill_gate = evaluate_kill_gate_g5a(grad_stats, sppo_suite, neural_check)
    elapsed = round(time.time() - t0, 2)

    payload: dict[str, Any] = {
        "track": "Wave_A_G5_S0",
        "theorems": ["PairwiseLOOLowerBound (E5)", "RetraceL2Frontier (E3)"],
        "device": "cpu",
        "cost_usd": 0.0,
        "threads": {
            "OMP_NUM_THREADS": os.environ.get("OMP_NUM_THREADS", "unset"),
            "MKL_NUM_THREADS": os.environ.get("MKL_NUM_THREADS", "unset"),
            "OPENBLAS_NUM_THREADS": os.environ.get("OPENBLAS_NUM_THREADS", "unset"),
        },
        "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "elapsed_seconds": elapsed,
        "all_assertions_passed": True,
        "kill_gate_g5a_pass": kill_gate["kill_gate_g5a_pass"],
        "verdict_summary": kill_gate["verdict_summary"],
        "kill_gate_details": kill_gate["criteria_breakdown"],
        "part_a_e5_pairwise_loo": {
            "tournament_unbiasedness": tourn_unbiased,
            "gradient_bias_and_variance": grad_stats,
            "sppo_convergence_suite": sppo_suite,
            "neural_e21_sppo_check": neural_check,
        },
        "part_b_e3_retrace_l2_frontier": {
            "cex_exact_rational_certificate": cex_exact,
            "phase_map_and_random_chains": phase_map,
            "transient_amplification_and_touati_contrast": transient_and_touati,
        },
    }

    atomic_write_json(args.out_path, payload)
    print(f"\n[G5-S0] COMPLETE ({elapsed}s) -> {args.out_path}")
    print(f"[G5-S0] kill_gate_g5a_pass = {payload['kill_gate_g5a_pass']}")
    print(f"[G5-S0] {payload['verdict_summary']}")


if __name__ == "__main__":
    main()
