#!/usr/bin/env python3
"""Track E3.1 — Gumbel MuZero (`mctx` + `Pgx`): `v_monotone = max(v_mix, v_node)` Suite.

Benchmarks `v_mix` (mctx default) vs `v_monotone = max(v_mix, v_node)` vs
`v_monotone_interior` (v_mix at root, v_monotone at interior nodes) vs
`v_monotone_beta` (beta=0.25) vs `v_exact` (use_mixed_value=False) vs
`clip_old` (retracted Wave-1 bracket-clip negative control) across:
  (A) Exact-v_hat analytical & Monte-Carlo suite:
      - Node X (exact pi=(0.40, 0.35, 0.25), q=(0, 0.3, 1.0), v_hat=0.355)
      - 2-level tree root flip (Action A -> Node X vs Action B = 1/3)
      - 10,000 random Dirichlet(1) interior nodes (500 in --smoke)
  (B) Panel 7 optimistic-v_hat & adversarial Go-scale (k=361) stress tests:
      - Go root (m=16, n=16) & interior (n=50) optimistic bias (+0.02, +0.05, +0.10, +0.20)
      - Go tactical blunder rescue (k=361, exact & +0.05 optimistic)
      - Pessimistic v_hat - 0.15 (400 random nodes, k=16)
      - Small-prior root Sequential Halving (n=32, +0.02 optimistic)
  (C) Real neural `mctx` + `pgx` Connect4, Othello, and 9x9 Go tournaments:
      - Self-play trained pure-JAX ResNets (zero flax/haiku version fragility)
      - Duplicate-board head-to-head arena across n in {2, 4, 8, 16, 32}
      - Win rates, Elo diffs +/- 95% Wilson CI, interior backup telemetry,
        and optimistic value-head bias stress tests (+0.02, +0.05, +0.10)
      - Pure-PyTorch/NumPy neural Connect4 fallback when JAX/mctx/pgx absent (--smoke)

Writes atomic incremental JSON receipts to `<out-dir>/e3_1_mctx_results.json`.
"""
from __future__ import annotations

import argparse
import functools
import json
import math
import os
import time
from pathlib import Path
from typing import Any

import numpy as np


# =============================================================================
# Utilities: Atomic JSON Receipts & Wilson / Elo Statistics
# =============================================================================

def atomic_write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with tmp.open("w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)
    os.replace(tmp, path)


def wilson_ci(wins: float, total: int, z: float = 1.96) -> tuple[float, float]:
    if total <= 0:
        return (0.0, 1.0)
    p = max(0.0, min(1.0, wins / total))
    denom = 1.0 + z * z / total
    center = (p + z * z / (2.0 * total)) / denom
    margin = (z / denom) * math.sqrt((p * (1.0 - p) + z * z / (4.0 * total)) / total)
    return (max(0.0, center - margin), min(1.0, center + margin))


def score_to_elo(score: float) -> float:
    p = max(1e-4, min(1.0 - 1e-4, score))
    return 400.0 * math.log10(p / (1.0 - p))


def softmax_1d(logits: np.ndarray) -> np.ndarray:
    x = logits - np.max(logits)
    ex = np.exp(x)
    return ex / np.sum(ex)


# =============================================================================
# Core Completion & Q-Transform Rules (Exact Paper & `mctx` Default Formulas)
# =============================================================================

def compute_completion(
    method: str,
    v_hat: float,
    pi: np.ndarray,
    q: np.ndarray,
    counts: np.ndarray,
    is_root: bool = False,
    beta: float = 0.25,
) -> float:
    """Compute unvisited-action completion value c under exact `mctx` formulas."""
    n = float(np.sum(counts))
    if n <= 0.0:
        return float(v_hat)

    visited = counts > 0
    p_vis = float(np.sum(pi[visited]))
    q_pi = float(np.sum(pi[visited] * q[visited])) / max(p_vis, 1e-12)
    v_mix = (v_hat + n * q_pi) / (1.0 + n)

    if method == "v_mix":
        return v_mix
    if method == "v_exact":
        return float(v_hat)
    if method == "clip_old":
        # Retracted Wave-1 bracket clip around v_hat
        q_vis = q[visited]
        le = q_vis[q_vis <= v_hat]
        ge = q_vis[q_vis >= v_hat]
        lo = float(np.max(le)) if le.size > 0 else -1e9
        hi = float(np.min(ge)) if ge.size > 0 else 1e9
        return float(np.clip(v_mix, lo, hi))

    v_node = (v_hat + float(np.sum(counts * q))) / (1.0 + n)
    if method == "v_monotone":
        return max(v_mix, v_node)
    if method == "v_monotone_interior":
        return v_mix if is_root else max(v_mix, v_node)
    if method == "v_monotone_beta":
        v_node_b = (v_hat + beta * float(np.sum(counts * q))) / (1.0 + beta * n)
        return v_mix if is_root else max(v_mix, v_node_b)

    raise ValueError(f"Unknown completion method: {method}")


def qtransform_sigma(
    completed_q: np.ndarray,
    c_val: float,
    counts: np.ndarray,
    sigma_mode: str = "mctx",
    c_visit: float = 50.0,
) -> np.ndarray:
    """Exact Danihelka et al. (paper) or `mctx` min-max rescaled sigma(q)."""
    max_visit = float(np.max(counts)) if counts.size > 0 else 0.0
    if sigma_mode == "paper":
        return (c_visit + max_visit) * 1.0 * completed_q
    if sigma_mode == "mctx":
        min_v = min(float(c_val), float(np.min(completed_q)))
        max_v = max(float(c_val), float(np.max(completed_q)))
        denom = max(max_v - min_v, 1e-8)
        scaled = (completed_q - min_v) / denom
        return (c_visit + max_visit) * 0.1 * scaled
    raise ValueError(f"Unknown sigma_mode: {sigma_mode}")


def improved_policy(
    pi: np.ndarray,
    q: np.ndarray,
    counts: np.ndarray,
    v_hat: float,
    method: str,
    sigma_mode: str = "mctx",
    is_root: bool = False,
) -> tuple[np.ndarray, float]:
    c_val = compute_completion(method, v_hat, pi, q, counts, is_root=is_root)
    completed_q = np.where(counts > 0, q, c_val)
    sig = qtransform_sigma(completed_q, c_val, counts, sigma_mode=sigma_mode)
    log_pi = np.log(np.maximum(pi, 1e-30))
    pi_imp = softmax_1d(log_pi + sig)
    return pi_imp, c_val


def simulate_interior_node(
    pi: np.ndarray,
    q: np.ndarray,
    v_hat: float,
    n_visits: int,
    method: str,
    sigma_mode: str = "mctx",
    rng: np.random.Generator | None = None,
    q_noise_std: float = 0.0,
) -> dict[str, Any]:
    """Run deterministic `gumbel_muzero_interior_action_selection` for n_visits."""
    k = len(pi)
    counts = np.zeros(k, dtype=np.float64)
    q_sums = np.zeros(k, dtype=np.float64)
    log_pi = np.log(np.maximum(pi, 1e-30))
    v_pi = float(np.dot(pi, q))
    best_action = int(np.argmax(q))
    vmix_lt_vnode_steps = 0

    for t in range(n_visits):
        q_est = np.where(counts > 0, q_sums / np.maximum(counts, 1.0), 0.0)
        if t > 0:
            vmix_t = compute_completion("v_mix", v_hat, pi, q_est, counts, is_root=False)
            vnode_t = (v_hat + float(np.sum(q_sums))) / (1.0 + t)
            if vmix_t + 1e-12 < vnode_t:
                vmix_lt_vnode_steps += 1
        c_val = compute_completion(method, v_hat, pi, q_est, counts, is_root=False)
        completed_q = np.where(counts > 0, q_est, c_val)
        sig = qtransform_sigma(completed_q, c_val, counts, sigma_mode=sigma_mode)
        pi_imp = softmax_1d(log_pi + sig)
        scores = pi_imp - counts / (1.0 + float(t))
        a = int(np.argmax(scores))
        obs_q = float(q[a])
        if q_noise_std > 0.0 and rng is not None:
            obs_q += float(rng.normal(0.0, q_noise_std))
        counts[a] += 1.0
        q_sums[a] += obs_q

    q_est = np.where(counts > 0, q_sums / np.maximum(counts, 1.0), 0.0)
    pi_final, c_final = improved_policy(pi, q_est, counts, v_hat, method, sigma_mode=sigma_mode, is_root=False)
    v_backup = (v_hat + float(np.sum(q_sums))) / (1.0 + float(n_visits))
    j_imp = float(np.dot(pi_final, q))
    return {
        "counts": counts,
        "v_backup": v_backup,
        "v_pi": v_pi,
        "j_imp": j_imp,
        "c_final": c_final,
        "backup_below_vpi": bool(v_backup < v_pi - 1e-12),
        "best_unvisited": bool(counts[best_action] == 0),
        "best_visits": int(counts[best_action]),
        "vmix_lt_vnode_frac": vmix_lt_vnode_steps / max(1, n_visits - 1),
    }


def simulate_two_level_root_flip(
    method: str,
    sigma_mode: str,
    budget_k: int,
    gumbel_scale: float = 0.0,
    n_trials: int = 200,
    seed: int = 42,
) -> dict[str, Any]:
    """2-level tree: Root has A (-> Node X, v_pi=0.355, q*=1.0) and B (leaf q=1/3).

    Exact v_hat at Node X is 0.355; exact v_hat at Root is 0.5*(0.355 + 1/3).
    At root, Sequential Halving / Gumbel-Top-2 visits A and B, delegating A visits
    to Node X's interior selector.
    """
    pi_x = np.array([0.40, 0.35, 0.25], dtype=np.float64)
    q_x = np.array([0.0, 0.3, 1.0], dtype=np.float64)
    v_hat_x = float(np.dot(pi_x, q_x))  # 71/200 = 0.355
    q_b = 1.0 / 3.0
    pi_root = np.array([0.5, 0.5], dtype=np.float64)
    v_hat_root = 0.5 * (v_hat_x + q_b)

    rng = np.random.default_rng(seed)
    trials = 1 if gumbel_scale == 0.0 else n_trials
    choose_a = 0
    v_a_list: list[float] = []

    for _ in range(trials):
        g = rng.gumbel(size=2) * gumbel_scale if gumbel_scale > 0.0 else np.zeros(2)
        n_a = budget_k // 2
        n_b = budget_k - n_a
        # Run Node X interior search for n_a - 1 interior simulations (first visit expands Node X with v_hat_x)
        if n_a <= 1:
            q_a_backed = v_hat_x
        else:
            res_x = simulate_interior_node(pi_x, q_x, v_hat_x, n_visits=n_a - 1, method=method, sigma_mode=sigma_mode)
            q_a_backed = res_x["v_backup"]
        v_a_list.append(q_a_backed)
        q_root = np.array([q_a_backed, q_b], dtype=np.float64)
        counts_root = np.array([float(n_a), float(n_b)], dtype=np.float64)
        c_root = compute_completion(method, v_hat_root, pi_root, q_root, counts_root, is_root=True)
        completed_root = np.where(counts_root > 0, q_root, c_root)
        sig_root = qtransform_sigma(completed_root, c_root, counts_root, sigma_mode=sigma_mode)
        scores = g + np.log(pi_root) + sig_root
        if int(np.argmax(scores)) == 0:
            choose_a += 1

    return {
        "prob_choose_A": choose_a / trials,
        "mean_backed_vA": float(np.mean(v_a_list)),
        "root_choice": "A" if (choose_a / trials) >= 0.5 else "B",
    }


def simulate_root_sequential_halving(
    pi: np.ndarray,
    q: np.ndarray,
    v_hat: float,
    m: int,
    n_budget: int,
    method: str,
    sigma_mode: str = "mctx",
    n_trials: int = 200,
    seed: int = 0,
) -> dict[str, float]:
    """Exact Gumbel Sequential Halving at root with candidate set size m and budget n."""
    rng = np.random.default_rng(seed)
    k = len(pi)
    log_pi = np.log(np.maximum(pi, 1e-30))
    j_vals = []
    act_q_vals = []
    best_probs = []
    best_a = int(np.argmax(q))

    for _ in range(n_trials):
        g = rng.gumbel(size=k)
        top_m = np.argsort(-(g + log_pi))[:m].tolist()
        counts = np.zeros(k, dtype=np.float64)
        active = list(top_m)
        phases = max(1, int(math.ceil(math.log2(max(2, m)))))
        rem = n_budget

        for phase in range(phases):
            if len(active) <= 1 or rem <= 0:
                break
            visits_each = max(1, int(math.floor(n_budget / (phases * len(active)))))
            for a in active:
                if rem <= 0:
                    break
                add = min(visits_each, rem)
                counts[a] += add
                rem -= add
            c_val = compute_completion(method, v_hat, pi, q, counts, is_root=True)
            completed_q = np.where(counts > 0, q, c_val)
            sig = qtransform_sigma(completed_q, c_val, counts, sigma_mode=sigma_mode)
            phase_scores = [(g[a] + log_pi[a] + sig[a], a) for a in active]
            phase_scores.sort(key=lambda x: x[0], reverse=True)
            keep = max(1, len(active) // 2)
            active = [a for _, a in phase_scores[:keep]]

        if rem > 0 and active:
            counts[active[0]] += rem

        pi_imp, c_val = improved_policy(pi, q, counts, v_hat, method, sigma_mode=sigma_mode, is_root=True)
        completed_q = np.where(counts > 0, q, c_val)
        sig = qtransform_sigma(completed_q, c_val, counts, sigma_mode=sigma_mode)
        chosen = max(top_m, key=lambda a: g[a] + log_pi[a] + sig[a])
        j_vals.append(float(np.dot(pi_imp, q)))
        act_q_vals.append(float(q[chosen]))
        best_probs.append(float(pi_imp[best_a]))

    return {
        "mean_J_pi_prime": float(np.mean(j_vals)),
        "mean_act_q": float(np.mean(act_q_vals)),
        "mean_pi_prime_best": float(np.mean(best_probs)),
    }


# =============================================================================
# Part A & Part B: Analytical, 10k Random Nodes, and Panel 7 Go-Scale Suite
# =============================================================================

def _eval_random_cell(args: tuple[int, str, str, np.ndarray, np.ndarray, np.ndarray]) -> tuple[int, str, str, dict[str, Any]]:
    n_vis, sm, m, pis, qs, v_pis = args
    n_random = len(v_pis)
    below = 0
    starved = 0
    vb_sum = 0.0
    j_sum = 0.0
    vmix_lt_sum = 0.0
    for i in range(n_random):
        res = simulate_interior_node(pis[i], qs[i], float(v_pis[i]), n_visits=n_vis, method=m, sigma_mode=sm)
        below += int(res["backup_below_vpi"])
        starved += int(res["best_unvisited"])
        vb_sum += res["v_backup"]
        j_sum += res["j_imp"]
        vmix_lt_sum += res["vmix_lt_vnode_frac"]
    return n_vis, sm, m, {
        "below_vpi_pct": round(100.0 * below / n_random, 3),
        "best_unvisited_pct": round(100.0 * starved / n_random, 3),
        "mean_v_backup": round(vb_sum / n_random, 6),
        "mean_j_imp": round(j_sum / n_random, 6),
        "mean_vmix_lt_vnode_pct": round(100.0 * vmix_lt_sum / n_random, 3),
    }


def run_part_a_exact_suite(n_random: int, seed: int = 42) -> dict[str, Any]:
    from concurrent.futures import ProcessPoolExecutor
    methods = ["v_mix", "clip_old", "v_exact", "v_monotone", "v_monotone_beta", "v_monotone_interior"]
    out: dict[str, Any] = {"n_random_nodes": n_random, "node_x": {}, "two_level_root_flip": {}, "random_nodes": {}}

    # 1. Node X (n=60)
    pi_x = np.array([0.40, 0.35, 0.25], dtype=np.float64)
    q_x = np.array([0.0, 0.3, 1.0], dtype=np.float64)
    v_hat_x = float(np.dot(pi_x, q_x))  # 0.355
    for sm in ("paper", "mctx"):
        out["node_x"][sm] = {}
        for m in methods:
            res = simulate_interior_node(pi_x, q_x, v_hat_x, n_visits=60, method=m, sigma_mode=sm)
            out["node_x"][sm][m] = {
                "v_backup": round(res["v_backup"], 6),
                "j_imp": round(res["j_imp"], 6),
                "counts": [int(x) for x in res["counts"]],
                "backup_below_vpi": res["backup_below_vpi"],
                "best_unvisited": res["best_unvisited"],
            }

    # 2. 2-Level Tree Root Flip (K in {8, 16, 64})
    for sm in ("paper", "mctx"):
        out["two_level_root_flip"][sm] = {}
        for K in (8, 16, 64):
            out["two_level_root_flip"][sm][f"K={K}"] = {}
            for m in methods:
                det = simulate_two_level_root_flip(m, sm, budget_k=K, gumbel_scale=0.0, seed=seed)
                stoch = simulate_two_level_root_flip(m, sm, budget_k=K, gumbel_scale=1.0, n_trials=200, seed=seed + K)
                out["two_level_root_flip"][sm][f"K={K}"][m] = {
                    "det_choice": det["root_choice"],
                    "det_backed_vA": round(det["mean_backed_vA"], 6),
                    "stoch_prob_A": round(stoch["prob_choose_A"], 4),
                }

    # 3. Random Dirichlet(1) Interior Nodes (k=8, n in {60, 200}) — parallelized across CPU cores
    rng = np.random.default_rng(seed)
    k = 8
    pis = rng.dirichlet(np.ones(k), size=n_random)
    qs = rng.uniform(0.0, 1.0, size=(n_random, k))
    v_pis = np.sum(pis * qs, axis=1)

    budgets = (60, 200) if n_random >= 1000 else (60,)
    tasks = [(n_vis, sm, m, pis, qs, v_pis) for n_vis in budgets for sm in ("paper", "mctx") for m in methods]
    for n_vis in budgets:
        out["random_nodes"][f"n={n_vis}"] = {"paper": {}, "mctx": {}}
    if n_random >= 1000:
        with ProcessPoolExecutor(max_workers=8) as ex:
            for n_vis, sm, m, stats in ex.map(_eval_random_cell, tasks):
                out["random_nodes"][f"n={n_vis}"][sm][m] = stats
    else:
        for t in tasks:
            n_vis, sm, m, stats = _eval_random_cell(t)
            out["random_nodes"][f"n={n_vis}"][sm][m] = stats
    return out


def run_part_b_optimistic_stress(is_smoke: bool, seed: int = 123) -> dict[str, Any]:
    methods = ["v_mix", "clip_old", "v_exact", "v_monotone", "v_monotone_interior"]
    k = 361
    pi_go = np.full(k, 0.80 / (k - 1), dtype=np.float64)
    pi_go[0] = 0.20
    q_go = np.zeros(k, dtype=np.float64)
    q_go[0] = 0.40  # v_pi = 0.08, v* = 0.40

    out: dict[str, Any] = {
        "go_root_fixed_V16": {},
        "go_interior_n50": {},
        "go_blunder_rescue_k361": {},
        "pessimistic_k16": {},
        "small_prior_root_sh_n32": {},
    }

    # 1. Panel 7 Go Root Fixed Visited Set V={0..15}, n=16 (exact match to Panel 7)
    counts_root16 = np.zeros(k, dtype=np.float64)
    counts_root16[:16] = 1.0
    deltas = (0.02, 0.05, 0.10) if is_smoke else (-0.10, 0.0, 0.02, 0.05, 0.10, 0.20)
    for delta in deltas:
        v_hat = float(np.clip(0.40 + delta, 0.0, 1.0))
        key = f"delta={delta:+.2f}"
        out["go_root_fixed_V16"][key] = {}
        for sm in ("paper", "mctx"):
            out["go_root_fixed_V16"][key][sm] = {}
            for m in methods:
                pi_imp, c_val = improved_policy(pi_go, q_go, counts_root16, v_hat, m, sigma_mode=sm, is_root=True)
                out["go_root_fixed_V16"][key][sm][m] = {
                    "c_val": round(c_val, 6),
                    "J_pi_prime": round(float(np.dot(pi_imp, q_go)), 6),
                    "pi_prime_best": round(float(pi_imp[0]), 6),
                }

    # 2. Panel 7 Go Interior n=50 Optimistic Stress (+0.02, +0.05, +0.10)
    for delta in (0.02, 0.05, 0.10):
        v_hat = 0.40 + delta
        key = f"delta={delta:+.2f}"
        out["go_interior_n50"][key] = {}
        for sm in ("paper", "mctx"):
            out["go_interior_n50"][key][sm] = {}
            for m in methods:
                res = simulate_interior_node(pi_go, q_go, v_hat, n_visits=50, method=m, sigma_mode=sm)
                out["go_interior_n50"][key][sm][m] = {
                    "best_visits_of_50": res["best_visits"],
                    "v_backup": round(res["v_backup"], 6),
                    "J_pi_prime": round(res["j_imp"], 6),
                }

    # 3. Go Tactical Blunder Rescue (k=361, top prior=0.0 blunder, #2=0.30, #3=1.0 win)
    pi_tac = np.full(k, 0.20 / (k - 3), dtype=np.float64)
    pi_tac[0], pi_tac[1], pi_tac[2] = 0.35, 0.30, 0.15
    q_tac = np.zeros(k, dtype=np.float64)
    q_tac[0], q_tac[1], q_tac[2] = 0.0, 0.30, 1.0
    v_pi_tac = float(np.dot(pi_tac, q_tac))  # 0.24
    for label, v_hat_tac in [("exact", v_pi_tac), ("opt_+0.05", v_pi_tac + 0.05)]:
        out["go_blunder_rescue_k361"][label] = {}
        for m in methods:
            res = simulate_interior_node(pi_tac, q_tac, v_hat_tac, n_visits=60, method=m, sigma_mode="mctx")
            out["go_blunder_rescue_k361"][label][m] = {
                "v_backup": round(res["v_backup"], 6),
                "best_visits_of_60": res["best_visits"],
                "best_unvisited": res["best_unvisited"],
            }

    # 4. Pessimistic v_hat - 0.15 (400 random nodes in full, 80 in smoke)
    n_pess = 80 if is_smoke else 400
    rng = np.random.default_rng(seed)
    pis_p = rng.dirichlet(np.ones(16), size=n_pess)
    qs_p = rng.uniform(0.0, 1.0, size=(n_pess, 16))
    v_hats_p = np.clip(np.sum(pis_p * qs_p, axis=1) - 0.15, 0.0, 1.0)
    for sm in ("paper", "mctx"):
        out["pessimistic_k16"][sm] = {}
        for m in methods:
            vb = [simulate_interior_node(pis_p[i], qs_p[i], float(v_hats_p[i]), 60, m, sm)["v_backup"] for i in range(n_pess)]
            out["pessimistic_k16"][sm][m] = {"mean_v_backup": round(float(np.mean(vb)), 6)}

    # 5. Small-Prior Root SH n=32 (+0.02 optimistic) -> why root keeps v_mix!
    pi_sm = np.full(64, 0.95 / 63.0, dtype=np.float64)
    pi_sm[0] = 0.05
    q_sm = np.zeros(64, dtype=np.float64)
    q_sm[0] = 0.40
    n_sh_trials = 60 if is_smoke else 300
    for sm in ("paper", "mctx"):
        out["small_prior_root_sh_n32"][sm] = {}
        for m in methods:
            res = simulate_root_sequential_halving(
                pi_sm, q_sm, v_hat=0.42, m=8, n_budget=32, method=m, sigma_mode=sm, n_trials=n_sh_trials, seed=seed
            )
            out["small_prior_root_sh_n32"][sm][m] = {kk: round(vv, 5) for kk, vv in res.items()}

    return out


# =============================================================================
# Part C: Real Neural `mctx` + `pgx` (JAX GPU) OR Pure-PyTorch Connect4 Smoke
# =============================================================================

def _run_part_c_jax_mctx_pgx(
    out_path: Path,
    results: dict[str, Any],
    is_smoke: bool,
    seeds: list[int],
    games_filter: list[str] | None = None,
) -> dict[str, Any]:
    """Real GPU JAX + `google-deepmind/mctx` + `sotetsuk/pgx` benchmark."""
    import jax
    import jax.numpy as jnp
    import mctx
    import pgx

    backend = jax.default_backend()
    devices = [str(d) for d in jax.devices()]
    part_c: dict[str, Any] = {
        "engine": "jax_mctx_pgx",
        "jax_backend": backend,
        "devices": devices,
        "games": {},
    }

    # --- Custom `mctx` qtransform implementing all 4 arms cleanly ---
    def make_qtransform(arm: str, value_scale: float = 0.1, maxvisit_init: float = 50.0, epsilon: float = 1e-8):
        def qtransform(tree, node_index):
            qvalues = tree.qvalues(node_index)
            visit_counts = tree.children_visits[node_index]
            raw_value = tree.raw_values[node_index]
            prior_probs = jax.nn.softmax(tree.children_prior_logits[node_index], axis=-1)
            prior_probs = jnp.maximum(jnp.finfo(prior_probs.dtype).tiny, prior_probs)

            sum_visit_counts = jnp.sum(visit_counts, axis=-1)
            visited_mask = visit_counts > 0
            weighted_q_num = jnp.sum(jnp.where(visited_mask, prior_probs, 0.0) * qvalues, axis=-1)
            probs_sum = jnp.sum(jnp.where(visited_mask, prior_probs, 0.0), axis=-1)
            weighted_q = weighted_q_num / jnp.where(probs_sum > 0.0, probs_sum, 1.0)
            mixed_value = (raw_value + sum_visit_counts * weighted_q) / (sum_visit_counts + 1.0)
            emp_node_value = (raw_value + jnp.sum(visit_counts * qvalues, axis=-1)) / (sum_visit_counts + 1.0)

            if arm == "v_mix":
                value = mixed_value
            elif arm == "v_exact":
                value = raw_value
            elif arm == "v_monotone":
                value = jnp.maximum(mixed_value, emp_node_value)
            elif arm == "v_monotone_interior":
                is_interior = node_index > 0
                value = jnp.where(is_interior, jnp.maximum(mixed_value, emp_node_value), mixed_value)
            elif arm == "clip_old":
                # Retracted Wave-1 bracket around raw_value
                le_mask = visited_mask & (qvalues <= raw_value[..., None])
                ge_mask = visited_mask & (qvalues >= raw_value[..., None])
                lo = jnp.max(jnp.where(le_mask, qvalues, -1e9), axis=-1)
                hi = jnp.min(jnp.where(ge_mask, qvalues, 1e9), axis=-1)
                has_visits = sum_visit_counts > 0
                value = jnp.where(has_visits, jnp.clip(mixed_value, lo, hi), raw_value)
            else:
                raise ValueError(f"Unknown mctx arm: {arm}")

            completed_qvalues = jnp.where(visited_mask, qvalues, value[..., None])
            # Exact mctx min-max rescaling
            min_value = jnp.minimum(value, jnp.min(completed_qvalues, axis=-1))
            max_value = jnp.maximum(value, jnp.max(completed_qvalues, axis=-1))
            completed_qvalues = (completed_qvalues - min_value[..., None]) / jnp.maximum(
                max_value[..., None] - min_value[..., None], epsilon
            )
            max_visit = jnp.max(visit_counts, axis=-1)
            return (maxvisit_init + max_visit)[..., None] * value_scale * completed_qvalues

        return qtransform

    # --- Pure-JAX Residual ConvNet (zero flax/haiku dependency!) ---
    def init_resnet(key, obs_shape: tuple[int, int, int], num_actions: int, channels: int = 48, num_blocks: int = 3):
        H, W, C_in = obs_shape
        params: dict[str, Any] = {}
        keys = jax.random.split(key, 6 + 2 * num_blocks)
        k_idx = 0

        def conv_w(k, kh, kw, cin, cout):
            scale = math.sqrt(2.0 / (kh * kw * cin))
            return jax.random.normal(k, (kh, kw, cin, cout), dtype=jnp.float32) * scale

        params["stem_w"] = conv_w(keys[k_idx], 3, 3, C_in, channels); k_idx += 1
        params["stem_b"] = jnp.zeros((channels,), dtype=jnp.float32)
        for b in range(num_blocks):
            params[f"b{b}_w1"] = conv_w(keys[k_idx], 3, 3, channels, channels); k_idx += 1
            params[f"b{b}_b1"] = jnp.zeros((channels,), dtype=jnp.float32)
            params[f"b{b}_w2"] = conv_w(keys[k_idx], 3, 3, channels, channels); k_idx += 1
            params[f"b{b}_b2"] = jnp.zeros((channels,), dtype=jnp.float32)
        params["pol_w"] = conv_w(keys[k_idx], 1, 1, channels, 4); k_idx += 1
        params["pol_b"] = jnp.zeros((4,), dtype=jnp.float32)
        params["pol_fc_w"] = jax.random.normal(keys[k_idx], (H * W * 4, num_actions)) * math.sqrt(1.0 / (H * W * 4)); k_idx += 1
        params["pol_fc_b"] = jnp.zeros((num_actions,), dtype=jnp.float32)
        params["val_w"] = conv_w(keys[k_idx], 1, 1, channels, 2); k_idx += 1
        params["val_b"] = jnp.zeros((2,), dtype=jnp.float32)
        params["val_fc1_w"] = jax.random.normal(keys[k_idx], (H * W * 2, 64)) * math.sqrt(2.0 / (H * W * 2)); k_idx += 1
        params["val_fc1_b"] = jnp.zeros((64,), dtype=jnp.float32)
        params["val_fc2_w"] = jax.random.normal(keys[k_idx], (64, 1)) * 0.1
        params["val_fc2_b"] = jnp.zeros((1,), dtype=jnp.float32)
        return params

    def layer_norm_nhwc(x):
        mean = jnp.mean(x, axis=-1, keepdims=True)
        var = jnp.var(x, axis=-1, keepdims=True)
        return (x - mean) / jnp.sqrt(var + 1e-5)

    def conv2d(x, w, b):
        # x: [B, H, W, C], w: [KH, KW, Cin, Cout]
        return jax.lax.conv_general_dilated(
            x, w, window_strides=(1, 1), padding="SAME", dimension_numbers=("NHWC", "HWIO", "NHWC")
        ) + b

    def apply_resnet(params, obs, num_blocks: int = 3):
        x = obs.astype(jnp.float32)
        h = jax.nn.silu(layer_norm_nhwc(conv2d(x, params["stem_w"], params["stem_b"])))
        for b in range(num_blocks):
            r = jax.nn.silu(layer_norm_nhwc(conv2d(h, params[f"b{b}_w1"], params[f"b{b}_b1"])))
            r = layer_norm_nhwc(conv2d(r, params[f"b{b}_w2"], params[f"b{b}_b2"]))
            h = jax.nn.silu(h + r)
        p = jax.nn.silu(conv2d(h, params["pol_w"], params["pol_b"]))
        p = p.reshape((p.shape[0], -1))
        logits = p @ params["pol_fc_w"] + params["pol_fc_b"]
        v = jax.nn.silu(conv2d(h, params["val_w"], params["val_b"]))
        v = v.reshape((v.shape[0], -1))
        v = jax.nn.silu(v @ params["val_fc1_w"] + params["val_fc1_b"])
        value = jnp.tanh((v @ params["val_fc2_w"] + params["val_fc2_b"]).squeeze(-1))
        return logits, value

    def make_recurrent_fn(env, num_blocks: int, value_bias: float = 0.0):
        step_vmap = jax.vmap(env.step)

        def recurrent_fn(params, rng_key, action, embedding):
            del rng_key
            cur_player = embedding.current_player
            next_state = step_vmap(embedding, action)
            logits, value = apply_resnet(params, next_state.observation, num_blocks=num_blocks)
            value = jnp.clip(value + value_bias, -1.0, 1.0)
            # Zero out value at terminal states
            value = jnp.where(next_state.terminated, 0.0, value)
            # Reward from perspective of cur_player (the player who just acted)
            reward = next_state.rewards[jnp.arange(next_state.rewards.shape[0]), cur_player]
            # If turn switched, discount = -1.0; if same player (rare pass), +1.0; if terminated, 0.0
            same_player = next_state.current_player == cur_player
            discount = jnp.where(next_state.terminated, 0.0, jnp.where(same_player, 1.0, -1.0))
            logits = jnp.where(next_state.legal_action_mask, logits, -1e9)
            return (
                mctx.RecurrentFnOutput(
                    reward=reward.astype(jnp.float32),
                    discount=discount.astype(jnp.float32),
                    prior_logits=logits.astype(jnp.float32),
                    value=value.astype(jnp.float32),
                ),
                next_state,
            )

        return recurrent_fn

    def train_selfplay_resnet(env, env_id: str, seed: int, num_iters: int, batch_size: int, max_steps: int, num_blocks: int = 3):
        key = jax.random.PRNGKey(seed)
        init_vmap = jax.vmap(env.init)
        step_vmap = jax.vmap(env.step)
        dummy_state = env.init(jax.random.PRNGKey(0))
        obs_shape = tuple(int(d) for d in dummy_state.observation.shape)
        num_actions = int(env.num_actions)

        key, k_init = jax.random.split(key)
        params = init_resnet(k_init, obs_shape, num_actions, channels=48, num_blocks=num_blocks)
        m_opt = jax.tree_util.tree_map(jnp.zeros_like, params)
        v_opt = jax.tree_util.tree_map(jnp.zeros_like, params)
        recurrent_fn = make_recurrent_fn(env, num_blocks=num_blocks, value_bias=0.0)
        qtrans_train = make_qtransform("v_mix")

        @jax.jit
        def collect_batch(params, rng_key):
            rng_key, k_env = jax.random.split(rng_key)
            states = init_vmap(jax.random.split(k_env, batch_size))

            def body(carry, _):
                st, rk = carry
                rk, k_search = jax.random.split(rk)
                logits, value = apply_resnet(params, st.observation, num_blocks=num_blocks)
                logits = jnp.where(st.legal_action_mask, logits, -1e9)
                root = mctx.RootFnOutput(prior_logits=logits, value=value, embedding=st)
                out = mctx.gumbel_muzero_policy(
                    params=params,
                    rng_key=k_search,
                    root=root,
                    recurrent_fn=recurrent_fn,
                    num_simulations=8,
                    invalid_actions=~st.legal_action_mask,
                    max_num_considered_actions=min(8, num_actions),
                    gumbel_scale=1.0,
                    qtransform=qtrans_train,
                )
                next_st = step_vmap(st, out.action)
                # Freeze already-terminated trajectories
                next_st = jax.tree_util.tree_map(
                    lambda n_leaf, o_leaf: jnp.where(
                        st.terminated.reshape((batch_size,) + (1,) * max(0, n_leaf.ndim - 1)), o_leaf, n_leaf
                    ),
                    next_st,
                    st,
                )
                return (next_st, rk), (st.observation, st.current_player, st.terminated, out.action_weights, st.legal_action_mask)

            (final_st, _), traj = jax.lax.scan(body, (states, rng_key), None, length=max_steps)
            # Final outcome per player [B, 2]
            final_rewards = final_st.rewards  # [B, 2]
            obs_seq, player_seq, term_seq, pi_seq, mask_seq = traj
            # Match each step's active player to final outcome
            # obs_seq: [T, B, H, W, C], player_seq: [T, B]
            T = obs_seq.shape[0]
            b_idx = jnp.broadcast_to(jnp.arange(batch_size)[None, :], (T, batch_size))
            z_seq = final_rewards[b_idx, player_seq]
            active_mask = (~term_seq).astype(jnp.float32)
            return obs_seq, pi_seq, z_seq, active_mask, mask_seq

        @jax.jit
        def train_step(params, m_opt, v_opt, step_idx, obs_b, pi_b, z_b, active_b, legal_b):
            def loss_fn(p):
                logits, val = apply_resnet(p, obs_b, num_blocks=num_blocks)
                logits = jnp.where(legal_b, logits, -1e9)
                log_probs = jax.nn.log_softmax(logits, axis=-1)
                pol_loss = -jnp.sum(pi_b * jnp.where(legal_b, log_probs, 0.0), axis=-1)
                val_loss = (val - z_b) ** 2
                denom = jnp.maximum(jnp.sum(active_b), 1.0)
                l2 = 1e-4 * sum(jnp.sum(x * x) for x in jax.tree_util.tree_leaves(p))
                return jnp.sum((pol_loss + val_loss) * active_b) / denom + l2

            loss, grads = jax.value_and_grad(loss_fn)(params)
            lr = 2e-3
            b1, b2, eps = 0.9, 0.999, 1e-8
            m_new = jax.tree_util.tree_map(lambda m, g: b1 * m + (1.0 - b1) * g, m_opt, grads)
            v_new = jax.tree_util.tree_map(lambda v, g: b2 * v + (1.0 - b2) * (g * g), v_opt, grads)
            bc1 = 1.0 - b1 ** step_idx
            bc2 = 1.0 - b2 ** step_idx
            p_new = jax.tree_util.tree_map(
                lambda p, m, v: p - lr * (m / bc1) / (jnp.sqrt(v / bc2) + eps),
                params,
                m_new,
                v_new,
            )
            return p_new, m_new, v_new, loss

        t0 = time.time()
        last_loss = 0.0
        for it in range(1, num_iters + 1):
            key, k_col, k_shuf = jax.random.split(key, 3)
            obs_s, pi_s, z_s, act_s, leg_s = collect_batch(params, k_col)
            N_tot = obs_s.shape[0] * obs_s.shape[1]
            obs_f = obs_s.reshape((N_tot,) + obs_shape)
            pi_f = pi_s.reshape((N_tot, num_actions))
            z_f = z_s.reshape((N_tot,))
            act_f = act_s.reshape((N_tot,))
            leg_f = leg_s.reshape((N_tot, num_actions))
            # Subsample a 512-item minibatch for fast Adam updates
            mb = min(512, N_tot)
            idx = jax.random.choice(k_shuf, N_tot, shape=(mb,), replace=False)
            params, m_opt, v_opt, loss = train_step(
                params, m_opt, v_opt, it, obs_f[idx], pi_f[idx], z_f[idx], act_f[idx], leg_f[idx]
            )
            last_loss = float(loss)
        return params, {"train_iters": num_iters, "final_loss": round(last_loss, 4), "train_time_s": round(time.time() - t0, 2)}

    def run_duplicate_arena(
        env,
        params,
        arm_a: str,
        arm_b: str,
        num_sims: int,
        value_bias: float,
        n_pairs: int,
        max_steps: int,
        seed: int,
        num_blocks: int = 3,
        gumbel_scale: float = 0.25,
    ) -> dict[str, Any]:
        """Duplicate-board head-to-head match: n_pairs boards played twice (swapping Black/White)."""
        init_vmap = jax.vmap(env.init)
        step_vmap = jax.vmap(env.step)
        num_actions = int(env.num_actions)
        rec_fn = make_recurrent_fn(env, num_blocks=num_blocks, value_bias=value_bias)
        qt_a = make_qtransform(arm_a)
        qt_b = make_qtransform(arm_b)
        max_k = min(16, num_actions)

        @functools.partial(jax.jit, static_argnums=(2,))
        def play_batch(init_states, rng_key, a_is_p0: bool):
            def step_body(carry, _):
                st, rk, vm_lt_cnt, tot_int_cnt = carry
                rk, k0, k1 = jax.random.split(rk, 3)
                logits, val = apply_resnet(params, st.observation, num_blocks=num_blocks)
                val = jnp.clip(val + value_bias, -1.0, 1.0)
                logits = jnp.where(st.legal_action_mask, logits, -1e9)
                root = mctx.RootFnOutput(prior_logits=logits, value=val, embedding=st)

                out_a = mctx.gumbel_muzero_policy(
                    params=params, rng_key=k0, root=root, recurrent_fn=rec_fn,
                    num_simulations=num_sims, invalid_actions=~st.legal_action_mask,
                    max_num_considered_actions=max_k, gumbel_scale=gumbel_scale, qtransform=qt_a,
                )
                out_b = mctx.gumbel_muzero_policy(
                    params=params, rng_key=k1, root=root, recurrent_fn=rec_fn,
                    num_simulations=num_sims, invalid_actions=~st.legal_action_mask,
                    max_num_considered_actions=max_k, gumbel_scale=gumbel_scale, qtransform=qt_b,
                )

                # Interior telemetry from arm_a search tree (nodes 1..num_sims with >1 visit)
                tree = out_a.search_tree
                # children_visits: [B, N_nodes, A], raw_values: [B, N_nodes]
                c_vis = tree.children_visits[:, 1:, :]
                sum_v = jnp.sum(c_vis, axis=-1)
                int_active = (sum_v > 1) & (~st.terminated[:, None])
                # Compute mixed vs node value at interior nodes
                # qvalues for all nodes: use tree.children_rewards + discount * child_val
                c_idx = tree.children_index[:, 1:, :]  # [B, N-1, A]
                b_grid = jnp.arange(c_idx.shape[0])[:, None, None]
                safe_c = jnp.maximum(c_idx, 0)
                child_vals = tree.node_values[b_grid, safe_c]
                q_all = tree.children_rewards[:, 1:, :] + tree.children_discounts[:, 1:, :] * child_vals
                prior_p = jax.nn.softmax(tree.children_prior_logits[:, 1:, :], axis=-1)
                vis_m = c_vis > 0
                p_sum = jnp.sum(jnp.where(vis_m, prior_p, 0.0), axis=-1)
                q_pi = jnp.sum(jnp.where(vis_m, prior_p, 0.0) * q_all, axis=-1) / jnp.where(p_sum > 0, p_sum, 1.0)
                raw_v = tree.raw_values[:, 1:]
                vmix = (raw_v + sum_v * q_pi) / (sum_v + 1.0)
                vnode = (raw_v + jnp.sum(c_vis * q_all, axis=-1)) / (sum_v + 1.0)
                vm_lt_cnt = vm_lt_cnt + jnp.sum(int_active & (vmix + 1e-6 < vnode))
                tot_int_cnt = tot_int_cnt + jnp.sum(int_active)

                use_a = (st.current_player == 0) if a_is_p0 else (st.current_player == 1)
                action = jnp.where(use_a, out_a.action, out_b.action)
                next_st = step_vmap(st, action)
                next_st = jax.tree_util.tree_map(
                    lambda nl, ol: jnp.where(st.terminated.reshape((n_pairs,) + (1,) * max(0, nl.ndim - 1)), ol, nl),
                    next_st, st,
                )
                return (next_st, rk, vm_lt_cnt, tot_int_cnt), None

            (final_st, _, vm_lt, tot_int), _ = jax.lax.scan(
                step_body, (init_states, rng_key, jnp.int32(0), jnp.int32(0)), None, length=max_steps
            )
            a_player = 0 if a_is_p0 else 1
            return final_st.rewards[:, a_player], vm_lt, tot_int

        key = jax.random.PRNGKey(seed)
        key, k_init, k_g1, k_g2 = jax.random.split(key, 4)
        init_states = init_vmap(jax.random.split(k_init, n_pairs))
        # Randomize 2 opening plies so duplicate pairs test diverse mid-game boards!
        for _ in range(2):
            key, k_op = jax.random.split(key)
            # Sample uniform legal opening move
            probs = init_states.legal_action_mask.astype(jnp.float32)
            probs = probs / jnp.maximum(jnp.sum(probs, axis=-1, keepdims=True), 1.0)
            op_actions = jax.vmap(lambda kk, pp: jax.random.choice(kk, num_actions, p=pp))(
                jax.random.split(k_op, n_pairs), probs
            )
            init_states = step_vmap(init_states, op_actions)

        t0 = time.time()
        r1, lt1, tot1 = play_batch(init_states, k_g1, True)
        r2, lt2, tot2 = play_batch(init_states, k_g2, False)
        r1.block_until_ready()
        r2.block_until_ready()
        elapsed = time.time() - t0

        r_all = np.concatenate([np.asarray(r1), np.asarray(r2)])
        wins = int(np.sum(r_all > 0.5))
        draws = int(np.sum(np.abs(r_all) <= 0.5))
        losses = int(np.sum(r_all < -0.5))
        total = len(r_all)
        score = (wins + 0.5 * draws) / total
        ci_lo, ci_hi = wilson_ci(wins + 0.5 * draws, total)
        tot_int_val = int(tot1) + int(tot2)
        lt_val = int(lt1) + int(lt2)
        return {
            "games": total,
            "wins": wins,
            "draws": draws,
            "losses": losses,
            "win_score": round(score, 4),
            "wilson_ci95": [round(ci_lo, 4), round(ci_hi, 4)],
            "elo_diff": round(score_to_elo(score), 1),
            "elo_ci95": [round(score_to_elo(ci_lo), 1), round(score_to_elo(ci_hi), 1)],
            "interior_nodes_observed": tot_int_val,
            "interior_vmix_lt_vnode_pct": round(100.0 * lt_val / max(1, tot_int_val), 2),
            "wall_s": round(elapsed, 2),
        }

    game_configs = [
        ("connect_four", 42, 40 if not is_smoke else 8, 64 if not is_smoke else 16),
        ("othello", 64, 45 if not is_smoke else 8, 64 if not is_smoke else 16),
        ("go_9x9", 100, 50 if not is_smoke else 8, 48 if not is_smoke else 16),
    ]
    if games_filter:
        game_configs = [g for g in game_configs if g[0] in games_filter]
    budgets = [2, 4, 8, 16, 32] if not is_smoke else [4, 16]
    biases = [0.0, 0.02, 0.05, 0.10] if not is_smoke else [0.0, 0.05]
    n_pairs = 64 if not is_smoke else 16  # 128 duplicate games per seed

    for env_id, max_steps, train_iters, train_bs in game_configs:
        print(f"\n[E3.1-JAX] Starting Pgx game: {env_id} (iters={train_iters}, seeds={seeds})")
        env = pgx.make(env_id)
        game_res: dict[str, Any] = {"training": {}, "budget_sweep_clean": {}, "optimistic_bias_stress": {}}

        # Train one ResNet per seed (3 seeds in full)
        seed_params = []
        for s in seeds:
            p, info = train_selfplay_resnet(env, env_id, seed=s, num_iters=train_iters, batch_size=train_bs, max_steps=max_steps)
            seed_params.append((s, p))
            game_res["training"][f"seed_{s}"] = info
            print(f"  [E3.1-JAX] {env_id} seed={s} trained: {info}")

        # 1. Clean budget sweep (n in {2, 4, 8, 16, 32})
        for n_sim in budgets:
            cell: dict[str, Any] = {}
            for matchup_name, arm_a, arm_b in [
                ("v_monotone_interior_vs_v_mix", "v_monotone_interior", "v_mix"),
                ("v_monotone_vs_v_mix", "v_monotone", "v_mix"),
                ("v_exact_vs_v_mix", "v_exact", "v_mix"),
            ]:
                per_seed = []
                tot_w, tot_d, tot_l, tot_g = 0, 0, 0, 0
                tot_lt, tot_int = 0, 0
                for s, p in seed_params:
                    r = run_duplicate_arena(
                        env, p, arm_a, arm_b, num_sims=n_sim, value_bias=0.0,
                        n_pairs=n_pairs, max_steps=max_steps, seed=1000 * s + n_sim,
                    )
                    per_seed.append({"seed": s, **r})
                    tot_w += r["wins"]; tot_d += r["draws"]; tot_l += r["losses"]; tot_g += r["games"]
                    tot_int += r["interior_nodes_observed"]
                    tot_lt += int(round(r["interior_vmix_lt_vnode_pct"] * r["interior_nodes_observed"] / 100.0))
                agg_score = (tot_w + 0.5 * tot_d) / max(1, tot_g)
                ci_lo, ci_hi = wilson_ci(tot_w + 0.5 * tot_d, tot_g)
                cell[matchup_name] = {
                    "games": tot_g,
                    "wins": tot_w,
                    "draws": tot_d,
                    "losses": tot_l,
                    "win_score": round(agg_score, 4),
                    "elo_diff": round(score_to_elo(agg_score), 1),
                    "elo_ci95": [round(score_to_elo(ci_lo), 1), round(score_to_elo(ci_hi), 1)],
                    "interior_vmix_lt_vnode_pct": round(100.0 * tot_lt / max(1, tot_int), 2),
                    "per_seed": per_seed,
                }
            game_res["budget_sweep_clean"][f"n={n_sim}"] = cell
            part_c["games"][env_id] = game_res
            results["part_c_neural_mctx_pgx"] = part_c
            atomic_write_json(out_path, results)

        # 2. Optimistic value-head bias stress sweep at n=16 (confirming Panel 7!)
        for bias in biases:
            bkey = f"bias={bias:+.2f}"
            bcell: dict[str, Any] = {}
            for matchup_name, arm_a, arm_b in [
                ("v_monotone_interior_vs_v_mix", "v_monotone_interior", "v_mix"),
                ("clip_old_vs_v_mix", "clip_old", "v_mix"),
                ("v_exact_vs_v_mix", "v_exact", "v_mix"),
            ]:
                tot_w, tot_d, tot_l, tot_g = 0, 0, 0, 0
                for s, p in seed_params:
                    r = run_duplicate_arena(
                        env, p, arm_a, arm_b, num_sims=16, value_bias=bias,
                        n_pairs=n_pairs, max_steps=max_steps, seed=5000 * s + int(bias * 100),
                    )
                    tot_w += r["wins"]; tot_d += r["draws"]; tot_l += r["losses"]; tot_g += r["games"]
                agg_score = (tot_w + 0.5 * tot_d) / max(1, tot_g)
                ci_lo, ci_hi = wilson_ci(tot_w + 0.5 * tot_d, tot_g)
                bcell[matchup_name] = {
                    "games": tot_g,
                    "wins": tot_w,
                    "draws": tot_d,
                    "losses": tot_l,
                    "win_score": round(agg_score, 4),
                    "elo_diff": round(score_to_elo(agg_score), 1),
                    "elo_ci95": [round(score_to_elo(ci_lo), 1), round(score_to_elo(ci_hi), 1)],
                }
            game_res["optimistic_bias_stress"][bkey] = bcell
            part_c["games"][env_id] = game_res
            results["part_c_neural_mctx_pgx"] = part_c
            atomic_write_json(out_path, results)

    return part_c


def _run_part_c_numpy_connect4_fallback(seed: int = 42, n_pairs: int = 10) -> dict[str, Any]:
    """Pure-NumPy/PyTorch Connect4 Gumbel-MCTS smoke fallback when JAX/mctx/pgx are absent."""
    # Lightweight 6x7 Connect4 engine + PyTorch neural heuristic evaluator
    import torch
    import torch.nn as nn

    torch.manual_seed(seed)
    net = nn.Sequential(nn.Linear(84, 64), nn.ReLU(), nn.Linear(64, 8))  # 7 logits + 1 value

    def check_win(board: np.ndarray, player: int) -> bool:
        for r in range(6):
            for c in range(7):
                if board[r, c] != player:
                    continue
                for dr, dc in ((0, 1), (1, 0), (1, 1), (1, -1)):
                    if all(0 <= r + i * dr < 6 and 0 <= c + i * dc < 7 and board[r + i * dr, c + i * dc] == player for i in range(4)):
                        return True
        return False

    def eval_pos(board: np.ndarray, player: int, value_bias: float = 0.0) -> tuple[np.ndarray, float]:
        feat = np.concatenate([(board == player).astype(np.float32).ravel(), (board == -player).astype(np.float32).ravel()])
        with torch.no_grad():
            out = net(torch.from_numpy(feat)).numpy()
        logits = out[:7]
        # Add mild tactical heuristic (center column + immediate winning moves)
        legal = board[0] == 0
        for col in range(7):
            if not legal[col]:
                logits[col] = -1e9
                continue
            row = np.where(board[:, col] == 0)[0][-1]
            board[row, col] = player
            if check_win(board, player):
                logits[col] += 3.0
            board[row, col] = 0
        pi = softmax_1d(logits)
        v = float(np.clip(math.tanh(float(out[7])) + value_bias, -1.0, 1.0))
        return pi, v

    def gumbel_search_c4(board: np.ndarray, player: int, method: str, n_sims: int, value_bias: float, rng: np.random.Generator) -> tuple[int, int, int]:
        # 2-ply Gumbel search with interior action selection
        pi_r, v_r = eval_pos(board, player, value_bias=value_bias)
        legal = np.where(board[0] == 0)[0]
        if len(legal) == 1:
            return int(legal[0]), 0, 0
        g = rng.gumbel(size=7) * 0.2
        counts_r = np.zeros(7, dtype=np.float64)
        q_sum_r = np.zeros(7, dtype=np.float64)
        # Child interior trees
        child_counts: dict[int, np.ndarray] = {}
        child_qsum: dict[int, np.ndarray] = {}
        child_pi: dict[int, np.ndarray] = {}
        child_vhat: dict[int, float] = {}
        child_boards: dict[int, np.ndarray] = {}
        vmix_lt, tot_int = 0, 0

        for _ in range(n_sims):
            q_est_r = np.where(counts_r > 0, q_sum_r / np.maximum(counts_r, 1.0), 0.0)
            c_r = compute_completion(method, v_r, pi_r, q_est_r, counts_r, is_root=True)
            comp_r = np.where(counts_r > 0, q_est_r, c_r)
            sig_r = qtransform_sigma(comp_r, c_r, counts_r, sigma_mode="mctx")
            pi_imp_r = softmax_1d(np.where(board[0] == 0, np.log(np.maximum(pi_r, 1e-30)) + sig_r, -1e9))
            scores_r = np.where(board[0] == 0, pi_imp_r - counts_r / (1.0 + np.sum(counts_r)), -1e9)
            a = int(np.argmax(scores_r))

            if a not in child_boards:
                b2 = board.copy()
                row = np.where(b2[:, a] == 0)[0][-1]
                b2[row, a] = player
                child_boards[a] = b2
                if check_win(b2, player):
                    val = 1.0
                elif not np.any(b2[0] == 0):
                    val = 0.0
                else:
                    cpi, cv = eval_pos(b2, -player, value_bias=value_bias)
                    child_pi[a], child_vhat[a] = cpi, cv
                    child_counts[a] = np.zeros(7, dtype=np.float64)
                    child_qsum[a] = np.zeros(7, dtype=np.float64)
                    val = -cv
            else:
                b2 = child_boards[a]
                if a not in child_pi:
                    val = 1.0 if check_win(b2, player) else 0.0
                else:
                    cc, cqs, cpi, cv = child_counts[a], child_qsum[a], child_pi[a], child_vhat[a]
                    cq_est = np.where(cc > 0, cqs / np.maximum(cc, 1.0), 0.0)
                    if np.sum(cc) > 0:
                        tot_int += 1
                        if compute_completion("v_mix", cv, cpi, cq_est, cc, is_root=False) + 1e-9 < (cv + np.sum(cqs)) / (1.0 + np.sum(cc)):
                            vmix_lt += 1
                    c_int = compute_completion(method, cv, cpi, cq_est, cc, is_root=False)
                    comp_i = np.where(cc > 0, cq_est, c_int)
                    sig_i = qtransform_sigma(comp_i, c_int, cc, sigma_mode="mctx")
                    pi_imp_i = softmax_1d(np.where(b2[0] == 0, np.log(np.maximum(cpi, 1e-30)) + sig_i, -1e9))
                    scores_i = np.where(b2[0] == 0, pi_imp_i - cc / (1.0 + np.sum(cc)), -1e9)
                    a2 = int(np.argmax(scores_i))
                    b3 = b2.copy()
                    row2 = np.where(b3[:, a2] == 0)[0][-1]
                    b3[row2, a2] = -player
                    if check_win(b3, -player):
                        opp_v = 1.0
                    elif not np.any(b3[0] == 0):
                        opp_v = 0.0
                    else:
                        _, v3 = eval_pos(b3, player, value_bias=value_bias)
                        opp_v = -v3
                    cc[a2] += 1.0
                    cqs[a2] += opp_v
                    val = -opp_v
            counts_r[a] += 1.0
            q_sum_r[a] += val

        q_est_r = np.where(counts_r > 0, q_sum_r / np.maximum(counts_r, 1.0), 0.0)
        c_r = compute_completion(method, v_r, pi_r, q_est_r, counts_r, is_root=True)
        comp_r = np.where(counts_r > 0, q_est_r, c_r)
        sig_r = qtransform_sigma(comp_r, c_r, counts_r, sigma_mode="mctx")
        final_scores = np.where(board[0] == 0, g + np.log(np.maximum(pi_r, 1e-30)) + sig_r, -1e9)
        return int(np.argmax(final_scores)), vmix_lt, tot_int

    rng = np.random.default_rng(seed)
    matchups: dict[str, Any] = {}
    for bias in (0.0, 0.05):
        bkey = f"bias={bias:+.2f}"
        matchups[bkey] = {}
        for mname, arm_a, arm_b in [("v_monotone_interior_vs_v_mix", "v_monotone_interior", "v_mix"), ("clip_old_vs_v_mix", "clip_old", "v_mix")]:
            wins, draws, losses, vlt, tint = 0, 0, 0, 0, 0
            for pair in range(n_pairs):
                # Random 2-ply opening
                open_board = np.zeros((6, 7), dtype=np.int8)
                for ply, pl in enumerate((1, -1)):
                    col = int(rng.integers(0, 7))
                    row = np.where(open_board[:, col] == 0)[0][-1]
                    open_board[row, col] = pl
                for a_side in (1, -1):
                    b = open_board.copy()
                    cur = 1
                    winner = 0
                    for _ in range(40):
                        if not np.any(b[0] == 0):
                            break
                        method = arm_a if cur == a_side else arm_b
                        col, lt, ti = gumbel_search_c4(b, cur, method, n_sims=8, value_bias=bias, rng=rng)
                        if cur == a_side:
                            vlt += lt; tint += ti
                        row = np.where(b[:, col] == 0)[0][-1]
                        b[row, col] = cur
                        if check_win(b, cur):
                            winner = cur
                            break
                        cur = -cur
                    if winner == a_side:
                        wins += 1
                    elif winner == 0:
                        draws += 1
                    else:
                        losses += 1
            tot = wins + draws + losses
            sc = (wins + 0.5 * draws) / max(1, tot)
            lo, hi = wilson_ci(wins + 0.5 * draws, tot)
            matchups[bkey][mname] = {
                "games": tot, "wins": wins, "draws": draws, "losses": losses,
                "win_score": round(sc, 4), "elo_diff": round(score_to_elo(sc), 1),
                "elo_ci95": [round(score_to_elo(lo), 1), round(score_to_elo(hi), 1)],
                "interior_vmix_lt_vnode_pct": round(100.0 * vlt / max(1, tint), 2),
            }
    return {
        "engine": "pytorch_numpy_connect4_cpu_smoke_fallback",
        "note": "JAX/mctx/pgx not installed locally; GPU --full installs jax[cuda12]+mctx+pgx for Connect4, Othello & 9x9 Go.",
        "connect_four_n8": matchups,
    }


# =============================================================================
# Markdown Summary Printer & Main Entrypoint
# =============================================================================

def print_markdown_summary(results: dict[str, Any]) -> None:
    print("\n## E3.1 Summary: Gumbel MuZero `v_monotone` vs `v_mix`")
    pa = results.get("part_a_exact_vhat")
    if pa:
        print("\n### Part A: Exact-v_hat Suite (Node X, 2-Level Root Flip, Random Interior Nodes)")
        print("| Benchmark | `v_mix` | `clip_old` (retracted) | `v_exact` | **`v_monotone`** | **`v_monotone_interior`** |")
        print("|---|---|---|---|---|---|")
        nx_p, nx_m = pa["node_x"]["paper"], pa["node_x"]["mctx"]
        print(
            f"| Node X n=60 (V_b paper/mctx) | `{nx_p['v_mix']['v_backup']:.4f} / {nx_m['v_mix']['v_backup']:.4f}` "
            f"| `{nx_p['clip_old']['v_backup']:.4f} / {nx_m['clip_old']['v_backup']:.4f}` "
            f"| `{nx_p['v_exact']['v_backup']:.4f} / {nx_m['v_exact']['v_backup']:.4f}` "
            f"| **`{nx_p['v_monotone']['v_backup']:.4f} / {nx_m['v_monotone']['v_backup']:.4f}`** "
            f"| **`{nx_p['v_monotone_interior']['v_backup']:.4f} / {nx_m['v_monotone_interior']['v_backup']:.4f}`** |"
        )
        rf = pa["two_level_root_flip"]["mctx"]
        def _rf_str(m: str) -> str:
            return "/".join(rf[f"K={K}"][m]["det_choice"] for K in (8, 16, 64))
        print(
            f"| 2-Level Root Flip K=8/16/64 (mctx) | `{_rf_str('v_mix')}` | `{_rf_str('clip_old')}` "
            f"| `{_rf_str('v_exact')}` | **`{_rf_str('v_monotone')}`** | **`{_rf_str('v_monotone_interior')}`** |"
        )
        for bkey, bval in pa["random_nodes"].items():
            rp, rm = bval["paper"], bval["mctx"]
            print(
                f"| Rand Nodes ({pa['n_random_nodes']}, {bkey}) `<v_pi` % (p/m) "
                f"| `{rp['v_mix']['below_vpi_pct']:.2f}% / {rm['v_mix']['below_vpi_pct']:.2f}%` "
                f"| `{rp['clip_old']['below_vpi_pct']:.2f}% / {rm['clip_old']['below_vpi_pct']:.2f}%` "
                f"| `{rp['v_exact']['below_vpi_pct']:.2f}% / {rm['v_exact']['below_vpi_pct']:.2f}%` "
                f"| **`{rp['v_monotone']['below_vpi_pct']:.2f}% / {rm['v_monotone']['below_vpi_pct']:.2f}%`** "
                f"| **`{rp['v_monotone_interior']['below_vpi_pct']:.2f}% / {rm['v_monotone_interior']['below_vpi_pct']:.2f}%`** |"
            )
            print(
                f"| Rand Nodes ({pa['n_random_nodes']}, {bkey}) Best-Unvis % (p/m) "
                f"| `{rp['v_mix']['best_unvisited_pct']:.1f}% / {rm['v_mix']['best_unvisited_pct']:.1f}%` "
                f"| `{rp['clip_old']['best_unvisited_pct']:.1f}% / {rm['clip_old']['best_unvisited_pct']:.1f}%` "
                f"| `{rp['v_exact']['best_unvisited_pct']:.1f}% / {rm['v_exact']['best_unvisited_pct']:.1f}%` "
                f"| **`{rp['v_monotone']['best_unvisited_pct']:.1f}% / {rm['v_monotone']['best_unvisited_pct']:.1f}%`** "
                f"| **`{rp['v_monotone_interior']['best_unvisited_pct']:.1f}% / {rm['v_monotone_interior']['best_unvisited_pct']:.1f}%`** |"
            )

    pb = results.get("part_b_optimistic_stress")
    if pb:
        print("\n### Part B: Panel 7 Optimistic-v_hat Stress Suite (Go k=361)")
        print("| Stress Test | `v_mix` | `clip_old` (RETRACTED) | `v_exact` | **`v_monotone`** | **`v_monotone_interior`** |")
        print("|---|---|---|---|---|---|")
        for dk in ("delta=+0.02", "delta=+0.05", "delta=+0.10"):
            if dk in pb["go_root_fixed_V16"]:
                gp, gm = pb["go_root_fixed_V16"][dk]["paper"], pb["go_root_fixed_V16"][dk]["mctx"]
                print(
                    f"| Go Root V16 {dk} J(pi') (p/m) | `{gp['v_mix']['J_pi_prime']:.4f}/{gm['v_mix']['J_pi_prime']:.4f}` "
                    f"| `{gp['clip_old']['J_pi_prime']:.4f}/{gm['clip_old']['J_pi_prime']:.4f}` "
                    f"| `{gp['v_exact']['J_pi_prime']:.4f}/{gm['v_exact']['J_pi_prime']:.4f}` "
                    f"| **`{gp['v_monotone']['J_pi_prime']:.4f}/{gm['v_monotone']['J_pi_prime']:.4f}`** "
                    f"| **`{gp['v_monotone_interior']['J_pi_prime']:.4f}/{gm['v_monotone_interior']['J_pi_prime']:.4f}`** |"
                )
        for dk in ("delta=+0.02", "delta=+0.10"):
            gp, gm = pb["go_interior_n50"][dk]["paper"], pb["go_interior_n50"][dk]["mctx"]
            print(
                f"| Go Interior n=50 {dk} V_b (p/m) | `{gp['v_mix']['v_backup']:.4f}/{gm['v_mix']['v_backup']:.4f}` "
                f"| `{gp['clip_old']['v_backup']:.4f}/{gm['clip_old']['v_backup']:.4f}` "
                f"| `{gp['v_exact']['v_backup']:.4f}/{gm['v_exact']['v_backup']:.4f}` "
                f"| **`{gp['v_monotone']['v_backup']:.4f}/{gm['v_monotone']['v_backup']:.4f}`** "
                f"| **`{gp['v_monotone_interior']['v_backup']:.4f}/{gm['v_monotone_interior']['v_backup']:.4f}`** |"
            )
        tb = pb["go_blunder_rescue_k361"]
        print(
            f"| Go Blunder Rescue k=361 (ex/opt05) | `{tb['exact']['v_mix']['v_backup']:.4f}/{tb['opt_+0.05']['v_mix']['v_backup']:.4f}` "
            f"| `{tb['exact']['clip_old']['v_backup']:.4f}/{tb['opt_+0.05']['clip_old']['v_backup']:.4f}` "
            f"| `{tb['exact']['v_exact']['v_backup']:.4f}/{tb['opt_+0.05']['v_exact']['v_backup']:.4f}` "
            f"| **`{tb['exact']['v_monotone']['v_backup']:.4f}/{tb['opt_+0.05']['v_monotone']['v_backup']:.4f}`** "
            f"| **`{tb['exact']['v_monotone_interior']['v_backup']:.4f}/{tb['opt_+0.05']['v_monotone_interior']['v_backup']:.4f}`** |"
        )
        sp = pb["small_prior_root_sh_n32"]["mctx"]
        print(
            f"| SmPrior Root SH n=32 +0.02 J(pi') (mctx) | `{sp['v_mix']['mean_J_pi_prime']:.4f}` | `{sp['clip_old']['mean_J_pi_prime']:.4f}` "
            f"| `{sp['v_exact']['mean_J_pi_prime']:.4f}` | `{sp['v_monotone']['mean_J_pi_prime']:.4f}` | **`{sp['v_monotone_interior']['mean_J_pi_prime']:.4f}`** |"
        )

    pc = results.get("part_c_neural_mctx_pgx")
    if pc:
        print(f"\n### Part C: Neural Search Tournaments (`{pc.get('engine', 'unknown')}`)")
        if pc.get("engine") == "jax_mctx_pgx":
            print("| Game | Budget / Bias | Matchup | Win Score | Elo Diff (95% CI) | Int `v_mix<v_node` % |")
            print("|---|---|---|---|---|---|")
            for gid, gval in pc.get("games", {}).items():
                for nkey, ncell in gval.get("budget_sweep_clean", {}).items():
                    for mname, mval in ncell.items():
                        print(
                            f"| {gid} | {nkey} clean | `{mname}` | `{mval['win_score']:.3f}` ({mval['wins']}W/{mval['draws']}D/{mval['losses']}L) "
                            f"| `{mval['elo_diff']:+.1f}` `[{mval['elo_ci95'][0]:+.1f}, {mval['elo_ci95'][1]:+.1f}]` | `{mval['interior_vmix_lt_vnode_pct']:.1f}%` |"
                        )
                for bkey, bcell in gval.get("optimistic_bias_stress", {}).items():
                    for mname, mval in bcell.items():
                        print(
                            f"| {gid} | n=16 {bkey} | `{mname}` | `{mval['win_score']:.3f}` "
                            f"| `{mval['elo_diff']:+.1f}` `[{mval['elo_ci95'][0]:+.1f}, {mval['elo_ci95'][1]:+.1f}]` | — |"
                        )
        else:
            for bkey, bcell in pc.get("connect_four_n8", {}).items():
                for mname, mval in bcell.items():
                    print(
                        f"- Connect4 CPU-smoke ({bkey}) `{mname}`: score=`{mval['win_score']:.3f}` "
                        f"({mval['wins']}W/{mval['draws']}D/{mval['losses']}L), Elo=`{mval['elo_diff']:+.1f}`, "
                        f"int `v_mix<v_node`=`{mval['interior_vmix_lt_vnode_pct']:.1f}%`"
                    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Track E3.1: Gumbel MuZero mctx + Pgx v_monotone suite")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--smoke", action="store_true", help="Fast CPU smoke test (<20s)")
    mode.add_argument("--full", action="store_true", help="Full multi-seed GPU flagship run")
    part_grp = parser.add_mutually_exclusive_group()
    part_grp.add_argument("--cpu-only", action="store_true", help="Run ONLY Parts A & B locally on CPU ($0)")
    part_grp.add_argument("--gpu-only", action="store_true", help="Skip CPU Parts A & B and run ONLY GPU Part C (JAX mctx + pgx)")
    parser.add_argument("--games", type=str, default="", help="Comma-separated Pgx game filter (e.g. go_9x9,othello)")
    parser.add_argument("--out-dir", type=str, default="results/e3_deeprl", help="Output directory for JSON receipts")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    is_smoke = args.smoke or (not args.full)
    games_filter = [g.strip() for g in args.games.split(",") if g.strip()] if args.games else None
    if args.cpu_only:
        fname = "e3_1_mctx_cpu_ab_results.json"
    elif games_filter:
        fname = f"e3_1_mctx_{'_'.join(games_filter)}_results.json"
    else:
        fname = "e3_1_mctx_results.json"
    out_path = Path(args.out_dir) / fname
    t_start = time.time()

    results: dict[str, Any] = {
        "experiment": "E3.1_gumbel_muzero_mctx_pgx",
        "mode": "smoke" if is_smoke else "full",
        "scope": "cpu_only_ab" if args.cpu_only else ("gpu_only_c" if args.gpu_only else "all"),
        "started_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "status": "running",
    }
    atomic_write_json(out_path, results)

    if not args.gpu_only:
        n_random = 500 if is_smoke else 10000
        print(f"[E3.1] Running Part A: Exact-v_hat suite (n_random={n_random})...")
        results["part_a_exact_vhat"] = run_part_a_exact_suite(n_random=n_random, seed=args.seed)
        atomic_write_json(out_path, results)

        print("[E3.1] Running Part B: Panel 7 Optimistic-v_hat & Go k=361 stress suite...")
        results["part_b_optimistic_stress"] = run_part_b_optimistic_stress(is_smoke=is_smoke, seed=args.seed + 1)
        atomic_write_json(out_path, results)

    if not args.cpu_only:
        print("[E3.1] Running Part C: Neural mctx + pgx Connect4 / Othello / 9x9 Go...")
        jax_ready = False
        if not is_smoke:
            try:
                import jax  # noqa: F401
                import mctx  # noqa: F401
                import pgx  # noqa: F401
                jax_ready = True
            except Exception as exc:
                print(f"[E3.1] WARN: JAX/mctx/pgx unavailable ({exc!r}); using PyTorch/NumPy fallback.")

        if jax_ready:
            seeds = [args.seed, args.seed + 1, args.seed + 2]
            results["part_c_neural_mctx_pgx"] = _run_part_c_jax_mctx_pgx(
                out_path, results, is_smoke=False, seeds=seeds, games_filter=games_filter
            )
        else:
            results["part_c_neural_mctx_pgx"] = _run_part_c_numpy_connect4_fallback(
                seed=args.seed, n_pairs=6 if is_smoke else 32
            )

    results["status"] = "completed"
    results["elapsed_seconds"] = round(time.time() - t_start, 2)
    atomic_write_json(out_path, results)
    print_markdown_summary(results)
    print(f"\n[E3.1] Saved receipt -> {out_path} ({results['elapsed_seconds']}s)")


if __name__ == "__main__":
    main()
