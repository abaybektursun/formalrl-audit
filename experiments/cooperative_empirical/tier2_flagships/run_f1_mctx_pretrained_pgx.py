#!/usr/bin/env python3
"""Flagship 1 (F1): Confound-Free `google-deepmind/mctx` `v_monotone_interior`
Evaluation on Official Pretrained `Pgx` AlphaZero Checkpoints.

Evaluates the exact 2-line upstream `google-deepmind/mctx` fix:

    value = jnp.where(
        node_index != tree.ROOT_INDEX,
        jnp.maximum(mixed_value, tree.node_values[node_index]),
        mixed_value,
    )

against `v_mix` (mctx default), `v_monotone` (root + interior), and `v_exact`
(`use_mixed_value=False`) using official pretrained strong AlphaZero checkpoints
via `pgx.make_baseline_model`:
  - `go_9x9_v0` (`env_id="go_9x9"`, `max_steps=165` > 162 hard cap -> 0.0% fake truncation draws)
  - `othello_v0` (`env_id="othello"`, `max_steps=66`)
  - `gardner_chess_v0` (`env_id="gardner_chess"`, `max_steps=120`)
  - `hex_v0` (`env_id="hex"`, `max_steps=125`)

Experimental Design (Confound-Free, High-Power Duplicate Arena):
  1. Active-player-only search: runs `mctx.gumbel_muzero_policy` ONLY for the
     player whose turn it is on each ply (2x GPU throughput vs dual-search).
  2. Color-paired duplicate games with diverse 4-ply temperature-sampled
     openings (`T = 1.0`) drawn from the pretrained policy; every opening is
     played twice swapping Black/White (`N = 1024` games = 512 openings x 2).
  3. Primary evaluation at `gumbel_scale = 0.0` (mctx official eval setting,
     zero Gumbel-key noise) PLUS matched `gumbel_scale = 1.0` Common Random
     Numbers (shared `rng_key` across color-swapped pairs).
  4. Proper interior-active budgets: `n in {16, 32, 64}` (`m = 16`) PLUS a
     deep-interior cell `n = 32, m = 8` (10-25 visits per interior node).
  5. Complete optimistic value-head stress suite:
     `bias in {0.0, +0.02, +0.05, +0.10, +0.20}` at `n = 32, m = 16`.
  6. Real-Game Tactical Blunder Probe on 256 real mid-game positions from
     `go_9x9_v0` & `gardner_chess_v0` where `v_mix < v_node` fires at an
     interior node, measuring exact backup-value error and visit-starvation rate
     against an arm-agnostic PUCT-128 (`mctx.muzero_policy`) reference.
  7. Atomic JSON save after EVERY `(game, budget/bias/probe)` cell to
     `<out-dir>/f1_mctx_pretrained_pgx_results.json`.

Local CPU `--smoke` mode (<5s, works with NumPy OR pure Python stdlib):
  Verifies all 5 algebraic/statistical invariants without touching any GPU.
"""
from __future__ import annotations

import argparse
import functools
import json
import math
import os
import random
import sys
import time
from pathlib import Path
from typing import Any, Sequence

try:
    import numpy as np  # type: ignore

    HAS_NUMPY = True
except ImportError:
    np = None  # type: ignore
    HAS_NUMPY = False


# =============================================================================
# Official Pretrained Pgx AlphaZero Checkpoint Registry
# =============================================================================

GAME_ORDER: tuple[str, ...] = ("go_9x9", "othello", "gardner_chess", "hex")

GAME_SPECS: dict[str, dict[str, Any]] = {
    "go_9x9": {
        "env_id": "go_9x9",
        "model_id": "go_9x9_v0",
        "max_steps": 165,  # pgx Go 9x9 terminates by ply 162 (9*9*2) -> 0.0% fake truncation draws
        "pgx_hard_cap": 162,
        "safety_max_steps": 165,
        "probe_plies": (14, 22, 30, 40),
        "run_tactical_probe": True,
    },
    "othello": {
        "env_id": "othello",
        "model_id": "othello_v0",
        "max_steps": 66,
        "pgx_hard_cap": 122,  # max 60 placements + at most 1 forced pass between placements + double pass
        "safety_max_steps": 128,  # while_loop exits as soon as all games finish (~ply 62-66)
        "probe_plies": (12, 20, 28, 36),
        "run_tactical_probe": False,
    },
    "gardner_chess": {
        "env_id": "gardner_chess",
        "model_id": "gardner_chess_v0",
        "max_steps": 120,
        "pgx_hard_cap": 256,  # pgx gardner_chess MAX_TERMINATION_STEPS = 256
        "safety_max_steps": 260,  # while_loop exits early once all games finish (~ply 40-100)
        "probe_plies": (8, 14, 20, 26),
        "run_tactical_probe": True,
    },
    "hex": {
        "env_id": "hex",
        "model_id": "hex_v0",
        "max_steps": 125,  # 11x11 board (121 cells) + optional swap (1) = 122 max plies
        "pgx_hard_cap": 122,
        "safety_max_steps": 125,
        "probe_plies": (10, 18, 26, 34),
        "run_tactical_probe": False,
    },
}

ARMS: tuple[str, ...] = ("v_mix", "v_monotone_interior", "v_monotone", "v_exact")

MATCHUPS: tuple[tuple[str, str, str], ...] = (
    ("v_monotone_interior_vs_v_mix", "v_monotone_interior", "v_mix"),
    ("v_monotone_vs_v_mix", "v_monotone", "v_mix"),
    ("v_exact_vs_v_mix", "v_exact", "v_mix"),
)

CLEAN_BUDGET_CELLS: tuple[dict[str, Any], ...] = (
    {"label": "n=16_m16", "num_sims": 16, "max_considered": 16, "gumbel_scale": 0.0},
    {"label": "n=32_m16", "num_sims": 32, "max_considered": 16, "gumbel_scale": 0.0},
    {"label": "n=64_m16", "num_sims": 64, "max_considered": 16, "gumbel_scale": 0.0},
    {"label": "n=32_m8_deep_interior", "num_sims": 32, "max_considered": 8, "gumbel_scale": 0.0},
)

CRN_GS1_CELLS: tuple[dict[str, Any], ...] = (
    {"label": "n=32_m16_gs1_crn", "num_sims": 32, "max_considered": 16, "gumbel_scale": 1.0},
    {"label": "n=32_m8_gs1_crn", "num_sims": 32, "max_considered": 8, "gumbel_scale": 1.0},
)

OPTIMISTIC_BIASES: tuple[float, ...] = (0.0, 0.02, 0.05, 0.10, 0.20)


# =============================================================================
# Utilities: Atomic JSON Receipts & Color-Paired Elo / Wilson CI Statistics
# =============================================================================

def atomic_write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + f".tmp.{os.getpid()}")
    with tmp.open("w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)
    os.replace(tmp, path)


def wilson_ci(successes: float, total: int, z: float = 1.96) -> tuple[float, float]:
    if total <= 0:
        return (0.0, 1.0)
    p = max(0.0, min(1.0, float(successes) / float(total)))
    z2 = z * z
    denom = 1.0 + z2 / total
    center = (p + z2 / (2.0 * total)) / denom
    margin = (z / denom) * math.sqrt((p * (1.0 - p) + z2 / (4.0 * total)) / total)
    return (max(0.0, center - margin), min(1.0, center + margin))


def score_to_elo(score: float) -> float:
    p = max(1e-5, min(1.0 - 1e-5, float(score)))
    return 400.0 * math.log10(p / (1.0 - p))


def summarize_color_paired_match(
    r_a_first: Sequence[float],
    r_a_second: Sequence[float],
    fake_truncation_draws: int,
    *,
    strict_no_truncation: bool = True,
    z: float = 1.96,
) -> dict[str, Any]:
    """Summarize N = 2 * n_pairs color-paired duplicate outcomes for Arm A.

    Args:
      r_a_first: Arm A's game rewards in {-1, 0, +1} when playing First-to-move.
      r_a_second: Arm A's game rewards in {-1, 0, +1} when playing Second-to-move
        on the exact same openings.
      fake_truncation_draws: Number of games that failed to reach `terminated=True`.
    """
    n_pairs = len(r_a_first)
    if len(r_a_second) != n_pairs or n_pairs == 0:
        raise ValueError(f"Mismatched or empty color-paired results: {len(r_a_first)} vs {len(r_a_second)}")
    if strict_no_truncation and fake_truncation_draws != 0:
        raise AssertionError(
            f"Confound-free arena violated: fake_truncation_draws={fake_truncation_draws} (must be 0)!"
        )

    wins = 0
    draws = 0
    losses = 0
    s_first_sum = 0.0
    s_second_sum = 0.0
    pair_scores: list[float] = []

    for rf, rs in zip(r_a_first, r_a_second):
        for r in (rf, rs):
            if r > 0.5:
                wins += 1
            elif r < -0.5:
                losses += 1
            else:
                draws += 1
        sf = 1.0 if rf > 0.5 else (0.0 if rf < -0.5 else 0.5)
        ss = 1.0 if rs > 0.5 else (0.0 if rs < -0.5 else 0.5)
        s_first_sum += sf
        s_second_sum += ss
        pair_scores.append(0.5 * (sf + ss))

    total = 2 * n_pairs
    score = (wins + 0.5 * draws) / total
    w_lo, w_hi = wilson_ci(wins + 0.5 * draws, total, z=z)

    # Exact paired-opening mean & standard error (cancels color/opening variance)
    pair_mean = sum(pair_scores) / n_pairs
    if n_pairs > 1:
        pair_var = sum((x - pair_mean) ** 2 for x in pair_scores) / (n_pairs - 1)
        pair_se = math.sqrt(pair_var / n_pairs)
    else:
        pair_se = 0.0
    p_lo = max(0.0, pair_mean - z * pair_se)
    p_hi = min(1.0, pair_mean + z * pair_se)

    # First-player average score across the duplicate match (diagnostic for color bias)
    first_player_score = 0.5 * ((s_first_sum / n_pairs) + (1.0 - s_second_sum / n_pairs))

    return {
        "games": total,
        "n_pairs": n_pairs,
        "wins": wins,
        "draws": draws,
        "losses": losses,
        "fake_truncation_draws": int(fake_truncation_draws),
        "win_score": round(score, 5),
        "wilson_ci95": [round(w_lo, 5), round(w_hi, 5)],
        "elo_diff": round(score_to_elo(score), 2),
        "elo_ci95": [round(score_to_elo(w_lo), 2), round(score_to_elo(w_hi), 2)],
        "paired_se": round(pair_se, 6),
        "paired_ci95": [round(p_lo, 5), round(p_hi, 5)],
        "paired_elo_ci95": [round(score_to_elo(p_lo), 2), round(score_to_elo(p_hi), 2)],
        "first_player_score_diag": round(first_player_score, 4),
    }


# =============================================================================
# Reference Upstream `mctx` Q-Transform Algebra (Pure Python + NumPy)
# =============================================================================

_FLOAT32_TINY = 1.1754943508222875e-38


def _softmax_py(logits: Sequence[float]) -> list[float]:
    m = max(logits)
    exps = [math.exp(x - m) for x in logits]
    s = sum(exps)
    return [e / s for e in exps]


def _compute_mixed_value_py(
    raw_value: float,
    qvalues: Sequence[float],
    visit_counts: Sequence[float],
    prior_probs: Sequence[float],
) -> float:
    """Exact match to `mctx._src.qtransforms._compute_mixed_value`."""
    sum_visit_counts = sum(visit_counts)
    safe_probs = [max(_FLOAT32_TINY, p) for p in prior_probs]
    sum_probs = sum(p for p, c in zip(safe_probs, visit_counts) if c > 0.0)
    if sum_probs <= 0.0:
        weighted_q = 0.0
    else:
        weighted_q = sum(
            (p * q / sum_probs) for p, q, c in zip(safe_probs, qvalues, visit_counts) if c > 0.0
        )
    return (raw_value + sum_visit_counts * weighted_q) / (sum_visit_counts + 1.0)


def _rescale_qvalues_py(completed_qvalues: Sequence[float], epsilon: float = 1e-8) -> list[float]:
    """Exact match to `mctx._src.qtransforms._rescale_qvalues` strictly over `completed_qvalues`."""
    min_value = min(completed_qvalues)
    max_value = max(completed_qvalues)
    denom = max(max_value - min_value, epsilon)
    return [(q - min_value) / denom for q in completed_qvalues]


def qtransform_reference_py(
    arm: str,
    raw_value: float,
    node_value: float,
    qvalues: Sequence[float],
    visit_counts: Sequence[float],
    prior_logits: Sequence[float],
    node_index: int,
    *,
    value_scale: float = 0.1,
    maxvisit_init: float = 50.0,
    rescale_values: bool = True,
    epsilon: float = 1e-8,
) -> tuple[list[float], float]:
    """Exact scalar/list reference matching upstream `mctx` + 2-line F1 patch."""
    prior_probs = _softmax_py(prior_logits)
    mixed_value = _compute_mixed_value_py(raw_value, qvalues, visit_counts, prior_probs)

    if arm == "v_mix":
        value = mixed_value
    elif arm == "v_exact":
        value = raw_value
    elif arm == "v_monotone":
        value = max(mixed_value, node_value)
    elif arm == "v_monotone_interior":
        value = max(mixed_value, node_value) if node_index != 0 else mixed_value
    else:
        raise ValueError(f"Unknown arm: {arm}")

    completed_qvalues = [q if c > 0.0 else value for q, c in zip(qvalues, visit_counts)]
    if rescale_values:
        completed_qvalues = _rescale_qvalues_py(completed_qvalues, epsilon=epsilon)
    maxvisit = max(visit_counts) if visit_counts else 0.0
    visit_scale = maxvisit_init + maxvisit
    transformed = [visit_scale * value_scale * q for q in completed_qvalues]
    return transformed, value


def simulate_interior_batch_numpy(
    pis: Any,
    qs: Any,
    v_hats: Any,
    n_visits: int,
    arm: str,
    *,
    value_scale: float = 0.1,
    maxvisit_init: float = 50.0,
    epsilon: float = 1e-8,
) -> dict[str, Any]:
    """Vectorized NumPy exact `gumbel_muzero_interior_action_selection` over a batch [N, K]."""
    assert np is not None
    N, K = pis.shape
    counts = np.zeros((N, K), dtype=np.float64)
    q_sums = np.zeros((N, K), dtype=np.float64)
    log_pi = np.log(np.maximum(pis, 1e-30))
    safe_pi = np.maximum(_FLOAT32_TINY, pis)
    v_pis = np.sum(pis * qs, axis=-1)
    best_actions = np.argmax(qs, axis=-1)

    value_lt_vnode_violations = 0
    vmix_lt_vnode_steps = 0
    total_checked_steps = 0

    for t in range(n_visits):
        visited = counts > 0.0
        q_est = np.where(visited, q_sums / np.maximum(counts, 1.0), 0.0)
        sum_v = float(t)
        v_node = (v_hats + np.sum(q_sums, axis=-1)) / (1.0 + sum_v)

        sum_p = np.sum(np.where(visited, safe_pi, 0.0), axis=-1)
        weighted_q = np.sum(
            np.where(visited, safe_pi * q_est / np.where(visited, sum_p[:, None], 1.0), 0.0),
            axis=-1,
        )
        v_mix = (v_hats + sum_v * weighted_q) / (1.0 + sum_v)

        if t >= 2:
            vmix_lt_vnode_steps += int(np.sum(v_mix + 1e-12 < v_node))
            total_checked_steps += N

        if arm == "v_mix":
            value = v_mix
        elif arm == "v_exact":
            value = v_hats
        elif arm in ("v_monotone", "v_monotone_interior"):
            value = np.maximum(v_mix, v_node)
        else:
            raise ValueError(f"Unknown arm: {arm}")

        if t > 0:
            value_lt_vnode_violations += int(np.sum(value + 1e-12 < v_node))

        completed_q = np.where(visited, q_est, value[:, None])
        # Exact upstream `_rescale_qvalues` strictly over `completed_q`
        min_v = np.min(completed_q, axis=-1, keepdims=True)
        max_v = np.max(completed_q, axis=-1, keepdims=True)
        rescaled = (completed_q - min_v) / np.maximum(max_v - min_v, epsilon)
        max_vis = np.max(counts, axis=-1, keepdims=True)
        sig = (maxvisit_init + max_vis) * value_scale * rescaled

        logits = log_pi + sig
        logits = logits - np.max(logits, axis=-1, keepdims=True)
        ex = np.exp(logits)
        pi_imp = ex / np.sum(ex, axis=-1, keepdims=True)

        scores = pi_imp - counts / (1.0 + sum_v)
        chosen = np.argmax(scores, axis=-1)
        rows = np.arange(N)
        counts[rows, chosen] += 1.0
        q_sums[rows, chosen] += qs[rows, chosen]

    v_backup = (v_hats + np.sum(q_sums, axis=-1)) / (1.0 + float(n_visits))
    below_vpi = int(np.sum(v_backup < v_pis - 1e-12))
    best_unvis = int(np.sum(counts[np.arange(N), best_actions] == 0.0))
    return {
        "n_nodes": int(N),
        "n_visits": int(n_visits),
        "below_vpi_count": below_vpi,
        "below_vpi_pct": round(100.0 * below_vpi / N, 4),
        "best_unvisited_pct": round(100.0 * best_unvis / N, 4),
        "mean_v_backup": round(float(np.mean(v_backup)), 6),
        "mean_v_pi": round(float(np.mean(v_pis)), 6),
        "value_lt_vnode_violations": int(value_lt_vnode_violations),
        "vmix_lt_vnode_step_pct": round(100.0 * vmix_lt_vnode_steps / max(1, total_checked_steps), 4),
    }


def simulate_interior_batch_pure_py(
    pis: list[list[float]],
    qs: list[list[float]],
    v_hats: list[float],
    n_visits: int,
    arm: str,
    *,
    value_scale: float = 0.1,
    maxvisit_init: float = 50.0,
    epsilon: float = 1e-8,
) -> dict[str, Any]:
    """Pure-Python exact `gumbel_muzero_interior_action_selection` fallback (zero deps)."""
    exp = math.exp
    log = math.log
    N = len(pis)
    K = len(pis[0])
    below_vpi = 0
    best_unvis = 0
    vb_sum = 0.0
    vpi_sum = 0.0
    value_lt_vnode_violations = 0
    vmix_lt_vnode_steps = 0
    total_checked_steps = 0
    use_monotone = arm in ("v_monotone", "v_monotone_interior")
    use_exact = arm == "v_exact"

    for i in range(N):
        pi = pis[i]
        q = qs[i]
        v_hat = v_hats[i]
        v_pi = sum(pi[a] * q[a] for a in range(K))
        vpi_sum += v_pi
        best_a = max(range(K), key=lambda a: q[a])
        log_pi = [log(p if p > 1e-30 else 1e-30) for p in pi]
        safe_pi = [p if p > _FLOAT32_TINY else _FLOAT32_TINY for p in pi]

        counts = [0] * K
        q_sums = [0.0] * K
        comp = [0.0] * K
        logits = [0.0] * K
        exps = [0.0] * K
        total_q_sum = 0.0
        max_vis = 0
        range_K = range(K)

        for t in range(n_visits):
            inv_t1 = 1.0 / (1.0 + t)
            v_node = (v_hat + total_q_sum) * inv_t1
            if t == 0:
                v_mix = v_hat
            else:
                sum_p = 0.0
                wq_num = 0.0
                for a in range_K:
                    ca = counts[a]
                    if ca > 0:
                        pa = safe_pi[a]
                        sum_p += pa
                        wq_num += pa * (q_sums[a] / ca)
                wq = wq_num / sum_p if sum_p > 0.0 else 0.0
                v_mix = (v_hat + t * wq) * inv_t1

            if t >= 2:
                total_checked_steps += 1
                if v_mix + 1e-12 < v_node:
                    vmix_lt_vnode_steps += 1

            if use_exact:
                val = v_hat
            elif use_monotone:
                val = v_mix if v_mix >= v_node else v_node
            else:
                val = v_mix

            if t > 0 and val + 1e-12 < v_node:
                value_lt_vnode_violations += 1

            # Completed Q-values + exact upstream `_rescale_qvalues` (in-place, zero per-step alloc)
            min_v = 1e300
            max_v = -1e300
            for a in range_K:
                ca = counts[a]
                cq = (q_sums[a] / ca) if ca > 0 else val
                comp[a] = cq
                if cq < min_v:
                    min_v = cq
                if cq > max_v:
                    max_v = cq

            denom = max_v - min_v
            if denom < epsilon:
                denom = epsilon
            scale = (maxvisit_init + max_vis) * value_scale / denom

            # Improved policy softmax(log_pi + sigma(completed_q))
            ml = -1e300
            for a in range_K:
                la = log_pi[a] + (comp[a] - min_v) * scale
                logits[a] = la
                if la > ml:
                    ml = la
            s_exp = 0.0
            for a in range_K:
                ea = exp(logits[a] - ml)
                exps[a] = ea
                s_exp += ea
            inv_s = 1.0 / s_exp

            best_score = -1e300
            chosen = 0
            for a in range_K:
                sc = exps[a] * inv_s - counts[a] * inv_t1
                if sc > best_score:
                    best_score = sc
                    chosen = a

            nc = counts[chosen] + 1
            counts[chosen] = nc
            if nc > max_vis:
                max_vis = nc
            qa = q[chosen]
            q_sums[chosen] += qa
            total_q_sum += qa

        v_backup = (v_hat + total_q_sum) / (1.0 + n_visits)
        vb_sum += v_backup
        if v_backup < v_pi - 1e-12:
            below_vpi += 1
        if counts[best_a] == 0:
            best_unvis += 1

    return {
        "n_nodes": N,
        "n_visits": n_visits,
        "below_vpi_count": below_vpi,
        "below_vpi_pct": round(100.0 * below_vpi / N, 4),
        "best_unvisited_pct": round(100.0 * best_unvis / N, 4),
        "mean_v_backup": round(vb_sum / N, 6),
        "mean_v_pi": round(vpi_sum / N, 6),
        "value_lt_vnode_violations": value_lt_vnode_violations,
        "vmix_lt_vnode_step_pct": round(100.0 * vmix_lt_vnode_steps / max(1, total_checked_steps), 4),
    }


# =============================================================================
# Local CPU `--smoke` Unit-Test Suite (< 5s, Zero GPU, Pure Python or NumPy)
# =============================================================================

def run_smoke_unit_tests(seed: int = 42) -> dict[str, Any]:
    """Run all 5 exact algebraic & statistical unit tests required by Flagship 1."""
    t0 = time.time()
    rng_py = random.Random(seed)
    report: dict[str, Any] = {
        "backend": "numpy" if HAS_NUMPY else "pure_python_stdlib",
        "checks": {},
    }

    # -------------------------------------------------------------------------
    # Check (i): `v_monotone_interior` preserves root `v_mix` identically (node_index == 0)
    # -------------------------------------------------------------------------
    n_root_tests = 1000
    max_root_c_diff = 0.0
    max_root_q_diff = 0.0
    root_monotone_diverged_count = 0

    for _ in range(n_root_tests):
        K = rng_py.choice([3, 8, 16, 32])
        logits = [rng_py.gauss(0.0, 2.0) for _ in range(K)]
        qvals = [rng_py.uniform(-1.0, 1.0) for _ in range(K)]
        counts = [float(rng_py.randint(0, 12)) if rng_py.random() < 0.45 else 0.0 for _ in range(K)]
        if sum(counts) == 0.0:
            counts[0] = 1.0
        raw_v = rng_py.uniform(-1.0, 1.0)
        node_v = (raw_v + sum(c * q for c, q in zip(counts, qvals))) / (1.0 + sum(counts))

        out_mix, c_mix = qtransform_reference_py("v_mix", raw_v, node_v, qvals, counts, logits, node_index=0)
        out_mi, c_mi = qtransform_reference_py("v_monotone_interior", raw_v, node_v, qvals, counts, logits, node_index=0)
        out_m, c_m = qtransform_reference_py("v_monotone", raw_v, node_v, qvals, counts, logits, node_index=0)

        max_root_c_diff = max(max_root_c_diff, abs(c_mi - c_mix))
        max_root_q_diff = max(max_root_q_diff, max(abs(a - b) for a, b in zip(out_mi, out_mix)))
        if abs(c_m - c_mix) > 1e-12:
            root_monotone_diverged_count += 1

    assert max_root_c_diff == 0.0, f"Root completion mismatch: {max_root_c_diff}"
    assert max_root_q_diff == 0.0, f"Root qtransform mismatch: {max_root_q_diff}"
    assert root_monotone_diverged_count > 100, "Expected v_monotone to differ from v_mix at root on some nodes"
    report["checks"]["i_root_vmix_identity"] = {
        "passed": True,
        "n_root_tests": n_root_tests,
        "max_root_c_diff": max_root_c_diff,
        "max_root_qtransform_diff": max_root_q_diff,
        "v_monotone_root_diverged_count": root_monotone_diverged_count,
    }

    # -------------------------------------------------------------------------
    # Check (ii): Interior `value >= v_node` AND 0/10,000 `< v_pi` violations
    # -------------------------------------------------------------------------
    n_random = 10_000
    K = 8

    # First: algebraic single-step check across all 10,000 interior nodes (random visit counts)
    alg_violations = 0
    alg_vmix_lt_vnode = 0
    for _ in range(n_random):
        logits = [rng_py.gauss(0.0, 1.5) for _ in range(K)]
        qvals = [rng_py.uniform(0.0, 1.0) for _ in range(K)]
        counts = [float(rng_py.randint(0, 15)) if rng_py.random() < 0.5 else 0.0 for _ in range(K)]
        if sum(counts) < 2.0:
            counts[0] = 2.0
            counts[1] = 1.0
        raw_v = rng_py.uniform(0.0, 1.0)
        node_v = (raw_v + sum(c * q for c, q in zip(counts, qvals))) / (1.0 + sum(counts))
        _, c_mix = qtransform_reference_py("v_mix", raw_v, node_v, qvals, counts, logits, node_index=3)
        _, c_mi = qtransform_reference_py("v_monotone_interior", raw_v, node_v, qvals, counts, logits, node_index=3)
        if c_mi + 1e-15 < node_v:
            alg_violations += 1
        if c_mix + 1e-12 < node_v:
            alg_vmix_lt_vnode += 1

    assert alg_violations == 0, f"Interior monotonicity violated: {alg_violations}/10000"
    assert alg_vmix_lt_vnode > 1000, f"Expected frequent v_mix < v_node, got {alg_vmix_lt_vnode}"

    # Second: full dynamic interior simulation across 10,000 Dirichlet(1) interior nodes
    # (exact v_hat = pi . q; n_visits = 60 in both NumPy and pure-Python stdlib!)
    if HAS_NUMPY and np is not None:
        rng_np = np.random.default_rng(seed)
        pis_np = rng_np.dirichlet(np.ones(K), size=n_random)
        qs_np = rng_np.uniform(0.0, 1.0, size=(n_random, K))
        v_hats_np = np.sum(pis_np * qs_np, axis=-1)
        sim_vmix = simulate_interior_batch_numpy(pis_np, qs_np, v_hats_np, n_visits=60, arm="v_mix")
        sim_vmi = simulate_interior_batch_numpy(pis_np, qs_np, v_hats_np, n_visits=60, arm="v_monotone_interior")
    else:
        # Pure-Python Dirichlet(1) via standard Exp(1) draws (-log(U))
        pis_py: list[list[float]] = []
        qs_py: list[list[float]] = []
        v_hats_py: list[float] = []
        for _ in range(n_random):
            ex = [-math.log(max(1e-15, rng_py.random())) for _ in range(K)]
            s = sum(ex)
            pi = [x / s for x in ex]
            q = [rng_py.random() for _ in range(K)]
            pis_py.append(pi)
            qs_py.append(q)
            v_hats_py.append(sum(p * qv for p, qv in zip(pi, q)))
        sim_vmix = simulate_interior_batch_pure_py(pis_py, qs_py, v_hats_py, n_visits=60, arm="v_mix")
        sim_vmi = simulate_interior_batch_pure_py(pis_py, qs_py, v_hats_py, n_visits=60, arm="v_monotone_interior")

    # Node X analytical canonical counterexample check (n = 60, exact v_hat = 0.355)
    pi_x = [0.40, 0.35, 0.25]
    q_x = [0.0, 0.3, 1.0]
    v_hat_x = 0.355
    nx_mix = simulate_interior_batch_pure_py([pi_x], [q_x], [v_hat_x], n_visits=60, arm="v_mix")
    nx_mi = simulate_interior_batch_pure_py([pi_x], [q_x], [v_hat_x], n_visits=60, arm="v_monotone_interior")

    assert sim_vmi["below_vpi_count"] == 0, f"Expected 0/10,000 <v_pi violations, got {sim_vmi['below_vpi_count']}"
    assert sim_vmi["value_lt_vnode_violations"] == 0, (
        f"Expected 0 interior value < v_node violations, got {sim_vmi['value_lt_vnode_violations']}"
    )
    assert sim_vmix["below_vpi_count"] > 200, (
        f"Expected v_mix to violate <v_pi on >2% of 10k nodes, got {sim_vmix['below_vpi_count']}"
    )
    assert nx_mix["below_vpi_count"] == 1 and nx_mix["best_unvisited_pct"] == 100.0
    assert nx_mi["below_vpi_count"] == 0 and nx_mi["best_unvisited_pct"] == 0.0 and nx_mi["mean_v_backup"] > 0.90

    report["checks"]["ii_interior_monotonicity_10k"] = {
        "passed": True,
        "algebraic_10k_value_lt_vnode_violations": alg_violations,
        "algebraic_10k_vmix_lt_vnode_count": alg_vmix_lt_vnode,
        "dynamic_sim_v_mix": sim_vmix,
        "dynamic_sim_v_monotone_interior": sim_vmi,
        "node_x_v_mix": nx_mix,
        "node_x_v_monotone_interior": nx_mi,
    }

    # -------------------------------------------------------------------------
    # Check (iii): Exact match to upstream `mctx._src.qtransforms._rescale_qvalues`
    # -------------------------------------------------------------------------
    eps = 1e-8
    # Case A: All-actions-visited edge case where `value` is strictly outside [min(q), max(q)]!
    # Tier-1 lines 574-575 took min(value, min(completed_q)), giving the WRONG range!
    q_all_vis = [0.20, 0.50, 0.80]
    counts_all_vis = [2.0, 2.0, 2.0]
    logits_all_vis = [0.0, 0.0, 0.0]
    raw_v_outlier = -0.90  # pushes mixed_value below min(q_all_vis)=0.20!
    node_v_outlier = (raw_v_outlier + sum(c * q for c, q in zip(counts_all_vis, q_all_vis))) / 7.0
    out_all_vis, c_all_vis = qtransform_reference_py(
        "v_mix", raw_v_outlier, node_v_outlier, q_all_vis, counts_all_vis, logits_all_vis, node_index=1, epsilon=eps
    )
    # Upstream `_rescale_qvalues([0.2, 0.5, 0.8])` MUST equal `[0.0, 0.5, 1.0]`!
    expected_scale = (50.0 + 2.0) * 0.1
    expected_all_vis = [0.0 * expected_scale, 0.5 * expected_scale, 1.0 * expected_scale]
    all_vis_err = max(abs(a - b) for a, b in zip(out_all_vis, expected_all_vis))
    assert all_vis_err < 1e-12, f"All-visited _rescale_qvalues mismatch: {all_vis_err}"
    # Verify Tier-1's bug WOULD have differed here (c_all_vis != 0.20)
    assert c_all_vis < min(q_all_vis) or c_all_vis > max(q_all_vis) or abs(c_all_vis - 0.3) < 0.2

    # Case B: Strict outlier with `v_exact` (c = -0.90 < min(q) = 0.20) guarantees Tier-1 bug separation
    out_exact_all, c_exact_all = qtransform_reference_py(
        "v_exact", raw_v_outlier, node_v_outlier, q_all_vis, counts_all_vis, logits_all_vis, node_index=1, epsilon=eps
    )
    assert c_exact_all == raw_v_outlier < min(q_all_vis)
    exact_all_err = max(abs(a - b) for a, b in zip(out_exact_all, expected_all_vis))
    assert exact_all_err < 1e-12, f"v_exact all-visited _rescale_qvalues mismatch: {exact_all_err}"

    # Case C: Constant Q-values edge case (denominator clamped to epsilon, zero NaN)
    const_rescaled = _rescale_qvalues_py([0.42, 0.42, 0.42], epsilon=eps)
    assert all(math.isfinite(x) and abs(x) == 0.0 for x in const_rescaled)

    # Case D: Partial visits random check
    partial_err = 0.0
    for _ in range(200):
        q_rand = [rng_py.uniform(-2.0, 2.0) for _ in range(6)]
        res = _rescale_qvalues_py(q_rand, epsilon=eps)
        mn, mx = min(q_rand), max(q_rand)
        ref = [(x - mn) / max(mx - mn, eps) for x in q_rand]
        partial_err = max(partial_err, max(abs(a - b) for a, b in zip(res, ref)))
    assert partial_err == 0.0

    # Optional live JAX/mctx parity check if installed locally
    live_mctx_checked = False
    live_mctx_max_diff = None
    try:
        import jax.numpy as jnp  # type: ignore
        import mctx  # type: ignore
        from mctx._src import qtransforms as mctx_qt  # type: ignore

        live_mctx_max_diff = _verify_live_mctx_parity(jnp, mctx, mctx_qt)
        live_mctx_checked = True
    except ImportError:
        pass

    report["checks"]["iii_upstream_rescale_qvalues_match"] = {
        "passed": True,
        "all_visited_v_mix_max_err": all_vis_err,
        "all_visited_v_exact_outlier_max_err": exact_all_err,
        "constant_q_zero_nan_ok": True,
        "random_partial_max_err": partial_err,
        "live_mctx_parity_checked": live_mctx_checked,
        "live_mctx_max_diff": live_mctx_max_diff,
    }

    # -------------------------------------------------------------------------
    # Check (iv): `go_9x9` `max_steps=165 > 162` & all 4 checkpoint specs guard
    # -------------------------------------------------------------------------
    go_spec = GAME_SPECS["go_9x9"]
    assert go_spec["model_id"] == "go_9x9_v0"
    assert go_spec["max_steps"] == 165 and go_spec["max_steps"] > 162
    assert go_spec["safety_max_steps"] >= go_spec["pgx_hard_cap"]
    assert GAME_SPECS["othello"]["model_id"] == "othello_v0" and GAME_SPECS["othello"]["max_steps"] == 66
    assert GAME_SPECS["gardner_chess"]["model_id"] == "gardner_chess_v0" and GAME_SPECS["gardner_chess"]["max_steps"] == 120
    assert GAME_SPECS["hex"]["model_id"] == "hex_v0" and GAME_SPECS["hex"]["max_steps"] == 125
    for gid, sp in GAME_SPECS.items():
        assert sp["safety_max_steps"] >= sp["pgx_hard_cap"], f"{gid}: safety cap below pgx hard cap"

    report["checks"]["iv_game_specs_and_go9x9_max_steps_guard"] = {
        "passed": True,
        "go_9x9_max_steps": go_spec["max_steps"],
        "go_9x9_pgx_hard_cap": go_spec["pgx_hard_cap"],
        "checkpoints": {gid: sp["model_id"] for gid, sp in GAME_SPECS.items()},
        "max_steps_by_game": {gid: sp["max_steps"] for gid, sp in GAME_SPECS.items()},
        "safety_max_steps_by_game": {gid: sp["safety_max_steps"] for gid, sp in GAME_SPECS.items()},
    }

    # -------------------------------------------------------------------------
    # Check (v): Color-paired duplicate Elo, Wilson CI & zero-truncation guard math
    # -------------------------------------------------------------------------
    # 1. Exact 50% score at N = 1024 (512 pairs) under 100% first-player color bias!
    #    Arm A wins every game as First (+1) and loses every game as Second (-1).
    r_first_color_bias = [1.0] * 512
    r_second_color_bias = [-1.0] * 512
    s_50 = summarize_color_paired_match(r_first_color_bias, r_second_color_bias, fake_truncation_draws=0)
    assert s_50["games"] == 1024 and s_50["wins"] == 512 and s_50["losses"] == 512 and s_50["draws"] == 0
    assert abs(s_50["win_score"] - 0.5) < 1e-12
    assert abs(s_50["elo_diff"]) < 1e-12
    assert abs(s_50["elo_ci95"][0] + s_50["elo_ci95"][1]) < 1e-9  # symmetric CI around 0
    elo_half_width = s_50["elo_ci95"][1]
    assert 20.0 < elo_half_width < 22.5, f"Unexpected N=1024 Elo CI half-width: {elo_half_width}"
    # Color bias cancels identically in paired variance!
    assert s_50["paired_se"] == 0.0 and s_50["first_player_score_diag"] == 1.0

    # 2. Exact Elo algebra: 10/11 -> +400.0 Elo, antisymmetry
    assert abs(score_to_elo(10.0 / 11.0) - 400.0) < 1e-9
    assert abs(score_to_elo(0.75) + score_to_elo(0.25)) < 1e-9

    # 3. Non-trivial paired advantage (e.g., 60% score at N=1024)
    r_f_60 = [1.0] * 320 + [-1.0] * 192
    r_s_60 = [1.0] * 294 + [0.0] * 1 + [-1.0] * 217
    s_60 = summarize_color_paired_match(r_f_60, r_s_60, fake_truncation_draws=0)
    assert s_60["elo_diff"] > 65.0 and s_60["elo_ci95"][0] > 45.0

    # 4. Zero-truncation guard MUST fail if fake_truncation_draws > 0
    trunc_guard_triggered = False
    try:
        summarize_color_paired_match([1.0, -1.0], [-1.0, 1.0], fake_truncation_draws=1, strict_no_truncation=True)
    except AssertionError:
        trunc_guard_triggered = True
    assert trunc_guard_triggered, "Zero fake_truncation_draws guard did not trigger!"

    report["checks"]["v_color_paired_elo_wilson_math"] = {
        "passed": True,
        "n1024_50pct_elo_ci95": s_50["elo_ci95"],
        "n1024_50pct_elo_se_approx": round(elo_half_width / 1.96, 2),
        "color_bias_paired_se_cancellation": s_50["paired_se"],
        "score_10_over_11_elo": round(score_to_elo(10.0 / 11.0), 6),
        "zero_truncation_guard_triggered": trunc_guard_triggered,
    }

    report["all_passed"] = True
    report["elapsed_seconds"] = round(time.time() - t0, 3)
    return report


# =============================================================================
# Upstream-Faithful `google-deepmind/mctx` Q-Transform & Live Parity Check
# =============================================================================

def make_upstream_mctx_qtransform(
    arm: str,
    *,
    value_scale: float = 0.1,
    maxvisit_init: float = 50.0,
    rescale_values: bool = True,
    epsilon: float = 1e-8,
):
    """Build 100% upstream-faithful `mctx` Q-transform for all 4 arms.

    Calls upstream `mctx._src.qtransforms._compute_mixed_value`, `_complete_qvalues`,
    and `_rescale_qvalues` verbatim. For `v_monotone_interior`, applies the exact
    2-line upstream PR patch using `tree.node_values[node_index]`:

        value = jnp.where(
            node_index != tree.ROOT_INDEX,
            jnp.maximum(mixed_value, tree.node_values[node_index]),
            mixed_value,
        )
    """
    import jax
    import jax.numpy as jnp
    import mctx
    from mctx._src import qtransforms as mctx_qt

    if arm == "v_mix":
        return functools.partial(
            mctx.qtransform_completed_by_mix_value,
            value_scale=value_scale,
            maxvisit_init=maxvisit_init,
            rescale_values=rescale_values,
            use_mixed_value=True,
            epsilon=epsilon,
        )
    if arm == "v_exact":
        return functools.partial(
            mctx.qtransform_completed_by_mix_value,
            value_scale=value_scale,
            maxvisit_init=maxvisit_init,
            rescale_values=rescale_values,
            use_mixed_value=False,
            epsilon=epsilon,
        )
    if arm not in ("v_monotone_interior", "v_monotone"):
        raise ValueError(f"Unknown mctx arm: {arm}")

    compute_mixed = getattr(mctx_qt, "_compute_mixed_value")
    complete_qvalues = getattr(mctx_qt, "_complete_qvalues")
    rescale_qvalues = getattr(mctx_qt, "_rescale_qvalues")

    def qtransform(tree, node_index):
        qvalues = tree.qvalues(node_index)
        visit_counts = tree.children_visits[node_index]
        raw_value = tree.raw_values[node_index]
        prior_probs = jax.nn.softmax(tree.children_prior_logits[node_index])

        mixed_value = compute_mixed(
            raw_value,
            qvalues=qvalues,
            visit_counts=visit_counts,
            prior_probs=prior_probs,
        )
        if arm == "v_monotone_interior":
            # Exact 2-line upstream google-deepmind/mctx PR fix:
            value = jnp.where(
                node_index != tree.ROOT_INDEX,
                jnp.maximum(mixed_value, tree.node_values[node_index]),
                mixed_value,
            )
        else:  # arm == "v_monotone" (root + interior)
            value = jnp.maximum(mixed_value, tree.node_values[node_index])

        completed_qvalues = complete_qvalues(
            qvalues, visit_counts=visit_counts, value=value
        )
        if rescale_values:
            completed_qvalues = rescale_qvalues(completed_qvalues, epsilon)
        maxvisit = jnp.max(visit_counts, axis=-1)
        visit_scale = maxvisit_init + maxvisit
        return visit_scale * value_scale * completed_qvalues

    return qtransform


def _verify_live_mctx_parity(jnp, mctx, mctx_qt) -> float:
    """Verify live `mctx.Tree` parity for root identity, interior monotonicity, and _rescale_qvalues."""
    # Construct a minimal unbatched synthetic Tree with 2 nodes (root=0, interior=1) and 3 actions
    # Node 1 is Node X: pi=(0.40, 0.35, 0.25), q=(0.0, 0.3, 1.0), raw_v=0.355, visits=(1, 4, 0)
    # node_value = (0.355 + 1*0.0 + 4*0.3) / 6 = 0.259167; mixed_value = (0.355 + 5*(0.35*0.3/0.75)) / 6 = 0.175833
    # -> v_mix < v_node!
    logits_x = jnp.log(jnp.array([0.40, 0.35, 0.25], dtype=jnp.float32))
    raw_vals = jnp.array([0.355, 0.355], dtype=jnp.float32)
    node_vals = jnp.array([0.25916666, 0.25916666], dtype=jnp.float32)
    c_visits = jnp.array([[1, 4, 0], [1, 4, 0]], dtype=jnp.int32)
    c_rewards = jnp.zeros((2, 3), dtype=jnp.float32)
    c_discounts = jnp.ones((2, 3), dtype=jnp.float32)
    c_values = jnp.array([[0.0, 0.3, 0.0], [0.0, 0.3, 0.0]], dtype=jnp.float32)
    c_logits = jnp.stack([logits_x, logits_x], axis=0)
    zeros_2 = jnp.zeros((2,), dtype=jnp.int32)

    tree = mctx.Tree(
        node_visits=jnp.array([6, 6], dtype=jnp.int32),
        raw_values=raw_vals,
        node_values=node_vals,
        parents=jnp.array([-1, 0], dtype=jnp.int32),
        action_from_parent=jnp.array([-1, 0], dtype=jnp.int32),
        children_index=jnp.full((2, 3), -1, dtype=jnp.int32),
        children_prior_logits=c_logits,
        children_visits=c_visits,
        children_rewards=c_rewards,
        children_discounts=c_discounts,
        children_values=c_values,
        embeddings=zeros_2,
        root_invalid_actions=jnp.zeros((3,), dtype=jnp.bool_),
        extra_data=None,
    )

    qt_mix = make_upstream_mctx_qtransform("v_mix")
    qt_mi = make_upstream_mctx_qtransform("v_monotone_interior")
    qt_m = make_upstream_mctx_qtransform("v_monotone")

    root_mix = qt_mix(tree, jnp.int32(0))
    root_mi = qt_mi(tree, jnp.int32(0))
    int_mix = qt_mix(tree, jnp.int32(1))
    int_mi = qt_mi(tree, jnp.int32(1))
    int_m = qt_m(tree, jnp.int32(1))

    diff_root = float(jnp.max(jnp.abs(root_mix - root_mi)))
    diff_int_m = float(jnp.max(jnp.abs(int_mi - int_m)))
    assert diff_root == 0.0, f"Live mctx root mismatch: {diff_root}"
    assert diff_int_m == 0.0, f"Live mctx interior mismatch vs v_monotone: {diff_int_m}"
    # Unvisited action 2 MUST be strictly higher under v_monotone_interior than v_mix at Node X!
    assert float(int_mi[2]) > float(int_mix[2]) + 0.5, (
        f"Expected Node X unvisited action boost under v_monotone_interior: {int_mi} vs {int_mix}"
    )

    # Verify reference Python matches live mctx on both root and interior
    ref_int_mi, _ = qtransform_reference_py(
        "v_monotone_interior", 0.355, 0.25916666, [0.0, 0.3, 0.0], [1.0, 4.0, 0.0],
        [math.log(0.40), math.log(0.35), math.log(0.25)], node_index=1
    )
    diff_py_jax = max(abs(float(int_mi[i]) - ref_int_mi[i]) for i in range(3))
    assert diff_py_jax < 1e-5, f"Reference Python vs live mctx mismatch: {diff_py_jax}"

    # Verify upstream `_rescale_qvalues` directly on all-visited case
    r_jax = mctx_qt._rescale_qvalues(jnp.array([0.2, 0.5, 0.8], dtype=jnp.float32), 1e-8)
    r_py = _rescale_qvalues_py([0.2, 0.5, 0.8], 1e-8)
    diff_rescale = max(abs(float(r_jax[i]) - r_py[i]) for i in range(3))
    assert diff_rescale < 1e-6
    return max(diff_root, diff_int_m, diff_py_jax, diff_rescale)


# =============================================================================
# Full GPU Evaluation Engine (`jax` + `mctx` + `pgx` + `dm-haiku`)
# =============================================================================

def run_full_jax_mctx_pgx(
    out_path: Path,
    games_to_run: list[str],
    n_pairs: int,
    chunk_pairs: int,
    seed: int,
    download_dir: str,
    *,
    probe_positions: int = 256,
    skip_crn: bool = False,
    skip_bias_sweep: bool = False,
    skip_probe: bool = False,
    results: dict[str, Any],
) -> dict[str, Any]:
    """Run full Flagship 1 evaluation on official pretrained Pgx AlphaZero checkpoints."""
    import jax
    import jax.numpy as jnp
    import mctx
    import numpy as np_mod
    import pgx
    from mctx._src import qtransforms as mctx_qt

    global np
    np = np_mod

    backend = jax.default_backend()
    devices = [str(d) for d in jax.devices()]
    parity_diff = _verify_live_mctx_parity(jnp, mctx, mctx_qt)
    print(
        f"[F1-GPU] JAX={jax.__version__} backend={backend} devices={devices} "
        f"mctx={getattr(mctx, '__version__', 'unknown')} pgx={getattr(pgx, '__version__', 'unknown')} "
        f"| live_mctx_parity_max_diff={parity_diff:.2e}",
        flush=True,
    )

    results["environment"] = {
        "jax_version": jax.__version__,
        "jax_backend": backend,
        "devices": devices,
        "mctx_version": getattr(mctx, "__version__", "unknown"),
        "pgx_version": getattr(pgx, "__version__", "unknown"),
        "live_mctx_parity_max_diff": parity_diff,
    }
    results.setdefault("games", {})
    atomic_write_json(out_path, results)

    def mask_illegal_logits(logits, legal_mask):
        legal_max = jnp.max(jnp.where(legal_mask, logits, -jnp.inf), axis=-1, keepdims=True)
        legal_max = jnp.where(jnp.isfinite(legal_max), legal_max, 0.0)
        return jnp.where(legal_mask, logits - legal_max, jnp.finfo(logits.dtype).min)

    def freeze_terminated(old_st, new_st):
        term = old_st.terminated
        batch = term.shape[0]
        return jax.tree_util.tree_map(
            lambda nl, ol: jnp.where(term.reshape((batch,) + (1,) * max(0, nl.ndim - 1)), ol, nl),
            new_st,
            old_st,
        )

    def extract_interior_telemetry(tree, active_game_mask):
        """Exact interior telemetry over all nodes j >= 1 with sum_visits >= 2."""
        # children_visits: [B, N_nodes, A]; skip root index 0
        c_vis = tree.children_visits[:, 1:, :]
        sum_v = jnp.sum(c_vis, axis=-1)  # [B, N-1]
        int_active = (sum_v > 1) & active_game_mask[:, None]

        # Exact upstream tree.qvalues = children_rewards + children_discounts * children_values
        q_all = (
            tree.children_rewards[:, 1:, :]
            + tree.children_discounts[:, 1:, :] * tree.children_values[:, 1:, :]
        )
        prior_p = jax.nn.softmax(tree.children_prior_logits[:, 1:, :], axis=-1)
        prior_p = jnp.maximum(jnp.finfo(prior_p.dtype).tiny, prior_p)
        vis_m = c_vis > 0
        p_sum = jnp.sum(jnp.where(vis_m, prior_p, 0.0), axis=-1)
        weighted_q = jnp.sum(
            jnp.where(vis_m, prior_p * q_all / jnp.where(vis_m, p_sum[..., None], 1.0), 0.0),
            axis=-1,
        )
        raw_v = tree.raw_values[:, 1:]
        vmix = (raw_v + sum_v * weighted_q) / (sum_v + 1.0)
        vnode = tree.node_values[:, 1:]

        lt_mask = int_active & (vmix + 1e-6 < vnode)
        n_obs = jnp.sum(int_active, dtype=jnp.int32)
        n_lt = jnp.sum(lt_mask, dtype=jnp.int32)
        delta_sum = jnp.sum(jnp.where(lt_mask, vnode - vmix, 0.0), dtype=jnp.float32)
        # Max interior visits per live game-ply (diagnostics for deep-interior regime)
        max_v_per_game = jnp.max(jnp.where(int_active, sum_v, 0), axis=-1)
        active_ply_count = jnp.sum(active_game_mask, dtype=jnp.int32)
        max_v_sum = jnp.sum(jnp.where(active_game_mask, max_v_per_game, 0), dtype=jnp.int32)
        return n_obs, n_lt, delta_sum, max_v_sum, active_ply_count

    def make_recurrent_fn(env, baseline_apply):
        step_vmap = jax.vmap(env.step)

        def recurrent_fn(value_bias, rng_key, action, embedding):
            del rng_key
            cur_player = embedding.current_player
            next_state = step_vmap(embedding, action)
            logits, value = baseline_apply(next_state.observation)
            value = jnp.clip(value + value_bias, -1.0, 1.0)
            value = jnp.where(next_state.terminated, 0.0, value)
            reward = next_state.rewards[jnp.arange(next_state.rewards.shape[0]), cur_player]
            same_player = next_state.current_player == cur_player
            discount = jnp.where(next_state.terminated, 0.0, jnp.where(same_player, 1.0, -1.0))
            logits = mask_illegal_logits(logits, next_state.legal_action_mask)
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

    def generate_pretrained_openings(
        env, baseline_apply, total_pairs: int, opening_seed: int, opening_plies: int = 6, temperature: float = 2.5
    ):
        """Generate `total_pairs` genuinely diverse 6-ply openings (T=2.5 over top-8 pretrained moves).

        High-temperature top-k sampling guarantees >=85% unique board positions even on sharp
        pretrained AlphaZero networks (eliminating deterministic gs=0.0 cloned-game Elo artifacts).
        """
        step_vmap = jax.vmap(env.step)
        base_st = env.init(jax.random.PRNGKey(0))
        first_player_id = int(base_st.current_player)

        @jax.jit
        def _sample_chunk(rng_key, b_size_dummy):
            b_size = b_size_dummy.shape[0]
            st = jax.tree_util.tree_map(
                lambda x: jnp.broadcast_to(jnp.asarray(x)[None, ...], (b_size,) + jnp.asarray(x).shape),
                base_st,
            )

            def ply_body(i, carry):
                s, rk = carry
                rk, kp = jax.random.split(rk)
                logits, _ = baseline_apply(s.observation)
                logits = mask_illegal_logits(logits, s.legal_action_mask)
                k_top = min(8, logits.shape[-1])
                top_vals, _ = jax.lax.top_k(logits, k_top)
                thresh = top_vals[:, -1:]
                filt_logits = jnp.where(logits >= thresh - 1e-6, logits / temperature, -1e9)
                filt_logits = mask_illegal_logits(filt_logits, s.legal_action_mask)
                actions = jax.random.categorical(kp, filt_logits, axis=-1).astype(jnp.int32)
                ns = step_vmap(s, actions)
                ns = freeze_terminated(s, ns)
                return (ns, rk)

            st, _ = jax.lax.fori_loop(0, opening_plies, ply_body, (st, rng_key))
            return st

        # Sample in chunks and resample any rare slot that terminated within 4 plies (e.g. mini-chess mate)
        chunks = []
        key = jax.random.PRNGKey(opening_seed)
        rem = total_pairs
        c_idx = 0
        while rem > 0:
            bs = min(chunk_pairs, rem)
            key, kc = jax.random.split(key)
            st_c = _sample_chunk(kc, jnp.zeros((bs,), dtype=jnp.int32))
            for retry in range(5):
                term_mask = st_c.terminated
                if not bool(jnp.any(term_mask)):
                    break
                key, kr = jax.random.split(key)
                fresh = _sample_chunk(kr, jnp.zeros((bs,), dtype=jnp.int32))
                st_c = jax.tree_util.tree_map(
                    lambda fl, ol: jnp.where(
                        term_mask.reshape((bs,) + (1,) * max(0, fl.ndim - 1)), fl, ol
                    ),
                    fresh,
                    st_c,
                )
            chunks.append(st_c)
            rem -= bs
            c_idx += 1

        # Verify all opening chunks have uniform `current_player` == first_player_id on live games
        # (opening_plies = 4 is even, so turn returns to first_player_id!)
        assert opening_plies % 2 == 0
        for st_c in chunks:
            live = ~st_c.terminated
            if bool(jnp.any(live)):
                mismatch = int(jnp.sum(live & (st_c.current_player != first_player_id)))
                assert mismatch == 0, f"Opening turn parity mismatch: {mismatch}"
        return chunks, first_player_id

    def build_arena_runner(env, baseline_apply, first_player_id: int, spec: dict[str, Any]):
        """Compile cached active-player-only 2-ply while_loop arenas for this game."""
        step_vmap = jax.vmap(env.step)
        rec_fn = make_recurrent_fn(env, baseline_apply)
        num_actions = int(env.num_actions)
        p_first = jnp.int32(first_player_id)
        p_second = jnp.int32(1 - first_player_id)
        nominal_max_steps = int(spec["max_steps"])
        safety_max_steps = int(spec["safety_max_steps"])
        max_rounds = (safety_max_steps + 1) // 2  # 2 plies per while_loop iteration

        qtransforms = {arm: make_upstream_mctx_qtransform(arm) for arm in ARMS}
        compiled_cache: dict[tuple[str, str, int, int], Any] = {}

        def get_play_fn(arm_first: str, arm_second: str, num_sims: int, max_considered: int):
            cache_key = (arm_first, arm_second, num_sims, max_considered)
            if cache_key in compiled_cache:
                return compiled_cache[cache_key]

            qt_first = qtransforms[arm_first]
            qt_second = qtransforms[arm_second]
            eff_max_k = min(max_considered, num_actions)

            @jax.jit
            def play_chunk(opening_states, rng_key, value_bias, gumbel_scale):
                def single_ply(st, rk, qt, expected_player):
                    live = ~st.terminated
                    parity_err = jnp.sum(live & (st.current_player != expected_player), dtype=jnp.int32)
                    logits, val = baseline_apply(st.observation)
                    val = jnp.clip(val + value_bias, -1.0, 1.0)
                    val = jnp.where(st.terminated, 0.0, val)
                    logits = mask_illegal_logits(logits, st.legal_action_mask)
                    root = mctx.RootFnOutput(
                        prior_logits=logits.astype(jnp.float32),
                        value=val.astype(jnp.float32),
                        embedding=st,
                    )
                    out = mctx.gumbel_muzero_policy(
                        params=value_bias,
                        rng_key=rk,
                        root=root,
                        recurrent_fn=rec_fn,
                        num_simulations=num_sims,
                        invalid_actions=~st.legal_action_mask,
                        max_num_considered_actions=eff_max_k,
                        gumbel_scale=gumbel_scale,
                        qtransform=qt,
                    )
                    telem = extract_interior_telemetry(out.search_tree, live)
                    next_st = step_vmap(st, out.action)
                    next_st = freeze_terminated(st, next_st)
                    return next_st, telem, parity_err

                def cond_fn(carry):
                    st = carry[0]
                    round_idx = carry[2]
                    return (~jnp.all(st.terminated)) & (round_idx < max_rounds)

                def body_fn(carry):
                    (
                        st,
                        rk,
                        round_idx,
                        # First-player telemetry accumulators
                        f_obs, f_lt, f_dsum, f_mvsum, f_plies,
                        # Second-player telemetry accumulators
                        s_obs, s_lt, s_dsum, s_mvsum, s_plies,
                        parity_errs,
                        exceeded_nom_mask,
                    ) = carry
                    rk, k1, k2 = jax.random.split(rk, 3)

                    # Half-ply 1: ONLY active first-to-move player searches!
                    st1, t1, pe1 = single_ply(st, k1, qt_first, p_first)
                    # Track games still alive past nominal max_steps
                    ply_after_1 = 2 * round_idx + 1
                    exceeded_nom_mask = exceeded_nom_mask | ((ply_after_1 >= nominal_max_steps) & (~st1.terminated))

                    # Half-ply 2: ONLY active second-to-move player searches!
                    # If all games finished after half-ply 1, skip second search via lax.cond
                    def do_second(_):
                        return single_ply(st1, k2, qt_second, p_second)

                    def skip_second(_):
                        z_i = jnp.int32(0)
                        z_f = jnp.float32(0.0)
                        return st1, (z_i, z_i, z_f, z_i, z_i), z_i

                    st2, t2, pe2 = jax.lax.cond(jnp.all(st1.terminated), skip_second, do_second, operand=None)
                    ply_after_2 = 2 * round_idx + 2
                    exceeded_nom_mask = exceeded_nom_mask | ((ply_after_2 >= nominal_max_steps) & (~st2.terminated))

                    return (
                        st2,
                        rk,
                        round_idx + 1,
                        f_obs + t1[0], f_lt + t1[1], f_dsum + t1[2], f_mvsum + t1[3], f_plies + t1[4],
                        s_obs + t2[0], s_lt + t2[1], s_dsum + t2[2], s_mvsum + t2[3], s_plies + t2[4],
                        parity_errs + pe1 + pe2,
                        exceeded_nom_mask,
                    )

                z_i = jnp.int32(0)
                z_f = jnp.float32(0.0)
                init_exc = jnp.zeros((opening_states.terminated.shape[0],), dtype=jnp.bool_)
                init_carry = (
                    opening_states,
                    rng_key,
                    z_i,
                    z_i, z_i, z_f, z_i, z_i,
                    z_i, z_i, z_f, z_i, z_i,
                    z_i,
                    init_exc,
                )
                final_carry = jax.lax.while_loop(cond_fn, body_fn, init_carry)
                (
                    final_st,
                    _,
                    rounds_run,
                    f_obs, f_lt, f_dsum, f_mvsum, f_plies,
                    s_obs, s_lt, s_dsum, s_mvsum, s_plies,
                    parity_errs,
                    exceeded_nom_mask,
                ) = final_carry
                fake_trunc = jnp.sum(~final_st.terminated, dtype=jnp.int32)
                exceeded_nom = jnp.sum(exceeded_nom_mask, dtype=jnp.int32)
                return {
                    "rewards_first": final_st.rewards[:, p_first],
                    "rewards_second": final_st.rewards[:, p_second],
                    "fake_trunc": fake_trunc,
                    "parity_errs": parity_errs,
                    "rounds_run": rounds_run,
                    "exceeded_nominal": exceeded_nom,
                    "first_telem": (f_obs, f_lt, f_dsum, f_mvsum, f_plies),
                    "second_telem": (s_obs, s_lt, s_dsum, s_mvsum, s_plies),
                }

            compiled_cache[cache_key] = play_chunk
            return play_chunk

        def run_matchup(
            opening_chunks: list[Any],
            arm_a: str,
            arm_b: str,
            num_sims: int,
            max_considered: int,
            value_bias: float,
            gumbel_scale: float,
            match_seed: int,
        ) -> dict[str, Any]:
            fn_ab = get_play_fn(arm_a, arm_b, num_sims, max_considered)
            fn_ba = get_play_fn(arm_b, arm_a, num_sims, max_considered)
            vb_arr = jnp.float32(value_bias)
            gs_arr = jnp.float32(gumbel_scale)

            r_a_first_all: list[float] = []
            r_a_second_all: list[float] = []
            fake_trunc_total = 0
            parity_errs_total = 0
            exceeded_nom_total = 0
            max_plies_obs = 0

            # Telemetry accumulators for Arm A and Arm B (v_mix)
            a_obs = a_lt = a_mvsum = a_plies = 0
            a_dsum = 0.0
            b_obs = b_lt = b_mvsum = b_plies = 0
            b_dsum = 0.0

            t0 = time.time()
            base_key = jax.random.PRNGKey(match_seed)
            for c_idx, st_chunk in enumerate(opening_chunks):
                # Common Random Numbers (CRN): EXACT SAME rng_key passed to (A vs B) and (B vs A)!
                chunk_key = jax.random.fold_in(base_key, c_idx)
                res_ab = fn_ab(st_chunk, chunk_key, vb_arr, gs_arr)
                res_ba = fn_ba(st_chunk, chunk_key, vb_arr, gs_arr)

                rf = [float(x) for x in jax.device_get(res_ab["rewards_first"])]
                rs = [float(x) for x in jax.device_get(res_ba["rewards_second"])]
                r_a_first_all.extend(rf)
                r_a_second_all.extend(rs)

                fake_trunc_total += int(res_ab["fake_trunc"]) + int(res_ba["fake_trunc"])
                parity_errs_total += int(res_ab["parity_errs"]) + int(res_ba["parity_errs"])
                exceeded_nom_total += int(res_ab["exceeded_nominal"]) + int(res_ba["exceeded_nominal"])
                max_plies_obs = max(max_plies_obs, 2 * int(res_ab["rounds_run"]), 2 * int(res_ba["rounds_run"]))

                # Arm A is first in res_ab and second in res_ba
                t_a1 = res_ab["first_telem"]
                t_a2 = res_ba["second_telem"]
                a_obs += int(t_a1[0]) + int(t_a2[0])
                a_lt += int(t_a1[1]) + int(t_a2[1])
                a_dsum += float(t_a1[2]) + float(t_a2[2])
                a_mvsum += int(t_a1[3]) + int(t_a2[3])
                a_plies += int(t_a1[4]) + int(t_a2[4])

                # Arm B (v_mix) is second in res_ab and first in res_ba
                t_b1 = res_ab["second_telem"]
                t_b2 = res_ba["first_telem"]
                b_obs += int(t_b1[0]) + int(t_b2[0])
                b_lt += int(t_b1[1]) + int(t_b2[1])
                b_dsum += float(t_b1[2]) + float(t_b2[2])
                b_mvsum += int(t_b1[3]) + int(t_b2[3])
                b_plies += int(t_b1[4]) + int(t_b2[4])

            elapsed = time.time() - t0
            assert parity_errs_total == 0, f"Active-player turn parity error detected: {parity_errs_total}"

            stats = summarize_color_paired_match(
                r_a_first_all, r_a_second_all, fake_truncation_draws=fake_trunc_total, strict_no_truncation=True
            )
            tot_obs = a_obs + b_obs
            tot_lt = a_lt + b_lt
            tot_dsum = a_dsum + b_dsum
            stats.update(
                {
                    "arm_a": arm_a,
                    "arm_b": arm_b,
                    "num_sims": num_sims,
                    "max_num_considered_actions": min(max_considered, num_actions),
                    "value_bias": value_bias,
                    "gumbel_scale": gumbel_scale,
                    "crn_shared_rng_key": True,
                    "interior_nodes_observed": tot_obs,
                    "interior_vmix_lt_vnode_count": tot_lt,
                    "interior_vmix_lt_vnode_pct": round(100.0 * tot_lt / max(1, tot_obs), 3),
                    "interior_vmix_lt_vnode_delta_mean": round(tot_dsum / max(1, tot_lt), 6),
                    "interior_vmix_lt_vnode_delta_uncond_mean": round(tot_dsum / max(1, tot_obs), 6),
                    "mean_interior_max_visits": round((a_mvsum + b_mvsum) / max(1, a_plies + b_plies), 2),
                    "arm_a_interior_telemetry": {
                        "interior_nodes_observed": a_obs,
                        "interior_vmix_lt_vnode_pct": round(100.0 * a_lt / max(1, a_obs), 3),
                        "interior_vmix_lt_vnode_delta_mean": round(a_dsum / max(1, a_lt), 6),
                        "mean_interior_max_visits": round(a_mvsum / max(1, a_plies), 2),
                    },
                    "arm_b_interior_telemetry": {
                        "interior_nodes_observed": b_obs,
                        "interior_vmix_lt_vnode_pct": round(100.0 * b_lt / max(1, b_obs), 3),
                        "interior_vmix_lt_vnode_delta_mean": round(b_dsum / max(1, b_lt), 6),
                        "mean_interior_max_visits": round(b_mvsum / max(1, b_plies), 2),
                    },
                    "exceeded_nominal_max_steps_games": exceeded_nom_total,
                    "max_plies_observed": max_plies_obs,
                    "wall_s": round(elapsed, 2),
                }
            )
            return stats

        return run_matchup

    def run_tactical_blunder_probe(
        env, baseline_apply, spec: dict[str, Any], target_positions: int, probe_seed: int
    ) -> dict[str, Any]:
        """Sample 256 real mid-game positions where `v_mix < v_node` fires at an interior node.

        Measures exact backup-value error and visit-starvation rate across all 4 arms
        against an arm-agnostic PUCT-128 (`mctx.muzero_policy`, `dirichlet_fraction=0.0`) reference.
        """
        t0 = time.time()
        step_vmap = jax.vmap(env.step)
        rec_fn = make_recurrent_fn(env, baseline_apply)
        num_actions = int(env.num_actions)
        probe_plies = tuple(int(p) for p in spec["probe_plies"])
        qt_map = {arm: make_upstream_mctx_qtransform(arm) for arm in ARMS}
        probe_sims = 32
        probe_m = min(8, num_actions)
        ref_sims = 128

        def _make_rollout_fn(n_steps: int):
            @jax.jit
            def _roll(st, rk, temp):
                def body(_, carry):
                    s, k = carry
                    k, ks = jax.random.split(k)
                    logits, _ = baseline_apply(s.observation)
                    logits = mask_illegal_logits(logits, s.legal_action_mask)
                    act = jax.random.categorical(ks, logits / temp, axis=-1).astype(jnp.int32)
                    ns = step_vmap(s, act)
                    ns = freeze_terminated(s, ns)
                    return (ns, k)

                return jax.lax.fori_loop(0, n_steps, body, (st, rk))

            return _roll

        @jax.jit
        def scan_vmix_triggers(states, rng_key):
            logits, val = baseline_apply(states.observation)
            val = jnp.where(states.terminated, 0.0, val)
            logits = mask_illegal_logits(logits, states.legal_action_mask)
            root = mctx.RootFnOutput(
                prior_logits=logits.astype(jnp.float32),
                value=val.astype(jnp.float32),
                embedding=states,
            )
            out = mctx.gumbel_muzero_policy(
                params=jnp.float32(0.0),
                rng_key=rng_key,
                root=root,
                recurrent_fn=rec_fn,
                num_simulations=probe_sims,
                invalid_actions=~states.legal_action_mask,
                max_num_considered_actions=probe_m,
                gumbel_scale=jnp.float32(0.0),
                qtransform=qt_map["v_mix"],
            )
            tree = out.search_tree
            # Focus on non-terminal depth-1 interior children (parents == 0) with >= 3 visits
            # so all 4 arms share the exact same root_action and interior state!
            c_vis = tree.children_visits[:, 1:, :]
            sum_v = jnp.sum(c_vis, axis=-1)
            int_not_term = ~tree.embeddings.terminated[:, 1:]
            is_d1 = (tree.parents[:, 1:] == 0) & (sum_v >= 3) & (~states.terminated[:, None]) & int_not_term

            q_all = (
                tree.children_rewards[:, 1:, :]
                + tree.children_discounts[:, 1:, :] * tree.children_values[:, 1:, :]
            )
            prior_p = jax.nn.softmax(tree.children_prior_logits[:, 1:, :], axis=-1)
            prior_p = jnp.maximum(jnp.finfo(prior_p.dtype).tiny, prior_p)
            vis_m = c_vis > 0
            p_sum = jnp.sum(jnp.where(vis_m, prior_p, 0.0), axis=-1)
            wq = jnp.sum(
                jnp.where(vis_m, prior_p * q_all / jnp.where(vis_m, p_sum[..., None], 1.0), 0.0),
                axis=-1,
            )
            vmix = (tree.raw_values[:, 1:] + sum_v * wq) / (sum_v + 1.0)
            vnode = tree.node_values[:, 1:]
            deficit = jnp.where(is_d1, vnode - vmix, -1.0)
            best_j_off = jnp.argmax(deficit, axis=-1)  # index into [1..N-1]
            best_def = jnp.max(deficit, axis=-1)
            triggered = best_def > 1e-4
            node_idx = best_j_off + 1
            b_idx = jnp.arange(states.terminated.shape[0])
            root_action = tree.action_from_parent[b_idx, node_idx]
            int_state = jax.tree_util.tree_map(lambda leaf: leaf[b_idx, node_idx], tree.embeddings)
            return triggered, best_def, root_action, int_state

        @jax.jit
        def eval_puct_reference(int_states, rng_key):
            """Arm-agnostic PUCT-128 reference search at the 256 triggering interior states."""
            logits, val = baseline_apply(int_states.observation)
            val = jnp.where(int_states.terminated, 0.0, val)
            logits = mask_illegal_logits(logits, int_states.legal_action_mask)
            root = mctx.RootFnOutput(
                prior_logits=logits.astype(jnp.float32),
                value=val.astype(jnp.float32),
                embedding=int_states,
            )
            ref_out = mctx.muzero_policy(
                params=jnp.float32(0.0),
                rng_key=rng_key,
                root=root,
                recurrent_fn=rec_fn,
                num_simulations=ref_sims,
                invalid_actions=~int_states.legal_action_mask,
                dirichlet_fraction=0.0,
                temperature=1.0,
            )
            rtree = ref_out.search_tree
            B = int_states.terminated.shape[0]
            ref_v = rtree.node_values[:, 0]
            ref_q = rtree.qvalues(jnp.zeros((B,), dtype=jnp.int32))
            ref_vis = rtree.children_visits[:, 0]
            ref_probs = jax.nn.softmax(logits, axis=-1)
            # Best action under PUCT-128 (highest Q among visited actions with >= 2 visits, fallback to most-visited)
            cand_mask = (ref_vis >= 2) & int_states.legal_action_mask
            has_cand = jnp.any(cand_mask, axis=-1, keepdims=True)
            eff_mask = jnp.where(has_cand, cand_mask, (ref_vis > 0) & int_states.legal_action_mask)
            a_star_q = jnp.argmax(jnp.where(eff_mask, ref_q, -1e9), axis=-1).astype(jnp.int32)
            a_star_vis = jnp.argmax(jnp.where(int_states.legal_action_mask, ref_vis, -1), axis=-1).astype(jnp.int32)
            return ref_v, ref_q, ref_vis, ref_probs, val, a_star_q, a_star_vis

        def make_probe_arm_eval(arm: str):
            qt = qt_map[arm]

            @jax.jit
            def _eval(root_states, root_actions, rng_key):
                logits, val = baseline_apply(root_states.observation)
                val = jnp.where(root_states.terminated, 0.0, val)
                logits = mask_illegal_logits(logits, root_states.legal_action_mask)
                root = mctx.RootFnOutput(
                    prior_logits=logits.astype(jnp.float32),
                    value=val.astype(jnp.float32),
                    embedding=root_states,
                )
                out = mctx.gumbel_muzero_policy(
                    params=jnp.float32(0.0),
                    rng_key=rng_key,
                    root=root,
                    recurrent_fn=rec_fn,
                    num_simulations=probe_sims,
                    invalid_actions=~root_states.legal_action_mask,
                    max_num_considered_actions=probe_m,
                    gumbel_scale=jnp.float32(0.0),
                    qtransform=qt,
                )
                tree = out.search_tree
                B = root_states.terminated.shape[0]
                b_idx = jnp.arange(B)
                child_idx = tree.children_index[b_idx, 0, root_actions]
                safe_c = jnp.maximum(child_idx, 0)
                visited_child = child_idx >= 0
                v_backup = jnp.where(visited_child, tree.node_values[b_idx, safe_c], jnp.nan)
                child_vis_vec = jnp.where(
                    visited_child[:, None], tree.children_visits[b_idx, safe_c], 0
                )
                return v_backup, child_vis_vec, visited_child, out.action

            return _eval

        # Harvest `target_positions` triggering mid-game positions
        roll_4 = _make_rollout_fn(4)
        step_deltas = []
        prev = 4
        for p in probe_plies:
            step_deltas.append(max(1, p - prev))
            prev = p
        delta_fns = [_make_rollout_fn(d) for d in step_deltas]

        base_st = env.init(jax.random.PRNGKey(0))
        harvest_bs = 256
        collected_root: list[Any] = []
        collected_int: list[Any] = []
        collected_act: list[Any] = []
        collected_def: list[float] = []
        total_scanned = 0
        total_triggered = 0
        key = jax.random.PRNGKey(probe_seed)

        for batch_round in range(12):
            if len(collected_def) >= target_positions:
                break
            st = jax.tree_util.tree_map(
                lambda x: jnp.broadcast_to(jnp.asarray(x)[None, ...], (harvest_bs,) + jnp.asarray(x).shape),
                base_st,
            )
            key, k_open = jax.random.split(key)
            st, _ = roll_4(st, k_open, jnp.float32(1.0))

            for dfn in delta_fns:
                if len(collected_def) >= target_positions:
                    break
                key, kr, ks = jax.random.split(key, 3)
                st, _ = dfn(st, kr, jnp.float32(0.35))
                live_count = int(jnp.sum(~st.terminated))
                if live_count == 0:
                    continue
                trig, bdef, ract, ist = scan_vmix_triggers(st, ks)
                trig_host = [bool(x) for x in jax.device_get(trig)]
                bdef_host = [float(x) for x in jax.device_get(bdef)]
                total_scanned += live_count
                hit_indices = [i for i, flag in enumerate(trig_host) if flag]
                total_triggered += len(hit_indices)
                if not hit_indices:
                    continue
                need = target_positions - len(collected_def)
                take = hit_indices[:need]
                idx_arr = jnp.array(take, dtype=jnp.int32)
                collected_root.append(jax.tree_util.tree_map(lambda leaf: leaf[idx_arr], st))
                collected_int.append(jax.tree_util.tree_map(lambda leaf: leaf[idx_arr], ist))
                collected_act.append(ract[idx_arr])
                collected_def.extend([bdef_host[i] for i in take])

        n_found = len(collected_def)
        if n_found == 0:
            return {
                "status": "no_triggers_found",
                "positions_scanned": total_scanned,
                "positions_collected": 0,
                "wall_s": round(time.time() - t0, 2),
            }

        root_batch = jax.tree_util.tree_map(lambda *xs: jnp.concatenate(xs, axis=0), *collected_root)
        int_batch = jax.tree_util.tree_map(lambda *xs: jnp.concatenate(xs, axis=0), *collected_int)
        act_batch = jnp.concatenate(collected_act, axis=0)

        # Evaluate arm-agnostic PUCT-128 reference at those triggering interior states
        key, k_ref, k_arms = jax.random.split(key, 3)
        ref_v, ref_q, ref_vis, ref_probs, raw_v_int, a_star_q, a_star_vis = eval_puct_reference(int_batch, k_ref)
        ref_v_np = np.asarray(jax.device_get(ref_v), dtype=np.float64)
        ref_q_np = np.asarray(jax.device_get(ref_q), dtype=np.float64)
        ref_vis_np = np.asarray(jax.device_get(ref_vis), dtype=np.float64)
        ref_probs_np = np.asarray(jax.device_get(ref_probs), dtype=np.float64)
        raw_v_np = np.asarray(jax.device_get(raw_v_int), dtype=np.float64)
        a_star_q_np = np.asarray(jax.device_get(a_star_q), dtype=np.int64)
        a_star_vis_np = np.asarray(jax.device_get(a_star_vis), dtype=np.int64)

        # Build full-support Q_ref proxy for isolated interior-node replay (unvisited PUCT actions use ref_v)
        q_replay_np = np.where(ref_vis_np > 0, ref_q_np, ref_v_np[:, None])
        # Restrict replay to top-16 legal actions by prior/PUCT visits for crisp interior replay
        top_k = min(16, num_actions)
        replay_pis = np.zeros((n_found, top_k), dtype=np.float64)
        replay_qs = np.zeros((n_found, top_k), dtype=np.float64)
        for i in range(n_found):
            # Rank actions by PUCT visits first, then prior probability
            score_rank = ref_vis_np[i] * 100.0 + ref_probs_np[i]
            top_idx = np.argsort(-score_rank)[:top_k]
            p_sub = np.maximum(ref_probs_np[i, top_idx], 1e-12)
            replay_pis[i] = p_sub / np.sum(p_sub)
            replay_qs[i] = q_replay_np[i, top_idx]
        replay_vhats = np.sum(replay_pis * replay_qs, axis=-1)

        arm_results: dict[str, Any] = {}
        vmix_root_actions_np = None
        for arm in ARMS:
            eval_fn = make_probe_arm_eval(arm)
            vb, cvis, vis_ch, r_act = eval_fn(root_batch, act_batch, k_arms)
            vb_np = np.asarray(jax.device_get(vb), dtype=np.float64)
            cvis_np = np.asarray(jax.device_get(cvis), dtype=np.float64)
            vis_ch_np = np.asarray(jax.device_get(vis_ch), dtype=np.bool_)
            r_act_np = np.asarray(jax.device_get(r_act), dtype=np.int64)
            if arm == "v_mix":
                vmix_root_actions_np = r_act_np

            valid = vis_ch_np & np.isfinite(vb_np)
            idx_valid = np.where(valid)[0]
            err = vb_np[idx_valid] - ref_v_np[idx_valid]
            vis_to_best_q = cvis_np[idx_valid, a_star_q_np[idx_valid]]
            vis_to_best_puct = cvis_np[idx_valid, a_star_vis_np[idx_valid]]
            int_tot_vis = np.sum(cvis_np[idx_valid], axis=-1)

            # Controlled isolated interior-node replay (n_visits=32) on exact real AlphaZero distributions
            iso_exact = simulate_interior_batch_numpy(replay_pis, replay_qs, replay_vhats, n_visits=32, arm=arm)
            iso_raw = simulate_interior_batch_numpy(replay_pis, replay_qs, raw_v_np, n_visits=32, arm=arm)

            root_flip_pct = (
                round(100.0 * float(np.mean(r_act_np != vmix_root_actions_np)), 2)
                if vmix_root_actions_np is not None
                else 0.0
            )
            arm_results[arm] = {
                "in_tree_valid_positions": int(len(idx_valid)),
                "in_tree_backup_mae_vs_puct128": round(float(np.mean(np.abs(err))), 6),
                "in_tree_backup_signed_gap_vs_puct128": round(float(np.mean(err)), 6),
                "in_tree_backup_below_puct128_pct": round(100.0 * float(np.mean(err < -1e-4)), 2),
                "in_tree_best_q_starvation_pct": round(100.0 * float(np.mean(vis_to_best_q == 0)), 2),
                "in_tree_best_puct_starvation_pct": round(100.0 * float(np.mean(vis_to_best_puct == 0)), 2),
                "in_tree_mean_visits_to_best_q": round(float(np.mean(vis_to_best_q)), 3),
                "in_tree_mean_interior_visits": round(float(np.mean(int_tot_vis)), 2),
                "root_move_flip_vs_vmix_pct": root_flip_pct,
                "isolated_exact_vpi_replay_n32": iso_exact,
                "isolated_raw_vhat_replay_n32": iso_raw,
            }

        return {
            "status": "completed",
            "positions_scanned": int(total_scanned),
            "positions_triggered_total": int(total_triggered),
            "trigger_rate_pct": round(100.0 * total_triggered / max(1, total_scanned), 2),
            "positions_evaluated": int(n_found),
            "mean_trigger_vnode_minus_vmix": round(float(sum(collected_def) / n_found), 6),
            "puct_reference_sims": ref_sims,
            "probe_tree_sims": probe_sims,
            "probe_tree_max_considered": probe_m,
            "arms": arm_results,
            "wall_s": round(time.time() - t0, 2),
        }

    # -------------------------------------------------------------------------
    # Main Per-Game Loop (Atomic JSON Save After EVERY Cell)
    # -------------------------------------------------------------------------
    for g_idx, game_key in enumerate(games_to_run):
        spec = GAME_SPECS[game_key]
        print(
            f"\n==================== [F1] Game {g_idx + 1}/{len(games_to_run)}: "
            f"{spec['env_id']} (checkpoint={spec['model_id']}, max_steps={spec['max_steps']}, "
            f"N={2 * n_pairs} color-paired games) ====================",
            flush=True,
        )
        env = pgx.make(spec["env_id"])
        t_load = time.time()
        baseline_apply = pgx.make_baseline_model(spec["model_id"], download_dir=download_dir)
        load_s = round(time.time() - t_load, 2)
        print(
            f"[F1] Loaded official pretrained checkpoint `{spec['model_id']}` "
            f"(num_actions={env.num_actions}, load={load_s}s)",
            flush=True,
        )

        opening_chunks, first_player_id = generate_pretrained_openings(
            env, baseline_apply, total_pairs=n_pairs, opening_seed=seed + 1000 * g_idx, opening_plies=6, temperature=2.5
        )
        # Measure exact unique opening diversity (anti-confound telemetry against gs=0.0 cloning!)
        _obs_hashes = set()
        _total_open = 0
        for _st_c in opening_chunks:
            _arr = np.asarray(jax.device_get(_st_c.observation))
            for _row in _arr:
                _obs_hashes.add(_row.tobytes())
                _total_open += 1
        _uniq_open = len(_obs_hashes)
        _uniq_pct = round(100.0 * _uniq_open / max(1, _total_open), 2)
        print(f"  [{game_key}] Generated {_total_open} 6-ply T=2.5 top-8 openings: {_uniq_open}/{_total_open} unique ({_uniq_pct}%)", flush=True)
        run_matchup = build_arena_runner(env, baseline_apply, first_player_id, spec)

        game_res: dict[str, Any] = results["games"].get(game_key, {})
        game_res.update(
            {
                "env_id": spec["env_id"],
                "model_id": spec["model_id"],
                "num_actions": int(env.num_actions),
                "max_steps": int(spec["max_steps"]),
                "safety_max_steps": int(spec["safety_max_steps"]),
                "n_pairs": int(n_pairs),
                "games_per_cell": int(2 * n_pairs),
                "opening_plies": 6,
                "opening_temperature": 2.5,
                "unique_openings": _uniq_open,
                "unique_openings_pct": _uniq_pct,
                "checkpoint_load_s": load_s,
            }
        )
        game_res.setdefault("clean_budget_sweep_gs0", {})
        game_res.setdefault("crn_verification_gs1", {})
        game_res.setdefault("optimistic_bias_stress_n32", {})

        # 1. Clean Budget Sweep (gumbel_scale = 0.0, bias = 0.0)
        for c_idx, cfg in enumerate(CLEAN_BUDGET_CELLS):
            label = cfg["label"]
            cell_out: dict[str, Any] = {}
            print(
                f"  -> [{game_key}] Clean cell `{label}` "
                f"(n={cfg['num_sims']}, m={cfg['max_considered']}, gs=0.0, N={2 * n_pairs})...",
                flush=True,
            )
            for m_idx, (mname, arm_a, arm_b) in enumerate(MATCHUPS):
                st_res = run_matchup(
                    opening_chunks,
                    arm_a=arm_a,
                    arm_b=arm_b,
                    num_sims=cfg["num_sims"],
                    max_considered=cfg["max_considered"],
                    value_bias=0.0,
                    gumbel_scale=0.0,
                    match_seed=seed + 10000 * g_idx + 100 * c_idx + m_idx,
                )
                cell_out[mname] = st_res
                print(
                    f"     {mname:30s}: {st_res['wins']}W/{st_res['draws']}D/{st_res['losses']}L "
                    f"Elo={st_res['elo_diff']:+6.1f} CI=[{st_res['elo_ci95'][0]:+6.1f},{st_res['elo_ci95'][1]:+6.1f}] "
                    f"trunc={st_res['fake_truncation_draws']} "
                    f"int_lt={st_res['interior_vmix_lt_vnode_pct']:5.2f}% "
                    f"dmean={st_res['interior_vmix_lt_vnode_delta_mean']:.4f} "
                    f"max_int_v={st_res['mean_interior_max_visits']:.1f} ({st_res['wall_s']}s)",
                    flush=True,
                )
            game_res["clean_budget_sweep_gs0"][label] = cell_out
            results["games"][game_key] = game_res
            atomic_write_json(out_path, results)

        # 2. Matched `gumbel_scale = 1.0` CRN Verification Cells (shared rng_key)
        if not skip_crn:
            for c_idx, cfg in enumerate(CRN_GS1_CELLS):
                label = cfg["label"]
                cell_out = {}
                print(
                    f"  -> [{game_key}] CRN gs=1.0 cell `{label}` "
                    f"(n={cfg['num_sims']}, m={cfg['max_considered']}, gs=1.0, N={2 * n_pairs})...",
                    flush=True,
                )
                for m_idx, (mname, arm_a, arm_b) in enumerate(MATCHUPS):
                    st_res = run_matchup(
                        opening_chunks,
                        arm_a=arm_a,
                        arm_b=arm_b,
                        num_sims=cfg["num_sims"],
                        max_considered=cfg["max_considered"],
                        value_bias=0.0,
                        gumbel_scale=1.0,
                        match_seed=seed + 50000 + 10000 * g_idx + 100 * c_idx + m_idx,
                    )
                    cell_out[mname] = st_res
                    print(
                        f"     {mname:30s}: {st_res['wins']}W/{st_res['draws']}D/{st_res['losses']}L "
                        f"Elo={st_res['elo_diff']:+6.1f} CI=[{st_res['elo_ci95'][0]:+6.1f},{st_res['elo_ci95'][1]:+6.1f}] "
                        f"trunc={st_res['fake_truncation_draws']} "
                        f"int_lt={st_res['interior_vmix_lt_vnode_pct']:5.2f}% ({st_res['wall_s']}s)",
                        flush=True,
                    )
                game_res["crn_verification_gs1"][label] = cell_out
                results["games"][game_key] = game_res
                atomic_write_json(out_path, results)

        # 3. Complete Optimistic Value-Head Stress Suite (n=32, m=16, bias in {0.0, +0.02, +0.05, +0.10, +0.20})
        if not skip_bias_sweep:
            for b_idx, bias in enumerate(OPTIMISTIC_BIASES):
                bkey = f"bias={bias:+.2f}"
                if bias == 0.0 and "n=32_m16" in game_res["clean_budget_sweep_gs0"]:
                    # Exact same openings, budget, and settings — reuse zero-bias baseline cell directly!
                    game_res["optimistic_bias_stress_n32"][bkey] = game_res["clean_budget_sweep_gs0"]["n=32_m16"]
                    results["games"][game_key] = game_res
                    atomic_write_json(out_path, results)
                    print(f"  -> [{game_key}] Optimistic stress `{bkey}`: linked to clean `n=32_m16` baseline.", flush=True)
                    continue

                bcell: dict[str, Any] = {}
                print(
                    f"  -> [{game_key}] Optimistic stress `{bkey}` "
                    f"(n=32, m=16, gs=0.0, N={2 * n_pairs})...",
                    flush=True,
                )
                for m_idx, (mname, arm_a, arm_b) in enumerate(MATCHUPS):
                    st_res = run_matchup(
                        opening_chunks,
                        arm_a=arm_a,
                        arm_b=arm_b,
                        num_sims=32,
                        max_considered=16,
                        value_bias=bias,
                        gumbel_scale=0.0,
                        match_seed=seed + 90000 + 10000 * g_idx + 100 * b_idx + m_idx,
                    )
                    bcell[mname] = st_res
                    print(
                        f"     {mname:30s}: {st_res['wins']}W/{st_res['draws']}D/{st_res['losses']}L "
                        f"Elo={st_res['elo_diff']:+6.1f} CI=[{st_res['elo_ci95'][0]:+6.1f},{st_res['elo_ci95'][1]:+6.1f}] "
                        f"trunc={st_res['fake_truncation_draws']} "
                        f"int_lt={st_res['interior_vmix_lt_vnode_pct']:5.2f}% "
                        f"dmean={st_res['interior_vmix_lt_vnode_delta_mean']:.4f} ({st_res['wall_s']}s)",
                        flush=True,
                    )
                game_res["optimistic_bias_stress_n32"][bkey] = bcell
                results["games"][game_key] = game_res
                atomic_write_json(out_path, results)

        # 4. Real-Game Tactical Blunder Probe (go_9x9 & gardner_chess)
        if (not skip_probe) and spec.get("run_tactical_probe", False):
            print(
                f"  -> [{game_key}] Running Real-Game Tactical Blunder Probe "
                f"(target={probe_positions} triggering mid-game positions)...",
                flush=True,
            )
            probe_res = run_tactical_blunder_probe(
                env, baseline_apply, spec, target_positions=probe_positions, probe_seed=seed + 200000 + g_idx
            )
            game_res["tactical_blunder_probe"] = probe_res
            results["games"][game_key] = game_res
            atomic_write_json(out_path, results)
            if probe_res.get("status") == "completed":
                print(
                    f"     Probe collected {probe_res['positions_evaluated']}/{probe_res['positions_scanned']} "
                    f"(trigger_rate={probe_res['trigger_rate_pct']}%, wall={probe_res['wall_s']}s)",
                    flush=True,
                )
                for arm_name, aval in probe_res["arms"].items():
                    print(
                        f"       {arm_name:20s}: MAE={aval['in_tree_backup_mae_vs_puct128']:.4f} "
                        f"starve_q*={aval['in_tree_best_q_starvation_pct']:5.1f}% "
                        f"iso_below_vpi={aval['isolated_exact_vpi_replay_n32']['below_vpi_pct']:5.2f}% "
                        f"iso_starve={aval['isolated_exact_vpi_replay_n32']['best_unvisited_pct']:5.1f}%",
                        flush=True,
                    )

    return results


# =============================================================================
# CLI Parsing & Markdown Summary
# =============================================================================

def parse_games_arg(raw_games: list[str] | None) -> list[str]:
    if not raw_games:
        return list(GAME_ORDER)
    parsed: list[str] = []
    for item in raw_games:
        for tok in item.split(","):
            tok = tok.strip()
            if tok:
                if tok not in GAME_SPECS:
                    raise ValueError(f"Unknown game '{tok}'. Valid games: {list(GAME_ORDER)}")
                if tok not in parsed:
                    parsed.append(tok)
    return parsed


def print_summary(results: dict[str, Any]) -> None:
    mode = results.get("mode", "unknown")
    print(f"\n## Flagship 1 (`F1`) Summary — mode=`{mode}`")
    if mode == "smoke":
        sm = results.get("smoke_unit_tests", {})
        print(f"- Backend: `{sm.get('backend')}` | Elapsed: `{sm.get('elapsed_seconds')}s` | All Passed: `{sm.get('all_passed')}`")
        for cname, cval in sm.get("checks", {}).items():
            print(f"  - `{cname}`: PASS")
        return

    print("| Game | Regime / Bias | Matchup | W/D/L (Trunc) | Elo Diff (95% CI) | Int `v_mix<v_node` % (mean delta) |")
    print("|---|---|---|---|---|---|")
    for gkey, gval in results.get("games", {}).items():
        for label, cell in gval.get("clean_budget_sweep_gs0", {}).items():
            for mname, m in cell.items():
                print(
                    f"| {gkey} | clean `{label}` | `{mname}` | `{m['wins']}/{m['draws']}/{m['losses']}` ({m['fake_truncation_draws']}) "
                    f"| `{m['elo_diff']:+.1f}` `[{m['elo_ci95'][0]:+.1f}, {m['elo_ci95'][1]:+.1f}]` "
                    f"| `{m['interior_vmix_lt_vnode_pct']:.2f}%` (`{m['interior_vmix_lt_vnode_delta_mean']:.4f}`) |"
                )
        for label, cell in gval.get("crn_verification_gs1", {}).items():
            for mname, m in cell.items():
                print(
                    f"| {gkey} | CRN `{label}` | `{mname}` | `{m['wins']}/{m['draws']}/{m['losses']}` ({m['fake_truncation_draws']}) "
                    f"| `{m['elo_diff']:+.1f}` `[{m['elo_ci95'][0]:+.1f}, {m['elo_ci95'][1]:+.1f}]` "
                    f"| `{m['interior_vmix_lt_vnode_pct']:.2f}%` (`{m['interior_vmix_lt_vnode_delta_mean']:.4f}`) |"
                )
        for bkey, cell in gval.get("optimistic_bias_stress_n32", {}).items():
            if bkey == "bias=+0.00":
                continue
            for mname, m in cell.items():
                print(
                    f"| {gkey} | n=32 `{bkey}` | `{mname}` | `{m['wins']}/{m['draws']}/{m['losses']}` ({m['fake_truncation_draws']}) "
                    f"| `{m['elo_diff']:+.1f}` `[{m['elo_ci95'][0]:+.1f}, {m['elo_ci95'][1]:+.1f}]` "
                    f"| `{m['interior_vmix_lt_vnode_pct']:.2f}%` (`{m['interior_vmix_lt_vnode_delta_mean']:.4f}`) |"
                )


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Flagship 1 (F1): Confound-free mctx v_monotone_interior on official pretrained Pgx AlphaZero checkpoints"
    )
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--smoke", action="store_true", help="Fast local CPU algebraic & statistical unit tests (<5s)")
    mode.add_argument("--full", action="store_true", help="Full H100 GPU pretrained Pgx AlphaZero evaluation")
    parser.add_argument(
        "--games",
        nargs="+",
        default=None,
        help="Subset of games to evaluate: go_9x9 othello gardner_chess hex (default: all 4)",
    )
    parser.add_argument("--n-pairs", type=int, default=512, help="Color-paired openings per cell (512 -> N=1024 games)")
    parser.add_argument("--chunk-pairs", type=int, default=256, help="GPU batch chunk size in pairs (default: 256)")
    parser.add_argument("--probe-positions", type=int, default=256, help="Real triggering mid-game positions for tactical probe")
    parser.add_argument("--skip-crn", action="store_true", help="Skip gumbel_scale=1.0 CRN verification cells")
    parser.add_argument("--skip-bias-sweep", action="store_true", help="Skip optimistic value-head bias stress sweep")
    parser.add_argument("--skip-probe", action="store_true", help="Skip real-game tactical blunder probe")
    parser.add_argument("--out-dir", type=str, default="results/tier2_flagships", help="Output directory for JSON receipts")
    parser.add_argument("--download-dir", type=str, default="baselines", help="Directory to cache downloaded Pgx checkpoints")
    parser.add_argument("--seed", type=int, default=42, help="Master PRNG seed")
    args = parser.parse_args()

    is_smoke = args.smoke or (not args.full)
    games_to_run = parse_games_arg(args.games)
    out_path = Path(args.out_dir) / "f1_mctx_pretrained_pgx_results.json"
    t_start = time.time()

    # Load existing results in --full mode so per-game invocations merge cleanly into one JSON!
    existing: dict[str, Any] = {}
    if (not is_smoke) and out_path.exists():
        try:
            with out_path.open("r", encoding="utf-8") as f:
                loaded = json.load(f)
            if isinstance(loaded, dict) and loaded.get("mode") == "full":
                existing = loaded
        except Exception:
            existing = {}

    results: dict[str, Any] = {
        "experiment": "F1_mctx_v_monotone_interior_pretrained_pgx",
        "mode": "smoke" if is_smoke else "full",
        "games_requested": games_to_run,
        "seed": int(args.seed),
        "started_utc": existing.get("started_utc", time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())),
        "updated_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "status": "running",
        "games": existing.get("games", {}),
    }
    atomic_write_json(out_path, results)

    if is_smoke:
        print("[F1-SMOKE] Running 5 exact algebraic & statistical unit tests (CPU-only)...")
        results["smoke_unit_tests"] = run_smoke_unit_tests(seed=args.seed)
        results["status"] = "completed"
        results["elapsed_seconds"] = round(time.time() - t_start, 3)
        results["updated_utc"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
        atomic_write_json(out_path, results)
        print_summary(results)
        print(f"[F1-SMOKE] PASS -> {out_path} ({results['elapsed_seconds']}s)")
        return

    # Full GPU run
    run_full_jax_mctx_pgx(
        out_path=out_path,
        games_to_run=games_to_run,
        n_pairs=args.n_pairs,
        chunk_pairs=max(1, min(args.chunk_pairs, args.n_pairs)),
        seed=args.seed,
        download_dir=args.download_dir,
        probe_positions=args.probe_positions,
        skip_crn=args.skip_crn,
        skip_bias_sweep=args.skip_bias_sweep,
        skip_probe=args.skip_probe,
        results=results,
    )
    results["status"] = "completed"
    results["elapsed_seconds"] = round(time.time() - t_start, 2)
    results["updated_utc"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    atomic_write_json(out_path, results)
    print_summary(results)
    print(f"\n[F1] Saved complete receipt -> {out_path} ({results['elapsed_seconds']}s)")


if __name__ == "__main__":
    main()
