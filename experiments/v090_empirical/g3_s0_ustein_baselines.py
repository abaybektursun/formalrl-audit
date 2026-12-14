#!/usr/bin/env python3
"""Wave A Track G3-S0: Head-to-Head U-Stein RL v2 vs Literature Shrinkage Baselines
+ Exact X3 Sample-Split Cost + E2_B7 Low-K / Low-tau Stress Test (CPU-only, $0.00).

Reuses the EXACT 4 Deep RL environments, SeparateActorCritic architecture, PPO loop,
AdamW hyperparameters, rollout budget (B=256, K=8, iters=140/160), and 5 seeds
([42, 43, 44, 45, 46]) from `run_f2_ustein_v2_deeprl.py` and `ustein_v2.py`
with ALL confounds eliminated:
  - Matched critic target `lam_v = 1.00` across ALL 8 primary arms (plus explicit
    secondary reference row `gae_std_lamv095` with `lam_v = 0.95` for standard PPO).
  - Faithful CRITIC-FREE implementations of Zeng et al. (`arXiv:2511.03710`, ICML 2026)
    and Han et al. (`arXiv:2602.05165`, EBPO) using causal discounted Monte Carlo
    returns-to-go `G_{t,i}` with zero neural critic distortion and zero temporal GAE bias.
  - Strictly independent per-fold advantage normalization in `ustein_v2_strict_split_crossfit`
    (Fold A normalized using ONLY Fold A mean/std; Fold B using ONLY Fold B mean/std),
    eliminating even `O(1/B)` cross-fold z-score coupling.

8 Primary Head-to-Head Deep RL Arms (all matched `lam_v = 1.00` / critic-free):
  1. `gae_lamv100`                    : Critic-matched PPO + GAE(lam_pi=0.95, lam_v=1.00)
  2. `mc`                             : Monte Carlo PPO (lam_pi=1.00, lam_v=1.00) with critic baseline
  3. `feng2019_euc_js`                : Matched-budget Euclidean single-stratum MC-vs-GAE adaptation
                                        of Feng et al. (ICLR 2019 sub.; originally shrank toward a
                                        historical/model prior), `lam_v = 1.00`
  4. `zeng2025_criticfree_js`         : Faithful critic-free Zeng et al. (arXiv:2511.03710, ICML 2026)
                                        cross-fitted James-Stein scalar return-baseline shrinkage on
                                        MC returns-to-go (`A = G - b_shrink`, zero neural critic, zero GAE)
  5. `ebpo2026_criticfree_welford`    : Faithful critic-free Han et al. (arXiv:2602.05165, EBPO)
                                        empirical-Bayes shrinkage of local group MC return baseline
                                        toward an exponentially decayed online Welford global prior
                                        (`A = G - b_EBPO`, zero neural critic, zero stale-iter drag)
  6. `ustein_v2_insample`             : Exact U-Stein RL v2 (`lam_v = 1.00`, cross-shard Welford U-stat
                                        + damped AdamW P^{-2} + 2 horizon strata, all K=8 shards)
  7. `ustein_v2_strict_split_holdout` : Exact X3 single hold-out (`lam_v = 1.00`, estimate weight on
                                        K-1=7 shards with floored variance trace Y >= tMin, apply
                                        strictly to 1 held-out independent shard Z)
  8. `ustein_v2_strict_split_crossfit`: Exact X3 2-fold cross-fit (`lam_v = 1.00`, K/2=4 shards estimate
                                        w_A with Y >= tMin applied strictly to Fold B; Fold B estimates
                                        w_B applied strictly to Fold A; INDEPENDENT per-fold z-score!)

1 Explicit Secondary Reference Arm:
  9. `gae_std_lamv095`                : Standard coupled PPO + GAE(lam_pi=0.95, lam_v=0.95)

Experiment 2: Direct Empirical E2_B7 Low-K / Low-tau Stress Test:
  - Exact discrete + Monte Carlo reproduction of Lean E2_B7 witness (X in {0,4} w.p. (1/4,3/4))
    reproducing 1899/361 = 5.260388 > 3.0 at K=2, plus unfloored est-tau = 5.625, swept across
    K in {2, 4, 8, 16} vs floored single-step and floored + EMA-stabilized U-Stein v2.
  - Low-tau arbitrary-K refutation regime (tau < 9*(1/4)^K), anisotropic Gaussian (kappa=1e4),
    and heavy-tailed Student-t (df=3, kappa=1e4) gradient shards across K in {2, 4, 8, 16}.
  - Exact Lean USteinRL Theorem 3 anisotropic metric separation check (123201/550).

Output receipt:
  experiments/v090_empirical/results/wave_a/g3_s0_ustein_baselines.json
"""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import json
import math
import multiprocessing
import os
from pathlib import Path
import sys
import time
import types
from typing import Any, Callable, Sequence

import mpmath
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

# Ensure sibling import of ustein_v2 and run_f2_ustein_v2_deeprl (even without scipy installed)
REPO_ROOT = Path(__file__).resolve().parents[2]
F2_DIR = REPO_ROOT / "experiments" / "cooperative_empirical" / "tier2_flagships"
if str(F2_DIR) not in sys.path:
    sys.path.insert(0, str(F2_DIR))

if "scipy" not in sys.modules:
    _scipy_stub = types.ModuleType("scipy")
    _scipy_stub.stats = types.ModuleType("scipy.stats")
    sys.modules["scipy"] = _scipy_stub
    sys.modules["scipy.stats"] = _scipy_stub.stats

from ustein_v2 import (  # noqa: E402
    StratumEMAState,
    StreamingWelfordUStein,
    USteinV2Controller,
    blend_advantages_unconfounded,
    build_horizon_strata_masks,
    compute_adamw_metric_stats,
    run_ustein_unit_tests,
)
from run_f2_ustein_v2_deeprl import (  # noqa: E402
    AnisotropicCurvatureControl,
    DelayedChainPOMDP,
    ENV_CLASSES,
    HighVarDenseT128,
    SeparateActorCritic,
    VelocityMaskedCartPoleDelayed,
    atomic_write_json,
    compute_gae_tensor,
)


PRIMARY_ARMS_G3_S0 = (
    "gae_lamv100",
    "mc",
    "feng2019_euc_js",
    "zeng2025_criticfree_js",
    "ebpo2026_criticfree_welford",
    "ustein_v2_insample",
    "ustein_v2_strict_split_holdout",
    "ustein_v2_strict_split_crossfit",
)
SECONDARY_REF_ARMS_G3_S0 = (
    "gae_std_lamv095",
)
ARMS_G3_S0 = PRIMARY_ARMS_G3_S0 + SECONDARY_REF_ARMS_G3_S0

T_MIN_FLOOR = 1e-4  # Strict X3 variance trace floor Y >= tMin > 0 in scale-stabilized P^{-2} units
EBPO_WELFORD_DECAY = 0.75  # Exponential decay per iter (effective window ~4 iters, zero stale-iter drag)

ARM_SPECS_G3_S0: dict[str, dict[str, Any]] = {
    "gae_lamv100": {
        "role": "primary",
        "lam_v": 1.00,
        "lam_pi": 0.95,
        "uses_critic": True,
        "description": "Critic-matched PPO with GAE(lam_pi=0.95) and unbiased MC critic targets (lam_v=1.00).",
    },
    "mc": {
        "role": "primary",
        "lam_v": 1.00,
        "lam_pi": 1.00,
        "uses_critic": True,
        "description": "Monte Carlo PPO (lam_pi=1.00, lam_v=1.00) with neural critic baseline V_phi.",
    },
    "feng2019_euc_js": {
        "role": "primary",
        "lam_v": 1.00,
        "lam_pi": "adaptive_euc_js",
        "uses_critic": True,
        "description": (
            "Matched-budget Euclidean single-stratum MC-vs-GAE adaptation of Feng et al. (ICLR 2019 sub., "
            "which originally shrank current policy gradients toward a historical/model prior); shrinks unbiased "
            "MC gradients toward biased GAE(0.95) gradients under Euclidean metric M=I with zero extra rollouts."
        ),
    },
    "zeng2025_criticfree_js": {
        "role": "primary",
        "lam_v": 1.00,
        "lam_pi": 1.00,
        "uses_critic": False,
        "description": (
            "Faithful critic-free Zeng et al. (arXiv:2511.03710, ICML 2026): computes causal discounted Monte "
            "Carlo returns-to-go G_{t,i} (zero temporal GAE bias, zero neural critic), partitions B trajectories "
            "into Q=16 disjoint groups of size G=B/Q, and shrinks each trajectory's within-group LOO empirical "
            "baseline toward the leave-one-group-out global batch mean via exact cross-fitted James-Stein weight "
            "lam_q = ((Q-1)/Q) * vbar_{-q} / (s_{-q} + vbar_{-q}) with s_{-q} = max(Var_{q'!=q}(mu_{q'}) - vbar_{-q}, 0), "
            "setting A_{t,i} = G_{t,i} - b_shrink."
        ),
    },
    "ebpo2026_criticfree_welford": {
        "role": "primary",
        "lam_v": 1.00,
        "lam_pi": 1.00,
        "uses_critic": False,
        "welford_decay": EBPO_WELFORD_DECAY,
        "description": (
            "Faithful critic-free Han et al. (arXiv:2602.05165, EBPO): computes causal discounted Monte Carlo "
            "returns-to-go G_{t,i} (zero temporal GAE bias, zero neural critic), partitions B trajectories into "
            "Q=16 disjoint groups of size G=B/Q, maintains a per-timestep exponentially decayed online Welford "
            "global prior (decay=0.75, effective window ~4 iterations to prevent stale-iteration drag under "
            "non-stationary policy improvement), and shrinks local group return mean mu_q toward mu_glob via "
            "S_q = (sigma2_q / G) / (sigma2_q / G + tau2_glob), setting A_{t,i} = G_{t,i} - b_EBPO."
        ),
    },
    "ustein_v2_insample": {
        "role": "primary",
        "lam_v": 1.00,
        "lam_pi": "adaptive_ustein_v2_damp_p2_2str",
        "uses_critic": True,
        "description": (
            "Exact U-Stein RL v2 (lam_v=1.00, cross-shard streaming Welford U-statistics, damped AdamW P^{-2} "
            "metric, 2 horizon strata early [0, 0.15T) + late [0.15T, T), all K=8 shards)."
        ),
    },
    "ustein_v2_strict_split_holdout": {
        "role": "primary",
        "lam_v": 1.00,
        "lam_pi": "adaptive_ustein_v2_x3_holdout",
        "uses_critic": True,
        "description": (
            "Exact Lean X3 single hold-out (lam_v=1.00): estimates weights strictly on K-1=7 shards with floored "
            "variance trace Y >= tMin=1e-4 and applies strictly to 1 held-out independent shard Z."
        ),
    },
    "ustein_v2_strict_split_crossfit": {
        "role": "primary",
        "lam_v": 1.00,
        "lam_pi": "adaptive_ustein_v2_x3_crossfit_indep_norm",
        "uses_critic": True,
        "description": (
            "Exact Lean X3 2-fold cross-fit (lam_v=1.00): Fold A (K/2=4 shards) estimates w_A with Y >= tMin=1e-4 "
            "applied strictly to Fold B, and Fold B estimates w_B applied strictly to Fold A, with strictly "
            "INDEPENDENT per-fold advantage normalization (Fold A normalized by Fold A mean/std ONLY; Fold B by "
            "Fold B mean/std ONLY -> zero O(1/B) cross-fold z-score coupling)."
        ),
    },
    "gae_std_lamv095": {
        "role": "secondary_reference",
        "lam_v": 0.95,
        "lam_pi": 0.95,
        "uses_critic": True,
        "description": (
            "Explicit secondary reference row: standard coupled PPO + GAE(lam_pi=0.95, lam_v=0.95), retained "
            "alongside critic-matched gae_lamv100 so readers see BOTH standard PPO and critic-matched PPO."
        ),
    },
}


# =============================================================================
# 1. Exact Statistical Tests (Zero scipy dependency: mpmath Student-t + Exact Wilcoxon)
# =============================================================================


def exact_paired_ttest(x: Sequence[float], y: Sequence[float]) -> dict[str, float]:
    """Exact two-sided paired Student t-test using mpmath regularized incomplete beta."""
    xa = np.asarray(x, dtype=np.float64)
    ya = np.asarray(y, dtype=np.float64)
    diff = xa - ya
    n = int(len(diff))
    mean_diff = float(np.mean(diff))
    if n < 2:
        return {"mean_diff": round(mean_diff, 4), "se_diff": 0.0, "t_stat": 0.0, "p_value": 1.0, "n": n}
    sd = float(np.std(diff, ddof=1))
    se = sd / math.sqrt(n)
    if sd <= 1e-14:
        if abs(mean_diff) <= 1e-14:
            return {"mean_diff": round(mean_diff, 4), "se_diff": 0.0, "t_stat": 0.0, "p_value": 1.0, "n": n}
        t_val = math.copysign(1e6, mean_diff)
        return {"mean_diff": round(mean_diff, 4), "se_diff": 0.0, "t_stat": t_val, "p_value": 0.0, "n": n}
    t_stat = mean_diff / se
    df = float(n - 1)
    bx = df / (df + t_stat * t_stat)
    p_val = float(mpmath.betainc(df / 2.0, 0.5, 0.0, bx, regularized=True))
    p_val = max(0.0, min(1.0, p_val))
    return {
        "mean_diff": round(mean_diff, 4),
        "se_diff": round(se, 4),
        "t_stat": round(t_stat, 4),
        "p_value": round(p_val, 6),
        "n": n,
    }


def exact_wilcoxon_signed_rank(x: Sequence[float], y: Sequence[float]) -> dict[str, Any]:
    """Exact two-sided Wilcoxon signed-rank test via complete 2^m enumeration (m <= 20)."""
    xa = np.asarray(x, dtype=np.float64)
    ya = np.asarray(y, dtype=np.float64)
    diff = xa - ya
    nz = diff[np.abs(diff) > 1e-15]
    m = int(len(nz))
    if m == 0:
        return {"W_plus": 0.0, "W_minus": 0.0, "W_stat": 0.0, "p_value": 1.0, "m_nonzero": 0, "all_positive": False}

    abs_nz = np.abs(nz)
    order = np.argsort(abs_nz, kind="mergesort")
    ranks = np.zeros(m, dtype=np.float64)
    i = 0
    while i < m:
        j = i
        while j + 1 < m and abs(abs_nz[order[j + 1]] - abs_nz[order[i]]) <= 1e-15:
            j += 1
        avg_rank = 0.5 * ((i + 1) + (j + 1))
        for k in range(i, j + 1):
            ranks[order[k]] = avg_rank
        i = j + 1

    w_plus = float(np.sum(ranks[nz > 0]))
    w_minus = float(np.sum(ranks[nz < 0]))
    w_stat = min(w_plus, w_minus)

    # Exact enumeration of all 2^m sign assignments
    if m <= 20:
        le_count = 0
        total = 1 << m
        for mask in range(total):
            s = 0.0
            for bit in range(m):
                if (mask >> bit) & 1:
                    s += ranks[bit]
            if s <= w_stat + 1e-12:
                le_count += 1
        p_val = min(1.0, 2.0 * le_count / float(total))
    else:
        mu = m * (m + 1) / 4.0
        sigma = math.sqrt(m * (m + 1) * (2 * m + 1) / 24.0)
        z = abs(w_stat - mu) / max(sigma, 1e-12)
        p_val = float(mpmath.erfc(z / math.sqrt(2.0)))

    return {
        "W_plus": round(w_plus, 3),
        "W_minus": round(w_minus, 3),
        "W_stat": round(w_stat, 3),
        "p_value": round(p_val, 6),
        "m_nonzero": m,
        "all_positive": bool(np.all(nz > 0)),
    }


# =============================================================================
# 2. Literature Baselines & Exact X3 Floored Sample-Split Controller
# =============================================================================


def compute_mc_returns(rewards: torch.Tensor, dones: torch.Tensor, gamma: float) -> torch.Tensor:
    """Exact discounted Monte Carlo return-to-go G_{t,b} for [T, B] rollouts."""
    T, B = rewards.shape
    ret = torch.zeros_like(rewards)
    running = torch.zeros(B, device=rewards.device, dtype=rewards.dtype)
    for t in range(T - 1, -1, -1):
        not_done = 1.0 - dones[t]
        running = rewards[t] + gamma * not_done * running
        ret[t] = running
    return ret


def zeng2025_criticfree_js_advantage(
    ret_mc_t: torch.Tensor,   # [T, B] causal discounted MC returns-to-go G_{t,i}
    n_groups: int = 16,
) -> tuple[torch.Tensor, float]:
    """Faithful critic-free Zeng et al. (arXiv:2511.03710, ICML 2026) cross-fitted James-Stein
    scalar return-baseline shrinkage.

    ZERO neural critic V_phi and ZERO temporal GAE bootstrapping!
    At each timestep t:
      - Partition the B i.i.d. trajectories into Q disjoint groups of size G = B // Q.
      - Within each group q, compute:
          mu_q       = mean_{j in q}(G_{t,j})
          mu_{q,-i}  = (G * mu_q - G_{t,i}) / (G - 1)   (strict within-group LOO baseline)
          v_q        = Var_{j in q}(G_{t,j}) / G        (sampling variance of group mean)
      - Cross-fitted across all OTHER groups q' != q (strictly independent of group q!):
          mbar_{-q}  = mean_{q' != q}(mu_{q'})
          vbar_{-q}  = mean_{q' != q}(v_{q'})
          s_{-q}     = max(UnbiasedVar_{q' != q}(mu_{q'}) - vbar_{-q}, 0)
          lam_q      = ((Q - 1) / Q) * vbar_{-q} / (s_{-q} + vbar_{-q})
      - Strictly unbiased shrunk scalar baseline & critic-free advantage:
          b^{Zeng}_{t,q,i} = (1 - lam_q) * mu_{q,-i} + lam_q * mbar_{-q}
          A^{Zeng}_{t,i}   = G_{t,i} - b^{Zeng}_{t,q,i}.
    """
    T, B = ret_mc_t.shape
    Q = min(n_groups, max(3, B // 2))
    while Q > 3 and (B % Q != 0 or (B // Q) < 2):
        Q -= 1
    G = B // Q
    assert Q * G == B and G >= 2 and Q >= 3, f"Need B={B} divisible into Q>=3 groups of G>=2 (got Q={Q}, G={G})"

    eps = 1e-12
    with torch.no_grad():
        r_grp = ret_mc_t.to(dtype=torch.float64).view(T, Q, G)      # [T, Q, G]
        sum_q = r_grp.sum(dim=2, keepdim=True)                      # [T, Q, 1]
        mu_q = sum_q.squeeze(2) / float(G)                          # [T, Q]
        loo_qg = (sum_q - r_grp) / float(G - 1)                     # [T, Q, G]
        v_q = r_grp.var(dim=2, unbiased=True) / float(G)            # [T, Q]

        nb = float(Q - 1)
        sum_mu = mu_q.sum(dim=1, keepdim=True)                      # [T, 1]
        mean_all = sum_mu / float(Q)                                # [T, 1]
        mbar_excl = (sum_mu - mu_q) / nb                            # [T, Q]

        # Cancellation-free exact leave-one-group-out sum of squared deviations:
        #   sum_{q' != q} (mu_{q'} - mbar_{-q})^2 = sum_j (mu_j - mean_all)^2 - (Q/(Q-1)) * (mu_q - mean_all)^2
        ss_all = ((mu_q - mean_all) ** 2).sum(dim=1, keepdim=True)
        ss_excl = (ss_all - (float(Q) / nb) * ((mu_q - mean_all) ** 2)).clamp_min(0.0)
        var_mu_excl = ss_excl / float(Q - 2)                        # [T, Q]

        vbar_excl = (v_q.sum(dim=1, keepdim=True) - v_q) / nb       # [T, Q]
        s_excl = (var_mu_excl - vbar_excl).clamp_min(0.0)           # [T, Q]
        denom = s_excl + vbar_excl
        lam_q = torch.where(
            denom > eps,
            (nb / float(Q)) * (vbar_excl / (denom + eps)),
            torch.zeros_like(denom),
        ).clamp(0.0, 1.0)                                           # [T, Q]

        b_shrink = (1.0 - lam_q.unsqueeze(2)) * loo_qg + lam_q.unsqueeze(2) * mbar_excl.unsqueeze(2)
        adv_zeng = (r_grp - b_shrink).reshape(T, B).to(dtype=ret_mc_t.dtype)
        mean_lam = float(lam_q.mean().item())

    return adv_zeng, mean_lam


class EBPOCriticFreeWelfordPrior:
    """Faithful critic-free Han et al. (arXiv:2602.05165, EBPO) empirical-Bayes shrinkage
    of local group return baselines toward an exponentially decayed online Welford global prior.

    ZERO neural critic V_phi and ZERO temporal GAE bootstrapping!
    Maintains per-timestep exponentially decayed parallel Welford sufficient statistics
    `(weights, means, m2s)` with retention factor `decay` (default 0.75 => effective window ~4 iters,
    preventing stale-iteration drag under non-stationary policy improvement):
      - Partition B trajectories into Q disjoint groups of size G = B // Q.
      - Update decayed Welford global prior `(mu_glob_t, tau2_glob_t)` via exact parallel merge
        with current batch's Q empirical group MC return means `mu_{t,q}`.
      - Empirical-Bayes shrinkage weight:
          S_{t,q}     = (sigma2_{t,q} / G) / (sigma2_{t,q} / G + tau2_glob_t + eps)
          b^{EBPO}_{t,q} = (1 - S_{t,q}) * mu_{t,q} + S_{t,q} * mu_glob_t
          A^{EBPO}_{t,i} = G_{t,i} - b^{EBPO}_{t,q}.
    """

    def __init__(self, horizon: int, n_groups: int = 16, decay: float = EBPO_WELFORD_DECAY) -> None:
        self.T = horizon
        self.n_groups = n_groups
        self.decay = float(decay)
        self.weights = np.zeros(horizon, dtype=np.float64)
        self.means = np.zeros(horizon, dtype=np.float64)
        self.m2s = np.zeros(horizon, dtype=np.float64)

    def compute_advantage(
        self,
        ret_mc_t: torch.Tensor,  # [T, B] causal discounted MC returns-to-go G_{t,i}
    ) -> tuple[torch.Tensor, float]:
        T, B = ret_mc_t.shape
        Q = min(self.n_groups, max(2, B // 2))
        while Q > 2 and (B % Q != 0 or (B // Q) < 2):
            Q -= 1
        G = B // Q
        assert Q * G == B and G >= 2, f"Need B={B} divisible into Q>=2 groups of G>=2 (got Q={Q}, G={G})"

        eps = 1e-12
        with torch.no_grad():
            r_grp = ret_mc_t.to(dtype=torch.float64).view(T, Q, G)      # [T, Q, G]
            mu_q = r_grp.mean(dim=2)                                    # [T, Q]
            within_var_q = r_grp.var(dim=2, unbiased=True)              # [T, Q]

            # Exact exponentially decayed parallel Welford merge (Chan-Golub-LeVeque) per timestep t
            mu_np = mu_q.detach().cpu().numpy()                         # [T, Q]
            batch_mean = mu_np.mean(axis=1)                             # [T]
            batch_m2 = ((mu_np - batch_mean[:, None]) ** 2).sum(axis=1) # [T]

            w_prev = self.decay * self.weights
            m2_prev = self.decay * self.m2s
            q_f = float(Q)
            w_new = w_prev + q_f
            delta = batch_mean - self.means
            has_prev = w_prev > 0.0
            mean_new = np.where(has_prev, self.means + delta * (q_f / w_new), batch_mean)
            m2_new = np.where(
                has_prev,
                m2_prev + batch_m2 + (delta * delta) * (w_prev * q_f / w_new),
                batch_m2,
            )
            self.weights = w_new
            self.means = mean_new
            self.m2s = m2_new

            tau2_glob = np.maximum(m2_new / np.maximum(w_new - 1.0, 1.0), eps)
            mu_glob_t = torch.from_numpy(mean_new).to(device=ret_mc_t.device, dtype=torch.float64)
            tau2_glob_t = torch.from_numpy(tau2_glob).to(device=ret_mc_t.device, dtype=torch.float64)

            s_g = within_var_q / float(G)                               # [T, Q]
            s_weight = (s_g / (s_g + tau2_glob_t.unsqueeze(1) + eps)).clamp(0.0, 1.0)
            b_ebpo = (1.0 - s_weight) * mu_q + s_weight * mu_glob_t.unsqueeze(1)
            adv_ebpo = (r_grp - b_ebpo.unsqueeze(2)).reshape(T, B).to(dtype=ret_mc_t.dtype)
            mean_s = float(s_weight.mean().item())

        return adv_ebpo, mean_s


class Feng2019EuclideanJSController:
    """Feng et al. (ICLR 2019 sub.): Euclidean James-Stein policy gradient shrinkage.

    Combines unbiased MC gradient r_k with biased GAE gradient e_k = r_k + d_k on a
    SINGLE global stratum in the EUCLIDEAN metric M = I (no AdamW P^{-2}, no horizon
    stratification, no cross-iteration EMA, no U12 alignment zGate):
      w_Feng = clip( ((d - 2) / d) * max(-C / K, 0) / max(S_dd, V_delta / K, eps), 0, 1 ).
    """

    def __init__(self, params: Sequence[nn.Parameter]) -> None:
        self.params = list(params)
        self.total_dim = sum(int(p.numel()) for p in self.params)
        self.welford = StreamingWelfordUStein(self.params)

    def compute_weight(
        self,
        num_shards: int,
        shard_losses_fn: Callable[[int], tuple[torch.Tensor, torch.Tensor]],
    ) -> dict[str, float]:
        metric_stats = compute_adamw_metric_stats(self.params, None, metric_mode="euclidean")
        self.welford.reset()
        for p in self.params:
            p.grad = None
        for k in range(num_shards):
            loss_ref, loss_delta = shard_losses_fn(k)
            loss_ref.backward(retain_graph=True)
            self.welford.capture_ref_grads_and_zero()
            loss_delta.backward(retain_graph=False)
            self.welford.accumulate_shard_from_delta_grads(None, metric_stats)
        raw = self.welford.finalize(None, metric_stats)

        K_f = float(raw["K"])
        dim_factor = max(float(self.total_dim - 2) / float(max(self.total_dim, 1)), 0.0)
        num = dim_factor * max(-float(raw["C"]) / K_f, 0.0)
        den = max(float(raw["S_dd"]), float(raw["V_delta"]) / K_f, 1e-30)
        w = float(max(0.0, min(1.0, num / den)))
        return {
            "w": w,
            "raw_C": float(raw["C"]),
            "raw_S_dd": float(raw["S_dd"]),
            "raw_V_delta": float(raw["V_delta"]),
            "raw_B2": float(raw["B2"]),
            "raw_U12": float(raw["U12"]),
        }


class FlooredX3StratumEMAState(StratumEMAState):
    """Exact X3 variant of StratumEMAState enforcing strict variance trace floor Y >= tMin > 0
    and explicit K_apply scaling matching the held-out base estimator Z's shard count."""

    def update_and_weight_x3(
        self,
        stats: dict[str, float],
        *,
        metric_active: bool,
        k_apply: int,
        t_min: float = T_MIN_FLOOR,
        alpha_ema: float = 0.35,
        n_eff: int = 10,
        z_B: float = 1.5,
        z_U: float = 1.5,
    ) -> dict[str, float]:
        # Enforce strict pointwise variance trace floor Y >= tMin > 0 (Lean X3 hypothesis `hfloor`)
        stats_floored = dict(stats)
        stats_floored["V_delta"] = max(float(stats["V_delta"]), t_min)
        # Re-use exact 6-float EMA state update, then compute weight at exact K_apply with tMin floor
        stats_floored["K"] = float(k_apply)
        out = super().update_and_weight(
            stats_floored,
            metric_active=metric_active,
            alpha_ema=alpha_ema,
            n_eff=n_eff,
            z_B=z_B,
            z_U=z_U,
        )
        # Double-check strict floor on EMA variance trace in denominator
        bar_vd_floored = max(self.bar_Vd, t_min)
        num = max(-self.bar_C, 0.0)
        den = bar_vd_floored + float(k_apply) * out["B2_sig"]
        w_js = float(max(0.0, min(1.0, num / max(den, 1e-30))))
        w_final = float(max(0.0, min(1.0, w_js * out["z_gate"])))
        out["w_js"] = w_js
        out["w"] = w_final
        out["bar_Vd_floored"] = bar_vd_floored
        return out


class USteinV2StrictSplitController:
    """Exact X3 sample-split U-Stein RL v2 controller with strict variance trace floor Y >= tMin.

    Operates on an explicit list of estimation shard indices `est_shard_indices` (STRICTLY disjoint
    from the held-out application shard(s) Z) and computes weights scaled for `k_apply` held-out shards.
    """

    def __init__(
        self,
        params: Sequence[nn.Parameter],
        *,
        metric_mode: str = "damp_p2",
        t_min: float = T_MIN_FLOOR,
        alpha_ema: float = 0.35,
        n_eff: int = 10,
        z_B: float = 1.5,
        z_U: float = 1.5,
    ) -> None:
        self.params = list(params)
        self.metric_mode = metric_mode
        self.t_min = t_min
        self.alpha_ema = alpha_ema
        self.n_eff = n_eff
        self.z_B = z_B
        self.z_U = z_U
        self.welford = StreamingWelfordUStein(self.params)
        self.strata: dict[str, FlooredX3StratumEMAState] = {
            "early": FlooredX3StratumEMAState(),
            "late": FlooredX3StratumEMAState(),
        }

    def update_stratum_on_shards(
        self,
        stratum_name: str,
        est_shard_indices: Sequence[int],
        k_apply: int,
        shard_losses_fn: Callable[[int], tuple[torch.Tensor, torch.Tensor]],
        optimizer: torch.optim.Optimizer | None,
    ) -> dict[str, float]:
        metric_stats = compute_adamw_metric_stats(self.params, optimizer, metric_mode=self.metric_mode)
        self.welford.reset()
        for p in self.params:
            p.grad = None
        for k_idx in est_shard_indices:
            loss_ref, loss_delta = shard_losses_fn(k_idx)
            loss_ref.backward(retain_graph=True)
            self.welford.capture_ref_grads_and_zero()
            loss_delta.backward(retain_graph=False)
            self.welford.accumulate_shard_from_delta_grads(optimizer, metric_stats)
        raw_stats = self.welford.finalize(optimizer, metric_stats)
        out = self.strata[stratum_name].update_and_weight_x3(
            raw_stats,
            metric_active=bool(metric_stats["has_state"]),
            k_apply=k_apply,
            t_min=self.t_min,
            alpha_ema=self.alpha_ema,
            n_eff=self.n_eff,
            z_B=self.z_B,
            z_U=self.z_U,
        )
        return out


# =============================================================================
# 3. Unified Deep RL PPO Trainer (Zero Confounds Across All 8 Arms)
# =============================================================================


def train_g3_s0_arm(
    env_cls: type,
    arm: str,
    seed: int,
    *,
    n_iters: int,
    batch_size: int = 256,
    K_shards: int = 8,
    gamma: float = 0.99,
    gae_lam: float = 0.95,
    ppo_epochs: int = 3,
    clip_eps: float = 0.2,
    lr_actor: float = 2.5e-3,
    lr_critic: float = 3.0e-3,
    t_min: float = T_MIN_FLOOR,
) -> dict[str, Any]:
    device = torch.device("cpu")
    torch.manual_seed(seed)
    np.random.seed(seed)

    env = env_cls(batch_size=batch_size, device=device, seed=seed)
    model = SeparateActorCritic(
        env.actor_obs_dim,
        env.critic_obs_dim,
        env.num_actions,
        hidden=64,
        anisotropic_hi_dims=getattr(env_cls, "anisotropic_hi_dims", 0),
        anisotropic_scale=getattr(env_cls, "anisotropic_scale", 1.0),
    ).to(device)
    actor_params = list(model.actor.parameters())
    critic_params = list(model.critic.parameters())

    a_opt = torch.optim.AdamW(actor_params, lr=lr_actor, weight_decay=0.0)
    c_opt = torch.optim.AdamW(critic_params, lr=lr_critic, weight_decay=0.0)

    T = env.horizon
    assert batch_size % K_shards == 0
    shard_b = batch_size // K_shards
    assert K_shards >= 4 and K_shards % 2 == 0
    half_k = K_shards // 2
    half_b = half_k * shard_b

    # Arm-specific controllers (ALL primary arms match lam_v = 1.00 or are critic-free!)
    ustein_insample: USteinV2Controller | None = None
    feng_ctrl: Feng2019EuclideanJSController | None = None
    ebpo_prior: EBPOCriticFreeWelfordPrior | None = None
    x3_holdout: USteinV2StrictSplitController | None = None
    x3_cf_a: USteinV2StrictSplitController | None = None
    x3_cf_b: USteinV2StrictSplitController | None = None

    uses_critic = True
    if arm == "gae_lamv100":
        lam_v = 1.00
    elif arm == "gae_std_lamv095":
        lam_v = gae_lam
    elif arm == "mc":
        lam_v = 1.00
    elif arm == "feng2019_euc_js":
        lam_v = 1.00
        feng_ctrl = Feng2019EuclideanJSController(actor_params)
    elif arm == "zeng2025_criticfree_js":
        lam_v = 1.00
        uses_critic = False
    elif arm == "ebpo2026_criticfree_welford":
        lam_v = 1.00
        uses_critic = False
        ebpo_prior = EBPOCriticFreeWelfordPrior(horizon=T, n_groups=16, decay=EBPO_WELFORD_DECAY)
    elif arm == "ustein_v2_insample":
        lam_v = 1.00
        ustein_insample = USteinV2Controller(
            actor_params, metric_mode="damp_p2", n_strata=2, early_frac=0.15, K=K_shards
        )
    elif arm == "ustein_v2_strict_split_holdout":
        lam_v = 1.00
        x3_holdout = USteinV2StrictSplitController(actor_params, metric_mode="damp_p2", t_min=t_min)
    elif arm == "ustein_v2_strict_split_crossfit":
        lam_v = 1.00
        x3_cf_a = USteinV2StrictSplitController(actor_params, metric_mode="damp_p2", t_min=t_min)
        x3_cf_b = USteinV2StrictSplitController(actor_params, metric_mode="damp_p2", t_min=t_min)
    else:
        raise ValueError(f"Unknown arm: {arm}")

    active_mask_tb = torch.ones((T, batch_size), device=device, dtype=torch.float32)
    early_mask_tb, late_mask_tb = build_horizon_strata_masks(active_mask_tb, early_frac=0.15, time_dim=0)

    clean_returns: list[float] = []
    w_early_trace: list[float] = []
    w_late_trace: list[float] = []
    aux_shrink_trace: list[float] = []

    for _it in range(1, n_iters + 1):
        oa, oc = env.reset()
        oa_l, oc_l, act_l, logp_l, val_l, rew_l, rclean_l, done_l = [], [], [], [], [], [], [], []
        with torch.no_grad():
            for _t in range(T):
                logits = model.actor_logits(oa)
                dist = torch.distributions.Categorical(logits=logits)
                act = dist.sample()
                lp = dist.log_prob(act)
                val = model.critic_value(oc)
                noa, noc, rew_obs, rew_clean, done = env.step(act)
                oa_l.append(oa)
                oc_l.append(oc)
                act_l.append(act)
                logp_l.append(lp)
                val_l.append(val)
                rew_l.append(rew_obs)
                rclean_l.append(rew_clean)
                done_l.append(done)
                oa, oc = noa, noc

        oa_t = torch.stack(oa_l)          # [T, B, Da]
        oc_t = torch.stack(oc_l)          # [T, B, Dc]
        act_t = torch.stack(act_l)        # [T, B]
        old_lp_t = torch.stack(logp_l)    # [T, B]
        val_t = torch.stack(val_l)        # [T, B]
        rew_t = torch.stack(rew_l)        # [T, B]
        rclean_t = torch.stack(rclean_l)  # [T, B]
        done_t = torch.stack(done_l)      # [T, B]

        clean_returns.append(round(float(rclean_t.sum(dim=0).mean().item()), 4))

        adv_gae_raw, _ = compute_gae_tensor(rew_t, val_t, done_t, gamma=gamma, lam=gae_lam)
        adv_mc_raw, _ = compute_gae_tensor(rew_t, val_t, done_t, gamma=gamma, lam=1.0)
        _, ret_v = compute_gae_tensor(rew_t, val_t, done_t, gamma=gamma, lam=lam_v)

        # Helper to evaluate shard k's (L_ref, L_delta) with constant per-shard token denominator
        def _make_shard_losses_fn(stratum_mask: torch.Tensor):
            adv_delta_raw = adv_gae_raw - adv_mc_raw
            denom_per_shard = max(float(stratum_mask.sum().item()) / float(K_shards), 1.0)

            def _fn(k_idx: int) -> tuple[torch.Tensor, torch.Tensor]:
                sl = slice(k_idx * shard_b, (k_idx + 1) * shard_b)
                oa_k = oa_t[:, sl].reshape(-1, env.actor_obs_dim)
                ac_k = act_t[:, sl].reshape(-1)
                mk = stratum_mask[:, sl].reshape(-1)
                amc_k = adv_mc_raw[:, sl].reshape(-1).detach()
                ad_k = adv_delta_raw[:, sl].reshape(-1).detach()

                logits_k = model.actor_logits(oa_k)
                lp_k = F.log_softmax(logits_k, dim=-1).gather(-1, ac_k.unsqueeze(-1)).squeeze(-1)
                loss_ref = -(lp_k * mk * amc_k).sum() / denom_per_shard
                loss_delta = -(lp_k * mk * ad_k).sum() / denom_per_shard
                return loss_ref, loss_delta

            return _fn

        # By default actor updates on full batch [0..B); overridden ONLY for strict single hold-out!
        actor_batch_slice = slice(0, batch_size)

        if arm in ("gae_lamv100", "gae_std_lamv095"):
            adv_norm_tb = (adv_gae_raw - adv_gae_raw.mean()) / (adv_gae_raw.std(unbiased=False) + 1e-6)
            w_early_trace.append(1.0)
            w_late_trace.append(1.0)
        elif arm == "mc":
            adv_norm_tb = (adv_mc_raw - adv_mc_raw.mean()) / (adv_mc_raw.std(unbiased=False) + 1e-6)
            w_early_trace.append(0.0)
            w_late_trace.append(0.0)
        elif arm == "feng2019_euc_js":
            assert feng_ctrl is not None
            st_f = feng_ctrl.compute_weight(K_shards, _make_shard_losses_fn(active_mask_tb))
            w_f = st_f["w"]
            w_early_trace.append(round(w_f, 4))
            w_late_trace.append(round(w_f, 4))
            _, adv_norm_tb = blend_advantages_unconfounded(
                adv_mc_raw, adv_gae_raw, active_mask_tb, w_early=w_f, w_late=w_f
            )
        elif arm == "zeng2025_criticfree_js":
            ret_mc_t = compute_mc_returns(rew_t, done_t, gamma=gamma)
            adv_zeng, mean_lam = zeng2025_criticfree_js_advantage(ret_mc_t, n_groups=16)
            adv_norm_tb = (adv_zeng - adv_zeng.mean()) / (adv_zeng.std(unbiased=False) + 1e-6)
            w_early_trace.append(0.0)
            w_late_trace.append(0.0)
            aux_shrink_trace.append(round(mean_lam, 4))
        elif arm == "ebpo2026_criticfree_welford":
            assert ebpo_prior is not None
            ret_mc_t = compute_mc_returns(rew_t, done_t, gamma=gamma)
            adv_ebpo, mean_s = ebpo_prior.compute_advantage(ret_mc_t)
            adv_norm_tb = (adv_ebpo - adv_ebpo.mean()) / (adv_ebpo.std(unbiased=False) + 1e-6)
            w_early_trace.append(0.0)
            w_late_trace.append(0.0)
            aux_shrink_trace.append(round(mean_s, 4))
        elif arm == "ustein_v2_insample":
            assert ustein_insample is not None
            st_e = ustein_insample.update_stratum("early", K_shards, _make_shard_losses_fn(early_mask_tb), a_opt)
            st_l = ustein_insample.update_stratum("late", K_shards, _make_shard_losses_fn(late_mask_tb), a_opt)
            w_e, w_l = st_e["w"], st_l["w"]
            w_early_trace.append(round(w_e, 4))
            w_late_trace.append(round(w_l, 4))
            _, adv_norm_tb = blend_advantages_unconfounded(
                adv_mc_raw,
                adv_gae_raw,
                active_mask_tb,
                w_early=w_e,
                w_late=w_l,
                early_mask=early_mask_tb,
                late_mask=late_mask_tb,
            )
        elif arm == "ustein_v2_strict_split_holdout":
            assert x3_holdout is not None
            # Exact X3 single hold-out: estimate weight strictly on shards 0..(K-2), apply strictly to shard K-1!
            est_idx = list(range(K_shards - 1))
            st_e = x3_holdout.update_stratum_on_shards(
                "early", est_idx, k_apply=1, shard_losses_fn=_make_shard_losses_fn(early_mask_tb), optimizer=a_opt
            )
            st_l = x3_holdout.update_stratum_on_shards(
                "late", est_idx, k_apply=1, shard_losses_fn=_make_shard_losses_fn(late_mask_tb), optimizer=a_opt
            )
            w_e, w_l = st_e["w"], st_l["w"]
            w_early_trace.append(round(w_e, 4))
            w_late_trace.append(round(w_l, 4))

            # Apply strictly to the 1 held-out independent shard Z = shard (K - 1)
            hold_sl = slice((K_shards - 1) * shard_b, batch_size)
            actor_batch_slice = hold_sl
            _, adv_hold_norm = blend_advantages_unconfounded(
                adv_mc_raw[:, hold_sl],
                adv_gae_raw[:, hold_sl],
                active_mask_tb[:, hold_sl],
                w_early=w_e,
                w_late=w_l,
                early_mask=early_mask_tb[:, hold_sl],
                late_mask=late_mask_tb[:, hold_sl],
            )
            adv_norm_tb = torch.zeros_like(adv_mc_raw)
            adv_norm_tb[:, hold_sl] = adv_hold_norm
        elif arm == "ustein_v2_strict_split_crossfit":
            assert x3_cf_a is not None and x3_cf_b is not None
            # Exact X3 2-fold cross-fit: Fold A (0..K/2-1) -> applies to Fold B (K/2..K-1) and vice versa!
            fold_a_idx = list(range(0, half_k))
            fold_b_idx = list(range(half_k, K_shards))

            fn_e = _make_shard_losses_fn(early_mask_tb)
            fn_l = _make_shard_losses_fn(late_mask_tb)

            st_e_a = x3_cf_a.update_stratum_on_shards("early", fold_a_idx, k_apply=half_k, shard_losses_fn=fn_e, optimizer=a_opt)
            st_l_a = x3_cf_a.update_stratum_on_shards("late", fold_a_idx, k_apply=half_k, shard_losses_fn=fn_l, optimizer=a_opt)

            st_e_b = x3_cf_b.update_stratum_on_shards("early", fold_b_idx, k_apply=half_k, shard_losses_fn=fn_e, optimizer=a_opt)
            st_l_b = x3_cf_b.update_stratum_on_shards("late", fold_b_idx, k_apply=half_k, shard_losses_fn=fn_l, optimizer=a_opt)

            w_e_a, w_l_a = st_e_a["w"], st_l_a["w"]
            w_e_b, w_l_b = st_e_b["w"], st_l_b["w"]
            w_early_trace.append(round(0.5 * (w_e_a + w_e_b), 4))
            w_late_trace.append(round(0.5 * (w_l_a + w_l_b), 4))

            # Apply Fold B's weights strictly to Fold A, and Fold A's weights strictly to Fold B,
            # with INDEPENDENT per-fold advantage normalization (zero O(1/B) cross-fold z-score coupling!).
            sl_a = slice(0, half_b)
            sl_b = slice(half_b, batch_size)
            _, adv_norm_a = blend_advantages_unconfounded(
                adv_mc_raw[:, sl_a],
                adv_gae_raw[:, sl_a],
                active_mask_tb[:, sl_a],
                w_early=w_e_b,
                w_late=w_l_b,
                early_mask=early_mask_tb[:, sl_a],
                late_mask=late_mask_tb[:, sl_a],
            )
            _, adv_norm_b = blend_advantages_unconfounded(
                adv_mc_raw[:, sl_b],
                adv_gae_raw[:, sl_b],
                active_mask_tb[:, sl_b],
                w_early=w_e_a,
                w_late=w_l_a,
                early_mask=early_mask_tb[:, sl_b],
                late_mask=late_mask_tb[:, sl_b],
            )
            adv_norm_tb = torch.cat([adv_norm_a, adv_norm_b], dim=1)

        # PPO actor updates (strictly on `actor_batch_slice`; full batch for all except single hold-out!)
        oa_f = oa_t[:, actor_batch_slice].reshape(-1, env.actor_obs_dim)
        act_f = act_t[:, actor_batch_slice].reshape(-1)
        old_lp_f = old_lp_t[:, actor_batch_slice].reshape(-1)
        adv_f = adv_norm_tb[:, actor_batch_slice].reshape(-1).detach()

        # Critic trains on full batch ONLY for critic-using arms (skipped for critic-free Zeng/EBPO!)
        if uses_critic:
            oc_f = oc_t.reshape(-1, env.critic_obs_dim)
            ret_f = ret_v.reshape(-1).detach()

        for _ep in range(ppo_epochs):
            logits = model.actor_logits(oa_f)
            dist = torch.distributions.Categorical(logits=logits)
            new_lp = dist.log_prob(act_f)
            ratio = torch.exp(torch.clamp(new_lp - old_lp_f, -8.0, 8.0))
            surr1 = ratio * adv_f
            surr2 = torch.clamp(ratio, 1.0 - clip_eps, 1.0 + clip_eps) * adv_f
            a_loss = -torch.minimum(surr1, surr2).mean() - 0.01 * dist.entropy().mean()
            a_opt.zero_grad(set_to_none=True)
            a_loss.backward()
            nn.utils.clip_grad_norm_(actor_params, 1.0)
            a_opt.step()

            if uses_critic:
                v_pred = model.critic_value(oc_f)
                c_loss = 0.5 * F.mse_loss(v_pred, ret_f)
                c_opt.zero_grad(set_to_none=True)
                c_loss.backward()
                nn.utils.clip_grad_norm_(critic_params, 1.0)
                c_opt.step()

    tail = max(3, n_iters // 5)
    out = {
        "seed": seed,
        "final_return": round(float(np.mean(clean_returns[-tail:])), 4),
        "auc_return": round(float(np.mean(clean_returns)), 4),
        "mean_w_early": round(float(np.mean(w_early_trace)), 4),
        "mean_w_late": round(float(np.mean(w_late_trace)), 4),
        "step1_2_w_early": w_early_trace[:2],
        "tail_w_early": round(float(np.mean(w_early_trace[-tail:])), 4),
        "tail_w_late": round(float(np.mean(w_late_trace[-tail:])), 4),
    }
    if aux_shrink_trace:
        out["mean_scalar_shrink"] = round(float(np.mean(aux_shrink_trace)), 4)
    return out


def _worker_run_one(task: tuple[str, str, int, int, int, int, int]) -> tuple[str, str, int, dict[str, Any]]:
    env_name, arm, seed, n_iters, batch_size, k_shards, num_threads = task
    os.environ["OMP_NUM_THREADS"] = str(num_threads)
    os.environ["MKL_NUM_THREADS"] = str(num_threads)
    os.environ["OPENBLAS_NUM_THREADS"] = str(num_threads)
    torch.set_num_threads(num_threads)
    env_map = {cls.name: cls for cls in ENV_CLASSES}
    res = train_g3_s0_arm(
        env_map[env_name],
        arm,
        seed,
        n_iters=n_iters,
        batch_size=batch_size,
        K_shards=k_shards,
    )
    return env_name, arm, seed, res


# =============================================================================
# 4. Experiment 2: Direct Empirical E2_B7 Low-K / Low-tau Stress Test
# =============================================================================


def _quad_risk(B: float, tau: float, alpha: np.ndarray | float) -> np.ndarray | float:
    return (1.0 - alpha) ** 2 * B + (alpha ** 2) * tau


def _u_stat_and_var_1d(x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Given x of shape [..., K], compute exact cross-shard U-stat U_K and sample variance tau_hat."""
    K = x.shape[-1]
    s1 = np.sum(x, axis=-1)
    s2 = np.sum(x * x, axis=-1)
    u_k = (s1 * s1 - s2) / float(K * (K - 1))
    mean = s1 / float(K)
    var = np.sum((x - mean[..., None]) ** 2, axis=-1) / float(K - 1)
    return u_k, var


def _u_stat_and_var_metric(x: np.ndarray, m_vec: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Given x of shape [..., K, d] and diagonal metric m_vec [d], compute exact U_K and V_M."""
    K = x.shape[-2]
    mean = np.mean(x, axis=-2)                                     # [..., d]
    s_xx = np.sum((mean * mean) * m_vec, axis=-1)                  # [...]
    xc = x - mean[..., None, :]                                    # [..., K, d]
    v_m = np.sum((xc * xc) * m_vec, axis=(-2, -1)) / float(K - 1)  # [...]
    u_k = s_xx - v_m / float(K)
    return u_k, v_m


def _simulate_ema_shrinkage_1d(
    rng: np.random.Generator,
    K: int,
    *,
    n_trials: int,
    n_steps: int,
    alpha_ema: float,
    t_min: float,
    B: float,
    tau_hold: float,
    sampler_fn: Callable[[np.random.Generator, tuple[int, ...]], np.ndarray],
    known_tau: float | None = None,
) -> dict[str, float]:
    """Run n_steps of post-EMA-clamped U-Stein v2 EMA + strict floor t_min on independent K-shard batches."""
    bar_u = np.zeros(n_trials, dtype=np.float64)
    bar_v = np.zeros(n_trials, dtype=np.float64)
    var_u = np.zeros(n_trials, dtype=np.float64)

    for step in range(1, n_steps + 1):
        xs = sampler_fn(rng, (n_trials, K))
        u_k, v_k = _u_stat_and_var_1d(xs)
        v_obs = np.full(n_trials, known_tau, dtype=np.float64) if known_tau is not None else np.maximum(v_k, t_min)
        if step == 1:
            bar_u = u_k.copy()
            bar_v = v_obs.copy()
            var_u[:] = 0.0
        else:
            a_t = max(alpha_ema, 1.0 / float(step))
            d_u = u_k - bar_u
            var_u = (1.0 - a_t) * (var_u + a_t * (d_u * d_u))
            bar_u = (1.0 - a_t) * bar_u + a_t * u_k
            bar_v = (1.0 - a_t) * bar_v + a_t * v_obs

    # Post-EMA clamping (CRITICAL: clamp AFTER EMA!) + floor t_min
    u_pos = np.maximum(bar_u, 0.0)
    v_fl = np.maximum(bar_v, t_min)
    alpha_hat = u_pos / (u_pos + v_fl)
    risks = _quad_risk(B, tau_hold, alpha_hat)
    mse_val = float(np.mean(risks))
    se_val = float(np.std(risks, ddof=1) / math.sqrt(n_trials))
    return {
        "mse": round(mse_val, 6) if tau_hold >= 1e-2 else float(f"{mse_val:.8e}"),
        "mse_se": round(se_val, 6) if tau_hold >= 1e-2 else float(f"{se_val:.4e}"),
        "mean_alpha": round(float(np.mean(alpha_hat)), 4),
        "frac_zero_alpha": round(float(np.mean(alpha_hat <= 1e-12)), 4),
        "beats_unshrunk": bool(mse_val < tau_hold),
    }


def run_e2_b7_stress_test(seed: int = 2026) -> dict[str, Any]:
    """Experiment 2: Exact Lean E2_B7 reproduction + low-K / low-tau / anisotropic Gaussian & Student-t sweep."""
    t0 = time.perf_counter()
    rng = np.random.default_rng(seed)
    ks = [2, 4, 8, 16]

    # --- Part A: Exact Lean USteinRL Theorem 3 Anisotropic Separation Witness ---
    M_an = np.array([1.0, 100.0])
    b_an = np.array([7.0, 1.0])
    eps_an = np.array([[1.0, 2.0], [-1.0, -2.0]])
    B_euc = float(np.sum(b_an ** 2))
    tau_euc = float(np.mean(np.sum(eps_an ** 2, axis=1)))
    a_euc = B_euc / (B_euc + tau_euc)
    B_M = float(np.sum(M_an * (b_an ** 2)))
    tau_M = float(np.mean(np.sum(M_an * (eps_an ** 2), axis=1)))
    a_M = B_M / (B_M + tau_M)
    r_m_opt_delta = -2.0 * a_M * B_M + (a_M ** 2) * (B_M + tau_M)
    r_m_euc_delta = -2.0 * a_euc * B_M + (a_euc ** 2) * (B_M + tau_M)
    aniso_witness = {
        "B_euc": B_euc,
        "tau_euc": tau_euc,
        "alpha_euc": round(a_euc, 6),
        "B_M": B_M,
        "tau_M": tau_M,
        "alpha_M": round(a_M, 6),
        "delta_R_M_opt": round(r_m_opt_delta, 6),
        "exact_expected_opt": round(-22201.0 / 550.0, 6),
        "delta_R_M_euc": round(r_m_euc_delta, 6),
        "exact_expected_euc": round(2020.0 / 11.0, 6),
        "excess_risk_euc_over_M": round(r_m_euc_delta - r_m_opt_delta, 6),
        "exact_expected_excess": round(123201.0 / 550.0, 6),
        "exact_match": abs((r_m_euc_delta - r_m_opt_delta) - 123201.0 / 550.0) < 1e-12,
    }

    # --- Part B: Exact E2_B7 Bimodal Witness (X in {0, 4} w.p. (1/4, 3/4), B=9, tau=3) ---
    B_cex, tau_cex = 9.0, 3.0
    oracle_cex = (B_cex * tau_cex) / (B_cex + tau_cex)  # 2.25
    e2_b7_exact_k2 = 1899.0 / 361.0                     # 5.2603878116...

    def _sample_e2_b7(r: np.random.Generator, shape: tuple[int, ...]) -> np.ndarray:
        return np.where(r.random(shape) < 0.25, 0.0, 4.0)

    e2_b7_sweep: dict[str, Any] = {}
    n_mc = 80_000
    n_ema_trials = 25_000

    for K in ks:
        # 1. Exact analytical discrete expectation over binomial count m ~ Bin(K, 3/4) of X_k = 4!
        #    When m of K shards equal 4 (and K-m equal 0):
        #      sum(X) = 4m, sum(X^2) = 16m
        #      U_K = (16 m^2 - 16 m) / (K(K-1)) = 16 m(m-1) / (K(K-1))
        #      tau_hat = (m * (4 - 4m/K)^2 + (K-m) * (4m/K)^2) / (K - 1) = 16 m (K - m) / (K(K-1))
        exact_known_tau_mse = 0.0
        exact_est_unfloored_mse = 0.0
        exact_est_floored_mse = 0.0
        t_min_1d = 0.5  # positive variance trace floor for E2_B7 (true tau=3.0)
        for m in range(K + 1):
            prob = math.comb(K, m) * (0.75 ** m) * (0.25 ** (K - m))
            u_val = 16.0 * m * (m - 1) / float(K * (K - 1))
            v_val = 16.0 * m * (K - m) / float(K * (K - 1))

            a_known = max(0.0, u_val) / (max(0.0, u_val) + tau_cex)
            exact_known_tau_mse += prob * float(_quad_risk(B_cex, tau_cex, a_known))

            # Unfloored plug-in (tMin = 0): 0/0 -> 0, u > 0 and v = 0 -> u/u = 1
            if u_val <= 0.0:
                a_unfl = 0.0
            elif v_val <= 0.0:
                a_unfl = 1.0
            else:
                a_unfl = u_val / (u_val + v_val)
            exact_est_unfloored_mse += prob * float(_quad_risk(B_cex, tau_cex, a_unfl))

            a_fl = max(0.0, u_val) / (max(0.0, u_val) + max(v_val, t_min_1d))
            exact_est_floored_mse += prob * float(_quad_risk(B_cex, tau_cex, a_fl))

        # 2. Monte Carlo verification of raw unfloored plug-in (known tau & est tau)
        xs_mc = _sample_e2_b7(rng, (n_mc, K))
        z_mc = _sample_e2_b7(rng, (n_mc,))
        u_mc, v_mc = _u_stat_and_var_1d(xs_mc)
        a_mc_known = np.maximum(u_mc, 0.0) / (np.maximum(u_mc, 0.0) + tau_cex)
        mc_known_mse = float(np.mean((a_mc_known * z_mc - 3.0) ** 2))
        a_mc_unfl = np.where(u_mc <= 0.0, 0.0, u_mc / np.maximum(u_mc + v_mc, 1e-30))
        mc_unfl_mse = float(np.mean((a_mc_unfl * z_mc - 3.0) ** 2))

        # 3. Floored + EMA-stabilized U-Stein v2 (alpha_ema=0.35 default, and alpha_ema=0.15 for longer EMA)
        ema_035 = _simulate_ema_shrinkage_1d(
            rng, K, n_trials=n_ema_trials, n_steps=20, alpha_ema=0.35, t_min=t_min_1d,
            B=B_cex, tau_hold=tau_cex, sampler_fn=_sample_e2_b7, known_tau=None,
        )
        ema_015 = _simulate_ema_shrinkage_1d(
            rng, K, n_trials=n_ema_trials, n_steps=30, alpha_ema=0.15, t_min=t_min_1d,
            B=B_cex, tau_hold=tau_cex, sampler_fn=_sample_e2_b7, known_tau=None,
        )
        # Also compute exact X3 sampleThreshold for single-step (U_K, max(V_K, t_min))
        # Using exact Var(U_K) and Var(V_K) from binomial sum
        eu = B_cex
        ev = tau_cex
        var_u_exact = sum(
            math.comb(K, m) * (0.75 ** m) * (0.25 ** (K - m))
            * ((16.0 * m * (m - 1) / float(K * (K - 1))) - eu) ** 2
            for m in range(K + 1)
        )
        var_v_exact = sum(
            math.comb(K, m) * (0.75 ** m) * (0.25 ** (K - m))
            * ((16.0 * m * (K - m) / float(K * (K - 1))) - ev) ** 2
            for m in range(K + 1)
        )
        x3_n_thresh = int(
            math.floor((tau_cex * var_u_exact + B_cex * var_v_exact) * (B_cex + tau_cex)
                       / (t_min_1d ** 2 * (min(B_cex, tau_cex) ** 2))) + 1
        )

        e2_b7_sweep[f"K={K}"] = {
            "K": K,
            "unshrunk_mse": tau_cex,
            "oracle_mse": oracle_cex,
            "exact_raw_plugin_known_tau_mse": round(exact_known_tau_mse, 6),
            "mc_raw_plugin_known_tau_mse": round(mc_known_mse, 6),
            "exact_raw_plugin_est_tau_unfloored_mse": round(exact_est_unfloored_mse, 6),
            "mc_raw_plugin_est_tau_unfloored_mse": round(mc_unfl_mse, 6),
            "exact_single_step_floored_mse": round(exact_est_floored_mse, 6),
            "ustein_v2_floored_ema035": ema_035,
            "ustein_v2_floored_ema015": ema_015,
            "x3_sample_threshold_n": x3_n_thresh,
        }

    # --- Part C: Low-tau Arbitrary-K Refutation Regime (tau_hold = 0.5 * 9 * (1/4)^K) ---
    low_tau_refutation: dict[str, Any] = {}
    for K in ks:
        tau_crit = 9.0 * (0.25 ** K)
        tau_hold = 0.5 * tau_crit  # strictly < 9 * (1/4)^K (exact Lean Thm 2 part (ii)!)
        exact_plugin = 0.0
        for m in range(K + 1):
            prob = math.comb(K, m) * (0.75 ** m) * (0.25 ** (K - m))
            u_val = 16.0 * m * (m - 1) / float(K * (K - 1))
            a_known = max(0.0, u_val) / (max(0.0, u_val) + tau_hold)
            exact_plugin += prob * float(_quad_risk(B_cex, tau_hold, a_known))
        ema_low_tau = _simulate_ema_shrinkage_1d(
            rng, K, n_trials=15_000, n_steps=20, alpha_ema=0.35, t_min=max(0.25 * tau_hold, 1e-12),
            B=B_cex, tau_hold=tau_hold, sampler_fn=_sample_e2_b7, known_tau=tau_hold,
        )
        low_tau_refutation[f"K={K}"] = {
            "K": K,
            "tau_crit_9_pow_quarter_K": float(f"{tau_crit:.6e}"),
            "tau_hold": float(f"{tau_hold:.6e}"),
            "exact_raw_plugin_mse": float(f"{exact_plugin:.6e}"),
            "raw_plugin_excess_ratio_vs_unshrunk": round(exact_plugin / tau_hold, 4),
            "raw_plugin_fails_dominance": bool(exact_plugin > tau_hold),
            "ustein_v2_ema035_mse": float(f"{ema_low_tau['mse']:.6e}"),
            "ustein_v2_ema035_ratio_vs_unshrunk": round(ema_low_tau["mse"] / tau_hold, 4),
            "ustein_v2_ema035_beats_unshrunk": bool(ema_low_tau["mse"] < tau_hold),
        }

    # --- Part D: Low-tau Anisotropic Gaussian & Heavy-Tailed Student-t (df=3) Gradient Shards ---
    # d = 64 dimensions, kappa = 1e4 anisotropic preconditioner M_i = P_i^{-2}:
    #   Block A (dims 0..3): M_i = 1.0 (huge raw gradient norm/noise that blinds Euclidean JS!)
    #   Block B (dims 4..63): M_i = 1e4 (small raw gradient norm, huge AdamW P^{-2} weight)
    #   Spiked low-effective-rank signal & noise in Block B + low tau_M / B_M = 0.05 stress regime
    #   (mirrors real policy gradients where a few top eigenmodes carry most variance & bias!).
    d = 64
    m_vec = np.ones(d, dtype=np.float64)
    m_vec[4:] = 1e4
    m_euc = np.ones(d, dtype=np.float64)

    # Bias: Block A has small bias in M (0.5 in M), Block B dim 4 has dominant bias in M (B_M = 20.0 total!)
    b_vec = np.zeros(d, dtype=np.float64)
    b_vec[0] = 0.5                             # contributes 0.25 in Euc and M
    b_vec[4] = math.sqrt(19.75 / 1e4)          # contributes 19.75 in M, only 0.001975 in Euc!
    B_M_syn = float(np.sum(m_vec * (b_vec ** 2)))  # exact 20.0

    # Noise: Block A raw noise (sigma_0 = 0.6 -> 0.36 in Euc & M, dominates Euclidean SNR!),
    # Block B spiked dim 4 noise (contributes 0.60 in M) + tiny isotropic floor across dims 5..63 (0.04 in M)
    # => total tau_M = 1.0, low-tau ratio tau_M / B_M = 0.05, effective rank ~ 1.8 in M!
    sigma_vec = np.zeros(d, dtype=np.float64)
    sigma_vec[0] = 0.6                         # var = 0.36 in both Euc and M (vs B_euc = 0.25 -> Euc thinks B << tau!)
    sigma_vec[4] = math.sqrt(0.60 / 1e4)       # var_M = 0.60
    sigma_vec[5:] = math.sqrt(0.04 / (59.0 * 1e4))  # var_M = 0.04
    tau_M_syn = float(np.sum(m_vec * (sigma_vec ** 2)))  # exact 1.0
    oracle_M_syn = (B_M_syn * tau_M_syn) / (B_M_syn + tau_M_syn)  # 20/21 = 0.95238

    def _run_synthetic_family(family: str) -> dict[str, Any]:
        out_fam: dict[str, Any] = {
            "d": d,
            "kappa": 1e4,
            "B_M": round(B_M_syn, 4),
            "tau_M": round(tau_M_syn, 4),
            "B_euc": round(float(np.sum(b_vec ** 2)), 5),
            "tau_euc": round(float(np.sum(sigma_vec ** 2)), 5),
            "oracle_M_mse": round(oracle_M_syn, 5),
            "unshrunk_M_mse": round(tau_M_syn, 5),
            "by_K": {},
        }
        n_rep = 8000
        n_steps_ema = 20
        t_min_syn = 0.25 * tau_M_syn
        for K in ks:
            def _draw_batch(nt: int) -> np.ndarray:
                if family == "anisotropic_gaussian_low_tau":
                    noise = rng.standard_normal((nt, K, d)) * sigma_vec[None, None, :]
                elif family == "anisotropic_student_t3_low_tau":
                    # Student-t with df=3 has variance df/(df-2) = 3, rescale by 1/sqrt(3) to match exact tau_M!
                    noise = (rng.standard_t(df=3.0, size=(nt, K, d)) / math.sqrt(3.0)) * sigma_vec[None, None, :]
                else:
                    raise ValueError(family)
                return b_vec[None, None, :] + noise

            # Single-step estimators (Euclidean raw, P^-2 raw unfloored, P^-2 floored)
            xb = _draw_batch(n_rep)
            u_euc, v_euc = _u_stat_and_var_metric(xb, m_euc)
            u_m, v_m = _u_stat_and_var_metric(xb, m_vec)

            a_euc_raw = np.where(u_euc <= 0.0, 0.0, u_euc / np.maximum(u_euc + v_euc, 1e-30))
            a_m_raw = np.where(u_m <= 0.0, 0.0, u_m / np.maximum(u_m + v_m, 1e-30))
            a_m_fl = np.maximum(u_m, 0.0) / (np.maximum(u_m, 0.0) + np.maximum(v_m, t_min_syn))

            mse_euc_raw = float(np.mean(_quad_risk(B_M_syn, tau_M_syn, a_euc_raw)))
            mse_m_raw = float(np.mean(_quad_risk(B_M_syn, tau_M_syn, a_m_raw)))
            mse_m_fl = float(np.mean(_quad_risk(B_M_syn, tau_M_syn, a_m_fl)))

            # Multi-step U-Stein v2 EMA + floor (alpha_ema=0.35, 20 steps)
            bar_u = np.zeros(n_rep, dtype=np.float64)
            bar_v = np.zeros(n_rep, dtype=np.float64)
            for st in range(1, n_steps_ema + 1):
                xb_s = _draw_batch(n_rep)
                u_s, v_s = _u_stat_and_var_metric(xb_s, m_vec)
                v_s_fl = np.maximum(v_s, t_min_syn)
                if st == 1:
                    bar_u = u_s.copy()
                    bar_v = v_s_fl.copy()
                else:
                    a_t = max(0.35, 1.0 / float(st))
                    bar_u = (1.0 - a_t) * bar_u + a_t * u_s
                    bar_v = (1.0 - a_t) * bar_v + a_t * v_s_fl
            a_ema = np.maximum(bar_u, 0.0) / (np.maximum(bar_u, 0.0) + np.maximum(bar_v, t_min_syn))
            mse_ema = float(np.mean(_quad_risk(B_M_syn, tau_M_syn, a_ema)))

            out_fam["by_K"][f"K={K}"] = {
                "K": K,
                "euc_raw_plugin_mse": round(mse_euc_raw, 5),
                "p2_raw_plugin_unfloored_mse": round(mse_m_raw, 5),
                "p2_single_step_floored_mse": round(mse_m_fl, 5),
                "p2_ustein_v2_floored_ema035_mse": round(mse_ema, 5),
                "euc_raw_beats_unshrunk": bool(mse_euc_raw < tau_M_syn),
                "p2_raw_beats_unshrunk": bool(mse_m_raw < tau_M_syn),
                "p2_ema_beats_unshrunk": bool(mse_ema < tau_M_syn),
                "p2_ema_ratio_vs_unshrunk": round(mse_ema / tau_M_syn, 4),
            }
        return out_fam

    gauss_res = _run_synthetic_family("anisotropic_gaussian_low_tau")
    student_res = _run_synthetic_family("anisotropic_student_t3_low_tau")

    k2_row = e2_b7_sweep["K=2"]
    return {
        "elapsed_seconds": round(time.perf_counter() - t0, 2),
        "ustein_rl_thm3_anisotropic_witness": aniso_witness,
        "e2_b7_exact_1899_over_361": round(e2_b7_exact_k2, 6),
        "e2_b7_k2_reproduced_exact": abs(k2_row["exact_raw_plugin_known_tau_mse"] - e2_b7_exact_k2) < 1e-6,
        "e2_b7_k2_ema035_eliminates_excess_risk": bool(k2_row["ustein_v2_floored_ema035"]["beats_unshrunk"]),
        "e2_b7_k2_ema015_eliminates_excess_risk": bool(k2_row["ustein_v2_floored_ema015"]["beats_unshrunk"]),
        "e2_b7_bimodal_sweep": e2_b7_sweep,
        "e2_b7_low_tau_arbitrary_K_refutation": low_tau_refutation,
        "anisotropic_gaussian_low_tau": gauss_res,
        "anisotropic_student_t3_low_tau": student_res,
    }


# =============================================================================
# 5. Aggregation, Paired Statistics, & Explicit Pre-Registered Kill Gate
# =============================================================================


def build_env_comparisons(arms_dict: dict[str, Any]) -> dict[str, Any]:
    """Compute paired t-test & exact Wilcoxon p-values for ustein_v2_insample & strict_split_crossfit."""
    out: dict[str, Any] = {}
    baselines = (
        "gae_lamv100",
        "gae_std_lamv095",
        "mc",
        "feng2019_euc_js",
        "zeng2025_criticfree_js",
        "ebpo2026_criticfree_welford",
    )
    for ref in ("ustein_v2_insample", "ustein_v2_strict_split_crossfit"):
        if ref not in arms_dict:
            continue
        ref_fin = [x["final_return"] for x in arms_dict[ref]["per_seed"]]
        ref_auc = [x["auc_return"] for x in arms_dict[ref]["per_seed"]]
        for other in baselines:
            if other not in arms_dict:
                continue
            oth_fin = [x["final_return"] for x in arms_dict[other]["per_seed"]]
            oth_auc = [x["auc_return"] for x in arms_dict[other]["per_seed"]]
            out[f"{ref}_vs_{other}"] = {
                "final_return": {
                    "ttest": exact_paired_ttest(ref_fin, oth_fin),
                    "wilcoxon": exact_wilcoxon_signed_rank(ref_fin, oth_fin),
                },
                "auc_return": {
                    "ttest": exact_paired_ttest(ref_auc, oth_auc),
                    "wilcoxon": exact_wilcoxon_signed_rank(ref_auc, oth_auc),
                },
            }

    # Explicit critic-target confound audit: gae_lamv100 vs gae_std_lamv095
    if "gae_lamv100" in arms_dict and "gae_std_lamv095" in arms_dict:
        g1_fin = [x["final_return"] for x in arms_dict["gae_lamv100"]["per_seed"]]
        g0_fin = [x["final_return"] for x in arms_dict["gae_std_lamv095"]["per_seed"]]
        g1_auc = [x["auc_return"] for x in arms_dict["gae_lamv100"]["per_seed"]]
        g0_auc = [x["auc_return"] for x in arms_dict["gae_std_lamv095"]["per_seed"]]
        out["gae_lamv100_vs_gae_std_lamv095"] = {
            "final_return": {
                "ttest": exact_paired_ttest(g1_fin, g0_fin),
                "wilcoxon": exact_wilcoxon_signed_rank(g1_fin, g0_fin),
            },
            "auc_return": {
                "ttest": exact_paired_ttest(g1_auc, g0_auc),
                "wilcoxon": exact_wilcoxon_signed_rank(g1_auc, g0_auc),
            },
        }

    # Explicit strict_split vs insample gaps (BOTH holdout AND 2-fold crossfit!)
    if "ustein_v2_insample" in arms_dict:
        in_fin = [x["final_return"] for x in arms_dict["ustein_v2_insample"]["per_seed"]]
        in_auc = [x["auc_return"] for x in arms_dict["ustein_v2_insample"]["per_seed"]]
        for sp in ("ustein_v2_strict_split_holdout", "ustein_v2_strict_split_crossfit"):
            if sp not in arms_dict:
                continue
            sp_fin = [x["final_return"] for x in arms_dict[sp]["per_seed"]]
            sp_auc = [x["auc_return"] for x in arms_dict[sp]["per_seed"]]
            out[f"{sp}_vs_insample"] = {
                "final_return": {
                    "ttest": exact_paired_ttest(sp_fin, in_fin),
                    "wilcoxon": exact_wilcoxon_signed_rank(sp_fin, in_fin),
                },
                "auc_return": {
                    "ttest": exact_paired_ttest(sp_auc, in_auc),
                    "wilcoxon": exact_wilcoxon_signed_rank(sp_auc, in_auc),
                },
            }
    return out


def evaluate_kill_gate(envs_data: dict[str, Any], e2_b7_data: dict[str, Any]) -> dict[str, Any]:
    """Evaluate confound-free cross-regime kill gate strictly and honestly from empirical numbers."""
    bias_envs = ("DelayedChain-POMDP", "VelocityMasked-CartPole-Delayed", "Anisotropic-Curvature-Control")
    var_env = "HighVarDense-T128"
    gae_family_baselines = ("gae_lamv100", "gae_std_lamv095", "feng2019_euc_js")
    mc_family_baselines = ("mc", "zeng2025_criticfree_js", "ebpo2026_criticfree_welford")
    all_baselines = gae_family_baselines + mc_family_baselines

    # Compute min-max normalized score per env in [0, 1] across all 9 arms
    norm_scores: dict[str, list[float]] = {a: [] for a in ARMS_G3_S0}
    norm_auc_scores: dict[str, list[float]] = {a: [] for a in ARMS_G3_S0}
    per_env_norm: dict[str, dict[str, float]] = {}

    for ename, edata in envs_data.items():
        arms = edata["arms"]
        fins = {a: arms[a]["aggregate"]["final_return"] for a in arms}
        aucs = {a: arms[a]["aggregate"]["auc_return"] for a in arms}
        lo_f, hi_f = min(fins.values()), max(fins.values())
        lo_a, hi_a = min(aucs.values()), max(aucs.values())
        per_env_norm[ename] = {}
        for a in arms:
            nf = (fins[a] - lo_f) / max(hi_f - lo_f, 1e-12)
            na = (aucs[a] - lo_a) / max(hi_a - lo_a, 1e-12)
            norm_scores[a].append(nf)
            norm_auc_scores[a].append(na)
            per_env_norm[ename][a] = round(nf, 4)

    mean_norm_fin = {a: round(float(np.mean(v)), 4) for a, v in norm_scores.items() if v}
    mean_norm_auc = {a: round(float(np.mean(v)), 4) for a, v in norm_auc_scores.items() if v}

    # Gate 1: On all 3 bias-trap envs, ustein_v2 (insample & crossfit) beats ALL temporal-GAE baselines
    # (gae_lamv100, gae_std_lamv095, feng2019_euc_js); also log transparent pairwise results vs ALL baselines!
    insample_beats_gae_bias_envs = True
    crossfit_beats_gae_bias_envs = True
    insample_beats_all_6_bias_envs = True
    insample_bias_details: dict[str, Any] = {}
    for ename in bias_envs:
        if ename not in envs_data:
            insample_beats_gae_bias_envs = False
            crossfit_beats_gae_bias_envs = False
            insample_beats_all_6_bias_envs = False
            continue
        arms = envs_data[ename]["arms"]
        u_ret = arms["ustein_v2_insample"]["aggregate"]["final_return"]
        cf_ret = arms["ustein_v2_strict_split_crossfit"]["aggregate"]["final_return"]
        row = {}
        for b in all_baselines:
            b_ret = arms[b]["aggregate"]["final_return"]
            p_t = envs_data[ename]["paired_comparisons"][f"ustein_v2_insample_vs_{b}"]["final_return"]["ttest"]["p_value"]
            beats_in = u_ret > b_ret
            beats_cf = cf_ret > b_ret
            row[b] = {
                "insample_diff": round(u_ret - b_ret, 4),
                "insample_p_ttest": p_t,
                "insample_beats": beats_in,
                "crossfit_diff": round(cf_ret - b_ret, 4),
                "crossfit_beats": beats_cf,
            }
            if b in gae_family_baselines:
                if not beats_in:
                    insample_beats_gae_bias_envs = False
                if not beats_cf:
                    crossfit_beats_gae_bias_envs = False
            if not beats_in:
                insample_beats_all_6_bias_envs = False
        insample_bias_details[ename] = row

    # Gate 2: On HighVarDense-T128, retain >= 95% of BOTH gae_lamv100 and gae_std_lamv095,
    # AND strictly beat ALL MC / critic-free baselines (mc, zeng2025_criticfree_js, ebpo2026_criticfree_welford) at p < 0.05!
    hv_arms = envs_data[var_env]["arms"]
    hv_gae100 = hv_arms["gae_lamv100"]["aggregate"]["final_return"]
    hv_gae095 = hv_arms["gae_std_lamv095"]["aggregate"]["final_return"]
    hv_in = hv_arms["ustein_v2_insample"]["aggregate"]["final_return"]
    hv_cf = hv_arms["ustein_v2_strict_split_crossfit"]["aggregate"]["final_return"]

    hv_details: dict[str, Any] = {}
    hv_in_beats_all_mc = True
    hv_cf_beats_all_mc = True
    for b in mc_family_baselines:
        b_ret = hv_arms[b]["aggregate"]["final_return"]
        p_in = envs_data[var_env]["paired_comparisons"][f"ustein_v2_insample_vs_{b}"]["final_return"]["ttest"]["p_value"]
        p_cf = envs_data[var_env]["paired_comparisons"][f"ustein_v2_strict_split_crossfit_vs_{b}"]["final_return"]["ttest"]["p_value"]
        ok_in = (hv_in > b_ret) and (p_in < 0.05)
        ok_cf = (hv_cf > b_ret) and (p_cf < 0.05)
        if not ok_in:
            hv_in_beats_all_mc = False
        if not ok_cf:
            hv_cf_beats_all_mc = False
        hv_details[b] = {
            "baseline_return": b_ret,
            "insample_diff": round(hv_in - b_ret, 4),
            "insample_p_ttest": p_in,
            "insample_beats_p05": ok_in,
            "crossfit_diff": round(hv_cf - b_ret, 4),
            "crossfit_p_ttest": p_cf,
            "crossfit_beats_p05": ok_cf,
        }

    hv_in_ok = (hv_in >= 0.95 * hv_gae100) and (hv_in >= 0.95 * hv_gae095) and hv_in_beats_all_mc
    hv_cf_ok = (hv_cf >= 0.95 * hv_gae100) and (hv_cf >= 0.95 * hv_gae095) and hv_cf_beats_all_mc

    # Gate 3: Suite-wide 4-env macro normalized score strictly dominates ALL 6 baselines
    in_norm = mean_norm_fin["ustein_v2_insample"]
    cf_norm = mean_norm_fin["ustein_v2_strict_split_crossfit"]
    ho_norm = mean_norm_fin["ustein_v2_strict_split_holdout"]
    insample_top_over_baselines = all(in_norm > mean_norm_fin[b] for b in all_baselines)
    crossfit_top_over_baselines = all(cf_norm > mean_norm_fin[b] for b in all_baselines)
    crossfit_preserves_90pct = (cf_norm >= 0.90 * in_norm) and hv_cf_ok

    # Gate 4: Exact E2_B7 reproduction
    e2_b7_ok = bool(e2_b7_data["e2_b7_k2_reproduced_exact"])

    kill_gate_pass = bool(
        insample_beats_gae_bias_envs
        and crossfit_beats_gae_bias_envs
        and hv_in_ok
        and hv_cf_ok
        and insample_top_over_baselines
        and crossfit_top_over_baselines
        and crossfit_preserves_90pct
        and e2_b7_ok
    )

    verdict_summary = (
        f"KILL_GATE={'PASS' if kill_gate_pass else 'FAIL'} | "
        f"4-env mean normalized final score: ustein_v2_insample={in_norm:.4f}, "
        f"strict_split_crossfit={cf_norm:.4f} ({100.0 * cf_norm / max(in_norm, 1e-12):.1f}% of insample), "
        f"strict_split_holdout={ho_norm:.4f} ({100.0 * ho_norm / max(in_norm, 1e-12):.1f}% of insample) vs "
        f"feng2019_euc_js={mean_norm_fin['feng2019_euc_js']:.4f}, "
        f"zeng2025_criticfree_js={mean_norm_fin['zeng2025_criticfree_js']:.4f}, "
        f"ebpo2026_criticfree_welford={mean_norm_fin['ebpo2026_criticfree_welford']:.4f}, "
        f"mc={mean_norm_fin['mc']:.4f}, gae_lamv100={mean_norm_fin['gae_lamv100']:.4f}, "
        f"gae_std_lamv095={mean_norm_fin['gae_std_lamv095']:.4f}. "
        f"HighVarDense retention: insample={100.0 * hv_in / hv_gae100:.1f}% of gae_lamv100 "
        f"(vs mc p={hv_details['mc']['insample_p_ttest']:.5f}, "
        f"vs zeng p={hv_details['zeng2025_criticfree_js']['insample_p_ttest']:.5f}, "
        f"vs ebpo p={hv_details['ebpo2026_criticfree_welford']['insample_p_ttest']:.5f}), "
        f"crossfit={100.0 * hv_cf / hv_gae100:.1f}% of gae_lamv100 "
        f"(vs mc p={hv_details['mc']['crossfit_p_ttest']:.5f}, "
        f"vs zeng p={hv_details['zeng2025_criticfree_js']['crossfit_p_ttest']:.5f}, "
        f"vs ebpo p={hv_details['ebpo2026_criticfree_welford']['crossfit_p_ttest']:.5f}). "
        f"E2_B7 K=2 exact 1899/361={e2_b7_data['e2_b7_bimodal_sweep']['K=2']['exact_raw_plugin_known_tau_mse']:.4f} > 3.0; "
        f"floored+EMA(0.35) MSE={e2_b7_data['e2_b7_bimodal_sweep']['K=2']['ustein_v2_floored_ema035']['mse']:.4f} "
        f"(eliminates K=2 excess={e2_b7_data['e2_b7_k2_ema035_eliminates_excess_risk']}); "
        f"floored+EMA(0.15) MSE={e2_b7_data['e2_b7_bimodal_sweep']['K=2']['ustein_v2_floored_ema015']['mse']:.4f} "
        f"(eliminates K=2 excess={e2_b7_data['e2_b7_k2_ema015_eliminates_excess_risk']})."
    )

    return {
        "kill_gate_pass": kill_gate_pass,
        "verdict_summary": verdict_summary,
        "criteria": {
            "insample_beats_all_gae_family_baselines_on_3_bias_envs": insample_beats_gae_bias_envs,
            "crossfit_beats_all_gae_family_baselines_on_3_bias_envs": crossfit_beats_gae_bias_envs,
            "highvardense_insample_retains_95pct_gae_and_beats_all_mc_criticfree_p05": hv_in_ok,
            "highvardense_crossfit_retains_95pct_gae_and_beats_all_mc_criticfree_p05": hv_cf_ok,
            "insample_highest_4env_norm_score_over_all_6_baselines": insample_top_over_baselines,
            "crossfit_beats_all_6_baselines_4env_norm_score": crossfit_top_over_baselines,
            "crossfit_preserves_90pct_of_insample_norm_score": crossfit_preserves_90pct,
            "e2_b7_exact_1899_over_361_reproduced": e2_b7_ok,
        },
        "diagnostic_note_insample_beats_all_6_including_mc_criticfree_on_3_bias_envs": insample_beats_all_6_bias_envs,
        "mean_normalized_final_return": mean_norm_fin,
        "mean_normalized_auc_return": mean_norm_auc,
        "per_env_normalized_final_return": per_env_norm,
        "bias_env_pairwise_details": insample_bias_details,
        "highvardense_mc_criticfree_details": hv_details,
    }


# =============================================================================
# 6. CLI Entrypoint
# =============================================================================


def main() -> None:
    parser = argparse.ArgumentParser(description="Wave A Track G3-S0: U-Stein RL v2 vs Literature Baselines + E2_B7")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--smoke", action="store_true", help="Fast smoke test (1 seed, 20 iters, B=64)")
    mode.add_argument("--full", action="store_true", help="Full 5-seed exact F2-matched suite (B=256, 140/160 iters)")
    parser.add_argument(
        "--out",
        type=str,
        default=None,
        help="Output JSON path (default: g3_s0_ustein_baselines.json for --full, g3_s0_ustein_baselines_smoke.json for --smoke)",
    )
    parser.add_argument("--workers", type=int, default=4, help="Parallel 1-thread workers (default 4 => <=4 CPU threads)")
    parser.add_argument("--seeds", type=int, default=0, help="Override seed count")
    parser.add_argument("--iters", type=int, default=0, help="Override iterations")
    args = parser.parse_args()

    is_smoke = args.smoke or (not args.full)
    t0 = time.time()
    if args.out is not None:
        out_path = Path(args.out)
    elif is_smoke:
        out_path = REPO_ROOT / "experiments/v090_empirical/results/wave_a/g3_s0_ustein_baselines_smoke.json"
    else:
        out_path = REPO_ROOT / "experiments/v090_empirical/results/wave_a/g3_s0_ustein_baselines.json"

    # Strictly honor 4-CPU-thread budget (OMP_NUM_THREADS=4): workers * threads_per_worker <= thread_budget
    thread_budget = max(1, min(int(os.environ.get("OMP_NUM_THREADS", "4")), 4))
    workers = max(1, min(args.workers, thread_budget))
    threads_per_worker = max(1, thread_budget // workers)
    os.environ["OMP_NUM_THREADS"] = str(threads_per_worker)
    os.environ["MKL_NUM_THREADS"] = str(threads_per_worker)
    os.environ["OPENBLAS_NUM_THREADS"] = str(threads_per_worker)
    torch.set_num_threads(threads_per_worker)

    print(f"[G3-S0] Mode={'SMOKE' if is_smoke else 'FULL'} | workers={workers} x {threads_per_worker} thread(s)", flush=True)

    # 0. Built-in U-Stein v2 unit tests
    unit_receipt = run_ustein_unit_tests(seed=42)
    print(f"[G3-S0] Unit tests PASS={unit_receipt['passed']} (FP64 err={unit_receipt['welford_fp64_max_rel_err']:.2e})", flush=True)

    # 1. Experiment 2: E2_B7 + Low-K / Low-tau / Anisotropic Gaussian & Student-t stress test
    print("[G3-S0] Running Experiment 2: E2_B7 exact witness + low-K/low-tau stress test...", flush=True)
    e2_b7_receipt = run_e2_b7_stress_test(seed=2026)
    k2 = e2_b7_receipt["e2_b7_bimodal_sweep"]["K=2"]
    print(
        f"[G3-S0] E2_B7 K=2: exact_known_tau={k2['exact_raw_plugin_known_tau_mse']:.6f} (1899/361={1899/361:.6f}) | "
        f"unfloored_est={k2['exact_raw_plugin_est_tau_unfloored_mse']:.4f} | "
        f"EMA(0.35)+floor={k2['ustein_v2_floored_ema035']['mse']:.4f} | "
        f"EMA(0.15)+floor={k2['ustein_v2_floored_ema015']['mse']:.4f} (unshrunk=3.0, oracle=2.25)",
        flush=True,
    )

    # 2. Experiment 1: Head-to-Head 5-Seed Deep RL across all 4 Envs x 8 Arms
    n_seeds = args.seeds if args.seeds > 0 else (1 if is_smoke else 5)
    seeds = [42 + i for i in range(n_seeds)]
    batch_size = 64 if is_smoke else 256
    k_shards = 8

    # Build task list
    tasks: list[tuple[str, str, int, int, int, int, int]] = []
    env_iters: dict[str, int] = {}
    for env_cls in ENV_CLASSES:
        ename = env_cls.name
        ni = args.iters if args.iters > 0 else (20 if is_smoke else (140 if env_cls.horizon <= 64 else 160))
        env_iters[ename] = ni
        for arm in ARMS_G3_S0:
            for s in seeds:
                tasks.append((ename, arm, s, ni, batch_size, k_shards, threads_per_worker))

    raw_results: dict[str, dict[str, dict[int, dict[str, Any]]]] = {
        cls.name: {arm: {} for arm in ARMS_G3_S0} for cls in ENV_CLASSES
    }

    payload: dict[str, Any] = {
        "track": "G3-S0",
        "experiment": "ustein_v2_literature_baselines_and_e2_b7",
        "protocol_revision": "v2_confound_free_critic_matched_faithful_criticfree_indep_crossfit",
        "mode": "smoke" if is_smoke else "full",
        "device": "cpu",
        "cpu_thread_budget": workers * threads_per_worker,
        "seeds": seeds,
        "batch_size": batch_size,
        "K_shards": k_shards,
        "t_min_floor": T_MIN_FLOOR,
        "ebpo_welford_decay": EBPO_WELFORD_DECAY,
        "primary_arms": list(PRIMARY_ARMS_G3_S0),
        "secondary_reference_arms": list(SECONDARY_REF_ARMS_G3_S0),
        "arms": list(ARMS_G3_S0),
        "arm_specs": ARM_SPECS_G3_S0,
        "methodology_audit_fixes": {
            "confound_1_critic_lam_v_matched": (
                "ALL 8 primary arms match lam_v=1.00 (unbiased MC critic target for critic-using arms; "
                "critic-free MC returns for Zeng & EBPO). Standard coupled PPO (gae_std_lamv095, lam_v=0.95) "
                "is retained as an explicit secondary reference arm."
            ),
            "confound_2_faithful_criticfree_zeng_ebpo": (
                "zeng2025_criticfree_js (arXiv:2511.03710) and ebpo2026_criticfree_welford (arXiv:2602.05165) "
                "are implemented faithfully as CRITIC-FREE scalar return-baseline shrinkage over causal discounted "
                "Monte Carlo returns-to-go G_{t,i} (zero neural critic V_phi, zero temporal GAE bias). "
                "ebpo2026_criticfree_welford uses exponentially decayed parallel Welford statistics (decay=0.75, "
                "effective window ~4 iters) to avoid stale-iteration drag under non-stationary policy improvement."
            ),
            "feng2019_adaptation_note": (
                "feng2019_euc_js is a matched-budget Euclidean single-stratum MC-vs-GAE adaptation of "
                "Feng et al. (ICLR 2019 sub.), which originally shrank current policy gradients toward a "
                "historical/model prior."
            ),
            "caveat_3_crossfit_independent_per_fold_norm": (
                "ustein_v2_strict_split_crossfit normalizes Fold A advantages using ONLY Fold A mean/std and "
                "Fold B advantages using ONLY Fold B mean/std, eliminating even O(1/B) cross-fold z-score coupling."
            ),
        },
        "hyperparams": {
            "gamma": 0.99,
            "gae_lam": 0.95,
            "primary_lam_v": 1.00,
            "secondary_ref_gae_std_lam_v": 0.95,
            "ppo_epochs": 3,
            "clip_eps": 0.2,
            "lr_actor": 2.5e-3,
            "lr_critic": 3.0e-3,
            "hidden": 64,
            "weight_decay": 0.0,
            "entropy_coef": 0.01,
            "grad_clip": 1.0,
            "env_iters": env_iters,
        },
        "unit_tests": unit_receipt,
        "e2_b7_stress_test": e2_b7_receipt,
        "started_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "status": "running",
        "environments": {},
    }
    atomic_write_json(out_path, payload)

    done_cnt = 0
    total_cnt = len(tasks)
    print(f"[G3-S0] Launching {total_cnt} Deep RL runs ({len(ENV_CLASSES)} envs x {len(ARMS_G3_S0)} arms x {n_seeds} seeds)...", flush=True)

    if workers == 1:
        for t in tasks:
            ename, arm, s, res = _worker_run_one(t)
            raw_results[ename][arm][s] = res
            done_cnt += 1
            if done_cnt % 4 == 0 or done_cnt == total_cnt:
                print(f"  [{done_cnt:3d}/{total_cnt}] {ename:31s} | {arm:32s} | s={s} fin={res['final_return']:+7.3f} auc={res['auc_return']:+7.3f} ({time.time()-t0:.0f}s)", flush=True)
    else:
        with ProcessPoolExecutor(
            max_workers=workers,
            mp_context=multiprocessing.get_context("spawn"),
        ) as ex:
            futs = [ex.submit(_worker_run_one, t) for t in tasks]
            for fut in as_completed(futs):
                ename, arm, s, res = fut.result()
                raw_results[ename][arm][s] = res
                done_cnt += 1
                if done_cnt % 5 == 0 or done_cnt == total_cnt:
                    print(f"  [{done_cnt:3d}/{total_cnt}] {ename:31s} | {arm:32s} | s={s} fin={res['final_return']:+7.3f} auc={res['auc_return']:+7.3f} ({time.time()-t0:.0f}s)", flush=True)

    # Aggregate results per env & arm
    for env_cls in ENV_CLASSES:
        ename = env_cls.name
        arms_out: dict[str, Any] = {}
        for arm in ARMS_G3_S0:
            per_seed = [raw_results[ename][arm][s] for s in seeds]
            fin_arr = [x["final_return"] for x in per_seed]
            auc_arr = [x["auc_return"] for x in per_seed]
            se_fin = float(np.std(fin_arr, ddof=1) / math.sqrt(len(fin_arr))) if len(fin_arr) >= 2 else 0.0
            se_auc = float(np.std(auc_arr, ddof=1) / math.sqrt(len(auc_arr))) if len(auc_arr) >= 2 else 0.0
            agg: dict[str, Any] = {
                "final_return": round(float(np.mean(fin_arr)), 4),
                "final_return_se": round(se_fin, 4),
                "auc_return": round(float(np.mean(auc_arr)), 4),
                "auc_return_se": round(se_auc, 4),
                "mean_w_early": round(float(np.mean([x["mean_w_early"] for x in per_seed])), 4),
                "mean_w_late": round(float(np.mean([x["mean_w_late"] for x in per_seed])), 4),
                "tail_w_early": round(float(np.mean([x["tail_w_early"] for x in per_seed])), 4),
                "tail_w_late": round(float(np.mean([x["tail_w_late"] for x in per_seed])), 4),
                "step1_2_w_early_mean": [
                    round(float(np.mean([x["step1_2_w_early"][0] for x in per_seed])), 4),
                    round(float(np.mean([x["step1_2_w_early"][min(1, len(x["step1_2_w_early"]) - 1)] for x in per_seed])), 4),
                ],
            }
            if "mean_scalar_shrink" in per_seed[0]:
                agg["mean_scalar_shrink"] = round(float(np.mean([x["mean_scalar_shrink"] for x in per_seed])), 4)
            arms_out[arm] = {"aggregate": agg, "per_seed": per_seed}

        payload["environments"][ename] = {
            "horizon": env_cls.horizon,
            "n_iters": env_iters[ename],
            "arms": arms_out,
            "paired_comparisons": build_env_comparisons(arms_out),
        }

    # Evaluate pre-registered kill gate
    gate = evaluate_kill_gate(payload["environments"], e2_b7_receipt)
    payload["kill_gate_pass"] = gate["kill_gate_pass"]
    payload["verdict_summary"] = gate["verdict_summary"]
    payload["kill_gate_details"] = gate
    payload["status"] = "completed"
    payload["completed_utc"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    payload["elapsed_seconds"] = round(time.time() - t0, 2)
    atomic_write_json(out_path, payload)

    # Print concise summary table
    print("\n=== G3-S0 Head-to-Head Summary ===")
    print("| Environment | Arm | Final Return +/- SE | AUC +/- SE | w_early / w_late |")
    print("|---|---|---|---|---|")
    for ename, edata in payload["environments"].items():
        for arm in ARMS_G3_S0:
            agg = edata["arms"][arm]["aggregate"]
            print(
                f"| `{ename}` | `{arm}` | `{agg['final_return']:+.3f} +/- {agg['final_return_se']:.3f}` | "
                f"`{agg['auc_return']:+.3f} +/- {agg['auc_return_se']:.3f}` | "
                f"`{agg['mean_w_early']:.3f} / {agg['mean_w_late']:.3f}` |"
            )
    print(f"\n[G3-S0] {payload['verdict_summary']}")
    print(f"[G3-S0] Receipt saved -> {out_path} ({payload['elapsed_seconds']}s)", flush=True)


if __name__ == "__main__":
    main()
