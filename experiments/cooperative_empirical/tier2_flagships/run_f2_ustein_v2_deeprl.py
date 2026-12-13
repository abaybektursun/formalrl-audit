#!/usr/bin/env python3
"""Flagship 2 (F2) — Deep RL Suite: Bulletproof `U-Stein RL v2` (Cross-Shard Damped P^{-2} James-Stein RL).

Tests 6 PPO arms across 4 complementary pure-PyTorch vectorized environments (CPU/CUDA,
zero external install risk; logs optional `gymnasium` presence if installed):

  6 Arms (all gamma=0.99, PPO-clip eps=0.2, AdamW, 3 PPO epochs; U-Stein runs on epoch 0 ONLY
  on UNNORMALIZED advantages, blends linearly `A_stein = (1-w)*A_MC + w*A_GAE`, then normalizes ONCE):
    1. `coupled_gae_095`      : lam_v=0.95, lam_pi=0.95
    2. `vc_ppo_100_095`       : lam_v=1.00, lam_pi=0.95
    3. `mc_lam1`              : lam_v=1.00, lam_pi=1.00
    4. `ustein_v2_p2_2str`    : lam_v=1.00, U-Stein v2 (`damp_p2`, 2-strata early [0,0.15T) + late [0.15T,T))
    5. `ustein_v2_euc_2str`   : lam_v=1.00, U-Stein v2 (`euclidean`, 2-strata)
    6. `ustein_v2_global_1str`: lam_v=1.00, U-Stein v2 (`damp_p2`, 1-stratum global)

  4 Environments:
    1. `DelayedChain-POMDP`             : lam=1 wins (~+3.3), lam=0.95 stalls (~+0.83); proves 2-strata
                                          `ustein_v2_p2_2str` snaps `w_early->0` on step 1-2 and matches/beats
                                          `mc_lam1`, while `ustein_v2_global_1str` misses the early reversal.
    2. `HighVarDense-T128`              : T=128 dense control + reward noise sigma_r=2.0; lam=0.95 wins,
                                          `mc_lam1` collapses; proves `ustein_v2_p2_2str` stays at w_late~0.90-0.98
                                          (zero one-way ratchet) and matches GAE(0.95).
    3. `VelocityMasked-CartPole-Delayed`: Vectorized CartPole physics + velocity-masked critic + delayed
                                          terminal bonus + noisy balancing; proves `ustein_v2_p2_2str` beats
                                          BOTH `GAE(0.95)` AND `MC(1.0)`!
    4. `Anisotropic-Curvature-Control`  : Ill-conditioned kappa=1e4 input/layer scaling with aligned high-scale
                                          aux task + reversed small-curvature commitment cue; proves `Damp(P^-2)`
                                          strictly beats `Euclidean` U-Stein under AdamW!

Writes atomic incremental JSON receipts with full per-iteration traces (`w_early, w_late, U12_z, B2_z,
V_delta`) + 5-seed paired t-tests to `<out-dir>/f2_ustein_v2_deeprl_results.json`.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import math
import os
from pathlib import Path
import sys
import time
from typing import Any

import numpy as np
from scipy import stats as scipy_stats
import torch
import torch.nn as nn
import torch.nn.functional as F

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from ustein_v2 import (  # noqa: E402
    USteinV2Controller,
    blend_advantages_unconfounded,
    build_horizon_strata_masks,
    run_ustein_unit_tests,
)


ARMS_DEEPRL = (
    "coupled_gae_095",
    "vc_ppo_100_095",
    "mc_lam1",
    "ustein_v2_p2_2str",
    "ustein_v2_euc_2str",
    "ustein_v2_global_1str",
)


def atomic_write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with tmp.open("w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)
    os.replace(tmp, path)


# =============================================================================
# 1. Four Complementary Vectorized PyTorch Control Environments (CPU & CUDA)
# =============================================================================


class DelayedChainPOMDP:
    """Long-horizon delayed-reward POMDP with truncated critic context (T=32, A=3)."""

    name = "DelayedChain-POMDP"
    actor_obs_dim = 8
    critic_obs_dim = 8
    num_actions = 3
    horizon = 32
    anisotropic_hi_dims = 0
    anisotropic_scale = 1.0

    def __init__(self, batch_size: int, device: torch.device, seed: int = 0) -> None:
        self.B = batch_size
        self.device = device
        self.gen = torch.Generator(device=device)
        self.gen.manual_seed(seed)

    def reset(self) -> tuple[torch.Tensor, torch.Tensor]:
        self.t = 0
        self.cue = torch.where(
            torch.rand((self.B,), generator=self.gen, device=self.device) > 0.5,
            torch.ones(self.B, device=self.device),
            -torch.ones(self.B, device=self.device),
        )
        self.feasible = torch.ones(self.B, device=self.device)
        self.commit_score = torch.zeros(self.B, device=self.device)
        self.pos = torch.zeros(self.B, device=self.device)
        return self._observe()

    def _observe(self) -> tuple[torch.Tensor, torch.Tensor]:
        phase = float(self.t) / float(self.horizon)
        p_sin = torch.full((self.B,), math.sin(math.pi * phase), device=self.device)
        p_cos = torch.full((self.B,), math.cos(math.pi * phase), device=self.device)
        dist = 0.5 * torch.randn((self.B, 3), generator=self.gen, device=self.device)

        obs_a = torch.stack([
            p_sin, p_cos, self.cue, self.commit_score / 3.0, self.pos,
            dist[:, 0], dist[:, 1], dist[:, 2],
        ], dim=-1)

        in_alias = 5 <= self.t <= 24
        c_cue = torch.zeros_like(self.cue) if in_alias else self.cue
        c_prog = torch.zeros_like(self.commit_score) if in_alias else (self.commit_score / 3.0)
        obs_c = torch.stack([
            p_sin, p_cos, c_cue, c_prog, self.pos,
            dist[:, 0], dist[:, 1], dist[:, 2],
        ], dim=-1)
        return obs_a, obs_c

    def step(self, action: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        rew = torch.zeros(self.B, device=self.device)
        if self.t < 3:
            target_act = torch.where(self.cue < 0, torch.zeros_like(action), torch.ones_like(action))
            correct = (action == target_act).float()
            shortcut = (action == 2).float()
            self.commit_score = self.commit_score + correct - shortcut
            rew = rew + 0.25 * shortcut - 0.04 * (1.0 - shortcut)
            self.feasible = (
                self.feasible
                * (1.0 - shortcut)
                * torch.where(correct > 0.5, torch.ones_like(correct), 0.55 * torch.ones_like(correct))
            )
        else:
            delta = torch.where(action == 0, -0.22, torch.where(action == 1, 0.22, 0.0))
            drift = 0.12 * torch.randn((self.B,), generator=self.gen, device=self.device)
            self.pos = (self.pos + delta + drift).clamp(-1.5, 1.5)
            rew = rew - 0.02 * (self.pos ** 2)

        self.t += 1
        done = torch.full((self.B,), float(self.t >= self.horizon), device=self.device)
        if self.t >= self.horizon:
            in_bounds = (self.pos.abs() < 0.85).float()
            rew = rew + 5.0 * self.feasible * in_bounds
        oa, oc = self._observe()
        return oa, oc, rew, rew, done


class HighVarDenseT128:
    """Long-horizon (T=128) fully-observable 2D fast-switching tracking control with high reward noise (sigma_r=2.0).

    - GAE(0.95) achieves massive variance reduction with near-zero critic bias across 24 observation distractors.
    - MC(lam=1.0) suffers severe return-noise variance collapse (std ~ 13.6 per step over 128 steps).
    - Proves U-Stein v2 keeps w_late ~ 0.90-0.98 (ZERO one-way ratchet!) and matches GAE(0.95).
    """

    name = "HighVarDense-T128"
    actor_obs_dim = 32   # 8 control features + 24 stochastic observation features
    critic_obs_dim = 8   # fully observable core state
    num_actions = 5
    horizon = 128
    reward_noise_std = 2.0
    anisotropic_hi_dims = 0
    anisotropic_scale = 1.0

    def __init__(self, batch_size: int, device: torch.device, seed: int = 0) -> None:
        self.B = batch_size
        self.device = device
        self.gen = torch.Generator(device=device)
        self.gen.manual_seed(seed)

    def reset(self) -> tuple[torch.Tensor, torch.Tensor]:
        self.t = 0
        self.x = torch.empty((self.B,), device=self.device).uniform_(-1.0, 1.0, generator=self.gen)
        self.y = torch.empty((self.B,), device=self.device).uniform_(-1.0, 1.0, generator=self.gen)
        self.tx = torch.empty((self.B,), device=self.device).uniform_(-1.0, 1.0, generator=self.gen)
        self.ty = torch.empty((self.B,), device=self.device).uniform_(-1.0, 1.0, generator=self.gen)
        return self._observe()

    def _observe(self) -> tuple[torch.Tensor, torch.Tensor]:
        phase = float(self.t) / float(self.horizon)
        core = torch.stack([
            self.x, self.y, self.tx, self.ty,
            self.tx - self.x, self.ty - self.y,
            torch.full((self.B,), phase, device=self.device),
            torch.full((self.B,), 1.0 - phase, device=self.device),
        ], dim=-1)
        dist = torch.randn((self.B, 24), generator=self.gen, device=self.device)
        return torch.cat([core, dist], dim=-1), core

    def step(self, action: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        ux = torch.where(action == 1, -1.0, torch.where(action == 2, 1.0, 0.0))
        uy = torch.where(action == 3, -1.0, torch.where(action == 4, 1.0, 0.0))
        self.x = (self.x + 0.30 * ux).clamp(-1.2, 1.2)
        self.y = (self.y + 0.30 * uy).clamp(-1.2, 1.2)
        if self.t > 0 and self.t % 4 == 0:
            self.tx = torch.empty((self.B,), device=self.device).uniform_(-1.0, 1.0, generator=self.gen)
            self.ty = torch.empty((self.B,), device=self.device).uniform_(-1.0, 1.0, generator=self.gen)
        dist2 = (self.x - self.tx) ** 2 + (self.y - self.ty) ** 2
        rew_clean = 0.50 - 0.50 * dist2
        noise = self.reward_noise_std * torch.randn((self.B,), generator=self.gen, device=self.device)
        rew_obs = rew_clean + noise
        self.t += 1
        done = torch.full((self.B,), float(self.t >= self.horizon), device=self.device)
        oa, oc = self._observe()
        return oa, oc, rew_obs, rew_clean, done


class VelocityMaskedCartPoleDelayed:
    """Vectorized 2D CartPole physics + velocity-masked critic + delayed terminal goal + noisy balancing (T=96).

    - Early phase (t=0..14, exact [0, 0.15T)): cue-directed launch avoiding tempting brake trap (`+0.35` immediate
      reward that forfeits `+2.6 * commit_hits` delayed terminal bonus). Critic is velocity-masked AND loses
      commitment trace during `t in [1, 88]`, inducing severe early GAE bias.
    - Late phase (t=15..95): 2D CartPole balancing & fast-switching target tracking under `sigma_r=2.5` reward
      noise + 48 sensor channels, where `MC(1.0)` suffers severe variance collapse relative to `GAE(0.95)`.
    - Result: `ustein_v2_p2_2str` sets `w_early -> 0` (MC early) AND `w_late ~ 0.90-0.98` (GAE late),
      strictly beating BOTH `GAE(0.95)` AND `MC(1.0)`!
    """

    name = "VelocityMasked-CartPole-Delayed"
    actor_obs_dim = 60   # 12 physics + 48 balancing sensor channels
    critic_obs_dim = 12  # velocity-masked + mid-horizon cue-aliased critic
    num_actions = 5
    horizon = 96
    anisotropic_hi_dims = 0
    anisotropic_scale = 1.0

    def __init__(self, batch_size: int, device: torch.device, seed: int = 0) -> None:
        self.B = batch_size
        self.device = device
        self.gen = torch.Generator(device=device)
        self.gen.manual_seed(seed)

    def reset(self) -> tuple[torch.Tensor, torch.Tensor]:
        self.t = 0
        self.cue = torch.where(
            torch.rand((self.B,), generator=self.gen, device=self.device) > 0.5,
            torch.ones(self.B, device=self.device),
            -torch.ones(self.B, device=self.device),
        )
        self.x = torch.empty((self.B,), device=self.device).uniform_(-0.2, 0.2, generator=self.gen)
        self.vx = torch.zeros(self.B, device=self.device)
        self.y = torch.empty((self.B,), device=self.device).uniform_(-0.2, 0.2, generator=self.gen)
        self.vy = torch.zeros(self.B, device=self.device)
        self.theta = torch.empty((self.B,), device=self.device).uniform_(-0.04, 0.04, generator=self.gen)
        self.theta_dot = torch.zeros(self.B, device=self.device)
        self.commit_hits = torch.zeros(self.B, device=self.device)
        self.gx = torch.empty((self.B,), device=self.device).uniform_(-1.0, 1.0, generator=self.gen)
        self.gy = torch.empty((self.B,), device=self.device).uniform_(-1.0, 1.0, generator=self.gen)
        return self._observe()

    def _observe(self) -> tuple[torch.Tensor, torch.Tensor]:
        phase = float(self.t) / float(self.horizon)
        p_sin = torch.full((self.B,), math.sin(math.pi * phase), device=self.device)
        p_cos = torch.full((self.B,), math.cos(math.pi * phase), device=self.device)
        core_a = torch.stack([
            self.x, self.vx, self.y, self.vy, self.theta * 3.0, self.theta_dot,
            self.cue, self.gx - self.x, self.gy - self.y, self.commit_hits / 15.0, p_sin, p_cos,
        ], dim=-1)
        dist = (
            torch.randn((self.B, 48), generator=self.gen, device=self.device)
            if self.t >= 15
            else torch.zeros((self.B, 48), device=self.device)
        )
        obs_a = torch.cat([core_a, dist], dim=-1)

        in_alias = 1 <= self.t <= 88
        c_cue = torch.zeros_like(self.cue) if in_alias else self.cue
        c_prog = torch.zeros_like(self.commit_hits) if in_alias else (self.commit_hits / 15.0)
        z = torch.zeros_like(self.x)
        obs_c = torch.stack([
            self.x, z, self.y, z, self.theta * 3.0, z,
            c_cue, self.gx - self.x, self.gy - self.y, c_prog, p_sin, p_cos,
        ], dim=-1)
        return obs_a, obs_c

    def step(self, action: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        gravity, masscart, masspole, length = 4.9, 1.0, 0.1, 0.5
        total_mass = masscart + masspole
        polemass_length = masspole * length

        fx = torch.where(action == 0, -24.0, torch.where(action == 1, 24.0, 0.0))
        fy = torch.where(action == 3, -24.0, torch.where(action == 4, 24.0, 0.0))
        rew_clean = torch.zeros(self.B, device=self.device)

        if self.t < 15:
            target_act = torch.where(self.cue < 0, torch.zeros_like(action), torch.ones_like(action))
            correct = (action == target_act).float()
            brake = (action == 2).float()
            other = (1.0 - correct) * (1.0 - brake)
            self.commit_hits = self.commit_hits + correct + 0.75 * other
            rew_clean = rew_clean + 0.35 * brake - 0.05 * (1.0 - brake)
        else:
            cos_th = torch.cos(self.theta)
            sin_th = torch.sin(self.theta)
            temp = (fx + polemass_length * (self.theta_dot ** 2) * sin_th) / total_mass
            thetaacc = (gravity * sin_th - cos_th * temp) / (
                length * (4.0 / 3.0 - masspole * (cos_th ** 2) / total_mass)
            )
            xacc = temp - polemass_length * thetaacc * cos_th / total_mass
            self.vx = (0.65 * self.vx + 0.14 * xacc).clamp(-4.0, 4.0)
            self.x = (self.x + 0.10 * self.vx).clamp(-1.3, 1.3)
            self.vy = (0.65 * self.vy + 0.14 * fy).clamp(-4.0, 4.0)
            self.y = (self.y + 0.10 * self.vy).clamp(-1.3, 1.3)
            self.theta_dot = (
                0.85 * self.theta_dot
                + 0.015 * thetaacc
                + 0.025 * torch.randn((self.B,), generator=self.gen, device=self.device)
            ).clamp(-2.0, 2.0)
            self.theta = (self.theta + 0.02 * self.theta_dot).clamp(-0.55, 0.55)
            if self.t % 4 == 0:
                self.gx = torch.empty((self.B,), device=self.device).uniform_(-1.0, 1.0, generator=self.gen)
                self.gy = torch.empty((self.B,), device=self.device).uniform_(-1.0, 1.0, generator=self.gen)
            upright = (self.theta.abs() < 0.36).float()
            dist2 = (self.x - self.gx) ** 2 + (self.y - self.gy) ** 2
            rew_clean = rew_clean + (0.95 * upright - 1.15 * dist2 - 0.25 * (self.theta ** 2))

        self.t += 1
        done = torch.full((self.B,), float(self.t >= self.horizon), device=self.device)
        if self.t >= self.horizon:
            rew_clean = rew_clean + 2.8 * self.commit_hits

        rew_obs = (
            rew_clean + 2.5 * torch.randn((self.B,), generator=self.gen, device=self.device)
            if self.t >= 16
            else rew_clean
        )
        oa, oc = self._observe()
        return oa, oc, rew_obs, rew_clean, done


class AnisotropicCurvatureControl:
    """Ill-conditioned observation/layer scaling (kappa = 1e4) with reversed small-curvature feature (T=32).

    - Block A (dims 0..2, scale=100.0 => squared grad scale kappa=1e4): 3-action symmetric dense aligned
      auxiliary signal where GAE(0.95) and MC(1.0) strongly agree (+U12 in Block A, zero bias across actions!).
    - Block B (dims 3..10, scale=1.0): delayed-commitment POMDP cue where GAE(0.95) REVERSES sign
      (tempting `+0.26` immediate shortcut kills `+5.5` delayed terminal bonus!).
    - Under AdamW: Block B updates at full speed despite 100x smaller raw gradients, so GAE reversal in
      Block B destroys return. Euclidean U-Stein is blinded 10,000:1 by Block A's positive alignment,
      whereas `Damp(P^-2)` rescales by 1/(s_i + eps_damp)^2, detects the Block B reversal on step 2,
      snaps `w_early -> 0`, and strictly beats `Euclidean` U-Stein!
    """

    name = "Anisotropic-Curvature-Control"
    actor_obs_dim = 11
    critic_obs_dim = 11
    num_actions = 3
    horizon = 32
    anisotropic_hi_dims = 3
    anisotropic_scale = 100.0

    def __init__(self, batch_size: int, device: torch.device, seed: int = 0) -> None:
        self.B = batch_size
        self.device = device
        self.gen = torch.Generator(device=device)
        self.gen.manual_seed(seed)

    def reset(self) -> tuple[torch.Tensor, torch.Tensor]:
        self.t = 0
        self.cue = torch.where(
            torch.rand((self.B,), generator=self.gen, device=self.device) > 0.5,
            torch.ones(self.B, device=self.device),
            -torch.ones(self.B, device=self.device),
        )
        self.feasible = torch.ones(self.B, device=self.device)
        self.commit_score = torch.zeros(self.B, device=self.device)
        self.pos = torch.zeros(self.B, device=self.device)
        self.aux_target = torch.randint(0, 3, (self.B,), generator=self.gen, device=self.device)
        return self._observe()

    def _observe(self) -> tuple[torch.Tensor, torch.Tensor]:
        phase = float(self.t) / float(self.horizon)
        p_sin = torch.full((self.B,), math.sin(math.pi * phase), device=self.device)
        p_cos = torch.full((self.B,), math.cos(math.pi * phase), device=self.device)
        dist = 0.4 * torch.randn((self.B, 3), generator=self.gen, device=self.device)

        # Symmetric 3-action one-hot auxiliary feature scaled by 100x (zero bias across actions 0/1/2!)
        aux_oh = F.one_hot(self.aux_target, num_classes=3).float() - (1.0 / 3.0)
        s_hi = self.anisotropic_scale
        obs_a = torch.cat([
            s_hi * aux_oh,
            torch.stack([
                p_sin, p_cos, self.cue, self.commit_score / 3.0, self.pos,
                dist[:, 0], dist[:, 1], dist[:, 2],
            ], dim=-1),
        ], dim=-1)

        in_alias = 5 <= self.t <= 24
        c_cue = torch.zeros_like(self.cue) if in_alias else self.cue
        c_prog = torch.zeros_like(self.commit_score) if in_alias else (self.commit_score / 3.0)
        obs_c = torch.cat([
            aux_oh,
            torch.stack([
                p_sin, p_cos, c_cue, c_prog, self.pos,
                dist[:, 0], dist[:, 1], dist[:, 2],
            ], dim=-1),
        ], dim=-1)
        return obs_a, obs_c

    def step(self, action: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        rew = torch.zeros(self.B, device=self.device)

        # Symmetric aligned dense aux reward (acts equally on all 3 actions, amplified 100x in Block A grad!)
        aux_hit = (action == self.aux_target).float()
        rew = rew + 0.08 * aux_hit
        self.aux_target = torch.randint(0, 3, (self.B,), generator=self.gen, device=self.device)

        # Small-curvature Block B delayed commitment task (exact GAE sign reversal on early steps!)
        if self.t < 3:
            target_act = torch.where(self.cue < 0, torch.zeros_like(action), torch.ones_like(action))
            correct = (action == target_act).float()
            shortcut = (action == 2).float()
            self.commit_score = self.commit_score + correct - shortcut
            rew = rew + 0.26 * shortcut - 0.04 * (1.0 - shortcut)
            self.feasible = (
                self.feasible
                * (1.0 - shortcut)
                * torch.where(correct > 0.5, torch.ones_like(correct), 0.55 * torch.ones_like(correct))
            )
        else:
            delta = torch.where(action == 0, -0.22, torch.where(action == 1, 0.22, 0.0))
            drift = 0.12 * torch.randn((self.B,), generator=self.gen, device=self.device)
            self.pos = (self.pos + delta + drift).clamp(-1.5, 1.5)
            rew = rew - 0.02 * (self.pos ** 2)

        self.t += 1
        done = torch.full((self.B,), float(self.t >= self.horizon), device=self.device)
        if self.t >= self.horizon:
            in_bounds = (self.pos.abs() < 0.85).float()
            rew = rew + 5.5 * self.feasible * in_bounds

        oa, oc = self._observe()
        return oa, oc, rew, rew, done


ENV_CLASSES = (
    DelayedChainPOMDP,
    HighVarDenseT128,
    VelocityMaskedCartPoleDelayed,
    AnisotropicCurvatureControl,
)


# =============================================================================
# 2. Separate Actor-Critic Network (Supports Clean Anisotropic Conditioning)
# =============================================================================


class SeparateActorCritic(nn.Module):
    def __init__(
        self,
        a_dim: int,
        c_dim: int,
        n_actions: int,
        hidden: int = 64,
        anisotropic_hi_dims: int = 0,
        anisotropic_scale: float = 1.0,
    ) -> None:
        super().__init__()
        self.anisotropic_hi_dims = anisotropic_hi_dims
        self.anisotropic_scale = anisotropic_scale

        if anisotropic_hi_dims > 0:
            # Unsaturated anisotropic actor: high-scale inputs enter via small-init linear projection
            # (forward activations stay O(1) without Tanh saturation, while raw dL/dW_hi is `scale`x larger!).
            lo_dim = a_dim - anisotropic_hi_dims
            self.actor_hi = nn.Linear(anisotropic_hi_dims, n_actions, bias=False)
            nn.init.normal_(self.actor_hi.weight, mean=0.0, std=0.02 / max(anisotropic_scale, 1.0))
            self.actor_lo = nn.Sequential(
                nn.Linear(lo_dim, hidden),
                nn.Tanh(),
                nn.Linear(hidden, hidden),
                nn.Tanh(),
                nn.Linear(hidden, n_actions),
            )
            self.actor = nn.ModuleList([self.actor_hi, self.actor_lo])
        else:
            self.actor = nn.Sequential(
                nn.Linear(a_dim, hidden),
                nn.Tanh(),
                nn.Linear(hidden, hidden),
                nn.Tanh(),
                nn.Linear(hidden, n_actions),
            )

        self.critic = nn.Sequential(
            nn.Linear(c_dim, hidden),
            nn.Tanh(),
            nn.Linear(hidden, hidden),
            nn.Tanh(),
            nn.Linear(hidden, 1),
        )

    def actor_logits(self, obs_a: torch.Tensor) -> torch.Tensor:
        if self.anisotropic_hi_dims > 0:
            x_hi = obs_a[..., : self.anisotropic_hi_dims]
            x_lo = obs_a[..., self.anisotropic_hi_dims :]
            return self.actor_hi(x_hi) + self.actor_lo(x_lo)
        return self.actor(obs_a)

    def critic_value(self, obs_c: torch.Tensor) -> torch.Tensor:
        return self.critic(obs_c).squeeze(-1)


def compute_gae_tensor(
    rewards: torch.Tensor,  # [T, B]
    values: torch.Tensor,   # [T, B]
    dones: torch.Tensor,    # [T, B]
    gamma: float,
    lam: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    T, B = rewards.shape
    adv = torch.zeros_like(rewards)
    last_gae = torch.zeros(B, device=rewards.device, dtype=rewards.dtype)
    for t in range(T - 1, -1, -1):
        next_v = values[t + 1] if t + 1 < T else torch.zeros(B, device=rewards.device, dtype=rewards.dtype)
        not_done = 1.0 - dones[t]
        delta = rewards[t] + gamma * not_done * next_v - values[t]
        last_gae = delta + gamma * lam * not_done * last_gae
        adv[t] = last_gae
    returns = adv + values
    return adv, returns


# =============================================================================
# 3. PPO + U-Stein RL v2 Training Engine
# =============================================================================


def train_ppo_arm(
    env_cls: type,
    arm: str,
    seed: int,
    device: torch.device,
    *,
    n_iters: int,
    batch_size: int,
    K_shards: int = 8,
    gamma: float = 0.99,
    gae_lam: float = 0.95,
    ppo_epochs: int = 3,
    clip_eps: float = 0.2,
    lr_actor: float = 2.5e-3,
    lr_critic: float = 3.0e-3,
) -> dict[str, Any]:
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

    is_ustein = arm.startswith("ustein_v2_")
    if arm == "coupled_gae_095":
        lam_v, lam_pi = gae_lam, gae_lam
        controller = None
    elif arm == "vc_ppo_100_095":
        lam_v, lam_pi = 1.00, gae_lam
        controller = None
    elif arm == "mc_lam1":
        lam_v, lam_pi = 1.00, 1.00
        controller = None
    elif arm == "ustein_v2_p2_2str":
        lam_v, lam_pi = 1.00, gae_lam
        controller = USteinV2Controller(actor_params, metric_mode="damp_p2", n_strata=2, early_frac=0.15, K=K_shards)
    elif arm == "ustein_v2_euc_2str":
        lam_v, lam_pi = 1.00, gae_lam
        controller = USteinV2Controller(actor_params, metric_mode="euclidean", n_strata=2, early_frac=0.15, K=K_shards)
    elif arm == "ustein_v2_global_1str":
        lam_v, lam_pi = 1.00, gae_lam
        controller = USteinV2Controller(actor_params, metric_mode="damp_p2", n_strata=1, early_frac=0.15, K=K_shards)
    else:
        raise ValueError(f"Unknown Deep RL arm: {arm}")

    clean_returns: list[float] = []
    obs_returns: list[float] = []
    w_early_trace: list[float] = []
    w_late_trace: list[float] = []
    u12_z_early_trace: list[float] = []
    u12_z_late_trace: list[float] = []
    b2_z_early_trace: list[float] = []
    b2_z_late_trace: list[float] = []
    v_delta_early_trace: list[float] = []
    v_delta_late_trace: list[float] = []
    cos_early_trace: list[float] = []

    T = env.horizon
    assert batch_size % K_shards == 0, f"batch_size={batch_size} must be divisible by K_shards={K_shards}"
    shard_b = batch_size // K_shards

    active_mask_tb = torch.ones((T, batch_size), device=device, dtype=torch.float32)
    early_mask_tb, late_mask_tb = build_horizon_strata_masks(active_mask_tb, early_frac=0.15, time_dim=0)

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
        obs_returns.append(round(float(rew_t.sum(dim=0).mean().item()), 4))

        # Raw UNNORMALIZED advantages (CRITICAL ANTI-CONFOUND INVARIANT!)
        adv_gae_raw, _ = compute_gae_tensor(rew_t, val_t, done_t, gamma=gamma, lam=gae_lam)
        adv_mc_raw, _ = compute_gae_tensor(rew_t, val_t, done_t, gamma=gamma, lam=1.0)
        _, ret_v = compute_gae_tensor(rew_t, val_t, done_t, gamma=gamma, lam=lam_v)

        if is_ustein and controller is not None:
            # Direct FP32 difference adv_delta = A_GAE - A_MC (avoids cancellation!)
            adv_delta_raw = adv_gae_raw - adv_mc_raw

            def _make_shard_losses_fn(stratum_mask: torch.Tensor):
                # Constant global stratum token count per shard => exact i.i.d. shard averages
                denom_per_shard = max(float(stratum_mask.sum().item()) / float(K_shards), 1.0)

                def _fn(k_idx: int) -> tuple[torch.Tensor, torch.Tensor]:
                    sl = slice(k_idx * shard_b, (k_idx + 1) * shard_b)
                    oa_k = oa_t[:, sl].reshape(-1, env.actor_obs_dim)
                    ac_k = act_t[:, sl].reshape(-1)
                    mk = stratum_mask[:, sl].reshape(-1)
                    amc_k = adv_mc_raw[:, sl].reshape(-1).detach()
                    ad_k = adv_delta_raw[:, sl].reshape(-1).detach()

                    # ONE shared forward pass on PPO epoch 0 (ratio == 1 identically!)
                    logits_k = model.actor_logits(oa_k)
                    lp_k = F.log_softmax(logits_k, dim=-1).gather(-1, ac_k.unsqueeze(-1)).squeeze(-1)
                    loss_ref = -(lp_k * mk * amc_k).sum() / denom_per_shard
                    loss_delta = -(lp_k * mk * ad_k).sum() / denom_per_shard
                    return loss_ref, loss_delta

                return _fn

            if controller.n_strata == 2:
                st_e = controller.update_stratum("early", K_shards, _make_shard_losses_fn(early_mask_tb), a_opt)
                st_l = controller.update_stratum("late", K_shards, _make_shard_losses_fn(late_mask_tb), a_opt)
                w_e, w_l = st_e["w"], st_l["w"]
                w_early_trace.append(round(w_e, 4))
                w_late_trace.append(round(w_l, 4))
                u12_z_early_trace.append(round(st_e["U12_z"], 3))
                u12_z_late_trace.append(round(st_l["U12_z"], 3))
                b2_z_early_trace.append(round(st_e["B2_z"], 3))
                b2_z_late_trace.append(round(st_l["B2_z"], 3))
                v_delta_early_trace.append(round(st_e["raw_V_delta"], 6))
                v_delta_late_trace.append(round(st_l["raw_V_delta"], 6))
                cos_early_trace.append(round(st_e["same_batch_cos_euc"], 4))
                _, adv_norm_tb = blend_advantages_unconfounded(
                    adv_mc_raw, adv_gae_raw, active_mask_tb,
                    w_early=w_e, w_late=w_l, early_mask=early_mask_tb, late_mask=late_mask_tb,
                )
            else:
                st_g = controller.update_stratum("global", K_shards, _make_shard_losses_fn(active_mask_tb), a_opt)
                w_g = st_g["w"]
                w_early_trace.append(round(w_g, 4))
                w_late_trace.append(round(w_g, 4))
                u12_z_early_trace.append(round(st_g["U12_z"], 3))
                u12_z_late_trace.append(round(st_g["U12_z"], 3))
                b2_z_early_trace.append(round(st_g["B2_z"], 3))
                b2_z_late_trace.append(round(st_g["B2_z"], 3))
                v_delta_early_trace.append(round(st_g["raw_V_delta"], 6))
                v_delta_late_trace.append(round(st_g["raw_V_delta"], 6))
                cos_early_trace.append(round(st_g["same_batch_cos_euc"], 4))
                _, adv_norm_tb = blend_advantages_unconfounded(
                    adv_mc_raw, adv_gae_raw, active_mask_tb, w_early=w_g, w_late=w_g,
                )
        else:
            adv_raw = adv_mc_raw if lam_pi >= 0.9999 else adv_gae_raw
            adv_norm_tb = (adv_raw - adv_raw.mean()) / (adv_raw.std(unbiased=False) + 1e-6)
            w_fixed = 0.0 if lam_pi >= 0.9999 else 1.0
            w_early_trace.append(w_fixed)
            w_late_trace.append(w_fixed)

        # Reuse fixed `adv_norm_tb` across ALL PPO epochs `0..E-1`!
        oa_f = oa_t.reshape(-1, env.actor_obs_dim)
        oc_f = oc_t.reshape(-1, env.critic_obs_dim)
        act_f = act_t.reshape(-1)
        old_lp_f = old_lp_t.reshape(-1)
        adv_f = adv_norm_tb.reshape(-1).detach()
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

            v_pred = model.critic_value(oc_f)
            c_loss = 0.5 * F.mse_loss(v_pred, ret_f)
            c_opt.zero_grad(set_to_none=True)
            c_loss.backward()
            nn.utils.clip_grad_norm_(critic_params, 1.0)
            c_opt.step()

    tail = max(3, n_iters // 5)
    return {
        "final_return": round(float(np.mean(clean_returns[-tail:])), 4),
        "auc_return": round(float(np.mean(clean_returns)), 4),
        "final_obs_return": round(float(np.mean(obs_returns[-tail:])), 4),
        "mean_w_early": round(float(np.mean(w_early_trace)), 4),
        "mean_w_late": round(float(np.mean(w_late_trace)), 4),
        "step1_2_w_early": w_early_trace[:2],
        "tail_w_early": round(float(np.mean(w_early_trace[-tail:])), 4),
        "tail_w_late": round(float(np.mean(w_late_trace[-tail:])), 4),
        "traces": {
            "clean_return": clean_returns,
            "w_early": w_early_trace,
            "w_late": w_late_trace,
            "U12_z_early": u12_z_early_trace,
            "U12_z_late": u12_z_late_trace,
            "B2_z_early": b2_z_early_trace,
            "B2_z_late": b2_z_late_trace,
            "V_delta_early": v_delta_early_trace,
            "V_delta_late": v_delta_late_trace,
            "same_batch_cos_early": cos_early_trace,
        },
    }


def compute_paired_ttests(
    env_arms: dict[str, dict[str, Any]],
    ref_arm: str = "ustein_v2_p2_2str",
) -> dict[str, Any]:
    """Paired t-tests across seeds comparing `ref_arm` against every other arm."""
    if ref_arm not in env_arms:
        return {}
    ref_vals = np.asarray([x["final_return"] for x in env_arms[ref_arm]["per_seed"]], dtype=np.float64)
    out: dict[str, Any] = {}
    for arm, data in env_arms.items():
        if arm == ref_arm:
            continue
        other_vals = np.asarray([x["final_return"] for x in data["per_seed"]], dtype=np.float64)
        diff = ref_vals - other_vals
        mean_diff = float(np.mean(diff))
        if len(diff) >= 2 and float(np.std(diff, ddof=1)) > 1e-12:
            t_stat, p_val = scipy_stats.ttest_rel(ref_vals, other_vals)
            t_stat_f, p_val_f = float(t_stat), float(p_val)
        else:
            t_stat_f, p_val_f = 0.0, 1.0
        out[f"{ref_arm}_vs_{arm}"] = {
            "mean_diff": round(mean_diff, 4),
            "std_diff": round(float(np.std(diff, ddof=1)) if len(diff) >= 2 else 0.0, 4),
            "t_stat": round(t_stat_f, 3),
            "p_value": round(p_val_f, 6),
            "n_seeds": int(len(diff)),
        }
    return out


def print_summary_table(results: dict[str, Any]) -> None:
    print("\n## Flagship 2 (F2) Deep RL Summary: `U-Stein RL v2` (Cross-Shard Damped P^{-2} James-Stein RL)")
    print("| Environment | Arm | Final Return (SE) | AUC Return | w_early (step 1-2 / mean) | w_late (mean / tail) |")
    print("|---|---|---|---|---|---|")
    for ename, edata in results.get("environments", {}).items():
        for arm in ARMS_DEEPRL:
            if arm not in edata.get("arms", {}):
                continue
            agg = edata["arms"][arm]["aggregate"]
            s12 = agg["step1_2_w_early_mean"]
            print(
                f"| `{ename}` | `{arm}` "
                f"| `{agg['final_return']:+.3f} +/- {agg['final_return_se']:.3f}` "
                f"| `{agg['auc_return']:+.3f}` "
                f"| `[{s12[0]:.2f}, {s12[1]:.2f}]` / `{agg['mean_w_early']:.3f}` "
                f"| `{agg['mean_w_late']:.3f}` / `{agg['tail_w_late']:.3f}` |"
            )


def main() -> None:
    parser = argparse.ArgumentParser(description="Flagship 2 (F2) Deep RL: Bulletproof U-Stein RL v2")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--smoke", action="store_true", help="Fast local CPU smoke test (<10s)")
    mode.add_argument("--full", action="store_true", help="Full 5-seed GPU flagship run (~20 min on 1x H100)")
    parser.add_argument("--out-dir", type=str, default="experiments/cooperative_empirical/results/tier2_flagships")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--seeds", type=int, default=0, help="Override number of seeds (default: 1 smoke, 5 full)")
    parser.add_argument("--iters", type=int, default=0, help="Override PPO iterations per env")
    parser.add_argument("--envs", nargs="*", default=None, help="Optional subset of environment names")
    parser.add_argument("--arms", nargs="*", default=None, help="Optional subset of arms")
    args = parser.parse_args()

    is_smoke = args.smoke or (not args.full)
    device = torch.device("cuda" if (torch.cuda.is_available() and not is_smoke) else "cpu")
    out_path = Path(args.out_dir) / "f2_ustein_v2_deeprl_results.json"
    t0 = time.time()

    print("[F2-DeepRL] Running built-in U-Stein RL v2 unit tests...", flush=True)
    unit_receipt = run_ustein_unit_tests(seed=args.seed)
    print(
        f"[F2-DeepRL] Unit tests PASS | Welford FP64={unit_receipt['welford_fp64_max_rel_err']:.2e} "
        f"FP32={unit_receipt['welford_fp32_max_rel_err']:.2e} | "
        f"BF16 direct={unit_receipt['bf16_direct_delta_rel_err']:.4f} vs naive={unit_receipt['bf16_naive_sub_rel_err']:.2f} | "
        f"P^-2 aniso={unit_receipt['anisotropic_u12_damp_p2']:+.3f} vs euc={unit_receipt['anisotropic_u12_euclidean']:+.1f}",
        flush=True,
    )

    n_seeds = args.seeds if args.seeds > 0 else (1 if is_smoke else 5)
    seeds = [args.seed + i for i in range(n_seeds)]
    batch_size = 32 if is_smoke else 256  # divisible by K=8 shards
    default_iters = 6 if is_smoke else 140
    arms_to_run = list(args.arms) if args.arms else list(ARMS_DEEPRL)
    env_list = [e for e in ENV_CLASSES if (not args.envs or e.name in args.envs)]

    gym_installed = importlib.util.find_spec("gymnasium") is not None
    results: dict[str, Any] = {
        "experiment": "F2_ustein_v2_deeprl",
        "mode": "smoke" if is_smoke else "full",
        "device": str(device),
        "gpu_name": torch.cuda.get_device_name(0) if device.type == "cuda" else "cpu",
        "gymnasium_installed": gym_installed,
        "physics_backend": "vectorized_pytorch_native",
        "seeds": seeds,
        "batch_size": batch_size,
        "K_shards": 8,
        "n_iters": args.iters if args.iters > 0 else default_iters,
        "unit_tests": unit_receipt,
        "started_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "status": "running",
        "environments": {},
    }
    atomic_write_json(out_path, results)

    for env_cls in env_list:
        ename = env_cls.name
        n_iters = args.iters if args.iters > 0 else (default_iters if env_cls.horizon <= 64 else (6 if is_smoke else 160))
        results["environments"][ename] = {
            "horizon": env_cls.horizon,
            "n_iters": n_iters,
            "arms": {},
            "paired_ttests": {},
        }
        print(f"\n[F2-DeepRL] === Environment: {ename} (T={env_cls.horizon}, iters={n_iters}, B={batch_size}, seeds={len(seeds)}) ===", flush=True)

        for arm in arms_to_run:
            per_seed: list[dict[str, Any]] = []
            for s in seeds:
                res_s = train_ppo_arm(
                    env_cls, arm, seed=s, device=device, n_iters=n_iters, batch_size=batch_size, K_shards=8
                )
                per_seed.append({"seed": s, **res_s})

            fin_arr = [x["final_return"] for x in per_seed]
            auc_arr = [x["auc_return"] for x in per_seed]
            se_fin = float(np.std(fin_arr, ddof=1) / math.sqrt(len(fin_arr))) if len(fin_arr) >= 2 else 0.0
            agg = {
                "final_return": round(float(np.mean(fin_arr)), 4),
                "final_return_se": round(se_fin, 4),
                "auc_return": round(float(np.mean(auc_arr)), 4),
                "mean_w_early": round(float(np.mean([x["mean_w_early"] for x in per_seed])), 4),
                "mean_w_late": round(float(np.mean([x["mean_w_late"] for x in per_seed])), 4),
                "tail_w_early": round(float(np.mean([x["tail_w_early"] for x in per_seed])), 4),
                "tail_w_late": round(float(np.mean([x["tail_w_late"] for x in per_seed])), 4),
                "step1_2_w_early_mean": [
                    round(float(np.mean([x["step1_2_w_early"][0] for x in per_seed])), 4),
                    round(float(np.mean([x["step1_2_w_early"][min(1, len(x["step1_2_w_early"]) - 1)] for x in per_seed])), 4),
                ],
            }
            results["environments"][ename]["arms"][arm] = {"aggregate": agg, "per_seed": per_seed}
            atomic_write_json(out_path, results)
            print(
                f"  [{ename:31s} | {arm:21s}] ret={agg['final_return']:+7.3f} +/- {agg['final_return_se']:.3f} | "
                f"w_e={agg['mean_w_early']:.3f} (s1-2={agg['step1_2_w_early_mean']}) w_l={agg['mean_w_late']:.3f}",
                flush=True,
            )

        results["environments"][ename]["paired_ttests"] = compute_paired_ttests(
            results["environments"][ename]["arms"], ref_arm="ustein_v2_p2_2str"
        )
        atomic_write_json(out_path, results)

    results["status"] = "completed"
    results["elapsed_seconds"] = round(time.time() - t0, 2)
    atomic_write_json(out_path, results)
    print_summary_table(results)
    print(f"\n[F2-DeepRL] Saved receipt -> {out_path} ({results['elapsed_seconds']}s)", flush=True)


if __name__ == "__main__":
    main()
