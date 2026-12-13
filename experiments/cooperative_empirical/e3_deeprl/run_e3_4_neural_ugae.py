#!/usr/bin/env python3
"""Track E3.4 — Neural Critic-Error Profiles e(m), `VC-PPO`, and Zero-Bias Cross-Batch `U-GAE`.

Pure PyTorch + NumPy GPU benchmark suite (5 seeds in --full, 1 seed in --smoke):
  - Part A: High-dimensional (d=1024, SNR=0.03) exact statistical power test comparing
    noisy single-batch cos(g_lam, g_1) (contaminated by shared-rollout covariance) vs.
    our zero-bias Leave-One-Shard-Out Cross-Batch U-Statistic U_hat (K=8 shards).
  - Part B: Real Neural PPO across two vectorized PyTorch control tasks:
      1. `DelayedChain-POMDP` (T=32): Long-horizon delayed verifiable terminal reward
         with early commitment + truncated-context critic aliasing (modeling Long-CoT RLVR).
      2. `DenseControl-PPO` (T=32): Healthy fully-observable dense control (verifying
         zero regression when standard GAE(0.99, 0.95) works cleanly!).
    Profiles:
      * Real neural critic error curve e(m) = E[|V_phi(s_{t+m}) - G_MC(s_{t+m})|] for m=1..16
        alongside exact GAE bias kernel weights gamma*(1-lam)*(gamma*lam)^(m-1).
      * Live single-batch cosine vs. Cross-Batch U-Statistic z-score during PPO training.
      * 4 PPO Arms (gamma=0.99, PPO-clip eps=0.2):
          - `coupled_gae` (lam_v=0.95, lam_pi=0.95)
          - `vc_ppo`      (lam_v=1.00, lam_pi=0.95)
          - `mc_lam1`     (lam_v=1.00, lam_pi=1.00)
          - `u_gae`       (lam_v=1.00, adaptive lam_pi in [0.95, 1.0] via U-stat z-score)
      * Plus lambda_pi sweep in {0.0, 0.5, 0.85, 0.95, 0.99, 1.0} at lam_v=1.0!

Writes atomic incremental JSON receipts to `<out-dir>/e3_4_ugae_results.json`.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


def atomic_write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with tmp.open("w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)
    os.replace(tmp, path)


# =============================================================================
# Part A: Exact High-Dimensional (d=1024, SNR=0.03) U-Statistic vs Cosine Test
# =============================================================================

def run_part_a_ustat_vs_cosine_power(seed: int = 42, n_trials: int = 200) -> dict[str, Any]:
    """Verify Cross-Batch U-Statistic eliminates shared-noise bias & recovers SNR."""
    rng = np.random.default_rng(seed)
    d = 1024
    K = 8  # disjoint shards
    n_mb = 64  # total minibatches split across K shards (8 per shard)
    g_true = np.zeros(d, dtype=np.float64)
    g_true[0] = 1.0  # unit true policy gradient
    # Per-minibatch noise std chosen so ||g_true|| / ||noise|| ~ 0.03 (high-dim PPO regime!)
    # With E[||noise||^2] = d * sigma^2 => sqrt(d)*sigma = 1/0.03 => sigma ~ 1.04
    sigma_1 = 1.04
    sigma_lam = 0.14  # GAE(0.95) has significantly lower variance than MC lambda=1!
    shared_rho = 0.65  # positive shared-rollout correlation between g_lam and g_1 noise!

    out: dict[str, Any] = {"d": d, "K_shards": K, "n_minibatches": n_mb, "regimes": {}}
    for name, alignment in [("healthy_gae_+0.9", 0.9), ("reversed_gae_-0.3", -0.3), ("orthogonal_0.0", 0.0)]:
        cos_means, cos_zs, u_means, u_zs = [], [], [], []
        for _ in range(n_trials):
            # Generate correlated noise on shared trajectories across n_mb independent minibatches
            eps_shared = rng.normal(0.0, 1.0, size=(n_mb, d))
            eps_ind_1 = rng.normal(0.0, 1.0, size=(n_mb, d))
            eps_ind_l = rng.normal(0.0, 1.0, size=(n_mb, d))
            noise_1 = sigma_1 * (math.sqrt(shared_rho) * eps_shared + math.sqrt(1.0 - shared_rho) * eps_ind_1)
            noise_l = sigma_lam * (math.sqrt(shared_rho) * eps_shared + math.sqrt(1.0 - shared_rho) * eps_ind_l)

            g1_mb = g_true[None, :] + noise_1
            gl_mb = alignment * g_true[None, :] + noise_l

            # 1. Naive single-batch cosine (biased POSITIVE by shared noise!)
            dots = np.sum(gl_mb * g1_mb, axis=1)
            norms = np.linalg.norm(gl_mb, axis=1) * np.linalg.norm(g1_mb, axis=1) + 1e-12
            cos_vals = dots / norms
            cos_m = float(np.mean(cos_vals))
            cos_se = float(np.std(cos_vals, ddof=1) / math.sqrt(n_mb))
            cos_means.append(cos_m)
            cos_zs.append(cos_m / max(cos_se, 1e-12))

            # 2. Zero-bias Leave-One-Shard-Out Cross-Batch U-Statistic (K shards)
            g1_sh = g1_mb.reshape(K, n_mb // K, d).mean(axis=1)  # [K, d]
            gl_sh = gl_mb.reshape(K, n_mb // K, d).mean(axis=1)  # [K, d]
            gl_tot = gl_sh.sum(axis=0, keepdims=True)
            u_c = np.zeros(K, dtype=np.float64)
            for c in range(K):
                gl_loo = (gl_tot[0] - gl_sh[c]) / (K - 1)
                u_c[c] = float(np.dot(gl_loo, g1_sh[c]))
            u_m = float(np.mean(u_c))
            u_se = float(np.std(u_c, ddof=1) / math.sqrt(K))
            u_means.append(u_m)
            u_zs.append(u_m / max(u_se, 1e-12))

        out["regimes"][name] = {
            "true_inner_product": alignment,
            "single_batch_cos_mean": round(float(np.mean(cos_means)), 5),
            "single_batch_cos_std": round(float(np.std(cos_means)), 5),
            "single_batch_cos_mean_z": round(float(np.mean(cos_zs)), 2),
            "u_stat_mean": round(float(np.mean(u_means)), 4),
            "u_stat_std": round(float(np.std(u_means)), 4),
            "u_stat_mean_z": round(float(np.mean(u_zs)), 2),
            "u_stat_detect_correct_sign_pct": round(
                100.0 * float(np.mean([(z > 1.96 if alignment > 0 else (z < -1.96 if alignment < 0 else abs(z) < 1.96)) for z in u_zs])),
                1,
            ),
            "cos_detect_correct_sign_pct": round(
                100.0 * float(np.mean([(z > 1.96 if alignment > 0 else (z < -1.96 if alignment < 0 else abs(z) < 1.96)) for z in cos_zs])),
                1,
            ),
        }
    return out


# =============================================================================
# Part B: Vectorized PyTorch Control Tasks + Real Neural PPO & Critic Profiling
# =============================================================================

class DelayedChainPOMDP:
    """Long-horizon delayed-reward POMDP with truncated critic context (Long-CoT RLVR model).

    Horizon T=32, discrete actions A=3 (0: commit-left, 1: commit-right, 2: shortcut/temptation).
    - At t=0..2, cue c in {-1, +1} indicates correct early commitment (action 0 if c=-1, 1 if c=+1).
    - Taking shortcut action 2 early gives an immediate +0.25 trap reward, while setting
      `feasible = 0` so terminal verifiable reward R_T = +4.5 cannot be earned!
    - Actor observes [phase_sin, phase_cos, cue_mem, progress, pos, distractor_1..3] (8D).
    - Critic observes a TRUNCATED context window (loses cue_mem / commitment trace during
      mid-horizon steps t in [5, 24] due to sliding-window context truncation, causing
      genuine mid-horizon neural critic error e(m) growth at m=4..16!).
    """
    name = "DelayedChain-POMDP"
    actor_obs_dim = 8
    critic_obs_dim = 8
    num_actions = 3
    horizon = 32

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

        # Actor retains full commitment cue & progress
        obs_a = torch.stack([
            p_sin, p_cos, self.cue, self.commit_score / 3.0, self.pos,
            dist[:, 0], dist[:, 1], dist[:, 2],
        ], dim=-1)

        # Critic sees truncated context: during mid-horizon t in [5, 24], early commitment
        # trace is masked out by sliding window (simulating long-CoT context aliasing!)
        in_alias = (5 <= self.t <= 24)
        c_cue = torch.zeros_like(self.cue) if in_alias else self.cue
        c_prog = torch.zeros_like(self.commit_score) if in_alias else (self.commit_score / 3.0)
        obs_c = torch.stack([
            p_sin, p_cos, c_cue, c_prog, self.pos,
            dist[:, 0], dist[:, 1], dist[:, 2],
        ], dim=-1)
        return obs_a, obs_c

    def step(self, action: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        rew = torch.zeros(self.B, device=self.device)
        if self.t < 3:
            target_act = torch.where(self.cue < 0, torch.zeros_like(action), torch.ones_like(action))
            correct = (action == target_act).float()
            shortcut = (action == 2).float()
            self.commit_score = self.commit_score + correct - shortcut
            # Taking shortcut gives tempting immediate reward (+0.28) but kills terminal feasibility!
            rew = rew + 0.28 * shortcut - 0.04 * correct
            self.feasible = self.feasible * (1.0 - shortcut) * torch.where(correct > 0.5, torch.ones_like(correct), 0.35 * torch.ones_like(correct))
        else:
            # Mid/late phase: maintain balance near pos=0 using actions 0 (-0.2), 1 (+0.2), 2 (0.0)
            delta = torch.where(action == 0, -0.22, torch.where(action == 1, 0.22, 0.0))
            drift = 0.12 * torch.randn((self.B,), generator=self.gen, device=self.device)
            self.pos = (self.pos + delta + drift).clamp(-1.5, 1.5)
            rew = rew - 0.02 * (self.pos ** 2)

        self.t += 1
        done = torch.full((self.B,), float(self.t >= self.horizon), device=self.device)
        if self.t >= self.horizon:
            # Delayed verifiable terminal reward!
            in_bounds = (self.pos.abs() < 0.85).float()
            rew = rew + 4.5 * self.feasible * in_bounds
        obs_a, obs_c = self._observe()
        return obs_a, obs_c, rew, done


class DenseControlEnv:
    """Healthy fully-observable dense-reward 4D discrete control task (T=32, A=3)."""
    name = "DenseControl-PPO"
    actor_obs_dim = 6
    critic_obs_dim = 6
    num_actions = 3
    horizon = 32

    def __init__(self, batch_size: int, device: torch.device, seed: int = 0) -> None:
        self.B = batch_size
        self.device = device
        self.gen = torch.Generator(device=device)
        self.gen.manual_seed(seed)

    def reset(self) -> tuple[torch.Tensor, torch.Tensor]:
        self.t = 0
        self.x = torch.empty((self.B,), device=self.device).uniform_(-1.0, 1.0, generator=self.gen)
        self.v = torch.empty((self.B,), device=self.device).uniform_(-0.3, 0.3, generator=self.gen)
        self.target = torch.empty((self.B,), device=self.device).uniform_(-0.8, 0.8, generator=self.gen)
        return self._observe()

    def _observe(self) -> tuple[torch.Tensor, torch.Tensor]:
        phase = float(self.t) / float(self.horizon)
        obs = torch.stack([
            self.x, self.v, self.target, self.target - self.x,
            torch.full((self.B,), phase, device=self.device),
            torch.full((self.B,), 1.0 - phase, device=self.device),
        ], dim=-1)
        return obs, obs

    def step(self, action: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        u = torch.where(action == 0, -1.0, torch.where(action == 1, 1.0, 0.0))
        self.v = (0.85 * self.v + 0.18 * u).clamp(-1.5, 1.5)
        self.x = (self.x + 0.20 * self.v).clamp(-1.5, 1.5)
        rew = 0.40 - 0.35 * ((self.x - self.target) ** 2) - 0.03 * (self.v ** 2)
        self.t += 1
        done = torch.full((self.B,), float(self.t >= self.horizon), device=self.device)
        oa, oc = self._observe()
        return oa, oc, rew, done


class SeparateActorCritic(nn.Module):
    def __init__(self, a_dim: int, c_dim: int, n_actions: int, hidden: int = 64) -> None:
        super().__init__()
        self.actor = nn.Sequential(
            nn.Linear(a_dim, hidden), nn.Tanh(),
            nn.Linear(hidden, hidden), nn.Tanh(),
            nn.Linear(hidden, n_actions),
        )
        self.critic = nn.Sequential(
            nn.Linear(c_dim, hidden), nn.Tanh(),
            nn.Linear(hidden, hidden), nn.Tanh(),
            nn.Linear(hidden, 1),
        )

    def actor_logits(self, obs_a: torch.Tensor) -> torch.Tensor:
        return self.actor(obs_a)

    def critic_value(self, obs_c: torch.Tensor) -> torch.Tensor:
        return self.critic(obs_c).squeeze(-1)


def compute_gae_tensor(
    rewards: torch.Tensor,   # [T, B]
    values: torch.Tensor,    # [T, B]
    dones: torch.Tensor,     # [T, B]
    gamma: float,
    lam: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    T, B = rewards.shape
    adv = torch.zeros_like(rewards)
    last_gae = torch.zeros(B, device=rewards.device)
    for t in range(T - 1, -1, -1):
        next_v = values[t + 1] if t + 1 < T else torch.zeros(B, device=rewards.device)
        not_done = 1.0 - dones[t]
        delta = rewards[t] + gamma * not_done * next_v - values[t]
        last_gae = delta + gamma * lam * not_done * last_gae
        adv[t] = last_gae
    returns = adv + values
    return adv, returns


def compute_cross_batch_u_stat(
    model: SeparateActorCritic,
    obs_a: torch.Tensor,    # [T, B, Da]
    actions: torch.Tensor,  # [T, B]
    adv_lam: torch.Tensor,  # [T, B]
    adv_mc: torch.Tensor,   # [T, B]
    K: int = 8,
) -> dict[str, float]:
    """Compute Leave-One-Shard-Out Cross-Batch U-Statistic & single-batch cosine on K disjoint shards."""
    T, B = actions.shape
    shard_b = B // K
    actor_params = list(model.actor.parameters())

    g_lam_shards = []
    g_mc_shards = []
    cos_list = []

    for c in range(K):
        sl = slice(c * shard_b, (c + 1) * shard_b)
        oa_c = obs_a[:, sl].reshape(-1, obs_a.shape[-1])
        ac_c = actions[:, sl].reshape(-1)
        al_c = adv_lam[:, sl].reshape(-1)
        am_c = adv_mc[:, sl].reshape(-1)
        # Standardize advantages minimally by shared global std (no per-shard leakage!)
        al_c = al_c / (adv_lam.std() + 1e-6)
        am_c = am_c / (adv_mc.std() + 1e-6)

        logits = model.actor_logits(oa_c)
        logp = F.log_softmax(logits, dim=-1).gather(-1, ac_c.unsqueeze(-1)).squeeze(-1)

        loss_l = (logp * al_c.detach()).mean()
        loss_m = (logp * am_c.detach()).mean()
        gl = torch.autograd.grad(loss_l, actor_params, retain_graph=True)
        gm = torch.autograd.grad(loss_m, actor_params, retain_graph=False)
        vl = torch.cat([g.reshape(-1) for g in gl]).detach()
        vm = torch.cat([g.reshape(-1) for g in gm]).detach()
        g_lam_shards.append(vl)
        g_mc_shards.append(vm)
        cos_c = float(torch.dot(vl, vm).item() / (vl.norm().item() * vm.norm().item() + 1e-12))
        cos_list.append(cos_c)

    gl_mat = torch.stack(g_lam_shards, dim=0)  # [K, D]
    gm_mat = torch.stack(g_mc_shards, dim=0)   # [K, D]
    diff_mat = gm_mat - gl_mat                 # [K, D]: bias + diff noise
    gl_sum = gl_mat.sum(dim=0)
    diff_sum = diff_mat.sum(dim=0)
    u_vals = []
    bias_u_vals = []
    for c in range(K):
        gl_loo = (gl_sum - gl_mat[c]) / float(K - 1)
        u_vals.append(float(torch.dot(gl_loo, gm_mat[c]).item()))
        # Zero-bias U-statistic for ||E[g_1 - g_lam]||^2 = ||Bias(g_lam)||^2!
        diff_loo = (diff_sum - diff_mat[c]) / float(K - 1)
        bias_u_vals.append(float(torch.dot(diff_loo, diff_mat[c]).item()))
    u_arr = np.asarray(u_vals, dtype=np.float64)
    u_mean = float(np.mean(u_arr))
    u_se = float(np.std(u_arr, ddof=1) / math.sqrt(K))
    b_arr = np.asarray(bias_u_vals, dtype=np.float64)
    b_mean = float(np.mean(b_arr))
    b_se = float(np.std(b_arr, ddof=1) / math.sqrt(K))
    cos_arr = np.asarray(cos_list, dtype=np.float64)
    cos_mean = float(np.mean(cos_arr))
    cos_se = float(np.std(cos_arr, ddof=1) / math.sqrt(K))
    return {
        "u_stat": u_mean,
        "u_se": u_se,
        "u_z": u_mean / max(u_se, 1e-12),
        "bias_u_stat": b_mean,
        "bias_u_z": b_mean / max(b_se, 1e-12),
        "single_batch_cos": cos_mean,
        "single_batch_cos_z": cos_mean / max(cos_se, 1e-12),
    }


def profile_critic_error_vs_horizon(
    rewards: torch.Tensor,  # [T, B]
    values: torch.Tensor,   # [T, B]
    gamma: float,
    max_m: int = 16,
) -> dict[str, list[float]]:
    """Measure real neural critic error e(m) = E[|V_phi(s_{t+m}) - G_MC(s_{t+m})|] for m=1..16."""
    T, B = rewards.shape
    mc_ret = torch.zeros_like(rewards)
    g = torch.zeros(B, device=rewards.device)
    for t in range(T - 1, -1, -1):
        g = rewards[t] + gamma * g
        mc_ret[t] = g
    abs_err = (values - mc_ret).abs()  # [T, B]
    signed_err = values - mc_ret
    # Evaluate error at horizon offset m from early decision states t in [0, 3]
    e_m: list[float] = []
    signed_m: list[float] = []
    gae_kernel_095: list[float] = []
    for m in range(1, max_m + 1):
        # Average |V(s_{t+m}) - G(s_{t+m})| over early anchor states t=0..3
        t_hi = min(4, T - m)
        if t_hi <= 0:
            e_m.append(0.0)
            signed_m.append(0.0)
        else:
            e_m.append(round(float(abs_err[m : m + t_hi].mean().item()), 5))
            signed_m.append(round(float(signed_err[m : m + t_hi].mean().item()), 5))
        gae_kernel_095.append(round(gamma * (1.0 - 0.95) * ((gamma * 0.95) ** (m - 1)), 5))
    return {"m": list(range(1, max_m + 1)), "e_m_abs": e_m, "e_m_signed": signed_m, "gae_bias_kernel_095": gae_kernel_095}


def train_ppo_arm(
    env_cls: type,
    arm: str,
    seed: int,
    device: torch.device,
    n_iters: int,
    batch_size: int,
    fixed_lam_pi: float | None = None,
    fixed_lam_v: float | None = None,
) -> dict[str, Any]:
    torch.manual_seed(seed)
    np.random.seed(seed)
    env = env_cls(batch_size=batch_size, device=device, seed=seed)
    model = SeparateActorCritic(env.actor_obs_dim, env.critic_obs_dim, env.num_actions, hidden=64).to(device)
    a_opt = torch.optim.Adam(model.actor.parameters(), lr=2.5e-3)
    c_opt = torch.optim.Adam(model.critic.parameters(), lr=3e-3)
    gamma = 0.99

    if fixed_lam_pi is not None and fixed_lam_v is not None:
        lam_pi, lam_v = fixed_lam_pi, fixed_lam_v
    elif arm == "coupled_gae":
        lam_pi, lam_v = 0.95, 0.95
    elif arm == "vc_ppo":
        lam_pi, lam_v = 0.95, 1.00
    elif arm == "mc_lam1":
        lam_pi, lam_v = 1.00, 1.00
    elif arm == "u_gae":
        lam_pi, lam_v = 0.95, 1.00
    else:
        raise ValueError(f"Unknown arm: {arm}")

    ep_returns: list[float] = []
    lam_pi_hist: list[float] = []
    u_z_hist: list[float] = []
    cos_z_hist: list[float] = []
    u_stat_hist: list[float] = []
    cos_hist: list[float] = []
    critic_profile: dict[str, list[float]] | None = None
    low_z_streak = 0

    for it in range(1, n_iters + 1):
        oa, oc = env.reset()
        oa_l, oc_l, act_l, logp_l, val_l, rew_l, done_l = [], [], [], [], [], [], []
        with torch.no_grad():
            for _t in range(env.horizon):
                logits = model.actor_logits(oa)
                dist = torch.distributions.Categorical(logits=logits)
                act = dist.sample()
                lp = dist.log_prob(act)
                val = model.critic_value(oc)
                noa, noc, rew, done = env.step(act)
                oa_l.append(oa); oc_l.append(oc); act_l.append(act)
                logp_l.append(lp); val_l.append(val); rew_l.append(rew); done_l.append(done)
                oa, oc = noa, noc

        oa_t = torch.stack(oa_l)       # [T, B, Da]
        oc_t = torch.stack(oc_l)       # [T, B, Dc]
        act_t = torch.stack(act_l)     # [T, B]
        old_lp_t = torch.stack(logp_l) # [T, B]
        val_t = torch.stack(val_l)     # [T, B]
        rew_t = torch.stack(rew_l)     # [T, B]
        done_t = torch.stack(done_l)   # [T, B]

        ep_returns.append(float(rew_t.sum(dim=0).mean().item()))

        adv_pi, _ = compute_gae_tensor(rew_t, val_t, done_t, gamma=gamma, lam=lam_pi)
        _, ret_v = compute_gae_tensor(rew_t, val_t, done_t, gamma=gamma, lam=lam_v)
        adv_mc, _ = compute_gae_tensor(rew_t, val_t, done_t, gamma=gamma, lam=1.0)

        # Profile critic error e(m) at mid-training
        if it == max(1, n_iters // 2):
            critic_profile = profile_critic_error_vs_horizon(rew_t, val_t, gamma=gamma, max_m=16)

        # Cross-Batch U-Statistic diagnostic every 4 iters (and every iter for u_gae)
        if arm == "u_gae" or it % 4 == 0:
            diag = compute_cross_batch_u_stat(model, oa_t, act_t, adv_pi, adv_mc, K=8)
            u_z_hist.append(diag["u_z"])
            cos_z_hist.append(diag["single_batch_cos_z"])
            u_stat_hist.append(diag["u_stat"])
            cos_hist.append(diag["single_batch_cos"])

            if arm == "u_gae":
                # Critic-calibrated adaptive lambda_pi using BOTH zero-bias U-statistics:
                # 1. Alignment reversal (u_z < -1.5), OR
                # 2. Significant non-zero gradient bias ||Bias(g_lam)||^2 (bias_u_z > 2.0)
                if diag["u_z"] < -1.5 or diag["bias_u_z"] > 2.0:
                    low_z_streak += 1
                    if low_z_streak >= 2:
                        lam_pi = min(1.0, 1.0 - 0.4 * (1.0 - lam_pi))
                        if lam_pi > 0.992:
                            lam_pi = 1.0
                else:
                    low_z_streak = 0
                    if diag["u_z"] > 1.5 and diag["bias_u_z"] < 1.0:
                        lam_pi = max(0.95, lam_pi - 0.008)
                adv_pi, _ = compute_gae_tensor(rew_t, val_t, done_t, gamma=gamma, lam=lam_pi)
        lam_pi_hist.append(lam_pi)

        # PPO-Clip epochs (3 epochs on full rollout tensor)
        oa_f = oa_t.reshape(-1, env.actor_obs_dim)
        oc_f = oc_t.reshape(-1, env.critic_obs_dim)
        act_f = act_t.reshape(-1)
        old_lp_f = old_lp_t.reshape(-1)
        adv_f = (adv_pi.reshape(-1) - adv_pi.mean()) / (adv_pi.std() + 1e-6)
        ret_f = ret_v.reshape(-1)

        for _ep in range(3):
            logits = model.actor_logits(oa_f)
            dist = torch.distributions.Categorical(logits=logits)
            new_lp = dist.log_prob(act_f)
            ratio = torch.exp(torch.clamp(new_lp - old_lp_f, -8.0, 8.0))
            surr1 = ratio * adv_f
            surr2 = torch.clamp(ratio, 0.8, 1.2) * adv_f
            a_loss = -torch.minimum(surr1, surr2).mean() - 0.01 * dist.entropy().mean()
            a_opt.zero_grad()
            a_loss.backward()
            nn.utils.clip_grad_norm_(model.actor.parameters(), 1.0)
            a_opt.step()

            v_pred = model.critic_value(oc_f)
            c_loss = 0.5 * F.mse_loss(v_pred, ret_f)
            c_opt.zero_grad()
            c_loss.backward()
            nn.utils.clip_grad_norm_(model.critic.parameters(), 1.0)
            c_opt.step()

    tail = max(3, n_iters // 5)
    return {
        "final_return": round(float(np.mean(ep_returns[-tail:])), 3),
        "auc_return": round(float(np.mean(ep_returns)), 3),
        "mean_lam_pi": round(float(np.mean(lam_pi_hist)), 4),
        "final_lam_pi": round(float(lam_pi_hist[-1]), 4),
        "mean_u_z": round(float(np.mean(u_z_hist)) if u_z_hist else 0.0, 3),
        "min_u_z": round(float(np.min(u_z_hist)) if u_z_hist else 0.0, 3),
        "mean_single_batch_cos": round(float(np.mean(cos_hist)) if cos_hist else 0.0, 4),
        "mean_single_batch_cos_z": round(float(np.mean(cos_z_hist)) if cos_z_hist else 0.0, 3),
        "critic_error_profile_mid": critic_profile,
    }


def print_markdown_summary(results: dict[str, Any]) -> None:
    print("\n## E3.4 Summary: Neural Critic Error Profile e(m), `VC-PPO`, and `U-GAE`")
    pa = results["part_a_ustat_vs_cosine_d1024"]
    print(f"\n### Part A: High-Dim (d={pa['d']}, K={pa['K_shards']}) Cross-Batch U-Statistic vs Single-Batch Cosine")
    print("| Regime | True `<g_lam, g_1>` | Single-Batch cos (z) | **Cross-Batch U-Stat (z)** | U-Stat Correct-Sign % |")
    print("|---|---|---|---|---|")
    for rname, rv in pa["regimes"].items():
        print(
            f"| `{rname}` | `{rv['true_inner_product']:+.2f}` "
            f"| `{rv['single_batch_cos_mean']:+.4f}` (`z={rv['single_batch_cos_mean_z']:+.2f}`) "
            f"| **`{rv['u_stat_mean']:+.3f}` (`z={rv['u_stat_mean_z']:+.2f}`)** "
            f"| **`{rv['u_stat_detect_correct_sign_pct']:.1f}%`** |"
        )

    print("\n### Part B1: Neural PPO Head-to-Head (`coupled_gae`, `vc_ppo`, `mc_lam1`, `u_gae`)")
    print("| Environment | Arm | Final Return | AUC Return | Mean lam_pi | Mean U-Stat z | Mean Single-Batch cos |")
    print("|---|---|---|---|---|---|---|")
    for ename, evals in results.get("part_b_neural_ppo", {}).items():
        for arm, stats in evals.items():
            agg = stats["aggregate"]
            print(
                f"| `{ename}` | `{arm}` | `{agg['final_return']:+.3f} +/- {agg['final_return_se']:.3f}` "
                f"| `{agg['auc_return']:+.3f}` | `{agg['mean_lam_pi']:.4f}` "
                f"| `{agg['mean_u_z']:+.2f}` | `{agg['mean_single_batch_cos']:+.4f}` |"
            )

    if "part_b2_lambda_sweep_delayed_chain" in results:
        print("\n### Part B2: DelayedChain-POMDP `lambda_pi` Sweep (at fixed `lambda_v = 1.0`, testing `VC-PPO` §2.2)")
        print("| `lambda_pi` | Final Return | AUC Return | Mean U-Stat z |")
        print("|---|---|---|---|")
        for lkey, lval in results["part_b2_lambda_sweep_delayed_chain"].items():
            agg = lval["aggregate"]
            print(f"| `{lkey}` | `{agg['final_return']:+.3f} +/- {agg['final_return_se']:.3f}` | `{agg['auc_return']:+.3f}` | `{agg['mean_u_z']:+.2f}` |")

    prof = results.get("part_b3_critic_error_profiles", {})
    if prof:
        print("\n### Part B3: Real Neural Critic Error Profile e(m) vs. Horizon m = 1..16")
        print("| Environment | e(m=1) | e(m=4) | e(m=8) | e(m=12) | e(m=16) | Profile Shape |")
        print("|---|---|---|---|---|---|---|")
        for ename, pv in prof.items():
            em = pv["e_m_abs"]
            shape = "Non-monotone mid-horizon bump" if max(em[3:12]) > em[0] * 1.05 else "Monotone / flat decay"
            print(f"| `{ename}` | `{em[0]:.4f}` | `{em[3]:.4f}` | `{em[7]:.4f}` | `{em[11]:.4f}` | `{em[15]:.4f}` | {shape} |")


def main() -> None:
    parser = argparse.ArgumentParser(description="Track E3.4: Neural GAE, VC-PPO & Cross-Batch U-GAE")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--smoke", action="store_true", help="Fast CPU smoke test (<20s)")
    mode.add_argument("--full", action="store_true", help="Full 5-seed GPU flagship run")
    parser.add_argument("--out-dir", type=str, default="results/e3_deeprl")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    is_smoke = args.smoke or (not args.full)
    device = torch.device("cuda" if (torch.cuda.is_available() and not is_smoke) else "cpu")
    out_path = Path(args.out_dir) / "e3_4_ugae_results.json"
    t0 = time.time()

    results: dict[str, Any] = {
        "experiment": "E3.4_neural_gae_vcppo_ugae",
        "mode": "smoke" if is_smoke else "full",
        "device": str(device),
        "started_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "status": "running",
        "part_b_neural_ppo": {},
        "part_b2_lambda_sweep_delayed_chain": {},
        "part_b3_critic_error_profiles": {},
    }
    atomic_write_json(out_path, results)

    print("[E3.4] Running Part A: d=1024 Cross-Batch U-Statistic vs Single-Batch Cosine power test...")
    results["part_a_ustat_vs_cosine_d1024"] = run_part_a_ustat_vs_cosine_power(
        seed=args.seed, n_trials=40 if is_smoke else 250
    )
    atomic_write_json(out_path, results)

    seeds = [args.seed] if is_smoke else [args.seed + i for i in range(5)]
    n_iters = 28 if is_smoke else 140
    batch_size = 64 if is_smoke else 256  # divisible by K=8 shards!
    arms = ["coupled_gae", "vc_ppo", "mc_lam1", "u_gae"]

    print(f"[E3.4] Running Part B1: Neural PPO ({len(seeds)} seeds, iters={n_iters}, batch={batch_size}, device={device})...")
    for env_cls in (DelayedChainPOMDP, DenseControlEnv):
        ename = env_cls.name
        results["part_b_neural_ppo"][ename] = {}
        for arm in arms:
            per_seed = [
                {"seed": s, **train_ppo_arm(env_cls, arm, seed=s, device=device, n_iters=n_iters, batch_size=batch_size)}
                for s in seeds
            ]
            agg = {
                "final_return": round(float(np.mean([x["final_return"] for x in per_seed])), 3),
                "final_return_se": round(float(np.std([x["final_return"] for x in per_seed]) / math.sqrt(len(per_seed))), 3),
                "auc_return": round(float(np.mean([x["auc_return"] for x in per_seed])), 3),
                "mean_lam_pi": round(float(np.mean([x["mean_lam_pi"] for x in per_seed])), 4),
                "mean_u_z": round(float(np.mean([x["mean_u_z"] for x in per_seed])), 3),
                "mean_single_batch_cos": round(float(np.mean([x["mean_single_batch_cos"] for x in per_seed])), 4),
                "mean_single_batch_cos_z": round(float(np.mean([x["mean_single_batch_cos_z"] for x in per_seed])), 3),
            }
            results["part_b_neural_ppo"][ename][arm] = {"aggregate": agg, "per_seed": per_seed}
            if arm == "mc_lam1":
                # Average critic error profile e(m) across seeds on an active learning policy
                profs = [x["critic_error_profile_mid"] for x in per_seed if x["critic_error_profile_mid"] is not None]
                if profs:
                    results["part_b3_critic_error_profiles"][ename] = {
                        "m": profs[0]["m"],
                        "e_m_abs": [round(float(np.mean([p["e_m_abs"][i] for p in profs])), 5) for i in range(16)],
                        "e_m_signed": [round(float(np.mean([p["e_m_signed"][i] for p in profs])), 5) for i in range(16)],
                        "gae_bias_kernel_095": profs[0]["gae_bias_kernel_095"],
                    }
            atomic_write_json(out_path, results)
            print(f"  [E3.4] {ename:18s} {arm:12s} | ret={agg['final_return']:+6.3f} u_z={agg['mean_u_z']:+5.2f} lam={agg['mean_lam_pi']:.4f}")

    # Part B2: lambda_pi sweep at fixed lambda_v = 1.0 on DelayedChain-POMDP
    lam_grid = [0.0, 0.95, 1.0] if is_smoke else [0.0, 0.50, 0.85, 0.95, 0.99, 1.00]
    print(f"[E3.4] Running Part B2: DelayedChain lambda_pi sweep {lam_grid}...")
    for lp in lam_grid:
        lkey = f"lam_pi={lp:.2f}"
        per_seed = [
            {
                "seed": s,
                **train_ppo_arm(
                    DelayedChainPOMDP, "vc_ppo", seed=s, device=device,
                    n_iters=n_iters, batch_size=batch_size, fixed_lam_pi=lp, fixed_lam_v=1.0,
                ),
            }
            for s in seeds
        ]
        agg = {
            "final_return": round(float(np.mean([x["final_return"] for x in per_seed])), 3),
            "final_return_se": round(float(np.std([x["final_return"] for x in per_seed]) / math.sqrt(len(per_seed))), 3),
            "auc_return": round(float(np.mean([x["auc_return"] for x in per_seed])), 3),
            "mean_u_z": round(float(np.mean([x["mean_u_z"] for x in per_seed])), 3),
        }
        results["part_b2_lambda_sweep_delayed_chain"][lkey] = {"aggregate": agg, "per_seed": per_seed}
        atomic_write_json(out_path, results)

    results["status"] = "completed"
    results["elapsed_seconds"] = round(time.time() - t0, 2)
    atomic_write_json(out_path, results)
    print_markdown_summary(results)
    print(f"\n[E3.4] Saved receipt -> {out_path} ({results['elapsed_seconds']}s)")


if __name__ == "__main__":
    main()
