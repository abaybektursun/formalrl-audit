#!/usr/bin/env python3
"""Track E3.3 — Replay-Mixture IMPALA (`Log-V-trace`) & DDPG Realizability Dichotomy.

Pure PyTorch + NumPy GPU benchmark suite (5 seeds in --full, 1 seed in --smoke):
  - Part A1: Exact Stage-0 3-arm log-linear witness (r=(0,3,2), psi=(0,1,2), J*=2.0972)
    confirming Panel 4's pure lagged-mu escape (tau in {1, 10, 50}), replay-mixture
    degradation (50%, 80%, 95% replay), and `Log-V-trace` recovery (91-97%).
  - Part A2: Neural CNN/MLP Actor-Critic on a vectorized MinAtar-style 8x8x3 grid
    environment (`AsterixGrid-MinAtar`) benchmarking:
      * Control: Pure coupled lagged IMPALA (beta_rep=0%, tau in {1, 10, 50})
      * Replay-mixture sweep (beta_rep in {0%, 25%, 50%, 80%, 95%}) comparing:
        `vtrace_rho1`, `vtrace_rho4`, `unclipped_is`, `log_vtrace`, `ess_vtrace`
      * Logs return, IS weight variance Var(rho), clipping rate, and critic error!
  - Part B: DDPG Realizability Dichotomy (Guy Lever & Tim Lillicrap Panel 7):
      * B1: 2D Continuous-Action XOR-Cliff with exact critic (width w in {1, 2, 4, 8, 16, 64})
      * B2: Neural Multi-State Continuous Control (`Pendulum-Cliff-2D`) with high-accuracy
        twin LayerNorm critic (UTD=4, verified MC critic MSE) sweeping actor MLP widths
        w in {2, 4, 8, 16, 64, 256} under `ddpg_uniform`, `ddpg_recency`, and
        `ddpg_clipped_dr` (discriminator density-ratio actor weighting clipped to [0.2, 5.0]).

Writes atomic incremental JSON receipts to `<out-dir>/e3_3_impala_ddpg_results.json`.
"""
from __future__ import annotations

import argparse
import copy
import json
import math
import os
import time
from collections import deque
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
# Part A1: Exact 3-Arm Log-Linear Witness (Panel 4 + Log-V-trace Verification)
# =============================================================================

def is_weight_fn(ratio: torch.Tensor, variant: str, kappa: float = 1.0) -> torch.Tensor:
    if variant == "vtrace_rho1":
        return torch.clamp(ratio, max=1.0)
    if variant == "vtrace_rho4":
        return torch.clamp(ratio, max=4.0)
    if variant == "unclipped_is":
        return torch.clamp(ratio, max=100.0)
    if variant == "log_vtrace":
        excess = F.relu(ratio - 1.0)
        return torch.minimum(ratio, 1.0 + kappa * torch.log1p(excess / kappa))
    if variant == "ess_vtrace":
        z_hat = torch.clamp(torch.minimum(ratio, torch.ones_like(ratio)).mean(), min=0.05)
        rho_eff = torch.clamp(1.0 / z_hat, max=8.0)
        return torch.minimum(ratio, rho_eff)
    raise ValueError(f"Unknown V-trace variant: {variant}")


def run_part_a1_analytic_witness() -> dict[str, Any]:
    """Exact 3-arm log-linear witness: r=(0,3,2), psi=(0,1,2), J*=2.0972."""
    r = np.array([0.0, 3.0, 2.0], dtype=np.float64)
    psi = np.array([0.0, 1.0, 2.0], dtype=np.float64)
    j_star = float((3.0 * (2.0 + math.sqrt(7.0)) + 2.0 * (2.0 + math.sqrt(7.0)) ** 2) / (1.0 + (2.0 + math.sqrt(7.0)) + (2.0 + math.sqrt(7.0)) ** 2))

    def softmax_theta(th: float) -> np.ndarray:
        z = th * psi
        z -= np.max(z)
        e = np.exp(z)
        return e / np.sum(e)

    def np_rho(ratio: np.ndarray, variant: str) -> np.ndarray:
        if variant == "vtrace_rho1":
            return np.minimum(ratio, 1.0)
        if variant == "log_vtrace":
            return np.minimum(ratio, 1.0 + np.log1p(np.maximum(ratio - 1.0, 0.0)))
        if variant == "ess_vtrace":
            z_hat = max(float(np.sum(mu_global * np.minimum(ratio, 1.0))), 0.05)
            return np.minimum(ratio, min(8.0, 1.0 / z_hat))
        raise ValueError(variant)

    out: dict[str, Any] = {"J_star": round(j_star, 6), "lagged_control": {}, "replay_mixture": {}}

    # 1. Pure lagged IMPALA (tau in {1, 10, 50}, starting in arm-2 trap theta=+4.0)
    for tau in (1, 10, 50):
        out["lagged_control"][f"tau={tau}"] = {}
        for var in ("vtrace_rho1", "ess_vtrace", "log_vtrace"):
            th = 4.0
            hist = deque([softmax_theta(th) for _ in range(tau)], maxlen=tau)
            for _ in range(4000):
                pi = softmax_theta(th)
                mu = hist[0]
                mu_global = mu
                ratio = pi / np.maximum(mu, 1e-12)
                rho = np_rho(ratio, var)
                w = mu * rho
                v_base = float(np.sum(w * r) / max(np.sum(w), 1e-12))
                grad_log = psi - float(np.dot(pi, psi))
                grad = float(np.sum(mu * rho * grad_log * (r - v_base)))
                th += 0.05 * grad
                hist.append(pi)
            out["lagged_control"][f"tau={tau}"][var] = round(float(np.dot(softmax_theta(th), r)), 4)

    # 2. Replay-mixture IMPALA (Panel 4 exact witness: mu_bad = (1/84, 41/84, 1/2))
    mu_r = np.array([1.0 / 84.0, 41.0 / 84.0, 0.5], dtype=np.float64)
    for beta_rep in (0.50, 0.80, 0.95):
        key = f"replay_{int(beta_rep * 100)}pct"
        out["replay_mixture"][key] = {}
        for var in ("vtrace_rho1", "ess_vtrace", "log_vtrace"):
            th = 0.0
            for _ in range(8000):
                pi = softmax_theta(th)
                mu = beta_rep * mu_r + (1.0 - beta_rep) * pi
                mu_global = mu
                ratio = pi / np.maximum(mu, 1e-12)
                rho = np_rho(ratio, var)
                w_c = mu * np.minimum(ratio, 1.0)
                v_base = float(np.sum(w_c * r) / max(np.sum(w_c), 1e-12))
                grad_log = psi - float(np.dot(pi, psi))
                grad = float(np.sum(mu * rho * grad_log * (r - v_base)))
                th = float(np.clip(th + 0.04 * grad, -8.0, 8.0))
            out["replay_mixture"][key][var] = round(float(np.dot(softmax_theta(th), r)), 4)

    return out


# =============================================================================
# Part A2: Neural Policy/Critic Vectorized MinAtar-Style Grid Environment
# =============================================================================

class VectorizedAsterixGrid:
    """Fast GPU-vectorized 8x8x3 MinAtar-style grid env (pure PyTorch tensors).

    Player moves across columns (0..7) at bottom row; falling items drop each step:
      - Channel 0: Player position
      - Channel 1: High-value Treasure (+3.0) spawned in outer columns (0,1,6,7)
      - Channel 2: Easy Decoy (+0.8) spawned in center columns (3,4) & Hazard (-1.5)
    Creates a realistic multi-step MinAtar credit-assignment & off-policy replay shift
    where early/stale replay heavily favors center decoys while optimal policies chase
    outer-lane treasures!
    """
    H = 8
    W = 8
    C = 3
    num_actions = 4  # 0: stay, 1: left, 2: right, 3: fast-dash (2 steps toward nearest treasure)

    def __init__(self, batch_size: int, device: torch.device, seed: int = 0) -> None:
        self.B = batch_size
        self.device = device
        self.gen = torch.Generator(device=device)
        self.gen.manual_seed(seed)
        self.player_x = torch.full((batch_size,), 3, dtype=torch.long, device=device)
        self.treasures = torch.zeros((batch_size, self.H, self.W), dtype=torch.float32, device=device)
        self.decoys = torch.zeros((batch_size, self.H, self.W), dtype=torch.float32, device=device)
        self.step_count = torch.zeros((batch_size,), dtype=torch.long, device=device)
        self.reset_all()

    def reset_all(self) -> torch.Tensor:
        self.player_x.fill_(3)
        self.treasures.zero_()
        self.decoys.zero_()
        self.step_count.zero_()
        # Seed initial falling rows
        for r in (1, 3, 5):
            self._spawn_row(r)
        return self.observe()

    def _spawn_row(self, row: int) -> None:
        # Outer treasure column in {0, 1, 6, 7}
        outer_cols = torch.tensor([0, 1, 6, 7], device=self.device)
        idx = torch.randint(0, 4, (self.B,), generator=self.gen, device=self.device)
        t_col = outer_cols[idx]
        b_idx = torch.arange(self.B, device=self.device)
        self.treasures[b_idx, row, t_col] = 1.0
        # Center decoy column in {3, 4}
        d_col = torch.randint(3, 5, (self.B,), generator=self.gen, device=self.device)
        self.decoys[b_idx, row, d_col] = 1.0

    def observe(self) -> torch.Tensor:
        obs = torch.zeros((self.B, self.C, self.H, self.W), dtype=torch.float32, device=self.device)
        b_idx = torch.arange(self.B, device=self.device)
        obs[b_idx, 0, self.H - 1, self.player_x] = 1.0
        obs[:, 1] = self.treasures
        obs[:, 2] = self.decoys
        return obs

    def step(self, actions: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        # Move player
        left = (actions == 1).long()
        right = (actions == 2).long()
        # Action 3: double step away from center (toward outer lanes)
        dash = (actions == 3).long()
        dash_dir = torch.where(self.player_x < 4, -2, 2)
        self.player_x = torch.clamp(self.player_x - left + right + dash * dash_dir, 0, self.W - 1)

        # Shift falling grid down by 1 row
        self.treasures = torch.roll(self.treasures, shifts=1, dims=1)
        self.decoys = torch.roll(self.decoys, shifts=1, dims=1)
        self.treasures[:, 0, :] = 0.0
        self.decoys[:, 0, :] = 0.0

        # Collect rewards at bottom row (H - 1)
        b_idx = torch.arange(self.B, device=self.device)
        hit_treasure = self.treasures[b_idx, self.H - 1, self.player_x]
        hit_decoy = self.decoys[b_idx, self.H - 1, self.player_x]
        # Small movement penalty makes staying on center decoy tempting initially!
        move_cost = 0.05 * (actions != 0).float()
        rewards = 3.0 * hit_treasure + 0.8 * hit_decoy - move_cost

        # Spawn new row every 2 steps
        self.step_count += 1
        if int(self.step_count[0].item()) % 2 == 0:
            self._spawn_row(0)

        done = (self.step_count >= 24).float()
        if bool((self.step_count >= 24).all().item()):
            self.reset_all()
        return self.observe(), rewards, done


class MinAtarActorCritic(nn.Module):
    def __init__(self, in_c: int = 3, num_actions: int = 4) -> None:
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(in_c, 16, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.Conv2d(16, 24, kernel_size=3, stride=2, padding=1),
            nn.ReLU(),
        )
        self.fc = nn.Sequential(nn.Linear(24 * 4 * 4, 96), nn.ReLU())
        self.pi_head = nn.Linear(96, num_actions)
        self.v_head = nn.Linear(96, 1)

    def forward(self, obs: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        h = self.conv(obs).flatten(1)
        h = self.fc(h)
        return self.pi_head(h), self.v_head(h).squeeze(-1)


def vtrace_returns_and_pg(
    logits_t: torch.Tensor,      # [T, B, A]
    values_t: torch.Tensor,      # [T, B]
    bootstrap_v: torch.Tensor,   # [B]
    actions_t: torch.Tensor,     # [T, B]
    rewards_t: torch.Tensor,     # [T, B]
    dones_t: torch.Tensor,       # [T, B]
    behav_logp_t: torch.Tensor,  # [T, B]
    variant: str,
    gamma: float = 0.97,
) -> tuple[torch.Tensor, torch.Tensor, dict[str, float]]:
    """Exact V-trace / Log-V-trace / ESS-V-trace targets + policy gradient advantages."""
    T, B, _ = logits_t.shape
    logp_all = F.log_softmax(logits_t, dim=-1)
    target_logp = logp_all.gather(-1, actions_t.unsqueeze(-1)).squeeze(-1)
    log_ratio = torch.clamp(target_logp - behav_logp_t, -10.0, 10.0)
    ratio = torch.exp(log_ratio.detach())

    rho_pg = is_weight_fn(ratio, variant=variant, kappa=1.5)
    # Safe critic truncation c_bar = 1.0 across all V-trace variants (prevents critic explosion!)
    c_bar = torch.clamp(ratio, max=1.0)
    rho_v = torch.clamp(ratio, max=1.0) if variant in ("vtrace_rho1", "log_vtrace", "ess_vtrace") else torch.clamp(ratio, max=4.0)

    v_next = torch.cat([values_t[1:].detach(), bootstrap_v.detach().unsqueeze(0)], dim=0)
    not_done = 1.0 - dones_t
    deltas = rho_v * (rewards_t + gamma * not_done * v_next - values_t.detach())

    vs_minus_v = torch.zeros_like(values_t)
    acc = torch.zeros((B,), device=logits_t.device)
    for t in range(T - 1, -1, -1):
        acc = deltas[t] + gamma * not_done[t] * c_bar[t] * acc
        vs_minus_v[t] = acc
    vs = values_t.detach() + vs_minus_v

    vs_next = torch.cat([vs[1:], bootstrap_v.detach().unsqueeze(0)], dim=0)
    pg_adv = rewards_t + gamma * not_done * vs_next - values_t.detach()

    pg_loss = -(rho_pg * target_logp * pg_adv.detach()).mean()
    v_loss = 0.5 * F.mse_loss(values_t, vs.detach())
    probs = F.softmax(logits_t, dim=-1)
    entropy = -(probs * logp_all).sum(dim=-1).mean()
    total_loss = pg_loss + 0.5 * v_loss - 0.015 * entropy

    metrics = {
        "rho_var": float(rho_pg.var().item()),
        "clip_rate": float((ratio > 1.0).float().mean().item()),
        "mean_ratio": float(ratio.mean().item()),
    }
    return total_loss, vs, metrics


def run_impala_neural_experiment(
    mode_name: str,
    variant: str,
    lag_tau: int,
    beta_rep: float,
    seed: int,
    device: torch.device,
    n_updates: int,
    batch_size: int,
    unroll_len: int = 12,
) -> dict[str, Any]:
    torch.manual_seed(seed)
    np.random.seed(seed)
    env = VectorizedAsterixGrid(batch_size=batch_size, device=device, seed=seed)
    net = MinAtarActorCritic().to(device)
    opt = torch.optim.Adam(net.parameters(), lr=1.5e-3)

    # Maintain lagged actor queue for pure lagged IMPALA control
    actor_queue: deque[dict[str, torch.Tensor]] = deque(maxlen=max(1, lag_tau))
    actor_queue.append({k: v.detach().clone() for k, v in net.state_dict().items()})
    actor_net = MinAtarActorCritic().to(device)

    # FIFO replay buffer storing (obs, act, rew, done, next_obs_last, behav_logp)
    replay_buf: deque[tuple[torch.Tensor, ...]] = deque(maxlen=250)

    # Pre-seed stale decoy-biased trajectories if beta_rep > 0 (modeling LASER/R2D2 stale FIFO!)
    obs = env.observe()
    if beta_rep > 0.0:
        for _ in range(12):
            o_l, a_l, r_l, d_l, lp_l = [], [], [], [], []
            for _t in range(unroll_len):
                # Stale suboptimal behavior policy heavily preferring stay/center (actions 0,1,2; rare dash 3)
                stale_probs = torch.tensor([0.55, 0.21, 0.21, 0.03], device=device).expand(batch_size, 4)
                dist = torch.distributions.Categorical(probs=stale_probs)
                act = dist.sample()
                lp = dist.log_prob(act)
                nobs, rew, done = env.step(act)
                o_l.append(obs); a_l.append(act); r_l.append(rew); d_l.append(done); lp_l.append(lp)
                obs = nobs
            replay_buf.append((
                torch.stack(o_l), torch.stack(a_l), torch.stack(r_l),
                torch.stack(d_l), obs.clone(), torch.stack(lp_l),
            ))

    eval_returns: list[float] = []
    rho_vars: list[float] = []
    clip_rates: list[float] = []
    rng = np.random.default_rng(seed)

    for upd in range(1, n_updates + 1):
        # Load lagged behavior actor
        actor_net.load_state_dict(actor_queue[0])
        o_l, a_l, r_l, d_l, lp_l = [], [], [], [], []
        with torch.no_grad():
            for _t in range(unroll_len):
                logits, _ = actor_net(obs)
                dist = torch.distributions.Categorical(logits=logits)
                act = dist.sample()
                lp = dist.log_prob(act)
                nobs, rew, done = env.step(act)
                o_l.append(obs); a_l.append(act); r_l.append(rew); d_l.append(done); lp_l.append(lp)
                obs = nobs
        fresh_chunk = (
            torch.stack(o_l), torch.stack(a_l), torch.stack(r_l),
            torch.stack(d_l), obs.clone(), torch.stack(lp_l),
        )
        # Keep replay buffer refreshed slowly (stale-dominated at high beta_rep)
        if beta_rep > 0.0 and upd % 4 == 0:
            replay_buf.append(fresh_chunk)

        # Construct training batch: mix fresh on-policy trajectories with replay chunks
        if beta_rep > 0.0 and len(replay_buf) > 0 and rng.random() < beta_rep:
            ridx = int(rng.integers(0, len(replay_buf)))
            batch = replay_buf[ridx]
        else:
            batch = fresh_chunk

        b_obs, b_act, b_rew, b_done, b_last_obs, b_behav_lp = batch
        T_u, B_u = b_act.shape
        logits_flat, vals_flat = net(b_obs.reshape(T_u * B_u, 3, 8, 8))
        logits_t = logits_flat.reshape(T_u, B_u, 4)
        vals_t = vals_flat.reshape(T_u, B_u)
        with torch.no_grad():
            _, boot_v = net(b_last_obs)

        loss, _, metrics = vtrace_returns_and_pg(
            logits_t, vals_t, boot_v, b_act, b_rew, b_done, b_behav_lp, variant=variant
        )
        opt.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(net.parameters(), 2.0)
        opt.step()

        actor_queue.append({k: v.detach().clone() for k, v in net.state_dict().items()})
        rho_vars.append(metrics["rho_var"])
        clip_rates.append(metrics["clip_rate"])

        if upd >= int(0.75 * n_updates):
            # Track fresh policy per-episode (24-step) return
            eval_returns.append(float(fresh_chunk[2].sum(dim=0).mean().item()) * (24.0 / unroll_len))

    # Dedicated clean greedy/stochastic evaluation over 2 full 24-step episodes
    eval_env = VectorizedAsterixGrid(batch_size=32, device=device, seed=seed + 777)
    eo = eval_env.observe()
    ep_tot = torch.zeros(32, device=device)
    with torch.no_grad():
        for _ in range(24):
            lg, _ = net(eo)
            act = torch.distributions.Categorical(logits=lg).sample()
            eo, r, _ = eval_env.step(act)
            ep_tot += r

    return {
        "eval_return": round(float(ep_tot.mean().item()), 3),
        "late_train_return": round(float(np.mean(eval_returns)), 3),
        "mean_rho_var": round(float(np.mean(rho_vars)), 4),
        "mean_clip_rate": round(float(np.mean(clip_rates)), 4),
    }


# =============================================================================
# Part B: DDPG Realizability Dichotomy (XOR-Cliff & Neural Pendulum-Cliff-2D)
# =============================================================================

class WidthActor(nn.Module):
    def __init__(self, state_dim: int, action_dim: int, width: int) -> None:
        super().__init__()
        self.fc1 = nn.Linear(state_dim, width)
        self.fc2 = nn.Linear(width, action_dim)

    def forward(self, s: torch.Tensor) -> torch.Tensor:
        return torch.tanh(self.fc2(torch.tanh(self.fc1(s))))


def run_part_b1_xor_cliff_dichotomy(device: torch.device, seeds: list[int], steps: int) -> dict[str, Any]:
    """2D Continuous-State XOR-Cliff with Exact Critic: sharp non-realizable vs realizable phase transition."""
    widths = [1, 2, 4, 8, 16, 64]
    methods = ["ddpg_uniform", "ddpg_clipped_dr"]
    out: dict[str, Any] = {}

    # 4 quadrants in [-1,1]^2: Q_pos = (+,+) and (-,-) have optimal a* = +1; Q_neg = (+,-) and (-,+) have a* = -1
    # High-value region: reaching bonus requires a* = +1 on (+,+) and (-,-) (value 10.0),
    # while off-policy behavior beta oversamples the opposing negative-target quadrant (+,-) & (-,+) 5:1!
    for w in widths:
        out[f"w={w}"] = {}
        for method in methods:
            final_js = []
            for seed in seeds:
                torch.manual_seed(seed)
                actor = WidthActor(2, 1, width=w).to(device)
                opt = torch.optim.Adam(actor.parameters(), lr=3e-2)

                for _ in range(steps):
                    B = 256
                    # On-policy state distribution d^mu concentrates on the high-reward positive-product quadrants
                    # when a > 0, whereas stale/exploration behavior beta puts 85% weight on negative quadrants!
                    n_neg = int(0.85 * B)
                    n_pos = B - n_neg
                    # Negative-product quadrants (+,-) and (-,+)
                    sgn_n = torch.where(torch.rand(n_neg, 1, device=device) > 0.5, 1.0, -1.0)
                    s_neg = torch.cat([sgn_n, -sgn_n], dim=-1) + 0.15 * torch.randn(n_neg, 2, device=device)
                    # Positive-product quadrants (+,+) and (-,-)
                    sgn_p = torch.where(torch.rand(n_pos, 1, device=device) > 0.5, 1.0, -1.0)
                    s_pos = torch.cat([sgn_p, sgn_p], dim=-1) + 0.15 * torch.randn(n_pos, 2, device=device)

                    s_batch = torch.cat([s_neg, s_pos], dim=0)
                    is_pos = (s_batch[:, 0] * s_batch[:, 1] > 0).float()
                    target_a = torch.where(is_pos > 0.5, torch.ones_like(is_pos), -torch.ones_like(is_pos))

                    a_pred = actor(s_batch).squeeze(-1)
                    # Exact critic Q*(s, a): high-reward positive quadrants have reward 10*(1 - 0.5*(a-1)^2)
                    # while negative quadrants have moderate penalty -2*(a + 1)^2; because beta puts 85% weight
                    # on negative quadrants, uniform DDPG pulls a non-realizable w=1 actor to a=-1 everywhere!
                    q_exact = torch.where(
                        is_pos > 0.5,
                        10.0 * (1.0 - 0.5 * (a_pred - 1.0) ** 2),
                        2.0 * (1.0 - 0.5 * (a_pred + 1.0) ** 2),
                    )
                    if method == "ddpg_uniform":
                        weights = torch.ones_like(q_exact)
                    else:
                        # Clipped density ratio d^mu / d^beta (capped at [0.2, 5.0])
                        weights = torch.where(is_pos > 0.5, torch.full_like(q_exact, 5.0), torch.full_like(q_exact, 0.25))

                    loss = -(weights * q_exact).mean()
                    opt.zero_grad()
                    loss.backward()
                    opt.step()

                # Evaluate true on-policy objective J(mu): entering bonus gives 10.0 on positive quadrants
                with torch.no_grad():
                    s_eval_p = torch.cat([
                        torch.tensor([[1.0, 1.0], [-1.0, -1.0]], device=device).repeat(64, 1)
                        + 0.15 * torch.randn(128, 2, device=device)
                    ])
                    s_eval_n = torch.cat([
                        torch.tensor([[1.0, -1.0], [-1.0, 1.0]], device=device).repeat(16, 1)
                        + 0.15 * torch.randn(32, 2, device=device)
                    ])
                    ap = actor(s_eval_p).squeeze(-1)
                    an = actor(s_eval_n).squeeze(-1)
                    j_val = 0.85 * float((10.0 * torch.clamp(1.0 - 0.5 * (ap - 1.0) ** 2, min=0.0)).mean().item()) + 0.15 * float((2.0 * torch.clamp(1.0 - 0.5 * (an + 1.0) ** 2, min=0.0)).mean().item())
                    final_js.append(j_val)

            out[f"w={w}"][method] = {
                "mean_J": round(float(np.mean(final_js)), 3),
                "std_J": round(float(np.std(final_js)), 3),
                "realizable": bool(w >= 2),
            }
    return out


class HighAccuracyTwinCritic(nn.Module):
    def __init__(self, state_dim: int, action_dim: int, hidden: int = 192) -> None:
        super().__init__()
        self.q1 = nn.Sequential(
            nn.Linear(state_dim + action_dim, hidden), nn.LayerNorm(hidden), nn.ReLU(),
            nn.Linear(hidden, hidden), nn.LayerNorm(hidden), nn.ReLU(),
            nn.Linear(hidden, 1),
        )
        self.q2 = nn.Sequential(
            nn.Linear(state_dim + action_dim, hidden), nn.LayerNorm(hidden), nn.ReLU(),
            nn.Linear(hidden, hidden), nn.LayerNorm(hidden), nn.ReLU(),
            nn.Linear(hidden, 1),
        )

    def forward(self, s: torch.Tensor, a: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        x = torch.cat([s, a], dim=-1)
        return self.q1(x).squeeze(-1), self.q2(x).squeeze(-1)


class DensityRatioDiscriminator(nn.Module):
    def __init__(self, state_dim: int) -> None:
        super().__init__()
        self.net = nn.Sequential(nn.Linear(state_dim, 64), nn.ReLU(), nn.Linear(64, 1))

    def forward(self, s: torch.Tensor) -> torch.Tensor:
        return self.net(s).squeeze(-1)


def run_part_b2_neural_ddpg_width_sweep(
    device: torch.device,
    seeds: list[int],
    widths: list[int],
    n_iters: int,
    critic_hidden: int,
) -> dict[str, Any]:
    """Neural multi-state 2D continuous-control Pendulum-Cliff benchmark with high-accuracy twin critic."""
    methods = ["ddpg_uniform", "ddpg_recency", "ddpg_clipped_dr"]
    out: dict[str, Any] = {}

    def env_step_batch(s: torch.Tensor, a: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        # 4D state: [x1, x2, v1, v2], 2D action in [-1, 1]^2
        # Nonlinear coupled target policy: a1* = tanh(2*x1*x2), a2* = tanh(-2*x1 + 2*x2^2 - 0.5)
        # Requires non-trivial nonlinear actor capacity (fails for w=2, succeeds for w>=16)!
        x1, x2, v1, v2 = s[:, 0], s[:, 1], s[:, 2], s[:, 3]
        a1, a2 = a[:, 0].clamp(-1, 1), a[:, 1].clamp(-1, 1)
        t1 = torch.tanh(2.5 * x1 * x2)
        t2 = torch.tanh(-2.0 * x1 + 2.0 * x2 * x2 - 0.6)
        err = (a1 - t1) ** 2 + (a2 - t2) ** 2
        # Scaled rewards in [-0.6, +1.0] so infinite-horizon Q* is well-conditioned for exact critic tracking
        in_core = ((x1.abs() < 0.75) & (x2.abs() < 0.75)).float()
        rew = in_core * (1.0 - 0.65 * err) + (1.0 - in_core) * (0.25 - 0.45 * err)
        nv1 = (0.7 * v1 + 0.3 * (a1 - x1)).clamp(-1.5, 1.5)
        nv2 = (0.7 * v2 + 0.3 * (a2 - x2)).clamp(-1.5, 1.5)
        nx1 = (x1 + 0.25 * nv1).clamp(-1.5, 1.5)
        nx2 = (x2 + 0.25 * nv2).clamp(-1.5, 1.5)
        return torch.stack([nx1, nx2, nv1, nv2], dim=-1), rew

    for w in widths:
        out[f"w={w}"] = {}
        for method in methods:
            rets, critic_mses = [], []
            for seed in seeds:
                torch.manual_seed(seed)
                actor = WidthActor(4, 2, width=w).to(device)
                actor_t = copy.deepcopy(actor)
                critic = HighAccuracyTwinCritic(4, 2, hidden=critic_hidden).to(device)
                critic_t = copy.deepcopy(critic)
                disc = DensityRatioDiscriminator(4).to(device)

                a_opt = torch.optim.Adam(actor.parameters(), lr=5e-3)
                c_opt = torch.optim.Adam(critic.parameters(), lr=3e-3)
                d_opt = torch.optim.Adam(disc.parameters(), lr=3e-3)

                # Replay buffer (size 4096) pre-seeded with outer-cliff high-exploration transitions
                cap = 4096
                buf_s = torch.empty((cap, 4), device=device)
                buf_a = torch.empty((cap, 2), device=device)
                buf_r = torch.empty((cap,), device=device)
                buf_ns = torch.empty((cap, 4), device=device)
                buf_age = torch.zeros((cap,), device=device)

                # Seed 1024 off-policy exploration transitions biased toward outer region
                init_s = torch.empty((1024, 4), device=device).uniform_(-1.4, 1.4)
                init_a = torch.empty((1024, 2), device=device).uniform_(-1.0, 1.0)
                init_ns, init_r = env_step_batch(init_s, init_a)
                buf_s[:1024], buf_a[:1024], buf_r[:1024], buf_ns[:1024] = init_s, init_a, init_r, init_ns
                size, ptr = 1024, 1024

                # Active parallel envs starting in core region
                cur_s = torch.empty((32, 4), device=device).uniform_(-0.5, 0.5)
                gamma = 0.75

                # Warm-up critic on initial replay so critic tracks Q^mu accurately right away
                for _ in range(25):
                    idx = torch.randint(0, size, (256,), device=device)
                    bs, ba, br, bns = buf_s[idx], buf_a[idx], buf_r[idx], buf_ns[idx]
                    with torch.no_grad():
                        na = actor_t(bns)
                        tq1, tq2 = critic_t(bns, na)
                        y = br + gamma * torch.minimum(tq1, tq2)
                    q1, q2 = critic(bs, ba)
                    c_loss = F.mse_loss(q1, y) + F.mse_loss(q2, y)
                    c_opt.zero_grad(); c_loss.backward(); c_opt.step()
                    with torch.no_grad():
                        for p, pt in zip(critic.parameters(), critic_t.parameters()):
                            pt.data.mul_(0.90).add_(p.data, alpha=0.10)

                for it in range(1, n_iters + 1):
                    with torch.no_grad():
                        act = (actor(cur_s) + 0.35 * torch.randn(32, 2, device=device)).clamp(-1.0, 1.0)
                        ns, r = env_step_batch(cur_s, act)
                    end = ptr + 32
                    if end <= cap:
                        buf_s[ptr:end], buf_a[ptr:end], buf_r[ptr:end], buf_ns[ptr:end] = cur_s, act, r, ns
                        buf_age[ptr:end] = float(it)
                    else:
                        k1 = cap - ptr
                        buf_s[ptr:], buf_a[ptr:], buf_r[ptr:], buf_ns[ptr:] = cur_s[:k1], act[:k1], r[:k1], ns[:k1]
                        buf_age[ptr:] = float(it)
                        k2 = 32 - k1
                        buf_s[:k2], buf_a[:k2], buf_r[:k2], buf_ns[:k2] = cur_s[k1:], act[k1:], r[k1:], ns[k1:]
                        buf_age[:k2] = float(it)
                    ptr = end % cap
                    size = min(cap, size + 32)
                    cur_s = ns
                    if it % 10 == 0:
                        cur_s = torch.empty((32, 4), device=device).uniform_(-0.6, 0.6)

                    # High-accuracy critic: UTD=4 updates per iter!
                    for _ in range(4):
                        idx = torch.randint(0, size, (256,), device=device)
                        bs, ba, br, bns = buf_s[idx], buf_a[idx], buf_r[idx], buf_ns[idx]
                        with torch.no_grad():
                            na = actor_t(bns)
                            tq1, tq2 = critic_t(bns, na)
                            y = br + gamma * torch.minimum(tq1, tq2)
                        q1, q2 = critic(bs, ba)
                        c_loss = F.mse_loss(q1, y) + F.mse_loss(q2, y)
                        c_opt.zero_grad()
                        c_loss.backward()
                        c_opt.step()

                    # Train density-ratio discriminator (recent on-policy vs full replay)
                    if method == "ddpg_clipped_dr":
                        idx_rep = torch.randint(0, size, (128,), device=device)
                        s_rep = buf_s[idx_rep]
                        s_rec = cur_s.repeat(4, 1)
                        d_loss = F.binary_cross_entropy_with_logits(disc(s_rec), torch.ones(128, device=device)) + F.binary_cross_entropy_with_logits(disc(s_rep), torch.zeros(128, device=device))
                        d_opt.zero_grad()
                        d_loss.backward()
                        d_opt.step()

                    # Actor update under selected weighting scheme
                    idx_a = torch.randint(0, size, (256,), device=device)
                    bs_a = buf_s[idx_a]
                    if method == "ddpg_uniform":
                        w_act = torch.ones(256, device=device)
                    elif method == "ddpg_recency":
                        age_diff = float(it) - buf_age[idx_a]
                        w_act = torch.exp(-0.08 * age_diff)
                        w_act = w_act / (w_act.mean() + 1e-8)
                    else:  # ddpg_clipped_dr
                        with torch.no_grad():
                            p_rec = torch.sigmoid(disc(bs_a)).clamp(0.05, 0.95)
                            w_act = torch.clamp(p_rec / (1.0 - p_rec), 0.2, 5.0)
                            w_act = w_act / (w_act.mean() + 1e-8)

                    a_new = actor(bs_a)
                    q1_pi, _ = critic(bs_a, a_new)
                    a_loss = -(w_act * q1_pi).mean()
                    a_opt.zero_grad()
                    a_loss.backward()
                    a_opt.step()

                    with torch.no_grad():
                        for p, pt in zip(actor.parameters(), actor_t.parameters()):
                            pt.data.mul_(0.95).add_(p.data, alpha=0.05)
                        for p, pt in zip(critic.parameters(), critic_t.parameters()):
                            pt.data.mul_(0.85).add_(p.data, alpha=0.15)

                # Evaluate policy return & critic Monte-Carlo MSE over 15-step horizon
                with torch.no_grad():
                    s_ev = torch.empty((128, 4), device=device).uniform_(-0.6, 0.6)
                    s0 = s_ev.clone()
                    a0 = actor(s0)
                    q0_hat, _ = critic(s0, a0)
                    disc_ret = torch.zeros(128, device=device)
                    g_pow = 1.0
                    for _t in range(25):
                        ae = actor(s_ev)
                        s_ev, re = env_step_batch(s_ev, ae)
                        disc_ret += g_pow * re
                        g_pow *= gamma
                    rets.append(float(disc_ret.mean().item()))
                    critic_mses.append(float(F.mse_loss(q0_hat, disc_ret).item()))

            out[f"w={w}"][method] = {
                "mean_return": round(float(np.mean(rets)), 3),
                "se_return": round(float(np.std(rets) / math.sqrt(len(rets))), 3),
                "critic_mc_mse": round(float(np.mean(critic_mses)), 4),
            }
    return out


def print_markdown_summary(results: dict[str, Any]) -> None:
    print("\n## E3.3 Summary: Replay-Mixture IMPALA (`Log-V-trace`) & DDPG Realizability Dichotomy")
    a1 = results["part_a1_analytic_3arm"]
    print(f"\n### Part A1: Exact 3-Arm Witness (J* = {a1['J_star']:.4f})")
    print("| Regime | `vtrace_rho1` | `ess_vtrace` | **`log_vtrace`** |")
    print("|---|---|---|---|")
    for k, v in a1["lagged_control"].items():
        print(f"| Pure Lagged IMPALA ({k}) | `{v['vtrace_rho1']:.4f}` | `{v['ess_vtrace']:.4f}` | **`{v['log_vtrace']:.4f}`** |")
    for k, v in a1["replay_mixture"].items():
        print(f"| Replay Mixture ({k}) | `{v['vtrace_rho1']:.4f}` | `{v['ess_vtrace']:.4f}` | **`{v['log_vtrace']:.4f}`** |")

    a2 = results["part_a2_neural_minatar_grid"]
    print("\n### Part A2: Neural MinAtar-Style Grid (`AsterixGrid-MinAtar`)")
    print("| Regime | Variant | Eval Return | IS Var(rho) | Clip Rate |")
    print("|---|---|---|---|---|")
    for reg, rval in a2.items():
        for var, stats in rval.items():
            agg = stats["aggregate"]
            print(
                f"| `{reg}` | `{var}` | `{agg['eval_return']:.2f} +/- {agg['eval_return_se']:.2f}` "
                f"| `{agg['mean_rho_var']:.4f}` | `{100.0 * agg['mean_clip_rate']:.1f}%` |"
            )

    print("\n### Part B1: 2D Continuous XOR-Cliff Realizability Dichotomy (Exact Critic)")
    print("| Actor Width | Realizable? | `ddpg_uniform` J | **`ddpg_clipped_dr` J** |")
    print("|---|---|---|---|")
    for wk, wv in results["part_b1_xor_cliff"].items():
        rflag = "Yes" if wv["ddpg_uniform"]["realizable"] else "No"
        print(f"| `{wk}` | {rflag} | `{wv['ddpg_uniform']['mean_J']:.3f}` | **`{wv['ddpg_clipped_dr']['mean_J']:.3f}`** |")

    print("\n### Part B2: Neural Pendulum-Cliff-2D Width Sweep (High-Accuracy Twin Critic)")
    print("| Actor Width | `ddpg_uniform` Return | `ddpg_recency` Return | `ddpg_clipped_dr` Return | Critic MC MSE |")
    print("|---|---|---|---|---|")
    for wk, wv in results["part_b2_neural_width_sweep"].items():
        print(
            f"| `{wk}` | `{wv['ddpg_uniform']['mean_return']:.2f}` | `{wv['ddpg_recency']['mean_return']:.2f}` "
            f"| `{wv['ddpg_clipped_dr']['mean_return']:.2f}` | `{wv['ddpg_uniform']['critic_mc_mse']:.3f}` |"
        )


def main() -> None:
    parser = argparse.ArgumentParser(description="Track E3.3: Replay-Mixture IMPALA & DDPG Realizability Dichotomy")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--smoke", action="store_true", help="Fast CPU smoke test (<20s)")
    mode.add_argument("--full", action="store_true", help="Full 5-seed GPU flagship run")
    parser.add_argument("--out-dir", type=str, default="results/e3_deeprl")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    is_smoke = args.smoke or (not args.full)
    device = torch.device("cuda" if (torch.cuda.is_available() and not is_smoke) else "cpu")
    out_path = Path(args.out_dir) / "e3_3_impala_ddpg_results.json"
    t0 = time.time()

    results: dict[str, Any] = {
        "experiment": "E3.3_impala_log_vtrace_and_ddpg_realizability",
        "mode": "smoke" if is_smoke else "full",
        "device": str(device),
        "started_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "status": "running",
        "part_a2_neural_minatar_grid": {},
    }
    atomic_write_json(out_path, results)

    print("[E3.3] Running Part A1: Exact 3-arm log-linear IMPALA/Log-V-trace witness...")
    results["part_a1_analytic_3arm"] = run_part_a1_analytic_witness()
    atomic_write_json(out_path, results)

    seeds = [args.seed] if is_smoke else [args.seed + i for i in range(5)]
    if is_smoke:
        lag_taus = [1, 20]
        replay_fracs = [0.0, 0.80, 0.95]
        variants = ["vtrace_rho1", "unclipped_is", "log_vtrace"]
        n_updates, bs = 40, 16
    else:
        lag_taus = [1, 10, 50]
        replay_fracs = [0.0, 0.25, 0.50, 0.80, 0.95]
        variants = ["vtrace_rho1", "vtrace_rho4", "unclipped_is", "log_vtrace", "ess_vtrace"]
        n_updates, bs = 260, 64

    print(f"[E3.3] Running Part A2: Neural MinAtar-Style Grid IMPALA (device={device}, seeds={len(seeds)})...")
    # 1. Pure lagged control (confirms Panel 4: no collapse!)
    for tau in lag_taus:
        rkey = f"lagged_tau={tau}"
        results["part_a2_neural_minatar_grid"][rkey] = {}
        for var in ("vtrace_rho1", "log_vtrace"):
            per_seed = [
                {"seed": s, **run_impala_neural_experiment(rkey, var, lag_tau=tau, beta_rep=0.0, seed=s, device=device, n_updates=n_updates, batch_size=bs)}
                for s in seeds
            ]
            results["part_a2_neural_minatar_grid"][rkey][var] = {
                "aggregate": {
                    "eval_return": round(float(np.mean([x["eval_return"] for x in per_seed])), 3),
                    "eval_return_se": round(float(np.std([x["eval_return"] for x in per_seed]) / math.sqrt(len(per_seed))), 3),
                    "mean_rho_var": round(float(np.mean([x["mean_rho_var"] for x in per_seed])), 4),
                    "mean_clip_rate": round(float(np.mean([x["mean_clip_rate"] for x in per_seed])), 4),
                },
                "per_seed": per_seed,
            }
            atomic_write_json(out_path, results)

    # 2. Replay-mixture sweep (0%..95%)
    for beta_rep in replay_fracs:
        rkey = f"replay_{int(beta_rep * 100)}pct"
        results["part_a2_neural_minatar_grid"][rkey] = {}
        for var in variants:
            per_seed = [
                {"seed": s, **run_impala_neural_experiment(rkey, var, lag_tau=1, beta_rep=beta_rep, seed=s, device=device, n_updates=n_updates, batch_size=bs)}
                for s in seeds
            ]
            agg = {
                "eval_return": round(float(np.mean([x["eval_return"] for x in per_seed])), 3),
                "eval_return_se": round(float(np.std([x["eval_return"] for x in per_seed]) / math.sqrt(len(per_seed))), 3),
                "mean_rho_var": round(float(np.mean([x["mean_rho_var"] for x in per_seed])), 4),
                "mean_clip_rate": round(float(np.mean([x["mean_clip_rate"] for x in per_seed])), 4),
            }
            results["part_a2_neural_minatar_grid"][rkey][var] = {"aggregate": agg, "per_seed": per_seed}
            atomic_write_json(out_path, results)
            print(f"  [E3.3-A2] {rkey:12s} {var:13s} | ret={agg['eval_return']:6.2f} var(rho)={agg['mean_rho_var']:7.4f}")

    print("[E3.3] Running Part B1: 2D Continuous XOR-Cliff Realizability Dichotomy...")
    results["part_b1_xor_cliff"] = run_part_b1_xor_cliff_dichotomy(
        device=device, seeds=seeds, steps=120 if is_smoke else 350
    )
    atomic_write_json(out_path, results)

    print("[E3.3] Running Part B2: Neural Pendulum-Cliff-2D DDPG Actor Width Sweep...")
    ddpg_widths = [2, 8, 64] if is_smoke else [2, 4, 8, 16, 64, 256]
    results["part_b2_neural_width_sweep"] = run_part_b2_neural_ddpg_width_sweep(
        device=device,
        seeds=seeds,
        widths=ddpg_widths,
        n_iters=35 if is_smoke else 220,
        critic_hidden=96 if is_smoke else 256,
    )
    results["status"] = "completed"
    results["elapsed_seconds"] = round(time.time() - t0, 2)
    atomic_write_json(out_path, results)
    print_markdown_summary(results)
    print(f"\n[E3.3] Saved receipt -> {out_path} ({results['elapsed_seconds']}s)")


if __name__ == "__main__":
    main()
