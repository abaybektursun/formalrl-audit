#!/usr/bin/env python3
"""Track E3.2 — CQL Neural Function Approximation Penalty Leverage & `CQL-LN-Dec`.

Pure PyTorch + NumPy offline RL suite (zero fragile mujoco_py/d4rl builds) executing
Aviral Kumar & Sergey Levine's exact Panel 1 diagnostic & cooperative intervention:
  - Part A: Shared-Feature 4D Neural MLP Probe (80%/20% high/low-support state split)
    verifying exact penalty-only value change Delta_V_pen(s) under CQL(rho) & CQL(H)
    plus exact JVP / inner-product agreement check.
  - Part B: Multi-Environment Vectorized Continuous-Control Offline RL Suite:
      1. `Pendulum-Control` (3D state, 1D action; medium-replay & random+expert)
      2. `Hopper2D-Locomotion` (6D state, 2D action; medium & medium-replay)
      3. `PointMaze-Aliased` (11D state = 4D kinematics + 7D correlated context,
         2D action; diverse-replay capturing AntMaze high-aliasing low-support states)
    Compares 4 generalization-preserving arms across alpha in {1.0, 5.0, 10.0} x 5 seeds:
      - `cql_mlp`: Standard 3-layer ReLU MLP CQL(H)
      - `cql_ln`: Penultimate LayerNorm before final linear Q-head
      - `cql_dr3`: Original DR3 TD-target feature regularizer (control)
      - `cql_ln_dec`: Penultimate LayerNorm + Softmax-OOD cross-state NTK Gram
        regularizer L_{CQL-DR3} (zero extra forward passes!)
    Logs:
      - Anti-conservative penalty leakage P(Delta_V_pen(s) > 0) on high-density,
        low-density (bottom 20% k-NN), and OOD actor rollout states
      - Mean Delta_V_pen(s), exact directional inner-product match error
      - Online evaluation return & true Monte-Carlo Q-overestimation (Q_hat - G_MC)

Writes atomic incremental JSON receipts to `<out-dir>/e3_2_cql_results.json`.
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
# Vectorized Pure-NumPy Continuous-Control Environments (Zero External Deps)
# =============================================================================

class PendulumControlEnv:
    """Classic nonlinear inverted pendulum torque control (3D obs, 1D action in [-1, 1])."""
    name = "Pendulum-Control"
    state_dim = 3
    action_dim = 1
    max_steps = 100

    def __init__(self, seed: int = 0) -> None:
        self.rng = np.random.default_rng(seed)
        self.theta = 0.0
        self.thdot = 0.0
        self.steps = 0

    def reset(self, rng: np.random.Generator | None = None) -> np.ndarray:
        r = rng if rng is not None else self.rng
        self.theta = float(r.uniform(-math.pi, math.pi))
        self.thdot = float(r.uniform(-1.0, 1.0))
        self.steps = 0
        return self._obs()

    def _obs(self) -> np.ndarray:
        return np.array([math.cos(self.theta), math.sin(self.theta), self.thdot / 8.0], dtype=np.float32)

    def step(self, action: np.ndarray) -> tuple[np.ndarray, float, bool]:
        u = float(np.clip(action[0], -1.0, 1.0)) * 2.0
        g, m, l, dt = 10.0, 1.0, 1.0, 0.05
        th = ((self.theta + math.pi) % (2.0 * math.pi)) - math.pi
        cost = th * th + 0.1 * (self.thdot ** 2) + 0.001 * (u * u)
        newthdot = self.thdot + (3.0 * g / (2.0 * l) * math.sin(self.theta) + 3.0 / (m * l * l) * u) * dt
        newthdot = float(np.clip(newthdot, -8.0, 8.0))
        self.theta = self.theta + newthdot * dt
        self.thdot = newthdot
        self.steps += 1
        reward = -cost / 10.0 + 0.5  # scaled around [-0.5, +0.5] per step
        done = self.steps >= self.max_steps
        return self._obs(), float(reward), done

    def expert_action(self, obs: np.ndarray) -> np.ndarray:
        theta = math.atan2(float(obs[1]), float(obs[0]))
        thdot = float(obs[2]) * 8.0
        # Energy-pumping swing-up + PD upright stabilization
        if abs(theta) < 0.7:
            u = -3.0 * theta - 0.7 * thdot
        else:
            energy = 0.5 * (thdot ** 2) + 10.0 * (math.cos(theta) - 1.0)
            u = 1.5 * math.copysign(1.0, thdot * math.cos(theta) + 1e-4) * (1.0 if energy < 0 else -0.5)
        return np.array([np.clip(u / 2.0, -1.0, 1.0)], dtype=np.float32)


class Hopper2DLocomotionEnv:
    """Nonlinear 6D planar hopper/walker locomotion (6D state, 2D action in [-1, 1]^2).

    State: [z (height), pitch, leg_angle, vx, vz, pitch_dot].
    Action: [thrust_impulse, pitch_torque].
    """
    name = "Hopper2D-Locomotion"
    state_dim = 6
    action_dim = 2
    max_steps = 120

    def __init__(self, seed: int = 0) -> None:
        self.rng = np.random.default_rng(seed)
        self.s = np.zeros(6, dtype=np.float32)
        self.steps = 0

    def reset(self, rng: np.random.Generator | None = None) -> np.ndarray:
        r = rng if rng is not None else self.rng
        self.s = np.array([
            1.0 + r.uniform(-0.08, 0.08),
            r.uniform(-0.15, 0.15),
            r.uniform(-0.15, 0.15),
            r.uniform(0.0, 0.3),
            r.uniform(-0.1, 0.1),
            r.uniform(-0.1, 0.1),
        ], dtype=np.float32)
        self.steps = 0
        return self.s.copy()

    def step(self, action: np.ndarray) -> tuple[np.ndarray, float, bool]:
        a0 = float(np.clip(action[0], -1.0, 1.0))  # leg extension / thrust
        a1 = float(np.clip(action[1], -1.0, 1.0))  # hip/torso torque
        z, pitch, leg, vx, vz, pdot = [float(x) for x in self.s]
        dt = 0.04
        # Ground contact spring-damper when z < 0.95
        contact = 1.0 if z < 0.95 else 0.0
        ground_f = contact * (18.0 * (0.95 - z) - 3.0 * vz + 6.5 * max(0.0, a0 + 0.35))
        ax = contact * (4.5 * math.sin(pitch + 0.35 * leg) + 3.2 * a0 * math.cos(pitch)) - 0.15 * vx
        az = -9.81 + ground_f
        pacc = 3.5 * a1 - 2.2 * pitch - 0.6 * pdot + 0.8 * contact * math.sin(pitch)

        vx = float(np.clip(vx + ax * dt, -4.0, 5.0))
        vz = float(np.clip(vz + az * dt, -5.0, 5.0))
        pdot = float(np.clip(pdot + pacc * dt, -5.0, 5.0))
        z = float(np.clip(z + vz * dt, 0.2, 2.5))
        pitch = float(np.clip(pitch + pdot * dt, -1.5, 1.5))
        leg = float(np.clip(0.85 * leg + 0.35 * a0 - 0.15 * a1, -1.2, 1.2))

        self.s = np.array([z, pitch, leg, vx, vz, pdot], dtype=np.float32)
        self.steps += 1
        fell = (z < 0.45) or (abs(pitch) > 1.05)
        reward = 0.8 * vx + 0.35 * (1.0 - abs(pitch)) - 0.05 * (a0 * a0 + a1 * a1) - (1.5 if fell else 0.0)
        done = fell or (self.steps >= self.max_steps)
        return self.s.copy(), float(reward), done

    def expert_action(self, obs: np.ndarray) -> np.ndarray:
        z, pitch, leg, vx, vz, pdot = [float(x) for x in obs]
        # Stable forward hopping controller
        target_pitch = 0.22 - 0.05 * max(0.0, vx - 1.8)
        a0 = 0.85 if z < 0.92 else (-0.25 if vz > 0.4 else 0.35)
        a1 = np.clip(2.2 * (target_pitch - pitch) - 0.55 * pdot, -1.0, 1.0)
        return np.array([np.clip(a0, -1.0, 1.0), a1], dtype=np.float32)


class PointMazeAliasedEnv:
    """11D continuous-control navigation with high-aliasing shared features (AntMaze analogue).

    4D kinematics [x, y, vx, vy] + 7D correlated global corridor/context features so
    distant junctions share strongly positive representation inner products while requiring
    opposite turn directions (creating genuine neural NTK cross-state penalty leverage!).
    """
    name = "PointMaze-Aliased"
    state_dim = 11
    action_dim = 2
    max_steps = 80

    def __init__(self, seed: int = 0) -> None:
        self.rng = np.random.default_rng(seed)
        self.pos = np.zeros(2, dtype=np.float32)
        self.vel = np.zeros(2, dtype=np.float32)
        self.goal = np.array([1.0, 1.0], dtype=np.float32)
        self.steps = 0

    def reset(self, rng: np.random.Generator | None = None) -> np.ndarray:
        r = rng if rng is not None else self.rng
        # 80% start in lower corridor, 20% in upper-left rare junction requiring opposite action!
        if r.random() < 0.80:
            self.pos = np.array([r.uniform(-1.0, -0.3), r.uniform(-1.0, -0.3)], dtype=np.float32)
            self.goal = np.array([0.8, 0.8], dtype=np.float32)
        else:
            self.pos = np.array([r.uniform(0.3, 1.0), r.uniform(-1.0, -0.3)], dtype=np.float32)
            self.goal = np.array([-0.8, 0.8], dtype=np.float32)
        self.vel = np.zeros(2, dtype=np.float32)
        self.steps = 0
        return self._obs()

    def _obs(self) -> np.ndarray:
        x, y = float(self.pos[0]), float(self.pos[1])
        vx, vy = float(self.vel[0]), float(self.vel[1])
        gx, gy = float(self.goal[0]), float(self.goal[1])
        # 7D shared/aliased context features dominated by common global cues + subtle goal sign
        shared = np.array([
            0.9,
            0.7 * y + 0.3,
            0.6 * math.cos(y) + 0.4,
            0.5 * math.sin(y) + 0.5,
            0.4 * (x * x + y * y),
            0.3 * gx + 0.6,
            0.3 * gy + 0.6,
        ], dtype=np.float32)
        return np.concatenate([np.array([x, y, vx, vy], dtype=np.float32), shared])

    def step(self, action: np.ndarray) -> tuple[np.ndarray, float, bool]:
        a = np.clip(np.asarray(action, dtype=np.float32), -1.0, 1.0)
        self.vel = np.clip(0.82 * self.vel + 0.25 * a, -1.2, 1.2)
        self.pos = np.clip(self.pos + 0.15 * self.vel, -1.5, 1.5)
        self.steps += 1
        dist = float(np.linalg.norm(self.pos - self.goal))
        reached = dist < 0.25
        reward = (1.5 if reached else -0.25 * dist) - 0.03 * float(np.sum(a * a))
        done = reached or (self.steps >= self.max_steps)
        return self._obs(), float(reward), done

    def expert_action(self, obs: np.ndarray) -> np.ndarray:
        x, y, vx, vy = float(obs[0]), float(obs[1]), float(obs[2]), float(obs[3])
        gx = (float(obs[9]) - 0.6) / 0.3
        gy = (float(obs[10]) - 0.6) / 0.3
        dx, dy = gx - x, gy - y
        norm = max(math.hypot(dx, dy), 1e-4)
        ax = 1.2 * dx / norm - 0.35 * vx
        ay = 1.2 * dy / norm - 0.35 * vy
        return np.clip(np.array([ax, ay], dtype=np.float32), -1.0, 1.0)


def collect_offline_dataset(
    env: Any,
    dataset_type: str,
    n_transitions: int,
    seed: int = 0,
) -> dict[str, np.ndarray]:
    """Generate deterministic offline RL buffer from real policy rollouts."""
    rng = np.random.default_rng(seed)
    obs_list, act_list, rew_list, next_obs_list, done_list = [], [], [], [], []
    ep_idx = 0
    while len(obs_list) < n_transitions:
        s = env.reset(rng)
        ep_idx += 1
        # Choose behavior mixture per episode
        if dataset_type == "medium":
            noise_std, expert_p = 0.45, 0.70
        elif dataset_type == "medium-replay":
            r = rng.random()
            if r < 0.45:
                noise_std, expert_p = 1.0, 0.0  # random exploration
            elif r < 0.80:
                noise_std, expert_p = 0.55, 0.65  # medium
            else:
                noise_std, expert_p = 0.20, 0.90  # near-expert
        elif dataset_type == "random+expert":
            if rng.random() < 0.75:
                noise_std, expert_p = 1.0, 0.0
            else:
                noise_std, expert_p = 0.12, 1.0
        else:
            noise_std, expert_p = 0.5, 0.6

        for _ in range(env.max_steps):
            if rng.random() < expert_p:
                a = env.expert_action(s) + rng.normal(0.0, noise_std, size=env.action_dim).astype(np.float32)
            else:
                a = rng.uniform(-1.0, 1.0, size=env.action_dim).astype(np.float32)
            a = np.clip(a, -1.0, 1.0)
            ns, rew, done = env.step(a)
            obs_list.append(s)
            act_list.append(a)
            rew_list.append(rew)
            next_obs_list.append(ns)
            done_list.append(float(done))
            s = ns
            if done or len(obs_list) >= n_transitions:
                break

    obs = np.asarray(obs_list[:n_transitions], dtype=np.float32)
    act = np.asarray(act_list[:n_transitions], dtype=np.float32)
    rew = np.asarray(rew_list[:n_transitions], dtype=np.float32)
    nobs = np.asarray(next_obs_list[:n_transitions], dtype=np.float32)
    done = np.asarray(done_list[:n_transitions], dtype=np.float32)

    # Partition held-out probe states (+ paired data actions!) into top-20% & bottom-20% k-NN density
    mean = obs.mean(axis=0, keepdims=True)
    std = obs.std(axis=0, keepdims=True) + 1e-6
    obs_norm = (obs - mean) / std
    n_probe = min(400, len(obs))
    probe_idx = rng.choice(len(obs), size=n_probe, replace=False)
    ref_idx = rng.choice(len(obs), size=min(1500, len(obs)), replace=False)
    dists = np.linalg.norm(obs_norm[probe_idx, None, :] - obs_norm[None, ref_idx, :], axis=-1)
    k_nn = min(10, dists.shape[1] - 1)
    kth_dist = np.partition(dists, k_nn, axis=1)[:, k_nn]
    order = np.argsort(kth_dist)  # ascending distance = descending density
    q20 = max(16, n_probe // 5)
    hi_idx = probe_idx[order[:q20]]
    lo_idx = probe_idx[order[-q20:]]

    return {
        "obs": obs,
        "act": act,
        "rew": rew,
        "next_obs": nobs,
        "done": done,
        "high_density_states": obs[hi_idx],
        "high_density_actions": act[hi_idx],
        "low_density_states": obs[lo_idx],
        "low_density_actions": act[lo_idx],
    }


# =============================================================================
# Part A: Exact Stage-0 Shared-Feature 4D Neural MLP Probe (Aviral Diagnostic)
# =============================================================================

def run_part_a_shared_feature_probe(device: torch.device, seeds: list[int], steps: int) -> dict[str, Any]:
    """Exact PyTorch MLP reproduction of Stage-0 80%/20% high/low-support leverage."""

    class ProbeQ(nn.Module):
        def __init__(self, use_ln: bool = False) -> None:
            super().__init__()
            self.fc1 = nn.Linear(5, 64)
            self.fc2 = nn.Linear(64, 64)
            self.ln = nn.LayerNorm(64) if use_ln else nn.Identity()
            self.head = nn.Linear(64, 1)

        def features(self, s: torch.Tensor, a: torch.Tensor) -> torch.Tensor:
            x = torch.cat([s, a], dim=-1)
            h = F.relu(self.fc1(x))
            h = self.ln(F.relu(self.fc2(h)))
            return h

        def forward(self, s: torch.Tensor, a: torch.Tensor) -> torch.Tensor:
            return self.head(self.features(s, a)).squeeze(-1)

    arms = ["cql_rho_mlp", "cql_h_mlp", "cql_rho_ln", "cql_h_ln", "cql_h_ln_dec"]
    agg: dict[str, dict[str, list[float]]] = {
        arm: {"s1_anti": [], "s2_anti": [], "s1_dv": [], "s2_dv": [], "jvp_rel_err": []}
        for arm in arms
    }

    for seed in seeds:
        torch.manual_seed(seed)
        np.random.seed(seed)
        # 80% high-support S1 (shared coords ~ +1, opposing coord +0.2, data action -0.8)
        # 20% low-support S2 (shared coords ~ +1, opposing coord -0.2, data action +0.8)
        n1, n2 = 320, 80
        s1 = torch.cat([
            torch.ones(n1, 3) + 0.08 * torch.randn(n1, 3),
            0.25 + 0.05 * torch.randn(n1, 1),
        ], dim=-1).to(device)
        a1 = (-0.8 + 0.08 * torch.randn(n1, 1)).clamp(-1, 1).to(device)
        y1 = (1.0 + 0.05 * torch.randn(n1)).to(device)

        s2 = torch.cat([
            torch.ones(n2, 3) + 0.08 * torch.randn(n2, 3),
            -0.25 + 0.05 * torch.randn(n2, 1),
        ], dim=-1).to(device)
        a2 = (0.8 + 0.08 * torch.randn(n2, 1)).clamp(-1, 1).to(device)
        y2 = (1.0 + 0.05 * torch.randn(n2)).to(device)

        s_all = torch.cat([s1, s2], dim=0)
        a_all = torch.cat([a1, a2], dim=0)
        y_all = torch.cat([y1, y2], dim=0)
        # Opposing OOD actions: on S1 (data -0.8) OOD is +0.8; on S2 (data +0.8) OOD is -0.8
        a1_ood_target = torch.full_like(a1, 0.8)
        a2_ood_target = torch.full_like(a2, -0.8)
        a_ood_target_all = torch.cat([a1_ood_target, a2_ood_target], dim=0)

        for arm in arms:
            torch.manual_seed(seed + 100)
            use_ln = arm in ("cql_rho_ln", "cql_h_ln", "cql_h_ln_dec")
            use_h = "cql_h" in arm
            use_dec = arm == "cql_h_ln_dec"
            qnet = ProbeQ(use_ln=use_ln).to(device)
            opt = torch.optim.Adam(qnet.parameters(), lr=3e-3)
            alpha = 5.0
            eta = 1e-4

            s1_anti_hist, s2_anti_hist, s1_dv_hist, s2_dv_hist, jvp_errs = [], [], [], [], []
            for step in range(1, steps + 1):
                q_data = qnet(s_all, a_all)
                td_loss = F.mse_loss(q_data, y_all)

                # Sample M=8 OOD actions per state
                M = 8
                B = s_all.shape[0]
                s_rep = s_all.unsqueeze(1).expand(B, M, 4).reshape(B * M, 4)
                if use_h:
                    # Include opposing OOD action + uniform actions across [-1, 1]
                    a_unif = torch.empty(B, M - 1, 1, device=device).uniform_(-1.0, 1.0)
                    a_ood = torch.cat([a_ood_target_all.unsqueeze(1), a_unif], dim=1)
                else:
                    # CQL(rho): push down each state's opposing OOD action (S1: +0.8, S2: -0.8)
                    a_ood = (a_ood_target_all.unsqueeze(1).expand(B, M, 1) + 0.05 * torch.randn(B, M, 1, device=device)).clamp(-1.0, 1.0)
                phi_ood = qnet.features(s_rep, a_ood.reshape(B * M, 1)).reshape(B, M, -1)
                q_ood = qnet.head(phi_ood).squeeze(-1)  # [B, M]

                if use_h:
                    cql_pen = (torch.logsumexp(q_ood, dim=-1) - math.log(M) - q_data).mean()
                else:
                    cql_pen = (q_ood.mean(dim=-1) - q_data).mean()

                reg_loss = torch.tensor(0.0, device=device)
                if use_dec:
                    w_soft = torch.softmax(q_ood.detach(), dim=-1).unsqueeze(-1)  # [B, M, 1]
                    phi_soft = (w_soft * phi_ood).sum(dim=1)  # [B, H]
                    phi_data = qnet.features(s_all, a_all)
                    diff = phi_soft - phi_data
                    diff_shuf = torch.roll(diff, shifts=1, dims=0)
                    reg_loss = 0.25 * (((diff * diff_shuf).sum(dim=-1) / 64.0) ** 2).mean()

                # Measure exact one-step penalty-only Delta V_pen(s) on the OOD / conservative gap!
                # In tabular RL, pushing down Q(s, a_ood) - Q(s, a_data) ALWAYS yields Delta <= 0 (0.0% anti-cons!).
                if step >= steps // 3 and step % 5 == 0:
                    opt.zero_grad()
                    cql_pen.backward(retain_graph=True)
                    grads = [p.grad.detach().clone() if p.grad is not None else torch.zeros_like(p) for p in qnet.parameters()]

                    with torch.no_grad():
                        # Evaluate OOD action Q change (S1 at +0.8, S2 at -0.8) — the exact conservative target!
                        v1_before = qnet(s1, a1_ood_target)
                        v2_before = qnet(s2, a2_ood_target)
                        orig_params = [p.data.clone() for p in qnet.parameters()]
                        for p, g in zip(qnet.parameters(), grads):
                            p.data.add_(g, alpha=-eta * alpha)
                        v1_after = qnet(s1, a1_ood_target)
                        v2_after = qnet(s2, a2_ood_target)
                        for p, orig in zip(qnet.parameters(), orig_params):
                            p.data.copy_(orig)
                        dv1 = v1_after - v1_before
                        dv2 = v2_after - v2_before
                        s1_anti_hist.append(float((dv1 > 0).float().mean().item()))
                        s2_anti_hist.append(float((dv2 > 0).float().mean().item()))
                        s1_dv_hist.append(float(dv1.mean().item()))
                        s2_dv_hist.append(float(dv2.mean().item()))

                    # Verify exact first-order directional derivative match on first probe step
                    if not jvp_errs:
                        v2_mean_scalar = qnet(s2, a2_ood_target).mean()
                        dq_grads = torch.autograd.grad(v2_mean_scalar, list(qnet.parameters()), retain_graph=True)
                        first_order = -eta * alpha * sum(float((dg * cg).sum().item()) for dg, cg in zip(dq_grads, grads))
                        finite_val = float(dv2.mean().item())
                        rel_err = abs(finite_val - first_order) / max(abs(first_order), 1e-8)
                        jvp_errs.append(rel_err)

                opt.zero_grad()
                (td_loss + alpha * cql_pen + reg_loss).backward()
                opt.step()

            agg[arm]["s1_anti"].append(float(np.mean(s1_anti_hist)))
            agg[arm]["s2_anti"].append(float(np.mean(s2_anti_hist)))
            agg[arm]["s1_dv"].append(float(np.mean(s1_dv_hist)))
            agg[arm]["s2_dv"].append(float(np.mean(s2_dv_hist)))
            agg[arm]["jvp_rel_err"].append(float(np.mean(jvp_errs)))

    summary: dict[str, Any] = {}
    for arm, d in agg.items():
        summary[arm] = {
            "high_support_s1_anti_cons_pct": round(100.0 * float(np.mean(d["s1_anti"])), 2),
            "low_support_s2_anti_cons_pct": round(100.0 * float(np.mean(d["s2_anti"])), 2),
            "high_support_s1_mean_dv": round(float(np.mean(d["s1_dv"])), 6),
            "low_support_s2_mean_dv": round(float(np.mean(d["s2_dv"])), 6),
            "jvp_first_order_rel_err": round(float(np.mean(d["jvp_rel_err"])), 6),
        }
    return summary


# =============================================================================
# Part B: Full Continuous-Control Offline CQL (MLP, LN, DR3, LN-Dec)
# =============================================================================

class QNetwork(nn.Module):
    def __init__(self, state_dim: int, action_dim: int, hidden: int, use_ln: bool = False) -> None:
        super().__init__()
        self.fc1 = nn.Linear(state_dim + action_dim, hidden)
        self.fc2 = nn.Linear(hidden, hidden)
        self.fc3 = nn.Linear(hidden, hidden)
        self.ln = nn.LayerNorm(hidden) if use_ln else nn.Identity()
        self.head = nn.Linear(hidden, 1)

    def features(self, s: torch.Tensor, a: torch.Tensor) -> torch.Tensor:
        h = F.relu(self.fc1(torch.cat([s, a], dim=-1)))
        h = F.relu(self.fc2(h))
        h = self.ln(F.relu(self.fc3(h)))
        return h

    def forward(self, s: torch.Tensor, a: torch.Tensor) -> torch.Tensor:
        return self.head(self.features(s, a)).squeeze(-1)


class SquashedGaussianActor(nn.Module):
    def __init__(self, state_dim: int, action_dim: int, hidden: int) -> None:
        super().__init__()
        self.fc1 = nn.Linear(state_dim, hidden)
        self.fc2 = nn.Linear(hidden, hidden)
        self.mean = nn.Linear(hidden, action_dim)
        self.log_std = nn.Linear(hidden, action_dim)

    def forward(self, s: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        h = F.relu(self.fc2(F.relu(self.fc1(s))))
        mean = self.mean(h)
        log_std = self.log_std(h).clamp(-5.0, 2.0)
        return mean, log_std

    def sample(self, s: torch.Tensor, deterministic: bool = False) -> tuple[torch.Tensor, torch.Tensor]:
        mean, log_std = self(s)
        if deterministic:
            a = torch.tanh(mean)
            return a, torch.zeros(s.shape[0], device=s.device)
        std = log_std.exp()
        u = mean + std * torch.randn_like(mean)
        a = torch.tanh(u)
        # Stable tanh-squashed log-prob (using exact softplus log-det!)
        log_prob = (-0.5 * (((u - mean) / std) ** 2 + 2.0 * log_std + math.log(2.0 * math.pi))).sum(dim=-1)
        log_det = (2.0 * (u.abs() + F.softplus(-2.0 * u.abs()) - math.log(2.0))).sum(dim=-1)
        return a, log_prob + log_det


def evaluate_policy_and_calibration(
    env: Any,
    actor: SquashedGaussianActor,
    q1: QNetwork,
    q2: QNetwork,
    device: torch.device,
    gamma: float,
    n_episodes: int,
    seed: int,
) -> dict[str, Any]:
    """Run real environment rollouts to measure online return, MC Q-calibration & OOD rollout states."""
    rng = np.random.default_rng(seed)
    ep_returns = []
    q_preds = []
    mc_returns = []
    rollout_states = []

    actor.eval()
    q1.eval()
    q2.eval()
    with torch.no_grad():
        for _ in range(n_episodes):
            s = env.reset(rng)
            traj_s, traj_a, traj_r = [], [], []
            for _t in range(env.max_steps):
                s_t = torch.from_numpy(s).unsqueeze(0).to(device)
                a_t, _ = actor.sample(s_t, deterministic=True)
                a_np = a_t.squeeze(0).cpu().numpy()
                ns, r, done = env.step(a_np)
                traj_s.append(s)
                traj_a.append(a_np)
                traj_r.append(r)
                s = ns
                if done:
                    break
            ep_returns.append(float(sum(traj_r)))
            # Compute exact discounted MC returns for calibration error Q_hat(s, pi(s)) - G_MC
            g = 0.0
            disc_g = []
            for r in reversed(traj_r):
                g = r + gamma * g
                disc_g.append(g)
            disc_g.reverse()
            s_batch = torch.from_numpy(np.asarray(traj_s, dtype=np.float32)).to(device)
            a_batch = torch.from_numpy(np.asarray(traj_a, dtype=np.float32)).to(device)
            q_hat = torch.minimum(q1(s_batch, a_batch), q2(s_batch, a_batch)).cpu().numpy()
            q_preds.extend(q_hat.tolist())
            mc_returns.extend(disc_g)
            rollout_states.extend(traj_s)

    actor.train()
    q1.train()
    q2.train()
    q_arr = np.asarray(q_preds, dtype=np.float64)
    mc_arr = np.asarray(mc_returns, dtype=np.float64)
    ood_arr = np.asarray(rollout_states, dtype=np.float32)
    if len(ood_arr) > 128:
        idx = rng.choice(len(ood_arr), size=128, replace=False)
        ood_arr = ood_arr[idx]
    return {
        "eval_return": float(np.mean(ep_returns)),
        "eval_return_std": float(np.std(ep_returns)),
        "q_overestimation": float(np.mean(q_arr - mc_arr)),
        "q_abs_calibration_err": float(np.mean(np.abs(q_arr - mc_arr))),
        "ood_rollout_states": ood_arr,
    }


def measure_cql_penalty_leverage(
    qnet: QNetwork,
    actor: SquashedGaussianActor,
    batch_s: torch.Tensor,
    batch_a: torch.Tensor,
    probe_high_s: torch.Tensor,
    probe_high_a: torch.Tensor,
    probe_low_s: torch.Tensor,
    probe_low_a: torch.Tensor,
    probe_ood_s: torch.Tensor,
    alpha: float,
    action_dim: int,
    n_ood: int = 8,
    eta: float = 1e-4,
) -> dict[str, float]:
    """Exact Aviral Kumar diagnostic: one-step penalty-only Delta_pen(s) (zero TD gradient!).

    Measures BOTH:
      1. Exact tabular-invariant CQL conservative gap change on dataset states:
         Delta_gap(s) = Delta(logsumexp_a Q(s, a_ood) - Q(s, a_data))
         (In tabular RL, Delta_gap(s) <= 0 ALWAYS with 0.0% anti-conservative states;
          any >0% is 100% pure cross-state neural NTK seesaw leverage!)
      2. Direct OOD policy-value change Delta V_pen(s) = Delta Q(s, pi(s)) on OOD rollout states.
    """
    B = batch_s.shape[0]
    s_rep = batch_s.unsqueeze(1).expand(B, n_ood, -1).reshape(B * n_ood, -1)
    a_unif = torch.empty(B, n_ood // 2, action_dim, device=batch_s.device).uniform_(-1.0, 1.0)
    with torch.no_grad():
        s_pol = batch_s.unsqueeze(1).expand(B, n_ood // 2, -1).reshape(B * (n_ood // 2), -1)
        a_pol, _ = actor.sample(s_pol, deterministic=False)
    a_all = torch.cat([a_unif, a_pol.reshape(B, n_ood // 2, action_dim)], dim=1)

    q_ood = qnet(s_rep, a_all.reshape(B * n_ood, action_dim)).reshape(B, n_ood)
    q_data = qnet(batch_s, batch_a)
    cql_pen = (torch.logsumexp(q_ood, dim=-1) - math.log(n_ood) - q_data).mean()

    grads = torch.autograd.grad(cql_pen, list(qnet.parameters()), create_graph=False)

    def _eval_gap_and_v(states: torch.Tensor, data_actions: torch.Tensor | None) -> tuple[float, float]:
        with torch.no_grad():
            n_s = states.shape[0]
            # Fixed random OOD probe actions for before/after evaluation
            a_probe_ood = torch.empty(n_s, n_ood, action_dim, device=states.device).uniform_(-1.0, 1.0)
            s_probe_rep = states.unsqueeze(1).expand(n_s, n_ood, -1).reshape(n_s * n_ood, -1)
            a_pi, _ = actor.sample(states, deterministic=True)

            if data_actions is not None:
                val0 = torch.logsumexp(qnet(s_probe_rep, a_probe_ood.reshape(n_s * n_ood, action_dim)).reshape(n_s, n_ood), dim=-1) - math.log(n_ood) - qnet(states, data_actions)
            else:
                val0 = qnet(states, a_pi)

            orig = [p.data.clone() for p in qnet.parameters()]
            for p, g in zip(qnet.parameters(), grads):
                p.data.add_(g, alpha=-eta * alpha)

            if data_actions is not None:
                val1 = torch.logsumexp(qnet(s_probe_rep, a_probe_ood.reshape(n_s * n_ood, action_dim)).reshape(n_s, n_ood), dim=-1) - math.log(n_ood) - qnet(states, data_actions)
            else:
                val1 = qnet(states, a_pi)

            for p, o in zip(qnet.parameters(), orig):
                p.data.copy_(o)
            dv = val1 - val0
            return float((dv > 0.0).float().mean().item()), float(dv.mean().item())

    hi_frac, hi_dv = _eval_gap_and_v(probe_high_s, probe_high_a)
    lo_frac, lo_dv = _eval_gap_and_v(probe_low_s, probe_low_a)
    ood_frac, ood_dv = _eval_gap_and_v(probe_ood_s, None)
    return {
        "anti_cons_high_pct": 100.0 * hi_frac,
        "anti_cons_low_pct": 100.0 * lo_frac,
        "anti_cons_ood_pct": 100.0 * ood_frac,
        "mean_dv_high": hi_dv,
        "mean_dv_low": lo_dv,
        "mean_dv_ood": ood_dv,
    }


def train_cql_run(
    env: Any,
    dataset: dict[str, np.ndarray],
    arm: str,
    alpha: float,
    seed: int,
    device: torch.device,
    hidden: int,
    grad_steps: int,
    batch_size: int,
    eval_episodes: int,
) -> dict[str, Any]:
    torch.manual_seed(seed)
    np.random.seed(seed)

    use_ln = arm in ("cql_ln", "cql_ln_dec")
    use_dr3 = arm == "cql_dr3"
    use_dec = arm == "cql_ln_dec"
    gamma = 0.99
    tau = 0.005
    n_ood = 8

    q1 = QNetwork(env.state_dim, env.action_dim, hidden, use_ln=use_ln).to(device)
    q2 = QNetwork(env.state_dim, env.action_dim, hidden, use_ln=use_ln).to(device)
    q1_t = QNetwork(env.state_dim, env.action_dim, hidden, use_ln=use_ln).to(device)
    q2_t = QNetwork(env.state_dim, env.action_dim, hidden, use_ln=use_ln).to(device)
    q1_t.load_state_dict(q1.state_dict())
    q2_t.load_state_dict(q2.state_dict())
    actor = SquashedGaussianActor(env.state_dim, env.action_dim, hidden).to(device)

    q_opt = torch.optim.Adam(list(q1.parameters()) + list(q2.parameters()), lr=3e-4)
    a_opt = torch.optim.Adam(actor.parameters(), lr=3e-4)

    obs_t = torch.from_numpy(dataset["obs"]).to(device)
    act_t = torch.from_numpy(dataset["act"]).to(device)
    rew_t = torch.from_numpy(dataset["rew"]).to(device)
    nobs_t = torch.from_numpy(dataset["next_obs"]).to(device)
    done_t = torch.from_numpy(dataset["done"]).to(device)
    probe_hi_s = torch.from_numpy(dataset["high_density_states"]).to(device)
    probe_hi_a = torch.from_numpy(dataset["high_density_actions"]).to(device)
    probe_lo_s = torch.from_numpy(dataset["low_density_states"]).to(device)
    probe_lo_a = torch.from_numpy(dataset["low_density_actions"]).to(device)
    N = obs_t.shape[0]

    lev_history: list[dict[str, float]] = []
    probe_every = max(1, grad_steps // 4)

    for step in range(1, grad_steps + 1):
        idx = torch.randint(0, N, (batch_size,), device=device)
        s, a, r, ns, d = obs_t[idx], act_t[idx], rew_t[idx], nobs_t[idx], done_t[idx]

        with torch.no_grad():
            na, nlogp = actor.sample(ns, deterministic=False)
            tq = torch.minimum(q1_t(ns, na), q2_t(ns, na)) - 0.05 * nlogp
            target_q = r + gamma * (1.0 - d) * tq

        # Reuse penultimate features phi for TD + CQL(H) + DR3 / CQL-LN-Dec (zero extra forward passes!)
        phi1_data = q1.features(s, a)
        phi2_data = q2.features(s, a)
        q1_data = q1.head(phi1_data).squeeze(-1)
        q2_data = q2.head(phi2_data).squeeze(-1)
        td_loss = F.mse_loss(q1_data, target_q) + F.mse_loss(q2_data, target_q)

        # Sample M=8 OOD actions (4 uniform + 4 current policy)
        half = n_ood // 2
        s_rep = s.unsqueeze(1).expand(batch_size, n_ood, -1).reshape(batch_size * n_ood, -1)
        a_unif = torch.empty(batch_size, half, env.action_dim, device=device).uniform_(-1.0, 1.0)
        logp_unif = torch.full((batch_size, half), -env.action_dim * math.log(2.0), device=device)
        with torch.no_grad():
            s_half = s.unsqueeze(1).expand(batch_size, half, -1).reshape(batch_size * half, -1)
            a_pol, logp_pol = actor.sample(s_half, deterministic=False)
        a_ood = torch.cat([a_unif, a_pol.reshape(batch_size, half, env.action_dim)], dim=1).reshape(batch_size * n_ood, env.action_dim)
        logp_ood = torch.cat([logp_unif, logp_pol.reshape(batch_size, half)], dim=1).detach()

        phi1_ood = q1.features(s_rep, a_ood).reshape(batch_size, n_ood, -1)
        phi2_ood = q2.features(s_rep, a_ood).reshape(batch_size, n_ood, -1)
        q1_ood = q1.head(phi1_ood).squeeze(-1)
        q2_ood = q2.head(phi2_ood).squeeze(-1)

        cql1 = (torch.logsumexp(q1_ood, dim=-1) - math.log(n_ood) - q1_data).mean()
        cql2 = (torch.logsumexp(q2_ood, dim=-1) - math.log(n_ood) - q2_data).mean()
        cql_loss = cql1 + cql2

        reg_loss = torch.tensor(0.0, device=device)
        if use_dr3:
            with torch.no_grad():
                na_det, _ = actor.sample(ns, deterministic=True)
            phi1_next = q1.features(ns, na_det)
            phi2_next = q2.features(ns, na_det)
            reg_loss = 1e-3 * (
                (phi1_data * phi1_next).sum(dim=-1).mean() + (phi2_data * phi2_next).sum(dim=-1).mean()
            )
        elif use_dec:
            # Softmax-OOD cross-state NTK Gram regularizer L_{CQL-DR3}
            w1 = torch.softmax(q1_ood.detach(), dim=-1).unsqueeze(-1)
            w2 = torch.softmax(q2_ood.detach(), dim=-1).unsqueeze(-1)
            d1 = (w1 * phi1_ood).sum(dim=1) - phi1_data
            d2 = (w2 * phi2_ood).sum(dim=1) - phi2_data
            d1_s = torch.roll(d1, shifts=1, dims=0)
            d2_s = torch.roll(d2, shifts=1, dims=0)
            scale = 1.0 / float(hidden)
            reg_loss = 0.25 * (
                ((d1 * d1_s).sum(dim=-1) * scale).pow(2).mean()
                + ((d2 * d2_s).sum(dim=-1) * scale).pow(2).mean()
            )

        q_opt.zero_grad()
        (td_loss + alpha * cql_loss + reg_loss).backward()
        nn.utils.clip_grad_norm_(list(q1.parameters()) + list(q2.parameters()), 10.0)
        q_opt.step()

        # Actor update (BC warm-start for first 15% steps, standard CORL CQL recipe)
        a_new, logp_new = actor.sample(s, deterministic=False)
        if step <= int(0.15 * grad_steps):
            actor_loss = F.mse_loss(a_new, a) + 0.05 * logp_new.mean()
        else:
            q_pi = torch.minimum(q1(s, a_new), q2(s, a_new))
            actor_loss = (0.05 * logp_new - q_pi).mean()
        a_opt.zero_grad()
        actor_loss.backward()
        nn.utils.clip_grad_norm_(actor.parameters(), 10.0)
        a_opt.step()

        # Soft target update
        with torch.no_grad():
            for p, pt in zip(q1.parameters(), q1_t.parameters()):
                pt.data.mul_(1.0 - tau).add_(p.data, alpha=tau)
            for p, pt in zip(q2.parameters(), q2_t.parameters()):
                pt.data.mul_(1.0 - tau).add_(p.data, alpha=tau)

        if step % probe_every == 0 or step == grad_steps:
            eval_probe = evaluate_policy_and_calibration(
                env, actor, q1, q2, device, gamma, n_episodes=max(4, eval_episodes // 3), seed=seed + step
            )
            probe_ood = torch.from_numpy(eval_probe["ood_rollout_states"]).to(device)
            lev = measure_cql_penalty_leverage(
                q1, actor, s, a, probe_hi_s, probe_hi_a, probe_lo_s, probe_lo_a, probe_ood, alpha, env.action_dim
            )
            lev_history.append(lev)

    final_eval = evaluate_policy_and_calibration(env, actor, q1, q2, device, gamma, n_episodes=eval_episodes, seed=seed + 999)
    final_lev = lev_history[-1]
    mean_lo_anti = float(np.mean([x["anti_cons_low_pct"] for x in lev_history]))
    mean_ood_anti = float(np.mean([x["anti_cons_ood_pct"] for x in lev_history]))
    return {
        "eval_return": round(final_eval["eval_return"], 3),
        "eval_return_std": round(final_eval["eval_return_std"], 3),
        "q_overestimation": round(final_eval["q_overestimation"], 4),
        "q_abs_calibration_err": round(final_eval["q_abs_calibration_err"], 4),
        "anti_cons_high_pct": round(final_lev["anti_cons_high_pct"], 2),
        "anti_cons_low_pct": round(final_lev["anti_cons_low_pct"], 2),
        "anti_cons_ood_pct": round(final_lev["anti_cons_ood_pct"], 2),
        "mean_traj_anti_cons_low_pct": round(mean_lo_anti, 2),
        "mean_traj_anti_cons_ood_pct": round(mean_ood_anti, 2),
        "mean_dv_low": round(final_lev["mean_dv_low"], 6),
        "mean_dv_ood": round(final_lev["mean_dv_ood"], 6),
    }


def print_markdown_summary(results: dict[str, Any]) -> None:
    print("\n## E3.2 Summary: CQL Neural-FA Penalty Leverage & `CQL-LN-Dec`")
    print("\n### Part A: Shared-Feature 4D Neural MLP Probe (Penalty-Only Delta_V_pen)")
    print("| Variant | High-Support S1 Anti-Cons % | Low-Support S2 Anti-Cons % | S2 Mean Delta_V_pen | JVP Rel Err |")
    print("|---|---|---|---|---|")
    for arm, v in results["part_a_shared_feature_probe"].items():
        print(
            f"| `{arm}` | `{v['high_support_s1_anti_cons_pct']:.1f}%` "
            f"| **`{v['low_support_s2_anti_cons_pct']:.1f}%`** "
            f"| `{v['low_support_s2_mean_dv']:+.5f}` | `{v['jvp_first_order_rel_err']:.4f}` |"
        )

    print("\n### Part B: Continuous-Control Offline RL (Leakage vs. Online Return & Q-Calibration)")
    print("| Task / Dataset | alpha | Arm | Low-Dens Anti-Cons % | OOD Anti-Cons % | Eval Return | Q-Overest (Q_hat - G_MC) |")
    print("|---|---|---|---|---|---|---|")
    for tkey, tval in results.get("part_b_offline_rl", {}).items():
        for akey, aval in tval.items():
            for arm, stats in aval.items():
                agg = stats["aggregate"]
                print(
                    f"| `{tkey}` | `{akey}` | `{arm}` "
                    f"| `{agg['mean_traj_anti_cons_low_pct']:.1f}%` "
                    f"| `{agg['mean_traj_anti_cons_ood_pct']:.1f}%` "
                    f"| `{agg['eval_return']:+.2f} +/- {agg['eval_return_se']:.2f}` "
                    f"| `{agg['q_overestimation']:+.3f}` |"
                )


def main() -> None:
    parser = argparse.ArgumentParser(description="Track E3.2: CQL Neural-FA Penalty Leverage & CQL-LN-Dec")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--smoke", action="store_true", help="Fast CPU smoke test (<20s)")
    mode.add_argument("--full", action="store_true", help="Full multi-seed GPU flagship run")
    parser.add_argument("--out-dir", type=str, default="results/e3_deeprl")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    is_smoke = args.smoke or (not args.full)
    device = torch.device("cuda" if (torch.cuda.is_available() and not is_smoke) else "cpu")
    out_path = Path(args.out_dir) / "e3_2_cql_results.json"
    t0 = time.time()

    results: dict[str, Any] = {
        "experiment": "E3.2_cql_neural_fa_leverage",
        "mode": "smoke" if is_smoke else "full",
        "device": str(device),
        "started_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "status": "running",
        "part_b_offline_rl": {},
    }
    atomic_write_json(out_path, results)

    probe_seeds = [args.seed] if is_smoke else [args.seed + i for i in range(5)]
    probe_steps = 80 if is_smoke else 200
    print(f"[E3.2] Running Part A: Shared-Feature 4D Neural MLP Probe (device={device}, seeds={len(probe_seeds)})...")
    results["part_a_shared_feature_probe"] = run_part_a_shared_feature_probe(device, probe_seeds, probe_steps)
    atomic_write_json(out_path, results)

    if is_smoke:
        tasks = [
            (PendulumControlEnv(0), "medium-replay", 2000),
            (PointMazeAliasedEnv(0), "random+expert", 2000),
        ]
        alphas = [5.0]
        seeds = [args.seed]
        arms = ["cql_mlp", "cql_ln", "cql_ln_dec"]
        hidden, grad_steps, batch_size, eval_eps = 64, 140, 128, 6
    else:
        tasks = [
            (PendulumControlEnv(0), "medium-replay", 12000),
            (PendulumControlEnv(1), "random+expert", 12000),
            (Hopper2DLocomotionEnv(0), "medium", 15000),
            (Hopper2DLocomotionEnv(1), "medium-replay", 15000),
            (PointMazeAliasedEnv(0), "random+expert", 15000),
        ]
        alphas = [1.0, 5.0, 10.0]
        seeds = [args.seed + i for i in range(5)]
        arms = ["cql_mlp", "cql_ln", "cql_dr3", "cql_ln_dec"]
        hidden, grad_steps, batch_size, eval_eps = 192, 1600, 256, 20

    print(f"[E3.2] Running Part B: Offline RL Suite ({len(tasks)} tasks x {len(alphas)} alphas x {len(arms)} arms x {len(seeds)} seeds)...")
    for env, dtype, n_trans in tasks:
        tkey = f"{env.name}/{dtype}"
        ds = collect_offline_dataset(env, dtype, n_transitions=n_trans, seed=args.seed + 7)
        results["part_b_offline_rl"][tkey] = {}
        for alpha in alphas:
            akey = f"alpha={alpha:.1f}"
            results["part_b_offline_rl"][tkey][akey] = {}
            for arm in arms:
                per_seed = []
                for s in seeds:
                    r = train_cql_run(
                        env, ds, arm=arm, alpha=alpha, seed=s, device=device,
                        hidden=hidden, grad_steps=grad_steps, batch_size=batch_size, eval_episodes=eval_eps,
                    )
                    per_seed.append({"seed": s, **r})
                n_s = len(per_seed)
                agg = {
                    "eval_return": round(float(np.mean([x["eval_return"] for x in per_seed])), 3),
                    "eval_return_se": round(float(np.std([x["eval_return"] for x in per_seed]) / math.sqrt(n_s)), 3),
                    "q_overestimation": round(float(np.mean([x["q_overestimation"] for x in per_seed])), 4),
                    "q_abs_calibration_err": round(float(np.mean([x["q_abs_calibration_err"] for x in per_seed])), 4),
                    "anti_cons_low_pct": round(float(np.mean([x["anti_cons_low_pct"] for x in per_seed])), 2),
                    "anti_cons_ood_pct": round(float(np.mean([x["anti_cons_ood_pct"] for x in per_seed])), 2),
                    "mean_traj_anti_cons_low_pct": round(float(np.mean([x["mean_traj_anti_cons_low_pct"] for x in per_seed])), 2),
                    "mean_traj_anti_cons_ood_pct": round(float(np.mean([x["mean_traj_anti_cons_ood_pct"] for x in per_seed])), 2),
                }
                results["part_b_offline_rl"][tkey][akey][arm] = {"aggregate": agg, "per_seed": per_seed}
                atomic_write_json(out_path, results)
                print(
                    f"  [E3.2] {tkey} {akey} {arm:10s} | low_anti={agg['mean_traj_anti_cons_low_pct']:5.1f}% "
                    f"ood_anti={agg['mean_traj_anti_cons_ood_pct']:5.1f}% | ret={agg['eval_return']:+6.2f} "
                    f"q_over={agg['q_overestimation']:+6.3f}"
                )

    results["status"] = "completed"
    results["elapsed_seconds"] = round(time.time() - t0, 2)
    atomic_write_json(out_path, results)
    print_markdown_summary(results)
    print(f"\n[E3.2] Saved receipt -> {out_path} ({results['elapsed_seconds']}s)")


if __name__ == "__main__":
    main()
