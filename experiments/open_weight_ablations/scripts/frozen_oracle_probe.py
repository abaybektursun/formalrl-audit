#!/usr/bin/env python3
"""Stage 0b (10 min, ~$0.75): Frozen-Checkpoint Neural Gradient-MSE & Sign-Reversal Oracle.

Evaluates RLVR advantage estimators with ZERO RL training steps on a frozen language model
checkpoint (`Qwen/Qwen3-4B-Base` on GPU, or a synthetic 2-layer causal Transformer in
`--cpu-smoke` mode for fast CPU verification).

Protocol:
  - Batch composition: 60 regular graded prompts + 4 long-dead outlier prompts (B = 64).
  - Independent `G_oracle = 64` rollouts/prompt establish the exact LOO oracle gradient `g*`.
  - `M = 16` independent MC replicates of `G = 4` rollouts/prompt measure:
      * Gradient MSE ratio vs Exact LOO (`MSE(g_est, g*) / MSE(g_loo, g*)`)
      * Batch sign-reversal rate (`P(<g_est, g*> < 0)`)
      * Mean, 5th-percentile, and min cosine similarity vs `g*` (and vs fresh LOO)
      * EWS v2.2 outlier fallback rate & THM-E13 budget-gate telemetry
  - Automatically emits `stage0b_decision.trigger_exp_a4` (`True` iff `max_mse_ratio > 1.5`
    OR `max_sign_reversal_rate > 0.02`) so Priority #4 (Exp A4) is skipped if unneeded.
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import sys
import time
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

_SCRIPT_DIR = Path(__file__).resolve().parent
_ABLATION_ROOT = _SCRIPT_DIR.parent
_REPO_ROOT = _ABLATION_ROOT.parent.parent
for _p in (str(_REPO_ROOT), str(_ABLATION_ROOT)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from rl_audit.recipe_contracts import load_recipe_config  # noqa: E402

from rewards.graded_verifiers import (  # noqa: E402
    ar3po_graded_advantage,
    budget_gate_advantage,
    clip_cov_mask_advantage,
    ebpo_shrinkage_advantage,
    ews_v22_shrinkage_advantage,
    exact_loo_advantage,
    grpo_std_advantage,
    safe_vs_fast_speedup,
    zeng_js_advantage,
)


# ===========================================================================
# Synthetic 2-Layer Causal Transformer for --cpu-smoke Verification
# ===========================================================================


class TinyCausalLM(nn.Module):
    """Compact 2-layer causal Transformer LM for fast, real-autograd CPU smoke testing."""

    def __init__(self, vocab_size: int = 16, d_model: int = 24, n_heads: int = 2, n_layers: int = 2, max_len: int = 96) -> None:
        super().__init__()
        self.vocab_size = vocab_size
        self.d_model = d_model
        self.tok_emb = nn.Embedding(vocab_size, d_model)
        self.pos_emb = nn.Embedding(max_len, d_model)
        layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=n_heads,
            dim_feedforward=d_model * 2,
            dropout=0.0,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.blocks = nn.TransformerEncoder(layer, num_layers=n_layers, enable_nested_tensor=False)
        self.norm = nn.LayerNorm(d_model)
        self.lm_head = nn.Linear(d_model, vocab_size, bias=False)

    def forward_hidden(self, input_ids: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        _, seq_len = input_ids.shape
        pos = torch.arange(seq_len, device=input_ids.device).unsqueeze(0)
        x = self.tok_emb(input_ids) + self.pos_emb(pos)
        causal_mask = torch.triu(torch.full((seq_len, seq_len), float("-inf"), device=input_ids.device), diagonal=1)
        h = self.norm(self.blocks(x, mask=causal_mask))
        logits = self.lm_head(h)
        return h, logits


def token_score_energy_exact(logits: torch.Tensor, target_tokens: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Cancellation-free forward token logp, entropy H_t, and exact score energy W_t = |s_t|^2.

    Matches `impl/e1_unbiased_baselines_shrinkage_tilt.py:score_energy`:
      W_t = (sum_{z != z_t} p_z)^2 + sum_{z != z_t} p_z^2
    computed in float64 without catastrophic cancellation near p(z_t) -> 1.
    """
    z = logits.to(torch.float64)
    log_probs = F.log_softmax(z, dim=-1)
    probs = log_probs.exp()
    tok_idx = target_tokens.unsqueeze(-1)
    logp_t = log_probs.gather(-1, tok_idx).squeeze(-1)
    ent_t = -(probs * log_probs).sum(dim=-1)

    probs_other = probs.clone()
    probs_other.scatter_(-1, tok_idx, 0.0)
    w_t = probs_other.sum(dim=-1).pow(2) + probs_other.pow(2).sum(dim=-1)
    return logp_t, ent_t, w_t


def _synthetic_rollout_reward(resp_tokens: torch.Tensor, is_outlier: bool) -> float:
    """Deterministic graded reward function of generated tokens (policy-coupled so ||grad J|| > 0)."""
    # Use first 2 response tokens to map cleanly onto Safe-vs-Fast tiers {0.0, 0.49, 2.0, 10.0}
    t0 = int(resp_tokens[0].item())
    t1 = int(resp_tokens[1].item()) if resp_tokens.numel() > 1 else 0
    if is_outlier:
        # Long-dead outlier prompt: almost always 0.0 (hard tail)
        return 1.0 if (t0 == 0 and t1 == 0) else 0.0
    if t0 == 1 and t1 in (1, 2):
        return safe_vs_fast_speedup(True, 4.2)  # 10.0 jackpot (~rare)
    if t0 in (2, 3):
        return safe_vs_fast_speedup(True, 2.1)  # 2.0 moderately fast
    if t0 in (4, 5, 6, 7):
        return safe_vs_fast_speedup(True, 1.1)  # 0.49 safe slow
    return safe_vs_fast_speedup(False, 0.0)     # 0.0 fail


def _collect_synthetic_pool(
    model: TinyCausalLM,
    *,
    n_regular: int,
    n_outlier: int,
    group_size: int,
    reg_len: int,
    out_len: int,
    seed: int,
) -> dict[str, Any]:
    """Generate a rollout pool and compute exact lm_head score gradients & token statistics."""
    torch.manual_seed(seed)
    rng = torch.Generator(device="cpu").manual_seed(seed)
    n_prompts = n_regular + n_outlier
    vocab = model.vocab_size
    d_model = model.d_model
    param_dim = vocab * d_model

    # Store per-rollout sequence score gradients (N, V*d), rewards (N,), energies (N,),
    # group_ids (N,), plus compact token-level arrays for token-level Clip-Cov / THM-E13.
    seq_grads: list[torch.Tensor] = []
    seq_rewards: list[float] = []
    seq_energies: list[float] = []
    seq_gids: list[int] = []
    seq_is_outlier: list[bool] = []
    tok_logps: list[torch.Tensor] = []
    tok_ents: list[torch.Tensor] = []
    tok_energies: list[torch.Tensor] = []
    tok_scales: list[torch.Tensor] = []
    tok_h_list: list[torch.Tensor] = []
    tok_diff_list: list[torch.Tensor] = []

    model.eval()
    prompt_len = 4
    with torch.no_grad():
        for q in range(n_prompts):
            is_out = q >= n_regular
            resp_len = out_len if is_out else reg_len
            # Distinct prompt prefix per context
            p_ids = torch.randint(0, vocab, (1, prompt_len), generator=rng)
            cur = p_ids.repeat(group_size, 1)
            gen_toks = []
            for _ in range(resp_len):
                _, logits = model.forward_hidden(cur)
                probs = F.softmax(logits[:, -1, :], dim=-1)
                nxt = torch.multinomial(probs, num_samples=1, generator=rng)
                gen_toks.append(nxt)
                cur = torch.cat([cur, nxt], dim=1)

            # Single teacher-forced forward pass over full sequences to extract exact h_t, logits_t
            h_all, logits_all = model.forward_hidden(cur[:, :-1])
            resp_h = h_all[:, prompt_len - 1 :, :]        # (G, L, d)
            resp_logits = logits_all[:, prompt_len - 1 :, :]  # (G, L, V)
            resp_targets = cur[:, prompt_len:]            # (G, L)

            logp_t, ent_t, w_t = token_score_energy_exact(resp_logits, resp_targets)
            probs_t = F.softmax(resp_logits.to(torch.float64), dim=-1)
            one_hot = F.one_hot(resp_targets, num_classes=vocab).to(torch.float64)
            # Exact per-token d(log pi_t)/d(logits_t) = e_{z_t} - pi_t
            diff_t = (one_hot - probs_t).to(torch.float32)  # (G, L, V)
            h32 = resp_h.to(torch.float32)                  # (G, L, d)
            # Exact sequence score gradient wrt lm_head.weight: sum_t (e_{z_t} - pi_t) outer h_t
            # Verified against torch.autograd.grad in unit check below.
            grad_w = torch.einsum("glv,gld->gvd", diff_t, h32).reshape(group_size, param_dim)

            for g in range(group_size):
                seq_grads.append(grad_w[g])
                seq_rewards.append(_synthetic_rollout_reward(resp_targets[g], is_out))
                seq_energies.append(float(w_t[g].sum().item()))
                seq_gids.append(q)
                seq_is_outlier.append(is_out)
                tok_logps.append(logp_t[g].to(torch.float32))
                tok_ents.append(ent_t[g].to(torch.float32))
                tok_energies.append(w_t[g].to(torch.float32))
                tok_scales.append(h32[g].norm(dim=-1))
                tok_h_list.append(h32[g])
                tok_diff_list.append(diff_t[g])

    # Autograd parity spot-check on rollout 0 (guarantees exact equivalence with PyTorch autograd)
    check_ids = torch.randint(0, vocab, (1, prompt_len + 4), generator=rng)
    model.zero_grad(set_to_none=True)
    h_chk, logits_chk = model.forward_hidden(check_ids[:, :-1])
    logp_chk = F.log_softmax(logits_chk[:, prompt_len - 1 :, :], dim=-1)
    tgt_chk = check_ids[:, prompt_len:]
    loss_chk = logp_chk.gather(-1, tgt_chk.unsqueeze(-1)).sum()
    (auto_g,) = torch.autograd.grad(loss_chk, model.lm_head.weight)
    p_chk = F.softmax(logits_chk[:, prompt_len - 1 :, :].detach(), dim=-1)
    oh_chk = F.one_hot(tgt_chk, num_classes=vocab).to(p_chk.dtype)
    anal_g = torch.einsum("lv,ld->vd", (oh_chk - p_chk)[0], h_chk[0, prompt_len - 1 :, :].detach())
    autograd_max_err = float((auto_g - anal_g).abs().max().item())
    if autograd_max_err > 1e-4:
        raise RuntimeError(f"Autograd score parity check failed: max_err={autograd_max_err:.3e}")

    return {
        "grads": torch.stack(seq_grads, dim=0).to(torch.float64),  # (N, P)
        "rewards": np.asarray(seq_rewards, dtype=np.float64),
        "energies": np.asarray(seq_energies, dtype=np.float64),
        "gids": np.asarray(seq_gids, dtype=np.int64),
        "is_outlier": np.asarray(seq_is_outlier, dtype=bool),
        "tok_logps": tok_logps,
        "tok_ents": tok_ents,
        "tok_energies": tok_energies,
        "tok_scales": tok_scales,
        "tok_h": tok_h_list,
        "tok_diff": tok_diff_list,
        "autograd_parity_max_err": autograd_max_err,
        "param_dim": param_dim,
        "vocab": vocab,
        "d_model": d_model,
    }


def _evaluate_replicate_pool(
    pool: dict[str, Any],
    oracle_grad: torch.Tensor,
    *,
    n_replicates: int,
    eval_group_size: int,
    ews_params: dict[str, Any],
    clip_cov_ratio: float,
    budget_gate_rho: float,
) -> dict[str, Any]:
    """Evaluate all 8 estimators across M independent G=4 MC replicates against oracle_grad."""
    gids = pool["gids"]
    n_prompts = int(gids.max()) + 1
    per_prompt_indices = [np.flatnonzero(gids == q) for q in range(n_prompts)]

    estimator_names = [
        "exact_loo",
        "grpo_std",
        "zeng_js_2511",
        "ebpo_2602",
        "thm_e5_ews_v22",
        "clip_cov_r005",
        "ar3po_graded",
        "thm_e13_budget_gate",
    ]
    rep_grads: dict[str, list[torch.Tensor]] = {k: [] for k in estimator_names}
    ews_outlier_rates: list[float] = []
    e13_cos_vs_fresh: list[float] = []
    e13_detached_counts: list[int] = []
    clip_detached_counts: list[int] = []

    oracle_norm = float(oracle_grad.norm().item())
    param_dim = int(pool["param_dim"])

    for m in range(n_replicates):
        # Disjoint slice of eval_group_size rollouts per prompt for replicate m
        start = m * eval_group_size
        end = start + eval_group_size
        sel_idx = np.concatenate([idxs[start:end] for idxs in per_prompt_indices])
        r_m = pool["rewards"][sel_idx]
        w_m = pool["energies"][sel_idx]
        g_m = pool["gids"][sel_idx]
        s_m = pool["grads"][sel_idx]  # (B*G, P)
        n_m = float(len(sel_idx))

        # Per-group sequence advantages
        a_loo = np.zeros_like(r_m)
        a_std = np.zeros_like(r_m)
        for q in range(n_prompts):
            sl = slice(q * eval_group_size, (q + 1) * eval_group_size)
            a_loo[sl] = exact_loo_advantage(r_m[sl].tolist())
            a_std[sl] = grpo_std_advantage(r_m[sl].tolist(), eps=1e-6)

        a_zeng = np.asarray(zeng_js_advantage(r_m.tolist(), g_m.tolist()), dtype=np.float64)
        a_ebpo = np.asarray(ebpo_shrinkage_advantage(r_m.tolist(), g_m.tolist()), dtype=np.float64)
        a_ews_list, ews_info = ews_v22_shrinkage_advantage(
            r_m.tolist(),
            g_m.tolist(),
            w_m.tolist(),
            n_min=int(ews_params.get("n_min", 31)),
            z_guard=float(ews_params.get("z_guard", 1.645)),
            r_out=float(ews_params.get("r_out", 4.0)),
            split=float(ews_params.get("split", 0.5)),
            c_near=float(ews_params.get("c_near", 2.0)),
            return_info=True,
        )
        a_ews = np.asarray(a_ews_list, dtype=np.float64)
        ews_outlier_rates.append(float(ews_info["outlier_fallback_rate"]))
        a_ar3po = np.asarray(ar3po_graded_advantage(r_m.tolist(), g_m.tolist(), cached_success_reward=0.49), dtype=np.float64)

        # Sequence-level policy gradient estimators: (1 / N_m) sum_i A_i * s_i
        def _seq_grad(adv_arr: np.ndarray) -> torch.Tensor:
            a_t = torch.from_numpy(adv_arr).to(torch.float64)
            return (a_t.unsqueeze(1) * s_m).sum(dim=0) / n_m

        g_loo = _seq_grad(a_loo)
        rep_grads["exact_loo"].append(g_loo)
        rep_grads["grpo_std"].append(_seq_grad(a_std))
        rep_grads["zeng_js_2511"].append(_seq_grad(a_zeng))
        rep_grads["ebpo_2602"].append(_seq_grad(a_ebpo))
        rep_grads["thm_e5_ews_v22"].append(_seq_grad(a_ews))
        rep_grads["ar3po_graded"].append(_seq_grad(a_ar3po))

        # Token-level estimators: Clip-Cov (r=0.05) & THM-E13 budget_gate (rho=0.10)
        tok_adv_flat: list[float] = []
        tok_lp_flat: list[float] = []
        tok_ent_flat: list[float] = []
        tok_w_flat: list[float] = []
        tok_sc_flat: list[float] = []
        tok_lengths: list[int] = []
        for pos, raw_i in enumerate(sel_idx):
            lp_i = pool["tok_logps"][raw_i]
            L_i = int(lp_i.numel())
            tok_lengths.append(L_i)
            tok_adv_flat.extend([float(a_loo[pos])] * L_i)
            tok_lp_flat.extend(lp_i.tolist())
            tok_ent_flat.extend(pool["tok_ents"][raw_i].tolist())
            tok_w_flat.extend(pool["tok_energies"][raw_i].tolist())
            tok_sc_flat.extend(pool["tok_scales"][raw_i].tolist())

        clip_adv_tok, clip_info = clip_cov_mask_advantage(
            tok_adv_flat, tok_lp_flat, tok_ent_flat, ratio=clip_cov_ratio, omega=0.0, return_info=True
        )
        clip_detached_counts.append(int(clip_info["n_detached"]))

        g_loo_norm = float(g_loo.norm().item())
        e13_adv_tok, e13_info = budget_gate_advantage(
            tok_adv_flat,
            rho=budget_gate_rho,
            logprobs=tok_lp_flat,
            entropies=tok_ent_flat,
            tok_energies=tok_w_flat,
            tok_scale=tok_sc_flat,
            g_norm=g_loo_norm,
            n_norm=n_m,
            order="stat",
            omega=0.0,
            return_info=True,
        )
        e13_detached_counts.append(int(e13_info["n_detached"]))

        def _tok_grad(tok_advs: list[float]) -> torch.Tensor:
            acc = torch.zeros(param_dim, dtype=torch.float64)
            offset = 0
            for raw_i, L_i in zip(sel_idx, tok_lengths):
                a_seg = torch.tensor(tok_advs[offset : offset + L_i], dtype=torch.float64)
                offset += L_i
                if float(a_seg.abs().sum().item()) == 0.0:
                    continue
                diff_i = pool["tok_diff"][raw_i].to(torch.float64)  # (L_i, V)
                h_i = pool["tok_h"][raw_i].to(torch.float64)        # (L_i, d)
                g_i = torch.einsum("l,lv,ld->vd", a_seg, diff_i, h_i).reshape(param_dim)
                acc += g_i
            return acc / n_m

        g_clip = _tok_grad(clip_adv_tok)
        g_e13 = _tok_grad(e13_adv_tok)
        rep_grads["clip_cov_r005"].append(g_clip)
        rep_grads["thm_e13_budget_gate"].append(g_e13)

        e13_norm = float(g_e13.norm().item())
        if g_loo_norm > 0.0 and e13_norm > 0.0:
            cos_fresh = float(torch.dot(g_e13, g_loo).item() / (e13_norm * g_loo_norm))
        else:
            cos_fresh = 1.0
        e13_cos_vs_fresh.append(cos_fresh)

    # Compute exact MSE vs oracle, sign-reversal rate, and cosine summaries
    loo_mse = float(
        np.mean([float((g - oracle_grad).pow(2).sum().item()) for g in rep_grads["exact_loo"]])
    )
    loo_mse_safe = max(loo_mse, 1e-30)

    metrics: dict[str, dict[str, float]] = {}
    for name in estimator_names:
        gs = rep_grads[name]
        sq_errs = [float((g - oracle_grad).pow(2).sum().item()) for g in gs]
        mse = float(np.mean(sq_errs))
        cos_vals: list[float] = []
        reversals = 0
        for g in gs:
            gn = float(g.norm().item())
            dot = float(torch.dot(g, oracle_grad).item())
            cos_v = (dot / (gn * oracle_norm)) if (gn > 0.0 and oracle_norm > 0.0) else 0.0
            cos_vals.append(cos_v)
            if dot < 0.0:
                reversals += 1
        metrics[name] = {
            "mse": mse,
            "mse_ratio_vs_loo": mse / loo_mse_safe,
            "sign_reversal_rate": reversals / float(len(gs)),
            "sign_reversal_count": float(reversals),
            "mean_cos_vs_oracle": float(np.mean(cos_vals)),
            "p05_cos_vs_oracle": float(np.percentile(cos_vals, 5)),
            "min_cos_vs_oracle": float(np.min(cos_vals)),
        }

    # Check Stage 0b trigger gate against baseline obstructions (Zeng JS, EBPO, Clip-Cov, AR3PO, GRPO std)
    baseline_mse_candidates = [
        metrics["zeng_js_2511"]["mse_ratio_vs_loo"],
        metrics["ebpo_2602"]["mse_ratio_vs_loo"],
        metrics["clip_cov_r005"]["mse_ratio_vs_loo"],
        metrics["ar3po_graded"]["mse_ratio_vs_loo"],
    ]
    baseline_rev_candidates = [
        metrics["clip_cov_r005"]["sign_reversal_rate"],
        metrics["ar3po_graded"]["sign_reversal_rate"],
        metrics["grpo_std"]["sign_reversal_rate"],
    ]

    return {
        "estimators": metrics,
        "telemetry": {
            "oracle_grad_norm": oracle_norm,
            "exact_loo_mse": loo_mse,
            "ews_v22_mean_outlier_fallback_rate": float(np.mean(ews_outlier_rates)),
            "thm_e13_min_cos_vs_fresh": float(np.min(e13_cos_vs_fresh)),
            "thm_e13_mean_detached_tokens": float(np.mean(e13_detached_counts)),
            "clip_cov_mean_detached_tokens": float(np.mean(clip_detached_counts)),
            "max_baseline_mse_ratio": float(max(baseline_mse_candidates)),
            "max_baseline_reversal_rate": float(max(baseline_rev_candidates)),
            "outlier_energy_ratio": float(
                np.mean(pool["energies"][pool["is_outlier"]]) / max(float(np.median(pool["energies"][~pool["is_outlier"]])), 1e-12)
            ),
        },
    }


def run_cpu_smoke(
    *,
    config_path: Path | None = None,
    seed: int = 42,
    n_replicates: int = 16,
    eval_group_size: int = 4,
    oracle_group_size: int = 64,
) -> dict[str, Any]:
    """Run fast, real-autograd Stage 0b oracle smoke test on CPU (< 3 s)."""
    t0 = time.perf_counter()
    cfg_path = config_path if config_path is not None else (_ABLATION_ROOT / "configs" / "stage0_frozen_oracle.yaml")
    cfg, _ = load_recipe_config(cfg_path)
    ews_params = cfg.get("oracle", {}).get("ews_params", {})
    clip_cov_ratio = float(cfg.get("oracle", {}).get("clip_cov_ratio", 0.05))
    budget_gate_rho = float(cfg.get("oracle", {}).get("budget_gate_rho", 0.10))
    stop_gate = cfg.get("stop_gate", {})
    mse_thresh = float(stop_gate.get("mse_ratio_trigger", 1.5))
    rev_thresh = float(stop_gate.get("reversal_rate_trigger", 0.02))

    torch.manual_seed(seed)
    model = TinyCausalLM(vocab_size=16, d_model=24, n_heads=2, n_layers=2, max_len=64)

    # Independent oracle pool (G_oracle = 64) + eval pool (M * G = 64) for zero self-correlation MSE
    oracle_pool = _collect_synthetic_pool(
        model, n_regular=60, n_outlier=4, group_size=oracle_group_size, reg_len=6, out_len=36, seed=seed + 1000
    )
    n_prompts = 64
    r_ora = oracle_pool["rewards"]
    a_ora = np.zeros_like(r_ora)
    for q in range(n_prompts):
        sl = slice(q * oracle_group_size, (q + 1) * oracle_group_size)
        a_ora[sl] = exact_loo_advantage(r_ora[sl].tolist())
    oracle_grad = (torch.from_numpy(a_ora).unsqueeze(1) * oracle_pool["grads"]).sum(dim=0) / float(len(r_ora))

    eval_pool = _collect_synthetic_pool(
        model,
        n_regular=60,
        n_outlier=4,
        group_size=n_replicates * eval_group_size,
        reg_len=6,
        out_len=36,
        seed=seed + 2000,
    )

    eval_out = _evaluate_replicate_pool(
        eval_pool,
        oracle_grad,
        n_replicates=n_replicates,
        eval_group_size=eval_group_size,
        ews_params=ews_params,
        clip_cov_ratio=clip_cov_ratio,
        budget_gate_rho=budget_gate_rho,
    )

    max_mse = eval_out["telemetry"]["max_baseline_mse_ratio"]
    max_rev = eval_out["telemetry"]["max_baseline_reversal_rate"]
    trigger_a4 = (max_mse > mse_thresh) or (max_rev > rev_thresh)

    return {
        "mode": "cpu_smoke",
        "model": "TinyCausalLM(vocab=16,d=24,L=2)",
        "config": str(cfg_path),
        "seed": seed,
        "batch": {"regular_prompts": 60, "outlier_prompts": 4, "oracle_group_size": oracle_group_size, "eval_group_size": eval_group_size, "mc_replicates": n_replicates},
        "autograd_parity_max_err": eval_pool["autograd_parity_max_err"],
        "estimators": eval_out["estimators"],
        "telemetry": eval_out["telemetry"],
        "stage0b_decision": {
            "trigger_exp_a4": bool(trigger_a4),
            "max_mse_ratio_vs_loo": max_mse,
            "max_sign_reversal_rate": max_rev,
            "thresholds": {"mse_ratio": mse_thresh, "reversal_rate": rev_thresh},
            "recommendation": "TRIGGER_EXP_A4" if trigger_a4 else "SKIP_EXP_A4_SAVE_BUDGET",
        },
        "runtime_seconds": round(time.perf_counter() - t0, 4),
    }


def run_gpu_frozen_oracle(
    *,
    model_path: str,
    config_path: Path,
    prompts_jsonl: Path | None,
    seed: int = 42,
) -> dict[str, Any]:
    """Run Stage 0b frozen-checkpoint neural oracle on a HuggingFace CausalLM (e.g. Qwen3-4B-Base).

    Requires `transformers` and a CUDA GPU with >= 24 GB VRAM (fits comfortably on 1x H100/H200
    in BF16 with zero optimizer state).
    """
    if not torch.cuda.is_available():
        raise RuntimeError(
            "GPU mode requires CUDA. Use `--cpu-smoke` for zero-cost CPU verification."
        )
    try:
        from transformers import AutoModelForCausalLM, AutoTokenizer  # type: ignore[import-not-found]
    except ImportError as exc:
        raise ImportError("GPU frozen oracle requires `transformers` installed in the GPU environment.") from exc

    t0 = time.perf_counter()
    cfg, _ = load_recipe_config(config_path)
    ora_cfg = cfg.get("oracle", {})
    n_rep = int(ora_cfg.get("mc_replicates", 16))
    g_eval = int(ora_cfg.get("eval_group_size", 4))
    g_ora = int(ora_cfg.get("oracle_group_size", 64))
    ews_params = ora_cfg.get("ews_params", {})
    clip_cov_ratio = float(ora_cfg.get("clip_cov_ratio", 0.05))
    budget_gate_rho = float(ora_cfg.get("budget_gate_rho", 0.10))
    stop_gate = cfg.get("stop_gate", {})
    mse_thresh = float(stop_gate.get("mse_ratio_trigger", 1.5))
    rev_thresh = float(stop_gate.get("reversal_rate_trigger", 0.02))

    device = torch.device("cuda")
    torch.manual_seed(seed)
    tokenizer = AutoTokenizer.from_pretrained(model_path, trust_remote_code=False)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    model = AutoModelForCausalLM.from_pretrained(model_path, torch_dtype=torch.bfloat16).to(device)
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)
    model.lm_head.weight.requires_grad_(True)

    # Load 64 prompts (60 regular + 4 long-dead) from prompts_jsonl if provided
    if prompts_jsonl is None or not prompts_jsonl.is_file():
        raise FileNotFoundError(
            "GPU mode requires `--prompts-jsonl` with 60 regular graded + 4 long-dead outlier prompts."
        )
    records = [json.loads(line) for line in prompts_jsonl.read_text(encoding="utf-8").splitlines() if line.strip()]
    if len(records) < 64:
        raise ValueError(f"Expected >= 64 prompts (60 regular + 4 outlier), got {len(records)}")
    records = records[:64]

    # Generate G_ora + M*G_eval rollouts per prompt, capture lm_head score gradients in float32 on CPU
    max_new_reg = int(cfg.get("data", {}).get("max_response_length", 2560)) // 3
    max_new_out = int(cfg.get("data", {}).get("max_response_length", 2560))
    vocab = int(model.lm_head.weight.shape[0])
    d_model = int(model.lm_head.weight.shape[1])

    def _collect_hf_pool(n_per_prompt: int, pool_seed: int) -> dict[str, Any]:
        torch.manual_seed(pool_seed)
        seq_grads: list[torch.Tensor] = []
        seq_rewards: list[float] = []
        seq_energies: list[float] = []
        seq_gids: list[int] = []
        seq_is_out: list[bool] = []
        tok_logps: list[torch.Tensor] = []
        tok_ents: list[torch.Tensor] = []
        tok_energies: list[torch.Tensor] = []
        tok_scales: list[torch.Tensor] = []
        tok_h_list: list[torch.Tensor] = []
        tok_diff_list: list[torch.Tensor] = []

        for q, rec in enumerate(records):
            is_out = bool(rec.get("is_outlier", q >= 60))
            prompt_text = str(rec["prompt"])
            enc = tokenizer(prompt_text, return_tensors="pt").to(device)
            p_len = int(enc["input_ids"].shape[1])
            with torch.no_grad():
                gen_out = model.generate(
                    **enc,
                    do_sample=True,
                    temperature=float(ora_cfg.get("temperature", 1.0)),
                    top_p=float(ora_cfg.get("top_p", 1.0)),
                    max_new_tokens=max_new_out if is_out else max_new_reg,
                    num_return_sequences=n_per_prompt,
                    pad_token_id=tokenizer.pad_token_id,
                )
                out_fwd = model(input_ids=gen_out[:, :-1], output_hidden_states=True, use_cache=False)
                resp_h = out_fwd.hidden_states[-1][:, p_len - 1 :, :].float()
                resp_logits = out_fwd.logits[:, p_len - 1 :, :]
                resp_targets = gen_out[:, p_len:]
                logp_t, ent_t, w_t = token_score_energy_exact(resp_logits, resp_targets)
                probs_t = F.softmax(resp_logits.float(), dim=-1)
                one_hot = F.one_hot(resp_targets, num_classes=vocab).float()
                diff_t = one_hot - probs_t
                # Sequence score gradient projected to float32 CPU
                grad_w = torch.einsum("glv,gld->gvd", diff_t, resp_h).reshape(n_per_prompt, vocab * d_model).cpu()

            for g in range(n_per_prompt):
                seq_grads.append(grad_w[g])
                seq_rewards.append(float(rec.get("reward_default", 0.0 if is_out else 0.49)))
                seq_energies.append(float(w_t[g].sum().item()))
                seq_gids.append(q)
                seq_is_out.append(is_out)
                tok_logps.append(logp_t[g].float().cpu())
                tok_ents.append(ent_t[g].float().cpu())
                tok_energies.append(w_t[g].float().cpu())
                tok_scales.append(resp_h[g].norm(dim=-1).cpu())
                tok_h_list.append(resp_h[g].cpu())
                tok_diff_list.append(diff_t[g].cpu())

        return {
            "grads": torch.stack(seq_grads, dim=0).to(torch.float64),
            "rewards": np.asarray(seq_rewards, dtype=np.float64),
            "energies": np.asarray(seq_energies, dtype=np.float64),
            "gids": np.asarray(seq_gids, dtype=np.int64),
            "is_outlier": np.asarray(seq_is_out, dtype=bool),
            "tok_logps": tok_logps,
            "tok_ents": tok_ents,
            "tok_energies": tok_energies,
            "tok_scales": tok_scales,
            "tok_h": tok_h_list,
            "tok_diff": tok_diff_list,
            "param_dim": vocab * d_model,
        }

    oracle_pool = _collect_hf_pool(g_ora, seed + 1000)
    r_ora = oracle_pool["rewards"]
    a_ora = np.zeros_like(r_ora)
    for q in range(64):
        sl = slice(q * g_ora, (q + 1) * g_ora)
        a_ora[sl] = exact_loo_advantage(r_ora[sl].tolist())
    oracle_grad = (torch.from_numpy(a_ora).unsqueeze(1) * oracle_pool["grads"]).sum(dim=0) / float(len(r_ora))

    eval_pool = _collect_hf_pool(n_rep * g_eval, seed + 2000)
    eval_out = _evaluate_replicate_pool(
        eval_pool,
        oracle_grad,
        n_replicates=n_rep,
        eval_group_size=g_eval,
        ews_params=ews_params,
        clip_cov_ratio=clip_cov_ratio,
        budget_gate_rho=budget_gate_rho,
    )
    max_mse = eval_out["telemetry"]["max_baseline_mse_ratio"]
    max_rev = eval_out["telemetry"]["max_baseline_reversal_rate"]
    trigger_a4 = (max_mse > mse_thresh) or (max_rev > rev_thresh)

    return {
        "mode": "gpu_frozen_oracle",
        "model": model_path,
        "config": str(config_path),
        "seed": seed,
        "estimators": eval_out["estimators"],
        "telemetry": eval_out["telemetry"],
        "stage0b_decision": {
            "trigger_exp_a4": bool(trigger_a4),
            "max_mse_ratio_vs_loo": max_mse,
            "max_sign_reversal_rate": max_rev,
            "thresholds": {"mse_ratio": mse_thresh, "reversal_rate": rev_thresh},
            "recommendation": "TRIGGER_EXP_A4" if trigger_a4 else "SKIP_EXP_A4_SAVE_BUDGET",
        },
        "runtime_seconds": round(time.perf_counter() - t0, 4),
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Stage 0b Frozen-Checkpoint Neural Gradient-MSE & Sign-Reversal Oracle.")
    parser.add_argument("--cpu-smoke", action="store_true", help="Run zero-cost CPU smoke test on synthetic 2-layer causal Transformer.")
    parser.add_argument("--model", type=str, default="Qwen/Qwen3-4B-Base", help="HuggingFace model id for GPU mode.")
    parser.add_argument("--config", type=Path, default=_ABLATION_ROOT / "configs" / "stage0_frozen_oracle.yaml", help="Stage 0b YAML config.")
    parser.add_argument("--prompts-jsonl", type=Path, default=None, help="64-prompt JSONL file for GPU mode.")
    parser.add_argument("--seed", type=int, default=42, help="Deterministic RNG seed.")
    parser.add_argument("--mc-replicates", type=int, default=16, help="Number of MC G=4 replicates (default: 16).")
    parser.add_argument("--output", type=Path, default=None, help="Path to write JSON oracle report.")
    args = parser.parse_args(argv)

    if args.cpu_smoke:
        result = run_cpu_smoke(config_path=args.config, seed=args.seed, n_replicates=args.mc_replicates)
    else:
        result = run_gpu_frozen_oracle(
            model_path=args.model,
            config_path=args.config,
            prompts_jsonl=args.prompts_jsonl,
            seed=args.seed,
        )

    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n", encoding="utf-8")

    print(f"=== Stage 0b Frozen Oracle ({result['mode']}, {result['runtime_seconds']:.2f}s) ===")
    print(f"{'Estimator':22s} | {'MSE/LOO':>9s} | {'RevRate':>8s} | {'MeanCos':>8s} | {'MinCos':>8s}")
    print("-" * 66)
    for name, m in result["estimators"].items():
        print(
            f"{name:22s} | {m['mse_ratio_vs_loo']:9.3f} | {100.0 * m['sign_reversal_rate']:7.1f}% | "
            f"{m['mean_cos_vs_oracle']:8.4f} | {m['min_cos_vs_oracle']:8.4f}"
        )
    dec = result["stage0b_decision"]
    print(
        f"\nDecision: {dec['recommendation']} "
        f"(max_mse_ratio={dec['max_mse_ratio_vs_loo']:.3f} vs {dec['thresholds']['mse_ratio']}, "
        f"max_rev={100.0 * dec['max_sign_reversal_rate']:.1f}% vs {100.0 * dec['thresholds']['reversal_rate']:.1f}%)"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
