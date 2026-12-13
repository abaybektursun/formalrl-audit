#!/usr/bin/env python3
"""U-Stein RL v2: Cross-Shard Damped P^{-2} James-Stein Advantage Blending.

Shared, zero-dependency PyTorch module used by both:
  - `run_f2_ustein_v2_deeprl.py` (Deep RL PPO suite)
  - `run_f2_ustein_v2_llm.py`    (Open-weight Qwen2.5 Actor-Critic PPO suite)

Exact verified algorithm:
  1. Damped P^{-2} AdamW Metric (0.0 MiB persistent extra VRAM):
     Reuses `optimizer.state[p]['exp_avg_sq']`, bias-corrected
       v_hat_i = v_i / (1 - beta2^t),  s_i = sqrt(v_hat_i),
       eps_damp = max(eps_adam, 1e-2 * rms(s)),
       m_i = 1 / (s_i + eps_damp)^2   (m_i = 1.0 when t=1 / no AdamW state).
     Supports `metric_mode in {"damp_p2", "damp_p1", "euclidean"}`.
  2. Exact Streaming Welford FP32 Buffers + FP64 Scalar Accumulators (3P FP32, O(1) in K):
     For shard k = 1..K: shared forward pass, backward 1 on L_ref (retain_graph=True) -> tmp_ref,
     backward 2 on L_delta = L_est - L_ref (direct delta_k backward avoids cancellation!) -> .grad.
     In-place FP32 Welford mean + FP64 weighted inner products (M_rr, M_dd, M_rd) yield exact
     unbiased U-statistics (V_ref, V_delta, C, B2, U12) matching O(K^2 P) pairwise sums to <1e-10
     in FP64 (and <1e-6 under FP32 buffers).
  3. 2-Strata Horizon-Stratified Blending (`early [0, 0.15T)` + `late [0.15T, T)`):
     Separate 6-float EMA state per stratum (`alpha_ema=0.35, N_eff=10, z_B=1.5, z_U=1.5`),
     post-EMA-clamped Ratio-of-EMAs (`max(bar_B2, 0)` AFTER EMA, never before), online
     temporal variance (`SE_B, SE_U`), significance-gated `B2_sig = max(bar_B2 - z_B * SE_B, 0)`,
     and `zGate` (`z = bar_U12 / (SE_U + 1e-12)`: snap 0 if `t <= 2 and z < -0.5`, else linear
     ramp `1 -> 0` over `z in [-1.5, -2.5]`).
  4. Anti-Confound Invariant:
     Always operate on UNNORMALIZED (or identically jointly scaled) A_MC and A_GAE; blend
     linearly in advantage space `A_stein = (1 - w_s) * A_MC + w_s * A_GAE`, normalize
     `A_stein` ONCE after blending, and run U-Stein on PPO epoch 0 ONLY (ratio == 1).
"""

from __future__ import annotations

from dataclasses import dataclass
import math
import time
from typing import Any, Callable, Sequence

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


VALID_METRIC_MODES = ("damp_p2", "damp_p1", "euclidean")


# =============================================================================
# 1. Damped P^{-2} AdamW Metric (0.0 MiB Persistent Extra VRAM)
# =============================================================================


def _resolve_param_adam_hparams(
    optimizer: torch.optim.Optimizer | None,
) -> tuple[dict[int, tuple[float, float]], float]:
    """Map `id(param) -> (beta2, eps)` from an Adam/AdamW optimizer."""
    mapping: dict[int, tuple[float, float]] = {}
    default_eps = 1e-8
    if optimizer is None:
        return mapping, default_eps
    for grp in optimizer.param_groups:
        betas = grp.get("betas", (0.9, 0.999))
        beta2 = float(betas[1]) if isinstance(betas, (tuple, list)) and len(betas) >= 2 else 0.999
        eps = float(grp.get("eps", 1e-8))
        default_eps = eps
        for p in grp.get("params", ()):
            mapping[id(p)] = (beta2, eps)
    return mapping, default_eps


def compute_adamw_metric_stats(
    params: Sequence[nn.Parameter],
    optimizer: torch.optim.Optimizer | None,
    metric_mode: str = "damp_p2",
    damp_rel: float = 1e-2,
) -> dict[str, Any]:
    """Compute `(rms_s, eps_damp, has_state)` using 0.0 MiB extra persistent VRAM.

    At t=1 (before first AdamW step, or if `exp_avg_sq` is absent/zero), `has_state=False`
    so `m_i = 1.0` cleanly.
    """
    if metric_mode not in VALID_METRIC_MODES:
        raise ValueError(f"Unknown metric_mode='{metric_mode}'; expected one of {VALID_METRIC_MODES}")

    hp_map, default_eps = _resolve_param_adam_hparams(optimizer)
    if metric_mode == "euclidean" or optimizer is None:
        return {
            "metric_mode": metric_mode,
            "has_state": False,
            "rms_s": 0.0,
            "eps_damp": default_eps,
            "hp_map": hp_map,
            "default_eps": default_eps,
        }

    v_hat_sum = 0.0
    total_numel = 0
    any_state = False

    with torch.no_grad():
        for p in params:
            total_numel += int(p.numel())
            st = optimizer.state.get(p, None)
            if not st or "exp_avg_sq" not in st:
                continue
            step_raw = st.get("step", 0)
            step_val = float(step_raw.item() if torch.is_tensor(step_raw) else step_raw)
            if step_val < 1.0:
                continue
            beta2, _ = hp_map.get(id(p), (0.999, default_eps))
            bc2 = max(1.0 - (beta2 ** step_val), 1e-12)
            v = st["exp_avg_sq"]
            v_sum = float(v.detach().to(dtype=torch.float64).clamp_min(0.0).sum().item())
            v_hat_sum += v_sum / bc2
            any_state = True

    if not any_state or total_numel <= 0 or v_hat_sum <= 0.0:
        return {
            "metric_mode": metric_mode,
            "has_state": False,
            "rms_s": 0.0,
            "eps_damp": default_eps,
            "hp_map": hp_map,
            "default_eps": default_eps,
        }

    rms_s = math.sqrt(v_hat_sum / float(total_numel))
    eps_damp = max(default_eps, damp_rel * rms_s)
    return {
        "metric_mode": metric_mode,
        "has_state": True,
        "rms_s": rms_s,
        "eps_damp": eps_damp,
        "hp_map": hp_map,
        "default_eps": default_eps,
    }


def compute_param_metric_fp64(
    p: nn.Parameter,
    optimizer: torch.optim.Optimizer | None,
    metric_stats: dict[str, Any],
) -> torch.Tensor | None:
    """Compute transient FP64 diagonal metric vector `m_i` for a single parameter tensor.

    Returns `None` when the metric is exact Euclidean (`m_i == 1.0`) so callers avoid allocation.
    """
    mode = metric_stats["metric_mode"]
    if mode == "euclidean" or not metric_stats["has_state"] or optimizer is None:
        return None

    eps_damp = float(metric_stats["eps_damp"])
    hp_map = metric_stats["hp_map"]
    default_eps = float(metric_stats["default_eps"])

    st = optimizer.state.get(p, None)
    if st and "exp_avg_sq" in st:
        step_raw = st.get("step", 0)
        step_val = float(step_raw.item() if torch.is_tensor(step_raw) else step_raw)
        if step_val >= 1.0:
            beta2, _ = hp_map.get(id(p), (0.999, default_eps))
            bc2 = max(1.0 - (beta2 ** step_val), 1e-12)
            v = st["exp_avg_sq"].detach().to(dtype=torch.float64)
            s = torch.sqrt((v / bc2).clamp_min(0.0))
        else:
            s = torch.zeros(p.shape, device=p.device, dtype=torch.float64)
    else:
        s = torch.zeros(p.shape, device=p.device, dtype=torch.float64)

    denom = s + eps_damp
    ref = float(metric_stats["rms_s"]) + eps_damp
    if mode == "damp_p2":
        # Scale-stabilized exact P^{-2} metric: identical relative weights 1/(s_i + eps_damp)^2,
        # multiplied by the global scalar (rms(s) + eps_damp)^2 so metric scale stays O(1) across steps!
        return (ref * ref) / (denom * denom)
    if mode == "damp_p1":
        return ref / denom
    raise ValueError(f"Unknown metric_mode='{mode}'")


# =============================================================================
# 2. Exact Streaming Welford Engine (3P FP32 Buffers + FP64 Scalars, O(1) in K)
# =============================================================================


class StreamingWelfordUStein:
    """Streaming cross-shard U-statistic engine using strictly 3P FP32 buffers.

    Buffers (allocated lazily and reused across steps & strata):
      1. `mean_r`  (1P FP32): running Welford mean of reference gradients r_k
      2. `mean_d`  (1P FP32): running Welford mean of direct delta gradients delta_k = e_k - r_k
      3. `tmp_ref` (1P FP32): temporary holder for r_k while `.grad` holds delta_k

    All quadratic forms (`M_rr, M_dd, M_rd, S_rr, S_dd, S_rd`) are accumulated in FP64.
    """

    def __init__(self, params: Sequence[nn.Parameter]) -> None:
        self._params = list(params)
        self.mean_r: list[torch.Tensor] = [
            torch.zeros(p.shape, device=p.device, dtype=torch.float32) for p in self._params
        ]
        self.mean_d: list[torch.Tensor] = [
            torch.zeros(p.shape, device=p.device, dtype=torch.float32) for p in self._params
        ]
        self.tmp_ref: list[torch.Tensor] = [
            torch.zeros(p.shape, device=p.device, dtype=torch.float32) for p in self._params
        ]
        self.k: int = 0
        self.M_rr: float = 0.0
        self.M_dd: float = 0.0
        self.M_rd: float = 0.0
        self._cos_euc_sum: float = 0.0
        self._cos_metric_sum: float = 0.0

    @property
    def num_fp32_buffer_sets(self) -> int:
        return 3

    @property
    def total_buffer_numel(self) -> int:
        return 3 * sum(int(p.numel()) for p in self._params)

    def reset(self) -> None:
        with torch.no_grad():
            for mr, md, tr in zip(self.mean_r, self.mean_d, self.tmp_ref):
                mr.zero_()
                md.zero_()
                tr.zero_()
        self.k = 0
        self.M_rr = 0.0
        self.M_dd = 0.0
        self.M_rd = 0.0
        self._cos_euc_sum = 0.0
        self._cos_metric_sum = 0.0

    def capture_ref_grads_and_zero(self) -> None:
        """Copy current `.grad` (from L_ref backward) into `tmp_ref` (FP32) and clear `.grad`."""
        with torch.no_grad():
            for p, tr in zip(self._params, self.tmp_ref):
                if p.grad is not None:
                    tr.copy_(p.grad.detach().float())
                    p.grad = None
                else:
                    tr.zero_()

    def accumulate_shard_from_delta_grads(
        self,
        optimizer: torch.optim.Optimizer | None,
        metric_stats: dict[str, Any],
    ) -> None:
        """Ingest current `.grad` (from direct L_delta = L_est - L_ref backward) into Welford state."""
        self.k += 1
        k_f = float(self.k)
        c_k = (k_f - 1.0) / k_f
        inv_k = 1.0 / k_f

        # Same-batch cosine accumulators for this shard (diagnostic: cos(r_k, r_k + d_k))
        s_rr_euc = 0.0
        s_ee_euc = 0.0
        s_re_euc = 0.0
        s_rr_m = 0.0
        s_ee_m = 0.0
        s_re_m = 0.0

        with torch.no_grad():
            for p, mr, md, tr in zip(self._params, self.mean_r, self.mean_d, self.tmp_ref):
                m_p = compute_param_metric_fp64(p, optimizer, metric_stats)
                r64 = tr.to(torch.float64)
                if p.grad is not None:
                    d32 = p.grad.detach().float()
                    p.grad = None
                else:
                    d32 = torch.zeros_like(tr)
                d64 = d32.to(torch.float64)
                e64 = r64 + d64

                # Same-batch cosine components (Euclidean + metric)
                s_rr_euc += float((r64 * r64).sum().item())
                s_ee_euc += float((e64 * e64).sum().item())
                s_re_euc += float((r64 * e64).sum().item())
                if m_p is None:
                    s_rr_m = s_rr_euc
                    s_ee_m = s_ee_euc
                    s_re_m = s_re_euc
                else:
                    s_rr_m += float((m_p * r64 * r64).sum().item())
                    s_ee_m += float((m_p * e64 * e64).sum().item())
                    s_re_m += float((m_p * r64 * e64).sum().item())

                # Exact Welford in-place update on FP32 mean buffers + FP64 centered sums
                tr.sub_(mr)          # dr_old = r_k - mean_r_{k-1}
                d32 = d32 - md       # dd_old = d_k - mean_d_{k-1}
                mr.add_(tr, alpha=inv_k)
                md.add_(d32, alpha=inv_k)

                if self.k > 1:
                    dr64 = tr.to(torch.float64)
                    dd64 = d32.to(torch.float64)
                    if m_p is None:
                        self.M_rr += c_k * float((dr64 * dr64).sum().item())
                        self.M_dd += c_k * float((dd64 * dd64).sum().item())
                        self.M_rd += c_k * float((dr64 * dd64).sum().item())
                    else:
                        self.M_rr += c_k * float((m_p * dr64 * dr64).sum().item())
                        self.M_dd += c_k * float((m_p * dd64 * dd64).sum().item())
                        self.M_rd += c_k * float((m_p * dr64 * dd64).sum().item())

        denom_euc = math.sqrt(max(s_rr_euc * s_ee_euc, 0.0)) + 1e-30
        denom_m = math.sqrt(max(s_rr_m * s_ee_m, 0.0)) + 1e-30
        self._cos_euc_sum += s_re_euc / denom_euc
        self._cos_metric_sum += s_re_m / denom_m

    def accumulate_shard_vectors(
        self,
        r_vecs: Sequence[torch.Tensor],
        d_vecs: Sequence[torch.Tensor],
        optimizer: torch.optim.Optimizer | None,
        metric_stats: dict[str, Any],
    ) -> None:
        """Direct vector ingestion path (for unit tests and exact analytic checks)."""
        with torch.no_grad():
            for tr, rv in zip(self.tmp_ref, r_vecs):
                tr.copy_(rv.detach().float())
            for p, dv in zip(self._params, d_vecs):
                p.grad = dv.detach().float().clone()
        self.accumulate_shard_from_delta_grads(optimizer, metric_stats)

    def finalize(
        self,
        optimizer: torch.optim.Optimizer | None,
        metric_stats: dict[str, Any],
    ) -> dict[str, float]:
        """Compute exact unbiased cross-shard U-statistics from streaming Welford state."""
        K = self.k
        if K < 2:
            raise RuntimeError(f"StreamingWelfordUStein requires K >= 2 shards, got K={K}")

        S_rr = 0.0
        S_dd = 0.0
        S_rd = 0.0
        with torch.no_grad():
            for p, mr, md in zip(self._params, self.mean_r, self.mean_d):
                m_p = compute_param_metric_fp64(p, optimizer, metric_stats)
                mr64 = mr.to(torch.float64)
                md64 = md.to(torch.float64)
                if m_p is None:
                    S_rr += float((mr64 * mr64).sum().item())
                    S_dd += float((md64 * md64).sum().item())
                    S_rd += float((mr64 * md64).sum().item())
                else:
                    S_rr += float((m_p * mr64 * mr64).sum().item())
                    S_dd += float((m_p * md64 * md64).sum().item())
                    S_rd += float((m_p * mr64 * md64).sum().item())

        km1 = float(K - 1)
        kf = float(K)
        V_ref = self.M_rr / km1
        V_delta = self.M_dd / km1
        C = self.M_rd / km1

        # Exact algebraic U-statistic identities:
        #   B2  = (1/(K(K-1))) sum_{j!=k} <d_j, d_k>_M         == S_dd - V_delta / K
        #   U12 = (1/(K(K-1))) sum_{j!=k} <r_j, r_k + d_k>_M   == (S_rr + S_rd) - (V_ref + C) / K
        B2 = S_dd - (V_delta / kf)
        U_rr = S_rr - (V_ref / kf)
        U_rd = S_rd - (C / kf)
        U12 = U_rr + U_rd
        V_est = V_ref + 2.0 * C + V_delta

        return {
            "K": kf,
            "V_ref": V_ref,
            "V_delta": V_delta,
            "V_est": V_est,
            "C": C,
            "B2": B2,
            "U12": U12,
            "U_rr": U_rr,
            "U_rd": U_rd,
            "S_rr": S_rr,
            "S_dd": S_dd,
            "S_rd": S_rd,
            "same_batch_cos_euc": self._cos_euc_sum / kf,
            "same_batch_cos_metric": self._cos_metric_sum / kf,
        }


# =============================================================================
# 3. 6-Float Per-Stratum EMA State, Significance Gate & zGate
# =============================================================================


@dataclass
class StratumEMAState:
    """6-float EMA state per horizon stratum + step/metric counters.

    The 6 persistent EMA floats are:
      1. `bar_Vd`   : EMA of per-shard delta variance V_delta
      2. `bar_C`    : EMA of per-shard covariance C = Cov(r, delta)
      3. `bar_B2`   : EMA of UNCLAMPED squared bias U-stat B2 (clamped ONLY after EMA!)
      4. `bar_U12`  : EMA of cross-shard alignment U-stat U12 = <mu_ref, mu_est>_M
      5. `var_B2`   : Online temporal variance of B2
      6. `var_U12`  : Online temporal variance of U12
    """

    bar_Vd: float = 0.0
    bar_C: float = 0.0
    bar_B2: float = 0.0
    bar_U12: float = 0.0
    var_B2: float = 0.0
    var_U12: float = 0.0

    # Bookkeeping (not part of the 6 EMA floats)
    total_step: int = 0
    metric_step: int = 0
    last_metric_active: bool = False

    def update_and_weight(
        self,
        stats: dict[str, float],
        *,
        metric_active: bool,
        alpha_ema: float = 0.35,
        n_eff: int = 10,
        z_B: float = 1.5,
        z_U: float = 1.5,
    ) -> dict[str, float]:
        """Update 6-float EMA and compute exact U-Stein RL v2 weight `w_s in [0, 1]`."""
        self.total_step += 1

        # Re-anchor EMA once if metric transitions from Euclidean (t=1) to preconditioned (t>=2)
        # so incomparable metric units never contaminate the temporal EMA or variance!
        if self.metric_step == 0 or (metric_active != self.last_metric_active):
            self.metric_step = 1
            self.last_metric_active = metric_active
            self.bar_Vd = float(stats["V_delta"])
            self.bar_C = float(stats["C"])
            self.bar_B2 = float(stats["B2"])
            self.bar_U12 = float(stats["U12"])
            self.var_B2 = 0.0
            self.var_U12 = 0.0
        else:
            self.metric_step += 1
            t_m = self.metric_step
            a_t = max(alpha_ema, 1.0 / float(t_m))

            d_B2 = float(stats["B2"]) - self.bar_B2
            d_U12 = float(stats["U12"]) - self.bar_U12

            # Online Finch-Welford exponential moving variance at matching smoothing rate `a_t`:
            # tracks non-stationary training scales smoothly without slow-decay SE blowups!
            self.var_B2 = (1.0 - a_t) * (self.var_B2 + a_t * (d_B2 * d_B2))
            self.var_U12 = (1.0 - a_t) * (self.var_U12 + a_t * (d_U12 * d_U12))

            # Update EMA means (CRITICAL: bar_B2 is updated UNCLAMPED; clamped ONLY post-EMA!)
            self.bar_Vd = (1.0 - a_t) * self.bar_Vd + a_t * float(stats["V_delta"])
            self.bar_C = (1.0 - a_t) * self.bar_C + a_t * float(stats["C"])
            self.bar_B2 = (1.0 - a_t) * self.bar_B2 + a_t * float(stats["B2"])
            self.bar_U12 = (1.0 - a_t) * self.bar_U12 + a_t * float(stats["U12"])

        # Standard errors over effective window `min(t_m, N_eff)`
        if self.metric_step >= 2:
            eff_n = float(min(self.metric_step, max(n_eff, 1)))
            se_B = math.sqrt(max(self.var_B2, 0.0) / eff_n)
            se_U = math.sqrt(max(self.var_U12, 0.0) / eff_n)
        else:
            se_B = 0.0
            se_U = 0.0

        # Post-EMA-clamped & significance-gated bias squared
        B2_post_ema = max(self.bar_B2, 0.0)
        B2_sig = max(self.bar_B2 - z_B * se_B, 0.0)

        # Exact K-invariant full-batch James-Stein weight:
        #   w_JS = clip( (-bar_C / K) / (bar_Vd / K + B2_sig), 0, 1 )
        #        = clip( max(-bar_C, 0) / (max(bar_Vd, 1e-30) + K * B2_sig), 0, 1 )
        K_f = float(stats["K"])
        num = max(-self.bar_C, 0.0)
        den = max(self.bar_Vd, 1e-30) + K_f * B2_sig
        w_js = float(max(0.0, min(1.0, num / den)))

        # Alignment z-score & zGate:
        #   z = bar_U12 / (SE_U + 1e-12)
        #   - Snap to 0 if `t <= 2 and z < -0.5`
        #   - Else linear ramp `1 -> 0` over `z in [-z_U, -(z_U + 1.0)]` = `[-1.5, -2.5]`
        z_u_val = self.bar_U12 / (se_U + 1e-12)
        z_b_val = self.bar_B2 / (se_B + 1e-12)
        z_lo = -abs(z_U)          # -1.5
        z_hi = -(abs(z_U) + 1.0)  # -2.5

        if self.total_step <= 2 and z_u_val < -0.5:
            z_gate = 0.0
        elif z_u_val >= z_lo:
            z_gate = 1.0
        elif z_u_val <= z_hi:
            z_gate = 0.0
        else:
            z_gate = (z_u_val - z_hi) / (z_lo - z_hi)

        w_final = float(max(0.0, min(1.0, w_js * z_gate)))

        return {
            "w": w_final,
            "w_js": w_js,
            "z_gate": z_gate,
            "U12_z": float(max(-1e4, min(1e4, z_u_val))),
            "B2_z": float(max(-1e4, min(1e4, z_b_val))),
            "bar_U12": self.bar_U12,
            "bar_B2": self.bar_B2,
            "B2_post_ema": B2_post_ema,
            "B2_sig": B2_sig,
            "bar_Vd": self.bar_Vd,
            "bar_C": self.bar_C,
            "SE_B": se_B,
            "SE_U": se_U,
            "raw_V_ref": float(stats["V_ref"]),
            "raw_V_delta": float(stats["V_delta"]),
            "raw_C": float(stats["C"]),
            "raw_B2": float(stats["B2"]),
            "raw_U12": float(stats["U12"]),
            "same_batch_cos_euc": float(stats["same_batch_cos_euc"]),
            "same_batch_cos_metric": float(stats["same_batch_cos_metric"]),
        }


# =============================================================================
# 4. Horizon Stratification, Controller & Anti-Confound Blending Helpers
# =============================================================================


def build_horizon_strata_masks(
    active_mask: torch.Tensor,
    *,
    early_frac: float = 0.15,
    time_dim: int = 0,
    lengths: Sequence[int] | None = None,
    prompt_lens: Sequence[int] | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Split active mask into disjoint `early [0, early_frac * L)` and `late [early_frac * L, L)`.

    Supports:
      - Deep RL `[T, B]` tensors (`time_dim=0`, fixed horizon `T`).
      - LLM right-repacked `[N, Seq-1]` tensors (`time_dim=1`, variable `lengths` & `prompt_lens`).
    """
    if time_dim == 0 and lengths is None:
        T = int(active_mask.shape[0])
        early_end = max(1, int(math.ceil(early_frac * T)))
        early_mask = torch.zeros_like(active_mask)
        early_mask[:early_end] = active_mask[:early_end]
        late_mask = active_mask - early_mask
        return early_mask, late_mask

    # Variable-length [N, S] layout (LLM trajectories)
    assert lengths is not None and prompt_lens is not None
    early_mask = torch.zeros_like(active_mask)
    n_seq, seq_m1 = active_mask.shape
    for i in range(n_seq):
        p_l = int(prompt_lens[i])
        r_l = int(lengths[i])
        start = max(0, p_l - 1)
        end = min(seq_m1, start + r_l)
        if end <= start:
            continue
        early_len = max(1, int(math.ceil(early_frac * float(end - start))))
        e_end = min(end, start + early_len)
        early_mask[i, start:e_end] = active_mask[i, start:e_end]
    late_mask = (active_mask - early_mask).clamp_min(0.0)
    return early_mask, late_mask


def blend_advantages_unconfounded(
    adv_mc_raw: torch.Tensor,
    adv_gae_raw: torch.Tensor,
    active_mask: torch.Tensor,
    *,
    w_early: float,
    w_late: float,
    early_mask: torch.Tensor | None = None,
    late_mask: torch.Tensor | None = None,
    eps: float = 1e-6,
) -> tuple[torch.Tensor, torch.Tensor]:
    """CRITICAL ANTI-CONFOUND INVARIANT:
    Blend UNNORMALIZED `adv_mc_raw` and `adv_gae_raw` linearly in advantage space,
    and normalize `adv_stein` ONCE globally across active tokens AFTER blending!
    """
    if early_mask is None or late_mask is None:
        w_t = torch.full_like(adv_mc_raw, float(w_early))
    else:
        w_t = early_mask * float(w_early) + late_mask * float(w_late)
    adv_stein_raw = (1.0 - w_t) * adv_mc_raw + w_t * adv_gae_raw
    sel = active_mask > 0.5
    if sel.any():
        vals = adv_stein_raw[sel]
        mean = vals.mean()
        std = vals.std(unbiased=False)
        adv_stein_norm = ((adv_stein_raw - mean) / (std + eps)) * active_mask
    else:
        adv_stein_norm = adv_stein_raw * active_mask
    return adv_stein_raw, adv_stein_norm


class USteinV2Controller:
    """High-level U-Stein RL v2 controller managing 3P Welford buffers + per-stratum 6-float EMAs."""

    def __init__(
        self,
        params: Sequence[nn.Parameter],
        *,
        metric_mode: str = "damp_p2",
        n_strata: int = 2,
        early_frac: float = 0.15,
        K: int = 8,
        alpha_ema: float = 0.35,
        n_eff: int = 10,
        z_B: float = 1.5,
        z_U: float = 1.5,
    ) -> None:
        if metric_mode not in VALID_METRIC_MODES:
            raise ValueError(f"Unknown metric_mode='{metric_mode}'")
        if n_strata not in (1, 2):
            raise ValueError(f"n_strata must be 1 or 2, got {n_strata}")
        self.params = list(params)
        self.metric_mode = metric_mode
        self.n_strata = n_strata
        self.early_frac = early_frac
        self.K = K
        self.alpha_ema = alpha_ema
        self.n_eff = n_eff
        self.z_B = z_B
        self.z_U = z_U

        self.welford = StreamingWelfordUStein(self.params)
        if n_strata == 2:
            self.strata: dict[str, StratumEMAState] = {
                "early": StratumEMAState(),
                "late": StratumEMAState(),
            }
        else:
            self.strata = {"global": StratumEMAState()}

    def update_stratum(
        self,
        stratum_name: str,
        num_shards: int,
        shard_losses_fn: Callable[[int], tuple[torch.Tensor, torch.Tensor]],
        optimizer: torch.optim.Optimizer | None,
    ) -> dict[str, float]:
        """Run K-shard streaming Welford for one stratum and update its 6-float EMA.

        `shard_losses_fn(k)` performs ONE shared forward pass on shard `k` and returns
        `(L_ref, L_delta)` where `L_delta = -(logp * mask * (A_est - A_ref)).sum() / denom`
        (forming `A_delta = A_est - A_ref` in FP32 before multiplying `logp` so backward
        through BF16 activations has ZERO catastrophic cancellation!).
        """
        metric_stats = compute_adamw_metric_stats(
            self.params, optimizer, metric_mode=self.metric_mode
        )
        self.welford.reset()

        # Ensure clean grad state before shard loop
        for p in self.params:
            p.grad = None

        for k in range(num_shards):
            loss_ref, loss_delta = shard_losses_fn(k)
            # Backward 1: L_ref -> tmp_ref (retain graph for direct L_delta backward)
            loss_ref.backward(retain_graph=True)
            self.welford.capture_ref_grads_and_zero()
            # Backward 2: direct L_delta = L_est - L_ref -> .grad (avoids BF16/FP32 cancellation!)
            loss_delta.backward(retain_graph=False)
            self.welford.accumulate_shard_from_delta_grads(optimizer, metric_stats)

        raw_stats = self.welford.finalize(optimizer, metric_stats)
        out = self.strata[stratum_name].update_and_weight(
            raw_stats,
            metric_active=bool(metric_stats["has_state"]),
            alpha_ema=self.alpha_ema,
            n_eff=self.n_eff,
            z_B=self.z_B,
            z_U=self.z_U,
        )
        out["metric_active"] = 1.0 if metric_stats["has_state"] else 0.0
        out["rms_s"] = float(metric_stats["rms_s"])
        out["eps_damp"] = float(metric_stats["eps_damp"])
        return out

    def update_stratum_two_pass_microbatched(
        self,
        stratum_name: str,
        num_shards: int,
        backward_ref_fn: Callable[[int], None],
        backward_delta_fn: Callable[[int], None],
        optimizer: torch.optim.Optimizer | None,
    ) -> dict[str, float]:
        """Memory-bounded microbatched fallback (still strictly 3P FP32 buffers) when a shard
        exceeds single-forward activation memory (e.g., 3B+ LLM long sequences)."""
        metric_stats = compute_adamw_metric_stats(
            self.params, optimizer, metric_mode=self.metric_mode
        )
        self.welford.reset()
        for p in self.params:
            p.grad = None

        for k in range(num_shards):
            backward_ref_fn(k)
            self.welford.capture_ref_grads_and_zero()
            backward_delta_fn(k)
            self.welford.accumulate_shard_from_delta_grads(optimizer, metric_stats)

        raw_stats = self.welford.finalize(optimizer, metric_stats)
        out = self.strata[stratum_name].update_and_weight(
            raw_stats,
            metric_active=bool(metric_stats["has_state"]),
            alpha_ema=self.alpha_ema,
            n_eff=self.n_eff,
            z_B=self.z_B,
            z_U=self.z_U,
        )
        out["metric_active"] = 1.0 if metric_stats["has_state"] else 0.0
        out["rms_s"] = float(metric_stats["rms_s"])
        out["eps_damp"] = float(metric_stats["eps_damp"])
        return out


# =============================================================================
# 5. Built-In Verification Suite (`run_ustein_unit_tests`)
# =============================================================================


def _exact_pairwise_ustats_fp64(
    r_shards: np.ndarray,  # [K, P]
    d_shards: np.ndarray,  # [K, P]
    m_vec: np.ndarray,     # [P]
) -> dict[str, float]:
    """Reference O(K^2 P) exact FP64 pairwise cross-shard U-statistics for testing."""
    K, _P = r_shards.shape
    r_mean = r_shards.mean(axis=0)
    d_mean = d_shards.mean(axis=0)
    rc = r_shards - r_mean[None, :]
    dc = d_shards - d_mean[None, :]
    V_ref = float(np.sum((rc * rc) * m_vec[None, :]) / (K - 1))
    V_delta = float(np.sum((dc * dc) * m_vec[None, :]) / (K - 1))
    C = float(np.sum((rc * dc) * m_vec[None, :]) / (K - 1))

    e_shards = r_shards + d_shards
    b2_sum = 0.0
    u12_sum = 0.0
    for j in range(K):
        for k in range(K):
            if j == k:
                continue
            b2_sum += float(np.sum(m_vec * d_shards[j] * d_shards[k]))
            u12_sum += float(np.sum(m_vec * r_shards[j] * e_shards[k]))
    denom = float(K * (K - 1))
    return {
        "V_ref": V_ref,
        "V_delta": V_delta,
        "C": C,
        "B2": b2_sum / denom,
        "U12": u12_sum / denom,
    }


def run_ustein_unit_tests(seed: int = 42) -> dict[str, Any]:
    """Comprehensive verification of U-Stein RL v2 invariants:
      1. Exact Welford FP64 identities (< 1e-10 relative error in FP64; < 1e-6 in FP32 buffers)
         & strictly 3P FP32 buffer footprint.
      2. Zero BF16 cancellation via direct `L_delta = L_est - L_ref` backward.
      3. Zero separate-normalization fake bias (anti-confound invariant proof).
      4. `Damp(P^-2)` sign-flip detection where Euclidean fails under kappa = 1e4.
      5. `DelayedChain` step 1-2 instant snap to w=0 AND `HighVarDense` w_late >= 0.90 (zero ratchet).
    """
    t0 = time.perf_counter()
    rng = np.random.default_rng(seed)
    torch.manual_seed(seed)

    # --- Test 1: Exact Welford identities (<1e-10 FP64, <1e-6 FP32) & 3P buffer count ---
    K, P = 8, 257
    r_np = rng.normal(loc=0.15, scale=1.2, size=(K, P))
    d_np = rng.normal(loc=-0.08, scale=0.9, size=(K, P))
    m_np = np.exp(rng.uniform(-4.0, 4.0, size=(P,)))

    # 1a. Pure FP64 Welford algebraic check (< 1e-10)
    mean_r64 = np.zeros(P, dtype=np.float64)
    mean_d64 = np.zeros(P, dtype=np.float64)
    M_rr = M_dd = M_rd = 0.0
    for k in range(1, K + 1):
        dr_old = r_np[k - 1] - mean_r64
        dd_old = d_np[k - 1] - mean_d64
        mean_r64 += dr_old / k
        mean_d64 += dd_old / k
        c_k = (k - 1.0) / k
        M_rr += c_k * float(np.sum(m_np * dr_old * dr_old))
        M_dd += c_k * float(np.sum(m_np * dd_old * dd_old))
        M_rd += c_k * float(np.sum(m_np * dr_old * dd_old))
    S_rr = float(np.sum(m_np * mean_r64 * mean_r64))
    S_dd = float(np.sum(m_np * mean_d64 * mean_d64))
    S_rd = float(np.sum(m_np * mean_r64 * mean_d64))
    wf64 = {
        "V_ref": M_rr / (K - 1),
        "V_delta": M_dd / (K - 1),
        "C": M_rd / (K - 1),
        "B2": S_dd - (M_dd / (K * (K - 1))),
        "U12": (S_rr + S_rd) - ((M_rr + M_rd) / (K * (K - 1))),
    }
    ref64 = _exact_pairwise_ustats_fp64(r_np, d_np, m_np)
    max_fp64_rel_err = max(
        abs(wf64[key] - ref64[key]) / max(abs(ref64[key]), 1.0)
        for key in ("V_ref", "V_delta", "C", "B2", "U12")
    )
    assert max_fp64_rel_err < 1e-10, f"Welford FP64 identity error too large: {max_fp64_rel_err}"

    # 1b. PyTorch StreamingWelfordUStein (3P FP32 buffers + FP64 scalars) vs exact (< 1e-6)
    p_param = nn.Parameter(torch.zeros(P, dtype=torch.float32))
    opt = torch.optim.AdamW([p_param], lr=1e-3, betas=(0.9, 0.999), eps=1e-8)
    # Seed optimizer state to test real Damp(P^-2) metric path
    p_param.grad = torch.from_numpy(np.exp(rng.uniform(-2.0, 2.0, size=(P,))).astype(np.float32))
    opt.step()
    opt.zero_grad()

    m_stats = compute_adamw_metric_stats([p_param], opt, metric_mode="damp_p2")
    m_torch = compute_param_metric_fp64(p_param, opt, m_stats)
    assert m_torch is not None
    m_actual_np = m_torch.cpu().numpy()

    wf_torch = StreamingWelfordUStein([p_param])
    assert wf_torch.num_fp32_buffer_sets == 3 and wf_torch.total_buffer_numel == 3 * P
    wf_torch.reset()
    for k in range(K):
        wf_torch.accumulate_shard_vectors(
            [torch.from_numpy(r_np[k].astype(np.float32))],
            [torch.from_numpy(d_np[k].astype(np.float32))],
            opt,
            m_stats,
        )
    got32 = wf_torch.finalize(opt, m_stats)
    ref32 = _exact_pairwise_ustats_fp64(r_np.astype(np.float32).astype(np.float64), d_np.astype(np.float32).astype(np.float64), m_actual_np)
    max_fp32_rel_err = max(
        abs(got32[key] - ref32[key]) / max(abs(ref32[key]), 1.0)
        for key in ("V_ref", "V_delta", "C", "B2", "U12")
    )
    assert max_fp32_rel_err < 1e-6, f"Streaming FP32 Welford error too large: {max_fp32_rel_err}"

    # --- Test 2: Zero BF16 cancellation via direct L_delta = L_est - L_ref backward ---
    torch.manual_seed(seed + 1)
    lin_bf16 = nn.Linear(64, 16, bias=False).to(torch.bfloat16)
    x_bf16 = torch.randn(32, 64, dtype=torch.bfloat16)
    a_ref = torch.randn(32, 16, dtype=torch.float32)
    a_delta = 1e-4 * torch.randn(32, 16, dtype=torch.float32)  # tiny true difference!
    a_est = a_ref + a_delta

    # Ground-truth FP64 gradient of L_delta
    lin_fp64 = nn.Linear(64, 16, bias=False).to(torch.float64)
    lin_fp64.weight.data.copy_(lin_bf16.weight.detach().to(torch.float64))
    out64 = lin_fp64(x_bf16.to(torch.float64))
    (out64 * a_delta.to(torch.float64)).mean().backward()
    g_true = lin_fp64.weight.grad.detach().clone()

    # Naive subtraction in BF16: grad(L_est) - grad(L_ref) -> severe cancellation!
    lin_bf16.zero_grad()
    out_b = lin_bf16(x_bf16)
    (out_b.float() * a_ref).mean().backward(retain_graph=True)
    g_ref_bf16 = lin_bf16.weight.grad.detach().clone()
    lin_bf16.zero_grad()
    (out_b.float() * a_est).mean().backward()
    g_est_bf16 = lin_bf16.weight.grad.detach().clone()
    g_naive_sub = (g_est_bf16 - g_ref_bf16).to(torch.float64)

    # Direct L_delta backward using FP32-differenced (a_est - a_ref) -> zero BF16 cancellation!
    lin_bf16.zero_grad()
    out_b2 = lin_bf16(x_bf16)
    (out_b2.float() * (a_est - a_ref)).mean().backward()
    g_direct_delta = lin_bf16.weight.grad.detach().to(torch.float64)

    naive_rel_err = float((g_naive_sub - g_true).norm() / (g_true.norm() + 1e-12))
    direct_rel_err = float((g_direct_delta - g_true).norm() / (g_true.norm() + 1e-12))
    assert direct_rel_err < 0.02 and naive_rel_err > 10.0 * direct_rel_err, (
        f"Direct L_delta must avoid BF16 cancellation: direct={direct_rel_err:.5f}, naive={naive_rel_err:.5f}"
    )

    # --- Test 3: Zero separate-normalization fake bias (Anti-Confound Invariant) ---
    # Construct unbiased A_GAE with exact same E[A|x] as A_MC but 5x lower std!
    n_trials = 64
    b2_unnorm_vals, b2_sepnorm_vals = [], []
    for tr in range(n_trials):
        rg = np.random.default_rng(seed + 100 + tr)
        mu_g = np.array([1.0, -0.5, 0.8, -0.3], dtype=np.float64)
        # 8 shards of raw unbiased A_MC (sigma=2.5) and raw unbiased A_GAE (sigma=0.5)
        r_sh = mu_g[None, :] + rg.normal(0.0, 2.5, size=(8, 4))
        e_sh = mu_g[None, :] + rg.normal(0.0, 0.5, size=(8, 4))
        # Unnormalized U-stat: E[B2] == 0
        st_un = _exact_pairwise_ustats_fp64(r_sh, e_sh - r_sh, np.ones(4))
        b2_unnorm_vals.append(st_un["B2"])
        # Separately normalized by distinct stds (CONFOUNDED!): creates huge fake bias!
        r_sn = r_sh / 2.5
        e_sn = e_sh / 0.5
        st_sn = _exact_pairwise_ustats_fp64(r_sn, e_sn - r_sn, np.ones(4))
        b2_sepnorm_vals.append(st_sn["B2"])
    mean_b2_unnorm = float(np.mean(b2_unnorm_vals))
    se_b2_unnorm = float(np.std(b2_unnorm_vals, ddof=1) / math.sqrt(n_trials))
    mean_b2_sepnorm = float(np.mean(b2_sepnorm_vals))
    assert abs(mean_b2_unnorm) < 3.0 * se_b2_unnorm, f"Unnormalized B2 should be zero-mean, got {mean_b2_unnorm}"
    assert mean_b2_sepnorm > 4.0, f"Separate-norm confound should create huge fake B2, got {mean_b2_sepnorm}"

    # Verify blend_advantages_unconfounded normalizes ONCE after blending
    a_mc_t = torch.tensor([1.0, -1.0, 3.0, -3.0])
    a_gae_t = torch.tensor([0.2, -0.2, 0.6, -0.6])
    mask_t = torch.ones(4)
    raw_b, norm_b = blend_advantages_unconfounded(a_mc_t, a_gae_t, mask_t, w_early=0.5, w_late=0.5)
    assert torch.allclose(raw_b, 0.5 * a_mc_t + 0.5 * a_gae_t, atol=1e-6)
    assert abs(float(norm_b.mean().item())) < 1e-6 and abs(float(norm_b.std(unbiased=False).item()) - 1.0) < 1e-5

    # --- Test 4: Damp(P^-2) sign-flip detection under kappa = 1e4 anisotropy ---
    # Feature 0..1: scale s=100, aligned (+100 * 0.2 = 20); Feature 2..5: scale s=1, REVERSED (-0.8)
    p_aniso = nn.Parameter(torch.zeros(6, dtype=torch.float32))
    opt_aniso = torch.optim.AdamW([p_aniso], lr=1e-3)
    p_aniso.grad = torch.tensor([100.0, 100.0, 1.0, 1.0, 1.0, 1.0], dtype=torch.float32)
    opt_aniso.step()
    opt_aniso.zero_grad()

    mu_ref_an = np.array([20.0, 20.0, 0.8, 0.8, 0.8, 0.8], dtype=np.float64)
    mu_est_an = np.array([20.0, 20.0, -0.8, -0.8, -0.8, -0.8], dtype=np.float64)
    noise_scale = np.array([5.0, 5.0, 0.05, 0.05, 0.05, 0.05], dtype=np.float64)
    r_an = mu_ref_an[None, :] + rng.normal(0.0, 1.0, size=(8, 6)) * noise_scale[None, :]
    d_an = (mu_est_an - mu_ref_an)[None, :] + rng.normal(0.0, 0.5, size=(8, 6)) * noise_scale[None, :]

    u12_by_mode: dict[str, float] = {}
    for mmode in VALID_METRIC_MODES:
        ms = compute_adamw_metric_stats([p_aniso], opt_aniso, metric_mode=mmode)
        wf = StreamingWelfordUStein([p_aniso])
        for k in range(8):
            wf.accumulate_shard_vectors(
                [torch.from_numpy(r_an[k].astype(np.float32))],
                [torch.from_numpy(d_an[k].astype(np.float32))],
                opt_aniso,
                ms,
            )
        u12_by_mode[mmode] = wf.finalize(opt_aniso, ms)["U12"]
    assert u12_by_mode["euclidean"] > 500.0, f"Euclidean should be blinded by kappa=1e4 feature: {u12_by_mode}"
    assert u12_by_mode["damp_p2"] < -0.5, f"Damp(P^-2) must detect small-curvature reversal: {u12_by_mode}"

    # --- Test 5: DelayedChain step 1-2 snap AND HighVarDense w_late >= 0.90 (zero ratchet) ---
    # 5a. DelayedChain early stratum (reversed alignment U12 < 0, strong bias B2 > 0)
    st_delayed = StratumEMAState()
    w_delayed_hist: list[float] = []
    for step in range(1, 12):
        res = st_delayed.update_and_weight(
            {
                "K": 8.0,
                "V_ref": 4.0,
                "V_delta": 3.5,
                "C": -3.0,
                "B2": 2.5 + float(rng.normal(0.0, 0.25)),
                "U12": -1.2 + float(rng.normal(0.0, 0.15)),
                "same_batch_cos_euc": 0.9,
                "same_batch_cos_metric": 0.9,
            },
            metric_active=(step >= 2),
        )
        w_delayed_hist.append(res["w"])
    assert w_delayed_hist[0] == 0.0 and w_delayed_hist[1] == 0.0, f"DelayedChain must snap w->0 on steps 1-2: {w_delayed_hist[:4]}"
    assert max(w_delayed_hist) < 0.05, f"DelayedChain must stay snapped near 0: {w_delayed_hist}"

    # 5b. HighVarDense late stratum (zero bias B2 ~ N(0, 0.08^2), strong variance reduction, U12 > 0)
    # Also test recovery after a transient early negative blip (proving ZERO one-way ratchet!)
    st_dense = StratumEMAState()
    w_dense_hist: list[float] = []
    for step in range(1, 26):
        u12_val = -0.3 if step == 1 else (2.5 + float(rng.normal(0.0, 0.2)))
        res = st_dense.update_and_weight(
            {
                "K": 8.0,
                "V_ref": 20.0,
                "V_delta": 18.0,
                "C": -17.5,
                "B2": float(rng.normal(0.0, 0.08)),
                "U12": u12_val,
                "same_batch_cos_euc": 0.6,
                "same_batch_cos_metric": 0.6,
            },
            metric_active=(step >= 2),
        )
        w_dense_hist.append(res["w"])
    mean_tail_w_dense = float(np.mean(w_dense_hist[-15:]))
    assert w_dense_hist[0] == 0.0 and w_dense_hist[1] > 0.85, f"Must recover cleanly (zero one-way ratchet): {w_dense_hist[:5]}"
    assert mean_tail_w_dense >= 0.92, f"HighVarDense late stratum must stay >=0.92, got {mean_tail_w_dense:.4f}"

    return {
        "passed": True,
        "welford_fp64_max_rel_err": float(f"{max_fp64_rel_err:.3e}"),
        "welford_fp32_max_rel_err": float(f"{max_fp32_rel_err:.3e}"),
        "fp32_buffer_sets": 3,
        "bf16_naive_sub_rel_err": round(naive_rel_err, 5),
        "bf16_direct_delta_rel_err": round(direct_rel_err, 5),
        "anti_confound_unnorm_b2_mean": round(mean_b2_unnorm, 5),
        "anti_confound_sepnorm_fake_b2_mean": round(mean_b2_sepnorm, 5),
        "anisotropic_u12_euclidean": round(u12_by_mode["euclidean"], 4),
        "anisotropic_u12_damp_p1": round(u12_by_mode["damp_p1"], 4),
        "anisotropic_u12_damp_p2": round(u12_by_mode["damp_p2"], 4),
        "delayed_chain_w_step1_step2": [round(w_delayed_hist[0], 4), round(w_delayed_hist[1], 4)],
        "high_var_dense_w_tail_mean": round(mean_tail_w_dense, 4),
        "zero_ratchet_recovery": [round(w_dense_hist[0], 4), round(w_dense_hist[1], 4), round(w_dense_hist[2], 4)],
        "elapsed_seconds": round(time.perf_counter() - t0, 4),
    }


if __name__ == "__main__":
    receipt = run_ustein_unit_tests()
    import json
    print(json.dumps(receipt, indent=2))
