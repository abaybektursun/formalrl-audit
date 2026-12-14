# PR 02 — `huggingface/trl`: Opt-In `kl_ema_decay` ("Clamp-after-EMA") for `KTOTrainer`

- **Target repository:** `https://github.com/huggingface/trl`
- **Base commit (`HEAD`):** `0ddb8f9d162c18faf0ac8de3960bccd916e7c758`
- **Patch file:** [`patches/trl_kto_clamp_after_ema.patch`](patches/trl_kto_clamp_after_ema.patch)
- **Proposed PR Title:** `feat(kto): add opt-in kl_ema_decay (Clamp-after-EMA) to reduce small-batch KL reference bias`

---

## PR Description (Ready to Paste)

### Summary

This PR adds an opt-in `kl_ema_decay: float | None = None` option to `KTOConfig` and `KTOTrainer`.

When `kl_ema_decay` is `None` (default), behavior is unchanged. When enabled (e.g., `kl_ema_decay=0.9`), `KTOTrainer` smooths the detached, all-gathered **unclamped** micro-batch KL estimate using a finite-guarded, detached FP64 scalar tensor EMA on `raw_kl.device` (no host-device `.item()` sync) before clamping at zero:

```python
raw_fp64 = raw_kl.detach().to(dtype=torch.float64)
is_finite = torch.isfinite(raw_fp64)
safe_raw = torch.where(is_finite, raw_fp64, torch.zeros_like(raw_fp64))
new_steps = self._kl_ema_steps + is_finite.to(dtype=torch.long)
new_state = torch.where(
    is_finite,
    gamma * self._kl_ema_state + (1.0 - gamma) * safe_raw,
    self._kl_ema_state,
)
self._kl_ema_steps = new_steps.detach()
self._kl_ema_state = new_state.detach()
denom = 1.0 - (gamma ** self._kl_ema_steps.clamp(min=1).to(dtype=torch.float64))
debiased = torch.clamp(self._kl_ema_state / denom, min=0.0).to(dtype=raw_kl.dtype)
kl = torch.where(is_finite, debiased, raw_kl.detach().clamp(min=0))
```

Non-finite micro-batches (`nan`, `-inf`, `+inf`) fall back to `raw_kl.detach().clamp(min=0)` without mutating or poisoning `_kl_ema_state` / `_kl_ema_steps`. Evaluation calls (`mode == "eval"`) do not mutate training EMA state.

### Motivation

In `KTOTrainer._compute_loss`, the reference point $z_0 = \mathrm{KL}(\pi_\theta \| \pi_{\text{ref}})$ is currently estimated per micro-batch as:

```python
kl = (KL_logps - ref_KL_logps).mean().detach()
kl = self.accelerator.gather_for_metrics(kl).mean().clamp(min=0)
```

Note that `.detach()` on $z_0$ is required: formal and empirical checks confirm that stop-gradient KTO avoids probability leakage onto unlabeled outputs where un-detached Eq. (7) degenerates (`100%` vs `4.2%` majority mass; see [`ComparatorChallenges.KTO`](https://github.com/abaybektursun/formalrl-audit/blob/main/lean/ComparatorChallenges/KTO/Challenge.lean) and [`e2_3_kto_stage0_results.json`](https://github.com/abaybektursun/formalrl-audit/blob/main/experiments/cooperative_empirical/results/e2_pref_replay/e2_3_kto_stage0_results.json)).

However, under small per-device micro-batches (`per_device_train_batch_size` = 2–8 with gradient accumulation), the raw micro-batch KL estimator $\hat{z}_{\text{raw}}$ has high variance and frequently takes negative values. Clamping *each micro-batch* at zero introduces a strict positive **Jensen bias** ($\mathbb{E}[\max(0, \hat{z}_{\text{raw}})] > \max(0, \mathbb{E}[\hat{z}_{\text{raw}}])$) alongside high micro-batch-to-micro-batch innovation variance.

Notice that applying an EMA *after* clamping (`EMA-after-clamp`) reduces variance but preserves the exact same Jensen bias. Smoothing the **unclamped** estimate first and clamping afterward (`Clamp-after-EMA`) removes both the Jensen bias and micro-batch jitter with zero extra forward passes and zero extra distributed communication (it operates on the already-gathered scalar `raw_kl`).

### Empirical Receipts

#### 1. Stationary Micro-Batch Unit Benchmark (`true_kl = 0.2`, `sigma = 1.0`, `gamma = 0.9`)

Receipt: `unit_assertions` in [`f5_trl_kto_clamp_after_ema.json`](https://github.com/abaybektursun/formalrl-audit/blob/main/experiments/cooperative_empirical/results/tier2_flagships/f5_trl_kto_clamp_after_ema.json)

| Estimator | `|E[z_0] - true_kl|` Bias | Innovation Std | Notes |
| :--- | --: | --: | :--- |
| Current micro-batch clamp (`kl_ema_decay=None`) | `+0.30818` | `0.64338` | Positive Jensen bias from per-microbatch `clamp(min=0)` |
| Naive EMA-after-clamp | `+0.30821` | — | Smooths noise but retains full Jensen bias |
| **Clamp-after-EMA (`kl_ema_decay=0.9`)** | **`+0.02351`** (`13.1×` lower) | **`0.06376`** (`10.09×` lower) | Matches global-batch oracle (`+0.02907`) |

#### 2. Full-Weight BF16 `Qwen/Qwen2.5-1.5B-Instruct` (`1.54B` params, `1× H100`, `bs=4 × grad_accum=16 = 64`, 48 steps, `0/384` NaNs, Single-Seed Directional Probe)

Receipt: [`f5_trl_kto_clamp_after_ema.json`](https://github.com/abaybektursun/formalrl-audit/blob/main/experiments/cooperative_empirical/results/tier2_flagships/f5_trl_kto_clamp_after_ema.json) (`total_nan_steps = 0` across all `384/384` full-weight BF16 updates with FP32 master weights, `869.12 s`)

| `β` | Arm | Micro-batch `z_0` Innov. Std | Step `z_0` Innov. Std | Bias vs Global Clamped `z_0` | Bias vs True On-Policy KL | Final Pref Acc (`N=128`) | Final On-Policy KL | NaN Steps |
| :-: | :--- | --: | --: | --: | --: | --: | --: | :-: |
| `0.1` | `trl_microbatch_clamp` | `6.760` | `1.662` | `+2.671` | `-15.183` | `1.0000` | `21.47` | `0` |
| `0.1` | `ema_after_clamp` | `0.510` | `0.905` | `+2.956` | `-13.086` | `1.0000` | `18.58` | `0` |
| `0.1` | **`clamp_after_ema` (`γ=0.9`)** | `0.132` (`51.1×` vs TRL) | `0.312` (`5.3×` vs TRL) | **`+0.021`** (`2.956 -> 0.021` vs EMA-after) | `-15.615` | `1.0000` | `21.59` | `0` |
| `0.1` | `global_batch_oracle` *(ref)* | `0.050` | `0.205` | `0.000` | `-16.961` | `1.0000` | `22.75` | `0` |
| `0.5` | `trl_microbatch_clamp` | `8.204` | `2.050` | `+1.839` | `-3.695` | `1.0000` | `16.42` | `0` |
| `0.5` | `ema_after_clamp` | `0.525` | `0.894` | `+1.162` | `+2.558` | `1.0000` | `10.70` | `0` |
| `0.5` | **`clamp_after_ema` (`γ=0.9`)** | `0.561` (`14.6×` vs TRL) | `0.924` (`2.2×` vs TRL) | **`-0.143`** (`1.162 -> -0.143` vs EMA-after) | `+1.743` | `1.0000` | `11.30` | `0` |
| `0.5` | `global_batch_oracle` *(ref)* | `0.424` | `1.726` | `0.000` | `+1.328` | `1.0000` | `9.32` | `0` |

> **Scope & Caveat Disclosures (`F5`):**
> - **Targeted property verified:** `clamp_after_ema` eliminates positive global-oracle Jensen bias (`+2.956 -> +0.021` vs `ema_after_clamp` / `+2.671 -> +0.021` vs stock TRL at `β = 0.1`; `+1.162 -> -0.143` vs `ema_after_clamp` / `+1.839 -> -0.143` vs stock TRL at `β = 0.5`) and reduces micro-batch `z_0` jitter relative to stock TRL (`51.1×` at `β = 0.1`, `14.6×` at `β = 0.5`), with `0/384` NaNs (`torch.backends.cuda.enable_cudnn_sdp(False)` guarding `pytorch/pytorch#196678`).
> - **Benchmark saturation and KL comparison:** The `F5` preference dataset used a synthetic 4-line boilerplate GSM8K corruption split (`_make_corrupted_math_solution`) that saturated at `100.0%` preference accuracy across all four arms and cannot separate downstream preference quality. Moreover, `ema_after_clamp` achieved lower final on-policy KL than `clamp_after_ema` at both betas (`18.58` vs `21.59` at `β = 0.1`; `10.70` vs `11.30` at `β = 0.5`) and slightly lower `β = 0.5` micro-batch jitter (`0.525` vs `0.561`), while `clamp_after_ema` had `+0.12` higher final on-policy KL than stock TRL at `β = 0.1` (`21.59` vs `21.47`). Claims for this PR are accordingly scoped to eliminating positive global-oracle Jensen bias and small-batch `z_0` variance rather than guaranteeing lower final on-policy KL or preference accuracy gains.

### Changes Included

- `trl/trainer/kto_config.py`: Add `kl_ema_decay: float | None = None` with docstring, help metadata, and `(0, 1)` validation in `__post_init__`.
- `trl/trainer/kto_trainer.py`: Initialize detached scalar FP64 tensor EMA state (`_kl_ema_state`, `_kl_ema_steps`), add finite-guarded `_estimate_kl(raw_kl, mode)` implementing bias-corrected Clamp-after-EMA on `raw_kl.device` without host-device `.item()` sync (leaving EMA state untouched on `nan`/`-inf`/`+inf` micro-batches and during `mode == "eval"`), and call it in `_compute_loss`.
- `tests/test_kto_trainer.py`: Add config validation tests, a stationary bias/variance unit test verifying `>10×` Jensen bias reduction vs both micro-batch clamp and EMA-after-clamp plus `>8×` innovation std reduction and eval-mode invariance, `test_kl_ema_nonfinite_raw_kl_does_not_poison_state` (`nan`, `-inf`, `+inf` mid-stream and first-step), and an end-to-end `KTOTrainer.train()` test with `kl_ema_decay=0.9`.

### Verification

- `pytest -v tests/test_kto_trainer.py -k "TestKTOTrainer and (kl_ema_decay or kl_clamp_after_ema or kl_ema_nonfinite or test_pad_token_id_synced_with_model_config)"`
- `git apply --check` passed against `huggingface/trl@0ddb8f9d162c18faf0ac8de3960bccd916e7c758`.

### Disclosure

Prepared as part of the FormalRL-Audit project with AI-assisted drafting (Gemini) and Lean 4 formal verification (`ComparatorChallenges.KTO`); all code changes and unit tests were executed and reviewed directly against upstream `HEAD`.
