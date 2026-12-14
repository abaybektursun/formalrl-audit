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

#### 2. Real-Preference Multi-Seed Validation (`F5 v2`: `HuggingFaceH4/ultrafeedback_binarized`, `2` Seeds `s42, s43`, `N = 512`, Full-Weight BF16 `Qwen/Qwen2.5-1.5B-Instruct`)

Receipt: [`f5_v2_kto_ultrafeedback_s42_43.json`](https://github.com/abaybektursun/formalrl-audit/blob/main/experiments/v100_empirical/results/gpu/f5_and_g4/f5_v2_kto_ultrafeedback_s42_43.json) (full report in [`RESULTS_V100_EMPIRICAL.md`](https://github.com/abaybektursun/formalrl-audit/blob/main/experiments/v100_empirical/RESULTS_V100_EMPIRICAL.md); `1,543,714,304` full-weight BF16 params with FP32 master AdamW, `1× H200`, `bs=4 × grad_accum=16 = 64`, `24` steps, `1,536` strictly disjoint unpaired train examples/arm, `256` paired `test_prefs` eval prompts/seed -> `N = 512` pooled, `0` train/eval prompt overlap, `0` NaN steps across all `16/16` arms, `775.09 s`; AST-verified zero `.item()` syncs and non-finite `nan`/`±inf` immunity).

| `β` | Arm | Micro-batch `z_0` Innov. Std | Step `z_0` Innov. Std | Signed Bias vs Global Clamped `z_0` | Implicit Pref Acc (`N = 512`, `95% CI`) | Schulman `k3` Tok KL | Exact Forward Tok KL | NaN Steps |
| :-: | :--- | --: | --: | --: | --: | --: | --: | :-: |
| `0.1` | `trl_microbatch_clamp` | `0.085866` | `0.024254` | `+0.025556` | `61.33%` (`[57.03, 65.23]%`) | `0.012872` | `0.004710` | `0` |
| `0.1` | `ema_after_clamp` | `0.006446` | `0.019235` | `+0.026402` | `62.11%` (`[58.00, 66.21]%`) | `0.013065` | `0.004851` | `0` |
| `0.1` | **`clamp_after_ema` (`γ=0.9`)** | **`0.004978`** (`17.3×` vs TRL, `1.29×` vs EMA-after) | **`0.008016`** (`3.03×` vs TRL, `2.40×` vs EMA-after) | **`+0.000143`** (`178.7×` vs TRL, `184.6×` vs EMA-after) | `61.91%` (`[57.62, 65.82]%`) | **`0.012081`** | **`0.004614`** | `0` |
| `0.1` | `global_batch_oracle` *(ref)* | `0.004249` | `0.017707` | `0.000000` | `61.72%` (`[57.42, 65.62]%`) | `0.012193` | `0.004733` | `0` |
| `0.5` | `trl_microbatch_clamp` | `0.085289` | `0.029163` | `+0.027291` | `62.70%` (`[58.59, 66.60]%`) | `0.009208` | `0.003971` | `0` |
| `0.5` | `ema_after_clamp` | `0.007157` | `0.020337` | `+0.027678` | `63.09%` (`[58.79, 67.19]%`) | `0.009560` | `0.004097` | `0` |
| `0.5` | **`clamp_after_ema` (`γ=0.9`)** | **`0.006061`** (`14.1×` vs TRL, `1.18×` vs EMA-after) | **`0.013856`** (`2.10×` vs TRL, `1.47×` vs EMA-after) | **`+0.000007`** (`3,899×` vs TRL, `3,954×` vs EMA-after) | `62.11%` (`[57.81, 66.02]%`) | `0.010118` | `0.004119` | `0` |
| `0.5` | `global_batch_oracle` *(ref)* | `0.003745` | `0.015606` | `0.000000` | `62.70%` (`[58.40, 66.60]%`) | `0.009639` | `0.003971` | `0` |

> **Summary (`F5 v2`):** On non-saturated real preferences (`61.3%–63.1%` implicit accuracy; all pooled `N = 512` pairwise McNemar `p >= 0.5682`, `clamp_after_ema` vs TRL `p = 0.7754` at `β = 0.1` and `p = 0.7709` at `β = 0.5`), `clamp_after_ema` reduces signed `z_0` bias vs the global clamped oracle by `178.7×` (`β = 0.1`) and `3,899×` (`β = 0.5`) relative to stock TRL (`184.6×` / `3,954×` vs `ema_after_clamp`), achieves lower micro-batch and step innovation std than both TRL and `ema_after_clamp` at both betas, and yields lower strictly non-negative Schulman `k3` (`0.012081`) and exact full-vocab forward KL (`0.004614`) at `β = 0.1` while remaining neutral within seed SD at `β = 0.5` (`k3 0.010118 ± 0.001988` vs `0.009208 ± 0.001682`; forward KL `0.004119 ± 0.000216` vs `0.003971 ± 0.000127`).

#### 3. Secondary Single-Seed Synthetic-Split Probe (`F5 v1`, Retained for Completeness: Full-Weight BF16 `Qwen/Qwen2.5-1.5B-Instruct`, `1× H100`, `48` steps, `0/384` NaNs)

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

> **Scope & Caveat Disclosures (`F5 v1`):**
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
