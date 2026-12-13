# PR 02 — `huggingface/trl`: Opt-In `kl_ema_decay` ("Clamp-after-EMA") for `KTOTrainer`

- **Target repository:** `https://github.com/huggingface/trl`
- **Base commit (`HEAD`):** `0ddb8f9d162c18faf0ac8de3960bccd916e7c758`
- **Patch file:** [`patches/trl_kto_clamp_after_ema.patch`](patches/trl_kto_clamp_after_ema.patch)
- **Proposed PR Title:** `feat(kto): add opt-in kl_ema_decay (Clamp-after-EMA) to reduce small-batch KL reference bias`

---

## PR Description (Ready to Paste)

### Summary

This PR adds a small, strictly opt-in `kl_ema_decay: float | None = None` option to `KTOConfig` and `KTOTrainer`.

When `kl_ema_decay` is `None` (default), behavior is **100% unchanged**. When enabled (e.g., `kl_ema_decay=0.9`), `KTOTrainer` smooths the detached, all-gathered **unclamped** micro-batch KL estimate with a bias-corrected exponential moving average before clamping at zero:

```python
self._kl_ema_steps += 1
self._kl_ema_state = gamma * self._kl_ema_state + (1.0 - gamma) * raw_kl.item()
debiased = self._kl_ema_state / (1.0 - gamma**self._kl_ema_steps)
kl = raw_kl.new_tensor(max(0.0, debiased))
```

Evaluation calls (`mode == "eval"`) do not mutate the training EMA state.

### Motivation

In `KTOTrainer._compute_loss`, the reference point $z_0 = \mathrm{KL}(\pi_\theta \| \pi_{\text{ref}})$ is currently estimated per micro-batch as:

```python
kl = (KL_logps - ref_KL_logps).mean().detach()
kl = self.accelerator.gather_for_metrics(kl).mean().clamp(min=0)
```

First, keeping `.detach()` on $z_0$ is an important protective design choice: our formal and empirical checks confirm that stop-gradient KTO avoids probability leakage onto unlabeled outputs where literal un-detached Eq. (7) collapses (`100%` vs `4.2%` majority mass; see [`ComparatorChallenges.KTO`](https://github.com/abaybektursun/formalrl-audit/blob/main/lean/ComparatorChallenges/KTO/Challenge.lean) and [`e2_3_kto_stage0_results.json`](https://github.com/abaybektursun/formalrl-audit/blob/main/experiments/cooperative_empirical/results/e2_pref_replay/e2_3_kto_stage0_results.json)).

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

#### 2. Full-Weight BF16 `Qwen/Qwen2.5-1.5B-Instruct` (`1.54B` params, `1× H100`, `bs=4 × grad_accum=16 = 64`, 48 steps, `0/384` NaNs)

Receipt: [`f5_trl_kto_clamp_after_ema.json`](https://github.com/abaybektursun/formalrl-audit/blob/main/experiments/cooperative_empirical/results/tier2_flagships/f5_trl_kto_clamp_after_ema.json) (`total_nan_steps = 0` across all `384/384` full-weight BF16 updates with FP32 master weights, `869.12 s`)

| `β` | Arm | Micro-batch `z_0` Innov. Std | Step `z_0` Innov. Std | Bias vs Global Clamped `z_0` | Bias vs True On-Policy KL | Final Pref Acc (`N=128`) | Final On-Policy KL | NaN Steps |
| :-: | :--- | --: | --: | --: | --: | --: | --: | :-: |
| `0.1` | `trl_microbatch_clamp` | `6.760` | `1.662` | `+2.671` | `-15.183` | `1.0000` | `21.47` | `0` |
| `0.1` | `ema_after_clamp` | `0.510` | `0.905` | `+2.956` | `-13.086` | `1.0000` | `18.58` | `0` |
| `0.1` | **`clamp_after_ema` (`γ=0.9`)** | **`0.132`** (`51.1×` cut) | **`0.312`** (`5.3×` cut) | **`+0.021`** (`125×` cut) | `-15.615` | **`1.0000`** | `21.59` | **`0`** |
| `0.1` | `global_batch_oracle` *(ref)* | `0.050` | `0.205` | `0.000` | `-16.961` | `1.0000` | `22.75` | `0` |
| `0.5` | `trl_microbatch_clamp` | `8.204` | `2.050` | `+1.839` | `-3.695` | `1.0000` | `16.42` | `0` |
| `0.5` | `ema_after_clamp` | `0.525` | `0.894` | `+1.162` | `+2.558` | `1.0000` | `10.70` | `0` |
| `0.5` | **`clamp_after_ema` (`γ=0.9`)** | **`0.561`** (`14.6×` cut) | **`0.924`** (`2.2×` cut) | **`-0.143`** (`12.8×` cut) | **`+1.743`** (`2.1×` closer) | **`1.0000`** | **`11.30`** (`-31.2%`) | **`0`** |
| `0.5` | `global_batch_oracle` *(ref)* | `0.424` | `1.726` | `0.000` | `+1.328` | `1.0000` | `9.32` | `0` |

> **Zero-NaN verification:** Every arm completed `48/48` optimizer steps (`384/384` total full-weight BF16 updates across `β ∈ {0.1, 0.5}`) with **`total_nan_steps = 0`** after enabling `torch.backends.cuda.enable_cudnn_sdp(False)` to guard against the upstream PyTorch 2.11 / cuDNN SDPA backward bug (`pytorch/pytorch#196678` at `L % 128 == 64`). At `β = 0.5`, `clamp_after_ema` cuts micro-batch `z_0` jitter `14.6×`, Jensen bias vs the global clamped oracle `12.8×`, and final on-policy KL drift **`-31.2%`** (`16.42 → 11.30`) at **`100.0%`** preference accuracy.

### Changes Included

- `trl/trainer/kto_config.py`: Add `kl_ema_decay: float | None = None` with docstring, help metadata, and `(0, 1)` validation in `__post_init__`.
- `trl/trainer/kto_trainer.py`: Initialize scalar FP64 EMA state (`_kl_ema_state`, `_kl_ema_steps`), add `_estimate_kl(raw_kl, mode)` implementing bias-corrected Clamp-after-EMA during training (no state mutation during eval), and call it in `_compute_loss`.
- `tests/test_kto_trainer.py`: Add config validation tests, a stationary bias/variance unit test verifying `>10×` Jensen bias reduction vs both micro-batch clamp and EMA-after-clamp plus `>8×` innovation std reduction and eval-mode invariance, and an end-to-end `KTOTrainer.train()` test with `kl_ema_decay=0.9`.

### Verification

- `pytest -v tests/test_kto_trainer.py -k "TestKTOTrainer and (kl_ema_decay or kl_clamp_after_ema or test_pad_token_id_synced_with_model_config)"` (7 passed)
- `git apply --check` verified cleanly against `huggingface/trl@0ddb8f9d162c18faf0ac8de3960bccd916e7c758`.

### Disclosure

Prepared as part of the FormalRL-Audit project with AI-assisted drafting (Gemini) and Lean 4 formal verification (`ComparatorChallenges.KTO`); all code changes and unit tests were executed and reviewed directly against upstream `HEAD`.
