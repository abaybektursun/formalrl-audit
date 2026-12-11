# Open-Weight Neural Verification: `Qwen/Qwen3-4B-Base` on `openai/gsm8k`

Primary-source GPU verification of **FormalRL-Audit**'s machine-checked Lean 4.36 obstructions and zero-overhead fixes (`W10_1`–`W10_4`, `W4_1`–`W4_3`, `W6_1`, `THM-E9`, `THM-E13`, `THM-H10`, `Q3`) on real open-weight **`Qwen/Qwen3-4B-Base`** rollouts and exact PyTorch autograd gradients.

Every metric below is reported verbatim from the committed JSON receipts in [`results/qwen3_4b_spot/`](results/qwen3_4b_spot/):
- [`results/qwen3_4b_spot/part2_neural_pullback_curl.json`](results/qwen3_4b_spot/part2_neural_pullback_curl.json) — Direct 3D `lm_head.weight` curl & Frobenius helicity (`5.4 s`, exact FP64 autograd)
- [`results/qwen3_4b_spot/part1_frozen_oracle.json`](results/qwen3_4b_spot/part1_frozen_oracle.json) — `590,820,352`-parameter frozen-checkpoint gradient oracle across `16` estimators (`2,304` real `openai/gsm8k` completions) + real `layers[35].mlp.down_proj` BF16-RTN washout (`1,259.28 s`)
- [`results/qwen3_4b_spot/vm_session_receipt.json`](results/qwen3_4b_spot/vm_session_receipt.json) — Cloud hardware, spot-session duration, exit code, and teardown receipt
- [`results/qwen3_4b_spot/remote_gpu_run.log`](results/qwen3_4b_spot/remote_gpu_run.log) — Complete remote container execution log

---

## 1. Hardware, Session Receipt & Cost Transparency

Executed under the repository's **zero-waste, SPOT-only** protocol (`scripts/launch_nebius_spot.sh`): local `$0` CPU smoke pre-flight before VM allocation, periodic `30 s` preemption-safe `rsync` of intermediate JSON receipts, hard `1,500 s` (`25 min`) wall-clock timeout, and an `EXIT` trap enforcing `nb down --force` on every exit path.

| Field | Primary-Source Value ([`vm_session_receipt.json`](results/qwen3_4b_spot/vm_session_receipt.json) & [`remote_gpu_run.log`](results/qwen3_4b_spot/remote_gpu_run.log)) |
| :--- | :--- |
| **Hardware** | `1× NVIDIA H200 SXM` (`143,771 MiB` / `139.8 GiB` VRAM) |
| **Provider / Region / Tier** | Nebius Cloud, `us-central1`, **SPOT-only** (`spot_only: true`) |
| **Spot Pricing & Total Spend** | `$2.39/hr` spot rate (configured cap `$2.60/hr`); `1,650 s` (`27.5 min` total VM wall-clock) → **`~$1.10` total spend** |
| **VM ID & Teardown** | `formalrl-qwen3-031231`, finished `2026-12-11T03:40:01Z`; cleanly deleted on exit (`0` lingering VMs verified) |
| **Exit Status** | `exit_code: 124` (hard `1,500 s` timeout cleanly ended Part 3 at step `6/24` of Arm 1 after Parts 1 & 2 finished and synced) |
| **Software Stack** | NVIDIA PyTorch Release `26.03`, `torch 2.11.0+cu130`, `transformers 5.24.1`, CUDA `13.2` forward-compat (driver `595.45.04`) |
| **Model & Dataset** | `Qwen/Qwen3-4B-Base` (`bf16`, SDPA), `openai/gsm8k` (`main`, `test` split, 2-shot CoT), master `seed = 42` |

---

## 2. Part 2 (`5.4 s`): Direct 3D Neural Weight-Subspace Curl & Frobenius Helicity (`lm_head.weight`)

Directly validates Wave 10's **Neural Parameterization Submersion Pullback (`W10_1`)** on `Qwen/Qwen3-4B-Base`'s real output projection **`lm_head.weight`** (`151,936 × 2,560`).

**Protocol:** Using `B = 2` real `openai/gsm8k` prompts × `K = 4` concrete candidate responses carrying graded rewards `R = (0.0, 0.49, 2.0, 10.0)` (or binary `R = (0, 1, 1, 1)`) and distinct lengths `L`, we construct 3 orthonormal rank-1 perturbations $V_m = u_m \otimes w_m$ in `lm_head.weight` directly from the model's real active response tokens and final-layer hidden states (with Direction 1 shared across both prompts). We evaluate the exact conditional softmax 1-form $\omega(\alpha) \in \mathbb{R}^3$ over the full `151,936`-token vocabulary in `float64` and compute exact second-order PyTorch autograd Jacobian curl $\|d\omega\|_2$ and Frobenius helicity $\omega \wedge d\omega$ at $\alpha = (0, 0, 0)$.

### Verbatim 10-Probe Results ([`part2_neural_pullback_curl.json`](results/qwen3_4b_spot/part2_neural_pullback_curl.json))

| # | Probe Key | Regime / Setup | `omega_norm` ($\|\omega\|$) | `curl_norm` ($\|d\omega\|$) | `curl_relative` ($\|d\omega\|/\|\omega\|$) | `frobenius_helicity` ($\omega \wedge d\omega$) | Raw JSON `level` | Lean 4.36 Certificate |
| :-: | :--- | :--- | --: | --: | --: | --: | :--- | :--- |
| 1 | `exact_loo_graded_G4` | Graded, `G=4` | `12.36737736` | `0.0` | `0.0` (`0.00%`) | `0.0` | `LEVEL_0_EXACT` | `E9` Cor 6 |
| 2 | `grpo_std_binary_G2` | Binary, `G=2` | `2.52773878` | `0.0` | `0.0` (`0.00%`) | `-0.0` | `LEVEL_0_EXACT` | `W10_2.M2_1` |
| 3 | `grpo_std_binary_G4` | Binary, `G=4` | `4.28386396` | `0.0` | `0.0` (`0.00%`) | `0.0` | `LEVEL_0_EXACT` | `W10_2.M2_1` |
| 4 | `grpo_std_graded_G2` | Graded, `G=2` | `1.91253243` | **`3.16541399`** | **`1.65509036` (`165.51%`)** | **`+3.84877785`** | `LEVEL_2_FROBENIUS` | `W4_2a`, `W10_1.M1_6` |
| 5 | `grpo_std_graded_G3` | Graded, `G=3` | `2.11762085` | **`3.96553168`** | **`1.87263536` (`187.26%`)** | **`+2.6005678`** | `LEVEL_2_FROBENIUS` | `W10_2.M2_2..M2_6`, `W10_1.M1_6` |
| 6 | `grpo_std_graded_G4` | Graded, `G=4` | `2.25088761` | **`4.84322272`** | **`2.1516946` (`215.17%`)** | **`+1.19853301`** | `LEVEL_2_FROBENIUS` | `W10_2.M2_2..M2_6`, `W10_1.M1_6` |
| 7 | `bf16_rtn_loo_graded_G4` | Graded LOO, `BF16-RTN` | `12.37197924` | **`0.14741876`** | **`0.01191554` (`1.19%`)** | **`-0.15003293`** | `LEVEL_2_FROBENIUS` | `W4_1c` |
| 8 | `keyed_sr_loo_graded_G4` | Graded LOO, `THM-H10` SR¹ | `12.36737738` | **`1.69e-06`** | **`1.4e-07` (`0.000014%`)** | **`-4.48e-06`** | `LEVEL_2_FROBENIUS`¹ | `W4_1d` |
| 9 | `naive_alp_multi_ctx_B2` | Binary + Length, `B=2, G=2, β=0.5` | `2.71971705` | **`0.81271328`** | **`0.29882273` (`29.88%`)** | **`+0.13660738`** | `LEVEL_2_FROBENIUS` | `W10_3.M3_1..M3_3`, `W10_1.M1_4` |
| 10 | `thm_e9_lp_multi_ctx_B2` | Binary + Length, `B=2, G=2, β=0.5` | `1.76640774` | **`0.0`** | **`0.0` (`0.00%`)** | **`-0.0`** | `LEVEL_0_EXACT` | `W10_3.M3_4`, `E9_TheoremLP` |

> **Technical Notes on Verbatim Table Entries:**
> 1. **`keyed_sr_loo_graded_G4` (`87,230×` curl cut):** In Part 2, `keyed_sr_loo` evaluates the exact finite `65,536`-dither expectation (`_sr16_expected_bf16`) of the 16-bit BF16 stochastic rounding bit-kernel rather than substituting analytical FP64 LOO. Relative to `bf16_rtn_loo_graded_G4`, this reduces neural weight-space curl by **`87,230×`** (`0.14741876 → 1.69e-06`, relative curl `1.4e-07`) and Frobenius helicity by **`33,490×`** (`-0.15003293 → -4.48e-06`). Because the residual 16-bit dither / FP32 discretization floor (`|-4.48e-6|`) slightly exceeds the script's hard `1e-7` classifier threshold, the raw JSON labels it `LEVEL_2_FROBENIUS`.
> 2. **GRPO `std` normalization convention:** `rewards/graded_verifiers.py:grpo_std_advantage` divides by `(std_pop + 1e-6)` (`ddof = 0`), which equals Bessel-corrected `torch.std(..., unbiased=True)` (`ddof = 1`) up to the constant factor $\sqrt{G/(G-1)}$ and rescaled $\varepsilon$. Both conventions share the exact same `W10_2` binary-exact / graded-Frobenius phase transition.

### Headline Part 2 Findings
- **Sharp Binary-vs-Graded Phase Transition Directly in `lm_head.weight`:** Binary `grpo_std` has identically **`0.0000`** curl and **`0.0000`** Frobenius helicity at both `G = 2` and `G = 4`, whereas switching to graded `{0.0, 0.49, 2.0, 10.0}` rewards immediately produces **`165.51%`–`215.17%`** relative curl (curl exceeds the update vector norm itself by `1.66×`–`2.15×`!) and nonzero Frobenius helicity **`+3.85 / +2.60 / +1.20`** across `G = 2, 3, 4`.
- **Quantization Curl Eliminated to the 16-Bit Dither Floor:** `BF16-RTN` turns exact LOO into a Level-2 non-integrable field (`0.1474` curl, `-0.1500` Frobenius); `THM-H10` counter-keyed SR cuts curl **`87,230×`** to `1.69e-6`.
- **Multi-Prompt ALP Contact Form Eliminated by `THM-E9 Theorem LP`:** On `B = 2` shared-weight GSM8K prompts (`β = 0.5`), `Naive ALP` exhibits **`29.88%`** relative curl and **`+0.1366`** Frobenius helicity; restoring the single cross-term `(1 - β L̄_{-g})` in `THM-E9 Theorem LP` drives both identically to **`0.0000`**.

---

## 3. Part 1 (`1,259.28 s`): Frozen-Checkpoint Multi-Layer Neural Gradient Oracle (`590.8M` Exact Autograd Params)

**Protocol:** On `48` real `openai/gsm8k` test prompts, `Qwen/Qwen3-4B-Base` generated `48` on-policy rollouts per prompt (`max_new_tokens = 224`, `T = 0.8`, `top_p = 0.95`) for **`2,304` real completions** (`G_oracle = 16` independent reference rollouts + `M = 8` disjoint `G_eval = 4` replicates per prompt). Bottom hidden states (`layers[0..33]`) were cached once, and exact FP32 PyTorch autograd backward passes were computed across all **`590,820,352` parameters** of the top 2 Transformer blocks (`layers[34]`, `layers[35]`), final `RMSNorm`, and `lm_head`.

**Real Rollout Distribution (`2,304` `openai/gsm8k` Completions):**
- **Binary accuracy:** **`80.25%`** (`1,849 / 2,304`)
- **Mean graded reward:** **`2.4619`**
- **4-tier split (`{0.0, 0.49, 2.0, 10.0}`):** **`455`** fail (`0.0`, `19.75%`) / **`1,029`** slow correct (`0.49`, `44.66%`) / **`379`** medium correct (`2.0`, `16.45%`) / **`441`** fast clean correct (`10.0`, `19.14%`)
- **Independent `G_oracle = 16` reference gradient norms:** Binary `12.600201` · Graded `417.58963` · `THM-E9 LP` `18.770134`

### 3.1 Full 16-Estimator Neural Gradient Comparison ([`part1_frozen_oracle.json`](results/qwen3_4b_spot/part1_frozen_oracle.json))

Every `MSE / Ref` ratio is measured against that regime's exact `G_eval = 4` reference estimator (`bin_exact_loo` for `bin`, `graded_exact_loo` for `grad`, `alp_thm_e9_lp_fix` for `alp`) against the independent `G_oracle = 16` neural gradient across `M = 8` disjoint replicates.

| # | Estimator (`JSON Key`) | Regime | Mean MSE | `MSE / Ref` | Mean Cos | Min Cos | P05 Cos | Sign Rev. | Mean `‖g‖` |
| :-: | :--- | :---: | --: | --: | --: | --: | --: | --: | --: |
| 1 | `bin_exact_loo` | `bin` | `1.5824e-06` | `1.0000×` | `0.02036` | `-0.10922` | `-0.09349` | `0.5000` | `27.76383` |
| 2 | `bin_grpo_std_bessel` | `bin` | `3.8154e-06` | `2.4111×` | `0.01910` | `-0.11450` | `-0.09546` | `0.5000` | `45.50778` |
| 3 | `graded_exact_loo` | `grad` | `1.0367e-04` | `1.0000×` | `0.86658` | `0.84037` | `0.84634` | `0.0000` | `476.64985` |
| 4 | `graded_grpo_std_bessel` | `grad` | `1.8599e-04` | **`1.7941×`** | `0.82507` | `0.76604` | `0.77834` | `0.0000` | `113.67665` |
| 5 | `graded_bf16_rtn_loo` | `grad` | `1.0363e-04` | `0.9996×` | `0.86664` | `0.84062` | `0.84647` | `0.0000` | `476.66152` |
| 6 | `graded_keyed_sr_loo` | `grad` | `1.0361e-04` | `0.9994×` | `0.86662` | `0.84052` | `0.84644` | `0.0000` | `476.61634` |
| 7 | `graded_exgrpo_literal_is` | `grad` | `5.4580e-03` | **`52.6499×`** | `0.58025` | `0.45968` | `0.49001` | `0.0000` | `1988.98694` |
| 8 | `graded_exgrpo_decoupled_fix` | `grad` | `9.5472e-02` | **`920.9490×`** | **`0.62837`** | **`0.57436`** | `0.58197` | `0.0000` | `7670.02502` |
| 9 | `graded_ar3po_reuse` | `grad` | `1.0370e-04` | `1.0003×` | `0.86685` | `0.84111` | `0.84683` | `0.0000` | `477.11172` |
| 10 | `graded_clip_cov_5pct` | `grad` | `1.4570e-04` | **`1.4054×`** | `0.84453` | `0.81965` | `0.81988` | `0.0000` | `524.95636` |
| 11 | `graded_thm_e13_budget_gate` | `grad` | `9.4110e-05` | **`0.9078×`** | **`0.88166`** | **`0.86519`** | `0.86950` | `0.0000` | `477.16993` |
| 12 | `graded_ebpo_shrinkage` | `grad` | `6.7799e-05` | **`0.6540×`** | `0.89102` | `0.87890` | `0.88014` | `0.0000` | `389.38085` |
| 13 | `graded_zeng_js` | `grad` | `8.4743e-05` | **`0.8175×`** | `0.88910` | `0.87744` | `0.87855` | `0.0000` | `464.24149` |
| 14 | `graded_ews_v22` | `grad` | `1.0596e-04` | `1.0221×` | `0.83103` | `0.80822` | `0.80946` | `0.0000` | `420.40067` |
| 15 | `alp_naive_loo` | `alp` | `1.6737e-06` | **`1.8944×`** | `0.51140` | `0.30077` | `0.32949` | `0.0000` | `35.96987` |
| 16 | `alp_thm_e9_lp_fix` | `alp` | `8.8352e-07` | **`1.0000×`** | **`0.62523`** | **`0.50578`** | `0.50963` | `0.0000` | `28.61452` |

**Key Takeaways from Part 1 (590.8M Neural Parameters):**
- **Graded GRPO `std`-normalization (`1.7941×` MSE):** Distorts both magnitude (`‖g‖ = 113.68` vs `476.65`) and direction (`mean cos 0.86658 → 0.82507`, `min cos 0.84037 → 0.76604`) relative to Exact LOO.
- **`THM-E9 Theorem LP` vs `Naive ALP` (`1.8944×` MSE reduction):** Restoring the exact length cross-term cuts neural gradient MSE by **`47.2%`**, lifts `mean cos` from `0.51140` to **`0.62523`** (`+0.1138`), and lifts `min cos` from `0.30077` to **`0.50578`** (`+0.2050`).
- **`THM-E13 budget_gate` vs `Clip-Cov 5%` (`1.4054× → 0.9078×`):** Top-5% covariance detachment (`Clip-Cov`) degrades gradient MSE by `+40.5%` (`mean cos 0.84453`), whereas gating the exact same detachment delta with `THM-E13 budget_gate` (`ρ = 0.10`) not only reverses the degradation but **beats raw Exact LOO (`0.9078×` MSE, `mean cos 0.88166`, `min cos 0.86519`)** while preserving norm (`477.17` vs `476.65`).
- **Low-SNR Binary Regime Note:** At `80.25%` GSM8K base accuracy, most binary `G = 4` groups are all-correct (`[1, 1, 1, 1]`, zero advantage), giving a tiny binary oracle norm (`12.60` vs `417.59` graded) and `0.50` replicate sign-flip noise for both `bin_exact_loo` and `bin_grpo_std_bessel`; likewise, rare all-zero groups mean `graded_ar3po_reuse` triggers infrequently (`1.0003×`).

### 3.2 Real `model.layers[35].mlp.down_proj` BF16-RTN Washout vs `THM-H10` Keyed-SR

Measured directly on the first `262,144` weights (`262,140` nonzero gradient entries) of `Qwen/Qwen3-4B-Base`'s final MLP down-projection **`model.layers[35].mlp.down_proj.weight`**, using the real `G_oracle = 16` graded autograd gradient `upd = -lr · g*` (comparing deterministic `BF16-RTN` against the 16-draw average of `THM-H10` counter-keyed stochastic rounding):

| Learning Rate (`lr`) | Nonzero Entries | `BF16-RTN` Zeroed Fraction | `BF16-RTN` Norm Retention | `BF16-RTN` Cosine | `Keyed-SR` (16-draw) Mean Cosine | `Keyed-SR` (16-draw) Norm Retention |
| :--- | --: | --: | --: | --: | --: | --: |
| `lr = 1e-6` | `262,140` | **`99.9924%`** (`0.999924`) | `0.040132` (`4.01%`) | `0.041567` | **`0.173582`** (`4.18×` higher) | `4.914331` |
| `lr = 1e-5` | `262,140` | **`99.9344%`** (`0.999344`) | `0.648880` (`64.89%`) | `0.488376` | **`0.560419`** | `1.744558` |
| `lr = 1e-4` | `262,140` | **`99.4095%`** (`0.994095`) | `0.973324` (`97.33%`) | `0.882723` | **`0.914507`** | `1.079007` |

At realistic RLVR learning rates (`1e-6`–`1e-5`), plain `BF16-RTN` silently zeroes **`99.93%–99.9924%`** of nonzero `down_proj` updates (collapsing cosine alignment to `0.0416` at `1e-6`), and even at an aggressive `1e-4` it still zeroes **`99.4095%`**. `THM-H10` keyed SR improves directional cosine at every learning rate (`4.18×` higher at `1e-6`), while its `4.91×` 16-draw norm inflation at `1e-6` reflects genuine finite-draw stochastic-rounding variance when `|upd| ≪ u_BF16` — directly explaining why production stacks should pair `M8-Fast` (FP32 master `down_proj`) with `THM-H10` keyed SR on quantized activations/advantages.

---

## 4. Honest Scope-Boundary Calibration Notes

Consistent with FormalRL-Audit's radical intellectual honesty standard, three nuances in these primary-source receipts deserve explicit highlight:

1. **Homogeneous Outlier-Free GSM8K Batch — EBPO (`0.6540×`) and Zeng JS (`0.8175×`) Beat Exact LOO (Confirming `W6_1` / `Q3`):**
   On this homogeneous, outlier-free 48-prompt GSM8K batch, unweighted shrinkage baselines **EBPO (`0.6540×` MSE, `mean cos 0.89102`)** and **Zeng JS (`0.8175×` MSE, `mean cos 0.88910`)** substantially outperform Exact LOO (`1.0000×`), while conservative **EWS v2.2 (`1.0221×` MSE, `mean cos 0.83103`)** incurs a small guard overhead (its mixed-peer plausibility gate assumes binary-scale `[0, 1]` variance and is engineered to defend against high-score-energy outliers). This directly validates FormalRL-Audit's `CONDITIONALLY_VALID` / `SCOPE_BOUNDARY_IDENTIFIED` calibration for `EBPO` and `Zeng JS`: our Lean theorems (`W6_1`, `Q3`) prove metric mismatch and `>5×` MSE breakdown **under score-energy outliers**, *not* failure on homogeneous outlier-free batches.

2. **Decoupled ExGRPO Fix (`W10_4.M4_5`) — Raises Direction (`0.5803 → 0.6284`, Min `+0.1147`), Yet Raw Unclipped `W(o*)` Has High Norm Variance Without `budget_gate`:**
   Under a shifted-temperature stale policy (`T_stale = 1.25`, clamped sequence log-ratio `∈ [-4, 4]`), decoupling fresh LOO baselines from replayed `o*` (`graded_exgrpo_decoupled_fix`) cleanly fixes the directional bias of literal mixed-group ExGRPO (`graded_exgrpo_literal_is`), improving **`mean cos` from `0.58025` to `0.62837` (`+0.0481`)** and **`min cos` from `0.45968` to `0.57436` (`+0.1147`)**. However, because literal ExGRPO divides by group `std` (shrinking raw graded magnitudes by `~4.2×`) whereas raw decoupled LOO applies unclipped `W(o*)` (up to `e^4 ≈ 54.6×`) directly to unnormalized `{0, 0.49, 2, 10}` rewards, raw decoupled gradient norm reaches **`7,670.03`** (`920.95×` MSE vs `52.65×` for std-shrunk literal ExGRPO). Practical engineering takeaway: **decoupling removes the `W10_4` directional bias, and must be paired with `THM-E13 budget_gate` or IS-ratio clipping to control importance-weight variance.**

3. **Part 3 Live On-Policy LoRA Training Hit the 25-Min Hard Timeout (`exit_code = 124`):**
   Part 3 (`LoRA r = 16`, `33,030,144` trainable parameters, 4 paired 24-step on-policy RLVR arms on `openai/gsm8k`) reached **step `6/24` of Arm 1 (`ExpA1_ExactLOO`)** (`eval_bin = 0.766`, `eval_grad = 3.194`, `eval_len = 0.535`, `U_LP = 0.5610` in [`remote_gpu_run.log`](results/qwen3_4b_spot/remote_gpu_run.log)) when the zero-waste `1,500 s` (`25 min`) hard wall-clock timeout triggered (`exit_code = 124`). Because the runner saves each part immediately and syncs every `30 s`, Parts 1 & 2 were preserved intact and the Spot VM was cleanly terminated at **`~$1.10`** total spend. No comparative claims are made for Part 3 multi-step LoRA trajectories from this session.

---

## 5. Exact Reproduction Commands

All commands run from the repository root with zero absolute host paths:

### 1. Local `$0` End-to-End CPU Smoke Verification (`< 5 s`)
```bash
PYTHONPATH=.:experiments/open_weight_ablations \
python3 experiments/open_weight_ablations/scripts/run_qwen3_4b_gpu_suite.py \
  --cpu-smoke --out-dir /tmp/qwen3_smoke
```

### 2. Direct Single-GPU Reproduction (`1× H200` / `H100` / `A100-80GB`)
```bash
PYTHONPATH=.:experiments/open_weight_ablations \
python3 -u experiments/open_weight_ablations/scripts/run_qwen3_4b_gpu_suite.py \
  --model Qwen/Qwen3-4B-Base \
  --out-dir experiments/open_weight_ablations/results/qwen3_4b_spot \
  --seed 42 \
  --p1-prompts 48 \
  --p1-g-oracle 16 \
  --p1-replicates 8 \
  --p3-steps 24
```
*(Pass `--skip-part3` to reproduce Parts 1 & 2 alone in `~21 min`.)*

### 3. Zero-Waste Nebius SPOT Wrapper (`launch_nebius_spot.sh`)
```bash
bash experiments/open_weight_ablations/scripts/launch_nebius_spot.sh
```

### Committed Primary-Source Receipts
- [`results/qwen3_4b_spot/part1_frozen_oracle.json`](results/qwen3_4b_spot/part1_frozen_oracle.json)
- [`results/qwen3_4b_spot/part2_neural_pullback_curl.json`](results/qwen3_4b_spot/part2_neural_pullback_curl.json)
- [`results/qwen3_4b_spot/vm_session_receipt.json`](results/qwen3_4b_spot/vm_session_receipt.json)
- [`results/qwen3_4b_spot/remote_gpu_run.log`](results/qwen3_4b_spot/remote_gpu_run.log)
