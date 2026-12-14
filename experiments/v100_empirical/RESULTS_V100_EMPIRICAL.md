# Empirical Verification — `v1.0.0` Multi-Seed & Scientific Closure Suite

> **Scope & Verification Standard (`v1.0.0`):** This report documents the six `v1.0.0` formal and empirical closure tracks extending the `v0.8.0`/`v0.9.0` suites: `USteinNonUniformity` Theorem 4 (Lean 4.36 exact same-variance `i.i.d.` non-uniformity, zero decoupling), `G4-S0 v2` (CPU Level-0 `E[R/L]` decomposition and strictly converged optimizer-split / Hopf `D`-instability), `F5 v2` (`2`-seed real `UltraFeedback` KTO `Clamp-after-EMA`, `N = 512`), `G4-S2` (true unaveraged autoregressive sequence-sum `lm_head.weight` pullback across `4` `GSM8K` prompts), `G2-S2` (`3`-seed `N = 600` TRL overlong masking with `A1b` KL-unmasked control), and `G3-S2` (`6`-arm heterogeneous `MATH L1–5` RLVR, `n = 256`). Every number, `p`-value, confidence interval, ratio, runtime, and NaN count below is read verbatim from the committed primary JSON receipts under [`results/`](results/) and the verified Lean 4.36 specifications under [`lean/ComparatorChallenges/`](../../lean/ComparatorChallenges/).
>
> **AI Tooling Disclosure:** The Lean 4.36 proofs, Python experiment harnesses, and report text were developed with AI assistance (Gemini and Claude) and verified via Lean 4.36 `lake comparator --paranoid` (six independent kernels) plus live execution on local CPU and NVIDIA H200 SPOT instances. All claims and artifacts are owned by the project maintainer.

---

## 1. Executive Summary & Compute Accounting

### 1.1 `v1.0.0` Closure Scorecard (All 6 Tracks)

| Track | Target / Scope | Compute & Scale | Key Quantitative Result (Verbatim from Primary Receipts) | Primary Receipts / Spec |
| :-: | :--- | :--- | :--- | :--- |
| **Lean Thm 4** | [`USteinNonUniformity`](../../lean/ComparatorChallenges/USteinNonUniformity/Challenge.lean) (`same_variance_iid_plugIn_non_uniformity`) | Lean 4.36 (`lake comparator --paranoid`, 6 kernels) | Proves strict plug-in MSE excess over unshrunk `tau_K` for every `K >= 2` on 2-point `i.i.d.` law `sameVarProb K` (`q_K = 1/(8 K^3)`) with strictly matched hold-out variance `s2 = Var(X) = tau_K` (zero decoupling) for both `bHatMeanSq` and `bHatUStat`. Brings `ComparatorChallenges` to `51` exported theorems across `14` modules (`58–333` line specs / `114–1703` line proofs). | [`Challenge.lean`](../../lean/ComparatorChallenges/USteinNonUniformity/Challenge.lean) · [`Solution.lean`](../../lean/ComparatorChallenges/USteinNonUniformity/Solution.lean) |
| **G4-S0 v2** | Level-0 `E[R/L]` decomposition & converged optimizer-split / Hopf `D`-instability | Local CPU (`79.023 s`, `$0.00`, `6/6` closure checks passed) | `exact_loo_invL_potential` is strictly `LEVEL_0_EXACT` (`max curl = 1.81e-29`, `max |frob3| = 1.32e-29`, `max Delta_J_invL_KL = 0.0`). In anti-correlated Regime B2 (`G = 32`), `84.19%` of `std_grpo_per_sample_invL`'s `Delta_J_KL = 0.14438` is residual non-integrable distortion (`Delta_J_invL_KL = 0.13965`); on the 8-prompt bandit (`G = 32`), it optimizes neither `E[R]` (`Delta_J_KL = 0.28999`) nor `E[R/L]` (`Delta_J_invL_KL = 0.07418`). All `600/600` unimodal/MLP/bimodal runs converge (`grad_norm < 1e-6`); `4/4` optimizers enter persistent contact limit cycles (`G = 8, 32`); Remark 5 `DiagSPD(20, 1)` flips real negative SGD eigenvalues into an unstable Hopf complex pair (`+0.015 ± 0.12081i`, limit cycle). | [`g4_s0_v2_length_vs_contact.json`](results/cpu/g4_s0_v2_length_vs_contact.json) |
| **F5 v2** | `huggingface/trl` `KTOTrainer` `Clamp-after-EMA` on real `UltraFeedback` | `1x H200` SPOT (`775.09 s`, `1.54B` full-weight BF16 `Qwen2.5-1.5B-Instruct`, `2` seeds `s42, s43`, `N = 512`, `0` NaNs) | Non-saturated real preference accuracy (`61.33%–63.09%`, all pairwise McNemar `p >= 0.5682`). Signed `z_0` bias vs global clamped oracle drops `178.7x` (`beta = 0.1`: `+0.025556 -> +0.000143`) and `3,898.7x` (`beta = 0.5`: `+0.027291 -> +0.000007`) vs TRL (`184.6x` and `3,954.0x` vs `ema_after_clamp`). Beats both TRL and `ema_after_clamp` on microbatch (`17.25x / 1.29x`; `14.07x / 1.18x`) and step (`3.03x / 2.40x`; `2.10x / 1.47x`) innovation std. Strictly non-negative Schulman `k3` and exact full-vocab forward KL are both lowest for `clamp_after_ema` at `beta = 0.1` (`0.012081`, `0.004614`) and neutral within seed SD at `beta = 0.5`. | [`f5_v2_kto_ultrafeedback_s42_43.json`](results/gpu/f5_and_g4/f5_v2_kto_ultrafeedback_s42_43.json) |
| **G4-S2** | True unaveraged sequence-sum `lm_head.weight` pullback | `1x H200` SPOT (`86.95 s`, `Qwen2.5-1.5B-Instruct`, `4` GSM8K prompts, `3D` & `6D`, `all_invariants_passed = True`) | Replaces per-token-mean surrogates with true autoregressive sum `log p_theta(y\|x)` (`max_fd_rel_err = 3.654e-10`, `max_lenmatched_scaling_rel_err = 4.816e-11`). Across all 4 prompts (`3D` and `6D`): `exact_loo_const_len` and `binary_grpo_length_free` are `LEVEL_0_EXACT` (`<= 1.41e-11`); `binary_grpo_invL` flips from `LEVEL_0_EXACT` (`length_matched`) to non-decaying `LEVEL_2_FROBENIUS` (`variable_length`, persisting at `G -> inf`); `graded_std_grpo` and `graded_bessel_std_grpo` are `LEVEL_2_FROBENIUS` for finite `G`, decaying to `LEVEL_1_CURL` at `G -> inf`. | [`g4_s2_true_seqsum_pullback_s42.json`](results/gpu/g4_s2/g4_s2_true_seqsum_pullback_s42.json) |
| **G2-S2** | `huggingface/trl` Overlong Masking `3`-seed + `A1b` KL-unmasked control | `1x H200` SPOT (`5,166.95 s`, `3.09B` full-weight BF16 `Qwen2.5-3B-Instruct`, `3` seeds `101–103`, `5` arms, `N = 600`, `0` NaNs) | KL-masking decomposition confirms `92.8%` of excess KL (`93.2%` of total `A1` KL) is pure PG drift: `A1 = 0.1685 ± 0.0305` (`16.92x A3`), `A1b = 0.1570 ± 0.0709` (`15.77x A3`, `kl_cov = 1.0000`), `A3 = 0.0100 ± 0.0005`; `A1b` Seed 101 collapsed to `28.50%` Pass@1 at `KL = 0.2934`. On short 20-step `L_max = 512` runs, `A1` and `A2` (`42.00%`, `252/600`) edged `A3` (`38.83%`, `233/600`, `p = 0.1014` n.s.) by compressing truncation (`45.00% -> 23.00%`), while `A4` (`33.17%`, `p = 4.95e-6` vs `A1`, `56.83%` trunc) underperformed. | [`g2_s2_trl_multiseed_klcontrol_pooled.json`](results/gpu/g2_s2/g2_s2_trl_multiseed_klcontrol_pooled.json) |
| **G3-S2** | `6`-arm heterogeneous `MATH L1–5` RLVR (`MC`, `EBPO`, `Zeng`, `GAE`, `U-Stein v2`) | `1x H200` SPOT (`4,362.96 s` benchmark / `4,381.39 s` total, Dual-LoRA `Qwen2.5-3B-Instruct`, `n = 256`, `warm_val_R2 = 0.5838`, `0` NaNs) | Critic-free `mc_100` (`47.66%`, `122/256`, `p0 = 0.000912`) and `ebpo2026_criticfree_welford` (`45.31%`, `116/256`, `#1 AUC = 0.43555`, `p0 = 0.02896`) outperformed all 3 critic-based PPO arms (`ustein_v2_insample 44.14%`, `gae_095 43.36%`, `ustein_v2_strict_crossfit 43.36%`) at `23.3%–23.6%` faster step time than `U-Stein v2` (`10.4%` faster than `gae_095`) and lower matched-batch VRAM (`46,848.04 MiB` vs `47,191.61 MiB` GAE / `47,420.05 MiB` `U-Stein v2`). Within critic PPO, `U-Stein v2` cut final KL `6.47x–10.31x` vs `gae_095`. | [`g3_s2_math_hetero_rlvr_s42.json`](results/gpu/g3_s2/g3_s2_math_hetero_rlvr_s42.json) |

### 1.2 VM Session Receipt Ledger (CPU + All 6 GPU SPOT Sessions)

All GPU runs executed on Nebius SPOT `1x NVIDIA H200` instances under a `$2.50/hr` max spot cap. Per-session and aggregate cost upper bounds use strict upward cent rounding `math.ceil(elapsed_seconds * 2.50 / 3600 * 100) / 100` so every `<= $X.XX` bound holds strictly.

| VM ID / Session | Track & Tag | Seeds | Hardware / Region | Elapsed (s / min) | Exit Code | Max Cap Cost (`$2.50/hr`) | Outcome & Receipt |
| :--- | :--- | :-: | :--- | --: | :-: | --: | :--- |
| Local CPU | `G4-S0 v2` (`g4_s0_v2_length_vs_contact.py`) | `0–4` | Local CPU (`4` threads) | `79.0 s` (`1.3 m`) | `0` | `$0.00` | Complete (`6/6` checks, `600/600` converged) — [`receipt`](results/cpu/g4_s0_v2_length_vs_contact.json) |
| `formalrl-v100-f5g4-v100-105918` | `f5_and_g4` (`f5g4-v100`) | `42, 43` | `1x H200` / `us-central1` | `1,011 s` (`16.9 m`) | `1` | `<= $0.71` | Partial: `F5 v2` completed cleanly (`775.09 s`, `16/16` arms, `0` NaNs); `G4-S2` exited and was rerun cleanly on `g4s2-v100` — [`vm_receipt`](results/gpu/f5_and_g4/vm_session_receipt_formalrl-v100-f5g4-v100-105918.json) |
| `formalrl-v100-g2s2-v100-105923` | `g2_s2` (`g2s2-v100`) | `101–103` | `1x H200` / `us-central1` | `676 s` (`11.3 m`) | `255` | `<= $0.47` | Spot preemption in `us-central1`; relaunched cleanly in `eu-north1` (`g2s2-eun1`) — [`vm_receipt`](results/gpu/g2_s2/vm_session_receipt_formalrl-v100-g2s2-v100-105923.json) |
| `formalrl-v100-g3s2-v100-105928` | `g3_s2` (`g3s2-v100`) | `42` | `1x H200` / `us-central1` | `672 s` (`11.2 m`) | `255` | `<= $0.47` | Spot preemption in `us-central1`; relaunched cleanly in `eu-west1` (`g3s2-euw1`) — [`vm_receipt`](results/gpu/g3_s2/vm_session_receipt_formalrl-v100-g3s2-v100-105928.json) |
| `formalrl-v100-g4s2-v100-111637` | `g4_s2` (`g4s2-v100`) | `42` | `1x H200` / `us-central1` | `243 s` (`4.1 m`) | `0` | `<= $0.17` | Complete (`86.95 s`, `4` GSM8K prompts, `3D` & `6D`, `all_invariants_passed = True`) — [`vm_receipt`](results/gpu/g4_s2/vm_session_receipt_formalrl-v100-g4s2-v100-111637.json) |
| `formalrl-v100-g3s2-euw1-111121` | `g3_s2` (`g3s2-euw1`) | `42` | `1x H200` / `eu-west1` | `4,561 s` (`76.0 m`) | `0` | `<= $3.17` | Complete (`4,381.39 s` script, `6/6` arms, `0` NaNs) — [`vm_receipt`](results/gpu/g3_s2/vm_session_receipt_formalrl-v100-g3s2-euw1-111121.json) |
| `formalrl-v100-g2s2-eun1-111116` | `g2_s2` (`g2s2-eun1`) | `101–103` | `1x H200` / `eu-north1` | `5,331 s` (`88.9 m`) | `0` | `<= $3.71` | Complete (`5,166.95 s` script, `3` seeds x `5` arms = `15/15`, `0` NaNs) — [`vm_receipt`](results/gpu/g2_s2/vm_session_receipt_formalrl-v100-g2s2-eun1-111116.json) |
| **Total GPU (`6` receipted sessions)** | **`v1.0.0` GPU Suite** | — | **`1x H200` SPOT** | **`12,494 s` (`208.2 m` / `3.47 h`)** | — | **`<= $8.68`** *(sum of rounded caps: `$8.70`)* | **`0` NaN steps across all `37` completed GPU training arms (`16` `F5 v2` + `15` `G2-S2` + `6` `G3-S2`) and all `G4-S2` autograd probes** |

### 1.3 Benchmark Hygiene & Hopper Numerical Invariants

- **Zero NaNs across all completed GPU arms:** Every `v1.0.0` GPU script disables cuDNN SDPA (`torch.backends.cuda.enable_cudnn_sdp(False)`), enforces `seq_len % 128 != 64` (guarding upstream Hopper SDPA backward bug `pytorch/pytorch#196678`), and uses explicit right-padding with explicit `position_ids`.
- **Verified zero train/eval leakage:** `F5 v2` verifies `train_eval_prompt_overlap = 0` and `train_full_test_split_overlap = 0` on `HuggingFaceH4/ultrafeedback_binarized`; `G2-S2` verifies `train_eval_overlap_removed = 0` and `verified_zero_math500_in_train = True` across all `500` `MATH-500` items; `G3-S2` verifies `0` ID and text overlaps across all six pairs of `(ws_train, ws_val, rl_train, eval)` plus `0` overlap against all `500` `MATH-500` items.

---

## 2. Lean 4.36 Closure — `USteinNonUniformity` Theorem 4 (Same-Variance `i.i.d.`)

- **Spec & Proof:** [`lean/ComparatorChallenges/USteinNonUniformity/Challenge.lean`](../../lean/ComparatorChallenges/USteinNonUniformity/Challenge.lean) (`333` lines, `4` exported theorems) and [`Solution.lean`](../../lean/ComparatorChallenges/USteinNonUniformity/Solution.lean) (`1,271` lines), verified via `lake comparator --paranoid` across six independent Lean kernels (`0 sorry`, standard axioms `{propext, Classical.choice, Quot.sound}` only). Across all `14` `ComparatorChallenges` modules, exported theorems increase from `50` to `51` (`58–333` line `Challenge.lean` specs / `114–1703` line `Solution.lean` proofs).
- **What Theorem 4 closes:** In `v0.9.0`, `e2_b7_finite_sample_nonuniformity_refutation` (Theorem 2(ii)) decoupled hold-out variance `s2 < 9 * (1/4)^K` from the fixed shard variance `Var(cexX) = 3` for arbitrary `K >= 2` (whereas Theorem 2(i) matched `s2 = Var(cexX) = 3` only at `K = 2`). Theorem 4 (`same_variance_iid_plugIn_non_uniformity`) eliminates this decoupling for every `K >= 2`:
  - Define the 2-point `i.i.d.` law `sameVarProb K` on `Bool` with tail probability `q_K = 1 / (8 K^3)` and shard value `X = 1` w.p. `1 - q_K` and `X = -(K - 1)` w.p. `q_K`.
  - Exact single-shard mean `mu_K = 1 - K q_K > 0`, squared signal `B_K = mu_K^2`, and matched variance `tau_K = Var(X) = K^2 q_K (1 - q_K) > 0`.
  - The independent hold-out shard `Y ~ sameVarX K` has identical law and variance `s2 = tau_K` (zero decoupling).
  - For every `K >= 2`, `bHatUStat K` agrees pointwise with `uStat cexM (sameVarX K)`, is strictly unbiased for `B_K`, and both standard plug-in shrinkage estimators—sample-mean-squared `bHatMeanSq K` and unbiased cross-shard U-statistic `bHatUStat K`—incur strictly larger expected MSE than the unshrunk hold-out baseline: `tau_K < expectedPlugInRiskMeanSq K` and `tau_K < expectedPlugInRiskUStat K`.
- **Scope boundary retained:** Theorem 3 (`X3`) and Theorem 4 continue to model shrinking an independent hold-out estimator toward `0` (orthogonal-innovation baseline); deployed `U-Stein RL v2` blends correlated estimators with estimated cross-covariance, EMA smoothing, and `z`-gates.

---

## 3. Track `G2-S2` — 3-Seed `N = 600` TRL Overlong Masking & `A1b` KL-Unmasked Control

- **Receipts:** [`results/gpu/g2_s2/g2_s2_trl_multiseed_klcontrol_pooled.json`](results/gpu/g2_s2/g2_s2_trl_multiseed_klcontrol_pooled.json) (aggregating [`s101`](results/gpu/g2_s2/g2_s2_trl_multiseed_klcontrol_s101.json), [`s102`](results/gpu/g2_s2/g2_s2_trl_multiseed_klcontrol_s102.json), and [`s103`](results/gpu/g2_s2/g2_s2_trl_multiseed_klcontrol_s103.json); `5,166.95 s`, peak `90.42 GiB`, `0` NaNs across `15/15` arms).
- **Setup:** Full-weight BF16 `Qwen/Qwen2.5-3B-Instruct` (`3,085,938,688` params) + FP32 master AdamW, TRL default `scale_rewards = "group"` (`ddof = 1`, `std + 1e-4`), `loss_type = "dr_grpo"`, token normalizer `1 / (32 * 512)`, `G = 8`, `4` prompts/step, `20` steps (`640` rollouts/arm/seed), `L_max = 512`, `L_cache = 128`, `sop_c = 1.0`, `lr = 3e-6`, `beta_kl = 0.01`, `grad_clip = 1.0`. Train: `MATH-lighteval:train L3–5` (`5,584` pool, `0` overlap with `MATH-500`); eval: `MATH-500:test L3–5` stratified (`n = 200` greedy/seed -> `N = 600` pooled; `L3 = 57`, `L4 = 70`, `L5 = 73`). Step-0 baseline: `Pass@1 = 27.00%` (`L3: 38.60%`, `L4: 34.29%`, `L5: 10.96%`), `trunc_rate = 67.00%`, `mean_len = 467.79` tok.
- **Unit assertions verified:** `trl_group_adv_max_err = 0.0`, `a1b_autograd_decomp_max_err = 0.0`, `a1b_pg_mask_matches_a1 = True`, `a1b_kl_mask_matches_a3_all_ones = True`, `drop_zero_sum_residual = 2.78e-17`.

### 3.1 Per-Seed (`101, 102, 103`) and Pooled (`N = 600`) Results Across All 5 Arms

| Seed / Scope | Arm | Step-10 Pass@1 | Step-20 Pass@1 (`Delta`) | Eval Trunc | Eval Mean Len | Eval Final KL | Train Trunc | PG / KL Cov | Pos-Fail Grp | `adv_surv_net` (`all_net`) | Mean Grad Norm |
| :--- | :--- | --: | --: | --: | --: | --: | --: | :-: | --: | --: | --: |
| **Seed 101** | `A1_keep_plus_sop` | `38.50%` | `43.50%` (`+16.50 pp`) | `22.00%` | `356.76` | `0.185245` | `38.91%` | `0.61 / 0.61` | `43.75%` | `+0.3221` (`+0.1968`) | `1.0396` |
| **Seed 101** | `A1b_keep_plus_sop_kl_unmasked` | `39.50%` | `28.50%` (`+1.50 pp`) | `8.50%` | `294.76` | `0.293375` | `37.66%` | `0.62 / 1.00` | `48.75%` | `+0.3173` (`+0.1978`) | `1.0739` |
| **Seed 101** | `A2_keep_only` | `33.00%` | `42.50%` (`+15.50 pp`) | `36.00%` | `404.67` | `0.083710` | `54.69%` | `0.45 / 0.45` | `0.00%` | `+0.2247` (`+0.1018`) | `0.6900` |
| **Seed 101** | `A3_unmasked_plus_sop` | `29.50%` | `38.00%` (`+11.00 pp`) | `47.00%` | `421.28` | `0.009021` | `58.44%` | `1.00 / 1.00` | `21.25%` | `+0.4473` (`0.0000`) | `0.8035` |
| **Seed 101** | `A4_drop_from_mean_plus_sop` | `28.50%` | `29.50%` (`+2.50 pp`) | `61.50%` | `453.47` | `0.003203` | `67.19%` | `0.31 / 0.31` | `6.25%` | `0.0000` (`0.0000`) | `0.3935` |
| **Seed 102** | `A1_keep_plus_sop` | `32.00%` | `42.00%` (`+15.00 pp`) | `28.50%` | `351.40` | `0.109391` | `52.97%` | `0.47 / 0.47` | `18.75%` | `+0.3051` (`+0.1435`) | `0.6730` |
| **Seed 102** | `A1b_keep_plus_sop_kl_unmasked` | `32.00%` | `42.50%` (`+15.50 pp`) | `17.00%` | `302.43` | `0.122335` | `47.97%` | `0.52 / 1.00` | `17.50%` | `+0.2070` (`+0.1077`) | `0.7586` |
| **Seed 102** | `A2_keep_only` | `31.50%` | `38.50%` (`+11.50 pp`) | `45.00%` | `420.00` | `0.094312` | `64.38%` | `0.36 / 0.36` | `0.00%` | `+0.2834` (`+0.1010`) | `0.4913` |
| **Seed 102** | `A3_unmasked_plus_sop` | `33.50%` | `41.50%` (`+14.50 pp`) | `45.50%` | `419.74` | `0.010308` | `55.00%` | `1.00 / 1.00` | `11.25%` | `+0.3113` (`0.0000`) | `0.6362` |
| **Seed 102** | `A4_drop_from_mean_plus_sop` | `28.50%` | `35.50%` (`+8.50 pp`) | `53.00%` | `439.85` | `0.006606` | `61.56%` | `0.37 / 0.37` | `3.75%` | `0.0000` (`0.0000`) | `0.3948` |
| **Seed 103** | `A1_keep_plus_sop` | `39.50%` | `40.50%` (`+13.50 pp`) | `18.50%` | `334.15` | `0.210801` | `43.91%` | `0.56 / 0.56` | `42.50%` | `+0.3570` (`+0.2002`) | `1.0600` |
| **Seed 103** | `A1b_keep_plus_sop_kl_unmasked` | `37.50%` | `42.00%` (`+15.00 pp`) | `39.50%` | `394.99` | `0.055256` | `48.13%` | `0.52 / 1.00` | `38.75%` | `+0.3634` (`+0.1885`) | `0.8513` |
| **Seed 103** | `A2_keep_only` | `31.00%` | `45.00%` (`+18.00 pp`) | `34.50%` | `392.49` | `0.104918` | `54.06%` | `0.46 / 0.46` | `0.00%` | `+0.2226` (`+0.1022`) | `0.5907` |
| **Seed 103** | `A3_unmasked_plus_sop` | `34.50%` | `37.00%` (`+10.00 pp`) | `42.50%` | `410.11` | `0.010540` | `57.50%` | `1.00 / 1.00` | `20.00%` | `+0.3594` (`0.0000`) | `0.6761` |
| **Seed 103** | `A4_drop_from_mean_plus_sop` | `29.50%` | `34.50%` (`+7.50 pp`) | `56.00%` | `445.10` | `0.003734` | `60.94%` | `0.37 / 0.37` | `3.75%` | `0.0000` (`0.0000`) | `0.3749` |
| **Pooled (`N=600`)** | **`A1_keep_plus_sop`** | — | **`42.00%`** (`252/600`, SE `0.87 pp`) | `23.00%` (`138/600`) | `347.44 ± 6.82` | `0.1685 ± 0.0305` | `45.26%` | `0.55 / 0.55` | `35.00%` | `+0.3281` (`+0.1802`) | `0.9242` |
| **Pooled (`N=600`)** | **`A1b_keep_plus_sop_kl_unmasked`** | — | **`37.67%`** (`226/600`, SE `4.59 pp`) | `21.67%` (`130/600`) | `330.73 ± 32.21` | `0.1570 ± 0.0709` | `44.58%` | `0.55 / 1.00` | `35.00%` | `+0.2959` (`+0.1647`) | `0.8946` |
| **Pooled (`N=600`)** | **`A2_keep_only`** | — | **`42.00%`** (`252/600`, SE `1.89 pp`) | `38.50%` (`231/600`) | `405.72 ± 7.96` | `0.0943 ± 0.0061` | `57.71%` | `0.42 / 0.42` | `0.00%` | `+0.2436` (`+0.1017`) | `0.5907` |
| **Pooled (`N=600`)** | **`A3_unmasked_plus_sop`** | — | **`38.83%`** (`233/600`, SE `1.36 pp`) | `45.00%` (`270/600`) | `417.04 ± 3.50` | `0.0100 ± 0.0005` | `56.98%` | `1.00 / 1.00` | `17.50%` | `+0.3727` (`0.0000`) | `0.7053` |
| **Pooled (`N=600`)** | **`A4_drop_from_mean_plus_sop`** | — | **`33.17%`** (`199/600`, SE `1.86 pp`) | `56.83%` (`341/600`) | `446.14 ± 3.97` | `0.0045 ± 0.0011` | `63.23%` | `0.35 / 0.35` | `4.58%` | `0.0000` (`0.0000`) | `0.3877` |

*(Pooled `±` values report across-seed standard error `SE` over `3` seeds; exact across-seed `SD` for eval final KL is `0.0527` [`A1`], `0.1228` [`A1b`], `0.0106` [`A2`], `0.0008` [`A3`], `0.0018` [`A4`].)*

### 3.2 Pooled Pairwise Statistical Tests (`N = 600` Pairs, 10,000 Bootstrap Resamples)

| Comparison (`hi` vs `lo`) | Pass@1 Delta (`n10 / n01`) | Pass@1 McNemar `p` | Pass@1 Paired 95% CI | Pass@1 Item-Clustered 95% CI | Trunc Delta (`McNemar p`) | Len Delta (Paired 95% CI) | Eval KL Delta (`Mean ± SE`) |
| :--- | --: | --: | --: | --: | --: | --: | --: |
| `A3` vs `A1` | `-3.17 pp` (`51 / 70`) | `0.1014` | `[-6.67, +0.50] pp` | `[-7.17, +0.83] pp` | `+22.00 pp` (`6.70e-30`) | `+69.60` (`[+62.15, +76.88]`) | `-0.1585 ± 0.0305` |
| `A3` vs `A1b` | `+1.17 pp` (`70 / 63`) | `0.6030` | `[-2.50, +5.00] pp` | `[-2.83, +5.33] pp` | `+23.33 pp` (`3.51e-27`) | `+86.31` (`[+78.02, +94.93]`) | `-0.1470 ± 0.0714` |
| `A1b` vs `A1` | `-4.33 pp` (`62 / 88`) | `0.0409` | `[-8.17, -0.33] pp` | `[-8.00, -0.67] pp` | `-1.33 pp` (`0.5425`) | `-16.71` (`[-25.21, -8.18]`) | `-0.0115 ± 0.0771` |
| `A3` vs `A2` | `-3.17 pp` (`48 / 67`) | `0.0928` | `[-6.67, +0.33] pp` | `[-7.00, +0.50] pp` | `+6.50 pp` (`2.72e-4`) | `+11.32` (`[+4.97, +17.91]`) | `-0.0844 ± 0.0057` |
| `A4` vs `A1` | `-8.83 pp` (`40 / 93`) | `4.95e-6` | `[-12.50, -5.17] pp` | `[-13.00, -4.67] pp` | `+33.83 pp` (`3.70e-57`) | `+98.70` (`[+90.85, +106.72]`) | `-0.1640 ± 0.0314` |
| `A4` vs `A2` | `-8.83 pp` (`35 / 88`) | `1.94e-6` | `[-12.33, -5.33] pp` | `[-12.83, -5.00] pp` | `+18.33 pp` (`5.99e-21`) | `+40.42` (`[+33.52, +47.13]`) | `-0.0898 ± 0.0061` |
| `A4` vs `A3` | `-5.67 pp` (`30 / 64`) | `5.88e-4` | `[-8.83, -2.50] pp` | `[-9.17, -2.33] pp` | `+11.83 pp` (`6.93e-14`) | `+29.10` (`[+23.88, +34.26]`) | `-0.0054 ± 0.0009` |
| `A4` vs `A1b` | `-4.50 pp` (`50 / 77`) | `0.0207` | `[-8.17, -0.83] pp` | `[-8.67, -0.33] pp` | `+35.17 pp` (`2.43e-56`) | `+115.41` (`[+107.13, +123.96]`) | `-0.1525 ± 0.0713` |
| `A1` vs `A2` | `0.00 pp` (`65 / 65`) | `1.0000` | `[-3.83, +3.83] pp` | `[-3.67, +3.83] pp` | `-15.50 pp` (`6.09e-17`) | `-58.28` (`[-65.21, -51.36]`) | `+0.0742 ± 0.0296` |

### 3.3 Causal KL-Masking Decomposition & Short-Horizon Tradeoff Disclosure

1. **KL blowup is `92.8%` pure policy-gradient drift, not KL-masking removal:** Restoring `kl_cov = 1.0000` on truncated sequences in `A1b` (`mean eval KL = 0.1570 ± 0.0709`, `15.77x` `A3`'s `0.009956 ± 0.000472`) leaves `92.8%` of the excess KL `(A1b - A3) / (A1 - A3) = 0.1470 / 0.1585` (`93.2%` of total `A1` KL `0.1570 / 0.1685`; `A1 / A3 = 16.92x`, `A1 / A1b = 1.073x`) intact. On Seed 101, `A1b` still underwent severe instability, collapsing from `39.50%` (step 10) to `28.50%` (step 20) at `KL = 0.293375`, `8.50%` trunc, and `294.76` mean tokens (driving the `-4.33 pp` `A1b` vs `A1` difference; Seeds 102 and 103 were `+0.50 pp` and `+1.50 pp`). Pooled `all_net` amplification `A1 / A2` is `1.771x` (`+0.1802` vs `+0.1017`).
2. **Short-horizon compression tradeoff (transparent scope disclosure):** Unlike `48`-step `F3` (where `A1`/`A4`/`A5` collapsed to `0.00%–0.78%`) and `24`-step `G2-S1 s43` (where `A3` led `A1` by `+8.59 pp`), on these short `20`-step `L_max = 512` `Qwen2.5-3B` runs (`67.00%` initial truncation), `A1` and `A2` (`42.00%`, `252/600`) slightly edged `A3` (`38.83%`, `233/600`, `-3.17 pp`, exact McNemar `p = 0.1014`, non-significant; both paired and item-clustered 95% CIs cross zero) because `KEEP`'s positive surviving-mass shift rapidly compressed eval truncation (`45.00% -> 23.00%`, `-69.60` tok) at the expense of `16.92x` higher KL drift (`0.1685` vs `0.0100`). Meanwhile, `A4` (`DROP + SOP`) underperformed all arms (`33.17%`, `p = 4.95e-6` vs `A1`, `p = 5.88e-4` vs `A3`) with `56.83%` eval truncation (`63.23%` train truncation), because dropping single-survivor groups reduced effective gradient norm (`0.3877` vs `0.7053` `A3` / `0.9242` `A1`).

---

## 4. Track `G3-S2` — 6-Arm Heterogeneous `MATH L1–5` RLVR (`Qwen2.5-3B` Dual-LoRA)

- **Receipt:** [`results/gpu/g3_s2/g3_s2_math_hetero_rlvr_s42.json`](results/gpu/g3_s2/g3_s2_math_hetero_rlvr_s42.json) (`4,362.96 s` benchmark / `4,381.39 s` total script wall time, `0` NaNs across `6/6` arms).
- **Setup:** Dual-LoRA `Qwen/Qwen2.5-3B-Instruct` (`r = 16`, `alpha = 32`, `actor = 29,933,568` params; `critic = 29,935,617` params physically detached from GPU for the three critic-free arms `mc_100`, `zeng2025_criticfree_js`, `ebpo2026_criticfree_welford`). Heterogeneous `MATH-lighteval:train L1–5` (`ws_train = 48`, `ws_val = 16`, `rl_train = 160`; `0` pairwise ID/text overlaps across all splits and `0` overlap with all `500` `MATH-500` items); stratified `MATH-500:test L1–5` eval (`n = 256` greedy: `L1 = 22`, `L2 = 46`, `L3 = 54`, `L4 = 65`, `L5 = 69`). RL hyperparameters: `seed = 42`, `20` steps, `batch_prompts = 8`, `G = 8`, `K = 8` shards, `mu = 4`, `L_max = 512`, `beta_kl = 0.01`, `gae_lam = 0.95`, `critic_target_lam = 1.0`, `lr_actor = 1e-5`, `lr_critic = 5e-5`.
- **Warm-start & unit verification:** `36`-step critic warm-start (`224.19 s`, best checkpoint at step 24) achieved `warm_train_R2 = 0.6303` (`0.63032`) and held-out **`warm_val_R2 = 0.5838`** (`0.58376`). Unit assertions passed (`crossfit_fold_isolation_max_diff = 0.0`, `zeng_formula_max_err = 0.0`, `ebpo_formula_max_err = 0.0`, `critic_free_detachment_verified = True`). Step-0 baseline: `40.625%` (`104/256`, `L1: 81.82%`, `L2: 71.74%`, `L3: 61.11%`, `L4: 24.62%`, `L5: 5.80%`), `mean_len = 432.08`, `trunc = 51.17%`.

### 4.1 Matched-Batch VRAM Probe (Identical Batch, `1x NVIDIA H200`)

| Probe Arm | Critic Params on GPU | Matched-Batch Peak VRAM | Delta vs `mc_100` | Delta vs `gae_095` | Persistent Controller VRAM |
| :--- | --: | --: | --: | --: | --: |
| `mc_100` *(critic-free)* | `0.00 MiB` | `46,848.04 MiB` | `0.00 MiB` | `-343.57 MiB` | `0.00 MiB` |
| `gae_095` *(critic attached)* | `114.20 MiB` | `47,191.61 MiB` | `+343.57 MiB` | `0.00 MiB` | `0.00 MiB` |
| `ustein_v2_insample` | `114.20 MiB` | `47,420.05 MiB` | `+572.01 MiB` | `+228.44 MiB` | `0.00 MiB` *(AdamW `exp_avg_sq` reused)* |
| `ustein_v2_strict_crossfit` | `114.20 MiB` | `47,420.05 MiB` | `+572.01 MiB` | `+228.44 MiB` | `0.00 MiB` *(AdamW `exp_avg_sq` reused)* |

### 4.2 All 6 Arms Performance, KL & Wall-Clock Breakdown (`n = 256`, Single Seed `42`)

| Arm | Critic | Step-10 Pass@1 | Step-20 Pass@1 (`n/256`, `Delta`) | `vs Step-0` McNemar `p` (`95% CI`) | Eval AUC | Final KL (`Mean KL`) | Eval Len (`Trunc`) | Mean Step Time (`vs GAE` / `vs MC`) | Total Arm Wall |
| :--- | :-: | --: | --: | --: | --: | --: | --: | --: | --: |
| **`mc_100`** | No | `42.19%` | **`47.66%`** (`122/256`, `+7.03 pp`) | **`0.000912`** (`[+3.12, +10.94] pp`) | `0.43164` | `0.00671` (`0.00221`) | `401.06` (`41.80%`) | `26.370 s` (`-10.4%` / `0.0%`) | `614.45 s` |
| **`ebpo2026_criticfree_welford`** | No | `44.14%` | **`45.31%`** (`116/256`, `+4.69 pp`) | **`0.02896`** (`[+0.78, +8.59] pp`) | **`0.43555`** | `0.00121` (`0.00098`) | `416.92` (`44.92%`) | `26.349 s` (`-10.4%` / `-0.1%`) | `615.72 s` |
| `ustein_v2_insample` | Yes | `39.84%` | `44.14%` (`113/256`, `+3.52 pp`) | `0.04904` (`[+0.39, +6.64] pp`) | `0.41113` | **`0.00101`** (`0.00047`) | `417.12` (`45.70%`) | `34.474 s` (`+17.2%` / `+30.7%`) | `779.34 s` |
| `zeng2025_criticfree_js` | No | `42.58%` | `43.75%` (`112/256`, `+3.12 pp`) | `0.1849` (`[-0.78, +7.42] pp`) | `0.42383` | `0.00173` (`0.00058`) | `411.57` (`46.09%`) | `25.844 s` (`-12.1%` / `-2.0%`) | `602.50 s` |
| `gae_095` | Yes | `39.45%` | `43.36%` (`111/256`, `+2.73 pp`) | `0.2295` (`[-1.17, +6.64] pp`) | `0.40723` | `0.01041` (`0.00379`) | `407.23` (`44.92%`) | `29.417 s` (`0.0%` / `+11.6%`) | `676.17 s` |
| `ustein_v2_strict_crossfit` | Yes | `42.19%` | `43.36%` (`111/256`, `+2.73 pp`) | `0.1671` (`[-0.78, +6.25] pp`) | `0.42090` | **`0.00161`** (`0.00081`) | `420.11` (`44.92%`) | `34.389 s` (`+16.9%` / `+30.4%`) | `777.15 s` |

*(Additional arm diagnostics: `ebpo2026` `mean_ebpo_shrink = 0.0513`, `mean_ebpo_tau2_between = 0.138431`; `zeng2025` `mean_zeng_w_js = 0.8755`, `mean_zeng_shrink_to_glob = 0.1246`; `ustein_v2_insample` `mean (w_e, w_l) = (0.7650, 0.8985)`, `tail_critic_R2 = 0.4199`, `ctrl_share = 12.82%`; `ustein_v2_strict_crossfit` `mean (w_e, w_l) = (0.8621, 0.9488)`, `tail_critic_R2 = 0.4537`, `ctrl_share = 12.76%`; `gae_095` `tail_critic_R2 = 0.4323`.)*

### 4.3 Pairwise Final Exact McNemar & 95% Bootstrap CIs (All 15 Pairs, `n = 256`)

| Pair (`A` vs `B`) | `Acc A` vs `Acc B` | `Delta (A - B)` | `n10 / n01` | Exact McNemar `p` | Paired Bootstrap 95% CI |
| :--- | --: | --: | :-: | --: | --: |
| `mc_100` vs `ustein_v2_strict_crossfit` | `47.66%` vs `43.36%` | `+4.30 pp` | `18 / 7` | **`0.0433`** | **`[+0.78, +8.20] pp`** |
| `mc_100` vs `zeng2025_criticfree_js` | `47.66%` vs `43.75%` | `+3.91 pp` | `16 / 6` | `0.0525` | **`[+0.39, +7.42] pp`** |
| `mc_100` vs `gae_095` | `47.66%` vs `43.36%` | `+4.30 pp` | `20 / 9` | `0.0614` | **`[+0.39, +8.59] pp`** |
| `mc_100` vs `ustein_v2_insample` | `47.66%` vs `44.14%` | `+3.52 pp` | `15 / 6` | `0.0784` | `[0.00, +7.03] pp` |
| `mc_100` vs `ebpo2026_criticfree_welford` | `47.66%` vs `45.31%` | `+2.34 pp` | `11 / 5` | `0.2101` | `[-0.78, +5.47] pp` |
| `ebpo2026` vs `gae_095` | `45.31%` vs `43.36%` | `+1.95 pp` | `13 / 8` | `0.3833` | `[-1.56, +5.47] pp` |
| `ebpo2026` vs `ustein_v2_strict_crossfit` | `45.31%` vs `43.36%` | `+1.95 pp` | `14 / 9` | `0.4049` | `[-1.56, +5.47] pp` |
| `ebpo2026` vs `zeng2025_criticfree_js` | `45.31%` vs `43.75%` | `+1.56 pp` | `12 / 8` | `0.5034` | `[-1.95, +5.08] pp` |
| `ebpo2026` vs `ustein_v2_insample` | `45.31%` vs `44.14%` | `+1.17 pp` | `10 / 7` | `0.6291` | `[-1.95, +4.30] pp` |
| `ustein_v2_insample` vs `ustein_v2_strict_crossfit` | `44.14%` vs `43.36%` | `+0.78 pp` | `9 / 7` | `0.8036` | `[-2.34, +3.91] pp` |
| `ustein_v2_insample` vs `gae_095` | `44.14%` vs `43.36%` | `+0.78 pp` | `12 / 10` | `0.8318` | `[-2.73, +4.30] pp` |
| `zeng2025` vs `gae_095` | `43.75%` vs `43.36%` | `+0.39 pp` | `15 / 14` | `1.0000` | `[-3.91, +4.69] pp` |
| `zeng2025` vs `ustein_v2_insample` | `43.75%` vs `44.14%` | `-0.39 pp` | `12 / 13` | `1.0000` | `[-4.30, +3.52] pp` |
| `zeng2025` vs `ustein_v2_strict_crossfit` | `43.75%` vs `43.36%` | `+0.39 pp` | `17 / 16` | `1.0000` | `[-3.91, +4.69] pp` |
| `gae_095` vs `ustein_v2_strict_crossfit` | `43.36%` vs `43.36%` | `0.00 pp` | `12 / 12` | `1.0000` | `[-3.91, +3.91] pp` |

### 4.4 Primary Scientific Finding & Scope Disclosure (`G3-S2`)

1. **Critic-free baselines beat actor-critic PPO on terminal-reward heterogeneous `MATH L1–5` RLVR:** Even with a warm-started critic (`warm_val_R2 = 0.5838`), critic-free `mc_100` (`47.66%`, `p0 = 0.000912`) and `ebpo2026_criticfree_welford` (`45.31%`, `#1 AUC = 0.43555`, `p0 = 0.02896`) exceeded all three actor-critic PPO arms (`ustein_v2_insample 44.14%`, `gae_095 43.36%`, `ustein_v2_strict_crossfit 43.36%`) while running `23.3%–23.6%` faster per step than `U-Stein v2` (`26.35–26.37 s` vs `34.39–34.47 s`, `~23%–24%` faster; `10.4%` faster than `gae_095`) and saving `343.6–572.0 MiB` matched-batch VRAM. `mc_100` significantly beats `ustein_v2_strict_crossfit` (`p = 0.0433`, CI `[+0.78, +8.20] pp`) and shows borderline advantages with non-zero bootstrap CIs over `gae_095` (`p = 0.0614`) and `zeng2025` (`p = 0.0525`).
2. **Within critic-based PPO:** `U-Stein v2` cuts final KL `10.31x` (`ustein_v2_insample 0.00101`) and `6.47x` (`ustein_v2_strict_crossfit 0.00161`) relative to `gae_095` (`0.01041`; mean KL `8.06x` and `4.68x` lower), at `+16.9%–17.2%` step-time overhead vs `gae_095` and statistically indistinguishable final accuracy (`p = 0.8318` and `p = 1.0000`). `U-Stein v2` retains its primary regime advantage on dense-reward / high-variance critic MDPs (`G3-S0` `HighVarDense-T128`) rather than sparse terminal-reward math RLVR where a learned value network adds bias and compute without outperforming critic-free `MC` / `EBPO`.
3. **Single-seed scope:** `G3-S2` is a single-seed (`seed = 42`, `n = 256`) evaluation; cross-arm differences below `~3 pp` remain within single-seed noise.

---

## 5. Track `F5 v2` — Real UltraFeedback KTO `Clamp-after-EMA` (`2` Seeds, `N = 512`)

- **Receipt:** [`results/gpu/f5_and_g4/f5_v2_kto_ultrafeedback_s42_43.json`](results/gpu/f5_and_g4/f5_v2_kto_ultrafeedback_s42_43.json) (`775.09 s`, `0` NaNs across all `16` arms = `2` seeds x `2` betas x `4` arms).
- **Setup:** Full-weight BF16 `Qwen/Qwen2.5-1.5B-Instruct` (`1,543,714,304` params) + FP32 master AdamW, `HuggingFaceH4/ultrafeedback_binarized` (`1,536` strictly disjoint-prompt unpaired `train_prefs` examples = `768` desirable + `768` undesirable per seed; `256` paired `test_prefs` per seed -> `N = 512` pooled; `0` train/eval overlap; `max_len = 384`, `micro_bs = 4`, `grad_accum = 16`, `effective_batch_size = 64`, `24` steps, `lr = 1e-6`, `ema_gamma = 0.9`, `beta in {0.1, 0.5}`). Step-0 baseline (both seeds): `pref_acc_raw = 57.81%`, `pref_acc_lennorm = 60.94%`, `KL = 0.0`.
- **Unit assertions verified:** `zero_item_syncs_ast_verified = True`, non-finite immunity verified (`nan`, `-inf`, `+inf`), stationary bias `+0.30623` (TRL) / `+0.30660` (EMA-after) -> `+0.02283` (Clamp-after), innovation std `0.64385 -> 0.06396` (`10.07x` cut).

### 5.1 Cross-Seed (`s42, s43`, Pooled `N = 512`) Summary Across Both Betas

| `beta` | Arm | Microbatch `z_0` Innov. Std | Step `z_0` Innov. Std | Signed Bias vs Global Clamped `z_0` | Abs Bias vs Global Clamped `z_0` | Implicit Pref Acc (`95% CI`) | Raw / LenNorm Acc | Pref Margin | Schulman `k3` Tok KL (`Seq KL`) | Exact Forward Tok KL (`Seq KL`) |
| :-: | :--- | --: | --: | --: | --: | --: | --: | --: | --: | --: |
| `0.1` | `trl_microbatch_clamp` | `0.085866 ± 0.014170` | `0.024254 ± 0.006442` | `+0.025556 ± 0.002017` | `0.032106 ± 0.003528` | `61.33%` (`[57.03, 65.23]%`) | `58.59% / 62.11%` | `0.8827 ± 0.1009` | `0.012872` (`1.1026`) | `0.004710` (`0.4035`) |
| `0.1` | `ema_after_clamp` | `0.006446 ± 0.000581` | `0.019235 ± 0.004680` | `+0.026402 ± 0.003894` | `0.028828 ± 0.001414` | `62.11%` (`[58.00, 66.21]%`) | `58.40% / 61.91%` | `0.9132 ± 0.1137` | `0.013065` (`1.1192`) | `0.004851` (`0.4156`) |
| `0.1` | **`clamp_after_ema`** | **`0.004978 ± 0.002313`** | **`0.008016 ± 0.004717`** | **`+0.000143 ± 0.000325`** | **`0.002835 ± 0.001480`** | `61.91%` (`[57.62, 65.82]%`) | `58.79% / 62.30%` | `0.8467 ± 0.0521` | **`0.012081`** (`1.0348`) | **`0.004614`** (`0.3952`) |
| `0.1` | `global_batch_oracle` *(ref)* | `0.004249 ± 0.002290` | `0.017707 ± 0.009543` | `0.000000 ± 0.000000` | `0.000000 ± 0.000000` | `61.72%` (`[57.42, 65.62]%`) | `58.40% / 61.91%` | `0.8973 ± 0.0397` | `0.012193` (`1.0444`) | `0.004733` (`0.4054`) |
| `0.5` | `trl_microbatch_clamp` | `0.085289 ± 0.002910` | `0.029163 ± 0.000988` | `+0.027291 ± 0.004254` | `0.033605 ± 0.000609` | `62.70%` (`[58.59, 66.60]%`) | `58.40% / 61.91%` | `0.8000 ± 0.0861` | `0.009208` (`0.7888`) | `0.003971` (`0.3401`) |
| `0.5` | `ema_after_clamp` | `0.007157 ± 0.000596` | `0.020337 ± 0.000185` | `+0.027678 ± 0.000467` | `0.028068 ± 0.000084` | `63.09%` (`[58.79, 67.19]%`) | `58.79% / 61.91%` | `0.8269 ± 0.0523` | `0.009560` (`0.8190`) | `0.004097` (`0.3509`) |
| `0.5` | **`clamp_after_ema`** | **`0.006061 ± 0.002283`** | **`0.013856 ± 0.009774`** | **`+0.000007 ± 0.000919`** | **`0.004424 ± 0.000896`** | `62.11%` (`[57.81, 66.02]%`) | `58.40% / 61.72%` | `0.7962 ± 0.0361` | `0.010118` (`0.8667`) | `0.004119` (`0.3529`) |
| `0.5` | `global_batch_oracle` *(ref)* | `0.003745 ± 0.005296` | `0.015606 ± 0.022070` | `0.000000 ± 0.000000` | `0.000000 ± 0.000000` | `62.70%` (`[58.40, 66.60]%`) | `58.79% / 61.52%` | `0.8239 ± 0.0731` | `0.009639` (`0.8257`) | `0.003971` (`0.3401`) |

*(Values `±` are sample SD across `2` seeds. All `16` arms completed with `0` NaN steps.)*

### 5.2 Exact Improvement Ratios & Pooled Pairwise McNemar Tests (`N = 512`)

- **Bias vs global clamped oracle:** `clamp_after_ema` cuts mean signed bias by **`178.7x`** vs TRL (`184.6x` vs `ema_after_clamp`) at `beta = 0.1` and **`3,898.7x`** vs TRL (`3,954.0x` vs `ema_after_clamp`) at `beta = 0.5`; mean absolute bias drops `11.32x / 10.17x` (`beta = 0.1`) and `7.60x / 6.34x` (`beta = 0.5`).
- **Microbatch and step innovation std:** `clamp_after_ema` outperforms both TRL and `ema_after_clamp` at both betas: microbatch std drops `17.25x` vs TRL and `1.29x` vs `ema_after_clamp` (`beta = 0.1`), and `14.07x` vs TRL and `1.18x` vs `ema_after_clamp` (`beta = 0.5`); step innovation std drops `3.03x` vs TRL and `2.40x` vs `ema_after_clamp` (`beta = 0.1`), and `2.10x` vs TRL and `1.47x` vs `ema_after_clamp` (`beta = 0.5`).
- **Strictly non-negative KL metrics:** At `beta = 0.1`, `clamp_after_ema` achieves lower Schulman `k3` (`0.012081`, `-6.1%` vs TRL `0.012872`, `-7.5%` vs `ema_after_clamp` `0.013065`) and lower exact full-vocab forward KL (`0.004614`, `-2.0%` vs TRL `0.004710`, `-4.9%` vs `ema_after_clamp` `0.004851`). At `beta = 0.5`, both KL metrics are neutral within seed SD (`k3 0.010118 ± 0.001988` vs TRL `0.009208 ± 0.001682` / `ema_after_clamp` `0.009560 ± 0.000975`; forward KL `0.004119 ± 0.000216` vs `0.003971 ± 0.000127` / `0.004097 ± 0.000375`).
- **Non-saturated real-preference accuracy (`N = 512`):** Implicit preference accuracy is non-saturated (`61.33%–63.09%`; per-seed `clamp_after_ema`: `s42 = 65.23% / 63.28%`, `s43 = 58.59% / 60.94%` at `beta = 0.1 / 0.5`) with full statistical parity across all arms:
  - `beta = 0.1` (`clamp_after_ema` vs `trl` / `ema_after` / `oracle`): `Delta = +0.59 pp` (`p = 0.7754`, CI `[-1.95, +3.32] pp`) / `-0.20 pp` (`p = 1.0000`, CI `[-2.54, +1.95] pp`) / `+0.20 pp` (`p = 1.0000`, CI `[-2.15, +2.54] pp`). Note: `clamp_after_ema` had `-0.06648` lower implicit preference margin than `ema_after_clamp` at `beta = 0.1` (95% CI `[-0.12598, -0.00875]`; vs TRL `-0.03593`, CI `[-0.09020, +0.02394]`).
  - `beta = 0.5` (`clamp_after_ema` vs `trl` / `ema_after` / `oracle`): `Delta = -0.59 pp` (`p = 0.7709`, CI `[-3.32, +1.95] pp`) / `-0.98 pp` (`p = 0.5682`, CI `[-3.52, +1.56] pp`) / `-0.59 pp` (`p = 0.7709`, CI `[-3.32, +1.95] pp`).

---

## 6. Tracks `G4-S2` & `G4-S0 v2` — True Sequence-Sum Pullback & Level-0 `E[R/L]` / Hopf `D`-Instability

### 6.1 `G4-S2`: True Unaveraged Autoregressive Sequence-Sum `lm_head.weight` Pullback

- **Receipt:** [`results/gpu/g4_s2/g4_s2_true_seqsum_pullback_s42.json`](results/gpu/g4_s2/g4_s2_true_seqsum_pullback_s42.json) (`86.95 s`, `1x H200`, `Qwen/Qwen2.5-1.5B-Instruct`, `vocab_size = 151,936`, `d_model = 1,536`, `4` real `openai/gsm8k` prompts, `3D` and `6D` orthonormal `lm_head.weight` subspaces, `frobenius_orthonormality_err <= 3.00e-15` globally / `<= 2.22e-15` across `3D`).
- **Mathematical closure over per-token-mean surrogates:** Rather than averaging token log-probabilities, `G4-S2` evaluates the true unaveraged sequence-sum log-probability `s_i(z) = sum_{t=1}^{L_i} log p_{W(z)}(y_{i,t} | x, y_{i,<t})` via FP64 autograd and verifies all 8 closure invariants (`all_invariants_passed = True`): `max_fd_rel_err = 3.654e-10`, `max_fd_abs_err = 1.605e-06`, `max_lenmatched_scaling_rel_err = 4.816e-11`, `fast_rank1_logit_max_err = 2.66e-15`, `paper1_rational_witness_frob3 = -1/3` (`err = 1.11e-16`), `max_exact_loo_curl = 9.833e-13`, `max_binary_length_free_curl = 1.411e-11`, `min_binary_invL_varlen_frob3 = 1.838e-09`, `min_graded_std_G2_frob3 = 3.086e-05`.

| Prompt (`GSM8K`) | Regime & Lengths | Subspace / Chart | `exact_loo` (`G=4` `rc`) | `bin_lenfree` (`G=4` `rc`) | `binary_grpo_invL` (`G=2 / G=32 / G=inf` `‖frob3‖`, Level) | `graded_std_grpo` (`G=2 / G=32 / G=inf` `‖frob3‖`, Level) | `batch_mean_len_loo` (`G=2 / G=32 / G=inf` `‖frob3‖`) | Max FD Rel Err |
| :--- | :--- | :--- | --: | --: | --: | --: | --: | --: |
| `gsm8k_test_588` *(canonical)* | `length_matched` `[48,48,48,48]` (`chart min_p0=0.1997`) | `3D` `seqsum_natural` | `4.76e-16` (`L0`) | `4.01e-16` (`L0`) | `8.52e-17 / 4.80e-15 / 1.73e-15` (`L0`) | `2.50e+02 / 7.45e-01 / 3.18e-12` (`L2 -> L1`) | `7.66e-14 / 4.61e-14 / 7.51e-14` (`L0`) | `1.881e-12` |
| `gsm8k_test_588` | `variable_length` `[51,167,153,192]` | `3D` `seqsum_offset` | `1.35e-15` (`L0`) | `4.69e-16` (`L0`) | `3.87e-03 / 1.64e-02 / 1.70e-02` (`L2`, non-decay) | `4.28e+02 / 1.01e+01 / 6.48e-12` (`L2 -> L1`) | `2.29e-02 / 2.37e-03 / 2.22e-14` (`L2 -> L1`) | `7.294e-12` |
| `gsm8k_test_588` | `variable_length` `[51,167,153,192]` | `6D` `seqsum_offset` | `2.24e-15` (`L0`) | `1.64e-15` (`L0`) | `9.60e-03 / 4.07e-02 / 4.22e-02` (`L2`, non-decay) | `1.06e+03 / 2.51e+01 / 3.82e-11` (`L2 -> L1`) | `5.69e-02 / 5.88e-03 / 5.62e-14` (`L2 -> L1`) | `8.469e-12` |
| `gsm8k_test_1214` | `length_matched` `[48,48,48,48]` (`chart min_p0=0.1904`) | `3D` `seqsum_natural` | `3.18e-15` (`L0`) | `1.39e-15` (`L0`) | `3.27e-17 / 4.74e-17 / 5.34e-17` (`L0`) | `4.22e+00 / 8.68e-03 / 4.61e-13` (`L2 -> L1`) | `2.38e-16 / 2.28e-15 / 1.36e-15` (`L0`) | `1.339e-10`* |
| `gsm8k_test_1214` | `variable_length` `[88,177,108,192]` | `3D` `seqsum_offset` | `1.21e-15` (`L0`) | `3.44e-15` (`L0`) | `1.01e-02 / 4.27e-02 / 4.42e-02` (`L2`, non-decay) | `8.69e+02 / 2.06e+01 / 6.08e-12` (`L2 -> L1`) | `8.50e-02 / 6.77e-03 / 1.29e-14` (`L2 -> L1`) | `1.307e-11` |
| `gsm8k_test_57` | `length_matched` `[48,48,48,48]` (`chart min_p0=0.2120`) | `3D` `seqsum_natural` | `1.84e-16` (`L0`) | `2.29e-16` (`L0`) | `6.96e-16 / 7.51e-15 / 2.53e-15` (`L0`) | `3.49e+02 / 7.11e-01 / 1.35e-11` (`L2 -> L1`) | `6.70e-14 / 5.28e-14 / 4.57e-14` (`L0`) | `2.504e-12`* |
| `gsm8k_test_57` | `variable_length` `[32,160,128,192]` | `3D` `seqsum_offset` | `1.11e-16` (`L0`) | `3.75e-16` (`L0`) | `2.36e-02 / 1.00e-01 / 1.04e-01` (`L2`, non-decay) | `7.24e+02 / 1.72e+01 / 6.82e-12` (`L2 -> L1`) | `1.15e-01 / 1.28e-02 / 1.11e-14` (`L2 -> L1`) | `9.973e-12` |
| `gsm8k_test_906` | `length_matched` `[48,48,48,48]` (`chart min_p0=0.1889`) | `3D` `seqsum_natural` | `1.10e-16` (`L0`) | `1.47e-16` (`L0`) | `2.86e-16 / 1.00e-16 / 5.77e-16` (`L0`) | `2.41e+01 / 3.29e-02 / 5.79e-12` (`L2 -> L1`) | `2.39e-15 / 6.97e-15 / 5.00e-15` (`L0`) | `3.654e-10`* |
| `gsm8k_test_906` | `variable_length` `[76,166,121,192]` | `3D` `seqsum_offset` | `4.39e-16` (`L0`) | `6.95e-16` (`L0`) | `1.67e-03 / 7.08e-03 / 7.33e-03` (`L2`, non-decay) | `1.53e+02 / 3.62e+00 / 9.32e-12` (`L2 -> L1`) | `1.32e-02 / 1.15e-03 / 7.99e-15` (`L2 -> L1`) | `5.245e-12` |

*(\*FD check on `P1–P3` `length_matched` ran on `seqsum_offset_interior`; `offset_jacobian_max_diff = 0.0` across all prompts because constant logit offsets shift `p_0` into the simplex interior `[0.4, 0.25, 0.2, 0.15]` without altering `ds/dz`. Listed `chart min_p0` values are exact FP64 teacher-forced `seqsum_natural` probabilities matching Paper 1 Table 2 (`BF16` candidate-selection `natural_min_p0`: `0.2286, 0.2239, 0.2352, 0.1945`). For `variable_length`, raw sum log-probs differ by `26.8–61.4` nats across the 4 completions (`P0: 26.81`, `P1: 61.44`, `P2: 35.42`, `P3: 36.21` BF16; `27.17–60.87` FP64), yielding `nat_min_p0 = 0.0` without offset; `6D` results match `3D` on all 4 prompts (`P1` `6D` `bin_invL G=inf`: `6.24e-02`, `P2`: `2.46e-01`, `P3`: `3.16e-02`). `graded_bessel_std_grpo` mirrors `graded_std_grpo` with exact `(G-1)/G` finite-sample scaling and identical `normalized_frob3`.)*

### 6.2 `G4-S0 v2`: Level-0 `E[R/L]` Decomposition & Converged Optimizer-Split / Hopf `D`-Instability

- **Receipt:** [`results/cpu/g4_s0_v2_length_vs_contact.json`](results/cpu/g4_s0_v2_length_vs_contact.json) (`79.023 s` CPU, `$0.00`, `kill_gate_pass = True`, `6/6` closure checks passed).

**Part 1 — Level-0 `E[R/L]` Length-Bias vs Non-Integrable Contact Residual (`G = 32`, `beta_kl = 0.045`):**

| Regime | Estimator | `‖d omega‖_F` | `frob3` | Loop Work `L2` | `Delta_J_KL` (vs `E[R]`) | `L0 E[R/L]` Shift | Residual Shift | `Delta_J_invL_KL` (vs `E[R/L]`) | `d*_R` / `d*_RL` |
| :--- | :--- | --: | --: | --: | --: | --: | --: | --: | --: |
| `Regime A` (`R=[0,1,2,4]`, `L=[1,2,4,8]`, `R/L=[0,.5,.5,.5]`) | `exact_loo_invL_potential` | `3.57e-30` | `0.00e+00` | `1.16e-16` | `0.62763` | `+0.62763` | `0.00000` | **`0.00000`** | `0.4297 / 0.0000` |
| `Regime A` (`G = 32`) | `std_grpo_per_sample_invL` | `2.31e+00` | `+8.35e-02` | `1.67e-02` | `0.17829` | `+0.85688` | `-0.67858` | **`0.00753`** | `0.2370 / 0.3467` |
| `Regime B2` (`R=[0,4,2,1]`, `L=[1,2,4,8]`, `R/L=[0,2,.5,.125]`) | `exact_loo_invL_potential` | `1.81e-29` | `+1.32e-29` | `1.65e-16` | `0.01568` | `+0.01568` | `0.00000` | **`0.00000`** | `0.0411 / 0.0000` |
| `Regime B2` (`G = 32`, shared `argmax`) | `std_grpo_per_sample_invL` | `1.07e+00` | `-2.50e-01` | `8.72e-03` | **`0.14438`** | `+0.02282` | **`+0.12156`** (`84.19%`) | **`0.13965`** | `0.1375 / 0.1827` |
| `8-Prompt Bandit` (verbatim `G4-S0`, `G = 32`) | `exact_loo_const_len` | — | — | — | `0.00000` | `+0.55816` | `-0.55816` | `0.16380` | `0.0000 / 0.5743` |
| `8-Prompt Bandit` (`G = 32`) | `exact_loo_invL_potential` | — | — | — | `0.55189` | `+0.55189` | `0.00000` | **`0.00000`** | `0.5679 / 0.0000` |
| `8-Prompt Bandit` (`G = 32`) | `std_grpo_const_len` | — | — | — | `0.12256` | `+0.65767` | `-0.53510` | `0.13526` | `0.2660 / 0.5656` |
| `8-Prompt Bandit` (`G = 32`) | `batch_mean_len_loo` | — | — | — | `0.09858` | `+0.53900` | `-0.44042` | `0.11753` | `0.2626 / 0.5130` |
| `8-Prompt Bandit` (`G = 32`) | `std_grpo_per_sample_invL` | — | — | — | **`0.28999`** | `+0.54344` | `-0.25346` | **`0.07418`** | **`0.4198 / 0.4904`** |

*(Non-monotone `Regime B1` [`R=[0,2,1,4]`, `L=[1,4,2,8]`, `G = 32`] exhibits the same separation: `exact_loo_invL_potential` has `curl = 3.57e-30`, `Delta_J_KL = 0.58289`, `Delta_J_invL_KL = 0.00000`, while `std_grpo_per_sample_invL` has `curl = 2.20`, `frob3 = -8.14e-02`, `Delta_J_KL = 0.18274`, `Delta_J_invL_KL = 0.00581`, `d*_R = 0.2572`, `d*_RL = 0.3076`. At `G = 8` on the 8-prompt bandit, `std_grpo_per_sample_invL` yields `Delta_J_KL = 0.22803`, `Delta_J_invL_KL = 0.05241`, `d*_R = 0.3321`, `d*_RL = 0.3362`.)*

**Part 2 — Strictly Converged Optimizer-Split (`600/600` `< 1e-6`), Limit Cycles & Remark 5 Hopf `D`-Instability:**

| Part 2 Experiment | Strict Convergence | Key Outcome & Honest Attribution |
| :--- | :-: | :--- |
| **2A(i) Tabular Unimodal** (`2` regimes x `3` `beta_kl` x `5` arms x `4` opts) | `120/120` (`grad_norm < 1e-6`) | `S < 0` at every equilibrium; all 4 optimizers (`SGD, AdamW, RMSProp, Muon`) agree cleanly (`max_J_spread = 1.64e-3`, `max_policy_split = 6.58e-4`), confirming Remark 5 and `G4-S1` Part B(ii). |
| **2A(ii) 5-Seed `d = 64` MLP** (`836` params, `G in {8, 32}`, `4` opts) | `200/200` (`grad_norm < 1e-6`) | At `G = 8` (`100/100`), all 5 arms agree (`max_J_spread = 4.23e-5`). At `G = 32`, variance-free arms (`exact_loo`, `exact_loo_invL`, `bml`, `60/60`) agree (`max_J_spread = 2.38e-5`), whereas both `std`-normalized arms (`std_grpo_const_len` mean `J_spread = 0.7989`, `std_grpo_per_sample_invL` mean `J_spread = 0.2231`) show converged splits due to **variance-collapse bistability** (`1/sqrt(Var_G + eps)` creating a near-corner equilibrium where `AdamW` lands vs interior for `SGD`/`RMSProp`/`Muon`) rather than contact curl alone. |
| **2B(i) Bimodal Non-Convex** (`7` separatrix inits x `5` arms x `4` opts x `2` `G`) | `280/280` (`grad_norm < 1e-6`) | `G = 8`: `std_grpo_const_len` and `batch_mean_len_loo` split across basins on `2/7` inits (`max_J_spread = 2.012`), `0/7` for other arms; `G = 32`: `0/7` across all arms. |
| **2B(ii) Persistent Poincaré–Bendixson Limit Cycles** (`G = 8, 32`) | `4/4` non-invL arms converge; `0/4` invL converge | `std_grpo_per_sample_invL` locks `4/4` optimizers onto persistent limit cycles on both binary (`G = 32` SGD `min_gn = 6.26e-3`, `diam = 0.2821`, `rev = 19.83`, `work/rev = 1.218e-2`) and graded Regime B2 (`G = 32` SGD `min_gn = 1.98e-4`, `diam = 0.1029`, `work/rev = 1.730e-4`), while all 4 other arms (`exact_loo`, `exact_loo_invL`, `std_const`, `bml`) converge (`4/4` opts, `gn < 1e-6`). |
| **2B(iii) Remark 5 Diagonal-SPD Hopf `D`-Instability** (`G = 8, 32`) | `SGD` converges (`gn < 1e-6`); `DiagSPD(20, 1)` cycles only for `invL` | Indefinite symmetric part `S` (`eigs = [-0.07, +0.005]`) + contact skew (`kappa = 0.031145` at `G=8`, `0.03303` at `G=32`). Under `SGD` (`P = I`), `std_grpo_per_sample_invL` has real negative eigenvalues (`-0.014745, -0.050255` at `G=32`) and converges (`gn = 9.95e-7`); under `DiagSPD(20, 1)`, eigenvalues flip into an unstable complex pair (`+0.015 ± 0.12081i` at `G=32`; `+0.015 ± 0.11034i` at `G=8`) entering a limit cycle (`min_gn = 3.37e-4`, `diam = 0.1344`, `rev = 4.45`, `work/rev = 6.669e-4` at `G=32`). All 4 other arms converge identically under both preconditioners (`J_spread <= 9e-7`). |

---

## 7. Reproduction Commands & Primary Receipt Index

### 7.1 Reproduction Commands

```bash
# 1. Lean 4.36 6-kernel verification of USteinNonUniformity (including Theorem 4)
cd lean && lake comparator --config ComparatorChallenges/USteinNonUniformity/comparator.json --paranoid

# 2. G4-S0 v2 (Local CPU, ~79 s, $0.00)
python3 experiments/v100_empirical/g4_s0_v2_length_vs_contact.py

# 3. F5 v2 Real UltraFeedback KTO (1x H200, ~13 min; add --smoke for CPU smoke check)
python3 experiments/v100_empirical/run_f5_v2_kto_ultrafeedback.py --seeds 42,43 --betas 0.1,0.5

# 4. G4-S2 True Sequence-Sum lm_head Pullback (1x H200, ~1.5 min; add --smoke for CPU smoke check)
python3 experiments/v100_empirical/run_g4_s2_true_seqsum_pullback.py --seed 42 --dims 3,6

# 5. G2-S2 3-Seed TRL Overlong Masking + A1b Control (1x H200, ~86 min; add --smoke for CPU smoke check)
python3 experiments/v100_empirical/run_g2_s2_trl_multiseed_klcontrol.py --seeds 101,102,103

# 6. G3-S2 6-Arm Heterogeneous MATH L1-5 RLVR (1x H200, ~73 min; add --smoke for CPU smoke check)
python3 experiments/v100_empirical/run_g3_s2_math_hetero_rlvr.py --seed 42
```

### 7.2 Primary JSON Receipt Index

| Track | Artifact | Relative Link |
| :-: | :--- | :--- |
| **G4-S0 v2** | CPU Level-0 `E[R/L]` & converged optimizer-split / Hopf `D`-instability receipt | [`results/cpu/g4_s0_v2_length_vs_contact.json`](results/cpu/g4_s0_v2_length_vs_contact.json) |
| **F5 v2** | 2-seed UltraFeedback KTO receipt (`s42, s43`, `N = 512`) | [`results/gpu/f5_and_g4/f5_v2_kto_ultrafeedback_s42_43.json`](results/gpu/f5_and_g4/f5_v2_kto_ultrafeedback_s42_43.json) |
| **F5 v2 / G4-S2** | VM session receipt `f5g4-v100` (`1,011 s`, `exit 1`, partial) | [`results/gpu/f5_and_g4/vm_session_receipt_formalrl-v100-f5g4-v100-105918.json`](results/gpu/f5_and_g4/vm_session_receipt_formalrl-v100-f5g4-v100-105918.json) |
| **G4-S2** | True unaveraged sequence-sum pullback receipt (`4` GSM8K prompts) | [`results/gpu/g4_s2/g4_s2_true_seqsum_pullback_s42.json`](results/gpu/g4_s2/g4_s2_true_seqsum_pullback_s42.json) |
| **G4-S2** | VM session receipt `g4s2-v100` (`243 s`, `exit 0`) | [`results/gpu/g4_s2/vm_session_receipt_formalrl-v100-g4s2-v100-111637.json`](results/gpu/g4_s2/vm_session_receipt_formalrl-v100-g4s2-v100-111637.json) |
| **G2-S2** | 3-seed pooled receipt (`s101–103`, `N = 600`, `5` arms incl. `A1b`) | [`results/gpu/g2_s2/g2_s2_trl_multiseed_klcontrol_pooled.json`](results/gpu/g2_s2/g2_s2_trl_multiseed_klcontrol_pooled.json) |
| **G2-S2** | Per-seed receipts (`s101`, `s102`, `s103`) | [`s101`](results/gpu/g2_s2/g2_s2_trl_multiseed_klcontrol_s101.json) · [`s102`](results/gpu/g2_s2/g2_s2_trl_multiseed_klcontrol_s102.json) · [`s103`](results/gpu/g2_s2/g2_s2_trl_multiseed_klcontrol_s103.json) |
| **G2-S2** | VM session receipts (`g2s2-v100` preempted `676 s`; `g2s2-eun1` `5,331 s`) | [`g2s2-v100`](results/gpu/g2_s2/vm_session_receipt_formalrl-v100-g2s2-v100-105923.json) · [`g2s2-eun1`](results/gpu/g2_s2/vm_session_receipt_formalrl-v100-g2s2-eun1-111116.json) |
| **G3-S2** | 6-arm heterogeneous `MATH L1–5` RLVR receipt (`s42`, `n = 256`) | [`results/gpu/g3_s2/g3_s2_math_hetero_rlvr_s42.json`](results/gpu/g3_s2/g3_s2_math_hetero_rlvr_s42.json) |
| **G3-S2** | VM session receipts (`g3s2-v100` preempted `672 s`; `g3s2-euw1` `4,561 s`) | [`g3s2-v100`](results/gpu/g3_s2/vm_session_receipt_formalrl-v100-g3s2-v100-105928.json) · [`g3s2-euw1`](results/gpu/g3_s2/vm_session_receipt_formalrl-v100-g3s2-euw1-111121.json) |
