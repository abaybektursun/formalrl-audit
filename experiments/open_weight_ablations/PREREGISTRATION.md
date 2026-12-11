# Pre-Registration: Zero-Waste Open-Weight GPU Ablations (`FormalRL-Audit` & Paper `P6`)

**Document Status:** Pre-Registered Protocol (Locked Prior to Any Cloud GPU Spend)  
**Target Manuscript:** `PAPER_P6_RLVR_CALCULUS.tex` (*Non-Exact Policy Gradients, Contact Forms, and Quantization-Induced Curl in RLVR*, Section 7)  
**Blueprint Source:** `PLAN_OPEN_WEIGHT_GPU_ABLATIONS.md`  
**Primary Open-Weight Model:** `Qwen/Qwen3-4B-Base` (100% public weights, 100% public datasets, standard `verl` FSDP2 + `vLLM v1`)  
**Zero-Waste Mandate:** **No GPU may ever sit idle, and no GPU dollar may be spent until 100% of configs, rewards, advantage hooks, probes, and statistical scripts pass CPU preflight (`scripts/preflight_cpu_gate.py`).** Experiments execute strictly **shortest and highest-leverage first**, separated by explicit quantitative **Go/No-Go Stop Gates** and protected by automatic `EXIT/ERR` log-sync and VM auto-shutdown traps.

---

## 1. Shortest-First, Stage-Gated Zero-Waste Execution Ladder

Every stage below must pass its explicit quantitative exit gate before the next stage may allocate GPU time. Pricing references verified late-2026 `1× H200 SXM` (`$3.59/hr` RunPod Community; `~26–30 s/step` on `Qwen3-4B-Base`, zero CPU offload).

| Priority / Stage | Experiment & Config | Wall-Clock / GPU-Hrs | Est. Cost (`H200`) | What It Proves (Highest Leverage First) | Quantitative Go/No-Go Stop Gate |
| :--- | :--- | :---: | :---: | :--- | :--- |
| **Gate CPU** | `scripts/preflight_cpu_gate.py` | `< 10 s` (CPU) | **`$0.00`** | Verifies all 6 YAMLs against `rl_audit.recipe_contracts`, `curl_probe` & `torch_probe` Level-0 vs Level-2 behavior, `THM-H10` 0-bit TP invariance, and verifier determinism. | **HARD BLOCK:** Exit `0` required; ANY mismatch aborts before cloud launch. |
| **Stage 0a** | Smoke & Auto-Teardown (`configs/smoke_15step.yaml`) | `15 min` (`0.25 GPU-hr`) | **`~$0.90`** | Confirms `verl` FSDP2 + `vLLM v1` throughput (`≤ 45 s/step`), zero OOM, non-degenerate reward variance (`std(R) > 0`), telemetry JSONL flush, and `EXIT/ERR` trap sync + teardown. | **STOP** if `sec/step > 45`, any OOM/NaN, `std(R) == 0`, or teardown receipt missing. |
| **Stage 0b** | Frozen-Checkpoint Neural Reference Probe (`configs/stage0_frozen_oracle.yaml`, `scripts/frozen_oracle_probe.py`) | `10 min` (`0.17 GPU-hr`) | **`~$0.75`** | **ZERO RL training steps!** Evaluates `Qwen3-4B-Base` frozen gradients (`M=16` MC `G=4` replicates vs `G=64` Monte Carlo LOO reference on `60` regular graded + `4` long-dead outlier prompts): tests `GRPO std-norm`, `Clip-Cov`, `Zeng JS (2511.03710)`, `EBPO (2602.05165)`, `AR3PO` vs `Exact LOO`, `THM-E5` EWS v2.2, `THM-E13 budget_gate`. | **DECISION GATE FOR PRIORITY #4 (Exp A4):** Trigger **Exp A4-Fast** ONLY if `max MSE_ratio > 1.5×` OR `max sign_reversal_rate > 2.0%`. Otherwise **SKIP Exp A4-Fast** and save `$11–$32+`! |
| **Priority #1** | **Exp A1-Fast:** Binary-to-Graded Contact Cliff (`configs/exp_a1_binary_vs_graded.yaml`) | `~2.5 GPU-hrs` (1-seed pilot) → `~7.5 GPU-hrs` (3-seed lock) | **`~$9`** → **`~$27`** | Direct LLM proof of Paper `P6`'s central thesis (`W4.2b` / `W10.2` Universal Binary Miracle vs `W4.2a` / `W10.2` Graded Contact Cliff): Binary `{0, 1}` Countdown vs Heavy-Tailed Graded `{0.0, 0.49, 2.0, 10.0}` toggling ONLY `norm_adv_by_std_in_grpo ∈ {True, False}`. | **Pilot→3-Seed Gate:** Advance from pilot seed `42` to fresh confirmatory 3-seed lock `{101, 202, 303}` (pilot seed `42` never pooled into confirmatory p-values) ONLY if on Heavy-Tailed Graded: `|ΔJ / J_std| ≥ 2.5%` OR `|Δ fast@3.5x| ≥ 2.0 pp` OR online probe detects negative-cosine batches (`cos(g_std, g_LOO) < 0`) OR `|Δ_DiD| ≥ 2.0%`. Else **STOP** & report null honestly! |
| **Priority #2** | **Exp A2-Fast:** Multi-Prompt Length Cycling (`configs/exp_a2_alp_vs_thm_e9.yaml`) | `~3.0 GPU-hrs` (pilot) → `~9.0 GPU-hrs` (3-seed) | **`~$11`** → **`~$32`** | Stratified 33% Easy / 33% Med / 34% Hard math (`Naive ALP` vs `THM-E9 Theorem LP` at matched `β=0.35, ℓ0=0, ℓ1=1`), measuring Green's-theorem signed loop area `A_loop`, winding number `W`, and scalar utility `U_LP`. | **Pilot→3-Seed Gate:** Advance ONLY if `ΔU_LP = U_LP(THM-E9) - U_LP(Naive ALP) ≥ +0.005` (overall or Hard stratum) OR `|A_loop(Naive)| ≥ 2.0× |A_loop(THM-E9)|` (`perm_p < 0.10`) OR iso-accuracy token savings `≥ 8%`. Else **STOP**! |
| **Priority #3** | **Exp A3-Fast:** BF16 Curl vs Weight Sticking vs Keyed SR (`configs/exp_a3_bf16_vs_keyed_sr.yaml`) | `~3.0 GPU-hrs` (pilot) → `~9.0 GPU-hrs` (3-seed) | **`~$11`** → **`~$32`** | Non-dyadic graded `{0.0, 0.37, 1.13, 3.71}` cleanly isolating `W4.1` BF16-RTN advantage curl (`A3.2 - A3.1`) from Fair Cast weight sticking (`A3.3 - A3.2`) vs `THM-H10 splitmix1` 16-bit Keyed SR (`<1%` overhead, `0`-bit TP diffs). | **Pilot→3-Seed Gate:** Advance ONLY if forward KL ratio `D_KL(A3.2)/D_KL(A3.3) ≥ 1.5×` OR update survival lift `≥ 1.5×` OR empirical 2-form curl `|Ω̂(A3.1)| ≥ 5× |Ω̂(A3.2)|` OR convergence speedup `≥ 10%`. Else **STOP**! |
| **Priority #4 (Optional)** | **Exp A4-Fast:** Outlier Shrinkage & Budget Gate (`configs/exp_a4_outlier_shrinkage.yaml`) | `~3.0 GPU-hrs` (pilot) → `~9.0 GPU-hrs` (3-seed) | **`~$11`** → **`~$32`** | **Triggered ONLY by Stage 0b gate.** Heterogeneous `60` regular + `4` long-dead outlier batch (`Zeng JS` / `EBPO` / `Clip-Cov` / `AR3PO` vs `Exact LOO` / `THM-E5` EWS v2.2 / `THM-E13 budget_gate`). | **Pilot→3-Seed Gate:** Advance ONLY if training gradient MSE ratio `≥ 1.3×` OR sign-reversal cut `≥ 1.5 pp` OR held-out `ΔJ / J ≥ +1.5%`. Else **STOP**! |

**Total Budget Envelope (`1× H200` at `$3.59/hr`):**
- **Stage 0 (Smoke + Frozen Monte Carlo Reference):** `25 min` = **`~$1.65`** (already produces a publishable neural gradient-MSE & sign-reversal table for Paper `P6` even with zero RL training!).
- **Stage 1 (1-Seed Pilots across P1–P3, + P4 if triggered):** `8.5–11.5 GPU-hrs` = **`~$31–$42`**.
- **Stage 2 (Full 3-Seed Fast Lock across passing experiments):** `25.5–34.5 GPU-hrs` = **`~$92–$124`** (all inclusive).

---

## 2. Locked Ceteris Paribus Invariants

All experiments share identical base infrastructure so every treatment-vs-control delta isolates **exactly one mathematical variable**:

1. **Model:** `Qwen/Qwen3-4B-Base` (`4.0B` dense Transformer, 36 layers, `d=2560`, GQA `32Q/8KV`, QK-LayerNorm).
2. **Framework:** `verl` (`v0.4+`, FSDP2 actor + colocated `vLLM v1` rollout engine).
3. **Exact On-Policy 1-Form Isolation:** `ppo_epochs = 1`, `ppo_mini_batch_size == train_batch_size` (`π_θ ≡ π_old`, `ρ_t ≡ 1`, PPO ratio clipping inactive), making every actor step a direct realization of the expected 1-form `ω(θ)`.
4. **Dr. GRPO Constant-Length Loss Aggregation:** `actor_rollout_ref.actor.loss_agg_mode = "seq-mean-token-sum-norm"` (normalizing token-summed policy loss by fixed constant `max_response_length`), eliminating GRPO's `1/|y_i|` response-length bias.
5. **Optimizer & Sampling:** AdamW (`lr = 1e-6`, `betas = (0.9, 0.999)`, `eps = 1e-8`, `weight_decay = 0.0`, `10`-step linear warmup then constant LR, `grad_clip = 1.0`), FP32 optimizer states and FP32 master weights (except where explicitly toggled in Exp A3), `temperature = 1.0`, `top_p = 1.0`, `do_sample = True`, `use_kl_loss = False` (except Exp A2 mild conservative anchor `kl_loss_coef = 0.001` matched identically across all arms).
6. **Matched Seeds (Zero-Leakage Pilot/Confirmatory Split):** Pilot (early-stop kill switch only) = `{42}`; Confirmatory 3-Seed Lock = `{101, 202, 303}` (strictly fresh seeds—pilot seed `{42}` is **never** pooled into confirmatory p-values or BCa CIs), locking prompt-batch order, PyTorch/CUDA RNGs, and step-0 vLLM sampling seed.
7. **Automated Pre-Flight Audit Receipt:** Every YAML and every arm override must pass `scripts/preflight_cpu_gate.py` (`rl_audit.recipe_contracts` + `curl_probe` + `torch_probe`), recording the git SHA and config SHA-256 hashes before step 0.

---

## 3. Primary Confirmatory Hypotheses (`H1`–`H4`) & Statistical Protocol

All confirmatory p-values across primary hypotheses `H1`–`H4` are family-wise error controlled at `α = 0.05` via **step-down Holm–Bonferroni correction** (`analysis/stats_and_plots.py:holm_bonferroni`). Every reported metric includes **`3-seed mean ± std`**, pooled prompt count `n`, exact effect size, 95% BCa CI, and exact two-sided `p`-value.

1. **Continuous / Graded Endpoints (`J(θ)`, `U_LP`, Speedup, Tokens, Gradient MSE):**
   - **Stratified Paired Block-Bootstrap (`10,000` BCa resamples):** Resamples held-out prompts with replacement within difficulty strata while pairing treatment and control on identical `(prompt_id, seed)` tuples, computing exact bias-corrected and accelerated (BCa) 95% confidence intervals.
   - **Exact Paired Sign-Flip Permutation Test (`10,000` permutations):** Non-parametric two-sided `p`-value via independent per-prompt arm-label sign flips (preserving seed-block pairing).
2. **Binary-to-Graded Interaction (`H1`, Exp A1):**
   - **Standardized Difference-in-Differences (DiD) Paired Bootstrap (`10,000` BCa resamples):**
     $$\Delta_{\text{DiD}} \;=\; \frac{\mathbb{E}[J_{\text{LOO}} - J_{\text{std}}]_{\text{Graded}}}{R_{\max,\text{Graded}}} \;-\; \frac{\mathbb{E}[J_{\text{LOO}} - J_{\text{std}}]_{\text{Binary}}}{R_{\max,\text{Binary}}}$$
     with 95% BCa CI and two-sided permutation `p`-value.
3. **Phase-Plane Rotational Cycling (`H2`, Exp A2):**
   - Evaluated every `10` steps on a frozen `300`-prompt stratified probe (`100` Easy / `100` Med / `100` Hard, `k=4` rollouts/prompt):
     - **Signed Green's-Theorem Enclosed Loop Area:**
       $$\mathcal{A}_{\text{loop}} \;=\; \frac{1}{2}\sum_{t} \Bigl((J_t - \bar{J})\Delta \bar{L}_t - (\bar{L}_t - \bar{\bar{L}})\Delta J_t\Bigr)$$
     - **Winding Number:**
       $$W \;=\; \frac{1}{2\pi}\sum_t \operatorname{atan2}\Bigl(x_t y_{t+1} - y_t x_{t+1},\; x_t x_{t+1} + y_t y_{t+1}\Bigr), \qquad (x_t, y_t) = (J_t - \bar{J},\, \bar{L}_t - \bar{\bar{L}})$$
     - **Step-Order Permutation Test (`10,000` shuffles):** Randomly permutes the temporal ordering of step increments `(\Delta J_t, \Delta \bar{L}_t)` (preserving marginal step-size distribution while destroying rotational curl) to test `H_0: A_loop = 0`.
   - Paired BCa bootstrap on exact coupled scalar objective `U_LP(θ) = E[J_q - β(ℓ_0 + ℓ_1 J_q) E[L_norm,q]]` overall and per stratum.
4. **Binary Pass / Correctness / `fast@3.5x` Endpoints:**
   - **Exact Two-Sided McNemar Test** on discordant prompt outcomes `(W, L)` per seed (`W` = fix-only wins, `L` = baseline-only wins).
   - **Cochran–Mantel–Haenszel (CMH) Stratified Test** pooling discordant counts across the 3 strictly fresh confirmatory seeds `{101, 202, 303}` (excluding pilot seed `{42}`).

---

## 4. Radical Honesty Falsification Criteria & Reporting Commitments

No HARKing, no seed cherry-picking, and no post-hoc reward rescaling without explicit exploratory labeling. Every experiment commits in advance to the exact confirmation and null-falsification criteria below:

| Exp | Strong Confirmation Criterion | Benign / Null Falsification Criterion | Pre-Registered Paper `P6` Commitment If Falsified / Mixed |
| :--- | :--- | :--- | :--- |
| **A1 (`H1`: Contact Cliff)** | On `A1-Binary`: `|J_LOO - J_std| < 1.5 pp` (`p > 0.10`, confirming `W4.2b` / `W10.2`). On `A1-Graded-HeavyTail`: `J_LOO - J_std ≥ +4%` relative (`p < 0.01`), `fast@3.5x` lift `≥ +3 pp`, online `cos(g_std, g_LOO)` exhibits `< 0` batches, and `Δ_DiD > 0` (`p < 0.05`). | `|J_LOO - J_std| < 1.0%` relative on graded regimes (`p > 0.10` across all 3 seeds) AND online `cos(g_std, g_LOO) > 0.98` everywhere. | Report honestly that although `W4.2a` (`G=2`) & `W10.2` (`G=3, 4` Bessel-`std`) prove Graded GRPO is a Level-2 contact form (reversing bandit jackpots to `-137.90` in Python simulation), AdamW preconditioning and dense-LLM reward correlation damp finite-horizon degradation on `Qwen3-4B` to `< 1%`. |
| **A2 (`H2`: Length Cycling)** | `thm_e9_lp` beats `naive_loo_alp` / `published_alp` / `published_ddca` on exact scalar utility `U_LP` (`p < 0.05`, especially Hard stratum) AND/OR reduces `|A_loop|` / tortuosity (`p < 0.05`) or saves `≥ 10%` tokens at iso-accuracy. | `naive_loo_alp` shows `perm_p > 0.10` on `|A_loop|`, `|ΔU_LP| < 0.005` (`p > 0.10`), and matched Hard-stratum accuracy at `β = 0.35`. | Report transparently that multi-prompt Hopf limit cycles dominate continuous ODE/SGD (`5.99` orbits) and stiffer penalties (`β = 0.65`), while AdamW damps macroscopic cycling at mild `β = 0.35` and `Theorem LP` remains a zero-cost, zero-curl safety drop-in. |
| **A3 (`H3`: BF16 Curl & SR)** | **(a) Weight export (`A3.3 vs A3.2`):** `THM-H10` SR cuts `D_KL(π_FP32 || π_BF16)` by `≥ 1.8×`, lifts update survival `≥ 2×`, cuts steps-to-90%-reward `≥ 15%`, with `< 1.0%` wall-clock overhead and `0`-bit TP diffs. **(b) Advantage curl (`A3.2 vs A3.1`):** empirical 2-form curl probe `Ω̂(u, v)` is significantly nonzero under BF16-RTN (`p < 0.01`) and drops `≥ 10×` under FP32 / `H10-SR`. | **(a)** `< 0.5%` reward/speed gain for `A3.3 vs A3.2`; **(b)** `< 0.3%` end-to-end reward delta (`p > 0.20`) for `A3.2 - A3.1`. | Explicitly report mechanism probes (`D_KL`, survival fraction, 2-form curl `Ω̂(u, v)`) side-by-side with end-to-end reward without conflating them. We predict a priori that weight sticking (`A3.3 - A3.2`) dominates reward speed while advantage curl (`A3.2 - A3.1`) may be sharp in `Ω̂(u, v)` yet small (`< 0.5%`) in final reward under AdamW. |
| **A4 (`H4`: Shrinkage & Gates)** | **(a)** `M=16` probe shows `zeng_js_2511` gradient-MSE ratio `≥ 1.5×` LOO (`p < 0.01`) while `thm_e5_ews_v22` stays `≤ 1.05×` via `λ = 0` outlier fallback; **(b)** `clip_cov_r005` / `ar3po_graded` show `> 1%` batch sign reversals eliminated to `0.0%` by `thm_e13_budget_gate` (`min cos ≥ 0.99`). | `zeng_js_2511` stays `< 1.05×` MSE on `60+4` heterogeneous batches OR `clip_cov_r005` / `ar3po_graded` have `0.0%` reversals and outperform `thm_e13_budget_gate` on held-out `J(θ)`. | Report exact neural outlier energy threshold `W_outlier / W_median` where `W6_1` activates in Transformer gradients vs tabular trees, preserving Paper `P6`'s calibrated scientific honesty. |

---

## 5. Pre-Flight Sign-Off Checklist (Automated via `scripts/preflight_cpu_gate.py`)

- [x] All 6 YAML configs schema-validated and checked by `rl_audit.recipe_contracts.validate_recipe` (base + every arm).
- [x] All treatment and control advantage hooks verified by `rl_audit.curl_probe.probe_estimator` and `rl_audit.torch_probe.probe_torch_advantage`.
- [x] `THM-H10 splitmix1` verified `0`-bit diff across `TP ∈ {1, 2, 4}`.
- [x] All 4 deterministic reward verifiers verified against edge cases and injection safety.
- [x] Stage 0b `frozen_oracle_probe.py --cpu-smoke` verified end-to-end on CPU.
- [x] `scripts/run_stage_gated.sh` verified with `bash -n` and `--dry-run` (trap + auto-shutdown armed for cloud runs).
- [x] `analysis/stats_and_plots.py` verified on exact analytical fixtures (BCa, DiD, Green's theorem circle `= π r²`, McNemar, CMH, Holm–Bonferroni).
