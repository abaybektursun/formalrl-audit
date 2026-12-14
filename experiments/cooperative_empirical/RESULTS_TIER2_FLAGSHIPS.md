# Empirical Verification — Tier-2 Benchmarks Report (`FormalRL-Audit v0.8.0`, Reconciled in `v0.9.1`)

> **`v0.9.1` Audit Cross-Reference:** This report consolidates the Tier-2 benchmark receipts (`F1`–`F5`) originally produced for `v0.8.0` and reconciled under the `v0.9.1` 11-agent adversarial audit (see [`ERRATA.md`](../../ERRATA.md) for the full `v0.9.1` ledger and [`RESULTS_V090_EMPIRICAL.md`](../v090_empirical/RESULTS_V090_EMPIRICAL.md) for `v0.9.0` tracks `G1`–`G5`). Key `v0.9.1` dispositions reflected below: (i) **`F1` / `PR_03` (`mctx` `v_monotone_interior`) is WITHDRAWN** after Lean 4.36 proved `v_monotone_interior_violates_policy_improvement`; (ii) **`F4` Part C(i)'s `132.3×` contact equilibrium split is retired** (RMSProp stopped unconverged at step 300); (iii) **`F2` LLM** distinguishes `ustein_v2.py`'s persistent `3P` (`422.6 MiB`) Welford buffers, reports wall-clock overhead (`+47.3%` GSM8K, `+43.0%–61.2%` ToolMath), dead-last GSM8K final score (`0.6328`), `mc_100` ToolMath lead before timeout, held-out `val R²`, and retracts the bugged `compute_within_prompt_cov_bias` `+0.00503` reading; (iv) **`F5` KTO** re-scopes claims to global-oracle Jensen bias removal on a synthetic 4-line boilerplate GSM8K split; and (v) all 1-seed `n = 128` LLM runs are single-seed directional probes.
>
> **Scope & Verification Standard:** Every number, confidence interval, p-value, runtime, and NaN count below is extracted verbatim from committed JSON receipts and primary run receipts in [`results/tier2_flagships/`](results/tier2_flagships/). Calibration/sync nuances (`F3 Part 2`, `F4 Part B`) and the SPOT wall-clock cap on a secondary arm (`F2 LLM ToolMath mc_100` at step `16/32`) are recorded explicitly.
>
> **AI Tooling Disclosure:** The Lean 4 formalizations, Python experiment harnesses, and report prose were developed with AI assistance (Gemini & Claude) and independently verified via 6 Lean kernels (`lake comparator --paranoid`) plus live GPU execution on NVIDIA H100/H200 SPOT instances. All claims and artifacts are owned by the project maintainer.

---

## 1. Executive Summary & Confound-Elimination Ledger

### 1.1 Tier-2 Benchmark Scorecard (`v0.8.0`)

| Benchmark | Stack / Target | Scale & Hardware | Primary Result (Verbatim from Receipt) | Lean 4 `ComparatorChallenges` Backing | Status / Receipt |
| :-: | :--- | :--- | :--- | :--- | :--- |
| **F1** *(PR_03 WITHDRAWN in `v0.9.1`)* | `google-deepmind/mctx` `v_monotone_interior` | 4 official pretrained `Pgx 2.6.0` AlphaZero nets (`go_9x9_v0`, `othello_v0`, `gardner_chess_v0`, `hex_v0`), `119,808` unique games (`0` fake draws), `1× H100` | **WITHDRAWN (`v0.9.1`):** Lean 4.36 proved `v_monotone_interior_violates_policy_improvement` ($\mathbb{E}_{\pi'}[q] = -0.3986 / -0.5032 < -0.3600 = v_\pi$ vs `v_mix` $+0.9204 / +0.7741$). Full `39`-cell win/loss tally: `3` paired-CI+ vs `5` paired-CI- (`1` Wilson+ vs `3` Wilson-); clean losses `go_9x9 n=32,m=16: -15.62 [-22.93, -8.32]`, `othello n=32,m=8: -15.28 [-27.91, -2.69]`, non-significant `go_9x9 n=32,m=8: +12.90 [-3.1, +28.95]`, and slightly worse `go_9x9` PUCT-128 MAE (`0.1196` vs `0.1159`) | [`GumbelMuZero`](../../lean/ComparatorChallenges/GumbelMuZero/Challenge.lean) (`186L`/`604L`, `4` thms — refutes policy improvement) | **Withdrawn (`PR_03`)** — [`f1_mctx_pretrained_pgx_results.json`](results/tier2_flagships/f1_mctx_pretrained_pgx_results.json) |
| **F2 (Deep RL)** | `U-Stein RL v2` (damped `P^{-2}` horizon-stratified James-Stein; `ustein_v2.py` persistent `3P` FP32 Welford buffers) | 5 seeds × 6 arms × 4 vector-PPO envs (`batch=256`, `K=8`), `1× H100` (`2,266.9 s`) | Matches `MC` on `DelayedChain` (`4.83` vs GAE `0.74`, `MC 4.85`) & `CartPole-Delayed` (`58.30` vs GAE `39.58`, 1-stratum `46.13`); tracks `GAE` on `HighVarDense` (`29.53` vs `MC 26.03`, GAE `30.13`); beats Euclidean U-Stein on `Anisotropic` (`6.98` vs `4.15`, `p = 0.0264`; GAE `3.23`) | [`USteinRL`](../../lean/ComparatorChallenges/USteinRL/Challenge.lean) (`126L`/`327L`, 3 thms) + [`TRPO`](../../lean/ComparatorChallenges/TRPO/Challenge.lean) | **Complete** — [`f2_ustein_v2_deeprl_results.json`](results/tier2_flagships/f2_ustein_v2_deeprl_results.json) |
| **F2 (LLM)** *(single-seed `n=128`)* | `U-Stein RL v2` (`ustein_v2.py` persistent `3P = 422.6 MiB` Welford buffers; `+47.3%` GSM8K / `+43.0%–61.2%` ToolMath wall-clock overhead) & `VAPO` Causal-LOO | Dual-LoRA Actor-Critic `Qwen2.5-1.5B-Instruct` (`gsm8k_clean_ac` `6/6` arms `1× H200`; synthetic 4-template `toolmath_flaky_repl_v2` `3/4` full + `mc_100` `16/32` `1× H100`) | **GSM8K (`val R²=0.2514`, gate passed only via `train R²=0.5150`):** `causal_loo_lambda` ties #1 final `0.6875` (`88/128` vs VAPO `87/128`, `p=1.00`), #1 AUC `0.6797`; `ustein_v2_p2_2str` reaches step-8 peak `0.7109` before finishing dead-last at step 32 (`0.6328`, `81/128`). **ToolMath (`val R²=0.2271`, `gate=False`):** `causal_loo_lambda` beats `vapo_total_len` `4/4` checkpoints (`0.8984` vs `0.8906`, `1/128`, `p=1.00`; `100%` vs `25%→75%` tool rate, `-41.6%` final KL; logged `+0.00503` cov reading retracted); `ustein_v2_p2_2str` reaches `0.8379` 32-step AUC; `mc_100` led at step 8 (`0.8594`) and step 16 (`0.8125`) before timeout | [`USteinRL`](../../lean/ComparatorChallenges/USteinRL/Challenge.lean) | **Complete (`v0.9.1` reconciled)** — [`f2_ustein_v2_llm_results.json`](results/tier2_flagships/f2_ustein_v2_llm_results.json) |
| **F3** *(single-seed `n=128`)* | `huggingface/trl` `E1.1 v2` 7-arm orthogonal Overlong Masking ladder | Full-weight `1.54B` BF16 `Qwen2.5-1.5B-Instruct` + FP32 master AdamW, GSM8K, `1× H200` | Published TRL `paper_index.md` recipe `A5` (`KEEP+SOP+active`) drops from `61.72%` to `0.00%` (`89.06%` step-24 trunc); `A2` (`KEEP` only) degrades to `0.78%` (`81.25%` trunc); `A6` (`mask=False+SOP`) reaches `67.97%` (`2.34%` trunc; `68.75%` matched step-12, `nan=0`); `A7` (LOO) reaches `0.00%` trunc (`nan=0`) | [`OverlongMasking`](../../lean/ComparatorChallenges/OverlongMasking/Challenge.lean) (`59L`/`114L`, 4 thms) | **Complete** — [`f3_e11_v2_gsm8k_s42.json`](results/tier2_flagships/f3_e11_v2_gsm8k_s42.json) |
| **F4** *(single-seed `n=128`)* | `ExactRLVR` (`Part A`), `THM-H10` Keyed SR (`Part B`), & Optimizer Comparison (`Part C`) | Full-weight `1.54B` BF16 `Qwen2.5-1.5B-Instruct`, 4-tier graded GSM8K, `1× H200` | **Part A (`0` NaNs):** `B5_exact_rlvr_core` ranks #1 overall (`0.7656` graded, `0.7188` pass@1, `0.7344` `2×L_max`). **Part B (`0` NaNs):** zero-byte `B7b` lifts survival `0.009 → 1.000` & graded `+16.80 pp` vs `+4.22 pp` BF16-RTN. **Part C:** C(i)'s `132.3×` split is **retired** (`v0.9.1`: RMSProp stopped unconverged at step `300`, `gnorm=0.005606` [`41×` AdamW], while AdamW `0.99980` and Muon `0.99986` agreed to `6e-5`); Part C(ii) retains `3/3` online wins for `ExactRLVR` | `Wave10` (`ExactRLVR`), `THM-H10`, `Wave6/7` | **Complete (`C(i)` retired)** — [`f4_part_a_exactrlvr.json`](results/tier2_flagships/f4_part_a_exactrlvr.json), [`f4-h10 receipt`](results/tier2_flagships/remote_formalrl-t2-f4-h10-092724_receipt.txt), [`f4_part_c_contact_opt.json`](results/tier2_flagships/f4_part_c_contact_opt.json) |
| **F5** *(single-seed `n=128`)* | `huggingface/trl` `KTOTrainer` `Clamp-after-EMA` | Full-weight `1.54B` BF16 `Qwen2.5-1.5B-Instruct`, synthetic 4-line boilerplate GSM8K split, `bs=4×ga=16=64`, `β∈{0.1,0.5}`, `1× H100` | `0/384` NaNs (`869.12 s`): eliminates positive global-oracle Jensen bias (`+2.956 → +0.021` at `β=0.1`; `+1.162 → -0.143` at `β=0.5`) and cuts micro-batch jitter vs stock TRL (`51.1×` / `14.6×`). Caveats: synthetic split saturates at `100.0%` pref acc across all arms; `ema_after_clamp` had lower final KL at both betas (`18.58` vs `21.59`, `10.70` vs `11.30`) and slightly lower `β=0.5` microbatch jitter (`0.525` vs `0.561`); `clamp_after_ema` had `+0.12` KL vs stock TRL at `β=0.1` | [`KTO`](../../lean/ComparatorChallenges/KTO/Challenge.lean) (`64L`/`383L`, 5 thms) | **Complete (`v0.9.1` re-scoped)** — [`f5_trl_kto_clamp_after_ema.json`](results/tier2_flagships/f5_trl_kto_clamp_after_ema.json) |

### 1.2 Confound-Elimination Ledger (Retiring Every Tier-1 [`ERRATA.md`](../../ERRATA.md) Confound)

Before launching Tier-2 GPUs, we retired every empirical confound audited in [`ERRATA.md`](../../ERRATA.md) (`v0.8.0`):

| Tier-1 Confound (Audited in [`ERRATA.md`](../../ERRATA.md)) | Tier-2 Structural Fix Enforced | Tier-2 Verification Receipt |
| :--- | :--- | :--- |
| **E1.1:** 3-way denominator/scale confound + overly tight `L_cache = L_max/4` (`112` tok) | Single-factor orthogonal 7-arm ladder (`A1..A7`) flipping **one factor per edge**, frozen Step-0 constants (`L_0`, `c_0_sop`), CoT-calibrated `L_max` (`p75`) with gentle `L_cache = 48` (`0%` median CoT penalized), full-weight `1.54B` BF16 (zero LoRA) | [`f3_e11_v2_gsm8k_s42.json`](results/tier2_flagships/f3_e11_v2_gsm8k_s42.json) (`orthogonal_single_factor_verified = true`, residuals `≤ 5.55e-17`) |
| **E1.2:** Step-9 left-pad SDPA NaNs + GSPO `93%` dead-clipping + `209×` `SGD_Mom` clamp + `2.5×` `β_KL` mismatch | Mandatory **right-repacked** training tensors (`left` pad strictly inside `generate()` only), disjoint `μ=4` mini-batches (`seqs/mb = 64`), matched `β_KL = 0.08`, modern optimizer triad (`AdamW`, `RMSProp`, `Muon`) calibrated on exact 1.54B LLM field + online `2×3` factorial | [`f4_part_a_exactrlvr.json`](results/tier2_flagships/f4_part_a_exactrlvr.json) (`total_nan_steps = 0`), [`f4_part_c_contact_opt.json`](results/tier2_flagships/f4_part_c_contact_opt.json) |
| **E1.3:** `α = 0.05` collapsed GAE horizon to `11` tokens + cold-start `R² = 0.039` critic | Dedicated Dual-LoRA critic backbone (`0.0 MiB` extra base-model VRAM), 40-step critic warm-start (`train R² = 0.5150` / held-out `val R² = 0.2514` on GSM8K; `train R² = 0.2618` / `val R² = 0.2271` [`gate = False`] on synthetic ToolMath), calibrated `vapo_alpha = 0.25`, fixed Turn-1/Turn-2 `stop_strings` + AST REPL v2 (`p_env = 0.45`, `L_fail/L_ok = 4.93`) | [`f2_ustein_v2_llm_results.json`](results/tier2_flagships/f2_ustein_v2_llm_results.json) (`0` NaN skips across all `10` arms; `6/6` GSM8K arms exceed Step-0) |
| **E2.3:** `EMA-after-clamp` ordering preserved Jensen bias + frozen `z_0` drifted | Full-weight `1.54B` BF16 head-to-head contrasting `trl_microbatch_clamp`, `ema_after_clamp`, **`clamp_after_ema`**, and `global_batch_oracle` across `β ∈ {0.1, 0.5}` | [`f5_trl_kto_clamp_after_ema.json`](results/tier2_flagships/f5_trl_kto_clamp_after_ema.json) (`total_nan_steps = 0`) |
| **E3.1:** Untrained `50`-step Go nets + `max_steps = 100` creating `52.3%` fake truncation draws | **4 official pretrained `Pgx` AlphaZero checkpoints**, full game `max_steps` (`0` fake draws across `119,808` unique games), `N = 1,024`/cell color-swapped 6-ply openings, plus 256-pos real-game PUCT-128 tactical probe | [`f1_mctx_pretrained_pgx_results.json`](results/tier2_flagships/f1_mctx_pretrained_pgx_results.json) (`fake_truncation_draws = 0` everywhere) |
| **E3.4:** `u_gae` scale-mismatch ratchet locking `5/5` `DenseControl` seeds at `λ = 1` | Exact cross-shard James-Stein shrinkage on **unnormalized** `A_MC / A_GAE` in damped `P^{-2}` AdamW metric, 2-stratum horizon split (`[0, 0.15T)` vs `[0.15T, T)`), streaming Welford U-stats, post-EMA clamp + `z`-gate | [`f2_ustein_v2_deeprl_results.json`](results/tier2_flagships/f2_ustein_v2_deeprl_results.json) (`zero_ratchet_recovery = [0.0, 0.9347, 0.9722]`) |

### 1.3 Infrastructure Catch: Upstream PyTorch 2.11 / cuDNN SDPA Backward Bug (`pytorch/pytorch#196678`)

Even after stripping left-padding via right-repacking (`tier2_common.py`), early full-weight BF16 runs on NVIDIA Hopper (`H100`/`H200`, container `PyTorch 2.11.0a0+a6c236b`, CUDA 13.0) exhibited deterministic, arm-identical `NaN` gradient steps (`F5` initial run: `8` NaNs per arm; `F3 Part 1`: `2` NaNs on `A2..A5`; `F4 Part C`: `3` NaNs). Isolation traced each occurrence to an upstream PyTorch 2.11 / cuDNN `≤ 9.25.1` Hopper SDPA backward bug (`pytorch/pytorch#196678`) triggered whenever a 4D boolean attention mask has `seq_len % 128 == 64`.

Adding a 2-line runtime guard in [`tier2_common.py`](tier2_flagships/tier2_common.py#L39-L42) (`torch.backends.cuda.enable_cudnn_sdp(False)`) eliminated `100%` of residual NaNs across all subsequent full-weight BF16 runs:
- **F5 (`f5-kto-z0`):** `8 → 0` NaNs across `384/384` full-weight BF16 updates.
- **F3 Part 2 (`A6`, `A7`):** `0` NaNs across `96/96` steps.
- **F4 Part A (`ExactRLVR` 6 arms):** `0` NaNs across `768/768` mini-batch updates (`4,494.31 s`).
- **F4 Part B (`THM-H10` 4 arms):** `0` NaNs across `96/96` rounds (`2,542.31 s`).

---

## 2. Benchmark 1 (`F1`): `mctx` `v_monotone_interior` on Official Pretrained `Pgx` AlphaZero Checkpoints *(PR_03 WITHDRAWN in `v0.9.1`)*

- **Withdrawal & Lean 4.36 Refutation (`v0.9.1`):** [`PR_03`](outreach_and_prs/PR_03_google_deepmind_mctx_monotone_interior.md) was **withdrawn in `v0.9.1`** after our 11-agent adversarial audit proved in Lean 4.36 ([`../../lean/ComparatorChallenges/GumbelMuZero/Challenge.lean`](../../lean/ComparatorChallenges/GumbelMuZero/Challenge.lean), `186L` spec / `604L` proof, `4` theorems, 6-kernel verified via `lake comparator --paranoid`) that `v_monotone_interior = max(v_mix, v_backup)` **violates Gumbel MuZero's policy-improvement guarantee** (`v_monotone_interior_violates_policy_improvement`): on the 3-action witness `pi = [0.45, 0.05, 0.50]`, `q = [0.2, 1.0, -1.0]`, `N = [1, 9, 0]` (`v_pi = -0.3600`), `v_monotone_interior` yields $\mathbb{E}_{\pi'}[q] = -0.3986$ (`rescale=True`) / $-0.5032$ (`rescale=False`) $< -0.3600 = v_\pi$, whereas unmodified `mctx` `v_mix` yields $+0.9204$ / $+0.7741 > v_\pi$. The earlier policy-improvement-lower-bound claim is retracted (renamed `v_monotone_interior_scalar_lower_bound`).
- **Receipt:** [`results/tier2_flagships/f1_mctx_pretrained_pgx_results.json`](results/tier2_flagships/f1_mctx_pretrained_pgx_results.json) (merged from [`f1_part1_go_othello_gardner.json`](results/tier2_flagships/f1_part1_go_othello_gardner.json) & [`f1_part2_hex.json`](results/tier2_flagships/f1_part2_hex.json)).
- **Runtime Stack:** `JAX 0.12.1`, `mctx 0.0.71`, `Pgx 2.6.0`, `1× H100`, live `mctx` parity `max_diff = 9.54e-8`; `N = 1,024` color-swapped duplicate games/cell (`512` 6-ply randomized openings, `temp = 2.5`), `0` fake truncation draws across all `117` distinct matchups (`119,808` unique games; `129` reported cells).
- **Complete Win/Loss Tally (`39` distinct `v_monotone_interior` vs `v_mix` cells):** **`3` paired-CI+ vs `5` paired-CI-** (`1` Wilson-CI+ vs `3` Wilson-CI-): paired-CI+ on `hex_v0` `n=64,m=16` (`+35.41` `[+20.56, +50.38]`, Wilson `[+14.03, +56.79]`), `gardner_chess_v0` CRN `m=16` (`+9.16` `[+1.07, +17.26]`), and `othello_v0` bias `+0.02` (`+14.26` `[+1.65, +26.91]`); paired-CI- on clean `go_9x9_v0` `n=32,m=16` (`-15.62` `[-22.93, -8.32]`), clean `othello_v0` `n=32,m=8` (`-15.28` `[-27.91, -2.69]`), and `othello_v0` bias `+0.05 / +0.10 / +0.20` (`-36.09 / -27.88 / -39.87`, all 3 also Wilson-CI-). Clean `go_9x9_v0` `n=32,m=8` (`+12.90` `[-3.1, +28.95]`) is non-significant.

### 2.1 Four-Game Pretrained AlphaZero Arena (`v_monotone_interior` & `v_exact` vs `v_mix`)

*(Elo differences reported with 95% paired CI in brackets; `v_mix` is current upstream `mctx` default. All cells have `fake_truncation_draws = 0`.)*

| Game (`Pgx` Model, Unique Openings) | Condition | `v_monotone_interior` vs `v_mix` Elo `[paired 95% CI]` | `v_monotone` vs `v_mix` Elo | `v_exact` (`use_mixed=False`) vs `v_mix` Elo `[paired 95% CI]` | Interior `v_mix < v_node` |
| :--- | :--- | --: | --: | --: | --: |
| **`go_9x9_v0`** (`82` act, `max_steps=165`, `435/512 = 84.96%` uniq) | Clean `n=16, m=16` | `+0.00` `[+0.0, +0.0]` | `-0.68` | `-4.75` `[-16.7, +7.2]` | `31.42%` |
| | Clean `n=32, m=16` | `-15.62` `[-22.9, -8.3]` | `-15.62` | `-7.47` `[-21.4, +6.4]` | `32.08%` |
| | Clean `n=64, m=16` | `+3.39` `[-14.2, +21.0]` | `+3.39` | **`-34.04`** `[-53.9, -14.4]` | `34.44%` |
| | Clean `n=32, m=8` *(deep int.)* | **`+12.90`** `[-3.1, +28.9]` | `+12.22` | **`-30.62`** `[-50.0, -11.4]` | `33.63%` |
| | CRN `gs=1.0` (`m=16` / `m=8`) | `-2.04` / `+1.36` | `+3.39` / `+15.62` | `-10.86` / `-15.62` | `30.2% / 32.8%` |
| | Bias stress (`+0.02 / +0.05 / +0.10 / +0.20`) | `-2.71 / +4.07 / -6.11 / -7.47` | `-2.71 / +4.07 / -6.11 / -7.47` | `-0.68 / -30.62 / -20.38 / +4.75` | `25.1%–26.3%` |
| **`othello_v0`** (`65` act, `max_steps=66`, `152/512 = 29.69%` uniq) | Clean `n=16, m=16` | `+2.38` `[-0.7, +5.4]` | `+2.38` | `+0.00` `[-8.9, +8.9]` | `17.00%` |
| | Clean `n=32, m=16` | `-6.11` `[-17.6, +5.4]` | `-6.11` | **`-44.00`** `[-64.1, -24.2]` | `21.80%` |
| | Clean `n=64, m=16` | `+1.70` `[-9.7, +13.1]` | `+1.70` | **`-29.25`** `[-48.0, -10.7]` | `24.00%` |
| | Clean `n=32, m=8` *(deep int.)* | `-15.28` `[-27.9, -2.7]` | `-15.28` | **`-60.66`** `[-77.2, -44.4]` | `20.70%` |
| | CRN `gs=1.0` (`m=16` / `m=8`) | `-0.68` / `-5.77` | `+7.81` / `-4.41` | `-7.81` / `-13.58` | `22.3% / 22.6%` |
| | Bias stress (`+0.02 / +0.05 / +0.10 / +0.20`) | `+14.26 / -36.09 / -27.88 / -39.87`¹ | `+14.26 / -36.09 / -27.54 / -39.87` | `-8.14 / -30.62 / `**`-90.91`**` / -32.67` | `23.6%–26.7%` |
| **`gardner_chess_v0`** (`1225` act, `max_steps=120`, `504/512 = 98.44%` uniq) | Clean `n=16, m=16` | `-1.02` `[-5.3, +3.2]` | `-1.02` | `-8.14` `[-16.6, +0.3]` | `28.70%` |
| | Clean `n=32, m=16` | `+2.71` `[-5.3, +10.8]` | `+2.71` | `-7.81` `[-19.4, +3.8]` | `30.20%` |
| | Clean `n=64, m=16` | `+0.68` `[-9.5, +10.9]` | `+0.68` | `-9.50` `[-21.5, +2.5]` | `31.30%` |
| | Clean `n=32, m=8` *(deep int.)* | `+2.04` `[-6.9, +11.0]` | `+2.38` | **`-20.72`** `[-31.8, -9.7]` | `30.00%` |
| | CRN `gs=1.0` (`m=16` / `m=8`) | **`+9.16`** `[+1.1, +17.3]` / `+6.11` | `+3.73` / `-7.47` | `-2.38` / `-10.86` | `29.8% / 29.6%` |
| | Bias stress (`+0.02 / +0.05 / +0.10`) | `-2.04 / +6.79 / +3.73` | `-1.36 / +6.79 / +4.07` | `-5.43 / -5.77 / -4.41` | `33.2%–36.1%` |
| **`hex_v0`** (`122` act, `max_steps=125`, `458/512 = 89.45%` uniq) | Clean `n=16, m=16` | `+0.00` `[+0.0, +0.0]` | `+0.00` | `+0.68` `[-7.0, +8.3]` | `0.00%` |
| | Clean `n=32, m=16` | `-3.39` `[-8.5, +1.8]` | `-3.39` | `-3.39` `[-15.4, +8.6]` | `24.73%` |
| | Clean `n=64, m=16` | **`+35.41`** `[+20.6, +50.4]`² | **`+35.41`** | `+8.82` `[-8.0, +25.6]` | `25.06%` |
| | Clean `n=32, m=8` *(deep int.)* | `+8.14` `[-4.2, +20.5]` | `+8.14` | `-14.94` `[-32.9, +3.0]` | `22.68%` |
| | CRN `gs=1.0` (`m=16` / `m=8`) | `-2.04` / `+8.82` | `-2.04` / `+0.68` | `-2.71` / `+1.36` | `25.4% / 23.8%` |
| | Bias stress (`+0.02 / +0.05 / +0.10 / +0.20`) | `-2.04 / -4.75 / -1.36 / -4.07` | `-2.04 / -4.75 / -1.36 / -4.07` | **`-25.83 / -19.02 / -21.74 / -12.22`** | `24.7%–27.0%` |

> ¹ *Othello stress & `v0.9.1` withdrawal note:* Under synthetic optimistic bias (`+0.05..+0.20`) on `othello_v0`, `v_monotone_interior` loses `-27.88` to `-39.87` Elo vs `v_mix` (all three Wilson-CI- and paired-CI-), alongside clean-arena paired-CI- losses on `go_9x9_v0` (`n=32, m=16`: `-15.62` `[-22.93, -8.32]`) and `othello_v0` (`n=32, m=8`: `-15.28` `[-27.91, -2.69]`). Combined with the Lean 4.36 policy-improvement counterexample (`v_monotone_interior_violates_policy_improvement`), [`PR_03`](outreach_and_prs/PR_03_google_deepmind_mctx_monotone_interior.md) was withdrawn in `v0.9.1`.
> ² `hex_v0` `n=64, m=16` (`564-0-460`): Wilson 95% CI `[+14.03, +56.79]`, paired 95% CI `[+20.56, +50.38]`.

### 2.2 Real-Game `go_9x9_v0` Tactical Blunder Probe (`256` Triggered Positions)

Scanning `512` real `go_9x9_v0` self-play states triggered interior `v_mix < v_node` on `389/512` (`75.98%`) positions (`mean v_node - v_mix = +0.0795`). Evaluating the first `256` triggered positions (`32`-sim / `m=8` probe tree vs `128`-sim PUCT reference):

| Arm | In-Tree Backup MAE vs PUCT-128 | In-Tree Best-PUCT-128 Starvation | In-Tree Best-Q Starvation | In-Tree Signed Gap vs PUCT-128 | Isolated `n=32` Raw-`v̂` Best-Unvisited | Isolated `n=32` Raw-`v̂` `v < v_node` Violations | Isolated `n=32` Exact-`v_π` Best-Unvisited | Isolated `n=32` Exact-`v_π` Violations |
| :--- | --: | --: | --: | --: | --: | --: | --: | --: |
| `v_mix` *(default)* | `0.1159` (`0.115854`) | `11.33%` | `14.06%` | `-0.0488` | `15.23%` | `4,248` (`55.31%`) | `19.53%` | `3,334` (`43.41%`) |
| `v_monotone_interior` *(withdrawn)* | `0.1196` (`0.119619`) | `0.00%` | `3.12%` (`4.5×` cut) | `-0.0426` | `1.17%` (`13.0×` cut) | `0` (`0.00%`) | `5.86%` (`3.3×` cut) | `0` (`0.00%`) |
| `v_exact` | `0.1158` (`0.115769`) | `11.33%` | `10.94%` | `-0.0534` | `4.30%` | `5,304` (`55.35%`) | `9.38%` | `7,681` (`43.41%`) |

*(Note: While `v_monotone_interior` lowered unvisited-action starvation on triggered states, its in-tree backup MAE vs PUCT-128 was slightly worse than unmodified `v_mix`: `0.1196` vs `0.1159`.)*

---

## 3. Benchmark 2 (`F2`): `U-Stein RL v2` (Cross-Shard Damped `P^{-2}` Horizon-Stratified James-Stein RL)

- **Deep RL Receipt:** [`results/tier2_flagships/f2_ustein_v2_deeprl_results.json`](results/tier2_flagships/f2_ustein_v2_deeprl_results.json) (`1× H100`, `5` seeds `[42..46]`, `batch_size = 256`, `K_shards = 8`, `2,266.9 s`, `status = completed`; reuses AdamW's `exp_avg_sq` with `0.0 MiB` extra optimizer state, while `ustein_v2.py` allocates persistent `3P` FP32 Welford buffers — see §3.3 for LLM buffer accounting vs `run_g3_s1`).
- **Lean 4 Proof:** [`../../lean/ComparatorChallenges/USteinRL/Challenge.lean`](../../lean/ComparatorChallenges/USteinRL/Challenge.lean) (`126L` spec / `327L` proof; 3 theorems verified across 6 kernels via `lake comparator --paranoid`).

### 3.1 Unit Proof & Numerical Verification (`unit_tests.passed = true`, `0.769 s`)

| Verification Check | Measured Value | Significance |
| :--- | --: | :--- |
| Streaming Welford FP64 max relative error (`fp32_buffer_sets = 3`) | **`8.43e-16`** *(FP32: `3.019e-7`)* | Exact streaming cross-shard U-statistic with `0.0 MiB` extra optimizer VRAM |
| BF16 direct `Δ` gradient vs naive `g_MC - g_GAE` subtraction rel err | **`0.00229`** vs **`11.01787`** | `4,811×` reduction in BF16 subtractive cancellation |
| Anti-confound unnormalized vs separate-z-scored `b²` mean | **`-0.41779`** vs **`+4.64899`** | Separate advantage z-scoring introduces positive bias; raw unnormalized stays unbiased |
| Anisotropic `U12` separation (`damped P^{-2}` vs `P^{-1}` vs `Euclidean`) | **`-3,256.80`** vs `+324.72` vs **`+720.74`** | Damped `P^{-2}` detects preconditioned reversal where Euclidean sees positive alignment |
| Zero-ratchet recovery (`w` under `POMDP → Dense → Dense`) | **`[0.0, 0.9347, 0.9722]`** | Retires Tier-1 `u_gae` ratchet (`DelayedChain` step 1–2: `[0.0, 0.0]`; `HighVarDense` tail: `0.9678`) |

### 3.2 Complete 5-Seed × 6-Arm × 4-Environment Deep RL Benchmark

| Environment (`T`, iters) | Arm | Final Return (`± SE`) | AUC Return | Tail `w_early / w_late` | Paired `t`-Test (`ustein_v2_p2_2str` vs Arm) |
| :--- | :--- | --: | --: | :-: | :--- |
| **`DelayedChain-POMDP`** (`T=32`, `140` iters) | `coupled_gae_095` | `0.7371 ± 0.0002` | `0.7047` | `1.00 / 1.00` | `+4.0914`, `t = 1391.8`, **`p < 1e-6`** |
| | `vc_ppo_100_095` | `0.7335 ± 0.0014` | `0.7019` | `1.00 / 1.00` | `+4.0950`, `t = 2007.6`, **`p < 1e-6`** |
| | `mc_lam1` | **`4.8485 ± 0.0011`** | `4.4666` | `0.00 / 0.00` | `-0.0200`, `t = -8.10`, `p = 0.0013` *(parity within `0.4%`; `U-Stein` leads AUC)* |
| | **`ustein_v2_p2_2str`** | **`4.8285 ± 0.0032`** | **`4.4858`** | `0.94 / 0.91` | *(step 1–2 `w_early = [0.054, 0.000]`)* |
| | `ustein_v2_euc_2str` | `4.8323 ± 0.0042` | `4.4796` | `0.93 / 0.92` | `-0.0039`, `p = 0.418` |
| | `ustein_v2_global_1str` | `4.0041 ± 0.8170` | `3.5643` | `0.84 / 0.84` | `+0.8244`, `p = 0.370` *(1-stratum seed variance degradation)* |
| **`HighVarDense-T128`** (`T=128`, `160` iters) | `coupled_gae_095` | **`30.1329 ± 0.1015`** | `26.0621` | `1.00 / 1.00` | `-0.6074`, `p = 0.0294` *(tracks within `2.0%`)* |
| | `vc_ppo_100_095` | `30.1113 ± 0.1047` | **`26.1088`** | `1.00 / 1.00` | `-0.5858`, `p = 0.0051` |
| | `mc_lam1` | `26.0298 ± 0.2138` | `22.2065` | `0.00 / 0.00` | **`+3.4957`**, `t = 22.42`, **`p = 2.3e-5`** |
| | **`ustein_v2_p2_2str`** | **`29.5255 ± 0.0870`** | `25.6251` | `0.91 / 0.90` | *(lowest SE across all 6 arms; exceeds `MC`)* |
| | `ustein_v2_euc_2str` | `29.5160 ± 0.1569` | `25.6638` | `0.82 / 0.74` | `+0.0095`, `p = 0.951` |
| | `ustein_v2_global_1str` | `29.8584 ± 0.1415` | `25.8805` | `0.86 / 0.86` | `-0.3329`, `p = 0.0480` |
| **`VelocityMasked-CartPole-Delayed`** (`T=96`, `160` iters) | `coupled_gae_095` | `39.5844 ± 1.2658` | `39.3273` | `1.00 / 1.00` | **`+18.7165`**, `t = 19.27`, **`p = 4.3e-5`** |
| | `vc_ppo_100_095` | `40.2552 ± 1.6263` | `39.0011` | `1.00 / 1.00` | **`+18.0457`**, `t = 14.93`, **`p = 1.2e-4`** |
| | `mc_lam1` | **`58.6795 ± 0.3207`** | `46.8261` | `0.00 / 0.00` | `-0.3787`, `p = 0.485` *(statistical tie; `U-Stein` #1 AUC)* |
| | **`ustein_v2_p2_2str`** | **`58.3008 ± 0.6613`** | **`48.2794`** | `0.74 / 0.92` | **#1 AUC overall**; early `MC` + late `GAE` split |
| | `ustein_v2_euc_2str` | `56.7601 ± 0.9817` | `47.6287` | `0.74 / 0.91` | `+1.5407`, `p = 0.242` |
| | `ustein_v2_global_1str` | `46.1334 ± 1.7644` | `42.5856` | `0.87 / 0.87` | **`+12.1674`**, `t = 9.29`, **`p = 7.5e-4`** |
| **`Anisotropic-Curvature-Control`** (`T=32`, `140` iters) | `coupled_gae_095` | `3.2290 ± 0.0255` | `3.0899` | `1.00 / 1.00` | **`+3.7487`**, `t = 9.73`, **`p = 6.3e-4`** |
| | `vc_ppo_100_095` | `3.6237 ± 0.3621` | `3.2720` | `1.00 / 1.00` | **`+3.3540`**, `t = 7.48`, **`p = 1.7e-3`** |
| | `mc_lam1` | **`7.3650 ± 0.0093`** | `6.6069` | `0.00 / 0.00` | `-0.3873`, `p = 0.371` *(statistical tie)* |
| | **`ustein_v2_p2_2str`** | **`6.9777 ± 0.3933`** | **`6.1820`** | `0.68 / 0.94` | **Only adaptive arm solving anisotropic curvature** |
| | `ustein_v2_euc_2str` | `4.1512 ± 0.5246` | `3.5388` | `0.40 / 0.74` | **`+2.8265`**, `t = 3.44`, **`p = 0.0264`** |
| | `ustein_v2_global_1str` | `3.5663 ± 0.3590` | `3.1961` | `0.79 / 0.79` | **`+3.4114`**, `t = 7.44`, **`p = 1.7e-3`** |

### 3.3 Actor-Critic LLM RLVR Benchmarks (`gsm8k_clean_ac` & `toolmath_flaky_repl_v2`)

- **Canonical Merged Receipt:** [`results/tier2_flagships/f2_ustein_v2_llm_results.json`](results/tier2_flagships/f2_ustein_v2_llm_results.json) (preserving all three untouched source receipts: [`f2_ustein_v2_llm_gsm8k_arms1_5.json`](results/tier2_flagships/f2_ustein_v2_llm_gsm8k_arms1_5.json), [`f2_ustein_v2_llm_gsm8k.json`](results/tier2_flagships/f2_ustein_v2_llm_gsm8k.json), and [`f2_ustein_v2_llm_toolmath.json`](results/tier2_flagships/f2_ustein_v2_llm_toolmath.json)).
- **Architecture, Buffer Accounting & Unit Checks (`unit_tests.passed = true`):** Dual-LoRA Actor-Critic on `Qwen/Qwen2.5-1.5B-Instruct` (`36,929,536` actor + `18,466,305` dedicated critic params; `0.0 MiB` extra base-model or AdamW optimizer state, while `ustein_v2.py` allocates persistent `3P` FP32 Welford buffers [`422.6 MiB` on `36.93M` actor LoRA params], distinct from `run_g3_s1`'s `0.0 MiB` persistent / `~7P` [`~800 MiB`] transient buffer), right-repacked training tensors (`right_repack_zero_left_pad = true`), `vapo_alpha = 0.25`, `batch_prompts = 16`, `G = 8`, `μ = 4`, `32` RL steps, `N_eval = 128` greedy (`temp = 0.0`, single-seed directional probes), `0` NaN grad skips across all arms. Built-in uncentered TD bias check verified `exact_future_len_td_bias: VAPO = -0.05474 vs LOO = -0.00553` (`9.9×` cut). *(Retraction note, `v0.9.1`: the `compute_within_prompt_cov_bias` estimator used during this `v0.8.0` run centered weights within each prompt group, which injected a `-1/(G-1)` / `-(1/G)` coupling bias because sibling LOO weights depend on $L_i$; its logged `+0.00503` ToolMath reading is retracted as a zero-leakage check. The bug is now fixed via leave-prompt-out centering in [`run_f2_ustein_v2_llm.py`](tier2_flagships/run_f2_ustein_v2_llm.py).)*

#### (a) `gsm8k_clean_ac` — Clean Single-Turn Math (`6/6` Arms Completed `32/32`, `1× H200`, Single-Seed `n = 128`)

Warm-start: `40` steps, `warmstart_train_r2 = 0.5150`, **held-out `warmstart_val_r2 = 0.2514`** (`R² >= 0.35` gate `True` passed only via `train_r2 = 0.5150`). Step-0 greedy eval (`n = 128`): `pass@1 = 0.6016`, `mean_len = 277.9` tok. All `6/6` arms exceed Step-0 across all evaluation checkpoints, retiring the Tier-1 `E1.3` cold-start confound.

| Arm | Step 8 | Step 16 | Step 24 | Final Step 32 (`Δ` vs Step-0) | Peak (`Step`) | Mean Eval AUC (`8..32`) | Mean / Final KL | Wall Time (`s/step`) | Tail `R²` | NaNs |
| :--- | --: | --: | --: | --: | --: | --: | --: | --: | --: | :-: |
| `gae_095` | `0.6875` | `0.6953` | `0.6797` | `0.6484` (`+4.69 pp`) | `0.6953` (`16`) | `0.6777` | `0.0312 / 0.0733` | `890.3 s` (`27.8 s`) | `0.1373` | `0` |
| `vc_ppo` | `0.6875` | `0.6406` | `0.6797` | `0.6406` (`+3.91 pp`) | `0.6875` (`8`) | `0.6621` | `0.0334 / 0.0392` | `895.5 s` (`28.0 s`) | `0.2101` | `0` |
| `mc_100` | `0.6797` | `0.6719` | `0.6406` | `0.6875` (`+8.59 pp`) | `0.6875` (`32`) | `0.6699` | `0.0068 / 0.0083` | `903.6 s` (`28.2 s`) | `0.3045` | `0` |
| `vapo_len_adaptive` | `0.6719` | `0.6562` | `0.6719` | `0.6797` (`+7.81 pp`) | `0.6797` (`32`) | `0.6699` | `0.0212 / 0.0352` | `895.8 s` (`28.0 s`) | `0.2542` | `0` |
| `causal_loo_lambda` | `0.6641` | `0.6875` | `0.6797` | `0.6875` (`+8.59 pp`) | `0.6875` (`16,32`) | `0.6797` | `0.0153 / 0.0269` | `895.9 s` (`28.0 s`) | `0.2383` | `0` |
| `ustein_v2_p2_2str`¹ | `0.7109` | `0.6797` | `0.6562` | `0.6328` (`+3.12 pp`, dead-last) | `0.7109` (`8`) | `0.6699` | `0.0323 / 0.0542` | `1,311.4 s` (`41.0 s`, `+47.3%`) | `0.2146` | `0` |

> ¹ *Bit-for-bit merge provenance:* `ustein_v2_p2_2str` reached step `16/32` before timeout in [`f2_ustein_v2_llm_gsm8k_arms1_5.json`](results/tier2_flagships/f2_ustein_v2_llm_gsm8k_arms1_5.json) and completed `32/32` in [`f2_ustein_v2_llm_gsm8k.json`](results/tier2_flagships/f2_ustein_v2_llm_gsm8k.json) (`mean_w_early = 0.8916`, `mean_w_late = 0.8840`), verified bit-for-bit identical across all `step_logs[0..15]` and eval checkpoints `0, 8, 16`.
>
> *Summary (`gsm8k_clean_ac`):* `causal_loo_lambda` ties `mc_100` for #1 final pass@1 (`0.6875`, `88/128`, `+1/128` vs `vapo_len_adaptive` `87/128`, Fisher `p = 1.00`) and leads mean eval AUC (`0.6797`) at `-27.8%` lower mean KL (`0.0153` vs `0.0212`). `ustein_v2_p2_2str` reached the highest single-checkpoint peak (`0.7109`) at step 8 before finishing **dead-last at step 32 (`0.6328`, `81/128`)** with `+47.3%` wall-clock overhead vs `gae_095` (`1,311.4 s` vs `890.3 s`; `+45.1%–47.3%` vs non-U-Stein arms).

#### (b) `toolmath_flaky_repl_v2` — Synthetic 4-Template Arithmetic Flaky-REPL Multi-Turn Tool-Use (`p_env = 0.45`, `1× H100`, Single-Seed `n = 128`)

Environment calibration: synthetic 4-template arithmetic task, `40`-step warm-start (`warmstart_train_r2 = 0.2618`, **held-out `warmstart_val_r2 = 0.2271`, `warmstart_r2_gate_035 = False`**), Step-0 greedy eval (`n = 128`): `pass@1 = 0.6328`, `tool_rate = 75.8%`, `direct_acc = 35.5%`, `tool_ok_acc = 76.5%`, `tool_fail_acc = 67.4%`, and `L_fail / L_ok = 4.93` (`352.7` vs `71.6` tok).

| Arm (`Steps`) | Step 8 (`Tool`) | Step 16 (`Tool`) | Step 24 (`Tool`) | Final Step 32 (`Δ` / `Tool`) | Mean Eval AUC (`8..32`) | Mean / Final KL | Wall Time (`s/step`) | Final Len | NaNs |
| :--- | --: | --: | --: | --: | --: | --: | --: | --: | :-: |
| `vapo_total_len` (`32/32`) | `0.6484` (`25.0%`) | `0.7344` (`69.5%`) | `0.8281` (`56.2%`) | `0.8906` (`+25.78 pp` / `75.0%`) | `0.7754` | `0.0672 / 0.1066` | `1,031.6 s` (`32.2 s`) | `157.2` | `0` |
| `causal_loo_lambda` (`32/32`) | `0.6797` (`100.0%`) | `0.8047` (`93.0%`) | `0.8906` (`100.0%`) | `0.8984` (`+26.56 pp` / `100.0%`) | `0.8184` | `0.0595 / 0.0622` | `1,162.4 s` (`36.3 s`) | `148.4` | `0` |
| `ustein_v2_p2_2str` (`32/32`) | `0.8281` (`75.0%`) | `0.7969` (`75.0%`) | `0.8359` (`100.0%`) | `0.8906` (`+25.78 pp` / `75.0%`) | `0.8379` | `0.0501 / 0.0931` | `1,662.6 s` (`52.0 s`, `+43.0%–61.2%`) | `171.8` | `0` |
| `mc_100` (`16/32`, timeout²) | **`0.8594`** (`75.0%`) | **`0.8125`** (`75.0%`) | — | — *(partial `16/32`)* | `0.8359` *(8, 16)* | `0.0092 / 0.0236` | *(timeout @ 16/32)* | `160.4` | `0` |

> ² *Timeout note (`mc_100`):* `vapo_total_len`, `causal_loo_lambda`, and `ustein_v2_p2_2str` completed `32/32` steps; `mc_100` led all four arms at step 8 (`0.8594`) and step 16 (`0.8125`) before hitting the 80-minute hard SPOT timeout (`exit_code = 124` on `formalrl-f2-llm-toolmath-20261213-113935`) and is recorded verbatim as `status = "partial_timeout", steps_completed = 16`.
>
> *Summary & Caveats (`toolmath_flaky_repl_v2`):*
> - **Synthetic design & single-seed final margin:** `toolmath_flaky_repl_v2` is a synthetic 4-template arithmetic environment with `warmstart_val_r2 = 0.2271` (`gate = False`). At step 32, `causal_loo_lambda` (`115/128 = 0.8984`) leads `vapo_total_len` (`114/128 = 0.8906`) and `ustein_v2_p2_2str` (`114/128 = 0.8906`) by `1/128` (Fisher exact `p = 1.00`), while `mc_100` led at both completed checkpoints (`0.8594` step 8, `0.8125` step 16) before timeout.
> - **`causal_loo_lambda` vs `vapo_total_len` (`4/4` checkpoints):** Ahead by `+3.12 / +7.03 / +6.25 / +0.78 pp` at steps `8 / 16 / 24 / 32`, avoiding VAPO's step-8 tool-adoption dip (`100.0%` vs `25.0%`, ending `100.0%` vs `75.0%`), reducing final-step KL by `-41.6%` (`0.0622` vs `0.1066`; `-11.5%` mean KL), and generating shorter final responses (`148.4` vs `157.2` tok). The logged `compute_within_prompt_cov_bias` reading (`+0.00503` for `causal_loo_lambda` vs `-0.01386` for `vapo_total_len`) is retracted in `v0.9.1` due to the in-group centering `-1/(G-1)` / `-(1/G)` bias bug (now fixed via leave-prompt-out centering in `run_f2_ustein_v2_llm.py`).
> - **`ustein_v2_p2_2str` wall-clock overhead & 32-step AUC:** Achieved `0.8379` 32-step eval AUC (`0.0501` mean KL, live `w_early: 0.90 → 0.44 → 1.00 → 0.33`, `w_late: 1.00 → 0.80 → 1.00 → 0.79`) at `+43.0%` wall-clock overhead vs `causal_loo_lambda` (`1,662.6 s` vs `1,162.4 s`) and `+61.2%` vs `vapo_total_len` (`1,031.6 s`), with `422.6 MiB` persistent `3P` FP32 Welford buffers in `ustein_v2.py`.

---

## 4. Benchmark 3 (`F3`): Confound-Free Full-Weight 1.54B BF16 `E1.1 v2` TRL Overlong Masking

- **Canonical Merged Receipt:** [`results/tier2_flagships/f3_e11_v2_gsm8k_s42.json`](results/tier2_flagships/f3_e11_v2_gsm8k_s42.json) (preserving source parts untouched: [`f3_e11_v2_gsm8k_s42_part1_A1_A5.json`](results/tier2_flagships/f3_e11_v2_gsm8k_s42_part1_A1_A5.json) & [`f3_e11_v2_gsm8k_s42_part2_A6_A7.json`](results/tier2_flagships/f3_e11_v2_gsm8k_s42_part2_A6_A7.json)).
- **Lean 4 Proof:** [`../../lean/ComparatorChallenges/OverlongMasking/Challenge.lean`](../../lean/ComparatorChallenges/OverlongMasking/Challenge.lean) (`59L` spec / `114L` proof; 4 theorems verified across 6 kernels).
- **Setup:** Full-weight `1,543,714,304`-param BF16 `Qwen/Qwen2.5-1.5B-Instruct` + FP32 master AdamW (`lr = 2e-6`), `1× H200`, `48` steps, `G = 8`, `batch_prompts = 16`, `μ = 2` disjoint mini-batches, `L_cache = 48`, `N_eval = 128` greedy (`temp = 0.0`), `seed = 42`. Unit assertions passed (`keep_theorem_residual = 4.16e-17`, `drop_theorem_residual = 5.55e-17`, `orthogonal_single_factor_verified = true`).

| Arm (Single-Factor Orthogonal Edge) | `L_max` | Step-0 Pass@1 (`P_trunc`) | Final Pass@1 (`Δ`) | Eval `P_trunc` | Eval `q_drop` | Mean Len | `2×L_max` Pass@1 | Train-Tail `J` | NaN Steps |
| :--- | :-: | --: | --: | --: | --: | --: | --: | --: | :-: |
| `A1_unmasked_std_const` *(baseline)* | `400` | `0.6172` (`13.28%`) | **`0.6719`** (`+5.47 pp`) | `0.0312` | `0.6936` | `214.7` | `0.6875` | `0.7474` | `0` |
| `A2_trl_keep_std_const` *(+`KEEP` only)* | `400` | `0.6172` (`13.28%`) | `0.0078` (`-60.94 pp`) | `0.8125` | `0.0417` | `378.8` | `0.0156` | `0.0221` | `2` |
| `A3_drop_std_const` *(`KEEP → DROP`)* | `400` | `0.6172` (`13.28%`) | `0.5938` (`-2.34 pp`) | `0.2812` | **`0.8261`** | `314.7` | **`0.7656`** | `0.6771` | `2` |
| `A4_trl_keep_sop_std_const` *(`A2` + SOP)* | `400` | `0.6172` (`13.28%`) | `0.0000` (`-61.72 pp`) | `0.2266`¹ | `0.0000` | `208.0` | `0.0000` | `0.0013` | `2` |
| `A5_trl_keep_sop_std_active` *(TRL docs)* | `400` | `0.6172` (`13.28%`) | **`0.0000`** (`-61.72 pp`) | `0.0078`¹ | `0.0000` | `117.0` | `0.0000` | `0.0013` | `2` |
| `A6_unmasked_sop_std_const` *(matched step-12)* | `400` | `0.6172` (`13.28%`) | **`0.6875`** (`+7.03 pp`)² | `0.0469` | `0.7213` | `248.7` | — | — | **`0`** |
| **`A6_unmasked_sop_std_const`** *(full 48 steps)* | `368`³ | `0.5938` (`21.09%`) | **`0.6797`** (`+8.59 pp`) | **`0.0234`** | `0.6960` | `210.6` | `0.6719` | **`0.7904`** | **`0`** |
| **`A7_unmasked_sop_loo_const`** *(`std → LOO`)* | `368`³ | `0.5938` (`21.09%`) | **`0.6406`** (`+4.69 pp`) | **`0.0000`** | `0.6406` | `141.4` | `0.6719` | `0.7513` | **`0`** |

> ¹ *Degradation dynamics (`A4`/`A5`):* Both arms reach `0.0000` Pass@1 with `89.06%` eval truncation at step 24 (`len = 384.0` / `387.4`) before degenerating into short outputs by step 48 (`KL = 2.43` / `3.09`).
> ² *Matched `L_max = 400` step-12 checkpoint:* `A6` (`0.6875`, `4.69%` trunc, `nan = 0`) exceeds matched `A4` (`0.3359`) by `+35.16 pp` and `A5` (`0.1719`) by `+51.56 pp` at identical `L_max = 400`.
> ³ *`part2_calibration_note`:* Part 2 (`A6`, `A7`) ran under the cuDNN SDPA `#196678` guard (`total_nan_steps = 0`), tightening the 24-prompt CoT p75 calibration (`L_max: 400 → 368`, `sop_threshold: 352 → 320`, `L_cache = 48` unchanged) so Step-0 was harder (`P_trunc: 21.09%` vs `13.28%`, `Pass@1: 0.5938` vs `0.6172`). From this start, `A6` reached `67.97%` (`+8.59 pp`, `train_tail_J = 0.7904`) and `A7` reduced eval truncation to `0.00%` from step 24 through step 48.

---

## 5. Benchmark 4 (`F4`): Full-Weight 1.54B BF16 `ExactRLVR`, `THM-H10` Keyed SR, & Contact Optimizer Split

All three F4 sub-studies trained full-weight **`1,543,714,304`-parameter BF16 `Qwen/Qwen2.5-1.5B-Instruct`** (zero LoRA) on 4-tier graded GSM8K on `1× H200`. Unit assertions verified `on_policy_max_diff(GSPO, GRPO) = 7.45e-9`, `on_policy_max_diff(LUSPO-Const, 1/L_0) = 7.45e-9`, `contact_vs_exact_max_diff = 0.042184`, `rtn_tiny_step_survival = 0.0`, and `keyed_sr_128seed_survival = 0.9898`.

### 5.1 Part A: `ExactRLVR` 6-Arm Orthogonal Ladder (`total_nan_steps = 0`, `4,494.31 s`)

- **Receipt:** [`results/tier2_flagships/f4_part_a_exactrlvr.json`](results/tier2_flagships/f4_part_a_exactrlvr.json) (`32` rollout rounds × `4` disjoint mini-batches = `128` opt steps, `lr = 1e-6`, `L_0 = 310.0`, `c_0 = 2.8993`, `max_new = 384`, `N_eval = 128` greedy; Step-0 `graded = 0.5625`, `pass@1 = 0.6328`, `2×L_max pass@1 = 0.7031`).

| Arm | Mechanism (Single-Factor Ladder) | Final Graded (`Δ`) | Final Pass@1 (`Δ`) | `2×L_max` Pass@1 | Final Len (`gap w−c`) | Eval KL | Off-Policy `active_clip` | NaNs |
| :--- | :--- | --: | --: | --: | --: | --: | --: | :-: |
| `B0_grpo_tok_std` | `1/\|o_i\|`, tok clip `0.2`, `group_std` *[Contact]* | `0.6938` (`+13.12 pp`) | `0.6484` (`+1.56 pp`) | `0.6719` | `222.7` (`+37.0`) | `0.0462` | `0.20%` | `0` |
| `B2_dr_grpo_const_loo` | `1/L_0`, tok clip `0.2`, `c_0·LOO` *[Level-0]* | `0.7195` (`+15.70 pp`) | `0.6484` (`+1.56 pp`) | `0.7031` | `222.9` (`+56.3`) | `0.0716` | `0.38%` | `0` |
| `B3_gspo_seq_std` | `1/\|y_i\|`, GSPO seq clip `3e-4/4e-4`, `std` *[Contact]* | `0.7617` (`+19.92 pp`) | `0.7109` (`+7.81 pp`) | `0.6875` | `216.4` (`+44.6`) | `0.0546` | `44.01%` | `0` |
| `B4_luspo_const_std` | `B3` with `1/\|y_i\| → 1/L_0` via `sg(\|y\|/L_0)` | `0.7520` (`+18.95 pp`) | `0.7031` (`+7.03 pp`) | `0.7188` | `220.4` (`+49.4`) | `0.0400` | `43.86%` | `0` |
| **`B5_exact_rlvr_core`** | **`B4` with `std → c_0·LOO` (`ExactRLVR`)** | **`0.7656` (`+20.31 pp`)** | **`0.7188` (`+8.59 pp`)** | **`0.7344`** | `219.2` (`+56.5`) | `0.0533` | `45.43%` | **`0`** |
| `B6_exact_rlvr_thm_e9_lp` | `B5` + `THM-E9` exact length price (`β_lp=0.05`) | `0.7469` (`+18.44 pp`) | `0.7109` (`+7.81 pp`) | `0.7031` | `223.6` (`+41.2`) | `0.0610` | `47.25%` | `0` |

**Summary:** `B5_exact_rlvr_core` ranks #1 across all three headline quality metrics (`0.7656` graded, `0.7188` pass@1, `0.7344` `2×L_max` pass@1, `+7.19 pp` graded and `+7.03 pp` pass@1 over `B0_grpo_tok_std`) with `0` NaNs, while `B6` reduces the wrong-minus-correct length gap among sequence-clipped arms (`41.2` vs `56.5` tok).

### 5.2 Part B: `THM-H10` Stateless Keyed SR 4-Arm Precision Sub-Ladder (`total_nan_steps = 0`, `2,542.31 s`)

- **Primary Log Receipt:** [`results/tier2_flagships/remote_formalrl-t2-f4-h10-092724_receipt.txt`](results/tier2_flagships/remote_formalrl-t2-f4-h10-092724_receipt.txt) (`lr = 1.5e-6`, `24` rounds, Step-0 `graded = 0.5426`, `pass@1 = 0.5938`, `total_nan_steps = 0`).
  > *Provenance hygiene note:* Because the Part B (`f4-h10-092724`) and Part C (`f4-opt-094435`) H200 VMs ran concurrently and rsynced to the shared default path `f4_exactrlvr_and_h10.json`, the later `f4_part_b_thm_h10.json` snapshot captured Part C's in-progress state; all Part B numbers below are verbatim from the complete Part B primary run receipt [`remote_formalrl-t2-f4-h10-092724_receipt.txt`](results/tier2_flagships/remote_formalrl-t2-f4-h10-092724_receipt.txt) (which exited `0` after completing all 4 arms × 24 rounds in `2,542.31 s`).

| Arm | Extra Weight Memory | Rnd 6 Graded | Rnd 18 Graded | Rnd 24 Graded (`Δ` vs Step-0) | Rnd 24 Pass@1 | Rnd 24 KL | Update Survival (`surv` / `dp_surv`) | SR Overhead | NaNs |
| :--- | --: | --: | --: | --: | --: | --: | :-: | --: | :-: |
| `B7a_pure_bf16_rtn` *(no master, RTN)* | `0 B` | `0.5570` | `0.5773` | `0.5848` (`+4.22 pp`) | `0.6328` | `0.00199` | `0.009 / 0.009` | `0.0 ms` | `0` |
| **`B7b_thm_h10_keyed_sr`** *(0-byte SR)* | **`0 B`** | `0.7109` | `0.6895` | **`0.7106` (`+16.80 pp`)** | **`0.6484`** | `0.11925` | **`1.000 / 1.000`** | `343.4 ms` | **`0`** |
| `B7c_thm_h10_sr_fp32_down` *(hybrid)* | `FP32 down_proj` | `0.7145` | **`0.7316`** | `0.6922` (`+14.96 pp`) | `0.6094` | `0.13690` | `0.816 / 0.354` | `292.4 ms` | `0` |
| `B7d_fp32_master_oracle` *(full master)* | `+6.17 GB` | `0.5863` | `0.7102` | `0.7395` (`+19.69 pp`) | `0.6953` | `0.08172` | `0.366 / 0.380` | `0.0 ms` | `0` |

**Summary:** Pure BF16-RTN loses `99.1%` of `lr = 1.5e-6` updates (`surv = 0.009`, `+4.22 pp`). `THM-H10` Stateless Keyed SR (`B7b`) restores `1.000` update survival (`dp_surv = 1.000`) at zero extra master-weight memory, reaching `+16.80 pp` graded (`4.0×` larger gain than BF16-RTN, recovering `85.3%` of the `+6.17 GB` FP32-master oracle gain) with `0` NaNs.

### 5.3 Part C: `AdamW / RMSProp / Muon` Optimizer Comparison (`3,101.36 s`; Part C(i) Split Claim Retired in `v0.9.1`)

- **Receipt:** [`results/tier2_flagships/f4_part_c_contact_opt.json`](results/tier2_flagships/f4_part_c_contact_opt.json).
- **Sub-Experiment C(i) — Real 1.54B LLM Exact Field & 14-Layer Spectral Probe (`68.55 s`, `nan = 0`; `132.3×` split claim RETIRED in `v0.9.1`):**
  - Analytic optimum: `J* = 0.99962`, `E[L]* = 3,567.08` tok; calibrated LRs: `AdamW = 1.13e-6`, `RMSProp = 1.13e-6`, `Muon = 3.584e-5`.
  - **`loo_const` (Level-0 Exact):** `AdamW` `J=0.99964` (`E[L]=3598.77`, `gnorm=1.9e-5`, `12` steps), `RMSProp` `J=0.99967` (`3598.85`, `gnorm=1.7e-5`, `8` steps), `Muon` `J=1.00000` (`3599.98`, `gnorm=2e-6`, `5` steps) → `J_spread = 0.00036`, `E[L]_spread = 1.21` tok.
  - **`grpo_1_over_L` (Contact `1/|o_i|`) — RETIRED SPLIT:** `AdamW` converged to `J = 0.99980` (`E[L] = 3598.70`, `gnorm = 0.000136`, `52` steps) and `Muon` converged to `J = 0.99986` (`3599.21`, `gnorm = 0.000162`, `6` steps), agreeing to `6e-5`. `RMSProp` hit the `300`-step budget **unconverged** (`J = 0.95225`, `E[L] = 3419.90`, `final_logit_grad_norm = 0.005606`, `41.2×` `AdamW`'s gradient norm). Accordingly, the raw `J_spread = 0.04761` (`132.3×`) and `E[L]_spread = 179.31` tok numbers are **retired in `v0.9.1`** as an optimizer under-convergence artifact, not a contact equilibrium split. (Confirmed in `G4-S1` Part B(ii), where converged `AdamW`, `RMSProp`, and `Muon` on Layer-27 SwiGLU + `lm_head` showed zero optimizer split: `max_policy_split = 0.00072` vs `exact_loo 0.00070`.)
  - **14-layer `q_proj` spectral probe:** `median κ_top10 = 4.396`, `median eff_rank = 16.99`, `mean cos(∇U, v) = 0.9339` vs `cos(∇U, Adam·v) = 0.4364` and `cos(∇U, Polar·v) = 0.3405`.
- **Sub-Experiment C(ii) — Online `2 × 3` Full-Weight BF16 Factorial (`40` steps, `G = 4`, `β_KL = 0.08`, Step-0 `graded = 0.4535`, `pass@1 = 0.4766`, `3` pre-guard NaNs, single-seed `n = 128`):**

| Optimizer (`lr = 2e-6`) | `ExactRLVR` Eval Graded / Pass@1 / Train-Tail Graded | `ContactGRPO` Eval Graded / Pass@1 / Train-Tail Graded | `ExactRLVR` Advantage (`Eval` / `Train-Tail`) | Eval KL (`Exact` / `Contact`) |
| :--- | --: | --: | --: | --: |
| **`AdamW`** | **`0.6484`** / **`0.6094`** / **`0.6289`** | `0.6281` / `0.5938` / `0.5431` | **`+2.03 pp`** / **`+8.58 pp`** | `0.0161` / `0.0098` |
| **`RMSProp`** | **`0.6344`** / `0.6016` / **`0.6077`** | `0.6289` / `0.6016` / `0.5123` | **`+0.55 pp`** / **`+9.53 pp`** | `0.0162` / `0.0144` |
| **`Muon`** | **`0.5254`** / `0.5000` / **`0.4338`** | `0.5242` / `0.5000` / `0.4134` | **`+0.12 pp`** / **`+2.03 pp`** | `0.0026` / `0.0017` |

**Summary:** `ExactRLVR` exceeds `ContactGRPO` across `3/3` optimizers on both eval graded reward and train-tail graded reward (up to `+9.53 pp` train-tail). *(Note: at un-retuned `lr = 2e-6`, `Muon` moved minimally — `eval_kl = 0.0017–0.0026` — so raw online dispersion `0.123` vs `0.105` reflects Muon's smaller step size; Part C(i)'s `132.3×` split claim is retired in `v0.9.1` because RMSProp stopped unconverged at step `300`.)*

---

## 6. Benchmark 5 (`F5`): `0`-NaN `TRL KTOTrainer` `Clamp-after-EMA`

- **Receipt:** [`results/tier2_flagships/f5_trl_kto_clamp_after_ema.json`](results/tier2_flagships/f5_trl_kto_clamp_after_ema.json) (`1× H100 80GB HBM3`, `1,543,714,304` full-weight BF16 params + FP32 master weights, `bs = 4 × grad_accum = 16 = 64`, `48` steps × `4` arms × `2 β` = `384/384` updates, **`total_nan_steps = 0`**, `869.12 s`).
- **Lean 4 Proof:** [`../../lean/ComparatorChallenges/KTO/Challenge.lean`](../../lean/ComparatorChallenges/KTO/Challenge.lean) (`64L` spec / `383L` proof; 5 theorems verified across 6 kernels).
- **Stationary Unit Benchmark (`true_kl = 0.2`, `σ = 1.0`, `γ = 0.9`):** `trl_microbatch_clamp` bias `+0.30818` (`std = 0.64338`) and `ema_after_clamp` bias `+0.30821` vs **`clamp_after_ema` bias `+0.02351` (`13.1×` lower) and `std = 0.06376` (`10.09×` lower)**, matching `global_batch_oracle` (`+0.02907`).

| `β` | Arm | Micro-batch `z_0` Innov. Std | Step `z_0` Innov. Std | Bias vs Global Clamped `z_0` | Bias vs True On-Policy KL | Final Pref Acc (`N=128`) | Final On-Policy KL | NaNs |
| :-: | :--- | --: | --: | --: | --: | --: | --: | :-: |
| `0.1` | `trl_microbatch_clamp` | `6.760` | `1.662` | `+2.671` | `-15.183` | `1.0000` | `21.47` | `0` |
| `0.1` | `ema_after_clamp` | `0.510` | `0.905` | `+2.956` | `-13.086` | `1.0000` | `18.58` | `0` |
| `0.1` | **`clamp_after_ema` (`γ=0.9`)** | **`0.132`** (**`51.1×` cut**) | **`0.312`** (`5.3×` cut) | **`+0.021`** (**`125×` cut**) | `-15.615` | **`1.0000`** | `21.59` | **`0`** |
| `0.1` | `global_batch_oracle` *(ref)* | `0.050` | `0.205` | `0.000` | `-16.961` | `1.0000` | `22.75` | `0` |
| `0.5` | `trl_microbatch_clamp` | `8.204` | `2.050` | `+1.839` | `-3.695` | `1.0000` | `16.42` | `0` |
| `0.5` | `ema_after_clamp` | `0.525` | `0.894` | `+1.162` | `+2.558` | `1.0000` | `10.70` | `0` |
| `0.5` | **`clamp_after_ema` (`γ=0.9`)** | **`0.561`** (**`14.6×` cut**) | **`0.924`** (`2.2×` cut) | **`-0.143`** (**`12.8×` cut**) | **`+1.743`** (`2.1×` closer) | **`1.0000`** | **`11.30`** (**`-31.2%`**) | **`0`** |
| `0.5` | `global_batch_oracle` *(ref)* | `0.424` | `1.726` | `0.000` | `+1.328` | `1.0000` | `9.32` | `0` |

> **Scope & Caveat Disclosures (`F5`, `v0.9.1`):**
> - **Targeted property verified:** `clamp_after_ema` eliminates positive global-oracle Jensen bias (`+2.956 → +0.021` vs `ema_after_clamp` at `β = 0.1`; `+1.162 → -0.143` at `β = 0.5`) and reduces micro-batch jitter relative to stock TRL (`51.1×` at `β = 0.1`, `14.6×` at `β = 0.5`).
> - **Benchmark saturation & KL caveats:** `F5` used a synthetic 4-line boilerplate GSM8K corruption split that saturated at `100.0%` preference accuracy across all arms (`single-seed n = 128`). `ema_after_clamp` achieved lower final on-policy KL than `clamp_after_ema` at both betas (`18.58` vs `21.59` at `β = 0.1`; `10.70` vs `11.30` at `β = 0.5`) and slightly lower `β = 0.5` micro-batch jitter (`0.525` vs `0.561`), while `clamp_after_ema` had `+0.12` higher final on-policy KL than stock TRL at `β = 0.1` (`21.59` vs `21.47`).

---

## 7. Tier-2 `8/8` `ComparatorChallenges` 6-Kernel Verification Table *(Expanded to `14/14` / `50` Theorems in `v0.9.1`)*

The initial **8/8** minimal, self-contained `import Mathlib` challenge/solution pairs (`58–186L` specs, `114–604L` proofs, **`30` exported theorems** after `v0.9.1` added `v_monotone_interior_violates_policy_improvement` to `GumbelMuZero`; expanded to `14` challenges / `50` theorems in `v0.9.1`, `0 sorry`, `0 native_decide`, standard axioms `{propext, Classical.choice, Quot.sound}` only) pass Lean v4.36.0's `lake comparator --paranoid` referee workflow (Lean 4 kernel + all 5 paranoid external checkers = **6 independent kernels**). See [`../../lean/ComparatorChallenges/README.md`](../../lean/ComparatorChallenges/README.md).

| # | Module | Spec / Proof Lines | Theorems | Exact Scope-Boundary Witness | Positive Companion Theorem | 6-Kernel Status |
| :-: | :--- | :-: | :-: | :--- | :--- | :-: |
| 1 | [`TRPO`](../../lean/ComparatorChallenges/TRPO/Challenge.lean) / [`Solution`](../../lean/ComparatorChallenges/TRPO/Solution.lean) | `109L` / `188L` | `4` | 3-state rational `W1` (`123/1666 > 3/56`, certify-but-degrade `423/392 > 15/14 > 18/17`) | 4-state `W2` sharpness of arXiv v5 constant `4` + Alg. 1 KL bound via sharp Pinsker | **6/6 PASS** |
| 2 | [`CQL`](../../lean/ComparatorChallenges/CQL/Challenge.lean) / [`Solution`](../../lean/ComparatorChallenges/CQL/Solution.lean) | `76L` / `159L` | `3` | 1-state bias-free `W1` (`E[Qhat¹] = 1/2 + α/8 > 1/4` + realizable `r = φ1` witness `∀ α > 0`) | General `Fin n` linear-MDP PSD identity + 1-step `d^β`-aggregate Bellman lower bound (`1 ∈ span(Φ)`) | **6/6 PASS** |
| 3 | [`Retrace`](../../lean/ComparatorChallenges/Retrace/Challenge.lean) / [`Solution`](../../lean/ComparatorChallenges/Retrace/Solution.lean) | `79L` / `146L` | `4` | Invariant polygon `P`, `(4,4)` Filippov balance, & `Nat.rec` trajectory `dist ≥ 783/160 ∀ k` | General `Fin S × Fin A` common-effective-step affine commutation restoring `(u.k+1)` | **6/6 PASS** |
| 4 | [`C51`](../../lean/ComparatorChallenges/C51/Challenge.lean) / [`Solution`](../../lean/ComparatorChallenges/C51/Solution.lean) | `58L` / `127L` | `3` | 2-point `W_2` witnesses refuting Lemma 1 (`√2 > 1`, `W_2²`: `2 > 1`) & Lemma 7 (`√2 > 1`) | General finite `W_p^p` mixture-convexity repairing Lemma 7 `∀ p ≥ 1` (recovering Lemma 1 at `p = 1`) | **6/6 PASS** |
| 5 | [`KTO`](../../lean/ComparatorChallenges/KTO/Challenge.lean) / [`Solution`](../../lean/ComparatorChallenges/KTO/Solution.lean) | `64L` / `383L` | `5` | Exact `L_KTO(1/2) = 4/5 < 5/6 = L_KTO(1⁻)` witness (`β=2, ρ=1/5, p=2/3`) + formal `q → 1⁻` limit | Universal `q* > 1/2` via mirror step, `F'(1/2) > 0`, and `q → 0⁺` closure (`L_KTO(1⁻) < L_KTO(0⁺)`) | **6/6 PASS** |
| 6 | [`OverlongMasking`](../../lean/ComparatorChallenges/OverlongMasking/Challenge.lean) / [`Solution`](../../lean/ComparatorChallenges/OverlongMasking/Solution.lean) | `59L` / `114L` | `4` | Exact expectation-level `KEEP` identity `Q·J·d(log J + P_trunc)` + `D1` ascent reversal witness | Exact unmasked `ρ = 0` restoration, `DROP` identity, and `log J ≤ log J + t ≤ log(J/(1-t))` | **6/6 PASS** |
| 7 | [`GumbelMuZero`](../../lean/ComparatorChallenges/GumbelMuZero/Challenge.lean) / [`Solution`](../../lean/ComparatorChallenges/GumbelMuZero/Solution.lean) | `186L` / `604L` | `4` | 3-action witness (`π=(9/20,1/20,1/2)`, `N=(1,9,0)`, `q=(1/5,1,-1)`): `v_mix=61/275 < 221/275=v_backup`, AND `v_monotone_interior_violates_policy_improvement` (`E_{π'}[q] = -0.3986 / -0.5032 < -0.3600 = v_π` vs `v_mix` `+0.9204 / +0.7741`, retracting `PR_03`) | Universal scalar dominance `max(v_mix, v_backup)` + scalar lower bound `v_monotone_interior_scalar_lower_bound` (`v_π ≤ v_mix ≤ max`, explicitly NOT policy improvement) | **6/6 PASS** |
| 8 | [`USteinRL`](../../lean/ComparatorChallenges/USteinRL/Challenge.lean) / [`Solution`](../../lean/ComparatorChallenges/USteinRL/Solution.lean) | `126L` / `327L` | `3` | Anisotropic `M=(1,100)` witness: `α*_Euc = 10/11` incurs `+123201/550` excess `M`-risk vs `α*_M = 149/550` | Universal SPD U-Stein dominance `R(α*) < min(R(0), R(1))` + exact unbiasedness `E[⟨Δ¹,Δ²⟩_M] = ‖b‖_M²` | **6/6 PASS** |

---

## 8. SPOT GPU Session & Cost Ledger (`results/tier2_flagships/`)

Every Tier-2 GPU session ran under the SPOT-only protocol (`$0.00` local CPU smoke pre-flight, periodic preemption-safe `rsync`, hard wall-clock timeout, and `EXIT`-trap `nb down --force`). Upper-bound cap spend below multiplies elapsed hours by each VM's hard `max_price_usd_hr` ceiling (`$2.20/hr` H100, `$2.50/hr` H200); actual SPOT billing is strictly at or below this ceiling.

| VM ID | Benchmark / Target | GPU & Region | Elapsed (`hr`) | Exit | Cap (`USD/hr`) | Max Cap Spend (`USD`) | Receipt |
| :--- | :--- | :--- | --: | :-: | --: | --: | :--- |
| `formalrl-f1-mctx-20261213-091802` | F1 `mctx` (initial attempt) | `1× H100`, `eu-north1` | `1,066 s` (`0.296`) | `1` | `$2.20` | `$0.65` | [`receipt`](results/tier2_flagships/vm_session_receipt_formalrl-f1-mctx-20261213-091802.json) |
| `formalrl-f1-mctx-20261213-093730` | F1 `mctx` Part 1 (`go_9x9`, `othello`, `gardner_chess`) | `1× H100`, `eu-north1` | `3,735 s` (`1.038`) | `124` | `$2.20` | `$2.28` | [`receipt`](results/tier2_flagships/vm_session_receipt_formalrl-f1-mctx-20261213-093730.json) |
| `formalrl-f1-mctx-20261213-104007` | F1 `mctx` Part 2 (`hex_v0`) | `1× H100`, `eu-north1` | `796 s` (`0.221`) | `0` | `$2.20` | `$0.49` | [`receipt`](results/tier2_flagships/vm_session_receipt_formalrl-f1-mctx-20261213-104007.json) |
| `formalrl-f2-deeprl-20261213-094950` | F2 `U-Stein RL v2` Deep RL (5 seeds × 6 arms × 4 envs) | `1× H100`, `eu-north1` | `2,417 s` (`0.671`) | `0` | `$2.20` | `$1.48` | [`receipt`](results/tier2_flagships/vm_session_receipt_formalrl-f2-deeprl-20261213-094950.json) |
| `formalrl-f2-llm-all-20261213-103038` | F2 LLM pre-flight retry #1 | `1× H200`, `eu-north1` | `292 s` (`0.081`) | `1` | `$2.20` | `$0.18` | [`receipt`](results/tier2_flagships/vm_session_receipt_formalrl-f2-llm-all-20261213-103038.json) |
| `formalrl-f2-llm-all-20261213-103638` | F2 LLM pre-flight retry #2 | `1× H100`, `eu-north1` | `257 s` (`0.071`) | `1` | `$2.20` | `$0.16` | [`receipt`](results/tier2_flagships/vm_session_receipt_formalrl-f2-llm-all-20261213-103638.json) |
| `formalrl-t2-f3-e11-gsm-092401` | F3 `E1.1 v2` pre-flight retry | `1× H200`, `eu-west1` | `175 s` (`0.049`) | `1` | `$2.50` | `$0.12` | [`receipt`](results/tier2_flagships/vm_session_receipt_formalrl-t2-f3-e11-gsm-092401.json) |
| `formalrl-t2-f3-e11-gsm-092725` | F3 `E1.1 v2` Part 1 (`A1..A5` + `A6` step 12) | `1× H200`, `eu-west1` | `4,955 s` (`1.376`) | `124` | `$2.50` | `$3.44` | [`receipt`](results/tier2_flagships/vm_session_receipt_formalrl-t2-f3-e11-gsm-092725.json) |
| `formalrl-t2-f3-e11-p2-105021` | F3 `E1.1 v2` Part 2 (`A6`, `A7`, `0` NaNs) | `1× H200`, `eu-west1` | `1,735 s` (`0.482`) | `0` | `$2.50` | `$1.20` | [`receipt`](results/tier2_flagships/vm_session_receipt_formalrl-t2-f3-e11-p2-105021.json) |
| `formalrl-t2-f4-exactrlvr-101250` | F4 Part A `ExactRLVR` (6 arms, `0` NaNs) | `1× H200`, `eu-west1` | `4,662 s` (`1.295`) | `0` | `$2.50` | `$3.24` | [`receipt`](results/tier2_flagships/vm_session_receipt_formalrl-t2-f4-exactrlvr-101250.json) |
| `formalrl-t2-f4-h10-092400` | F4 Part B `THM-H10` pre-flight retry | `1× H200`, `eu-west1` | `192 s` (`0.053`) | `1` | `$2.50` | `$0.13` | [`receipt`](results/tier2_flagships/vm_session_receipt_formalrl-t2-f4-h10-092400.json) |
| `formalrl-t2-f4-h10-092724` | F4 Part B `THM-H10` (4 arms, `0` NaNs) | `1× H200`, `eu-west1` | `2,704 s` (`0.751`) | `0` | `$2.50` | `$1.88` | [`receipt`](results/tier2_flagships/vm_session_receipt_formalrl-t2-f4-h10-092724.json) |
| `formalrl-t2-f4-opt-094435` | F4 Part C Contact Opt Split (exact + `2×3` online) | `1× H200`, `eu-west1` | `3,269 s` (`0.908`) | `0` | `$2.50` | `$2.27` | [`receipt`](results/tier2_flagships/vm_session_receipt_formalrl-t2-f4-opt-094435.json) |
| `formalrl-t2-f5-kto-092400` | F5 `KTO` pre-flight retry | `1× H200`, `eu-west1` | `188 s` (`0.052`) | `1` | `$2.50` | `$0.13` | [`receipt`](results/tier2_flagships/vm_session_receipt_formalrl-t2-f5-kto-092400.json) |
| `formalrl-t2-f5-kto-092724` | F5 `KTO` initial run (caught `#196678`) | `1× H200`, `eu-west1` | `1,005 s` (`0.279`) | `0` | `$2.50` | `$0.70` | [`receipt`](results/tier2_flagships/vm_session_receipt_formalrl-t2-f5-kto-092724.json) |
| `formalrl-t2-f5-kto-z0-103052` | F5 `KTO` `0`-NaN verification (`384/384`) | `1× H100`, `eu-north1` | `1,028 s` (`0.286`) | `0` | `$2.20` | `$0.63` | [`receipt`](results/tier2_flagships/vm_session_receipt_formalrl-t2-f5-kto-z0-103052.json) |
| `formalrl-f2-llm-all-20261213-104109` | F2 LLM `gsm8k_clean_ac` (arms 1–5 `32/32` + arm 6 step `16`) | `1× H200`, `eu-west1` | `5,553 s` (`1.542`) | `124` | `$2.50` | `$3.86` | [`receipt`](results/tier2_flagships/vm_session_receipt_formalrl-f2-llm-all-20261213-104109.json) |
| `formalrl-f2-gsm-ustein-20261213-121355` | F2 LLM `gsm8k_clean_ac` arm 6 `ustein_v2_p2_2str` (`32/32`) | `1× H200`, `eu-west1` | `1,677 s` (`0.466`) | `0` | `$2.50` | `$1.16` | [`receipt`](results/tier2_flagships/vm_session_receipt_formalrl-f2-gsm-ustein-20261213-121355.json) |
| `formalrl-f2-llm-toolmath-20261213-113103` | F2 LLM `toolmath_flaky_repl_v2` SPOT/SSH drop retry | `1× H200`, `eu-west1` | `501 s` (`0.139`) | `255` | `$2.50` | `$0.35` | [`receipt`](results/tier2_flagships/vm_session_receipt_formalrl-f2-llm-toolmath-20261213-113103.json) |
| `formalrl-f2-llm-toolmath-20261213-113935` | F2 LLM `toolmath_flaky_repl_v2` (3 arms `32/32` + `mc_100` `16/32`) | `1× H100`, `eu-north1` | `4,939 s` (`1.372`) | `124` | `$2.20` | `$3.02` | [`receipt`](results/tier2_flagships/vm_session_receipt_formalrl-f2-llm-toolmath-20261213-113935.json) |
| **Grand Total (`20` receipts, `100%` complete)** | **All Tier-2 Benchmarks (`F1`, `F2 Deep RL + LLM`, `F3`, `F4 A/B/C`, `F5`)** | **`3.955 hr` H100 + `7.474 hr` H200** | **`41,146 s` (`11.429 hr`)** | — | **Cap Ceiling** | **`$27.36`** | **20 committed JSON receipts (`0` VMs left running)** |
