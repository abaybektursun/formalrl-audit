# Empirical Verification — `v0.9.0` Empirical Suite Report (`G1`–`G5`)

> **Scope & Verification Standard (`v0.9.1` reconciled):** This report documents all `v0.9.0` empirical validation tracks (`G1`–`G5`) pairing CPU Stage-0 sweeps (`Wave A`, `$0.00`) with NVIDIA H200 SPOT GPU Stage-1 runs (`Wave B` & `Wave C`) for the six `v0.9.0` Lean 4 `ComparatorChallenges` specs (`UnitSphereTDSharpness`, `OverlongSoftAmplification`, `USteinNonUniformity`, `GradedGRPOFrobenius`, `PairwiseLOOLowerBound`, `RetraceL2Frontier`). Every figure, p-value, ratio, runtime, and NaN count below is read verbatim from committed JSON receipts in [`results/`](results/). All 1-seed `n = 64–128` Stage-1 LLM runs (`G2-S1`, `G3-S1`, `G4-S1`, `G5a-S1`) are single-seed directional probes. Pre-registered kill-gate triggers (`G1`), mid-flight confound retirements (`G3-S0 v1`, `G4-S0 v1`, `G5a-S1 v1`), watchdog truncations (`G3-S1 math_l1to4`), and `v0.9.1` audit reconciliations (see [`ERRATA.md`](../../ERRATA.md)) are disclosed in full.
>
> **AI Tooling Disclosure:** The Lean 4 formalizations, Python experiment harnesses, and report text were developed with AI assistance (Gemini & Claude) and verified via six independent Lean kernels (`lake comparator --paranoid`) plus live execution on local CPU and NVIDIA H200 SPOT instances. All claims and artifacts are owned by the project maintainer.

---

## 1. Executive Summary, Kill-Gate Ledger & Compute Accounting

### 1.1 `v0.9.0` Empirical Scorecard (`G1`–`G5`)

| Track | Lean 4 `ComparatorChallenges` Spec | Stage-0 (CPU `$0.00`) | Stage-1 (NVIDIA H200 SPOT) | Verdict & Scope Calibration | Primary Receipts |
| :-: | :--- | :--- | :--- | :--- | :--- |
| **G1** | [`UnitSphereTDSharpness`](../../lean/ComparatorChallenges/UnitSphereTDSharpness/Challenge.lean) | Linear + 5-seed MLP sweep (`179.19 s`) | **Halted before GPU spend** (`$0.00`) | **Kill gate FAIL (`kill_gate_pass = False`):** All 4 linear theorems verified to machine precision (`96.08%` 1-state ridge cliff, `mu = 17.3623` proximal divergence); `wd = 0.25` collapses learnable unit-sphere MLPs `~96.2%`, but learnable MLPs self-heal `wd = 1e-4` (`0/5` diverge vs `5/5` frozen), and `TDRC(beta=1.0)` + `TargetNet(tau=0.005)` both diverge `5/5` on fixed `PhiSharp3`. | [`g1_s0_unit_sphere_td.json`](results/wave_a/g1_s0_unit_sphere_td.json) |
| **G2** | [`OverlongSoftAmplification`](../../lean/ComparatorChallenges/OverlongSoftAmplification/Challenge.lean) | Exact + MC phase diagram (`83.16 s`, `kill_gate_pass = True`) | Full-weight BF16 `Qwen2.5-3B-Instruct`, `MATH-lighteval -> MATH-500` (`s42` low-trunc + `s43` high-trunc, `0` NaNs) | **Pass with caveats:** TRL default `scale_rewards="group"` + DAPO soft ramp preserves `+0.1445..+0.3712` net drift (`1.25x–2.22x` amp) vs `0.0000` (`DROP`/`unmasked`). Live `3B` `s42`: `A3`/`A4` `56.25%` vs `A1`/`A2` `51.56%`; high-trunc `s43`: `A3` `44.53%` (`KL=0.0156`), `A4` `38.28%` (`KL=0.0116`, `adv_surv=0.0000`), `A1` `35.94%` (`KL=0.2076`, `13.34x` KL, `-132.2` tok collapse), `A2` `31.25%`. Discloses KL-masking & `A4` single-survivor zeroing. | [`g2_s0_overlong_phase.json`](results/wave_a/g2_s0_overlong_phase.json) · [`g2_s1_s42`](results/wave_b/g2_s1_trl_group_soft_ramp_s42.json) · [`g2_s1_s43`](results/wave_c/g2_s1_trl_group_soft_ramp_s43.json) |
| **G3** | [`USteinNonUniformity`](../../lean/ComparatorChallenges/USteinNonUniformity/Challenge.lean) + [`USteinRL`](../../lean/ComparatorChallenges/USteinRL/Challenge.lean) | `180`-run 9-arm Deep RL + `E2_B7` stress (`772.35 s`, `kill_gate_pass = True`) | Dual-LoRA `Qwen2.5-3B-Instruct` `toolmath_flaky_repl` (`6/6` arms, `0` NaNs, single-seed `n=128`); `math_l1to4` watchdog at `gae_095` step 8 | **Pass with caveats:** `G3-S0` (`lam_v=1.0` matched): mean % of best-arm return `ustein_v2_insample 98.32%`, `ebpo 96.72%`, `zeng 96.69%`, `mc 96.50%`, `X3 crossfit 94.66%` (min-max norm `0.9532 / 0.7577 / 0.7509 / 0.7470 / 0.8827`); critic-free Zeng/EBPO lack a temporal critic by design, beat U-Stein on `2–3/4` MDPs, and were not yet run on LLM RLVR. `G3-S1` `toolmath`: all 5 valid arms are at single-seed `n=128` parity (`106–108/128`, `82.81%–84.38%`, Fisher `p = 0.87–1.00`, `108` vs `107` `p = 1.00`); `ustein_v2_insample` (`0.75781` AUC, `83.59%` final) has `-42.42%` lower step-24 KL vs `vapo_causal_loo` but `+79.32%` higher 24-step mean KL (`0.08929` vs `0.04979`) and `2.49x` higher final KL vs `gae_095`; `X3 crossfit` trailed `gae_095` & `vapo_causal_loo` (`0.73047` AUC, `+19.56%` e2e); `mc_100` omitted. Discloses `s42` crossfit coupling & warm-start prompt overlap (both fixed in code), `ebpo` arm exclusion, `val_R2=0.3171`, `~7P` transient buffer, and `16.67%–16.89%` (`14.7%–19.6%` e2e) overhead. | [`g3_s0_ustein_baselines.json`](results/wave_a/g3_s0_ustein_baselines.json) · [`g3_s1_ustein_3b_rlvr_s42.json`](results/wave_b/g3_s1_ustein_3b_rlvr_s42.json) |
| **G4** | [`GradedGRPOFrobenius`](../../lean/ComparatorChallenges/GradedGRPOFrobenius/Challenge.lean) (`E1`, `V1_3`, `X2 Part A`) | Exact multinomial `G=2..64` + confound-free `d=128` MLP (`84.96 s`, `kill_gate_pass = True`) | Full-weight BF16 `Qwen2.5-1.5B-Instruct` Part A (`G=8, 32`, `0` NaNs, single-seed `n=128`) + Part B FP64 `lm_head` & Layer-27 pullback | **Pass with scope calibration:** `G4-S0` verifies all 3 scaling laws (separating uncentered `batchScoreFieldG` from centered 4-outcome `batch_mean_len_loo`); confound-free `beta_kl=0.045` retires SGD PLR artifact while preserving `103x`/`133x`/`407x` `Delta J_KL`. `G4-S1` Part A: `1/|o_i|` highest `PLR` (`1.355/1.379`) & lowest step cos (`0.830/0.825`), `bml` highest KL (`1.85x` at `G=32`), `exact_loo_const_len` finished last at `G=8` (`0.3535` vs `0.3984`) and tied-last at `G=32` (`0.3574`), while `1/|o_i|` scored highest at `G=32` (`0.4141`) via concise-bonus tier alignment. Part B (restricted 4-outcome simplex pullback; `trained` probe evaluated `base_ref_shifted_interior_eval`): `FD_err=3.63e-11`, `exact_loo=6.31e-20`, `std_invL=3.21e-5` / `frob3 1.654x`, `bml=2.50e-6` (`pass=false` on hardcoded `>1e-5` magnitude guard; ratio `0.674x` passed `>0.50`), `std_const=1.16e-5` / `frob3 0.095x`; Part B(ii) Layer-27 showed zero converged optimizer split (`max_policy_split = 0.00072` vs `exact_loo 0.00070`). | [`g4_s0_curl_scaling.json`](results/wave_a/g4_s0_curl_scaling.json) · [`g4_s1_graded_curl_llm_s42.json`](results/wave_c/g4_s1_graded_curl_llm_s42.json) |
| **G5** | [`PairwiseLOOLowerBound`](../../lean/ComparatorChallenges/PairwiseLOOLowerBound/Challenge.lean) (`E5`) + [`RetraceL2Frontier`](../../lean/ComparatorChallenges/RetraceL2Frontier/Challenge.lean) (`E3`) | `E5` tournament + neural SPPO + `E3` `1.17M`-eval sweep (`31.28 s`, `kill_gate_g5a_pass = True`) | Full-weight BF16 `Qwen2.5-1.5B-Instruct` + `llm-blender/PairRM-hf` (`K=8, 16`, `0` NaNs, `clip_frac=0.0`, single-seed `n=64`) | **Pass with caveats:** `G5-S0` `e5_cyclic_2query` reaches `99.59%` equal-step parity at `3.5x/7.5x` fewer calls and `9.64x` lower fixed-`eta` judge-call-matched gap (not rollout-matched; `2.37x` NE var at `rpsls K=16`); `E3` `0/1,170,000` violations + double Touati separation. `G5a-S1 v2` achieves `3.04x`/`7.52x` real PairRM GPU speedup and `19.27M`-param frozen `grad_cos=0.9976/0.9975`, `var_ratio=1.512x/1.640x` (`4.57x` call / `4.58x` GPU-time efficiency at `K=16`), with near-zero online policy movement (`eval KL ~ 0.0006–0.0011`), final win rates `< 0.5000` for `full_k2` (`0.484/0.456`) and `e5` (`0.491/0.424`), and `5.7%/14.1%` PairRM step share. | [`g5_s0_pairwise_and_retrace.json`](results/wave_a/g5_s0_pairwise_and_retrace.json) · [`g5a_s1_pairrm_sppo_s42.json`](results/wave_b/g5a_s1_pairrm_sppo_s42.json) |

### 1.2 Compute & VM Session Receipt Ledger

Wave A ran strictly on local CPU (`1,150.94 s` total across `G1-S0`–`G5-S0`, `$0.00`). Wave B and Wave C ran strictly on Nebius SPOT `1x NVIDIA H200` (`eu-west1`, max spot cap `$2.50/hr`). Six receipted SPOT sessions plus one aborted `G5a-S1 v1` session are accounted below:

| VM ID / Session | Track & Tag | Seed | Hardware / Region | Elapsed (s / min) | Exit Code | Max Cap Cost (`$2.50/hr`) | Outcome & Receipt |
| :--- | :--- | :-: | :--- | --: | :-: | --: | :--- |
| `Wave A (5 scripts)` | `G1-S0`..`G5-S0` | `0–4 / 42 / 42–46 / 0–4 / 101–105` | Local CPU (`3–4` threads) | `1,150.9 s` (`19.2 m`) | `0` | `$0.00` | `5/5` complete (`G1` kill gate halted GPU spend) |
| `formalrl-v090-g2-s42-022832` | `g2_s1` (`g2-s42`) | `42` | `1x H200` / `eu-west1` | `3,337 s` (`55.6 m`) | `0` | `<= $2.32` | Complete (`L_max=1024, lr=1e-6`, `0` NaNs) — [`receipt`](results/wave_b/vm_session_receipt_formalrl-v090-g2-s42-022832.json) |
| `formalrl-v090-g3-s42-022833` | `g3_s1` (`g3-s42`) | `42` | `1x H200` / `eu-west1` | `5,570 s` (`92.8 m`) | `124` | `<= $3.87` | `toolmath_flaky_repl` `6/6` complete (`0` NaNs); `math_l1to4` hit `5400 s` watchdog at `gae_095` step 8 — [`receipt`](results/wave_b/vm_session_receipt_formalrl-v090-g3-s42-022833.json) |
| `g5a-s42` *(v1 aborted)* | `g5a_s1` *(retired)* | `42` | `1x H200` / `eu-west1` | `~1,200 s` (`~20.0 m`) | — | `~$0.48` | Retired mid-flight (lexicographic PairRM position-bias & clip confound); replaced by `g5a-v2-s42` |
| `formalrl-v090-g5a-v2-s42-025700` | `g5a_s1` (`g5a-v2-s42`) | `42` | `1x H200` / `eu-west1` | `1,353 s` (`22.6 m`) | `0` | `<= $0.94` | Complete (`imb <= 1`, `clip_frac=0.0`, `0` NaNs) — [`receipt`](results/wave_b/vm_session_receipt_formalrl-v090-g5a-v2-s42-025700.json) |
| `formalrl-v090-g2-hi-trunc-s43-032455` | `g2_s1` (`g2-hi-trunc-s43`) | `43` | `1x H200` / `eu-west1` | `1,879 s` (`31.3 m`) | `0` | `<= $1.31` | Complete (`L_max=512, lr=3e-6`, high-trunc, `0` NaNs) — [`receipt`](results/wave_c/vm_session_receipt_formalrl-v090-g2-hi-trunc-s43-032455.json) |
| `formalrl-v090-g4-s42-032440` | `g4_s1` (`g4-s42`) | `42` | `1x H200` / `eu-west1` | `1,509 s` (`25.1 m`) | `1` | `<= $1.05` | Part A `G=8` & `G=32` `8/8` complete (`0` NaNs); Part B threw CPU-vs-CUDA RNG device error — [`receipt`](results/wave_c/vm_session_receipt_formalrl-v090-g4-s42-032440.json) |
| `formalrl-v090-g4-partb-s42-035040` | `g4_s1` (`g4-partb-s42`) | `42` | `1x H200` / `eu-west1` | `197 s` (`3.3 m`) | `0` | `<= $0.14` | Part B complete (`12.46 s` probe, merged into `wave_c/g4_s1_graded_curl_llm_s42.json`) — [`receipt`](results/wave_c/part_b_gpu/vm_session_receipt_formalrl-v090-g4-partb-s42-035040.json) |
| **Total GPU (`6` receipted + `1` aborted)** | **Wave B + Wave C** | — | **`1x H200` SPOT** | **`13,845 s` (`3.85 h`) + `~20 m`** | — | **`<= $9.62` + `~$0.48`** | **`0` NaN training steps across all `28` completed GPU arms (`+ 1` partial `math_l1to4` arm)** |

### 1.3 Infrastructure & Benchmark Hygiene Invariants

- **Zero NaN steps across all GPU runs:** Every Wave B/C script disables cuDNN SDPA (`torch.backends.cuda.enable_cudnn_sdp(False)`), guards `seq_len % 128 != 64` (avoiding upstream Hopper SDPA backward bug `pytorch/pytorch#196678`), and repacks sequences right-padded with explicit `position_ids` before backward passes.
- **Disjoint math train/eval splits:** `G2-S1` trains on `DigitalLearningGmbH/MATH-lighteval` (`train`, Level 3–5, `5,584` pool; `2` skipped without `\boxed`) and evaluates on `HuggingFaceH4/MATH-500` (`test`, Level 3–5 stratified, `eval_slice_seed=2026`, `train_eval_overlap_removed = 0`). `G4-S1` trains and evaluates on a 50/50 mix of `openai/gsm8k` (`128` train / `64` eval) and `MATH-lighteval`/`MATH-500` (`128` train / `64` eval), asserting `gsm8k_train_eval_overlap_removed = 0`, `math_train_eval_overlap_removed = 0`, and `verified_zero_math500_test_in_train = true`.

---

## 2. Track G1 (`UnitSphereTDSharpness`) — Pre-Registered CPU Kill Gate (`kill_gate_pass = False`)

- **Receipt:** [`results/wave_a/g1_s0_unit_sphere_td.json`](results/wave_a/g1_s0_unit_sphere_td.json) (`179.191 s` CPU: `1.001 s` Part 1 + `178.190 s` Part 2, `$0.00`).
- **Lean 4 Spec:** [`lean/ComparatorChallenges/UnitSphereTDSharpness/Challenge.lean`](../../lean/ComparatorChallenges/UnitSphereTDSharpness/Challenge.lean) (crediting Gallici et al., ICLR 2025 Spotlight, `arXiv:2407.04811` for the $\gamma^2/4 + O(1/\sqrt{k})$ infinite-width LayerNorm upper bound).
- **Kill-Gate Disposition:** `kill_gate_pass = False`. GPU stage halted prior to allocation (`$0.00` GPU spend).

### 2.1 Part 1 — Exact Linear Theorem Verification (`gamma = 0.99`, `gamma^2/4 = 0.245025`)

All four Lean theorems match numerically to machine precision across `gamma ∈ {0.9, 0.99}`:

| Linear Environment (`gamma = 0.99`, `gamma^2/4 = 0.245025`) | Method / Setting | `max Re(eig)` / Outer `rho` | Diverged | Relative Bias / Scale Ratio | Lean Match |
| :--- | :--- | --: | :-: | --: | :--- |
| `phi_sharp3_eps0` (`eps = 0`) | `unit_sphere_td` (`lam = 0`, `1e-4`, `0.24`) | `+0.245025`, `+0.244925`, `+0.005025` | `True` | — | Exact $\gamma^2/4 - \lambda$ |
| `phi_sharp3_eps0` (`eps = 0`) | `unit_sphere_td` (`lam = gamma^2/4`, `0.26`) | `0.000000`, `-0.014975` | `False` | — | Sharp stability threshold |
| `phi_sharp3_eps1e-3` (`eps = 1e-3`) | `unit_sphere_td` (`lam = 0`, `gamma^2/4`) | `+0.244770`, `-0.000255` | `True` / `False` | — | Full-support attainment |
| `chain1` (1-state unit feature) | `unit_sphere_td` (`lam = 1e-4`, `gamma^2/4`, `0.26`) | `-0.0101`, `-0.2550`, `-0.2700` | `False` | Bias `0.99%` / `96.08%` (`9801/10201`) / `96.30%` (scale `0.0392` at `gamma^2/4`) | Exact `9801/10201` ridge cliff |
| `phi_sharp3_eps0` | `proximal_anchor_td` (`lam = 0.26`, `0.50`) | Outer `rho = 17.3623`, `1.9610` | `True` | — | Theory `17.3623`, `1.9610` (`inner_hurwitz = True`) |
| `phi_sharp3_eps0` | `target_net_td(tau=0.005)` / `tdrc(beta=1.0)` | `+0.060432` / `+0.159536` | `True` / `True` | — | `det(G_TDRC) < 0` for `beta > gamma^2/4` |
| `phi_sharp3_eps0` | `tdrc(beta=0.1)` / `gtd2(beta=0.0)` | `-0.050000` / `-0.122512` | `False` / `False` | — | Stable for `beta < gamma^2/4` |
| `baird_ha3_unit` (rank-deficient) | `target_net(0.005)` / `tdrc(1.0)` / `tdrc(0.1)` / `gtd2(0.0)` | `+0.0376` / `+0.1181` / `+3.93e-5` / `-5.60e-7` | `T / T / T / F` | — | Only `GTD2(beta=0)` stable |
| `baird_std8_unit` (full-row-rank) | `target_net(0.005)` / `tdrc(1.0)` / `gtd2(0.0)` | `~0.0` / `~0.0` / `~0.0` | `F / F / F` | `0.0` fixed-point bias | Realizable full-rank only |

*(At `gamma = 0.9`, `gamma^2/4 = 0.2025`: `phi_sharp3_eps0` hits exact `0.2025`, `proximal_anchor_td` outer `rho` matches theory `6.4000 / 4.5217 / 1.6807` at `lam = 0.24 / 0.26 / 0.50`, and `target_net(0.005)` / `tdrc(1.0)` diverge while `tdrc(0.1)` / `gtd2(0.0)` stay stable.)*

### 2.2 Part 2 — 5-Seed Neural Pretest & Explicit Split Verdict

| Neural Suite (`5` seeds, `gamma = 0.99`) | `wd = 1e-4` Div (`Q/V*`) | `wd = 0.25` Div (`Q/V*`) | `TargetNet (0.005)` Div (`Q/V*`) | `TDRC (beta=1.0)` Div (`Q/V*`) | `GTD2 (beta=0)` Div (`Q/V*`) | `A_0` Eigenvalue Drift (`wd=1e-4`) |
| :--- | --: | --: | --: | --: | --: | --: |
| `neural_phisharp3_fixed_unit_sphere_lr0.05` *(frozen)* | **`5/5`** (`None`) | `0/5` (`0.2333`, transient; unrealizable `V*=100`, asymptote `+0.4408`) | **`5/5`** (`7.2695`) | **`5/5`** (`None`) | **`0/5`** (`-0.0137`) | `+0.2425` *(frozen; `wd=1e-4` diverged)* |
| `neural_phisharp3_mlp_ln_unit_lr0.2` *(learnable)* | **`0/5`** (`0.9598`) | `0/5` (**`0.0383`**, `96.2%` collapse) | `0/5` (`0.0960`) | `0/5` (`0.0561`) | `0/5` (`-0.0019`) | `+0.0618 -> -3.19e-11` |
| `neural_phisharp3_mlp_sphere_lr0.2` *(learnable)* | **`0/5`** (`0.9598`) | `0/5` (**`0.0383`**, `96.2%` collapse) | `0/5` (`0.0961`) | `0/5` (`0.0557`) | `0/5` (`-0.0018`) | `+0.0614 -> -2.81e-11` |
| `neural_phisharp3_mlp_adv_init_ln_unit_lr0.05` *(adv. init)* | **`0/5`** (`0.6353`) | `0/5` (**`0.0385`**, `96.2%` collapse) | `0/5` (`0.1081`) | `0/5` (`0.1511`) | — | `+0.2424 -> -7.78e-11` |
| `neural_baird7_mlp_ln_unit_lr0.2` *(learnable)* | **`0/5`** (`0.9727`) | `0/5` (**`0.0385`**, `96.2%` collapse) | `0/5` (`0.1033`) | `0/5` (`0.4652`) | `0/5` (`0.0080`) | `-0.0053 -> -7.61e-11` |
| `neural_baird7_mlp_ln_raw_affine_lr0.05` *(head-only WD)* | `0/5` (`1.0000`) | **`0/5` (`0.9937`, bypassed)** | `0/5` (`0.1124`) | `1/5` (`0.1853`) | — | `-0.1701 -> -0.0313` |
| Unnormalized MLP controls (`PhiSharp3`, `Baird7-Feat8`, `Baird7-OH`) | **`5/5`**, **`5/5`**, **`4/5`** | — | — | — | — | Diverges without unit norm |

**Mandatory Scope Disclosures (`G1`):**
1. **Clause 2 passes on the 4 realizable learnable MLPs:** Weight decay `wd = 0.25 > gamma^2/4` causes `96.2%` value-scale collapse (`mean(Q)/V* = 0.0383–0.0385`) on all four realizable learnable unit-sphere MLPs (`LN_unit`, `Sphere`, adversarial init, and `Baird7`). On fixed `PhiSharp3` (`eps = 0.01`), `V* = 100` is unrealizable in `span(PhiSharp3)`, with a linear fixed-point asymptote of `+0.4408` vs 2000-step transient `0.2333`; this unrealizable frozen case is tracked separately and is not labeled as `"76.7% collapse"`.
2. **Clause 1 fails on learnable MLPs:** Trainable trunk gradients self-heal unit-sphere features (`max Re(eig(A_0))` driven from `+0.2424` down to `~ -1e-10`), producing `0/5` divergence at `wd = 1e-4` across all learnable unit-sphere MLP suites (including adversarial initialization and stochastic updates), versus `5/5` divergence when features are frozen.
3. **Clause 3 fails on adversarial/fixed features:** Both `TDRC(beta = 1.0)` (`det(G_TDRC) < 0` when `beta > gamma^2/4`) and `TargetNet(tau = 0.005)` (`rho(Pi_D gamma P) > 1`) diverge `5/5` on `neural_phisharp3_fixed_unit_sphere` and on linear `PhiSharp3` / `Baird-HA3`; only `GTD2(beta = 0)` (`0/5` diverge) or small-`beta` TDRC (`beta < gamma^2/4` on `PhiSharp3`) remains stable.
4. **Affine LayerNorm bypass:** `neural_baird7_mlp_ln_raw_affine_lr0.05` bypasses head-only `wd = 0.25` (`value_scale_ratio = 0.9937`, `0.63%` collapse) by scaling the unregularized affine LayerNorm gain.

---

## 3. Track G2 (`OverlongSoftAmplification`) — Phase Diagram (`G2-S0`) & Live `Qwen2.5-3B` (`G2-S1`)

### 3.1 Stage-0 Exact & Monte Carlo Phase Diagram (`G2-S0`)

- **Receipt:** [`results/wave_a/g2_s0_overlong_phase.json`](results/wave_a/g2_s0_overlong_phase.json) (`83.16 s` CPU, `N = 200,000` groups/cell, `kill_gate_pass = True`).
- **Lean Exact Verification (`scale_rewards="none"`, `L_cache = 0`):** Maximum error across Theorems 1–3 is `<= 6.22e-15`; Step-0 `F3` amplification ratio equals exact `190/79 = 2.405063` across `G ∈ {2,4,8,16}`; failure sign-flip thresholds `c* = p_s / p_tr` verify exact `79/17` (`4.6471`, `F3`), `5/6` (`0.8333`, `MATH_hard`), and `7/8` (`0.8750`, `DAPO_high_trunc`).
- **TRL Default `scale_rewards="group"` (`ddof=1`, `std + 1e-4`) + DAPO Soft Linear Ramp (`L_cache = 0.25 * L_max`):**

| Regime (`p_s / p_f / p_tr`) | `G` | `c = 1.0` `KEEP+SOP` `E[w_net]` | `Amp` vs `KEEP(c=0)` | `c = 1.0` `E[w\|fail]` (Short Fail) | `c = 1.0` Pos-Fail Groups (`KEEP` vs `DROP`) | `c = 2.0` `E[w\|fail]` (Pos-Fail Grp) | `DROP` / `Unmasked` `|E[w_net]|` |
| :--- | :-: | --: | --: | --: | --: | --: | --: |
| `F3_GSM8K_step0` (`0.617/0.250/0.133`) | `8` | `+0.1883` | `1.300x` | `-0.8346` (`-0.5848`) | `5.96%` vs `0.75%` | `-0.6979` (`20.07%`) | `<= 2.61e-18` |
| `MATH_hard` (`0.250/0.450/0.300`) | `8` | `+0.2786` | `1.961x` | `-0.0744` (`+0.2605`) | `68.31%` vs `24.98%` | **`+0.0474`** (`86.42%`) | `<= 2.24e-18` |
| `DAPO_high_trunc` (`0.350/0.250/0.400`) | `8` | `+0.3457` | `1.381x` | `-0.1274` (`+0.1616`) | `48.67%` vs `5.91%` | **`+0.0387`** (`67.33%`) | `<= 4.38e-18` |

*(Across all 9 `(regime, G)` cells at `c = 1.0`: `E[w_net(KEEP+SOP)] ∈ [+0.1445, +0.3712]`, amplification `1.249x–2.223x`, `max |E[w_net(DROP/unmasked)]| <= 7.86e-18`; `ddof=0` vs `ddof=1` sign-flip agreement is `288/288 = 100.00%`, `max |diff pos-fail groups| = 0.0`.)*

### 3.2 Stage-1 Live Full-Weight BF16 `Qwen/Qwen2.5-3B-Instruct` (`G2-S1 s42` & `s43`)

- **Receipts:** [`results/wave_b/g2_s1_trl_group_soft_ramp_s42.json`](results/wave_b/g2_s1_trl_group_soft_ramp_s42.json) (`3,144.79 s`, peak `97.47 GiB`, `0` NaNs) and [`results/wave_c/g2_s1_trl_group_soft_ramp_s43.json`](results/wave_c/g2_s1_trl_group_soft_ramp_s43.json) (`1,693.55 s`, peak `74.70 GiB`, `0` NaNs).
- **Setup:** Full-weight BF16 `Qwen/Qwen2.5-3B-Instruct` (`3,085,938,688` params) + FP32 master AdamW, TRL default `scale_rewards="group"` (`ddof=1, std+1e-4`), `loss_type="dr_grpo"`, `G=8`, `4` prompts/step, `24` steps (`768` rollouts/arm), `beta_kl=0.01`, `MATH-lighteval:train L3-5` vs `MATH-500:test L3-5` (`n=128`, greedy).

| Run Regime & Arm | Step-0 Pass@1 (`Trunc`) | Step-24 Pass@1 (`Delta`) | Eval Trunc | Eval Mean Len | Eval Final KL | Train Trunc | Pos-Fail Grp | Pooled `adv_surv_net` (`all_net`) |
| :--- | --: | --: | --: | --: | --: | --: | --: | --: |
| **`s42` (`L_max=1024, L_cache=256, lr=1e-6` — low-trunc / low-KL):** | | | | | | | | |
| `A1_keep_plus_sop` (`mask=True + SOP`) | `53.91%` (`19.53%`) | `51.56%` (`-2.34 pp`) | `21.09%` | `668.30` | `0.000342` | `9.11%` | `25.00%` | `+0.0957` (`+0.0870`) |
| `A2_keep_only` (`mask=True, c=0`) | `53.91%` (`19.53%`) | `51.56%` (`-2.34 pp`) | `20.31%` | `666.98` | `0.000395` | `11.98%` | `0.00%` | `+0.0511` (`+0.0450`) |
| `A3_unmasked_plus_sop` (`mask=False + SOP`) | `53.91%` (`19.53%`) | **`56.25%`** (`+2.34 pp`) | **`17.97%`** | `647.80` | `0.000578` | `10.55%` | `27.08%` | `+0.1094` (`0.0000`) |
| `A4_drop_from_mean_plus_sop` (`DROP + SOP`) | `53.91%` (`19.53%`) | **`56.25%`** (`+2.34 pp`) | `20.31%` | `665.93` | `0.000279` | `11.72%` | `22.92%` | **`0.0000`** (`0.0000`) |
| **`s43` (`L_max=512, L_cache=128, lr=3e-6` — high-trunc):** | | | | | | | | |
| `A1_keep_plus_sop` (`mask=True + SOP`) | `25.00%` (`67.97%`) | `35.94%` (`+10.94 pp`) | `7.03%` | **`264.53`** | **`0.207645`** | `33.72%` | `18.75%` | `+0.1699` (`+0.1126`) |
| `A2_keep_only` (`mask=True, c=0`) | `25.00%` (`67.97%`) | `31.25%` (`+6.25 pp`) | `46.88%` | `410.71` | `0.079019` | `50.00%` | `0.00%` | `+0.1542` (`+0.0771`) |
| `A3_unmasked_plus_sop` (`mask=False + SOP`) | `25.00%` (`67.97%`) | **`44.53%`** (`+19.53 pp`) | `36.72%` | `396.72` | `0.015561` | `48.05%` | `17.71%` | `+0.2605` (`0.0000`) |
| `A4_drop_from_mean_plus_sop` (`DROP + SOP`) | `25.00%` (`67.97%`) | `38.28%` (`+13.28 pp`) | `49.22%` | `427.27` | `0.011625` | `54.69%` | `6.25%` | **`0.0000`** (`0.0000`) |

**Empirical Amplification & Mandatory Caveats (`G2-S1`):**
1. **Live SOP amplification:** Pooled `all_net` amplification `A1 / A2` is `1.9331x` in `s42` (`+0.0870` vs `+0.0450`) and `1.4606x` in `s43` (`+0.1126` vs `+0.0771`). In high-truncation `s43`, `A1` undergoes a `13.34x` eval KL blowup vs `A3` (`0.207645` vs `0.015561`; `17.86x` vs `A4`'s `0.011625`) and `-132.19` token collapse vs `A3` (`264.53` vs `396.72`), losing `-8.59 pp` Pass@1 (`35.94%` vs `44.53%`).
2. **KL masking on truncated rows (`A3` vs `A1`/`A2`/`A4`):** In [`run_g2_s1_trl_group_soft_ramp.py`](run_g2_s1_trl_group_soft_ramp.py#L1831-L1832), `mb_eff_rmask` multiplies both the policy-gradient term and `beta_kl * tok_kl_act`. Consequently, truncated sequences receive zero KL anchoring in `A1`/`A2`/`A4` (matching TRL `completion_mask` zeroing) while retaining KL anchoring in `A3`. Part of `A1`'s `13.34x` KL blowup relative to `A3` reflects this combined lack of KL anchoring on truncated rows alongside KEEP's positive surviving-mass shift (`A4` shares the same KL masking as `A1` yet remains at `KL = 0.011625`).
3. **Single-survivor zeroing in `A4`:** When a group has `<= 1` non-truncated completion (`surv_idx.size <= 1`), `A4` sets advantages and loss masks to `0.0` for the entire group. At `54.69%` training truncation in `s43`, this lowers `A4`'s effective update magnitude (`mean_grad_norm = 0.4752` vs `0.7825` for `A3`), contributing to `A4` trailing `A3` (`38.28%` vs `44.53%`).

---

## 4. Track G3 (`USteinNonUniformity` + `U-Stein RL v2`) — Literature Head-to-Head (`G3-S0`) & `Qwen2.5-3B` RLVR (`G3-S1`)

### 4.1 Stage-0 Confound-Free 9-Arm Head-to-Head & `E2_B7` Stress Test (`G3-S0`)

- **Receipt:** [`results/wave_a/g3_s0_ustein_baselines.json`](results/wave_a/g3_s0_ustein_baselines.json) (`180` CPU runs = `9` arms × `4` envs × `5` seeds `[42..46]`, `772.35 s`, `kill_gate_pass = True`).
- **Confound Elimination (`v2` protocol):** All 8 primary arms match `lam_v = 1.00` (unbiased MC critic targets for critic-using arms; causal discounted MC returns-to-go for faithful critic-free Zeng `2511.03710` & EBPO `2602.05165` with `decay = 0.75`); `gae_std_lamv095` is retained as a secondary reference; `ustein_v2_strict_split_crossfit` uses strictly independent per-fold advantage normalization (zero `O(1/B)` cross-fold z-score coupling).

| Arm (`5` seeds/env, `B = 256, K = 8`) | `DelayedChain` (`H=32`) | `HighVarDense` (`H=128`) | `CartPole-Delayed` (`H=96`) | `Anisotropic` (`H=32`) | Mean % Best-Arm | 4-Env Mean Norm Final | 4-Env Mean Norm AUC |
| :--- | --: | --: | --: | --: | --: | --: | --: |
| **`ustein_v2_insample`** | `4.8308 ± 0.0034` | `29.7658 ± 0.1553` | `57.5641 ± 1.4547` | `7.0001 ± 0.3757` | **`98.32%`** | `0.9532` | `0.9590` |
| **`ustein_v2_strict_split_crossfit`** (`X3` 2-fold) | `4.8045 ± 0.0112` | `29.7955 ± 0.1379` | `56.4076 ± 1.6426` | `6.1023 ± 0.8049` | `94.66%` | `0.8827` (`92.6%`) | `0.8439` |
| `ebpo2026_criticfree_welford` *(critic-free)* | `4.8467 ± 0.0010` | `26.3237 ± 0.2488` | `57.4998 ± 0.2823` | `7.3552 ± 0.0082` | `96.72%` | `0.7577` | `0.7832` |
| `zeng2025_criticfree_js` *(critic-free)* | `4.8473 ± 0.0014` | `26.1580 ± 0.4748` | `57.7589 ± 0.3561` | `7.3523 ± 0.0072` | `96.69%` | `0.7509` | `0.7945` |
| `mc` (`lam_pi = 1.00, lam_v = 1.00`) | `4.8497 ± 0.0008` | `26.2476 ± 0.3084` | `57.0633 ± 0.2962` | `7.3596 ± 0.0040` | `96.50%` | `0.7470` | `0.7726` |
| `feng2019_euc_js` *(Euclidean MC-vs-GAE)* | `3.1861 ± 1.0009` | `30.1023 ± 0.1949` | `40.8168 ± 1.6053` | `3.3263 ± 0.0687` | `70.39%` | `0.4104` | `0.4367` |
| `ustein_v2_strict_split_holdout` (`X3` 1-shard) | `3.4164 ± 0.8334` | `26.1349 ± 0.4485` | `50.6527 ± 1.4672` | `3.6660 ± 0.3656` | `73.69%` | `0.3376` | `0.1717` |
| `gae_lamv100` *(critic-matched)* | `0.7327 ± 0.0014` | `29.9429 ± 0.1674` | `40.8634 ± 1.8241` | `3.2617 ± 0.0589` | `57.41%` | `0.2482` | `0.2868` |
| `gae_std_lamv095` *(secondary ref)* | `0.7368 ± 0.0008` | `29.9786 ± 0.1419` | `40.5395 ± 1.3550` | `3.2033 ± 0.0094` | `57.12%` | `0.2425` | `0.2886` |

- **Cross-Regime Scope Calibration:** Measured by mean % of best-arm return (avoiding min-max scale exaggeration), the gap across top arms is narrow: `ustein_v2_insample` (`98.32%`), `ebpo2026_criticfree_welford` (`96.72%`), `zeng2025_criticfree_js` (`96.69%`), `mc` (`96.50%`), and `ustein_v2_strict_split_crossfit` (`94.66%`). Critic-free Zeng (`2511.03710`) and EBPO (`2602.05165`) lack a temporal critic by design, outperform `ustein_v2_insample` on `2/4` (`ebpo` on `DelayedChain` & `Anisotropic`) to `3/4` (`zeng` on `DelayedChain`, `CartPole-Delayed`, & `Anisotropic`) synthetic MDPs (and outperform `X3 crossfit` on `3/4` MDPs), and trail only on `HighVarDense-T128` (`26.16` / `26.32` / `26.25` vs `ustein_v2_insample` `29.77` [`p = 0.00057 / 0.00019 / 0.00012`] and `strict_split_crossfit` `29.80` [`p = 0.00123 / 0.00004 / 0.00008`]). Adaptation caveats: Zeng and EBPO were adapted to single-MDP Deep RL via arbitrary `Q = 16 × G = 16` i.i.d. batch slicing (and un-debiased EBPO `tau2_glob`), and faithful critic-free Zeng/EBPO have not yet been evaluated on heterogeneous-prompt LLM RLVR. `strict_split_holdout` (`0.3376`, `73.69%`) loses `7/8` of the batch gradient for the policy update; 2-fold `strict_split_crossfit` recovers `92.6%` of in-sample min-max normalized score (`0.8827`, `94.66%` of best-arm return).
- **Lean `E2_B7`, `X3` & `USteinRL` Thm 3 Stress Test (with Scope Disclosures):**
  - Exact `K = 2` matched-variance witness (`s2 = Var(cexX) = 3`) reproduces `1899/361 = 5.260388 > 3.0` (unfloored estimated-`tau`: `5.6250`), whereas floored `EMA(0.35)` (`2.7204`) and `EMA(0.15)` (`2.4146`) fall below unshrunk `3.0` (`oracle = 2.25`).
  - **Decoupled hold-out variance & `EMA(0.35)` disclosures (`USteinNonUniformity` Thm 2(ii)):** In Theorem 2(ii)'s arbitrary-`K` refutation regime, the hold-out noise variance `s2 < 9*(1/4)^K` is decoupled from the fixed shard variance `Var(cexX) = 3` (distinct from Thm 2(i)'s matched `s2 = Var(cexX) = 3` at `K = 2`). Raw plug-in MSE inflates `14.55x` (`K=2`) to `99.00x` (`K=16`), while the `G3-S0` `EMA(0.35)` stress test evaluates `EMA(0.35)` with **oracle `known_tau`** and **`n_steps = 20` stationary pooling**, staying at `1.014x` (`K=2`) and `0.998x–1.000x` (`K=4..16`) with **`ustein_v2_ema035_beats_unshrunk = False` at `K = 2` and `K = 16`** (`True` at `K = 4, 8`).
  - **Anisotropic stress & formal-to-deployed scope gap:** On anisotropic `d=64, kappa=1e4` Gaussian and Student-t(`df=3`) shards, Euclidean plug-in inflates MSE to `6.56x–9.90x` while damped `P^{-2}` + `EMA(0.35)` achieves `0.9531x–0.9622x` (Gaussian) and `0.9682x–0.9914x` (Student-t); `USteinRL` Thm 3 anisotropic excess risk matches exact `123201/550 = 224.001818`. Note the formal-to-deployed scope gap: Lean `USteinNonUniformity` Thm 3 (`X3`) formalizes shrinking an unbiased hold-out estimator toward `0` (equivalently, an orthogonal-innovation / zero-variance target with zero cross-covariance), whereas deployed `U-Stein RL v2` blends correlated estimators with estimated cross-covariance `C = Cov(r, d)`, temporal EMA smoothing, and `z`-score gates.

### 4.2 Stage-1 Live Dual-LoRA `Qwen/Qwen2.5-3B-Instruct` RLVR (`G3-S1`)

- **Receipt:** [`results/wave_b/g3_s1_ustein_3b_rlvr_s42.json`](results/wave_b/g3_s1_ustein_3b_rlvr_s42.json) (`actor = 29,933,568`, `critic = 29,935,617` LoRA `r=16` params, `1x H200`, `0` NaNs across all completed steps).
- **Completion Status:** `toolmath_flaky_repl` (`p_env = 0.45`, `24` steps, `G=8`, `8` prompts/step, `n_eval = 128` greedy, Step-0 `58.59%`, `L_fail/L_ok = 4.544`) completed **`6/6` arms**. `math_l1to4` completed warm-start (`val_R2 = 0.4020`, `train_R2 = 0.7496`), matched VRAM probe (`70,299.86 -> 70,299.94 MiB`, `+0.08 MiB`, `0.0 MiB` persistent), and `gae_095` steps `1–8` (`54.69% -> 57.81%`) before hitting the `5400 s` VM watchdog (`exit_code = 124`, `5,570 s` total wall time).

| `toolmath_flaky_repl` Arm (`24` steps, `0` NaNs) | Step-8 Pass@1 | Step-16 Pass@1 | Final Pass@1 (`Delta`) | Eval AUC | Final KL (`Mean KL`) | `mean (w_e, w_l)` | Mean Step Time (`Extra Ctrl`, `%`) |
| :--- | --: | --: | --: | --: | --: | --: | --: |
| **`ustein_v2_insample`** | **`74.22%`** | `82.03%` | `83.59%` (`+25.00 pp`) | **`0.75781`** | `0.16410` (`0.08929`) | `(0.938, 0.918)` | `29.921 s` (`+5.054 s`, `16.89%` / `14.65%` e2e) |
| `vapo_causal_loo` | `69.53%` | **`82.81%`** | **`84.38%`** (`+25.78 pp`) | `0.74609` | `0.28501` (`0.04979`) | `(1.000, 1.000)` | `25.776 s` (`+0.013 s`, `0.05%`) |
| `gae_095` | `72.66%` | `79.69%` | `83.59%` (`+25.00 pp`) | `0.74479` | `0.06579` (`0.05331`) | `(1.000, 1.000)` | `26.097 s` (`0.000 s`, `0.00%`) |
| `ustein_v2_strict_crossfit` (`X3`) | `67.97%` | `80.47%` | `82.81%` (`+24.22 pp`) | `0.73047` | `0.08963` (`0.03528`) | `(0.836, 0.974)` | `31.201 s` (`+5.200 s`, `16.67%` / `19.56%` e2e) |
| `feng2019_euc_js` *(MC vs GAE095)* | `68.75%` | `78.91%` | `82.81%` (`+24.22 pp`) | `0.72786` | `0.06750` (`0.02953`) | `(0.861, 0.861)` | `28.938 s` (`+2.669 s`, `9.22%`) |
| `ebpo2026_welford` *(excluded — see below)* | `65.62%` | `76.56%` | `75.00%` (`+16.41 pp`) | `0.69661` | `0.05604` (`0.03310`) | `(1.000, 1.000)` | `26.440 s` (`+0.026 s`, `0.10%`) |

**Eight Mandatory Disclosures (`G3-S1`):**
1. **Single-seed `n = 128` statistical parity, KL trade-offs, and `mc_100` omission:** All 5 valid `toolmath_flaky_repl` arms end within `2/128` items of one another (`106–108/128`, `82.81%–84.38%`, pairwise Fisher exact `p = 0.87–1.00`; `vapo_causal_loo` `108/128` vs `ustein_v2_insample`/`gae_095` `107/128`: `p = 1.00`). While `ustein_v2_insample` has `-42.42%` lower step-24 final KL than `vapo_causal_loo` (`0.16410` vs `0.28501`), its 24-step mean KL is `+79.32%` higher (`0.08929` vs `0.04979`) and its final KL is `2.49x` higher than `gae_095` (`0.16410` vs `0.06579`). Moreover, `ustein_v2_strict_crossfit` (`X3`) trailed both `gae_095` and `vapo_causal_loo` (`0.73047` AUC, `82.81%` final at `+19.56%` e2e overhead vs `insample`'s `+14.65%` e2e), and `mc_100` was omitted from `G3-S1`.
2. **`s42` receipt `ustein_v2_strict_crossfit` cross-fold coupling (now fixed in code):** In the committed `s42` receipt, `ustein_v2_strict_crossfit` applied joint batch z-score normalization across both folds and shuffled across `mu = 4` PPO minibatches, creating cross-fold coupling. Per-fold independent advantage normalization is now fixed and unit-tested (`crossfit_fold_isolation_max_diff == 0.0`) in [`run_g3_s1_ustein_3b_rlvr.py`](run_g3_s1_ustein_3b_rlvr.py) for future runs.
3. **`s42` warm-start / RL prompt overlap (now offset in code):** In the committed `s42` receipt, RL steps `1–6` (and part of step `7`) reused prompts drawn during critic warm-start collection; the RL prompt cursor is now offset past the warm-start pool in code for future runs.
4. **`ebpo2026_welford` arm excluded from EBPO superiority claims:** In [`run_g3_s1_ustein_3b_rlvr.py`](run_g3_s1_ustein_3b_rlvr.py), `ebpo2026_welford` shrank the neural critic value vector `v_ebpo = (1 - s_i) * v_seq + s_i * mu_glob` inside `GAE(0.95)` rather than implementing critic-free EBPO (`arXiv:2602.05165`). Its `75.00%` result is NOT cited as an EBPO baseline defeat; use `G3-S0` (`ebpo2026_criticfree_welford`) for faithful critic-free EBPO comparisons.
5. **`feng2019_euc_js` target difference:** `feng2019_euc_js` blended `MC` with `GAE(0.95)` rather than `VAPO Causal-LOO` (the base estimator used by `ustein_v2_*`).
6. **Held-out critic validation $R^2$:** On `toolmath_flaky_repl`, held-out warm-critic `warm_critic_val_r2 = 0.3171` (`warm_critic_train_r2 = 0.4306`; the receipt key `warm_critic_initial_r2 = 0.4306` took `max(train_R2, val_R2)` and is not reported as validation fit).
7. **Persistent vs transient VRAM accounting:** Persistent extra controller VRAM in `run_g3_s1` is `0.0 MiB` (reusing AdamW `exp_avg_sq`; contrast `ustein_v2.py`'s persistent `3P` FP32 Welford buffers, `422.6 MiB` on `F2`'s `36.93M` actor LoRA params). The `+0.09 MiB` matched-batch peak delta (`81,744.82` vs `81,744.73 MiB`, `79.83 GiB`) is peak-masked by dense `151,936`-vocab PPO logits; transient FP32 Welford accumulators occupy `~7P` (`~800 MiB` on `29.93M` LoRA parameters) during the controller phase before being freed.
8. **Measured step runtime overhead:** On 3B Dual-LoRA `toolmath`, the U-Stein controller adds `+5.054 s` net extra (`ustein_v2_insample`: `ctrl_or_oldlp` `4.86–6.63 s`, mean `5.895 s` incl. `0.841 s` `old_lp` baseline -> `16.89%` net share / `14.65%` e2e step overhead vs `gae_095` `26.097 s`) and `+5.200 s` net extra (`ustein_v2_strict_crossfit`: `ctrl_or_oldlp` `5.22–6.65 s`, mean `6.041 s` -> `16.67%` net share / `19.56%` e2e overhead), i.e., `~15–20%` total step overhead, not `< 2%`.

---

## 5. Track G4 (`GradedGRPOFrobenius`: `E1`, `V1_3`, `X2 Part A`) — Large-`G` Scaling (`G4-S0`) & `Qwen2.5-1.5B` (`G4-S1`)

### 5.1 Stage-0 Exact Large-`G` Scaling & Confound-Free Neural MLP (`G4-S0`)

- **Receipt:** [`results/wave_a/g4_s0_curl_scaling.json`](results/wave_a/g4_s0_curl_scaling.json) (`84.96 s` CPU, `kill_gate_pass = True`).
- **Exact Multinomial Scaling (`G = 2..64`, `R_graded = (0,1,2,4)`, `L = (1,2,4,8)`, `p = (0.4,0.25,0.2,0.15)`, `eps = 1e-4`, analytic vs FD err `<= 1.98e-9`):**
  - `exact_loo_const_len`: `0.0000` curl, `|frob3| <= 7.15e-16`, closed-loop `||W||_2 = 8.58e-17` at `G = 32`.
  - `std_grpo_const_len`: `||d omega||_F = 0.7891` (`G=32`) / `0.7473` (`G=64`) converging to exact `V1_3` Vandermonde limit `0.7117`, while `|omega ^ d omega| / ||omega||^3` decays `33.83x` from `G = 8` (`0.3047`) to `G = 64` (`0.0090`, `O(1/G)`). Closed-loop `||W||_2 = 5.4920e-3` (`G=32`).
  - `std_grpo_per_sample_invL` (`1/|o_i|`): NO decay at `G = 32 / 64`: graded `|omega ^ d omega| / ||omega||^3 = 0.0492 / 0.0530` (limit `0.0555`), binary `0.2313 / 0.2292` (limit `0.2272`), closed-loop `||W||_2 = 1.6728e-2` (`G=32`).
  - Uncentered binary REINFORCE `batchScoreFieldG` (`X2 Part A`, `GradedGRPOFrobenius` Thm 4): NO `O(1/G)` decay: `Delta^2 |curl2| = 0.6363` (`G=32`) / `0.6207` (`G=64`, limit `0.6055`). Separately, centered 4-outcome `batch_mean_len_loo` exhibits `||d omega||_F = 0.7181` (`G=32`) / `0.6610` (`G=64`, limit `0.6063`, closed-loop `||W||_2 = 5.7420e-3` at `G=32`).
- **Confound-Free 5-Seed `d = 128` MLP at `G = 32` (Identical `beta_kl = 0.045` across all 4 arms):**

| Arm (`G = 32`, `beta_kl = 0.045`, `5` seeds) | Primary `Delta J_KL` (`Ratio vs LOO`) | Primary `d*` | `||p_A - p_M||_fin` | `J_spread` | SGD PLR *(LR-confound check)* | Step-0 Grad-Matched `Delta J_KL` (`Ratio`) |
| :--- | --: | --: | --: | --: | --: | --: |
| `exact_loo_const_len` | `0.00067` (`1.0x`) | `0.0148` | `0.0174` | `0.0083` | `2.094` | `0.00067` (`1.0x`) |
| `std_grpo_const_len` | `0.06851` (`103x`) | `0.1749` | `0.2886` | `0.5970` | `1.890` | `0.00089` (`1.3x`) |
| `batch_mean_len_loo` (`X2 Part A`) | `0.08847` (`133x`) | `0.2422` | `0.1172` | `0.0287` | `2.301` | `0.03119` (`46.9x`) |
| `std_grpo_per_sample_invL` (`1/|o_i|`) | `0.27078` (`407x`) | `0.3949` | `0.2306` | `0.1885` | `1.863` | `0.23149` (`348x`) |

*(Note: Unrounded `exact_loo_const_len` `Delta J_KL = 0.000665` yields exact `103.0x / 133.0x / 407.2x` primary and `46.9x / 348.1x` Step-0 control ratios. The prior `G4-S0 v1` SGD PLR spike vanished once `beta_kl` was matched at `0.045`, confirming SGD PLR was an LR-scale confound.)*

### 5.2 Stage-1 Live Full-Weight BF16 `Qwen/Qwen2.5-1.5B-Instruct` (`G4-S1` Part A + Part B)

- **Receipt:** [`results/wave_c/g4_s1_graded_curl_llm_s42.json`](results/wave_c/g4_s1_graded_curl_llm_s42.json) (Part A from `g4-s42` merged with Part B from [`results/wave_c/part_b_gpu/g4_s1_graded_curl_llm_s42.json`](results/wave_c/part_b_gpu/g4_s1_graded_curl_llm_s42.json); `1,543,714,304` full-weight BF16 params, `0` NaNs across all `8` arms; note Part B's `trained` curl probe evaluated `base_ref_shifted_interior_eval`, not a Part A trained checkpoint).
- **Part A Online 5-Tier Graded Training (`G = 8` & `G = 32`, matched `b_prompts = 4`, `12` steps = `48` prompts, `L_max = 384`, `concise_thresh = 290`, `beta_kl = 0.02`, `lr = 3e-6`, Step-0 graded `0.34375`, pass@1 `0.36719`, len `329.94`, `n = 128` greedy):**

| `G` & Arm (`Step-0 grad-norm calibrated`) | `alpha` | Eval Final Graded (`Delta`) | Eval Pass@1 | Eval Len | Eval Final KL | `PLR_master` | Mean Step Cos |
| :--- | --: | --: | --: | --: | --: | --: | --: |
| **`G = 8` (`384` completions/arm):** | | | | | | | |
| `std_grpo_invL` (`1/|o_i|`) | `1.000` | `0.35547` (`+0.0117`) | `0.34375` | `312.64` | `0.003694` | **`1.3548`** | **`0.83044`** |
| `batch_mean_len_loo` (`X2 Part A`) | `2.327` | `0.36133` (`+0.0176`) | `0.34375` | `300.34` | **`0.012711`** | `1.2892` | `0.85685` |
| `std_grpo_const_len` | `1.280` | **`0.39844`** (`+0.0547`) | **`0.39062`** | `301.27` | `0.011110` | `1.3272` | `0.84321` |
| `exact_loo_const_len` | `3.013` | `0.35352` (`+0.0098`) | `0.34375` | `310.49` | `0.009950` | `1.3129` | `0.85642` |
| **`G = 32` (`1,536` completions/arm):** | | | | | | | |
| `std_grpo_invL` (`1/|o_i|`) | `1.000` | **`0.41406`** (`+0.0703`) | **`0.39844`** | `307.99` | `0.005830` | **`1.3790`** | **`0.82471`** |
| `batch_mean_len_loo` (`X2 Part A`) | `2.566` | `0.36719` (`+0.0234`) | `0.33594` | `302.76` | **`0.016303`** (`1.85x`) | `1.3437` | `0.84391` |
| `std_grpo_const_len` | `1.145` | `0.35742` (`+0.0137`) | `0.35156` | `311.69` | `0.010203` | `1.3314` | `0.85099` |
| `exact_loo_const_len` | `3.417` | `0.35742` (`+0.0137`) | `0.35938` | `314.59` | `0.008820` | `1.3266` | `0.85191` |

- **Part A Short-Horizon Disclosure:** Consistent with `E1` and `X2 Part A`, `std_grpo_invL` has the highest parameter-space `PLR_master` (`1.3548` / `1.3790`) and lowest consecutive-step probe cosine (`0.83044` / `0.82471`) at both `G = 8` and `G = 32`, and `batch_mean_len_loo` incurs the highest eval KL (`0.012711` / `0.016303`, `1.85x` vs `exact_loo` at `G = 32`). Candidly, in this single-seed `n = 128` run, `exact_loo_const_len` finished last in graded reward at `G = 8` (`0.35352` vs `0.39844` for `std_grpo_const_len`) and tied-last at `G = 32` (`0.35742`), while `std_grpo_invL` attained the highest 12-step eval graded reward (`0.41406`) and pass@1 (`0.39844`) at `G = 32` because its `1/|o_i|` weighting pushes completions below the rubric's explicit `<= 290` token Tier-4 concise-bonus threshold (`Tier 4 = 23.44%` vs `17.19%` for `exact_loo`).
- **Part B Exact FP64 Real-LLM Pullback Probe (Explicit Scope Calibration):** Part B evaluates the exact pullback of the 4-outcome multinomial simplex 1-form (`R = [0, 0.25, 0.5, 1.0]`, `L = [48, 96, 192, 384]`, `p_eval = [0.4, 0.25, 0.2, 0.15]`) onto (i) a 6D orthonormal LoRA subspace of real `1.54B` `Qwen2.5-1.5B` `lm_head` weights (`151,936 x 1,536`, `max_autograd_vs_fd_err = 3.63e-11`; note that the secondary `part_b_i_lm_head_autograd_curl_trained` block evaluated `checkpoint = "base_ref_shifted_interior_eval"` at `p_eval = [0.22, 0.23, 0.25, 0.30]` on base reference weights rather than a Part A trained checkpoint) and (ii) Layer-27 SwiGLU (`r = 64`) + `lm_head` expected-gradient integration (`AdamW`, `RMSProp`, `Muon`, `beta_kl = 0.075`, `320` steps). Both probes are exact **restricted 4-outcome simplex pullbacks on real LLM weights**, NOT full autoregressive sequence-space Jacobian integration over all `V^L` trajectories.

| Part B Arm (`Qwen2.5-1.5B` `lm_head` & Layer-27) | `||d omega||_F` (`G=8 / 32 / inf`) | Curl Ratio (`G=32/G=8`) | `|omega^domega|/||omega||^3` (`G=8 / 32 / inf`) | `frob3` Ratio (`G=32/G=8`) | Layer-27 `G=32` `Delta J_KL` (`d*`) | Layer-27 `G=32` `max_policy_split` (`J_spread`) |
| :--- | --: | --: | --: | --: | --: | --: |
| `exact_loo_const_len` | `2.54e-20 / 6.31e-20 / 2.35e-20` | `0.000` | `7.01e-13 / 1.17e-12 / 6.97e-13` | `0.000` | `0.00000` (`0.00043`) | `0.00070` (`0.00000`) |
| `batch_mean_len_loo` (`X2 Part A`) | `3.71e-6 / 2.50e-6 / 2.11e-6` | `0.6743`¹ | `0.2334 / 0.0445 / 1.60e-13` | `0.1908` | `0.00639` (`0.09457`) | `0.00031` (`0.00002`) |
| `std_grpo_invL` (`1/|o_i|`) | `4.34e-5 / 3.21e-5 / 2.81e-5` | `0.7391` | `0.1154 / 0.1909 / 0.2202` | `1.6540` | `0.05686` (`0.30100`) | `0.00072` (`0.00026`) |
| `std_grpo_const_len` | `1.43e-5 / 1.16e-5 / 1.04e-5` | `0.8106` | `2.7159 / 0.2585 / 2.94e-13` | `0.0952` | `0.00005` (`0.00858`) | `0.00039` (`0.00013`) |

> ¹ `verification_checks.part_b_batch_mean_len_nondecay_curl.pass = false` because `curl_frob(G=32) = 2.5016e-6` and `curl_frob(G=inf) = 2.1056e-6` fell below the hardcoded `> 1e-5` absolute curl magnitude guard in `run_g4_s1_graded_curl_llm.py`, while the decay ratio `curl_frob(G=32) / curl_frob(G=8) = 0.6743` PASSED the `> 0.50` ratio check and converged monotonically to its nonzero `G = inf` asymptotic limit (`84.2%` of `G=32`).
>
> **Part B(ii) Zero Converged Optimizer Split (`v0.9.1` reconciliation):** Across converged `AdamW`, `RMSProp`, and `Muon` on Layer-27 SwiGLU + `lm_head`, Part B(ii) measured **zero converged optimizer split** (`max_policy_split = 0.00072` under `std_grpo_invL` vs `0.00070` under `exact_loo_const_len` at `G = 32`; `0.00052` vs `0.00070` at `G = 8`; `J_spread <= 0.00026`). The `Delta J_KL = 0.05686` (`d* = 0.30100`) shift under `std_grpo_invL` reflects Level-0 `E[R/L]` length bias relative to `J`, not distinct converged optimizer equilibria.

---

## 6. Track G5 (`PairwiseLOOLowerBound` `E5` + `RetraceL2Frontier` `E3`) — Stage-0 (`G5-S0`) & Live PairRM-hf SPPO (`G5a-S1 v2`)

### 6.1 Stage-0 Tournament Scaling & Retrace $\ell_2(d_\pi)$ Frontier (`G5-S0`)

- **Receipt:** [`results/wave_a/g5_s0_pairwise_and_retrace.json`](results/wave_a/g5_s0_pairwise_and_retrace.json) (`31.28 s` CPU, `all_assertions_passed = true`, `kill_gate_g5a_pass = True`).
- **Part A (`E5` Pairwise LOO):**
  - Across 4 environments (`condorcet_3cycle`, `rpsls_5arm`, `noisy_bt_12arm`, `multicriteria_e21_5arm`, 5 seeds each) at `K = 8` (`8` vs `28` calls = `3.5x` fewer) and `K = 16` (`16` vs `120` calls = `7.5x` fewer), `e5_cyclic_2query` attains `98.15%–100.10%` (mean `99.59%`) equal-step convergence parity vs `full_k2` (PyTorch E2.1 neural parity: `99.81%` at `K=8`, `99.95%` at `K=16`).
  - Empirical conditional win-rate variance ratio `cyclic / indep` matches theory: `K=5: 0.3325` vs `0.3333`, `K=8: 0.4173` vs `0.4167`, `K=16: 0.4653` vs `0.4643` (exact `0.0` zero-sum batch residual).
  - Gradient variance ratio vs `full_k2`: `1.391x–1.916x` (mean `1.659x`) at active/initial policy (`< 2x` across `8/8` cells), and `1.057x–2.369x` (mean `1.738x`) at exact/near NE — exceeding `2x` on pure-cycle NE at `K = 16` (`rpsls_5arm`: `2.3689x`; `condorcet_3cycle`: `2.0342x`; `multicriteria_e21`: `2.0359x`) where signal `s(y) = 0`.
  - Fixed-`eta` matched judge-call budget: `e5_cyclic_2query` beats `full_k2` in `8/8` cells (`1.530x–40.062x`, mean `9.636x` lower duality gap). **Caveat:** this comparison holds PairRM judge calls constant rather than rollout/generation compute.
- **Part B (`E3` Retrace $\ell_2(d_\pi)$ Frontier & Touati 2018 Double Separation):**
  - Across `1,170,000` chain-cut-grid evaluations (`1,000` random chains per `S ∈ {2,4,8}`, `gamma ∈ [0.5, 0.99]`, `L ∈ {1,2,4,8,16}`): **`0 / 1,170,000`** $\ell_2$ bound violations, `0` $\ell_\infty$ violations, and `0` expansions inside the uniform contraction phase (`sum_{t=1}^L gamma^{2t} < 1`; all-horizon `|gamma| <= 1/sqrt(2) = 0.7071`).
  - Exact rational certificate (`gamma = 9/10, L = 2`, `cexP`): `||M_c e_0||_2 / ||e_0||_2 = 1.155931 > 23/20`, `||M_c||_2 = 1.157159`, `||M_c||_inf = 891/1000`, `rho(M_c) = 0.824900` (transient step-1 expansion followed by asymptotic contraction to `8.9e-5` at step 50).
  - Double separation vs Touati et al. (ICML 2018, `arXiv:1705.09322`, projected linear-FA `A = (6*gamma - gamma*lam - 5)/(2*(1 - gamma*lam))`): (i) `E3` expands tabular $\ell_2(d_\pi)$ (`1.0245` / `1.1572`) while Touati contracts (`mu_proj = 0.8000` / `0.9818`) at `gamma = 0.80 / 0.90, lam = 0.5, L = 2`; (ii) Touati diverges (`mu_proj = 1.0800`, `46.90x` at step 50) while `E3` strictly contracts (`||M_c||_2 = 0.9000`) at `gamma = 0.90, lam = 0.0, L = 1`.

### 6.2 Stage-1 Live Full-Weight BF16 `Qwen2.5-1.5B-Instruct` + `llm-blender/PairRM-hf` (`G5a-S1 v2`)

- **Receipt:** [`results/wave_b/g5a_s1_pairrm_sppo_s42.json`](results/wave_b/g5a_s1_pairrm_sppo_s42.json) (`1,181.63 s`, `1x H200`, `Qwen/Qwen2.5-1.5B-Instruct` `1.54B` BF16 + `llm-blender/PairRM-hf` `436,014,081` params, UltraFeedback `128` train / `64` eval, `beta_sppo = 0.02`, `lr = 1e-6`, `max_grad_norm = 50.0`, `0` NaNs, `grad_clip_frac = 0.0`, balanced round-robin orientation `max_vertex_pos_imbalance <= 1`).
- **Frozen `19,269,632`-Parameter Last-Layer Diagnostic (`32` prompts × `K ∈ {8, 16}`, `100` / `1,000` permutations, `position_asymmetry_abs_probe = 0.1074`):**

| `K` | Estimator | PairRM Calls / Prompt | `emp_cond_ratio` (Theory) | `grad_cos` (`100` / `1,000` perms) | `grad_total_var_ratio` vs `full_k2` | Call-Adjusted Efficiency |
| :-: | :--- | --: | --: | --: | --: | --: |
| `8` | `e5_cyclic_2query` | `8` (`3.50x`) | `0.4159` (`0.4167`) | `0.99757` / `0.99980` | `1.5115x` (`1.5151x`) | `2.32x` (`2.01x` GPU-time) |
| `8` | `unif2_fullk_loo` *(2 resp/prompt)* | `13` (`2.15x`) | `0.0000` (exact) | `0.98034` / `0.99862` | `6.0350x` (`6.0519x`) | `0.36x` |
| `8` | `e5_indep_2query` | `8` (`3.50x`) | `1.0000` (ref) | `0.99407` / `0.99898` | `3.0424x` (`3.0540x`) | `1.15x` |
| `16` | `e5_cyclic_2query` | `16` (`7.50x`) | `0.4655` (`0.4643`) | `0.99754` / `0.99979` | `1.6400x` (`1.6453x`) | **`4.57x`** (**`4.58x`** GPU-time) |
| `16` | `unif2_fullk_loo` *(2 resp/prompt)* | `29` (`4.14x`) | `0.0000` (exact) | `0.94187` / `0.99777` | `11.8040x` (`11.5619x`) | `0.35x` |
| `16` | `e5_indep_2query` | `16` (`7.50x`) | `1.0000` (ref) | `0.99382` / `0.99950` | `3.2526x` (`3.3035x`) | `2.31x` |

- **Live Online SPPO Timing & Held-Out Symmetric Win-Probability (`n = 64` eval prompts, Step-0 `0.5000`):**

| Scale & Arm | Steps (Base / Final) | PairRM Calls | PairRM GPU Fwd (s) | PairRM GPU Speedup | PairRM Fraction of Step Time | Equal-Step Sym Win Prob (`Delta` vs `full_k2`) | Final-Step Sym Win Prob | `clip_frac` / `max_imb` |
| :--- | :-: | --: | --: | --: | --: | --: | --: | :-: |
| **`K = 8` (`2` prompts/step):** | | | | | | | | |
| `full_k2` | `20 / 20` | `1,120` | `5.3289 s` | `1.00x` | `5.67%` | `0.4843` (`—`) | `0.4843` | `0.0` / `1` |
| `unif2_fullk_loo` | `20 / 20` | `520` | `2.5949 s` | `2.05x` | `3.07%` | `0.4843` (`-0.0000`) | `0.4843` | `0.0` / `1` |
| `e5_cyclic_2query` | `20 / 40` | `320` / `640` | `1.7502` / `3.4050 s` | **`3.04x`** (`3.08x` wall) | `1.99%` | `0.4446` (`-0.0396`) | `0.4907` | `0.0` / `0` |
| **`K = 16` (`1` prompt/step):** | | | | | | | | |
| `full_k2` | `16 / 16` | `1,920` | `9.6856 s` | `1.00x` | `14.09%` | `0.4562` (`—`) | `0.4562` | `0.0` / `1` |
| `unif2_fullk_loo` | `16 / 16` | `464` | `2.2982 s` | `4.21x` | `3.75%` | `0.5333` (`+0.0771`) | `0.5333` | `0.0` / `1` |
| `e5_cyclic_2query` | `16 / 32` | `256` / `512` | `1.2886` / `2.3951 s` | **`7.52x`** (`7.47x` wall) | `2.06%` | `0.5126` (`+0.0564`) | `0.4238` | `0.0` / `0` |

**Mandatory Online SPPO Disclosures (`G5a-S1 v2`):**
1. **Near-zero online policy movement & below-`0.5000` final win probabilities:** With only `1–2` prompts/step over `16–20` base steps (`max_new_tokens = 256`), policy movement was near zero across all arms (`eval_final_kl_to_ref = 0.000602–0.001074`, i.e., `~0.0006–0.0011`), and final held-out (`n = 64`) symmetric win probabilities ended below `0.5000` for both `full_k2` (`0.4843` at `K=8`, `0.4562` at `K=16`) and `e5_cyclic_2query` (`0.4907` at `K=8`, `0.4238` at `K=16`; `unif2_fullk_loo`: `0.4843` at `K=8`, `0.5333` at `K=16`). Held-out win-probability oscillation (`K=8` `e5` `-0.0396` at step 20 and `+0.0064` at step 40; `K=16` `e5` `+0.0564` at step 16 and `-0.0324` at step 32) reflects short-horizon single-prompt variance rather than estimator bias (verified at `grad_cos = 0.9976/0.9975` at `100` perms and `0.9998` at `1,000` perms in the frozen diagnostic).
2. **PairRM wall-time share:** With a `436M` PairRM-hf judge and `1.54B` generator on H200, PairRM scoring accounts for `5.67%` of total step wall time for `full_k2` at `K = 8` and `14.09%` at `K = 16` (`1.99%` and `2.06%` under `e5_cyclic_2query`); autoregressive generation dominates step wall time (`87.3%` at `K=8`, `78.6%` at `K=16`). Judge savings dominate end-to-end cost primarily when scoring uses larger (`7B–70B`) pairwise reward models or API judges, or large `K`.
3. **Comparison basis:** Extended `2x`-step `e5_cyclic_2query` runs compare matched PairRM judge-call budgets (`640 < 1,120` at `K=8`; `512 < 1,920` at `K=16`), NOT matched rollout/generation compute.

---

## 7. Reproduction Commands & Primary Receipt Index

```bash
# Wave A ($0.00 CPU reproducers):
python3 experiments/v090_empirical/g1_s0_unit_sphere_td.py
python3 experiments/v090_empirical/g2_s0_overlong_phase.py
python3 experiments/v090_empirical/g3_s0_ustein_baselines.py --full
python3 experiments/v090_empirical/g4_s0_curl_scaling.py
python3 experiments/v090_empirical/g5_s0_pairwise_and_retrace.py

# Wave B / Wave C ($0.00 CPU --smoke preflight; launch on 1x H200 SPOT via launch_v090_spot.sh):
python3 experiments/v090_empirical/run_g2_s1_trl_group_soft_ramp.py --smoke
python3 experiments/v090_empirical/run_g3_s1_ustein_3b_rlvr.py --smoke
python3 experiments/v090_empirical/run_g4_s1_graded_curl_llm.py --smoke
python3 experiments/v090_empirical/run_g5a_s1_pairrm_sppo.py --smoke
```

| Receipt Path | Scope |
| :--- | :--- |
| [`results/wave_a/g1_s0_unit_sphere_td.json`](results/wave_a/g1_s0_unit_sphere_td.json) | `G1-S0` Linear + 5-seed MLP sweep (`kill_gate_pass = False`) |
| [`results/wave_a/g2_s0_overlong_phase.json`](results/wave_a/g2_s0_overlong_phase.json) | `G2-S0` Exact + MC TRL-group & soft-ramp phase diagram |
| [`results/wave_a/g3_s0_ustein_baselines.json`](results/wave_a/g3_s0_ustein_baselines.json) | `G3-S0` 180-run 9-arm Deep RL + `E2_B7` stress test |
| [`results/wave_a/g4_s0_curl_scaling.json`](results/wave_a/g4_s0_curl_scaling.json) | `G4-S0` Exact `G=2..64` scaling + confound-free `d=128` MLP |
| [`results/wave_a/g5_s0_pairwise_and_retrace.json`](results/wave_a/g5_s0_pairwise_and_retrace.json) | `G5-S0` `E5` tournament/SPPO + `E3` `1.17M`-eval Retrace frontier |
| [`results/wave_b/g2_s1_trl_group_soft_ramp_s42.json`](results/wave_b/g2_s1_trl_group_soft_ramp_s42.json) | `G2-S1` `Qwen2.5-3B` `s42` (`L_max=1024, lr=1e-6`, `0` NaNs) |
| [`results/wave_c/g2_s1_trl_group_soft_ramp_s43.json`](results/wave_c/g2_s1_trl_group_soft_ramp_s43.json) | `G2-S1` `Qwen2.5-3B` `s43` (`L_max=512, lr=3e-6`, high-trunc, `0` NaNs) |
| [`results/wave_b/g3_s1_ustein_3b_rlvr_s42.json`](results/wave_b/g3_s1_ustein_3b_rlvr_s42.json) | `G3-S1` Dual-LoRA `Qwen2.5-3B` `toolmath_flaky_repl` (`6/6`) + `math_l1to4` partial |
| [`results/wave_c/g4_s1_graded_curl_llm_s42.json`](results/wave_c/g4_s1_graded_curl_llm_s42.json) | `G4-S1` `Qwen2.5-1.5B` Part A (`G=8, 32`) + merged Part B pullback (`0` NaNs) |
| [`results/wave_b/g5a_s1_pairrm_sppo_s42.json`](results/wave_b/g5a_s1_pairrm_sppo_s42.json) | `G5a-S1 v2` `Qwen2.5-1.5B` + `PairRM-hf` (`K=8, 16`, `0` NaNs) |
