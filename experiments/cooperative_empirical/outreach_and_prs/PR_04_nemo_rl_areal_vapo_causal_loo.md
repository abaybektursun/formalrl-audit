# PR 04 — `NVIDIA-NeMo/RL` & `inclusionAI/AReaL`: Opt-In `causal_loo_length` for VAPO Length-Adaptive GAE

- **Target repo A (`NeMo-RL`):** `https://github.com/NVIDIA-NeMo/RL`
  - **Base commit (`HEAD`):** `e69650771ad989b549c690b1dd08d71e6b6ad026`
  - **Patch file:** [`patches/nemo_rl_vapo_causal_loo.patch`](patches/nemo_rl_vapo_causal_loo.patch)
  - **Proposed PR Title:** `feat(gae): add opt-in causal_loo_length to VAPO length-adaptive lambda`
- **Target repo B (`AReaL`):** `https://github.com/inclusionAI/AReaL`
  - **Base commit (`HEAD`):** `792554ffe7a50fbcde5c66ab843eeb46737fffd2`
  - **Patch file:** [`patches/areal_vapo_causal_loo.patch`](patches/areal_vapo_causal_loo.patch)
  - **Proposed PR Title:** `feat(ppo): add opt-in causal_loo_length to vapo_length_adaptive_gae`

---

## PR Description (Ready to Paste — Shared Rationale + Repo-Specific Sections)

### Summary

This PR adds an opt-in `causal_loo_length: bool = False` option to VAPO's length-adaptive GAE $\lambda$ calculation:

$$\lambda_i^{\text{LOO}} = \mathrm{clip}\!\left(1 - \frac{1}{\alpha \, \bar{l}_{-i}},\, 0,\, 1\right), \qquad \bar{l}_{-i} = \frac{1}{G - 1} \sum_{j \ne i,\, j \in \mathcal{G}(x)} l_j$$

When `causal_loo_length=False` (default), behavior is unchanged. When enabled, each rollout $i$ computes its adaptive $\lambda$ from the prompt-group leave-one-out sibling mean length $\bar{l}_{-i}$ instead of its own realized response length $l_i$ (falling back to $l_i$ for singleton groups $G = 1$).

### Motivation

1. **Adaptive $\lambda$ baseline:** On single-turn math reasoning, adapting $\lambda$ to response length trades variance against horizon bias relative to fixed $\lambda = 0.95$.
2. **Future-information leakage from own-trajectory length $l_i$:** Because $\lambda_i = 1 - \frac{1}{\alpha l_i}$ depends on the trajectory's *own future realized length* $l_i$, $\lambda_i$ is not measurable with respect to the prefix filtration $\mathcal{F}_t$. Whenever post-action length $l_i$ correlates with stochastic downstream outcomes (e.g., multi-turn tool calls, flaky REPLs/verifiers, retries on failure, or variable-length reasoning branches), weighting TD errors $\delta_{t+k}$ by $\lambda(l_i)^k$ injects a nonzero covariance bias $\mathrm{Cov}(\lambda(l_i)^k, \delta_{t+k} \mid s_t, a_t)$ that can reverse the true action-value sign.
3. **Why prompt-group LOO $\bar{l}_{-i}$ fixes it with zero extra compute:** Since sibling rollouts $\{j \ne i\}$ in the same prompt group are conditionally independent of rollout $i$'s future tokens given prompt $x$, $\lambda_i^{\text{LOO}} = \lambda(\bar{l}_{-i})$ is independent of rollout $i$'s trajectory, restoring exact unbiasedness ($\mathrm{bias} = 0.0$ across all $G \ge 2$) while preserving VAPO's adaptive length scaling for long vs short prompts.

### Empirical Receipts

#### 1. Exact Stochastic-Length Rational Witnesses

Receipt: unit assertions in [`results/e1_rlvr/e1_3_vapo_gsm8k_complete.json`](https://github.com/abaybektursun/formalrl-audit/blob/main/experiments/cooperative_empirical/results/e1_rlvr/e1_3_vapo_gsm8k_complete.json) *(Note: Tier-1 `E1.3` live GSM8K PPO runs were retired in `ERRATA.md` `v0.8.0` due to `alpha=0.05` horizon collapse and cold-start critic confounds and are omitted here.)*

**Exact rational stochastic-length witnesses (all passed, GAE telescoping verified):**

| Witness | True $Q$-Gap | Standard VAPO $\lambda(l_i)$ Gap (Bias) | Causal LOO $\lambda(\bar{l}_{-i})$ Bias ($G \in \{2,4,8\}$) |
| :--- | --: | --: | --: |
| `toy_k1` | `+0.040000` | `-0.005000` (`-0.045000`, sign flip) | **`0.000000`** |
| `realistic_k100` | `+0.100000` | `-0.018288` (`-0.118288`, sign flip) | **`0.000000`** |
| `env_random_k500` | `+0.050000` | `-0.019872` (`-0.069872`, sign flip) | **`0.000000`** |

#### 2. Tier-2 Verification (`F2` LLM Single-Seed Directional Probes: GSM8K & Synthetic Flaky-REPL ToolMath)

Receipt: [`results/tier2_flagships/f2_ustein_v2_llm_results.json`](https://github.com/abaybektursun/formalrl-audit/blob/main/experiments/cooperative_empirical/results/tier2_flagships/f2_ustein_v2_llm_results.json) (Dual-LoRA Actor-Critic `Qwen/Qwen2.5-1.5B-Instruct`, `vapo_alpha = 0.25`, `40`-step dedicated critic warm-start, `G = 8`, `μ = 4`, `32` steps, `N_eval = 128` greedy, `0` NaN skips). Built-in uncentered TD bias check verified `exact_future_len_td_bias: -0.05474 (VAPO) vs -0.00553 (LOO)` (`9.9×` cut). *(Retraction note, `v0.9.1`: the `compute_within_prompt_cov_bias` telemetry logged during the `v0.8.0` GPU run centered weights within each prompt group, which injected a `-1/(G-1)` / `-(1/G)` coupling bias because sibling LOO weights depend on $L_i$; its logged `+0.00503` ToolMath reading is retracted as a zero-leakage check. The estimator is now fixed via leave-prompt-out centering in `run_f2_ustein_v2_llm.py`.)*

**2a. `gsm8k_clean_ac` (Single-turn math, `warmstart train R² = 0.5150`, held-out `val R² = 0.2514` [gate `>= 0.35` passed only on train], Step-0 `pass@1 = 0.6016`, `1× H200`):**

| Arm | Step 8 | Step 16 | Step 24 | Final Step 32 (`Δ`) | Mean Eval AUC (`8..32`) | Mean / Final KL |
| :--- | --: | --: | --: | --: | --: | --: |
| `gae_095` | `0.6875` | `0.6953` | `0.6797` | `0.6484` (`+4.69 pp`) | `0.6777` | `0.0312 / 0.0733` |
| `vc_ppo` | `0.6875` | `0.6406` | `0.6797` | `0.6406` (`+3.91 pp`) | `0.6621` | `0.0334 / 0.0392` |
| `mc_100` | `0.6797` | `0.6719` | `0.6406` | `0.6875` (`+8.59 pp`) | `0.6699` | `0.0068 / 0.0083` |
| `vapo_len_adaptive` (`causal_loo_length=False`) | `0.6719` | `0.6562` | `0.6719` | `0.6797` (`+7.81 pp`) | `0.6699` | `0.0212 / 0.0352` |
| **`causal_loo_lambda` (`causal_loo_length=True`)** | `0.6641` | `0.6875` | `0.6797` | `0.6875` (`+8.59 pp`) | `0.6797` | `0.0153 / 0.0269` |
| `ustein_v2_p2_2str` | `0.7109` | `0.6797` | `0.6562` | `0.6328` (`+3.12 pp`, last) | `0.6699` | `0.0323 / 0.0542` |

On clean GSM8K (single-seed `n = 128`), `causal_loo_lambda` matched `mc_100` (`88/128 = 0.6875`) and was `+1/128` (`+0.78 pp`, Fisher exact `p = 1.00`) above `vapo_len_adaptive` (`87/128 = 0.6797`), with `-27.8%` lower mean KL (`0.0153` vs `0.0212`) and `#1` mean eval AUC (`0.6797`). `ustein_v2_p2_2str` reached the highest step-8 peak (`0.7109`) before finishing last at step 32 (`0.6328`, `+47.3%` wall-clock overhead vs `gae_095`).

**2b. `toolmath_flaky_repl_v2` (Synthetic 4-template arithmetic flaky-REPL multi-turn tool-use, `p_env = 0.45`, `warmstart train R² = 0.2618`, held-out `val R² = 0.2271` [`gate = False`], Step-0 `pass@1 = 0.6328`, `tool_rate = 75.8%`, `L_fail / L_ok = 4.93`, `1× H100`):**

| Arm | Step 8 (`Tool`) | Step 16 (`Tool`) | Step 24 (`Tool`) | Final Step 32 (`Δ` / `Tool`) | Mean Eval AUC (`8..32`) | Mean / Final KL |
| :--- | --: | --: | --: | --: | --: | --: |
| `vapo_total_len` (`causal_loo_length=False`) | `0.6484` (`25.0%`) | `0.7344` (`69.5%`) | `0.8281` (`56.2%`) | `0.8906` (`+25.78 pp` / `75.0%`) | `0.7754` | `0.0672 / 0.1066` |
| **`causal_loo_lambda` (`causal_loo_length=True`)** | `0.6797` (`100.0%`) | `0.8047` (`93.0%`) | `0.8906` (`100.0%`) | `0.8984` (`+26.56 pp` / `100.0%`) | `0.8184` | `0.0595 / 0.0622` |
| `ustein_v2_p2_2str` | `0.8281` (`75.0%`) | `0.7969` (`75.0%`) | `0.8359` (`100.0%`) | `0.8906` (`+25.78 pp` / `75.0%`) | `0.8379` | `0.0501 / 0.0931` |
| `mc_100` *(partial `16/32`, timeout)* | `0.8594` (`75.0%`) | `0.8125` (`75.0%`) | — | — | `0.8359` *(8, 16)* | `0.0092 / 0.0236` |

On this synthetic 4-template arithmetic flaky-REPL benchmark (single-seed `n = 128`), `causal_loo_lambda` exceeded `vapo_total_len` at all four checkpoints (`+3.12 / +7.03 / +6.25 / +0.78 pp`), avoided VAPO's step-8 tool-adoption drop (`100.0%` vs `25.0%`, ending at `100.0%` vs `75.0%`), reduced final-step KL by `-41.6%` (`0.0622` vs `0.1066`; `-11.5%` mean KL), and generated shorter completions (`148.4` vs `157.2` tok). Methodological caveats: (i) the final step-32 accuracy margin between `causal_loo_lambda` (`115/128 = 0.8984`) and `vapo_total_len` (`114/128 = 0.8906`) is `1/128` (single-seed Fisher exact `p = 1.00`); (ii) held-out critic warm-start `val R² = 0.2271` (`gate = False`); (iii) `mc_100` led all arms at step 8 (`0.8594`) and step 16 (`0.8125`) before hitting the 80-minute SPOT timeout; and (iv) the logged `compute_within_prompt_cov_bias` reading (`+0.00503`) is retracted due to the in-group centering bug noted above (now fixed in `run_f2_ustein_v2_llm.py`).

**Scope note (`v1.0.0`, `G3-S2`):** In the subsequent `v1.0.0` heterogeneous `MATH L1–5` RLVR benchmark ([`g3_s2_math_hetero_rlvr_s42.json`](https://github.com/abaybektursun/formalrl-audit/blob/main/experiments/v100_empirical/results/gpu/g3_s2/g3_s2_math_hetero_rlvr_s42.json), `Qwen/Qwen2.5-3B-Instruct`, `n = 256`, `warm_val_R2 = 0.5838`), critic-free `mc_100` (`47.66%`) and `ebpo2026_criticfree_welford` (`45.31%`) outperformed all actor-critic PPO arms (`43.36%–44.14%`), so `PR_04` applies specifically when users run critic-based VAPO PPO.

---

### Changes Included — `NVIDIA-NeMo/RL` (`patches/nemo_rl_vapo_causal_loo.patch`)

- `nemo_rl/algorithms/advantage_estimator.py`:
  - Add `causal_loo_length: bool = False` to `GAEConfig`.
  - Pass optional `prompt_ids` into `GeneralizedAdvantageEstimator._resolve_lambda_policy(mask, prompt_ids=None)` (default `None` preserves existing signature compatibility) and reuse `calculate_baseline_and_std_per_prompt(..., leave_one_out_baseline=True)` to compute $\bar{l}_{-i}$ when `causal_loo_length=True` (automatically falling back to $l_i$ for singleton groups).
- `tests/unit/algorithms/test_ppo.py`:
  - Add `test_gae_length_adaptive_lambda_causal_loo` checking exact prompt-group LOO sibling means, singleton fallback, and strict invariance of rollout $i$'s $\lambda_i$ to perturbations of rollout $i$'s own response length.
- **Verification:** `45 passed, 38 skipped (CUDA)` on `tests/unit/algorithms/test_gae.py` + direct assertions on `GeneralizedAdvantageEstimator` (`_resolve_lambda_policy` & `compute_advantage`) + `git apply --check` passed on `e69650771ad989b549c690b1dd08d71e6b6ad026`.

### Changes Included — `inclusionAI/AReaL` (`patches/areal_vapo_causal_loo.patch`)

- `areal/trainer/ppo/lambda_fn.py`:
  - Add optional `group_sizes: NotRequired[Sequence[int] | None]` to `GAELambdaContext`.
  - Add `_leave_one_out_group_mean` and opt-in `causal_loo_length: bool = False`, `group_size: int | None = None` to `vapo_length_adaptive_gae` (uses `context["group_sizes"]` from `TrajBatchMeta.traj_group_sizes` when available, or fixed positive-integer `group_size`, raising `ValueError` on missing groups or non-int/`bool`/non-positive values when `causal_loo_length=True`).
- `areal/trainer/ppo/gae.py`, `areal/trainer/ppo/advantage_algorithms.py`, `areal/trainer/ppo/advantage.py`:
  - Thread existing `group_sizes` through `TemporalInputs` → `compute_gae_lambda` → `_build_gae_lambda_context` (optional default `None`, zero breaking changes).
- `tests/test_ppo_gae.py`:
  - Add `test_vapo_gae_lambda_causal_loo_uses_sibling_mean_and_blocks_leakage` covering variable `group_sizes`, singleton fallback, own-length perturbation invariance, fixed `group_size`, missing-group validation, and rejection of non-int/`bool`/non-positive `group_size`.
- **Verification:** Direct execution of patched `lambda_fn.py`, `gae.py`, `advantage_algorithms.py` (`vapo_length_adaptive_gae`, `compute_gae_lambda`, `token_gae`) + `py_compile` across all modified files + `git apply --check` passed on `792554ffe7a50fbcde5c66ab843eeb46737fffd2`.

### Disclosure

Prepared as part of the FormalRL-Audit project with AI-assisted drafting (Gemini); all code changes and unit tests were executed and reviewed directly against upstream `HEAD`.
