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

This PR adds a small, strictly opt-in `causal_loo_length: bool = False` option to VAPO's length-adaptive GAE $\lambda$ calculation:

$$\lambda_i^{\text{LOO}} = \mathrm{clip}\!\left(1 - \frac{1}{\alpha \, \bar{l}_{-i}},\, 0,\, 1\right), \qquad \bar{l}_{-i} = \frac{1}{G - 1} \sum_{j \ne i,\, j \in \mathcal{G}(x)} l_j$$

When `causal_loo_length=False` (default), behavior is **100% unchanged**. When enabled, each rollout $i$ computes its adaptive $\lambda$ from the prompt-group leave-one-out sibling mean length $\bar{l}_{-i}$ instead of its own realized response length $l_i$ (gracefully falling back to $l_i$ for singleton groups $G = 1$).

### Motivation

1. **What VAPO's adaptive $\lambda$ already gets right (positive companion):** On single-turn deterministic math reasoning (GSM8K), adapting $\lambda$ to response length consistently outperforms fixed $\lambda = 0.95$ (`+8.3` to `+11.1 pp` pass@1 in our Tier-1 `Qwen2.5-1.5B` PPO ablation).
2. **Future-information leakage from own-trajectory length $l_i$:** Because $\lambda_i = 1 - \frac{1}{\alpha l_i}$ depends on the trajectory's *own future realized length* $l_i$, $\lambda_i$ is not measurable with respect to the prefix filtration $\mathcal{F}_t$. Whenever post-action length $l_i$ correlates with stochastic downstream outcomes (e.g., multi-turn tool calls, flaky REPLs/verifiers, retries on failure, or variable-length reasoning branches), weighting TD errors $\delta_{t+k}$ by $\lambda(l_i)^k$ injects a nonzero covariance bias $\mathrm{Cov}(\lambda(l_i)^k, \delta_{t+k} \mid s_t, a_t)$ that can reverse the true action-value sign.
3. **Why prompt-group LOO $\bar{l}_{-i}$ fixes it with zero extra compute:** Since sibling rollouts $\{j \ne i\}$ in the same prompt group are conditionally independent of rollout $i$'s future tokens given prompt $x$, $\lambda_i^{\text{LOO}} = \lambda(\bar{l}_{-i})$ is independent of rollout $i$'s trajectory, restoring exact unbiasedness ($\mathrm{bias} = 0.0$ across all $G \ge 2$) while preserving VAPO's adaptive length scaling for long vs short prompts.

### Empirical Receipts

#### 1. Exact Stochastic-Length Witnesses & Tier-1 `E1.3` GSM8K Parity (`Qwen/Qwen2.5-1.5B-Instruct`, `1× H200`)

Receipt: [`results/e1_rlvr/e1_3_vapo_gsm8k_complete.json`](https://github.com/abaybektursun/formalrl-audit/blob/main/experiments/cooperative_empirical/results/e1_rlvr/e1_3_vapo_gsm8k_complete.json)

**Exact rational stochastic-length witnesses (all passed, GAE telescoping verified):**

| Witness | True $Q$-Gap | Standard VAPO $\lambda(l_i)$ Gap (Bias) | Causal LOO $\lambda(\bar{l}_{-i})$ Bias ($G \in \{2,4,8\}$) |
| :--- | --: | --: | --: |
| `toy_k1` | `+0.040000` | `-0.005000` (`-0.045000`, sign flip) | **`0.000000`** |
| `realistic_k100` | `+0.100000` | `-0.018288` (`-0.118288`, sign flip) | **`0.000000`** |
| `env_random_k500` | `+0.050000` | `-0.019872` (`-0.069872`, sign flip) | **`0.000000`** |

**Live `Qwen/Qwen2.5-1.5B-Instruct` PPO GSM8K parity (`24` steps, `G=8`, `α=0.05`, `γ=1.0`, `step0=0.5556`):**

| Arm | Eval Final Pass@1 | Eval Final Len | `mean_future_len_cov_bias` | Tail Critic `R²` |
| :--- | --: | --: | --: | --: |
| `const_lambda_095` | `0.3333` | `286.6` | `0.00000` | `0.1276` |
| `vapo_total_len` (`causal_loo_length=False`) | `0.4167` | `287.4` | `-0.00186` | `0.1390` |
| **`causal_loo_lambda` (`causal_loo_length=True`)** | **`0.4444`** (`+2.78 pp` vs VAPO) | `281.3` | **`-0.00093`** (`2×` lower) | **`0.1419`** |
| `causal_prefix_lambda` | `0.3889` | `271.6` | `0.00000` | `0.1563` |

*(Note: All four Tier-1 arms ran with a short 12-step critic warm-start where `R² ≈ 0.13–0.16`, explaining why all arms sat below step-0; the relative comparison isolates the $\lambda$ estimator on matched weights and prompt order.)*

#### 2. Tier-2 Flagship (`F2` LLM Confound-Free Verification: Warm-Started Critic + Flaky-REPL Multi-Turn Tool-Use)

Receipt: [`results/tier2_flagships/f2_ustein_v2_llm_results.json`](https://github.com/abaybektursun/formalrl-audit/blob/main/experiments/cooperative_empirical/results/tier2_flagships/f2_ustein_v2_llm_results.json) (Dual-LoRA Actor-Critic `Qwen/Qwen2.5-1.5B-Instruct`, `vapo_alpha = 0.25`, `40`-step dedicated critic warm-start, `G = 8`, `μ = 4`, `32` steps, `N_eval = 128` greedy, `0` NaN skips). Built-in unit checks verified `within_prompt_cov: -0.04161 (VAPO) vs +0.00699 (LOO)` and `exact_future_len_td_bias: -0.05474 (VAPO) vs -0.00553 (LOO)` (`9.9×` cut).

**2a. `gsm8k_clean_ac` (Clean single-turn math, `warmstart train R² = 0.5150`, Step-0 `pass@1 = 0.6016`, `1× H200`):**

| Arm | Step 8 | Step 16 | Step 24 | Final Step 32 (`Δ`) | Mean Eval AUC (`8..32`) | Mean / Final KL | Mean `cov_bias` (`Mean \|cov\|`) |
| :--- | --: | --: | --: | --: | --: | --: | --: |
| `gae_095` | `0.6875` | `0.6953` | `0.6797` | `0.6484` (`+4.69 pp`) | `0.6777` | `0.0312 / 0.0733` | `0.00000` (`0.00000`) |
| `vc_ppo` | `0.6875` | `0.6406` | `0.6797` | `0.6406` (`+3.91 pp`) | `0.6621` | `0.0334 / 0.0392` | `0.00000` (`0.00000`) |
| `mc_100` | `0.6797` | `0.6719` | `0.6406` | **`0.6875`** (`+8.59 pp`) | `0.6699` | `0.0068 / 0.0083` | `0.00000` (`0.00000`) |
| `vapo_len_adaptive` (`causal_loo_length=False`) | `0.6719` | `0.6562` | `0.6719` | `0.6797` (`+7.81 pp`) | `0.6699` | `0.0212 / 0.0352` | `+0.00041` (`0.00081`) |
| **`causal_loo_lambda` (`causal_loo_length=True`)** | `0.6641` | `0.6875` | `0.6797` | **`0.6875` (`+8.59 pp`)** | **`0.6797`** | `0.0153 / 0.0269` | **`-0.00004`** (`0.00010`) |
| `ustein_v2_p2_2str` | **`0.7109`** | `0.6797` | `0.6562` | `0.6328` (`+3.12 pp`) | `0.6699` | `0.0323 / 0.0542` | `0.00000` (`0.00000`) |

On clean GSM8K, `causal_loo_lambda` achieves **#1 mean eval AUC (`0.6797`)**, ties **#1 final pass@1 (`0.6875`, `+0.78 pp` vs VAPO)** at **`-27.8%` lower mean KL**, and reduces mean signed leakage covariance **`10.3×`** (`-0.00004` vs `+0.00041`; `8.5×` lower 32-step `mean |cov|`, `29.7×` lower at step 8: `+0.00003` vs `-0.00089`).

**2b. `toolmath_flaky_repl_v2` (Flaky-REPL multi-turn tool-use, `p_env = 0.45`, Step-0 `pass@1 = 0.6328`, `tool_rate = 75.8%`, `L_fail / L_ok = 4.93`, `1× H100`):**

| Arm | Step 8 (`Tool`) | Step 16 (`Tool`) | Step 24 (`Tool`) | Final Step 32 (`Δ` / `Tool`) | Mean Eval AUC (`8..32`) | Mean / Final KL | Mean `cov_bias` (`Min..Max`) |
| :--- | --: | --: | --: | --: | --: | --: | --: |
| `vapo_total_len` (`causal_loo_length=False`) | `0.6484` (`25.0%`) | `0.7344` (`69.5%`) | `0.8281` (`56.2%`) | `0.8906` (`+25.78 pp` / `75.0%`) | `0.7754` | `0.0672 / 0.1066` | `-0.01386` (`-0.0301..+0.0005`) |
| **`causal_loo_lambda` (`causal_loo_length=True`)** | **`0.6797` (`100.0%`)** | **`0.8047` (`93.0%`)** | **`0.8906` (`100.0%`)** | **`0.8984` (`+26.56 pp` / `100.0%`)** | `0.8184` | `0.0595` / **`0.0622`** | **`+0.00503`** (`+0.0011..+0.0096`) |
| `ustein_v2_p2_2str` | `0.8281` (`75.0%`) | `0.7969` (`75.0%`) | `0.8359` (`100.0%`) | `0.8906` (`+25.78 pp` / `75.0%`) | **`0.8379`** | `0.0501 / 0.0931` | `0.00000` (`0.0000..0.0000`) |

On multi-turn flaky-REPL tool-use, `causal_loo_lambda` beats `vapo_total_len` at **every single eval checkpoint (`+3.12 / +7.03 / +6.25 / +0.78 pp`)**, reaches **#1 final pass@1 (`0.8984`)**, prevents VAPO's step-8 tool-adoption crash (`100.0%` vs `25.0%`, ending at `100.0%` vs `75.0%`), cuts final-step KL by **`-41.6%`** (`0.0622` vs `0.1066`; `-11.5%` mean KL), produces shorter completions (`148.4` vs `157.2` tok), and eliminates negative future-length leakage (`min cov = +0.00105` vs VAPO's `-0.03008`). *(An auxiliary `mc_100` arm reached step `16/32` before the 80-min SPOT cap: `0.8594` step 8, `0.8125` step 16, `75.0%` tool rate.)*

---

### Changes Included — `NVIDIA-NeMo/RL` (`patches/nemo_rl_vapo_causal_loo.patch`)

- `nemo_rl/algorithms/advantage_estimator.py`:
  - Add `causal_loo_length: bool = False` to `GAEConfig`.
  - Pass optional `prompt_ids` into `GeneralizedAdvantageEstimator._resolve_lambda_policy(mask, prompt_ids=None)` (default `None` preserves existing signature compatibility) and reuse `calculate_baseline_and_std_per_prompt(..., leave_one_out_baseline=True)` to compute $\bar{l}_{-i}$ when `causal_loo_length=True` (automatically falling back to $l_i$ for singleton groups).
- `tests/unit/algorithms/test_ppo.py`:
  - Add `test_gae_length_adaptive_lambda_causal_loo` checking exact prompt-group LOO sibling means, singleton fallback, and strict invariance of rollout $i$'s $\lambda_i$ to perturbations of rollout $i$'s own response length.
- **Verification:** `45 passed, 38 skipped (CUDA)` on `tests/unit/algorithms/test_gae.py` + direct assertions on `GeneralizedAdvantageEstimator` (`_resolve_lambda_policy` & `compute_advantage`) + `git apply --check` clean on `e69650771ad989b549c690b1dd08d71e6b6ad026`.

### Changes Included — `inclusionAI/AReaL` (`patches/areal_vapo_causal_loo.patch`)

- `areal/trainer/ppo/lambda_fn.py`:
  - Add optional `group_sizes: NotRequired[Sequence[int] | None]` to `GAELambdaContext`.
  - Add `_leave_one_out_group_mean` and opt-in `causal_loo_length: bool = False`, `group_size: int | None = None` to `vapo_length_adaptive_gae` (uses `context["group_sizes"]` from `TrajBatchMeta.traj_group_sizes` when available, or fixed `group_size`, raising a clear `ValueError` if neither is provided when `causal_loo_length=True`).
- `areal/trainer/ppo/gae.py`, `areal/trainer/ppo/advantage_algorithms.py`, `areal/trainer/ppo/advantage.py`:
  - Thread existing `group_sizes` through `TemporalInputs` → `compute_gae_lambda` → `_build_gae_lambda_context` (optional default `None`, zero breaking changes).
- `tests/test_ppo_gae.py`:
  - Add `test_vapo_gae_lambda_causal_loo_uses_sibling_mean_and_blocks_leakage` covering variable `group_sizes`, singleton fallback, own-length perturbation invariance, fixed `group_size`, and missing-group validation.
- **Verification:** Direct execution of patched `lambda_fn.py`, `gae.py`, `advantage_algorithms.py` (`vapo_length_adaptive_gae`, `compute_gae_lambda`, `token_gae`) + `py_compile` across all modified files + `git apply --check` clean on `792554ffe7a50fbcde5c66ab843eeb46737fffd2`.

### Disclosure

Prepared as part of the FormalRL-Audit project with AI-assisted drafting (Gemini); all code changes and unit tests were executed and reviewed directly against upstream `HEAD`.
