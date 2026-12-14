# FormalRL-Audit: Live 5-Stack Open-Source RL Forensic Audit Report

**Audit Date:** December 14, 2026  
**Tooling:** `rl-audit` v0.9.1 (`rl_audit.torch_probe` + `rl_audit.ast_loo_gate`) · PyTorch `2.17.0.dev20261208+cpu`  
**Machine-Readable Evidence:** [`stack_audits/findings.json`](findings.json) · [`stack_audits/pinned_commits.json`](pinned_commits.json) · [`stack_audits/schema.json`](schema.json)  
**Reproducibility Command (`< 2 s`):**
```bash
python3 stack_audits/run_stack_audit.py --use-pinned stack_audits/pinned_commits.json --clone
python3 stack_audits/run_stack_audit.py --validate-only stack_audits/findings.json
```

---

## 1. Methodology & Non-Accusatory Governance Charter

Every measurement in this report was produced against **pinned upstream checkouts** of five open-source RL codebases (`volcengine/verl`, `huggingface/trl`, `OpenRLHF/OpenRLHF`, `thinking-machines-lab/tinker-cookbook`, and `vwxyzjn/cleanrl`) using both static AST auditing (`rl_audit.ast_loo_gate`) and exact PyTorch differential-geometry / autograd probing (`rl_audit.torch_probe`: exact simplex curl $d\omega$, Frobenius 3-form $\omega \wedge d\omega$, coupled-batch cross-prompt curl, Safe-vs-Jackpot ascent projection, off-policy importance-weight Jensen deficit, and IEEE-754 cancellation witnesses).

Each target records its exact execution provenance in `live_probe.executed_upstream_code` and `live_probe.probe_mode`:
- **`upstream_import` (`14/21` targets, `executed_upstream_code=true`):** Cloned upstream module functions are imported and executed directly (all `7` `verl` targets including real `verl/utils/tensor/torch_functional.py`, all `4` `OpenRLHF` targets, both `tinker-cookbook` targets, and `cleanrl` `Actor.get_action`).
- **`formula_reimplementation` (`7/21` targets, `executed_upstream_code=false`):** Heavy Trainer/Accelerator coupling (`TRL` Trainer methods) or inline `__main__` script loops (`CleanRL` PPO/SAC training loops) prevented direct module invocation, so line-verified formula replicas of the pinned upstream expressions are probed instead (with `trl/trainer/utils.py::nanstd` and `trl/experimental/orpo/orpo_trainer.py::log1mexp` AST-extracted from the pinned TRL checkout).

To prevent false accusations and attribution conflation (FormalRL-Audit Governance Charter Rules 1–3), every finding carries **exactly one** epistemic classification enforced fail-closed by [`stack_audits/schema.json`](schema.json):

- **EXACT — `CERTIFIED_EXACT`** (`5` targets): Upstream default or named mode satisfies Level-0 gradient exactness ($d\omega \equiv 0$, $\omega \wedge d\omega \equiv 0$) or exact time-limit bootstrap hygiene.
- **SCOPE_BOUNDARY — `SCOPE_BOUNDARY_IDENTIFIED`** (`11` targets): Upstream **faithfully implements the published algorithm**, which is valid inside its stated `valid_scope` (explicitly documented), and crosses a machine-checked mathematical boundary only when extrapolated outside that scope (e.g., binary → graded rewards, `B=1` → heterogeneous multi-prompt batches, on-policy → multi-epoch off-policy, interior → deterministic preferences). **These are faithful paper defaults, not code defects.**
- **PRECISION — `IMPLEMENTATION_DRIFT`** (`5` targets): Code introduces an avoidable floating-point precision defect or diverges from standard MDP/algorithm semantics (e.g., total-minus-self LOO cancellation, BF16 advantage rounding curl, `1 - tanh(x)^2` Jacobian saturation, or omitted TimeLimit truncation bootstrapping). **Schema validation fail-closes unless a live numerical divergence witness is reproduced (`measured_error > 0`) on the exact pinned upstream code.**

### Pinned Upstream Commit Provenance

| Stack | Repository | Pinned `HEAD` Commit SHA | Upstream Commit Date | Targets Audited | Probe Execution Mode |
| :--- | :--- | :--- | :--- | :---: | :--- |
| **veRL** | `volcengine/verl` | [`9326c6ee8c98`](https://github.com/volcengine/verl/commit/9326c6ee8c988e35461a8ca9550ffa678492938f) | `2026-12-10T22:05:26+08:00` | 7 | `7/7 upstream_import` |
| **TRL** | `huggingface/trl` | [`886404991432`](https://github.com/huggingface/trl/commit/8864049914322fa101ce64acaabf111243e96f81) | `2026-12-10T06:57:35+01:00` | 5 | `5/5 formula_reimplementation` |
| **OpenRLHF** | `OpenRLHF/OpenRLHF` | [`83b31eca3a5c`](https://github.com/OpenRLHF/OpenRLHF/commit/83b31eca3a5cf17afb46263cb33d518f519cffb9) | `2026-11-27T09:38:45+08:00` | 4 | `4/4 upstream_import` |
| **Tinker Cookbook** | `thinking-machines-lab/tinker-cookbook` | [`17b46ad98795`](https://github.com/thinking-machines-lab/tinker-cookbook/commit/17b46ad987955559cee37195b0ee09f90897e4a0) | `2026-12-10T23:53:07+00:00` | 2 | `2/2 upstream_import` |
| **CleanRL** | `vwxyzjn/cleanrl` | [`fe8d8a03c41a`](https://github.com/vwxyzjn/cleanrl/commit/fe8d8a03c41a7ef5b523e2e354bd01c363e786bb) | `2026-04-20T11:57:15+01:00` | 3 | `1/3 upstream_import`, `2/3 formula_reimplementation` |

---

## 2. Executive Cross-Stack Scorecard

| Repository | Graded GRPO Std-Norm | Exact Dr. GRPO / Mean-Center | RLOO Precision (FP32 / BF16) | Batch Whitening Coupling | Token-Mean / Dynamic Sampling | GSPO Geom-Mean IS | TIS/MIS & DPO/KTO/ORPO | Timeout / Tanh Hygiene |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`volcengine/verl`** | `SCOPE_BOUNDARY` | `EXACT` | `PRECISION` (PR #2) | `SCOPE_BOUNDARY` | `SCOPE_BOUNDARY` (`token-mean`) | `SCOPE_BOUNDARY` | `SCOPE_BOUNDARY` (CISPO / TIS) | `N/A` |
| **`huggingface/trl`** | `SCOPE_BOUNDARY` | `EXACT` | `PRECISION` (PR #1) | `SCOPE_BOUNDARY` (`batch`) | `SCOPE_BOUNDARY` (`dapo`) | `SCOPE_BOUNDARY` (`sequence`) | `SCOPE_BOUNDARY` (DPO/SimPO; KTO/ORPO verified) | `N/A` |
| **`OpenRLHF/OpenRLHF`** | `SCOPE_BOUNDARY` | `EXACT` (auto-FP32) | `PRECISION` (PR #3) | `SCOPE_BOUNDARY` (`reinforce`) | `SCOPE_BOUNDARY` (`token_level`) | `SCOPE_BOUNDARY` (opt-in cap PR #3) | `SCOPE_BOUNDARY` (TIS/DPO) | `N/A` |
| **`tinker-cookbook`** | `EXACT` (default) | `EXACT` (default) | `N/A` (mean-centered) | `EXACT` (zero coupling) | `SCOPE_BOUNDARY` (`remove_const`) | `N/A` | `N/A` | `N/A` |
| **`vwxyzjn/cleanrl`** | `N/A` | `N/A` | `N/A` | `SCOPE_BOUNDARY` (`--norm-adv`) | `N/A` | `N/A` | `N/A` | `EXACT` (SAC `real_next_obs`) / `PRECISION` (PPO trunc & SAC `tanh`) |

---

## 3. Verified Exact Patterns Across Audited Stacks (Positive Certifications)

Before detailing scope boundaries or implementation drift, each audited stack already implements verified, exact engineering patterns:

1. **`thinking-machines-lab/tinker-cookbook` (`STACK-TINKER-001` — Default Certification):** [`compute_advantages`](https://github.com/thinking-machines-lab/tinker-cookbook/blob/17b46ad987955559cee37195b0ee09f90897e4a0/tinker_cookbook/rl/data_processing.py#L24-L43) computes `rewards_G - rewards_G.mean()` in FP32 with **no standard-deviation division out of the box**, achieving machine-zero curl ($d\omega = 0.0$, $\omega \wedge d\omega = 0.0$, `batch_coupled_curl = 0.0`, `jackpot_ratio = +0.7500`) across all binary and graded rewards.
2. **`volcengine/verl` (`STACK-VERL-002`):** Exposes `norm_adv_by_std_in_grpo=False` alongside fixed-divisor `loss_agg_mode="seq-mean-token-sum-norm"`, certified Level-0 exact ($d\omega = 0.0$, $\omega \wedge d\omega = 0.0$, `jackpot_ratio = +0.7500`). Also properly detaches rollout IS weights in [`rollout_corr_helper.py:L638`](https://github.com/volcengine/verl/blob/9326c6ee8c988e35461a8ca9550ffa678492938f/verl/trainer/ppo/rollout_corr_helper.py#L531-L670).
3. **`huggingface/trl` (`STACK-TRL-002` & `STACK-TRL-005`):** Ships first-class `scale_rewards="none"` + `loss_type="dr_grpo"` (certified Level-0 exact, `jackpot_ratio = +0.7500`), explicitly excludes unscorable `NaN` completions, properly detaches `kl` (`z_ref`) in [`kto_trainer.py:L1563`](https://github.com/huggingface/trl/blob/8864049914322fa101ce64acaabf111243e96f81/trl/trainer/kto_trainer.py#L1563-L1594), and uses FP32 branched `log1mexp` in [`orpo_trainer.py:L87-L91`](https://github.com/huggingface/trl/blob/8864049914322fa101ce64acaabf111243e96f81/trl/experimental/orpo/orpo_trainer.py#L87-L91).
4. **`OpenRLHF/OpenRLHF` (`STACK-OPENRLHF-003`):** Automatically promotes reward tensors to at least `float32` via `torch.promote_types(..., torch.float32)` ([`experience_maker.py:L254`](https://github.com/OpenRLHF/OpenRLHF/blob/83b31eca3a5cf17afb46263cb33d518f519cffb9/openrlhf/trainer/ppo_utils/experience_maker.py#L252-L255)), making `--advantage_estimator dr_grpo` (and `reinforce_baseline` with `--no_advantage_std_norm`) Level-0 exact even on `bfloat16` inputs. It also zeroes identical-reward groups in `group_norm` to prevent `1e-8 / 1e-9` residue amplification.
5. **`vwxyzjn/cleanrl` (`STACK-CLEANRL-003`):** CleanRL SAC explicitly separates `terminations` from `truncations` via `real_next_obs[idx] = infos["final_observation"][idx]` ([`sac_continuous_action.py:L245-L262`](https://github.com/vwxyzjn/cleanrl/blob/fe8d8a03c41a7ef5b523e2e354bd01c363e786bb/cleanrl/sac_continuous_action.py#L245-L262)), achieving `0.0000` truncation bootstrap error in the Bellman target.

---

## 4. Per-Repository Audit Results

### 4.1 `volcengine/verl` (`9326c6ee8c988e35461a8ca9550ffa678492938f`)

| ID | Target & Pinned Location | Classification | Live Probe Measurements | Recommended Action |
| :--- | :--- | :--- | :--- | :--- |
| **`STACK-VERL-001`** | [`core_algos.py:L268-L331`](https://github.com/volcengine/verl/blob/9326c6ee8c988e35461a8ca9550ffa678492938f/verl/trainer/ppo/core_algos.py#L268-L331) `compute_grpo_outcome_advantage` (`std=True`) | `SCOPE_BOUNDARY_IDENTIFIED` | Length-free `B=1` `binary_exact=True`; graded `dω=3.06438`, `ω∧dω=1.74553`, `jackpot=-119.42` (`LEVEL_2`) | Set `algorithm.norm_adv_by_std_in_grpo=False` on graded rewards. |
| **`STACK-VERL-002`** | [`core_algos.py:L268-L331`](https://github.com/volcengine/verl/blob/9326c6ee8c988e35461a8ca9550ffa678492938f/verl/trainer/ppo/core_algos.py#L268-L331) Dr. GRPO + `seq-mean-token-sum-norm` | `CERTIFIED_EXACT` | `dω=0.0`, `ω∧dω=0.0`, `batch_curl=0.0`, `jackpot=+0.7500` (`LEVEL_0_EXACT`) | Recommended exact configuration for graded RLVR. |
| **`STACK-VERL-003`** | [`core_algos.py:L588-L636`](https://github.com/volcengine/verl/blob/9326c6ee8c988e35461a8ca9550ffa678492938f/verl/trainer/ppo/core_algos.py#L588-L636) `compute_rloo_outcome_advantage` | `IMPLEMENTATION_DRIFT` | FP32 `r=[1e7,1e7+3,1e7+6,1e7+9]` → `[-7,-3,+1,+5]` (`loo_cancellation_err=1.0`, `sum=-4.0` vs exact `[-6,-2,+2,+6]`); **BF16** `dω=0.01648`, `ω∧dω=0.02498` (`LEVEL_2`, `bf16_precision_loss=True`) | Promote advantage accumulation to FP32/FP64 when rewards are BF16 or large-offset. |
| **`STACK-VERL-004`** | [`core_algos.py:L536-L584`](https://github.com/volcengine/verl/blob/9326c6ee8c988e35461a8ca9550ffa678492938f/verl/trainer/ppo/core_algos.py#L536-L584) `compute_reinforce_plus_plus_baseline_outcome_advantage` | `SCOPE_BOUNDARY_IDENTIFIED` | `binary_exact=False` (`B=3` binary `batch_coupled_curl=1.06923`), graded `dω=3.06439`, `jackpot=-119.42` (`verl_F.masked_whiten`) | Avoid global batch whitening on heterogeneous multi-prompt batches. |
| **`STACK-VERL-005`** | [`core_algos.py:L1140-L1212`](https://github.com/volcengine/verl/blob/9326c6ee8c988e35461a8ca9550ffa678492938f/verl/trainer/ppo/core_algos.py#L1140-L1212) `agg_loss("token-mean")` | `SCOPE_BOUNDARY_IDENTIFIED` | `binary_exact=False` (`M2_3`), `dω=0.46667`, `ω∧dω=0.08175`, `mp_frob=0.12166` | Switch to `loss_agg_mode="seq-mean-token-sum-norm"` with constant `loss_scale_factor`. |
| **`STACK-VERL-006`** | [`core_algos.py:L1573-L1646`](https://github.com/volcengine/verl/blob/9326c6ee8c988e35461a8ca9550ffa678492938f/verl/trainer/ppo/core_algos.py#L1573-L1646) `compute_policy_loss_gspo` | `SCOPE_BOUNDARY_IDENTIFIED` | Variable-length on-policy `LEVEL_2_FROBENIUS_NON_INTEGRABLE` (`binary_exact=False`, `dω=2.22500`, `ω∧dω=-0.98750` via `1/\|y_i\|`); off-policy `E[w]=0.98881`, `jensen_deficit=0.01119`, `grad_bias=0.01588` | Use constant-divisor sequence aggregation (`seq-mean-token-sum-norm`) under variable lengths; keep GSPO near-on-policy or cap cumulative sequence log-ratio on long CoT. |
| **`STACK-VERL-007`** | [`core_algos.py:L2075-L2132`](https://github.com/volcengine/verl/blob/9326c6ee8c988e35461a8ca9550ffa678492938f/verl/trainer/ppo/core_algos.py#L2075-L2132) CISPO & [`rollout_corr_helper.py:L531-L670`](https://github.com/volcengine/verl/blob/9326c6ee8c988e35461a8ca9550ffa678492938f/verl/trainer/ppo/rollout_corr_helper.py#L531-L670) | `SCOPE_BOUNDARY_IDENTIFIED` | On-policy `LEVEL_0_EXACT`; CISPO `jensen_deficit=0.00148`; TIS `c=2.0` mass deficit `0.62042` (`Q2` frontier) | Monitor ESS & $\chi^2$ mismatch metrics; tighten rollout/train sync cadence. |

*(Note: All 7 `verl` probes import and execute upstream `verl/trainer/ppo/core_algos.py`, `verl/trainer/ppo/rollout_corr_helper.py`, `verl/trainer/utils/groupwise.py`, and `verl/utils/tensor/torch_functional.py` directly (`probe_mode="upstream_import"`). `verl`'s `recipe/` directory, including `dapo_ray_trainer.py`, is hosted as an external git submodule `verl-project/verl-recipe @ e7f88957`.)*

---

### 4.2 `huggingface/trl` (`8864049914322fa101ce64acaabf111243e96f81`)

*(Note: All 5 `TRL` probes run in `probe_mode="formula_reimplementation"` (`executed_upstream_code=false`) because HF `Trainer`/Accelerator coupling prevented direct method invocation; formulas were verified line-by-line against the pinned checkout, with `trl/trainer/utils.py::nanstd` and `trl/experimental/orpo/orpo_trainer.py::log1mexp` AST-extracted from upstream.)*

| ID | Target & Pinned Location | Classification | Probe Measurements | Recommended Action |
| :--- | :--- | :--- | :--- | :--- |
| **`STACK-TRL-001`** | [`grpo_trainer.py:L2977-L3004`](https://github.com/huggingface/trl/blob/8864049914322fa101ce64acaabf111243e96f81/trl/trainer/grpo_trainer.py#L2977-L3004) `GRPOTrainer` (`group`/`batch`/`sequence`) | `SCOPE_BOUNDARY_IDENTIFIED` | `group`: length-free `B=1` `binary_exact=True`, graded `dω=3.06412`, `ω∧dω=1.74510`, `jackpot=-119.38`; `batch`: `binary_exact=False` (`B>=3`), `batch_coupled_curl=1.31785`; `IS="sequence"`: variable-length on-policy `LEVEL_2` (`binary_exact=False`, `dω=2.22500`, `ω∧dω=-0.98750`) + `jensen_deficit=0.01119` | Use `GRPOConfig(scale_rewards="none", loss_type="dr_grpo")` on graded rewards. |
| **`STACK-TRL-002`** | [`grpo_trainer.py:L3398-L3402`](https://github.com/huggingface/trl/blob/8864049914322fa101ce64acaabf111243e96f81/trl/trainer/grpo_trainer.py#L3398-L3402) `scale_rewards="none"` + `loss_type="dr_grpo"` | `CERTIFIED_EXACT` | `dω=0.0`, `ω∧dω=0.0`, `batch_curl=0.0`, `jackpot=+0.7500` (`LEVEL_0_EXACT`) | Recommended exact configuration for graded RLVR. |
| **`STACK-TRL-003`** | [`rloo_trainer.py:L1829-L1843`](https://github.com/huggingface/trl/blob/8864049914322fa101ce64acaabf111243e96f81/trl/trainer/rloo_trainer.py#L1829-L1843) `RLOOTrainer._generate_and_score_completions` | `IMPLEMENTATION_DRIFT` | FP32 `r=[1e7,1e7+3,1e7+6,1e7+9]` → `[-7,-2,+1,+5]` (`sum=-3.0`); outlier `r=[1e8,1,2,3]` collapses `baseline[0]` `2.0 → 0.0` (`loo_cancellation_err=2.0`). Upstream casts rewards to `torch.float32` at L1343/L1368 (`reward_weights` at L571/L573), so **BF16** curl (`dω=0.01494`, `ω∧dω=0.01758`) only occurs if rewards/advantages are explicitly downcast to BF16. | Keep FP32/FP64 accumulation and replace total-minus-self subtraction with NaN-aware exclusive prefix/suffix LOO under outlier reward scales. |
| **`STACK-TRL-004`** | [`dpo_trainer.py:L1518-L1535`](https://github.com/huggingface/trl/blob/8864049914322fa101ce64acaabf111243e96f81/trl/trainer/dpo_trainer.py#L1518-L1535) DPO/IPO & [`cpo_trainer.py:L676-L747`](https://github.com/huggingface/trl/blob/8864049914322fa101ce64acaabf111243e96f81/trl/experimental/cpo/cpo_trainer.py#L676-L747) SimPO | `SCOPE_BOUNDARY_IDENTIFIED` | DPO deterministic `grad_large=-0.02689` (`M4_3..M4_5`); IPO overshoot `-9.0 → +10.0` (`M4_7`); SimPO `Z(x)` shift error `0.56693` | Enable `label_smoothing > 0` or `loss_type="ipo"` on deterministic pairs; keep reference anchor when lengths differ. |
| **`STACK-TRL-005`** | [`kto_trainer.py:L1563-L1594`](https://github.com/huggingface/trl/blob/8864049914322fa101ce64acaabf111243e96f81/trl/trainer/kto_trainer.py#L1563-L1594) KTO & [`orpo_trainer.py:L668-L700`](https://github.com/huggingface/trl/blob/8864049914322fa101ce64acaabf111243e96f81/trl/experimental/orpo/orpo_trainer.py#L668-L700) ORPO | `SCOPE_BOUNDARY_IDENTIFIED` | **Verified precision hygiene:** KTO `.detach()` verified at L1563; ORPO uses FP32 `log1mexp`. Inherent ORPO boundary `∂(log_odds)/∂(logP) = 10000.5` at `logP=-1e-4`. | Match KTO desirable/undesirable class weights; regularize ORPO near `P → 1`. |

---

### 4.3 `OpenRLHF/OpenRLHF` (`83b31eca3a5cf17afb46263cb33d518f519cffb9`)

| ID | Target & Pinned Location | Classification | Live Probe & AST Gate Measurements | Recommended Action |
| :--- | :--- | :--- | :--- | :--- |
| **`STACK-OPENRLHF-001`** | [`experience_maker.py:L278-L280`](https://github.com/OpenRLHF/OpenRLHF/blob/83b31eca3a5cf17afb46263cb33d518f519cffb9/openrlhf/trainer/ppo_utils/experience_maker.py#L278-L280) `rloo` branch | `IMPLEMENTATION_DRIFT` | **AST Gate:** `RL-AST-002:L279 (WARN)`. FP32 `r=[1e7,1e7+3,1e7+6,1e7+9]` → `[-7,-2,+1,+5]` (`sum=-3.0`); outlier `r=[1e8,1,2,3]` collapses `baseline[0]` `2.0 → 0.0` (`loo_cancellation_err=2.0`) | Replace total-minus-self baseline with exclusive/compensated accumulation. |
| **`STACK-OPENRLHF-002`** | [`experience_maker.py:L283-L290`](https://github.com/OpenRLHF/OpenRLHF/blob/83b31eca3a5cf17afb46263cb33d518f519cffb9/openrlhf/trainer/ppo_utils/experience_maker.py#L283-L290) `group_norm` & `reinforce` | `SCOPE_BOUNDARY_IDENTIFIED` | **AST Gate:** `RL-AST-001:L286 (ERROR)`. `group_norm`: length-free `B=1` `binary_exact=True`, graded `dω=3.06439`, `ω∧dω=1.74553`, `jackpot=-119.42`; `reinforce`: `batch_coupled_curl=3.39785` | Use `--advantage_estimator dr_grpo` (or `reinforce_baseline` + `--no_advantage_std_norm`) on graded rewards. |
| **`STACK-OPENRLHF-003`** | [`experience_maker.py:L281-L282`](https://github.com/OpenRLHF/OpenRLHF/blob/83b31eca3a5cf17afb46263cb33d518f519cffb9/openrlhf/trainer/ppo_utils/experience_maker.py#L281-L282) `dr_grpo` (with L254 FP32 upcast) | `CERTIFIED_EXACT` | Even on `bfloat16` input: promotes to `torch.float32`, `dω=0.0`, `ω∧dω=0.0`, `batch_curl=0.0`, `bf16_precision_loss=False`, `jackpot=+0.7324` (`LEVEL_0_EXACT`) | Recommended exact configuration for graded RLVR. |
| **`STACK-OPENRLHF-004`** | [`loss.py:L174-L259`](https://github.com/OpenRLHF/OpenRLHF/blob/83b31eca3a5cf17afb46263cb33d518f519cffb9/openrlhf/models/loss.py#L174-L259) `PolicyLoss(gspo)` & `DPOLoss` | `SCOPE_BOUNDARY_IDENTIFIED` | GSPO variable-length on-policy `LEVEL_2_FROBENIUS_NON_INTEGRABLE` (`binary_exact=False`, `dω=2.22500`, `ω∧dω=-0.98750` via `1/\|y_i\|`); off-policy `E[w]=0.98881`, `jensen_deficit=0.01119`, `grad_bias=0.01588`; `DPOLoss` deterministic `grad_large=-0.02689` | Use constant-divisor sequence aggregation under variable lengths; keep GSPO near-on-policy or cap cumulative sequence log-ratio on long CoT. |

---

### 4.4 `thinking-machines-lab/tinker-cookbook` (`17b46ad987955559cee37195b0ee09f90897e4a0`)

| ID | Target & Pinned Location | Classification | Live Probe Measurements | Recommended Action |
| :--- | :--- | :--- | :--- | :--- |
| **`STACK-TINKER-001`** | [`data_processing.py:L24-L43`](https://github.com/thinking-machines-lab/tinker-cookbook/blob/17b46ad987955559cee37195b0ee09f90897e4a0/tinker_cookbook/rl/data_processing.py#L24-L43) `compute_advantages` | `CERTIFIED_EXACT` | `dω=0.0`, `ω∧dω=0.0`, `batch_curl=0.0`, `jackpot=+0.7500` (`LEVEL_0_EXACT` by default) | No change required; certified exact by default. |
| **`STACK-TINKER-002`** | [`data_processing.py:L305-L332`](https://github.com/thinking-machines-lab/tinker-cookbook/blob/17b46ad987955559cee37195b0ee09f90897e4a0/tinker_cookbook/rl/data_processing.py#L305-L332) `remove_constant_reward_groups` | `SCOPE_BOUNDARY_IDENTIFIED` | Exact at `B=1` (`M2_1`); at `G=4`, `P_accept(0.5)/P_accept(0.9) = 0.875/0.3438 = 2.545×` prompt reweighting without Horvitz-Thompson weight (`M2_2`) | Keep `remove_constant_reward_groups=False` for exact uniform multi-prompt weighting or weight survivors by `1/P_accept(x)`. |

---

### 4.5 `vwxyzjn/cleanrl` (`fe8d8a03c41a7ef5b523e2e354bd01c363e786bb`)

*(Note: `STACK-CLEANRL-002` imports and executes upstream `Actor.get_action` directly (`probe_mode="upstream_import"`), while `STACK-CLEANRL-001` and `STACK-CLEANRL-003` verify the inline `__main__` training-loop source lines and probe their exact GAE / Bellman equations (`probe_mode="formula_reimplementation"`, `executed_upstream_code=false`).)*

| ID | Target & Pinned Location | Classification | Probe Measurements | Recommended Action |
| :--- | :--- | :--- | :--- | :--- |
| **`STACK-CLEANRL-001`** | [`ppo.py:L205-L231`](https://github.com/vwxyzjn/cleanrl/blob/fe8d8a03c41a7ef5b523e2e354bd01c363e786bb/cleanrl/ppo.py#L205-L231) & `ppo_continuous_action.py:L220-L246` | `IMPLEMENTATION_DRIFT` | `next_done = np.logical_or(terminations, truncations)` zeroes `nextnonterminal` without bootstrapping `V(final_observation)`: `truncation_bootstrap_err = 9.90` at `γ=0.99, V(s_T)=10.0` (Pardo et al., 2018) | Add `gamma * V(infos["final_observation"][idx])` to `rewards[step][idx]` on `truncations & ~terminations`. |
| **`STACK-CLEANRL-002`** | [`sac_continuous_action.py:L139-L151`](https://github.com/vwxyzjn/cleanrl/blob/fe8d8a03c41a7ef5b523e2e354bd01c363e786bb/cleanrl/sac_continuous_action.py#L139-L151) `Actor.get_action` (`L148`) | `IMPLEMENTATION_DRIFT` | Live `Actor.get_action` at `x_t = 10.0104`: `tanh_jacobian_err = 4.818962` nats (`14.798194` nats at `x = 15.0`) due to `1 - tanh(x)^2` FP32 cancellation | Replace `log(scale*(1-y^2)+1e-6)` with `log(scale) + 2*(log(2) - x - softplus(-2x))`. |
| **`STACK-CLEANRL-003`** | [`sac_continuous_action.py:L245-L262`](https://github.com/vwxyzjn/cleanrl/blob/fe8d8a03c41a7ef5b523e2e354bd01c363e786bb/cleanrl/sac_continuous_action.py#L245-L262) `real_next_obs` replay buffer | `CERTIFIED_EXACT` | Explicitly substitutes `infos["final_observation"]` on truncations and passes only `terminations` to `rb.add`: `truncation_bootstrap_err = 0.0` | Reference Gymnasium truncation pattern. |

---

## 5. Static Analyzer Coverage Limits (`rl_audit.ast_loo_gate`)

Running `rl_audit.ast_loo_gate.audit_file` unmodified across the real upstream files caught both `RL-AST-002` (`L279`, `rloo` total-minus-self) and `RL-AST-001` (`L286`, `group_norm` std-division) in `OpenRLHF/OpenRLHF`, while returning `0` static hits on `verl` (dict-subscript `id2std[index[i]]` and `scores * G / (G-1) - mean * G / (G-1)`), `TRL` (`torch.nansum`, `std_rewards`), and `CleanRL` (top-level `__main__` script body). Pairing static AST scanning with live `rl_audit.torch_probe` behavioral probing closed 100% of those blind spots without false positives.

