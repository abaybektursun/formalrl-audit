# PR 05 — `uclaml/SPPO`: True Pairwise Win-Rates (Issue #15) + Opt-In `Unif-2 Full-K LOO` (`-30%` PairRM Calls)

- **Target repository:** `https://github.com/uclaml/SPPO`
- **Base commit (`HEAD`):** `5e61c4e90822fe526d8bbe1a50a6e85a85c30911`
- **Patch file:** [`patches/sppo_issue15_unif2_loo.patch`](patches/sppo_issue15_unif2_loo.patch)
- **Proposed PR Title:** `Fix #15: add direct pairwise PairRM scoring, LOO win rates, and opt-in unif2_loo (-30% PairRM calls)`

---

## PR Description (Ready to Paste)

### Summary

This backwards-compatible PR addresses [Issue #15 ("Scores and probability calculations")](https://github.com/uclaml/SPPO/issues/15) by adding opt-in direct pairwise PairRM scoring and leave-one-out (LOO) win-rate estimation to `scripts/rank.py` and `scripts/compute_prob.py`, along with an opt-in unbiased 2-response mode (`unif2_loo`) that cuts PairRM inference calls by **30%** at $K = 5$ in a single parallel batch while preserving exact Nash equilibrium stationarity.

All existing defaults (`--scoring_mode scalar`, `--prob_mode auto`, `--selection_mode maxmin`) remain unchanged, and `SPPOTrainer.sppo_loss` requires **zero modifications** because it is already symmetric in `(chosen, chosen_probs_win)` and `(rejected, chosen_probs_lose)`.

### Motivation

1. **Verified baseline guarantees:** SPPO's Theorem 4.1 holds as stated for Eq. (4.4), finite-$K$ self-comparison in All-$K$ SPPO merely rescales $\eta$ by exact $(K-1)/K$ ($4/5$ for $K = 5$) without shifting fixed points, and Eq. (4.6)'s practical $\eta/2$-baseline satisfies certified $O(1/\sqrt{T})$ regret (`0.0170 ≤ 0.0274` at $T = 2{,}000$).
2. **Three implementation gaps in `scripts/rank.py` & `scripts/compute_prob.py` (Issue #15):**
   - **Bradley-Terry scalar projection:** `scripts/rank.py` currently calls `blender.rank(..., return_scores=True)` to produce $K$ scalar scores, and `scripts/compute_prob.py` reconstructs `prb[i][j] = 1 / (1 + exp(score[j] - score[i]))`. That enforces transitivity, erasing cyclic/in-transitive preferences even though SPPO's theoretical advantage is converging to the von Neumann winner under general preferences.
   - **Self-play `0.5` diagonal inclusion:** `metrics_prob[i][k] / K` averages over all $K$ entries including the diagonal `prb[k][k] = 0.5`, shrinking centered win-rate targets $(\hat{p} - 0.5)$ by $(K - 1)/K$. Excluding the diagonal gives the exact LOO estimator $\hat{p}_{\text{LOO}}(y_i) = \frac{1}{K - 1} \sum_{j \ne i} P(y_i \succ y_j)$.
   - **Order-statistic selection bias from `argmax`/`argmin` (`maxmin`):** Conditioning pair selection on the same $K$ responses used to estimate win rates introduces selection bias on non-transitive preferences (leaving a `0.1261` exact / `0.1933` neural cyclic duality gap even with a true pairwise matrix).
3. **Opt-in fix — `Unif-2 Full-K LOO` (`--scoring_mode unif2_loo` + `--selection_mode unif2_loo`):**
   - Because the two training responses $(y_{i_0}, y_{i_1})$ are chosen independently of PairRM scores (e.g., indices `(0, 1)` for i.i.d. generations) **before** PairRM inference, the $\binom{K-2}{2}$ comparisons strictly among unselected opponents are never needed.
   - At $K = 5$, only $2K - 3 = 7$ unordered pairs (instead of $\binom{5}{2} = 10$) are scored in **one single parallel `blender.compare(..., return_logits=True)` batch** (**`-30%` PairRM inference calls**), while yielding the **exact** full-$K$ LOO win rates for both selected responses and bit-for-bit All-$K$ LOO population loss at the exact same `2` responses/prompt (`0.4×` All-$K$) policy training cost.
   - **Query-complexity optimality (machine-checked in Lean 4):** [`ComparatorChallenges.PairwiseLOOLowerBound`](https://github.com/abaybektursun/formalrl-audit/blob/main/lean/ComparatorChallenges/PairwiseLOOLowerBound/Challenge.lean) proves that for any fixed pair $i \neq j$ on valid skew-symmetric tournaments, $2K - 3$ exact entry queries are both necessary and sufficient for any deterministic (non-adaptive or adaptive decision-tree) algorithm computing the exact LOO differential $\bar{P}_i - \bar{P}_j$ (on every valid input, not only worst-case), sharply separated from randomized estimators where 2 random comparisons already suffice for unbiasedness. Thus `unif2_loo`'s $2K - 3$ budget is tight for exact deterministic full-$K$ LOO differentials.
   - An optional `--selection_mode split32_maxmin` cross-fit mode (disjoint selection pool $S = \{0,1,2\}$ and opponent evaluation pool $E = \{3,4\}$) is also included for users who want contrast-filtered pairs with exact unbiasedness. Note that in this PR's `scripts/rank.py`, `--selection_mode split32_maxmin` consumes the full `10`-call pairwise matrix (`--scoring_mode pairwise`; offline Stage-0 accounting of `7` calls requires a dedicated 2-stage scorer not included in this PR).
   - **Position-bias balance & fail-closed sparse matrices:** Both `--scoring_mode pairwise` (balanced cyclic round-robin) and `--scoring_mode unif2_loo` (alternating star orientation) enforce `max_vertex_pos_imbalance <= 1` (`0` for odd $K$, `1` for even $K$), eliminating first-order slot-A position bias from PairRM. Under `unif2_loo`, unevaluated off-diagonal entries are filled with `np.nan` (never dummy `0.5`); `compute_prob.py` auto-detects the evaluated pair on sparse matrices (`detect_unif2_loo_pair`), aligns `--prob_mode auto` with `pairwise` (enabling `exclude_self` on 2D arrays), honors `--seed` for randomized pair sampling on full pairwise matrices, and fails closed with `ValueError` on corrupted NaNs or incompatible `--selection_mode {maxmin,split32_maxmin}` on sparse inputs.

### Empirical Receipt (Tier-1 `E2.1`: Exact Rational KKT + 5-Seed Neural Softmax Benchmarks)

Receipt: [`results/e2_pref_replay/e2_1_sppo_stage0_results.json`](https://github.com/abaybektursun/formalrl-audit/blob/main/experiments/cooperative_empirical/results/e2_pref_replay/e2_1_sppo_stage0_results.json) (`all_assertions_passed = true`)

| Mode (`K = 5`) | Policy Cost (`Resp/Prompt`) | PairRM Calls (`K=5`) | Exact 3-Cycle NE Gap (`L1`) | NE `tr(Cov)` (`Var Cut vs Official`) | Neural Cyclic Gap (`Win`) | Neural Multi-Crit Win (`Final / Avg`) |
| :--- | :-: | :-: | --: | --: | --: | --: |
| Official BT + `maxmin` (`arm_a`) | `0.4×` (`2`) | `10` | `0.2632` (`0.3001`) | `0.00360` (`1.00×`) | `0.3680` (`0.4417`) | `0.6619` / `0.6764` |
| True Pairwise + `maxmin` (`arm_b`) | `0.4×` (`2`) | `10` | `0.1261` (`0.1473`) | `0.00098` (`3.68×`) | `0.1933` (`0.4694`) | `0.6528` / `0.6608` |
| True Pairwise + All-$K$ (`arm_c`, ref) | `1.0×` (`5`) | `10` | `0.0000` (`0.0000`) | `0.00049` (`7.42×`) | `0.0147` (`0.5009`) | `0.7176` / `0.6838` |
| **`Unif-2 Full-K LOO` (`arm_d1`, 1-batch lazy)** | `0.4×` (`2`) | `7` (`-30%`) | `0.0000` (`0.0000`) | `0.00127` (`2.83×`) | `0.0033` (`0.5053`) | `0.6979` / `0.6877` |
| **`Split-3/2 MaxMin` (`arm_d2`)** | `0.4×` (`2`) | `10` in PR (`7` if 2-stage) | `0.0000` (`0.0000`) | `0.00215` (`1.68×`) | `0.0209` (`0.5104`) | `0.6993` / `0.6879` |

*(On purely transitive 5-action preferences, `arm_d1`/`arm_d2` reach `0.7910`/`0.7894` win rate vs `0.7991` for official `arm_a` at lower KL drift `1.21–1.23` vs `1.39`, while reducing cyclic duality gap by `18×–112×`.)*

### `v0.9.0` Live `PairRM-hf` Scaling Reference (`G5-S0` & `G5a-S1 v2`)

Receipts: [`g5_s0_pairwise_and_retrace.json`](https://github.com/abaybektursun/formalrl-audit/blob/main/experiments/v090_empirical/results/wave_a/g5_s0_pairwise_and_retrace.json) (`CPU`) and [`g5a_s1_pairrm_sppo_s42.json`](https://github.com/abaybektursun/formalrl-audit/blob/main/experiments/v090_empirical/results/wave_b/g5a_s1_pairrm_sppo_s42.json) (full-weight BF16 `Qwen/Qwen2.5-1.5B-Instruct` + `llm-blender/PairRM-hf` `436M`, `1x H200`, UltraFeedback, balanced round-robin orientation `max_vertex_pos_imbalance <= 1`, `clip_frac = 0.0`, `0` NaNs).

*(Scope boundary: `e5_cyclic_2query` below is a separate `v0.9.0` all-$K$ randomized 2-regular tournament benchmark included for reference only; it is **NOT** implemented in this PR. This PR implements `pairwise` and `unif2_loo` for `uclaml/SPPO`'s existing 2-response trainer.)*

- **Live `PairRM-hf` GPU timing & `19.27M`-param frozen diagnostic (`G5a-S1 v2`):**

| `K` | Estimator | PairRM Calls / Prompt | Real PairRM GPU Speedup | `19.27M`-Param `grad_cos` (`100` / `1k` perms) | `grad_total_var_ratio` vs All-`K` `full_k2` | Call-Adjusted Efficiency vs All-`K` `full_k2` | PairRM Share of Step Time |
| :-: | :--- | --: | --: | --: | --: | --: | --: |
| `8` | `full_k2` *(all `K` updated, ref)* | `28` | `1.00x` | `1.0000` | `1.000x` | `1.00x` | `5.67%` |
| `8` | `unif2_fullk_loo` *(`2` updated, in this PR)* | `13` (`2.15x`) | `2.05x` | `0.9803` / `0.9986` | `6.035x` | `0.36x` | `3.07%` |
| `8` | `e5_cyclic_2query` *(all `K`, separate `v0.9.0` benchmark — NOT in PR)* | `8` (`3.50x`) | `3.04x` | `0.9976` / `0.9998` | `1.512x` | `2.32x` (`2.01x` GPU-time) | `1.99%` |
| `16` | `full_k2` *(all `K` updated, ref)* | `120` | `1.00x` | `1.0000` | `1.000x` | `1.00x` | `14.09%` |
| `16` | `unif2_fullk_loo` *(`2` updated, in this PR)* | `29` (`4.14x`) | `4.21x` | `0.9419` / `0.9978` | `11.804x` | `0.35x` | `3.75%` |
| `16` | `e5_cyclic_2query` *(all `K`, separate `v0.9.0` benchmark — NOT in PR)* | `16` (`7.50x`) | `7.52x` | `0.9975` / `0.9998` | `1.640x` | `4.57x` (`4.58x` GPU-time) | `2.06%` |

**Scope & Online SPPO Disclosures (`G5a-S1 v2`):**
- **Positioning of `unif2_fullk_loo` (`0.36x` / `0.35x` vs all-`K` `full_k2`):** Relative to an all-$K$ trainer (`full_k2`, updating all $K$ responses per prompt), `unif2_fullk_loo` updates only `2/K` responses per prompt, producing `6.035x` (`K=8`) / `11.804x` (`K=16`) higher gradient variance and `0.36x` / `0.35x` call-adjusted efficiency against all-$K$ `full_k2`. Its intended comparison in `uclaml/SPPO` is against `uclaml/SPPO`'s existing 2-response `maxmin` trainer (`arm_a`/`arm_b` above), where it matches the existing `2`-response policy backward cost (`0.4x` at `K=5`), eliminates BT and order-statistic bias, and cuts PairRM calls from `10` to `7` (`-30%` at `K=5`) with exact full-$K$ LOO targets.
- **Separate `v0.9.0` benchmark (`e5_cyclic_2query`, NOT in this PR):** Updating all $K$ responses with a randomized 2-regular cyclic tournament (`K` calls/prompt) achieved `2.32x` (`K=8`) / `4.57x` (`K=16`) call-adjusted efficiency (`4.58x` GPU-time at `K=16`, matching theoretical conditional variance ratio `0.4159 vs 0.4167` and `0.4655 vs 0.4643`), and in `G5-S0` reached `99.59%` equal-step parity and `9.64x` lower fixed-`eta` judge-call-matched gap (not rollout-matched; `2.37x` NE variance at `rpsls K=16`).
- **Online `G5a-S1 v2` near-zero policy movement:** In the short `16–20` base-step (`1–2` prompts/step) online UltraFeedback run, policy movement was near zero across all arms (`eval_final_kl_to_ref = 0.000602–0.001074`, i.e., `~0.0006–0.0011`), and final held-out (`n = 64`) symmetric win probability ended below `0.5000` for both `full_k2` (`0.4843` at `K=8`, `0.4562` at `K=16`) and `e5_cyclic_2query` (`0.4907` at `K=8`, `0.4238` at `K=16`; `unif2_fullk_loo`: `0.4843` at `K=8`, `0.5333` at `K=16`). Moreover, autoregressive generation dominated H200 step wall time (`79%–87%`) vs `436M` PairRM's `5.67%–14.09%`.

### Usage Example

```bash
# 1. Direct PairRM scoring with Unif-2 Full-K LOO (7 pairs/prompt = -30% PairRM calls in 1 batch, balanced imb <= 1):
python scripts/rank.py --output_dir $OUT --prompts $PROMPTS --pairs 5 --scoring_mode unif2_loo

# 2. Build unbiased LOO win-rate dataset (`--prob_mode auto` or `pairwise` auto-detects the evaluated pair and excludes diagonal):
python scripts/compute_prob.py --output_dir $OUT --prompts $PROMPTS --pairs 5 \
    --prob_mode auto --selection_mode unif2_loo

# 3. Optional full pairwise scoring (10 pairs/prompt, balanced round-robin imb <= 1) with seeded unif2_loo or split32_maxmin:
python scripts/rank.py --output_dir $OUT --prompts $PROMPTS --pairs 5 --scoring_mode pairwise
python scripts/compute_prob.py --output_dir $OUT --prompts $PROMPTS --pairs 5 \
    --prob_mode pairwise --selection_mode split32_maxmin --seed 42
```

### Changes Included

- `scripts/rank.py`: Add `build_pair_indices` (balanced cyclic round-robin for `pairwise` and alternating star orientation for `unif2_loo`, both enforcing `max_vertex_pos_imbalance <= 1`), `assemble_pairwise_prob_matrix` (filling unevaluated off-diagonal entries with `np.nan` and diagonal `0.5`), `rank_pairwise_with_compare`, and opt-in `--scoring_mode {scalar,pairwise,unif2_loo}` using direct `blender.compare(..., return_logits=True)` in one parallel batch (plus lazy `llm_blender` import inside `ranking()`).
- `scripts/compute_prob.py`: Add `resolve_prob_mode`, `resolve_exclude_self` (aligning `--prob_mode auto` with `pairwise` on 2D arrays), `scores_to_prob_matrix`, `compute_win_rates`, `detect_unif2_loo_pair` (auto-detecting sparse evaluated pairs and failing closed on corrupted/ambiguous NaNs), `select_sppo_pair` (fail-closed finite checks, `--seed` sampling on full pairwise matrices), and opt-in `--prob_mode`, `--selection_mode {maxmin,unif2_loo,split32_maxmin}`, `--exclude_self_comparison`, and `--seed`; remove duplicate imports and hardcoded `x[-5:]` slice in `prepare_score`.
- `tests/test_sppo_prob.py`: Add 8 CPU unit test functions verifying (1) non-transitive preservation vs BT projection, (2) exact `(K-1)/K` self-play diagonal removal, (3) 7-vs-10 (`-30%`) single-batch PairRM pair reduction with NaN sparse fill and exact full-$K$ LOO parity, (4) exact $3^5$-tuple zero NE drift for `unif2_loo` and `split32_maxmin` vs strict nonzero drift for `maxmin`, (5) balanced orientation `max_vertex_pos_imbalance <= 1` for `K ∈ {5, 8, 16}`, (6) constant slot-A position bias cancellation, (7) `--prob_mode auto` parity + `--seed` sampling on full pairwise matrices, and (8) fail-closed `ValueError` guards on missing or corrupted NaNs.

### Verification

- `pytest -v tests/test_sppo_prob.py` (8 test functions covering all cases above)
- `git apply --check` passed against `uclaml/SPPO@5e61c4e90822fe526d8bbe1a50a6e85a85c30911`.

### Disclosure

Prepared as part of the FormalRL-Audit project with AI-assisted drafting (Gemini) and machine-checked Lean 4 verification (`ComparatorChallenges.PairwiseLOOLowerBound`); all code changes and unit tests were executed and reviewed directly against upstream `HEAD`.
