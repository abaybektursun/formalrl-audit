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
   - An optional `--selection_mode split32_maxmin` cross-fit mode (disjoint selection pool $S = \{0,1,2\}$ and opponent evaluation pool $E = \{3,4\}$) is also included for users who want contrast-filtered pairs with exact unbiasedness.

### Empirical Receipt (Tier-1 `E2.1`: Exact Rational KKT + 5-Seed Neural Softmax Benchmarks)

Receipt: [`results/e2_pref_replay/e2_1_sppo_stage0_results.json`](https://github.com/abaybektursun/formalrl-audit/blob/main/experiments/cooperative_empirical/results/e2_pref_replay/e2_1_sppo_stage0_results.json) (`all_assertions_passed = true`)

| Mode (`K = 5`) | Policy Cost (`Resp/Prompt`) | PairRM Calls (`K=5`) | Exact 3-Cycle NE Gap (`L1`) | NE `tr(Cov)` (`Var Cut vs Official`) | Neural Cyclic Gap (`Win`) | Neural Multi-Crit Win (`Final / Avg`) |
| :--- | :-: | :-: | --: | --: | --: | --: |
| Official BT + `maxmin` (`arm_a`) | `0.4×` (`2`) | `10` | `0.2632` (`0.3001`) | `0.00360` (`1.00×`) | `0.3680` (`0.4417`) | `0.6619` / `0.6764` |
| True Pairwise + `maxmin` (`arm_b`) | `0.4×` (`2`) | `10` | `0.1261` (`0.1473`) | `0.00098` (`3.68×`) | `0.1933` (`0.4694`) | `0.6528` / `0.6608` |
| True Pairwise + All-$K$ (`arm_c`, ref) | `1.0×` (`5`) | `10` | **`0.0000`** (`0.0000`) | `0.00049` (`7.42×`) | `0.0147` (`0.5009`) | `0.7176` / `0.6838` |
| **`Unif-2 Full-K LOO` (`arm_d1`, 1-batch lazy)** | **`0.4×` (`2`)** | **`7` (`-30%`)** | **`0.0000`** (`0.0000`) | `0.00127` (**`2.83×`**) | **`0.0033`** (`0.5053`) | `0.6979` / `0.6877` |
| **`Split-3/2 MaxMin` (`arm_d2`)** | **`0.4×` (`2`)** | **`7` (`-30%`)** | **`0.0000`** (`0.0000`) | `0.00215` (**`1.68×`**) | `0.0209` (`0.5104`) | `0.6993` / **`0.6879`** |

*(On purely transitive 5-action preferences, `arm_d1`/`arm_d2` match `0.7910`/`0.7894` win rate vs `0.7991` for official `arm_a` at lower KL drift `1.21–1.23` vs `1.39`, while reducing cyclic duality gap by `18×–112×`.)*

### Usage Example

```bash
# 1. Direct PairRM scoring with Unif-2 Full-K LOO (7 pairs/prompt = -30% PairRM calls in 1 batch):
python scripts/rank.py --output_dir $OUT --prompts $PROMPTS --pairs 5 --scoring_mode unif2_loo

# 2. Build unbiased LOO win-rate dataset (no BT assumption, no self-play 0.5 diagonal):
python scripts/compute_prob.py --output_dir $OUT --prompts $PROMPTS --pairs 5 \
    --prob_mode pairwise --selection_mode unif2_loo --exclude_self_comparison
```

### Changes Included

- `scripts/rank.py`: Add `build_pair_indices`, `assemble_pairwise_prob_matrix`, `rank_pairwise_with_compare`, and opt-in `--scoring_mode {scalar,pairwise,unif2_loo}` using direct `blender.compare(..., return_logits=True)` in a single parallel batch (and lazy `llm_blender` import inside `ranking()`).
- `scripts/compute_prob.py`: Add `scores_to_prob_matrix`, `compute_win_rates`, `select_sppo_pair`, and opt-in `--prob_mode`, `--selection_mode {maxmin,unif2_loo,split32_maxmin}`, and `--exclude_self_comparison`; remove duplicate imports and hardcoded `x[-5:]` slice in `prepare_score`.
- `tests/test_sppo_prob.py`: Add 4 CPU unit tests verifying (1) non-transitive preservation vs BT projection, (2) exact `(K-1)/K` self-play diagonal removal, (3) 7-vs-10 (`-30%`) single-batch PairRM pair reduction with exact full-$K$ LOO win-rate parity, and (4) exact $3^5$-tuple zero NE drift for `unif2_loo` and `split32_maxmin` vs strict nonzero drift for `maxmin`.

### Verification

- `pytest -v tests/test_sppo_prob.py` (4 passed in 1.93s)
- `git apply --check` passed against `uclaml/SPPO@5e61c4e90822fe526d8bbe1a50a6e85a85c30911`.

### Disclosure

Prepared as part of the FormalRL-Audit project with AI-assisted drafting (Gemini) and machine-checked Lean 4 verification (`ComparatorChallenges.PairwiseLOOLowerBound`); all code changes and unit tests were executed and reviewed directly against upstream `HEAD`.
