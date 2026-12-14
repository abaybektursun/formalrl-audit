# Comparator Challenge 13: Pairwise LOO Score Differential Deterministic Adaptive Query Lower Bound & Randomized Separation

- **Targets:** Noise-free exact pairwise comparison / tournament evaluation of a single-pair leave-one-out (LOO) score differential `P̄_i - P̄_j` for a distinct pair `(i, j)` among `K ≥ 2` candidates on valid skew-symmetric tournaments (`P a b + P b a = 1`, `P a b ∈ [0, 1]`).
- **Status:** `exact_characterization` (tight `2K - 3` deterministic adaptive real-branching decision-tree lower and upper bounds for exact single-pair LOO differential `P̄_i - P̄_j`, paired with an exact 2-query uniform randomized unbiased estimator).
- **Deployed Algorithm Affected:** Pairwise LLM-as-a-judge / RLHF preference evaluation: exact deterministic computation of a single-pair LOO differential `P̄_i - P̄_j` cannot beat `2K - 3` adaptive entry queries on any valid tournament input (saving against `K(K - 1)/2` full round-robin for `K ≥ 4`), while relaxing to randomized unbiased estimation reduces query cost to `2` for all `K ≥ 2` (`2 < 2K - 3` for `K ≥ 3`).

## Formalized Statements (`Challenge.lean`)
1. `deterministic_adaptive_loo_query_lower_bound`: For all `K ≥ 2`, `i ≠ j : Fin K`, and any deterministic adaptive real-branching decision tree `alg : QAlg K` computing exact `looDiff P i j = P̄_i - P̄_j` on every valid tournament `P`, proves that on every valid input `P`, `alg` must query every one of the `2K - 3` unordered pairs in `starPairs i j` (in at least one orientation), hence `(alg.asked P).length ≥ 2K - 3`.
2. `deterministic_adaptive_loo_query_tight` *(Positive Companion)*: Proves `(starPairs i j).card = 2K - 3`, proves `starPairs i j` uniquely determines `looDiff P i j` on all skew-symmetric tournaments, constructs an explicit deterministic algorithm using exactly `2K - 3` queries on every input, and verifies `2K - 3 < K(K - 1)/2` for all `K ≥ 4`.
3. `randomized_two_query_unbiased_separation` *(Positive Companion)*: For all `K ≥ 2`, any matrix `P`, and any `i, j : Fin K`, proves that sampling `m ≠ i` and `m' ≠ j` independently and uniformly (`2` pairwise entry queries `P i m, P j m'`) yields an exact unbiased estimator of `looDiff P i j`, strictly below `2K - 3` for every `K ≥ 3`.

## Verification
```bash
cd lean
lake comparator --config ComparatorChallenges/PairwiseLOOLowerBound/comparator.json --paranoid
```
