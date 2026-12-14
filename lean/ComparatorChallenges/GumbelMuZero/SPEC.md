# Comparator Challenge 7: Gumbel MuZero Interior `v_mix` Monotonicity Violation & Policy-Improvement Counterexample for `max(v_mix, v_backup)`

- **Targets:** I. Danihelka, A. Guez, J. Schrittwieser, D. Silver, *"Policy improvement by planning with Gumbel"*, ICLR 2022; Google DeepMind `mctx` (`qtransform_completed_by_mix_value` / `_compute_mixed_value` / `_complete_qvalues`).
- **Status:** `retracted_fix_and_exact_counterexample` (`v0.9.1` retraction: while prior-weighted `v_mix` can strictly undervalue the empirical backup `v_backup` even when an unvisited action is present so `_complete_qvalues` reads the completion value, the earlier `v_monotone_interior = max(v_mix, v_backup)` patch **breaks** Gumbel MuZero's policy-improvement guarantee `E_{π'}[q] ≥ v_π` and is retracted).
- **Deployed Algorithm Affected:** Sibling unvisited-action Q-value completion in `mctx._complete_qvalues` (distinct from parent `tree.node_values` backup). Replacing `v_mix` with `max(v_mix, v_backup)` in `_complete_qvalues` is **unsafe**: inflating the completion value of an unvisited losing action can concentrate improved policy mass on that unvisited action and degrade `E_{π'}[q]` strictly below `v_π`.

## Formalized Statements (`Challenge.lean`)
1. `vmix_violates_interior_monotonicity`: Exact 3-action rational witness (`π = (9/20, 1/20, 1/2)`, `N = (1, 9, 0)`, `q = (1/5, 1, -1)`, `v_π = E_π[q] = -9/25`) where action `2` is genuinely unvisited (`N_2 = 0`, so `mctx._complete_qvalues` reads the completion value), proving `v_mix = 61/275 < 221/275 = v_backup = v_monotone_interior` (gap `32/55`) and separating `completedQ ... (v_mix) 2 < t < completedQ ... (v_monotone_interior) 2` for every sibling completion threshold `t ∈ (61/275, 221/275)`.
2. `v_monotone_interior_dominates_both`: For all `n : ℕ` and real `v_π, π, N, q`, proves `v_monotone_interior ≥ v_mix` and `v_monotone_interior ≥ v_backup`, strictly exceeding `v_mix` (matching `v_backup`) whenever `v_mix < v_backup` and coinciding with `v_mix` whenever `v_backup ≤ v_mix`.
3. `v_monotone_interior_scalar_lower_bound`: For all `N_a ≥ 0` with `∑_{N_a > 0} π_a > 0`, proves ONLY the scalar completion-value lower bound `v_π ≤ v_mix ≤ max(v_mix, v_backup)` whenever `(∑_{N_a > 0} π_a q_a) / (∑_{N_a > 0} π_a) ≥ v_π` (strictly when `N > 0` and strict inequality holds). Explicitly NOT Danihelka et al. policy improvement `E_{π'}[q] ≥ v_π`.
4. `v_monotone_interior_violates_policy_improvement`: On the exact 3-action witness above with `mctx` defaults `maxvisit_init = 50`, `value_scale = 1/10`, `max_b N_b = 9` (and even though `v_π < visitedPriorQSum / visitedPriorMass` holds strictly), proves that `v_monotone_interior = 221/275` puts `> 7/10` (`rescale_values = false`) and `> 2/3` (`rescale_values = true`) mass on the unvisited losing action `q_2 = -1` and strictly **violates** policy improvement (`E_{π'}[q] < v_π = -9/25`) in both modes, whereas unmodified `mctx` `v_mix` strictly preserves policy improvement (`v_π < 0 < E_{π'_mix}[q]`) in both modes.

## Verification
```bash
cd lean
lake comparator --config ComparatorChallenges/GumbelMuZero/comparator.json --paranoid
```
