# Comparator Challenge 7: Gumbel MuZero Interior `v_mix` Monotonicity Violation & 2-Line Monotone Fix

- **Targets:** I. Danihelka, A. Guez, J. Schrittwieser, D. Silver, *"Policy improvement by planning with Gumbel"*, ICLR 2022; Google DeepMind `mctx` (`qtransform_completed_by_mix_value` / `_compute_mixed_value`).
- **Status:** `exact_characterization` (exact algebraic witness of interior monotonicity failure under prior-weighted `v_mix` together with universal dominance and policy-improvement preservation of `v_monotone_interior = max(v_mix, v_backup)`).
- **Deployed Algorithm Affected:** Interior-node value completion in Gumbel MuZero (`mctx`): replacing `v_mix` with `max(v_mix, v_backup)` strictly repairs interior branch starvation whenever empirical exploration discovers a low-prior winning subtree while preserving `v_mix` verbatim whenever `v_mix ≥ v_backup`.

## Formalized Statements (`Challenge.lean`)
1. `vmix_violates_interior_monotonicity`: Exact 2-action rational witness (`v_π = 0`, `π = (9/10, 1/10)`, `N = (1, 9)`, `q = (0, 1)`) showing `v_mix = 1/11 < 9/11 = v_backup = v_monotone_interior` (undervaluation gap `8/11`), proving `v_mix < t < v_monotone_interior` for every competing unvisited-action or parent threshold `t ∈ (1/11, 9/11)`.
2. `v_monotone_interior_dominates_both` *(Positive Companion)*: For all `n : ℕ` and all real `v_π, π, N, q`, proves `v_monotone_interior ≥ v_mix` and `v_monotone_interior ≥ v_backup`, strictly dominating `v_mix` (matching `v_backup`) whenever `v_mix < v_backup`, and coinciding verbatim with `v_mix` whenever `v_backup ≤ v_mix`.
3. `v_monotone_interior_preserves_policy_improvement_lower_bound` *(Positive Companion)*: For all `N_a ≥ 0` with positive visited prior mass `∑_{N_a > 0} π_a > 0`, proves that the Gumbel MuZero visited-Q improvement condition `(∑_{N_a > 0} π_a q_a) / (∑_{N_a > 0} π_a) ≥ v_π` universally implies `v_monotone_interior ≥ v_mix ≥ v_π` (strictly whenever `N > 0` and the visited-Q improvement is strict).

## Verification
```bash
cd lean
lake comparator --config ComparatorChallenges/GumbelMuZero/comparator.json --paranoid
```
