# Comparator Challenge 1: TRPO Constant 2 Witness & Sharpness of Constant 4

- **Paper:** J. Schulman, S. Levine, P. Moritz, M. I. Jordan, P. Abbeel, *"Trust Region Policy Optimization"*, ICML 2015 (PMLR 37) / `arXiv:1502.05477` (v1–v5).
- **Status:** `erratum_already_in_v5` (arXiv v5 Apr 2017 updated constant `2 -> 4` with acknowledgments; PMLR 37 proceedings retain v3).
- **Deployed Algorithm Affected:** No — Algorithm 1's KL-penalized objective (`C = 2 ε γ / (1 - γ)^2 · D_KL`) survives unconditionally via sharp Pinsker (`D_TV^2 ≤ D_KL / 2`).

## Formalized Statements (`Challenge.lean`)
1. `trpo_icml_thm1_counterexample`: Exact 3-state, 2-action rational MDP `W1` (`γ = 1/3`) showing `α = 1/2`, `ε = 1/7`, `L(π_new) - η(π_new) = 123/1666 > 3/56 = 2εγα^2/(1-γ)^2`, with certify-but-degrade `L - 3/56 = 423/392 > 15/14 = η(π_old) > 18/17 = η(π_new)`.
2. `trpo_w2_exact_gap`: Symbolic 4-state, 3-action family `W2` attaining `L(π_new) - η(π_new) = 4γ^2α^2 / ((1-γ)(1-γ+γα))` identically for every `γ ∈ (0, 1)`, `α ∈ (0, 1/2]`.
3. `trpo_v5_constant_four_sharp` *(Positive Companion)*: Composes `trpo_w2_exact_gap` to prove directly on the 4-state MDP family `W2` that constant `4` in arXiv v5 Theorem 1 cannot be improved to any `C < 4` for any `γ ∈ (0, 1)`.
4. `trpo_alg1_kl_bound_survives` *(Positive Companion)*: Algebraic substitution showing that arXiv v5 Theorem 1 (`4εγα^2/(1-γ)^2`) combined with sharp Pinsker (`α^2 ≤ D_KL / 2`) yields Algorithm 1's KL penalty `2εγ/(1-γ)^2 · D_KL`.

## Verification
```bash
cd lean
lake comparator --config ComparatorChallenges/TRPO/comparator.json --paranoid
```
