# Comparator Challenge 2: CQL Linear Function Approximation Scope & Linear-MDP Aggregate Bound

- **Paper:** A. Kumar, A. Zhou, G. Tucker, S. Levine, *"Conservative Q-Learning for Offline Reinforcement Learning"*, NeurIPS 2020 / `arXiv:2006.04779` (v1–v3, Appendix D.1 Theorem D.1).
- **Status:** `scope_refined` (Theorem D.1 omits the constant-feature hypothesis `1 ∈ span(Φ)` required for aggregate PSD projection).
- **Deployed Algorithm Affected:** Standard bias-bearing neural networks include an explicit intercept (`1 ∈ span(Φ)`), protecting the `d^β`-aggregate lower bound in Bellman-closed linear MDPs.

## Formalized Statements (`Challenge.lean`)
1. `cql_thmD1_bias_free_counterexample`: Exact 1-state, 2-action rational witness `W1` with bias-free feature `φ = (1, 2)` (`G = Φ^T D Φ = 5/2 > 0`), showing `f(π) = π^T P_Φ x = -1/8 < 0`, strict overestimation `E_π[Qhat^1] = 1/2 + α/8 > 1/4 = E_π[r_1]` for every `α ≥ 0` on `r_1 = (0, 1)`, **and** for the exactly realizable reward `r = φ_1` (`P_Φ φ_1 = φ_1`, zero projection error), strict overestimation `E_π[Qhat^1] = E_π[φ_1] + α/8 > E_π[φ_1]` for every `α > 0`.
2. `cql_linear_mdp_aggregate_nonneg` *(Positive Companion)*: For any finite `Fin n`, feature matrix `Φ : Fin n → Fin d → ℝ`, non-negative `D`, and `1 ∈ span(Φ)`, proves `∑_i π_i (P_Φ x)_i = ∑_i D_i ((P_Φ x)_i)^2 ≥ 0`.
3. `cql_linear_mdp_aggregate_conservative` *(Positive Companion)*: **1-step `d^β`-aggregate Bellman-target lower bound when `1 ∈ span(Φ)`** (not per-state and not multi-step infinite-horizon): certifies `E_π[BQ - α P_Φ x] ≤ E_π[BQ]` for all `α ≥ 0` under `P_Φ(BQ) = BQ` and `1 ∈ span(Φ)`.

## Verification
```bash
cd lean
lake comparator --config ComparatorChallenges/CQL/comparator.json --paranoid
```
