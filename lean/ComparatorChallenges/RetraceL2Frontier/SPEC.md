# Comparator Challenge 10: Retrace / Trace-Cut `ℓ2(d_π)` Contraction Frontier

- **Targets:** R. Munos, T. Stepleton, A. Harutyunyan, M. G. Bellemare, *"Safe and Efficient Off-Policy Reinforcement Learning"*, NeurIPS 2016 (`arXiv:1606.02647`); contrast with A. Touati, P.-L. Bacon, D. Precup, P. Vincent, *"Convergent Tree Backup and Retrace with Function Approximation"*, ICML 2018.
- **Status:** `exact_characterization` (sharp necessary and sufficient `ℓ2(d_π)` contraction frontier for the pure tabular finite-horizon off-policy trace-cut operator `T_c` weighted by the target stationary distribution `d = d_π`, paired with an explicit 2-state primitive `ℓ2(d_π)`-expansion / `ℓ∞`-contraction separation).
- **Deployed Algorithm Affected:** Pure tabular off-policy trace-cut operators (`0 ≤ P_c ≤ P`) remain `γ`-contractive in unweighted `ℓ∞` for every admissible cut, yet already expand in target-stationary `ℓ2(d_π)` (without linear function-approximation projection `Π_d`) whenever `∑_{t=1}^L γ^{2t} ≥ 1`.

## Formalized Statements (`Challenge.lean`)
1. `l2_uniform_strict_contraction_iff`: For fixed `γ : ℝ` and finite horizon `L ≥ 1`, proves that `traceCutOp γ P Pc L b` admits a strict `ℓ2(d_π)` contraction factor `ρ < 1` across all irreducible row-stochastic target kernels `P`, their positive stationary distributions `d` (`d ᵥ* P = d`, not arbitrary behavior distributions `d_μ`), and all admissible cuts `0 ≤ Pc ≤ P` iff `∑_{t=1}^L γ^{2t} < 1`.
2. `l2_uniform_all_horizons_iff`: Proves that for every fixed finite horizon `L ≥ 1`, `traceCutOp` admits a strict `ℓ2(d_π)` contraction factor `ρ_L < 1` across all irreducible `(P, d_π, Pc)` iff `2 γ² ≤ 1` (`|γ| ≤ 1 / √2`). At the boundary `|γ| = 1 / √2`, each fixed finite `L ≥ 1` strictly contracts with `ρ_L = √(1 - 2^{-L}) → 1`; a single horizon-uniform contraction factor `ρ < 1` requires strict `2 γ² < 1`.
3. `exists_l2_expansion_with_sup_contraction`: Explicit 2-state primitive chain `P = [[1/10, 9/10], [9/10, 1/10]]`, cut `Pc = [[0, 9/10], [0, 1/10]]`, target stationary distribution `d = (1/2, 1/2)`, `γ = 9/10`, `L = 2` proving `sqNorm` expansion from `1/2` to `66808881/100000000` (so every `ℓ2(d_π)` Lipschitz constant satisfies `ρ > 23/20`) while simultaneously contracting in unweighted `ℓ∞` with exact modulus `891/1000 ≤ 9/10`.

## Verification
```bash
cd lean
lake comparator --config ComparatorChallenges/RetraceL2Frontier/comparator.json --paranoid
```
