# Comparator Challenge 8: Preconditioned U-Stein Estimator Dominance, Cross-Shard U-Statistic Unbiasedness & Metric Separation

- **Targets:** Preconditioned James-Stein / U-Stein variance-reduced RL gradient blending (`ĝ(α) = ĝ_0 + α · (ĝ_1 - ĝ_0)` under diagonal SPD preconditioner metric `M_i = P_i^{-2} > 0`, e.g., Adam/RMSProp/diagonal Fisher).
- **Status:** `exact_characterization` (closed-form diagonal-metric MSE risk dominance, finite product-measure cross-shard U-statistic exact unbiasedness vs same-sample plug-in variance inflation, and explicit anisotropic `M = (1, 100)` separation witness).
- **Deployed Algorithm Affected:** Advantage / gradient blending between low-variance biased estimators (e.g., GAE) and unbiased high-variance estimators (e.g., MC): cross-shard U-statistics eliminate the `+Tr(M Σ_Δ)` plug-in bias, and measuring shrinkage in the preconditioner metric `M = P^{-2}` avoids severe suboptimality under anisotropic curvature.

## Formalized Statements (`Challenge.lean`)
1. `ustein_optimal_blend_strictly_dominates`: For any `d : ℕ`, SPD diagonal metric `M_i > 0`, nonzero bias `b` (`B = ‖b‖_M^2 > 0`), and `τ > 0`, proves `α* = B / (B + τ) ∈ (0, 1)` attains `R(α*) = R_0 - B^2 / (B + τ)`, strictly dominating BOTH endpoints `R(0)` (pure GAE) and `R(1)` (pure MC), with exact excess-risk parabola `R(α) - R(α*) = (B + τ)(α - α*)^2` for all `α ∈ ℝ`.
2. `cross_shard_ustatistic_exact_unbiased`: Over arbitrary finite probability spaces `(Fin n1, w1)` and `(Fin n2, w2)` with zero-mean noise under the product measure `w1 k1 * w2 k2`, proves that independent cross-noise vanishes (`E[⟨ε^(1), ε^(2)⟩_M] = 0`), the cross-shard U-statistic has exact expectation `E[⟨Δ^(1), Δ^(2)⟩_M] = ‖b‖_M^2` (zero variance inflation), whereas the naive same-sample plug-in `E[‖Δ^(1)‖_M^2] = ‖b‖_M^2 + Tr(M Σ_Δ)` has strictly positive bias `+Tr(M Σ_Δ) > 0`.
3. `preconditioned_vs_euclidean_metric_separation`: Explicit exact witness in `Fin 2 → ℝ` with anisotropic preconditioner `M = (1, 100)`, bias `b = (7, 1)`, and zero-mean noise `ε = ±(1, 2)` (`w = (1/2, 1/2)`), proving `α*_Euc = 10/11` vs `α*_M = 149/550`, with `R_M(α*_M) = R_0 - 22201/550 < R_M(0) < R_0 + 2020/11 = R_M(α*_Euc)` and exact excess `M`-risk `123201/550 > 0` for every baseline risk `R_0 ∈ ℝ`.

## Verification
```bash
cd lean
lake comparator --config ComparatorChallenges/USteinRL/comparator.json --paranoid
```
