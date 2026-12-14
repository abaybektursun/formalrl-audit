# Comparator Challenge 11: Finite-Dimensional Unit-Sphere TD Sharpness, Stability-vs-Bias Cliff & Proximal Anchor Divergence

- **Targets:** M. Gallici et al., *"Simplifying Deep Temporal Difference Learning"*, ICLR 2025 Spotlight (`arXiv:2407.04811`, Lemma 3 & Theorem 2); G. Manek, J. Z. Kolter, *"The Pitfalls of Regularization in Off-Policy TD Learning"*, NeurIPS 2022.
- **Status:** `exact_characterization` (removes the `O(1/√k)` infinite-width LayerNorm error term of Gallici et al. in finite dimensions `(N, d)`, proves exact attainment at `γ²/4` with full-support divergence below `γ²/4`, and quantifies the ridge shrinkage cliff and proximal-anchor outer divergence).
- **Deployed Algorithm Affected:** Unit-sphere / LayerNorm feature normalization caps worst-case off-policy TD instability at exactly `γ²/4` rather than eliminating it (`λ = 0` diverges exponentially on `PhiSharp3`); stabilizing universally via ridge `λ ≥ γ²/4` forces `> 96%` relative value shrinkage on a 1-state on-policy chain at `γ = 0.99`, and proximal anchoring `λ(w - w_old)` stabilizes each inner solve while still diverging geometrically in the outer loop.

## Formalized Statements (`Challenge.lean`)
1. `unit_sphere_td_universal_bound_and_decay`: For all `N, d`, unit-norm feature rows `‖Φ_s‖₂ = 1`, arbitrary probability weighting `dist`, row-stochastic `P`, `γ ∈ [0, 1]`, and `λ : ℝ`, proves `wᵀ A_λ w ≤ (γ²/4 - λ) ‖w‖₂²`, complex eigenvalue bound `Re(z) ≤ γ²/4 - λ`, and for `λ > γ²/4` and `0 < η < 2(λ - γ²/4)/(1 + γ + λ)²`, geometric decay `‖w_t‖₂² ≤ (regRate γ λ η)^t ‖w_0‖₂²`.
2. `unit_sphere_td_sharpness_and_divergence`: Proves on the 3-state unit-sphere witness `PhiSharp3 γ` that `A_λ` attains exact eigenvalue `γ²/4 - λ` at `ε = 0`, admits a full-support `ε ∈ (0, 1)` positive real eigenvalue `c > 0` with `‖w_t‖₂ = (1 + η c)^t → +∞` for every `λ < γ²/4` and `η > 0`, and establishes universal negative definiteness iff `γ²/4 < λ`.
3. `stability_vs_bias_cliff`: On the trivial 1-state on-policy chain (`Ψ = [1]`, `P = [1]`, `dist = [1]`, `r = [1]`), proves that every stabilizing `λ ≥ γ²/4` incurs relative fixed-point shrinkage `λ / (1 - γ + λ) ≥ γ² / (γ² + 4(1 - γ))`, attaining at least `9801 / 10201 > 96/100` at `γ = 99/100`.
4. `proximal_anchor_outer_divergence`: For all `γ ∈ (0, 1]` and `λ > γ²/4`, proves on `PhiSharp3 γ` (`ε = 0`) that `A_0 - λ I = A_λ < 0` yields a unique inner solution to `A_0 w_new - λ(w_new - w_old) = 0`, yet acts on `(1, 0)` with outer multiplier `μ = λ / (λ - γ²/4) > 1`, so repeated proximal updates diverge geometrically as `‖w_t‖₂ = μ^t → +∞`.

## Verification
```bash
cd lean
lake comparator --config ComparatorChallenges/UnitSphereTDSharpness/comparator.json --paranoid
```
