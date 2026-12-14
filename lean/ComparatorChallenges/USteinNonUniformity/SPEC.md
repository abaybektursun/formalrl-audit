# Comparator Challenge 14: Multi-Stratum Cauchy-Schwarz Dominance, Plug-In U-Stein Non-Uniformity (`E2_B7`), Sample-Split Dominance (`X3`) & Same-Variance `i.i.d.` Non-Uniformity (`∀ K ≥ 2`)

- **Targets:** Multi-stratum / empirical James-Stein and U-Stein gradient shrinkage (Feng et al. 2019; Zeng et al., `arXiv:2511.03710`; Han et al., `arXiv:2602.05165`).
- **Status:** `exact_characterization` (arbitrary finite-strata Cauchy-Schwarz dominance iff, finite-sample non-uniformity refutation `E2_B7`, instance-dependent sample-split finite-sample dominance `X3`, and genuine same-variance `i.i.d.` plug-in non-uniformity for EVERY `K ≥ 2`).
- **Deployed Algorithm Affected:** Empirical plug-in U-Stein shrinkage cannot achieve uniform finite-shard dominance across all `(B, τ > 0)` — even with strictly **matched** same-variance `i.i.d.` hold-out (`s2 = Var(X) = τ_K`, zero decoupling) and exact known `τ_K`, for BOTH sample-mean-squared and unbiased U-statistic plug-in estimators — whereas for any fixed instance `(B > 0, τ > 0)` sample-split shrinkage strictly dominates both unshrunk and zero baselines once `n ≥ sampleThreshold`.
  - **Formal-to-deployed scope gap:** `X3` (Theorem 3) formalizes shrinking an independent hold-out unbiased estimator `Z` toward `0` (equivalently, toward a zero-variance / orthogonal-innovation baseline with zero cross-covariance), whereas deployed `U-Stein RL v2` blends correlated estimators with estimated cross-covariance `C = Cov(r, d)`, temporal EMA smoothing, and `z`-score gates.

## Formalized Statements (`Challenge.lean`)
1. `multi_stratum_cauchy_schwarz_dominance_iff`: For any nonempty finite stratum index type `ι` with `B_s ≥ 0` and `τ_s > 0`, establishes the exact Lagrange, Engel/Cauchy-Schwarz, and weighted-variance formulas for `riskGap B τ`, weak dominance over all shared scalar weights `α`, and strict dominance over every shared `α` iff `optWeight B τ` is non-constant (equivalently `B` is not proportional to `τ`).
2. `e2_b7_finite_sample_nonuniformity_refutation`: On the 1D witness `cexX ∈ {0, 4}` with probabilities `(1/4, 3/4)` (`M = 1`, `b = 3`, `B = 9`, `Var(cexX) = 3`):
   - *(i) Matched variance (`K = 2`, `s2 = Var(cexX) = 3`)*: proves exact sample-split plug-in `MSE = 1899/361 > 3`, strictly worse than the unshrunk hold-out baseline;
   - *(ii) Decoupled hold-out variance (`∀ K ≥ 2`)*: keeping the weight-estimation shard variance fixed at `Var(cexX) = 3` while decoupling the hold-out noise variance to `0 < s2 < 9 * (1/4)^K`, proves `plugInRisk > s2`, refuting any uniform finite shard count `K ≥ 2` as decoupled hold-out `τ → 0+`.
3. `x3_sample_split_instance_dependent_dominance` *(Positive Companion)*: For an independent hold-out base estimator `Z` with `B = ‖b‖_M² > 0`, `τ = ∑_i M_i Var(Z_i) > 0`, and unbiased single-observation estimators `X` of `B` and `Y` of `τ` with strict floor `Y ≥ tMin > 0`, proves that for all `n ≥ sampleThreshold B τ tMin Var(X) Var(Y)`, `posShrink (sampleMean X n) (sampleMean Y n) • Z` strictly beats both unshrunk `Z` (`MSE = τ`) and zero (`MSE = B`).
4. `same_variance_iid_plugIn_non_uniformity` *(Genuine Same-Variance `i.i.d.` Refutation, `∀ K ≥ 2`, Zero Decoupling)*: For EVERY `K ≥ 2`, constructs the explicit 2-point `i.i.d.` shard distribution `sameVarProb K` on `Bool` (`X = 1` w.p. `1 - q_K`, `X = -(K - 1)` w.p. `q_K`, where `q_K = 1 / (8 K^3)`), with exact mean `μ_K = 1 - K q_K > 0`, squared signal `B_K = μ_K^2`, and strictly **matched** single-shard variance `τ_K = Var(X) = K^2 q_K (1 - q_K) > 0` (`s2 = Var(X)`, identically matching the independent hold-out shard `Y ~ sameVarX K` with zero decoupling). Proves that `bHatUStat K` coincides pointwise with `uStat cexM (sameVarX K)` and is strictly unbiased for `B_K`, and proves that BOTH standard plug-in estimators — sample-mean squared (`bHatMeanSq K`) and unbiased cross-shard U-statistic (`bHatUStat K`, equivalently `plugInRisk` with matched `s2 = Var(sameVarX K)`) — incur strictly worse expected MSE than the unshrunk hold-out baseline `τ_K`:
   - `0 < sameVarTau K`,
   - `sameVarTau K < expectedPlugInRiskMeanSq K`,
   - `sameVarTau K < expectedPlugInRiskUStat K`.

## Verification
```bash
cd lean
lake comparator --config ComparatorChallenges/USteinNonUniformity/comparator.json --paranoid
```
