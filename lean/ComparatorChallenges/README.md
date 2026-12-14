# Lean 4.36 `lake comparator` Paired Challenges

Ten minimal, self-contained `import Mathlib` challenge/solution pairs (`58–333` line `Challenge.lean` specs / `114–1703` line `Solution.lean` proofs, `37` exported theorems, zero custom framework dependencies), verified via Lean v4.36.0's `lake comparator --paranoid` referee workflow.

| # | Directory | Theorems | Exact Witness / Obstruction | Positive Companion / Sharpness Theorem |
| :-: | :--- | :-: | :--- | :--- |
| 1 | `GradedGRPOFrobenius/` | `4` | Universal `∀ G ≥ 2` binary `{0,1}` `1/\|o_i\|` length-normalized GRPO/GSPO Frobenius obstruction (`ω ∧ dω > 0` for strictly antitone `ψ`) lifted onto `m ≥ 4` simplex charts via `C²` submersion, plus batch-mean-length curl | Exact asymptotic (`G → ∞`) graded Vandermonde curl `dω_∞ ≠ 0` iff ≥3 distinct reward levels under `√(Var+ε)`, with global Level-1 integrating factor `√(Var+ε)` on `Δ³` |
| 2 | `UnitSphereTDSharpness/` | `4` | Exact 3-state attaining witness `PhiSharp3` proving `sup wᵀ A_0 w / ‖w‖₂² = γ²/4` is sharp (`ε = 0`) with exponential divergence for every `λ < γ²/4`, plus 1-state ridge cliff (`> 96%` at `γ = 0.99`) and proximal-anchor divergence | Finite-dimensional distribution-free upper bound `wᵀ A_λ w ≤ (γ²/4 - λ)‖w‖₂²` and decay for `λ > γ²/4`, removing the `O(1/√k)` slack from Gallici et al. (ICLR 2025 Spotlight, `2407.04811`) |
| 3 | `KTO/` | `5` | Exact `L_KTO(1/2) = 4/5 < 5/6 = L_KTO(1⁻)` witness (`β=2, ρ=1/5, p=2/3`) + formal `Filter.Tendsto` `q → 1⁻` limit | Universal proof of `q* > 1/2` via mirror step, `F'(1/2) > 0`, and `Filter.Tendsto` `q → 0⁺` closure |
| 4 | `OverlongMasking/` | `4` | Exact expectation-level KEEP identity `Q · J · d(log J + P_trunc)` + reversal witness | Exact `ρ = 0` restoration, DROP identity, and `log J ≤ log J + t ≤ log(J/(1-t))` |
| 5 | `OverlongSoftAmplification/` | `3` | Exact finite-`G` (`∀ G ≥ 2`) KEEP-in-mean sign flips and net `E[w_KEEP]` amplification `1 + c(1 - p_tr)/p_s` (`scale_rewards="none"`, `L_cache = 0`) | Exact DROP-from-mean unbiased restoration (`E[w_DROP] = 0`, zero failure sign flip for all `c ≥ 0`) |
| 6 | `Retrace/` | `4` | Invariant polygon under asymmetric step size + `Nat.rec` trajectory non-convergence (`dist ≥ 783/160` `∀ k`) | General `Fin S × Fin A` common-effective-step affine commutation |
| 7 | `RetraceL2Frontier/` | `3` | Primitive 2-state chain expanding in `ℓ2(d_π)` (`> 23/20`) while contracting in `ℓ∞` (`≤ 9/10`) | Exact finite-horizon `traceCutOp` `ℓ2(d_π)` contraction iff `∑_{t=1}^L γ^{2t} < 1` (all finite `L ≥ 1` iff `2 γ² ≤ 1`; horizon-uniform iff `2 γ² < 1`) |
| 8 | `C51/` | `3` | 2-point `W_2` witnesses refuting Lemma 1 (`√2 > 1`, `W_2^2`: `2 > 1`) & Lemma 7 (`√2 > 1`) | General finite `W_p^p` mixture-convexity repairing Lemma 7 `∀ p ≥ 1` (recovering Lemma 1 at `p = 1`) |
| 9 | `PairwiseLOOLowerBound/` | `3` | Exact `2K - 3` deterministic adaptive query lower bound for a single-pair LOO score differential among `K ≥ 2` candidates | Tight `2K - 3` deterministic algorithm and exact 2-query uniform randomized unbiased separation (`2 < 2K - 3` for `K ≥ 3`) |
| 10 | `USteinNonUniformity/` | `4` | Exact same-variance `i.i.d.` plug-in shrinkage non-uniformity `∀ K ≥ 2` (`same_variance_iid_plugIn_non_uniformity`, strictly matched `s2 = Var(X) = τ_K`, zero decoupling, for both `bHatMeanSq` and `bHatUStat`) | Arbitrary finite-strata Cauchy–Schwarz dominance iff + independent hold-out sample-split shrinkage dominance |

## Independent Verification

From `lean/`:
```bash
# With bubblewrap sandbox (default):
for c in C51 GradedGRPOFrobenius KTO OverlongMasking OverlongSoftAmplification \
         PairwiseLOOLowerBound Retrace RetraceL2Frontier USteinNonUniformity \
         UnitSphereTDSharpness; do
  lake comparator --config "ComparatorChallenges/${c}/comparator.json" --paranoid
done

# In containers without `bwrap` namespaces:
for c in C51 GradedGRPOFrobenius KTO OverlongMasking OverlongSoftAmplification \
         PairwiseLOOLowerBound Retrace RetraceL2Frontier USteinNonUniformity \
         UnitSphereTDSharpness; do
  lake comparator --config "ComparatorChallenges/${c}/comparator.json" --paranoid --inadvisably-no-sandbox
done
```
