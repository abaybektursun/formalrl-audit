# Lean 4.36 `lake comparator` Paired Challenges (`v0.9.0`)

Fourteen minimal, self-contained `import Mathlib` challenge/solution pairs (`58–282` line `Challenge.lean` specs / `114–1690` line `Solution.lean` proofs, `49` exported theorems, zero custom framework dependencies), built on Lean v4.36.0's core `lake comparator` referee workflow.

Each challenge pairs an exact printed scope-boundary witness with its positive companion theorem (or sharp structural boundary):

| # | Directory | Exact Witness / Obstruction | Positive Companion / Sharpness Theorem |
| :-: | :--- | :--- | :--- |
| 1 | `TRPO/` | 3-state rational `W1` (`123/1666 > 3/56`, certify-but-degrade `423/392 > 15/14 > 18/17`) | 4-state `W2` sharpness of arXiv v5 constant `4` (composed directly on `W2`) + Alg. 1 KL bound via algebraic substitution from v5 Thm 1 + sharp Pinsker |
| 2 | `CQL/` | 1-state bias-free `W1` (`f(π) = -1/8`, `E[Qhat^1] = 1/2 + α/8 > 1/4` `∀ α ≥ 0`, plus realizable `r = φ1` with `P_Φ r = r` & `E[Qhat^1] = E[r] + α/8 > E[r]` `∀ α > 0`) | General `Fin n` linear-MDP PSD identity + 1-step `d^β`-aggregate Bellman-target lower bound when `1 ∈ span(Φ)` (not per-state or multi-step infinite-horizon) |
| 3 | `Retrace/` | Invariant polygon `P` under step `(7/32 · α, α)` (`Q.1 ≥ Q.2`) / `(α, α)` (`Q.1 < Q.2`), `(4,4)` Filippov balance, & `Nat.rec` trajectory non-convergence (`dist ≥ 783/160` `∀ k`) | General `Fin S × Fin A` common-effective-step affine commutation restoring `(u.k+1)` |
| 4 | `C51/` | 2-point `W_2` witnesses refuting Lemma 1 (`√2 > 1 + 0`, and even in `W_2^2`, `2 > 1 + 0`) & Lemma 7 (`√2 > 1`) | General finite `W_p^p` mixture-convexity repairing Lemma 7 (conditional-law mixtures) `∀ p ≥ 1` (recovering Lemma 1 verbatim at `p = 1` via `W_1(A_i U, A_i V) = w_i W_1(P_i, Q_i)`; zero-masked Lemma 1 fails at `p = 2` even in `W_2^2`) |
| 5 | `KTO/` | Exact `L_KTO(1/2) = 4/5 < 5/6 = L_KTO(1⁻)` witness (`β=2, ρ=1/5, p=2/3`, DPO reversal `(2/3)*(1/5)^2 < (1/3)*(4/5)^2`) + formal `Filter.Tendsto` `q → 1⁻` limit | Universal proof of `q* > 1/2` via mirror step, `F'(1/2) > 0`, and `Filter.Tendsto` `q → 0⁺` closure (`L_KTO(1⁻) < L_KTO(0⁺)`) |
| 6 | `OverlongMasking/` | Exact expectation-level KEEP identity `Q · J · d(log J + P_trunc)` + `D1` reversal witness | Exact `ρ = 0` restoration, DROP identity, and `log J ≤ log J + t ≤ log(J/(1-t))` |
| 7 | `GumbelMuZero/` | 2-action interior monotonicity witness (`v_π = 0`, `π = (9/10, 1/10)`, `N = (1, 9)`, `q = (0, 1)`): `v_mix = 1/11 < 9/11 = v_backup` (gap `8/11`, starving any threshold `t ∈ (1/11, 9/11)`) | Universal dominance of `v_monotone_interior = max(v_mix, v_backup)` over both `v_mix` and `v_backup`, plus universal preservation of the visited-Q lower bound `v_monotone_interior ≥ v_π` |
| 8 | `USteinRL/` | Anisotropic `Fin 2` preconditioner witness (`M = (1, 100)`, `b = (7, 1)`, `ε = ±(1, 2)`): `α*_Euc = 10/11` incurs `R_M(α*_Euc) = R_0 + 2020/11 > R_M(0) > R_0 - 22201/550 = R_M(α*_M)` (excess `123201/550`) | Universal diagonal-SPD U-Stein dominance (`R(α*) < R(0)` and `R(α*) < R(1)` with exact parabola `(B+τ)(α-α*)^2`) + finite product-measure cross-shard U-statistic exact unbiasedness (`E[⟨Δ^(1), Δ^(2)⟩_M] = ‖b‖_M^2` vs plug-in bias `+Tr(M Σ_Δ) > 0`) |
| 9 | `GradedGRPOFrobenius/` | Universal `∀ G ≥ 2` strictly antitone `ψ` (`popStdProfile`, `besselStdProfile`, `epsVarStdProfile`, `epsAddStdProfile`) Frobenius non-integrability (`ω ∧ dω > 0`) lifted onto `m ≥ 4` simplex charts via `C²` submersion / surjective linear statistics (`3 ≤ d` iff), plus non-decaying batch-mean-length curl `(len 2 - len 0)/meanLen²` | Exact asymptotic (`G → ∞`) Vandermonde curl `dω_∞ ≠ 0` iff ≥3 distinct reward levels under `√(Var+ε)`, with global Level-1 integrating factor `√(Var+ε)` (`frob3 = 0` on `Δ³`) |
| 10 | `RetraceL2Frontier/` | Primitive 2-state chain (`P = [[1/10, 9/10], [9/10, 1/10]]`, `Pc = [[0, 9/10], [0, 1/10]]`, `γ = 9/10, L = 2`, target-stationary `d = d_π = (1/2, 1/2)`) expanding in `ℓ2(d_π)` (`> 23/20`) while contracting in `ℓ∞` (`≤ 9/10`); distinct from Touati et al. (2018) linear-FA divergence | Exact finite-horizon `traceCutOp` uniform `ℓ2(d_π)` contraction iff `∑_{t=1}^L γ^{2t} < 1` (and across all horizons `L ≥ 1` iff `2 γ² ≤ 1`, i.e., `|γ| ≤ 1/√2`) |
| 11 | `UnitSphereTDSharpness/` | Exact 3-state attaining witness `PhiSharp3` proving `sup wᵀ A_0 w / ‖w‖₂² = γ²/4` is sharp (`ε = 0`) with exponential divergence for every `λ < γ²/4`, plus 1-state ridge shrinkage cliff (`≥ 9801/10201 > 96%` at `γ = 0.99`) and proximal-anchor outer divergence (`μ = λ/(λ - γ²/4) > 1`) | Finite-dimensional distribution-free upper bound `wᵀ A_λ w ≤ (γ²/4 - λ)‖w‖₂²` and homogeneous decay for `λ > γ²/4` (Gallici et al., ICLR 2025 Spotlight `2407.04811`, Lemma 3 & Thm 2 already established the `γ²/4 + O(1/√k)` infinite-width LayerNorm upper bound; this spec removes `O(1/√k)` in finite dimensions and reconciles Manek & Kolter 2022) |
| 12 | `OverlongSoftAmplification/` | Exact finite-`G` (`∀ G ≥ 2`) KEEP-in-mean sign flips (`c > p_s/p_tr`, `0 < c < p_s/p_tr`) and net `E[w_KEEP]` amplification `1 + c(1 - p_tr)/p_s` (`190/79 ≈ 2.405×` at `F3` rates; scoped to `scale_rewards="none"`, `L_cache = 0`) | Exact DROP-from-mean unbiased restoration (`E[w_DROP] = 0`, penalty-invariant conditional weights, zero failure sign flip for all `c ≥ 0`) |
| 13 | `PairwiseLOOLowerBound/` | Exact `2K - 3` deterministic adaptive query lower bound for computing exact pairwise LOO scores across `K ≥ 2` candidates via exact pairwise entry queries | Tight `2K - 3` deterministic algorithm (`< K(K-1)/2` for `K ≥ 4`) and exact 2-query uniform randomized unbiased separation (`2 < 2K - 3` for `K ≥ 3`) |
| 14 | `USteinNonUniformity/` | Concrete finite-sample non-uniformity refutation `E2_B7` (`1899/361 > 3` at `K = 2`, arbitrary-`K` refutation as `τ → 0⁺`) | Arbitrary finite-strata Cauchy–Schwarz dominance iff + `X3` instance-dependent sample-split shrinkage dominance (strictly requiring independent hold-out `Z` and `Y ≥ tMin > 0`; cites Feng 2019, Zeng `2511.03710`, Han `2602.05165`) |

## Independent Verification

From `lean/`:
```bash
# With bubblewrap sandbox (default, recommended):
for c in TRPO CQL Retrace C51 KTO OverlongMasking GumbelMuZero USteinRL \
         GradedGRPOFrobenius RetraceL2Frontier UnitSphereTDSharpness \
         OverlongSoftAmplification PairwiseLOOLowerBound USteinNonUniformity; do
  lake comparator --config "ComparatorChallenges/${c}/comparator.json" --paranoid
done

# In container environments without `bwrap` (still runs Lean kernel + all 5 paranoid external checkers):
for c in TRPO CQL Retrace C51 KTO OverlongMasking GumbelMuZero USteinRL \
         GradedGRPOFrobenius RetraceL2Frontier UnitSphereTDSharpness \
         OverlongSoftAmplification PairwiseLOOLowerBound USteinNonUniformity; do
  lake comparator --config "ComparatorChallenges/${c}/comparator.json" --paranoid --inadvisably-no-sandbox
done
```
