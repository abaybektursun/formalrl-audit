import Mathlib

namespace ComparatorChallenges.USteinNonUniformity

/-!
Multi-stratum Cauchy-Schwarz shrinkage dominance, finite-sample non-uniformity of plug-in
U-Stein shrinkage (`E2_B7`), instance-dependent sample-split finite-sample dominance (`X3`), and
genuine same-variance `i.i.d.` plug-in shrinkage non-uniformity for every `K ≥ 2`.

Audited scope and literature caveats (Feng et al. 2019; Zeng et al., arXiv:2511.03710;
Han et al., arXiv:2602.05165):
1. Sample-split requirement: finite-sample MSE identities require shrinking an independent
   hold-out base estimator (`Z` on `(Ω₂, π₂)` under product measure `pairProb`), NOT an
   in-sample shard average `X̄_K` coupled to the estimated shrinkage weight.
2. Noise-trace assumptions and same-variance resolution: `E2` (Theorem 2) treats the metric
   variance trace `τ` as known; Theorem 2(i) evaluates the matched-variance witness
   (`s2 = Var(cexX) = 3`, `K = 2`, exact `MSE = 1899/361 > 3`), whereas Theorem 2(ii) decouples
   the hold-out noise variance `s2 < 9 * (1/4)^K` from the fixed shard variance `Var(cexX) = 3`.
   Theorem 4 (`same_variance_iid_plugIn_non_uniformity`) eliminates that decoupling completely:
   for EVERY `K ≥ 2`, on the 2-point `i.i.d.` shard law `sameVarProb K` (`X ∈ {1, -(K - 1)}`
   with tail probability `q_K = 1 / (8 K^3)`), with strictly MATCHED hold-out variance
   `s2 = Var(X) = τ_K = K^2 q_K (1 - q_K) > 0`, BOTH sample-mean-squared (`bHatMeanSq`) and
   unbiased cross-shard U-statistic (`bHatUStat`) plug-in shrinkage incur strictly worse MSE
   than the unshrunk hold-out baseline `τ_K`. `X3` (Theorem 3) allows an estimated noise trace
   via single-observation unbiased samples `Y` satisfying `E[Y] = τ` and a strict pointwise floor
   `Y ≥ tMin > 0`.
3. Consistency of non-uniformity and instance-dependent dominance: Theorems 2 and 4 refute any
   uniform finite shard count `K ≥ 2` valid across all `i.i.d.` laws `(B > 0, τ > 0)` (even
   with strictly matched `s2 = Var(X)`), while `X3` (Theorem 3) shows that every fixed instance
   `(B > 0, τ > 0)` admits strict sample-split MSE dominance over both unshrunk and zero
   baselines once `n` exceeds the explicit instance-dependent threshold
   `sampleThreshold B τ tMin Var(X) Var(Y)`.
4. Formal-to-deployed scope gap: `X3` (Theorem 3) formalizes shrinking an unbiased hold-out
   estimator `Z` toward `0` (equivalently, toward a zero-variance / orthogonal-innovation baseline
   with zero cross-covariance), whereas deployed `U-Stein RL v2` blends correlated estimators with
   estimated cross-covariance `C = Cov(r, d)`, temporal EMA smoothing, and `z`-score gates.
-/

/-- Finite probability mass function predicate on a finite sample space `Ω`. -/
def IsProb {Ω : Type} [Fintype Ω] (π : Ω → ℝ) : Prop :=
  (∀ ω : Ω, 0 ≤ π ω) ∧ (∑ ω : Ω, π ω = 1)

/-- `K`-fold i.i.d. product probability mass on `Fin K → Ω`. -/
def prodProb {Ω : Type} [Fintype Ω] {K : ℕ} (π : Ω → ℝ) (ωs : Fin K → Ω) : ℝ :=
  ∏ a : Fin K, π (ωs a)

/-- Product probability mass of two independent experiments `(Ω₁, π₁)` and `(Ω₂, π₂)`. -/
def pairProb {Ω₁ Ω₂ : Type} (π₁ : Ω₁ → ℝ) (π₂ : Ω₂ → ℝ) (p : Ω₁ × Ω₂) : ℝ :=
  π₁ p.1 * π₂ p.2

/-- Diagonal metric inner product `⟨u, v⟩_M = ∑_i M_i u_i v_i`. -/
def metricInner {d : ℕ} (M u v : Fin d → ℝ) : ℝ :=
  ∑ i : Fin d, M i * u i * v i

/-- Diagonal metric squared norm `‖u‖_M² = ⟨u, u⟩_M`. -/
def metricNormSq {d : ℕ} (M u : Fin d → ℝ) : ℝ :=
  metricInner M u u

/-- Expectation vector `b_i = ∑_ω π(ω) X(ω)_i`. -/
def meanVec {Ω : Type} [Fintype Ω] {d : ℕ} (π : Ω → ℝ) (X : Ω → Fin d → ℝ) (i : Fin d) : ℝ :=
  ∑ ω : Ω, π ω * X ω i

/-- Covariance matrix `Σ_{ij} = ∑_ω π(ω) (X(ω)_i - b_i) (X(ω)_j - b_j)`. -/
def covMat {Ω : Type} [Fintype Ω] {d : ℕ} (π : Ω → ℝ) (X : Ω → Fin d → ℝ) (i j : Fin d) : ℝ :=
  ∑ ω : Ω, π ω * (X ω i - meanVec π X i) * (X ω j - meanVec π X j)

/-- Metric noise variance trace `τ = ∑_i M_i s2_i`. -/
def noiseLevel {d : ℕ} (M s2 : Fin d → ℝ) : ℝ :=
  ∑ i : Fin d, M i * s2 i

/-- Metric mean squared error `E[‖est - b‖_M²]` on `(Ω, π)`. -/
def metricMSE {Ω : Type} [Fintype Ω] {d : ℕ} (π : Ω → ℝ) (M b : Fin d → ℝ)
    (est : Ω → Fin d → ℝ) : ℝ :=
  ∑ ω : Ω, π ω * metricNormSq M (fun i => est ω i - b i)

/-- Scalar quadratic shrinkage risk `R(α) = (1 - α)² B + α² τ`. -/
def quadRisk (B τ α : ℝ) : ℝ :=
  (1 - α) ^ 2 * B + α ^ 2 * τ

/-- Positive-part empirical shrinkage weight `α₊(u, t) = max(0, u) / (max(0, u) + t)`. -/
noncomputable def posShrink (u t : ℝ) : ℝ :=
  max 0 u / (max 0 u + t)

/-- Per-stratum oracle shrinkage weight `α_s = B_s / (B_s + τ_s)`. -/
noncomputable def optWeight {ι : Type} (B τ : ι → ℝ) (s : ι) : ℝ :=
  B s / (B s + τ s)

/-- Total multi-stratum risk with per-stratum weights `a : ι → ℝ`. -/
def perStratumRisk {ι : Type} [Fintype ι] (B τ a : ι → ℝ) : ℝ :=
  ∑ s : ι, quadRisk (B s) (τ s) (a s)

/-- Total multi-stratum risk with a single shared scalar weight `α`. -/
def sharedRisk {ι : Type} [Fintype ι] (B τ : ι → ℝ) (α : ℝ) : ℝ :=
  ∑ s : ι, quadRisk (B s) (τ s) α

/-- Optimal shared scalar weight `α_g = (∑ B_s) / (∑ (B_s + τ_s))`. -/
noncomputable def sharedOptWeight {ι : Type} [Fintype ι] (B τ : ι → ℝ) : ℝ :=
  (∑ s : ι, B s) / (∑ s : ι, (B s + τ s))

/-- Risk gap between optimal shared shrinkage and optimal per-stratum shrinkage. -/
noncomputable def riskGap {ι : Type} [Fintype ι] (B τ : ι → ℝ) : ℝ :=
  sharedRisk B τ (sharedOptWeight B τ) - perStratumRisk B τ (optWeight B τ)

/-- Cross-shard preconditioned U-statistic `U_K = (K(K - 1))⁻¹ ∑_{a ≠ c} ⟨X_a, X_c⟩_M`. -/
noncomputable def uStat {Ω : Type} {d K : ℕ} (M : Fin d → ℝ) (X : Ω → Fin d → ℝ)
    (ωs : Fin K → Ω) : ℝ :=
  (∑ a : Fin K, ∑ c ∈ Finset.univ.erase a, metricInner M (X (ωs a)) (X (ωs c))) /
    ((K : ℝ) * ((K : ℝ) - 1))

/-- Known-`τ` positive-part plug-in weight `α̂₊ = (U_K)₊ / ((U_K)₊ + τ)`. -/
noncomputable def uStatWeight {Ω : Type} {d K : ℕ} (M s2 : Fin d → ℝ) (X : Ω → Fin d → ℝ)
    (ωs : Fin K → Ω) : ℝ :=
  posShrink (uStat M X ωs) (noiseLevel M s2)

/-- Expected quadratic risk of the `K`-shard known-`τ` plug-in weight `α̂₊`. -/
noncomputable def plugInRisk {Ω : Type} [Fintype Ω] {d : ℕ} (π : Ω → ℝ) (X : Ω → Fin d → ℝ)
    (M s2 : Fin d → ℝ) (K : ℕ) : ℝ :=
  ∑ ωs : Fin K → Ω, prodProb π ωs *
    quadRisk (metricNormSq M (meanVec π X)) (noiseLevel M s2) (uStatWeight M s2 X ωs)

/-- `E2_B7` counterexample distribution on `Fin 2`: probabilities `(1/4, 3/4)`. -/
noncomputable def cexProb : Fin 2 → ℝ :=
  ![1 / 4, 3 / 4]

/-- `E2_B7` counterexample 1D shards: `X = 0` w.p. `1/4`, `X = 4` w.p. `3/4` (`b = 3, τ = 3`). -/
def cexX : Fin 2 → Fin 1 → ℝ :=
  fun ω _ => if ω = 0 then 0 else 4

/-- `E2_B7` 1D Euclidean metric `M = (1)`. -/
def cexM : Fin 1 → ℝ :=
  fun _ => 1

/-- Sample mean `(∑_{i < n} X(ω_i)) / n` over `n` i.i.d. draws. -/
noncomputable def sampleMean {Ω : Type} (X : Ω → ℝ) (n : ℕ) (ω : Fin n → Ω) : ℝ :=
  (∑ i : Fin n, X (ω i)) / (n : ℝ)

/-- Explicit `X3` instance-dependent sample-size threshold
    `⌊(τ V_U + B V_τ) (B + τ) / (tMin² (min B τ)²)⌋₊ + 1`. -/
noncomputable def sampleThreshold (B τ tMin V_U V_tau : ℝ) : ℕ :=
  ⌊(τ * V_U + B * V_tau) * (B + τ) / (tMin ^ 2 * (min B τ) ^ 2)⌋₊ + 1

/-- Tail probability `q_K = 1 / (8 K^3)` for the `K`-shard same-variance `i.i.d.` witness. -/
noncomputable def sameVarTailProb (K : ℕ) : ℝ :=
  1 / (8 * (K : ℝ) ^ 3)

/-- Single-shard 2-point `i.i.d.` law on `Bool`: `1 - q_K` at `false`, `q_K` at `true`. -/
noncomputable def sameVarProb (K : ℕ) : Bool → ℝ :=
  fun b => if b then sameVarTailProb K else 1 - sameVarTailProb K

/-- Single-shard scalar witness `X ∈ {1, -(K - 1)}` (`false ↦ 1`, `true ↦ -(K - 1)`). -/
def sameVarVal (K : ℕ) : Bool → ℝ :=
  fun b => if b then -((K : ℝ) - 1) else 1

/-- 1D vector-valued shard `sameVarX K : Bool → Fin 1 → ℝ` matching `cexM`. -/
def sameVarX (K : ℕ) : Bool → Fin 1 → ℝ :=
  fun b _ => sameVarVal K b

/-- Exact single-shard mean `μ_K = 1 - K q_K`. -/
noncomputable def sameVarMean (K : ℕ) : ℝ :=
  1 - (K : ℝ) * sameVarTailProb K

/-- Exact squared signal `B_K = μ_K^2 = (1 - K q_K)^2`. -/
noncomputable def sameVarB (K : ℕ) : ℝ :=
  (sameVarMean K) ^ 2

/-- Exact matched single-shard variance `τ_K = Var(X) = K^2 q_K (1 - q_K)`. -/
noncomputable def sameVarTau (K : ℕ) : ℝ :=
  (K : ℝ) ^ 2 * sameVarTailProb K * (1 - sameVarTailProb K)

/-- Sample-mean-squared signal-energy estimator `X̄_K^2` on `K` `i.i.d.` shards `ω : Fin K → Bool`. -/
noncomputable def bHatMeanSq (K : ℕ) (ω : Fin K → Bool) : ℝ :=
  (sampleMean (sameVarVal K) K ω) ^ 2

/-- Unbiased cross-shard U-statistic signal-energy estimator
    `U_K = ((∑ X_i)^2 - ∑ X_i^2) / (K (K - 1))` on `K` `i.i.d.` shards `ω : Fin K → Bool`. -/
noncomputable def bHatUStat (K : ℕ) (ω : Fin K → Bool) : ℝ :=
  ((∑ i : Fin K, sameVarVal K (ω i)) ^ 2 - ∑ i : Fin K, (sameVarVal K (ω i)) ^ 2) /
    ((K : ℝ) * ((K : ℝ) - 1))

/-- Exact `K`-fold `i.i.d.` expected risk of matched-variance sample-mean-squared plug-in shrinkage. -/
noncomputable def expectedPlugInRiskMeanSq (K : ℕ) : ℝ :=
  ∑ ω : Fin K → Bool, prodProb (sameVarProb K) ω *
    quadRisk (sameVarB K) (sameVarTau K) (posShrink (bHatMeanSq K ω) (sameVarTau K))

/-- Exact `K`-fold `i.i.d.` expected risk of matched-variance cross-shard U-statistic plug-in shrinkage. -/
noncomputable def expectedPlugInRiskUStat (K : ℕ) : ℝ :=
  ∑ ω : Fin K → Bool, prodProb (sameVarProb K) ω *
    quadRisk (sameVarB K) (sameVarTau K) (posShrink (bHatUStat K ω) (sameVarTau K))

/-- 1. Arbitrary nonempty finite-strata Cauchy-Schwarz dominance biconditional (`E2` Part A):
    for any nonempty finite stratum index type `ι` with `B_s ≥ 0` and `τ_s > 0`:
    (i) `riskGap B τ` admits the exact Lagrange double-sum, Engel/Cauchy-Schwarz defect, and
        weighted-variance representations;
    (ii) per-stratum optimal shrinkage is never worse than any shared weight `α ∈ ℝ`;
    (iii) per-stratum optimal shrinkage strictly dominates EVERY shared weight `α ∈ ℝ` if and
          only if at least two strata have distinct optimal shrinkage weights
          `optWeight B τ s ≠ optWeight B τ t` (equivalently, `B` is not proportional to `τ`). -/
theorem multi_stratum_cauchy_schwarz_dominance_iff {ι : Type} [Fintype ι] [Nonempty ι]
    (B τ : ι → ℝ) (hB : ∀ s : ι, 0 ≤ B s) (hτ : ∀ s : ι, 0 < τ s) :
    riskGap B τ =
      (1 / (2 * ∑ s : ι, (B s + τ s))) *
        ∑ s : ι, ∑ t : ι, (B s * τ t - B t * τ s) ^ 2 / ((B s + τ s) * (B t + τ t)) ∧
    riskGap B τ =
      ∑ s : ι, (B s) ^ 2 / (B s + τ s) - (∑ s : ι, B s) ^ 2 / (∑ s : ι, (B s + τ s)) ∧
    riskGap B τ =
      ∑ s : ι, (B s + τ s) * (sharedOptWeight B τ - optWeight B τ s) ^ 2 ∧
    (∀ α : ℝ, perStratumRisk B τ (optWeight B τ) ≤ sharedRisk B τ α) ∧
    ((∀ α : ℝ, perStratumRisk B τ (optWeight B τ) < sharedRisk B τ α) ↔
      ∃ s t : ι, optWeight B τ s ≠ optWeight B τ t) ∧
    ((∀ α : ℝ, perStratumRisk B τ (optWeight B τ) < sharedRisk B τ α) ↔
      ¬ ∃ c : ℝ, ∀ s : ι, B s = c * τ s) := by
  sorry

/-- 2. `E2_B7` exact finite-sample non-uniformity refutation (`1899 / 361 > 3`):
    on the 1D witness `X ∈ {0, 4}` with probabilities `(1/4, 3/4)` (`M = 1`, `b = 3`, `B = 9`,
    `Var(cexX) = 3`), even with EXACT known `τ` and an independent hold-out shard:
    (i) at matched hold-out variance `s2 = Var(cexX) = 3` (`Y ~ X`), the unshrunk hold-out baseline
        achieves `MSE = 3`, whereas the `K = 2` cross-shard positive-part U-statistic plug-in
        estimator `α̂₊(X₁, X₂) • Y` incurs exact `MSE = 1899 / 361 > 3` (strictly worse than unshrunk!);
    (ii) for EVERY finite shard count `K ≥ 2` and positive DECOUPLED hold-out noise variance
         `s2 > 0` (keeping the weight-estimation shard variance fixed at `Var(cexX) = 3` while
         taking hold-out `τ = s2 < 9 * (1 / 4) ^ K`), the plug-in risk strictly exceeds unshrunk
         risk `τ`, refuting any uniform finite shard count `K ≥ 2` valid across all `(B, τ > 0)`
         as decoupled `τ → 0+`. -/
theorem e2_b7_finite_sample_nonuniformity_refutation :
    IsProb cexProb ∧
    meanVec cexProb cexX = (fun _ => 3) ∧
    metricNormSq cexM (meanVec cexProb cexX) = 9 ∧
    noiseLevel cexM (fun i => covMat cexProb cexX i i) = 3 ∧
    metricMSE cexProb cexM (meanVec cexProb cexX) cexX = 3 ∧
    metricMSE (pairProb (prodProb (K := 2) cexProb) cexProb) cexM (meanVec cexProb cexX)
      (fun (p : (Fin 2 → Fin 2) × Fin 2) i =>
        uStatWeight cexM (fun i => covMat cexProb cexX i i) cexX p.1 * cexX p.2 i) =
      1899 / 361 ∧
    (3 : ℝ) < 1899 / 361 ∧
    metricMSE cexProb cexM (meanVec cexProb cexX) cexX <
      metricMSE (pairProb (prodProb (K := 2) cexProb) cexProb) cexM (meanVec cexProb cexX)
        (fun (p : (Fin 2 → Fin 2) × Fin 2) i =>
          uStatWeight cexM (fun i => covMat cexProb cexX i i) cexX p.1 * cexX p.2 i) ∧
    (∀ (K : ℕ), 2 ≤ K → ∀ (s2 : Fin 1 → ℝ), (∀ i, 0 < s2 i) →
      noiseLevel cexM s2 < 9 * (1 / 4 : ℝ) ^ K →
      noiseLevel cexM s2 < plugInRisk cexProb cexX cexM s2 K) := by
  sorry

/-- 3. `X3` instance-dependent sample-split shrinkage dominance:
    let `Z` be an independent hold-out base estimator on `(Ω₂, π₂)` with mean `b`, squared norm
    `B = ‖b‖_M² > 0`, and variance trace `τ = ∑_i M_i Var(Z_i) > 0`. Given single-observation
    unbiased estimators `X` of `B` (`E[X] = B`) and `Y` of `τ` (`E[Y] = τ`) on `(Ω, p)` with
    pointwise floor `Y ≥ tMin > 0`, for EVERY sample size
    `n ≥ sampleThreshold B τ tMin Var(X) Var(Y)`, the sample-split positive-part estimator
    `posShrink (sampleMean X n) (sampleMean Y n) • Z` strictly improves metric MSE over BOTH
    the unshrunk baseline `Z` (`MSE = τ`) and the zero baseline (`MSE = B`).
    Scope note: formalizes shrinking an unbiased estimator toward `0` (orthogonal-innovation /
    zero-variance target), whereas deployed `U-Stein RL v2` adds estimated cross-covariance
    `C = Cov(r, d)`, temporal EMA, and `z`-gates. -/
theorem x3_sample_split_instance_dependent_dominance
    {Ω Ω₂ : Type} [Fintype Ω] [Fintype Ω₂] {d : ℕ}
    (p : Ω → ℝ) (X Y : Ω → ℝ)
    (π₂ : Ω₂ → ℝ) (Z : Ω₂ → Fin d → ℝ) (M : Fin d → ℝ)
    (tMin : ℝ) (n : ℕ)
    (hp : IsProb p) (hπ₂ : IsProb π₂)
    (htMin : 0 < tMin)
    (hB : 0 < metricNormSq M (meanVec π₂ Z))
    (hτ : 0 < noiseLevel M (fun i => covMat π₂ Z i i))
    (hX : ∑ x : Ω, p x * X x = metricNormSq M (meanVec π₂ Z))
    (hY : ∑ x : Ω, p x * Y x = noiseLevel M (fun i => covMat π₂ Z i i))
    (hfloor : ∀ x : Ω, tMin ≤ Y x)
    (hn : sampleThreshold (metricNormSq M (meanVec π₂ Z))
      (noiseLevel M (fun i => covMat π₂ Z i i)) tMin
      (∑ x : Ω, p x * (X x - metricNormSq M (meanVec π₂ Z)) ^ 2)
      (∑ x : Ω, p x * (Y x - noiseLevel M (fun i => covMat π₂ Z i i)) ^ 2) ≤ n) :
    let b := meanVec π₂ Z
    let B := metricNormSq M b
    let τ := noiseLevel M (fun i => covMat π₂ Z i i)
    let est : (Fin n → Ω) × Ω₂ → Fin d → ℝ :=
      fun q i => posShrink (sampleMean X n q.1) (sampleMean Y n q.1) * Z q.2 i
    metricMSE π₂ M b Z = τ ∧
    metricMSE π₂ M b (fun _ _ => 0) = B ∧
    metricMSE (pairProb (prodProb p) π₂) M b est =
      ∑ ω : Fin n → Ω,
        prodProb p ω * quadRisk B τ (posShrink (sampleMean X n ω) (sampleMean Y n ω)) ∧
    metricMSE (pairProb (prodProb p) π₂) M b est < min B τ ∧
    metricMSE (pairProb (prodProb p) π₂) M b est < metricMSE π₂ M b Z ∧
    metricMSE (pairProb (prodProb p) π₂) M b est < metricMSE π₂ M b (fun _ _ => 0) := by
  sorry

/-- 4. Genuine same-variance `i.i.d.` plug-in shrinkage non-uniformity (`∀ K ≥ 2`, zero decoupling):
    for EVERY finite shard count `K ≥ 2`, on the 2-point `i.i.d.` shard law `sameVarProb K`
    (`X = 1` w.p. `1 - q_K`, `X = -(K - 1)` w.p. `q_K`, where `q_K = 1 / (8 K^3)`):
    - exact mean `μ_K = 1 - K q_K > 0`, squared signal `B_K = μ_K^2`, and single-shard variance
      `τ_K = Var(X) = K^2 q_K (1 - q_K) > 0`;
    - the independent hold-out shard `Y ~ sameVarX K` has the EXACT SAME distribution and variance
      `s2 = τ_K` as the `K` weight-estimation shards (strictly matched same-variance `i.i.d.`,
      ZERO decoupling);
    - `bHatUStat K` agrees pointwise with `uStat cexM (sameVarX K)` and is strictly unbiased for
      `B_K` under `prodProb (sameVarProb K)`;
    - BOTH standard plug-in signal-energy estimators — sample-mean squared `bHatMeanSq K` AND
      unbiased cross-shard U-statistic `bHatUStat K` (equivalently `plugInRisk` with matched
      `s2 = Var(sameVarX K)`) — incur strictly worse expected MSE than the unshrunk hold-out
      baseline `τ_K`:
      `τ_K < expectedPlugInRiskMeanSq K` and `τ_K < expectedPlugInRiskUStat K`. -/
theorem same_variance_iid_plugIn_non_uniformity (K : ℕ) (hK : 2 ≤ K) :
    IsProb (sameVarProb K) ∧
    meanVec (sameVarProb K) (sameVarX K) = (fun _ => sameVarMean K) ∧
    0 < sameVarMean K ∧
    metricNormSq cexM (meanVec (sameVarProb K) (sameVarX K)) = sameVarB K ∧
    noiseLevel cexM (fun i => covMat (sameVarProb K) (sameVarX K) i i) = sameVarTau K ∧
    0 < sameVarTau K ∧
    metricMSE (sameVarProb K) cexM (meanVec (sameVarProb K) (sameVarX K)) (sameVarX K) =
      sameVarTau K ∧
    (∀ ω : Fin K → Bool, bHatUStat K ω = uStat cexM (sameVarX K) ω) ∧
    (∑ ω : Fin K → Bool, prodProb (sameVarProb K) ω * bHatUStat K ω = sameVarB K) ∧
    expectedPlugInRiskMeanSq K =
      metricMSE (pairProb (prodProb (K := K) (sameVarProb K)) (sameVarProb K)) cexM
        (meanVec (sameVarProb K) (sameVarX K))
        (fun (p : (Fin K → Bool) × Bool) i =>
          posShrink (bHatMeanSq K p.1)
            (noiseLevel cexM (fun j => covMat (sameVarProb K) (sameVarX K) j j)) *
            sameVarX K p.2 i) ∧
    expectedPlugInRiskUStat K =
      plugInRisk (sameVarProb K) (sameVarX K) cexM
        (fun j => covMat (sameVarProb K) (sameVarX K) j j) K ∧
    expectedPlugInRiskUStat K =
      metricMSE (pairProb (prodProb (K := K) (sameVarProb K)) (sameVarProb K)) cexM
        (meanVec (sameVarProb K) (sameVarX K))
        (fun (p : (Fin K → Bool) × Bool) i =>
          uStatWeight cexM (fun j => covMat (sameVarProb K) (sameVarX K) j j)
            (sameVarX K) p.1 * sameVarX K p.2 i) ∧
    sameVarTau K < expectedPlugInRiskMeanSq K ∧
    sameVarTau K < expectedPlugInRiskUStat K := by
  sorry

end ComparatorChallenges.USteinNonUniformity
