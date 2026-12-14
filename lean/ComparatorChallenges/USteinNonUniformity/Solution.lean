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

/-! ### Private helper lemmas (quadratic risk, multi-stratum identities, sample-split MSE, `X3` excess bound) -/

private lemma quadRisk_sub_opt (B τ α : ℝ) (h : B + τ ≠ 0) :
    quadRisk B τ α - quadRisk B τ (B / (B + τ)) = (B + τ) * (α - B / (B + τ)) ^ 2 := by
  unfold quadRisk
  field_simp [h]
  ring

private lemma quadRisk_opt (B τ : ℝ) (h : B + τ ≠ 0) :
    quadRisk B τ (B / (B + τ)) = B * τ / (B + τ) := by
  unfold quadRisk
  field_simp [h]
  ring

private lemma quadRisk_nonneg (B τ α : ℝ) (hB : 0 ≤ B) (hτ : 0 ≤ τ) : 0 ≤ quadRisk B τ α := by
  unfold quadRisk
  exact add_nonneg (mul_nonneg (sq_nonneg _) hB) (mul_nonneg (sq_nonneg _) hτ)

private lemma weighted_variance_identity {ι : Type} [Fintype ι] (n x : ι → ℝ) :
    ∑ s : ι, ∑ t : ι, n s * n t * (x s - x t) ^ 2 =
      2 * ((∑ s : ι, n s) * (∑ s : ι, n s * x s ^ 2) - (∑ s : ι, n s * x s) ^ 2) := by
  have h : ∀ s t : ι, n s * n t * (x s - x t) ^ 2 =
      (n s * x s ^ 2) * n t - 2 * ((n s * x s) * (n t * x t)) + n s * (n t * x t ^ 2) := by
    intro s t; ring
  simp only [h, Finset.sum_add_distrib, Finset.sum_sub_distrib, ← Finset.mul_sum, ← Finset.sum_mul]
  ring

private lemma perStratumRisk_sub_opt {ι : Type} [Fintype ι] (B τ a : ι → ℝ)
    (hn : ∀ s : ι, B s + τ s ≠ 0) :
    perStratumRisk B τ a - perStratumRisk B τ (optWeight B τ) =
      ∑ s : ι, (B s + τ s) * (a s - optWeight B τ s) ^ 2 := by
  unfold perStratumRisk
  rw [← Finset.sum_sub_distrib]
  exact Finset.sum_congr rfl fun s _ => quadRisk_sub_opt (B s) (τ s) (a s) (hn s)

private lemma sharedRisk_sub_sharedOpt {ι : Type} [Fintype ι] (B τ : ι → ℝ)
    (hN : ∑ s : ι, (B s + τ s) ≠ 0) (α : ℝ) :
    sharedRisk B τ α - sharedRisk B τ (sharedOptWeight B τ) =
      (∑ s : ι, (B s + τ s)) * (α - sharedOptWeight B τ) ^ 2 := by
  have hpool : ∀ β : ℝ, sharedRisk B τ β = quadRisk (∑ s : ι, B s) (∑ s : ι, τ s) β := by
    intro β
    unfold sharedRisk quadRisk
    rw [Finset.sum_add_distrib, ← Finset.mul_sum, ← Finset.mul_sum]
  have hsum : ∑ s : ι, (B s + τ s) = (∑ s : ι, B s) + ∑ s : ι, τ s := Finset.sum_add_distrib
  rw [hpool α, hpool (sharedOptWeight B τ)]
  unfold sharedOptWeight
  rw [hsum] at hN ⊢
  exact quadRisk_sub_opt _ _ α hN

private lemma metricMSE_scaled {Ω : Type} [Fintype Ω] {d : ℕ} (π : Ω → ℝ)
    (hπ : ∑ ω : Ω, π ω = 1) (Z : Ω → Fin d → ℝ) (M : Fin d → ℝ) (α : ℝ) :
    metricMSE π M (meanVec π Z) (fun ω i => α * Z ω i) =
      quadRisk (metricNormSq M (meanVec π Z)) (noiseLevel M (fun i => covMat π Z i i)) α := by
  have hcent : ∀ i : Fin d, ∑ ω : Ω, π ω * (Z ω i - meanVec π Z i) = 0 := by
    intro i
    simp only [mul_sub, Finset.sum_sub_distrib, ← Finset.sum_mul, hπ]
    unfold meanVec
    ring
  unfold metricMSE quadRisk metricNormSq metricInner noiseLevel
  simp only [Finset.mul_sum]
  rw [Finset.sum_comm, ← Finset.sum_add_distrib]
  refine Finset.sum_congr rfl fun i _ => ?_
  have h1 : ∀ ω : Ω,
      π ω * (M i * (α * Z ω i - meanVec π Z i) * (α * Z ω i - meanVec π Z i)) =
        M i * α ^ 2 * (π ω * (Z ω i - meanVec π Z i) * (Z ω i - meanVec π Z i)) -
          2 * α * (1 - α) * M i * meanVec π Z i * (π ω * (Z ω i - meanVec π Z i)) +
          M i * (1 - α) ^ 2 * (meanVec π Z i) ^ 2 * π ω := by
    intro ω; ring
  simp only [h1]
  rw [Finset.sum_add_distrib, Finset.sum_sub_distrib, ← Finset.mul_sum, ← Finset.mul_sum,
    ← Finset.mul_sum, hcent i, hπ]
  unfold covMat
  ring

private lemma sampleSplit_mse {Ω₁ Ω₂ : Type} [Fintype Ω₁] [Fintype Ω₂] {d : ℕ}
    (ρ : Ω₁ → ℝ) (π₂ : Ω₂ → ℝ) (hπ₂ : ∑ ω : Ω₂, π₂ ω = 1) (Z : Ω₂ → Fin d → ℝ)
    (M : Fin d → ℝ) (w : Ω₁ → ℝ) :
    metricMSE (pairProb ρ π₂) M (meanVec π₂ Z) (fun p i => w p.1 * Z p.2 i) =
      ∑ ω₁ : Ω₁, ρ ω₁ *
        quadRisk (metricNormSq M (meanVec π₂ Z)) (noiseLevel M (fun i => covMat π₂ Z i i)) (w ω₁) := by
  simp only [← metricMSE_scaled π₂ hπ₂ Z M]
  unfold metricMSE pairProb
  rw [Fintype.sum_prod_type]
  refine Finset.sum_congr rfl fun ω₁ _ => ?_
  rw [Finset.mul_sum]
  exact Finset.sum_congr rfl fun ω₂ _ => mul_assoc _ _ _

private lemma sum_fin_succ_pi {Ω : Type} [Fintype Ω] (n : ℕ) (F : (Fin (n + 1) → Ω) → ℝ) :
    ∑ ω : Fin (n + 1) → Ω, F ω = ∑ x : Ω, ∑ ω' : Fin n → Ω, F (Fin.cons x ω') := by
  rw [← Fintype.sum_prod_type']
  exact (Fintype.sum_equiv (Fin.consEquiv (fun _ => Ω)) _ _ (fun _ => rfl)).symm

private lemma iid_sum_sq {Ω : Type} [Fintype Ω] (p Z : Ω → ℝ) (hp : ∑ x, p x = 1)
    (hZ : ∑ x, p x * Z x = 0) (n : ℕ) :
    (∑ ω : Fin n → Ω, ∏ i, p (ω i)) = 1 ∧
    (∑ ω : Fin n → Ω, (∏ i, p (ω i)) * (∑ i, Z (ω i)) ^ 2) = n * ∑ x, p x * (Z x) ^ 2 := by
  induction n with
  | zero => simp
  | succ n ih =>
    obtain ⟨ih1, ih2⟩ := ih
    constructor
    · rw [sum_fin_succ_pi]
      simp only [Fin.prod_univ_succ, Fin.cons_zero, Fin.cons_succ]
      simp only [← Finset.mul_sum, ih1, mul_one, hp]
    · rw [sum_fin_succ_pi]
      simp only [Fin.prod_univ_succ, Fin.sum_univ_succ, Fin.cons_zero, Fin.cons_succ]
      have expand : ∀ (x : Ω) (ω' : Fin n → Ω),
          (p x * ∏ i, p (ω' i)) * (Z x + ∑ i, Z (ω' i)) ^ 2 =
            (p x * Z x ^ 2) * (∏ i, p (ω' i)) +
              2 * (p x * Z x) * ((∏ i, p (ω' i)) * ∑ i, Z (ω' i)) +
              p x * ((∏ i, p (ω' i)) * (∑ i, Z (ω' i)) ^ 2) := by
        intro x ω'; ring
      simp only [expand, Finset.sum_add_distrib, ← Finset.mul_sum, ← Finset.sum_mul, ih1, ih2,
        hZ, hp]
      push_cast
      ring

private lemma isProb_prodProb {Ω : Type} [Fintype Ω] {K : ℕ} (π : Ω → ℝ) (hπ : IsProb π) :
    IsProb (prodProb (K := K) π) := by
  refine ⟨fun ωs => Finset.prod_nonneg fun a _ => hπ.1 (ωs a), ?_⟩
  exact (iid_sum_sq π (fun _ => 0) hπ.2 (by simp) K).1

private lemma posShrink_sq_sensitivity (B τ u t : ℝ) (hB : 0 ≤ B) (hτ : 0 < τ) (ht : 0 < t) :
    (B + τ) * (posShrink u t - B / (B + τ)) ^ 2 ≤
      (τ * (u - B) ^ 2 + B * (t - τ) ^ 2) / t ^ 2 := by
  set p := max 0 u
  have hp : 0 ≤ p := le_max_left 0 u
  have hpt : p + t ≠ 0 := by positivity
  have hBt : B + τ ≠ 0 := by positivity
  have hslack : (τ * (p - B) ^ 2 + B * (t - τ) ^ 2) / (p + t) ^ 2 -
      (B + τ) * (p / (p + t) - B / (B + τ)) ^ 2 =
      B * τ * (B + τ - t - p) ^ 2 / ((B + τ) * (p + t) ^ 2) := by
    field_simp [hpt, hBt]
    ring
  have h0 : 0 ≤ B * τ * (B + τ - t - p) ^ 2 / ((B + τ) * (p + t) ^ 2) := by positivity
  have h1 : (B + τ) * (p / (p + t) - B / (B + τ)) ^ 2 ≤
      (τ * (p - B) ^ 2 + B * (t - τ) ^ 2) / (p + t) ^ 2 := by linarith
  have habs : |p - B| ≤ |u - B| := by
    have h := abs_max_sub_max_le_abs u B 0
    rwa [max_comm u 0, max_comm B 0, max_eq_right hB] at h
  have hsq : (p - B) ^ 2 ≤ (u - B) ^ 2 := sq_le_sq.mpr habs
  have hnum : τ * (p - B) ^ 2 + B * (t - τ) ^ 2 ≤ τ * (u - B) ^ 2 + B * (t - τ) ^ 2 := by
    have := mul_le_mul_of_nonneg_left hsq hτ.le
    linarith
  have hnum0 : 0 ≤ τ * (u - B) ^ 2 + B * (t - τ) ^ 2 := by positivity
  have ht2 : 0 < t ^ 2 := by positivity
  have hden : t ^ 2 ≤ (p + t) ^ 2 := by nlinarith
  unfold posShrink
  exact h1.trans (div_le_div₀ hnum0 hnum ht2 hden)

private lemma iid_sampleMean_mse {Ω : Type} [Fintype Ω] (p X : Ω → ℝ) (m : ℝ) (n : ℕ)
    (hp : IsProb p) (hX : ∑ x, p x * X x = m) (hn : 0 < n) :
    ∑ ω : Fin n → Ω, prodProb p ω * (sampleMean X n ω - m) ^ 2 =
      (∑ x, p x * (X x - m) ^ 2) / n := by
  have hn' : (n : ℝ) ≠ 0 := by exact_mod_cast hn.ne'
  have hZ : ∑ x, p x * (X x - m) = 0 := by
    simp only [mul_sub, Finset.sum_sub_distrib, ← Finset.sum_mul, hX, hp.2]
    ring
  have h2 := (iid_sum_sq p (fun x => X x - m) hp.2 hZ n).2
  have key : ∀ ω : Fin n → Ω, prodProb p ω * (sampleMean X n ω - m) ^ 2 =
      ((∏ i, p (ω i)) * (∑ i, (X (ω i) - m)) ^ 2) / (n : ℝ) ^ 2 := by
    intro ω
    unfold prodProb sampleMean
    rw [Finset.sum_sub_distrib, Finset.sum_const, Finset.card_univ, Fintype.card_fin, nsmul_eq_mul]
    field_simp [hn']
  simp only [key]
  rw [← Finset.sum_div, h2]
  field_simp [hn']

private lemma iid_expect_sum {Ω : Type} [Fintype Ω] (p f : Ω → ℝ) (hp : ∑ x, p x = 1) (n : ℕ) :
    ∑ ω : Fin n → Ω, prodProb p ω * ∑ i : Fin n, f (ω i) = n * ∑ x, p x * f x := by
  induction n with
  | zero => simp
  | succ n ih =>
    unfold prodProb at ih ⊢
    rw [sum_fin_succ_pi]
    simp only [Fin.prod_univ_succ, Fin.sum_univ_succ, Fin.cons_zero, Fin.cons_succ]
    have h1 := (iid_sum_sq p (fun _ => 0) hp (by simp) n).1
    have expand : ∀ (x : Ω) (ω' : Fin n → Ω),
        (p x * ∏ i, p (ω' i)) * (f x + ∑ i, f (ω' i)) =
          (p x * f x) * (∏ i, p (ω' i)) + p x * ((∏ i, p (ω' i)) * ∑ i, f (ω' i)) := by
      intro x ω'; ring
    simp only [expand, Finset.sum_add_distrib, ← Finset.mul_sum, ← Finset.sum_mul, h1, ih, hp]
    push_cast
    ring

private lemma sameVar_gap_ineq (k : ℝ) (hk2 : 2 ≤ k) :
    let q : ℝ := 1 / (8 * k ^ 3)
    let B : ℝ := (1 - k * q) ^ 2
    let τ : ℝ := k ^ 2 * q * (1 - q)
    τ < (1 - k * q) * (τ / (1 + τ) ^ 2) + k * q * (1 - (k - 1) * q) * B := by
  intro q B τ
  have hk_pos : 0 < k := by linarith
  have hk_sq : (4 : ℝ) ≤ k ^ 2 := by nlinarith
  have hk_cube : (8 : ℝ) ≤ k ^ 3 := by
    calc (8 : ℝ) = 2 * 4 := by norm_num
      _ ≤ k * k ^ 2 := mul_le_mul hk2 hk_sq (by norm_num) hk_pos.le
      _ = k ^ 3 := by ring
  have hq_pos : 0 < q := by unfold q; positivity
  have hq_le : q ≤ 1 / 64 := by
    unfold q
    exact div_le_div_of_nonneg_left (by norm_num) (by norm_num) (by linarith)
  have hkq_eq : k * q = 1 / (8 * k ^ 2) := by unfold q; field_simp [hk_pos.ne']
  have hk2q_eq : k ^ 2 * q = 1 / (8 * k) := by unfold q; field_simp [hk_pos.ne']
  have hkq_le : k * q ≤ 1 / 32 := by
    rw [hkq_eq]
    exact div_le_div_of_nonneg_left (by norm_num) (by norm_num) (by linarith)
  have hk2q_le : k ^ 2 * q ≤ 1 / 16 := by
    rw [hk2q_eq]
    exact div_le_div_of_nonneg_left (by norm_num) (by norm_num) (by linarith)
  have htau_pos : 0 < τ := by
    unfold τ
    have : 0 < 1 - q := by linarith
    positivity
  have htau_le : τ ≤ 1 / (8 * k) := by
    rw [← hk2q_eq]
    unfold τ
    have : 0 ≤ k ^ 2 * q := by positivity
    nlinarith
  have htau_le16 : τ ≤ 1 / 16 := by linarith
  have hden_pos : 0 < (1 + τ) ^ 2 := by positivity
  have hnum_id :
      ((1 - k * q) * (τ / (1 + τ) ^ 2) + k * q * (1 - (k - 1) * q) * B) - τ =
        (k * q * (1 - (k - 1) * q) * B * (1 + τ) ^ 2 -
          τ * (2 * τ + τ ^ 2 + k * q)) / (1 + τ) ^ 2 := by
    field_simp [hden_pos.ne']
    ring
  have hkq_half : k * q ≤ (1 / 2) * (1 / (8 * k)) := by
    rw [hkq_eq]
    have hrew : (1 / 2 : ℝ) * (1 / (8 * k)) = 1 / (16 * k) := by ring
    rw [hrew]
    exact div_le_div_of_nonneg_left (by norm_num) (by positivity) (by nlinarith)
  have htau_sq : τ ^ 2 ≤ (1 / 16) * (1 / (8 * k)) := by
    calc τ ^ 2 = τ * τ := sq τ
      _ ≤ (1 / 16) * (1 / (8 * k)) := mul_le_mul htau_le16 htau_le htau_pos.le (by norm_num)
  have hloss_fac : 2 * τ + τ ^ 2 + k * q ≤ 3 * (1 / (8 * k)) := by linarith
  have hloss : τ * (2 * τ + τ ^ 2 + k * q) ≤ 3 / (64 * k ^ 2) := by
    have h1 : τ * (2 * τ + τ ^ 2 + k * q) ≤ (1 / (8 * k)) * (3 * (1 / (8 * k))) :=
      mul_le_mul htau_le hloss_fac (by positivity) (by positivity)
    have h2 : (1 / (8 * k)) * (3 * (1 / (8 * k))) = 3 / (64 * k ^ 2) := by ring
    linarith
  have hkm1q_le : (k - 1) * q ≤ 1 / 32 := by linarith
  have h1mkm1q : 31 / 32 ≤ 1 - (k - 1) * q := by linarith
  have hB_ge : (31 / 32 : ℝ) ^ 2 ≤ B := by
    unfold B
    have h1mkq : 31 / 32 ≤ 1 - k * q := by linarith only [hkq_le]
    simpa only [sq] using mul_self_le_mul_self (by norm_num) h1mkq
  have hprod_ge : (1 / 2 : ℝ) ≤ (1 - (k - 1) * q) * B := by
    have h1 : (31 / 32 : ℝ) * (31 / 32) ^ 2 ≤ (1 - (k - 1) * q) * B :=
      mul_le_mul h1mkm1q hB_ge (by norm_num) (by linarith only [h1mkm1q])
    linarith only [h1]
  have hgain : 4 / (64 * k ^ 2) ≤ k * q * (1 - (k - 1) * q) * B := by
    have h1 : k * q * (1 / 2) ≤ k * q * ((1 - (k - 1) * q) * B) :=
      mul_le_mul_of_nonneg_left hprod_ge (by positivity)
    have h2 : k * q * (1 / 2) = 4 / (64 * k ^ 2) := by rw [hkq_eq]; ring
    linarith only [h1, h2]
  have hgain_boost : k * q * (1 - (k - 1) * q) * B ≤
      k * q * (1 - (k - 1) * q) * B * (1 + τ) ^ 2 := by
    have hsq : (1 : ℝ) ≤ (1 + τ) ^ 2 := by nlinarith only [htau_pos]
    have hnn : 0 ≤ k * q * (1 - (k - 1) * q) * B := by
      have : 0 ≤ 1 - (k - 1) * q := by linarith only [h1mkm1q]
      have : 0 ≤ B := sq_nonneg _
      positivity
    exact le_mul_of_one_le_right hnn hsq
  have hstrict_k : (3 : ℝ) / (64 * k ^ 2) < 4 / (64 * k ^ 2) :=
    div_lt_div_of_pos_right (by norm_num) (by positivity)
  have hnum_pos :
      0 < k * q * (1 - (k - 1) * q) * B * (1 + τ) ^ 2 - τ * (2 * τ + τ ^ 2 + k * q) := by
    linarith only [hloss, hgain, hgain_boost, hstrict_k]
  have hdiff_pos : 0 < ((1 - k * q) * (τ / (1 + τ) ^ 2) + k * q * (1 - (k - 1) * q) * B) - τ := by
    rw [hnum_id]
    exact div_pos hnum_pos hden_pos
  linarith only [hdiff_pos]

private lemma sameVar_plugInRisk_gt_tau (K : ℕ) (hK : 2 ≤ K) (hprob : IsProb (sameVarProb K))
    (bHat : (Fin K → Bool) → ℝ)
    (h0 : bHat (fun _ => false) = 1)
    (h1 : ∀ j : Fin K, bHat (fun i => decide (i = j)) ≤ 0) :
    sameVarTau K <
      ∑ ω : Fin K → Bool, prodProb (sameVarProb K) ω *
        quadRisk (sameVarB K) (sameVarTau K) (posShrink (bHat ω) (sameVarTau K)) := by
  have hk2 : (2 : ℝ) ≤ (K : ℝ) := by exact_mod_cast hK
  have hk_pos : (0 : ℝ) < (K : ℝ) := by linarith
  have hk_sq : (4 : ℝ) ≤ (K : ℝ) ^ 2 := by nlinarith
  have hk_cube : (8 : ℝ) ≤ (K : ℝ) ^ 3 := by
    calc (8 : ℝ) = 2 * 4 := by norm_num
      _ ≤ (K : ℝ) * (K : ℝ) ^ 2 := mul_le_mul hk2 hk_sq (by norm_num) hk_pos.le
      _ = (K : ℝ) ^ 3 := by ring
  set q := sameVarTailProb K
  set B := sameVarB K
  set τ := sameVarTau K
  have hq_pos : 0 < q := by unfold q sameVarTailProb; positivity
  have hq_le : q ≤ 1 / 64 := by
    unfold q sameVarTailProb
    exact div_le_div_of_nonneg_left (by norm_num) (by norm_num) (by linarith)
  have htau_pos : 0 < τ := by
    unfold τ sameVarTau
    have h1mq : 0 < 1 - q := by linarith
    positivity
  have hB_nn : 0 ≤ B := sq_nonneg _
  have hprod := isProb_prodProb (K := K) (sameVarProb K) hprob
  set ω0 : Fin K → Bool := fun _ => false
  set ω1 : Fin K → (Fin K → Bool) := fun j i => decide (i = j)
  set term : (Fin K → Bool) → ℝ := fun ω =>
    prodProb (sameVarProb K) ω * quadRisk B τ (posShrink (bHat ω) τ)
  have hterm_nn : ∀ ω : Fin K → Bool, 0 ≤ term ω := fun ω =>
    mul_nonneg (hprod.1 ω) (quadRisk_nonneg B τ _ hB_nn htau_pos.le)
  have hsub : term ω0 + ∑ j : Fin K, term (ω1 j) ≤ ∑ ω : Fin K → Bool, term ω := by
    have hnotin : ω0 ∉ Finset.univ.image ω1 := by
      intro hmem
      rcases Finset.mem_image.mp hmem with ⟨j, _, hj⟩
      have hval := congrArg (fun f => f j) hj
      simp [ω0, ω1] at hval
    have hinj : Function.Injective ω1 := by
      intro j1 j2 heq
      have hval := congrArg (fun f => f j1) heq
      simp [ω1] at hval
      exact hval
    have hS : ∑ ω ∈ insert ω0 (Finset.univ.image ω1), term ω =
        term ω0 + ∑ j : Fin K, term (ω1 j) := by
      rw [Finset.sum_insert hnotin, Finset.sum_image (fun a _ b _ h => hinj h)]
    rw [← hS]
    exact Finset.sum_le_sum_of_subset_of_nonneg (Finset.subset_univ _) (fun ω _ _ => hterm_nn ω)
  have hbernK : 1 - (K : ℝ) * q ≤ (1 - q) ^ K := by
    have h := one_add_mul_le_pow (a := -q) (by linarith) K
    have heq1 : 1 + (K : ℝ) * -q = 1 - (K : ℝ) * q := by ring
    have heq2 : 1 + -q = 1 - q := by ring
    rwa [heq1, heq2] at h
  have hbernKm1 : 1 - ((K : ℝ) - 1) * q ≤ (1 - q) ^ (K - 1) := by
    have h := one_add_mul_le_pow (a := -q) (by linarith) (K - 1)
    have hK1 : ((K - 1 : ℕ) : ℝ) = (K : ℝ) - 1 := by
      rw [Nat.cast_sub (by omega : 1 ≤ K), Nat.cast_one]
    have heq1 : 1 + ((K - 1 : ℕ) : ℝ) * -q = 1 - ((K : ℝ) - 1) * q := by rw [hK1]; ring
    have heq2 : 1 + -q = 1 - q := by ring
    rwa [heq1, heq2] at h
  have hterm0 : (1 - (K : ℝ) * q) * (τ / (1 + τ) ^ 2) ≤ term ω0 := by
    have hp0 : prodProb (sameVarProb K) ω0 = (1 - q) ^ K := by
      simp [prodProb, sameVarProb, ω0, q]
    have hw0 : posShrink (bHat ω0) τ = 1 / (1 + τ) := by
      rw [h0]
      unfold posShrink
      rw [max_eq_right (by norm_num : (0 : ℝ) ≤ 1)]
    have hr0 : τ / (1 + τ) ^ 2 ≤ quadRisk B τ (1 / (1 + τ)) := by
      unfold quadRisk
      have hbias : 0 ≤ (1 - 1 / (1 + τ)) ^ 2 * B := mul_nonneg (sq_nonneg _) hB_nn
      have hvar : (1 / (1 + τ)) ^ 2 * τ = τ / (1 + τ) ^ 2 := by
        have : 1 + τ ≠ 0 := by linarith
        field_simp [this]
      linarith
    have hfrac_nn : 0 ≤ τ / (1 + τ) ^ 2 := by positivity
    have hp0_nn : 0 ≤ (1 - q) ^ K := pow_nonneg (by linarith) K
    change (1 - (K : ℝ) * q) * (τ / (1 + τ) ^ 2) ≤
      prodProb (sameVarProb K) ω0 * quadRisk B τ (posShrink (bHat ω0) τ)
    rw [hp0, hw0]
    exact (mul_le_mul_of_nonneg_right hbernK hfrac_nn).trans
      (mul_le_mul_of_nonneg_left hr0 hp0_nn)
  have hterm1 : (K : ℝ) * q * (1 - ((K : ℝ) - 1) * q) * B ≤ ∑ j : Fin K, term (ω1 j) := by
    have heach : ∀ j : Fin K, term (ω1 j) = q * (1 - q) ^ (K - 1) * B := by
      intro j
      have hp1 : prodProb (sameVarProb K) (ω1 j) = q * (1 - q) ^ (K - 1) := by
        unfold prodProb
        rw [← Finset.mul_prod_erase Finset.univ (fun i => sameVarProb K (ω1 j i)) (Finset.mem_univ j)]
        have hhead : sameVarProb K (ω1 j j) = q := by simp [sameVarProb, ω1, q]
        have htail : ∏ i ∈ Finset.univ.erase j, sameVarProb K (ω1 j i) = (1 - q) ^ (K - 1) := by
          have hcongr : ∀ i ∈ Finset.univ.erase j, sameVarProb K (ω1 j i) = 1 - q := by
            intro i hi
            have hne : i ≠ j := (Finset.mem_erase.mp hi).1
            simp [sameVarProb, ω1, hne, q]
          rw [Finset.prod_congr rfl hcongr, Finset.prod_const, Finset.card_erase_of_mem (Finset.mem_univ j),
            Finset.card_univ, Fintype.card_fin]
        rw [hhead, htail]
      have hw1 : posShrink (bHat (ω1 j)) τ = 0 := by
        unfold posShrink
        rw [max_eq_left (h1 j), zero_div]
      change prodProb (sameVarProb K) (ω1 j) * quadRisk B τ (posShrink (bHat (ω1 j)) τ) = _
      rw [hp1, hw1]
      unfold quadRisk
      ring
    simp only [heach, Finset.sum_const, Finset.card_univ, Fintype.card_fin, nsmul_eq_mul]
    have hmul : (K : ℝ) * (q * (1 - q) ^ (K - 1) * B) = ((K : ℝ) * q * B) * (1 - q) ^ (K - 1) := by ring
    have hlhs : (K : ℝ) * q * (1 - ((K : ℝ) - 1) * q) * B = ((K : ℝ) * q * B) * (1 - ((K : ℝ) - 1) * q) := by ring
    rw [hmul, hlhs]
    exact mul_le_mul_of_nonneg_left hbernKm1 (by positivity)
  have hgap : τ < (1 - (K : ℝ) * q) * (τ / (1 + τ) ^ 2) + (K : ℝ) * q * (1 - ((K : ℝ) - 1) * q) * B :=
    sameVar_gap_ineq (K : ℝ) hk2
  linarith

/-! ### Main theorems -/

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
  have hn : ∀ s : ι, 0 < B s + τ s := fun s => add_pos_of_nonneg_of_pos (hB s) (hτ s)
  have hne : ∀ s : ι, B s + τ s ≠ 0 := fun s => (hn s).ne'
  have hweighted : riskGap B τ =
      ∑ s : ι, (B s + τ s) * (sharedOptWeight B τ - optWeight B τ s) ^ 2 :=
    perStratumRisk_sub_opt B τ (fun _ => sharedOptWeight B τ) hne
  have hengel : riskGap B τ =
      ∑ s : ι, (B s) ^ 2 / (B s + τ s) - (∑ s : ι, B s) ^ 2 / (∑ s : ι, (B s + τ s)) := by
    have hN : ∑ s : ι, (B s + τ s) ≠ 0 :=
      (Finset.sum_pos (fun s _ => hn s) Finset.univ_nonempty).ne'
    rw [hweighted]
    have h1 : ∀ s : ι, (B s + τ s) * (sharedOptWeight B τ - optWeight B τ s) ^ 2 =
        (B s + τ s) * (sharedOptWeight B τ) ^ 2 - 2 * sharedOptWeight B τ * B s +
          (B s) ^ 2 / (B s + τ s) := by
      intro s
      have hs := hne s
      unfold optWeight
      field_simp [hs]
      ring
    simp only [h1, Finset.sum_add_distrib, Finset.sum_sub_distrib, ← Finset.sum_mul,
      ← Finset.mul_sum]
    unfold sharedOptWeight
    simp only [Finset.sum_add_distrib] at hN ⊢
    generalize (∑ s : ι, (B s) ^ 2 / (B s + τ s)) = P
    generalize (∑ s : ι, B s) = Q at hN ⊢
    generalize (∑ s : ι, τ s) = T at hN ⊢
    field_simp [hN]
    ring
  have hlagrange : riskGap B τ =
      (1 / (2 * ∑ s : ι, (B s + τ s))) *
        ∑ s : ι, ∑ t : ι, (B s * τ t - B t * τ s) ^ 2 / ((B s + τ s) * (B t + τ t)) := by
    have hN : ∑ s : ι, (B s + τ s) ≠ 0 :=
      (Finset.sum_pos (fun s _ => hn s) Finset.univ_nonempty).ne'
    rw [hengel]
    have h1 : ∀ s t : ι, (B s * τ t - B t * τ s) ^ 2 / ((B s + τ s) * (B t + τ t)) =
        (B s + τ s) * (B t + τ t) * (optWeight B τ s - optWeight B τ t) ^ 2 := by
      intro s t
      have hs := hne s
      have ht := hne t
      unfold optWeight
      field_simp [hs, ht]
      ring
    have h2 : ∀ s : ι, (B s + τ s) * optWeight B τ s ^ 2 = (B s) ^ 2 / (B s + τ s) := by
      intro s; have hs := hne s; unfold optWeight; field_simp [hs]
    have h3 : ∀ s : ι, (B s + τ s) * optWeight B τ s = B s := by
      intro s; have hs := hne s; unfold optWeight; field_simp [hs]
    simp only [h1]
    rw [weighted_variance_identity]
    simp only [h2, h3]
    generalize (∑ s : ι, (B s) ^ 2 / (B s + τ s)) = P
    generalize (∑ s : ι, B s) = Q
    generalize (∑ s : ι, (B s + τ s)) = N at hN ⊢
    field_simp [hN]
  have hweak : ∀ α : ℝ, perStratumRisk B τ (optWeight B τ) ≤ sharedRisk B τ α := by
    intro α
    have hsub := perStratumRisk_sub_opt B τ (fun _ => α) hne
    have hnn : 0 ≤ ∑ s : ι, (B s + τ s) * (α - optWeight B τ s) ^ 2 :=
      Finset.sum_nonneg fun s _ => mul_nonneg (hn s).le (sq_nonneg _)
    change perStratumRisk B τ (optWeight B τ) ≤ perStratumRisk B τ (fun _ => α)
    linarith
  have hgap_zero_iff : riskGap B τ = 0 ↔ ∃ c : ℝ, ∀ s : ι, B s = c * τ s := by
    constructor
    · intro hgap
      obtain ⟨s0⟩ := ‹Nonempty ι›
      rw [hweighted] at hgap
      have hterm := (Finset.sum_eq_zero_iff_of_nonneg
        (fun s _ => mul_nonneg (hn s).le (sq_nonneg _))).mp hgap
      have hα : ∀ s : ι, optWeight B τ s = sharedOptWeight B τ := by
        intro s
        rcases mul_eq_zero.mp (hterm s (Finset.mem_univ s)) with h1 | h1
        · exact absurd h1 (hne s)
        · exact (sub_eq_zero.mp ((pow_eq_zero_iff two_ne_zero).mp h1)).symm
      refine ⟨B s0 / τ s0, fun s => ?_⟩
      have e : optWeight B τ s = optWeight B τ s0 := by rw [hα s, hα s0]
      unfold optWeight at e
      rw [div_eq_div_iff (hne s) (hne s0)] at e
      rw [div_mul_eq_mul_div, eq_div_iff (hτ s0).ne']
      linarith
    · rintro ⟨c, hc⟩
      rw [hlagrange]
      have hzero : ∀ s t : ι,
          (B s * τ t - B t * τ s) ^ 2 / ((B s + τ s) * (B t + τ t)) = 0 := by
        intro s t
        have h0 : B s * τ t - B t * τ s = 0 := by rw [hc s, hc t]; ring
        rw [h0]; simp
      simp only [hzero, Finset.sum_const_zero, mul_zero]
  have hstrict_prop : (∀ α : ℝ, perStratumRisk B τ (optWeight B τ) < sharedRisk B τ α) ↔
      ¬ ∃ c : ℝ, ∀ s : ι, B s = c * τ s := by
    constructor
    · intro hstrict hprop
      have h0 := hgap_zero_iff.mpr hprop
      have h1 := hstrict (sharedOptWeight B τ)
      unfold riskGap at h0
      linarith
    · intro hnot α
      have hgap_nn : 0 ≤ riskGap B τ := by
        rw [hweighted]
        exact Finset.sum_nonneg fun s _ => mul_nonneg (hn s).le (sq_nonneg _)
      have hgap_pos : 0 < riskGap B τ :=
        lt_of_le_of_ne hgap_nn (Ne.symm fun h0 => hnot (hgap_zero_iff.mp h0))
      have hN : 0 < ∑ s : ι, (B s + τ s) :=
        Finset.sum_pos (fun s _ => hn s) Finset.univ_nonempty
      have hsub := sharedRisk_sub_sharedOpt B τ hN.ne' α
      have hmin : sharedRisk B τ (sharedOptWeight B τ) ≤ sharedRisk B τ α := by
        have hnn : 0 ≤ (∑ s : ι, (B s + τ s)) * (α - sharedOptWeight B τ) ^ 2 :=
          mul_nonneg hN.le (sq_nonneg _)
        linarith
      unfold riskGap at hgap_pos
      linarith
  have hdistinct_iff : (∃ s t : ι, optWeight B τ s ≠ optWeight B τ t) ↔
      ¬ ∃ c : ℝ, ∀ s : ι, B s = c * τ s := by
    constructor
    · rintro ⟨s, t, hst⟩ ⟨c, hc⟩
      apply hst
      unfold optWeight
      rw [div_eq_div_iff (hne s) (hne t), hc s, hc t]
      ring
    · intro hnot
      by_contra hall
      push Not at hall
      apply hnot
      obtain ⟨s0⟩ := ‹Nonempty ι›
      refine ⟨B s0 / τ s0, fun s => ?_⟩
      have e := hall s s0
      unfold optWeight at e
      rw [div_eq_div_iff (hne s) (hne s0)] at e
      rw [div_mul_eq_mul_div, eq_div_iff (hτ s0).ne']
      linarith
  exact ⟨hlagrange, hengel, hweighted, hweak, hstrict_prop.trans hdistinct_iff.symm, hstrict_prop⟩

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
  have hprob : IsProb cexProb := by
    refine ⟨fun ω => ?_, ?_⟩
    · fin_cases ω <;> norm_num [cexProb]
    · simp [cexProb, Fin.sum_univ_two]; norm_num
  have hmean : meanVec cexProb cexX = fun _ => 3 := by
    funext i
    simp [meanVec, cexProb, cexX, Fin.sum_univ_two]
  have hcov : ∀ i : Fin 1, covMat cexProb cexX i i = 3 := by
    intro i
    unfold covMat
    rw [hmean]
    simp [cexProb, cexX, Fin.sum_univ_two]
    norm_num
  have hnorm : metricNormSq cexM (meanVec cexProb cexX) = 9 := by
    rw [hmean]
    simp [metricNormSq, metricInner, cexM]
    norm_num
  have hnoise : noiseLevel cexM (fun i => covMat cexProb cexX i i) = 3 := by
    simp [noiseLevel, cexM, hcov]
  have hmse_base : metricMSE cexProb cexM (meanVec cexProb cexX) cexX = 3 := by
    have h := metricMSE_scaled cexProb hprob.2 cexX cexM 1
    simp only [one_mul] at h
    rw [h, hnorm, hnoise, quadRisk]
    norm_num
  have hmse_plug : metricMSE (pairProb (prodProb (K := 2) cexProb) cexProb) cexM
      (meanVec cexProb cexX)
      (fun (p : (Fin 2 → Fin 2) × Fin 2) i =>
        uStatWeight cexM (fun i => covMat cexProb cexX i i) cexX p.1 * cexX p.2 i) =
      1899 / 361 := by
    rw [sampleSplit_mse (prodProb (K := 2) cexProb) cexProb hprob.2 cexX cexM
      (uStatWeight cexM (fun i => covMat cexProb cexX i i) cexX), hnorm, hnoise]
    have hsum4 : ∀ f : (Fin 2 → Fin 2) → ℝ,
        ∑ ωs : Fin 2 → Fin 2, f ωs =
          f ![0, 0] + f ![0, 1] + f ![1, 0] + f ![1, 1] := by
      intro f
      rw [sum_fin_succ_pi 1 f]
      simp only [Fin.sum_univ_two]
      have h1 : ∀ a : Fin 2, ∑ ω' : Fin 1 → Fin 2, f (Fin.cons a ω') =
          f (Fin.cons a (fun _ => 0)) + f (Fin.cons a (fun _ => 1)) := by
        intro a
        rw [sum_fin_succ_pi 0 (fun ω' => f (Fin.cons a ω'))]
        simp only [Fin.sum_univ_two, Finset.univ_unique, Finset.sum_singleton]
        congr 1 <;> (congr 1; funext j; fin_cases j <;> rfl)
      rw [h1 0, h1 1]
      have e00 : Fin.cons (0 : Fin 2) (fun _ : Fin 1 => (0 : Fin 2)) = ![0, 0] := by
        funext j; fin_cases j <;> rfl
      have e01 : Fin.cons (0 : Fin 2) (fun _ : Fin 1 => (1 : Fin 2)) = ![0, 1] := by
        funext j; fin_cases j <;> rfl
      have e10 : Fin.cons (1 : Fin 2) (fun _ : Fin 1 => (0 : Fin 2)) = ![1, 0] := by
        funext j; fin_cases j <;> rfl
      have e11 : Fin.cons (1 : Fin 2) (fun _ : Fin 1 => (1 : Fin 2)) = ![1, 1] := by
        funext j; fin_cases j <;> rfl
      rw [e00, e01, e10, e11]
      ring
    rw [hsum4]
    have hp00 : prodProb cexProb (![0, 0] : Fin 2 → Fin 2) = 1 / 16 := by
      simp [prodProb, cexProb, Fin.prod_univ_two]; norm_num
    have hp01 : prodProb cexProb (![0, 1] : Fin 2 → Fin 2) = 3 / 16 := by
      simp [prodProb, cexProb, Fin.prod_univ_two]; norm_num
    have hp10 : prodProb cexProb (![1, 0] : Fin 2 → Fin 2) = 3 / 16 := by
      simp [prodProb, cexProb, Fin.prod_univ_two]; norm_num
    have hp11 : prodProb cexProb (![1, 1] : Fin 2 → Fin 2) = 9 / 16 := by
      simp [prodProb, cexProb, Fin.prod_univ_two]; norm_num
    have hu00 : uStat cexM cexX (![0, 0] : Fin 2 → Fin 2) = 0 := by
      simp [uStat, metricInner, cexM, cexX, Finset.sum_erase_eq_sub, Fin.sum_univ_two]
    have hu01 : uStat cexM cexX (![0, 1] : Fin 2 → Fin 2) = 0 := by
      simp [uStat, metricInner, cexM, cexX, Finset.sum_erase_eq_sub, Fin.sum_univ_two]
    have hu10 : uStat cexM cexX (![1, 0] : Fin 2 → Fin 2) = 0 := by
      simp [uStat, metricInner, cexM, cexX, Finset.sum_erase_eq_sub, Fin.sum_univ_two]
    have hu11 : uStat cexM cexX (![1, 1] : Fin 2 → Fin 2) = 16 := by
      simp [uStat, metricInner, cexM, cexX, Finset.sum_erase_eq_sub, Fin.sum_univ_two]
      norm_num
    simp only [uStatWeight, hnoise, hp00, hp01, hp10, hp11, hu00, hu01, hu10, hu11, posShrink,
      quadRisk]
    norm_num
  have hno_uniform : ∀ (K : ℕ), 2 ≤ K → ∀ (s2 : Fin 1 → ℝ), (∀ i, 0 < s2 i) →
      noiseLevel cexM s2 < 9 * (1 / 4 : ℝ) ^ K →
      noiseLevel cexM s2 < plugInRisk cexProb cexX cexM s2 K := by
    intro K _hK s2 hs2 hτlt
    have hprod := isProb_prodProb (K := K) cexProb hprob
    have hτnn : 0 ≤ noiseLevel cexM s2 := by
      unfold noiseLevel; exact Finset.sum_nonneg fun i _ => mul_nonneg (by simp [cexM]) (hs2 i).le
    have hterm : prodProb cexProb (fun _ : Fin K => (0 : Fin 2)) *
        quadRisk (metricNormSq cexM (meanVec cexProb cexX)) (noiseLevel cexM s2)
          (uStatWeight cexM s2 cexX (fun _ : Fin K => (0 : Fin 2))) ≤
        plugInRisk cexProb cexX cexM s2 K :=
      Finset.single_le_sum
        (fun ωs _ => mul_nonneg (hprod.1 ωs) (quadRisk_nonneg _ _ _ (by rw [hnorm]; norm_num) hτnn))
        (Finset.mem_univ (fun _ : Fin K => (0 : Fin 2)))
    have hU0 : uStat cexM cexX (fun _ : Fin K => (0 : Fin 2)) = 0 := by
      simp [uStat, metricInner, cexM, cexX]
    have hP0 : prodProb cexProb (fun _ : Fin K => (0 : Fin 2)) = (1 / 4 : ℝ) ^ K := by
      simp [prodProb, cexProb]
    have hW0 : uStatWeight cexM s2 cexX (fun _ : Fin K => (0 : Fin 2)) = 0 := by
      simp [uStatWeight, hU0, posShrink]
    rw [hP0, hW0, hnorm, quadRisk] at hterm
    linarith
  exact ⟨hprob, hmean, hnorm, hnoise, hmse_base, hmse_plug, by norm_num,
    by rw [hmse_base, hmse_plug]; norm_num, hno_uniform⟩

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
  intro b B τ est
  set V_U := ∑ x : Ω, p x * (X x - B) ^ 2
  set V_tau := ∑ x : Ω, p x * (Y x - τ) ^ 2
  have hmseZ : metricMSE π₂ M b Z = τ := by
    have h := metricMSE_scaled π₂ hπ₂.2 Z M 1
    simp only [one_mul] at h
    rw [h, quadRisk]
    ring
  have hmse0 : metricMSE π₂ M b (fun _ _ => 0) = B := by
    have h := metricMSE_scaled π₂ hπ₂.2 Z M 0
    simp only [zero_mul] at h
    rw [h, quadRisk]
    ring
  have hmse_est : metricMSE (pairProb (prodProb p) π₂) M b est =
      ∑ ω : Fin n → Ω,
        prodProb p ω * quadRisk B τ (posShrink (sampleMean X n ω) (sampleMean Y n ω)) :=
    sampleSplit_mse (prodProb p) π₂ hπ₂.2 Z M (fun ω => posShrink (sampleMean X n ω) (sampleMean Y n ω))
  have hmin_pos : 0 < min B τ := lt_min hB hτ
  have hBt_pos : 0 < B + τ := by linarith
  have hD_pos : 0 < tMin ^ 2 * (min B τ) ^ 2 := by positivity
  have hn_gt : (τ * V_U + B * V_tau) * (B + τ) / (tMin ^ 2 * (min B τ) ^ 2) < (n : ℝ) := by
    have h1 := Nat.lt_floor_add_one
      ((τ * V_U + B * V_tau) * (B + τ) / (tMin ^ 2 * (min B τ) ^ 2))
    have h2 : ((sampleThreshold B τ tMin V_U V_tau : ℕ) : ℝ) ≤ (n : ℝ) := by exact_mod_cast hn
    unfold sampleThreshold at h2
    push_cast at h2
    linarith
  have hn_pos : 0 < n := by
    have hVU_nn : 0 ≤ V_U := Finset.sum_nonneg fun x _ => mul_nonneg (hp.1 x) (sq_nonneg _)
    have hVT_nn : 0 ≤ V_tau := Finset.sum_nonneg fun x _ => mul_nonneg (hp.1 x) (sq_nonneg _)
    have h0 : 0 ≤ (τ * V_U + B * V_tau) * (B + τ) / (tMin ^ 2 * (min B τ) ^ 2) :=
      div_nonneg (mul_nonneg (add_nonneg (mul_nonneg hτ.le hVU_nn) (mul_nonneg hB.le hVT_nn))
        hBt_pos.le) hD_pos.le
    have hnr : (0 : ℝ) < (n : ℝ) := lt_of_le_of_lt h0 hn_gt
    exact_mod_cast hnr
  have hnr_pos : (0 : ℝ) < (n : ℝ) := by exact_mod_cast hn_pos
  have hprod := isProb_prodProb (K := n) p hp
  have hY_floor : ∀ ω : Fin n → Ω, tMin ≤ sampleMean Y n ω := by
    intro ω
    unfold sampleMean
    rw [le_div_iff₀ hnr_pos]
    have hsum_le : ∑ _i : Fin n, tMin ≤ ∑ i : Fin n, Y (ω i) :=
      Finset.sum_le_sum fun i _ => hfloor (ω i)
    rw [Finset.sum_const, Finset.card_univ, Fintype.card_fin, nsmul_eq_mul] at hsum_le
    linarith
  have hU_mse := iid_sampleMean_mse p X B n hp hX hn_pos
  have hY_mse := iid_sampleMean_mse p Y τ n hp hY hn_pos
  have hexcess : (∑ ω : Fin n → Ω,
      prodProb p ω * quadRisk B τ (posShrink (sampleMean X n ω) (sampleMean Y n ω))) -
      quadRisk B τ (B / (B + τ)) ≤
      (τ * (V_U / n) + B * (V_tau / n)) / tMin ^ 2 := by
    have hid : (∑ ω : Fin n → Ω,
        prodProb p ω * quadRisk B τ (posShrink (sampleMean X n ω) (sampleMean Y n ω))) -
        quadRisk B τ (B / (B + τ)) =
        (B + τ) * ∑ ω : Fin n → Ω,
          prodProb p ω * (posShrink (sampleMean X n ω) (sampleMean Y n ω) - B / (B + τ)) ^ 2 := by
      have h1 : quadRisk B τ (B / (B + τ)) =
          ∑ ω : Fin n → Ω, prodProb p ω * quadRisk B τ (B / (B + τ)) := by
        rw [← Finset.sum_mul, hprod.2, one_mul]
      rw [h1, ← Finset.sum_sub_distrib, Finset.mul_sum]
      refine Finset.sum_congr rfl fun ω _ => ?_
      rw [← mul_sub, quadRisk_sub_opt B τ _ hBt_pos.ne']
      ring
    rw [hid, ← hU_mse, ← hY_mse]
    have hrhs : (τ * (∑ ω : Fin n → Ω, prodProb p ω * (sampleMean X n ω - B) ^ 2) +
        B * (∑ ω : Fin n → Ω, prodProb p ω * (sampleMean Y n ω - τ) ^ 2)) / tMin ^ 2 =
        ∑ ω : Fin n → Ω, prodProb p ω *
          ((τ * (sampleMean X n ω - B) ^ 2 + B * (sampleMean Y n ω - τ) ^ 2) / tMin ^ 2) := by
      rw [Finset.mul_sum, Finset.mul_sum, ← Finset.sum_add_distrib, Finset.sum_div]
      refine Finset.sum_congr rfl fun ω _ => by ring
    rw [hrhs, Finset.mul_sum]
    refine Finset.sum_le_sum fun ω _ => ?_
    have ht : 0 < sampleMean Y n ω := lt_of_lt_of_le htMin (hY_floor ω)
    have hpt := posShrink_sq_sensitivity B τ (sampleMean X n ω) (sampleMean Y n ω) hB.le hτ ht
    have hden : tMin ^ 2 ≤ (sampleMean Y n ω) ^ 2 := by nlinarith [hY_floor ω]
    have hnum_nn : 0 ≤ τ * (sampleMean X n ω - B) ^ 2 + B * (sampleMean Y n ω - τ) ^ 2 := by
      positivity
    have hstep : (B + τ) * (posShrink (sampleMean X n ω) (sampleMean Y n ω) - B / (B + τ)) ^ 2 ≤
        (τ * (sampleMean X n ω - B) ^ 2 + B * (sampleMean Y n ω - τ) ^ 2) / tMin ^ 2 :=
      hpt.trans (div_le_div_of_nonneg_left hnum_nn (sq_pos_of_pos htMin) hden)
    calc (B + τ) * (prodProb p ω *
            (posShrink (sampleMean X n ω) (sampleMean Y n ω) - B / (B + τ)) ^ 2)
        = prodProb p ω *
            ((B + τ) * (posShrink (sampleMean X n ω) (sampleMean Y n ω) - B / (B + τ)) ^ 2) := by
          ring
      _ ≤ prodProb p ω *
            ((τ * (sampleMean X n ω - B) ^ 2 + B * (sampleMean Y n ω - τ) ^ 2) / tMin ^ 2) :=
          mul_le_mul_of_nonneg_left hstep (hprod.1 ω)
  have hgap : min B τ - B * τ / (B + τ) = (min B τ) ^ 2 / (B + τ) := by
    rcases le_total B τ with hle | hle
    · rw [min_eq_left hle]; field_simp [hBt_pos.ne']; ring
    · rw [min_eq_right hle]; field_simp [hBt_pos.ne']; ring
  have hcond_lt : (τ * (V_U / n) + B * (V_tau / n)) / tMin ^ 2 < (min B τ) ^ 2 / (B + τ) := by
    rw [div_lt_div_iff₀ (sq_pos_of_pos htMin) hBt_pos]
    rw [div_lt_iff₀ hD_pos] at hn_gt
    have hrew : (τ * (V_U / n) + B * (V_tau / n)) * (B + τ) =
        (τ * V_U + B * V_tau) * (B + τ) / (n : ℝ) := by
      field_simp [hnr_pos.ne']
    rw [hrew, div_lt_iff₀ hnr_pos]
    linarith
  have hlt_min : metricMSE (pairProb (prodProb p) π₂) M b est < min B τ := by
    rw [hmse_est]
    rw [quadRisk_opt B τ hBt_pos.ne'] at hexcess
    linarith
  exact ⟨hmseZ, hmse0, hmse_est, hlt_min,
    by rw [hmseZ]; exact lt_of_lt_of_le hlt_min (min_le_right B τ),
    by rw [hmse0]; exact lt_of_lt_of_le hlt_min (min_le_left B τ)⟩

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
  have hk2 : (2 : ℝ) ≤ (K : ℝ) := by exact_mod_cast hK
  have hk_pos : (0 : ℝ) < (K : ℝ) := by linarith
  have hkm1_pos : (0 : ℝ) < (K : ℝ) - 1 := by linarith
  have hkkm1_ne : (K : ℝ) * ((K : ℝ) - 1) ≠ 0 := (mul_pos hk_pos hkm1_pos).ne'
  have hk_sq : (4 : ℝ) ≤ (K : ℝ) ^ 2 := by nlinarith
  have hk_cube : (8 : ℝ) ≤ (K : ℝ) ^ 3 := by
    calc (8 : ℝ) = 2 * 4 := by norm_num
      _ ≤ (K : ℝ) * (K : ℝ) ^ 2 := mul_le_mul hk2 hk_sq (by norm_num) hk_pos.le
      _ = (K : ℝ) ^ 3 := by ring
  have hq_pos : 0 < sameVarTailProb K := by unfold sameVarTailProb; positivity
  have hq_le : sameVarTailProb K ≤ 1 / 64 := by
    unfold sameVarTailProb
    exact div_le_div_of_nonneg_left (by norm_num) (by norm_num) (by linarith)
  have hprob : IsProb (sameVarProb K) := by
    refine ⟨fun b => ?_, ?_⟩
    · cases b <;> simp [sameVarProb] <;> linarith
    · simp [sameVarProb]
  have hmean : meanVec (sameVarProb K) (sameVarX K) = fun _ => sameVarMean K := by
    funext i
    simp [meanVec, sameVarProb, sameVarX, sameVarVal, sameVarMean]
    ring
  have hmean_pos : 0 < sameVarMean K := by
    unfold sameVarMean sameVarTailProb
    have hkq : (K : ℝ) * (1 / (8 * (K : ℝ) ^ 3)) = 1 / (8 * (K : ℝ) ^ 2) := by
      field_simp [hk_pos.ne']
    have hle : 1 / (8 * (K : ℝ) ^ 2) ≤ 1 / 32 := by
      exact div_le_div_of_nonneg_left (by norm_num) (by norm_num) (by linarith)
    linarith
  have hB : metricNormSq cexM (meanVec (sameVarProb K) (sameVarX K)) = sameVarB K := by
    rw [hmean]
    simp [metricNormSq, metricInner, cexM, sameVarB]
    ring
  have hcov : ∀ i : Fin 1, covMat (sameVarProb K) (sameVarX K) i i = sameVarTau K := by
    intro i
    unfold covMat
    rw [hmean]
    simp [sameVarProb, sameVarX, sameVarVal, sameVarMean, sameVarTau]
    ring
  have hnoise : noiseLevel cexM (fun i => covMat (sameVarProb K) (sameVarX K) i i) = sameVarTau K := by
    simp [noiseLevel, cexM, hcov]
  have htau_pos : 0 < sameVarTau K := by
    unfold sameVarTau
    have : 0 < 1 - sameVarTailProb K := by linarith
    positivity
  have hmse_base :
      metricMSE (sameVarProb K) cexM (meanVec (sameVarProb K) (sameVarX K)) (sameVarX K) =
        sameVarTau K := by
    have h := metricMSE_scaled (sameVarProb K) hprob.2 (sameVarX K) cexM 1
    simp only [one_mul] at h
    rw [h, hB, hnoise, quadRisk]
    ring
  have huStat_eq : ∀ ω : Fin K → Bool, bHatUStat K ω = uStat cexM (sameVarX K) ω := by
    intro ω
    unfold bHatUStat uStat
    congr 1
    have hinner : ∀ a c : Fin K,
        metricInner cexM (sameVarX K (ω a)) (sameVarX K (ω c)) =
          sameVarVal K (ω a) * sameVarVal K (ω c) := by
      intro a c
      simp [metricInner, cexM, sameVarX]
    simp only [hinner]
    have herase : ∀ a : Fin K,
        ∑ c ∈ Finset.univ.erase a, sameVarVal K (ω a) * sameVarVal K (ω c) =
          (∑ c : Fin K, sameVarVal K (ω a) * sameVarVal K (ω c)) -
            sameVarVal K (ω a) * sameVarVal K (ω a) := by
      intro a
      exact Finset.sum_erase_eq_sub (Finset.mem_univ a)
    simp only [herase, Finset.sum_sub_distrib, ← Finset.mul_sum, ← Finset.sum_mul, sq]
  have huStat_unbiased :
      ∑ ω : Fin K → Bool, prodProb (sameVarProb K) ω * bHatUStat K ω = sameVarB K := by
    set p := sameVarProb K
    set X := sameVarVal K
    set μ := sameVarMean K
    set τ := sameVarTau K
    have hprod := isProb_prodProb (K := K) p hprob
    have hZ_mean : ∑ b : Bool, p b * (X b - μ) = 0 := by
      simp [p, X, μ, sameVarProb, sameVarVal, sameVarMean]
      ring
    have hZ_var : ∑ b : Bool, p b * (X b - μ) ^ 2 = τ := by
      simp [p, X, μ, τ, sameVarProb, sameVarVal, sameVarMean, sameVarTau]
      ring
    have hX_sq : ∑ b : Bool, p b * (X b) ^ 2 = τ + μ ^ 2 := by
      simp [p, X, μ, τ, sameVarProb, sameVarVal, sameVarMean, sameVarTau]
      ring
    have hsum_Z_sq : ∑ ω : Fin K → Bool, prodProb p ω * (∑ i : Fin K, (X (ω i) - μ)) ^ 2 =
        (K : ℝ) * τ := by
      have h := (iid_sum_sq p (fun b => X b - μ) hprob.2 hZ_mean K).2
      rw [hZ_var] at h
      exact h
    have hsum_Z : ∑ ω : Fin K → Bool, prodProb p ω * ∑ i : Fin K, (X (ω i) - μ) = 0 := by
      rw [iid_expect_sum p (fun b => X b - μ) hprob.2 K, hZ_mean, mul_zero]
    have hsum_X_sq : ∑ ω : Fin K → Bool, prodProb p ω * ∑ i : Fin K, (X (ω i)) ^ 2 =
        (K : ℝ) * (τ + μ ^ 2) := by
      rw [iid_expect_sum p (fun b => (X b) ^ 2) hprob.2 K, hX_sq]
    have hsplit : ∀ ω : Fin K → Bool,
        ∑ i : Fin K, X (ω i) = (∑ i : Fin K, (X (ω i) - μ)) + (K : ℝ) * μ := by
      intro ω
      rw [Finset.sum_sub_distrib, Finset.sum_const, Finset.card_univ, Fintype.card_fin, nsmul_eq_mul]
      ring
    have hexpand : ∀ ω : Fin K → Bool,
        prodProb p ω * ((∑ i : Fin K, X (ω i)) ^ 2 - ∑ i : Fin K, (X (ω i)) ^ 2) =
          prodProb p ω * (∑ i : Fin K, (X (ω i) - μ)) ^ 2 +
            2 * ((K : ℝ) * μ) * (prodProb p ω * ∑ i : Fin K, (X (ω i) - μ)) +
            ((K : ℝ) * μ) ^ 2 * prodProb p ω -
            prodProb p ω * ∑ i : Fin K, (X (ω i)) ^ 2 := by
      intro ω
      rw [hsplit ω]
      ring
    have hnum : ∑ ω : Fin K → Bool,
        prodProb p ω * ((∑ i : Fin K, X (ω i)) ^ 2 - ∑ i : Fin K, (X (ω i)) ^ 2) =
        ((K : ℝ) * ((K : ℝ) - 1)) * sameVarB K := by
      rw [Finset.sum_congr rfl fun ω _ => hexpand ω]
      rw [Finset.sum_sub_distrib, Finset.sum_add_distrib, Finset.sum_add_distrib,
        ← Finset.mul_sum, ← Finset.mul_sum, hsum_Z_sq, hsum_Z, hprod.2, hsum_X_sq]
      unfold sameVarB
      ring
    calc ∑ ω : Fin K → Bool, prodProb (sameVarProb K) ω * bHatUStat K ω
        = (∑ ω : Fin K → Bool,
            prodProb p ω * ((∑ i : Fin K, X (ω i)) ^ 2 - ∑ i : Fin K, (X (ω i)) ^ 2)) /
            ((K : ℝ) * ((K : ℝ) - 1)) := by
          unfold bHatUStat
          rw [Finset.sum_div]
          refine Finset.sum_congr rfl fun ω _ => by ring
      _ = ((K : ℝ) * ((K : ℝ) - 1)) * sameVarB K / ((K : ℝ) * ((K : ℝ) - 1)) := by rw [hnum]
      _ = sameVarB K := by field_simp [hkkm1_ne]
  have hmse_meanSq :
      expectedPlugInRiskMeanSq K =
        metricMSE (pairProb (prodProb (K := K) (sameVarProb K)) (sameVarProb K)) cexM
          (meanVec (sameVarProb K) (sameVarX K))
          (fun (p : (Fin K → Bool) × Bool) i =>
            posShrink (bHatMeanSq K p.1)
              (noiseLevel cexM (fun j => covMat (sameVarProb K) (sameVarX K) j j)) *
              sameVarX K p.2 i) := by
    rw [sampleSplit_mse (prodProb (K := K) (sameVarProb K)) (sameVarProb K) hprob.2
      (sameVarX K) cexM (fun ω => posShrink (bHatMeanSq K ω)
        (noiseLevel cexM (fun j => covMat (sameVarProb K) (sameVarX K) j j))),
      hB, hnoise]
    rfl
  have hplug_uStat :
      expectedPlugInRiskUStat K =
        plugInRisk (sameVarProb K) (sameVarX K) cexM
          (fun j => covMat (sameVarProb K) (sameVarX K) j j) K := by
    unfold expectedPlugInRiskUStat plugInRisk uStatWeight
    rw [hB, hnoise]
    refine Finset.sum_congr rfl fun ω _ => by rw [huStat_eq ω]
  have hmse_uStat :
      expectedPlugInRiskUStat K =
        metricMSE (pairProb (prodProb (K := K) (sameVarProb K)) (sameVarProb K)) cexM
          (meanVec (sameVarProb K) (sameVarX K))
          (fun (p : (Fin K → Bool) × Bool) i =>
            uStatWeight cexM (fun j => covMat (sameVarProb K) (sameVarX K) j j)
              (sameVarX K) p.1 * sameVarX K p.2 i) := by
    rw [sampleSplit_mse (prodProb (K := K) (sameVarProb K)) (sameVarProb K) hprob.2
      (sameVarX K) cexM
      (uStatWeight cexM (fun j => covMat (sameVarProb K) (sameVarX K) j j) (sameVarX K)),
      hB, hnoise]
    unfold expectedPlugInRiskUStat uStatWeight
    rw [hnoise]
    refine Finset.sum_congr rfl fun ω _ => by rw [huStat_eq ω]
  have hsum_single : ∀ j : Fin K,
      ∑ i : Fin K, sameVarVal K (decide (i = j)) = 0 := by
    intro j
    rw [← Finset.add_sum_erase Finset.univ (fun i => sameVarVal K (decide (i = j)))
      (Finset.mem_univ j)]
    have hhead : sameVarVal K (decide (j = j)) = -((K : ℝ) - 1) := by simp [sameVarVal]
    have htail : ∑ i ∈ Finset.univ.erase j, sameVarVal K (decide (i = j)) = (K : ℝ) - 1 := by
      have hcongr : ∀ i ∈ Finset.univ.erase j, sameVarVal K (decide (i = j)) = 1 := by
        intro i hi
        have hne : i ≠ j := (Finset.mem_erase.mp hi).1
        simp [sameVarVal, hne]
      rw [Finset.sum_congr rfl hcongr, Finset.sum_const,
        Finset.card_erase_of_mem (Finset.mem_univ j), Finset.card_univ, Fintype.card_fin,
        nsmul_eq_mul, mul_one, Nat.cast_sub (by omega : 1 ≤ K), Nat.cast_one]
    rw [hhead, htail]
    ring
  have hmeanSq_gt : sameVarTau K < expectedPlugInRiskMeanSq K := by
    refine sameVar_plugInRisk_gt_tau K hK hprob (bHatMeanSq K) ?_ ?_
    · unfold bHatMeanSq sampleMean
      simp only [sameVarVal, Bool.false_eq_true, ↓reduceIte, Finset.sum_const, Finset.card_univ,
        Fintype.card_fin, nsmul_eq_mul, mul_one]
      field_simp [hk_pos.ne']
    · intro j
      unfold bHatMeanSq sampleMean
      rw [hsum_single j]
      simp
  have huStat_gt : sameVarTau K < expectedPlugInRiskUStat K := by
    refine sameVar_plugInRisk_gt_tau K hK hprob (bHatUStat K) ?_ ?_
    · unfold bHatUStat
      simp only [sameVarVal, Bool.false_eq_true, ↓reduceIte, one_pow, Finset.sum_const,
        Finset.card_univ, Fintype.card_fin, nsmul_eq_mul, mul_one]
      field_simp [hkkm1_ne]
    · intro j
      unfold bHatUStat
      rw [hsum_single j]
      have hsq_sum : ∑ i : Fin K, (sameVarVal K (decide (i = j))) ^ 2 =
          (K : ℝ) * ((K : ℝ) - 1) := by
        rw [← Finset.add_sum_erase Finset.univ
          (fun i => (sameVarVal K (decide (i = j))) ^ 2) (Finset.mem_univ j)]
        have hhead : (sameVarVal K (decide (j = j))) ^ 2 = ((K : ℝ) - 1) ^ 2 := by
          simp [sameVarVal]
          ring
        have htail : ∑ i ∈ Finset.univ.erase j, (sameVarVal K (decide (i = j))) ^ 2 =
            (K : ℝ) - 1 := by
          have hcongr : ∀ i ∈ Finset.univ.erase j, (sameVarVal K (decide (i = j))) ^ 2 = 1 := by
            intro i hi
            have hne : i ≠ j := (Finset.mem_erase.mp hi).1
            simp [sameVarVal, hne]
          rw [Finset.sum_congr rfl hcongr, Finset.sum_const,
            Finset.card_erase_of_mem (Finset.mem_univ j), Finset.card_univ, Fintype.card_fin,
            nsmul_eq_mul, mul_one, Nat.cast_sub (by omega : 1 ≤ K), Nat.cast_one]
        rw [hhead, htail]
        ring
      rw [hsq_sum]
      have : ((0 : ℝ) ^ 2 - (K : ℝ) * ((K : ℝ) - 1)) / ((K : ℝ) * ((K : ℝ) - 1)) = -1 := by
        field_simp [hkkm1_ne]
        ring
      linarith
  exact ⟨hprob, hmean, hmean_pos, hB, hnoise, htau_pos, hmse_base, huStat_eq, huStat_unbiased,
    hmse_meanSq, hplug_uStat, hmse_uStat, hmeanSq_gt, huStat_gt⟩

end ComparatorChallenges.USteinNonUniformity
