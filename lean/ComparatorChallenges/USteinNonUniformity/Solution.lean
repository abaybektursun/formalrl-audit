import Mathlib

namespace ComparatorChallenges.USteinNonUniformity

/-!
Multi-stratum Cauchy-Schwarz shrinkage dominance, finite-sample non-uniformity of plug-in
U-Stein shrinkage (`E2_B7`), and instance-dependent sample-split finite-sample dominance (`X3`).

Audited scope and literature caveats (Feng et al. 2019; Zeng et al., arXiv:2511.03710;
Han et al., arXiv:2602.05165):
1. Sample-split requirement: finite-sample MSE identities require shrinking an independent
   hold-out base estimator (`Z` on `(Ω₂, π₂)` under product measure `pairProb`), NOT an
   in-sample shard average `X̄_K` coupled to the estimated shrinkage weight.
2. Noise-trace assumptions and decoupled-variance disclosure: `E2` (Theorem 2) treats the metric
   variance trace `τ` as known; Theorem 2(i) evaluates the matched-variance witness
   (`s2 = Var(cexX) = 3`, `K = 2`, exact `MSE = 1899/361 > 3`), whereas Theorem 2(ii) decouples
   the hold-out noise variance `s2 < 9 * (1/4)^K` from the fixed shard variance `Var(cexX) = 3`.
   `X3` (Theorem 3) allows an estimated noise trace via single-observation unbiased samples `Y`
   satisfying `E[Y] = τ` and a strict pointwise floor `Y ≥ tMin > 0`.
3. Consistency of non-uniformity and instance-dependent dominance: `E2_B7` (Theorem 2) refutes
   any uniform finite shard count `K` valid across all `(B, τ)` (as decoupled hold-out `τ → 0+`),
   while `X3` (Theorem 3) shows that every fixed instance `(B > 0, τ > 0)` admits strict
   sample-split MSE dominance over both unshrunk and zero baselines once `n` exceeds the
   explicit instance-dependent threshold `sampleThreshold B τ tMin Var(X) Var(Y)`.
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

end ComparatorChallenges.USteinNonUniformity
