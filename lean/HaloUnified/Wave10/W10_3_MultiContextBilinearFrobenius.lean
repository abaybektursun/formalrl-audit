/-
# W10.3 — Multi-context bilinear frozen-multiplier 1-form: universal Frobenius non-integrability

Two coupled 3-outcome exponential-family contexts on `ℝ³ = (Fin 3 → ℝ)` share the coordinate
`θ 1`.  For each context `c ∈ {1, 2}` we have a payoff expectation `J_c` and an auxiliary cost
expectation `EL_c`.

* The **frozen-multiplier** 1-form
  `ω_naive β = ½ Σ_c (dJ_c − β J_c dEL_c)`
  satisfies `ω ∧ dω = β (2β + 1) / 972` at `θ = 0`, which is strictly positive for *every*
  `β > 0`.  Hence, by (the easy direction of) Frobenius' theorem, it admits neither a local `C²`
  potential nor any local nonvanishing differentiable integrating factor near `0`.

* The **product-rule-corrected** 1-form
  `ω_exact β = ½ Σ_c ((1 − β EL_c) dJ_c − β J_c dEL_c) = d U_exact β`
  is globally exact, so `dω ≡ 0` and `ω ∧ dω ≡ 0`.

Everything is proved in full from first principles on top of Mathlib.
-/
import Mathlib

set_option autoImplicit false
set_option relaxedAutoImplicit false

open scoped Topology

noncomputable section

namespace PureMathWave10.M3

/-! ## The construction -/

/-- 3-outcome exponential-family (softmax with one pinned logit) probability map. -/
def expProb (a b : ℝ) : Fin 3 → ℝ := fun k =>
  let Z := Real.exp a + Real.exp b + 1
  match k with
  | 0 => Real.exp a / Z
  | 1 => Real.exp b / Z
  | 2 => 1 / Z

/-- Context 1 probabilities: logits `(θ 0, θ 1, 0)`. -/
def p1 (θ : Fin 3 → ℝ) : Fin 3 → ℝ := expProb (θ 0) (θ 1)

/-- Context 2 probabilities: logits `(θ 1, θ 2, 0)`; shares the coordinate `θ 1` with context 1. -/
def p2 (θ : Fin 3 → ℝ) : Fin 3 → ℝ := expProb (θ 1) (θ 2)

/-- Context 1 payoff vector. -/
def R1 : Fin 3 → ℝ := ![1, 0, 0]

/-- Context 1 auxiliary cost vector. -/
def L1 : Fin 3 → ℝ := ![1, 2, 3]

/-- Context 2 payoff vector. -/
def R2 : Fin 3 → ℝ := ![1, 0, 0]

/-- Context 2 auxiliary cost vector. -/
def L2 : Fin 3 → ℝ := ![3, 1, 2]

/-- Context 1 expected payoff `E_{p1}[R1]`. -/
def J1 (θ : Fin 3 → ℝ) : ℝ := p1 θ 0

/-- Context 1 expected auxiliary cost `E_{p1}[L1]`. -/
def EL1 (θ : Fin 3 → ℝ) : ℝ := 1 * p1 θ 0 + 2 * p1 θ 1 + 3 * p1 θ 2

/-- Context 2 expected payoff `E_{p2}[R2]`. -/
def J2 (θ : Fin 3 → ℝ) : ℝ := p2 θ 0

/-- Context 2 expected auxiliary cost `E_{p2}[L2]`. -/
def EL2 (θ : Fin 3 → ℝ) : ℝ := 3 * p2 θ 0 + 1 * p2 θ 1 + 2 * p2 θ 2

/-- Frozen-multiplier (naive) 1-form: the multiplier `β J_c` is *not* differentiated. -/
def ω_naive (β : ℝ) (θ : Fin 3 → ℝ) : (Fin 3 → ℝ) →L[ℝ] ℝ :=
  (1 / 2 : ℝ) • ((fderiv ℝ J1 θ - (β * J1 θ) • fderiv ℝ EL1 θ) +
    (fderiv ℝ J2 θ - (β * J2 θ) • fderiv ℝ EL2 θ))

/-- The potential of the product-rule-corrected 1-form. -/
def U_exact (β : ℝ) (θ : Fin 3 → ℝ) : ℝ :=
  (1 / 2 : ℝ) * (J1 θ * (1 - β * EL1 θ) + J2 θ * (1 - β * EL2 θ))

/-- Product-rule-corrected (exact) 1-form. -/
def ω_exact (β : ℝ) (θ : Fin 3 → ℝ) : (Fin 3 → ℝ) →L[ℝ] ℝ :=
  (1 / 2 : ℝ) • (((1 - β * EL1 θ) • fderiv ℝ J1 θ - (β * J1 θ) • fderiv ℝ EL1 θ) +
    ((1 - β * EL2 θ) • fderiv ℝ J2 θ - (β * J2 θ) • fderiv ℝ EL2 θ))

/-- Components `(dω)_{ab} = ∂_a ω_b − ∂_b ω_a` of the exterior derivative of a 1-form. -/
def curl3 (ω : (Fin 3 → ℝ) → ((Fin 3 → ℝ) →L[ℝ] ℝ)) (θ : Fin 3 → ℝ) (a b : Fin 3) : ℝ :=
  fderiv ℝ ω θ (Pi.single a 1) (Pi.single b 1) - fderiv ℝ ω θ (Pi.single b 1) (Pi.single a 1)

/-- The Frobenius 3-form `ω ∧ dω` (its single coefficient w.r.t. `dθ₀ ∧ dθ₁ ∧ dθ₂`). -/
def frob3 (ω : (Fin 3 → ℝ) → ((Fin 3 → ℝ) →L[ℝ] ℝ)) (θ : Fin 3 → ℝ) : ℝ :=
  ω θ (Pi.single 0 1) * curl3 ω θ 1 2 + ω θ (Pi.single 1 1) * curl3 ω θ 2 0 +
    ω θ (Pi.single 2 1) * curl3 ω θ 0 1

/-! ## Sanity: the expectations really are `Σ_k (payoff/cost)_k · p_k`, and `p` is a probability -/

lemma expProb_sum (a b : ℝ) : ∑ k, expProb a b k = 1 := by
  have hZ : Real.exp a + Real.exp b + 1 ≠ 0 := by positivity
  simp only [Fin.sum_univ_three, expProb]
  field_simp

lemma expProb_pos (a b : ℝ) (k : Fin 3) : 0 < expProb a b k := by
  fin_cases k <;> simp only [expProb] <;> positivity

lemma J1_eq_sum (θ : Fin 3 → ℝ) : J1 θ = ∑ k, R1 k * p1 θ k := by
  simp [J1, R1, Fin.sum_univ_three]

lemma EL1_eq_sum (θ : Fin 3 → ℝ) : EL1 θ = ∑ k, L1 k * p1 θ k := by
  simp [EL1, L1, Fin.sum_univ_three]

lemma J2_eq_sum (θ : Fin 3 → ℝ) : J2 θ = ∑ k, R2 k * p2 θ k := by
  simp [J2, R2, Fin.sum_univ_three]

lemma EL2_eq_sum (θ : Fin 3 → ℝ) : EL2 θ = ∑ k, L2 k * p2 θ k := by
  simp [EL2, L2, Fin.sum_univ_three]

/-! ## A uniform model for all four expectations -/

/-- `softRatio i j c₀ c₁ c₂ θ = (c₀ e^{θ i} + c₁ e^{θ j} + c₂) / (e^{θ i} + e^{θ j} + 1)`.
All four of `J1, EL1, J2, EL2` are of this shape. -/
def softRatio (i j : Fin 3) (c₀ c₁ c₂ : ℝ) (θ : Fin 3 → ℝ) : ℝ :=
  (c₀ * Real.exp (θ i) + c₁ * Real.exp (θ j) + c₂) / (Real.exp (θ i) + Real.exp (θ j) + 1)

lemma J1_eq : J1 = softRatio 0 1 1 0 0 := by
  funext θ
  simp only [J1, p1, expProb, softRatio]
  ring

lemma EL1_eq : EL1 = softRatio 0 1 1 2 3 := by
  funext θ
  simp only [EL1, p1, expProb, softRatio]
  ring

lemma J2_eq : J2 = softRatio 1 2 1 0 0 := by
  funext θ
  simp only [J2, p2, expProb, softRatio]
  ring

lemma EL2_eq : EL2 = softRatio 1 2 3 1 2 := by
  funext θ
  simp only [EL2, p2, expProb, softRatio]
  ring

lemma contDiff_softRatio (i j : Fin 3) (c₀ c₁ c₂ : ℝ) {n : WithTop ℕ∞} :
    ContDiff ℝ n (softRatio i j c₀ c₁ c₂) := by
  have hi : ContDiff ℝ n (fun θ : Fin 3 → ℝ => Real.exp (θ i)) :=
    Real.contDiff_exp.comp (contDiff_apply ℝ (fun _ : Fin 3 => ℝ) i)
  have hj : ContDiff ℝ n (fun θ : Fin 3 → ℝ => Real.exp (θ j)) :=
    Real.contDiff_exp.comp (contDiff_apply ℝ (fun _ : Fin 3 => ℝ) j)
  have hN : ContDiff ℝ n
      (fun θ : Fin 3 → ℝ => c₀ * Real.exp (θ i) + c₁ * Real.exp (θ j) + c₂) :=
    ((contDiff_const.mul hi).add (contDiff_const.mul hj)).add contDiff_const
  have hZ : ContDiff ℝ n (fun θ : Fin 3 → ℝ => Real.exp (θ i) + Real.exp (θ j) + 1) :=
    (hi.add hj).add contDiff_const
  exact hN.div hZ (fun θ => by positivity)

/-- Explicit Fréchet derivative of `softRatio` at an arbitrary point. -/
lemma hasFDerivAt_softRatio (i j : Fin 3) (c₀ c₁ c₂ : ℝ) (θ : Fin 3 → ℝ) :
    HasFDerivAt (softRatio i j c₀ c₁ c₂)
      ((c₀ * Real.exp (θ i) + c₁ * Real.exp (θ j) + c₂) •
          ((-((Real.exp (θ i) + Real.exp (θ j) + 1) ^ 2)⁻¹) •
            (Real.exp (θ i) • ContinuousLinearMap.proj (R := ℝ) (φ := fun _ : Fin 3 => ℝ) i +
              Real.exp (θ j) • ContinuousLinearMap.proj (R := ℝ) (φ := fun _ : Fin 3 => ℝ) j)) +
        (Real.exp (θ i) + Real.exp (θ j) + 1)⁻¹ •
          (c₀ • (Real.exp (θ i) • ContinuousLinearMap.proj (R := ℝ) (φ := fun _ : Fin 3 => ℝ) i) +
            c₁ • (Real.exp (θ j) •
              ContinuousLinearMap.proj (R := ℝ) (φ := fun _ : Fin 3 => ℝ) j))) θ := by
  have hi : HasFDerivAt (fun θ : Fin 3 → ℝ => Real.exp (θ i))
      (Real.exp (θ i) • ContinuousLinearMap.proj (R := ℝ) (φ := fun _ : Fin 3 => ℝ) i) θ :=
    (hasFDerivAt_apply (𝕜 := ℝ) i θ).exp
  have hj : HasFDerivAt (fun θ : Fin 3 → ℝ => Real.exp (θ j))
      (Real.exp (θ j) • ContinuousLinearMap.proj (R := ℝ) (φ := fun _ : Fin 3 => ℝ) j) θ :=
    (hasFDerivAt_apply (𝕜 := ℝ) j θ).exp
  have hN := ((hi.const_mul c₀).add (hj.const_mul c₁)).add_const c₂
  have hZ := (hi.add hj).add_const (1 : ℝ)
  have hZne : Real.exp (θ i) + Real.exp (θ j) + 1 ≠ 0 := by positivity
  have hZinv := (hasDerivAt_inv hZne).comp_hasFDerivAt θ hZ
  have h := hN.mul hZinv
  refine h.congr_fderiv ?_ |>.congr_of_eventuallyEq ?_
  · rfl
  · exact Filter.Eventually.of_forall fun x => by
      simp only [softRatio, div_eq_mul_inv]
      rfl

/-- Directional derivatives of `softRatio` at the origin. -/
lemma fderiv_softRatio_zero (i j : Fin 3) (c₀ c₁ c₂ : ℝ) (v : Fin 3 → ℝ) :
    fderiv ℝ (softRatio i j c₀ c₁ c₂) 0 v =
      ((2 * c₀ - c₁ - c₂) * v i + (2 * c₁ - c₀ - c₂) * v j) / 9 := by
  rw [(hasFDerivAt_softRatio i j c₀ c₁ c₂ 0).fderiv]
  simp only [Pi.zero_apply, Real.exp_zero, add_apply,
    smul_apply, ContinuousLinearMap.proj_apply, smul_eq_mul]
  ring

lemma softRatio_zero (i j : Fin 3) (c₀ c₁ c₂ : ℝ) :
    softRatio i j c₀ c₁ c₂ 0 = (c₀ + c₁ + c₂) / 3 := by
  simp only [softRatio, Pi.zero_apply, Real.exp_zero]
  ring

/-! ## Smoothness and first-order data of the four expectations -/

lemma contDiff_J1 {n : WithTop ℕ∞} : ContDiff ℝ n J1 := J1_eq ▸ contDiff_softRatio 0 1 1 0 0
lemma contDiff_EL1 {n : WithTop ℕ∞} : ContDiff ℝ n EL1 := EL1_eq ▸ contDiff_softRatio 0 1 1 2 3
lemma contDiff_J2 {n : WithTop ℕ∞} : ContDiff ℝ n J2 := J2_eq ▸ contDiff_softRatio 1 2 1 0 0
lemma contDiff_EL2 {n : WithTop ℕ∞} : ContDiff ℝ n EL2 := EL2_eq ▸ contDiff_softRatio 1 2 3 1 2

lemma J1_zero : J1 0 = 1 / 3 := by rw [J1_eq, softRatio_zero]; norm_num
lemma EL1_zero : EL1 0 = 2 := by rw [EL1_eq, softRatio_zero]; norm_num
lemma J2_zero : J2 0 = 1 / 3 := by rw [J2_eq, softRatio_zero]; norm_num
lemma EL2_zero : EL2 0 = 2 := by rw [EL2_eq, softRatio_zero]; norm_num

/-- `dJ1(0) = (2/9, -1/9, 0)`. -/
lemma fderiv_J1_zero (v : Fin 3 → ℝ) : fderiv ℝ J1 0 v = (2 * v 0 - v 1) / 9 := by
  rw [J1_eq, fderiv_softRatio_zero]; ring

/-- `dEL1(0) = (-1/3, 0, 0)`. -/
lemma fderiv_EL1_zero (v : Fin 3 → ℝ) : fderiv ℝ EL1 0 v = -(v 0) / 3 := by
  rw [EL1_eq, fderiv_softRatio_zero]; ring

/-- `dJ2(0) = (0, 2/9, -1/9)`. -/
lemma fderiv_J2_zero (v : Fin 3 → ℝ) : fderiv ℝ J2 0 v = (2 * v 1 - v 2) / 9 := by
  rw [J2_eq, fderiv_softRatio_zero]; ring

/-- `dEL2(0) = (0, 1/3, -1/3)`. -/
lemma fderiv_EL2_zero (v : Fin 3 → ℝ) : fderiv ℝ EL2 0 v = (v 1 - v 2) / 3 := by
  rw [EL2_eq, fderiv_softRatio_zero]; ring

/-- A `C²` real function on `ℝ³` has a differentiable gradient. -/
lemma hasFDerivAt_fderiv_of_contDiff {f : (Fin 3 → ℝ) → ℝ} (hf : ContDiff ℝ 2 f)
    (θ : Fin 3 → ℝ) : HasFDerivAt (fderiv ℝ f) (fderiv ℝ (fderiv ℝ f) θ) θ :=
  ((hf.fderiv_right (m := 1) (by norm_num)).differentiable (by norm_num) θ).hasFDerivAt

/-- A `C²` real function on `ℝ³` has a symmetric Hessian. -/
lemma hessian_symm_of_contDiff {f : (Fin 3 → ℝ) → ℝ} (hf : ContDiff ℝ 2 f)
    (θ v w : Fin 3 → ℝ) :
    fderiv ℝ (fderiv ℝ f) θ v w = fderiv ℝ (fderiv ℝ f) θ w v :=
  hf.contDiffAt.isSymmSndFDerivAt (by simp [minSmoothness_of_isRCLikeNormedField]) v w

/-! ## The frozen-multiplier 1-form: derivative and curl -/

/-- Explicit Fréchet derivative of `θ ↦ ω_naive β θ` at an arbitrary point. -/
lemma hasFDerivAt_ω_naive (β : ℝ) (θ : Fin 3 → ℝ) :
    HasFDerivAt (ω_naive β)
      ((1 / 2 : ℝ) •
        ((fderiv ℝ (fderiv ℝ J1) θ -
            ((β * J1 θ) • fderiv ℝ (fderiv ℝ EL1) θ +
              (β • fderiv ℝ J1 θ).smulRight (fderiv ℝ EL1 θ))) +
          (fderiv ℝ (fderiv ℝ J2) θ -
            ((β * J2 θ) • fderiv ℝ (fderiv ℝ EL2) θ +
              (β • fderiv ℝ J2 θ).smulRight (fderiv ℝ EL2 θ))))) θ := by
  have hJ1 : HasFDerivAt (fun θ => β * J1 θ) (β • fderiv ℝ J1 θ) θ :=
    ((contDiff_J1 (n := 2)).differentiable (by norm_num) θ).hasFDerivAt.const_mul β
  have hJ2 : HasFDerivAt (fun θ => β * J2 θ) (β • fderiv ℝ J2 θ) θ :=
    ((contDiff_J2 (n := 2)).differentiable (by norm_num) θ).hasFDerivAt.const_mul β
  have h1 := hasFDerivAt_fderiv_of_contDiff (contDiff_J1 (n := 2)) θ
  have h2 := hasFDerivAt_fderiv_of_contDiff (contDiff_EL1 (n := 2)) θ
  have h3 := hasFDerivAt_fderiv_of_contDiff (contDiff_J2 (n := 2)) θ
  have h4 := hasFDerivAt_fderiv_of_contDiff (contDiff_EL2 (n := 2)) θ
  exact ((h1.sub (hJ1.smul h2)).add (h3.sub (hJ2.smul h4))).const_smul (1 / 2 : ℝ)

lemma differentiableAt_ω_naive (β : ℝ) (θ : Fin 3 → ℝ) : DifferentiableAt ℝ (ω_naive β) θ :=
  (hasFDerivAt_ω_naive β θ).differentiableAt

/-- **Curl of the frozen-multiplier form, everywhere**:
`dω_naive = −(β/2) (dJ1 ∧ dEL1 + dJ2 ∧ dEL2)`.  The Hessian terms cancel by symmetry; only the
un-differentiated multiplier survives. -/
lemma curl3_ω_naive (β : ℝ) (θ : Fin 3 → ℝ) (a b : Fin 3) :
    curl3 (ω_naive β) θ a b =
      -(β / 2) *
        ((fderiv ℝ J1 θ (Pi.single a 1) * fderiv ℝ EL1 θ (Pi.single b 1) -
            fderiv ℝ J1 θ (Pi.single b 1) * fderiv ℝ EL1 θ (Pi.single a 1)) +
          (fderiv ℝ J2 θ (Pi.single a 1) * fderiv ℝ EL2 θ (Pi.single b 1) -
            fderiv ℝ J2 θ (Pi.single b 1) * fderiv ℝ EL2 θ (Pi.single a 1))) := by
  have s1 := hessian_symm_of_contDiff (contDiff_J1 (n := 2)) θ (Pi.single a 1) (Pi.single b 1)
  have s2 := hessian_symm_of_contDiff (contDiff_EL1 (n := 2)) θ (Pi.single a 1) (Pi.single b 1)
  have s3 := hessian_symm_of_contDiff (contDiff_J2 (n := 2)) θ (Pi.single a 1) (Pi.single b 1)
  have s4 := hessian_symm_of_contDiff (contDiff_EL2 (n := 2)) θ (Pi.single a 1) (Pi.single b 1)
  unfold curl3
  rw [(hasFDerivAt_ω_naive β θ).fderiv]
  simp only [add_apply, sub_apply,
    smul_apply, ContinuousLinearMap.smulRight_apply, smul_eq_mul]
  linear_combination (1 / 2 : ℝ) * s1 - (β * J1 θ / 2) * s2 + (1 / 2 : ℝ) * s3 -
    (β * J2 θ / 2) * s4

/-- The frozen-multiplier form at the origin, as an explicit linear functional. -/
lemma ω_naive_zero_apply (β : ℝ) (v : Fin 3 → ℝ) :
    ω_naive β 0 v = ((2 + β) * v 0 + (1 - β) * v 1 + (-1 + β) * v 2) / 18 := by
  simp only [ω_naive, add_apply, sub_apply,
    smul_apply, smul_eq_mul, fderiv_J1_zero, fderiv_EL1_zero,
    fderiv_J2_zero, fderiv_EL2_zero, J1_zero, J2_zero]
  ring

/-! ## Theorem 1: exact closed-form values at the origin -/

/-- **M3.1.** At `θ = 0` (where `p1 = p2 = (1/3, 1/3, 1/3)`), for every `β`:
`ω_naive β 0 = ((2+β)/18, (1−β)/18, (−1+β)/18)` and
`(c₁₂, c₂₀, c₀₁) = (β/54, 0, β/54)`. -/
theorem M3_1_TwoContextNaiveExactValuesAtZero (β : ℝ) :
    ω_naive β 0 (Pi.single 0 1) = (2 + β) / 18 ∧
    ω_naive β 0 (Pi.single 1 1) = (1 - β) / 18 ∧
    ω_naive β 0 (Pi.single 2 1) = (-1 + β) / 18 ∧
    curl3 (ω_naive β) 0 1 2 = β / 54 ∧
    curl3 (ω_naive β) 0 2 0 = 0 ∧
    curl3 (ω_naive β) 0 0 1 = β / 54 := by
  refine ⟨?_, ?_, ?_, ?_, ?_, ?_⟩
  · rw [ω_naive_zero_apply]; simp
  · rw [ω_naive_zero_apply]; simp
  · rw [ω_naive_zero_apply]; simp
  · rw [curl3_ω_naive]
    simp only [fderiv_J1_zero, fderiv_EL1_zero, fderiv_J2_zero, fderiv_EL2_zero]
    simp
    ring
  · rw [curl3_ω_naive]
    simp only [fderiv_J1_zero, fderiv_EL1_zero, fderiv_J2_zero, fderiv_EL2_zero]
    simp
  · rw [curl3_ω_naive]
    simp only [fderiv_J1_zero, fderiv_EL1_zero, fderiv_J2_zero, fderiv_EL2_zero]
    simp
    ring

/-! ## Theorem 2: the exact Frobenius 3-form at the origin -/

/-- **M3.2.** `ω ∧ dω = β (2β + 1) / 972` at the origin, for every `β`. -/
theorem M3_2_TwoContextNaiveExactFrobenius (β : ℝ) :
    frob3 (ω_naive β) 0 = β * (2 * β + 1) / 972 := by
  obtain ⟨h0, h1, h2, h12, h20, h01⟩ := M3_1_TwoContextNaiveExactValuesAtZero β
  unfold frob3
  rw [h0, h1, h2, h12, h20, h01]
  ring

/-! ## Theorem 3: no potential and no integrating factor, for every `β > 0` -/

/-- **Frobenius obstruction (easy direction), pointwise.**  If near `0` a differentiable 1-form
`ω` satisfies `dU = μ ω` with `U` of class `C²` at `0`, `μ` differentiable at `0` and
`μ 0 ≠ 0`, then `ω ∧ dω` vanishes at `0`. -/
lemma frob3_eq_zero_of_integratingFactor
    (ω : (Fin 3 → ℝ) → ((Fin 3 → ℝ) →L[ℝ] ℝ)) (hω : DifferentiableAt ℝ ω 0)
    (μ U : (Fin 3 → ℝ) → ℝ) (hμ : DifferentiableAt ℝ μ 0) (hμ0 : μ 0 ≠ 0)
    (hU : ContDiffAt ℝ 2 U 0) (h : ∀ᶠ θ in nhds 0, fderiv ℝ U θ = μ θ • ω θ) :
    frob3 ω 0 = 0 := by
  have hE : fderiv ℝ U =ᶠ[𝓝 0] fun θ => μ θ • ω θ := h
  have hD : fderiv ℝ (fderiv ℝ U) 0 =
      μ 0 • fderiv ℝ ω 0 + (fderiv ℝ μ 0).smulRight (ω 0) := by
    rw [hE.fderiv_eq]
    exact (hμ.hasFDerivAt.smul hω.hasFDerivAt).fderiv
  have hsymm : IsSymmSndFDerivAt ℝ U 0 :=
    hU.isSymmSndFDerivAt (by simp [minSmoothness_of_isRCLikeNormedField])
  have key : ∀ a b : Fin 3, μ 0 * curl3 ω 0 a b =
      fderiv ℝ μ 0 (Pi.single b 1) * ω 0 (Pi.single a 1) -
        fderiv ℝ μ 0 (Pi.single a 1) * ω 0 (Pi.single b 1) := by
    intro a b
    have hs := hsymm (Pi.single a 1) (Pi.single b 1)
    rw [hD] at hs
    simp only [add_apply, smul_apply,
      ContinuousLinearMap.smulRight_apply, smul_eq_mul] at hs
    unfold curl3
    linear_combination hs
  have hzero : μ 0 * frob3 ω 0 = 0 := by
    unfold frob3
    linear_combination ω 0 (Pi.single 0 1) * key 1 2 + ω 0 (Pi.single 1 1) * key 2 0 +
      ω 0 (Pi.single 2 1) * key 0 1
  exact (mul_eq_zero.mp hzero).resolve_left hμ0

/-- **M3.3.** For EVERY `β > 0` the Frobenius 3-form of the frozen-multiplier 1-form is strictly
positive at the origin, and consequently there is no local `C²` function `U` and differentiable
nonvanishing factor `μ` with `dU = μ · ω_naive β` near `0`.  Taking `μ ≡ 1` rules out a local
potential; general `μ` rules out any local integrating factor. -/
theorem M3_3_TwoContextNaiveUniversalNoPotentialOrIntegratingFactor (β : ℝ) (hβ : 0 < β) :
    0 < frob3 (ω_naive β) 0 ∧
    ¬ ∃ (μ : (Fin 3 → ℝ) → ℝ) (U : (Fin 3 → ℝ) → ℝ),
        DifferentiableAt ℝ μ 0 ∧ μ 0 ≠ 0 ∧ ContDiffAt ℝ 2 U 0 ∧
        ∀ᶠ θ in nhds 0, fderiv ℝ U θ = μ θ • ω_naive β θ := by
  have hpos : 0 < frob3 (ω_naive β) 0 := by
    rw [M3_2_TwoContextNaiveExactFrobenius]
    positivity
  refine ⟨hpos, ?_⟩
  rintro ⟨μ, U, hμ, hμ0, hU, h⟩
  have hz := frob3_eq_zero_of_integratingFactor (ω_naive β) (differentiableAt_ω_naive β 0)
    μ U hμ hμ0 hU h
  exact hpos.ne' hz

/-- Corollary of M3.3 with `μ ≡ 1`: no local `C²` potential for any `β > 0`. -/
theorem M3_3_corollary_noLocalPotential (β : ℝ) (hβ : 0 < β) :
    ¬ ∃ U : (Fin 3 → ℝ) → ℝ, ContDiffAt ℝ 2 U 0 ∧
        ∀ᶠ θ in nhds 0, fderiv ℝ U θ = ω_naive β θ := by
  rintro ⟨U, hU, h⟩
  refine (M3_3_TwoContextNaiveUniversalNoPotentialOrIntegratingFactor β hβ).2
    ⟨fun _ => 1, U, differentiableAt_const _, one_ne_zero, hU, ?_⟩
  filter_upwards [h] with θ hθ
  rw [hθ, one_smul]

/-! ## Theorem 4: the product-rule-corrected form is globally exact -/

lemma hasFDerivAt_U_exact (β : ℝ) (θ : Fin 3 → ℝ) :
    HasFDerivAt (U_exact β) (ω_exact β θ) θ := by
  have hJ1 : HasFDerivAt J1 (fderiv ℝ J1 θ) θ :=
    ((contDiff_J1 (n := 2)).differentiable (by norm_num) θ).hasFDerivAt
  have hE1 : HasFDerivAt EL1 (fderiv ℝ EL1 θ) θ :=
    ((contDiff_EL1 (n := 2)).differentiable (by norm_num) θ).hasFDerivAt
  have hJ2 : HasFDerivAt J2 (fderiv ℝ J2 θ) θ :=
    ((contDiff_J2 (n := 2)).differentiable (by norm_num) θ).hasFDerivAt
  have hE2 : HasFDerivAt EL2 (fderiv ℝ EL2 θ) θ :=
    ((contDiff_EL2 (n := 2)).differentiable (by norm_num) θ).hasFDerivAt
  have h := ((hJ1.mul ((hE1.const_mul β).const_sub 1)).add
    (hJ2.mul ((hE2.const_mul β).const_sub 1))).const_mul (1 / 2 : ℝ)
  refine h.congr_fderiv ?_
  ext v
  simp only [ω_exact, add_apply, sub_apply,
    smul_apply, neg_apply, smul_eq_mul]
  ring

lemma contDiff_U_exact (β : ℝ) {n : WithTop ℕ∞} : ContDiff ℝ n (U_exact β) := by
  have h1 : ContDiff ℝ n (fun θ => J1 θ * (1 - β * EL1 θ)) :=
    contDiff_J1.mul (contDiff_const.sub (contDiff_const.mul contDiff_EL1))
  have h2 : ContDiff ℝ n (fun θ => J2 θ * (1 - β * EL2 θ)) :=
    contDiff_J2.mul (contDiff_const.sub (contDiff_const.mul contDiff_EL2))
  exact contDiff_const.mul (h1.add h2)

/-- `ω_exact β` is literally the differential of `U_exact β`. -/
lemma ω_exact_eq_fderiv (β : ℝ) : ω_exact β = fderiv ℝ (U_exact β) :=
  funext fun θ => (hasFDerivAt_U_exact β θ).fderiv.symm

/-- `dω_exact ≡ 0`. -/
lemma curl3_ω_exact (β : ℝ) (θ : Fin 3 → ℝ) (a b : Fin 3) : curl3 (ω_exact β) θ a b = 0 := by
  unfold curl3
  rw [ω_exact_eq_fderiv,
    hessian_symm_of_contDiff (contDiff_U_exact β (n := 2)) θ (Pi.single a 1) (Pi.single b 1)]
  exact sub_self _

/-- `ω_exact ∧ dω_exact ≡ 0`. -/
lemma frob3_ω_exact (β : ℝ) (θ : Fin 3 → ℝ) : frob3 (ω_exact β) θ = 0 := by
  simp [frob3, curl3_ω_exact]

/-- **M3.4.** For every `β` and every `θ`: `U_exact β` is a global `C²` (indeed `C^∞`)
potential of `ω_exact β`; hence `dω_exact ≡ 0` and `ω_exact ∧ dω_exact ≡ 0`. -/
theorem M3_4_TwoContextExactPotentialGlobal (β : ℝ) (θ : Fin 3 → ℝ) :
    HasFDerivAt (U_exact β) (ω_exact β θ) θ ∧
    ContDiff ℝ 2 (U_exact β) ∧
    (∀ a b : Fin 3, curl3 (ω_exact β) θ a b = 0) ∧
    frob3 (ω_exact β) θ = 0 :=
  ⟨hasFDerivAt_U_exact β θ, contDiff_U_exact β, curl3_ω_exact β θ, frob3_ω_exact β θ⟩

end PureMathWave10.M3
