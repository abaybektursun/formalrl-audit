/-
  PureMathWave10 / W10_1 : Submersion pullback obstruction.

  Pullback naturality of the exterior derivative (`curl2`) and of the Frobenius
  3-form (`frob3`) of a 1-form under a `C^2` map between real normed spaces, the
  resulting transfer of the "no potential" / "no integrating factor" obstructions
  along submersions, and surjectivity of the derivative of the exponential simplex
  coordinate map.
-/
import Mathlib.Analysis.Calculus.FDeriv.Symmetric
import Mathlib.Analysis.Calculus.FDeriv.CompCLM
import Mathlib.Analysis.Calculus.FDeriv.Prod
import Mathlib.Analysis.Calculus.ContDiff.Operations
import Mathlib.Analysis.Calculus.Deriv.Inv
import Mathlib.Analysis.SpecialFunctions.ExpDeriv
import Mathlib.Algebra.BigOperators.Fin
import Mathlib.Tactic.FieldSimp
import Mathlib.Tactic.LinearCombination
import Mathlib.Tactic.Ring
import Mathlib.Tactic.NormNum

set_option autoImplicit false
set_option relaxedAutoImplicit false

noncomputable section

namespace PureMathWave10.M1

open Filter

variable {E : Type*} [NormedAddCommGroup E] [NormedSpace ℝ E]
variable {F : Type*} [NormedAddCommGroup F] [NormedSpace ℝ F]

/-! ### Definitions -/

/-- Pullback of a 1-form `ω` on `F` along `φ : E → F`. -/
def pullbackOneForm (φ : E → F) (ω : F → (F →L[ℝ] ℝ)) (x : E) : E →L[ℝ] ℝ :=
  (ω (φ x)).comp (fderiv ℝ φ x)

/-- The exterior derivative `dω` of a 1-form, evaluated at `p` on `(u, v)`. -/
def curl2 (ω : F → (F →L[ℝ] ℝ)) (p u v : F) : ℝ :=
  fderiv ℝ ω p u v - fderiv ℝ ω p v u

/-- The Frobenius 3-form `ω ∧ dω`, evaluated at `p` on `(u, v, w)`. -/
def frob3 (ω : F → (F →L[ℝ] ℝ)) (p u v w : F) : ℝ :=
  ω p u * curl2 ω p v w + ω p v * curl2 ω p w u + ω p w * curl2 ω p u v

/-! ### Derivative of the pulled-back 1-form -/

/-- The pulled-back 1-form is differentiable at `x₀`, with an explicit derivative given by the
product rule for the bilinear composition map `ContinuousLinearMap.compL`. -/
theorem hasFDerivAt_pullbackOneForm {φ : E → F} {ω : F → (F →L[ℝ] ℝ)} {x₀ : E}
    {Dω : F →L[ℝ] F →L[ℝ] ℝ}
    (hφ : ContDiffAt ℝ 2 φ x₀) (hω : HasFDerivAt ω Dω (φ x₀)) :
    HasFDerivAt (pullbackOneForm φ ω)
      ((ContinuousLinearMap.compL ℝ E F ℝ (ω (φ x₀))).comp (fderiv ℝ (fderiv ℝ φ) x₀) +
        ((ContinuousLinearMap.compL ℝ E F ℝ).flip (fderiv ℝ φ x₀)).comp
          (Dω.comp (fderiv ℝ φ x₀))) x₀ := by
  have hφ1 : HasFDerivAt φ (fderiv ℝ φ x₀) x₀ :=
    (hφ.differentiableAt (by norm_num)).hasFDerivAt
  have hd : HasFDerivAt (fderiv ℝ φ) (fderiv ℝ (fderiv ℝ φ) x₀) x₀ :=
    ((hφ.fderiv_right (m := 1) (by norm_num)).differentiableAt (by norm_num)).hasFDerivAt
  have hc : HasFDerivAt (fun x => ω (φ x)) (Dω.comp (fderiv ℝ φ x₀)) x₀ := hω.comp x₀ hφ1
  exact hc.clm_comp hd

/-- Explicit formula for the derivative of the pulled-back 1-form: a second-derivative term
(symmetric in `u, v`) plus the pulled-back derivative of `ω`. -/
theorem fderiv_pullbackOneForm_apply {φ : E → F} {ω : F → (F →L[ℝ] ℝ)} {x₀ : E}
    {Dω : F →L[ℝ] F →L[ℝ] ℝ}
    (hφ : ContDiffAt ℝ 2 φ x₀) (hω : HasFDerivAt ω Dω (φ x₀)) (u v : E) :
    fderiv ℝ (pullbackOneForm φ ω) x₀ u v =
      ω (φ x₀) (fderiv ℝ (fderiv ℝ φ) x₀ u v) + Dω (fderiv ℝ φ x₀ u) (fderiv ℝ φ x₀ v) := by
  rw [(hasFDerivAt_pullbackOneForm hφ hω).fderiv]
  simp

/-- Value of the pulled-back 1-form at a point. -/
theorem pullbackOneForm_apply (φ : E → F) (ω : F → (F →L[ℝ] ℝ)) (x u : E) :
    pullbackOneForm φ ω x u = ω (φ x) (fderiv ℝ φ x u) := rfl

/-! ### M1.1 : naturality of the exterior derivative -/

/-- **Pullback naturality of `d`.** `d(φ^* ω) = φ^*(dω)` at `x₀` for `φ` of class `C^2` at `x₀`
and `ω` differentiable at `φ x₀`. -/
theorem M1_1_PullbackExteriorDerivEq {φ : E → F} {ω : F → (F →L[ℝ] ℝ)} {x₀ : E}
    {Dω : F →L[ℝ] F →L[ℝ] ℝ}
    (hφ : ContDiffAt ℝ 2 φ x₀) (hω : HasFDerivAt ω Dω (φ x₀)) (u v : E) :
    curl2 (pullbackOneForm φ ω) x₀ u v =
      curl2 ω (φ x₀) (fderiv ℝ φ x₀ u) (fderiv ℝ φ x₀ v) := by
  have hsymm : fderiv ℝ (fderiv ℝ φ) x₀ u v = fderiv ℝ (fderiv ℝ φ) x₀ v u :=
    (hφ.isSymmSndFDerivAt (by simp)).eq u v
  unfold curl2
  rw [fderiv_pullbackOneForm_apply hφ hω, fderiv_pullbackOneForm_apply hφ hω, hω.fderiv, hsymm]
  ring

/-! ### M1.2 : naturality of the Frobenius 3-form -/

/-- **Pullback naturality of `ω ∧ dω`.** -/
theorem M1_2_PullbackFrobeniusEq {φ : E → F} {ω : F → (F →L[ℝ] ℝ)} {x₀ : E}
    {Dω : F →L[ℝ] F →L[ℝ] ℝ}
    (hφ : ContDiffAt ℝ 2 φ x₀) (hω : HasFDerivAt ω Dω (φ x₀)) (u v w : E) :
    frob3 (pullbackOneForm φ ω) x₀ u v w =
      frob3 ω (φ x₀) (fderiv ℝ φ x₀ u) (fderiv ℝ φ x₀ v) (fderiv ℝ φ x₀ w) := by
  unfold frob3
  rw [M1_1_PullbackExteriorDerivEq hφ hω, M1_1_PullbackExteriorDerivEq hφ hω,
    M1_1_PullbackExteriorDerivEq hφ hω]
  simp only [pullbackOneForm_apply]

/-! ### Obstructions for a general 1-form -/

/-- A 1-form that agrees near `x₀` with the derivative of a `C^2` function is closed at `x₀`. -/
theorem curl2_eq_zero_of_potential {α : E → (E →L[ℝ] ℝ)} {x₀ : E} {U : E → ℝ}
    (hU : ContDiffAt ℝ 2 U x₀) (hev : ∀ᶠ x in nhds x₀, fderiv ℝ U x = α x) (u v : E) :
    curl2 α x₀ u v = 0 := by
  have hD : fderiv ℝ (fderiv ℝ U) x₀ = fderiv ℝ α x₀ := Filter.EventuallyEq.fderiv_eq hev
  have hsymm : fderiv ℝ (fderiv ℝ U) x₀ u v = fderiv ℝ (fderiv ℝ U) x₀ v u :=
    (hU.isSymmSndFDerivAt (by simp)).eq u v
  unfold curl2
  rw [← hD, hsymm, sub_self]

/-- A differentiable 1-form admitting near `x₀` a differentiable integrating factor `μ` with
`μ x₀ ≠ 0` and a `C^2` potential has vanishing Frobenius 3-form at `x₀`. -/
theorem frob3_eq_zero_of_integratingFactor {α : E → (E →L[ℝ] ℝ)} {x₀ : E}
    {Dα : E →L[ℝ] E →L[ℝ] ℝ} (hα : HasFDerivAt α Dα x₀) {μ U : E → ℝ}
    (hμ : DifferentiableAt ℝ μ x₀) (hμ0 : μ x₀ ≠ 0) (hU : ContDiffAt ℝ 2 U x₀)
    (hev : ∀ᶠ x in nhds x₀, fderiv ℝ U x = μ x • α x) (u v w : E) :
    frob3 α x₀ u v w = 0 := by
  have hD : fderiv ℝ (fderiv ℝ U) x₀ =
      μ x₀ • Dα + (fderiv ℝ μ x₀).smulRight (α x₀) := by
    rw [Filter.EventuallyEq.fderiv_eq hev]
    exact (hμ.hasFDerivAt.fun_smul hα).fderiv
  have hsymm : ∀ a b : E, fderiv ℝ (fderiv ℝ U) x₀ a b = fderiv ℝ (fderiv ℝ U) x₀ b a :=
    fun a b => (hU.isSymmSndFDerivAt (by simp)).eq a b
  have key : ∀ a b : E, μ x₀ * curl2 α x₀ a b =
      fderiv ℝ μ x₀ b * α x₀ a - fderiv ℝ μ x₀ a * α x₀ b := by
    intro a b
    have h := hsymm a b
    rw [hD] at h
    simp only [add_apply, smul_apply,
      ContinuousLinearMap.smulRight_apply, smul_eq_mul] at h
    unfold curl2
    rw [hα.fderiv]
    linear_combination h
  have hzero : μ x₀ * frob3 α x₀ u v w = 0 := by
    unfold frob3
    linear_combination (α x₀ u) * key v w + (α x₀ v) * key w u + (α x₀ w) * key u v
  exact (mul_eq_zero.mp hzero).resolve_left hμ0

/-! ### M1.3 : submersions transfer the "no `C^2` potential" obstruction -/

/-- **Non-closedness is transferred along a submersion**, and obstructs local `C^2` potentials
of the pulled-back 1-form. -/
theorem M1_3_SubmersionTransfersNoC2Potential {φ : E → F} {ω : F → (F →L[ℝ] ℝ)} {x₀ : E}
    {Dω : F →L[ℝ] F →L[ℝ] ℝ}
    (hφ : ContDiffAt ℝ 2 φ x₀) (hω : HasFDerivAt ω Dω (φ x₀))
    (hsurj : Function.Surjective (fderiv ℝ φ x₀))
    (hcurl : ∃ v₁ v₂ : F, curl2 ω (φ x₀) v₁ v₂ ≠ 0) :
    (∃ u₁ u₂ : E, curl2 (pullbackOneForm φ ω) x₀ u₁ u₂ ≠ 0) ∧
      ¬ ∃ U : E → ℝ, ContDiffAt ℝ 2 U x₀ ∧
        ∀ᶠ x in nhds x₀, fderiv ℝ U x = pullbackOneForm φ ω x := by
  obtain ⟨v₁, v₂, hv⟩ := hcurl
  obtain ⟨u₁, rfl⟩ := hsurj v₁
  obtain ⟨u₂, rfl⟩ := hsurj v₂
  have hne : curl2 (pullbackOneForm φ ω) x₀ u₁ u₂ ≠ 0 := by
    rw [M1_1_PullbackExteriorDerivEq hφ hω]
    exact hv
  refine ⟨⟨u₁, u₂, hne⟩, ?_⟩
  rintro ⟨U, hU, hev⟩
  exact hne (curl2_eq_zero_of_potential hU hev u₁ u₂)

/-! ### M1.4 : submersions transfer the "no integrating factor" obstruction -/

/-- **The Frobenius obstruction is transferred along a submersion**, and obstructs local
integrating factors of the pulled-back 1-form. -/
theorem M1_4_SubmersionTransfersNoIntegratingFactor {φ : E → F} {ω : F → (F →L[ℝ] ℝ)} {x₀ : E}
    {Dω : F →L[ℝ] F →L[ℝ] ℝ}
    (hφ : ContDiffAt ℝ 2 φ x₀) (hω : HasFDerivAt ω Dω (φ x₀))
    (hsurj : Function.Surjective (fderiv ℝ φ x₀))
    (hfrob : ∃ v₁ v₂ v₃ : F, frob3 ω (φ x₀) v₁ v₂ v₃ ≠ 0) :
    (∃ u₁ u₂ u₃ : E, frob3 (pullbackOneForm φ ω) x₀ u₁ u₂ u₃ ≠ 0) ∧
      ¬ ∃ (μ : E → ℝ) (U : E → ℝ), DifferentiableAt ℝ μ x₀ ∧ μ x₀ ≠ 0 ∧ ContDiffAt ℝ 2 U x₀ ∧
        ∀ᶠ x in nhds x₀, fderiv ℝ U x = μ x • pullbackOneForm φ ω x := by
  obtain ⟨v₁, v₂, v₃, hv⟩ := hfrob
  obtain ⟨u₁, rfl⟩ := hsurj v₁
  obtain ⟨u₂, rfl⟩ := hsurj v₂
  obtain ⟨u₃, rfl⟩ := hsurj v₃
  have hne : frob3 (pullbackOneForm φ ω) x₀ u₁ u₂ u₃ ≠ 0 := by
    rw [M1_2_PullbackFrobeniusEq hφ hω]
    exact hv
  refine ⟨⟨u₁, u₂, u₃, hne⟩, ?_⟩
  rintro ⟨μ, U, hμ, hμ0, hU, hev⟩
  exact hne (frob3_eq_zero_of_integratingFactor (hasFDerivAt_pullbackOneForm hφ hω)
    hμ hμ0 hU hev u₁ u₂ u₃)

/-! ### M1.5 : the exponential simplex coordinate map is a `C^2` submersion -/

/-- The exponential (softmax) simplex coordinate map `ℝ^(n+1) → ℝ^n`, recording the first `n`
barycentric coordinates of the softmax of `z`. -/
def expSimplex (n : ℕ) (z : Fin (n + 1) → ℝ) : Fin n → ℝ :=
  fun i => Real.exp (z i.castSucc) / ∑ j : Fin (n + 1), Real.exp (z j)

/-- The partition function is positive. -/
theorem expSimplex_sum_pos (n : ℕ) (z : Fin (n + 1) → ℝ) :
    0 < ∑ j : Fin (n + 1), Real.exp (z j) :=
  Finset.sum_pos (fun j _ => Real.exp_pos (z j)) Finset.univ_nonempty

/-- The exponential simplex map is `C^2` (indeed smooth) everywhere. -/
theorem contDiffAt_expSimplex (n : ℕ) (z : Fin (n + 1) → ℝ) :
    ContDiffAt ℝ 2 (expSimplex n) z := by
  rw [contDiffAt_pi]
  intro i
  have hnum : ContDiffAt ℝ 2 (fun y : Fin (n + 1) → ℝ => Real.exp (y i.castSucc)) z :=
    (contDiffAt_apply (n := 2) ℝ (fun _ : Fin (n + 1) => ℝ) i.castSucc z).exp
  have hden : ContDiffAt ℝ 2
      (fun y : Fin (n + 1) → ℝ => ∑ j : Fin (n + 1), Real.exp (y j)) z :=
    ContDiffAt.sum (fun j _ => (contDiffAt_apply (n := 2) ℝ (fun _ : Fin (n + 1) => ℝ) j z).exp)
  exact hnum.fun_div hden (expSimplex_sum_pos n z).ne'

/-- Explicit derivative of each coordinate of the exponential simplex map. -/
theorem hasFDerivAt_expSimplex_apply (n : ℕ) (z : Fin (n + 1) → ℝ) (i : Fin n) :
    HasFDerivAt (fun y : Fin (n + 1) → ℝ => expSimplex n y i)
      (Real.exp (z i.castSucc) •
          (-((∑ j : Fin (n + 1), Real.exp (z j)) ^ 2)⁻¹ •
            ∑ j : Fin (n + 1), Real.exp (z j) •
              (ContinuousLinearMap.proj j : (Fin (n + 1) → ℝ) →L[ℝ] ℝ)) +
        (∑ j : Fin (n + 1), Real.exp (z j))⁻¹ •
          (Real.exp (z i.castSucc) •
            (ContinuousLinearMap.proj i.castSucc : (Fin (n + 1) → ℝ) →L[ℝ] ℝ))) z := by
  have hexp : ∀ k : Fin (n + 1),
      HasFDerivAt (fun y : Fin (n + 1) → ℝ => Real.exp (y k))
        (Real.exp (z k) • (ContinuousLinearMap.proj k : (Fin (n + 1) → ℝ) →L[ℝ] ℝ)) z :=
    fun k => (hasFDerivAt_apply (𝕜 := ℝ) k z).exp
  have hsum : HasFDerivAt (fun y : Fin (n + 1) → ℝ => ∑ j : Fin (n + 1), Real.exp (y j))
      (∑ j : Fin (n + 1), Real.exp (z j) •
        (ContinuousLinearMap.proj j : (Fin (n + 1) → ℝ) →L[ℝ] ℝ)) z :=
    HasFDerivAt.fun_sum (fun j _ => hexp j)
  have hZne : (∑ j : Fin (n + 1), Real.exp (z j)) ≠ 0 := (expSimplex_sum_pos n z).ne'
  have hinv : HasFDerivAt (fun y : Fin (n + 1) → ℝ => (∑ j : Fin (n + 1), Real.exp (y j))⁻¹)
      (-((∑ j : Fin (n + 1), Real.exp (z j)) ^ 2)⁻¹ •
        ∑ j : Fin (n + 1), Real.exp (z j) •
          (ContinuousLinearMap.proj j : (Fin (n + 1) → ℝ) →L[ℝ] ℝ)) z :=
    HasDerivAt.comp_hasFDerivAt (h₂ := fun y : ℝ => y⁻¹)
      (f := fun y : Fin (n + 1) → ℝ => ∑ j : Fin (n + 1), Real.exp (y j)) z
      (hasDerivAt_inv hZne) hsum
  have hmul := (hexp i.castSucc).mul hinv
  have hfun : (fun y : Fin (n + 1) → ℝ => expSimplex n y i) =
      fun y : Fin (n + 1) → ℝ =>
        Real.exp (y i.castSucc) * (∑ j : Fin (n + 1), Real.exp (y j))⁻¹ := by
    funext y
    simp only [expSimplex, div_eq_mul_inv]
  rw [hfun]
  exact hmul

/-- **The exponential simplex map is a `C^2` submersion at every point.** -/
theorem M1_5_ExpSimplexMapSurjective (n : ℕ) (z : Fin (n + 1) → ℝ) :
    ContDiffAt ℝ 2 (expSimplex n) z ∧ Function.Surjective (fderiv ℝ (expSimplex n) z) := by
  refine ⟨contDiffAt_expSimplex n z, ?_⟩
  intro v
  have hZ : 0 < ∑ j : Fin (n + 1), Real.exp (z j) := expSimplex_sum_pos n z
  have hdiff : HasFDerivAt (expSimplex n) (fderiv ℝ (expSimplex n) z) z :=
    ((contDiffAt_expSimplex n z).differentiableAt (by norm_num)).hasFDerivAt
  -- explicit right inverse
  let h : Fin (n + 1) → ℝ :=
    Fin.lastCases
      (-(∑ i : Fin n, v i) * (∑ j : Fin (n + 1), Real.exp (z j)) / Real.exp (z (Fin.last n)))
      (fun i => v i * (∑ j : Fin (n + 1), Real.exp (z j)) / Real.exp (z i.castSucc))
  have hlast : h (Fin.last n) =
      -(∑ i : Fin n, v i) * (∑ j : Fin (n + 1), Real.exp (z j)) / Real.exp (z (Fin.last n)) :=
    Fin.lastCases_last
  have hcast : ∀ i : Fin n, h i.castSucc =
      v i * (∑ j : Fin (n + 1), Real.exp (z j)) / Real.exp (z i.castSucc) :=
    fun i => Fin.lastCases_castSucc i
  have hmean : ∑ j : Fin (n + 1), Real.exp (z j) * h j = 0 := by
    rw [Fin.sum_univ_castSucc (fun j => Real.exp (z j) * h j), hlast]
    simp only [hcast]
    have h1 : ∀ i : Fin n, Real.exp (z i.castSucc) *
        (v i * (∑ j : Fin (n + 1), Real.exp (z j)) / Real.exp (z i.castSucc)) =
        v i * ∑ j : Fin (n + 1), Real.exp (z j) := by
      intro i
      field_simp
    have h2 : Real.exp (z (Fin.last n)) *
        (-(∑ i : Fin n, v i) * (∑ j : Fin (n + 1), Real.exp (z j)) / Real.exp (z (Fin.last n))) =
        -(∑ i : Fin n, v i) * ∑ j : Fin (n + 1), Real.exp (z j) := by
      field_simp
    rw [Finset.sum_congr rfl (fun i _ => h1 i), h2, ← Finset.sum_mul]
    ring
  refine ⟨h, ?_⟩
  funext i
  have hi := (hasFDerivAt_pi'.1 hdiff i).unique (hasFDerivAt_expSimplex_apply n z i)
  have hval := congrArg (fun L : (Fin (n + 1) → ℝ) →L[ℝ] ℝ => L h) hi
  simp only [ContinuousLinearMap.comp_apply, ContinuousLinearMap.proj_apply,
    add_apply, smul_apply,
    sum_apply, smul_eq_mul] at hval
  rw [hval, hmean, hcast i]
  have hne : Real.exp (z i.castSucc) ≠ 0 := (Real.exp_pos _).ne'
  field_simp
  ring

/-! ### M1.6 : the exponential simplex map transfers the Frobenius obstruction -/

/-- **Corollary of M1.4 and M1.5.** If a 1-form `ω` on `ℝ^n` has non-vanishing Frobenius 3-form
at the point `expSimplex n z`, then its pullback along the exponential simplex map has neither a
local `C^2` scalar potential nor a local non-vanishing differentiable integrating factor
near `z`. -/
theorem M1_6_ExpSimplexTransfersFrobeniusObstruction (n : ℕ) (z : Fin (n + 1) → ℝ)
    (ω : (Fin n → ℝ) → ((Fin n → ℝ) →L[ℝ] ℝ))
    (Dω : (Fin n → ℝ) →L[ℝ] (Fin n → ℝ) →L[ℝ] ℝ)
    (hω : HasFDerivAt ω Dω (expSimplex n z))
    (hfrob : ∃ v₁ v₂ v₃ : Fin n → ℝ, frob3 ω (expSimplex n z) v₁ v₂ v₃ ≠ 0) :
    (¬ ∃ U : (Fin (n + 1) → ℝ) → ℝ, ContDiffAt ℝ 2 U z ∧
        ∀ᶠ x in nhds z, fderiv ℝ U x = pullbackOneForm (expSimplex n) ω x) ∧
      ¬ ∃ (μ : (Fin (n + 1) → ℝ) → ℝ) (U : (Fin (n + 1) → ℝ) → ℝ),
        DifferentiableAt ℝ μ z ∧ μ z ≠ 0 ∧ ContDiffAt ℝ 2 U z ∧
          ∀ᶠ x in nhds z, fderiv ℝ U x = μ x • pullbackOneForm (expSimplex n) ω x := by
  obtain ⟨hC2, hsurj⟩ := M1_5_ExpSimplexMapSurjective n z
  have hno := (M1_4_SubmersionTransfersNoIntegratingFactor hC2 hω hsurj hfrob).2
  refine ⟨?_, hno⟩
  rintro ⟨U, hU, hev⟩
  refine hno ⟨fun _ => 1, U, differentiableAt_const _, one_ne_zero, hU, ?_⟩
  filter_upwards [hev] with x hx
  rw [hx, one_smul]

end PureMathWave10.M1
