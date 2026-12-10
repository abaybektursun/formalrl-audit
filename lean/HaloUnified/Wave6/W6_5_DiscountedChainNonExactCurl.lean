import Mathlib.Analysis.Calculus.Deriv.Prod
import Mathlib.Analysis.Calculus.Deriv.Inv
import Mathlib.Analysis.Calculus.ContDiff.Basic
import Mathlib.Tactic.NormNum
import Mathlib.Tactic.FieldSimp
import Mathlib.Analysis.SpecialFunctions.ExpDeriv
import Mathlib.Analysis.Calculus.FDeriv.Symmetric
import Mathlib.Tactic.Ring
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.Positivity

/-!
# M5 — Two-State Discounted Markov Chain: Non-Exact Vector Field Obstruction

Pure 2-variable calculus on `ℝ × ℝ` with logistic probabilities `sig(t) = 1 / (1 + exp(-t))`:
For `γ ∈ (0, 1)`, consider the 2-component vector field on `ℝ × ℝ`:
  `g1(x, y) = γ * sig(x) * (1 - sig(x)) * sig(y)`
  `g2(x, y) = sig(x) * sig(y) * (1 - sig(y))`
which differs from the exact derivative of `J_γ(x, y) = γ * sig(x) * sig(y)` solely by
omitting the outer `γ` factor in the second component.

We certify:
1. Exact curl identity at every `(x, y) ∈ ℝ × ℝ`:
   `∂g2/∂x - ∂g1/∂y = (1 - γ) * sig(x) * (1 - sig(x)) * sig(y) * (1 - sig(y))`.
2. Strict positivity of the curl everywhere on `ℝ × ℝ` whenever `γ < 1`, and exact value
   `(1 - γ) / 16` at `(0, 0)`.
3. Universal non-existence of a `C^2` scalar potential: for EVERY `γ < 1` and EVERY `(x0, y0) ∈ ℝ × ℝ`,
   there is NO function `U : ℝ × ℝ → ℝ` of class `C^2` at `(x0, y0)` whose derivative agrees
   with `(g1, g2)` in a neighborhood of `(x0, y0)`.
-/

namespace PureMathWave6.M5

noncomputable def sig (t : ℝ) : ℝ := 1 / (1 + Real.exp (-t))

noncomputable def undiscountedField (γ : ℝ) (z : ℝ × ℝ) : ℝ × ℝ :=
  (γ * sig z.1 * (1 - sig z.1) * sig z.2,
   sig z.1 * sig z.2 * (1 - sig z.2))

theorem M5_1_SigBounds (t : ℝ) : 0 < sig t ∧ sig t < 1 := by
  unfold sig
  have h := Real.exp_pos (-t)
  constructor
  · positivity
  · rw [div_lt_one (by positivity)]
    linarith

theorem M5_2_SigDeriv (t : ℝ) :
    HasDerivAt sig (sig t * (1 - sig t)) t := by
  have hpos : 0 < 1 + Real.exp (-t) := by positivity
  have h1 : HasDerivAt (fun t : ℝ => 1 + Real.exp (-t)) (Real.exp (-t) * (-1)) t :=
    ((hasDerivAt_id t).neg.exp).const_add 1
  have h2 := h1.inv hpos.ne'
  have e : sig = fun t : ℝ => (1 + Real.exp (-t))⁻¹ := by
    funext t; simp [sig]
  rw [e]
  convert h2 using 1
  field_simp
  ring

theorem M5_3_ExactCurlFormula (γ : ℝ) (z : ℝ × ℝ) :
    deriv (fun x => (undiscountedField γ (x, z.2)).2) z.1 -
      deriv (fun y => (undiscountedField γ (z.1, y)).1) z.2 =
    (1 - γ) * sig z.1 * (1 - sig z.1) * sig z.2 * (1 - sig z.2) := by
  have h1 : HasDerivAt (fun x => (undiscountedField γ (x, z.2)).2)
      (sig z.1 * (1 - sig z.1) * sig z.2 * (1 - sig z.2)) z.1 :=
    ((M5_2_SigDeriv z.1).mul_const (sig z.2)).mul_const (1 - sig z.2)
  have h2 : HasDerivAt (fun y => (undiscountedField γ (z.1, y)).1)
      (γ * sig z.1 * (1 - sig z.1) * (sig z.2 * (1 - sig z.2))) z.2 :=
    (M5_2_SigDeriv z.2).const_mul (γ * sig z.1 * (1 - sig z.1))
  rw [h1.deriv, h2.deriv]
  ring

theorem M5_4_CurlOriginValue (γ : ℝ) :
    deriv (fun x => (undiscountedField γ (x, 0)).2) 0 -
      deriv (fun y => (undiscountedField γ (0, y)).1) 0 =
    (1 - γ) / 16 := by
  have h := M5_3_ExactCurlFormula γ (0, 0)
  have s0 : sig 0 = 1 / 2 := by norm_num [sig]
  simp only [s0] at h
  rw [h]
  ring

/-- Schwarz symmetry in coordinates: if `f` and `g` agree near `z0` with the two
    coordinate derivatives of a `C^2` function, their cross derivatives coincide. -/
private lemma cross_deriv_eq {U : ℝ × ℝ → ℝ} {z0 : ℝ × ℝ} {f g : ℝ × ℝ → ℝ}
    (hU : ContDiffAt ℝ 2 U z0)
    (hf : ∀ᶠ z in nhds z0, fderiv ℝ U z (1, 0) = f z)
    (hg : ∀ᶠ z in nhds z0, fderiv ℝ U z (0, 1) = g z) :
    deriv (fun y => f (z0.1, y)) z0.2 = deriv (fun x => g (x, z0.2)) z0.1 := by
  have hd : DifferentiableAt ℝ (fderiv ℝ U) z0 :=
    (hU.fderiv_right (m := 1) (by norm_num)).differentiableAt (by norm_num)
  have hsymm : IsSymmSndFDerivAt ℝ U z0 := hU.isSymmSndFDerivAt (by simp)
  have key : ∀ (v : ℝ × ℝ) (h : ℝ × ℝ → ℝ), (∀ᶠ z in nhds z0, fderiv ℝ U z v = h z) →
      HasFDerivAt h ((ContinuousLinearMap.apply ℝ ℝ v).comp (fderiv ℝ (fderiv ℝ U) z0)) z0 := by
    intro v h hh
    have h0 := (ContinuousLinearMap.apply ℝ ℝ v).hasFDerivAt.comp z0 hd.hasFDerivAt
    exact h0.congr_of_eventuallyEq (hh.mono fun z hz => by simp [← hz])
  have c1 : HasDerivAt (fun y : ℝ => ((z0.1, y) : ℝ × ℝ)) ((0, 1) : ℝ × ℝ) z0.2 :=
    (hasDerivAt_const z0.2 z0.1).prodMk (hasDerivAt_id z0.2)
  have c2 : HasDerivAt (fun x : ℝ => ((x, z0.2) : ℝ × ℝ)) ((1, 0) : ℝ × ℝ) z0.1 :=
    (hasDerivAt_id z0.1).prodMk (hasDerivAt_const z0.1 z0.2)
  have d1 := HasFDerivAt.comp_hasDerivAt (f := fun y : ℝ => ((z0.1, y) : ℝ × ℝ)) z0.2
    (key (1, 0) f hf) c1
  have d2 := HasFDerivAt.comp_hasDerivAt (f := fun x : ℝ => ((x, z0.2) : ℝ × ℝ)) z0.1
    (key (0, 1) g hg) c2
  have e1 := d1.deriv
  have e2 := d2.deriv
  simp only [Function.comp_def] at e1 e2
  rw [e1, e2]
  simpa using hsymm (0, 1) (1, 0)

theorem M5_5_UniversalNoC2Potential {γ : ℝ} (hγ : γ < 1) (z0 : ℝ × ℝ) :
    ¬ ∃ U : ℝ × ℝ → ℝ,
        ContDiffAt ℝ 2 U z0 ∧
        ∀ᶠ z in nhds z0,
          fderiv ℝ U z (1, 0) = (undiscountedField γ z).1 ∧
          fderiv ℝ U z (0, 1) = (undiscountedField γ z).2 := by
  rintro ⟨U, hU, hev⟩
  have h := cross_deriv_eq (f := fun z => (undiscountedField γ z).1)
    (g := fun z => (undiscountedField γ z).2) hU (hev.mono fun z hz => hz.1)
    (hev.mono fun z hz => hz.2)
  have hc := M5_3_ExactCurlFormula γ z0
  have b1 := M5_1_SigBounds z0.1
  have b2 := M5_1_SigBounds z0.2
  have hpos : 0 < (1 - γ) * sig z0.1 * (1 - sig z0.1) * sig z0.2 * (1 - sig z0.2) := by
    have : 0 < 1 - γ := by linarith
    have : 0 < 1 - sig z0.1 := by linarith
    have : 0 < 1 - sig z0.2 := by linarith
    have := b1.1
    have := b2.1
    positivity
  linarith

end PureMathWave6.M5
