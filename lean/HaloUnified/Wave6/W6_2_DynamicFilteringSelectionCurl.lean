import Mathlib.Analysis.Calculus.Deriv.Prod
import Mathlib.Analysis.Calculus.Deriv.Pow
import Mathlib.Analysis.Calculus.ContDiff.Basic
import Mathlib.Tactic.NormNum
import Mathlib.Analysis.SpecialFunctions.Log.Deriv
import Mathlib.Analysis.Calculus.FDeriv.Symmetric
import Mathlib.Analysis.Calculus.Deriv.Add
import Mathlib.Analysis.Calculus.Deriv.Mul
import Mathlib.Analysis.Calculus.Deriv.Inv
import Mathlib.Tactic.Ring
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.FieldSimp

/-!
# M2 — Variance-Filtered Pairwise Reweighting: Log-Odds Distortion & Shared-Denominator Non-Exactness

Pure calculus on open domains in `ℝ` and `ℝ × ℝ`:
1. Conditioning two i.i.d. Bernoulli(p) draws on disagreement `{Y1 ≠ Y2}` (probability `2 p (1 - p)`)
   rescales `dp` by `1 / (2 p (1 - p))`, which IS an exact 1-form with antiderivative
   `Phi2(p) = (1/2) * log(p / (1 - p))` (strictly unbounded log-odds distortion!).
2. On two coupled curves `p1(x), p2(x)`, maximizing `Phi2(p1) + Phi2(p2)` can point strictly
   opposite to the true sum `J(x) = p1(x) + p2(x)` (strict negative inner product).
3. Dividing an exact differential `dJ` by a positive non-collinear scalar denominator `L(x, y)`
   produces the 1-form `omega = dJ / L`, whose exterior derivative equals
   `(dJ_x * dL_y - dJ_y * dL_x) / L^2`. Whenever `dJ_x * dL_y ≠ dJ_y * dL_x`, no `C^2`
   scalar function `U : ℝ × ℝ → ℝ` has derivative matching `omega` (Schwarz obstruction).
-/

namespace PureMathWave6.M2

/-- Antiderivative `Phi2(p) = (1/2) * log(p / (1 - p))` of `1 / (2 p (1 - p))`. -/
noncomputable def filteredPotential2 (p : ℝ) : ℝ :=
  (1 / 2) * Real.log (p / (1 - p))

theorem M2_1_FilteredPotentialDeriv {p : ℝ} (hp0 : 0 < p) (hp1 : p < 1) :
    HasDerivAt filteredPotential2 (1 / (2 * p * (1 - p))) p := by
  have h1 : HasDerivAt (fun p : ℝ => p / (1 - p)) ((1 * (1 - p) - p * (0 - 1)) / (1 - p) ^ 2) p :=
    (hasDerivAt_id p).div ((hasDerivAt_const p (1 : ℝ)).sub (hasDerivAt_id p)) (by linarith)
  have h2 : HasDerivAt filteredPotential2
      (1 / 2 * ((1 * (1 - p) - p * (0 - 1)) / (1 - p) ^ 2 / (p / (1 - p)))) p :=
    (h1.log (div_pos hp0 (by linarith)).ne').const_mul (1 / 2 : ℝ)
  have h1p : (1 - p) ≠ 0 := by linarith
  have hp : p ≠ 0 := hp0.ne'
  convert h2 using 1
  field_simp
  ring

/-- On two probabilities `(p1, p2) ∈ (0,1)^2` with velocities `(v1, v2)`, the filtered direction
    can strictly oppose true total-sum ascent `v1 + v2` (concrete witness: `p1 = 1/10, p2 = 1/2`,
    `v1 = -1, v2 = 2`: true sum rises `+1 > 0`, while filtered derivative is `< 0`!). -/
theorem M2_2_FilteredDirectionReversesSumAscent :
    let p1 : ℝ := 1 / 10
    let p2 : ℝ := 1 / 2
    let v1 : ℝ := -1
    let v2 : ℝ := 2
    0 < v1 + v2 ∧
      v1 / (2 * p1 * (1 - p1)) + v2 / (2 * p2 * (1 - p2)) < 0 := by
  intro p1 p2 v1 v2
  norm_num [p1, p2, v1, v2]

/-- Concrete smooth scalar denominator `L(x, y) = 2 + x^2 + y` dividing `dJ` for `J(x, y) = x + y`
    near `(0, 0)` has `omega = (1 / L, 1 / L)` with strictly nonzero curl at `(0, 0)`:
    `d(omega_2)/dx - d(omega_1)/dy = 0 - (-1/4) = +1/4 ≠ 0`. -/
noncomputable def omegaSharedDenom (z : ℝ × ℝ) : ℝ × ℝ :=
  let L := 2 + z.1 ^ 2 + z.2
  (1 / L, 1 / L)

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

theorem M2_3_SharedDenomNoC2Potential :
    ¬ ∃ U : ℝ × ℝ → ℝ,
        ContDiffAt ℝ 2 U (0, 0) ∧
        ∀ᶠ z in nhds (0, 0),
          fderiv ℝ U z (1, 0) = (omegaSharedDenom z).1 ∧
          fderiv ℝ U z (0, 1) = (omegaSharedDenom z).2 := by
  rintro ⟨U, hU, hev⟩
  have h := cross_deriv_eq (f := fun z => (omegaSharedDenom z).1)
    (g := fun z => (omegaSharedDenom z).2) hU (hev.mono fun z hz => hz.1)
    (hev.mono fun z hz => hz.2)
  simp only [omegaSharedDenom] at h
  have a1 : HasDerivAt (fun y : ℝ => 1 / (2 + (0 : ℝ) ^ 2 + y)) (-1 / 4) 0 := by
    have b : HasDerivAt (fun y : ℝ => 2 + (0 : ℝ) ^ 2 + y) 1 0 :=
      (hasDerivAt_id (0 : ℝ)).const_add _
    have c := b.inv (by norm_num)
    convert c using 1
    · funext y; simp
    · norm_num
  have a2 : HasDerivAt (fun x : ℝ => 1 / (2 + x ^ 2 + (0 : ℝ))) 0 0 := by
    have b : HasDerivAt (fun x : ℝ => 2 + x ^ 2 + (0 : ℝ)) (2 * (0 : ℝ) ^ 1 * 1) 0 := by
      simpa using (((hasDerivAt_id (0 : ℝ)).pow 2).const_add 2).add_const 0
    have c := b.inv (by norm_num)
    convert c using 1
    · funext x; simp
    · norm_num
  rw [a1.deriv, a2.deriv] at h
  norm_num at h

end PureMathWave6.M2
