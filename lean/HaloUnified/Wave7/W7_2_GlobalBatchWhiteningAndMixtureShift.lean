import Mathlib.Analysis.SpecialFunctions.Log.Deriv
import Mathlib.Analysis.Calculus.FDeriv.Symmetric
import Mathlib.Analysis.Calculus.Deriv.Add
import Mathlib.Analysis.Calculus.Deriv.Mul
import Mathlib.Analysis.SpecialFunctions.Sqrt
import Mathlib.Tactic.Ring
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.FieldSimp
import Mathlib.Tactic.Positivity

/-!
# M2 — Two-Stratum Global Standardization: Uniform Binary Exactness vs. Heterogeneous Scale Curl

Pure multivariable calculus on `ℝ × ℝ`:
For two independent binary draws `X ∈ {0, r1}` (prob `p`) and `Y ∈ {0, r2}` (prob `q`) with
`r1 ≥ r2 > 0` and stabilizer `ε ≥ 0`, global 2-sample standardization defines the expected score field:
  `g1(r1, r2, ε; p, q) = (1 - q) * r1/(r1 + 2ε) + q * ((r1 - r2)/(r1 - r2 + 2ε) + r2/(r2 + 2ε))`
  `g2(r1, r2, ε; p, q) = (1 - p) * r2/(r2 + 2ε) + p * (r1/(r1 + 2ε) - (r1 - r2)/(r1 - r2 + 2ε))`
1. When `r1 = r2 > 0` (uniform binary scale), both components are constant and curl = 0 identically.
2. When `r1 > r2 > 0` (heterogeneous scales), the exact curl equals
   `-2 * r2 * (r1 - r2) * (r1 + 4ε) / ((r1 + 2ε) * (r2 + 2ε) * (r1 - r2 + 2ε)) < 0`
   for EVERY `ε ≥ 0`, ruling out any `C^2` scalar potential everywhere on `ℝ × ℝ`.
3. Adding an auxiliary log-barrier `(μ/2) * (log p + log(1 - p))` (`μ > 0`) to `1 + p` shifts the
   unique maximizer strictly into the interior `(0, 1)`.
4. Decoupled two-step decay parameters `λ1 ≠ λ2` incur exact discrepancy `γ * (λ1 - λ2) * δ1`.
-/

namespace PureMathWave7.M2

noncomputable def stdField (r1 r2 ε : ℝ) (z : ℝ × ℝ) : ℝ × ℝ :=
  let a := r1 / (r1 + 2 * ε)
  let b := r2 / (r2 + 2 * ε)
  let c := (r1 - r2) / (r1 - r2 + 2 * ε)
  ((1 - z.2) * a + z.2 * (c + b),
   (1 - z.1) * b + z.1 * (a - c))

theorem hasDerivAt_snd_x (r1 r2 ε y x : ℝ) :
    HasDerivAt (fun x => (stdField r1 r2 ε (x, y)).2)
      (r1 / (r1 + 2 * ε) - (r1 - r2) / (r1 - r2 + 2 * ε) - r2 / (r2 + 2 * ε)) x := by
  have h : HasDerivAt
      (fun x : ℝ => (1 - x) * (r2 / (r2 + 2 * ε)) +
        x * (r1 / (r1 + 2 * ε) - (r1 - r2) / (r1 - r2 + 2 * ε)))
      ((0 - 1) * (r2 / (r2 + 2 * ε)) +
        1 * (r1 / (r1 + 2 * ε) - (r1 - r2) / (r1 - r2 + 2 * ε))) x :=
    (((hasDerivAt_const x (1 : ℝ)).sub (hasDerivAt_id x)).mul_const _).add
      ((hasDerivAt_id x).mul_const _)
  have e : (0 - 1) * (r2 / (r2 + 2 * ε)) +
        1 * (r1 / (r1 + 2 * ε) - (r1 - r2) / (r1 - r2 + 2 * ε))
      = r1 / (r1 + 2 * ε) - (r1 - r2) / (r1 - r2 + 2 * ε) - r2 / (r2 + 2 * ε) := by ring
  rw [e] at h
  exact h

theorem hasDerivAt_fst_y (r1 r2 ε x y : ℝ) :
    HasDerivAt (fun y => (stdField r1 r2 ε (x, y)).1)
      ((r1 - r2) / (r1 - r2 + 2 * ε) + r2 / (r2 + 2 * ε) - r1 / (r1 + 2 * ε)) y := by
  have h : HasDerivAt
      (fun y : ℝ => (1 - y) * (r1 / (r1 + 2 * ε)) +
        y * ((r1 - r2) / (r1 - r2 + 2 * ε) + r2 / (r2 + 2 * ε)))
      ((0 - 1) * (r1 / (r1 + 2 * ε)) +
        1 * ((r1 - r2) / (r1 - r2 + 2 * ε) + r2 / (r2 + 2 * ε))) y :=
    (((hasDerivAt_const y (1 : ℝ)).sub (hasDerivAt_id y)).mul_const _).add
      ((hasDerivAt_id y).mul_const _)
  have e : (0 - 1) * (r1 / (r1 + 2 * ε)) +
        1 * ((r1 - r2) / (r1 - r2 + 2 * ε) + r2 / (r2 + 2 * ε))
      = (r1 - r2) / (r1 - r2 + 2 * ε) + r2 / (r2 + 2 * ε) - r1 / (r1 + 2 * ε) := by ring
  rw [e] at h
  exact h

theorem M2_1_UniformBinaryWhiteningZeroCurl {r ε : ℝ} (hr : 0 < r) (hε : 0 ≤ ε) (z : ℝ × ℝ) :
    deriv (fun x => (stdField r r ε (x, z.2)).2) z.1 -
      deriv (fun y => (stdField r r ε (z.1, y)).1) z.2 = 0 := by
  rw [(hasDerivAt_snd_x r r ε z.2 z.1).deriv, (hasDerivAt_fst_y r r ε z.1 z.2).deriv]
  simp

theorem M2_2_HeterogeneousScaleExactCurl {r1 r2 ε : ℝ}
    (hr2 : 0 < r2) (h12 : r2 < r1) (hε : 0 ≤ ε) (z : ℝ × ℝ) :
    deriv (fun x => (stdField r1 r2 ε (x, z.2)).2) z.1 -
      deriv (fun y => (stdField r1 r2 ε (z.1, y)).1) z.2 =
    -2 * r2 * (r1 - r2) * (r1 + 4 * ε) /
      ((r1 + 2 * ε) * (r2 + 2 * ε) * (r1 - r2 + 2 * ε)) := by
  rw [(hasDerivAt_snd_x r1 r2 ε z.2 z.1).deriv, (hasDerivAt_fst_y r1 r2 ε z.1 z.2).deriv]
  have h1 : r1 + 2 * ε ≠ 0 := by linarith
  have h2 : r2 + 2 * ε ≠ 0 := by linarith
  have h3 : r1 - r2 + 2 * ε ≠ 0 := by linarith
  field_simp
  ring

theorem M2_3_UniversalHeterogeneousCurlStrictNeg {r1 r2 ε : ℝ}
    (hr2 : 0 < r2) (h12 : r2 < r1) (hε : 0 ≤ ε) (z : ℝ × ℝ) :
    deriv (fun x => (stdField r1 r2 ε (x, z.2)).2) z.1 -
      deriv (fun y => (stdField r1 r2 ε (z.1, y)).1) z.2 < 0 := by
  rw [M2_2_HeterogeneousScaleExactCurl hr2 h12 hε z]
  apply div_neg_of_neg_of_pos
  · have := mul_pos (mul_pos hr2 (sub_pos.2 h12)) (show (0 : ℝ) < r1 + 4 * ε by linarith)
    linarith
  · exact mul_pos (mul_pos (by linarith) (by linarith)) (by linarith)

theorem M2_4_BatchWhiteningNoC2Potential {r1 r2 ε : ℝ}
    (hr2 : 0 < r2) (h12 : r2 < r1) (hε : 0 ≤ ε) (z0 : ℝ × ℝ) :
    ¬ ∃ U : ℝ × ℝ → ℝ,
        ContDiffAt ℝ 2 U z0 ∧
        ∀ᶠ z in nhds z0,
          fderiv ℝ U z (1, 0) = (stdField r1 r2 ε z).1 ∧
          fderiv ℝ U z (0, 1) = (stdField r1 r2 ε z).2 := by
  rintro ⟨U, hU, hev⟩
  have hsymm : IsSymmSndFDerivAt ℝ U z0 := hU.isSymmSndFDerivAt (by simp)
  have hF : DifferentiableAt ℝ (fderiv ℝ U) z0 :=
    (hU.fderiv_right (m := 1) (by norm_num)).differentiableAt (by norm_num)
  -- derivative of `z ↦ fderiv U z v` at `z0`
  have happ : ∀ v : ℝ × ℝ, HasFDerivAt (fun z => fderiv ℝ U z v)
      ((ContinuousLinearMap.apply ℝ ℝ v).comp (fderiv ℝ (fderiv ℝ U) z0)) z0 := fun v =>
    (ContinuousLinearMap.apply ℝ ℝ v).hasFDerivAt.comp z0 hF.hasFDerivAt
  have hfst : HasFDerivAt (fun z => (stdField r1 r2 ε z).1)
      ((ContinuousLinearMap.apply ℝ ℝ (1, 0)).comp (fderiv ℝ (fderiv ℝ U) z0)) z0 :=
    (happ (1, 0)).congr_of_eventuallyEq (hev.mono fun z hz => hz.1.symm)
  have hsnd : HasFDerivAt (fun z => (stdField r1 r2 ε z).2)
      ((ContinuousLinearMap.apply ℝ ℝ (0, 1)).comp (fderiv ℝ (fderiv ℝ U) z0)) z0 :=
    (happ (0, 1)).congr_of_eventuallyEq (hev.mono fun z hz => hz.2.symm)
  have hy : HasDerivAt (fun y : ℝ => (z0.1, y)) ((0 : ℝ), (1 : ℝ)) z0.2 :=
    (hasDerivAt_const z0.2 z0.1).prodMk (hasDerivAt_id z0.2)
  have hx : HasDerivAt (fun x : ℝ => (x, z0.2)) ((1 : ℝ), (0 : ℝ)) z0.1 :=
    (hasDerivAt_id z0.1).prodMk (hasDerivAt_const z0.1 z0.2)
  have d1 : HasDerivAt (fun y : ℝ => (stdField r1 r2 ε (z0.1, y)).1)
      (fderiv ℝ (fderiv ℝ U) z0 (0, 1) (1, 0)) z0.2 := by
    have hfst' : HasFDerivAt (fun z => (stdField r1 r2 ε z).1)
        ((ContinuousLinearMap.apply ℝ ℝ (1, 0)).comp (fderiv ℝ (fderiv ℝ U) z0))
        ((fun y : ℝ => (z0.1, y)) z0.2) := hfst
    have h := hfst'.comp_hasDerivAt z0.2 hy
    exact h
  have d2 : HasDerivAt (fun x : ℝ => (stdField r1 r2 ε (x, z0.2)).2)
      (fderiv ℝ (fderiv ℝ U) z0 (1, 0) (0, 1)) z0.1 := by
    have hsnd' : HasFDerivAt (fun z => (stdField r1 r2 ε z).2)
        ((ContinuousLinearMap.apply ℝ ℝ (0, 1)).comp (fderiv ℝ (fderiv ℝ U) z0))
        ((fun x : ℝ => (x, z0.2)) z0.1) := hsnd
    have h := hsnd'.comp_hasDerivAt z0.1 hx
    exact h
  have hneg := M2_3_UniversalHeterogeneousCurlStrictNeg hr2 h12 hε z0
  rw [d1.deriv, d2.deriv, hsymm (1, 0) (0, 1)] at hneg
  linarith

noncomputable def logMixtureObj (μ p : ℝ) : ℝ :=
  1 + p + (μ / 2) * (Real.log p + Real.log (1 - p))

theorem M2_5_AuxiliaryLogBarrierInteriorStationary {μ : ℝ} (hμ : 0 < μ) :
    let p_star : ℝ := (1 - μ + Real.sqrt (μ ^ 2 + 1)) / 2
    0 < p_star ∧ p_star < 1 ∧ deriv (logMixtureObj μ) p_star = 0 := by
  intro p_star
  have hs0 : 0 ≤ Real.sqrt (μ ^ 2 + 1) := Real.sqrt_nonneg _
  have hs : Real.sqrt (μ ^ 2 + 1) ^ 2 = μ ^ 2 + 1 := Real.sq_sqrt (by positivity)
  have hp0 : 0 < p_star := by
    show 0 < (1 - μ + Real.sqrt (μ ^ 2 + 1)) / 2
    have : μ < Real.sqrt (μ ^ 2 + 1) := by nlinarith
    linarith
  have hp1 : p_star < 1 := by
    show (1 - μ + Real.sqrt (μ ^ 2 + 1)) / 2 < 1
    have : Real.sqrt (μ ^ 2 + 1) < 1 + μ := by nlinarith
    linarith
  refine ⟨hp0, hp1, ?_⟩
  have hq : (1 : ℝ) - p_star ≠ 0 := by linarith
  have key : p_star * (1 - p_star) + (μ / 2) * (1 - 2 * p_star) = 0 := by
    show (1 - μ + Real.sqrt (μ ^ 2 + 1)) / 2 * (1 - (1 - μ + Real.sqrt (μ ^ 2 + 1)) / 2)
      + (μ / 2) * (1 - 2 * ((1 - μ + Real.sqrt (μ ^ 2 + 1)) / 2)) = 0
    linear_combination (-1 / 4 : ℝ) * hs
  have hd : HasDerivAt (logMixtureObj μ)
      (0 + 1 + (μ / 2) * (p_star⁻¹ + (1 - p_star)⁻¹ * (0 - 1))) p_star :=
    ((hasDerivAt_const p_star (1 : ℝ)).add (hasDerivAt_id p_star)).add
      (((Real.hasDerivAt_log hp0.ne').add
        ((Real.hasDerivAt_log hq).comp p_star
          ((hasDerivAt_const p_star (1 : ℝ)).sub (hasDerivAt_id p_star)))).const_mul (μ / 2))
  rw [hd.deriv]
  have e : 0 + 1 + (μ / 2) * (p_star⁻¹ + (1 - p_star)⁻¹ * (0 - 1))
      = (p_star * (1 - p_star) + (μ / 2) * (1 - 2 * p_star)) / (p_star * (1 - p_star)) := by
    have := hp0.ne'
    field_simp
    ring
  rw [e, key, zero_div]

theorem M2_6_DecoupledTwoStepMismatch (γ «λ1» «λ2» δ0 δ1 : ℝ) :
    (δ0 + γ * «λ1» * δ1) - (δ0 + γ * «λ2» * δ1) = γ * («λ1» - «λ2») * δ1 := by
  ring

end PureMathWave7.M2
