import Mathlib.Analysis.SpecialFunctions.ExpDeriv
import Mathlib.Analysis.Calculus.Deriv.Inv
import Mathlib.Analysis.Calculus.FDeriv.Symmetric
import Mathlib.Tactic.Ring
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.FieldSimp
import Mathlib.Tactic.Positivity

/-!
# M2 — Asymmetric Reflected Sigmoid Loss: Weight-Imbalance Collapse & Stopped-Reference Curl

Pure 1D and 2D calculus on smooth reflected sigmoid losses `w_D * (1 - sig(u - z)) + w_U * (1 - sig(z - u))`:
1. Exact collapse identity: equals `w_D + (w_U - w_D) * sig(u - z)`.
2. Whenever `w_D ≠ w_U`, the 1D loss is strictly monotone on `ℝ` and admits NO finite minimizer.
3. For reference point `z(x, y) = (x^2 + y^2) / 4`, the stopped-reference semi-derivative field
   `g1(x,y) = -lamD * sig'(x - z)`, `g2(x,y) = lamU * sig'(z - y)` has strictly nonzero curl at `(1, 0)`
   for every `lamU > 0` (`∂_x g2(1, 0) - ∂_y g1(1, 0) ≠ 0`).
4. By Schwarz symmetry, NO `C^2` scalar potential exists near `(1, 0)` for any `lamU > 0`.
5. Full differentiation through `z(x, y)` preserves exactness but adds an explicit cross-term
   proportional to `(lamD * sig'(x - z) - lamU * sig'(z - y)) * ∂z`.
-/

namespace PureMathWave8.M2

noncomputable def sig (t : ℝ) : ℝ := 1 / (1 + Real.exp (-t))

noncomputable def sigDeriv (t : ℝ) : ℝ := sig t * (1 - sig t)

noncomputable def asymLoss (wD wU z u : ℝ) : ℝ :=
  wD * (1 - sig (u - z)) + wU * (1 - sig (z - u))

lemma sig_pos (t : ℝ) : 0 < sig t := by
  unfold sig
  positivity

lemma sig_lt_one (t : ℝ) : sig t < 1 := by
  unfold sig
  rw [div_lt_one (by positivity)]
  linarith [Real.exp_pos (-t)]

lemma sig_neg (t : ℝ) : sig (-t) = 1 - sig t := by
  unfold sig
  rw [neg_neg, Real.exp_neg]
  have := Real.exp_pos t
  field_simp
  ring

lemma sig_strictMono {a b : ℝ} (h : a < b) : sig a < sig b := by
  unfold sig
  apply one_div_lt_one_div_of_lt (by positivity)
  have := Real.exp_lt_exp.mpr (neg_lt_neg h)
  linarith

lemma hasDerivAt_sig (t : ℝ) : HasDerivAt sig (sigDeriv t) t := by
  have h1 : HasDerivAt (fun t : ℝ => 1 + Real.exp (-t)) (-Real.exp (-t)) t := by
    have := ((hasDerivAt_neg t).exp).const_add 1
    simpa using this
  have hne : 1 + Real.exp (-t) ≠ 0 := by positivity
  have h2 : HasDerivAt (fun t : ℝ => 1 / (1 + Real.exp (-t)))
      ((0 * (1 + Real.exp (-t)) - 1 * -Real.exp (-t)) / (1 + Real.exp (-t)) ^ 2) t :=
    (hasDerivAt_const t (1 : ℝ)).fun_div h1 hne
  refine HasDerivAt.congr_deriv (f := sig) h2 ?_
  unfold sigDeriv sig
  field_simp
  ring

lemma hasDerivAt_sigDeriv (t : ℝ) :
    HasDerivAt sigDeriv (sigDeriv t * (1 - 2 * sig t)) t := by
  have h : HasDerivAt (fun y => sig y * (1 - sig y))
      (sigDeriv t * (1 - sig t) + sig t * -sigDeriv t) t :=
    (hasDerivAt_sig t).mul ((hasDerivAt_sig t).const_sub 1)
  exact HasDerivAt.congr_deriv (f := sigDeriv) h (by ring)

lemma hasDerivAt_sq (x : ℝ) : HasDerivAt (fun x : ℝ => x ^ 2) (2 * x) x := by
  simpa using hasDerivAt_pow 2 x

theorem M2_1_SigmoidReflectionCollapse (wD wU z u : ℝ) :
    asymLoss wD wU z u = wD + (wU - wD) * sig (u - z) := by
  unfold asymLoss
  have h : z - u = -(u - z) := by ring
  rw [h, sig_neg]
  ring

theorem M2_2_ImbalancedWeightsNoFiniteMinimizer {wD wU : ℝ} (hne : wD ≠ wU) (z : ℝ) :
    ¬ ∃ u_star : ℝ, ∀ u : ℝ, asymLoss wD wU z u_star ≤ asymLoss wD wU z u := by
  rintro ⟨us, h⟩
  rcases lt_or_gt_of_ne hne with hlt | hgt
  · have h1 := h (us - 1)
    rw [M2_1_SigmoidReflectionCollapse, M2_1_SigmoidReflectionCollapse] at h1
    have hs := sig_strictMono (show us - 1 - z < us - z by linarith)
    nlinarith [mul_pos (sub_pos.2 hlt) (sub_pos.2 hs)]
  · have h1 := h (us + 1)
    rw [M2_1_SigmoidReflectionCollapse, M2_1_SigmoidReflectionCollapse] at h1
    have hs := sig_strictMono (show us - z < us + 1 - z by linarith)
    nlinarith [mul_pos (sub_pos.2 hgt) (sub_pos.2 hs)]

noncomputable def refPt (z : ℝ × ℝ) : ℝ := (z.1 ^ 2 + z.2 ^ 2) / 4

noncomputable def stoppedRefField (lamD lamU : ℝ) (z : ℝ × ℝ) : ℝ × ℝ :=
  (-lamD * sigDeriv (z.1 - refPt z),
   lamU * sigDeriv (refPt z - z.2))

theorem M2_3_StoppedReferenceNonzeroCurl {lamD lamU : ℝ} (hU : 0 < lamU) :
    deriv (fun x => (stoppedRefField lamD lamU (x, 0)).2) 1 -
      deriv (fun y => (stoppedRefField lamD lamU (1, y)).1) 0 ≠ 0 := by
  have hfA : (fun x : ℝ => (stoppedRefField lamD lamU (x, 0)).2) =
      fun x : ℝ => lamU * sigDeriv (x ^ 2 / 4) := by
    funext x
    simp [stoppedRefField, refPt]
  have hfB : (fun y : ℝ => (stoppedRefField lamD lamU (1, y)).1) =
      fun y : ℝ => -lamD * sigDeriv (1 - (1 + y ^ 2) / 4) := by
    funext y
    simp [stoppedRefField, refPt]
  have hA : HasDerivAt (fun x : ℝ => lamU * sigDeriv (x ^ 2 / 4))
      (lamU * (sigDeriv (1 / 4) * (1 - 2 * sig (1 / 4)) * (1 / 2))) 1 := by
    have hin : HasDerivAt (fun x : ℝ => x ^ 2 / 4) (1 / 2) 1 :=
      ((hasDerivAt_sq 1).div_const 4).congr_deriv (by norm_num)
    have hout : HasDerivAt sigDeriv (sigDeriv (1 / 4) * (1 - 2 * sig (1 / 4)))
        ((1 : ℝ) ^ 2 / 4) := by
      rw [show (1 : ℝ) ^ 2 / 4 = 1 / 4 by norm_num]
      exact hasDerivAt_sigDeriv _
    exact (HasDerivAt.comp (h₂ := sigDeriv) (h := fun x : ℝ => x ^ 2 / 4) 1 hout hin).const_mul lamU
  have hB : HasDerivAt (fun y : ℝ => -lamD * sigDeriv (1 - (1 + y ^ 2) / 4)) 0 0 := by
    have hin : HasDerivAt (fun y : ℝ => 1 - (1 + y ^ 2) / 4) 0 0 :=
      ((((hasDerivAt_sq 0).const_add 1).div_const 4).const_sub 1).congr_deriv (by norm_num)
    have hout := hasDerivAt_sigDeriv (1 - (1 + (0 : ℝ) ^ 2) / 4)
    exact ((HasDerivAt.comp (h₂ := sigDeriv) (h := fun y : ℝ => 1 - (1 + y ^ 2) / 4) 0 hout
      hin).const_mul (-lamD)).congr_deriv (by ring)
  rw [hfA, hfB] at *
  rw [hA.deriv, hB.deriv, sub_zero]
  have hs : (1 / 2 : ℝ) < sig (1 / 4) := by
    unfold sig
    rw [lt_div_iff₀ (by positivity)]
    have : Real.exp (-(1 / 4 : ℝ)) < 1 := Real.exp_lt_one_iff.mpr (by norm_num)
    linarith
  have hd : 0 < sigDeriv (1 / 4) := by
    unfold sigDeriv
    exact mul_pos (sig_pos _) (sub_pos.2 (sig_lt_one _))
  exact mul_ne_zero hU.ne'
    (mul_ne_zero (mul_ne_zero hd.ne' (by linarith)) (by norm_num))

lemma schwarz_curl {g1 g2 : ℝ × ℝ → ℝ} {z0 : ℝ × ℝ} {U : ℝ × ℝ → ℝ}
    (hU : ContDiffAt ℝ 2 U z0)
    (hev : ∀ᶠ z in nhds z0, fderiv ℝ U z (1, 0) = g1 z ∧ fderiv ℝ U z (0, 1) = g2 z) :
    deriv (fun x => g2 (x, z0.2)) z0.1 = deriv (fun y => g1 (z0.1, y)) z0.2 := by
  have hD : DifferentiableAt ℝ (fderiv ℝ U) z0 :=
    (hU.fderiv_right (m := 1) (by norm_num)).differentiableAt (by norm_num)
  have hsymm := (hU.isSymmSndFDerivAt (by simp)).eq
  have key : ∀ (v : ℝ × ℝ) (g : ℝ × ℝ → ℝ), (∀ᶠ z in nhds z0, fderiv ℝ U z v = g z) →
      HasFDerivAt g ((ContinuousLinearMap.apply ℝ ℝ v).comp (fderiv ℝ (fderiv ℝ U) z0)) z0 := by
    intro v g hg
    have h1 : HasFDerivAt (fun z => fderiv ℝ U z v)
        ((ContinuousLinearMap.apply ℝ ℝ v).comp (fderiv ℝ (fderiv ℝ U) z0)) z0 :=
      (ContinuousLinearMap.apply ℝ ℝ v).hasFDerivAt.comp z0 hD.hasFDerivAt
    exact h1.congr_of_eventuallyEq (hg.mono fun z hz => hz.symm)
  have k1 := key (1, 0) g1 (hev.mono fun z hz => hz.1)
  have k2 := key (0, 1) g2 (hev.mono fun z hz => hz.2)
  have p1 : HasDerivAt (fun x : ℝ => (x, z0.2)) ((1 : ℝ), (0 : ℝ)) z0.1 :=
    (hasDerivAt_id z0.1).prodMk (hasDerivAt_const z0.1 z0.2)
  have p2 : HasDerivAt (fun y : ℝ => (z0.1, y)) ((0 : ℝ), (1 : ℝ)) z0.2 :=
    (hasDerivAt_const z0.2 z0.1).prodMk (hasDerivAt_id z0.2)
  have d2 : HasDerivAt (fun x => g2 (x, z0.2)) _ z0.1 := k2.comp_hasDerivAt z0.1 p1
  have d1 : HasDerivAt (fun y => g1 (z0.1, y)) _ z0.2 := k1.comp_hasDerivAt z0.2 p2
  rw [d2.deriv, d1.deriv]
  simp only [ContinuousLinearMap.comp_apply, ContinuousLinearMap.apply_apply]
  exact hsymm _ _

theorem M2_4_StoppedReferenceNoC2Potential {lamD lamU : ℝ} (hU : 0 < lamU) :
    ¬ ∃ U : ℝ × ℝ → ℝ,
        ContDiffAt ℝ 2 U (1, 0) ∧
        ∀ᶠ z in nhds (1, 0),
          fderiv ℝ U z (1, 0) = (stoppedRefField lamD lamU z).1 ∧
          fderiv ℝ U z (0, 1) = (stoppedRefField lamD lamU z).2 := by
  rintro ⟨U, hU', hev⟩
  have h := schwarz_curl (g1 := fun z => (stoppedRefField lamD lamU z).1)
    (g2 := fun z => (stoppedRefField lamD lamU z).2) hU' hev
  exact M2_3_StoppedReferenceNonzeroCurl (lamD := lamD) hU (sub_eq_zero.mpr h)

theorem M2_5_FullDerivCrossCoupling {lamD lamU : ℝ} (x0 y0 : ℝ) :
    let F : ℝ → ℝ := fun x =>
      lamD * (1 - sig (x - refPt (x, y0))) + lamU * (1 - sig (refPt (x, y0) - y0))
    HasDerivAt F
      (-lamD * sigDeriv (x0 - refPt (x0, y0)) +
        (lamD * sigDeriv (x0 - refPt (x0, y0)) - lamU * sigDeriv (refPt (x0, y0) - y0)) * (x0 / 2))
      x0 := by
  intro F
  have hz : HasDerivAt (fun x : ℝ => refPt (x, y0)) (x0 / 2) x0 :=
    (((hasDerivAt_sq x0).add_const (y0 ^ 2)).div_const 4).congr_deriv (by ring)
  have h1 : HasDerivAt (fun x : ℝ => sig (x - refPt (x, y0)))
      (sigDeriv (x0 - refPt (x0, y0)) * (1 - x0 / 2)) x0 :=
    HasDerivAt.comp (h₂ := sig) (h := fun x : ℝ => x - refPt (x, y0)) x0
      (hasDerivAt_sig (x0 - refPt (x0, y0))) ((hasDerivAt_id x0).sub hz)
  have h2 : HasDerivAt (fun x : ℝ => sig (refPt (x, y0) - y0))
      (sigDeriv (refPt (x0, y0) - y0) * (x0 / 2)) x0 :=
    HasDerivAt.comp (h₂ := sig) (h := fun x : ℝ => refPt (x, y0) - y0) x0
      (hasDerivAt_sig (refPt (x0, y0) - y0)) (hz.sub_const y0)
  exact (((h1.const_sub 1).const_mul lamD).add ((h2.const_sub 1).const_mul lamU)).congr_deriv
    (by ring)

end PureMathWave8.M2
