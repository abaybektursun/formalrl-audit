import Mathlib.Analysis.SpecialFunctions.ExpDeriv
import Mathlib.Analysis.Calculus.Deriv.Inv
import Mathlib.Tactic.Ring
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.FieldSimp
import Mathlib.Tactic.Positivity
import Mathlib.Tactic.NormNum

/-!
# M6 — Linear-Embedding Exponential-Family Probability Displacement Under Pairwise Ascent

Pure calculus on 3-outcome exponential families `p_i(η) = exp(η * a_i) / (exp(η * a_0) + exp(η * a_1) + exp(η * a_2))`
where `a_i = ⟨φ_0 - φ_1, φ_i⟩` (step along the pairwise feature difference `v = φ_0 - φ_1`):
1. Exact first derivative at `η = 0`: `p_i'(0) = (1/9) * (2 * a_i - a_j - a_k)`.
2. 1D witness `φ = (1, 0, 4)`: `p_0'(0) = -2/9 < 0` and `p_2'(0) = +7/9 > 0` even as `a_0 - a_1 = 1 > 0`.
3. 2D unit-norm Pythagorean witness `φ_0 = (24/25, 7/25)`, `φ_1 = (24/25, -7/25)`, `φ_2 = (0, 1)`
   (`‖φ_i‖^2 = 1` for all `i`): `p_0'(0) = -56/5625 < 0` and `p_2'(0) = +28/225 > 0`!
4. Existence of strict finite step `η > 0` where simultaneously `p_0(η) < 1/3`, `p_2(η) > 1/3`,
   and the pairwise difference `η * (a_0 - a_1) > 0`!
5. Orthonormal features `a = (1, -1, 0)` are immune: `p_0'(0) = +1/3 > 0`.
-/

namespace PureMathWave8.M6

noncomputable def expProb3 (a0 a1 a2 η : ℝ) (i : Fin 3) : ℝ :=
  let Z := Real.exp (η * a0) + Real.exp (η * a1) + Real.exp (η * a2)
  match i with
  | 0 => Real.exp (η * a0) / Z
  | 1 => Real.exp (η * a1) / Z
  | 2 => Real.exp (η * a2) / Z

lemma expRatio_hasDerivAt (a a0 a1 a2 : ℝ) :
    HasDerivAt (fun η : ℝ =>
        Real.exp (η * a) / (Real.exp (η * a0) + Real.exp (η * a1) + Real.exp (η * a2)))
      ((3 * a - a0 - a1 - a2) / 9) 0 := by
  have e : ∀ c : ℝ, HasDerivAt (fun η : ℝ => Real.exp (η * c)) c 0 := by
    intro c
    have h := ((hasDerivAt_id (0 : ℝ)).mul_const c).exp
    simpa using h
  have hZ : HasDerivAt (fun η : ℝ => Real.exp (η * a0) + Real.exp (η * a1) + Real.exp (η * a2))
      (a0 + a1 + a2) 0 := ((e a0).add (e a1)).add (e a2)
  have h := (e a).div hZ (by positivity)
  refine HasDerivAt.congr_deriv h ?_
  simp only [zero_mul, Real.exp_zero]
  ring

theorem M6_1_ExpProb3DerivZero (a0 a1 a2 : ℝ) :
    HasDerivAt (fun η => expProb3 a0 a1 a2 η 0) ((2 * a0 - a1 - a2) / 9) 0 ∧
      HasDerivAt (fun η => expProb3 a0 a1 a2 η 2) ((2 * a2 - a0 - a1) / 9) 0 := by
  exact ⟨(expRatio_hasDerivAt a0 a0 a1 a2).congr_deriv (by ring),
    (expRatio_hasDerivAt a2 a0 a1 a2).congr_deriv (by ring)⟩

theorem M6_2_OneDimDisplacementWitness :
    let a0 : ℝ := 1
    let a1 : ℝ := 0
    let a2 : ℝ := 4
    HasDerivAt (fun η => expProb3 a0 a1 a2 η 0) (-(2 : ℝ) / 9) 0 ∧
      HasDerivAt (fun η => expProb3 a0 a1 a2 η 2) ((7 : ℝ) / 9) 0 := by
  intro a0 a1 a2
  exact ⟨(expRatio_hasDerivAt 1 1 0 4).congr_deriv (by norm_num),
    (expRatio_hasDerivAt 4 1 0 4).congr_deriv (by norm_num)⟩

theorem M6_3_UnitNormPythagoreanWitness :
    let phi0 : ℝ × ℝ := (24 / 25, 7 / 25)
    let phi1 : ℝ × ℝ := (24 / 25, -7 / 25)
    let phi2 : ℝ × ℝ := (0, 1)
    let v : ℝ × ℝ := (phi0.1 - phi1.1, phi0.2 - phi1.2)
    let dot : ℝ × ℝ → ℝ × ℝ → ℝ := fun u w => u.1 * w.1 + u.2 * w.2
    let a0 := dot v phi0
    let a1 := dot v phi1
    let a2 := dot v phi2
    dot phi0 phi0 = 1 ∧ dot phi1 phi1 = 1 ∧ dot phi2 phi2 = 1 ∧
      0 < a0 - a1 ∧
      HasDerivAt (fun η => expProb3 a0 a1 a2 η 0) (-(56 : ℝ) / 5625) 0 ∧
      HasDerivAt (fun η => expProb3 a0 a1 a2 η 2) ((28 : ℝ) / 225) 0 := by
  dsimp only
  refine ⟨by norm_num, by norm_num, by norm_num, by norm_num, ?_, ?_⟩
  · exact (expRatio_hasDerivAt _ _ _ _).congr_deriv (by norm_num)
  · exact (expRatio_hasDerivAt _ _ _ _).congr_deriv (by norm_num)

theorem M6_4_FiniteStepStrictDisplacement :
    ∃ η : ℝ, 0 < η ∧
      expProb3 1 0 4 η 0 < 1 / 3 ∧
      (1 / 3 : ℝ) < expProb3 1 0 4 η 2 := by
  have he : 2 < Real.exp 1 := by
    have := Real.add_one_lt_exp (show (1 : ℝ) ≠ 0 by norm_num)
    linarith
  have hE : Real.exp 4 = Real.exp 1 ^ 4 := by
    rw [← Real.exp_nat_mul]
    norm_num
  have hpos : 0 < Real.exp 1 + 1 + Real.exp 4 := by positivity
  have f0 : expProb3 1 0 4 1 0 = Real.exp 1 / (Real.exp 1 + 1 + Real.exp 4) := by
    simp [expProb3]
  have f2 : expProb3 1 0 4 1 2 = Real.exp 4 / (Real.exp 1 + 1 + Real.exp 4) := by
    simp [expProb3]
  refine ⟨1, one_pos, ?_, ?_⟩
  · rw [f0, div_lt_iff₀ hpos, hE]
    nlinarith [sq_nonneg (Real.exp 1 ^ 2 - 1), mul_pos (show (0 : ℝ) < Real.exp 1 by linarith)
      (show (0 : ℝ) < Real.exp 1 - 1 by linarith)]
  · rw [f2, lt_div_iff₀ hpos, hE]
    nlinarith [sq_nonneg (Real.exp 1 ^ 2 - 1), mul_pos (show (0 : ℝ) < 4 * Real.exp 1 + 3 by linarith)
      (show (0 : ℝ) < Real.exp 1 - 1 by linarith)]

theorem M6_5_OrthonormalFeaturesImmune :
    HasDerivAt (fun η => expProb3 1 (-1) 0 η 0) ((1 : ℝ) / 3) 0 := by
  exact (expRatio_hasDerivAt 1 1 (-1) 0).congr_deriv (by norm_num)

end PureMathWave8.M6
