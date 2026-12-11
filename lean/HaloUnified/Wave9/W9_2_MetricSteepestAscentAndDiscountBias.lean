import Mathlib.Data.Real.Basic
import Mathlib.Tactic.Ring
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.FieldSimp
import Mathlib.Tactic.Positivity
import Mathlib.Tactic.NormNum

/-!
# M2 — Positive-Definite 2×2 Metric Steepest Ascent, Linear Invariance, and Undiscounted Sign Reversal

Pure linear algebra in `ℝ²` and 1D calculus on a two-stage discounted Bernoulli chain.
-/

namespace PureMathWave9.M2

/-- Quadratic form `v^T F v` for symmetric 2×2 matrix `[[f11, f12], [f12, f22]]`. -/
def quad2 (f11 f12 f22 v1 v2 : ℝ) : ℝ :=
  f11 * v1 ^ 2 + 2 * f12 * v1 * v2 + f22 * v2 ^ 2

theorem M2_1_SPD2x2CauchySchwarz {f11 f12 f22 g1 g2 v1 v2 : ℝ}
    (hf11 : 0 < f11) (hdet : 0 < f11 * f22 - f12 ^ 2) :
    let d := f11 * f22 - f12 ^ 2
    let invQuadG := (f22 * g1 ^ 2 - 2 * f12 * g1 * g2 + f11 * g2 ^ 2) / d
    (g1 * v1 + g2 * v2) ^ 2 ≤ invQuadG * quad2 f11 f12 f22 v1 v2 := by
  intro d invQuadG
  have hd : 0 < d := hdet
  have key : (g1 * v1 + g2 * v2) ^ 2 * d ≤
      (f22 * g1 ^ 2 - 2 * f12 * g1 * g2 + f11 * g2 ^ 2) * quad2 f11 f12 f22 v1 v2 := by
    unfold quad2
    nlinarith [sq_nonneg (g1 * (f12 * v1 + f22 * v2) - g2 * (f11 * v1 + f12 * v2))]
  show _ ≤ (f22 * g1 ^ 2 - 2 * f12 * g1 * g2 + f11 * g2 ^ 2) / d * quad2 f11 f12 f22 v1 v2
  rw [div_mul_eq_mul_div, le_div_iff₀ hd]
  exact key

theorem M2_2_MetricStepLinearReparamInvariance {a b c d f11 f12 f22 g1 g2 : ℝ}
    (hdetA : a * d - b * c ≠ 0) (hdetF : f11 * f22 - f12 ^ 2 ≠ 0) :
    -- Under invertible `A = [[a, b], [c, d]]`, `F_new = A^T F A`, `g_new = A^T g`,
    -- the transformed step `A * (F_new⁻¹ g_new)` equals `F⁻¹ g` identically!
    let dF := f11 * f22 - f12 ^ 2
    let nat1 := (f22 * g1 - f12 * g2) / dF
    let nat2 := (-f12 * g1 + f11 * g2) / dF
    let fn11 := f11 * a ^ 2 + 2 * f12 * a * c + f22 * c ^ 2
    let fn12 := f11 * a * b + f12 * (a * d + b * c) + f22 * c * d
    let fn22 := f11 * b ^ 2 + 2 * f12 * b * d + f22 * d ^ 2
    let gn1 := a * g1 + c * g2
    let gn2 := b * g1 + d * g2
    let dFn := fn11 * fn22 - fn12 ^ 2
    let u1 := (fn22 * gn1 - fn12 * gn2) / dFn
    let u2 := (-fn12 * gn1 + fn11 * gn2) / dFn
    a * u1 + b * u2 = nat1 ∧ c * u1 + d * u2 = nat2 := by
  intro dF nat1 nat2 fn11 fn12 fn22 gn1 gn2 dFn u1 u2
  have hdFn : dFn = dF * (a * d - b * c) ^ 2 := by
    simp only [dFn, fn11, fn12, fn22, dF]; ring
  have hdF : dF ≠ 0 := hdetF
  have hdFn0 : dFn ≠ 0 := by rw [hdFn]; exact mul_ne_zero hdF (pow_ne_zero 2 hdetA)
  have e1 : a * u1 + b * u2 = (a * (fn22 * gn1 - fn12 * gn2) + b * (-fn12 * gn1 + fn11 * gn2)) / dFn := by
    simp only [u1, u2]; ring
  have e2 : c * u1 + d * u2 = (c * (fn22 * gn1 - fn12 * gn2) + d * (-fn12 * gn1 + fn11 * gn2)) / dFn := by
    simp only [u1, u2]; ring
  constructor
  · rw [e1, div_eq_div_iff hdFn0 hdF, hdFn]
    simp only [fn11, fn12, fn22, gn1, gn2, dF]; ring
  · rw [e2, div_eq_div_iff hdFn0 hdF, hdFn]
    simp only [fn11, fn12, fn22, gn1, gn2, dF]; ring

theorem M2_3_TwoStageDiscountedVsUndiscountedGap (γ p r2 r0 : ℝ) :
    let exactDeriv := 2 * γ * r2 * p - r0
    let undiscField := (1 + γ) * r2 * p - r0
    undiscField - exactDeriv = (1 - γ) * r2 * p := by
  intro exactDeriv undiscField
  simp only [exactDeriv, undiscField]; ring

theorem M2_4_UndiscountedNaturalStepSignReversal :
    let γ : ℝ := 1 / 2
    let p : ℝ := 1 / 2
    let r2 : ℝ := 4
    let r0 : ℝ := 5 / 2
    let exactDeriv := 2 * γ * r2 * p - r0
    let undiscField := (1 + γ) * r2 * p - r0
    let infoMetric := (1 + p) / (p * (1 - p))
    exactDeriv < 0 ∧ 0 < undiscField / infoMetric := by
  norm_num

theorem M2_5_BoundaryInformationSingularity (M : ℝ) :
    ∃ p : ℝ, 0 < p ∧ p < 1 ∧ M < (p * (1 - p))⁻¹ := by
  have hM : (0 : ℝ) < |M| + 2 := by positivity
  have h1 : 1 / (|M| + 2) * (|M| + 2) = 1 := div_mul_cancel₀ _ hM.ne'
  have hp0 : (0 : ℝ) < 1 / (|M| + 2) := by positivity
  generalize 1 / (|M| + 2) = p at h1 hp0
  have hp1 : p < 1 := by nlinarith [abs_nonneg M]
  have hpos : 0 < p * (1 - p) := mul_pos hp0 (by linarith)
  refine ⟨p, hp0, hp1, ?_⟩
  rw [← one_div, lt_div_iff₀ hpos]
  have a : M * (p * (1 - p)) ≤ |M| * (p * (1 - p)) :=
    mul_le_mul_of_nonneg_right (le_abs_self M) hpos.le
  have b : |M| * (p * (1 - p)) ≤ |M| * p := by
    nlinarith [mul_nonneg (abs_nonneg M) (mul_nonneg hp0.le hp0.le)]
  nlinarith

end PureMathWave9.M2
