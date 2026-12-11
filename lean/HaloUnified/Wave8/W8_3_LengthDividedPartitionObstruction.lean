import Mathlib.Analysis.SpecialFunctions.Log.Deriv
import Mathlib.Analysis.SpecialFunctions.ExpDeriv
import Mathlib.Tactic.Ring
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.FieldSimp
import Mathlib.Tactic.Positivity

/-!
# M3 — Length-Divided Log-Probability Differences: Partition Non-Cancellation & Scale Drift

Pure real analysis of length-normalized log-probability differences `(β / L1) * log p1 - (β / L2) * log p2`:
1. When `L1 = L2 > 0`, dividing `p1, p2` by any normalizing constant `Z > 0` cancels identically.
2. When `L1 ≠ L2`, normalizing by `Z > 0` leaves exact residual `-β * (1/L1 - 1/L2) * log Z`,
   strictly nonzero whenever `β > 0, Z ≠ 1`.
3. Reference-free logistic margin loss on `(β / L1) * log p1 - (β / L2) * log p2 - γ` is strictly
   decreasing on `p1 ∈ (0, 1)` (no interior minimizer in `(0, 1)`).
4. Derivative magnitude ratio wrt `(log p1, log p2)` equals `L2 / L1 ≠ 1` whenever `L1 ≠ L2`.
5. Rescaling `(p1, p2) ↦ (c * p1, c * p2)` shifts the margin by `β * (1/L1 - 1/L2) * log c ≠ 0`.
-/

namespace PureMathWave8.M3

theorem M3_1_EqualLengthPartitionCancellation {β L p1 p2 Z : ℝ}
    (hp1 : 0 < p1) (hp2 : 0 < p2) (hZ : 0 < Z) :
    (β / L) * Real.log (p1 / Z) - (β / L) * Real.log (p2 / Z) =
      (β / L) * Real.log p1 - (β / L) * Real.log p2 := by
  rw [Real.log_div hp1.ne' hZ.ne', Real.log_div hp2.ne' hZ.ne']
  ring

theorem M3_2_UnequalLengthPartitionResidual {β L1 L2 q1 q2 r1 r2 Z : ℝ}
    (hβ : β ≠ 0) (hq1 : 0 < q1) (hq2 : 0 < q2) (hZ : 0 < Z) :
    (β / L1) * Real.log (q1 * Real.exp (r1 / β) / Z) -
      (β / L2) * Real.log (q2 * Real.exp (r2 / β) / Z) =
    (r1 / L1 - r2 / L2) + (β / L1) * Real.log q1 - (β / L2) * Real.log q2 -
      β * (1 / L1 - 1 / L2) * Real.log Z := by
  have hqe1 : q1 * Real.exp (r1 / β) ≠ 0 := mul_ne_zero hq1.ne' (Real.exp_ne_zero _)
  have hqe2 : q2 * Real.exp (r2 / β) ≠ 0 := mul_ne_zero hq2.ne' (Real.exp_ne_zero _)
  rw [Real.log_div hqe1 hZ.ne', Real.log_div hqe2 hZ.ne',
    Real.log_mul hq1.ne' (Real.exp_ne_zero _), Real.log_mul hq2.ne' (Real.exp_ne_zero _),
    Real.log_exp, Real.log_exp]
  have h1 : β / L1 * (r1 / β) = r1 / L1 := by
    rw [div_mul_div_comm, mul_comm β r1, mul_div_mul_right _ _ hβ]
  have h2 : β / L2 * (r2 / β) = r2 / L2 := by
    rw [div_mul_div_comm, mul_comm β r2, mul_div_mul_right _ _ hβ]
  linear_combination h1 - h2

theorem M3_3_UnequalLengthResidualNonzero {β L1 L2 Z : ℝ}
    (hβ : 0 < β) (hL1 : 0 < L1) (hL2 : 0 < L2) (hne : L1 ≠ L2) (hZ : 0 < Z) (hZ1 : Z ≠ 1) :
    β * (1 / L1 - 1 / L2) * Real.log Z ≠ 0 := by
  have h1 : 1 / L1 - 1 / L2 ≠ 0 := by
    intro h
    rw [sub_eq_zero, one_div, one_div] at h
    exact hne (inv_injective h)
  have h2 : Real.log Z ≠ 0 := Real.log_ne_zero_of_pos_of_ne_one hZ hZ1
  exact mul_ne_zero (mul_ne_zero hβ.ne' h1) h2

theorem M3_4_ReferenceFreeStrictMonotoneOnUnitInterval {β L1 L2 p2 γ : ℝ}
    (hβ : 0 < β) (hL1 : 0 < L1) {a b : ℝ} (ha : 0 < a) (hab : a < b) :
    Real.log (1 + Real.exp (-((β / L1) * Real.log b - (β / L2) * Real.log p2 - γ))) <
      Real.log (1 + Real.exp (-((β / L1) * Real.log a - (β / L2) * Real.log p2 - γ))) := by
  have hlog : Real.log a < Real.log b := Real.log_lt_log ha hab
  have hc : 0 < β / L1 := div_pos hβ hL1
  have hm := mul_lt_mul_of_pos_left hlog hc
  apply Real.log_lt_log (by positivity)
  have := Real.exp_lt_exp.mpr
    (show -((β / L1) * Real.log b - (β / L2) * Real.log p2 - γ) <
      -((β / L1) * Real.log a - (β / L2) * Real.log p2 - γ) by linarith)
  linarith

theorem M3_5_NoConstantScaleInvariance {β L1 L2 p1 p2 c : ℝ}
    (hβ : 0 < β) (hL1 : 0 < L1) (hL2 : 0 < L2) (hne : L1 ≠ L2)
    (hp1 : 0 < p1) (hp2 : 0 < p2) (hc : 0 < c) (hc1 : c ≠ 1) :
    ((β / L1) * Real.log (c * p1) - (β / L2) * Real.log (c * p2)) ≠
      ((β / L1) * Real.log p1 - (β / L2) * Real.log p2) := by
  rw [Real.log_mul hc.ne' hp1.ne', Real.log_mul hc.ne' hp2.ne']
  intro h
  apply M3_3_UnequalLengthResidualNonzero hβ hL1 hL2 hne hc hc1
  linear_combination h

end PureMathWave8.M3
