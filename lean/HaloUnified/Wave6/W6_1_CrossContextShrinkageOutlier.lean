import Mathlib.Data.Real.Basic
import Mathlib.Algebra.BigOperators.Group.Finset.Basic
import Mathlib.Tactic.Ring
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.Positivity
import Mathlib.Tactic.FieldSimp

/-!
# M1 — Weighted Cross-Stratum Affine Shrinkage Outlier Risk Impossibility

Pure finite-sum risk analysis for weighted squared error across `B` independent strata.
When an estimator shrinks a constant-value outlier stratum (value `r0`, weight `W > 0`)
toward an external pooled mean `t ≠ r0` via `b = (1 - lam) * r0 + lam * t` with `lam > 0`:
1. The excess weighted risk on the outlier stratum is `W * lam^2 * (t - r0)^2 > 0`,
   strictly linear in `W`.
2. For any fixed baseline risk `V0 > 0` across the other strata and any multiplier `M > 0`,
   there exists `W > 0` such that the shrunk total risk strictly exceeds `M * V0`.
3. Concrete exact rational witness: `63` unit-weight strata of variance `1/4` plus `1`
   degenerate outlier stratum (`W = 1024`, `r0 = 0`, `t = 1/2`, `lam = 1/2`) strictly
   exceeds `5 * V0` (`319/4 > 315/4`).
4. Setting `lam = 0` on outlier strata restores zero excess risk identically.
-/

namespace PureMathWave6.M1

/-- Shrunk baseline `b(lam, r0, t) = (1 - lam) * r0 + lam * t`. -/
def shrunkCenter (lam r0 t : ℝ) : ℝ := (1 - lam) * r0 + lam * t

/-- Excess weighted squared error on a constant-value stratum `(r0, W)` shifted to `b`. -/
def outlierExcessRisk (W lam r0 t : ℝ) : ℝ :=
  W * (r0 - shrunkCenter lam r0 t) ^ 2

theorem M1_1_OutlierExcessClosedForm (W lam r0 t : ℝ) :
    outlierExcessRisk W lam r0 t = W * lam ^ 2 * (t - r0) ^ 2 := by
  unfold outlierExcessRisk shrunkCenter
  ring

theorem M1_2_OutlierExcessStrictPos {W lam r0 t : ℝ}
    (hW : 0 < W) (hlam : 0 < lam) (hne : t ≠ r0) :
    0 < outlierExcessRisk W lam r0 t := by
  rw [M1_1_OutlierExcessClosedForm]
  have h : t - r0 ≠ 0 := sub_ne_zero.mpr hne
  positivity

theorem M1_3_UnboundedRiskRatio {V0 M lam r0 t : ℝ}
    (hV0 : 0 < V0) (hM : 0 < M) (hlam : 0 < lam) (hne : t ≠ r0) :
    ∃ W : ℝ, 0 < W ∧ M * V0 < V0 + outlierExcessRisk W lam r0 t := by
  have h : t - r0 ≠ 0 := sub_ne_zero.mpr hne
  have hc : 0 < lam ^ 2 * (t - r0) ^ 2 := by positivity
  refine ⟨M * V0 / (lam ^ 2 * (t - r0) ^ 2), by positivity, ?_⟩
  rw [M1_1_OutlierExcessClosedForm]
  have e : M * V0 / (lam ^ 2 * (t - r0) ^ 2) * lam ^ 2 * (t - r0) ^ 2 = M * V0 := by
    field_simp
  rw [e]
  linarith

theorem M1_4_ConcreteFiveXRegression :
    let V0 : ℝ := 63 / 4
    let W : ℝ := 1024
    let lam : ℝ := 1 / 2
    let r0 : ℝ := 0
    let t : ℝ := 1 / 2
    5 * V0 < V0 + outlierExcessRisk W lam r0 t := by
  intro V0 W lam r0 t
  rw [M1_1_OutlierExcessClosedForm]
  norm_num [V0, W, lam, r0, t]

theorem M1_5_ZeroWeightFallbackZeroExcess (W r0 t : ℝ) :
    outlierExcessRisk W 0 r0 t = 0 := by
  unfold outlierExcessRisk shrunkCenter
  ring

end PureMathWave6.M1
