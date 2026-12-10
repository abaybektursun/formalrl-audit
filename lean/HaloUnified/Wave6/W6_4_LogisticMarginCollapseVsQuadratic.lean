import Mathlib.Analysis.SpecialFunctions.Log.Deriv
import Mathlib.Analysis.SpecialFunctions.ExpDeriv
import Mathlib.Analysis.Calculus.Deriv.Pow
import Mathlib.Tactic.Ring
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.Positivity

/-!
# M4 — Logistic Margin Loss (No Finite Minimizer) vs. Quadratic Margin Loss (Overshoot Sign Reversal)

Pure 1D real analysis comparing two canonical margin losses on `ℝ`:
1. `logisticMarginLoss β Δ = log(1 + exp(-(β * Δ)))` for any `β > 0`:
   - Strictly positive everywhere on `ℝ`.
   - Strictly decreasing everywhere on `ℝ` (hence attains NO finite minimizer on `ℝ`,
     regardless of how large `β > 0` is!).
   - Infimum is `0` (`∀ ε > 0, ∃ Δ, logisticMarginLoss β Δ < ε`).
   - Derivative is strictly negative everywhere on `ℝ`.
2. `quadMarginLoss τ Δ = (Δ - 1 / (2 * τ)) ^ 2` for any `τ > 0`:
   - Unique global minimizer at `Δ* = 1 / (2 * τ)`.
   - Derivative equals `2 * (Δ - 1 / (2 * τ))`, which is strictly POSITIVE for all `Δ > 1 / (2 * τ)`
     (so steepest descent strictly reduces `Δ` once separation exceeds `1 / (2 * τ)`).
-/

namespace PureMathWave6.M4

noncomputable def logisticMarginLoss (β Δ : ℝ) : ℝ :=
  Real.log (1 + Real.exp (-(β * Δ)))

noncomputable def quadMarginLoss (τ Δ : ℝ) : ℝ :=
  (Δ - 1 / (2 * τ)) ^ 2

theorem M4_1_LogisticStrictlyPositive (β Δ : ℝ) :
    0 < logisticMarginLoss β Δ := by
  unfold logisticMarginLoss
  exact Real.log_pos (by linarith [Real.exp_pos (-(β * Δ))])

theorem M4_2_LogisticStrictlyDecreasing {β : ℝ} (hβ : 0 < β) :
    StrictAnti (logisticMarginLoss β) := by
  intro a b hab
  unfold logisticMarginLoss
  apply Real.log_lt_log (by positivity)
  have : Real.exp (-(β * b)) < Real.exp (-(β * a)) := by
    apply Real.exp_lt_exp.mpr
    nlinarith
  linarith

theorem M4_3_LogisticNoFiniteMinimizer {β : ℝ} (hβ : 0 < β) :
    ¬ ∃ Δ_star : ℝ, ∀ Δ : ℝ, logisticMarginLoss β Δ_star ≤ logisticMarginLoss β Δ := by
  rintro ⟨d, h⟩
  have h1 := M4_2_LogisticStrictlyDecreasing hβ (lt_add_one d)
  have h2 := h (d + 1)
  linarith

theorem M4_4_LogisticInfimumZero {β ε : ℝ} (hβ : 0 < β) (hε : 0 < ε) :
    ∃ Δ : ℝ, logisticMarginLoss β Δ < ε := by
  refine ⟨(1 - Real.log ε) / β, ?_⟩
  unfold logisticMarginLoss
  have e : β * ((1 - Real.log ε) / β) = 1 - Real.log ε := by
    field_simp
  rw [e]
  have h1 : Real.exp (-(1 - Real.log ε)) < ε := by
    calc Real.exp (-(1 - Real.log ε)) < Real.exp (Real.log ε) :=
          Real.exp_lt_exp.mpr (by linarith)
      _ = ε := Real.exp_log hε
  have hpos : 0 < 1 + Real.exp (-(1 - Real.log ε)) := by positivity
  have h2 := Real.log_le_sub_one_of_pos hpos
  linarith

theorem M4_5_LogisticDerivStrictNeg {β : ℝ} (hβ : 0 < β) (Δ : ℝ) :
    deriv (logisticMarginLoss β) Δ < 0 := by
  have h1 : HasDerivAt (fun Δ : ℝ => -(β * Δ)) (-(β * 1)) Δ :=
    ((hasDerivAt_id Δ).const_mul β).neg
  have h2 := (h1.exp).const_add 1
  have h3 : HasDerivAt (logisticMarginLoss β) _ Δ := h2.log (by positivity)
  rw [h3.deriv]
  apply div_neg_of_neg_of_pos _ (by positivity)
  have := Real.exp_pos (-(β * Δ))
  nlinarith

theorem M4_6_QuadUniqueGlobalMin {τ : ℝ} (hτ : 0 < τ) (Δ : ℝ) :
    0 ≤ quadMarginLoss τ Δ ∧
      (quadMarginLoss τ Δ = 0 ↔ Δ = 1 / (2 * τ)) := by
  unfold quadMarginLoss
  refine ⟨by positivity, ?_⟩
  rw [pow_eq_zero_iff (by norm_num), sub_eq_zero]

theorem M4_7_QuadOvershootDerivStrictPos {τ Δ : ℝ} (hτ : 0 < τ) (hgt : 1 / (2 * τ) < Δ) :
    0 < deriv (quadMarginLoss τ) Δ := by
  have h : HasDerivAt (quadMarginLoss τ) (2 * (Δ - 1 / (2 * τ)) ^ 1 * 1) Δ := by
    have h0 : HasDerivAt (fun x : ℝ => (x - 1 / (2 * τ)) ^ 2)
        ((2 : ℕ) * (Δ - 1 / (2 * τ)) ^ (2 - 1) * 1) Δ :=
      ((hasDerivAt_id Δ).sub_const (1 / (2 * τ))).fun_pow 2
    have e : quadMarginLoss τ = fun x : ℝ => (x - 1 / (2 * τ)) ^ 2 := rfl
    rw [e]
    convert h0 using 1
  rw [h.deriv]
  have : 0 < Δ - 1 / (2 * τ) := by linarith
  nlinarith

end PureMathWave6.M4
