import Mathlib.Data.Real.Basic
import Mathlib.Algebra.BigOperators.Group.Finset.Basic
import Mathlib.Tactic.Ring
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.Positivity

/-!
# M4 — Exponentially-Weighted Residual Telescoping, Horizon-Zeroing Bias & Imperfect Value Sign Reversal

Pure finite-sum induction and algebra on `Fin T` sequences.
-/

namespace PureMathWave9.M4

open scoped BigOperators

theorem M4_1_TelescopingAtLambdaOne (γ : ℝ) (r V : ℕ → ℝ) (T : ℕ) :
    ∑ l ∈ Finset.range T, γ ^ l * (r l + γ * V (l + 1) - V l) =
      (∑ l ∈ Finset.range T, γ ^ l * r l) + γ ^ T * V T - V 0 := by
  induction T with
  | zero => simp
  | succ n ih =>
    rw [Finset.sum_range_succ, Finset.sum_range_succ, ih, pow_succ]; ring

theorem M4_2_GeneralLambdaBiasIdentity (γ «λ» : ℝ) (r V Vtrue : ℕ → ℝ) (T : ℕ)
    (hVtrue : ∀ l, r l + γ * Vtrue (l + 1) = Vtrue l) :
    (∑ l ∈ Finset.range T, (γ * «λ») ^ l * (r l + γ * V (l + 1) - V l)) -
      (∑ l ∈ Finset.range T, (γ * «λ») ^ l * (r l + γ * Vtrue (l + 1) - Vtrue l)) =
    ∑ l ∈ Finset.range T, (γ * «λ») ^ l * (γ * (V (l + 1) - Vtrue (l + 1)) - (V l - Vtrue l)) := by
  rw [← Finset.sum_sub_distrib]
  exact Finset.sum_congr rfl fun l _ => by ring

theorem M4_3_HorizonZeroingExactBias (γ : ℝ) (r Vtrue : ℕ → ℝ) (T : ℕ) :
    let Vtrunc : ℕ → ℝ := fun k => if k = T then 0 else Vtrue k
    ((∑ l ∈ Finset.range T, γ ^ l * r l) + γ ^ T * Vtrunc T - Vtrunc 0) -
      ((∑ l ∈ Finset.range T, γ ^ l * r l) + γ ^ T * Vtrue T - Vtrue 0) =
    if T = 0 then 0 else -(γ ^ T * Vtrue T) := by
  intro Vtrunc
  by_cases hT : T = 0
  · subst hT; simp [Vtrunc]
  · have h1 : Vtrunc T = 0 := by simp [Vtrunc]
    have h2 : Vtrunc 0 = Vtrue 0 := by simp [Vtrunc, Ne.symm hT]
    rw [h1, h2]; simp [hT]

theorem M4_4_TwoStepImperfectValueField (γ «λ» : ℝ) :
    let g1 := -2 * γ + 4 * γ * «λ»
    let g0 := 2 * γ - 2 * γ * «λ»
    g1 - g0 = γ * (6 * «λ» - 4) := by
  intro g1 g0
  simp only [g1, g0]; ring

theorem M4_5_ImperfectValueSignReversal {γ «λ» : ℝ} (hγ : 0 < γ) («hλ» : «λ» < 2 / 3) :
    γ * (6 * «λ» - 4) < 0 ∧ 0 < 2 * γ := by
  exact ⟨mul_neg_of_pos_of_neg hγ (by linarith), by linarith⟩

end PureMathWave9.M4
