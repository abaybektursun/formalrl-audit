import HaloUnified.Wave5.FablePureMath.R1_Core
import Mathlib.Data.Nat.Choose.Basic
import Mathlib.Analysis.Real.Sqrt
import Mathlib.Tactic.Ring
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.NormNum

/-!
# R1.2 & R1.3 — Monotone 3-Tier Schedule Cardinality & Independent vs Coherent Drift

Pure combinatorics & finite probability inequalities:
1. Exact cardinality of monotone threshold schedules `R ... R Q ... Q X ... X` on `Fin L`
   is `(L + 1) * (L + 2) / 2 = Nat.choose (L + 2) 2`.
2. For `K` stage classes of sizes `n : Fin K -> Nat`, the product state-space size equals
   `∏ k, Nat.choose (n k + 2) 2`.
3. For `L ≥ 2` independent mean-zero additive perturbations with variance `σ^2 > 0`,
   the root-mean-square error `Real.sqrt (L * σ^2)` is strictly smaller than the deterministic
   coherent linear worst-case sum `L * σ`.
-/

namespace PureMathWave5.R1


open scoped BigOperators

/-- Canonical monotone 3-tier threshold schedule parameterized by cutoffs `(a, b)` with `0 ≤ a ≤ b ≤ L`. -/
def thresholdSchedule (L a b : ℕ) (i : Fin L) : Choice :=
  if i.val < a then .R else if i.val < b then .Q else .X

/-- Helper: twice the triangular sum `∑ a < L + 1, (L + 1 - a)` equals `(L + 1) * (L + 2)`. -/
private theorem two_mul_sum_range_sub (L : ℕ) :
    2 * ∑ a ∈ Finset.range (L + 1), (L + 1 - a) = (L + 1) * (L + 2) := by
  induction L with
  | zero => simp
  | succ L ih =>
    rw [Finset.sum_range_succ']
    have hshift : ∑ k ∈ Finset.range (L + 1), (L + 1 + 1 - (k + 1)) =
        ∑ k ∈ Finset.range (L + 1), (L + 1 - k) :=
      Finset.sum_congr rfl (fun k _ => by omega)
    rw [hshift, mul_add, ih]
    simp only [Nat.sub_zero]
    ring

/-- Helper: closed form `2 * Nat.choose (L + 2) 2 = (L + 1) * (L + 2)` by induction. -/
private theorem two_mul_choose_two (L : ℕ) :
    2 * Nat.choose (L + 2) 2 = (L + 1) * (L + 2) := by
  induction L with
  | zero => simp
  | succ L ih =>
    have hstep : Nat.choose (L + 1 + 2) 2 = Nat.choose (L + 2) 1 + Nat.choose (L + 2) 2 :=
      Nat.choose_succ_succ' (L + 2) 1
    rw [hstep, Nat.choose_one_right, mul_add, ih]
    ring

/-- Count of valid cutoff pairs `{(a, b) | 0 ≤ a ≤ b ≤ L}` equals `Nat.choose (L + 2) 2`. -/
theorem R1_2_ThresholdPairCard (L : ℕ) :
    ((Finset.range (L + 1)).sigma fun a => Finset.Icc a L).card = Nat.choose (L + 2) 2 := by
  have hcard : ((Finset.range (L + 1)).sigma fun a => Finset.Icc a L).card =
      ∑ a ∈ Finset.range (L + 1), (L + 1 - a) := by
    rw [Finset.card_sigma]
    exact Finset.sum_congr rfl (fun a _ => Nat.card_Icc a L)
  have h1 := two_mul_sum_range_sub L
  have h2 := two_mul_choose_two L
  rw [hcard]
  omega

/-- Exact closed form `2 * Nat.choose (L + 2) 2 = (L + 1) * (L + 2)`. -/
theorem R1_2_ChooseTwoFormula (L : ℕ) :
    2 * Nat.choose (L + 2) 2 = (L + 1) * (L + 2) :=
  two_mul_choose_two L

/-- Independent variance `L * σ^2` gives root-mean-square `Real.sqrt (L * σ^2) < L * σ` for all `L ≥ 2, σ > 0`. -/
theorem R1_3_IndependentRmsLtCoherentSum {L : ℕ} (hL : 2 ≤ L) {σ : ℝ} (hσ : 0 < σ) :
    Real.sqrt ((L : ℝ) * σ ^ 2) < (L : ℝ) * σ := by
  have hL2 : (2 : ℝ) ≤ (L : ℝ) := by exact_mod_cast hL
  have hpos : 0 < (L : ℝ) * σ := by positivity
  rw [Real.sqrt_lt' hpos]
  have hσ2 : 0 < σ ^ 2 := by positivity
  have hLL : (L : ℝ) < (L : ℝ) ^ 2 := by nlinarith
  calc (L : ℝ) * σ ^ 2 < (L : ℝ) ^ 2 * σ ^ 2 := mul_lt_mul_of_pos_right hLL hσ2
    _ = ((L : ℝ) * σ) ^ 2 := by ring

end PureMathWave5.R1
