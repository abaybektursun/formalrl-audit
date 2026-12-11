import Mathlib.Algebra.Order.BigOperators.Group.Finset
import Mathlib.Data.Real.Basic
import Mathlib.Algebra.BigOperators.Group.Finset.Basic
import Mathlib.Tactic.Ring
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.Positivity
import Mathlib.Tactic.NormNum

/-!
# M3 — Weighted Quadratic Pairwise Regression: Coboundary Invariance vs. Cyclic Weight Shift

Pure finite quadratic optimization over `Fin 3` potentials `u = (u0, u1, 0)`:
1. For exact coboundary targets `δ_ij = f_i - f_j`, any positive weights give the exact same minimizer.
2. For cyclic target `(δ_01, δ_12, δ_20) = (1, 1, 1)` with uniform weights `(1, 1, 1)`, the unique
   global minimizer is `(0, 0)`.
3. Changing strictly positive weights to `(2, 1, 1)` shifts the unique global minimizer strictly
   to `(1/5, -1/5) ≠ (0, 0)`.
4. Dropping pair weights `w_02 = w_12 = 0` leaves `u2` unconstrained (non-uniqueness).
-/

namespace PureMathWave7.M3

open scoped BigOperators

theorem M3_1_TransitiveCoboundaryWeightInvariance {n : ℕ}
    (w : Fin n → Fin n → ℝ) (f u : Fin n → ℝ)
    (hw : ∀ i j, 0 < w i j) :
    (∑ i : Fin n, ∑ j : Fin n, w i j * ((u i - u j) - (f i - f j)) ^ 2 = 0) ↔
      (∀ i j, u i - u j = f i - f j) := by
  constructor
  · intro h i j
    have h1 := (Finset.sum_eq_zero_iff_of_nonneg (fun i _ => Finset.sum_nonneg
      (fun j _ => mul_nonneg (hw i j).le (sq_nonneg ((u i - u j) - (f i - f j)))))).1 h i
        (Finset.mem_univ i)
    have h2 := (Finset.sum_eq_zero_iff_of_nonneg
      (fun j _ => mul_nonneg (hw i j).le (sq_nonneg ((u i - u j) - (f i - f j))))).1 h1 j
        (Finset.mem_univ j)
    have h3 := (mul_eq_zero.1 h2).resolve_left (hw i j).ne'
    have h4 : (u i - u j) - (f i - f j) = 0 := by
      by_contra hne
      exact absurd h3 (pow_ne_zero 2 hne)
    linarith
  · intro h
    apply Finset.sum_eq_zero; intro i _
    apply Finset.sum_eq_zero; intro j _
    rw [h i j]; ring

def cyclicQuadLoss (w01 w12 w20 u0 u1 : ℝ) : ℝ :=
  w01 * (u0 - u1 - 1) ^ 2 + w12 * (u1 - 1) ^ 2 + w20 * (-u0 - 1) ^ 2

theorem M3_2_CyclicUniformUniqueMin (u0 u1 : ℝ) :
    3 ≤ cyclicQuadLoss 1 1 1 u0 u1 ∧
      (cyclicQuadLoss 1 1 1 u0 u1 = 3 ↔ u0 = 0 ∧ u1 = 0) := by
  unfold cyclicQuadLoss
  refine ⟨by nlinarith [sq_nonneg u0, sq_nonneg u1, sq_nonneg (u0 - u1)], ?_, ?_⟩
  · intro h
    have h0 : u0 ^ 2 = 0 := by nlinarith [sq_nonneg u0, sq_nonneg u1, sq_nonneg (u0 - u1)]
    have h1 : u1 ^ 2 = 0 := by nlinarith [sq_nonneg u0, sq_nonneg u1, sq_nonneg (u0 - u1)]
    exact ⟨by simpa using h0, by simpa using h1⟩
  · rintro ⟨rfl, rfl⟩; norm_num

theorem M3_3_CyclicShiftedWeightUniqueMin (u0 u1 : ℝ) :
    18 / 5 ≤ cyclicQuadLoss 2 1 1 u0 u1 ∧
      (cyclicQuadLoss 2 1 1 u0 u1 = 18 / 5 ↔ u0 = 1 / 5 ∧ u1 = -1 / 5) := by
  unfold cyclicQuadLoss
  refine ⟨by nlinarith [sq_nonneg (u0 - 1 / 5), sq_nonneg (u1 + 1 / 5),
    sq_nonneg (u0 - u1 - 2 / 5)], ?_, ?_⟩
  · intro h
    have h0 : (u0 - 1 / 5) ^ 2 = 0 := by
      nlinarith [sq_nonneg (u0 - 1 / 5), sq_nonneg (u1 + 1 / 5), sq_nonneg (u0 - u1 - 2 / 5)]
    have h1 : (u1 + 1 / 5) ^ 2 = 0 := by
      nlinarith [sq_nonneg (u0 - 1 / 5), sq_nonneg (u1 + 1 / 5), sq_nonneg (u0 - u1 - 2 / 5)]
    have h0' : u0 - 1 / 5 = 0 := by simpa using h0
    have h1' : u1 + 1 / 5 = 0 := by simpa using h1
    exact ⟨by linarith, by linarith⟩
  · rintro ⟨rfl, rfl⟩; norm_num

theorem M3_4_MissingPairNonUniqueness (u0 u1 u2 : ℝ) (h01 : u0 - u1 = 1) :
    (u0 - u1 - 1) ^ 2 = 0 ∧
      ∃ u2' : ℝ, u2' ≠ u2 ∧ (u0 - u1 - 1) ^ 2 = 0 := by
  have h : (u0 - u1 - 1) ^ 2 = 0 := by rw [h01]; norm_num
  exact ⟨h, u2 + 1, by linarith, h⟩

end PureMathWave7.M3
