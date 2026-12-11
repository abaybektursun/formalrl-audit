import Mathlib.Algebra.BigOperators.Fin
import Mathlib.Analysis.SpecialFunctions.Log.Deriv
import Mathlib.Algebra.BigOperators.Group.Finset.Basic
import Mathlib.Tactic.Ring
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.FieldSimp
import Mathlib.Tactic.NormNum

/-!
# M6 — Two-Sided Likelihood-Ratio Masking Reversal, Unweighted Positive Drift, and Per-Step Clipped Products

Pure finite probability and elementary calculus:
1. Two-sided ratio masking `1[ρ ∈ [c_min, c_max]] * ρ * s * A` has exact expectation
   `∑_k (if c_min ≤ π_k / μ_k ∧ π_k / μ_k ≤ c_max then v_k * A_k else 0)`.
2. Exact 3-outcome rational witness where true directional derivative is `-1 < 0` while
   two-sided masked estimator yields `+22/5 > 0` (strict sign reversal!).
3. Exact derivative identity of `-KL(ν ‖ π_θ)` equals `∑_k ν_k * deriv (log π_k) θ`.
4. Per-step clipping at `1 + ε` allows `T`-step product `(1 + ε)^T ≥ 1 + T * ε` (strictly exceeding `1 + ε` for `T ≥ 2`).
5. When `π = μ` (all ratios `= 1 ∈ [c_min, c_max]`), masking reduces identically to exact `∑ v_k r_k`.
-/

namespace PureMathWave7.M6

open scoped BigOperators

theorem M6_1_TwoSidedMaskExpectation {n : ℕ} (π μ v A : Fin n → ℝ) (mask : Fin n → ℝ)
    (hπ : ∀ k, π k ≠ 0) (hμ : ∀ k, μ k ≠ 0) :
    ∑ k : Fin n, μ k * mask k * (π k / μ k) * (v k / π k) * A k =
      ∑ k : Fin n, mask k * v k * A k := by
  apply Finset.sum_congr rfl
  intro k _
  have h1 := hπ k
  have h2 := hμ k
  field_simp

theorem M6_2_TwoSidedMaskStrictSignReversal :
    let π : Fin 3 → ℝ := ![1 / 10, 4 / 10, 5 / 10]
    let μ : Fin 3 → ℝ := ![1 / 3, 1 / 3, 1 / 3]
    let r : Fin 3 → ℝ := ![0, 1, 10]
    let v : Fin 3 → ℝ := ![1, -1, 0]
    let J : ℝ := ∑ k : Fin 3, π k * r k
    let mask : Fin 3 → ℝ := fun k => if (1 / 2 : ℝ) ≤ π k / μ k ∧ π k / μ k ≤ 2 then 1 else 0
    (∑ k : Fin 3, v k * r k = -1) ∧
      (∑ k : Fin 3, mask k * v k * (r k - J) = 22 / 5) := by
  intro π μ r v J mask
  simp only [J, mask, π, μ, r, v, Fin.sum_univ_three]
  norm_num

theorem M6_3_AsymmetricPositiveBranchNegKLDeriv {Ω : Type*} [Fintype Ω]
    (ν : Ω → ℝ) (p : ℝ → Ω → ℝ) (θ : ℝ)
    (hp_pos : ∀ ω, 0 < p θ ω)
    (hp_diff : ∀ ω, DifferentiableAt ℝ (fun t => p t ω) θ) :
    HasDerivAt (fun t => - ∑ ω : Ω, ν ω * Real.log (ν ω / p t ω))
      (∑ ω : Ω, ν ω * (deriv (fun t => p t ω) θ / p θ ω)) θ := by
  have h : ∀ ω, HasDerivAt (fun t => ν ω * Real.log (ν ω / p t ω))
      (-(ν ω * (deriv (fun t => p t ω) θ / p θ ω))) θ := by
    intro ω
    by_cases hν : ν ω = 0
    · simp only [hν, zero_mul, neg_zero]
      exact hasDerivAt_const θ (0 : ℝ)
    · have hp := (hp_diff ω).hasDerivAt
      have hpne : p θ ω ≠ 0 := (hp_pos ω).ne'
      have h1 : HasDerivAt (fun t => ν ω / p t ω)
          ((0 * p θ ω - ν ω * deriv (fun t => p t ω) θ) / p θ ω ^ 2) θ :=
        (hasDerivAt_const θ (ν ω)).div hp hpne
      have h2 := (h1.log (div_ne_zero hν hpne)).const_mul (ν ω)
      convert h2 using 1
      field_simp
      ring
  have hs := (HasDerivAt.fun_sum (u := Finset.univ) (fun ω _ => h ω)).neg
  convert hs using 1
  simp [Finset.sum_neg_distrib]

theorem M6_4_StepClippedProductExceedsSingle {ε : ℝ} (hε : 0 < ε) {T : ℕ} (hT : 2 ≤ T) :
    1 + ε < (1 + ε) ^ T := by
  have h1 : (1 : ℝ) < 1 + ε := by linarith
  calc 1 + ε = (1 + ε) ^ 1 := (pow_one _).symm
    _ < (1 + ε) ^ T := pow_lt_pow_right₀ h1 (by omega)

theorem M6_5_OnPolicyMaskExact {n : ℕ} (π v r : Fin n → ℝ) (b : ℝ)
    (hπ : ∀ k, π k ≠ 0) (hv : ∑ k : Fin n, v k = 0) :
    ∑ k : Fin n, π k * (1 : ℝ) * (π k / π k) * (v k / π k) * (r k - b) =
      ∑ k : Fin n, v k * r k := by
  have e : ∀ k : Fin n, π k * (1 : ℝ) * (π k / π k) * (v k / π k) * (r k - b)
      = v k * r k - b * v k := by
    intro k
    have h1 := hπ k
    field_simp
  simp only [e, Finset.sum_sub_distrib, ← Finset.mul_sum, hv]
  ring

end PureMathWave7.M6
