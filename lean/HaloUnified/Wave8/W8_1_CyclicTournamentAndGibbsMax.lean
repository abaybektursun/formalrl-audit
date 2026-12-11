import Mathlib.Analysis.SpecialFunctions.Log.Basic
import Mathlib.Analysis.SpecialFunctions.ExpDeriv
import Mathlib.Algebra.BigOperators.Group.Finset.Basic
import Mathlib.Tactic.Ring
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.FieldSimp
import Mathlib.Tactic.Positivity
import Mathlib.Tactic.NormNum

/-!
# M1 — Cyclic Pairwise Tournaments, Discrete Relative Entropy, and Exponential Tilting

Pure finite probability and real analysis:
1. Logistic score comparisons `sig(r_i - r_j) > 1/2 ↔ r_i > r_j` are strictly transitive.
2. No scalar potential `r : Fin 3 → ℝ` represents a strict cyclic 3-tournament.
3. Exact product-of-odds unity `odds(0,1) * odds(1,2) * odds(2,0) = 1` rules out cyclic `2/3` odds (`8 ≠ 1`).
4. Discrete relative entropy `KL(p ‖ q) ≥ 0` on finite positive probability vectors, with `= 0 ↔ p = q`.
5. Exponential tilting `p*_i = q_i * exp(r_i / β) / Z` uniquely maximizes `∑ p_i r_i - β * KL(p ‖ q)`.
6. Proxy over-optimization witness: tilting toward `r_proxy = (0, 0, 2)` at `β = 1` strictly lowers
   true expected payoff `r_true = (1, 1, 0)` below the uniform baseline `2/3`.
-/

namespace PureMathWave8.M1

open scoped BigOperators

noncomputable def sig (t : ℝ) : ℝ := 1 / (1 + Real.exp (-t))

noncomputable def klDiv {Ω : Type*} [Fintype Ω] (p q : Ω → ℝ) : ℝ :=
  ∑ ω : Ω, p ω * Real.log (p ω / q ω)

theorem M1_1_LogisticScoreStrictTransitivity (a b : ℝ) :
    (1 / 2 : ℝ) < sig (a - b) ↔ b < a := by
  unfold sig
  have hpos : 0 < 1 + Real.exp (-(a - b)) := by positivity
  rw [lt_div_iff₀ hpos]
  constructor
  · intro h
    have h1 : Real.exp (-(a - b)) < 1 := by linarith
    have h2 := Real.exp_lt_one_iff.mp h1
    linarith
  · intro h
    have h1 : Real.exp (-(a - b)) < 1 := Real.exp_lt_one_iff.mpr (by linarith)
    linarith

theorem M1_2_CyclicTournamentNoScalarModel :
    ¬ ∃ r : Fin 3 → ℝ,
        (1 / 2 : ℝ) < sig (r 0 - r 1) ∧
        (1 / 2 : ℝ) < sig (r 1 - r 2) ∧
        (1 / 2 : ℝ) < sig (r 2 - r 0) := by
  rintro ⟨r, h1, h2, h3⟩
  rw [M1_1_LogisticScoreStrictTransitivity] at h1 h2 h3
  linarith

lemma odds_eq (t : ℝ) : sig t / (1 - sig t) = Real.exp t := by
  unfold sig
  have hE : 0 < Real.exp (-t) := Real.exp_pos _
  have h1 : 1 - 1 / (1 + Real.exp (-t)) = Real.exp (-t) / (1 + Real.exp (-t)) := by
    field_simp
    ring
  rw [h1, show Real.exp t = (Real.exp (-t))⁻¹ by rw [Real.exp_neg, inv_inv]]
  field_simp

theorem M1_3_LogisticOddsProductUnity (r : Fin 3 → ℝ) :
    (sig (r 0 - r 1) / (1 - sig (r 0 - r 1))) *
      (sig (r 1 - r 2) / (1 - sig (r 1 - r 2))) *
      (sig (r 2 - r 0) / (1 - sig (r 2 - r 0))) = 1 := by
  rw [odds_eq, odds_eq, odds_eq, ← Real.exp_add, ← Real.exp_add]
  have h : r 0 - r 1 + (r 1 - r 2) + (r 2 - r 0) = 0 := by ring
  rw [h, Real.exp_zero]

theorem M1_4_FiniteKLNonnegAndZeroIff {Ω : Type*} [Fintype Ω]
    (p q : Ω → ℝ)
    (hp_pos : ∀ ω, 0 < p ω) (hq_pos : ∀ ω, 0 < q ω)
    (hp_sum : ∑ ω : Ω, p ω = 1) (hq_sum : ∑ ω : Ω, q ω = 1) :
    0 ≤ klDiv p q ∧ (klDiv p q = 0 ↔ p = q) := by
  have hterm : ∀ ω, p ω - q ω ≤ p ω * Real.log (p ω / q ω) := by
    intro ω
    have h := Real.log_le_sub_one_of_pos (div_pos (hq_pos ω) (hp_pos ω))
    have h2 : Real.log (q ω / p ω) = - Real.log (p ω / q ω) := by
      rw [← Real.log_inv, inv_div]
    rw [h2] at h
    have h3 : p ω * (q ω / p ω - 1) = q ω - p ω := by
      have := (hp_pos ω).ne'
      field_simp
    have h4 := mul_le_mul_of_nonneg_left h (hp_pos ω).le
    rw [h3] at h4
    linarith
  have hsum : ∑ ω : Ω, (p ω - q ω) = 0 := by
    rw [Finset.sum_sub_distrib, hp_sum, hq_sum, sub_self]
  have hnn : 0 ≤ klDiv p q := by
    unfold klDiv
    rw [← hsum]
    exact Finset.sum_le_sum fun ω _ => hterm ω
  refine ⟨hnn, ?_, ?_⟩
  · intro h0
    have hz : ∑ ω : Ω, (p ω * Real.log (p ω / q ω) - (p ω - q ω)) = 0 := by
      rw [Finset.sum_sub_distrib, hsum, sub_zero]
      exact h0
    have hall := (Finset.sum_eq_zero_iff_of_nonneg
      (fun ω _ => sub_nonneg.mpr (hterm ω))).mp hz
    funext ω
    by_contra hne
    have hω := hall ω (Finset.mem_univ ω)
    have hne' : q ω / p ω ≠ 1 := by
      intro h1
      rw [div_eq_one_iff_eq (hp_pos ω).ne'] at h1
      exact hne h1.symm
    have h := Real.log_lt_sub_one_of_pos (div_pos (hq_pos ω) (hp_pos ω)) hne'
    have h2 : Real.log (q ω / p ω) = - Real.log (p ω / q ω) := by
      rw [← Real.log_inv, inv_div]
    rw [h2] at h
    have h3 : p ω * (q ω / p ω - 1) = q ω - p ω := by
      have := (hp_pos ω).ne'
      field_simp
    have h4 := mul_lt_mul_of_pos_left h (hp_pos ω)
    rw [h3] at h4
    linarith
  · intro h
    subst h
    unfold klDiv
    apply Finset.sum_eq_zero
    intro ω _
    rw [div_self (hp_pos ω).ne', Real.log_one, mul_zero]

theorem M1_5_KLRegularizedTiltingUniqueMax {Ω : Type*} [Fintype Ω] [Nonempty Ω]
    (p q r : Ω → ℝ) {β : ℝ} (hβ : 0 < β)
    (hp_pos : ∀ ω, 0 < p ω) (hq_pos : ∀ ω, 0 < q ω)
    (hp_sum : ∑ ω : Ω, p ω = 1) :
    let Z : ℝ := ∑ ω : Ω, q ω * Real.exp (r ω / β)
    let p_star : Ω → ℝ := fun ω => q ω * Real.exp (r ω / β) / Z
    (∑ ω : Ω, p ω * r ω - β * klDiv p q ≤ β * Real.log Z) ∧
      (∑ ω : Ω, p ω * r ω - β * klDiv p q = β * Real.log Z ↔ p = p_star) := by
  intro Z p_star
  have hZ : 0 < Z :=
    Finset.sum_pos (fun ω _ => mul_pos (hq_pos ω) (Real.exp_pos _)) Finset.univ_nonempty
  have hps_pos : ∀ ω, 0 < p_star ω := fun ω =>
    div_pos (mul_pos (hq_pos ω) (Real.exp_pos _)) hZ
  have hps_sum : ∑ ω : Ω, p_star ω = 1 := by
    show ∑ ω : Ω, q ω * Real.exp (r ω / β) / Z = 1
    simp only [div_eq_mul_inv]
    rw [← Finset.sum_mul]
    exact mul_inv_cancel₀ hZ.ne'
  have hterm : ∀ ω, p ω * Real.log (p ω / p_star ω) =
      p ω * Real.log (p ω / q ω) - p ω * r ω * β⁻¹ + p ω * Real.log Z := by
    intro ω
    have hp := (hp_pos ω).ne'
    have hq := (hq_pos ω).ne'
    have hqe : q ω * Real.exp (r ω / β) ≠ 0 := mul_ne_zero hq (Real.exp_ne_zero _)
    show p ω * Real.log (p ω / (q ω * Real.exp (r ω / β) / Z)) = _
    rw [Real.log_div hp (div_ne_zero hqe hZ.ne'), Real.log_div hqe hZ.ne',
      Real.log_mul hq (Real.exp_ne_zero _), Real.log_exp, Real.log_div hp hq]
    ring
  have hkl : klDiv p p_star = klDiv p q - (∑ ω : Ω, p ω * r ω) * β⁻¹ + Real.log Z := by
    unfold klDiv
    rw [Finset.sum_congr rfl (fun ω _ => hterm ω), Finset.sum_add_distrib,
      Finset.sum_sub_distrib, ← Finset.sum_mul, ← Finset.sum_mul, hp_sum, one_mul]
  obtain ⟨h0, hiff⟩ := M1_4_FiniteKLNonnegAndZeroIff p p_star hp_pos hps_pos hp_sum hps_sum
  have hcancel : β * ((∑ ω : Ω, p ω * r ω) * β⁻¹) = ∑ ω : Ω, p ω * r ω := by
    rw [mul_comm, mul_assoc, inv_mul_cancel₀ hβ.ne', mul_one]
  have heq : ∑ ω : Ω, p ω * r ω - β * klDiv p q = β * Real.log Z - β * klDiv p p_star := by
    rw [hkl]
    linear_combination (-1 : ℝ) * hcancel
  rw [heq]
  constructor
  · linarith [mul_nonneg hβ.le h0]
  · constructor
    · intro h
      have h1 : β * klDiv p p_star = 0 := by linarith
      rcases mul_eq_zero.mp h1 with h2 | h2
      · exact absurd h2 hβ.ne'
      · exact hiff.mp h2
    · intro h
      rw [hiff.mpr h]
      ring

theorem M1_6_ProxyOveroptimizationWitness :
    let Z : ℝ := (1 / 3 : ℝ) * Real.exp 0 + (1 / 3 : ℝ) * Real.exp 0 + (1 / 3 : ℝ) * Real.exp 2
    let p0 : ℝ := (1 / 3 : ℝ) * Real.exp 0 / Z
    let p1 : ℝ := (1 / 3 : ℝ) * Real.exp 0 / Z
    let p2 : ℝ := (1 / 3 : ℝ) * Real.exp 2 / Z
    p0 * 1 + p1 * 1 + p2 * 0 < (1 / 3 : ℝ) * 1 + (1 / 3 : ℝ) * 1 + (1 / 3 : ℝ) * 0 := by
  dsimp only
  rw [Real.exp_zero]
  have he : 1 < Real.exp 2 := by
    have := Real.add_one_lt_exp (show (2 : ℝ) ≠ 0 by norm_num)
    linarith
  have hZ : 0 < (1 / 3 : ℝ) * 1 + 1 / 3 * 1 + 1 / 3 * Real.exp 2 := by positivity
  have key : (1 / 3 : ℝ) * 1 / (1 / 3 * 1 + 1 / 3 * 1 + 1 / 3 * Real.exp 2) < 1 / 3 := by
    rw [div_lt_iff₀ hZ]
    nlinarith
  linarith

end PureMathWave8.M1
