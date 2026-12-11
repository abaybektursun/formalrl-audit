import Mathlib.Analysis.Calculus.Deriv.Basic
import Mathlib.Algebra.BigOperators.Group.Finset.Basic
import Mathlib.Tactic.Ring
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.FieldSimp
import Mathlib.Tactic.Positivity
import Mathlib.Tactic.NormNum

/-!
# M5 — Clipped Ratio Surrogate: Single-State Bound, Unbounded Ratio, Two-State Drop, and Rollback Fix

Pure real inequalities on `clipSurr(r, A, ε) = min (r * A) (max (1 - ε) (min (1 + ε) r) * A)`:
1. Local first-order match at `p = p_old`.
2. On ANY single-state finite space with exact centered weights `A_a = R_a - ∑ p_old R`,
   `∑ p_old * clipSurr(p/p_old, A, ε) ≤ ∑ p R - ∑ p_old R` ALWAYS!
3. Universal unbounded ratio: ∀ `ε ∈ (0, 1)`, ∀ `M > 1 + ε`, there exist `p_old, p_new` with
   `r_1 = p_new / p_old = M > 1 + ε` achieving STRICTLY HIGHER clipped surrogate than `r_1 = 1 + ε`!
4. Clipped plateau has zero derivative (no restoring force against oversized ratios).
5. Concrete 2-state rational witness (`γ = 1/2, ε = 1/5`): clipped surrogate `= +1/5 > 0`,
   yet true value strictly decreases `η(q) - η(p) = -3/10 < 0`!
6. Adding a negative rollback slope `-κ * (r - (1 + ε))` (`κ > 0`) drives the surrogate to `-∞` as `r → +∞`.
-/

namespace PureMathWave9.M5

open scoped BigOperators

def clipVal (ε r : ℝ) : ℝ := max (1 - ε) (min (1 + ε) r)

def clipTerm (ε r A : ℝ) : ℝ := min (r * A) (clipVal ε r * A)

private lemma clipTerm_mid {ε r A : ℝ} (h1 : 1 - ε ≤ r) (h2 : r ≤ 1 + ε) :
    clipTerm ε r A = r * A := by
  unfold clipTerm clipVal
  rw [min_eq_right h2, max_eq_right h1, min_self]

theorem M5_1_SingleStateClippedUpperBound {Ω : Type*} [Fintype Ω]
    (p_old p R : Ω → ℝ) (ε : ℝ)
    (hp_pos : ∀ a, 0 < p_old a)
    (hp_sum : ∑ a : Ω, p_old a = 1) (hq_sum : ∑ a : Ω, p a = 1) :
    let J_old := ∑ a : Ω, p_old a * R a
    ∑ a : Ω, p_old a * clipTerm ε (p a / p_old a) (R a - J_old) ≤
      (∑ a : Ω, p a * R a) - J_old := by
  intro J_old
  have h : ∀ a, p_old a * clipTerm ε (p a / p_old a) (R a - J_old) ≤ p a * (R a - J_old) := by
    intro a
    have h1 : clipTerm ε (p a / p_old a) (R a - J_old) ≤ p a / p_old a * (R a - J_old) :=
      min_le_left _ _
    have hne : p_old a ≠ 0 := (hp_pos a).ne'
    calc p_old a * clipTerm ε (p a / p_old a) (R a - J_old)
        ≤ p_old a * (p a / p_old a * (R a - J_old)) :=
          mul_le_mul_of_nonneg_left h1 (hp_pos a).le
      _ = p a * (R a - J_old) := by field_simp
  calc ∑ a : Ω, p_old a * clipTerm ε (p a / p_old a) (R a - J_old)
      ≤ ∑ a : Ω, p a * (R a - J_old) := Finset.sum_le_sum fun a _ => h a
    _ = (∑ a : Ω, p a * R a) - J_old := by
        simp only [mul_sub, Finset.sum_sub_distrib, ← Finset.sum_mul, hq_sum, one_mul]

theorem M5_2_ClipTermAtRatioOne {ε A : ℝ} (hε : 0 ≤ ε) :
    clipTerm ε 1 A = A := by
  rw [clipTerm_mid (r := 1) (by linarith) (by linarith), one_mul]

theorem M5_3_UniversalUnboundedRatio {ε M : ℝ} (hε0 : 0 < ε) (hε1 : ε < 1) (hM : 1 + ε < M) :
    let p_old : ℝ := ε / (M + ε + 1)
    let p_M : ℝ := M * p_old
    let p_edge : ℝ := (1 + ε) * p_old
    let A1 : ℝ := 1 - p_old
    let A0 : ℝ := -p_old
    let L : ℝ → ℝ := fun q =>
      p_old * clipTerm ε (q / p_old) A1 + (1 - p_old) * clipTerm ε ((1 - q) / (1 - p_old)) A0
    0 < p_old ∧ p_M < 1 ∧ p_M / p_old = M ∧ L p_edge < L p_M := by
  intro p_old p_M p_edge A1 A0 L
  have hden : 0 < M + ε + 1 := by linarith
  have hp : 0 < p_old := div_pos hε0 hden
  have hpe : p_old * (M + ε + 1) = ε := div_mul_cancel₀ _ hden.ne'
  have hp1 : p_old < 1 := (div_lt_one hden).mpr (by linarith)
  have hpM : p_M = M * p_old := rfl
  have hpE : p_edge = (1 + ε) * p_old := rfl
  have hA1 : A1 = 1 - p_old := rfl
  have hA0 : A0 = -p_old := rfl
  have hq : 0 < 1 - p_old := by linarith
  have hM1 : p_M < 1 := by nlinarith
  have h1 : p_edge / p_old = 1 + ε := mul_div_cancel_right₀ _ hp.ne'
  have h2 : p_M / p_old = M := mul_div_cancel_right₀ _ hp.ne'
  refine ⟨hp, hM1, h2, ?_⟩
  have hA1pos : 0 < A1 := hq
  have hc1 : clipTerm ε (1 + ε) A1 = (1 + ε) * A1 := clipTerm_mid (by linarith) le_rfl
  have hc2 : clipTerm ε M A1 = (1 + ε) * A1 := by
    unfold clipTerm clipVal
    rw [min_eq_left hM.le, max_eq_right (by linarith),
      min_eq_right (mul_le_mul_of_nonneg_right hM.le hA1pos.le)]
  have hc3 : clipTerm ε ((1 - p_edge) / (1 - p_old)) A0 = (1 - p_edge) / (1 - p_old) * A0 := by
    apply clipTerm_mid
    · rw [le_div_iff₀ hq]; nlinarith
    · rw [div_le_iff₀ hq]; nlinarith
  have hc4 : clipTerm ε ((1 - p_M) / (1 - p_old)) A0 = (1 - p_M) / (1 - p_old) * A0 := by
    apply clipTerm_mid
    · rw [le_div_iff₀ hq]; nlinarith
    · rw [div_le_iff₀ hq]; nlinarith
  show p_old * clipTerm ε (p_edge / p_old) A1 +
      (1 - p_old) * clipTerm ε ((1 - p_edge) / (1 - p_old)) A0 <
    p_old * clipTerm ε (p_M / p_old) A1 +
      (1 - p_old) * clipTerm ε ((1 - p_M) / (1 - p_old)) A0
  rw [h1, h2, hc1, hc2, hc3, hc4]
  have e1 : (1 - p_old) * ((1 - p_edge) / (1 - p_old) * A0) = (1 - p_edge) * A0 := by
    field_simp
  have e2 : (1 - p_old) * ((1 - p_M) / (1 - p_old) * A0) = (1 - p_M) * A0 := by
    field_simp
  rw [e1, e2]
  have hlt : p_edge < p_M := by rw [hpM, hpE]; exact mul_lt_mul_of_pos_right hM hp
  nlinarith

theorem M5_4_ClippedPositivePlateauZeroDeriv {ε A r0 : ℝ}
    (hε : 0 < ε) (hA : 0 < A) (hr0 : 1 + ε < r0) :
    deriv (fun r => clipTerm ε r A) r0 = 0 := by
  have h : (fun r => clipTerm ε r A) =ᶠ[nhds r0] fun _ => (1 + ε) * A := by
    filter_upwards [lt_mem_nhds hr0] with r hr
    unfold clipTerm clipVal
    rw [min_eq_left hr.le, max_eq_right (by linarith),
      min_eq_right (mul_le_mul_of_nonneg_right hr.le hA.le)]
  rw [h.deriv_eq]
  exact deriv_const _ _

theorem M5_5_TwoStateStrictValueDrop :
    let γ : ℝ := 1 / 2
    let ε : ℝ := 1 / 5
    let p0 : ℝ := 1 / 2
    let p1 : ℝ := 1 / 2
    let q0 : ℝ := 3 / 5
    let q1 : ℝ := 1 / 4
    let r0 : ℝ := 27
    let r1 : ℝ := 20
    let L0 : ℝ := p0 * clipTerm ε (q0 / p0) (r0 * (1 - p0)) +
      (1 - p0) * clipTerm ε ((1 - q0) / (1 - p0)) (-r0 * p0)
    let L1 : ℝ := (γ * p0) * (p1 * clipTerm ε (q1 / p1) r1 +
      (1 - p1) * clipTerm ε ((1 - q1) / (1 - p1)) (-r1))
    let η_p : ℝ := p0 * r0 + γ * p0 * r1 * (2 * p1 - 1)
    let η_q : ℝ := q0 * r0 + γ * q0 * r1 * (2 * q1 - 1)
    L0 + L1 = 1 / 5 ∧ η_q - η_p = -(3 : ℝ) / 10 := by
  intro γ ε p0 p1 q0 q1 r0 r1 L0 L1 η_p η_q
  refine ⟨?_, by simp only [η_p, η_q, γ, p0, p1, q0, q1, r0, r1]; norm_num⟩
  have c1 : clipTerm (1 / 5) ((3 / 5 : ℝ) / (1 / 2)) (27 * (1 - 1 / 2)) = 81 / 5 := by
    rw [clipTerm_mid (by norm_num) (by norm_num)]; norm_num
  have c2 : clipTerm (1 / 5) ((1 - 3 / 5 : ℝ) / (1 - 1 / 2)) (-27 * (1 / 2)) = -(54 / 5) := by
    rw [clipTerm_mid (by norm_num) (by norm_num)]; norm_num
  have c3 : clipTerm (1 / 5) ((1 / 4 : ℝ) / (1 / 2)) 20 = 10 := by
    have i : min (1 + 1 / 5 : ℝ) ((1 / 4) / (1 / 2)) = (1 / 4) / (1 / 2) :=
      min_eq_right (by norm_num)
    have m : max (1 - 1 / 5 : ℝ) ((1 / 4) / (1 / 2)) = 1 - 1 / 5 := max_eq_left (by norm_num)
    unfold clipTerm clipVal
    rw [i, m, min_eq_left (by norm_num)]
    norm_num
  have c4 : clipTerm (1 / 5) ((1 - 1 / 4 : ℝ) / (1 - 1 / 2)) (-20) = -30 := by
    have i : min (1 + 1 / 5 : ℝ) ((1 - 1 / 4) / (1 - 1 / 2)) = 1 + 1 / 5 :=
      min_eq_left (by norm_num)
    have m : max (1 - 1 / 5 : ℝ) (1 + 1 / 5) = 1 + 1 / 5 := max_eq_right (by norm_num)
    unfold clipTerm clipVal
    rw [i, m, min_eq_left (by norm_num)]
    norm_num
  show (1 / 2 : ℝ) * clipTerm (1 / 5) ((3 / 5 : ℝ) / (1 / 2)) (27 * (1 - 1 / 2)) +
      (1 - 1 / 2) * clipTerm (1 / 5) ((1 - 3 / 5 : ℝ) / (1 - 1 / 2)) (-27 * (1 / 2)) +
      (1 / 2 * (1 / 2)) * ((1 / 2) * clipTerm (1 / 5) ((1 / 4 : ℝ) / (1 / 2)) 20 +
        (1 - 1 / 2) * clipTerm (1 / 5) ((1 - 1 / 4 : ℝ) / (1 - 1 / 2)) (-20)) = 1 / 5
  rw [c1, c2, c3, c4]; norm_num

theorem M5_6_RollbackSlopeRestoresUpperBound {ε κ A B : ℝ}
    (hκ : 0 < κ) (hA : 0 < A) :
    ∃ r : ℝ, 1 + ε < r ∧ ((1 + ε) - κ * (r - (1 + ε))) * A < B := by
  have hκA : 0 < κ * A := mul_pos hκ hA
  have ht : 0 < (|(1 + ε) * A - B| + 1) / (κ * A) := by positivity
  have he : κ * ((|(1 + ε) * A - B| + 1) / (κ * A)) * A = |(1 + ε) * A - B| + 1 := by
    field_simp
  generalize (|(1 + ε) * A - B| + 1) / (κ * A) = t at ht he
  refine ⟨1 + ε + t, by linarith, ?_⟩
  have e : ((1 + ε) - κ * ((1 + ε + t) - (1 + ε))) * A = (1 + ε) * A - κ * t * A := by ring
  rw [e, he]
  linarith [le_abs_self ((1 + ε) * A - B)]

end PureMathWave9.M5
