import Mathlib.Algebra.BigOperators.Ring.Finset
import Mathlib.Algebra.BigOperators.Field
import Mathlib.Algebra.Order.BigOperators.Group.Finset
import Mathlib.Data.Real.Basic
import Mathlib.Algebra.BigOperators.Group.Finset.Basic
import Mathlib.Tactic.Ring
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.FieldSimp
import Mathlib.Tactic.Positivity
import Mathlib.Tactic.NormNum

/-!
# M7 — Truncated Importance-Weighted Backup: Exact Contraction Modulus, Mass-Loss Link & Shifted Fixed Point

Pure finite Markov operator analysis for truncated importance ratios `ρ_bar(a|s) = min (c_bar) (π(a|s) / μ(a|s))`:
1. Exact mass-loss identity: `1 - ∑_a μ(a) min(c_bar, π(a)/μ(a)) = ∑_a μ(a) max(π(a)/μ(a) - c_bar, 0)`!
2. Exact 1-step `ℓ_∞` contraction modulus: `|R V1 s - R V2 s| ≤ (1 - (1 - γ) * Z_min) * D`
   with strict contraction `1 - (1 - γ) * Z_min < 1` whenever `γ < 1, Z_min > 0`!
3. Fixed-point characterization: `R V = V` iff `V` is the exact value of the shifted distribution
   `π_bar(a|s) = min(c_bar * μ(a|s), π(a|s)) / Z(s)`.
4. Exact rational witness (`μ = (1/2, 1/2), π = (3/4, 1/4), c_bar = 1, R = (1, 0)`):
   `Z = 3/4`, `π_bar = (2/3, 1/3) ≠ π`, shifted value bias `V_bar - V_true = -1/12 ≠ 0`!
5. Unclipped exact recovery: if `π ≤ c_bar * μ` everywhere, then `Z = 1`, `π_bar = π`, and modulus = `γ`.
-/

namespace PureMathWave9.M7

open scoped BigOperators

private lemma sum_affine {A : Type*} [Fintype A] (q r X : A → ℝ) (γ c : ℝ) :
    ∑ a : A, q a * (r a + γ * X a - c) =
      ∑ a : A, q a * r a + γ * ∑ a : A, q a * X a - c * ∑ a : A, q a := by
  rw [Finset.mul_sum, Finset.mul_sum, ← Finset.sum_add_distrib, ← Finset.sum_sub_distrib]
  exact Finset.sum_congr rfl fun a _ => by ring

private lemma trunc_split {m : ℝ} (hm : 0 < m) (x c : ℝ) :
    m * min c (x / m) + m * max (x / m - c) 0 = x := by
  have hne : m ≠ 0 := hm.ne'
  have key : min c (x / m) + max (x / m - c) 0 = x / m := by
    rcases le_total c (x / m) with h | h
    · rw [min_eq_left h, max_eq_left (by linarith)]; ring
    · rw [min_eq_right h, max_eq_right (by linarith)]; ring
  rw [← mul_add, key]
  field_simp

theorem M7_1_TruncatedWeightMassLossIdentity {A : Type*} [Fintype A]
    (π μ : A → ℝ) (c_bar : ℝ)
    (hμ_pos : ∀ a, 0 < μ a) (hπ_sum : ∑ a : A, π a = 1) :
    1 - ∑ a : A, μ a * min c_bar (π a / μ a) =
      ∑ a : A, μ a * max (π a / μ a - c_bar) 0 := by
  have h := Finset.sum_congr rfl (fun a (_ : a ∈ Finset.univ) => trunc_split (hμ_pos a) (π a) c_bar)
  rw [Finset.sum_add_distrib, hπ_sum] at h
  linarith

theorem M7_2_OneStepTruncatedBackupContraction {S A : Type*} [Fintype S] [Fintype A]
    {γ Z_min D : ℝ} (hγ0 : 0 ≤ γ) (hγ1 : γ < 1) (hZ0 : 0 < Z_min) (hD : 0 ≤ D)
    (r : S → A → ℝ) (P : S → A → S → ℝ) (w : S → A → ℝ)
    (hP_nn : ∀ s a s', 0 ≤ P s a s') (hP_sum : ∀ s a, ∑ s' : S, P s a s' = 1)
    (hw_nn : ∀ s a, 0 ≤ w s a) (hw_le1 : ∀ s, ∑ a : A, w s a ≤ 1)
    (hw_geZ : ∀ s, Z_min ≤ ∑ a : A, w s a)
    (V1 V2 : S → ℝ) (hV : ∀ s, |V1 s - V2 s| ≤ D) (s : S) :
    let R : (S → ℝ) → S → ℝ := fun V st =>
      V st + ∑ a : A, w st a * (r st a + γ * (∑ s' : S, P st a s' * V s') - V st)
    |R V1 s - R V2 s| ≤ (1 - (1 - γ) * Z_min) * D ∧ 1 - (1 - γ) * Z_min < 1 := by
  intro R
  refine ⟨?_, by nlinarith [mul_pos (sub_pos.mpr hγ1) hZ0]⟩
  have hE : ∀ a, |∑ s' : S, P s a s' * (V1 s' - V2 s')| ≤ D := by
    intro a
    calc |∑ s' : S, P s a s' * (V1 s' - V2 s')|
        ≤ ∑ s' : S, |P s a s' * (V1 s' - V2 s')| := Finset.abs_sum_le_sum_abs _ _
      _ ≤ ∑ s' : S, P s a s' * D := Finset.sum_le_sum fun s' _ => by
          rw [abs_mul, abs_of_nonneg (hP_nn s a s')]
          exact mul_le_mul_of_nonneg_left (hV s') (hP_nn s a s')
      _ = D := by rw [← Finset.sum_mul, hP_sum, one_mul]
  have hwE : |∑ a : A, w s a * ∑ s' : S, P s a s' * (V1 s' - V2 s')| ≤ (∑ a : A, w s a) * D := by
    calc |∑ a : A, w s a * ∑ s' : S, P s a s' * (V1 s' - V2 s')|
        ≤ ∑ a : A, |w s a * ∑ s' : S, P s a s' * (V1 s' - V2 s')| :=
          Finset.abs_sum_le_sum_abs _ _
      _ ≤ ∑ a : A, w s a * D := Finset.sum_le_sum fun a _ => by
          rw [abs_mul, abs_of_nonneg (hw_nn s a)]
          exact mul_le_mul_of_nonneg_left (hE a) (hw_nn s a)
      _ = (∑ a : A, w s a) * D := by rw [← Finset.sum_mul]
  have hEs : ∑ a : A, w s a * ∑ s' : S, P s a s' * (V1 s' - V2 s') =
      ∑ a : A, w s a * (∑ s' : S, P s a s' * V1 s') -
        ∑ a : A, w s a * (∑ s' : S, P s a s' * V2 s') := by
    simp only [mul_sub, Finset.sum_sub_distrib]
  have hid : R V1 s - R V2 s = (1 - ∑ a : A, w s a) * (V1 s - V2 s) +
      γ * ∑ a : A, w s a * ∑ s' : S, P s a s' * (V1 s' - V2 s') := by
    show (V1 s + ∑ a : A, w s a * (r s a + γ * (∑ s' : S, P s a s' * V1 s') - V1 s)) -
      (V2 s + ∑ a : A, w s a * (r s a + γ * (∑ s' : S, P s a s' * V2 s') - V2 s)) = _
    rw [sum_affine, sum_affine, hEs]; ring
  have h1W : 0 ≤ 1 - ∑ a : A, w s a := sub_nonneg.mpr (hw_le1 s)
  have a1 : |(1 - ∑ a : A, w s a) * (V1 s - V2 s)| ≤ (1 - ∑ a : A, w s a) * D := by
    rw [abs_mul, abs_of_nonneg h1W]
    exact mul_le_mul_of_nonneg_left (hV s) h1W
  have a2 : |γ * ∑ a : A, w s a * ∑ s' : S, P s a s' * (V1 s' - V2 s')| ≤
      γ * ((∑ a : A, w s a) * D) := by
    rw [abs_mul, abs_of_nonneg hγ0]
    exact mul_le_mul_of_nonneg_left hwE hγ0
  rw [hid]
  calc _ ≤ |(1 - ∑ a : A, w s a) * (V1 s - V2 s)| +
        |γ * ∑ a : A, w s a * ∑ s' : S, P s a s' * (V1 s' - V2 s')| := abs_add_le _ _
    _ ≤ (1 - ∑ a : A, w s a) * D + γ * ((∑ a : A, w s a) * D) := add_le_add a1 a2
    _ ≤ (1 - (1 - γ) * Z_min) * D := by
        nlinarith [mul_nonneg (mul_nonneg (sub_nonneg.2 hγ1.le) hD) (sub_nonneg.2 (hw_geZ s))]

theorem M7_3_FixedPointEqualsShiftedDistribution {S A : Type*} [Fintype S] [Fintype A]
    (γ : ℝ) (r : S → A → ℝ) (P : S → A → S → ℝ) (w : S → A → ℝ) (V : S → ℝ)
    (hZ_pos : ∀ s, 0 < ∑ a : A, w s a) :
    (∀ s, V s + ∑ a : A, w s a * (r s a + γ * (∑ s' : S, P s a s' * V s') - V s) = V s) ↔
      (∀ s, V s = ∑ a : A, (w s a / ∑ b : A, w s b) * (r s a + γ * ∑ s' : S, P s a s' * V s')) := by
  have hs : ∀ s, ∑ a : A, w s a * (r s a + γ * (∑ s' : S, P s a s' * V s') - V s) =
      ∑ a : A, w s a * (r s a + γ * ∑ s' : S, P s a s' * V s') - V s * ∑ a : A, w s a := by
    intro s
    rw [Finset.mul_sum, ← Finset.sum_sub_distrib]
    exact Finset.sum_congr rfl fun a _ => by ring
  have hd : ∀ s, ∑ a : A, (w s a / ∑ b : A, w s b) * (r s a + γ * ∑ s' : S, P s a s' * V s') =
      (∑ a : A, w s a * (r s a + γ * ∑ s' : S, P s a s' * V s')) / ∑ b : A, w s b := by
    intro s
    rw [Finset.sum_div]
    exact Finset.sum_congr rfl fun a _ => by ring
  constructor
  · intro h s
    rw [hd s, eq_div_iff (hZ_pos s).ne']
    have := h s
    rw [hs s] at this
    linarith
  · intro h s
    rw [hs s]
    have := h s
    rw [hd s, eq_div_iff (hZ_pos s).ne'] at this
    linarith

theorem M7_4_ShiftedFixedPointBiasWitness :
    let μ0 : ℝ := 1 / 2
    let μ1 : ℝ := 1 / 2
    let π0 : ℝ := 3 / 4
    let π1 : ℝ := 1 / 4
    let c_bar : ℝ := 1
    let w0 : ℝ := μ0 * min c_bar (π0 / μ0)
    let w1 : ℝ := μ1 * min c_bar (π1 / μ1)
    let Z : ℝ := w0 + w1
    let V_true : ℝ := π0 * 1 + π1 * 0
    let V_shift : ℝ := (w0 / Z) * 1 + (w1 / Z) * 0
    Z = 3 / 4 ∧ V_shift - V_true = -(1 : ℝ) / 12 := by
  intro μ0 μ1 π0 π1 c_bar w0 w1 Z V_true V_shift
  have h0 : w0 = 1 / 2 := by
    show (1 / 2 : ℝ) * min 1 ((3 / 4) / (1 / 2)) = 1 / 2
    rw [min_eq_left (by norm_num)]; norm_num
  have h1 : w1 = 1 / 4 := by
    show (1 / 2 : ℝ) * min 1 ((1 / 4) / (1 / 2)) = 1 / 4
    rw [min_eq_right (by norm_num)]; norm_num
  have hZ : Z = 3 / 4 := by
    show w0 + w1 = 3 / 4
    rw [h0, h1]; norm_num
  refine ⟨hZ, ?_⟩
  show (w0 / Z) * 1 + (w1 / Z) * 0 - ((3 / 4 : ℝ) * 1 + (1 / 4) * 0) = -(1 : ℝ) / 12
  rw [hZ, h0, h1]; norm_num

theorem M7_5_UnclippedExactRecovery {A : Type*} [Fintype A]
    (π μ : A → ℝ) (c_bar : ℝ)
    (hμ_pos : ∀ a, 0 < μ a) (hπ_sum : ∑ a : A, π a = 1)
    (hbound : ∀ a, π a ≤ c_bar * μ a) :
    (∑ a : A, μ a * min c_bar (π a / μ a) = 1) ∧
      (∀ a, μ a * min c_bar (π a / μ a) = π a) := by
  have h : ∀ a, μ a * min c_bar (π a / μ a) = π a := by
    intro a
    have hle : π a / μ a ≤ c_bar := (div_le_iff₀ (hμ_pos a)).mpr (hbound a)
    have hne : μ a ≠ 0 := (hμ_pos a).ne'
    rw [min_eq_right hle]
    field_simp
  exact ⟨by rw [Finset.sum_congr rfl fun a _ => h a, hπ_sum], h⟩

end PureMathWave9.M7
