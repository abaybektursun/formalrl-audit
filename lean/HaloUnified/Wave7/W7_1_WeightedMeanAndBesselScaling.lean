import Mathlib.Data.Real.Basic
import Mathlib.Algebra.BigOperators.Group.Finset.Basic
import Mathlib.Algebra.BigOperators.Ring.Finset
import Mathlib.Tactic.Ring
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.FieldSimp
import Mathlib.Tactic.NormNum

/-!
# M1 — Inverse-Length Drift, Inclusive Sample-Mean Bessel Factor, and Variable Group Size Scaling

Pure finite-sum algebra on discrete probability vectors and sample groups.
-/

namespace PureMathWave7.M1

open scoped BigOperators

theorem M1_1_InverseLengthWrongDrift {p1 L_long : ℝ} (hp1 : 0 < p1) (hL : 1 < L_long) :
    0 < (-1 : ℝ) * (-p1) / 1 + (1 : ℝ) * (-p1) / L_long := by
  have h : p1 / L_long < p1 := div_lt_self hp1 hL
  have e : (-1 : ℝ) * (-p1) / 1 + (1 : ℝ) * (-p1) / L_long = p1 - p1 / L_long := by ring
  rw [e]; linarith

theorem M1_2_InclusiveMeanBesselFactor {G : ℕ} (hG : 2 ≤ G) (r : Fin G → ℝ) (i : Fin G) :
    r i - (∑ j : Fin G, r j) / (G : ℝ) =
      (((G : ℝ) - 1) / (G : ℝ)) *
        (r i - (∑ j ∈ Finset.univ.erase i, r j) / ((G : ℝ) - 1)) := by
  have hG' : (2 : ℝ) ≤ (G : ℝ) := by exact_mod_cast hG
  have hG0 : (G : ℝ) ≠ 0 := by linarith
  have hG1 : (G : ℝ) - 1 ≠ 0 := by linarith
  rw [Finset.sum_erase_eq_sub (Finset.mem_univ i)]
  field_simp
  ring

theorem M1_3_VariableGroupSizeWeightDistortion {G1 G2 : ℕ} (h1 : 2 ≤ G1) (h12 : G1 < G2) :
    (((G1 : ℝ) - 1) / (G1 : ℝ)) / (((G2 : ℝ) - 1) / (G2 : ℝ)) < 1 := by
  have h1' : (2 : ℝ) ≤ (G1 : ℝ) := by exact_mod_cast h1
  have h12' : (G1 : ℝ) < (G2 : ℝ) := by exact_mod_cast h12
  have hG1 : (0 : ℝ) < (G1 : ℝ) := by linarith
  have hG2 : (0 : ℝ) < (G2 : ℝ) := by linarith
  have hpos : (0 : ℝ) < ((G2 : ℝ) - 1) / (G2 : ℝ) := div_pos (by linarith) hG2
  rw [div_lt_one hpos, div_lt_div_iff₀ hG1 hG2]
  nlinarith

theorem M1_3b_ConcreteVariableGroupSignReversal :
    let v1 : ℝ := 3
    let v2 : ℝ := -2
    let w1 : ℝ := (2 - 1 : ℝ) / 2
    let w2 : ℝ := (8 - 1 : ℝ) / 8
    0 < v1 + v2 ∧ w1 * v1 + w2 * v2 < 0 := by
  norm_num

theorem M1_4_ConstantDivisorUnbiased {Ω : Type*} [Fintype Ω]
    (v r : Ω → ℝ) (b C : ℝ) (hv : ∑ k : Ω, v k = 0) (hC : C ≠ 0) :
    ∑ k : Ω, v k * (r k - b) / C = (1 / C) * ∑ k : Ω, v k * r k := by
  have e : ∀ k : Ω, v k * (r k - b) / C = (1 / C) * (v k * r k) - (b / C) * v k := by
    intro k; ring
  simp only [e, Finset.sum_sub_distrib, ← Finset.mul_sum, hv]
  ring

theorem M1_5_AdaptiveStoppingWeightStrictAnti {p1 p2 : ℝ} (h : p1 < p2) :
    p2 * ((1 : ℝ) / 2) + (1 - p2) * ((3 : ℝ) / 4) <
      p1 * ((1 : ℝ) / 2) + (1 - p1) * ((3 : ℝ) / 4) := by
  linarith

end PureMathWave7.M1
