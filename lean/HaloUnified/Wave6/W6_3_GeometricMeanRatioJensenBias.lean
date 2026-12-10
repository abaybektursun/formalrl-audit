import Mathlib.Analysis.Convex.SpecificFunctions.Basic
import Mathlib.Analysis.MeanInequalities
import Mathlib.Analysis.SpecialFunctions.Pow.Real
import Mathlib.Algebra.BigOperators.Group.Finset.Basic
import Mathlib.Tactic.Ring
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.Positivity
import Mathlib.Tactic.NormNum

/-!
# M3 — Tempered Likelihood Ratios: Strict Sub-Normalization & Exponential Ratio Expansion

Pure finite-probability convexity and elementary power inequalities:
1. For any positive probability vectors `p, q` on a finite type `Ω` (`∑ p = 1, ∑ q = 1, p ≠ q`)
   and any integer `L ≥ 2`, the `1/L`-tempered ratio `s(ω) = (p ω / q ω) ^ (1 / (L : ℝ))`
   satisfies strict sub-normalization: `∑ ω, q ω * s ω < 1`.
2. Exact rational witness on `Fin 2` at `L = 2`: `q = (1/5, 4/5)`, `p = (4/5, 1/5)` gives
   `∑ q_i * sqrt(p_i / q_i) = 4/5 < 1`.
3. Bounding the `1/L`-root `r^(1/L) ≤ 1 + ε` (`ε > 0`) permits raw ratio `r = (1 + ε)^L`,
   which grows at least linearly (`≥ 1 + L * ε`) and exceeds every finite threshold `M > 0`
   for sufficiently large `L`.
-/

namespace PureMathWave6.M3

open scoped BigOperators

theorem M3_1_TemperedRatioStrictSubNormalized {Ω : Type*} [Fintype Ω]
    (p q : Ω → ℝ)
    (hp_pos : ∀ ω, 0 < p ω) (hq_pos : ∀ ω, 0 < q ω)
    (hp_sum : ∑ ω : Ω, p ω = 1) (hq_sum : ∑ ω : Ω, q ω = 1)
    (hne : p ≠ q)
    {L : ℕ} (hL : 2 ≤ L) :
    ∑ ω : Ω, q ω * (p ω / q ω) ^ ((1 : ℝ) / (L : ℝ)) < 1 := by
  have hLr : (2 : ℝ) ≤ (L : ℝ) := by exact_mod_cast hL
  have ha0 : 0 < (1 : ℝ) / (L : ℝ) := by positivity
  have ha1 : (1 : ℝ) / (L : ℝ) < 1 := by
    rw [div_lt_one (by linarith)]; linarith
  have hle : ∀ ω, q ω * (p ω / q ω) ^ ((1 : ℝ) / (L : ℝ)) ≤
      q ω + (1 / (L : ℝ)) * (p ω - q ω) ∧
      (p ω ≠ q ω → q ω * (p ω / q ω) ^ ((1 : ℝ) / (L : ℝ)) <
      q ω + (1 / (L : ℝ)) * (p ω - q ω)) := by
    intro ω
    have hq := hq_pos ω
    have hp := hp_pos ω
    have hx : 0 < p ω / q ω := div_pos hp hq
    have e : q ω + (1 / (L : ℝ)) * (p ω - q ω) =
        q ω * (1 + (1 / (L : ℝ)) * (p ω / q ω - 1)) := by
      field_simp
    have hs : (-1 : ℝ) ≤ p ω / q ω - 1 := by linarith
    have hxe : p ω / q ω = 1 + (p ω / q ω - 1) := by ring
    constructor
    · rw [e]
      apply mul_le_mul_of_nonneg_left _ hq.le
      have := rpow_one_add_le_one_add_mul_self hs ha0.le ha1.le
      rwa [← hxe] at this
    · intro hpq
      rw [e]
      apply mul_lt_mul_of_pos_left _ hq
      have hs' : p ω / q ω - 1 ≠ 0 := by
        intro h0
        apply hpq
        have : p ω / q ω = 1 := by linarith
        rw [div_eq_one_iff_eq hq.ne'] at this
        exact this
      have := rpow_one_add_lt_one_add_mul_self hs hs' ha0 ha1
      rwa [← hxe] at this
  obtain ⟨ω0, hω0⟩ : ∃ ω, p ω ≠ q ω := by
    by_contra hcon
    exact hne (funext fun ω => not_not.mp fun h => hcon ⟨ω, h⟩)
  have hlt := Finset.sum_lt_sum (s := Finset.univ) (fun ω _ => (hle ω).1)
    ⟨ω0, Finset.mem_univ _, (hle ω0).2 hω0⟩
  have hsum : ∑ ω : Ω, (q ω + (1 / (L : ℝ)) * (p ω - q ω)) = 1 := by
    rw [Finset.sum_add_distrib, ← Finset.mul_sum, Finset.sum_sub_distrib, hp_sum, hq_sum]
    ring
  linarith

theorem M3_2_ConcreteRationalWitnessL2 :
    (1 / 5 : ℝ) * Real.sqrt ((4 / 5) / (1 / 5)) +
      (4 / 5 : ℝ) * Real.sqrt ((1 / 5) / (4 / 5)) = 4 / 5 := by
  have h1 : Real.sqrt ((4 / 5) / (1 / 5)) = 2 := by
    rw [show ((4 / 5) / (1 / 5) : ℝ) = 2 ^ 2 by norm_num]
    exact Real.sqrt_sq (by norm_num)
  have h2 : Real.sqrt ((1 / 5) / (4 / 5)) = 1 / 2 := by
    rw [show ((1 / 5) / (4 / 5) : ℝ) = (1 / 2) ^ 2 by norm_num]
    exact Real.sqrt_sq (by norm_num)
  rw [h1, h2]
  norm_num

theorem M3_3_ClippedRootExponentialExpansion {ε : ℝ} (hε : 0 < ε) (L : ℕ) :
    1 + (L : ℝ) * ε ≤ (1 + ε) ^ L := by
  exact one_add_mul_le_pow (by linarith) L

theorem M3_4_ClippedRootUnboundedInLength {ε M : ℝ} (hε : 0 < ε) :
    ∃ L : ℕ, M < (1 + ε) ^ L := by
  exact pow_unbounded_of_one_lt M (by linarith)

end PureMathWave6.M3
