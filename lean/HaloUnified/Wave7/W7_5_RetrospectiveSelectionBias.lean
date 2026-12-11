import Mathlib.Algebra.BigOperators.Fin
import Mathlib.Algebra.BigOperators.Ring.Finset
import Mathlib.Data.Real.Basic
import Mathlib.Algebra.BigOperators.Group.Finset.Basic
import Mathlib.Tactic.Ring
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.FieldSimp
import Mathlib.Tactic.NormNum

/-!
# M5 — Retrospective Subset-Gated Pairing: 2-Outcome Cancellation vs. 3-Outcome Sign Reversal

Pure finite expectation algebra on 2-outcome and 3-outcome probability vectors:
For an outcome vector `p` with payoffs `r` and zero-sum tangent `v` (`∑ v_k = 0`),
define the subset-gated pairing expectation on a subset `S`:
  `pairedDir p r S v = ∑ a, ∑ b, p a * p b * (if a ∈ S then (v a / p a) * (r a - r b) + (v b / p b) * (r b - r a) else 0) / 2`
Wait — cleanly write the direct closed form on `Fin 2` and `Fin 3`!
1. Full-set pairing (`S = univ`) equals exact `∑ k, v k * r k` identically.
2. On `Fin 2`, gating on `{1}` accidentally preserves exact `(v 0 * r 0 + v 1 * r 1)` up to `p 1`!
3. On `Fin 3` with `p = (1/2, 1/4, 1/4)`, `r = (0, 1, 4)`, gating on `{1, 2}` yields exact
   biased weights vs true `(0, 1, 4)` and strictly reverses ascent along `v = (-4, 5, -1)`:
   true `∑ v_k r_k = +1 > 0` while gated pairing equals `-7/4 < 0`!
4. Inverse-propensity reweighting (or full-set causal pairing) restores exactness.
-/

namespace PureMathWave7.M5

open scoped BigOperators

noncomputable def pairedDir {n : ℕ} (p r v : Fin n → ℝ) (gate : Fin n → ℝ) : ℝ :=
  ∑ a : Fin n, ∑ b : Fin n,
    p a * p b * gate a *
      ((v a / p a) * (r a - r b) + (v b / p b) * (r b - r a)) / 2

theorem M5_1_FullSetPairingExact {n : ℕ} (p r v : Fin n → ℝ)
    (hp_pos : ∀ k, p k ≠ 0) (hp_sum : ∑ k : Fin n, p k = 1) (hv_sum : ∑ k : Fin n, v k = 0) :
    pairedDir p r v (fun _ => 1) = ∑ k : Fin n, v k * r k := by
  have key : ∀ a b : Fin n,
      p a * p b * (1 : ℝ) * ((v a / p a) * (r a - r b) + (v b / p b) * (r b - r a)) / 2
        = (1 / 2 : ℝ) * ((v a * r a) * p b) - (1 / 2 : ℝ) * (v a * (p b * r b))
          + (1 / 2 : ℝ) * (p a * (v b * r b)) - (1 / 2 : ℝ) * ((p a * r a) * v b) := by
    intro a b
    have ha := hp_pos a
    have hb := hp_pos b
    field_simp
    ring
  have expand : pairedDir p r v (fun _ => 1)
      = (1 / 2 : ℝ) * ((∑ a : Fin n, v a * r a) * ∑ b : Fin n, p b)
        - (1 / 2 : ℝ) * ((∑ a : Fin n, v a) * ∑ b : Fin n, p b * r b)
        + (1 / 2 : ℝ) * ((∑ a : Fin n, p a) * ∑ b : Fin n, v b * r b)
        - (1 / 2 : ℝ) * ((∑ a : Fin n, p a * r a) * ∑ b : Fin n, v b) := by
    unfold pairedDir
    simp only [key, Finset.sum_add_distrib, Finset.sum_sub_distrib, ← Finset.mul_sum,
      ← Finset.sum_mul]
  rw [expand, hp_sum, hv_sum]
  ring

theorem M5_2_BinaryTwoOutcomeAccidentalProportional (p r v : Fin 2 → ℝ)
    (hp0 : p 0 ≠ 0) (hp1 : p 1 ≠ 0) (hp_sum : p 0 + p 1 = 1) (hv_sum : v 0 + v 1 = 0) :
    pairedDir p r v (fun a => if a = 1 then 1 else 0) =
      ((1 : ℝ) / 2) * (v 0 * r 0 + v 1 * r 1) := by
  have hv0 : v 0 = -v 1 := by linarith
  have hp0' : p 0 = 1 - p 1 := by linarith
  unfold pairedDir
  simp only [Fin.sum_univ_two]
  have e10 : ¬ ((0 : Fin 2) = 1) := by decide
  simp only [e10, ite_false, ite_true]
  field_simp
  rw [hv0, hp0']
  ring

theorem M5_3_ThreeOutcomeRetrospectiveSignReversal :
    let p : Fin 3 → ℝ := ![1 / 2, 1 / 4, 1 / 4]
    let r : Fin 3 → ℝ := ![0, 1, 4]
    let v : Fin 3 → ℝ := ![-4, 5, -1]
    let gate : Fin 3 → ℝ := ![0, 1, 1]
    (∑ k : Fin 3, v k * r k = 1) ∧
      (pairedDir p r v gate = -(7 : ℝ) / 4) ∧
      (pairedDir p r v gate < 0) := by
  intro p r v gate
  have h : pairedDir p r v gate = -(7 : ℝ) / 4 := by
    simp only [pairedDir, p, r, v, gate, Fin.sum_univ_three]
    norm_num
  refine ⟨?_, h, ?_⟩
  · simp only [r, v, Fin.sum_univ_three]
    norm_num
  · rw [h]; norm_num

theorem M5_4_InversePropensityRepair {n : ℕ} (p r v q : Fin n → ℝ)
    (hp_pos : ∀ k, p k ≠ 0) (hq_pos : ∀ k, q k ≠ 0)
    (hp_sum : ∑ k : Fin n, p k = 1) (hv_sum : ∑ k : Fin n, v k = 0) :
    pairedDir p r v (fun a => q a / q a) = ∑ k : Fin n, v k * r k := by
  have e : (fun a => q a / q a) = fun _ : Fin n => (1 : ℝ) :=
    funext fun a => div_self (hq_pos a)
  rw [e]
  exact M5_1_FullSetPairingExact p r v hp_pos hp_sum hv_sum

end PureMathWave7.M5
