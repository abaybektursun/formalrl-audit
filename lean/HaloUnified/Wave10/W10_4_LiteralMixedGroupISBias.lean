/-
  PureMathWave10 / W10_4 — Literal mixed-group importance-sampling bias.

  Exact (finite, real-valued) certificates for mixed-source importance-weighted
  2-sample score functionals on finite distributions:

  * Part A: exact bias identity of the shared-normalization mixed-group estimator
    (`x* ~ q` with exact likelihood ratio `p/q`, `x₁ ~ p` unweighted), plus an
    explicit rational witness on `Fin 3` where the pure update ascends `J` while
    the mixed-group update strictly descends.
  * Part B: positive-payoff-filtered auxiliary source with mean-only centering:
    exact `1 / q₁` binary tilt, and a graded `Fin 3` witness of non-collinearity
    with `gradJ`.
  * Part C: the decoupled-baseline estimator is exactly `gradJ`.
-/
import Mathlib.Basic.Real.Basic
import Mathlib.Algebra.BigOperators.Fin
import Mathlib.Algebra.BigOperators.Ring.Finset
import Mathlib.Algebra.Order.Field.Basic
import Mathlib.Data.Fin.VecNotation
import Mathlib.Tactic.FieldSimp
import Mathlib.Tactic.Ring
import Mathlib.Tactic.NormNum
import Mathlib.Tactic.Linarith

set_option autoImplicit false
set_option relaxedAutoImplicit false

open Finset BigOperators

namespace PureMathWave10.M4

/-! ## Core definitions -/

/-- Exponential-family (softmax-logit) score vector of outcome `a`. -/
def score {m : ℕ} (p : Fin m → ℝ) (a : Fin m) : Fin m → ℝ :=
  fun k => (if a = k then (1 : ℝ) else 0) - p k

/-- Exact expected payoff differential in coordinate `k`. -/
def gradJ {m : ℕ} (p R : Fin m → ℝ) (k : Fin m) : ℝ :=
  ∑ a : Fin m, p a * R a * score p a k

/-- Mixed-group exact-likelihood-ratio expected update: `x* ~ q` carries the exact
weight `p a / q a`, `x₁ ~ p` is unweighted, both share the 2-sample group. -/
noncomputable def E_mixed {m : ℕ} (A : ℝ → ℝ → ℝ) (p q R : Fin m → ℝ) (k : Fin m) : ℝ :=
  (1 / 2 : ℝ) * ∑ a : Fin m, ∑ b : Fin m,
    q a * p b * ((p a / q a) * A (R a) (R b) * score p a k + A (R b) (R a) * score p b k)

/-- Pure target-distribution expected update (`x*, x₁ ~ p` i.i.d.). -/
noncomputable def E_pure {m : ℕ} (A : ℝ → ℝ → ℝ) (p R : Fin m → ℝ) (k : Fin m) : ℝ :=
  (1 / 2 : ℝ) * ∑ a : Fin m, ∑ b : Fin m,
    p a * p b * (A (R a) (R b) * score p a k + A (R b) (R a) * score p b k)

/-- Exact 2-sample std-normalized weight. -/
noncomputable def A_norm (r₁ r₂ : ℝ) : ℝ :=
  if r₁ = r₂ then 0 else (r₁ - (r₁ + r₂) / 2) / (|r₁ - r₂| / 2)

/-- Pure group-mean-centered weight (no variance normalization). -/
noncomputable def A_mean (r₁ r₂ : ℝ) : ℝ := (r₁ - r₂) / 2

/-- Mixed-group update with the auxiliary draw taken from the positive-payoff
subdistribution of `q`, still using the unnormalized likelihood ratio `p a / q a`. -/
noncomputable def E_mixed_filtered {m : ℕ} (A : ℝ → ℝ → ℝ) (p q R : Fin m → ℝ)
    (k : Fin m) : ℝ :=
  let Q_pos := ∑ a : Fin m, if 0 < R a then q a else 0
  (1 / 2 : ℝ) * ∑ a : Fin m, ∑ b : Fin m,
    (if 0 < R a then q a / Q_pos else 0) * p b *
      ((p a / q a) * A (R a) (R b) * score p a k + A (R b) (R a) * score p b k)

/-- Decoupled-baseline mixed estimator: the auxiliary draw and the target draw are
each centered by an independent target peer. -/
noncomputable def E_decoupled {m : ℕ} (p q R : Fin m → ℝ) (k : Fin m) : ℝ :=
  (1 / 2 : ℝ) * (∑ a : Fin m, ∑ y : Fin m, q a * p y * (p a / q a) * (R a - R y) * score p a k
               + ∑ b : Fin m, ∑ y : Fin m, p b * p y * (R b - R y) * score p b k)

/-! ## Basic lemmas -/

/-- Fundamental score identity, valid for any weights `p` and any vector `c`. -/
theorem score_identity {m : ℕ} (p c : Fin m → ℝ) (k : Fin m) :
    ∑ a : Fin m, p a * c a * score p a k = p k * (c k - ∑ b, p b * c b) := by
  have h : ∀ a : Fin m, p a * c a * score p a k
      = (if a = k then p a * c a else 0) - p k * (p a * c a) := by
    intro a
    unfold score
    split_ifs <;> ring
  simp only [h, Finset.sum_sub_distrib, Finset.sum_ite_eq', Finset.mem_univ, ite_true,
    ← Finset.mul_sum]
  ring

/-- `gradJ` in closed form. -/
theorem gradJ_eq {m : ℕ} (p R : Fin m → ℝ) (k : Fin m) :
    gradJ p R k = p k * (R k - ∑ b, p b * R b) :=
  score_identity p R k

/-- The score has zero mean under a normalized `p`. -/
theorem sum_mul_score_eq_zero {m : ℕ} (p : Fin m → ℝ) (hp : ∑ a, p a = 1) (k : Fin m) :
    ∑ a : Fin m, p a * score p a k = 0 := by
  have h := score_identity p (fun _ => (1 : ℝ)) k
  simp only [mul_one] at h
  rw [h, hp]
  ring

theorem A_norm_self (r : ℝ) : A_norm r r = 0 := by
  simp [A_norm]

theorem A_norm_of_gt {r₁ r₂ : ℝ} (h : r₂ < r₁) : A_norm r₁ r₂ = 1 := by
  have hne : r₁ ≠ r₂ := ne_of_gt h
  have hpos : 0 < r₁ - r₂ := sub_pos.mpr h
  rw [A_norm, ite_eq_right hne, abs_of_pos hpos]
  field_simp
  ring

theorem A_norm_of_lt {r₁ r₂ : ℝ} (h : r₁ < r₂) : A_norm r₁ r₂ = -1 := by
  have hne : r₁ ≠ r₂ := ne_of_lt h
  have hneg : r₁ - r₂ < 0 := sub_neg.mpr h
  have hne' : r₁ - r₂ ≠ 0 := ne_of_lt hneg
  rw [A_norm, ite_eq_right hne, abs_of_neg hneg]
  field_simp
  ring

/-! ## Part A — mixed-group exact bias and sign reversal -/

/-- **Exact bias identity.** Even with the exact likelihood ratio on the auxiliary draw,
the unweighted second sample couples `q` into the shared group normalization. -/
theorem M4_1_MixedGroupExactBiasIdentity {m : ℕ} (A : ℝ → ℝ → ℝ) (p q R : Fin m → ℝ)
    (hq : ∀ a, q a ≠ 0) (k : Fin m) :
    E_mixed A p q R k - E_pure A p R k
      = (1 / 2 : ℝ) * ∑ a : Fin m, ∑ b : Fin m,
          (q b - p b) * p a * A (R a) (R b) * score p a k := by
  have h : ∀ a b : Fin m,
      q a * p b * ((p a / q a) * A (R a) (R b) * score p a k + A (R b) (R a) * score p b k)
        - p a * p b * (A (R a) (R b) * score p a k + A (R b) (R a) * score p b k)
      = (q a - p a) * p b * A (R b) (R a) * score p b k := by
    intro a b
    have hqa := hq a
    field_simp
    ring
  unfold E_mixed E_pure
  rw [← mul_sub, ← Finset.sum_sub_distrib]
  congr 1
  rw [Finset.sum_comm]
  refine Finset.sum_congr rfl fun a _ => ?_
  rw [← Finset.sum_sub_distrib]
  exact Finset.sum_congr rfl fun b _ => h a b

private theorem A_norm_0_1 : A_norm 0 1 = -1 := A_norm_of_lt (by norm_num)
private theorem A_norm_1_0 : A_norm 1 0 = 1 := A_norm_of_gt (by norm_num)
private theorem A_norm_0_10 : A_norm 0 10 = -1 := A_norm_of_lt (by norm_num)
private theorem A_norm_10_0 : A_norm 10 0 = 1 := A_norm_of_gt (by norm_num)
private theorem A_norm_1_10 : A_norm 1 10 = -1 := A_norm_of_lt (by norm_num)
private theorem A_norm_10_1 : A_norm 10 1 = 1 := A_norm_of_gt (by norm_num)

/-- **Sign-reversal witness.** On `Fin 3` the pure update strictly ascends `J`, the
mixed-group exact-likelihood-ratio update strictly descends, and the two differ. -/
theorem M4_2_MixedGroupExactISSignReversalWitness :
    (∑ k : Fin 3, E_pure A_norm (![1/50, 97/100, 1/100] : Fin 3 → ℝ) ![0, 1, 10] k
        * gradJ (![1/50, 97/100, 1/100] : Fin 3 → ℝ) ![0, 1, 10] k > 0)
    ∧ (∑ k : Fin 3,
        E_mixed A_norm (![1/50, 97/100, 1/100] : Fin 3 → ℝ) ![49/50, 1/100, 1/100]
          ![0, 1, 10] k
        * gradJ (![1/50, 97/100, 1/100] : Fin 3 → ℝ) ![0, 1, 10] k < 0)
    ∧ E_mixed A_norm (![1/50, 97/100, 1/100] : Fin 3 → ℝ) ![49/50, 1/100, 1/100] ![0, 1, 10]
        ≠ E_pure A_norm (![1/50, 97/100, 1/100] : Fin 3 → ℝ) ![0, 1, 10] := by
  have hG0 : gradJ (![1/50, 97/100, 1/100] : Fin 3 → ℝ) ![0, 1, 10] 0 = -107/5000 := by
    simp [gradJ, score, Fin.sum_univ_three]
    norm_num
  have hG1 : gradJ (![1/50, 97/100, 1/100] : Fin 3 → ℝ) ![0, 1, 10] 1 = -679/10000 := by
    simp [gradJ, score, Fin.sum_univ_three]
    norm_num
  have hG2 : gradJ (![1/50, 97/100, 1/100] : Fin 3 → ℝ) ![0, 1, 10] 2 = 893/10000 := by
    simp [gradJ, score, Fin.sum_univ_three]
    norm_num
  have hP0 : E_pure A_norm (![1/50, 97/100, 1/100] : Fin 3 → ℝ) ![0, 1, 10] 0
      = -49/2500 := by
    simp [E_pure, score, Fin.sum_univ_three, A_norm_self, A_norm_0_1, A_norm_1_0,
      A_norm_0_10, A_norm_10_0, A_norm_1_10, A_norm_10_1]
    norm_num
  have hP1 : E_pure A_norm (![1/50, 97/100, 1/100] : Fin 3 → ℝ) ![0, 1, 10] 1
      = 97/10000 := by
    simp [E_pure, score, Fin.sum_univ_three, A_norm_self, A_norm_0_1, A_norm_1_0,
      A_norm_0_10, A_norm_10_0, A_norm_1_10, A_norm_10_1]
    norm_num
  have hP2 : E_pure A_norm (![1/50, 97/100, 1/100] : Fin 3 → ℝ) ![0, 1, 10] 2
      = 99/10000 := by
    simp [E_pure, score, Fin.sum_univ_three, A_norm_self, A_norm_0_1, A_norm_1_0,
      A_norm_0_10, A_norm_10_0, A_norm_1_10, A_norm_10_1]
    norm_num
  have hM0 : E_mixed A_norm (![1/50, 97/100, 1/100] : Fin 3 → ℝ) ![49/50, 1/100, 1/100]
      ![0, 1, 10] 0 = -1219/62500 := by
    simp [E_mixed, score, Fin.sum_univ_three, A_norm_self, A_norm_0_1, A_norm_1_0,
      A_norm_0_10, A_norm_10_0, A_norm_1_10, A_norm_10_1]
    norm_num
  have hM1 : E_mixed A_norm (![1/50, 97/100, 1/100] : Fin 3 → ℝ) ![49/50, 1/100, 1/100]
      ![0, 1, 10] 1 = 3589/250000 := by
    simp [E_mixed, score, Fin.sum_univ_three, A_norm_self, A_norm_0_1, A_norm_1_0,
      A_norm_0_10, A_norm_10_0, A_norm_1_10, A_norm_10_1]
    norm_num
  have hM2 : E_mixed A_norm (![1/50, 97/100, 1/100] : Fin 3 → ℝ) ![49/50, 1/100, 1/100]
      ![0, 1, 10] 2 = 1287/250000 := by
    simp [E_mixed, score, Fin.sum_univ_three, A_norm_self, A_norm_0_1, A_norm_1_0,
      A_norm_0_10, A_norm_10_0, A_norm_1_10, A_norm_10_1]
    norm_num
  refine ⟨?_, ?_, ?_⟩
  · rw [Fin.sum_univ_three, hP0, hP1, hP2, hG0, hG1, hG2]
    norm_num
  · rw [Fin.sum_univ_three, hM0, hM1, hM2, hG0, hG1, hG2]
    norm_num
  · intro h
    have h0 := congrFun h 0
    rw [hM0, hP0] at h0
    norm_num at h0

/-! ## Part B — positive-payoff-filtered auxiliary source, mean-only centering -/

/-- **Binary tilt.** With binary payoffs and no variance normalization, the filtered
mixed-group update carries an exact `1 / q₁` stale-probability distortion. -/
theorem M4_3_FilteredMeanOnlyBinaryTilt (p₁ q₁ : ℝ) (_hp0 : 0 < p₁) (_hp1 : p₁ < 1)
    (hq0 : 0 < q₁) (_hq1 : q₁ < 1) :
    E_mixed_filtered A_mean (![1 - p₁, p₁] : Fin 2 → ℝ) ![1 - q₁, q₁] ![0, 1] 1
      = ((1 - p₁) / (4 * q₁) + 1 / 4) * gradJ (![1 - p₁, p₁] : Fin 2 → ℝ) ![0, 1] 1 := by
  have hq : q₁ ≠ 0 := ne_of_gt hq0
  simp [E_mixed_filtered, A_mean, gradJ, score, Fin.sum_univ_two]
  field_simp
  ring

/-- **Graded non-collinearity.** With graded payoffs the filtered mean-only update is
not a scalar multiple of `gradJ`. -/
theorem M4_4_FilteredMeanOnlyGradedNonCollinear :
    ¬ ∃ c : ℝ, ∀ k : Fin 3,
      E_mixed_filtered A_mean (![1/2, 2/5, 1/10] : Fin 3 → ℝ) ![1/2, 1/10, 2/5] ![0, 1, 2] k
        = c * gradJ (![1/2, 2/5, 1/10] : Fin 3 → ℝ) ![0, 1, 2] k := by
  have hG0 : gradJ (![1/2, 2/5, 1/10] : Fin 3 → ℝ) ![0, 1, 2] 0 = -3/10 := by
    simp [gradJ, score, Fin.sum_univ_three]
    norm_num
  have hG1 : gradJ (![1/2, 2/5, 1/10] : Fin 3 → ℝ) ![0, 1, 2] 1 = 4/25 := by
    simp [gradJ, score, Fin.sum_univ_three]
    norm_num
  have hg0 : E_mixed_filtered A_mean (![1/2, 2/5, 1/10] : Fin 3 → ℝ) ![1/2, 1/10, 2/5]
      ![0, 1, 2] 0 = -3/20 := by
    simp [E_mixed_filtered, A_mean, score, Fin.sum_univ_three]
    norm_num
  have hg1 : E_mixed_filtered A_mean (![1/2, 2/5, 1/10] : Fin 3 → ℝ) ![1/2, 1/10, 2/5]
      ![0, 1, 2] 1 = 3/50 := by
    simp [E_mixed_filtered, A_mean, score, Fin.sum_univ_three]
    norm_num
  -- 2D determinant `g 0 * gradJ 1 - g 1 * gradJ 0 = -3/500 ≠ 0`.
  rintro ⟨c, hc⟩
  have h0 := hc 0
  have h1 := hc 1
  rw [hg0, hG0] at h0
  rw [hg1, hG1] at h1
  linarith

/-! ## Part C — exact decoupled-baseline fix -/

/-- **Decoupled baseline is exactly unbiased.** Centering each draw by an independent
target peer recovers `gradJ` exactly, for every auxiliary `q` with full support. -/
theorem M4_5_DecoupledBaselineExactUnbiased {m : ℕ} (p q R : Fin m → ℝ)
    (hp : ∑ a, p a = 1) (hq : ∀ a, q a ≠ 0) (k : Fin m) :
    E_decoupled p q R k = gradJ p R k := by
  have hcore : ∑ b : Fin m, ∑ y : Fin m, p b * p y * (R b - R y) * score p b k
      = gradJ p R k := by
    have hterm : ∀ b y : Fin m, p b * p y * (R b - R y) * score p b k
        = p b * R b * score p b k * p y - p b * score p b k * (p y * R y) := by
      intro b y
      ring
    simp only [hterm, Finset.sum_sub_distrib, ← Finset.mul_sum, ← Finset.sum_mul, hp,
      mul_one, sum_mul_score_eq_zero p hp k, zero_mul, sub_zero]
    rfl
  have haux : ∑ a : Fin m, ∑ y : Fin m, q a * p y * (p a / q a) * (R a - R y) * score p a k
      = ∑ b : Fin m, ∑ y : Fin m, p b * p y * (R b - R y) * score p b k := by
    refine Finset.sum_congr rfl fun a _ => Finset.sum_congr rfl fun y _ => ?_
    have hqa := hq a
    field_simp
  unfold E_decoupled
  rw [haux, hcore]
  ring

end PureMathWave10.M4
