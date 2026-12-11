import Mathlib.Analysis.SpecialFunctions.Log.Deriv
import Mathlib.Analysis.Calculus.MeanValue
import Mathlib.Algebra.BigOperators.Group.Finset.Basic
import Mathlib.Tactic.Ring
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.FieldSimp
import Mathlib.Tactic.Positivity
import Mathlib.Tactic.NormNum

/-!
# M3 — Finite Resolvent Performance-Difference Identity, Worst-Case Lower Bound, and Mean-KL Failure

Pure finite Markov kernel algebra and Bernoulli relative-entropy bounds:
1. General finite-state resolvent performance-difference identity (`Fintype S, Fintype A`).
2. Surrogate-gap `ℓ_1` occupancy bound (`M3_2`) and conditional worst-case quadratic trust-region
   lower bound (`M3_3`: given the surrogate-gap and `‖d_q - d_p‖_1 ≤ 2 γ α / (1 - γ)^2` hypotheses,
   `η(q) ≥ L_p(q) - (4 ε γ / (1 - γ)^2) * α^2`).
3. Exact Bernoulli Pinsker lower bound `2 (p - q)^2 ≤ KL_bern(p ‖ q)` for all `p, q ∈ (0, 1)`.
4. Closed-form 2-state rational witness (`M3_5`) where `L_p(q) - η(p) = +1/250 > 0` and mean KL `< 1/16`,
   yet true value strictly drops `η(q) - η(p) = -1/50 < 0`!
5. Ratio `max_s KL / mean_KL` diverges unboundedly as second-state visitation `p_0 → 0+`.
-/

namespace PureMathWave9.M3

open scoped BigOperators

private lemma sum_affine {A : Type*} [Fintype A] (q r X : A → ℝ) (γ c : ℝ) :
    ∑ a : A, q a * (r a + γ * X a - c) =
      ∑ a : A, q a * r a + γ * ∑ a : A, q a * X a - c * ∑ a : A, q a := by
  rw [Finset.mul_sum, Finset.mul_sum, ← Finset.sum_add_distrib, ← Finset.sum_sub_distrib]
  exact Finset.sum_congr rfl fun a _ => by ring

private noncomputable def pinskerAux (p x : ℝ) : ℝ :=
  p * (Real.log p - Real.log x) + (1 - p) * (Real.log (1 - p) - Real.log (1 - x)) -
    2 * (p - x) ^ 2

theorem M3_1_ResolventPerformanceDifference {S A : Type*} [Fintype S] [Fintype A]
    (γ : ℝ) (μ0 Vp Vq dq : S → ℝ) (q : S → A → ℝ) (r : S → A → ℝ) (P : S → A → S → ℝ)
    (hVq : ∀ s, Vq s = ∑ a : A, q s a * (r s a + γ * ∑ s' : S, P s a s' * Vq s'))
    (hdq : ∀ s', dq s' = μ0 s' + γ * ∑ s : S, dq s * ∑ a : A, q s a * P s a s')
    (hq_sum : ∀ s, ∑ a : A, q s a = 1) :
    ∑ s : S, μ0 s * (Vq s - Vp s) =
      ∑ s : S, dq s * ∑ a : A, q s a * (r s a + γ * ∑ s' : S, P s a s' * Vp s' - Vp s) := by
  have hVq' : ∀ s, Vq s = ∑ a : A, q s a * r s a +
      γ * ∑ a : A, q s a * ∑ s' : S, P s a s' * Vq s' := by
    intro s
    calc Vq s = ∑ a : A, q s a * (r s a + γ * ∑ s' : S, P s a s' * Vq s') := hVq s
      _ = _ := by
        rw [Finset.mul_sum, ← Finset.sum_add_distrib]
        exact Finset.sum_congr rfl fun a _ => by ring
  have h1 : ∀ s', μ0 s' = dq s' - γ * ∑ s : S, dq s * ∑ a : A, q s a * P s a s' :=
    fun s' => by linarith [hdq s']
  have key : ∀ V : S → ℝ, ∑ s : S, μ0 s * V s =
      ∑ s : S, dq s * (V s - γ * ∑ a : A, q s a * ∑ s' : S, P s a s' * V s') := by
    intro V
    have hL : ∀ s', μ0 s' * V s' =
        dq s' * V s' - γ * ∑ s : S, dq s * (∑ a : A, q s a * P s a s') * V s' := by
      intro s'
      rw [h1 s', sub_mul, mul_assoc γ, Finset.sum_mul]
    have hR : ∀ s, dq s * (V s - γ * ∑ a : A, q s a * ∑ s' : S, P s a s' * V s') =
        dq s * V s - γ * ∑ s' : S, dq s * (∑ a : A, q s a * P s a s') * V s' := by
      intro s
      have e : ∑ a : A, q s a * ∑ s' : S, P s a s' * V s' =
          ∑ s' : S, (∑ a : A, q s a * P s a s') * V s' := by
        simp only [Finset.mul_sum, Finset.sum_mul]
        rw [Finset.sum_comm]
        exact Finset.sum_congr rfl fun _ _ => Finset.sum_congr rfl fun _ _ => by ring
      rw [e, mul_sub]
      congr 1
      rw [← mul_assoc, mul_comm (dq s) γ, mul_assoc, Finset.mul_sum (a := dq s)]
      congr 1
      exact Finset.sum_congr rfl fun _ _ => by ring
    calc ∑ s' : S, μ0 s' * V s'
        = ∑ s' : S, (dq s' * V s' -
            γ * ∑ s : S, dq s * (∑ a : A, q s a * P s a s') * V s') :=
          Finset.sum_congr rfl fun s' _ => hL s'
      _ = ∑ s' : S, dq s' * V s' -
            γ * ∑ s' : S, ∑ s : S, dq s * (∑ a : A, q s a * P s a s') * V s' := by
          rw [Finset.sum_sub_distrib, Finset.mul_sum]
      _ = ∑ s : S, dq s * V s -
            γ * ∑ s : S, ∑ s' : S, dq s * (∑ a : A, q s a * P s a s') * V s' := by
          rw [Finset.sum_comm]
      _ = ∑ s : S, (dq s * V s -
            γ * ∑ s' : S, dq s * (∑ a : A, q s a * P s a s') * V s') := by
          rw [Finset.sum_sub_distrib, Finset.mul_sum]
      _ = _ := Finset.sum_congr rfl fun s _ => (hR s).symm
  calc ∑ s : S, μ0 s * (Vq s - Vp s)
      = ∑ s : S, μ0 s * Vq s - ∑ s : S, μ0 s * Vp s := by
        rw [← Finset.sum_sub_distrib]
        exact Finset.sum_congr rfl fun _ _ => by ring
    _ = ∑ s : S, dq s * (Vq s - γ * ∑ a : A, q s a * ∑ s' : S, P s a s' * Vq s') -
        ∑ s : S, dq s * (Vp s - γ * ∑ a : A, q s a * ∑ s' : S, P s a s' * Vp s') := by
        rw [key Vq, key Vp]
    _ = _ := by
        rw [← Finset.sum_sub_distrib]
        refine Finset.sum_congr rfl fun s _ => ?_
        rw [sum_affine, hq_sum s, ← mul_sub]
        congr 1
        linarith [hVq' s]

theorem M3_2_SurrogateGapFromOccupancyL1 {S : Type*} [Fintype S]
    (dp dq g : S → ℝ) {B : ℝ} (hg : ∀ s, |g s| ≤ B) :
    |(∑ s : S, dq s * g s) - (∑ s : S, dp s * g s)| ≤ B * ∑ s : S, |dq s - dp s| := by
  rw [← Finset.sum_sub_distrib, Finset.mul_sum]
  calc |∑ s : S, (dq s * g s - dp s * g s)|
      ≤ ∑ s : S, |dq s * g s - dp s * g s| := Finset.abs_sum_le_sum_abs _ _
    _ ≤ ∑ s : S, B * |dq s - dp s| := Finset.sum_le_sum fun s _ => by
        rw [← sub_mul, abs_mul, mul_comm]
        exact mul_le_mul_of_nonneg_right (hg s) (abs_nonneg _)

theorem M3_3_TrustRegionMonotonicLowerBound {η_p η_q L_pq ε γ α occ_l1 : ℝ}
    (hε : 0 ≤ ε) (hγ0 : 0 ≤ γ) (hγ1 : γ < 1) (hα : 0 ≤ α)
    (hgap : |(η_q - η_p) - (L_pq - η_p)| ≤ (2 * α * ε) * occ_l1)
    (hocc : occ_l1 ≤ 2 * γ * α / (1 - γ) ^ 2) :
    L_pq - (4 * ε * γ / (1 - γ) ^ 2) * α ^ 2 ≤ η_q := by
  have h := (abs_le.mp hgap).1
  have h2 : (2 * α * ε) * occ_l1 ≤ (2 * α * ε) * (2 * γ * α / (1 - γ) ^ 2) :=
    mul_le_mul_of_nonneg_left hocc (by positivity)
  have h3 : (2 * α * ε) * (2 * γ * α / (1 - γ) ^ 2) = (4 * ε * γ / (1 - γ) ^ 2) * α ^ 2 := by
    ring
  linarith

noncomputable def bernKL (p q : ℝ) : ℝ :=
  p * Real.log (p / q) + (1 - p) * Real.log ((1 - p) / (1 - q))

theorem M3_4_BernoulliPinskerLowerBound {p q : ℝ}
    (hp0 : 0 < p) (hp1 : p < 1) (hq0 : 0 < q) (hq1 : q < 1) :
    2 * (p - q) ^ 2 ≤ bernKL p q := by
  have hd : ∀ x : ℝ, 0 < x → x < 1 → HasDerivAt (pinskerAux p)
      (-(p / x) + (1 - p) / (1 - x) + 4 * (p - x)) x := by
    intro x hx0 hx1
    have h1 : HasDerivAt (fun x : ℝ => Real.log x) x⁻¹ x := Real.hasDerivAt_log hx0.ne'
    have h2 : HasDerivAt (fun x : ℝ => Real.log (1 - x)) (-1 / (1 - x)) x :=
      ((hasDerivAt_id x).const_sub 1).log (by simp; linarith)
    have h3 : HasDerivAt (fun x : ℝ => (p - x) ^ 2) (2 * (p - x) ^ (2 - 1) * (-1)) x :=
      ((hasDerivAt_id x).const_sub p).pow 2
    have h := (((h1.const_sub (Real.log p)).const_mul p).add
      ((h2.const_sub (Real.log (1 - p))).const_mul (1 - p))).sub (h3.const_mul 2)
    have hx1' : (1 - x) ≠ 0 := by linarith
    have hx0' : x ≠ 0 := hx0.ne'
    have hfun : pinskerAux p = ((fun y => p * (Real.log p - Real.log y)) +
        fun y => (1 - p) * (Real.log (1 - p) - Real.log (1 - y))) - fun y => 2 * (p - y) ^ 2 := by
      funext y; simp [pinskerAux]
    have hval : -(p / x) + (1 - p) / (1 - x) + 4 * (p - x) =
        p * -x⁻¹ + (1 - p) * -(-1 / (1 - x)) - 2 * (2 * (p - x) ^ (2 - 1) * -1) := by
      field_simp
      ring
    rw [hfun, hval]
    exact h
  have hsign : ∀ x : ℝ, 0 < x → x < 1 →
      -(p / x) + (1 - p) / (1 - x) + 4 * (p - x) = (x - p) * ((1 - 2 * x) ^ 2 / (x * (1 - x))) := by
    intro x hx0 hx1
    have hx1' : (1 - x) ≠ 0 := by linarith
    field_simp
    ring
  have hzero : pinskerAux p p = 0 := by unfold pinskerAux; ring
  have hval : bernKL p q = pinskerAux p q + 2 * (p - q) ^ 2 := by
    unfold bernKL pinskerAux
    rw [Real.log_div hp0.ne' hq0.ne', Real.log_div (by linarith) (by linarith)]
    ring
  have hfac : ∀ x : ℝ, 0 < x → x < 1 → 0 ≤ (1 - 2 * x) ^ 2 / (x * (1 - x)) := by
    intro x hx0 hx1
    exact div_nonneg (sq_nonneg _) (mul_nonneg hx0.le (by linarith))
  have hnn : 0 ≤ pinskerAux p q := by
    rcases le_total p q with hpq | hqp
    · have hmono : MonotoneOn (pinskerAux p) (Set.Icc p q) := by
        refine monotoneOn_of_deriv_nonneg (convex_Icc p q) ?_ ?_ ?_
        · intro x hx
          exact (hd x (by linarith [hx.1]) (by linarith [hx.2])).continuousAt.continuousWithinAt
        · intro x hx
          rw [interior_Icc] at hx
          exact (hd x (by linarith [hx.1]) (by linarith [hx.2])).differentiableAt.differentiableWithinAt
        · intro x hx
          rw [interior_Icc] at hx
          have hx0 : 0 < x := by linarith [hx.1]
          have hx1 : x < 1 := by linarith [hx.2]
          rw [(hd x hx0 hx1).deriv, hsign x hx0 hx1]
          exact mul_nonneg (by linarith [hx.1]) (hfac x hx0 hx1)
      have := hmono (Set.left_mem_Icc.mpr hpq) (Set.right_mem_Icc.mpr hpq) hpq
      rwa [hzero] at this
    · have hanti : AntitoneOn (pinskerAux p) (Set.Icc q p) := by
        refine antitoneOn_of_deriv_nonpos (convex_Icc q p) ?_ ?_ ?_
        · intro x hx
          exact (hd x (by linarith [hx.1]) (by linarith [hx.2])).continuousAt.continuousWithinAt
        · intro x hx
          rw [interior_Icc] at hx
          exact (hd x (by linarith [hx.1]) (by linarith [hx.2])).differentiableAt.differentiableWithinAt
        · intro x hx
          rw [interior_Icc] at hx
          have hx0 : 0 < x := by linarith [hx.1]
          have hx1 : x < 1 := by linarith [hx.2]
          rw [(hd x hx0 hx1).deriv, hsign x hx0 hx1]
          exact mul_nonpos_of_nonpos_of_nonneg (by linarith [hx.2]) (hfac x hx0 hx1)
      have := hanti (Set.left_mem_Icc.mpr hqp) (Set.right_mem_Icc.mpr hqp) hqp
      rwa [hzero] at this
  rw [hval]; linarith

theorem M3_5_MeanKLBreaksMonotonicity :
    let γ : ℝ := 1 / 2
    let p0 : ℝ := 1 / 100
    let p1 : ℝ := 9 / 10
    let q0 : ℝ := 1 / 25
    let q1 : ℝ := 1 / 10
    let η_p : ℝ := γ * p0 * (2 * p1 - 1)
    let η_q : ℝ := γ * q0 * (2 * q1 - 1)
    let L_diff : ℝ := (q0 - p0) * γ * (2 * p1 - 1) + (γ * p0) * (q1 - p1) * 2
    let meanKL : ℝ := (bernKL p0 q0 + γ * p0 * bernKL p1 q1) / (1 + γ * p0)
    L_diff = 1 / 250 ∧ η_q - η_p = -(1 : ℝ) / 50 ∧ meanKL < 1 / 16 := by
  intro γ p0 p1 q0 q1 η_p η_q L_diff meanKL
  refine ⟨by simp only [L_diff, γ, p0, p1, q0, q1]; norm_num,
    by simp only [η_p, η_q, γ, p0, p1, q0, q1]; norm_num, ?_⟩
  show (bernKL (1 / 100) (1 / 25) + 1 / 2 * (1 / 100) * bernKL (9 / 10) (1 / 10)) /
      (1 + 1 / 2 * (1 / 100)) < 1 / 16
  rw [div_lt_iff₀ (by norm_num)]
  unfold bernKL
  have h1 : Real.log ((1 / 100 : ℝ) / (1 / 25)) ≤ 0 :=
    Real.log_nonpos (by norm_num) (by norm_num)
  have h2 : Real.log ((1 - 1 / 100 : ℝ) / (1 - 1 / 25)) ≤ (1 - 1 / 100 : ℝ) / (1 - 1 / 25) - 1 :=
    Real.log_le_sub_one_of_pos (by norm_num)
  have h3 : Real.log ((9 / 10 : ℝ) / (1 / 10)) ≤ 4 := by
    have e : ((9 / 10 : ℝ) / (1 / 10)) = 3 ^ 2 := by norm_num
    rw [e, Real.log_pow]
    have := Real.log_le_sub_one_of_pos (show (0 : ℝ) < 3 by norm_num)
    push_cast
    linarith
  have h4 : Real.log ((1 - 9 / 10 : ℝ) / (1 - 1 / 10)) ≤ 0 :=
    Real.log_nonpos (by norm_num) (by norm_num)
  norm_num at h2 ⊢
  nlinarith

theorem M3_6_MaxToMeanKLRatioUnbounded {K1 M : ℝ} (hK1 : 0 < K1) :
    ∃ w : ℝ, 0 < w ∧ M < K1 / (w * K1 / (1 + w)) := by
  have hM : (0 : ℝ) < |M| + 1 := by positivity
  refine ⟨1 / (|M| + 1), by positivity, ?_⟩
  have e : K1 / (1 / (|M| + 1) * K1 / (1 + 1 / (|M| + 1))) = |M| + 2 := by
    have := hK1.ne'
    have := hM.ne'
    field_simp
    ring
  rw [e]; linarith [le_abs_self M]

end PureMathWave9.M3
