import Mathlib.Analysis.SpecialFunctions.Log.Basic
import Mathlib.Analysis.SpecialFunctions.Trigonometric.DerivHyp
import Mathlib.Algebra.BigOperators.Group.Finset.Basic
import Mathlib.Tactic.Ring
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.FieldSimp
import Mathlib.Tactic.Positivity

/-!
# M6 — Entropy-Regularized Log-Sum-Exp Contraction & Hyperbolic Tangent Jacobian Singularity

Pure finite-dimensional analysis and hyperbolic calculus:
1. `LSE_α(x) = α * log(∑_a exp(x_a / α))` is 1-Lipschitz in `ℓ_∞` for every `α > 0`.
2. Discounted soft backup operator `T_soft(Q)(s,a) = r(s,a) + γ ∑_{s'} P(s'|s,a) LSE_α(Q(s',·))`
   is a strict `γ`-contraction in `ℓ_∞`!
3. `HasDerivAt Real.tanh (1 - Real.tanh u ^ 2) u` and `1 - Real.tanh u ^ 2 = (Real.cosh u)⁻¹ ^ 2 > 0`.
4. Exact numerically-stable identity: `-log(1 - tanh(u)^2) = 2 * (|u| + log(1 + exp(-2*|u|)) - log 2)` ∀ `u ∈ ℝ`!
5. Boundary singularity: `∀ M > 0, ∃ u : ℝ, M < -log(1 - tanh(u)^2)`.
-/

namespace PureMathWave9.M6

open scoped BigOperators

noncomputable def lse {A : Type*} [Fintype A] (α : ℝ) (x : A → ℝ) : ℝ :=
  α * Real.log (∑ a : A, Real.exp (x a / α))

private lemma lse_le {A : Type*} [Fintype A] [Nonempty A] {α D : ℝ} (hα : 0 < α)
    (x y : A → ℝ) (h : ∀ a, x a ≤ y a + D) : lse α x ≤ lse α y + D := by
  unfold lse
  have hpos : ∀ z : A → ℝ, 0 < ∑ a : A, Real.exp (z a / α) :=
    fun z => Finset.sum_pos (fun a _ => Real.exp_pos _) Finset.univ_nonempty
  have h1 : ∑ a : A, Real.exp (x a / α) ≤ Real.exp (D / α) * ∑ a : A, Real.exp (y a / α) := by
    rw [Finset.mul_sum]
    refine Finset.sum_le_sum fun a _ => ?_
    rw [← Real.exp_add]
    apply Real.exp_le_exp.mpr
    rw [← add_div]
    exact div_le_div_of_nonneg_right (by linarith [h a]) hα.le
  have h2 := Real.log_le_log (hpos x) h1
  rw [Real.log_mul (Real.exp_pos _).ne' (hpos y).ne', Real.log_exp] at h2
  have h3 := mul_le_mul_of_nonneg_left h2 hα.le
  have h4 : α * (D / α + Real.log (∑ a : A, Real.exp (y a / α))) =
      D + α * Real.log (∑ a : A, Real.exp (y a / α)) := by
    field_simp
  linarith

theorem M6_1_LSEInfNormNonExpansive {A : Type*} [Fintype A] [Nonempty A]
    {α D : ℝ} (hα : 0 < α) (hD : 0 ≤ D) (x y : A → ℝ)
    (hxy : ∀ a, |x a - y a| ≤ D) :
    |lse α x - lse α y| ≤ D := by
  rw [abs_le]
  constructor
  · have := lse_le hα y x (fun a => by linarith [(abs_le.mp (hxy a)).1])
    linarith
  · have := lse_le hα x y (fun a => by linarith [(abs_le.mp (hxy a)).2])
    linarith

theorem M6_2_SoftBackupGammaContraction {S A : Type*} [Fintype S] [Fintype A] [Nonempty A]
    {α γ D : ℝ} (hα : 0 < α) (hγ : 0 ≤ γ) (hD : 0 ≤ D)
    (r : S → A → ℝ) (P : S → A → S → ℝ)
    (hP_nn : ∀ s a s', 0 ≤ P s a s') (hP_sum : ∀ s a, ∑ s' : S, P s a s' = 1)
    (Q1 Q2 : S → A → ℝ) (hQ : ∀ s a, |Q1 s a - Q2 s a| ≤ D) (s : S) (a : A) :
    |(r s a + γ * ∑ s' : S, P s a s' * lse α (Q1 s')) -
      (r s a + γ * ∑ s' : S, P s a s' * lse α (Q2 s'))| ≤ γ * D := by
  have hl : ∀ s', |lse α (Q1 s') - lse α (Q2 s')| ≤ D :=
    fun s' => M6_1_LSEInfNormNonExpansive hα hD _ _ (hQ s')
  have e : (r s a + γ * ∑ s' : S, P s a s' * lse α (Q1 s')) -
      (r s a + γ * ∑ s' : S, P s a s' * lse α (Q2 s')) =
      γ * ∑ s' : S, P s a s' * (lse α (Q1 s') - lse α (Q2 s')) := by
    simp only [mul_sub, Finset.sum_sub_distrib]; ring
  rw [e, abs_mul, abs_of_nonneg hγ]
  apply mul_le_mul_of_nonneg_left _ hγ
  calc |∑ s' : S, P s a s' * (lse α (Q1 s') - lse α (Q2 s'))|
      ≤ ∑ s' : S, |P s a s' * (lse α (Q1 s') - lse α (Q2 s'))| :=
        Finset.abs_sum_le_sum_abs _ _
    _ ≤ ∑ s' : S, P s a s' * D := Finset.sum_le_sum fun s' _ => by
        rw [abs_mul, abs_of_nonneg (hP_nn s a s')]
        exact mul_le_mul_of_nonneg_left (hl s') (hP_nn s a s')
    _ = D := by rw [← Finset.sum_mul, hP_sum, one_mul]

theorem M6_3_TanhDerivAndPosJacobian (u : ℝ) :
    HasDerivAt Real.tanh (1 - Real.tanh u ^ 2) u ∧
      1 - Real.tanh u ^ 2 = (Real.cosh u)⁻¹ ^ 2 ∧
      0 < 1 - Real.tanh u ^ 2 := by
  have hc : 0 < Real.cosh u := Real.cosh_pos u
  have hsq := Real.cosh_sq u
  have hid : 1 - Real.tanh u ^ 2 = (Real.cosh u)⁻¹ ^ 2 := by
    rw [Real.tanh_eq_sinh_div_cosh]
    field_simp
    linarith
  refine ⟨?_, hid, by rw [hid]; positivity⟩
  have h := (Real.hasDerivAt_sinh u).div (Real.hasDerivAt_cosh u) hc.ne'
  have hfun : Real.tanh = fun y => Real.sinh y / Real.cosh y :=
    funext Real.tanh_eq_sinh_div_cosh
  have e : (Real.cosh u * Real.cosh u - Real.sinh u * Real.sinh u) / Real.cosh u ^ 2 =
      (Real.cosh u)⁻¹ ^ 2 := by
    field_simp
    linarith
  rw [hid, ← e]
  rw [hfun]
  exact h

theorem M6_4_TanhLogDetSoftplusIdentity (u : ℝ) :
    -Real.log (1 - Real.tanh u ^ 2) =
      2 * (|u| + Real.log (1 + Real.exp (-2 * |u|)) - Real.log 2) := by
  have h1 : 1 - Real.tanh u ^ 2 = (Real.cosh u)⁻¹ ^ 2 := (M6_3_TanhDerivAndPosJacobian u).2.1
  have h3 : Real.exp (-|u|) = Real.exp |u| * Real.exp (-2 * |u|) := by
    rw [← Real.exp_add]; congr 1; ring
  have h2 : Real.cosh u = Real.exp |u| * (1 + Real.exp (-2 * |u|)) / 2 := by
    rw [← Real.cosh_abs u, Real.cosh_eq, h3]; ring
  have hpos : (0 : ℝ) < 1 + Real.exp (-2 * |u|) := by positivity
  rw [h1, inv_pow, Real.log_inv, neg_neg, Real.log_pow, h2,
    Real.log_div (mul_pos (Real.exp_pos _) hpos).ne' (by norm_num),
    Real.log_mul (Real.exp_pos _).ne' hpos.ne', Real.log_exp]
  push_cast
  ring

theorem M6_5_TanhBoundarySingularity (M : ℝ) :
    ∃ u : ℝ, M < -Real.log (1 - Real.tanh u ^ 2) := by
  refine ⟨|M| + 2, ?_⟩
  rw [M6_4_TanhLogDetSoftplusIdentity, abs_of_pos (by positivity : (0 : ℝ) < |M| + 2)]
  have h1 : 0 ≤ Real.log (1 + Real.exp (-2 * (|M| + 2))) :=
    Real.log_nonneg (by linarith [Real.exp_pos (-2 * (|M| + 2))])
  have h2 : Real.log 2 ≤ 2 - 1 := Real.log_le_sub_one_of_pos (by norm_num)
  linarith [le_abs_self M, abs_nonneg M]

end PureMathWave9.M6
