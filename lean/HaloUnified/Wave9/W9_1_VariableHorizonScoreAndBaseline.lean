import Mathlib.Tactic.LinearCombination
import Mathlib.Analysis.SpecialFunctions.Log.Deriv
import Mathlib.Algebra.BigOperators.Group.Finset.Basic
import Mathlib.Tactic.Ring
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.FieldSimp
import Mathlib.Tactic.NormNum

/-!
# M1 — Score-Function Derivative Identity, Endogenous Length Bias, and Variance-Optimal Centering

Pure finite-sum calculus and probability identities on a finite path space `Ω`.
-/

namespace PureMathWave9.M1

open scoped BigOperators

private lemma score_eq {Ω : Type*} (P : ℝ → Ω → ℝ) (θ : ℝ) (ω : Ω)
    (hpos : 0 < P θ ω) (hdiff : DifferentiableAt ℝ (fun t => P t ω) θ) :
    P θ ω * deriv (fun t => Real.log (P t ω)) θ = deriv (fun t => P t ω) θ := by
  rw [(hdiff.hasDerivAt.log hpos.ne').deriv]
  field_simp

theorem M1_1_FinitePathScoreUnbiased {Ω : Type*} [Fintype Ω]
    (P : ℝ → Ω → ℝ) (R : Ω → ℝ) (θ : ℝ)
    (hpos : ∀ ω, 0 < P θ ω)
    (hdiff : ∀ ω, DifferentiableAt ℝ (fun t => P t ω) θ) :
    HasDerivAt (fun t => ∑ ω : Ω, P t ω * R ω)
      (∑ ω : Ω, P θ ω * (deriv (fun t => Real.log (P t ω)) θ) * R ω) θ := by
  have h : ∀ ω, HasDerivAt (fun t => P t ω * R ω)
      (P θ ω * deriv (fun t => Real.log (P t ω)) θ * R ω) θ := by
    intro ω
    rw [score_eq P θ ω (hpos ω) (hdiff ω)]
    exact (hdiff ω).hasDerivAt.mul_const (R ω)
  exact HasDerivAt.fun_sum fun ω _ => h ω

theorem M1_2_IndependentCenterInvariance {Ω : Type*} [Fintype Ω]
    (P : ℝ → Ω → ℝ) (R : Ω → ℝ) (b θ : ℝ)
    (hpos : ∀ ω, 0 < P θ ω)
    (hdiff : ∀ ω, DifferentiableAt ℝ (fun t => P t ω) θ)
    (hsum : ∀ᶠ t in nhds θ, ∑ ω : Ω, P t ω = 1) :
    ∑ ω : Ω, P θ ω * (deriv (fun t => Real.log (P t ω)) θ) * (R ω - b) =
      ∑ ω : Ω, P θ ω * (deriv (fun t => Real.log (P t ω)) θ) * R ω := by
  have h1 := M1_1_FinitePathScoreUnbiased P (fun _ => 1) θ hpos hdiff
  have h2 : HasDerivAt (fun t => ∑ ω : Ω, P t ω * (fun _ => (1 : ℝ)) ω) 0 θ :=
    (hasDerivAt_const θ (1 : ℝ)).congr_of_eventuallyEq (hsum.mono fun t ht => by simp [ht])
  have h0 := h1.unique h2
  have e : ∑ ω : Ω, P θ ω * (deriv (fun t => Real.log (P t ω)) θ) * (R ω - b) =
      ∑ ω : Ω, P θ ω * (deriv (fun t => Real.log (P t ω)) θ) * R ω -
        b * ∑ ω : Ω, P θ ω * (deriv (fun t => Real.log (P t ω)) θ) * (fun _ => (1 : ℝ)) ω := by
    rw [Finset.mul_sum, ← Finset.sum_sub_distrib]
    exact Finset.sum_congr rfl fun ω _ => by ring
  rw [e, h0]; ring

theorem M1_3_EndogenousLengthCenterBias {Ω : Type*} [Fintype Ω]
    (P : ℝ → Ω → ℝ) (R L : Ω → ℝ) (β θ : ℝ)
    (hpos : ∀ ω, 0 < P θ ω)
    (hdiff : ∀ ω, DifferentiableAt ℝ (fun t => P t ω) θ) :
    ∑ ω : Ω, P θ ω * (deriv (fun t => Real.log (P t ω)) θ) * (R ω - β * L ω) =
      deriv (fun t => ∑ ω : Ω, P t ω * R ω) θ -
        β * deriv (fun t => ∑ ω : Ω, P t ω * L ω) θ := by
  rw [(M1_1_FinitePathScoreUnbiased P R θ hpos hdiff).deriv,
    (M1_1_FinitePathScoreUnbiased P L θ hpos hdiff).deriv,
    Finset.mul_sum, ← Finset.sum_sub_distrib]
  exact Finset.sum_congr rfl fun ω _ => by ring

theorem M1_4_ScoreNormOptimalCenterDecomposition {Ω : Type*} [Fintype Ω]
    (p s R : Ω → ℝ) (b : ℝ) (hS : ∑ ω : Ω, p ω * s ω ^ 2 ≠ 0) :
    let b_star : ℝ := (∑ ω : Ω, p ω * s ω ^ 2 * R ω) / (∑ ω : Ω, p ω * s ω ^ 2)
    ∑ ω : Ω, p ω * s ω ^ 2 * (R ω - b) ^ 2 =
      ∑ ω : Ω, p ω * s ω ^ 2 * (R ω - b_star) ^ 2 +
        (b - b_star) ^ 2 * ∑ ω : Ω, p ω * s ω ^ 2 := by
  intro b_star
  have e : ∀ c : ℝ, ∑ ω : Ω, p ω * s ω ^ 2 * (R ω - c) ^ 2 =
      ∑ ω : Ω, p ω * s ω ^ 2 * R ω ^ 2 - 2 * c * ∑ ω : Ω, p ω * s ω ^ 2 * R ω +
        c ^ 2 * ∑ ω : Ω, p ω * s ω ^ 2 := by
    intro c
    rw [Finset.mul_sum, Finset.mul_sum, ← Finset.sum_sub_distrib, ← Finset.sum_add_distrib]
    exact Finset.sum_congr rfl fun ω _ => by ring
  have hb : b_star * ∑ ω : Ω, p ω * s ω ^ 2 = ∑ ω : Ω, p ω * s ω ^ 2 * R ω :=
    div_mul_cancel₀ _ hS
  rw [e b, e b_star]
  linear_combination (2 * b - 2 * b_star) * hb

theorem M1_5_BernoulliOptimalVsMeanCenterWitness :
    let p : ℝ := 1 / 4
    let s1 : ℝ := 1 / p
    let s0 : ℝ := -1 / (1 - p)
    let b_star : ℝ := (p * s1 ^ 2 * 1 + (1 - p) * s0 ^ 2 * 0) / (p * s1 ^ 2 + (1 - p) * s0 ^ 2)
    let var_mean : ℝ := p * s1 ^ 2 * (1 - p) ^ 2 + (1 - p) * s0 ^ 2 * (0 - p) ^ 2 - 1
    let var_opt : ℝ := p * s1 ^ 2 * (1 - b_star) ^ 2 + (1 - p) * s0 ^ 2 * (0 - b_star) ^ 2 - 1
    b_star = 3 / 4 ∧ var_mean = 4 / 3 ∧ var_opt = 0 := by
  norm_num

end PureMathWave9.M1
