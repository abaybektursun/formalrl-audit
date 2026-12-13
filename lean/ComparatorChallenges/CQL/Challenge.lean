import Mathlib

namespace ComparatorChallenges.CQL

/-! ### Witness W1: 1-state, 2-action bias-free linear FA (`φ = (1, 2)`) refuting CQL Thm D.1 -/

def β1 : Fin 2 → ℚ := ![1 / 2, 1 / 2]
def π1 : Fin 2 → ℚ := ![3 / 4, 1 / 4]
def r1 : Fin 2 → ℚ := ![0, 1]
def φ1 : Fin 2 → ℚ := ![1, 2]

/-- Weighted Gram scalar `G = Φ^T D Φ = ∑_a β(a) φ(a)^2`. -/
def gram1 : ℚ := ∑ a, β1 a * φ1 a ^ 2

/-- Weighted projection `(P_Φ v)(a) = φ(a) * (∑_b β(b) φ(b) v(b)) / G`. -/
def proj1 (v : Fin 2 → ℚ) (a : Fin 2) : ℚ :=
  φ1 a * (∑ b, β1 b * φ1 b * v b) / gram1

/-- Importance excess `x(a) = (π(a) - β(a)) / β(a)`. -/
def excess1 (a : Fin 2) : ℚ := (π1 a - β1 a) / β1 a

/-- 1. Exact rational witness W1: `f(π) = -1/8 < 0`, CQL-linear overestimates `r1 = (0, 1)` `∀ α ≥ 0`,
    and even for realizable reward `r = φ1` (`P_Φ φ1 = φ1`, zero projection error), strictly
    overestimates `E_π[Qhat1] = E_π[φ1] + α/8 > E_π[φ1]` for every `α > 0`. -/
theorem cql_thmD1_bias_free_counterexample :
    gram1 = 5 / 2 ∧
    (∑ a, π1 a * proj1 excess1 a) = -1 / 8 ∧
    (∀ α : ℚ, 0 ≤ α →
      let Qhat1 := fun a => proj1 r1 a - α * proj1 excess1 a
      (∑ a, π1 a * Qhat1 a) = 1 / 2 + α / 8 ∧
      (∑ a, π1 a * r1 a) = 1 / 4 ∧
      (∑ a, π1 a * Qhat1 a) > (∑ a, π1 a * r1 a)) ∧
    ((∀ a, proj1 φ1 a = φ1 a) ∧
      ∀ α : ℚ, 0 < α →
        let Qhat1 := fun a => proj1 φ1 a - α * proj1 excess1 a
        (∑ a, π1 a * Qhat1 a) = (∑ a, π1 a * φ1 a) + α / 8 ∧
        (∑ a, π1 a * Qhat1 a) > (∑ a, π1 a * φ1 a)) := by
  sorry

/-! ### Positive companion: General linear-MDP aggregate bound when `1 ∈ span(Φ)` -/

/-- Normal equation for `D`-weighted least-squares projection `P_Φ x = Φ w`. -/
def IsWeightedProjection {n d : ℕ} (Φ : Fin n → Fin d → ℝ) (D x : Fin n → ℝ)
    (w : Fin d → ℝ) : Prop :=
  ∀ r : Fin d, ∑ i : Fin n, D i * Φ i r * (∑ j : Fin d, Φ i j * w j) =
    ∑ i : Fin n, D i * Φ i r * x i

/-- 2a. Positive companion (PSD aggregate identity): if `1 ∈ span(Φ)`, the aggregate CQL penalty
    `∑_i π_i (P_Φ x)_i` equals `∑_i D_i ((P_Φ x)_i)^2 ≥ 0`. -/
theorem cql_linear_mdp_aggregate_nonneg {n d : ℕ}
    (Φ : Fin n → Fin d → ℝ) (D π x : Fin n → ℝ) (w : Fin d → ℝ)
    (hD : ∀ i, 0 ≤ D i)
    (hsum : ∑ i, π i = ∑ i, D i)
    (hx : ∀ i, D i * x i = π i - D i)
    (hproj : IsWeightedProjection Φ D x w)
    (hbias : ∃ c : Fin d → ℝ, ∀ i, ∑ r, Φ i r * c r = 1) :
    let px := fun i => ∑ j, Φ i j * w j
    (∑ i, π i * px i) = ∑ i, D i * (px i) ^ 2 ∧ 0 ≤ ∑ i, π i * px i := by
  sorry

/-- 2b. Positive companion (1-step `d^β`-aggregate Bellman-target lower bound): under `P_Φ(B Q) = B Q`
    and `1 ∈ span(Φ)`, a single CQL-linear update lower-bounds the Bellman target in aggregate
    expectation for every `α ≥ 0` (1-step `d^β`-aggregate only, not per-state and not multi-step
    infinite-horizon). -/
theorem cql_linear_mdp_aggregate_conservative {n d : ℕ}
    (Φ : Fin n → Fin d → ℝ) (D π x BQ : Fin n → ℝ) (w : Fin d → ℝ) (α : ℝ)
    (hα : 0 ≤ α) (hD : ∀ i, 0 ≤ D i)
    (hsum : ∑ i, π i = ∑ i, D i)
    (hx : ∀ i, D i * x i = π i - D i)
    (hproj : IsWeightedProjection Φ D x w)
    (hbias : ∃ c : Fin d → ℝ, ∀ i, ∑ r, Φ i r * c r = 1) :
    let px := fun i => ∑ j, Φ i j * w j
    ∑ i, π i * (BQ i - α * px i) ≤ ∑ i, π i * BQ i := by
  sorry

end ComparatorChallenges.CQL
