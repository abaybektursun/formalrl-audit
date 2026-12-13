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
  have hG : gram1 = 5 / 2 := by
    simp [gram1, Fin.sum_univ_two, β1, φ1]
    norm_num
  have hf : (∑ a, π1 a * proj1 excess1 a) = -1 / 8 := by
    simp [proj1, excess1, hG, Fin.sum_univ_two, π1, β1, φ1]
    norm_num
  refine ⟨hG, hf, ?_, ?_, ?_⟩
  · intro α hα
    have hQ : (∑ a, π1 a * (proj1 r1 a - α * proj1 excess1 a)) = 1 / 2 + α / 8 := by
      simp [proj1, excess1, hG, Fin.sum_univ_two, π1, β1, φ1, r1]
      ring
    have hr : (∑ a, π1 a * r1 a) = 1 / 4 := by
      simp [Fin.sum_univ_two, π1, r1]
    refine ⟨hQ, hr, ?_⟩
    linarith
  · intro a
    fin_cases a <;> simp [proj1, hG, Fin.sum_univ_two, β1, φ1] <;> norm_num
  · intro α hα
    have hQreal :
        (∑ a, π1 a * (proj1 φ1 a - α * proj1 excess1 a)) = (∑ a, π1 a * φ1 a) + α / 8 := by
      simp [proj1, excess1, hG, Fin.sum_univ_two, π1, β1, φ1]
      ring
    exact ⟨hQreal, by linarith⟩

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
  intro px
  obtain ⟨c, hc⟩ := hbias
  have hlin : ∀ u : Fin d → ℝ,
      ∑ i, D i * (∑ r, Φ i r * u r) * px i = ∑ i, D i * (∑ r, Φ i r * u r) * x i := by
    intro u
    calc
      ∑ i, D i * (∑ r, Φ i r * u r) * px i
          = ∑ i, ∑ r, u r * (D i * Φ i r * px i) := by
              refine Finset.sum_congr rfl fun i _ => ?_
              have hcomm : D i * (∑ r, Φ i r * u r) * px i = (∑ r, Φ i r * u r) * (D i * px i) := by ring
              rw [hcomm, Finset.sum_mul]
              refine Finset.sum_congr rfl fun r _ => by ring
      _ = ∑ r, u r * ∑ i, D i * Φ i r * px i := by
              rw [Finset.sum_comm]
              refine Finset.sum_congr rfl fun r _ => by rw [← Finset.mul_sum]
      _ = ∑ r, u r * ∑ i, D i * Φ i r * x i := by
              refine Finset.sum_congr rfl fun r _ => by rw [hproj r]
      _ = ∑ i, ∑ r, u r * (D i * Φ i r * x i) := by
              rw [Finset.sum_comm]
              refine Finset.sum_congr rfl fun i _ => by rw [← Finset.mul_sum]
      _ = ∑ i, D i * (∑ r, Φ i r * u r) * x i := by
              refine Finset.sum_congr rfl fun i _ => ?_
              have hcomm : D i * (∑ r, Φ i r * u r) * x i = (∑ r, Φ i r * u r) * (D i * x i) := by ring
              rw [hcomm, Finset.sum_mul]
              refine Finset.sum_congr rfl fun r _ => by ring
  have hmean0 : ∑ i, D i * px i = 0 := by
    have h1 := hlin c
    have h2 : ∑ i, D i * px i = ∑ i, D i * x i := by
      simpa [hc] using h1
    rw [h2]
    calc
      ∑ i, D i * x i = ∑ i, (π i - D i) := Finset.sum_congr rfl fun i _ => hx i
      _ = (∑ i, π i) - ∑ i, D i := Finset.sum_sub_distrib _ _
      _ = 0 := sub_eq_zero.mpr hsum
  have hquad : ∑ i, D i * px i * px i = ∑ i, D i * px i * x i := hlin w
  have hid : ∑ i, π i * px i = ∑ i, D i * (px i) ^ 2 := by
    calc
      ∑ i, π i * px i
          = (∑ i, (π i - D i) * px i) + ∑ i, D i * px i := by
              rw [← Finset.sum_add_distrib]
              refine Finset.sum_congr rfl fun i _ => by ring
      _ = ∑ i, (π i - D i) * px i := by rw [hmean0, add_zero]
      _ = ∑ i, D i * px i * x i := by
              refine Finset.sum_congr rfl fun i _ => ?_
              rw [← hx i]; ring
      _ = ∑ i, D i * px i * px i := hquad.symm
      _ = ∑ i, D i * (px i) ^ 2 := Finset.sum_congr rfl fun i _ => by ring
  refine ⟨hid, ?_⟩
  rw [hid]
  exact Finset.sum_nonneg fun i _ => mul_nonneg (hD i) (sq_nonneg _)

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
  intro px
  have hnn : 0 ≤ ∑ i, π i * px i :=
    (cql_linear_mdp_aggregate_nonneg Φ D π x w hD hsum hx hproj hbias).2
  have hexp :
      ∑ i, π i * (BQ i - α * px i) = (∑ i, π i * BQ i) - α * ∑ i, π i * px i := by
    calc
      ∑ i, π i * (BQ i - α * px i)
          = ∑ i, (π i * BQ i - α * (π i * px i)) :=
              Finset.sum_congr rfl fun i _ => by ring
      _ = (∑ i, π i * BQ i) - ∑ i, α * (π i * px i) := Finset.sum_sub_distrib _ _
      _ = (∑ i, π i * BQ i) - α * ∑ i, π i * px i := by rw [← Finset.mul_sum]
  rw [hexp]
  nlinarith

end ComparatorChallenges.CQL
