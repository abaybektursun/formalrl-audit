import Mathlib

namespace ComparatorChallenges.KTO

noncomputable def sigmoid (x : ℝ) : ℝ := (1 + Real.exp (-x))⁻¹

/-- Log-odds gap Δ(q, ρ) = log(q/(1-q)) - log(ρ/(1-ρ)) for binary outputs {y_a, y_b}. -/
noncomputable def delta (q ρ : ℝ) : ℝ :=
  Real.log (q / (1 - q)) - Real.log (ρ / (1 - ρ))

/-- Exact two-output KTO Eq. (7) helper F(q) = σ(β(1-q)Δ) + σ(βqΔ). -/
noncomputable def ktoF (β ρ q : ℝ) : ℝ :=
  sigmoid (β * (1 - q) * delta q ρ) + sigmoid (β * q * delta q ρ)

/-- Exact two-output KTO Eq. (7) loss under λ_D = λ_U = λ and z_0 = KL(π_θ ‖ π_ref). -/
noncomputable def ktoLoss (β ρ p lam q : ℝ) : ℝ :=
  lam * (2 * p - (2 * p - 1) * ktoF β ρ q)

/-- Boundary limit `lim_{q → 1⁻} L_KTO(q) = λ(3 - 2p)/2`. -/
noncomputable def ktoLossAtOne (p lam : ℝ) : ℝ := lam * (3 - 2 * p) / 2

/-- Boundary limit `lim_{q → 0⁺} L_KTO(q) = λ(2p + 1)/2`. -/
noncomputable def ktoLossAtZero (p lam : ℝ) : ℝ := lam * (2 * p + 1) / 2

/-- 1a. Witness to ICML 2024 Theorem 4.3 determinism: at `β = 2, ρ = 1/5, p = 2/3, λ = 1`, the DPO
    majority-reversal hypothesis `p · ρ^β < (1 - p) · (1 - ρ)^β` (i.e. `π*_DPO(y_a) < 1/2`,
    here `(2/3) * (1/5)^2 < (1/3) * (4/5)^2`) holds, yet `L_KTO(1/2) = 4/5 < 5/6 = L_KTO(1⁻)`. -/
theorem kto_thm43_counterexample :
    (2 / 3 : ℝ) * (1 / 5) ^ 2 < (1 / 3) * (4 / 5) ^ 2 ∧
    ktoLoss 2 (1 / 5) (2 / 3) 1 (1 / 2) = 4 / 5 ∧
    ktoLossAtOne (2 / 3) 1 = 5 / 6 ∧
    ktoLoss 2 (1 / 5) (2 / 3) 1 (1 / 2) < ktoLossAtOne (2 / 3) 1 := by
  sorry

/-- 1b. Formal `q → 1⁻` boundary limit: `lim_{q → 1⁻} ktoLoss β ρ p lam q = ktoLossAtOne p lam`. -/
theorem kto_tendsto_at_one
    {β ρ p lam : ℝ} (hβ : 0 < β) (hρ0 : 0 < ρ) (hρ1 : ρ < 1) :
    Filter.Tendsto (ktoLoss β ρ p lam) (nhdsWithin 1 (Set.Iio 1)) (nhds (ktoLossAtOne p lam)) := by
  sorry

/-- 2a. Positive companion (mirror step): for all `q ∈ (0, 1/2)`, `L(1 - q) < L(q)`. -/
theorem kto_strictly_prefers_mirror
    {β ρ p lam q : ℝ} (hβ : 0 < β) (hρ0 : 0 < ρ) (hρ1 : ρ < 1)
    (hp : 1 / 2 < p) (hlam : 0 < lam) (hq0 : 0 < q) (hq1 : q < 1 / 2) :
    ktoLoss β ρ p lam (1 - q) < ktoLoss β ρ p lam q := by
  sorry

/-- 2b. Positive companion (midpoint slope): `F'(1/2) > 0`, so `q = 1/2` is never optimal. -/
theorem kto_midpoint_not_optimal
    {β ρ p lam : ℝ} (hβ : 0 < β) (hρ0 : 0 < ρ) (hρ1 : ρ < 1)
    (hp : 1 / 2 < p) (hlam : 0 < lam) :
    ∃ q ∈ Set.Ioo (1 / 2 : ℝ) 1, ktoLoss β ρ p lam q < ktoLoss β ρ p lam (1 / 2) := by
  sorry

/-- 2c. Positive companion (`q → 0⁺` boundary closure): `lim_{q → 0⁺} ktoLoss β ρ p lam q = ktoLossAtZero p lam`
    and `ktoLossAtOne p lam < ktoLossAtZero p lam` for `p > 1/2, λ > 0`, closing global `q* > 1/2`. -/
theorem kto_boundary_zero_dominated
    {β ρ p lam : ℝ} (hβ : 0 < β) (hρ0 : 0 < ρ) (hρ1 : ρ < 1)
    (hp : 1 / 2 < p) (hlam : 0 < lam) :
    Filter.Tendsto (ktoLoss β ρ p lam) (nhdsWithin 0 (Set.Ioi 0)) (nhds (ktoLossAtZero p lam)) ∧
    ktoLossAtOne p lam < ktoLossAtZero p lam := by
  sorry

end ComparatorChallenges.KTO
