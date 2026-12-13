import Mathlib

namespace ComparatorChallenges.OverlongMasking

/-- Expected 3-class update under partial masking rate `ρ ∈ [0, 1]`:
    correct (`a1`), wrong finished (`a0`), truncated (`(1 - ρ) * a0`), with `dw = -dp - dt`.
    `ρ = 1` is TRL/DAPO KEEP masking; `ρ = 0` is unmasked RLVR. -/
def partialMaskUpdate (ρ a1 a0 dp dt : ℝ) : ℝ :=
  a1 * dp + a0 * (-dp - dt) + ((1 - ρ) * a0) * dt

/-- 1. Exact algebraic KEEP/partial-masking identity: for any zero-sum group advantage
    `p * a1 + (1 - p) * a0 = 0`, the expected update factors as `Q * p * (dp / p + ρ * dt)`. -/
theorem overlong_masking_exact_potential_algebra
    {p a1 a0 ρ dp dt : ℝ} (hp0 : p ≠ 0) (hp1 : 1 - p ≠ 0)
    (hzero : p * a1 + (1 - p) * a0 = 0) :
    let Q := a1 / (1 - p)
    partialMaskUpdate ρ a1 a0 dp dt = Q * p * (dp / p + ρ * dt) := by
  sorry

/-- 2. Exact KEEP-masking potential identity along any differentiable policy curve `θ ↦ (J θ, P_t θ)`:
    `E[U_KEEP] = Q * J(θ) * d/dθ (log J(θ) + P_trunc(θ))`. -/
theorem overlong_keep_curve_potential
    {J P_trunc : ℝ → ℝ} {θ a1 a0 : ℝ}
    (hJ : HasDerivAt J (deriv J θ) θ) (hP : HasDerivAt P_trunc (deriv P_trunc θ) θ)
    (hJ0 : J θ ≠ 0) (hJ1 : 1 - J θ ≠ 0)
    (hzero : J θ * a1 + (1 - J θ) * a0 = 0) :
    let Q := a1 / (1 - J θ)
    partialMaskUpdate 1 a1 a0 (deriv J θ) (deriv P_trunc θ) =
      Q * J θ * deriv (fun s => Real.log (J s) + P_trunc s) θ := by
  sorry

/-- 3. Witness D1 (`c_S = 1/2, c_L = 1, τ = 3/5`): KEEP potential strictly ascends on `[0, 1]`
    with `d/dθ (log J + P_trunc) = (10 - 3θ) / (5(5 - θ)) > 0` while true accuracy `dJ/dθ = -1/10 < 0`. -/
theorem overlong_d1_ascent_reversal {θ : ℝ} (hθ0 : 0 ≤ θ) (hθ1 : θ ≤ 1) :
    let J := fun s : ℝ => (1 / 2 : ℝ) - s / 10
    let Pt := fun s : ℝ => (3 / 5 : ℝ) * s
    deriv J θ = -1 / 10 ∧
    deriv (fun s => Real.log (J s) + Pt s) θ = (10 - 3 * θ) / (5 * (5 - θ)) ∧
    0 < deriv (fun s => Real.log (J s) + Pt s) θ := by
  sorry

/-- 4. Positive companion (DROP identity, unified potential ordering & unmasked restoration):
    (i) `ρ = 0` recovers exact `Q * dp`;
    (ii) DROP zero-sum `w * cW + p * cC = 0` gives `F * (1 - t) * d(p / (1 - t))`;
    (iii) `log J ≤ log J + t ≤ log(J / (1 - t))` for all `J ∈ (0, 1)` and `t ∈ [0, 1)`. -/
theorem overlong_unified_ordering_and_restoration
    {p t a1 a0 cC cW dp dt : ℝ}
    (hp0 : 0 < p) (hp1 : p < 1) (ht0 : 0 ≤ t) (ht1 : t < 1)
    (hzero : p * a1 + (1 - p) * a0 = 0)
    (hdrop : (1 - p - t) * cW + p * cC = 0) :
    let Q := a1 / (1 - p)
    let F := cC - cW
    partialMaskUpdate 0 a1 a0 dp dt = Q * dp ∧
    cC * dp + cW * (-dp - dt) = F * (1 - t) * (((1 - t) * dp + p * dt) / (1 - t) ^ 2) ∧
    Real.log p ≤ Real.log p + t ∧
    Real.log p + t ≤ Real.log (p / (1 - t)) := by
  sorry

end ComparatorChallenges.OverlongMasking
