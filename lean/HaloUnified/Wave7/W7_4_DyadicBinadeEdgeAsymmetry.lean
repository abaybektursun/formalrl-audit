import Mathlib.Data.Real.Basic
import Mathlib.Tactic.Ring
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.FieldSimp
import Mathlib.Tactic.Positivity

/-!
# M4 — Dyadic Power-of-Two Binade Edge Asymmetry, Deadzone Measure, and Randomized Rounding

Pure real arithmetic on a dyadic grid with spacing `u = 2^(e - 7)` above `w = 2^e`
and half-spacing `u / 2 = 2^(e - 8)` immediately below `w = 2^e`:
1. The upper rounding midpoint is `w + u/2`, while the lower rounding midpoint is `w - u/4`
   (`h_- = h_+ / 2`).
2. On `[-D, D]` (`D ≥ u/2`), the interior deadzone measure fraction is `u / (2 * D)`,
   whereas the binade-edge deadzone measure fraction is `3 * u / (8 * D) = (3/4) * (u / (2 * D))`.
3. For any symmetric zero-mean perturbation `±δ` with `u/4 < δ < u/2`, round-to-nearest maps
   `w + δ ↦ w` and `w - δ ↦ w - u/2`, yielding exact strictly negative drift `-u/4 < 0`!
4. Piecewise unbiased randomized rounding on `[w - u/2, w]` and `[w, w + u]` restores exact `0` drift.
-/

namespace PureMathWave7.M4

noncomputable def binadeRTN (w u x : ℝ) : ℝ :=
  if x < w - u / 4 then w - u / 2
  else if w + u / 2 < x then w + u
  else w

theorem M4_1_BinadeEdgeAsymmetricHalfWidths (e : ℤ) :
    let w : ℝ := (2 : ℝ) ^ e
    let u : ℝ := (2 : ℝ) ^ (e - 7)
    let u_below : ℝ := (2 : ℝ) ^ (e - 8)
    u_below = u / 2 ∧ (u_below / 2) = (u / 2) / 2 := by
  intro w u u_below
  have h : u_below = u / 2 := by
    show (2 : ℝ) ^ (e - 8) = (2 : ℝ) ^ (e - 7) / 2
    rw [show e - 8 = (e - 7) - 1 by ring, zpow_sub_one₀ (two_ne_zero)]
    ring
  exact ⟨h, by rw [h]⟩

theorem M4_2_BinadeEdgeDeadzoneThreeQuarters {u D : ℝ} (hu : 0 < u) (hD : u / 2 ≤ D) :
    ((u / 2 + u / 4) / (2 * D)) = (3 / 4 : ℝ) * ((u / 2 + u / 2) / (2 * D)) := by
  ring

theorem M4_3_BinadeEdgeZeroMeanNegativeDrift {w u δ : ℝ}
    (hu : 0 < u) (hlo : u / 4 < δ) (hhi : δ < u / 2) :
    ((binadeRTN w u (w + δ) + binadeRTN w u (w - δ)) / 2) - w = -u / 4 := by
  have h1 : ¬ (w + δ < w - u / 4) := by linarith
  have h2 : ¬ (w + u / 2 < w + δ) := by linarith
  have h3 : w - δ < w - u / 4 := by linarith
  simp only [binadeRTN, h1, h2, h3, ite_false, ite_true]
  ring

theorem M4_4_BinadeEdgeDriftStrictNeg {w u δ : ℝ}
    (hu : 0 < u) (hlo : u / 4 < δ) (hhi : δ < u / 2) :
    ((binadeRTN w u (w + δ) + binadeRTN w u (w - δ)) / 2) - w < 0 := by
  rw [M4_3_BinadeEdgeZeroMeanNegativeDrift hu hlo hhi]
  linarith

/-- Expected value of piecewise randomized rounding on `[w - u/2, w]` and `[w, w + u]`
    is exact `w + δ` and `w - δ`, so the symmetric average has exact zero drift. -/
theorem M4_5_RandomizedRoundingZeroEdgeDrift {w u δ : ℝ} (hu : 0 < u) :
    let sr_pos : ℝ := (δ / u) * (w + u) + (1 - δ / u) * w
    let sr_neg : ℝ := (δ / (u / 2)) * (w - u / 2) + (1 - δ / (u / 2)) * w
    ((sr_pos + sr_neg) / 2) - w = 0 := by
  intro sr_pos sr_neg
  have hu' : u ≠ 0 := hu.ne'
  show ((δ / u) * (w + u) + (1 - δ / u) * w
    + ((δ / (u / 2)) * (w - u / 2) + (1 - δ / (u / 2)) * w)) / 2 - w = 0
  field_simp
  ring

end PureMathWave7.M4
