import HaloUnified.Wave5.THMD2D7.D2_1_UniversalBucketLowerBound
import Mathlib.Analysis.Calculus.MeanValue
import Mathlib.Analysis.SpecialFunctions.Log.Deriv
import Mathlib.Topology.Order.IntermediateValue

/-!
# THM-D2 (Part 2): Simultaneous Water-Filling KKT Optimality Across All Convex `f`-Divergences

Formalizes Theorem 2 (B2) of `THM-D2`:
- Constrained Top-K tail reconstruction box:
  `TailBox l c Q_tail = {q : Fin m → ℝ | (∀ i, l i ≤ q i ∧ q i ≤ c i) ∧ ∑ i, q i = Q_tail}`.
- Universal water-filling candidate:
  `waterFill p l c lam i = max (l i) (min (c i) (lam * p i))`.
- **Simultaneous Optimality (`D2_2_SimultaneousWaterFillingKKTOptimality`)**:
  For EVERY differentiable convex function `f` on `(0, ∞)` (`HasDerivAt f (f' r) r` and
  `MonotoneOn f' (Set.Ioi 0)`), the EXACT SAME `q* = waterFill p l c lam` (with `∑ q* i = Q_tail`)
  minimizes BOTH `∑ i, p i * f (q i / p i)` AND the dual orientation `∑ i, q i * f (p i / q i)`
  over all positive feasible `q ∈ TailBox l c Q_tail`.
- **Strict Uniqueness (`D2_2_WaterFillingUniqueMinimizer`)**:
  Under `StrictMonoOn f' (Set.Ioi 0)`, `q*` is the unique minimizer in `TailBox`.
- **Existence (`D2_2_WaterFillingExistence`)**:
  Whenever the box is nonempty (`∑ l i ≤ Q_tail ≤ ∑ c i` with `0 < l i ≤ c i`, or
  `∑ l i < Q_tail ≤ ∑ c i` with `0 ≤ l i ≤ c i` and `0 < c i`), there exists `lam > 0`
  with `waterFill p l c lam ∈ TailBox l c Q_tail` and strictly positive entries.
- **Refined Certified Lower Bound Chain**:
  `D_f^{K+1} ≤ D_f(q* ‖ p) ≤ D_f(q ‖ p)` for every consistent teacher tail `q ∈ TailBox`.
- Non-vacuity instantiations for Forward KL, Reverse KL, and Pearson `χ²`.
-/

open scoped BigOperators

namespace Wave5THMD2D7

/-- Constrained Top-K residual tail box `{q | ∀ i, l i ≤ q i ≤ c i ∧ ∑ q i = Q_tail}`. -/
def TailBox {m : ℕ} (l c : Fin m → ℝ) (Q_tail : ℝ) : Set (Fin m → ℝ) :=
  {q | (∀ i, l i ≤ q i ∧ q i ≤ c i) ∧ ∑ i, q i = Q_tail}

/-- Universal clipped water-filling tail `q*_i = clamp(lam * p_i, l_i, c_i)`. -/
noncomputable def waterFill {m : ℕ} (p l c : Fin m → ℝ) (lam : ℝ) : Fin m → ℝ :=
  fun i => max (l i) (min (c i) (lam * p i))

/-- Total tail mass of the water-filling candidate as a function of `lam`. -/
noncomputable def waterFillMass {m : ℕ} (p l c : Fin m → ℝ) (lam : ℝ) : ℝ :=
  ∑ i, waterFill p l c lam i

/-- Perspective / Csiszár conjugate generator `g(t) = t * f(1 / t)` for dual orientation `D_f(p‖q)`. -/
noncomputable def perspectiveDual (f : ℝ → ℝ) : ℝ → ℝ :=
  fun t => t * f (1 / t)

/-- Derivative of the perspective conjugate `g'(t) = f(1 / t) - (1 / t) * f'(1 / t)`. -/
noncomputable def perspectiveDualDeriv (f f' : ℝ → ℝ) : ℝ → ℝ :=
  fun t => f (1 / t) - (1 / t) * f' (1 / t)

/-- Supporting hyperplane inequality on `(0, ∞)` from `HasDerivAt` and `MonotoneOn f'`. -/
theorem supporting_hyperplane_of_hasDerivAt_monotoneOn
    {f f' : ℝ → ℝ}
    (hf_deriv : ∀ r > 0, HasDerivAt f (f' r) r)
    (hf'_mono : MonotoneOn f' (Set.Ioi (0 : ℝ)))
    {x y : ℝ} (hx : 0 < x) (hy : 0 < y) :
    f x + f' x * (y - x) ≤ f y := by
  rcases lt_trichotomy x y with hxy | rfl | hyx
  · have hcont : ContinuousOn f (Set.Icc x y) := by
      intro r hr
      exact (hf_deriv r (lt_of_lt_of_le hx hr.1)).continuousAt.continuousWithinAt
    have hdiff : ∀ r ∈ Set.Ioo x y, HasDerivAt f (f' r) r := by
      intro r hr
      exact hf_deriv r (lt_trans hx hr.1)
    obtain ⟨c, hc, hslope⟩ := exists_hasDerivAt_eq_slope f f' hxy hcont hdiff
    have hmono : f' x ≤ f' c := hf'_mono hx (lt_trans hx hc.1) (le_of_lt hc.1)
    have hmul : f' x * (y - x) ≤ f' c * (y - x) :=
      mul_le_mul_of_nonneg_right hmono (le_of_lt (sub_pos.mpr hxy))
    have hfy : f' c * (y - x) = f y - f x := by
      rw [hslope]
      field_simp [ne_of_gt (sub_pos.mpr hxy)]
    linarith
  · simp
  · have hcont : ContinuousOn f (Set.Icc y x) := by
      intro r hr
      exact (hf_deriv r (lt_of_lt_of_le hy hr.1)).continuousAt.continuousWithinAt
    have hdiff : ∀ r ∈ Set.Ioo y x, HasDerivAt f (f' r) r := by
      intro r hr
      exact hf_deriv r (lt_trans hy hr.1)
    obtain ⟨c, hc, hslope⟩ := exists_hasDerivAt_eq_slope f f' hyx hcont hdiff
    have hmono : f' c ≤ f' x := hf'_mono (lt_trans hy hc.1) hx (le_of_lt hc.2)
    have hmul : f' c * (x - y) ≤ f' x * (x - y) :=
      mul_le_mul_of_nonneg_right hmono (le_of_lt (sub_pos.mpr hyx))
    have hfx : f' c * (x - y) = f x - f y := by
      rw [hslope]
      field_simp [ne_of_gt (sub_pos.mpr hyx)]
    linarith

/-- Strict supporting hyperplane inequality on `(0, ∞)` when `f'` is strictly monotone. -/
theorem supporting_hyperplane_strict_of_hasDerivAt_strictMonoOn
    {f f' : ℝ → ℝ}
    (hf_deriv : ∀ r > 0, HasDerivAt f (f' r) r)
    (hf'_smono : StrictMonoOn f' (Set.Ioi (0 : ℝ)))
    {x y : ℝ} (hx : 0 < x) (hy : 0 < y) (hne : x ≠ y) :
    f x + f' x * (y - x) < f y := by
  rcases lt_or_gt_of_ne hne with hxy | hyx
  · have hcont : ContinuousOn f (Set.Icc x y) := by
      intro r hr
      exact (hf_deriv r (lt_of_lt_of_le hx hr.1)).continuousAt.continuousWithinAt
    have hdiff : ∀ r ∈ Set.Ioo x y, HasDerivAt f (f' r) r := by
      intro r hr
      exact hf_deriv r (lt_trans hx hr.1)
    obtain ⟨c, hc, hslope⟩ := exists_hasDerivAt_eq_slope f f' hxy hcont hdiff
    have hsmono : f' x < f' c := hf'_smono hx (lt_trans hx hc.1) hc.1
    have hmul : f' x * (y - x) < f' c * (y - x) :=
      mul_lt_mul_of_pos_right hsmono (sub_pos.mpr hxy)
    have hfy : f' c * (y - x) = f y - f x := by
      rw [hslope]
      field_simp [ne_of_gt (sub_pos.mpr hxy)]
    linarith
  · have hcont : ContinuousOn f (Set.Icc y x) := by
      intro r hr
      exact (hf_deriv r (lt_of_lt_of_le hy hr.1)).continuousAt.continuousWithinAt
    have hdiff : ∀ r ∈ Set.Ioo y x, HasDerivAt f (f' r) r := by
      intro r hr
      exact hf_deriv r (lt_trans hy hr.1)
    obtain ⟨c, hc, hslope⟩ := exists_hasDerivAt_eq_slope f f' hyx hcont hdiff
    have hsmono : f' c < f' x := hf'_smono (lt_trans hy hc.1) hx hc.2
    have hmul : f' c * (x - y) < f' x * (x - y) :=
      mul_lt_mul_of_pos_right hsmono (sub_pos.mpr hyx)
    have hfx : f' c * (x - y) = f x - f y := by
      rw [hslope]
      field_simp [ne_of_gt (sub_pos.mpr hyx)]
    linarith

/-- Any differentiable function on `(0, ∞)` with monotone derivative is `ConvexOn ℝ (Set.Ioi 0)`. -/
theorem convexOn_of_hasDerivAt_monotoneOn
    {f f' : ℝ → ℝ}
    (hf_deriv : ∀ r > 0, HasDerivAt f (f' r) r)
    (hf'_mono : MonotoneOn f' (Set.Ioi (0 : ℝ))) :
    ConvexOn ℝ (Set.Ioi (0 : ℝ)) f := by
  refine ⟨convex_Ioi (0 : ℝ), ?_⟩
  intro x hx y hy a b ha hb hab
  have hz : 0 < a * x + b * y := by
    rcases eq_or_lt_of_le ha with rfl | ha_pos
    · have hb1 : b = 1 := by linarith
      simpa [hb1] using hy
    · have hax : 0 < a * x := mul_pos ha_pos hx
      have hby : 0 ≤ b * y := mul_nonneg hb (le_of_lt hy)
      linarith
  have h1 := supporting_hyperplane_of_hasDerivAt_monotoneOn hf_deriv hf'_mono hz hx
  have h2 := supporting_hyperplane_of_hasDerivAt_monotoneOn hf_deriv hf'_mono hz hy
  have hcomb : a * (f (a * x + b * y) + f' (a * x + b * y) * (x - (a * x + b * y))) +
      b * (f (a * x + b * y) + f' (a * x + b * y) * (y - (a * x + b * y))) ≤
      a * f x + b * f y :=
    add_le_add (mul_le_mul_of_nonneg_left h1 ha) (mul_le_mul_of_nonneg_left h2 hb)
  have hlhs : a * (f (a * x + b * y) + f' (a * x + b * y) * (x - (a * x + b * y))) +
      b * (f (a * x + b * y) + f' (a * x + b * y) * (y - (a * x + b * y))) =
      f (a * x + b * y) := by
    calc
      a * (f (a * x + b * y) + f' (a * x + b * y) * (x - (a * x + b * y))) +
          b * (f (a * x + b * y) + f' (a * x + b * y) * (y - (a * x + b * y)))
          = (a + b) * f (a * x + b * y) +
            f' (a * x + b * y) * ((a * x + b * y) - (a + b) * (a * x + b * y)) := by ring
      _ = 1 * f (a * x + b * y) +
            f' (a * x + b * y) * ((a * x + b * y) - 1 * (a * x + b * y)) := by rw [hab]
      _ = f (a * x + b * y) := by ring
  simpa [smul_eq_mul, hlhs] using hcomb

lemma waterFill_mem_Icc {m : ℕ} {p l c : Fin m → ℝ} {lam : ℝ} {i : Fin m}
    (hlc : l i ≤ c i) :
    l i ≤ waterFill p l c lam i ∧ waterFill p l c lam i ≤ c i := by
  unfold waterFill
  exact ⟨le_max_left _ _, max_le hlc (min_le_left _ _)⟩

lemma waterFill_pos_of_pos_bounds {m : ℕ} {p l c : Fin m → ℝ} {lam : ℝ}
    (hl : ∀ i, 0 < l i) (hlc : ∀ i, l i ≤ c i) :
    ∀ i, 0 < waterFill p l c lam i := by
  intro i
  exact lt_of_lt_of_le (hl i) (waterFill_mem_Icc (hlc i)).1

lemma waterFill_pos_of_nonneg_floor {m : ℕ} {p l c : Fin m → ℝ} {lam : ℝ}
    (hp : ∀ i, 0 < p i) (hc : ∀ i, 0 < c i) (hlam : 0 < lam) :
    ∀ i, 0 < waterFill p l c lam i := by
  intro i
  unfold waterFill
  exact lt_of_lt_of_le (lt_min (hc i) (mul_pos hlam (hp i))) (le_max_right _ _)

/-- Coordinate-wise KKT slackness across the three clipped regimes:
lower-clipped (`lam * p i ≤ l i`), interior (`l i ≤ lam * p i ≤ c i`), and
upper-clipped (`c i ≤ lam * p i`). -/
lemma waterFill_kkt_coord {m : ℕ} {f' : ℝ → ℝ}
    (hf'_mono : MonotoneOn f' (Set.Ioi (0 : ℝ)))
    {p l c q : Fin m → ℝ} {lam : ℝ} {i : Fin m}
    (hlam : 0 < lam) (hpi : 0 < p i) (hlc : l i ≤ c i)
    (hqi_lo : l i ≤ q i) (hqi_hi : q i ≤ c i)
    (hqstar_pos : 0 < waterFill p l c lam i) :
    f' lam * (q i - waterFill p l c lam i) ≤
      f' (waterFill p l c lam i / p i) * (q i - waterFill p l c lam i) := by
  set qstar : ℝ := waterFill p l c lam i
  have hqstar_def : qstar = max (l i) (min (c i) (lam * p i)) := rfl
  by_cases hlo : lam * p i ≤ l i
  · -- Lower-clipped regime: `q*_i = l_i`, `q*_i / p_i ≥ lam`, `q_i - q*_i ≥ 0`.
    have hmin : min (c i) (lam * p i) = lam * p i := min_eq_right (le_trans hlo hlc)
    have hqstar_eq : qstar = l i := by rw [hqstar_def, hmin, max_eq_left hlo]
    have hratio : lam ≤ qstar / p i := by
      rw [hqstar_eq, le_div_iff₀ hpi]
      exact hlo
    have hder : f' lam ≤ f' (qstar / p i) :=
      hf'_mono hlam (div_pos hqstar_pos hpi) hratio
    have hdiff : 0 ≤ q i - qstar := by rw [hqstar_eq]; linarith
    exact mul_le_mul_of_nonneg_right hder hdiff
  · push Not at hlo
    by_cases hhi : c i ≤ lam * p i
    · -- Upper-clipped regime: `q*_i = c_i`, `q*_i / p_i ≤ lam`, `q_i - q*_i ≤ 0`.
      have hmin : min (c i) (lam * p i) = c i := min_eq_left hhi
      have hqstar_eq : qstar = c i := by rw [hqstar_def, hmin, max_eq_right hlc]
      have hratio : qstar / p i ≤ lam := by
        rw [hqstar_eq, div_le_iff₀ hpi]
        exact hhi
      have hder : f' (qstar / p i) ≤ f' lam :=
        hf'_mono (div_pos hqstar_pos hpi) hlam hratio
      have hdiff : q i - qstar ≤ 0 := by rw [hqstar_eq]; linarith
      have hnonneg : 0 ≤ (f' (qstar / p i) - f' lam) * (q i - qstar) :=
        mul_nonneg_of_nonpos_of_nonpos (sub_nonpos.mpr hder) hdiff
      linarith
    · -- Interior regime: `q*_i = lam * p_i`, so `q*_i / p_i = lam`.
      push Not at hhi
      have hmin : min (c i) (lam * p i) = lam * p i := min_eq_right (le_of_lt hhi)
      have hqstar_eq : qstar = lam * p i := by
        rw [hqstar_def, hmin, max_eq_right (le_of_lt hlo)]
      have hratio : qstar / p i = lam := by
        rw [hqstar_eq]
        field_simp [ne_of_gt hpi]
      rw [hratio]

/-- **THM-D2 Theorem 2 (`D2_2_SimultaneousWaterFillingKKTOptimality`)**:
Let `q* = waterFill p l c lam` satisfy `∑ q* i = Q_tail` with `lam > 0` and positive entries.
Then for EVERY differentiable convex function `f` on `(0, ∞)` (`HasDerivAt f (f' r) r`,
`MonotoneOn f' (Set.Ioi 0)`) and EVERY positive feasible `q ∈ TailBox l c Q_tail`:
`∑ i, p i * f (q* i / p i) ≤ ∑ i, p i * f (q i / p i)`.
Crucially, `q*` is completely independent of `f`. -/
theorem D2_2_SimultaneousWaterFillingKKTOptimality {m : ℕ}
    {f f' : ℝ → ℝ}
    (hf_deriv : ∀ r > 0, HasDerivAt f (f' r) r)
    (hf'_mono : MonotoneOn f' (Set.Ioi (0 : ℝ)))
    {p l c q : Fin m → ℝ} {Q_tail lam : ℝ}
    (hp : ∀ i, 0 < p i)
    (hlc : ∀ i, l i ≤ c i)
    (hlam : 0 < lam)
    (hqstar_sum : ∑ i, waterFill p l c lam i = Q_tail)
    (hqstar_pos : ∀ i, 0 < waterFill p l c lam i)
    (hq_box : q ∈ TailBox l c Q_tail)
    (hq_pos : ∀ i, 0 < q i) :
    ∑ i, p i * f (waterFill p l c lam i / p i) ≤ ∑ i, p i * f (q i / p i) := by
  set qstar : Fin m → ℝ := waterFill p l c lam
  have hcoord : ∀ i : Fin m,
      f' lam * (q i - qstar i) ≤ p i * f (q i / p i) - p i * f (qstar i / p i) := by
    intro i
    have hpi : 0 < p i := hp i
    have hsup := supporting_hyperplane_of_hasDerivAt_monotoneOn hf_deriv hf'_mono
      (div_pos (hqstar_pos i) hpi) (div_pos (hq_pos i) hpi)
    have hmul := mul_le_mul_of_nonneg_left hsup (le_of_lt hpi)
    have hsimp : p i * (f (qstar i / p i) + f' (qstar i / p i) * (q i / p i - qstar i / p i)) =
        p i * f (qstar i / p i) + f' (qstar i / p i) * (q i - qstar i) := by
      have hpi_ne : p i ≠ 0 := ne_of_gt hpi
      field_simp [hpi_ne]
    rw [hsimp] at hmul
    have hkkt := waterFill_kkt_coord hf'_mono hlam hpi (hlc i)
      (hq_box.1 i).1 (hq_box.1 i).2 (hqstar_pos i)
    linarith
  have hsum := Finset.sum_le_sum (fun i (_ : i ∈ Finset.univ) => hcoord i)
  have hlhs : ∑ i : Fin m, f' lam * (q i - qstar i) = 0 := by
    rw [← Finset.mul_sum, Finset.sum_sub_distrib, hq_box.2, hqstar_sum, sub_self, mul_zero]
  rw [hlhs, Finset.sum_sub_distrib] at hsum
  linarith

/-- Derivative of the perspective dual `g(t) = t * f(1 / t)` on `(0, ∞)`. -/
lemma perspectiveDual_hasDerivAt {f f' : ℝ → ℝ}
    (hf_deriv : ∀ r > 0, HasDerivAt f (f' r) r)
    {t : ℝ} (ht : 0 < t) :
    HasDerivAt (perspectiveDual f) (perspectiveDualDeriv f f' t) t := by
  have ht_ne : t ≠ 0 := ne_of_gt ht
  have hinv : HasDerivAt (fun s : ℝ => 1 / s) (-(1 / t ^ 2)) t := by
    simpa [one_div] using hasDerivAt_inv ht_ne
  have hcomp : HasDerivAt (fun s : ℝ => f (1 / s)) (f' (1 / t) * (-(1 / t ^ 2))) t :=
    (hf_deriv (1 / t) (one_div_pos.mpr ht)).comp t hinv
  have hprod : HasDerivAt (fun s : ℝ => s * f (1 / s))
      (1 * f (1 / t) + t * (f' (1 / t) * (-(1 / t ^ 2)))) t :=
    (hasDerivAt_id t).mul hcomp
  have hder : 1 * f (1 / t) + t * (f' (1 / t) * (-(1 / t ^ 2))) =
      perspectiveDualDeriv f f' t := by
    unfold perspectiveDualDeriv
    field_simp [ht_ne]
    ring
  rw [← hder]
  exact hprod

/-- Monotonicity of `g'(t) = f(1 / t) - (1 / t) * f'(1 / t)` on `(0, ∞)` requires only `C^1`
and `MonotoneOn f'` (no second derivative needed!). -/
lemma perspectiveDualDeriv_monotoneOn {f f' : ℝ → ℝ}
    (hf_deriv : ∀ r > 0, HasDerivAt f (f' r) r)
    (hf'_mono : MonotoneOn f' (Set.Ioi (0 : ℝ))) :
    MonotoneOn (perspectiveDualDeriv f f') (Set.Ioi (0 : ℝ)) := by
  intro s hs t ht hst
  unfold perspectiveDualDeriv
  set a : ℝ := 1 / t
  set b : ℝ := 1 / s
  have ha : 0 < a := one_div_pos.mpr ht
  have hb : 0 < b := one_div_pos.mpr hs
  have hab : a ≤ b := one_div_le_one_div_of_le hs hst
  have hsup := supporting_hyperplane_of_hasDerivAt_monotoneOn hf_deriv hf'_mono hb ha
  have hmono : f' a ≤ f' b := hf'_mono ha hb hab
  have hmul : a * f' a ≤ a * f' b := mul_le_mul_of_nonneg_left hmono (le_of_lt ha)
  linarith

/-- **THM-D2 Theorem 2 (Dual Orientation `D_f(p‖q)`)**:
The EXACT SAME water-filling tail `q* = waterFill p l c lam` simultaneously minimizes
`∑ i, q i * f (p i / q i)` over all positive `q ∈ TailBox l c Q_tail` for every differentiable
convex `f` on `(0, ∞)`. -/
theorem D2_2_SimultaneousWaterFillingKKTOptimality_dual {m : ℕ}
    {f f' : ℝ → ℝ}
    (hf_deriv : ∀ r > 0, HasDerivAt f (f' r) r)
    (hf'_mono : MonotoneOn f' (Set.Ioi (0 : ℝ)))
    {p l c q : Fin m → ℝ} {Q_tail lam : ℝ}
    (hp : ∀ i, 0 < p i)
    (hlc : ∀ i, l i ≤ c i)
    (hlam : 0 < lam)
    (hqstar_sum : ∑ i, waterFill p l c lam i = Q_tail)
    (hqstar_pos : ∀ i, 0 < waterFill p l c lam i)
    (hq_box : q ∈ TailBox l c Q_tail)
    (hq_pos : ∀ i, 0 < q i) :
    ∑ i, waterFill p l c lam i * f (p i / waterFill p l c lam i) ≤
      ∑ i, q i * f (p i / q i) := by
  have hmain := D2_2_SimultaneousWaterFillingKKTOptimality
    (fun r hr => perspectiveDual_hasDerivAt hf_deriv hr)
    (perspectiveDualDeriv_monotoneOn hf_deriv hf'_mono)
    hp hlc hlam hqstar_sum hqstar_pos hq_box hq_pos
  have hrewrite : ∀ (r : Fin m → ℝ), (∀ i, 0 < r i) →
      ∑ i, p i * perspectiveDual f (r i / p i) = ∑ i, r i * f (p i / r i) := by
    intro r hr
    refine Finset.sum_congr rfl ?_
    intro i _
    unfold perspectiveDual
    have hpi : p i ≠ 0 := ne_of_gt (hp i)
    have hri : r i ≠ 0 := ne_of_gt (hr i)
    have hinv : 1 / (r i / p i) = p i / r i := by field_simp [hpi, hri]
    rw [hinv]
    field_simp [hpi]
  rw [hrewrite _ hqstar_pos, hrewrite _ hq_pos] at hmain
  exact hmain

/-- Under `StrictMonoOn f' (Set.Ioi 0)`, `q* = waterFill p l c lam` is the UNIQUE positive
minimizer of `tailFDiv f p q` in `TailBox l c Q_tail`. -/
theorem D2_2_WaterFillingUniqueMinimizer {m : ℕ}
    {f f' : ℝ → ℝ}
    (hf_deriv : ∀ r > 0, HasDerivAt f (f' r) r)
    (hf'_smono : StrictMonoOn f' (Set.Ioi (0 : ℝ)))
    {p l c q : Fin m → ℝ} {Q_tail lam : ℝ}
    (hp : ∀ i, 0 < p i)
    (hlc : ∀ i, l i ≤ c i)
    (hlam : 0 < lam)
    (hqstar_sum : ∑ i, waterFill p l c lam i = Q_tail)
    (hqstar_pos : ∀ i, 0 < waterFill p l c lam i)
    (hq_box : q ∈ TailBox l c Q_tail)
    (hq_pos : ∀ i, 0 < q i)
    (hopt : tailFDiv f p q ≤ tailFDiv f p (waterFill p l c lam)) :
    q = waterFill p l c lam := by
  by_contra hne
  have hex : ∃ i : Fin m, q i ≠ waterFill p l c lam i := by
    by_contra hall
    push Not at hall
    exact hne (funext hall)
  obtain ⟨i0, hi0⟩ := hex
  set qstar : Fin m → ℝ := waterFill p l c lam
  have hf'_mono : MonotoneOn f' (Set.Ioi (0 : ℝ)) := hf'_smono.monotoneOn
  have hle : ∀ i ∈ (Finset.univ : Finset (Fin m)),
      f' lam * (q i - qstar i) ≤ p i * f (q i / p i) - p i * f (qstar i / p i) := by
    intro i _
    have hpi : 0 < p i := hp i
    have hsup := supporting_hyperplane_of_hasDerivAt_monotoneOn hf_deriv hf'_mono
      (div_pos (hqstar_pos i) hpi) (div_pos (hq_pos i) hpi)
    have hmul := mul_le_mul_of_nonneg_left hsup (le_of_lt hpi)
    have hsimp : p i * (f (qstar i / p i) + f' (qstar i / p i) * (q i / p i - qstar i / p i)) =
        p i * f (qstar i / p i) + f' (qstar i / p i) * (q i - qstar i) := by
      field_simp [ne_of_gt hpi]
    rw [hsimp] at hmul
    have hkkt := waterFill_kkt_coord hf'_mono hlam hpi (hlc i)
      (hq_box.1 i).1 (hq_box.1 i).2 (hqstar_pos i)
    linarith
  have hlt : f' lam * (q i0 - qstar i0) < p i0 * f (q i0 / p i0) - p i0 * f (qstar i0 / p i0) := by
    have hpi0 : 0 < p i0 := hp i0
    have hratio_ne : qstar i0 / p i0 ≠ q i0 / p i0 := by
      intro heq
      have hmul := congrArg (· * p i0) heq
      have hpi0_ne : p i0 ≠ 0 := ne_of_gt hpi0
      have : qstar i0 = q i0 := by simpa [div_mul_cancel₀ _ hpi0_ne] using hmul
      exact hi0 this.symm
    have hsup := supporting_hyperplane_strict_of_hasDerivAt_strictMonoOn hf_deriv hf'_smono
      (div_pos (hqstar_pos i0) hpi0) (div_pos (hq_pos i0) hpi0) hratio_ne
    have hmul := mul_lt_mul_of_pos_left hsup hpi0
    have hsimp : p i0 * (f (qstar i0 / p i0) + f' (qstar i0 / p i0) * (q i0 / p i0 - qstar i0 / p i0)) =
        p i0 * f (qstar i0 / p i0) + f' (qstar i0 / p i0) * (q i0 - qstar i0) := by
      field_simp [ne_of_gt hpi0]
    rw [hsimp] at hmul
    have hkkt := waterFill_kkt_coord hf'_mono hlam hpi0 (hlc i0)
      (hq_box.1 i0).1 (hq_box.1 i0).2 (hqstar_pos i0)
    linarith
  have hsum_lt := Finset.sum_lt_sum hle ⟨i0, Finset.mem_univ i0, hlt⟩
  have hlhs : ∑ i : Fin m, f' lam * (q i - qstar i) = 0 := by
    rw [← Finset.mul_sum, Finset.sum_sub_distrib, hq_box.2, hqstar_sum, sub_self, mul_zero]
  rw [hlhs, Finset.sum_sub_distrib] at hsum_lt
  unfold tailFDiv at hopt
  linarith

/-- Continuity of the water-filling total mass `lam ↦ ∑_i clamp(lam * p_i, l_i, c_i)`. -/
lemma continuous_waterFillMass {m : ℕ} (p l c : Fin m → ℝ) :
    Continuous (waterFillMass p l c) := by
  unfold waterFillMass waterFill
  have hcoord : ∀ i : Fin m, Continuous (fun lam : ℝ => max (l i) (min (c i) (lam * p i))) :=
    fun i => continuous_const.max (continuous_const.min (continuous_id.mul continuous_const))
  induction (Finset.univ : Finset (Fin m)) using Finset.cons_induction with
  | empty => simpa using continuous_const
  | cons a s ha ih =>
      simp only [Finset.sum_cons]
      exact (hcoord a).add ih

/-- **Water-Filling Existence (`D2_2_WaterFillingExistence`)**:
For any nonempty tail (`0 < m`), positive `p`, box bounds `0 ≤ l i ≤ c i` with `0 < c i`,
and target mass `∑ l i < Q_tail ≤ ∑ c i` (covering BOTH the softcapped floor `l > 0` and
the unfloored `l = 0` case), there exists `lam > 0` such that `waterFill p l c lam` lies in
`TailBox l c Q_tail` and has strictly positive entries. -/
theorem D2_2_WaterFillingExistence {m : ℕ} (hm : 0 < m)
    {p l c : Fin m → ℝ} {Q_tail : ℝ}
    (hp : ∀ i, 0 < p i)
    (hl_nonneg : ∀ i, 0 ≤ l i)
    (hlc : ∀ i, l i ≤ c i)
    (hc_pos : ∀ i, 0 < c i)
    (hQ_lo : ∑ i, l i < Q_tail)
    (hQ_hi : Q_tail ≤ ∑ i, c i) :
    ∃ lam > 0, waterFill p l c lam ∈ TailBox l c Q_tail ∧
      (∀ i, 0 < waterFill p l c lam i) := by
  have hne : (Finset.univ : Finset (Fin m)).Nonempty :=
    ⟨⟨0, hm⟩, Finset.mem_univ _⟩
  set lam_hi : ℝ := Finset.univ.sup' hne (fun i => c i / p i)
  have hlam_hi_pos : 0 < lam_hi := by
    have h0 : c ⟨0, hm⟩ / p ⟨0, hm⟩ ≤ lam_hi :=
      Finset.le_sup' (f := fun i => c i / p i) (Finset.mem_univ ⟨0, hm⟩)
    exact lt_of_lt_of_le (div_pos (hc_pos ⟨0, hm⟩) (hp ⟨0, hm⟩)) h0
  have hG0 : waterFillMass p l c 0 = ∑ i, l i := by
    unfold waterFillMass waterFill
    refine Finset.sum_congr rfl ?_
    intro i _
    rw [zero_mul, min_eq_right (le_of_lt (hc_pos i)), max_eq_left (hl_nonneg i)]
  have hGhi : waterFillMass p l c lam_hi = ∑ i, c i := by
    unfold waterFillMass waterFill
    refine Finset.sum_congr rfl ?_
    intro i _
    have hle : c i / p i ≤ lam_hi :=
      Finset.le_sup' (f := fun j => c j / p j) (Finset.mem_univ i)
    have hci : c i ≤ lam_hi * p i := (div_le_iff₀ (hp i)).mp hle
    rw [min_eq_left hci, max_eq_right (hlc i)]
  have hmem : Q_tail ∈ Set.Icc (waterFillMass p l c 0) (waterFillMass p l c lam_hi) := by
    rw [hG0, hGhi]
    exact ⟨le_of_lt hQ_lo, hQ_hi⟩
  have hcont : ContinuousOn (waterFillMass p l c) (Set.Icc 0 lam_hi) :=
    (continuous_waterFillMass p l c).continuousOn
  obtain ⟨lam, hlam_Icc, hGlam⟩ := intermediate_value_Icc (le_of_lt hlam_hi_pos) hcont hmem
  have hlam_pos : 0 < lam := by
    rcases eq_or_lt_of_le hlam_Icc.1 with rfl | hpos
    · exfalso
      rw [hG0] at hGlam
      linarith
    · exact hpos
  refine ⟨lam, hlam_pos, ⟨fun i => waterFill_mem_Icc (hlc i), hGlam⟩,
    waterFill_pos_of_nonneg_floor hp hc_pos hlam_pos⟩

/-- **Certified Refined Lower-Bound Chain (`D2_2_CertifiedLowerBoundChain`)**:
Combines `D2_1` and `D2_2`: for every differentiable convex `f` and every positive consistent
teacher tail `q ∈ TailBox l c Q_tail`,
`P_tail * f (Q_tail / P_tail) ≤ tailFDiv f p (waterFill p l c lam) ≤ tailFDiv f p q`. -/
theorem D2_2_CertifiedLowerBoundChain {m : ℕ}
    {f f' : ℝ → ℝ}
    (hf_deriv : ∀ r > 0, HasDerivAt f (f' r) r)
    (hf'_mono : MonotoneOn f' (Set.Ioi (0 : ℝ)))
    {p l c q : Fin m → ℝ} {Q_tail lam : ℝ}
    (hp : ∀ i, 0 < p i)
    (hP : 0 < ∑ i, p i)
    (hlc : ∀ i, l i ≤ c i)
    (hlam : 0 < lam)
    (hqstar_sum : ∑ i, waterFill p l c lam i = Q_tail)
    (hqstar_pos : ∀ i, 0 < waterFill p l c lam i)
    (hq_box : q ∈ TailBox l c Q_tail)
    (hq_pos : ∀ i, 0 < q i) :
    (∑ i, p i) * f (Q_tail / ∑ i, p i) ≤ tailFDiv f p (waterFill p l c lam) ∧
    tailFDiv f p (waterFill p l c lam) ≤ tailFDiv f p q := by
  constructor
  · have hconv := convexOn_of_hasDerivAt_monotoneOn hf_deriv hf'_mono
    have hdpi := tailFDiv_bucket_le hconv hp hqstar_pos hP
    simpa [hqstar_sum] using hdpi
  · exact D2_2_SimultaneousWaterFillingKKTOptimality hf_deriv hf'_mono hp hlc hlam
      hqstar_sum hqstar_pos hq_box hq_pos

/-! ### Non-Vacuity Instantiations: Forward KL, Reverse KL, and Pearson `χ²` -/

/-- Forward KL generator `f(r) = r * log r` has derivative `log r + 1`, strictly monotone on `(0, ∞)`. -/
lemma forwardKL_hasDerivAt {r : ℝ} (hr : 0 < r) :
    HasDerivAt (fun x : ℝ => x * Real.log x) (Real.log r + 1) r := by
  have h := (hasDerivAt_id r).mul (Real.hasDerivAt_log (ne_of_gt hr))
  have hr_ne : r ≠ 0 := ne_of_gt hr
  have hsimp : 1 * Real.log r + r * r⁻¹ = Real.log r + 1 := by field_simp [hr_ne]
  rw [← hsimp]
  exact h

lemma forwardKL_deriv_monotoneOn :
    MonotoneOn (fun r : ℝ => Real.log r + 1) (Set.Ioi (0 : ℝ)) := by
  intro x hx y _ hxy
  exact add_le_add_left (Real.log_le_log hx hxy) 1

/-- Reverse KL generator `f(r) = -log r` has derivative `-1 / r`, strictly monotone on `(0, ∞)`. -/
lemma reverseKL_hasDerivAt {r : ℝ} (hr : 0 < r) :
    HasDerivAt (fun x : ℝ => -Real.log x) (-r⁻¹) r :=
  (Real.hasDerivAt_log (ne_of_gt hr)).neg

lemma reverseKL_deriv_monotoneOn :
    MonotoneOn (fun r : ℝ => -r⁻¹) (Set.Ioi (0 : ℝ)) := by
  intro x hx y _ hxy
  have hinv : y⁻¹ ≤ x⁻¹ := inv_anti₀ hx hxy
  linarith

/-- Pearson `χ²` generator `f(r) = (r - 1)^2` has derivative `2 * (r - 1)`, monotone on `(0, ∞)`. -/
lemma pearsonChi2_hasDerivAt (r : ℝ) :
    HasDerivAt (fun x : ℝ => (x - 1) ^ 2) (2 * (r - 1)) r := by
  have h := ((hasDerivAt_id r).sub_const 1).pow 2
  have hsimp : (2 : ℕ) * (r - 1) ^ (2 - 1) * 1 = 2 * (r - 1) := by norm_num
  rw [← hsimp]
  exact h

lemma pearsonChi2_deriv_monotoneOn :
    MonotoneOn (fun r : ℝ => 2 * (r - 1)) (Set.Ioi (0 : ℝ)) := by
  intro x _ y _ hxy
  linarith

/-- Concrete non-vacuous specialization: the SAME `waterFill p l c lam` simultaneously
minimizes Forward KL, Reverse KL, and Pearson `χ²` over `TailBox l c Q_tail`. -/
theorem D2_2_ConcreteSimultaneousMinimizer {m : ℕ}
    {p l c q : Fin m → ℝ} {Q_tail lam : ℝ}
    (hp : ∀ i, 0 < p i) (hlc : ∀ i, l i ≤ c i) (hlam : 0 < lam)
    (hqstar_sum : ∑ i, waterFill p l c lam i = Q_tail)
    (hqstar_pos : ∀ i, 0 < waterFill p l c lam i)
    (hq_box : q ∈ TailBox l c Q_tail) (hq_pos : ∀ i, 0 < q i) :
    (∑ i, p i * ((waterFill p l c lam i / p i) * Real.log (waterFill p l c lam i / p i)) ≤
      ∑ i, p i * ((q i / p i) * Real.log (q i / p i))) ∧
    (∑ i, p i * (-Real.log (waterFill p l c lam i / p i)) ≤
      ∑ i, p i * (-Real.log (q i / p i))) ∧
    (∑ i, p i * (waterFill p l c lam i / p i - 1) ^ 2 ≤
      ∑ i, p i * (q i / p i - 1) ^ 2) := by
  refine ⟨?_, ?_, ?_⟩
  · exact D2_2_SimultaneousWaterFillingKKTOptimality
      (fun r hr => forwardKL_hasDerivAt hr) forwardKL_deriv_monotoneOn
      hp hlc hlam hqstar_sum hqstar_pos hq_box hq_pos
  · exact D2_2_SimultaneousWaterFillingKKTOptimality
      (fun r hr => reverseKL_hasDerivAt hr) reverseKL_deriv_monotoneOn
      hp hlc hlam hqstar_sum hqstar_pos hq_box hq_pos
  · exact D2_2_SimultaneousWaterFillingKKTOptimality
      (fun r _ => pearsonChi2_hasDerivAt r) pearsonChi2_deriv_monotoneOn
      hp hlc hlam hqstar_sum hqstar_pos hq_box hq_pos

end Wave5THMD2D7
