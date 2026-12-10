import Mathlib.Analysis.Calculus.Deriv.Pow
import Mathlib.Analysis.Calculus.Deriv.Add
import Mathlib.Analysis.Calculus.Deriv.Mul
import HaloUnified.Wave5.THMB3.B3_1_ReducedPolarEquivalenceAndNullInvariance

/-!
# B3.3 — Ambient-Space Zero-Repulsion Obstruction (`THM-B3` Remark T5.4, Part II FP2, `KILL-B3` K7)

Explains mathematically why naive "pre-project once and iterate Muon / Newton–Schulz in ambient
space" fails catastrophically in finite precision (e.g., BF16 `u = 2⁻⁸`), proving that reduced-
coordinate `THM-B3` is strictly necessary:

1. **General odd quintic zero-repulsion law (`B3_3a_GeneralZeroRepulsion`):**
   For ANY odd polar polynomial `p(x) = a x + b x³ + c x⁵` with `a = p'(0) > 1`:
   - `p(0) = 0` and `HasDerivAt p a 0`;
   - For every rate `r ∈ (1, a)`, there is an explicit repulsion radius `ε₀ > 0` such that
     `r * x ≤ p(x)` (strictly `p(x) > x`) for all `x ∈ (0, ε₀]`;
   - Along any orbit staying in `(0, ε₀]` up to step `k`, `p^[k](ε) ≥ r^k * ε`;
   - For EVERY `ε > 0`, there exists `k : ℕ` with `p^[k](ε) > ε₀` (`0` is a Lyapunov-unstable
     repelling fixed point).
2. **Muon / Cubic Newton–Schulz instantiation (`B3_3b_NewtonSchulzRepulsion`):**
   `p_NS(x) = (3/2) x - (1/2) x³` (`p_NS'(0) = 3/2 > 1`):
   - Global strict repulsion `x < p_NS(x) < 1` on `(0, 1)`;
   - Explicit `(11/8)^k * ε` amplification on `(0, 1/2]` and guaranteed finite-time escape past `1/2`.
3. **Quintic Muon instantiation (`B3_3c_QuinticMuonRepulsion`):**
   `p_Q(x) = 3.4445 x - 4.7750 x³ + 2.0315 x⁵` (`p_Q'(0) = 3.4445 > 1`):
   - Strictly positive on all of `(0, ∞)` (discriminant `< 0`, perturbations never return to `0`);
   - Explicit `(9/4)^k * ε` (`> 2^k * ε`) exponential growth on `(0, 1/2]`;
   - Guaranteed escape of a single BF16 ulp perturbation `ε = 1 / 256` past `1/2` within `≤ 6` stages.
4. **Matrix-level ambient null-space repulsion vs `THM-B3` (`B3_3d_MatrixAmbientZeroRepulsion`):**
   A rank-1 null-space perturbation `ε • outer u₀ v₀` added to `lift SU SV H` decouples exactly
   under every odd polynomial and quintic stage:
   `(quinticStage a b c)^[k] (lift SU SV H + ε • outer u₀ v₀) = lift SU SV ((quinticStage a b c)^[k] H) + (p^[k](ε)) • outer u₀ v₀`,
   amplifying ambient null-space leakage `‖U_kᵀ X_k V_k‖_F = |p^[k](ε)|` exponentially past `ε₀`,
   while reduced-coordinate `THM-B3` maintains identically `0` leakage for all `k`.
-/

open scoped Matrix BigOperators

namespace Wave5THMB3

/-! ## Part (a): General Odd Polar Polynomial Zero-Repulsion & Exponential Amplification -/

/-- Exact derivative of `scalarQuintic a b c` at `0` equals `a`. -/
lemma hasDerivAt_scalarQuintic_zero (a b c : ℝ) :
    HasDerivAt (scalarQuintic a b c) a 0 := by
  have h1 : HasDerivAt (fun x : ℝ => a * x) a 0 := by
    simpa using (hasDerivAt_id (0 : ℝ)).const_mul a
  have h3 : HasDerivAt (fun x : ℝ => b * x ^ 3) 0 0 := by
    have hp := (hasDerivAt_pow 3 (0 : ℝ)).const_mul b
    simpa using hp
  have h5 : HasDerivAt (fun x : ℝ => c * x ^ 5) 0 0 := by
    have hp := (hasDerivAt_pow 5 (0 : ℝ)).const_mul c
    simpa using hp
  have hsum : HasDerivAt (fun x : ℝ => a * x + b * x ^ 3 + c * x ^ 5) (a + 0 + 0) 0 :=
    (h1.add h3).add h5
  have hfun : (fun x : ℝ => a * x + b * x ^ 3 + c * x ^ 5) = scalarQuintic a b c := rfl
  rw [← hfun]
  simpa using hsum

lemma scalarQuintic_zero (a b c : ℝ) : scalarQuintic a b c 0 = 0 := by
  simp [scalarQuintic]

/-- Abstract exponential amplification lemma: if `p(x) ≥ r * x` on `(0, δ]` with `r > 1`, then
any orbit staying `≤ δ` for steps `0, ..., k - 1` satisfies `p^[k](ε) ≥ r^k * ε`. -/
theorem iterate_exp_lower_bound {p : ℝ → ℝ} {r δ : ℝ} (hr : 1 < r)
    (hstep : ∀ x : ℝ, 0 < x → x ≤ δ → r * x ≤ p x)
    {ε : ℝ} (hε : 0 < ε) :
    ∀ k : ℕ, (∀ j : ℕ, j < k → p^[j] ε ≤ δ) →
      0 < p^[k] ε ∧ r ^ k * ε ≤ p^[k] ε := by
  intro k
  induction k with
  | zero =>
    intro _
    simp [hε]
  | succ k ih =>
    intro hbound
    have ihk := ih (fun j hj => hbound j (Nat.lt_succ_of_lt hj))
    have hk_le : p^[k] ε ≤ δ := hbound k (Nat.lt_succ_self k)
    have hnext : r * p^[k] ε ≤ p (p^[k] ε) := hstep (p^[k] ε) ihk.1 hk_le
    rw [Function.iterate_succ_apply']
    have hr_pos : 0 < r := by linarith
    constructor
    · nlinarith [ihk.1]
    · calc
        r ^ (k + 1) * ε = r * (r ^ k * ε) := by rw [pow_succ']; ring
        _ ≤ r * p^[k] ε := mul_le_mul_of_nonneg_left ihk.2 (le_of_lt hr_pos)
        _ ≤ p (p^[k] ε) := hnext

/-- Elementary Bernoulli inequality: for `r > 1` and `n : ℕ`, `1 + n * (r - 1) ≤ r ^ n`. -/
lemma one_add_mul_le_pow {r : ℝ} (hr : 1 ≤ r) (n : ℕ) :
    1 + (n : ℝ) * (r - 1) ≤ r ^ n := by
  induction n with
  | zero => simp
  | succ n ih =>
    rw [pow_succ, Nat.cast_succ]
    have hnonneg : 0 ≤ (n : ℝ) * (r - 1) ^ 2 := mul_nonneg (Nat.cast_nonneg n) (sq_nonneg _)
    nlinarith

/-- Abstract unconditional finite-time escape: if `p(x) ≥ r * x` on `(0, δ]` with `r > 1`, then
EVERY positive seed `ε > 0` escapes `> δ` in finitely many steps (explicitly within `k` steps
whenever `r^k * ε > δ`). -/
theorem iterate_finite_time_escape {p : ℝ → ℝ} {r δ : ℝ} (hr : 1 < r)
    (hstep : ∀ x : ℝ, 0 < x → x ≤ δ → r * x ≤ p x)
    {ε : ℝ} (hε : 0 < ε) :
    ∃ k : ℕ, δ < p^[k] ε := by
  by_contra hall
  push Not at hall
  -- Choose `N : ℕ` with `δ / ε < 1 + N * (r - 1) ≤ r ^ N`
  have hr1 : 0 < r - 1 := sub_pos.mpr hr
  obtain ⟨N, hN⟩ := exists_nat_gt ((δ / ε) / (r - 1))
  have hbern : 1 + (N : ℝ) * (r - 1) ≤ r ^ N := one_add_mul_le_pow (le_of_lt hr) N
  have hgt_div : δ / ε < r ^ N := by
    have hmul : δ / ε < (N : ℝ) * (r - 1) := (div_lt_iff₀ hr1).mp hN
    linarith
  have hgt : δ < r ^ N * ε := (div_lt_iff₀ hε).mp hgt_div
  have hlb := (iterate_exp_lower_bound hr hstep hε N (fun j _ => hall j)).2
  linarith [hall N]

/-- Explicit upper bound on escape time: if `r^K * ε > δ`, then some `j ≤ K` has `p^[j](ε) > δ`. -/
theorem iterate_escape_within {p : ℝ → ℝ} {r δ : ℝ} (hr : 1 < r)
    (hstep : ∀ x : ℝ, 0 < x → x ≤ δ → r * x ≤ p x)
    {ε : ℝ} (hε : 0 < ε) {K : ℕ} (hK : δ < r ^ K * ε) :
    ∃ j : ℕ, j ≤ K ∧ δ < p^[j] ε := by
  by_contra hall
  push Not at hall
  have hlb := (iterate_exp_lower_bound hr hstep hε K (fun j hj => hall j (le_of_lt hj))).2
  have hleK := hall K (le_refl K)
  linarith

/-- **Theorem B3.3a (General Odd Quintic Zero-Repulsion Obstruction, `THM-B3` Remark T5.4 & FP2):**
For ANY odd polynomial `p(x) = a x + b x³ + c x⁵` with `a = p'(0) > 1` and ANY chosen growth
factor `r` with `1 < r < a`:
1. `p(0) = 0` and `HasDerivAt p a 0`;
2. With explicit threshold `ε₀ = min 1 (Real.sqrt ((a - r) / (|b| + |c| + 1))) > 0`:
   for all `x ∈ (0, ε₀]`, `r * x ≤ p(x)` (hence `p(x) > x`);
3. Along any orbit staying `≤ ε₀` for `0 ≤ j < k`, `r^k * ε ≤ p^[k](ε)`;
4. Every positive perturbation `ε > 0` escapes `> ε₀` in finitely many steps (`0` is an unstable
   repelling fixed point). -/
theorem B3_3a_GeneralZeroRepulsion (a b c r : ℝ) (hr1 : 1 < r) (hra : r < a) :
    let p := scalarQuintic a b c
    let ε₀ := min 1 (Real.sqrt ((a - r) / (|b| + |c| + 1)))
    p 0 = 0 ∧
    HasDerivAt p a 0 ∧
    0 < ε₀ ∧
    (∀ x : ℝ, 0 < x → x ≤ ε₀ → r * x ≤ p x ∧ x < p x) ∧
    (∀ (ε : ℝ) (k : ℕ), 0 < ε → (∀ j : ℕ, j < k → p^[j] ε ≤ ε₀) →
      0 < p^[k] ε ∧ r ^ k * ε ≤ p^[k] ε) ∧
    (∀ ε : ℝ, 0 < ε → ∃ k : ℕ, ε₀ < p^[k] ε) := by
  intro p ε₀
  have hdenom_pos : 0 < |b| + |c| + 1 := by linarith [abs_nonneg b, abs_nonneg c]
  have hfrac_pos : 0 < (a - r) / (|b| + |c| + 1) := div_pos (by linarith) hdenom_pos
  have hε₀_pos : 0 < ε₀ := lt_min zero_lt_one (Real.sqrt_pos.mpr hfrac_pos)
  have hstep : ∀ x : ℝ, 0 < x → x ≤ ε₀ → r * x ≤ p x := by
    intro x hx hx_le
    have hx_le1 : x ≤ 1 := le_trans hx_le (min_le_left _ _)
    have hx_le_sq : x ≤ Real.sqrt ((a - r) / (|b| + |c| + 1)) := le_trans hx_le (min_le_right _ _)
    have hx2_le : x ^ 2 ≤ (a - r) / (|b| + |c| + 1) := by
      have h1 : x ^ 2 ≤ (Real.sqrt ((a - r) / (|b| + |c| + 1))) ^ 2 :=
        sq_le_sq' (by linarith) hx_le_sq
      rwa [Real.sq_sqrt (le_of_lt hfrac_pos)] at h1
    have hx4_le : x ^ 4 ≤ x ^ 2 := by
      have hx2_le1 : x ^ 2 ≤ 1 := by nlinarith
      nlinarith [sq_nonneg x]
    have hbc_mul : (|b| + |c| + 1) * x ^ 2 ≤ a - r := by
      have h := mul_le_mul_of_nonneg_left hx2_le (le_of_lt hdenom_pos)
      rwa [mul_div_cancel₀ _ (ne_of_gt hdenom_pos)] at h
    have hb_lb : -|b| * x ^ 2 ≤ b * x ^ 2 :=
      mul_le_mul_of_nonneg_right (neg_abs_le b) (sq_nonneg x)
    have hc_lb : -|c| * x ^ 2 ≤ c * x ^ 4 := by
      calc
        -|c| * x ^ 2 ≤ -|c| * x ^ 4 := by nlinarith [abs_nonneg c]
        _ ≤ c * x ^ 4 := mul_le_mul_of_nonneg_right (neg_abs_le c) (by positivity)
    have hcoeff : r ≤ a + b * x ^ 2 + c * x ^ 4 := by
      nlinarith [sq_nonneg x]
    have hp_eq : p x = (a + b * x ^ 2 + c * x ^ 4) * x := by
      unfold p scalarQuintic; ring
    rw [hp_eq]
    exact mul_le_mul_of_nonneg_right hcoeff (le_of_lt hx)
  refine ⟨scalarQuintic_zero a b c, hasDerivAt_scalarQuintic_zero a b c, hε₀_pos, ?_, ?_, ?_⟩
  · intro x hx hx_le
    have hrx := hstep x hx hx_le
    exact ⟨hrx, by nlinarith⟩
  · intro ε k hε hbound
    exact iterate_exp_lower_bound hr1 hstep hε k hbound
  · intro ε hε
    exact iterate_finite_time_escape hr1 hstep hε

/-! ## Part (b): Explicit Instantiation 1 — Muon / Cubic Newton–Schulz `(3/2) x - (1/2) x³` -/

/-- Canonical cubic Newton–Schulz polar polynomial `p_NS(x) = (3/2) x - (1/2) x³`. -/
noncomputable def newtonSchulzPoly (x : ℝ) : ℝ :=
  scalarQuintic (3 / 2) (-(1 / 2)) 0 x

/-- **Theorem B3.3b (Newton–Schulz Zero-Repulsion Law):**
For `p_NS(x) = (3/2) x - (1/2) x³`:
1. `p_NS(0) = 0` and `HasDerivAt p_NS (3/2) 0` (`p_NS'(0) = 3/2 > 1`);
2. On the entire open unit interval `(0, 1)`, `x < p_NS(x) < 1`;
3. For any threshold `δ ∈ (0, 1)`, letting `r = (3 - δ²) / 2 > 1`, every `x ∈ (0, δ]` satisfies
   `r * x ≤ p_NS(x)`;
4. Explicitly at `δ = 1/2` (`r = 11/8 > 1`): `p_NS^[k](ε) ≥ (11/8)^k * ε` while iterates stay
   `≤ 1/2`, and every positive perturbation `ε > 0` escapes past `1/2` in finite steps. -/
theorem B3_3b_NewtonSchulzRepulsion :
    newtonSchulzPoly 0 = 0 ∧
    HasDerivAt newtonSchulzPoly (3 / 2) 0 ∧
    (∀ x : ℝ, 0 < x → x < 1 → x < newtonSchulzPoly x ∧ newtonSchulzPoly x < 1) ∧
    (∀ δ : ℝ, 0 < δ → δ < 1 →
      1 < (3 - δ ^ 2) / 2 ∧
      ∀ x : ℝ, 0 < x → x ≤ δ → ((3 - δ ^ 2) / 2) * x ≤ newtonSchulzPoly x) ∧
    (∀ (ε : ℝ) (k : ℕ), 0 < ε → (∀ j : ℕ, j < k → newtonSchulzPoly^[j] ε ≤ 1 / 2) →
      (11 / 8 : ℝ) ^ k * ε ≤ newtonSchulzPoly^[k] ε) ∧
    (∀ ε : ℝ, 0 < ε → ∃ k : ℕ, (1 / 2 : ℝ) < newtonSchulzPoly^[k] ε) := by
  have hstep_gen : ∀ δ : ℝ, 0 < δ → δ < 1 →
      1 < (3 - δ ^ 2) / 2 ∧
      ∀ x : ℝ, 0 < x → x ≤ δ → ((3 - δ ^ 2) / 2) * x ≤ newtonSchulzPoly x := by
    intro δ hδ0 hδ1
    constructor
    · nlinarith
    · intro x hx0 hxδ
      unfold newtonSchulzPoly scalarQuintic
      have hsq : x ^ 2 ≤ δ ^ 2 := sq_le_sq' (by linarith) hxδ
      nlinarith
  have hstep_half : ∀ x : ℝ, 0 < x → x ≤ 1 / 2 → (11 / 8 : ℝ) * x ≤ newtonSchulzPoly x := by
    intro x hx0 hx12
    have h := (hstep_gen (1 / 2) (by norm_num) (by norm_num)).2 x hx0 hx12
    norm_num at h
    exact h
  refine ⟨scalarQuintic_zero _ _ _, hasDerivAt_scalarQuintic_zero _ _ _, ?_, hstep_gen, ?_, ?_⟩
  · intro x hx0 hx1
    unfold newtonSchulzPoly scalarQuintic
    constructor
    · have h1 : 0 < x * (1 - x ^ 2) := mul_pos hx0 (by nlinarith)
      linarith
    · have h2 : 0 < (1 - x) ^ 2 * (x + 2) := mul_pos (sq_pos_of_pos (by linarith)) (by linarith)
      linarith
  · intro ε k hε hbound
    exact (iterate_exp_lower_bound (by norm_num : (1 : ℝ) < 11 / 8) hstep_half hε k hbound).2
  · intro ε hε
    exact iterate_finite_time_escape (by norm_num : (1 : ℝ) < 11 / 8) hstep_half hε

/-! ## Part (c): Explicit Instantiation 2 — Quintic Muon `3.4445 x - 4.7750 x³ + 2.0315 x⁵` -/

/-- Canonical Quintic Muon polynomial `p_Q(x) = 3.4445 x - 4.7750 x³ + 2.0315 x⁵`. -/
noncomputable def quinticMuonPoly (x : ℝ) : ℝ :=
  scalarQuintic (34445 / 10000) (-(47750 / 10000)) (20315 / 10000) x

/-- **Theorem B3.3c (Quintic Muon Zero-Repulsion & 6-Step BF16 Escape Law, `THM-B3` FP2):**
For Quintic Muon `p_Q(x) = 3.4445 x - 4.7750 x³ + 2.0315 x⁵`:
1. `p_Q(0) = 0` and `HasDerivAt p_Q (34445 / 10000) 0` (`p_Q'(0) = 3.4445 > 1`);
2. Global strict positivity: for EVERY `x > 0`, `0 < p_Q(x)` (quadratic discriminant `< 0`, so
   positive rounding noise NEVER returns to zero);
3. On `(0, 1/2]`, every step amplifies by at least `9 / 4 = 2.25 > 2`:
   `(9 / 4) * x ≤ p_Q(x)` and `p_Q^[k](ε) ≥ (9 / 4)^k * ε` while iterates stay `≤ 1/2`;
4. Every positive perturbation `ε > 0` escapes `> 1/2` in finite steps;
5. Explicitly for a single BF16 unit-roundoff perturbation `ε = 1 / 256` (`2⁻⁸`), escape past `1/2`
   is guaranteed within AT MOST `6` stages (`∃ j ≤ 6, 1/2 < p_Q^[j](1/256)`). -/
theorem B3_3c_QuinticMuonRepulsion :
    quinticMuonPoly 0 = 0 ∧
    HasDerivAt quinticMuonPoly (34445 / 10000) 0 ∧
    (∀ x : ℝ, 0 < x → 0 < quinticMuonPoly x) ∧
    (∀ x : ℝ, 0 < x → x ≤ 1 / 2 → (9 / 4 : ℝ) * x ≤ quinticMuonPoly x) ∧
    (∀ (ε : ℝ) (k : ℕ), 0 < ε → (∀ j : ℕ, j < k → quinticMuonPoly^[j] ε ≤ 1 / 2) →
      (9 / 4 : ℝ) ^ k * ε ≤ quinticMuonPoly^[k] ε) ∧
    (∀ ε : ℝ, 0 < ε → ∃ k : ℕ, (1 / 2 : ℝ) < quinticMuonPoly^[k] ε) ∧
    (∃ j : ℕ, j ≤ 6 ∧ (1 / 2 : ℝ) < quinticMuonPoly^[j] (1 / 256)) := by
  have hpos : ∀ x : ℝ, 0 < x → 0 < quinticMuonPoly x := by
    intro x hx
    unfold quinticMuonPoly scalarQuintic
    have hquad : 0 < (34445 / 10000 : ℝ) - (47750 / 10000) * x ^ 2 + (20315 / 10000) * (x ^ 2) ^ 2 := by
      have hsq : 0 ≤ (x ^ 2 - 47750 / 40630 : ℝ) ^ 2 := sq_nonneg _
      nlinarith
    have hfac : (34445 / 10000 : ℝ) * x + -(47750 / 10000) * x ^ 3 + (20315 / 10000) * x ^ 5 =
        x * ((34445 / 10000 : ℝ) - (47750 / 10000) * x ^ 2 + (20315 / 10000) * (x ^ 2) ^ 2) := by
      ring
    rw [hfac]
    exact mul_pos hx hquad
  have hstep : ∀ x : ℝ, 0 < x → x ≤ 1 / 2 → (9 / 4 : ℝ) * x ≤ quinticMuonPoly x := by
    intro x hx0 hx12
    unfold quinticMuonPoly scalarQuintic
    have hx2 : x ^ 2 ≤ 1 / 4 := by nlinarith
    have hx4 : 0 ≤ x ^ 4 := by positivity
    have hcoeff : (9 / 4 : ℝ) ≤ (34445 / 10000) - (47750 / 10000) * x ^ 2 +
        (20315 / 10000) * x ^ 4 := by
      nlinarith
    have hfac : (34445 / 10000 : ℝ) * x + -(47750 / 10000) * x ^ 3 + (20315 / 10000) * x ^ 5 =
        ((34445 / 10000 : ℝ) - (47750 / 10000) * x ^ 2 + (20315 / 10000) * x ^ 4) * x := by
      ring
    rw [hfac]
    exact mul_le_mul_of_nonneg_right hcoeff (le_of_lt hx0)
  refine ⟨scalarQuintic_zero _ _ _, hasDerivAt_scalarQuintic_zero _ _ _, hpos, hstep, ?_, ?_, ?_⟩
  · intro ε k hε hbound
    exact (iterate_exp_lower_bound (by norm_num : (1 : ℝ) < 9 / 4) hstep hε k hbound).2
  · intro ε hε
    exact iterate_finite_time_escape (by norm_num : (1 : ℝ) < 9 / 4) hstep hε
  · exact iterate_escape_within (by norm_num : (1 : ℝ) < 9 / 4) hstep
      (by norm_num : (0 : ℝ) < 1 / 256) (by norm_num : (1 / 2 : ℝ) < (9 / 4 : ℝ) ^ 6 * (1 / 256))

/-! ## Part (d): Matrix-Level Ambient Null-Space Repulsion vs Reduced-Coordinate `THM-B3` -/

lemma lift_transpose_mul_outer_null {m n k l p q : ℕ}
    (SU : OrthonormalSplit m k p) (SV : OrthonormalSplit n l q)
    (H : Matrix (Fin p) (Fin q) ℝ)
    {u0 : Fin m → ℝ} {v0 : Fin n → ℝ}
    (hu_perp : SU.Upᵀ.mulVec u0 = 0) :
    (lift SU SV H)ᵀ * outer u0 v0 = 0 := by
  unfold lift
  calc
    (SU.Up * H * SV.Upᵀ)ᵀ * outer u0 v0
        = (SV.Up * Hᵀ) * (SU.Upᵀ * outer u0 v0) := by
          simp [Matrix.transpose_mul, Matrix.transpose_transpose, Matrix.mul_assoc]
    _ = (SV.Up * Hᵀ) * outer (SU.Upᵀ.mulVec u0) v0 := by rw [mul_outer]
    _ = (SV.Up * Hᵀ) * outer 0 v0 := by rw [hu_perp]
    _ = 0 := by
          have h0 : outer (0 : Fin p → ℝ) v0 = 0 := by ext i j; simp [outer]
          rw [h0, Matrix.mul_zero]

lemma outer_transpose_mul_lift_null {m n k l p q : ℕ}
    (SU : OrthonormalSplit m k p) (SV : OrthonormalSplit n l q)
    (H : Matrix (Fin p) (Fin q) ℝ)
    {u0 : Fin m → ℝ} {v0 : Fin n → ℝ}
    (hu_perp : SU.Upᵀ.mulVec u0 = 0) :
    (outer u0 v0)ᵀ * lift SU SV H = 0 := by
  have h := congrArg Matrix.transpose (lift_transpose_mul_outer_null SU SV H (v0 := v0) hu_perp)
  simpa [Matrix.transpose_mul, Matrix.transpose_transpose, Matrix.transpose_zero] using h

lemma lift_mul_outer_null {m n k l p q : ℕ}
    (SU : OrthonormalSplit m k p) (SV : OrthonormalSplit n l q)
    (H : Matrix (Fin p) (Fin q) ℝ)
    {u0 : Fin n → ℝ} {v0 : Fin n → ℝ}
    (hu_perp : SV.Upᵀ.mulVec u0 = 0) :
    lift SU SV H * outer u0 v0 = 0 := by
  unfold lift
  calc
    (SU.Up * H * SV.Upᵀ) * outer u0 v0
        = (SU.Up * H) * (SV.Upᵀ * outer u0 v0) := Matrix.mul_assoc _ _ _
    _ = (SU.Up * H) * outer (SV.Upᵀ.mulVec u0) v0 := by rw [mul_outer]
    _ = (SU.Up * H) * outer 0 v0 := by rw [hu_perp]
    _ = 0 := by
          have h0 : outer (0 : Fin q → ℝ) v0 = 0 := by ext i j; simp [outer]
          rw [h0, Matrix.mul_zero]

lemma outer_mul_lift_gram_null {m n l q : ℕ}
    (SV : OrthonormalSplit n l q)
    (G : Matrix (Fin q) (Fin q) ℝ)
    {u0 : Fin m → ℝ} {v0 : Fin n → ℝ}
    (hv_perp : SV.Upᵀ.mulVec v0 = 0) :
    outer u0 v0 * (SV.Up * G * SV.Upᵀ) = 0 := by
  have h1 : outer u0 v0 * SV.Up = 0 := by
    rw [outer_mul, hv_perp]
    ext i j; simp [outer]
  calc
    outer u0 v0 * (SV.Up * G * SV.Upᵀ) = (outer u0 v0 * SV.Up) * G * SV.Upᵀ := by
      simp [Matrix.mul_assoc]
    _ = 0 := by rw [h1, Matrix.zero_mul, Matrix.zero_mul]

/-- Exact odd-monomial decoupling of `lift SU SV H + ε • outer u₀ v₀` when `u₀ ⊥ U_perp` and
`v₀ ⊥ V_perp` are unit null-space vectors. -/
lemma oddMonomial_lift_add_null_pert {m n k l p q : ℕ}
    (SU : OrthonormalSplit m k p) (SV : OrthonormalSplit n l q)
    (H : Matrix (Fin p) (Fin q) ℝ)
    {u0 : Fin m → ℝ} {v0 : Fin n → ℝ}
    (hu_unit : dotProduct u0 u0 = 1) (hv_unit : dotProduct v0 v0 = 1)
    (hu_perp : SU.Upᵀ.mulVec u0 = 0) (hv_perp : SV.Upᵀ.mulVec v0 = 0)
    (ε : ℝ) (j : ℕ) :
    oddMonomial j (lift SU SV H + ε • outer u0 v0) =
      lift SU SV (oddMonomial j H) + (ε ^ (2 * j + 1)) • outer u0 v0 := by
  set X := lift SU SV H
  set E := outer u0 v0
  have hGram : (X + ε • E)ᵀ * (X + ε • E) =
      SV.Up * (Hᵀ * H) * SV.Upᵀ + (ε ^ 2) • outer v0 v0 := by
    rw [Matrix.transpose_add, Matrix.transpose_smul, Matrix.add_mul, Matrix.mul_add, Matrix.mul_add,
      Matrix.mul_smul, Matrix.smul_mul, Matrix.smul_mul, Matrix.mul_smul]
    rw [lift_transpose_mul_lift, lift_transpose_mul_outer_null SU SV H hu_perp,
      outer_transpose_mul_lift_null SU SV H hu_perp]
    have hETE : Eᵀ * E = outer v0 v0 := by
      unfold E
      rw [outer_transpose, outer_mul_outer, hu_unit, one_smul]
    rw [hETE, smul_zero, add_zero, zero_add, smul_smul, sq]
  induction j with
  | zero =>
    simp [oddMonomial, X, E]
  | succ j ih =>
    unfold oddMonomial at ih ⊢
    rw [pow_succ, ← Matrix.mul_assoc, ih, hGram]
    rw [Matrix.add_mul, Matrix.mul_add, Matrix.mul_add, Matrix.mul_smul, Matrix.smul_mul,
      Matrix.smul_mul, Matrix.mul_smul]
    -- Cross terms vanish
    have hCross1 : lift SU SV (H * (Hᵀ * H) ^ j) * outer v0 v0 = 0 :=
      lift_mul_outer_null SU SV (H * (Hᵀ * H) ^ j) hv_perp
    have hCross2 : E * (SV.Up * (Hᵀ * H) * SV.Upᵀ) = 0 :=
      outer_mul_lift_gram_null SV (Hᵀ * H) hv_perp
    -- Main active term
    have hAct : lift SU SV (H * (Hᵀ * H) ^ j) * (SV.Up * (Hᵀ * H) * SV.Upᵀ) =
        lift SU SV (H * (Hᵀ * H) ^ (j + 1)) := by
      unfold lift
      rw [pow_succ]
      calc
        SU.Up * (H * (Hᵀ * H) ^ j) * SV.Upᵀ * (SV.Up * (Hᵀ * H) * SV.Upᵀ)
            = SU.Up * (H * (Hᵀ * H) ^ j) * (SV.Upᵀ * SV.Up) * (Hᵀ * H) * SV.Upᵀ := by
              simp [Matrix.mul_assoc]
        _ = SU.Up * (H * (Hᵀ * H) ^ j) * (1 : Matrix (Fin q) (Fin q) ℝ) * (Hᵀ * H) * SV.Upᵀ := by
              rw [SV.Up_orth]
        _ = SU.Up * (H * ((Hᵀ * H) ^ j * (Hᵀ * H))) * SV.Upᵀ := by simp [Matrix.mul_assoc]
    -- Main null term
    have hNull : E * outer v0 v0 = E := by
      rw [outer_mul_outer, hv_unit, one_smul]
    rw [hCross1, hCross2, hAct, hNull, smul_zero, smul_zero, add_zero, zero_add, smul_smul]
    congr 2
    ring

lemma quinticStage_lift_add_null_pert {m n k l p q : ℕ}
    (SU : OrthonormalSplit m k p) (SV : OrthonormalSplit n l q)
    (H : Matrix (Fin p) (Fin q) ℝ)
    {u0 : Fin m → ℝ} {v0 : Fin n → ℝ}
    (hu_unit : dotProduct u0 u0 = 1) (hv_unit : dotProduct v0 v0 = 1)
    (hu_perp : SU.Upᵀ.mulVec u0 = 0) (hv_perp : SV.Upᵀ.mulVec v0 = 0)
    (a b c ε : ℝ) :
    quinticStage a b c (lift SU SV H + ε • outer u0 v0) =
      lift SU SV (quinticStage a b c H) + (scalarQuintic a b c ε) • outer u0 v0 := by
  rw [quinticStage_eq_evalOddPoly, quinticStage_eq_evalOddPoly]
  unfold evalOddPoly
  rw [Fin.sum_univ_three, Fin.sum_univ_three]
  simp only [Matrix.cons_val_zero, Matrix.cons_val_one, Matrix.cons_val_two, Matrix.tail_cons,
    Matrix.head_cons, Fin.val_zero, Fin.val_one, Fin.val_two]
  rw [oddMonomial_lift_add_null_pert SU SV H hu_unit hv_unit hu_perp hv_perp ε 0,
      oddMonomial_lift_add_null_pert SU SV H hu_unit hv_unit hu_perp hv_perp ε 1,
      oddMonomial_lift_add_null_pert SU SV H hu_unit hv_unit hu_perp hv_perp ε 2]
  simp only [scalarQuintic, smul_add, smul_smul]
  unfold lift
  simp only [Matrix.mul_add, Matrix.add_mul, Matrix.mul_smul, Matrix.smul_mul]
  module

/-- **Theorem B3.3d (Matrix-Level Ambient Zero-Repulsion vs Reduced-Coordinate `THM-B3`):**
For any orthonormal splits `SU, SV`, any active reduced matrix `H`, any protected basis indices
`a_idx : Fin k`, `b_idx : Fin l`, let `u₀ = U_k e_{a_idx}`, `v₀ = V_k e_{b_idx}` (unit null-space
directions), and let `X₀ = lift SU SV H + ε • outer u₀ v₀` represent an ambient iterate with a
tiny null-space perturbation `ε > 0`.
Then for ANY quintic polar polynomial `(a, b, c)` with `a > 1` and ANY step count `T : ℕ`:
1. Exact decoupling at every stage `T`:
   `(quinticStage a b c)^[T] X₀ = lift SU SV ((quinticStage a b c)^[T] H) + (p^[T] ε) • outer u₀ v₀`;
2. Exact ambient null-space leakage norm:
   `frobNorm (U_kᵀ * ((quinticStage a b c)^[T] X₀) * V_k) = |p^[T] ε|`,
   which grows exponentially `≥ r^T * ε` while `≤ ε₀` and MUST escape `> ε₀` in finite steps;
3. By contrast, reduced-coordinate `THM-B3` (`lift SU SV ((quinticStage a b c)^[T] H)`) satisfies
   EXACT zero null-space leakage `IsSSTNulled SU.Uk SV.Uk _` and `frobNorm (U_kᵀ * X_red * V_k) = 0`
   for EVERY `T : ℕ`! -/
theorem B3_3d_MatrixAmbientZeroRepulsion {m n k l p q : ℕ}
    (SU : OrthonormalSplit m k p) (SV : OrthonormalSplit n l q)
    (a_idx : Fin k) (b_idx : Fin l)
    (H : Matrix (Fin p) (Fin q) ℝ)
    (a b c r : ℝ) (hr1 : 1 < r) (hra : r < a) :
    let u0 : Fin m → ℝ := SU.Uk.mulVec (Pi.single a_idx 1)
    let v0 : Fin n → ℝ := SV.Uk.mulVec (Pi.single b_idx 1)
    let p_sc := scalarQuintic a b c
    let F_amb := quinticStage (m := m) (n := n) a b c
    let F_red := quinticStage (m := p) (n := q) a b c
    let ε₀ := min 1 (Real.sqrt ((a - r) / (|b| + |c| + 1)))
    (∀ (ε : ℝ) (T : ℕ),
      F_amb^[T] (lift SU SV H + ε • outer u0 v0) =
        lift SU SV (F_red^[T] H) + (p_sc^[T] ε) • outer u0 v0) ∧
    (∀ (ε : ℝ) (T : ℕ),
      frobNorm (SU.Ukᵀ * (F_amb^[T] (lift SU SV H + ε • outer u0 v0)) * SV.Uk) = |p_sc^[T] ε|) ∧
    (∀ (ε : ℝ) (T : ℕ), 0 < ε → (∀ j : ℕ, j < T → p_sc^[j] ε ≤ ε₀) →
      r ^ T * ε ≤ frobNorm (SU.Ukᵀ * (F_amb^[T] (lift SU SV H + ε • outer u0 v0)) * SV.Uk)) ∧
    (∀ ε : ℝ, 0 < ε → ∃ T : ℕ,
      ε₀ < frobNorm (SU.Ukᵀ * (F_amb^[T] (lift SU SV H + ε • outer u0 v0)) * SV.Uk)) ∧
    (∀ T : ℕ,
      IsSSTNulled SU.Uk SV.Uk (lift SU SV (F_red^[T] H)) ∧
      frobNorm (SU.Ukᵀ * lift SU SV (F_red^[T] H) * SV.Uk) = 0) := by
  intro u0 v0 p_sc F_amb F_red ε₀
  have hu_unit : dotProduct u0 u0 = 1 := by
    calc
      dotProduct u0 u0 = dotProduct (Pi.single a_idx (1 : ℝ)) (SU.Ukᵀ.mulVec u0) :=
        dotProduct_mulVec_left SU.Uk _ _
      _ = dotProduct (Pi.single a_idx (1 : ℝ)) ((SU.Ukᵀ * SU.Uk).mulVec (Pi.single a_idx 1)) := by
        dsimp only [u0]; rw [Matrix.mulVec_mulVec]
      _ = dotProduct (Pi.single a_idx (1 : ℝ)) (Pi.single a_idx 1) := by rw [SU.Uk_orth]; simp
      _ = 1 := by simp [dotProduct, Pi.single_apply]
  have hv_unit : dotProduct v0 v0 = 1 := by
    calc
      dotProduct v0 v0 = dotProduct (Pi.single b_idx (1 : ℝ)) (SV.Ukᵀ.mulVec v0) :=
        dotProduct_mulVec_left SV.Uk _ _
      _ = dotProduct (Pi.single b_idx (1 : ℝ)) ((SV.Ukᵀ * SV.Uk).mulVec (Pi.single b_idx 1)) := by
        dsimp only [v0]; rw [Matrix.mulVec_mulVec]
      _ = dotProduct (Pi.single b_idx (1 : ℝ)) (Pi.single b_idx 1) := by rw [SV.Uk_orth]; simp
      _ = 1 := by simp [dotProduct, Pi.single_apply]
  have hu_perp : SU.Upᵀ.mulVec u0 = 0 := by
    dsimp only [u0]; rw [Matrix.mulVec_mulVec, SU.Up_Uk_orth, Matrix.zero_mulVec]
  have hv_perp : SV.Upᵀ.mulVec v0 = 0 := by
    dsimp only [v0]; rw [Matrix.mulVec_mulVec, SV.Up_Uk_orth, Matrix.zero_mulVec]
  have hUk_u0 : SU.Ukᵀ.mulVec u0 = Pi.single a_idx 1 := by
    dsimp only [u0]; rw [Matrix.mulVec_mulVec, SU.Uk_orth, Matrix.one_mulVec]
  have hVk_v0 : SV.Ukᵀ.mulVec v0 = Pi.single b_idx 1 := by
    dsimp only [v0]; rw [Matrix.mulVec_mulVec, SV.Uk_orth, Matrix.one_mulVec]
  have hDec : ∀ (ε : ℝ) (T : ℕ),
      F_amb^[T] (lift SU SV H + ε • outer u0 v0) =
        lift SU SV (F_red^[T] H) + (p_sc^[T] ε) • outer u0 v0 := by
    intro ε T
    induction T with
    | zero => simp
    | succ T ih =>
      rw [Function.iterate_succ_apply', Function.iterate_succ_apply',
          Function.iterate_succ_apply', ih]
      exact quinticStage_lift_add_null_pert SU SV (F_red^[T] H)
        hu_unit hv_unit hu_perp hv_perp a b c (p_sc^[T] ε)
  have hLeak : ∀ (ε : ℝ) (T : ℕ),
      frobNorm (SU.Ukᵀ * (F_amb^[T] (lift SU SV H + ε • outer u0 v0)) * SV.Uk) = |p_sc^[T] ε| := by
    intro ε T
    rw [hDec ε T]
    have hL0 : SU.Ukᵀ * lift SU SV (F_red^[T] H) = 0 := (lift_isSSTNulled SU SV _).1
    have hProjE : SU.Ukᵀ * (lift SU SV (F_red^[T] H) + (p_sc^[T] ε) • outer u0 v0) * SV.Uk =
        (p_sc^[T] ε) • outer (Pi.single a_idx (1 : ℝ)) (Pi.single b_idx 1) := by
      rw [Matrix.mul_add, hL0, zero_add, Matrix.mul_smul, Matrix.smul_mul, mul_outer, hUk_u0,
        outer_mul, hVk_v0]
    rw [hProjE]
    unfold frobNorm
    rw [frobNormSq_smul, frobNormSq_outer]
    have h1 : dotProduct (Pi.single a_idx (1 : ℝ)) (Pi.single a_idx 1) = 1 := by
      simp [dotProduct, Pi.single_apply]
    have h2 : dotProduct (Pi.single b_idx (1 : ℝ)) (Pi.single b_idx 1) = 1 := by
      simp [dotProduct, Pi.single_apply]
    rw [h1, h2, mul_one, mul_one, Real.sqrt_sq_eq_abs]
  have hGen := B3_3a_GeneralZeroRepulsion a b c r hr1 hra
  refine ⟨hDec, hLeak, ?_, ?_, ?_⟩
  · intro ε T hε hbound
    rw [hLeak ε T]
    have hT := hGen.2.2.2.2.1 ε T hε hbound
    rw [abs_of_pos hT.1]
    exact hT.2
  · intro ε hε
    obtain ⟨T, hT⟩ := hGen.2.2.2.2.2 ε hε
    refine ⟨T, ?_⟩
    rw [hLeak ε T]
    exact lt_of_lt_of_le hT (le_abs_self _)
  · intro T
    have hNull := lift_isSSTNulled SU SV (F_red^[T] H)
    refine ⟨hNull, ?_⟩
    rw [hNull.1, Matrix.zero_mul, (frobNorm_eq_zero _).mpr rfl]

end Wave5THMB3
