import HaloUnified.Wave5.THME2.Core
import Mathlib.Data.Nat.Choose.Basic
import Mathlib.Data.Nat.Choose.Sum
import Mathlib.Algebra.BigOperators.Ring.Finset
import Mathlib.Order.Filter.Tendsto

open scoped BigOperators Topology

namespace Wave5THME2

/-! # Module E2.1: Inclusive Subtree-Mean Weight Bias vs LOO Exclusive Unbiasedness

Formalizes `THM-E2` Part A §4–§5 (Theorems 2 & 3) and `KILL-E2-inclusive-subtree-td.md`:
1. Exact closed-form inclusive subtree-mean attenuation weight
   `w_G(π) = 1 - (1 - (1 - π)^G) / (G * π)`, its cancellation-free Horner representation,
   strict attenuation `w_G(π) ≤ 1 - 1/G < 1`, strict monotonicity in `π`, and vanishing
   `w_G(π) → 0` as `π → 0⁺`.
2. Exact Bessel factorization `R_g - b_incl = (1 - 1/N_h)(R_g - b_LOO)` and exact `G`-sample
   i.i.d. stratum expectation `E[(R_g - b_incl) S_g | h] = w_G(π) ∇J_h`.
3. Exact unbiasedness (weight `= 1`) of the LOO exclusive subtree baseline (with arbitrary
   `τ_{-g}`-measurable fallback when `N_h = 1`).
4. Concrete shared-parameter counterexample (`KILL-E2-inclusive-subtree-td.md`) showing
   `⟨E[g_incl], ∇J⟩ = -578259 / 640000000 < 0` (exact anti-parallel descent!). -/

/-! ### 1. Exact Closed-Form Attenuation Weight `w_G(π)` and Its Analytic Properties -/

/-- Exact inclusive subtree-mean attenuation weight `w_G(π) = 1 - (1 - (1 - π)^G) / (G * π)`. -/
noncomputable def wG (G : ℕ) (π : ℝ) : ℝ :=
  1 - (1 - (1 - π) ^ G) / ((G : ℝ) * π)

/-- Geometric sum identity: `1 - (1 - π)^G = π * ∑_{k < G} (1 - π)^k`. -/
lemma one_sub_pow_eq_mul_geom_sum (G : ℕ) (π : ℝ) :
    1 - (1 - π) ^ G = π * ∑ k ∈ Finset.range G, (1 - π) ^ k := by
  induction G with
  | zero => simp
  | succ n ih =>
      rw [Finset.sum_range_succ, mul_add, ← ih, pow_succ]
      ring

/-- Representation of `w_G(π)` as average of `1 - (1 - π)^k` over `k < G`. -/
theorem wG_eq_geom_sum {G : ℕ} (hG : 1 ≤ G) {π : ℝ} (hπ : π ≠ 0) :
    wG G π = (1 / (G : ℝ)) * ∑ k ∈ Finset.range G, (1 - (1 - π) ^ k) := by
  have hGne : (G : ℝ) ≠ 0 := by positivity
  unfold wG
  rw [one_sub_pow_eq_mul_geom_sum G π]
  have hdiv : (π * ∑ k ∈ Finset.range G, (1 - π) ^ k) / ((G : ℝ) * π) =
      (1 / (G : ℝ)) * ∑ k ∈ Finset.range G, (1 - π) ^ k := by
    field_simp [hGne, hπ]
  rw [hdiv, Finset.sum_sub_distrib, Finset.sum_const, Finset.card_range, nsmul_eq_mul, mul_one]
  field_simp [hGne]

/-- Cancellation-free Horner / polynomial representation (`THM-E2` Theorem 2(2)):
`w_G(π) = (π / G) * ∑_{i=0}^{G-2} (G - 1 - i) (1 - π)^i`. -/
theorem wG_eq_horner_sum {G : ℕ} (hG : 1 ≤ G) {π : ℝ} (hπ : π ≠ 0) :
    wG G π = (π / (G : ℝ)) *
      ∑ i ∈ Finset.range (G - 1), ((G - 1 - i : ℕ) : ℝ) * (1 - π) ^ i := by
  have haux : ∀ n : ℕ, ∑ k ∈ Finset.range (n + 1), (1 - (1 - π) ^ k) =
      π * ∑ i ∈ Finset.range n, ((n - i : ℕ) : ℝ) * (1 - π) ^ i := by
    intro n
    induction n with
    | zero => simp
    | succ m ih =>
        rw [Finset.sum_range_succ, ih, one_sub_pow_eq_mul_geom_sum (m + 1) π, ← mul_add]
        congr 1
        rw [Finset.sum_range_succ (fun i => ((m + 1 - i : ℕ) : ℝ) * (1 - π) ^ i)]
        rw [Finset.sum_range_succ (fun i => (1 - π) ^ i)]
        have hstep :
            (∑ i ∈ Finset.range m, ((m - i : ℕ) : ℝ) * (1 - π) ^ i) +
              (∑ i ∈ Finset.range m, (1 - π) ^ i) =
            ∑ i ∈ Finset.range m, ((m + 1 - i : ℕ) : ℝ) * (1 - π) ^ i := by
          rw [← Finset.sum_add_distrib]
          refine Finset.sum_congr rfl fun i hi => ?_
          have him : i < m := Finset.mem_range.mp hi
          have hcast : ((m + 1 - i : ℕ) : ℝ) = ((m - i : ℕ) : ℝ) + 1 := by
            have hnat : m + 1 - i = (m - i) + 1 := by omega
            rw [hnat, Nat.cast_add, Nat.cast_one]
          rw [hcast]
          ring
        have hlast : ((m + 1 - m : ℕ) : ℝ) * (1 - π) ^ m = (1 - π) ^ m := by
          have : m + 1 - m = 1 := by omega
          rw [this]; simp
        rw [hlast]
        linarith
  obtain ⟨m, rfl⟩ := Nat.exists_eq_succ_of_ne_zero (by omega : G ≠ 0)
  rw [wG_eq_geom_sum (by omega) hπ, haux m]
  have hm : m.succ - 1 = m := by omega
  rw [hm]
  ring

/-- Root value: `w_G(1) = 1 - 1 / G`. -/
theorem wG_one {G : ℕ} (hG : 1 ≤ G) : wG G 1 = 1 - 1 / (G : ℝ) := by
  have hGne : (G : ℝ) ≠ 0 := by positivity
  unfold wG
  have h0 : ((1 : ℝ) - 1) ^ G = 0 := by
    rw [sub_self, zero_pow (by omega)]
  rw [h0, sub_zero, mul_one]

/-- Nonnegativity on `(0, 1]`. -/
theorem wG_nonneg {G : ℕ} (hG : 1 ≤ G) {π : ℝ} (hπ0 : 0 < π) (hπ1 : π ≤ 1) :
    0 ≤ wG G π := by
  rw [wG_eq_horner_sum hG (ne_of_gt hπ0)]
  apply mul_nonneg (by positivity)
  refine Finset.sum_nonneg fun i _ => ?_
  have h1m : 0 ≤ 1 - π := by linarith
  positivity

/-- Strict positivity on `(0, 1]` for `G ≥ 2`. -/
theorem wG_pos {G : ℕ} (hG : 2 ≤ G) {π : ℝ} (hπ0 : 0 < π) (hπ1 : π ≤ 1) :
    0 < wG G π := by
  rw [wG_eq_horner_sum (by omega) (ne_of_gt hπ0)]
  apply mul_pos (by positivity)
  have h0mem : (0 : ℕ) ∈ Finset.range (G - 1) := Finset.mem_range.mpr (by omega)
  have hnonneg : ∀ i ∈ Finset.range (G - 1),
      0 ≤ ((G - 1 - i : ℕ) : ℝ) * (1 - π) ^ i := by
    intro i _
    have h1m : 0 ≤ 1 - π := by linarith
    positivity
  have h0pos : 0 < ((G - 1 - 0 : ℕ) : ℝ) * (1 - π) ^ 0 := by
    simp only [Nat.sub_zero, pow_zero, mul_one]
    have : (1 : ℕ) ≤ G - 1 := by omega
    positivity
  exact Finset.sum_pos' hnonneg ⟨0, h0mem, h0pos⟩

/-- Upper bound by the root value `w_G(π) ≤ 1 - 1 / G`. -/
theorem wG_le_root {G : ℕ} (hG : 1 ≤ G) {π : ℝ} (hπ0 : 0 < π) (hπ1 : π ≤ 1) :
    wG G π ≤ 1 - 1 / (G : ℝ) := by
  rw [wG_eq_geom_sum hG (ne_of_gt hπ0)]
  have h1m : 0 ≤ 1 - π := by linarith
  have hsum : ∑ k ∈ Finset.range G, (1 - (1 - π) ^ k) ≤ (G : ℝ) - 1 := by
    obtain ⟨m, rfl⟩ := Nat.exists_eq_succ_of_ne_zero (by omega : G ≠ 0)
    rw [Finset.sum_range_succ']
    simp only [pow_zero, sub_self, add_zero]
    have hle : ∑ k ∈ Finset.range m, (1 - (1 - π) ^ (k + 1)) ≤ ∑ _k ∈ Finset.range m, (1 : ℝ) := by
      refine Finset.sum_le_sum fun k _ => ?_
      have : 0 ≤ (1 - π) ^ (k + 1) := pow_nonneg h1m _
      linarith
    rw [Finset.sum_const, Finset.card_range, nsmul_eq_mul, mul_one] at hle
    push_cast
    linarith
  have hGpos : (0 : ℝ) < (G : ℝ) := by positivity
  calc (1 / (G : ℝ)) * ∑ k ∈ Finset.range G, (1 - (1 - π) ^ k)
      ≤ (1 / (G : ℝ)) * ((G : ℝ) - 1) := by gcongr
    _ = 1 - 1 / (G : ℝ) := by field_simp [ne_of_gt hGpos]

/-- Strict attenuation: `w_G(π) < 1` for EVERY `G ≥ 1` and EVERY `π ∈ (0, 1]`. -/
theorem wG_lt_one {G : ℕ} (hG : 1 ≤ G) {π : ℝ} (hπ0 : 0 < π) (hπ1 : π ≤ 1) :
    wG G π < 1 := by
  have hle := wG_le_root hG hπ0 hπ1
  have hpos : (0 : ℝ) < 1 / (G : ℝ) := by positivity
  linarith

/-- Strict monotonicity of `w_G(π)` on `(0, 1]` for `G ≥ 2`: rarer/deeper nodes receive
strictly smaller weight than shallower nodes. -/
theorem wG_strictMono {G : ℕ} (hG : 2 ≤ G) {π₁ π₂ : ℝ}
    (h0 : 0 < π₁) (h12 : π₁ < π₂) (h2 : π₂ ≤ 1) :
    wG G π₁ < wG G π₂ := by
  rw [wG_eq_geom_sum (by omega) (ne_of_gt h0),
    wG_eq_geom_sum (by omega) (ne_of_gt (lt_trans h0 h12))]
  have hGpos : (0 : ℝ) < 1 / (G : ℝ) := by positivity
  apply mul_lt_mul_of_pos_left _ hGpos
  refine Finset.sum_lt_sum (fun k _ => ?_) ⟨1, Finset.mem_range.mpr (by omega), ?_⟩
  · have hlt : 1 - π₂ ≤ 1 - π₁ := by linarith
    have hnn : 0 ≤ 1 - π₂ := by linarith
    have hpow : (1 - π₂) ^ k ≤ (1 - π₁) ^ k := pow_le_pow_left₀ hnn hlt k
    linarith
  · simp only [pow_one]
    linarith

/-- Linear upper bound `w_G(π) ≤ ((G - 1) / 2) * π` for `π ∈ (0, 1]`. -/
theorem wG_le_linear {G : ℕ} (hG : 1 ≤ G) {π : ℝ} (hπ0 : 0 < π) (hπ1 : π ≤ 1) :
    wG G π ≤ (((G : ℝ) - 1) / 2) * π := by
  rw [wG_eq_horner_sum hG (ne_of_gt hπ0)]
  have h1m0 : 0 ≤ 1 - π := by linarith
  have h1m1 : 1 - π ≤ 1 := by linarith
  have hsum_le : ∑ i ∈ Finset.range (G - 1), ((G - 1 - i : ℕ) : ℝ) * (1 - π) ^ i ≤
      ∑ i ∈ Finset.range (G - 1), ((G - 1 - i : ℕ) : ℝ) := by
    refine Finset.sum_le_sum fun i _ => ?_
    have hpow : (1 - π) ^ i ≤ 1 := pow_le_one₀ h1m0 h1m1
    have hcoeff : (0 : ℝ) ≤ ((G - 1 - i : ℕ) : ℝ) := by positivity
    nlinarith
  have htri : ∀ m : ℕ, ∑ i ∈ Finset.range m, ((m - i : ℕ) : ℝ) = (m : ℝ) * ((m : ℝ) + 1) / 2 := by
    intro m
    induction m with
    | zero => simp
    | succ k ih =>
        rw [Finset.sum_range_succ']
        have hsub : ∀ i ∈ Finset.range k, ((k + 1 - (i + 1) : ℕ) : ℝ) = ((k - i : ℕ) : ℝ) := by
          intro i _; congr 1; omega
        rw [Finset.sum_congr rfl hsub, ih]
        simp only [Nat.sub_zero, Nat.cast_add, Nat.cast_one]
        ring
  have hGne : (G : ℝ) ≠ 0 := by positivity
  have hcast : ((G - 1 : ℕ) : ℝ) = (G : ℝ) - 1 := Nat.cast_sub hG
  calc (π / (G : ℝ)) * ∑ i ∈ Finset.range (G - 1), ((G - 1 - i : ℕ) : ℝ) * (1 - π) ^ i
      ≤ (π / (G : ℝ)) * ∑ i ∈ Finset.range (G - 1), ((G - 1 - i : ℕ) : ℝ) := by
          exact mul_le_mul_of_nonneg_left hsum_le (by positivity)
    _ = (π / (G : ℝ)) * (((G - 1 : ℕ) : ℝ) * (((G - 1 : ℕ) : ℝ) + 1) / 2) := by
          rw [htri (G - 1)]
    _ = (((G : ℝ) - 1) / 2) * π := by
          rw [hcast]
          field_simp [hGne]
          ring

/-- Vanishing limit: `w_G(π) → 0` as `π → 0⁺` (rare/deep branches are crushed to zero weight). -/
theorem wG_tendsto_zero {G : ℕ} (hG : 1 ≤ G) :
    Filter.Tendsto (wG G) (nhdsWithin 0 (Set.Ioi 0)) (nhds 0) := by
  have hlow : Filter.Tendsto (fun _ : ℝ => (0 : ℝ)) (nhdsWithin 0 (Set.Ioi 0)) (nhds 0) :=
    tendsto_const_nhds
  have hhigh : Filter.Tendsto (fun π : ℝ => (((G : ℝ) - 1) / 2) * π)
      (nhdsWithin 0 (Set.Ioi 0)) (nhds 0) := by
    have hc : Continuous (fun π : ℝ => (((G : ℝ) - 1) / 2) * π) :=
      continuous_const.mul continuous_id
    simpa using (hc.tendsto (0 : ℝ)).mono_left nhdsWithin_le_nhds
  have hev : ∀ᶠ π in nhdsWithin (0 : ℝ) (Set.Ioi 0), π ∈ Set.Ioo (0 : ℝ) 1 := by
    have hlt : ∀ᶠ π in nhds (0 : ℝ), π < (1 : ℝ) :=
      IsOpen.eventually_mem isOpen_Iio (by norm_num : (0 : ℝ) < 1)
    filter_upwards [self_mem_nhdsWithin, nhdsWithin_le_nhds hlt] with π hpos hlt1
    exact ⟨hpos, hlt1⟩
  refine tendsto_of_tendsto_of_tendsto_of_le_of_le' hlow hhigh ?_ ?_
  · filter_upwards [hev] with π ⟨h0, h1⟩
    exact wG_nonneg hG h0 (le_of_lt h1)
  · filter_upwards [hev] with π ⟨h0, h1⟩
    exact wG_le_linear hG h0 (le_of_lt h1)

/-! ### 2. Binomial Inverse-Count Identity and Exact Distribution of Subtree Counts -/

/-- Exact binomial expectation `E[1 / (1 + B)] = (1 - (1 - π)^G) / (G * π)` for
`B ~ Bin(G - 1, π)`. -/
lemma binomial_inv_count_expectation {G : ℕ} (hG : 1 ≤ G) {π : ℝ} (hπ : π ≠ 0) :
    ∑ k ∈ Finset.range G,
      ((Nat.choose (G - 1) k : ℝ) * π ^ k * (1 - π) ^ (G - 1 - k)) * (1 / ((k : ℝ) + 1)) =
    (1 - (1 - π) ^ G) / ((G : ℝ) * π) := by
  obtain ⟨m, rfl⟩ := Nat.exists_eq_succ_of_ne_zero (by omega : G ≠ 0)
  have hm1 : ((m + 1 : ℕ) : ℝ) ≠ 0 := by positivity
  -- Multiply both sides by (m + 1) * π
  suffices hmul : ((m + 1 : ℕ) : ℝ) * π *
      ∑ k ∈ Finset.range (m + 1),
        ((Nat.choose m k : ℝ) * π ^ k * (1 - π) ^ (m - k)) * (1 / ((k : ℝ) + 1)) =
      1 - (1 - π) ^ (m + 1) by
    have hden : ((m + 1 : ℕ) : ℝ) * π ≠ 0 := mul_ne_zero hm1 hπ
    rw [eq_div_iff hden]
    simpa [mul_comm] using hmul
  rw [Finset.mul_sum]
  have hterm : ∀ k ∈ Finset.range (m + 1),
      ((m + 1 : ℕ) : ℝ) * π *
        (((Nat.choose m k : ℝ) * π ^ k * (1 - π) ^ (m - k)) * (1 / ((k : ℝ) + 1))) =
      (Nat.choose (m + 1) (k + 1) : ℝ) * π ^ (k + 1) * (1 - π) ^ (m + 1 - (k + 1)) := by
    intro k _
    have hk1 : ((k : ℝ) + 1) ≠ 0 := by positivity
    have hchoose_nat : (k + 1) * Nat.choose (m + 1) (k + 1) = (m + 1) * Nat.choose m k := by
      have h := Nat.add_one_mul_choose_eq m k
      linarith
    have hchoose : (((k : ℝ) + 1) * (Nat.choose (m + 1) (k + 1) : ℝ)) =
        ((m + 1 : ℕ) : ℝ) * (Nat.choose m k : ℝ) := by
      exact_mod_cast hchoose_nat
    have hpow : π * π ^ k = π ^ (k + 1) := by rw [pow_succ']
    have hsub : m + 1 - (k + 1) = m - k := by omega
    rw [hsub]
    field_simp [hk1]
    rw [← hpow]
    linear_combination (π ^ (k + 1) * (1 - π) ^ (m - k)) * hchoose.symm
  rw [Finset.sum_congr rfl hterm]
  have hbinom : (π + (1 - π)) ^ (m + 1) =
      ∑ j ∈ Finset.range (m + 2),
        π ^ j * (1 - π) ^ (m + 1 - j) * (Nat.choose (m + 1) j : ℝ) :=
    add_pow π (1 - π) (m + 1)
  rw [add_sub_cancel, one_pow, Finset.sum_range_succ'] at hbinom
  simp only [pow_zero, one_mul, Nat.sub_zero, Nat.choose_zero_right, Nat.cast_one, mul_one] at hbinom
  have hreord : ∑ k ∈ Finset.range (m + 1),
        (Nat.choose (m + 1) (k + 1) : ℝ) * π ^ (k + 1) * (1 - π) ^ (m + 1 - (k + 1)) =
      ∑ k ∈ Finset.range (m + 1),
        π ^ (k + 1) * (1 - π) ^ (m + 1 - (k + 1)) * (Nat.choose (m + 1) (k + 1) : ℝ) :=
    Finset.sum_congr rfl fun k _ => by ring
  rw [hreord]
  linarith

/-- Exact binomial law for the count of hits in a stratum `inH` among `n` i.i.d. draws. -/
lemma expected_fn_of_count_fin {Ω : Type*} [Fintype Ω] (n : ℕ)
    (q : Ω → ℝ) (hq : ∑ ω : Ω, q ω = 1)
    (inH : Ω → Prop) [DecidablePred inH] (f : ℕ → ℝ) :
    ∑ τ : Fin n → Ω, (∏ j : Fin n, q (τ j)) *
      f (Finset.univ.filter (fun j : Fin n => inH (τ j))).card =
    ∑ k ∈ Finset.range (n + 1),
      ((Nat.choose n k : ℝ) * (∑ ω ∈ Finset.univ.filter inH, q ω) ^ k *
        (1 - ∑ ω ∈ Finset.univ.filter inH, q ω) ^ (n - k)) * f k := by
  set π : ℝ := ∑ ω ∈ Finset.univ.filter inH, q ω
  have hcomp : ∑ ω ∈ Finset.univ.filter (fun ω => ¬ inH ω), q ω = 1 - π := by
    have hsplit := Finset.sum_filter_add_sum_filter_not Finset.univ inH q
    linarith
  induction n generalizing f with
  | zero =>
      have huniv : (Finset.univ : Finset (Fin 0 → Ω)) = {Fin.elim0} := by
        ext τ; simp only [Finset.mem_univ, Finset.mem_singleton, true_iff]
        ext i; exact Fin.elim0 i
      rw [huniv]
      simp
  | succ m ih =>
      -- Split `Fin (m + 1) → Ω` as `Ω × (Fin m → Ω)` via `Fin.consEquiv`
      let e := Fin.consEquiv (fun _ : Fin (m + 1) => Ω)
      have hsplit_sum :
          ∑ τ : Fin (m + 1) → Ω, (∏ j : Fin (m + 1), q (τ j)) *
            f (Finset.univ.filter (fun j : Fin (m + 1) => inH (τ j))).card =
          ∑ ω : Ω, ∑ τ' : Fin m → Ω,
            (q ω * ∏ j : Fin m, q (τ' j)) *
              f (Finset.univ.filter (fun j : Fin (m + 1) => inH (e (ω, τ') j))).card := by
        rw [← Fintype.sum_prod_type']
        refine Fintype.sum_equiv e.symm _ _ fun τ => ?_
        have hcons' : e (e.symm τ) = τ := e.apply_symm_apply τ
        change (∏ j : Fin (m + 1), q (τ j)) *
            f (Finset.univ.filter (fun j : Fin (m + 1) => inH (τ j))).card =
          (q (τ 0) * ∏ j : Fin m, q (Fin.tail τ j)) *
            f (Finset.univ.filter (fun j : Fin (m + 1) => inH (e (e.symm τ) j))).card
        rw [hcons', Fin.prod_univ_succ]
        rfl
      have hcard_cons : ∀ (ω : Ω) (τ' : Fin m → Ω),
          (Finset.univ.filter (fun j : Fin (m + 1) => inH (e (ω, τ') j))).card =
          (if inH ω then 1 else 0) +
            (Finset.univ.filter (fun j : Fin m => inH (τ' j))).card := by
        intro ω τ'
        have hbi : (Finset.univ.filter (fun j : Fin m => inH (τ' j))).card =
            ((Finset.univ.filter (fun j : Fin (m + 1) => inH (e (ω, τ') j))).erase 0).card := by
          refine Finset.card_bij (fun j _ => j.succ) ?_ ?_ ?_
          · intro j hj
            simp only [Finset.mem_erase, Finset.mem_filter, Finset.mem_univ, true_and] at hj ⊢
            exact ⟨Fin.succ_ne_zero j, by simpa [e] using hj⟩
          · intro a₁ _ a₂ _ h; exact Fin.succ_injective _ h
          · intro b hb
            simp only [Finset.mem_erase, Finset.mem_filter, Finset.mem_univ, true_and] at hb
            obtain ⟨j, rfl⟩ := Fin.exists_succ_eq.mpr hb.1
            exact ⟨j, Finset.mem_filter.mpr ⟨Finset.mem_univ _, by simpa [e] using hb.2⟩, rfl⟩
        rw [hbi]
        by_cases hω : inH ω
        · have h0mem : (0 : Fin (m + 1)) ∈
              Finset.univ.filter (fun j : Fin (m + 1) => inH (e (ω, τ') j)) := by
            refine Finset.mem_filter.mpr ⟨Finset.mem_univ _, ?_⟩
            simpa [e] using hω
          simp only [hω, ↓reduceIte]
          have h1 := Finset.card_erase_add_one h0mem
          omega
        · have h0not : (0 : Fin (m + 1)) ∉
              Finset.univ.filter (fun j : Fin (m + 1) => inH (e (ω, τ') j)) := by
            intro hm
            exact hω (by simpa [e] using (Finset.mem_filter.mp hm).2)
          simp only [hω, ↓reduceIte, zero_add]
          rw [Finset.erase_eq_of_notMem h0not]
      rw [hsplit_sum]
      -- Split outer sum over `inH ω` and `¬ inH ω`
      rw [← Finset.sum_filter_add_sum_filter_not Finset.univ inH]
      have hpart1 : ∑ ω ∈ Finset.univ.filter inH, ∑ τ' : Fin m → Ω,
            (q ω * ∏ j : Fin m, q (τ' j)) *
              f (Finset.univ.filter (fun j : Fin (m + 1) => inH (e (ω, τ') j))).card =
          π * ∑ k ∈ Finset.range (m + 1),
            ((Nat.choose m k : ℝ) * π ^ k * (1 - π) ^ (m - k)) * f (k + 1) := by
        calc ∑ ω ∈ Finset.univ.filter inH, ∑ τ' : Fin m → Ω,
              (q ω * ∏ j : Fin m, q (τ' j)) *
                f (Finset.univ.filter (fun j : Fin (m + 1) => inH (e (ω, τ') j))).card
            = ∑ ω ∈ Finset.univ.filter inH, q ω * ∑ τ' : Fin m → Ω,
                (∏ j : Fin m, q (τ' j)) *
                  f ((Finset.univ.filter (fun j : Fin m => inH (τ' j))).card + 1) := by
                refine Finset.sum_congr rfl fun ω hω => ?_
                have hω' : inH ω := (Finset.mem_filter.mp hω).2
                rw [Finset.mul_sum]
                refine Finset.sum_congr rfl fun τ' _ => ?_
                rw [hcard_cons ω τ']
                simp only [hω', ↓reduceIte]
                rw [add_comm, mul_assoc]
          _ = (∑ ω ∈ Finset.univ.filter inH, q ω) * ∑ τ' : Fin m → Ω,
                (∏ j : Fin m, q (τ' j)) *
                  f ((Finset.univ.filter (fun j : Fin m => inH (τ' j))).card + 1) := by
                rw [← Finset.sum_mul]
          _ = π * ∑ k ∈ Finset.range (m + 1),
                ((Nat.choose m k : ℝ) * π ^ k * (1 - π) ^ (m - k)) * f (k + 1) := by
                rw [ih (fun k => f (k + 1))]
      have hpart2 : ∑ ω ∈ Finset.univ.filter (fun ω => ¬ inH ω), ∑ τ' : Fin m → Ω,
            (q ω * ∏ j : Fin m, q (τ' j)) *
              f (Finset.univ.filter (fun j : Fin (m + 1) => inH (e (ω, τ') j))).card =
          (1 - π) * ∑ k ∈ Finset.range (m + 1),
            ((Nat.choose m k : ℝ) * π ^ k * (1 - π) ^ (m - k)) * f k := by
        calc ∑ ω ∈ Finset.univ.filter (fun ω => ¬ inH ω), ∑ τ' : Fin m → Ω,
              (q ω * ∏ j : Fin m, q (τ' j)) *
                f (Finset.univ.filter (fun j : Fin (m + 1) => inH (e (ω, τ') j))).card
            = ∑ ω ∈ Finset.univ.filter (fun ω => ¬ inH ω), q ω * ∑ τ' : Fin m → Ω,
                (∏ j : Fin m, q (τ' j)) *
                  f (Finset.univ.filter (fun j : Fin m => inH (τ' j))).card := by
                refine Finset.sum_congr rfl fun ω hω => ?_
                have hω' : ¬ inH ω := (Finset.mem_filter.mp hω).2
                rw [Finset.mul_sum]
                refine Finset.sum_congr rfl fun τ' _ => ?_
                rw [hcard_cons ω τ']
                simp only [hω', ↓reduceIte, zero_add, mul_assoc]
          _ = (∑ ω ∈ Finset.univ.filter (fun ω => ¬ inH ω), q ω) * ∑ τ' : Fin m → Ω,
                (∏ j : Fin m, q (τ' j)) *
                  f (Finset.univ.filter (fun j : Fin m => inH (τ' j))).card := by
                rw [← Finset.sum_mul]
          _ = (1 - π) * ∑ k ∈ Finset.range (m + 1),
                ((Nat.choose m k : ℝ) * π ^ k * (1 - π) ^ (m - k)) * f k := by
                rw [hcomp, ih f]
      rw [hpart1, hpart2]
      -- Combine via Pascal's identity
      rw [Finset.mul_sum, Finset.mul_sum]
      rw [Finset.sum_range_succ (fun k => π * (((Nat.choose m k : ℝ) * π ^ k * (1 - π) ^ (m - k)) * f (k + 1)))]
      rw [Finset.sum_range_succ' (fun k => (1 - π) * (((Nat.choose m k : ℝ) * π ^ k * (1 - π) ^ (m - k)) * f k))]
      rw [Finset.sum_range_succ (fun k => ((Nat.choose (m + 1) k : ℝ) * π ^ k * (1 - π) ^ (m + 1 - k)) * f k)]
      rw [Finset.sum_range_succ' (fun k => ((Nat.choose (m + 1) k : ℝ) * π ^ k * (1 - π) ^ (m + 1 - k)) * f k)]
      have hmid :
          (∑ k ∈ Finset.range m, π * (((Nat.choose m k : ℝ) * π ^ k * (1 - π) ^ (m - k)) * f (k + 1))) +
          (∑ k ∈ Finset.range m, (1 - π) * (((Nat.choose m (k + 1) : ℝ) * π ^ (k + 1) * (1 - π) ^ (m - (k + 1))) * f (k + 1))) =
          ∑ k ∈ Finset.range m,
            ((Nat.choose (m + 1) (k + 1) : ℝ) * π ^ (k + 1) * (1 - π) ^ (m + 1 - (k + 1))) * f (k + 1) := by
        rw [← Finset.sum_add_distrib]
        refine Finset.sum_congr rfl fun k hk => ?_
        have hkm : k < m := Finset.mem_range.mp hk
        have hsub1 : m + 1 - (k + 1) = m - k := by omega
        have hsub2 : m - k = (m - (k + 1)) + 1 := by omega
        have hpas : (Nat.choose (m + 1) (k + 1) : ℝ) =
            (Nat.choose m k : ℝ) + (Nat.choose m (k + 1) : ℝ) := by
          exact_mod_cast Nat.choose_succ_succ m k
        rw [hsub1, hpas, hsub2, pow_succ, pow_succ]
        ring
      have h0 : (1 - π) * (((Nat.choose m 0 : ℝ) * π ^ 0 * (1 - π) ^ (m - 0)) * f 0) =
          ((Nat.choose (m + 1) 0 : ℝ) * π ^ 0 * (1 - π) ^ (m + 1 - 0)) * f 0 := by
        simp only [Nat.choose_zero_right, Nat.cast_one, pow_zero, Nat.sub_zero, one_mul, pow_succ']
        ring
      have hlast : π * (((Nat.choose m m : ℝ) * π ^ m * (1 - π) ^ (m - m)) * f (m + 1)) =
          ((Nat.choose (m + 1) (m + 1) : ℝ) * π ^ (m + 1) * (1 - π) ^ (m + 1 - (m + 1))) * f (m + 1) := by
        simp only [Nat.choose_self, Nat.cast_one, Nat.sub_self, pow_zero, one_mul, mul_one, pow_succ']
        ring
      linarith

/-! ### 3. Stratum / Prefix-Node Estimators: Inclusive vs LOO Exclusive -/

/-- Number of samples in the `G`-group passing through prefix node / stratum `inH`. -/
def subtreeCount {Ω : Type*} {G : ℕ} (inH : Ω → Prop) [DecidablePred inH]
    (τ : Fin G → Ω) : ℕ :=
  (Finset.univ.filter (fun j : Fin G => inH (τ j))).card

/-- TEMPO / TreePO inclusive subtree mean `b_incl(h) = (1 / N_h) ∑_{j ∈ h} R_j`
(includes sample `g` in its own baseline!). -/
noncomputable def inclusiveSubtreeMean {Ω : Type*} {G : ℕ}
    (inH : Ω → Prop) [DecidablePred inH] (R : Ω → ℝ) (τ : Fin G → Ω) : ℝ :=
  (∑ j ∈ Finset.univ.filter (fun j : Fin G => inH (τ j)), R (τ j)) / (subtreeCount inH τ : ℝ)

/-- LOO exclusive subtree baseline for sample `g` at node `h`: average reward of all *other*
samples `j ≠ g` through `h`, with arbitrary `τ_{-g}`-measurable fallback `fb g τ` when
`g` is the sole sample in `h` (`N_h = 1`). -/
noncomputable def looSubtreeBaseline {Ω : Type*} {G : ℕ}
    (inH : Ω → Prop) [DecidablePred inH] (R : Ω → ℝ)
    (fb : Fin G → (Fin G → Ω) → ℝ) (g : Fin G) (τ : Fin G → Ω) : ℝ :=
  let others := (Finset.univ.erase g).filter (fun j : Fin G => inH (τ j))
  if others.card = 0 then fb g τ
  else (∑ j ∈ others, R (τ j)) / (others.card : ℝ)

lemma looSubtreeBaseline_excl {Ω : Type*} {G : ℕ}
    (inH : Ω → Prop) [DecidablePred inH] (R : Ω → ℝ)
    (fb : Fin G → (Fin G → Ω) → ℝ) (hfb : IsExclMeasurable fb) :
    IsExclMeasurable (looSubtreeBaseline inH R fb) := by
  intro g τ₁ τ₂ h
  unfold looSubtreeBaseline
  have hfilt : (Finset.univ.erase g).filter (fun j : Fin G => inH (τ₁ j)) =
      (Finset.univ.erase g).filter (fun j : Fin G => inH (τ₂ j)) := by
    refine Finset.filter_congr fun j hj => ?_
    rw [h j (Finset.mem_erase.mp hj).1]
  simp only [hfilt]
  split_ifs with h0
  · exact hfb g τ₁ τ₂ h
  · congr 1
    refine Finset.sum_congr rfl fun j hj => ?_
    rw [h j (Finset.mem_erase.mp (Finset.mem_filter.mp hj).1).1]

/-- Exact Bessel identity (`THM-E2` Theorem 2(1)): whenever `g` visits `h`,
`R_g - b_incl(h) = (1 - 1 / N_h) * (R_g - b_LOO(g, h))` (vanishing identically when `N_h = 1`). -/
theorem inclusive_eq_bessel_loo {Ω : Type*} {G : ℕ}
    (inH : Ω → Prop) [DecidablePred inH] (R : Ω → ℝ)
    (fb : Fin G → (Fin G → Ω) → ℝ) (g : Fin G) (τ : Fin G → Ω)
    (hg : inH (τ g)) :
    R (τ g) - inclusiveSubtreeMean inH R τ =
      (1 - 1 / (subtreeCount inH τ : ℝ)) * (R (τ g) - looSubtreeBaseline inH R fb g τ) := by
  set all := Finset.univ.filter (fun j : Fin G => inH (τ j))
  set others := (Finset.univ.erase g).filter (fun j : Fin G => inH (τ j))
  have hg_mem : g ∈ all := Finset.mem_filter.mpr ⟨Finset.mem_univ g, hg⟩
  have hothers_eq : others = all.erase g := by
    ext j
    simp only [others, all, Finset.mem_filter, Finset.mem_erase, Finset.mem_univ, true_and]
    tauto
  have hcard : all.card = others.card + 1 := by
    rw [hothers_eq, Finset.card_erase_add_one hg_mem]
  have hsum : ∑ j ∈ all, R (τ j) = R (τ g) + ∑ j ∈ others, R (τ j) := by
    rw [hothers_eq, ← Finset.add_sum_erase all (fun j => R (τ j)) hg_mem]
  unfold inclusiveSubtreeMean subtreeCount looSubtreeBaseline
  change R (τ g) - (∑ j ∈ all, R (τ j)) / (all.card : ℝ) =
    (1 - 1 / (all.card : ℝ)) *
      (R (τ g) - if others.card = 0 then fb g τ else (∑ j ∈ others, R (τ j)) / (others.card : ℝ))
  by_cases ho : others.card = 0
  · have hN1 : (all.card : ℝ) = 1 := by
      have : all.card = 1 := by omega
      exact_mod_cast this
    have hsum0 : ∑ j ∈ others, R (τ j) = 0 := by
      rw [Finset.card_eq_zero.mp ho, Finset.sum_empty]
    rw [hsum, hsum0, add_zero, hN1, div_one, sub_self, div_one, sub_self, zero_mul]
  · simp only [ho, ↓reduceIte]
    have hNpos : (all.card : ℝ) ≠ 0 := by
      have : 1 ≤ all.card := by omega
      positivity
    have ho_pos : (others.card : ℝ) ≠ 0 := by
      have : 1 ≤ others.card := Nat.pos_of_ne_zero ho
      positivity
    have hcardR : (all.card : ℝ) = (others.card : ℝ) + 1 := by exact_mod_cast hcard
    rw [hsum, hcardR]
    have h1 : (others.card : ℝ) + 1 ≠ 0 := by linarith [show (0 : ℝ) < (others.card : ℝ) by positivity]
    field_simp [h1, ho_pos]
    ring

/-- Local true gradient contribution of stratum `h`: `π(h) ∇J_h = ∑_{ω ∈ h} (p_ω R_ω) s_h(ω)`. -/
noncomputable def localStratumGrad {Ω E : Type*} [Fintype Ω]
    [NormedAddCommGroup E] [NormedSpace ℝ E]
    (p : Ω → ℝ) (R : Ω → ℝ) (inH : Ω → Prop) [DecidablePred inH]
    (s_h : Ω → (E →L[ℝ] ℝ)) : E →L[ℝ] ℝ :=
  ∑ ω ∈ Finset.univ.filter inH, (p ω * R ω) • s_h ω

/-- Expected single-sample stratum gradient with inclusive subtree-mean baseline. -/
noncomputable def expectedSingleInclusiveStratumGrad {Ω E : Type*} [Fintype Ω]
    [NormedAddCommGroup E] [NormedSpace ℝ E] {G : ℕ}
    (p : Ω → ℝ) (R : Ω → ℝ) (inH : Ω → Prop) [DecidablePred inH]
    (s_h : Ω → (E →L[ℝ] ℝ)) (g : Fin G) : E →L[ℝ] ℝ :=
  ∑ τ : Fin G → Ω, rolloutProb p τ •
    (if inH (τ g) then (R (τ g) - inclusiveSubtreeMean inH R τ) • s_h (τ g) else 0)

/-- Expected group-averaged stratum gradient with inclusive subtree-mean baseline. -/
noncomputable def expectedInclusiveStratumGrad {Ω E : Type*} [Fintype Ω]
    [NormedAddCommGroup E] [NormedSpace ℝ E] {G : ℕ}
    (p : Ω → ℝ) (R : Ω → ℝ) (inH : Ω → Prop) [DecidablePred inH]
    (s_h : Ω → (E →L[ℝ] ℝ)) : E →L[ℝ] ℝ :=
  ∑ τ : Fin G → Ω, rolloutProb p τ •
    (((1 : ℝ) / G) • ∑ g : Fin G,
      if inH (τ g) then (R (τ g) - inclusiveSubtreeMean inH R τ) • s_h (τ g) else 0)

/-- Expected single-sample stratum gradient with LOO exclusive subtree baseline. -/
noncomputable def expectedSingleLOOStratumGrad {Ω E : Type*} [Fintype Ω]
    [NormedAddCommGroup E] [NormedSpace ℝ E] {G : ℕ}
    (p : Ω → ℝ) (R : Ω → ℝ) (inH : Ω → Prop) [DecidablePred inH]
    (fb : Fin G → (Fin G → Ω) → ℝ) (s_h : Ω → (E →L[ℝ] ℝ)) (g : Fin G) : E →L[ℝ] ℝ :=
  ∑ τ : Fin G → Ω, rolloutProb p τ •
    (if inH (τ g) then (R (τ g) - looSubtreeBaseline inH R fb g τ) • s_h (τ g) else 0)

/-- Expected group-averaged stratum gradient with LOO exclusive subtree baseline. -/
noncomputable def expectedLOOStratumGrad {Ω E : Type*} [Fintype Ω]
    [NormedAddCommGroup E] [NormedSpace ℝ E] {G : ℕ}
    (p : Ω → ℝ) (R : Ω → ℝ) (inH : Ω → Prop) [DecidablePred inH]
    (fb : Fin G → (Fin G → Ω) → ℝ) (s_h : Ω → (E →L[ℝ] ℝ)) : E →L[ℝ] ℝ :=
  ∑ τ : Fin G → Ω, rolloutProb p τ •
    (((1 : ℝ) / G) • ∑ g : Fin G,
      if inH (τ g) then (R (τ g) - looSubtreeBaseline inH R fb g τ) • s_h (τ g) else 0)

/-- Stratum Reweighting Lemma (`THM-E2` Lemma 0): if `c` and `b` depend only on `τ_{-g}`,
then `E[1_{τ_g ∈ h} c (R_g - b) s_h(τ_g)] = E[c] • localStratumGrad`. -/
lemma stratum_reweighting_single {Ω E : Type*} [Fintype Ω]
    [NormedAddCommGroup E] [NormedSpace ℝ E] {G : ℕ}
    (p : Ω → ℝ) (hp : ∑ ω : Ω, p ω = 1)
    (R : Ω → ℝ) (inH : Ω → Prop) [DecidablePred inH]
    (s_h : Ω → (E →L[ℝ] ℝ))
    (hs0 : ∑ ω ∈ Finset.univ.filter inH, p ω • s_h ω = 0)
    (g : Fin G) (c b : (Fin G → Ω) → ℝ)
    (hc : ∀ τ₁ τ₂, (∀ j ≠ g, τ₁ j = τ₂ j) → c τ₁ = c τ₂)
    (hb : ∀ τ₁ τ₂, (∀ j ≠ g, τ₁ j = τ₂ j) → b τ₁ = b τ₂) :
    ∑ τ : Fin G → Ω, rolloutProb p τ •
      (if inH (τ g) then (c τ * (R (τ g) - b τ)) • s_h (τ g) else 0) =
    (∑ τ : Fin G → Ω, rolloutProb p τ * c τ) • localStratumGrad p R inH s_h := by
  have hsplit : ∀ τ : Fin G → Ω,
      rolloutProb p τ • (if inH (τ g) then (c τ * (R (τ g) - b τ)) • s_h (τ g) else 0) =
      rolloutProb p τ • (c τ • (if inH (τ g) then R (τ g) • s_h (τ g) else 0)) -
      rolloutProb p τ • ((c τ * b τ) • (if inH (τ g) then s_h (τ g) else 0)) := by
    intro τ
    by_cases h : inH (τ g)
    · simp only [h, ↓reduceIte]
      ext x
      simp only [FunLike.coe_sub, FunLike.coe_smul, Pi.sub_apply, Pi.smul_apply, smul_eq_mul]
      ring
    · simp [h]
  simp_rw [hsplit, Finset.sum_sub_distrib]
  rw [factor_excl_expectation p hp g c hc (fun ω => if inH ω then R ω • s_h ω else 0)]
  rw [factor_excl_expectation p hp g (fun τ => c τ * b τ)
      (fun τ₁ τ₂ h => by rw [hc τ₁ τ₂ h, hb τ₁ τ₂ h])
      (fun ω => if inH ω then s_h ω else 0)]
  have h1 : ∑ ω : Ω, p ω • (if inH ω then R ω • s_h ω else 0) = localStratumGrad p R inH s_h := by
    unfold localStratumGrad
    rw [Finset.sum_filter]
    refine Finset.sum_congr rfl fun ω _ => ?_
    by_cases h : inH ω <;> simp [h, smul_smul]
  have h2 : ∑ ω : Ω, p ω • (if inH ω then s_h ω else 0) = 0 := by
    calc ∑ ω : Ω, p ω • (if inH ω then s_h ω else 0)
        = ∑ ω ∈ Finset.univ.filter inH, p ω • s_h ω := by
            rw [Finset.sum_filter]
            refine Finset.sum_congr rfl fun ω _ => ?_
            by_cases h : inH ω <;> simp [h]
      _ = 0 := hs0
  rw [h1, h2, smul_zero, sub_zero]

/-- Expectation of `1 - 1 / (1 + #{j ≠ g | inH (τ j)})` equals `w_G(π)`. -/
lemma expected_bessel_weight {Ω : Type*} [Fintype Ω] {G : ℕ} (hG : 1 ≤ G)
    (p : Ω → ℝ) (hp : ∑ ω : Ω, p ω = 1)
    (inH : Ω → Prop) [DecidablePred inH] (g : Fin G)
    (hπ : ∑ ω ∈ Finset.univ.filter inH, p ω ≠ 0) :
    ∑ τ : Fin G → Ω, rolloutProb p τ *
      (1 - 1 / ((((Finset.univ.erase g).filter (fun j : Fin G => inH (τ j))).card : ℝ) + 1)) =
    wG G (∑ ω ∈ Finset.univ.filter inH, p ω) := by
  set π : ℝ := ∑ ω ∈ Finset.univ.filter inH, p ω
  -- First reduce from Fin G to {j ≠ g} via piSplitAt
  have hred :
      ∑ τ : Fin G → Ω, rolloutProb p τ *
        (1 / ((((Finset.univ.erase g).filter (fun j : Fin G => inH (τ j))).card : ℝ) + 1)) =
      ∑ τ' : ({j : Fin G // j ≠ g} → Ω), (∏ j : {j : Fin G // j ≠ g}, p (τ' j)) *
        (1 / (((Finset.univ.filter (fun j : {j : Fin G // j ≠ g} => inH (τ' j))).card : ℝ) + 1)) := by
    rw [sum_split_at g]
    have hcard_eq : ∀ (ω : Ω) (τ' : {j : Fin G // j ≠ g} → Ω),
        ((Finset.univ.erase g).filter
          (fun j : Fin G => inH ((Equiv.piSplitAt g (fun _ : Fin G => Ω)).symm (ω, τ') j))).card =
        (Finset.univ.filter (fun j : {j : Fin G // j ≠ g} => inH (τ' j))).card := by
      intro ω τ'
      refine Finset.card_bij (fun j hj => ⟨j, (Finset.mem_erase.mp (Finset.mem_filter.mp hj).1).1⟩)
        ?_ ?_ ?_
      · intro j hj
        have hne : j ≠ g := (Finset.mem_erase.mp (Finset.mem_filter.mp hj).1).1
        have hin := (Finset.mem_filter.mp hj).2
        rw [piSplitAt_symm_apply_ne g ω τ' hne] at hin
        exact Finset.mem_filter.mpr ⟨Finset.mem_univ _, hin⟩
      · intro a₁ _ a₂ _ h; exact congrArg Subtype.val h
      · intro b hb
        refine ⟨b.1, Finset.mem_filter.mpr ⟨Finset.mem_erase.mpr ⟨b.2, Finset.mem_univ _⟩, ?_⟩, rfl⟩
        rw [piSplitAt_symm_apply_ne g ω τ' b.2]
        exact (Finset.mem_filter.mp hb).2
    calc ∑ ω : Ω, ∑ τ' : {j : Fin G // j ≠ g} → Ω,
          rolloutProb p ((Equiv.piSplitAt g (fun _ : Fin G => Ω)).symm (ω, τ')) *
            (1 / ((((Finset.univ.erase g).filter
              (fun j : Fin G => inH ((Equiv.piSplitAt g (fun _ : Fin G => Ω)).symm (ω, τ') j))).card : ℝ) + 1))
        = ∑ ω : Ω, p ω * ∑ τ' : {j : Fin G // j ≠ g} → Ω,
            (∏ j : {j : Fin G // j ≠ g}, p (τ' j)) *
              (1 / (((Finset.univ.filter (fun j : {j : Fin G // j ≠ g} => inH (τ' j))).card : ℝ) + 1)) := by
            refine Finset.sum_congr rfl fun ω _ => ?_
            rw [Finset.mul_sum]
            refine Finset.sum_congr rfl fun τ' _ => ?_
            rw [rolloutProb_split_at, hcard_eq ω τ', mul_assoc]
      _ = (∑ ω : Ω, p ω) * _ := by rw [← Finset.sum_mul]
      _ = _ := by rw [hp, one_mul]
  -- Transfer from `{j : Fin G // j ≠ g}` to `Fin (G - 1)` via cardinality equivalence
  have hcard_sub : Fintype.card {j : Fin G // j ≠ g} = G - 1 := by
    rw [Fintype.card_subtype_compl, Fintype.card_fin, Fintype.card_unique]
  let eIdx : {j : Fin G // j ≠ g} ≃ Fin (G - 1) := Fintype.equivFinOfCardEq hcard_sub
  let eFun : ({j : Fin G // j ≠ g} → Ω) ≃ (Fin (G - 1) → Ω) := Equiv.arrowCongr eIdx (Equiv.refl Ω)
  have hfin :
      ∑ τ' : ({j : Fin G // j ≠ g} → Ω), (∏ j : {j : Fin G // j ≠ g}, p (τ' j)) *
        (1 / (((Finset.univ.filter (fun j : {j : Fin G // j ≠ g} => inH (τ' j))).card : ℝ) + 1)) =
      ∑ σ : Fin (G - 1) → Ω, (∏ j : Fin (G - 1), p (σ j)) *
        (1 / (((Finset.univ.filter (fun j : Fin (G - 1) => inH (σ j))).card : ℝ) + 1)) := by
    refine Fintype.sum_equiv eFun _ _ fun τ' => ?_
    have hprod : ∏ j : {j : Fin G // j ≠ g}, p (τ' j) = ∏ j : Fin (G - 1), p (eFun τ' j) := by
      refine Fintype.prod_equiv eIdx _ _ fun j => ?_
      simp [eFun]
    have hfilt : (Finset.univ.filter (fun j : {j : Fin G // j ≠ g} => inH (τ' j))).card =
        (Finset.univ.filter (fun j : Fin (G - 1) => inH (eFun τ' j))).card := by
      refine Finset.card_bij (fun j _ => eIdx j) ?_ ?_ ?_
      · intro j hj
        refine Finset.mem_filter.mpr ⟨Finset.mem_univ _, ?_⟩
        simpa [eFun] using (Finset.mem_filter.mp hj).2
      · intro a₁ _ a₂ _ h; exact eIdx.injective h
      · intro b hb
        refine ⟨eIdx.symm b, Finset.mem_filter.mpr ⟨Finset.mem_univ _, ?_⟩, eIdx.apply_symm_apply b⟩
        simpa [eFun] using (Finset.mem_filter.mp hb).2
    rw [hprod, hfilt]
  have hinv :
      ∑ τ : Fin G → Ω, rolloutProb p τ *
        (1 / ((((Finset.univ.erase g).filter (fun j : Fin G => inH (τ j))).card : ℝ) + 1)) =
      (1 - (1 - π) ^ G) / ((G : ℝ) * π) := by
    rw [hred, hfin]
    have hbin := expected_fn_of_count_fin (G - 1) p hp inH (fun k => 1 / ((k : ℝ) + 1))
    rw [hbin]
    have hrange : G - 1 + 1 = G := by omega
    rw [hrange]
    exact binomial_inv_count_expectation hG hπ
  calc ∑ τ : Fin G → Ω, rolloutProb p τ *
        (1 - 1 / ((((Finset.univ.erase g).filter (fun j : Fin G => inH (τ j))).card : ℝ) + 1))
      = (∑ τ : Fin G → Ω, rolloutProb p τ) -
        ∑ τ : Fin G → Ω, rolloutProb p τ *
          (1 / ((((Finset.univ.erase g).filter (fun j : Fin G => inH (τ j))).card : ℝ) + 1)) := by
          rw [← Finset.sum_sub_distrib]
          refine Finset.sum_congr rfl fun τ _ => by ring
    _ = 1 - (1 - (1 - π) ^ G) / ((G : ℝ) * π) := by
          rw [sum_rolloutProb_eq_one p hp, hinv]
    _ = wG G π := rfl

/-! ### 4. Main Theorems of Module E2.1 -/

/-- **THM-E2 Part A Theorem 2 (Single-Sample Conditional Form):**
For a `G`-sample i.i.d. group and any stratum/prefix node `h` of probability `π > 0`,
`E[(R_g - b_incl) S_g | h] = w_G(π) * ∇J_h` where `w_G(π) = 1 - (1 - (1 - π)^G) / (G π)`. -/
theorem E2_1_InclusiveSubtreeMeanSingleConditional {Ω E : Type*} [Fintype Ω]
    [NormedAddCommGroup E] [NormedSpace ℝ E] {G : ℕ} (hG : 1 ≤ G)
    (p : Ω → ℝ) (hp : ∑ ω : Ω, p ω = 1)
    (R : Ω → ℝ) (inH : Ω → Prop) [DecidablePred inH]
    (s_h : Ω → (E →L[ℝ] ℝ))
    (hs0 : ∑ ω ∈ Finset.univ.filter inH, p ω • s_h ω = 0)
    (hπ : 0 < ∑ ω ∈ Finset.univ.filter inH, p ω)
    (g : Fin G) :
    let π := ∑ ω ∈ Finset.univ.filter inH, p ω
    expectedSingleInclusiveStratumGrad p R inH s_h g =
      wG G π • localStratumGrad p R inH s_h ∧
    (1 / π) • expectedSingleInclusiveStratumGrad p R inH s_h g =
      wG G π • ((1 / π) • localStratumGrad p R inH s_h) := by
  set π := ∑ ω ∈ Finset.univ.filter inH, p ω
  have hsingle : expectedSingleInclusiveStratumGrad p R inH s_h g =
      wG G π • localStratumGrad p R inH s_h := by
    unfold expectedSingleInclusiveStratumGrad
    let fb0 : Fin G → (Fin G → Ω) → ℝ := fun _ _ => 0
    let c : (Fin G → Ω) → ℝ := fun τ =>
      1 - 1 / ((((Finset.univ.erase g).filter (fun j : Fin G => inH (τ j))).card : ℝ) + 1)
    have hc : ∀ τ₁ τ₂, (∀ j ≠ g, τ₁ j = τ₂ j) → c τ₁ = c τ₂ := by
      intro τ₁ τ₂ h
      dsimp only [c]
      have hfilt : (Finset.univ.erase g).filter (fun j : Fin G => inH (τ₁ j)) =
          (Finset.univ.erase g).filter (fun j : Fin G => inH (τ₂ j)) :=
        Finset.filter_congr fun j hj => by rw [h j (Finset.mem_erase.mp hj).1]
      rw [hfilt]
    have hb : ∀ τ₁ τ₂, (∀ j ≠ g, τ₁ j = τ₂ j) →
        looSubtreeBaseline inH R fb0 g τ₁ = looSubtreeBaseline inH R fb0 g τ₂ :=
      looSubtreeBaseline_excl inH R fb0 (fun _ _ _ _ => rfl) g
    have hrew : ∀ τ : Fin G → Ω,
        (if inH (τ g) then (R (τ g) - inclusiveSubtreeMean inH R τ) • s_h (τ g) else 0) =
        (if inH (τ g) then (c τ * (R (τ g) - looSubtreeBaseline inH R fb0 g τ)) • s_h (τ g) else 0) := by
      intro τ
      by_cases hg : inH (τ g)
      · simp only [hg, ↓reduceIte]
        rw [inclusive_eq_bessel_loo inH R fb0 g τ hg]
        have hcount : (subtreeCount inH τ : ℝ) =
            (((Finset.univ.erase g).filter (fun j : Fin G => inH (τ j))).card : ℝ) + 1 := by
          unfold subtreeCount
          have hmem : g ∈ Finset.univ.filter (fun j : Fin G => inH (τ j)) :=
            Finset.mem_filter.mpr ⟨Finset.mem_univ g, hg⟩
          have hEq : (Finset.univ.erase g).filter (fun j : Fin G => inH (τ j)) =
              (Finset.univ.filter (fun j : Fin G => inH (τ j))).erase g := by
            ext j; simp only [Finset.mem_filter, Finset.mem_erase, Finset.mem_univ, true_and]; tauto
          rw [hEq]
          exact_mod_cast (Finset.card_erase_add_one hmem).symm
        rw [hcount]
      · simp [hg]
    simp_rw [hrew]
    rw [stratum_reweighting_single p hp R inH s_h hs0 g c (looSubtreeBaseline inH R fb0 g) hc hb]
    rw [expected_bessel_weight hG p hp inH g (ne_of_gt hπ)]
  refine ⟨hsingle, ?_⟩
  rw [hsingle, smul_comm]

/-- **THM-E2 Part A Theorem 2 (Group-Averaged Inclusive Subtree-Mean Weight Bias):**
The group-averaged inclusive subtree-mean TD estimator at stratum `h` has exact expectation
`w_G(π) • (π ∇J_h)`, with `w_G(π) = 1 - (1 - (1 - π)^G) / (G π) < 1`, strictly increasing in `π`
for `G ≥ 2`, and vanishing as `π → 0⁺`. -/
theorem E2_1_InclusiveSubtreeMeanWeightBias {Ω E : Type*} [Fintype Ω]
    [NormedAddCommGroup E] [NormedSpace ℝ E] {G : ℕ} (hG : 1 ≤ G)
    (p : Ω → ℝ) (hp : ∑ ω : Ω, p ω = 1)
    (R : Ω → ℝ) (inH : Ω → Prop) [DecidablePred inH]
    (s_h : Ω → (E →L[ℝ] ℝ))
    (hs0 : ∑ ω ∈ Finset.univ.filter inH, p ω • s_h ω = 0)
    (hπ0 : 0 < ∑ ω ∈ Finset.univ.filter inH, p ω)
    (hπ1 : ∑ ω ∈ Finset.univ.filter inH, p ω ≤ 1) :
    let π := ∑ ω ∈ Finset.univ.filter inH, p ω
    expectedInclusiveStratumGrad (G := G) p R inH s_h =
      wG G π • localStratumGrad p R inH s_h ∧
    0 ≤ wG G π ∧ wG G π ≤ 1 - 1 / (G : ℝ) ∧ wG G π < 1 := by
  set π := ∑ ω ∈ Finset.univ.filter inH, p ω
  have hGne : (G : ℝ) ≠ 0 := by positivity
  have hgroup : expectedInclusiveStratumGrad (G := G) p R inH s_h =
      wG G π • localStratumGrad p R inH s_h := by
    unfold expectedInclusiveStratumGrad
    calc ∑ τ : Fin G → Ω, rolloutProb p τ •
          (((1 : ℝ) / G) • ∑ g : Fin G,
            if inH (τ g) then (R (τ g) - inclusiveSubtreeMean inH R τ) • s_h (τ g) else 0)
        = ((1 : ℝ) / G) • ∑ g : Fin G,
            expectedSingleInclusiveStratumGrad p R inH s_h g := by
            have h1 : ∀ τ : Fin G → Ω,
                rolloutProb p τ • (((1 : ℝ) / G) • ∑ g : Fin G,
                  if inH (τ g) then (R (τ g) - inclusiveSubtreeMean inH R τ) • s_h (τ g) else 0) =
                ((1 : ℝ) / G) • ∑ g : Fin G, rolloutProb p τ •
                  (if inH (τ g) then (R (τ g) - inclusiveSubtreeMean inH R τ) • s_h (τ g) else 0) := by
              intro τ; rw [smul_comm, Finset.smul_sum]
            simp_rw [h1]
            rw [← Finset.smul_sum, Finset.sum_comm]
            rfl
      _ = ((1 : ℝ) / G) • ∑ _g : Fin G, wG G π • localStratumGrad p R inH s_h := by
            congr 1
            refine Finset.sum_congr rfl fun g _ =>
              (E2_1_InclusiveSubtreeMeanSingleConditional hG p hp R inH s_h hs0 hπ0 g).1
      _ = wG G π • localStratumGrad p R inH s_h := by
            rw [Finset.sum_const, Finset.card_univ, Fintype.card_fin, ← Nat.cast_smul_eq_nsmul ℝ,
              smul_smul, one_div, inv_mul_cancel₀ hGne, one_smul]
  exact ⟨hgroup, wG_nonneg hG hπ0 hπ1, wG_le_root hG hπ0 hπ1, wG_lt_one hG hπ0 hπ1⟩

/-- **THM-E2 Part A Theorem 3 (LOO Exclusive Subtree-Mean Unbiasedness):**
Replacing the inclusive subtree mean by the leave-one-out exclusive subtree mean (with ANY
`τ_{-g}`-measurable fallback `fb` when `N_h = 1`, e.g., `0` or the parent LOO baseline) restores
exact weight `= 1` (unbiased policy gradient at EVERY stratum `h` and EVERY `π ∈ (0, 1]`). -/
theorem E2_1_LOOSubtreeMeanUnbiased {Ω E : Type*} [Fintype Ω]
    [NormedAddCommGroup E] [NormedSpace ℝ E] {G : ℕ} (hG : 1 ≤ G)
    (p : Ω → ℝ) (hp : ∑ ω : Ω, p ω = 1)
    (R : Ω → ℝ) (inH : Ω → Prop) [DecidablePred inH]
    (fb : Fin G → (Fin G → Ω) → ℝ) (hfb : IsExclMeasurable fb)
    (s_h : Ω → (E →L[ℝ] ℝ))
    (hs0 : ∑ ω ∈ Finset.univ.filter inH, p ω • s_h ω = 0) :
    expectedLOOStratumGrad (G := G) p R inH fb s_h = localStratumGrad p R inH s_h ∧
    ∀ g : Fin G, expectedSingleLOOStratumGrad p R inH fb s_h g = localStratumGrad p R inH s_h := by
  have hsingle : ∀ g : Fin G,
      expectedSingleLOOStratumGrad p R inH fb s_h g = localStratumGrad p R inH s_h := by
    intro g
    unfold expectedSingleLOOStratumGrad
    have hrew : ∀ τ : Fin G → Ω,
        (if inH (τ g) then (R (τ g) - looSubtreeBaseline inH R fb g τ) • s_h (τ g) else 0) =
        (if inH (τ g) then ((1 : ℝ) * (R (τ g) - looSubtreeBaseline inH R fb g τ)) • s_h (τ g) else 0) := by
      intro τ; simp
    simp_rw [hrew]
    rw [stratum_reweighting_single p hp R inH s_h hs0 g (fun _ => 1)
      (looSubtreeBaseline inH R fb g) (fun _ _ _ => rfl) (looSubtreeBaseline_excl inH R fb hfb g)]
    simp only [mul_one, sum_rolloutProb_eq_one p hp, one_smul]
  have hGne : (G : ℝ) ≠ 0 := by positivity
  refine ⟨?_, hsingle⟩
  unfold expectedLOOStratumGrad
  calc ∑ τ : Fin G → Ω, rolloutProb p τ •
        (((1 : ℝ) / G) • ∑ g : Fin G,
          if inH (τ g) then (R (τ g) - looSubtreeBaseline inH R fb g τ) • s_h (τ g) else 0)
      = ((1 : ℝ) / G) • ∑ g : Fin G, expectedSingleLOOStratumGrad p R inH fb s_h g := by
          have h1 : ∀ τ : Fin G → Ω,
              rolloutProb p τ • (((1 : ℝ) / G) • ∑ g : Fin G,
                if inH (τ g) then (R (τ g) - looSubtreeBaseline inH R fb g τ) • s_h (τ g) else 0) =
              ((1 : ℝ) / G) • ∑ g : Fin G, rolloutProb p τ •
                (if inH (τ g) then (R (τ g) - looSubtreeBaseline inH R fb g τ) • s_h (τ g) else 0) := by
            intro τ; rw [smul_comm, Finset.smul_sum]
          simp_rw [h1]
          rw [← Finset.smul_sum, Finset.sum_comm]
          rfl
    _ = ((1 : ℝ) / G) • ∑ _g : Fin G, localStratumGrad p R inH s_h := by
          congr 1; exact Finset.sum_congr rfl fun g _ => hsingle g
    _ = localStratumGrad p R inH s_h := by
          rw [Finset.sum_const, Finset.card_univ, Fintype.card_fin, ← Nat.cast_smul_eq_nsmul ℝ,
            smul_smul, one_div, inv_mul_cancel₀ hGne, one_smul]

/-! ### 5. Non-Vacuity: Prefix-Factorized Policy Satisfies Local Zero-Score Identity -/

/-- For a prefix-factorized trajectory space `H × A` with `p_θ(h, a) = π_θ(h) * p_loc(θ, h, a)`,
the local step score `∇_θ log p_loc(θ, h, a)` automatically satisfies the zero-score identity
on stratum `{ω | ω.1 = h}` and recovers `π_θ(h) • ∇_h J`. -/
theorem E2_1_PrefixFactorizedStratumScoreZero {H A E : Type*} [Fintype H] [DecidableEq H]
    [Fintype A] [DecidableEq A] [NormedAddCommGroup E] [NormedSpace ℝ E]
    (π : E → H → ℝ) (pLoc : E → H → A → ℝ) (R : H × A → ℝ) (θ : E) (h₀ : H)
    (hpos : ∀ a : A, 0 < pLoc θ h₀ a)
    (hdiff : ∀ a : A, DifferentiableAt ℝ (fun θ' => pLoc θ' h₀ a) θ)
    (hsum : ∀ᶠ θ' in 𝓝 θ, ∑ a : A, pLoc θ' h₀ a = 1) :
    let p : H × A → ℝ := fun ω => π θ ω.1 * pLoc θ ω.1 ω.2
    let s_h : H × A → (E →L[ℝ] ℝ) := fun ω => scoreFn (fun θ' a => pLoc θ' h₀ a) θ ω.2
    (∑ ω ∈ Finset.univ.filter (fun ω : H × A => ω.1 = h₀), p ω • s_h ω = 0) ∧
    localStratumGrad p R (fun ω : H × A => ω.1 = h₀) s_h =
      π θ h₀ • fderiv ℝ (fun θ' => expectedVal (pLoc θ' h₀) (fun a => R (h₀, a))) θ := by
  dsimp only
  have hfilt : Finset.univ.filter (fun ω : H × A => ω.1 = h₀) =
      Finset.image (fun a : A => (h₀, a)) Finset.univ := by
    ext ⟨h, a⟩
    simp only [Finset.mem_filter, Finset.mem_univ, true_and, Finset.mem_image, Prod.mk.injEq]
    constructor
    · intro hh; exact ⟨a, hh.symm, rfl⟩
    · rintro ⟨a', hh, ha⟩; exact hh.symm
  have hinj : Function.Injective (fun a : A => (h₀, a)) := fun _ _ h => (Prod.mk.inj h).2
  constructor
  · rw [hfilt, Finset.sum_image (fun _ _ _ _ h => hinj h)]
    calc ∑ a : A, (π θ h₀ * pLoc θ h₀ a) • scoreFn (fun θ' a => pLoc θ' h₀ a) θ a
        = π θ h₀ • ∑ a : A, pLoc θ h₀ a • scoreFn (fun θ' a => pLoc θ' h₀ a) θ a := by
            rw [Finset.smul_sum]
            refine Finset.sum_congr rfl fun a _ => by rw [smul_smul]
      _ = 0 := by
            rw [expected_score_eq_zero (p := fun θ' a => pLoc θ' h₀ a) hpos hdiff hsum, smul_zero]
  · unfold localStratumGrad
    rw [hfilt, Finset.sum_image (fun _ _ _ _ h => hinj h)]
    calc ∑ a : A, ((π θ h₀ * pLoc θ h₀ a) * R (h₀, a)) • scoreFn (fun θ' a => pLoc θ' h₀ a) θ a
        = π θ h₀ • ∑ a : A, (pLoc θ h₀ a * R (h₀, a)) • scoreFn (fun θ' a => pLoc θ' h₀ a) θ a := by
            rw [Finset.smul_sum]
            refine Finset.sum_congr rfl fun a _ => by rw [smul_smul, mul_assoc]
      _ = π θ h₀ • fderiv ℝ (fun θ' => expectedVal (pLoc θ' h₀) (fun a => R (h₀, a))) θ := by
            rw [expectedVal_fderiv (p := fun θ' a => pLoc θ' h₀ a) (fun a => R (h₀, a)) hpos hdiff]

/-! ### 6. Concrete Shared-Parameter Sign-Flip Counterexample (`KILL-E2-inclusive-subtree-td`) -/

/-- **KILL-E2-inclusive-subtree-td Exact Witness (`G = 2`, 2-step shared logits):**
With `P(stop) = 9/20`, `P(continue) = 11/20` at both root (`π = 1`) and depth 1 (`π = 11/20`),
`L_max = 3`, `R = 1{L = 2}`:
- True root gradient: `g_root = 891 / 8000`; true depth-1 gradient: `g_d1 = -1089 / 8000`;
- Shared gradient (continue logit): `∇J = -99 / 4000 < 0`;
- Inclusive weights: `w_2(1) = 1 / 2`, `w_2(11/20) = 11 / 40`;
- Inclusive expected update: `E[g_incl] = w_2(1) * g_root + w_2(11/20) * g_d1 = +5841 / 320000 > 0`;
- Exact inner product (2-logit vector `(u, -u)`): `⟨E[g_incl], ∇J⟩ = -578259 / 640000000 < 0`! -/
theorem E2_1_SharedParamSignFlip :
    let π_root : ℝ := 1
    let π_d1 : ℝ := 11 / 20
    let g_root : ℝ := 891 / 8000
    let g_d1 : ℝ := -1089 / 8000
    let gradJ : ℝ := g_root + g_d1
    let expIncl : ℝ := wG 2 π_root * g_root + wG 2 π_d1 * g_d1
    wG 2 π_root = 1 / 2 ∧
    wG 2 π_d1 = 11 / 40 ∧
    gradJ = -99 / 4000 ∧
    expIncl = 5841 / 320000 ∧
    2 * expIncl * gradJ = -578259 / 640000000 ∧
    2 * expIncl * gradJ < 0 := by
  dsimp only
  have hw1 : wG 2 1 = 1 / 2 := by unfold wG; norm_num
  have hw2 : wG 2 (11 / 20) = 11 / 40 := by unfold wG; norm_num
  rw [hw1, hw2]
  norm_num

end Wave5THME2
