import HaloUnified.Wave4.QuantCurl.W4_1b_BF16GradedCurl

open scoped BigOperators Topology

namespace Wave4QuantCurl

/-! ### Exact Graded Witness Data on `Fin 4` (`R = ![0, 1, 3, 7]`, `G = 4`) -/

/-- Integer graded rewards `R = ![0, 1, 3, 7]` on `Fin 4`. -/
def gradedR4 : Fin 4 → ℝ := ![0, 1, 3, 7]

/-- Integer-valued copy of `gradedR4` for exact kernel arithmetic. -/
def gradedR4Int : Fin 4 → ℤ := ![0, 1, 3, 7]

private lemma gradedR4_eq_cast (a : Fin 4) : gradedR4 a = (gradedR4Int a : ℝ) := by
  fin_cases a <;> simp [gradedR4, gradedR4Int]

private lemma gradedR4Int_bounds (a : Fin 4) : 0 ≤ gradedR4Int a ∧ gradedR4Int a ≤ 7 := by
  fin_cases a <;> simp [gradedR4Int]

/-- Exact integer numerator `512 * rn8(R_a - (R_j + R_k + R_l)/3)` on `Fin 4`. -/
def q4Num (a j k l : Fin 4) : ℤ :=
  rn8ThirdNum (3 * gradedR4Int a - (gradedR4Int j + gradedR4Int k + gradedR4Int l))

/-- Direction derivative matrix `d(simplex4 · i) / dp_b` as integers (`4 × 3`). -/
def d4Int : Fin 4 → Fin 3 → ℤ :=
  ![![1, 0, 0], ![0, 1, 0], ![0, 0, 1], ![-1, -1, -1]]

/-- Every realized `Fin 4`, `R = ![0, 1, 3, 7]`, `G = 4` advantage satisfies exact `IsRNE8`. -/
theorem q4Num_isRNE8 (a j k l : Fin 4) :
    IsRNE8 (gradedR4 a - (gradedR4 j + gradedR4 k + gradedR4 l) / 3) ((q4Num a j k l : ℝ) / 512) := by
  have ha := gradedR4Int_bounds a
  have hj := gradedR4Int_bounds j
  have hk := gradedR4Int_bounds k
  have hl := gradedR4Int_bounds l
  have heq : gradedR4 a - (gradedR4 j + gradedR4 k + gradedR4 l) / 3 =
      ((3 * gradedR4Int a - (gradedR4Int j + gradedR4Int k + gradedR4Int l) : ℤ) : ℝ) / 3 := by
    rw [gradedR4_eq_cast a, gradedR4_eq_cast j, gradedR4_eq_cast k, gradedR4_eq_cast l]
    push_cast
    ring
  rw [heq]
  exact isRNE8_third _ (by omega) (by omega)

/-- Exact integer numerator `(512 * 64) * ω_a(1/4, 1/4, 1/4)`. -/
def w4ValNum (a : Fin 3) : ℤ :=
  ∑ j : Fin 4, ∑ k : Fin 4, ∑ l : Fin 4, (q4Num a.castSucc j k l - q4Num 3 j k l)

/-- Exact integer numerator `(512 * 16) * (∂_b ω_c - ∂_c ω_b)` at `(1/4, 1/4, 1/4)`. -/
def curl4Num (b c : Fin 3) : ℤ :=
  (∑ j : Fin 4, ∑ k : Fin 4, ∑ l : Fin 4,
      (q4Num c.castSucc j k l - q4Num 3 j k l) * (d4Int j b + d4Int k b + d4Int l b)) -
  (∑ j : Fin 4, ∑ k : Fin 4, ∑ l : Fin 4,
      (q4Num b.castSucc j k l - q4Num 3 j k l) * (d4Int j c + d4Int k c + d4Int l c))

private lemma w4ValNum_0 : w4ValNum 0 = -229355 := by decide
private lemma w4ValNum_1 : w4ValNum 1 = -196581 := by decide
private lemma w4ValNum_2 : w4ValNum 2 = -131072 := by decide
private lemma curl4Num_12 : curl4Num 1 2 = -30 := by decide
private lemma curl4Num_20 : curl4Num 2 0 = -78 := by decide
private lemma curl4Num_01 : curl4Num 0 1 = 108 := by decide

/-! ### Simplex-4 Coordinate Basis & Derivatives -/

/-- Coordinate projections `dp_0, dp_1, dp_2, dp_3` on `ℝ × ℝ × ℝ`. -/
def ds4 (i : Fin 4) : (ℝ × ℝ × ℝ) →L[ℝ] ℝ :=
  match i.val with
  | 0 => ContinuousLinearMap.fst ℝ ℝ (ℝ × ℝ)
  | 1 => (ContinuousLinearMap.fst ℝ ℝ ℝ).comp (ContinuousLinearMap.snd ℝ ℝ (ℝ × ℝ))
  | 2 => (ContinuousLinearMap.snd ℝ ℝ ℝ).comp (ContinuousLinearMap.snd ℝ ℝ (ℝ × ℝ))
  | _ =>
      -(ContinuousLinearMap.fst ℝ ℝ (ℝ × ℝ) +
        (ContinuousLinearMap.fst ℝ ℝ ℝ).comp (ContinuousLinearMap.snd ℝ ℝ (ℝ × ℝ)) +
        (ContinuousLinearMap.snd ℝ ℝ ℝ).comp (ContinuousLinearMap.snd ℝ ℝ (ℝ × ℝ)))

/-- Standard basis vectors of `ℝ × ℝ × ℝ`. -/
def e4 : Fin 3 → ℝ × ℝ × ℝ
  | 0 => (1, 0, 0)
  | 1 => (0, 1, 0)
  | 2 => (0, 0, 1)

private lemma hs4_deriv (p : ℝ × ℝ × ℝ) (i : Fin 4) :
    HasFDerivAt (fun q : ℝ × ℝ × ℝ => simplex4 q i) (ds4 i) p := by
  have h0 : HasFDerivAt (fun q : ℝ × ℝ × ℝ => q.1) (ds4 0) p :=
    hasFDerivAt_fst (𝕜 := ℝ) (E := ℝ) (F := ℝ × ℝ) (p := p)
  have h1 : HasFDerivAt (fun q : ℝ × ℝ × ℝ => q.2.1) (ds4 1) p :=
    (hasFDerivAt_fst (𝕜 := ℝ) (E := ℝ) (F := ℝ) (p := p.2)).comp p
      (hasFDerivAt_snd (𝕜 := ℝ) (E := ℝ) (F := ℝ × ℝ) (p := p))
  have h2 : HasFDerivAt (fun q : ℝ × ℝ × ℝ => q.2.2) (ds4 2) p :=
    (hasFDerivAt_snd (𝕜 := ℝ) (E := ℝ) (F := ℝ) (p := p.2)).comp p
      (hasFDerivAt_snd (𝕜 := ℝ) (E := ℝ) (F := ℝ × ℝ) (p := p))
  fin_cases i
  · exact h0
  · exact h1
  · exact h2
  · have h3 := (((hasFDerivAt_const (1 : ℝ) p).sub h0).sub h1).sub h2
    have hL : (0 - ds4 0 - ds4 1 - ds4 2) = ds4 3 := by
      apply ContinuousLinearMap.ext; intro v; simp [ds4]; ring
    rw [hL] at h3
    exact h3

private lemma ds4_apply_e4 (i : Fin 4) (b : Fin 3) :
    ds4 i (e4 b) = (d4Int i b : ℝ) := by
  fin_cases i <;> fin_cases b <;> norm_num [ds4, e4, d4Int]

/-! ### Theorem `W4_1c_BF16RTNFrobeniusNonIntegrable` -/

/-- **Theorem `W4_1c_BF16RTNFrobeniusNonIntegrable` (Level-2 Frobenius Non-Integrability):**
On `Fin 4` with integer graded rewards `R = ![0, 1, 3, 7]` and group size `G = 4`, for ANY
BF16 round-to-nearest-even quantizer `Q : ℝ → ℝ` satisfying `IsRNE8` on every realized
advantage (in particular canonical `rn8`), at uniform `p₀ = (1/4, 1/4, 1/4)` on `Δ_3°`:
1. The exact Frobenius 3-form evaluates to
   `ω_0 (∂_1 ω_2 - ∂_2 ω_1) + ω_1 (∂_2 ω_0 - ∂_0 ω_2) + ω_2 (∂_0 ω_1 - ∂_1 ω_0) = 503637 / 16777216 ≠ 0`;
2. Equivalently, for the full expected quantized LOO policy-gradient 1-form
   `Ω(p) = expectedGroupGrad simplex4 (quantLOOAdv Q gradedR4) p`, there exist **NO**
   differentiable nonzero integrating factor `μ : ℝ × ℝ × ℝ → ℝ` (`μ p₀ ≠ 0`) and **NO**
   `C^2` scalar potential / Lyapunov function `U : ℝ × ℝ × ℝ → ℝ` satisfying
   `fderiv ℝ U q = μ q • Ω q` on any neighborhood of `p₀`! -/
theorem W4_1c_BF16RTNFrobeniusNonIntegrable (Q : ℝ → ℝ)
    (hQ : ∀ (a j k l : Fin 4),
      IsRNE8 (gradedR4 a - (gradedR4 j + gradedR4 k + gradedR4 l) / 3)
        (Q (gradedR4 a - (gradedR4 j + gradedR4 k + gradedR4 l) / 3))) :
    let p₀ : ℝ × ℝ × ℝ := (1 / 4, 1 / 4, 1 / 4)
    let ω₀ : ℝ × ℝ × ℝ → ℝ := fun p =>
      effQuantReward Q gradedR4 4 (simplex4 p) 0 - effQuantReward Q gradedR4 4 (simplex4 p) 3
    let ω₁ : ℝ × ℝ × ℝ → ℝ := fun p =>
      effQuantReward Q gradedR4 4 (simplex4 p) 1 - effQuantReward Q gradedR4 4 (simplex4 p) 3
    let ω₂ : ℝ × ℝ × ℝ → ℝ := fun p =>
      effQuantReward Q gradedR4 4 (simplex4 p) 2 - effQuantReward Q gradedR4 4 (simplex4 p) 3
    let Ω : ℝ × ℝ × ℝ → ((ℝ × ℝ × ℝ) →L[ℝ] ℝ) := fun p =>
      expectedGroupGrad (G := 4) simplex4 (quantLOOAdv (G := 4) Q gradedR4) p
    (ω₀ p₀ * (fderiv ℝ ω₂ p₀ (e4 1) - fderiv ℝ ω₁ p₀ (e4 2)) +
     ω₁ p₀ * (fderiv ℝ ω₀ p₀ (e4 2) - fderiv ℝ ω₂ p₀ (e4 0)) +
     ω₂ p₀ * (fderiv ℝ ω₁ p₀ (e4 0) - fderiv ℝ ω₀ p₀ (e4 1)) = 503637 / 16777216) ∧
    (Ω p₀ (e4 0) * (fderiv ℝ Ω p₀ (e4 1) (e4 2) - fderiv ℝ Ω p₀ (e4 2) (e4 1)) +
     Ω p₀ (e4 1) * (fderiv ℝ Ω p₀ (e4 2) (e4 0) - fderiv ℝ Ω p₀ (e4 0) (e4 2)) +
     Ω p₀ (e4 2) * (fderiv ℝ Ω p₀ (e4 0) (e4 1) - fderiv ℝ Ω p₀ (e4 1) (e4 0)) =
       503637 / 16777216) ∧
    (¬ ∃ (μ : ℝ × ℝ × ℝ → ℝ) (U : ℝ × ℝ × ℝ → ℝ),
        DifferentiableAt ℝ μ p₀ ∧ μ p₀ ≠ 0 ∧ ContDiffAt ℝ 2 U p₀ ∧
        ∀ᶠ q in 𝓝 p₀, fderiv ℝ U q = μ q • Ω q) := by
  intro p₀ ω₀ ω₁ ω₂ Ω
  have hQeq : ∀ (a j k l : Fin 4),
      Q (gradedR4 a - (gradedR4 j + gradedR4 k + gradedR4 l) / 3) = (q4Num a j k l : ℝ) / 512 :=
    fun a j k l => IsRNE8_unique (hQ a j k l) (q4Num_isRNE8 a j k l)
  have hunif : ∀ i : Fin 4, simplex4 p₀ i = 1 / 4 := by
    intro i; fin_cases i <;> norm_num [simplex4, p₀]
  -- Exact Fréchet derivative of `effQuantReward Q gradedR4 4 (simplex4 ·) a` at `p₀`
  let Leff : Fin 4 → ((ℝ × ℝ × ℝ) →L[ℝ] ℝ) := fun a =>
    ∑ j : Fin 4, ∑ k : Fin 4, ∑ l : Fin 4,
      ((q4Num a j k l : ℝ) / 512) •
        ((simplex4 p₀ k * simplex4 p₀ l) • ds4 j +
         (simplex4 p₀ j * simplex4 p₀ l) • ds4 k +
         (simplex4 p₀ j * simplex4 p₀ k) • ds4 l)
  have heff_deriv : ∀ a : Fin 4,
      HasFDerivAt (fun q : ℝ × ℝ × ℝ => effQuantReward Q gradedR4 4 (simplex4 q) a) (Leff a) p₀ := by
    intro a
    have hfun : (fun q : ℝ × ℝ × ℝ => effQuantReward Q gradedR4 4 (simplex4 q) a) =
        fun q => ∑ j : Fin 4, ∑ k : Fin 4, ∑ l : Fin 4,
          ((q4Num a j k l : ℝ) / 512) * (simplex4 q j * (simplex4 q k * simplex4 q l)) := by
      funext q
      rw [effQuantReward_four_eq]
      refine Finset.sum_congr rfl fun j _ => Finset.sum_congr rfl fun k _ =>
        Finset.sum_congr rfl fun l _ => by rw [hQeq a j k l]
    rw [hfun]
    exact hasFDerivAt_trilinear_sum (fun j k l => (q4Num a j k l : ℝ) / 512)
      simplex4 ds4 p₀ (hs4_deriv p₀)
  have hω0_deriv : HasFDerivAt ω₀ (Leff 0 - Leff 3) p₀ := (heff_deriv 0).sub (heff_deriv 3)
  have hω1_deriv : HasFDerivAt ω₁ (Leff 1 - Leff 3) p₀ := (heff_deriv 1).sub (heff_deriv 3)
  have hω2_deriv : HasFDerivAt ω₂ (Leff 2 - Leff 3) p₀ := (heff_deriv 2).sub (heff_deriv 3)
  -- Helper: evaluate `ω_a(p₀)` via `w4ValNum a / 32768`
  have hval_eval : ∀ a : Fin 3,
      effQuantReward Q gradedR4 4 (simplex4 p₀) a.castSucc -
        effQuantReward Q gradedR4 4 (simplex4 p₀) 3 = (w4ValNum a : ℝ) / 32768 := by
    intro a
    rw [effQuantReward_four_eq, effQuantReward_four_eq]
    simp_rw [hQeq, hunif]
    unfold w4ValNum
    push_cast
    rw [eq_div_iff (by norm_num : (32768 : ℝ) ≠ 0)]
    simp only [← Finset.sum_sub_distrib, Finset.sum_mul]
    refine Finset.sum_congr rfl fun j _ => Finset.sum_congr rfl fun k _ =>
      Finset.sum_congr rfl fun l _ => by ring
  have hω0_val : ω₀ p₀ = -229355 / 32768 := by
    have h := hval_eval 0
    have hc : (w4ValNum 0 : ℝ) = -229355 := by exact_mod_cast w4ValNum_0
    simpa [ω₀, hc] using h
  have hω1_val : ω₁ p₀ = -196581 / 32768 := by
    have h := hval_eval 1
    have hc : (w4ValNum 1 : ℝ) = -196581 := by exact_mod_cast w4ValNum_1
    simpa [ω₁, hc] using h
  have hω2_val : ω₂ p₀ = -131072 / 32768 := by
    have h := hval_eval 2
    have hc : (w4ValNum 2 : ℝ) = -131072 := by exact_mod_cast w4ValNum_2
    simpa [ω₂, hc] using h
  -- Helper: evaluate `(Leff c - Leff 3) (e4 b) - (Leff b - Leff 3) (e4 c)` via `curl4Num b c / 8192`
  have hcurl_eval : ∀ b c : Fin 3,
      (Leff c.castSucc - Leff 3) (e4 b) - (Leff b.castSucc - Leff 3) (e4 c) =
        (curl4Num b c : ℝ) / 8192 := by
    intro b c
    simp only [Leff, FunLike.coe_sub, Pi.sub_apply, FunLike.coe_sum, Finset.sum_apply,
      FunLike.coe_smul, Pi.smul_apply, FunLike.coe_add, Pi.add_apply, smul_eq_mul,
      hunif, ds4_apply_e4]
    unfold curl4Num
    push_cast
    rw [eq_div_iff (by norm_num : (8192 : ℝ) ≠ 0)]
    simp only [← Finset.sum_sub_distrib, Finset.sum_mul]
    refine Finset.sum_congr rfl fun j _ => Finset.sum_congr rfl fun k _ =>
      Finset.sum_congr rfl fun l _ => by ring
  have hc12 : fderiv ℝ ω₂ p₀ (e4 1) - fderiv ℝ ω₁ p₀ (e4 2) = -30 / 8192 := by
    rw [hω2_deriv.fderiv, hω1_deriv.fderiv]
    have h := hcurl_eval 1 2
    have hc : (curl4Num 1 2 : ℝ) = -30 := by exact_mod_cast curl4Num_12
    simpa [hc] using h
  have hc20 : fderiv ℝ ω₀ p₀ (e4 2) - fderiv ℝ ω₂ p₀ (e4 0) = -78 / 8192 := by
    rw [hω0_deriv.fderiv, hω2_deriv.fderiv]
    have h := hcurl_eval 2 0
    have hc : (curl4Num 2 0 : ℝ) = -78 := by exact_mod_cast curl4Num_20
    simpa [hc] using h
  have hc01 : fderiv ℝ ω₁ p₀ (e4 0) - fderiv ℝ ω₀ p₀ (e4 1) = 108 / 8192 := by
    rw [hω1_deriv.fderiv, hω0_deriv.fderiv]
    have h := hcurl_eval 0 1
    have hc : (curl4Num 0 1 : ℝ) = 108 := by exact_mod_cast curl4Num_01
    simpa [hc] using h
  have hfrob_scalar :
      ω₀ p₀ * (fderiv ℝ ω₂ p₀ (e4 1) - fderiv ℝ ω₁ p₀ (e4 2)) +
      ω₁ p₀ * (fderiv ℝ ω₀ p₀ (e4 2) - fderiv ℝ ω₂ p₀ (e4 0)) +
      ω₂ p₀ * (fderiv ℝ ω₁ p₀ (e4 0) - fderiv ℝ ω₀ p₀ (e4 1)) = 503637 / 16777216 := by
    rw [hω0_val, hω1_val, hω2_val, hc12, hc20, hc01]
    norm_num
  -- Connect `Ω` to `Ω_form q := ω₀ q • ds4 0 + ω₁ q • ds4 1 + ω₂ q • ds4 2` on a neighborhood of `p₀`
  let Ω_form : ℝ × ℝ × ℝ → ((ℝ × ℝ × ℝ) →L[ℝ] ℝ) := fun q =>
    ω₀ q • ds4 0 + ω₁ q • ds4 1 + ω₂ q • ds4 2
  have hpos_nhds : ∀ᶠ q in 𝓝 p₀, ∀ i : Fin 4, 0 < simplex4 q i := by
    have hcont : ∀ i : Fin 4, Continuous (fun q : ℝ × ℝ × ℝ => simplex4 q i) := by
      intro i; fin_cases i
      · exact continuous_fst
      · exact continuous_fst.comp continuous_snd
      · exact continuous_snd.comp continuous_snd
      · exact (((continuous_const.sub continuous_fst).sub (continuous_fst.comp continuous_snd)).sub
          (continuous_snd.comp continuous_snd))
    have hopen : ∀ i : Fin 4, ∀ᶠ q in 𝓝 p₀, 0 < simplex4 q i := fun i =>
      (hcont i).continuousAt.eventually (isOpen_lt continuous_const continuous_id |>.mem_nhds
        (by change 0 < simplex4 p₀ i; rw [hunif i]; norm_num))
    exact Filter.eventually_all.mpr hopen
  have hΩ_ev : ∀ᶠ q in 𝓝 p₀, Ω q = Ω_form q := by
    filter_upwards [hpos_nhds] with q hq
    have hdiff : ∀ i : Fin 4, DifferentiableAt ℝ (fun r : ℝ × ℝ × ℝ => simplex4 r i) q :=
      fun i => (hs4_deriv q i).differentiableAt
    dsimp only [Ω, Ω_form, ω₀, ω₁, ω₂]
    rw [expectedGroupGrad_quantLOO (by omega : 2 ≤ 4) simplex4 Q gradedR4 q hq hdiff,
      Fin.sum_univ_four]
    have hd : ∀ i : Fin 4, fderiv ℝ (fun r : ℝ × ℝ × ℝ => simplex4 r i) q = ds4 i :=
      fun i => (hs4_deriv q i).fderiv
    simp_rw [hd]
    apply ContinuousLinearMap.ext
    intro v
    simp [ds4]
    ring
  have hΩ_form_deriv : HasFDerivAt Ω_form
      ((Leff 0 - Leff 3).smulRight (ds4 0) +
       (Leff 1 - Leff 3).smulRight (ds4 1) +
       (Leff 2 - Leff 3).smulRight (ds4 2)) p₀ := by
    have h0 : HasFDerivAt (fun q => ω₀ q • ds4 0) ((Leff 0 - Leff 3).smulRight (ds4 0)) p₀ :=
      hω0_deriv.smul_const (ds4 0)
    have h1 : HasFDerivAt (fun q => ω₁ q • ds4 1) ((Leff 1 - Leff 3).smulRight (ds4 1)) p₀ :=
      hω1_deriv.smul_const (ds4 1)
    have h2 : HasFDerivAt (fun q => ω₂ q • ds4 2) ((Leff 2 - Leff 3).smulRight (ds4 2)) p₀ :=
      hω2_deriv.smul_const (ds4 2)
    exact (h0.add h1).add h2
  have hΩ_deriv : HasFDerivAt Ω
      ((Leff 0 - Leff 3).smulRight (ds4 0) +
       (Leff 1 - Leff 3).smulRight (ds4 1) +
       (Leff 2 - Leff 3).smulRight (ds4 2)) p₀ :=
    hΩ_form_deriv.congr_of_eventuallyEq hΩ_ev
  have hΩ_at : Ω p₀ = Ω_form p₀ := hΩ_ev.self_of_nhds
  have hΩ_eval_e : ∀ b : Fin 3, Ω p₀ (e4 b) =
      match b.val with | 0 => ω₀ p₀ | 1 => ω₁ p₀ | _ => ω₂ p₀ := by
    intro b
    rw [hΩ_at]
    fin_cases b <;>
      simp [Ω_form, ds4, e4]
  have hdΩ_eval : ∀ a b : Fin 3,
      fderiv ℝ Ω p₀ (e4 a) (e4 b) =
        (match b.val with | 0 => Leff 0 - Leff 3 | 1 => Leff 1 - Leff 3 | _ => Leff 2 - Leff 3) (e4 a) := by
    intro a b
    rw [hΩ_deriv.fderiv]
    fin_cases b <;>
      simp [ds4, e4]
  have hfrob_form :
      Ω p₀ (e4 0) * (fderiv ℝ Ω p₀ (e4 1) (e4 2) - fderiv ℝ Ω p₀ (e4 2) (e4 1)) +
      Ω p₀ (e4 1) * (fderiv ℝ Ω p₀ (e4 2) (e4 0) - fderiv ℝ Ω p₀ (e4 0) (e4 2)) +
      Ω p₀ (e4 2) * (fderiv ℝ Ω p₀ (e4 0) (e4 1) - fderiv ℝ Ω p₀ (e4 1) (e4 0)) =
        503637 / 16777216 := by
    rw [hΩ_eval_e 0, hΩ_eval_e 1, hΩ_eval_e 2,
      hdΩ_eval 1 2, hdΩ_eval 2 1, hdΩ_eval 2 0, hdΩ_eval 0 2, hdΩ_eval 0 1, hdΩ_eval 1 0]
    simp only [Fin.val_zero, Fin.val_one, Fin.val_two]
    rw [← hω0_deriv.fderiv, ← hω1_deriv.fderiv, ← hω2_deriv.fderiv]
    exact hfrob_scalar
  have hno_if : ¬ ∃ (μ : ℝ × ℝ × ℝ → ℝ) (U : ℝ × ℝ × ℝ → ℝ),
      DifferentiableAt ℝ μ p₀ ∧ μ p₀ ≠ 0 ∧ ContDiffAt ℝ 2 U p₀ ∧
      ∀ᶠ q in 𝓝 p₀, fderiv ℝ U q = μ q • Ω q :=
    frobenius_no_integrating_factor Ω p₀ (e4 0) (e4 1) (e4 2) hΩ_deriv.differentiableAt
      (by rw [hfrob_form]; norm_num)
  exact ⟨hfrob_scalar, hfrob_form, hno_if⟩

/-- Direct instantiation of `W4_1c_BF16RTNFrobeniusNonIntegrable` for canonical `rn8`. -/
theorem W4_1c_rn8_FrobeniusNonIntegrable :
    let p₀ : ℝ × ℝ × ℝ := (1 / 4, 1 / 4, 1 / 4)
    let ω₀ : ℝ × ℝ × ℝ → ℝ := fun p =>
      effQuantReward rn8 gradedR4 4 (simplex4 p) 0 - effQuantReward rn8 gradedR4 4 (simplex4 p) 3
    let ω₁ : ℝ × ℝ × ℝ → ℝ := fun p =>
      effQuantReward rn8 gradedR4 4 (simplex4 p) 1 - effQuantReward rn8 gradedR4 4 (simplex4 p) 3
    let ω₂ : ℝ × ℝ × ℝ → ℝ := fun p =>
      effQuantReward rn8 gradedR4 4 (simplex4 p) 2 - effQuantReward rn8 gradedR4 4 (simplex4 p) 3
    let Ω : ℝ × ℝ × ℝ → ((ℝ × ℝ × ℝ) →L[ℝ] ℝ) := fun p =>
      expectedGroupGrad (G := 4) simplex4 (quantLOOAdv (G := 4) rn8 gradedR4) p
    (ω₀ p₀ * (fderiv ℝ ω₂ p₀ (e4 1) - fderiv ℝ ω₁ p₀ (e4 2)) +
     ω₁ p₀ * (fderiv ℝ ω₀ p₀ (e4 2) - fderiv ℝ ω₂ p₀ (e4 0)) +
     ω₂ p₀ * (fderiv ℝ ω₁ p₀ (e4 0) - fderiv ℝ ω₀ p₀ (e4 1)) = 503637 / 16777216) ∧
    (Ω p₀ (e4 0) * (fderiv ℝ Ω p₀ (e4 1) (e4 2) - fderiv ℝ Ω p₀ (e4 2) (e4 1)) +
     Ω p₀ (e4 1) * (fderiv ℝ Ω p₀ (e4 2) (e4 0) - fderiv ℝ Ω p₀ (e4 0) (e4 2)) +
     Ω p₀ (e4 2) * (fderiv ℝ Ω p₀ (e4 0) (e4 1) - fderiv ℝ Ω p₀ (e4 1) (e4 0)) =
       503637 / 16777216) ∧
    (¬ ∃ (μ : ℝ × ℝ × ℝ → ℝ) (U : ℝ × ℝ × ℝ → ℝ),
        DifferentiableAt ℝ μ p₀ ∧ μ p₀ ≠ 0 ∧ ContDiffAt ℝ 2 U p₀ ∧
        ∀ᶠ q in 𝓝 p₀, fderiv ℝ U q = μ q • Ω q) :=
  W4_1c_BF16RTNFrobeniusNonIntegrable rn8 (fun _ _ _ _ => rn8_spec _)

end Wave4QuantCurl
