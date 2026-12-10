import HaloUnified.Wave4.QuantCurl.Core

open scoped BigOperators Topology

namespace Wave4QuantCurl

/-! ### Reusable `G = 4` Trilinear Expansion & Derivative Lemmas (Shared with W4.1c) -/

/-- Equivalence `(Fin 3 → α) ≃ α × α × α` for fast explicit `G = 4` peer expansion. -/
def fin3ArrowEquiv (α : Type*) : (Fin 3 → α) ≃ α × α × α where
  toFun f := (f 0, f 1, f 2)
  invFun t := ![t.1, t.2.1, t.2.2]
  left_inv f := by
    funext i
    fin_cases i <;> rfl
  right_inv t := by
    rcases t with ⟨a, b, c⟩
    rfl

/-- Exact triple-sum form of `effQuantReward` for `G = 4`. -/
theorem effQuantReward_four_eq {m : ℕ} (Q : ℝ → ℝ) (R : Fin m → ℝ) (p : Fin m → ℝ) (a : Fin m) :
    effQuantReward Q R 4 p a =
      ∑ j : Fin m, ∑ k : Fin m, ∑ l : Fin m,
        Q (R a - (R j + R k + R l) / 3) * (p j * (p k * p l)) := by
  unfold effQuantReward
  have h1 :
      (∑ peers : Fin 3 → Fin m,
        (∏ j : Fin 3, p (peers j)) *
          Q (R a - (1 / (((4 : ℕ) : ℝ) - 1)) * ∑ j : Fin 3, R (peers j))) =
      ∑ t : Fin m × Fin m × Fin m,
        Q (R a - (R t.1 + R t.2.1 + R t.2.2) / 3) * (p t.1 * (p t.2.1 * p t.2.2)) := by
    refine Fintype.sum_equiv (fin3ArrowEquiv (Fin m)) _ _ fun peers => ?_
    rw [Fin.prod_univ_three, Fin.sum_univ_three]
    simp only [fin3ArrowEquiv, Equiv.coe_fn_mk]
    have hdiv : (1 / (((4 : ℕ) : ℝ) - 1)) * (R (peers 0) + R (peers 1) + R (peers 2)) =
        (R (peers 0) + R (peers 1) + R (peers 2)) / 3 := by norm_num; ring
    rw [hdiv]
    ring
  rw [h1, Fintype.sum_prod_type]
  refine Finset.sum_congr rfl fun j _ => ?_
  rw [Fintype.sum_prod_type]

/-- Exact Fréchet derivative of a trilinear sum `∑_{j,k,l} c(j,k,l) * s_j(x) s_k(x) s_l(x)`. -/
theorem hasFDerivAt_trilinear_sum {E : Type*} [NormedAddCommGroup E] [NormedSpace ℝ E] {m : ℕ}
    (c : Fin m → Fin m → Fin m → ℝ) (s : E → Fin m → ℝ) (ds : Fin m → (E →L[ℝ] ℝ)) (x : E)
    (hs : ∀ i : Fin m, HasFDerivAt (fun y => s y i) (ds i) x) :
    HasFDerivAt
      (fun y => ∑ j : Fin m, ∑ k : Fin m, ∑ l : Fin m, c j k l * (s y j * (s y k * s y l)))
      (∑ j : Fin m, ∑ k : Fin m, ∑ l : Fin m,
        c j k l • ((s x k * s x l) • ds j + (s x j * s x l) • ds k + (s x j * s x k) • ds l))
      x := by
  refine HasFDerivAt.fun_sum fun j _ => HasFDerivAt.fun_sum fun k _ => HasFDerivAt.fun_sum fun l _ => ?_
  have hkl : HasFDerivAt (fun y => s y k * s y l) (s x k • ds l + s x l • ds k) x :=
    (hs k).mul (hs l)
  have hjkl : HasFDerivAt (fun y => s y j * (s y k * s y l))
      (s x j • (s x k • ds l + s x l • ds k) + (s x k * s x l) • ds j) x :=
    (hs j).mul hkl
  have hmul := hjkl.const_mul (c j k l)
  convert hmul using 1
  ext v
  simp only [FunLike.coe_add, FunLike.coe_smul, Pi.add_apply, Pi.smul_apply, smul_eq_mul]
  ring

/-! ### Exact Graded Witness Data on `Fin 3` (`R = ![0, 1, 3]`, `G = 4`) -/

/-- Integer graded rewards `R = ![0, 1, 3]` on `Fin 3`. -/
def gradedR3 : Fin 3 → ℝ := ![0, 1, 3]

/-- Integer-valued copy of `gradedR3` for exact kernel arithmetic. -/
def gradedR3Int : Fin 3 → ℤ := ![0, 1, 3]

private lemma gradedR3_eq_cast (a : Fin 3) : gradedR3 a = (gradedR3Int a : ℝ) := by
  fin_cases a <;> simp [gradedR3, gradedR3Int]

/-- Exact integer numerator `512 * rn8(R_a - (R_j + R_k + R_l)/3)` on `Fin 3`. -/
def q3Num (a j k l : Fin 3) : ℤ :=
  rn8ThirdNum (3 * gradedR3Int a - (gradedR3Int j + gradedR3Int k + gradedR3Int l))

/-- Direction derivative matrix `d(simplex3 · i) / dp_b` as integers (`3 × 2`). -/
def d3Int : Fin 3 → Fin 2 → ℤ :=
  ![![1, 0], ![0, 1], ![-1, -1]]

private lemma gradedR3_num_bounds (a j k l : Fin 3) :
    -21 ≤ 3 * gradedR3Int a - (gradedR3Int j + gradedR3Int k + gradedR3Int l) ∧
    3 * gradedR3Int a - (gradedR3Int j + gradedR3Int k + gradedR3Int l) ≤ 21 := by
  fin_cases a <;> fin_cases j <;> fin_cases k <;> fin_cases l <;>
    simp [gradedR3Int]

/-- Every realized `Fin 3`, `R = ![0, 1, 3]`, `G = 4` advantage satisfies exact `IsRNE8`
(hence `IsRNE8Pos` on nonzero magnitudes with sign symmetry and `0 ↦ 0`). -/
theorem q3Num_isRNE8 (a j k l : Fin 3) :
    IsRNE8 (gradedR3 a - (gradedR3 j + gradedR3 k + gradedR3 l) / 3) ((q3Num a j k l : ℝ) / 512) := by
  have hb := gradedR3_num_bounds a j k l
  have heq : gradedR3 a - (gradedR3 j + gradedR3 k + gradedR3 l) / 3 =
      ((3 * gradedR3Int a - (gradedR3Int j + gradedR3Int k + gradedR3Int l) : ℤ) : ℝ) / 3 := by
    rw [gradedR3_eq_cast a, gradedR3_eq_cast j, gradedR3_eq_cast k, gradedR3_eq_cast l]
    push_cast
    ring
  rw [heq]
  exact isRNE8_third _ hb.1 hb.2

/-- Exact integer curl numerator `(512 * 9) * (∂_0 F_1 - ∂_1 F_0)` at uniform `p = (1/3, 1/3)`. -/
def curl3Num : ℤ :=
  (∑ j : Fin 3, ∑ k : Fin 3, ∑ l : Fin 3,
      (q3Num 1 j k l - q3Num 2 j k l) * (d3Int j 0 + d3Int k 0 + d3Int l 0)) -
  (∑ j : Fin 3, ∑ k : Fin 3, ∑ l : Fin 3,
      (q3Num 0 j k l - q3Num 2 j k l) * (d3Int j 1 + d3Int k 1 + d3Int l 1))

private lemma curl3Num_eq : curl3Num = 18 := by
  decide

/-! ### `softmax3` Smoothness & Exact Derivative at `(0, 0)` -/

private lemma softmax3_denom_pos (θ : ℝ × ℝ) : 0 < Real.exp θ.1 + Real.exp θ.2 + 1 := by
  positivity

private lemma softmax3_sum_eq_one (θ : ℝ × ℝ) : ∑ ω : Fin 3, softmax3 θ ω = 1 := by
  rw [Fin.sum_univ_three]
  have hZ : Real.exp θ.1 + Real.exp θ.2 + 1 ≠ 0 := ne_of_gt (softmax3_denom_pos θ)
  simp [softmax3]
  field_simp [hZ]

private lemma softmax3_contDiff (ω : Fin 3) : ContDiff ℝ 2 (fun θ : ℝ × ℝ => softmax3 θ ω) := by
  have h1 : ContDiff ℝ 2 (fun θ : ℝ × ℝ => Real.exp θ.1) := Real.contDiff_exp.comp contDiff_fst
  have h2 : ContDiff ℝ 2 (fun θ : ℝ × ℝ => Real.exp θ.2) := Real.contDiff_exp.comp contDiff_snd
  have hZ : ContDiff ℝ 2 (fun θ : ℝ × ℝ => Real.exp θ.1 + Real.exp θ.2 + 1) :=
    (h1.add h2).add contDiff_const
  fin_cases ω
  · exact h1.div hZ (fun θ => ne_of_gt (softmax3_denom_pos θ))
  · exact h2.div hZ (fun θ => ne_of_gt (softmax3_denom_pos θ))
  · exact (contDiff_const (c := (1 : ℝ))).div hZ (fun θ => ne_of_gt (softmax3_denom_pos θ))

private lemma softmax3_fderiv_zero :
    fderiv ℝ (fun θ : ℝ × ℝ => softmax3 θ 0) (0, 0) (1, 0) = 2 / 9 ∧
    fderiv ℝ (fun θ : ℝ × ℝ => softmax3 θ 0) (0, 0) (0, 1) = -1 / 9 ∧
    fderiv ℝ (fun θ : ℝ × ℝ => softmax3 θ 1) (0, 0) (1, 0) = -1 / 9 ∧
    fderiv ℝ (fun θ : ℝ × ℝ => softmax3 θ 1) (0, 0) (0, 1) = 2 / 9 := by
  have he1 : HasFDerivAt (fun θ : ℝ × ℝ => Real.exp θ.1) (ContinuousLinearMap.fst ℝ ℝ ℝ) (0, 0) := by
    have := (hasFDerivAt_fst (𝕜 := ℝ) (E := ℝ) (F := ℝ) (p := (0, 0))).exp
    simpa [Real.exp_zero] using this
  have he2 : HasFDerivAt (fun θ : ℝ × ℝ => Real.exp θ.2) (ContinuousLinearMap.snd ℝ ℝ ℝ) (0, 0) := by
    have := (hasFDerivAt_snd (𝕜 := ℝ) (E := ℝ) (F := ℝ) (p := (0, 0))).exp
    simpa [Real.exp_zero] using this
  have hZd : HasFDerivAt (fun θ : ℝ × ℝ => Real.exp θ.1 + Real.exp θ.2 + 1)
      (ContinuousLinearMap.fst ℝ ℝ ℝ + ContinuousLinearMap.snd ℝ ℝ ℝ) (0, 0) := by
    simpa using (he1.add he2).add_const (1 : ℝ)
  have hZne : Real.exp (0 : ℝ) + Real.exp (0 : ℝ) + 1 ≠ 0 := by norm_num
  have hZinv := (hasDerivAt_inv hZne).comp_hasFDerivAt (0, 0) hZd
  have h0d := he1.mul hZinv
  have h1d := he2.mul hZinv
  have h0_eq : (fun θ : ℝ × ℝ => softmax3 θ 0) =
      (fun θ : ℝ × ℝ => Real.exp θ.1) *
        ((fun y : ℝ => y⁻¹) ∘ fun θ : ℝ × ℝ => Real.exp θ.1 + Real.exp θ.2 + 1) := by
    funext θ; exact div_eq_mul_inv _ _
  have h1_eq : (fun θ : ℝ × ℝ => softmax3 θ 1) =
      (fun θ : ℝ × ℝ => Real.exp θ.2) *
        ((fun y : ℝ => y⁻¹) ∘ fun θ : ℝ × ℝ => Real.exp θ.1 + Real.exp θ.2 + 1) := by
    funext θ; exact div_eq_mul_inv _ _
  rw [h0_eq, h1_eq, h0d.fderiv, h1d.fderiv]
  refine ⟨?_, ?_, ?_, ?_⟩ <;> norm_num

/-! ### Theorem `W4_1b_BF16RTNGradedCurlObstruction` -/

/-- **Theorem `W4_1b_BF16RTNGradedCurlObstruction`:**
On `Fin 3` with tiny integer graded rewards `R = ![0, 1, 3]` and group size `G = 4` (plain exact
LOO REINFORCE, no length penalty, no clipping, no std-norm), for ANY BF16 round-to-nearest-even
quantizer `Q : ℝ → ℝ` satisfying `IsRNE8` on every realized LOO advantage (in particular `rn8`,
which satisfies `IsRNE8Pos` on all positive magnitudes, `rn8 (-x) = -rn8 x`, and `rn8 0 = 0`):
1. Every realized LOO advantage `looAdv gradedR3 g τ` rounds via `IsRNE8` to `q3Num / 512`;
2. On `Δ_2°` at uniform `p = (1/3, 1/3)`, the simplex 1-form `(F_0, F_1) = (R̃_0 - R̃_2, R̃_1 - R̃_2)`
   has exact curl `∂_0 F_1 - ∂_1 F_0 = +1 / 256 ≠ 0`;
3. Pulled back to `softmax3(0, 0)`, the BF16-RTN expected LOO gradient field
   `ω(θ) = expectedGroupGrad softmax3 (quantLOOAdv Q gradedR3) θ` has exact curl
   `fderiv ℝ ω (0, 0) (1, 0) (0, 1) - fderiv ℝ ω (0, 0) (0, 1) (1, 0) = +1 / 6912 ≠ 0`;
4. Via Schwarz/Clairaut symmetry (`ContDiffAt.isSymmSndFDerivAt`), **NO `C^2` scalar objective
   `U : ℝ × ℝ → ℝ` exists** satisfying `fderiv ℝ U θ' = ω θ'` on any neighborhood of `(0, 0)`! -/
theorem W4_1b_BF16RTNGradedCurlObstruction (Q : ℝ → ℝ)
    (hQ : ∀ (a j k l : Fin 3),
      IsRNE8 (gradedR3 a - (gradedR3 j + gradedR3 k + gradedR3 l) / 3)
        (Q (gradedR3 a - (gradedR3 j + gradedR3 k + gradedR3 l) / 3))) :
    let F₀ : ℝ × ℝ → ℝ := fun p =>
      effQuantReward Q gradedR3 4 (simplex3 p) 0 - effQuantReward Q gradedR3 4 (simplex3 p) 2
    let F₁ : ℝ × ℝ → ℝ := fun p =>
      effQuantReward Q gradedR3 4 (simplex3 p) 1 - effQuantReward Q gradedR3 4 (simplex3 p) 2
    let ω : ℝ × ℝ → (ℝ × ℝ →L[ℝ] ℝ) := fun θ =>
      expectedGroupGrad (G := 4) softmax3 (quantLOOAdv (G := 4) Q gradedR3) θ
    (∀ (a j k l : Fin 3),
      Q (gradedR3 a - (gradedR3 j + gradedR3 k + gradedR3 l) / 3) = (q3Num a j k l : ℝ) / 512) ∧
    (fderiv ℝ F₁ (1 / 3, 1 / 3) (1, 0) - fderiv ℝ F₀ (1 / 3, 1 / 3) (0, 1) = 1 / 256) ∧
    (fderiv ℝ ω (0, 0) (1, 0) (0, 1) - fderiv ℝ ω (0, 0) (0, 1) (1, 0) = 1 / 6912) ∧
    (¬ ∃ U : ℝ × ℝ → ℝ, ContDiffAt ℝ 2 U (0, 0) ∧
        ∀ᶠ θ' in 𝓝 (0, 0), fderiv ℝ U θ' = ω θ') := by
  intro F₀ F₁ ω
  -- 1. Uniqueness of BF16 RNE8 values on all 3^4 realized advantages
  have hQeq : ∀ (a j k l : Fin 3),
      Q (gradedR3 a - (gradedR3 j + gradedR3 k + gradedR3 l) / 3) = (q3Num a j k l : ℝ) / 512 :=
    fun a j k l => IsRNE8_unique (hQ a j k l) (q3Num_isRNE8 a j k l)
  -- 2. Exact Fréchet derivatives of `effQuantReward Q gradedR3 4 (simplex3 ·) a` at `(1/3, 1/3)`
  let ds3 : Fin 3 → (ℝ × ℝ →L[ℝ] ℝ) := fun i =>
    match i.val with
    | 0 => ContinuousLinearMap.fst ℝ ℝ ℝ
    | 1 => ContinuousLinearMap.snd ℝ ℝ ℝ
    | _ => -(ContinuousLinearMap.fst ℝ ℝ ℝ + ContinuousLinearMap.snd ℝ ℝ ℝ)
  have hs3_deriv : ∀ (p : ℝ × ℝ) (i : Fin 3),
      HasFDerivAt (fun q : ℝ × ℝ => simplex3 q i) (ds3 i) p := by
    intro p i
    fin_cases i
    · exact hasFDerivAt_fst (𝕜 := ℝ) (E := ℝ) (F := ℝ) (p := p)
    · exact hasFDerivAt_snd (𝕜 := ℝ) (E := ℝ) (F := ℝ) (p := p)
    · have h := ((hasFDerivAt_const (1 : ℝ) p).sub (hasFDerivAt_fst (𝕜 := ℝ) (E := ℝ) (F := ℝ) (p := p))).sub
        (hasFDerivAt_snd (𝕜 := ℝ) (E := ℝ) (F := ℝ) (p := p))
      have h1 : (0 - ContinuousLinearMap.fst ℝ ℝ ℝ - ContinuousLinearMap.snd ℝ ℝ ℝ) = ds3 2 := by
        apply ContinuousLinearMap.ext; intro v; simp [ds3]; ring
      rw [h1] at h
      exact h
  have heff_deriv : ∀ (a : Fin 3) (p : ℝ × ℝ),
      HasFDerivAt (fun q : ℝ × ℝ => effQuantReward Q gradedR3 4 (simplex3 q) a)
        (∑ j : Fin 3, ∑ k : Fin 3, ∑ l : Fin 3,
          ((q3Num a j k l : ℝ) / 512) •
            ((simplex3 p k * simplex3 p l) • ds3 j +
             (simplex3 p j * simplex3 p l) • ds3 k +
             (simplex3 p j * simplex3 p k) • ds3 l)) p := by
    intro a p
    have hfun : (fun q : ℝ × ℝ => effQuantReward Q gradedR3 4 (simplex3 q) a) =
        fun q => ∑ j : Fin 3, ∑ k : Fin 3, ∑ l : Fin 3,
          ((q3Num a j k l : ℝ) / 512) * (simplex3 q j * (simplex3 q k * simplex3 q l)) := by
      funext q
      rw [effQuantReward_four_eq]
      refine Finset.sum_congr rfl fun j _ => Finset.sum_congr rfl fun k _ =>
        Finset.sum_congr rfl fun l _ => by rw [hQeq a j k l]
    rw [hfun]
    exact hasFDerivAt_trilinear_sum (fun j k l => (q3Num a j k l : ℝ) / 512)
      simplex3 ds3 p (hs3_deriv p)
  have hF0_deriv : HasFDerivAt F₀
      ((∑ j : Fin 3, ∑ k : Fin 3, ∑ l : Fin 3,
          ((q3Num 0 j k l : ℝ) / 512) •
            ((simplex3 (1 / 3, 1 / 3) k * simplex3 (1 / 3, 1 / 3) l) • ds3 j +
             (simplex3 (1 / 3, 1 / 3) j * simplex3 (1 / 3, 1 / 3) l) • ds3 k +
             (simplex3 (1 / 3, 1 / 3) j * simplex3 (1 / 3, 1 / 3) k) • ds3 l)) -
       (∑ j : Fin 3, ∑ k : Fin 3, ∑ l : Fin 3,
          ((q3Num 2 j k l : ℝ) / 512) •
            ((simplex3 (1 / 3, 1 / 3) k * simplex3 (1 / 3, 1 / 3) l) • ds3 j +
             (simplex3 (1 / 3, 1 / 3) j * simplex3 (1 / 3, 1 / 3) l) • ds3 k +
             (simplex3 (1 / 3, 1 / 3) j * simplex3 (1 / 3, 1 / 3) k) • ds3 l))) (1 / 3, 1 / 3) :=
    (heff_deriv 0 (1 / 3, 1 / 3)).sub (heff_deriv 2 (1 / 3, 1 / 3))
  have hF1_deriv : HasFDerivAt F₁
      ((∑ j : Fin 3, ∑ k : Fin 3, ∑ l : Fin 3,
          ((q3Num 1 j k l : ℝ) / 512) •
            ((simplex3 (1 / 3, 1 / 3) k * simplex3 (1 / 3, 1 / 3) l) • ds3 j +
             (simplex3 (1 / 3, 1 / 3) j * simplex3 (1 / 3, 1 / 3) l) • ds3 k +
             (simplex3 (1 / 3, 1 / 3) j * simplex3 (1 / 3, 1 / 3) k) • ds3 l)) -
       (∑ j : Fin 3, ∑ k : Fin 3, ∑ l : Fin 3,
          ((q3Num 2 j k l : ℝ) / 512) •
            ((simplex3 (1 / 3, 1 / 3) k * simplex3 (1 / 3, 1 / 3) l) • ds3 j +
             (simplex3 (1 / 3, 1 / 3) j * simplex3 (1 / 3, 1 / 3) l) • ds3 k +
             (simplex3 (1 / 3, 1 / 3) j * simplex3 (1 / 3, 1 / 3) k) • ds3 l))) (1 / 3, 1 / 3) :=
    (heff_deriv 1 (1 / 3, 1 / 3)).sub (heff_deriv 2 (1 / 3, 1 / 3))
  have hunif : ∀ i : Fin 3, simplex3 (1 / 3, 1 / 3) i = 1 / 3 := by
    intro i; fin_cases i <;> norm_num [simplex3]
  have hds3_e0 : ∀ i : Fin 3, ds3 i (1, 0) = (d3Int i 0 : ℝ) := by
    intro i; fin_cases i <;> norm_num [ds3, d3Int]
  have hds3_e1 : ∀ i : Fin 3, ds3 i (0, 1) = (d3Int i 1 : ℝ) := by
    intro i; fin_cases i <;> norm_num [ds3, d3Int]
  have hcurl_simplex :
      fderiv ℝ F₁ (1 / 3, 1 / 3) (1, 0) - fderiv ℝ F₀ (1 / 3, 1 / 3) (0, 1) = 1 / 256 := by
    rw [hF1_deriv.fderiv, hF0_deriv.fderiv]
    simp only [FunLike.coe_sub, Pi.sub_apply, FunLike.coe_sum, Finset.sum_apply,
      FunLike.coe_smul, Pi.smul_apply, FunLike.coe_add, Pi.add_apply, smul_eq_mul,
      hunif, hds3_e0, hds3_e1]
    have hnum_cast : (curl3Num : ℝ) = 18 := by exact_mod_cast curl3Num_eq
    have hsum_eq :
        ((∑ j : Fin 3, ∑ k : Fin 3, ∑ l : Fin 3,
            (q3Num 1 j k l : ℝ) / 512 *
              ((1 / 3 * (1 / 3)) * (d3Int j 0 : ℝ) + (1 / 3 * (1 / 3)) * (d3Int k 0 : ℝ) +
                (1 / 3 * (1 / 3)) * (d3Int l 0 : ℝ))) -
          (∑ j : Fin 3, ∑ k : Fin 3, ∑ l : Fin 3,
            (q3Num 2 j k l : ℝ) / 512 *
              ((1 / 3 * (1 / 3)) * (d3Int j 0 : ℝ) + (1 / 3 * (1 / 3)) * (d3Int k 0 : ℝ) +
                (1 / 3 * (1 / 3)) * (d3Int l 0 : ℝ)))) -
        ((∑ j : Fin 3, ∑ k : Fin 3, ∑ l : Fin 3,
            (q3Num 0 j k l : ℝ) / 512 *
              ((1 / 3 * (1 / 3)) * (d3Int j 1 : ℝ) + (1 / 3 * (1 / 3)) * (d3Int k 1 : ℝ) +
                (1 / 3 * (1 / 3)) * (d3Int l 1 : ℝ))) -
          (∑ j : Fin 3, ∑ k : Fin 3, ∑ l : Fin 3,
            (q3Num 2 j k l : ℝ) / 512 *
              ((1 / 3 * (1 / 3)) * (d3Int j 1 : ℝ) + (1 / 3 * (1 / 3)) * (d3Int k 1 : ℝ) +
                (1 / 3 * (1 / 3)) * (d3Int l 1 : ℝ)))) =
        (curl3Num : ℝ) / 4608 := by
      unfold curl3Num
      push_cast
      rw [eq_div_iff (by norm_num : (4608 : ℝ) ≠ 0)]
      simp only [← Finset.sum_sub_distrib, Finset.sum_mul]
      refine Finset.sum_congr rfl fun j _ => Finset.sum_congr rfl fun k _ =>
        Finset.sum_congr rfl fun l _ => by ring
    rw [hsum_eq, hnum_cast]
    norm_num
  -- 3. Express `ω` globally as the pullback of `(F₀, F₁)` along `softmax3`
  have hω_eq : ω = fun θ : ℝ × ℝ =>
      F₀ (softmax3 θ 0, softmax3 θ 1) • fderiv ℝ (fun θ' => softmax3 θ' 0) θ +
      F₁ (softmax3 θ 0, softmax3 θ 1) • fderiv ℝ (fun θ' => softmax3 θ' 1) θ := by
    funext θ
    have hpos : ∀ a : Fin 3, 0 < softmax3 θ a := by
      intro a
      have hZ := softmax3_denom_pos θ
      fin_cases a <;> simp only [softmax3] <;> positivity
    have hdiff : ∀ a : Fin 3, DifferentiableAt ℝ (fun θ' => softmax3 θ' a) θ :=
      fun a => (softmax3_contDiff a).differentiable two_ne_zero θ
    have hsum_nhds : ∀ᶠ θ' in 𝓝 θ, ∑ a : Fin 3, softmax3 θ' a = 1 :=
      Filter.Eventually.of_forall softmax3_sum_eq_one
    have hS0 : ∑ a : Fin 3, fderiv ℝ (fun θ' => softmax3 θ' a) θ = 0 := by
      have h := expected_score_eq_zero hpos hdiff hsum_nhds
      simpa [score_mul_prob (hpos _) (hdiff _)] using h
    have hd2 : fderiv ℝ (fun θ' => softmax3 θ' 2) θ =
        -(fderiv ℝ (fun θ' => softmax3 θ' 0) θ + fderiv ℝ (fun θ' => softmax3 θ' 1) θ) := by
      rw [Fin.sum_univ_three] at hS0
      exact eq_neg_of_add_eq_zero_right (by simpa [add_assoc] using hS0)
    have hsimp : softmax3 θ = simplex3 (softmax3 θ 0, softmax3 θ 1) := by
      funext a
      have htot := softmax3_sum_eq_one θ
      rw [Fin.sum_univ_three] at htot
      fin_cases a
      · rfl
      · rfl
      · change softmax3 θ 2 = 1 - softmax3 θ 0 - softmax3 θ 1
        linarith
    dsimp only [ω, F₀, F₁]
    rw [expectedGroupGrad_quantLOO (by omega : 2 ≤ 4) softmax3 Q gradedR3 θ hpos hdiff,
      Fin.sum_univ_three, hd2]
    conv_lhs => rw [hsimp]
    apply ContinuousLinearMap.ext
    intro v
    simp only [FunLike.coe_add, FunLike.coe_neg, FunLike.coe_smul,
      Pi.add_apply, Pi.neg_apply, Pi.smul_apply, smul_eq_mul]
    ring
  -- 4. Pull back the curl via `pullback_2d_curl` at `(0, 0)`
  have hsm0_zero : softmax3 (0, 0) 0 = 1 / 3 := by norm_num [softmax3]
  have hsm1_zero : softmax3 (0, 0) 1 = 1 / 3 := by norm_num [softmax3]
  have hF0_diff_pt : DifferentiableAt ℝ F₀ (softmax3 (0, 0) 0, softmax3 (0, 0) 1) := by
    rw [hsm0_zero, hsm1_zero]; exact hF0_deriv.differentiableAt
  have hF1_diff_pt : DifferentiableAt ℝ F₁ (softmax3 (0, 0) 0, softmax3 (0, 0) 1) := by
    rw [hsm0_zero, hsm1_zero]; exact hF1_deriv.differentiableAt
  have hpb := pullback_2d_curl
    (fun θ : ℝ × ℝ => softmax3 θ 0) (fun θ : ℝ × ℝ => softmax3 θ 1)
    F₀ F₁ (0, 0) (1, 0) (0, 1)
    (softmax3_contDiff 0).contDiffAt (softmax3_contDiff 1).contDiffAt
    hF0_diff_pt hF1_diff_pt
  have hcurl_softmax :
      fderiv ℝ ω (0, 0) (1, 0) (0, 1) - fderiv ℝ ω (0, 0) (0, 1) (1, 0) = 1 / 6912 := by
    rw [hω_eq, hpb.2, hsm0_zero, hsm1_zero, hcurl_simplex]
    obtain ⟨d00, d01, d10, d11⟩ := softmax3_fderiv_zero
    rw [d00, d01, d10, d11]
    norm_num
  have hno_pot : ¬ ∃ U : ℝ × ℝ → ℝ, ContDiffAt ℝ 2 U (0, 0) ∧
      ∀ᶠ θ' in 𝓝 (0, 0), fderiv ℝ U θ' = ω θ' :=
    schwarz_nonexact_obstruction ω (0, 0) (1, 0) (0, 1) (by linarith [hcurl_softmax])
  exact ⟨hQeq, hcurl_simplex, hcurl_softmax, hno_pot⟩

/-- Direct instantiation for canonical `rn8 : ℝ → ℝ` (satisfying `IsRNE8Pos`, `rn8 (-x) = -rn8 x`,
and `rn8 0 = 0`). -/
theorem W4_1b_rn8_GradedCurlObstruction :
    (rn8 0 = 0) ∧
    (∀ x : ℝ, rn8 (-x) = -rn8 x) ∧
    (∀ x : ℝ, 0 < x → IsRNE8Pos x (rn8 x)) ∧
    let F₀ : ℝ × ℝ → ℝ := fun p =>
      effQuantReward rn8 gradedR3 4 (simplex3 p) 0 - effQuantReward rn8 gradedR3 4 (simplex3 p) 2
    let F₁ : ℝ × ℝ → ℝ := fun p =>
      effQuantReward rn8 gradedR3 4 (simplex3 p) 1 - effQuantReward rn8 gradedR3 4 (simplex3 p) 2
    let ω : ℝ × ℝ → (ℝ × ℝ →L[ℝ] ℝ) := fun θ =>
      expectedGroupGrad (G := 4) softmax3 (quantLOOAdv (G := 4) rn8 gradedR3) θ
    (fderiv ℝ F₁ (1 / 3, 1 / 3) (1, 0) - fderiv ℝ F₀ (1 / 3, 1 / 3) (0, 1) = 1 / 256) ∧
    (fderiv ℝ ω (0, 0) (1, 0) (0, 1) - fderiv ℝ ω (0, 0) (0, 1) (1, 0) = 1 / 6912) ∧
    (¬ ∃ U : ℝ × ℝ → ℝ, ContDiffAt ℝ 2 U (0, 0) ∧
        ∀ᶠ θ' in 𝓝 (0, 0), fderiv ℝ U θ' = ω θ') := by
  have hpos_rne : ∀ x : ℝ, 0 < x → IsRNE8Pos x (rn8 x) := by
    intro x hx
    rcases rn8_spec x with ⟨h0, _⟩ | ⟨_, hp⟩ | ⟨hneg, _⟩
    · linarith
    · exact hp
    · linarith
  have hmain := W4_1b_BF16RTNGradedCurlObstruction rn8 (fun a j k l => rn8_spec _)
  exact ⟨rn8_zero, rn8_neg, hpos_rne, hmain.2.1, hmain.2.2.1, hmain.2.2.2⟩

end Wave4QuantCurl
