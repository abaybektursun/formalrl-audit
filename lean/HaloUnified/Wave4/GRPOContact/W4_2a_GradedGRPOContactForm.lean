import HaloUnified.Wave4.GRPOContact.Core

open scoped BigOperators Topology

namespace Wave4GRPOContact

/-! ### W4.2a: Exact Graded GRPO Contact-Form Theorem (`ω ∧ dω ≠ 0` Everywhere on `Δ_3°`) -/

/-- Exact `G = 2` unregularized (`ε = 0`) GRPO std-normalized advantage:
`A_GRPO(r₁, r₂) = 0` if `r₁ = r₂`, else `(r₁ - (r₁ + r₂)/2) / (|r₁ - r₂|/2) = sign(r₁ - r₂)`. -/
noncomputable def A_GRPO (r₁ r₂ : ℝ) : ℝ :=
  if r₁ = r₂ then 0 else (r₁ - (r₁ + r₂) / 2) / (|r₁ - r₂| / 2)

/-- Regularized `G = 2` GRPO std-normalized advantage with denominator stabilizer `ε`:
`A_GRPO_eps(r₁, r₂, ε) = ((r₁ - r₂) / 2) / (|r₁ - r₂| / 2 + ε)`. -/
noncomputable def A_GRPO_eps (r₁ r₂ ε : ℝ) : ℝ :=
  ((r₁ - r₂) / 2) / (|r₁ - r₂| / 2 + ε)

/-- `G = 2` GRPO advantage lifted to a 2-rollout group for reward `R : Ω → ℝ`. -/
noncomputable def grpo2Adv {Ω : Type*} (R : Ω → ℝ) : Fin 2 → (Fin 2 → Ω) → ℝ :=
  pairAdv (fun ω₁ ω₂ => A_GRPO (R ω₁) (R ω₂))

/-- Regularized `G = 2` GRPO advantage lifted to a 2-rollout group for reward `R : Ω → ℝ`. -/
noncomputable def grpo2EpsAdv {Ω : Type*} (R : Ω → ℝ) (ε : ℝ) : Fin 2 → (Fin 2 → Ω) → ℝ :=
  pairAdv (fun ω₁ ω₂ => A_GRPO_eps (R ω₁) (R ω₂) ε)

/-- Standard basis vectors of free simplex coordinates `ℝ³ = Fin 3 → ℝ`. -/
def e0 : Fin 3 → ℝ := Pi.single (0 : Fin 3) (1 : ℝ)
def e1 : Fin 3 → ℝ := Pi.single (1 : Fin 3) (1 : ℝ)
def e2 : Fin 3 → ℝ := Pi.single (2 : Fin 3) (1 : ℝ)

/-- Pfaffian of a `4 × 4` matrix `M : Fin 4 → Fin 4 → ℝ`. -/
def pfaffian4 (M : Fin 4 → Fin 4 → ℝ) : ℝ :=
  M 0 1 * M 2 3 - M 0 2 * M 1 3 + M 0 3 * M 1 2

/-! #### Algebraic Properties of `A_GRPO` and `A_GRPO_eps` -/

lemma A_GRPO_self (r : ℝ) : A_GRPO r r = 0 := by
  simp [A_GRPO]

lemma A_GRPO_eq_one {r₁ r₂ : ℝ} (h : r₂ < r₁) : A_GRPO r₁ r₂ = 1 := by
  have hne : r₁ ≠ r₂ := ne_of_gt h
  have hpos : 0 < r₁ - r₂ := sub_pos.mpr h
  simp only [A_GRPO, hne, ↓reduceIte, abs_of_pos hpos]
  have hden : (r₁ - r₂) / 2 ≠ 0 := by linarith
  have hnum : r₁ - (r₁ + r₂) / 2 = (r₁ - r₂) / 2 := by ring
  rw [hnum, div_self hden]

lemma A_GRPO_eq_neg_one {r₁ r₂ : ℝ} (h : r₁ < r₂) : A_GRPO r₁ r₂ = -1 := by
  have hne : r₁ ≠ r₂ := ne_of_lt h
  have hneg : r₁ - r₂ < 0 := sub_neg.mpr h
  simp only [A_GRPO, hne, ↓reduceIte, abs_of_neg hneg]
  have hden : -(r₁ - r₂) / 2 ≠ 0 := by linarith
  have hnum : r₁ - (r₁ + r₂) / 2 = -(-(r₁ - r₂) / 2) := by ring
  rw [hnum, neg_div, div_self hden]

lemma A_GRPO_skew (r₁ r₂ : ℝ) : A_GRPO r₁ r₂ = -A_GRPO r₂ r₁ := by
  rcases lt_trichotomy r₁ r₂ with h | rfl | h
  · rw [A_GRPO_eq_neg_one h, A_GRPO_eq_one h]
  · simp [A_GRPO_self]
  · rw [A_GRPO_eq_one h, A_GRPO_eq_neg_one h]; norm_num

lemma A_GRPO_eps_self (r ε : ℝ) : A_GRPO_eps r r ε = 0 := by
  simp [A_GRPO_eps]

lemma A_GRPO_eps_skew (r₁ r₂ ε : ℝ) : A_GRPO_eps r₁ r₂ ε = -A_GRPO_eps r₂ r₁ ε := by
  unfold A_GRPO_eps
  rw [abs_sub_comm r₁ r₂]
  ring

lemma A_GRPO_eps_of_lt {r₁ r₂ ε : ℝ} (h : r₁ < r₂) :
    A_GRPO_eps r₁ r₂ ε = -((r₂ - r₁) / (r₂ - r₁ + 2 * ε)) := by
  unfold A_GRPO_eps
  have hneg : r₁ - r₂ < 0 := sub_neg.mpr h
  rw [abs_of_neg hneg]
  have h1 : -(r₁ - r₂) / 2 + ε = (r₂ - r₁ + 2 * ε) / 2 := by ring
  have h2 : (r₁ - r₂) / 2 = -((r₂ - r₁) / 2) := by ring
  rw [h1, h2, neg_div, div_div_div_cancel_right₀ (by norm_num : (2 : ℝ) ≠ 0)]

lemma A_GRPO_eps_zero_eq (r₁ r₂ : ℝ) : A_GRPO_eps r₁ r₂ 0 = A_GRPO r₁ r₂ := by
  rcases lt_trichotomy r₁ r₂ with h | rfl | h
  · rw [A_GRPO_eq_neg_one h, A_GRPO_eps_of_lt h]
    have hpos : r₂ - r₁ ≠ 0 := ne_of_gt (sub_pos.mpr h)
    simp [hpos]
  · simp [A_GRPO_eps_self, A_GRPO_self]
  · rw [A_GRPO_eps_skew, A_GRPO_skew, A_GRPO_eq_neg_one h, A_GRPO_eps_of_lt h]
    have hpos : r₁ - r₂ ≠ 0 := ne_of_gt (sub_pos.mpr h)
    simp [hpos]

/-! #### Componentwise Derivative Helper -/

lemma fderiv_oneForm_eval_eq {E : Type*} [NormedAddCommGroup E] [NormedSpace ℝ E]
    {ω : E → (E →L[ℝ] ℝ)} {Dω : E →L[ℝ] (E →L[ℝ] ℝ)} {x : E}
    (hω : HasFDerivAt ω Dω x) (u v : E) :
    fderiv ℝ (fun x' => ω x' v) x u = fderiv ℝ ω x u v := by
  have hev : HasFDerivAt (fun x' => ω x' v) ((ContinuousLinearMap.apply ℝ ℝ v).comp Dω) x :=
    (ContinuousLinearMap.apply ℝ ℝ v).hasFDerivAt.comp x hω
  rw [hev.fderiv, hω.fderiv]
  rfl

/-! #### General `4 × 4` Skew-Matrix Pfaffian Contact-Form Identity on `Δ_3°` -/

lemma pSimplex3_vals (x : Fin 3 → ℝ) :
    pSimplex x (0 : Fin 4) = x 0 ∧
    pSimplex x (1 : Fin 4) = x 1 ∧
    pSimplex x (2 : Fin 4) = x 2 ∧
    pSimplex x (3 : Fin 4) = 1 - x 0 - x 1 - x 2 := by
  refine ⟨?_, ?_, ?_, ?_⟩
  · exact pSimplex_castSucc x 0
  · exact pSimplex_castSucc x 1
  · exact pSimplex_castSucc x 2
  · change pSimplex x (Fin.last 3) = _
    rw [pSimplex_last, Fin.sum_univ_three]
    ring

/-- **General Skew-Matrix Pfaffian Contact Theorem on `Δ_3°`**:
For ANY skew-symmetric `4 × 4` pairwise advantage matrix `M` (`M i j = -M j i`),
the exterior derivative `dω` is constant on `Δ_3°` and the Frobenius 3-form `ω ∧ dω` is
CONSTANT EVERYWHERE on `Δ_3°` and equals `-2 * pfaffian4 M`! -/
theorem skew4_frobenius_eq_neg_two_pfaffian
    (M : Fin 4 → Fin 4 → ℝ) (hskew : ∀ i j, M i j = -M j i)
    {x : Fin 3 → ℝ} (hx : inOpenSimplex x) :
    let ω := expectedGroupGrad pSimplex (pairAdv M)
    (fderiv ℝ ω x e0 e1 - fderiv ℝ ω x e1 e0 = 2 * (M 1 0 + M 0 3 + M 3 1)) ∧
    (fderiv ℝ ω x e0 e2 - fderiv ℝ ω x e2 e0 = 2 * (M 2 0 + M 0 3 + M 3 2)) ∧
    (fderiv ℝ ω x e1 e2 - fderiv ℝ ω x e2 e1 = 2 * (M 2 1 + M 1 3 + M 3 2)) ∧
    (ω x e0 * (fderiv ℝ ω x e1 e2 - fderiv ℝ ω x e2 e1) +
     ω x e1 * (fderiv ℝ ω x e2 e0 - fderiv ℝ ω x e0 e2) +
     ω x e2 * (fderiv ℝ ω x e0 e1 - fderiv ℝ ω x e1 e0) = -2 * pfaffian4 M) := by
  intro ω
  have hD : fderiv ℝ ω x = pairOneFormDeriv M :=
    (expectedGroupGrad_pairAdv_simplex_hasFDerivAt M hx).fderiv
  have hωeq : ω x = pairOneForm M x := expectedGroupGrad_pairAdv_simplex M hx
  have hdiag : ∀ i : Fin 4, M i i = 0 := fun i => by linarith [hskew i i]
  have h00 : M 0 0 = 0 := hdiag 0
  have h11 : M 1 1 = 0 := hdiag 1
  have h22 : M 2 2 = 0 := hdiag 2
  have h33 : M 3 3 = 0 := hdiag 3
  have h10 : M 1 0 = -M 0 1 := hskew 1 0
  have h20 : M 2 0 = -M 0 2 := hskew 2 0
  have h30 : M 3 0 = -M 0 3 := hskew 3 0
  have h21 : M 2 1 = -M 1 2 := hskew 2 1
  have h31 : M 3 1 = -M 1 3 := hskew 3 1
  have h32 : M 3 2 = -M 2 3 := hskew 3 2
  have hc01 : fderiv ℝ ω x e0 e1 - fderiv ℝ ω x e1 e0 = 2 * (M 1 0 + M 0 3 + M 3 1) := by
    rw [hD]
    have hc := pairOneFormDeriv_curl_single M (0 : Fin 3) (1 : Fin 3)
    change pairOneFormDeriv M e0 e1 - pairOneFormDeriv M e1 e0 = _ at hc
    rw [hc]
    change (M 1 0 - M 0 1) + (M 0 3 - M 3 0) + (M 3 1 - M 1 3) = _
    linarith [h10, h30, h31]
  have hc02 : fderiv ℝ ω x e0 e2 - fderiv ℝ ω x e2 e0 = 2 * (M 2 0 + M 0 3 + M 3 2) := by
    rw [hD]
    have hc := pairOneFormDeriv_curl_single M (0 : Fin 3) (2 : Fin 3)
    change pairOneFormDeriv M e0 e2 - pairOneFormDeriv M e2 e0 = _ at hc
    rw [hc]
    change (M 2 0 - M 0 2) + (M 0 3 - M 3 0) + (M 3 2 - M 2 3) = _
    linarith [h20, h30, h32]
  have hc12 : fderiv ℝ ω x e1 e2 - fderiv ℝ ω x e2 e1 = 2 * (M 2 1 + M 1 3 + M 3 2) := by
    rw [hD]
    have hc := pairOneFormDeriv_curl_single M (1 : Fin 3) (2 : Fin 3)
    change pairOneFormDeriv M e1 e2 - pairOneFormDeriv M e2 e1 = _ at hc
    rw [hc]
    change (M 2 1 - M 1 2) + (M 1 3 - M 3 1) + (M 3 2 - M 2 3) = _
    linarith [h21, h31, h32]
  have hc20 : fderiv ℝ ω x e2 e0 - fderiv ℝ ω x e0 e2 = -(2 * (M 2 0 + M 0 3 + M 3 2)) := by
    linarith [hc02]
  obtain ⟨hp0, hp1, hp2, hp3⟩ := pSimplex3_vals x
  have hω0 : ω x e0 =
      (M 0 0 - M 3 0) * x 0 + (M 0 1 - M 3 1) * x 1 + (M 0 2 - M 3 2) * x 2 +
      (M 0 3 - M 3 3) * (1 - x 0 - x 1 - x 2) := by
    rw [hωeq]; unfold e0; rw [pairOneForm_apply_single, Fin.sum_univ_four]
    rw [hp0, hp1, hp2, hp3]; rfl
  have hω1 : ω x e1 =
      (M 1 0 - M 3 0) * x 0 + (M 1 1 - M 3 1) * x 1 + (M 1 2 - M 3 2) * x 2 +
      (M 1 3 - M 3 3) * (1 - x 0 - x 1 - x 2) := by
    rw [hωeq]; unfold e1; rw [pairOneForm_apply_single, Fin.sum_univ_four]
    rw [hp0, hp1, hp2, hp3]; rfl
  have hω2 : ω x e2 =
      (M 2 0 - M 3 0) * x 0 + (M 2 1 - M 3 1) * x 1 + (M 2 2 - M 3 2) * x 2 +
      (M 2 3 - M 3 3) * (1 - x 0 - x 1 - x 2) := by
    rw [hωeq]; unfold e2; rw [pairOneForm_apply_single, Fin.sum_univ_four]
    rw [hp0, hp1, hp2, hp3]; rfl
  refine ⟨hc01, hc02, hc12, ?_⟩
  rw [hω0, hω1, hω2, hc12, hc20, hc01]
  unfold pfaffian4
  rw [h00, h11, h22, h33, h10, h20, h30, h21, h31, h32]
  ring

/-! #### Main Theorem W4.2a: Exact Graded GRPO Contact-Form Theorem (`ε = 0`) -/

/-- **W4.2a Exact Graded GRPO Contact-Form Theorem**:
For ANY strictly ordered 4-level rewards `R 0 < R 1 < R 2 < R 3` and EVERY interior point
`x ∈ Δ_3°`, letting `ω = expectedGroupGrad pSimplex (grpo2Adv R)`:
- (a) Exact closed-form components:
      `ω x e0 = -1 - x 1 - x 2`, `ω x e1 = x 0 - x 2 - 1`, `ω x e2 = x 0 + x 1 - 1`;
- (b) Exact constant exterior derivative `dω = 2 (dp₀∧dp₁ + dp₀∧dp₂ + dp₁∧dp₂)` everywhere:
      `∂₀ω₁ - ∂₁ω₀ = 2`, `∂₀ω₂ - ∂₂ω₀ = 2`, `∂₁ω₂ - ∂₂ω₁ = 2` (both as `fderiv ω` and componentwise);
- (c) Exact Frobenius contact 3-form identity:
      `ω₀(∂₁ω₂ - ∂₂ω₁) + ω₁(∂₂ω₀ - ∂₀ω₂) + ω₂(∂₀ω₁ - ∂₁ω₀) = -2 ≠ 0` EVERYWHERE on `Δ_3°`;
- (d) Complete non-integrability via Schwarz symmetry:
      NO `C^2` scalar potential `U` AND NO differentiable nonzero (in particular positive `C^2`)
      integrating factor `λ` (`λ • ω = dU`) exists on ANY open neighborhood of ANY point in `Δ_3°`! -/
theorem W4_2a_GradedGRPOContactFormTheorem
    (R : Fin 4 → ℝ) (h01 : R 0 < R 1) (h12 : R 1 < R 2) (h23 : R 2 < R 3)
    {x : Fin 3 → ℝ} (hx : inOpenSimplex x) :
    let ω := expectedGroupGrad pSimplex (grpo2Adv R)
    -- (a) Exact closed-form 1-form components
    (ω x e0 = -1 - x 1 - x 2 ∧
     ω x e1 = x 0 - x 2 - 1 ∧
     ω x e2 = x 0 + x 1 - 1) ∧
    -- (b) Exact exterior derivative `dω` (both operator and coordinatewise directional derivatives)
    (fderiv ℝ ω x e0 e1 - fderiv ℝ ω x e1 e0 = 2 ∧
     fderiv ℝ ω x e0 e2 - fderiv ℝ ω x e2 e0 = 2 ∧
     fderiv ℝ ω x e1 e2 - fderiv ℝ ω x e2 e1 = 2 ∧
     fderiv ℝ (fun x' => ω x' e1) x e0 - fderiv ℝ (fun x' => ω x' e0) x e1 = 2 ∧
     fderiv ℝ (fun x' => ω x' e2) x e0 - fderiv ℝ (fun x' => ω x' e0) x e2 = 2 ∧
     fderiv ℝ (fun x' => ω x' e2) x e1 - fderiv ℝ (fun x' => ω x' e1) x e2 = 2) ∧
    -- (c) Exact Frobenius contact 3-form identity = -2 ≠ 0 everywhere on Δ_3°
    (ω x e0 * (fderiv ℝ ω x e1 e2 - fderiv ℝ ω x e2 e1) +
     ω x e1 * (fderiv ℝ ω x e2 e0 - fderiv ℝ ω x e0 e2) +
     ω x e2 * (fderiv ℝ ω x e0 e1 - fderiv ℝ ω x e1 e0) = -2) ∧
    -- (d1) No C^2 scalar potential U on any neighborhood of x
    (¬ ∃ U : (Fin 3 → ℝ) → ℝ, ContDiffAt ℝ 2 U x ∧ ∀ᶠ x' in 𝓝 x, fderiv ℝ U x' = ω x') ∧
    -- (d2) No differentiable nonzero integrating factor λ (in particular no positive C^2 λ)
    (¬ ∃ (lam U : (Fin 3 → ℝ) → ℝ),
        DifferentiableAt ℝ lam x ∧ lam x ≠ 0 ∧ ContDiffAt ℝ 2 U x ∧
        ∀ᶠ x' in 𝓝 x, fderiv ℝ U x' = lam x' • ω x') ∧
    (¬ ∃ (lam U : (Fin 3 → ℝ) → ℝ),
        ContDiffAt ℝ 2 lam x ∧ 0 < lam x ∧ ContDiffAt ℝ 2 U x ∧
        ∀ᶠ x' in 𝓝 x, fderiv ℝ U x' = lam x' • ω x') := by
  intro ω
  let M : Fin 4 → Fin 4 → ℝ := fun i j => A_GRPO (R i) (R j)
  have hskew : ∀ i j, M i j = -M j i := fun i j => A_GRPO_skew (R i) (R j)
  have h02 : R 0 < R 2 := lt_trans h01 h12
  have h03 : R 0 < R 3 := lt_trans h02 h23
  have h13 : R 1 < R 3 := lt_trans h12 h23
  -- Exact entries of M for strictly ordered R 0 < R 1 < R 2 < R 3
  have hM00 : M 0 0 = 0 := A_GRPO_self _
  have hM11 : M 1 1 = 0 := A_GRPO_self _
  have hM22 : M 2 2 = 0 := A_GRPO_self _
  have hM33 : M 3 3 = 0 := A_GRPO_self _
  have hM01 : M 0 1 = -1 := A_GRPO_eq_neg_one h01
  have hM02 : M 0 2 = -1 := A_GRPO_eq_neg_one h02
  have hM03 : M 0 3 = -1 := A_GRPO_eq_neg_one h03
  have hM12 : M 1 2 = -1 := A_GRPO_eq_neg_one h12
  have hM13 : M 1 3 = -1 := A_GRPO_eq_neg_one h13
  have hM23 : M 2 3 = -1 := A_GRPO_eq_neg_one h23
  have hM10 : M 1 0 = 1 := A_GRPO_eq_one h01
  have hM20 : M 2 0 = 1 := A_GRPO_eq_one h02
  have hM30 : M 3 0 = 1 := A_GRPO_eq_one h03
  have hM21 : M 2 1 = 1 := A_GRPO_eq_one h12
  have hM31 : M 3 1 = 1 := A_GRPO_eq_one h13
  have hM32 : M 3 2 = 1 := A_GRPO_eq_one h23
  have hHasF : HasFDerivAt ω (pairOneFormDeriv M) x :=
    expectedGroupGrad_pairAdv_simplex_hasFDerivAt M hx
  have hωeq : ω x = pairOneForm M x := expectedGroupGrad_pairAdv_simplex M hx
  obtain ⟨hp0, hp1, hp2, hp3⟩ := pSimplex3_vals x
  -- (a) Closed-form components
  have hcomp0 : ω x e0 = -1 - x 1 - x 2 := by
    rw [hωeq]; unfold e0; rw [pairOneForm_apply_single, Fin.sum_univ_four]
    rw [hp0, hp1, hp2, hp3]
    change (M 0 0 - M 3 0) * x 0 + (M 0 1 - M 3 1) * x 1 + (M 0 2 - M 3 2) * x 2 +
      (M 0 3 - M 3 3) * (1 - x 0 - x 1 - x 2) = _
    rw [hM00, hM30, hM01, hM31, hM02, hM32, hM03, hM33]; ring
  have hcomp1 : ω x e1 = x 0 - x 2 - 1 := by
    rw [hωeq]; unfold e1; rw [pairOneForm_apply_single, Fin.sum_univ_four]
    rw [hp0, hp1, hp2, hp3]
    change (M 1 0 - M 3 0) * x 0 + (M 1 1 - M 3 1) * x 1 + (M 1 2 - M 3 2) * x 2 +
      (M 1 3 - M 3 3) * (1 - x 0 - x 1 - x 2) = _
    rw [hM10, hM30, hM11, hM31, hM12, hM32, hM13, hM33]; ring
  have hcomp2 : ω x e2 = x 0 + x 1 - 1 := by
    rw [hωeq]; unfold e2; rw [pairOneForm_apply_single, Fin.sum_univ_four]
    rw [hp0, hp1, hp2, hp3]
    change (M 2 0 - M 3 0) * x 0 + (M 2 1 - M 3 1) * x 1 + (M 2 2 - M 3 2) * x 2 +
      (M 2 3 - M 3 3) * (1 - x 0 - x 1 - x 2) = _
    rw [hM20, hM30, hM21, hM31, hM22, hM32, hM23, hM33]; ring
  -- (b) & (c) From the general skew Pfaffian theorem
  have hω_def : ω = expectedGroupGrad pSimplex (pairAdv M) := rfl
  obtain ⟨hc01, hc02, hc12, hfrob⟩ := skew4_frobenius_eq_neg_two_pfaffian M hskew hx
  rw [← hω_def] at hc01 hc02 hc12 hfrob
  have hd01 : fderiv ℝ ω x e0 e1 - fderiv ℝ ω x e1 e0 = 2 := by
    rw [hc01, hM10, hM03, hM31]; norm_num
  have hd02 : fderiv ℝ ω x e0 e2 - fderiv ℝ ω x e2 e0 = 2 := by
    rw [hc02, hM20, hM03, hM32]; norm_num
  have hd12 : fderiv ℝ ω x e1 e2 - fderiv ℝ ω x e2 e1 = 2 := by
    rw [hc12, hM21, hM13, hM32]; norm_num
  have hpf : pfaffian4 M = 1 := by
    unfold pfaffian4; rw [hM01, hM23, hM02, hM13, hM03, hM12]; norm_num
  have hfrob2 :
      ω x e0 * (fderiv ℝ ω x e1 e2 - fderiv ℝ ω x e2 e1) +
      ω x e1 * (fderiv ℝ ω x e2 e0 - fderiv ℝ ω x e0 e2) +
      ω x e2 * (fderiv ℝ ω x e0 e1 - fderiv ℝ ω x e1 e0) = -2 := by
    rw [hfrob, hpf]; norm_num
  -- Coordinatewise directional derivatives match operator fderiv
  have hp01 : fderiv ℝ (fun x' => ω x' e1) x e0 - fderiv ℝ (fun x' => ω x' e0) x e1 = 2 := by
    rw [fderiv_oneForm_eval_eq hHasF e0 e1, fderiv_oneForm_eval_eq hHasF e1 e0, hd01]
  have hp02 : fderiv ℝ (fun x' => ω x' e2) x e0 - fderiv ℝ (fun x' => ω x' e0) x e2 = 2 := by
    rw [fderiv_oneForm_eval_eq hHasF e0 e2, fderiv_oneForm_eval_eq hHasF e2 e0, hd02]
  have hp12 : fderiv ℝ (fun x' => ω x' e2) x e1 - fderiv ℝ (fun x' => ω x' e1) x e2 = 2 := by
    rw [fderiv_oneForm_eval_eq hHasF e1 e2, fderiv_oneForm_eval_eq hHasF e2 e1, hd12]
  -- (d) Non-integrability via Schwarz & Frobenius
  have hnoPot : ¬ ∃ U : (Fin 3 → ℝ) → ℝ, ContDiffAt ℝ 2 U x ∧
      ∀ᶠ x' in 𝓝 x, fderiv ℝ U x' = ω x' := by
    refine nonExact_of_nonzero_curl hHasF (u := e0) (v := e1) ?_
    rw [← hHasF.fderiv]
    intro heq
    linarith [hd01]
  have hnoInt : ¬ ∃ (lam U : (Fin 3 → ℝ) → ℝ),
      DifferentiableAt ℝ lam x ∧ lam x ≠ 0 ∧ ContDiffAt ℝ 2 U x ∧
      ∀ᶠ x' in 𝓝 x, fderiv ℝ U x' = lam x' • ω x' := by
    refine no_integrating_factor_of_nonzero_frobenius hHasF (e0 := e0) (e1 := e1) (e2 := e2) ?_
    rw [← hHasF.fderiv, hfrob2]
    norm_num
  have hnoPosC2Int : ¬ ∃ (lam U : (Fin 3 → ℝ) → ℝ),
      ContDiffAt ℝ 2 lam x ∧ 0 < lam x ∧ ContDiffAt ℝ 2 U x ∧
      ∀ᶠ x' in 𝓝 x, fderiv ℝ U x' = lam x' • ω x' := by
    rintro ⟨lam, U, hlam2, hlampos, hU2, hUeq⟩
    exact hnoInt ⟨lam, U, hlam2.differentiableAt two_ne_zero, ne_of_gt hlampos, hU2, hUeq⟩
  exact ⟨⟨hcomp0, hcomp1, hcomp2⟩, ⟨hd01, hd02, hd12, hp01, hp02, hp12⟩,
    hfrob2, hnoPot, hnoInt, hnoPosC2Int⟩

/-! #### Positive-`ε` Regularized Witness (`ε = 1/2`, `R = ![0, 1, 3, 7]`, `ω ∧ dω ≡ -143/210`) -/

/-- Concrete strictly graded 4-level reward witness `R = (0, 1, 3, 7)`. -/
def witnessR4 : Fin 4 → ℝ := ![0, 1, 3, 7]

/-- **Positive-`ε` Regularized GRPO Contact Witness**:
At `ε = 1/2` and `R = ![0, 1, 3, 7]`, the regularized GRPO 1-form `ω` satisfies
`ω ∧ dω ≡ -143/210 ≠ 0` EVERYWHERE on `Δ_3°`, proving that positive std-stabilizer `ε > 0`
does NOT remove Frobenius non-integrability (Level 2). -/
theorem W4_2a_PositiveEpsWitness {x : Fin 3 → ℝ} (hx : inOpenSimplex x) :
    let ω := expectedGroupGrad pSimplex (grpo2EpsAdv witnessR4 (1 / 2))
    (ω x e0 * (fderiv ℝ ω x e1 e2 - fderiv ℝ ω x e2 e1) +
     ω x e1 * (fderiv ℝ ω x e2 e0 - fderiv ℝ ω x e0 e2) +
     ω x e2 * (fderiv ℝ ω x e0 e1 - fderiv ℝ ω x e1 e0) = -143 / 210) ∧
    (¬ ∃ U : (Fin 3 → ℝ) → ℝ, ContDiffAt ℝ 2 U x ∧ ∀ᶠ x' in 𝓝 x, fderiv ℝ U x' = ω x') ∧
    (¬ ∃ (lam U : (Fin 3 → ℝ) → ℝ),
        DifferentiableAt ℝ lam x ∧ lam x ≠ 0 ∧ ContDiffAt ℝ 2 U x ∧
        ∀ᶠ x' in 𝓝 x, fderiv ℝ U x' = lam x' • ω x') := by
  intro ω
  let M : Fin 4 → Fin 4 → ℝ := fun i j => A_GRPO_eps (witnessR4 i) (witnessR4 j) (1 / 2)
  have hskew : ∀ i j, M i j = -M j i := fun i j => A_GRPO_eps_skew _ _ _
  have hHasF : HasFDerivAt ω (pairOneFormDeriv M) x :=
    expectedGroupGrad_pairAdv_simplex_hasFDerivAt M hx
  have hω_def : ω = expectedGroupGrad pSimplex (pairAdv M) := rfl
  obtain ⟨_, _, _, hfrob⟩ := skew4_frobenius_eq_neg_two_pfaffian M hskew hx
  rw [← hω_def] at hfrob
  have h01 : M 0 1 = -1 / 2 := by
    simp only [M, witnessR4, Matrix.cons_val_zero, Matrix.cons_val_one, A_GRPO_eps]; norm_num
  have h02 : M 0 2 = -3 / 4 := by
    simp only [M, witnessR4, Matrix.cons_val_zero, Matrix.cons_val_two, Matrix.tail_cons,
      Matrix.head_cons, A_GRPO_eps]; norm_num
  have h03 : M 0 3 = -7 / 8 := by
    simp only [M, witnessR4, Matrix.cons_val_zero, Matrix.cons_val_three, Matrix.tail_cons,
      Matrix.head_cons, A_GRPO_eps]; norm_num
  have h12 : M 1 2 = -2 / 3 := by
    simp only [M, witnessR4, Matrix.cons_val_one, Matrix.cons_val_two, Matrix.tail_cons,
      Matrix.head_cons, A_GRPO_eps]; norm_num
  have h13 : M 1 3 = -6 / 7 := by
    simp only [M, witnessR4, Matrix.cons_val_one, Matrix.cons_val_three, Matrix.tail_cons,
      Matrix.head_cons, A_GRPO_eps]; norm_num
  have h23 : M 2 3 = -4 / 5 := by
    simp only [M, witnessR4, Matrix.cons_val_two, Matrix.cons_val_three, Matrix.tail_cons,
      Matrix.head_cons, A_GRPO_eps]; norm_num
  have hpf : pfaffian4 M = 143 / 420 := by
    unfold pfaffian4; rw [h01, h23, h02, h13, h03, h12]; norm_num
  have hfrobVal :
      ω x e0 * (fderiv ℝ ω x e1 e2 - fderiv ℝ ω x e2 e1) +
      ω x e1 * (fderiv ℝ ω x e2 e0 - fderiv ℝ ω x e0 e2) +
      ω x e2 * (fderiv ℝ ω x e0 e1 - fderiv ℝ ω x e1 e0) = -143 / 210 := by
    rw [hfrob, hpf]; norm_num
  have hnoInt : ¬ ∃ (lam U : (Fin 3 → ℝ) → ℝ),
      DifferentiableAt ℝ lam x ∧ lam x ≠ 0 ∧ ContDiffAt ℝ 2 U x ∧
      ∀ᶠ x' in 𝓝 x, fderiv ℝ U x' = lam x' • ω x' := by
    refine no_integrating_factor_of_nonzero_frobenius hHasF (e0 := e0) (e1 := e1) (e2 := e2) ?_
    rw [← hHasF.fderiv, hfrobVal]
    norm_num
  have hnoPot : ¬ ∃ U : (Fin 3 → ℝ) → ℝ, ContDiffAt ℝ 2 U x ∧
      ∀ᶠ x' in 𝓝 x, fderiv ℝ U x' = ω x' := by
    rintro ⟨U, hU2, hUeq⟩
    refine hnoInt ⟨fun _ => 1, U, differentiableAt_const 1, one_ne_zero, hU2, ?_⟩
    filter_upwards [hUeq] with x' hx'
    simpa using hx'
  exact ⟨hfrobVal, hnoPot, hnoInt⟩

/-! #### Bonus Universal Regularized Theorem: ALL `R 0 < R 1 < R 2 < R 3` AND ALL `ε ≥ 0`! -/

/-- **Universal Regularized Graded GRPO Contact Theorem**:
For EVERY strictly ordered reward vector `R 0 < R 1 < R 2 < R 3`, EVERY stabilizer `ε ≥ 0`,
and EVERY interior point `x ∈ Δ_3°`, the Pfaffian `pfaffian4 M_ε` is STRICTLY POSITIVE,
so `ω_ε ∧ dω_ε = -2 * pfaffian4 M_ε < 0` EVERYWHERE on `Δ_3°`.
Hence NO choice of `ε ≥ 0` and NO strictly graded 4-level reward can ever possess a local `C^2`
potential or differentiable nonzero integrating factor anywhere on `Δ_3°`! -/
theorem W4_2a_UniversalRegularizedGRPOContactTheorem
    (R : Fin 4 → ℝ) (h01 : R 0 < R 1) (h12 : R 1 < R 2) (h23 : R 2 < R 3)
    {ε : ℝ} (hε : 0 ≤ ε)
    {x : Fin 3 → ℝ} (hx : inOpenSimplex x) :
    let ω := expectedGroupGrad pSimplex (grpo2EpsAdv R ε)
    (ω x e0 * (fderiv ℝ ω x e1 e2 - fderiv ℝ ω x e2 e1) +
     ω x e1 * (fderiv ℝ ω x e2 e0 - fderiv ℝ ω x e0 e2) +
     ω x e2 * (fderiv ℝ ω x e0 e1 - fderiv ℝ ω x e1 e0) < 0) ∧
    (¬ ∃ U : (Fin 3 → ℝ) → ℝ, ContDiffAt ℝ 2 U x ∧ ∀ᶠ x' in 𝓝 x, fderiv ℝ U x' = ω x') ∧
    (¬ ∃ (lam U : (Fin 3 → ℝ) → ℝ),
        DifferentiableAt ℝ lam x ∧ lam x ≠ 0 ∧ ContDiffAt ℝ 2 U x ∧
        ∀ᶠ x' in 𝓝 x, fderiv ℝ U x' = lam x' • ω x') := by
  intro ω
  let M : Fin 4 → Fin 4 → ℝ := fun i j => A_GRPO_eps (R i) (R j) ε
  have hskew : ∀ i j, M i j = -M j i := fun i j => A_GRPO_eps_skew _ _ _
  have hHasF : HasFDerivAt ω (pairOneFormDeriv M) x :=
    expectedGroupGrad_pairAdv_simplex_hasFDerivAt M hx
  have hω_def : ω = expectedGroupGrad pSimplex (pairAdv M) := rfl
  obtain ⟨_, _, _, hfrob⟩ := skew4_frobenius_eq_neg_two_pfaffian M hskew hx
  rw [← hω_def] at hfrob
  set a : ℝ := R 1 - R 0
  set b : ℝ := R 2 - R 1
  set c : ℝ := R 3 - R 2
  set t : ℝ := 2 * ε
  have ha : 0 < a := sub_pos.mpr h01
  have hb : 0 < b := sub_pos.mpr h12
  have hc : 0 < c := sub_pos.mpr h23
  have ht : 0 ≤ t := by positivity
  have h02 : R 0 < R 2 := lt_trans h01 h12
  have h03 : R 0 < R 3 := lt_trans h02 h23
  have h13 : R 1 < R 3 := lt_trans h12 h23
  have hM01 : M 0 1 = -(a / (a + t)) := by
    simpa [M, a, t] using A_GRPO_eps_of_lt (ε := ε) h01
  have hM23 : M 2 3 = -(c / (c + t)) := by
    simpa [M, c, t] using A_GRPO_eps_of_lt (ε := ε) h23
  have hM02 : M 0 2 = -((a + b) / (a + b + t)) := by
    have hdiff : R 2 - R 0 = a + b := by dsimp [a, b]; ring
    simpa [M, hdiff, t] using A_GRPO_eps_of_lt (ε := ε) h02
  have hM13 : M 1 3 = -((b + c) / (b + c + t)) := by
    have hdiff : R 3 - R 1 = b + c := by dsimp [b, c]; ring
    simpa [M, hdiff, t] using A_GRPO_eps_of_lt (ε := ε) h13
  have hM03 : M 0 3 = -((a + b + c) / (a + b + c + t)) := by
    have hdiff : R 3 - R 0 = a + b + c := by dsimp [a, b, c]; ring
    simpa [M, hdiff, t] using A_GRPO_eps_of_lt (ε := ε) h03
  have hM12 : M 1 2 = -(b / (b + t)) := by
    simpa [M, b, t] using A_GRPO_eps_of_lt (ε := ε) h12
  have hd1 : 0 < a + t := by linarith
  have hd2 : 0 < b + t := by linarith
  have hd3 : 0 < c + t := by linarith
  have hd4 : 0 < a + b + t := by linarith
  have hd5 : 0 < b + c + t := by linarith
  have hd6 : 0 < a + b + c + t := by linarith
  have hpf_pos : 0 < pfaffian4 M := by
    unfold pfaffian4
    rw [hM01, hM23, hM02, hM13, hM03, hM12]
    have hden_pos :
        0 < (a + t) * (b + t) * (c + t) * (a + b + t) * (b + c + t) * (a + b + c + t) := by
      positivity
    have hnum_pos :
        0 < a * b * c * ((a + b + t) * (b + c + t) * (a + b + c + t) +
          t * (a ^ 2 + b ^ 2 + c ^ 2 + t ^ 2 + 2 * a * b + 2 * b * c + a * c +
            2 * a * t + 3 * b * t + 2 * c * t)) := by
      positivity
    have hident :
        -(a / (a + t)) * -(c / (c + t)) - -((a + b) / (a + b + t)) * -((b + c) / (b + c + t)) +
          -((a + b + c) / (a + b + c + t)) * -(b / (b + t)) =
        (a * b * c * ((a + b + t) * (b + c + t) * (a + b + c + t) +
          t * (a ^ 2 + b ^ 2 + c ^ 2 + t ^ 2 + 2 * a * b + 2 * b * c + a * c +
            2 * a * t + 3 * b * t + 2 * c * t))) /
        ((a + t) * (b + t) * (c + t) * (a + b + t) * (b + c + t) * (a + b + c + t)) := by
      field_simp [ne_of_gt hd1, ne_of_gt hd2, ne_of_gt hd3, ne_of_gt hd4, ne_of_gt hd5, ne_of_gt hd6]
      ring
    rw [hident]
    exact div_pos hnum_pos hden_pos
  have hfrobNeg :
      ω x e0 * (fderiv ℝ ω x e1 e2 - fderiv ℝ ω x e2 e1) +
      ω x e1 * (fderiv ℝ ω x e2 e0 - fderiv ℝ ω x e0 e2) +
      ω x e2 * (fderiv ℝ ω x e0 e1 - fderiv ℝ ω x e1 e0) < 0 := by
    rw [hfrob]; linarith
  have hnoInt : ¬ ∃ (lam U : (Fin 3 → ℝ) → ℝ),
      DifferentiableAt ℝ lam x ∧ lam x ≠ 0 ∧ ContDiffAt ℝ 2 U x ∧
      ∀ᶠ x' in 𝓝 x, fderiv ℝ U x' = lam x' • ω x' := by
    refine no_integrating_factor_of_nonzero_frobenius hHasF (e0 := e0) (e1 := e1) (e2 := e2) ?_
    rw [← hHasF.fderiv]
    exact ne_of_lt hfrobNeg
  have hnoPot : ¬ ∃ U : (Fin 3 → ℝ) → ℝ, ContDiffAt ℝ 2 U x ∧
      ∀ᶠ x' in 𝓝 x, fderiv ℝ U x' = ω x' := by
    rintro ⟨U, hU2, hUeq⟩
    refine hnoInt ⟨fun _ => 1, U, differentiableAt_const 1, one_ne_zero, hU2, ?_⟩
    filter_upwards [hUeq] with x' hx'
    simpa using hx'
  exact ⟨hfrobNeg, hnoPot, hnoInt⟩

end Wave4GRPOContact
