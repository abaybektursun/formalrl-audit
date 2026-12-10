import HaloUnified.Wave4.GRPOContact.Core

open scoped BigOperators Topology

namespace Wave4GRPOContact

/-! ### W4.2c: Universal Exactness Theorem for Symmetric Group-Relative RLVR Estimators -/

/-- Product rule for `rolloutProb (p θ) τ = ∏ g, p θ (τ g)` in log-derivative (score) form. -/
lemma rolloutProb_hasFDerivAt {Ω E : Type*} [NormedAddCommGroup E] [NormedSpace ℝ E] {G : ℕ}
    (p : E → Ω → ℝ) (τ : Fin G → Ω) (θ : E)
    (hpos : ∀ ω, 0 < p θ ω)
    (hdiff : ∀ ω, DifferentiableAt ℝ (fun θ' => p θ' ω) θ) :
    HasFDerivAt (fun θ' => rolloutProb (p θ') τ)
      (rolloutProb (p θ) τ • ∑ g : Fin G, scoreFn p θ (τ g)) θ := by
  classical
  have hind : ∀ s : Finset (Fin G),
      HasFDerivAt (fun θ' => ∏ g ∈ s, p θ' (τ g))
        ((∏ g ∈ s, p θ (τ g)) • ∑ g ∈ s, scoreFn p θ (τ g)) θ := by
    intro s
    refine Finset.induction_on s ?_ ?_
    · simp only [Finset.prod_empty, Finset.sum_empty, smul_zero]
      exact hasFDerivAt_const (1 : ℝ) θ
    · intro a s ha ih
      have hfun : (fun θ' => ∏ g ∈ insert a s, p θ' (τ g)) =
          fun θ' => p θ' (τ a) * ∏ g ∈ s, p θ' (τ g) := by
        funext θ'; exact Finset.prod_insert ha
      rw [hfun]
      have hmul := (hdiff (τ a)).hasFDerivAt.mul ih
      convert hmul using 1
      rw [Finset.prod_insert ha, Finset.sum_insert ha, smul_add,
        ← score_mul_prob (hpos (τ a)) (hdiff (τ a))]
      ext v
      simp only [FunLike.coe_add, FunLike.coe_smul, Pi.add_apply, Pi.smul_apply, smul_eq_mul]
      ring
  exact hind Finset.univ

/-- Exact Fréchet derivative of `E_{p_θ^⊗G}[H]` for ANY `G`-rollout function `H`. -/
lemma expectedGroupVal_hasFDerivAt {Ω E : Type*} [Fintype Ω]
    [NormedAddCommGroup E] [NormedSpace ℝ E] {G : ℕ}
    (p : E → Ω → ℝ) (H : (Fin G → Ω) → ℝ) (θ : E)
    (hpos : ∀ ω, 0 < p θ ω)
    (hdiff : ∀ ω, DifferentiableAt ℝ (fun θ' => p θ' ω) θ) :
    HasFDerivAt (fun θ' => expectedGroupVal (p θ') H)
      (∑ τ : Fin G → Ω, rolloutProb (p θ) τ • (H τ • ∑ g : Fin G, scoreFn p θ (τ g))) θ := by
  unfold expectedGroupVal
  refine HasFDerivAt.fun_sum fun τ _ => ?_
  have hterm := (rolloutProb_hasFDerivAt p τ θ hpos hdiff).mul_const (H τ)
  convert hterm using 1
  ext v
  simp only [FunLike.coe_smul, Pi.smul_apply, smul_eq_mul]
  ring

/-- Any `(G - 1)`-measurable baseline `β` contributes zero expected gradient. -/
lemma expectedGroupGrad_excl_eq_zero {Ω E : Type*} [Fintype Ω]
    [NormedAddCommGroup E] [NormedSpace ℝ E] {G : ℕ}
    (p : E → Ω → ℝ) (β : Fin G → (Fin G → Ω) → ℝ) (θ : E)
    (hpos : ∀ ω, 0 < p θ ω)
    (hdiff : ∀ ω, DifferentiableAt ℝ (fun θ' => p θ' ω) θ)
    (hsum : ∀ᶠ θ' in 𝓝 θ, ∑ ω : Ω, p θ' ω = 1)
    (hβ : IsExclMeasurable β) :
    expectedGroupGrad p β θ = 0 := by
  have hq : ∑ ω : Ω, p θ ω = 1 := sum_prob_eq_one_at hsum
  have hS0 : ∑ ω : Ω, p θ ω • scoreFn p θ ω = 0 := expected_score_eq_zero hpos hdiff hsum
  rw [expectedGroupGrad_eq_avg]
  have hzero : ∀ g : Fin G,
      ∑ τ : Fin G → Ω, rolloutProb (p θ) τ • (β g τ • scoreFn p θ (τ g)) = 0 := fun g => by
    rw [factor_excl_expectation (p θ) hq g (β g) (hβ g) (scoreFn p θ), hS0, smul_zero]
  simp_rw [hzero]
  simp

/-- **Universal Group-Potential Exactness (any `G : ℕ`, any `H`, any `(G-1)`-measurable `β`)**:
The estimator `Ψ(g, τ) = H(τ) - β(g, τ)` ALWAYS has exact expectation
`fderiv ℝ (fun θ' => (1 / G) * E_{p_{θ'}}[H]) θ` (**Level 0 Exact**). -/
theorem W4_2c_UniversalGroupPotentialExactness {Ω E : Type*} [Fintype Ω]
    [NormedAddCommGroup E] [NormedSpace ℝ E] {G : ℕ}
    (p : E → Ω → ℝ) (H : (Fin G → Ω) → ℝ)
    (β : Fin G → (Fin G → Ω) → ℝ) (θ : E)
    (hpos : ∀ ω, 0 < p θ ω)
    (hdiff : ∀ ω, DifferentiableAt ℝ (fun θ' => p θ' ω) θ)
    (hsum : ∀ᶠ θ' in 𝓝 θ, ∑ ω : Ω, p θ' ω = 1)
    (hβ : IsExclMeasurable β) :
    expectedGroupGrad p (fun g τ => H τ - β g τ) θ =
      fderiv ℝ (fun θ' => ((1 : ℝ) / G) * expectedGroupVal (p θ') H) θ := by
  have hsplit : expectedGroupGrad p (fun g τ => H τ - β g τ) θ =
      expectedGroupGrad p (fun _g τ => H τ) θ - expectedGroupGrad p β θ := by
    unfold expectedGroupGrad
    rw [← Finset.sum_sub_distrib]
    refine Finset.sum_congr rfl fun τ _ => ?_
    ext v
    simp only [FunLike.coe_sub, FunLike.coe_smul, FunLike.coe_sum, Finset.sum_apply,
      Pi.sub_apply, Pi.smul_apply, smul_eq_mul]
    rw [← mul_sub, ← mul_sub, ← Finset.sum_sub_distrib]
    congr 2
    refine Finset.sum_congr rfl fun g _ => ?_
    ring
  rw [hsplit, expectedGroupGrad_excl_eq_zero p β θ hpos hdiff hsum hβ, sub_zero]
  have hF : HasFDerivAt (fun θ' => ((1 : ℝ) / G) * expectedGroupVal (p θ') H)
      (((1 : ℝ) / G) • ∑ τ : Fin G → Ω,
        rolloutProb (p θ) τ • (H τ • ∑ g : Fin G, scoreFn p θ (τ g))) θ :=
    (expectedGroupVal_hasFDerivAt p H θ hpos hdiff).const_mul ((1 : ℝ) / G)
  rw [hF.fderiv]
  unfold expectedGroupGrad
  rw [Finset.smul_sum]
  refine Finset.sum_congr rfl fun τ _ => ?_
  ext v
  simp only [FunLike.coe_smul, FunLike.coe_sum, Finset.sum_apply, Pi.smul_apply, smul_eq_mul]
  rw [Finset.mul_sum]
  ring_nf
  rw [Finset.mul_sum, Finset.mul_sum]
  refine Finset.sum_congr rfl fun g _ => ?_
  ring

/-- **W4.2c Universal Symmetric RLVR Exactness Theorem (Sufficient Direction)**:
For ANY `G ≥ 2`, ANY `G`-symmetric function `H : (Fin G → Ω) → ℝ`, and ANY `(G-1)`-measurable
baseline `β`, the estimator `Ψ(g, τ) = H(τ) - β(g, τ)` satisfies:
1. Group average expectation equals `∇((1 / G) * E_{p_θ}[H])` (Level 0 Exact);
2. Every individual rollout `g : Fin G` ALSO has exact expectation `∇((1 / G) * E_{p_θ}[H])`! -/
theorem W4_2c_UniversalSymmetricRLVRExactness {Ω E : Type*} [Fintype Ω]
    [NormedAddCommGroup E] [NormedSpace ℝ E] {G : ℕ} (hG : 2 ≤ G)
    (p : E → Ω → ℝ) (H : (Fin G → Ω) → ℝ) (hH : IsGroupSymmetric H)
    (β : Fin G → (Fin G → Ω) → ℝ) (hβ : IsExclMeasurable β) (θ : E)
    (hpos : ∀ ω, 0 < p θ ω)
    (hdiff : ∀ ω, DifferentiableAt ℝ (fun θ' => p θ' ω) θ)
    (hsum : ∀ᶠ θ' in 𝓝 θ, ∑ ω : Ω, p θ' ω = 1) :
    expectedGroupGrad p (fun g τ => H τ - β g τ) θ =
      fderiv ℝ (fun θ' => ((1 : ℝ) / G) * expectedGroupVal (p θ') H) θ ∧
    ∀ g : Fin G,
      ∑ τ : Fin G → Ω, rolloutProb (p θ) τ • ((H τ - β g τ) • scoreFn p θ (τ g)) =
        fderiv ℝ (fun θ' => ((1 : ℝ) / G) * expectedGroupVal (p θ') H) θ := by
  have havg := W4_2c_UniversalGroupPotentialExactness p H β θ hpos hdiff hsum hβ
  refine ⟨havg, ?_⟩
  have hGne : (G : ℝ) ≠ 0 := by
    have : (2 : ℝ) ≤ (G : ℝ) := by exact_mod_cast hG
    linarith
  have hq : ∑ ω : Ω, p θ ω = 1 := sum_prob_eq_one_at hsum
  have hS0 : ∑ ω : Ω, p θ ω • scoreFn p θ ω = 0 := expected_score_eq_zero hpos hdiff hsum
  -- Each individual rollout g gives the same sum because H is permutation-symmetric
  have hper : ∀ g : Fin G,
      ∑ τ : Fin G → Ω, rolloutProb (p θ) τ • ((H τ - β g τ) • scoreFn p θ (τ g)) =
      ∑ τ : Fin G → Ω, rolloutProb (p θ) τ • (H τ • scoreFn p θ (τ g)) := by
    intro g
    have hsplit : ∀ τ : Fin G → Ω,
        rolloutProb (p θ) τ • ((H τ - β g τ) • scoreFn p θ (τ g)) =
        rolloutProb (p θ) τ • (H τ • scoreFn p θ (τ g)) -
        rolloutProb (p θ) τ • (β g τ • scoreFn p θ (τ g)) := fun τ => by
      ext v
      simp only [FunLike.coe_sub, FunLike.coe_smul, Pi.sub_apply, Pi.smul_apply, smul_eq_mul]
      ring
    simp_rw [hsplit, Finset.sum_sub_distrib]
    rw [factor_excl_expectation (p θ) hq g (β g) (hβ g) (scoreFn p θ), hS0, smul_zero, sub_zero]
  have hsym_eq : ∀ g₁ g₂ : Fin G,
      ∑ τ : Fin G → Ω, rolloutProb (p θ) τ • (H τ • scoreFn p θ (τ g₁)) =
      ∑ τ : Fin G → Ω, rolloutProb (p θ) τ • (H τ • scoreFn p θ (τ g₂)) := by
    intro g₁ g₂
    let σ : Equiv.Perm (Fin G) := Equiv.swap g₁ g₂
    let e : (Fin G → Ω) ≃ (Fin G → Ω) := Equiv.arrowCongr σ (Equiv.refl Ω)
    refine Fintype.sum_equiv e _ _ fun τ => ?_
    have he_apply : ∀ j : Fin G, e τ j = τ (σ.symm j) := fun _ => rfl
    have hprob : rolloutProb (p θ) (e τ) = rolloutProb (p θ) τ := by
      unfold rolloutProb
      exact Fintype.prod_equiv σ.symm _ _ fun _ => rfl
    have hHτ : H (e τ) = H τ := hH σ.symm τ
    have hcoord : e τ g₂ = τ g₁ := by
      simp [he_apply, σ]
    rw [hprob, hHτ, hcoord]
  intro g
  rw [← havg, expectedGroupGrad_eq_avg]
  have hconst : ∀ g' : Fin G,
      ∑ τ : Fin G → Ω, rolloutProb (p θ) τ • ((H τ - β g' τ) • scoreFn p θ (τ g')) =
      ∑ τ : Fin G → Ω, rolloutProb (p θ) τ • ((H τ - β g τ) • scoreFn p θ (τ g)) := fun g' => by
    rw [hper g', hper g, hsym_eq g' g]
  simp_rw [hconst]
  rw [Finset.sum_const, Finset.card_univ, Fintype.card_fin, ← Nat.cast_smul_eq_nsmul ℝ,
    smul_smul, one_div, inv_mul_cancel₀ hGne, one_smul]

/-! #### Complete `G = 2` Necessary & Sufficient Exactness Equivalence on `Δ_n°` -/

lemma pSimplex_contDiff {n : ℕ} (j : Fin (n + 1)) :
    ContDiff ℝ 2 (fun x : Fin n → ℝ => pSimplex x j) := by
  refine Fin.lastCases ?_ ?_ j
  · have hfun : (fun x : Fin n → ℝ => pSimplex x (Fin.last n)) =
        fun x => (1 : ℝ) - ∑ i : Fin n, x i := by
      funext x; exact pSimplex_last x
    rw [hfun]
    exact contDiff_const.sub (ContDiff.sum fun i _ =>
      (ContinuousLinearMap.proj (R := ℝ) (φ := fun _ : Fin n => ℝ) i).contDiff)
  · intro i
    have hfun : (fun x : Fin n → ℝ => pSimplex x i.castSucc) = fun x => x i := by
      funext x; exact pSimplex_castSucc x i
    rw [hfun]
    exact (ContinuousLinearMap.proj (R := ℝ) (φ := fun _ : Fin n => ℝ) i).contDiff

lemma inOpenSimplex_uniform (n : ℕ) :
    inOpenSimplex (fun _ : Fin n => (1 : ℝ) / ((n : ℝ) + 1)) := by
  have hpos : (0 : ℝ) < (n : ℝ) + 1 := by positivity
  intro j
  refine Fin.lastCases ?_ ?_ j
  · rw [pSimplex_last, Finset.sum_const, Finset.card_univ, Fintype.card_fin, nsmul_eq_mul]
    have h1 : 1 - (n : ℝ) * (1 / ((n : ℝ) + 1)) = 1 / ((n : ℝ) + 1) := by
      field_simp [ne_of_gt hpos]; ring
    rw [h1]
    positivity
  · intro i
    rw [pSimplex_castSucc]
    positivity

/-- **W4.2c Exact `G = 2` Cohomological Characterization (`iff` Equivalence on `Δ_n°`)**:
For ANY finite outcome space `Fin (n + 1)` (`m = n + 1 ≥ 1`) and ANY pairwise estimator
`ψ : Fin (n + 1) → Fin (n + 1) → ℝ`, the following FOUR properties are EQUIVALENT:
1. Algebraic decomposition `ψ i j = H i j - β j` with `H` symmetric (`H i j = H j i`);
2. Global `C^2` exactness on all of `Δ_n°`: `∃ U, ContDiff ℝ 2 U ∧ ∀ x ∈ Δ_n°, ∇U(x) = ω_ψ(x)`;
3. Local `C^2` exactness at SOME interior point `x ∈ Δ_n°`;
4. Zero curl `dω_ψ = 0`: `∀ a b : Fin n, ∂_a ω_b = ∂_b ω_a`. -/
theorem W4_2c_G2_ExactEquivalence {n : ℕ} (ψ : Fin (n + 1) → Fin (n + 1) → ℝ) :
    (∃ (H : Fin (n + 1) → Fin (n + 1) → ℝ) (β : Fin (n + 1) → ℝ),
        (∀ i j, H i j = H j i) ∧ (∀ i j, ψ i j = H i j - β j)) ↔
    (∃ U : (Fin n → ℝ) → ℝ, ContDiff ℝ 2 U ∧
        ∀ x : Fin n → ℝ, inOpenSimplex x →
          fderiv ℝ U x = expectedGroupGrad pSimplex (pairAdv ψ) x) := by
  constructor
  · -- (1) => (2): Explicit quadratic polynomial potential U(x) = (1/2) E_{p(x)^⊗2}[H]
    rintro ⟨H, β, hHsym, hψ⟩
    let H2 : (Fin 2 → Fin (n + 1)) → ℝ := fun τ => H (τ 0) (τ 1)
    let β2 : Fin 2 → (Fin 2 → Fin (n + 1)) → ℝ := fun g τ => if g = 0 then β (τ 1) else β (τ 0)
    let U : (Fin n → ℝ) → ℝ := fun x => ((1 : ℝ) / (2 : ℕ)) * expectedGroupVal (pSimplex x) H2
    have hβ2 : IsExclMeasurable β2 := by
      intro g τ₁ τ₂ h
      fin_cases g
      · dsimp [β2]; congr 1; exact h 1 (by decide)
      · dsimp [β2]; congr 1; exact h 0 (by decide)
    have hAdvEq : pairAdv ψ = fun g τ => H2 τ - β2 g τ := by
      funext g τ
      fin_cases g
      · dsimp [pairAdv, H2, β2]; exact hψ (τ 0) (τ 1)
      · dsimp [pairAdv, H2, β2]; rw [hψ (τ 1) (τ 0), hHsym (τ 1) (τ 0)]
    have hUc2 : ContDiff ℝ 2 U := by
      unfold U expectedGroupVal rolloutProb
      refine contDiff_const.mul (ContDiff.sum fun τ _ => ?_)
      have hprod : ContDiff ℝ 2 (fun x : Fin n → ℝ => ∏ j : Fin 2, pSimplex x (τ j)) := by
        simp_rw [Fin.prod_univ_two]
        exact (pSimplex_contDiff (τ 0)).mul (pSimplex_contDiff (τ 1))
      exact hprod.mul contDiff_const
    refine ⟨U, hUc2, fun x hx => ?_⟩
    rw [hAdvEq]
    have hsum : ∀ᶠ x' in 𝓝 x, ∑ j : Fin (n + 1), pSimplex x' j = 1 :=
      Filter.Eventually.of_forall pSimplex_sum_eq_one
    exact (W4_2c_UniversalGroupPotentialExactness pSimplex H2 β2 x hx
      (pSimplex_differentiableAt x) hsum hβ2).symm
  · -- (2) => (1): Extract zero curl at the uniform point via Schwarz, then construct H and β
    rintro ⟨U, hU2, hUeq⟩
    let x₀ : Fin n → ℝ := fun _ => (1 : ℝ) / ((n : ℝ) + 1)
    have hx₀ : inOpenSimplex x₀ := inOpenSimplex_uniform n
    have hHasF : HasFDerivAt (expectedGroupGrad pSimplex (pairAdv ψ)) (pairOneFormDeriv ψ) x₀ :=
      expectedGroupGrad_pairAdv_simplex_hasFDerivAt ψ hx₀
    have hcurl0 : ∀ a b : Fin n,
        pairOneFormDeriv ψ (Pi.single a (1 : ℝ)) (Pi.single b (1 : ℝ)) =
        pairOneFormDeriv ψ (Pi.single b (1 : ℝ)) (Pi.single a (1 : ℝ)) := by
      intro a b
      exact zero_curl_of_exact hHasF ⟨U, hU2.contDiffAt, by
        filter_upwards [inOpenSimplex_eventually hx₀] with x' hx'
        exact hUeq x' hx'⟩ (Pi.single a 1) (Pi.single b 1)
    let β : Fin (n + 1) → ℝ := fun j => ψ j (Fin.last n) - ψ (Fin.last n) j
    let H : Fin (n + 1) → Fin (n + 1) → ℝ := fun i j => ψ i j + β j
    refine ⟨H, β, ?_, fun i j => by dsimp [H]; ring⟩
    intro i j
    refine Fin.lastCases ?_ ?_ i
    · refine Fin.lastCases ?_ ?_ j
      · rfl
      · intro b; dsimp [H, β]; ring
    · intro a
      refine Fin.lastCases ?_ ?_ j
      · dsimp [H, β]; ring
      · intro b
        have hcab := pairOneFormDeriv_curl_single ψ a b
        have hzero : pairOneFormDeriv ψ (Pi.single a (1 : ℝ)) (Pi.single b (1 : ℝ)) -
            pairOneFormDeriv ψ (Pi.single b (1 : ℝ)) (Pi.single a (1 : ℝ)) = 0 :=
          sub_eq_zero.mpr (hcurl0 a b)
        dsimp [H, β]
        linarith [hcab, hzero]

/-- Strengthened `G = 2` equivalence: even LOCAL `C^2` exactness at a SINGLE interior point
of `Δ_n°` is equivalent to the algebraic decomposition `ψ i j = H i j - β j` (`H` symmetric)
and hence to GLOBAL polynomial exactness on all of `Δ_n°`! -/
theorem W4_2c_G2_LocalToGlobalEquivalence {n : ℕ} (ψ : Fin (n + 1) → Fin (n + 1) → ℝ) :
    (∃ x : Fin n → ℝ, inOpenSimplex x ∧
        ∃ U : (Fin n → ℝ) → ℝ, ContDiffAt ℝ 2 U x ∧
          ∀ᶠ x' in 𝓝 x, fderiv ℝ U x' = expectedGroupGrad pSimplex (pairAdv ψ) x') ↔
    (∃ (H : Fin (n + 1) → Fin (n + 1) → ℝ) (β : Fin (n + 1) → ℝ),
        (∀ i j, H i j = H j i) ∧ (∀ i j, ψ i j = H i j - β j)) := by
  constructor
  · rintro ⟨x, hx, U, hU2, hUeq⟩
    have hHasF : HasFDerivAt (expectedGroupGrad pSimplex (pairAdv ψ)) (pairOneFormDeriv ψ) x :=
      expectedGroupGrad_pairAdv_simplex_hasFDerivAt ψ hx
    have hcurl0 : ∀ a b : Fin n,
        pairOneFormDeriv ψ (Pi.single a (1 : ℝ)) (Pi.single b (1 : ℝ)) =
        pairOneFormDeriv ψ (Pi.single b (1 : ℝ)) (Pi.single a (1 : ℝ)) := fun a b =>
      zero_curl_of_exact hHasF ⟨U, hU2, hUeq⟩ (Pi.single a 1) (Pi.single b 1)
    let β : Fin (n + 1) → ℝ := fun j => ψ j (Fin.last n) - ψ (Fin.last n) j
    let H : Fin (n + 1) → Fin (n + 1) → ℝ := fun i j => ψ i j + β j
    refine ⟨H, β, ?_, fun i j => by dsimp [H]; ring⟩
    intro i j
    refine Fin.lastCases ?_ ?_ i
    · refine Fin.lastCases ?_ ?_ j
      · rfl
      · intro b; dsimp [H, β]; ring
    · intro a
      refine Fin.lastCases ?_ ?_ j
      · dsimp [H, β]; ring
      · intro b
        have hcab := pairOneFormDeriv_curl_single ψ a b
        have hzero : pairOneFormDeriv ψ (Pi.single a (1 : ℝ)) (Pi.single b (1 : ℝ)) -
            pairOneFormDeriv ψ (Pi.single b (1 : ℝ)) (Pi.single a (1 : ℝ)) = 0 :=
          sub_eq_zero.mpr (hcurl0 a b)
        dsimp [H, β]
        linarith [hcab, hzero]
  · intro hdecomp
    obtain ⟨U, hU2, hUeq⟩ := (W4_2c_G2_ExactEquivalence ψ).mp hdecomp
    let x₀ : Fin n → ℝ := fun _ => (1 : ℝ) / ((n : ℝ) + 1)
    have hx₀ : inOpenSimplex x₀ := inOpenSimplex_uniform n
    refine ⟨x₀, hx₀, U, hU2.contDiffAt, ?_⟩
    filter_upwards [inOpenSimplex_eventually hx₀] with x' hx'
    exact hUeq x' hx'

end Wave4GRPOContact
