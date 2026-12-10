import HaloUnified.Wave5.FablePureMath.R2_Core

open scoped BigOperators Topology

namespace PureMathWave5.R2

/-! # Module E2.2: NegLogProb- and Entropy-Shaped Score Fields — Non-Exactness & Curl Obstruction

Formalizes `Theorem-Ref` Part B §2, §3, §6 (Theorems B1, B2, B5) and `Refutation-Case`:
1. Exact i.i.d. draw expectations:
   - NegLogProb-shaped centered weight `A_surp(g, τ) = (R(τ_g) - b_LOO(g, τ)) * (1 + α * (-log p(τ_g)))`
     (which coincides identically with `A_g + α * sgn(A_g) * (-log p(τ_g))` for `G = 2` and binary `R`)
     yields the exact field `F^S_α(θ) = ∇J(θ) + α * E_p[(R - J) (-log p) ∇log p]`.
   - Predictive-entropy sign-modulated centered weight `A_g + α * sgn(A_g) * H(p)` for ANY `G ≥ 2`
     and binary payoffs yields the exact field `F^P_α(θ) = (1 + α κ_G(J) H(p)) ∇J(θ)`.
2. Exact curl & Schwarz/Clairaut non-exactness obstruction (`ContDiffAt.isSymmSndFDerivAt`):
   - `F^S_α = dΦ_α - α J dH`, hence `dω^S_α(u, v) = α (dH(u) dJ(v) - dH(v) dJ(u))`.
   - `F^P_α = (1 + α κ_G(J) H) dJ`, hence `dω^P_α(u, v) = α κ_G(J) (dH(u) dJ(v) - dH(v) dJ(u))`.
   - Whenever `α ≠ 0` and `dH ∧ dJ ≠ 0`, NO `C²` scalar potential `U` exists on any neighborhood!
3. Concrete `K = 3` expFamily theorem (`Fin 3`, 2 free logits `θ : ℝ × ℝ`):
   - Exact closed-form curl at every `θ : ℝ × ℝ` and every `R : Fin 3 → ℝ`:
     `curl(F^S_α)(θ) = α * p₀ p₁ p₂ * ((R 2 - R 1) θ₁ + (R 0 - R 2) θ₂)`.
   - Exact quantitative witness at `θ₀ = (log 3, log 2)` (`p = (1/2, 1/3, 1/6)`), `R = ![1, 0, 0]`:
     `curl = (α / 36) * log 2 ≠ 0` (`Theorem-Ref` Thm B2(c) & B5(d)).
   - Universal obstruction: for EVERY non-constant payoff `R : Fin 3 → ℝ`, EVERY `α ≠ 0`,
     and EVERY nonempty open set `U ⊆ ℝ × ℝ`, NO `C²` potential exists on `U`! -/

/-! ### 1. NegLogProb-Shaped and Predictive-Entropy-Shaped Centered weight Definitions -/

/-- NegLogProb-weighted centered weight `A_surp(g, τ) = (R(τ_g) - b(g, τ)) * (1 + α * (-log p(τ_g)))`. -/
noncomputable def negLogProbShapedAdv {Ω : Type*} {G : ℕ}
    (p : Ω → ℝ) (R : Ω → ℝ) (b : Fin G → (Fin G → Ω) → ℝ) (α : ℝ)
    (g : Fin G) (τ : Fin G → Ω) : ℝ :=
  (R (τ g) - b g τ) * (1 + α * negLogProb p (τ g))

/-- Sign-form negLogProb-modulated centered weight (`Theorem-Ref` Part B, Variant S):
`Ã_g = A_g + α * sgn(A_g) * (-log p(τ_g))` with LOO baseline `A_g = looAdv R g τ`. -/
noncomputable def negLogProbSignAdv {Ω : Type*} {G : ℕ}
    (p : Ω → ℝ) (R : Ω → ℝ) (α : ℝ) (g : Fin G) (τ : Fin G → Ω) : ℝ :=
  looAdv R g τ + α * sgn (looAdv R g τ) * negLogProb p (τ g)

/-- Sign-form predictive-entropy-modulated centered weight (`Theorem-Ref` Part B, Variant P):
`Ã_g = A_g + α * sgn(A_g) * H(p)` with LOO baseline `A_g = looAdv R g τ`. -/
noncomputable def predictiveEntropySignAdv {Ω : Type*} [Fintype Ω] {G : ℕ}
    (p : Ω → ℝ) (R : Ω → ℝ) (α : ℝ) (g : Fin G) (τ : Fin G → Ω) : ℝ :=
  looAdv R g τ + α * sgn (looAdv R g τ) * shannonEntropy p

/-- Expected negLogProb-shaped score field `F^S_α(θ) = ∇J(θ) + α E_p[(R - J)(-log p) ∇log p]`. -/
noncomputable def negLogProbShapedField {Ω E : Type*} [Fintype Ω]
    [NormedAddCommGroup E] [NormedSpace ℝ E]
    (p : E → Ω → ℝ) (R : Ω → ℝ) (α : ℝ) (θ : E) : E →L[ℝ] ℝ :=
  fderiv ℝ (fun θ' => expectedVal (p θ') R) θ +
    α • ∑ ω : Ω, (p θ ω * ((R ω - expectedVal (p θ) R) * negLogProb (p θ) ω)) • scoreFn p θ ω

/-- Expected predictive-entropy-modulated score field (`Theorem-Ref` Thm B1):
`F^P_α(θ) = (1 + α κ_G(J(θ)) H(p_θ)) • ∇J(θ)`. -/
noncomputable def predictiveEntropyField {Ω E : Type*} [Fintype Ω]
    [NormedAddCommGroup E] [NormedSpace ℝ E]
    (G : ℕ) (p : E → Ω → ℝ) (R : Ω → ℝ) (α : ℝ) (θ : E) : E →L[ℝ] ℝ :=
  (1 + α * kappaG G (expectedVal (p θ) R) * shannonEntropy (p θ)) •
    fderiv ℝ (fun θ' => expectedVal (p θ') R) θ

/-! ### 2. Exact Sample draw Expectation Derivations -/

/-- Exact expectation of negLogProb-weighted LOO REINFORCE for ALL `G ≥ 2` and ALL real `R`:
`E[(1/G) ∑_g (R_g - b_LOO)(1 + α(-log p)) ∇log p] = F^S_α(θ)`. -/
theorem R2_1_NegLogProbGroupExpectation {Ω E : Type*} [Fintype Ω]
    [NormedAddCommGroup E] [NormedSpace ℝ E] {G : ℕ} (hG : 2 ≤ G)
    (p : E → Ω → ℝ) (R : Ω → ℝ) (α : ℝ) (θ : E)
    (hpos : ∀ ω, 0 < p θ ω)
    (hdiff : ∀ ω, DifferentiableAt ℝ (fun θ' => p θ' ω) θ)
    (hsum : ∀ᶠ θ' in 𝓝 θ, ∑ ω : Ω, p θ' ω = 1) :
    expectedGroupGrad (G := G) p (negLogProbShapedAdv (p θ) R (looMean (G := G) R) α) θ =
      negLogProbShapedField p R α θ := by
  have hGne : (G : ℝ) ≠ 0 := by positivity
  have hq : ∑ ω : Ω, p θ ω = 1 := sum_prob_eq_one_at hsum
  have hS0 : ∑ ω : Ω, p θ ω • scoreFn p θ ω = 0 := expected_score_eq_zero hpos hdiff hsum
  have hdR : ∑ ω : Ω, p θ ω • (R ω • scoreFn p θ ω) =
      fderiv ℝ (fun θ' => expectedVal (p θ') R) θ := by
    rw [← expectedVal_fderiv R hpos hdiff]
    refine Finset.sum_congr rfl fun ω _ => by rw [smul_smul]
  have hsingle : ∀ g : Fin G,
      ∑ τ : Fin G → Ω, drawProb (p θ) τ •
        (negLogProbShapedAdv (p θ) R (looMean (G := G) R) α g τ • scoreFn p θ (τ g)) =
      negLogProbShapedField p R α θ := by
    intro g
    have hsplit : ∀ τ : Fin G → Ω,
        drawProb (p θ) τ •
          (negLogProbShapedAdv (p θ) R (looMean (G := G) R) α g τ • scoreFn p θ (τ g)) =
        drawProb (p θ) τ • ((1 : ℝ) • (R (τ g) • scoreFn p θ (τ g))) -
        drawProb (p θ) τ • (looMean (G := G) R g τ • scoreFn p θ (τ g)) +
        drawProb (p θ) τ •
          ((1 : ℝ) • ((α * (R (τ g) * negLogProb (p θ) (τ g))) • scoreFn p θ (τ g))) -
        drawProb (p θ) τ •
          ((α * looMean (G := G) R g τ) • (negLogProb (p θ) (τ g) • scoreFn p θ (τ g))) := by
      intro τ
      ext x
      unfold negLogProbShapedAdv
      simp only [FunLike.coe_sub, FunLike.coe_add, FunLike.coe_smul,
        Pi.sub_apply, Pi.add_apply, Pi.smul_apply, smul_eq_mul]
      ring
    simp only [hsplit, Finset.sum_sub_distrib, Finset.sum_add_distrib]
    rw [factor_excl_expectation (p θ) hq g (fun _ => (1 : ℝ)) (fun _ _ _ => rfl)
        (fun ω => R ω • scoreFn p θ ω)]
    rw [factor_excl_expectation (p θ) hq g (looMean (G := G) R g) (looMean_excl R g) (scoreFn p θ)]
    rw [factor_excl_expectation (p θ) hq g (fun _ => (1 : ℝ)) (fun _ _ _ => rfl)
        (fun ω => (α * (R ω * negLogProb (p θ) ω)) • scoreFn p θ ω)]
    rw [factor_excl_expectation (p θ) hq g (fun τ => α * looMean (G := G) R g τ)
        (fun τ₁ τ₂ h => by rw [looMean_excl R g τ₁ τ₂ h])
        (fun ω => negLogProb (p θ) ω • scoreFn p θ ω)]
    have hEL : ∑ τ : Fin G → Ω, drawProb (p θ) τ * (α * looMean (G := G) R g τ) =
        α * expectedVal (p θ) R := by
      calc ∑ τ : Fin G → Ω, drawProb (p θ) τ * (α * looMean (G := G) R g τ)
          = α * ∑ τ : Fin G → Ω, drawProb (p θ) τ * looMean (G := G) R g τ := by
              rw [Finset.mul_sum]; refine Finset.sum_congr rfl fun τ _ => by ring
        _ = α * expectedVal (p θ) R := by rw [expected_looMean hG (p θ) hq R g]
    simp only [mul_one, sum_drawProb_eq_one (p θ) hq, one_smul, hdR, hS0, smul_zero, sub_zero,
      hEL]
    unfold negLogProbShapedField
    ext x
    simp only [FunLike.coe_sub, FunLike.coe_add, FunLike.coe_sum, FunLike.coe_smul,
      Pi.sub_apply, Pi.add_apply, Finset.sum_apply, Pi.smul_apply, smul_eq_mul]
    rw [add_sub_assoc]
    congr 1
    rw [Finset.mul_sum, Finset.mul_sum, ← Finset.sum_sub_distrib]
    refine Finset.sum_congr rfl fun ω _ => by ring
  unfold expectedGroupGrad
  calc ∑ τ : Fin G → Ω, drawProb (p θ) τ •
        (((1 : ℝ) / G) • ∑ g : Fin G,
          negLogProbShapedAdv (p θ) R (looMean (G := G) R) α g τ • scoreFn p θ (τ g))
      = ((1 : ℝ) / G) • ∑ g : Fin G, ∑ τ : Fin G → Ω, drawProb (p θ) τ •
          (negLogProbShapedAdv (p θ) R (looMean (G := G) R) α g τ • scoreFn p θ (τ g)) := by
          have h1 : ∀ τ : Fin G → Ω,
              drawProb (p θ) τ • (((1 : ℝ) / G) • ∑ g : Fin G,
                negLogProbShapedAdv (p θ) R (looMean (G := G) R) α g τ • scoreFn p θ (τ g)) =
              ((1 : ℝ) / G) • ∑ g : Fin G, drawProb (p θ) τ •
                (negLogProbShapedAdv (p θ) R (looMean (G := G) R) α g τ • scoreFn p θ (τ g)) := by
            intro τ; rw [smul_comm, Finset.smul_sum]
          simp_rw [h1]
          rw [← Finset.smul_sum, Finset.sum_comm]
    _ = ((1 : ℝ) / G) • ∑ _g : Fin G, negLogProbShapedField p R α θ := by
          congr 1; exact Finset.sum_congr rfl fun g _ => hsingle g
    _ = negLogProbShapedField p R α θ := by
          rw [Finset.sum_const, Finset.card_univ, Fintype.card_fin, ← Nat.cast_smul_eq_nsmul ℝ,
            smul_smul, one_div, inv_mul_cancel₀ hGne, one_smul]

/-- For `G = 2` and binary payoffs `R ∈ {0, 1}`, the sign-form negLogProb centered weight
`A_g + α sgn(A_g) (-log p(τ_g))` coincides pointwise with `A_g (1 + α (-log p(τ_g)))`,
so its exact expectation equals `negLogProbShapedField p R α θ`. -/
theorem R2_1_NegLogProbSignG2Expectation {Ω E : Type*} [Fintype Ω]
    [NormedAddCommGroup E] [NormedSpace ℝ E]
    (p : E → Ω → ℝ) (R : Ω → ℝ) (hbin : ∀ ω, R ω = 0 ∨ R ω = 1) (α : ℝ) (θ : E)
    (hpos : ∀ ω, 0 < p θ ω)
    (hdiff : ∀ ω, DifferentiableAt ℝ (fun θ' => p θ' ω) θ)
    (hsum : ∀ᶠ θ' in 𝓝 θ, ∑ ω : Ω, p θ' ω = 1) :
    expectedGroupGrad (G := 2) p (negLogProbSignAdv (G := 2) (p θ) R α) θ =
      negLogProbShapedField p R α θ := by
  have heq : negLogProbSignAdv (G := 2) (p θ) R α =
      negLogProbShapedAdv (G := 2) (p θ) R (looMean (G := 2) R) α := by
    funext g τ
    unfold negLogProbSignAdv negLogProbShapedAdv looAdv looMean
    have hcard : Finset.univ.erase g = {1 - g} := by
      fin_cases g <;> decide
    have hloo : (1 / (((2 : ℕ) : ℝ) - 1)) * ∑ j ∈ Finset.univ.erase g, R (τ j) = R (τ (1 - g)) := by
      rw [hcard, Finset.sum_singleton]; norm_num
    rw [hloo]
    have hsgn : sgn (R (τ g) - R (τ (1 - g))) = R (τ g) - R (τ (1 - g)) := by
      rcases hbin (τ g) with hg | hg <;> rcases hbin (τ (1 - g)) with ho | ho <;>
        simp [hg, ho, sgn]
    rw [hsgn]
    ring
  rw [heq]
  exact R2_1_NegLogProbGroupExpectation (G := 2) le_rfl p R α θ hpos hdiff hsum

/-- Lower bound `1 ≤ κ_G(J)` for all `G ≥ 2` and `J ∈ [0, 1]` (`Theorem-Ref` Part B §7). -/
lemma one_le_kappaG {G : ℕ} (hG : 2 ≤ G) {J : ℝ} (hJ0 : 0 ≤ J) (hJ1 : J ≤ 1) :
    1 ≤ kappaG G J := by
  unfold kappaG
  have h1m0 : 0 ≤ 1 - J := by linarith
  have h1m1 : 1 - J ≤ 1 := by linarith
  have hp1 : J ^ (G - 1) ≤ J := by
    obtain ⟨m, hm⟩ := Nat.exists_eq_succ_of_ne_zero (by omega : G - 1 ≠ 0)
    rw [hm, pow_succ']
    have : J ^ m ≤ 1 := pow_le_one₀ hJ0 hJ1
    nlinarith
  have hp2 : (1 - J) ^ (G - 1) ≤ 1 - J := by
    obtain ⟨m, hm⟩ := Nat.exists_eq_succ_of_ne_zero (by omega : G - 1 ≠ 0)
    rw [hm, pow_succ']
    have : (1 - J) ^ m ≤ 1 := pow_le_one₀ h1m0 h1m1
    nlinarith
  linarith

/-- Product expectation of the unanimous-value indicator over `G - 1` i.i.d. coordinates. -/
private lemma prob_all_others_eq {Ω : Type*} [Fintype Ω] {G : ℕ} (hG : 2 ≤ G)
    (q : Ω → ℝ) (P : Ω → Prop) [DecidablePred P] (g : Fin G) :
    ∑ τ' : ({j : Fin G // j ≠ g} → Ω),
      (∏ j : {j : Fin G // j ≠ g}, q (τ' j)) *
        (if ∀ j : {j : Fin G // j ≠ g}, P (τ' j) then (1 : ℝ) else 0) =
    (∑ ω ∈ Finset.univ.filter P, q ω) ^ (G - 1) := by
  have hterm : ∀ τ' : ({j : Fin G // j ≠ g} → Ω),
      (∏ j : {j : Fin G // j ≠ g}, q (τ' j)) *
        (if ∀ j : {j : Fin G // j ≠ g}, P (τ' j) then (1 : ℝ) else 0) =
      ∏ j : {j : Fin G // j ≠ g}, (if P (τ' j) then q (τ' j) else 0) := by
    intro τ'
    by_cases hall : ∀ j : {j : Fin G // j ≠ g}, P (τ' j)
    · rw [if_pos hall, mul_one]
      exact Finset.prod_congr rfl fun j _ => (if_pos (hall j)).symm
    · rw [if_neg hall, mul_zero]
      push Not at hall
      obtain ⟨j₀, hj₀⟩ := hall
      symm
      exact Finset.prod_eq_zero (Finset.mem_univ j₀) (by simp [hj₀])
  simp_rw [hterm]
  refine (Fintype.prod_sum
    (fun (_ : {j : Fin G // j ≠ g}) (ω : Ω) => if P ω then q ω else 0)).symm.trans ?_
  have hinner : (∑ ω : Ω, if P ω then q ω else 0) = ∑ ω ∈ Finset.univ.filter P, q ω :=
    (Finset.sum_filter P q).symm
  simp only [hinner, Finset.prod_const, Finset.card_univ]
  have hcard : Fintype.card {j : Fin G // j ≠ g} = G - 1 := by
    rw [Fintype.card_subtype_compl, Fintype.card_fin, Fintype.card_unique]
  rw [hcard]

/-- **Theorem-Ref Part B Theorem B1 (Exact Field of Predictive-Entropy Sign Modulation, all `G ≥ 2`):**
For binary payoffs `R ∈ {0, 1}` and LOO baseline, `E[(1/G) ∑_g (A_g + α sgn(A_g) H(p)) S_g]`
equals `(1 + α κ_G(J) H(p)) • ∇J(θ)` with `κ_G(J) = 2 - J^(G-1) - (1 - J)^(G-1)`. -/
theorem R2_1_PredictiveEntropyGroupExpectation {Ω E : Type*} [Fintype Ω]
    [NormedAddCommGroup E] [NormedSpace ℝ E] {G : ℕ} (hG : 2 ≤ G)
    (p : E → Ω → ℝ) (R : Ω → ℝ) (hbin : ∀ ω, R ω = 0 ∨ R ω = 1) (α : ℝ) (θ : E)
    (hpos : ∀ ω, 0 < p θ ω)
    (hdiff : ∀ ω, DifferentiableAt ℝ (fun θ' => p θ' ω) θ)
    (hsum : ∀ᶠ θ' in 𝓝 θ, ∑ ω : Ω, p θ' ω = 1) :
    expectedGroupGrad (G := G) p (predictiveEntropySignAdv (G := G) (p θ) R α) θ =
      predictiveEntropyField G p R α θ := by
  classical
  have hGne : (G : ℝ) ≠ 0 := by positivity
  have hGm1pos : (0 : ℝ) < (G : ℝ) - 1 := by
    have : (2 : ℝ) ≤ (G : ℝ) := by exact_mod_cast hG
    linarith
  have hq : ∑ ω : Ω, p θ ω = 1 := sum_prob_eq_one_at hsum
  have hS0 : ∑ ω : Ω, p θ ω • scoreFn p θ ω = 0 := expected_score_eq_zero hpos hdiff hsum
  have hdR : ∑ ω : Ω, p θ ω • (R ω • scoreFn p θ ω) =
      fderiv ℝ (fun θ' => expectedVal (p θ') R) θ := by
    rw [← expectedVal_fderiv R hpos hdiff]
    refine Finset.sum_congr rfl fun ω _ => by rw [smul_smul]
  set J := expectedVal (p θ) R
  have hJ_filter : ∑ ω ∈ Finset.univ.filter (fun ω => R ω = 1), p θ ω = J := by
    unfold J expectedVal
    rw [Finset.sum_filter]
    refine Finset.sum_congr rfl fun ω _ => ?_
    rcases hbin ω with h0 | h1
    · simp [h0]
    · simp [h1]
  have h1mJ_filter : ∑ ω ∈ Finset.univ.filter (fun ω => R ω = 0), p θ ω = 1 - J := by
    have hcomp : Finset.univ.filter (fun ω => R ω = 0) =
        Finset.univ.filter (fun ω => ¬ (R ω = 1)) := by
      ext ω
      simp only [Finset.mem_filter, Finset.mem_univ, true_and]
      rcases hbin ω with h | h <;> simp [h]
    rw [hcomp]
    have hsplit := Finset.sum_filter_add_sum_filter_not Finset.univ (fun ω => R ω = 1) (p θ)
    linarith [hq, hJ_filter]
  -- Operation exact expectation of `sgn (R ω - looMean R g τ)` for each fixed `ω`
  have hsgn_exp : ∀ (g : Fin G) (ω : Ω),
      ∑ τ' : ({j : Fin G // j ≠ g} → Ω),
        (∏ j : {j : Fin G // j ≠ g}, p θ (τ' j)) *
          sgn (looAdv (G := G) R g ((Equiv.piSplitAt g (fun _ : Fin G => Ω)).symm (ω, τ'))) =
      -(1 - (1 - J) ^ (G - 1)) + kappaG G J * R ω := by
    intro g ω
    have hprod_one : ∑ τ' : ({j : Fin G // j ≠ g} → Ω),
        ∏ j : {j : Fin G // j ≠ g}, p θ (τ' j) = 1 := by
      rw [← Fintype.prod_sum]; simp [hq]
    have hloo_eq : ∀ τ' : ({j : Fin G // j ≠ g} → Ω),
        looMean (G := G) R g ((Equiv.piSplitAt g (fun _ : Fin G => Ω)).symm (ω, τ')) =
        (1 / ((G : ℝ) - 1)) * ∑ j : {j : Fin G // j ≠ g}, R (τ' j) := by
      intro τ'
      unfold looMean
      congr 1
      refine Finset.sum_bij (fun j hj => ⟨j, (Finset.mem_erase.mp hj).1⟩)
        (fun _ _ => Finset.mem_univ _)
        (fun _ _ _ _ h => congrArg Subtype.val h)
        (fun b _ => ⟨b.1, Finset.mem_erase.mpr ⟨b.2, Finset.mem_univ _⟩, rfl⟩)
        (fun j hj => ?_)
      rw [piSplitAt_symm_apply_ne g ω τ' (Finset.mem_erase.mp hj).1]
    have hcard_sub : ((Finset.univ : Finset {j : Fin G // j ≠ g}).card : ℝ) = (G : ℝ) - 1 := by
      rw [Finset.card_univ, Fintype.card_subtype_compl, Fintype.card_fin, Fintype.card_unique]
      exact Nat.cast_sub (by omega)
    rcases hbin ω with hω0 | hω1
    · -- R ω = 0: sgn(0 - looMean) = -(1 - 1_{all R = 0})
      have hpoint : ∀ τ' : ({j : Fin G // j ≠ g} → Ω),
          sgn (looAdv (G := G) R g ((Equiv.piSplitAt g (fun _ : Fin G => Ω)).symm (ω, τ'))) =
          -(1 - if ∀ j : {j : Fin G // j ≠ g}, R (τ' j) = 0 then (1 : ℝ) else 0) := by
        intro τ'
        unfold looAdv
        rw [piSplitAt_symm_apply_self, hloo_eq τ', hω0]
        by_cases hall : ∀ j : {j : Fin G // j ≠ g}, R (τ' j) = 0
        · have hs : ∑ j : {j : Fin G // j ≠ g}, R (τ' j) = 0 :=
            Finset.sum_eq_zero fun j _ => hall j
          rw [if_pos hall, hs]
          unfold sgn
          norm_num
        · simp only [hall, ↓reduceIte, sub_zero]
          push Not at hall
          obtain ⟨j₀, hj₀⟩ := hall
          have hj₀1 : R (τ' j₀) = 1 := (hbin (τ' j₀)).resolve_left hj₀
          have hsum_pos : 0 < ∑ j : {j : Fin G // j ≠ g}, R (τ' j) := by
            refine Finset.sum_pos' (fun j _ => ?_) ⟨j₀, Finset.mem_univ j₀, by linarith⟩
            rcases hbin (τ' j) with h | h <;> linarith
          have hneg : 0 - (1 / ((G : ℝ) - 1)) * ∑ j : {j : Fin G // j ≠ g}, R (τ' j) < 0 := by
            have : 0 < (1 / ((G : ℝ) - 1)) * ∑ j : {j : Fin G // j ≠ g}, R (τ' j) :=
              mul_pos (one_div_pos.mpr hGm1pos) hsum_pos
            linarith
          unfold sgn
          rw [if_neg (not_lt.mpr (le_of_lt hneg)), if_pos hneg]
      simp_rw [hpoint]
      have hcalc : ∑ τ' : ({j : Fin G // j ≠ g} → Ω),
            (∏ j : {j : Fin G // j ≠ g}, p θ (τ' j)) *
              -(1 - if ∀ j : {j : Fin G // j ≠ g}, R (τ' j) = 0 then (1 : ℝ) else 0) =
          -((∑ τ' : ({j : Fin G // j ≠ g} → Ω), ∏ j : {j : Fin G // j ≠ g}, p θ (τ' j)) -
            ∑ τ' : ({j : Fin G // j ≠ g} → Ω),
              (∏ j : {j : Fin G // j ≠ g}, p θ (τ' j)) *
                (if ∀ j : {j : Fin G // j ≠ g}, R (τ' j) = 0 then (1 : ℝ) else 0)) := by
        rw [← Finset.sum_sub_distrib, ← Finset.sum_neg_distrib]
        refine Finset.sum_congr rfl fun τ' _ => by ring
      rw [hcalc, hprod_one, prob_all_others_eq hG (p θ) (fun ω => R ω = 0) g, h1mJ_filter, hω0]
      ring
    · -- R ω = 1: sgn(1 - looMean) = 1 - 1_{all R = 1}
      have hpoint : ∀ τ' : ({j : Fin G // j ≠ g} → Ω),
          sgn (looAdv (G := G) R g ((Equiv.piSplitAt g (fun _ : Fin G => Ω)).symm (ω, τ'))) =
          1 - if ∀ j : {j : Fin G // j ≠ g}, R (τ' j) = 1 then (1 : ℝ) else 0 := by
        intro τ'
        unfold looAdv
        rw [piSplitAt_symm_apply_self, hloo_eq τ', hω1]
        by_cases hall : ∀ j : {j : Fin G // j ≠ g}, R (τ' j) = 1
        · have hs : ∑ j : {j : Fin G // j ≠ g}, R (τ' j) = (G : ℝ) - 1 := by
            rw [Finset.sum_congr rfl fun j _ => hall j, Finset.sum_const, nsmul_eq_mul, mul_one,
              hcard_sub]
          have h1 : (1 / ((G : ℝ) - 1)) * ((G : ℝ) - 1) = 1 :=
            one_div_mul_cancel (ne_of_gt hGm1pos)
          rw [if_pos hall, hs, h1]
          unfold sgn
          norm_num
        · simp only [hall, ↓reduceIte, sub_zero]
          push Not at hall
          obtain ⟨j₀, hj₀⟩ := hall
          have hj₀0 : R (τ' j₀) = 0 := (hbin (τ' j₀)).resolve_right hj₀
          have hsum_lt : ∑ j : {j : Fin G // j ≠ g}, R (τ' j) < (G : ℝ) - 1 := by
            have hlt : ∑ j : {j : Fin G // j ≠ g}, R (τ' j) <
                ∑ _j : {j : Fin G // j ≠ g}, (1 : ℝ) := by
              refine Finset.sum_lt_sum (fun j _ => ?_) ⟨j₀, Finset.mem_univ j₀, by linarith⟩
              rcases hbin (τ' j) with h | h <;> linarith
            rw [Finset.sum_const, nsmul_eq_mul, mul_one, hcard_sub] at hlt
            exact hlt
          have hpos_adv : 0 < 1 - (1 / ((G : ℝ) - 1)) * ∑ j : {j : Fin G // j ≠ g}, R (τ' j) := by
            have h1 : (1 / ((G : ℝ) - 1)) * ∑ j : {j : Fin G // j ≠ g}, R (τ' j) <
                (1 / ((G : ℝ) - 1)) * ((G : ℝ) - 1) :=
              mul_lt_mul_of_pos_left hsum_lt (one_div_pos.mpr hGm1pos)
            have h2 : (1 / ((G : ℝ) - 1)) * ((G : ℝ) - 1) = 1 := by
              field_simp [ne_of_gt hGm1pos]
            linarith
          unfold sgn
          rw [if_pos hpos_adv]
      simp_rw [hpoint]
      have hcalc : ∑ τ' : ({j : Fin G // j ≠ g} → Ω),
            (∏ j : {j : Fin G // j ≠ g}, p θ (τ' j)) *
              (1 - if ∀ j : {j : Fin G // j ≠ g}, R (τ' j) = 1 then (1 : ℝ) else 0) =
          (∑ τ' : ({j : Fin G // j ≠ g} → Ω), ∏ j : {j : Fin G // j ≠ g}, p θ (τ' j)) -
            ∑ τ' : ({j : Fin G // j ≠ g} → Ω),
              (∏ j : {j : Fin G // j ≠ g}, p θ (τ' j)) *
                (if ∀ j : {j : Fin G // j ≠ g}, R (τ' j) = 1 then (1 : ℝ) else 0) := by
        rw [← Finset.sum_sub_distrib]
        refine Finset.sum_congr rfl fun τ' _ => by ring
      rw [hcalc, hprod_one, prob_all_others_eq hG (p θ) (fun ω => R ω = 1) g, hJ_filter, hω1]
      unfold kappaG
      ring
  -- Assemble single-i.i.d. draw expectation of the sign term
  have hsign_term : ∀ g : Fin G,
      ∑ τ : Fin G → Ω, drawProb (p θ) τ •
        ((α * sgn (looAdv (G := G) R g τ) * shannonEntropy (p θ)) • scoreFn p θ (τ g)) =
      (α * kappaG G J * shannonEntropy (p θ)) • fderiv ℝ (fun θ' => expectedVal (p θ') R) θ := by
    intro g
    rw [sum_split_at g]
    have hinner : ∀ ω : Ω,
        ∑ τ' : ({j : Fin G // j ≠ g} → Ω),
          drawProb (p θ) ((Equiv.piSplitAt g (fun _ : Fin G => Ω)).symm (ω, τ')) •
            ((α * sgn (looAdv (G := G) R g ((Equiv.piSplitAt g (fun _ : Fin G => Ω)).symm (ω, τ'))) *
              shannonEntropy (p θ)) • scoreFn p θ ω) =
        (α * shannonEntropy (p θ) * (-(1 - (1 - J) ^ (G - 1)) + kappaG G J * R ω)) •
          (p θ ω • scoreFn p θ ω) := by
      intro ω
      calc ∑ τ' : ({j : Fin G // j ≠ g} → Ω),
            drawProb (p θ) ((Equiv.piSplitAt g (fun _ : Fin G => Ω)).symm (ω, τ')) •
              ((α * sgn (looAdv (G := G) R g ((Equiv.piSplitAt g (fun _ : Fin G => Ω)).symm (ω, τ'))) *
                shannonEntropy (p θ)) • scoreFn p θ ω)
          = (∑ τ' : ({j : Fin G // j ≠ g} → Ω),
              (∏ j : {j : Fin G // j ≠ g}, p θ (τ' j)) *
                sgn (looAdv (G := G) R g ((Equiv.piSplitAt g (fun _ : Fin G => Ω)).symm (ω, τ')))) •
            ((α * shannonEntropy (p θ)) • (p θ ω • scoreFn p θ ω)) := by
              rw [Finset.sum_smul]
              refine Finset.sum_congr rfl fun τ' _ => ?_
              rw [drawProb_split_at, smul_smul, smul_smul, smul_smul]
              congr 1; ring
        _ = (α * shannonEntropy (p θ) * (-(1 - (1 - J) ^ (G - 1)) + kappaG G J * R ω)) •
              (p θ ω • scoreFn p θ ω) := by
              rw [hsgn_exp g ω, smul_smul]; congr 1; ring
    have hstep : ∀ ω : Ω,
        ∑ τ' : ({j : Fin G // j ≠ g} → Ω),
          drawProb (p θ) ((Equiv.piSplitAt g (fun _ : Fin G => Ω)).symm (ω, τ')) •
            ((α * sgn (looAdv (G := G) R g ((Equiv.piSplitAt g (fun _ : Fin G => Ω)).symm (ω, τ'))) *
              shannonEntropy (p θ)) •
              scoreFn p θ ((Equiv.piSplitAt g (fun _ : Fin G => Ω)).symm (ω, τ') g)) =
        (α * shannonEntropy (p θ) * (-(1 - (1 - J) ^ (G - 1)) + kappaG G J * R ω)) •
          (p θ ω • scoreFn p θ ω) := by
      intro ω
      simp_rw [piSplitAt_symm_apply_self]
      exact hinner ω
    simp_rw [hstep]
    have hdecomp : ∀ ω : Ω,
        (α * shannonEntropy (p θ) * (-(1 - (1 - J) ^ (G - 1)) + kappaG G J * R ω)) •
          (p θ ω • scoreFn p θ ω) =
        (α * shannonEntropy (p θ) * (-(1 - (1 - J) ^ (G - 1)))) • (p θ ω • scoreFn p θ ω) +
        (α * kappaG G J * shannonEntropy (p θ)) • (p θ ω • (R ω • scoreFn p θ ω)) := by
      intro ω; ext x
      simp only [FunLike.coe_add, FunLike.coe_smul, Pi.add_apply, Pi.smul_apply, smul_eq_mul]
      ring
    simp_rw [hdecomp, Finset.sum_add_distrib, ← Finset.smul_sum, hS0, hdR, smul_zero, zero_add]
  -- Combine plain LOO part and sign-modulated part
  have hbase := expectedGroupGrad_loo_exact hG p R θ hpos hdiff hsum
  unfold predictiveEntropyField
  have hadd : expectedGroupGrad (G := G) p (predictiveEntropySignAdv (G := G) (p θ) R α) θ =
      expectedGroupGrad (G := G) p (looAdv (G := G) R) θ +
      ((1 : ℝ) / G) • ∑ g : Fin G, ∑ τ : Fin G → Ω, drawProb (p θ) τ •
        ((α * sgn (looAdv (G := G) R g τ) * shannonEntropy (p θ)) • scoreFn p θ (τ g)) := by
    unfold expectedGroupGrad predictiveEntropySignAdv
    have h1 : ∀ τ : Fin G → Ω,
        drawProb (p θ) τ • (((1 : ℝ) / G) • ∑ g : Fin G,
          (looAdv (G := G) R g τ + α * sgn (looAdv (G := G) R g τ) * shannonEntropy (p θ)) •
            scoreFn p θ (τ g)) =
        drawProb (p θ) τ • (((1 : ℝ) / G) • ∑ g : Fin G, looAdv (G := G) R g τ • scoreFn p θ (τ g)) +
        ((1 : ℝ) / G) • ∑ g : Fin G, drawProb (p θ) τ •
          ((α * sgn (looAdv (G := G) R g τ) * shannonEntropy (p θ)) • scoreFn p θ (τ g)) := by
      intro τ
      simp only [add_smul, Finset.sum_add_distrib, smul_add, Finset.smul_sum]
      congr 1
      refine Finset.sum_congr rfl fun g _ => ?_
      rw [smul_comm (drawProb (p θ) τ) ((1 : ℝ) / G)]
    simp_rw [h1, Finset.sum_add_distrib]
    rw [← Finset.smul_sum, Finset.sum_comm]
  rw [hadd, hbase]
  simp only [hsign_term]
  rw [Finset.sum_const, Finset.card_univ, Fintype.card_fin,
    ← Nat.cast_smul_eq_nsmul ℝ, smul_smul, one_div, inv_mul_cancel₀ hGne, one_smul,
    add_smul, one_smul]

/-! ### 3. Exact Decomposition and Schwarz / Clairaut Non-Exactness Obstruction -/

/-- The exact scalar part of `negLogProbShapedField`:
`Φ_α(θ) = J(θ) + α ∑_ω R_ω (p_θ(ω) - p_θ(ω) log p_θ(ω))`. -/
noncomputable def negLogProbExactPart {Ω E : Type*} [Fintype Ω]
    (p : E → Ω → ℝ) (R : Ω → ℝ) (α : ℝ) (θ : E) : ℝ :=
  expectedVal (p θ) R + α * ∑ ω : Ω, R ω * (p θ ω - p θ ω * Real.log (p θ ω))

lemma negLogProbExactPart_contDiffAt {Ω E : Type*} [Fintype Ω]
    [NormedAddCommGroup E] [NormedSpace ℝ E]
    (p : E → Ω → ℝ) (R : Ω → ℝ) (α : ℝ) {θ : E}
    (hpos : ∀ ω, 0 < p θ ω)
    (hc2 : ∀ ω, ContDiffAt ℝ 2 (fun θ' => p θ' ω) θ) :
    ContDiffAt ℝ 2 (negLogProbExactPart p R α) θ := by
  unfold negLogProbExactPart
  refine (expectedVal_contDiffAt R hc2).add (contDiffAt_const.mul (ContDiffAt.sum fun ω _ => ?_))
  exact contDiffAt_const.mul ((hc2 ω).sub ((hc2 ω).mul ((hc2 ω).log (ne_of_gt (hpos ω)))))

/-- Key identity (`Theorem-Ref` Thm B5(d)):
`negLogProbShapedField p R α θ = dΦ_α(θ) - (α * J(θ)) • dH(θ)`. -/
theorem negLogProbShapedField_eq_exact_sub_JdH {Ω E : Type*} [Fintype Ω]
    [NormedAddCommGroup E] [NormedSpace ℝ E]
    (p : E → Ω → ℝ) (R : Ω → ℝ) (α : ℝ) {θ : E}
    (hpos : ∀ ω, 0 < p θ ω)
    (hdiff : ∀ ω, DifferentiableAt ℝ (fun θ' => p θ' ω) θ)
    (hsum : ∀ᶠ θ' in 𝓝 θ, ∑ ω : Ω, p θ' ω = 1) :
    negLogProbShapedField p R α θ =
      fderiv ℝ (negLogProbExactPart p R α) θ -
        (α * expectedVal (p θ) R) • fderiv ℝ (fun θ' => shannonEntropy (p θ')) θ := by
  have hPhi : HasFDerivAt (negLogProbExactPart p R α)
      (fderiv ℝ (fun θ' => expectedVal (p θ') R) θ +
        α • ∑ ω : Ω, (R ω * (-Real.log (p θ ω))) • fderiv ℝ (fun θ' => p θ' ω) θ) θ := by
    unfold negLogProbExactPart
    have hJ := (expectedVal_hasFDerivAt R hpos hdiff).differentiableAt.hasFDerivAt
    have hS : HasFDerivAt (fun θ' => ∑ ω : Ω, R ω * (p θ' ω - p θ' ω * Real.log (p θ' ω)))
        (∑ ω : Ω, (R ω * (-Real.log (p θ ω))) • fderiv ℝ (fun θ' => p θ' ω) θ) θ := by
      refine HasFDerivAt.fun_sum fun ω _ => ?_
      have h1 := (p_sub_p_log_hasFDerivAt (q := fun θ' => p θ' ω) (hpos ω) (hdiff ω)).const_mul (R ω)
      simpa [smul_smul] using h1
    exact hJ.add (hS.const_mul α)
  have hH := (shannonEntropy_hasFDerivAt_prob hpos hdiff hsum).fderiv
  rw [hPhi.fderiv, hH]
  unfold negLogProbShapedField negLogProb
  ext x
  simp only [FunLike.coe_sub, FunLike.coe_add, FunLike.coe_sum, FunLike.coe_smul,
    Pi.sub_apply, Pi.add_apply, Finset.sum_apply, Pi.smul_apply, smul_eq_mul]
  have hterm : ∀ ω : Ω,
      p θ ω * ((R ω - expectedVal (p θ) R) * -Real.log (p θ ω)) * scoreFn p θ ω x =
      R ω * -Real.log (p θ ω) * fderiv ℝ (fun θ' => p θ' ω) θ x -
      expectedVal (p θ) R * (-Real.log (p θ ω) * fderiv ℝ (fun θ' => p θ' ω) θ x) := by
    intro ω
    have hsm : p θ ω * scoreFn p θ ω x = fderiv ℝ (fun θ' => p θ' ω) θ x := by
      have h := congrArg (fun L : E →L[ℝ] ℝ => L x) (score_mul_prob (hpos ω) (hdiff ω))
      simpa [FunLike.coe_smul, Pi.smul_apply, smul_eq_mul] using h
    rw [← hsm]
    ring
  simp_rw [hterm, Finset.sum_sub_distrib, ← Finset.mul_sum]
  ring

/-- **Theorem-Ref Part B General Non-Exactness Obstruction for NegLogProb Shaping:**
For any positive `C²` probability law `p` with `∑ p = 1` near `θ`, `negLogProbShapedField p R α` has exact
antisymmetric curl `α * (dH(u) dJ(v) - dH(v) dJ(u))`. Whenever `α ≠ 0` and `dH ∧ dJ ≠ 0`,
**NO `C²` scalar objective `U`** exists with `∇U = F^S_α` on any neighborhood of `θ`. -/
theorem R2_1_NegLogProbShapingNonExactCurl {Ω E : Type*} [Fintype Ω]
    [NormedAddCommGroup E] [NormedSpace ℝ E]
    (p : E → Ω → ℝ) (R : Ω → ℝ) (α : ℝ) (θ u v : E)
    (hpos : ∀ᶠ θ' in 𝓝 θ, ∀ ω, 0 < p θ' ω)
    (hc2 : ∀ ω, ContDiffAt ℝ 2 (fun θ' => p θ' ω) θ)
    (hsum : ∀ᶠ θ' in 𝓝 θ, ∑ ω : Ω, p θ' ω = 1) :
    let J := fun θ' => expectedVal (p θ') R
    let H := fun θ' => shannonEntropy (p θ')
    (fderiv ℝ (negLogProbShapedField p R α) θ u v -
      fderiv ℝ (negLogProbShapedField p R α) θ v u =
      α * (fderiv ℝ H θ u * fderiv ℝ J θ v - fderiv ℝ H θ v * fderiv ℝ J θ u)) ∧
    (α ≠ 0 →
      fderiv ℝ H θ u * fderiv ℝ J θ v ≠ fderiv ℝ H θ v * fderiv ℝ J θ u →
      ¬ ∃ U : E → ℝ, ContDiffAt ℝ 2 U θ ∧
          ∀ᶠ θ' in 𝓝 θ, fderiv ℝ U θ' = negLogProbShapedField p R α θ') := by
  dsimp only
  set J : E → ℝ := fun θ' => expectedVal (p θ') R
  set H : E → ℝ := fun θ' => shannonEntropy (p θ')
  set Φ : E → ℝ := negLogProbExactPart p R α
  have hpos0 : ∀ ω, 0 < p θ ω := hpos.self_of_nhds
  have hJ2 : ContDiffAt ℝ 2 J θ := expectedVal_contDiffAt R hc2
  have hH2 : ContDiffAt ℝ 2 H θ := shannonEntropy_contDiffAt hpos0 hc2
  have hPhi2 : ContDiffAt ℝ 2 Φ θ := negLogProbExactPart_contDiffAt p R α hpos0 hc2
  have hdiff_ev : ∀ᶠ θ' in 𝓝 θ, ∀ ω, DifferentiableAt ℝ (fun θ'' => p θ'' ω) θ' := by
    have h1 : ∀ ω, ∀ᶠ θ' in 𝓝 θ, DifferentiableAt ℝ (fun θ'' => p θ'' ω) θ' := fun ω =>
      ((hc2 ω).eventually (by simp)).mono fun θ' h => h.differentiableAt two_ne_zero
    exact Filter.eventually_all.mpr h1
  have hsum_ev : ∀ᶠ θ' in 𝓝 θ, ∀ᶠ θ'' in 𝓝 θ', ∑ ω : Ω, p θ'' ω = 1 :=
    eventually_eventually_nhds.mpr hsum
  have hev_eq : (negLogProbShapedField p R α) =ᶠ[𝓝 θ]
      (fun θ' => fderiv ℝ Φ θ' - (α * J θ') • fderiv ℝ H θ') := by
    filter_upwards [hpos, hdiff_ev, hsum_ev] with θ' hp' hd' hs'
    exact negLogProbShapedField_eq_exact_sub_JdH p R α hp' hd' hs'
  have hmin2 : minSmoothness ℝ 2 ≤ (2 : WithTop ℕ∞) := by simp
  have hsymPhi : fderiv ℝ (fderiv ℝ Φ) θ u v = fderiv ℝ (fderiv ℝ Φ) θ v u :=
    hPhi2.isSymmSndFDerivAt hmin2 u v
  have hsymH : fderiv ℝ (fderiv ℝ H) θ u v = fderiv ℝ (fderiv ℝ H) θ v u :=
    hH2.isSymmSndFDerivAt hmin2 u v
  have hdPhi_diff : DifferentiableAt ℝ (fderiv ℝ Φ) θ :=
    (hPhi2.fderiv_right (m := 1) le_rfl).differentiableAt one_ne_zero
  have hdH_diff : DifferentiableAt ℝ (fderiv ℝ H) θ :=
    (hH2.fderiv_right (m := 1) le_rfl).differentiableAt one_ne_zero
  have hJ_diff : DifferentiableAt ℝ J θ := hJ2.differentiableAt two_ne_zero
  have hω_deriv : HasFDerivAt (fun θ' => fderiv ℝ Φ θ' - (α * J θ') • fderiv ℝ H θ')
      (fderiv ℝ (fderiv ℝ Φ) θ -
        ((α * J θ) • fderiv ℝ (fderiv ℝ H) θ +
          (α • fderiv ℝ J θ).smulRight (fderiv ℝ H θ))) θ :=
    hdPhi_diff.hasFDerivAt.sub ((hJ_diff.hasFDerivAt.const_mul α).smul hdH_diff.hasFDerivAt)
  have hEqFDeriv : fderiv ℝ (negLogProbShapedField p R α) θ =
      fderiv ℝ (fderiv ℝ Φ) θ -
        ((α * J θ) • fderiv ℝ (fderiv ℝ H) θ +
          (α • fderiv ℝ J θ).smulRight (fderiv ℝ H θ)) := by
    rw [Filter.EventuallyEq.fderiv_eq hev_eq, hω_deriv.fderiv]
  have heval : ∀ a b : E,
      fderiv ℝ (negLogProbShapedField p R α) θ a b =
        fderiv ℝ (fderiv ℝ Φ) θ a b -
        (α * J θ) * fderiv ℝ (fderiv ℝ H) θ a b -
        α * fderiv ℝ J θ a * fderiv ℝ H θ b := by
    intro a b
    rw [hEqFDeriv]
    simp only [FunLike.coe_sub, FunLike.coe_add, FunLike.coe_smul,
      ContinuousLinearMap.smulRight_apply, Pi.sub_apply, Pi.add_apply, Pi.smul_apply, smul_eq_mul]
    ring
  have hcurl : fderiv ℝ (negLogProbShapedField p R α) θ u v -
      fderiv ℝ (negLogProbShapedField p R α) θ v u =
      α * (fderiv ℝ H θ u * fderiv ℝ J θ v - fderiv ℝ H θ v * fderiv ℝ J θ u) := by
    rw [heval u v, heval v u, hsymPhi, hsymH]
    ring
  refine ⟨hcurl, fun hα hwedge => ?_⟩
  apply schwarz_nonexact_obstruction (u := u) (v := v)
  intro heq
  have h0 : α * (fderiv ℝ H θ u * fderiv ℝ J θ v - fderiv ℝ H θ v * fderiv ℝ J θ u) = 0 := by
    linarith [hcurl, heq]
  rcases mul_eq_zero.mp h0 with h1 | h2
  · exact hα h1
  · exact hwedge (sub_eq_zero.mp h2)

/-- **Theorem-Ref Part B Theorem B2(a) (General Non-Exactness Obstruction for Variant P, all `G ≥ 2`):**
`predictiveEntropyField G p R α = (1 + α κ_G(J) H) dJ` has exact curl
`α κ_G(J) (dH(u) dJ(v) - dH(v) dJ(u))` (the `κ_G'(J) dJ ∧ dJ` term vanishes identically!).
Since `κ_G(J) ≥ 1 > 0` for `J ∈ [0, 1]`, whenever `α ≠ 0` and `dH ∧ dJ ≠ 0`, NO `C²` potential exists! -/
theorem R2_1_PredictiveEntropyNonExactCurl {Ω E : Type*} [Fintype Ω]
    [NormedAddCommGroup E] [NormedSpace ℝ E] {G : ℕ} (hG : 2 ≤ G)
    (p : E → Ω → ℝ) (R : Ω → ℝ) (α : ℝ) (θ u v : E)
    (hpos : ∀ ω, 0 < p θ ω)
    (hc2 : ∀ ω, ContDiffAt ℝ 2 (fun θ' => p θ' ω) θ)
    (hJ0 : 0 ≤ expectedVal (p θ) R)
    (hJ1 : expectedVal (p θ) R ≤ 1) :
    let J := fun θ' => expectedVal (p θ') R
    let H := fun θ' => shannonEntropy (p θ')
    (fderiv ℝ (predictiveEntropyField G p R α) θ u v -
      fderiv ℝ (predictiveEntropyField G p R α) θ v u =
      α * kappaG G (J θ) *
        (fderiv ℝ H θ u * fderiv ℝ J θ v - fderiv ℝ H θ v * fderiv ℝ J θ u)) ∧
    (α ≠ 0 →
      fderiv ℝ H θ u * fderiv ℝ J θ v ≠ fderiv ℝ H θ v * fderiv ℝ J θ u →
      ¬ ∃ U : E → ℝ, ContDiffAt ℝ 2 U θ ∧
          ∀ᶠ θ' in 𝓝 θ, fderiv ℝ U θ' = predictiveEntropyField G p R α θ') := by
  dsimp only
  set J : E → ℝ := fun θ' => expectedVal (p θ') R
  set H : E → ℝ := fun θ' => shannonEntropy (p θ')
  have hJ2 : ContDiffAt ℝ 2 J θ := expectedVal_contDiffAt R hc2
  have hH2 : ContDiffAt ℝ 2 H θ := shannonEntropy_contDiffAt hpos hc2
  have hmin2 : minSmoothness ℝ 2 ≤ (2 : WithTop ℕ∞) := by simp
  have hsymJ : fderiv ℝ (fderiv ℝ J) θ u v = fderiv ℝ (fderiv ℝ J) θ v u :=
    hJ2.isSymmSndFDerivAt hmin2 u v
  have hJ_diff : DifferentiableAt ℝ J θ := hJ2.differentiableAt two_ne_zero
  have hH_diff : DifferentiableAt ℝ H θ := hH2.differentiableAt two_ne_zero
  have hdJ_diff : DifferentiableAt ℝ (fderiv ℝ J) θ :=
    (hJ2.fderiv_right (m := 1) le_rfl).differentiableAt one_ne_zero
  -- Derivative of κ_G(J θ') is c_κ • dJ(θ) for scalar c_κ
  set cκ : ℝ := -(((G - 1 : ℕ) : ℝ) * (J θ) ^ (G - 2)) +
    (((G - 1 : ℕ) : ℝ) * (1 - J θ) ^ (G - 2))
  have hκ_deriv : HasFDerivAt (fun θ' => kappaG G (J θ')) (cκ • fderiv ℝ J θ) θ := by
    unfold kappaG
    have hsub_nat : G - 1 - 1 = G - 2 := by omega
    have hpow1 : HasFDerivAt (fun θ' => (J θ') ^ (G - 1))
        ((((G - 1 : ℕ) : ℝ) * (J θ) ^ (G - 2)) • fderiv ℝ J θ) θ := by
      have h := (hasDerivAt_pow (G - 1) (J θ)).comp_hasFDerivAt θ hJ_diff.hasFDerivAt
      rw [hsub_nat] at h
      exact h
    have h1mJ : HasFDerivAt (fun θ' => 1 - J θ') (-fderiv ℝ J θ) θ :=
      hJ_diff.hasFDerivAt.const_sub (1 : ℝ)
    have hpow2 : HasFDerivAt (fun θ' => (1 - J θ') ^ (G - 1))
        ((((G - 1 : ℕ) : ℝ) * (1 - J θ) ^ (G - 2)) • (-fderiv ℝ J θ)) θ := by
      have h := (hasDerivAt_pow (G - 1) (1 - J θ)).comp_hasFDerivAt θ h1mJ
      rw [hsub_nat] at h
      exact h
    have hall := ((hasFDerivAt_const (2 : ℝ) θ).sub hpow1).sub hpow2
    convert hall using 1
    ext x
    simp only [cκ, FunLike.coe_sub, FunLike.coe_neg, FunLike.coe_smul, zero_apply,
      Pi.sub_apply, Pi.neg_apply, Pi.smul_apply, smul_eq_mul]
    ring
  have hw_deriv : HasFDerivAt (fun θ' => 1 + α * kappaG G (J θ') * H θ')
      ((α * H θ * cκ) • fderiv ℝ J θ + (α * kappaG G (J θ)) • fderiv ℝ H θ) θ := by
    have hmul := (hκ_deriv.const_mul α).mul hH_diff.hasFDerivAt
    have hadd := (hasFDerivAt_const (1 : ℝ) θ).add hmul
    convert hadd using 1
    ext x
    simp only [FunLike.coe_add, FunLike.coe_smul, zero_apply,
      Pi.add_apply, Pi.smul_apply, smul_eq_mul]
    ring
  have hF_deriv : HasFDerivAt (predictiveEntropyField G p R α)
      ((1 + α * kappaG G (J θ) * H θ) • fderiv ℝ (fderiv ℝ J) θ +
        ((α * H θ * cκ) • fderiv ℝ J θ + (α * kappaG G (J θ)) • fderiv ℝ H θ).smulRight
          (fderiv ℝ J θ)) θ :=
    hw_deriv.smul hdJ_diff.hasFDerivAt
  have heval : ∀ a b : E,
      fderiv ℝ (predictiveEntropyField G p R α) θ a b =
        (1 + α * kappaG G (J θ) * H θ) * fderiv ℝ (fderiv ℝ J) θ a b +
        (α * H θ * cκ) * fderiv ℝ J θ a * fderiv ℝ J θ b +
        (α * kappaG G (J θ)) * fderiv ℝ H θ a * fderiv ℝ J θ b := by
    intro a b
    rw [hF_deriv.fderiv]
    simp only [FunLike.coe_add, FunLike.coe_smul, ContinuousLinearMap.smulRight_apply,
      Pi.add_apply, Pi.smul_apply, smul_eq_mul]
    ring
  have hcurl : fderiv ℝ (predictiveEntropyField G p R α) θ u v -
      fderiv ℝ (predictiveEntropyField G p R α) θ v u =
      α * kappaG G (J θ) *
        (fderiv ℝ H θ u * fderiv ℝ J θ v - fderiv ℝ H θ v * fderiv ℝ J θ u) := by
    rw [heval u v, heval v u, hsymJ]
    ring
  refine ⟨hcurl, fun hα hwedge => ?_⟩
  apply schwarz_nonexact_obstruction (u := u) (v := v)
  intro heq
  have hκpos : 0 < kappaG G (J θ) := by linarith [one_le_kappaG hG hJ0 hJ1]
  have h0 : α * kappaG G (J θ) *
      (fderiv ℝ H θ u * fderiv ℝ J θ v - fderiv ℝ H θ v * fderiv ℝ J θ u) = 0 := by
    linarith [hcurl, heq]
  rcases mul_eq_zero.mp h0 with h1 | h2
  · rcases mul_eq_zero.mp h1 with hα0 | hκ0
    · exact hα hα0
    · linarith
  · exact hwedge (sub_eq_zero.mp h2)

/-! ### 4. Exact 3-Outcome ExpFamily Chart: Closed-Form Curl, Concrete Witness & Universal Obstruction -/

/-- Exact subspace derivatives of `expSimplex3` probabilities at any `θ : ℝ × ℝ`. -/
lemma expSimplex3_fderiv_eval (θ : ℝ × ℝ) :
    let p0 := expSimplex3 θ 0
    let p1 := expSimplex3 θ 1
    let p2 := expSimplex3 θ 2
    (fderiv ℝ (fun θ' => expSimplex3 θ' 0) θ (1, 0) = p0 * (1 - p0) ∧
     fderiv ℝ (fun θ' => expSimplex3 θ' 0) θ (0, 1) = -(p0 * p1)) ∧
    (fderiv ℝ (fun θ' => expSimplex3 θ' 1) θ (1, 0) = -(p0 * p1) ∧
     fderiv ℝ (fun θ' => expSimplex3 θ' 1) θ (0, 1) = p1 * (1 - p1)) ∧
    (fderiv ℝ (fun θ' => expSimplex3 θ' 2) θ (1, 0) = -(p0 * p2) ∧
     fderiv ℝ (fun θ' => expSimplex3 θ' 2) θ (0, 1) = -(p1 * p2)) := by
  dsimp only
  set e1 := Real.exp θ.1
  set e2 := Real.exp θ.2
  set Z := e1 + e2 + 1
  have hZpos : 0 < Z := expSimplex3_denom_pos θ
  have hZne : Z ≠ 0 := ne_of_gt hZpos
  have he1 : HasFDerivAt (fun θ' : ℝ × ℝ => Real.exp θ'.1)
      (e1 • ContinuousLinearMap.fst ℝ ℝ ℝ) θ := by
    have h := (hasFDerivAt_fst (𝕜 := ℝ) (E := ℝ) (F := ℝ) (p := θ)).exp
    simpa [e1] using h
  have he2 : HasFDerivAt (fun θ' : ℝ × ℝ => Real.exp θ'.2)
      (e2 • ContinuousLinearMap.snd ℝ ℝ ℝ) θ := by
    have h := (hasFDerivAt_snd (𝕜 := ℝ) (E := ℝ) (F := ℝ) (p := θ)).exp
    simpa [e2] using h
  have hZd : HasFDerivAt (fun θ' : ℝ × ℝ => Real.exp θ'.1 + Real.exp θ'.2 + 1)
      (e1 • ContinuousLinearMap.fst ℝ ℝ ℝ + e2 • ContinuousLinearMap.snd ℝ ℝ ℝ) θ :=
    (he1.add he2).add_const (1 : ℝ)
  have hinv : HasFDerivAt (fun θ' : ℝ × ℝ => (Real.exp θ'.1 + Real.exp θ'.2 + 1)⁻¹)
      ((-(Z ^ 2)⁻¹) •
        (e1 • ContinuousLinearMap.fst ℝ ℝ ℝ + e2 • ContinuousLinearMap.snd ℝ ℝ ℝ)) θ :=
    (hasDerivAt_inv hZne).comp_hasFDerivAt θ hZd
  have h0d : HasFDerivAt
      (fun θ' : ℝ × ℝ => Real.exp θ'.1 * (Real.exp θ'.1 + Real.exp θ'.2 + 1)⁻¹) _ θ :=
    he1.mul hinv
  have h1d : HasFDerivAt
      (fun θ' : ℝ × ℝ => Real.exp θ'.2 * (Real.exp θ'.1 + Real.exp θ'.2 + 1)⁻¹) _ θ :=
    he2.mul hinv
  have hf0 : (fun θ' : ℝ × ℝ => expSimplex3 θ' 0) =
      fun θ' => Real.exp θ'.1 * (Real.exp θ'.1 + Real.exp θ'.2 + 1)⁻¹ := rfl
  have hf1 : (fun θ' : ℝ × ℝ => expSimplex3 θ' 1) =
      fun θ' => Real.exp θ'.2 * (Real.exp θ'.1 + Real.exp θ'.2 + 1)⁻¹ := rfl
  have hf2 : (fun θ' : ℝ × ℝ => expSimplex3 θ' 2) =
      fun θ' => (Real.exp θ'.1 + Real.exp θ'.2 + 1)⁻¹ := by
    funext θ'
    exact one_div _
  have hp0 : expSimplex3 θ 0 = e1 * Z⁻¹ := rfl
  have hp1 : expSimplex3 θ 1 = e2 * Z⁻¹ := rfl
  have hp2 : expSimplex3 θ 2 = Z⁻¹ := one_div _
  rw [hf0, hf1, hf2, h0d.fderiv, h1d.fderiv, hinv.fderiv, hp0, hp1, hp2]
  have hE1 : Real.exp θ.1 = e1 := rfl
  have hE2 : Real.exp θ.2 = e2 := rfl
  have hZ : e1 + e2 + 1 = Z := rfl
  have hfst10 : (ContinuousLinearMap.fst ℝ ℝ ℝ) ((1 : ℝ), (0 : ℝ)) = 1 := rfl
  have hfst01 : (ContinuousLinearMap.fst ℝ ℝ ℝ) ((0 : ℝ), (1 : ℝ)) = 0 := rfl
  have hsnd10 : (ContinuousLinearMap.snd ℝ ℝ ℝ) ((1 : ℝ), (0 : ℝ)) = 0 := rfl
  have hsnd01 : (ContinuousLinearMap.snd ℝ ℝ ℝ) ((0 : ℝ), (1 : ℝ)) = 1 := rfl
  simp only [FunLike.coe_add, FunLike.coe_smul, Pi.add_apply, Pi.smul_apply, smul_eq_mul,
    hE1, hE2, hZ, hfst10, hfst01, hsnd10, hsnd01]
  refine ⟨⟨?_, ?_⟩, ⟨?_, ?_⟩, ⟨?_, ?_⟩⟩ <;> field_simp <;> ring

/-- Exact closed-form wedge product `dH ∧ dJ` on the 3-outcome expFamily chart at EVERY `θ : ℝ × ℝ`
and for EVERY payoff `R : Fin 3 → ℝ`:
`dH(1,0) dJ(0,1) - dH(0,1) dJ(1,0) = p₀ p₁ p₂ ((R 2 - R 1) θ₁ + (R 0 - R 2) θ₂)`. -/
theorem expSimplex3_dH_wedge_dJ (R : Fin 3 → ℝ) (θ : ℝ × ℝ) :
    let J := fun θ' => expectedVal (expSimplex3 θ') R
    let H := fun θ' => shannonEntropy (expSimplex3 θ')
    fderiv ℝ H θ (1, 0) * fderiv ℝ J θ (0, 1) -
      fderiv ℝ H θ (0, 1) * fderiv ℝ J θ (1, 0) =
    expSimplex3 θ 0 * expSimplex3 θ 1 * expSimplex3 θ 2 *
      ((R 2 - R 1) * θ.1 + (R 0 - R 2) * θ.2) := by
  dsimp only
  set p0 := expSimplex3 θ 0
  set p1 := expSimplex3 θ 1
  set p2 := expSimplex3 θ 2
  have hsum1 : p0 + p1 + p2 = 1 := by
    have h := expSimplex3_sum_one θ
    rw [Fin.sum_univ_three] at h
    exact h
  have hdiff : ∀ ω : Fin 3, DifferentiableAt ℝ (fun θ' => expSimplex3 θ' ω) θ := fun ω =>
    (expSimplex3_contDiff ω).contDiffAt.differentiableAt two_ne_zero
  have hJd := (expectedVal_fderiv_prob (p := expSimplex3) R hdiff).fderiv
  have hHd := (shannonEntropy_hasFDerivAt_prob (p := expSimplex3)
    (expSimplex3_pos θ) hdiff (Filter.Eventually.of_forall expSimplex3_sum_one)).fderiv
  rw [hJd, hHd]
  simp only [FunLike.coe_add, FunLike.coe_smul, Pi.add_apply, Pi.smul_apply, smul_eq_mul,
    Fin.sum_univ_three]
  obtain ⟨⟨hd00, hd01⟩, ⟨hd10, hd11⟩, ⟨hd20, hd21⟩⟩ := expSimplex3_fderiv_eval θ
  rw [hd00, hd01, hd10, hd11, hd20, hd21]
  have hZpos : 0 < Real.exp θ.1 + Real.exp θ.2 + 1 := expSimplex3_denom_pos θ
  have hlog0 : Real.log p0 = θ.1 - Real.log (Real.exp θ.1 + Real.exp θ.2 + 1) := by
    show Real.log (Real.exp θ.1 / (Real.exp θ.1 + Real.exp θ.2 + 1)) = _
    rw [Real.log_div (ne_of_gt (Real.exp_pos θ.1)) (ne_of_gt hZpos), Real.log_exp]
  have hlog1 : Real.log p1 = θ.2 - Real.log (Real.exp θ.1 + Real.exp θ.2 + 1) := by
    show Real.log (Real.exp θ.2 / (Real.exp θ.1 + Real.exp θ.2 + 1)) = _
    rw [Real.log_div (ne_of_gt (Real.exp_pos θ.2)) (ne_of_gt hZpos), Real.log_exp]
  have hlog2 : Real.log p2 = -Real.log (Real.exp θ.1 + Real.exp θ.2 + 1) := by
    show Real.log (1 / (Real.exp θ.1 + Real.exp θ.2 + 1)) = _
    rw [one_div, Real.log_inv]
  rw [hlog0, hlog1, hlog2]
  set L := Real.log (Real.exp θ.1 + Real.exp θ.2 + 1)
  have h1mp0 : 1 - p0 = p1 + p2 := by linarith
  have h1mp1 : 1 - p1 = p0 + p2 := by linarith
  rw [h1mp0, h1mp1]
  linear_combination
    (p0 * p1 * (θ.2 * R 0 - θ.1 * R 1 + (θ.1 - θ.2) * R 2) * p2) * (hsum1 - 1)

/-- Exact closed-form curl of `negLogProbShapedField` on `expSimplex3` at every `θ : ℝ × ℝ`. -/
theorem R2_1_ExpSimplex3ExactCurlFormula (R : Fin 3 → ℝ) (α : ℝ) (θ : ℝ × ℝ) :
    fderiv ℝ (negLogProbShapedField expSimplex3 R α) θ (1, 0) (0, 1) -
      fderiv ℝ (negLogProbShapedField expSimplex3 R α) θ (0, 1) (1, 0) =
    α * expSimplex3 θ 0 * expSimplex3 θ 1 * expSimplex3 θ 2 *
      ((R 2 - R 1) * θ.1 + (R 0 - R 2) * θ.2) := by
  have h := (R2_1_NegLogProbShapingNonExactCurl expSimplex3 R α θ (1, 0) (0, 1)
    (Filter.Eventually.of_forall expSimplex3_pos)
    (fun ω => (expSimplex3_contDiff ω).contDiffAt)
    (Filter.Eventually.of_forall expSimplex3_sum_one)).1
  rw [h, expSimplex3_dH_wedge_dJ R θ]
  ring

/-- **Concrete Quantitative Witness (`Theorem-Ref` Thm B2(c) & B5(d)):**
At `θ₀ = (log 3, log 2)`, `expSimplex3 θ₀ = (1/2, 1/3, 1/6)` and `R = ![1, 0, 0]`:
- Exact curl of `negLogProbShapedField` equals `(α / 36) * log 2` (nonzero for all `α ≠ 0`).
- Exact curl of `predictiveEntropyField` for `G ≥ 2` equals `(α * κ_G(1/2) / 36) * log 2`.
- NO `C²` scalar objective `U` exists on any neighborhood of `θ₀` for either field! -/
theorem R2_1_ConcreteK3ExpFamilyNonExact :
    let θ₀ : ℝ × ℝ := (Real.log 3, Real.log 2)
    let R : Fin 3 → ℝ := ![1, 0, 0]
    (expSimplex3 θ₀ 0 = 1 / 2 ∧ expSimplex3 θ₀ 1 = 1 / 3 ∧ expSimplex3 θ₀ 2 = 1 / 6) ∧
    (∀ α : ℝ,
      fderiv ℝ (negLogProbShapedField expSimplex3 R α) θ₀ (1, 0) (0, 1) -
        fderiv ℝ (negLogProbShapedField expSimplex3 R α) θ₀ (0, 1) (1, 0) =
      (α / 36) * Real.log 2) ∧
    (∀ α : ℝ, α ≠ 0 →
      ¬ ∃ U : ℝ × ℝ → ℝ, ContDiffAt ℝ 2 U θ₀ ∧
        ∀ᶠ θ' in 𝓝 θ₀, fderiv ℝ U θ' = negLogProbShapedField expSimplex3 R α θ') ∧
    (∀ G : ℕ, 2 ≤ G → ∀ α : ℝ, α ≠ 0 →
      ¬ ∃ U : ℝ × ℝ → ℝ, ContDiffAt ℝ 2 U θ₀ ∧
        ∀ᶠ θ' in 𝓝 θ₀, fderiv ℝ U θ' = predictiveEntropyField G expSimplex3 R α θ') := by
  dsimp only
  set θ₀ : ℝ × ℝ := (Real.log 3, Real.log 2)
  set R : Fin 3 → ℝ := ![1, 0, 0]
  have he1 : Real.exp θ₀.1 = 3 := Real.exp_log (by norm_num : (0 : ℝ) < 3)
  have he2 : Real.exp θ₀.2 = 2 := Real.exp_log (by norm_num : (0 : ℝ) < 2)
  have hp0 : expSimplex3 θ₀ 0 = 1 / 2 := by simp [expSimplex3, he1, he2]; norm_num
  have hp1 : expSimplex3 θ₀ 1 = 1 / 3 := by simp [expSimplex3, he1, he2]; norm_num
  have hp2 : expSimplex3 θ₀ 2 = 1 / 6 := by simp [expSimplex3, he1, he2]; norm_num
  have hlog2_pos : 0 < Real.log 2 := Real.log_pos (by norm_num : (1 : ℝ) < 2)
  have hR0 : R 0 = 1 := rfl
  have hR1 : R 1 = 0 := rfl
  have hR2 : R 2 = 0 := rfl
  have hθ2 : θ₀.2 = Real.log 2 := rfl
  have hwedge_val :
      fderiv ℝ (fun θ' => shannonEntropy (expSimplex3 θ')) θ₀ (1, 0) *
        fderiv ℝ (fun θ' => expectedVal (expSimplex3 θ') R) θ₀ (0, 1) -
      fderiv ℝ (fun θ' => shannonEntropy (expSimplex3 θ')) θ₀ (0, 1) *
        fderiv ℝ (fun θ' => expectedVal (expSimplex3 θ') R) θ₀ (1, 0) =
      (1 / 36) * Real.log 2 := by
    rw [expSimplex3_dH_wedge_dJ R θ₀, hp0, hp1, hp2, hR0, hR1, hR2, hθ2]
    ring
  have hwedge_ne :
      fderiv ℝ (fun θ' => shannonEntropy (expSimplex3 θ')) θ₀ (1, 0) *
        fderiv ℝ (fun θ' => expectedVal (expSimplex3 θ') R) θ₀ (0, 1) ≠
      fderiv ℝ (fun θ' => shannonEntropy (expSimplex3 θ')) θ₀ (0, 1) *
        fderiv ℝ (fun θ' => expectedVal (expSimplex3 θ') R) θ₀ (1, 0) := by
    intro heq
    have : (1 / 36 : ℝ) * Real.log 2 = 0 := by linarith [hwedge_val, heq]
    linarith
  have hJ0 : expectedVal (expSimplex3 θ₀) R = 1 / 2 := by
    unfold expectedVal
    rw [Fin.sum_univ_three, hp0, hp1, hp2]
    simp [R]
  refine ⟨⟨hp0, hp1, hp2⟩, ?_, ?_, ?_⟩
  · intro α
    rw [R2_1_ExpSimplex3ExactCurlFormula R α θ₀, hp0, hp1, hp2, hR0, hR1, hR2, hθ2]
    ring
  · intro α hα
    exact (R2_1_NegLogProbShapingNonExactCurl expSimplex3 R α θ₀ (1, 0) (0, 1)
      (Filter.Eventually.of_forall expSimplex3_pos)
      (fun ω => (expSimplex3_contDiff ω).contDiffAt)
      (Filter.Eventually.of_forall expSimplex3_sum_one)).2 hα hwedge_ne
  · intro G hG α hα
    exact (R2_1_PredictiveEntropyNonExactCurl hG expSimplex3 R α θ₀ (1, 0) (0, 1)
      (expSimplex3_pos θ₀) (fun ω => (expSimplex3_contDiff ω).contDiffAt)
      (by linarith [hJ0]) (by linarith [hJ0])).2 hα hwedge_ne

/-- **Universal `K = 3` Non-Conservativeness Theorem (`Theorem-Ref` Thm B2(c) & B5(d)):**
For EVERY non-constant payoff `R : Fin 3 → ℝ` (`∃ i j, R i ≠ R j`), EVERY `α ≠ 0`, and
EVERY nonempty open set `U ⊆ ℝ × ℝ`, there exists a point `θ ∈ U` with strictly nonzero curl,
and hence **NO `C²` scalar objective `Φ`** satisfies `fderiv ℝ Φ θ = negLogProbShapedField expSimplex3 R α θ`
for all `θ ∈ U`. -/
theorem R2_1_ExpSimplex3UniversalNoPotential (R : Fin 3 → ℝ) (hnc : ∃ i j : Fin 3, R i ≠ R j)
    (α : ℝ) (hα : α ≠ 0) (U : Set (ℝ × ℝ)) (hUopen : IsOpen U) (hUne : U.Nonempty) :
    ¬ ∃ Φ : ℝ × ℝ → ℝ,
        (∀ θ ∈ U, ContDiffAt ℝ 2 Φ θ) ∧
        (∀ θ ∈ U, fderiv ℝ Φ θ = negLogProbShapedField expSimplex3 R α θ) := by
  rintro ⟨Φ, hΦ2, hΦeq⟩
  obtain ⟨θ₀, hθ₀⟩ := hUne
  -- Non-constant R implies not both (R 2 - R 1) = 0 and (R 0 - R 2) = 0
  have hlin_ne : R 2 - R 1 ≠ 0 ∨ R 0 - R 2 ≠ 0 := by
    by_contra hall
    push Not at hall
    rcases hall with ⟨h21, h02⟩
    have h21' : R 2 = R 1 := sub_eq_zero.mp h21
    have h02' : R 0 = R 2 := sub_eq_zero.mp h02
    obtain ⟨i, j, hij⟩ := hnc
    fin_cases i <;> fin_cases j <;> simp_all
  -- Find a point θ₁ ∈ U where (R 2 - R 1) * θ₁.1 + (R 0 - R 2) * θ₁.2 ≠ 0
  have hex : ∃ θ₁ ∈ U, (R 2 - R 1) * θ₁.1 + (R 0 - R 2) * θ₁.2 ≠ 0 := by
    by_cases h0 : (R 2 - R 1) * θ₀.1 + (R 0 - R 2) * θ₀.2 ≠ 0
    · exact ⟨θ₀, hθ₀, h0⟩
    · push Not at h0
      rw [Metric.isOpen_iff] at hUopen
      obtain ⟨r, hrpos, hball⟩ := hUopen θ₀ hθ₀
      rcases hlin_ne with h21 | h02
      · refine ⟨(θ₀.1 + r / 2, θ₀.2), hball ?_, ?_⟩
        · rw [Metric.mem_ball, Prod.dist_eq]
          simp only [dist_self, max_eq_left (dist_nonneg : 0 ≤ dist (θ₀.1 + r / 2) θ₀.1)]
          rw [Real.dist_eq]
          have : θ₀.1 + r / 2 - θ₀.1 = r / 2 := by ring
          rw [this, abs_of_pos (by linarith)]
          linarith
        · have hval : (R 2 - R 1) * (θ₀.1 + r / 2) + (R 0 - R 2) * θ₀.2 =
              (R 2 - R 1) * (r / 2) := by linarith
          rw [hval]
          exact mul_ne_zero h21 (by linarith)
      · refine ⟨(θ₀.1, θ₀.2 + r / 2), hball ?_, ?_⟩
        · rw [Metric.mem_ball, Prod.dist_eq]
          simp only [dist_self, max_eq_right (dist_nonneg : 0 ≤ dist (θ₀.2 + r / 2) θ₀.2)]
          rw [Real.dist_eq]
          have : θ₀.2 + r / 2 - θ₀.2 = r / 2 := by ring
          rw [this, abs_of_pos (by linarith)]
          linarith
        · have hval : (R 2 - R 1) * θ₀.1 + (R 0 - R 2) * (θ₀.2 + r / 2) =
              (R 0 - R 2) * (r / 2) := by linarith
          rw [hval]
          exact mul_ne_zero h02 (by linarith)
  obtain ⟨θ₁, hθ₁, hlin1⟩ := hex
  have hwedge_ne :
      fderiv ℝ (fun θ' => shannonEntropy (expSimplex3 θ')) θ₁ (1, 0) *
        fderiv ℝ (fun θ' => expectedVal (expSimplex3 θ') R) θ₁ (0, 1) ≠
      fderiv ℝ (fun θ' => shannonEntropy (expSimplex3 θ')) θ₁ (0, 1) *
        fderiv ℝ (fun θ' => expectedVal (expSimplex3 θ') R) θ₁ (1, 0) := by
    intro heq
    have hprod : expSimplex3 θ₁ 0 * expSimplex3 θ₁ 1 * expSimplex3 θ₁ 2 *
        ((R 2 - R 1) * θ₁.1 + (R 0 - R 2) * θ₁.2) = 0 := by
      linarith [expSimplex3_dH_wedge_dJ R θ₁, heq]
    have hppos : 0 < expSimplex3 θ₁ 0 * expSimplex3 θ₁ 1 * expSimplex3 θ₁ 2 :=
      mul_pos (mul_pos (expSimplex3_pos θ₁ 0) (expSimplex3_pos θ₁ 1)) (expSimplex3_pos θ₁ 2)
    rcases mul_eq_zero.mp hprod with hp0 | hl0
    · linarith
    · exact hlin1 hl0
  have hno := (R2_1_NegLogProbShapingNonExactCurl expSimplex3 R α θ₁ (1, 0) (0, 1)
    (Filter.Eventually.of_forall expSimplex3_pos)
    (fun ω => (expSimplex3_contDiff ω).contDiffAt)
    (Filter.Eventually.of_forall expSimplex3_sum_one)).2 hα hwedge_ne
  exact hno ⟨Φ, hΦ2 θ₁ hθ₁, Filter.eventually_of_mem (hUopen.mem_nhds hθ₁) hΦeq⟩

end PureMathWave5.R2
