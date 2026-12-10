import Mathlib.Analysis.Real.Sqrt
import HaloUnified.Wave4.GRPOContact.W4_2a_GradedGRPOContactForm

open scoped BigOperators Topology

namespace Wave4GRPOContact

/-! ### W4.2b: Binary GRPO Exactness Miracle (`G = 2` and `G = 3` are Level 0 Exact!) -/

/-- A reward function `R : Ω → ℝ` is binary if every trajectory gets reward `0` or `1`. -/
def IsBinaryReward {Ω : Type*} (R : Ω → ℝ) : Prop :=
  ∀ ω : Ω, R ω = 0 ∨ R ω = 1

/-- Group mean `(1 / G) ∑_j R(τ_j)`. -/
noncomputable def groupMean {Ω : Type*} {G : ℕ} (R : Ω → ℝ) (τ : Fin G → Ω) : ℝ :=
  (1 / (G : ℝ)) * ∑ j : Fin G, R (τ j)

/-- Group population standard deviation `√((1 / G) ∑_j (R(τ_j) - μ)^2)`. -/
noncomputable def groupStd {Ω : Type*} {G : ℕ} (R : Ω → ℝ) (τ : Fin G → Ω) : ℝ :=
  Real.sqrt ((1 / (G : ℝ)) * ∑ j : Fin G, (R (τ j) - groupMean R τ) ^ 2)

/-- General `G`-rollout GRPO std-normalized advantage with stabilizer `ε`:
`(R(τ_g) - μ(τ)) / (σ(τ) + ε)` (and `0` if `σ(τ) + ε = 0`, matching `ε = 0` convention). -/
noncomputable def grpoStdEpsAdv {Ω : Type*} {G : ℕ} (R : Ω → ℝ) (ε : ℝ)
    (g : Fin G) (τ : Fin G → Ω) : ℝ :=
  if groupStd R τ = 0 then 0 else (R (τ g) - groupMean R τ) / (groupStd R τ + ε)

/-! #### Pointwise Linearization Identities for Binary Rewards -/

lemma A_GRPO_eps_binary {r₁ r₂ ε : ℝ} (h₁ : r₁ = 0 ∨ r₁ = 1) (h₂ : r₂ = 0 ∨ r₂ = 1) :
    A_GRPO_eps r₁ r₂ ε = ((1 / 2) / (1 / 2 + ε)) * (r₁ - r₂) := by
  unfold A_GRPO_eps
  rcases h₁ with rfl | rfl <;> rcases h₂ with rfl | rfl
  · norm_num
  · norm_num; ring
  · norm_num
  · norm_num

lemma A_GRPO_binary {r₁ r₂ : ℝ} (h₁ : r₁ = 0 ∨ r₁ = 1) (h₂ : r₂ = 0 ∨ r₂ = 1) :
    A_GRPO r₁ r₂ = r₁ - r₂ := by
  rcases h₁ with rfl | rfl <;> rcases h₂ with rfl | rfl
  · simp [A_GRPO_self]
  · rw [A_GRPO_eq_neg_one (by norm_num)]; norm_num
  · rw [A_GRPO_eq_one (by norm_num)]; norm_num
  · simp [A_GRPO_self]

lemma grpo_sub_loo_expectation {Ω E : Type*} [Fintype Ω]
    [NormedAddCommGroup E] [NormedSpace ℝ E] {G : ℕ} (hG : 1 ≤ G)
    (p : E → Ω → ℝ) (R : Ω → ℝ) (c : ℝ) (θ : E)
    (hpos : ∀ ω, 0 < p θ ω)
    (hdiff : ∀ ω, DifferentiableAt ℝ (fun θ' => p θ' ω) θ)
    (hsum : ∀ᶠ θ' in 𝓝 θ, ∑ ω : Ω, p θ' ω = 1) :
    expectedGroupGrad p (fun (g : Fin G) (τ : Fin G → Ω) => c * (R (τ g) - looMean R g τ)) θ =
      c • fderiv ℝ (fun θ' => expectedVal (p θ') R) θ := by
  have hGne : (G : ℝ) ≠ 0 := by
    have : (1 : ℝ) ≤ (G : ℝ) := by exact_mod_cast hG
    linarith
  have hq : ∑ ω : Ω, p θ ω = 1 := sum_prob_eq_one_at hsum
  have hS0 : ∑ ω : Ω, p θ ω • scoreFn p θ ω = 0 := expected_score_eq_zero hpos hdiff hsum
  have hdR : ∑ ω : Ω, p θ ω • (R ω • scoreFn p θ ω) = fderiv ℝ (fun θ' => expectedVal (p θ') R) θ := by
    rw [← expectedVal_fderiv R hpos hdiff]
    refine Finset.sum_congr rfl fun ω _ => by rw [smul_smul]
  have hsingle : ∀ g : Fin G,
      ∑ τ : Fin G → Ω,
        rolloutProb (p θ) τ • ((c * (R (τ g) - looMean R g τ)) • scoreFn p θ (τ g)) =
      c • fderiv ℝ (fun θ' => expectedVal (p θ') R) θ := by
    intro g
    have hdecomp : ∀ τ : Fin G → Ω,
        rolloutProb (p θ) τ • ((c * (R (τ g) - looMean R g τ)) • scoreFn p θ (τ g)) =
        rolloutProb (p θ) τ • (c • (R (τ g) • scoreFn p θ (τ g))) -
        rolloutProb (p θ) τ • ((c * looMean R g τ) • scoreFn p θ (τ g)) := by
      intro τ
      ext v
      simp only [FunLike.coe_sub, FunLike.coe_smul, Pi.sub_apply, Pi.smul_apply, smul_eq_mul]
      ring
    simp_rw [hdecomp, Finset.sum_sub_distrib]
    have hT1 : ∑ τ : Fin G → Ω, rolloutProb (p θ) τ • (c • (R (τ g) • scoreFn p θ (τ g))) =
        c • fderiv ℝ (fun θ' => expectedVal (p θ') R) θ := by
      rw [factor_excl_expectation (p θ) hq g (fun _ => c) (fun _ _ _ => rfl)
        (fun ω => R ω • scoreFn p θ ω), hdR]
      congr 1
      rw [← Finset.sum_mul, sum_rolloutProb_eq_one (p θ) hq, one_mul]
    have hT2 : ∑ τ : Fin G → Ω,
        rolloutProb (p θ) τ • ((c * looMean R g τ) • scoreFn p θ (τ g)) = 0 := by
      rw [factor_excl_expectation (p θ) hq g (fun τ => c * looMean R g τ)
        (fun τ₁ τ₂ h => by rw [looMean_excl R g τ₁ τ₂ h]) (scoreFn p θ), hS0, smul_zero]
    rw [hT1, hT2, sub_zero]
  rw [expectedGroupGrad_eq_avg]
  simp_rw [hsingle]
  rw [Finset.sum_const, Finset.card_univ, Fintype.card_fin, ← Nat.cast_smul_eq_nsmul ℝ,
    smul_smul, one_div, inv_mul_cancel₀ hGne, one_smul]

/-! #### Theorem W4.2b (Part 1): `G = 2` Binary GRPO Exactness Miracle -/

/-- **W4.2b Binary GRPO Exactness Miracle (`G = 2`, arbitrary `ε` with `1/2 + ε > 0`)**:
For ANY finite trajectory space `Ω`, ANY real normed space `E`, ANY binary reward `R : Ω → ℝ`,
and ANY stabilizer `ε` with `0 < 1/2 + ε` (covering all `ε ≥ 0`), the expected `G = 2` GRPO
std-normalized policy gradient IS an exact positive scalar multiple `c • ∇J` with explicit
scalar potential `U(θ) = c * J(θ)` (`c = (1/2) / (1/2 + ε) > 0`), hence **Level 0 Exact**! -/
theorem W4_2b_BinaryGRPO2ExactMiracle {Ω E : Type*} [Fintype Ω]
    [NormedAddCommGroup E] [NormedSpace ℝ E]
    (p : E → Ω → ℝ) (R : Ω → ℝ) (hbin : IsBinaryReward R)
    {ε : ℝ} (hε : 0 < 1 / 2 + ε) (θ : E)
    (hpos : ∀ ω, 0 < p θ ω)
    (hdiff : ∀ ω, DifferentiableAt ℝ (fun θ' => p θ' ω) θ)
    (hsum : ∀ᶠ θ' in 𝓝 θ, ∑ ω : Ω, p θ' ω = 1) :
    let c := (1 / 2) / (1 / 2 + ε)
    0 < c ∧
    expectedGroupGrad p (grpo2EpsAdv R ε) θ =
      c • fderiv ℝ (fun θ' => expectedVal (p θ') R) θ ∧
    expectedGroupGrad p (grpo2EpsAdv R ε) θ =
      fderiv ℝ (fun θ' => c * expectedVal (p θ') R) θ := by
  intro c
  have hc : 0 < c := div_pos (by norm_num) hε
  have hAdvEq : grpo2EpsAdv R ε = fun g τ => c * (R (τ g) - looMean R g τ) := by
    funext g τ
    unfold grpo2EpsAdv pairAdv looMean
    rw [Finset.sum_erase_eq_sub (Finset.mem_univ g), Fin.sum_univ_two]
    fin_cases g
    · change A_GRPO_eps (R (τ 0)) (R (τ 1)) ε =
        c * (R (τ 0) - 1 / ((2 : ℝ) - 1) * (R (τ 0) + R (τ 1) - R (τ 0)))
      have hr : R (τ 0) - 1 / ((2 : ℝ) - 1) * (R (τ 0) + R (τ 1) - R (τ 0)) = R (τ 0) - R (τ 1) := by
        ring
      rw [hr]
      exact A_GRPO_eps_binary (hbin (τ 0)) (hbin (τ 1))
    · change A_GRPO_eps (R (τ 1)) (R (τ 0)) ε =
        c * (R (τ 1) - 1 / ((2 : ℝ) - 1) * (R (τ 0) + R (τ 1) - R (τ 1)))
      have hr : R (τ 1) - 1 / ((2 : ℝ) - 1) * (R (τ 0) + R (τ 1) - R (τ 1)) = R (τ 1) - R (τ 0) := by
        ring
      rw [hr]
      exact A_GRPO_eps_binary (hbin (τ 1)) (hbin (τ 0))
  have hgrad : expectedGroupGrad p (grpo2EpsAdv R ε) θ =
      c • fderiv ℝ (fun θ' => expectedVal (p θ') R) θ := by
    rw [hAdvEq]
    exact grpo_sub_loo_expectation (by omega) p R c θ hpos hdiff hsum
  have hpot : fderiv ℝ (fun θ' => c * expectedVal (p θ') R) θ =
      c • fderiv ℝ (fun θ' => expectedVal (p θ') R) θ := by
    have hJ : DifferentiableAt ℝ (fun θ' => expectedVal (p θ') R) θ :=
      (expectedVal_hasFDerivAt R hpos hdiff).differentiableAt
    exact (hJ.hasFDerivAt.const_mul c).fderiv
  exact ⟨hc, hgrad, hgrad.trans hpot.symm⟩

/-- Specialization of `W4_2b_BinaryGRPO2ExactMiracle` to unregularized `grpo2Adv` (`ε = 0`):
for binary rewards, the expected `G = 2` GRPO gradient equals `∇J` identically (`c = 1`). -/
theorem W4_2b_BinaryGRPO2ExactMiracle_epsZero {Ω E : Type*} [Fintype Ω]
    [NormedAddCommGroup E] [NormedSpace ℝ E]
    (p : E → Ω → ℝ) (R : Ω → ℝ) (hbin : IsBinaryReward R) (θ : E)
    (hpos : ∀ ω, 0 < p θ ω)
    (hdiff : ∀ ω, DifferentiableAt ℝ (fun θ' => p θ' ω) θ)
    (hsum : ∀ᶠ θ' in 𝓝 θ, ∑ ω : Ω, p θ' ω = 1) :
    expectedGroupGrad p (grpo2Adv R) θ =
      fderiv ℝ (fun θ' => expectedVal (p θ') R) θ := by
  have hAdvEq : grpo2Adv R = grpo2EpsAdv R 0 := by
    funext g τ
    unfold grpo2Adv grpo2EpsAdv pairAdv
    split_ifs <;> exact (A_GRPO_eps_zero_eq _ _).symm
  rw [hAdvEq]
  obtain ⟨_, _, hpot⟩ := W4_2b_BinaryGRPO2ExactMiracle p R hbin (ε := 0) (by norm_num) θ hpos hdiff hsum
  simpa using hpot

/-! #### Theorem W4.2b (Part 2): `G = 3` Binary GRPO Exactness Miracle -/

lemma grpoStdEpsAdv3_binary {Ω : Type*} (R : Ω → ℝ) (hbin : IsBinaryReward R)
    (ε : ℝ) (g : Fin 3) (τ : Fin 3 → Ω) :
    grpoStdEpsAdv R ε g τ =
      ((2 / 3) / (Real.sqrt (2 / 9) + ε)) * (R (τ g) - looMean R g τ) := by
  have hmean : groupMean R τ = (R (τ 0) + R (τ 1) + R (τ 2)) / 3 := by
    unfold groupMean
    rw [Fin.sum_univ_three]
    ring
  have hstd : groupStd R τ =
      Real.sqrt (((R (τ 0) - groupMean R τ) ^ 2 + (R (τ 1) - groupMean R τ) ^ 2 +
        (R (τ 2) - groupMean R τ) ^ 2) / 3) := by
    unfold groupStd
    rw [Fin.sum_univ_three]
    ring_nf
  have hdiff_loo : R (τ g) - groupMean R τ = (2 / 3) * (R (τ g) - looMean R g τ) := by
    unfold groupMean looMean
    rw [Finset.sum_erase_eq_sub (Finset.mem_univ g)]
    norm_num
    ring
  have hsqrt_ne : Real.sqrt (2 / 9) ≠ 0 := ne_of_gt (Real.sqrt_pos.mpr (by norm_num))
  -- Case split on the 8 binary triples (R (τ 0), R (τ 1), R (τ 2)) ∈ {0, 1}^3
  rcases hbin (τ 0) with h0 | h0 <;>
    rcases hbin (τ 1) with h1 | h1 <;>
    rcases hbin (τ 2) with h2 | h2
  · -- (0, 0, 0)
    have hs : groupStd R τ = 0 := by rw [hstd, hmean, h0, h1, h2]; norm_num
    have hRg : R (τ g) - groupMean R τ = 0 := by
      rw [hmean, h0, h1, h2]; fin_cases g <;> simp [h0, h1, h2]
    have hloo0 : R (τ g) - looMean R g τ = 0 := by linarith [hdiff_loo, hRg]
    simp [grpoStdEpsAdv, hs, hloo0]
  · -- (0, 0, 1)
    have hs : groupStd R τ = Real.sqrt (2 / 9) := by rw [hstd, hmean, h0, h1, h2]; norm_num
    simp only [grpoStdEpsAdv, hs, hsqrt_ne, ↓reduceIte, hdiff_loo]; ring
  · -- (0, 1, 0)
    have hs : groupStd R τ = Real.sqrt (2 / 9) := by rw [hstd, hmean, h0, h1, h2]; norm_num
    simp only [grpoStdEpsAdv, hs, hsqrt_ne, ↓reduceIte, hdiff_loo]; ring
  · -- (0, 1, 1)
    have hs : groupStd R τ = Real.sqrt (2 / 9) := by rw [hstd, hmean, h0, h1, h2]; norm_num
    simp only [grpoStdEpsAdv, hs, hsqrt_ne, ↓reduceIte, hdiff_loo]; ring
  · -- (1, 0, 0)
    have hs : groupStd R τ = Real.sqrt (2 / 9) := by rw [hstd, hmean, h0, h1, h2]; norm_num
    simp only [grpoStdEpsAdv, hs, hsqrt_ne, ↓reduceIte, hdiff_loo]; ring
  · -- (1, 0, 1)
    have hs : groupStd R τ = Real.sqrt (2 / 9) := by rw [hstd, hmean, h0, h1, h2]; norm_num
    simp only [grpoStdEpsAdv, hs, hsqrt_ne, ↓reduceIte, hdiff_loo]; ring
  · -- (1, 1, 0)
    have hs : groupStd R τ = Real.sqrt (2 / 9) := by rw [hstd, hmean, h0, h1, h2]; norm_num
    simp only [grpoStdEpsAdv, hs, hsqrt_ne, ↓reduceIte, hdiff_loo]; ring
  · -- (1, 1, 1)
    have hs : groupStd R τ = 0 := by rw [hstd, hmean, h0, h1, h2]; norm_num
    have hRg : R (τ g) - groupMean R τ = 0 := by
      rw [hmean, h0, h1, h2]; fin_cases g <;> simp [h0, h1, h2] <;> norm_num
    have hloo0 : R (τ g) - looMean R g τ = 0 := by linarith [hdiff_loo, hRg]
    simp [grpoStdEpsAdv, hs, hloo0]

/-- **W4.2b Binary GRPO Exactness Miracle (`G = 3`, arbitrary `ε ≥ 0`)**:
For ANY binary reward `R : Ω → ℝ` and ANY `ε ≥ 0`, every non-degenerate 3-rollout binary group
has the EXACT same standard deviation `σ = √(2/9)`, so the expected `G = 3` GRPO std-normalized
gradient is an exact positive scalar multiple `c • ∇J = ∇(c · J)` with
`c = (2/3) / (√(2/9) + ε) > 0` (**Level 0 Exact**)! -/
theorem W4_2b_BinaryGRPO3ExactMiracle {Ω E : Type*} [Fintype Ω]
    [NormedAddCommGroup E] [NormedSpace ℝ E]
    (p : E → Ω → ℝ) (R : Ω → ℝ) (hbin : IsBinaryReward R)
    {ε : ℝ} (hε : 0 ≤ ε) (θ : E)
    (hpos : ∀ ω, 0 < p θ ω)
    (hdiff : ∀ ω, DifferentiableAt ℝ (fun θ' => p θ' ω) θ)
    (hsum : ∀ᶠ θ' in 𝓝 θ, ∑ ω : Ω, p θ' ω = 1) :
    let c := (2 / 3) / (Real.sqrt (2 / 9) + ε)
    0 < c ∧
    expectedGroupGrad p (grpoStdEpsAdv (G := 3) R ε) θ =
      c • fderiv ℝ (fun θ' => expectedVal (p θ') R) θ ∧
    expectedGroupGrad p (grpoStdEpsAdv (G := 3) R ε) θ =
      fderiv ℝ (fun θ' => c * expectedVal (p θ') R) θ := by
  intro c
  have hsqrt_pos : 0 < Real.sqrt (2 / 9) := Real.sqrt_pos.mpr (by norm_num)
  have hc : 0 < c := div_pos (by norm_num) (by linarith)
  have hq : ∑ ω : Ω, p θ ω = 1 := sum_prob_eq_one_at hsum
  have hS0 : ∑ ω : Ω, p θ ω • scoreFn p θ ω = 0 := expected_score_eq_zero hpos hdiff hsum
  have hdR : ∑ ω : Ω, p θ ω • (R ω • scoreFn p θ ω) = fderiv ℝ (fun θ' => expectedVal (p θ') R) θ := by
    rw [← expectedVal_fderiv R hpos hdiff]
    refine Finset.sum_congr rfl fun ω _ => by rw [smul_smul]
  have hsingle : ∀ g : Fin 3,
      ∑ τ : Fin 3 → Ω,
        rolloutProb (p θ) τ • (grpoStdEpsAdv R ε g τ • scoreFn p θ (τ g)) =
      c • fderiv ℝ (fun θ' => expectedVal (p θ') R) θ := by
    intro g
    have hdecomp : ∀ τ : Fin 3 → Ω,
        rolloutProb (p θ) τ • (grpoStdEpsAdv R ε g τ • scoreFn p θ (τ g)) =
        rolloutProb (p θ) τ • (c • (R (τ g) • scoreFn p θ (τ g))) -
        rolloutProb (p θ) τ • ((c * looMean R g τ) • scoreFn p θ (τ g)) := by
      intro τ
      rw [grpoStdEpsAdv3_binary R hbin ε g τ]
      ext v
      simp only [FunLike.coe_sub, FunLike.coe_smul, Pi.sub_apply, Pi.smul_apply, smul_eq_mul]
      ring
    simp_rw [hdecomp, Finset.sum_sub_distrib]
    have hT1 : ∑ τ : Fin 3 → Ω, rolloutProb (p θ) τ • (c • (R (τ g) • scoreFn p θ (τ g))) =
        c • fderiv ℝ (fun θ' => expectedVal (p θ') R) θ := by
      rw [factor_excl_expectation (p θ) hq g (fun _ => c) (fun _ _ _ => rfl)
        (fun ω => R ω • scoreFn p θ ω), hdR]
      congr 1
      rw [← Finset.sum_mul, sum_rolloutProb_eq_one (p θ) hq, one_mul]
    have hT2 : ∑ τ : Fin 3 → Ω,
        rolloutProb (p θ) τ • ((c * looMean R g τ) • scoreFn p θ (τ g)) = 0 := by
      rw [factor_excl_expectation (p θ) hq g (fun τ => c * looMean R g τ)
        (fun τ₁ τ₂ h => by rw [looMean_excl R g τ₁ τ₂ h]) (scoreFn p θ), hS0, smul_zero]
    rw [hT1, hT2, sub_zero]
  have hgrad : expectedGroupGrad p (grpoStdEpsAdv (G := 3) R ε) θ =
      c • fderiv ℝ (fun θ' => expectedVal (p θ') R) θ := by
    rw [expectedGroupGrad_eq_avg]
    simp_rw [hsingle]
    rw [Finset.sum_const, Finset.card_univ, Fintype.card_fin, ← Nat.cast_smul_eq_nsmul ℝ, smul_smul]
    have h3 : ((1 : ℝ) / (3 : ℕ)) * (3 : ℕ) = 1 := by norm_num
    rw [h3, one_smul]
  have hpot : fderiv ℝ (fun θ' => c * expectedVal (p θ') R) θ =
      c • fderiv ℝ (fun θ' => expectedVal (p θ') R) θ := by
    have hJ : DifferentiableAt ℝ (fun θ' => expectedVal (p θ') R) θ :=
      (expectedVal_hasFDerivAt R hpos hdiff).differentiableAt
    exact (hJ.hasFDerivAt.const_mul c).fderiv
  exact ⟨hc, hgrad, hgrad.trans hpot.symm⟩

/-! #### Sharp Binary-vs-Graded Phase Transition on `Δ_3°` (`dω ≡ 0` and `ω ∧ dω ≡ 0`) -/

/-- **Binary-vs-Graded Phase Transition on `Δ_3°`**:
In direct contrast to `W4_2a_GradedGRPOContactFormTheorem` (where graded rewards give `dω = 2(...)`
and `ω ∧ dω = -2 ≠ 0` everywhere on `Δ_3°`), ANY binary reward `R : Fin 4 → ℝ` gives `dω ≡ 0`
and `ω ∧ dω ≡ 0` EVERYWHERE on `Δ_3°` with global exact linear potential `U(x) = c * E_x[R]`! -/
theorem W4_2b_BinaryGRPO2ZeroCurlOnSimplex
    (R : Fin 4 → ℝ) (hbin : IsBinaryReward R) {ε : ℝ} (hε : 0 < 1 / 2 + ε)
    {x : Fin 3 → ℝ} (hx : inOpenSimplex x) :
    let c := (1 / 2) / (1 / 2 + ε)
    let ω := expectedGroupGrad pSimplex (grpo2EpsAdv R ε)
    let U : (Fin 3 → ℝ) → ℝ := fun x' => c * expectedVal (pSimplex x') R
    (∀ x' : Fin 3 → ℝ, inOpenSimplex x' → fderiv ℝ U x' = ω x') ∧
    (∀ u v : Fin 3 → ℝ, fderiv ℝ ω x u v = fderiv ℝ ω x v u) ∧
    (ω x e0 * (fderiv ℝ ω x e1 e2 - fderiv ℝ ω x e2 e1) +
     ω x e1 * (fderiv ℝ ω x e2 e0 - fderiv ℝ ω x e0 e2) +
     ω x e2 * (fderiv ℝ ω x e0 e1 - fderiv ℝ ω x e1 e0) = 0) := by
  intro c ω U
  have hpot : ∀ x' : Fin 3 → ℝ, inOpenSimplex x' → fderiv ℝ U x' = ω x' := by
    intro x' hx'
    have hsum : ∀ᶠ y in 𝓝 x', ∑ j : Fin 4, pSimplex y j = 1 :=
      Filter.Eventually.of_forall pSimplex_sum_eq_one
    obtain ⟨_, _, h⟩ := W4_2b_BinaryGRPO2ExactMiracle pSimplex R hbin hε x' hx'
      (pSimplex_differentiableAt x') hsum
    exact h.symm
  have hU_affine : U = fun x' =>
      c * (R 3 + (R 0 - R 3) * x' 0 + (R 1 - R 3) * x' 1 + (R 2 - R 3) * x' 2) := by
    funext x'
    unfold U expectedVal
    rw [Fin.sum_univ_four]
    obtain ⟨hp0, hp1, hp2, hp3⟩ := pSimplex3_vals x'
    rw [hp0, hp1, hp2, hp3]
    ring
  have hU_c2 : ContDiffAt ℝ 2 U x := by
    rw [hU_affine]
    have h0 : ContDiff ℝ 2 (fun x' : Fin 3 → ℝ => x' 0) :=
      (ContinuousLinearMap.proj (R := ℝ) (φ := fun _ : Fin 3 => ℝ) 0).contDiff
    have h1 : ContDiff ℝ 2 (fun x' : Fin 3 → ℝ => x' 1) :=
      (ContinuousLinearMap.proj (R := ℝ) (φ := fun _ : Fin 3 => ℝ) 1).contDiff
    have h2 : ContDiff ℝ 2 (fun x' : Fin 3 → ℝ => x' 2) :=
      (ContinuousLinearMap.proj (R := ℝ) (φ := fun _ : Fin 3 => ℝ) 2).contDiff
    have hall : ContDiff ℝ 2 (fun x' : Fin 3 → ℝ =>
        c * (R 3 + (R 0 - R 3) * x' 0 + (R 1 - R 3) * x' 1 + (R 2 - R 3) * x' 2)) :=
      contDiff_const.mul
        (((contDiff_const.add (contDiff_const.mul h0)).add
          (contDiff_const.mul h1)).add (contDiff_const.mul h2))
    exact hall.contDiffAt
  have hHasF : HasFDerivAt ω (pairOneFormDeriv (fun i j => A_GRPO_eps (R i) (R j) ε)) x :=
    expectedGroupGrad_pairAdv_simplex_hasFDerivAt (fun i j => A_GRPO_eps (R i) (R j) ε) hx
  have hsym : ∀ u v : Fin 3 → ℝ, fderiv ℝ ω x u v = fderiv ℝ ω x v u := by
    have hz := zero_curl_of_exact hHasF ⟨U, hU_c2, ?_⟩
    · intro u v
      rw [hHasF.fderiv]
      exact hz u v
    · filter_upwards [inOpenSimplex_eventually hx] with x' hx'
      exact hpot x' hx'
  refine ⟨hpot, hsym, ?_⟩
  rw [hsym e1 e2, hsym e2 e0, hsym e0 e1]
  ring

end Wave4GRPOContact
