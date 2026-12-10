import Mathlib.Analysis.Calculus.FDeriv.Basic
import Mathlib.Analysis.Calculus.FDeriv.Add
import Mathlib.Analysis.Calculus.FDeriv.Mul
import Mathlib.Analysis.Calculus.FDeriv.Comp
import Mathlib.Analysis.Calculus.FDeriv.Symmetric
import Mathlib.Analysis.SpecialFunctions.Log.Deriv
import Mathlib.Analysis.SpecialFunctions.ExpDeriv
import Mathlib.Analysis.SpecialFunctions.Pow.Real
import Mathlib.Algebra.BigOperators.Group.Finset.Basic
import Mathlib.Data.Fintype.Pi
import Mathlib.Tactic.Ring
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.NormNum
import Mathlib.Tactic.FieldSimp
import Mathlib.Tactic.Positivity
import Mathlib.Tactic.LinearCombination
import Mathlib.Tactic.FinCases

open scoped BigOperators Topology

namespace Wave4QuantCurl

/-! ### 1. Core RLVR / Leave-One-Out Policy-Gradient Definitions -/

/-- Finite-space expectation `E_p[f] = ∑ ω, p ω * f ω`. -/
noncomputable def expectedVal {Ω : Type*} [Fintype Ω] (p : Ω → ℝ) (f : Ω → ℝ) : ℝ :=
  ∑ ω : Ω, p ω * f ω

/-- Score function `S(θ, ω) = ∇_θ log p(θ, ω)` as a continuous linear functional. -/
noncomputable def scoreFn {Ω E : Type*} [NormedAddCommGroup E] [NormedSpace ℝ E]
    (p : E → Ω → ℝ) (θ : E) (ω : Ω) : E →L[ℝ] ℝ :=
  fderiv ℝ (fun θ' => Real.log (p θ' ω)) θ

/-- Leave-one-out mean `(1 / (G - 1)) ∑_{j ≠ g} f(τ_j)`. -/
noncomputable def looMean {Ω : Type*} {G : ℕ} (f : Ω → ℝ) (g : Fin G) (τ : Fin G → Ω) : ℝ :=
  (1 / ((G : ℝ) - 1)) * ∑ j ∈ Finset.univ.erase g, f (τ j)

/-- Exact plain leave-one-out advantage `A_g(τ) = R(τ_g) - b_{-g}(τ)`. -/
noncomputable def looAdv {Ω : Type*} {G : ℕ} (R : Ω → ℝ) (g : Fin G) (τ : Fin G → Ω) : ℝ :=
  R (τ g) - looMean R g τ

/-- Quantized leave-one-out advantage `Q(A_g(τ))`. -/
noncomputable def quantLOOAdv {Ω : Type*} {G : ℕ}
    (Q : ℝ → ℝ) (R : Ω → ℝ) (g : Fin G) (τ : Fin G → Ω) : ℝ :=
  Q (looAdv R g τ)

/-- Product probability of `G` i.i.d. rollouts `∏_j p(τ_j)`. -/
noncomputable def rolloutProb {Ω : Type*} {G : ℕ} (p : Ω → ℝ) (τ : Fin G → Ω) : ℝ :=
  ∏ j : Fin G, p (τ j)

/-- Expected group policy-gradient estimator `E[(1/G) ∑_g A_g S_g]`. -/
noncomputable def expectedGroupGrad {Ω E : Type*} [Fintype Ω]
    [NormedAddCommGroup E] [NormedSpace ℝ E] {G : ℕ}
    (p : E → Ω → ℝ) (A : Fin G → (Fin G → Ω) → ℝ) (θ : E) : E →L[ℝ] ℝ :=
  ∑ τ : Fin G → Ω,
    rolloutProb (p θ) τ • (((1 : ℝ) / G) • ∑ g : Fin G, A g τ • scoreFn p θ (τ g))

/-- Policy-dependent effective quantized reward
`R̃_Q(ω; p) = E_{peers ~ p^{⊗(G-1)}}[Q(R(ω) - (1/(G-1)) ∑_j R(peers_j))]`. -/
noncomputable def effQuantReward {Ω : Type*} [Fintype Ω]
    (Q : ℝ → ℝ) (R : Ω → ℝ) (G : ℕ) (p : Ω → ℝ) (ω : Ω) : ℝ :=
  ∑ peers : Fin (G - 1) → Ω,
    (∏ j : Fin (G - 1), p (peers j)) *
      Q (R ω - (1 / ((G : ℝ) - 1)) * ∑ j : Fin (G - 1), R (peers j))

/-! ### 2. Concrete Policy Charts (`softmax3`, `simplex3`, `simplex4`) -/

/-- Concrete 2-parameter softmax policy on `Fin 3` (matching Wave 1 `E9`). -/
noncomputable def softmax3 (θ : ℝ × ℝ) (ω : Fin 3) : ℝ :=
  let Z := Real.exp θ.1 + Real.exp θ.2 + 1
  match ω.val with
  | 0 => Real.exp θ.1 / Z
  | 1 => Real.exp θ.2 / Z
  | _ => 1 / Z

/-- Open 2-simplex chart `p = (p_0, p_1, 1 - p_0 - p_1)` on `Fin 3`. -/
def simplex3 (p : ℝ × ℝ) (ω : Fin 3) : ℝ :=
  match ω.val with
  | 0 => p.1
  | 1 => p.2
  | _ => 1 - p.1 - p.2

/-- Open 3-simplex chart `p = (p_0, p_1, p_2, 1 - p_0 - p_1 - p_2)` on `Fin 4`. -/
def simplex4 (p : ℝ × ℝ × ℝ) (ω : Fin 4) : ℝ :=
  match ω.val with
  | 0 => p.1
  | 1 => p.2.1
  | 2 => p.2.2
  | _ => 1 - p.1 - p.2.1 - p.2.2

/-! ### 3. Exact Score / Expectation / U-Statistic Factorization Lemmas -/

lemma sum_prob_eq_one_at {Ω E : Type*} [Fintype Ω] [TopologicalSpace E]
    {p : E → Ω → ℝ} {θ : E} (hsum : ∀ᶠ θ' in 𝓝 θ, ∑ ω : Ω, p θ' ω = 1) :
    ∑ ω : Ω, p θ ω = 1 :=
  hsum.self_of_nhds

lemma score_mul_prob {Ω E : Type*} [NormedAddCommGroup E] [NormedSpace ℝ E]
    {p : E → Ω → ℝ} {θ : E} {ω : Ω}
    (hpos : 0 < p θ ω) (hdiff : DifferentiableAt ℝ (fun θ' => p θ' ω) θ) :
    p θ ω • scoreFn p θ ω = fderiv ℝ (fun θ' => p θ' ω) θ := by
  have hne : p θ ω ≠ 0 := ne_of_gt hpos
  have hlog : HasFDerivAt (fun θ' => Real.log (p θ' ω))
      ((p θ ω)⁻¹ • fderiv ℝ (fun θ' => p θ' ω) θ) θ :=
    hdiff.hasFDerivAt.log hne
  unfold scoreFn
  rw [hlog.fderiv, smul_smul, mul_inv_cancel₀ hne, one_smul]

lemma expected_score_eq_zero {Ω E : Type*} [Fintype Ω]
    [NormedAddCommGroup E] [NormedSpace ℝ E]
    {p : E → Ω → ℝ} {θ : E}
    (hpos : ∀ ω, 0 < p θ ω)
    (hdiff : ∀ ω, DifferentiableAt ℝ (fun θ' => p θ' ω) θ)
    (hsum : ∀ᶠ θ' in 𝓝 θ, ∑ ω : Ω, p θ' ω = 1) :
    ∑ ω : Ω, p θ ω • scoreFn p θ ω = 0 := by
  have h1 : (∑ ω : Ω, p θ ω • scoreFn p θ ω) = ∑ ω : Ω, fderiv ℝ (fun θ' => p θ' ω) θ :=
    Finset.sum_congr rfl fun ω _ => score_mul_prob (hpos ω) (hdiff ω)
  rw [h1]
  have hf : HasFDerivAt (fun θ' => ∑ ω : Ω, p θ' ω)
      (∑ ω : Ω, fderiv ℝ (fun θ' => p θ' ω) θ) θ :=
    HasFDerivAt.fun_sum fun ω _ => (hdiff ω).hasFDerivAt
  rw [← hf.fderiv]
  have hconst : fderiv ℝ (fun θ' => ∑ ω : Ω, p θ' ω) θ = fderiv ℝ (fun _ : E => (1 : ℝ)) θ :=
    Filter.EventuallyEq.fderiv_eq hsum
  rw [hconst, fderiv_const_apply]

lemma expectedVal_hasFDerivAt {Ω E : Type*} [Fintype Ω]
    [NormedAddCommGroup E] [NormedSpace ℝ E]
    {p : E → Ω → ℝ} (f : Ω → ℝ) {θ : E}
    (hpos : ∀ ω, 0 < p θ ω)
    (hdiff : ∀ ω, DifferentiableAt ℝ (fun θ' => p θ' ω) θ) :
    HasFDerivAt (fun θ' => expectedVal (p θ') f)
      (∑ ω : Ω, (p θ ω * f ω) • scoreFn p θ ω) θ := by
  unfold expectedVal
  have hterm : ∀ ω : Ω, HasFDerivAt (fun θ' => p θ' ω * f ω)
      ((p θ ω * f ω) • scoreFn p θ ω) θ := by
    intro ω
    have hmul := (hdiff ω).hasFDerivAt.mul_const (f ω)
    have heq : f ω • fderiv ℝ (fun θ' => p θ' ω) θ = (p θ ω * f ω) • scoreFn p θ ω := by
      rw [← score_mul_prob (hpos ω) (hdiff ω), smul_smul, mul_comm]
    simpa [heq] using hmul
  exact HasFDerivAt.fun_sum fun ω _ => hterm ω

lemma expectedVal_fderiv {Ω E : Type*} [Fintype Ω]
    [NormedAddCommGroup E] [NormedSpace ℝ E]
    {p : E → Ω → ℝ} (f : Ω → ℝ) {θ : E}
    (hpos : ∀ ω, 0 < p θ ω)
    (hdiff : ∀ ω, DifferentiableAt ℝ (fun θ' => p θ' ω) θ) :
    ∑ ω : Ω, (p θ ω * f ω) • scoreFn p θ ω = fderiv ℝ (fun θ' => expectedVal (p θ') f) θ :=
  (expectedVal_hasFDerivAt f hpos hdiff).fderiv.symm

lemma sum_rolloutProb_eq_one {Ω : Type*} [Fintype Ω] {G : ℕ}
    (q : Ω → ℝ) (hsum : ∑ ω : Ω, q ω = 1) :
    ∑ τ : Fin G → Ω, rolloutProb q τ = 1 := by
  unfold rolloutProb
  rw [← Fintype.prod_sum]
  simp [hsum]

lemma sum_split_at {Ω M : Type*} [Fintype Ω] [AddCommMonoid M] {G : ℕ}
    (g : Fin G) (F : (Fin G → Ω) → M) :
    ∑ τ : Fin G → Ω, F τ =
      ∑ ω : Ω, ∑ τ' : ({j : Fin G // j ≠ g} → Ω),
        F ((Equiv.piSplitAt g (fun _ : Fin G => Ω)).symm (ω, τ')) := by
  rw [← Fintype.sum_prod_type']
  exact Fintype.sum_equiv (Equiv.piSplitAt g (fun _ : Fin G => Ω))
    F (fun p => F ((Equiv.piSplitAt g (fun _ : Fin G => Ω)).symm p))
    (fun τ => congrArg F ((Equiv.piSplitAt g (fun _ : Fin G => Ω)).symm_apply_apply τ).symm)

lemma piSplitAt_symm_apply_self {Ω : Type*} {G : ℕ} (g : Fin G)
    (ω : Ω) (τ' : {j : Fin G // j ≠ g} → Ω) :
    (Equiv.piSplitAt g (fun _ : Fin G => Ω)).symm (ω, τ') g = ω := by
  simp [Equiv.piSplitAt]

lemma piSplitAt_symm_apply_ne {Ω : Type*} {G : ℕ} (g : Fin G)
    (ω : Ω) (τ' : {j : Fin G // j ≠ g} → Ω) {j : Fin G} (hj : j ≠ g) :
    (Equiv.piSplitAt g (fun _ : Fin G => Ω)).symm (ω, τ') j = τ' ⟨j, hj⟩ := by
  simp [Equiv.piSplitAt, hj]

lemma rolloutProb_split_at {Ω : Type*} {G : ℕ} (q : Ω → ℝ) (g : Fin G)
    (ω : Ω) (τ' : {j : Fin G // j ≠ g} → Ω) :
    rolloutProb q ((Equiv.piSplitAt g (fun _ : Fin G => Ω)).symm (ω, τ')) =
      q ω * ∏ j : {j : Fin G // j ≠ g}, q (τ' j) := by
  unfold rolloutProb
  rw [← Finset.mul_prod_erase Finset.univ
      (fun j => q ((Equiv.piSplitAt g (fun _ : Fin G => Ω)).symm (ω, τ') j)) (Finset.mem_univ g)]
  rw [piSplitAt_symm_apply_self]
  congr 1
  refine Finset.prod_bij (fun j hj => ⟨j, (Finset.mem_erase.mp hj).1⟩)
    (fun _ _ => Finset.mem_univ _)
    (fun a₁ _ a₂ _ h => congrArg Subtype.val h)
    (fun b _ => ⟨b.1, Finset.mem_erase.mpr ⟨b.2, Finset.mem_univ _⟩, rfl⟩)
    (fun j hj => ?_)
  rw [piSplitAt_symm_apply_ne g ω τ' (Finset.mem_erase.mp hj).1]

/-- Equivalence between `Fin (G - 1)` and `{j : Fin G // j ≠ g}` for `G ≥ 1`. -/
def peerIndexEquiv {G : ℕ} (hG : 1 ≤ G) (g : Fin G) : Fin (G - 1) ≃ {j : Fin G // j ≠ g} :=
  match G, hG, g with
  | m + 1, _, g =>
    { toFun := fun j => ⟨g.succAbove j, Fin.succAbove_ne g j⟩
      invFun := fun s =>
        if h : s.1.val < g.val then
          ⟨s.1.val, by omega⟩
        else
          ⟨s.1.val - 1, by
            have hne : s.1.val ≠ g.val := fun heq => s.2 (Fin.ext heq)
            omega⟩
      left_inv := fun j => by
        ext
        by_cases h : j.castSucc < g
        · have hs : g.succAbove j = j.castSucc := Fin.succAbove_of_castSucc_lt g j h
          have hlt : j.val < g.val := h
          simp [hs, hlt]
        · have hs : g.succAbove j = j.succ := Fin.succAbove_of_le_castSucc g j (not_lt.mp h)
          have hge : ¬ (j.val + 1 < g.val) := by
            have : g.val ≤ j.val := not_lt.mp h
            omega
          simp [hs, hge]
      right_inv := fun s => by
        ext
        by_cases h : s.1.val < g.val
        · simp only [h, ↓reduceDIte]
          have hlt : (⟨s.1.val, by omega⟩ : Fin m).castSucc < g := h
          rw [Fin.succAbove_of_castSucc_lt g _ hlt]
          rfl
        · simp only [h, ↓reduceDIte]
          have hne : s.1.val ≠ g.val := fun heq => s.2 (Fin.ext heq)
          have hle : g ≤ (⟨s.1.val - 1, by omega⟩ : Fin m).castSucc := by
            change g.val ≤ s.1.val - 1; omega
          rw [Fin.succAbove_of_le_castSucc g _ hle]
          simp only [Fin.val_succ]; omega }

/-- Universal reduction of expected quantized LOO policy gradient to the effective
policy-dependent reward 1-form `∑_ω R̃_Q(ω; p_θ) d(p_θ(ω))`. -/
theorem expectedGroupGrad_quantLOO {Ω E : Type*} [Fintype Ω]
    [NormedAddCommGroup E] [NormedSpace ℝ E] {G : ℕ} (hG : 2 ≤ G)
    (p : E → Ω → ℝ) (Q : ℝ → ℝ) (R : Ω → ℝ) (θ : E)
    (hpos : ∀ ω, 0 < p θ ω)
    (hdiff : ∀ ω, DifferentiableAt ℝ (fun θ' => p θ' ω) θ) :
    expectedGroupGrad (G := G) p (quantLOOAdv (G := G) Q R) θ =
      ∑ ω : Ω, effQuantReward Q R G (p θ) ω • fderiv ℝ (fun θ' => p θ' ω) θ := by
  have hG1 : 1 ≤ G := by omega
  have hGne : (G : ℝ) ≠ 0 := by
    have : (2 : ℝ) ≤ (G : ℝ) := by exact_mod_cast hG
    linarith
  have hsingle : ∀ g : Fin G,
      ∑ τ : Fin G → Ω, rolloutProb (p θ) τ • (quantLOOAdv Q R g τ • scoreFn p θ (τ g)) =
        ∑ ω : Ω, effQuantReward Q R G (p θ) ω • fderiv ℝ (fun θ' => p θ' ω) θ := by
    intro g
    let e := Equiv.piSplitAt g (fun _ : Fin G => Ω)
    let pe := peerIndexEquiv hG1 g
    rw [sum_split_at g]
    refine Finset.sum_congr rfl fun ω _ => ?_
    rw [← score_mul_prob (hpos ω) (hdiff ω), effQuantReward, Finset.sum_smul]
    -- Reindex peer tuples from `{j : Fin G // j ≠ g} → Ω` to `Fin (G - 1) → Ω`
    let ePeers : ({j : Fin G // j ≠ g} → Ω) ≃ (Fin (G - 1) → Ω) :=
      Equiv.arrowCongr pe.symm (Equiv.refl Ω)
    refine Fintype.sum_equiv ePeers _ _ fun τ' => ?_
    rw [rolloutProb_split_at, piSplitAt_symm_apply_self]
    have hprod : (∏ j : {j : Fin G // j ≠ g}, p θ (τ' j)) =
        ∏ j : Fin (G - 1), p θ (ePeers τ' j) := by
      refine Fintype.prod_equiv pe.symm _ _ fun s => ?_
      simp [ePeers]
    have hsum_loo : (∑ j ∈ Finset.univ.erase g, R (e.symm (ω, τ') j)) =
        ∑ j : Fin (G - 1), R (ePeers τ' j) := by
      have h1 : (∑ j ∈ Finset.univ.erase g, R (e.symm (ω, τ') j)) =
          ∑ s : {j : Fin G // j ≠ g}, R (τ' s) := by
        refine Finset.sum_bij (fun j hj => ⟨j, (Finset.mem_erase.mp hj).1⟩)
          (fun _ _ => Finset.mem_univ _)
          (fun a₁ _ a₂ _ h => congrArg Subtype.val h)
          (fun b _ => ⟨b.1, Finset.mem_erase.mpr ⟨b.2, Finset.mem_univ _⟩, rfl⟩)
          (fun j hj => ?_)
        rw [piSplitAt_symm_apply_ne g ω τ' (Finset.mem_erase.mp hj).1]
      rw [h1]
      refine Fintype.sum_equiv pe.symm _ _ fun s => ?_
      simp [ePeers]
    have hA : quantLOOAdv Q R g (e.symm (ω, τ')) =
        Q (R ω - (1 / ((G : ℝ) - 1)) * ∑ j : Fin (G - 1), R (ePeers τ' j)) := by
      unfold quantLOOAdv looAdv looMean
      rw [piSplitAt_symm_apply_self, hsum_loo]
    rw [hprod, hA, smul_smul, smul_smul]
    congr 1
    ring
  unfold expectedGroupGrad
  calc ∑ τ : Fin G → Ω, rolloutProb (p θ) τ •
          (((1 : ℝ) / G) • ∑ g : Fin G, quantLOOAdv Q R g τ • scoreFn p θ (τ g))
      = ((1 : ℝ) / G) • ∑ g : Fin G, ∑ τ : Fin G → Ω,
          rolloutProb (p θ) τ • (quantLOOAdv Q R g τ • scoreFn p θ (τ g)) := by
          have h1 : ∀ τ : Fin G → Ω,
              rolloutProb (p θ) τ •
                (((1 : ℝ) / G) • ∑ g : Fin G, quantLOOAdv Q R g τ • scoreFn p θ (τ g)) =
              ((1 : ℝ) / G) • ∑ g : Fin G,
                rolloutProb (p θ) τ • (quantLOOAdv Q R g τ • scoreFn p θ (τ g)) := by
            intro τ
            rw [smul_comm, Finset.smul_sum]
          simp_rw [h1]
          rw [← Finset.smul_sum, Finset.sum_comm]
    _ = ((1 : ℝ) / G) • ∑ _g : Fin G,
          ∑ ω : Ω, effQuantReward Q R G (p θ) ω • fderiv ℝ (fun θ' => p θ' ω) θ := by
          congr 1
          exact Finset.sum_congr rfl fun g _ => hsingle g
    _ = ∑ ω : Ω, effQuantReward Q R G (p θ) ω • fderiv ℝ (fun θ' => p θ' ω) θ := by
          rw [Finset.sum_const, Finset.card_univ, Fintype.card_fin, ← Nat.cast_smul_eq_nsmul ℝ,
            smul_smul, one_div, inv_mul_cancel₀ hGne, one_smul]

/-- Exact LOO REINFORCE (unquantized, `Q = id`) is identically `fderiv ℝ J θ`. -/
theorem expectedGroupGrad_loo_exact {Ω E : Type*} [Fintype Ω]
    [NormedAddCommGroup E] [NormedSpace ℝ E] {G : ℕ} (hG : 2 ≤ G)
    (p : E → Ω → ℝ) (R : Ω → ℝ) (θ : E)
    (hpos : ∀ ω, 0 < p θ ω)
    (hdiff : ∀ ω, DifferentiableAt ℝ (fun θ' => p θ' ω) θ)
    (hsum : ∀ᶠ θ' in 𝓝 θ, ∑ ω : Ω, p θ' ω = 1) :
    expectedGroupGrad (G := G) p (looAdv (G := G) R) θ =
      fderiv ℝ (fun θ' => expectedVal (p θ') R) θ := by
  have hq : ∑ ω : Ω, p θ ω = 1 := sum_prob_eq_one_at hsum
  have hS0 : ∑ ω : Ω, fderiv ℝ (fun θ' => p θ' ω) θ = 0 := by
    have h := expected_score_eq_zero hpos hdiff hsum
    simpa [score_mul_prob (hpos _) (hdiff _)] using h
  have hid : looAdv (G := G) R = quantLOOAdv (G := G) id R := rfl
  rw [hid, expectedGroupGrad_quantLOO hG p id R θ hpos hdiff]
  have hGm1 : ((G : ℝ) - 1) ≠ 0 := by
    have : (2 : ℝ) ≤ (G : ℝ) := by exact_mod_cast hG
    linarith
  have heff : ∀ ω : Ω,
      effQuantReward id R G (p θ) ω = R ω - expectedVal (p θ) R := by
    intro ω
    unfold effQuantReward
    simp only [id_eq, mul_sub, Finset.sum_sub_distrib]
    have h1 : ∑ peers : Fin (G - 1) → Ω, (∏ j : Fin (G - 1), p θ (peers j)) * R ω = R ω := by
      rw [← Finset.sum_mul, ← Fintype.prod_sum]
      simp [hq]
    have h2 : ∑ peers : Fin (G - 1) → Ω,
        (∏ j : Fin (G - 1), p θ (peers j)) *
          ((1 / ((G : ℝ) - 1)) * ∑ j : Fin (G - 1), R (peers j)) = expectedVal (p θ) R := by
      calc ∑ peers : Fin (G - 1) → Ω,
            (∏ j : Fin (G - 1), p θ (peers j)) *
              ((1 / ((G : ℝ) - 1)) * ∑ j : Fin (G - 1), R (peers j))
          = (1 / ((G : ℝ) - 1)) *
              ∑ peers : Fin (G - 1) → Ω, ∑ j : Fin (G - 1),
                (∏ i : Fin (G - 1), p θ (peers i)) * R (peers j) := by
              rw [Finset.mul_sum]
              refine Finset.sum_congr rfl fun peers _ => ?_
              rw [← mul_assoc, mul_comm (∏ j : Fin (G - 1), p θ (peers j)),
                mul_assoc, Finset.mul_sum]
        _ = (1 / ((G : ℝ) - 1)) *
              ∑ j : Fin (G - 1), ∑ peers : Fin (G - 1) → Ω,
                (∏ i : Fin (G - 1), p θ (peers i)) * R (peers j) := by
              rw [Finset.sum_comm]
        _ = (1 / ((G : ℝ) - 1)) * ∑ _j : Fin (G - 1), expectedVal (p θ) R := by
              congr 1
              refine Finset.sum_congr rfl fun j _ => ?_
              rw [sum_split_at j]
              have hprod_split : ∀ (x : Ω) (τ' : {i : Fin (G - 1) // i ≠ j} → Ω),
                  (∏ i : Fin (G - 1), p θ ((Equiv.piSplitAt j (fun _ : Fin (G - 1) => Ω)).symm (x, τ') i)) *
                    R ((Equiv.piSplitAt j (fun _ : Fin (G - 1) => Ω)).symm (x, τ') j) =
                  (p θ x * R x) * ∏ i : {i : Fin (G - 1) // i ≠ j}, p θ (τ' i) := by
                intro x τ'
                have hr := rolloutProb_split_at (p θ) j x τ'
                unfold rolloutProb at hr
                rw [hr, piSplitAt_symm_apply_self]
                ring
              simp_rw [hprod_split, ← Finset.mul_sum, ← Fintype.prod_sum]
              simp [hq, expectedVal]
        _ = expectedVal (p θ) R := by
              rw [Finset.sum_const, Finset.card_univ, Fintype.card_fin, nsmul_eq_mul]
              have hcast : ((G - 1 : ℕ) : ℝ) = (G : ℝ) - 1 := by
                have h1 : 1 ≤ G := by omega
                simp [Nat.cast_sub h1]
              rw [hcast, ← mul_assoc, one_div, inv_mul_cancel₀ hGm1, one_mul]
    rw [h1, h2]
  simp_rw [heff, sub_smul, Finset.sum_sub_distrib, ← Finset.smul_sum, hS0, smul_zero, sub_zero]
  rw [← expectedVal_fderiv R hpos hdiff]
  refine Finset.sum_congr rfl fun ω _ => ?_
  rw [← score_mul_prob (hpos ω) (hdiff ω), smul_smul, mul_comm]

/-! ### 4. General Differential-Geometric Obstruction Lemmas -/

/-- Schwarz/Clairaut non-exactness obstruction: a differentiable 1-form with nonzero
antisymmetric exterior derivative admits no local `C^2` scalar potential. -/
theorem schwarz_nonexact_obstruction {E : Type*} [NormedAddCommGroup E] [NormedSpace ℝ E]
    (ω : E → (E →L[ℝ] ℝ)) (θ u v : E)
    (hne : fderiv ℝ ω θ u v ≠ fderiv ℝ ω θ v u) :
    ¬ ∃ U : E → ℝ, ContDiffAt ℝ 2 U θ ∧ ∀ᶠ θ' in 𝓝 θ, fderiv ℝ U θ' = ω θ' := by
  rintro ⟨U, hU2, hUeq⟩
  have hmin2 : minSmoothness ℝ 2 ≤ (2 : WithTop ℕ∞) := by simp
  have hsymU : fderiv ℝ (fderiv ℝ U) θ u v = fderiv ℝ (fderiv ℝ U) θ v u :=
    hU2.isSymmSndFDerivAt hmin2 u v
  have hEq : fderiv ℝ (fderiv ℝ U) θ = fderiv ℝ ω θ := Filter.EventuallyEq.fderiv_eq hUeq
  rw [hEq] at hsymU
  exact hne hsymU

/-- 2D pullback exterior derivative identity: for `ω = (F₀ ∘ φ) dφ₀ + (F₁ ∘ φ) dφ₁` with
`φ = (φ₀, φ₁)` of class `C^2`, the curl `Dω(u, v) - Dω(v, u)` equals
`(∂_0 F₁ - ∂_1 F₀) · det(dφ₀, dφ₁)(u, v)` without needing second derivatives of `φ`. -/
theorem pullback_2d_curl {E : Type*} [NormedAddCommGroup E] [NormedSpace ℝ E]
    (φ₀ φ₁ : E → ℝ) (F₀ F₁ : ℝ × ℝ → ℝ) (θ u v : E)
    (hφ₀ : ContDiffAt ℝ 2 φ₀ θ) (hφ₁ : ContDiffAt ℝ 2 φ₁ θ)
    (hF₀ : DifferentiableAt ℝ F₀ (φ₀ θ, φ₁ θ))
    (hF₁ : DifferentiableAt ℝ F₁ (φ₀ θ, φ₁ θ)) :
    let ω : E → (E →L[ℝ] ℝ) := fun θ' =>
      F₀ (φ₀ θ', φ₁ θ') • fderiv ℝ φ₀ θ' + F₁ (φ₀ θ', φ₁ θ') • fderiv ℝ φ₁ θ'
    DifferentiableAt ℝ ω θ ∧
    fderiv ℝ ω θ u v - fderiv ℝ ω θ v u =
      (fderiv ℝ F₁ (φ₀ θ, φ₁ θ) (1, 0) - fderiv ℝ F₀ (φ₀ θ, φ₁ θ) (0, 1)) *
        (fderiv ℝ φ₀ θ u * fderiv ℝ φ₁ θ v - fderiv ℝ φ₀ θ v * fderiv ℝ φ₁ θ u) := by
  have hmin2 : minSmoothness ℝ 2 ≤ (2 : WithTop ℕ∞) := by simp
  have hsym₀ : fderiv ℝ (fderiv ℝ φ₀) θ u v = fderiv ℝ (fderiv ℝ φ₀) θ v u :=
    hφ₀.isSymmSndFDerivAt hmin2 u v
  have hsym₁ : fderiv ℝ (fderiv ℝ φ₁) θ u v = fderiv ℝ (fderiv ℝ φ₁) θ v u :=
    hφ₁.isSymmSndFDerivAt hmin2 u v
  have hdφ₀ : DifferentiableAt ℝ φ₀ θ := hφ₀.differentiableAt two_ne_zero
  have hdφ₁ : DifferentiableAt ℝ φ₁ θ := hφ₁.differentiableAt two_ne_zero
  have hddφ₀ : DifferentiableAt ℝ (fderiv ℝ φ₀) θ :=
    (hφ₀.fderiv_right (m := 1) le_rfl).differentiableAt one_ne_zero
  have hddφ₁ : DifferentiableAt ℝ (fderiv ℝ φ₁) θ :=
    (hφ₁.fderiv_right (m := 1) le_rfl).differentiableAt one_ne_zero
  have hφ : HasFDerivAt (fun θ' => (φ₀ θ', φ₁ θ'))
      ((fderiv ℝ φ₀ θ).prod (fderiv ℝ φ₁ θ)) θ :=
    hdφ₀.hasFDerivAt.prodMk hdφ₁.hasFDerivAt
  have hG₀ : HasFDerivAt (fun θ' => F₀ (φ₀ θ', φ₁ θ'))
      ((fderiv ℝ F₀ (φ₀ θ, φ₁ θ)).comp ((fderiv ℝ φ₀ θ).prod (fderiv ℝ φ₁ θ))) θ :=
    hF₀.hasFDerivAt.comp θ hφ
  have hG₁ : HasFDerivAt (fun θ' => F₁ (φ₀ θ', φ₁ θ'))
      ((fderiv ℝ F₁ (φ₀ θ, φ₁ θ)).comp ((fderiv ℝ φ₀ θ).prod (fderiv ℝ φ₁ θ))) θ :=
    hF₁.hasFDerivAt.comp θ hφ
  have hT₀ := hG₀.smul hddφ₀.hasFDerivAt
  have hT₁ := hG₁.smul hddφ₁.hasFDerivAt
  have hω : HasFDerivAt
      (fun θ' => F₀ (φ₀ θ', φ₁ θ') • fderiv ℝ φ₀ θ' + F₁ (φ₀ θ', φ₁ θ') • fderiv ℝ φ₁ θ')
      ((F₀ (φ₀ θ, φ₁ θ) • fderiv ℝ (fderiv ℝ φ₀) θ +
        ((fderiv ℝ F₀ (φ₀ θ, φ₁ θ)).comp ((fderiv ℝ φ₀ θ).prod (fderiv ℝ φ₁ θ))).smulRight (fderiv ℝ φ₀ θ)) +
       (F₁ (φ₀ θ, φ₁ θ) • fderiv ℝ (fderiv ℝ φ₁) θ +
        ((fderiv ℝ F₁ (φ₀ θ, φ₁ θ)).comp ((fderiv ℝ φ₀ θ).prod (fderiv ℝ φ₁ θ))).smulRight (fderiv ℝ φ₁ θ)))
      θ := hT₀.add hT₁
  refine ⟨hω.differentiableAt, ?_⟩
  rw [hω.fderiv]
  have hFlin : ∀ (L : ℝ × ℝ →L[ℝ] ℝ) (a b : ℝ),
      L (a, b) = a * L (1, 0) + b * L (0, 1) := by
    intro L a b
    have hpair : (a, b) = a • ((1 : ℝ), (0 : ℝ)) + b • ((0 : ℝ), (1 : ℝ)) := by
      ext <;> simp
    conv_lhs => rw [hpair]
    rw [map_add, map_smul, map_smul, smul_eq_mul, smul_eq_mul]
  simp only [FunLike.coe_add, FunLike.coe_smul, Pi.add_apply, Pi.smul_apply,
    ContinuousLinearMap.smulRight_apply, ContinuousLinearMap.comp_apply,
    ContinuousLinearMap.prod_apply, smul_eq_mul]
  rw [hFlin (fderiv ℝ F₀ (φ₀ θ, φ₁ θ)) (fderiv ℝ φ₀ θ u) (fderiv ℝ φ₁ θ u),
      hFlin (fderiv ℝ F₀ (φ₀ θ, φ₁ θ)) (fderiv ℝ φ₀ θ v) (fderiv ℝ φ₁ θ v),
      hFlin (fderiv ℝ F₁ (φ₀ θ, φ₁ θ)) (fderiv ℝ φ₀ θ u) (fderiv ℝ φ₁ θ u),
      hFlin (fderiv ℝ F₁ (φ₀ θ, φ₁ θ)) (fderiv ℝ φ₀ θ v) (fderiv ℝ φ₁ θ v),
      hsym₀, hsym₁]
  ring

/-- Frobenius Level-2 non-integrability obstruction: if the Frobenius 3-form
`ω ∧ dω` is nonzero on `(e₀, e₁, e₂)` at `θ`, then NO differentiable nonzero integrating
factor `μ` and NO `C^2` scalar potential / Lyapunov function `U` satisfy
`∇U = μ · ω` on any neighborhood of `θ`. -/
theorem frobenius_no_integrating_factor {E : Type*} [NormedAddCommGroup E] [NormedSpace ℝ E]
    (ω : E → (E →L[ℝ] ℝ)) (θ e₀ e₁ e₂ : E)
    (hω : DifferentiableAt ℝ ω θ)
    (hfrob :
      ω θ e₀ * (fderiv ℝ ω θ e₁ e₂ - fderiv ℝ ω θ e₂ e₁) +
      ω θ e₁ * (fderiv ℝ ω θ e₂ e₀ - fderiv ℝ ω θ e₀ e₂) +
      ω θ e₂ * (fderiv ℝ ω θ e₀ e₁ - fderiv ℝ ω θ e₁ e₀) ≠ 0) :
    ¬ ∃ (μ : E → ℝ) (U : E → ℝ),
      DifferentiableAt ℝ μ θ ∧ μ θ ≠ 0 ∧ ContDiffAt ℝ 2 U θ ∧
      ∀ᶠ θ' in 𝓝 θ, fderiv ℝ U θ' = μ θ' • ω θ' := by
  rintro ⟨μ, U, hμ, hμ0, hU2, hEq⟩
  have hmin2 : minSmoothness ℝ 2 ≤ (2 : WithTop ℕ∞) := by simp
  have hprod : HasFDerivAt (fun θ' => μ θ' • ω θ')
      (μ θ • fderiv ℝ ω θ + (fderiv ℝ μ θ).smulRight (ω θ)) θ :=
    hμ.hasFDerivAt.smul hω.hasFDerivAt
  have hEqF : fderiv ℝ (fderiv ℝ U) θ = fderiv ℝ (fun θ' => μ θ' • ω θ') θ :=
    Filter.EventuallyEq.fderiv_eq hEq
  have hpair : ∀ a b : E,
      μ θ * (fderiv ℝ ω θ a b - fderiv ℝ ω θ b a) +
      fderiv ℝ μ θ a * ω θ b - fderiv ℝ μ θ b * ω θ a = 0 := by
    intro a b
    have hsym := hU2.isSymmSndFDerivAt hmin2 a b
    rw [hEqF, hprod.fderiv] at hsym
    simp only [FunLike.coe_add, FunLike.coe_smul, Pi.add_apply, Pi.smul_apply,
      ContinuousLinearMap.smulRight_apply, smul_eq_mul] at hsym
    linarith
  have h12 := hpair e₁ e₂
  have h20 := hpair e₂ e₀
  have h01 := hpair e₀ e₁
  have hzero :
      μ θ * (ω θ e₀ * (fderiv ℝ ω θ e₁ e₂ - fderiv ℝ ω θ e₂ e₁) +
        ω θ e₁ * (fderiv ℝ ω θ e₂ e₀ - fderiv ℝ ω θ e₀ e₂) +
        ω θ e₂ * (fderiv ℝ ω θ e₀ e₁ - fderiv ℝ ω θ e₁ e₀)) = 0 := by
    linear_combination ω θ e₀ * h12 + ω θ e₁ * h20 + ω θ e₂ * h01
  rcases mul_eq_zero.mp hzero with h1 | h2
  · exact hμ0 h1
  · exact hfrob h2

/-! ### 5. Exact `(1, 8, 7)` BF16 Round-to-Nearest-Even (`IsRNE8Pos`, `IsRNE8`, `rn8`) -/

/-- Positive `(1, 8, 7)` BF16 round-to-nearest-even relation (matching `Q1_QuantizedTieFlip`). -/
def IsRNE8Pos (x f : ℝ) : Prop :=
  ∃ (e : ℤ) (k : ℤ),
    (2 : ℝ) ^ e ≤ x ∧ x < (2 : ℝ) ^ (e + 1) ∧
    128 ≤ k ∧ k ≤ 256 ∧
    f = (k : ℝ) * (2 : ℝ) ^ (e - 7) ∧
    (|x - f| < (2 : ℝ) ^ (e - 8) ∨ (|x - f| = (2 : ℝ) ^ (e - 8) ∧ Even k))

/-- Signed `(1, 8, 7)` BF16 round-to-nearest-even relation on all of `ℝ`:
`0 ↦ 0`, positive reals via `IsRNE8Pos`, negative reals by sign symmetry. -/
def IsRNE8 (x f : ℝ) : Prop :=
  (x = 0 ∧ f = 0) ∨ (0 < x ∧ IsRNE8Pos x f) ∨ (x < 0 ∧ IsRNE8Pos (-x) (-f))

lemma binade_unique {x : ℝ} {a b : ℤ}
    (ha1 : (2 : ℝ) ^ a ≤ x) (ha2 : x < (2 : ℝ) ^ (a + 1))
    (hb1 : (2 : ℝ) ^ b ≤ x) (hb2 : x < (2 : ℝ) ^ (b + 1)) : a = b := by
  by_contra hne
  rcases lt_or_gt_of_ne hne with h | h
  · have : (2 : ℝ) ^ (a + 1) ≤ (2 : ℝ) ^ b := zpow_le_zpow_right₀ (by norm_num) (by omega)
    linarith
  · have : (2 : ℝ) ^ (b + 1) ≤ (2 : ℝ) ^ a := zpow_le_zpow_right₀ (by norm_num) (by omega)
    linarith

lemma zpow_shift_two (a b : ℤ) (n : ℕ) (h : b = a + n) : (2 : ℝ) ^ b = (2 : ℝ) ^ a * 2 ^ n := by
  subst h
  rw [zpow_add₀ (by norm_num), zpow_natCast]

lemma IsRNE8Pos_unique {x f₁ f₂ : ℝ} (h₁ : IsRNE8Pos x f₁) (h₂ : IsRNE8Pos x f₂) : f₁ = f₂ := by
  rcases h₁ with ⟨e₁, k₁, he₁, he₁', hk₁, hk₁', hf₁, hd₁⟩
  rcases h₂ with ⟨e₂, k₂, he₂, he₂', hk₂, hk₂', hf₂, hd₂⟩
  have he : e₁ = e₂ := binade_unique he₁ he₁' he₂ he₂'
  subst he
  have hupos : (0 : ℝ) < (2 : ℝ) ^ (e₁ - 7) := by positivity
  have hhalf : (2 : ℝ) ^ (e₁ - 8) = (2 : ℝ) ^ (e₁ - 7) / 2 := by
    rw [zpow_shift_two (e₁ - 8) (e₁ - 7) 1 (by omega)]; ring
  rw [hhalf] at hd₁ hd₂
  have hle1 : |x - f₁| ≤ (2 : ℝ) ^ (e₁ - 7) / 2 := hd₁.elim le_of_lt (fun h => le_of_eq h.1)
  have hle2 : |x - f₂| ≤ (2 : ℝ) ^ (e₁ - 7) / 2 := hd₂.elim le_of_lt (fun h => le_of_eq h.1)
  have hdiff_le : |f₁ - f₂| ≤ (2 : ℝ) ^ (e₁ - 7) := by
    have htri : |f₁ - f₂| ≤ |x - f₁| + |x - f₂| := by
      have : f₁ - f₂ = -(x - f₁) + (x - f₂) := by ring
      rw [this]
      calc |-(x - f₁) + (x - f₂)| ≤ |-(x - f₁)| + |x - f₂| := abs_add_le _ _
        _ = |x - f₁| + |x - f₂| := by rw [abs_neg]
    linarith
  have hdiff_eq : |f₁ - f₂| = |(k₁ : ℝ) - k₂| * (2 : ℝ) ^ (e₁ - 7) := by
    rw [hf₁, hf₂, ← sub_mul, abs_mul, abs_of_pos hupos]
  have hk_le : |(k₁ : ℝ) - k₂| ≤ 1 := by
    nlinarith [hdiff_le, hdiff_eq, hupos]
  have hk_bounds : -1 ≤ (k₁ : ℝ) - k₂ ∧ (k₁ : ℝ) - k₂ ≤ 1 := abs_le.mp hk_le
  have hk_lo : -1 ≤ k₁ - k₂ := by exact_mod_cast hk_bounds.1
  have hk_hi : k₁ - k₂ ≤ 1 := by exact_mod_cast hk_bounds.2
  by_cases hkeq : k₁ = k₂
  · rw [hf₁, hf₂, hkeq]
  · exfalso
    have habs1 : |(k₁ : ℝ) - k₂| = 1 := by
      have hcases : k₁ - k₂ = 1 ∨ k₁ - k₂ = -1 := by omega
      rcases hcases with h1 | h1
      · have : (k₁ : ℝ) - k₂ = 1 := by exact_mod_cast h1
        rw [this]; norm_num
      · have : (k₁ : ℝ) - k₂ = -1 := by exact_mod_cast h1
        rw [this]; norm_num
    have hdiff_eq1 : |f₁ - f₂| = (2 : ℝ) ^ (e₁ - 7) := by
      rw [hdiff_eq, habs1, one_mul]
    have htri : |f₁ - f₂| ≤ |x - f₁| + |x - f₂| := by
      have : f₁ - f₂ = -(x - f₁) + (x - f₂) := by ring
      rw [this]
      calc |-(x - f₁) + (x - f₂)| ≤ |-(x - f₁)| + |x - f₂| := abs_add_le _ _
        _ = |x - f₁| + |x - f₂| := by rw [abs_neg]
    have heq1 : |x - f₁| = (2 : ℝ) ^ (e₁ - 7) / 2 := by linarith
    have heq2 : |x - f₂| = (2 : ℝ) ^ (e₁ - 7) / 2 := by linarith
    have heven1 : Even k₁ := by
      rcases hd₁ with hlt | ⟨_, hev⟩
      · linarith
      · exact hev
    have heven2 : Even k₂ := by
      rcases hd₂ with hlt | ⟨_, hev⟩
      · linarith
      · exact hev
    rw [Int.even_iff] at heven1 heven2
    omega

lemma IsRNE8_unique {x f₁ f₂ : ℝ} (h₁ : IsRNE8 x f₁) (h₂ : IsRNE8 x f₂) : f₁ = f₂ := by
  rcases h₁ with ⟨rfl, rfl⟩ | ⟨hx, hp₁⟩ | ⟨hx, hn₁⟩
  · rcases h₂ with ⟨_, rfl⟩ | ⟨h0, _⟩ | ⟨h0, _⟩
    · rfl
    · exact absurd h0 (lt_irrefl 0)
    · exact absurd h0 (lt_irrefl 0)
  · rcases h₂ with ⟨rfl, _⟩ | ⟨_, hp₂⟩ | ⟨hneg, _⟩
    · exact absurd hx (lt_irrefl 0)
    · exact IsRNE8Pos_unique hp₁ hp₂
    · linarith
  · rcases h₂ with ⟨rfl, _⟩ | ⟨hpos, _⟩ | ⟨_, hn₂⟩
    · exact absurd hx (lt_irrefl 0)
    · linarith
    · have := IsRNE8Pos_unique hn₁ hn₂
      linarith

lemma exists_binade {x : ℝ} (hx : 0 < x) :
    ∃ e : ℤ, (2 : ℝ) ^ e ≤ x ∧ x < (2 : ℝ) ^ (e + 1) := by
  let e : ℤ := ⌊Real.log x / Real.log 2⌋
  refine ⟨e, ?_, ?_⟩
  · have hlog2 : 0 < Real.log 2 := Real.log_pos (by norm_num)
    have hle : (e : ℝ) ≤ Real.log x / Real.log 2 := Int.floor_le _
    have hmul : (e : ℝ) * Real.log 2 ≤ Real.log x := (le_div_iff₀ hlog2).mp hle
    have hexp : Real.exp ((e : ℝ) * Real.log 2) ≤ Real.exp (Real.log x) :=
      Real.exp_le_exp.mpr hmul
    rw [Real.exp_log hx] at hexp
    have hpow : Real.exp ((e : ℝ) * Real.log 2) = (2 : ℝ) ^ e := by
      rw [mul_comm, ← Real.rpow_def_of_pos (by norm_num : (0 : ℝ) < 2), Real.rpow_intCast]
    rwa [hpow] at hexp
  · have hlog2 : 0 < Real.log 2 := Real.log_pos (by norm_num)
    have hlt : Real.log x / Real.log 2 < (e : ℝ) + 1 := Int.lt_floor_add_one _
    have hmul : Real.log x < ((e : ℝ) + 1) * Real.log 2 := (div_lt_iff₀ hlog2).mp hlt
    have hexp : Real.exp (Real.log x) < Real.exp (((e : ℝ) + 1) * Real.log 2) :=
      Real.exp_lt_exp.mpr hmul
    rw [Real.exp_log hx] at hexp
    have hpow : Real.exp (((e : ℝ) + 1) * Real.log 2) = (2 : ℝ) ^ (e + 1) := by
      rw [mul_comm, ← Real.rpow_def_of_pos (by norm_num : (0 : ℝ) < 2)]
      norm_cast
    rwa [hpow] at hexp

lemma IsRNE8Pos_exists {x : ℝ} (hx : 0 < x) : ∃ f : ℝ, IsRNE8Pos x f := by
  obtain ⟨e, he1, he2⟩ := exists_binade hx
  set u : ℝ := (2 : ℝ) ^ (e - 7)
  have hupos : 0 < u := by positivity
  have hb1 : (2 : ℝ) ^ e = 128 * u := by
    rw [zpow_shift_two (e - 7) e 7 (by omega)]; ring
  have hb2 : (2 : ℝ) ^ (e + 1) = 256 * u := by
    rw [zpow_shift_two (e - 7) (e + 1) 8 (by omega)]; ring
  have hhalf : (2 : ℝ) ^ (e - 8) = u / 2 := by
    change (2 : ℝ) ^ (e - 8) = (2 : ℝ) ^ (e - 7) / 2
    rw [zpow_shift_two (e - 8) (e - 7) 1 (by omega)]; ring
  set q : ℝ := x / u
  have hq1 : (128 : ℝ) ≤ q := by
    rw [le_div_iff₀ hupos]; linarith [hb1]
  have hq2 : q < 256 := by
    rw [div_lt_iff₀ hupos]; linarith [hb2]
  set n : ℤ := ⌊q⌋
  have hn1 : 128 ≤ n := Int.le_floor.mpr (by exact_mod_cast hq1)
  have hn2 : n ≤ 255 := by
    have : (n : ℝ) < 256 := lt_of_le_of_lt (Int.floor_le q) hq2
    have : n < 256 := by exact_mod_cast this
    omega
  set r : ℝ := q - n
  have hr0 : 0 ≤ r := sub_nonneg.mpr (Int.floor_le q)
  have hr1 : r < 1 := by
    have := Int.lt_floor_add_one q
    linarith
  have hxq : x = ((n : ℝ) + r) * u := by
    have : (n : ℝ) + r = q := by ring
    rw [this, div_mul_cancel₀ _ (ne_of_gt hupos)]
  rcases lt_trichotomy r (1 / 2) with hlt | heq | hgt
  · refine ⟨(n : ℝ) * u, e, n, he1, he2, hn1, by omega, rfl, Or.inl ?_⟩
    rw [hhalf, hxq, show ((n : ℝ) + r) * u - (n : ℝ) * u = r * u by ring,
      abs_of_nonneg (mul_nonneg hr0 (le_of_lt hupos))]
    nlinarith
  · by_cases hev : Even n
    · refine ⟨(n : ℝ) * u, e, n, he1, he2, hn1, by omega, rfl, Or.inr ⟨?_, hev⟩⟩
      rw [hhalf, hxq, heq, show ((n : ℝ) + 1 / 2) * u - (n : ℝ) * u = u / 2 by ring,
        abs_of_pos (by linarith)]
    · have hev' : Even (n + 1) := by
        rw [Int.even_iff] at hev ⊢; omega
      refine ⟨((n + 1 : ℤ) : ℝ) * u, e, n + 1, he1, he2, by omega, by omega, rfl, Or.inr ⟨?_, hev'⟩⟩
      rw [hhalf, hxq, heq]
      push_cast
      rw [show ((n : ℝ) + 1 / 2) * u - ((n : ℝ) + 1) * u = -(u / 2) by ring,
        abs_neg, abs_of_pos (by linarith)]
  · refine ⟨((n + 1 : ℤ) : ℝ) * u, e, n + 1, he1, he2, by omega, by omega, rfl, Or.inl ?_⟩
    rw [hhalf, hxq]
    push_cast
    rw [show ((n : ℝ) + r) * u - ((n : ℝ) + 1) * u = -((1 - r) * u) by ring,
      abs_neg, abs_of_pos (mul_pos (by linarith) hupos)]
    nlinarith

lemma IsRNE8_exists (x : ℝ) : ∃ f : ℝ, IsRNE8 x f := by
  rcases lt_trichotomy x 0 with hneg | rfl | hpos
  · obtain ⟨f, hf⟩ := IsRNE8Pos_exists (neg_pos.mpr hneg)
    exact ⟨-f, Or.inr (Or.inr ⟨hneg, by simpa using hf⟩)⟩
  · exact ⟨0, Or.inl ⟨rfl, rfl⟩⟩
  · obtain ⟨f, hf⟩ := IsRNE8Pos_exists hpos
    exact ⟨f, Or.inr (Or.inl ⟨hpos, hf⟩)⟩

/-- Exact total `(1, 8, 7)` BF16 round-to-nearest-even function `rn8 : ℝ → ℝ`. -/
noncomputable def rn8 (x : ℝ) : ℝ :=
  Classical.choose (IsRNE8_exists x)

theorem rn8_spec (x : ℝ) : IsRNE8 x (rn8 x) :=
  Classical.choose_spec (IsRNE8_exists x)

theorem rn8_eq_of_isRNE8 {x f : ℝ} (h : IsRNE8 x f) : rn8 x = f :=
  IsRNE8_unique (rn8_spec x) h

theorem rn8_zero : rn8 0 = 0 :=
  rn8_eq_of_isRNE8 (Or.inl ⟨rfl, rfl⟩)

theorem rn8_neg (x : ℝ) : rn8 (-x) = -rn8 x := by
  have hx := rn8_spec x
  apply rn8_eq_of_isRNE8
  rcases hx with ⟨rfl, h0⟩ | ⟨hpos, hp⟩ | ⟨hneg, hn⟩
  · exact Or.inl ⟨by simp, by simp [h0]⟩
  · exact Or.inr (Or.inr ⟨by linarith, by simpa using hp⟩)
  · exact Or.inr (Or.inl ⟨by linarith, by simpa using hn⟩)

/-! ### 6. Exact `IsRNE8` Verification for All Multiples of `1/3` in `[-7, 7]` -/

/-- Exact integer numerator of `512 * rn8(n / 3)` for `0 ≤ n ≤ 21`. -/
def rn8ThirdNumNat : ℕ → ℤ
  | 0 => 0
  | 1 => 171
  | 2 => 342
  | 3 => 512
  | 4 => 684
  | 5 => 852
  | 6 => 1024
  | 7 => 1192
  | 8 => 1368
  | 9 => 1536
  | 10 => 1704
  | 11 => 1880
  | 12 => 2048
  | 13 => 2224
  | 14 => 2384
  | 15 => 2560
  | 16 => 2736
  | 17 => 2896
  | 18 => 3072
  | 19 => 3248
  | 20 => 3408
  | 21 => 3584
  | _ => 0

/-- Signed exact integer numerator of `512 * rn8(n / 3)` for `-21 ≤ n ≤ 21`. -/
def rn8ThirdNum (n : ℤ) : ℤ :=
  if 0 ≤ n then rn8ThirdNumNat n.toNat else -rn8ThirdNumNat (-n).toNat

private lemma isRNE8Pos_cert {x f : ℝ} (e k : ℤ)
    (h1 : (2 : ℝ) ^ e ≤ x) (h2 : x < (2 : ℝ) ^ (e + 1))
    (hk1 : 128 ≤ k) (hk2 : k ≤ 256)
    (hf : f = (k : ℝ) * (2 : ℝ) ^ (e - 7))
    (hd : |x - f| < (2 : ℝ) ^ (e - 8)) : IsRNE8Pos x f :=
  ⟨e, k, h1, h2, hk1, hk2, hf, Or.inl hd⟩

lemma isRNE8_third_nat (n : ℕ) (hn : n ≤ 21) :
    IsRNE8 ((n : ℝ) / 3) ((rn8ThirdNumNat n : ℝ) / 512) := by
  have hcase :
      n = 0 ∨ n = 1 ∨ n = 2 ∨ n = 3 ∨ n = 4 ∨ n = 5 ∨ n = 6 ∨ n = 7 ∨
      n = 8 ∨ n = 9 ∨ n = 10 ∨ n = 11 ∨ n = 12 ∨ n = 13 ∨ n = 14 ∨ n = 15 ∨
      n = 16 ∨ n = 17 ∨ n = 18 ∨ n = 19 ∨ n = 20 ∨ n = 21 := by omega
  rcases hcase with rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl |
    rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl |
    rfl | rfl | rfl | rfl | rfl | rfl
  · exact Or.inl ⟨by norm_num, by norm_num [rn8ThirdNumNat]⟩
  · exact Or.inr (Or.inl ⟨by norm_num, isRNE8Pos_cert (-2) 171 (by norm_num) (by norm_num) (by norm_num) (by norm_num) (by norm_num [rn8ThirdNumNat]) (by norm_num [rn8ThirdNumNat])⟩)
  · exact Or.inr (Or.inl ⟨by norm_num, isRNE8Pos_cert (-1) 171 (by norm_num) (by norm_num) (by norm_num) (by norm_num) (by norm_num [rn8ThirdNumNat]) (by norm_num [rn8ThirdNumNat])⟩)
  · exact Or.inr (Or.inl ⟨by norm_num, isRNE8Pos_cert 0 128 (by norm_num) (by norm_num) (by norm_num) (by norm_num) (by norm_num [rn8ThirdNumNat]) (by norm_num [rn8ThirdNumNat])⟩)
  · exact Or.inr (Or.inl ⟨by norm_num, isRNE8Pos_cert 0 171 (by norm_num) (by norm_num) (by norm_num) (by norm_num) (by norm_num [rn8ThirdNumNat]) (by norm_num [rn8ThirdNumNat])⟩)
  · exact Or.inr (Or.inl ⟨by norm_num, isRNE8Pos_cert 0 213 (by norm_num) (by norm_num) (by norm_num) (by norm_num) (by norm_num [rn8ThirdNumNat]) (by norm_num [rn8ThirdNumNat])⟩)
  · exact Or.inr (Or.inl ⟨by norm_num, isRNE8Pos_cert 1 128 (by norm_num) (by norm_num) (by norm_num) (by norm_num) (by norm_num [rn8ThirdNumNat]) (by norm_num [rn8ThirdNumNat])⟩)
  · exact Or.inr (Or.inl ⟨by norm_num, isRNE8Pos_cert 1 149 (by norm_num) (by norm_num) (by norm_num) (by norm_num) (by norm_num [rn8ThirdNumNat]) (by norm_num [rn8ThirdNumNat])⟩)
  · exact Or.inr (Or.inl ⟨by norm_num, isRNE8Pos_cert 1 171 (by norm_num) (by norm_num) (by norm_num) (by norm_num) (by norm_num [rn8ThirdNumNat]) (by norm_num [rn8ThirdNumNat])⟩)
  · exact Or.inr (Or.inl ⟨by norm_num, isRNE8Pos_cert 1 192 (by norm_num) (by norm_num) (by norm_num) (by norm_num) (by norm_num [rn8ThirdNumNat]) (by norm_num [rn8ThirdNumNat])⟩)
  · exact Or.inr (Or.inl ⟨by norm_num, isRNE8Pos_cert 1 213 (by norm_num) (by norm_num) (by norm_num) (by norm_num) (by norm_num [rn8ThirdNumNat]) (by norm_num [rn8ThirdNumNat])⟩)
  · exact Or.inr (Or.inl ⟨by norm_num, isRNE8Pos_cert 1 235 (by norm_num) (by norm_num) (by norm_num) (by norm_num) (by norm_num [rn8ThirdNumNat]) (by norm_num [rn8ThirdNumNat])⟩)
  · exact Or.inr (Or.inl ⟨by norm_num, isRNE8Pos_cert 2 128 (by norm_num) (by norm_num) (by norm_num) (by norm_num) (by norm_num [rn8ThirdNumNat]) (by norm_num [rn8ThirdNumNat])⟩)
  · exact Or.inr (Or.inl ⟨by norm_num, isRNE8Pos_cert 2 139 (by norm_num) (by norm_num) (by norm_num) (by norm_num) (by norm_num [rn8ThirdNumNat]) (by norm_num [rn8ThirdNumNat])⟩)
  · exact Or.inr (Or.inl ⟨by norm_num, isRNE8Pos_cert 2 149 (by norm_num) (by norm_num) (by norm_num) (by norm_num) (by norm_num [rn8ThirdNumNat]) (by norm_num [rn8ThirdNumNat])⟩)
  · exact Or.inr (Or.inl ⟨by norm_num, isRNE8Pos_cert 2 160 (by norm_num) (by norm_num) (by norm_num) (by norm_num) (by norm_num [rn8ThirdNumNat]) (by norm_num [rn8ThirdNumNat])⟩)
  · exact Or.inr (Or.inl ⟨by norm_num, isRNE8Pos_cert 2 171 (by norm_num) (by norm_num) (by norm_num) (by norm_num) (by norm_num [rn8ThirdNumNat]) (by norm_num [rn8ThirdNumNat])⟩)
  · exact Or.inr (Or.inl ⟨by norm_num, isRNE8Pos_cert 2 181 (by norm_num) (by norm_num) (by norm_num) (by norm_num) (by norm_num [rn8ThirdNumNat]) (by norm_num [rn8ThirdNumNat])⟩)
  · exact Or.inr (Or.inl ⟨by norm_num, isRNE8Pos_cert 2 192 (by norm_num) (by norm_num) (by norm_num) (by norm_num) (by norm_num [rn8ThirdNumNat]) (by norm_num [rn8ThirdNumNat])⟩)
  · exact Or.inr (Or.inl ⟨by norm_num, isRNE8Pos_cert 2 203 (by norm_num) (by norm_num) (by norm_num) (by norm_num) (by norm_num [rn8ThirdNumNat]) (by norm_num [rn8ThirdNumNat])⟩)
  · exact Or.inr (Or.inl ⟨by norm_num, isRNE8Pos_cert 2 213 (by norm_num) (by norm_num) (by norm_num) (by norm_num) (by norm_num [rn8ThirdNumNat]) (by norm_num [rn8ThirdNumNat])⟩)
  · exact Or.inr (Or.inl ⟨by norm_num, isRNE8Pos_cert 2 224 (by norm_num) (by norm_num) (by norm_num) (by norm_num) (by norm_num [rn8ThirdNumNat]) (by norm_num [rn8ThirdNumNat])⟩)

theorem isRNE8_third (n : ℤ) (hlo : -21 ≤ n) (hhi : n ≤ 21) :
    IsRNE8 ((n : ℝ) / 3) ((rn8ThirdNum n : ℝ) / 512) := by
  by_cases h0 : 0 ≤ n
  · have hnat : n.toNat ≤ 21 := by omega
    have hcast : ((n.toNat : ℕ) : ℝ) = (n : ℝ) := by
      exact_mod_cast Int.toNat_of_nonneg h0
    have hnum : rn8ThirdNum n = rn8ThirdNumNat n.toNat := by simp [rn8ThirdNum, h0]
    rw [hnum, ← hcast]
    exact isRNE8_third_nat n.toNat hnat
  · have hneg : n < 0 := by omega
    have hpos : 0 < -n := by omega
    have hnat : (-n).toNat ≤ 21 := by omega
    have hcast : (((-n).toNat : ℕ) : ℝ) = -(n : ℝ) := by
      have : ((-n).toNat : ℤ) = -n := Int.toNat_of_nonneg (by omega)
      exact_mod_cast this
    have hnum : rn8ThirdNum n = -rn8ThirdNumNat (-n).toNat := by simp [rn8ThirdNum, h0]
    rw [hnum]
    have hspec := isRNE8_third_nat (-n).toNat hnat
    rcases hspec with ⟨hzero, _⟩ | ⟨_, hp⟩ | ⟨hneg', _⟩
    · rw [hcast] at hzero
      have : (n : ℝ) = 0 := by linarith
      have : n = 0 := by exact_mod_cast this
      omega
    · refine Or.inr (Or.inr ⟨?_, ?_⟩)
      · have : (n : ℝ) < 0 := by exact_mod_cast hneg
        linarith
      · convert hp using 1
        · rw [hcast]; ring
        · push_cast; ring
    · have : (0 : ℝ) ≤ ((-n).toNat : ℝ) := Nat.cast_nonneg _
      linarith

theorem eq_rn8ThirdNum_of_isRNE8 {Q : ℝ → ℝ} {n : ℤ} (hlo : -21 ≤ n) (hhi : n ≤ 21)
    (hQ : IsRNE8 ((n : ℝ) / 3) (Q ((n : ℝ) / 3))) :
    Q ((n : ℝ) / 3) = (rn8ThirdNum n : ℝ) / 512 :=
  IsRNE8_unique hQ (isRNE8_third n hlo hhi)

theorem rn8_third (n : ℤ) (hlo : -21 ≤ n) (hhi : n ≤ 21) :
    rn8 ((n : ℝ) / 3) = (rn8ThirdNum n : ℝ) / 512 :=
  rn8_eq_of_isRNE8 (isRNE8_third n hlo hhi)

end Wave4QuantCurl
