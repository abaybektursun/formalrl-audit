import Mathlib.Analysis.Calculus.FDeriv.Basic
import Mathlib.Analysis.Calculus.FDeriv.Add
import Mathlib.Analysis.Calculus.FDeriv.Mul
import Mathlib.Analysis.Calculus.FDeriv.Comp
import Mathlib.Analysis.Calculus.FDeriv.Symmetric
import Mathlib.Analysis.SpecialFunctions.Log.Deriv
import Mathlib.Algebra.BigOperators.Group.Finset.Basic
import Mathlib.Algebra.BigOperators.Fin
import Mathlib.Data.Fintype.Pi
import Mathlib.Data.Finset.Powerset

open scoped BigOperators Topology

namespace Wave4GRPOContact

/-! ### Core RLVR Definitions (matching `HaloUnified.Wave1.Core.E9`) -/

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

/-- Product probability of `G` i.i.d. rollouts `∏_j p(τ_j)`. -/
noncomputable def rolloutProb {Ω : Type*} {G : ℕ} (p : Ω → ℝ) (τ : Fin G → Ω) : ℝ :=
  ∏ j : Fin G, p (τ j)

/-- Expectation of a `G`-rollout function `H : (Fin G → Ω) → ℝ` under `p^⊗G`. -/
noncomputable def expectedGroupVal {Ω : Type*} [Fintype Ω] {G : ℕ}
    (p : Ω → ℝ) (H : (Fin G → Ω) → ℝ) : ℝ :=
  ∑ τ : Fin G → Ω, rolloutProb p τ * H τ

/-- Expected group policy-gradient estimator `E[(1/G) ∑_g A_g S_g]`. -/
noncomputable def expectedGroupGrad {Ω E : Type*} [Fintype Ω]
    [NormedAddCommGroup E] [NormedSpace ℝ E] {G : ℕ}
    (p : E → Ω → ℝ) (A : Fin G → (Fin G → Ω) → ℝ) (θ : E) : E →L[ℝ] ℝ :=
  ∑ τ : Fin G → Ω,
    rolloutProb (p θ) τ • (((1 : ℝ) / G) • ∑ g : Fin G, A g τ • scoreFn p θ (τ g))

/-- Baseline `b_g` depends only on `τ_{-g}` (independent of `τ_g`). -/
def IsExclMeasurable {Ω : Type*} {G : ℕ} (b : Fin G → (Fin G → Ω) → ℝ) : Prop :=
  ∀ g τ τ', (∀ j ≠ g, τ j = τ' j) → b g τ = b g τ'

/-- A `G`-rollout function `H` is totally symmetric under permutations of `Fin G`. -/
def IsGroupSymmetric {Ω : Type*} {G : ℕ} (H : (Fin G → Ω) → ℝ) : Prop :=
  ∀ (σ : Equiv.Perm (Fin G)) (τ : Fin G → Ω), H (τ ∘ σ) = H τ

/-- Pairwise advantage lifted to `G = 2`: `A 0 τ = ψ (τ 0) (τ 1)`, `A 1 τ = ψ (τ 1) (τ 0)`. -/
def pairAdv {Ω : Type*} (ψ : Ω → Ω → ℝ) (g : Fin 2) (τ : Fin 2 → Ω) : ℝ :=
  if g = 0 then ψ (τ 0) (τ 1) else ψ (τ 1) (τ 0)

/-! ### Simplex Parametrization `Δ_n° ⊂ ℝ^n` -/

/-- Free-coordinate parametrization of the `n`-simplex `Δ_n` in `Fin (n + 1)`:
`pSimplex x i.castSucc = x i` for `i : Fin n`, and `pSimplex x (Fin.last n) = 1 - ∑ i, x i`. -/
def pSimplex {n : ℕ} (x : Fin n → ℝ) : Fin (n + 1) → ℝ :=
  Fin.lastCases (1 - ∑ i : Fin n, x i) x

/-- Open `n`-simplex `Δ_n°`: all `n + 1` probabilities strictly positive. -/
def inOpenSimplex {n : ℕ} (x : Fin n → ℝ) : Prop :=
  ∀ j : Fin (n + 1), 0 < pSimplex x j

lemma pSimplex_castSucc {n : ℕ} (x : Fin n → ℝ) (i : Fin n) :
    pSimplex x i.castSucc = x i :=
  Fin.lastCases_castSucc i

lemma pSimplex_last {n : ℕ} (x : Fin n → ℝ) :
    pSimplex x (Fin.last n) = 1 - ∑ i : Fin n, x i :=
  Fin.lastCases_last

lemma pSimplex_sum_eq_one {n : ℕ} (x : Fin n → ℝ) :
    ∑ j : Fin (n + 1), pSimplex x j = 1 := by
  rw [Fin.sum_univ_castSucc]
  simp only [pSimplex_castSucc, pSimplex_last]
  ring

lemma pSimplex_hasFDerivAt_castSucc {n : ℕ} (x : Fin n → ℝ) (i : Fin n) :
    HasFDerivAt (fun x' : Fin n → ℝ => pSimplex x' i.castSucc)
      (ContinuousLinearMap.proj (R := ℝ) (φ := fun _ : Fin n => ℝ) i) x := by
  have hfun : (fun x' : Fin n → ℝ => pSimplex x' i.castSucc) = fun x' => x' i := by
    funext x'; exact pSimplex_castSucc x' i
  rw [hfun]
  exact (ContinuousLinearMap.proj (R := ℝ) (φ := fun _ : Fin n => ℝ) i).hasFDerivAt

lemma pSimplex_hasFDerivAt_last {n : ℕ} (x : Fin n → ℝ) :
    HasFDerivAt (fun x' : Fin n → ℝ => pSimplex x' (Fin.last n))
      (-∑ i : Fin n, ContinuousLinearMap.proj (R := ℝ) (φ := fun _ : Fin n => ℝ) i) x := by
  have hfun : (fun x' : Fin n → ℝ => pSimplex x' (Fin.last n)) =
      fun x' => (1 : ℝ) - ∑ i : Fin n, x' i := by
    funext x'; exact pSimplex_last x'
  rw [hfun]
  have hsum : HasFDerivAt (fun x' : Fin n → ℝ => ∑ i : Fin n, x' i)
      (∑ i : Fin n, ContinuousLinearMap.proj (R := ℝ) (φ := fun _ : Fin n => ℝ) i) x :=
    HasFDerivAt.fun_sum fun i _ =>
      (ContinuousLinearMap.proj (R := ℝ) (φ := fun _ : Fin n => ℝ) i).hasFDerivAt
  have hsub := (hasFDerivAt_const (1 : ℝ) x).fun_sub hsum
  simpa using hsub

lemma pSimplex_differentiableAt {n : ℕ} (x : Fin n → ℝ) (j : Fin (n + 1)) :
    DifferentiableAt ℝ (fun x' : Fin n → ℝ => pSimplex x' j) x := by
  refine Fin.lastCases ?_ ?_ j
  · exact (pSimplex_hasFDerivAt_last x).differentiableAt
  · intro i; exact (pSimplex_hasFDerivAt_castSucc x i).differentiableAt

lemma pSimplex_continuous {n : ℕ} (j : Fin (n + 1)) :
    Continuous (fun x : Fin n → ℝ => pSimplex x j) :=
  continuous_iff_continuousAt.mpr fun x => (pSimplex_differentiableAt x j).continuousAt

lemma inOpenSimplex_eventually {n : ℕ} {x : Fin n → ℝ} (hx : inOpenSimplex x) :
    ∀ᶠ x' in 𝓝 x, inOpenSimplex x' := by
  have hall : ∀ j : Fin (n + 1), ∀ᶠ x' in 𝓝 x, 0 < pSimplex x' j := fun j =>
    (pSimplex_continuous j).continuousAt.eventually (Ioi_mem_nhds (hx j))
  exact Filter.eventually_all.mpr hall

/-! ### Core Policy-Gradient & U-Statistic Lemmas -/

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

/-- Key U-statistic factorization lemma: if `α` does not depend on coordinate `g`,
the `G`-rollout expectation of `α(τ) • v(τ g)` factors as `E[α] • E[v]`. -/
lemma factor_excl_expectation {Ω V : Type*} [Fintype Ω]
    [AddCommGroup V] [Module ℝ V] {G : ℕ}
    (q : Ω → ℝ) (hq : ∑ ω : Ω, q ω = 1)
    (g : Fin G) (α : (Fin G → Ω) → ℝ)
    (hα : ∀ τ₁ τ₂, (∀ j ≠ g, τ₁ j = τ₂ j) → α τ₁ = α τ₂)
    (v : Ω → V) :
    ∑ τ : Fin G → Ω, rolloutProb q τ • (α τ • v (τ g)) =
      (∑ τ : Fin G → Ω, rolloutProb q τ * α τ) • (∑ ω : Ω, q ω • v ω) := by
  by_cases hne : Nonempty Ω
  · obtain ⟨ω₀⟩ := hne
    let e := Equiv.piSplitAt g (fun _ : Fin G => Ω)
    have hα_const : ∀ (ω : Ω) (τ' : {j : Fin G // j ≠ g} → Ω),
        α (e.symm (ω, τ')) = α (e.symm (ω₀, τ')) := by
      intro ω τ'
      apply hα
      intro j hj
      rw [piSplitAt_symm_apply_ne g ω τ' hj, piSplitAt_symm_apply_ne g ω₀ τ' hj]
    rw [sum_split_at g (fun τ => rolloutProb q τ • (α τ • v (τ g)))]
    have hLHS : (∑ ω : Ω, ∑ τ' : {j : Fin G // j ≠ g} → Ω,
        rolloutProb q (e.symm (ω, τ')) • (α (e.symm (ω, τ')) • v (e.symm (ω, τ') g))) =
        (∑ τ' : {j : Fin G // j ≠ g} → Ω,
          (∏ j : {j : Fin G // j ≠ g}, q (τ' j)) * α (e.symm (ω₀, τ'))) •
        (∑ ω : Ω, q ω • v ω) := by
      calc ∑ ω : Ω, ∑ τ' : {j : Fin G // j ≠ g} → Ω,
            rolloutProb q (e.symm (ω, τ')) • (α (e.symm (ω, τ')) • v (e.symm (ω, τ') g))
          = ∑ ω : Ω, ∑ τ' : {j : Fin G // j ≠ g} → Ω,
              ((∏ j : {j : Fin G // j ≠ g}, q (τ' j)) * α (e.symm (ω₀, τ'))) • (q ω • v ω) := by
              refine Finset.sum_congr rfl fun ω _ => Finset.sum_congr rfl fun τ' _ => ?_
              rw [rolloutProb_split_at, piSplitAt_symm_apply_self, hα_const ω τ', smul_smul, smul_smul]
              congr 1; ring
        _ = ∑ ω : Ω, (∑ τ' : {j : Fin G // j ≠ g} → Ω,
              (∏ j : {j : Fin G // j ≠ g}, q (τ' j)) * α (e.symm (ω₀, τ'))) • (q ω • v ω) := by
              refine Finset.sum_congr rfl fun ω _ => ?_
              rw [Finset.sum_smul]
        _ = (∑ τ' : {j : Fin G // j ≠ g} → Ω,
              (∏ j : {j : Fin G // j ≠ g}, q (τ' j)) * α (e.symm (ω₀, τ'))) •
            (∑ ω : Ω, q ω • v ω) := by
              rw [← Finset.smul_sum]
    have hScalar : (∑ τ : Fin G → Ω, rolloutProb q τ * α τ) =
        ∑ τ' : {j : Fin G // j ≠ g} → Ω,
          (∏ j : {j : Fin G // j ≠ g}, q (τ' j)) * α (e.symm (ω₀, τ')) := by
      rw [sum_split_at g (fun τ => rolloutProb q τ * α τ)]
      calc ∑ ω : Ω, ∑ τ' : {j : Fin G // j ≠ g} → Ω,
            rolloutProb q (e.symm (ω, τ')) * α (e.symm (ω, τ'))
          = ∑ ω : Ω, q ω * ∑ τ' : {j : Fin G // j ≠ g} → Ω,
              (∏ j : {j : Fin G // j ≠ g}, q (τ' j)) * α (e.symm (ω₀, τ')) := by
              refine Finset.sum_congr rfl fun ω _ => ?_
              rw [Finset.mul_sum]
              refine Finset.sum_congr rfl fun τ' _ => ?_
              rw [rolloutProb_split_at, hα_const ω τ', mul_assoc]
        _ = (∑ ω : Ω, q ω) * ∑ τ' : {j : Fin G // j ≠ g} → Ω,
              (∏ j : {j : Fin G // j ≠ g}, q (τ' j)) * α (e.symm (ω₀, τ')) := by
              rw [← Finset.sum_mul]
        _ = ∑ τ' : {j : Fin G // j ≠ g} → Ω,
              (∏ j : {j : Fin G // j ≠ g}, q (τ' j)) * α (e.symm (ω₀, τ')) := by
              rw [hq, one_mul]
    rw [hLHS, hScalar]
  · exfalso
    have : IsEmpty Ω := not_nonempty_iff.mp hne
    simp at hq

lemma expectedGroupGrad_eq_avg {Ω E : Type*} [Fintype Ω]
    [NormedAddCommGroup E] [NormedSpace ℝ E] {G : ℕ}
    (p : E → Ω → ℝ) (A : Fin G → (Fin G → Ω) → ℝ) (θ : E) :
    expectedGroupGrad p A θ =
      ((1 : ℝ) / G) • ∑ g : Fin G, ∑ τ : Fin G → Ω,
        rolloutProb (p θ) τ • (A g τ • scoreFn p θ (τ g)) := by
  unfold expectedGroupGrad
  have h1 : ∀ τ : Fin G → Ω,
      rolloutProb (p θ) τ • (((1 : ℝ) / G) • ∑ g : Fin G, A g τ • scoreFn p θ (τ g)) =
      ((1 : ℝ) / G) • ∑ g : Fin G, rolloutProb (p θ) τ • (A g τ • scoreFn p θ (τ g)) := by
    intro τ
    rw [smul_comm, Finset.smul_sum]
  simp_rw [h1]
  rw [← Finset.smul_sum, Finset.sum_comm]

lemma looMean_excl {Ω : Type*} {G : ℕ} (f : Ω → ℝ) :
    IsExclMeasurable (looMean (G := G) f) := by
  intro g τ₁ τ₂ h
  unfold looMean
  congr 1
  refine Finset.sum_congr rfl fun j hj => ?_
  rw [h j (Finset.mem_erase.mp hj).1]

lemma expected_coord {Ω : Type*} [Fintype Ω] {G : ℕ}
    (q : Ω → ℝ) (hq : ∑ ω : Ω, q ω = 1) (f : Ω → ℝ) (j : Fin G) :
    ∑ τ : Fin G → Ω, rolloutProb q τ * f (τ j) = expectedVal q f := by
  have hfac := factor_excl_expectation (V := ℝ) q hq j (fun _ => (1 : ℝ))
    (fun _ _ _ => rfl) f
  simp only [smul_eq_mul, mul_one, one_mul] at hfac
  rw [hfac, sum_rolloutProb_eq_one q hq, one_mul]
  rfl

lemma expected_looMean {Ω : Type*} [Fintype Ω] {G : ℕ} (hG : 2 ≤ G)
    (q : Ω → ℝ) (hq : ∑ ω : Ω, q ω = 1) (f : Ω → ℝ) (g : Fin G) :
    ∑ τ : Fin G → Ω, rolloutProb q τ * looMean f g τ = expectedVal q f := by
  have hGm1 : ((G : ℝ) - 1) ≠ 0 := by
    have : (2 : ℝ) ≤ (G : ℝ) := by exact_mod_cast hG
    linarith
  unfold looMean
  calc ∑ τ : Fin G → Ω, rolloutProb q τ * ((1 / ((G : ℝ) - 1)) * ∑ j ∈ Finset.univ.erase g, f (τ j))
      = (1 / ((G : ℝ) - 1)) * ∑ τ : Fin G → Ω, ∑ j ∈ Finset.univ.erase g, rolloutProb q τ * f (τ j) := by
          rw [Finset.mul_sum]
          refine Finset.sum_congr rfl fun τ _ => ?_
          rw [← mul_assoc, mul_comm (rolloutProb q τ), mul_assoc, Finset.mul_sum]
    _ = (1 / ((G : ℝ) - 1)) * ∑ j ∈ Finset.univ.erase g, ∑ τ : Fin G → Ω, rolloutProb q τ * f (τ j) := by
          rw [Finset.sum_comm]
    _ = (1 / ((G : ℝ) - 1)) * ∑ _j ∈ Finset.univ.erase g, expectedVal q f := by
          congr 1
          refine Finset.sum_congr rfl fun j _ => expected_coord q hq f j
    _ = (1 / ((G : ℝ) - 1)) * (((Finset.univ.erase g).card : ℝ) * expectedVal q f) := by
          rw [Finset.sum_const, nsmul_eq_mul]
    _ = expectedVal q f := by
          have hcard : ((Finset.univ.erase g).card : ℝ) = (G : ℝ) - 1 := by
            rw [Finset.card_erase_of_mem (Finset.mem_univ g), Finset.card_univ, Fintype.card_fin]
            have h1 : 1 ≤ G := by omega
            simp [Nat.cast_sub h1]
          rw [hcard, ← mul_assoc, one_div, inv_mul_cancel₀ hGm1, one_mul]

/-- Closed-form formula for the `G = 2` pairwise expected gradient on `Δ_n°`. -/
lemma expectedGroupGrad_pairAdv_simplex {n : ℕ}
    (ψ : Fin (n + 1) → Fin (n + 1) → ℝ)
    {x : Fin n → ℝ} (hx : inOpenSimplex x) :
    expectedGroupGrad pSimplex (pairAdv ψ) x =
      ∑ a : Fin n,
        (∑ j : Fin (n + 1), (ψ a.castSucc j - ψ (Fin.last n) j) * pSimplex x j) •
          ContinuousLinearMap.proj (R := ℝ) (φ := fun _ : Fin n => ℝ) a := by
  have hdiff : ∀ j : Fin (n + 1), DifferentiableAt ℝ (fun x' => pSimplex x' j) x :=
    pSimplex_differentiableAt x
  -- Rewrite the sum over Fin 2 → Fin (n + 1) explicitly as a double sum over a, b : Fin (n + 1)
  have hpair_single : ∀ g : Fin 2,
      ∑ τ : Fin 2 → Fin (n + 1),
        rolloutProb (pSimplex x) τ • (pairAdv ψ g τ • scoreFn pSimplex x (τ g)) =
      ∑ i : Fin (n + 1),
        (∑ j : Fin (n + 1), ψ i j * pSimplex x j) • fderiv ℝ (fun x' => pSimplex x' i) x := by
    intro g
    -- Equivalence between (Fin 2 → α) and α × α putting coordinate g first
    let e : (Fin 2 → Fin (n + 1)) ≃ Fin (n + 1) × Fin (n + 1) :=
      if hg : g = 0 then
        { toFun := fun τ => (τ 0, τ 1)
          invFun := fun p => ![p.1, p.2]
          left_inv := fun τ => by ext k; fin_cases k <;> rfl
          right_inv := fun ⟨_, _⟩ => rfl }
      else
        { toFun := fun τ => (τ 1, τ 0)
          invFun := fun p => ![p.2, p.1]
          left_inv := fun τ => by ext k; fin_cases k <;> rfl
          right_inv := fun ⟨_, _⟩ => rfl }
    have hreidx :
        ∑ τ : Fin 2 → Fin (n + 1),
          rolloutProb (pSimplex x) τ • (pairAdv ψ g τ • scoreFn pSimplex x (τ g)) =
        ∑ p : Fin (n + 1) × Fin (n + 1),
          (pSimplex x p.1 * pSimplex x p.2) • (ψ p.1 p.2 • scoreFn pSimplex x p.1) := by
      refine Fintype.sum_equiv e _ _ fun τ => ?_
      fin_cases g
      · dsimp [e, pairAdv, rolloutProb]
        rw [Fin.prod_univ_two]
      · dsimp [e, pairAdv, rolloutProb]
        rw [Fin.prod_univ_two]
        congr 1
        exact mul_comm _ _
    rw [hreidx, Fintype.sum_prod_type]
    refine Finset.sum_congr rfl fun i _ => ?_
    calc ∑ j : Fin (n + 1), (pSimplex x i * pSimplex x j) • (ψ i j • scoreFn pSimplex x i)
        = ∑ j : Fin (n + 1), (ψ i j * pSimplex x j) • (pSimplex x i • scoreFn pSimplex x i) := by
            refine Finset.sum_congr rfl fun j _ => ?_
            rw [smul_smul, smul_smul]
            congr 1; ring
      _ = (∑ j : Fin (n + 1), ψ i j * pSimplex x j) • (pSimplex x i • scoreFn pSimplex x i) := by
            rw [← Finset.sum_smul]
      _ = (∑ j : Fin (n + 1), ψ i j * pSimplex x j) • fderiv ℝ (fun x' => pSimplex x' i) x := by
            rw [score_mul_prob (hx i) (hdiff i)]
  rw [expectedGroupGrad_eq_avg]
  simp_rw [hpair_single]
  rw [Finset.sum_const, Finset.card_univ, Fintype.card_fin, ← Nat.cast_smul_eq_nsmul ℝ, smul_smul]
  have h2 : ((1 : ℝ) / (2 : ℕ)) * (2 : ℕ) = 1 := by norm_num
  rw [h2, one_smul]
  rw [Fin.sum_univ_castSucc]
  have hcast : ∀ a : Fin n,
      fderiv ℝ (fun x' : Fin n → ℝ => pSimplex x' a.castSucc) x =
        ContinuousLinearMap.proj (R := ℝ) (φ := fun _ : Fin n => ℝ) a := fun a =>
    (pSimplex_hasFDerivAt_castSucc x a).fderiv
  have hlast :
      fderiv ℝ (fun x' : Fin n → ℝ => pSimplex x' (Fin.last n)) x =
        -∑ a : Fin n, ContinuousLinearMap.proj (R := ℝ) (φ := fun _ : Fin n => ℝ) a :=
    (pSimplex_hasFDerivAt_last x).fderiv
  simp_rw [hcast, hlast]
  rw [smul_neg, Finset.smul_sum, ← sub_eq_add_neg, ← Finset.sum_sub_distrib]
  refine Finset.sum_congr rfl fun a _ => ?_
  ext v
  simp only [FunLike.coe_sub, FunLike.coe_smul,
    ContinuousLinearMap.proj_apply, Pi.sub_apply, Pi.smul_apply, smul_eq_mul]
  rw [← sub_mul, ← Finset.sum_sub_distrib]
  congr 1
  refine Finset.sum_congr rfl fun j _ => ?_
  ring

/-- Global affine extension of the `G = 2` expected 1-form `ω_ψ` on `ℝ^n`. -/
noncomputable def pairOneForm {n : ℕ} (ψ : Fin (n + 1) → Fin (n + 1) → ℝ)
    (x : Fin n → ℝ) : (Fin n → ℝ) →L[ℝ] ℝ :=
  ∑ a : Fin n,
    (∑ j : Fin (n + 1), (ψ a.castSucc j - ψ (Fin.last n) j) * pSimplex x j) •
      ContinuousLinearMap.proj (R := ℝ) (φ := fun _ : Fin n => ℝ) a

/-- Constant Fréchet derivative `D(ω_ψ)` of the `G = 2` affine 1-form on `ℝ^n`. -/
noncomputable def pairOneFormDeriv {n : ℕ} (ψ : Fin (n + 1) → Fin (n + 1) → ℝ) :
    (Fin n → ℝ) →L[ℝ] ((Fin n → ℝ) →L[ℝ] ℝ) :=
  ∑ a : Fin n,
    (∑ b : Fin n,
      (ψ a.castSucc b.castSucc - ψ (Fin.last n) b.castSucc
        - ψ a.castSucc (Fin.last n) + ψ (Fin.last n) (Fin.last n)) •
        ContinuousLinearMap.proj (R := ℝ) (φ := fun _ : Fin n => ℝ) b).smulRight
      (ContinuousLinearMap.proj (R := ℝ) (φ := fun _ : Fin n => ℝ) a)

lemma pairOneForm_coeff_eq {n : ℕ} (ψ : Fin (n + 1) → Fin (n + 1) → ℝ)
    (a : Fin n) (x : Fin n → ℝ) :
    (∑ j : Fin (n + 1), (ψ a.castSucc j - ψ (Fin.last n) j) * pSimplex x j) =
      (ψ a.castSucc (Fin.last n) - ψ (Fin.last n) (Fin.last n)) +
        ∑ b : Fin n,
          (ψ a.castSucc b.castSucc - ψ (Fin.last n) b.castSucc
            - ψ a.castSucc (Fin.last n) + ψ (Fin.last n) (Fin.last n)) * x b := by
  rw [Fin.sum_univ_castSucc]
  simp only [pSimplex_castSucc, pSimplex_last]
  have h1 : (ψ a.castSucc (Fin.last n) - ψ (Fin.last n) (Fin.last n)) * (1 - ∑ b : Fin n, x b) =
      (ψ a.castSucc (Fin.last n) - ψ (Fin.last n) (Fin.last n)) -
        ∑ b : Fin n, (ψ a.castSucc (Fin.last n) - ψ (Fin.last n) (Fin.last n)) * x b := by
    rw [mul_sub, mul_one, Finset.mul_sum]
  rw [h1]
  have h2 :
      (∑ b : Fin n, (ψ a.castSucc b.castSucc - ψ (Fin.last n) b.castSucc) * x b) -
        (∑ b : Fin n, (ψ a.castSucc (Fin.last n) - ψ (Fin.last n) (Fin.last n)) * x b) =
      ∑ b : Fin n,
        (ψ a.castSucc b.castSucc - ψ (Fin.last n) b.castSucc
          - ψ a.castSucc (Fin.last n) + ψ (Fin.last n) (Fin.last n)) * x b := by
    rw [← Finset.sum_sub_distrib]
    refine Finset.sum_congr rfl fun b _ => ?_
    ring
  linarith

lemma pairOneForm_apply_single {n : ℕ} (ψ : Fin (n + 1) → Fin (n + 1) → ℝ)
    (x : Fin n → ℝ) (k : Fin n) :
    pairOneForm ψ x (Pi.single k (1 : ℝ)) =
      ∑ j : Fin (n + 1), (ψ k.castSucc j - ψ (Fin.last n) j) * pSimplex x j := by
  unfold pairOneForm
  simp only [FunLike.coe_sum, Finset.sum_apply, FunLike.coe_smul, Pi.smul_apply,
    ContinuousLinearMap.proj_apply, smul_eq_mul, Pi.single_apply, mul_ite, mul_one, mul_zero,
    Finset.sum_ite_eq', Finset.mem_univ, ↓reduceIte]

lemma pairOneForm_hasFDerivAt {n : ℕ} (ψ : Fin (n + 1) → Fin (n + 1) → ℝ) (x : Fin n → ℝ) :
    HasFDerivAt (pairOneForm ψ) (pairOneFormDeriv ψ) x := by
  unfold pairOneForm pairOneFormDeriv
  refine HasFDerivAt.fun_sum fun a _ => ?_
  have hcoeff : HasFDerivAt
      (fun x' : Fin n → ℝ =>
        ∑ j : Fin (n + 1), (ψ a.castSucc j - ψ (Fin.last n) j) * pSimplex x' j)
      (∑ b : Fin n,
        (ψ a.castSucc b.castSucc - ψ (Fin.last n) b.castSucc
          - ψ a.castSucc (Fin.last n) + ψ (Fin.last n) (Fin.last n)) •
          ContinuousLinearMap.proj (R := ℝ) (φ := fun _ : Fin n => ℝ) b) x := by
    have hfun : (fun x' : Fin n → ℝ =>
        ∑ j : Fin (n + 1), (ψ a.castSucc j - ψ (Fin.last n) j) * pSimplex x' j) =
        fun x' => (ψ a.castSucc (Fin.last n) - ψ (Fin.last n) (Fin.last n)) +
          ∑ b : Fin n,
            (ψ a.castSucc b.castSucc - ψ (Fin.last n) b.castSucc
              - ψ a.castSucc (Fin.last n) + ψ (Fin.last n) (Fin.last n)) * x' b := by
      funext x'; exact pairOneForm_coeff_eq ψ a x'
    rw [hfun]
    have hsum : HasFDerivAt
        (fun x' : Fin n → ℝ => ∑ b : Fin n,
          (ψ a.castSucc b.castSucc - ψ (Fin.last n) b.castSucc
            - ψ a.castSucc (Fin.last n) + ψ (Fin.last n) (Fin.last n)) * x' b)
        (∑ b : Fin n,
          (ψ a.castSucc b.castSucc - ψ (Fin.last n) b.castSucc
            - ψ a.castSucc (Fin.last n) + ψ (Fin.last n) (Fin.last n)) •
            ContinuousLinearMap.proj (R := ℝ) (φ := fun _ : Fin n => ℝ) b) x :=
      HasFDerivAt.fun_sum fun b _ =>
        (ContinuousLinearMap.proj (R := ℝ) (φ := fun _ : Fin n => ℝ) b).hasFDerivAt.const_mul _
    exact hsum.const_add _
  exact hcoeff.smul_const (ContinuousLinearMap.proj (R := ℝ) (φ := fun _ : Fin n => ℝ) a)

lemma expectedGroupGrad_pairAdv_simplex_hasFDerivAt {n : ℕ}
    (ψ : Fin (n + 1) → Fin (n + 1) → ℝ)
    {x : Fin n → ℝ} (hx : inOpenSimplex x) :
    HasFDerivAt (expectedGroupGrad pSimplex (pairAdv ψ)) (pairOneFormDeriv ψ) x := by
  refine (pairOneForm_hasFDerivAt ψ x).congr_of_eventuallyEq ?_
  filter_upwards [inOpenSimplex_eventually hx] with x' hx'
  exact expectedGroupGrad_pairAdv_simplex ψ hx'

lemma pairOneFormDeriv_apply_single {n : ℕ} (ψ : Fin (n + 1) → Fin (n + 1) → ℝ)
    (i j : Fin n) :
    pairOneFormDeriv ψ (Pi.single i (1 : ℝ)) (Pi.single j (1 : ℝ)) =
      ψ j.castSucc i.castSucc - ψ (Fin.last n) i.castSucc
        - ψ j.castSucc (Fin.last n) + ψ (Fin.last n) (Fin.last n) := by
  unfold pairOneFormDeriv
  simp only [FunLike.coe_sum, Finset.sum_apply, ContinuousLinearMap.smulRight_apply,
    FunLike.coe_smul, Pi.smul_apply, ContinuousLinearMap.proj_apply, smul_eq_mul,
    Pi.single_apply, mul_ite, mul_one, mul_zero, Finset.sum_ite_eq', Finset.mem_univ, ↓reduceIte]

lemma pairOneFormDeriv_curl_single {n : ℕ} (ψ : Fin (n + 1) → Fin (n + 1) → ℝ)
    (i j : Fin n) :
    pairOneFormDeriv ψ (Pi.single i (1 : ℝ)) (Pi.single j (1 : ℝ)) -
      pairOneFormDeriv ψ (Pi.single j (1 : ℝ)) (Pi.single i (1 : ℝ)) =
    (ψ j.castSucc i.castSucc - ψ i.castSucc j.castSucc) +
      (ψ i.castSucc (Fin.last n) - ψ (Fin.last n) i.castSucc) +
      (ψ (Fin.last n) j.castSucc - ψ j.castSucc (Fin.last n)) := by
  rw [pairOneFormDeriv_apply_single, pairOneFormDeriv_apply_single]
  ring

/-! ### General Banach-Space Schwarz & Frobenius Obstructions -/

/-- If a 1-form `ω` has a local `C^2` scalar potential `U` at `x`, then `Dω x` is symmetric
(`dω = 0` at `x`). -/
theorem zero_curl_of_exact {E : Type*} [NormedAddCommGroup E] [NormedSpace ℝ E]
    {ω : E → (E →L[ℝ] ℝ)} {Dω : E →L[ℝ] (E →L[ℝ] ℝ)} {x : E}
    (hω : HasFDerivAt ω Dω x)
    (hex : ∃ U : E → ℝ, ContDiffAt ℝ 2 U x ∧ ∀ᶠ x' in 𝓝 x, fderiv ℝ U x' = ω x') :
    ∀ u v : E, Dω u v = Dω v u := by
  rcases hex with ⟨U, hU2, hUeq⟩
  have hmin2 : minSmoothness ℝ 2 ≤ (2 : WithTop ℕ∞) := by simp
  have hsymU : ∀ u v : E, fderiv ℝ (fderiv ℝ U) x u v = fderiv ℝ (fderiv ℝ U) x v u :=
    fun u v => hU2.isSymmSndFDerivAt hmin2 u v
  have hEq : fderiv ℝ (fderiv ℝ U) x = Dω := by
    rw [Filter.EventuallyEq.fderiv_eq hUeq, hω.fderiv]
  intro u v
  have h := hsymU u v
  rw [hEq] at h
  exact h

/-- If `Dω u v ≠ Dω v u`, then no `C^2` scalar potential `U` satisfies `∇ U = ω` near `x`. -/
theorem nonExact_of_nonzero_curl {E : Type*} [NormedAddCommGroup E] [NormedSpace ℝ E]
    {ω : E → (E →L[ℝ] ℝ)} {Dω : E →L[ℝ] (E →L[ℝ] ℝ)} {x u v : E}
    (hω : HasFDerivAt ω Dω x) (hcurl : Dω u v ≠ Dω v u) :
    ¬ ∃ U : E → ℝ, ContDiffAt ℝ 2 U x ∧ ∀ᶠ x' in 𝓝 x, fderiv ℝ U x' = ω x' :=
  fun hex => hcurl (zero_curl_of_exact hω hex u v)

/-- **General Banach-Space Frobenius Contact Obstruction Theorem**:
If `ω ∧ dω` evaluated on `(e0, e1, e2)` is nonzero at `x`, then NO differentiable nonzero
integrating factor `lam` (`lam x ≠ 0`) and `C^2` potential `U` can satisfy `∇ U = lam • ω`
on any neighborhood of `x`. -/
theorem no_integrating_factor_of_nonzero_frobenius {E : Type*}
    [NormedAddCommGroup E] [NormedSpace ℝ E]
    {ω : E → (E →L[ℝ] ℝ)} {Dω : E →L[ℝ] (E →L[ℝ] ℝ)} {x e0 e1 e2 : E}
    (hω : HasFDerivAt ω Dω x)
    (hfrob : ω x e0 * (Dω e1 e2 - Dω e2 e1) +
             ω x e1 * (Dω e2 e0 - Dω e0 e2) +
             ω x e2 * (Dω e0 e1 - Dω e1 e0) ≠ 0) :
    ¬ ∃ (lam U : E → ℝ),
        DifferentiableAt ℝ lam x ∧ lam x ≠ 0 ∧ ContDiffAt ℝ 2 U x ∧
        ∀ᶠ x' in 𝓝 x, fderiv ℝ U x' = lam x' • ω x' := by
  rintro ⟨lam, U, hlam, hlam_ne, hU2, hUeq⟩
  have hmin2 : minSmoothness ℝ 2 ≤ (2 : WithTop ℕ∞) := by simp
  have hprod : HasFDerivAt (fun x' => lam x' • ω x')
      (lam x • Dω + (fderiv ℝ lam x).smulRight (ω x)) x :=
    hlam.hasFDerivAt.smul hω
  have hEq : fderiv ℝ (fderiv ℝ U) x = lam x • Dω + (fderiv ℝ lam x).smulRight (ω x) := by
    rw [Filter.EventuallyEq.fderiv_eq hUeq, hprod.fderiv]
  have hsym : ∀ u v : E,
      lam x * (Dω u v - Dω v u) =
        fderiv ℝ lam x v * ω x u - fderiv ℝ lam x u * ω x v := by
    intro u v
    have hs := hU2.isSymmSndFDerivAt hmin2 u v
    rw [hEq] at hs
    simp only [FunLike.coe_add, FunLike.coe_smul, Pi.add_apply, Pi.smul_apply,
      ContinuousLinearMap.smulRight_apply, smul_eq_mul] at hs
    linarith
  have h01 := hsym e0 e1
  have h12 := hsym e1 e2
  have h20 := hsym e2 e0
  have hzero :
      lam x * (ω x e0 * (Dω e1 e2 - Dω e2 e1) +
               ω x e1 * (Dω e2 e0 - Dω e0 e2) +
               ω x e2 * (Dω e0 e1 - Dω e1 e0)) = 0 := by
    linear_combination ω x e0 * h12 + ω x e1 * h20 + ω x e2 * h01
  rcases mul_eq_zero.mp hzero with h1 | h2
  · exact hlam_ne h1
  · exact hfrob h2

end Wave4GRPOContact
