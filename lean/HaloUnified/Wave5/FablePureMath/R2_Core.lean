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

namespace PureMathWave5.R2

/-! ### 1. Core Probability law-Derivative, Entropy, and Group Sample draw Definitions -/

/-- Finite-space expectation `E_p[f] = ∑ ω, p ω * f ω`. -/
noncomputable def expectedVal {Ω : Type*} [Fintype Ω] (p : Ω → ℝ) (f : Ω → ℝ) : ℝ :=
  ∑ ω : Ω, p ω * f ω

/-- Score function `S(θ, ω) = ∇_θ log p(θ, ω)` as a continuous linear functional. -/
noncomputable def scoreFn {Ω E : Type*} [NormedAddCommGroup E] [NormedSpace ℝ E]
    (p : E → Ω → ℝ) (θ : E) (ω : Ω) : E →L[ℝ] ℝ :=
  fderiv ℝ (fun θ' => Real.log (p θ' ω)) θ

/-- Product probability of `G` i.i.d. i.i.d. draws `∏_j p(τ_j)`. -/
noncomputable def drawProb {Ω : Type*} {G : ℕ} (p : Ω → ℝ) (τ : Fin G → Ω) : ℝ :=
  ∏ j : Fin G, p (τ j)

/-- Expected group score-functional estimator `E[(1/G) ∑_g A_g S_g]`. -/
noncomputable def expectedGroupGrad {Ω E : Type*} [Fintype Ω]
    [NormedAddCommGroup E] [NormedSpace ℝ E] {G : ℕ}
    (p : E → Ω → ℝ) (A : Fin G → (Fin G → Ω) → ℝ) (θ : E) : E →L[ℝ] ℝ :=
  ∑ τ : Fin G → Ω,
    drawProb (p θ) τ • (((1 : ℝ) / G) • ∑ g : Fin G, A g τ • scoreFn p θ (τ g))

/-- Baseline or weight `b_g` depends only on `τ_{-g}` (independent of `τ_g`). -/
def IsExclMeasurable {Ω : Type*} {G : ℕ} (b : Fin G → (Fin G → Ω) → ℝ) : Prop :=
  ∀ g τ τ', (∀ j ≠ g, τ j = τ' j) → b g τ = b g τ'

/-- Leave-one-out mean `(1 / (G - 1)) ∑_{j ≠ g} f(τ_j)`. -/
noncomputable def looMean {Ω : Type*} {G : ℕ} (f : Ω → ℝ) (g : Fin G) (τ : Fin G → Ω) : ℝ :=
  (1 / ((G : ℝ) - 1)) * ∑ j ∈ Finset.univ.erase g, f (τ j)

/-- Exact plain leave-one-out centered weight `A_g(τ) = R(τ_g) - b_{-g}(τ)`. -/
noncomputable def looAdv {Ω : Type*} {G : ℕ} (R : Ω → ℝ) (g : Fin G) (τ : Fin G → Ω) : ℝ :=
  R (τ g) - looMean R g τ

/-- Shannon entropy `H(p) = - ∑ ω, p ω * log (p ω)` in nats. -/
noncomputable def shannonEntropy {Ω : Type*} [Fintype Ω] (p : Ω → ℝ) : ℝ :=
  - ∑ ω : Ω, p ω * Real.log (p ω)

/-- Symbol negLogProb `ℓ(ω) = - log (p ω)` in nats. -/
noncomputable def negLogProb {Ω : Type*} (p : Ω → ℝ) (ω : Ω) : ℝ :=
  - Real.log (p ω)

/-- Sign function with `sgn(0) = 0` (matching Theorem-Ref Part B convention). -/
noncomputable def sgn (x : ℝ) : ℝ :=
  if 0 < x then 1 else if x < 0 then -1 else 0

/-- Theorem-Ref difficulty factor `κ_G(J) = 2 - J^(G-1) - (1-J)^(G-1)`. -/
noncomputable def kappaG (G : ℕ) (J : ℝ) : ℝ :=
  2 - J ^ (G - 1) - (1 - J) ^ (G - 1)

/-- Concrete 2-parameter expFamily probability law on 3 outcomes `Fin 3`, with third logit pinned to 0. -/
noncomputable def expSimplex3 (θ : ℝ × ℝ) (ω : Fin 3) : ℝ :=
  let Z := Real.exp θ.1 + Real.exp θ.2 + 1
  match ω.val with
  | 0 => Real.exp θ.1 / Z
  | 1 => Real.exp θ.2 / Z
  | _ => 1 / Z

/-! ### 2. Elementary Calculus and Score-Function Identities -/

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

lemma sum_fderiv_prob_eq_zero {Ω E : Type*} [Fintype Ω]
    [NormedAddCommGroup E] [NormedSpace ℝ E]
    {p : E → Ω → ℝ} {θ : E}
    (hdiff : ∀ ω, DifferentiableAt ℝ (fun θ' => p θ' ω) θ)
    (hsum : ∀ᶠ θ' in 𝓝 θ, ∑ ω : Ω, p θ' ω = 1) :
    ∑ ω : Ω, fderiv ℝ (fun θ' => p θ' ω) θ = 0 := by
  have hf : HasFDerivAt (fun θ' => ∑ ω : Ω, p θ' ω)
      (∑ ω : Ω, fderiv ℝ (fun θ' => p θ' ω) θ) θ :=
    HasFDerivAt.fun_sum fun ω _ => (hdiff ω).hasFDerivAt
  rw [← hf.fderiv]
  have hconst : fderiv ℝ (fun θ' => ∑ ω : Ω, p θ' ω) θ = fderiv ℝ (fun _ : E => (1 : ℝ)) θ :=
    Filter.EventuallyEq.fderiv_eq hsum
  rw [hconst, fderiv_const_apply]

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
  exact sum_fderiv_prob_eq_zero hdiff hsum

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

lemma expectedVal_fderiv_prob {Ω E : Type*} [Fintype Ω]
    [NormedAddCommGroup E] [NormedSpace ℝ E]
    {p : E → Ω → ℝ} (f : Ω → ℝ) {θ : E}
    (hdiff : ∀ ω, DifferentiableAt ℝ (fun θ' => p θ' ω) θ) :
    HasFDerivAt (fun θ' => expectedVal (p θ') f)
      (∑ ω : Ω, f ω • fderiv ℝ (fun θ' => p θ' ω) θ) θ := by
  unfold expectedVal
  exact HasFDerivAt.fun_sum fun ω _ => (hdiff ω).hasFDerivAt.mul_const (f ω)

/-- Exact Fréchet derivative of `p_ω - p_ω log p_ω` is `(-log p_ω) • dp_ω`. -/
lemma p_sub_p_log_hasFDerivAt {E : Type*} [NormedAddCommGroup E] [NormedSpace ℝ E]
    {q : E → ℝ} {θ : E} (hpos : 0 < q θ) (hdiff : DifferentiableAt ℝ q θ) :
    HasFDerivAt (fun θ' => q θ' - q θ' * Real.log (q θ'))
      ((-Real.log (q θ)) • fderiv ℝ q θ) θ := by
  have hne : q θ ≠ 0 := ne_of_gt hpos
  have hq : HasFDerivAt q (fderiv ℝ q θ) θ := hdiff.hasFDerivAt
  have hlog : HasFDerivAt (fun θ' => Real.log (q θ')) ((q θ)⁻¹ • fderiv ℝ q θ) θ :=
    hq.log hne
  have hmul : HasFDerivAt (fun θ' => q θ' * Real.log (q θ'))
      (q θ • ((q θ)⁻¹ • fderiv ℝ q θ) + Real.log (q θ) • fderiv ℝ q θ) θ :=
    hq.mul hlog
  have hsub := hq.sub hmul
  convert hsub using 1
  ext x
  simp only [FunLike.coe_sub, FunLike.coe_add, FunLike.coe_smul,
    Pi.sub_apply, Pi.add_apply, Pi.smul_apply, smul_eq_mul]
  field_simp [hne]
  ring

/-- Exact Fréchet derivative of Shannon entropy `H(p_θ)` equals `∑ ω, (-log p_ω) • dp_ω`. -/
lemma shannonEntropy_hasFDerivAt_prob {Ω E : Type*} [Fintype Ω]
    [NormedAddCommGroup E] [NormedSpace ℝ E]
    {p : E → Ω → ℝ} {θ : E}
    (hpos : ∀ ω, 0 < p θ ω)
    (hdiff : ∀ ω, DifferentiableAt ℝ (fun θ' => p θ' ω) θ)
    (hsum : ∀ᶠ θ' in 𝓝 θ, ∑ ω : Ω, p θ' ω = 1) :
    HasFDerivAt (fun θ' => shannonEntropy (p θ'))
      (∑ ω : Ω, (-Real.log (p θ ω)) • fderiv ℝ (fun θ' => p θ' ω) θ) θ := by
  have hsum_term : HasFDerivAt (fun θ' => ∑ ω : Ω, (p θ' ω - p θ' ω * Real.log (p θ' ω)))
      (∑ ω : Ω, (-Real.log (p θ ω)) • fderiv ℝ (fun θ' => p θ' ω) θ) θ :=
    HasFDerivAt.fun_sum fun ω _ => p_sub_p_log_hasFDerivAt (hpos ω) (hdiff ω)
  have heq : (fun θ' => shannonEntropy (p θ')) =ᶠ[𝓝 θ]
      (fun θ' => (∑ ω : Ω, (p θ' ω - p θ' ω * Real.log (p θ' ω))) - 1) := by
    filter_upwards [hsum] with θ' hθ'
    unfold shannonEntropy
    rw [Finset.sum_sub_distrib, hθ']
    ring
  exact (hsum_term.sub_const 1).congr_of_eventuallyEq heq

/-- Exact Fréchet derivative of Shannon entropy in score form `E_p[(-log p) ∇log p]`. -/
lemma shannonEntropy_hasFDerivAt_score {Ω E : Type*} [Fintype Ω]
    [NormedAddCommGroup E] [NormedSpace ℝ E]
    {p : E → Ω → ℝ} {θ : E}
    (hpos : ∀ ω, 0 < p θ ω)
    (hdiff : ∀ ω, DifferentiableAt ℝ (fun θ' => p θ' ω) θ)
    (hsum : ∀ᶠ θ' in 𝓝 θ, ∑ ω : Ω, p θ' ω = 1) :
    HasFDerivAt (fun θ' => shannonEntropy (p θ'))
      (∑ ω : Ω, (p θ ω * (-Real.log (p θ ω))) • scoreFn p θ ω) θ := by
  convert shannonEntropy_hasFDerivAt_prob hpos hdiff hsum using 1
  refine Finset.sum_congr rfl fun ω _ => ?_
  rw [← score_mul_prob (hpos ω) (hdiff ω), smul_smul, mul_comm]

/-- Centered local entropy identity: `∇H(p) = -E_p[(log p + H(p)) ∇log p]`. -/
lemma shannonEntropy_fderiv_centered {Ω E : Type*} [Fintype Ω]
    [NormedAddCommGroup E] [NormedSpace ℝ E]
    {p : E → Ω → ℝ} {θ : E}
    (hpos : ∀ ω, 0 < p θ ω)
    (hdiff : ∀ ω, DifferentiableAt ℝ (fun θ' => p θ' ω) θ)
    (hsum : ∀ᶠ θ' in 𝓝 θ, ∑ ω : Ω, p θ' ω = 1) :
    fderiv ℝ (fun θ' => shannonEntropy (p θ')) θ =
      - ∑ ω : Ω, (p θ ω * (Real.log (p θ ω) + shannonEntropy (p θ))) • scoreFn p θ ω := by
  rw [(shannonEntropy_hasFDerivAt_score hpos hdiff hsum).fderiv]
  have hS0 : ∑ ω : Ω, p θ ω • scoreFn p θ ω = 0 := expected_score_eq_zero hpos hdiff hsum
  have hshift : ∑ ω : Ω, (p θ ω * shannonEntropy (p θ)) • scoreFn p θ ω = 0 := by
    calc ∑ ω : Ω, (p θ ω * shannonEntropy (p θ)) • scoreFn p θ ω
        = shannonEntropy (p θ) • ∑ ω : Ω, p θ ω • scoreFn p θ ω := by
            rw [Finset.smul_sum]
            refine Finset.sum_congr rfl fun ω _ => ?_
            rw [smul_smul, mul_comm]
      _ = 0 := by rw [hS0, smul_zero]
  ext x
  have hshift_x : (∑ ω : Ω, (p θ ω * shannonEntropy (p θ)) • scoreFn p θ ω) x = 0 := by
    rw [hshift]; rfl
  simp only [FunLike.coe_neg, FunLike.coe_sum, FunLike.coe_smul,
    Pi.neg_apply, Finset.sum_apply, Pi.smul_apply, smul_eq_mul] at hshift_x ⊢
  have hsum_add : ∑ ω : Ω, p θ ω * (Real.log (p θ ω) + shannonEntropy (p θ)) * scoreFn p θ ω x =
      (∑ ω : Ω, p θ ω * Real.log (p θ ω) * scoreFn p θ ω x) +
      (∑ ω : Ω, p θ ω * shannonEntropy (p θ) * scoreFn p θ ω x) := by
    rw [← Finset.sum_add_distrib]
    refine Finset.sum_congr rfl fun ω _ => by ring
  rw [hsum_add, hshift_x, add_zero, ← Finset.sum_neg_distrib]
  refine Finset.sum_congr rfl fun ω _ => by ring

/-- `C^2` regularity of expected value `J(θ)` from `C^2` policies. -/
lemma expectedVal_contDiffAt {Ω E : Type*} [Fintype Ω]
    [NormedAddCommGroup E] [NormedSpace ℝ E]
    {p : E → Ω → ℝ} (f : Ω → ℝ) {θ : E}
    (hc2 : ∀ ω, ContDiffAt ℝ 2 (fun θ' => p θ' ω) θ) :
    ContDiffAt ℝ 2 (fun θ' => expectedVal (p θ') f) θ := by
  unfold expectedVal
  exact ContDiffAt.sum fun ω _ => (hc2 ω).mul contDiffAt_const

/-- `C^2` regularity of Shannon entropy `H(p_θ)` from positive `C^2` policies. -/
lemma shannonEntropy_contDiffAt {Ω E : Type*} [Fintype Ω]
    [NormedAddCommGroup E] [NormedSpace ℝ E]
    {p : E → Ω → ℝ} {θ : E}
    (hpos : ∀ ω, 0 < p θ ω)
    (hc2 : ∀ ω, ContDiffAt ℝ 2 (fun θ' => p θ' ω) θ) :
    ContDiffAt ℝ 2 (fun θ' => shannonEntropy (p θ')) θ := by
  unfold shannonEntropy
  exact (ContDiffAt.sum fun ω _ => (hc2 ω).mul ((hc2 ω).log (ne_of_gt (hpos ω)))).neg

/-! ### 3. Product-Space Sample draw Factorization and LOO Unbiasedness -/

lemma sum_drawProb_eq_one {Ω : Type*} [Fintype Ω] {G : ℕ}
    (q : Ω → ℝ) (hsum : ∑ ω : Ω, q ω = 1) :
    ∑ τ : Fin G → Ω, drawProb q τ = 1 := by
  unfold drawProb
  rw [← Fintype.prod_sum]
  simp [hsum]

/-- Splitting a product sum over `Fin G → Ω` at coordinate `g`. -/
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

lemma drawProb_split_at {Ω : Type*} {G : ℕ} (q : Ω → ℝ) (g : Fin G)
    (ω : Ω) (τ' : {j : Fin G // j ≠ g} → Ω) :
    drawProb q ((Equiv.piSplitAt g (fun _ : Fin G => Ω)).symm (ω, τ')) =
      q ω * ∏ j : {j : Fin G // j ≠ g}, q (τ' j) := by
  unfold drawProb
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
the `G`-i.i.d. draw expectation of `α(τ) • v(τ g)` factors as `E[α] • E[v]`. -/
lemma factor_excl_expectation {Ω V : Type*} [Fintype Ω]
    [AddCommGroup V] [Module ℝ V] {G : ℕ}
    (q : Ω → ℝ) (hq : ∑ ω : Ω, q ω = 1)
    (g : Fin G) (α : (Fin G → Ω) → ℝ)
    (hα : ∀ τ₁ τ₂, (∀ j ≠ g, τ₁ j = τ₂ j) → α τ₁ = α τ₂)
    (v : Ω → V) :
    ∑ τ : Fin G → Ω, drawProb q τ • (α τ • v (τ g)) =
      (∑ τ : Fin G → Ω, drawProb q τ * α τ) • (∑ ω : Ω, q ω • v ω) := by
  by_cases hne : Nonempty Ω
  · obtain ⟨ω₀⟩ := hne
    let e := Equiv.piSplitAt g (fun _ : Fin G => Ω)
    have hα_const : ∀ (ω : Ω) (τ' : {j : Fin G // j ≠ g} → Ω),
        α (e.symm (ω, τ')) = α (e.symm (ω₀, τ')) := by
      intro ω τ'
      apply hα
      intro j hj
      rw [piSplitAt_symm_apply_ne g ω τ' hj, piSplitAt_symm_apply_ne g ω₀ τ' hj]
    rw [sum_split_at g (fun τ => drawProb q τ • (α τ • v (τ g)))]
    have hLHS : (∑ ω : Ω, ∑ τ' : {j : Fin G // j ≠ g} → Ω,
        drawProb q (e.symm (ω, τ')) • (α (e.symm (ω, τ')) • v (e.symm (ω, τ') g))) =
        (∑ τ' : {j : Fin G // j ≠ g} → Ω,
          (∏ j : {j : Fin G // j ≠ g}, q (τ' j)) * α (e.symm (ω₀, τ'))) •
        (∑ ω : Ω, q ω • v ω) := by
      calc ∑ ω : Ω, ∑ τ' : {j : Fin G // j ≠ g} → Ω,
            drawProb q (e.symm (ω, τ')) • (α (e.symm (ω, τ')) • v (e.symm (ω, τ') g))
          = ∑ ω : Ω, ∑ τ' : {j : Fin G // j ≠ g} → Ω,
              ((∏ j : {j : Fin G // j ≠ g}, q (τ' j)) * α (e.symm (ω₀, τ'))) • (q ω • v ω) := by
              refine Finset.sum_congr rfl fun ω _ => Finset.sum_congr rfl fun τ' _ => ?_
              rw [drawProb_split_at, piSplitAt_symm_apply_self, hα_const ω τ',
                smul_smul, smul_smul]
              congr 1; ring
        _ = ∑ ω : Ω, (∑ τ' : {j : Fin G // j ≠ g} → Ω,
              (∏ j : {j : Fin G // j ≠ g}, q (τ' j)) * α (e.symm (ω₀, τ'))) • (q ω • v ω) := by
              refine Finset.sum_congr rfl fun ω _ => ?_
              rw [Finset.sum_smul]
        _ = (∑ τ' : {j : Fin G // j ≠ g} → Ω,
              (∏ j : {j : Fin G // j ≠ g}, q (τ' j)) * α (e.symm (ω₀, τ'))) •
            (∑ ω : Ω, q ω • v ω) := by
              rw [← Finset.smul_sum]
    have hScalar : (∑ τ : Fin G → Ω, drawProb q τ * α τ) =
        ∑ τ' : {j : Fin G // j ≠ g} → Ω,
          (∏ j : {j : Fin G // j ≠ g}, q (τ' j)) * α (e.symm (ω₀, τ')) := by
      rw [sum_split_at g (fun τ => drawProb q τ * α τ)]
      calc ∑ ω : Ω, ∑ τ' : {j : Fin G // j ≠ g} → Ω,
            drawProb q (e.symm (ω, τ')) * α (e.symm (ω, τ'))
          = ∑ ω : Ω, q ω * ∑ τ' : {j : Fin G // j ≠ g} → Ω,
              (∏ j : {j : Fin G // j ≠ g}, q (τ' j)) * α (e.symm (ω₀, τ')) := by
              refine Finset.sum_congr rfl fun ω _ => ?_
              rw [Finset.mul_sum]
              refine Finset.sum_congr rfl fun τ' _ => ?_
              rw [drawProb_split_at, hα_const ω τ', mul_assoc]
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

lemma looMean_excl {Ω : Type*} {G : ℕ} (f : Ω → ℝ) :
    IsExclMeasurable (looMean (G := G) f) := by
  intro g τ₁ τ₂ h
  unfold looMean
  congr 1
  refine Finset.sum_congr rfl fun j hj => ?_
  rw [h j (Finset.mem_erase.mp hj).1]

lemma expected_coord {Ω : Type*} [Fintype Ω] {G : ℕ}
    (q : Ω → ℝ) (hq : ∑ ω : Ω, q ω = 1) (f : Ω → ℝ) (j : Fin G) :
    ∑ τ : Fin G → Ω, drawProb q τ * f (τ j) = expectedVal q f := by
  have hfac := factor_excl_expectation (V := ℝ) q hq j (fun _ => (1 : ℝ))
    (fun _ _ _ => rfl) f
  simp only [smul_eq_mul, mul_one, one_mul] at hfac
  rw [hfac, sum_drawProb_eq_one q hq, one_mul]
  rfl

lemma expected_looMean {Ω : Type*} [Fintype Ω] {G : ℕ} (hG : 2 ≤ G)
    (q : Ω → ℝ) (hq : ∑ ω : Ω, q ω = 1) (f : Ω → ℝ) (g : Fin G) :
    ∑ τ : Fin G → Ω, drawProb q τ * looMean f g τ = expectedVal q f := by
  have hGm1 : ((G : ℝ) - 1) ≠ 0 := by
    have : (2 : ℝ) ≤ (G : ℝ) := by exact_mod_cast hG
    linarith
  unfold looMean
  calc ∑ τ : Fin G → Ω,
          drawProb q τ * ((1 / ((G : ℝ) - 1)) * ∑ j ∈ Finset.univ.erase g, f (τ j))
      = (1 / ((G : ℝ) - 1)) * ∑ τ : Fin G → Ω,
          ∑ j ∈ Finset.univ.erase g, drawProb q τ * f (τ j) := by
          rw [Finset.mul_sum]
          refine Finset.sum_congr rfl fun τ _ => ?_
          rw [← mul_assoc, mul_comm (drawProb q τ), mul_assoc, Finset.mul_sum]
    _ = (1 / ((G : ℝ) - 1)) * ∑ j ∈ Finset.univ.erase g,
          ∑ τ : Fin G → Ω, drawProb q τ * f (τ j) := by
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

/-- Unbiasedness of REINFORCE with any `τ_{-g}`-measurable baseline `b`. -/
theorem expectedGroupGrad_excl_baseline_exact {Ω E : Type*} [Fintype Ω]
    [NormedAddCommGroup E] [NormedSpace ℝ E] {G : ℕ} (hG : 1 ≤ G)
    (p : E → Ω → ℝ) (R : Ω → ℝ) (b : Fin G → (Fin G → Ω) → ℝ) (θ : E)
    (hpos : ∀ ω, 0 < p θ ω)
    (hdiff : ∀ ω, DifferentiableAt ℝ (fun θ' => p θ' ω) θ)
    (hsum : ∀ᶠ θ' in 𝓝 θ, ∑ ω : Ω, p θ' ω = 1)
    (hb : IsExclMeasurable b) :
    expectedGroupGrad p (fun g τ => R (τ g) - b g τ) θ =
      fderiv ℝ (fun θ' => expectedVal (p θ') R) θ := by
  have hGne : (G : ℝ) ≠ 0 := by positivity
  have hq : ∑ ω : Ω, p θ ω = 1 := sum_prob_eq_one_at hsum
  have hS0 : ∑ ω : Ω, p θ ω • scoreFn p θ ω = 0 := expected_score_eq_zero hpos hdiff hsum
  have hdR : ∑ ω : Ω, p θ ω • (R ω • scoreFn p θ ω) =
      fderiv ℝ (fun θ' => expectedVal (p θ') R) θ := by
    rw [← expectedVal_fderiv R hpos hdiff]
    refine Finset.sum_congr rfl fun ω _ => by rw [smul_smul]
  have hsingle : ∀ g : Fin G,
      ∑ τ : Fin G → Ω, drawProb (p θ) τ • ((R (τ g) - b g τ) • scoreFn p θ (τ g)) =
      fderiv ℝ (fun θ' => expectedVal (p θ') R) θ := by
    intro g
    have hsplit : ∀ τ : Fin G → Ω,
        drawProb (p θ) τ • ((R (τ g) - b g τ) • scoreFn p θ (τ g)) =
        drawProb (p θ) τ • ((1 : ℝ) • (R (τ g) • scoreFn p θ (τ g))) -
        drawProb (p θ) τ • (b g τ • scoreFn p θ (τ g)) := by
      intro τ
      ext x
      simp only [FunLike.coe_sub, FunLike.coe_smul, Pi.sub_apply, Pi.smul_apply, smul_eq_mul]
      ring
    simp_rw [hsplit, Finset.sum_sub_distrib]
    rw [factor_excl_expectation (p θ) hq g (fun _ => (1 : ℝ)) (fun _ _ _ => rfl)
        (fun ω => R ω • scoreFn p θ ω)]
    rw [factor_excl_expectation (p θ) hq g (b g) (hb g) (scoreFn p θ)]
    simp only [mul_one, sum_drawProb_eq_one (p θ) hq, one_smul, hdR, hS0, smul_zero, sub_zero]
  unfold expectedGroupGrad
  calc ∑ τ : Fin G → Ω, drawProb (p θ) τ •
          (((1 : ℝ) / G) • ∑ g : Fin G, (R (τ g) - b g τ) • scoreFn p θ (τ g))
      = ((1 : ℝ) / G) • ∑ g : Fin G, ∑ τ : Fin G → Ω,
          drawProb (p θ) τ • ((R (τ g) - b g τ) • scoreFn p θ (τ g)) := by
          have h1 : ∀ τ : Fin G → Ω,
              drawProb (p θ) τ • (((1 : ℝ) / G) • ∑ g : Fin G,
                (R (τ g) - b g τ) • scoreFn p θ (τ g)) =
              ((1 : ℝ) / G) • ∑ g : Fin G,
                drawProb (p θ) τ • ((R (τ g) - b g τ) • scoreFn p θ (τ g)) := by
            intro τ; rw [smul_comm, Finset.smul_sum]
          simp_rw [h1]
          rw [← Finset.smul_sum, Finset.sum_comm]
    _ = ((1 : ℝ) / G) • ∑ _g : Fin G, fderiv ℝ (fun θ' => expectedVal (p θ') R) θ := by
          congr 1; exact Finset.sum_congr rfl fun g _ => hsingle g
    _ = fderiv ℝ (fun θ' => expectedVal (p θ') R) θ := by
          rw [Finset.sum_const, Finset.card_univ, Fintype.card_fin, ← Nat.cast_smul_eq_nsmul ℝ,
            smul_smul, one_div, inv_mul_cancel₀ hGne, one_smul]

/-- Unbiasedness of plain LOO REINFORCE for all `G ≥ 2`. -/
theorem expectedGroupGrad_loo_exact {Ω E : Type*} [Fintype Ω]
    [NormedAddCommGroup E] [NormedSpace ℝ E] {G : ℕ} (hG : 2 ≤ G)
    (p : E → Ω → ℝ) (R : Ω → ℝ) (θ : E)
    (hpos : ∀ ω, 0 < p θ ω)
    (hdiff : ∀ ω, DifferentiableAt ℝ (fun θ' => p θ' ω) θ)
    (hsum : ∀ᶠ θ' in 𝓝 θ, ∑ ω : Ω, p θ' ω = 1) :
    expectedGroupGrad (G := G) p (looAdv (G := G) R) θ =
      fderiv ℝ (fun θ' => expectedVal (p θ') R) θ :=
  expectedGroupGrad_excl_baseline_exact (G := G) (by omega) p R (looMean (G := G) R) θ
    hpos hdiff hsum (looMean_excl R)

/-! ### 4. Schwarz / Clairaut Differential-Geometry Lemmas -/

/-- Schwarz / Clairaut non-exactness obstruction: if the antisymmetric curl of `ω`
at `θ` is nonzero on some tangent pair `(u, v)`, then no `C^2` scalar potential `U`
has `∇U = ω` on any neighborhood of `θ`. -/
theorem schwarz_nonexact_obstruction {E : Type*} [NormedAddCommGroup E] [NormedSpace ℝ E]
    {ω : E → (E →L[ℝ] ℝ)} {θ u v : E}
    (hcurl : fderiv ℝ ω θ u v ≠ fderiv ℝ ω θ v u) :
    ¬ ∃ U : E → ℝ, ContDiffAt ℝ 2 U θ ∧ ∀ᶠ θ' in 𝓝 θ, fderiv ℝ U θ' = ω θ' := by
  rintro ⟨U, hU2, hUeq⟩
  have hmin2 : minSmoothness ℝ 2 ≤ (2 : WithTop ℕ∞) := by simp
  have hsymU : fderiv ℝ (fderiv ℝ U) θ u v = fderiv ℝ (fderiv ℝ U) θ v u :=
    hU2.isSymmSndFDerivAt hmin2 u v
  have hEq : fderiv ℝ (fderiv ℝ U) θ = fderiv ℝ ω θ :=
    Filter.EventuallyEq.fderiv_eq hUeq
  rw [hEq] at hsymU
  exact hcurl hsymU

/-- Converse: any exact derivative of a `C^2` potential has identically zero curl. -/
theorem schwarz_zero_curl {E : Type*} [NormedAddCommGroup E] [NormedSpace ℝ E]
    {U : E → ℝ} {ω : E → (E →L[ℝ] ℝ)} {θ : E}
    (hU2 : ContDiffAt ℝ 2 U θ)
    (hUeq : ∀ᶠ θ' in 𝓝 θ, fderiv ℝ U θ' = ω θ') :
    ∀ u v : E, fderiv ℝ ω θ u v - fderiv ℝ ω θ v u = 0 := by
  intro u v
  have hmin2 : minSmoothness ℝ 2 ≤ (2 : WithTop ℕ∞) := by simp
  have hsymU : fderiv ℝ (fderiv ℝ U) θ u v = fderiv ℝ (fderiv ℝ U) θ v u :=
    hU2.isSymmSndFDerivAt hmin2 u v
  have hEq : fderiv ℝ (fderiv ℝ U) θ = fderiv ℝ ω θ :=
    Filter.EventuallyEq.fderiv_eq hUeq
  rw [hEq] at hsymU
  linarith

/-! ### 5. Concrete 3-Outcome ExpFamily Chart Lemmas -/

lemma expSimplex3_denom_pos (θ : ℝ × ℝ) : 0 < Real.exp θ.1 + Real.exp θ.2 + 1 := by
  positivity

lemma expSimplex3_pos (θ : ℝ × ℝ) (ω : Fin 3) : 0 < expSimplex3 θ ω := by
  have hZ := expSimplex3_denom_pos θ
  fin_cases ω <;> simp only [expSimplex3] <;> positivity

lemma expSimplex3_sum_one (θ : ℝ × ℝ) : ∑ ω : Fin 3, expSimplex3 θ ω = 1 := by
  rw [Fin.sum_univ_three]
  have hZ : Real.exp θ.1 + Real.exp θ.2 + 1 ≠ 0 := ne_of_gt (expSimplex3_denom_pos θ)
  simp [expSimplex3]
  field_simp [hZ]

lemma expSimplex3_contDiff (ω : Fin 3) : ContDiff ℝ 2 (fun θ : ℝ × ℝ => expSimplex3 θ ω) := by
  have h1 : ContDiff ℝ 2 (fun θ : ℝ × ℝ => Real.exp θ.1) := Real.contDiff_exp.comp contDiff_fst
  have h2 : ContDiff ℝ 2 (fun θ : ℝ × ℝ => Real.exp θ.2) := Real.contDiff_exp.comp contDiff_snd
  have hZ : ContDiff ℝ 2 (fun θ : ℝ × ℝ => Real.exp θ.1 + Real.exp θ.2 + 1) :=
    (h1.add h2).add contDiff_const
  have hZne : ∀ θ : ℝ × ℝ, Real.exp θ.1 + Real.exp θ.2 + 1 ≠ 0 :=
    fun θ => ne_of_gt (expSimplex3_denom_pos θ)
  fin_cases ω
  · exact h1.div hZ hZne
  · exact h2.div hZ hZne
  · exact contDiff_const.div hZ hZne

end PureMathWave5.R2
