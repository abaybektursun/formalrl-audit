import Mathlib.Analysis.InnerProductSpace.PiL2
import Mathlib.LinearAlgebra.Matrix.NonsingularInverse
import HaloUnified.Wave5.THMB3.B3_1_ReducedPolarEquivalenceAndNullInvariance

/-!
# B3.4 — SST-Preserving Orthogonal SVD Souping & Exact Bi-Orthogonal Rank-`r` Erasure Cliff vs Shared-Subspace `V7.5-Soup` Exactness

Formalizes the geometry of multi-adapter souping under `THM-B3` double-sided SST nulling:

1. **SST Invariance of Linear Soups, Column-Row Projections & Truncated SVDs (`B3_4a_*`):**
   - Double-sided SST nulling `U_kᵀ ΔW = 0 ∧ ΔW V_k = 0` is closed under arbitrary linear soups
     `α₁ ΔW₁ + α₂ ΔW₂` and finite linear combinations `∑ α_i ΔW_i`.
   - Every column-row factor projection `T = (ΔW C_L) M (C_R ΔW)` of an SST-nulled matrix preserves
     exact SST nulling.
   - For ANY compact SVD `ΔW = U_svd diag(σ) V_svdᵀ` (`σ_i ≠ 0`) of an SST-nulled matrix `ΔW`,
     the singular vectors themselves satisfy `U_kᵀ U_svd = 0` and `V_svdᵀ V_k = 0`, so EVERY
     singular-value truncation `T_S = U_svd diag(1_S · σ) V_svdᵀ` (including top-`r` truncated SVD
     of any linear soup `α₁ ΔW₁ + α₂ ΔW₂`) satisfies `U_kᵀ T_S = 0 ∧ T_S V_k = 0` identically!
2. **Exact Bi-Orthogonal Rank-1 Eckart–Young Erasure Cliff (`B3_4b_BiOrthogonalRank1ErasureCliff`):**
   For `ΔW₁ = σ₁ u₁ v₁ᵀ`, `ΔW₂ = σ₂ u₂ v₂ᵀ` with `u₁ ⊥ u₂`, `v₁ ⊥ v₂`, `0 < σ₂ < σ₁`:
   - Exact `90°` Frobenius orthogonality `⟨ΔW₁, ΔW₂⟩_F = 0`;
   - Exact Eckart–Young lower bound `‖(ΔW₁ + ΔW₂) - a bᵀ‖_F² ≥ σ₂²` for ALL `a, b`;
   - Exact uniqueness & 100% erasure: equality holds iff `a bᵀ = ΔW₁`, hence EVERY best rank-1
     approximation retains `0` component along `u₂ v₂ᵀ` (`⟨M, ΔW₂⟩_F = 0`)!
3. **Exact General Bi-Orthogonal Rank-`r` Erasure Cliff (`B3_4c_BiOrthogonalRankRErasureCliff`):**
   For `ΔW₁ = U₁ diag(σ₁) V₁ᵀ`, `ΔW₂ = U₂ diag(σ₂) V₂ᵀ` (`U₁ ⊥ U₂`, `V₁ ⊥ V₂`, `0 < σ₂ j < σ₁ i`):
   - Exact `90°` orthogonality `⟨ΔW₁, ΔW₂⟩_F = 0`;
   - For EVERY rank-`r` matrix `M = A * Bᵀ`, `‖(ΔW₁ + ΔW₂) - M‖_F² ≥ ∑ σ₂ⱼ²`, with equality
     IFF `M = ΔW₁` — proving 100% erasure (`⟨M, ΔW₂⟩_F = 0`, `M V₂ = 0`) below the cliff
     `max_j σ₂ j < min_i σ₁ i`!
4. **Shared-Right-Subspace `V7.5-Soup` Exactness (`B3_4d_*`):**
   Both for rank-1 (`ΔW₁ = b₁ aᵀ`, `ΔW₂ = b₂ aᵀ`, `b₁ ⊥ b₂`) and general rank-`r`
   (`ΔW₁ = B₁ A`, `ΔW₂ = B₂ A`, `B₁ᵀ B₂ = 0`):
   - Exact `90°` Frobenius orthogonality `⟨ΔW₁, ΔW₂⟩_F = 0`;
   - Exact rank-1 / rank-`r` preservation (`ΔW₁ + ΔW₂ = (B₁ + B₂) A`) with `0` truncation error
     for ALL scales `σ₁, σ₂ > 0`, 100% retention of BOTH updates, and exact SST nulling!
-/

open scoped Matrix BigOperators

namespace Wave5THMB3

/-! ## Part (a): SST Invariance of Linear Soups, Column-Row Projections & Truncated SVDs -/

/-- **Theorem B3.4a (Linear-Soup SST Invariance):**
If `ΔW₁, ΔW₂` satisfy exact double-sided SST nulling (`U_kᵀ ΔW_i = 0 ∧ ΔW_i V_k = 0`), then
ANY linear combination `α₁ • ΔW₁ + α₂ • ΔW₂` satisfies exact double-sided SST nulling. -/
theorem B3_4a_LinearSoupSSTInvariance {m n k l : ℕ}
    (Uk : Matrix (Fin m) (Fin k) ℝ) (Vk : Matrix (Fin n) (Fin l) ℝ)
    {ΔW₁ ΔW₂ : Matrix (Fin m) (Fin n) ℝ}
    (h₁ : IsSSTNulled Uk Vk ΔW₁) (h₂ : IsSSTNulled Uk Vk ΔW₂)
    (α₁ α₂ : ℝ) :
    IsSSTNulled Uk Vk (α₁ • ΔW₁ + α₂ • ΔW₂) := by
  constructor
  · rw [Matrix.mul_add, Matrix.mul_smul, Matrix.mul_smul, h₁.1, h₂.1, smul_zero, smul_zero, add_zero]
  · rw [Matrix.add_mul, Matrix.smul_mul, Matrix.smul_mul, h₁.2, h₂.2, smul_zero, smul_zero, add_zero]

/-- Finite-soup generalization: ANY finite linear combination `∑ i, α i • ΔW i` of SST-nulled
adapters preserves exact double-sided SST nulling. -/
theorem B3_4a_FiniteSoupSSTInvariance {m n k l N : ℕ}
    (Uk : Matrix (Fin m) (Fin k) ℝ) (Vk : Matrix (Fin n) (Fin l) ℝ)
    (α : Fin N → ℝ) (ΔW : Fin N → Matrix (Fin m) (Fin n) ℝ)
    (h : ∀ i : Fin N, IsSSTNulled Uk Vk (ΔW i)) :
    IsSSTNulled Uk Vk (∑ i : Fin N, α i • ΔW i) := by
  constructor
  · rw [Matrix.mul_sum]
    refine Finset.sum_eq_zero fun i _ => ?_
    rw [Matrix.mul_smul, (h i).1, smul_zero]
  · rw [Matrix.sum_mul]
    refine Finset.sum_eq_zero fun i _ => ?_
    rw [Matrix.smul_mul, (h i).2, smul_zero]

/-- **Theorem B3.4a' (Column-Row Subspace Projection SST Invariance):**
Any matrix `T = A * B` whose columns lie in `col(ΔW)` (`A = ΔW * C_L`) and whose rows lie in
`row(ΔW)` (`B = C_R * ΔW`) inherits exact double-sided SST nulling from `ΔW`. -/
theorem B3_4a_ColRowProjectionSSTInvariance {m n k l r : ℕ}
    (Uk : Matrix (Fin m) (Fin k) ℝ) (Vk : Matrix (Fin n) (Fin l) ℝ)
    {ΔW : Matrix (Fin m) (Fin n) ℝ} (hΔW : IsSSTNulled Uk Vk ΔW)
    (C_L : Matrix (Fin n) (Fin r) ℝ) (M : Matrix (Fin r) (Fin r) ℝ)
    (C_R : Matrix (Fin r) (Fin m) ℝ) :
    IsSSTNulled Uk Vk ((ΔW * C_L) * M * (C_R * ΔW)) := by
  constructor
  · calc
      Ukᵀ * ((ΔW * C_L) * M * (C_R * ΔW))
          = (Ukᵀ * ΔW) * (C_L * M * (C_R * ΔW)) := by simp [Matrix.mul_assoc]
      _ = 0 := by rw [hΔW.1, Matrix.zero_mul]
  · calc
      ((ΔW * C_L) * M * (C_R * ΔW)) * Vk
          = ((ΔW * C_L) * M * C_R) * (ΔW * Vk) := by simp [Matrix.mul_assoc]
      _ = 0 := by rw [hΔW.2, Matrix.mul_zero]

/-- **Theorem B3.4a'' (Exact Truncated-SVD SST Invariance):**
If `ΔW` is SST-nulled (`U_kᵀ ΔW = 0 ∧ ΔW V_k = 0`) and has a compact SVD
`ΔW = U_svd * diagonal σ * V_svdᵀ` (`U_svdᵀ U_svd = 1`, `V_svdᵀ V_svd = 1`, `∀ i, σ i ≠ 0`), then:
1. Every left/right singular vector is strictly orthogonal to `U_k` / `V_k`:
   `U_kᵀ * U_svd = 0 ∧ V_svdᵀ * V_k = 0`;
2. For EVERY singular-value subset `S : Finset (Fin s)` (in particular top-`r` truncation),
   the truncated SVD `T_S = U_svd * diagonal (fun i => if i ∈ S then σ i else 0) * V_svdᵀ`
   satisfies EXACT `IsSSTNulled U_k V_k T_S`! -/
theorem B3_4a_TruncatedSVDSSTInvariance {m n k l s : ℕ}
    (Uk : Matrix (Fin m) (Fin k) ℝ) (Vk : Matrix (Fin n) (Fin l) ℝ)
    {ΔW : Matrix (Fin m) (Fin n) ℝ} (hΔW : IsSSTNulled Uk Vk ΔW)
    (U_svd : Matrix (Fin m) (Fin s) ℝ) (V_svd : Matrix (Fin n) (Fin s) ℝ)
    (σ : Fin s → ℝ)
    (hU : U_svdᵀ * U_svd = 1) (hV : V_svdᵀ * V_svd = 1)
    (hσ : ∀ i : Fin s, σ i ≠ 0)
    (hSVD : ΔW = U_svd * Matrix.diagonal σ * V_svdᵀ) :
    Ukᵀ * U_svd = 0 ∧
    V_svdᵀ * Vk = 0 ∧
    ∀ S : Finset (Fin s),
      let σ_S : Fin s → ℝ := fun i => if i ∈ S then σ i else 0
      IsSSTNulled Uk Vk (U_svd * Matrix.diagonal σ_S * V_svdᵀ) := by
  have hInv : Matrix.diagonal σ * Matrix.diagonal (fun i => (σ i)⁻¹) = 1 := by
    rw [Matrix.diagonal_mul_diagonal]
    ext i j
    simp only [Matrix.diagonal_apply, Matrix.one_apply]
    by_cases hij : i = j
    · subst hij; simp [mul_inv_cancel₀ (hσ i)]
    · simp [hij]
  have hInvL : Matrix.diagonal (fun i => (σ i)⁻¹) * Matrix.diagonal σ = 1 := by
    rw [Matrix.diagonal_mul_diagonal]
    ext i j
    simp only [Matrix.diagonal_apply, Matrix.one_apply]
    by_cases hij : i = j
    · subst hij; simp [inv_mul_cancel₀ (hσ i)]
    · simp [hij]
  have hUkU : Ukᵀ * U_svd = 0 := by
    have h1 : Ukᵀ * U_svd * Matrix.diagonal σ = 0 := by
      calc
        Ukᵀ * U_svd * Matrix.diagonal σ
            = Ukᵀ * U_svd * Matrix.diagonal σ * (1 : Matrix (Fin s) (Fin s) ℝ) := by simp
        _ = Ukᵀ * U_svd * Matrix.diagonal σ * (V_svdᵀ * V_svd) := by rw [hV]
        _ = (Ukᵀ * (U_svd * Matrix.diagonal σ * V_svdᵀ)) * V_svd := by simp [Matrix.mul_assoc]
        _ = (Ukᵀ * ΔW) * V_svd := by rw [← hSVD]
        _ = 0 := by rw [hΔW.1, Matrix.zero_mul]
    calc
      Ukᵀ * U_svd = (Ukᵀ * U_svd) * (1 : Matrix (Fin s) (Fin s) ℝ) := by simp
      _ = (Ukᵀ * U_svd) * (Matrix.diagonal σ * Matrix.diagonal (fun i => (σ i)⁻¹)) := by rw [hInv]
      _ = (Ukᵀ * U_svd * Matrix.diagonal σ) * Matrix.diagonal (fun i => (σ i)⁻¹) := by
            simp [Matrix.mul_assoc]
      _ = 0 := by rw [h1, Matrix.zero_mul]
  have hVVk : V_svdᵀ * Vk = 0 := by
    have h1 : Matrix.diagonal σ * (V_svdᵀ * Vk) = 0 := by
      calc
        Matrix.diagonal σ * (V_svdᵀ * Vk)
            = (1 : Matrix (Fin s) (Fin s) ℝ) * Matrix.diagonal σ * (V_svdᵀ * Vk) := by simp
        _ = (U_svdᵀ * U_svd) * Matrix.diagonal σ * (V_svdᵀ * Vk) := by rw [hU]
        _ = U_svdᵀ * ((U_svd * Matrix.diagonal σ * V_svdᵀ) * Vk) := by simp [Matrix.mul_assoc]
        _ = U_svdᵀ * (ΔW * Vk) := by rw [← hSVD]
        _ = 0 := by rw [hΔW.2, Matrix.mul_zero]
    calc
      V_svdᵀ * Vk = (1 : Matrix (Fin s) (Fin s) ℝ) * (V_svdᵀ * Vk) := by simp
      _ = (Matrix.diagonal (fun i => (σ i)⁻¹) * Matrix.diagonal σ) * (V_svdᵀ * Vk) := by rw [hInvL]
      _ = Matrix.diagonal (fun i => (σ i)⁻¹) * (Matrix.diagonal σ * (V_svdᵀ * Vk)) :=
            Matrix.mul_assoc _ _ _
      _ = 0 := by rw [h1, Matrix.mul_zero]
  refine ⟨hUkU, hVVk, ?_⟩
  intro S σ_S
  constructor
  · calc
      Ukᵀ * (U_svd * Matrix.diagonal σ_S * V_svdᵀ)
          = (Ukᵀ * U_svd) * Matrix.diagonal σ_S * V_svdᵀ := by simp [Matrix.mul_assoc]
      _ = 0 := by rw [hUkU, Matrix.zero_mul, Matrix.zero_mul]
  · calc
      (U_svd * Matrix.diagonal σ_S * V_svdᵀ) * Vk
          = U_svd * Matrix.diagonal σ_S * (V_svdᵀ * Vk) := by simp [Matrix.mul_assoc]
      _ = 0 := by rw [hVVk, Matrix.mul_zero]

/-- Combined linear-soup + truncated-SVD SST invariance theorem (`Test 4C.1`):
ANY truncated SVD of ANY linear combination `α₁ ΔW₁ + α₂ ΔW₂` of SST-nulled updates preserves
exact double-sided SST nulling `U_kᵀ ΔW_soup = 0 ∧ ΔW_soup V_k = 0`. -/
theorem B3_4a_SoupTruncatedSVDSSTInvariance {m n k l s : ℕ}
    (Uk : Matrix (Fin m) (Fin k) ℝ) (Vk : Matrix (Fin n) (Fin l) ℝ)
    {ΔW₁ ΔW₂ : Matrix (Fin m) (Fin n) ℝ}
    (h₁ : IsSSTNulled Uk Vk ΔW₁) (h₂ : IsSSTNulled Uk Vk ΔW₂)
    (α₁ α₂ : ℝ)
    (U_svd : Matrix (Fin m) (Fin s) ℝ) (V_svd : Matrix (Fin n) (Fin s) ℝ)
    (σ : Fin s → ℝ)
    (hU : U_svdᵀ * U_svd = 1) (hV : V_svdᵀ * V_svd = 1)
    (hσ : ∀ i : Fin s, σ i ≠ 0)
    (hSVD : α₁ • ΔW₁ + α₂ • ΔW₂ = U_svd * Matrix.diagonal σ * V_svdᵀ)
    (S : Finset (Fin s)) :
    IsSSTNulled Uk Vk
      (U_svd * Matrix.diagonal (fun i => if i ∈ S then σ i else 0) * V_svdᵀ) :=
  (B3_4a_TruncatedSVDSSTInvariance Uk Vk (B3_4a_LinearSoupSSTInvariance Uk Vk h₁ h₂ α₁ α₂)
    U_svd V_svd σ hU hV hσ hSVD).2.2 S

/-! ## Part (b): Exact Bi-Orthogonal Rank-1 Eckart–Young Erasure Cliff -/

/-- Exact Bessel inequality and equality characterization for an orthonormal pair `(e₁, e₂)`. -/
lemma bessel_orthonormal_pair {n : ℕ} {e₁ e₂ : Fin n → ℝ}
    (h₁ : dotProduct e₁ e₁ = 1) (h₂ : dotProduct e₂ e₂ = 1) (h₁₂ : dotProduct e₁ e₂ = 0)
    (x : Fin n → ℝ) :
    (dotProduct e₁ x) ^ 2 + (dotProduct e₂ x) ^ 2 ≤ dotProduct x x ∧
    ((dotProduct e₁ x) ^ 2 + (dotProduct e₂ x) ^ 2 = dotProduct x x ↔
      x = (dotProduct e₁ x) • e₁ + (dotProduct e₂ x) • e₂) := by
  set c₁ := dotProduct e₁ x
  set c₂ := dotProduct e₂ x
  set r : Fin n → ℝ := x - (c₁ • e₁ + c₂ • e₂)
  have h₂₁ : dotProduct e₂ e₁ = 0 := by rw [dotProduct_comm, h₁₂]
  have hr_norm : dotProduct r r = dotProduct x x - (c₁ ^ 2 + c₂ ^ 2) := by
    have hxe₁ : dotProduct x e₁ = c₁ := dotProduct_comm x e₁
    have hxe₂ : dotProduct x e₂ = c₂ := dotProduct_comm x e₂
    have h1 : dotProduct (c₁ • e₁ + c₂ • e₂) (c₁ • e₁ + c₂ • e₂) = c₁ ^ 2 + c₂ ^ 2 := by
      simp only [add_dotProduct, dotProduct_add, smul_dotProduct, dotProduct_smul, smul_eq_mul,
        h₁, h₂, h₁₂, h₂₁]
      ring
    have h2 : dotProduct x (c₁ • e₁ + c₂ • e₂) = c₁ ^ 2 + c₂ ^ 2 := by
      simp only [dotProduct_add, dotProduct_smul, smul_eq_mul, hxe₁, hxe₂]
      ring
    have h3 : dotProduct (c₁ • e₁ + c₂ • e₂) x = c₁ ^ 2 + c₂ ^ 2 := by
      rw [dotProduct_comm, h2]
    dsimp only [r]
    simp only [sub_dotProduct, dotProduct_sub, h1, h2, h3]
    ring
  have hr_nonneg : 0 ≤ dotProduct r r := by
    simpa [dotProduct, sq] using Finset.sum_nonneg fun i (_ : i ∈ Finset.univ) => sq_nonneg (r i)
  constructor
  · linarith
  · constructor
    · intro heq
      have hr0 : dotProduct r r = 0 := by linarith
      have hr_zero : r = 0 := (dotProduct_self_eq_zero_iff r).mp hr0
      exact sub_eq_zero.mp hr_zero
    · intro hxeq
      have hr_zero : r = 0 := sub_eq_zero.mpr hxeq
      have hr0 : dotProduct r r = 0 := by rw [hr_zero, dotProduct_zero]
      linarith

set_option maxHeartbeats 800000 in
/-- **Theorem B3.4b (Exact Bi-Orthogonal Rank-1 Eckart–Young Erasure Cliff):**
Let `ΔW₁ = σ₁ • outer u₁ v₁` and `ΔW₂ = σ₂ • outer u₂ v₂` with orthonormal `u₁ ⊥ u₂`, `v₁ ⊥ v₂`
and `0 < σ₂ < σ₁`. Then:
1. Exact `90°` Frobenius orthogonality: `frobInner ΔW₁ ΔW₂ = 0` and
   `frobNormSq (ΔW₁ + ΔW₂) = σ₁² + σ₂²`;
2. Exact Eckart–Young lower bound for ALL rank-1 matrices `outer a b`:
   `σ₂² ≤ frobNormSq ((ΔW₁ + ΔW₂) - outer a b)`;
3. Exact attainment at `ΔW₁`: `frobNormSq ((ΔW₁ + ΔW₂) - ΔW₁) = σ₂²`;
4. **Exact Uniqueness & 100% Erasure Cliff:**
   `frobNormSq ((ΔW₁ + ΔW₂) - outer a b) = σ₂² ↔ outer a b = ΔW₁`,
   and EVERY best rank-1 approximation `M = outer a b` retains `0` along `u₂ v₂ᵀ`
   (`frobInner M ΔW₂ = 0 ∧ frobInner M (outer u₂ v₂) = 0`) while retaining 100% of `ΔW₁`! -/
theorem B3_4b_BiOrthogonalRank1ErasureCliff {m n : ℕ}
    (u₁ u₂ : Fin m → ℝ) (v₁ v₂ : Fin n → ℝ)
    (hu₁ : dotProduct u₁ u₁ = 1) (hu₂ : dotProduct u₂ u₂ = 1) (hu₁₂ : dotProduct u₁ u₂ = 0)
    (hv₁ : dotProduct v₁ v₁ = 1) (hv₂ : dotProduct v₂ v₂ = 1) (hv₁₂ : dotProduct v₁ v₂ = 0)
    (σ₁ σ₂ : ℝ) (hσ₂_pos : 0 < σ₂) (hσ_lt : σ₂ < σ₁) :
    let ΔW₁ := σ₁ • outer u₁ v₁
    let ΔW₂ := σ₂ • outer u₂ v₂
    let W := ΔW₁ + ΔW₂
    frobInner ΔW₁ ΔW₂ = 0 ∧
    frobNormSq W = σ₁ ^ 2 + σ₂ ^ 2 ∧
    frobNormSq (W - ΔW₁) = σ₂ ^ 2 ∧
    (∀ (a : Fin m → ℝ) (b : Fin n → ℝ), σ₂ ^ 2 ≤ frobNormSq (W - outer a b)) ∧
    (∀ (a : Fin m → ℝ) (b : Fin n → ℝ),
      frobNormSq (W - outer a b) = σ₂ ^ 2 ↔ outer a b = ΔW₁) ∧
    (∀ (a : Fin m → ℝ) (b : Fin n → ℝ),
      frobNormSq (W - outer a b) = σ₂ ^ 2 →
      frobInner (outer a b) ΔW₂ = 0 ∧
      frobInner (outer a b) (outer u₂ v₂) = 0 ∧
      frobInner (outer a b) ΔW₁ = frobNormSq ΔW₁) := by
  intro ΔW₁ ΔW₂ W
  have hσ₁_pos : 0 < σ₁ := lt_trans hσ₂_pos hσ_lt
  have hOrth : frobInner ΔW₁ ΔW₂ = 0 := by
    simp [ΔW₁, ΔW₂, frobInner_smul_left, frobInner_smul_right, frobInner_outer_outer, hu₁₂, hv₁₂]
  have hN1 : frobNormSq ΔW₁ = σ₁ ^ 2 := by
    simp [ΔW₁, frobNormSq_smul, frobNormSq_outer, hu₁, hv₁]
  have hN2 : frobNormSq ΔW₂ = σ₂ ^ 2 := by
    simp [ΔW₂, frobNormSq_smul, frobNormSq_outer, hu₂, hv₂]
  have hNW : frobNormSq W = σ₁ ^ 2 + σ₂ ^ 2 := by
    dsimp only [W]
    rw [frobNormSq_add, hOrth, hN1, hN2]; ring
  have hAtt : frobNormSq (W - ΔW₁) = σ₂ ^ 2 := by
    have hsub : W - ΔW₁ = ΔW₂ := by dsimp only [W]; abel
    rw [hsub, hN2]
  -- Exact non-negative sum-of-squares decomposition for arbitrary `outer a b`
  have hCore : ∀ (a : Fin m → ℝ) (b : Fin n → ℝ),
      let x₁ := dotProduct u₁ a
      let x₂ := dotProduct u₂ a
      let y₁ := dotProduct v₁ b
      let y₂ := dotProduct v₂ b
      frobNormSq (W - outer a b) - σ₂ ^ 2 =
        (dotProduct a a * dotProduct b b - (x₁ ^ 2 + x₂ ^ 2) * (y₁ ^ 2 + y₂ ^ 2)) +
        (σ₁ - (|x₁| * |y₁| + |x₂| * |y₂|)) ^ 2 +
        (|x₁| * |y₂| - |x₂| * |y₁|) ^ 2 +
        2 * σ₁ * (|x₁| * |y₁| - x₁ * y₁) +
        2 * (σ₁ - σ₂) * (|x₂| * |y₂|) +
        2 * σ₂ * (|x₂| * |y₂| - x₂ * y₂) := by
    intro a b x₁ x₂ y₁ y₂
    rw [frobNormSq_sub, hNW, frobNormSq_outer]
    have hIn : frobInner W (outer a b) = σ₁ * (x₁ * y₁) + σ₂ * (x₂ * y₂) := by
      dsimp only [W, ΔW₁, ΔW₂]
      rw [frobInner_add_left, frobInner_smul_left, frobInner_smul_left,
        frobInner_outer_outer, frobInner_outer_outer]
    rw [hIn]
    have hsq1 : |x₁| ^ 2 = x₁ ^ 2 := sq_abs x₁
    have hsq2 : |x₂| ^ 2 = x₂ ^ 2 := sq_abs x₂
    have hsq3 : |y₁| ^ 2 = y₁ ^ 2 := sq_abs y₁
    have hsq4 : |y₂| ^ 2 = y₂ ^ 2 := sq_abs y₂
    nlinarith [hsq1, hsq2, hsq3, hsq4]
  have hLB : ∀ (a : Fin m → ℝ) (b : Fin n → ℝ), σ₂ ^ 2 ≤ frobNormSq (W - outer a b) := by
    intro a b
    have hba := (bessel_orthonormal_pair hu₁ hu₂ hu₁₂ a).1
    have hbb := (bessel_orthonormal_pair hv₁ hv₂ hv₁₂ b).1
    set x₁ := dotProduct u₁ a
    set x₂ := dotProduct u₂ a
    set y₁ := dotProduct v₁ b
    set y₂ := dotProduct v₂ b
    have hterm1 : 0 ≤ dotProduct a a * dotProduct b b - (x₁ ^ 2 + x₂ ^ 2) * (y₁ ^ 2 + y₂ ^ 2) := by
      have h1 : 0 ≤ x₁ ^ 2 + x₂ ^ 2 := by positivity
      have h2 : 0 ≤ y₁ ^ 2 + y₂ ^ 2 := by positivity
      have hmul : (x₁ ^ 2 + x₂ ^ 2) * (y₁ ^ 2 + y₂ ^ 2) ≤ dotProduct a a * dotProduct b b :=
        mul_le_mul hba hbb h2 (le_trans h1 hba)
      linarith
    have hterm2 : 0 ≤ (σ₁ - (|x₁| * |y₁| + |x₂| * |y₂|)) ^ 2 := sq_nonneg _
    have hterm3 : 0 ≤ (|x₁| * |y₂| - |x₂| * |y₁|) ^ 2 := sq_nonneg _
    have hterm4 : 0 ≤ 2 * σ₁ * (|x₁| * |y₁| - x₁ * y₁) := by
      have hle : x₁ * y₁ ≤ |x₁| * |y₁| := by rw [← abs_mul]; exact le_abs_self _
      nlinarith
    have hterm5 : 0 ≤ 2 * (σ₁ - σ₂) * (|x₂| * |y₂|) := by
      have hnn : 0 ≤ |x₂| * |y₂| := mul_nonneg (abs_nonneg _) (abs_nonneg _)
      nlinarith
    have hterm6 : 0 ≤ 2 * σ₂ * (|x₂| * |y₂| - x₂ * y₂) := by
      have hle : x₂ * y₂ ≤ |x₂| * |y₂| := by rw [← abs_mul]; exact le_abs_self _
      nlinarith
    have hEq := hCore a b
    dsimp only at hEq
    linarith
  have hUniq : ∀ (a : Fin m → ℝ) (b : Fin n → ℝ),
      frobNormSq (W - outer a b) = σ₂ ^ 2 ↔ outer a b = ΔW₁ := by
    intro a b
    constructor
    · intro hEq
      have hba := bessel_orthonormal_pair hu₁ hu₂ hu₁₂ a
      have hbb := bessel_orthonormal_pair hv₁ hv₂ hv₁₂ b
      set x₁ := dotProduct u₁ a
      set x₂ := dotProduct u₂ a
      set y₁ := dotProduct v₁ b
      set y₂ := dotProduct v₂ b
      have hterm1 : 0 ≤ dotProduct a a * dotProduct b b - (x₁ ^ 2 + x₂ ^ 2) * (y₁ ^ 2 + y₂ ^ 2) := by
        have h1 : 0 ≤ x₁ ^ 2 + x₂ ^ 2 := add_nonneg (sq_nonneg _) (sq_nonneg _)
        have h2 : 0 ≤ y₁ ^ 2 + y₂ ^ 2 := add_nonneg (sq_nonneg _) (sq_nonneg _)
        linarith [mul_le_mul hba.1 hbb.1 h2 (le_trans h1 hba.1)]
      have hterm2 : 0 ≤ (σ₁ - (|x₁| * |y₁| + |x₂| * |y₂|)) ^ 2 := sq_nonneg _
      have hterm3 : 0 ≤ (|x₁| * |y₂| - |x₂| * |y₁|) ^ 2 := sq_nonneg _
      have hterm4 : 0 ≤ 2 * σ₁ * (|x₁| * |y₁| - x₁ * y₁) := by
        have hle : x₁ * y₁ ≤ |x₁| * |y₁| := by rw [← abs_mul]; exact le_abs_self _
        nlinarith
      have hterm5 : 0 ≤ 2 * (σ₁ - σ₂) * (|x₂| * |y₂|) := by
        have hnn : 0 ≤ |x₂| * |y₂| := mul_nonneg (abs_nonneg _) (abs_nonneg _)
        nlinarith
      have hterm6 : 0 ≤ 2 * σ₂ * (|x₂| * |y₂| - x₂ * y₂) := by
        have hle : x₂ * y₂ ≤ |x₂| * |y₂| := by rw [← abs_mul]; exact le_abs_self _
        nlinarith
      have hDecomp := hCore a b
      dsimp only at hDecomp
      have hZero :
          (dotProduct a a * dotProduct b b - (x₁ ^ 2 + x₂ ^ 2) * (y₁ ^ 2 + y₂ ^ 2)) +
          (σ₁ - (|x₁| * |y₁| + |x₂| * |y₂|)) ^ 2 +
          (|x₁| * |y₂| - |x₂| * |y₁|) ^ 2 +
          2 * σ₁ * (|x₁| * |y₁| - x₁ * y₁) +
          2 * (σ₁ - σ₂) * (|x₂| * |y₂|) +
          2 * σ₂ * (|x₂| * |y₂| - x₂ * y₂) = 0 := by linarith
      have ht1 : dotProduct a a * dotProduct b b = (x₁ ^ 2 + x₂ ^ 2) * (y₁ ^ 2 + y₂ ^ 2) := by linarith
      have ht2 : σ₁ = |x₁| * |y₁| + |x₂| * |y₂| := by
        have hsq0 : (σ₁ - (|x₁| * |y₁| + |x₂| * |y₂|)) ^ 2 = 0 := by linarith
        linarith [sq_eq_zero_iff.mp hsq0]
      have ht3 : |x₁| * |y₂| = |x₂| * |y₁| := by
        have hsq0 : (|x₁| * |y₂| - |x₂| * |y₁|) ^ 2 = 0 := by linarith
        linarith [sq_eq_zero_iff.mp hsq0]
      have ht4 : |x₁| * |y₁| = x₁ * y₁ := by
        have h0 : 2 * σ₁ * (|x₁| * |y₁| - x₁ * y₁) = 0 := by linarith
        have : |x₁| * |y₁| - x₁ * y₁ = 0 := (mul_eq_zero.mp h0).resolve_left (by linarith)
        linarith
      have ht5 : |x₂| * |y₂| = 0 := by
        have h0 : 2 * (σ₁ - σ₂) * (|x₂| * |y₂|) = 0 := by linarith
        exact (mul_eq_zero.mp h0).resolve_left (by linarith)
      have hxy1 : |x₁| * |y₁| = σ₁ := by linarith
      have hx1_ne : |x₁| ≠ 0 := fun h => by rw [h, zero_mul] at hxy1; linarith
      have hy1_ne : |y₁| ≠ 0 := fun h => by rw [h, mul_zero] at hxy1; linarith
      have hx2 : x₂ = 0 := by
        rcases mul_eq_zero.mp ht5 with hx2' | hy2'
        · exact abs_eq_zero.mp hx2'
        · rw [hy2', mul_zero] at ht3
          exact abs_eq_zero.mp ((mul_eq_zero.mp ht3.symm).resolve_right hy1_ne)
      have hy2 : y₂ = 0 := by
        rcases mul_eq_zero.mp ht5 with hx2' | hy2'
        · rw [hx2', zero_mul] at ht3
          exact abs_eq_zero.mp ((mul_eq_zero.mp ht3).resolve_left hx1_ne)
        · exact abs_eq_zero.mp hy2'
      have hx1_pos : 0 < x₁ ^ 2 + x₂ ^ 2 := by
        have : 0 < |x₁| ^ 2 := sq_pos_of_ne_zero hx1_ne
        rw [sq_abs] at this; linarith [sq_nonneg x₂]
      have hy1_pos : 0 < y₁ ^ 2 + y₂ ^ 2 := by
        have : 0 < |y₁| ^ 2 := sq_pos_of_ne_zero hy1_ne
        rw [sq_abs] at this; linarith [sq_nonneg y₂]
      have hba_eq : x₁ ^ 2 + x₂ ^ 2 = dotProduct a a := by
        by_contra hne
        have hlt : x₁ ^ 2 + x₂ ^ 2 < dotProduct a a := lt_of_le_of_ne hba.1 hne
        nlinarith [hlt, hbb.1, hy1_pos]
      have hbb_eq : y₁ ^ 2 + y₂ ^ 2 = dotProduct b b := by
        by_contra hne
        have hlt : y₁ ^ 2 + y₂ ^ 2 < dotProduct b b := lt_of_le_of_ne hbb.1 hne
        nlinarith [hlt, hba.1, hx1_pos]
      have ha_eq : a = x₁ • u₁ := by
        have h := hba.2.mp hba_eq
        simpa [hx2] using h
      have hb_eq : b = y₁ • v₁ := by
        have h := hbb.2.mp hbb_eq
        simpa [hy2] using h
      rw [ha_eq, hb_eq, outer_smul_left, outer_smul_right, smul_smul]
      have hprod : x₁ * y₁ = σ₁ := by linarith
      rw [hprod]
    · intro hEq
      rw [hEq, hAtt]
  refine ⟨hOrth, hNW, hAtt, hLB, hUniq, ?_⟩
  intro a b hEq
  have hM : outer a b = ΔW₁ := (hUniq a b).mp hEq
  rw [hM]
  refine ⟨hOrth, ?_, rfl⟩
  simp [ΔW₁, frobInner_smul_left, frobInner_outer_outer, hu₁₂, hv₁₂]

/-! ## Part (c): General Bi-Orthogonal Rank-`r` Eckart–Young Erasure Cliff -/

/-- Matrix Frobenius Pythagorean identity for ANY column-orthonormal `Q` (`Qᵀ * Q = 1`):
`‖D‖_F² = ‖D * Q‖_F² + ‖D * (I - Q Qᵀ)‖_F²`. -/
lemma frobNormSq_pythagorean_right {m n r : ℕ}
    (D : Matrix (Fin m) (Fin n) ℝ) (Q : Matrix (Fin n) (Fin r) ℝ) (hQ : Qᵀ * Q = 1) :
    frobNormSq D = frobNormSq (D * Q) + frobNormSq (D * (1 - Q * Qᵀ)) := by
  set P : Matrix (Fin n) (Fin n) ℝ := Q * Qᵀ
  have hPT : Pᵀ = P := by simp [P, Matrix.transpose_mul]
  have hPP : P * P = P := by
    calc
      P * P = Q * (Qᵀ * Q) * Qᵀ := by simp [P, Matrix.mul_assoc]
      _ = Q * (1 : Matrix (Fin r) (Fin r) ℝ) * Qᵀ := by rw [hQ]
      _ = P := by simp [P]
  have hSplit : D = D * P + D * (1 - P) := by
    rw [Matrix.mul_sub, Matrix.mul_one, add_sub_cancel]
  have hCross : frobInner (D * P) (D * (1 - P)) = 0 := by
    unfold frobInner
    have hmul : (D * P)ᵀ * (D * (1 - P)) = P * ((Dᵀ * D) * (1 - P)) := by
      rw [Matrix.transpose_mul, hPT, Matrix.mul_assoc, ← Matrix.mul_assoc Dᵀ D]
    have hmul2 : ((Dᵀ * D) * (1 - P)) * P = (Dᵀ * D) * ((1 - P) * P) := Matrix.mul_assoc _ _ _
    have h0 : (1 - P) * P = 0 := by rw [Matrix.sub_mul, Matrix.one_mul, hPP, sub_self]
    rw [hmul, Matrix.trace_mul_comm, hmul2, h0, Matrix.mul_zero, Matrix.trace_zero]
  have hProjNorm : frobNormSq (D * P) = frobNormSq (D * Q) := by
    unfold frobNormSq frobInner
    calc
      ((D * P)ᵀ * (D * P)).trace
          = ((Q * Qᵀ) * (Dᵀ * D) * (Q * Qᵀ)).trace := by
            simp [P, Matrix.transpose_mul, hPT, Matrix.mul_assoc]
      _ = (Q * (Qᵀ * (Dᵀ * D) * Q) * Qᵀ).trace := by simp [Matrix.mul_assoc]
      _ = (Qᵀ * (Q * (Qᵀ * (Dᵀ * D) * Q))).trace := Matrix.trace_mul_comm _ _
      _ = ((Qᵀ * Q) * (Qᵀ * Dᵀ * D * Q)).trace := by simp [Matrix.mul_assoc]
      _ = ((D * Q)ᵀ * (D * Q)).trace := by
            rw [hQ, Matrix.one_mul, Matrix.transpose_mul, Matrix.mul_assoc]
  conv_lhs => rw [hSplit]
  rw [frobNormSq_add, hCross, hProjNorm]
  ring

/-- For any tall column-orthonormal matrix `C` (`Cᵀ * C = 1`), every row squared norm is `≤ 1`. -/
lemma row_sq_sum_le_one_of_col_orth {d r : ℕ}
    (C : Matrix (Fin d) (Fin r) ℝ) (hC : Cᵀ * C = 1) (k : Fin d) :
    ∑ l : Fin r, (C k l) ^ 2 ≤ 1 := by
  set M : Matrix (Fin d) (Fin d) ℝ := 1 - C * Cᵀ
  have hMT : Mᵀ = M := by
    simp [M, Matrix.transpose_sub, Matrix.transpose_mul, Matrix.transpose_one]
  have hMM : M * M = M := by
    have hsqP : (C * Cᵀ) * (C * Cᵀ) = C * Cᵀ := by
      rw [Matrix.mul_assoc C Cᵀ (C * Cᵀ), ← Matrix.mul_assoc Cᵀ C Cᵀ, hC, Matrix.one_mul]
    show (1 - C * Cᵀ) * (1 - C * Cᵀ) = 1 - C * Cᵀ
    rw [Matrix.sub_mul, Matrix.mul_sub, Matrix.mul_sub, Matrix.one_mul, Matrix.mul_one,
      Matrix.one_mul, hsqP]
    abel
  have hDiag_nonneg : 0 ≤ M k k := by
    have hsq : M k k = ∑ a : Fin d, (M a k) ^ 2 := by
      have h1 : (Mᵀ * M) k k = M k k := by rw [hMT, hMM]
      rw [← h1, Matrix.mul_apply]
      refine Finset.sum_congr rfl fun a _ => ?_
      rw [Matrix.transpose_apply, sq]
    rw [hsq]
    exact Finset.sum_nonneg fun a _ => sq_nonneg _
  have hMkk : M k k = 1 - ∑ l : Fin r, (C k l) ^ 2 := by
    simp only [M, Matrix.sub_apply, Matrix.one_apply_eq, Matrix.mul_apply, Matrix.transpose_apply,
      sq]
  linarith

set_option maxHeartbeats 800000 in
/-- Linear-algebraic kernel-intersection lemma: for ANY `B : Matrix (Fin n) (Fin r) ℝ` and
mutually orthonormal `V₁, V₂ : Matrix (Fin n) (Fin r) ℝ`, there exist `X, Y : Matrix (Fin r) (Fin r) ℝ`
with `Xᵀ * X + Yᵀ * Y = 1` and `Bᵀ * (V₁ * X + V₂ * Y) = 0`. -/
lemma exists_orth_ker_in_span {n r : ℕ}
    (B V₁ V₂ : Matrix (Fin n) (Fin r) ℝ) :
    ∃ (X Y : Matrix (Fin r) (Fin r) ℝ),
      Xᵀ * X + Yᵀ * Y = 1 ∧
      Bᵀ * (V₁ * X + V₂ * Y) = 0 := by
  -- Define linear map `L : EuclideanSpace ℝ (Fin (r + r)) →ₗ[ℝ] (Fin r → ℝ)`
  -- sending `(x, y) ↦ Bᵀ *ᵥ (V₁ *ᵥ x + V₂ *ᵥ y)`
  let splitL : EuclideanSpace ℝ (Fin (r + r)) →ₗ[ℝ] (Fin r → ℝ) :=
    { toFun := fun z i => z.ofLp (Fin.castAdd r i)
      map_add' := fun _ _ => rfl
      map_smul' := fun _ _ => rfl }
  let splitR : EuclideanSpace ℝ (Fin (r + r)) →ₗ[ℝ] (Fin r → ℝ) :=
    { toFun := fun z i => z.ofLp (Fin.natAdd r i)
      map_add' := fun _ _ => rfl
      map_smul' := fun _ _ => rfl }
  let L : EuclideanSpace ℝ (Fin (r + r)) →ₗ[ℝ] (Fin r → ℝ) :=
    (Matrix.mulVecLin Bᵀ).comp
      ((Matrix.mulVecLin V₁).comp splitL + (Matrix.mulVecLin V₂).comp splitR)
  have hRankNull := LinearMap.finrank_range_add_finrank_ker L
  have hDom : Module.finrank ℝ (EuclideanSpace ℝ (Fin (r + r))) = r + r := by
    simp [finrank_euclideanSpace_fin]
  have hRange_le : Module.finrank ℝ (LinearMap.range L) ≤ r := by
    have hle := Submodule.finrank_le (LinearMap.range L)
    simpa [Module.finrank_pi] using hle
  have hKer_ge : r ≤ Module.finrank ℝ (LinearMap.ker L) := by omega
  let bKer := stdOrthonormalBasis ℝ (LinearMap.ker L)
  let emb : Fin r → Fin (Module.finrank ℝ (LinearMap.ker L)) := Fin.castLE hKer_ge
  let X : Matrix (Fin r) (Fin r) ℝ := Matrix.of fun i l =>
    (bKer (emb l)).1.ofLp (Fin.castAdd r i)
  let Y : Matrix (Fin r) (Fin r) ℝ := Matrix.of fun i l =>
    (bKer (emb l)).1.ofLp (Fin.natAdd r i)
  refine ⟨X, Y, ?_, ?_⟩
  · ext a b
    rw [Matrix.add_apply, Matrix.mul_apply, Matrix.mul_apply, Matrix.one_apply]
    have horth := bKer.orthonormal
    have hinner : @inner ℝ (EuclideanSpace ℝ (Fin (r + r))) _
        (bKer (emb a)).1 (bKer (emb b)).1 = if a = b then 1 else 0 := by
      have hsub : @inner ℝ (LinearMap.ker L) _ (bKer (emb a)) (bKer (emb b)) =
          if emb a = emb b then 1 else 0 := by
        by_cases hab : emb a = emb b
        · rw [if_pos hab, hab, real_inner_self_eq_norm_sq, horth.1 (emb b), one_pow]
        · rw [if_neg hab, horth.2 hab]
      have hemb_iff : emb a = emb b ↔ a = b :=
        (Fin.castLE_injective hKer_ge).eq_iff
      simp only [hemb_iff] at hsub
      exact hsub
    rw [EuclideanSpace.inner_eq_star_dotProduct] at hinner
    simp only [star_trivial, dotProduct, Fin.sum_univ_add] at hinner
    rw [← hinner]
    congr 1
    · refine Finset.sum_congr rfl fun k _ => ?_
      simp only [Matrix.transpose_apply, X, Matrix.of_apply]
      ring
    · refine Finset.sum_congr rfl fun k _ => ?_
      simp only [Matrix.transpose_apply, Y, Matrix.of_apply]
      ring
  · -- Show every column `l` of `Bᵀ * (V₁ * X + V₂ * Y)` is `L (bKer (emb l)) = 0`
    apply Matrix.ext_of_mulVec_single
    intro l
    rw [Matrix.zero_mulVec]
    have hmem : L (bKer (emb l)).1 = 0 := (bKer (emb l)).2
    have hcolX : X.mulVec (Pi.single l 1) = splitL (bKer (emb l)).1 := by
      ext i
      simp [Matrix.mulVec, dotProduct, Pi.single_apply, Finset.sum_ite_eq', X, splitL]
      rfl
    have hcolY : Y.mulVec (Pi.single l 1) = splitR (bKer (emb l)).1 := by
      ext i
      simp [Matrix.mulVec, dotProduct, Pi.single_apply, Finset.sum_ite_eq', Y, splitR]
    calc
      (Bᵀ * (V₁ * X + V₂ * Y)).mulVec (Pi.single l 1)
          = Bᵀ.mulVec (V₁.mulVec (X.mulVec (Pi.single l 1)) +
              V₂.mulVec (Y.mulVec (Pi.single l 1))) := by
            rw [← Matrix.mulVec_mulVec, Matrix.add_mulVec, ← Matrix.mulVec_mulVec,
              ← Matrix.mulVec_mulVec]
      _ = L (bKer (emb l)).1 := by
            rw [hcolX, hcolY]; rfl
      _ = 0 := hmem

/-- **Theorem B3.4c (Exact General Bi-Orthogonal Rank-`r` Eckart–Young Erasure Cliff):**
Let `ΔW₁ = U₁ * diagonal σ₁ * V₁ᵀ` and `ΔW₂ = U₂ * diagonal σ₂ * V₂ᵀ` be bi-orthogonal rank-`r`
updates (`U₁ᵀ U₁ = I`, `U₂ᵀ U₂ = I`, `U₁ᵀ U₂ = 0`, `V₁ᵀ V₁ = I`, `V₂ᵀ V₂ = I`, `V₁ᵀ V₂ = 0`)
strictly below the erasure threshold (`∀ j, 0 < σ₂ j` and `∀ i j, σ₂ j < σ₁ i`).
Then:
1. Exact `90°` Frobenius orthogonality: `frobInner ΔW₁ ΔW₂ = 0` and
   `frobNormSq (ΔW₁ + ΔW₂) = ∑ i, (σ₁ i)² + ∑ j, (σ₂ j)²`;
2. Exact attainment at `ΔW₁`: `frobNormSq ((ΔW₁ + ΔW₂) - ΔW₁) = ∑ j, (σ₂ j)²`;
3. For **EVERY** matrix `M = A * Bᵀ` of rank `≤ r` (`A : m × r`, `B : n × r`):
   - `∑ j, (σ₂ j)² ≤ frobNormSq ((ΔW₁ + ΔW₂) - M)`;
   - `frobNormSq ((ΔW₁ + ΔW₂) - M) = ∑ j, (σ₂ j)² ↔ M = ΔW₁`;
   - Hence EVERY best rank-`r` Frobenius approximation erases **100%** of `ΔW₂`
     (`frobInner M ΔW₂ = 0 ∧ M * V₂ = 0`)! -/
theorem B3_4c_BiOrthogonalRankRErasureCliff {m n r : ℕ}
    (U₁ U₂ : Matrix (Fin m) (Fin r) ℝ) (V₁ V₂ : Matrix (Fin n) (Fin r) ℝ)
    (hU₁ : U₁ᵀ * U₁ = 1) (hU₂ : U₂ᵀ * U₂ = 1) (hU₁₂ : U₁ᵀ * U₂ = 0)
    (hV₁ : V₁ᵀ * V₁ = 1) (hV₂ : V₂ᵀ * V₂ = 1) (hV₁₂ : V₁ᵀ * V₂ = 0)
    (σ₁ σ₂ : Fin r → ℝ)
    (hσ₂_pos : ∀ j : Fin r, 0 < σ₂ j)
    (hCliff : ∀ i j : Fin r, σ₂ j < σ₁ i) :
    let ΔW₁ := U₁ * Matrix.diagonal σ₁ * V₁ᵀ
    let ΔW₂ := U₂ * Matrix.diagonal σ₂ * V₂ᵀ
    let W := ΔW₁ + ΔW₂
    frobInner ΔW₁ ΔW₂ = 0 ∧
    frobNormSq W = (∑ i : Fin r, (σ₁ i) ^ 2) + (∑ j : Fin r, (σ₂ j) ^ 2) ∧
    frobNormSq (W - ΔW₁) = ∑ j : Fin r, (σ₂ j) ^ 2 ∧
    (∀ (A : Matrix (Fin m) (Fin r) ℝ) (B : Matrix (Fin n) (Fin r) ℝ),
      ∑ j : Fin r, (σ₂ j) ^ 2 ≤ frobNormSq (W - A * Bᵀ)) ∧
    (∀ (A : Matrix (Fin m) (Fin r) ℝ) (B : Matrix (Fin n) (Fin r) ℝ),
      frobNormSq (W - A * Bᵀ) = ∑ j : Fin r, (σ₂ j) ^ 2 ↔ A * Bᵀ = ΔW₁) ∧
    (∀ (A : Matrix (Fin m) (Fin r) ℝ) (B : Matrix (Fin n) (Fin r) ℝ),
      frobNormSq (W - A * Bᵀ) = ∑ j : Fin r, (σ₂ j) ^ 2 →
      frobInner (A * Bᵀ) ΔW₂ = 0 ∧ (A * Bᵀ) * V₂ = 0) := by
  intro ΔW₁ ΔW₂ W
  have hU₂₁ : U₂ᵀ * U₁ = 0 := by
    have h := congrArg Matrix.transpose hU₁₂
    simpa [Matrix.transpose_mul, Matrix.transpose_transpose, Matrix.transpose_zero] using h
  have hV₂₁ : V₂ᵀ * V₁ = 0 := by
    have h := congrArg Matrix.transpose hV₁₂
    simpa [Matrix.transpose_mul, Matrix.transpose_transpose, Matrix.transpose_zero] using h
  have hOrth : frobInner ΔW₁ ΔW₂ = 0 := by
    unfold frobInner ΔW₁ ΔW₂
    calc
      ((U₁ * Matrix.diagonal σ₁ * V₁ᵀ)ᵀ * (U₂ * Matrix.diagonal σ₂ * V₂ᵀ)).trace
          = (V₁ * Matrix.diagonal σ₁ * (U₁ᵀ * U₂) * Matrix.diagonal σ₂ * V₂ᵀ).trace := by
            simp [Matrix.transpose_mul, Matrix.transpose_transpose, Matrix.mul_assoc]
      _ = 0 := by rw [hU₁₂]; simp
  have hN1 : frobNormSq ΔW₁ = ∑ i : Fin r, (σ₁ i) ^ 2 := by
    unfold frobNormSq frobInner ΔW₁
    calc
      ((U₁ * Matrix.diagonal σ₁ * V₁ᵀ)ᵀ * (U₁ * Matrix.diagonal σ₁ * V₁ᵀ)).trace
          = (V₁ * Matrix.diagonal σ₁ * (U₁ᵀ * U₁) * Matrix.diagonal σ₁ * V₁ᵀ).trace := by
            simp [Matrix.transpose_mul, Matrix.transpose_transpose, Matrix.mul_assoc]
      _ = (V₁ * (Matrix.diagonal σ₁ * Matrix.diagonal σ₁) * V₁ᵀ).trace := by
            rw [hU₁]; simp [Matrix.mul_assoc]
      _ = (V₁ᵀ * (V₁ * (Matrix.diagonal σ₁ * Matrix.diagonal σ₁))).trace := Matrix.trace_mul_comm _ _
      _ = ((V₁ᵀ * V₁) * (Matrix.diagonal σ₁ * Matrix.diagonal σ₁)).trace := by simp [Matrix.mul_assoc]
      _ = (Matrix.diagonal σ₁ * Matrix.diagonal σ₁).trace := by rw [hV₁, Matrix.one_mul]
      _ = ∑ i : Fin r, (σ₁ i) ^ 2 := by
            rw [Matrix.diagonal_mul_diagonal, Matrix.trace_diagonal]
            refine Finset.sum_congr rfl fun i _ => by ring
  have hN2 : frobNormSq ΔW₂ = ∑ j : Fin r, (σ₂ j) ^ 2 := by
    unfold frobNormSq frobInner ΔW₂
    calc
      ((U₂ * Matrix.diagonal σ₂ * V₂ᵀ)ᵀ * (U₂ * Matrix.diagonal σ₂ * V₂ᵀ)).trace
          = (V₂ * Matrix.diagonal σ₂ * (U₂ᵀ * U₂) * Matrix.diagonal σ₂ * V₂ᵀ).trace := by
            simp [Matrix.transpose_mul, Matrix.transpose_transpose, Matrix.mul_assoc]
      _ = (V₂ * (Matrix.diagonal σ₂ * Matrix.diagonal σ₂) * V₂ᵀ).trace := by
            rw [hU₂]; simp [Matrix.mul_assoc]
      _ = (V₂ᵀ * (V₂ * (Matrix.diagonal σ₂ * Matrix.diagonal σ₂))).trace := Matrix.trace_mul_comm _ _
      _ = ((V₂ᵀ * V₂) * (Matrix.diagonal σ₂ * Matrix.diagonal σ₂)).trace := by simp [Matrix.mul_assoc]
      _ = (Matrix.diagonal σ₂ * Matrix.diagonal σ₂).trace := by rw [hV₂, Matrix.one_mul]
      _ = ∑ j : Fin r, (σ₂ j) ^ 2 := by
            rw [Matrix.diagonal_mul_diagonal, Matrix.trace_diagonal]
            refine Finset.sum_congr rfl fun j _ => by ring
  have hNW : frobNormSq W = (∑ i : Fin r, (σ₁ i) ^ 2) + (∑ j : Fin r, (σ₂ j) ^ 2) := by
    dsimp only [W]; rw [frobNormSq_add, hOrth, hN1, hN2]; ring
  have hAtt : frobNormSq (W - ΔW₁) = ∑ j : Fin r, (σ₂ j) ^ 2 := by
    have hsub : W - ΔW₁ = ΔW₂ := by dsimp only [W]; abel
    rw [hsub, hN2]
  -- Core lower bound + equality characterization for arbitrary `M = A * Bᵀ`
  have hMain : ∀ (A : Matrix (Fin m) (Fin r) ℝ) (B : Matrix (Fin n) (Fin r) ℝ),
      ∑ j : Fin r, (σ₂ j) ^ 2 ≤ frobNormSq (W - A * Bᵀ) ∧
      (frobNormSq (W - A * Bᵀ) = ∑ j : Fin r, (σ₂ j) ^ 2 → A * Bᵀ = ΔW₁) := by
    intro A B
    rcases Nat.eq_zero_or_pos r with rfl | hr_pos
    · have h0 : A * Bᵀ = 0 := by ext i j; simp [Matrix.mul_apply]
      have hΔ1 : ΔW₁ = 0 := by ext i j; simp [ΔW₁, Matrix.mul_apply]
      have hΔ2 : ΔW₂ = 0 := by ext i j; simp [ΔW₂, Matrix.mul_apply]
      simp [W, h0, hΔ1, hΔ2, frobNormSq, frobInner]
    · -- `r > 0`: extract `s = min σ₁` and `t = max σ₂` with `0 < t < s`
      have hne : (Finset.univ : Finset (Fin r)).Nonempty :=
        ⟨⟨0, hr_pos⟩, Finset.mem_univ _⟩
      obtain ⟨i₀, _, hi₀⟩ := Finset.exists_min_image Finset.univ σ₁ hne
      obtain ⟨j₀, _, hj₀⟩ := Finset.exists_max_image Finset.univ σ₂ hne
      set s := σ₁ i₀
      set t := σ₂ j₀
      have ht_pos : 0 < t := hσ₂_pos j₀
      have hts : t < s := hCliff i₀ j₀
      have hst_sq : 0 < s ^ 2 - t ^ 2 := by nlinarith
      -- Pick orthonormal `r`-frame `Q = V₁ X + V₂ Y` in `ker(Bᵀ) ∩ span(V₁, V₂)`
      obtain ⟨X, Y, hXY_orth, hBker⟩ := exists_orth_ker_in_span B V₁ V₂
      set Q : Matrix (Fin n) (Fin r) ℝ := V₁ * X + V₂ * Y
      have hQ_orth : Qᵀ * Q = 1 := by
        calc
          Qᵀ * Q = (Xᵀ * V₁ᵀ + Yᵀ * V₂ᵀ) * (V₁ * X + V₂ * Y) := by
            simp [Q, Matrix.transpose_add, Matrix.transpose_mul]
          _ = Xᵀ * (V₁ᵀ * V₁) * X + Xᵀ * (V₁ᵀ * V₂) * Y +
              Yᵀ * (V₂ᵀ * V₁) * X + Yᵀ * (V₂ᵀ * V₂) * Y := by
            simp only [Matrix.add_mul, Matrix.mul_add, Matrix.mul_assoc]; abel
          _ = Xᵀ * X + Yᵀ * Y := by
            rw [hV₁, hV₂, hV₁₂, hV₂₁]; simp
          _ = 1 := hXY_orth
      have hMQ : (A * Bᵀ) * Q = 0 := by
        calc
          (A * Bᵀ) * Q = A * (Bᵀ * (V₁ * X + V₂ * Y)) := by simp [Q, Matrix.mul_assoc]
          _ = 0 := by rw [hBker, Matrix.mul_zero]
      have hWQ : W * Q = U₁ * (Matrix.diagonal σ₁ * X) + U₂ * (Matrix.diagonal σ₂ * Y) := by
        have h1 : ΔW₁ * Q = U₁ * (Matrix.diagonal σ₁ * X) := by
          calc
            ΔW₁ * Q = U₁ * Matrix.diagonal σ₁ * ((V₁ᵀ * V₁) * X + (V₁ᵀ * V₂) * Y) := by
              simp [ΔW₁, Q, Matrix.mul_add, Matrix.mul_assoc]
            _ = U₁ * (Matrix.diagonal σ₁ * X) := by rw [hV₁, hV₁₂]; simp [Matrix.mul_assoc]
        have h2 : ΔW₂ * Q = U₂ * (Matrix.diagonal σ₂ * Y) := by
          calc
            ΔW₂ * Q = U₂ * Matrix.diagonal σ₂ * ((V₂ᵀ * V₁) * X + (V₂ᵀ * V₂) * Y) := by
              simp [ΔW₂, Q, Matrix.mul_add, Matrix.mul_assoc]
            _ = U₂ * (Matrix.diagonal σ₂ * Y) := by rw [hV₂₁, hV₂]; simp [Matrix.mul_assoc]
        dsimp only [W]
        rw [Matrix.add_mul, h1, h2]
      have hWQ_norm : frobNormSq ((W - A * Bᵀ) * Q) =
          (∑ i : Fin r, (σ₁ i) ^ 2 * (∑ l : Fin r, (X i l) ^ 2)) +
          (∑ j : Fin r, (σ₂ j) ^ 2 * (∑ l : Fin r, (Y j l) ^ 2)) := by
        rw [Matrix.sub_mul, hMQ, sub_zero, hWQ, frobNormSq_add]
        have hCross : frobInner (U₁ * (Matrix.diagonal σ₁ * X)) (U₂ * (Matrix.diagonal σ₂ * Y)) = 0 := by
          unfold frobInner
          calc
            ((U₁ * (Matrix.diagonal σ₁ * X))ᵀ * (U₂ * (Matrix.diagonal σ₂ * Y))).trace
                = (Xᵀ * Matrix.diagonal σ₁ * (U₁ᵀ * U₂) * Matrix.diagonal σ₂ * Y).trace := by
                  simp [Matrix.transpose_mul, Matrix.mul_assoc]
            _ = 0 := by rw [hU₁₂]; simp
        have hNormX : frobNormSq (U₁ * (Matrix.diagonal σ₁ * X)) =
            ∑ i : Fin r, (σ₁ i) ^ 2 * (∑ l : Fin r, (X i l) ^ 2) := by
          have hIso : frobNormSq (U₁ * (Matrix.diagonal σ₁ * X)) =
              frobNormSq (Matrix.diagonal σ₁ * X) := by
            unfold frobNormSq frobInner
            calc
              ((U₁ * (Matrix.diagonal σ₁ * X))ᵀ * (U₁ * (Matrix.diagonal σ₁ * X))).trace
                  = ((Matrix.diagonal σ₁ * X)ᵀ * (U₁ᵀ * U₁) * (Matrix.diagonal σ₁ * X)).trace := by
                    simp [Matrix.transpose_mul, Matrix.mul_assoc]
              _ = ((Matrix.diagonal σ₁ * X)ᵀ * (Matrix.diagonal σ₁ * X)).trace := by rw [hU₁]; simp
          rw [hIso, frobNormSq_eq_sum]
          refine Finset.sum_congr rfl fun i _ => ?_
          rw [Finset.mul_sum]
          refine Finset.sum_congr rfl fun l _ => ?_
          rw [Matrix.diagonal_mul]; ring
        have hNormY : frobNormSq (U₂ * (Matrix.diagonal σ₂ * Y)) =
            ∑ j : Fin r, (σ₂ j) ^ 2 * (∑ l : Fin r, (Y j l) ^ 2) := by
          have hIso : frobNormSq (U₂ * (Matrix.diagonal σ₂ * Y)) =
              frobNormSq (Matrix.diagonal σ₂ * Y) := by
            unfold frobNormSq frobInner
            calc
              ((U₂ * (Matrix.diagonal σ₂ * Y))ᵀ * (U₂ * (Matrix.diagonal σ₂ * Y))).trace
                  = ((Matrix.diagonal σ₂ * Y)ᵀ * (U₂ᵀ * U₂) * (Matrix.diagonal σ₂ * Y)).trace := by
                    simp [Matrix.transpose_mul, Matrix.mul_assoc]
              _ = ((Matrix.diagonal σ₂ * Y)ᵀ * (Matrix.diagonal σ₂ * Y)).trace := by rw [hU₂]; simp
          rw [hIso, frobNormSq_eq_sum]
          refine Finset.sum_congr rfl fun j _ => ?_
          rw [Finset.mul_sum]
          refine Finset.sum_congr rfl fun l _ => ?_
          rw [Matrix.diagonal_mul]; ring
        rw [hCross, hNormX, hNormY]; ring
      -- Stack `C = [X; Y]` (`(r + r) × r`) with `Cᵀ * C = 1` to bound row norms `e j ≤ 1`
      let C : Matrix (Fin (r + r)) (Fin r) ℝ := Matrix.of fun k l =>
        if hk : k.val < r then X ⟨k.val, hk⟩ l else Y ⟨k.val - r, by omega⟩ l
      have hC_orth : Cᵀ * C = 1 := by
        ext a b
        rw [Matrix.mul_apply, Fin.sum_univ_add]
        have h1 : (∑ k : Fin r, Cᵀ a (Fin.castAdd r k) * C (Fin.castAdd r k) b) =
            (Xᵀ * X) a b := by
          rw [Matrix.mul_apply]
          refine Finset.sum_congr rfl fun k _ => ?_
          simp [C, k.isLt]
        have h2 : (∑ k : Fin r, Cᵀ a (Fin.natAdd r k) * C (Fin.natAdd r k) b) =
            (Yᵀ * Y) a b := by
          rw [Matrix.mul_apply]
          refine Finset.sum_congr rfl fun k _ => ?_
          have hge : ¬ (r + k.val < r) := by omega
          simp [C, hge]
        rw [h1, h2, ← Matrix.add_apply, hXY_orth]
      set d_vec : Fin r → ℝ := fun i => ∑ l : Fin r, (X i l) ^ 2
      set e_vec : Fin r → ℝ := fun j => ∑ l : Fin r, (Y j l) ^ 2
      have hd_nonneg : ∀ i : Fin r, 0 ≤ d_vec i := fun i =>
        Finset.sum_nonneg fun l _ => sq_nonneg _
      have he_le1 : ∀ j : Fin r, e_vec j ≤ 1 := by
        intro j
        have hrow := row_sq_sum_le_one_of_col_orth C hC_orth (Fin.natAdd r j)
        have hge : ¬ (r + j.val < r) := by omega
        have heq : ∑ l : Fin r, (C (Fin.natAdd r j) l) ^ 2 = e_vec j := by
          refine Finset.sum_congr rfl fun l _ => ?_
          simp [C, hge]
        rwa [heq] at hrow
      have hSum_de : (∑ i : Fin r, d_vec i) + (∑ j : Fin r, e_vec j) = (r : ℝ) := by
        have hTr : (Xᵀ * X + Yᵀ * Y).trace = (r : ℝ) := by
          rw [hXY_orth, Matrix.trace_one, Fintype.card_fin]
        rw [Matrix.trace_add] at hTr
        have hX : (Xᵀ * X).trace = ∑ i : Fin r, d_vec i := by
          change frobNormSq X = _
          rw [frobNormSq_eq_sum]
        have hY : (Yᵀ * Y).trace = ∑ j : Fin r, e_vec j := by
          change frobNormSq Y = _
          rw [frobNormSq_eq_sum]
        linarith
      have hSum_eq : ∑ i : Fin r, d_vec i = ∑ j : Fin r, (1 - e_vec j) := by
        rw [Finset.sum_sub_distrib, Finset.sum_const, Finset.card_univ, Fintype.card_fin,
          nsmul_eq_mul, mul_one]
        linarith
      have hSum1_lb : s ^ 2 * (∑ i : Fin r, d_vec i) ≤ ∑ i : Fin r, (σ₁ i) ^ 2 * d_vec i := by
        rw [Finset.mul_sum]
        refine Finset.sum_le_sum fun i _ => ?_
        have hsi : s ≤ σ₁ i := hi₀ i (Finset.mem_univ i)
        have hs_pos : 0 < s := lt_trans ht_pos hts
        have hsq : s ^ 2 ≤ (σ₁ i) ^ 2 := by nlinarith
        exact mul_le_mul_of_nonneg_right hsq (hd_nonneg i)
      have hSum2_ub : ∑ j : Fin r, (σ₂ j) ^ 2 * (1 - e_vec j) ≤
          t ^ 2 * (∑ j : Fin r, (1 - e_vec j)) := by
        rw [Finset.mul_sum]
        refine Finset.sum_le_sum fun j _ => ?_
        have htj : σ₂ j ≤ t := hj₀ j (Finset.mem_univ j)
        have hsq : (σ₂ j) ^ 2 ≤ t ^ 2 := by nlinarith [hσ₂_pos j]
        exact mul_le_mul_of_nonneg_right hsq (by linarith [he_le1 j])
      have hDiff_identity :
          ((∑ i : Fin r, (σ₁ i) ^ 2 * d_vec i) + (∑ j : Fin r, (σ₂ j) ^ 2 * e_vec j)) -
          (∑ j : Fin r, (σ₂ j) ^ 2) =
          (∑ i : Fin r, (σ₁ i) ^ 2 * d_vec i) - (∑ j : Fin r, (σ₂ j) ^ 2 * (1 - e_vec j)) := by
        have hsub : (∑ j : Fin r, (σ₂ j) ^ 2) - (∑ j : Fin r, (σ₂ j) ^ 2 * e_vec j) =
            ∑ j : Fin r, (σ₂ j) ^ 2 * (1 - e_vec j) := by
          rw [← Finset.sum_sub_distrib]
          refine Finset.sum_congr rfl fun j _ => by ring
        linarith
      have hPyth := frobNormSq_pythagorean_right (W - A * Bᵀ) Q hQ_orth
      have hRem_nonneg : 0 ≤ frobNormSq ((W - A * Bᵀ) * (1 - Q * Qᵀ)) := frobNormSq_nonneg _
      have hSum_d_nonneg : 0 ≤ ∑ i : Fin r, d_vec i := Finset.sum_nonneg fun i _ => hd_nonneg i
      have hGap_lb : (s ^ 2 - t ^ 2) * (∑ i : Fin r, d_vec i) ≤
          frobNormSq ((W - A * Bᵀ) * Q) - ∑ j : Fin r, (σ₂ j) ^ 2 := by
        rw [hWQ_norm]
        dsimp only [d_vec, e_vec] at hDiff_identity hSum1_lb hSum2_ub hSum_eq ⊢
        have hmul : (s ^ 2 - t ^ 2) * ∑ i : Fin r, ∑ l : Fin r, X i l ^ 2 =
            s ^ 2 * ∑ i : Fin r, ∑ l : Fin r, X i l ^ 2 -
            t ^ 2 * ∑ j : Fin r, (1 - ∑ l : Fin r, Y j l ^ 2) := by
          rw [sub_mul, hSum_eq]
        linarith
      constructor
      · have hprod_nn : 0 ≤ (s ^ 2 - t ^ 2) * (∑ i : Fin r, d_vec i) :=
          mul_nonneg (le_of_lt hst_sq) hSum_d_nonneg
        linarith
      · intro hEq
        have hRem0 : frobNormSq ((W - A * Bᵀ) * (1 - Q * Qᵀ)) = 0 := by
          have hprod_nn : 0 ≤ (s ^ 2 - t ^ 2) * (∑ i : Fin r, d_vec i) :=
            mul_nonneg (le_of_lt hst_sq) hSum_d_nonneg
          linarith
        have hSum_d0 : ∑ i : Fin r, d_vec i = 0 := by
          have hprod0 : (s ^ 2 - t ^ 2) * (∑ i : Fin r, d_vec i) ≤ 0 := by linarith
          have hprod_ge : 0 ≤ (s ^ 2 - t ^ 2) * (∑ i : Fin r, d_vec i) :=
            mul_nonneg (le_of_lt hst_sq) hSum_d_nonneg
          exact (mul_eq_zero.mp (le_antisymm hprod0 hprod_ge)).resolve_left (ne_of_gt hst_sq)
        have hX0 : X = 0 := by
          apply (frobNormSq_eq_zero X).mp
          rw [frobNormSq_eq_sum]
          exact hSum_d0
        have hY_orth : Yᵀ * Y = 1 := by
          simpa [hX0] using hXY_orth
        have hY_mul_YT : Y * Yᵀ = 1 := mul_eq_one_comm.mp hY_orth
        have hQ_eq : Q = V₂ * Y := by simp [Q, hX0]
        have hQQT : Q * Qᵀ = V₂ * V₂ᵀ := by
          calc
            Q * Qᵀ = V₂ * (Y * Yᵀ) * V₂ᵀ := by
              simp [hQ_eq, Matrix.transpose_mul, Matrix.mul_assoc]
            _ = V₂ * V₂ᵀ := by rw [hY_mul_YT, Matrix.mul_one]
        have hMQQT : (A * Bᵀ) * (Q * Qᵀ) = 0 := by
          rw [← Matrix.mul_assoc, hMQ, Matrix.zero_mul]
        have hWM_rem : (W - A * Bᵀ) * (1 - Q * Qᵀ) = 0 := (frobNormSq_eq_zero _).mp hRem0
        have hM_eq : A * Bᵀ = W * (1 - Q * Qᵀ) := by
          have h1 : W * (1 - Q * Qᵀ) - (A * Bᵀ) * (1 - Q * Qᵀ) = 0 := by
            rwa [Matrix.sub_mul] at hWM_rem
          have h2 : (A * Bᵀ) * (1 - Q * Qᵀ) = A * Bᵀ := by
            rw [Matrix.mul_sub, Matrix.mul_one, hMQQT, sub_zero]
          rw [h2] at h1
          exact (sub_eq_zero.mp h1).symm
        rw [hM_eq, hQQT]
        calc
          W * (1 - V₂ * V₂ᵀ)
              = ΔW₁ * (1 - V₂ * V₂ᵀ) + ΔW₂ * (1 - V₂ * V₂ᵀ) := Matrix.add_mul _ _ _
          _ = (ΔW₁ - U₁ * Matrix.diagonal σ₁ * (V₁ᵀ * V₂) * V₂ᵀ) +
              (ΔW₂ - U₂ * Matrix.diagonal σ₂ * (V₂ᵀ * V₂) * V₂ᵀ) := by
                simp only [ΔW₁, ΔW₂, Matrix.mul_sub, Matrix.mul_one, Matrix.mul_assoc]
          _ = ΔW₁ := by rw [hV₁₂, hV₂]; simp [ΔW₂]
  refine ⟨hOrth, hNW, hAtt, fun A B => (hMain A B).1, ?_, ?_⟩
  · intro A B
    exact ⟨(hMain A B).2, fun h => by rw [h, hAtt]⟩
  · intro A B hEq
    have hM : A * Bᵀ = ΔW₁ := (hMain A B).2 hEq
    rw [hM]
    refine ⟨hOrth, ?_⟩
    calc
      ΔW₁ * V₂ = U₁ * Matrix.diagonal σ₁ * (V₁ᵀ * V₂) := by simp [ΔW₁, Matrix.mul_assoc]
      _ = 0 := by rw [hV₁₂, Matrix.mul_zero]

/-! ## Part (d): Shared-Right-Subspace `V7.5-Soup` Exactness (Rank-1 & General Rank-`r`) -/

/-- **Theorem B3.4d (Shared-Right-Subspace Rank-1 `V7.5-Soup` Exactness):**
For orthogonal left vectors `b₁ ⊥ b₂` sharing the same right direction `a`, letting
`ΔW₁ = σ₁ • outer b₁ a` and `ΔW₂ = σ₂ • outer b₂ a`:
1. Exact `90°` Frobenius orthogonality: `frobInner ΔW₁ ΔW₂ = 0`;
2. Exact rank-1 preservation for ALL `σ₁, σ₂ ∈ ℝ`:
   `ΔW₁ + ΔW₂ = outer (σ₁ • b₁ + σ₂ • b₂) a` (zero rank-1 truncation error!);
3. Exact 100% retention of BOTH components:
   `frobInner (ΔW₁ + ΔW₂) ΔW₁ = frobNormSq ΔW₁ ∧ frobInner (ΔW₁ + ΔW₂) ΔW₂ = frobNormSq ΔW₂`. -/
theorem B3_4d_SharedSubspaceRank1Exactness {m n : ℕ}
    (b₁ b₂ : Fin m → ℝ) (a : Fin n → ℝ) (hb : dotProduct b₁ b₂ = 0)
    (σ₁ σ₂ : ℝ) :
    let ΔW₁ := σ₁ • outer b₁ a
    let ΔW₂ := σ₂ • outer b₂ a
    let W := ΔW₁ + ΔW₂
    frobInner ΔW₁ ΔW₂ = 0 ∧
    W = outer (σ₁ • b₁ + σ₂ • b₂) a ∧
    frobNormSq (W - outer (σ₁ • b₁ + σ₂ • b₂) a) = 0 ∧
    frobInner W ΔW₁ = frobNormSq ΔW₁ ∧
    frobInner W ΔW₂ = frobNormSq ΔW₂ := by
  intro ΔW₁ ΔW₂ W
  have hOrth : frobInner ΔW₁ ΔW₂ = 0 := by
    simp [ΔW₁, ΔW₂, frobInner_smul_left, frobInner_smul_right, frobInner_outer_outer, hb]
  have hRank1 : W = outer (σ₁ • b₁ + σ₂ • b₂) a := by
    rw [outer_add_left, outer_smul_left, outer_smul_left]
  have hZeroErr : frobNormSq (W - outer (σ₁ • b₁ + σ₂ • b₂) a) = 0 := by
    rw [hRank1, sub_self, (frobNormSq_eq_zero _).mpr rfl]
  have hRet1 : frobInner W ΔW₁ = frobNormSq ΔW₁ := by
    dsimp only [W]
    rw [frobInner_add_left, frobInner_comm ΔW₂ ΔW₁, hOrth, add_zero]; rfl
  have hRet2 : frobInner W ΔW₂ = frobNormSq ΔW₂ := by
    dsimp only [W]
    rw [frobInner_add_left, hOrth, zero_add]; rfl
  exact ⟨hOrth, hRank1, hZeroErr, hRet1, hRet2⟩

/-- **Theorem B3.4d' (General Rank-`r` SST-Nulled Shared-Subspace `V7.5-Soup` Exactness):**
For ANY shared right factor `A_shared : Matrix (Fin r) (Fin n) ℝ` and column-orthogonal left
factors `B₁, B₂ : Matrix (Fin m) (Fin r) ℝ` (`B₁ᵀ * B₂ = 0`), letting `ΔW₁ = B₁ * A_shared` and
`ΔW₂ = B₂ * A_shared`:
1. Exact `90°` Frobenius orthogonality: `frobInner ΔW₁ ΔW₂ = 0`;
2. Exact rank-`r` factorization for ALL weights `α₁, α₂ ∈ ℝ`:
   `α₁ • ΔW₁ + α₂ • ΔW₂ = (α₁ • B₁ + α₂ • B₂) * A_shared` (exact `0` rank-`r` truncation error!);
3. Exact 100% retention of BOTH weighted updates;
4. Exact double-sided SST nulling whenever `U_kᵀ * B₁ = 0`, `U_kᵀ * B₂ = 0`, and `A_shared * V_k = 0`. -/
theorem B3_4d_SharedSubspaceRankRExactness {m n k l r : ℕ}
    (Uk : Matrix (Fin m) (Fin k) ℝ) (Vk : Matrix (Fin n) (Fin l) ℝ)
    (B₁ B₂ : Matrix (Fin m) (Fin r) ℝ) (A_shared : Matrix (Fin r) (Fin n) ℝ)
    (hB_orth : B₁ᵀ * B₂ = 0)
    (α₁ α₂ : ℝ) :
    let ΔW₁ := B₁ * A_shared
    let ΔW₂ := B₂ * A_shared
    let W := α₁ • ΔW₁ + α₂ • ΔW₂
    frobInner ΔW₁ ΔW₂ = 0 ∧
    W = (α₁ • B₁ + α₂ • B₂) * A_shared ∧
    frobNormSq (W - (α₁ • B₁ + α₂ • B₂) * A_shared) = 0 ∧
    frobInner W (α₁ • ΔW₁) = frobNormSq (α₁ • ΔW₁) ∧
    frobInner W (α₂ • ΔW₂) = frobNormSq (α₂ • ΔW₂) ∧
    (Ukᵀ * B₁ = 0 → Ukᵀ * B₂ = 0 → A_shared * Vk = 0 → IsSSTNulled Uk Vk W) := by
  intro ΔW₁ ΔW₂ W
  have hOrth : frobInner ΔW₁ ΔW₂ = 0 := by
    unfold frobInner ΔW₁ ΔW₂
    calc
      ((B₁ * A_shared)ᵀ * (B₂ * A_shared)).trace
          = (A_sharedᵀ * (B₁ᵀ * B₂) * A_shared).trace := by
            simp [Matrix.transpose_mul, Matrix.mul_assoc]
      _ = 0 := by rw [hB_orth]; simp
  have hRankR : W = (α₁ • B₁ + α₂ • B₂) * A_shared := by
    dsimp only [W, ΔW₁, ΔW₂]
    rw [Matrix.add_mul, Matrix.smul_mul, Matrix.smul_mul]
  have hZeroErr : frobNormSq (W - (α₁ • B₁ + α₂ • B₂) * A_shared) = 0 := by
    rw [hRankR, sub_self, (frobNormSq_eq_zero _).mpr rfl]
  have hOrth_scaled : frobInner (α₁ • ΔW₁) (α₂ • ΔW₂) = 0 := by
    rw [frobInner_smul_left, frobInner_smul_right, hOrth, mul_zero, mul_zero]
  have hRet1 : frobInner W (α₁ • ΔW₁) = frobNormSq (α₁ • ΔW₁) := by
    dsimp only [W]
    rw [frobInner_add_left, frobInner_comm (α₂ • ΔW₂), hOrth_scaled, add_zero]; rfl
  have hRet2 : frobInner W (α₂ • ΔW₂) = frobNormSq (α₂ • ΔW₂) := by
    dsimp only [W]
    rw [frobInner_add_left, hOrth_scaled, zero_add]; rfl
  refine ⟨hOrth, hRankR, hZeroErr, hRet1, hRet2, ?_⟩
  intro hB1 hB2 hA
  rw [hRankR]
  constructor
  · calc
      Ukᵀ * ((α₁ • B₁ + α₂ • B₂) * A_shared)
          = (Ukᵀ * (α₁ • B₁ + α₂ • B₂)) * A_shared := (Matrix.mul_assoc _ _ _).symm
      _ = (α₁ • (Ukᵀ * B₁) + α₂ • (Ukᵀ * B₂)) * A_shared := by
            rw [Matrix.mul_add, Matrix.mul_smul, Matrix.mul_smul]
      _ = 0 := by rw [hB1, hB2]; simp
  · calc
      ((α₁ • B₁ + α₂ • B₂) * A_shared) * Vk
          = (α₁ • B₁ + α₂ • B₂) * (A_shared * Vk) := Matrix.mul_assoc _ _ _
      _ = 0 := by rw [hA, Matrix.mul_zero]

end Wave5THMB3
