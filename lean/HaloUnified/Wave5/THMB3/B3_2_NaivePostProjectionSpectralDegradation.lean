import Mathlib.Analysis.SpecialFunctions.Trigonometric.Basic
import HaloUnified.Wave5.THMB3.B3_1_ReducedPolarEquivalenceAndNullInvariance

/-!
# B3.2 — Refutation of Naive Post-Projection (`P_U Q P_V`): Spectral Degradation & Exact `√(1 - s²)` Law (`THM-B3` T4.1, `KILL-B3` K1)

Proves why naive OPLoRA-style post-projection `N = P_U * Polar(G) * P_V` degrades singular values
and violates subspace isometry, whereas `THM-B3` (`Polar(P_U * G * P_V) = U_perp * Polar(U_perpᵀ G V_perp) * V_perpᵀ`)
preserves exact unit active singular values:

1. **General block-coordinate Gram identities (`B3_2a_*`, `THM-B3` T4.1 / eq. Q1):**
   - For row-orthonormal `Q` (`Q * Qᵀ = 1`): `Z * Zᵀ + E * Eᵀ = 1`,
     `N * Nᵀ = P_U - (P_U Q V_k)(P_U Q V_k)ᵀ`, `‖N Nᵀ - P_U‖_F² = ‖E Eᵀ‖_F²`, and
     `N Nᵀ = P_U ↔ P_U Q V_k = 0`.
   - For column-orthonormal `Q` (`Qᵀ * Q = 1`): `Zᵀ * Z + Fᵀ * F = 1`,
     `Nᵀ * N = P_V - (U_kᵀ Q P_V)ᵀ (U_kᵀ Q P_V)`, `‖Nᵀ N - P_V‖_F² = ‖Fᵀ F‖_F²`, and
     `Nᵀ N = P_V ↔ U_kᵀ Q P_V = 0`.
2. **Exact `2×2` rotation / mixing angle theorem (`B3_2b_TwoByTwoRotationDegradation`):**
   For rotation `Q(θ)` with `s = sin θ`, `0 < |s| < 1`:
   - `N = P_U Q(θ) P_V` drops its active singular value from `1` to `√(1 - s²) < 1`;
   - `‖Nᵀ N - P_V‖_F = s² > 0` and `N Nᵀ N ≠ N` (not a subspace isometry);
   - `THM-B3` pre-projected polar `X = Polar(P_U Q(θ) P_V)` preserves exact singular value `1`,
     `Xᵀ X = P_V`, `‖Xᵀ X - P_V‖_F = 0`, and `‖N - X‖_F = 1 - √(1 - s²) > 0`.
3. **General `(2k + d) × (2k + d)` block-diagonal multi-angle theorem (`B3_2c_BlockDiagonalSpectralDegradation`):**
   Explicit orthogonal matrix `blockRot k d θ` realizing the exact `THM-B3` T4.1 spectrum
   `{0^k, √(1 - sin² θ_j) (j < k), 1^d}` with exact Frobenius degradation
   `‖Nᵀ N - P_V‖_F² = ∑ j, sin⁴ θ_j > 0` versus `0` for `THM-B3`.
-/

open scoped Matrix BigOperators

namespace Wave5THMB3

/-! ## Part (a): General Block-Coordinate Gram & Defect Identities (`THM-B3` T4.1) -/

/-- **Theorem B3.2a (Left/Row-Orthonormal Block Degradation Identity, `THM-B3` T4.1 & eq. Q1):**
For ANY row-orthonormal polar factor `Q` (`Q * Qᵀ = 1`), letting `N = P_U * Q * P_V`,
`Z = U_perpᵀ * Q * V_perp`, and `E = U_perpᵀ * Q * V_k`:
1. `Z * Zᵀ + E * Eᵀ = 1`;
2. `N * Nᵀ = U_perp * (1 - E * Eᵀ) * U_perpᵀ = P_U - (P_U * Q * V_k) * (P_U * Q * V_k)ᵀ`;
3. `frobNormSq (N * Nᵀ - P_U) = frobNormSq (E * Eᵀ)`;
4. `N * Nᵀ = P_U ↔ P_U * Q * V_k = 0`. -/
theorem B3_2a_RowOrthonormalPostProjDegradation {m n k l p q : ℕ}
    (SU : OrthonormalSplit m k p) (SV : OrthonormalSplit n l q)
    (Q : Matrix (Fin m) (Fin n) ℝ) (hQ : Q * Qᵀ = 1) :
    let N := doubleProj SU SV Q
    let Z := reduce SU SV Q
    let E := SU.Upᵀ * Q * SV.Uk
    Z * Zᵀ + E * Eᵀ = 1 ∧
    N * Nᵀ = SU.Up * (1 - E * Eᵀ) * SU.Upᵀ ∧
    N * Nᵀ = SU.proj - (SU.proj * Q * SV.Uk) * (SU.proj * Q * SV.Uk)ᵀ ∧
    frobNormSq (N * Nᵀ - SU.proj) = frobNormSq (E * Eᵀ) ∧
    (N * Nᵀ = SU.proj ↔ SU.proj * Q * SV.Uk = 0) := by
  intro N Z E
  have hQ1 : Z * Zᵀ + E * Eᵀ = 1 := by
    calc
      Z * Zᵀ + E * Eᵀ
          = SU.Upᵀ * Q * (SV.Up * SV.Upᵀ) * Qᵀ * SU.Up +
            SU.Upᵀ * Q * (SV.Uk * SV.Ukᵀ) * Qᵀ * SU.Up := by
            simp only [Z, E, reduce, Matrix.transpose_mul, Matrix.transpose_transpose,
              Matrix.mul_assoc]
      _ = SU.Upᵀ * Q * (SV.Uk * SV.Ukᵀ + SV.Up * SV.Upᵀ) * Qᵀ * SU.Up := by
            rw [add_comm]
            simp only [Matrix.mul_add, Matrix.add_mul, Matrix.mul_assoc]
      _ = SU.Upᵀ * (Q * Qᵀ) * SU.Up := by
            rw [SV.complete]
            simp only [Matrix.mul_one, Matrix.mul_assoc]
      _ = SU.Upᵀ * SU.Up := by rw [hQ, Matrix.mul_one]
      _ = 1 := SU.Up_orth
  have hZZT : Z * Zᵀ = 1 - E * Eᵀ := eq_sub_of_add_eq hQ1
  have hNNT_red : N * Nᵀ = SU.Up * (1 - E * Eᵀ) * SU.Upᵀ := by
    have hN : N = lift SU SV Z := doubleProj_eq_lift_reduce SU SV Q
    rw [hN, lift_mul_lift_transpose, hZZT]
  have hPUE : SU.proj * Q * SV.Uk = SU.Up * E := by
    rw [SU.proj_eq_Up_mul_UpT]
    simp only [E, Matrix.mul_assoc]
  have hNNT_amb : N * Nᵀ = SU.proj - (SU.proj * Q * SV.Uk) * (SU.proj * Q * SV.Uk)ᵀ := by
    rw [hNNT_red, hPUE, SU.proj_eq_Up_mul_UpT]
    simp only [Matrix.mul_sub, Matrix.sub_mul, Matrix.mul_one, Matrix.transpose_mul,
      Matrix.mul_assoc]
  have hDiff : N * Nᵀ - SU.proj = -(SU.Up * (E * Eᵀ) * SU.Upᵀ) := by
    rw [hNNT_red, SU.proj_eq_Up_mul_UpT]
    simp only [Matrix.mul_sub, Matrix.sub_mul, Matrix.mul_one, sub_sub_cancel_left]
  have hFrob : frobNormSq (N * Nᵀ - SU.proj) = frobNormSq (E * Eᵀ) := by
    rw [hDiff]
    have hneg : frobNormSq (-(SU.Up * (E * Eᵀ) * SU.Upᵀ)) =
        frobNormSq (SU.Up * (E * Eᵀ) * SU.Upᵀ) := by
      have h1 : -(SU.Up * (E * Eᵀ) * SU.Upᵀ) = (-1 : ℝ) • (SU.Up * (E * Eᵀ) * SU.Upᵀ) := by
        simp
      rw [h1, frobNormSq_smul]
      norm_num
    rw [hneg]
    exact frobNormSq_lift SU SU (E * Eᵀ)
  have hIff : N * Nᵀ = SU.proj ↔ SU.proj * Q * SV.Uk = 0 := by
    rw [hPUE]
    constructor
    · intro hEq
      have hSub : N * Nᵀ - SU.proj = 0 := sub_eq_zero.mpr hEq
      have hEE0 : E * Eᵀ = 0 := by
        have h0 : frobNormSq (E * Eᵀ) = 0 := by
          rw [← hFrob, hSub]
          exact (frobNormSq_eq_zero _).mpr rfl
        exact (frobNormSq_eq_zero _).mp h0
      have hTr : frobNormSq E = 0 := by
        unfold frobNormSq frobInner
        rw [Matrix.trace_mul_comm, hEE0, Matrix.trace_zero]
      have hE0 : E = 0 := (frobNormSq_eq_zero E).mp hTr
      rw [hE0, Matrix.mul_zero]
    · intro hUpE
      have hE0 : E = 0 := by
        calc
          E = (1 : Matrix (Fin p) (Fin p) ℝ) * E := by simp
          _ = (SU.Upᵀ * SU.Up) * E := by rw [SU.Up_orth]
          _ = SU.Upᵀ * (SU.Up * E) := Matrix.mul_assoc _ _ _
          _ = 0 := by rw [hUpE, Matrix.mul_zero]
      rw [hNNT_red, hE0, Matrix.zero_mul, sub_zero, Matrix.mul_one, SU.proj_eq_Up_mul_UpT]
  exact ⟨hQ1, hNNT_red, hNNT_amb, hFrob, hIff⟩

/-- **Theorem B3.2a' (Right/Column-Orthonormal Block Degradation Identity):**
For ANY column-orthonormal polar factor `Q` (`Qᵀ * Q = 1`), letting `N = P_U * Q * P_V`,
`Z = U_perpᵀ * Q * V_perp`, and `F = U_kᵀ * Q * V_perp`:
1. `Zᵀ * Z + Fᵀ * F = 1`;
2. `Nᵀ * N = V_perp * (1 - Fᵀ * F) * V_perpᵀ = P_V - (U_kᵀ * Q * P_V)ᵀ * (U_kᵀ * Q * P_V)`;
3. `frobNormSq (Nᵀ * N - P_V) = frobNormSq (Fᵀ * F)`;
4. `Nᵀ * N = P_V ↔ U_kᵀ * Q * P_V = 0`. -/
theorem B3_2a_ColOrthonormalPostProjDegradation {m n k l p q : ℕ}
    (SU : OrthonormalSplit m k p) (SV : OrthonormalSplit n l q)
    (Q : Matrix (Fin m) (Fin n) ℝ) (hQ : Qᵀ * Q = 1) :
    let N := doubleProj SU SV Q
    let Z := reduce SU SV Q
    let F := SU.Ukᵀ * Q * SV.Up
    Zᵀ * Z + Fᵀ * F = 1 ∧
    Nᵀ * N = SV.Up * (1 - Fᵀ * F) * SV.Upᵀ ∧
    Nᵀ * N = SV.proj - (SU.Ukᵀ * Q * SV.proj)ᵀ * (SU.Ukᵀ * Q * SV.proj) ∧
    frobNormSq (Nᵀ * N - SV.proj) = frobNormSq (Fᵀ * F) ∧
    (Nᵀ * N = SV.proj ↔ SU.Ukᵀ * Q * SV.proj = 0) := by
  intro N Z F
  have hQ1 : Zᵀ * Z + Fᵀ * F = 1 := by
    calc
      Zᵀ * Z + Fᵀ * F
          = SV.Upᵀ * Qᵀ * (SU.Up * SU.Upᵀ) * Q * SV.Up +
            SV.Upᵀ * Qᵀ * (SU.Uk * SU.Ukᵀ) * Q * SV.Up := by
            simp only [Z, F, reduce, Matrix.transpose_mul, Matrix.transpose_transpose,
              Matrix.mul_assoc]
      _ = SV.Upᵀ * Qᵀ * (SU.Uk * SU.Ukᵀ + SU.Up * SU.Upᵀ) * Q * SV.Up := by
            rw [add_comm]
            simp only [Matrix.mul_add, Matrix.add_mul, Matrix.mul_assoc]
      _ = SV.Upᵀ * (Qᵀ * Q) * SV.Up := by
            rw [SU.complete]
            simp only [Matrix.mul_one, Matrix.mul_assoc]
      _ = SV.Upᵀ * SV.Up := by rw [hQ, Matrix.mul_one]
      _ = 1 := SV.Up_orth
  have hZTZ : Zᵀ * Z = 1 - Fᵀ * F := eq_sub_of_add_eq hQ1
  have hNTN_red : Nᵀ * N = SV.Up * (1 - Fᵀ * F) * SV.Upᵀ := by
    have hN : N = lift SU SV Z := doubleProj_eq_lift_reduce SU SV Q
    rw [hN, lift_transpose_mul_lift, hZTZ]
  have hFPV : SU.Ukᵀ * Q * SV.proj = F * SV.Upᵀ := by
    rw [SV.proj_eq_Up_mul_UpT]
    simp only [F, Matrix.mul_assoc]
  have hNTN_amb : Nᵀ * N = SV.proj - (SU.Ukᵀ * Q * SV.proj)ᵀ * (SU.Ukᵀ * Q * SV.proj) := by
    rw [hNTN_red, hFPV, SV.proj_eq_Up_mul_UpT]
    simp only [Matrix.mul_sub, Matrix.sub_mul, Matrix.mul_one, Matrix.transpose_mul,
      Matrix.transpose_transpose, Matrix.mul_assoc]
  have hDiff : Nᵀ * N - SV.proj = -(SV.Up * (Fᵀ * F) * SV.Upᵀ) := by
    rw [hNTN_red, SV.proj_eq_Up_mul_UpT]
    simp only [Matrix.mul_sub, Matrix.sub_mul, Matrix.mul_one, sub_sub_cancel_left]
  have hFrob : frobNormSq (Nᵀ * N - SV.proj) = frobNormSq (Fᵀ * F) := by
    rw [hDiff]
    have hneg : frobNormSq (-(SV.Up * (Fᵀ * F) * SV.Upᵀ)) =
        frobNormSq (SV.Up * (Fᵀ * F) * SV.Upᵀ) := by
      have h1 : -(SV.Up * (Fᵀ * F) * SV.Upᵀ) = (-1 : ℝ) • (SV.Up * (Fᵀ * F) * SV.Upᵀ) := by
        simp
      rw [h1, frobNormSq_smul]
      norm_num
    rw [hneg]
    exact frobNormSq_lift SV SV (Fᵀ * F)
  have hIff : Nᵀ * N = SV.proj ↔ SU.Ukᵀ * Q * SV.proj = 0 := by
    rw [hFPV]
    constructor
    · intro hEq
      have hSub : Nᵀ * N - SV.proj = 0 := sub_eq_zero.mpr hEq
      have hFF0 : Fᵀ * F = 0 := by
        have h0 : frobNormSq (Fᵀ * F) = 0 := by
          rw [← hFrob, hSub]
          exact (frobNormSq_eq_zero _).mpr rfl
        exact (frobNormSq_eq_zero _).mp h0
      have hTr : frobNormSq F = 0 := by
        unfold frobNormSq frobInner
        rw [hFF0, Matrix.trace_zero]
      have hF0 : F = 0 := (frobNormSq_eq_zero F).mp hTr
      rw [hF0, Matrix.zero_mul]
    · intro hFV
      have hF0 : F = 0 := by
        calc
          F = F * (1 : Matrix (Fin q) (Fin q) ℝ) := by simp
          _ = F * (SV.Upᵀ * SV.Up) := by rw [SV.Up_orth]
          _ = (F * SV.Upᵀ) * SV.Up := (Matrix.mul_assoc _ _ _).symm
          _ = 0 := by rw [hFV, Matrix.zero_mul]
      rw [hNTN_red, hF0, Matrix.mul_zero, sub_zero, Matrix.mul_one, SV.proj_eq_Up_mul_UpT]
  exact ⟨hQ1, hNTN_red, hNTN_amb, hFrob, hIff⟩

/-! ## Part (b): Exact `2×2` Rotation Mixing-Angle Degradation vs `THM-B3` Exactness -/

/-- Standard `2×2` coordinate split `U_k = [e₀]`, `U_perp = [e₁]` (`m = 2, k = 1, p = 1`). -/
def stdSplit2 : OrthonormalSplit 2 1 1 where
  Uk := Matrix.of ![![1], ![0]]
  Up := Matrix.of ![![0], ![1]]
  Uk_orth := by
    ext i j
    rw [Matrix.mul_apply, Matrix.one_apply]
    fin_cases i; fin_cases j
    simp [Fin.sum_univ_two]
  Up_orth := by
    ext i j
    rw [Matrix.mul_apply, Matrix.one_apply]
    fin_cases i; fin_cases j
    simp [Fin.sum_univ_two]
  Uk_Up_orth := by
    ext i j
    rw [Matrix.mul_apply, Matrix.zero_apply]
    fin_cases i; fin_cases j
    simp [Fin.sum_univ_two]
  complete := by
    ext i j
    rw [Matrix.add_apply, Matrix.mul_apply, Matrix.mul_apply, Matrix.one_apply]
    fin_cases i <;> fin_cases j <;> simp

/-- Exact `2×2` orthogonal rotation matrix `[[cos θ, -sin θ], [sin θ, cos θ]]`. -/
noncomputable def rot2 (θ : ℝ) : Matrix (Fin 2) (Fin 2) ℝ :=
  Matrix.of ![![Real.cos θ, -Real.sin θ], ![Real.sin θ, Real.cos θ]]

lemma rot2_transpose_mul_self (θ : ℝ) : (rot2 θ)ᵀ * rot2 θ = 1 := by
  ext i j
  rw [Matrix.mul_apply, Matrix.one_apply]
  fin_cases i <;> fin_cases j <;>
    simp only [rot2, Matrix.transpose_apply, Matrix.of_apply, Fin.sum_univ_two,
      Fin.isValue, Matrix.cons_val_zero, Matrix.cons_val_one,
      ↓reduceIte, Fin.zero_eta, Fin.mk_one, Fin.reduceEq]
  · nlinarith [Real.sin_sq_add_cos_sq θ]
  · ring
  · ring
  · nlinarith [Real.sin_sq_add_cos_sq θ]

lemma rot2_mul_transpose_self (θ : ℝ) : rot2 θ * (rot2 θ)ᵀ = 1 := by
  ext i j
  rw [Matrix.mul_apply, Matrix.one_apply]
  fin_cases i <;> fin_cases j <;>
    simp only [rot2, Matrix.transpose_apply, Matrix.of_apply, Fin.sum_univ_two,
      Fin.isValue, Matrix.cons_val_zero, Matrix.cons_val_one,
      ↓reduceIte, Fin.zero_eta, Fin.mk_one, Fin.reduceEq]
  · nlinarith [Real.sin_sq_add_cos_sq θ]
  · ring
  · ring
  · nlinarith [Real.sin_sq_add_cos_sq θ]

/-- Euclidean norm `‖v‖₂ = √(v · v)` on `Fin m → ℝ`. -/
noncomputable def vecNorm2 {m : ℕ} (v : Fin m → ℝ) : ℝ :=
  Real.sqrt (dotProduct v v)

/-- **Theorem B3.2b (Exact `2×2` Rotation Degradation of Naive Post-Projection vs `THM-B3`):**
For ANY rotation angle `θ : ℝ` with mixing sine `s = sin θ` satisfying `0 < |s| < 1`:
Let `Q = rot2 θ` (exact orthogonal polar factor with singular values `{1, 1}`),
`N = P_U * Q * P_V` (naive OPLoRA post-projection), and
`X = lift stdSplit2 stdSplit2 (Matrix.of ![![sgn(cos θ)]])` (`THM-B3` pre-projected polar factor).
Then:
1. `Qᵀ * Q = 1 ∧ Q * Qᵀ = 1`;
2. `N = Matrix.of ![![0, 0], ![0, cos θ]]`, so its active singular value drops strictly from `1` to
   `‖N e₁‖₂ = √(1 - s²) < 1`;
3. `Nᵀ * N = Matrix.of ![![0, 0], ![0, 1 - s²]]`, exact Gram degradation
   `frobNorm (Nᵀ * N - P_V) = s² > 0`, and `N * Nᵀ * N ≠ N` (fails subspace isometry!);
4. `THM-B3` polar `X` IS the unique canonical polar factor of `P_U * Q * P_V`, satisfies exact
   null invariance `IsSSTNulled`, preserves exact unit active singular value `‖X e₁‖₂ = 1`,
   exact zero Gram defect `Xᵀ * X = P_V ∧ frobNorm (Xᵀ * X - P_V) = 0`, and differs from naive
   post-projection by `frobNorm (N - X) = 1 - √(1 - s²) > 0`. -/
theorem B3_2b_TwoByTwoRotationDegradation (θ : ℝ)
    (hs_pos : 0 < |Real.sin θ|) (hs_lt : |Real.sin θ| < 1) :
    let s := Real.sin θ
    let Q := rot2 θ
    let N := doubleProj stdSplit2 stdSplit2 Q
    let sgn : ℝ := if 0 ≤ Real.cos θ then 1 else -1
    let X := lift stdSplit2 stdSplit2 (Matrix.of ![![sgn]])
    let e1 : Fin 2 → ℝ := ![0, 1]
    Qᵀ * Q = 1 ∧
    Q * Qᵀ = 1 ∧
    N = Matrix.of ![![0, 0], ![0, Real.cos θ]] ∧
    vecNorm2 (N.mulVec e1) = Real.sqrt (1 - s ^ 2) ∧
    Real.sqrt (1 - s ^ 2) < 1 ∧
    Nᵀ * N = Matrix.of ![![0, 0], ![0, 1 - s ^ 2]] ∧
    frobNorm (Nᵀ * N - stdSplit2.proj) = s ^ 2 ∧
    0 < s ^ 2 ∧
    N * Nᵀ * N ≠ N ∧
    IsCanonicalPolarFactor (doubleProj stdSplit2 stdSplit2 Q) X ∧
    IsSSTNulled stdSplit2.Uk stdSplit2.Uk X ∧
    vecNorm2 (X.mulVec e1) = 1 ∧
    Xᵀ * X = stdSplit2.proj ∧
    frobNorm (Xᵀ * X - stdSplit2.proj) = 0 ∧
    frobNorm (N - X) = 1 - Real.sqrt (1 - s ^ 2) ∧
    0 < 1 - Real.sqrt (1 - s ^ 2) := by
  intro s Q N sgn X e1
  have hs2_pos : 0 < s ^ 2 := by
    have : 0 < |s| ^ 2 := sq_pos_of_pos hs_pos
    simpa [sq_abs] using this
  have hs2_lt1 : s ^ 2 < 1 := by
    have : |s| ^ 2 < 1 ^ 2 := by nlinarith [abs_nonneg s]
    simpa [sq_abs] using this
  have hcos_sq : (Real.cos θ) ^ 2 = 1 - s ^ 2 := by
    nlinarith [Real.sin_sq_add_cos_sq θ]
  have hcos_sq_pos : 0 < (Real.cos θ) ^ 2 := by linarith
  have hcos_ne : Real.cos θ ≠ 0 := fun h => by rw [h] at hcos_sq_pos; norm_num at hcos_sq_pos
  have habs_cos : |Real.cos θ| = Real.sqrt (1 - s ^ 2) := by
    rw [← hcos_sq, Real.sqrt_sq_eq_abs]
  have hsqrt_lt : Real.sqrt (1 - s ^ 2) < 1 := by
    have h1 : Real.sqrt (1 - s ^ 2) < Real.sqrt 1 :=
      Real.sqrt_lt_sqrt (by linarith) (by linarith)
    simpa using h1
  have hProj : stdSplit2.proj = Matrix.of ![![0, 0], ![0, 1]] := by
    rw [stdSplit2.proj_eq_Up_mul_UpT]
    ext i j
    rw [Matrix.mul_apply]
    fin_cases i <;> fin_cases j <;> simp [stdSplit2]
  have hN : N = Matrix.of ![![0, 0], ![0, Real.cos θ]] := by
    unfold N doubleProj
    rw [hProj]
    ext i j
    rw [Matrix.mul_apply]
    simp only [Matrix.mul_apply, Fin.sum_univ_two]
    fin_cases i <;> fin_cases j <;> simp [Q, rot2]
  have hNe1 : vecNorm2 (N.mulVec e1) = Real.sqrt (1 - s ^ 2) := by
    unfold vecNorm2
    rw [hN]
    have hdot : dotProduct ((Matrix.of ![![0, 0], ![0, Real.cos θ]] : Matrix (Fin 2) (Fin 2) ℝ).mulVec e1)
        ((Matrix.of ![![0, 0], ![0, Real.cos θ]] : Matrix (Fin 2) (Fin 2) ℝ).mulVec e1) =
        (Real.cos θ) ^ 2 := by
      simp [e1, dotProduct, Matrix.mulVec, Fin.sum_univ_two, sq]
    rw [hdot, hcos_sq]
  have hNTN : Nᵀ * N = Matrix.of ![![0, 0], ![0, 1 - s ^ 2]] := by
    rw [hN]
    ext i j
    rw [Matrix.mul_apply]
    fin_cases i <;> fin_cases j <;> simp [Fin.sum_univ_two]
    nlinarith [Real.sin_sq_add_cos_sq θ]
  have hDiffFrob : frobNorm (Nᵀ * N - stdSplit2.proj) = s ^ 2 := by
    rw [hNTN, hProj]
    unfold frobNorm frobNormSq
    rw [frobInner_eq_sum]
    have hsum : (∑ i : Fin 2, ∑ j : Fin 2,
        ((Matrix.of ![![0, 0], ![0, 1 - s ^ 2]] - Matrix.of ![![0, 0], ![0, 1]] :
          Matrix (Fin 2) (Fin 2) ℝ) i j) *
        ((Matrix.of ![![0, 0], ![0, 1 - s ^ 2]] - Matrix.of ![![0, 0], ![0, 1]] :
          Matrix (Fin 2) (Fin 2) ℝ) i j)) =
        (s ^ 2) ^ 2 := by
      simp [Fin.sum_univ_two]; ring
    rw [hsum, Real.sqrt_sq (le_of_lt hs2_pos)]
  have hNotPI : N * Nᵀ * N ≠ N := by
    intro hEq
    have h11 := congrArg (fun M => M 1 1) hEq
    rw [hN] at h11
    simp only [Matrix.mul_apply, Matrix.transpose_apply, Matrix.of_apply, Fin.sum_univ_two,
      Fin.isValue, Matrix.cons_val_zero, Matrix.cons_val_one,
      mul_zero, zero_mul, zero_add] at h11
    have hEq' : Real.cos θ * ((Real.cos θ) ^ 2 - 1) = 0 := by linarith
    have h1 : (Real.cos θ) ^ 2 = 1 := by
      rcases mul_eq_zero.mp hEq' with h0 | h0
      · exact absurd h0 hcos_ne
      · linarith
    linarith
  have hsgn_sq : sgn ^ 2 = 1 := by
    dsimp only [sgn]; split_ifs <;> norm_num
  have hsgn_mul_cos : sgn * Real.cos θ = |Real.cos θ| := by
    dsimp only [sgn]
    split_ifs with h
    · rw [one_mul, abs_of_nonneg h]
    · push Not at h; rw [neg_one_mul, abs_of_neg h]
  have hsgn_abs : |Real.cos θ| * sgn = Real.cos θ := by
    dsimp only [sgn]
    split_ifs with h
    · rw [mul_one, abs_of_nonneg h]
    · push Not at h; rw [mul_neg_one, abs_of_neg h, neg_neg]
  have hQred_orth : (Matrix.of ![![sgn]] : Matrix (Fin 1) (Fin 1) ℝ)ᵀ * Matrix.of ![![sgn]] = 1 := by
    ext i j
    rw [Matrix.mul_apply, Matrix.one_apply]
    fin_cases i; fin_cases j
    simp
    linarith [hsgn_sq]
  have hGred : reduce stdSplit2 stdSplit2 Q =
      (Matrix.of ![![sgn]] : Matrix (Fin 1) (Fin 1) ℝ) * Matrix.of ![![|Real.cos θ|]] := by
    have hL : reduce stdSplit2 stdSplit2 Q = Matrix.of ![![Real.cos θ]] := by
      unfold reduce
      ext i j
      rw [Matrix.mul_apply]
      simp only [Matrix.mul_apply, Fin.sum_univ_two]
      fin_cases i; fin_cases j
      simp [stdSplit2, Q, rot2]
    rw [hL]
    ext i j
    rw [Matrix.mul_apply]
    fin_cases i; fin_cases j
    simp
    linarith [hsgn_abs]
  have hSred_posDef : (Matrix.of ![![|Real.cos θ|]] : Matrix (Fin 1) (Fin 1) ℝ).PosDef := by
    rw [Matrix.posDef_iff_dotProduct_mulVec]
    refine ⟨?_, ?_⟩
    · ext i j; fin_cases i; fin_cases j; simp
    · intro x hx
      have hx0 : x 0 ≠ 0 := by
        intro h0
        apply hx; ext i; fin_cases i; exact h0
      have habs_pos : 0 < |Real.cos θ| := abs_pos.mpr hcos_ne
      simp only [dotProduct, Matrix.mulVec, Fin.sum_univ_one, Matrix.of_apply,
        Matrix.cons_val_zero, star_trivial]
      have hsq : 0 < (x 0) ^ 2 := sq_pos_of_ne_zero hx0
      nlinarith
  have hPres := B3_1c_RightPolarPreservation stdSplit2 stdSplit2 Q
    (Matrix.of ![![sgn]]) (Matrix.of ![![|Real.cos θ|]])
    hQred_orth hGred hSred_posDef.posSemidef
  have hX_pol : IsCanonicalPolarFactor (doubleProj stdSplit2 stdSplit2 Q) X :=
    hPres.2.2.2.2.2.2.2.2 hSred_posDef
  have hX_null : IsSSTNulled stdSplit2.Uk stdSplit2.Uk X := hPres.1
  have hX_gram : Xᵀ * X = stdSplit2.proj := hPres.2.1
  have hX_explicit : X = Matrix.of ![![0, 0], ![0, sgn]] := by
    unfold X lift
    ext i j
    rw [Matrix.mul_apply]
    simp only [Matrix.mul_apply, Fin.sum_univ_one]
    fin_cases i <;> fin_cases j <;> simp [stdSplit2]
  have hXe1 : vecNorm2 (X.mulVec e1) = 1 := by
    unfold vecNorm2
    rw [hX_explicit]
    have hdot : dotProduct ((Matrix.of ![![0, 0], ![0, sgn]] : Matrix (Fin 2) (Fin 2) ℝ).mulVec e1)
        ((Matrix.of ![![0, 0], ![0, sgn]] : Matrix (Fin 2) (Fin 2) ℝ).mulVec e1) = 1 := by
      simp [e1, dotProduct, Matrix.mulVec, Fin.sum_univ_two]
      linarith [hsgn_sq]
    rw [hdot, Real.sqrt_one]
  have hX_frob : frobNorm (Xᵀ * X - stdSplit2.proj) = 0 := by
    rw [hX_gram, sub_self, (frobNorm_eq_zero _).mpr rfl]
  have hNX_frob : frobNorm (N - X) = 1 - Real.sqrt (1 - s ^ 2) := by
    rw [hN, hX_explicit]
    unfold frobNorm frobNormSq
    rw [frobInner_eq_sum]
    have hsum : (∑ i : Fin 2, ∑ j : Fin 2,
        ((Matrix.of ![![0, 0], ![0, Real.cos θ]] - Matrix.of ![![0, 0], ![0, sgn]] :
          Matrix (Fin 2) (Fin 2) ℝ) i j) *
        ((Matrix.of ![![0, 0], ![0, Real.cos θ]] - Matrix.of ![![0, 0], ![0, sgn]] :
          Matrix (Fin 2) (Fin 2) ℝ) i j)) =
        (1 - Real.sqrt (1 - s ^ 2)) ^ 2 := by
      simp only [Fin.sum_univ_two, Matrix.sub_apply, Matrix.of_apply, Matrix.cons_val_zero,
        Matrix.cons_val_one, sub_self, mul_zero, zero_add]
      rw [← habs_cos]
      have hsq : (Real.cos θ - sgn) * (Real.cos θ - sgn) = (1 - |Real.cos θ|) ^ 2 := by
        calc
          (Real.cos θ - sgn) * (Real.cos θ - sgn)
              = (Real.cos θ) ^ 2 - 2 * (sgn * Real.cos θ) + sgn ^ 2 := by ring
          _ = |Real.cos θ| ^ 2 - 2 * |Real.cos θ| + 1 := by rw [sq_abs, hsgn_mul_cos, hsgn_sq]
          _ = (1 - |Real.cos θ|) ^ 2 := by ring
      exact hsq
    rw [hsum, Real.sqrt_sq (by linarith)]
  exact ⟨rot2_transpose_mul_self θ, rot2_mul_transpose_self θ, hN, hNe1, hsqrt_lt,
    hNTN, hDiffFrob, hs2_pos, hNotPI, hX_pol, hX_null, hXe1, hX_gram, hX_frob,
    hNX_frob, by linarith⟩

/-! ## Part (c): General Block-Diagonal `(2k + d) × (2k + d)` Multi-Angle Spectrum (`THM-B3` T4.1) -/

/-- Standard block split of `ℝ^{k + (k + d)}` into `k` protected axes and `k + d` active axes. -/
def blockSplit (k d : ℕ) : OrthonormalSplit (k + (k + d)) k (k + d) where
  Uk := Matrix.of fun i j => if i.val = j.val then 1 else 0
  Up := Matrix.of fun i j => if i.val = k + j.val then 1 else 0
  Uk_orth := by
    ext i j
    simp only [Matrix.mul_apply, Matrix.transpose_apply, Matrix.of_apply, Matrix.one_apply]
    rw [Finset.sum_eq_single (⟨i.val, by omega⟩ : Fin (k + (k + d)))]
    · by_cases hij : i = j
      · subst hij; simp
      · have hv : i.val ≠ j.val := fun h => hij (Fin.ext h)
        simp [hij, hv]
    · intro x _ hx
      have hne : x.val ≠ i.val := fun h => hx (Fin.ext h)
      simp [hne]
    · intro h; exact absurd (Finset.mem_univ _) h
  Up_orth := by
    ext i j
    simp only [Matrix.mul_apply, Matrix.transpose_apply, Matrix.of_apply, Matrix.one_apply]
    rw [Finset.sum_eq_single (⟨k + i.val, by omega⟩ : Fin (k + (k + d)))]
    · by_cases hij : i = j
      · subst hij; simp
      · have hv : i.val ≠ j.val := fun h => hij (Fin.ext h)
        simp [hij, hv]
    · intro x _ hx
      have hne : x.val ≠ k + i.val := fun h => hx (Fin.ext h)
      simp [hne]
    · intro h; exact absurd (Finset.mem_univ _) h
  Uk_Up_orth := by
    ext i j
    simp only [Matrix.mul_apply, Matrix.transpose_apply, Matrix.of_apply, Matrix.zero_apply]
    refine Finset.sum_eq_zero fun x _ => ?_
    split_ifs with h1 h2
    · omega
    · simp
    · simp
    · simp
  complete := by
    ext i j
    simp only [Matrix.add_apply, Matrix.mul_apply, Matrix.transpose_apply, Matrix.of_apply,
      Matrix.one_apply]
    by_cases hi : i.val < k
    · have h1 : (∑ x : Fin k, (if i.val = x.val then (1 : ℝ) else 0) *
          (if j.val = x.val then 1 else 0)) = if i = j then 1 else 0 := by
        rw [Finset.sum_eq_single (⟨i.val, hi⟩ : Fin k)]
        · by_cases hij : i = j
          · subst hij; simp
          · have hv : j.val ≠ i.val := fun h => hij (Fin.ext h.symm)
            simp [hij, hv]
        · intro x _ hx
          have hne : i.val ≠ x.val := fun h => hx (Fin.ext h.symm)
          simp [hne]
        · intro h; exact absurd (Finset.mem_univ _) h
      have h2 : (∑ x : Fin (k + d), (if i.val = k + x.val then (1 : ℝ) else 0) *
          (if j.val = k + x.val then 1 else 0)) = 0 := by
        refine Finset.sum_eq_zero fun x _ => ?_
        have hne : i.val ≠ k + x.val := by omega
        simp [hne]
      rw [h1, h2, add_zero]
    · have h1 : (∑ x : Fin k, (if i.val = x.val then (1 : ℝ) else 0) *
          (if j.val = x.val then 1 else 0)) = 0 := by
        refine Finset.sum_eq_zero fun x _ => ?_
        have hne : i.val ≠ x.val := by omega
        simp [hne]
      have h2 : (∑ x : Fin (k + d), (if i.val = k + x.val then (1 : ℝ) else 0) *
          (if j.val = k + x.val then 1 else 0)) = if i = j then 1 else 0 := by
        rw [Finset.sum_eq_single (⟨i.val - k, by omega⟩ : Fin (k + d))]
        · have hki : k + (i.val - k) = i.val := by omega
          by_cases hij : i = j
          · subst hij; simp [hki]
          · have hv : j.val ≠ i.val := fun h => hij (Fin.ext h.symm)
            simp only [hki, ↓reduceIte, one_mul, hv, hij]
        · intro x _ hx
          have hne : i.val ≠ k + x.val := by
            intro h; apply hx; ext; dsimp; omega
          simp [hne]
        · intro h; exact absurd (Finset.mem_univ _) h
      rw [h1, h2, zero_add]

/-- Explicit `(k + (k + d)) × (k + (k + d))` block-diagonal orthogonal matrix applying a `2×2`
Givens rotation `rot2 (θ j)` on the pair of axes `(j, k + j)` (`j < k`) and the identity on the
remaining `d` axes `2k + l` (`l < d`). -/
noncomputable def blockRot (k d : ℕ) (θ : Fin k → ℝ) :
    Matrix (Fin (k + (k + d))) (Fin (k + (k + d))) ℝ :=
  Matrix.of fun i j =>
    if hi : i.val < k then
      if j.val = i.val then Real.cos (θ ⟨i.val, hi⟩)
      else if j.val = k + i.val then -Real.sin (θ ⟨i.val, hi⟩)
      else 0
    else if hi2 : i.val < k + k then
      if j.val + k = i.val then Real.sin (θ ⟨i.val - k, by omega⟩)
      else if j.val = i.val then Real.cos (θ ⟨i.val - k, by omega⟩)
      else 0
    else
      if i.val = j.val then 1 else 0

lemma blockRot_transpose_mul_self (k d : ℕ) (θ : Fin k → ℝ) :
    (blockRot k d θ)ᵀ * blockRot k d θ = 1 := by
  ext a b
  simp only [Matrix.mul_apply, Matrix.transpose_apply, Matrix.one_apply]
  by_cases ha : a.val < k
  · -- Only rows `r = a` and `r = k + a` can be nonzero in column `a`
    let r1 : Fin (k + (k + d)) := ⟨a.val, by omega⟩
    let r2 : Fin (k + (k + d)) := ⟨k + a.val, by omega⟩
    have hr12 : r1 ≠ r2 := fun h => by
      have hv := congrArg Fin.val h; dsimp [r1, r2] at hv; omega
    have hzero : ∀ r : Fin (k + (k + d)), r ∉ ({r1, r2} : Finset _) →
        blockRot k d θ r a * blockRot k d θ r b = 0 := by
      intro r hr
      simp only [Finset.mem_insert, Finset.mem_singleton, not_or] at hr
      have h1 : r.val ≠ a.val := fun h => hr.1 (Fin.ext h)
      have h2 : r.val ≠ k + a.val := fun h => hr.2 (Fin.ext h)
      have hza : blockRot k d θ r a = 0 := by
        unfold blockRot; simp only [Matrix.of_apply]
        split_ifs <;> first | rfl | omega
      rw [hza, zero_mul]
    rw [← Finset.sum_subset (Finset.subset_univ ({r1, r2} : Finset _)) (fun r _ hr => hzero r hr)]
    rw [Finset.sum_pair hr12]
    have ha1 : blockRot k d θ r1 a = Real.cos (θ ⟨a.val, ha⟩) := by
      unfold blockRot; simp [r1, ha]
    have ha2 : blockRot k d θ r2 a = Real.sin (θ ⟨a.val, ha⟩) := by
      unfold blockRot
      have hlt1 : ¬ (k + a.val < k) := by omega
      have hlt2 : k + a.val < k + k := by omega
      have hsub : k + a.val - k = a.val := by omega
      have hadd : a.val + k = k + a.val := by omega
      simp [r2, hlt1, hlt2, hadd, hsub]
    rw [ha1, ha2]
    by_cases hab : a = b
    · subst hab
      rw [ha1, ha2]
      simp only [↓reduceIte]
      nlinarith [Real.sin_sq_add_cos_sq (θ ⟨a.val, ha⟩)]
    · simp only [hab, ↓reduceIte]
      by_cases hb : b.val = k + a.val
      · have hb1 : blockRot k d θ r1 b = -Real.sin (θ ⟨a.val, ha⟩) := by
          unfold blockRot; simp only [Matrix.of_apply, r1]
          split_ifs <;> first | rfl | omega
        have hb2 : blockRot k d θ r2 b = Real.cos (θ ⟨a.val, ha⟩) := by
          unfold blockRot; simp only [Matrix.of_apply, r2]
          split_ifs with h1 h2 h3
          · omega
          · omega
          · congr 2; ext; dsimp; omega
          · omega
          · omega
        rw [hb1, hb2]; ring
      · have hb1 : blockRot k d θ r1 b = 0 := by
          unfold blockRot; simp only [Matrix.of_apply, r1]
          have hne : b.val ≠ a.val := fun h => hab (Fin.ext h.symm)
          simp only [ha, ↓reduceDIte, hne, ↓reduceIte, hb]
        have hb2 : blockRot k d θ r2 b = 0 := by
          unfold blockRot; simp only [Matrix.of_apply, r2]
          have hlt1 : ¬ (k + a.val < k) := by omega
          have hlt2 : k + a.val < k + k := by omega
          have hne1 : b.val + k ≠ k + a.val := fun h => hab (Fin.ext (by omega))
          simp only [hlt1, ↓reduceDIte, hlt2, hne1, ↓reduceIte, hb]
        rw [hb1, hb2]; ring
  · by_cases ha2 : a.val < k + k
    · let j0 : Fin k := ⟨a.val - k, by omega⟩
      let r1 : Fin (k + (k + d)) := ⟨a.val - k, by omega⟩
      let r2 : Fin (k + (k + d)) := ⟨a.val, by omega⟩
      have hr12 : r1 ≠ r2 := fun h => by
        have hv := congrArg Fin.val h; dsimp [r1, r2] at hv; omega
      have hzero : ∀ r : Fin (k + (k + d)), r ∉ ({r1, r2} : Finset _) →
          blockRot k d θ r a * blockRot k d θ r b = 0 := by
        intro r hr
        simp only [Finset.mem_insert, Finset.mem_singleton, not_or] at hr
        have h1 : r.val ≠ a.val - k := fun h => hr.1 (Fin.ext h)
        have h2 : r.val ≠ a.val := fun h => hr.2 (Fin.ext h)
        have hza : blockRot k d θ r a = 0 := by
          unfold blockRot; simp only [Matrix.of_apply]
          split_ifs <;> first | rfl | omega
        rw [hza, zero_mul]
      rw [← Finset.sum_subset (Finset.subset_univ ({r1, r2} : Finset _)) (fun r _ hr => hzero r hr)]
      rw [Finset.sum_pair hr12]
      have ha1 : blockRot k d θ r1 a = -Real.sin (θ j0) := by
        unfold blockRot
        have h1 : r1.val < k := by dsimp [r1]; omega
        have h2 : a.val ≠ r1.val := by dsimp [r1]; omega
        have h3 : a.val = k + r1.val := by dsimp [r1]; omega
        simp only [Matrix.of_apply, h1, ↓reduceDIte]
        simp only [h2, ↓reduceIte]
        simp only [h3, ↓reduceIte]
        rfl
      have ha2' : blockRot k d θ r2 a = Real.cos (θ j0) := by
        unfold blockRot
        have h1 : ¬ (r2.val < k) := by dsimp [r2]; omega
        have h2 : r2.val < k + k := by dsimp [r2]; omega
        have h3 : a.val + k ≠ r2.val := by dsimp [r2]; omega
        have h4 : a.val = r2.val := rfl
        simp only [Matrix.of_apply, h1, ↓reduceDIte, h2]
        simp only [h3, ↓reduceIte]
        simp only [h4, ↓reduceIte]
        rfl
      rw [ha1, ha2']
      by_cases hab : a = b
      · subst hab
        rw [ha1, ha2']
        simp only [↓reduceIte]
        nlinarith [Real.sin_sq_add_cos_sq (θ j0)]
      · simp only [hab, ↓reduceIte]
        by_cases hb : b.val = a.val - k
        · have hb1 : blockRot k d θ r1 b = Real.cos (θ j0) := by
            unfold blockRot
            have h1 : r1.val < k := by dsimp [r1]; omega
            have h2 : b.val = r1.val := by dsimp [r1]; exact hb
            simp only [Matrix.of_apply, h1, ↓reduceDIte, h2, ↓reduceIte]
            rfl
          have hb2 : blockRot k d θ r2 b = Real.sin (θ j0) := by
            unfold blockRot
            have h1 : ¬ (r2.val < k) := by dsimp [r2]; omega
            have h2 : r2.val < k + k := by dsimp [r2]; omega
            have h3 : b.val + k = r2.val := by dsimp [r2]; omega
            simp only [Matrix.of_apply, h1, ↓reduceDIte, h2, h3, ↓reduceIte]
            rfl
          rw [hb1, hb2]; ring
        · have hb1 : blockRot k d θ r1 b = 0 := by
            unfold blockRot
            have h1 : r1.val < k := by dsimp [r1]; omega
            have h2 : b.val ≠ r1.val := by dsimp [r1]; exact hb
            have h3 : b.val ≠ k + r1.val := fun h => hab (Fin.ext (by dsimp [r1] at h; omega))
            simp only [Matrix.of_apply, h1, ↓reduceDIte, h2, ↓reduceIte, h3]
          have hb2 : blockRot k d θ r2 b = 0 := by
            unfold blockRot
            have h1 : ¬ (r2.val < k) := by dsimp [r2]; omega
            have h2 : r2.val < k + k := by dsimp [r2]; omega
            have h3 : b.val + k ≠ r2.val := fun h => hb (by dsimp [r2] at h; omega)
            have h4 : b.val ≠ r2.val := fun h => hab (Fin.ext h.symm)
            simp only [Matrix.of_apply, h1, ↓reduceDIte, h2, h3, ↓reduceIte, h4]
          rw [hb1, hb2]; ring
    · -- Untouched axis `a.val ≥ 2k`: only row `r = a` is nonzero
      rw [Finset.sum_eq_single a]
      · have haa : blockRot k d θ a a = 1 := by
          unfold blockRot; simp [ha, ha2]
        by_cases hab : a = b
        · subst hab; rw [haa]; simp
        · have hab0 : blockRot k d θ a b = 0 := by
            unfold blockRot
            have hne : a.val ≠ b.val := fun h => hab (Fin.ext h)
            simp [ha, ha2, hne]
          rw [hab0, mul_zero]; simp [hab]
      · intro r _ hra
        have hza : blockRot k d θ r a = 0 := by
          unfold blockRot; simp only [Matrix.of_apply]
          have hne : r.val ≠ a.val := fun h => hra (Fin.ext h)
          split_ifs <;> first | rfl | omega
        rw [hza, zero_mul]
      · intro h; exact absurd (Finset.mem_univ _) h

/-- **Theorem B3.2c (General Block-Diagonal Multi-Angle Spectral Degradation, `THM-B3` T4.1):**
In dimension `m = k + (k + d)` (`k` protected axes, `k` rotated active axes, `d` untouched axes),
for ANY rotation angles `θ : Fin k → ℝ`, let `Q = blockRot k d θ`, `N = P_U * Q * P_V`:
1. `Q` is an exact orthogonal matrix (`Qᵀ * Q = 1`);
2. `Nᵀ * N` is EXACTLY diagonal with entries `{0^k, 1 - sin²(θ_j) (j < k), 1^d}`:
   - `0` on the `k` protected axes,
   - `1 - sin²(θ_j) = (√(1 - sin²(θ_j)))²` on the `k` coupled active axes (strictly `< 1` whenever
     `sin(θ_j) ≠ 0`!),
   - `1` on the `d` untouched active axes;
3. Exact Frobenius Gram defect of naive post-projection:
   `frobNormSq (Nᵀ * N - P_V) = ∑ j : Fin k, (Real.sin (θ j)) ^ 4`;
4. When `∀ j, Real.cos (θ j) ≠ 0`, `THM-B3`'s reduced polar factor `X` is the exact canonical
   polar factor of `P_U * Q * P_V`, preserves exact unit singular values on ALL `k + d` active
   axes (`Xᵀ * X = P_V`), and has exact zero degradation `frobNormSq (Xᵀ * X - P_V) = 0`. -/
theorem B3_2c_BlockDiagonalSpectralDegradation (k d : ℕ) (θ : Fin k → ℝ) :
    let S := blockSplit k d
    let Q := blockRot k d θ
    let N := doubleProj S S Q
    let diagSpec : Fin (k + (k + d)) → ℝ := fun i =>
      if i.val < k then 0
      else if hi2 : i.val < k + k then 1 - (Real.sin (θ ⟨i.val - k, by omega⟩)) ^ 2
      else 1
    Qᵀ * Q = 1 ∧
    Nᵀ * N = Matrix.diagonal diagSpec ∧
    frobNormSq (Nᵀ * N - S.proj) = ∑ j : Fin k, (Real.sin (θ j)) ^ 4 ∧
    ((∀ j : Fin k, Real.cos (θ j) ≠ 0) →
      ∃ X : Matrix (Fin (k + (k + d))) (Fin (k + (k + d))) ℝ,
        IsCanonicalPolarFactor (doubleProj S S Q) X ∧
        IsSSTNulled S.Uk S.Uk X ∧
        Xᵀ * X = S.proj ∧
        frobNormSq (Xᵀ * X - S.proj) = 0) := by
  intro S Q N diagSpec
  have hQ : Qᵀ * Q = 1 := blockRot_transpose_mul_self k d θ
  have hSproj : S.proj = Matrix.diagonal (fun i : Fin (k + (k + d)) =>
      if i.val < k then (0 : ℝ) else 1) := by
    rw [S.proj_eq_Up_mul_UpT]
    ext i j
    simp only [S, blockSplit, Matrix.mul_apply, Matrix.transpose_apply, Matrix.of_apply,
      Matrix.diagonal_apply]
    by_cases hi : i.val < k
    · simp only [hi, ↓reduceIte]
      have hsum : (∑ x : Fin (k + d), (if i.val = k + x.val then (1 : ℝ) else 0) *
          (if j.val = k + x.val then 1 else 0)) = 0 := by
        refine Finset.sum_eq_zero fun x _ => ?_
        have : i.val ≠ k + x.val := by omega
        simp [this]
      rw [hsum]; split_ifs <;> rfl
    · simp only [hi, ↓reduceIte]
      rw [Finset.sum_eq_single (⟨i.val - k, by omega⟩ : Fin (k + d))]
      · have hki : k + (i.val - k) = i.val := by omega
        by_cases hij : i = j
        · subst hij; simp [hki]
        · have hv : j.val ≠ i.val := fun h => hij (Fin.ext h.symm)
          simp only [hki, ↓reduceIte, one_mul, hv, hij]
      · intro x _ hx
        have hne : i.val ≠ k + x.val := by
          intro h
          apply hx
          ext
          dsimp
          omega
        simp [hne]
      · intro h; exact absurd (Finset.mem_univ _) h
  have hN_apply : ∀ i j : Fin (k + (k + d)),
      N i j = if i.val < k ∨ j.val < k then 0 else Q i j := by
    intro i j
    unfold N doubleProj
    rw [hSproj, Matrix.mul_diagonal, Matrix.diagonal_mul]
    by_cases hi : i.val < k
    · simp [hi]
    · by_cases hj : j.val < k
      · simp [hi, hj]
      · simp [hi, hj]
  have hN_diag : N = Matrix.diagonal (fun i : Fin (k + (k + d)) =>
      if i.val < k then (0 : ℝ)
      else if hi2 : i.val < k + k then Real.cos (θ ⟨i.val - k, by omega⟩)
      else 1) := by
    ext i j
    rw [hN_apply, Matrix.diagonal_apply]
    by_cases hi : i.val < k
    · simp only [hi, true_or, ↓reduceIte]; split_ifs <;> rfl
    · by_cases hj : j.val < k
      · have hne : i ≠ j := fun h => hi (h ▸ hj)
        simp [hi, hj, hne]
      · simp only [hi, hj, or_self, ↓reduceIte]
        unfold Q blockRot; simp only [Matrix.of_apply, hi, ↓reduceDIte]
        by_cases hi2 : i.val < k + k
        · have hne_add : j.val + k ≠ i.val := by omega
          by_cases hij : i = j
          · subst hij
            have hk_ne : k ≠ 0 := by omega
            simp [hi2, hk_ne]
          · have hne : j.val ≠ i.val := fun h => hij (Fin.ext h.symm)
            simp [hi2, hne_add, hne, hij]
        · by_cases hij : i = j
          · subst hij; simp [hi2]
          · have hne : i.val ≠ j.val := fun h => hij (Fin.ext h)
            simp [hi2, hne, hij]
  have hNTN : Nᵀ * N = Matrix.diagonal diagSpec := by
    rw [hN_diag, Matrix.diagonal_transpose, Matrix.diagonal_mul_diagonal]
    congr 1
    ext i
    dsimp only [diagSpec]
    by_cases hi : i.val < k
    · simp [hi]
    · by_cases hi2 : i.val < k + k
      · simp only [hi, hi2, ↓reduceIte, ↓reduceDIte]
        nlinarith [Real.sin_sq_add_cos_sq (θ ⟨i.val - k, by omega⟩)]
      · simp [hi, hi2]
  have hFrob : frobNormSq (Nᵀ * N - S.proj) = ∑ j : Fin k, (Real.sin (θ j)) ^ 4 := by
    rw [hNTN, hSproj]
    have hSub : Matrix.diagonal diagSpec -
        Matrix.diagonal (fun i : Fin (k + (k + d)) => if i.val < k then (0 : ℝ) else 1) =
        Matrix.diagonal (fun i : Fin (k + (k + d)) =>
          if i.val < k then 0
          else if hi2 : i.val < k + k then -(Real.sin (θ ⟨i.val - k, by omega⟩)) ^ 2
          else 0) := by
      ext i j
      simp only [Matrix.sub_apply, Matrix.diagonal_apply]
      by_cases hij : i = j
      · subst hij
        simp only [↓reduceIte, diagSpec]
        by_cases hi : i.val < k
        · simp [hi]
        · by_cases hi2 : i.val < k + k
          · simp only [hi, hi2, ↓reduceIte, ↓reduceDIte]; ring
          · simp [hi, hi2]
      · simp [hij]
    rw [hSub, frobNormSq_eq_sum]
    have hdiagSum : ∀ (f : Fin (k + (k + d)) → ℝ),
        (∑ i : Fin (k + (k + d)), ∑ j : Fin (k + (k + d)), (Matrix.diagonal f i j) ^ 2) =
        ∑ i : Fin (k + (k + d)), (f i) ^ 2 := by
      intro f
      refine Finset.sum_congr rfl fun i _ => ?_
      rw [Finset.sum_eq_single i]
      · simp
      · intro j _ hji; simp [Ne.symm hji]
      · intro h; exact absurd (Finset.mem_univ _) h
    rw [hdiagSum]
    -- Split `Fin (k + (k + d))` into first `k` zeros, middle `k` rotated terms, and last `d` zeros
    rw [Fin.sum_univ_add]
    have hfirst : (∑ i : Fin k,
        (if (Fin.castAdd (k + d) i).val < k then (0 : ℝ)
         else if hi2 : (Fin.castAdd (k + d) i).val < k + k then
           -(Real.sin (θ ⟨(Fin.castAdd (k + d) i).val - k, by omega⟩)) ^ 2
         else 0) ^ 2) = 0 := by
      refine Finset.sum_eq_zero fun i _ => ?_
      simp [i.isLt]
    rw [hfirst, zero_add, Fin.sum_univ_add]
    have hlast : (∑ i : Fin d,
        (if (Fin.natAdd k (Fin.natAdd k i)).val < k then (0 : ℝ)
         else if hi2 : (Fin.natAdd k (Fin.natAdd k i)).val < k + k then
           -(Real.sin (θ ⟨(Fin.natAdd k (Fin.natAdd k i)).val - k, by omega⟩)) ^ 2
         else 0) ^ 2) = 0 := by
      refine Finset.sum_eq_zero fun i _ => ?_
      have h1 : ¬ ((Fin.natAdd k (Fin.natAdd k i)).val < k) := by simp
      have h2 : ¬ ((Fin.natAdd k (Fin.natAdd k i)).val < k + k) := by simp
      simp only [h1, ↓reduceIte, h2, ↓reduceDIte, ne_eq, OfNat.ofNat_ne_zero, not_false_eq_true,
        zero_pow]
    rw [hlast, add_zero]
    refine Finset.sum_congr rfl fun j _ => ?_
    have h1 : ¬ ((Fin.natAdd k (Fin.castAdd d j)).val < k) := by simp
    have h2 : (Fin.natAdd k (Fin.castAdd d j)).val < k + k := by simp [j.isLt]
    simp only [h1, ↓reduceIte, h2, ↓reduceDIte]
    have hidx : (⟨(Fin.natAdd k (Fin.castAdd d j)).val - k, by omega⟩ : Fin k) = j := by
      ext; simp
    rw [hidx]
    ring
  refine ⟨hQ, hNTN, hFrob, ?_⟩
  intro hcos
  -- Construct reduced polar factor `Q_red` (diagonal signs) and `S_red` (diagonal `|cos|` and `1`)
  let qDiag : Fin (k + d) → ℝ := fun r =>
    if hr : r.val < k then (if 0 ≤ Real.cos (θ ⟨r.val, hr⟩) then 1 else -1) else 1
  let sDiag : Fin (k + d) → ℝ := fun r =>
    if hr : r.val < k then |Real.cos (θ ⟨r.val, hr⟩)| else 1
  let Q_red : Matrix (Fin (k + d)) (Fin (k + d)) ℝ := Matrix.diagonal qDiag
  let S_red : Matrix (Fin (k + d)) (Fin (k + d)) ℝ := Matrix.diagonal sDiag
  have hQred_orth : Q_redᵀ * Q_red = 1 := by
    rw [Matrix.diagonal_transpose, Matrix.diagonal_mul_diagonal]
    ext i j
    simp only [Matrix.diagonal_apply, Matrix.one_apply]
    by_cases hij : i = j
    · subst hij; simp only [↓reduceIte, qDiag]
      split_ifs <;> norm_num
    · simp [hij]
  have hGred : reduce S S Q = Q_red * S_red := by
    have hL : lift S S (reduce S S Q) = lift S S (Q_red * S_red) := by
      rw [← doubleProj_eq_lift_reduce]
      change N = lift S S (Q_red * S_red)
      rw [hN_diag]
      ext i j
      simp only [lift, S, blockSplit, Q_red, S_red, Matrix.diagonal_mul_diagonal,
        Matrix.mul_apply, Matrix.transpose_apply, Matrix.of_apply, Matrix.diagonal_apply]
      by_cases hi : i.val < k
      · simp only [hi, ↓reduceIte]
        have hsum : (∑ x : Fin (k + d),
            (∑ y : Fin (k + d), (if i.val = k + y.val then (1 : ℝ) else 0) *
              (if y = x then qDiag y * sDiag y else 0)) *
            (if j.val = k + x.val then 1 else 0)) = 0 := by
          refine Finset.sum_eq_zero fun x _ => ?_
          have h0 : (∑ y : Fin (k + d), (if i.val = k + y.val then (1 : ℝ) else 0) *
              (if y = x then qDiag y * sDiag y else 0)) = 0 := by
            refine Finset.sum_eq_zero fun y _ => ?_
            have : i.val ≠ k + y.val := by omega
            simp [this]
          rw [h0, zero_mul]
        rw [hsum]; split_ifs <;> rfl
      · let ri : Fin (k + d) := ⟨i.val - k, by omega⟩
        have hki : k + ri.val = i.val := by dsimp [ri]; omega
        rw [Finset.sum_eq_single ri]
        · rw [Finset.sum_eq_single ri]
          · simp only [hki, ↓reduceIte, one_mul]
            by_cases hij : i = j
            · subst hij
              simp only [↓reduceIte, mul_one, hi, qDiag, sDiag]
              by_cases hi2 : i.val < k + k
              · have hri : ri.val < k := by dsimp [ri]; omega
                simp only [hi2, hri, ↓reduceDIte]
                split_ifs with hc
                · rw [one_mul, abs_of_nonneg hc]
                · push Not at hc; rw [neg_one_mul, abs_of_neg hc, neg_neg]
              · have hri : ¬ (ri.val < k) := by dsimp [ri]; omega
                simp [hi2, hri]
            · have hv : j.val ≠ i.val := fun h => hij (Fin.ext h.symm)
              simp only [↓reduceIte, hv, hij, mul_zero]
          · intro y _ hy
            have : i.val ≠ k + y.val := fun h => hy (Fin.ext (by dsimp [ri]; omega))
            simp [this]
          · intro h; exact absurd (Finset.mem_univ _) h
        · intro x _ hx
          have h0 : (∑ y : Fin (k + d), (if i.val = k + y.val then (1 : ℝ) else 0) *
              (if y = x then qDiag y * sDiag y else 0)) = 0 := by
            refine Finset.sum_eq_zero fun y _ => ?_
            by_cases hyx : y = x
            · subst hyx
              have : i.val ≠ k + y.val := fun h => hx (Fin.ext (by dsimp [ri]; omega))
              simp [this]
            · simp [hyx]
          rw [h0, zero_mul]
        · intro h; exact absurd (Finset.mem_univ _) h
    exact lift_injective S S hL
  have hSred_posDef : S_red.PosDef := by
    rw [Matrix.posDef_iff_dotProduct_mulVec]
    refine ⟨?_, ?_⟩
    · simp [S_red, Matrix.IsHermitian, Matrix.conjTranspose_eq_transpose_of_trivial]
    · intro x hx
      have hex : ∃ r : Fin (k + d), x r ≠ 0 := by
        by_contra hall; push Not at hall; apply hx; ext r; exact hall r
      rcases hex with ⟨r0, hr0⟩
      simp only [S_red, dotProduct, Matrix.mulVec_diagonal, star_trivial]
      have hterm_nonneg : ∀ r : Fin (k + d), 0 ≤ x r * (sDiag r * x r) := by
        intro r
        have hs_pos : 0 < sDiag r := by
          dsimp only [sDiag]
          split_ifs with hr
          · exact abs_pos.mpr (hcos ⟨r.val, hr⟩)
          · norm_num
        nlinarith [sq_nonneg (x r)]
      have hterm_pos : 0 < x r0 * (sDiag r0 * x r0) := by
        have hs_pos : 0 < sDiag r0 := by
          dsimp only [sDiag]
          split_ifs with hr
          · exact abs_pos.mpr (hcos ⟨r0.val, hr⟩)
          · norm_num
        have hsq : 0 < (x r0) ^ 2 := sq_pos_of_ne_zero hr0
        nlinarith
      exact Finset.sum_pos' (fun r _ => hterm_nonneg r) ⟨r0, Finset.mem_univ r0, hterm_pos⟩
  have hPres := B3_1c_RightPolarPreservation S S Q Q_red S_red hQred_orth hGred
    hSred_posDef.posSemidef
  refine ⟨lift S S Q_red, hPres.2.2.2.2.2.2.2.2 hSred_posDef, hPres.1, hPres.2.1, ?_⟩
  rw [hPres.2.1, sub_self]
  exact (frobNormSq_eq_zero _).mpr rfl

end Wave5THMB3
