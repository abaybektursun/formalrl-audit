import Mathlib.Data.Matrix.Basic
import Mathlib.Data.Matrix.Mul
import Mathlib.Data.Fin.VecNotation
import Mathlib.LinearAlgebra.Matrix.Trace
import Mathlib.LinearAlgebra.Matrix.PosDef
import Mathlib.Analysis.Real.Sqrt

/-!
# Wave5THMB3.Core — Shared Foundations for `THM-B3` Double-Sided Null-Space Polar Orthogonalization

Provides:
1. `OrthonormalSplit m k p`: exact orthonormal basis split `[U_k, U_perp]` of `ℝ^m` with
   `U_kᵀ U_k = I_k`, `U_perpᵀ U_perp = I_p`, `U_kᵀ U_perp = 0`, and `U_k U_kᵀ + U_perp U_perpᵀ = I_m`,
   along with the orthogonal complement projector `P_U = I - U_k U_kᵀ = U_perp U_perpᵀ`.
2. Double-sided projection `doubleProj`, reduced-coordinate map `reduce`, and lift `lift`, plus
   the exact SST-nulling predicate `IsSSTNulled`.
3. Frobenius inner product `frobInner`, squared norm `frobNormSq`, norm `frobNorm`, and rank-1
   outer product `outer u v`, with exact invariance under isometric lifting.
4. Odd polynomial matrix calculus (`oddMonomial`, `evalOddPoly`, `quinticStage`) and scalar
   counterparts (`evalScalarOddPoly`, `scalarQuintic`).
-/

open scoped Matrix BigOperators

namespace Wave5THMB3

/-! ## 1. Orthonormal Basis Splits & Complement Projectors -/

/-- An orthonormal complement decomposition `[U_k, U_perp]` of `ℝ^m`. -/
structure OrthonormalSplit (m k p : ℕ) where
  Uk : Matrix (Fin m) (Fin k) ℝ
  Up : Matrix (Fin m) (Fin p) ℝ
  Uk_orth : Ukᵀ * Uk = 1
  Up_orth : Upᵀ * Up = 1
  Uk_Up_orth : Ukᵀ * Up = 0
  complete : Uk * Ukᵀ + Up * Upᵀ = 1

namespace OrthonormalSplit

variable {m k p : ℕ} (S : OrthonormalSplit m k p)

/-- Orthogonal projector onto the complement of `range(U_k)`: `P_U = I - U_k U_kᵀ`. -/
def proj : Matrix (Fin m) (Fin m) ℝ :=
  1 - S.Uk * S.Ukᵀ

lemma Up_Uk_orth : S.Upᵀ * S.Uk = 0 := by
  have h := congrArg Matrix.transpose S.Uk_Up_orth
  simpa [Matrix.transpose_mul, Matrix.transpose_transpose, Matrix.transpose_zero] using h

lemma proj_eq_Up_mul_UpT : S.proj = S.Up * S.Upᵀ := by
  unfold proj
  have hc := S.complete
  exact sub_eq_of_eq_add' hc.symm

lemma proj_transpose : S.projᵀ = S.proj := by
  rw [proj_eq_Up_mul_UpT, Matrix.transpose_mul, Matrix.transpose_transpose]

lemma proj_idempotent : S.proj * S.proj = S.proj := by
  rw [proj_eq_Up_mul_UpT]
  calc
    S.Up * S.Upᵀ * (S.Up * S.Upᵀ)
        = S.Up * (S.Upᵀ * S.Up) * S.Upᵀ := by simp [Matrix.mul_assoc]
    _ = S.Up * (1 : Matrix (Fin p) (Fin p) ℝ) * S.Upᵀ := by rw [S.Up_orth]
    _ = S.Up * S.Upᵀ := by simp

lemma UkT_mul_proj : S.Ukᵀ * S.proj = 0 := by
  rw [proj_eq_Up_mul_UpT, ← Matrix.mul_assoc, S.Uk_Up_orth, Matrix.zero_mul]

lemma proj_mul_Uk : S.proj * S.Uk = 0 := by
  rw [proj_eq_Up_mul_UpT, Matrix.mul_assoc, S.Up_Uk_orth, Matrix.mul_zero]

lemma proj_mul_Up : S.proj * S.Up = S.Up := by
  rw [proj_eq_Up_mul_UpT, Matrix.mul_assoc, S.Up_orth, Matrix.mul_one]

lemma UpT_mul_proj : S.Upᵀ * S.proj = S.Upᵀ := by
  rw [proj_eq_Up_mul_UpT, ← Matrix.mul_assoc, S.Up_orth, Matrix.one_mul]

end OrthonormalSplit

/-! ## 2. Double-Sided Projection, Reduced Coordinates, Lifting, and SST Nulling -/

/-- Double-sided null-space projection `P_U * G * P_V`. -/
def doubleProj {m n k l p q : ℕ}
    (SU : OrthonormalSplit m k p) (SV : OrthonormalSplit n l q)
    (G : Matrix (Fin m) (Fin n) ℝ) : Matrix (Fin m) (Fin n) ℝ :=
  SU.proj * G * SV.proj

/-- Reduced-coordinate map `H = U_perpᵀ * G * V_perp`. -/
def reduce {m n k l p q : ℕ}
    (SU : OrthonormalSplit m k p) (SV : OrthonormalSplit n l q)
    (G : Matrix (Fin m) (Fin n) ℝ) : Matrix (Fin p) (Fin q) ℝ :=
  SU.Upᵀ * G * SV.Up

/-- Isometric lift from reduced coordinates back to ambient space: `U_perp * H * V_perpᵀ`. -/
def lift {m n k l p q : ℕ}
    (SU : OrthonormalSplit m k p) (SV : OrthonormalSplit n l q)
    (H : Matrix (Fin p) (Fin q) ℝ) : Matrix (Fin m) (Fin n) ℝ :=
  SU.Up * H * SV.Upᵀ

/-- Exact double-sided SST null-space invariance predicate: `U_kᵀ * X = 0` and `X * V_k = 0`. -/
def IsSSTNulled {m n k l : ℕ}
    (Uk : Matrix (Fin m) (Fin k) ℝ) (Vk : Matrix (Fin n) (Fin l) ℝ)
    (X : Matrix (Fin m) (Fin n) ℝ) : Prop :=
  Ukᵀ * X = 0 ∧ X * Vk = 0

lemma doubleProj_eq_lift_reduce {m n k l p q : ℕ}
    (SU : OrthonormalSplit m k p) (SV : OrthonormalSplit n l q)
    (G : Matrix (Fin m) (Fin n) ℝ) :
    doubleProj SU SV G = lift SU SV (reduce SU SV G) := by
  unfold doubleProj lift reduce
  rw [SU.proj_eq_Up_mul_UpT, SV.proj_eq_Up_mul_UpT]
  simp only [Matrix.mul_assoc]

lemma reduce_lift {m n k l p q : ℕ}
    (SU : OrthonormalSplit m k p) (SV : OrthonormalSplit n l q)
    (H : Matrix (Fin p) (Fin q) ℝ) :
    reduce SU SV (lift SU SV H) = H := by
  unfold reduce lift
  calc
    SU.Upᵀ * (SU.Up * H * SV.Upᵀ) * SV.Up
        = (SU.Upᵀ * SU.Up) * H * (SV.Upᵀ * SV.Up) := by simp [Matrix.mul_assoc]
    _ = (1 : Matrix (Fin p) (Fin p) ℝ) * H * (1 : Matrix (Fin q) (Fin q) ℝ) := by
          rw [SU.Up_orth, SV.Up_orth]
    _ = H := by simp

lemma lift_injective {m n k l p q : ℕ}
    (SU : OrthonormalSplit m k p) (SV : OrthonormalSplit n l q)
    {H₁ H₂ : Matrix (Fin p) (Fin q) ℝ}
    (h : lift SU SV H₁ = lift SU SV H₂) : H₁ = H₂ := by
  have h' := congrArg (reduce SU SV) h
  simpa [reduce_lift] using h'

lemma lift_isSSTNulled {m n k l p q : ℕ}
    (SU : OrthonormalSplit m k p) (SV : OrthonormalSplit n l q)
    (H : Matrix (Fin p) (Fin q) ℝ) :
    IsSSTNulled SU.Uk SV.Uk (lift SU SV H) := by
  constructor
  · unfold lift
    calc
      SU.Ukᵀ * (SU.Up * H * SV.Upᵀ) = (SU.Ukᵀ * SU.Up) * H * SV.Upᵀ := by simp [Matrix.mul_assoc]
      _ = (0 : Matrix (Fin k) (Fin p) ℝ) * H * SV.Upᵀ := by rw [SU.Uk_Up_orth]
      _ = 0 := by simp
  · unfold lift
    calc
      (SU.Up * H * SV.Upᵀ) * SV.Uk = SU.Up * H * (SV.Upᵀ * SV.Uk) := by simp [Matrix.mul_assoc]
      _ = SU.Up * H * (0 : Matrix (Fin q) (Fin l) ℝ) := by rw [SV.Up_Uk_orth]
      _ = 0 := by simp

lemma doubleProj_lift {m n k l p q : ℕ}
    (SU : OrthonormalSplit m k p) (SV : OrthonormalSplit n l q)
    (H : Matrix (Fin p) (Fin q) ℝ) :
    doubleProj SU SV (lift SU SV H) = lift SU SV H := by
  rw [doubleProj_eq_lift_reduce, reduce_lift]

lemma isSSTNulled_iff_doubleProj {m n k l p q : ℕ}
    (SU : OrthonormalSplit m k p) (SV : OrthonormalSplit n l q)
    (X : Matrix (Fin m) (Fin n) ℝ) :
    IsSSTNulled SU.Uk SV.Uk X ↔ doubleProj SU SV X = X := by
  constructor
  · rintro ⟨hL, hR⟩
    unfold doubleProj OrthonormalSplit.proj
    calc
      (1 - SU.Uk * SU.Ukᵀ) * X * (1 - SV.Uk * SV.Ukᵀ)
          = (X - SU.Uk * (SU.Ukᵀ * X)) * (1 - SV.Uk * SV.Ukᵀ) := by
            simp [Matrix.sub_mul, Matrix.one_mul, Matrix.mul_assoc]
      _ = X * (1 - SV.Uk * SV.Ukᵀ) := by rw [hL]; simp
      _ = X - (X * SV.Uk) * SV.Ukᵀ := by
            simp [Matrix.mul_sub, Matrix.mul_one, Matrix.mul_assoc]
      _ = X := by rw [hR]; simp
  · intro h
    rw [← h, doubleProj_eq_lift_reduce]
    exact lift_isSSTNulled SU SV (reduce SU SV X)

lemma isSSTNulled_iff_exists_lift {m n k l p q : ℕ}
    (SU : OrthonormalSplit m k p) (SV : OrthonormalSplit n l q)
    (X : Matrix (Fin m) (Fin n) ℝ) :
    IsSSTNulled SU.Uk SV.Uk X ↔ ∃ H, X = lift SU SV H := by
  constructor
  · intro h
    refine ⟨reduce SU SV X, ?_⟩
    rw [← doubleProj_eq_lift_reduce]
    exact ((isSSTNulled_iff_doubleProj SU SV X).mp h).symm
  · rintro ⟨H, rfl⟩
    exact lift_isSSTNulled SU SV H

/-! ## 3. Frobenius Inner Product, Norm, and Rank-1 Outer Product -/

/-- Frobenius inner product `⟨A, B⟩_F = tr(Aᵀ B)`. -/
def frobInner {m n : ℕ} (A B : Matrix (Fin m) (Fin n) ℝ) : ℝ :=
  (Aᵀ * B).trace

/-- Squared Frobenius norm `‖A‖_F² = ⟨A, A⟩_F`. -/
def frobNormSq {m n : ℕ} (A : Matrix (Fin m) (Fin n) ℝ) : ℝ :=
  frobInner A A

/-- Frobenius norm `‖A‖_F = √(‖A‖_F²)`. -/
noncomputable def frobNorm {m n : ℕ} (A : Matrix (Fin m) (Fin n) ℝ) : ℝ :=
  Real.sqrt (frobNormSq A)

/-- Rank-1 outer product `u * vᵀ` as an `m × n` matrix. -/
def outer {m n : ℕ} (u : Fin m → ℝ) (v : Fin n → ℝ) : Matrix (Fin m) (Fin n) ℝ :=
  Matrix.of fun i j => u i * v j

lemma frobInner_eq_sum {m n : ℕ} (A B : Matrix (Fin m) (Fin n) ℝ) :
    frobInner A B = ∑ i : Fin m, ∑ j : Fin n, A i j * B i j := by
  unfold frobInner
  simp only [Matrix.trace, Matrix.diag_apply, Matrix.mul_apply, Matrix.transpose_apply]
  rw [Finset.sum_comm]

lemma frobNormSq_eq_sum {m n : ℕ} (A : Matrix (Fin m) (Fin n) ℝ) :
    frobNormSq A = ∑ i : Fin m, ∑ j : Fin n, (A i j) ^ 2 := by
  unfold frobNormSq
  rw [frobInner_eq_sum]
  refine Finset.sum_congr rfl fun i _ => Finset.sum_congr rfl fun j _ => ?_
  ring

lemma frobInner_comm {m n : ℕ} (A B : Matrix (Fin m) (Fin n) ℝ) :
    frobInner A B = frobInner B A := by
  rw [frobInner_eq_sum, frobInner_eq_sum]
  refine Finset.sum_congr rfl fun i _ => Finset.sum_congr rfl fun j _ => mul_comm _ _

lemma frobInner_zero_left {m n : ℕ} (B : Matrix (Fin m) (Fin n) ℝ) :
    frobInner 0 B = 0 := by
  simp [frobInner]

lemma frobInner_zero_right {m n : ℕ} (A : Matrix (Fin m) (Fin n) ℝ) :
    frobInner A 0 = 0 := by
  simp [frobInner]

lemma frobInner_add_left {m n : ℕ} (A₁ A₂ B : Matrix (Fin m) (Fin n) ℝ) :
    frobInner (A₁ + A₂) B = frobInner A₁ B + frobInner A₂ B := by
  simp [frobInner, Matrix.transpose_add, Matrix.add_mul, Matrix.trace_add]

lemma frobInner_add_right {m n : ℕ} (A B₁ B₂ : Matrix (Fin m) (Fin n) ℝ) :
    frobInner A (B₁ + B₂) = frobInner A B₁ + frobInner A B₂ := by
  simp [frobInner, Matrix.mul_add, Matrix.trace_add]

lemma frobInner_sub_left {m n : ℕ} (A₁ A₂ B : Matrix (Fin m) (Fin n) ℝ) :
    frobInner (A₁ - A₂) B = frobInner A₁ B - frobInner A₂ B := by
  simp [frobInner, Matrix.transpose_sub, Matrix.sub_mul, Matrix.trace_sub]

lemma frobInner_sub_right {m n : ℕ} (A B₁ B₂ : Matrix (Fin m) (Fin n) ℝ) :
    frobInner A (B₁ - B₂) = frobInner A B₁ - frobInner A B₂ := by
  simp [frobInner, Matrix.mul_sub, Matrix.trace_sub]

lemma frobInner_smul_left {m n : ℕ} (c : ℝ) (A B : Matrix (Fin m) (Fin n) ℝ) :
    frobInner (c • A) B = c * frobInner A B := by
  simp [frobInner, Matrix.transpose_smul, Matrix.smul_mul, Matrix.trace_smul]

lemma frobInner_smul_right {m n : ℕ} (c : ℝ) (A B : Matrix (Fin m) (Fin n) ℝ) :
    frobInner A (c • B) = c * frobInner A B := by
  simp [frobInner, Matrix.mul_smul, Matrix.trace_smul]

lemma frobNormSq_nonneg {m n : ℕ} (A : Matrix (Fin m) (Fin n) ℝ) :
    0 ≤ frobNormSq A := by
  rw [frobNormSq_eq_sum]
  exact Finset.sum_nonneg fun i _ => Finset.sum_nonneg fun j _ => sq_nonneg _

lemma frobNormSq_eq_zero {m n : ℕ} (A : Matrix (Fin m) (Fin n) ℝ) :
    frobNormSq A = 0 ↔ A = 0 := by
  constructor
  · intro h
    rw [frobNormSq_eq_sum] at h
    have hi : ∀ i ∈ (Finset.univ : Finset (Fin m)), ∑ j : Fin n, (A i j) ^ 2 = 0 :=
      (Finset.sum_eq_zero_iff_of_nonneg (fun i _ =>
        Finset.sum_nonneg fun j _ => sq_nonneg _)).mp h
    ext i j
    have hj := (Finset.sum_eq_zero_iff_of_nonneg (fun j _ => sq_nonneg (A i j))).mp
      (hi i (Finset.mem_univ i)) j (Finset.mem_univ j)
    simpa using sq_eq_zero_iff.mp hj
  · rintro rfl
    simp [frobNormSq, frobInner]

lemma frobNorm_nonneg {m n : ℕ} (A : Matrix (Fin m) (Fin n) ℝ) :
    0 ≤ frobNorm A :=
  Real.sqrt_nonneg _

lemma frobNorm_sq {m n : ℕ} (A : Matrix (Fin m) (Fin n) ℝ) :
    (frobNorm A) ^ 2 = frobNormSq A :=
  Real.sq_sqrt (frobNormSq_nonneg A)

lemma frobNorm_eq_zero {m n : ℕ} (A : Matrix (Fin m) (Fin n) ℝ) :
    frobNorm A = 0 ↔ A = 0 := by
  rw [frobNorm, Real.sqrt_eq_zero (frobNormSq_nonneg A), frobNormSq_eq_zero]

lemma frobNormSq_add {m n : ℕ} (A B : Matrix (Fin m) (Fin n) ℝ) :
    frobNormSq (A + B) = frobNormSq A + 2 * frobInner A B + frobNormSq B := by
  unfold frobNormSq
  rw [frobInner_add_left, frobInner_add_right, frobInner_add_right, frobInner_comm B A]
  ring

lemma frobNormSq_sub {m n : ℕ} (A B : Matrix (Fin m) (Fin n) ℝ) :
    frobNormSq (A - B) = frobNormSq A - 2 * frobInner A B + frobNormSq B := by
  unfold frobNormSq
  rw [frobInner_sub_left, frobInner_sub_right, frobInner_sub_right, frobInner_comm B A]
  ring

lemma frobNormSq_smul {m n : ℕ} (c : ℝ) (A : Matrix (Fin m) (Fin n) ℝ) :
    frobNormSq (c • A) = c ^ 2 * frobNormSq A := by
  unfold frobNormSq
  rw [frobInner_smul_left, frobInner_smul_right]
  ring

lemma frobInner_mul_left_transpose {m n r : ℕ}
    (C : Matrix (Fin r) (Fin m) ℝ) (A : Matrix (Fin m) (Fin n) ℝ) (B : Matrix (Fin r) (Fin n) ℝ) :
    frobInner (C * A) B = frobInner A (Cᵀ * B) := by
  simp [frobInner, Matrix.transpose_mul, Matrix.mul_assoc]

lemma frobInner_mul_right_transpose {m n r : ℕ}
    (A : Matrix (Fin m) (Fin r) ℝ) (D : Matrix (Fin r) (Fin n) ℝ) (B : Matrix (Fin m) (Fin n) ℝ) :
    frobInner (A * D) B = frobInner A (B * Dᵀ) := by
  unfold frobInner
  calc
    ((A * D)ᵀ * B).trace = (Dᵀ * (Aᵀ * B)).trace := by
      simp [Matrix.transpose_mul, Matrix.mul_assoc]
    _ = ((Aᵀ * B) * Dᵀ).trace := Matrix.trace_mul_comm _ _
    _ = (Aᵀ * (B * Dᵀ)).trace := by simp [Matrix.mul_assoc]

lemma frobInner_lift_lift {m n k l p q : ℕ}
    (SU : OrthonormalSplit m k p) (SV : OrthonormalSplit n l q)
    (A B : Matrix (Fin p) (Fin q) ℝ) :
    frobInner (lift SU SV A) (lift SU SV B) = frobInner A B := by
  unfold lift frobInner
  calc
    ((SU.Up * A * SV.Upᵀ)ᵀ * (SU.Up * B * SV.Upᵀ)).trace
        = (SV.Up * (Aᵀ * (SU.Upᵀ * SU.Up) * B) * SV.Upᵀ).trace := by
          simp [Matrix.transpose_mul, Matrix.transpose_transpose, Matrix.mul_assoc]
    _ = (SV.Up * (Aᵀ * B) * SV.Upᵀ).trace := by rw [SU.Up_orth]; simp
    _ = (SV.Upᵀ * (SV.Up * (Aᵀ * B))).trace := Matrix.trace_mul_comm _ _
    _ = ((SV.Upᵀ * SV.Up) * (Aᵀ * B)).trace := by simp [Matrix.mul_assoc]
    _ = (Aᵀ * B).trace := by rw [SV.Up_orth]; simp

lemma frobNormSq_lift {m n k l p q : ℕ}
    (SU : OrthonormalSplit m k p) (SV : OrthonormalSplit n l q)
    (A : Matrix (Fin p) (Fin q) ℝ) :
    frobNormSq (lift SU SV A) = frobNormSq A :=
  frobInner_lift_lift SU SV A A

lemma frobInner_with_lift {m n k l p q : ℕ}
    (SU : OrthonormalSplit m k p) (SV : OrthonormalSplit n l q)
    (G : Matrix (Fin m) (Fin n) ℝ) (Z : Matrix (Fin p) (Fin q) ℝ) :
    frobInner G (lift SU SV Z) = frobInner (reduce SU SV G) Z := by
  unfold lift reduce
  rw [frobInner_comm, frobInner_mul_right_transpose, frobInner_mul_left_transpose, frobInner_comm]
  simp [Matrix.transpose_transpose, Matrix.mul_assoc]

@[simp]
lemma outer_apply {m n : ℕ} (u : Fin m → ℝ) (v : Fin n → ℝ) (i : Fin m) (j : Fin n) :
    outer u v i j = u i * v j := rfl

lemma outer_transpose {m n : ℕ} (u : Fin m → ℝ) (v : Fin n → ℝ) :
    (outer u v)ᵀ = outer v u := by
  ext i j
  simp [outer, mul_comm]

lemma outer_add_left {m n : ℕ} (u₁ u₂ : Fin m → ℝ) (v : Fin n → ℝ) :
    outer (u₁ + u₂) v = outer u₁ v + outer u₂ v := by
  ext i j
  simp [outer, add_mul]

lemma outer_add_right {m n : ℕ} (u : Fin m → ℝ) (v₁ v₂ : Fin n → ℝ) :
    outer u (v₁ + v₂) = outer u v₁ + outer u v₂ := by
  ext i j
  simp [outer, mul_add]

lemma outer_smul_left {m n : ℕ} (c : ℝ) (u : Fin m → ℝ) (v : Fin n → ℝ) :
    outer (c • u) v = c • outer u v := by
  ext i j
  simp [outer, mul_assoc]

lemma outer_smul_right {m n : ℕ} (c : ℝ) (u : Fin m → ℝ) (v : Fin n → ℝ) :
    outer u (c • v) = c • outer u v := by
  ext i j
  simp [outer]
  ring

lemma outer_mulVec {m n : ℕ} (u : Fin m → ℝ) (v w : Fin n → ℝ) :
    (outer u v).mulVec w = (dotProduct v w) • u := by
  ext i
  simp [Matrix.mulVec, dotProduct, outer, Finset.mul_sum, mul_left_comm, mul_comm]

lemma mul_outer {m n r : ℕ} (A : Matrix (Fin r) (Fin m) ℝ) (u : Fin m → ℝ) (v : Fin n → ℝ) :
    A * outer u v = outer (A.mulVec u) v := by
  ext i j
  simp [Matrix.mul_apply, Matrix.mulVec, dotProduct, outer, Finset.sum_mul, mul_assoc]

lemma outer_mul {m n r : ℕ} (u : Fin m → ℝ) (v : Fin n → ℝ) (B : Matrix (Fin n) (Fin r) ℝ) :
    outer u v * B = outer u (Bᵀ.mulVec v) := by
  ext i j
  simp [Matrix.mul_apply, Matrix.mulVec, dotProduct, outer, Finset.mul_sum,
    mul_left_comm, mul_comm]

lemma outer_mul_outer {m n r : ℕ} (u₁ : Fin m → ℝ) (v₁ : Fin n → ℝ)
    (u₂ : Fin n → ℝ) (v₂ : Fin r → ℝ) :
    outer u₁ v₁ * outer u₂ v₂ = (dotProduct v₁ u₂) • outer u₁ v₂ := by
  ext i j
  simp only [Matrix.mul_apply, outer_apply, Matrix.smul_apply, smul_eq_mul, dotProduct]
  calc
    ∑ k : Fin n, u₁ i * v₁ k * (u₂ k * v₂ j)
        = ∑ k : Fin n, (v₁ k * u₂ k) * (u₁ i * v₂ j) := by
          refine Finset.sum_congr rfl fun k _ => ?_; ring
    _ = (∑ k : Fin n, v₁ k * u₂ k) * (u₁ i * v₂ j) := (Finset.sum_mul _ _ _).symm

lemma frobInner_outer_right {m n : ℕ} (A : Matrix (Fin m) (Fin n) ℝ)
    (u : Fin m → ℝ) (v : Fin n → ℝ) :
    frobInner A (outer u v) = dotProduct u (A.mulVec v) := by
  rw [frobInner_eq_sum]
  simp only [outer_apply, dotProduct, Matrix.mulVec]
  refine Finset.sum_congr rfl fun i _ => ?_
  rw [Finset.mul_sum]
  refine Finset.sum_congr rfl fun j _ => ?_
  ring

lemma frobInner_outer_outer {m n : ℕ} (u₁ u₂ : Fin m → ℝ) (v₁ v₂ : Fin n → ℝ) :
    frobInner (outer u₁ v₁) (outer u₂ v₂) = dotProduct u₁ u₂ * dotProduct v₁ v₂ := by
  rw [frobInner_eq_sum]
  simp only [outer_apply, dotProduct]
  rw [Finset.sum_mul]
  refine Finset.sum_congr rfl fun i _ => ?_
  rw [Finset.mul_sum]
  refine Finset.sum_congr rfl fun j _ => ?_
  ring

lemma frobNormSq_outer {m n : ℕ} (u : Fin m → ℝ) (v : Fin n → ℝ) :
    frobNormSq (outer u v) = dotProduct u u * dotProduct v v :=
  frobInner_outer_outer u u v v

/-! ## 4. Odd Polynomial Matrix Calculus -/

/-- Odd matrix monomial `M * (Mᵀ * M)^j` (degree `2j + 1`). -/
def oddMonomial {m n : ℕ} (j : ℕ) (M : Matrix (Fin m) (Fin n) ℝ) : Matrix (Fin m) (Fin n) ℝ :=
  M * (Mᵀ * M) ^ j

lemma oddMonomial_eq_left {m n : ℕ} (j : ℕ) (M : Matrix (Fin m) (Fin n) ℝ) :
    oddMonomial j M = (M * Mᵀ) ^ j * M := by
  unfold oddMonomial
  induction j with
  | zero => simp
  | succ j ih =>
    rw [pow_succ, ← Matrix.mul_assoc, ih, pow_succ]
    simp only [Matrix.mul_assoc]

/-- Evaluation of an odd polynomial `p(x) = ∑ c_j x^{2j+1}` on a rectangular matrix `M`. -/
def evalOddPoly {m n d : ℕ} (c : Fin d → ℝ) (M : Matrix (Fin m) (Fin n) ℝ) :
    Matrix (Fin m) (Fin n) ℝ :=
  ∑ j : Fin d, c j • oddMonomial j.val M

/-- Standard Muon / Newton–Schulz quintic stage `(a I + b X Xᵀ + c (X Xᵀ)²) X`. -/
def quinticStage {m n : ℕ} (a b c : ℝ) (X : Matrix (Fin m) (Fin n) ℝ) :
    Matrix (Fin m) (Fin n) ℝ :=
  (a • (1 : Matrix (Fin m) (Fin m) ℝ) + b • (X * Xᵀ) + c • (X * Xᵀ) ^ 2) * X

lemma quinticStage_eq_evalOddPoly {m n : ℕ} (a b c : ℝ) (X : Matrix (Fin m) (Fin n) ℝ) :
    quinticStage a b c X = evalOddPoly ![a, b, c] X := by
  unfold quinticStage evalOddPoly
  rw [Fin.sum_univ_three]
  simp only [Matrix.cons_val_zero, Matrix.cons_val_one, Matrix.cons_val_two, Matrix.tail_cons,
    Matrix.head_cons, Fin.val_zero, Fin.val_one, Fin.val_two]
  rw [oddMonomial_eq_left 0, oddMonomial_eq_left 1, oddMonomial_eq_left 2]
  simp [Matrix.add_mul, Matrix.smul_mul]

/-- Scalar evaluation of an odd polynomial `p(x) = ∑ c_j x^{2j+1}`. -/
def evalScalarOddPoly {d : ℕ} (c : Fin d → ℝ) (x : ℝ) : ℝ :=
  ∑ j : Fin d, c j * x ^ (2 * j.val + 1)

/-- Scalar quintic odd polynomial `p(x) = a x + b x³ + c x⁵`. -/
def scalarQuintic (a b c : ℝ) (x : ℝ) : ℝ :=
  a * x + b * x ^ 3 + c * x ^ 5

lemma scalarQuintic_eq_evalScalarOddPoly (a b c x : ℝ) :
    scalarQuintic a b c x = evalScalarOddPoly ![a, b, c] x := by
  unfold scalarQuintic evalScalarOddPoly
  rw [Fin.sum_univ_three]
  simp

end Wave5THMB3
