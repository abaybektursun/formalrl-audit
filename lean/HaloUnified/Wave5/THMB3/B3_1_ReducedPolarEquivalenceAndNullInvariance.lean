import Mathlib.Analysis.Matrix.Spectrum
import Mathlib.Analysis.Matrix.PosDef
import HaloUnified.Wave5.THMB3.Core

/-!
# B3.1 — Reduced-Coordinate Polar Equivalence, Odd-Polynomial Intertwining & Exact Null Invariance (`THM-B3` T1, T2(1), T5.1–T5.2)

Formalizes the foundational algebraic & spectral core of `THM-B3`:

1. **Projection algebra & reduced-coordinate isomorphism (`B3_1a_*`):**
   For orthonormal bases `[U_k, U_perp]` and `[V_k, V_perp]`, `P_U = I - U_k U_kᵀ` and
   `P_V = I - V_k V_kᵀ` are symmetric, idempotent, annihilate `U_k`/`V_k`, fix `U_perp`/`V_perp`,
   satisfy `P_U * G * P_V = U_perp * (U_perpᵀ * G * V_perp) * V_perpᵀ`, and induce an isometric
   Frobenius isomorphism between reduced matrices `ℝ^{p × q}` and SST-nulled ambient matrices.
2. **Exact odd-polynomial & multi-stage quintic-chain intertwining (`B3_1b_*`):**
   For ANY odd polynomial `p(x) = ∑ c_j x^{2j+1}` and ANY multi-stage Muon / Newton–Schulz quintic
   chain, `p(P_U * G * P_V) = U_perp * p(U_perpᵀ * G * V_perp) * V_perpᵀ` with exact zero
   null-space leakage `U_kᵀ * p(P_U * G * P_V) = 0 ∧ p(P_U * G * P_V) * V_k = 0`.
3. **Exact polar-factor preservation, canonical equivalence & uniqueness (`B3_1c_*`):**
   - Exact PSD square-root uniqueness (`posSemidef_eq_of_sq_eq_sq`);
   - Exact uniqueness of the canonical polar factor `IsCanonicalPolarFactor M Q` for arbitrary-rank
     matrices `M`;
   - Exact preservation of right polar factors (`Q_redᵀ Q_red = I`, `G_red = Q_red S_red`) and
     left polar factors (`Q_red Q_redᵀ = I`, `G_red = S_red Q_red`) under lifting
     `X = U_perp * Q_red * V_perpᵀ`, with exact zero null-space leakage and uniqueness when
     `S_red.PosDef`;
   - Full arbitrary-rank bidirectional equivalence (`THM-B3` Theorem T1):
     `IsCanonicalPolarFactor (P_U * G * P_V) (U_perp * Q_red * V_perpᵀ) ↔ IsCanonicalPolarFactor (U_perpᵀ * G * V_perp) Q_red`,
     and automatic SST-nulling of EVERY canonical polar factor of `P_U * G * P_V`.
-/

open scoped Matrix BigOperators

namespace Wave5THMB3

/-! ## Part (a): Exact Projection Algebra & Reduced-Coordinate Isomorphism -/

/-- **Theorem B3.1a (Exact Projection Algebra & Double-Sided Reduction):**
Unbundled matrix form of exact idempotence, symmetry, orthogonality, and double-sided
factorization `P_U * G * P_V = U_perp * (U_perpᵀ * G * V_perp) * V_perpᵀ`. -/
theorem B3_1a_ProjectionAlgebra
    {m n k l p q : ℕ}
    (Uk : Matrix (Fin m) (Fin k) ℝ) (Up : Matrix (Fin m) (Fin p) ℝ)
    (Vk : Matrix (Fin n) (Fin l) ℝ) (Vp : Matrix (Fin n) (Fin q) ℝ)
    (hUk : Ukᵀ * Uk = 1) (hUp : Upᵀ * Up = 1)
    (hUorth : Ukᵀ * Up = 0) (hUcomp : Uk * Ukᵀ + Up * Upᵀ = 1)
    (hVk : Vkᵀ * Vk = 1) (hVp : Vpᵀ * Vp = 1)
    (hVorth : Vkᵀ * Vp = 0) (hVcomp : Vk * Vkᵀ + Vp * Vpᵀ = 1)
    (G : Matrix (Fin m) (Fin n) ℝ) :
    let PU : Matrix (Fin m) (Fin m) ℝ := 1 - Uk * Ukᵀ
    let PV : Matrix (Fin n) (Fin n) ℝ := 1 - Vk * Vkᵀ
    PUᵀ = PU ∧
    PU * PU = PU ∧
    PVᵀ = PV ∧
    PV * PV = PV ∧
    Ukᵀ * PU = 0 ∧
    PU * Up = Up ∧
    PV * Vk = 0 ∧
    Vpᵀ * PV = Vpᵀ ∧
    PU * G * PV = Up * (Upᵀ * G * Vp) * Vpᵀ := by
  let SU : OrthonormalSplit m k p := ⟨Uk, Up, hUk, hUp, hUorth, hUcomp⟩
  let SV : OrthonormalSplit n l q := ⟨Vk, Vp, hVk, hVp, hVorth, hVcomp⟩
  exact ⟨SU.proj_transpose, SU.proj_idempotent, SV.proj_transpose, SV.proj_idempotent,
    SU.UkT_mul_proj, SU.proj_mul_Up, SV.proj_mul_Uk, SV.UpT_mul_proj,
    doubleProj_eq_lift_reduce SU SV G⟩

/-! ## Part (b): Exact Odd-Polynomial & Quintic-Chain Intertwining -/

lemma lift_transpose_mul_lift {m n k l p q : ℕ}
    (SU : OrthonormalSplit m k p) (SV : OrthonormalSplit n l q)
    (H : Matrix (Fin p) (Fin q) ℝ) :
    (lift SU SV H)ᵀ * lift SU SV H = SV.Up * (Hᵀ * H) * SV.Upᵀ := by
  unfold lift
  calc
    (SU.Up * H * SV.Upᵀ)ᵀ * (SU.Up * H * SV.Upᵀ)
        = SV.Up * Hᵀ * (SU.Upᵀ * SU.Up) * H * SV.Upᵀ := by
          simp [Matrix.transpose_mul, Matrix.transpose_transpose, Matrix.mul_assoc]
    _ = SV.Up * Hᵀ * (1 : Matrix (Fin p) (Fin p) ℝ) * H * SV.Upᵀ := by rw [SU.Up_orth]
    _ = SV.Up * (Hᵀ * H) * SV.Upᵀ := by simp [Matrix.mul_assoc]

lemma lift_mul_lift_transpose {m n k l p q : ℕ}
    (SU : OrthonormalSplit m k p) (SV : OrthonormalSplit n l q)
    (H : Matrix (Fin p) (Fin q) ℝ) :
    lift SU SV H * (lift SU SV H)ᵀ = SU.Up * (H * Hᵀ) * SU.Upᵀ := by
  unfold lift
  calc
    (SU.Up * H * SV.Upᵀ) * (SU.Up * H * SV.Upᵀ)ᵀ
        = SU.Up * H * (SV.Upᵀ * SV.Up) * Hᵀ * SU.Upᵀ := by
          simp [Matrix.transpose_mul, Matrix.transpose_transpose, Matrix.mul_assoc]
    _ = SU.Up * H * (1 : Matrix (Fin q) (Fin q) ℝ) * Hᵀ * SU.Upᵀ := by rw [SV.Up_orth]
    _ = SU.Up * (H * Hᵀ) * SU.Upᵀ := by simp [Matrix.mul_assoc]

lemma oddMonomial_lift {m n k l p q : ℕ}
    (SU : OrthonormalSplit m k p) (SV : OrthonormalSplit n l q)
    (j : ℕ) (H : Matrix (Fin p) (Fin q) ℝ) :
    oddMonomial j (lift SU SV H) = lift SU SV (oddMonomial j H) := by
  induction j with
  | zero =>
    simp [oddMonomial]
  | succ j ih =>
    unfold oddMonomial at ih ⊢
    rw [pow_succ, ← Matrix.mul_assoc, ih, lift_transpose_mul_lift, pow_succ]
    unfold lift
    calc
      SU.Up * (H * (Hᵀ * H) ^ j) * SV.Upᵀ * (SV.Up * (Hᵀ * H) * SV.Upᵀ)
          = SU.Up * (H * (Hᵀ * H) ^ j) * (SV.Upᵀ * SV.Up) * (Hᵀ * H) * SV.Upᵀ := by
            simp [Matrix.mul_assoc]
      _ = SU.Up * (H * (Hᵀ * H) ^ j) * (1 : Matrix (Fin q) (Fin q) ℝ) * (Hᵀ * H) * SV.Upᵀ := by
            rw [SV.Up_orth]
      _ = SU.Up * (H * ((Hᵀ * H) ^ j * (Hᵀ * H))) * SV.Upᵀ := by
            simp [Matrix.mul_assoc]

/-- **Theorem B3.1b (Exact Odd-Monomial Intertwining):**
For every `j : ℕ`, `(P_U G P_V) ((P_U G P_V)ᵀ (P_U G P_V))^j = U_perp * H (Hᵀ H)^j * V_perpᵀ`. -/
theorem oddMonomial_doubleProj {m n k l p q : ℕ}
    (SU : OrthonormalSplit m k p) (SV : OrthonormalSplit n l q)
    (j : ℕ) (G : Matrix (Fin m) (Fin n) ℝ) :
    oddMonomial j (doubleProj SU SV G) = lift SU SV (oddMonomial j (reduce SU SV G)) := by
  rw [doubleProj_eq_lift_reduce, oddMonomial_lift]

lemma lift_sum {m n k l p q : ℕ} {ι : Type*}
    (SU : OrthonormalSplit m k p) (SV : OrthonormalSplit n l q)
    (s : Finset ι) (f : ι → Matrix (Fin p) (Fin q) ℝ) :
    lift SU SV (∑ i ∈ s, f i) = ∑ i ∈ s, lift SU SV (f i) := by
  unfold lift
  rw [Matrix.mul_sum, Matrix.sum_mul]

lemma lift_smul {m n k l p q : ℕ}
    (SU : OrthonormalSplit m k p) (SV : OrthonormalSplit n l q)
    (c : ℝ) (H : Matrix (Fin p) (Fin q) ℝ) :
    lift SU SV (c • H) = c • lift SU SV H := by
  unfold lift
  simp [Matrix.mul_smul, Matrix.smul_mul]

lemma evalOddPoly_lift {m n k l p q d : ℕ}
    (SU : OrthonormalSplit m k p) (SV : OrthonormalSplit n l q)
    (c : Fin d → ℝ) (H : Matrix (Fin p) (Fin q) ℝ) :
    evalOddPoly c (lift SU SV H) = lift SU SV (evalOddPoly c H) := by
  unfold evalOddPoly
  rw [lift_sum]
  refine Finset.sum_congr rfl fun j _ => ?_
  rw [oddMonomial_lift, lift_smul]

/-- **Theorem B3.1b (Exact Odd-Polynomial Intertwining & Null Invariance, `THM-B3` T5.1):**
For ANY odd polynomial `p(x) = ∑ c_j x^{2j+1}`, evaluating `p` on `P_U * G * P_V` equals the lift
of `p` evaluated on `H = U_perpᵀ * G * V_perp`, with exact zero null-space leakage. -/
theorem B3_1b_OddPolyIntertwining {m n k l p q d : ℕ}
    (SU : OrthonormalSplit m k p) (SV : OrthonormalSplit n l q)
    (c : Fin d → ℝ) (G : Matrix (Fin m) (Fin n) ℝ) :
    evalOddPoly c (doubleProj SU SV G) = lift SU SV (evalOddPoly c (reduce SU SV G)) ∧
    IsSSTNulled SU.Uk SV.Uk (evalOddPoly c (doubleProj SU SV G)) := by
  have hEq : evalOddPoly c (doubleProj SU SV G) = lift SU SV (evalOddPoly c (reduce SU SV G)) := by
    rw [doubleProj_eq_lift_reduce, evalOddPoly_lift]
  exact ⟨hEq, by rw [hEq]; exact lift_isSSTNulled SU SV _⟩

/-- Multi-stage Muon / Newton–Schulz quintic chain iteration. -/
def runQuinticChain {m n : ℕ} :
    List (ℝ × ℝ × ℝ) → Matrix (Fin m) (Fin n) ℝ → Matrix (Fin m) (Fin n) ℝ
  | [], X => X
  | (a, b, c) :: rest, X => runQuinticChain rest (quinticStage a b c X)

lemma quinticStage_lift {m n k l p q : ℕ}
    (SU : OrthonormalSplit m k p) (SV : OrthonormalSplit n l q)
    (a b c : ℝ) (H : Matrix (Fin p) (Fin q) ℝ) :
    quinticStage a b c (lift SU SV H) = lift SU SV (quinticStage a b c H) := by
  rw [quinticStage_eq_evalOddPoly, quinticStage_eq_evalOddPoly, evalOddPoly_lift]

/-- **Theorem B3.1b' (Multi-Stage Quintic Chain Intertwining, `THM-B3` Cor T5.2):**
Every stage of ANY quintic polar chain commutes with the reduced-coordinate lift and preserves
exact double-sided SST nulling. -/
theorem B3_1b_QuinticChainIntertwining {m n k l p q : ℕ}
    (SU : OrthonormalSplit m k p) (SV : OrthonormalSplit n l q)
    (stages : List (ℝ × ℝ × ℝ)) (G : Matrix (Fin m) (Fin n) ℝ) :
    runQuinticChain stages (doubleProj SU SV G) =
      lift SU SV (runQuinticChain stages (reduce SU SV G)) ∧
    IsSSTNulled SU.Uk SV.Uk (runQuinticChain stages (doubleProj SU SV G)) := by
  suffices hGen : ∀ (H : Matrix (Fin p) (Fin q) ℝ),
      runQuinticChain stages (lift SU SV H) = lift SU SV (runQuinticChain stages H) by
    have hEq : runQuinticChain stages (doubleProj SU SV G) =
        lift SU SV (runQuinticChain stages (reduce SU SV G)) := by
      rw [doubleProj_eq_lift_reduce, hGen]
    exact ⟨hEq, by rw [hEq]; exact lift_isSSTNulled SU SV _⟩
  induction stages with
  | nil =>
    intro H; rfl
  | cons st rest ih =>
    rcases st with ⟨a, b, c⟩
    intro H
    simp only [runQuinticChain]
    rw [quinticStage_lift, ih]

/-! ## Part (c): Exact PSD Lifting, Square-Root Uniqueness & Polar-Factor Equivalence -/

lemma posSemidef_mul_mul_transpose {m p : ℕ} {S : Matrix (Fin p) (Fin p) ℝ}
    (hS : S.PosSemidef) (U : Matrix (Fin m) (Fin p) ℝ) :
    (U * S * Uᵀ).PosSemidef := by
  simpa [Matrix.conjTranspose_eq_transpose_of_trivial] using hS.mul_mul_conjTranspose_same U

lemma posSemidef_transpose_mul_mul {m p : ℕ} {S : Matrix (Fin m) (Fin m) ℝ}
    (hS : S.PosSemidef) (U : Matrix (Fin m) (Fin p) ℝ) :
    (Uᵀ * S * U).PosSemidef := by
  simpa [Matrix.conjTranspose_eq_transpose_of_trivial] using hS.conjTranspose_mul_mul_same U

lemma posSemidef_of_lift {m p : ℕ} {S : Matrix (Fin p) (Fin p) ℝ}
    {U : Matrix (Fin m) (Fin p) ℝ} (hU : Uᵀ * U = 1)
    (hLift : (U * S * Uᵀ).PosSemidef) : S.PosSemidef := by
  have h := posSemidef_transpose_mul_mul hLift U
  have hEq : Uᵀ * (U * S * Uᵀ) * U = S := by
    calc
      Uᵀ * (U * S * Uᵀ) * U = (Uᵀ * U) * S * (Uᵀ * U) := by simp [Matrix.mul_assoc]
      _ = (1 : Matrix (Fin p) (Fin p) ℝ) * S * (1 : Matrix (Fin p) (Fin p) ℝ) := by rw [hU]
      _ = S := by simp
  rwa [hEq] at h

lemma dotProduct_self_eq_zero_iff {n : ℕ} (v : Fin n → ℝ) :
    dotProduct v v = 0 ↔ v = 0 := by
  constructor
  · intro h
    have hsum : ∑ i : Fin n, (v i) ^ 2 = 0 := by
      simpa [dotProduct, sq] using h
    have hi := (Finset.sum_eq_zero_iff_of_nonneg (fun i _ => sq_nonneg (v i))).mp hsum
    ext i
    exact sq_eq_zero_iff.mp (hi i (Finset.mem_univ i))
  · rintro rfl
    simp [dotProduct]

lemma posSemidef_dotProduct_nonneg {n : ℕ} {A : Matrix (Fin n) (Fin n) ℝ}
    (hA : A.PosSemidef) (x : Fin n → ℝ) :
    0 ≤ dotProduct x (A.mulVec x) := by
  simpa [star_trivial] using hA.dotProduct_mulVec_nonneg x

lemma posDef_dotProduct_pos {n : ℕ} {A : Matrix (Fin n) (Fin n) ℝ}
    (hA : A.PosDef) {x : Fin n → ℝ} (hx : x ≠ 0) :
    0 < dotProduct x (A.mulVec x) := by
  simpa [star_trivial] using hA.dotProduct_mulVec_pos hx

lemma dotProduct_mulVec_left {m n : ℕ} (A : Matrix (Fin m) (Fin n) ℝ)
    (u : Fin n → ℝ) (w : Fin m → ℝ) :
    dotProduct (A.mulVec u) w = dotProduct u (Aᵀ.mulVec w) := by
  calc
    dotProduct (A.mulVec u) w = dotProduct w (A.mulVec u) := dotProduct_comm _ _
    _ = dotProduct (w ᵥ* A) u := Matrix.dotProduct_mulVec w A u
    _ = dotProduct (Aᵀ.mulVec w) u := by rw [Matrix.mulVec_transpose]
    _ = dotProduct u (Aᵀ.mulVec w) := dotProduct_comm _ _

lemma posSemidef_transpose {n : ℕ} {A : Matrix (Fin n) (Fin n) ℝ}
    (hA : A.PosSemidef) : Aᵀ = A := by
  simpa [Matrix.IsHermitian, Matrix.conjTranspose_eq_transpose_of_trivial] using hA.1

/-- Real symmetric PSD square-root uniqueness: if `A, B` are PSD and `A * A = B * B`, then `A = B`.
Proof via the spectral orthonormal eigenbasis of `B`. -/
theorem posSemidef_eq_of_sq_eq_sq {n : ℕ} {A B : Matrix (Fin n) (Fin n) ℝ}
    (hA : A.PosSemidef) (hB : B.PosSemidef) (hSq : A * A = B * B) :
    A = B := by
  have hAT : Aᵀ = A := posSemidef_transpose hA
  have hEig : ∀ (i : Fin n),
      A.mulVec (hB.1.eigenvectorBasis i) = B.mulVec (hB.1.eigenvectorBasis i) := by
    intro i
    set v : Fin n → ℝ := ⇑(hB.1.eigenvectorBasis i)
    set lam : ℝ := hB.1.eigenvalues i
    have hBv : B.mulVec v = lam • v := by
      simpa [v, lam] using hB.1.mulVec_eigenvectorBasis i
    have hLamNonneg : 0 ≤ lam := hB.eigenvalues_nonneg i
    have hA2v : A.mulVec (A.mulVec v) = (lam * lam) • v := by
      rw [Matrix.mulVec_mulVec, hSq, ← Matrix.mulVec_mulVec, hBv, Matrix.mulVec_smul, hBv,
        smul_smul]
    by_cases hlam : lam = 0
    · have hAv0 : dotProduct (A.mulVec v) (A.mulVec v) = 0 := by
        calc
          dotProduct (A.mulVec v) (A.mulVec v)
              = dotProduct v (Aᵀ.mulVec (A.mulVec v)) := dotProduct_mulVec_left A v (A.mulVec v)
          _ = dotProduct v (A.mulVec (A.mulVec v)) := by rw [hAT]
          _ = dotProduct v ((lam * lam) • v) := by rw [hA2v]
          _ = 0 := by simp [hlam]
      have hAv : A.mulVec v = 0 := (dotProduct_self_eq_zero_iff _).mp hAv0
      rw [hAv, hBv, hlam, zero_smul]
    · have hLamPos : 0 < lam := lt_of_le_of_ne hLamNonneg (Ne.symm hlam)
      set w : Fin n → ℝ := A.mulVec v - lam • v
      have hAw : A.mulVec w + lam • w = 0 := by
        calc
          A.mulVec w + lam • w
              = A.mulVec (A.mulVec v) - lam • A.mulVec v + (lam • A.mulVec v - (lam * lam) • v) := by
                simp only [w, Matrix.mulVec_sub, Matrix.mulVec_smul, smul_sub, smul_smul]
          _ = A.mulVec (A.mulVec v) - (lam * lam) • v := by abel
          _ = 0 := sub_eq_zero.mpr hA2v
      have hDotZero : dotProduct w (A.mulVec w) + lam * dotProduct w w = 0 := by
        have h0 : dotProduct w (A.mulVec w + lam • w) = 0 := by rw [hAw, dotProduct_zero]
        simpa [dotProduct_add, dotProduct_smul, smul_eq_mul] using h0
      have hAWnonneg : 0 ≤ dotProduct w (A.mulVec w) := posSemidef_dotProduct_nonneg hA w
      have hWnonneg : 0 ≤ dotProduct w w := by
        simpa [dotProduct, sq] using Finset.sum_nonneg (fun j (_ : j ∈ Finset.univ) => sq_nonneg (w j))
      have hLamW : lam * dotProduct w w = 0 := by linarith [mul_nonneg hLamNonneg hWnonneg]
      have hW0 : dotProduct w w = 0 := (mul_eq_zero.mp hLamW).resolve_left hlam
      have hw : w = 0 := (dotProduct_self_eq_zero_iff w).mp hW0
      rw [hBv]
      exact sub_eq_zero.mp hw
  -- Now extend from the orthonormal eigenbasis of `B` to all vectors `x : Fin n → ℝ`
  apply Matrix.ext_of_mulVec_single
  intro j
  let x : EuclideanSpace ℝ (Fin n) := (WithLp.equiv 2 (Fin n → ℝ)).symm (Pi.single j 1)
  have hx : Pi.single j (1 : ℝ) = ∑ i : Fin n,
      (hB.1.eigenvectorBasis.repr x).ofLp i • ⇑(hB.1.eigenvectorBasis i) := by
    have hrepr := (hB.1.eigenvectorBasis.sum_repr x).symm
    have hfun := congrArg (WithLp.equiv 2 (Fin n → ℝ)) hrepr
    simpa [x, map_sum, map_smul] using hfun
  rw [hx, Matrix.mulVec_sum, Matrix.mulVec_sum]
  refine Finset.sum_congr rfl fun i _ => ?_
  rw [Matrix.mulVec_smul, Matrix.mulVec_smul, hEig i]

/-- **Canonical Polar Factor Predicate (`THM-B3` Lemma 0.2, arbitrary rank):**
`Q` is the canonical polar factor of `M` iff `Q` is a subspace isometry (`Q Qᵀ Q = Q`), both
`M Qᵀ` and `Qᵀ M` are symmetric PSD, `Qᵀ Q` and `Q Qᵀ` fix the row/column spaces of `M`, and
`ker(M) ⊆ ker(Q)`, `ker(Mᵀ) ⊆ ker(Qᵀ)`. -/
def IsCanonicalPolarFactor {m n : ℕ} (M Q : Matrix (Fin m) (Fin n) ℝ) : Prop :=
  Q * Qᵀ * Q = Q ∧
  (M * Qᵀ).PosSemidef ∧
  (Qᵀ * M).PosSemidef ∧
  M * (Qᵀ * Q) = M ∧
  (Q * Qᵀ) * M = M ∧
  (∀ v : Fin n → ℝ, M.mulVec v = 0 → Q.mulVec v = 0) ∧
  (∀ u : Fin m → ℝ, Mᵀ.mulVec u = 0 → Qᵀ.mulVec u = 0)

/-- **Uniqueness of the Canonical Polar Factor (arbitrary rank `M`):**
Any two matrices `Q₁, Q₂` satisfying `IsCanonicalPolarFactor M Q` are identically equal. -/
theorem canonicalPolarFactor_unique {m n : ℕ} {M Q₁ Q₂ : Matrix (Fin m) (Fin n) ℝ}
    (h₁ : IsCanonicalPolarFactor M Q₁) (h₂ : IsCanonicalPolarFactor M Q₂) :
    Q₁ = Q₂ := by
  rcases h₁ with ⟨_, _, hS₁, _, hLM₁, hKer₁, _⟩
  rcases h₂ with ⟨_, _, hS₂, _, hLM₂, hKer₂, _⟩
  set S₁ : Matrix (Fin n) (Fin n) ℝ := Q₁ᵀ * M
  set S₂ : Matrix (Fin n) (Fin n) ℝ := Q₂ᵀ * M
  have hS₁T : S₁ᵀ = S₁ := posSemidef_transpose hS₁
  have hS₂T : S₂ᵀ = S₂ := posSemidef_transpose hS₂
  have hSq₁ : S₁ * S₁ = Mᵀ * M := by
    calc
      S₁ * S₁ = S₁ᵀ * S₁ := by rw [hS₁T]
      _ = (Mᵀ * Q₁) * (Q₁ᵀ * M) := by simp [S₁, Matrix.transpose_mul]
      _ = Mᵀ * ((Q₁ * Q₁ᵀ) * M) := by simp [Matrix.mul_assoc]
      _ = Mᵀ * M := by rw [hLM₁]
  have hSq₂ : S₂ * S₂ = Mᵀ * M := by
    calc
      S₂ * S₂ = S₂ᵀ * S₂ := by rw [hS₂T]
      _ = (Mᵀ * Q₂) * (Q₂ᵀ * M) := by simp [S₂, Matrix.transpose_mul]
      _ = Mᵀ * ((Q₂ * Q₂ᵀ) * M) := by simp [Matrix.mul_assoc]
      _ = Mᵀ * M := by rw [hLM₂]
  have hS : S₁ = S₂ := posSemidef_eq_of_sq_eq_sq hS₁ hS₂ (hSq₁.trans hSq₂.symm)
  have hQ₁S : Q₁ * S₁ = M := by
    calc
      Q₁ * S₁ = (Q₁ * Q₁ᵀ) * M := by simp [S₁, Matrix.mul_assoc]
      _ = M := hLM₁
  have hQ₂S : Q₂ * S₁ = M := by
    rw [hS]
    calc
      Q₂ * S₂ = (Q₂ * Q₂ᵀ) * M := by simp [S₂, Matrix.mul_assoc]
      _ = M := hLM₂
  have hEig : ∀ (i : Fin n),
      Q₁.mulVec (hS₁.1.eigenvectorBasis i) = Q₂.mulVec (hS₁.1.eigenvectorBasis i) := by
    intro i
    set v : Fin n → ℝ := ⇑(hS₁.1.eigenvectorBasis i)
    set lam : ℝ := hS₁.1.eigenvalues i
    have hSv : S₁.mulVec v = lam • v := by
      simpa [v, lam] using hS₁.1.mulVec_eigenvectorBasis i
    by_cases hlam : lam = 0
    · have hMv0 : dotProduct (M.mulVec v) (M.mulVec v) = 0 := by
        calc
          dotProduct (M.mulVec v) (M.mulVec v)
              = dotProduct v (Mᵀ.mulVec (M.mulVec v)) := dotProduct_mulVec_left M v (M.mulVec v)
          _ = dotProduct v ((Mᵀ * M).mulVec v) := by rw [Matrix.mulVec_mulVec]
          _ = dotProduct v ((S₁ * S₁).mulVec v) := by rw [hSq₁]
          _ = dotProduct v (S₁.mulVec (S₁.mulVec v)) := by rw [← Matrix.mulVec_mulVec]
          _ = 0 := by simp [hSv, hlam]
      have hMv : M.mulVec v = 0 := (dotProduct_self_eq_zero_iff _).mp hMv0
      rw [hKer₁ v hMv, hKer₂ v hMv]
    · have hEqLam : lam • Q₁.mulVec v = lam • Q₂.mulVec v := by
        calc
          lam • Q₁.mulVec v = Q₁.mulVec (lam • v) := (Matrix.mulVec_smul _ _ _).symm
          _ = Q₁.mulVec (S₁.mulVec v) := by rw [hSv]
          _ = (Q₁ * S₁).mulVec v := Matrix.mulVec_mulVec _ _ _
          _ = M.mulVec v := by rw [hQ₁S]
          _ = (Q₂ * S₁).mulVec v := by rw [hQ₂S]
          _ = Q₂.mulVec (S₁.mulVec v) := (Matrix.mulVec_mulVec _ _ _).symm
          _ = Q₂.mulVec (lam • v) := by rw [hSv]
          _ = lam • Q₂.mulVec v := Matrix.mulVec_smul _ _ _
      ext idx
      have hidx := congrFun hEqLam idx
      simp only [Pi.smul_apply, smul_eq_mul] at hidx
      exact mul_left_cancel₀ hlam hidx
  apply Matrix.ext_of_mulVec_single
  intro j
  let x : EuclideanSpace ℝ (Fin n) := (WithLp.equiv 2 (Fin n → ℝ)).symm (Pi.single j 1)
  have hx : Pi.single j (1 : ℝ) = ∑ i : Fin n,
      (hS₁.1.eigenvectorBasis.repr x).ofLp i • ⇑(hS₁.1.eigenvectorBasis i) := by
    have hrepr := (hS₁.1.eigenvectorBasis.sum_repr x).symm
    have hfun := congrArg (WithLp.equiv 2 (Fin n → ℝ)) hrepr
    simpa [x, map_sum, map_smul] using hfun
  rw [hx, Matrix.mulVec_sum, Matrix.mulVec_sum]
  refine Finset.sum_congr rfl fun i _ => ?_
  rw [Matrix.mulVec_smul, Matrix.mulVec_smul, hEig i]

/-- Every canonical polar factor of `P_U * G * P_V` automatically satisfies exact double-sided
SST null-space invariance (`U_kᵀ * Q = 0 ∧ Q * V_k = 0`) and equals the lift of its reduction. -/
theorem canonicalPolarFactor_doubleProj_isSSTNulled {m n k l p q : ℕ}
    (SU : OrthonormalSplit m k p) (SV : OrthonormalSplit n l q)
    {G Q : Matrix (Fin m) (Fin n) ℝ}
    (hPol : IsCanonicalPolarFactor (doubleProj SU SV G) Q) :
    IsSSTNulled SU.Uk SV.Uk Q ∧ Q = lift SU SV (reduce SU SV Q) := by
  rcases hPol with ⟨_, _, _, _, _, hKer, hKerT⟩
  have hRight : Q * SV.Uk = 0 := by
    apply Matrix.ext_of_mulVec_single
    intro j
    rw [Matrix.zero_mulVec, ← Matrix.mulVec_mulVec]
    apply hKer
    rw [Matrix.mulVec_mulVec]
    have hM : doubleProj SU SV G * SV.Uk = 0 := by
      unfold doubleProj
      rw [Matrix.mul_assoc, SV.proj_mul_Uk, Matrix.mul_zero]
    rw [hM, Matrix.zero_mulVec]
  have hLeft : SU.Ukᵀ * Q = 0 := by
    have hT : Qᵀ * SU.Uk = 0 := by
      apply Matrix.ext_of_mulVec_single
      intro j
      rw [Matrix.zero_mulVec, ← Matrix.mulVec_mulVec]
      apply hKerT
      rw [Matrix.mulVec_mulVec]
      have hMT : (doubleProj SU SV G)ᵀ * SU.Uk = 0 := by
        unfold doubleProj
        rw [Matrix.transpose_mul, Matrix.transpose_mul, SU.proj_transpose, Matrix.mul_assoc,
          Matrix.mul_assoc, SU.proj_mul_Uk, Matrix.mul_zero, Matrix.mul_zero]
      rw [hMT, Matrix.zero_mulVec]
    have h := congrArg Matrix.transpose hT
    simpa [Matrix.transpose_mul, Matrix.transpose_transpose, Matrix.transpose_zero] using h
  have hNull : IsSSTNulled SU.Uk SV.Uk Q := ⟨hLeft, hRight⟩
  refine ⟨hNull, ?_⟩
  rw [← doubleProj_eq_lift_reduce]
  exact ((isSSTNulled_iff_doubleProj SU SV Q).mp hNull).symm

/-- **Theorem B3.1c (Exact Arbitrary-Rank Canonical Polar Equivalence, `THM-B3` Theorem T1 & T2(1)):**
For EVERY `G : Matrix (Fin m) (Fin n) ℝ` (no rank assumption!) and EVERY `Q_red : Matrix (Fin p) (Fin q) ℝ`,
the lifted matrix `X = U_perp * Q_red * V_perpᵀ` is the canonical polar factor of `P_U * G * P_V`
IF AND ONLY IF `Q_red` is the canonical polar factor of `G_red = U_perpᵀ * G * V_perp`.
Moreover `X` has exact zero null-space leakage `U_kᵀ * X = 0 ∧ X * V_k = 0`. -/
theorem B3_1c_CanonicalPolarEquivalence {m n k l p q : ℕ}
    (SU : OrthonormalSplit m k p) (SV : OrthonormalSplit n l q)
    (G : Matrix (Fin m) (Fin n) ℝ) (Q_red : Matrix (Fin p) (Fin q) ℝ) :
    (IsCanonicalPolarFactor (doubleProj SU SV G) (lift SU SV Q_red) ↔
      IsCanonicalPolarFactor (reduce SU SV G) Q_red) ∧
    IsSSTNulled SU.Uk SV.Uk (lift SU SV Q_red) := by
  refine ⟨?_, lift_isSSTNulled SU SV Q_red⟩
  set H : Matrix (Fin p) (Fin q) ℝ := reduce SU SV G
  have hG : doubleProj SU SV G = lift SU SV H := doubleProj_eq_lift_reduce SU SV G
  set X : Matrix (Fin m) (Fin n) ℝ := lift SU SV Q_red
  have hXXTX : X * Xᵀ * X = lift SU SV (Q_red * Q_redᵀ * Q_red) := by
    have h1 := oddMonomial_lift SU SV 1 Q_red
    simpa [oddMonomial, X, pow_one, Matrix.mul_assoc] using h1
  have hGXT : doubleProj SU SV G * Xᵀ = SU.Up * (H * Q_redᵀ) * SU.Upᵀ := by
    rw [hG]; unfold lift X
    calc
      SU.Up * H * SV.Upᵀ * (SU.Up * Q_red * SV.Upᵀ)ᵀ
          = SU.Up * H * (SV.Upᵀ * SV.Up) * Q_redᵀ * SU.Upᵀ := by
            simp [Matrix.transpose_mul, Matrix.transpose_transpose, Matrix.mul_assoc]
      _ = SU.Up * H * (1 : Matrix (Fin q) (Fin q) ℝ) * Q_redᵀ * SU.Upᵀ := by rw [SV.Up_orth]
      _ = SU.Up * (H * Q_redᵀ) * SU.Upᵀ := by simp [Matrix.mul_assoc]
  have hXTG : Xᵀ * doubleProj SU SV G = SV.Up * (Q_redᵀ * H) * SV.Upᵀ := by
    rw [hG]; unfold lift X
    calc
      (SU.Up * Q_red * SV.Upᵀ)ᵀ * (SU.Up * H * SV.Upᵀ)
          = SV.Up * Q_redᵀ * (SU.Upᵀ * SU.Up) * H * SV.Upᵀ := by
            simp [Matrix.transpose_mul, Matrix.transpose_transpose, Matrix.mul_assoc]
      _ = SV.Up * Q_redᵀ * (1 : Matrix (Fin p) (Fin p) ℝ) * H * SV.Upᵀ := by rw [SU.Up_orth]
      _ = SV.Up * (Q_redᵀ * H) * SV.Upᵀ := by simp [Matrix.mul_assoc]
  have hGXXT : doubleProj SU SV G * (Xᵀ * X) = lift SU SV (H * (Q_redᵀ * Q_red)) := by
    rw [hG, lift_transpose_mul_lift]
    unfold lift
    calc
      SU.Up * H * SV.Upᵀ * (SV.Up * (Q_redᵀ * Q_red) * SV.Upᵀ)
          = SU.Up * H * (SV.Upᵀ * SV.Up) * (Q_redᵀ * Q_red) * SV.Upᵀ := by
            simp [Matrix.mul_assoc]
      _ = SU.Up * H * (1 : Matrix (Fin q) (Fin q) ℝ) * (Q_redᵀ * Q_red) * SV.Upᵀ := by
            rw [SV.Up_orth]
      _ = SU.Up * (H * (Q_redᵀ * Q_red)) * SV.Upᵀ := by simp [Matrix.mul_assoc]
  have hXXTG : (X * Xᵀ) * doubleProj SU SV G = lift SU SV ((Q_red * Q_redᵀ) * H) := by
    rw [hG, lift_mul_lift_transpose]
    unfold lift
    calc
      SU.Up * (Q_red * Q_redᵀ) * SU.Upᵀ * (SU.Up * H * SV.Upᵀ)
          = SU.Up * (Q_red * Q_redᵀ) * (SU.Upᵀ * SU.Up) * H * SV.Upᵀ := by
            simp [Matrix.mul_assoc]
      _ = SU.Up * (Q_red * Q_redᵀ) * (1 : Matrix (Fin p) (Fin p) ℝ) * H * SV.Upᵀ := by
            rw [SU.Up_orth]
      _ = SU.Up * ((Q_red * Q_redᵀ) * H) * SV.Upᵀ := by simp [Matrix.mul_assoc]
  constructor
  · rintro ⟨hPI, hLPSD, hRPSD, hRM, hLM, hKer, hKerT⟩
    refine ⟨?_, ?_, ?_, ?_, ?_, ?_, ?_⟩
    · exact lift_injective SU SV (hXXTX.symm.trans hPI)
    · rw [hGXT] at hLPSD; exact posSemidef_of_lift SU.Up_orth hLPSD
    · rw [hXTG] at hRPSD; exact posSemidef_of_lift SV.Up_orth hRPSD
    · exact lift_injective SU SV (hGXXT.symm.trans (hRM.trans hG))
    · exact lift_injective SU SV (hXXTG.symm.trans (hLM.trans hG))
    · intro v hv
      have hMv : (doubleProj SU SV G).mulVec (SV.Up.mulVec v) = 0 := by
        rw [hG]; unfold lift
        calc
          (SU.Up * H * SV.Upᵀ).mulVec (SV.Up.mulVec v)
              = (SU.Up * H * (SV.Upᵀ * SV.Up)).mulVec v := by simp [Matrix.mulVec_mulVec, Matrix.mul_assoc]
          _ = (SU.Up * H * (1 : Matrix (Fin q) (Fin q) ℝ)).mulVec v := by rw [SV.Up_orth]
          _ = SU.Up.mulVec (H.mulVec v) := by simp [Matrix.mulVec_mulVec]
          _ = 0 := by rw [hv, Matrix.mulVec_zero]
      have hXv : X.mulVec (SV.Up.mulVec v) = 0 := hKer _ hMv
      have hUpQ : SU.Up.mulVec (Q_red.mulVec v) = 0 := by
        calc
          SU.Up.mulVec (Q_red.mulVec v)
              = (SU.Up * Q_red * (1 : Matrix (Fin q) (Fin q) ℝ)).mulVec v := by
                simp [Matrix.mulVec_mulVec]
          _ = (SU.Up * Q_red * (SV.Upᵀ * SV.Up)).mulVec v := by rw [SV.Up_orth]
          _ = X.mulVec (SV.Up.mulVec v) := by simp [X, lift, Matrix.mulVec_mulVec, Matrix.mul_assoc]
          _ = 0 := hXv
      calc
        Q_red.mulVec v = (1 : Matrix (Fin p) (Fin p) ℝ).mulVec (Q_red.mulVec v) := by simp
        _ = (SU.Upᵀ * SU.Up).mulVec (Q_red.mulVec v) := by rw [SU.Up_orth]
        _ = SU.Upᵀ.mulVec (SU.Up.mulVec (Q_red.mulVec v)) := (Matrix.mulVec_mulVec _ _ _).symm
        _ = 0 := by rw [hUpQ, Matrix.mulVec_zero]
    · intro u hu
      have hMTu : (doubleProj SU SV G)ᵀ.mulVec (SU.Up.mulVec u) = 0 := by
        rw [hG]; unfold lift
        calc
          (SU.Up * H * SV.Upᵀ)ᵀ.mulVec (SU.Up.mulVec u)
              = (SV.Up * Hᵀ * (SU.Upᵀ * SU.Up)).mulVec u := by
                simp [Matrix.transpose_mul, Matrix.transpose_transpose, Matrix.mulVec_mulVec, Matrix.mul_assoc]
          _ = (SV.Up * Hᵀ * (1 : Matrix (Fin p) (Fin p) ℝ)).mulVec u := by rw [SU.Up_orth]
          _ = SV.Up.mulVec (Hᵀ.mulVec u) := by simp [Matrix.mulVec_mulVec]
          _ = 0 := by rw [hu, Matrix.mulVec_zero]
      have hXTu : Xᵀ.mulVec (SU.Up.mulVec u) = 0 := hKerT _ hMTu
      have hVpQT : SV.Up.mulVec (Q_redᵀ.mulVec u) = 0 := by
        calc
          SV.Up.mulVec (Q_redᵀ.mulVec u)
              = (SV.Up * Q_redᵀ * (1 : Matrix (Fin p) (Fin p) ℝ)).mulVec u := by
                simp [Matrix.mulVec_mulVec]
          _ = (SV.Up * Q_redᵀ * (SU.Upᵀ * SU.Up)).mulVec u := by rw [SU.Up_orth]
          _ = Xᵀ.mulVec (SU.Up.mulVec u) := by
                simp [X, lift, Matrix.transpose_mul, Matrix.transpose_transpose,
                  Matrix.mulVec_mulVec, Matrix.mul_assoc]
          _ = 0 := hXTu
      calc
        Q_redᵀ.mulVec u = (1 : Matrix (Fin q) (Fin q) ℝ).mulVec (Q_redᵀ.mulVec u) := by simp
        _ = (SV.Upᵀ * SV.Up).mulVec (Q_redᵀ.mulVec u) := by rw [SV.Up_orth]
        _ = SV.Upᵀ.mulVec (SV.Up.mulVec (Q_redᵀ.mulVec u)) := (Matrix.mulVec_mulVec _ _ _).symm
        _ = 0 := by rw [hVpQT, Matrix.mulVec_zero]
  · rintro ⟨hPI, hLPSD, hRPSD, hRM, hLM, hKer, hKerT⟩
    refine ⟨?_, ?_, ?_, ?_, ?_, ?_, ?_⟩
    · rw [hXXTX, hPI]
    · rw [hGXT]; exact posSemidef_mul_mul_transpose hLPSD SU.Up
    · rw [hXTG]; exact posSemidef_mul_mul_transpose hRPSD SV.Up
    · rw [hGXXT, hRM, ← hG]
    · rw [hXXTG, hLM, ← hG]
    · intro v hv
      have hHv : H.mulVec (SV.Upᵀ.mulVec v) = 0 := by
        have h1 : SU.Up.mulVec (H.mulVec (SV.Upᵀ.mulVec v)) = 0 := by
          simpa [hG, lift, Matrix.mulVec_mulVec, Matrix.mul_assoc] using hv
        calc
          H.mulVec (SV.Upᵀ.mulVec v)
              = (1 : Matrix (Fin p) (Fin p) ℝ).mulVec (H.mulVec (SV.Upᵀ.mulVec v)) := by simp
          _ = (SU.Upᵀ * SU.Up).mulVec (H.mulVec (SV.Upᵀ.mulVec v)) := by rw [SU.Up_orth]
          _ = SU.Upᵀ.mulVec (SU.Up.mulVec (H.mulVec (SV.Upᵀ.mulVec v))) :=
              (Matrix.mulVec_mulVec _ _ _).symm
          _ = 0 := by rw [h1, Matrix.mulVec_zero]
      have hQv : Q_red.mulVec (SV.Upᵀ.mulVec v) = 0 := hKer _ hHv
      calc
        X.mulVec v = SU.Up.mulVec (Q_red.mulVec (SV.Upᵀ.mulVec v)) := by
          simp [X, lift, Matrix.mulVec_mulVec, Matrix.mul_assoc]
        _ = 0 := by rw [hQv, Matrix.mulVec_zero]
    · intro u hu
      have hHTu : Hᵀ.mulVec (SU.Upᵀ.mulVec u) = 0 := by
        have h1 : SV.Up.mulVec (Hᵀ.mulVec (SU.Upᵀ.mulVec u)) = 0 := by
          simpa [hG, lift, Matrix.transpose_mul, Matrix.transpose_transpose,
            Matrix.mulVec_mulVec, Matrix.mul_assoc] using hu
        calc
          Hᵀ.mulVec (SU.Upᵀ.mulVec u)
              = (1 : Matrix (Fin q) (Fin q) ℝ).mulVec (Hᵀ.mulVec (SU.Upᵀ.mulVec u)) := by simp
          _ = (SV.Upᵀ * SV.Up).mulVec (Hᵀ.mulVec (SU.Upᵀ.mulVec u)) := by rw [SV.Up_orth]
          _ = SV.Upᵀ.mulVec (SV.Up.mulVec (Hᵀ.mulVec (SU.Upᵀ.mulVec u))) :=
              (Matrix.mulVec_mulVec _ _ _).symm
          _ = 0 := by rw [h1, Matrix.mulVec_zero]
      have hQTu : Q_redᵀ.mulVec (SU.Upᵀ.mulVec u) = 0 := hKerT _ hHTu
      calc
        Xᵀ.mulVec u = SV.Up.mulVec (Q_redᵀ.mulVec (SU.Upᵀ.mulVec u)) := by
          simp [X, lift, Matrix.transpose_mul, Matrix.transpose_transpose,
            Matrix.mulVec_mulVec, Matrix.mul_assoc]
        _ = 0 := by rw [hQTu, Matrix.mulVec_zero]

/-- **Theorem B3.1c (Right Polar-Factor Preservation — Tall/Square `Q_redᵀ * Q_red = 1`):**
If `Q_red` is a right polar factor of `G_red = U_perpᵀ * G * V_perp` (`Q_redᵀ Q_red = 1`,
`G_red = Q_red * S_red` with `S_red.PosSemidef`), then `X = U_perp * Q_red * V_perpᵀ` has:
1. Exact zero null-space leakage `U_kᵀ * X = 0 ∧ X * V_k = 0`;
2. Exact subspace-isometry Gram `Xᵀ * X = P_V` and `X * Xᵀ * X = X`;
3. Exact polar factorization `P_U * G * P_V = X * S_amb` with `S_amb = V_perp * S_red * V_perpᵀ`
   symmetric PSD, nulled on `V_k`, and `S_amb * S_amb = (P_U * G * P_V)ᵀ * (P_U * G * P_V)`;
4. When `S_red.PosDef`, `X` is the UNIQUE canonical polar factor of `P_U * G * P_V`. -/
theorem B3_1c_RightPolarPreservation {m n k l p q : ℕ}
    (SU : OrthonormalSplit m k p) (SV : OrthonormalSplit n l q)
    (G : Matrix (Fin m) (Fin n) ℝ)
    (Q_red : Matrix (Fin p) (Fin q) ℝ) (S_red : Matrix (Fin q) (Fin q) ℝ)
    (hQ : Q_redᵀ * Q_red = 1)
    (hFac : reduce SU SV G = Q_red * S_red)
    (hS : S_red.PosSemidef) :
    let X := lift SU SV Q_red
    let S_amb := SV.Up * S_red * SV.Upᵀ
    IsSSTNulled SU.Uk SV.Uk X ∧
    Xᵀ * X = SV.proj ∧
    X * Xᵀ * X = X ∧
    doubleProj SU SV G = X * S_amb ∧
    S_amb.PosSemidef ∧
    SV.Ukᵀ * S_amb = 0 ∧
    S_amb * SV.Uk = 0 ∧
    S_amb * S_amb = (doubleProj SU SV G)ᵀ * doubleProj SU SV G ∧
    (S_red.PosDef → IsCanonicalPolarFactor (doubleProj SU SV G) X) := by
  intro X S_amb
  have hNull : IsSSTNulled SU.Uk SV.Uk X := lift_isSSTNulled SU SV Q_red
  have hGram : Xᵀ * X = SV.proj := by
    rw [lift_transpose_mul_lift, hQ, Matrix.mul_one, SV.proj_eq_Up_mul_UpT]
  have hPI : X * Xᵀ * X = X := by
    calc
      X * Xᵀ * X = X * (Xᵀ * X) := Matrix.mul_assoc _ _ _
      _ = lift SU SV Q_red * SV.proj := by rw [hGram]
      _ = SU.Up * Q_red * (SV.Upᵀ * SV.proj) := by simp [lift, Matrix.mul_assoc]
      _ = X := by rw [SV.UpT_mul_proj]; rfl
  have hAmbFac : doubleProj SU SV G = X * S_amb := by
    rw [doubleProj_eq_lift_reduce, hFac]
    unfold lift X S_amb
    calc
      SU.Up * (Q_red * S_red) * SV.Upᵀ
          = SU.Up * Q_red * (1 : Matrix (Fin q) (Fin q) ℝ) * S_red * SV.Upᵀ := by
            simp [Matrix.mul_assoc]
      _ = SU.Up * Q_red * (SV.Upᵀ * SV.Up) * S_red * SV.Upᵀ := by rw [SV.Up_orth]
      _ = (SU.Up * Q_red * SV.Upᵀ) * (SV.Up * S_red * SV.Upᵀ) := by simp [Matrix.mul_assoc]
  have hSPSD : S_amb.PosSemidef := posSemidef_mul_mul_transpose hS SV.Up
  have hSL : SV.Ukᵀ * S_amb = 0 := by
    calc
      SV.Ukᵀ * (SV.Up * S_red * SV.Upᵀ) = (SV.Ukᵀ * SV.Up) * S_red * SV.Upᵀ := by
        simp [Matrix.mul_assoc]
      _ = (0 : Matrix (Fin l) (Fin q) ℝ) * S_red * SV.Upᵀ := by rw [SV.Uk_Up_orth]
      _ = 0 := by simp
  have hSR : S_amb * SV.Uk = 0 := by
    calc
      (SV.Up * S_red * SV.Upᵀ) * SV.Uk = SV.Up * S_red * (SV.Upᵀ * SV.Uk) := by
        simp [Matrix.mul_assoc]
      _ = SV.Up * S_red * (0 : Matrix (Fin q) (Fin l) ℝ) := by rw [SV.Up_Uk_orth]
      _ = 0 := by simp
  have hSq : (doubleProj SU SV G)ᵀ * doubleProj SU SV G = S_amb * S_amb := by
    have hST : S_ambᵀ = S_amb := posSemidef_transpose hSPSD
    have hPS : SV.proj * S_amb = S_amb := by
      unfold S_amb
      calc
        SV.proj * (SV.Up * S_red * SV.Upᵀ) = (SV.proj * SV.Up) * S_red * SV.Upᵀ := by
          simp [Matrix.mul_assoc]
        _ = SV.Up * S_red * SV.Upᵀ := by rw [SV.proj_mul_Up]
    calc
      (doubleProj SU SV G)ᵀ * doubleProj SU SV G
          = (X * S_amb)ᵀ * (X * S_amb) := by rw [hAmbFac]
      _ = S_ambᵀ * ((Xᵀ * X) * S_amb) := by simp [Matrix.transpose_mul, Matrix.mul_assoc]
      _ = S_amb * (SV.proj * S_amb) := by rw [hST, hGram]
      _ = S_amb * S_amb := by rw [hPS]
  refine ⟨hNull, hGram, hPI, hAmbFac, hSPSD, hSL, hSR, hSq.symm, ?_⟩
  intro hSPD
  refine (B3_1c_CanonicalPolarEquivalence SU SV G Q_red).1.mpr ?_
  rw [hFac]
  have hSredT : S_redᵀ = S_red := posSemidef_transpose hS
  refine ⟨by rw [Matrix.mul_assoc, hQ, Matrix.mul_one], ?_, ?_, ?_, ?_, ?_, ?_⟩
  · simpa [Matrix.mul_assoc] using posSemidef_mul_mul_transpose hS Q_red
  · rw [← Matrix.mul_assoc, hQ, Matrix.one_mul]; exact hS
  · rw [hQ, Matrix.mul_one]
  · rw [Matrix.mul_assoc, ← Matrix.mul_assoc Q_redᵀ, hQ, Matrix.one_mul]
  · intro v hv
    have hSv : S_red.mulVec v = 0 := by
      calc
        S_red.mulVec v = (1 : Matrix (Fin q) (Fin q) ℝ).mulVec (S_red.mulVec v) := by simp
        _ = (Q_redᵀ * Q_red).mulVec (S_red.mulVec v) := by rw [hQ]
        _ = Q_redᵀ.mulVec ((Q_red * S_red).mulVec v) := by
          simp [Matrix.mulVec_mulVec, Matrix.mul_assoc]
        _ = 0 := by rw [hv, Matrix.mulVec_zero]
    have hv0 : v = 0 := by
      by_contra hne
      have hpos : 0 < dotProduct v (S_red.mulVec v) := posDef_dotProduct_pos hSPD hne
      rw [hSv, dotProduct_zero] at hpos
      exact lt_irrefl 0 hpos
    rw [hv0, Matrix.mulVec_zero]
  · intro u hu
    have hQu : S_red.mulVec (Q_redᵀ.mulVec u) = 0 := by
      simpa [Matrix.transpose_mul, hSredT, Matrix.mulVec_mulVec] using hu
    by_contra hne
    have hpos : 0 < dotProduct (Q_redᵀ.mulVec u) (S_red.mulVec (Q_redᵀ.mulVec u)) :=
      posDef_dotProduct_pos hSPD hne
    rw [hQu, dotProduct_zero] at hpos
    exact lt_irrefl 0 hpos

/-- **Theorem B3.1c' (Left Polar-Factor Preservation — Wide/Square `Q_red * Q_redᵀ = 1`, `THM-B3` `m ≤ n`):**
If `Q_red` is a left polar factor of `G_red = U_perpᵀ * G * V_perp` (`Q_red Q_redᵀ = 1`,
`G_red = S_red * Q_red` with `S_red.PosSemidef`), then `X = U_perp * Q_red * V_perpᵀ` has:
1. Exact zero null-space leakage `U_kᵀ * X = 0 ∧ X * V_k = 0`;
2. Exact subspace-isometry Gram `X * Xᵀ = P_U` and `X * Xᵀ * X = X`;
3. Exact polar factorization `P_U * G * P_V = S_amb * X` with `S_amb = U_perp * S_red * U_perpᵀ`
   symmetric PSD, nulled on `U_k`, and `S_amb * S_amb = (P_U * G * P_V) * (P_U * G * P_V)ᵀ`;
4. When `S_red.PosDef`, `X` is the UNIQUE canonical polar factor of `P_U * G * P_V`. -/
theorem B3_1c_LeftPolarPreservation {m n k l p q : ℕ}
    (SU : OrthonormalSplit m k p) (SV : OrthonormalSplit n l q)
    (G : Matrix (Fin m) (Fin n) ℝ)
    (Q_red : Matrix (Fin p) (Fin q) ℝ) (S_red : Matrix (Fin p) (Fin p) ℝ)
    (hQ : Q_red * Q_redᵀ = 1)
    (hFac : reduce SU SV G = S_red * Q_red)
    (hS : S_red.PosSemidef) :
    let X := lift SU SV Q_red
    let S_amb := SU.Up * S_red * SU.Upᵀ
    IsSSTNulled SU.Uk SV.Uk X ∧
    X * Xᵀ = SU.proj ∧
    X * Xᵀ * X = X ∧
    doubleProj SU SV G = S_amb * X ∧
    S_amb.PosSemidef ∧
    SU.Ukᵀ * S_amb = 0 ∧
    S_amb * SU.Uk = 0 ∧
    S_amb * S_amb = doubleProj SU SV G * (doubleProj SU SV G)ᵀ ∧
    (S_red.PosDef → IsCanonicalPolarFactor (doubleProj SU SV G) X) := by
  intro X S_amb
  have hNull : IsSSTNulled SU.Uk SV.Uk X := lift_isSSTNulled SU SV Q_red
  have hGram : X * Xᵀ = SU.proj := by
    rw [lift_mul_lift_transpose, hQ, Matrix.mul_one, SU.proj_eq_Up_mul_UpT]
  have hPI : X * Xᵀ * X = X := by
    rw [hGram]
    unfold X lift
    calc
      SU.proj * (SU.Up * Q_red * SV.Upᵀ) = (SU.proj * SU.Up) * Q_red * SV.Upᵀ := by
        simp [Matrix.mul_assoc]
      _ = SU.Up * Q_red * SV.Upᵀ := by rw [SU.proj_mul_Up]
  have hAmbFac : doubleProj SU SV G = S_amb * X := by
    rw [doubleProj_eq_lift_reduce, hFac]
    unfold lift X S_amb
    calc
      SU.Up * (S_red * Q_red) * SV.Upᵀ
          = SU.Up * S_red * (1 : Matrix (Fin p) (Fin p) ℝ) * Q_red * SV.Upᵀ := by
            simp [Matrix.mul_assoc]
      _ = SU.Up * S_red * (SU.Upᵀ * SU.Up) * Q_red * SV.Upᵀ := by rw [SU.Up_orth]
      _ = (SU.Up * S_red * SU.Upᵀ) * (SU.Up * Q_red * SV.Upᵀ) := by simp [Matrix.mul_assoc]
  have hSPSD : S_amb.PosSemidef := posSemidef_mul_mul_transpose hS SU.Up
  have hSL : SU.Ukᵀ * S_amb = 0 := by
    calc
      SU.Ukᵀ * (SU.Up * S_red * SU.Upᵀ) = (SU.Ukᵀ * SU.Up) * S_red * SU.Upᵀ := by
        simp [Matrix.mul_assoc]
      _ = (0 : Matrix (Fin k) (Fin p) ℝ) * S_red * SU.Upᵀ := by rw [SU.Uk_Up_orth]
      _ = 0 := by simp
  have hSR : S_amb * SU.Uk = 0 := by
    calc
      (SU.Up * S_red * SU.Upᵀ) * SU.Uk = SU.Up * S_red * (SU.Upᵀ * SU.Uk) := by
        simp [Matrix.mul_assoc]
      _ = SU.Up * S_red * (0 : Matrix (Fin p) (Fin k) ℝ) := by rw [SU.Up_Uk_orth]
      _ = 0 := by simp
  have hSq : doubleProj SU SV G * (doubleProj SU SV G)ᵀ = S_amb * S_amb := by
    have hST : S_ambᵀ = S_amb := posSemidef_transpose hSPSD
    have hPS : S_amb * SU.proj = S_amb := by
      unfold S_amb
      calc
        SU.Up * S_red * SU.Upᵀ * SU.proj = SU.Up * S_red * (SU.Upᵀ * SU.proj) := by
          simp [Matrix.mul_assoc]
        _ = SU.Up * S_red * SU.Upᵀ := by rw [SU.UpT_mul_proj]
    calc
      doubleProj SU SV G * (doubleProj SU SV G)ᵀ
          = (S_amb * X) * (S_amb * X)ᵀ := by rw [hAmbFac]
      _ = (S_amb * (X * Xᵀ)) * S_ambᵀ := by simp [Matrix.transpose_mul, Matrix.mul_assoc]
      _ = (S_amb * SU.proj) * S_amb := by rw [hST, hGram]
      _ = S_amb * S_amb := by rw [hPS]
  refine ⟨hNull, hGram, hPI, hAmbFac, hSPSD, hSL, hSR, hSq.symm, ?_⟩
  intro hSPD
  refine (B3_1c_CanonicalPolarEquivalence SU SV G Q_red).1.mpr ?_
  rw [hFac]
  have hSredT : S_redᵀ = S_red := posSemidef_transpose hS
  refine ⟨by rw [hQ, Matrix.one_mul], ?_, ?_, ?_, ?_, ?_, ?_⟩
  · rw [Matrix.mul_assoc, hQ, Matrix.mul_one]; exact hS
  · simpa [Matrix.mul_assoc] using posSemidef_transpose_mul_mul hS Q_red
  · rw [Matrix.mul_assoc, ← Matrix.mul_assoc Q_red, hQ, Matrix.one_mul]
  · rw [hQ, Matrix.one_mul]
  · intro v hv
    have hQv : S_red.mulVec (Q_red.mulVec v) = 0 := by
      simpa [Matrix.mulVec_mulVec] using hv
    by_contra hne
    have hpos : 0 < dotProduct (Q_red.mulVec v) (S_red.mulVec (Q_red.mulVec v)) :=
      posDef_dotProduct_pos hSPD hne
    rw [hQv, dotProduct_zero] at hpos
    exact lt_irrefl 0 hpos
  · intro u hu
    have hSu : S_red.mulVec u = 0 := by
      calc
        S_red.mulVec u = (1 : Matrix (Fin p) (Fin p) ℝ).mulVec (S_red.mulVec u) := by simp
        _ = (Q_red * Q_redᵀ).mulVec (S_red.mulVec u) := by rw [hQ]
        _ = Q_red.mulVec ((S_red * Q_red)ᵀ.mulVec u) := by
          simp [Matrix.transpose_mul, hSredT, Matrix.mulVec_mulVec, Matrix.mul_assoc]
        _ = 0 := by rw [hu, Matrix.mulVec_zero]
    have hu0 : u = 0 := by
      by_contra hne
      have hpos : 0 < dotProduct u (S_red.mulVec u) := posDef_dotProduct_pos hSPD hne
      rw [hSu, dotProduct_zero] at hpos
      exact lt_irrefl 0 hpos
    rw [hu0, Matrix.mulVec_zero]

end Wave5THMB3
