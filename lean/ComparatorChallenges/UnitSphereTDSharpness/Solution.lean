import Mathlib

/-!
# Finite-Dimensional Unit-Sphere Regularized TD Sharpness, Stability-vs-Bias Cliff & Proximal Anchor Divergence

Non-asymptotic spectral and dynamical characterization of the ridge-regularized linear TD
operator `A_λ = Φᵀ diag(dist) (γ P - I) Φ - λ I` on unit-sphere features (`‖Φ_s‖₂ = 1`).

Context and literature placement:
- Gallici et al. (ICLR 2025 Spotlight, `arXiv:2407.04811`, Lemma 3 & Theorem 2) established the
  `γ²/4 + O(1/√k)` infinite-width LayerNorm upper bound.
- This specification proves the exact non-asymptotic finite-dimensional bound `wᵀ A_λ w ≤ (γ²/4 - λ) ‖w‖₂²`
  (with zero `O(1/√k)` error term) for every dimension `(N, d)`, arbitrary probability weighting
  `dist`, and arbitrary row-stochastic kernel `P`.
- Exact attainment at `λ = γ²/4` and full-support exponential divergence for every strict
  `λ < γ²/4` (in particular at `λ = 0`) on the 3-state unit-sphere witness `PhiSharp3`
  reconciles Manek & Kolter (NeurIPS 2022) with Gallici et al. (ICLR 2025): unit-sphere
  normalization caps worst-case off-policy instability at exactly `γ²/4` rather than eliminating it.
- The stability-vs-bias cliff and proximal-anchor corollary quantify the cost of stabilizing via
  `λ ≥ γ²/4`: on the trivial 1-state on-policy chain, fixed ridge regularization incurs relative
  value shrinkage `≥ γ² / (γ² + 4 (1 - γ))` (`9801 / 10201 > 96/100` at `γ = 99/100`), while
  proximal anchoring `λ (w - w_old)` stabilizes each inner solve (`A_0 - λ I < 0`) yet acts on the
  attaining eigenmode with outer-loop multiplier `λ / (λ - γ²/4) > 1`, so repeated proximal
  updates still diverge geometrically.
-/

namespace ComparatorChallenges.UnitSphereTDSharpness

open Matrix

noncomputable section

/-- Squared Euclidean norm `‖v‖₂² = ∑_k v_k²` on `Fin d → ℝ`. -/
def eucNormSq {d : ℕ} (v : Fin d → ℝ) : ℝ :=
  ∑ k : Fin d, (v k) ^ 2

/-- Euclidean norm `‖v‖₂ = √(∑_k v_k²)` on `Fin d → ℝ`. -/
def eucNorm {d : ℕ} (v : Fin d → ℝ) : ℝ :=
  Real.sqrt (eucNormSq v)

/-- Entrywise inclusion of a real square matrix into complex matrices. -/
def realToComplexMat {n : ℕ} (A : Matrix (Fin n) (Fin n) ℝ) : Matrix (Fin n) (Fin n) ℂ :=
  A.map Complex.ofReal

/-- Row-stochasticity predicate for an `N × N` transition matrix `P`. -/
def IsRowStochastic {N : ℕ} (P : Matrix (Fin N) (Fin N) ℝ) : Prop :=
  (∀ i j : Fin N, 0 ≤ P i j) ∧ (∀ i : Fin N, ∑ j : Fin N, P i j = 1)

/-- Ridge-regularized projected TD matrix `A_λ = Φᵀ diag(dist) (γ P - I) Φ - λ I`. -/
def tdRegMat {N d : ℕ} (Φ : Matrix (Fin N) (Fin d) ℝ) (dist : Fin N → ℝ)
    (P : Matrix (Fin N) (Fin N) ℝ) (γ lam : ℝ) : Matrix (Fin d) (Fin d) ℝ :=
  Φ.transpose * Matrix.diagonal dist * (γ • P - 1) * Φ - lam • (1 : Matrix (Fin d) (Fin d) ℝ)

/-- Explicit one-step squared-norm contraction factor `1 - 2 η (λ - γ²/4) + η² (1 + γ + λ)²`. -/
def regRate (γ lam η : ℝ) : ℝ :=
  1 - 2 * η * (lam - γ ^ 2 / 4) + η ^ 2 * (1 + γ + lam) ^ 2

/-- Explicit step-size stability threshold `2 (λ - γ²/4) / (1 + γ + λ)²`. -/
def regEtaMax (γ lam : ℝ) : ℝ :=
  2 * (lam - γ ^ 2 / 4) / (1 + γ + lam) ^ 2

/-- Homogeneous linear iteration `w_{t+1} = w_t + η A w_t` initialized at `w0`. -/
def regIter {d : ℕ} (A : Matrix (Fin d) (Fin d) ℝ) (η : ℝ) (w0 : Fin d → ℝ) : ℕ → Fin d → ℝ
  | 0 => w0
  | t + 1 => regIter A η w0 t + η • A.mulVec (regIter A η w0 t)

/-- 3-state attaining unit-sphere feature matrix
    `[(γ/2, √(1 - γ²/4)), (γ/2, -√(1 - γ²/4)), (1, 0)]`. -/
def PhiSharp3 (γ : ℝ) : Matrix (Fin 3) (Fin 2) ℝ :=
  ![![γ / 2, Real.sqrt (1 - γ ^ 2 / 4)], ![γ / 2, -Real.sqrt (1 - γ ^ 2 / 4)], ![1, 0]]

/-- 3-state weighting `((1 - ε)/2, (1 - ε)/2, ε)` (`ε = 0` attains exact `γ²/4 - λ`;
    `0 < ε < 1` has full support). -/
def distSharp3 (ε : ℝ) : Fin 3 → ℝ :=
  ![(1 - ε) / 2, (1 - ε) / 2, ε]

/-- 3-state absorbing transition matrix mapping every state to state `2`. -/
def PSharp3 : Matrix (Fin 3) (Fin 3) ℝ :=
  ![![0, 0, 1], ![0, 0, 1], ![0, 0, 1]]

/-- Trivial 1-state unit-sphere feature matrix `[1]`. -/
def Psi1 : Matrix (Fin 1) (Fin 1) ℝ :=
  ![![1]]

/-- Trivial 1-state identity transition matrix `[1]`. -/
def P1 : Matrix (Fin 1) (Fin 1) ℝ :=
  ![![1]]

/-- Trivial 1-state stationary distribution `[1]`. -/
def dist1 : Fin 1 → ℝ :=
  ![1]

/-- Unit reward `[1]` on the trivial 1-state chain. -/
def r1 : Fin 1 → ℝ :=
  ![1]

/-! ### Internal helper lemmas -/

private lemma eucNormSq_nonneg {d : ℕ} (v : Fin d → ℝ) : 0 ≤ eucNormSq v :=
  Finset.sum_nonneg (fun k _ => sq_nonneg (v k))

private lemma eucNormSq_pos {d : ℕ} {v : Fin d → ℝ} (hv : v ≠ 0) : 0 < eucNormSq v := by
  obtain ⟨k, hk⟩ := Function.ne_iff.mp hv
  have hk' : v k ≠ 0 := hk
  calc (0 : ℝ) < (v k) ^ 2 := sq_pos_iff.mpr hk'
    _ ≤ eucNormSq v :=
        Finset.single_le_sum (f := fun j => (v j) ^ 2) (fun j _ => sq_nonneg (v j))
          (Finset.mem_univ k)

private lemma eucNorm_sq {d : ℕ} (v : Fin d → ℝ) : eucNorm v ^ 2 = eucNormSq v :=
  Real.sq_sqrt (eucNormSq_nonneg v)

private lemma eucNormSq_eq_one_of_eucNorm_eq_one {d : ℕ} {v : Fin d → ℝ} (h : eucNorm v = 1) :
    eucNormSq v = 1 := by
  rw [← eucNorm_sq, h, one_pow]

private lemma eucNormSq_eq_dotProduct {d : ℕ} (v : Fin d → ℝ) : eucNormSq v = v ⬝ᵥ v :=
  Finset.sum_congr rfl (fun k _ => sq (v k))

private lemma eucNorm_smul_of_nonneg {d : ℕ} {c : ℝ} (hc : 0 ≤ c) (v : Fin d → ℝ) :
    eucNorm (c • v) = c * eucNorm v := by
  have hsq : eucNormSq (c • v) = c ^ 2 * eucNormSq v := by
    unfold eucNormSq
    rw [Finset.mul_sum]
    refine Finset.sum_congr rfl fun k _ => ?_
    simp only [Pi.smul_apply, smul_eq_mul]
    ring
  unfold eucNorm
  rw [hsq, Real.sqrt_mul (sq_nonneg c), Real.sqrt_sq hc]

private lemma mulVec_sq_le_of_row_le_one {N d : ℕ} (Ψ : Matrix (Fin N) (Fin d) ℝ)
    (w : Fin d → ℝ) (s : Fin N) (hs : eucNormSq (Ψ s) ≤ 1) :
    (Ψ.mulVec w s) ^ 2 ≤ eucNormSq w := by
  calc (Ψ.mulVec w s) ^ 2 ≤ eucNormSq (Ψ s) * eucNormSq w :=
        Finset.sum_mul_sq_le_sq_mul_sq Finset.univ (Ψ s) w
    _ ≤ 1 * eucNormSq w := mul_le_mul_of_nonneg_right hs (eucNormSq_nonneg w)
    _ = eucNormSq w := one_mul _

private lemma stochastic_mulVec_sq_le {N : ℕ} (P : Matrix (Fin N) (Fin N) ℝ)
    (hP : IsRowStochastic P) (v : Fin N → ℝ) (W : ℝ) (hv : ∀ t, (v t) ^ 2 ≤ W) (s : Fin N) :
    (P.mulVec v s) ^ 2 ≤ W := by
  obtain ⟨hP0, hP1⟩ := hP
  have h1 : (∑ t, P s t * v t) ^ 2 ≤ (∑ t, P s t) * ∑ t, P s t * (v t) ^ 2 :=
    Finset.sum_sq_le_sum_mul_sum_of_sq_le_mul Finset.univ
      (fun t _ => hP0 s t) (fun t _ => mul_nonneg (hP0 s t) (sq_nonneg (v t)))
      (fun t _ => le_of_eq (by ring))
  have h2 : ∑ t, P s t * (v t) ^ 2 ≤ ∑ t, P s t * W :=
    Finset.sum_le_sum (fun t _ => mul_le_mul_of_nonneg_left (hv t) (hP0 s t))
  rw [hP1 s, one_mul] at h1
  rw [← Finset.sum_mul, hP1 s, one_mul] at h2
  exact h1.trans h2

private lemma weighted_sum_le {N : ℕ} (dist f : Fin N → ℝ) (C : ℝ) (hd : ∀ s, 0 ≤ dist s)
    (hsum : ∑ s, dist s = 1) (hf : ∀ s, f s ≤ C) : ∑ s, dist s * f s ≤ C := by
  calc ∑ s, dist s * f s ≤ ∑ s, dist s * C :=
        Finset.sum_le_sum (fun s _ => mul_le_mul_of_nonneg_left (hf s) (hd s))
    _ = C := by rw [← Finset.sum_mul, hsum, one_mul]

private lemma abs_weighted_sum_le {N : ℕ} (dist f : Fin N → ℝ) (C : ℝ) (hd : ∀ s, 0 ≤ dist s)
    (hsum : ∑ s, dist s = 1) (hf : ∀ s, |f s| ≤ C) : |∑ s, dist s * f s| ≤ C := by
  calc |∑ s, dist s * f s| ≤ ∑ s, |dist s * f s| := Finset.abs_sum_le_sum_abs _ _
    _ = ∑ s, dist s * |f s| :=
        Finset.sum_congr rfl (fun s _ => by rw [abs_mul, abs_of_nonneg (hd s)])
    _ ≤ C := weighted_sum_le dist (fun s => |f s|) C hd hsum hf

private lemma pointwise_upper (γ x y W : ℝ) (hy : y ^ 2 ≤ W) :
    x * (γ * y - x) ≤ γ ^ 2 / 4 * W := by
  have h2 : γ ^ 2 / 4 * y ^ 2 ≤ γ ^ 2 / 4 * W :=
    mul_le_mul_of_nonneg_left hy (by positivity)
  nlinarith [sq_nonneg (x - γ * y / 2), h2]

private lemma pointwise_abs (γ x y W : ℝ) (hγ0 : 0 ≤ γ) (hγ1 : γ ≤ 1) (hx : x ^ 2 ≤ W)
    (hy : y ^ 2 ≤ W) : |x * (γ * y - x)| ≤ (1 + γ) * W := by
  have hW : 0 ≤ W := le_trans (sq_nonneg x) hx
  rw [abs_le]
  constructor
  · have h1 : 0 ≤ γ * (x + y) ^ 2 := mul_nonneg hγ0 (sq_nonneg _)
    have h2 : γ * x ^ 2 ≤ γ * W := mul_le_mul_of_nonneg_left hx hγ0
    have h3 : γ * y ^ 2 ≤ γ * W := mul_le_mul_of_nonneg_left hy hγ0
    nlinarith [h1, h2, h3, hx]
  · have h := pointwise_upper γ x y W hy
    have h4 : γ ^ 2 / 4 * W ≤ (1 + γ) * W := by
      apply mul_le_mul_of_nonneg_right _ hW
      nlinarith [mul_nonneg hγ0 (sub_nonneg.mpr hγ1)]
    linarith

private lemma pointwise_sq (γ x y W : ℝ) (hγ0 : 0 ≤ γ) (hx : x ^ 2 ≤ W) (hy : y ^ 2 ≤ W) :
    (γ * y - x) ^ 2 ≤ (1 + γ) ^ 2 * W := by
  have h1 : 0 ≤ γ * (x + y) ^ 2 := mul_nonneg hγ0 (sq_nonneg _)
  have h2 : γ * x ^ 2 ≤ γ * W := mul_le_mul_of_nonneg_left hx hγ0
  have h3 : γ * y ^ 2 ≤ γ * W := mul_le_mul_of_nonneg_left hy hγ0
  have h4 : γ ^ 2 * y ^ 2 ≤ γ ^ 2 * W := mul_le_mul_of_nonneg_left hy (sq_nonneg γ)
  nlinarith [h1, h2, h3, h4, hx]

private lemma sandwich_quadForm_eq {N d : ℕ} (Φ : Matrix (Fin N) (Fin d) ℝ) (dist : Fin N → ℝ)
    (P : Matrix (Fin N) (Fin N) ℝ) (γ : ℝ) (w : Fin d → ℝ) :
    w ⬝ᵥ ((Φ.transpose * Matrix.diagonal dist * (γ • P - 1) * Φ).mulVec w) =
      ∑ s : Fin N, dist s * (Φ.mulVec w s * (γ * P.mulVec (Φ.mulVec w) s - Φ.mulVec w s)) := by
  rw [← Matrix.mulVec_mulVec, ← Matrix.mulVec_mulVec, ← Matrix.mulVec_mulVec,
    Matrix.dotProduct_mulVec, Matrix.vecMul_transpose, Matrix.sub_mulVec, Matrix.smul_mulVec,
    Matrix.one_mulVec]
  refine Finset.sum_congr rfl (fun s _ => ?_)
  rw [Matrix.mulVec_diagonal]
  simp only [Pi.sub_apply, Pi.smul_apply, smul_eq_mul]
  ring

private lemma tdRegMat_mulVec {N d : ℕ} (Φ : Matrix (Fin N) (Fin d) ℝ) (dist : Fin N → ℝ)
    (P : Matrix (Fin N) (Fin N) ℝ) (γ lam : ℝ) (w : Fin d → ℝ) :
    (tdRegMat Φ dist P γ lam).mulVec w =
      (Φ.transpose * Matrix.diagonal dist * (γ • P - 1) * Φ).mulVec w - lam • w := by
  unfold tdRegMat
  rw [Matrix.sub_mulVec, Matrix.smul_mulVec, Matrix.one_mulVec]

private lemma quadForm_tdRegMat {N d : ℕ} (Φ : Matrix (Fin N) (Fin d) ℝ) (dist : Fin N → ℝ)
    (P : Matrix (Fin N) (Fin N) ℝ) (γ lam : ℝ) (w : Fin d → ℝ) :
    w ⬝ᵥ (tdRegMat Φ dist P γ lam).mulVec w =
      w ⬝ᵥ ((Φ.transpose * Matrix.diagonal dist * (γ • P - 1) * Φ).mulVec w) -
        lam * eucNormSq w := by
  rw [tdRegMat_mulVec, dotProduct_sub, dotProduct_smul, smul_eq_mul, ← eucNormSq_eq_dotProduct]

private lemma sandwich_quadForm_le {N d : ℕ} (Φ : Matrix (Fin N) (Fin d) ℝ) (dist : Fin N → ℝ)
    (P : Matrix (Fin N) (Fin N) ℝ) (γ : ℝ) (w : Fin d → ℝ)
    (hΦ : ∀ s, eucNormSq (Φ s) ≤ 1) (hd : ∀ s, 0 ≤ dist s) (hsum : ∑ s, dist s = 1)
    (hP : IsRowStochastic P) :
    w ⬝ᵥ ((Φ.transpose * Matrix.diagonal dist * (γ • P - 1) * Φ).mulVec w) ≤
      (γ ^ 2 / 4) * eucNormSq w := by
  have hv : ∀ t, (Φ.mulVec w t) ^ 2 ≤ eucNormSq w :=
    fun t => mulVec_sq_le_of_row_le_one Φ w t (hΦ t)
  have hy : ∀ s, (P.mulVec (Φ.mulVec w) s) ^ 2 ≤ eucNormSq w :=
    stochastic_mulVec_sq_le P hP _ _ hv
  rw [sandwich_quadForm_eq]
  exact weighted_sum_le dist _ _ hd hsum (fun s => pointwise_upper γ _ _ _ (hy s))

private lemma abs_sandwich_quadForm_le {N d : ℕ} (Φ : Matrix (Fin N) (Fin d) ℝ)
    (dist : Fin N → ℝ) (P : Matrix (Fin N) (Fin N) ℝ) (γ : ℝ) (w : Fin d → ℝ)
    (hΦ : ∀ s, eucNormSq (Φ s) ≤ 1) (hd : ∀ s, 0 ≤ dist s) (hsum : ∑ s, dist s = 1)
    (hP : IsRowStochastic P) (hγ0 : 0 ≤ γ) (hγ1 : γ ≤ 1) :
    |w ⬝ᵥ ((Φ.transpose * Matrix.diagonal dist * (γ • P - 1) * Φ).mulVec w)| ≤
      (1 + γ) * eucNormSq w := by
  have hv : ∀ t, (Φ.mulVec w t) ^ 2 ≤ eucNormSq w :=
    fun t => mulVec_sq_le_of_row_le_one Φ w t (hΦ t)
  have hy : ∀ s, (P.mulVec (Φ.mulVec w) s) ^ 2 ≤ eucNormSq w :=
    stochastic_mulVec_sq_le P hP _ _ hv
  rw [sandwich_quadForm_eq]
  exact abs_weighted_sum_le dist _ _ hd hsum
    (fun s => pointwise_abs γ _ _ _ hγ0 hγ1 (hv s) (hy s))

private def reVec {d : ℕ} (v : Fin d → ℂ) : Fin d → ℝ := fun k => (v k).re
private def imVec {d : ℕ} (v : Fin d → ℂ) : Fin d → ℝ := fun k => (v k).im

private lemma hurwitz_of_quadForm_le {d : ℕ} (A : Matrix (Fin d) (Fin d) ℝ) (c : ℝ)
    (hA : ∀ w : Fin d → ℝ, w ⬝ᵥ A.mulVec w ≤ c * eucNormSq w)
    (z : ℂ) (v : Fin d → ℂ) (hv : v ≠ 0) (hEig : (realToComplexMat A).mulVec v = z • v) :
    z.re ≤ c := by
  have hre : ∀ i : Fin d, A.mulVec (reVec v) i = z.re * reVec v i - z.im * imVec v i := by
    intro i
    have hi : ((realToComplexMat A).mulVec v i).re = A.mulVec (reVec v) i := by
      simp only [Matrix.mulVec, dotProduct, realToComplexMat, Matrix.map_apply, Complex.re_sum,
        Complex.re_ofReal_mul, reVec]
    rw [← hi, hEig]
    exact Complex.mul_re z (v i)
  have him : ∀ i : Fin d, A.mulVec (imVec v) i = z.re * imVec v i + z.im * reVec v i := by
    intro i
    have hi : ((realToComplexMat A).mulVec v i).im = A.mulVec (imVec v) i := by
      simp only [Matrix.mulVec, dotProduct, realToComplexMat, Matrix.map_apply, Complex.im_sum,
        Complex.im_ofReal_mul, imVec]
    rw [← hi, hEig]
    exact Complex.mul_im z (v i)
  have hid : z.re * (eucNormSq (reVec v) + eucNormSq (imVec v)) =
      reVec v ⬝ᵥ A.mulVec (reVec v) + imVec v ⬝ᵥ A.mulVec (imVec v) := by
    unfold dotProduct eucNormSq
    rw [← Finset.sum_add_distrib, ← Finset.sum_add_distrib, Finset.mul_sum]
    refine Finset.sum_congr rfl fun i _ => ?_
    rw [hre i, him i]
    ring
  have hpos : 0 < eucNormSq (reVec v) + eucNormSq (imVec v) := by
    by_contra hcon
    have h1 := eucNormSq_nonneg (reVec v)
    have h2 := eucNormSq_nonneg (imVec v)
    have hre0 : reVec v = 0 := by
      by_contra h
      have := eucNormSq_pos h
      linarith
    have him0 : imVec v = 0 := by
      by_contra h
      have := eucNormSq_pos h
      linarith
    apply hv
    funext k
    exact Complex.ext (congrFun hre0 k) (congrFun him0 k)
  have h3 : z.re * (eucNormSq (reVec v) + eucNormSq (imVec v)) ≤
      c * (eucNormSq (reVec v) + eucNormSq (imVec v)) := by
    rw [hid, mul_add]
    exact add_le_add (hA (reVec v)) (hA (imVec v))
  exact le_of_mul_le_mul_right h3 hpos

private lemma eucNormSq_add_smul {d : ℕ} (w a : Fin d → ℝ) (η : ℝ) :
    eucNormSq (w + η • a) = eucNormSq w + 2 * η * (w ⬝ᵥ a) + η ^ 2 * eucNormSq a := by
  unfold eucNormSq dotProduct
  rw [Finset.mul_sum, Finset.mul_sum, ← Finset.sum_add_distrib, ← Finset.sum_add_distrib]
  refine Finset.sum_congr rfl (fun k _ => ?_)
  simp only [Pi.add_apply, Pi.smul_apply, smul_eq_mul]
  ring

private lemma eucNormSq_sub_smul {d : ℕ} (a w : Fin d → ℝ) (lam : ℝ) :
    eucNormSq (a - lam • w) = eucNormSq a - 2 * lam * (w ⬝ᵥ a) + lam ^ 2 * eucNormSq w := by
  unfold eucNormSq dotProduct
  rw [Finset.mul_sum, Finset.mul_sum, ← Finset.sum_sub_distrib, ← Finset.sum_add_distrib]
  refine Finset.sum_congr rfl (fun k _ => ?_)
  simp only [Pi.sub_apply, Pi.smul_apply, smul_eq_mul]
  ring

private lemma transpose_mulVec_weighted_normSq_le {N d : ℕ} (Ψ : Matrix (Fin N) (Fin d) ℝ)
    (dist u : Fin N → ℝ) (hd : ∀ s, 0 ≤ dist s) :
    eucNormSq (Ψ.transpose.mulVec (fun s => dist s * u s)) ≤
      (∑ s, dist s * eucNormSq (Ψ s)) * ∑ s, dist s * (u s) ^ 2 := by
  have hk : ∀ k : Fin d, (Ψ.transpose.mulVec (fun s => dist s * u s) k) ^ 2 ≤
      (∑ s, dist s * (Ψ s k) ^ 2) * ∑ s, dist s * (u s) ^ 2 := by
    intro k
    have hrw : Ψ.transpose.mulVec (fun s => dist s * u s) k = ∑ s, Ψ s k * (dist s * u s) := rfl
    rw [hrw]
    exact Finset.sum_sq_le_sum_mul_sum_of_sq_le_mul Finset.univ
      (fun s _ => mul_nonneg (hd s) (sq_nonneg _)) (fun s _ => mul_nonneg (hd s) (sq_nonneg _))
      (fun s _ => le_of_eq (by ring))
  calc eucNormSq (Ψ.transpose.mulVec (fun s => dist s * u s))
      = ∑ k, (Ψ.transpose.mulVec (fun s => dist s * u s) k) ^ 2 := rfl
    _ ≤ ∑ k, (∑ s, dist s * (Ψ s k) ^ 2) * ∑ s, dist s * (u s) ^ 2 :=
        Finset.sum_le_sum (fun k _ => hk k)
    _ = (∑ s, dist s * eucNormSq (Ψ s)) * ∑ s, dist s * (u s) ^ 2 := by
        rw [← Finset.sum_mul, Finset.sum_comm]
        congr 1
        exact Finset.sum_congr rfl (fun s _ => (Finset.mul_sum _ _ _).symm)

private lemma sandwich_mulVec {N d : ℕ} (Ψ : Matrix (Fin N) (Fin d) ℝ) (dist : Fin N → ℝ)
    (P : Matrix (Fin N) (Fin N) ℝ) (γ : ℝ) (w : Fin d → ℝ) :
    (Ψ.transpose * Matrix.diagonal dist * (γ • P - 1) * Ψ).mulVec w =
      Ψ.transpose.mulVec (fun s => dist s * (γ * P.mulVec (Ψ.mulVec w) s - Ψ.mulVec w s)) := by
  rw [← Matrix.mulVec_mulVec, ← Matrix.mulVec_mulVec, ← Matrix.mulVec_mulVec,
    Matrix.sub_mulVec, Matrix.smul_mulVec, Matrix.one_mulVec]
  congr 1
  funext s
  rw [Matrix.mulVec_diagonal]
  simp only [Pi.sub_apply, Pi.smul_apply, smul_eq_mul]

private lemma sandwich_mulVec_normSq_le {N d : ℕ} (Ψ : Matrix (Fin N) (Fin d) ℝ)
    (dist : Fin N → ℝ) (P : Matrix (Fin N) (Fin N) ℝ) (γ : ℝ) (w : Fin d → ℝ)
    (hΨ : ∀ s, eucNormSq (Ψ s) ≤ 1) (hd : ∀ s, 0 ≤ dist s) (hsum : ∑ s, dist s = 1)
    (hP : IsRowStochastic P) (hγ0 : 0 ≤ γ) :
    eucNormSq ((Ψ.transpose * Matrix.diagonal dist * (γ • P - 1) * Ψ).mulVec w) ≤
      (1 + γ) ^ 2 * eucNormSq w := by
  have hv : ∀ t, (Ψ.mulVec w t) ^ 2 ≤ eucNormSq w :=
    fun t => mulVec_sq_le_of_row_le_one Ψ w t (hΨ t)
  have hy : ∀ s, (P.mulVec (Ψ.mulVec w) s) ^ 2 ≤ eucNormSq w :=
    stochastic_mulVec_sq_le P hP _ _ hv
  rw [sandwich_mulVec]
  have h1 := transpose_mulVec_weighted_normSq_le Ψ dist
    (fun s => γ * P.mulVec (Ψ.mulVec w) s - Ψ.mulVec w s) hd
  have h2 : ∑ s, dist s * eucNormSq (Ψ s) ≤ 1 := weighted_sum_le dist _ 1 hd hsum hΨ
  have h3 : ∑ s, dist s * (γ * P.mulVec (Ψ.mulVec w) s - Ψ.mulVec w s) ^ 2 ≤
      (1 + γ) ^ 2 * eucNormSq w :=
    weighted_sum_le dist _ _ hd hsum (fun s => pointwise_sq γ _ _ _ hγ0 (hv s) (hy s))
  have h4 : 0 ≤ ∑ s, dist s * (γ * P.mulVec (Ψ.mulVec w) s - Ψ.mulVec w s) ^ 2 :=
    Finset.sum_nonneg (fun s _ => mul_nonneg (hd s) (sq_nonneg _))
  calc eucNormSq (Ψ.transpose.mulVec
          (fun s => dist s * (γ * P.mulVec (Ψ.mulVec w) s - Ψ.mulVec w s)))
      ≤ (∑ s, dist s * eucNormSq (Ψ s)) *
          ∑ s, dist s * (γ * P.mulVec (Ψ.mulVec w) s - Ψ.mulVec w s) ^ 2 := h1
    _ ≤ 1 * ∑ s, dist s * (γ * P.mulVec (Ψ.mulVec w) s - Ψ.mulVec w s) ^ 2 :=
        mul_le_mul_of_nonneg_right h2 h4
    _ = ∑ s, dist s * (γ * P.mulVec (Ψ.mulVec w) s - Ψ.mulVec w s) ^ 2 := one_mul _
    _ ≤ (1 + γ) ^ 2 * eucNormSq w := h3

private lemma tdRegMat_mulVec_normSq_le {N d : ℕ} (Φ : Matrix (Fin N) (Fin d) ℝ)
    (dist : Fin N → ℝ) (P : Matrix (Fin N) (Fin N) ℝ) (γ lam : ℝ)
    (hΦ : ∀ s, eucNormSq (Φ s) ≤ 1) (hd : ∀ s, 0 ≤ dist s) (hsum : ∑ s, dist s = 1)
    (hP : IsRowStochastic P) (hγ0 : 0 ≤ γ) (hγ1 : γ ≤ 1) (hlam : 0 ≤ lam) (w : Fin d → ℝ) :
    eucNormSq ((tdRegMat Φ dist P γ lam).mulVec w) ≤ (1 + γ + lam) ^ 2 * eucNormSq w := by
  rw [tdRegMat_mulVec, eucNormSq_sub_smul]
  have h1 := sandwich_mulVec_normSq_le Φ dist P γ w hΦ hd hsum hP hγ0
  have h2 := abs_sandwich_quadForm_le Φ dist P γ w hΦ hd hsum hP hγ0 hγ1
  have h3 : -(lam * (w ⬝ᵥ (Φ.transpose * Matrix.diagonal dist * (γ • P - 1) * Φ).mulVec w)) ≤
      lam * ((1 + γ) * eucNormSq w) := by
    have hneg : -(w ⬝ᵥ (Φ.transpose * Matrix.diagonal dist * (γ • P - 1) * Φ).mulVec w) ≤
        (1 + γ) * eucNormSq w := (neg_le_abs _).trans h2
    have hmul := mul_le_mul_of_nonneg_left hneg hlam
    linarith
  linarith

private lemma regIter_normSq_le {d : ℕ} (A : Matrix (Fin d) (Fin d) ℝ) (η ρ : ℝ) (hρ : 0 ≤ ρ)
    (hstep : ∀ w : Fin d → ℝ, eucNormSq (w + η • A.mulVec w) ≤ ρ * eucNormSq w)
    (w0 : Fin d → ℝ) (t : ℕ) : eucNormSq (regIter A η w0 t) ≤ ρ ^ t * eucNormSq w0 := by
  induction t with
  | zero =>
    show eucNormSq w0 ≤ ρ ^ 0 * eucNormSq w0
    rw [pow_zero, one_mul]
  | succ t ih =>
    calc eucNormSq (regIter A η w0 (t + 1)) ≤ ρ * eucNormSq (regIter A η w0 t) := hstep _
      _ ≤ ρ * (ρ ^ t * eucNormSq w0) := mul_le_mul_of_nonneg_left ih hρ
      _ = ρ ^ (t + 1) * eucNormSq w0 := by ring

private lemma regIter_eigenvector {d : ℕ} (A : Matrix (Fin d) (Fin d) ℝ) (η c : ℝ) (x : Fin d → ℝ)
    (h : A.mulVec x = c • x) (t : ℕ) : regIter A η x t = (1 + η * c) ^ t • x := by
  induction t with
  | zero =>
    show x = (1 + η * c) ^ 0 • x
    rw [pow_zero, one_smul]
  | succ t ih =>
    show regIter A η x t + η • A.mulVec (regIter A η x t) = (1 + η * c) ^ (t + 1) • x
    rw [ih, Matrix.mulVec_smul, h]
    funext k
    simp only [Pi.add_apply, Pi.smul_apply, smul_eq_mul]
    ring

private lemma sandwich_apply {N d : ℕ} (Ψ : Matrix (Fin N) (Fin d) ℝ) (dist : Fin N → ℝ)
    (P : Matrix (Fin N) (Fin N) ℝ) (γ : ℝ) (k l : Fin d) :
    (Ψ.transpose * Matrix.diagonal dist * (γ • P - 1) * Ψ : Matrix (Fin d) (Fin d) ℝ) k l =
      ∑ s, dist s * (Ψ s k * (γ * (∑ t, P s t * Ψ t l) - Ψ s l)) := by
  rw [Matrix.mul_assoc, Matrix.mul_apply]
  refine Finset.sum_congr rfl (fun s _ => ?_)
  rw [Matrix.mul_diagonal, Matrix.transpose_apply, Matrix.sub_mul, Matrix.one_mul,
    Matrix.smul_mul, Matrix.sub_apply, Matrix.smul_apply, Matrix.mul_apply, smul_eq_mul]
  ring

private lemma eucNormSq_PhiSharp3 (γ : ℝ) (hγ : γ ^ 2 ≤ 4) (s : Fin 3) :
    eucNormSq (PhiSharp3 γ s) = 1 := by
  have hs : Real.sqrt (1 - γ ^ 2 / 4) ^ 2 = 1 - γ ^ 2 / 4 := Real.sq_sqrt (by linarith)
  unfold eucNormSq
  rw [Fin.sum_univ_two]
  fin_cases s
  · show (γ / 2) ^ 2 + Real.sqrt (1 - γ ^ 2 / 4) ^ 2 = 1
    rw [hs]
    ring
  · show (γ / 2) ^ 2 + (-Real.sqrt (1 - γ ^ 2 / 4)) ^ 2 = 1
    rw [neg_sq, hs]
    ring
  · show (1 : ℝ) ^ 2 + 0 ^ 2 = 1
    norm_num

private lemma eucNorm_PhiSharp3 (γ : ℝ) (hγ : γ ^ 2 ≤ 4) (s : Fin 3) :
    eucNorm (PhiSharp3 γ s) = 1 := by
  unfold eucNorm
  rw [eucNormSq_PhiSharp3 γ hγ s, Real.sqrt_one]

private lemma PSharp3_isRowStochastic : IsRowStochastic PSharp3 := by
  refine ⟨fun i j => ?_, fun i => ?_⟩
  · fin_cases i <;> fin_cases j <;> first | exact le_rfl | exact zero_le_one
  · rw [Fin.sum_univ_three]
    fin_cases i <;> (show (0 : ℝ) + 0 + 1 = 1; norm_num)

private lemma distSharp3_nonneg (ε : ℝ) (h0 : 0 ≤ ε) (h1 : ε ≤ 1) (s : Fin 3) :
    0 ≤ distSharp3 ε s := by
  fin_cases s
  · show 0 ≤ (1 - ε) / 2; linarith
  · show 0 ≤ (1 - ε) / 2; linarith
  · show 0 ≤ ε; exact h0

private lemma distSharp3_pos (ε : ℝ) (h0 : 0 < ε) (h1 : ε < 1) (s : Fin 3) :
    0 < distSharp3 ε s := by
  fin_cases s
  · show 0 < (1 - ε) / 2; linarith
  · show 0 < (1 - ε) / 2; linarith
  · show 0 < ε; exact h0

private lemma distSharp3_sum (ε : ℝ) : ∑ s, distSharp3 ε s = 1 := by
  rw [Fin.sum_univ_three]
  show (1 - ε) / 2 + (1 - ε) / 2 + ε = 1
  ring

private lemma tdRegMat_sharp3 (γ lam ε : ℝ) (hγ : γ ^ 2 ≤ 4) :
    tdRegMat (PhiSharp3 γ) (distSharp3 ε) PSharp3 γ lam =
      Matrix.diagonal
        ![(1 - ε) * (γ ^ 2 / 4) - ε * (1 - γ) - lam, (1 - ε) * (γ ^ 2 / 4 - 1) - lam] := by
  have hs : Real.sqrt (1 - γ ^ 2 / 4) ^ 2 = 1 - γ ^ 2 / 4 := Real.sq_sqrt (by linarith)
  have hPsum : ∀ (l : Fin 2) (s : Fin 3), ∑ t, PSharp3 s t * PhiSharp3 γ t l = PhiSharp3 γ 2 l := by
    intro l s
    rw [Fin.sum_univ_three]
    fin_cases s <;>
      (show (0 : ℝ) * PhiSharp3 γ 0 l + 0 * PhiSharp3 γ 1 l + 1 * PhiSharp3 γ 2 l = PhiSharp3 γ 2 l
       ring)
  have hdiag : (PhiSharp3 γ).transpose * Matrix.diagonal (distSharp3 ε) * (γ • PSharp3 - 1) *
      PhiSharp3 γ =
      Matrix.diagonal ![(1 - ε) * (γ ^ 2 / 4) - ε * (1 - γ), (1 - ε) * (γ ^ 2 / 4 - 1)] := by
    ext k l
    rw [sandwich_apply, Fin.sum_univ_three, hPsum, hPsum, hPsum]
    fin_cases k <;> fin_cases l
    · show (1 - ε) / 2 * (γ / 2 * (γ * 1 - γ / 2)) + (1 - ε) / 2 * (γ / 2 * (γ * 1 - γ / 2)) +
          ε * (1 * (γ * 1 - 1)) = (1 - ε) * (γ ^ 2 / 4) - ε * (1 - γ)
      ring
    · show (1 - ε) / 2 * (γ / 2 * (γ * 0 - Real.sqrt (1 - γ ^ 2 / 4))) +
          (1 - ε) / 2 * (γ / 2 * (γ * 0 - -Real.sqrt (1 - γ ^ 2 / 4))) +
          ε * (1 * (γ * 0 - 0)) = 0
      ring
    · show (1 - ε) / 2 * (Real.sqrt (1 - γ ^ 2 / 4) * (γ * 1 - γ / 2)) +
          (1 - ε) / 2 * (-Real.sqrt (1 - γ ^ 2 / 4) * (γ * 1 - γ / 2)) +
          ε * (0 * (γ * 1 - 1)) = 0
      ring
    · show (1 - ε) / 2 * (Real.sqrt (1 - γ ^ 2 / 4) * (γ * 0 - Real.sqrt (1 - γ ^ 2 / 4))) +
          (1 - ε) / 2 * (-Real.sqrt (1 - γ ^ 2 / 4) * (γ * 0 - -Real.sqrt (1 - γ ^ 2 / 4))) +
          ε * (0 * (γ * 0 - 0)) = (1 - ε) * (γ ^ 2 / 4 - 1)
      linear_combination (-(1 - ε)) * hs
  unfold tdRegMat
  rw [hdiag]
  ext i j
  by_cases h : i = j
  · subst h
    rw [Matrix.sub_apply, Matrix.smul_apply, Matrix.diagonal_apply_eq, Matrix.diagonal_apply_eq,
      Matrix.one_apply_eq, smul_eq_mul, mul_one]
    fin_cases i <;> rfl
  · rw [Matrix.sub_apply, Matrix.smul_apply, Matrix.diagonal_apply_ne _ h,
      Matrix.diagonal_apply_ne _ h, Matrix.one_apply_ne h, smul_zero, sub_zero]

private lemma tdRegMat_sharp3_zero (γ lam : ℝ) (hγ : γ ^ 2 ≤ 4) :
    tdRegMat (PhiSharp3 γ) (distSharp3 0) PSharp3 γ lam =
      Matrix.diagonal ![γ ^ 2 / 4 - lam, γ ^ 2 / 4 - 1 - lam] := by
  rw [tdRegMat_sharp3 γ lam 0 hγ]
  congr 1
  funext i
  fin_cases i <;> simp

private lemma diag_mulVec_e0 (a b : ℝ) :
    (Matrix.diagonal ![a, b]).mulVec ![1, 0] = a • ![1, 0] := by
  funext k
  rw [Matrix.mulVec_diagonal]
  fin_cases k
  · show a * 1 = a * 1; rfl
  · show b * 0 = a * 0; ring

private lemma eucNormSq_e0 : eucNormSq (![1, 0] : Fin 2 → ℝ) = 1 := by
  unfold eucNormSq
  rw [Fin.sum_univ_two]
  show (1 : ℝ) ^ 2 + 0 ^ 2 = 1
  norm_num

private lemma eucNorm_e0 : eucNorm (![1, 0] : Fin 2 → ℝ) = 1 := by
  unfold eucNorm
  rw [eucNormSq_e0, Real.sqrt_one]

private lemma e0_ne_zero : (![1, 0] : Fin 2 → ℝ) ≠ 0 := by
  intro h
  have h0 : (1 : ℝ) = 0 := congrFun h 0
  norm_num at h0

/-! ### Main theorems -/

/-- 1. Universal finite-dimensional distribution-free bound and geometric decay on unit-sphere
    features: for all `N, d`, any feature matrix `Φ` with unit-norm rows `‖Φ_s‖₂ = 1`, any
    probability distribution `dist` (not necessarily stationary), any row-stochastic `P`,
    `γ ∈ [0, 1]`, and any `λ : ℝ`:
    - `wᵀ A_λ w ≤ (γ²/4 - λ) ‖w‖₂²` for all `w : Fin d → ℝ`;
    - every complex eigenvalue `z` of `A_λ` satisfies `Re(z) ≤ γ²/4 - λ`;
    - whenever `λ > γ²/4`, `A_λ` is strictly negative definite and strictly Hurwitz stable, and
      for every step size `0 < η < regEtaMax γ λ`, the homogeneous iteration `w_{t+1} = w_t + η A_λ w_t`
      decays exponentially with `0 ≤ regRate γ λ η < 1` and `‖w_t‖₂² ≤ (regRate γ λ η)^t ‖w_0‖₂²`. -/
theorem unit_sphere_td_universal_bound_and_decay {N d : ℕ}
    (Φ : Matrix (Fin N) (Fin d) ℝ) (dist : Fin N → ℝ) (P : Matrix (Fin N) (Fin N) ℝ)
    (γ lam : ℝ)
    (hΦ : ∀ s, eucNorm (Φ s) = 1)
    (hd : ∀ s, 0 ≤ dist s) (hsum : ∑ s, dist s = 1)
    (hP : IsRowStochastic P) (hγ0 : 0 ≤ γ) (hγ1 : γ ≤ 1) :
    (∀ w : Fin d → ℝ,
      w ⬝ᵥ (tdRegMat Φ dist P γ lam).mulVec w ≤ (γ ^ 2 / 4 - lam) * eucNormSq w) ∧
    (∀ (z : ℂ) (v : Fin d → ℂ), v ≠ 0 →
      (realToComplexMat (tdRegMat Φ dist P γ lam)).mulVec v = z • v →
      z.re ≤ γ ^ 2 / 4 - lam) ∧
    (γ ^ 2 / 4 < lam →
      (∀ w : Fin d → ℝ, w ≠ 0 → w ⬝ᵥ (tdRegMat Φ dist P γ lam).mulVec w < 0) ∧
      (∀ (z : ℂ) (v : Fin d → ℂ), v ≠ 0 →
        (realToComplexMat (tdRegMat Φ dist P γ lam)).mulVec v = z • v → z.re < 0) ∧
      0 < regEtaMax γ lam ∧
      (∀ η : ℝ, 0 < η → η < regEtaMax γ lam →
        0 ≤ regRate γ lam η ∧ regRate γ lam η < 1 ∧
        ∀ (w0 : Fin d → ℝ) (t : ℕ),
          eucNormSq (regIter (tdRegMat Φ dist P γ lam) η w0 t) ≤
            regRate γ lam η ^ t * eucNormSq w0)) := by
  have hΦsq : ∀ s, eucNormSq (Φ s) ≤ 1 := fun s => (eucNormSq_eq_one_of_eucNorm_eq_one (hΦ s)).le
  have hquad : ∀ w : Fin d → ℝ,
      w ⬝ᵥ (tdRegMat Φ dist P γ lam).mulVec w ≤ (γ ^ 2 / 4 - lam) * eucNormSq w := by
    intro w
    rw [quadForm_tdRegMat, sub_mul]
    exact sub_le_sub_right (sandwich_quadForm_le Φ dist P γ w hΦsq hd hsum hP) _
  have hspec : ∀ (z : ℂ) (v : Fin d → ℂ), v ≠ 0 →
      (realToComplexMat (tdRegMat Φ dist P γ lam)).mulVec v = z • v →
      z.re ≤ γ ^ 2 / 4 - lam :=
    fun z v hv hEig => hurwitz_of_quadForm_le _ _ hquad z v hv hEig
  refine ⟨hquad, hspec, fun hlam => ?_⟩
  have hlam0 : 0 < lam := lt_of_le_of_lt (by positivity) hlam
  have hneg : ∀ w : Fin d → ℝ, w ≠ 0 → w ⬝ᵥ (tdRegMat Φ dist P γ lam).mulVec w < 0 :=
    fun w hw => lt_of_le_of_lt (hquad w)
      (mul_neg_of_neg_of_pos (sub_neg.mpr hlam) (eucNormSq_pos hw))
  have hhurw : ∀ (z : ℂ) (v : Fin d → ℂ), v ≠ 0 →
      (realToComplexMat (tdRegMat Φ dist P γ lam)).mulVec v = z • v → z.re < 0 :=
    fun z v hv hEig => lt_of_le_of_lt (hspec z v hv hEig) (sub_neg.mpr hlam)
  have hetaPos : 0 < regEtaMax γ lam := by
    unfold regEtaMax
    apply div_pos <;> [linarith; positivity]
  refine ⟨hneg, hhurw, hetaPos, fun η hη hη' => ?_⟩
  have hρ0 : 0 ≤ regRate γ lam η := by
    unfold regRate
    have h1 : 0 ≤ (1 + γ + lam) - (lam - γ ^ 2 / 4) := by nlinarith
    have h2 : 0 ≤ (1 + γ + lam) + (lam - γ ^ 2 / 4) := by nlinarith
    nlinarith [sq_nonneg (1 - η * (lam - γ ^ 2 / 4)), mul_nonneg (sq_nonneg η) (mul_nonneg h1 h2)]
  have hρ1 : regRate γ lam η < 1 := by
    have hL : 0 < (1 + γ + lam) ^ 2 := by positivity
    unfold regEtaMax at hη'
    rw [lt_div_iff₀ hL] at hη'
    unfold regRate
    nlinarith [mul_lt_mul_of_pos_left hη' hη]
  have hstep : ∀ w : Fin d → ℝ,
      eucNormSq (w + η • (tdRegMat Φ dist P γ lam).mulVec w) ≤ regRate γ lam η * eucNormSq w := by
    intro w
    rw [eucNormSq_add_smul]
    have h1 := hquad w
    have h2 := tdRegMat_mulVec_normSq_le Φ dist P γ lam hΦsq hd hsum hP hγ0 hγ1 hlam0.le w
    have h3 := mul_le_mul_of_nonneg_left h1 hη.le
    have h4 := mul_le_mul_of_nonneg_left h2 (sq_nonneg η)
    unfold regRate
    linarith
  exact ⟨hρ0, hρ1, fun w0 t => regIter_normSq_le _ η _ hρ0 hstep w0 t⟩

/-- 2. Exact attainment at `γ²/4 - λ` and full-support exponential divergence below `γ²/4`:
    for every `γ ∈ [0, 1]` and `λ : ℝ`:
    - `PhiSharp3 γ` has unit-sphere rows and `PSharp3` is row-stochastic;
    - at `ε = 0`, `tdRegMat (PhiSharp3 γ) (distSharp3 0) PSharp3 γ lam` is diagonal with exact
      eigenvalue `γ²/4 - λ` on `v = (1, 0)`;
    - for every strict `λ < γ²/4` (including unregularized TD `λ = 0` for `γ > 0`, reconciling
      Manek–Kolter 2022), there exists `ε ∈ (0, 1)` giving full support `distSharp3 ε s > 0`
      with a strictly positive real eigenvalue `c > 0` on `v = (1, 0)` and geometric divergence
      `‖w_t‖₂ = (1 + η c)^t → +∞` for every step size `η > 0`;
    - consequently, universal negative definiteness of `tdRegMat` across all unit-sphere
      configurations holds if and only if `γ²/4 < λ`. -/
theorem unit_sphere_td_sharpness_and_divergence (γ lam : ℝ) (hγ0 : 0 ≤ γ) (hγ1 : γ ≤ 1) :
    (∀ s, eucNorm (PhiSharp3 γ s) = 1) ∧
    IsRowStochastic PSharp3 ∧
    (∀ s, 0 ≤ distSharp3 0 s) ∧
    (∑ s, distSharp3 0 s = 1) ∧
    tdRegMat (PhiSharp3 γ) (distSharp3 0) PSharp3 γ lam =
      Matrix.diagonal ![γ ^ 2 / 4 - lam, γ ^ 2 / 4 - 1 - lam] ∧
    (tdRegMat (PhiSharp3 γ) (distSharp3 0) PSharp3 γ lam).mulVec ![1, 0] =
      (γ ^ 2 / 4 - lam) • ![1, 0] ∧
    (![1, 0] : Fin 2 → ℝ) ⬝ᵥ
      (tdRegMat (PhiSharp3 γ) (distSharp3 0) PSharp3 γ lam).mulVec ![1, 0] = γ ^ 2 / 4 - lam ∧
    (lam < γ ^ 2 / 4 →
      ∃ ε : ℝ, 0 < ε ∧ ε < 1 ∧ (∀ s, 0 < distSharp3 ε s) ∧ ∑ s, distSharp3 ε s = 1 ∧
        let c := (1 - ε) * (γ ^ 2 / 4) - ε * (1 - γ) - lam
        0 < c ∧
        (tdRegMat (PhiSharp3 γ) (distSharp3 ε) PSharp3 γ lam).mulVec ![1, 0] = c • ![1, 0] ∧
        0 < (![1, 0] : Fin 2 → ℝ) ⬝ᵥ
          (tdRegMat (PhiSharp3 γ) (distSharp3 ε) PSharp3 γ lam).mulVec ![1, 0] ∧
        ∀ η : ℝ, 0 < η →
          (∀ t : ℕ,
            eucNorm (regIter (tdRegMat (PhiSharp3 γ) (distSharp3 ε) PSharp3 γ lam) η ![1, 0] t) =
              (1 + η * c) ^ t) ∧
          Filter.Tendsto
            (fun t : ℕ =>
              eucNorm (regIter (tdRegMat (PhiSharp3 γ) (distSharp3 ε) PSharp3 γ lam) η ![1, 0] t))
            Filter.atTop Filter.atTop) ∧
    ((∀ (N d : ℕ) (Φ : Matrix (Fin N) (Fin d) ℝ) (dist : Fin N → ℝ)
        (P : Matrix (Fin N) (Fin N) ℝ),
        (∀ s, eucNorm (Φ s) = 1) → (∀ s, 0 ≤ dist s) → ∑ s, dist s = 1 → IsRowStochastic P →
        ∀ w : Fin d → ℝ, w ≠ 0 → w ⬝ᵥ (tdRegMat Φ dist P γ lam).mulVec w < 0) ↔
      γ ^ 2 / 4 < lam) := by
  have hγ : γ ^ 2 ≤ 4 := by nlinarith
  have hmat0 := tdRegMat_sharp3_zero γ lam hγ
  have heig0 : (tdRegMat (PhiSharp3 γ) (distSharp3 0) PSharp3 γ lam).mulVec ![1, 0] =
      (γ ^ 2 / 4 - lam) • ![1, 0] := by
    rw [hmat0, diag_mulVec_e0]
  have hquad0 : (![1, 0] : Fin 2 → ℝ) ⬝ᵥ
      (tdRegMat (PhiSharp3 γ) (distSharp3 0) PSharp3 γ lam).mulVec ![1, 0] = γ ^ 2 / 4 - lam := by
    rw [heig0, dotProduct_smul, smul_eq_mul, ← eucNormSq_eq_dotProduct, eucNormSq_e0, mul_one]
  refine ⟨eucNorm_PhiSharp3 γ hγ, PSharp3_isRowStochastic, distSharp3_nonneg 0 le_rfl zero_le_one,
    distSharp3_sum 0, hmat0, heig0, hquad0, ?_, ?_⟩
  · intro hlam
    obtain ⟨m, hm, hm1, hm2⟩ : ∃ m : ℝ, 0 < m ∧ m ≤ 1 ∧ m ≤ γ ^ 2 / 4 - lam :=
      ⟨min (γ ^ 2 / 4 - lam) 1, lt_min (by linarith) one_pos, min_le_right _ _, min_le_left _ _⟩
    refine ⟨m / 2, by linarith, by linarith, distSharp3_pos (m / 2) (by linarith) (by linarith),
      distSharp3_sum (m / 2), ?_⟩
    dsimp only
    have hK : γ ^ 2 / 4 + (1 - γ) ≤ 1 := by nlinarith
    have h3 : m / 2 * (γ ^ 2 / 4 + (1 - γ)) ≤ m / 2 * 1 :=
      mul_le_mul_of_nonneg_left hK (by linarith)
    have hc : 0 < (1 - m / 2) * (γ ^ 2 / 4) - m / 2 * (1 - γ) - lam := by linarith
    have heig : (tdRegMat (PhiSharp3 γ) (distSharp3 (m / 2)) PSharp3 γ lam).mulVec ![1, 0] =
        ((1 - m / 2) * (γ ^ 2 / 4) - m / 2 * (1 - γ) - lam) • ![1, 0] := by
      rw [tdRegMat_sharp3 γ lam (m / 2) hγ, diag_mulVec_e0]
    have hq : 0 < (![1, 0] : Fin 2 → ℝ) ⬝ᵥ
        (tdRegMat (PhiSharp3 γ) (distSharp3 (m / 2)) PSharp3 γ lam).mulVec ![1, 0] := by
      rw [heig, dotProduct_smul, smul_eq_mul, ← eucNormSq_eq_dotProduct, eucNormSq_e0, mul_one]
      exact hc
    refine ⟨hc, heig, hq, fun η hη => ?_⟩
    have hpos : 0 < η * ((1 - m / 2) * (γ ^ 2 / 4) - m / 2 * (1 - γ) - lam) := mul_pos hη hc
    have hnorm : ∀ t : ℕ,
        eucNorm (regIter (tdRegMat (PhiSharp3 γ) (distSharp3 (m / 2)) PSharp3 γ lam) η ![1, 0] t) =
          (1 + η * ((1 - m / 2) * (γ ^ 2 / 4) - m / 2 * (1 - γ) - lam)) ^ t := by
      intro t
      rw [regIter_eigenvector _ η _ _ heig t,
        eucNorm_smul_of_nonneg (pow_nonneg (by linarith) t), eucNorm_e0, mul_one]
    refine ⟨hnorm, ?_⟩
    simp_rw [hnorm]
    exact tendsto_pow_atTop_atTop_of_one_lt (by linarith)
  · constructor
    · intro h
      by_contra hcon
      have hle : lam ≤ γ ^ 2 / 4 := not_lt.mp hcon
      have hlt := h 3 2 (PhiSharp3 γ) (distSharp3 0) PSharp3
        (eucNorm_PhiSharp3 γ hγ) (distSharp3_nonneg 0 le_rfl zero_le_one)
        (distSharp3_sum 0) PSharp3_isRowStochastic ![1, 0] e0_ne_zero
      rw [hquad0] at hlt
      linarith
    · intro hlam N d Φ dist P hΦ hd hsum hP w hw
      exact (unit_sphere_td_universal_bound_and_decay Φ dist P γ lam hΦ hd hsum hP hγ0 hγ1).2.2
        hlam |>.1 w hw

/-- 3. Stability-vs-bias cliff on the trivial 1-state on-policy chain (`Ψ = [1]`, `P = [1]`,
    `dist = [1]`, `r = [1]`):
    - for every `γ ∈ (0, 1)` and stabilizing ridge parameter `λ ≥ γ²/4`, the unique unregularized
      TD fixed point is `w*_0 = 1 / (1 - γ)` and the unique ridge-regularized TD fixed point is
      `w*_λ = 1 / (1 - γ + λ)`, incurring exact relative shrinkage bias
      `(w*_0 - w*_λ) / w*_0 = λ / (1 - γ + λ) ≥ γ² / (γ² + 4 (1 - γ))`;
    - at `γ = 99 / 100`, every stabilizing `λ ≥ (99/100)² / 4` incurs relative bias at least
      `9801 / 10201` (`≈ 96.08%`, strictly exceeding `96 / 100`). -/
theorem stability_vs_bias_cliff :
    (∀ s, eucNorm (Psi1 s) = 1) ∧
    IsRowStochastic P1 ∧
    (∀ s, 0 < dist1 s) ∧
    (∑ s, dist1 s = 1) ∧
    dist1 ᵥ* P1 = dist1 ∧
    (∀ (γ lam : ℝ), 0 < γ → γ < 1 → γ ^ 2 / 4 ≤ lam →
      let b1 := Psi1.transpose.mulVec ((Matrix.diagonal dist1).mulVec r1)
      let w0 := 1 / (1 - γ)
      let wLam := 1 / (1 - γ + lam)
      (∀ w : Fin 1 → ℝ, (tdRegMat Psi1 dist1 P1 γ 0).mulVec w + b1 = 0 ↔ w = ![w0]) ∧
      (∀ w : Fin 1 → ℝ, (tdRegMat Psi1 dist1 P1 γ lam).mulVec w + b1 = 0 ↔ w = ![wLam]) ∧
      (w0 - wLam) / w0 = lam / (1 - γ + lam) ∧
      γ ^ 2 / (γ ^ 2 + 4 * (1 - γ)) ≤ (w0 - wLam) / w0) ∧
    (∀ lam : ℝ, (99 / 100 : ℝ) ^ 2 / 4 ≤ lam →
      let w0 : ℝ := 1 / (1 - 99 / 100)
      let wLam : ℝ := 1 / (1 - 99 / 100 + lam)
      9801 / 10201 ≤ (w0 - wLam) / w0 ∧ 96 / 100 < (w0 - wLam) / w0) := by
  have hPsi1 : ∀ s, eucNorm (Psi1 s) = 1 := fun s => by
    fin_cases s
    simp [eucNorm, eucNormSq, Psi1]
  have hP1 : IsRowStochastic P1 := ⟨fun i j => by fin_cases i; fin_cases j; simp [P1],
    fun i => by fin_cases i; simp [P1]⟩
  have hdist1_pos : ∀ s, 0 < dist1 s := fun s => by fin_cases s; simp [dist1]
  have hdist1_sum : ∑ s, dist1 s = 1 := by simp [dist1]
  have hdist1_stat : dist1 ᵥ* P1 = dist1 := by
    funext j
    fin_cases j
    rw [Matrix.vecMul_apply_eq_sum]
    simp [dist1, P1]
  have hfp : ∀ (γ lam : ℝ), γ < 1 → 0 ≤ lam →
      let b1 := Psi1.transpose.mulVec ((Matrix.diagonal dist1).mulVec r1)
      ∀ w : Fin 1 → ℝ,
        (tdRegMat Psi1 dist1 P1 γ lam).mulVec w + b1 = 0 ↔ w = ![1 / (1 - γ + lam)] := by
    intro γ lam hγ1 hlam0 b1 w
    have hdenom : 0 < 1 - γ + lam := by linarith
    have heq0 : ((tdRegMat Psi1 dist1 P1 γ lam).mulVec w + b1) 0 = (γ - 1 - lam) * w 0 + 1 := by
      have hT : Psi1ᵀ 0 0 = 1 := rfl
      simp only [Pi.add_apply, tdRegMat_mulVec, sandwich_mulVec, b1]
      simp only [Pi.sub_apply, Pi.smul_apply, smul_eq_mul, Matrix.mulVec, dotProduct,
        Fin.sum_univ_one, hT]
      simp [Psi1, dist1, P1, r1]
      ring
    constructor
    · intro h
      have h0 : ((tdRegMat Psi1 dist1 P1 γ lam).mulVec w + b1) 0 = 0 := congrFun h 0
      rw [heq0] at h0
      funext i
      fin_cases i
      show w 0 = 1 / (1 - γ + lam)
      rw [eq_div_iff hdenom.ne']
      linarith
    · intro h
      subst h
      funext i
      fin_cases i
      show ((tdRegMat Psi1 dist1 P1 γ lam).mulVec ![1 / (1 - γ + lam)] + b1) 0 = 0
      rw [heq0]
      show (γ - 1 - lam) * (1 / (1 - γ + lam)) + 1 = 0
      field_simp [hdenom.ne']
      ring
  have hgen : ∀ (γ lam : ℝ), 0 < γ → γ < 1 → γ ^ 2 / 4 ≤ lam →
      let b1 := Psi1.transpose.mulVec ((Matrix.diagonal dist1).mulVec r1)
      let w0 := 1 / (1 - γ)
      let wLam := 1 / (1 - γ + lam)
      (∀ w : Fin 1 → ℝ, (tdRegMat Psi1 dist1 P1 γ 0).mulVec w + b1 = 0 ↔ w = ![w0]) ∧
      (∀ w : Fin 1 → ℝ, (tdRegMat Psi1 dist1 P1 γ lam).mulVec w + b1 = 0 ↔ w = ![wLam]) ∧
      (w0 - wLam) / w0 = lam / (1 - γ + lam) ∧
      γ ^ 2 / (γ ^ 2 + 4 * (1 - γ)) ≤ (w0 - wLam) / w0 := by
    intro γ lam hγ0 hγ1 hlam
    dsimp only
    have hlam0 : 0 ≤ lam := le_trans (by positivity) hlam
    have h1g : 0 < 1 - γ := by linarith
    have h1gl : 0 < 1 - γ + lam := by linarith
    have hden2 : 0 < γ ^ 2 + 4 * (1 - γ) := by nlinarith
    have hfp0 : ∀ w : Fin 1 → ℝ,
        (tdRegMat Psi1 dist1 P1 γ 0).mulVec w +
          Psi1.transpose.mulVec ((Matrix.diagonal dist1).mulVec r1) = 0 ↔
          w = ![1 / (1 - γ)] := by
      simpa using hfp γ 0 hγ1 le_rfl
    have hbias : (1 / (1 - γ) - 1 / (1 - γ + lam)) / (1 / (1 - γ)) = lam / (1 - γ + lam) := by
      field_simp [h1g.ne', h1gl.ne']
      ring
    have hlower : γ ^ 2 / (γ ^ 2 + 4 * (1 - γ)) ≤
        (1 / (1 - γ) - 1 / (1 - γ + lam)) / (1 / (1 - γ)) := by
      rw [hbias, div_le_div_iff₀ hden2 h1gl]
      nlinarith
    exact ⟨hfp0, hfp γ lam hγ1 hlam0, hbias, hlower⟩
  refine ⟨hPsi1, hP1, hdist1_pos, hdist1_sum, hdist1_stat, hgen, ?_⟩
  intro lam hlam
  dsimp only
  have h99 := (hgen (99 / 100) lam (by norm_num) (by norm_num) hlam).2.2.2
  have heval : (99 / 100 : ℝ) ^ 2 / ((99 / 100 : ℝ) ^ 2 + 4 * (1 - 99 / 100)) = 9801 / 10201 := by
    norm_num
  rw [heval] at h99
  exact ⟨h99, lt_of_lt_of_le (by norm_num) h99⟩

/-- 4. Proximal-anchor outer-loop divergence on `PhiSharp3`:
    for every `γ ∈ (0, 1]` and `λ > γ²/4`, anchoring the TD update via `λ (w - w_old)` on
    `(PhiSharp3 γ, distSharp3 0, PSharp3)` stabilizes the inner operator `A_0 - λ I = A_λ < 0`
    (strictly negative definite and strictly Hurwitz) so every inner subproblem
    `A_0 w_new - λ (w_new - w_old) = 0` has a unique solution, yet the outer proximal map acts
    on the attaining eigenmode `v = (1, 0)` with multiplier `μ = λ / (λ - γ²/4) > 1`; hence the
    unique sequence of repeated proximal updates initialized at `w_0 = (1, 0)` satisfies
    `w_t = μ^t • (1, 0)` and diverges geometrically (`‖w_t‖₂ = μ^t → +∞`). -/
theorem proximal_anchor_outer_divergence (γ lam : ℝ) (hγ0 : 0 < γ) (hγ1 : γ ≤ 1)
    (hlam : γ ^ 2 / 4 < lam) :
    let A0 := tdRegMat (PhiSharp3 γ) (distSharp3 0) PSharp3 γ 0
    let Alam := tdRegMat (PhiSharp3 γ) (distSharp3 0) PSharp3 γ lam
    let v : Fin 2 → ℝ := ![1, 0]
    let μ : ℝ := lam / (lam - γ ^ 2 / 4)
    (∀ w : Fin 2 → ℝ, w ≠ 0 → w ⬝ᵥ Alam.mulVec w < 0) ∧
    (∀ (z : ℂ) (u : Fin 2 → ℂ), u ≠ 0 → (realToComplexMat Alam).mulVec u = z • u → z.re < 0) ∧
    1 < μ ∧
    (∀ w_old : Fin 2 → ℝ, ∃! w_new : Fin 2 → ℝ, A0.mulVec w_new - lam • (w_new - w_old) = 0) ∧
    (∀ c : ℝ, A0.mulVec ((μ * c) • v) - lam • ((μ * c) • v - c • v) = 0) ∧
    (∃ w : ℕ → Fin 2 → ℝ,
      w 0 = v ∧
      (∀ t : ℕ, A0.mulVec (w (t + 1)) - lam • (w (t + 1) - w t) = 0) ∧
      (∀ w' : ℕ → Fin 2 → ℝ,
        w' 0 = v → (∀ t : ℕ, A0.mulVec (w' (t + 1)) - lam • (w' (t + 1) - w' t) = 0) →
        w' = w) ∧
      (∀ t : ℕ, w t = μ ^ t • v ∧ eucNorm (w t) = μ ^ t) ∧
      Filter.Tendsto (fun t : ℕ => eucNorm (w t)) Filter.atTop Filter.atTop) := by
  intro A0 Alam v μ
  have hγ : γ ^ 2 ≤ 4 := by nlinarith
  have hstab := (unit_sphere_td_universal_bound_and_decay (PhiSharp3 γ) (distSharp3 0) PSharp3
    γ lam (eucNorm_PhiSharp3 γ hγ) (distSharp3_nonneg 0 le_rfl zero_le_one)
    (distSharp3_sum 0) PSharp3_isRowStochastic hγ0.le hγ1).2.2 hlam
  have hA0 : A0 = Matrix.diagonal ![γ ^ 2 / 4, γ ^ 2 / 4 - 1] := by
    simpa [A0] using tdRegMat_sharp3_zero γ 0 hγ
  have hd0 : 0 < lam - γ ^ 2 / 4 := by linarith
  have hd1 : 0 < lam + 1 - γ ^ 2 / 4 := by linarith
  have hμ_gt1 : 1 < μ := (one_lt_div hd0).mpr (by nlinarith [sq_pos_of_pos hγ0])
  have hprox_iff : ∀ w_old w_new : Fin 2 → ℝ,
      A0.mulVec w_new - lam • (w_new - w_old) = 0 ↔
        w_new = ![lam / (lam - γ ^ 2 / 4) * w_old 0, lam / (lam + 1 - γ ^ 2 / 4) * w_old 1] := by
    intro w_old w_new
    have hc0 : (A0.mulVec w_new - lam • (w_new - w_old)) 0 =
        -((lam - γ ^ 2 / 4) * w_new 0 - lam * w_old 0) := by
      rw [hA0]
      simp
      ring
    have hc1 : (A0.mulVec w_new - lam • (w_new - w_old)) 1 =
        -((lam + 1 - γ ^ 2 / 4) * w_new 1 - lam * w_old 1) := by
      rw [hA0]
      simp
      ring
    constructor
    · intro h
      have h0 : (A0.mulVec w_new - lam • (w_new - w_old)) 0 = 0 := congrFun h 0
      have h1 : (A0.mulVec w_new - lam • (w_new - w_old)) 1 = 0 := congrFun h 1
      rw [hc0] at h0
      rw [hc1] at h1
      funext i
      fin_cases i
      · show w_new 0 = lam / (lam - γ ^ 2 / 4) * w_old 0
        rw [div_mul_eq_mul_div, eq_div_iff hd0.ne']
        linarith
      · show w_new 1 = lam / (lam + 1 - γ ^ 2 / 4) * w_old 1
        rw [div_mul_eq_mul_div, eq_div_iff hd1.ne']
        linarith
    · intro h
      subst h
      funext i
      fin_cases i
      · show (A0.mulVec _ - lam • (_ - w_old)) 0 = 0
        rw [hc0]
        show -((lam - γ ^ 2 / 4) * (lam / (lam - γ ^ 2 / 4) * w_old 0) - lam * w_old 0) = 0
        rw [← mul_assoc, mul_div_cancel₀ _ hd0.ne']
        ring
      · show (A0.mulVec _ - lam • (_ - w_old)) 1 = 0
        rw [hc1]
        show -((lam + 1 - γ ^ 2 / 4) * (lam / (lam + 1 - γ ^ 2 / 4) * w_old 1) - lam * w_old 1) = 0
        rw [← mul_assoc, mul_div_cancel₀ _ hd1.ne']
        ring
  have hexuniq : ∀ w_old : Fin 2 → ℝ,
      ∃! w_new : Fin 2 → ℝ, A0.mulVec w_new - lam • (w_new - w_old) = 0 := by
    intro w_old
    refine ⟨![lam / (lam - γ ^ 2 / 4) * w_old 0, lam / (lam + 1 - γ ^ 2 / 4) * w_old 1],
      (hprox_iff w_old _).mpr rfl, fun y hy => (hprox_iff w_old y).mp hy⟩
  have heigen_step : ∀ c : ℝ, A0.mulVec ((μ * c) • v) - lam • ((μ * c) • v - c • v) = 0 := by
    intro c
    rw [hprox_iff]
    funext i
    fin_cases i <;> simp [v, μ]
  refine ⟨hstab.1, hstab.2.1, hμ_gt1, hexuniq, heigen_step, ?_⟩
  refine ⟨fun t => μ ^ t • v, by simp, fun t => ?_, ?_, fun t => ⟨rfl, ?_⟩, ?_⟩
  · dsimp only
    rw [pow_succ']
    exact heigen_step (μ ^ t)
  · intro w' hw0 hwstep
    funext t
    induction t with
    | zero => simpa using hw0
    | succ t ih =>
      have h1 := (hprox_iff (w' t) (w' (t + 1))).mp (hwstep t)
      have h2 : A0.mulVec (μ ^ (t + 1) • v) - lam • (μ ^ (t + 1) • v - μ ^ t • v) = 0 := by
        rw [pow_succ']
        exact heigen_step (μ ^ t)
      have h3 := (hprox_iff (μ ^ t • v) (μ ^ (t + 1) • v)).mp h2
      rw [ih] at h1
      exact h1.trans h3.symm
  · rw [eucNorm_smul_of_nonneg (pow_nonneg (by linarith) t), eucNorm_e0, mul_one]
  · have hfn : (fun t : ℕ => eucNorm (μ ^ t • v)) = fun t : ℕ => μ ^ t := by
      funext t
      rw [eucNorm_smul_of_nonneg (pow_nonneg (by linarith) t), eucNorm_e0, mul_one]
    rw [hfn]
    exact tendsto_pow_atTop_atTop_of_one_lt hμ_gt1

end

end ComparatorChallenges.UnitSphereTDSharpness
