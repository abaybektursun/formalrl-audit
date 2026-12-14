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
  sorry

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
  sorry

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
  sorry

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
  sorry

end

end ComparatorChallenges.UnitSphereTDSharpness
