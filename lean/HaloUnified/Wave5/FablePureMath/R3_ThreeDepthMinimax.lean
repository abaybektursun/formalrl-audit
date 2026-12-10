import Mathlib.Analysis.InnerProductSpace.PiL2
import Mathlib.Tactic

/-!
# F1.3 — Three-Depth Minimax Extrapolation Strictly Beats Two-Depth (`Theorem-Ref` Part B, `Refutation-Case`)

Formalizes the exact two-depth and three-depth minimax extrapolation laws from
`Theorem-Ref-contractivity-extrapolation-halting` (Part B §§3–4, Thm B1, Thm B5, Cor B3) and
refutes the heuristic that multi-depth observation cannot help for non-expansive or expansive
blocks (`Λ ≥ 1`, `Refutation-Case`):

1. **Two-Depth Tight Minimax Theorem (`twoDepth_extrapolation_upper`, `twoDepth_weighted_minimax`,
   `twoDepth_exact_attainment`)**:
   - Universal upper bound in any real normed space `E`:
     `d_{P+k} ≤ a_k d_P + b_k d_{P-1}`, `a_k = ∑_{j=0}^k Λ^j`, `b_k = ∑_{j=1}^k Λ^j`.
   - Exact minimax optimization over two-depth weights `(w_{P-1}, w_P)`:
     `a_k² / w_P + b_k² / w_{P-1} = (a_k + b_k)² + (a_k w_{P-1} - b_k w_P)² / (w_{P-1} w_P) ≥ (a_k + b_k)²`,
     with optimal split `w_P : w_{P-1} = a_k : b_k` and minimax value `ε (a_k + b_k)` (`ε (1 + 2 Λ)`
     for `k = 1`).
   - Exact worst-case attainment via a 1D `Λ`-Lipschitz affine map for every `(w_{P-1}, w_P)`.
2. **Three-Depth Exact Minimax Theorem (`threeDepth_k1_sos_certificate`, `threeDepth_k1_upper_bound`,
   `threeDepth_planar_similarity_exact_attainment`, `threeDepth_even_k_upper_bound`)**:
   - Exact sum-of-squares / Lagrange-multiplier certificate identity in **every** real inner
     product space `H` for `k = 1`, yielding optimal weights
     `w* = (Λ², Λ², 1 + 2 Λ²) / (1 + 4 Λ²)` and exact upper bound `ε √(1 + 4 Λ²)`.
   - Single explicit planar reflection similarity `Φ(x) = Λ M x + ε (1, Λ)` on `ℝ²` that is
     simultaneously extremal for **all** `k ≥ 1` (attaining `ε √(1 + 4 Λ²)` at `k = 1`,
     `ε (1 + 2 ∑_{j=1}^q Λ^{2j})` at even `k = 2q`, and `ε √(1 + 4 T_q²)` at odd `k = 2q - 1`).
3. **Strict Beat for Every `Λ > 0` (`threeDepth_strictly_beats_twoDepth`,
   `threeDepth_strictly_beats_twoDepth_all_k`, `threeDepth_beats_twoDepth_concrete`)**:
   - `√(1 + 4 Λ²) < 1 + 2 Λ` for **every** `Λ > 0` (contractive, non-expansive, and expansive!),
     with exact squared gap `4 Λ > 0` and exact ratio bracket `[1/√2, 1)` attaining its global
     minimum `1/√2` at `Λ = 1/2`.
   - Concrete refutations at `Λ = 1` (`√5 < 3`), `Λ = 3/2` (`√10 < 4`), and an expansive map's
     measured expansion `Λ = 426/100`.
-/

namespace PureMathWave5.R3_Mini

open scoped RealInnerProductSpace BigOperators

/-! ### 1. Extrapolation Polynomial Coefficients -/

/-- Two-depth terminal coefficient `a_k(Λ) = ∑_{j=0}^k Λ^j`. -/
def aCoeff (Λ : ℝ) (k : ℕ) : ℝ :=
  ∑ j ∈ Finset.range (k + 1), Λ ^ j

/-- Two-depth penultimate coefficient `b_k(Λ) = ∑_{j=1}^k Λ^j`. -/
def bCoeff (Λ : ℝ) (k : ℕ) : ℝ :=
  ∑ j ∈ Finset.range k, Λ ^ (j + 1)

/-- Even-stride squared sum `σ_q(Λ) = ∑_{i=0}^{q-1} Λ^{2i}`. -/
def sigmaCoeff (Λ : ℝ) (q : ℕ) : ℝ :=
  ∑ i ∈ Finset.range q, Λ ^ (2 * i)

/-- Odd-`k` three-depth coefficient `T_q(Λ) = Λ σ_q(Λ) = Λ + Λ³ + … + Λ^{2q-1}`. -/
def oddTCoeff (Λ : ℝ) (q : ℕ) : ℝ :=
  Λ * sigmaCoeff Λ q

lemma aCoeff_eq_one_add_bCoeff (Λ : ℝ) (k : ℕ) : aCoeff Λ k = 1 + bCoeff Λ k := by
  unfold aCoeff bCoeff
  rw [Finset.sum_range_succ', pow_zero, add_comm]

lemma aCoeff_one (Λ : ℝ) : aCoeff Λ 1 = 1 + Λ := by
  simp [aCoeff, Finset.sum_range_succ]

lemma bCoeff_one (Λ : ℝ) : bCoeff Λ 1 = Λ := by
  simp [bCoeff]

lemma bCoeff_pos {Λ : ℝ} (hΛ : 0 < Λ) {k : ℕ} (hk : 1 ≤ k) : 0 < bCoeff Λ k := by
  obtain ⟨m, rfl⟩ := Nat.exists_eq_succ_of_ne_zero (by omega : k ≠ 0)
  unfold bCoeff
  rw [Finset.sum_range_succ']
  have hnn : 0 ≤ ∑ j ∈ Finset.range m, Λ ^ (j + 1 + 1) :=
    Finset.sum_nonneg fun j _ => pow_nonneg hΛ.le _
  linarith [show Λ ^ (0 + 1) = Λ by simp]

lemma aCoeff_pos {Λ : ℝ} (hΛ : 0 ≤ Λ) (k : ℕ) : 0 < aCoeff Λ k := by
  rw [aCoeff_eq_one_add_bCoeff]
  have hnn : 0 ≤ bCoeff Λ k := Finset.sum_nonneg fun j _ => pow_nonneg hΛ _
  linarith

/-! ### 2. Two-Depth Tight Minimax Theorem (`Theorem-Ref` Thm B1) -/

/-- Chain Lipschitz lemma (`Theorem-Ref` Lemma 1.1): iterating a `Λ`-Lipschitz map `m` times scales
pairwise distances by at most `Λ^m`. -/
lemma iterate_lipschitz_chain {E : Type*} [PseudoMetricSpace E]
    {Φ : E → E} {Λ : ℝ} (hΛ : 0 ≤ Λ)
    (hLip : ∀ x y : E, dist (Φ x) (Φ y) ≤ Λ * dist x y) (x y : E) (m : ℕ) :
    dist (Φ^[m] x) (Φ^[m] y) ≤ Λ ^ m * dist x y := by
  induction m with
  | zero => simp
  | succ n ih =>
    rw [Function.iterate_succ_apply', Function.iterate_succ_apply', pow_succ']
    calc
      dist (Φ (Φ^[n] x)) (Φ (Φ^[n] y)) ≤ Λ * dist (Φ^[n] x) (Φ^[n] y) := hLip _ _
      _ ≤ Λ * (Λ ^ n * dist x y) := mul_le_mul_of_nonneg_left ih hΛ
      _ = Λ * Λ ^ n * dist x y := by ring

/-- **Theorem-Ref Theorem B1(1) (Universal Two-Depth Extrapolation Inequality).**
For any `Λ`-Lipschitz operator `Φ` on a metric space `E`, any trajectory `u_l = Φ^[l] u₀`,
any target `y*`, and any `P ≥ 1`, `k ≥ 0`:
`d_{P+k} ≤ a_k(Λ) d_P + b_k(Λ) d_{P-1}`. -/
theorem twoDepth_extrapolation_upper {E : Type*} [PseudoMetricSpace E]
    {Φ : E → E} {Λ : ℝ} (hΛ : 0 ≤ Λ)
    (hLip : ∀ x y : E, dist (Φ x) (Φ y) ≤ Λ * dist x y)
    (u₀ yStar : E) {P : ℕ} (hP : 1 ≤ P) (k : ℕ) :
    dist (Φ^[P + k] u₀) yStar ≤
      aCoeff Λ k * dist (Φ^[P] u₀) yStar + bCoeff Λ k * dist (Φ^[P - 1] u₀) yStar := by
  have hstep_base : dist (Φ^[P] u₀) (Φ^[P - 1] u₀) ≤
      dist (Φ^[P] u₀) yStar + dist (Φ^[P - 1] u₀) yStar := by
    rw [dist_comm (Φ^[P - 1] u₀) yStar]
    exact dist_triangle (Φ^[P] u₀) yStar (Φ^[P - 1] u₀)
  have htele : dist (Φ^[P + k] u₀) (Φ^[P] u₀) ≤
      bCoeff Λ k * dist (Φ^[P] u₀) (Φ^[P - 1] u₀) := by
    induction k with
    | zero => simp [bCoeff]
    | succ m ih =>
      unfold bCoeff
      rw [Finset.sum_range_succ, add_mul]
      have htri : dist (Φ^[P + (m + 1)] u₀) (Φ^[P] u₀) ≤
          dist (Φ^[P + (m + 1)] u₀) (Φ^[P + m] u₀) + dist (Φ^[P + m] u₀) (Φ^[P] u₀) :=
        dist_triangle _ _ _
      have hjump : dist (Φ^[P + (m + 1)] u₀) (Φ^[P + m] u₀) ≤
          Λ ^ (m + 1) * dist (Φ^[P] u₀) (Φ^[P - 1] u₀) := by
        have h1 : Φ^[P + (m + 1)] u₀ = Φ^[m + 1] (Φ^[P] u₀) := by
          rw [Nat.add_comm P (m + 1), Function.iterate_add_apply]
        have h2 : Φ^[P + m] u₀ = Φ^[m + 1] (Φ^[P - 1] u₀) := by
          have hidx : P + m = (m + 1) + (P - 1) := by omega
          rw [hidx, Function.iterate_add_apply]
        rw [h1, h2]
        exact iterate_lipschitz_chain hΛ hLip _ _ (m + 1)
      have hb_eq : ∑ j ∈ Finset.range m, Λ ^ (j + 1) = bCoeff Λ m := rfl
      rw [hb_eq]
      linarith
  have hfinal : dist (Φ^[P + k] u₀) yStar ≤
      dist (Φ^[P + k] u₀) (Φ^[P] u₀) + dist (Φ^[P] u₀) yStar := dist_triangle _ _ _
  have hb_nn : 0 ≤ bCoeff Λ k := Finset.sum_nonneg fun j _ => pow_nonneg hΛ _
  rw [aCoeff_eq_one_add_bCoeff]
  nlinarith

/-- **Theorem-Ref Theorem B1(3)–(5) (Two-Depth Weighted Cauchy-Schwarz Bound, Exact Minimax
Optimum, and Exact Sub-Optimality Identity).**
For any `Λ > 0, k ≥ 1, ε ≥ 0`, and simplex weights `w₁ > 0, w₂ > 0` (`w₁ + w₂ = 1`):
1. `w₁ d₁² + w₂ d₂² ≤ ε²` implies `(a_k d₂ + b_k d₁)² ≤ ε² (a_k² / w₂ + b_k² / w₁)`.
2. Exact excess formula:
   `a_k² / w₂ + b_k² / w₁ = (a_k + b_k)² + (a_k w₁ - b_k w₂)² / (w₁ w₂) ≥ (a_k + b_k)²`,
   with equality at `w₂* = a_k / (a_k + b_k)`, `w₁* = b_k / (a_k + b_k)`. -/
theorem twoDepth_weighted_minimax {Λ : ℝ} (hΛ : 0 < Λ) {k : ℕ} (hk : 1 ≤ k)
    {w₁ w₂ : ℝ} (hw₁ : 0 < w₁) (hw₂ : 0 < w₂) (hwsum : w₁ + w₂ = 1) :
    (∀ d₁ d₂ ε : ℝ, w₁ * d₁ ^ 2 + w₂ * d₂ ^ 2 ≤ ε ^ 2 →
      (aCoeff Λ k * d₂ + bCoeff Λ k * d₁) ^ 2 ≤
        ε ^ 2 * (aCoeff Λ k ^ 2 / w₂ + bCoeff Λ k ^ 2 / w₁)) ∧
    (aCoeff Λ k ^ 2 / w₂ + bCoeff Λ k ^ 2 / w₁ =
      (aCoeff Λ k + bCoeff Λ k) ^ 2 +
        (aCoeff Λ k * w₁ - bCoeff Λ k * w₂) ^ 2 / (w₁ * w₂)) ∧
    ((aCoeff Λ k + bCoeff Λ k) ^ 2 ≤ aCoeff Λ k ^ 2 / w₂ + bCoeff Λ k ^ 2 / w₁) := by
  set a := aCoeff Λ k
  set b := bCoeff Λ k
  have hcs : ∀ d₁ d₂ ε : ℝ, w₁ * d₁ ^ 2 + w₂ * d₂ ^ 2 ≤ ε ^ 2 →
      (a * d₂ + b * d₁) ^ 2 ≤ ε ^ 2 * (a ^ 2 / w₂ + b ^ 2 / w₁) := by
    intro d₁ d₂ ε hloss
    have hcoeff_nn : 0 ≤ a ^ 2 / w₂ + b ^ 2 / w₁ := by positivity
    have hident :
        (w₁ * d₁ ^ 2 + w₂ * d₂ ^ 2) * (a ^ 2 / w₂ + b ^ 2 / w₁) - (a * d₂ + b * d₁) ^ 2 =
          (a * w₁ * d₁ - b * w₂ * d₂) ^ 2 / (w₁ * w₂) := by
      field_simp [hw₁.ne', hw₂.ne']
      ring
    have hsq_nn : 0 ≤ (a * w₁ * d₁ - b * w₂ * d₂) ^ 2 / (w₁ * w₂) := by positivity
    nlinarith [mul_le_mul_of_nonneg_right hloss hcoeff_nn]
  have hexcess : a ^ 2 / w₂ + b ^ 2 / w₁ =
      (a + b) ^ 2 + (a * w₁ - b * w₂) ^ 2 / (w₁ * w₂) := by
    have h1 : w₁ = 1 - w₂ := by linarith
    subst h1
    field_simp [hw₁.ne', hw₂.ne']
    ring
  refine ⟨hcs, hexcess, ?_⟩
  rw [hexcess]
  have hnn : 0 ≤ (a * w₁ - b * w₂) ^ 2 / (w₁ * w₂) := by positivity
  linarith

/-- **Theorem-Ref Theorem B1(2)–(4) (Exact Worst-Case Attainment of the Two-Depth Bound).**
For every `Λ > 0`, `P ≥ 1`, `k ≥ 1`, `ε > 0`, and every two-depth weighting `w₁, w₂ > 0`
(`w₁ + w₂ = 1`), there exists an exact `Λ`-Lipschitz 1D affine operator `Φ : ℝ → ℝ` and
initial state `u₀ : ℝ` (with target `y* = 0`) satisfying:
1. `w₁ * (Φ^[P - 1] u₀)² + w₂ * (Φ^[P] u₀)² = ε²`, and
2. `|Φ^[P + k] u₀| = ε * √(a_k² / w₂ + b_k² / w₁) ≥ ε * (a_k + b_k)`.
In particular, for `k = 1`, **every** two-depth weighting suffers worst-case error at least
`ε (1 + 2 Λ)`. -/
theorem twoDepth_exact_attainment {Λ : ℝ} (hΛ : 0 < Λ) {P k : ℕ} (hP : 1 ≤ P) (hk : 1 ≤ k)
    {ε : ℝ} (hε : 0 < ε) {w₁ w₂ : ℝ} (hw₁ : 0 < w₁) (hw₂ : 0 < w₂) (hwsum : w₁ + w₂ = 1) :
    ∃ (Φ : ℝ → ℝ) (u₀ : ℝ),
      (∀ x y : ℝ, dist (Φ x) (Φ y) = Λ * dist x y) ∧
      w₁ * (Φ^[P - 1] u₀) ^ 2 + w₂ * (Φ^[P] u₀) ^ 2 = ε ^ 2 ∧
      |Φ^[P + k] u₀| = ε * Real.sqrt (aCoeff Λ k ^ 2 / w₂ + bCoeff Λ k ^ 2 / w₁) ∧
      ε * (aCoeff Λ k + bCoeff Λ k) ≤ |Φ^[P + k] u₀| := by
  set a := aCoeff Λ k
  set b := bCoeff Λ k
  have ha : 0 < a := aCoeff_pos hΛ.le k
  have hb : 0 < b := bCoeff_pos hΛ hk
  set D : ℝ := a ^ 2 / w₂ + b ^ 2 / w₁
  have hD_pos : 0 < D := by positivity
  set sD : ℝ := Real.sqrt D
  have hsD_pos : 0 < sD := Real.sqrt_pos.mpr hD_pos
  set d₂ : ℝ := ε * (a / w₂) / sD
  set d₁ : ℝ := ε * (b / w₁) / sD
  have hd₂_pos : 0 < d₂ := by positivity
  have hd₁_pos : 0 < d₁ := by positivity
  set c : ℝ := d₂ + Λ * d₁
  let Φ : ℝ → ℝ := fun x => Λ * x + c
  have hLip : ∀ x y : ℝ, dist (Φ x) (Φ y) = Λ * dist x y := by
    intro x y
    rw [Real.dist_eq, Real.dist_eq]
    have hsub : Φ x - Φ y = Λ * (x - y) := by dsimp only [Φ]; ring
    rw [hsub, abs_mul, abs_of_pos hΛ]
  -- Explicit inverse `Φ⁻¹(y) = (y - c) / Λ` pulls `-d₁` back `P - 1` steps to `u₀`!
  let Φinv : ℝ → ℝ := fun y => (y - c) / Λ
  have hright_inv : ∀ y : ℝ, Φ (Φinv y) = y := by
    intro y; dsimp only [Φ, Φinv]; field_simp [hΛ.ne']; ring
  have hiter_inv : ∀ (n : ℕ) (y : ℝ), Φ^[n] (Φinv^[n] y) = y := by
    intro n y
    induction n with
    | zero => rfl
    | succ m ih =>
      have h1 : Φinv^[m + 1] y = Φinv (Φinv^[m] y) := Function.iterate_succ_apply' _ _ _
      have h2 : Φ^[m + 1] (Φinv (Φinv^[m] y)) = Φ^[m] (Φ (Φinv (Φinv^[m] y))) :=
        Function.iterate_succ_apply _ _ _
      rw [h1, h2, hright_inv, ih]
  set u₀ : ℝ := Φinv^[P - 1] (-d₁)
  have huPm1 : Φ^[P - 1] u₀ = -d₁ := hiter_inv (P - 1) (-d₁)
  have huP : Φ^[P] u₀ = d₂ := by
    have hP_eq : P = (P - 1) + 1 := by omega
    rw [hP_eq, Function.iterate_succ_apply', huPm1]
    dsimp only [Φ, c]
    ring
  have hstep_k : ∀ m : ℕ, Φ^[m] d₂ = d₂ + bCoeff Λ m * (d₂ + d₁) := by
    intro m
    induction m with
    | zero => simp [bCoeff]
    | succ n ih =>
      rw [Function.iterate_succ_apply', ih]
      dsimp only [Φ, c]
      unfold bCoeff
      rw [Finset.sum_range_succ', pow_one]
      have hmul : ∑ j ∈ Finset.range n, Λ * Λ ^ (j + 1) =
          ∑ j ∈ Finset.range n, Λ ^ (j + 1 + 1) := by
        refine Finset.sum_congr rfl fun j _ => ?_
        ring
      rw [← Finset.mul_sum] at hmul
      calc
        Λ * (d₂ + (∑ j ∈ Finset.range n, Λ ^ (j + 1)) * (d₂ + d₁)) + (d₂ + Λ * d₁)
          = d₂ + (Λ * ∑ j ∈ Finset.range n, Λ ^ (j + 1) + Λ) * (d₂ + d₁) := by ring
        _ = d₂ + ((∑ j ∈ Finset.range n, Λ ^ (j + 1 + 1)) + Λ) * (d₂ + d₁) := by rw [hmul]
  have huPk : Φ^[P + k] u₀ = a * d₂ + b * d₁ := by
    have ha_eq : a = 1 + b := aCoeff_eq_one_add_bCoeff Λ k
    have hb_eq : bCoeff Λ k = b := rfl
    rw [Nat.add_comm, Function.iterate_add_apply, huP, hstep_k k, hb_eq, ha_eq]
    ring
  have hloss : w₁ * (-d₁) ^ 2 + w₂ * d₂ ^ 2 = ε ^ 2 := by
    have hsD_sq : sD ^ 2 = D := Real.sq_sqrt hD_pos.le
    dsimp only [d₁, d₂]
    field_simp [hw₁.ne', hw₂.ne', hsD_pos.ne']
    rw [hsD_sq]
    dsimp only [D]
    field_simp [hw₁.ne', hw₂.ne']
    ring
  have hval : a * d₂ + b * d₁ = ε * sD := by
    have hsD_sq : sD ^ 2 = D := Real.sq_sqrt hD_pos.le
    dsimp only [d₁, d₂]
    field_simp [hw₁.ne', hw₂.ne', hsD_pos.ne']
    rw [hsD_sq]
    dsimp only [D]
    field_simp [hw₁.ne', hw₂.ne']
  refine ⟨Φ, u₀, hLip, by rw [huPm1, huP]; exact hloss, ?_, ?_⟩
  · rw [huPk, hval, abs_of_pos (mul_pos hε hsD_pos)]
  · rw [huPk, hval, abs_of_pos (mul_pos hε hsD_pos)]
    have hmin := (twoDepth_weighted_minimax hΛ hk hw₁ hw₂ hwsum).2.2
    have hsqrt : a + b ≤ sD := by
      have h1 : Real.sqrt ((a + b) ^ 2) ≤ Real.sqrt D := Real.sqrt_le_sqrt hmin
      rwa [Real.sqrt_sq (by linarith)] at h1
    exact mul_le_mul_of_nonneg_left hsqrt hε.le

/-! ### 3. Three-Depth Exact Minimax Theorem (`Theorem-Ref` Thm B5) -/

/-- **Theorem-Ref Theorem B5 (`k = 1` Exact SOS / Multiplier Certificate Identity).**
In **every** real inner product space `H`, for every `Λ > 0` and arbitrary vectors
`u₁, u₂, u₃, u₄ ∈ H` (representing `u_{P-2} - y*, u_{P-1} - y*, u_P - y*, u_{P+1} - y*`):
```
Λ² ‖u₁‖² + Λ² ‖u₂‖² + (1 + 2Λ²) ‖u₃‖² - ‖u₄‖²
  = (Λ²/2) ‖u₁ + u₃‖²
  + (1/(2Λ²)) ‖u₄ - Λ² u₂ - (1 + Λ²) u₃‖²
  + (1/2) (Λ² ‖u₁ - u₃‖² - ‖u₂ - u₄‖²)
  + ((1 + Λ²)/(2Λ²)) (Λ² ‖u₂ - u₃‖² - ‖u₃ - u₄‖²).
```
Because the first two terms are non-negative squares and the last two brackets are non-negative
by the `Λ`-Lipschitz condition on `(u₁, u₃)` and `(u₂, u₃)`, this immediately certifies
`d_{P+1}² ≤ (1 + 4 Λ²) ∑ w*_l d_l²`! -/
theorem threeDepth_k1_sos_certificate
    {H : Type*} [NormedAddCommGroup H] [InnerProductSpace ℝ H]
    {Λ : ℝ} (hΛ : Λ ≠ 0) (u₁ u₂ u₃ u₄ : H) :
    Λ ^ 2 * ‖u₁‖ ^ 2 + Λ ^ 2 * ‖u₂‖ ^ 2 + (1 + 2 * Λ ^ 2) * ‖u₃‖ ^ 2 - ‖u₄‖ ^ 2 =
      (Λ ^ 2 / 2) * ‖u₁ + u₃‖ ^ 2
      + (1 / (2 * Λ ^ 2)) * ‖u₄ - (Λ ^ 2) • u₂ - (1 + Λ ^ 2) • u₃‖ ^ 2
      + (1 / 2) * (Λ ^ 2 * ‖u₁ - u₃‖ ^ 2 - ‖u₂ - u₄‖ ^ 2)
      + ((1 + Λ ^ 2) / (2 * Λ ^ 2)) * (Λ ^ 2 * ‖u₂ - u₃‖ ^ 2 - ‖u₃ - u₄‖ ^ 2) := by
  have h13_add : ‖u₁ + u₃‖ ^ 2 = ‖u₁‖ ^ 2 + 2 * ⟪u₁, u₃⟫ + ‖u₃‖ ^ 2 := norm_add_sq_real u₁ u₃
  have h13_sub : ‖u₁ - u₃‖ ^ 2 = ‖u₁‖ ^ 2 - 2 * ⟪u₁, u₃⟫ + ‖u₃‖ ^ 2 := norm_sub_sq_real u₁ u₃
  have h24_sub : ‖u₂ - u₄‖ ^ 2 = ‖u₂‖ ^ 2 - 2 * ⟪u₂, u₄⟫ + ‖u₄‖ ^ 2 := norm_sub_sq_real u₂ u₄
  have h23_sub : ‖u₂ - u₃‖ ^ 2 = ‖u₂‖ ^ 2 - 2 * ⟪u₂, u₃⟫ + ‖u₃‖ ^ 2 := norm_sub_sq_real u₂ u₃
  have h34_sub : ‖u₃ - u₄‖ ^ 2 = ‖u₃‖ ^ 2 - 2 * ⟪u₃, u₄⟫ + ‖u₄‖ ^ 2 := norm_sub_sq_real u₃ u₄
  have hres :
      ‖u₄ - (Λ ^ 2) • u₂ - (1 + Λ ^ 2) • u₃‖ ^ 2 =
        ‖u₄‖ ^ 2 + Λ ^ 4 * ‖u₂‖ ^ 2 + (1 + Λ ^ 2) ^ 2 * ‖u₃‖ ^ 2
        - 2 * Λ ^ 2 * ⟪u₂, u₄⟫ - 2 * (1 + Λ ^ 2) * ⟪u₃, u₄⟫
        + 2 * Λ ^ 2 * (1 + Λ ^ 2) * ⟪u₂, u₃⟫ := by
    rw [norm_sub_sq_real, norm_sub_sq_real,
      norm_smul, norm_smul, Real.norm_of_nonneg (sq_nonneg Λ),
      Real.norm_of_nonneg (by positivity : 0 ≤ 1 + Λ ^ 2),
      inner_sub_left, inner_smul_left, inner_smul_right, inner_smul_right, inner_smul_right,
      real_inner_comm u₄ u₂, real_inner_comm u₄ u₃]
    simp only [conj_trivial]
    ring
  rw [h13_add, h13_sub, h24_sub, h23_sub, h34_sub, hres]
  field_simp [hΛ]
  ring

/-- **Theorem-Ref Theorem B5 (`k = 1` Three-Depth Minimax Upper Bound).**
In **any** real inner product space `H`, for every `Λ > 0`, every `Λ`-Lipschitz `Φ : H → H`,
every `P ≥ 3`, and every trajectory `u_l = Φ^[l] u₀` with target `y*`:
the optimal three-depth weights
`w* = (Λ² / (1 + 4Λ²), Λ² / (1 + 4Λ²), (1 + 2Λ²) / (1 + 4Λ²))`
lie in the open simplex and guarantee `‖u_{P+1} - y*‖ ≤ ε √(1 + 4Λ²)` whenever
`∑ w*_l ‖u_l - y*‖² ≤ ε²`. -/
theorem threeDepth_k1_upper_bound
    {H : Type*} [NormedAddCommGroup H] [InnerProductSpace ℝ H]
    {Λ : ℝ} (hΛ : 0 < Λ) {Φ : H → H}
    (hLip : ∀ x y : H, ‖Φ x - Φ y‖ ≤ Λ * ‖x - y‖)
    (u₀ yStar : H) {P : ℕ} (hP : 3 ≤ P) {ε : ℝ} (hε : 0 ≤ ε) :
    let w₁ : ℝ := Λ ^ 2 / (1 + 4 * Λ ^ 2)
    let w₂ : ℝ := Λ ^ 2 / (1 + 4 * Λ ^ 2)
    let w₃ : ℝ := (1 + 2 * Λ ^ 2) / (1 + 4 * Λ ^ 2)
    (0 < w₁ ∧ 0 < w₂ ∧ 0 < w₃ ∧ w₁ + w₂ + w₃ = 1) ∧
    (w₁ * ‖Φ^[P - 2] u₀ - yStar‖ ^ 2 + w₂ * ‖Φ^[P - 1] u₀ - yStar‖ ^ 2 +
        w₃ * ‖Φ^[P] u₀ - yStar‖ ^ 2 ≤ ε ^ 2 →
      ‖Φ^[P + 1] u₀ - yStar‖ ≤ ε * Real.sqrt (1 + 4 * Λ ^ 2)) := by
  dsimp only
  have hden : 0 < 1 + 4 * Λ ^ 2 := by positivity
  refine ⟨⟨by positivity, by positivity, by positivity, ?_⟩, ?_⟩
  · field_simp [hden.ne']; ring
  · intro hloss
    set u₁ : H := Φ^[P - 2] u₀ - yStar
    set u₂ : H := Φ^[P - 1] u₀ - yStar
    set u₃ : H := Φ^[P] u₀ - yStar
    set u₄ : H := Φ^[P + 1] u₀ - yStar
    have hcert := threeDepth_k1_sos_certificate hΛ.ne' u₁ u₂ u₃ u₄
    have hL13 : 0 ≤ Λ ^ 2 * ‖u₁ - u₃‖ ^ 2 - ‖u₂ - u₄‖ ^ 2 := by
      have hdiff13 : u₁ - u₃ = Φ^[P - 2] u₀ - Φ^[P] u₀ := by dsimp only [u₁, u₃]; abel
      have hdiff24 : u₂ - u₄ = Φ (Φ^[P - 2] u₀) - Φ (Φ^[P] u₀) := by
        dsimp only [u₂, u₄]
        have h1 : P - 1 = (P - 2) + 1 := by omega
        have h2 : P + 1 = P + 1 := rfl
        rw [h1, Function.iterate_succ_apply', Function.iterate_succ_apply']
        abel
      rw [hdiff13, hdiff24]
      have hlip := hLip (Φ^[P - 2] u₀) (Φ^[P] u₀)
      have hsq : ‖Φ (Φ^[P - 2] u₀) - Φ (Φ^[P] u₀)‖ ^ 2 ≤ (Λ * ‖Φ^[P - 2] u₀ - Φ^[P] u₀‖) ^ 2 :=
        pow_le_pow_left₀ (norm_nonneg _) hlip 2
      rw [mul_pow] at hsq
      linarith
    have hL23 : 0 ≤ Λ ^ 2 * ‖u₂ - u₃‖ ^ 2 - ‖u₃ - u₄‖ ^ 2 := by
      have hdiff23 : u₂ - u₃ = Φ^[P - 1] u₀ - Φ^[P] u₀ := by dsimp only [u₂, u₃]; abel
      have hdiff34 : u₃ - u₄ = Φ (Φ^[P - 1] u₀) - Φ (Φ^[P] u₀) := by
        have h4 : Φ^[P + 1] u₀ = Φ (Φ^[P] u₀) := Function.iterate_succ_apply' _ _ _
        have h3 : Φ^[P] u₀ = Φ (Φ^[P - 1] u₀) := by
          conv_lhs => rw [show P = (P - 1) + 1 by omega]
          exact Function.iterate_succ_apply' _ _ _
        have h5 : u₃ - u₄ = Φ^[P] u₀ - Φ^[P + 1] u₀ := by dsimp only [u₃, u₄]; abel
        rw [h5, h4]
        congr 1
      rw [hdiff23, hdiff34]
      have hlip := hLip (Φ^[P - 1] u₀) (Φ^[P] u₀)
      have hsq : ‖Φ (Φ^[P - 1] u₀) - Φ (Φ^[P] u₀)‖ ^ 2 ≤ (Λ * ‖Φ^[P - 1] u₀ - Φ^[P] u₀‖) ^ 2 :=
        pow_le_pow_left₀ (norm_nonneg _) hlip 2
      rw [mul_pow] at hsq
      linarith
    have hterm1 : 0 ≤ (Λ ^ 2 / 2) * ‖u₁ + u₃‖ ^ 2 := by positivity
    have hterm2 : 0 ≤ (1 / (2 * Λ ^ 2)) * ‖u₄ - (Λ ^ 2) • u₂ - (1 + Λ ^ 2) • u₃‖ ^ 2 := by
      positivity
    have hterm3 : 0 ≤ (1 / 2) * (Λ ^ 2 * ‖u₁ - u₃‖ ^ 2 - ‖u₂ - u₄‖ ^ 2) := by positivity
    have hterm4 : 0 ≤ ((1 + Λ ^ 2) / (2 * Λ ^ 2)) * (Λ ^ 2 * ‖u₂ - u₃‖ ^ 2 - ‖u₃ - u₄‖ ^ 2) :=
      mul_nonneg (by positivity) hL23
    have hquad : ‖u₄‖ ^ 2 ≤ Λ ^ 2 * ‖u₁‖ ^ 2 + Λ ^ 2 * ‖u₂‖ ^ 2 + (1 + 2 * Λ ^ 2) * ‖u₃‖ ^ 2 := by
      linarith
    have hscaled :
        Λ ^ 2 * ‖u₁‖ ^ 2 + Λ ^ 2 * ‖u₂‖ ^ 2 + (1 + 2 * Λ ^ 2) * ‖u₃‖ ^ 2 ≤
          ε ^ 2 * (1 + 4 * Λ ^ 2) := by
      have hmul := mul_le_mul_of_nonneg_right hloss hden.le
      have hsimp :
          (Λ ^ 2 / (1 + 4 * Λ ^ 2) * ‖u₁‖ ^ 2 + Λ ^ 2 / (1 + 4 * Λ ^ 2) * ‖u₂‖ ^ 2 +
              (1 + 2 * Λ ^ 2) / (1 + 4 * Λ ^ 2) * ‖u₃‖ ^ 2) * (1 + 4 * Λ ^ 2) =
            Λ ^ 2 * ‖u₁‖ ^ 2 + Λ ^ 2 * ‖u₂‖ ^ 2 + (1 + 2 * Λ ^ 2) * ‖u₃‖ ^ 2 := by
        field_simp [hden.ne']
      linarith
    have hu4_sq : ‖u₄‖ ^ 2 ≤ (ε * Real.sqrt (1 + 4 * Λ ^ 2)) ^ 2 := by
      rw [mul_pow, Real.sq_sqrt hden.le]
      exact le_trans hquad hscaled
    have hsqrt_le := Real.sqrt_le_sqrt hu4_sq
    rwa [Real.sqrt_sq (norm_nonneg _), Real.sqrt_sq (mul_nonneg hε (Real.sqrt_nonneg _))] at hsqrt_le

/-- **Theorem-Ref Theorem B5 (Even `k = 2q` Three-Depth Upper Bound).**
For every `Λ > 0`, even `k = 2 q`, `P ≥ 3`, applying the two-depth bound to the stride-2 map
`Φ ∘ Φ` (`Λ²`-Lipschitz) yields `d_{P + 2q} ≤ a_q(Λ²) d_P + b_q(Λ²) d_{P-2}`, with minimax
bound `ε (1 + 2 b_q(Λ²))` attained on `{P - 2, P}` (exact zero weight on depth `P - 1`). -/
theorem threeDepth_even_k_upper_bound {E : Type*} [PseudoMetricSpace E]
    {Φ : E → E} {Λ : ℝ} (hΛ : 0 < Λ)
    (hLip : ∀ x y : E, dist (Φ x) (Φ y) ≤ Λ * dist x y)
    (u₀ yStar : E) {P : ℕ} (hP : 3 ≤ P) (q : ℕ) :
    dist (Φ^[P + 2 * q] u₀) yStar ≤
      aCoeff (Λ ^ 2) q * dist (Φ^[P] u₀) yStar + bCoeff (Λ ^ 2) q * dist (Φ^[P - 2] u₀) yStar := by
  let Ψ : E → E := Φ ∘ Φ
  have hΨ_lip : ∀ x y : E, dist (Ψ x) (Ψ y) ≤ Λ ^ 2 * dist x y := by
    intro x y
    dsimp only [Ψ, Function.comp]
    calc
      dist (Φ (Φ x)) (Φ (Φ y)) ≤ Λ * dist (Φ x) (Φ y) := hLip _ _
      _ ≤ Λ * (Λ * dist x y) := mul_le_mul_of_nonneg_left (hLip x y) hΛ.le
      _ = Λ ^ 2 * dist x y := by ring
  have hΨ_iter : ∀ (n : ℕ) (x : E), Ψ^[n] x = Φ^[2 * n] x := by
    intro n x
    induction n with
    | zero => rfl
    | succ m ih =>
      rw [Function.iterate_succ_apply', ih]
      have hidx : 2 * (m + 1) = (2 * m + 1) + 1 := by omega
      rw [hidx, Function.iterate_succ_apply', Function.iterate_succ_apply']
      rfl
  have hbase := twoDepth_extrapolation_upper (sq_nonneg Λ) hΨ_lip (Φ^[P - 2] u₀) yStar
    (show 1 ≤ 1 by omega) q
  have h1 : Ψ^[1 + q] (Φ^[P - 2] u₀) = Φ^[P + 2 * q] u₀ := by
    rw [hΨ_iter, ← Function.iterate_add_apply]
    congr 1; omega
  have h2 : Ψ^[1] (Φ^[P - 2] u₀) = Φ^[P] u₀ := by
    rw [hΨ_iter, ← Function.iterate_add_apply]
    congr 1; omega
  have h3 : Ψ^[1 - 1] (Φ^[P - 2] u₀) = Φ^[P - 2] u₀ := by simp
  rwa [h1, h2, h3] at hbase

/-- **Theorem-Ref Theorem B5 (Universal Planar Similarity Attainment — Exact Worst-Case Witness for
ALL `k ≥ 1` Simultaneously!).**
In `ℝ²` (`EuclideanSpace ℝ (Fin 2)`), for every `Λ > 0`, `P ≥ 3`, `ε > 0`, the single
reflection similarity `Φ(x) = Λ M x + ε (1, Λ)` with `M = [[s, -c], [-c, -s]]`,
`c = (1 - Λ²)/(1 + Λ²)`, `s = 2Λ/(1 + Λ²)`, satisfies:
1. `Φ` is an exact global `Λ`-similarity: `‖Φ x - Φ y‖ = Λ ‖x - y‖` for all `x, y ∈ ℝ²`,
2. There exists `u₀ ∈ ℝ²` such that `‖u_{P-2}‖ = ‖u_{P-1}‖ = ‖u_P‖ = ε` (hence feasible for
   **every** simplex weighting `(w₁, w₂, w₃)` with `w₁ + w₂ + w₃ = 1`!),
3. At `k = 1`: `‖u_{P+1}‖ = ε √(1 + 4 Λ²)` (exact attainment of the 3-depth minimax value!),
4. At every even `k = 2q`: `‖u_{P + 2q}‖ = ε (1 + 2 b_q(Λ²))`,
5. At every odd `k = 2q + 1`: `‖u_{P + (2q + 1)}‖ = ε √(1 + 4 (oddTCoeff Λ (q + 1))²)`. -/
theorem threeDepth_planar_similarity_exact_attainment
    {Λ : ℝ} (hΛ : 0 < Λ) {P : ℕ} (hP : 3 ≤ P) {ε : ℝ} (hε : 0 < ε) :
    ∃ (Φ : EuclideanSpace ℝ (Fin 2) → EuclideanSpace ℝ (Fin 2))
      (u₀ : EuclideanSpace ℝ (Fin 2)),
      (∀ x y : EuclideanSpace ℝ (Fin 2), ‖Φ x - Φ y‖ = Λ * ‖x - y‖) ∧
      ‖Φ^[P - 2] u₀‖ = ε ∧
      ‖Φ^[P - 1] u₀‖ = ε ∧
      ‖Φ^[P] u₀‖ = ε ∧
      (∀ w₁ w₂ w₃ : ℝ, w₁ + w₂ + w₃ = 1 →
        w₁ * ‖Φ^[P - 2] u₀‖ ^ 2 + w₂ * ‖Φ^[P - 1] u₀‖ ^ 2 + w₃ * ‖Φ^[P] u₀‖ ^ 2 = ε ^ 2) ∧
      ‖Φ^[P + 1] u₀‖ = ε * Real.sqrt (1 + 4 * Λ ^ 2) ∧
      (∀ q : ℕ, ‖Φ^[P + 2 * q] u₀‖ = ε * (1 + 2 * bCoeff (Λ ^ 2) q)) ∧
      (∀ q : ℕ, ‖Φ^[P + (2 * q + 1)] u₀‖ =
        ε * Real.sqrt (1 + 4 * (oddTCoeff Λ (q + 1)) ^ 2)) := by
  have h1L2 : 0 < 1 + Λ ^ 2 := by positivity
  set c : ℝ := (1 - Λ ^ 2) / (1 + Λ ^ 2)
  set s : ℝ := 2 * Λ / (1 + Λ ^ 2)
  have hcs_sq : c ^ 2 + s ^ 2 = 1 := by
    dsimp only [c, s]
    field_simp [h1L2.ne']
    ring
  let M : EuclideanSpace ℝ (Fin 2) → EuclideanSpace ℝ (Fin 2) :=
    fun x => WithLp.toLp 2 ![s * x 0 - c * x 1, -c * x 0 - s * x 1]
  have hM_invol : ∀ x : EuclideanSpace ℝ (Fin 2), M (M x) = x := by
    intro x
    ext i
    fin_cases i
    · change s * (s * x 0 - c * x 1) - c * (-c * x 0 - s * x 1) = x 0
      linear_combination (x 0) * hcs_sq
    · change -c * (s * x 0 - c * x 1) - s * (-c * x 0 - s * x 1) = x 1
      linear_combination (x 1) * hcs_sq
  have hM_norm : ∀ x : EuclideanSpace ℝ (Fin 2), ‖M x‖ = ‖x‖ := by
    intro x
    have hsq : ‖M x‖ ^ 2 = ‖x‖ ^ 2 := by
      rw [EuclideanSpace.norm_sq_eq, EuclideanSpace.norm_sq_eq]
      simp only [Fin.sum_univ_two, M, Real.norm_eq_abs, sq_abs,
        Matrix.cons_val_zero, Matrix.cons_val_one]
      have h1 : (s * x 0 - c * x 1) ^ 2 + (-c * x 0 - s * x 1) ^ 2 =
          (c ^ 2 + s ^ 2) * (x 0 ^ 2 + x 1 ^ 2) := by ring
      rw [h1, hcs_sq, one_mul]
    nlinarith [norm_nonneg (M x), norm_nonneg x]
  have hM_sub : ∀ x y : EuclideanSpace ℝ (Fin 2), M x - M y = M (x - y) := by
    intro x y
    ext i
    fin_cases i <;> simp [M] <;> ring
  set t : EuclideanSpace ℝ (Fin 2) := WithLp.toLp 2 ![ε, ε * Λ]
  let Φ : EuclideanSpace ℝ (Fin 2) → EuclideanSpace ℝ (Fin 2) := fun x => Λ • M x + t
  let Φinv : EuclideanSpace ℝ (Fin 2) → EuclideanSpace ℝ (Fin 2) := fun y => Λ⁻¹ • M (y - t)
  have hLip : ∀ x y : EuclideanSpace ℝ (Fin 2), ‖Φ x - Φ y‖ = Λ * ‖x - y‖ := by
    intro x y
    have hsub : Φ x - Φ y = Λ • M (x - y) := by
      dsimp only [Φ]
      rw [add_sub_add_right_eq_sub, ← smul_sub, hM_sub]
    rw [hsub, norm_smul, Real.norm_of_nonneg hΛ.le, hM_norm]
  have hright_inv : ∀ y : EuclideanSpace ℝ (Fin 2), Φ (Φinv y) = y := by
    intro y
    dsimp only [Φ, Φinv]
    have hM_smul : ∀ (α : ℝ) (z : EuclideanSpace ℝ (Fin 2)), M (α • z) = α • M z := by
      intro α z
      ext i
      fin_cases i <;> simp [M] <;> ring
    rw [hM_smul, hM_invol, smul_smul, mul_inv_cancel₀ hΛ.ne', one_smul, sub_add_cancel]
  have hiter_inv : ∀ (n : ℕ) (y : EuclideanSpace ℝ (Fin 2)), Φ^[n] (Φinv^[n] y) = y := by
    intro n y
    induction n with
    | zero => rfl
    | succ m ih =>
      have h1 : Φinv^[m + 1] y = Φinv (Φinv^[m] y) := Function.iterate_succ_apply' _ _ _
      have h2 : Φ^[m + 1] (Φinv (Φinv^[m] y)) = Φ^[m] (Φ (Φinv (Φinv^[m] y))) :=
        Function.iterate_succ_apply _ _ _
      rw [h1, h2, hright_inv, ih]
  set p1 : EuclideanSpace ℝ (Fin 2) := WithLp.toLp 2 ![-ε, 0]
  set p2 : EuclideanSpace ℝ (Fin 2) := WithLp.toLp 2 ![ε * c, ε * s]
  set p3 : EuclideanSpace ℝ (Fin 2) := WithLp.toLp 2 ![ε, 0]
  have hΦ_p1 : Φ p1 = p2 := by
    ext i
    fin_cases i
    · change Λ * (s * (-ε) - c * 0) + ε = ε * c
      dsimp only [c, s]; field_simp [h1L2.ne']; ring
    · change Λ * (-c * (-ε) - s * 0) + ε * Λ = ε * s
      dsimp only [c, s]; field_simp [h1L2.ne']; ring
  have hΦ_p2 : Φ p2 = p3 := by
    ext i
    fin_cases i
    · change Λ * (s * (ε * c) - c * (ε * s)) + ε = ε
      ring
    · change Λ * (-c * (ε * c) - s * (ε * s)) + ε * Λ = 0
      have h1 : Λ * (-c * (ε * c) - s * (ε * s)) + ε * Λ = ε * Λ * (1 - (c ^ 2 + s ^ 2)) := by
        ring
      rw [h1, hcs_sq, sub_self, mul_zero]
  -- Exact stride-2 formula: `Φ (Φ x) = Λ² • x + (1 + Λ²) • p3`!
  have hΦ2 : ∀ x : EuclideanSpace ℝ (Fin 2), Φ (Φ x) = (Λ ^ 2) • x + (1 + Λ ^ 2) • p3 := by
    intro x
    have hM_add : ∀ a b : EuclideanSpace ℝ (Fin 2), M (a + b) = M a + M b := by
      intro a b; ext i; fin_cases i <;> simp [M] <;> ring
    have hM_smul : ∀ (α : ℝ) (z : EuclideanSpace ℝ (Fin 2)), M (α • z) = α • M z := by
      intro α z; ext i; fin_cases i <;> simp [M] <;> ring
    dsimp only [Φ]
    rw [hM_add, hM_smul, hM_invol, smul_add, smul_smul, ← sq, add_assoc]
    congr 1
    ext i
    fin_cases i
    · change Λ * (s * ε - c * (ε * Λ)) + ε = (1 + Λ ^ 2) * ε
      dsimp only [c, s]; field_simp [h1L2.ne']; ring
    · change Λ * (-c * ε - s * (ε * Λ)) + ε * Λ = (1 + Λ ^ 2) * 0
      dsimp only [c, s]; field_simp [h1L2.ne']; ring
  have hΦ2_iter : ∀ (q : ℕ) (x : EuclideanSpace ℝ (Fin 2)),
      Φ^[2 * q] x = (Λ ^ (2 * q)) • x + ((1 + Λ ^ 2) * sigmaCoeff Λ q) • p3 := by
    intro q x
    induction q with
    | zero => simp [sigmaCoeff]
    | succ m ih =>
      have hidx : 2 * (m + 1) = (2 * m + 1) + 1 := by omega
      rw [hidx, Function.iterate_succ_apply', Function.iterate_succ_apply', ih, hΦ2]
      rw [smul_add, smul_smul, smul_smul, add_assoc, ← add_smul]
      congr 1
      · congr 1; rw [← pow_add]; congr 1; omega
      · congr 1
        have hσ : sigmaCoeff Λ (m + 1) = Λ ^ 2 * sigmaCoeff Λ m + 1 := by
          unfold sigmaCoeff
          rw [Finset.sum_range_succ', mul_zero, pow_zero, Finset.mul_sum]
          congr 1
          refine Finset.sum_congr rfl fun i _ => ?_
          ring
        rw [hσ]
        ring
  set u₀ : EuclideanSpace ℝ (Fin 2) := Φinv^[P - 2] p1
  have huPm2 : Φ^[P - 2] u₀ = p1 := hiter_inv (P - 2) p1
  have huPm1 : Φ^[P - 1] u₀ = p2 := by
    have hidx : P - 1 = (P - 2) + 1 := by omega
    rw [hidx, Function.iterate_succ_apply', huPm2, hΦ_p1]
  have huP : Φ^[P] u₀ = p3 := by
    have hidx : P = (P - 1) + 1 := by omega
    rw [hidx, Function.iterate_succ_apply', huPm1, hΦ_p2]
  have hp1_norm : ‖p1‖ = ε := by
    rw [EuclideanSpace.norm_eq]
    simp only [Fin.sum_univ_two, p1, Real.norm_eq_abs, sq_abs, neg_sq,
      Matrix.cons_val_zero, Matrix.cons_val_one, zero_pow (by norm_num : 2 ≠ 0), add_zero]
    exact Real.sqrt_sq hε.le
  have hp2_norm : ‖p2‖ = ε := by
    rw [EuclideanSpace.norm_eq]
    simp only [Fin.sum_univ_two, p2, Real.norm_eq_abs, sq_abs,
      Matrix.cons_val_zero, Matrix.cons_val_one]
    have h1 : (ε * c) ^ 2 + (ε * s) ^ 2 = ε ^ 2 * (c ^ 2 + s ^ 2) := by ring
    rw [h1, hcs_sq, mul_one]
    exact Real.sqrt_sq hε.le
  have hp3_norm : ‖p3‖ = ε := by
    rw [EuclideanSpace.norm_eq]
    simp only [Fin.sum_univ_two, p3, Real.norm_eq_abs, sq_abs,
      Matrix.cons_val_zero, Matrix.cons_val_one, zero_pow (by norm_num : 2 ≠ 0), add_zero]
    exact Real.sqrt_sq hε.le
  have heven : ∀ q : ℕ, ‖Φ^[P + 2 * q] u₀‖ = ε * (1 + 2 * bCoeff (Λ ^ 2) q) := by
    intro q
    rw [Nat.add_comm, Function.iterate_add_apply, huP, hΦ2_iter q p3, ← add_smul]
    have hcoeff : Λ ^ (2 * q) + (1 + Λ ^ 2) * sigmaCoeff Λ q = 1 + 2 * bCoeff (Λ ^ 2) q := by
      induction q with
      | zero => simp [sigmaCoeff, bCoeff]
      | succ m ih =>
        unfold sigmaCoeff bCoeff at ih ⊢
        rw [Finset.sum_range_succ, Finset.sum_range_succ]
        have hpow1 : Λ ^ (2 * (m + 1)) = Λ ^ 2 * Λ ^ (2 * m) := by
          rw [← pow_add]; congr 1; omega
        have hpow2 : (Λ ^ 2) ^ (m + 1) = Λ ^ 2 * Λ ^ (2 * m) := by
          rw [← pow_mul, ← pow_add]; congr 1; omega
        linarith
    rw [hcoeff, norm_smul, hp3_norm, Real.norm_of_nonneg]
    · ring
    · have hb_nn : 0 ≤ bCoeff (Λ ^ 2) q := Finset.sum_nonneg fun j _ => pow_nonneg (sq_nonneg Λ) _
      linarith
  have hodd : ∀ q : ℕ, ‖Φ^[P + (2 * q + 1)] u₀‖ =
      ε * Real.sqrt (1 + 4 * (oddTCoeff Λ (q + 1)) ^ 2) := by
    intro q
    have hidx : P + (2 * q + 1) = 2 * (q + 1) + (P - 1) := by omega
    rw [hidx, Function.iterate_add_apply, huPm1, hΦ2_iter (q + 1) p2]
    have hpi : Λ ^ (2 * (q + 1)) + (1 - Λ ^ 2) * sigmaCoeff Λ (q + 1) = 1 := by
      induction q with
      | zero => simp [sigmaCoeff]
      | succ m ih =>
        unfold sigmaCoeff at ih ⊢
        rw [Finset.sum_range_succ]
        have hpow : Λ ^ (2 * (m + 1 + 1)) = Λ ^ 2 * Λ ^ (2 * (m + 1)) := by
          rw [← pow_add]; congr 1; omega
        rw [hpow]
        linear_combination ih (by omega)
    have hsq :
        ‖Λ ^ (2 * (q + 1)) • p2 + ((1 + Λ ^ 2) * sigmaCoeff Λ (q + 1)) • p3‖ ^ 2 =
          (ε * Real.sqrt (1 + 4 * (oddTCoeff Λ (q + 1)) ^ 2)) ^ 2 := by
      rw [mul_pow, Real.sq_sqrt (by positivity : 0 ≤ 1 + 4 * (oddTCoeff Λ (q + 1)) ^ 2)]
      rw [EuclideanSpace.norm_sq_eq]
      simp only [Fin.sum_univ_two, PiLp.add_apply, PiLp.smul_apply, smul_eq_mul,
        p2, p3, Real.norm_eq_abs, sq_abs, Matrix.cons_val_zero, Matrix.cons_val_one,
        mul_zero, add_zero]
      set πq : ℝ := Λ ^ (2 * (q + 1))
      set σq : ℝ := sigmaCoeff Λ (q + 1)
      have hπ_eq : πq = 1 - (1 - Λ ^ 2) * σq := by linarith
      dsimp only [oddTCoeff]
      -- Substitute `πq = 1 - (1 - Λ²) σq`, `c = (1 - Λ²)/(1 + Λ²)`, `s = 2Λ/(1 + Λ²)`
      rw [hπ_eq]
      dsimp only [c, s]
      field_simp [h1L2.ne']
      ring
    have hsqrt_eq := congrArg Real.sqrt hsq
    rwa [Real.sqrt_sq (norm_nonneg _), Real.sqrt_sq (by positivity)] at hsqrt_eq
  refine ⟨Φ, u₀, hLip, by rw [huPm2, hp1_norm], by rw [huPm1, hp2_norm],
    by rw [huP, hp3_norm], ?_, ?_, heven, hodd⟩
  · intro w₁ w₂ w₃ hw
    rw [huPm2, huPm1, huP, hp1_norm, hp2_norm, hp3_norm]
    calc
      w₁ * ε ^ 2 + w₂ * ε ^ 2 + w₃ * ε ^ 2 = (w₁ + w₂ + w₃) * ε ^ 2 := by ring
      _ = ε ^ 2 := by rw [hw, one_mul]
  · have h1 := hodd 0
    simpa [oddTCoeff, sigmaCoeff] using h1

/-! ### 4. Strict Beat Over Two-Depth for Every `Λ > 0` (`Refutation-Case`, Cor B3) -/

/-- **Refutation-Case / `Theorem-Ref` Corollary B3 (`k = 1`).**
For **every** `Λ > 0` (contractive `Λ < 1`, non-expansive `Λ = 1`, AND expansive `Λ > 1`!)
and every `ε > 0`:
1. The exact three-depth minimax value `ε √(1 + 4 Λ²)` **strictly beats** the best possible
   two-depth value `ε (1 + 2 Λ)`,
2. Exact squared gap: `(1 + 2 Λ)² - (1 + 4 Λ²) = 4 Λ > 0`,
3. Exact ratio bracket: `1 / √2 ≤ √(1 + 4 Λ²) / (1 + 2 Λ) < 1`, attaining its global minimum
   `1 / √2` at `Λ = 1 / 2`. -/
theorem threeDepth_strictly_beats_twoDepth {Λ : ℝ} (hΛ : 0 < Λ) :
    (∀ ε : ℝ, 0 < ε → ε * Real.sqrt (1 + 4 * Λ ^ 2) < ε * (1 + 2 * Λ)) ∧
    ((1 + 2 * Λ) ^ 2 - (1 + 4 * Λ ^ 2) = 4 * Λ) ∧
    (1 / Real.sqrt 2 ≤ Real.sqrt (1 + 4 * Λ ^ 2) / (1 + 2 * Λ) ∧
      Real.sqrt (1 + 4 * Λ ^ 2) / (1 + 2 * Λ) < 1) ∧
    (Real.sqrt (1 + 4 * (1 / 2 : ℝ) ^ 2) / (1 + 2 * (1 / 2 : ℝ)) = 1 / Real.sqrt 2) := by
  have h12L : 0 < 1 + 2 * Λ := by linarith
  have hlt : Real.sqrt (1 + 4 * Λ ^ 2) < 1 + 2 * Λ := by
    have hsq : 1 + 4 * Λ ^ 2 < (1 + 2 * Λ) ^ 2 := by nlinarith
    calc
      Real.sqrt (1 + 4 * Λ ^ 2) < Real.sqrt ((1 + 2 * Λ) ^ 2) := Real.sqrt_lt_sqrt (by positivity) hsq
      _ = 1 + 2 * Λ := Real.sqrt_sq h12L.le
  refine ⟨fun ε hε => mul_lt_mul_of_pos_left hlt hε, by ring, ⟨?_, (div_lt_one h12L).mpr hlt⟩, ?_⟩
  · have hs2 : (0 : ℝ) < Real.sqrt 2 := Real.sqrt_pos.mpr (by norm_num)
    rw [div_le_div_iff₀ hs2 h12L, one_mul]
    have hsq : (1 + 2 * Λ) ^ 2 ≤ (Real.sqrt (1 + 4 * Λ ^ 2) * Real.sqrt 2) ^ 2 := by
      rw [mul_pow, Real.sq_sqrt (by positivity), Real.sq_sqrt (by norm_num)]
      nlinarith [sq_nonneg (1 - 2 * Λ)]
    have hle := Real.sqrt_le_sqrt hsq
    rwa [Real.sqrt_sq h12L.le, Real.sqrt_sq (by positivity)] at hle
  · have h1 : (1 : ℝ) + 4 * (1 / 2 : ℝ) ^ 2 = 2 := by norm_num
    have h2 : (1 : ℝ) + 2 * (1 / 2 : ℝ) = 2 := by norm_num
    rw [h1, h2]
    have hs2 : Real.sqrt 2 ≠ 0 := (Real.sqrt_pos.mpr (by norm_num)).ne'
    rw [div_eq_div_iff (by norm_num) hs2, one_mul, ← sq, Real.sq_sqrt (by norm_num)]

/-- **Theorem-Ref Corollary B3 (All `k ≥ 1`, All `Λ > 0`).**
Three depths strictly beat the optimal two-depth bound `a_k + b_k = 1 + 2 b_k` for **every**
extrapolation horizon `k ≥ 1` (both even `k = 2q` and odd `k = 2q + 1`) and **every** `Λ > 0`. -/
theorem threeDepth_strictly_beats_twoDepth_all_k {Λ : ℝ} (hΛ : 0 < Λ) :
    (∀ q : ℕ, 1 ≤ q → 1 + 2 * bCoeff (Λ ^ 2) q < aCoeff Λ (2 * q) + bCoeff Λ (2 * q)) ∧
    (∀ q : ℕ, Real.sqrt (1 + 4 * (oddTCoeff Λ (q + 1)) ^ 2) <
      aCoeff Λ (2 * q + 1) + bCoeff Λ (2 * q + 1)) := by
  constructor
  · intro q hq
    rw [aCoeff_eq_one_add_bCoeff]
    -- Show `bCoeff (Λ^2) q < bCoeff Λ (2 * q)`: even powers `Λ^2, ..., Λ^(2q)` are a strict
    -- sub-sum of `Λ^1, Λ^2, ..., Λ^(2q)` (missing all positive odd powers `Λ^1, ...`)!
    have hstrict : bCoeff (Λ ^ 2) q < bCoeff Λ (2 * q) := by
      obtain ⟨m, rfl⟩ := Nat.exists_eq_succ_of_ne_zero (by omega : q ≠ 0)
      induction m with
      | zero =>
        simp only [bCoeff, Finset.sum_range_succ, Finset.range_zero, Finset.sum_empty, zero_add]
        have h1 : (Λ ^ 2) ^ 1 = Λ ^ 2 := by ring
        have h2 : Λ ^ 1 + Λ ^ (1 + 1) = Λ + Λ ^ 2 := by ring
        linarith [hΛ]
      | succ n ih =>
        have hstep1 : bCoeff (Λ ^ 2) (n + 1 + 1) = bCoeff (Λ ^ 2) (n + 1) + (Λ ^ 2) ^ (n + 2) := by
          unfold bCoeff; rw [Finset.sum_range_succ]
        have hstep2 : bCoeff Λ (2 * (n + 1 + 1)) =
            bCoeff Λ (2 * (n + 1)) + Λ ^ (2 * n + 3) + Λ ^ (2 * n + 4) := by
          unfold bCoeff
          have h1 : 2 * (n + 1 + 1) = (2 * (n + 1) + 1) + 1 := by omega
          rw [h1, Finset.sum_range_succ, Finset.sum_range_succ]
          have h2 : 2 * (n + 1) + 1 = 2 * n + 3 := by omega
          have h3 : 2 * (n + 1) + 1 + 1 = 2 * n + 4 := by omega
          rw [h3, h2]
        have heq : (Λ ^ 2) ^ (n + 2) = Λ ^ (2 * n + 4) := by
          rw [← pow_mul, show 2 * (n + 2) = 2 * n + 4 by omega]
        have hodd_pos : 0 < Λ ^ (2 * n + 3) := pow_pos hΛ _
        have hih : bCoeff (Λ ^ 2) (n + 1) < bCoeff Λ (2 * (n + 1)) := ih (Nat.succ_pos n)
        change bCoeff (Λ ^ 2) (n + 1 + 1) < bCoeff Λ (2 * (n + 1 + 1))
        linarith
    linarith
  · intro q
    rw [aCoeff_eq_one_add_bCoeff]
    -- `oddTCoeff Λ (q + 1) = Λ + Λ^3 + ... + Λ^(2q + 1) ≤ bCoeff Λ (2q + 1)`
    have hT_le_b : oddTCoeff Λ (q + 1) ≤ bCoeff Λ (2 * q + 1) := by
      induction q with
      | zero =>
        simp [oddTCoeff, sigmaCoeff, bCoeff]
      | succ n ih =>
        have h1 : oddTCoeff Λ (n + 1 + 1) = oddTCoeff Λ (n + 1) + Λ ^ (2 * n + 3) := by
          unfold oddTCoeff sigmaCoeff
          rw [Finset.sum_range_succ, mul_add]
          congr 1
          rw [← pow_succ', show 2 * (n + 1) + 1 = 2 * n + 3 by omega]
        have h2 : bCoeff Λ (2 * (n + 1) + 1) =
            bCoeff Λ (2 * n + 1) + Λ ^ (2 * n + 2) + Λ ^ (2 * n + 3) := by
          unfold bCoeff
          have hidx : 2 * (n + 1) + 1 = (2 * n + 1 + 1) + 1 := by omega
          rw [hidx, Finset.sum_range_succ, Finset.sum_range_succ]
        have heven_nn : 0 ≤ Λ ^ (2 * n + 2) := pow_nonneg hΛ.le _
        linarith
    have hT_nn : 0 ≤ oddTCoeff Λ (q + 1) := by
      unfold oddTCoeff sigmaCoeff
      exact mul_nonneg hΛ.le (Finset.sum_nonneg fun i _ => pow_nonneg hΛ.le _)
    have hb_pos : 0 < bCoeff Λ (2 * q + 1) := bCoeff_pos hΛ (by omega)
    have hsq : 1 + 4 * (oddTCoeff Λ (q + 1)) ^ 2 < (1 + 2 * bCoeff Λ (2 * q + 1)) ^ 2 := by
      nlinarith
    calc
      Real.sqrt (1 + 4 * (oddTCoeff Λ (q + 1)) ^ 2)
        < Real.sqrt ((1 + 2 * bCoeff Λ (2 * q + 1)) ^ 2) := Real.sqrt_lt_sqrt (by positivity) hsq
      _ = 1 + 2 * bCoeff Λ (2 * q + 1) := Real.sqrt_sq (by linarith)
      _ = 1 + bCoeff Λ (2 * q + 1) + bCoeff Λ (2 * q + 1) := by ring

/-- Concrete instantiations of `threeDepth_strictly_beats_twoDepth` at:
- `Λ = 1` (non-expansive): `√5 < 3`, optimal weights `(1/5, 1/5, 3/5)`;
- `Λ = 3/2` (expansive): `√10 < 4`, optimal weights `(9/40, 9/40, 11/20)`;
- `Λ = 426/100` (live expansive benchmark expansion `γ = 4.26`): `√(1 + 4 (426/100)²) < 952/100`. -/
theorem threeDepth_beats_twoDepth_concrete :
    (Real.sqrt 5 < 3 ∧
      (1 : ℝ) ^ 2 / (1 + 4 * (1 : ℝ) ^ 2) = 1 / 5 ∧
      (1 + 2 * (1 : ℝ) ^ 2) / (1 + 4 * (1 : ℝ) ^ 2) = 3 / 5) ∧
    (Real.sqrt 10 < 4 ∧
      (3 / 2 : ℝ) ^ 2 / (1 + 4 * (3 / 2 : ℝ) ^ 2) = 9 / 40 ∧
      (1 + 2 * (3 / 2 : ℝ) ^ 2) / (1 + 4 * (3 / 2 : ℝ) ^ 2) = 11 / 20) ∧
    (Real.sqrt (1 + 4 * (426 / 100 : ℝ) ^ 2) < 952 / 100) := by
  refine ⟨⟨?_, by norm_num, by norm_num⟩, ⟨?_, by norm_num, by norm_num⟩, ?_⟩
  · have h := (threeDepth_strictly_beats_twoDepth (by norm_num : (0 : ℝ) < 1)).1 1 one_pos
    norm_num at h; exact h
  · have h := (threeDepth_strictly_beats_twoDepth (by norm_num : (0 : ℝ) < 3 / 2)).1 1 one_pos
    norm_num at h; exact h
  · have h := (threeDepth_strictly_beats_twoDepth (by norm_num : (0 : ℝ) < 426 / 100)).1 1 one_pos
    norm_num at h ⊢; exact h

end PureMathWave5.R3_Mini
