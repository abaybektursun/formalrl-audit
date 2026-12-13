import Mathlib

namespace ComparatorChallenges.USteinRL

/-- Diagonal SPD metric inner product `⟨x, y⟩_M = ∑_i M_i x_i y_i` (e.g., `M_i = P_i^{-2} > 0`). -/
def weightedInner {d : ℕ} (M x y : Fin d → ℝ) : ℝ :=
  ∑ i : Fin d, M i * x i * y i

/-- Diagonal SPD metric squared norm `‖x‖_M^2 = ∑_i M_i x_i^2`. -/
def weightedNormSq {d : ℕ} (M x : Fin d → ℝ) : ℝ :=
  ∑ i : Fin d, M i * (x i) ^ 2

/-- Euclidean diagonal metric `I_i = 1`. -/
def euclideanMetric (d : ℕ) : Fin d → ℝ :=
  fun _ => 1

/-- Exact quadratic `M`-metric MSE risk of the convex blend `ĝ(α) = ĝ_0 + α · Δ`
    under the orthogonal-innovation decomposition (`E[⟨η_0, ε⟩_M] = 0`), with squared bias
    `B = ‖b‖_M^2`, innovation variance trace `τ = Tr(M Σ_Δ)`, and baseline risk `R_0`:
    `R(α) = R_0 - 2 α B + α^2 (B + τ)`. -/
def blendRisk (R0 B τ α : ℝ) : ℝ :=
  R0 - 2 * α * B + α ^ 2 * (B + τ)

/-- Exact James-Stein / U-Stein shrinkage weight `α* = B / (B + τ)`. -/
noncomputable def usteinAlpha (B τ : ℝ) : ℝ :=
  B / (B + τ)

/-- Weighted noise variance trace `Tr(M Σ_ε) = ∑_k w_k ‖ε_k‖_M^2` over a finite probability space. -/
def noiseTrace {n d : ℕ} (M : Fin d → ℝ) (w : Fin n → ℝ) (ε : Fin n → Fin d → ℝ) : ℝ :=
  ∑ k : Fin n, w k * weightedNormSq M (ε k)

/-- Product-measure expectation of the cross-shard U-statistic `⟨b + ε^(1), b + ε^(2)⟩_M`. -/
def crossShardUStatExp {n1 n2 d : ℕ} (M b : Fin d → ℝ)
    (w1 : Fin n1 → ℝ) (ε1 : Fin n1 → Fin d → ℝ)
    (w2 : Fin n2 → ℝ) (ε2 : Fin n2 → Fin d → ℝ) : ℝ :=
  ∑ k1 : Fin n1, ∑ k2 : Fin n2,
    (w1 k1 * w2 k2) * weightedInner M (fun i => b i + ε1 k1 i) (fun i => b i + ε2 k2 i)

/-- Same-sample plug-in expectation `E[‖b + ε^(1)‖_M^2]`. -/
def sameSamplePlugInExp {n1 d : ℕ} (M b : Fin d → ℝ)
    (w1 : Fin n1 → ℝ) (ε1 : Fin n1 → Fin d → ℝ) : ℝ :=
  ∑ k1 : Fin n1, w1 k1 * weightedNormSq M (fun i => b i + ε1 k1 i)

/-- 1. Exact U-Stein / James-Stein optimal blend dominance:
    for any SPD diagonal metric `M_i > 0`, nonzero bias `b ≠ 0` (`B = ‖b‖_M^2 > 0`),
    and positive innovation trace `τ > 0`, the optimal shrinkage weight
    `α* = B / (B + τ) ∈ (0, 1)` achieves risk `R(α*) = R_0 - B^2 / (B + τ)`, strictly
    dominating BOTH endpoints `R(0)` (pure GAE) and `R(1)` (pure MC), and satisfies the
    exact global excess-risk identity `R(α) - R(α*) = (B + τ)(α - α*)^2` for all `α ∈ ℝ`. -/
theorem ustein_optimal_blend_strictly_dominates {d : ℕ}
    (M b : Fin d → ℝ) (R0 τ : ℝ)
    (hM : ∀ i, 0 < M i) (hb : ∃ i, b i ≠ 0) (hτ : 0 < τ) :
    let B := weightedNormSq M b
    let αStar := usteinAlpha B τ
    0 < B ∧
    0 < αStar ∧ αStar < 1 ∧
    blendRisk R0 B τ αStar = R0 - B ^ 2 / (B + τ) ∧
    blendRisk R0 B τ αStar < blendRisk R0 B τ 0 ∧
    blendRisk R0 B τ αStar < blendRisk R0 B τ 1 ∧
    (∀ α : ℝ, blendRisk R0 B τ α - blendRisk R0 B τ αStar = (B + τ) * (α - αStar) ^ 2) := by
  intro B αStar
  obtain ⟨i0, hi0⟩ := hb
  have hB_pos : 0 < B := by
    have hterm : 0 < M i0 * (b i0) ^ 2 := mul_pos (hM i0) (sq_pos_of_ne_zero hi0)
    have hle : M i0 * (b i0) ^ 2 ≤ B :=
      Finset.single_le_sum (fun i _ => mul_nonneg (le_of_lt (hM i)) (sq_nonneg (b i)))
        (Finset.mem_univ i0)
    exact lt_of_lt_of_le hterm hle
  have hD_pos : 0 < B + τ := by linarith
  have hD_ne : B + τ ≠ 0 := ne_of_gt hD_pos
  have hα_pos : 0 < αStar := div_pos hB_pos hD_pos
  have hα_lt1 : αStar < 1 := (div_lt_one hD_pos).mpr (by linarith)
  have hopt : blendRisk R0 B τ αStar = R0 - B ^ 2 / (B + τ) := by
    dsimp only [blendRisk, αStar, usteinAlpha]
    field_simp [hD_ne]
    ring
  have hlt0 : blendRisk R0 B τ αStar < blendRisk R0 B τ 0 := by
    rw [hopt]
    dsimp only [blendRisk]
    have hgap0 : 0 < B ^ 2 / (B + τ) := div_pos (sq_pos_of_pos hB_pos) hD_pos
    linarith
  have hlt1 : blendRisk R0 B τ αStar < blendRisk R0 B τ 1 := by
    have hdiff1 : blendRisk R0 B τ 1 - blendRisk R0 B τ αStar = τ ^ 2 / (B + τ) := by
      rw [hopt]
      dsimp only [blendRisk]
      field_simp [hD_ne]
      ring
    have hgap1 : 0 < τ ^ 2 / (B + τ) := div_pos (sq_pos_of_pos hτ) hD_pos
    linarith
  refine ⟨hB_pos, hα_pos, hα_lt1, hopt, hlt0, hlt1, ?_⟩
  intro α
  dsimp only [blendRisk, αStar, usteinAlpha]
  field_simp [hD_ne]
  ring

/-- 2. Exact unbiasedness of the cross-shard U-statistic vs positive bias of same-sample plug-in:
    for two independent shards `Δ^(1) = b + ε^(1)` and `Δ^(2) = b + ε^(2)` over finite
    probability spaces `(Fin n1, w1)` and `(Fin n2, w2)` with zero-mean noise under the
    product measure `w1 k1 * w2 k2`:
    (i) the independent cross-noise term vanishes `E[⟨ε^(1), ε^(2)⟩_M] = 0`;
    (ii) the cross-shard U-statistic has exact expectation `E[⟨Δ^(1), Δ^(2)⟩_M] = ‖b‖_M^2`;
    (iii) `Tr(M Σ_Δ) = ∑_i M_i E[(ε_i^(1))^2]`;
    (iv) the naive same-sample plug-in satisfies `E[‖Δ^(1)‖_M^2] = ‖b‖_M^2 + Tr(M Σ_Δ)`;
    (v) for SPD `M_i > 0` and non-degenerate noise, `Tr(M Σ_Δ) > 0` and
        `E[⟨Δ^(1), Δ^(2)⟩_M] < E[‖Δ^(1)‖_M^2]`. -/
theorem cross_shard_ustatistic_exact_unbiased {n1 n2 d : ℕ}
    (M b : Fin d → ℝ)
    (w1 : Fin n1 → ℝ) (ε1 : Fin n1 → Fin d → ℝ)
    (w2 : Fin n2 → ℝ) (ε2 : Fin n2 → Fin d → ℝ)
    (hw1_nonneg : ∀ k1, 0 ≤ w1 k1)
    (hw1_sum : ∑ k1 : Fin n1, w1 k1 = 1)
    (hw2_sum : ∑ k2 : Fin n2, w2 k2 = 1)
    (hε1_mean : ∀ i : Fin d, ∑ k1 : Fin n1, w1 k1 * ε1 k1 i = 0)
    (hε2_mean : ∀ i : Fin d, ∑ k2 : Fin n2, w2 k2 * ε2 k2 i = 0)
    (hM : ∀ i : Fin d, 0 < M i)
    (hnoise : ∃ k1 i, 0 < w1 k1 ∧ ε1 k1 i ≠ 0) :
    (∑ k1 : Fin n1, ∑ k2 : Fin n2, (w1 k1 * w2 k2) * weightedInner M (ε1 k1) (ε2 k2) = 0) ∧
    crossShardUStatExp M b w1 ε1 w2 ε2 = weightedNormSq M b ∧
    noiseTrace M w1 ε1 = ∑ i : Fin d, M i * (∑ k1 : Fin n1, w1 k1 * (ε1 k1 i) ^ 2) ∧
    sameSamplePlugInExp M b w1 ε1 = weightedNormSq M b + noiseTrace M w1 ε1 ∧
    0 < noiseTrace M w1 ε1 ∧
    crossShardUStatExp M b w1 ε1 w2 ε2 < sameSamplePlugInExp M b w1 ε1 := by
  have hcross_zero :
      ∑ k1 : Fin n1, ∑ k2 : Fin n2, (w1 k1 * w2 k2) * weightedInner M (ε1 k1) (ε2 k2) = 0 := by
    calc
      ∑ k1 : Fin n1, ∑ k2 : Fin n2, (w1 k1 * w2 k2) * weightedInner M (ε1 k1) (ε2 k2)
          = ∑ k1 : Fin n1, ∑ k2 : Fin n2, ∑ i : Fin d,
              M i * (w1 k1 * ε1 k1 i) * (w2 k2 * ε2 k2 i) := by
              refine Finset.sum_congr rfl fun k1 _ => Finset.sum_congr rfl fun k2 _ => ?_
              rw [weightedInner, Finset.mul_sum]
              exact Finset.sum_congr rfl fun i _ => by ring
      _ = ∑ k1 : Fin n1, ∑ i : Fin d, ∑ k2 : Fin n2,
              M i * (w1 k1 * ε1 k1 i) * (w2 k2 * ε2 k2 i) := by
              refine Finset.sum_congr rfl fun k1 _ => Finset.sum_comm
      _ = ∑ i : Fin d, ∑ k1 : Fin n1, ∑ k2 : Fin n2,
              M i * (w1 k1 * ε1 k1 i) * (w2 k2 * ε2 k2 i) := Finset.sum_comm
      _ = ∑ i : Fin d, ∑ k1 : Fin n1,
              (M i * (w1 k1 * ε1 k1 i)) * ∑ k2 : Fin n2, w2 k2 * ε2 k2 i := by
              refine Finset.sum_congr rfl fun i _ => Finset.sum_congr rfl fun k1 _ => ?_
              rw [← Finset.mul_sum]
      _ = 0 := by simp [hε2_mean]
  have hmean1 : ∀ i : Fin d, ∑ k1 : Fin n1, w1 k1 * (b i + ε1 k1 i) = b i := by
    intro i
    calc
      ∑ k1 : Fin n1, w1 k1 * (b i + ε1 k1 i)
          = (∑ k1 : Fin n1, w1 k1 * b i) + ∑ k1 : Fin n1, w1 k1 * ε1 k1 i := by
              rw [← Finset.sum_add_distrib]
              exact Finset.sum_congr rfl fun k1 _ => by ring
      _ = (∑ k1 : Fin n1, w1 k1) * b i + 0 := by rw [← Finset.sum_mul, hε1_mean i]
      _ = b i := by rw [hw1_sum]; ring
  have hmean2 : ∀ i : Fin d, ∑ k2 : Fin n2, w2 k2 * (b i + ε2 k2 i) = b i := by
    intro i
    calc
      ∑ k2 : Fin n2, w2 k2 * (b i + ε2 k2 i)
          = (∑ k2 : Fin n2, w2 k2 * b i) + ∑ k2 : Fin n2, w2 k2 * ε2 k2 i := by
              rw [← Finset.sum_add_distrib]
              exact Finset.sum_congr rfl fun k2 _ => by ring
      _ = (∑ k2 : Fin n2, w2 k2) * b i + 0 := by rw [← Finset.sum_mul, hε2_mean i]
      _ = b i := by rw [hw2_sum]; ring
  have hustat : crossShardUStatExp M b w1 ε1 w2 ε2 = weightedNormSq M b := by
    calc
      crossShardUStatExp M b w1 ε1 w2 ε2
          = ∑ k1 : Fin n1, ∑ k2 : Fin n2, ∑ i : Fin d,
              M i * (w1 k1 * (b i + ε1 k1 i)) * (w2 k2 * (b i + ε2 k2 i)) := by
              refine Finset.sum_congr rfl fun k1 _ => Finset.sum_congr rfl fun k2 _ => ?_
              rw [weightedInner, Finset.mul_sum]
              exact Finset.sum_congr rfl fun i _ => by ring
      _ = ∑ k1 : Fin n1, ∑ i : Fin d, ∑ k2 : Fin n2,
              M i * (w1 k1 * (b i + ε1 k1 i)) * (w2 k2 * (b i + ε2 k2 i)) := by
              refine Finset.sum_congr rfl fun k1 _ => Finset.sum_comm
      _ = ∑ i : Fin d, ∑ k1 : Fin n1, ∑ k2 : Fin n2,
              M i * (w1 k1 * (b i + ε1 k1 i)) * (w2 k2 * (b i + ε2 k2 i)) := Finset.sum_comm
      _ = ∑ i : Fin d, ∑ k1 : Fin n1,
              (M i * (w1 k1 * (b i + ε1 k1 i))) * ∑ k2 : Fin n2, w2 k2 * (b i + ε2 k2 i) := by
              refine Finset.sum_congr rfl fun i _ => Finset.sum_congr rfl fun k1 _ => ?_
              rw [← Finset.mul_sum]
      _ = ∑ i : Fin d, M i * (∑ k1 : Fin n1, w1 k1 * (b i + ε1 k1 i)) * b i := by
              refine Finset.sum_congr rfl fun i _ => ?_
              simp_rw [hmean2 i]
              rw [Finset.mul_sum, Finset.sum_mul]
      _ = weightedNormSq M b := by
              rw [weightedNormSq]
              refine Finset.sum_congr rfl fun i _ => ?_
              rw [hmean1 i]
              ring
  have htrace_coord :
      noiseTrace M w1 ε1 = ∑ i : Fin d, M i * (∑ k1 : Fin n1, w1 k1 * (ε1 k1 i) ^ 2) := by
    calc
      noiseTrace M w1 ε1
          = ∑ k1 : Fin n1, ∑ i : Fin d, M i * (w1 k1 * (ε1 k1 i) ^ 2) := by
              refine Finset.sum_congr rfl fun k1 _ => ?_
              rw [weightedNormSq, Finset.mul_sum]
              exact Finset.sum_congr rfl fun i _ => by ring
      _ = ∑ i : Fin d, ∑ k1 : Fin n1, M i * (w1 k1 * (ε1 k1 i) ^ 2) := Finset.sum_comm
      _ = ∑ i : Fin d, M i * (∑ k1 : Fin n1, w1 k1 * (ε1 k1 i) ^ 2) := by
              refine Finset.sum_congr rfl fun i _ => (Finset.mul_sum ..).symm
  have hplugin : sameSamplePlugInExp M b w1 ε1 = weightedNormSq M b + noiseTrace M w1 ε1 := by
    have hcoord_sq : ∀ i : Fin d,
        ∑ k1 : Fin n1, w1 k1 * (b i + ε1 k1 i) ^ 2 =
          (b i) ^ 2 + ∑ k1 : Fin n1, w1 k1 * (ε1 k1 i) ^ 2 := by
      intro i
      calc
        ∑ k1 : Fin n1, w1 k1 * (b i + ε1 k1 i) ^ 2
            = ∑ k1 : Fin n1,
                (w1 k1 * (b i) ^ 2 + 2 * b i * (w1 k1 * ε1 k1 i) + w1 k1 * (ε1 k1 i) ^ 2) := by
                exact Finset.sum_congr rfl fun k1 _ => by ring
        _ = (∑ k1 : Fin n1, w1 k1 * (b i) ^ 2) +
              (∑ k1 : Fin n1, 2 * b i * (w1 k1 * ε1 k1 i)) +
              (∑ k1 : Fin n1, w1 k1 * (ε1 k1 i) ^ 2) := by
                rw [Finset.sum_add_distrib, Finset.sum_add_distrib]
        _ = (∑ k1 : Fin n1, w1 k1) * (b i) ^ 2 +
              (2 * b i) * (∑ k1 : Fin n1, w1 k1 * ε1 k1 i) +
              (∑ k1 : Fin n1, w1 k1 * (ε1 k1 i) ^ 2) := by
                rw [← Finset.sum_mul, ← Finset.mul_sum]
        _ = (b i) ^ 2 + ∑ k1 : Fin n1, w1 k1 * (ε1 k1 i) ^ 2 := by
                rw [hw1_sum, hε1_mean i]
                ring
    calc
      sameSamplePlugInExp M b w1 ε1
          = ∑ k1 : Fin n1, ∑ i : Fin d, M i * (w1 k1 * (b i + ε1 k1 i) ^ 2) := by
              refine Finset.sum_congr rfl fun k1 _ => ?_
              rw [weightedNormSq, Finset.mul_sum]
              exact Finset.sum_congr rfl fun i _ => by ring
      _ = ∑ i : Fin d, ∑ k1 : Fin n1, M i * (w1 k1 * (b i + ε1 k1 i) ^ 2) := Finset.sum_comm
      _ = ∑ i : Fin d, M i * (∑ k1 : Fin n1, w1 k1 * (b i + ε1 k1 i) ^ 2) := by
              refine Finset.sum_congr rfl fun i _ => (Finset.mul_sum ..).symm
      _ = ∑ i : Fin d, (M i * (b i) ^ 2 + M i * (∑ k1 : Fin n1, w1 k1 * (ε1 k1 i) ^ 2)) := by
              refine Finset.sum_congr rfl fun i _ => ?_
              rw [hcoord_sq i]
              ring
      _ = weightedNormSq M b + noiseTrace M w1 ε1 := by
              rw [Finset.sum_add_distrib, ← weightedNormSq, ← htrace_coord]
  have htrace_pos : 0 < noiseTrace M w1 ε1 := by
    obtain ⟨k0, i0, hw0, hε0⟩ := hnoise
    have hnorm_pos : 0 < weightedNormSq M (ε1 k0) := by
      have hterm : 0 < M i0 * (ε1 k0 i0) ^ 2 := mul_pos (hM i0) (sq_pos_of_ne_zero hε0)
      have hle : M i0 * (ε1 k0 i0) ^ 2 ≤ weightedNormSq M (ε1 k0) :=
        Finset.single_le_sum (f := fun i => M i * (ε1 k0 i) ^ 2)
          (fun i _ => mul_nonneg (le_of_lt (hM i)) (sq_nonneg _))
          (Finset.mem_univ i0)
      exact lt_of_lt_of_le hterm hle
    have houter_term : 0 < w1 k0 * weightedNormSq M (ε1 k0) := mul_pos hw0 hnorm_pos
    have houter_le : w1 k0 * weightedNormSq M (ε1 k0) ≤ noiseTrace M w1 ε1 :=
      Finset.single_le_sum (f := fun k1 => w1 k1 * weightedNormSq M (ε1 k1))
        (fun k1 _ => mul_nonneg (hw1_nonneg k1)
          (Finset.sum_nonneg fun i _ => mul_nonneg (le_of_lt (hM i)) (sq_nonneg _)))
        (Finset.mem_univ k0)
    exact lt_of_lt_of_le houter_term houter_le
  exact ⟨hcross_zero, hustat, htrace_coord, hplugin, htrace_pos, by linarith⟩

/-! ### Explicit anisotropic preconditioner witness (`M = (1, 100)`, `b = (7, 1)`, `ε = ±(1, 2)`) -/

def anisoMetric : Fin 2 → ℝ := ![1, 100]
def anisoBias : Fin 2 → ℝ := ![7, 1]
noncomputable def anisoWeights : Fin 2 → ℝ := ![1 / 2, 1 / 2]
def anisoNoise : Fin 2 → Fin 2 → ℝ := ![![1, 2], ![-1, -2]]

/-- 3. Explicit anisotropic preconditioner separation witness in `Fin 2 → ℝ`:
    with `M = (1, 100)` (`P = (1, 1/10)`, `M_i = P_i^{-2}`), `b = (7, 1)`, and zero-mean noise
    `ε = ±(1, 2)` under `w = (1/2, 1/2)`:
    - Euclidean optimal: `B_Euc = 50`, `τ_Euc = 5`, `α*_Euc = 10/11`.
    - Preconditioned optimal: `B_M = 149`, `τ_M = 401`, `α*_M = 149/550`.
    - For EVERY baseline risk `R_0 ∈ ℝ`, `α*_M` achieves `R_M(α*_M) = R_0 - 22201/550 < R_M(0)`,
      whereas `α*_Euc` incurs `R_M(α*_Euc) = R_0 + 2020/11 > R_M(0)` (strictly worse than no
      blending!) with exact excess `M`-risk `R_M(α*_Euc) - R_M(α*_M) = 123201/550 > 0`. -/
theorem preconditioned_vs_euclidean_metric_separation (R0 : ℝ) :
    let BEuc := weightedNormSq (euclideanMetric 2) anisoBias
    let τEuc := noiseTrace (euclideanMetric 2) anisoWeights anisoNoise
    let αEuc := usteinAlpha BEuc τEuc
    let BM := weightedNormSq anisoMetric anisoBias
    let τM := noiseTrace anisoMetric anisoWeights anisoNoise
    let αM := usteinAlpha BM τM
    (∑ k : Fin 2, anisoWeights k = 1) ∧
    (∀ i : Fin 2, ∑ k : Fin 2, anisoWeights k * anisoNoise k i = 0) ∧
    BEuc = 50 ∧ τEuc = 5 ∧ αEuc = 10 / 11 ∧
    BM = 149 ∧ τM = 401 ∧ αM = 149 / 550 ∧
    blendRisk R0 BM τM αM = R0 - 22201 / 550 ∧
    blendRisk R0 BM τM αEuc = R0 + 2020 / 11 ∧
    blendRisk R0 BM τM αEuc - blendRisk R0 BM τM αM = 123201 / 550 ∧
    blendRisk R0 BM τM αM < blendRisk R0 BM τM 0 ∧
    blendRisk R0 BM τM 0 < blendRisk R0 BM τM αEuc ∧
    blendRisk R0 BM τM αM < blendRisk R0 BM τM αEuc := by
  intro BEuc τEuc αEuc BM τM αM
  have hw_sum : ∑ k : Fin 2, anisoWeights k = 1 := by
    simp [Fin.sum_univ_two, anisoWeights]
    norm_num
  have hmean : ∀ i : Fin 2, ∑ k : Fin 2, anisoWeights k * anisoNoise k i = 0 := by
    intro i
    fin_cases i <;> simp [Fin.sum_univ_two, anisoWeights, anisoNoise]
  have hBEuc : BEuc = 50 := by
    simp [BEuc, weightedNormSq, euclideanMetric, anisoBias, Fin.sum_univ_two]
    norm_num
  have hτEuc : τEuc = 5 := by
    simp [τEuc, noiseTrace, weightedNormSq, euclideanMetric, anisoWeights, anisoNoise,
      Fin.sum_univ_two]
    norm_num
  have hαEuc : αEuc = 10 / 11 := by
    rw [show αEuc = usteinAlpha BEuc τEuc from rfl, usteinAlpha, hBEuc, hτEuc]
    norm_num
  have hBM : BM = 149 := by
    simp [BM, weightedNormSq, anisoMetric, anisoBias, Fin.sum_univ_two]
    norm_num
  have hτM : τM = 401 := by
    simp [τM, noiseTrace, weightedNormSq, anisoMetric, anisoWeights, anisoNoise, Fin.sum_univ_two]
    norm_num
  have hαM : αM = 149 / 550 := by
    rw [show αM = usteinAlpha BM τM from rfl, usteinAlpha, hBM, hτM]
    norm_num
  have hRM_opt : blendRisk R0 BM τM αM = R0 - 22201 / 550 := by
    rw [blendRisk, hBM, hτM, hαM]
    ring
  have hRM_euc : blendRisk R0 BM τM αEuc = R0 + 2020 / 11 := by
    rw [blendRisk, hBM, hτM, hαEuc]
    ring
  have hRM_gap : blendRisk R0 BM τM αEuc - blendRisk R0 BM τM αM = 123201 / 550 := by
    rw [hRM_euc, hRM_opt]
    ring
  have hRM_0 : blendRisk R0 BM τM 0 = R0 := by
    rw [blendRisk]
    ring
  refine ⟨hw_sum, hmean, hBEuc, hτEuc, hαEuc, hBM, hτM, hαM,
    hRM_opt, hRM_euc, hRM_gap, ?_, ?_, ?_⟩
  · rw [hRM_opt, hRM_0]; linarith
  · rw [hRM_0, hRM_euc]; linarith
  · rw [hRM_opt, hRM_euc]; linarith

end ComparatorChallenges.USteinRL
