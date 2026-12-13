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
  sorry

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
  sorry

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
  sorry

end ComparatorChallenges.USteinRL
