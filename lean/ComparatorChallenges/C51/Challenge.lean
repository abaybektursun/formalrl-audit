import Mathlib

namespace ComparatorChallenges.C51

/-- Finite discrete transport coupling between marginal weights `μ` and `ν`. -/
def IsCoupling {m n : ℕ} (μ : Fin m → ℝ) (ν : Fin n → ℝ) (γ : Fin m → Fin n → ℝ) : Prop :=
  (∀ i j, 0 ≤ γ i j) ∧ (∀ i, ∑ j, γ i j = μ i) ∧ (∀ j, ∑ i, γ i j = ν j)

/-- `p`-th power Wasserstein transport cost `∑_{i,j} γ_{ij} |x_i - y_j|^p`. -/
noncomputable def transportCost {m n : ℕ} (p : ℝ) (x : Fin m → ℝ) (y : Fin n → ℝ)
    (γ : Fin m → Fin n → ℝ) : ℝ :=
  ∑ i, ∑ j, γ i j * |x i - y j| ^ p

/-! ### Witness: 2-point uniform space (`p = 2`) refuting C51 Lemma 1 & Lemma 7 (`√2 > 1`) -/

noncomputable def unif2 : Fin 2 → ℝ := ![1 / 2, 1 / 2]
def uVal : Fin 2 → ℝ := ![-1, 2]
def vVal : Fin 2 → ℝ := ![1, 2]
def a1uVal : Fin 2 → ℝ := ![-1, 0]
def a1vVal : Fin 2 → ℝ := ![0, 1]
def a2Val : Fin 2 → ℝ := ![0, 2]

/-- 1a. Exact 2-point `W_2` witness refuting ICML 2017 Lemma 1: every coupling of `(U, V)`
    has squared cost `≥ 2` (`W_2(U, V) ≥ √2`), while valid couplings of `(A_1 U, A_1 V)` and
    `(A_2 U, A_2 V)` achieve squared costs `1` and `0` (`√2 > 1 + 0`, and even in `W_2^2`, `2 > 1 + 0`). -/
theorem c51_lemma1_w2_counterexample :
    (∀ γ, IsCoupling unif2 unif2 γ → 2 ≤ transportCost 2 uVal vVal γ) ∧
    (∃ γ1, IsCoupling unif2 unif2 γ1 ∧ transportCost 2 a1uVal a1vVal γ1 = 1) ∧
    (∃ γ2, IsCoupling unif2 unif2 γ2 ∧ transportCost 2 a2Val a2Val γ2 = 0) ∧
    Real.sqrt 2 > Real.sqrt 1 + Real.sqrt 0 := by
  sorry

/-- 1b. Exact 2-point `W_2` witness refuting ICML 2017 Lemma 7: `W_2(P_I, δ_0) = √2 > 1 = E_I[W_2(P_i, δ_0)]`. -/
theorem c51_lemma7_w2_counterexample :
    (∀ γ, IsCoupling unif2 ![1] γ → transportCost 2 ![0, 2] ![0] γ = 2) ∧
    Real.sqrt 2 > (1 / 2 : ℝ) * 0 + (1 / 2) * 2 := by
  sorry

/-! ### Positive companion: `W_p^p` mixture-convexity repair of Lemma 7 (`∀ p ≥ 1`; recovers Lemma 1 at `p = 1`) -/

/-- 2. Positive companion (`W_p^p` mixture coupling for Lemma 7): mixing per-cell couplings `γ_c` with
    weights `w_c ≥ 0` produces a valid coupling of the conditional-law mixtures whose `p`-th power cost
    is the exact weighted average (repairing Lemma 7 for all `p ≥ 1`, and recovering Lemma 1 verbatim at
    `p = 1` via `W_1(A_i U, A_i V) = w_i W_1(P_i, Q_i)`). -/
theorem c51_wpp_mixture_convexity_repair {k m n : ℕ}
    (p : ℝ) (w : Fin k → ℝ) (hw : ∀ c, 0 ≤ w c)
    (μ : Fin k → Fin m → ℝ) (ν : Fin k → Fin n → ℝ)
    (x : Fin m → ℝ) (y : Fin n → ℝ)
    (γ : Fin k → Fin m → Fin n → ℝ)
    (hγ : ∀ c, IsCoupling (μ c) (ν c) (γ c)) :
    let μMix := fun i => ∑ c, w c * μ c i
    let νMix := fun j => ∑ c, w c * ν c j
    let γMix := fun i j => ∑ c, w c * γ c i j
    IsCoupling μMix νMix γMix ∧
    transportCost p x y γMix = ∑ c, w c * transportCost p x y (γ c) := by
  sorry

end ComparatorChallenges.C51
