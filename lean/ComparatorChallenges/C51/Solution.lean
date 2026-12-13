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
  refine ⟨?_, ?_, ?_, ?_⟩
  · intro γ ⟨hnn, hrow, hcol⟩
    have hr0 : γ 0 0 + γ 0 1 = 1 / 2 := by
      simpa [Fin.sum_univ_two, unif2] using hrow 0
    have hr1 : γ 1 0 + γ 1 1 = 1 / 2 := by
      simpa [Fin.sum_univ_two, unif2] using hrow 1
    have hc0 : γ 0 0 + γ 1 0 = 1 / 2 := by
      simpa [Fin.sum_univ_two, unif2] using hcol 0
    have h00 : 0 ≤ γ 0 0 := hnn 0 0
    have h01 : 0 ≤ γ 0 1 := hnn 0 1
    have hcost : transportCost 2 uVal vVal γ =
        γ 0 0 * 4 + γ 0 1 * 9 + γ 1 0 * 1 + γ 1 1 * 0 := by
      simp only [transportCost, Fin.sum_univ_two, uVal, vVal,
        Matrix.cons_val_zero, Matrix.cons_val_one, Real.rpow_two]
      norm_num
    rw [hcost]
    linarith
  · refine ⟨![ ![1 / 2, 0], ![0, 1 / 2] ], ?_, ?_⟩
    · refine ⟨?_, ?_, ?_⟩
      · intro i j; fin_cases i <;> fin_cases j <;> norm_num
      · intro i; fin_cases i <;> simp [Fin.sum_univ_two, unif2]
      · intro j; fin_cases j <;> simp [Fin.sum_univ_two, unif2]
    · simp only [transportCost, Fin.sum_univ_two, a1uVal, a1vVal,
        Matrix.cons_val_zero, Matrix.cons_val_one, Real.rpow_two]
      norm_num
  · refine ⟨![ ![1 / 2, 0], ![0, 1 / 2] ], ?_, ?_⟩
    · refine ⟨?_, ?_, ?_⟩
      · intro i j; fin_cases i <;> fin_cases j <;> norm_num
      · intro i; fin_cases i <;> simp [Fin.sum_univ_two, unif2]
      · intro j; fin_cases j <;> simp [Fin.sum_univ_two, unif2]
    · simp only [transportCost, Fin.sum_univ_two, a2Val,
        Matrix.cons_val_zero, Matrix.cons_val_one, Real.rpow_two]
      norm_num
  · rw [Real.sqrt_one, Real.sqrt_zero, add_zero, gt_iff_lt, Real.lt_sqrt (by norm_num)]
    norm_num

/-- 1b. Exact 2-point `W_2` witness refuting ICML 2017 Lemma 7: `W_2(P_I, δ_0) = √2 > 1 = E_I[W_2(P_i, δ_0)]`. -/
theorem c51_lemma7_w2_counterexample :
    (∀ γ, IsCoupling unif2 ![1] γ → transportCost 2 ![0, 2] ![0] γ = 2) ∧
    Real.sqrt 2 > (1 / 2 : ℝ) * 0 + (1 / 2) * 2 := by
  refine ⟨?_, ?_⟩
  · intro γ ⟨_, hrow, _⟩
    have hr0 : γ 0 0 = 1 / 2 := by simpa [Fin.sum_univ_one, unif2] using hrow 0
    have hr1 : γ 1 0 = 1 / 2 := by simpa [Fin.sum_univ_one, unif2] using hrow 1
    simp only [transportCost, Fin.sum_univ_two, Fin.sum_univ_one,
      Matrix.cons_val_zero, Matrix.cons_val_one, Real.rpow_two, hr0, hr1]
    norm_num
  · rw [show (1 / 2 : ℝ) * 0 + (1 / 2) * 2 = 1 by norm_num, gt_iff_lt,
      Real.lt_sqrt (by norm_num)]
    norm_num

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
  intro μMix νMix γMix
  refine ⟨⟨?_, ?_, ?_⟩, ?_⟩
  · intro i j
    exact Finset.sum_nonneg fun c _ => mul_nonneg (hw c) ((hγ c).1 i j)
  · intro i
    calc
      ∑ j, ∑ c, w c * γ c i j = ∑ c, ∑ j, w c * γ c i j := Finset.sum_comm
      _ = ∑ c, w c * ∑ j, γ c i j := Finset.sum_congr rfl fun c _ => by rw [← Finset.mul_sum]
      _ = ∑ c, w c * μ c i := Finset.sum_congr rfl fun c _ => by rw [(hγ c).2.1 i]
  · intro j
    calc
      ∑ i, ∑ c, w c * γ c i j = ∑ c, ∑ i, w c * γ c i j := Finset.sum_comm
      _ = ∑ c, w c * ∑ i, γ c i j := Finset.sum_congr rfl fun c _ => by rw [← Finset.mul_sum]
      _ = ∑ c, w c * ν c j := Finset.sum_congr rfl fun c _ => by rw [(hγ c).2.2 j]
  · unfold transportCost
    calc
      ∑ i, ∑ j, (∑ c, w c * γ c i j) * |x i - y j| ^ p
          = ∑ i, ∑ j, ∑ c, w c * (γ c i j * |x i - y j| ^ p) := by
              refine Finset.sum_congr rfl fun i _ => Finset.sum_congr rfl fun j _ => ?_
              rw [Finset.sum_mul]
              exact Finset.sum_congr rfl fun c _ => by ring
      _ = ∑ i, ∑ c, ∑ j, w c * (γ c i j * |x i - y j| ^ p) :=
              Finset.sum_congr rfl fun i _ => Finset.sum_comm
      _ = ∑ c, ∑ i, ∑ j, w c * (γ c i j * |x i - y j| ^ p) := Finset.sum_comm
      _ = ∑ c, w c * ∑ i, ∑ j, γ c i j * |x i - y j| ^ p := by
              refine Finset.sum_congr rfl fun c _ => ?_
              simp only [← Finset.mul_sum]

end ComparatorChallenges.C51
