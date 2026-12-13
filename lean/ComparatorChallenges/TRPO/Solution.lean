import Mathlib

namespace ComparatorChallenges.TRPO

/-- Bellman policy evaluation fixed-point equation for deterministic transitions `T`. -/
def IsValueFunction {S A : ℕ} {K : Type*} [CommRing K]
    (T : Fin S → Fin A → Fin S) (r : Fin S → K) (γ : K)
    (π : Fin S → Fin A → K) (V : Fin S → K) : Prop :=
  ∀ s, V s = r s + γ * ∑ a, π s a * V (T s a)

/-- Unnormalized discounted state visitation fixed-point equation. -/
def IsVisitation {S A : ℕ} {K : Type*} [CommRing K]
    (T : Fin S → Fin A → Fin S) (ρ0 : Fin S → K) (γ : K)
    (π : Fin S → Fin A → K) (ρ : Fin S → K) : Prop :=
  ∀ s, ρ s = ρ0 s + γ * ∑ s', ∑ a, if T s' a = s then ρ s' * π s' a else 0

/-- Advantage function `A_π(s, a) = r(s) + γ V_π(T(s, a)) - V_π(s)`. -/
def advantage {S A : ℕ} {K : Type*} [CommRing K]
    (T : Fin S → Fin A → Fin S) (r : Fin S → K) (γ : K)
    (V : Fin S → K) (s : Fin S) (a : Fin A) : K :=
  r s + γ * V (T s a) - V s

/-- TRPO local linear approximation `L_{π}(π̃) = η(π) + ∑_s ρ_π(s) ∑_a π̃(a|s) A_π(s, a)`. -/
def surrogateL {S A : ℕ} {K : Type*} [CommRing K]
    (T : Fin S → Fin A → Fin S) (r ρ0 : Fin S → K) (γ : K)
    (V ρ : Fin S → K) (π_new : Fin S → Fin A → K) : K :=
  (∑ s, ρ0 s * V s) + ∑ s, ρ s * ∑ a, π_new s a * advantage T r γ V s a

/-! ### Witness W1: 3-state, 2-action rational MDP (`γ = 1/3`) refuting ICML 2015 Thm 1 (`C = 2`) -/

def T1 : Fin 3 → Fin 2 → Fin 3
  | 0, 0 => 0 | 0, 1 => 1 | 1, 0 => 2 | 1, 1 => 0 | 2, 0 => 1 | 2, 1 => 2

def r1 : Fin 3 → ℚ := ![0, 1, 0]
def ρ01 : Fin 3 → ℚ := ![0, 1, 0]
def π1_old : Fin 3 → Fin 2 → ℚ := ![ ![1 / 2, 1 / 2], ![1, 0], ![1 / 2, 1 / 2] ]
def π1_new : Fin 3 → Fin 2 → ℚ := ![ ![1, 0], ![1 / 2, 1 / 2], ![1, 0] ]

/-- 1. Exact rational witness W1 refuting ICML 2015 / PMLR Thm 1 (constant 2) with certify-but-degrade. -/
theorem trpo_icml_thm1_counterexample :
    ∃ V_old V_new ρ_old : Fin 3 → ℚ,
      IsValueFunction T1 r1 (1 / 3) π1_old V_old ∧
      IsValueFunction T1 r1 (1 / 3) π1_new V_new ∧
      IsVisitation T1 ρ01 (1 / 3) π1_old ρ_old ∧
      (∀ s, (1 / 2 : ℚ) * ∑ a, |π1_new s a - π1_old s a| = 1 / 2) ∧
      (∀ s a, |advantage T1 r1 (1 / 3) V_old s a| ≤ 1 / 7) ∧
      (∃ s a, |advantage T1 r1 (1 / 3) V_old s a| = 1 / 7) ∧
      let η_old := ∑ s, ρ01 s * V_old s
      let η_new := ∑ s, ρ01 s * V_new s
      let L_val := surrogateL T1 r1 ρ01 (1 / 3) V_old ρ_old π1_new
      let pen2 := 2 * (1 / 7 : ℚ) * (1 / 3) * (1 / 2) ^ 2 / (1 - 1 / 3) ^ 2
      L_val - η_new = 123 / 1666 ∧ pen2 = 3 / 56 ∧
      L_val - η_new > pen2 ∧
      L_val - pen2 = 423 / 392 ∧ η_old = 15 / 14 ∧ η_new = 18 / 17 ∧
      L_val - pen2 > η_old ∧ η_old > η_new := by
  refine ⟨![3 / 14, 15 / 14, 3 / 14], ![0, 18 / 17, 6 / 17], ![0, 15 / 14, 3 / 7], ?_⟩
  refine ⟨?_, ?_, ?_, ?_, ?_, ?_, ?_⟩
  · intro s
    fin_cases s <;> simp [Fin.sum_univ_two, T1, r1, π1_old] <;> norm_num
  · intro s
    fin_cases s <;> simp [Fin.sum_univ_two, T1, r1, π1_new] <;> norm_num
  · intro s
    fin_cases s <;> simp [Fin.sum_univ_three, Fin.sum_univ_two, T1, ρ01, π1_old] <;> norm_num
  · intro s
    fin_cases s <;> simp [Fin.sum_univ_two, π1_new, π1_old] <;> norm_num
  · intro s a
    fin_cases s <;> fin_cases a <;> simp [advantage, T1, r1] <;> norm_num
  · refine ⟨0, 0, ?_⟩
    simp [advantage, T1, r1]
    norm_num
  · simp only [surrogateL, advantage, Fin.sum_univ_three, Fin.sum_univ_two,
      T1, r1, ρ01, π1_new, Matrix.cons_val_zero, Matrix.cons_val_one, Matrix.cons_val]
    norm_num

/-! ### Witness W2: 4-state algebraic sharpness of arXiv v5 constant `4` -/

def T2 : Fin 4 → Fin 3 → Fin 4
  | 0, 0 => 0 | 0, 1 => 1 | 0, 2 => 2
  | 1, 0 => 0 | 1, 1 => 1 | 1, 2 => 2
  | 2, 0 => 2 | 2, 1 => 3 | 2, 2 => 2
  | 3, 0 => 2 | 3, 1 => 3 | 3, 2 => 2

def r2 : Fin 4 → ℝ := ![1, -1, 1, -1]
def ρ02 : Fin 4 → ℝ := ![1, 0, 0, 0]
noncomputable def π2_old : Fin 4 → Fin 3 → ℝ := fun _ => ![1 / 2, 1 / 2, 0]
noncomputable def π2_new (α : ℝ) : Fin 4 → Fin 3 → ℝ :=
  ![ ![1 / 2, 1 / 2 - α, α], ![1 / 2, 1 / 2 - α, α],
     ![1 / 2 - α, 1 / 2 + α, 0], ![1 / 2 - α, 1 / 2 + α, 0] ]

/-- 2a. Exact closed-form gap on 4-state family W2 attaining the v5 intermediate bound identically. -/
theorem trpo_w2_exact_gap {γ α : ℝ} (hγ0 : 0 < γ) (hγ1 : γ < 1)
    (hα0 : 0 < α) (_hα1 : α ≤ 1 / 2) :
    ∃ V_old V_new ρ_old : Fin 4 → ℝ,
      IsValueFunction T2 r2 γ π2_old V_old ∧
      IsValueFunction T2 r2 γ (π2_new α) V_new ∧
      IsVisitation T2 ρ02 γ π2_old ρ_old ∧
      (∀ s, (1 / 2 : ℝ) * ∑ a, |π2_new α s a - π2_old s a| = α) ∧
      (∀ s a, |advantage T2 r2 γ V_old s a| = γ) ∧
      surrogateL T2 r2 ρ02 γ V_old ρ_old (π2_new α) - (∑ s, ρ02 s * V_new s) =
        4 * γ ^ 2 * α ^ 2 / ((1 - γ) * (1 - γ + γ * α)) := by
  have h1γ : 1 - γ ≠ 0 := by linarith
  have hden : 1 - γ + γ * α ≠ 0 := by nlinarith
  let vH : ℝ := 1 + 2 * α * γ / (1 - γ) - 4 * γ ^ 2 * α ^ 2 / ((1 - γ) * (1 - γ + γ * α))
  let vB : ℝ := 1 - 2 * α * γ / (1 - γ)
  refine ⟨![1, -1, 1, -1], ![vH, vH - 2, vB, vB - 2],
    ![(2 - γ) / (2 * (1 - γ)), γ / (2 * (1 - γ)), 0, 0], ?_⟩
  refine ⟨?_, ?_, ?_, ?_, ?_, ?_⟩
  · intro s
    fin_cases s <;>
      simp [Fin.sum_univ_three, T2, r2, π2_old]
  · intro s
    fin_cases s <;>
      simp [Fin.sum_univ_three, T2, r2, π2_new, vH, vB] <;>
      field_simp [h1γ, hden] <;> ring
  · intro s
    fin_cases s <;>
      simp [Fin.sum_univ_four, Fin.sum_univ_three, T2, ρ02, π2_old] <;>
      field_simp [h1γ] <;> ring
  · intro s
    have hαnn : 0 ≤ α := le_of_lt hα0
    fin_cases s <;>
      simp [Fin.sum_univ_three, π2_new, π2_old, abs_of_nonneg hαnn, abs_neg] <;> ring
  · intro s a
    have hγnn : 0 ≤ γ := le_of_lt hγ0
    fin_cases s <;> fin_cases a <;>
      simp [advantage, T2, r2, abs_of_nonneg hγnn, abs_neg] <;> ring
  · simp only [surrogateL, advantage, Fin.sum_univ_four, Fin.sum_univ_three,
      T2, r2, ρ02, π2_new, vH, Matrix.cons_val_zero, Matrix.cons_val_one, Matrix.cons_val]
    field_simp [h1γ, hden]
    ring

/-- 2b. Positive companion: constant 4 in TRPO arXiv v5 Theorem 1 is sharp for every γ ∈ (0, 1),
    witnessed directly on the 4-state MDP family W2 (`L(π_new) - η(π_new) > C ε γ α^2 / (1 - γ)^2`). -/
theorem trpo_v5_constant_four_sharp {C γ : ℝ} (hC : C < 4) (hγ0 : 0 < γ) (hγ1 : γ < 1) :
    ∃ α ∈ Set.Ioc (0 : ℝ) (1 / 2),
      ∃ V_old V_new ρ_old : Fin 4 → ℝ,
        IsValueFunction T2 r2 γ π2_old V_old ∧
        IsValueFunction T2 r2 γ (π2_new α) V_new ∧
        IsVisitation T2 ρ02 γ π2_old ρ_old ∧
        (∀ s, (1 / 2 : ℝ) * ∑ a, |π2_new α s a - π2_old s a| = α) ∧
        (∀ s a, |advantage T2 r2 γ V_old s a| = γ) ∧
        surrogateL T2 r2 ρ02 γ V_old ρ_old (π2_new α) - (∑ s, ρ02 s * V_new s) >
          C * γ * γ * α ^ 2 / (1 - γ) ^ 2 := by
  set α := min (1 / 2 : ℝ) ((4 - C) * (1 - γ) / (8 * γ))
  have h4C : 0 < 4 - C := by linarith
  have h1γ : 0 < 1 - γ := by linarith
  have hαpos : 0 < α := lt_min (by norm_num) (div_pos (mul_pos h4C h1γ) (by positivity))
  have hαle : α ≤ 1 / 2 := min_le_left _ _
  have hαbound : α ≤ (4 - C) * (1 - γ) / (8 * γ) := min_le_right _ _
  obtain ⟨V_old, V_new, ρ_old, hVold, hVnew, hρ, htv, hadv, hgap⟩ :=
    trpo_w2_exact_gap hγ0 hγ1 hαpos hαle
  refine ⟨α, ⟨hαpos, hαle⟩, V_old, V_new, ρ_old, hVold, hVnew, hρ, htv, hadv, ?_⟩
  rw [hgap]
  have hden : 0 < 1 - γ + γ * α := by nlinarith
  have hmul : 8 * γ * α ≤ (4 - C) * (1 - γ) := by
    have := (le_div_iff₀ (by positivity : (0 : ℝ) < 8 * γ)).mp hαbound
    linarith
  have hkey : C * (1 - γ + γ * α) < 4 * (1 - γ) := by
    by_cases hC0 : C ≤ 0
    · have : C * (1 - γ + γ * α) ≤ 0 := mul_nonpos_of_nonpos_of_nonneg hC0 (le_of_lt hden)
      linarith
    · have hC0' : 0 < C := lt_of_not_ge hC0
      have hC4 : C * (γ * α) < 4 * (γ * α) := mul_lt_mul_of_pos_right hC (mul_pos hγ0 hαpos)
      nlinarith
  have hpos_num : 0 < γ ^ 2 * α ^ 2 := by positivity
  rw [gt_iff_lt, div_lt_div_iff₀ (pow_pos h1γ 2) (mul_pos h1γ hden)]
  have hrewrite :
      C * γ * γ * α ^ 2 * ((1 - γ) * (1 - γ + γ * α)) =
        (γ ^ 2 * α ^ 2 * (1 - γ)) * (C * (1 - γ + γ * α)) := by ring
  have hrewrite2 :
      4 * γ ^ 2 * α ^ 2 * (1 - γ) ^ 2 =
        (γ ^ 2 * α ^ 2 * (1 - γ)) * (4 * (1 - γ)) := by ring
  rw [hrewrite, hrewrite2]
  exact mul_lt_mul_of_pos_left hkey (mul_pos hpos_num h1γ)

/-- 2c. Positive companion (algebraic substitution): given v5 Theorem 1 (`4εγα^2/(1-γ)^2`) and
    sharp Pinsker (`α^2 ≤ kl/2`), TRPO Algorithm 1's KL penalty `2εγ/(1-γ)^2 · D_KL` follows directly. -/
theorem trpo_alg1_kl_bound_survives {L η ε γ α kl : ℝ}
    (hε : 0 ≤ ε) (hγ0 : 0 ≤ γ) (hγ1 : γ < 1)
    (hv5 : L - η ≤ 4 * ε * γ * α ^ 2 / (1 - γ) ^ 2)
    (hpinsker : α ^ 2 ≤ kl / 2) :
    L - η ≤ 2 * ε * γ * kl / (1 - γ) ^ 2 := by
  have hden : 0 < (1 - γ) ^ 2 := pow_pos (by linarith) 2
  have hεγ : 0 ≤ ε * γ := mul_nonneg hε hγ0
  have hstep : 4 * ε * γ * α ^ 2 ≤ 2 * ε * γ * kl := by nlinarith
  exact le_trans hv5 (div_le_div_of_nonneg_right hstep (le_of_lt hden))

end ComparatorChallenges.TRPO
