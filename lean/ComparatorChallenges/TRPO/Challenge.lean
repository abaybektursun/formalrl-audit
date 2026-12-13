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
  sorry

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
    (hα0 : 0 < α) (hα1 : α ≤ 1 / 2) :
    ∃ V_old V_new ρ_old : Fin 4 → ℝ,
      IsValueFunction T2 r2 γ π2_old V_old ∧
      IsValueFunction T2 r2 γ (π2_new α) V_new ∧
      IsVisitation T2 ρ02 γ π2_old ρ_old ∧
      (∀ s, (1 / 2 : ℝ) * ∑ a, |π2_new α s a - π2_old s a| = α) ∧
      (∀ s a, |advantage T2 r2 γ V_old s a| = γ) ∧
      surrogateL T2 r2 ρ02 γ V_old ρ_old (π2_new α) - (∑ s, ρ02 s * V_new s) =
        4 * γ ^ 2 * α ^ 2 / ((1 - γ) * (1 - γ + γ * α)) := by
  sorry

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
  sorry

/-- 2c. Positive companion (algebraic substitution): given v5 Theorem 1 (`4εγα^2/(1-γ)^2`) and
    sharp Pinsker (`α^2 ≤ kl/2`), TRPO Algorithm 1's KL penalty `2εγ/(1-γ)^2 · D_KL` follows directly. -/
theorem trpo_alg1_kl_bound_survives {L η ε γ α kl : ℝ}
    (hε : 0 ≤ ε) (hγ0 : 0 ≤ γ) (hγ1 : γ < 1)
    (hv5 : L - η ≤ 4 * ε * γ * α ^ 2 / (1 - γ) ^ 2)
    (hpinsker : α ^ 2 ≤ kl / 2) :
    L - η ≤ 2 * ε * γ * kl / (1 - γ) ^ 2 := by
  sorry

end ComparatorChallenges.TRPO
