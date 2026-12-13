import Mathlib

namespace ComparatorChallenges.GumbelMuZero

/-- Total visit count `N = ∑_a N_a`. -/
def totalVisits {n : ℕ} (N : Fin n → ℝ) : ℝ :=
  ∑ a : Fin n, N a

/-- Total prior policy mass placed on visited actions `∑_{a : N_a > 0} π_a`. -/
noncomputable def visitedPriorMass {n : ℕ} (π N : Fin n → ℝ) : ℝ :=
  open Classical in ∑ a : Fin n, if 0 < N a then π a else 0

/-- Prior-weighted visited action-value sum `∑_{a : N_a > 0} π_a q_a`. -/
noncomputable def visitedPriorQSum {n : ℕ} (π N q : Fin n → ℝ) : ℝ :=
  open Classical in ∑ a : Fin n, if 0 < N a then π a * q a else 0

/-- Exact `mctx` Gumbel MuZero mixed value formula:
    `v_mix = (v_π + (N / ∑_{N_a > 0} π_a) * ∑_{N_a > 0} π_a q_a) / (1 + N)`. -/
noncomputable def vMix {n : ℕ} (vπ : ℝ) (π N q : Fin n → ℝ) : ℝ :=
  (vπ + (totalVisits N / visitedPriorMass π N) * visitedPriorQSum π N q) / (1 + totalVisits N)

/-- Exact visited-subtree empirical backup value:
    `v_backup = (v_π + ∑_a N_a q_a) / (1 + N)`. -/
noncomputable def vBackup {n : ℕ} (vπ : ℝ) (N q : Fin n → ℝ) : ℝ :=
  (vπ + ∑ a : Fin n, N a * q a) / (1 + totalVisits N)

/-- Two-line interior monotone completion fix:
    `v_monotone_interior = max(v_mix, v_backup)`. -/
noncomputable def vMonotoneInterior {n : ℕ} (vπ : ℝ) (π N q : Fin n → ℝ) : ℝ :=
  max (vMix vπ π N q) (vBackup vπ N q)

/-! ### Exact 2-action witness (`v_π = 0`, `π = (9/10, 1/10)`, `N = (1, 9)`, `q = (0, 1)`) -/

noncomputable def witnessPi : Fin 2 → ℝ := ![9 / 10, 1 / 10]
def witnessN : Fin 2 → ℝ := ![1, 9]
def witnessQ : Fin 2 → ℝ := ![0, 1]

/-- 1. Exact rational witness refuting interior monotonicity of `mctx` `v_mix`:
    with `v_π = 0`, `π = (9/10, 1/10)`, `N = (1, 9)`, `q = (0, 1)`, the prior-weighted
    `v_mix = 1/11` strictly undervalues the explored winning subtree `v_backup = 9/11`
    by `8/11` (`v_monotone_interior = 9/11`), starving the winning branch against any
    competing action or parent threshold `t ∈ (1/11, 9/11)`. -/
theorem vmix_violates_interior_monotonicity :
    (∀ a, 0 ≤ witnessPi a) ∧
    (∑ a, witnessPi a = 1) ∧
    (∀ a, 0 < witnessN a) ∧
    totalVisits witnessN = 10 ∧
    visitedPriorMass witnessPi witnessN = 1 ∧
    vMix 0 witnessPi witnessN witnessQ = 1 / 11 ∧
    vBackup 0 witnessN witnessQ = 9 / 11 ∧
    vBackup 0 witnessN witnessQ - vMix 0 witnessPi witnessN witnessQ = 8 / 11 ∧
    vMix 0 witnessPi witnessN witnessQ < vBackup 0 witnessN witnessQ ∧
    vMonotoneInterior 0 witnessPi witnessN witnessQ = 9 / 11 ∧
    (∀ t : ℝ, 1 / 11 < t → t < 9 / 11 →
      vMix 0 witnessPi witnessN witnessQ < t ∧
      t < vMonotoneInterior 0 witnessPi witnessN witnessQ) := by
  have hpi_nn : ∀ a, 0 ≤ witnessPi a := by
    intro a
    fin_cases a <;> norm_num [witnessPi]
  have hpi_sum : ∑ a, witnessPi a = 1 := by
    simp [Fin.sum_univ_two, witnessPi]
    norm_num
  have hN_pos : ∀ a, 0 < witnessN a := by
    intro a
    fin_cases a <;> simp [witnessN]
  have htot : totalVisits witnessN = 10 := by
    simp [totalVisits, Fin.sum_univ_two, witnessN]
    norm_num
  have hmass : visitedPriorMass witnessPi witnessN = 1 := by
    simp [visitedPriorMass, hN_pos, hpi_sum]
  have hqsum : visitedPriorQSum witnessPi witnessN witnessQ = 1 / 10 := by
    simp [visitedPriorQSum, hN_pos, Fin.sum_univ_two, witnessPi, witnessQ]
  have hvmix : vMix 0 witnessPi witnessN witnessQ = 1 / 11 := by
    rw [vMix, htot, hmass, hqsum]
    norm_num
  have hvbackup : vBackup 0 witnessN witnessQ = 9 / 11 := by
    rw [vBackup, htot]
    simp [Fin.sum_univ_two, witnessN, witnessQ]
    norm_num
  have hgap : vBackup 0 witnessN witnessQ - vMix 0 witnessPi witnessN witnessQ = 8 / 11 := by
    rw [hvbackup, hvmix]
    norm_num
  have hlt : vMix 0 witnessPi witnessN witnessQ < vBackup 0 witnessN witnessQ := by
    rw [hvmix, hvbackup]
    norm_num
  have hmono : vMonotoneInterior 0 witnessPi witnessN witnessQ = 9 / 11 := by
    rw [vMonotoneInterior, hvmix, hvbackup]
    exact max_eq_right (by norm_num)
  refine ⟨hpi_nn, hpi_sum, hN_pos, htot, hmass, hvmix, hvbackup, hgap, hlt, hmono, ?_⟩
  intro t ht1 ht2
  rw [hvmix, hmono]
  exact ⟨ht1, ht2⟩

/-- 2. Universal dominance of the 2-line interior monotone fix:
    for ALL real `v_π, π, N, q`, `v_monotone_interior` dominates both `v_mix` and `v_backup`,
    strictly improving over `v_mix` (matching `v_backup`) whenever `v_mix < v_backup`,
    while preserving `v_mix`'s optimistic-value protection verbatim whenever `v_backup ≤ v_mix`. -/
theorem v_monotone_interior_dominates_both {n : ℕ}
    (vπ : ℝ) (π N q : Fin n → ℝ) :
    vMix vπ π N q ≤ vMonotoneInterior vπ π N q ∧
    vBackup vπ N q ≤ vMonotoneInterior vπ π N q ∧
    (vMix vπ π N q < vBackup vπ N q →
      vMix vπ π N q < vMonotoneInterior vπ π N q ∧
      vMonotoneInterior vπ π N q = vBackup vπ N q) ∧
    (vBackup vπ N q ≤ vMix vπ π N q →
      vMonotoneInterior vπ π N q = vMix vπ π N q) := by
  refine ⟨le_max_left _ _, le_max_right _ _, ?_, ?_⟩
  · intro hlt
    have heq : vMonotoneInterior vπ π N q = vBackup vπ N q :=
      max_eq_right (le_of_lt hlt)
    exact ⟨by rwa [heq], heq⟩
  · intro hle
    exact max_eq_left hle

/-- 3. Preservation of the Gumbel MuZero visited-Q policy-improvement lower bound:
    for all non-negative visit counts `N_a ≥ 0` and positive visited prior mass
    `∑_{N_a > 0} π_a > 0`, whenever `(∑_{N_a > 0} π_a q_a) / (∑_{N_a > 0} π_a) ≥ v_π`,
    both `v_mix ≥ v_π` and `v_monotone_interior ≥ v_π` hold universally (strictly whenever
    `N > 0` and the visited-Q improvement is strict). -/
theorem v_monotone_interior_preserves_policy_improvement_lower_bound {n : ℕ}
    (vπ : ℝ) (π N q : Fin n → ℝ)
    (hN : ∀ a, 0 ≤ N a)
    (hmass : 0 < visitedPriorMass π N)
    (himprov : vπ ≤ visitedPriorQSum π N q / visitedPriorMass π N) :
    vπ ≤ vMix vπ π N q ∧
    vπ ≤ vMonotoneInterior vπ π N q ∧
    (0 < totalVisits N →
      vπ < visitedPriorQSum π N q / visitedPriorMass π N →
      vπ < vMonotoneInterior vπ π N q) := by
  have htot_nn : 0 ≤ totalVisits N := Finset.sum_nonneg fun a _ => hN a
  have hden_pos : 0 < 1 + totalVisits N := by linarith
  have hmass_ne : visitedPriorMass π N ≠ 0 := ne_of_gt hmass
  have hident :
      (totalVisits N / visitedPriorMass π N) * visitedPriorQSum π N q =
        totalVisits N * (visitedPriorQSum π N q / visitedPriorMass π N) := by
    field_simp [hmass_ne]
  have hvmix : vπ ≤ vMix vπ π N q := by
    rw [vMix, le_div_iff₀ hden_pos, hident]
    have hmul : totalVisits N * vπ ≤
        totalVisits N * (visitedPriorQSum π N q / visitedPriorMass π N) :=
      mul_le_mul_of_nonneg_left himprov htot_nn
    linarith
  refine ⟨hvmix, le_trans hvmix (le_max_left _ _), ?_⟩
  intro htot_pos hstrict
  have hvmix_lt : vπ < vMix vπ π N q := by
    rw [vMix, lt_div_iff₀ hden_pos, hident]
    have hmul : totalVisits N * vπ <
        totalVisits N * (visitedPriorQSum π N q / visitedPriorMass π N) :=
      mul_lt_mul_of_pos_left hstrict htot_pos
    linarith
  exact lt_of_lt_of_le hvmix_lt (le_max_left _ _)

end ComparatorChallenges.GumbelMuZero
