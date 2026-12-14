import Mathlib

namespace ComparatorChallenges.GumbelMuZero

/-!
# Gumbel MuZero Interior `v_mix` Monotonicity Violation & Policy-Improvement Counterexample for `max(v_mix, v_backup)`

Audited scope and retraction note (`v0.9.1`):
- `v_mix` (Danihelka et al., ICLR 2022; Google DeepMind `mctx._compute_mixed_value`) can strictly
  undervalue the empirical subtree backup `v_backup`, including on a 3-action node with a genuinely
  unvisited action where `mctx._complete_qvalues` substitutes the completion value
  (`vmix_violates_interior_monotonicity`).
- While `v_monotone_interior = max(v_mix, v_backup)` dominates both `v_mix` and `v_backup`
  (`v_monotone_interior_dominates_both`) and satisfies the scalar completion-value lower bound
  `v_π ≤ v_mix ≤ max(v_mix, v_backup)` (`v_monotone_interior_scalar_lower_bound`), that scalar
  inequality does **NOT** imply Gumbel MuZero's policy-improvement guarantee `E_{π'}[q] ≥ v_π`.
- `v_monotone_interior_violates_policy_improvement` refutes the earlier policy-improvement-preservation
  claim on the exact 3-action witness `π = (9/20, 1/20, 1/2)`, `q = (1/5, 1, -1)`, `N = (1, 9, 0)`
  (`v_π = -9/25 = -0.36`, `v_mix = 61/275`, `v_backup = 221/275`) under `mctx` defaults
  `maxvisit_init = 50`, `value_scale = 1/10`: replacing `v_mix` with `max(v_mix, v_backup)` in
  `mctx._complete_qvalues` places over `70%` (`rescale_values = false`) / `66.7%`
  (`rescale_values = true`) of the improved policy mass on the losing unvisited action (`q_2 = -1`)
  and strictly **breaks** policy improvement (`E_{π'}[q] < v_π`), whereas unmodified `mctx` `v_mix`
  strictly preserves policy improvement (`v_π < 0 < E_{π'_mix}[q]`).
-/

/-- Total visit count `N = ∑_a N_a`. -/
def totalVisits {n : ℕ} (N : Fin n → ℝ) : ℝ :=
  ∑ a : Fin n, N a

/-- Total prior policy mass placed on visited actions `∑_{a : N_a > 0} π_a`. -/
noncomputable def visitedPriorMass {n : ℕ} (π N : Fin n → ℝ) : ℝ :=
  open Classical in ∑ a : Fin n, if 0 < N a then π a else 0

/-- Prior-weighted visited action-value sum `∑_{a : N_a > 0} π_a q_a`. -/
noncomputable def visitedPriorQSum {n : ℕ} (π N q : Fin n → ℝ) : ℝ :=
  open Classical in ∑ a : Fin n, if 0 < N a then π a * q a else 0

/-- Exact policy value `E_π[q] = ∑_a π_a q_a`. -/
def expectedQ {n : ℕ} (π q : Fin n → ℝ) : ℝ :=
  ∑ a : Fin n, π a * q a

/-- Exact `mctx` Gumbel MuZero mixed value formula:
    `v_mix = (v_π + (N / ∑_{N_a > 0} π_a) * ∑_{N_a > 0} π_a q_a) / (1 + N)`. -/
noncomputable def vMix {n : ℕ} (vπ : ℝ) (π N q : Fin n → ℝ) : ℝ :=
  (vπ + (totalVisits N / visitedPriorMass π N) * visitedPriorQSum π N q) / (1 + totalVisits N)

/-- Exact visited-subtree empirical backup value:
    `v_backup = (v_π + ∑_a N_a q_a) / (1 + N)`. -/
noncomputable def vBackup {n : ℕ} (vπ : ℝ) (N q : Fin n → ℝ) : ℝ :=
  (vπ + ∑ a : Fin n, N a * q a) / (1 + totalVisits N)

/-- Candidate interior monotone completion value `v_monotone_interior = max(v_mix, v_backup)`. -/
noncomputable def vMonotoneInterior {n : ℕ} (vπ : ℝ) (π N q : Fin n → ℝ) : ℝ :=
  max (vMix vπ π N q) (vBackup vπ N q)

/-- Exact `mctx._complete_qvalues` Q-value completion: visited actions (`N_a > 0`) retain `q_a`,
    and unvisited actions (`N_a ≤ 0`) are filled with `vFill`. -/
noncomputable def completedQ {n : ℕ} (N q : Fin n → ℝ) (vFill : ℝ) (a : Fin n) : ℝ :=
  open Classical in if 0 < N a then q a else vFill

/-- Unrescaled `mctx` Q-transformation `σ(q_a) = (cVisit + maxVisit) * cScale * q_a`
    (`rescale_values = false`). -/
def sigmaUnrescaled {n : ℕ} (cVisit cScale maxVisit : ℝ) (qComp : Fin n → ℝ) (a : Fin n) : ℝ :=
  (cVisit + maxVisit) * cScale * qComp a

/-- Min-max rescaled `mctx` Q-transformation
    `σ(q_a) = (cVisit + maxVisit) * cScale * ((q_a - qMin) / (qMax - qMin))`
    (`rescale_values = true`, when `qMin = min_a q_a < max_a q_a = qMax`). -/
noncomputable def sigmaRescaled {n : ℕ} (cVisit cScale maxVisit qMin qMax : ℝ)
    (qComp : Fin n → ℝ) (a : Fin n) : ℝ :=
  (cVisit + maxVisit) * cScale * ((qComp a - qMin) / (qMax - qMin))

/-- Exact Gumbel MuZero improved policy `π'_a = softmax(log π + σ(q_completed))_a`
    (`π_a * exp(σ_a) / ∑_b π_b * exp(σ_b)` for `π_a > 0`). -/
noncomputable def improvedPolicy {n : ℕ} (π sigmaQ : Fin n → ℝ) (a : Fin n) : ℝ :=
  (π a * Real.exp (sigmaQ a)) / (∑ b : Fin n, π b * Real.exp (sigmaQ b))

/-! ### Exact 3-action witness (`π = (9/20, 1/20, 1/2)`, `N = (1, 9, 0)`, `q = (1/5, 1, -1)`) -/

noncomputable def witnessPi : Fin 3 → ℝ := ![9 / 20, 1 / 20, 1 / 2]
def witnessN : Fin 3 → ℝ := ![1, 9, 0]
noncomputable def witnessQ : Fin 3 → ℝ := ![1 / 5, 1, -1]

/-- 1. Exact 3-action rational witness refuting interior monotonicity of `mctx` `v_mix` with a
    genuinely unvisited action (`N_2 = 0`) where `mctx._complete_qvalues` actually substitutes
    the completion value: with `π = (9/20, 1/20, 1/2)`, `N = (1, 9, 0)`, `q = (1/5, 1, -1)`
    (`v_π = E_π[q] = -9/25 = -0.36`), the prior-weighted `v_mix = 61/275` strictly undervalues
    the empirical backup `v_backup = 221/275` by `32/55` (`v_monotone_interior = 221/275`),
    separating the completed Q-value of the unvisited sibling action `a = 2` across every
    threshold `t ∈ (61/275, 221/275)`. -/
theorem vmix_violates_interior_monotonicity :
    let vπ := expectedQ witnessPi witnessQ
    (∀ a, 0 < witnessPi a) ∧
    (∑ a, witnessPi a = 1) ∧
    0 < witnessN 0 ∧
    0 < witnessN 1 ∧
    witnessN 2 = 0 ∧
    vπ = -(9 / 25) ∧
    totalVisits witnessN = 10 ∧
    visitedPriorMass witnessPi witnessN = 1 / 2 ∧
    vMix vπ witnessPi witnessN witnessQ = 61 / 275 ∧
    vBackup vπ witnessN witnessQ = 221 / 275 ∧
    vBackup vπ witnessN witnessQ - vMix vπ witnessPi witnessN witnessQ = 32 / 55 ∧
    vMix vπ witnessPi witnessN witnessQ < vBackup vπ witnessN witnessQ ∧
    vMonotoneInterior vπ witnessPi witnessN witnessQ = 221 / 275 ∧
    completedQ witnessN witnessQ (vMix vπ witnessPi witnessN witnessQ) 2 = 61 / 275 ∧
    completedQ witnessN witnessQ (vMonotoneInterior vπ witnessPi witnessN witnessQ) 2 = 221 / 275 ∧
    (∀ t : ℝ, 61 / 275 < t → t < 221 / 275 →
      completedQ witnessN witnessQ (vMix vπ witnessPi witnessN witnessQ) 2 < t ∧
      t < completedQ witnessN witnessQ (vMonotoneInterior vπ witnessPi witnessN witnessQ) 2) := by
  sorry

/-- 2. Universal scalar dominance of `v_monotone_interior = max(v_mix, v_backup)`:
    for ALL real `v_π, π, N, q`, `v_monotone_interior` dominates both `v_mix` and `v_backup`,
    strictly exceeding `v_mix` (matching `v_backup`) whenever `v_mix < v_backup`,
    while coinciding verbatim with `v_mix` whenever `v_backup ≤ v_mix`. -/
theorem v_monotone_interior_dominates_both {n : ℕ}
    (vπ : ℝ) (π N q : Fin n → ℝ) :
    vMix vπ π N q ≤ vMonotoneInterior vπ π N q ∧
    vBackup vπ N q ≤ vMonotoneInterior vπ π N q ∧
    (vMix vπ π N q < vBackup vπ N q →
      vMix vπ π N q < vMonotoneInterior vπ π N q ∧
      vMonotoneInterior vπ π N q = vBackup vπ N q) ∧
    (vBackup vπ N q ≤ vMix vπ π N q →
      vMonotoneInterior vπ π N q = vMix vπ π N q) := by
  sorry

/-- 3. Scalar completion-value lower bound (ONLY `v_π ≤ max(v_mix, v_backup)`, NOT policy
    improvement `E_{π'}[q] ≥ v_π`):
    for all non-negative visit counts `N_a ≥ 0` and positive visited prior mass
    `∑_{N_a > 0} π_a > 0`, whenever `(∑_{N_a > 0} π_a q_a) / (∑_{N_a > 0} π_a) ≥ v_π`,
    both `v_mix ≥ v_π` and `v_monotone_interior ≥ v_π` hold as real scalars (strictly whenever
    `N > 0` and the visited-Q average strictly exceeds `v_π`).
    CAUTION: This scalar inequality does NOT imply Danihelka et al. policy improvement
    `E_{π'}[q] ≥ v_π`; see `v_monotone_interior_violates_policy_improvement` below. -/
theorem v_monotone_interior_scalar_lower_bound {n : ℕ}
    (vπ : ℝ) (π N q : Fin n → ℝ)
    (hN : ∀ a, 0 ≤ N a)
    (hmass : 0 < visitedPriorMass π N)
    (himprov : vπ ≤ visitedPriorQSum π N q / visitedPriorMass π N) :
    vπ ≤ vMix vπ π N q ∧
    vπ ≤ vMonotoneInterior vπ π N q ∧
    (0 < totalVisits N →
      vπ < visitedPriorQSum π N q / visitedPriorMass π N →
      vπ < vMonotoneInterior vπ π N q) := by
  sorry

/-- 4. Refutation of policy improvement for `v_monotone_interior = max(v_mix, v_backup)`:
    on the exact 3-action witness `π = (9/20, 1/20, 1/2)`, `N = (1, 9, 0)`, `q = (1/5, 1, -1)`
    (`v_π = -9/25 = -0.36`, `v_mix = 61/275`, `v_backup = 221/275`), even though the visited-Q
    scalar lower-bound hypothesis `v_π < visitedPriorQSum / visitedPriorMass` holds strictly,
    substituting `v_monotone_interior = 221/275` into `mctx._complete_qvalues` with `mctx` defaults
    `maxvisit_init = 50`, `value_scale = 1/10`, `max_b N_b = 9` puts over `7/10` (`rescale = false`)
    and over `2/3` (`rescale = true`) of the improved policy mass onto the unvisited losing action
    `a = 2` (`q_2 = -1`) and strictly VIOLATES policy improvement (`E_{π'}[q] < v_π`) in BOTH modes.
    In contrast, unmodified `mctx` `v_mix` strictly preserves policy improvement
    (`v_π < 0 < E_{π'_mix}[q]`) in both modes. -/
theorem v_monotone_interior_violates_policy_improvement :
    let vπ := expectedQ witnessPi witnessQ
    let v_m := vMix vπ witnessPi witnessN witnessQ
    let v_mono := vMonotoneInterior vπ witnessPi witnessN witnessQ
    let qCompMix := completedQ witnessN witnessQ v_m
    let qCompMono := completedQ witnessN witnessQ v_mono
    let piUnrescaledMix := improvedPolicy witnessPi (sigmaUnrescaled 50 (1 / 10) 9 qCompMix)
    let piUnrescaledMono := improvedPolicy witnessPi (sigmaUnrescaled 50 (1 / 10) 9 qCompMono)
    let piRescaledMix := improvedPolicy witnessPi (sigmaRescaled 50 (1 / 10) 9 (1 / 5) 1 qCompMix)
    let piRescaledMono := improvedPolicy witnessPi (sigmaRescaled 50 (1 / 10) 9 (1 / 5) 1 qCompMono)
    vπ < visitedPriorQSum witnessPi witnessN witnessQ / visitedPriorMass witnessPi witnessN ∧
    v_m < v_mono ∧
    v_mono = vBackup vπ witnessN witnessQ ∧
    (∀ a, 1 / 5 ≤ qCompMix a ∧ qCompMix a ≤ 1) ∧
    (∀ a, 1 / 5 ≤ qCompMono a ∧ qCompMono a ≤ 1) ∧
    (∀ a, 0 < piUnrescaledMono a) ∧ (∑ a, piUnrescaledMono a = 1) ∧
    (∀ a, 0 < piRescaledMono a) ∧ (∑ a, piRescaledMono a = 1) ∧
    7 / 10 < piUnrescaledMono 2 ∧
    2 / 3 < piRescaledMono 2 ∧
    expectedQ piUnrescaledMono witnessQ < vπ ∧
    expectedQ piRescaledMono witnessQ < vπ ∧
    vπ < expectedQ piUnrescaledMix witnessQ ∧
    0 < expectedQ piUnrescaledMix witnessQ ∧
    vπ < expectedQ piRescaledMix witnessQ ∧
    0 < expectedQ piRescaledMix witnessQ := by
  sorry

end ComparatorChallenges.GumbelMuZero
