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

/-! ### Helper lemmas for witness arithmetic and exponential bounds -/

private lemma witnessPi_pos : ∀ a, 0 < witnessPi a := by
  intro a
  fin_cases a <;> norm_num [witnessPi]

private lemma witnessPi_sum : ∑ a, witnessPi a = 1 := by
  simp [Fin.sum_univ_three, witnessPi]
  norm_num

private lemma witnessVPi_eq : expectedQ witnessPi witnessQ = -(9 / 25) := by
  simp [expectedQ, Fin.sum_univ_three, witnessPi, witnessQ]
  norm_num

private lemma witnessTotalVisits_eq : totalVisits witnessN = 10 := by
  simp [totalVisits, Fin.sum_univ_three, witnessN]
  norm_num

private lemma witnessVisitedMass_eq : visitedPriorMass witnessPi witnessN = 1 / 2 := by
  simp [visitedPriorMass, Fin.sum_univ_three, witnessPi, witnessN]
  norm_num

private lemma witnessVisitedQSum_eq : visitedPriorQSum witnessPi witnessN witnessQ = 7 / 50 := by
  simp [visitedPriorQSum, Fin.sum_univ_three, witnessPi, witnessN, witnessQ]
  norm_num

private lemma witnessVMix_eq :
    vMix (expectedQ witnessPi witnessQ) witnessPi witnessN witnessQ = 61 / 275 := by
  rw [vMix, witnessVPi_eq, witnessTotalVisits_eq, witnessVisitedMass_eq, witnessVisitedQSum_eq]
  norm_num

private lemma witnessVBackup_eq :
    vBackup (expectedQ witnessPi witnessQ) witnessN witnessQ = 221 / 275 := by
  rw [vBackup, witnessVPi_eq, witnessTotalVisits_eq]
  simp [Fin.sum_univ_three, witnessN, witnessQ]
  norm_num

private lemma witnessVMono_eq :
    vMonotoneInterior (expectedQ witnessPi witnessQ) witnessPi witnessN witnessQ = 221 / 275 := by
  rw [vMonotoneInterior, witnessVMix_eq, witnessVBackup_eq]
  exact max_eq_right (by norm_num)

private lemma completedQ_witness_eval (vFill : ℝ) :
    completedQ witnessN witnessQ vFill 0 = 1 / 5 ∧
    completedQ witnessN witnessQ vFill 1 = 1 ∧
    completedQ witnessN witnessQ vFill 2 = vFill := by
  refine ⟨?_, ?_, ?_⟩ <;> simp [completedQ, witnessN, witnessQ]

private lemma improvedPolicy_add_const {n : ℕ} (π σ : Fin n → ℝ) (c : ℝ) :
    improvedPolicy π (fun a => σ a + c) = improvedPolicy π σ := by
  funext a
  simp only [improvedPolicy, Real.exp_add]
  have hsum :
      (∑ b : Fin n, π b * (Real.exp (σ b) * Real.exp c)) =
        (∑ b : Fin n, π b * Real.exp (σ b)) * Real.exp c := by
    rw [Finset.sum_mul]
    refine Finset.sum_congr rfl fun b _ => ?_
    ring
  rw [hsum, ← mul_assoc, mul_div_mul_right _ _ (Real.exp_pos c).ne']

private lemma improvedPolicy_pos_and_sum {n : ℕ} [Nonempty (Fin n)]
    (π σ : Fin n → ℝ) (hπ : ∀ a, 0 < π a) :
    (∀ a, 0 < improvedPolicy π σ a) ∧ ∑ a : Fin n, improvedPolicy π σ a = 1 := by
  have hterm : ∀ a, 0 < π a * Real.exp (σ a) := fun a => mul_pos (hπ a) (Real.exp_pos _)
  have hZ : 0 < ∑ b : Fin n, π b * Real.exp (σ b) :=
    Finset.sum_pos (fun b _ => hterm b) Finset.univ_nonempty
  refine ⟨fun a => div_pos (hterm a) hZ, ?_⟩
  simp only [improvedPolicy]
  rw [← Finset.sum_div, div_self hZ.ne']

private lemma exp_le_half_taylor5 {x : ℝ} (hx0 : 0 ≤ x) (hx2 : x ≤ 2) :
    Real.exp x ≤
      (1 + (x / 2) + (x / 2) ^ 2 / 2 + (x / 2) ^ 3 / 6 + (x / 2) ^ 4 / 24 +
        (x / 2) ^ 5 * (6 / 600)) ^ 2 := by
  set y : ℝ := x / 2 with hy
  have hy0 : 0 ≤ y := by linarith
  have hy1 : |y| ≤ 1 := by rw [abs_of_nonneg hy0]; linarith
  have hbound := Real.exp_bound hy1 (n := 5) (by norm_num)
  rw [abs_of_nonneg hy0] at hbound
  have hsum : ∑ m ∈ Finset.range 5, y ^ m / (m.factorial : ℝ) =
      1 + y + y ^ 2 / 2 + y ^ 3 / 6 + y ^ 4 / 24 := by
    simp [Finset.sum_range_succ, Nat.factorial]
  rw [hsum] at hbound
  have hle : Real.exp y ≤
      1 + y + y ^ 2 / 2 + y ^ 3 / 6 + y ^ 4 / 24 + y ^ 5 * (6 / 600) := by
    have h1 := (abs_sub_le_iff.mp hbound).1
    have hfac : ((Nat.succ 5 : ℕ) : ℝ) / ((Nat.factorial 5 : ℕ) * (5 : ℕ)) = 6 / 600 := by
      norm_num [Nat.factorial]
    rw [hfac] at h1
    linarith
  have hexp_eq : Real.exp x = (Real.exp y) ^ 2 := by
    have hx : x = y + y := by linarith
    rw [hx, Real.exp_add, sq]
  rw [hexp_eq]
  exact pow_le_pow_left₀ (Real.exp_pos y).le hle 2

private lemma exp_neg_le_half_taylor4 {x : ℝ} (hx0 : 0 ≤ x) :
    Real.exp (-x) ≤ ((1 + (x / 2) + (x / 2) ^ 2 / 2 + (x / 2) ^ 3 / 6) ^ 2)⁻¹ := by
  set z : ℝ := x / 2 with hz
  have hz0 : 0 ≤ z := by linarith
  have hsum_le := Real.sum_le_exp_of_nonneg hz0 4
  have hsum : ∑ i ∈ Finset.range 4, z ^ i / (i.factorial : ℝ) =
      1 + z + z ^ 2 / 2 + z ^ 3 / 6 := by
    simp [Finset.sum_range_succ, Nat.factorial]
  rw [hsum] at hsum_le
  have hpos : 0 < 1 + z + z ^ 2 / 2 + z ^ 3 / 6 := by positivity
  have hsq : (1 + z + z ^ 2 / 2 + z ^ 3 / 6) ^ 2 ≤ Real.exp x := by
    have hx : x = z + z := by linarith
    rw [hx, Real.exp_add, ← sq]
    exact pow_le_pow_left₀ hpos.le hsum_le 2
  rw [Real.exp_neg]
  exact inv_anti₀ (pow_pos hpos 2) hsq

private lemma sixteen_le_exp_of_four_le {x : ℝ} (hx : 4 ≤ x) : (16 : ℝ) ≤ Real.exp x := by
  have h1 : (2 : ℝ) ≤ Real.exp 1 := by linarith [Real.add_one_le_exp (1 : ℝ)]
  have h4 : (16 : ℝ) ≤ Real.exp 4 := by
    have hpow : (2 : ℝ) ^ 4 ≤ (Real.exp 1) ^ 4 := pow_le_pow_left₀ (by norm_num) h1 4
    have hexp4 : (Real.exp 1) ^ 4 = Real.exp 4 := by
      rw [← Real.exp_nat_mul]
      norm_num
    rw [hexp4] at hpow
    linarith [show (2 : ℝ) ^ 4 = 16 by norm_num]
  exact le_trans h4 (Real.exp_le_exp.mpr hx)

/-! ### Challenge theorems -/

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
  dsimp only
  have hN0 : 0 < witnessN 0 := by norm_num [witnessN]
  have hN1 : 0 < witnessN 1 := by norm_num [witnessN]
  have hN2 : witnessN 2 = 0 := by norm_num [witnessN]
  have hvmix := witnessVMix_eq
  have hvbackup := witnessVBackup_eq
  have hmono := witnessVMono_eq
  have hcomp_mix :
      completedQ witnessN witnessQ (vMix (expectedQ witnessPi witnessQ) witnessPi witnessN witnessQ) 2 =
        61 / 275 := by
    rw [(completedQ_witness_eval _).2.2, hvmix]
  have hcomp_mono :
      completedQ witnessN witnessQ
        (vMonotoneInterior (expectedQ witnessPi witnessQ) witnessPi witnessN witnessQ) 2 =
        221 / 275 := by
    rw [(completedQ_witness_eval _).2.2, hmono]
  refine ⟨witnessPi_pos, witnessPi_sum, hN0, hN1, hN2, witnessVPi_eq, witnessTotalVisits_eq,
    witnessVisitedMass_eq, hvmix, hvbackup, ?_, ?_, hmono, hcomp_mix, hcomp_mono, ?_⟩
  · rw [hvbackup, hvmix]; norm_num
  · rw [hvmix, hvbackup]; norm_num
  · intro t ht1 ht2
    rw [hcomp_mix, hcomp_mono]
    exact ⟨ht1, ht2⟩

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
  refine ⟨le_max_left _ _, le_max_right _ _, ?_, ?_⟩
  · intro hlt
    have heq : vMonotoneInterior vπ π N q = vBackup vπ N q :=
      max_eq_right (le_of_lt hlt)
    exact ⟨by rwa [heq], heq⟩
  · intro hle
    exact max_eq_left hle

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
  dsimp only
  have hvpi := witnessVPi_eq
  have hvmix := witnessVMix_eq
  have hvbackup := witnessVBackup_eq
  have hmono := witnessVMono_eq
  have hhyp :
      expectedQ witnessPi witnessQ <
        visitedPriorQSum witnessPi witnessN witnessQ / visitedPriorMass witnessPi witnessN := by
    rw [hvpi, witnessVisitedQSum_eq, witnessVisitedMass_eq]
    norm_num
  have hlt : vMix (expectedQ witnessPi witnessQ) witnessPi witnessN witnessQ <
      vMonotoneInterior (expectedQ witnessPi witnessQ) witnessPi witnessN witnessQ := by
    rw [hvmix, hmono]; norm_num
  have hmono_eq_backup :
      vMonotoneInterior (expectedQ witnessPi witnessQ) witnessPi witnessN witnessQ =
        vBackup (expectedQ witnessPi witnessQ) witnessN witnessQ := by
    rw [hmono, hvbackup]
  have hrange_mix : ∀ a,
      1 / 5 ≤ completedQ witnessN witnessQ
        (vMix (expectedQ witnessPi witnessQ) witnessPi witnessN witnessQ) a ∧
      completedQ witnessN witnessQ
        (vMix (expectedQ witnessPi witnessQ) witnessPi witnessN witnessQ) a ≤ 1 := by
    intro a
    rcases completedQ_witness_eval
      (vMix (expectedQ witnessPi witnessQ) witnessPi witnessN witnessQ) with ⟨h0, h1, h2⟩
    fin_cases a
    · change 1 / 5 ≤ completedQ witnessN witnessQ _ 0 ∧ completedQ witnessN witnessQ _ 0 ≤ 1
      rw [h0]; norm_num
    · change 1 / 5 ≤ completedQ witnessN witnessQ _ 1 ∧ completedQ witnessN witnessQ _ 1 ≤ 1
      rw [h1]; norm_num
    · change 1 / 5 ≤ completedQ witnessN witnessQ _ 2 ∧ completedQ witnessN witnessQ _ 2 ≤ 1
      rw [h2, hvmix]; norm_num
  have hrange_mono : ∀ a,
      1 / 5 ≤ completedQ witnessN witnessQ
        (vMonotoneInterior (expectedQ witnessPi witnessQ) witnessPi witnessN witnessQ) a ∧
      completedQ witnessN witnessQ
        (vMonotoneInterior (expectedQ witnessPi witnessQ) witnessPi witnessN witnessQ) a ≤ 1 := by
    intro a
    rcases completedQ_witness_eval
      (vMonotoneInterior (expectedQ witnessPi witnessQ) witnessPi witnessN witnessQ) with ⟨h0, h1, h2⟩
    fin_cases a
    · change 1 / 5 ≤ completedQ witnessN witnessQ _ 0 ∧ completedQ witnessN witnessQ _ 0 ≤ 1
      rw [h0]; norm_num
    · change 1 / 5 ≤ completedQ witnessN witnessQ _ 1 ∧ completedQ witnessN witnessQ _ 1 ≤ 1
      rw [h1]; norm_num
    · change 1 / 5 ≤ completedQ witnessN witnessQ _ 2 ∧ completedQ witnessN witnessQ _ 2 ≤ 1
      rw [h2, hmono]; norm_num
  have hdist_unres_mono :=
    improvedPolicy_pos_and_sum witnessPi
      (sigmaUnrescaled 50 (1 / 10) 9
        (completedQ witnessN witnessQ
          (vMonotoneInterior (expectedQ witnessPi witnessQ) witnessPi witnessN witnessQ)))
      witnessPi_pos
  have hdist_res_mono :=
    improvedPolicy_pos_and_sum witnessPi
      (sigmaRescaled 50 (1 / 10) 9 (1 / 5) 1
        (completedQ witnessN witnessQ
          (vMonotoneInterior (expectedQ witnessPi witnessQ) witnessPi witnessN witnessQ)))
      witnessPi_pos
  -- Reduce both unrescaled (scale = 59/10) and rescaled (scale = 59/8) to shifted linear weights
  -- with exponent 0 at the unvisited action `a = 2`.
  have hshift_unres : ∀ vFill : ℝ,
      improvedPolicy witnessPi
        (sigmaUnrescaled 50 (1 / 10) 9 (completedQ witnessN witnessQ vFill)) =
      improvedPolicy witnessPi
        (fun a => (59 / 10 : ℝ) * (completedQ witnessN witnessQ vFill a - vFill)) := by
    intro vFill
    have heq : sigmaUnrescaled 50 (1 / 10) 9 (completedQ witnessN witnessQ vFill) =
        fun a => (59 / 10 : ℝ) * (completedQ witnessN witnessQ vFill a - vFill) +
          ((59 / 10 : ℝ) * vFill) := by
      funext a; simp [sigmaUnrescaled]; ring
    rw [heq, improvedPolicy_add_const]
  have hshift_res : ∀ vFill : ℝ,
      improvedPolicy witnessPi
        (sigmaRescaled 50 (1 / 10) 9 (1 / 5) 1 (completedQ witnessN witnessQ vFill)) =
      improvedPolicy witnessPi
        (fun a => (59 / 8 : ℝ) * (completedQ witnessN witnessQ vFill a - vFill)) := by
    intro vFill
    have heq : sigmaRescaled 50 (1 / 10) 9 (1 / 5) 1 (completedQ witnessN witnessQ vFill) =
        fun a => (59 / 8 : ℝ) * (completedQ witnessN witnessQ vFill a - vFill) +
          ((59 / 8 : ℝ) * (vFill - 1 / 5)) := by
      funext a; simp [sigmaRescaled]; ring
    rw [heq, improvedPolicy_add_const]
  -- Helper: evaluate `expectedQ` and action-2 mass for shifted scale `s` and fill `vFill`.
  have hpi2_gt : ∀ (s vFill thresh : ℝ),
      thresh * ((9 / 20 : ℝ) * Real.exp (s * (1 / 5 - vFill)) +
        (1 / 20 : ℝ) * Real.exp (s * (1 - vFill))) < (1 - thresh) * (1 / 2) →
      thresh < improvedPolicy witnessPi
        (fun a => s * (completedQ witnessN witnessQ vFill a - vFill)) 2 := by
    intro s vFill thresh hineq
    rcases completedQ_witness_eval vFill with ⟨h0, h1, h2⟩
    simp only [improvedPolicy, Fin.sum_univ_three, witnessPi, Matrix.cons_val_zero,
      Matrix.cons_val_one, Matrix.cons_val, h0, h1, h2, sub_self, mul_zero, Real.exp_zero, mul_one]
    have hZ : 0 < (9 / 20 : ℝ) * Real.exp (s * (1 / 5 - vFill)) +
        (1 / 20 : ℝ) * Real.exp (s * (1 - vFill)) + 1 / 2 := by positivity
    rw [lt_div_iff₀ hZ]
    linarith
  have hcomb : ∀ a b c d : ℝ,
      a / d * (1 / 5) + b / d * 1 + c / d * (-1) = (a / 5 + b - c) / d :=
    fun _ _ _ _ => by ring
  have heq_lt_vpi : ∀ (s vFill : ℝ),
      63 * Real.exp (s * (1 / 5 - vFill)) + 17 * Real.exp (s * (1 - vFill)) < 80 →
      expectedQ (improvedPolicy witnessPi
        (fun a => s * (completedQ witnessN witnessQ vFill a - vFill))) witnessQ < -(9 / 25) := by
    intro s vFill hineq
    rcases completedQ_witness_eval vFill with ⟨h0, h1, h2⟩
    simp only [expectedQ, improvedPolicy, Fin.sum_univ_three, h0, h1, h2, sub_self,
      mul_zero, Real.exp_zero, mul_one]
    simp only [witnessPi, witnessQ, Matrix.cons_val_zero, Matrix.cons_val_one, Matrix.cons_val]
    have hZ : 0 < (9 / 20 : ℝ) * Real.exp (s * (1 / 5 - vFill)) +
        (1 / 20 : ℝ) * Real.exp (s * (1 - vFill)) + 1 / 2 := by positivity
    rw [hcomb, div_lt_iff₀ hZ]
    linarith
  have heq_pos_mix : ∀ (s : ℝ),
      4 ≤ s * (1 - 61 / 275) →
      0 < expectedQ (improvedPolicy witnessPi
        (fun a => s * (completedQ witnessN witnessQ (61 / 275) a - 61 / 275))) witnessQ := by
    intro s hs4
    rcases completedQ_witness_eval (61 / 275 : ℝ) with ⟨h0, h1, h2⟩
    simp only [expectedQ, improvedPolicy, Fin.sum_univ_three, h0, h1, h2, sub_self,
      mul_zero, Real.exp_zero, mul_one]
    simp only [witnessPi, witnessQ, Matrix.cons_val_zero, Matrix.cons_val_one, Matrix.cons_val]
    have hZ : 0 < (9 / 20 : ℝ) * Real.exp (s * (1 / 5 - 61 / 275)) +
        (1 / 20 : ℝ) * Real.exp (s * (1 - 61 / 275)) + 1 / 2 := by positivity
    have he16 : (16 : ℝ) ≤ Real.exp (s * (1 - 61 / 275)) := sixteen_le_exp_of_four_le hs4
    have he0 : 0 < Real.exp (s * (1 / 5 - 61 / 275)) := Real.exp_pos _
    rw [hcomb, lt_div_iff₀ hZ]
    linarith
  -- Exponential upper bounds for unrescaled (`s = 59/10`, `v_mono = 221/275`).
  have hunres_neg : Real.exp ((59 / 10 : ℝ) * (1 / 5 - 221 / 275)) ≤
      ((1 + (4897 / 2750 : ℝ) + (4897 / 2750 : ℝ) ^ 2 / 2 + (4897 / 2750 : ℝ) ^ 3 / 6) ^ 2)⁻¹ := by
    have heq : (59 / 10 : ℝ) * (1 / 5 - 221 / 275) = -(4897 / 1375 : ℝ) := by norm_num
    rw [heq]
    have h := exp_neg_le_half_taylor4 (x := 4897 / 1375) (by norm_num)
    have hhalf : (4897 / 1375 : ℝ) / 2 = 4897 / 2750 := by norm_num
    rwa [hhalf] at h
  have hunres_pos : Real.exp ((59 / 10 : ℝ) * (1 - 221 / 275)) ≤
      (1 + (1593 / 2750 : ℝ) + (1593 / 2750 : ℝ) ^ 2 / 2 + (1593 / 2750 : ℝ) ^ 3 / 6 +
        (1593 / 2750 : ℝ) ^ 4 / 24 + (1593 / 2750 : ℝ) ^ 5 * (6 / 600)) ^ 2 := by
    have heq : (59 / 10 : ℝ) * (1 - 221 / 275) = 1593 / 1375 := by norm_num
    rw [heq]
    have h := exp_le_half_taylor5 (x := 1593 / 1375) (by norm_num) (by norm_num)
    have hhalf : (1593 / 1375 : ℝ) / 2 = 1593 / 2750 := by norm_num
    rwa [hhalf] at h
  -- Exponential upper bounds for rescaled (`s = 59/8`, `v_mono = 221/275`).
  have hres_neg : Real.exp ((59 / 8 : ℝ) * (1 / 5 - 221 / 275)) ≤
      ((1 + (4897 / 2200 : ℝ) + (4897 / 2200 : ℝ) ^ 2 / 2 + (4897 / 2200 : ℝ) ^ 3 / 6) ^ 2)⁻¹ := by
    have heq : (59 / 8 : ℝ) * (1 / 5 - 221 / 275) = -(4897 / 1100 : ℝ) := by norm_num
    rw [heq]
    have h := exp_neg_le_half_taylor4 (x := 4897 / 1100) (by norm_num)
    have hhalf : (4897 / 1100 : ℝ) / 2 = 4897 / 2200 := by norm_num
    rwa [hhalf] at h
  have hres_pos : Real.exp ((59 / 8 : ℝ) * (1 - 221 / 275)) ≤
      (1 + (1593 / 2200 : ℝ) + (1593 / 2200 : ℝ) ^ 2 / 2 + (1593 / 2200 : ℝ) ^ 3 / 6 +
        (1593 / 2200 : ℝ) ^ 4 / 24 + (1593 / 2200 : ℝ) ^ 5 * (6 / 600)) ^ 2 := by
    have heq : (59 / 8 : ℝ) * (1 - 221 / 275) = 1593 / 1100 := by norm_num
    rw [heq]
    have h := exp_le_half_taylor5 (x := 1593 / 1100) (by norm_num) (by norm_num)
    have hhalf : (1593 / 1100 : ℝ) / 2 = 1593 / 2200 := by norm_num
    rwa [hhalf] at h
  have hpi2_unres :
      7 / 10 < improvedPolicy witnessPi
        (sigmaUnrescaled 50 (1 / 10) 9
          (completedQ witnessN witnessQ
            (vMonotoneInterior (expectedQ witnessPi witnessQ) witnessPi witnessN witnessQ))) 2 := by
    rw [hmono, hshift_unres]
    apply hpi2_gt
    have hnum : (7 / 10 : ℝ) *
        ((9 / 20 : ℝ) *
          ((1 + (4897 / 2750 : ℝ) + (4897 / 2750 : ℝ) ^ 2 / 2 +
            (4897 / 2750 : ℝ) ^ 3 / 6) ^ 2)⁻¹ +
          (1 / 20 : ℝ) *
          (1 + (1593 / 2750 : ℝ) + (1593 / 2750 : ℝ) ^ 2 / 2 + (1593 / 2750 : ℝ) ^ 3 / 6 +
            (1593 / 2750 : ℝ) ^ 4 / 24 + (1593 / 2750 : ℝ) ^ 5 * (6 / 600)) ^ 2) <
        (1 - 7 / 10) * (1 / 2) := by norm_num
    linarith
  have hpi2_res :
      2 / 3 < improvedPolicy witnessPi
        (sigmaRescaled 50 (1 / 10) 9 (1 / 5) 1
          (completedQ witnessN witnessQ
            (vMonotoneInterior (expectedQ witnessPi witnessQ) witnessPi witnessN witnessQ))) 2 := by
    rw [hmono, hshift_res]
    apply hpi2_gt
    have hnum : (2 / 3 : ℝ) *
        ((9 / 20 : ℝ) *
          ((1 + (4897 / 2200 : ℝ) + (4897 / 2200 : ℝ) ^ 2 / 2 +
            (4897 / 2200 : ℝ) ^ 3 / 6) ^ 2)⁻¹ +
          (1 / 20 : ℝ) *
          (1 + (1593 / 2200 : ℝ) + (1593 / 2200 : ℝ) ^ 2 / 2 + (1593 / 2200 : ℝ) ^ 3 / 6 +
            (1593 / 2200 : ℝ) ^ 4 / 24 + (1593 / 2200 : ℝ) ^ 5 * (6 / 600)) ^ 2) <
        (1 - 2 / 3) * (1 / 2) := by norm_num
    linarith
  have hfail_unres :
      expectedQ (improvedPolicy witnessPi
        (sigmaUnrescaled 50 (1 / 10) 9
          (completedQ witnessN witnessQ
            (vMonotoneInterior (expectedQ witnessPi witnessQ) witnessPi witnessN witnessQ))))
        witnessQ < expectedQ witnessPi witnessQ := by
    rw [hmono, hvpi, hshift_unres]
    apply heq_lt_vpi
    have hnum : (63 : ℝ) *
        ((1 + (4897 / 2750 : ℝ) + (4897 / 2750 : ℝ) ^ 2 / 2 +
          (4897 / 2750 : ℝ) ^ 3 / 6) ^ 2)⁻¹ +
        (17 : ℝ) *
        (1 + (1593 / 2750 : ℝ) + (1593 / 2750 : ℝ) ^ 2 / 2 + (1593 / 2750 : ℝ) ^ 3 / 6 +
          (1593 / 2750 : ℝ) ^ 4 / 24 + (1593 / 2750 : ℝ) ^ 5 * (6 / 600)) ^ 2 < 80 := by
      norm_num
    linarith
  have hfail_res :
      expectedQ (improvedPolicy witnessPi
        (sigmaRescaled 50 (1 / 10) 9 (1 / 5) 1
          (completedQ witnessN witnessQ
            (vMonotoneInterior (expectedQ witnessPi witnessQ) witnessPi witnessN witnessQ))))
        witnessQ < expectedQ witnessPi witnessQ := by
    rw [hmono, hvpi, hshift_res]
    apply heq_lt_vpi
    have hnum : (63 : ℝ) *
        ((1 + (4897 / 2200 : ℝ) + (4897 / 2200 : ℝ) ^ 2 / 2 +
          (4897 / 2200 : ℝ) ^ 3 / 6) ^ 2)⁻¹ +
        (17 : ℝ) *
        (1 + (1593 / 2200 : ℝ) + (1593 / 2200 : ℝ) ^ 2 / 2 + (1593 / 2200 : ℝ) ^ 3 / 6 +
          (1593 / 2200 : ℝ) ^ 4 / 24 + (1593 / 2200 : ℝ) ^ 5 * (6 / 600)) ^ 2 < 80 := by
      norm_num
    linarith
  have hmix_pos_unres :
      0 < expectedQ (improvedPolicy witnessPi
        (sigmaUnrescaled 50 (1 / 10) 9
          (completedQ witnessN witnessQ
            (vMix (expectedQ witnessPi witnessQ) witnessPi witnessN witnessQ)))) witnessQ := by
    rw [hvmix, hshift_unres]
    exact heq_pos_mix (59 / 10) (by norm_num)
  have hmix_pos_res :
      0 < expectedQ (improvedPolicy witnessPi
        (sigmaRescaled 50 (1 / 10) 9 (1 / 5) 1
          (completedQ witnessN witnessQ
            (vMix (expectedQ witnessPi witnessQ) witnessPi witnessN witnessQ)))) witnessQ := by
    rw [hvmix, hshift_res]
    exact heq_pos_mix (59 / 8) (by norm_num)
  have hvpi_neg : expectedQ witnessPi witnessQ < 0 := by rw [hvpi]; norm_num
  refine ⟨hhyp, hlt, hmono_eq_backup, hrange_mix, hrange_mono,
    hdist_unres_mono.1, hdist_unres_mono.2, hdist_res_mono.1, hdist_res_mono.2,
    hpi2_unres, hpi2_res, hfail_unres, hfail_res,
    lt_trans hvpi_neg hmix_pos_unres, hmix_pos_unres,
    lt_trans hvpi_neg hmix_pos_res, hmix_pos_res⟩

end ComparatorChallenges.GumbelMuZero
