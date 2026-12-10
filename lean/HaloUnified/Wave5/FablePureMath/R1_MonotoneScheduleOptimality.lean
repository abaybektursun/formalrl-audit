import HaloUnified.Wave5.FablePureMath.R1_Core
import Mathlib.Data.Fintype.Pi
import Mathlib.Data.Fintype.Prod
import Mathlib.Algebra.BigOperators.Fin
import Mathlib.Algebra.BigOperators.Group.Finset.Piecewise
import Mathlib.Tactic.NormNum
import Mathlib.Tactic.Ring

/-!
# G1.2 — Monotone Threshold Theorem (`Theorem-Ref` Claim 4 / T3) & `Refutation-Case` (plus `K1`, `K3`) Necessity

Proves `Theorem-Ref` Claim 4 (Theorem T3):
1. **Exchange Lemmas**: swapping an out-of-order same-class pair `(j, j')` (`j < j'`) preserves
   total cost, total approximation error, per-class choice counts, and feasibility under `(H1, H2, H3)`
   or `(H1, H2', H3)`.
2. **Involution-Based Inversion-Count Descent (`classInvCount_swap_lt`)**: swapping any same-class
   inversion strictly decreases the total number of same-class inversions via a 1-line involution.
3. **Monotone Storage Dominance (`monotone_mem_dominance_H2`, `monotone_mem_dominance_H2'`)**:
   every feasible schedule is matched in cost, approximation error, and per-class counts by a
   feasible class-monotone (`m(y_i)` non-decreasing) schedule.
4. **Monotone `R..Q..X` Threshold Dominance & Optimality (`monotone_threshold_RQX_dominance`,
   `exists_optimal_monotone_threshold`)**: every feasible (and hence optimal) schedule is matched
   by a feasible schedule in the canonical `R ... R Q ... Q X ... X` monotone threshold family.
5. **Constructive Hypothesis Necessity (`Refutation-Case`, `Refutation-Case`, `Refutation-Case`)**:
   - `counterexample_R1_K2_reference`: exact `Refutation-Case(a)` (`N = 3`, `M = (1, 7, 2)`), where `(Q, R, Q)` is
     uniquely feasible and NO monotone schedule is feasible.
   - `counterexample_R1_K2_strict_cost`: `N = 3`, `M = (1, 7, 3)`, `t = (4, 3, 0)`, where monotone `(Q, Q, Q)`
     is feasible (best monotone cost `9`) yet non-monotone `(Q, R, X)` is feasible with cost `7 < 9`.
   - `counterexample_R1_K1_without_H3`: exact `Refutation-Case` (`N = 2`, `M = (4, 4)`), dropping `H3` gives
     non-monotone `(X, Q)` with cost `1 < 2` (best monotone cost).
   - `counterexample_R1_K3_without_H1`: exact `Refutation-Case` (`N = 2`, `M = (1, 1)`), dropping `H1` gives
     non-monotone `(X, R)` with cost `1 < 5` (best monotone cost).
-/

namespace PureMathWave5.R1


open scoped BigOperators

/-- Schedule obtained by exchanging the choices at stages `j` and `j'`. -/
def swapSchedule {N : ℕ} (y : Fin N → Choice) (j j' : Fin N) : Fin N → Choice :=
  y ∘ Equiv.swap j j'

@[simp] theorem swapSchedule_left {N : ℕ} (y : Fin N → Choice) (j j' : Fin N) :
    swapSchedule y j j' j = y j' := by
  simp [swapSchedule]

@[simp] theorem swapSchedule_right {N : ℕ} (y : Fin N → Choice) (j j' : Fin N) :
    swapSchedule y j j' j' = y j := by
  simp [swapSchedule]

theorem swapSchedule_of_ne {N : ℕ} (y : Fin N → Choice) {j j' i : Fin N}
    (hij : i ≠ j) (hij' : i ≠ j') :
    swapSchedule y j j' i = y i := by
  simp [swapSchedule, Equiv.swap_apply_of_ne_of_ne hij hij']

/-- Swapping two same-class stages leaves total operation cost unchanged under `(H1)`. -/
theorem totalCost_swap {N K : ℕ} (inst : ChainInstance N K) (hH1 : H1 inst)
    (y : Fin N → Choice) {j j' : Fin N} (hcls : inst.cls j = inst.cls j') :
    totalCost inst (swapSchedule y j j') = totalCost inst y := by
  unfold totalCost swapSchedule
  have ht_eq : ∀ c, inst.t j c = inst.t j' c := (hH1 j j' hcls).2.2.1
  have hpoint : ∀ i : Fin N,
      inst.t i (y (Equiv.swap j j' i)) = inst.t (Equiv.swap j j' i) (y (Equiv.swap j j' i)) := by
    intro i
    by_cases hij : i = j
    · rw [hij, Equiv.swap_apply_left, ht_eq]
    · by_cases hij' : i = j'
      · rw [hij', Equiv.swap_apply_right, ht_eq]
      · rw [Equiv.swap_apply_of_ne_of_ne hij hij']
  simp_rw [Function.comp_apply, hpoint]
  exact Equiv.sum_comp (Equiv.swap j j') (fun i => inst.t i (y i))

/-- Swapping two same-class stages leaves total approximation error unchanged under `(H1)`. -/
theorem totalError_swap {N K : ℕ} (inst : ChainInstance N K) (hH1 : H1 inst)
    (y : Fin N → Choice) {j j' : Fin N} (hcls : inst.cls j = inst.cls j') :
    totalError inst (swapSchedule y j j') = totalError inst y := by
  unfold totalError swapSchedule
  have he_eq : ∀ c, inst.e j c = inst.e j' c := (hH1 j j' hcls).2.2.2
  have hpoint : ∀ i : Fin N,
      inst.e i (y (Equiv.swap j j' i)) = inst.e (Equiv.swap j j' i) (y (Equiv.swap j j' i)) := by
    intro i
    by_cases hij : i = j
    · rw [hij, Equiv.swap_apply_left, he_eq]
    · by_cases hij' : i = j'
      · rw [hij', Equiv.swap_apply_right, he_eq]
      · rw [Equiv.swap_apply_of_ne_of_ne hij hij']
  simp_rw [Function.comp_apply, hpoint]
  exact Equiv.sum_comp (Equiv.swap j j') (fun i => inst.e i (y i))

/-- Swapping two same-class stages preserves the multiset / count of choices in every class. -/
theorem sameClassCounts_swap {N K : ℕ} (cls : Fin N → Fin K)
    (y : Fin N → Choice) {j j' : Fin N} (hcls : cls j = cls j') :
    SameClassCounts cls y (swapSchedule y j j') := by
  have hcls_swap : ∀ i : Fin N, cls (Equiv.swap j j' i) = cls i := by
    intro i
    by_cases hij : i = j
    · rw [hij, Equiv.swap_apply_left, hcls]
    · by_cases hij' : i = j'
      · rw [hij', Equiv.swap_apply_right, hcls]
      · rw [Equiv.swap_apply_of_ne_of_ne hij hij']
  intro k c
  symm
  refine Finset.card_bij (fun i _ => Equiv.swap j j' i) ?_ ?_ ?_
  · intro i hi
    have hmem := (Finset.mem_filter.mp hi).2
    refine Finset.mem_filter.mpr ⟨Finset.mem_univ _, ?_, hmem.2⟩
    rw [hcls_swap i, hmem.1]
  · intro i₁ _ i₂ _ h
    exact (Equiv.swap j j').injective h
  · intro i hi
    have hmem := (Finset.mem_filter.mp hi).2
    refine ⟨Equiv.swap j j' i, ?_, Equiv.swap_apply_self _ _ _⟩
    refine Finset.mem_filter.mpr ⟨Finset.mem_univ _, ?_, ?_⟩
    · rw [hcls_swap i, hmem.1]
    · simp only [swapSchedule, Function.comp_apply, Equiv.swap_apply_self]
      exact hmem.2

/-- Exact prefix-storage effect of swapping two same-class stages `j < j'` under `(H1)`:
- unchanged for `k ≤ j` and `k > j'`;
- shifted by `-(m(y_j) - m(y_{j'}))` for `j < k ≤ j'`. -/
theorem prefixMemAt_swap {N K : ℕ} (inst : ChainInstance N K) (hH1 : H1 inst)
    (y : Fin N → Choice) {j j' : Fin N} (hjj' : j < j') (hcls : inst.cls j = inst.cls j')
    (k : ℕ) :
    (k ≤ j.val → prefixMemAt inst.m (swapSchedule y j j') k = prefixMemAt inst.m y k) ∧
    (j.val < k → k ≤ j'.val →
      prefixMemAt inst.m (swapSchedule y j j') k =
        prefixMemAt inst.m y k - (inst.m j (y j) - inst.m j (y j'))) ∧
    (j'.val < k → prefixMemAt inst.m (swapSchedule y j j') k = prefixMemAt inst.m y k) := by
  have hm_eq : ∀ c, inst.m j c = inst.m j' c := (hH1 j j' hcls).1
  have hne : j ≠ j' := ne_of_lt hjj'
  have hjj'_val : j.val < j'.val := hjj'
  refine ⟨?_, ?_, ?_⟩
  · intro hk
    unfold prefixMemAt
    refine Finset.sum_congr rfl (fun i hi => ?_)
    have hi_lt : i.val < k := (Finset.mem_filter.mp hi).2
    have hij : i ≠ j := fun h => by rw [h] at hi_lt; omega
    have hij' : i ≠ j' := fun h => by rw [h] at hi_lt; omega
    rw [swapSchedule_of_ne y hij hij']
  · intro hjk hkj'
    unfold prefixMemAt
    set S := Finset.univ.filter (fun i : Fin N => i.val < k)
    have hj_mem : j ∈ S := Finset.mem_filter.mpr ⟨Finset.mem_univ j, hjk⟩
    rw [← Finset.add_sum_erase S (fun i => inst.m i (swapSchedule y j j' i)) hj_mem,
        ← Finset.add_sum_erase S (fun i => inst.m i (y i)) hj_mem]
    have hrest :
        ∑ x ∈ S.erase j, inst.m x (swapSchedule y j j' x) =
        ∑ x ∈ S.erase j, inst.m x (y x) := by
      refine Finset.sum_congr rfl (fun i hi => ?_)
      have ⟨hij, hi_mem⟩ := Finset.mem_erase.mp hi
      have hi_lt : i.val < k := (Finset.mem_filter.mp hi_mem).2
      have hij' : i ≠ j' := fun h => by rw [h] at hi_lt; omega
      rw [swapSchedule_of_ne y hij hij']
    rw [hrest, swapSchedule_left]
    ring
  · intro hk
    unfold prefixMemAt
    set S := Finset.univ.filter (fun i : Fin N => i.val < k)
    have hj_mem : j ∈ S := Finset.mem_filter.mpr ⟨Finset.mem_univ j, lt_trans hjj'_val hk⟩
    have hj'_mem : j' ∈ S.erase j :=
      Finset.mem_erase.mpr ⟨hne.symm, Finset.mem_filter.mpr ⟨Finset.mem_univ j', hk⟩⟩
    rw [← Finset.add_sum_erase S (fun i => inst.m i (swapSchedule y j j' i)) hj_mem,
        ← Finset.add_sum_erase (S.erase j) (fun i => inst.m i (swapSchedule y j j' i)) hj'_mem]
    rw [← Finset.add_sum_erase S (fun i => inst.m i (y i)) hj_mem,
        ← Finset.add_sum_erase (S.erase j) (fun i => inst.m i (y i)) hj'_mem]
    have hrest :
        ∑ x ∈ (S.erase j).erase j', inst.m x (swapSchedule y j j' x) =
        ∑ x ∈ (S.erase j).erase j', inst.m x (y x) := by
      refine Finset.sum_congr rfl (fun i hi => ?_)
      have ⟨hij', hi'⟩ := Finset.mem_erase.mp hi
      have ⟨hij, _⟩ := Finset.mem_erase.mp hi'
      rw [swapSchedule_of_ne y hij hij']
    rw [hrest, swapSchedule_left, swapSchedule_right, hm_eq (y j), hm_eq (y j')]
    ring

/-- **Core Exchange Lemma under `(H1, H2, H3)`**:
Swapping an inverted same-class pair `j < j'` with `m(y_j) > m(y_{j'})` preserves feasibility. -/
theorem exchange_feasible_H2 {N K : ℕ} (inst : ChainInstance N K)
    (hNonneg : NonnegMem inst) (hH1 : H1 inst) (hH2 : H2 inst) (hH3 : H3 inst)
    {y : Fin N → Choice} (hFeas : Feasible inst y)
    {j j' : Fin N} (hjj' : j < j') (hcls : inst.cls j = inst.cls j')
    (hInv : inst.m j' (y j') < inst.m j (y j)) :
    Feasible inst (swapSchedule y j j') := by
  have hm_eq := (hH1 j j' hcls).1
  have ha_eq := (hH1 j j' hcls).2.1
  have hInv_j : inst.m j (y j') < inst.m j (y j) := by rwa [hm_eq (y j')]
  refine ⟨?_, ?_⟩
  · intro i
    have hswapP := prefixMemAt_swap inst hH1 y hjj' hcls i.val
    by_cases hlt : i.val < j.val
    · have hij : i ≠ j := fun h => by rw [h] at hlt; omega
      have hij' : i ≠ j' := fun h => by rw [h] at hlt; exact absurd hlt (not_lt_of_gt hjj')
      rw [hswapP.1 (Nat.le_of_lt hlt), swapSchedule_of_ne y hij hij']
      exact hFeas.1 i
    · by_cases heqj : i = j
      · rw [heqj] at hswapP ⊢
        rw [hswapP.1 (le_refl _), swapSchedule_left, ha_eq (y j')]
        have hPmono : prefixMemAt inst.m y j.val ≤ prefixMemAt inst.m y j'.val :=
          prefixMemAt_mono inst.m y (fun r => hNonneg r (y r)) (Nat.le_of_lt hjj')
        have hMj' := hFeas.1 j'
        have hMmono := hH2 j j' hjj' hcls
        linarith
      · by_cases hlt' : i.val < j'.val
        · have hjlt : j.val < i.val := by
            have : i.val ≠ j.val := fun h => heqj (Fin.ext h)
            omega
          have hij' : i ≠ j' := fun h => by rw [h] at hlt'; omega
          rw [hswapP.2.1 hjlt (Nat.le_of_lt hlt'), swapSchedule_of_ne y heqj hij']
          have hMi := hFeas.1 i
          linarith
        · by_cases heqj' : i = j'
          · rw [heqj'] at hswapP ⊢
            rw [hswapP.2.1 hjj' (le_refl _), swapSchedule_right, ← ha_eq (y j)]
            have hnet : inst.a j (y j) - inst.m j (y j) ≤
                inst.a j (y j') - inst.m j (y j') := hH3 j (y j') (y j) hInv_j
            have hMj' := hFeas.1 j'
            rw [← ha_eq (y j')] at hMj'
            linarith
          · have hj'lt : j'.val < i.val := by
              have : i.val ≠ j'.val := fun h => heqj' (Fin.ext h)
              omega
            rw [hswapP.2.2 hj'lt, swapSchedule_of_ne y heqj heqj']
            exact hFeas.1 i
  · rw [totalError_swap inst hH1 y hcls]
    exact hFeas.2

/-- **Core Exchange Lemma under `(H1, H2', H3)`** (no monotonicity of `M_i` needed):
Swapping an inverted same-class pair `j < j'` with `m(y_j) > m(y_{j'})` preserves feasibility. -/
theorem exchange_feasible_H2' {N K : ℕ} (inst : ChainInstance N K)
    (hH1 : H1 inst) (hH2' : H2' inst) (hH3 : H3 inst)
    {y : Fin N → Choice} (hFeas : Feasible inst y)
    {j j' : Fin N} (hjj' : j < j') (hcls : inst.cls j = inst.cls j')
    (hInv : inst.m j' (y j') < inst.m j (y j)) :
    Feasible inst (swapSchedule y j j') := by
  have hm_eq := (hH1 j j' hcls).1
  have ha_eq := (hH1 j j' hcls).2.1
  have hInv_j : inst.m j (y j') < inst.m j (y j) := by rwa [hm_eq (y j')]
  refine ⟨?_, ?_⟩
  · intro i
    have hswapP := prefixMemAt_swap inst hH1 y hjj' hcls i.val
    by_cases hlt : i.val < j.val
    · have hij : i ≠ j := fun h => by rw [h] at hlt; omega
      have hij' : i ≠ j' := fun h => by rw [h] at hlt; exact absurd hlt (not_lt_of_gt hjj')
      rw [hswapP.1 (Nat.le_of_lt hlt), swapSchedule_of_ne y hij hij']
      exact hFeas.1 i
    · by_cases heqj : i = j
      · rw [heqj] at hswapP ⊢
        rw [hswapP.1 (le_refl _), swapSchedule_left]
        have ha_le : inst.a j (y j') ≤ inst.a j (y j) := hH2' j (y j') (y j) (le_of_lt hInv_j)
        have hMj := hFeas.1 j
        linarith
      · by_cases hlt' : i.val < j'.val
        · have hjlt : j.val < i.val := by
            have : i.val ≠ j.val := fun h => heqj (Fin.ext h)
            omega
          have hij' : i ≠ j' := fun h => by rw [h] at hlt'; omega
          rw [hswapP.2.1 hjlt (Nat.le_of_lt hlt'), swapSchedule_of_ne y heqj hij']
          have hMi := hFeas.1 i
          linarith
        · by_cases heqj' : i = j'
          · rw [heqj'] at hswapP ⊢
            rw [hswapP.2.1 hjj' (le_refl _), swapSchedule_right, ← ha_eq (y j)]
            have hnet : inst.a j (y j) - inst.m j (y j) ≤
                inst.a j (y j') - inst.m j (y j') := hH3 j (y j') (y j) hInv_j
            have hMj' := hFeas.1 j'
            rw [← ha_eq (y j')] at hMj'
            linarith
          · have hj'lt : j'.val < i.val := by
              have : i.val ≠ j'.val := fun h => heqj' (Fin.ext h)
              omega
            rw [hswapP.2.2 hj'lt, swapSchedule_of_ne y heqj heqj']
            exact hFeas.1 i
  · rw [totalError_swap inst hH1 y hcls]
    exact hFeas.2

/-- **Tie Exchange Lemma under `(H1, H2)`**:
Swapping a same-class pair `j < j'` with equal persistent size `m(y_j) = m(y_{j'})` and
`a(y_j) ≤ a(y_{j'})` preserves feasibility. -/
theorem exchange_feasible_tie_H2 {N K : ℕ} (inst : ChainInstance N K)
    (hNonneg : NonnegMem inst) (hH1 : H1 inst) (hH2 : H2 inst)
    {y : Fin N → Choice} (hFeas : Feasible inst y)
    {j j' : Fin N} (hjj' : j < j') (hcls : inst.cls j = inst.cls j')
    (hMeq : inst.m j (y j) = inst.m j (y j'))
    (hAle : inst.a j (y j) ≤ inst.a j (y j')) :
    Feasible inst (swapSchedule y j j') := by
  have ha_eq := (hH1 j j' hcls).2.1
  refine ⟨?_, ?_⟩
  · intro i
    have hswapP := prefixMemAt_swap inst hH1 y hjj' hcls i.val
    by_cases hlt : i.val < j.val
    · have hij : i ≠ j := fun h => by rw [h] at hlt; omega
      have hij' : i ≠ j' := fun h => by rw [h] at hlt; exact absurd hlt (not_lt_of_gt hjj')
      rw [hswapP.1 (Nat.le_of_lt hlt), swapSchedule_of_ne y hij hij']
      exact hFeas.1 i
    · by_cases heqj : i = j
      · rw [heqj] at hswapP ⊢
        rw [hswapP.1 (le_refl _), swapSchedule_left, ha_eq (y j')]
        have hPmono : prefixMemAt inst.m y j.val ≤ prefixMemAt inst.m y j'.val :=
          prefixMemAt_mono inst.m y (fun r => hNonneg r (y r)) (Nat.le_of_lt hjj')
        have hMj' := hFeas.1 j'
        have hMmono := hH2 j j' hjj' hcls
        linarith
      · by_cases hlt' : i.val < j'.val
        · have hjlt : j.val < i.val := by
            have : i.val ≠ j.val := fun h => heqj (Fin.ext h)
            omega
          have hij' : i ≠ j' := fun h => by rw [h] at hlt'; omega
          rw [hswapP.2.1 hjlt (Nat.le_of_lt hlt'), hMeq, sub_self, sub_zero,
              swapSchedule_of_ne y heqj hij']
          exact hFeas.1 i
        · by_cases heqj' : i = j'
          · rw [heqj'] at hswapP ⊢
            rw [hswapP.2.1 hjj' (le_refl _), hMeq, sub_self, sub_zero,
                swapSchedule_right, ← ha_eq (y j)]
            have hMj' := hFeas.1 j'
            rw [← ha_eq (y j')] at hMj'
            linarith
          · have hj'lt : j'.val < i.val := by
              have : i.val ≠ j'.val := fun h => heqj' (Fin.ext h)
              omega
            rw [hswapP.2.2 hj'lt, swapSchedule_of_ne y heqj heqj']
            exact hFeas.1 i
  · rw [totalError_swap inst hH1 y hcls]
    exact hFeas.2

/-! ### Involution Proof of Strict Inversion-Count Descent -/

/-- Number of same-class inversions `(a, b)` with `a < b`, `cls a = cls b`, and `v b < v a`. -/
noncomputable def classInvCount {N K : ℕ} {α : Type*} [LinearOrder α]
    (cls : Fin N → Fin K) (v : Fin N → α) : ℕ :=
  (Finset.univ.filter (fun p : Fin N × Fin N =>
    p.1 < p.2 ∧ cls p.1 = cls p.2 ∧ v p.2 < v p.1)).card

/-- **Strict Inversion-Count Descent**:
Exchanging ANY same-class inversion `j < j'` (`cls j = cls j'`, `v j' < v j`) strictly decreases
`classInvCount`. Proved via the explicit involution
`f(a, b) = if a < j ∨ j' < b then (swap j j' a, swap j j' b) else (a, b)`,
which injects post-swap inversions into pre-swap inversions minus `(j, j')`. -/
theorem classInvCount_swap_lt {N K : ℕ} {α : Type*} [LinearOrder α]
    (cls : Fin N → Fin K) (v : Fin N → α) {j j' : Fin N}
    (hjj' : j < j') (hcls : cls j = cls j') (hInv : v j' < v j) :
    classInvCount cls (v ∘ Equiv.swap j j') < classInvCount cls v := by
  classical
  unfold classInvCount
  set Before := Finset.univ.filter (fun p : Fin N × Fin N =>
    p.1 < p.2 ∧ cls p.1 = cls p.2 ∧ v p.2 < v p.1)
  set After := Finset.univ.filter (fun p : Fin N × Fin N =>
    p.1 < p.2 ∧ cls p.1 = cls p.2 ∧ v (Equiv.swap j j' p.2) < v (Equiv.swap j j' p.1))
  have hmem_jj' : (j, j') ∈ Before :=
    Finset.mem_filter.mpr ⟨Finset.mem_univ _, hjj', hcls, hInv⟩
  let f : Fin N × Fin N → Fin N × Fin N := fun p =>
    if p.1 < j ∨ j' < p.2 then (Equiv.swap j j' p.1, Equiv.swap j j' p.2) else p
  have hf_invol : Function.Involutive f := by
    intro ⟨a, b⟩
    dsimp only [f]
    by_cases hcond : a < j ∨ j' < b
    · rw [if_pos hcond]
      have hcond' : Equiv.swap j j' a < j ∨ j' < Equiv.swap j j' b := by
        rcases hcond with ha | hb
        · left
          have h1 : a ≠ j := ne_of_lt ha
          have h2 : a ≠ j' := ne_of_lt (lt_trans ha hjj')
          rwa [Equiv.swap_apply_of_ne_of_ne h1 h2]
        · right
          have h1 : b ≠ j := ne_of_gt (lt_trans hjj' hb)
          have h2 : b ≠ j' := ne_of_gt hb
          rwa [Equiv.swap_apply_of_ne_of_ne h1 h2]
      rw [if_pos hcond']
      simp
    · rw [if_neg hcond, if_neg hcond]
  have hf_fix_jj' : f (j, j') = (j, j') := by
    have hnot : ¬ (j < j ∨ j' < j') := by simp
    simp [f, hnot]
  have hcls_swap : ∀ x : Fin N, cls (Equiv.swap j j' x) = cls x := by
    intro x
    by_cases h1 : x = j
    · rw [h1, Equiv.swap_apply_left, hcls]
    · by_cases h2 : x = j'
      · rw [h2, Equiv.swap_apply_right, hcls]
      · rw [Equiv.swap_apply_of_ne_of_ne h1 h2]
  have hcard_le : After.card ≤ (Before.erase (j, j')).card := by
    refine Finset.card_le_card_of_injOn f ?_ ?_
    · intro ⟨a, b⟩ hab
      have hmem := (Finset.mem_filter.mp hab).2
      rcases hmem with ⟨hab_lt, hcls_ab, hv_ab⟩
      have hne_jj' : (a, b) ≠ (j, j') := by
        intro hEq
        have ha : a = j := congrArg Prod.fst hEq
        have hb : b = j' := congrArg Prod.snd hEq
        rw [ha, hb, Equiv.swap_apply_left, Equiv.swap_apply_right] at hv_ab
        exact lt_asymm hInv hv_ab
      have hf_ne : f (a, b) ≠ (j, j') := by
        intro hEq
        have := congrArg f hEq
        rw [hf_invol (a, b), hf_fix_jj'] at this
        exact hne_jj' this
      refine Finset.mem_erase.mpr ⟨hf_ne, ?_⟩
      refine Finset.mem_filter.mpr ⟨Finset.mem_univ _, ?_⟩
      dsimp only [f]
      by_cases hcond : a < j ∨ j' < b
      · rw [if_pos hcond]
        refine ⟨?_, ?_, hv_ab⟩
        · rcases hcond with ha | hb
          · have h1 : a ≠ j := ne_of_lt ha
            have h2 : a ≠ j' := ne_of_lt (lt_trans ha hjj')
            rw [Equiv.swap_apply_of_ne_of_ne h1 h2]
            by_cases hb1 : b = j
            · rw [hb1, Equiv.swap_apply_left]; exact lt_trans ha hjj'
            · by_cases hb2 : b = j'
              · rw [hb2, Equiv.swap_apply_right]; exact ha
              · rw [Equiv.swap_apply_of_ne_of_ne hb1 hb2]; exact hab_lt
          · have h1 : b ≠ j := ne_of_gt (lt_trans hjj' hb)
            have h2 : b ≠ j' := ne_of_gt hb
            rw [Equiv.swap_apply_of_ne_of_ne h1 h2]
            by_cases ha1 : a = j
            · rw [ha1, Equiv.swap_apply_left]; exact hb
            · by_cases ha2 : a = j'
              · rw [ha2, Equiv.swap_apply_right]; exact lt_trans hjj' hb
              · rw [Equiv.swap_apply_of_ne_of_ne ha1 ha2]; exact hab_lt
        · rw [hcls_swap, hcls_swap, hcls_ab]
      · rw [if_neg hcond]
        push Not at hcond
        rcases hcond with ⟨hja, hbj'⟩
        refine ⟨hab_lt, hcls_ab, ?_⟩
        by_cases ha_j : a = j
        · have hb_ne_j : b ≠ j := by rw [ha_j] at hab_lt; exact ne_of_gt hab_lt
          have hb_ne_j' : b ≠ j' := fun h => hne_jj' (Prod.ext ha_j h)
          rw [ha_j, Equiv.swap_apply_left, Equiv.swap_apply_of_ne_of_ne hb_ne_j hb_ne_j'] at hv_ab
          rw [ha_j]
          exact lt_trans hv_ab hInv
        · by_cases hb_j' : b = j'
          · have ha_ne_j' : a ≠ j' := by rw [hb_j'] at hab_lt; exact ne_of_lt hab_lt
            rw [hb_j', Equiv.swap_apply_right, Equiv.swap_apply_of_ne_of_ne ha_j ha_ne_j'] at hv_ab
            rw [hb_j']
            exact lt_trans hInv hv_ab
          · have ha_ne_j' : a ≠ j' := ne_of_lt (lt_of_lt_of_le hab_lt hbj')
            have hb_ne_j : b ≠ j := ne_of_gt (lt_of_le_of_lt hja hab_lt)
            rw [Equiv.swap_apply_of_ne_of_ne ha_j ha_ne_j',
                Equiv.swap_apply_of_ne_of_ne hb_ne_j hb_j'] at hv_ab
            exact hv_ab
    · intro p _ q _ hpq
      exact hf_invol.injective hpq
  have hlt : (Before.erase (j, j')).card < Before.card := Finset.card_erase_lt_of_mem hmem_jj'
  exact lt_of_le_of_lt hcard_le hlt

/-! ### Main Monotone Threshold Theorems (`Theorem-Ref` Claim 4 / T3) -/

/-- **Monotone Storage Dominance under `(H1, H2, H3)` (`Theorem-Ref` Claim 4)**:
For every feasible schedule `y`, there exists a feasible schedule `y'` whose persistent footprint
`m_i(y'_i)` is non-decreasing along each operator class, with identical total cost, identical
approximation error, and identical per-class choice counts. -/
theorem monotone_mem_dominance_H2 {N K : ℕ} (inst : ChainInstance N K)
    (hNonneg : NonnegMem inst) (hH1 : H1 inst) (hH2 : H2 inst) (hH3 : H3 inst)
    (y : Fin N → Choice) (hFeas : Feasible inst y) :
    ∃ y' : Fin N → Choice,
      Feasible inst y' ∧ MonotoneMem inst y' ∧
      totalCost inst y' = totalCost inst y ∧
      totalError inst y' = totalError inst y ∧
      SameClassCounts inst.cls y y' := by
  classical
  suffices ∀ n : ℕ, ∀ y : Fin N → Choice,
      classInvCount inst.cls (fun i => inst.m i (y i)) = n →
      Feasible inst y →
      ∃ y' : Fin N → Choice,
        Feasible inst y' ∧ MonotoneMem inst y' ∧
        totalCost inst y' = totalCost inst y ∧
        totalError inst y' = totalError inst y ∧
        SameClassCounts inst.cls y y' by
    exact this _ y rfl hFeas
  intro n
  induction n using Nat.strong_induction_on with
  | ind n ih =>
    intro y hn hFeas
    by_cases hMono : MonotoneMem inst y
    · exact ⟨y, hFeas, hMono, rfl, rfl, fun _ _ => rfl⟩
    · unfold MonotoneMem at hMono
      push Not at hMono
      rcases hMono with ⟨j, j', hjj', hcls, hInv⟩
      let y₁ := swapSchedule y j j'
      have hFeas₁ : Feasible inst y₁ :=
        exchange_feasible_H2 inst hNonneg hH1 hH2 hH3 hFeas hjj' hcls hInv
      have hCost₁ : totalCost inst y₁ = totalCost inst y :=
        totalCost_swap inst hH1 y hcls
      have hErr₁ : totalError inst y₁ = totalError inst y :=
        totalError_swap inst hH1 y hcls
      have hCnt₁ : SameClassCounts inst.cls y y₁ :=
        sameClassCounts_swap inst.cls y hcls
      have hm_eq := (hH1 j j' hcls).1
      have hfun : (fun i => inst.m i (y₁ i)) =
          (fun i => inst.m i (y i)) ∘ Equiv.swap j j' := by
        funext i
        dsimp only [y₁, swapSchedule, Function.comp_apply]
        by_cases h1 : i = j
        · rw [h1, Equiv.swap_apply_left, hm_eq]
        · by_cases h2 : i = j'
          · rw [h2, Equiv.swap_apply_right, hm_eq]
          · rw [Equiv.swap_apply_of_ne_of_ne h1 h2]
      have hDec : classInvCount inst.cls (fun i => inst.m i (y₁ i)) < n := by
        rw [← hn, hfun]
        exact classInvCount_swap_lt inst.cls (fun i => inst.m i (y i)) hjj' hcls hInv
      rcases ih _ hDec y₁ rfl hFeas₁ with ⟨y', hF', hM', hC', hE', hS'⟩
      exact ⟨y', hF', hM', hC'.trans hCost₁, hE'.trans hErr₁,
        fun k c => (hCnt₁ k c).trans (hS' k c)⟩

/-- **Monotone Storage Dominance under `(H1, H2', H3)` (`Theorem-Ref` Claim 4 Alternate)**:
Replaces non-increasing caps `(H2)` with `(H2')` (`a` non-decreasing in `m` within each stage) —
requiring NO monotonicity assumption on `M_i` and no non-negativity of `m`. -/
theorem monotone_mem_dominance_H2' {N K : ℕ} (inst : ChainInstance N K)
    (hH1 : H1 inst) (hH2' : H2' inst) (hH3 : H3 inst)
    (y : Fin N → Choice) (hFeas : Feasible inst y) :
    ∃ y' : Fin N → Choice,
      Feasible inst y' ∧ MonotoneMem inst y' ∧
      totalCost inst y' = totalCost inst y ∧
      totalError inst y' = totalError inst y ∧
      SameClassCounts inst.cls y y' := by
  classical
  suffices ∀ n : ℕ, ∀ y : Fin N → Choice,
      classInvCount inst.cls (fun i => inst.m i (y i)) = n →
      Feasible inst y →
      ∃ y' : Fin N → Choice,
        Feasible inst y' ∧ MonotoneMem inst y' ∧
        totalCost inst y' = totalCost inst y ∧
        totalError inst y' = totalError inst y ∧
        SameClassCounts inst.cls y y' by
    exact this _ y rfl hFeas
  intro n
  induction n using Nat.strong_induction_on with
  | ind n ih =>
    intro y hn hFeas
    by_cases hMono : MonotoneMem inst y
    · exact ⟨y, hFeas, hMono, rfl, rfl, fun _ _ => rfl⟩
    · unfold MonotoneMem at hMono
      push Not at hMono
      rcases hMono with ⟨j, j', hjj', hcls, hInv⟩
      let y₁ := swapSchedule y j j'
      have hFeas₁ : Feasible inst y₁ :=
        exchange_feasible_H2' inst hH1 hH2' hH3 hFeas hjj' hcls hInv
      have hCost₁ : totalCost inst y₁ = totalCost inst y :=
        totalCost_swap inst hH1 y hcls
      have hErr₁ : totalError inst y₁ = totalError inst y :=
        totalError_swap inst hH1 y hcls
      have hCnt₁ : SameClassCounts inst.cls y y₁ :=
        sameClassCounts_swap inst.cls y hcls
      have hm_eq := (hH1 j j' hcls).1
      have hfun : (fun i => inst.m i (y₁ i)) =
          (fun i => inst.m i (y i)) ∘ Equiv.swap j j' := by
        funext i
        dsimp only [y₁, swapSchedule, Function.comp_apply]
        by_cases h1 : i = j
        · rw [h1, Equiv.swap_apply_left, hm_eq]
        · by_cases h2 : i = j'
          · rw [h2, Equiv.swap_apply_right, hm_eq]
          · rw [Equiv.swap_apply_of_ne_of_ne h1 h2]
      have hDec : classInvCount inst.cls (fun i => inst.m i (y₁ i)) < n := by
        rw [← hn, hfun]
        exact classInvCount_swap_lt inst.cls (fun i => inst.m i (y i)) hjj' hcls hInv
      rcases ih _ hDec y₁ rfl hFeas₁ with ⟨y', hF', hM', hC', hE', hS'⟩
      exact ⟨y', hF', hM', hC'.trans hCost₁, hE'.trans hErr₁,
        fun k c => (hCnt₁ k c).trans (hS' k c)⟩

/-- Ordered `(R, Q, X)` hypothesis combining `m(R) ≤ m(Q) ≤ m(X)` with non-increasing net
transient `a(y) - m(y)` along `R → Q → X` (automatically satisfied whenever `m(R) < m(Q) < m(X)`
and `(H3)` holds, and also handles `m`-ties via larger-`a`-first as in `Theorem-Ref` §3.4). -/
def OrderedRQX {N K : ℕ} (inst : ChainInstance N K) : Prop :=
  ∀ i : Fin N, ∀ c d : Choice, choiceRank c < choiceRank d →
    inst.m i c ≤ inst.m i d ∧ inst.a i d - inst.m i d ≤ inst.a i c - inst.m i c

/-- Strict `m(R) < m(Q) < m(X)` plus `(H3)` immediately implies `OrderedRQX`. -/
theorem orderedRQX_of_strict_m_H3 {N K : ℕ} (inst : ChainInstance N K) (hH3 : H3 inst)
    (hm_strict : ∀ i : Fin N, inst.m i .R < inst.m i .Q ∧ inst.m i .Q < inst.m i .X) :
    OrderedRQX inst := by
  intro i c d hcd
  have hlt : inst.m i c < inst.m i d := by
    have ⟨h1, h2⟩ := hm_strict i
    cases c <;> cases d <;> simp [choiceRank] at hcd <;> linarith
  exact ⟨le_of_lt hlt, hH3 i c d hlt⟩

/-- **Monotone `R ... R Q ... Q X ... X` Threshold Dominance (`Theorem-Ref` Claim 4 / T3)**:
Under `NonnegMem`, `(H1)`, `(H2)`, and `OrderedRQX` (in particular whenever `m(R) < m(Q) < m(X)`
and `(H3)` holds), every feasible schedule `y` is matched in cost, error, and per-class counts by
a feasible schedule `y'` in the `R ... R Q ... Q X ... X` monotone threshold family. -/
theorem monotone_threshold_RQX_dominance {N K : ℕ} (inst : ChainInstance N K)
    (hNonneg : NonnegMem inst) (hH1 : H1 inst) (hH2 : H2 inst) (hOrd : OrderedRQX inst)
    (y : Fin N → Choice) (hFeas : Feasible inst y) :
    ∃ y' : Fin N → Choice,
      Feasible inst y' ∧ IsThresholdSchedule inst.cls y' ∧
      totalCost inst y' = totalCost inst y ∧
      totalError inst y' = totalError inst y ∧
      SameClassCounts inst.cls y y' := by
  classical
  have hH3_ord : H3 inst := by
    intro i c d hcd
    by_cases hr : choiceRank c < choiceRank d
    · exact (hOrd i c d hr).2
    · by_cases heq : c = d
      · rw [heq] at hcd; linarith
      · have hgt : choiceRank d < choiceRank c := by
          have hne : choiceRank c ≠ choiceRank d := fun h => heq (choiceRank_injective h)
          omega
        have hle := (hOrd i d c hgt).1
        linarith
  suffices ∀ n : ℕ, ∀ y : Fin N → Choice,
      classInvCount inst.cls (fun i => choiceRank (y i)) = n →
      Feasible inst y →
      ∃ y' : Fin N → Choice,
        Feasible inst y' ∧ IsThresholdSchedule inst.cls y' ∧
        totalCost inst y' = totalCost inst y ∧
        totalError inst y' = totalError inst y ∧
        SameClassCounts inst.cls y y' by
    exact this _ y rfl hFeas
  intro n
  induction n using Nat.strong_induction_on with
  | ind n ih =>
    intro y hn hFeas
    by_cases hThresh : IsThresholdSchedule inst.cls y
    · exact ⟨y, hFeas, hThresh, rfl, rfl, fun _ _ => rfl⟩
    · unfold IsThresholdSchedule at hThresh
      push Not at hThresh
      rcases hThresh with ⟨j, j', hjj', hcls, hRankInv⟩
      let y₁ := swapSchedule y j j'
      have ⟨hm_le, hnet_le⟩ := hOrd j (y j') (y j) hRankInv
      have hFeas₁ : Feasible inst y₁ := by
        rcases lt_or_eq_of_le hm_le with hlt | heq
        · have hInv : inst.m j' (y j') < inst.m j (y j) := by
            rwa [← (hH1 j j' hcls).1 (y j')]
          exact exchange_feasible_H2 inst hNonneg hH1 hH2 hH3_ord hFeas hjj' hcls hInv
        · have hAle : inst.a j (y j) ≤ inst.a j (y j') := by linarith
          exact exchange_feasible_tie_H2 inst hNonneg hH1 hH2 hFeas hjj' hcls heq.symm hAle
      have hCost₁ : totalCost inst y₁ = totalCost inst y := totalCost_swap inst hH1 y hcls
      have hErr₁ : totalError inst y₁ = totalError inst y := totalError_swap inst hH1 y hcls
      have hCnt₁ : SameClassCounts inst.cls y y₁ := sameClassCounts_swap inst.cls y hcls
      have hDec : classInvCount inst.cls (fun i => choiceRank (y₁ i)) < n := by
        rw [← hn]
        exact classInvCount_swap_lt inst.cls (fun i => choiceRank (y i)) hjj' hcls hRankInv
      rcases ih _ hDec y₁ rfl hFeas₁ with ⟨y', hF', hT', hC', hE', hS'⟩
      exact ⟨y', hF', hT', hC'.trans hCost₁, hE'.trans hErr₁,
        fun k c => (hCnt₁ k c).trans (hS' k c)⟩

/-- **Existence of an Optimal Monotone `R ... R Q ... Q X ... X` Threshold Schedule (`Theorem-Ref` T3)**:
Whenever the problem is feasible under `NonnegMem`, `(H1)`, `(H2)`, and `OrderedRQX`, there exists
a globally cost-optimal feasible schedule belonging to the monotone threshold family. -/
theorem exists_optimal_monotone_threshold {N K : ℕ} (inst : ChainInstance N K)
    (hNonneg : NonnegMem inst) (hH1 : H1 inst) (hH2 : H2 inst) (hOrd : OrderedRQX inst)
    (hExist : ∃ y : Fin N → Choice, Feasible inst y) :
    ∃ yOpt : Fin N → Choice, IsOptimal inst yOpt ∧ IsThresholdSchedule inst.cls yOpt := by
  classical
  let feasSet : Finset (Fin N → Choice) := Finset.univ.filter (Feasible inst)
  have hne : feasSet.Nonempty := by
    rcases hExist with ⟨y, hy⟩
    exact ⟨y, Finset.mem_filter.mpr ⟨Finset.mem_univ y, hy⟩⟩
  rcases Finset.exists_min_image feasSet (totalCost inst) hne with ⟨y₀, hy₀_mem, hy₀_min⟩
  have hy₀_feas : Feasible inst y₀ := (Finset.mem_filter.mp hy₀_mem).2
  rcases monotone_threshold_RQX_dominance inst hNonneg hH1 hH2 hOrd y₀ hy₀_feas with
    ⟨yOpt, hF', hT', hC', _, _⟩
  refine ⟨yOpt, ⟨hF', ?_⟩, hT'⟩
  intro z hz
  rw [hC']
  exact hy₀_min z (Finset.mem_filter.mpr ⟨Finset.mem_univ z, hz⟩)

/-! ### Constructive Hypothesis Necessity Counterexamples (`Refutation-Case`, `K1`, `K3`) -/

/-- Exact reference counterexample `Refutation-Case(a)`: single class, `N = 3`,
`R = (m=0, a=3, t=2)`, `Q = (m=1, a=1, t=1)`, `X = (m=2, a=2, t=0)`, caps `M = (1, 7, 2)`.
Satisfies `NonnegMem`, `(H1)`, `(H3)` (net transients `3, 0, 0`), `OrderedRQX`, but violates `(H2)`
since `M 0 = 1 < 7 = M 1`. -/
def cexK2_reference_inst : ChainInstance 3 1 where
  cls := fun _ => ⟨0, by decide⟩
  m := fun _ c => match c with | .R => 0 | .Q => 1 | .X => 2
  fwd := fun _ c => match c with | .R => 3 | .Q => 1 | .X => 2
  bwd := fun _ c => match c with | .R => 3 | .Q => 1 | .X => 2
  t := fun _ c => match c with | .R => 2 | .Q => 1 | .X => 0
  e := fun _ _ => 0
  M := fun i => match i.val with | 0 => 1 | 1 => 7 | _ => 2
  E_max := 0

/-- Helper: exact `prefixMemAt` for a 3-stage instance at positions `0, 1, 2`. -/
private theorem prefixMemAt_fin3 {m : Fin 3 → Choice → ℝ} (y : Fin 3 → Choice) :
    prefixMemAt m y 0 = 0 ∧
    prefixMemAt m y 1 = m ⟨0, by decide⟩ (y ⟨0, by decide⟩) ∧
    prefixMemAt m y 2 =
      m ⟨0, by decide⟩ (y ⟨0, by decide⟩) + m ⟨1, by decide⟩ (y ⟨1, by decide⟩) := by
  have h0 : prefixMemAt m y 0 = 0 := prefixMemAt_zero m y
  have h1 : prefixMemAt m y 1 = m ⟨0, by decide⟩ (y ⟨0, by decide⟩) := by
    simpa [h0] using prefixMemAt_succ_fin m y ⟨0, by decide⟩
  have h2 : prefixMemAt m y 2 =
      m ⟨0, by decide⟩ (y ⟨0, by decide⟩) + m ⟨1, by decide⟩ (y ⟨1, by decide⟩) := by
    simpa [h1] using prefixMemAt_succ_fin m y ⟨1, by decide⟩
  exact ⟨h0, h1, h2⟩

/-- Helper: exact `prefixMemAt` for a 2-stage instance at positions `0, 1`. -/
private theorem prefixMemAt_fin2 {m : Fin 2 → Choice → ℝ} (y : Fin 2 → Choice) :
    prefixMemAt m y 0 = 0 ∧
    prefixMemAt m y 1 = m ⟨0, by decide⟩ (y ⟨0, by decide⟩) := by
  have h0 : prefixMemAt m y 0 = 0 := prefixMemAt_zero m y
  have h1 : prefixMemAt m y 1 = m ⟨0, by decide⟩ (y ⟨0, by decide⟩) := by
    simpa [h0] using prefixMemAt_succ_fin m y ⟨0, by decide⟩
  exact ⟨h0, h1⟩

/-- **`Refutation-Case` (Exact Reference Counterexample — Necessity of `(H2)`)**:
With `N = 3`, `m = (0, 1, 2)`, `a = (3, 1, 2)`, `t = (2, 1, 0)`, `M = (1, 7, 2)`:
- `NonnegMem`, `(H1)`, `(H3)`, and `OrderedRQX` all hold; ONLY `(H2)` fails;
- the non-monotone schedule `y = (Q, R, Q)` is feasible (and uniquely feasible) with cost `4`;
- NO monotone `R..Q..X` threshold schedule (and no `MonotoneMem` schedule) is feasible at all! -/
theorem counterexample_R1_K2_reference :
    let y_opt : Fin 3 → Choice := fun i => match i.val with | 0 => .Q | 1 => .R | _ => .Q
    NonnegMem cexK2_reference_inst ∧
    H1 cexK2_reference_inst ∧
    H3 cexK2_reference_inst ∧
    OrderedRQX cexK2_reference_inst ∧
    ¬ H2 cexK2_reference_inst ∧
    Feasible cexK2_reference_inst y_opt ∧
    totalCost cexK2_reference_inst y_opt = 4 ∧
    ¬ IsThresholdSchedule cexK2_reference_inst.cls y_opt ∧
    (∀ y : Fin 3 → Choice, Feasible cexK2_reference_inst y → y = y_opt) ∧
    (∀ y : Fin 3 → Choice, IsThresholdSchedule cexK2_reference_inst.cls y →
      ¬ Feasible cexK2_reference_inst y) := by
  intro y_opt
  have hUniq : ∀ y : Fin 3 → Choice, Feasible cexK2_reference_inst y → y = y_opt := by
    intro y hF
    have ⟨hP0, _, hP2⟩ := prefixMemAt_fin3 (m := cexK2_reference_inst.m) y
    have h0 := hF.1 ⟨0, by decide⟩
    have h2 := hF.1 ⟨2, by decide⟩
    change prefixMemAt cexK2_reference_inst.m y 0 +
      cexK2_reference_inst.a ⟨0, by decide⟩ (y ⟨0, by decide⟩) ≤ 1 at h0
    change prefixMemAt cexK2_reference_inst.m y 2 +
      cexK2_reference_inst.a ⟨2, by decide⟩ (y ⟨2, by decide⟩) ≤ 2 at h2
    rw [hP0] at h0
    rw [hP2] at h2
    have hy0 : y ⟨0, by decide⟩ = .Q := by
      cases hc : y 0
      · simp [hc, ChainInstance.a, cexK2_reference_inst] at h0
      · exact hc
      · simp [hc, ChainInstance.a, cexK2_reference_inst] at h0
    rw [hy0] at h2
    have hy1 : y ⟨1, by decide⟩ = .R := by
      cases hc1 : y 1
      · exact hc1
      · cases hc2 : y 2 <;>
          simp [hc1, hc2, ChainInstance.a, cexK2_reference_inst] at h2 <;> norm_num at h2
      · cases hc2 : y 2 <;>
          simp [hc1, hc2, ChainInstance.a, cexK2_reference_inst] at h2 <;> norm_num at h2
    rw [hy1] at h2
    have hy2 : y ⟨2, by decide⟩ = .Q := by
      cases hc2 : y 2
      · simp [hc2, ChainInstance.a, cexK2_reference_inst] at h2; norm_num at h2
      · exact hc2
      · simp [hc2, ChainInstance.a, cexK2_reference_inst] at h2; norm_num at h2
    funext i
    fin_cases i
    · exact hy0
    · exact hy1
    · exact hy2
  have hNotThresh : ¬ IsThresholdSchedule cexK2_reference_inst.cls y_opt := by
    intro hT
    have h := hT ⟨0, by decide⟩ ⟨1, by decide⟩ (by decide) rfl
    simp [y_opt, choiceRank] at h
  refine ⟨?_, ?_, ?_, ?_, ?_, ?_, ?_, hNotThresh, hUniq, ?_⟩
  · intro i c; cases c <;> simp [cexK2_reference_inst]
  · intro i j _; refine ⟨fun _ => rfl, fun _ => rfl, fun _ => rfl, fun _ => rfl⟩
  · intro i c d hcd
    cases c <;> cases d <;> simp [ChainInstance.a, cexK2_reference_inst] at hcd ⊢ <;>
      first | linarith | norm_num
  · intro i c d hcd
    cases c <;> cases d <;> simp [choiceRank, ChainInstance.a, cexK2_reference_inst] at hcd ⊢ <;>
      norm_num
  · intro h2
    have h := h2 ⟨0, by decide⟩ ⟨1, by decide⟩ (by decide) rfl
    simp [cexK2_reference_inst] at h
  · constructor
    · intro i
      have ⟨hP0, hP1, hP2⟩ := prefixMemAt_fin3 (m := cexK2_reference_inst.m) y_opt
      fin_cases i
      · change prefixMemAt cexK2_reference_inst.m y_opt 0 +
          cexK2_reference_inst.a ⟨0, by decide⟩ (y_opt ⟨0, by decide⟩) ≤ 1
        rw [hP0]; simp [ChainInstance.a, cexK2_reference_inst, y_opt]
      · change prefixMemAt cexK2_reference_inst.m y_opt 1 +
          cexK2_reference_inst.a ⟨1, by decide⟩ (y_opt ⟨1, by decide⟩) ≤ 7
        rw [hP1]; simp [ChainInstance.a, cexK2_reference_inst, y_opt]; norm_num
      · change prefixMemAt cexK2_reference_inst.m y_opt 2 +
          cexK2_reference_inst.a ⟨2, by decide⟩ (y_opt ⟨2, by decide⟩) ≤ 2
        rw [hP2]; simp [ChainInstance.a, cexK2_reference_inst, y_opt]; norm_num
    · simp [totalError, cexK2_reference_inst]
  · simp [totalCost, cexK2_reference_inst, y_opt, Fin.sum_univ_three]
    norm_num
  · intro y hT hF
    rw [hUniq y hF] at hT
    exact hNotThresh hT

/-- Strict-cost separation counterexample for `Refutation-Case`: `N = 3`, `m = (0, 1, 2)`, `a = (3, 1, 2)`,
`t = (4, 3, 0)`, `M = (1, 7, 3)`. Monotone `(Q, Q, Q)` IS feasible (cost `9`), while non-monotone
`(Q, R, X)` is feasible with strictly lower cost `7 < 9`. -/
def cexK2_strict_inst : ChainInstance 3 1 where
  cls := fun _ => ⟨0, by decide⟩
  m := fun _ c => match c with | .R => 0 | .Q => 1 | .X => 2
  fwd := fun _ c => match c with | .R => 3 | .Q => 1 | .X => 2
  bwd := fun _ c => match c with | .R => 3 | .Q => 1 | .X => 2
  t := fun _ c => match c with | .R => 4 | .Q => 3 | .X => 0
  e := fun _ _ => 0
  M := fun i => match i.val with | 0 => 1 | 1 => 7 | _ => 3
  E_max := 0

/-- **`Refutation-Case` Strict Cost Separation (Dropping `(H2)` Strictly Breaks T3)**:
Even when feasible monotone `R..Q..X` schedules exist (`(Q, Q, Q)` is feasible with cost `9`),
dropping `(H2)` lets the non-monotone schedule `(Q, R, X)` (cost `7`) STRICTLY beat EVERY
feasible monotone `R..Q..X` schedule (`7 < 9 ≤ totalCost y`). -/
theorem counterexample_R1_K2_strict_cost :
    let y_nonmono : Fin 3 → Choice := fun i => match i.val with | 0 => .Q | 1 => .R | _ => .X
    let y_mono : Fin 3 → Choice := fun _ => .Q
    NonnegMem cexK2_strict_inst ∧
    H1 cexK2_strict_inst ∧
    H3 cexK2_strict_inst ∧
    OrderedRQX cexK2_strict_inst ∧
    ¬ H2 cexK2_strict_inst ∧
    Feasible cexK2_strict_inst y_mono ∧
    Feasible cexK2_strict_inst y_nonmono ∧
    totalCost cexK2_strict_inst y_nonmono = 7 ∧
    totalCost cexK2_strict_inst y_mono = 9 ∧
    ¬ IsThresholdSchedule cexK2_strict_inst.cls y_nonmono ∧
    (∀ y : Fin 3 → Choice,
      Feasible cexK2_strict_inst y → IsThresholdSchedule cexK2_strict_inst.cls y →
      totalCost cexK2_strict_inst y_nonmono < totalCost cexK2_strict_inst y) := by
  intro y_nonmono y_mono
  have hCostNon : totalCost cexK2_strict_inst y_nonmono = 7 := by
    simp [totalCost, cexK2_strict_inst, y_nonmono, Fin.sum_univ_three]; norm_num
  have hCostMono : totalCost cexK2_strict_inst y_mono = 9 := by
    simp [totalCost, cexK2_strict_inst, y_mono, Fin.sum_univ_three]; norm_num
  refine ⟨?_, ?_, ?_, ?_, ?_, ?_, ?_, hCostNon, hCostMono, ?_, ?_⟩
  · intro i c; cases c <;> simp [cexK2_strict_inst]
  · intro i j _; refine ⟨fun _ => rfl, fun _ => rfl, fun _ => rfl, fun _ => rfl⟩
  · intro i c d hcd
    cases c <;> cases d <;> simp [ChainInstance.a, cexK2_strict_inst] at hcd ⊢ <;>
      first | linarith | norm_num
  · intro i c d hcd
    cases c <;> cases d <;> simp [choiceRank, ChainInstance.a, cexK2_strict_inst] at hcd ⊢ <;>
      norm_num
  · intro h2
    have h := h2 ⟨0, by decide⟩ ⟨1, by decide⟩ (by decide) rfl
    simp [cexK2_strict_inst] at h
  · constructor
    · intro i
      have ⟨hP0, hP1, hP2⟩ := prefixMemAt_fin3 (m := cexK2_strict_inst.m) y_mono
      fin_cases i
      · change prefixMemAt cexK2_strict_inst.m y_mono 0 +
          cexK2_strict_inst.a ⟨0, by decide⟩ (y_mono ⟨0, by decide⟩) ≤ 1
        rw [hP0]; simp [ChainInstance.a, cexK2_strict_inst, y_mono]
      · change prefixMemAt cexK2_strict_inst.m y_mono 1 +
          cexK2_strict_inst.a ⟨1, by decide⟩ (y_mono ⟨1, by decide⟩) ≤ 7
        rw [hP1]; simp [ChainInstance.a, cexK2_strict_inst, y_mono]; norm_num
      · change prefixMemAt cexK2_strict_inst.m y_mono 2 +
          cexK2_strict_inst.a ⟨2, by decide⟩ (y_mono ⟨2, by decide⟩) ≤ 3
        rw [hP2]; simp [ChainInstance.a, cexK2_strict_inst, y_mono]; norm_num
    · simp [totalError, cexK2_strict_inst]
  · constructor
    · intro i
      have ⟨hP0, hP1, hP2⟩ := prefixMemAt_fin3 (m := cexK2_strict_inst.m) y_nonmono
      fin_cases i
      · change prefixMemAt cexK2_strict_inst.m y_nonmono 0 +
          cexK2_strict_inst.a ⟨0, by decide⟩ (y_nonmono ⟨0, by decide⟩) ≤ 1
        rw [hP0]; simp [ChainInstance.a, cexK2_strict_inst, y_nonmono]
      · change prefixMemAt cexK2_strict_inst.m y_nonmono 1 +
          cexK2_strict_inst.a ⟨1, by decide⟩ (y_nonmono ⟨1, by decide⟩) ≤ 7
        rw [hP1]; simp [ChainInstance.a, cexK2_strict_inst, y_nonmono]; norm_num
      · change prefixMemAt cexK2_strict_inst.m y_nonmono 2 +
          cexK2_strict_inst.a ⟨2, by decide⟩ (y_nonmono ⟨2, by decide⟩) ≤ 3
        rw [hP2]; simp [ChainInstance.a, cexK2_strict_inst, y_nonmono]; norm_num
    · simp [totalError, cexK2_strict_inst]
  · intro hT
    have h := hT ⟨0, by decide⟩ ⟨1, by decide⟩ (by decide) rfl
    simp [y_nonmono, choiceRank] at h
  · intro y hF hT
    rw [hCostNon]
    have ⟨hP0, _, hP2⟩ := prefixMemAt_fin3 (m := cexK2_strict_inst.m) y
    have h0 := hF.1 ⟨0, by decide⟩
    have h2 := hF.1 ⟨2, by decide⟩
    change prefixMemAt cexK2_strict_inst.m y 0 +
      cexK2_strict_inst.a ⟨0, by decide⟩ (y ⟨0, by decide⟩) ≤ 1 at h0
    change prefixMemAt cexK2_strict_inst.m y 2 +
      cexK2_strict_inst.a ⟨2, by decide⟩ (y ⟨2, by decide⟩) ≤ 3 at h2
    rw [hP0] at h0; rw [hP2] at h2
    have hT01 := hT ⟨0, by decide⟩ ⟨1, by decide⟩ (by decide) rfl
    have hT12 := hT ⟨1, by decide⟩ ⟨2, by decide⟩ (by decide) rfl
    have hy0 : y ⟨0, by decide⟩ = .Q := by
      cases hc0 : y 0
      · simp [hc0, ChainInstance.a, cexK2_strict_inst] at h0
      · exact hc0
      · simp [hc0, ChainInstance.a, cexK2_strict_inst] at h0
    rw [hy0] at h2 hT01
    have hy1 : y ⟨1, by decide⟩ = .Q := by
      cases hc1 : y 1
      · simp [hc1, choiceRank] at hT01
      · exact hc1
      · cases hc2 : y 2 <;>
          simp [hc1, hc2, choiceRank, ChainInstance.a, cexK2_strict_inst] at h2 hT12 <;>
          norm_num at h2
    rw [hy1] at h2 hT12
    have hy2 : y ⟨2, by decide⟩ = .Q := by
      cases hc2 : y 2
      · simp [hc2, choiceRank] at hT12
      · exact hc2
      · simp [hc2, ChainInstance.a, cexK2_strict_inst] at h2; norm_num at h2
    have hyEq : y = y_mono := by
      funext i; fin_cases i
      · exact hy0
      · exact hy1
      · exact hy2
    rw [hyEq, hCostMono]
    norm_num

/-- Exact reference counterexample `Refutation-Case` (Necessity of `(H3)`):
`N = 2`, constant cap `M = (4, 4)`, `R = (0, 0, 2)`, `Q = (1, 1, 1)`, `X = (2, 4, 0)`.
Net transients `(0, 0, 2)` increase with `m` (`H3` fails). -/
def cexK1_inst : ChainInstance 2 1 where
  cls := fun _ => ⟨0, by decide⟩
  m := fun _ c => match c with | .R => 0 | .Q => 1 | .X => 2
  fwd := fun _ c => match c with | .R => 0 | .Q => 1 | .X => 4
  bwd := fun _ c => match c with | .R => 0 | .Q => 1 | .X => 4
  t := fun _ c => match c with | .R => 2 | .Q => 1 | .X => 0
  e := fun _ _ => 0
  M := fun _ => 4
  E_max := 0

/-- **`Refutation-Case` (Necessity of `(H3)`)**:
Dropping `(H3)` while keeping `NonnegMem`, `(H1)`, and `(H2)` lets the non-monotone schedule
`(X, Q)` (cost `1`) strictly beat every feasible monotone `R..Q..X` schedule (minimum monotone
cost `2`, attained by `(Q, Q)`). -/
theorem counterexample_R1_K1_without_H3 :
    let y_opt : Fin 2 → Choice := fun i => if i.val = 0 then .X else .Q
    NonnegMem cexK1_inst ∧
    H1 cexK1_inst ∧
    H2 cexK1_inst ∧
    ¬ H3 cexK1_inst ∧
    Feasible cexK1_inst y_opt ∧
    totalCost cexK1_inst y_opt = 1 ∧
    ¬ IsThresholdSchedule cexK1_inst.cls y_opt ∧
    (∀ y : Fin 2 → Choice,
      Feasible cexK1_inst y → IsThresholdSchedule cexK1_inst.cls y →
      totalCost cexK1_inst y_opt < totalCost cexK1_inst y) := by
  intro y_opt
  have hCostOpt : totalCost cexK1_inst y_opt = 1 := by
    simp [totalCost, cexK1_inst, y_opt, Fin.sum_univ_two]
  refine ⟨?_, ?_, ?_, ?_, ?_, hCostOpt, ?_, ?_⟩
  · intro i c; cases c <;> simp [cexK1_inst]
  · intro i j _; refine ⟨fun _ => rfl, fun _ => rfl, fun _ => rfl, fun _ => rfl⟩
  · intro i j _ _; simp [cexK1_inst]
  · intro h3
    have h := h3 ⟨0, by decide⟩ .Q .X (by simp [cexK1_inst])
    simp [ChainInstance.a, cexK1_inst] at h; norm_num at h
  · constructor
    · intro i
      have ⟨hP0, hP1⟩ := prefixMemAt_fin2 (m := cexK1_inst.m) y_opt
      fin_cases i
      · change prefixMemAt cexK1_inst.m y_opt 0 +
          cexK1_inst.a ⟨0, by decide⟩ (y_opt ⟨0, by decide⟩) ≤ 4
        rw [hP0]; simp [ChainInstance.a, cexK1_inst, y_opt]
      · change prefixMemAt cexK1_inst.m y_opt 1 +
          cexK1_inst.a ⟨1, by decide⟩ (y_opt ⟨1, by decide⟩) ≤ 4
        rw [hP1]; simp [ChainInstance.a, cexK1_inst, y_opt]; norm_num
    · simp [totalError, cexK1_inst]
  · intro hT
    have h := hT ⟨0, by decide⟩ ⟨1, by decide⟩ (by decide) rfl
    simp [y_opt, choiceRank] at h
  · intro y hF hT
    rw [hCostOpt]
    have ⟨_, hP1⟩ := prefixMemAt_fin2 (m := cexK1_inst.m) y
    have h1 := hF.1 ⟨1, by decide⟩
    change prefixMemAt cexK1_inst.m y 1 +
      cexK1_inst.a ⟨1, by decide⟩ (y ⟨1, by decide⟩) ≤ 4 at h1
    rw [hP1] at h1
    have hT01 := hT ⟨0, by decide⟩ ⟨1, by decide⟩ (by decide) rfl
    have hsum : totalCost cexK1_inst y =
        cexK1_inst.t ⟨0, by decide⟩ (y ⟨0, by decide⟩) +
        cexK1_inst.t ⟨1, by decide⟩ (y ⟨1, by decide⟩) := by
      simp [totalCost, Fin.sum_univ_two]
    rw [hsum]
    cases hc0 : y 0 <;> cases hc1 : y 1 <;>
      simp [hc0, hc1, choiceRank, ChainInstance.a, cexK1_inst] at h1 hT01 ⊢ <;>
      first | linarith | norm_num at h1 ⊢

/-- Exact reference counterexample `Refutation-Case` (Necessity of `(H1)`):
`N = 2`, `M = (1, 1)`, `m = a = (0, 1, 1)`, stage 0 reoperation cost `5`, stage 1 reoperation cost `1`. -/
def cexK3_inst : ChainInstance 2 1 where
  cls := fun _ => ⟨0, by decide⟩
  m := fun _ c => match c with | .R => 0 | .Q => 1 | .X => 1
  fwd := fun _ c => match c with | .R => 0 | .Q => 1 | .X => 1
  bwd := fun _ c => match c with | .R => 0 | .Q => 1 | .X => 1
  t := fun i c => match c with | .R => (if i.val = 0 then 5 else 1) | .Q => 0 | .X => 0
  e := fun _ _ => 0
  M := fun _ => 1
  E_max := 0

/-- **`Refutation-Case` (Necessity of `(H1)`)**:
Dropping `(H1)` while keeping `NonnegMem`, `(H2)`, `(H3)`, and `OrderedRQX` lets the non-monotone
schedule `(X, R)` (cost `1`) strictly beat every feasible monotone `R..Q..X` schedule
(minimum monotone cost `5`, attained by `(R, X)`). -/
theorem counterexample_R1_K3_without_H1 :
    let y_opt : Fin 2 → Choice := fun i => if i.val = 0 then .X else .R
    NonnegMem cexK3_inst ∧
    H2 cexK3_inst ∧
    H3 cexK3_inst ∧
    OrderedRQX cexK3_inst ∧
    ¬ H1 cexK3_inst ∧
    Feasible cexK3_inst y_opt ∧
    totalCost cexK3_inst y_opt = 1 ∧
    ¬ IsThresholdSchedule cexK3_inst.cls y_opt ∧
    (∀ y : Fin 2 → Choice,
      Feasible cexK3_inst y → IsThresholdSchedule cexK3_inst.cls y →
      totalCost cexK3_inst y_opt < totalCost cexK3_inst y) := by
  intro y_opt
  have hCostOpt : totalCost cexK3_inst y_opt = 1 := by
    simp [totalCost, cexK3_inst, y_opt, Fin.sum_univ_two]
  refine ⟨?_, ?_, ?_, ?_, ?_, ?_, hCostOpt, ?_, ?_⟩
  · intro i c; cases c <;> simp [cexK3_inst]
  · intro i j _ _; simp [cexK3_inst]
  · intro i c d hcd
    cases c <;> cases d <;> simp [ChainInstance.a, cexK3_inst] at hcd ⊢
  · intro i c d hcd
    cases c <;> cases d <;> simp [choiceRank, ChainInstance.a, cexK3_inst] at hcd ⊢
  · intro h1
    have h := (h1 ⟨0, by decide⟩ ⟨1, by decide⟩ rfl).2.2.1 .R
    simp [cexK3_inst] at h
  · constructor
    · intro i
      have ⟨hP0, hP1⟩ := prefixMemAt_fin2 (m := cexK3_inst.m) y_opt
      fin_cases i
      · change prefixMemAt cexK3_inst.m y_opt 0 +
          cexK3_inst.a ⟨0, by decide⟩ (y_opt ⟨0, by decide⟩) ≤ 1
        rw [hP0]; simp [ChainInstance.a, cexK3_inst, y_opt]
      · change prefixMemAt cexK3_inst.m y_opt 1 +
          cexK3_inst.a ⟨1, by decide⟩ (y_opt ⟨1, by decide⟩) ≤ 1
        rw [hP1]; simp [ChainInstance.a, cexK3_inst, y_opt]
    · simp [totalError, cexK3_inst]
  · intro hT
    have h := hT ⟨0, by decide⟩ ⟨1, by decide⟩ (by decide) rfl
    simp [y_opt, choiceRank] at h
  · intro y hF hT
    rw [hCostOpt]
    have ⟨_, hP1⟩ := prefixMemAt_fin2 (m := cexK3_inst.m) y
    have h1 := hF.1 ⟨1, by decide⟩
    change prefixMemAt cexK3_inst.m y 1 +
      cexK3_inst.a ⟨1, by decide⟩ (y ⟨1, by decide⟩) ≤ 1 at h1
    rw [hP1] at h1
    have hT01 := hT ⟨0, by decide⟩ ⟨1, by decide⟩ (by decide) rfl
    have hsum : totalCost cexK3_inst y =
        cexK3_inst.t 0 (y 0) + cexK3_inst.t 1 (y 1) := by
      simp [totalCost, Fin.sum_univ_two]
    rw [hsum]
    change choiceRank (y 0) ≤ choiceRank (y 1) at hT01
    cases hc0 : y 0 <;> cases hc1 : y 1 <;>
      simp [hc0, hc1, choiceRank, ChainInstance.a, cexK3_inst] at h1 hT01 ⊢ <;>
      first | linarith | norm_num at h1 ⊢

end PureMathWave5.R1
