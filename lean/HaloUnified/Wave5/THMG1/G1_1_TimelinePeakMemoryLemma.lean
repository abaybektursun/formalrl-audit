import HaloUnified.Wave5.THMG1.Core
import Mathlib.Data.Finset.Lattice.Fold
import Mathlib.Data.Fintype.Sum
import Mathlib.Tactic.NormNum
import Mathlib.Tactic.Ring

/-!
# G1.1 — Timeline Peak-Memory Lemma (`THM-G1` Claim 1 / T1) & `KILL-G1-K8` Hypothesis Necessity

Formalizes the complete forward+backward event-level execution timeline for a 3-choice (`R, Q, X`)
rematerialization schedule:
1. `TimelineEvent N`: `fwdStage i`, `fwdGap i` (including turnaround after `N - 1`), `bwdStage i`,
   `bwdGap i` (including post-backward idle after stage `0`).
2. **Timeline Lemma (`timeline_peak_lemma`)**: under standing assumption `(A0)` (`a ≥ m`, `a ≥ 0`,
   phase-free `U`, and adjacent gap bounds), the true global peak memory over all `4 * N`
   forward+backward+inter-stage events equals BOTH the prefix-constraint closed form
   `max_i (U_i + P_{i-1}(y) + a_i(y_i))` AND `max (M_fwd(y), M_bwd(y))`.
3. **Prefix-Constraint Equivalence (`timeline_feasible_iff_prefix_constraints`)**:
   `truePeak ≤ M_max ↔ ∀ i, P_{i-1}(y) + a_i(y_i) ≤ M_max - U_i`.
4. **Phase-Dependent Generalization (`timeline_peak_phase_dependent`)**: folding phase-specific `U`
   into `A_i(y) = max (Uf_i + fwd_i(y), Ub_i + bwd_i(y))` restores exactness.
5. **Homogeneous Monotone Closed Form (`homogeneous_threshold_peak_closed_form`)**: for a
   homogeneous threshold schedule `R^{n_R} Q^{n_Q} X^{n_X}`, `truePeak` depends only on the counts
   `(n_R, n_Q, n_X)` and the three segment maxima.
6. **`KILL-G1-K8` Constructive Necessity Proofs**:
   - `kill_G1_K8_drop_a_ge_m`: `N = 2`, `m = (1, 5)`, `a = (1, 3)`, `U = 0` yields `formulaPeak = 4 < 6 = truePeak`
     (strict underestimation and false feasibility at `M_max = 5`).
   - `kill_G1_K8_drop_phase_free_U`: `N = 1`, `m = 0`, `fwd = 0`, `bwd = 10`, `Uf = 10`, `Ub = 0` yields
     `truePeak = 10 < 20 = formulaPeak` (strict overestimation and false infeasibility at `M_max = 15`).
-/

namespace Wave5THMG1

open scoped BigOperators

/-- Full forward+backward timeline configuration for an `N`-stage chain. -/
structure TimelineConfig (N : ℕ) where
  /-- Persistent bytes `m_i(y)` alive from end of `forward(i)` to end of `backward(i)`. -/
  m : Fin N → Choice → ℝ
  /-- Stage-`i` memory footprint during `forward(i)` (including its own persistent output under A0). -/
  fwd : Fin N → Choice → ℝ
  /-- Stage-`i` memory footprint during `backward(i)`. -/
  bwd : Fin N → Choice → ℝ
  /-- Decision-independent background bytes during `forward(i)`. -/
  Uf : Fin N → ℝ
  /-- Decision-independent background bytes during `backward(i)`. -/
  Ub : Fin N → ℝ
  /-- Decision-independent background bytes immediately after `forward(i)` (turnaround when `i = N-1`). -/
  UgapF : Fin N → ℝ
  /-- Decision-independent background bytes immediately after `backward(i)` (post-bwd idle when `i = 0`). -/
  UgapB : Fin N → ℝ

/-- Stage peak footprint `a_i(y) := max(fwd_i(y), bwd_i(y))`. -/
def TimelineConfig.a {N : ℕ} (cfg : TimelineConfig N) (i : Fin N) (c : Choice) : ℝ :=
  max (cfg.fwd i c) (cfg.bwd i c)

/-- All `4 * N` observable memory events across forward execution, inter-stage forward gaps
(including the forward→backward turnaround after stage `N - 1`), backward execution, and
inter-stage backward gaps (including post-backward release after stage `0`). -/
inductive TimelineEvent (N : ℕ) : Type
  | fwdStage (i : Fin N)
  | fwdGap (i : Fin N)
  | bwdStage (i : Fin N)
  | bwdGap (i : Fin N)
  deriving DecidableEq

/-- Equivalence `TimelineEvent N ≃ (Fin N ⊕ Fin N) ⊕ (Fin N ⊕ Fin N)` giving `Fintype`. -/
def timelineEventEquiv (N : ℕ) :
    TimelineEvent N ≃ (Fin N ⊕ Fin N) ⊕ (Fin N ⊕ Fin N) where
  toFun
    | .fwdStage i => Sum.inl (Sum.inl i)
    | .fwdGap i => Sum.inl (Sum.inr i)
    | .bwdStage i => Sum.inr (Sum.inl i)
    | .bwdGap i => Sum.inr (Sum.inr i)
  invFun
    | Sum.inl (Sum.inl i) => .fwdStage i
    | Sum.inl (Sum.inr i) => .fwdGap i
    | Sum.inr (Sum.inl i) => .bwdStage i
    | Sum.inr (Sum.inr i) => .bwdGap i
  left_inv e := by cases e <;> rfl
  right_inv s := by rcases s with (i | i) | (i | i) <;> rfl

instance (N : ℕ) : Fintype (TimelineEvent N) :=
  Fintype.ofEquiv _ (timelineEventEquiv N).symm

/-- Exact live memory in bytes at a given timeline event under schedule `y`. -/
def eventMem {N : ℕ} (cfg : TimelineConfig N) (y : Fin N → Choice) : TimelineEvent N → ℝ
  | .fwdStage i => cfg.Uf i + prefixMemAt cfg.m y i.val + cfg.fwd i (y i)
  | .fwdGap i => cfg.UgapF i + prefixMemAt cfg.m y (i.val + 1)
  | .bwdStage i => cfg.Ub i + prefixMemAt cfg.m y i.val + cfg.bwd i (y i)
  | .bwdGap i => cfg.UgapB i + prefixMemAt cfg.m y i.val

/-- Nonempty witness for `Finset.univ : Finset (Fin N)` when `0 < N`. -/
private theorem finUnivNonempty {N : ℕ} (hN : 0 < N) : (Finset.univ : Finset (Fin N)).Nonempty :=
  ⟨⟨0, hN⟩, Finset.mem_univ _⟩

/-- Nonempty witness for `Finset.univ : Finset (TimelineEvent N)` when `0 < N`. -/
private theorem eventUnivNonempty {N : ℕ} (hN : 0 < N) :
    (Finset.univ : Finset (TimelineEvent N)).Nonempty :=
  ⟨.fwdStage ⟨0, hN⟩, Finset.mem_univ _⟩

/-- True global peak memory across all forward, backward, turnaround, and inter-stage gap events. -/
def truePeak {N : ℕ} (cfg : TimelineConfig N) (y : Fin N → Choice) (hN : 0 < N) : ℝ :=
  Finset.univ.sup' (eventUnivNonempty hN) (eventMem cfg y)

/-- Forward-pass stage peak `M_fwd(y) = max_i (Uf_i + P_{i-1}(y) + fwd_i(y_i))`. -/
def fwdPeak {N : ℕ} (cfg : TimelineConfig N) (y : Fin N → Choice) (hN : 0 < N) : ℝ :=
  Finset.univ.sup' (finUnivNonempty hN) (fun i => cfg.Uf i + prefixMemAt cfg.m y i.val + cfg.fwd i (y i))

/-- Backward-pass stage peak `M_bwd(y) = max_i (Ub_i + P_{i-1}(y) + bwd_i(y_i))`. -/
def bwdPeak {N : ℕ} (cfg : TimelineConfig N) (y : Fin N → Choice) (hN : 0 < N) : ℝ :=
  Finset.univ.sup' (finUnivNonempty hN) (fun i => cfg.Ub i + prefixMemAt cfg.m y i.val + cfg.bwd i (y i))

/-- Closed-form `THM-G1` Claim 1 formula `max_i (U_i + P_{i-1}(y) + a_i(y_i))`. -/
def formulaPeak {N : ℕ} (cfg : TimelineConfig N) (U : Fin N → ℝ) (y : Fin N → Choice) (hN : 0 < N) : ℝ :=
  Finset.univ.sup' (finUnivNonempty hN) (fun i => U i + prefixMemAt cfg.m y i.val + cfg.a i (y i))

/-- Standing assumption **(A0)** of `THM-G1` §1 for a schedule `y` and phase-free background `U`:
1. `a_i(y_i) ≥ m_i(y_i)` (stage peak includes the persistent bytes it leaves behind);
2. `a_i(y_i) ≥ 0` (non-negative stage footprint);
3. `Uf_i = U_i` and `Ub_i = U_i` (phase-independent background bytes);
4. Inter-stage gap background never exceeds the max of the two adjacent stage backgrounds. -/
structure SatisfiesA0 {N : ℕ} (cfg : TimelineConfig N) (U : Fin N → ℝ) (y : Fin N → Choice) : Prop where
  a_ge_m : ∀ i : Fin N, cfg.m i (y i) ≤ cfg.a i (y i)
  a_nonneg : ∀ i : Fin N, 0 ≤ cfg.a i (y i)
  phase_free_fwd : ∀ i : Fin N, cfg.Uf i = U i
  phase_free_bwd : ∀ i : Fin N, cfg.Ub i = U i
  gapF_adj : ∀ (i : Fin N) (hi : i.val + 1 < N), cfg.UgapF i ≤ max (U i) (U ⟨i.val + 1, hi⟩)
  gapF_turn : ∀ i : Fin N, i.val + 1 = N → cfg.UgapF i ≤ U i
  gapB_adj : ∀ (i : Fin N) (hi : 0 < i.val), cfg.UgapB i ≤ max (U ⟨i.val - 1, by omega⟩) (U i)
  gapB_end : ∀ i : Fin N, i.val = 0 → cfg.UgapB i ≤ U i

/-- Under phase-free `U`, `formulaPeak` equals `max (fwdPeak, bwdPeak)` identically. -/
theorem formulaPeak_eq_max_fwd_bwd {N : ℕ} (cfg : TimelineConfig N) (U : Fin N → ℝ)
    (y : Fin N → Choice) (hN : 0 < N)
    (hUf : ∀ i, cfg.Uf i = U i) (hUb : ∀ i, cfg.Ub i = U i) :
    formulaPeak cfg U y hN = max (fwdPeak cfg y hN) (bwdPeak cfg y hN) := by
  apply le_antisymm
  · unfold formulaPeak
    refine Finset.sup'_le _ _ (fun i _ => ?_)
    have hmax :
        U i + prefixMemAt cfg.m y i.val + cfg.a i (y i) =
          max (cfg.Uf i + prefixMemAt cfg.m y i.val + cfg.fwd i (y i))
              (cfg.Ub i + prefixMemAt cfg.m y i.val + cfg.bwd i (y i)) := by
      rw [hUf i, hUb i, TimelineConfig.a, add_max]
    rw [hmax]
    exact max_le_max
      (Finset.le_sup' (f := fun j => cfg.Uf j + prefixMemAt cfg.m y j.val + cfg.fwd j (y j))
        (Finset.mem_univ i))
      (Finset.le_sup' (f := fun j => cfg.Ub j + prefixMemAt cfg.m y j.val + cfg.bwd j (y j))
        (Finset.mem_univ i))
  · refine max_le ?_ ?_
    · unfold fwdPeak
      refine Finset.sup'_le _ _ (fun i _ => ?_)
      have hle : cfg.Uf i + prefixMemAt cfg.m y i.val + cfg.fwd i (y i) ≤
          U i + prefixMemAt cfg.m y i.val + cfg.a i (y i) := by
        rw [hUf i, TimelineConfig.a]
        linarith [le_max_left (cfg.fwd i (y i)) (cfg.bwd i (y i))]
      exact le_trans hle (Finset.le_sup'
        (f := fun j => U j + prefixMemAt cfg.m y j.val + cfg.a j (y j)) (Finset.mem_univ i))
    · unfold bwdPeak
      refine Finset.sup'_le _ _ (fun i _ => ?_)
      have hle : cfg.Ub i + prefixMemAt cfg.m y i.val + cfg.bwd i (y i) ≤
          U i + prefixMemAt cfg.m y i.val + cfg.a i (y i) := by
        rw [hUb i, TimelineConfig.a]
        linarith [le_max_right (cfg.fwd i (y i)) (cfg.bwd i (y i))]
      exact le_trans hle (Finset.le_sup'
        (f := fun j => U j + prefixMemAt cfg.m y j.val + cfg.a j (y j)) (Finset.mem_univ i))

/-- **Timeline Peak-Memory Lemma (`THM-G1` Claim 1 / T1)**:
Under standing assumption `(A0)` (`a ≥ m`, `a ≥ 0`, phase-free `U`, adjacent gap bounds),
the global peak memory over the full forward+backward+gap timeline equals BOTH
`formulaPeak cfg U y hN = max_i (U_i + P_{i-1}(y) + a_i(y_i))` AND `max (fwdPeak, bwdPeak)`. -/
theorem timeline_peak_lemma {N : ℕ} (cfg : TimelineConfig N) (U : Fin N → ℝ)
    (y : Fin N → Choice) (hN : 0 < N) (hA0 : SatisfiesA0 cfg U y) :
    truePeak cfg y hN = formulaPeak cfg U y hN ∧
    truePeak cfg y hN = max (fwdPeak cfg y hN) (bwdPeak cfg y hN) := by
  have hFB := formulaPeak_eq_max_fwd_bwd cfg U y hN hA0.phase_free_fwd hA0.phase_free_bwd
  have hEq : truePeak cfg y hN = formulaPeak cfg U y hN := by
    apply le_antisymm
    · unfold truePeak
      refine Finset.sup'_le _ _ (fun ev _ => ?_)
      cases ev with
      | fwdStage i =>
        simp only [eventMem, hA0.phase_free_fwd i]
        have hle : U i + prefixMemAt cfg.m y i.val + cfg.fwd i (y i) ≤
            U i + prefixMemAt cfg.m y i.val + cfg.a i (y i) := by
          unfold TimelineConfig.a
          linarith [le_max_left (cfg.fwd i (y i)) (cfg.bwd i (y i))]
        exact le_trans hle (Finset.le_sup'
          (f := fun j => U j + prefixMemAt cfg.m y j.val + cfg.a j (y j)) (Finset.mem_univ i))
      | bwdStage i =>
        simp only [eventMem, hA0.phase_free_bwd i]
        have hle : U i + prefixMemAt cfg.m y i.val + cfg.bwd i (y i) ≤
            U i + prefixMemAt cfg.m y i.val + cfg.a i (y i) := by
          unfold TimelineConfig.a
          linarith [le_max_right (cfg.fwd i (y i)) (cfg.bwd i (y i))]
        exact le_trans hle (Finset.le_sup'
          (f := fun j => U j + prefixMemAt cfg.m y j.val + cfg.a j (y j)) (Finset.mem_univ i))
      | fwdGap i =>
        simp only [eventMem]
        by_cases hi : i.val + 1 < N
        · have hgap := hA0.gapF_adj i hi
          rcases le_max_iff.mp hgap with hLeft | hRight
          · have hstep : cfg.UgapF i + prefixMemAt cfg.m y (i.val + 1) ≤
                U i + prefixMemAt cfg.m y i.val + cfg.a i (y i) := by
              rw [prefixMemAt_succ_fin]
              linarith [hA0.a_ge_m i]
            exact le_trans hstep (Finset.le_sup'
              (f := fun j => U j + prefixMemAt cfg.m y j.val + cfg.a j (y j)) (Finset.mem_univ i))
          · let j : Fin N := ⟨i.val + 1, hi⟩
            have hstep : cfg.UgapF i + prefixMemAt cfg.m y (i.val + 1) ≤
                U j + prefixMemAt cfg.m y j.val + cfg.a j (y j) := by
              have ha := hA0.a_nonneg j
              change cfg.UgapF i + prefixMemAt cfg.m y j.val ≤
                U j + prefixMemAt cfg.m y j.val + cfg.a j (y j)
              linarith
            exact le_trans hstep (Finset.le_sup'
              (f := fun k => U k + prefixMemAt cfg.m y k.val + cfg.a k (y k)) (Finset.mem_univ j))
        · have hturn : i.val + 1 = N := by omega
          have hgap := hA0.gapF_turn i hturn
          have hstep : cfg.UgapF i + prefixMemAt cfg.m y (i.val + 1) ≤
              U i + prefixMemAt cfg.m y i.val + cfg.a i (y i) := by
            rw [prefixMemAt_succ_fin]
            linarith [hA0.a_ge_m i]
          exact le_trans hstep (Finset.le_sup'
            (f := fun j => U j + prefixMemAt cfg.m y j.val + cfg.a j (y j)) (Finset.mem_univ i))
      | bwdGap i =>
        simp only [eventMem]
        by_cases hi : 0 < i.val
        · have hgap := hA0.gapB_adj i hi
          rcases le_max_iff.mp hgap with hLeft | hRight
          · let j : Fin N := ⟨i.val - 1, by omega⟩
            have hj1 : j.val + 1 = i.val := by simp [j]; omega
            have hstep : cfg.UgapB i + prefixMemAt cfg.m y i.val ≤
                U j + prefixMemAt cfg.m y j.val + cfg.a j (y j) := by
              rw [← hj1, prefixMemAt_succ_fin]
              linarith [hA0.a_ge_m j]
            exact le_trans hstep (Finset.le_sup'
              (f := fun k => U k + prefixMemAt cfg.m y k.val + cfg.a k (y k)) (Finset.mem_univ j))
          · have hstep : cfg.UgapB i + prefixMemAt cfg.m y i.val ≤
                U i + prefixMemAt cfg.m y i.val + cfg.a i (y i) := by
              linarith [hA0.a_nonneg i]
            exact le_trans hstep (Finset.le_sup'
              (f := fun k => U k + prefixMemAt cfg.m y k.val + cfg.a k (y k)) (Finset.mem_univ i))
        · have hzero : i.val = 0 := by omega
          have hgap := hA0.gapB_end i hzero
          have hstep : cfg.UgapB i + prefixMemAt cfg.m y i.val ≤
              U i + prefixMemAt cfg.m y i.val + cfg.a i (y i) := by
            linarith [hA0.a_nonneg i]
          exact le_trans hstep (Finset.le_sup'
            (f := fun k => U k + prefixMemAt cfg.m y k.val + cfg.a k (y k)) (Finset.mem_univ i))
    · rw [hFB]
      refine max_le ?_ ?_
      · unfold fwdPeak
        refine Finset.sup'_le _ _ (fun i _ => ?_)
        exact Finset.le_sup' (f := eventMem cfg y) (Finset.mem_univ (.fwdStage i))
      · unfold bwdPeak
        refine Finset.sup'_le _ _ (fun i _ => ?_)
        exact Finset.le_sup' (f := eventMem cfg y) (Finset.mem_univ (.bwdStage i))
  exact ⟨hEq, hEq.trans hFB⟩

/-- **Prefix-Constraint Equivalence (`THM-G1` Claim 1 Corollary)**:
Under `(A0)`, true peak memory satisfies `truePeak ≤ M_max` if and only if every stage `i`
obeys the PC-MCK prefix constraint `P_{i-1}(y) + a_i(y_i) ≤ M_max - U_i`. -/
theorem timeline_feasible_iff_prefix_constraints {N : ℕ} (cfg : TimelineConfig N) (U : Fin N → ℝ)
    (y : Fin N → Choice) (hN : 0 < N) (hA0 : SatisfiesA0 cfg U y) (M_max : ℝ) :
    truePeak cfg y hN ≤ M_max ↔
      ∀ i : Fin N, prefixMemAt cfg.m y i.val + cfg.a i (y i) ≤ M_max - U i := by
  rw [(timeline_peak_lemma cfg U y hN hA0).1, formulaPeak, Finset.sup'_le_iff]
  constructor
  · intro h i
    have hi := h i (Finset.mem_univ i)
    linarith
  · intro h i _
    have hi := h i
    linarith

/-- **Phase-Dependent Generalization (`THM-G1` §1)**:
When `Uf` and `Ub` differ across forward and backward passes, folding them into
`A_i(y) := max (Uf_i + fwd_i(y), Ub_i + bwd_i(y))` restores the exact equality
`truePeak = max_i (P_{i-1}(y) + A_i(y_i)) = max (fwdPeak, bwdPeak)`. -/
theorem timeline_peak_phase_dependent {N : ℕ} (cfg : TimelineConfig N) (y : Fin N → Choice)
    (hN : 0 < N)
    (hGapF : ∀ (i : Fin N),
      cfg.UgapF i + cfg.m i (y i) ≤ max (cfg.Uf i + cfg.fwd i (y i)) (cfg.Ub i + cfg.bwd i (y i)) ∨
      ∃ hi : i.val + 1 < N,
        cfg.UgapF i ≤
          max (cfg.Uf ⟨i.val + 1, hi⟩ + cfg.fwd ⟨i.val + 1, hi⟩ (y ⟨i.val + 1, hi⟩))
              (cfg.Ub ⟨i.val + 1, hi⟩ + cfg.bwd ⟨i.val + 1, hi⟩ (y ⟨i.val + 1, hi⟩)))
    (hGapB : ∀ (i : Fin N),
      cfg.UgapB i ≤ max (cfg.Uf i + cfg.fwd i (y i)) (cfg.Ub i + cfg.bwd i (y i)) ∨
      ∃ hi : 0 < i.val,
        let j : Fin N := ⟨i.val - 1, by omega⟩
        cfg.UgapB i + cfg.m j (y j) ≤
          max (cfg.Uf j + cfg.fwd j (y j)) (cfg.Ub j + cfg.bwd j (y j))) :
    truePeak cfg y hN =
      Finset.univ.sup' (finUnivNonempty hN)
        (fun i => prefixMemAt cfg.m y i.val +
          max (cfg.Uf i + cfg.fwd i (y i)) (cfg.Ub i + cfg.bwd i (y i))) ∧
    truePeak cfg y hN = max (fwdPeak cfg y hN) (bwdPeak cfg y hN) := by
  let A : Fin N → ℝ := fun i => max (cfg.Uf i + cfg.fwd i (y i)) (cfg.Ub i + cfg.bwd i (y i))
  have hRHS : Finset.univ.sup' (finUnivNonempty hN) (fun i => prefixMemAt cfg.m y i.val + A i) =
      max (fwdPeak cfg y hN) (bwdPeak cfg y hN) := by
    apply le_antisymm
    · refine Finset.sup'_le _ _ (fun i _ => ?_)
      have hsplit : prefixMemAt cfg.m y i.val + A i =
          max (cfg.Uf i + prefixMemAt cfg.m y i.val + cfg.fwd i (y i))
              (cfg.Ub i + prefixMemAt cfg.m y i.val + cfg.bwd i (y i)) := by
        simp only [A, add_max]
        congr 1 <;> ring
      rw [hsplit]
      exact max_le_max
        (Finset.le_sup' (f := fun j => cfg.Uf j + prefixMemAt cfg.m y j.val + cfg.fwd j (y j))
          (Finset.mem_univ i))
        (Finset.le_sup' (f := fun j => cfg.Ub j + prefixMemAt cfg.m y j.val + cfg.bwd j (y j))
          (Finset.mem_univ i))
    · refine max_le ?_ ?_
      · refine Finset.sup'_le _ _ (fun i _ => ?_)
        have hle : cfg.Uf i + prefixMemAt cfg.m y i.val + cfg.fwd i (y i) ≤
            prefixMemAt cfg.m y i.val + A i := by
          have := le_max_left (cfg.Uf i + cfg.fwd i (y i)) (cfg.Ub i + cfg.bwd i (y i))
          linarith
        exact le_trans hle
          (Finset.le_sup' (f := fun j => prefixMemAt cfg.m y j.val + A j) (Finset.mem_univ i))
      · refine Finset.sup'_le _ _ (fun i _ => ?_)
        have hle : cfg.Ub i + prefixMemAt cfg.m y i.val + cfg.bwd i (y i) ≤
            prefixMemAt cfg.m y i.val + A i := by
          have := le_max_right (cfg.Uf i + cfg.fwd i (y i)) (cfg.Ub i + cfg.bwd i (y i))
          linarith
        exact le_trans hle
          (Finset.le_sup' (f := fun j => prefixMemAt cfg.m y j.val + A j) (Finset.mem_univ i))
  have hMain : truePeak cfg y hN =
      Finset.univ.sup' (finUnivNonempty hN) (fun i => prefixMemAt cfg.m y i.val + A i) := by
    apply le_antisymm
    · refine Finset.sup'_le _ _ (fun ev _ => ?_)
      cases ev with
      | fwdStage i =>
        simp only [eventMem]
        have hle : cfg.Uf i + prefixMemAt cfg.m y i.val + cfg.fwd i (y i) ≤
            prefixMemAt cfg.m y i.val + A i := by
          have := le_max_left (cfg.Uf i + cfg.fwd i (y i)) (cfg.Ub i + cfg.bwd i (y i))
          linarith
        exact le_trans hle
          (Finset.le_sup' (f := fun j => prefixMemAt cfg.m y j.val + A j) (Finset.mem_univ i))
      | bwdStage i =>
        simp only [eventMem]
        have hle : cfg.Ub i + prefixMemAt cfg.m y i.val + cfg.bwd i (y i) ≤
            prefixMemAt cfg.m y i.val + A i := by
          have := le_max_right (cfg.Uf i + cfg.fwd i (y i)) (cfg.Ub i + cfg.bwd i (y i))
          linarith
        exact le_trans hle
          (Finset.le_sup' (f := fun j => prefixMemAt cfg.m y j.val + A j) (Finset.mem_univ i))
      | fwdGap i =>
        simp only [eventMem]
        rcases hGapF i with h1 | ⟨hi, h2⟩
        · have hle : cfg.UgapF i + prefixMemAt cfg.m y (i.val + 1) ≤
              prefixMemAt cfg.m y i.val + A i := by
            rw [prefixMemAt_succ_fin]
            linarith
          exact le_trans hle
            (Finset.le_sup' (f := fun j => prefixMemAt cfg.m y j.val + A j) (Finset.mem_univ i))
        · let j : Fin N := ⟨i.val + 1, hi⟩
          have hle : cfg.UgapF i + prefixMemAt cfg.m y (i.val + 1) ≤
              prefixMemAt cfg.m y j.val + A j := by
            change cfg.UgapF i + prefixMemAt cfg.m y j.val ≤ prefixMemAt cfg.m y j.val + A j
            linarith
          exact le_trans hle
            (Finset.le_sup' (f := fun k => prefixMemAt cfg.m y k.val + A k) (Finset.mem_univ j))
      | bwdGap i =>
        simp only [eventMem]
        rcases hGapB i with h1 | ⟨hi, h2⟩
        · have hle : cfg.UgapB i + prefixMemAt cfg.m y i.val ≤
              prefixMemAt cfg.m y i.val + A i := by linarith
          exact le_trans hle
            (Finset.le_sup' (f := fun k => prefixMemAt cfg.m y k.val + A k) (Finset.mem_univ i))
        · let j : Fin N := ⟨i.val - 1, by omega⟩
          have hj1 : j.val + 1 = i.val := by simp [j]; omega
          have hle : cfg.UgapB i + prefixMemAt cfg.m y i.val ≤
              prefixMemAt cfg.m y j.val + A j := by
            rw [← hj1, prefixMemAt_succ_fin]
            linarith
          exact le_trans hle
            (Finset.le_sup' (f := fun k => prefixMemAt cfg.m y k.val + A k) (Finset.mem_univ j))
    · rw [hRHS]
      refine max_le ?_ ?_
      · refine Finset.sup'_le _ _ (fun i _ => ?_)
        exact Finset.le_sup' (f := eventMem cfg y) (Finset.mem_univ (.fwdStage i))
      · refine Finset.sup'_le _ _ (fun i _ => ?_)
        exact Finset.le_sup' (f := eventMem cfg y) (Finset.mem_univ (.bwdStage i))
  exact ⟨hMain, hMain.trans hRHS⟩

/-! ### Closed-Form Prefix Memory for Monotone Threshold Schedules `R^{n_R} Q^{n_Q} X^{n_X}` -/

/-- Canonical single-class monotone threshold schedule with `nR` stages of `R`,
`nQ` stages of `Q`, and the remaining suffix of `X`. -/
def thresholdSchedule (N nR nQ : ℕ) : Fin N → Choice :=
  fun i => if i.val < nR then .R else if i.val < nR + nQ then .Q else .X

/-- Exact prefix persistent memory of `thresholdSchedule N nR nQ` on a homogeneous chain
with `m(R) = 0`, `m(Q) = mQ`, `m(X) = mX`: depends strictly on the segment index and counts. -/
theorem prefixMemAt_thresholdSchedule {N nR nQ : ℕ} (m₀ : Choice → ℝ) (hmR : m₀ .R = 0)
    (k : ℕ) (hk : k ≤ N) :
    prefixMemAt (fun _ : Fin N => m₀) (thresholdSchedule N nR nQ) k =
      ((min k (nR + nQ) - min k nR : ℕ) : ℝ) * m₀ .Q +
      ((k - min k (nR + nQ) : ℕ) : ℝ) * m₀ .X := by
  induction k with
  | zero => simp
  | succ k ih =>
    have hk' : k < N := Nat.lt_of_succ_le hk
    let i : Fin N := ⟨k, hk'⟩
    have hstep : prefixMemAt (fun _ : Fin N => m₀) (thresholdSchedule N nR nQ) (k + 1) =
        prefixMemAt (fun _ : Fin N => m₀) (thresholdSchedule N nR nQ) k +
        m₀ (thresholdSchedule N nR nQ i) :=
      prefixMemAt_succ_fin (fun _ : Fin N => m₀) (thresholdSchedule N nR nQ) i
    rw [hstep, ih (Nat.le_of_lt hk')]
    unfold thresholdSchedule
    simp only [i]
    split_ifs with h1 h2
    · -- k < nR: choice is R, m₀ R = 0
      rw [hmR, add_zero]
      have a1 : min (k + 1) nR = k + 1 := Nat.min_eq_left (by omega)
      have a2 : min (k + 1) (nR + nQ) = k + 1 := Nat.min_eq_left (by omega)
      have b1 : min k nR = k := Nat.min_eq_left (by omega)
      have b2 : min k (nR + nQ) = k := Nat.min_eq_left (by omega)
      simp [a1, a2, b1, b2]
    · -- nR ≤ k < nR + nQ: choice is Q
      have a1 : min (k + 1) nR = nR := Nat.min_eq_right (by omega)
      have a2 : min (k + 1) (nR + nQ) = k + 1 := Nat.min_eq_left (by omega)
      have b1 : min k nR = nR := Nat.min_eq_right (by omega)
      have b2 : min k (nR + nQ) = k := Nat.min_eq_left (by omega)
      have hsub : k + 1 - nR = (k - nR) + 1 := by omega
      simp [a1, a2, b1, b2, hsub]
      ring
    · -- nR + nQ ≤ k: choice is X
      have a1 : min (k + 1) nR = nR := Nat.min_eq_right (by omega)
      have a2 : min (k + 1) (nR + nQ) = nR + nQ := Nat.min_eq_right (by omega)
      have b1 : min k nR = nR := Nat.min_eq_right (by omega)
      have b2 : min k (nR + nQ) = nR + nQ := Nat.min_eq_right (by omega)
      have hsub : k + 1 - (nR + nQ) = (k - (nR + nQ)) + 1 := by omega
      simp [a1, a2, b1, b2, hsub]
      ring

/-- Exact closed-form peak bound for a homogeneous chain under `thresholdSchedule N nR nQ`
(`nR + nQ + nX = N`, `nR, nQ, nX > 0`, `m₀ R = 0`, `0 ≤ m₀ Q`, `0 ≤ m₀ X`, constant `U₀`):
the true peak equals the exact 3-segment maximum depending only on the counts `(nR, nQ, nX)`. -/
theorem homogeneous_threshold_peak_closed_form {N nR nQ nX : ℕ}
    (cfg : TimelineConfig N) (m₀ : Choice → ℝ) (a₀ : Choice → ℝ) (U₀ : ℝ)
    (hm : ∀ i c, cfg.m i c = m₀ c)
    (ha : ∀ i c, cfg.a i c = a₀ c)
    (hmR : m₀ .R = 0) (hmQ : 0 ≤ m₀ .Q) (hmX : 0 ≤ m₀ .X)
    (hSum : nR + nQ + nX = N) (hnR : 0 < nR) (hnQ : 0 < nQ) (hnX : 0 < nX)
    (hA0 : SatisfiesA0 cfg (fun _ => U₀) (thresholdSchedule N nR nQ)) :
    truePeak cfg (thresholdSchedule N nR nQ) (by omega) =
      max (U₀ + a₀ .R)
        (max (U₀ + ((nQ - 1 : ℕ) : ℝ) * m₀ .Q + a₀ .Q)
             (U₀ + (nQ : ℝ) * m₀ .Q + ((nX - 1 : ℕ) : ℝ) * m₀ .X + a₀ .X)) := by
  have hN : 0 < N := by omega
  rw [(timeline_peak_lemma cfg (fun _ => U₀) (thresholdSchedule N nR nQ) hN hA0).1]
  have hpref : ∀ i : Fin N,
      prefixMemAt cfg.m (thresholdSchedule N nR nQ) i.val =
        ((min i.val (nR + nQ) - min i.val nR : ℕ) : ℝ) * m₀ .Q +
        ((i.val - min i.val (nR + nQ) : ℕ) : ℝ) * m₀ .X := by
    intro i
    have hmEq : cfg.m = fun _ => m₀ := funext fun j => funext fun c => hm j c
    rw [hmEq]
    exact prefixMemAt_thresholdSchedule m₀ hmR i.val (Nat.le_of_lt i.isLt)
  apply le_antisymm
  · unfold formulaPeak
    refine Finset.sup'_le _ _ (fun i _ => ?_)
    rw [hpref i, ha i]
    unfold thresholdSchedule
    split_ifs with h1 h2
    · have a1 : min i.val nR = i.val := Nat.min_eq_left (by omega)
      have a2 : min i.val (nR + nQ) = i.val := Nat.min_eq_left (by omega)
      simp only [a1, a2, Nat.sub_self, Nat.cast_zero, zero_mul, add_zero]
      exact le_max_left _ _
    · have a1 : min i.val nR = nR := Nat.min_eq_right (by omega)
      have a2 : min i.val (nR + nQ) = i.val := Nat.min_eq_left (by omega)
      have hleNat : i.val - nR ≤ nQ - 1 := by omega
      have hleCast : ((i.val - nR : ℕ) : ℝ) ≤ ((nQ - 1 : ℕ) : ℝ) := Nat.cast_le.mpr hleNat
      have hmul : ((i.val - nR : ℕ) : ℝ) * m₀ .Q ≤ ((nQ - 1 : ℕ) : ℝ) * m₀ .Q :=
        mul_le_mul_of_nonneg_right hleCast hmQ
      simp only [a1, a2, Nat.sub_self, Nat.cast_zero, zero_mul, add_zero]
      exact le_trans (by linarith) (le_trans (le_max_left _ _) (le_max_right _ _))
    · have a1 : min i.val nR = nR := Nat.min_eq_right (by omega)
      have a2 : min i.val (nR + nQ) = nR + nQ := Nat.min_eq_right (by omega)
      have hQeq : nR + nQ - nR = nQ := by omega
      have hleNat : i.val - (nR + nQ) ≤ nX - 1 := by omega
      have hleCast : ((i.val - (nR + nQ) : ℕ) : ℝ) ≤ ((nX - 1 : ℕ) : ℝ) :=
        Nat.cast_le.mpr hleNat
      have hmul : ((i.val - (nR + nQ) : ℕ) : ℝ) * m₀ .X ≤ ((nX - 1 : ℕ) : ℝ) * m₀ .X :=
        mul_le_mul_of_nonneg_right hleCast hmX
      simp only [a1, a2, hQeq]
      exact le_trans (by linarith) (le_trans (le_max_right _ _) (le_max_right _ _))
  · refine max_le ?_ (max_le ?_ ?_)
    · let iR : Fin N := ⟨0, hN⟩
      have hval : U₀ + prefixMemAt cfg.m (thresholdSchedule N nR nQ) iR.val +
          cfg.a iR (thresholdSchedule N nR nQ iR) = U₀ + a₀ .R := by
        rw [hpref iR, ha iR]
        simp [iR, thresholdSchedule, hnR]
      rw [← hval]
      exact Finset.le_sup'
        (f := fun j => U₀ + prefixMemAt cfg.m (thresholdSchedule N nR nQ) j.val +
          cfg.a j (thresholdSchedule N nR nQ j)) (Finset.mem_univ iR)
    · let iQ : Fin N := ⟨nR + nQ - 1, by omega⟩
      have hval : U₀ + prefixMemAt cfg.m (thresholdSchedule N nR nQ) iQ.val +
          cfg.a iQ (thresholdSchedule N nR nQ iQ) =
          U₀ + ((nQ - 1 : ℕ) : ℝ) * m₀ .Q + a₀ .Q := by
        rw [hpref iQ, ha iQ]
        have hc1 : ¬ (iQ.val < nR) := by simp [iQ]; omega
        have hc2 : iQ.val < nR + nQ := by simp [iQ]; omega
        have a1 : min iQ.val nR = nR := Nat.min_eq_right (by omega)
        have a2 : min iQ.val (nR + nQ) = iQ.val := Nat.min_eq_left (by omega)
        have hsub : iQ.val - nR = nQ - 1 := by simp [iQ]; omega
        simp [thresholdSchedule, hc1, hc2, a1, a2, hsub]
      rw [← hval]
      exact Finset.le_sup'
        (f := fun j => U₀ + prefixMemAt cfg.m (thresholdSchedule N nR nQ) j.val +
          cfg.a j (thresholdSchedule N nR nQ j)) (Finset.mem_univ iQ)
    · let iX : Fin N := ⟨N - 1, by omega⟩
      have hval : U₀ + prefixMemAt cfg.m (thresholdSchedule N nR nQ) iX.val +
          cfg.a iX (thresholdSchedule N nR nQ iX) =
          U₀ + (nQ : ℝ) * m₀ .Q + ((nX - 1 : ℕ) : ℝ) * m₀ .X + a₀ .X := by
        rw [hpref iX, ha iX]
        have hc1 : ¬ (iX.val < nR) := by simp [iX]; omega
        have hc2 : ¬ (iX.val < nR + nQ) := by simp [iX]; omega
        have a1 : min iX.val nR = nR := Nat.min_eq_right (by omega)
        have a2 : min iX.val (nR + nQ) = nR + nQ := Nat.min_eq_right (by omega)
        have hsubQ : nR + nQ - nR = nQ := by omega
        have hsubX : iX.val - (nR + nQ) = nX - 1 := by simp [iX]; omega
        simp only [thresholdSchedule, hc1, hc2, ↓reduceIte, a1, a2, hsubQ, hsubX]
        ring
      rw [← hval]
      exact Finset.le_sup'
        (f := fun j => U₀ + prefixMemAt cfg.m (thresholdSchedule N nR nQ) j.val +
          cfg.a j (thresholdSchedule N nR nQ j)) (Finset.mem_univ iX)

/-! ### `KILL-G1-K8`: Constructive Necessity of `a ≥ m` and Phase-Free `U` in `(A0)` -/

/-- Counterexample configuration for `KILL-G1-K8(1)`: `N = 2`, `U = 0`, `m = (1, 5)`, `a = (1, 3)`.
Satisfies phase-free `U`, non-negativity, and all gap bounds, but violates `a_1 ≥ m_1` (`3 < 5`). -/
def killK8_cfg1 : TimelineConfig 2 where
  m := fun i _ => if i.val = 0 then 1 else 5
  fwd := fun i _ => if i.val = 0 then 1 else 3
  bwd := fun i _ => if i.val = 0 then 1 else 3
  Uf := fun _ => 0
  Ub := fun _ => 0
  UgapF := fun _ => 0
  UgapB := fun _ => 0

/-- **`KILL-G1-K8` Part 1 (Necessity of `a ≥ m`)**:
Dropping `a_i ≥ m_i` strictly breaks the Timeline Lemma: for `N = 2`, `m = (1, 5)`, `a = (1, 3)`, `U = 0`,
the T1 formula gives `4` while the true peak (at turnaround after `forward(1)`) is `6`.
Consequently, at memory limit `M_max = 5`, the formula falsely certifies feasibility (`4 ≤ 5`) while
execution strictly OOMs (`6 > 5`). -/
theorem kill_G1_K8_drop_a_ge_m :
    let y : Fin 2 → Choice := fun _ => .X
    let U : Fin 2 → ℝ := fun _ => 0
    let hN : 0 < 2 := by decide
    (∀ i, 0 ≤ killK8_cfg1.a i (y i)) ∧
    (∀ i, killK8_cfg1.Uf i = U i ∧ killK8_cfg1.Ub i = U i) ∧
    (killK8_cfg1.a ⟨1, by decide⟩ (y ⟨1, by decide⟩) <
      killK8_cfg1.m ⟨1, by decide⟩ (y ⟨1, by decide⟩)) ∧
    formulaPeak killK8_cfg1 U y hN = 4 ∧
    truePeak killK8_cfg1 y hN = 6 ∧
    formulaPeak killK8_cfg1 U y hN < truePeak killK8_cfg1 y hN ∧
    (formulaPeak killK8_cfg1 U y hN ≤ 5 ∧ 5 < truePeak killK8_cfg1 y hN) := by
  intro y U hN
  have hP0 : prefixMemAt killK8_cfg1.m y 0 = 0 := prefixMemAt_zero _ _
  have hP1 : prefixMemAt killK8_cfg1.m y 1 = 1 := by
    have h := prefixMemAt_succ_fin killK8_cfg1.m y ⟨0, by decide⟩
    rw [hP0] at h
    simpa [killK8_cfg1] using h
  have hP2 : prefixMemAt killK8_cfg1.m y 2 = 6 := by
    have h := prefixMemAt_succ_fin killK8_cfg1.m y ⟨1, by decide⟩
    rw [hP1] at h
    have hm1 : killK8_cfg1.m ⟨1, by decide⟩ (y ⟨1, by decide⟩) = 5 := by simp [killK8_cfg1]
    rw [hm1] at h
    linarith
  have hForm : formulaPeak killK8_cfg1 U y hN = 4 := by
    apply le_antisymm
    · unfold formulaPeak
      refine Finset.sup'_le _ _ (fun i _ => ?_)
      fin_cases i
      · change U ⟨0, by decide⟩ + prefixMemAt killK8_cfg1.m y 0 +
          killK8_cfg1.a ⟨0, by decide⟩ (y ⟨0, by decide⟩) ≤ 4
        rw [hP0]; simp [U, TimelineConfig.a, killK8_cfg1]
      · change U ⟨1, by decide⟩ + prefixMemAt killK8_cfg1.m y 1 +
          killK8_cfg1.a ⟨1, by decide⟩ (y ⟨1, by decide⟩) ≤ 4
        rw [hP1]; simp [U, TimelineConfig.a, killK8_cfg1]; norm_num
    · have h1 : (4 : ℝ) = U ⟨1, by decide⟩ + prefixMemAt killK8_cfg1.m y 1 +
          killK8_cfg1.a ⟨1, by decide⟩ (y ⟨1, by decide⟩) := by
        rw [hP1]; simp [U, TimelineConfig.a, killK8_cfg1]; norm_num
      rw [h1]
      exact Finset.le_sup'
        (f := fun j => U j + prefixMemAt killK8_cfg1.m y j.val + killK8_cfg1.a j (y j))
        (Finset.mem_univ ⟨1, by decide⟩)
  have hTrue : truePeak killK8_cfg1 y hN = 6 := by
    apply le_antisymm
    · unfold truePeak
      refine Finset.sup'_le _ _ (fun ev _ => ?_)
      cases ev with
      | fwdStage i =>
        fin_cases i
        · change killK8_cfg1.Uf ⟨0, by decide⟩ + prefixMemAt killK8_cfg1.m y 0 +
            killK8_cfg1.fwd ⟨0, by decide⟩ (y ⟨0, by decide⟩) ≤ 6
          rw [hP0]; simp [killK8_cfg1]
        · change killK8_cfg1.Uf ⟨1, by decide⟩ + prefixMemAt killK8_cfg1.m y 1 +
            killK8_cfg1.fwd ⟨1, by decide⟩ (y ⟨1, by decide⟩) ≤ 6
          rw [hP1]; simp [killK8_cfg1]; norm_num
      | fwdGap i =>
        fin_cases i
        · change killK8_cfg1.UgapF ⟨0, by decide⟩ + prefixMemAt killK8_cfg1.m y 1 ≤ 6
          rw [hP1]; simp [killK8_cfg1]
        · change killK8_cfg1.UgapF ⟨1, by decide⟩ + prefixMemAt killK8_cfg1.m y 2 ≤ 6
          rw [hP2]; simp [killK8_cfg1]
      | bwdStage i =>
        fin_cases i
        · change killK8_cfg1.Ub ⟨0, by decide⟩ + prefixMemAt killK8_cfg1.m y 0 +
            killK8_cfg1.bwd ⟨0, by decide⟩ (y ⟨0, by decide⟩) ≤ 6
          rw [hP0]; simp [killK8_cfg1]
        · change killK8_cfg1.Ub ⟨1, by decide⟩ + prefixMemAt killK8_cfg1.m y 1 +
            killK8_cfg1.bwd ⟨1, by decide⟩ (y ⟨1, by decide⟩) ≤ 6
          rw [hP1]; simp [killK8_cfg1]; norm_num
      | bwdGap i =>
        fin_cases i
        · change killK8_cfg1.UgapB ⟨0, by decide⟩ + prefixMemAt killK8_cfg1.m y 0 ≤ 6
          rw [hP0]; simp [killK8_cfg1]
        · change killK8_cfg1.UgapB ⟨1, by decide⟩ + prefixMemAt killK8_cfg1.m y 1 ≤ 6
          rw [hP1]; simp [killK8_cfg1]
    · have hturn : (6 : ℝ) = eventMem killK8_cfg1 y (.fwdGap ⟨1, by decide⟩) := by
        change (6 : ℝ) = killK8_cfg1.UgapF ⟨1, by decide⟩ + prefixMemAt killK8_cfg1.m y 2
        rw [hP2]; simp [killK8_cfg1]
      rw [hturn]
      exact Finset.le_sup' (f := eventMem killK8_cfg1 y)
        (Finset.mem_univ (.fwdGap ⟨1, by decide⟩))
  refine ⟨?_, ?_, ?_, hForm, hTrue, ?_, ?_⟩
  · intro i; fin_cases i <;> simp [TimelineConfig.a, killK8_cfg1]
  · intro i; simp [killK8_cfg1, U]
  · simp [TimelineConfig.a, killK8_cfg1]; norm_num
  · linarith
  · constructor <;> linarith

/-- Counterexample configuration for `KILL-G1-K8(2)`: `N = 1`, `m = 0`, `fwd = 0`, `bwd = 10`,
`Uf = 10`, `Ub = 0`. Satisfies `a ≥ m`, `a ≥ 0`, and zero gaps, but `U` is phase-dependent. -/
def killK8_cfg2 : TimelineConfig 1 where
  m := fun _ _ => 0
  fwd := fun _ _ => 0
  bwd := fun _ _ => 10
  Uf := fun _ => 10
  Ub := fun _ => 0
  UgapF := fun _ => 0
  UgapB := fun _ => 0

/-- **`KILL-G1-K8` Part 2 (Necessity of Phase-Free `U`)**:
Dropping phase-independence of `U` strictly breaks the phase-collapsed T1 formula
(`U_max := max(Uf, Ub)`, `a := max(fwd, bwd)`): for `N = 1`, `m = 0`, `fwd = 0`, `bwd = 10`,
`Uf = 10`, `Ub = 0`, the true peak is `10` while the naive formula gives `20`.
Consequently, at memory limit `M_max = 15`, execution is feasible (`10 ≤ 15`) while the
phase-collapsed formula falsely rejects it (`20 > 15`). -/
theorem kill_G1_K8_drop_phase_free_U :
    let y : Fin 1 → Choice := fun _ => .R
    let Umax : Fin 1 → ℝ := fun i => max (killK8_cfg2.Uf i) (killK8_cfg2.Ub i)
    let hN : 0 < 1 := by decide
    (∀ i, killK8_cfg2.m i (y i) ≤ killK8_cfg2.a i (y i)) ∧
    (killK8_cfg2.Uf ⟨0, by decide⟩ ≠ killK8_cfg2.Ub ⟨0, by decide⟩) ∧
    truePeak killK8_cfg2 y hN = 10 ∧
    formulaPeak killK8_cfg2 Umax y hN = 20 ∧
    truePeak killK8_cfg2 y hN < formulaPeak killK8_cfg2 Umax y hN ∧
    (truePeak killK8_cfg2 y hN ≤ 15 ∧ 15 < formulaPeak killK8_cfg2 Umax y hN) := by
  intro y Umax hN
  have hP0 : prefixMemAt killK8_cfg2.m y 0 = 0 := prefixMemAt_zero _ _
  have hP1 : prefixMemAt killK8_cfg2.m y 1 = 0 := by
    have h := prefixMemAt_succ_fin killK8_cfg2.m y ⟨0, by decide⟩
    rw [hP0] at h
    simpa [killK8_cfg2] using h
  have hTrue : truePeak killK8_cfg2 y hN = 10 := by
    apply le_antisymm
    · unfold truePeak
      refine Finset.sup'_le _ _ (fun ev _ => ?_)
      cases ev with
      | fwdStage i =>
        fin_cases i
        change killK8_cfg2.Uf ⟨0, by decide⟩ + prefixMemAt killK8_cfg2.m y 0 +
          killK8_cfg2.fwd ⟨0, by decide⟩ (y ⟨0, by decide⟩) ≤ 10
        rw [hP0]; simp [killK8_cfg2]
      | fwdGap i =>
        fin_cases i
        change killK8_cfg2.UgapF ⟨0, by decide⟩ + prefixMemAt killK8_cfg2.m y 1 ≤ 10
        rw [hP1]; simp [killK8_cfg2]
      | bwdStage i =>
        fin_cases i
        change killK8_cfg2.Ub ⟨0, by decide⟩ + prefixMemAt killK8_cfg2.m y 0 +
          killK8_cfg2.bwd ⟨0, by decide⟩ (y ⟨0, by decide⟩) ≤ 10
        rw [hP0]; simp [killK8_cfg2]
      | bwdGap i =>
        fin_cases i
        change killK8_cfg2.UgapB ⟨0, by decide⟩ + prefixMemAt killK8_cfg2.m y 0 ≤ 10
        rw [hP0]; simp [killK8_cfg2]
    · have h0 : (10 : ℝ) = eventMem killK8_cfg2 y (.fwdStage ⟨0, by decide⟩) := by
        change (10 : ℝ) = killK8_cfg2.Uf ⟨0, by decide⟩ + prefixMemAt killK8_cfg2.m y 0 +
          killK8_cfg2.fwd ⟨0, by decide⟩ (y ⟨0, by decide⟩)
        rw [hP0]; simp [killK8_cfg2]
      rw [h0]
      exact Finset.le_sup' (f := eventMem killK8_cfg2 y)
        (Finset.mem_univ (.fwdStage ⟨0, by decide⟩))
  have hForm : formulaPeak killK8_cfg2 Umax y hN = 20 := by
    apply le_antisymm
    · unfold formulaPeak
      refine Finset.sup'_le _ _ (fun i _ => ?_)
      fin_cases i
      change Umax ⟨0, by decide⟩ + prefixMemAt killK8_cfg2.m y 0 +
        killK8_cfg2.a ⟨0, by decide⟩ (y ⟨0, by decide⟩) ≤ 20
      rw [hP0]; simp [Umax, TimelineConfig.a, killK8_cfg2]; norm_num
    · have h0 : (20 : ℝ) = Umax ⟨0, by decide⟩ + prefixMemAt killK8_cfg2.m y 0 +
          killK8_cfg2.a ⟨0, by decide⟩ (y ⟨0, by decide⟩) := by
        rw [hP0]; simp [Umax, TimelineConfig.a, killK8_cfg2]; norm_num
      rw [h0]
      exact Finset.le_sup'
        (f := fun j => Umax j + prefixMemAt killK8_cfg2.m y j.val + killK8_cfg2.a j (y j))
        (Finset.mem_univ ⟨0, by decide⟩)
  refine ⟨?_, ?_, hTrue, hForm, ?_, ?_⟩
  · intro i; fin_cases i; simp [TimelineConfig.a, killK8_cfg2]
  · simp [killK8_cfg2]
  · linarith
  · constructor <;> linarith

end Wave5THMG1
