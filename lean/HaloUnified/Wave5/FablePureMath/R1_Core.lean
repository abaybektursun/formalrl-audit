import Mathlib.Algebra.BigOperators.Group.Finset.Basic
import Mathlib.Algebra.Order.BigOperators.Group.Finset
import Mathlib.Basic.Real.Basic
import Mathlib.Data.Fintype.Card
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.FinCases

/-!
# PureMathWave5THMG1.Core — Shared Model for `Theorem-Ref` (Prefix-Constrained Stage recomputation DP)

Formalizes the 3-choice (`R` = reoperation, `Q` = quantized cached state, `X` = exact cached state)
prefix-constrained execution model of `Theorem-Ref` (exact 3-choice stage recomputation on heterogeneous
and periodic chains), together with prefix storage accumulators, feasibility, optimality,
hypotheses `(H1)`, `(H2)`, `(H2')`, `(H3)`, and monotone threshold schedules `R ... R Q ... Q X ... X`.
-/

namespace PureMathWave5.R1

open scoped BigOperators

/-- The three stage recomputation choices per stage in `Theorem-Ref`:
- `R`: reoperation (reoperationerialize during reverse-pass; lowest persistent footprint, highest operation cost);
- `Q`: store quantized stage buffer (e.g. 8-bit E4M3; intermediate footprint, dequant cost + approximation error);
- `X`: store exact stage buffer (e.g. 16-bit 16-bit; highest persistent footprint, zero reoperation cost). -/
inductive Choice : Type
  | R
  | Q
  | X
  deriving DecidableEq, Repr

/-- Canonical monotone rank: `R ↦ 0`, `Q ↦ 1`, `X ↦ 2`. -/
def choiceRank : Choice → ℕ
  | .R => 0
  | .Q => 1
  | .X => 2

/-- Inverse map from `Fin 3` to `Choice`. -/
def choiceOfFin3 : Fin 3 → Choice
  | ⟨0, _⟩ => .R
  | ⟨1, _⟩ => .Q
  | ⟨2, _⟩ => .X

/-- Equivalence between `Choice` and `Fin 3`. -/
def choiceEquivFin3 : Choice ≃ Fin 3 where
  toFun
    | .R => ⟨0, by decide⟩
    | .Q => ⟨1, by decide⟩
    | .X => ⟨2, by decide⟩
  invFun := choiceOfFin3
  left_inv c := by cases c <;> rfl
  right_inv i := by fin_cases i <;> rfl

instance : Fintype Choice := Fintype.ofEquiv (Fin 3) choiceEquivFin3.symm

@[simp] theorem card_choice : Fintype.card Choice = 3 := by
  rw [Fintype.card_congr choiceEquivFin3, Fintype.card_fin]

@[simp] theorem choiceRank_R : choiceRank .R = 0 := rfl
@[simp] theorem choiceRank_Q : choiceRank .Q = 1 := rfl
@[simp] theorem choiceRank_X : choiceRank .X = 2 := rfl

theorem choiceRank_lt_three (c : Choice) : choiceRank c < 3 := by
  cases c <;> decide

theorem choiceRank_injective : Function.Injective choiceRank := by
  intro a b h
  cases a <;> cases b <;> simp [choiceRank] at h ⊢

@[simp] theorem choiceRank_eq_iff (a b : Choice) : choiceRank a = choiceRank b ↔ a = b :=
  choiceRank_injective.eq_iff

/-- A chain instance of `Theorem-Ref` (PC-MCK) with `N` stages partitioned into `K` operator classes. -/
structure ChainInstance (N K : ℕ) where
  /-- Operator class assignment `κ : Fin N → Fin K`. -/
  cls : Fin N → Fin K
  /-- Persistent bytes `m_i(y)` alive from end of `direct-pass(i)` to end of `reverse-pass(i)`. -/
  m : Fin N → Choice → ℝ
  /-- Stage-`i` storage footprint `fwd_i(y)` while `direct-pass(i)` executes. -/
  fwd : Fin N → Choice → ℝ
  /-- Stage-`i` storage footprint `bwd_i(y)` while `reverse-pass(i)` executes. -/
  bwd : Fin N → Choice → ℝ
  /-- Wall-time reoperation / dequantisation penalty `t_i(y)`. -/
  t : Fin N → Choice → ℝ
  /-- Additive approximation error contribution `e_i(y)`. -/
  e : Fin N → Choice → ℝ
  /-- Effective per-stage storage budget `M_i := M_max - U_i`. -/
  M : Fin N → ℝ
  /-- Additive approximation budget `E_max`. -/
  E_max : ℝ

/-- Stage-`i` peak footprint `a_i(y) := max(fwd_i(y), bwd_i(y))`. -/
def ChainInstance.a {N K : ℕ} (inst : ChainInstance N K) (i : Fin N) (c : Choice) : ℝ :=
  max (inst.fwd i c) (inst.bwd i c)

/-- Prefix sum of persistent bytes over all stages `j` with `j.val < k`:
- `prefixMemAt m y 0 = 0`
- `prefixMemAt m y i.val = P_{i-1}(y)` (bytes of stages strictly before `i`)
- `prefixMemAt m y (i.val + 1) = P_i(y)` (bytes of stages up to and including `i`)
- `prefixMemAt m y N = ∑ j, m j (y j)` (total persistent bytes at direct-pass/reverse-pass turnaround). -/
def prefixMemAt {N : ℕ} (m : Fin N → Choice → ℝ) (y : Fin N → Choice) (k : ℕ) : ℝ :=
  ∑ j ∈ Finset.univ.filter (fun j : Fin N => j.val < k), m j (y j)

@[simp] theorem prefixMemAt_zero {N : ℕ} (m : Fin N → Choice → ℝ) (y : Fin N → Choice) :
    prefixMemAt m y 0 = 0 := by
  simp [prefixMemAt]

theorem prefixMemAt_succ_fin {N : ℕ} (m : Fin N → Choice → ℝ) (y : Fin N → Choice) (i : Fin N) :
    prefixMemAt m y (i.val + 1) = prefixMemAt m y i.val + m i (y i) := by
  unfold prefixMemAt
  have hEq :
      Finset.univ.filter (fun j : Fin N => j.val < i.val + 1) =
        insert i (Finset.univ.filter (fun j : Fin N => j.val < i.val)) := by
    ext j
    simp only [Finset.mem_filter, Finset.mem_univ, true_and, Finset.mem_insert]
    constructor
    · intro h
      rcases Nat.lt_succ_iff_lt_or_eq.mp h with hlt | heq
      · exact Or.inr hlt
      · exact Or.inl (Fin.ext heq)
    · rintro (rfl | hlt)
      · exact Nat.lt_succ_self _
      · exact Nat.lt_succ_of_lt hlt
  have hNotMem : i ∉ Finset.univ.filter (fun j : Fin N => j.val < i.val) := by
    simp
  rw [hEq, Finset.sum_insert hNotMem, add_comm]

theorem prefixMemAt_full {N : ℕ} (m : Fin N → Choice → ℝ) (y : Fin N → Choice) :
    prefixMemAt m y N = ∑ j : Fin N, m j (y j) := by
  unfold prefixMemAt
  have hEq : Finset.univ.filter (fun j : Fin N => j.val < N) = Finset.univ := by
    ext j
    simp
  rw [hEq]

theorem prefixMemAt_mono {N : ℕ} (m : Fin N → Choice → ℝ) (y : Fin N → Choice)
    (hm : ∀ j : Fin N, 0 ≤ m j (y j)) {k₁ k₂ : ℕ} (hk : k₁ ≤ k₂) :
    prefixMemAt m y k₁ ≤ prefixMemAt m y k₂ := by
  unfold prefixMemAt
  apply Finset.sum_le_sum_of_subset_of_nonneg
  · intro j hj
    simp only [Finset.mem_filter, Finset.mem_univ, true_and] at hj ⊢
    exact lt_of_lt_of_le hj hk
  · intro j _ _
    exact hm j

/-- Total wall-time reoperation / dequant penalty `C(y) = ∑_i t_i(y_i)`. -/
def totalCost {N K : ℕ} (inst : ChainInstance N K) (y : Fin N → Choice) : ℝ :=
  ∑ i : Fin N, inst.t i (y i)

/-- Total additive approximation error `E(y) = ∑_i e_i(y_i)`. -/
def totalError {N K : ℕ} (inst : ChainInstance N K) (y : Fin N → Choice) : ℝ :=
  ∑ i : Fin N, inst.e i (y i)

/-- Storage prefix constraints of PC-MCK: `P_{i-1}(y) + a_i(y_i) ≤ M_i` for every stage `i`. -/
def MemFeasible {N K : ℕ} (inst : ChainInstance N K) (y : Fin N → Choice) : Prop :=
  ∀ i : Fin N, prefixMemAt inst.m y i.val + inst.a i (y i) ≤ inst.M i

/-- Full PC-MCK feasibility: storage prefix constraints AND additive approximation budget. -/
def Feasible {N K : ℕ} (inst : ChainInstance N K) (y : Fin N → Choice) : Prop :=
  MemFeasible inst y ∧ totalError inst y ≤ inst.E_max

/-- Global optimality of a schedule `y` among all feasible schedules in `Choice^N`. -/
def IsOptimal {N K : ℕ} (inst : ChainInstance N K) (y : Fin N → Choice) : Prop :=
  Feasible inst y ∧ ∀ z : Fin N → Choice, Feasible inst z → totalCost inst y ≤ totalCost inst z

/-- Non-negativity of persistent storage footprints. -/
def NonnegMem {N K : ℕ} (inst : ChainInstance N K) : Prop :=
  ∀ i : Fin N, ∀ c : Choice, 0 ≤ inst.m i c

/-- **(H1)** Class homogeneity: stages of the same class share `(m, a, t, e)`. -/
def H1 {N K : ℕ} (inst : ChainInstance N K) : Prop :=
  ∀ i j : Fin N, inst.cls i = inst.cls j →
    (∀ c : Choice, inst.m i c = inst.m j c) ∧
    (∀ c : Choice, inst.a i c = inst.a j c) ∧
    (∀ c : Choice, inst.t i c = inst.t j c) ∧
    (∀ c : Choice, inst.e i c = inst.e j c)

/-- **(H2)** Per-class non-increasing storage caps along chain order. -/
def H2 {N K : ℕ} (inst : ChainInstance N K) : Prop :=
  ∀ i j : Fin N, i < j → inst.cls i = inst.cls j → inst.M j ≤ inst.M i

/-- **(H2')** Alternative hypothesis: within each stage, `a(y)` is non-decreasing in `m(y)`
(no monotonicity condition on `M_i` required). -/
def H2' {N K : ℕ} (inst : ChainInstance N K) : Prop :=
  ∀ i : Fin N, ∀ c d : Choice, inst.m i c ≤ inst.m i d → inst.a i c ≤ inst.a i d

/-- **(H3)** Non-increasing net transient `a(y) - m(y)` as a function of persistent size `m(y)`. -/
def H3 {N K : ℕ} (inst : ChainInstance N K) : Prop :=
  ∀ i : Fin N, ∀ c d : Choice, inst.m i c < inst.m i d →
    inst.a i d - inst.m i d ≤ inst.a i c - inst.m i c

/-- Persistent-size monotonicity within every operator class (`m(y_i)` non-decreasing along each class). -/
def MonotoneMem {N K : ℕ} (inst : ChainInstance N K) (y : Fin N → Choice) : Prop :=
  ∀ i j : Fin N, i < j → inst.cls i = inst.cls j → inst.m i (y i) ≤ inst.m j (y j)

/-- Monotone threshold family `R ... R Q ... Q X ... X` within every operator class. -/
def IsThresholdSchedule {N K : ℕ} (cls : Fin N → Fin K) (y : Fin N → Choice) : Prop :=
  ∀ i j : Fin N, i < j → cls i = cls j → choiceRank (y i) ≤ choiceRank (y j)

/-- Same per-class choice counts between two schedules `y` and `y'`. -/
def SameClassCounts {N K : ℕ} (cls : Fin N → Fin K) (y y' : Fin N → Choice) : Prop :=
  ∀ k : Fin K, ∀ c : Choice,
    (Finset.univ.filter (fun i : Fin N => cls i = k ∧ y i = c)).card =
    (Finset.univ.filter (fun i : Fin N => cls i = k ∧ y' i = c)).card

end PureMathWave5.R1
