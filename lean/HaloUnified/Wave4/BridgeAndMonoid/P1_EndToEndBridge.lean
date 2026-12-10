import HaloUnified.Wave2.Statements.P1_BinPacking
import HaloUnified.Wave2.Proofs.P1_BinPacking
import Mathlib.Tactic

/-!
# P1 End-to-End Compression Bridge & Tightened Record Bound

Closes the missing end-to-end equivalence bridge in `P1_BinPacking`:
- `P1_OneRunExpandBridge`: one run of compressed Interval-Sweep (`isRunStep`) expands via
  `expandRecords` / `expandState` to the exact flat output of item-by-item `refRun`,
  preserving the state-representation invariant `Represents` (and `ValidISState`).
- `P1_ISRunAllExpandBridge`: inductive multi-run bridge connecting `isRunAll` to `refRunAll`
  for any valid run sequence (even without weight monotonicity).
- `P1_EndToEndPhaseSplitEqualsRefBFD`: composes `P1_ISRunAllExpandBridge` with
  `P1_PhaseSplitEquiv` (`psRunAll = isRunAll`) to prove that expanding the Phase-Split
  output records recovers the exact item-by-item REF-BFD bin assignments AND final bin
  residuals (`expandRecords (psRunAll C runs 0 ⟨0, [], []⟩).1 = (refRunAll C runs []).1`).
- `P1_RecordBound_Tight`: tightens `P1_RecordBound` from `D * (2 * Nat.log 2 (C + 1) + 2)`
  to the sharp bound `D * (2 * Nat.log 2 (C + 1) + 1)` by applying `log_halve` to `sp1`
  in both `isProcessFeasible` and `isOpenNew`.
-/

namespace Wave4BridgeAndMonoid.P1Bridge

open HaloUnified.Wave2.Statements.P1
open HaloUnified.Wave2.Proofs.P1

/-! ### 1. Multi-run REF-BFD and State Representation -/

/-- Multi-run item-by-item REF-BFD across a list of `(weight, multiplicity)` runs.
Returns `(assignedBinIndices, finalBins)`. -/
def refRunAll (C : Nat) : List (Nat × Nat) → List Nat → List Nat × List Nat
  | [], bins => ([], bins)
  | (w, n) :: runs, bins =>
    let (bs1, bins1) := refRun C w n bins
    let (bs2, bins2) := refRunAll C runs bins1
    (bs1 ++ bs2, bins2)

/-- Validity invariant on an `ISState`: intervals are pairwise disjoint, nonempty,
inside `[0, nextBin)`, and completely cover `[0, nextBin)`. -/
def ValidISState (st : ISState) : Prop :=
  DJ st.nextBin st.intervals ∧
  ∀ i < st.nextBin, ∃ iv ∈ st.intervals, iv.lo ≤ i ∧ i < iv.hi

/-- Canonical expansion of an `ISState` into a flat residual array of length `st.nextBin`. -/
def expandState (st : ISState) : List Nat :=
  (List.range st.nextBin).map (fun i =>
    match st.intervals.find? (fun iv => decide (iv.lo ≤ i ∧ i < iv.hi)) with
    | some iv => iv.res
    | none => 0)

/-- Relation stating that compressed interval state `st` faithfully represents the flat
residual array `bins`. -/
def Represents (st : ISState) (bins : List Nat) : Prop :=
  bins.length = st.nextBin ∧
  DJ st.nextBin st.intervals ∧
  (∀ iv ∈ st.intervals, ∀ i, iv.lo ≤ i → i < iv.hi → bins[i]? = some iv.res) ∧
  (∀ i < bins.length, ∃ iv ∈ st.intervals, iv.lo ≤ i ∧ i < iv.hi)

theorem DJ_unique_interval {nb i : Nat} {ivs : List Interval} (hdj : DJ nb ivs)
    {iv₁ iv₂ : Interval} (h1 : iv₁ ∈ ivs) (h2 : iv₂ ∈ ivs)
    (hi1 : iv₁.lo ≤ i ∧ i < iv₁.hi) (hi2 : iv₂.lo ≤ i ∧ i < iv₂.hi) :
    iv₁ = iv₂ := by
  by_contra hne
  have hdj12 : Dj iv₁ iv₂ := hdj.2.forall h1 h2 hne
  unfold Dj at hdj12
  omega

theorem expandState_length (st : ISState) : (expandState st).length = st.nextBin := by
  simp [expandState]

theorem expandState_getElem?_of_valid {st : ISState} (hv : ValidISState st)
    {iv : Interval} (hiv : iv ∈ st.intervals) {i : Nat} (hlo : iv.lo ≤ i) (hhi : i < iv.hi) :
    (expandState st)[i]? = some iv.res := by
  have hib : i < st.nextBin := lt_of_lt_of_le hhi (hv.1.1 iv hiv).2
  unfold expandState
  rw [List.getElem?_map, List.getElem?_range hib]
  simp only [Option.map_some]
  cases hfind : st.intervals.find? (fun x => decide (x.lo ≤ i ∧ i < x.hi)) with
  | none =>
    have hnone := List.find?_eq_none.1 hfind iv hiv
    simp [hlo, hhi] at hnone
  | some iv' =>
    have hmem' : iv' ∈ st.intervals := List.mem_of_find?_eq_some hfind
    have hpred' := List.find?_some hfind
    simp only [decide_eq_true_eq] at hpred'
    have heq : iv' = iv := DJ_unique_interval hv.1 hmem' hiv hpred' ⟨hlo, hhi⟩
    subst heq
    rfl

theorem represents_expandState {st : ISState} (hv : ValidISState st) :
    Represents st (expandState st) := by
  refine ⟨expandState_length st, hv.1, ?_, ?_⟩
  · intro iv hiv i hlo hhi
    exact expandState_getElem?_of_valid hv hiv hlo hhi
  · intro i hi
    rw [expandState_length] at hi
    exact hv.2 i hi

theorem eq_expandState_of_represents {st : ISState} {bins : List Nat} (hrep : Represents st bins) :
    bins = expandState st := by
  have hlen : bins.length = st.nextBin := hrep.1
  have hv : ValidISState st := ⟨hrep.2.1, fun i hi => hrep.2.2.2 i (by omega)⟩
  apply List.ext_getElem?
  intro i
  by_cases hi : i < st.nextBin
  · obtain ⟨iv, hiv, hlo, hhi⟩ := hv.2 i hi
    rw [hrep.2.2.1 iv hiv i hlo hhi, expandState_getElem?_of_valid hv hiv hlo hhi]
  · have h1 : bins.length ≤ i := by omega
    have h2 : (expandState st).length ≤ i := by rw [expandState_length]; omega
    rw [List.getElem?_eq_none h1, List.getElem?_eq_none h2]

theorem represents_iff_valid_and_eq {st : ISState} {bins : List Nat} :
    Represents st bins ↔ ValidISState st ∧ bins = expandState st := by
  constructor
  · intro h
    have hlen : bins.length = st.nextBin := h.1
    exact ⟨⟨h.2.1, fun i hi => h.2.2.2 i (by omega)⟩, eq_expandState_of_represents h⟩
  · rintro ⟨hv, rfl⟩
    exact represents_expandState hv

theorem represents_perm {nb : Nat} {ivs₁ ivs₂ : List Interval} {bins : List Nat}
    (hp : ivs₁.Perm ivs₂) (hrep : Represents ⟨nb, ivs₁⟩ bins) :
    Represents ⟨nb, ivs₂⟩ bins := by
  refine ⟨hrep.1, DJ_perm hp hrep.2.1, ?_, ?_⟩
  · intro iv hiv i hlo hhi
    exact hrep.2.2.1 iv (hp.mem_iff.2 hiv) i hlo hhi
  · intro i hi
    obtain ⟨iv, hiv, h1, h2⟩ := hrep.2.2.2 i hi
    exact ⟨iv, hp.mem_iff.1 hiv, h1, h2⟩

theorem expandState_perm {nb : Nat} {ivs₁ ivs₂ : List Interval}
    (hp : ivs₁.Perm ivs₂) (hv : ValidISState ⟨nb, ivs₁⟩) :
    expandState ⟨nb, ivs₂⟩ = expandState ⟨nb, ivs₁⟩ := by
  have h1 : Represents ⟨nb, ivs₁⟩ (expandState ⟨nb, ivs₁⟩) := represents_expandState hv
  have h2 : Represents ⟨nb, ivs₂⟩ (expandState ⟨nb, ivs₁⟩) := represents_perm hp h1
  exact (eq_expandState_of_represents h2).symm

theorem validISState_empty : ValidISState ⟨0, []⟩ := by
  refine ⟨⟨by simp, by simp⟩, by intro i hi; simp at hi⟩

theorem represents_empty : Represents ⟨0, []⟩ [] := by
  refine ⟨rfl, ⟨by simp, by simp⟩, by simp, by simp⟩

/-! ### 2. Interval-to-Pair Expansion & `IsFeas` Bridge -/

/-- Expand a contiguous block of `L` bins starting at `lo` with residual `res` into `(idx, res)` pairs. -/
def rangePairs (lo L res : Nat) : List (Nat × Nat) :=
  (List.range L).map (fun d => (lo + d, res))

/-- Expand a contiguous block of `L` bins starting at `lo` with multiplicity `q` into bin indices. -/
def rangeReps (lo L q : Nat) : List Nat :=
  (List.range L).flatMap (fun d => List.replicate q (lo + d))

/-- Expand an interval into its `(binIdx, res)` pairs. -/
def expandIntervalPairs (iv : Interval) : List (Nat × Nat) :=
  rangePairs iv.lo (iv.hi - iv.lo) iv.res

/-- Expand a list of intervals into a flat list of `(binIdx, res)` pairs. -/
def expandIntervalsPairs (ivs : List Interval) : List (Nat × Nat) :=
  ivs.flatMap expandIntervalPairs

theorem expandRecord_eq_rangeReps (rec : Record) :
    expandRecord rec = rangeReps rec.lo (rec.hi - rec.lo) rec.q := rfl

theorem rangePairs_zero (lo res : Nat) : rangePairs lo 0 res = [] := rfl

theorem rangePairs_succ (lo L res : Nat) :
    rangePairs lo (L + 1) res = (lo, res) :: rangePairs (lo + 1) L res := by
  unfold rangePairs
  rw [List.range_succ_eq_map]
  simp only [List.map_cons, Nat.add_zero, List.map_map, Function.comp_def]
  congr 1
  apply List.map_congr_left
  intro d _
  ext; (dsimp; omega); rfl

theorem rangePairs_add (lo a b res : Nat) :
    rangePairs lo (a + b) res = rangePairs lo a res ++ rangePairs (lo + a) b res := by
  induction a generalizing lo with
  | zero => simp [rangePairs_zero]
  | succ a ih =>
    rw [Nat.succ_add, rangePairs_succ, rangePairs_succ, List.cons_append, ih (lo + 1)]
    have h : lo + 1 + a = lo + (a + 1) := by omega
    rw [h]

theorem rangeReps_zero (lo q : Nat) : rangeReps lo 0 q = [] := rfl

theorem rangeReps_succ (lo L q : Nat) :
    rangeReps lo (L + 1) q = List.replicate q lo ++ rangeReps (lo + 1) L q := by
  unfold rangeReps
  rw [List.range_succ_eq_map]
  simp only [List.flatMap_cons, Nat.add_zero, List.flatMap_map]
  congr 1
  apply List.flatMap_congr
  intro d _
  have : lo + (d + 1) = lo + 1 + d := by omega
  rw [this]

theorem rangeReps_length (lo L q : Nat) : (rangeReps lo L q).length = L * q := by
  induction L generalizing lo with
  | zero => simp [rangeReps_zero]
  | succ L ih =>
    rw [rangeReps_succ, List.length_append, List.length_replicate, ih, Nat.succ_mul]
    omega

theorem mem_rangePairs {lo L res : Nat} {p : Nat × Nat} :
    p ∈ rangePairs lo L res ↔ lo ≤ p.1 ∧ p.1 < lo + L ∧ p.2 = res := by
  unfold rangePairs
  simp only [List.mem_map, List.mem_range]
  constructor
  · rintro ⟨d, hd, rfl⟩
    exact ⟨by omega, by omega, rfl⟩
  · rintro ⟨h1, h2, h3⟩
    refine ⟨p.1 - lo, by omega, ?_⟩
    ext <;> dsimp <;> omega

theorem mem_expandIntervalPairs {iv : Interval} {p : Nat × Nat} :
    p ∈ expandIntervalPairs iv ↔ iv.lo ≤ p.1 ∧ p.1 < iv.hi ∧ p.2 = iv.res := by
  unfold expandIntervalPairs
  rw [mem_rangePairs]
  by_cases h : iv.lo ≤ iv.hi
  · have : iv.lo + (iv.hi - iv.lo) = iv.hi := by omega
    rw [this]
  · have : iv.hi - iv.lo = 0 := by omega
    rw [this]
    constructor <;> (intro h'; omega)

theorem mem_expandIntervalsPairs {ivs : List Interval} {p : Nat × Nat} :
    p ∈ expandIntervalsPairs ivs ↔
      ∃ iv ∈ ivs, iv.lo ≤ p.1 ∧ p.1 < iv.hi ∧ p.2 = iv.res := by
  unfold expandIntervalsPairs
  simp only [List.mem_flatMap, mem_expandIntervalPairs]

theorem pairwise_rangePairs (lo L res : Nat) : (rangePairs lo L res).Pairwise klt := by
  induction L generalizing lo with
  | zero => simp [rangePairs_zero]
  | succ L ih =>
    rw [rangePairs_succ, List.pairwise_cons]
    refine ⟨?_, ih (lo + 1)⟩
    intro p hp
    rw [mem_rangePairs] at hp
    unfold klt
    right
    exact ⟨hp.2.2.symm, by omega⟩

theorem pairwise_expandIntervalsPairs {ivs : List Interval}
    (hsort : ivs.Pairwise (fun a b => a.lexLe b = true))
    (hdj : ivs.Pairwise Dj)
    (hne : ∀ iv ∈ ivs, iv.lo < iv.hi) :
    (expandIntervalsPairs ivs).Pairwise klt := by
  induction ivs with
  | nil => simp [expandIntervalsPairs]
  | cons iv rest ih =>
    rw [List.pairwise_cons] at hsort hdj
    have hiv : iv.lo < iv.hi := hne iv (by simp)
    have hrest : ∀ x ∈ rest, x.lo < x.hi := fun x hx => hne x (by simp [hx])
    change (expandIntervalPairs iv ++ expandIntervalsPairs rest).Pairwise klt
    rw [List.pairwise_append]
    refine ⟨pairwise_rangePairs _ _ _, ih hsort.2 hdj.2 hrest, ?_⟩
    intro a ha b hb
    rw [mem_expandIntervalPairs] at ha
    rw [mem_expandIntervalsPairs] at hb
    obtain ⟨iv', hiv', hb1, hb2, hb3⟩ := hb
    have hlex := (lexLe_iff iv iv').1 (hsort.1 iv' hiv')
    have hdj' := hdj.1 iv' hiv'
    have hiv'ne := hrest iv' hiv'
    unfold Dj at hdj'
    unfold klt
    omega

theorem isFeas_expandIntervalsPairs {w : Nat} {st : ISState} {bins : List Nat}
    (hrep : Represents st bins) :
    IsFeas w (expandIntervalsPairs (feasS w st.intervals)) bins := by
  have hperm := feas_infeas_perm w st.intervals
  have hdjF : DJ st.nextBin (feasS w st.intervals ++ infeasL w st.intervals) :=
    DJ_perm hperm.symm hrep.2.1
  have hdjS : (feasS w st.intervals).Pairwise Dj := (List.pairwise_append.1 hdjF.2).1
  have hneS : ∀ iv ∈ feasS w st.intervals, iv.lo < iv.hi := fun iv hiv =>
    (hdjF.1 iv (List.mem_append_left _ hiv)).1
  refine ⟨pairwise_expandIntervalsPairs (feasS_sorted w st.intervals) hdjS hneS, ?_⟩
  intro p
  rw [mem_expandIntervalsPairs]
  constructor
  · rintro ⟨iv, hiv, h1, h2, h3⟩
    have hiv' : iv ∈ st.intervals.filter (fun x => decide (w ≤ x.res)) :=
      (feasS_perm w st.intervals).mem_iff.1 hiv
    rw [List.mem_filter] at hiv'
    have hbin := hrep.2.2.1 iv hiv'.1 p.1 h1 h2
    refine ⟨by rw [h3]; exact hbin, ?_⟩
    simp only [decide_eq_true_eq] at hiv'
    omega
  · rintro ⟨hbin, hw⟩
    have hlt : p.1 < bins.length := (List.getElem?_eq_some_iff.1 hbin).1
    obtain ⟨iv, hiv, h1, h2⟩ := hrep.2.2.2 p.1 hlt
    have hbin2 := hrep.2.2.1 iv hiv p.1 h1 h2
    rw [hbin] at hbin2
    injection hbin2 with hres
    refine ⟨iv, ?_, h1, h2, hres⟩
    rw [(feasS_perm w st.intervals).mem_iff, List.mem_filter]
    exact ⟨hiv, by simp [← hres, hw]⟩

/-! ### 3. Range Updates & `sweepFeasible` on Expanded Intervals -/

/-- Set `L` consecutive entries starting at `lo` in `bins` to `v`. -/
def setRange (bins : List Nat) (lo : Nat) : Nat → Nat → List Nat
  | 0, _ => bins
  | L + 1, v => setRange (bins.set lo v) (lo + 1) L v

theorem setRange_length (bins : List Nat) (lo L v : Nat) :
    (setRange bins lo L v).length = bins.length := by
  induction L generalizing lo bins with
  | zero => rfl
  | succ L ih =>
    simp only [setRange, ih, List.length_set]

theorem setRange_getElem?_out (bins : List Nat) (lo L v : Nat) :
    ∀ i, (i < lo ∨ lo + L ≤ i) → (setRange bins lo L v)[i]? = bins[i]? := by
  induction L generalizing lo bins with
  | zero => intro i _; rfl
  | succ L ih =>
    intro i hout
    simp only [setRange]
    rw [ih (bins.set lo v) (lo + 1) i (by omega), List.getElem?_set_ne (by omega)]

theorem setRange_getElem?_in (bins : List Nat) (lo L v : Nat) :
    ∀ i, lo ≤ i → i < lo + L → i < bins.length → (setRange bins lo L v)[i]? = some v := by
  induction L generalizing lo bins with
  | zero => intro i h1 h2 _; omega
  | succ L ih =>
    intro i h1 h2 hlt
    simp only [setRange]
    by_cases hi : i = lo
    · subst hi
      rw [setRange_getElem?_out (bins.set i v) (i + 1) L v i (by omega),
        List.getElem?_set_self hlt]
    · exact ih (bins.set lo v) (lo + 1) i (by omega) (by omega) (by rw [List.length_set]; exact hlt)

theorem sub_div_mul_eq_mod (r w : Nat) : r - (r / w) * w = r % w := by
  have h := Nat.div_add_mod r w
  rw [Nat.mul_comm] at h
  omega

/-- Full consumption of a contiguous interval `rangePairs lo L res` by `sweepFeasible`. -/
theorem sweepFeasible_rangePairs_full {w res : Nat} (hw : 1 ≤ w) (hr : w ≤ res) :
    ∀ (L lo n : Nat) (restF : List (Nat × Nat)) (bins : List Nat),
      L * (res / w) ≤ n →
      sweepFeasible w n (rangePairs lo L res ++ restF) bins =
        (rangeReps lo L (res / w) ++
            (sweepFeasible w (n - L * (res / w)) restF (setRange bins lo L (res % w))).1,
          (sweepFeasible w (n - L * (res / w)) restF (setRange bins lo L (res % w))).2) := by
  intro L
  induction L with
  | zero =>
    intro lo n restF bins _
    simp [rangePairs_zero, rangeReps_zero, setRange]
  | succ L ih =>
    intro lo n restF bins hle
    have hqpos : 1 ≤ res / w := Nat.div_pos hr (by omega)
    have hn0 : n ≠ 0 := by
      have : 1 * (res / w) ≤ (L + 1) * (res / w) := Nat.mul_le_mul_right _ (by omega)
      omega
    rw [rangePairs_succ, List.cons_append, sweepFeasible]
    on_goal 2 => exact hn0
    by_cases hnq : n ≤ res / w
    · have hL0 : L = 0 := by
        by_contra hL
        have h1 : 2 ≤ L + 1 := by omega
        have h2 : 2 * (res / w) ≤ (L + 1) * (res / w) := Nat.mul_le_mul_right _ h1
        omega
      subst hL0
      have hneq : n = res / w := by omega
      subst hneq
      simp only [hnq, ite_true, Nat.zero_add, Nat.one_mul, Nat.sub_self, sweepFeasible_zero,
        rangeReps_succ, rangeReps_zero, List.append_nil, setRange, sub_div_mul_eq_mod]
    · simp only [hnq, ite_false, sub_div_mul_eq_mod]
      have hle' : L * (res / w) ≤ n - res / w := by
        rw [Nat.succ_mul] at hle
        omega
      rw [ih (lo + 1) (n - res / w) restF (bins.set lo (res % w)) hle']
      have hsub : n - res / w - L * (res / w) = n - (L + 1) * (res / w) := by
        rw [Nat.succ_mul]
        omega
      rw [hsub]
      simp only [rangeReps_succ, setRange, List.append_assoc]

theorem expandRecords_splitRecs (off lo q n : Nat) :
    expandRecords (splitRecs off lo q n) =
      rangeReps lo (n / q) q ++ (if n % q > 0 then List.replicate (n % q) (lo + n / q) else []) := by
  unfold splitRecs expandRecords
  rw [List.flatMap_append]
  congr 1
  · split_ifs with hf
    · simp [expandRecord, rangeReps]
    · have hf0 : n / q = 0 := Nat.eq_zero_of_not_pos hf
      simp [hf0, rangeReps_zero]
  · split_ifs with hk
    · simp [expandRecord]
    · simp

/-- Partial consumption of a contiguous interval `rangePairs lo L res` when `n < L * (res / w)`. -/
theorem sweepFeasible_rangePairs_partial {w res : Nat} (hw : 1 ≤ w) (hr : w ≤ res)
    {L lo n : Nat} {restF : List (Nat × Nat)} {bins : List Nat} (hlt : n < L * (res / w)) :
    sweepFeasible w n (rangePairs lo L res ++ restF) bins =
      (rangeReps lo (n / (res / w)) (res / w) ++
          (if n % (res / w) > 0 then List.replicate (n % (res / w)) (lo + n / (res / w)) else []),
        if n % (res / w) > 0 then
          (setRange bins lo (n / (res / w)) (res % w)).set
            (lo + n / (res / w)) (res - n % (res / w) * w)
        else
          setRange bins lo (n / (res / w)) (res % w)) := by
  have hqpos : 0 < res / w := Nat.div_pos hr (by omega)
  have hf_lt : n / (res / w) < L := Nat.div_lt_of_lt_mul (by rw [Nat.mul_comm]; exact hlt)
  have hLsplit : L = n / (res / w) + (L - n / (res / w)) := by omega
  have hfq_le : n / (res / w) * (res / w) ≤ n := Nat.div_mul_le_self n (res / w)
  have hsub_mod : n - n / (res / w) * (res / w) = n % (res / w) := sub_div_mul_eq_mod n (res / w)
  conv_lhs => rw [hLsplit, rangePairs_add, List.append_assoc]
  rw [sweepFeasible_rangePairs_full hw hr (n / (res / w)) lo n _ bins hfq_le, hsub_mod]
  by_cases hk : n % (res / w) > 0
  · have hrem_pos : L - n / (res / w) = (L - n / (res / w) - 1) + 1 := by omega
    have hk_ne : n % (res / w) ≠ 0 := by omega
    have hk_le : n % (res / w) ≤ res / w := le_of_lt (Nat.mod_lt n hqpos)
    rw [hrem_pos, rangePairs_succ, List.cons_append, sweepFeasible]
    on_goal 2 => exact hk_ne
    simp [hk, hk_le]
  · have hk0 : n % (res / w) = 0 := by omega
    simp [hk0, sweepFeasible_zero]

/-! ### 4. Bridging `isProcessFeasible` and `sweepFeasible` -/

theorem expandIntervalsPairs_cons (iv : Interval) (rest : List Interval) :
    expandIntervalsPairs (iv :: rest) = expandIntervalPairs iv ++ expandIntervalsPairs rest := rfl

theorem PF_bridge {w : Nat} (hw : 1 ≤ w) :
    ∀ (S : List Interval) (off n : Nat) (bins : List Nat),
      (∀ iv ∈ S, iv.lo < iv.hi ∧ iv.hi ≤ bins.length ∧ w ≤ iv.res) →
      S.Pairwise Dj →
      (∀ iv ∈ S, ∀ i, iv.lo ≤ i → i < iv.hi → bins[i]? = some iv.res) →
      let pf := isProcessFeasible w off n S
      let sf := sweepFeasible w n (expandIntervalsPairs S) bins
      expandRecords pf.1 = sf.1 ∧
      sf.1.length + pf.2.2.2 = n ∧
      sf.2.length = bins.length ∧
      (∀ iv ∈ pf.2.1, ∀ i, iv.lo ≤ i → i < iv.hi → sf.2[i]? = some iv.res) ∧
      (∀ i, (∀ iv ∈ S, ¬ (iv.lo ≤ i ∧ i < iv.hi)) → sf.2[i]? = bins[i]?) ∧
      (∀ i, (∃ iv ∈ S, iv.lo ≤ i ∧ i < iv.hi) → ∃ iv ∈ pf.2.1, iv.lo ≤ i ∧ i < iv.hi) := by
  intro S
  induction S with
  | nil =>
    intro off n bins _ _ _
    simp [PF_nil, expandIntervalsPairs, sweepFeasible_nil, expandRecords]
  | cons iv rest ih =>
    intro off n bins hS hDj hbins
    rw [List.pairwise_cons] at hDj
    have hiv := hS iv (by simp)
    have hrest : ∀ x ∈ rest, x.lo < x.hi ∧ x.hi ≤ bins.length ∧ w ≤ x.res :=
      fun x hx => hS x (by simp [hx])
    by_cases hn : n = 0
    · subst hn
      simp only [PF_zero, sweepFeasible_zero, expandRecords, List.flatMap_nil, List.length_nil,
        Nat.zero_add, true_and]
      exact ⟨hbins, fun _ _ => trivial, fun i hi => hi⟩
    · have hpf := PF_cons (w := w) (off := off) (iv := iv) (rest := rest) hn
      have hcap_ne : (iv.hi - iv.lo) * (iv.res / w) ≠ 0 := cap_ne_zero hw hiv.1 hiv.2.2
      by_cases hle : (iv.hi - iv.lo) * (iv.res / w) ≤ n
      · simp only [hcap_ne, hle, ite_false, ite_true] at hpf
        dsimp only
        rw [hpf, expandIntervalsPairs_cons, expandIntervalPairs]
        rw [sweepFeasible_rangePairs_full hw hiv.2.2 (iv.hi - iv.lo) iv.lo n
            (expandIntervalsPairs rest) bins hle]
        set bins1 := setRange bins iv.lo (iv.hi - iv.lo) (iv.res % w)
        have hlen1 : bins1.length = bins.length := setRange_length _ _ _ _
        have hrest1 : ∀ x ∈ rest, x.lo < x.hi ∧ x.hi ≤ bins1.length ∧ w ≤ x.res := by
          intro x hx; have := hrest x hx; exact ⟨this.1, by omega, this.2.2⟩
        have hbins1_rest : ∀ x ∈ rest, ∀ i, x.lo ≤ i → i < x.hi → bins1[i]? = some x.res := by
          intro x hx i h1 h2
          have hdjx : Dj iv x := hDj.1 x hx
          unfold Dj at hdjx
          rw [setRange_getElem?_out bins iv.lo (iv.hi - iv.lo) (iv.res % w) i (by omega)]
          exact hbins x (by simp [hx]) i h1 h2
        obtain ⟨ih1, ih2, ih3, ih4, ih5, ih6⟩ :=
          ih (off + (iv.hi - iv.lo) * (iv.res / w)) (n - (iv.hi - iv.lo) * (iv.res / w))
            bins1 hrest1 hDj.2 hbins1_rest
        dsimp only at ih1 ih2 ih3 ih4 ih5 ih6 ⊢
        refine ⟨?_, ?_, ?_, ?_, ?_, ?_⟩
        · simp only [expandRecords, List.flatMap_cons, expandRecord_eq_rangeReps, ← ih1]
        · rw [List.length_append, rangeReps_length]
          omega
        · omega
        · intro x hx i h1 h2
          rcases List.mem_cons.1 hx with rfl | hx
          · dsimp only at h1 h2 ⊢
            have hout : ∀ y ∈ rest, ¬ (y.lo ≤ i ∧ i < y.hi) := by
              intro y hy
              have hdjy : Dj iv y := hDj.1 y hy
              unfold Dj at hdjy
              omega
            rw [ih5 i hout]
            exact setRange_getElem?_in bins iv.lo (iv.hi - iv.lo) (iv.res % w) i h1 (by omega)
              (by omega)
          · exact ih4 x hx i h1 h2
        · intro i hout
          have hout_iv : ¬ (iv.lo ≤ i ∧ i < iv.hi) := hout iv (by simp)
          have hout_rest : ∀ y ∈ rest, ¬ (y.lo ≤ i ∧ i < y.hi) := fun y hy => hout y (by simp [hy])
          rw [ih5 i hout_rest]
          exact setRange_getElem?_out bins iv.lo (iv.hi - iv.lo) (iv.res % w) i (by omega)
        · intro i ⟨x, hx, h1, h2⟩
          rcases List.mem_cons.1 hx with hxeq | hx
          · subst hxeq
            exact ⟨⟨x.lo, x.hi, x.res % w⟩, by simp, h1, h2⟩
          · obtain ⟨y, hy, hy1, hy2⟩ := ih6 i ⟨x, hx, h1, h2⟩
            exact ⟨y, by simp [hy], hy1, hy2⟩
      · simp only [hcap_ne, hle, ite_false] at hpf
        dsimp only
        rw [hpf, expandIntervalsPairs_cons, expandIntervalPairs]
        have hlt : n < (iv.hi - iv.lo) * (iv.res / w) := by omega
        rw [sweepFeasible_rangePairs_partial hw hiv.2.2 hlt]
        have hqpos : 0 < iv.res / w := Nat.div_pos hiv.2.2 (by omega)
        have hf_ge : 0 ≤ n / (iv.res / w) := Nat.zero_le _
        have hf_lt : n / (iv.res / w) < iv.hi - iv.lo :=
          Nat.div_lt_of_lt_mul (by rw [Nat.mul_comm]; exact hlt)
        have hlen1 : (setRange bins iv.lo (n / (iv.res / w)) (iv.res % w)).length = bins.length :=
          setRange_length _ _ _ _
        refine ⟨?_, ?_, ?_, ?_, ?_, ?_⟩
        · exact expandRecords_splitRecs off iv.lo (iv.res / w) n
        · rw [List.length_append, rangeReps_length, Nat.add_zero]
          have hdiv := Nat.div_add_mod n (iv.res / w)
          split_ifs with hk
          · rw [List.length_replicate, Nat.mul_comm]
            omega
          · have hk0 : n % (iv.res / w) = 0 := Nat.eq_zero_of_not_pos hk
            rw [List.length_nil, Nat.mul_comm]
            omega
        · split_ifs
          · rw [List.length_set, hlen1]
          · exact hlen1
        · intro x hx i h1 h2
          simp only [List.mem_append] at hx
          rcases hx with ((hx | hx) | hx) | hx
          · unfold sp1 at hx
            split_ifs at hx with hf
            · simp only [List.mem_singleton] at hx; subst hx
              dsimp only at h1 h2 ⊢
              split_ifs with hk
              · rw [List.getElem?_set_ne (by omega)]
                exact setRange_getElem?_in bins iv.lo (n / (iv.res / w)) (iv.res % w) i h1 h2
                  (by omega)
              · exact setRange_getElem?_in bins iv.lo (n / (iv.res / w)) (iv.res % w) i h1 h2
                  (by omega)
            · simp at hx
          · unfold sp2 at hx
            split_ifs at hx with hk
            · simp only [List.mem_singleton] at hx; subst hx
              dsimp only at h1 h2 ⊢
              have hi_eq : i = iv.lo + n / (iv.res / w) := by omega
              subst hi_eq
              simp only [hk, ite_true]
              exact List.getElem?_set_self (by omega)
            · simp at hx
          · unfold sp3 at hx
            by_cases hk : n % (iv.res / w) > 0
            · simp only [hk, ite_true] at hx ⊢
              split_ifs at hx with ht
              · simp only [List.mem_singleton] at hx; subst hx
                dsimp only at h1 h2 ⊢
                rw [List.getElem?_set_ne (by omega),
                  setRange_getElem?_out bins iv.lo (n / (iv.res / w)) (iv.res % w) i (by omega)]
                exact hbins iv (by simp) i (by omega) h2
              · simp at hx
            · simp only [hk, ite_false, Nat.add_zero] at hx ⊢
              split_ifs at hx with ht
              · simp only [List.mem_singleton] at hx; subst hx
                dsimp only at h1 h2 ⊢
                rw [setRange_getElem?_out bins iv.lo (n / (iv.res / w)) (iv.res % w) i (by omega)]
                exact hbins iv (by simp) i (by omega) h2
              · simp at hx
          · have hdjx : Dj iv x := hDj.1 x hx
            unfold Dj at hdjx
            split_ifs with hk
            · rw [List.getElem?_set_ne (by omega),
                setRange_getElem?_out bins iv.lo (n / (iv.res / w)) (iv.res % w) i (by omega)]
              exact hbins x (by simp [hx]) i h1 h2
            · rw [setRange_getElem?_out bins iv.lo (n / (iv.res / w)) (iv.res % w) i (by omega)]
              exact hbins x (by simp [hx]) i h1 h2
        · intro i hout
          have hout_iv : ¬ (iv.lo ≤ i ∧ i < iv.hi) := hout iv (by simp)
          split_ifs with hk
          · rw [List.getElem?_set_ne (by omega),
              setRange_getElem?_out bins iv.lo (n / (iv.res / w)) (iv.res % w) i (by omega)]
          · exact setRange_getElem?_out bins iv.lo (n / (iv.res / w)) (iv.res % w) i (by omega)
        · intro i ⟨x, hx, h1, h2⟩
          rcases List.mem_cons.1 hx with hxeq | hx
          · subst hxeq
            by_cases hi1 : i < x.lo + n / (x.res / w)
            · refine ⟨⟨x.lo, x.lo + n / (x.res / w), x.res % w⟩, ?_, h1, hi1⟩
              have hf : n / (x.res / w) > 0 := by omega
              simp [sp1, hf]
            · by_cases hk : n % (x.res / w) > 0
              · by_cases hi2 : i = x.lo + n / (x.res / w)
                · refine ⟨⟨x.lo + n / (x.res / w), x.lo + n / (x.res / w) + 1,
                      x.res - n % (x.res / w) * w⟩, ?_, by dsimp; omega, by dsimp; omega⟩
                  simp [sp2, hk]
                · refine ⟨⟨x.lo + n / (x.res / w) + 1, x.hi, x.res⟩, ?_, by dsimp; omega, h2⟩
                  have ht : x.lo + n / (x.res / w) + 1 < x.hi := by omega
                  simp [sp3, hk, ht]
              · refine ⟨⟨x.lo + n / (x.res / w), x.hi, x.res⟩, ?_, by dsimp; omega, h2⟩
                have ht : x.lo + n / (x.res / w) < x.hi := by omega
                simp [sp3, hk, ht]
          · exact ⟨x, by simp [hx], h1, h2⟩

/-! ### 5. Bridging `isOpenNew` and `sweepNewBins` -/

/-- Exact residual list appended by `sweepNewBins C w rem`. -/
def newBinsList (C w rem : Nat) : List Nat :=
  List.replicate (rem / (C / w)) (C % w) ++
  (if rem % (C / w) > 0 then [C - (rem % (C / w)) * w] else [])

theorem newBinsList_length (C w rem : Nat) :
    (newBinsList C w rem).length = rem / (C / w) + (if rem % (C / w) > 0 then 1 else 0) := by
  unfold newBinsList
  rw [List.length_append, List.length_replicate]
  split_ifs <;> simp

theorem sweepNewBins_closed_form {C w : Nat} (hw : 1 ≤ w) (hC : w ≤ C) :
    ∀ (rem : Nat) (bins : List Nat),
      sweepNewBins C w rem bins =
        (rangeReps bins.length (rem / (C / w)) (C / w) ++
            (if rem % (C / w) > 0 then
              List.replicate (rem % (C / w)) (bins.length + rem / (C / w))
            else []),
          bins ++ newBinsList C w rem) := by
  intro rem
  induction rem using Nat.strong_induction_on with
  | ind rem ih =>
    intro bins
    have hqpos : 0 < C / w := Nat.div_pos hC (by omega)
    have hqne : C / w ≠ 0 := by omega
    cases rem with
    | zero =>
      simp [sweepNewBins_zero, rangeReps_zero, newBinsList]
    | succ m =>
      rw [sweepNewBins]
      simp only [hqne, dite_false]
      by_cases hle : m + 1 ≤ C / w
      · simp only [hle, ite_true]
        by_cases heq : m + 1 = C / w
        · have hdiv : (m + 1) / (C / w) = 1 := by rw [heq, Nat.div_self hqpos]
          have hmod : (m + 1) % (C / w) = 0 := by rw [heq, Nat.mod_self]
          unfold newBinsList
          rw [hdiv, hmod]
          simp only [gt_iff_lt, Nat.lt_irrefl, ite_false, List.append_nil,
            rangeReps_succ, rangeReps_zero, List.replicate_one, heq,
            sub_div_mul_eq_mod]
        · have hlt : m + 1 < C / w := by omega
          have hdiv : (m + 1) / (C / w) = 0 := Nat.div_eq_of_lt hlt
          have hmod : (m + 1) % (C / w) = m + 1 := Nat.mod_eq_of_lt hlt
          unfold newBinsList
          rw [hdiv, hmod]
          simp [rangeReps_zero]
      · simp only [hle, ite_false, sub_div_mul_eq_mod]
        set rem' := m + 1 - C / w
        have hlt_rem : rem' < m + 1 := by omega
        rw [ih rem' hlt_rem (bins ++ [C % w])]
        have hdiv : (m + 1) / (C / w) = rem' / (C / w) + 1 := by
          have := Nat.div_eq_sub_div hqpos (by omega : C / w ≤ m + 1)
          omega
        have hmod : (m + 1) % (C / w) = rem' % (C / w) := by
          have := Nat.mod_eq_sub_mod (by omega : C / w ≤ m + 1)
          exact this
        simp only [List.length_append, List.length_singleton]
        congr 1
        · rw [hdiv, hmod, rangeReps_succ, List.append_assoc]
          congr 2
          split_ifs with hk
          · congr 1; omega
          · rfl
        · unfold newBinsList
          rw [hdiv, hmod, List.append_assoc]
          simp [List.replicate_succ]

theorem ON_bridge {C w : Nat} (hw : 1 ≤ w) (hC : w ≤ C) (off rem : Nat) (bins : List Nat) :
    let on := isOpenNew C w off rem bins.length
    let sn := sweepNewBins C w rem bins
    expandRecords on.1 = sn.1 ∧
    sn.2.length = on.2.2.2 ∧
    (∀ i < bins.length, sn.2[i]? = bins[i]?) ∧
    (∀ iv ∈ on.2.1, ∀ i, iv.lo ≤ i → i < iv.hi → sn.2[i]? = some iv.res) ∧
    (∀ i, bins.length ≤ i → i < on.2.2.2 → ∃ iv ∈ on.2.1, iv.lo ≤ i ∧ i < iv.hi) := by
  have hqpos : 0 < C / w := Nat.div_pos hC (by omega)
  have hqne : C / w ≠ 0 := by omega
  rw [ON_eq, sweepNewBins_closed_form hw hC rem bins]
  by_cases hrem : rem = 0
  · subst hrem
    simp [expandRecords, rangeReps_zero, newBinsList]
  · have hor : ¬ (rem = 0 ∨ C / w = 0) := by omega
    have hf_ge : 0 ≤ rem / (C / w) := Nat.zero_le _
    simp only [hor, ite_false]
    refine ⟨?_, ?_, ?_, ?_, ?_⟩
    · exact expandRecords_splitRecs off bins.length (C / w) rem
    · rw [List.length_append, newBinsList_length]
    · intro i hi
      exact List.getElem?_append_left hi
    · intro iv hiv i h1 h2
      rcases List.mem_append.1 hiv with hx | hx
      · unfold sp1 at hx
        split_ifs at hx with hf
        · simp only [List.mem_singleton] at hx; subst hx
          dsimp only at h1 h2 ⊢
          rw [List.getElem?_append_right h1]
          unfold newBinsList
          rw [List.getElem?_append_left (by rw [List.length_replicate]; omega)]
          rw [List.getElem?_replicate]
          simp [show i - bins.length < rem / (C / w) by omega]
        · simp at hx
      · unfold sp2 at hx
        split_ifs at hx with hk
        · simp only [List.mem_singleton] at hx; subst hx
          dsimp only at h1 h2 ⊢
          have hi_eq : i = bins.length + rem / (C / w) := by omega
          subst hi_eq
          rw [List.getElem?_append_right (Nat.le_add_right _ _)]
          unfold newBinsList
          rw [Nat.add_sub_cancel_left, List.getElem?_append_right (by rw [List.length_replicate])]
          simp [List.length_replicate, hk]
        · simp at hx
    · intro i hlo hhi
      by_cases hi1 : i < bins.length + rem / (C / w)
      · refine ⟨⟨bins.length, bins.length + rem / (C / w), C % w⟩, ?_, hlo, hi1⟩
        have hf : rem / (C / w) > 0 := by omega
        simp [sp1, hf]
      · have hk : rem % (C / w) > 0 := by
          by_contra hk0
          simp only [hk0, ite_false, Nat.add_zero] at hhi
          omega
        simp only [hk, ite_true] at hhi
        refine ⟨⟨bins.length + rem / (C / w), bins.length + rem / (C / w) + 1,
            C - rem % (C / w) * w⟩, ?_, by dsimp; omega, by dsimp; omega⟩
        simp [sp2, hk]

/-! ### 6. Main End-to-End Theorems (Part 1a & Part 1b) -/

/-- **Theorem P1.5 (`P1_OneRunExpandBridge`):** For any capacity `C`, weight `1 ≤ w ≤ C`,
multiplicity `n`, offset `off`, and compressed state `st` representing flat bin residuals `bins`,
one step of Interval-Sweep (`isRunStep`) expands to the exact item-by-item `refRun` bin
assignments AND its updated `ISState` faithfully represents the updated flat bin array. -/
theorem P1_OneRunExpandBridge {C w n off : Nat} {st : ISState} {bins : List Nat}
    (hw : 1 ≤ w) (hC : w ≤ C) (hrep : Represents st bins) :
    expandRecords (isRunStep C w n off st).1 = (refRun C w n bins).1 ∧
    Represents (isRunStep C w n off st).2.2 (refRun C w n bins).2 := by
  rw [refRun_eq_sweepGen hw hC n _ bins (isFeas_expandIntervalsPairs hrep)]
  unfold sweepGen
  rw [isRunStep_eq]
  have hlen_rep : bins.length = st.nextBin := hrep.1
  have hperm := feas_infeas_perm w st.intervals
  have hdjFI : DJ st.nextBin (feasS w st.intervals ++ infeasL w st.intervals) :=
    DJ_perm hperm.symm hrep.2.1
  have hS_valid : ∀ iv ∈ feasS w st.intervals, iv.lo < iv.hi ∧ iv.hi ≤ bins.length ∧ w ≤ iv.res := by
    intro iv hiv
    have hb := hdjFI.1 iv (List.mem_append_left _ hiv)
    have hmem := List.mem_filter.1 ((feasS_perm w st.intervals).mem_iff.1 hiv)
    exact ⟨hb.1, by omega, by simpa using hmem.2⟩
  have hS_dj : (feasS w st.intervals).Pairwise Dj := (List.pairwise_append.1 hdjFI.2).1
  have hS_bins : ∀ iv ∈ feasS w st.intervals, ∀ i, iv.lo ≤ i → i < iv.hi → bins[i]? = some iv.res := by
    intro iv hiv
    have hmem := (List.mem_filter.1 ((feasS_perm w st.intervals).mem_iff.1 hiv)).1
    exact hrep.2.2.1 iv hmem
  obtain ⟨pf1, pf2, pf3, pf4, pf5, pf6⟩ :=
    PF_bridge hw (feasS w st.intervals) off n bins hS_valid hS_dj hS_bins
  have hrem_eq : n - (sweepFeasible w n (expandIntervalsPairs (feasS w st.intervals)) bins).1.length =
      (isProcessFeasible w off n (feasS w st.intervals)).2.2.2 := by omega
  have hlen_eq : (sweepFeasible w n (expandIntervalsPairs (feasS w st.intervals)) bins).2.length =
      st.nextBin := by omega
  have hon := ON_bridge hw hC
    (isProcessFeasible w off n (feasS w st.intervals)).2.2.1
    (isProcessFeasible w off n (feasS w st.intervals)).2.2.2
    (sweepFeasible w n (expandIntervalsPairs (feasS w st.intervals)) bins).2
  rw [hlen_eq] at hon
  obtain ⟨on1, on2, on3, on4, on5⟩ := hon
  have hdj_out : DJ st.nextBin ((isProcessFeasible w off n (feasS w st.intervals)).2.1 ++
      infeasL w st.intervals) := PF_DJ (w := w) _ off n _ hdjFI
  have hdj_new := DJ_new (C := C) (w := w)
    (off := (isProcessFeasible w off n (feasS w st.intervals)).2.2.1)
    (n := (isProcessFeasible w off n (feasS w st.intervals)).2.2.2) hdj_out
  have hdj_final : DJ
      (isOpenNew C w (isProcessFeasible w off n (feasS w st.intervals)).2.2.1
        (isProcessFeasible w off n (feasS w st.intervals)).2.2.2 st.nextBin).2.2.2
      (infeasL w st.intervals ++
        (isProcessFeasible w off n (feasS w st.intervals)).2.1 ++
        (isOpenNew C w (isProcessFeasible w off n (feasS w st.intervals)).2.2.1
          (isProcessFeasible w off n (feasS w st.intervals)).2.2.2 st.nextBin).2.1) := by
    refine DJ_perm ?_ hdj_new
    rw [List.perm_iff_count]
    intro a
    simp only [List.count_append]
    omega
  rw [hrem_eq]
  dsimp only
  refine ⟨?_, on2, hdj_final, ?_, ?_⟩
  · unfold expandRecords
    rw [List.flatMap_append]
    exact congrArg₂ (· ++ ·) pf1 on1
  · intro iv hiv i hlo hhi
    simp only [List.mem_append] at hiv
    rcases hiv with (hiv | hiv) | hiv
    · have hmem_in : iv ∈ st.intervals := (List.mem_filter.1 hiv).1
      have hib : i < st.nextBin := lt_of_lt_of_le hhi (hrep.2.1.1 iv hmem_in).2
      rw [on3 i (by omega)]
      have hout_feas : ∀ x ∈ feasS w st.intervals, ¬ (x.lo ≤ i ∧ i < x.hi) := by
        intro x hx
        have hdj_xi : Dj x iv := (List.pairwise_append.1 hdjFI.2).2.2 x hx iv hiv
        unfold Dj at hdj_xi
        omega
      rw [pf5 i hout_feas]
      exact hrep.2.2.1 iv hmem_in i hlo hhi
    · have hib : i < st.nextBin := lt_of_lt_of_le hhi (hdj_out.1 iv (List.mem_append_left _ hiv)).2
      rw [on3 i (by omega)]
      exact pf4 iv hiv i hlo hhi
    · exact on4 iv hiv i hlo hhi
  · intro i hi
    by_cases hlt : i < st.nextBin
    · obtain ⟨iv, hiv, h1, h2⟩ := hrep.2.2.2 i (by omega)
      have hiv' : iv ∈ feasS w st.intervals ++ infeasL w st.intervals := hperm.mem_iff.2 hiv
      rcases List.mem_append.1 hiv' with hf | hinf
      · obtain ⟨iv', hiv', h1', h2'⟩ := pf6 i ⟨iv, hf, h1, h2⟩
        exact ⟨iv', by simp [hiv'], h1', h2'⟩
      · exact ⟨iv, by simp [hinf], h1, h2⟩
    · obtain ⟨iv, hiv, h1, h2⟩ := on5 i (by omega) (by omega)
      exact ⟨iv, by simp [hiv], h1, h2⟩

/-- Direct functional form of `P1_OneRunExpandBridge` using `expandState`. -/
theorem P1_OneRunExpandBridge_expandState {C w n off : Nat} {st : ISState}
    (hw : 1 ≤ w) (hC : w ≤ C) (hv : ValidISState st) :
    expandRecords (isRunStep C w n off st).1 = (refRun C w n (expandState st)).1 ∧
    expandState (isRunStep C w n off st).2.2 = (refRun C w n (expandState st)).2 ∧
    ValidISState (isRunStep C w n off st).2.2 := by
  obtain ⟨h1, h2⟩ := P1_OneRunExpandBridge (off := off) hw hC (represents_expandState hv)
  rw [represents_iff_valid_and_eq] at h2
  exact ⟨h1, h2.2.symm, h2.1⟩

/-- Inductive multi-run bridge connecting `isRunAll` directly to `refRunAll`
for ANY list of runs with weights in `[1, C]`. -/
theorem P1_ISRunAllExpandBridge (C : Nat) :
    ∀ (runs : List (Nat × Nat)) (off : Nat) (st : ISState) (bins : List Nat),
      (∀ p ∈ runs, 1 ≤ p.1 ∧ p.1 ≤ C) →
      Represents st bins →
      expandRecords (isRunAll C runs off st).1 = (refRunAll C runs bins).1 ∧
      Represents (isRunAll C runs off st).2 (refRunAll C runs bins).2 := by
  intro runs
  induction runs with
  | nil =>
    intro off st bins _ hrep
    exact ⟨rfl, hrep⟩
  | cons p runs ih =>
    intro off st bins hruns hrep
    obtain ⟨w, n⟩ := p
    have hw := hruns (w, n) (by simp)
    obtain ⟨hs1, hs2⟩ := P1_OneRunExpandBridge (C := C) (w := w) (n := n) (off := off) hw.1 hw.2 hrep
    obtain ⟨hr1, hr2⟩ := ih (isRunStep C w n off st).2.1 (isRunStep C w n off st).2.2
      (refRun C w n bins).2 (fun q hq => hruns q (by simp [hq])) hs2
    change expandRecords ((isRunStep C w n off st).1 ++
        (isRunAll C runs (isRunStep C w n off st).2.1 (isRunStep C w n off st).2.2).1) =
        (refRun C w n bins).1 ++ (refRunAll C runs (refRun C w n bins).2).1 ∧
      Represents (isRunAll C runs (isRunStep C w n off st).2.1 (isRunStep C w n off st).2.2).2
        (refRunAll C runs (refRun C w n bins).2).2
    refine ⟨?_, hr2⟩
    unfold expandRecords
    rw [List.flatMap_append]
    exact congrArg₂ (· ++ ·) hs1 hr1

/-- Strengthened version of `PS_eq_IS` that also exports the final-state invariant `Inv`. -/
theorem PS_eq_IS_with_inv (C : Nat) :
    ∀ (runs : List (Nat × Nat)) (off W : Nat) (stI : ISState) (stP : PSState),
      Inv W stI stP →
      (∀ p ∈ runs, 1 ≤ p.1 ∧ p.1 < W) →
      (runs.map Prod.fst).Pairwise (· > ·) →
      (psRunAll C runs off stP).1 = (isRunAll C runs off stI).1 ∧
      ∃ W', Inv W' (isRunAll C runs off stI).2 (psRunAll C runs off stP).2 := by
  intro runs
  induction runs with
  | nil =>
    intro off W stI stP hinv _ _
    exact ⟨rfl, W, hinv⟩
  | cons p runs ih =>
    intro off W stI stP hinv hr hp
    obtain ⟨w, n⟩ := p
    have hw := hr (w, n) (by simp)
    obtain ⟨s1, s2, s3⟩ := step_inv (C := C) (n := n) (off := off) hw.1 hw.2 hinv
    simp only [List.map_cons, List.pairwise_cons] at hp
    have hr' : ∀ q ∈ runs, 1 ≤ q.1 ∧ q.1 < w := fun q hq =>
      ⟨(hr q (by simp [hq])).1, hp.1 q.1 (List.mem_map_of_mem hq)⟩
    obtain ⟨i1, W', i2⟩ := ih (isRunStep C w n off stI).2.1 w
      (isRunStep C w n off stI).2.2 (psRunStep C w n off stP).2.2 s3 hr' hp.2
    change (psRunStep C w n off stP).1 ++
        (psRunAll C runs (psRunStep C w n off stP).2.1 (psRunStep C w n off stP).2.2).1 =
      (isRunStep C w n off stI).1 ++
        (isRunAll C runs (isRunStep C w n off stI).2.1 (isRunStep C w n off stI).2.2).1 ∧
      ∃ W', Inv W'
        (isRunAll C runs (isRunStep C w n off stI).2.1 (isRunStep C w n off stI).2.2).2
        (psRunAll C runs (psRunStep C w n off stP).2.1 (psRunStep C w n off stP).2.2).2
    rw [s1, s2]
    exact ⟨congrArg _ i1, W', i2⟩

/-- Flatten a `PSState` to its underlying `ISState` (concatenating `stack` and `buckets`). -/
def psToISState (st : PSState) : ISState :=
  ⟨st.nextBin, st.stack ++ st.buckets⟩

/-- **Theorem P1.6 (`P1_EndToEndPhaseSplitEqualsRefBFD`):**
On any valid strictly decreasing run sequence for capacity `C ≥ 1`, expanding the compressed
records emitted by the heap-free, successor-query-free Phase-Split machine (`psRunAll`)
produces the **exact** item-by-item REF-BFD bin assignment sequence (`(refRunAll C runs []).1`),
and expanding the final Phase-Split state produces the **exact** final REF-BFD bin residual list
(`(refRunAll C runs []).2`). -/
theorem P1_EndToEndPhaseSplitEqualsRefBFD (C : Nat) (runs : List (Nat × Nat))
    (_hC : 1 ≤ C) (hv : ValidRuns C runs) :
    expandRecords (psRunAll C runs 0 ⟨0, [], []⟩).1 = (refRunAll C runs []).1 ∧
    expandState (psToISState (psRunAll C runs 0 ⟨0, [], []⟩).2) = (refRunAll C runs []).2 := by
  obtain ⟨hrec, W', hinv⟩ := PS_eq_IS_with_inv C runs 0 (C + 1) ⟨0, []⟩ ⟨0, [], []⟩
    ⟨rfl, by simp, by simp, by simp, by simp, by simp [DJ]⟩
    (fun p hp => by have := hv.1 p hp; omega) hv.2
  obtain ⟨his1, his2⟩ := P1_ISRunAllExpandBridge C runs 0 ⟨0, []⟩ []
    (fun p hp => ⟨(hv.1 p hp).1, (hv.1 p hp).2.1⟩) represents_empty
  refine ⟨by rw [hrec]; exact his1, ?_⟩
  have hrepP : Represents (psToISState (psRunAll C runs 0 ⟨0, [], []⟩).2) (refRunAll C runs []).2 := by
    unfold psToISState
    rw [hinv.1]
    exact represents_perm hinv.2.1.symm his2
  exact (eq_expandState_of_represents hrepP).symm

/-! ### 7. Bonus: Sharp Tightening of `P1_RecordBound` to `D * (2 * ⌊log₂(C+1)⌋ + 1)` -/

theorem sp1_rec_plus_Phi {w n lo res : Nat} (hw : 1 ≤ w) (hres : w ≤ res) :
    (if n / (res / w) > 0 then 1 else 0) + Phi (sp1 w n lo res) ≤ Nat.log 2 (res + 1) := by
  unfold sp1
  split_ifs with hf
  · simp only [Phi_cons, Phi_nil, Nat.add_zero]
    have := log_halve hw hres
    omega
  · simp

theorem sp2_rec_plus_Phi {w n lo res : Nat} :
    (if n % (res / w) > 0 then 1 else 0) + Phi (sp2 w n lo res) ≤ Nat.log 2 (res + 1) + 1 := by
  unfold sp2
  split_ifs with hk
  · simp only [Phi_cons, Phi_nil, Nat.add_zero]
    have hlog : Nat.log 2 (res - n % (res / w) * w + 1) ≤ Nat.log 2 (res + 1) :=
      Nat.log_mono_right (by omega)
    omega
  · simp

theorem splitRecs_plus_Phi {w off n lo res : Nat} (hw : 1 ≤ w) (hres : w ≤ res) :
    (splitRecs off lo (res / w) n).length + Phi (sp1 w n lo res) + Phi (sp2 w n lo res) ≤
      2 * Nat.log 2 (res + 1) + 1 := by
  have h1 := sp1_rec_plus_Phi (n := n) (lo := lo) hw hres
  have h2 := sp2_rec_plus_Phi (w := w) (n := n) (lo := lo) (res := res)
  have hlen : (splitRecs off lo (res / w) n).length =
      (if n / (res / w) > 0 then 1 else 0) + (if n % (res / w) > 0 then 1 else 0) := by
    unfold splitRecs
    rw [List.length_append]
    split_ifs <;> simp
  omega

theorem PF_pot_tight {C w : Nat} (hw : 1 ≤ w) : ∀ (S : List Interval) (off n : Nat),
    (∀ iv ∈ S, w ≤ iv.res ∧ iv.res ≤ C) →
    (∀ iv ∈ (isProcessFeasible w off n S).2.1, iv.res ≤ C) ∧
    (isProcessFeasible w off n S).1.length + Phi (isProcessFeasible w off n S).2.1 ≤
      Phi S + (2 * Nat.log 2 (C + 1) + 1) ∧
    (0 < (isProcessFeasible w off n S).2.2.2 →
      (isProcessFeasible w off n S).1.length + Phi (isProcessFeasible w off n S).2.1 ≤ Phi S) := by
  intro S
  induction S with
  | nil => intro off n _; simp [PF_nil]
  | cons iv rest ih =>
    intro off n hS
    have hiv := hS iv (by simp)
    have hrest : ∀ x ∈ rest, w ≤ x.res ∧ x.res ≤ C := fun x hx => hS x (by simp [hx])
    by_cases hn : n = 0
    · subst hn
      simp only [PF_zero]
      exact ⟨fun x hx => (hS x hx).2, by simp, by simp⟩
    · have hpf := PF_cons (w := w) (off := off) (iv := iv) (rest := rest) hn
      split_ifs at hpf with h1 h2 <;> rw [hpf]
      · obtain ⟨ih1, ih2, ih3⟩ := ih off n hrest
        refine ⟨?_, ?_, ?_⟩
        · intro x hx
          rcases List.mem_cons.1 hx with rfl | hx
          · exact hiv.2
          · exact ih1 x hx
        · simp only [Phi_cons]; omega
        · simp only [Phi_cons]; omega
      · obtain ⟨ih1, ih2, ih3⟩ := ih (off + (iv.hi - iv.lo) * (iv.res / w))
          (n - (iv.hi - iv.lo) * (iv.res / w)) hrest
        have hl := log_halve hw hiv.1
        refine ⟨?_, ?_, ?_⟩
        · intro x hx
          rcases List.mem_cons.1 hx with rfl | hx
          · exact le_trans (Nat.mod_le _ _) hiv.2
          · exact ih1 x hx
        · simp only [Phi_cons, List.length_cons]; omega
        · simp only [Phi_cons, List.length_cons]; omega
      · have hsp := splitRecs_plus_Phi (off := off) (n := n) (lo := iv.lo) hw hiv.1
        have hlogC : Nat.log 2 (iv.res + 1) ≤ Nat.log 2 (C + 1) :=
          Nat.log_mono_right (by omega)
        have p3 := Phi_sp3 w n iv
        refine ⟨?_, ?_, ?_⟩
        · intro x hx
          simp only [List.mem_append] at hx
          rcases hx with ((hx | hx) | hx) | hx
          · exact le_trans (sp1_res x hx) hiv.2
          · exact le_trans (sp2_res x hx) hiv.2
          · rw [sp3_res x hx]; exact hiv.2
          · exact (hrest x hx).2
        · simp only [Phi_cons, Phi_append]
          omega
        · intro h; exact absurd h (Nat.lt_irrefl 0)

theorem ON_pot_tight {C w : Nat} (hw : 1 ≤ w) (hC : w ≤ C) (off n nb : Nat) :
    (isOpenNew C w off n nb).1.length + Phi (isOpenNew C w off n nb).2.1 ≤
      2 * Nat.log 2 (C + 1) + 1 := by
  rw [ON_eq]
  by_cases h : n = 0 ∨ C / w = 0
  · simp only [h, ite_true, List.length_nil, Phi_nil, Nat.add_zero]
    omega
  · simp only [h, ite_false, Phi_append]
    have := splitRecs_plus_Phi (off := off) (n := n) (lo := nb) hw hC
    omega

theorem RS_pot_tight {C w : Nat} (n off : Nat) (st : ISState) (hw : 1 ≤ w) (hC : w ≤ C)
    (hres : ∀ iv ∈ st.intervals, iv.res ≤ C) :
    (∀ iv ∈ (isRunStep C w n off st).2.2.intervals, iv.res ≤ C) ∧
    (isRunStep C w n off st).1.length + Phi (isRunStep C w n off st).2.2.intervals ≤
      Phi st.intervals + (2 * Nat.log 2 (C + 1) + 1) := by
  rw [isRunStep_eq]
  have hperm := feas_infeas_perm w st.intervals
  have hphi := Phi_perm hperm
  simp only [Phi_append] at hphi
  have hS : ∀ iv ∈ feasS w st.intervals, w ≤ iv.res ∧ iv.res ≤ C := by
    intro iv hiv
    have h1 := List.mem_filter.1 ((List.mergeSort_perm _ _).mem_iff.1 hiv)
    exact ⟨by simpa using h1.2, hres iv h1.1⟩
  obtain ⟨p1, p2, p3⟩ := PF_pot_tight (C := C) hw (feasS w st.intervals) off n hS
  obtain ⟨_, _, _, o4, o5⟩ := ON_bounds C w
    (isProcessFeasible w off n (feasS w st.intervals)).2.2.1
    (isProcessFeasible w off n (feasS w st.intervals)).2.2.2 st.nextBin
  have hon := ON_pot_tight hw hC
    (isProcessFeasible w off n (feasS w st.intervals)).2.2.1
    (isProcessFeasible w off n (feasS w st.intervals)).2.2.2 st.nextBin
  refine ⟨?_, ?_⟩
  · intro iv hiv
    simp only [List.mem_append] at hiv
    rcases hiv with (hiv | hiv) | hiv
    · exact hres iv (List.mem_filter.1 hiv).1
    · exact p1 iv hiv
    · exact o4 iv hiv
  · simp only [List.length_append, Phi_append]
    rcases Nat.eq_zero_or_pos (isProcessFeasible w off n (feasS w st.intervals)).2.2.2 with h | h
    · rw [(o5 h).1, (o5 h).2]
      simp only [List.length_nil, Phi_nil]
      omega
    · have := p3 h
      omega

theorem RA_pot_tight (C : Nat) : ∀ (runs : List (Nat × Nat)) (off : Nat) (st : ISState),
    (∀ p ∈ runs, 1 ≤ p.1 ∧ p.1 ≤ C) → (∀ iv ∈ st.intervals, iv.res ≤ C) →
    (isRunAll C runs off st).1.length ≤
      Phi st.intervals + runs.length * (2 * Nat.log 2 (C + 1) + 1) := by
  intro runs
  induction runs with
  | nil => intro off st _ _; simp [isRunAll]
  | cons p runs ih =>
    intro off st hr hC
    obtain ⟨w, n⟩ := p
    have he : isRunAll C ((w, n) :: runs) off st =
      ((isRunStep C w n off st).1 ++
        (isRunAll C runs (isRunStep C w n off st).2.1 (isRunStep C w n off st).2.2).1,
        (isRunAll C runs (isRunStep C w n off st).2.1 (isRunStep C w n off st).2.2).2) := rfl
    rw [he]
    have hw : 1 ≤ w ∧ w ≤ C := hr (w, n) (by simp)
    obtain ⟨b5, b6⟩ := RS_pot_tight n off st hw.1 hw.2 hC
    have i1 := ih (isRunStep C w n off st).2.1 (isRunStep C w n off st).2.2
      (fun q hq => hr q (by simp [hq])) b5
    have hm : (runs.length + 1) * (2 * Nat.log 2 (C + 1) + 1) =
        runs.length * (2 * Nat.log 2 (C + 1) + 1) + (2 * Nat.log 2 (C + 1) + 1) := Nat.succ_mul _ _
    simp only [List.length_append, List.length_cons]
    omega

/-- **Theorem P1.3-Tight (`P1_RecordBound_Tight`):** Sharp record bound tightening
`D * (2 * Nat.log 2 (C + 1) + 2)` to `D * (2 * Nat.log 2 (C + 1) + 1)` (for both `isRunAll`
and `psRunAll`). -/
theorem P1_RecordBound_Tight (C : Nat) (runs : List (Nat × Nat))
    (_hC : 1 ≤ C) (hv : ValidRuns C runs) :
    let T := (psRunAll C runs 0 ⟨0, [], []⟩).1.length
    let D := runs.length
    let N := (runs.map Prod.snd).sum
    T ≤ N ∧ T ≤ D * (D + 1) ∧ T ≤ D * (2 * Nat.log 2 (C + 1) + 1) := by
  have heq : (psRunAll C runs 0 ⟨0, [], []⟩).1 = (isRunAll C runs 0 ⟨0, []⟩).1 :=
    P1_PhaseSplitEquiv C runs _hC hv
  dsimp only
  rw [heq]
  have h1 := RA_count C runs 0 ⟨0, []⟩
  have h2 := RA_pot_tight C runs 0 ⟨0, []⟩ (fun p hp => ⟨(hv.1 p hp).1, (hv.1 p hp).2.1⟩) (by simp)
  simp only [List.length_nil, Nat.zero_add, Phi_nil] at h1 h2
  exact ⟨h1.1, h1.2, h2⟩

end Wave4BridgeAndMonoid.P1Bridge
