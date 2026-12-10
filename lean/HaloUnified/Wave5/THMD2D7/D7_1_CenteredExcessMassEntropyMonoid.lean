import Mathlib.Algebra.BigOperators.Field
import Mathlib.Analysis.SpecialFunctions.Log.Basic
import Mathlib.Data.Finset.Lattice.Fold

/-!
# THM-D7 (Part 1): Centered 4-Scalar Excess-Mass Entropy Monoid

Formalizes Theorem 2 of `THM-D7` together with the resolutions of `KILL-D7-4` (catastrophic
entropy cancellation in `LSE - ∑ p_i z_i`) and `KILL-D7-5` (empty-shard `NaN` in unguarded
`(-∞, 0)` merges):

- `CenteredEntropyState` carries the 4 scalars `(m, s', t, zy)` where:
  * `m = max_i z_i` is the running maximum logit,
  * `s' = ∑_i exp(z_i - m) - 1 = ∑_{i ≠ i*} exp(z_i - m) ≥ 0` is the excess mass excluding one
    argmax entry,
  * `t = ∑_i (m - z_i) * exp(z_i - m) ≥ 0` is the centered nonnegative weighted logit gap,
  * `zy = ∑_i (if i = y then z_i else 0)` is the gathered target logit for selective log-prob.
- `CenteredEntropyState.merge` uses ONLY nonnegative additions whenever `s' ≥ 0, t ≥ 0`.
- Via the injective denormalized invariant map `(m, Z, W, zy)` into `(max, +, +, +)`:
  * **Exact Associativity**: `merge (merge a b) c = merge a (merge b c)`.
  * **Exact Commutativity**: `merge a b = merge b a` (including tie cases `a.m = b.m`).
  * **Guarded `AddCommMonoid` (`GuardedEntropyState`)**: adjoins the exact empty-shard identity
    `empty` (`KILL-D7-5`), yielding exact shard-partition invariance across ragged/empty shards.
  * **Exact Shannon Entropy & Selective Cross-Entropy Homomorphism**:
    `shannonEntropy (softmax z) = Real.log (1 + st.s') + st.t / (1 + st.s')` with both terms
    nonnegative (`0 ≤ Real.log (1 + st.s')`, `0 ≤ st.t / (1 + st.s')`), completely eliminating
    `KILL-D7-4` cancellation down to one-hot distributions.
-/

open scoped BigOperators

namespace Wave5THMD2D7

/-- Nonempty 4-scalar centered excess-mass entropy monoid state `(m, s', t, zy)`. -/
@[ext]
structure CenteredEntropyState where
  /-- Running maximum logit `m = max_i z_i`. -/
  m : ℝ
  /-- Excess mass `s' = (∑_i exp(z_i - m)) - 1 ≥ 0` (excluding one argmax entry). -/
  s' : ℝ
  /-- Centered nonnegative weighted gap `t = ∑_i (m - z_i) * exp(z_i - m) ≥ 0`. -/
  t : ℝ
  /-- Additive target logit accumulator `zy` (`z_y` on the owner shard, `0` elsewhere). -/
  zy : ℝ

namespace CenteredEntropyState

/-- Singleton state for a single logit `z` with target contribution `zy`. -/
def singleton (z zy : ℝ) : CenteredEntropyState :=
  { m := z, s' := 0, t := 0, zy := zy }

/-- Cancellation-free binary merge operator `⊕` for centered excess-mass states (`KILL-D7-4`). -/
noncomputable def merge (a b : CenteredEntropyState) : CenteredEntropyState :=
  if b.m ≤ a.m then
    let d := a.m - b.m
    let r := Real.exp (-d)
    { m := a.m
      s' := a.s' + r * (1 + b.s')
      t := a.t + r * (b.t + d * (1 + b.s'))
      zy := a.zy + b.zy }
  else
    let d := b.m - a.m
    let r := Real.exp (-d)
    { m := b.m
      s' := b.s' + r * (1 + a.s')
      t := b.t + r * (a.t + d * (1 + a.s'))
      zy := a.zy + b.zy }

/-- Denormalized partition sum invariant `Z(a) = (1 + s') * exp(m) = ∑ exp(z_i)`. -/
noncomputable def Z (a : CenteredEntropyState) : ℝ :=
  (1 + a.s') * Real.exp a.m

/-- Denormalized logit-weighted sum invariant `W(a) = (m * (1 + s') - t) * exp(m) = ∑ z_i exp(z_i)`. -/
noncomputable def W (a : CenteredEntropyState) : ℝ :=
  (a.m * (1 + a.s') - a.t) * Real.exp a.m

/-- Nonnegative excess-mass Shannon entropy decoder `H = log(1 + s') + t / (1 + s')`. -/
noncomputable def entropy (a : CenteredEntropyState) : ℝ :=
  Real.log (1 + a.s') + a.t / (1 + a.s')

/-- Selective log-probability decoder `log p_y = (zy - m) - log(1 + s')`. -/
noncomputable def logProb (a : CenteredEntropyState) : ℝ :=
  (a.zy - a.m) - Real.log (1 + a.s')

/-- Nonnegative selective cross-entropy decoder `CE = (m - zy) + log(1 + s')`. -/
noncomputable def crossEntropy (a : CenteredEntropyState) : ℝ :=
  (a.m - a.zy) + Real.log (1 + a.s')

/-- Expected logit decoder `μ = E_p[z] = m - t / (1 + s')`. -/
noncomputable def meanLogit (a : CenteredEntropyState) : ℝ :=
  a.m - a.t / (1 + a.s')

lemma singleton_m (z zy : ℝ) : (singleton z zy).m = z := rfl

lemma singleton_Z (z zy : ℝ) : (singleton z zy).Z = Real.exp z := by
  simp [singleton, Z]

lemma singleton_W (z zy : ℝ) : (singleton z zy).W = z * Real.exp z := by
  simp [singleton, W]

lemma singleton_zy (z zy : ℝ) : (singleton z zy).zy = zy := rfl

/-- Injectivity of the denormalized invariant map `a ↦ (a.m, a.Z, a.W, a.zy)`. -/
theorem ext_of_invariants {a b : CenteredEntropyState}
    (hm : a.m = b.m) (hZ : a.Z = b.Z) (hW : a.W = b.W) (hzy : a.zy = b.zy) :
    a = b := by
  have hexp : Real.exp a.m ≠ 0 := ne_of_gt (Real.exp_pos a.m)
  have hs_eq : 1 + a.s' = 1 + b.s' := by
    unfold Z at hZ
    rw [← hm] at hZ
    exact mul_right_cancel₀ hexp hZ
  have hs : a.s' = b.s' := by linarith
  have ht : a.t = b.t := by
    unfold W at hW
    rw [← hm, ← hs] at hW
    have hcancel := mul_right_cancel₀ hexp hW
    linarith
  exact CenteredEntropyState.ext hm hs ht hzy

lemma merge_m (a b : CenteredEntropyState) : (merge a b).m = max a.m b.m := by
  unfold merge
  split_ifs with h
  · exact (max_eq_left h).symm
  · exact (max_eq_right (le_of_not_ge h)).symm

lemma merge_zy (a b : CenteredEntropyState) : (merge a b).zy = a.zy + b.zy := by
  unfold merge
  split_ifs <;> rfl

lemma merge_Z (a b : CenteredEntropyState) : (merge a b).Z = a.Z + b.Z := by
  unfold merge Z
  split_ifs with h
  · dsimp only
    have hexp : Real.exp (-(a.m - b.m)) * Real.exp a.m = Real.exp b.m := by
      rw [← Real.exp_add]
      ring_nf
    calc
      (1 + (a.s' + Real.exp (-(a.m - b.m)) * (1 + b.s'))) * Real.exp a.m
          = (1 + a.s') * Real.exp a.m +
            (1 + b.s') * (Real.exp (-(a.m - b.m)) * Real.exp a.m) := by ring
      _ = (1 + a.s') * Real.exp a.m + (1 + b.s') * Real.exp b.m := by rw [hexp]
  · dsimp only
    have hexp : Real.exp (-(b.m - a.m)) * Real.exp b.m = Real.exp a.m := by
      rw [← Real.exp_add]
      ring_nf
    calc
      (1 + (b.s' + Real.exp (-(b.m - a.m)) * (1 + a.s'))) * Real.exp b.m
          = (1 + a.s') * (Real.exp (-(b.m - a.m)) * Real.exp b.m) +
            (1 + b.s') * Real.exp b.m := by ring
      _ = (1 + a.s') * Real.exp a.m + (1 + b.s') * Real.exp b.m := by rw [hexp]

lemma merge_W (a b : CenteredEntropyState) : (merge a b).W = a.W + b.W := by
  unfold merge W
  split_ifs with h
  · dsimp only
    have hexp : Real.exp (-(a.m - b.m)) * Real.exp a.m = Real.exp b.m := by
      rw [← Real.exp_add]
      ring_nf
    calc
      (a.m * (1 + (a.s' + Real.exp (-(a.m - b.m)) * (1 + b.s'))) -
          (a.t + Real.exp (-(a.m - b.m)) * (b.t + (a.m - b.m) * (1 + b.s')))) * Real.exp a.m
          = (a.m * (1 + a.s') - a.t) * Real.exp a.m +
            (b.m * (1 + b.s') - b.t) * (Real.exp (-(a.m - b.m)) * Real.exp a.m) := by ring
      _ = (a.m * (1 + a.s') - a.t) * Real.exp a.m +
            (b.m * (1 + b.s') - b.t) * Real.exp b.m := by rw [hexp]
  · dsimp only
    have hexp : Real.exp (-(b.m - a.m)) * Real.exp b.m = Real.exp a.m := by
      rw [← Real.exp_add]
      ring_nf
    calc
      (b.m * (1 + (b.s' + Real.exp (-(b.m - a.m)) * (1 + a.s'))) -
          (b.t + Real.exp (-(b.m - a.m)) * (a.t + (b.m - a.m) * (1 + a.s')))) * Real.exp b.m
          = (a.m * (1 + a.s') - a.t) * (Real.exp (-(b.m - a.m)) * Real.exp b.m) +
            (b.m * (1 + b.s') - b.t) * Real.exp b.m := by ring
      _ = (a.m * (1 + a.s') - a.t) * Real.exp a.m +
            (b.m * (1 + b.s') - b.t) * Real.exp b.m := by rw [hexp]

/-- **Exact Associativity (`THM-D7` Theorem 2)** of the centered 4-scalar excess-mass merge. -/
theorem merge_assoc (a b c : CenteredEntropyState) :
    merge (merge a b) c = merge a (merge b c) := by
  apply ext_of_invariants
  · simp [merge_m, max_assoc]
  · simp [merge_Z, add_assoc]
  · simp [merge_W, add_assoc]
  · simp [merge_zy, add_assoc]

/-- **Exact Commutativity (`THM-D7` Theorem 2)** of the centered 4-scalar excess-mass merge,
including tie cases `a.m = b.m`. -/
theorem merge_comm (a b : CenteredEntropyState) :
    merge a b = merge b a := by
  apply ext_of_invariants
  · simp [merge_m, max_comm]
  · simp [merge_Z, add_comm]
  · simp [merge_W, add_comm]
  · simp [merge_zy, add_comm]

/-- Nonnegativity preservation of excess mass `s'` and centered gap `t` under merge:
every summand in `merge` is nonnegative, eliminating subtraction cancellation (`KILL-D7-4`). -/
theorem merge_nonneg {a b : CenteredEntropyState}
    (has : 0 ≤ a.s') (hbs : 0 ≤ b.s') (hat : 0 ≤ a.t) (hbt : 0 ≤ b.t) :
    0 ≤ (merge a b).s' ∧ 0 ≤ (merge a b).t := by
  unfold merge
  split_ifs with h
  · dsimp only
    have hd : 0 ≤ a.m - b.m := sub_nonneg.mpr h
    have hr : 0 ≤ Real.exp (-(a.m - b.m)) := le_of_lt (Real.exp_pos _)
    have h1b : 0 ≤ 1 + b.s' := by linarith
    constructor
    · exact add_nonneg has (mul_nonneg hr h1b)
    · exact add_nonneg hat (mul_nonneg hr (add_nonneg hbt (mul_nonneg hd h1b)))
  · dsimp only
    have hd : 0 ≤ b.m - a.m := sub_nonneg.mpr (le_of_not_ge h)
    have hr : 0 ≤ Real.exp (-(b.m - a.m)) := le_of_lt (Real.exp_pos _)
    have h1a : 0 ≤ 1 + a.s' := by linarith
    constructor
    · exact add_nonneg hbs (mul_nonneg hr h1a)
    · exact add_nonneg hbt (mul_nonneg hr (add_nonneg hat (mul_nonneg hd h1a)))

end CenteredEntropyState

/-- Guarded centered 4-scalar excess-mass entropy monoid with an explicit empty-shard identity
`empty`, resolving `KILL-D7-5` (`e^{-∞ - (-∞)} = NaN` on empty / fully-masked shards). -/
inductive GuardedEntropyState where
  | empty : GuardedEntropyState
  | nonempty (st : CenteredEntropyState) : GuardedEntropyState

namespace GuardedEntropyState

/-- Guarded monoid binary operation: `empty` is the exact two-sided identity. -/
noncomputable def add : GuardedEntropyState → GuardedEntropyState → GuardedEntropyState
  | empty, x => x
  | x, empty => x
  | nonempty a, nonempty b => nonempty (CenteredEntropyState.merge a b)

noncomputable instance : Zero GuardedEntropyState := ⟨empty⟩
noncomputable instance : Add GuardedEntropyState := ⟨add⟩

lemma zero_add_eq (x : GuardedEntropyState) : empty + x = x := by
  cases x <;> rfl

lemma add_zero_eq (x : GuardedEntropyState) : x + empty = x := by
  cases x <;> rfl

lemma add_assoc_eq (x y z : GuardedEntropyState) : (x + y) + z = x + (y + z) := by
  cases x <;> cases y <;> cases z <;> simp [HAdd.hAdd, Add.add, add, CenteredEntropyState.merge_assoc]

lemma add_comm_eq (x y : GuardedEntropyState) : x + y = y + x := by
  cases x <;> cases y <;> simp [HAdd.hAdd, Add.add, add, CenteredEntropyState.merge_comm]

/-- `GuardedEntropyState` is a lawful `AddCommMonoid` (enabling `Finset.sum` over arbitrary
ragged and empty shard partitions). -/
noncomputable instance : AddCommMonoid GuardedEntropyState where
  add := add
  zero := empty
  add_assoc := add_assoc_eq
  zero_add := zero_add_eq
  add_zero := add_zero_eq
  add_comm := add_comm_eq
  nsmul := nsmulRec

/-- Fold the 4-scalar excess-mass monoid over an arbitrary `Finset` of outcomes. -/
noncomputable def ofFinset {ι : Type*} (s : Finset ι) (z zy : ι → ℝ) : GuardedEntropyState :=
  ∑ i ∈ s, GuardedEntropyState.nonempty (CenteredEntropyState.singleton (z i) (zy i))

lemma ofFinset_empty {ι : Type*} (z zy : ι → ℝ) :
    ofFinset (∅ : Finset ι) z zy = empty := by
  simp [ofFinset]
  rfl

lemma ofFinset_singleton {ι : Type*} (a : ι) (z zy : ι → ℝ) :
    ofFinset ({a} : Finset ι) z zy = nonempty (CenteredEntropyState.singleton (z a) (zy a)) := by
  simp [ofFinset]

lemma ofFinset_cons {ι : Type*} {a : ι} {s : Finset ι} (ha : a ∉ s) (z zy : ι → ℝ) :
    ofFinset (Finset.cons a s ha) z zy =
      nonempty (CenteredEntropyState.singleton (z a) (zy a)) + ofFinset s z zy := by
  simp [ofFinset, Finset.sum_cons]

/-- Exact invariant characterization of folding `ofFinset` over ANY nonempty finite set `s`. -/
theorem ofFinset_nonempty_invariants {ι : Type*} (s : Finset ι) (hs : s.Nonempty)
    (z zy : ι → ℝ) :
    ∃ st : CenteredEntropyState,
      ofFinset s z zy = nonempty st ∧
      st.m = s.sup' hs z ∧
      st.Z = ∑ i ∈ s, Real.exp (z i) ∧
      st.W = ∑ i ∈ s, z i * Real.exp (z i) ∧
      st.zy = ∑ i ∈ s, zy i ∧
      0 ≤ st.s' ∧
      0 ≤ st.t := by
  induction hs using Finset.Nonempty.cons_induction with
  | singleton a =>
      refine ⟨CenteredEntropyState.singleton (z a) (zy a), ?_, ?_, ?_, ?_, ?_, le_rfl, le_rfl⟩
      · exact ofFinset_singleton a z zy
      · simp [CenteredEntropyState.singleton]
      · simp [CenteredEntropyState.singleton_Z]
      · simp [CenteredEntropyState.singleton_W]
      · simp [CenteredEntropyState.singleton_zy]
  | cons a s ha hs ih =>
      obtain ⟨st_s, hfold_s, hm_s, hZ_s, hW_s, hzy_s, hs'_s, ht_s⟩ := ih
      set sa : CenteredEntropyState := CenteredEntropyState.singleton (z a) (zy a)
      set st : CenteredEntropyState := CenteredEntropyState.merge sa st_s
      have hnonneg := CenteredEntropyState.merge_nonneg
        (a := sa) (b := st_s) le_rfl hs'_s le_rfl ht_s
      refine ⟨st, ?_, ?_, ?_, ?_, ?_, hnonneg.1, hnonneg.2⟩
      · rw [ofFinset_cons ha, hfold_s]
        rfl
      · rw [CenteredEntropyState.merge_m, CenteredEntropyState.singleton_m, hm_s,
          Finset.sup'_cons hs]
      · rw [CenteredEntropyState.merge_Z, CenteredEntropyState.singleton_Z, hZ_s,
          Finset.sum_cons]
      · rw [CenteredEntropyState.merge_W, CenteredEntropyState.singleton_W, hW_s,
          Finset.sum_cons]
      · rw [CenteredEntropyState.merge_zy, CenteredEntropyState.singleton_zy, hzy_s,
          Finset.sum_cons]

/-- Explicit closed forms of `st.s'` and `st.t` recovered from the folded invariants, plus
the subtraction-free excess-mass decomposition `st.s' = ∑_{i ≠ i*} exp(z_i - m)`. -/
theorem ofFinset_nonempty_closed_form {ι : Type*} [DecidableEq ι]
    (s : Finset ι) (hs : s.Nonempty) (z zy : ι → ℝ) :
    ∃ st : CenteredEntropyState,
      ofFinset s z zy = nonempty st ∧
      st.m = s.sup' hs z ∧
      st.s' = (∑ i ∈ s, Real.exp (z i - st.m)) - 1 ∧
      st.t = ∑ i ∈ s, (st.m - z i) * Real.exp (z i - st.m) ∧
      st.zy = ∑ i ∈ s, zy i ∧
      0 ≤ st.s' ∧
      0 ≤ st.t ∧
      (∀ i_star ∈ s, z i_star = st.m →
        st.s' = ∑ i ∈ s.erase i_star, Real.exp (z i - st.m)) := by
  obtain ⟨st, hfold, hm, hZ, hW, hzy, hs'_nn, ht_nn⟩ :=
    ofFinset_nonempty_invariants s hs z zy
  have hexp_pos : 0 < Real.exp st.m := Real.exp_pos st.m
  have hexp_ne : Real.exp st.m ≠ 0 := ne_of_gt hexp_pos
  have h1s : 1 + st.s' = ∑ i ∈ s, Real.exp (z i - st.m) := by
    have hZ_div : 1 + st.s' = st.Z / Real.exp st.m := by
      unfold CenteredEntropyState.Z
      field_simp [hexp_ne]
    rw [hZ_div, hZ, Finset.sum_div]
    refine Finset.sum_congr rfl ?_
    intro i _
    rw [Real.exp_sub]
  have hs'_eq : st.s' = (∑ i ∈ s, Real.exp (z i - st.m)) - 1 := by linarith
  have ht_eq : st.t = ∑ i ∈ s, (st.m - z i) * Real.exp (z i - st.m) := by
    have hW_div : st.m * (1 + st.s') - st.t = st.W / Real.exp st.m := by
      unfold CenteredEntropyState.W
      field_simp [hexp_ne]
    have hW_sum : st.W / Real.exp st.m = ∑ i ∈ s, z i * Real.exp (z i - st.m) := by
      rw [hW, Finset.sum_div]
      refine Finset.sum_congr rfl ?_
      intro i _
      rw [Real.exp_sub]
      ring
    have hm1s : st.m * (1 + st.s') = ∑ i ∈ s, st.m * Real.exp (z i - st.m) := by
      rw [h1s, Finset.mul_sum]
    have hdiff : st.t = ∑ i ∈ s, st.m * Real.exp (z i - st.m) -
        ∑ i ∈ s, z i * Real.exp (z i - st.m) := by
      linarith
    rw [hdiff, ← Finset.sum_sub_distrib]
    refine Finset.sum_congr rfl ?_
    intro i _
    ring
  refine ⟨st, hfold, hm, hs'_eq, ht_eq, hzy, hs'_nn, ht_nn, ?_⟩
  intro i_star hi_star hz_star
  have hsplit := Finset.add_sum_erase s (fun i => Real.exp (z i - st.m)) hi_star
  have hmax_term : Real.exp (z i_star - st.m) = 1 := by
    rw [hz_star, sub_self, Real.exp_zero]
  linarith

/-- **Arbitrary Shard-Partition Invariance (`THM-D7` Theorem 2 & `KILL-D7-5`)**:
Partitioning `Fin n` into `P` arbitrary shards (ragged or even empty) and merging their local
guarded states produces the exact same result as folding over all outcomes directly. -/
theorem D7_1_ShardPartitionInvariance {n P : ℕ}
    (shards : Fin P → Finset (Fin n))
    (hdisj : Set.PairwiseDisjoint (Set.univ : Set (Fin P)) shards)
    (hcover : (Finset.univ : Finset (Fin P)).biUnion shards = Finset.univ)
    (z zy : Fin n → ℝ) :
    ∑ p : Fin P, ofFinset (shards p) z zy = ofFinset (Finset.univ : Finset (Fin n)) z zy := by
  unfold ofFinset
  rw [← hcover, Finset.sum_biUnion]
  intro a _ b _ hab
  exact hdisj (Set.mem_univ a) (Set.mem_univ b) hab

end GuardedEntropyState

/-! ### Softmax, Shannon Entropy, and Exact Nonnegative Monoid Homomorphism -/

/-- Softmax probability distribution `p_i = exp(z_i) / ∑_j exp(z_j)`. -/
noncomputable def softmax {n : ℕ} (z : Fin n → ℝ) (i : Fin n) : ℝ :=
  Real.exp (z i) / ∑ j, Real.exp (z j)

/-- Log-Sum-Exp `LSE(z) = log (∑_j exp(z_j))`. -/
noncomputable def logSumExp {n : ℕ} (z : Fin n → ℝ) : ℝ :=
  Real.log (∑ j, Real.exp (z j))

/-- Shannon entropy `H(p) = - ∑_i p_i * log(p_i)`. -/
noncomputable def shannonEntropy {n : ℕ} (p : Fin n → ℝ) : ℝ :=
  - ∑ i, p i * Real.log (p i)

lemma sum_exp_pos {n : ℕ} (hn : 0 < n) (z : Fin n → ℝ) :
    0 < ∑ j : Fin n, Real.exp (z j) := by
  refine Finset.sum_pos (fun j _ => Real.exp_pos (z j)) ⟨⟨0, hn⟩, Finset.mem_univ _⟩

lemma softmax_pos {n : ℕ} (hn : 0 < n) (z : Fin n → ℝ) (i : Fin n) :
    0 < softmax z i :=
  div_pos (Real.exp_pos (z i)) (sum_exp_pos hn z)

lemma softmax_sum_one {n : ℕ} (hn : 0 < n) (z : Fin n → ℝ) :
    ∑ i : Fin n, softmax z i = 1 := by
  unfold softmax
  rw [← Finset.sum_div, div_self (ne_of_gt (sum_exp_pos hn z))]

lemma log_softmax_eq {n : ℕ} (hn : 0 < n) (z : Fin n → ℝ) (i : Fin n) :
    Real.log (softmax z i) = z i - logSumExp z := by
  unfold softmax logSumExp
  rw [Real.log_div (ne_of_gt (Real.exp_pos (z i))) (ne_of_gt (sum_exp_pos hn z)),
    Real.log_exp]

lemma shannonEntropy_softmax_eq {n : ℕ} (hn : 0 < n) (z : Fin n → ℝ) :
    shannonEntropy (softmax z) = logSumExp z - ∑ i : Fin n, softmax z i * z i := by
  unfold shannonEntropy
  have hterm : ∀ i : Fin n,
      softmax z i * Real.log (softmax z i) =
        softmax z i * z i - softmax z i * logSumExp z := by
    intro i
    rw [log_softmax_eq hn z i]
    ring
  simp_rw [hterm]
  rw [Finset.sum_sub_distrib, ← Finset.sum_mul, softmax_sum_one hn z, one_mul]
  ring

/-- **THM-D7 Part 1a (`D7_1_CenteredEntropyMonoid_assoc_comm`)**:
Summary packaging exact associativity, exact commutativity, and nonnegativity preservation of
the centered 4-scalar excess-mass merge operator `CenteredEntropyState.merge`. -/
theorem D7_1_CenteredEntropyMonoid_assoc_comm :
    (∀ a b c : CenteredEntropyState,
      CenteredEntropyState.merge (CenteredEntropyState.merge a b) c =
        CenteredEntropyState.merge a (CenteredEntropyState.merge b c)) ∧
    (∀ a b : CenteredEntropyState,
      CenteredEntropyState.merge a b = CenteredEntropyState.merge b a) ∧
    (∀ a b : CenteredEntropyState,
      0 ≤ a.s' → 0 ≤ b.s' → 0 ≤ a.t → 0 ≤ b.t →
        0 ≤ (CenteredEntropyState.merge a b).s' ∧ 0 ≤ (CenteredEntropyState.merge a b).t) :=
  ⟨CenteredEntropyState.merge_assoc,
   CenteredEntropyState.merge_comm,
   fun _ _ => CenteredEntropyState.merge_nonneg⟩

/-- **THM-D7 Part 1b (`D7_1_CenteredExcessMassEntropyMonoid`)**:
Folding singleton 4-scalar excess-mass states over any nonempty `Fin n` (`0 < n`) with logits `z`
and target `y` yields `GuardedEntropyState.nonempty st` satisfying:
1. Exact max, excess-mass, centered-gap, and target-logit invariants (`m, s', t, zy`), with
   `0 ≤ st.s'` and `0 ≤ st.t`, and subtraction-free `st.s' = ∑_{i ≠ i*} exp(z_i - m)` for any
   argmax `i*`.
2. **Exact Shannon Entropy Identity with purely nonnegative summands** (`KILL-D7-4` resolved):
   `shannonEntropy (softmax z) = Real.log (1 + st.s') + st.t / (1 + st.s')`
   with `0 ≤ Real.log (1 + st.s')` and `0 ≤ st.t / (1 + st.s')`.
3. **Exact Selective Log-Prob and Nonnegative Cross-Entropy** (`KILL-D3-4` resolved):
   `Real.log (softmax z y) = (st.zy - st.m) - Real.log (1 + st.s')` and
   `-Real.log (softmax z y) = (st.m - st.zy) + Real.log (1 + st.s')` with both terms `≥ 0`.
4. **Exact Expected Logit**: `∑ i, softmax z i * z i = st.m - st.t / (1 + st.s')`. -/
theorem D7_1_CenteredExcessMassEntropyMonoid {n : ℕ} (hn : 0 < n)
    (z : Fin n → ℝ) (y : Fin n) :
    ∃ st : CenteredEntropyState,
      let zy : Fin n → ℝ := fun i => if i = y then z i else 0
      GuardedEntropyState.ofFinset Finset.univ z zy = GuardedEntropyState.nonempty st ∧
      st.m = Finset.univ.sup' ⟨⟨0, hn⟩, Finset.mem_univ _⟩ z ∧
      st.s' = (∑ i, Real.exp (z i - st.m)) - 1 ∧
      st.t = ∑ i, (st.m - z i) * Real.exp (z i - st.m) ∧
      st.zy = z y ∧
      0 ≤ st.s' ∧
      0 ≤ st.t ∧
      (∀ i_star : Fin n, z i_star = st.m →
        st.s' = ∑ i ∈ Finset.univ.erase i_star, Real.exp (z i - st.m)) ∧
      shannonEntropy (softmax z) = Real.log (1 + st.s') + st.t / (1 + st.s') ∧
      0 ≤ Real.log (1 + st.s') ∧
      0 ≤ st.t / (1 + st.s') ∧
      Real.log (softmax z y) = (st.zy - st.m) - Real.log (1 + st.s') ∧
      -Real.log (softmax z y) = (st.m - st.zy) + Real.log (1 + st.s') ∧
      0 ≤ st.m - st.zy ∧
      ∑ i, softmax z i * z i = st.m - st.t / (1 + st.s') := by
  let zy : Fin n → ℝ := fun i => if i = y then z i else 0
  have hne : (Finset.univ : Finset (Fin n)).Nonempty := ⟨⟨0, hn⟩, Finset.mem_univ _⟩
  obtain ⟨st, hfold, hm, hs'_eq, ht_eq, hzy_sum, hs'_nn, ht_nn, herase⟩ :=
    GuardedEntropyState.ofFinset_nonempty_closed_form Finset.univ hne z zy
  obtain ⟨st', hfold', _, hZ', hW', _, _, _⟩ :=
    GuardedEntropyState.ofFinset_nonempty_invariants Finset.univ hne z zy
  have hst_eq : st = st' := by
    have : GuardedEntropyState.nonempty st = GuardedEntropyState.nonempty st' :=
      hfold.symm.trans hfold'
    injection this
  rw [← hst_eq] at hZ' hW'
  have hzy : st.zy = z y := by
    rw [hzy_sum]
    simp [zy]
  have h1s_pos : 0 < 1 + st.s' := by linarith
  have h1s_ge_one : 1 ≤ 1 + st.s' := by linarith
  have hlog_nn : 0 ≤ Real.log (1 + st.s') := Real.log_nonneg h1s_ge_one
  have hratio_nn : 0 ≤ st.t / (1 + st.s') := div_nonneg ht_nn (le_of_lt h1s_pos)
  have hlse : logSumExp z = st.m + Real.log (1 + st.s') := by
    unfold logSumExp
    rw [← hZ']
    unfold CenteredEntropyState.Z
    rw [Real.log_mul (ne_of_gt h1s_pos) (ne_of_gt (Real.exp_pos st.m)), Real.log_exp]
    ring
  have hmean : ∑ i : Fin n, softmax z i * z i = st.m - st.t / (1 + st.s') := by
    have hsum_eq : ∑ i : Fin n, softmax z i * z i = st.W / st.Z := by
      rw [hW', hZ', Finset.sum_div]
      refine Finset.sum_congr rfl ?_
      intro i _
      unfold softmax
      ring
    rw [hsum_eq]
    unfold CenteredEntropyState.W CenteredEntropyState.Z
    have h1s_ne : 1 + st.s' ≠ 0 := ne_of_gt h1s_pos
    have hexp_ne : Real.exp st.m ≠ 0 := ne_of_gt (Real.exp_pos st.m)
    field_simp [h1s_ne, hexp_ne]
  have hent : shannonEntropy (softmax z) = Real.log (1 + st.s') + st.t / (1 + st.s') := by
    rw [shannonEntropy_softmax_eq hn z, hlse, hmean]
    ring
  have hlogp : Real.log (softmax z y) = (st.zy - st.m) - Real.log (1 + st.s') := by
    rw [log_softmax_eq hn z y, hlse, hzy]
    ring
  have hce : -Real.log (softmax z y) = (st.m - st.zy) + Real.log (1 + st.s') := by
    rw [hlogp]
    ring
  have hmy_nn : 0 ≤ st.m - st.zy := by
    rw [hm, hzy]
    exact sub_nonneg.mpr (Finset.le_sup' (f := z) (Finset.mem_univ y))
  exact ⟨st, hfold, hm, hs'_eq, ht_eq, hzy, hs'_nn, ht_nn,
    fun i_star h => herase i_star (Finset.mem_univ i_star) h,
    hent, hlog_nn, hratio_nn, hlogp, hce, hmy_nn, hmean⟩

end Wave5THMD2D7
