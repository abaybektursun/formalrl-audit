import Mathlib

namespace ComparatorChallenges.PairwiseLOOLowerBound

/-!
Exact deterministic adaptive query complexity (`2K - 3`) for pairwise leave-one-out (LOO)
tournament score differentials, paired with the exact 2-query randomized unbiased separation.

Scope: noise-free exact pairwise entry queries `(a, b) ↦ P a b` on valid skew-symmetric
tournaments (`P a b + P b a = 1`, `P a b ∈ [0, 1]`). Deterministic exact computation for any
distinct pair `(i, j)` (`K ≥ 2`) requires and achieves exactly `2K - 3` queries on every valid
input (even adaptively via arbitrary real-branching decision trees), whereas relaxing deterministic
exactness to randomized unbiasedness drops the query count to 2 uniformly sampled entries for all
`K ≥ 2` (strictly below `2K - 3` whenever `K ≥ 3`).
-/

/-- Skew-symmetric pairwise win-rate matrix condition `P a b + P b a = 1`. -/
def IsSkewTournament {K : ℕ} (P : Fin K → Fin K → ℝ) : Prop :=
  ∀ a b : Fin K, P a b + P b a = 1

/-- Valid `[0, 1]`-valued skew-symmetric probability tournament. -/
def ValidTournament {K : ℕ} (P : Fin K → Fin K → ℝ) : Prop :=
  IsSkewTournament P ∧ ∀ a b : Fin K, 0 ≤ P a b ∧ P a b ≤ 1

/-- Leave-one-out row mean `P̄_i = (K - 1)⁻¹ ∑_{m ≠ i} P i m`. -/
noncomputable def looRowMean {K : ℕ} (P : Fin K → Fin K → ℝ) (i : Fin K) : ℝ :=
  (∑ m ∈ Finset.univ.erase i, P i m) / ((K : ℝ) - 1)

/-- Exact leave-one-out pairwise score differential `P̄_i - P̄_j`. -/
noncomputable def looDiff {K : ℕ} (P : Fin K → Fin K → ℝ) (i j : Fin K) : ℝ :=
  looRowMean P i - looRowMean P j

/-- The `2K - 3` unordered (upper-triangular) comparison pairs incident to `i` or `j`. -/
def starPairs {K : ℕ} (i j : Fin K) : Finset (Fin K × Fin K) :=
  Finset.univ.filter (fun p : Fin K × Fin K =>
    p.1 < p.2 ∧ (p.1 = i ∨ p.1 = j ∨ p.2 = i ∨ p.2 = j))

/-- Deterministic adaptive pairwise comparison algorithm (real-branching decision tree):
    either halt and output a real value, or query an ordered entry `(a, b)` and branch
    arbitrarily on the revealed value `P a b`. -/
inductive QAlg (K : ℕ) : Type
  | answer (r : ℝ) : QAlg K
  | query (a b : Fin K) (next : ℝ → QAlg K) : QAlg K

/-- Output returned by decision tree `alg` on tournament `P`. -/
noncomputable def QAlg.run {K : ℕ} (alg : QAlg K) (P : Fin K → Fin K → ℝ) : ℝ :=
  QAlg.rec (fun r => r) (fun a b _ ih => ih (P a b)) alg

/-- Ordered list of pairwise entries queried by `alg` along its execution on `P`. -/
noncomputable def QAlg.asked {K : ℕ} (alg : QAlg K) (P : Fin K → Fin K → ℝ) : List (Fin K × Fin K) :=
  QAlg.rec (fun _ => []) (fun a b _ ih => (a, b) :: ih (P a b)) alg

/-! ### Private helper lemmas (star-pair combinatorics, adversarial perturbation, decision trees) -/

private def vstar {K : ℕ} (x : Fin K) : Finset (Fin K × Fin K) :=
  Finset.univ.filter (fun p : Fin K × Fin K => p.1 < p.2 ∧ (p.1 = x ∨ p.2 = x))

private lemma mem_vstar {K : ℕ} (x : Fin K) (p : Fin K × Fin K) :
    p ∈ vstar x ↔ p.1 < p.2 ∧ (p.1 = x ∨ p.2 = x) := by
  simp [vstar]

private lemma mem_starPairs {K : ℕ} (i j : Fin K) (p : Fin K × Fin K) :
    p ∈ starPairs i j ↔ p.1 < p.2 ∧ (p.1 = i ∨ p.1 = j ∨ p.2 = i ∨ p.2 = j) := by
  simp [starPairs]

private lemma two_le_of_ne {K : ℕ} {i j : Fin K} (hij : i ≠ j) : 2 ≤ K := by
  have h1 := i.isLt
  have h2 := j.isLt
  have h3 : i.val ≠ j.val := fun h => hij (Fin.ext h)
  omega

private lemma card_vstar {K : ℕ} (x : Fin K) : (vstar x).card = K - 1 := by
  have h : (vstar x).card = (Finset.univ.erase x).card := by
    refine Finset.card_nbij' (fun p : Fin K × Fin K => if p.1 = x then p.2 else p.1)
      (fun m : Fin K => if x < m then (x, m) else (m, x)) ?_ ?_ ?_ ?_
    · rintro ⟨a, b⟩ hp
      have hp' := (mem_vstar x (a, b)).1 (Finset.mem_coe.1 hp)
      simp only at hp'
      simp only [Finset.coe_erase, Finset.coe_univ, Set.mem_sdiff, Set.mem_univ,
        Set.mem_singleton_iff, true_and]
      split_ifs with h1
      · subst h1; exact (ne_of_lt hp'.1).symm
      · exact h1
    · intro m hm
      have hm' : m ≠ x := by simpa using hm
      simp only [Finset.mem_coe, mem_vstar]
      split_ifs with h1
      · exact ⟨h1, Or.inl rfl⟩
      · exact ⟨lt_of_le_of_ne (not_lt.1 h1) hm', Or.inr rfl⟩
    · rintro ⟨a, b⟩ hp
      have hp' := (mem_vstar x (a, b)).1 (Finset.mem_coe.1 hp)
      simp only at hp'
      obtain ⟨hab, hx⟩ := hp'
      by_cases h1 : a = x
      · subst h1; simp [hab]
      · have hb : b = x := by tauto
        subst hb; simp [h1, not_lt.2 (le_of_lt hab)]
    · intro m hm
      have hm' : m ≠ x := by simpa using hm
      by_cases h1 : x < m
      · simp [h1]
      · simp [h1, hm']
  rw [h, Finset.card_erase_of_mem (Finset.mem_univ x), Finset.card_univ, Fintype.card_fin]

private lemma starPairs_eq_union {K : ℕ} (i j : Fin K) : starPairs i j = vstar i ∪ vstar j := by
  ext p
  rw [Finset.mem_union, mem_starPairs, mem_vstar, mem_vstar]
  tauto

private lemma card_vstar_inter {K : ℕ} (i j : Fin K) (hij : i ≠ j) :
    (vstar i ∩ vstar j).card = 1 := by
  rw [Finset.card_eq_one]
  rcases lt_or_gt_of_ne hij with h | h
  · refine ⟨(i, j), ?_⟩
    ext ⟨a, b⟩
    simp only [Finset.mem_inter, mem_vstar, Finset.mem_singleton, Prod.mk.injEq]
    constructor
    · rintro ⟨⟨hab, h1⟩, ⟨-, h2⟩⟩; omega
    · rintro ⟨rfl, rfl⟩; exact ⟨⟨h, Or.inl rfl⟩, ⟨h, Or.inr rfl⟩⟩
  · refine ⟨(j, i), ?_⟩
    ext ⟨a, b⟩
    simp only [Finset.mem_inter, mem_vstar, Finset.mem_singleton, Prod.mk.injEq]
    constructor
    · rintro ⟨⟨hab, h1⟩, ⟨-, h2⟩⟩; omega
    · rintro ⟨rfl, rfl⟩; exact ⟨⟨h, Or.inr rfl⟩, ⟨h, Or.inl rfl⟩⟩

private lemma card_starPairs {K : ℕ} {i j : Fin K} (hij : i ≠ j) :
    (starPairs i j).card = 2 * K - 3 := by
  have hK := two_le_of_ne hij
  have h := Finset.card_union_add_card_inter (vstar i) (vstar j)
  rw [← starPairs_eq_union, card_vstar_inter i j hij, card_vstar, card_vstar] at h
  omega

private lemma looRowMean_eq {K : ℕ} {P : Fin K → Fin K → ℝ} (hP : IsSkewTournament P) (a : Fin K) :
    looRowMean P a = (∑ m : Fin K, P a m - 1 / 2) / ((K : ℝ) - 1) := by
  have hdiag : P a a = 1 / 2 := by have := hP a a; linarith
  unfold looRowMean
  rw [Finset.sum_erase_eq_sub (Finset.mem_univ a), hdiag]

private def perturb {K : ℕ} (P : Fin K → Fin K → ℝ) (a b : Fin K) (ε : ℝ) : Fin K → Fin K → ℝ :=
  fun c d => P c d +
    ε * ((if c = a ∧ d = b then (1 : ℝ) else 0) - (if c = b ∧ d = a then (1 : ℝ) else 0))

private lemma perturb_skew {K : ℕ} {P : Fin K → Fin K → ℝ} (hP : IsSkewTournament P) (a b : Fin K)
    (ε : ℝ) : IsSkewTournament (perturb P a b ε) := by
  intro c d
  have e1 : (d = a ∧ c = b) ↔ (c = b ∧ d = a) := and_comm
  have e2 : (d = b ∧ c = a) ↔ (c = a ∧ d = b) := and_comm
  simp only [perturb, e1, e2]
  linear_combination hP c d

private lemma perturb_agree {K : ℕ} (P : Fin K → Fin K → ℝ) (a b : Fin K) (ε : ℝ) (c d : Fin K)
    (h1 : (c, d) ≠ (a, b)) (h2 : (c, d) ≠ (b, a)) : perturb P a b ε c d = P c d := by
  have h1' : ¬(c = a ∧ d = b) := fun h => h1 (Prod.ext h.1 h.2)
  have h2' : ¬(c = b ∧ d = a) := fun h => h2 (Prod.ext h.1 h.2)
  simp only [perturb, ite_eq_right h1', ite_eq_right h2']
  ring

private lemma perturb_ab {K : ℕ} (P : Fin K → Fin K → ℝ) {a b : Fin K} (hab : a ≠ b) (ε : ℝ) :
    perturb P a b ε a b = P a b + ε := by
  have h2' : ¬(a = b ∧ b = a) := fun h => hab h.1
  simp only [perturb, ite_eq_right h2', and_self, ite_true]
  ring

private lemma perturb_ba {K : ℕ} (P : Fin K → Fin K → ℝ) {a b : Fin K} (hab : a ≠ b) (ε : ℝ) :
    perturb P a b ε b a = P b a - ε := by
  have h2' : ¬(b = a ∧ a = b) := fun h => hab h.2
  simp only [perturb, ite_eq_right h2', and_self, ite_true]
  ring

private lemma perturb_rowsum {K : ℕ} (P : Fin K → Fin K → ℝ) (a b : Fin K) (ε : ℝ) (x : Fin K) :
    ∑ m : Fin K, perturb P a b ε x m =
      ∑ m : Fin K, P x m +
        ε * ((if x = a then (1 : ℝ) else 0) - (if x = b then (1 : ℝ) else 0)) := by
  have h1 : ∀ u v : Fin K,
      ∑ m : Fin K, (if x = u ∧ m = v then (1 : ℝ) else 0) = if x = u then (1 : ℝ) else 0 := by
    intro u v
    by_cases h : x = u <;> simp [h]
  simp only [perturb, Finset.sum_add_distrib, ← Finset.mul_sum, Finset.sum_sub_distrib, h1]

private lemma looDiff_perturb {K : ℕ} {P : Fin K → Fin K → ℝ} (hP : IsSkewTournament P) (a b : Fin K)
    (ε : ℝ) (i j : Fin K) :
    looDiff (perturb P a b ε) i j = looDiff P i j +
      ε * (((if i = a then (1 : ℝ) else 0) - (if i = b then (1 : ℝ) else 0)) -
        ((if j = a then (1 : ℝ) else 0) - (if j = b then (1 : ℝ) else 0))) / ((K : ℝ) - 1) := by
  unfold looDiff
  rw [looRowMean_eq (perturb_skew hP a b ε) i, looRowMean_eq (perturb_skew hP a b ε) j,
    looRowMean_eq hP i, looRowMean_eq hP j, perturb_rowsum, perturb_rowsum]
  ring

private lemma coef_ne_zero {K : ℕ} {i j : Fin K} (hij : i ≠ j) {a b : Fin K}
    (hp : (a, b) ∈ starPairs i j) :
    ((if i = a then (1 : ℝ) else 0) - (if i = b then (1 : ℝ) else 0)) -
      ((if j = a then (1 : ℝ) else 0) - (if j = b then (1 : ℝ) else 0)) ≠ 0 := by
  obtain ⟨hab, hmem⟩ := (mem_starPairs i j (a, b)).1 hp
  simp only at hab hmem
  have hab' : a ≠ b := ne_of_lt hab
  by_cases h1 : i = a
  · have h2 : i ≠ b := fun h => hab' (h1.symm.trans h)
    have h3 : j ≠ a := fun h => hij (h1.trans h.symm)
    rw [ite_eq_left h1, ite_eq_right h2, ite_eq_right h3]
    split_ifs <;> norm_num
  · by_cases h4 : j = b
    · have h2 : i ≠ b := fun h => hij (h.trans h4.symm)
      have h3 : j ≠ a := fun h => hab' (h.symm.trans h4)
      rw [ite_eq_right h1, ite_eq_right h2, ite_eq_right h3, ite_eq_left h4]
      norm_num
    · by_cases h3 : j = a
      · rw [ite_eq_right h1, ite_eq_left h3, ite_eq_right h4]
        split_ifs <;> norm_num
      · have h2 : i = b := by
          rcases hmem with h | h | h | h
          · exact absurd h.symm h1
          · exact absurd h.symm h3
          · exact h.symm
          · exact absurd h.symm h4
        rw [ite_eq_right h1, ite_eq_left h2, ite_eq_right h3, ite_eq_right h4]
        norm_num

private lemma exists_adversary {K : ℕ} {i j : Fin K} (hij : i ≠ j) {P : Fin K → Fin K → ℝ}
    (hP : ValidTournament P) {p : Fin K × Fin K} (hp : p ∈ starPairs i j) :
    ∃ P' : Fin K → Fin K → ℝ, ValidTournament P' ∧
      (∀ c d : Fin K, (c, d) ≠ p → (c, d) ≠ p.swap → P' c d = P c d) ∧
      looDiff P' i j ≠ looDiff P i j := by
  obtain ⟨a, b⟩ := p
  have hab : a ≠ b := ne_of_lt ((mem_starPairs i j (a, b)).1 hp).1
  have hK : (2 : ℝ) ≤ (K : ℝ) := by exact_mod_cast two_le_of_ne hij
  have hK1 : (K : ℝ) - 1 ≠ 0 := by linarith
  obtain ⟨hskew, hrange⟩ := hP
  have hsum := hskew a b
  have h0 := (hrange a b).1
  have h1 := (hrange a b).2
  obtain ⟨ε, hε0, hεlo, hεhi⟩ : ∃ ε : ℝ, ε ≠ 0 ∧ 0 ≤ P a b + ε ∧ P a b + ε ≤ 1 := by
    by_cases hlt : P a b < 1
    · exact ⟨(1 - P a b) / 2, by intro h; linarith, by linarith, by linarith⟩
    · have h1' : P a b = 1 := le_antisymm h1 (not_lt.1 hlt)
      exact ⟨-(1 / 2), by norm_num, by rw [h1']; norm_num, by rw [h1']; norm_num⟩
  refine ⟨perturb P a b ε, ⟨perturb_skew hskew a b ε, ?_⟩, ?_, ?_⟩
  · intro c d
    by_cases hcd1 : (c, d) = (a, b)
    · obtain ⟨rfl, rfl⟩ := Prod.mk.inj hcd1
      rw [perturb_ab P hab ε]
      exact ⟨hεlo, hεhi⟩
    · by_cases hcd2 : (c, d) = (b, a)
      · obtain ⟨rfl, rfl⟩ := Prod.mk.inj hcd2
        rw [perturb_ba P hab ε]
        constructor <;> linarith
      · rw [perturb_agree P a b ε c d hcd1 hcd2]
        exact hrange c d
  · intro c d hcd1 hcd2
    exact perturb_agree P a b ε c d hcd1 hcd2
  · rw [looDiff_perturb hskew a b ε i j]
    intro h
    have hne : ε * (((if i = a then (1 : ℝ) else 0) - (if i = b then (1 : ℝ) else 0)) -
        ((if j = a then (1 : ℝ) else 0) - (if j = b then (1 : ℝ) else 0))) / ((K : ℝ) - 1) ≠ 0 :=
      div_ne_zero (mul_ne_zero hε0 (coef_ne_zero hij hp)) hK1
    apply hne
    linarith

private lemma card_ge_of_cover {K : ℕ} {i j : Fin K} (hij : i ≠ j) (Q : Finset (Fin K × Fin K))
    (hcov : ∀ p ∈ starPairs i j, p ∈ Q ∨ p.swap ∈ Q) : 2 * K - 3 ≤ Q.card := by
  rw [← card_starPairs hij]
  have hsub : starPairs i j ⊆
      Q.image (fun p : Fin K × Fin K => if p.1 < p.2 then p else p.swap) := by
    intro p hp
    have hlt : p.1 < p.2 := ((mem_starPairs i j p).1 hp).1
    rw [Finset.mem_image]
    rcases hcov p hp with h | h
    · exact ⟨p, h, by rw [ite_eq_left hlt]⟩
    · refine ⟨p.swap, h, ?_⟩
      have hnot : ¬(p.swap.1 < p.swap.2) := by
        simp only [Prod.fst_swap, Prod.snd_swap]
        exact not_lt.2 hlt.le
      rw [ite_eq_right hnot, Prod.swap_swap]
  exact (Finset.card_le_card hsub).trans Finset.card_image_le

private lemma qalg_path_congr {K : ℕ} (alg : QAlg K) (P P' : Fin K → Fin K → ℝ)
    (h : ∀ q ∈ alg.asked P, P' q.1 q.2 = P q.1 q.2) :
    alg.asked P' = alg.asked P ∧ alg.run P' = alg.run P := by
  induction alg with
  | answer r => exact ⟨rfl, rfl⟩
  | query a b next ih =>
    have hab : P' a b = P a b := h (a, b) (List.mem_cons_self)
    have h' : ∀ q ∈ (next (P a b)).asked P, P' q.1 q.2 = P q.1 q.2 :=
      fun q hq => h q (List.mem_cons_of_mem (a, b) hq)
    obtain ⟨h1, h2⟩ := ih (P a b) h'
    constructor
    · change (a, b) :: (next (P' a b)).asked P' = (a, b) :: (next (P a b)).asked P
      rw [hab, h1]
    · change (next (P' a b)).run P' = (next (P a b)).run P
      rw [hab, h2]

private def qalgOfList {K : ℕ} : List (Fin K × Fin K) → (List ℝ → ℝ) → QAlg K
  | [], dec => QAlg.answer (dec [])
  | q :: l, dec => QAlg.query q.1 q.2 (fun x => qalgOfList l (fun xs => dec (x :: xs)))

private lemma qalgOfList_run {K : ℕ} (l : List (Fin K × Fin K)) (dec : List ℝ → ℝ)
    (P : Fin K → Fin K → ℝ) :
    (qalgOfList l dec).run P = dec (l.map (fun q => P q.1 q.2)) := by
  induction l generalizing dec with
  | nil => rfl
  | cons q l ih =>
    change (qalgOfList l (fun xs => dec (P q.1 q.2 :: xs))).run P = _
    rw [ih, List.map_cons]

private lemma qalgOfList_asked {K : ℕ} (l : List (Fin K × Fin K)) (dec : List ℝ → ℝ)
    (P : Fin K → Fin K → ℝ) :
    (qalgOfList l dec).asked P = l := by
  induction l generalizing dec with
  | nil => rfl
  | cons q l ih =>
    change q :: (qalgOfList l (fun xs => dec (P q.1 q.2 :: xs))).asked P = q :: l
    rw [ih]

/-! ### Main theorems -/

/-- 1. Exact `2K - 3` deterministic adaptive query lower bound (`∀ K ≥ 2`, `i ≠ j`):
    any deterministic adaptive decision tree `alg : QAlg K` outputting exact `looDiff P i j`
    on every valid tournament `P` must, on EVERY valid input `P`, query every one of the
    `2K - 3` unordered star pairs `p ∈ starPairs i j` in at least one orientation, and hence
    make at least `2K - 3` queries. -/
theorem deterministic_adaptive_loo_query_lower_bound {K : ℕ} {i j : Fin K} (hij : i ≠ j)
    (alg : QAlg K)
    (hexact : ∀ P : Fin K → Fin K → ℝ, ValidTournament P → alg.run P = looDiff P i j)
    (P : Fin K → Fin K → ℝ) (hP : ValidTournament P) :
    2 ≤ K ∧
    (starPairs i j).card = 2 * K - 3 ∧
    (∀ p ∈ starPairs i j, p ∈ alg.asked P ∨ p.swap ∈ alg.asked P) ∧
    2 * K - 3 ≤ (alg.asked P).length := by
  classical
  have hcov : ∀ p ∈ starPairs i j, p ∈ alg.asked P ∨ p.swap ∈ alg.asked P := by
    intro p hp
    by_contra hcon
    push Not at hcon
    obtain ⟨h1, h2⟩ := hcon
    obtain ⟨P', hP', hagree, hne⟩ := exists_adversary hij hP hp
    apply hne
    rw [← hexact P' hP', ← hexact P hP]
    refine (qalg_path_congr alg P P' ?_).2
    intro q hq
    apply hagree q.1 q.2
    · intro h; apply h1; rw [← h]; exact hq
    · intro h; apply h2; rw [← h]; exact hq
  have hcov' : ∀ p ∈ starPairs i j,
      p ∈ (alg.asked P).toFinset ∨ p.swap ∈ (alg.asked P).toFinset := by
    intro p hp
    rw [List.mem_toFinset, List.mem_toFinset]
    exact hcov p hp
  exact ⟨two_le_of_ne hij, card_starPairs hij, hcov,
    (card_ge_of_cover hij _ hcov').trans (List.toFinset_card_le _)⟩

/-- 2. Exact `2K - 3` deterministic tightness and round-robin query savings:
    (i) `starPairs i j` has exact cardinality `2K - 3` and determines `looDiff P i j` on all
        skew-symmetric tournaments;
    (ii) there exists a deterministic algorithm `alg : QAlg K` that outputs exact `looDiff P i j`
         on every skew-symmetric tournament (hence every valid tournament) using exactly
         `2K - 3` queries on every input;
    (iii) for all `K ≥ 4`, `2K - 3` is strictly smaller than the full `K(K - 1) / 2` round-robin. -/
theorem deterministic_adaptive_loo_query_tight {K : ℕ} {i j : Fin K} (hij : i ≠ j) :
    (starPairs i j).card = 2 * K - 3 ∧
    (∀ P P' : Fin K → Fin K → ℝ, IsSkewTournament P → IsSkewTournament P' →
      (∀ q ∈ starPairs i j, P q.1 q.2 = P' q.1 q.2) → looDiff P i j = looDiff P' i j) ∧
    (∃ alg : QAlg K,
      (∀ P : Fin K → Fin K → ℝ, IsSkewTournament P → alg.run P = looDiff P i j) ∧
      ∀ P : Fin K → Fin K → ℝ, (alg.asked P).length = 2 * K - 3) ∧
    (4 ≤ K → 2 * K - 3 < K * (K - 1) / 2) := by
  classical
  have hcard := card_starPairs hij
  have hdet : ∀ P P' : Fin K → Fin K → ℝ, IsSkewTournament P → IsSkewTournament P' →
      (∀ q ∈ starPairs i j, P q.1 q.2 = P' q.1 q.2) → looDiff P i j = looDiff P' i j := by
    intro P P' hP hP' hagree
    have hrow : ∀ x : Fin K, (x = i ∨ x = j) → ∀ m : Fin K, m ≠ x → P x m = P' x m := by
      intro x hx m hm
      rcases lt_or_gt_of_ne hm with hlt | hlt
      · have hmem : (m, x) ∈ starPairs i j := by
          rw [mem_starPairs]
          exact ⟨hlt, by rcases hx with hx | hx <;> [exact Or.inr (Or.inr (Or.inl hx)); exact Or.inr (Or.inr (Or.inr hx))]⟩
        have h1 := hagree (m, x) hmem
        have h2 := hP x m
        have h3 := hP' x m
        linarith
      · have hmem : (x, m) ∈ starPairs i j := by
          rw [mem_starPairs]
          exact ⟨hlt, by rcases hx with hx | hx <;> [exact Or.inl hx; exact Or.inr (Or.inl hx)]⟩
        exact hagree (x, m) hmem
    unfold looDiff looRowMean
    have hsi : ∑ m ∈ Finset.univ.erase i, P i m = ∑ m ∈ Finset.univ.erase i, P' i m :=
      Finset.sum_congr rfl fun m hm => hrow i (Or.inl rfl) m (Finset.ne_of_mem_erase hm)
    have hsj : ∑ m ∈ Finset.univ.erase j, P j m = ∑ m ∈ Finset.univ.erase j, P' j m :=
      Finset.sum_congr rfl fun m hm => hrow j (Or.inr rfl) m (Finset.ne_of_mem_erase hm)
    rw [hsi, hsj]
  have halg : ∃ alg : QAlg K,
      (∀ P : Fin K → Fin K → ℝ, IsSkewTournament P → alg.run P = looDiff P i j) ∧
      ∀ P : Fin K → Fin K → ℝ, (alg.asked P).length = 2 * K - 3 := by
    let Q := starPairs i j
    refine ⟨qalgOfList Q.toList (fun vs =>
      if h : ∃ P : Fin K → Fin K → ℝ, IsSkewTournament P ∧ Q.toList.map (fun q => P q.1 q.2) = vs
        then looDiff h.choose i j else 0), ?_, ?_⟩
    · intro P hP
      rw [qalgOfList_run]
      have h : ∃ P' : Fin K → Fin K → ℝ,
          IsSkewTournament P' ∧ Q.toList.map (fun q => P' q.1 q.2) = Q.toList.map (fun q => P q.1 q.2) :=
        ⟨P, hP, rfl⟩
      simp only [h, ↓reduceDIte]
      apply hdet _ _ h.choose_spec.1 hP
      intro q hq
      exact List.map_inj_left.1 h.choose_spec.2 q (Finset.mem_toList.2 hq)
    · intro P
      rw [qalgOfList_asked, Finset.length_toList]
      exact hcard
  have hsavings : 4 ≤ K → 2 * K - 3 < K * (K - 1) / 2 := by
    intro hK4
    have hmul : 2 * (2 * K - 3) + 1 < K * (K - 1) := by
      have : K * (K - 1) = (K - 4) * (K - 4) + 7 * (K - 4) + 12 := by
        zify [show 1 ≤ K by omega, show 4 ≤ K by omega]
        ring
      omega
    omega
  exact ⟨hcard, hdet, halg, hsavings⟩

/-- 3. Exact 2-query randomized unbiased separation:
    for all `K ≥ 2`, ANY matrix `P : Fin K → Fin K → ℝ`, and any `i j : Fin K`, drawing
    `m ≠ i` and `m' ≠ j` independently and uniformly (2 pairwise entry queries `P i m`, `P j m'`)
    yields an exact unbiased estimator of `looDiff P i j`; for all `K ≥ 3`, `2 < 2K - 3`,
    separating randomized unbiased estimation from deterministic exact computation. -/
theorem randomized_two_query_unbiased_separation {K : ℕ} (hK : 2 ≤ K)
    (P : Fin K → Fin K → ℝ) (i j : Fin K) :
    (∑ m ∈ Finset.univ.erase i, ∑ m' ∈ Finset.univ.erase j, (P i m - P j m')) /
        (((K : ℝ) - 1) * ((K : ℝ) - 1)) = looDiff P i j ∧
    (3 ≤ K → 2 < 2 * K - 3) := by
  have hK' : (2 : ℝ) ≤ (K : ℝ) := by exact_mod_cast hK
  have hK1 : (K : ℝ) - 1 ≠ 0 := by linarith
  have hcard : ∀ x : Fin K,
      (((Finset.univ : Finset (Fin K)).erase x).card : ℝ) = (K : ℝ) - 1 := by
    intro x
    rw [Finset.card_erase_of_mem (Finset.mem_univ x), Finset.card_univ, Fintype.card_fin,
      Nat.cast_sub (by omega), Nat.cast_one]
  refine ⟨?_, by omega⟩
  simp only [Finset.sum_sub_distrib, Finset.sum_const, nsmul_eq_mul, hcard, ← Finset.mul_sum]
  unfold looDiff looRowMean
  field_simp [hK1]

end ComparatorChallenges.PairwiseLOOLowerBound
