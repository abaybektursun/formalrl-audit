import Mathlib

namespace ComparatorChallenges.OverlongSoftAmplification

/-!
Finite-group (`G ≥ 2`) and population (`G → ∞`) analysis of KEEP-in-mean vs DROP-from-mean
truncated-completion masking under a soft overlong penalty `c ≥ 0`.

Scope: models mean-centered GRPO (`scale_rewards="none"`, no group-std division) with a hard
length cutoff (`L_cache = 0`, not TRL's piecewise-linear soft overlong ramp) and i.i.d. group
draws `ω : Fin G → Fin 3` across classes `0 = success` (payoff `1`), `1 = failure` (payoff `0`),
and `2 = truncated` (payoff `-c`).
-/

/-- 3-class payoff vector `(1, 0, -c)` for `(success, failure, truncated)`. -/
def payVec (c : ℝ) : Fin 3 → ℝ :=
  ![1, 0, -c]

/-- Population KEEP baseline retaining truncated items (`p_s - c * p_tr`). -/
def meanKeep (p_s p_tr c : ℝ) : ℝ :=
  p_s - c * p_tr

/-- Population DROP baseline excluding truncated items (`p_s / (1 - p_tr)`). -/
noncomputable def meanDrop (p_s p_tr : ℝ) : ℝ :=
  p_s / (1 - p_tr)

/-- Population unmasked mean-centered weight `payVec c s - meanKeep p_s p_tr c`. -/
def weightUnmask (p_s p_tr c : ℝ) (s : Fin 3) : ℝ :=
  payVec c s - meanKeep p_s p_tr c

/-- Population KEEP-in-mean masked weight: `0` on `s = 2`, `payVec c s - meanKeep` otherwise. -/
def weightKeep (p_s p_tr c : ℝ) (s : Fin 3) : ℝ :=
  if s = 2 then 0 else payVec c s - meanKeep p_s p_tr c

/-- Population DROP-from-mean masked weight: `0` on `s = 2`, `payVec c s - meanDrop` otherwise. -/
noncomputable def weightDrop (p_s p_tr c : ℝ) (s : Fin 3) : ℝ :=
  if s = 2 then 0 else payVec c s - meanDrop p_s p_tr

/-- Failure-truncation boundary score along direction `(0, -1, +1)`: `-w 1 + w 2`. -/
def bdyScore (w : Fin 3 → ℝ) : ℝ :=
  -w 1 + w 2

/-- i.i.d. group product probability mass `∏ g, pVec (ω g)`. -/
def groupProb {G : ℕ} (pVec : Fin 3 → ℝ) (ω : Fin G → Fin 3) : ℝ :=
  ∏ g : Fin G, pVec (ω g)

/-- Finite-group mean payoff (truncated items retained in the mean). -/
noncomputable def groupMeanPay {G : ℕ} (c : ℝ) (ω : Fin G → Fin 3) : ℝ :=
  (∑ g : Fin G, payVec c (ω g)) / (G : ℝ)

/-- Finite-group unmasked centered weight of item `g`. -/
noncomputable def groupWeightUnmask {G : ℕ} (c : ℝ) (ω : Fin G → Fin 3) (g : Fin G) : ℝ :=
  payVec c (ω g) - groupMeanPay c ω

/-- Finite-group KEEP-in-mean masked weight of item `g`. -/
noncomputable def groupWeightKeep {G : ℕ} (c : ℝ) (ω : Fin G → Fin 3) (g : Fin G) : ℝ :=
  if ω g = 2 then 0 else payVec c (ω g) - groupMeanPay c ω

/-- Non-truncated ("active") items of a group configuration `ω`. -/
def activeItems {G : ℕ} (ω : Fin G → Fin 3) : Finset (Fin G) :=
  Finset.univ.filter fun g => ω g ≠ 2

/-- Number of non-truncated items in a group configuration `ω`. -/
def groupActiveCount {G : ℕ} (ω : Fin G → Fin 3) : ℕ :=
  (activeItems ω).card

/-- Finite-group DROP-from-mean baseline (mean over non-truncated items only). -/
noncomputable def groupMeanDrop {G : ℕ} (c : ℝ) (ω : Fin G → Fin 3) : ℝ :=
  (∑ g ∈ activeItems ω, payVec c (ω g)) / (groupActiveCount ω : ℝ)

/-- Finite-group DROP-from-mean masked weight of item `g`. -/
noncomputable def groupWeightDrop {G : ℕ} (c : ℝ) (ω : Fin G → Fin 3) (g : Fin G) : ℝ :=
  if ω g = 2 then 0 else payVec c (ω g) - groupMeanDrop c ω

/-- Conditional expected KEEP weight of item `g` given class `a`. -/
noncomputable def condExpWeightKeep {G : ℕ} (p_s p_f p_tr c : ℝ) (g : Fin G) (a : Fin 3) : ℝ :=
  (∑ ω : Fin G → Fin 3,
      groupProb ![p_s, p_f, p_tr] ω * (if ω g = a then groupWeightKeep c ω g else 0))
    / ![p_s, p_f, p_tr] a

/-- Conditional expected unmasked weight of item `g` given class `a`. -/
noncomputable def condExpWeightUnmask {G : ℕ} (p_s p_f p_tr c : ℝ) (g : Fin G) (a : Fin 3) : ℝ :=
  (∑ ω : Fin G → Fin 3,
      groupProb ![p_s, p_f, p_tr] ω * (if ω g = a then groupWeightUnmask c ω g else 0))
    / ![p_s, p_f, p_tr] a

/-- Conditional expected DROP weight of item `g` given class `a`. -/
noncomputable def condExpWeightDrop {G : ℕ} (p_s p_f p_tr c : ℝ) (g : Fin G) (a : Fin 3) : ℝ :=
  (∑ ω : Fin G → Fin 3,
      groupProb ![p_s, p_f, p_tr] ω * (if ω g = a then groupWeightDrop c ω g else 0))
    / ![p_s, p_f, p_tr] a

/-- Net expected KEEP weight `E[w_KEEP]` of item `g` in a group of size `G`. -/
noncomputable def expectedWeightKeep {G : ℕ} (p_s p_f p_tr c : ℝ) (g : Fin G) : ℝ :=
  ∑ ω : Fin G → Fin 3, groupProb ![p_s, p_f, p_tr] ω * groupWeightKeep c ω g

/-- Net expected DROP weight `E[w_DROP]` of item `g` in a group of size `G`. -/
noncomputable def expectedWeightDrop {G : ℕ} (p_s p_f p_tr c : ℝ) (g : Fin G) : ℝ :=
  ∑ ω : Fin G → Fin 3, groupProb ![p_s, p_f, p_tr] ω * groupWeightDrop c ω g

/-- Finite-group DROP attenuation `e_G = E[1 / (1 + N)] = (1 - p_tr ^ G) / (G * (1 - p_tr))`. -/
noncomputable def dropInvCount (G : ℕ) (p_tr : ℝ) : ℝ :=
  (1 - p_tr ^ G) / ((G : ℝ) * (1 - p_tr))

/-! ### Private helper lemmas (finite product spaces, population weights, KEEP & DROP laws) -/

private lemma sum_pi_prod_mul_prod {ι : Type*} [Fintype ι] [DecidableEq ι] {Ω : Type*} [Fintype Ω]
    (q : Ω → ℝ) (F : ι → Ω → ℝ) :
    ∑ ω : ι → Ω, (∏ t, q (ω t)) * ∏ t, F t (ω t) = ∏ t, ∑ i, q i * F t i := by
  rw [Fintype.prod_sum]
  refine Finset.sum_congr rfl fun ω _ => ?_
  rw [Finset.prod_mul_distrib]

private lemma sum_pi_prod_eq_one {ι : Type*} [Fintype ι] [DecidableEq ι] {Ω : Type*} [Fintype Ω]
    (q : Ω → ℝ) (hq : ∑ i, q i = 1) :
    ∑ ω : ι → Ω, ∏ t, q (ω t) = 1 := by
  rw [← Fintype.prod_sum]
  simp [hq]

private lemma sum_pi_prod_mul_apply {ι : Type*} [Fintype ι] [DecidableEq ι] {Ω : Type*} [Fintype Ω]
    (q : Ω → ℝ) (hq : ∑ i, q i = 1) (g : ι) (f : Ω → ℝ) :
    ∑ ω : ι → Ω, (∏ t, q (ω t)) * f (ω g) = ∑ i, q i * f i := by
  have h := sum_pi_prod_mul_prod q (fun (t : ι) (i : Ω) => if t = g then f i else 1)
  have h1 : ∀ ω : ι → Ω, (∏ t, if t = g then f (ω t) else 1) = f (ω g) := fun ω =>
    Fintype.prod_ite_eq' g (fun t => f (ω t))
  have h2 : ∀ t : ι, (∑ i, q i * (if t = g then f i else 1))
      = if t = g then ∑ i, q i * f i else 1 := by
    intro t
    split_ifs with ht
    · rfl
    · simp [hq]
  simp only [h1, h2] at h
  rw [h, Fintype.prod_ite_eq' g (fun _ => ∑ i, q i * f i)]

private lemma sum_pi_prod_mul_apply_mul_apply {ι : Type*} [Fintype ι] [DecidableEq ι] {Ω : Type*}
    [Fintype Ω] (q : Ω → ℝ) (hq : ∑ i, q i = 1) {g g' : ι} (hgg : g ≠ g') (f h : Ω → ℝ) :
    ∑ ω : ι → Ω, (∏ t, q (ω t)) * (f (ω g) * h (ω g'))
      = (∑ i, q i * f i) * (∑ j, q j * h j) := by
  have key := sum_pi_prod_mul_prod q
    (fun (t : ι) (i : Ω) => (if t = g then f i else 1) * (if t = g' then h i else 1))
  have h1 : ∀ ω : ι → Ω,
      (∏ t, (if t = g then f (ω t) else 1) * (if t = g' then h (ω t) else 1))
        = f (ω g) * h (ω g') := fun ω => by
    rw [Finset.prod_mul_distrib, Fintype.prod_ite_eq' g (fun t => f (ω t)),
      Fintype.prod_ite_eq' g' (fun t => h (ω t))]
  have h2 : ∀ t : ι, (∑ i, q i * ((if t = g then f i else 1) * (if t = g' then h i else 1)))
      = (if t = g then ∑ i, q i * f i else 1) * (if t = g' then ∑ j, q j * h j else 1) := by
    intro t
    by_cases ht : t = g
    · have ht' : t ≠ g' := fun e => hgg (ht.symm.trans e)
      rw [ite_eq_left ht, ite_eq_right ht', mul_one]
      simp only [ite_eq_left ht, ite_eq_right ht', mul_one]
    · by_cases ht' : t = g'
      · rw [ite_eq_right ht, ite_eq_left ht', one_mul]
        simp only [ite_eq_right ht, ite_eq_left ht', one_mul]
      · rw [ite_eq_right ht, ite_eq_right ht', one_mul]
        simp only [ite_eq_right ht, ite_eq_right ht', mul_one, hq]
  simp only [h1, h2] at key
  rw [key, Finset.prod_mul_distrib, Fintype.prod_ite_eq' g (fun _ => ∑ i, q i * f i),
    Fintype.prod_ite_eq' g' (fun _ => ∑ j, q j * h j)]

private lemma sum_ite_eq_add_card_sub_one_mul {ι : Type*} [Fintype ι] [DecidableEq ι] (g : ι)
    (A B : ℝ) :
    ∑ g' : ι, (if g' = g then A else B) = A + ((Fintype.card ι : ℝ) - 1) * B := by
  have h : ∀ g' : ι, (if g' = g then A else B) = B + (if g' = g then A - B else 0) := by
    intro g'
    split_ifs <;> ring
  simp only [h]
  rw [Finset.sum_add_distrib, Finset.sum_const, Finset.sum_ite_eq' Finset.univ g (fun _ => A - B),
    ite_eq_left (Finset.mem_univ g), Finset.card_univ, nsmul_eq_mul]
  ring

private lemma prod_update_mul {ι : Type*} [Fintype ι] [DecidableEq ι] {Ω : Type*} (q : Ω → ℝ)
    (ω : ι → Ω) (g : ι) (x : Ω) :
    (∏ t, q (Function.update ω g x t)) * q (ω g) = (∏ t, q (ω t)) * q x := by
  rw [← Finset.mul_prod_erase Finset.univ (fun t => q (Function.update ω g x t)) (Finset.mem_univ g),
    ← Finset.mul_prod_erase Finset.univ (fun t => q (ω t)) (Finset.mem_univ g),
    Function.update_self]
  have h : ∏ t ∈ Finset.univ.erase g, q (Function.update ω g x t)
      = ∏ t ∈ Finset.univ.erase g, q (ω t) := by
    refine Finset.prod_congr rfl fun t ht => ?_
    rw [Function.update_of_ne (Finset.ne_of_mem_erase ht)]
  rw [h]
  ring

private lemma sum_pi_prod_resample {ι : Type*} [Fintype ι] [DecidableEq ι] {Ω : Type*} [Fintype Ω]
    (q : Ω → ℝ) (hq : ∑ i, q i = 1) (g : ι) (F : (ι → Ω) → ℝ) :
    ∑ ω : ι → Ω, (∏ t, q (ω t)) * ∑ x, q x * F (Function.update ω g x)
      = ∑ ω : ι → Ω, (∏ t, q (ω t)) * F ω := by
  have hinv : Function.Involutive
      (fun p : (ι → Ω) × Ω => ((Function.update p.1 g p.2, p.1 g) : (ι → Ω) × Ω)) := by
    intro p; simp
  have h1 : ∑ ω : ι → Ω, (∏ t, q (ω t)) * ∑ x, q x * F (Function.update ω g x)
      = ∑ p : (ι → Ω) × Ω, (∏ t, q (p.1 t)) * q p.2 * F (Function.update p.1 g p.2) := by
    rw [Fintype.sum_prod_type]
    refine Finset.sum_congr rfl fun ω _ => ?_
    rw [Finset.mul_sum]
    refine Finset.sum_congr rfl fun x _ => by ring
  have h2 : ∑ ω : ι → Ω, (∏ t, q (ω t)) * F ω
      = ∑ p : (ι → Ω) × Ω, (∏ t, q (p.1 t)) * q p.2 * F p.1 := by
    rw [Fintype.sum_prod_type]
    refine Finset.sum_congr rfl fun ω _ => ?_
    dsimp only
    rw [← Finset.sum_mul, ← Finset.mul_sum, hq, mul_one]
  rw [h1, h2]
  refine Fintype.sum_bijective _ hinv.bijective _ _ fun p => ?_
  show (∏ t, q (p.1 t)) * q p.2 * F (Function.update p.1 g p.2)
    = (∏ t, q (Function.update p.1 g p.2 t)) * q (p.1 g) * F (Function.update p.1 g p.2)
  rw [prod_update_mul]

private lemma sum_pi_prod_comp_perm {ι : Type*} [Fintype ι] [DecidableEq ι] {Ω : Type*} [Fintype Ω]
    (q : Ω → ℝ) (σ : Equiv.Perm ι) (F : (ι → Ω) → ℝ) :
    ∑ ω : ι → Ω, (∏ t, q (ω t)) * F (fun t => ω (σ t))
      = ∑ ω : ι → Ω, (∏ t, q (ω t)) * F ω := by
  refine Fintype.sum_equiv (Equiv.arrowCongr σ.symm (Equiv.refl Ω)) _ _ fun ω => ?_
  have h : (Equiv.arrowCongr σ.symm (Equiv.refl Ω)) ω = fun t => ω (σ t) := by
    ext t; simp [Equiv.arrowCongr]
  rw [h, Equiv.prod_comp σ (fun t => q (ω t))]

private lemma sum_pVec (p_s p_f p_tr : ℝ) :
    ∑ i : Fin 3, (![p_s, p_f, p_tr] : Fin 3 → ℝ) i = p_s + p_f + p_tr := by
  simp [Fin.sum_univ_three]

private lemma sum_payVec (p_s p_f p_tr c : ℝ) :
    ∑ s : Fin 3, (![p_s, p_f, p_tr] : Fin 3 → ℝ) s * payVec c s = meanKeep p_s p_tr c := by
  simp [Fin.sum_univ_three, payVec, meanKeep]
  ring

private lemma pVec_ne_zero_of_ne_two {p_s p_f p_tr : ℝ} (hs : 0 < p_s) (hf : 0 < p_f) {a : Fin 3}
    (ha : a ≠ 2) : (![p_s, p_f, p_tr] : Fin 3 → ℝ) a ≠ 0 := by
  fin_cases a
  · simpa using hs.ne'
  · simpa using hf.ne'
  · exact absurd rfl ha

private lemma groupFactor_pos {G : ℕ} (hG : 2 ≤ G) : 0 < ((G : ℝ) - 1) / (G : ℝ) := by
  have h2 : (2 : ℝ) ≤ (G : ℝ) := by exact_mod_cast hG
  exact div_pos (by linarith) (by linarith)

private lemma groupFactor_succ_tendsto :
    Filter.Tendsto (fun n : ℕ => (((n + 1 : ℕ) : ℝ) - 1) / ((n + 1 : ℕ) : ℝ)) Filter.atTop
      (nhds 1) := by
  refine (tendsto_natCast_div_add_atTop (1 : ℝ)).congr fun n => ?_
  push_cast
  ring

private lemma weightKeep_of_ne_two (p_s p_tr c : ℝ) {s : Fin 3} (hs : s ≠ 2) :
    weightKeep p_s p_tr c s = payVec c s - meanKeep p_s p_tr c := by
  rw [weightKeep, ite_eq_right hs]

private lemma weightKeep_two (p_s p_tr c : ℝ) : weightKeep p_s p_tr c 2 = 0 := by
  rw [weightKeep, ite_eq_left rfl]

private lemma weightKeep_one (p_s p_tr c : ℝ) :
    weightKeep p_s p_tr c 1 = c * p_tr - p_s := by
  rw [weightKeep_of_ne_two p_s p_tr c (by decide), payVec, meanKeep]
  simp

private lemma weightDrop_of_ne_two (p_s p_tr c : ℝ) {s : Fin 3} (hs : s ≠ 2) :
    weightDrop p_s p_tr c s = payVec c s - meanDrop p_s p_tr := by
  rw [weightDrop, ite_eq_right hs]

private lemma weightDrop_two (p_s p_tr c : ℝ) : weightDrop p_s p_tr c 2 = 0 := by
  rw [weightDrop, ite_eq_left rfl]

private lemma weightDrop_zero (p_s p_tr c : ℝ) :
    weightDrop p_s p_tr c 0 = 1 - p_s / (1 - p_tr) := by
  rw [weightDrop_of_ne_two p_s p_tr c (by decide), payVec, meanDrop]
  simp

private lemma weightDrop_one (p_s p_tr c : ℝ) :
    weightDrop p_s p_tr c 1 = -(p_s / (1 - p_tr)) := by
  rw [weightDrop_of_ne_two p_s p_tr c (by decide), payVec, meanDrop]
  simp

private lemma weightKeep_sub_weightDrop {p_s p_tr : ℝ} (c : ℝ) (h : 1 - p_tr ≠ 0) {s : Fin 3}
    (hs : s ≠ 2) :
    weightKeep p_s p_tr c s - weightDrop p_s p_tr c s = p_tr * (p_s / (1 - p_tr) + c) := by
  rw [weightKeep_of_ne_two p_s p_tr c hs, weightDrop_of_ne_two p_s p_tr c hs, meanDrop, meanKeep]
  have hm : p_s / (1 - p_tr) * (1 - p_tr) = p_s := div_mul_cancel₀ p_s h
  linear_combination hm

private lemma sum_weightKeep {p_s p_f p_tr : ℝ} (c : ℝ) (hsum : p_s + p_f + p_tr = 1) :
    ∑ s : Fin 3, (![p_s, p_f, p_tr] : Fin 3 → ℝ) s * weightKeep p_s p_tr c s =
      p_tr * (p_s + c * (1 - p_tr)) := by
  simp only [Fin.sum_univ_three, Matrix.cons_val_zero, Matrix.cons_val_one, Matrix.cons_val_two,
    Matrix.tail_cons, Matrix.head_cons, weightKeep, show (0 : Fin 3) ≠ 2 by decide,
    show (1 : Fin 3) ≠ 2 by decide, ite_false, ite_true, payVec, meanKeep]
  linear_combination (c * p_tr - p_s) * hsum

private lemma sum_weightDrop {p_s p_f p_tr : ℝ} (c : ℝ) (hsum : p_s + p_f + p_tr = 1)
    (h : 1 - p_tr ≠ 0) :
    ∑ s : Fin 3, (![p_s, p_f, p_tr] : Fin 3 → ℝ) s * weightDrop p_s p_tr c s = 0 := by
  simp only [Fin.sum_univ_three, Matrix.cons_val_zero, Matrix.cons_val_one, Matrix.cons_val_two,
    Matrix.tail_cons, Matrix.head_cons, weightDrop_zero, weightDrop_one, weightDrop_two]
  have hm : p_s / (1 - p_tr) * (1 - p_tr) = p_s := div_mul_cancel₀ p_s h
  linear_combination (-1 : ℝ) * hm - (p_s / (1 - p_tr)) * hsum

private lemma groupProb_marginal_of_sum {G : ℕ} {pVec : Fin 3 → ℝ} (hp : ∑ i, pVec i = 1)
    (g : Fin G) (a : Fin 3) :
    ∑ ω : Fin G → Fin 3, groupProb pVec ω * (if ω g = a then 1 else 0) = pVec a := by
  unfold groupProb
  rw [sum_pi_prod_mul_apply pVec hp g (fun i => if i = a then 1 else 0)]
  simp

private lemma groupProb_sum_ind_mul_pay {G : ℕ} {pVec : Fin 3 → ℝ} (hp : ∑ i, pVec i = 1) (c : ℝ)
    (g g' : Fin G) (a : Fin 3) :
    ∑ ω : Fin G → Fin 3, groupProb pVec ω * ((if ω g = a then 1 else 0) * payVec c (ω g'))
      = if g' = g then pVec a * payVec c a else pVec a * ∑ i, pVec i * payVec c i := by
  unfold groupProb
  by_cases hg : g' = g
  · rw [ite_eq_left hg, hg,
      sum_pi_prod_mul_apply pVec hp g (fun i => (if i = a then 1 else 0) * payVec c i)]
    simp
  · rw [ite_eq_right hg, sum_pi_prod_mul_apply_mul_apply pVec hp (Ne.symm hg)
      (fun i => if i = a then 1 else 0) (payVec c)]
    simp

private lemma expected_groupWeightUnmask_on_class {G : ℕ} (p_s p_f p_tr c : ℝ)
    (hsum : p_s + p_f + p_tr = 1) (g : Fin G) (a : Fin 3) :
    ∑ ω : Fin G → Fin 3,
        groupProb ![p_s, p_f, p_tr] ω * (if ω g = a then groupWeightUnmask c ω g else 0)
      = ![p_s, p_f, p_tr] a * ((((G : ℝ) - 1) / (G : ℝ)) * weightUnmask p_s p_tr c a) := by
  have hp : ∑ i : Fin 3, (![p_s, p_f, p_tr] : Fin 3 → ℝ) i = 1 :=
    (sum_pVec p_s p_f p_tr).trans hsum
  have hG : (G : ℝ) ≠ 0 := Nat.cast_ne_zero.mpr (Fin.pos g).ne'
  have hA := groupProb_marginal_of_sum hp g a
  have hB := fun g' : Fin G => groupProb_sum_ind_mul_pay hp c g g' a
  have hpt : ∀ ω : Fin G → Fin 3,
      groupProb ![p_s, p_f, p_tr] ω * (if ω g = a then groupWeightUnmask c ω g else 0)
        = payVec c a * (groupProb ![p_s, p_f, p_tr] ω * (if ω g = a then 1 else 0))
          - (∑ g' : Fin G, groupProb ![p_s, p_f, p_tr] ω *
              ((if ω g = a then 1 else 0) * payVec c (ω g'))) / (G : ℝ) := by
    intro ω
    have hite : (if ω g = a then groupWeightUnmask c ω g else 0)
        = (if ω g = a then 1 else 0) * payVec c a
          - (∑ g' : Fin G, (if ω g = a then 1 else 0) * payVec c (ω g')) / (G : ℝ) := by
      by_cases h : ω g = a
      · rw [ite_eq_left h, groupWeightUnmask, groupMeanPay, h]; simp
      · simp [h]
    have e : ∑ g' : Fin G, groupProb ![p_s, p_f, p_tr] ω *
          ((if ω g = a then 1 else 0) * payVec c (ω g'))
        = groupProb ![p_s, p_f, p_tr] ω *
          ∑ g' : Fin G, (if ω g = a then 1 else 0) * payVec c (ω g') :=
      (Finset.mul_sum _ _ _).symm
    rw [hite, e]
    ring
  simp only [hpt]
  rw [Finset.sum_sub_distrib, ← Finset.mul_sum, hA, ← Finset.sum_div, Finset.sum_comm]
  simp only [hB]
  rw [sum_ite_eq_add_card_sub_one_mul, Fintype.card_fin, sum_payVec, weightUnmask]
  field_simp
  ring

private lemma expected_groupWeightKeep_on_class_all {G : ℕ} (p_s p_f p_tr c : ℝ)
    (hsum : p_s + p_f + p_tr = 1) (g : Fin G) (a : Fin 3) :
    ∑ ω : Fin G → Fin 3,
        groupProb ![p_s, p_f, p_tr] ω * (if ω g = a then groupWeightKeep c ω g else 0)
      = ![p_s, p_f, p_tr] a * ((((G : ℝ) - 1) / (G : ℝ)) * weightKeep p_s p_tr c a) := by
  by_cases ha : a = 2
  · subst ha
    rw [weightKeep_two, mul_zero, mul_zero]
    refine Finset.sum_eq_zero fun ω _ => ?_
    by_cases h : ω g = 2
    · rw [ite_eq_left h, groupWeightKeep, ite_eq_left h, mul_zero]
    · rw [ite_eq_right h, mul_zero]
  · have hcongr : ∀ ω : Fin G → Fin 3,
        groupProb ![p_s, p_f, p_tr] ω * (if ω g = a then groupWeightKeep c ω g else 0) =
        groupProb ![p_s, p_f, p_tr] ω * (if ω g = a then groupWeightUnmask c ω g else 0) := by
      intro ω
      by_cases h : ω g = a
      · rw [ite_eq_left h, ite_eq_left h, groupWeightKeep, ite_eq_right (h ▸ ha), groupWeightUnmask]
      · rw [ite_eq_right h, ite_eq_right h]
    simp only [hcongr]
    rw [expected_groupWeightUnmask_on_class p_s p_f p_tr c hsum g a,
      weightKeep_of_ne_two p_s p_tr c ha, weightUnmask]

private lemma condExpWeightKeep_eq {G : ℕ} (p_s p_f p_tr c : ℝ) (hs : 0 < p_s) (hf : 0 < p_f)
    (hsum : p_s + p_f + p_tr = 1) (g : Fin G) (a : Fin 3) (ha : a ≠ 2) :
    condExpWeightKeep p_s p_f p_tr c g a
      = (((G : ℝ) - 1) / (G : ℝ)) * weightKeep p_s p_tr c a := by
  rw [condExpWeightKeep, expected_groupWeightKeep_on_class_all p_s p_f p_tr c hsum g a,
    mul_div_cancel_left₀ _ (pVec_ne_zero_of_ne_two hs hf ha)]

private lemma condExpWeightKeep_truncated {G : ℕ} (p_s p_f p_tr c : ℝ) (g : Fin G) :
    condExpWeightKeep p_s p_f p_tr c g 2 = 0 := by
  rw [condExpWeightKeep]
  have h0 : ∑ ω : Fin G → Fin 3,
      groupProb ![p_s, p_f, p_tr] ω * (if ω g = 2 then groupWeightKeep c ω g else 0) = 0 := by
    refine Finset.sum_eq_zero fun ω _ => ?_
    by_cases h : ω g = 2
    · rw [ite_eq_left h, groupWeightKeep, ite_eq_left h, mul_zero]
    · rw [ite_eq_right h, mul_zero]
  rw [h0, zero_div]

private lemma condExpWeightUnmask_eq {G : ℕ} (p_s p_f p_tr c : ℝ) (hs : 0 < p_s) (hf : 0 < p_f)
    (htr : 0 < p_tr) (hsum : p_s + p_f + p_tr = 1) (g : Fin G) (a : Fin 3) :
    condExpWeightUnmask p_s p_f p_tr c g a
      = (((G : ℝ) - 1) / (G : ℝ)) * weightUnmask p_s p_tr c a := by
  have hpa : (![p_s, p_f, p_tr] : Fin 3 → ℝ) a ≠ 0 := by
    fin_cases a
    · simpa using hs.ne'
    · simpa using hf.ne'
    · simpa using htr.ne'
  rw [condExpWeightUnmask, expected_groupWeightUnmask_on_class p_s p_f p_tr c hsum g a,
    mul_div_cancel_left₀ _ hpa]

private lemma expectedWeightKeep_eq {G : ℕ} (p_s p_f p_tr c : ℝ)
    (hsum : p_s + p_f + p_tr = 1) (g : Fin G) :
    expectedWeightKeep p_s p_f p_tr c g
      = (((G : ℝ) - 1) / (G : ℝ)) * (p_tr * (p_s + c * (1 - p_tr))) := by
  unfold expectedWeightKeep
  have hdec : ∀ ω : Fin G → Fin 3, groupProb ![p_s, p_f, p_tr] ω * groupWeightKeep c ω g
      = ∑ a : Fin 3,
          groupProb ![p_s, p_f, p_tr] ω * (if ω g = a then groupWeightKeep c ω g else 0) := by
    intro ω
    rw [← Finset.mul_sum, Finset.sum_ite_eq Finset.univ (ω g) (fun _ => groupWeightKeep c ω g),
      ite_eq_left (Finset.mem_univ _)]
  simp only [hdec]
  rw [Finset.sum_comm]
  simp only [expected_groupWeightKeep_on_class_all p_s p_f p_tr c hsum g]
  rw [← sum_weightKeep c hsum, Finset.mul_sum]
  refine Finset.sum_congr rfl fun a _ => by ring

private lemma groupActiveCount_eq_sum {G : ℕ} (ω : Fin G → Fin 3) :
    groupActiveCount ω = ∑ g : Fin G, if ω g ≠ 2 then 1 else 0 :=
  Finset.card_filter _ _

private lemma groupActiveCount_cast {G : ℕ} (ω : Fin G → Fin 3) :
    (groupActiveCount ω : ℝ) = ∑ g : Fin G, if ω g = 2 then 0 else 1 := by
  rw [groupActiveCount_eq_sum]
  push_cast
  refine Finset.sum_congr rfl fun g _ => ?_
  by_cases h : ω g = 2 <;> simp [h]

private lemma groupActiveCount_update {G : ℕ} (ω : Fin G → Fin 3) (g : Fin G) {x y : Fin 3}
    (hx : x ≠ 2) (hy : y ≠ 2) :
    groupActiveCount (Function.update ω g x) = groupActiveCount (Function.update ω g y) := by
  rw [groupActiveCount_eq_sum, groupActiveCount_eq_sum]
  refine Finset.sum_congr rfl fun j _ => ?_
  by_cases hj : j = g
  · subst hj; simp [hx, hy]
  · rw [Function.update_of_ne hj, Function.update_of_ne hj]

private lemma groupActiveCount_comp_perm {G : ℕ} (ω : Fin G → Fin 3) (σ : Equiv.Perm (Fin G)) :
    groupActiveCount (fun t => ω (σ t)) = groupActiveCount ω := by
  rw [groupActiveCount_eq_sum, groupActiveCount_eq_sum]
  exact Equiv.sum_comp σ (fun j => if ω j ≠ 2 then 1 else 0)

private lemma groupProb_sum_class_mul_eq {G : ℕ} {pVec : Fin 3 → ℝ} (hp : ∑ i, pVec i = 1)
    (g : Fin G) (Φ : (Fin G → Fin 3) → ℝ)
    (hΦ : ∀ ω, Φ (Function.update ω g 1) = Φ (Function.update ω g 0))
    (f : Fin 3 → ℝ) (hf : f 2 = 0) :
    (pVec 0 + pVec 1) * ∑ ω : Fin G → Fin 3, groupProb pVec ω * (f (ω g) * Φ ω)
      = (pVec 0 * f 0 + pVec 1 * f 1)
        * ∑ ω : Fin G → Fin 3, groupProb pVec ω * ((if ω g = 2 then 0 else 1) * Φ ω) := by
  have haux : ∀ (h : Fin 3 → ℝ), h 2 = 0 →
      ∑ ω : Fin G → Fin 3, groupProb pVec ω * (h (ω g) * Φ ω)
        = (pVec 0 * h 0 + pVec 1 * h 1)
          * ∑ ω : Fin G → Fin 3, groupProb pVec ω * Φ (Function.update ω g 0) := by
    intro h hh
    have hrs := (sum_pi_prod_resample pVec hp g (fun ω => h (ω g) * Φ ω)).symm
    simp only [Fin.sum_univ_three] at hrs
    change ∑ ω : Fin G → Fin 3, (∏ t, pVec (ω t)) * (h (ω g) * Φ ω) = _
    rw [hrs, Finset.mul_sum]
    refine Finset.sum_congr rfl fun ω _ => ?_
    simp only [Function.update_self, hh, hΦ ω, groupProb]
    ring
  rw [haux f hf, haux (fun i => if i = 2 then 0 else 1) (by simp)]
  have h0 : (if (0 : Fin 3) = 2 then (0 : ℝ) else 1) = 1 := by simp
  have h1 : (if (1 : Fin 3) = 2 then (0 : ℝ) else 1) = 1 := by simp
  rw [h0, h1]
  ring

private lemma groupProb_sum_active_inv {G : ℕ} {pVec : Fin 3 → ℝ} (hp : ∑ i, pVec i = 1)
    (g : Fin G) :
    ∑ ω : Fin G → Fin 3,
        groupProb pVec ω * ((if ω g = 2 then 0 else 1) * (groupActiveCount ω : ℝ)⁻¹)
      = (1 - pVec 2 ^ G) / (G : ℝ) := by
  have hG : (G : ℝ) ≠ 0 := Nat.cast_ne_zero.mpr (Fin.pos g).ne'
  have hsymm : ∀ g' : Fin G,
      ∑ ω : Fin G → Fin 3,
          groupProb pVec ω * ((if ω g' = 2 then 0 else 1) * (groupActiveCount ω : ℝ)⁻¹)
        = ∑ ω : Fin G → Fin 3,
          groupProb pVec ω * ((if ω g = 2 then 0 else 1) * (groupActiveCount ω : ℝ)⁻¹) := by
    intro g'
    have h := sum_pi_prod_comp_perm pVec (Equiv.swap g g')
      (fun ω : Fin G → Fin 3 => (if ω g = 2 then (0 : ℝ) else 1) * (groupActiveCount ω : ℝ)⁻¹)
    simp only [Equiv.swap_apply_left, groupActiveCount_comp_perm] at h
    exact h
  have hmul_inv : ∀ ω : Fin G → Fin 3,
      (groupActiveCount ω : ℝ) * (groupActiveCount ω : ℝ)⁻¹
        = 1 - ∏ j : Fin G, (if ω j = 2 then (1 : ℝ) else 0) := by
    intro ω
    by_cases h : ∀ j, ω j = 2
    · have h0 : groupActiveCount ω = 0 := by
        rw [groupActiveCount, Finset.card_eq_zero, activeItems, Finset.filter_eq_empty_iff]
        simpa using h
      rw [h0]; simp [h]
    · have h0 : groupActiveCount ω ≠ 0 := by
        intro e
        rw [groupActiveCount, Finset.card_eq_zero, activeItems, Finset.filter_eq_empty_iff] at e
        exact h (by simpa using e)
      obtain ⟨j, hj⟩ := not_forall.mp h
      rw [mul_inv_cancel₀ (Nat.cast_ne_zero.mpr h0),
        Finset.prod_eq_zero (Finset.mem_univ j) (by simp [hj]), sub_zero]
  have hall : ∑ ω : Fin G → Fin 3,
      groupProb pVec ω * ∏ j : Fin G, (if ω j = 2 then (1 : ℝ) else 0) = pVec 2 ^ G :=
    (sum_pi_prod_mul_prod (ι := Fin G) pVec (fun _ i => if i = 2 then (1 : ℝ) else 0)).trans
      (by simp)
  have htot : ∑ g' : Fin G, ∑ ω : Fin G → Fin 3,
      groupProb pVec ω * ((if ω g' = 2 then 0 else 1) * (groupActiveCount ω : ℝ)⁻¹)
        = 1 - pVec 2 ^ G := by
    rw [Finset.sum_comm]
    have hpt : ∀ ω : Fin G → Fin 3,
        ∑ g' : Fin G,
            groupProb pVec ω * ((if ω g' = 2 then 0 else 1) * (groupActiveCount ω : ℝ)⁻¹)
          = groupProb pVec ω
            - groupProb pVec ω * ∏ j : Fin G, (if ω j = 2 then (1 : ℝ) else 0) := by
      intro ω
      rw [← Finset.mul_sum, ← Finset.sum_mul, ← groupActiveCount_cast, hmul_inv, mul_sub, mul_one]
    simp only [hpt]
    rw [Finset.sum_sub_distrib, show ∑ ω : Fin G → Fin 3, groupProb pVec ω = 1 from
      sum_pi_prod_eq_one pVec hp, hall]
  rw [eq_div_iff hG, ← htot]
  simp only [hsymm]
  rw [Finset.sum_const, Finset.card_univ, Fintype.card_fin, nsmul_eq_mul, mul_comm]

private lemma groupProb_sum_class_inv {G : ℕ} {pVec : Fin 3 → ℝ} (hp : ∑ i, pVec i = 1)
    (hq : pVec 0 + pVec 1 ≠ 0) (g : Fin G) {a : Fin 3} (ha : a ≠ 2) :
    ∑ ω : Fin G → Fin 3,
        groupProb pVec ω * ((if ω g = a then 1 else 0) * (groupActiveCount ω : ℝ)⁻¹)
      = pVec a * ((1 - pVec 2 ^ G) / ((G : ℝ) * (pVec 0 + pVec 1))) := by
  have hG : (G : ℝ) ≠ 0 := Nat.cast_ne_zero.mpr (Fin.pos g).ne'
  have hΦ : ∀ ω : Fin G → Fin 3,
      (groupActiveCount (Function.update ω g 1) : ℝ)⁻¹
        = (groupActiveCount (Function.update ω g 0) : ℝ)⁻¹ := fun ω => by
    rw [groupActiveCount_update ω g (x := 1) (y := 0) (by decide) (by decide)]
  have h := groupProb_sum_class_mul_eq hp g (fun ω => (groupActiveCount ω : ℝ)⁻¹) hΦ
    (fun i => if i = a then 1 else 0) (by simp [Ne.symm ha])
  rw [groupProb_sum_active_inv hp g] at h
  have hpa : pVec 0 * (if (0 : Fin 3) = a then (1 : ℝ) else 0)
      + pVec 1 * (if (1 : Fin 3) = a then (1 : ℝ) else 0) = pVec a := by
    fin_cases a
    · simp
    · simp
    · exact absurd rfl ha
  rw [hpa] at h
  apply mul_left_cancel₀ hq
  rw [h]
  field_simp

private lemma expected_groupWeightDrop_on_class_all {G : ℕ} (p_s p_f p_tr c : ℝ)
    (hsum : p_s + p_f + p_tr = 1) (htr1 : p_tr ≠ 1) (g : Fin G) (a : Fin 3) :
    ∑ ω : Fin G → Fin 3,
        groupProb ![p_s, p_f, p_tr] ω * (if ω g = a then groupWeightDrop c ω g else 0)
      = ![p_s, p_f, p_tr] a * ((1 - dropInvCount G p_tr) * weightDrop p_s p_tr c a) := by
  by_cases ha : a = 2
  · subst ha
    rw [weightDrop_two, mul_zero, mul_zero]
    refine Finset.sum_eq_zero fun ω _ => ?_
    by_cases h : ω g = 2
    · rw [ite_eq_left h, groupWeightDrop, ite_eq_left h, mul_zero]
    · rw [ite_eq_right h, mul_zero]
  · set pVec : Fin 3 → ℝ := ![p_s, p_f, p_tr]
    have hp : ∑ i : Fin 3, pVec i = 1 := (sum_pVec p_s p_f p_tr).trans hsum
    have hq_eq : pVec 0 + pVec 1 = 1 - p_tr := by
      simp [pVec]; linarith
    have hq : pVec 0 + pVec 1 ≠ 0 := by rw [hq_eq]; exact sub_ne_zero.mpr (Ne.symm htr1)
    have hA := groupProb_marginal_of_sum hp g a
    have hsum_act : ∀ ω : Fin G → Fin 3,
        ∑ j ∈ activeItems ω, payVec c (ω j) = ∑ j : Fin G, if ω j = 0 then (1 : ℝ) else 0 := by
      intro ω
      rw [activeItems, Finset.sum_filter]
      refine Finset.sum_congr rfl fun j _ => ?_
      generalize ω j = i
      fin_cases i <;> simp [payVec]
    have hite : ∀ ω : Fin G → Fin 3,
        (if ω g = a then groupWeightDrop c ω g else 0)
          = (if ω g = a then 1 else 0) * payVec c a
            - ∑ g' : Fin G, (if ω g' = 0 then 1 else 0)
                * ((if ω g = a then 1 else 0) * (groupActiveCount ω : ℝ)⁻¹) := by
      intro ω
      by_cases h : ω g = a
      · have h2 : ω g ≠ 2 := h ▸ ha
        rw [ite_eq_left h, groupWeightDrop, ite_eq_right h2, groupMeanDrop, hsum_act,
          div_eq_mul_inv, ite_eq_left h, h, ← Finset.sum_mul]
        ring
      · simp [h]
    have hpt : ∀ ω : Fin G → Fin 3,
        groupProb pVec ω * (if ω g = a then groupWeightDrop c ω g else 0)
          = payVec c a * (groupProb pVec ω * (if ω g = a then 1 else 0))
            - ∑ g' : Fin G, groupProb pVec ω * ((if ω g' = 0 then 1 else 0)
                * ((if ω g = a then 1 else 0) * (groupActiveCount ω : ℝ)⁻¹)) := by
      intro ω
      have e : ∑ g' : Fin G, groupProb pVec ω * ((if ω g' = 0 then 1 else 0)
            * ((if ω g = a then 1 else 0) * (groupActiveCount ω : ℝ)⁻¹))
          = groupProb pVec ω * ∑ g' : Fin G, (if ω g' = 0 then 1 else 0)
            * ((if ω g = a then 1 else 0) * (groupActiveCount ω : ℝ)⁻¹) :=
        (Finset.mul_sum _ _ _).symm
      rw [hite ω, e]
      ring
    have hdiag : ∑ ω : Fin G → Fin 3, groupProb pVec ω * ((if ω g = 0 then 1 else 0)
          * ((if ω g = a then 1 else 0) * (groupActiveCount ω : ℝ)⁻¹))
        = payVec c a * (pVec a * ((1 - pVec 2 ^ G) / ((G : ℝ) * (pVec 0 + pVec 1)))) := by
      rw [← groupProb_sum_class_inv hp hq g ha, Finset.mul_sum]
      refine Finset.sum_congr rfl fun ω _ => ?_
      by_cases h : ω g = a
      · have hsind : (if a = 0 then (1 : ℝ) else 0) = payVec c a := by
          fin_cases a
          · simp [payVec]
          · simp [payVec]
          · exact absurd rfl ha
        rw [h, hsind]; ring
      · rw [ite_eq_right h]; ring
    have hothers : ∑ g' ∈ Finset.univ.erase g, ∑ ω : Fin G → Fin 3, groupProb pVec ω *
          ((if ω g' = 2 then 0 else 1)
            * ((if ω g = a then 1 else 0) * (groupActiveCount ω : ℝ)⁻¹))
        = pVec a * (1 - (1 - pVec 2 ^ G) / ((G : ℝ) * (pVec 0 + pVec 1))) := by
      rw [Finset.sum_comm]
      have hpt2 : ∀ ω : Fin G → Fin 3, ∑ g' ∈ Finset.univ.erase g, groupProb pVec ω *
            ((if ω g' = 2 then 0 else 1)
              * ((if ω g = a then 1 else 0) * (groupActiveCount ω : ℝ)⁻¹))
          = groupProb pVec ω * (if ω g = a then 1 else 0)
            - groupProb pVec ω * ((if ω g = a then 1 else 0) * (groupActiveCount ω : ℝ)⁻¹) := by
        intro ω
        rw [← Finset.mul_sum, ← Finset.sum_mul, Finset.sum_erase_eq_sub (Finset.mem_univ g),
          ← groupActiveCount_cast]
        by_cases h : ω g = a
        · have h2 : ω g ≠ 2 := h ▸ ha
          have hK : (groupActiveCount ω : ℝ) ≠ 0 := by
            refine Nat.cast_ne_zero.mpr (Finset.card_ne_zero_of_mem (a := g) ?_)
            simp [activeItems, h2]
          rw [ite_eq_left h, ite_eq_right h2]
          field_simp
        · rw [ite_eq_right h]; ring
      simp only [hpt2]
      rw [Finset.sum_sub_distrib, hA, groupProb_sum_class_inv hp hq g ha]
      ring
    have hoff : ∑ g' ∈ Finset.univ.erase g, ∑ ω : Fin G → Fin 3, groupProb pVec ω *
          ((if ω g' = 0 then 1 else 0)
            * ((if ω g = a then 1 else 0) * (groupActiveCount ω : ℝ)⁻¹))
        = pVec 0 / (pVec 0 + pVec 1)
          * (pVec a * (1 - (1 - pVec 2 ^ G) / ((G : ℝ) * (pVec 0 + pVec 1)))) := by
      rw [← hothers, Finset.mul_sum]
      refine Finset.sum_congr rfl fun g' hg' => ?_
      have hgg : g' ≠ g := Finset.ne_of_mem_erase hg'
      have hΦ : ∀ ω : Fin G → Fin 3,
          (if Function.update ω g' 1 g = a then (1 : ℝ) else 0)
              * (groupActiveCount (Function.update ω g' 1) : ℝ)⁻¹
            = (if Function.update ω g' 0 g = a then (1 : ℝ) else 0)
              * (groupActiveCount (Function.update ω g' 0) : ℝ)⁻¹ := fun ω => by
        rw [groupActiveCount_update ω g' (x := 1) (y := 0) (by decide) (by decide),
          Function.update_of_ne hgg.symm, Function.update_of_ne hgg.symm]
      have h := groupProb_sum_class_mul_eq hp g'
        (fun ω => (if ω g = a then (1 : ℝ) else 0) * (groupActiveCount ω : ℝ)⁻¹) hΦ
        (fun i => if i = 0 then 1 else 0) (by simp)
      have h0 : pVec 0 * (if (0 : Fin 3) = 0 then (1 : ℝ) else 0)
          + pVec 1 * (if (1 : Fin 3) = 0 then (1 : ℝ) else 0) = pVec 0 := by simp
      rw [h0] at h
      rw [div_mul_eq_mul_div, eq_div_iff hq, mul_comm]
      exact h
    simp only [hpt]
    rw [Finset.sum_sub_distrib, ← Finset.mul_sum, hA, Finset.sum_comm,
      ← Finset.add_sum_erase Finset.univ _ (Finset.mem_univ g), hdiag, hoff]
    rw [hq_eq, show pVec 2 = p_tr by simp [pVec], show pVec 0 = p_s by simp [pVec],
      weightDrop_of_ne_two p_s p_tr c ha, meanDrop, dropInvCount]
    ring

private lemma condExpWeightDrop_eq {G : ℕ} (p_s p_f p_tr c : ℝ) (hs : 0 < p_s) (hf : 0 < p_f)
    (hsum : p_s + p_f + p_tr = 1) (g : Fin G) (a : Fin 3) (ha : a ≠ 2) :
    condExpWeightDrop p_s p_f p_tr c g a
      = (1 - dropInvCount G p_tr) * weightDrop p_s p_tr c a := by
  have htr1 : p_tr ≠ 1 := by intro h; linarith
  rw [condExpWeightDrop, expected_groupWeightDrop_on_class_all p_s p_f p_tr c hsum htr1 g a,
    mul_div_cancel_left₀ _ (pVec_ne_zero_of_ne_two hs hf ha)]

private lemma dropInvCount_eq_geom_sum (G : ℕ) {p_tr : ℝ} (h1 : p_tr ≠ 1) :
    dropInvCount G p_tr = (∑ k ∈ Finset.range G, p_tr ^ k) / (G : ℝ) := by
  rw [dropInvCount, geom_sum_eq h1 G, div_div, mul_comm (p_tr - 1) (G : ℝ),
    ← neg_sub (p_tr ^ G) 1, ← neg_sub p_tr 1, mul_neg, neg_div_neg_eq]

private lemma dropInvCount_pos {G : ℕ} {p_tr : ℝ} (h0 : 0 ≤ p_tr) (h1 : p_tr < 1) (hG : 1 ≤ G) :
    0 < dropInvCount G p_tr := by
  have hG' : (0 : ℝ) < (G : ℝ) := Nat.cast_pos.mpr (by omega)
  rw [dropInvCount_eq_geom_sum G h1.ne]
  have hmem : 0 ∈ Finset.range G := Finset.mem_range.mpr (by omega)
  have hle : (1 : ℝ) ≤ ∑ k ∈ Finset.range G, p_tr ^ k := by
    simpa using Finset.single_le_sum (f := fun k => p_tr ^ k) (fun k _ => pow_nonneg h0 k) hmem
  exact div_pos (by linarith) hG'

private lemma dropInvCount_lt_one {G : ℕ} {p_tr : ℝ} (h0 : 0 ≤ p_tr) (h1 : p_tr < 1)
    (hG : 2 ≤ G) : dropInvCount G p_tr < 1 := by
  have hG' : (0 : ℝ) < (G : ℝ) := Nat.cast_pos.mpr (by omega)
  rw [dropInvCount_eq_geom_sum G h1.ne, div_lt_one hG']
  have hlt : ∑ k ∈ Finset.range G, p_tr ^ k < ∑ _k ∈ Finset.range G, (1 : ℝ) := by
    apply Finset.sum_lt_sum
    · intro k _; exact pow_le_one₀ h0 h1.le
    · exact ⟨1, Finset.mem_range.mpr (by omega), by simpa using h1⟩
  simpa using hlt

private lemma dropInvCount_tendsto {p_tr : ℝ} (h0 : 0 ≤ p_tr) (h1 : p_tr < 1) :
    Filter.Tendsto (fun G : ℕ => dropInvCount G p_tr) Filter.atTop (nhds 0) := by
  have hpow : Filter.Tendsto (fun G : ℕ => 1 - p_tr ^ G) Filter.atTop (nhds (1 - 0)) :=
    (tendsto_pow_atTop_nhds_zero_of_lt_one h0 h1).const_sub 1
  have hinv : Filter.Tendsto (fun G : ℕ => (1 - p_tr)⁻¹ * (G : ℝ)⁻¹) Filter.atTop
      (nhds ((1 - p_tr)⁻¹ * 0)) :=
    tendsto_inv_atTop_nhds_zero_nat.const_mul _
  have h := hpow.mul hinv
  rw [mul_zero, mul_zero] at h
  refine h.congr fun G => ?_
  rw [dropInvCount, div_eq_mul_inv, mul_inv, mul_comm (G : ℝ)⁻¹]

private lemma geom_sum_le_one_add {p : ℝ} (h0 : 0 ≤ p) (h1 : p ≤ 1) {G : ℕ} (hG : 1 ≤ G) :
    ∑ k ∈ Finset.range G, p ^ k ≤ 1 + ((G : ℝ) - 1) * p := by
  induction G, hG using Nat.le_induction with
  | base => simp
  | succ n hn ih =>
    rw [Finset.sum_range_succ]
    have hp : p ^ n ≤ p := pow_le_of_le_one h0 h1 (by omega)
    push_cast
    linarith

private lemma geom_sum_lt_one_add {p : ℝ} (h0 : 0 < p) (h1 : p < 1) {G : ℕ} (hG : 3 ≤ G) :
    ∑ k ∈ Finset.range G, p ^ k < 1 + ((G : ℝ) - 1) * p := by
  induction G, hG using Nat.le_induction with
  | base =>
    have h2 : p ^ 2 < p := by nlinarith
    simp only [Finset.sum_range_succ, Finset.sum_range_zero]
    push_cast
    linarith [h2]
  | succ n hn ih =>
    rw [Finset.sum_range_succ]
    have hp : p ^ n ≤ p := pow_le_of_le_one h0.le h1.le (by omega)
    push_cast
    linarith

/-! ### Main theorems -/

/-- 1. Exact finite-`G` (`∀ G ≥ 2`) KEEP-in-mean sign-flip conditions under soft overlong penalty
    `c ≥ 0` (mean-centered GRPO with `scale_rewards="none"`, hard cutoff `L_cache = 0`, i.i.d.
    draws):
    (i) on non-truncated classes `a ∈ {0, 1}`, `condExpWeightKeep = ((G - 1) / G) * weightKeep`;
    (ii) failure-outcome sign flip: failed non-truncated items receive strictly positive expected
         KEEP weight iff `c > p_s / p_tr`, zero iff `c = p_s / p_tr`, and negative iff
         `c < p_s / p_tr` (threshold independent of `G`);
    (iii) boundary/surviving sign flip: whenever `0 < c < p_s / p_tr`, the failure-truncation
          boundary score of KEEP-masked and unmasked conditional weights have opposite signs. -/
theorem finite_group_keep_sign_flips {G : ℕ} (hG : 2 ≤ G) (p_s p_f p_tr c : ℝ)
    (hs : 0 < p_s) (hf : 0 < p_f) (htr : 0 < p_tr) (hsum : p_s + p_f + p_tr = 1) (hc : 0 ≤ c)
    (g : Fin G) :
    (∀ a : Fin 3, a ≠ 2 →
      condExpWeightKeep p_s p_f p_tr c g a =
        (((G : ℝ) - 1) / (G : ℝ)) * weightKeep p_s p_tr c a) ∧
    (0 < condExpWeightKeep p_s p_f p_tr c g 1 ↔ p_s / p_tr < c) ∧
    (condExpWeightKeep p_s p_f p_tr c g 1 = 0 ↔ c = p_s / p_tr) ∧
    (condExpWeightKeep p_s p_f p_tr c g 1 < 0 ↔ c < p_s / p_tr) ∧
    bdyScore (condExpWeightKeep p_s p_f p_tr c g) =
      (((G : ℝ) - 1) / (G : ℝ)) * (p_s - c * p_tr) ∧
    bdyScore (condExpWeightUnmask p_s p_f p_tr c g) =
      (((G : ℝ) - 1) / (G : ℝ)) * (-c) ∧
    (0 < c → c < p_s / p_tr →
      bdyScore (condExpWeightKeep p_s p_f p_tr c g) *
        bdyScore (condExpWeightUnmask p_s p_f p_tr c g) < 0) := by
  have _ := hc
  have hr := groupFactor_pos hG
  have hkeep_eq := fun a ha => condExpWeightKeep_eq p_s p_f p_tr c hs hf hsum g a ha
  have hfail : condExpWeightKeep p_s p_f p_tr c g 1 =
      (((G : ℝ) - 1) / (G : ℝ)) * (c * p_tr - p_s) := by
    rw [hkeep_eq 1 (by decide), weightKeep_one]
  have hbdy_keep : bdyScore (condExpWeightKeep p_s p_f p_tr c g) =
      (((G : ℝ) - 1) / (G : ℝ)) * (p_s - c * p_tr) := by
    rw [bdyScore, hfail, condExpWeightKeep_truncated]
    ring
  have hbdy_unmask : bdyScore (condExpWeightUnmask p_s p_f p_tr c g) =
      (((G : ℝ) - 1) / (G : ℝ)) * (-c) := by
    rw [bdyScore, condExpWeightUnmask_eq p_s p_f p_tr c hs hf htr hsum g 1,
      condExpWeightUnmask_eq p_s p_f p_tr c hs hf htr hsum g 2,
      weightUnmask, weightUnmask, payVec, meanKeep]
    simp
    ring
  refine ⟨hkeep_eq, ?_, ?_, ?_, hbdy_keep, hbdy_unmask, ?_⟩
  · rw [hfail, mul_pos_iff_of_pos_left hr, sub_pos, div_lt_iff₀ htr]
  · rw [hfail, mul_eq_zero, eq_div_iff htr.ne', sub_eq_zero]
    exact ⟨fun h => h.resolve_left hr.ne', Or.inr⟩
  · rw [hfail, lt_div_iff₀ htr]
    constructor
    · intro h
      by_contra hcon
      push Not at hcon
      have h0 : 0 ≤ (((G : ℝ) - 1) / (G : ℝ)) * (c * p_tr - p_s) :=
        mul_nonneg hr.le (by linarith)
      linarith
    · intro h
      exact mul_neg_of_pos_of_neg hr (by linarith)
  · intro hc0 hlt
    rw [hbdy_keep, hbdy_unmask]
    have h1 : c * p_tr < p_s := (lt_div_iff₀ htr).mp hlt
    have hprod : ((((G : ℝ) - 1) / (G : ℝ)) * (p_s - c * p_tr)) *
        ((((G : ℝ) - 1) / (G : ℝ)) * (-c)) =
        ((((G : ℝ) - 1) / (G : ℝ)) ^ 2) * ((p_s - c * p_tr) * (-c)) := by ring
    rw [hprod]
    exact mul_neg_of_pos_of_neg (sq_pos_of_pos hr) (mul_neg_of_pos_of_neg (by linarith) (by linarith))

/-- 2. Exact net `E[w_KEEP]` bias amplification ratio `1 + c * (1 - p_tr) / p_s` and `F3` rate
    evaluation:
    (i) for ALL finite `G ≥ 2`, `E[w_KEEP(c)] = ((G - 1) / G) * p_tr * (p_s + c * (1 - p_tr)) > 0`,
        and the net bias amplification ratio `E[w_KEEP(c)] / E[w_KEEP(0)]` equals
        `1 + c * (1 - p_tr) / p_s` (`> 1` for `c > 0`);
    (ii) in the `G → ∞` population KEEP-vs-DROP limit, `condExpWeightKeep - condExpWeightDrop`
         converges to `p_tr * (p_s / (1 - p_tr) + c)`, whose `c`-vs-`0` ratio equals
         `1 + c * (1 - p_tr) / p_s` (note: NOT claimed as a class-conditional finite-`G`
         KEEP/DROP ratio at `G = 2, c = 0`, where that shift vanishes; see theorem 3);
    (iii) concrete `F3` GSM8K Step-0 rate evaluation (`p_s = 79/128`, `p_f = 32/128`,
          `p_tr = 17/128`, `c = 1`, `N = 128` greedy eval `pass@1 = 0.6172`, `P_trunc = 0.1328`):
          exact ratio `190 / 79` (`2.40506...`), strictly exceeding `2.40` and `2.405`. -/
theorem net_keep_bias_amplification_and_f3_witness :
    (∀ (p_s p_f p_tr c : ℝ),
      0 < p_s → 0 < p_f → 0 < p_tr → p_s + p_f + p_tr = 1 → 0 ≤ c →
      (∀ (G : ℕ), 2 ≤ G → ∀ g : Fin G,
        expectedWeightKeep p_s p_f p_tr c g =
          (((G : ℝ) - 1) / (G : ℝ)) * (p_tr * (p_s + c * (1 - p_tr))) ∧
        0 < expectedWeightKeep p_s p_f p_tr c g ∧
        expectedWeightKeep p_s p_f p_tr c g / expectedWeightKeep p_s p_f p_tr 0 g =
          1 + c * (1 - p_tr) / p_s ∧
        (0 < c →
          1 < expectedWeightKeep p_s p_f p_tr c g / expectedWeightKeep p_s p_f p_tr 0 g)) ∧
      (∀ a : Fin 3, a ≠ 2 →
        Filter.Tendsto
          (fun n : ℕ =>
            condExpWeightKeep (G := n + 1) p_s p_f p_tr c 0 a -
              condExpWeightDrop (G := n + 1) p_s p_f p_tr c 0 a)
          Filter.atTop (nhds (p_tr * (p_s / (1 - p_tr) + c))) ∧
        (weightKeep p_s p_tr c a - weightDrop p_s p_tr c a) /
          (weightKeep p_s p_tr 0 a - weightDrop p_s p_tr 0 a) =
            1 + c * (1 - p_tr) / p_s)) ∧
    (∀ (G : ℕ), 2 ≤ G → ∀ g : Fin G,
      expectedWeightKeep (79 / 128) (32 / 128) (17 / 128) 1 g /
        expectedWeightKeep (79 / 128) (32 / 128) (17 / 128) 0 g = 190 / 79) ∧
    (240 : ℝ) / 100 < 190 / 79 ∧
    (2405 : ℝ) / 1000 < 190 / 79 ∧
    (190 : ℝ) / 79 < 2406 / 1000 := by
  have hgen : ∀ (p_s p_f p_tr c : ℝ),
      0 < p_s → 0 < p_f → 0 < p_tr → p_s + p_f + p_tr = 1 → 0 ≤ c →
      (∀ (G : ℕ), 2 ≤ G → ∀ g : Fin G,
        expectedWeightKeep p_s p_f p_tr c g =
          (((G : ℝ) - 1) / (G : ℝ)) * (p_tr * (p_s + c * (1 - p_tr))) ∧
        0 < expectedWeightKeep p_s p_f p_tr c g ∧
        expectedWeightKeep p_s p_f p_tr c g / expectedWeightKeep p_s p_f p_tr 0 g =
          1 + c * (1 - p_tr) / p_s ∧
        (0 < c →
          1 < expectedWeightKeep p_s p_f p_tr c g / expectedWeightKeep p_s p_f p_tr 0 g)) ∧
      (∀ a : Fin 3, a ≠ 2 →
        Filter.Tendsto
          (fun n : ℕ =>
            condExpWeightKeep (G := n + 1) p_s p_f p_tr c 0 a -
              condExpWeightDrop (G := n + 1) p_s p_f p_tr c 0 a)
          Filter.atTop (nhds (p_tr * (p_s / (1 - p_tr) + c))) ∧
        (weightKeep p_s p_tr c a - weightDrop p_s p_tr c a) /
          (weightKeep p_s p_tr 0 a - weightDrop p_s p_tr 0 a) =
            1 + c * (1 - p_tr) / p_s) := by
    intro p_s p_f p_tr c hs hf htr hsum hc
    have h1 : 0 < 1 - p_tr := by linarith
    have hptr1 : p_tr < 1 := by linarith
    constructor
    · intro G hG g
      have hr := groupFactor_pos hG
      have hEc := expectedWeightKeep_eq p_s p_f p_tr c hsum g
      have hE0 := expectedWeightKeep_eq p_s p_f p_tr 0 hsum g
      have hpos : 0 < expectedWeightKeep p_s p_f p_tr c g := by
        rw [hEc]
        exact mul_pos hr (mul_pos htr (by nlinarith))
      have hratio : expectedWeightKeep p_s p_f p_tr c g / expectedWeightKeep p_s p_f p_tr 0 g =
          1 + c * (1 - p_tr) / p_s := by
        rw [hEc, hE0]
        have hrne : (((G : ℝ) - 1) / (G : ℝ)) ≠ 0 := hr.ne'
        have htrne : p_tr ≠ 0 := htr.ne'
        have hsne : p_s ≠ 0 := hs.ne'
        have hG1ne : (G : ℝ) - 1 ≠ 0 := by
          have : (2 : ℝ) ≤ (G : ℝ) := by exact_mod_cast hG
          linarith
        have hGne : (G : ℝ) ≠ 0 := Nat.cast_ne_zero.mpr (by omega)
        field_simp [hrne, htrne, hsne, hG1ne, hGne]
        ring
      refine ⟨hEc, hpos, hratio, ?_⟩
      intro hc0
      rw [hratio]
      have hterm : 0 < c * (1 - p_tr) / p_s := div_pos (mul_pos hc0 h1) hs
      linarith
    · intro a ha
      constructor
      · have hkeep_lim : Filter.Tendsto
            (fun n : ℕ => condExpWeightKeep (G := n + 1) p_s p_f p_tr c 0 a)
            Filter.atTop (nhds (weightKeep p_s p_tr c a)) := by
          have h := groupFactor_succ_tendsto.mul_const (weightKeep p_s p_tr c a)
          rw [one_mul] at h
          exact h.congr fun n =>
            (condExpWeightKeep_eq p_s p_f p_tr c hs hf hsum (0 : Fin (n + 1)) a ha).symm
        have hdrop_lim : Filter.Tendsto
            (fun n : ℕ => condExpWeightDrop (G := n + 1) p_s p_f p_tr c 0 a)
            Filter.atTop (nhds (weightDrop p_s p_tr c a)) := by
          have he : Filter.Tendsto (fun n : ℕ => dropInvCount (n + 1) p_tr)
              Filter.atTop (nhds 0) :=
            (Filter.tendsto_add_atTop_iff_nat 1).mpr (dropInvCount_tendsto htr.le hptr1)
          have h := (he.const_sub 1).mul_const (weightDrop p_s p_tr c a)
          rw [sub_zero, one_mul] at h
          exact h.congr fun n =>
            (condExpWeightDrop_eq p_s p_f p_tr c hs hf hsum (0 : Fin (n + 1)) a ha).symm
        have hdiff := hkeep_lim.sub hdrop_lim
        rwa [weightKeep_sub_weightDrop c h1.ne' ha] at hdiff
      · rw [weightKeep_sub_weightDrop c h1.ne' ha, weightKeep_sub_weightDrop 0 h1.ne' ha]
        have hsne : p_s ≠ 0 := hs.ne'
        have htrne : p_tr ≠ 0 := htr.ne'
        have h1ne : 1 - p_tr ≠ 0 := h1.ne'
        field_simp [hsne, htrne, h1ne]
        ring
  refine ⟨hgen, ?_, by norm_num, by norm_num, by norm_num⟩
  intro G hG g
  have hf3 := (hgen (79 / 128) (32 / 128) (17 / 128) 1
    (by norm_num) (by norm_num) (by norm_num) (by norm_num) (by norm_num)).1 G hG g
  rw [hf3.2.2.1]
  norm_num

/-- 3. Exact DROP-from-mean unbiased restoration and finite-`G` KEEP-minus-DROP boundary law:
    excluding truncated completions from both the gradient and the group mean yields:
    (i) pointwise zero-sum `∑_i groupWeightDrop c ω i = 0` in every group configuration `ω`;
    (ii) exact zero net expected weight `E[w_DROP] = 0` (zero truncation distortion for all `G ≥ 2`
         and all `c ≥ 0`);
    (iii) exact conditional DROP weight `(1 - e_G) * weightDrop` with `e_G ∈ (0, 1)`, completely
          invariant to the overlong penalty `c`, strictly positive on successes (`a = 0`) and
          strictly negative on failures (`a = 1`, no sign flip for any `c ≥ 0`);
    (iv) exact finite-`G` KEEP-minus-DROP shift identity showing that on failed items the shift
         is strictly positive iff `0 < c ∨ 3 ≤ G`, and vanishes identically at `G = 2, c = 0`. -/
theorem drop_from_mean_unbiased_restoration {G : ℕ} (hG : 2 ≤ G) (p_s p_f p_tr c : ℝ)
    (hs : 0 < p_s) (hf : 0 < p_f) (htr : 0 < p_tr) (hsum : p_s + p_f + p_tr = 1) (hc : 0 ≤ c)
    (g : Fin G) :
    (∀ ω : Fin G → Fin 3, ∑ i : Fin G, groupWeightDrop c ω i = 0) ∧
    expectedWeightDrop p_s p_f p_tr c g = 0 ∧
    0 < dropInvCount G p_tr ∧
    dropInvCount G p_tr < 1 ∧
    (∀ a : Fin 3, a ≠ 2 →
      condExpWeightDrop p_s p_f p_tr c g a =
        (1 - dropInvCount G p_tr) * weightDrop p_s p_tr c a ∧
      condExpWeightDrop p_s p_f p_tr c g a = condExpWeightDrop p_s p_f p_tr 0 g a) ∧
    0 < condExpWeightDrop p_s p_f p_tr c g 0 ∧
    condExpWeightDrop p_s p_f p_tr c g 1 < 0 ∧
    (∀ a : Fin 3, a ≠ 2 →
      condExpWeightKeep p_s p_f p_tr c g a - condExpWeightDrop p_s p_f p_tr c g a =
        (((G : ℝ) - 1) / (G : ℝ)) * (p_tr * (p_s / (1 - p_tr) + c)) +
          (dropInvCount G p_tr - 1 / (G : ℝ)) * weightDrop p_s p_tr c a) ∧
    (0 < condExpWeightKeep p_s p_f p_tr c g 1 - condExpWeightDrop p_s p_f p_tr c g 1 ↔
      0 < c ∨ 3 ≤ G) ∧
    (∀ g2 : Fin 2,
      condExpWeightKeep p_s p_f p_tr 0 g2 1 - condExpWeightDrop p_s p_f p_tr 0 g2 1 = 0) := by
  have h1 : 0 < 1 - p_tr := by linarith
  have hptr1 : p_tr < 1 := by linarith
  have hGne : (G : ℝ) ≠ 0 := Nat.cast_ne_zero.mpr (by omega)
  have hGpos : (0 : ℝ) < (G : ℝ) := Nat.cast_pos.mpr (by omega)
  have hr := groupFactor_pos hG
  have hzerosum : ∀ ω : Fin G → Fin 3, ∑ i : Fin G, groupWeightDrop c ω i = 0 := by
    intro ω
    have h : ∑ i : Fin G, groupWeightDrop c ω i
        = ∑ i ∈ activeItems ω, (payVec c (ω i) - groupMeanDrop c ω) := by
      rw [activeItems, Finset.sum_filter]
      refine Finset.sum_congr rfl fun i _ => ?_
      rw [groupWeightDrop]
      by_cases hi : ω i = 2 <;> simp [hi]
    rw [h, Finset.sum_sub_distrib, Finset.sum_const, nsmul_eq_mul]
    by_cases hK : groupActiveCount ω = 0
    · have hempty : activeItems ω = ∅ := Finset.card_eq_zero.mp hK
      simp [hempty]
    · have hK' : (groupActiveCount ω : ℝ) ≠ 0 := Nat.cast_ne_zero.mpr hK
      rw [groupMeanDrop, show (activeItems ω).card = groupActiveCount ω from rfl,
        mul_div_cancel₀ _ hK', sub_self]
  have hnet : expectedWeightDrop p_s p_f p_tr c g = 0 := by
    unfold expectedWeightDrop
    have hdec : ∀ ω : Fin G → Fin 3, groupProb ![p_s, p_f, p_tr] ω * groupWeightDrop c ω g
        = ∑ a : Fin 3,
            groupProb ![p_s, p_f, p_tr] ω * (if ω g = a then groupWeightDrop c ω g else 0) := by
      intro ω
      rw [← Finset.mul_sum, Finset.sum_ite_eq Finset.univ (ω g) (fun _ => groupWeightDrop c ω g),
        ite_eq_left (Finset.mem_univ _)]
    simp only [hdec]
    rw [Finset.sum_comm]
    simp only [expected_groupWeightDrop_on_class_all p_s p_f p_tr c hsum hptr1.ne g]
    calc ∑ a : Fin 3, (![p_s, p_f, p_tr] : Fin 3 → ℝ) a
            * ((1 - dropInvCount G p_tr) * weightDrop p_s p_tr c a)
        = (1 - dropInvCount G p_tr)
            * ∑ a : Fin 3, (![p_s, p_f, p_tr] : Fin 3 → ℝ) a * weightDrop p_s p_tr c a := by
          rw [Finset.mul_sum]
          refine Finset.sum_congr rfl fun a _ => by ring
      _ = 0 := by rw [sum_weightDrop c hsum h1.ne', mul_zero]
  have he_pos : 0 < dropInvCount G p_tr := dropInvCount_pos htr.le hptr1 (by omega)
  have he_lt1 : dropInvCount G p_tr < 1 := dropInvCount_lt_one htr.le hptr1 hG
  have hcond_drop : ∀ a : Fin 3, a ≠ 2 →
      condExpWeightDrop p_s p_f p_tr c g a =
        (1 - dropInvCount G p_tr) * weightDrop p_s p_tr c a ∧
      condExpWeightDrop p_s p_f p_tr c g a = condExpWeightDrop p_s p_f p_tr 0 g a := by
    intro a ha
    have hc1 := condExpWeightDrop_eq p_s p_f p_tr c hs hf hsum g a ha
    have hc0 := condExpWeightDrop_eq p_s p_f p_tr 0 hs hf hsum g a ha
    have hwd : weightDrop p_s p_tr c a = weightDrop p_s p_tr 0 a := by
      rw [weightDrop_of_ne_two p_s p_tr c ha, weightDrop_of_ne_two p_s p_tr 0 ha]
      fin_cases a
      · simp [payVec]
      · simp [payVec]
      · exact absurd rfl ha
    exact ⟨hc1, by rw [hc1, hc0, hwd]⟩
  have hsucc_pos : 0 < condExpWeightDrop p_s p_f p_tr c g 0 := by
    rw [(hcond_drop 0 (by decide)).1, weightDrop_zero]
    refine mul_pos (sub_pos.mpr he_lt1) ?_
    rw [sub_pos, div_lt_one h1]
    linarith
  have hfail_neg : condExpWeightDrop p_s p_f p_tr c g 1 < 0 := by
    rw [(hcond_drop 1 (by decide)).1, weightDrop_one]
    exact mul_neg_of_pos_of_neg (sub_pos.mpr he_lt1) (neg_neg_of_pos (div_pos hs h1))
  have hshift : ∀ a : Fin 3, a ≠ 2 →
      condExpWeightKeep p_s p_f p_tr c g a - condExpWeightDrop p_s p_f p_tr c g a =
        (((G : ℝ) - 1) / (G : ℝ)) * (p_tr * (p_s / (1 - p_tr) + c)) +
          (dropInvCount G p_tr - 1 / (G : ℝ)) * weightDrop p_s p_tr c a := by
    intro a ha
    rw [condExpWeightKeep_eq p_s p_f p_tr c hs hf hsum g a ha, (hcond_drop a ha).1,
      ← weightKeep_sub_weightDrop c h1.ne' ha]
    field_simp [hGne]
    ring
  have hfail_decomp : ∀ {G' : ℕ} (g' : Fin G') (c' : ℝ),
      condExpWeightKeep p_s p_f p_tr c' g' 1 - condExpWeightDrop p_s p_f p_tr c' g' 1 =
        (((G' : ℝ) - 1) / (G' : ℝ)) * (p_tr * c') +
          p_s / (1 - p_tr) *
            ((1 + ((G' : ℝ) - 1) * p_tr - ∑ k ∈ Finset.range G', p_tr ^ k) / (G' : ℝ)) := by
    intro G' g' c'
    have hG'ne : (G' : ℝ) ≠ 0 := Nat.cast_ne_zero.mpr (Fin.pos g').ne'
    rw [condExpWeightKeep_eq p_s p_f p_tr c' hs hf hsum g' 1 (by decide),
      condExpWeightDrop_eq p_s p_f p_tr c' hs hf hsum g' 1 (by decide),
      weightKeep_one, dropInvCount_eq_geom_sum G' hptr1.ne, weightDrop_one]
    field_simp [hG'ne, h1.ne']
    ring
  have hG2_zero : ∀ g2 : Fin 2,
      condExpWeightKeep p_s p_f p_tr 0 g2 1 - condExpWeightDrop p_s p_f p_tr 0 g2 1 = 0 := by
    intro g2
    rw [hfail_decomp g2 0, Finset.sum_range_succ, Finset.sum_range_one]
    push_cast
    ring
  have hpos_iff :
      0 < condExpWeightKeep p_s p_f p_tr c g 1 - condExpWeightDrop p_s p_f p_tr c g 1 ↔
        0 < c ∨ 3 ≤ G := by
    constructor
    · intro hpos
      by_contra hcon
      push Not at hcon
      obtain ⟨hc0, hG3⟩ := hcon
      have hc' : c = 0 := le_antisymm hc0 hc
      obtain rfl : G = 2 := by omega
      rw [hc', hG2_zero g] at hpos
      exact lt_irrefl 0 hpos
    · rintro (hc0 | hG3)
      · rw [hfail_decomp g c]
        have hD := geom_sum_le_one_add htr.le hptr1.le (by omega : 1 ≤ G)
        have hA : 0 < (((G : ℝ) - 1) / (G : ℝ)) * (p_tr * c) := mul_pos hr (mul_pos htr hc0)
        have hB : 0 ≤ p_s / (1 - p_tr) *
            ((1 + ((G : ℝ) - 1) * p_tr - ∑ k ∈ Finset.range G, p_tr ^ k) / (G : ℝ)) :=
          mul_nonneg (div_pos hs h1).le (div_nonneg (sub_nonneg.mpr hD) hGpos.le)
        linarith
      · rw [hfail_decomp g c]
        have hD := geom_sum_lt_one_add htr hptr1 hG3
        have hA : 0 ≤ (((G : ℝ) - 1) / (G : ℝ)) * (p_tr * c) :=
          mul_nonneg hr.le (mul_nonneg htr.le hc)
        have hB : 0 < p_s / (1 - p_tr) *
            ((1 + ((G : ℝ) - 1) * p_tr - ∑ k ∈ Finset.range G, p_tr ^ k) / (G : ℝ)) :=
          mul_pos (div_pos hs h1) (div_pos (sub_pos.mpr hD) hGpos)
        linarith
  exact ⟨hzerosum, hnet, he_pos, he_lt1, hcond_drop, hsucc_pos, hfail_neg, hshift, hpos_iff,
    hG2_zero⟩

end ComparatorChallenges.OverlongSoftAmplification
