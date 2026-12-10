import Mathlib.Algebra.BigOperators.Field
import Mathlib.Analysis.Convex.Jensen
import Mathlib.Analysis.SpecialFunctions.Log.Basic

/-!
# THM-D2 (Part 1): Universal `(K+1)`-Bucket Data-Processing Lower Bound

Formalizes Theorem 1 (B1 / B4) of `THM-D2` (Top-K teacher with residual tail):
- For every convex function `f` on `(0, ∞)` and any positive tail distributions `p, q : Fin m → ℝ`
  with positive tail masses `P_tail = ∑ i, p i > 0` and `Q_tail = ∑ i, q i > 0`,
  `P_tail * f (Q_tail / P_tail) ≤ ∑ i, p i * f (q i / p i)`.
- Equality is attained simultaneously for every `f` and both divergence orientations
  (`D_f(q‖p)` and `D_f(p‖q)`) by the proportional student-shaped tail
  `q_ss i = (Q_tail / P_tail) * p i`.
- For strictly convex `f`, equality holds if and only if `q = studentTail p Q_tail`.
- Exact forward-KL chain rule splitting the gap into `Q_tail * KL(q̃_T ‖ p̃_T)`.
-/

open scoped BigOperators

namespace Wave5THMD2D7

/-- Student-shaped proportional tail reconstruction `q_ss i = (Q_tail / P_tail) * p i`. -/
noncomputable def studentTail {m : ℕ} (p : Fin m → ℝ) (Q_tail : ℝ) : Fin m → ℝ :=
  fun i => (Q_tail / ∑ j, p j) * p i

/-- Tail `f`-divergence in orientation `D_f(q‖p) = ∑ i, p i * f (q i / p i)`. -/
noncomputable def tailFDiv {m : ℕ} (f : ℝ → ℝ) (p q : Fin m → ℝ) : ℝ :=
  ∑ i, p i * f (q i / p i)

/-- Tail `f`-divergence in dual orientation `D_f(p‖q) = ∑ i, q i * f (p i / q i)`. -/
noncomputable def tailFDivRev {m : ℕ} (f : ℝ → ℝ) (p q : Fin m → ℝ) : ℝ :=
  ∑ i, q i * f (p i / q i)

/-- Full `(K + m)`-outcome `f`-divergence split into top-`K` head `I` and `m`-outcome tail `T`. -/
noncomputable def fullFDiv {K m : ℕ} (f : ℝ → ℝ)
    (pH : Fin K → ℝ) (pT : Fin m → ℝ) (qH : Fin K → ℝ) (qT : Fin m → ℝ) : ℝ :=
  (∑ i, pH i * f (qH i / pH i)) + tailFDiv f pT qT

/-- Coarse `(K + 1)`-bucket `f`-divergence collapsing the tail into a single residual bucket. -/
noncomputable def bucketFDiv {K m : ℕ} (f : ℝ → ℝ)
    (pH : Fin K → ℝ) (pT : Fin m → ℝ) (qH : Fin K → ℝ) (Q_tail : ℝ) : ℝ :=
  (∑ i, pH i * f (qH i / pH i)) + (∑ j, pT j) * f (Q_tail / ∑ j, pT j)

lemma studentTail_pos {m : ℕ} {p : Fin m → ℝ} {Q_tail : ℝ}
    (hp : ∀ i, 0 < p i) (hP : 0 < ∑ j, p j) (hQ : 0 < Q_tail) :
    ∀ i, 0 < studentTail p Q_tail i := by
  intro i
  unfold studentTail
  exact mul_pos (div_pos hQ hP) (hp i)

lemma studentTail_sum {m : ℕ} {p : Fin m → ℝ} {Q_tail : ℝ}
    (hP : ∑ j, p j ≠ 0) :
    ∑ i, studentTail p Q_tail i = Q_tail := by
  unfold studentTail
  rw [← Finset.mul_sum]
  field_simp [hP]

lemma studentTail_ratio {m : ℕ} {p : Fin m → ℝ} {Q_tail : ℝ} {i : Fin m}
    (hpi : p i ≠ 0) :
    studentTail p Q_tail i / p i = Q_tail / ∑ j, p j := by
  unfold studentTail
  field_simp [hpi]

lemma tailFDiv_studentTail_eq {m : ℕ} (f : ℝ → ℝ) {p : Fin m → ℝ} {Q_tail : ℝ}
    (hp : ∀ i, 0 < p i) :
    tailFDiv f p (studentTail p Q_tail) = (∑ j, p j) * f (Q_tail / ∑ j, p j) := by
  unfold tailFDiv
  have hterm : ∀ i : Fin m, p i * f (studentTail p Q_tail i / p i) =
      p i * f (Q_tail / ∑ j, p j) := by
    intro i
    rw [studentTail_ratio (ne_of_gt (hp i))]
  simp_rw [hterm]
  rw [← Finset.sum_mul]

lemma tailFDivRev_studentTail_eq {m : ℕ} (f : ℝ → ℝ) {p : Fin m → ℝ} {Q_tail : ℝ}
    (hp : ∀ i, 0 < p i) (hP : 0 < ∑ j, p j) (hQ : 0 < Q_tail) :
    tailFDivRev f p (studentTail p Q_tail) = Q_tail * f ((∑ j, p j) / Q_tail) := by
  unfold tailFDivRev
  have hP_ne : ∑ j, p j ≠ 0 := ne_of_gt hP
  have hQ_ne : Q_tail ≠ 0 := ne_of_gt hQ
  have hratio : ∀ i : Fin m, p i / studentTail p Q_tail i = (∑ j, p j) / Q_tail := by
    intro i
    have hpi : p i ≠ 0 := ne_of_gt (hp i)
    unfold studentTail
    field_simp [hpi, hP_ne, hQ_ne]
  simp_rw [hratio]
  rw [← Finset.sum_mul, studentTail_sum hP_ne]

/-- Core Jensen inequality for positive tail weights: `P_tail * f (Q_tail / P_tail) ≤ ∑ p_i f(q_i / p_i)`. -/
theorem tailFDiv_bucket_le {m : ℕ} {f : ℝ → ℝ}
    (hf : ConvexOn ℝ (Set.Ioi (0 : ℝ)) f)
    {p q : Fin m → ℝ}
    (hp : ∀ i, 0 < p i) (hq : ∀ i, 0 < q i)
    (hP : 0 < ∑ i, p i) :
    (∑ i, p i) * f ((∑ i, q i) / (∑ i, p i)) ≤ tailFDiv f p q := by
  set P : ℝ := ∑ i, p i
  set Q : ℝ := ∑ i, q i
  have hP_ne : P ≠ 0 := ne_of_gt hP
  have hw_nonneg : ∀ i ∈ (Finset.univ : Finset (Fin m)), 0 ≤ p i / P := by
    intro i _
    exact div_nonneg (le_of_lt (hp i)) (le_of_lt hP)
  have hw_sum : ∑ i ∈ (Finset.univ : Finset (Fin m)), p i / P = 1 := by
    rw [← Finset.sum_div, div_self hP_ne]
  have hx_mem : ∀ i ∈ (Finset.univ : Finset (Fin m)), q i / p i ∈ Set.Ioi (0 : ℝ) := by
    intro i _
    exact div_pos (hq i) (hp i)
  have hj := hf.map_sum_le hw_nonneg hw_sum hx_mem
  have havg : ∑ i : Fin m, (p i / P) • (q i / p i) = Q / P := by
    simp only [smul_eq_mul]
    have hterm : ∀ i : Fin m, (p i / P) * (q i / p i) = q i / P := by
      intro i
      have hpi : p i ≠ 0 := ne_of_gt (hp i)
      field_simp [hpi, hP_ne]
    simp_rw [hterm]
    rw [← Finset.sum_div]
  rw [havg] at hj
  have hrhs : ∑ i : Fin m, (p i / P) • f (q i / p i) = (tailFDiv f p q) / P := by
    simp only [smul_eq_mul, tailFDiv, Finset.sum_div]
    refine Finset.sum_congr rfl ?_
    intro i _
    ring
  rw [hrhs] at hj
  have hmul := mul_le_mul_of_nonneg_left hj (le_of_lt hP)
  have hcancel : P * (tailFDiv f p q / P) = tailFDiv f p q := by
    field_simp [hP_ne]
  simpa [hcancel] using hmul

/-- **THM-D2 Theorem 1 (`D2_1_UniversalBucketLowerBound`)**:
For every convex `f` on `(0, ∞)` and any positive tail distributions `p, q : Fin m → ℝ` with
positive masses `P_tail = ∑ p_i > 0` and `Q_tail = ∑ q_i > 0`:
1. Data-processing lower bound: `P_tail * f (Q_tail / P_tail) ≤ ∑ i, p i * f (q i / p i)`.
2. Exact attainment: the proportional student-shaped tail `q_ss = studentTail p Q_tail` is
   strictly positive, has tail mass `Q_tail`, and attains the bucket lower bound with exact
   equality simultaneously for every convex `f`. -/
theorem D2_1_UniversalBucketLowerBound {m : ℕ} {f : ℝ → ℝ}
    (hf : ConvexOn ℝ (Set.Ioi (0 : ℝ)) f)
    {p q : Fin m → ℝ}
    (hp : ∀ i, 0 < p i) (hq : ∀ i, 0 < q i)
    (hP : 0 < ∑ i, p i) (hQ : 0 < ∑ i, q i) :
    (∑ i, p i) * f ((∑ i, q i) / (∑ i, p i)) ≤ ∑ i, p i * f (q i / p i) ∧
    (∀ i, 0 < studentTail p (∑ j, q j) i) ∧
    (∑ i, studentTail p (∑ j, q j) i = ∑ i, q i) ∧
    (∑ i, p i * f (studentTail p (∑ j, q j) i / p i) =
      (∑ i, p i) * f ((∑ i, q i) / (∑ i, p i))) := by
  refine ⟨tailFDiv_bucket_le hf hp hq hP,
    studentTail_pos hp hP hQ,
    studentTail_sum (ne_of_gt hP),
    tailFDiv_studentTail_eq f hp⟩

/-- **THM-D2 Theorem 1 (Dual Orientation `D_f(p‖q)`)**:
The exact same student-shaped tail `q_ss = studentTail p Q_tail` simultaneously achieves the
universal `(K+1)`-bucket lower bound in the dual orientation `∑ i, q i * f (p i / q i)`. -/
theorem D2_1_UniversalBucketLowerBound_dual {m : ℕ} {f : ℝ → ℝ}
    (hf : ConvexOn ℝ (Set.Ioi (0 : ℝ)) f)
    {p q : Fin m → ℝ}
    (hp : ∀ i, 0 < p i) (hq : ∀ i, 0 < q i)
    (hP : 0 < ∑ i, p i) (hQ : 0 < ∑ i, q i) :
    (∑ i, q i) * f ((∑ i, p i) / (∑ i, q i)) ≤ ∑ i, q i * f (p i / q i) ∧
    (∑ i, studentTail p (∑ j, q j) i * f (p i / studentTail p (∑ j, q j) i) =
      (∑ i, q i) * f ((∑ i, p i) / (∑ i, q i))) := by
  exact ⟨tailFDiv_bucket_le hf hq hp hQ, tailFDivRev_studentTail_eq f hp hP hQ⟩

/-- Full `(K+1)`-bucket Top-K + Tail Data-Processing Inequality with exact student-tail attainment. -/
theorem D2_1_FullTopKPlusOneBucketDPI {K m : ℕ} {f : ℝ → ℝ}
    (hf : ConvexOn ℝ (Set.Ioi (0 : ℝ)) f)
    {pH qH : Fin K → ℝ} {pT qT : Fin m → ℝ}
    (hpT : ∀ j, 0 < pT j) (hqT : ∀ j, 0 < qT j)
    (hP : 0 < ∑ j, pT j) :
    bucketFDiv f pH pT qH (∑ j, qT j) ≤ fullFDiv f pH pT qH qT ∧
    fullFDiv f pH pT qH (studentTail pT (∑ j, qT j)) = bucketFDiv f pH pT qH (∑ j, qT j) := by
  unfold bucketFDiv fullFDiv
  constructor
  · exact add_le_add le_rfl (tailFDiv_bucket_le hf hpT hqT hP)
  · rw [tailFDiv_studentTail_eq f hpT]

/-- For strictly convex `f` on `(0, ∞)`, equality in the `(K+1)`-bucket lower bound holds
if and only if `q` is the proportional student-shaped tail `studentTail p (∑ i, q i)`. -/
theorem D2_1_StrictConvexEqualityIff {m : ℕ} {f : ℝ → ℝ}
    (hf : StrictConvexOn ℝ (Set.Ioi (0 : ℝ)) f)
    {p q : Fin m → ℝ}
    (hp : ∀ i, 0 < p i) (hq : ∀ i, 0 < q i)
    (hP : 0 < ∑ i, p i) :
    tailFDiv f p q = (∑ i, p i) * f ((∑ i, q i) / (∑ i, p i)) ↔
      q = studentTail p (∑ i, q i) := by
  set P : ℝ := ∑ i, p i
  set Q : ℝ := ∑ i, q i
  have hP_ne : P ≠ 0 := ne_of_gt hP
  constructor
  · intro heq
    have hw_pos : ∀ i ∈ (Finset.univ : Finset (Fin m)), 0 < p i / P := by
      intro i _
      exact div_pos (hp i) hP
    have hw_sum : ∑ i ∈ (Finset.univ : Finset (Fin m)), p i / P = 1 := by
      rw [← Finset.sum_div, div_self hP_ne]
    have hx_mem : ∀ i ∈ (Finset.univ : Finset (Fin m)), q i / p i ∈ Set.Ioi (0 : ℝ) := by
      intro i _
      exact div_pos (hq i) (hp i)
    have havg : ∑ i : Fin m, (p i / P) • (q i / p i) = Q / P := by
      simp only [smul_eq_mul]
      have hterm : ∀ i : Fin m, (p i / P) * (q i / p i) = q i / P := by
        intro i
        have hpi : p i ≠ 0 := ne_of_gt (hp i)
        field_simp [hpi, hP_ne]
      simp_rw [hterm]
      rw [← Finset.sum_div]
    have hsum_eq : f (∑ i : Fin m, (p i / P) • (q i / p i)) =
        ∑ i : Fin m, (p i / P) • f (q i / p i) := by
      rw [havg]
      have hrhs : ∑ i : Fin m, (p i / P) • f (q i / p i) = tailFDiv f p q / P := by
        simp only [smul_eq_mul, tailFDiv, Finset.sum_div]
        refine Finset.sum_congr rfl ?_
        intro i _
        ring
      rw [hrhs, heq]
      field_simp [hP_ne]
    have hconst := (hf.map_sum_eq_iff hw_pos hw_sum hx_mem).mp hsum_eq
    funext i
    have hi := hconst i (Finset.mem_univ i)
    rw [havg] at hi
    unfold studentTail
    have hpi : p i ≠ 0 := ne_of_gt (hp i)
    exact (div_eq_iff hpi).mp hi
  · intro hq_eq
    rw [hq_eq]
    exact tailFDiv_studentTail_eq f hp

/-- **THM-D2 §2 / Proposition B4 (Exact Forward-KL Chain Rule)**:
The exact gap between the full tail forward KL and the single-bucket forward KL equals
`Q_tail * KL(q̃_T ‖ p̃_T)` where `q̃_T = q / Q_tail` and `p̃_T = p / P_tail`. -/
theorem D2_1_KLChainRule {m : ℕ} {p q : Fin m → ℝ}
    (hp : ∀ i, 0 < p i) (hq : ∀ i, 0 < q i)
    (hP : 0 < ∑ i, p i) (hQ : 0 < ∑ i, q i) :
    (∑ i, q i * Real.log (q i / p i)) - (∑ i, q i) * Real.log ((∑ i, q i) / (∑ i, p i)) =
      (∑ i, q i) * ∑ i, (q i / ∑ j, q j) *
        Real.log ((q i / ∑ j, q j) / (p i / ∑ j, p j)) := by
  set P : ℝ := ∑ j, p j
  set Q : ℝ := ∑ j, q j
  have hP_ne : P ≠ 0 := ne_of_gt hP
  have hQ_ne : Q ≠ 0 := ne_of_gt hQ
  have hterm : ∀ i : Fin m,
      Q * ((q i / Q) * Real.log ((q i / Q) / (p i / P))) =
        q i * Real.log (q i / p i) - q i * Real.log (Q / P) := by
    intro i
    have hpi : 0 < p i := hp i
    have hqi : 0 < q i := hq i
    have harg : (q i / Q) / (p i / P) = (q i / p i) / (Q / P) := by
      field_simp [ne_of_gt hpi, ne_of_gt hqi, hP_ne, hQ_ne]
    rw [harg, Real.log_div (ne_of_gt (div_pos hqi hpi)) (ne_of_gt (div_pos hQ hP))]
    have hq_cancel : Q * (q i / Q) = q i := by field_simp [hQ_ne]
    calc
      Q * (q i / Q * (Real.log (q i / p i) - Real.log (Q / P)))
          = (Q * (q i / Q)) * (Real.log (q i / p i) - Real.log (Q / P)) := by ring
      _ = q i * (Real.log (q i / p i) - Real.log (Q / P)) := by rw [hq_cancel]
      _ = q i * Real.log (q i / p i) - q i * Real.log (Q / P) := by ring
  rw [Finset.mul_sum]
  simp_rw [hterm]
  rw [Finset.sum_sub_distrib, ← Finset.sum_mul]

end Wave5THMD2D7
