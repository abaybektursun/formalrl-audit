import HaloUnified.Wave5.FablePureMath.R2_Core
import HaloUnified.Wave5.FablePureMath.R2_LogWeightedScoreCurl
import Mathlib.Analysis.Convex.Mul
import Mathlib.Analysis.Convex.SpecificFunctions.Pow
import Mathlib.Analysis.SpecialFunctions.Log.Basic

open scoped BigOperators Topology

namespace PureMathWave5.R2

/-! # Module E2.3: NegLogProb-Shaping Sign Reversal & Sharp Critical Thresholds (`α_crit`)

Formalizes `Refutation-Case` and `Theorem-Ref` Part B §4 & §6 (Theorems B3(b) and B5(e)):
1. Exact 4-fold Bernoulli enumeration of the `G = 2` negLogProb-modulated finite expFamily field
   `F^S_α` (literally matching `Refutation-Case`), yielding the exact quadratic form
   `⟨F^S_α, ∇J⟩ = ‖v‖² + α q(p, v)` with `v_a = p_a (r_a - J)`.
2. Sharp critical threshold `α_crit_surp(p, r) = -‖v‖² / q(p, v)` with exact iff sign reversal:
   `α > α_crit_surp ↔ ⟨F^S_α, ∇J⟩ < 0`.
3. Exact `K = 3` counterexample from `Refutation-Case`:
   `p = (ε, (1-ε)/10, 9(1-ε)/10)`, `r = (1, 0, (130/3)ε/(1+39ε))` at `ε = exp(-80)`,
   proving `α_crit_surp < 1` and strict descent `⟨F^S_α, ∇J⟩ < 0` for every `α > α_crit_surp`
   (including `α = 1, 2`), plus unboundedness below: for EVERY `α > 0`, a `K = 3` descent
   instance exists!
4. Sharp `K = 2` survival theorem: for `K = 2, G = 2` and every `α ≥ 0`,
   `⟨F^S_α, ∇J⟩ ≥ (1 + α log 2) ‖∇J‖²` (proving `X(p) ≥ log 2 + (2p - 1)² ≥ log 2`).
5. Exact Variant-P sharp critical threshold (`Theorem-Ref` Theorem B3(b)):
   `α_crit(G, K) = -1 / ((2 - 2^(2 - G)) log K)`, proving strict ascent above, spurious
   non-stationary zero at, and strict sign reversal below `α_crit(G, K)`. -/

/-! ### 1. Exact `G = 2` Bernoulli NegLogProb-Shaping Finite Field & Quadratic Form -/

/-- Bernoulli probability mass for outcome `b : Bool` with success probability `r`. -/
def bernoulliProb (r : ℝ) (b : Bool) : ℝ :=
  if b then r else 1 - r

/-- Numeric payoff `{0, 1}` corresponding to `b : Bool`. -/
def boolToReal (b : Bool) : ℝ :=
  if b then 1 else 0

/-- Exact `G = 2` Bernoulli expectation of the negLogProb-modulated finite expFamily update
`E[(1/2) ∑_g (A_g + α sgn(A_g) (-log p(z_g))) ∇_θ log p(z_g)]` by full enumeration over
`(a, b) ∈ Fin K × Fin K` and `(Ra, Rb) ∈ Bool × Bool` (`Refutation-Case`). -/
noncomputable def negLogProbG2Field {K : ℕ} (p r : Fin K → ℝ) (α : ℝ) (j : Fin K) : ℝ :=
  ∑ a : Fin K, ∑ b : Fin K, ∑ Ra : Bool, ∑ Rb : Bool,
    (p a * p b * bernoulliProb (r a) Ra * bernoulliProb (r b) Rb) *
    ((1 / 2 : ℝ) *
      (((boolToReal Ra - boolToReal Rb) +
        α * sgn (boolToReal Ra - boolToReal Rb) * negLogProb p a) *
        ((if j = a then (1 : ℝ) else 0) - p j) +
       ((boolToReal Rb - boolToReal Ra) +
        α * sgn (boolToReal Rb - boolToReal Ra) * negLogProb p b) *
        ((if j = b then (1 : ℝ) else 0) - p j)))

/-- Exact finite expFamily derivative `(∇_θ J)_j = p_j (r_j - J)`. -/
noncomputable def gradJFinite {K : ℕ} (p r : Fin K → ℝ) (j : Fin K) : ℝ :=
  p j * (r j - expectedVal p r)

/-- Exact negLogProb quadratic form `q(p, v) = ∑ v_a² ℓ_a - (∑ ℓ_a v_a)(∑ p_a v_a)`
(`Refutation-Case`, `Theorem-Ref` Thm B5(e)). -/
noncomputable def qForm {K : ℕ} (p v : Fin K → ℝ) : ℝ :=
  (∑ a : Fin K, (v a) ^ 2 * negLogProb p a) -
    (∑ a : Fin K, negLogProb p a * v a) * (∑ a : Fin K, p a * v a)

/-- Sharp critical threshold `α_crit_surp(p, r) = -‖∇J‖² / q(p, ∇J)`. -/
noncomputable def alphaCritSurp {K : ℕ} (p r : Fin K → ℝ) : ℝ :=
  -(∑ j : Fin K, (gradJFinite p r j) ^ 2) / qForm p (gradJFinite p r)

private lemma bool_sgn_diff (Ra Rb : Bool) :
    sgn (boolToReal Ra - boolToReal Rb) = boolToReal Ra - boolToReal Rb := by
  cases Ra <;> cases Rb <;> simp [boolToReal, sgn]

private lemma bernoulli_sum_diff (ra rb : ℝ) :
    ∑ Ra : Bool, ∑ Rb : Bool,
      bernoulliProb ra Ra * bernoulliProb rb Rb * (boolToReal Ra - boolToReal Rb) =
    ra - rb := by
  simp only [Fintype.sum_bool, bernoulliProb, boolToReal, ↓reduceIte, Bool.false_eq_true]
  ring

/-- **Exact Closed Form for `G = 2` NegLogProb-Modulated Finite Field & Inner Product:**
1. `(F^S_α)_j = v_j + α (v_j ℓ_j - p_j ∑_a v_a ℓ_a)` with `v_a = p_a (r_a - J)`.
2. `⟨F^S_α, ∇J⟩ = ‖v‖² + α q(p, v)`. -/
theorem R2_2_NegLogProbG2ClosedForm {K : ℕ} (p r : Fin K → ℝ) (hsum : ∑ a : Fin K, p a = 1)
    (α : ℝ) :
    (∀ j : Fin K,
      negLogProbG2Field p r α j =
        gradJFinite p r j +
          α * (gradJFinite p r j * negLogProb p j -
            p j * ∑ a : Fin K, gradJFinite p r a * negLogProb p a)) ∧
    (∑ j : Fin K, negLogProbG2Field p r α j * gradJFinite p r j =
      (∑ j : Fin K, (gradJFinite p r j) ^ 2) + α * qForm p (gradJFinite p r)) := by
  have hcomp : ∀ j : Fin K,
      negLogProbG2Field p r α j =
        gradJFinite p r j +
          α * (gradJFinite p r j * negLogProb p j -
            p j * ∑ a : Fin K, gradJFinite p r a * negLogProb p a) := by
    intro j
    unfold negLogProbG2Field
    -- First collapse inner Bool × Bool sum for each fixed (a, b)
    have hinner : ∀ a b : Fin K,
        ∑ Ra : Bool, ∑ Rb : Bool,
          (p a * p b * bernoulliProb (r a) Ra * bernoulliProb (r b) Rb) *
          ((1 / 2 : ℝ) *
            (((boolToReal Ra - boolToReal Rb) +
              α * sgn (boolToReal Ra - boolToReal Rb) * negLogProb p a) *
              ((if j = a then (1 : ℝ) else 0) - p j) +
             ((boolToReal Rb - boolToReal Ra) +
              α * sgn (boolToReal Rb - boolToReal Ra) * negLogProb p b) *
              ((if j = b then (1 : ℝ) else 0) - p j))) =
        (1 / 2 : ℝ) * (p a * p b * (r a - r b) * (1 + α * negLogProb p a) *
          ((if j = a then (1 : ℝ) else 0) - p j)) +
        (1 / 2 : ℝ) * (p a * p b * (r b - r a) * (1 + α * negLogProb p b) *
          ((if j = b then (1 : ℝ) else 0) - p j)) := by
      intro a b
      simp_rw [bool_sgn_diff]
      have hfactor : ∀ Ra Rb : Bool,
          (p a * p b * bernoulliProb (r a) Ra * bernoulliProb (r b) Rb) *
          ((1 / 2 : ℝ) *
            (((boolToReal Ra - boolToReal Rb) +
              α * (boolToReal Ra - boolToReal Rb) * negLogProb p a) *
              ((if j = a then (1 : ℝ) else 0) - p j) +
             ((boolToReal Rb - boolToReal Ra) +
              α * (boolToReal Rb - boolToReal Ra) * negLogProb p b) *
              ((if j = b then (1 : ℝ) else 0) - p j))) =
          (bernoulliProb (r a) Ra * bernoulliProb (r b) Rb * (boolToReal Ra - boolToReal Rb)) *
            ((1 / 2 : ℝ) * (p a * p b * (1 + α * negLogProb p a) *
              ((if j = a then (1 : ℝ) else 0) - p j)) -
             (1 / 2 : ℝ) * (p a * p b * (1 + α * negLogProb p b) *
              ((if j = b then (1 : ℝ) else 0) - p j))) := by
        intro Ra Rb; ring
      simp_rw [hfactor, ← Finset.sum_mul, bernoulli_sum_diff]
      ring
    simp_rw [hinner, Finset.sum_add_distrib]
    -- The two double sums are equal by swapping (a, b)
    have hsym :
        ∑ a : Fin K, ∑ b : Fin K,
          (1 / 2 : ℝ) * (p a * p b * (r b - r a) * (1 + α * negLogProb p b) *
            ((if j = b then (1 : ℝ) else 0) - p j)) =
        ∑ a : Fin K, ∑ b : Fin K,
          (1 / 2 : ℝ) * (p a * p b * (r a - r b) * (1 + α * negLogProb p a) *
            ((if j = a then (1 : ℝ) else 0) - p j)) := by
      rw [Finset.sum_comm]
      refine Finset.sum_congr rfl fun a _ => Finset.sum_congr rfl fun b _ => by ring
    rw [hsym]
    have hcomb :
        (∑ a : Fin K, ∑ b : Fin K,
          (1 / 2 : ℝ) * (p a * p b * (r a - r b) * (1 + α * negLogProb p a) *
            ((if j = a then (1 : ℝ) else 0) - p j))) +
        (∑ a : Fin K, ∑ b : Fin K,
          (1 / 2 : ℝ) * (p a * p b * (r a - r b) * (1 + α * negLogProb p a) *
            ((if j = a then (1 : ℝ) else 0) - p j))) =
        ∑ a : Fin K, (∑ b : Fin K, p b * (r a - r b)) *
          (p a * (1 + α * negLogProb p a) * ((if j = a then (1 : ℝ) else 0) - p j)) := by
      rw [← Finset.sum_add_distrib]
      refine Finset.sum_congr rfl fun a _ => ?_
      rw [← Finset.sum_add_distrib, Finset.sum_mul]
      refine Finset.sum_congr rfl fun b _ => by ring
    rw [hcomb]
    have hb_sum : ∀ a : Fin K, ∑ b : Fin K, p b * (r a - r b) = r a - expectedVal p r := by
      intro a
      unfold expectedVal
      have : ∑ b : Fin K, p b * (r a - r b) = (∑ b : Fin K, p b) * r a - ∑ b : Fin K, p b * r b := by
        rw [Finset.sum_mul, ← Finset.sum_sub_distrib]
        refine Finset.sum_congr rfl fun b _ => by ring
      rw [this, hsum, one_mul]
    simp_rw [hb_sum]
    -- Expand `((if j = a then 1 else 0) - p j)`
    have hstep : ∀ a : Fin K,
        (r a - expectedVal p r) *
          (p a * (1 + α * negLogProb p a) * ((if j = a then (1 : ℝ) else 0) - p j)) =
        (if j = a then gradJFinite p r a * (1 + α * negLogProb p a) else 0) -
        p j * gradJFinite p r a -
        α * (p j * (gradJFinite p r a * negLogProb p a)) := by
      intro a
      unfold gradJFinite
      by_cases hja : j = a <;> simp [hja] <;> ring
    simp_rw [hstep, Finset.sum_sub_distrib]
    have hsum_v : ∑ a : Fin K, gradJFinite p r a = 0 := by
      unfold gradJFinite expectedVal
      calc ∑ a : Fin K, p a * (r a - ∑ b : Fin K, p b * r b)
          = (∑ a : Fin K, p a * r a) - (∑ a : Fin K, p a) * (∑ b : Fin K, p b * r b) := by
              rw [Finset.sum_mul, ← Finset.sum_sub_distrib]
              refine Finset.sum_congr rfl fun a _ => by ring
        _ = 0 := by rw [hsum, one_mul, sub_self]
    have hdiag : ∑ a : Fin K, (if j = a then gradJFinite p r a * (1 + α * negLogProb p a) else 0) =
        gradJFinite p r j * (1 + α * negLogProb p j) := by
      simp only [Finset.sum_ite_eq, Finset.mem_univ, ↓reduceIte]
    rw [hdiag, ← Finset.mul_sum, hsum_v, mul_zero, sub_zero, ← Finset.mul_sum, ← Finset.mul_sum]
    ring
  refine ⟨hcomp, ?_⟩
  simp_rw [hcomp]
  unfold qForm
  have hterm : ∀ j : Fin K,
      (gradJFinite p r j +
        α * (gradJFinite p r j * negLogProb p j -
          p j * ∑ a : Fin K, gradJFinite p r a * negLogProb p a)) * gradJFinite p r j =
      (gradJFinite p r j) ^ 2 +
        α * ((gradJFinite p r j) ^ 2 * negLogProb p j) -
        (α * ∑ a : Fin K, negLogProb p a * gradJFinite p r a) * (p j * gradJFinite p r j) := by
    intro j
    have hcomm : ∑ a : Fin K, gradJFinite p r a * negLogProb p a =
        ∑ a : Fin K, negLogProb p a * gradJFinite p r a :=
      Finset.sum_congr rfl fun a _ => mul_comm _ _
    rw [hcomm]; ring
  simp_rw [hterm, Finset.sum_sub_distrib, Finset.sum_add_distrib, ← Finset.mul_sum]
  ring

/-- **Sharp Critical Threshold Characterization:**
Whenever `q(p, ∇J) < 0` and `‖∇J‖² > 0`, `α_crit_surp = -‖∇J‖² / q > 0` sharply separates
ascent (`α < α_crit_surp`), stalling (`α = α_crit_surp`), and strict descent / sign reversal
(`α > α_crit_surp`). -/
theorem R2_2_NegLogProbAlphaCritCharacterization {K : ℕ} (p r : Fin K → ℝ)
    (hsum : ∑ a : Fin K, p a = 1)
    (hvpos : 0 < ∑ j : Fin K, (gradJFinite p r j) ^ 2)
    (hqneg : qForm p (gradJFinite p r) < 0) :
    0 < alphaCritSurp p r ∧
    (∀ α : ℝ, α < alphaCritSurp p r ↔
      0 < ∑ j : Fin K, negLogProbG2Field p r α j * gradJFinite p r j) ∧
    (∀ α : ℝ, α = alphaCritSurp p r ↔
      ∑ j : Fin K, negLogProbG2Field p r α j * gradJFinite p r j = 0) ∧
    (∀ α : ℝ, alphaCritSurp p r < α ↔
      ∑ j : Fin K, negLogProbG2Field p r α j * gradJFinite p r j < 0) := by
  set n2 := ∑ j : Fin K, (gradJFinite p r j) ^ 2
  set q := qForm p (gradJFinite p r)
  have hqne : q ≠ 0 := ne_of_lt hqneg
  have hip : ∀ α : ℝ, ∑ j : Fin K, negLogProbG2Field p r α j * gradJFinite p r j = n2 + α * q :=
    fun α => (R2_2_NegLogProbG2ClosedForm p r hsum α).2
  have hcrit_pos : 0 < alphaCritSurp p r := by
    unfold alphaCritSurp
    exact div_pos_of_neg_of_neg (by linarith) hqneg
  have hrewrite : ∀ α : ℝ, n2 + α * q = (α - alphaCritSurp p r) * q := by
    intro α
    have hc : alphaCritSurp p r = -n2 / q := rfl
    rw [hc, sub_mul, div_mul_cancel₀ _ hqne]
    ring
  refine ⟨hcrit_pos, ?_, ?_, ?_⟩
  · intro α
    rw [hip α, hrewrite α]
    constructor
    · intro hlt; exact mul_pos_of_neg_of_neg (by linarith) hqneg
    · intro hpos
      by_contra hge
      push Not at hge
      have : (α - alphaCritSurp p r) * q ≤ 0 := mul_nonpos_of_nonneg_of_nonpos (by linarith) (le_of_lt hqneg)
      linarith
  · intro α
    rw [hip α, hrewrite α]
    constructor
    · intro heq; rw [heq, sub_self, zero_mul]
    · intro h0
      rcases mul_eq_zero.mp h0 with h1 | h2
      · linarith
      · exact (hqne h2).elim
  · intro α
    rw [hip α, hrewrite α]
    constructor
    · intro hgt; exact mul_neg_of_pos_of_neg (by linarith) hqneg
    · intro hneg
      by_contra hle
      push Not at hle
      have : 0 ≤ (α - alphaCritSurp p r) * q := mul_nonneg_of_nonpos_of_nonpos (by linarith) (le_of_lt hqneg)
      linarith

/-! ### 2. Exact `Refutation-Case` `K = 3` Counterexample Family -/

/-- Counterexample probability vector `p(ε) = (ε, (1-ε)/10, 9(1-ε)/10)` on `Fin 3`. -/
noncomputable def killP (ε : ℝ) : Fin 3 → ℝ :=
  ![ε, (1 - ε) / 10, 9 * (1 - ε) / 10]

/-- Counterexample Bernoulli success probabilities `r(ε) = (1, 0, (130/3)ε/(1+39ε))` on `Fin 3`. -/
noncomputable def killR (ε : ℝ) : Fin 3 → ℝ :=
  ![1, 0, (130 / 3) * ε / (1 + 39 * ε)]

/-- Exact algebraic identities for the `Refutation-Case` 1-parameter family
for every `ε ∈ (0, 3/13)`: valid probabilities, `v = s * (1, -4, 3)`, `‖v‖² = 26 s²`,
and the exact `qForm` formula (`Theorem-Ref` line 938). -/
lemma cexFamily_exact_identities {ε : ℝ} (hε0 : 0 < ε) (hε1 : ε < 3 / 13) :
    let p := killP ε
    let r := killR ε
    let s := ε * (1 - ε) / (1 + 39 * ε)
    (∀ a : Fin 3, 0 < p a) ∧
    (∑ a : Fin 3, p a = 1) ∧
    (∀ a : Fin 3, 0 ≤ r a ∧ r a ≤ 1) ∧
    0 < s ∧
    expectedVal p r = 40 * ε / (1 + 39 * ε) ∧
    (gradJFinite p r 0 = s ∧ gradJFinite p r 1 = -4 * s ∧ gradJFinite p r 2 = 3 * s) ∧
    ∑ j : Fin 3, (gradJFinite p r j) ^ 2 = 26 * s ^ 2 ∧
    qForm p (gradJFinite p r) =
      s ^ 2 * (-(13 / 10 : ℝ) * (1 - ε) * negLogProb p 0 +
        ((252 - 52 * ε) / 10) * negLogProb p 1 +
        ((21 + 39 * ε) / 10) * negLogProb p 2) := by
  dsimp only
  have h1mε : 0 < 1 - ε := by linarith
  have hden : 0 < 1 + 39 * ε := by linarith
  have hden_ne : 1 + 39 * ε ≠ 0 := ne_of_gt hden
  have hp_pos : ∀ a : Fin 3, 0 < killP ε a := by
    intro a; fin_cases a <;> simp [killP] <;> linarith
  have hp_sum : ∑ a : Fin 3, killP ε a = 1 := by
    rw [Fin.sum_univ_three]; simp [killP]; ring
  have hr_bounds : ∀ a : Fin 3, 0 ≤ killR ε a ∧ killR ε a ≤ 1 := by
    intro a
    fin_cases a
    · simp [killR]
    · simp [killR]
    · show (0 : ℝ) ≤ (130 / 3) * ε / (1 + 39 * ε) ∧ (130 / 3) * ε / (1 + 39 * ε) ≤ 1
      constructor
      · positivity
      · rw [div_le_one hden]; linarith
  have hs_pos : 0 < ε * (1 - ε) / (1 + 39 * ε) := by positivity
  have hJ : expectedVal (killP ε) (killR ε) = 40 * ε / (1 + 39 * ε) := by
    unfold expectedVal
    rw [Fin.sum_univ_three]
    simp [killP, killR]
    field_simp [hden_ne]
    ring
  have hv0 : gradJFinite (killP ε) (killR ε) 0 = ε * (1 - ε) / (1 + 39 * ε) := by
    unfold gradJFinite; rw [hJ]; simp [killP, killR]; field_simp [hden_ne]; ring
  have hv1 : gradJFinite (killP ε) (killR ε) 1 = -4 * (ε * (1 - ε) / (1 + 39 * ε)) := by
    unfold gradJFinite; rw [hJ]; simp [killP, killR]; field_simp [hden_ne]; ring
  have hv2 : gradJFinite (killP ε) (killR ε) 2 = 3 * (ε * (1 - ε) / (1 + 39 * ε)) := by
    unfold gradJFinite; rw [hJ]; simp [killP, killR]; field_simp [hden_ne]; ring
  have hnorm : ∑ j : Fin 3, (gradJFinite (killP ε) (killR ε) j) ^ 2 =
      26 * (ε * (1 - ε) / (1 + 39 * ε)) ^ 2 := by
    rw [Fin.sum_univ_three, hv0, hv1, hv2]; ring
  have hq : qForm (killP ε) (gradJFinite (killP ε) (killR ε)) =
      (ε * (1 - ε) / (1 + 39 * ε)) ^ 2 *
        (-(13 / 10 : ℝ) * (1 - ε) * negLogProb (killP ε) 0 +
          ((252 - 52 * ε) / 10) * negLogProb (killP ε) 1 +
          ((21 + 39 * ε) / 10) * negLogProb (killP ε) 2) := by
    unfold qForm
    rw [Fin.sum_univ_three, Fin.sum_univ_three, Fin.sum_univ_three, hv0, hv1, hv2]
    simp only [killP, Fin.isValue, Matrix.cons_val_zero, Matrix.cons_val_one, Matrix.cons_val_two,
      Matrix.tail_cons, Matrix.head_cons]
    ring
  exact ⟨hp_pos, hp_sum, hr_bounds, hs_pos, hJ, ⟨hv0, hv1, hv2⟩, hnorm, hq⟩

/-- Elementary upper bound `Real.log 10 < 5 / 2` from `10 < (9 / 8)^20 ≤ exp (5 / 2)`. -/
private lemma log_ten_lt : Real.log 10 < 5 / 2 := by
  rw [Real.log_lt_iff_lt_exp (by norm_num : (0 : ℝ) < 10)]
  have h1 : (9 / 8 : ℝ) ≤ Real.exp (1 / 8) := by
    have := Real.add_one_le_exp (1 / 8 : ℝ); linarith
  have h2 : (9 / 8 : ℝ) ^ 20 ≤ (Real.exp (1 / 8)) ^ 20 :=
    pow_le_pow_left₀ (by norm_num) h1 20
  have h3 : (Real.exp (1 / 8)) ^ 20 = Real.exp (5 / 2) := by
    rw [← Real.exp_nat_mul]; norm_num
  have h4 : (10 : ℝ) < (9 / 8 : ℝ) ^ 20 := by norm_num
  linarith

/-- Elementary upper bound `Real.log (10 / 9) ≤ 1 / 9`. -/
private lemma log_ten_ninths_le : Real.log (10 / 9) ≤ 1 / 9 := by
  have h := Real.log_le_sub_one_of_pos (by norm_num : (0 : ℝ) < 10 / 9)
  linarith

/-- Elementary bound `Real.exp (-M) < 1 / 1000` for `M ≥ 10`. -/
private lemma exp_neg_lt_thousandth {M : ℝ} (hM : 10 ≤ M) :
    Real.exp (-M) < 1 / 1000 := by
  rw [Real.exp_neg]
  have h1 : (2 : ℝ) ≤ Real.exp 1 := by
    have := Real.add_one_le_exp (1 : ℝ); linarith
  have h2 : (1024 : ℝ) ≤ Real.exp 10 := by
    have hp : (2 : ℝ) ^ 10 ≤ (Real.exp 1) ^ 10 := pow_le_pow_left₀ (by norm_num) h1 10
    rw [← Real.exp_nat_mul] at hp
    norm_num at hp
    linarith
  have h3 : Real.exp 10 ≤ Real.exp M := Real.exp_le_exp.mpr hM
  have h4 : (1000 : ℝ) < Real.exp M := by linarith
  rw [inv_eq_one_div]
  exact one_div_lt_one_div_of_lt (by norm_num) h4

/-- Upper bound on the normalized `qForm` factor along `ε = exp(-M)` for `M ≥ 10`. -/
private lemma cexFamily_q_factor_le {M : ℝ} (hM : 10 ≤ M) :
    let ε := Real.exp (-M);
    -(13 / 10 : ℝ) * (1 - ε) * negLogProb (killP ε) 0 +
      ((252 - 52 * ε) / 10) * negLogProb (killP ε) 1 +
      ((21 + 39 * ε) / 10) * negLogProb (killP ε) 2 ≤
    64 - (6 / 5 : ℝ) * M := by
  dsimp only
  set ε := Real.exp (-M)
  have hε0 : 0 < ε := Real.exp_pos (-M)
  have hε_small : ε < 1 / 1000 := exp_neg_lt_thousandth hM
  have h1mε : 0 < 1 - ε := by linarith
  -- Exact negLogProbs
  have hℓ0 : negLogProb (killP ε) 0 = M := by
    unfold negLogProb
    simp only [killP, Fin.isValue, Matrix.cons_val_zero, ε, Real.log_exp]
    ring
  have hneglog : -Real.log (1 - ε) ≤ 1 / 500 := by
    have hinv : -Real.log (1 - ε) = Real.log ((1 - ε)⁻¹) := (Real.log_inv (1 - ε)).symm
    rw [hinv]
    have hle := Real.log_le_sub_one_of_pos (inv_pos.mpr h1mε)
    have hfrac : (1 - ε)⁻¹ - 1 ≤ 1 / 500 := by
      have hne : 1 - ε ≠ 0 := ne_of_gt h1mε
      rw [inv_eq_one_div]
      have hdiv : 1 / (1 - ε) - 1 = ε / (1 - ε) := by
        field_simp [hne]
        ring
      rw [hdiv, div_le_iff₀ h1mε]
      linarith
    linarith
  have hℓ1 : negLogProb (killP ε) 1 ≤ 5 / 2 + 1 / 500 := by
    show -Real.log ((1 - ε) / 10) ≤ 5 / 2 + 1 / 500
    rw [Real.log_div (ne_of_gt h1mε) (by norm_num)]
    linarith [log_ten_lt, hneglog]
  have hℓ2 : negLogProb (killP ε) 2 ≤ 1 / 9 + 1 / 500 := by
    unfold negLogProb
    simp only [killP, Fin.isValue, Matrix.cons_val_two, Matrix.tail_cons, Matrix.head_cons]
    have heq : 9 * (1 - ε) / 10 = (1 - ε) / (10 / 9) := by ring
    rw [heq, Real.log_div (ne_of_gt h1mε) (by norm_num)]
    linarith [log_ten_ninths_le, hneglog]
  have hc0 : -(13 / 10 : ℝ) * (1 - ε) * M ≤ -(6 / 5 : ℝ) * M := by nlinarith
  have hc1 : ((252 - 52 * ε) / 10) * negLogProb (killP ε) 1 ≤ (252 / 10) * (5 / 2 + 1 / 500) := by
    have h1 : 0 ≤ (252 - 52 * ε) / 10 := by linarith
    have h2 : 0 ≤ negLogProb (killP ε) 1 := by
      unfold negLogProb
      have hlt1 : (1 - ε) / 10 ≤ 1 := by linarith
      have hpos1 : 0 < (1 - ε) / 10 := by linarith
      show (0 : ℝ) ≤ -Real.log ((1 - ε) / 10)
      linarith [Real.log_nonpos (le_of_lt hpos1) hlt1]
    nlinarith
  have hc2 : ((21 + 39 * ε) / 10) * negLogProb (killP ε) 2 ≤ (22 / 10) * (1 / 9 + 1 / 500) := by
    have h1 : 0 ≤ (21 + 39 * ε) / 10 := by linarith
    have h2 : 0 ≤ negLogProb (killP ε) 2 := by
      unfold negLogProb
      have hlt1 : 9 * (1 - ε) / 10 ≤ 1 := by linarith
      have hpos1 : 0 < 9 * (1 - ε) / 10 := by linarith
      simp only [killP, Fin.isValue, Matrix.cons_val_two, Matrix.tail_cons, Matrix.head_cons]
      linarith [Real.log_nonpos (le_of_lt hpos1) hlt1]
    nlinarith
  rw [hℓ0]
  linarith

/-- **Refutation-Case Concrete Counterexample (`K = 3, G = 2, ε = e^{-80}`):**
At `ε = exp(-80)`, `p = (ε, (1-ε)/10, 9(1-ε)/10)`, `r = (1, 0, (130/3)ε/(1+39ε))`:
- Valid distribution `p > 0, ∑ p = 1` and valid Bernoulli payoffs `0 ≤ r ≤ 1`.
- `0 < α_crit_surp(p, r) < 1`.
- For EVERY `α > α_crit_surp(p, r)` (in particular for `α = 1` and `α = 2`),
  `⟨F^S_α, ∇J⟩ < 0` (**strict sign reversal / descent!**). -/
theorem R2_2_NegLogProbG2Counterexample :
    let ε := Real.exp (-80)
    let p := killP ε
    let r := killR ε
    (∀ a : Fin 3, 0 < p a) ∧
    (∑ a : Fin 3, p a = 1) ∧
    (∀ a : Fin 3, 0 ≤ r a ∧ r a ≤ 1) ∧
    0 < alphaCritSurp p r ∧
    alphaCritSurp p r < 1 ∧
    (∀ α : ℝ, alphaCritSurp p r < α →
      ∑ j : Fin 3, negLogProbG2Field p r α j * gradJFinite p r j < 0) ∧
    ∑ j : Fin 3, negLogProbG2Field p r 1 j * gradJFinite p r j < 0 ∧
    ∑ j : Fin 3, negLogProbG2Field p r 2 j * gradJFinite p r j < 0 := by
  dsimp only
  set ε := Real.exp (-80)
  have hε0 : 0 < ε := Real.exp_pos (-80)
  have hε_small : ε < 1 / 1000 := exp_neg_lt_thousandth (by norm_num : (10 : ℝ) ≤ 80)
  obtain ⟨hp_pos, hp_sum, hr_b, hs_pos, _, _, hnorm, hq⟩ :=
    cexFamily_exact_identities hε0 (by linarith)
  have hqf : -(13 / 10 : ℝ) * (1 - ε) * negLogProb (killP ε) 0 +
      ((252 - 52 * ε) / 10) * negLogProb (killP ε) 1 +
      ((21 + 39 * ε) / 10) * negLogProb (killP ε) 2 ≤ 64 - (6 / 5 : ℝ) * 80 :=
    cexFamily_q_factor_le (by norm_num : (10 : ℝ) ≤ 80)
  have hs2_pos : 0 < (ε * (1 - ε) / (1 + 39 * ε)) ^ 2 := pow_pos hs_pos 2
  have hvpos : 0 < ∑ j : Fin 3, (gradJFinite (killP ε) (killR ε) j) ^ 2 := by
    rw [hnorm]; positivity
  have hqneg : qForm (killP ε) (gradJFinite (killP ε) (killR ε)) <
      -(26 : ℝ) * (ε * (1 - ε) / (1 + 39 * ε)) ^ 2 := by
    rw [hq]
    have hlt : 64 - (6 / 5 : ℝ) * 80 < -26 := by norm_num
    nlinarith
  have hq_lt0 : qForm (killP ε) (gradJFinite (killP ε) (killR ε)) < 0 := by nlinarith
  obtain ⟨hcrit_pos, _, _, hrev⟩ :=
    R2_2_NegLogProbAlphaCritCharacterization (killP ε) (killR ε) hp_sum hvpos hq_lt0
  have hcrit_lt1 : alphaCritSurp (killP ε) (killR ε) < 1 := by
    unfold alphaCritSurp
    rw [div_lt_one_of_neg hq_lt0, hnorm]
    linarith
  refine ⟨hp_pos, hp_sum, hr_b, hcrit_pos, hcrit_lt1, fun α hα => (hrev α).mp hα, ?_, ?_⟩
  · exact (hrev 1).mp hcrit_lt1
  · exact (hrev 2).mp (by linarith)

/-- **Unboundedness Below for `K = 3, G = 2` (`Theorem-Ref` Thm B5(e)):**
For EVERY `α > 0`, NO matter how small, there exists a valid `K = 3` Bernoulli bandit instance
where the `G = 2` negLogProb-modulated update strictly reverses ascent (`⟨F^S_α, ∇J⟩ < 0`)! -/
theorem R2_2_NegLogProbG2UnboundedBelowK3 {α : ℝ} (hα : 0 < α) :
    ∃ (p r : Fin 3 → ℝ),
      (∀ a : Fin 3, 0 < p a) ∧
      (∑ a : Fin 3, p a = 1) ∧
      (∀ a : Fin 3, 0 ≤ r a ∧ r a ≤ 1) ∧
      ∑ j : Fin 3, negLogProbG2Field p r α j * gradJFinite p r j < 0 := by
  set M : ℝ := max 10 (60 + 30 / α)
  have hM10 : 10 ≤ M := le_max_left _ _
  have hMbig : 60 + 30 / α ≤ M := le_max_right _ _
  set ε := Real.exp (-M)
  have hε0 : 0 < ε := Real.exp_pos (-M)
  have hε_small : ε < 1 / 1000 := exp_neg_lt_thousandth hM10
  obtain ⟨hp_pos, hp_sum, hr_b, hs_pos, _, _, hnorm, hq⟩ :=
    cexFamily_exact_identities hε0 (by linarith)
  have hqf : -(13 / 10 : ℝ) * (1 - ε) * negLogProb (killP ε) 0 +
      ((252 - 52 * ε) / 10) * negLogProb (killP ε) 1 +
      ((21 + 39 * ε) / 10) * negLogProb (killP ε) 2 ≤ 64 - (6 / 5 : ℝ) * M :=
    cexFamily_q_factor_le hM10
  have hs2_pos : 0 < (ε * (1 - ε) / (1 + 39 * ε)) ^ 2 := pow_pos hs_pos 2
  refine ⟨killP ε, killR ε, hp_pos, hp_sum, hr_b, ?_⟩
  rw [(R2_2_NegLogProbG2ClosedForm (killP ε) (killR ε) hp_sum α).2, hnorm, hq]
  have hlin : 26 + α * (64 - (6 / 5 : ℝ) * M) < 0 := by
    have hαM : 60 * α + 30 ≤ α * M := by
      have := mul_le_mul_of_nonneg_left hMbig (le_of_lt hα)
      have hdiv : α * (60 + 30 / α) = 60 * α + 30 := by field_simp [ne_of_gt hα]
      linarith
    linarith
  nlinarith [mul_le_mul_of_nonneg_left hqf (mul_nonneg hα.le hs2_pos.le),
    mul_pos hs2_pos (neg_pos.mpr hlin)]

/-! ### 3. What Survives: `K = 2, G = 2` Is Always an Ascent Direction -/

/-- Exact 3-line proof that the cross-entropy factor `X(p) = -(1 - p) log p - p log (1 - p)`
satisfies `X(p) ≥ log 2 + (2p - 1)² ≥ log 2` for every `p ∈ (0, 1)`. -/
lemma crossEntropy_ge_log_two {p : ℝ} (hp0 : 0 < p) (hp1 : p < 1) :
    Real.log 2 + (2 * p - 1) ^ 2 ≤ -(1 - p) * Real.log p - p * Real.log (1 - p) := by
  have h1mp : 0 < 1 - p := by linarith
  have h1 : Real.log (2 * p) ≤ 2 * p - 1 := Real.log_le_sub_one_of_pos (by linarith)
  have h2 : Real.log (2 * (1 - p)) ≤ 2 * (1 - p) - 1 := Real.log_le_sub_one_of_pos (by linarith)
  rw [Real.log_mul (by norm_num) (ne_of_gt hp0)] at h1
  rw [Real.log_mul (by norm_num) (ne_of_gt h1mp)] at h2
  nlinarith

/-- **What Survives (`Refutation-Case`, `Theorem-Ref` Thm B5(e)):**
For `K = 2, G = 2`, every positive distribution `p` on `Fin 2`, every payoff `r`, and every
`α ≥ 0`, `⟨F^S_α, ∇J⟩ ≥ (1 + α log 2) ‖∇J‖² ≥ 0`. -/
theorem R2_2_NegLogProbG2K2AlwaysAscent (p r : Fin 2 → ℝ)
    (hp : ∀ a : Fin 2, 0 < p a) (hsum : ∑ a : Fin 2, p a = 1) {α : ℝ} (hα : 0 ≤ α) :
    (1 + α * Real.log 2) * (∑ j : Fin 2, (gradJFinite p r j) ^ 2) ≤
      ∑ j : Fin 2, negLogProbG2Field p r α j * gradJFinite p r j := by
  rw [(R2_2_NegLogProbG2ClosedForm p r hsum α).2]
  have hp01 : p 0 + p 1 = 1 := by simpa [Fin.sum_univ_two] using hsum
  have hv_sum : gradJFinite p r 0 + gradJFinite p r 1 = 0 := by
    unfold gradJFinite expectedVal
    simp only [Fin.sum_univ_two]
    linear_combination (-(p 0 * r 0 + p 1 * r 1)) * hp01
  have hv1 : gradJFinite p r 1 = -gradJFinite p r 0 := by linarith
  have hq_eq : qForm p (gradJFinite p r) =
      (-(1 - p 0) * Real.log (p 0) - p 0 * Real.log (1 - p 0)) *
        (∑ j : Fin 2, (gradJFinite p r j) ^ 2) := by
    unfold qForm negLogProb
    simp only [Fin.sum_univ_two, hv1]
    have hp1_eq : p 1 = 1 - p 0 := by linarith
    rw [hp1_eq]
    ring
  rw [hq_eq]
  have hp0_lt1 : p 0 < 1 := by linarith [hp 1]
  have hX := crossEntropy_ge_log_two (hp 0) hp0_lt1
  have hnorm_nn : 0 ≤ ∑ j : Fin 2, (gradJFinite p r j) ^ 2 :=
    Finset.sum_nonneg fun j _ => sq_nonneg _
  have hsq_nn : 0 ≤ (2 * p 0 - 1) ^ 2 := sq_nonneg _
  have hαN : 0 ≤ α * ∑ j : Fin 2, (gradJFinite p r j) ^ 2 := mul_nonneg hα hnorm_nn
  nlinarith [mul_nonneg hαN
    (by linarith : (0 : ℝ) ≤ (-(1 - p 0) * Real.log (p 0) - p 0 * Real.log (1 - p 0)) - Real.log 2)]

/-! ### 4. Sharp Critical Threshold `α_crit(G, K)` for Variant P (`Theorem-Ref` Thm B3(b)) -/

/-- Exact sharp critical threshold (`Theorem-Ref` Thm B3(b)):
`α_crit(G, K) = -1 / ((2 - 2^(2 - G)) log K)`. -/
noncomputable def alphaCritP (G K : ℕ) : ℝ :=
  -1 / ((2 - 2 * ((1 : ℝ) / 2) ^ (G - 1)) * Real.log (K : ℝ))

/-- Gibbs inequality: `H(p) ≤ log K` for every positive distribution `p` on `Fin K`. -/
theorem shannonEntropy_le_log_card {K : ℕ} (hK : 1 ≤ K) (p : Fin K → ℝ)
    (hp : ∀ a : Fin K, 0 < p a) (hsum : ∑ a : Fin K, p a = 1) :
    shannonEntropy p ≤ Real.log (K : ℝ) := by
  have hKpos : (0 : ℝ) < (K : ℝ) := by positivity
  have hK_ne : (K : ℝ) ≠ 0 := ne_of_gt hKpos
  have hdiff : shannonEntropy p - Real.log (K : ℝ) =
      ∑ a : Fin K, p a * Real.log (1 / ((K : ℝ) * p a)) := by
    unfold shannonEntropy
    have hterm : ∀ a : Fin K,
        p a * Real.log (1 / ((K : ℝ) * p a)) =
        -p a * Real.log (p a) - p a * Real.log (K : ℝ) := by
      intro a
      rw [one_div, Real.log_inv, Real.log_mul hK_ne (ne_of_gt (hp a))]
      ring
    simp_rw [hterm, Finset.sum_sub_distrib, ← Finset.sum_mul, hsum, one_mul,
      ← Finset.sum_neg_distrib]
    congr 1
    refine Finset.sum_congr rfl fun a _ => by ring
  have hle : ∑ a : Fin K, p a * Real.log (1 / ((K : ℝ) * p a)) ≤ 0 := by
    calc ∑ a : Fin K, p a * Real.log (1 / ((K : ℝ) * p a))
        ≤ ∑ a : Fin K, p a * (1 / ((K : ℝ) * p a) - 1) := by
            refine Finset.sum_le_sum fun a _ => ?_
            exact mul_le_mul_of_nonneg_left
              (Real.log_le_sub_one_of_pos (by positivity [hp a])) (le_of_lt (hp a))
      _ = ∑ a : Fin K, (1 / (K : ℝ) - p a) := by
            refine Finset.sum_congr rfl fun a _ => ?_
            have hpa : p a ≠ 0 := ne_of_gt (hp a)
            field_simp [hK_ne, hpa]
      _ = 1 - 1 := by
            rw [Finset.sum_sub_distrib, Finset.sum_const, Finset.card_univ, Fintype.card_fin,
              nsmul_eq_mul, hsum]
            field_simp [hK_ne]
      _ = 0 := sub_self 1
  linarith

/-- Exact upper bound `κ_G(J) ≤ 2 - 2 * (1/2)^(G-1)` on `[0, 1]`, attained at `J = 1/2`. -/
theorem kappaG_le_max {G : ℕ} (hG : 2 ≤ G) {J : ℝ} (hJ0 : 0 ≤ J) (hJ1 : J ≤ 1) :
    kappaG G J ≤ 2 - 2 * ((1 : ℝ) / 2) ^ (G - 1) := by
  unfold kappaG
  have hconv : ConvexOn ℝ (Set.Ici (0 : ℝ)) (fun x : ℝ => x ^ (G - 1)) := convexOn_pow (G - 1)
  have hineq := hconv.2 (Set.mem_Ici.mpr hJ0) (Set.mem_Ici.mpr (by linarith : (0 : ℝ) ≤ 1 - J))
    (by norm_num : (0 : ℝ) ≤ 1 / 2) (by norm_num : (0 : ℝ) ≤ 1 / 2) (by norm_num)
  simp only [smul_eq_mul] at hineq
  have hmid : (1 / 2 : ℝ) * J + (1 / 2 : ℝ) * (1 - J) = 1 / 2 := by ring
  rw [hmid] at hineq
  linarith

/-- Nonnegativity of Shannon entropy for a probability distribution (`p ∈ (0, 1]`). -/
lemma shannonEntropy_nonneg {K : ℕ} (p : Fin K → ℝ)
    (hp : ∀ a : Fin K, 0 < p a) (hsum : ∑ a : Fin K, p a = 1) :
    0 ≤ shannonEntropy p := by
  unfold shannonEntropy
  rw [neg_nonneg]
  refine Finset.sum_nonpos fun a _ => ?_
  have hle1 : p a ≤ 1 := by
    have := Finset.single_le_sum (f := p) (fun b _ => le_of_lt (hp b)) (Finset.mem_univ a)
    linarith
  exact mul_nonpos_of_nonneg_of_nonpos (le_of_lt (hp a)) (Real.log_nonpos (le_of_lt (hp a)) hle1)

/-- **Theorem-Ref Part B Theorem B3(b) (Sharp Critical Threshold `α_crit(G, K)`):**
For every `G ≥ 2` and `K ≥ 2`:
1. Above threshold (`α > α_crit(G, K)`): `1 + α κ_G(J) H(p) > 0` universally (strict ascent!).
2. At threshold (`α = α_crit(G, K)`): extremal uniform instance has `∇J ≠ 0` yet `F^P_α = 0`.
3. Below threshold (`α < α_crit(G, K)`): extremal uniform instance has `⟨F^P_α, ∇J⟩ < 0`
   (**strict sign reversal!**). -/
theorem R2_2_VariantPSharpAlphaCrit {G K : ℕ} (hG : 2 ≤ G) (hK : 2 ≤ K) :
    (∀ (α : ℝ), alphaCritP G K < α →
      ∀ (p : Fin K → ℝ), (∀ a, 0 < p a) → (∑ a, p a = 1) →
      ∀ (J : ℝ), 0 ≤ J → J ≤ 1 →
      0 < 1 + α * kappaG G J * shannonEntropy p) ∧
    (let pU : Fin K → ℝ := fun _ => 1 / (K : ℝ)
     let rExt : Fin K → ℝ := fun a => if a.val = 0 then 1 else if a.val = 1 then 0 else 1 / 2
     (∀ a, 0 < pU a) ∧
     (∑ a, pU a = 1) ∧
     expectedVal pU rExt = 1 / 2 ∧
     shannonEntropy pU = Real.log (K : ℝ) ∧
     0 < ∑ j : Fin K, (gradJFinite pU rExt j) ^ 2 ∧
     (1 + alphaCritP G K * kappaG G (expectedVal pU rExt) * shannonEntropy pU = 0) ∧
     (∀ α : ℝ, α < alphaCritP G K →
       (1 + α * kappaG G (expectedVal pU rExt) * shannonEntropy pU) *
         (∑ j : Fin K, (gradJFinite pU rExt j) ^ 2) < 0)) := by
  have hKpos : (0 : ℝ) < (K : ℝ) := by positivity
  have hKne : (K : ℝ) ≠ 0 := ne_of_gt hKpos
  have hKgt1 : (1 : ℝ) < (K : ℝ) := by exact_mod_cast (by omega : 1 < K)
  have hlogK_pos : 0 < Real.log (K : ℝ) := Real.log_pos hKgt1
  set κmax : ℝ := 2 - 2 * ((1 : ℝ) / 2) ^ (G - 1)
  have hκmax_ge1 : 1 ≤ κmax := by
    have h1 : kappaG G (1 / 2) = κmax := by
      unfold kappaG κmax; norm_num; ring
    rw [← h1]
    exact one_le_kappaG hG (by norm_num) (by norm_num)
  have hdenom_pos : 0 < κmax * Real.log (K : ℝ) := mul_pos (by linarith) hlogK_pos
  have hdenom_ne : κmax * Real.log (K : ℝ) ≠ 0 := ne_of_gt hdenom_pos
  constructor
  · intro α hα p hp hsum J hJ0 hJ1
    have hκ_ge1 : 1 ≤ kappaG G J := one_le_kappaG hG hJ0 hJ1
    have hκ_le : kappaG G J ≤ κmax := kappaG_le_max hG hJ0 hJ1
    have hH_nn : 0 ≤ shannonEntropy p := shannonEntropy_nonneg p hp hsum
    have hH_le : shannonEntropy p ≤ Real.log (K : ℝ) := shannonEntropy_le_log_card (by omega) p hp hsum
    by_cases hα0 : 0 ≤ α
    · have : 0 ≤ α * kappaG G J * shannonEntropy p := by positivity
      linarith
    · push Not at hα0
      have hprod_le : kappaG G J * shannonEntropy p ≤ κmax * Real.log (K : ℝ) :=
        mul_le_mul hκ_le hH_le hH_nn (by linarith)
      have hα_mul : α * (κmax * Real.log (K : ℝ)) ≤ α * (kappaG G J * shannonEntropy p) :=
        mul_le_mul_of_nonpos_left hprod_le (le_of_lt hα0)
      have hcrit_mul : -1 < α * (κmax * Real.log (K : ℝ)) := by
        have h := mul_lt_mul_of_pos_right hα hdenom_pos
        unfold alphaCritP at h
        change (-1 / (κmax * Real.log (K : ℝ))) * (κmax * Real.log (K : ℝ)) < _ at h
        rw [div_mul_cancel₀ _ hdenom_ne] at h
        exact h
      linarith
  · dsimp only
    set pU : Fin K → ℝ := fun _ => 1 / (K : ℝ)
    set rExt : Fin K → ℝ := fun a => if a.val = 0 then 1 else if a.val = 1 then 0 else 1 / 2
    have hpU_pos : ∀ a : Fin K, 0 < pU a := fun _ => by positivity
    have hpU_sum : ∑ a : Fin K, pU a = 1 := by
      simp only [pU, Finset.sum_const, Finset.card_univ, Fintype.card_fin, nsmul_eq_mul]
      field_simp [hKne]
    have hJext : expectedVal pU rExt = 1 / 2 := by
      unfold expectedVal
      have hsplit : ∑ a : Fin K, pU a * rExt a =
          (1 / (K : ℝ)) * ∑ a : Fin K, (1 / 2 + (if a.val = 0 then (1 / 2 : ℝ) else 0) -
            (if a.val = 1 then (1 / 2 : ℝ) else 0)) := by
        rw [Finset.mul_sum]
        refine Finset.sum_congr rfl fun a _ => ?_
        dsimp only [pU, rExt]
        by_cases h0 : a.val = 0
        · have h1 : a.val ≠ 1 := by omega
          simp [h0, h1]; ring
        · by_cases h1 : a.val = 1
          · simp [h0, h1]
          · simp [h0, h1]
      rw [hsplit, Finset.sum_sub_distrib, Finset.sum_add_distrib]
      have h0idx : (⟨0, by omega⟩ : Fin K) ∈ (Finset.univ : Finset (Fin K)) := Finset.mem_univ _
      have h1idx : (⟨1, by omega⟩ : Fin K) ∈ (Finset.univ : Finset (Fin K)) := Finset.mem_univ _
      have hs0 : ∑ a : Fin K, (if a.val = 0 then (1 / 2 : ℝ) else 0) = 1 / 2 := by
        have : ∀ a : Fin K, (if a.val = 0 then (1 / 2 : ℝ) else 0) =
            (if a = ⟨0, by omega⟩ then (1 / 2 : ℝ) else 0) := fun a => by
          simp [Fin.ext_iff]
        simp only [this, Finset.sum_ite_eq', Finset.mem_univ, ite_true]
      have hs1 : ∑ a : Fin K, (if a.val = 1 then (1 / 2 : ℝ) else 0) = 1 / 2 := by
        have : ∀ a : Fin K, (if a.val = 1 then (1 / 2 : ℝ) else 0) =
            (if a = ⟨1, by omega⟩ then (1 / 2 : ℝ) else 0) := fun a => by
          simp [Fin.ext_iff]
        simp only [this, Finset.sum_ite_eq', Finset.mem_univ, ite_true]
      rw [hs0, hs1, Finset.sum_const, Finset.card_univ, Fintype.card_fin, nsmul_eq_mul]
      field_simp [hKne]
      ring
    have hHext : shannonEntropy pU = Real.log (K : ℝ) := by
      unfold shannonEntropy
      simp only [pU, one_div, Real.log_inv, Finset.sum_const, Finset.card_univ, Fintype.card_fin,
        nsmul_eq_mul]
      field_simp [hKne]
    have hnorm_pos : 0 < ∑ j : Fin K, (gradJFinite pU rExt j) ^ 2 := by
      refine Finset.sum_pos' (fun j _ => sq_nonneg _) ⟨⟨0, by omega⟩, Finset.mem_univ _, ?_⟩
      unfold gradJFinite
      rw [hJext]
      simp only [pU, rExt, ↓reduceIte]
      have : (1 / (K : ℝ)) * (1 - 1 / 2) > 0 := by positivity
      positivity
    have hκ_eq : kappaG G (expectedVal pU rExt) = κmax := by
      rw [hJext]
      unfold kappaG κmax
      norm_num
      ring
    have hat_crit : 1 + alphaCritP G K * kappaG G (expectedVal pU rExt) * shannonEntropy pU = 0 := by
      rw [hκ_eq, hHext]
      unfold alphaCritP
      change 1 + (-1 / (κmax * Real.log (K : ℝ))) * κmax * Real.log (K : ℝ) = 0
      field_simp [hdenom_ne]
      ring
    refine ⟨hpU_pos, hpU_sum, hJext, hHext, hnorm_pos, hat_crit, ?_⟩
    intro α hα
    have hw_neg : 1 + α * kappaG G (expectedVal pU rExt) * shannonEntropy pU < 0 := by
      rw [hκ_eq, hHext]
      have h := mul_lt_mul_of_pos_right hα hdenom_pos
      unfold alphaCritP at h
      change α * (κmax * Real.log (K : ℝ)) <
        (-1 / (κmax * Real.log (K : ℝ))) * (κmax * Real.log (K : ℝ)) at h
      rw [div_mul_cancel₀ _ hdenom_ne] at h
      linarith
    exact mul_neg_of_neg_of_pos hw_neg hnorm_pos

end PureMathWave5.R2
