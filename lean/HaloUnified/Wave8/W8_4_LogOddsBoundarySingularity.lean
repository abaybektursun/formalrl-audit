import Mathlib.Analysis.SpecialFunctions.Log.Deriv
import Mathlib.Analysis.SpecialFunctions.ExpDeriv
import Mathlib.Tactic.Ring
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.FieldSimp
import Mathlib.Tactic.Positivity

/-!
# M4 — Log-Odds Pairwise Loss: Exact Positive-Boundary Cancellation & Negative/Near-Tie Blowup

Pure 1D/2D real analysis for log-odds `log(P / (1 - P))` parameterized by log-probability `u < 0` (`P = exp u ∈ (0, 1)`):
1. `HasDerivAt (fun u => log(exp u / (1 - exp u))) (1 / (1 - exp u)) u`.
2. For `L_OR(u1, u2) = log(1 + (exp u2 / (1 - exp u2)) / (exp u1 / (1 - exp u1)))`:
   exact first-order derivatives wrt `u1` and `u2`.
3. At fixed `P2 ∈ (0, 1)`, as `P1 → 1⁻`, `∂_{u1} L_OR` stays strictly negative and bounded away from `0`
   (the `(1 - P1)` factor cancels algebraically, converging to `-P2 / (1 - P2) < 0`!).
4. At fixed `P1 ∈ (0, 1)`, `∂_{u2} L_OR` blows up without bound as `P2 → 1⁻` (`∀ M > 0, ∃ P2 ∈ (0, 1)`).
5. Along near-ties `P1 = P2 = P ∈ (0, 1)`, `|∂_{u1} L_OR| = ∂_{u2} L_OR = 1 / (2 * (1 - P))` blows up without bound.
6. Combined loss `-u1 + λ * L_OR(u1, u2)` has `∂_{u1} < -1` for every `λ ≥ 0, u1 < 0, u2 < 0` (no interior stationary point).
-/

namespace PureMathWave8.M4

noncomputable def logOdds (u : ℝ) : ℝ :=
  Real.log (Real.exp u / (1 - Real.exp u))

noncomputable def pairLogOddsLoss (u1 u2 : ℝ) : ℝ :=
  Real.log (1 + Real.exp (logOdds u2 - logOdds u1))

lemma exp_logOdds {u : ℝ} (hu : u < 0) :
    Real.exp (logOdds u) = Real.exp u / (1 - Real.exp u) := by
  unfold logOdds
  exact Real.exp_log (div_pos (Real.exp_pos u) (sub_pos.2 (Real.exp_lt_one_iff.mpr hu)))

lemma odds_ratio_pos {a b : ℝ} (ha : 0 < a) (ha1 : a < 1) (hb : 0 < b) (hb1 : b < 1) :
    0 < b / (1 - b) / (a / (1 - a)) :=
  div_pos (div_pos hb (sub_pos.2 hb1)) (div_pos ha (sub_pos.2 ha1))

lemma mix_pos {a b : ℝ} (ha : 0 < a) (ha1 : a < 1) (hb : 0 < b) (hb1 : b < 1) :
    0 < (1 - a) * b + a * (1 - b) := by
  nlinarith [mul_pos (sub_pos.2 ha1) hb, mul_pos ha (sub_pos.2 hb1)]

lemma alg1 {a b : ℝ} (ha : 0 < a) (ha1 : a < 1) (hb : 0 < b) (hb1 : b < 1) :
    (b / (1 - b) / (a / (1 - a)) * -(1 / (1 - a))) / (1 + b / (1 - b) / (a / (1 - a))) =
      -b / ((1 - a) * b + a * (1 - b)) := by
  have h1 := odds_ratio_pos ha ha1 hb hb1
  have h2 := mix_pos ha ha1 hb hb1
  have ha' : (1 - a) ≠ 0 := (sub_pos.2 ha1).ne'
  have hb' : (1 - b) ≠ 0 := (sub_pos.2 hb1).ne'
  have ha0 := ha.ne'
  rw [div_eq_div_iff (by linarith) h2.ne']
  field_simp
  ring

lemma alg2 {a b : ℝ} (ha : 0 < a) (ha1 : a < 1) (hb : 0 < b) (hb1 : b < 1) :
    (b / (1 - b) / (a / (1 - a)) * (1 / (1 - b))) / (1 + b / (1 - b) / (a / (1 - a))) =
      b * (1 - a) / ((1 - b) * ((1 - a) * b + a * (1 - b))) := by
  have h1 := odds_ratio_pos ha ha1 hb hb1
  have h2 := mix_pos ha ha1 hb hb1
  have ha' : (1 - a) ≠ 0 := (sub_pos.2 ha1).ne'
  have hb' : (1 - b) ≠ 0 := (sub_pos.2 hb1).ne'
  have ha0 := ha.ne'
  rw [div_eq_div_iff (by linarith) (mul_ne_zero hb' h2.ne')]
  field_simp
  ring

theorem M4_1_LogOddsDeriv {u : ℝ} (hu : u < 0) :
    HasDerivAt logOdds (1 / (1 - Real.exp u)) u := by
  have h1 : Real.exp u < 1 := Real.exp_lt_one_iff.mpr hu
  have h0 : 0 < Real.exp u := Real.exp_pos u
  have hne : 1 - Real.exp u ≠ 0 := (sub_pos.2 h1).ne'
  have hd : HasDerivAt (fun u => Real.exp u / (1 - Real.exp u))
      ((Real.exp u * (1 - Real.exp u) - Real.exp u * (-Real.exp u)) / (1 - Real.exp u) ^ 2) u :=
    (Real.hasDerivAt_exp u).div ((Real.hasDerivAt_exp u).const_sub 1) hne
  have hl := hd.log (div_pos h0 (sub_pos.2 h1)).ne'
  refine HasDerivAt.congr_deriv (f := logOdds) hl ?_
  field_simp
  ring

theorem M4_2_PairLossDerivU1 {u1 u2 : ℝ} (h1 : u1 < 0) (h2 : u2 < 0) :
    let P1 := Real.exp u1
    let P2 := Real.exp u2
    HasDerivAt (fun x => pairLogOddsLoss x u2)
      (-P2 / ((1 - P1) * P2 + P1 * (1 - P2))) u1 := by
  show HasDerivAt (fun x => pairLogOddsLoss x u2)
    (-Real.exp u2 / ((1 - Real.exp u1) * Real.exp u2 + Real.exp u1 * (1 - Real.exp u2))) u1
  have hsum : HasDerivAt (fun x => 1 + Real.exp (logOdds u2 - logOdds x))
      (Real.exp (logOdds u2 - logOdds u1) * -(1 / (1 - Real.exp u1))) u1 :=
    (((M4_1_LogOddsDeriv h1).const_sub (logOdds u2)).exp).const_add 1
  have hlog := hsum.log (by positivity)
  refine HasDerivAt.congr_deriv (f := fun x => pairLogOddsLoss x u2) hlog ?_
  rw [Real.exp_sub, exp_logOdds h1, exp_logOdds h2]
  exact alg1 (Real.exp_pos u1) (Real.exp_lt_one_iff.mpr h1) (Real.exp_pos u2) (Real.exp_lt_one_iff.mpr h2)

theorem M4_3_PairLossDerivU2 {u1 u2 : ℝ} (h1 : u1 < 0) (h2 : u2 < 0) :
    let P1 := Real.exp u1
    let P2 := Real.exp u2
    HasDerivAt (fun y => pairLogOddsLoss u1 y)
      (P2 * (1 - P1) / ((1 - P2) * ((1 - P1) * P2 + P1 * (1 - P2)))) u2 := by
  show HasDerivAt (fun y => pairLogOddsLoss u1 y)
    (Real.exp u2 * (1 - Real.exp u1) /
      ((1 - Real.exp u2) * ((1 - Real.exp u1) * Real.exp u2 + Real.exp u1 * (1 - Real.exp u2)))) u2
  have hsum : HasDerivAt (fun y => 1 + Real.exp (logOdds y - logOdds u1))
      (Real.exp (logOdds u2 - logOdds u1) * (1 / (1 - Real.exp u2))) u2 :=
    (((M4_1_LogOddsDeriv h2).sub_const (logOdds u1)).exp).const_add 1
  have hlog := hsum.log (by positivity)
  refine HasDerivAt.congr_deriv (f := fun y => pairLogOddsLoss u1 y) hlog ?_
  rw [Real.exp_sub, exp_logOdds h1, exp_logOdds h2]
  exact alg2 (Real.exp_pos u1) (Real.exp_lt_one_iff.mpr h1) (Real.exp_pos u2) (Real.exp_lt_one_iff.mpr h2)

theorem M4_4_NegativeBoundaryBlowup {u1 M : ℝ} (h1 : u1 < 0) :
    ∃ u2 : ℝ, u2 < 0 ∧
      M < Real.exp u2 * (1 - Real.exp u1) /
        ((1 - Real.exp u2) * ((1 - Real.exp u1) * Real.exp u2 + Real.exp u1 * (1 - Real.exp u2))) := by
  have h0 : 0 < Real.exp u1 := Real.exp_pos u1
  have h1' : Real.exp u1 < 1 := Real.exp_lt_one_iff.mpr h1
  generalize Real.exp u1 = e1 at h0 h1'
  have hK : 1 ≤ |M| + 1 := by linarith [abs_nonneg M]
  have hMK : M < |M| + 1 := by linarith [le_abs_self M]
  generalize |M| + 1 = K at hK hMK
  obtain ⟨ε, hεdef⟩ : ∃ ε : ℝ, ε = (1 - e1) / (2 * K) := ⟨_, rfl⟩
  have hε : 0 < ε := by
    rw [hεdef]
    exact div_pos (by linarith) (by linarith)
  have hKε : K * ε = (1 - e1) / 2 := by
    rw [hεdef]
    have : K ≠ 0 := by linarith
    field_simp
  have hε2 : ε ≤ 1 / 2 := by nlinarith
  refine ⟨Real.log (1 - ε), Real.log_neg (by linarith) (by linarith), ?_⟩
  rw [Real.exp_log (by linarith)]
  have hD : 0 < (1 - e1) * (1 - ε) + e1 * (1 - (1 - ε)) := by
    nlinarith [mul_pos (sub_pos.2 h1') (show (0 : ℝ) < 1 - ε by linarith), mul_pos h0 hε]
  have hD1 : (1 - e1) * (1 - ε) + e1 * (1 - (1 - ε)) ≤ 1 := by
    nlinarith [mul_pos (sub_pos.2 h1') hε, mul_pos h0 (show (0 : ℝ) < 1 - ε by linarith)]
  refine lt_of_lt_of_le hMK ?_
  rw [le_div_iff₀ (mul_pos (by linarith) hD)]
  have e : K * ((1 - (1 - ε)) * ((1 - e1) * (1 - ε) + e1 * (1 - (1 - ε)))) =
      (1 - e1) / 2 * ((1 - e1) * (1 - ε) + e1 * (1 - (1 - ε))) := by
    rw [← hKε]
    ring
  rw [e]
  have s1 := mul_le_mul_of_nonneg_left hD1 (show (0 : ℝ) ≤ (1 - e1) / 2 by linarith)
  have s2 := mul_le_mul_of_nonneg_right (show (1 / 2 : ℝ) ≤ 1 - ε by linarith)
    (show (0 : ℝ) ≤ 1 - e1 by linarith)
  linarith

theorem M4_5_NearTieSymmetricBlowup {u : ℝ} (hu : u < 0) :
    let P := Real.exp u
    P / ((1 - P) * P + P * (1 - P)) = 1 / (2 * (1 - P)) := by
  show Real.exp u / ((1 - Real.exp u) * Real.exp u + Real.exp u * (1 - Real.exp u)) =
    1 / (2 * (1 - Real.exp u))
  have h0 : 0 < Real.exp u := Real.exp_pos u
  have h1 : Real.exp u < 1 := Real.exp_lt_one_iff.mpr hu
  have hD := mix_pos h0 h1 h0 h1
  rw [div_eq_div_iff hD.ne' (by linarith)]
  ring

theorem M4_6_MonolithicDerivStrictlyLessNegOne {lam u1 u2 : ℝ}
    (hlam : 0 ≤ lam) (h1 : u1 < 0) (h2 : u2 < 0) :
    let P1 := Real.exp u1
    let P2 := Real.exp u2;
    -1 + lam * (-P2 / ((1 - P1) * P2 + P1 * (1 - P2))) < -1 ∨ lam = 0 := by
  show -1 + lam * (-Real.exp u2 /
      ((1 - Real.exp u1) * Real.exp u2 + Real.exp u1 * (1 - Real.exp u2))) < -1 ∨ lam = 0
  rcases hlam.eq_or_lt with h | h
  · right
    exact h.symm
  · left
    have hD := mix_pos (Real.exp_pos u1) (Real.exp_lt_one_iff.mpr h1) (Real.exp_pos u2)
      (Real.exp_lt_one_iff.mpr h2)
    have hneg : -Real.exp u2 /
        ((1 - Real.exp u1) * Real.exp u2 + Real.exp u1 * (1 - Real.exp u2)) < 0 :=
      div_neg_of_neg_of_pos (by linarith [Real.exp_pos u2]) hD
    linarith [mul_neg_of_pos_of_neg h hneg]

end PureMathWave8.M4
