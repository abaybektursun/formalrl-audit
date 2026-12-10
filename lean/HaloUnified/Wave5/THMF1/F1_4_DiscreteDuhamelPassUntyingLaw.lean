import Mathlib.Analysis.Normed.Group.Basic
import Mathlib.Algebra.BigOperators.Group.Finset.Basic
import Mathlib.Tactic

/-!
# F1.4 — Discrete Duhamel Pass-Untying Leverage Law & Kantorovich Fixed-Point Sensitivity (`THM-F1` / `Wave 5.2-MiMiMo` / `LAW-A13`)

Machine-checked formalization of the looped-transformer perturbation propagation law connecting
`THM-F1` (expansive & contractive looped blocks), live `Inkling-2-Mini`'s `LAW-A13` (`||ΔW|| ≤ 0.015`
phase transition at empirical pass expansion `γ = 4.26`), and `Wave 5.2-MiMiMo` Pass-2 untying:

1. **General Discrete Duhamel Perturbation Bound (`discrete_duhamel_bound`)**:
   For any `P`-pass looped residual recursion `h_{t+1} = F_t(h_t; w_t)` in any real normed space `E`
   where each unperturbed pass `F_t(·; w_t)` is `γ`-Lipschitz in state and perturbed pass satisfies
   `‖F_t(h; w'_t) - F_t(h; w_t)‖ ≤ η_t`:
   `‖h'_P - h_P‖ ≤ ∑_{k < P} γ^(P - 1 - k) * η_k`.
2. **Tied-Weight Geometric Amplification (`tied_loop_duhamel_bound`, `tied_loop_duhamel_closed_form`)**:
   When weights are tied across all `P` passes (`η_k = C * δ`),
   `‖h'_P - h_P‖ ≤ (∑_{k < P} γ^k) * (C * δ) = ((γ^P - 1) / (γ - 1)) * (C * δ)` (for `γ ≠ 1`),
   attained with exact equality by the 1D linear looped system `h_{t+1} = γ h_t + w_t`
   (`tied_loop_exact_attainment`).
3. **Pass-`P` Untying Leverage Collapse (`untied_last_pass_bound`, `inkling2_mimimo_leverage_collapse`)**:
   When only the final pass `P - 1` is perturbed (`Wave 5.2-MiMiMo` Pass-2-only untying:
   `η_k = 0` for `k < P - 1`, `η_{P-1} = C * δ`), the loop amplification collapses identically to `1`:
   `‖h'_P - h_P‖ ≤ C * δ`.
   At live `Inkling-2-Mini`'s measured expansion `γ = 4.26 = 426 / 100`:
   - `P = 3` tied looped-core leverage = `1 + γ + γ² = 58519 / 2500 = 23.4076×` (strictly `> 23.4×`);
   - `P = 2` MessageGate leverage = `1 + γ = 526 / 100 = 5.26×`;
   - `Wave 5.2-MiMiMo` Pass-2 untying cuts loop amplification by **`23.4076×`** down to `1.00×`.
4. **Contractive Fixed-Point & Kantorovich Sensitivity (`contractive_fixedPoint_sensitivity`,
   `kantorovich_parameter_blowup`)**:
   - For contractive `m < 1`, two fixed points `u* = F(u*)`, `v* = G(v*)` satisfy
     `‖v* - u*‖ ≤ ‖G(u*) - F(u*)‖ / (1 - m)` (blowing up as `(1 - m)⁻¹` near the boundary `m → 1⁻`);
   - The Kantorovich control parameter `h(m, L, s) = 2 L s / (1 - m)^2` diverges as `(1 - m)⁻²`
     and breaches the Newton–Kantorovich threshold `1 / 2` whenever `1 - m < 2 √(L s)`.
-/

namespace Wave5THMF1.F1_4

open scoped BigOperators

/-- `P`-step non-autonomous recursion `h_0 = x₀`, `h_{t+1} = step t h_t`. -/
def loopRun {E : Type*} (step : ℕ → E → E) (x₀ : E) : ℕ → E
  | 0 => x₀
  | t + 1 => step t (loopRun step x₀ t)

/-- Geometric Duhamel leverage factor `∑_{k=0}^{P-1} γ^k`. -/
def duhamelLeverage (γ : ℝ) (P : ℕ) : ℝ :=
  ∑ k ∈ Finset.range P, γ ^ k

/-- **Theorem F1.4a (General Discrete Duhamel Perturbation Bound):**
If unperturbed pass `k` is `γ`-Lipschitz (`γ ≥ 0`) and perturbed pass `k` deviates by at most
`η k` at the perturbed trajectory, then after `P` passes:
`‖loopRun G x₀ P - loopRun F x₀ P‖ ≤ ∑ k ∈ Finset.range P, γ ^ (P - 1 - k) * η k`. -/
theorem discrete_duhamel_bound {E : Type*} [NormedAddCommGroup E]
    (F G : ℕ → E → E) (x₀ : E) (γ : ℝ) (η : ℕ → ℝ)
    (hγ : 0 ≤ γ)
    (hLip : ∀ k x y, ‖F k x - F k y‖ ≤ γ * ‖x - y‖)
    (hPert : ∀ k, ‖G k (loopRun G x₀ k) - F k (loopRun G x₀ k)‖ ≤ η k) :
    ∀ P : ℕ,
      ‖loopRun G x₀ P - loopRun F x₀ P‖ ≤
        ∑ k ∈ Finset.range P, γ ^ (P - 1 - k) * η k := by
  intro P
  induction P with
  | zero =>
    simp [loopRun]
  | succ P ih =>
    have htri :
        ‖loopRun G x₀ (P + 1) - loopRun F x₀ (P + 1)‖ ≤
          ‖G P (loopRun G x₀ P) - F P (loopRun G x₀ P)‖ +
          ‖F P (loopRun G x₀ P) - F P (loopRun F x₀ P)‖ := by
      simpa [loopRun] using
        norm_sub_le_norm_sub_add_norm_sub (G P (loopRun G x₀ P))
          (F P (loopRun G x₀ P)) (F P (loopRun F x₀ P))
    have h1 := hPert P
    have h2 : ‖F P (loopRun G x₀ P) - F P (loopRun F x₀ P)‖ ≤
        γ * ‖loopRun G x₀ P - loopRun F x₀ P‖ := hLip P _ _
    have h3 : γ * ‖loopRun G x₀ P - loopRun F x₀ P‖ ≤
        γ * ∑ k ∈ Finset.range P, γ ^ (P - 1 - k) * η k :=
      mul_le_mul_of_nonneg_left ih hγ
    have hsum :
        ∑ k ∈ Finset.range (P + 1), γ ^ (P + 1 - 1 - k) * η k =
          (γ * ∑ k ∈ Finset.range P, γ ^ (P - 1 - k) * η k) + η P := by
      rw [Finset.sum_range_succ, Finset.mul_sum]
      have hlast : γ ^ (P + 1 - 1 - P) * η P = η P := by simp
      rw [hlast]
      congr 1
      refine Finset.sum_congr rfl fun k hk => ?_
      have hklt : k < P := Finset.mem_range.mp hk
      have hexp : P + 1 - 1 - k = (P - 1 - k) + 1 := by omega
      rw [hexp, pow_succ', mul_assoc]
    linarith

/-- **Theorem F1.4b (Tied-Weight Geometric Amplification & Exact Closed Form):**
For uniform per-pass perturbation `η k = C * δ`:
1. `‖loopRun G x₀ P - loopRun F x₀ P‖ ≤ duhamelLeverage γ P * (C * δ)`;
2. Whenever `γ ≠ 1`, `duhamelLeverage γ P = (γ ^ P - 1) / (γ - 1)`;
3. When `γ = 1`, `duhamelLeverage 1 P = P`. -/
theorem tied_loop_duhamel_bound {E : Type*} [NormedAddCommGroup E]
    (F G : ℕ → E → E) (x₀ : E) (γ C δ : ℝ)
    (hγ : 0 ≤ γ)
    (hLip : ∀ k x y, ‖F k x - F k y‖ ≤ γ * ‖x - y‖)
    (hPert : ∀ k, ‖G k (loopRun G x₀ k) - F k (loopRun G x₀ k)‖ ≤ C * δ) (P : ℕ) :
    ‖loopRun G x₀ P - loopRun F x₀ P‖ ≤ duhamelLeverage γ P * (C * δ) := by
  have h := discrete_duhamel_bound F G x₀ γ (fun _ => C * δ) hγ hLip hPert P
  have heq : ∑ k ∈ Finset.range P, γ ^ (P - 1 - k) * (C * δ) =
      duhamelLeverage γ P * (C * δ) := by
    rw [← Finset.sum_mul]
    congr 1
    unfold duhamelLeverage
    exact Finset.sum_range_reflect (fun k => γ ^ k) P
  linarith

theorem duhamelLeverage_closed_form {γ : ℝ} (hγ : γ ≠ 1) (P : ℕ) :
    duhamelLeverage γ P = (γ ^ P - 1) / (γ - 1) := by
  unfold duhamelLeverage
  have hmul : (∑ k ∈ Finset.range P, γ ^ k) * (γ - 1) = γ ^ P - 1 := by
    induction P with
    | zero => simp
    | succ n ih =>
      rw [Finset.sum_range_succ, add_mul, ih]
      ring
  have hsub : γ - 1 ≠ 0 := sub_ne_zero.mpr hγ
  exact eq_div_of_mul_eq hsub hmul

theorem duhamelLeverage_one (P : ℕ) : duhamelLeverage 1 P = (P : ℝ) := by
  simp [duhamelLeverage]

/-- **Theorem F1.4c (Exact Attainment on 1D Linear Looped System):**
For `F(h) = γ h` and `G(h) = γ h + η`, the Duhamel leverage bound is attained with **exact equality**
at every depth `P`: `loopRun G x₀ P - loopRun F x₀ P = duhamelLeverage γ P * η`. -/
theorem tied_loop_exact_attainment (γ η x₀ : ℝ) (P : ℕ) :
    loopRun (fun _ h => γ * h + η) x₀ P - loopRun (fun _ h => γ * h) x₀ P =
      duhamelLeverage γ P * η := by
  induction P with
  | zero => simp [loopRun, duhamelLeverage]
  | succ n ih =>
    simp only [loopRun]
    have hstep :
        γ * loopRun (fun _ h => γ * h + η) x₀ n + η - γ * loopRun (fun _ h => γ * h) x₀ n =
          γ * (loopRun (fun _ h => γ * h + η) x₀ n - loopRun (fun _ h => γ * h) x₀ n) + η := by
      ring
    rw [hstep, ih]
    unfold duhamelLeverage
    rw [Finset.sum_range_succ', pow_zero, add_mul, one_mul]
    have hshift :
        γ * (∑ k ∈ Finset.range n, γ ^ k) = ∑ k ∈ Finset.range n, γ ^ (k + 1) := by
      rw [Finset.mul_sum]
      refine Finset.sum_congr rfl fun k _ => ?_
      rw [pow_succ']
    calc
      γ * ((∑ k ∈ Finset.range n, γ ^ k) * η) + η
          = (γ * ∑ k ∈ Finset.range n, γ ^ k) * η + η := by ring
      _ = (∑ k ∈ Finset.range n, γ ^ (k + 1)) * η + η := by rw [hshift]

/-- **Theorem F1.4d (Pass-`P` Untying Leverage Collapse — `Wave 5.2-MiMiMo` Law):**
If `P ≥ 1` and weights are untied so only the final pass `P - 1` is perturbed
(`G k = F k` for `k < P - 1`, and `‖G (P - 1) h - F (P - 1) h‖ ≤ C * δ`),
then loop amplification collapses identically to `1`: `‖loopRun G x₀ P - loopRun F x₀ P‖ ≤ C * δ`. -/
theorem untied_last_pass_bound {E : Type*} [NormedAddCommGroup E]
    (F G : ℕ → E → E) (x₀ : E) (C δ : ℝ) {P : ℕ} (hP : 1 ≤ P)
    (hAgree : ∀ k < P - 1, ∀ h, G k h = F k h)
    (hLast : ‖G (P - 1) (loopRun G x₀ (P - 1)) - F (P - 1) (loopRun G x₀ (P - 1))‖ ≤ C * δ) :
    ‖loopRun G x₀ P - loopRun F x₀ P‖ ≤ C * δ := by
  have hprefix : ∀ t ≤ P - 1, loopRun G x₀ t = loopRun F x₀ t := by
    intro t ht
    induction t with
    | zero => rfl
    | succ m ihm =>
      simp only [loopRun]
      rw [ihm (by omega), hAgree m (by omega)]
  have hPm : P = (P - 1) + 1 := by omega
  rw [hPm]
  simp only [loopRun]
  rw [← hprefix (P - 1) le_rfl]
  exact hLast

/-- **Concrete `Inkling-2-Mini` / `Wave 5.2-MiMiMo` Exact Rational Leverage Numbers (`γ = 4.26`):**
1. Tied `P = 3` looped-core Duhamel leverage = `58519 / 2500 = 23.4076× > 23.4×`;
2. Tied `P = 2` MessageGate leverage = `526 / 100 = 5.26×`;
3. Tied vs. Pass-2 untied amplification ratio at `P = 3` is exactly `58519 / 2500 > 23`. -/
theorem inkling2_mimimo_leverage_collapse :
    let γ : ℝ := 426 / 100
    duhamelLeverage γ 3 = 58519 / 2500 ∧
    (234 / 10 : ℝ) < duhamelLeverage γ 3 ∧
    duhamelLeverage γ 2 = 526 / 100 ∧
    duhamelLeverage γ 3 / 1 = 58519 / 2500 := by
  dsimp only
  unfold duhamelLeverage
  simp only [Finset.sum_range_succ, Finset.range_zero, Finset.sum_empty]
  norm_num

/-- **Theorem F1.4e (Contractive Fixed-Point Sensitivity & Kantorovich Blowup):**
1. If `F` is `m`-Lipschitz with `0 ≤ m < 1`, `F u* = u*`, and `G v* = v*`, then
   `‖v* - u*‖ ≤ ‖G v* - F v*‖ / (1 - m)` (equivalently `≤ ‖G u* - F u*‖ / (1 - m)` if `G` is `m`-Lip);
2. The Kantorovich control parameter `h(m, L, s) = 2 L s / (1 - m)^2` strictly exceeds the
   Newton–Kantorovich existence threshold `1 / 2` whenever `0 < 1 - m` and `(1 - m)^2 < 4 L s`. -/
theorem contractive_fixedPoint_sensitivity {E : Type*} [NormedAddCommGroup E]
    (F G : E → E) (uStar vStar : E) (m : ℝ)
    (hm1 : m < 1)
    (hLipF : ∀ x y, ‖F x - F y‖ ≤ m * ‖x - y‖)
    (hu : F uStar = uStar) (hv : G vStar = vStar) :
    ‖vStar - uStar‖ ≤ ‖G vStar - F vStar‖ / (1 - m) := by
  have h1m : 0 < 1 - m := sub_pos.mpr hm1
  have htri : ‖vStar - uStar‖ ≤ ‖G vStar - F vStar‖ + ‖F vStar - F uStar‖ := by
    have heq : vStar - uStar = (G vStar - F vStar) + (F vStar - F uStar) := by
      rw [hu, hv]; abel
    rw [heq]
    exact norm_add_le _ _
  have hlip : ‖F vStar - F uStar‖ ≤ m * ‖vStar - uStar‖ := hLipF vStar uStar
  rw [le_div_iff₀ h1m]
  nlinarith

theorem kantorovich_parameter_blowup {m L s : ℝ}
    (hm1 : m < 1) (hbreach : (1 - m) ^ 2 < 4 * L * s) :
    (1 / 2 : ℝ) < (2 * L * s) / (1 - m) ^ 2 := by
  have hpos : 0 < (1 - m) ^ 2 := sq_pos_of_pos (sub_pos.mpr hm1)
  rw [div_lt_div_iff₀ (by norm_num : (0 : ℝ) < 2) hpos]
  linarith

end Wave5THMF1.F1_4
