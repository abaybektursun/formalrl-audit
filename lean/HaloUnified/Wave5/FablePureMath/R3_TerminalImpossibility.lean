import Mathlib.Analysis.InnerProductSpace.PiL2
import Mathlib.Analysis.SpecialFunctions.Trigonometric.Arctan
import Mathlib.Topology.Order.IntermediateValue
import Mathlib.Tactic

/-!
# F1.2 — Terminal-Only Extrapolation Impossibility (`Refutation-Case`, `Theorem-Ref`)

Formalizes the terminal-only non-identifiability and impossibility theorems of `Theorem-Ref`
(Part A §§5–6, Part B §5) and `Refutation-Case`, explaining mathematically
why terminal-only observation or terminal-state extrapolation (such as `terminal extrapolation` on
expansive expansive benchmark) cannot identify either the true fixed point or future iterates:

1. **`terminalOnly_divergent_extrapolation_and_fixedPoint` (`Theorem-Ref` Thm B6(a))**:
   In any nontrivial real normed space `E`, for every Lipschitz constant `Λ > 0`, depth `P ≥ 1`,
   terminal state `h_P ∈ E`, and arbitrary divergence threshold `M > 0`, there exist two
   exact `Λ`-Lipschitz operators `Φ₁, Φ₂` with **identical terminal state** `h_P` at depth `P`
   such that `Φ₁` fixes `h_P`, yet `Φ₂`'s next-loop extrapolations diverge by strictly more
   than `M` at every `P + k` (`k ≥ 1`), and (for `Λ ≠ 1`) their true fixed points also diverge
   by strictly more than `M`.
2. **`terminalOnly_bounded_init_still_diverges_expansive` (`Theorem-Ref` Thm B6(b2))**:
   For `Λ ≥ 1` and `P ∤ k`, even fixing **both** the initial state `u₀ = 0` AND the terminal
   state `h_P = 0` permits two `Λ`-Lipschitz (isometric) operators whose depth-`(P+k)` iterates
   and true fixed points diverge beyond any `M > 0`.
3. **`counterexample_R3_terminal_only_sphere_maximal_diameter` (`Refutation-Case` Witness A1)**:
   On the scaled-norm sphere `S_d`, `F(u) = -2 u` achieves zero terminal loss at depth `P = 3` yet
   attains the maximal possible sphere-diameter error `2 √d` at every even depth `4, 6, 8, ...`.
4. **`counterexample_R3_terminal_only_affine_any_angle` (`Theorem-Ref` Prop A4.2)**:
   Explicit continuous 1-parameter family of linear post-norm residual maps on `S_2 ⊂ ℝ^2`
   achieving exact zero terminal loss at depth `P` while attaining **every** prescribed angular
   error `ε ∈ (0, π/2)` at depth `P + k`.
5. **`counterexample_R3_two_consecutive_depths_not_stable` (`Refutation-Case` Part B / `Theorem-Ref` Prop A4.4)**:
   Zero loss at two consecutive depths `P-1, P` implies `t` is a fixed point, but does **not**
   imply stability: explicit complex-squaring post-norm block on `S_2` with zero loss at depths
   `2` and `3`, yet exact `2^l`-angle-doubling Lyapunov instability.
6. **`counterexample_R3_visited_lyapunov_not_sufficient` (`Theorem-Ref` Prop A5.2)**:
   Strict Lyapunov decrease `V(u_{l+1}) ≤ 0.49 V(u_l)` on all optimization depths `0, 1, 2` does
   not prevent strict monotone growth of `V` for all extrapolation depths `l ≥ 3`.
-/

/-! ### 0. Post-norm sphere projection primitives

RECONSTRUCTED PRELUDE. The module `PureMathWave5THMF1.F1_1_PostNormDiskVsPreNormRefutation`
that this file originally imported is not present in this project, so the two definitions and
two lemmas it supplied are restated here, in the namespace the rest of the file opens. They are
reconstructed from how this file's statements, docstrings and proofs use them: `rmsProj d` is
the radial projection `Π` onto the scaled-norm sphere `S_d = {v | ‖v‖ = √d}`, and
`postNormStep d F u = Π(u + F u)`. -/

namespace PureMathWave5THMF1.F1_1

/-- Radial projection `Π` onto the scaled-norm sphere `S_d = {v | ‖v‖ = √d}`. -/
noncomputable def rmsProj (d : ℕ) (v : EuclideanSpace ℝ (Fin d)) : EuclideanSpace ℝ (Fin d) :=
  (Real.sqrt d / ‖v‖) • v

/-- Post-norm residual step `u ↦ Π(u + F u)`. -/
noncomputable def postNormStep (d : ℕ)
    (F : EuclideanSpace ℝ (Fin d) → EuclideanSpace ℝ (Fin d))
    (u : EuclideanSpace ℝ (Fin d)) : EuclideanSpace ℝ (Fin d) :=
  rmsProj d (u + F u)

/-- The projection of a nonzero vector lies on the sphere `S_d`. -/
lemma rmsProj_norm {d : ℕ} {v : EuclideanSpace ℝ (Fin d)} (hv : v ≠ 0) :
    ‖rmsProj d v‖ = Real.sqrt d := by
  unfold rmsProj
  rw [norm_smul, Real.norm_of_nonneg (div_nonneg (Real.sqrt_nonneg _) (norm_nonneg _)),
    div_mul_cancel₀ _ (norm_ne_zero_iff.mpr hv)]

/-- If `F u = c • u` with `c < -1` at a point `u` of the sphere `S_d`, the post-norm step sends
`u` to its antipode. -/
lemma postNorm_antipodal_of_lt_neg_one {d : ℕ} (hd : 0 < d)
    (F : EuclideanSpace ℝ (Fin d) → EuclideanSpace ℝ (Fin d))
    (u : EuclideanSpace ℝ (Fin d)) (hu : ‖u‖ = Real.sqrt d)
    {c : ℝ} (hc : c < -1) (hF : F u = c • u) :
    postNormStep d F u = -u := by
  unfold postNormStep rmsProj
  have hsd : 0 < Real.sqrt d := Real.sqrt_pos.mpr (by exact_mod_cast hd)
  have hsum : u + F u = (1 + c) • u := by rw [hF, add_smul, one_smul]
  have hneg : 1 + c < 0 := by linarith
  rw [hsum, norm_smul, hu, Real.norm_eq_abs, abs_of_neg hneg, smul_smul]
  have hcoef : Real.sqrt d / (-(1 + c) * Real.sqrt d) * (1 + c) = -1 := by
    field_simp [hsd.ne', hneg.ne]
  rw [hcoef, neg_one_smul]

end PureMathWave5THMF1.F1_1

namespace PureMathWave5.R3_Term

open scoped BigOperators
open PureMathWave5THMF1.F1_1

/-! ### 1. General Normed-Space Terminal-Only Extrapolation Impossibility -/

/-- **Terminal-Only Extrapolation & Fixed-Point Impossibility (`Theorem-Ref` Thm B6(a)).**
In any nontrivial real normed space `E`, given only the terminal state `h_P` at depth `P ≥ 1`
(with zero terminal loss), for any `Λ > 0` and any prescribed divergence threshold `M > 0`,
there exist two exact `Λ`-Lipschitz iterated operators `Φ₁, Φ₂ : E → E` and initial states
`u₀₁, u₀₂` such that:
1. Both `Φ₁` and `Φ₂` are exact `Λ`-similarities (`dist (Φ x) (Φ y) = Λ * dist x y`),
2. Both reach the **exact same terminal state** `h_P` at depth `P`:
   `Φ₁^[P] u₀₁ = h_P` and `Φ₂^[P] u₀₂ = h_P`,
3. `Φ₁` fixes `h_P` for all future loops (`Φ₁^[P + k] u₀₁ = h_P`),
4. `Φ₂` diverges beyond `M` at **every** extrapolated depth `P + k` (`k ≥ 1`), and
5. Whenever `Λ ≠ 1`, their true fixed points `x₁*, x₂*` also diverge by strictly more than `M`. -/
theorem terminalOnly_divergent_extrapolation_and_fixedPoint
    {E : Type*} [NormedAddCommGroup E] [NormedSpace ℝ E] [Nontrivial E]
    {Λ : ℝ} (hΛ : 0 < Λ) {P : ℕ} (hP : 1 ≤ P) (h_P : E) {M : ℝ} (hM : 0 ≤ M) :
    ∃ (Φ₁ Φ₂ : E → E) (u₀₁ u₀₂ : E),
      (∀ x y : E, dist (Φ₁ x) (Φ₁ y) = Λ * dist x y) ∧
      (∀ x y : E, dist (Φ₂ x) (Φ₂ y) = Λ * dist x y) ∧
      Φ₁^[P] u₀₁ = h_P ∧
      Φ₂^[P] u₀₂ = h_P ∧
      (∀ k : ℕ, Φ₁^[P + k] u₀₁ = h_P) ∧
      (∀ k : ℕ, 1 ≤ k → M < dist (Φ₂^[P + k] u₀₂) (Φ₁^[P + k] u₀₁)) ∧
      (Λ ≠ 1 → ∃ x₁Star x₂Star : E,
        Φ₁ x₁Star = x₁Star ∧ Φ₂ x₂Star = x₂Star ∧ M < dist x₂Star x₁Star) := by
  obtain ⟨e, he⟩ := exists_ne (0 : E)
  set v : E := ‖e‖⁻¹ • e
  have hv_norm : ‖v‖ = 1 := by
    rw [norm_smul, Real.norm_eq_abs, abs_of_pos (inv_pos.mpr (norm_pos_iff.mpr he)),
      inv_mul_cancel₀ (norm_ne_zero_iff.mpr he)]
  set R : ℝ := (M + 1) * max 1 |1 - Λ|
  have hR_pos : 0 < R := mul_pos (by linarith) (lt_of_lt_of_le zero_lt_one (le_max_left _ _))
  have hR_gt_M : M < R := by
    have h1 : 1 ≤ max 1 |1 - Λ| := le_max_left _ _
    nlinarith
  let Φ₁ : E → E := fun x => h_P + Λ • (x - h_P)
  let Φ₂ : E → E := fun x => h_P + Λ • (x - h_P) + R • v
  have hLip₁ : ∀ x y : E, dist (Φ₁ x) (Φ₁ y) = Λ * dist x y := by
    intro x y
    rw [dist_eq_norm, dist_eq_norm]
    have hsub : Φ₁ x - Φ₁ y = Λ • (x - y) := by
      dsimp only [Φ₁]; simp only [smul_sub]; abel
    rw [hsub, norm_smul, Real.norm_of_nonneg hΛ.le]
  have hLip₂ : ∀ x y : E, dist (Φ₂ x) (Φ₂ y) = Λ * dist x y := by
    intro x y
    rw [dist_eq_norm, dist_eq_norm]
    have hsub : Φ₂ x - Φ₂ y = Λ • (x - y) := by
      dsimp only [Φ₂]; simp only [smul_sub]; abel
    rw [hsub, norm_smul, Real.norm_of_nonneg hΛ.le]
  have hIter₁ : ∀ n : ℕ, Φ₁^[n] h_P = h_P := by
    intro n
    induction n with
    | zero => rfl
    | succ m ih => rw [Function.iterate_succ_apply', ih]; simp [Φ₁]
  have hIter₂ : ∀ (n : ℕ) (x : E),
      Φ₂^[n] x = h_P + (Λ ^ n) • (x - h_P) + (R * ∑ j ∈ Finset.range n, Λ ^ j) • v := by
    intro n x
    induction n with
    | zero => simp
    | succ m ih =>
      rw [Function.iterate_succ_apply', ih]
      dsimp only [Φ₂]
      have hsub :
          h_P + Λ ^ m • (x - h_P) + (R * ∑ j ∈ Finset.range m, Λ ^ j) • v - h_P =
            Λ ^ m • (x - h_P) + (R * ∑ j ∈ Finset.range m, Λ ^ j) • v := by
        abel
      rw [hsub, smul_add, smul_smul, smul_smul, ← pow_succ']
      have hsum :
          Λ * (R * ∑ j ∈ Finset.range m, Λ ^ j) + R =
            R * ∑ j ∈ Finset.range (m + 1), Λ ^ j := by
        rw [Finset.sum_range_succ', pow_zero]
        have hmul : ∑ j ∈ Finset.range m, Λ * Λ ^ j = ∑ j ∈ Finset.range m, Λ ^ (j + 1) := by
          refine Finset.sum_congr rfl fun j _ => ?_
          rw [pow_succ']
        rw [← Finset.mul_sum] at hmul
        calc
          Λ * (R * ∑ j ∈ Finset.range m, Λ ^ j) + R
            = R * (Λ * ∑ j ∈ Finset.range m, Λ ^ j + 1) := by ring
          _ = R * (∑ j ∈ Finset.range m, Λ ^ (j + 1) + 1) := by rw [hmul]
      rw [← hsum, add_smul]
      abel
  set S_P : ℝ := ∑ j ∈ Finset.range P, Λ ^ j
  set u₀₂ : E := h_P - (R * Λ⁻¹ ^ P * S_P) • v
  have hterm₂ : Φ₂^[P] u₀₂ = h_P := by
    rw [hIter₂ P u₀₂]
    have hdiff : u₀₂ - h_P = -((R * Λ⁻¹ ^ P * S_P) • v) := by
      dsimp only [u₀₂]; abel
    rw [hdiff, smul_neg, smul_smul]
    have hcancel : Λ ^ P * (R * Λ⁻¹ ^ P * S_P) = R * S_P := by
      have hpow : Λ ^ P * Λ⁻¹ ^ P = 1 := by
        rw [← mul_pow, mul_inv_cancel₀ hΛ.ne', one_pow]
      calc
        Λ ^ P * (R * Λ⁻¹ ^ P * S_P) = (Λ ^ P * Λ⁻¹ ^ P) * (R * S_P) := by ring
        _ = R * S_P := by rw [hpow, one_mul]
    rw [hcancel]
    abel
  refine ⟨Φ₁, Φ₂, h_P, u₀₂, hLip₁, hLip₂, hIter₁ P, hterm₂, ?_, ?_, ?_⟩
  · intro k
    exact hIter₁ (P + k)
  · intro k hk
    have hsplit : Φ₂^[P + k] u₀₂ = Φ₂^[k] (Φ₂^[P] u₀₂) := by
      rw [Nat.add_comm, Function.iterate_add_apply]
    rw [hIter₁ (P + k), hsplit, hterm₂, hIter₂ k h_P]
    rw [sub_self, smul_zero, add_zero, dist_eq_norm, add_sub_cancel_left,
      norm_smul, hv_norm, mul_one, Real.norm_of_nonneg]
    · have hsum_ge_one : 1 ≤ ∑ j ∈ Finset.range k, Λ ^ j := by
        obtain ⟨m, rfl⟩ := Nat.exists_eq_succ_of_ne_zero (by omega : k ≠ 0)
        rw [Finset.sum_range_succ', pow_zero]
        have hnn : 0 ≤ ∑ j ∈ Finset.range m, Λ ^ (j + 1) :=
          Finset.sum_nonneg fun j _ => pow_nonneg hΛ.le _
        linarith
      nlinarith
    · exact mul_nonneg hR_pos.le (Finset.sum_nonneg fun j _ => pow_nonneg hΛ.le _)
  · intro hΛne
    have h1mΛ : 1 - Λ ≠ 0 := sub_ne_zero.mpr hΛne.symm
    refine ⟨h_P, h_P + (R / (1 - Λ)) • v, by simp [Φ₁], ?_, ?_⟩
    · dsimp only [Φ₂]
      rw [add_sub_cancel_left, smul_smul, add_assoc, ← add_smul]
      congr 2
      field_simp [h1mΛ]
      ring
    · rw [dist_eq_norm, add_sub_cancel_left, norm_smul, hv_norm, mul_one, Real.norm_eq_abs,
        abs_div, abs_of_pos hR_pos]
      have hmax : |1 - Λ| ≤ max 1 |1 - Λ| := le_max_right _ _
      have habs_pos : 0 < |1 - Λ| := abs_pos.mpr h1mΛ
      rw [lt_div_iff₀ habs_pos]
      have hM1 : 0 < M + 1 := by linarith
      calc
        M * |1 - Λ| < (M + 1) * |1 - Λ| := mul_lt_mul_of_pos_right (by linarith) habs_pos
        _ ≤ (M + 1) * max 1 |1 - Λ| := mul_le_mul_of_nonneg_left hmax hM1.le

/-- **Terminal-Only Impossibility Even With Identical Initial AND Terminal States (`Theorem-Ref`
Thm B6(b2)).**
When `Λ ≥ 1` and `P ∤ k` (`P ≥ 2`), knowing **both** the initial state `u₀ = 0` AND the
terminal state `h_P = 0` still leaves depth-`(P + k)` extrapolation and the true fixed point
unboundedly underdetermined: planar rotations of order `P` about an arbitrarily far center
`c > 0` are `1`-Lipschitz (hence `Λ`-Lipschitz), satisfy `Φ^[0] 0 = Φ^[P] 0 = 0`, yet
diverge beyond any `M > 0` at depth `P + k`! -/
theorem terminalOnly_bounded_init_still_diverges_expansive
    {Λ : ℝ} (hΛ : 1 ≤ Λ) {P k : ℕ} (hP : 2 ≤ P) (hndiv : ¬ P ∣ k) {M : ℝ} (hM : 0 ≤ M) :
    ∃ (Φ₁ Φ₂ : ℂ → ℂ),
      (∀ x y : ℂ, dist (Φ₁ x) (Φ₁ y) ≤ Λ * dist x y) ∧
      (∀ x y : ℂ, dist (Φ₂ x) (Φ₂ y) ≤ Λ * dist x y) ∧
      Φ₁^[0] 0 = Φ₂^[0] 0 ∧
      Φ₁^[P] 0 = 0 ∧
      Φ₂^[P] 0 = 0 ∧
      M < dist (Φ₂^[P + k] 0) (Φ₁^[P + k] 0) ∧
      (∃ c : ℂ, Φ₂ c = c ∧ Φ₁ 0 = 0 ∧ M < dist c 0) := by
  have hP_pos : (0 : ℝ) < P := Nat.cast_pos.mpr (by omega)
  set ζ : ℂ := Complex.exp ((2 * Real.pi / (P : ℝ) : ℝ) * Complex.I)
  have hζ_norm : ‖ζ‖ = 1 := Complex.norm_exp_ofReal_mul_I _
  have hζP : ζ ^ P = 1 := by
    rw [← Complex.exp_nat_mul]
    have harg : (P : ℂ) * ((2 * Real.pi / (P : ℝ) : ℝ) * Complex.I) = 2 * Real.pi * Complex.I := by
      have hPc : (P : ℂ) ≠ 0 := Nat.cast_ne_zero.mpr (by omega)
      push_cast
      field_simp [hPc]
    rw [harg, Complex.exp_two_pi_mul_I]
  have hζk_ne : ζ ^ k ≠ 1 := by
    intro heq
    rw [← Complex.exp_nat_mul, Complex.exp_eq_one_iff] at heq
    obtain ⟨n, hn⟩ := heq
    have h2pi_ne : (2 * Real.pi * Complex.I : ℂ) ≠ 0 := by
      simp [Real.pi_ne_zero, Complex.I_ne_zero]
    have hPc : (P : ℂ) ≠ 0 := Nat.cast_ne_zero.mpr (by omega)
    have hdiv : ((k : ℂ) / (P : ℂ)) = (n : ℂ) := by
      have hmul : ((k : ℂ) / (P : ℂ)) * (2 * Real.pi * Complex.I) =
          (n : ℂ) * (2 * Real.pi * Complex.I) := by
        rw [← hn]
        push_cast
        ring
      exact mul_right_cancel₀ h2pi_ne hmul
    have hk_eq : (k : ℂ) = (n : ℂ) * (P : ℂ) := (div_eq_iff hPc).mp hdiv
    have hk_int : (k : ℤ) = n * (P : ℤ) := by exact_mod_cast hk_eq
    have hn_nonneg : 0 ≤ n := by
      have hP_int : (0 : ℤ) < P := by exact_mod_cast (show 0 < P by omega)
      nlinarith [Int.natCast_nonneg k]
    obtain ⟨m, rfl⟩ := Int.eq_ofNat_of_zero_le hn_nonneg
    have hnat : k = m * P := by exact_mod_cast hk_int
    exact hndiv ⟨m, by linarith⟩
  have hdiff_pos : 0 < ‖1 - ζ ^ k‖ := norm_pos_iff.mpr (sub_ne_zero.mpr hζk_ne.symm)
  set cR : ℝ := (M + 1) / ‖1 - ζ ^ k‖ + (M + 1)
  have hcR_pos : 0 < cR := by positivity
  set c : ℂ := (cR : ℂ)
  let Φ₁ : ℂ → ℂ := id
  let Φ₂ : ℂ → ℂ := fun z => c + ζ * (z - c)
  have hLip₁ : ∀ x y : ℂ, dist (Φ₁ x) (Φ₁ y) ≤ Λ * dist x y := by
    intro x y
    simpa [Φ₁] using mul_le_mul_of_nonneg_right hΛ dist_nonneg
  have hLip₂ : ∀ x y : ℂ, dist (Φ₂ x) (Φ₂ y) ≤ Λ * dist x y := by
    intro x y
    rw [dist_eq_norm, dist_eq_norm]
    have hsub : Φ₂ x - Φ₂ y = ζ * (x - y) := by dsimp only [Φ₂]; ring
    rw [hsub, norm_mul, hζ_norm, one_mul]
    nlinarith [norm_nonneg (x - y)]
  have hIter₂ : ∀ n : ℕ, Φ₂^[n] 0 = c * (1 - ζ ^ n) := by
    intro n
    induction n with
    | zero => simp
    | succ m ih =>
      rw [Function.iterate_succ_apply', ih]
      dsimp only [Φ₂]
      rw [pow_succ']
      ring
  have hΦ₁_iter : ∀ n : ℕ, Φ₁^[n] 0 = 0 := by
    intro n; induction n with
    | zero => rfl
    | succ m ih => rw [Function.iterate_succ_apply', ih]; rfl
  refine ⟨Φ₁, Φ₂, hLip₁, hLip₂, rfl, hΦ₁_iter P, ?_, ?_, ?_⟩
  · rw [hIter₂ P, hζP, sub_self, mul_zero]
  · rw [hΦ₁_iter (P + k), hIter₂ (P + k), pow_add, hζP, one_mul,
      dist_eq_norm, sub_zero, norm_mul, Complex.norm_real, Real.norm_of_nonneg hcR_pos.le]
    have hmul : cR * ‖1 - ζ ^ k‖ = (M + 1) + (M + 1) * ‖1 - ζ ^ k‖ := by
      dsimp only [cR]
      field_simp [hdiff_pos.ne']
    rw [hmul]
    have hpos : 0 < (M + 1) * ‖1 - ζ ^ k‖ := mul_pos (by linarith) hdiff_pos
    linarith
  · refine ⟨c, by simp [Φ₂], rfl, ?_⟩
    rw [dist_eq_norm, sub_zero, Complex.norm_real, Real.norm_of_nonneg hcR_pos.le]
    have h1 : 0 < (M + 1) / ‖1 - ζ ^ k‖ := div_pos (by linarith) hdiff_pos
    dsimp only [cR]
    linarith

/-! ### 2. scaled-norm-Sphere `Refutation-Case` Witnesses -/

/-- **Refutation-Case Witness A1 (Maximal Sphere-Diameter Error at Depths
`4, 6, 8, ...`).**
On the scaled-norm sphere `S_d` (`d ≥ 1`), the post-norm block `F(u) = (-2) • u` satisfies
`Π(u + F(u)) = -u`. For target `t = -u₀`, depth-3 terminal loss is **identically zero**, yet
at every even depth `2 m` (including `P_eval ∈ {4, 6, 8}`), the error equals the sphere
diameter `2 √d` (the largest error any point on `S_d` can have; equals `4` for `d = 4`). -/
theorem counterexample_R3_terminal_only_sphere_maximal_diameter {d : ℕ} (hd : 0 < d)
    {u₀ : EuclideanSpace ℝ (Fin d)} (hu₀ : ‖u₀‖ = Real.sqrt d) :
    let F : EuclideanSpace ℝ (Fin d) → EuclideanSpace ℝ (Fin d) := fun u => (-2 : ℝ) • u
    let t : EuclideanSpace ℝ (Fin d) := -u₀
    (postNormStep d F)^[3] u₀ = t ∧
    (∀ m : ℕ, ‖(postNormStep d F)^[2 * m] u₀ - t‖ = 2 * Real.sqrt d) ∧
    (∀ u : EuclideanSpace ℝ (Fin d), ‖u‖ = Real.sqrt d → ‖u - t‖ ≤ 2 * Real.sqrt d) := by
  dsimp only
  set F : EuclideanSpace ℝ (Fin d) → EuclideanSpace ℝ (Fin d) := fun u => (-2 : ℝ) • u
  have hstep : ∀ u : EuclideanSpace ℝ (Fin d), ‖u‖ = Real.sqrt d → postNormStep d F u = -u := by
    intro u hu
    exact postNorm_antipodal_of_lt_neg_one hd F u hu (by norm_num : (-2 : ℝ) < -1) rfl
  have hiter : ∀ n : ℕ, (postNormStep d F)^[n] u₀ = ((-1 : ℝ) ^ n) • u₀ := by
    intro n
    induction n with
    | zero => simp
    | succ k ih =>
      rw [Function.iterate_succ_apply', ih]
      have hnorm : ‖((-1 : ℝ) ^ k) • u₀‖ = Real.sqrt d := by
        rw [norm_smul, Real.norm_eq_abs, abs_pow, abs_neg, abs_one, one_pow, one_mul, hu₀]
      rw [hstep _ hnorm, pow_succ', neg_one_mul, neg_smul]
  refine ⟨?_, ?_, ?_⟩
  · rw [hiter 3]
    norm_num
  · intro m
    rw [hiter (2 * m), pow_mul, neg_one_sq, one_pow, one_smul, sub_neg_eq_add,
      ← two_smul ℝ u₀, norm_smul, Real.norm_of_nonneg (by norm_num), hu₀]
  · intro u hu
    calc
      ‖u - (-u₀)‖ = ‖u + u₀‖ := by rw [sub_neg_eq_add]
      _ ≤ ‖u‖ + ‖u₀‖ := norm_add_le u u₀
      _ = 2 * Real.sqrt d := by rw [hu, hu₀]; ring

/-- **Theorem-Ref Proposition A4.2 (Continuous 1-Parameter Affine Post-Norm Family Attaining Every
Angular Error `ε ∈ (0, π/2)`).**
On `ℝ^2` with target `t = (0, √2)` and start `u₀ = Π(-t₀, 1)` (`t₀ > 0`), the linear residual
block `F_a(u) = ((a - 1) u₀ + s(a) u₁, 0)` with `s(a) = t₀ a^P / (∑_{j < P} a^j)` satisfies:
1. **Exact zero terminal loss** at depth `P` for every `a > 0`: `u_P = t`,
2. Exact gnomonic tangent ratio `u_{P+k}(0) / u_{P+k}(1) = t₀ a^P (∑_{j < k} a^j) / (∑_{j < P} a^j)`,
3. For **every** prescribed angular error `ε ∈ (0, π/2)`, there exists `a > 0` attaining
   `arctan(u_{P+k}(0) / u_{P+k}(1)) = ε`! -/
theorem counterexample_R3_terminal_only_affine_any_angle
    {P k : ℕ} (hP : 1 ≤ P) (hk : 1 ≤ k) {t₀ : ℝ} (ht₀ : 0 < t₀) :
    let u₀ : EuclideanSpace ℝ (Fin 2) := rmsProj 2 (WithLp.toLp 2 ![-t₀, 1])
    let target : EuclideanSpace ℝ (Fin 2) := WithLp.toLp 2 ![0, Real.sqrt 2]
    let sFn : ℝ → ℝ := fun a => t₀ * a ^ P / ∑ j ∈ Finset.range P, a ^ j
    let F : ℝ → EuclideanSpace ℝ (Fin 2) → EuclideanSpace ℝ (Fin 2) :=
      fun a u => WithLp.toLp 2 ![(a - 1) * u 0 + sFn a * u 1, 0]
    (∀ a : ℝ, 0 < a → (postNormStep 2 (F a))^[P] u₀ = target) ∧
    (∀ ε : ℝ, 0 < ε → ε < Real.pi / 2 →
      ∃ a : ℝ, 0 < a ∧
        (postNormStep 2 (F a))^[P] u₀ = target ∧
        0 < ((postNormStep 2 (F a))^[P + k] u₀) 1 ∧
        Real.arctan (((postNormStep 2 (F a))^[P + k] u₀) 0 /
          ((postNormStep 2 (F a))^[P + k] u₀) 1) = ε) := by
  dsimp only
  set u₀ : EuclideanSpace ℝ (Fin 2) := rmsProj 2 (WithLp.toLp 2 ![-t₀, 1])
  set target : EuclideanSpace ℝ (Fin 2) := WithLp.toLp 2 ![0, Real.sqrt 2]
  set sFn : ℝ → ℝ := fun a => t₀ * a ^ P / ∑ j ∈ Finset.range P, a ^ j
  set F : ℝ → EuclideanSpace ℝ (Fin 2) → EuclideanSpace ℝ (Fin 2) :=
    fun a u => WithLp.toLp 2 ![(a - 1) * u 0 + sFn a * u 1, 0]
  have hgeom_pos : ∀ (n : ℕ) (a : ℝ), 1 ≤ n → 0 ≤ a → 0 < ∑ j ∈ Finset.range n, a ^ j := by
    intro n a hn ha
    obtain ⟨m, rfl⟩ := Nat.exists_eq_succ_of_ne_zero (by omega : n ≠ 0)
    rw [Finset.sum_range_succ', pow_zero]
    have hnn : 0 ≤ ∑ j ∈ Finset.range m, a ^ (j + 1) :=
      Finset.sum_nonneg fun j _ => pow_nonneg ha _
    linarith
  have hu₀_y : 0 < u₀ 1 := by
    have hne : (WithLp.toLp 2 ![-t₀, 1] : EuclideanSpace ℝ (Fin 2)) ≠ 0 := by
      intro h0
      have := congrArg (fun v : EuclideanSpace ℝ (Fin 2) => v 1) h0
      simp at this
    have hscale : 0 < Real.sqrt 2 / ‖(WithLp.toLp 2 ![-t₀, 1] : EuclideanSpace ℝ (Fin 2))‖ :=
      div_pos (Real.sqrt_pos.mpr (by norm_num)) (norm_pos_iff.mpr hne)
    simpa [u₀, rmsProj] using hscale
  have hu₀_ratio : u₀ 0 / u₀ 1 = -t₀ := by
    have hne : (WithLp.toLp 2 ![-t₀, 1] : EuclideanSpace ℝ (Fin 2)) ≠ 0 := by
      intro h0
      have := congrArg (fun v : EuclideanSpace ℝ (Fin 2) => v 1) h0
      simp at this
    set lam : ℝ := Real.sqrt 2 / ‖(WithLp.toLp 2 ![-t₀, 1] : EuclideanSpace ℝ (Fin 2))‖
    have hlam : lam ≠ 0 :=
      (div_pos (Real.sqrt_pos.mpr (by norm_num)) (norm_pos_iff.mpr hne)).ne'
    have h0 : u₀ 0 = lam * (-t₀) := by simp [u₀, rmsProj, lam]
    have h1 : u₀ 1 = lam * 1 := by simp [u₀, rmsProj, lam]
    rw [h0, h1, mul_one, mul_div_cancel_left₀ _ hlam]
  have hstep_ratio : ∀ (a : ℝ) (u : EuclideanSpace ℝ (Fin 2)), 0 < u 1 →
      0 < (postNormStep 2 (F a) u) 1 ∧
      (postNormStep 2 (F a) u) 0 / (postNormStep 2 (F a) u) 1 = a * (u 0 / u 1) + sFn a := by
    intro a u hu1
    have hne : u + F a u ≠ 0 := by
      intro h0
      have := congrArg (fun v : EuclideanSpace ℝ (Fin 2) => v 1) h0
      simp [F] at this
      linarith
    set lam : ℝ := Real.sqrt 2 / ‖u + F a u‖
    have hlam_pos : 0 < lam :=
      div_pos (Real.sqrt_pos.mpr (by norm_num)) (norm_pos_iff.mpr hne)
    have hy1 : (postNormStep 2 (F a) u) 1 = lam * u 1 := by
      simp [postNormStep, rmsProj, F, lam]
    have hy0 : (postNormStep 2 (F a) u) 0 = lam * (a * u 0 + sFn a * u 1) := by
      have hy0' : (postNormStep 2 (F a) u) 0 =
          lam * (u 0 + ((a - 1) * u 0 + sFn a * u 1)) := by
        simp [postNormStep, rmsProj, F, lam]
        ring
      rw [hy0']
      ring
    refine ⟨by rw [hy1]; exact mul_pos hlam_pos hu1, ?_⟩
    rw [hy0, hy1]
    field_simp [hlam_pos.ne', hu1.ne']
  have hiter_ratio : ∀ (a : ℝ) (n : ℕ),
      0 < ((postNormStep 2 (F a))^[n] u₀) 1 ∧
      ((postNormStep 2 (F a))^[n] u₀) 0 / ((postNormStep 2 (F a))^[n] u₀) 1 =
        -t₀ * a ^ n + sFn a * ∑ j ∈ Finset.range n, a ^ j := by
    intro a n
    induction n with
    | zero => simpa using ⟨hu₀_y, hu₀_ratio⟩
    | succ m ih =>
      rw [Function.iterate_succ_apply']
      obtain ⟨hy, hr⟩ := hstep_ratio a ((postNormStep 2 (F a))^[m] u₀) ih.1
      refine ⟨hy, ?_⟩
      rw [hr, ih.2, Finset.sum_range_succ', pow_zero]
      have hmul : ∑ j ∈ Finset.range m, a * a ^ j = ∑ j ∈ Finset.range m, a ^ (j + 1) := by
        refine Finset.sum_congr rfl fun j _ => ?_
        rw [pow_succ']
      rw [← Finset.mul_sum] at hmul
      calc
        a * (-t₀ * a ^ m + sFn a * ∑ j ∈ Finset.range m, a ^ j) + sFn a
          = -t₀ * (a * a ^ m) + sFn a * (a * ∑ j ∈ Finset.range m, a ^ j + 1) := by ring
        _ = -t₀ * a ^ (m + 1) + sFn a * (∑ j ∈ Finset.range m, a ^ (j + 1) + 1) := by
            rw [← pow_succ', hmul]
  have hterm : ∀ a : ℝ, 0 < a → (postNormStep 2 (F a))^[P] u₀ = target := by
    intro a ha
    have hsumP_pos : 0 < ∑ j ∈ Finset.range P, a ^ j := hgeom_pos P a hP ha.le
    obtain ⟨hyP, hrP⟩ := hiter_ratio a P
    have hzero : ((postNormStep 2 (F a))^[P] u₀) 0 = 0 := by
      have hr0 : ((postNormStep 2 (F a))^[P] u₀) 0 / ((postNormStep 2 (F a))^[P] u₀) 1 = 0 := by
        rw [hrP]
        dsimp only [sFn]
        rw [div_mul_cancel₀ _ hsumP_pos.ne']
        ring
      exact (div_eq_zero_iff.mp hr0).resolve_right hyP.ne'
    have hnormP : ‖(postNormStep 2 (F a))^[P] u₀‖ = Real.sqrt 2 := by
      obtain ⟨m, rfl⟩ := Nat.exists_eq_succ_of_ne_zero (by omega : P ≠ 0)
      rw [Function.iterate_succ_apply']
      apply rmsProj_norm
      intro h0
      have hym := (hiter_ratio a m).1
      have := congrArg (fun v : EuclideanSpace ℝ (Fin 2) => v 1) h0
      simp [F] at this
      linarith
    have hyP_val : ((postNormStep 2 (F a))^[P] u₀) 1 = Real.sqrt 2 := by
      have hsq : ((postNormStep 2 (F a))^[P] u₀) 0 ^ 2 +
          ((postNormStep 2 (F a))^[P] u₀) 1 ^ 2 = 2 := by
        have h1 : ‖(postNormStep 2 (F a))^[P] u₀‖ ^ 2 = (Real.sqrt 2) ^ 2 := by rw [hnormP]
        rw [Real.sq_sqrt (by norm_num), EuclideanSpace.norm_sq_eq] at h1
        simpa [Fin.sum_univ_two, Real.norm_eq_abs, sq_abs] using h1
      rw [hzero, zero_pow (by norm_num), zero_add] at hsq
      have hsq2 : ((postNormStep 2 (F a))^[P] u₀) 1 ^ 2 = (Real.sqrt 2) ^ 2 := by
        rw [Real.sq_sqrt (by norm_num)]; exact hsq
      nlinarith [Real.sqrt_nonneg 2]
    ext i
    fin_cases i
    · simpa [target] using hzero
    · simpa [target] using hyP_val
  refine ⟨hterm, ?_⟩
  intro ε hε0 hεpi
  -- Exact tangent formula at depth `P + k` starting from `u_P = target` (`ratio = 0`):
  have hτ_val : ∀ a : ℝ, 0 < a →
      ((postNormStep 2 (F a))^[P + k] u₀) 0 / ((postNormStep 2 (F a))^[P + k] u₀) 1 =
        sFn a * ∑ j ∈ Finset.range k, a ^ j := by
    intro a ha
    have hstep_from_target : ∀ n : ℕ,
        0 < ((postNormStep 2 (F a))^[n] target) 1 ∧
        ((postNormStep 2 (F a))^[n] target) 0 / ((postNormStep 2 (F a))^[n] target) 1 =
          sFn a * ∑ j ∈ Finset.range n, a ^ j := by
      intro n
      induction n with
      | zero =>
        simp [target, Real.sqrt_pos.mpr (by norm_num : (0 : ℝ) < 2)]
      | succ m ih =>
        rw [Function.iterate_succ_apply']
        obtain ⟨hy, hr⟩ := hstep_ratio a _ ih.1
        refine ⟨hy, ?_⟩
        rw [hr, ih.2, Finset.sum_range_succ', pow_zero]
        have hmul : ∑ j ∈ Finset.range m, a * a ^ j = ∑ j ∈ Finset.range m, a ^ (j + 1) := by
          refine Finset.sum_congr rfl fun j _ => ?_
          rw [pow_succ']
        rw [← Finset.mul_sum] at hmul
        calc
          a * (sFn a * ∑ j ∈ Finset.range m, a ^ j) + sFn a
            = sFn a * (a * ∑ j ∈ Finset.range m, a ^ j + 1) := by ring
          _ = sFn a * (∑ j ∈ Finset.range m, a ^ (j + 1) + 1) := by rw [hmul]
    rw [Nat.add_comm, Function.iterate_add_apply, hterm a ha]
    exact (hstep_from_target k).2
  -- Define continuous τ(a) on `[0, ∞)` and apply IVT to hit `tan ε > 0`!
  let τ : ℝ → ℝ := fun a =>
    (t₀ * a ^ P * ∑ j ∈ Finset.range k, a ^ j) / ∑ j ∈ Finset.range P, a ^ j
  have hτ_cont : ContinuousOn τ (Set.Ici 0) := by
    have hnum : Continuous fun a : ℝ => t₀ * a ^ P * ∑ j ∈ Finset.range k, a ^ j := by
      fun_prop
    have hden : Continuous fun a : ℝ => ∑ j ∈ Finset.range P, a ^ j := by
      fun_prop
    exact hnum.continuousOn.div hden.continuousOn (fun a ha => (hgeom_pos P a hP ha).ne')
  have htan_pos : 0 < Real.tan ε := Real.tan_pos_of_pos_of_lt_pi_div_two hε0 hεpi
  set B : ℝ := max 1 ((P : ℝ) * Real.tan ε / t₀)
  have hB_ge1 : 1 ≤ B := le_max_left _ _
  have hB_nonneg : 0 ≤ B := by linarith
  have hτ0 : τ 0 = 0 := by
    dsimp only [τ]
    rw [zero_pow (by omega : P ≠ 0), mul_zero, zero_mul, zero_div]
  have hτB : Real.tan ε ≤ τ B := by
    dsimp only [τ]
    have hsumP_pos : 0 < ∑ j ∈ Finset.range P, B ^ j := hgeom_pos P B hP hB_nonneg
    have hsumP_le : ∑ j ∈ Finset.range P, B ^ j ≤ (P : ℝ) * B ^ (P - 1) := by
      calc
        ∑ j ∈ Finset.range P, B ^ j ≤ ∑ _j ∈ Finset.range P, B ^ (P - 1) := by
          refine Finset.sum_le_sum fun j hj => ?_
          rw [Finset.mem_range] at hj
          exact pow_le_pow_right₀ hB_ge1 (by omega)
        _ = (P : ℝ) * B ^ (P - 1) := by simp
    have hsumk_ge : 1 ≤ ∑ j ∈ Finset.range k, B ^ j := by
      obtain ⟨m, rfl⟩ := Nat.exists_eq_succ_of_ne_zero (by omega : k ≠ 0)
      rw [Finset.sum_range_succ', pow_zero]
      have hnn : 0 ≤ ∑ j ∈ Finset.range m, B ^ (j + 1) :=
        Finset.sum_nonneg fun j _ => pow_nonneg hB_nonneg _
      linarith
    have hB_ge_rhs : (P : ℝ) * Real.tan ε / t₀ ≤ B := le_max_right _ _
    have hPB : (P : ℝ) * Real.tan ε ≤ t₀ * B := by
      have hdiv := (div_le_iff₀ ht₀).mp hB_ge_rhs
      linarith
    have hpowP : B ^ P = B * B ^ (P - 1) := by
      conv_lhs => rw [show P = (P - 1) + 1 by omega, pow_succ']
    rw [le_div_iff₀ hsumP_pos]
    calc
      Real.tan ε * ∑ j ∈ Finset.range P, B ^ j
        ≤ Real.tan ε * ((P : ℝ) * B ^ (P - 1)) := mul_le_mul_of_nonneg_left hsumP_le htan_pos.le
      _ = ((P : ℝ) * Real.tan ε) * B ^ (P - 1) := by ring
      _ ≤ (t₀ * B) * B ^ (P - 1) := mul_le_mul_of_nonneg_right hPB (pow_nonneg hB_nonneg _)
      _ = t₀ * B ^ P * 1 := by rw [hpowP]; ring
      _ ≤ t₀ * B ^ P * ∑ j ∈ Finset.range k, B ^ j :=
          mul_le_mul_of_nonneg_left hsumk_ge (by positivity)
  have hmem : Real.tan ε ∈ Set.Icc (τ 0) (τ B) := ⟨by rw [hτ0]; exact htan_pos.le, hτB⟩
  have hIcc_sub : Set.Icc (0 : ℝ) B ⊆ Set.Ici 0 := fun x hx => hx.1
  obtain ⟨a, ha_mem, ha_eq⟩ := intermediate_value_Icc hB_nonneg (hτ_cont.mono hIcc_sub) hmem
  have ha_pos : 0 < a := by
    by_contra hle
    have ha0 : a = 0 := le_antisymm (not_lt.mp hle) ha_mem.1
    rw [ha0, hτ0] at ha_eq
    linarith
  refine ⟨a, ha_pos, hterm a ha_pos, (hiter_ratio a (P + k)).1, ?_⟩
  rw [hτ_val a ha_pos]
  have hEq : sFn a * ∑ j ∈ Finset.range k, a ^ j = τ a := by
    dsimp only [sFn, τ]; ring
  rw [hEq, ha_eq, Real.arctan_tan (by linarith) hεpi]

/-- **Refutation-Case Part B / `Theorem-Ref` Proposition A4.4 (Two Consecutive
Depths Force a Fixed Point, NOT Stability).**
1. Zero loss at two consecutive depths `P - 1` and `P` forces `t` to be a fixed point and
   all later iterates on that trajectory to stay at `t`.
2. Yet this does **not** imply Lyapunov stability: on `ℂ ≅ ℝ^2` (scaled-norm sphere `|z| = √2`),
   the exact post-norm complex-squaring map `Φ(z) = Π(z² / √2)` (residual `F(z) = z²/√2 - z`)
   achieves zero loss at BOTH depths `2` and `3` from `u₀ = i √2` (`u₀ = i√2 → -√2 → √2 → √2`),
   yet amplifies every angular perturbation `ε` as `2^l ε` (`‖u_l(ε) - √2‖ = 2√2 |sin(2^{l-1} ε)|`),
   so arbitrarily small perturbations `ε = π / 2^l` escape to the antipode at maximal distance `2√2`! -/
theorem counterexample_R3_two_consecutive_depths_not_stable :
    (∀ {X : Type*} (Φ : X → X) (u₀ t : X) (P : ℕ), 1 ≤ P →
      Φ^[P - 1] u₀ = t → Φ^[P] u₀ = t →
      Φ t = t ∧ ∀ l : ℕ, P - 1 ≤ l → Φ^[l] u₀ = t) ∧
    (let Φ : ℂ → ℂ := fun z => ((Real.sqrt 2 / ‖z ^ 2 / Real.sqrt 2‖ : ℝ) : ℂ) * (z ^ 2 / Real.sqrt 2)
     let uStar : ℂ := (Real.sqrt 2 : ℂ)
     let u₀ : ℂ := Complex.I * uStar
     Φ^[2] u₀ = uStar ∧
     Φ^[3] u₀ = uStar ∧
     (∀ (ε : ℝ) (l : ℕ),
       Φ^[l] (uStar * Complex.exp ((Real.pi / 2 + ε : ℝ) * Complex.I)) =
         uStar * Complex.exp (((2 : ℝ) ^ l * (Real.pi / 2 + ε) : ℝ) * Complex.I)) ∧
     (∀ (ε : ℝ) (l : ℕ), 2 ≤ l →
       ‖Φ^[l] (uStar * Complex.exp ((Real.pi / 2 + ε : ℝ) * Complex.I)) - uStar‖ =
         2 * Real.sqrt 2 * |Real.sin ((2 : ℝ) ^ (l - 1) * ε)|) ∧
     (∀ (δ : ℝ), 0 < δ → ∃ ε : ℝ, 0 < ε ∧ ε < δ ∧ ∃ l : ℕ,
       ‖Φ^[l] (uStar * Complex.exp ((Real.pi / 2 + ε : ℝ) * Complex.I)) - uStar‖ =
         2 * Real.sqrt 2)) := by
  constructor
  · intro X Φ u₀ t P hP h1 h2
    have hfix : Φ t = t := by
      have hP_eq : P = (P - 1) + 1 := by omega
      rw [hP_eq, Function.iterate_succ_apply', h1] at h2
      exact h2
    refine ⟨hfix, ?_⟩
    intro l hl
    obtain ⟨m, rfl⟩ := Nat.exists_eq_add_of_le hl
    rw [Nat.add_comm, Function.iterate_add_apply, h1]
    clear hl
    induction m with
    | zero => rfl
    | succ k ih => rw [Function.iterate_succ_apply', ih, hfix]
  · dsimp only
    set Φ : ℂ → ℂ := fun z => ((Real.sqrt 2 / ‖z ^ 2 / Real.sqrt 2‖ : ℝ) : ℂ) * (z ^ 2 / Real.sqrt 2)
    set uStar : ℂ := (Real.sqrt 2 : ℂ)
    set u₀ : ℂ := Complex.I * uStar
    have hs2_pos : (0 : ℝ) < Real.sqrt 2 := Real.sqrt_pos.mpr (by norm_num)
    have hs2_ne : (Real.sqrt 2 : ℂ) ≠ 0 := Complex.ofReal_ne_zero.mpr hs2_pos.ne'
    have hΦ_circle : ∀ θ : ℝ,
        Φ (uStar * Complex.exp ((θ : ℝ) * Complex.I)) =
          uStar * Complex.exp (((2 * θ : ℝ) : ℂ) * Complex.I) := by
      intro θ
      dsimp only [Φ, uStar]
      have hsq : ((Real.sqrt 2 : ℂ) * Complex.exp ((θ : ℝ) * Complex.I)) ^ 2 / (Real.sqrt 2 : ℂ) =
          (Real.sqrt 2 : ℂ) * Complex.exp (((2 * θ : ℝ) : ℂ) * Complex.I) := by
        rw [mul_pow, ← Complex.exp_nat_mul]
        have hexp : ((2 : ℕ) : ℂ) * ((θ : ℂ) * Complex.I) = ((2 * θ : ℝ) : ℂ) * Complex.I := by
          push_cast; ring
        rw [hexp, sq, mul_assoc, mul_div_cancel_left₀ _ hs2_ne]
      rw [hsq, norm_mul, Complex.norm_real, Real.norm_of_nonneg hs2_pos.le,
        Complex.norm_exp_ofReal_mul_I, mul_one, div_self hs2_pos.ne']
      simp
    have hiter_circle : ∀ (θ : ℝ) (l : ℕ),
        Φ^[l] (uStar * Complex.exp ((θ : ℝ) * Complex.I)) =
          uStar * Complex.exp ((((2 : ℝ) ^ l * θ : ℝ) : ℂ) * Complex.I) := by
      intro θ l
      induction l with
      | zero => simp
      | succ n ih =>
        rw [Function.iterate_succ_apply', ih, hΦ_circle]
        congr 3
        push_cast
        ring
    have hu₀_eq : u₀ = uStar * Complex.exp (((Real.pi / 2 : ℝ) : ℂ) * Complex.I) := by
      dsimp only [u₀, uStar]
      rw [Complex.ofReal_div, Complex.ofReal_ofNat, Complex.exp_pi_div_two_mul_I, mul_comm]
    have hiter2 : Φ^[2] u₀ = uStar := by
      rw [hu₀_eq, hiter_circle]
      have harg : (((2 : ℝ) ^ 2 * (Real.pi / 2) : ℝ) : ℂ) * Complex.I =
          2 * Real.pi * Complex.I := by push_cast; ring
      rw [harg, Complex.exp_two_pi_mul_I, mul_one]
    have hiter3 : Φ^[3] u₀ = uStar := by
      rw [hu₀_eq, hiter_circle]
      have harg : (((2 : ℝ) ^ 3 * (Real.pi / 2) : ℝ) : ℂ) * Complex.I =
          (2 : ℤ) * (2 * Real.pi * Complex.I) := by push_cast; ring
      rw [harg, Complex.exp_int_mul_two_pi_mul_I, mul_one]
    have hchord_exp : ∀ φ : ℝ,
        ‖uStar * Complex.exp ((φ : ℂ) * Complex.I) - uStar‖ =
          2 * Real.sqrt 2 * |Real.sin (φ / 2)| := by
      intro φ
      have hfac : uStar * Complex.exp ((φ : ℂ) * Complex.I) - uStar =
          uStar * (Complex.exp ((φ : ℂ) * Complex.I) - 1) := by ring
      rw [hfac, norm_mul]
      have huStar_norm : ‖uStar‖ = Real.sqrt 2 := by
        dsimp only [uStar]
        rw [Complex.norm_real, Real.norm_of_nonneg hs2_pos.le]
      rw [huStar_norm]
      have hnorm_sub : ‖Complex.exp ((φ : ℂ) * Complex.I) - 1‖ = 2 * |Real.sin (φ / 2)| := by
        have hsq : ‖Complex.exp ((φ : ℂ) * Complex.I) - 1‖ ^ 2 = (2 * |Real.sin (φ / 2)|) ^ 2 := by
          rw [Complex.sq_norm, Complex.normSq_apply]
          simp only [Complex.sub_re, Complex.sub_im, Complex.one_re, Complex.one_im,
            Complex.exp_ofReal_mul_I_re, Complex.exp_ofReal_mul_I_im, sub_zero]
          have hcos2 : Real.cos φ = 1 - 2 * Real.sin (φ / 2) ^ 2 := by
            have := Real.cos_two_mul' (φ / 2)
            rw [show 2 * (φ / 2) = φ by ring] at this
            have hsc := Real.sin_sq_add_cos_sq (φ / 2)
            linarith
          have hsc2 := Real.sin_sq_add_cos_sq φ
          rw [mul_pow, sq_abs]
          nlinarith
        have h1 : 0 ≤ ‖Complex.exp ((φ : ℂ) * Complex.I) - 1‖ := norm_nonneg _
        have h2 : 0 ≤ 2 * |Real.sin (φ / 2)| := by positivity
        nlinarith
      rw [hnorm_sub]
      ring
    have hpert_norm : ∀ (ε : ℝ) (l : ℕ), 2 ≤ l →
        ‖Φ^[l] (uStar * Complex.exp ((Real.pi / 2 + ε : ℝ) * Complex.I)) - uStar‖ =
          2 * Real.sqrt 2 * |Real.sin ((2 : ℝ) ^ (l - 1) * ε)| := by
      intro ε l hl
      rw [hiter_circle]
      obtain ⟨m, rfl⟩ := Nat.exists_eq_add_of_le hl
      have hexp_shift :
          Complex.exp ((((2 : ℝ) ^ (2 + m) * (Real.pi / 2 + ε) : ℝ) : ℂ) * Complex.I) =
            Complex.exp ((((2 : ℝ) ^ (2 + m) * ε : ℝ) : ℂ) * Complex.I) := by
        have hsplit :
            ((((2 : ℝ) ^ (2 + m) * (Real.pi / 2 + ε) : ℝ) : ℂ) * Complex.I) =
              (((2 : ℝ) ^ (2 + m) * ε : ℝ) : ℂ) * Complex.I +
                (((2 ^ m : ℕ) : ℤ) : ℂ) * (2 * Real.pi * Complex.I) := by
          rw [pow_add]
          push_cast
          ring
        rw [hsplit, Complex.exp_add, Complex.exp_int_mul_two_pi_mul_I, mul_one]
      have hdiv : (2 : ℝ) ^ (2 + m) * ε / 2 = (2 : ℝ) ^ (2 + m - 1) * ε := by
        have hpow : (2 : ℝ) ^ (2 + m) = 2 * (2 : ℝ) ^ (2 + m - 1) := by
          conv_lhs => rw [show 2 + m = (2 + m - 1) + 1 by omega, pow_succ']
        rw [hpow]
        ring
      rw [hexp_shift, hchord_exp, hdiv]
    refine ⟨hiter2, hiter3, fun ε l => hiter_circle (Real.pi / 2 + ε) l, hpert_norm, ?_⟩
    intro δ hδ
    obtain ⟨m, hm⟩ := exists_nat_gt (Real.pi / δ)
    set l : ℕ := max 2 (m + 1)
    have hl2 : 2 ≤ l := le_max_left _ _
    set ε : ℝ := Real.pi / (2 : ℝ) ^ l
    have hpow_gt : (m : ℝ) < (2 : ℝ) ^ l := by
      have hlt_nat : m < 2 ^ l := lt_of_lt_of_le (by omega : m < l) Nat.lt_two_pow_self.le
      exact_mod_cast hlt_nat
    have hε_pos : 0 < ε := div_pos Real.pi_pos (by positivity)
    have hε_lt : ε < δ := by
      dsimp only [ε]
      rw [div_lt_iff₀ (by positivity : (0 : ℝ) < (2 : ℝ) ^ l)]
      have h1 : Real.pi < (m : ℝ) * δ := (div_lt_iff₀ hδ).mp hm
      have h2 : (m : ℝ) * δ < (2 : ℝ) ^ l * δ := mul_lt_mul_of_pos_right hpow_gt hδ
      linarith
    refine ⟨ε, hε_pos, hε_lt, l, ?_⟩
    rw [hpert_norm ε l hl2]
    have harg : (2 : ℝ) ^ (l - 1) * ε = Real.pi / 2 := by
      dsimp only [ε]
      have hpow : (2 : ℝ) ^ l = 2 * (2 : ℝ) ^ (l - 1) := by
        conv_lhs => rw [show l = (l - 1) + 1 by omega, pow_succ']
      rw [hpow]
      have hne : (2 : ℝ) ^ (l - 1) ≠ 0 := by positivity
      field_simp [hne]
    rw [harg, Real.sin_pi_div_two, abs_one, mul_one]

/-- **Theorem-Ref Proposition A5.2 (Lyapunov Decrease on All Visited Optimization Depths Does Not
Guarantee Extrapolation Stability).**
For the constant-step angle shift `θ_{l+1} = θ_l + 3/10` from `θ₀ = -1` with quadratic
potential `V(θ) = θ²`:
1. Every visited optimization step `l ∈ {0, 1, 2}` (`P_train = 3`) satisfies strict Lyapunov
   controutcome `V(θ_{l+1}) ≤ (49/100) * V(θ_l)`!
2. Yet at **every** extrapolation step `l ≥ 3`, `V` strictly **grows**:
   `V(θ_l) < V(θ_{l+1})` (with `V(θ_3) = 1/100` growing to `V(θ_7) = 121/100 > 1`)! -/
theorem counterexample_R3_visited_lyapunov_not_sufficient :
    let θ : ℕ → ℝ := fun l => -1 + (l : ℝ) * (3 / 10)
    let V : ℝ → ℝ := fun t => t ^ 2
    (∀ l : ℕ, l < 3 → V (θ (l + 1)) ≤ (49 / 100) * V (θ l)) ∧
    (∀ l : ℕ, 3 ≤ l → V (θ l) < V (θ (l + 1))) ∧
    (V (θ 3) = 1 / 100 ∧ V (θ 7) = 121 / 100) := by
  dsimp only
  refine ⟨?_, ?_, by norm_num, by norm_num⟩
  · intro l hl
    interval_cases l <;> norm_num
  · intro l hl
    have hl_r : (3 : ℝ) ≤ l := by exact_mod_cast hl
    have hpos : 0 < -1 + (l : ℝ) * (3 / 10) + (3 / 20) := by linarith
    push_cast
    nlinarith

end PureMathWave5.R3_Term
