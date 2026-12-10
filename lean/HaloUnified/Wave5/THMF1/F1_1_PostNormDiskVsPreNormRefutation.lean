import Mathlib.Analysis.InnerProductSpace.PiL2
import Mathlib.Analysis.SpecialFunctions.Gamma.Beta
import Mathlib.Topology.MetricSpace.Contracting
import Mathlib.Tactic

/-!
# F1.1 — Post-Norm Contraction Disk vs Pre-Norm Disk Refutation (`THM-F1`, `KILL-F1-prenorm-disk`)

Formalizes the exact post-norm and pre-norm iterated RMS-normalized residual block laws from
`THM-F1-contractivity-extrapolation-halting.md` (Part A §§3–4) and refutes the pre-norm disk /
geometric-rate conjecture (`KILL-F1-prenorm-disk`):

1. **Post-Norm Fixed Points (`postNorm_fixedPoint_iff`)**: On the RMS sphere `‖u‖ = √d`,
   `Π(u + F(u)) = u` iff `F(u) = c • u` for some `c > -1`.
2. **Post-Norm Contraction Disk (`postNorm_disk_iff`, `postNorm_disk_subset_halfplane`,
   `postNorm_contraction_unique_fixedPoint`, `postNorm_sphere3_exact_contraction`)**:
   - General complete-space Banach contraction theorem yielding a unique fixed point and exact
     geometric error bounds `q^P d(u₀, u*) ≤ (q^P / (1 - q)) d(u₀, Φ(u₀))`.
   - Exact nonlinear post-norm hemisphere dynamics on `S_3 ⊂ ℝ^3`: for any radial gain `c > -1`
     and tangent eigenvalue `μ = a + bi`, the gnomonic tangent error obeys the exact recursion
     `t(u_P) = ((1 + μ) / (1 + c))^P t(u₀)`, strictly contracting geometrically to the unique
     fixed point `u*` iff `‖1 + μ‖ < 1 + c`.
3. **Pre-Norm Projected-Euler Form, Gamma-Ratio Law, and Nested Disks**:
   - Exact projected-Euler decomposition (`preNorm_projected_euler`).
   - Exact complex Gamma-function ratio identity (`preNorm_gamma_ratio_law`):
     `∏_{l < P} (ρ_l + μ) / (ρ_l + c) = Γ(a + P) Γ(b) / (Γ(a) Γ(b + P))`.
   - Exact nested-disk finite-depth criterion (`preNorm_nested_disk_iff`, `preNorm_disk_nested`,
     `preNorm_disk_union_eq_halfplane`).
4. **Pre-Norm Disk Refutations (`KILL-F1-prenorm-disk`)**:
   - Algebraic `ρ₀ / (ρ₀ + P c)` vs geometric `(1 + c)⁻ᴾ` separation on the exact nonlinear
     pre-norm map (`kill_F1_prenorm_algebraic_not_geometric`).
   - Convergence outside the post-norm disk (`μ = -1 + 5/2 i, c = 1/2`,
     `kill_F1_prenorm_converges_outside_postNorm_disk`).
   - Strictly growing pre-norm step ratio `γ > 3/2 > 1` even with arbitrarily small branch
     Jacobian norm `η ∈ (0, 2)` where post-norm contracts (`kill_F1_prenorm_expands_with_small_jacobian`).
   - Massive finite-depth transient amplification (`> 1000×` at depth 8) strictly inside the
     asymptotic half-plane `Re μ < c` (`kill_F1_prenorm_finite_depth_amplification`).
-/

namespace Wave5THMF1.F1_1

open scoped RealInnerProductSpace BigOperators
open Filter Topology

/-! ### 1. Exact RMS-Normalized Post-Norm and Pre-Norm Loop Operators -/

/-- RMS projection onto the sphere `S_d = {u ∈ ℝ^d : ‖u‖ = √d}`: `Π(x) = (√d / ‖x‖) • x`. -/
noncomputable def rmsProj (d : ℕ) (x : EuclideanSpace ℝ (Fin d)) : EuclideanSpace ℝ (Fin d) :=
  (Real.sqrt d / ‖x‖) • x

/-- One step of a post-norm looped residual block: `u_{l+1} = Π(u_l + F(u_l))`. -/
noncomputable def postNormStep (d : ℕ)
    (F : EuclideanSpace ℝ (Fin d) → EuclideanSpace ℝ (Fin d))
    (u : EuclideanSpace ℝ (Fin d)) : EuclideanSpace ℝ (Fin d) :=
  rmsProj d (u + F u)

/-- One step of a pre-norm looped residual block: `x_{l+1} = x_l + f(Π(x_l))`. -/
noncomputable def preNormStep (d : ℕ)
    (f : EuclideanSpace ℝ (Fin d) → EuclideanSpace ℝ (Fin d))
    (x : EuclideanSpace ℝ (Fin d)) : EuclideanSpace ℝ (Fin d) :=
  x + f (rmsProj d x)

lemma rmsProj_norm {d : ℕ} {x : EuclideanSpace ℝ (Fin d)} (hx : x ≠ 0) :
    ‖rmsProj d x‖ = Real.sqrt d := by
  unfold rmsProj
  rw [norm_smul, Real.norm_eq_abs]
  have hnorm : 0 < ‖x‖ := norm_pos_iff.mpr hx
  have hsqrt : 0 ≤ Real.sqrt d := Real.sqrt_nonneg _
  rw [abs_of_nonneg (div_nonneg hsqrt hnorm.le), div_mul_cancel₀ _ hnorm.ne']

lemma rmsProj_smul_pos {d : ℕ} {α : ℝ} (hα : 0 < α) (x : EuclideanSpace ℝ (Fin d)) :
    rmsProj d (α • x) = rmsProj d x := by
  unfold rmsProj
  rw [norm_smul, Real.norm_eq_abs, abs_of_pos hα, smul_smul]
  congr 1
  field_simp [hα.ne']

lemma rmsProj_smul_neg {d : ℕ} {α : ℝ} (hα : α < 0) (x : EuclideanSpace ℝ (Fin d)) :
    rmsProj d (α • x) = -rmsProj d x := by
  unfold rmsProj
  rw [norm_smul, Real.norm_eq_abs, abs_of_neg hα, smul_smul, ← neg_smul]
  congr 1
  field_simp [hα.ne]

lemma rmsProj_self_of_norm {d : ℕ} {u : EuclideanSpace ℝ (Fin d)}
    (hd : 0 < d) (hu : ‖u‖ = Real.sqrt d) :
    rmsProj d u = u := by
  unfold rmsProj
  have hsqrt : (Real.sqrt d) ≠ 0 := by positivity
  rw [hu, div_self hsqrt, one_smul]

/-! ### 2. Post-Norm Fixed Points & Stability Disk (`THM-F1` Thm A2) -/

/-- **THM-F1 Theorem A2(a) (Post-Norm Fixed Points).**
On the RMS sphere `‖u‖ = √d` (`d ≥ 1`), assuming `u + F u ≠ 0`, `u` is a fixed point of the
post-norm block `Π(u + F u)` if and only if `F u = c • u` for some radial gain `c > -1`. -/
theorem postNorm_fixedPoint_iff {d : ℕ} (hd : 0 < d)
    (F : EuclideanSpace ℝ (Fin d) → EuclideanSpace ℝ (Fin d))
    (u : EuclideanSpace ℝ (Fin d)) (hu : ‖u‖ = Real.sqrt d)
    (hne : u + F u ≠ 0) :
    postNormStep d F u = u ↔ ∃ c : ℝ, -1 < c ∧ F u = c • u := by
  have hsqrt_pos : 0 < Real.sqrt d := Real.sqrt_pos.mpr (Nat.cast_pos.mpr hd)
  constructor
  · intro hfix
    unfold postNormStep rmsProj at hfix
    set r : ℝ := ‖u + F u‖ / Real.sqrt d with hr_def
    have hr_pos : 0 < r := div_pos (norm_pos_iff.mpr hne) hsqrt_pos
    refine ⟨r - 1, by linarith, ?_⟩
    have hscale : u + F u = r • u := by
      have h1 := congrArg (fun v => r • v) hfix
      rw [smul_smul] at h1
      have hmul : r * (Real.sqrt d / ‖u + F u‖) = 1 := by
        rw [hr_def]
        have hnorm : ‖u + F u‖ ≠ 0 := (norm_pos_iff.mpr hne).ne'
        field_simp [hsqrt_pos.ne', hnorm]
      rw [hmul, one_smul] at h1
      exact h1
    rw [sub_smul, one_smul]
    exact eq_sub_of_add_eq' hscale
  · rintro ⟨c, hc, hFu⟩
    unfold postNormStep
    have hsum : u + F u = (1 + c) • u := by
      rw [hFu, add_smul, one_smul]
    rw [hsum, rmsProj_smul_pos (by linarith : 0 < 1 + c), rmsProj_self_of_norm hd hu]

/-- When `F u = c • u` with `c < -1`, one post-norm step maps `u` to its antipode `-u`. -/
theorem postNorm_antipodal_of_lt_neg_one {d : ℕ} (hd : 0 < d)
    (F : EuclideanSpace ℝ (Fin d) → EuclideanSpace ℝ (Fin d))
    (u : EuclideanSpace ℝ (Fin d)) (hu : ‖u‖ = Real.sqrt d)
    {c : ℝ} (hc : c < -1) (hFu : F u = c • u) :
    postNormStep d F u = -u := by
  unfold postNormStep
  have hsum : u + F u = (1 + c) • u := by
    rw [hFu, add_smul, one_smul]
  rw [hsum, rmsProj_smul_neg (by linarith : 1 + c < 0), rmsProj_self_of_norm hd hu]

/-- **THM-F1 Theorem A2(b)–(c) (Post-Norm Stability Disk Characterization).**
For radial gain `c > -1`, the post-norm tangent multiplier `(1 + μ)/(1 + c)` lies inside the
unit disk iff `μ` lies inside the open disk `{μ ∈ ℂ : ‖1 + μ‖ < 1 + c}`. -/
theorem postNorm_disk_iff {c : ℝ} (hc : -1 < c) (μ : ℂ) :
    ‖(1 + μ) / ((1 + c : ℝ) : ℂ)‖ < 1 ↔ ‖1 + μ‖ < 1 + c := by
  have hpos : 0 < 1 + c := by linarith
  rw [norm_div, Complex.norm_real, Real.norm_of_nonneg hpos.le, div_lt_one hpos]

/-- Every eigenvalue in the post-norm stability disk `{‖1 + μ‖ < 1 + c}` lies strictly inside
the pre-norm asymptotic stability half-plane `{Re μ < c}`. -/
theorem postNorm_disk_subset_halfplane {c : ℝ} (μ : ℂ) (h : ‖1 + μ‖ < 1 + c) :
    μ.re < c := by
  have hre : 1 + μ.re ≤ ‖1 + μ‖ := by
    have h1 : (1 + μ).re ≤ ‖1 + μ‖ := Complex.re_le_norm (1 + μ)
    simpa using h1
  linarith

/-! ### 3. General Complete-Space Post-Norm Contraction Disk Theorem -/

/-- **Post-Norm Contraction Disk Theorem (Unique Fixed Point + Geometric Error Bound).**
If `C` is a nonempty closed subset of a complete metric space `X` (e.g. a closed geodesic cap
or closed ball on the RMS sphere) that is forward-invariant under `Φ` and on which `Φ` is
`q`-Lipschitz with `0 ≤ q < 1`, then `Φ` has a unique fixed point `u* ∈ C`, and every orbit
starting in `C` converges geometrically with both a-posteriori (`q^P d(u₀, u*)`) and a-priori
(`(q^P / (1 - q)) d(u₀, Φ u₀)`) bounds. -/
theorem postNorm_contraction_unique_fixedPoint
    {X : Type*} [MetricSpace X] [CompleteSpace X]
    {C : Set X} (hC_closed : IsClosed C) (hC_nonempty : C.Nonempty)
    {Φ : X → X} {q : ℝ} (hq0 : 0 ≤ q) (hq1 : q < 1)
    (hInv : ∀ u ∈ C, Φ u ∈ C)
    (hLip : ∀ u ∈ C, ∀ v ∈ C, dist (Φ u) (Φ v) ≤ q * dist u v) :
    ∃ uStar ∈ C,
      Φ uStar = uStar ∧
      (∀ v ∈ C, Φ v = v → v = uStar) ∧
      (∀ u₀ ∈ C, ∀ P : ℕ,
        Φ^[P] u₀ ∈ C ∧
        dist (Φ^[P] u₀) uStar ≤ q ^ P * dist u₀ uStar ∧
        dist (Φ^[P] u₀) uStar ≤ (q ^ P / (1 - q)) * dist u₀ (Φ u₀)) := by
  have : CompleteSpace C := hC_closed.completeSpace_coe
  let K : NNReal := ⟨q, hq0⟩
  let Ψ : C → C := fun x => ⟨Φ x.1, hInv x.1 x.2⟩
  have hΨ_contract : ContractingWith K Ψ := by
    refine ⟨hq1, LipschitzWith.of_dist_le_mul fun x y => ?_⟩
    exact hLip x.1 x.2 y.1 y.2
  have hIter : ∀ (u₀ : C) (P : ℕ), (Ψ^[P] u₀).1 = Φ^[P] u₀.1 := by
    intro u₀ P
    induction P with
    | zero => rfl
    | succ n ih =>
      rw [Function.iterate_succ_apply', Function.iterate_succ_apply', ← ih]
  obtain ⟨u₀_val, hu₀_mem⟩ := hC_nonempty
  have : Nonempty C := ⟨⟨u₀_val, hu₀_mem⟩⟩
  let xStar : C := hΨ_contract.fixedPoint Ψ
  have hfix_sub : Ψ xStar = xStar := hΨ_contract.fixedPoint_isFixedPt
  have hfix : Φ xStar.1 = xStar.1 := congrArg Subtype.val hfix_sub
  refine ⟨xStar.1, xStar.2, hfix, ?_, ?_⟩
  · intro v hv hFv
    have hsub : Ψ ⟨v, hv⟩ = ⟨v, hv⟩ := Subtype.ext hFv
    have heq : (⟨v, hv⟩ : C) = xStar := hΨ_contract.fixedPoint_unique hsub
    exact congrArg Subtype.val heq
  · intro u₀ hu₀ P
    have hgeom : dist (Φ^[P] u₀) xStar.1 ≤ q ^ P * dist u₀ xStar.1 := by
      induction P with
      | zero => simp
      | succ n ih =>
        rw [Function.iterate_succ_apply', pow_succ']
        have hmem_n : Φ^[n] u₀ ∈ C := by
          rw [← hIter ⟨u₀, hu₀⟩ n]
          exact (Ψ^[n] ⟨u₀, hu₀⟩).2
        calc
          dist (Φ (Φ^[n] u₀)) xStar.1 = dist (Φ (Φ^[n] u₀)) (Φ xStar.1) := by rw [hfix]
          _ ≤ q * dist (Φ^[n] u₀) xStar.1 := hLip _ hmem_n _ xStar.2
          _ ≤ q * (q ^ n * dist u₀ xStar.1) := mul_le_mul_of_nonneg_left ih hq0
          _ = q * q ^ n * dist u₀ xStar.1 := by ring
    have hmemP : Φ^[P] u₀ ∈ C := by
      rw [← hIter ⟨u₀, hu₀⟩ P]
      exact (Ψ^[P] ⟨u₀, hu₀⟩).2
    have hapriori : dist u₀ xStar.1 ≤ dist u₀ (Φ u₀) / (1 - q) := by
      have htri : dist u₀ xStar.1 ≤ dist u₀ (Φ u₀) + dist (Φ u₀) xStar.1 := dist_triangle _ _ _
      have hstep : dist (Φ u₀) xStar.1 ≤ q * dist u₀ xStar.1 := by
        calc
          dist (Φ u₀) xStar.1 = dist (Φ u₀) (Φ xStar.1) := by rw [hfix]
          _ ≤ q * dist u₀ xStar.1 := hLip u₀ hu₀ xStar.1 xStar.2
      have h1mq : 0 < 1 - q := by linarith
      rw [le_div_iff₀ h1mq]
      nlinarith
    refine ⟨hmemP, hgeom, ?_⟩
    calc
      dist (Φ^[P] u₀) xStar.1 ≤ q ^ P * dist u₀ xStar.1 := hgeom
      _ ≤ q ^ P * (dist u₀ (Φ u₀) / (1 - q)) :=
        mul_le_mul_of_nonneg_left hapriori (pow_nonneg hq0 P)
      _ = (q ^ P / (1 - q)) * dist u₀ (Φ u₀) := by ring

/-! ### 4. Exact Nonlinear Post-Norm Contraction Disk on `S_3 ⊂ ℝ^3` -/

/-- Canonical fixed point `u* = (0, 0, √3)` on the RMS sphere `S_3 ⊂ ℝ^3`. -/
noncomputable def uStar3 : EuclideanSpace ℝ (Fin 3) :=
  WithLp.toLp 2 ![0, 0, Real.sqrt 3]

lemma uStar3_norm : ‖uStar3‖ = Real.sqrt 3 := by
  rw [EuclideanSpace.norm_eq]
  simp [uStar3, Fin.sum_univ_three, Real.sq_sqrt (show (0 : ℝ) ≤ 3 by norm_num)]

/-- Exact linear residual field on `ℝ^3` with radial gain `c` along `u*` and complex tangent
eigenvalue `μ = a + bi` on `u*^⊥`. -/
def tangentModeField (c : ℝ) (μ : ℂ) (u : EuclideanSpace ℝ (Fin 3)) :
    EuclideanSpace ℝ (Fin 3) :=
  WithLp.toLp 2 ![μ.re * u 0 - μ.im * u 1, μ.im * u 0 + μ.re * u 1, c * u 2]

lemma tangentModeField_at_uStar3 (c : ℝ) (μ : ℂ) :
    tangentModeField c μ uStar3 = c • uStar3 := by
  ext i
  fin_cases i <;> simp [tangentModeField, uStar3]

/-- Exact gnomonic tangent coordinate `t(u) = (u_0 / u_2) + i (u_1 / u_2)` on the hemisphere
`u_2 > 0` of `ℝ^3`. Its modulus equals `tan(∠(u, u*))` at every amplitude. -/
noncomputable def gnomonicErr3 (u : EuclideanSpace ℝ (Fin 3)) : ℂ :=
  ⟨u 0 / u 2, u 1 / u 2⟩

lemma postNorm_tangentMode_z_pos {c : ℝ} (hc : -1 < c) (μ : ℂ)
    {u : EuclideanSpace ℝ (Fin 3)} (hu2 : 0 < u 2) :
    0 < (postNormStep 3 (tangentModeField c μ) u) 2 := by
  unfold postNormStep rmsProj
  have hz : 0 < (u + tangentModeField c μ u) 2 := by
    have : (u + tangentModeField c μ u) 2 = (1 + c) * u 2 := by
      simp [tangentModeField]; ring
    rw [this]
    exact mul_pos (by linarith) hu2
  have hne : u + tangentModeField c μ u ≠ 0 := by
    intro h0
    rw [h0] at hz
    simp at hz
  have hscale : 0 < Real.sqrt 3 / ‖u + tangentModeField c μ u‖ :=
    div_pos (Real.sqrt_pos.mpr (by norm_num)) (norm_pos_iff.mpr hne)
  exact mul_pos hscale hz

/-- Exact one-step gnomonic recursion of the nonlinear post-norm iteration on `ℝ^3`:
`t(Π(u + F(u))) = ((1 + μ)/(1 + c)) * t(u)` with zero linearization error at every amplitude! -/
theorem postNorm_tangentMode_gnomonic_step {c : ℝ} (hc : -1 < c) (μ : ℂ)
    {u : EuclideanSpace ℝ (Fin 3)} (hu2 : 0 < u 2) :
    gnomonicErr3 (postNormStep 3 (tangentModeField c μ) u) =
      ((1 + μ) / ((1 + c : ℝ) : ℂ)) * gnomonicErr3 u := by
  have h1c : (1 + c) ≠ 0 := by linarith
  have hu2_ne : u 2 ≠ 0 := hu2.ne'
  have hz : (u + tangentModeField c μ u) 2 = (1 + c) * u 2 := by
    simp [tangentModeField]; ring
  have hne : u + tangentModeField c μ u ≠ 0 := by
    intro h0
    rw [h0] at hz
    simp at hz
    rcases hz with h | h <;> contradiction
  set s : ℝ := Real.sqrt 3 / ‖u + tangentModeField c μ u‖ with hs_def
  have hs_ne : s ≠ 0 :=
    (div_pos (Real.sqrt_pos.mpr (by norm_num)) (norm_pos_iff.mpr hne)).ne'
  have hstep_eq : postNormStep 3 (tangentModeField c μ) u = s • (u + tangentModeField c μ u) := rfl
  rw [hstep_eq]
  apply Complex.ext
  · simp only [gnomonicErr3, PiLp.smul_apply, smul_eq_mul,
      PiLp.add_apply, tangentModeField, Complex.mul_re, Complex.div_ofReal_re,
      Complex.div_ofReal_im, Complex.add_re, Complex.add_im, Complex.one_re, Complex.one_im]
    simp only [Matrix.cons_val_zero, Matrix.cons_val]
    field_simp [hs_ne, h1c, hu2_ne]
    ring
  · simp only [gnomonicErr3, PiLp.smul_apply, smul_eq_mul,
      PiLp.add_apply, tangentModeField, Complex.mul_im, Complex.div_ofReal_re,
      Complex.div_ofReal_im, Complex.add_re, Complex.add_im, Complex.one_re, Complex.one_im]
    simp only [Matrix.cons_val_one, Matrix.cons_val]
    field_simp [hs_ne, h1c, hu2_ne]
    ring

/-- **Exact `P`-Step Nonlinear Post-Norm Contraction Disk Law on `S_3 ⊂ ℝ^3`.**
For every `c > -1`, complex tangent eigenvalue `μ`, and every initial state `u₀` in the open
hemisphere `u₀ 2 > 0`:
1. The exact gnomonic error obeys `‖t(u_P)‖ = (‖1 + μ‖ / (1 + c))^P * ‖t(u₀)‖` for all `P`.
2. For `P ≥ 1`, `‖u_P - u*‖ ≤ √3 * (‖1 + μ‖ / (1 + c))^P * ‖t(u₀)‖` (exact sphere convergence
   bound!).
3. Inside the post-norm stability disk (`‖1 + μ‖ < 1 + c`), `u_P → u*` geometrically.
4. Outside the post-norm stability disk (`‖1 + μ‖ > 1 + c`), any tangent perturbation diverges
   geometrically in gnomonic error. -/
theorem postNorm_sphere3_exact_contraction {c : ℝ} (hc : -1 < c) (μ : ℂ)
    {u₀ : EuclideanSpace ℝ (Fin 3)} (hu₀ : 0 < u₀ 2) :
    (∀ P : ℕ,
      0 < ((postNormStep 3 (tangentModeField c μ))^[P] u₀) 2 ∧
      ‖gnomonicErr3 ((postNormStep 3 (tangentModeField c μ))^[P] u₀)‖ =
        (‖1 + μ‖ / (1 + c)) ^ P * ‖gnomonicErr3 u₀‖) ∧
    (∀ P : ℕ, 1 ≤ P →
      ‖(postNormStep 3 (tangentModeField c μ))^[P] u₀ - uStar3‖ ≤
        Real.sqrt 3 * (‖1 + μ‖ / (1 + c)) ^ P * ‖gnomonicErr3 u₀‖) ∧
    (‖1 + μ‖ < 1 + c →
      Tendsto (fun P => (postNormStep 3 (tangentModeField c μ))^[P] u₀) atTop (nhds uStar3)) := by
  let Φ := postNormStep 3 (tangentModeField c μ)
  have hrec : ∀ P : ℕ, 0 < (Φ^[P] u₀) 2 ∧
      gnomonicErr3 (Φ^[P] u₀) = ((1 + μ) / ((1 + c : ℝ) : ℂ)) ^ P * gnomonicErr3 u₀ := by
    intro P
    induction P with
    | zero => simp [hu₀]
    | succ n ih =>
      rw [Function.iterate_succ_apply']
      refine ⟨postNorm_tangentMode_z_pos hc μ ih.1, ?_⟩
      rw [postNorm_tangentMode_gnomonic_step hc μ ih.1, ih.2, pow_succ']
      ring
  have h1c_pos : 0 < 1 + c := by linarith
  have hpart1 : ∀ P : ℕ,
      0 < (Φ^[P] u₀) 2 ∧
      ‖gnomonicErr3 (Φ^[P] u₀)‖ = (‖1 + μ‖ / (1 + c)) ^ P * ‖gnomonicErr3 u₀‖ := by
    intro P
    refine ⟨(hrec P).1, ?_⟩
    rw [(hrec P).2, norm_mul, norm_pow, norm_div, Complex.norm_real, Real.norm_of_nonneg h1c_pos.le]
  have hchord : ∀ u : EuclideanSpace ℝ (Fin 3), ‖u‖ = Real.sqrt 3 → 0 < u 2 →
      ‖u - uStar3‖ ≤ Real.sqrt 3 * ‖gnomonicErr3 u‖ := by
    intro u hu_norm hu2
    have hnorm_sq : (u 0) ^ 2 + (u 1) ^ 2 + (u 2) ^ 2 = 3 := by
      have h1 : ‖u‖ ^ 2 = (Real.sqrt 3) ^ 2 := by rw [hu_norm]
      rw [Real.sq_sqrt (by norm_num)] at h1
      rw [EuclideanSpace.norm_sq_eq] at h1
      simpa [Fin.sum_univ_three, Real.norm_eq_abs, sq_abs] using h1
    have hu2_le : u 2 ≤ Real.sqrt 3 := by
      have h2 : (u 2) ^ 2 ≤ (Real.sqrt 3) ^ 2 := by
        rw [Real.sq_sqrt (by norm_num)]
        nlinarith [sq_nonneg (u 0), sq_nonneg (u 1)]
      nlinarith [Real.sqrt_nonneg 3]
    have hdiff_sq : ‖u - uStar3‖ ^ 2 ≤ 3 * ‖gnomonicErr3 u‖ ^ 2 := by
      rw [EuclideanSpace.norm_sq_eq]
      have hgnom_sq : ‖gnomonicErr3 u‖ ^ 2 = ((u 0) ^ 2 + (u 1) ^ 2) / (u 2) ^ 2 := by
        rw [Complex.sq_norm, Complex.normSq_apply]
        simp only [gnomonicErr3]
        field_simp [hu2.ne']
      rw [hgnom_sq]
      simp only [Fin.sum_univ_three, PiLp.sub_apply, uStar3, Real.norm_eq_abs, sq_abs,
        Matrix.cons_val_zero, Matrix.cons_val_one, Matrix.cons_val, sub_zero]
      have hu2_sq_pos : 0 < (u 2) ^ 2 := sq_pos_of_pos hu2
      rw [← mul_div_assoc, le_div_iff₀ hu2_sq_pos]
      have hsq3 : (Real.sqrt 3) ^ 2 = 3 := Real.sq_sqrt (by norm_num)
      have h01 : (u 0) ^ 2 + (u 1) ^ 2 = 3 - (u 2) ^ 2 := by linarith
      rw [h01]
      have hpos_rhs : 0 ≤ (Real.sqrt 3 - u 2) ^ 2 * (3 + 2 * Real.sqrt 3 * u 2) := by
        positivity
      nlinarith [hsq3, hpos_rhs, sq_nonneg (u 2 * (Real.sqrt 3 - u 2))]
    have hsqrt_rhs : Real.sqrt (3 * ‖gnomonicErr3 u‖ ^ 2) = Real.sqrt 3 * ‖gnomonicErr3 u‖ := by
      rw [Real.sqrt_mul (by norm_num), Real.sqrt_sq (norm_nonneg _)]
    calc
      ‖u - uStar3‖ = Real.sqrt (‖u - uStar3‖ ^ 2) := (Real.sqrt_sq (norm_nonneg _)).symm
      _ ≤ Real.sqrt (3 * ‖gnomonicErr3 u‖ ^ 2) := Real.sqrt_le_sqrt hdiff_sq
      _ = Real.sqrt 3 * ‖gnomonicErr3 u‖ := hsqrt_rhs
  have hpart2 : ∀ P : ℕ, 1 ≤ P →
      ‖Φ^[P] u₀ - uStar3‖ ≤ Real.sqrt 3 * (‖1 + μ‖ / (1 + c)) ^ P * ‖gnomonicErr3 u₀‖ := by
    intro P hP
    obtain ⟨m, rfl⟩ := Nat.exists_eq_succ_of_ne_zero (by omega : P ≠ 0)
    have hnorm_P : ‖Φ^[m + 1] u₀‖ = Real.sqrt 3 := by
      rw [Function.iterate_succ_apply']
      apply rmsProj_norm
      intro h0
      have hzm := (hrec m).1
      have := congrArg (fun v : EuclideanSpace ℝ (Fin 3) => v 2) h0
      simp [tangentModeField] at this
      have : (1 + c) * (Φ^[m] u₀) 2 = 0 := by linarith
      have : 0 < (1 + c) * (Φ^[m] u₀) 2 := mul_pos h1c_pos hzm
      linarith
    calc
      ‖Φ^[m + 1] u₀ - uStar3‖ ≤ Real.sqrt 3 * ‖gnomonicErr3 (Φ^[m + 1] u₀)‖ :=
        hchord _ hnorm_P (hpart1 (m + 1)).1
      _ = Real.sqrt 3 * ((‖1 + μ‖ / (1 + c)) ^ (m + 1) * ‖gnomonicErr3 u₀‖) := by
        rw [(hpart1 (m + 1)).2]
      _ = Real.sqrt 3 * (‖1 + μ‖ / (1 + c)) ^ (m + 1) * ‖gnomonicErr3 u₀‖ := by ring
  refine ⟨hpart1, hpart2, ?_⟩
  intro hdisk
  rw [Metric.tendsto_atTop]
  intro ε hε
  set q := ‖1 + μ‖ / (1 + c)
  have hq0 : 0 ≤ q := div_nonneg (norm_nonneg _) h1c_pos.le
  have hq1 : q < 1 := (div_lt_one h1c_pos).mpr hdisk
  have hlim : Tendsto (fun P : ℕ => Real.sqrt 3 * q ^ P * ‖gnomonicErr3 u₀‖) atTop (nhds 0) := by
    have hpow := tendsto_pow_atTop_nhds_zero_of_lt_one hq0 hq1
    have h1 := hpow.const_mul (Real.sqrt 3)
    have h2 := h1.mul_const ‖gnomonicErr3 u₀‖
    simpa using h2
  rw [Metric.tendsto_atTop] at hlim
  obtain ⟨N, hN⟩ := hlim ε hε
  refine ⟨max N 1, fun n hn => ?_⟩
  have hnN : N ≤ n := le_trans (le_max_left _ _) hn
  have hn1 : 1 ≤ n := le_trans (le_max_right _ _) hn
  rw [dist_eq_norm]
  have hb := hpart2 n hn1
  have hlt := hN n hnN
  rw [Real.dist_eq, sub_zero, abs_of_nonneg (by positivity)] at hlt
  exact lt_of_le_of_lt hb hlt

/-! ### 5. Pre-Norm Projected-Euler Form, Gamma-Ratio Law & Nested Disks (`THM-F1` §4) -/

/-- **THM-F1 Lemma A3.1 (Exact Pre-Norm Projected-Euler Form).**
Writing `x = ρ • u` (`ρ > 0`, `‖u‖ = √d`) and decomposing `f(u) = α • u + f_T` with
`⟪u, f_T⟫ = 0` and `ρ + α > 0`, one pre-norm step satisfies:
1. `‖x + f(u)‖² / d = (ρ + α)² + ‖f_T‖² / d` (exact radius update), and
2. `Π(x + f(u)) = Π(u + (ρ + α)⁻¹ • f_T)` (post-norm step with state-dependent step size
   `h = (ρ + α)⁻¹`). -/
theorem preNorm_projected_euler {d : ℕ} (hd : 0 < d)
    {u fT : EuclideanSpace ℝ (Fin d)} (hu : ‖u‖ = Real.sqrt d) (horth : ⟪u, fT⟫ = 0)
    {ρ α : ℝ} (hρ : 0 < ρ) (hρα : 0 < ρ + α)
    {f : EuclideanSpace ℝ (Fin d) → EuclideanSpace ℝ (Fin d)}
    (hf : f u = α • u + fT) :
    ‖preNormStep d f (ρ • u)‖ ^ 2 / (d : ℝ) = (ρ + α) ^ 2 + ‖fT‖ ^ 2 / (d : ℝ) ∧
    rmsProj d (preNormStep d f (ρ • u)) = rmsProj d (u + (ρ + α)⁻¹ • fT) := by
  have hd_pos : (0 : ℝ) < d := Nat.cast_pos.mpr hd
  have hstep : preNormStep d f (ρ • u) = (ρ + α) • u + fT := by
    unfold preNormStep
    rw [rmsProj_smul_pos hρ, rmsProj_self_of_norm hd hu, hf, ← add_assoc, ← add_smul]
  constructor
  · rw [hstep, norm_add_sq_real, norm_smul, Real.norm_of_nonneg hρα.le, hu,
      inner_smul_left, horth, mul_zero, mul_zero, add_zero, mul_pow,
      Real.sq_sqrt hd_pos.le]
    field_simp [hd_pos.ne']
  · rw [hstep]
    have hfac : (ρ + α) • u + fT = (ρ + α) • (u + (ρ + α)⁻¹ • fT) := by
      rw [smul_add, smul_smul, mul_inv_cancel₀ hρα.ne', one_smul]
    rw [hfac, rmsProj_smul_pos hρα]

/-- Exact pre-norm first-order modal gain product over `P` steps (`THM-F1` Thm A3.2):
`g_P(ρ₀, c, μ) = ∏_{l=0}^{P-1} (ρ₀ + l c + μ) / (ρ₀ + (l + 1) c)`. -/
noncomputable def preNormModalGain (ρ₀ c : ℝ) (μ : ℂ) (P : ℕ) : ℂ :=
  ∏ l ∈ Finset.range P, ((((ρ₀ + (l : ℝ) * c : ℝ) : ℂ) + μ) /
    (((ρ₀ + ((l : ℝ) + 1) * c : ℝ) : ℂ)))

/-- **THM-F1 Theorem A3.2 (Exact Pre-Norm Gamma-Function Ratio Law).**
For `ρ₀ > 0`, `c > 0`, and any complex tangent eigenvalue `μ` such that
`a := (ρ₀ + μ) / c` is not a non-positive integer, the pre-norm modal product equals the
exact Gamma-function ratio `Γ(a + P) Γ(b) / (Γ(a) Γ(b + P))` with `b := (ρ₀ + c) / c`. -/
theorem preNorm_gamma_ratio_law {ρ₀ c : ℝ} (hρ₀ : 0 < ρ₀) (hc : 0 < c) (μ : ℂ)
    (ha : ∀ m : ℕ, (((ρ₀ : ℂ) + μ) / (c : ℂ)) ≠ -(m : ℂ)) (P : ℕ) :
    let a : ℂ := ((ρ₀ : ℂ) + μ) / (c : ℂ)
    let b : ℂ := ((ρ₀ + c : ℝ) : ℂ) / (c : ℂ)
    preNormModalGain ρ₀ c μ P =
      Complex.Gamma (a + P) * Complex.Gamma b / (Complex.Gamma a * Complex.Gamma (b + P)) := by
  intro a b
  have hc_ne : (c : ℂ) ≠ 0 := Complex.ofReal_ne_zero.mpr hc.ne'
  have hGa : Complex.Gamma a ≠ 0 := Complex.Gamma_ne_zero ha
  have hb_re : 0 < b.re := by
    have : b = (((ρ₀ + c) / c : ℝ) : ℂ) := by simp [b]
    rw [this, Complex.ofReal_re]
    positivity
  have hGb : Complex.Gamma b ≠ 0 := Complex.Gamma_ne_zero_of_re_pos hb_re
  induction P with
  | zero =>
    simp only [preNormModalGain, Finset.range_zero, Finset.prod_empty, Nat.cast_zero, add_zero]
    rw [div_self (mul_ne_zero hGa hGb)]
  | succ n ih =>
    rw [preNormModalGain, Finset.prod_range_succ, ← preNormModalGain, ih]
    have han_ne : a + n ≠ 0 := by
      intro h0
      have : a = -(n : ℂ) := eq_neg_of_add_eq_zero_left h0
      exact ha n this
    have hbn_re : 0 < (b + n).re := by
      simp only [Complex.add_re, Complex.natCast_re]
      linarith [Nat.cast_nonneg (α := ℝ) n]
    have hbn_ne : b + n ≠ 0 := by
      intro h0
      have : (b + n).re = 0 := by rw [h0]; simp
      linarith
    have hGbn_ne : Complex.Gamma (b + n) ≠ 0 := Complex.Gamma_ne_zero_of_re_pos hbn_re
    have hadd_a : a + ((n + 1 : ℕ) : ℂ) = (a + n) + 1 := by push_cast; ring
    have hadd_b : b + ((n + 1 : ℕ) : ℂ) = (b + n) + 1 := by push_cast; ring
    rw [hadd_a, hadd_b, Complex.Gamma_add_one _ han_ne, Complex.Gamma_add_one _ hbn_ne]
    have hratio :
        (((ρ₀ + (n : ℝ) * c : ℝ) : ℂ) + μ) / (((ρ₀ + ((n : ℝ) + 1) * c : ℝ) : ℂ)) =
          (a + n) / (b + n) := by
      have hden_ne : (((ρ₀ + ((n : ℝ) + 1) * c : ℝ) : ℂ)) ≠ 0 := by
        apply Complex.ofReal_ne_zero.mpr
        positivity
      rw [div_eq_div_iff hden_ne hbn_ne]
      dsimp only [a, b]
      field_simp [hc_ne]
      push_cast
      ring
    rw [hratio]
    field_simp [hGa, hGb, hGbn_ne, hbn_ne]

/-- **THM-F1 Corollary A3.3 (Finite-Depth Nested-Disk Criterion for Pre-Norm).**
At step `l` with radius `ρ > 0` and radial gain `c > 0`, a tangent mode `μ ∈ ℂ` contracts
strictly iff `‖μ‖² - c² < 2 ρ (c - Re μ)`. -/
theorem preNorm_nested_disk_iff {ρ c : ℝ} (hρ : 0 < ρ) (hc : 0 < c) (μ : ℂ) :
    ‖(ρ : ℂ) + μ‖ < ρ + c ↔ ‖μ‖ ^ 2 - c ^ 2 < 2 * ρ * (c - μ.re) := by
  have hρc : 0 < ρ + c := by linarith
  have hsq : ‖(ρ : ℂ) + μ‖ < ρ + c ↔ ‖(ρ : ℂ) + μ‖ ^ 2 < (ρ + c) ^ 2 := by
    constructor
    · intro h
      nlinarith [norm_nonneg ((ρ : ℂ) + μ)]
    · intro h
      nlinarith [norm_nonneg ((ρ : ℂ) + μ)]
  rw [hsq, Complex.sq_norm, Complex.sq_norm, Complex.normSq_apply, Complex.normSq_apply]
  simp only [Complex.add_re, Complex.ofReal_re, Complex.add_im, Complex.ofReal_im, zero_add]
  constructor <;> intro h <;> linarith

/-- The pre-norm finite-depth contraction disks are strictly nested: `D_l ⊆ D_{l+1}`. -/
theorem preNorm_disk_nested {ρ c : ℝ} (hc : 0 < c) {μ : ℂ}
    (h : ‖(ρ : ℂ) + μ‖ < ρ + c) :
    ‖((ρ + c : ℝ) : ℂ) + μ‖ < (ρ + c) + c := by
  have heq : ((ρ + c : ℝ) : ℂ) + μ = ((ρ : ℂ) + μ) + (c : ℂ) := by push_cast; ring
  rw [heq]
  calc
    ‖((ρ : ℂ) + μ) + (c : ℂ)‖ ≤ ‖(ρ : ℂ) + μ‖ + ‖(c : ℂ)‖ := norm_add_le _ _
    _ = ‖(ρ : ℂ) + μ‖ + c := by rw [Complex.norm_real, Real.norm_of_nonneg hc.le]
    _ < (ρ + c) + c := by linarith

/-- The union of all pre-norm finite-depth disks `⋃_{l ∈ ℕ} D_l` is **exactly** the open
half-plane `{μ ∈ ℂ : Re μ < c}`. -/
theorem preNorm_disk_union_eq_halfplane {ρ₀ c : ℝ} (hρ₀ : 0 < ρ₀) (hc : 0 < c) (μ : ℂ) :
    (∃ l : ℕ, ‖((ρ₀ + (l : ℝ) * c : ℝ) : ℂ) + μ‖ < (ρ₀ + (l : ℝ) * c) + c) ↔ μ.re < c := by
  constructor
  · rintro ⟨l, hl⟩
    have hre : ρ₀ + (l : ℝ) * c + μ.re ≤ ‖((ρ₀ + (l : ℝ) * c : ℝ) : ℂ) + μ‖ := by
      have h1 := Complex.re_le_norm (((ρ₀ + (l : ℝ) * c : ℝ) : ℂ) + μ)
      simpa using h1
    linarith
  · intro hre
    have hgap : 0 < 2 * (c - μ.re) := by linarith
    obtain ⟨l, hl⟩ := exists_nat_gt ((‖μ‖ ^ 2 - c ^ 2) / (2 * (c - μ.re) * c))
    refine ⟨l, ?_⟩
    have hρl : 0 < ρ₀ + (l : ℝ) * c := by positivity
    rw [preNorm_nested_disk_iff hρl hc μ]
    have h1 : (‖μ‖ ^ 2 - c ^ 2) < (l : ℝ) * (2 * (c - μ.re) * c) := by
      rwa [div_lt_iff₀ (mul_pos hgap hc)] at hl
    have h2 : 0 < 2 * ρ₀ * (c - μ.re) := by nlinarith
    nlinarith

/-! ### 6. Pre-Norm Disk Refutations (`KILL-F1-prenorm-disk`) -/

/-- **KILL-F1-prenorm-disk Witness 1 (Algebraic `1/P` vs Geometric `(1+c)⁻ᴾ` Separation).**
For the constant radial field `f(u) = c • u*` (`c > 0`, `μ = 0` inside the post-norm disk):
- Post-norm gnomonic tangent error decays **geometrically** as `(1 + c)⁻ᴾ`.
- Pre-norm gnomonic tangent error on `ℝ^3` obeys the **exact** algebraic law `ρ₀ / (ρ₀ + P c)`
  at every amplitude.
- For `ρ₀ = 1` and every `P ≥ 2`, the pre-norm error is strictly larger than the post-norm
  error (`1 / (1 + P c) > (1 + c)⁻ᴾ`), refuting the geometric-rate claim. -/
theorem kill_F1_prenorm_algebraic_not_geometric {c : ℝ} (hc : 0 < c) :
    (∀ (ρ₀ : ℝ) (v₀ v₁ : ℝ) (P : ℕ), 0 < ρ₀ →
      let x₀ : EuclideanSpace ℝ (Fin 3) :=
        WithLp.toLp 2 ![ρ₀ * v₀, ρ₀ * v₁, ρ₀ * Real.sqrt 3]
      gnomonicErr3 ((preNormStep 3 (fun _ => c • uStar3))^[P] x₀) =
        ((ρ₀ / (ρ₀ + (P : ℝ) * c) : ℝ) : ℂ) * gnomonicErr3 x₀) ∧
    (∀ P : ℕ, preNormModalGain 1 c 0 P = ((1 / (1 + (P : ℝ) * c) : ℝ) : ℂ)) ∧
    (∀ P : ℕ, 2 ≤ P → (1 / (1 + c)) ^ P < 1 / (1 + (P : ℝ) * c)) := by
  refine ⟨?_, ?_, ?_⟩
  · intro ρ₀ v₀ v₁ P hρ₀
    dsimp only
    have hiter : ∀ n : ℕ,
        (preNormStep 3 (fun _ => c • uStar3))^[n]
          (WithLp.toLp 2 ![ρ₀ * v₀, ρ₀ * v₁, ρ₀ * Real.sqrt 3]) =
        WithLp.toLp 2 ![ρ₀ * v₀, ρ₀ * v₁, (ρ₀ + (n : ℝ) * c) * Real.sqrt 3] := by
      intro n
      induction n with
      | zero =>
        ext i; fin_cases i <;> simp
      | succ k ih =>
        rw [Function.iterate_succ_apply', ih]
        ext i
        fin_cases i
        · simp [preNormStep, uStar3]
        · simp [preNormStep, uStar3]
        · simp [preNormStep, uStar3]; ring
    rw [hiter P]
    have hsqrt_ne : Real.sqrt 3 ≠ 0 := by positivity
    have hden_ne : ρ₀ + (P : ℝ) * c ≠ 0 := by positivity
    apply Complex.ext
    · simp only [gnomonicErr3, Complex.mul_re, Complex.ofReal_re, Complex.ofReal_im,
        zero_mul, sub_zero, Matrix.cons_val_zero, Matrix.cons_val]
      field_simp [hρ₀.ne', hsqrt_ne, hden_ne]
    · simp only [gnomonicErr3, Complex.mul_im, Complex.ofReal_re, Complex.ofReal_im,
        zero_mul, add_zero, Matrix.cons_val_one, Matrix.cons_val]
      field_simp [hρ₀.ne', hsqrt_ne, hden_ne]
  · intro P
    induction P with
    | zero => simp [preNormModalGain]
    | succ n ih =>
      rw [preNormModalGain, Finset.prod_range_succ, ← preNormModalGain, ih]
      have h1 : (1 + (n : ℝ) * c) ≠ 0 := by positivity
      have h2 : (1 + ((n : ℝ) + 1) * c) ≠ 0 := by positivity
      have h1c : (1 : ℂ) + (n : ℂ) * (c : ℂ) ≠ 0 := by exact_mod_cast h1
      have h2c : (1 : ℂ) + ((n : ℂ) + 1) * (c : ℂ) ≠ 0 := by exact_mod_cast h2
      push_cast
      field_simp [h1c, h2c]
      ring
  · intro P hP
    have h1c_pos : 0 < 1 + c := by linarith
    have hden_pos : 0 < 1 + (P : ℝ) * c := by positivity
    have hbernoulli_aux : ∀ m : ℕ, 1 + ((2 + m : ℕ) : ℝ) * c < (1 + c) ^ (2 + m) := by
      intro m
      induction m with
      | zero =>
        simp only [Nat.add_zero]
        have hsq : (1 + c) ^ 2 = 1 + 2 * c + c ^ 2 := by ring
        have hcast : ((2 : ℕ) : ℝ) = 2 := by norm_num
        rw [hcast]
        nlinarith [sq_pos_of_pos hc]
      | succ k ih =>
        have hstep : (1 + c) ^ (2 + (k + 1)) = (1 + c) ^ (2 + k) * (1 + c) := by
          rw [← Nat.add_assoc, pow_succ]
        rw [hstep]
        have hmul : (1 + ((2 + k : ℕ) : ℝ) * c) * (1 + c) < (1 + c) ^ (2 + k) * (1 + c) :=
          mul_lt_mul_of_pos_right ih h1c_pos
        have hcast : ((2 + (k + 1) : ℕ) : ℝ) = ((2 + k : ℕ) : ℝ) + 1 := by push_cast; ring
        rw [hcast]
        have hkc : 0 < ((2 + k : ℕ) : ℝ) * c ^ 2 := by positivity
        linarith [show (1 + ((2 + k : ℕ) : ℝ) * c) * (1 + c) =
          1 + (((2 + k : ℕ) : ℝ) + 1) * c + ((2 + k : ℕ) : ℝ) * c ^ 2 by ring]
    obtain ⟨m, rfl⟩ := Nat.exists_eq_add_of_le hP
    rw [one_div_pow, one_div_lt_one_div (pow_pos h1c_pos (2 + m)) hden_pos]
    exact hbernoulli_aux m

/-- **KILL-F1-prenorm-disk Witness 2 (Pre-Norm Converges Strictly Outside the Post-Norm Disk).**
At `c = 1/2, ρ₀ = 1, μ = -1 + (5/2)i`:
1. `μ` lies **strictly outside** the post-norm stability disk (`‖1 + μ‖ = 5/2 > 3/2 = 1 + c`,
   post-norm diverges geometrically with rate `5/3 > 1`).
2. `μ` lies strictly inside the pre-norm half-plane (`Re μ = -1 < 1/2 = c`).
3. Every pre-norm step factor for `l ≥ 3` strictly contracts (`|ρ_l + μ| / (ρ_l + c) < 1`),
   and the exact modal gain `‖preNormModalGain 1 (1/2) μ P‖ → 0` as `P → ∞`. -/
theorem kill_F1_prenorm_converges_outside_postNorm_disk :
    let c : ℝ := 1 / 2
    let μ : ℂ := ⟨-1, 5 / 2⟩
    (1 + c < ‖1 + μ‖) ∧
    (μ.re < c) ∧
    (∀ l : ℕ, 3 ≤ l →
      ‖(((1 + (l : ℝ) * c : ℝ) : ℂ) + μ) / (((1 + ((l : ℝ) + 1) * c : ℝ) : ℂ))‖ < 1) ∧
    Tendsto (fun P : ℕ => ‖preNormModalGain 1 c μ P‖) atTop (nhds 0) := by
  dsimp only
  set c : ℝ := 1 / 2
  set μ : ℂ := ⟨-1, 5 / 2⟩
  have hpost : 1 + c < ‖1 + μ‖ := by
    have hnorm : ‖1 + μ‖ = 5 / 2 := by
      have h1 : 1 + μ = (5 / 2 : ℝ) * Complex.I := by
        apply Complex.ext <;> simp [μ]
      rw [h1, norm_mul, Complex.norm_I, mul_one, Complex.norm_real, Real.norm_of_nonneg (by norm_num)]
    rw [hnorm]; norm_num [c]
  have hre : μ.re < c := by norm_num [μ, c]
  have hstep_lt : ∀ l : ℕ, 3 ≤ l →
      ‖(((1 + (l : ℝ) * c : ℝ) : ℂ) + μ) / (((1 + ((l : ℝ) + 1) * c : ℝ) : ℂ))‖ < 1 := by
    intro l hl
    have hden_pos : 0 < 1 + ((l : ℝ) + 1) * c := by positivity
    rw [norm_div, Complex.norm_real, Real.norm_of_nonneg hden_pos.le, div_lt_one hden_pos]
    have hρl_pos : 0 < 1 + (l : ℝ) * c := by positivity
    have h1 : 1 + ((l : ℝ) + 1) * c = (1 + (l : ℝ) * c) + c := by ring
    rw [h1, preNorm_nested_disk_iff hρl_pos (by norm_num [c] : (0 : ℝ) < c) μ]
    have hμsq : ‖μ‖ ^ 2 = 29 / 4 := by
      rw [Complex.sq_norm, Complex.normSq_apply]
      norm_num [μ]
    have hl_real : (3 : ℝ) ≤ l := by exact_mod_cast hl
    rw [hμsq]
    norm_num [μ, c]
    linarith
  refine ⟨hpost, hre, hstep_lt, ?_⟩
  -- For `l ≥ 4`, `‖(1 + l/2 + (-1 + 5/2 i))‖ / (1 + (l+1)/2) ≤ (l + 2) / (l + 3)`?
  -- Even cleaner: `‖l/2 + 5/2 i‖² = (l² + 25)/4`, while `(l/2 + 3/2)² = (l² + 6l + 9)/4`!
  -- Compare `(l² + 25) / (l + 3)²` with `((l + 1) / (l + 3))²`? Wait:
  -- `(l + 1)² = l² + 2l + 1`, and for `l ≥ 12`, `l² + 25 ≤ l² + 2l + 1 = (l + 1)²`,
  -- so for `l ≥ 12` the step factor is `≤ (l + 1) / (l + 3) ≤ (l + 2) / (l + 3)`!
  -- Even simpler: for `l ≥ 12`, `l² + 25 ≤ (l + 2)² = l² + 4l + 4` holds for ALL `l ≥ 6`,
  -- giving `step(l) ≤ (l + 2) / (l + 3)`, whose product telescopes to `(12 + 2) / (P + 2) → 0`!
  have htele_step : ∀ l : ℕ, 6 ≤ l →
      ‖(((1 + (l : ℝ) * c : ℝ) : ℂ) + μ) / (((1 + ((l : ℝ) + 1) * c : ℝ) : ℂ))‖ ≤
        ((l : ℝ) + 2) / ((l : ℝ) + 3) := by
    intro l hl
    have hden_pos : 0 < 1 + ((l : ℝ) + 1) * c := by positivity
    rw [norm_div, Complex.norm_real, Real.norm_of_nonneg hden_pos.le]
    have hden_eq : 1 + ((l : ℝ) + 1) * c = ((l : ℝ) + 3) / 2 := by ring_nf; norm_num [c]; ring
    rw [hden_eq, div_le_div_iff₀ (by positivity) (by positivity)]
    have hnum_le : ‖(((1 + (l : ℝ) * c : ℝ) : ℂ) + μ)‖ ≤ ((l : ℝ) + 2) / 2 := by
      have hsq : ‖(((1 + (l : ℝ) * c : ℝ) : ℂ) + μ)‖ ^ 2 ≤ (((l : ℝ) + 2) / 2) ^ 2 := by
        rw [Complex.sq_norm, Complex.normSq_apply]
        simp only [Complex.add_re, Complex.ofReal_re, Complex.add_im, Complex.ofReal_im, zero_add]
        have hl_r : (6 : ℝ) ≤ l := by exact_mod_cast hl
        norm_num [μ, c]
        nlinarith
      nlinarith [norm_nonneg (((1 + (l : ℝ) * c : ℝ) : ℂ) + μ)]
    nlinarith
  have hbound_aux : ∀ m : ℕ,
      ‖preNormModalGain 1 c μ (6 + m)‖ ≤
        ‖preNormModalGain 1 c μ 6‖ * (8 / (((6 + m : ℕ) : ℝ) + 2)) := by
    intro m
    induction m with
    | zero =>
      simp
      have : (8 : ℝ) / ((6 : ℝ) + 2) = 1 := by norm_num
      rw [this, mul_one]
    | succ k ih =>
      have hsplit : 6 + (k + 1) = (6 + k) + 1 := by omega
      rw [hsplit, preNormModalGain, Finset.prod_range_succ, ← preNormModalGain, norm_mul]
      have hs := htele_step (6 + k) (by omega)
      calc
        ‖preNormModalGain 1 c μ (6 + k)‖ *
            ‖(((1 + ((6 + k : ℕ) : ℝ) * c : ℝ) : ℂ) + μ) /
              (((1 + (((6 + k : ℕ) : ℝ) + 1) * c : ℝ) : ℂ))‖
          ≤ (‖preNormModalGain 1 c μ 6‖ * (8 / (((6 + k : ℕ) : ℝ) + 2))) *
              ((((6 + k : ℕ) : ℝ) + 2) / (((6 + k : ℕ) : ℝ) + 3)) :=
            mul_le_mul ih hs (norm_nonneg _) (by positivity)
        _ = ‖preNormModalGain 1 c μ 6‖ * (8 / ((((6 + k + 1 : ℕ) : ℝ)) + 2)) := by
          have hne : (((6 + k : ℕ) : ℝ) + 2) ≠ 0 := by positivity
          push_cast
          field_simp [hne]
          ring
  have hbound : ∀ P : ℕ, 6 ≤ P →
      ‖preNormModalGain 1 c μ P‖ ≤
        ‖preNormModalGain 1 c μ 6‖ * (8 / ((P : ℝ) + 2)) := by
    intro P hP
    obtain ⟨m, rfl⟩ := Nat.exists_eq_add_of_le hP
    exact hbound_aux m
  refine squeeze_zero_norm' (a := fun P : ℕ => ‖preNormModalGain 1 c μ 6‖ * (8 / ((P : ℝ) + 2))) ?_ ?_
  · rw [eventually_atTop]
    refine ⟨6, fun P hP => ?_⟩
    rw [Real.norm_of_nonneg (norm_nonneg _)]
    exact hbound P hP
  · have hinv : Tendsto (fun P : ℕ => ((P : ℝ) + 2)⁻¹) atTop (nhds 0) :=
      tendsto_inv_atTop_zero.comp (tendsto_natCast_atTop_atTop.atTop_add tendsto_const_nhds)
    have hscaled : Tendsto (fun P : ℕ => ‖preNormModalGain 1 c μ 6‖ * (8 * ((P : ℝ) + 2)⁻¹))
        atTop (nhds (‖preNormModalGain 1 c μ 6‖ * (8 * 0))) :=
      (hinv.const_mul 8).const_mul _
    simpa [div_eq_mul_inv] using hscaled

/-- **KILL-F1-prenorm-disk Witness 3 (Pre-Norm Growing Step Ratio `γ > 1` With Arbitrarily
Small Branch Jacobian Norm `η`).**
For **every** arbitrarily small branch Jacobian norm `η ∈ (0, 2)`, consider the exact residual
block `f(u) = (-η u₀, -η u₁, 0)` on `ℝ^3` (`c = 0`, tangent eigenvalue `μ = -η`):
1. Under **post-norm**, the exact tangent multiplier is `|1 - η| < 1` (strictly contractive!).
2. Under **pre-norm** at radius `ρ₀ = η / 3 > 0`:
   - The linearized step multiplier is `|(ρ₀ - η) / ρ₀| = 2 > 1` (strictly growing!).
   - In the **exact nonlinear** pre-norm map on `ℝ^3` from `x₀ = (ρ₀, 0, ρ₀ √3)`, one step
     amplifies the gnomonic tangent error strictly by `(3 √3 / 2 - 1) > 3/2 > 1`! -/
theorem kill_F1_prenorm_expands_with_small_jacobian {η : ℝ} (hη0 : 0 < η) (hη2 : η < 2) :
    let f : EuclideanSpace ℝ (Fin 3) → EuclideanSpace ℝ (Fin 3) :=
      tangentModeField 0 (-η : ℂ)
    let ρ₀ : ℝ := η / 3
    let x₀ : EuclideanSpace ℝ (Fin 3) := WithLp.toLp 2 ![ρ₀, 0, ρ₀ * Real.sqrt 3]
    (‖1 + (-η : ℂ)‖ / (1 + 0) < 1) ∧
    (‖((ρ₀ : ℂ) + (-η : ℂ)) / (ρ₀ : ℂ)‖ = 2) ∧
    (0 < ‖gnomonicErr3 x₀‖ ∧
      (3 / 2 : ℝ) * ‖gnomonicErr3 x₀‖ < ‖gnomonicErr3 (preNormStep 3 f x₀)‖) := by
  dsimp only
  set f : EuclideanSpace ℝ (Fin 3) → EuclideanSpace ℝ (Fin 3) := tangentModeField 0 (-η : ℂ)
  set ρ₀ : ℝ := η / 3
  set x₀ : EuclideanSpace ℝ (Fin 3) := WithLp.toLp 2 ![ρ₀, 0, ρ₀ * Real.sqrt 3]
  have hρ₀_pos : 0 < ρ₀ := by positivity
  have hpost : ‖1 + (-η : ℂ)‖ / (1 + 0) < 1 := by
    have h1 : (1 : ℂ) + (-η : ℂ) = ((1 - η : ℝ) : ℂ) := by push_cast; ring
    rw [h1, Complex.norm_real, Real.norm_eq_abs, add_zero, div_one, abs_lt]
    constructor <;> linarith
  have hlin : ‖((ρ₀ : ℂ) + (-η : ℂ)) / (ρ₀ : ℂ)‖ = 2 := by
    have h1 : ((ρ₀ : ℂ) + (-η : ℂ)) / (ρ₀ : ℂ) = (((ρ₀ - η) / ρ₀ : ℝ) : ℂ) := by
      push_cast; ring
    rw [h1, Complex.norm_real, Real.norm_eq_abs]
    have hval : (ρ₀ - η) / ρ₀ = -2 := by
      dsimp only [ρ₀]
      field_simp [hη0.ne']
      ring
    rw [hval]
    norm_num
  have hx₀_norm : ‖x₀‖ = 2 * ρ₀ := by
    rw [EuclideanSpace.norm_eq]
    have hsq3 : (Real.sqrt 3) ^ 2 = 3 := Real.sq_sqrt (by norm_num)
    have hsum : ∑ i : Fin 3, ‖x₀ i‖ ^ 2 = (2 * ρ₀) ^ 2 := by
      simp only [Fin.sum_univ_three, x₀, Real.norm_eq_abs, sq_abs,
        Matrix.cons_val_zero, Matrix.cons_val_one, Matrix.cons_val]
      nlinarith [hsq3]
    rw [hsum, Real.sqrt_sq (by positivity)]
  have hx1_coords :
      preNormStep 3 f x₀ = WithLp.toLp 2 ![ρ₀ * (1 - 3 * Real.sqrt 3 / 2), 0, ρ₀ * Real.sqrt 3] := by
    ext i
    fin_cases i
    · change x₀ 0 + f (rmsProj 3 x₀) 0 = ρ₀ * (1 - 3 * Real.sqrt 3 / 2)
      rw [rmsProj, hx₀_norm]
      simp only [f, tangentModeField, x₀, Nat.cast_ofNat,
        PiLp.smul_apply, smul_eq_mul, Complex.neg_re, Complex.ofReal_re,
        Complex.neg_im, Complex.ofReal_im, neg_zero, zero_mul, sub_zero,
        Matrix.cons_val_zero, Matrix.cons_val_one, Matrix.cons_val]
      have hη_eq : η = 3 * ρ₀ := by dsimp only [ρ₀]; ring
      rw [hη_eq]
      field_simp [hρ₀_pos.ne']
      ring
    · simp [preNormStep, f, tangentModeField, rmsProj, x₀]
    · simp [preNormStep, f, tangentModeField, rmsProj, x₀]
  have hsqrt3_pos : (0 : ℝ) < Real.sqrt 3 := Real.sqrt_pos.mpr (by norm_num)
  have hg0 : ‖gnomonicErr3 x₀‖ = 1 / Real.sqrt 3 := by
    have hval : gnomonicErr3 x₀ = ((1 / Real.sqrt 3 : ℝ) : ℂ) := by
      apply Complex.ext
      · simp only [gnomonicErr3, x₀, Complex.ofReal_re, Matrix.cons_val_zero, Matrix.cons_val]
        field_simp [hρ₀_pos.ne', hsqrt3_pos.ne']
      · simp [gnomonicErr3, x₀]
    rw [hval, Complex.norm_real, Real.norm_of_nonneg (by positivity)]
  have h3s3 : (5 / 2 : ℝ) < 3 * Real.sqrt 3 / 2 := by
    have hsq : (5 : ℝ) ^ 2 < (3 * Real.sqrt 3) ^ 2 := by
      rw [mul_pow, Real.sq_sqrt (by norm_num)]
      norm_num
    nlinarith [Real.sqrt_nonneg 3]
  have hg1 : ‖gnomonicErr3 (preNormStep 3 f x₀)‖ = (3 * Real.sqrt 3 / 2 - 1) / Real.sqrt 3 := by
    rw [hx1_coords]
    have hval : gnomonicErr3
        (WithLp.toLp 2 ![ρ₀ * (1 - 3 * Real.sqrt 3 / 2), 0, ρ₀ * Real.sqrt 3]) =
        (((1 - 3 * Real.sqrt 3 / 2) / Real.sqrt 3 : ℝ) : ℂ) := by
      apply Complex.ext
      · simp only [gnomonicErr3, Complex.ofReal_re, Matrix.cons_val_zero, Matrix.cons_val]
        field_simp [hρ₀_pos.ne', hsqrt3_pos.ne']
      · simp [gnomonicErr3]
    rw [hval, Complex.norm_real, Real.norm_eq_abs, abs_div, abs_of_pos hsqrt3_pos,
      abs_of_neg (by linarith)]
    ring
  refine ⟨hpost, hlin, by rw [hg0]; positivity, ?_⟩
  rw [hg0, hg1]
  have : (3 / 2 : ℝ) * (1 / Real.sqrt 3) = (3 / 2) / Real.sqrt 3 := by ring
  rw [this, div_lt_div_iff_of_pos_right hsqrt3_pos]
  linarith

/-- **KILL-F1-prenorm-disk Witness 4 (Finite-Depth Transient Amplification `> 1000×` Strictly
Inside the Asymptotic Stability Half-Plane `Re μ < c`).**
At `ρ₀ = 1, c = 1/2, μ = -10.2 = -51/5`:
1. `Re μ = -51/5 < 1/2 = c` (asymptotically stable as `P → ∞`).
2. Every single finite-depth step `l ∈ {0, ..., 7}` has strictly expanding step ratio `> 1`.
3. The exact depth-8 modal gain exceeds `1200` (`> 1000×` transient blowup!). -/
theorem kill_F1_prenorm_finite_depth_amplification :
    let c : ℝ := 1 / 2
    let μ : ℂ := (-51 / 5 : ℝ)
    (μ.re < c) ∧
    (∀ l : ℕ, l < 8 →
      1 < ‖(((1 + (l : ℝ) * c : ℝ) : ℂ) + μ) / (((1 + ((l : ℝ) + 1) * c : ℝ) : ℂ))‖) ∧
    (1200 < ‖preNormModalGain 1 c μ 8‖) := by
  dsimp only
  refine ⟨by norm_num, ?_, ?_⟩
  · intro l hl
    have hl_le : (l : ℝ) ≤ 7 := by exact_mod_cast (show l ≤ 7 by omega)
    have hden_pos : 0 < 1 + ((l : ℝ) + 1) * (1 / 2) := by
      linarith [Nat.cast_nonneg (α := ℝ) l]
    have heq :
        (((1 + (l : ℝ) * (1 / 2) : ℝ) : ℂ) + ((-51 / 5 : ℝ) : ℂ)) /
          (((1 + ((l : ℝ) + 1) * (1 / 2) : ℝ) : ℂ)) =
        (((1 + (l : ℝ) * (1 / 2) + (-51 / 5)) / (1 + ((l : ℝ) + 1) * (1 / 2)) : ℝ) : ℂ) := by
      push_cast; ring
    rw [heq, Complex.norm_real, Real.norm_eq_abs, abs_div, abs_of_pos hden_pos,
      one_lt_div hden_pos, abs_of_neg (by linarith)]
    linarith
  · have hprod :
        preNormModalGain 1 (1 / 2) ((-51 / 5 : ℝ) : ℂ) 8 =
          ((∏ l ∈ Finset.range 8,
            ((1 + (l : ℝ) * (1 / 2) + (-51 / 5)) / (1 + ((l : ℝ) + 1) * (1 / 2))) : ℝ) : ℂ) := by
      unfold preNormModalGain
      rw [Complex.ofReal_prod]
      refine Finset.prod_congr rfl fun l _ => ?_
      push_cast; ring
    rw [hprod, Complex.norm_real, Real.norm_eq_abs]
    simp only [Finset.prod_range_succ, Finset.range_zero, Finset.prod_empty, Nat.cast_zero,
      Nat.cast_one, Nat.cast_ofNat]
    norm_num

end Wave5THMF1.F1_1
