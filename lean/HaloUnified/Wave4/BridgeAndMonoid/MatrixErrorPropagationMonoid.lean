import Mathlib.Data.Matrix.Basic
import Mathlib.Analysis.Real.Sqrt
import Mathlib.Algebra.BigOperators.Ring.Finset
import Mathlib.Algebra.Field.GeomSum
import Mathlib.Tactic

/-!
# W4.4: Associative 3×3 Matrix Error-Propagation Monoid

Formalizes the algebraic and statistical foundations of mixed-precision error propagation:

1. **Faithful 3×3 Matrix Homomorphism (`ErrorTriplet`, `Phi`, `PhiHom`):**
   - `ErrorTriplet` encodes `(L, b, v)` (Lipschitz amplification `L`, coherent deterministic bias `b`,
     and independent martingale-difference stochastic-rounding variance `v`).
   - Composition `(L₂, b₂, v₂) ∘ (L₁, b₁, v₁) = (L₂ * L₁, L₂ * b₁ + b₂, L₂^2 * v₁ + v₂)`
     with identity `(1, 0, 0)`.
   - `Phi (L, b, v) = ![![L, 0, b], ![0, L^2, v], ![0, 0, 1]]` is an injective monoid homomorphism
     into `Matrix (Fin 3) (Fin 3) ℝ`, immediately certifying strict associativity and unitality.

2. **Exact `P`-Fold Looped-Core Power Law:**
   - Finite-sum form valid for all `L : ℝ`:
     `Phi (L, b, v) ^ P = Phi (L^P, b * ∑_{k<P} L^k, v * ∑_{k<P} (L^2)^k)`.
   - Unit-Lipschitz specialization (`L = 1`): `Phi (1, b, v) ^ P = Phi (1, P * b, P * v)`.
   - Non-unit closed form (`L ≠ 1, L ≠ -1`, in particular `0 ≤ L ∧ L ≠ 1`):
     `Phi (L, b, v) ^ P = Phi (L^P, b * (L^P - 1) / (L - 1), v * (L^(2*P) - 1) / (L^2 - 1))`.

3. **Soundness Refutation of `propagator.py:353`:**
   - Omitting `L_g^2` inside quadrature (`√(v₁ + v₂)` vs exact `√(L_g^2 * v₁ + v₂)`) strictly
     underestimates composed RMS error whenever `L_g > 1` and `v₁ > 0` (and strictly overestimates
     for contractive `0 ≤ L_g < 1`).
   - At Inkling-2's `L_g = 4.26` with `v₁ = v₂ = v > 0`, the exact ratio is `√(5000 / 47869)`,
     proving a strictly `> 67%` (in fact `∈ (67.68%, 67.69%)`) RMS underestimate and a `47869/5000 > 9.57×`
     variance underestimate.

4. **Finite-Probability-Space MSE Composition Soundness:**
   - On any finite probability space `FiniteProb N` (including uniform `Fin N`), proves:
     - `mse_composition_orthogonal`: for arbitrary nonlinear `L_g`-Lipschitz `g` and orthogonal `δ₂`,
       `E[err_total^2] ≤ (L_g * b₁ + b₂)^2 + (L_g^2 * v₁ + v₂)`.
     - `mse_composition_cond_mean_zero`: derives orthogonality from conditional mean-zero `δ₂` given `δ₁`.
     - `mse_composition_affine_uncorrelated`: for affine `g` with `|A| ≤ L_g` and uncorrelated `δ₁, δ₂`,
       preserves the full `(b, v)` triplet bounds inductively AND yields the exact MSE bound.
     - `mse_composition_nonlinear_rectification_counterexample`: formally proves why orthogonality
       (or bias preservation) cannot be weakened to mere zero covariance for nonlinear `g(u) = |u|`.
-/

namespace Wave4BridgeAndMonoid.ErrorMonoid

open Matrix BigOperators

/-! ### 1. `ErrorTriplet` and Faithful 3×3 Matrix Embedding -/

/-- Mixed-precision error-propagation triplet `(L, b, v)`:
- `L`: Lipschitz amplification factor (`L ≥ 0` for valid kernels),
- `b`: coherent deterministic bias bound (`b ≥ 0`),
- `v`: independent martingale-difference SR variance bound (`v ≥ 0`). -/
@[ext]
structure ErrorTriplet where
  L : ℝ
  b : ℝ
  v : ℝ

namespace ErrorTriplet

/-- Nonnegativity validity predicate for physical error envelopes. -/
def Valid (t : ErrorTriplet) : Prop :=
  0 ≤ t.L ∧ 0 ≤ t.b ∧ 0 ≤ t.v

/-- Sequential composition `t₂ ∘ t₁`: stage `t₁` followed by stage `t₂`. -/
def comp (t₂ t₁ : ErrorTriplet) : ErrorTriplet :=
  ⟨t₂.L * t₁.L, t₂.L * t₁.b + t₂.b, t₂.L ^ 2 * t₁.v + t₂.v⟩

/-- Identity error triplet `(1, 0, 0)`. -/
def id : ErrorTriplet :=
  ⟨1, 0, 0⟩

/-- Upper-triangular 3×3 matrix representation `Φ(L, b, v)`. -/
def Phi (t : ErrorTriplet) : Matrix (Fin 3) (Fin 3) ℝ :=
  !![t.L, 0, t.b; 0, t.L ^ 2, t.v; 0, 0, 1]

/-- `Φ` preserves sequential composition as exact 3×3 matrix multiplication. -/
theorem Phi_comp (t₂ t₁ : ErrorTriplet) :
    Phi (comp t₂ t₁) = Phi t₂ * Phi t₁ := by
  ext i j
  fin_cases i <;> fin_cases j <;> simp [Phi, comp, Matrix.mul_apply, Fin.sum_univ_three, mul_pow]

/-- `Φ` maps the identity triplet `(1, 0, 0)` to the 3×3 identity matrix `1`. -/
theorem Phi_id : Phi id = (1 : Matrix (Fin 3) (Fin 3) ℝ) := by
  ext i j
  fin_cases i <;> fin_cases j <;> simp [Phi, id]

/-- `Φ` is injective on all `ErrorTriplet`s (entries `(0,0)`, `(0,2)`, `(1,2)` recover `(L, b, v)`). -/
theorem Phi_injective : Function.Injective Phi := by
  intro t₁ t₂ h
  have hL : t₁.L = t₂.L := by
    have := congrFun (congrFun h 0) 0
    simpa [Phi] using this
  have hb : t₁.b = t₂.b := by
    have := congrFun (congrFun h 0) 2
    simpa [Phi] using this
  have hv : t₁.v = t₂.v := by
    have := congrFun (congrFun h 1) 2
    simpa [Phi] using this
  exact ErrorTriplet.ext hL hb hv

/-- `Φ` is injective on the nonnegative cone `{t | 0 ≤ t.L}`. -/
theorem Phi_injective_nonneg :
    Set.InjOn Phi {t : ErrorTriplet | 0 ≤ t.L} :=
  fun _ _ _ _ h => Phi_injective h

/-- Strict associativity of composition, derived directly from faithfulness of `Φ`
and matrix multiplication associativity. -/
theorem comp_assoc (t₃ t₂ t₁ : ErrorTriplet) :
    comp (comp t₃ t₂) t₁ = comp t₃ (comp t₂ t₁) := by
  apply Phi_injective
  rw [Phi_comp, Phi_comp, Phi_comp, Phi_comp, Matrix.mul_assoc]

/-- Left identity law, derived from faithfulness of `Φ`. -/
theorem id_comp (t : ErrorTriplet) : comp id t = t := by
  apply Phi_injective
  rw [Phi_comp, Phi_id, Matrix.one_mul]

/-- Right identity law, derived from faithfulness of `Φ`. -/
theorem comp_id (t : ErrorTriplet) : comp t id = t := by
  apply Phi_injective
  rw [Phi_comp, Phi_id, Matrix.mul_one]

/-- `ErrorTriplet` forms an associative unital `Monoid` under sequential composition. -/
instance : Monoid ErrorTriplet where
  mul := comp
  one := id
  mul_assoc := comp_assoc
  one_mul := id_comp
  mul_one := comp_id

@[simp] theorem mul_def (t₂ t₁ : ErrorTriplet) : t₂ * t₁ = comp t₂ t₁ := rfl
@[simp] theorem one_def : (1 : ErrorTriplet) = id := rfl

/-- Bundled faithful monoid homomorphism `Φ : ErrorTriplet →* Matrix (Fin 3) (Fin 3) ℝ`. -/
def PhiHom : ErrorTriplet →* Matrix (Fin 3) (Fin 3) ℝ where
  toFun := Phi
  map_one' := Phi_id
  map_mul' := Phi_comp

theorem PhiHom_injective : Function.Injective PhiHom := Phi_injective

theorem Valid_one : Valid (1 : ErrorTriplet) := by
  exact ⟨zero_le_one, le_refl 0, le_refl 0⟩

theorem Valid_mul {t₂ t₁ : ErrorTriplet} (h₂ : Valid t₂) (h₁ : Valid t₁) :
    Valid (t₂ * t₁) := by
  refine ⟨mul_nonneg h₂.1 h₁.1, ?_, ?_⟩
  · exact add_nonneg (mul_nonneg h₂.1 h₁.2.1) h₂.2.1
  · exact add_nonneg (mul_nonneg (sq_nonneg t₂.L) h₁.2.2) h₂.2.2

theorem Valid_pow {t : ErrorTriplet} (ht : Valid t) (P : ℕ) : Valid (t ^ P) := by
  induction P with
  | zero => simpa using Valid_one
  | succ P ih => rw [pow_succ]; exact Valid_mul ih ht

/-- Submonoid of physically valid (`L ≥ 0, b ≥ 0, v ≥ 0`) error triplets. -/
def ValidSubmonoid : Submonoid ErrorTriplet where
  carrier := {t | Valid t}
  one_mem' := Valid_one
  mul_mem' := fun h₂ h₁ => Valid_mul h₂ h₁

/-- Faithful monoid homomorphism restricted to the valid nonnegative cone. -/
def PhiHomValid : ValidSubmonoid →* Matrix (Fin 3) (Fin 3) ℝ :=
  PhiHom.comp ValidSubmonoid.subtype

theorem PhiHomValid_injective : Function.Injective PhiHomValid :=
  PhiHom_injective.comp Subtype.val_injective

/-- Action of `Φ(t)` on a state vector `![b₀, v₀, 1]` yields the propagated state
`![t.L * b₀ + t.b, t.L^2 * v₀ + t.v, 1]`. -/
theorem Phi_mulVec (t : ErrorTriplet) (b₀ v₀ : ℝ) :
    Phi t *ᵥ ![b₀, v₀, 1] = ![t.L * b₀ + t.b, t.L ^ 2 * v₀ + t.v, 1] := by
  ext i
  fin_cases i <;> simp [Phi, Matrix.mulVec, dotProduct, Fin.sum_univ_three]

/-! ### 2. Exact `P`-Fold Looped-Core Power Law -/

/-- Universal finite-sum power law in `ErrorTriplet`, valid for every `L : ℝ` and `P : ℕ`. -/
theorem pow_eq_sum (t : ErrorTriplet) (P : ℕ) :
    t ^ P = ⟨t.L ^ P, t.b * ∑ k ∈ Finset.range P, t.L ^ k,
      t.v * ∑ k ∈ Finset.range P, (t.L ^ 2) ^ k⟩ := by
  induction P with
  | zero =>
    ext <;> simp [id]
  | succ P ih =>
    rw [pow_succ, ih]
    ext
    · simp [comp, pow_succ]
    · simp only [mul_def, comp, Finset.sum_range_succ]
      ring
    · simp only [mul_def, comp, Finset.sum_range_succ]
      have hsq : (t.L ^ P) ^ 2 = (t.L ^ 2) ^ P := by rw [← pow_mul, ← pow_mul, mul_comm]
      rw [hsq]
      ring

/-- Universal finite-sum matrix power law: valid for all `L, b, v : ℝ` and `P : ℕ`. -/
theorem Phi_pow_sum (t : ErrorTriplet) (P : ℕ) :
    Phi t ^ P = Phi ⟨t.L ^ P, t.b * ∑ k ∈ Finset.range P, t.L ^ k,
      t.v * ∑ k ∈ Finset.range P, (t.L ^ 2) ^ k⟩ := by
  change PhiHom t ^ P = PhiHom _
  rw [← PhiHom.map_pow, pow_eq_sum]

/-- Unit-Lipschitz (`L = 1`) exact `P`-fold power law: linear bias growth `P * b`
and linear variance growth `P * v` (giving `√P` RMS growth for unbiased SR vs `P` for RTN). -/
theorem Phi_pow_one (b v : ℝ) (P : ℕ) :
    Phi ⟨1, b, v⟩ ^ P = Phi ⟨1, (P : ℝ) * b, (P : ℝ) * v⟩ := by
  rw [Phi_pow_sum]
  congr 1
  ext <;> simp [mul_comm]

/-- Non-unit closed-form `P`-fold looped-core power law for any `L ≠ 1` and `L ≠ -1`. -/
theorem Phi_pow_ne_one (L b v : ℝ) (P : ℕ) (hL1 : L ≠ 1) (hLm1 : L ≠ -1) :
    Phi ⟨L, b, v⟩ ^ P =
      Phi ⟨L ^ P, b * ((L ^ P - 1) / (L - 1)), v * ((L ^ (2 * P) - 1) / (L ^ 2 - 1))⟩ := by
  have hL2 : L ^ 2 ≠ 1 := by
    intro h
    have hfac : (L - 1) * (L + 1) = 0 := by nlinarith
    rcases mul_eq_zero.1 hfac with h1 | h2
    · exact hL1 (by linarith)
    · exact hLm1 (by linarith)
  rw [Phi_pow_sum]
  congr 1
  ext
  · rfl
  · dsimp only
    rw [geom_sum_eq hL1]
  · dsimp only
    rw [geom_sum_eq hL2, ← pow_mul]

/-- Closed-form `P`-fold looped-core power law for physical nonnegative Lipschitz `0 ≤ L`, `L ≠ 1`. -/
theorem Phi_pow_nonneg_ne_one (L b v : ℝ) (P : ℕ) (hL0 : 0 ≤ L) (hL1 : L ≠ 1) :
    Phi ⟨L, b, v⟩ ^ P =
      Phi ⟨L ^ P, b * (L ^ P - 1) / (L - 1), v * (L ^ (2 * P) - 1) / (L ^ 2 - 1)⟩ := by
  have hLm1 : L ≠ -1 := by linarith
  rw [Phi_pow_ne_one L b v P hL1 hLm1]
  congr 1
  ext <;> dsimp only <;> ring

/-- Exact RTN vs Keyed-SR amplification comparison at unit Lipschitz `L = 1` over `P` layers:
deterministic RTN (`b = u, v = 0`) accumulates RMS `P * u` while unbiased Keyed-SR
(`b = 0, v = u^2`) accumulates RMS `√P * u`, strictly smaller for every `P ≥ 2`. -/
theorem unit_lipschitz_rtn_vs_sr (u : ℝ) (hu : 0 < u) (P : ℕ) (hP : 2 ≤ P) :
    let tRTN := (⟨1, u, 0⟩ : ErrorTriplet) ^ P
    let tSR := (⟨1, 0, u ^ 2⟩ : ErrorTriplet) ^ P
    Real.sqrt (tSR.b ^ 2 + tSR.v) = Real.sqrt P * u ∧
    Real.sqrt (tRTN.b ^ 2 + tRTN.v) = (P : ℝ) * u ∧
    Real.sqrt (tSR.b ^ 2 + tSR.v) < Real.sqrt (tRTN.b ^ 2 + tRTN.v) := by
  have hPpos : (0 : ℝ) < P := by exact_mod_cast (by omega : 0 < P)
  have hPgt1 : (1 : ℝ) < P := by exact_mod_cast (by omega : 1 < P)
  have hSR : ((⟨1, 0, u ^ 2⟩ : ErrorTriplet) ^ P) = ⟨1, 0, (P : ℝ) * u ^ 2⟩ := by
    rw [pow_eq_sum]; ext <;> simp [mul_comm]
  have hRTN : ((⟨1, u, 0⟩ : ErrorTriplet) ^ P) = ⟨1, (P : ℝ) * u, 0⟩ := by
    rw [pow_eq_sum]; ext <;> simp [mul_comm]
  dsimp only
  rw [hSR, hRTN]
  have h1 : Real.sqrt (0 ^ 2 + (P : ℝ) * u ^ 2) = Real.sqrt P * u := by
    rw [zero_pow (by norm_num), zero_add, Real.sqrt_mul (le_of_lt hPpos), Real.sqrt_sq (le_of_lt hu)]
  have h2 : Real.sqrt (((P : ℝ) * u) ^ 2 + 0) = (P : ℝ) * u := by
    rw [add_zero, Real.sqrt_sq (mul_nonneg (le_of_lt hPpos) (le_of_lt hu))]
  refine ⟨h1, h2, ?_⟩
  rw [h1, h2]
  have hsqrt_lt : Real.sqrt P < (P : ℝ) := by
    have hsq : Real.sqrt P ^ 2 < (P : ℝ) ^ 2 := by
      rw [Real.sq_sqrt (le_of_lt hPpos)]
      nlinarith
    nlinarith [Real.sqrt_nonneg P]
  exact mul_lt_mul_of_pos_right hsqrt_lt hu

end ErrorTriplet

/-! ### 3. Soundness Refutation of `propagator.py:353` -/

/-- Buggy quadrature formula in `halo_contracts/graph/propagator.py:353`:
omits the `L_g^2` amplification factor on the upstream variance `v₁`. -/
noncomputable def rmsBuggy (v₁ v₂ : ℝ) : ℝ :=
  Real.sqrt (v₁ + v₂)

/-- Exact monoid quadrature RMS for unbiased sequential composition `(L_g, 0, v₂) ∘ (L_f, 0, v₁)`. -/
noncomputable def rmsExact (L_g v₁ v₂ : ℝ) : ℝ :=
  Real.sqrt (L_g ^ 2 * v₁ + v₂)

/-- **Soundness Refutation (`propagator_bug_strict_underestimate`):**
Whenever stage `g` is expansive (`L_g > 1`) and stage `f` has positive variance (`v₁ > 0`),
`propagator.py:353` strictly underestimates the true composed RMS error. -/
theorem propagator_bug_strict_underestimate (L_g v₁ v₂ : ℝ)
    (hL : 1 < L_g) (hv₁ : 0 < v₁) (hv₂ : 0 ≤ v₂) :
    rmsBuggy v₁ v₂ < rmsExact L_g v₁ v₂ := by
  unfold rmsBuggy rmsExact
  apply Real.sqrt_lt_sqrt (by linarith)
  have hL2 : 1 < L_g ^ 2 := by nlinarith
  nlinarith

/-- For contractive stages (`0 ≤ L_g < 1`), `propagator.py:353` strictly overestimates RMS error. -/
theorem propagator_bug_contractive_overestimate (L_g v₁ v₂ : ℝ)
    (hL0 : 0 ≤ L_g) (hL1 : L_g < 1) (hv₁ : 0 < v₁) (hv₂ : 0 ≤ v₂) :
    rmsExact L_g v₁ v₂ < rmsBuggy v₁ v₂ := by
  unfold rmsBuggy rmsExact
  apply Real.sqrt_lt_sqrt (by nlinarith)
  have hL2 : L_g ^ 2 < 1 := by nlinarith
  nlinarith

/-- At `L_g = 1`, the buggy and exact formulas coincide. -/
theorem propagator_bug_unit_exact (v₁ v₂ : ℝ) :
    rmsBuggy v₁ v₂ = rmsExact 1 v₁ v₂ := by
  unfold rmsBuggy rmsExact
  simp

/-- Inkling-2 loop Lipschitz constant `L_g = 4.26 = 426 / 100`. -/
noncomputable def L_inkling2 : ℝ := (426 : ℝ) / 100

/-- Exact rational variance ratio at Inkling-2's `L_g = 4.26` with equal stage variances `v₁ = v₂ = v > 0`:
exact variance is `47869 / 5000 > 9.57` times the buggy variance. -/
theorem propagator_bug_inkling2_variance_ratio (v : ℝ) (hv : 0 < v) :
    (L_inkling2 ^ 2 * v + v) / (v + v) = (47869 : ℝ) / 5000 ∧
    (47869 : ℝ) / 5000 > (957 : ℝ) / 100 := by
  constructor
  · unfold L_inkling2
    have hvne : v ≠ 0 := ne_of_gt hv
    field_simp
    norm_num
  · norm_num

/-- Exact closed-form RMS ratio at Inkling-2's `L_g = 4.26` with `v₁ = v₂ = v > 0`. -/
theorem propagator_bug_inkling2_exact_ratio (v : ℝ) (hv : 0 < v) :
    rmsBuggy v v / rmsExact L_inkling2 v v = Real.sqrt ((5000 : ℝ) / 47869) := by
  unfold rmsBuggy rmsExact L_inkling2
  have h1 : v + v = 2 * v := by ring
  have h2 : ((426 : ℝ) / 100) ^ 2 * v + v = ((47869 : ℝ) / 2500) * v := by ring
  rw [h1, h2]
  rw [Real.sqrt_mul (by norm_num : (0 : ℝ) ≤ 2),
      Real.sqrt_mul (by norm_num : (0 : ℝ) ≤ 47869 / 2500)]
  have hsqrtv : Real.sqrt v ≠ 0 := ne_of_gt (Real.sqrt_pos.2 hv)
  rw [mul_div_mul_right _ _ hsqrtv, ← Real.sqrt_div (by norm_num : (0 : ℝ) ≤ 2)]
  congr 1
  norm_num

/-- **Inkling-2 Quantitative Soundness Refutation (`> 67%` underestimate):**
At `L_g = 4.26` and equal stage variances `v₁ = v₂ = v > 0`, `propagator.py:353`
underestimates the true composed RMS error by strictly more than `67%`
(in fact strictly between `67.68%` and `67.69%`). -/
theorem propagator_bug_inkling2_underestimate_gt_67pct (v : ℝ) (hv : 0 < v) :
    let relErr := (rmsExact L_inkling2 v v - rmsBuggy v v) / rmsExact L_inkling2 v v
    (67 : ℝ) / 100 < relErr ∧ (6768 : ℝ) / 10000 < relErr ∧ relErr < (6769 : ℝ) / 10000 := by
  have hexact_pos : 0 < rmsExact L_inkling2 v v := by
    unfold rmsExact L_inkling2
    apply Real.sqrt_pos.2
    positivity
  have hrel : (rmsExact L_inkling2 v v - rmsBuggy v v) / rmsExact L_inkling2 v v =
      1 - Real.sqrt ((5000 : ℝ) / 47869) := by
    rw [sub_div, div_self (ne_of_gt hexact_pos), propagator_bug_inkling2_exact_ratio v hv]
  dsimp only
  rw [hrel]
  have hsq_lt_3232 : Real.sqrt ((5000 : ℝ) / 47869) < (3232 : ℝ) / 10000 := by
    rw [Real.sqrt_lt' (by norm_num : (0 : ℝ) < 3232 / 10000)]
    norm_num
  have hsq_gt_3231 : (3231 : ℝ) / 10000 < Real.sqrt ((5000 : ℝ) / 47869) := by
    rw [Real.lt_sqrt (by norm_num : (0 : ℝ) ≤ 3231 / 10000)]
    norm_num
  refine ⟨by linarith, by linarith, by linarith⟩

/-! ### 4. Finite-Probability-Space MSE Composition Soundness -/

/-- A discrete probability distribution on `Fin N`. -/
structure FiniteProb (N : ℕ) where
  w : Fin N → ℝ
  nonneg : ∀ ω, 0 ≤ w ω
  sum_one : ∑ ω : Fin N, w ω = 1

namespace FiniteProb

/-- Uniform probability distribution on `Fin N` (for `N > 0`). -/
noncomputable def uniform (N : ℕ) (hN : 0 < N) : FiniteProb N where
  w := fun _ => (N : ℝ)⁻¹
  nonneg := fun _ => inv_nonneg.2 (Nat.cast_nonneg N)
  sum_one := by
    have hN0 : (N : ℝ) ≠ 0 := Nat.cast_ne_zero.2 (Nat.ne_of_gt hN)
    simp [hN0]

/-- Expectation `E[X]`. -/
def exp {N : ℕ} (P : FiniteProb N) (X : Fin N → ℝ) : ℝ :=
  ∑ ω : Fin N, P.w ω * X ω

/-- Second moment / Mean Squared Error `E[X^2]`. -/
def mse {N : ℕ} (P : FiniteProb N) (X : Fin N → ℝ) : ℝ :=
  P.exp (fun ω => (X ω) ^ 2)

/-- Variance `Var(X) = E[(X - E[X])^2]`. -/
def var {N : ℕ} (P : FiniteProb N) (X : Fin N → ℝ) : ℝ :=
  P.exp (fun ω => (X ω - P.exp X) ^ 2)

/-- Covariance `Cov(X, Y) = E[(X - E[X])(Y - E[Y])]`. -/
def cov {N : ℕ} (P : FiniteProb N) (X Y : Fin N → ℝ) : ℝ :=
  P.exp (fun ω => (X ω - P.exp X) * (Y ω - P.exp Y))

theorem exp_const {N : ℕ} (P : FiniteProb N) (c : ℝ) :
    P.exp (fun _ => c) = c := by
  unfold exp
  rw [← Finset.sum_mul, P.sum_one, one_mul]

theorem exp_add {N : ℕ} (P : FiniteProb N) (X Y : Fin N → ℝ) :
    P.exp (fun ω => X ω + Y ω) = P.exp X + P.exp Y := by
  unfold exp
  simp_rw [mul_add, Finset.sum_add_distrib]

theorem exp_sub {N : ℕ} (P : FiniteProb N) (X Y : Fin N → ℝ) :
    P.exp (fun ω => X ω - Y ω) = P.exp X - P.exp Y := by
  unfold exp
  simp_rw [mul_sub, Finset.sum_sub_distrib]

theorem exp_smul {N : ℕ} (P : FiniteProb N) (c : ℝ) (X : Fin N → ℝ) :
    P.exp (fun ω => c * X ω) = c * P.exp X := by
  unfold exp
  rw [Finset.mul_sum]
  apply Finset.sum_congr rfl
  intro ω _
  ring

theorem exp_mono {N : ℕ} (P : FiniteProb N) {X Y : Fin N → ℝ} (h : ∀ ω, X ω ≤ Y ω) :
    P.exp X ≤ P.exp Y := by
  unfold exp
  apply Finset.sum_le_sum
  intro ω _
  exact mul_le_mul_of_nonneg_left (h ω) (P.nonneg ω)

theorem exp_nonneg {N : ℕ} (P : FiniteProb N) {X : Fin N → ℝ} (h : ∀ ω, 0 ≤ X ω) :
    0 ≤ P.exp X := by
  have h0 : P.exp (fun _ => 0) = 0 := P.exp_const 0
  rw [← h0]
  exact P.exp_mono h

/-- Exact bias-variance decomposition: `E[X^2] = (E[X])^2 + Var(X)`. -/
theorem mse_eq_sq_exp_add_var {N : ℕ} (P : FiniteProb N) (X : Fin N → ℝ) :
    P.mse X = (P.exp X) ^ 2 + P.var X := by
  unfold mse var
  have h1 : (fun ω => (X ω - P.exp X) ^ 2) =
      (fun ω => (X ω) ^ 2 - 2 * P.exp X * X ω + (P.exp X) ^ 2) := by
    ext ω; ring
  rw [h1, P.exp_add, P.exp_sub, P.exp_smul, P.exp_const]
  ring

/-- Covariance identity: `Cov(X, Y) = E[X Y] - E[X] E[Y]`. -/
theorem cov_eq {N : ℕ} (P : FiniteProb N) (X Y : Fin N → ℝ) :
    P.cov X Y = P.exp (fun ω => X ω * Y ω) - P.exp X * P.exp Y := by
  unfold cov
  have h1 : (fun ω => (X ω - P.exp X) * (Y ω - P.exp Y)) =
      (fun ω => X ω * Y ω - P.exp X * Y ω - P.exp Y * X ω + P.exp X * P.exp Y) := by
    ext ω; ring
  rw [h1, P.exp_add, P.exp_sub, P.exp_sub, P.exp_smul, P.exp_smul, P.exp_const]
  ring

theorem mse_add {N : ℕ} (P : FiniteProb N) (X Y : Fin N → ℝ) :
    P.mse (fun ω => X ω + Y ω) =
      P.mse X + 2 * P.exp (fun ω => X ω * Y ω) + P.mse Y := by
  unfold mse
  have h1 : (fun ω => (X ω + Y ω) ^ 2) =
      (fun ω => (X ω) ^ 2 + 2 * (X ω * Y ω) + (Y ω) ^ 2) := by
    ext ω; ring
  rw [h1, P.exp_add, P.exp_add, P.exp_smul]

theorem var_add {N : ℕ} (P : FiniteProb N) (X Y : Fin N → ℝ) :
    P.var (fun ω => X ω + Y ω) = P.var X + 2 * P.cov X Y + P.var Y := by
  have h1 := P.mse_eq_sq_exp_add_var (fun ω => X ω + Y ω)
  have h2 := P.mse_eq_sq_exp_add_var X
  have h3 := P.mse_eq_sq_exp_add_var Y
  have h4 := P.mse_add X Y
  have h5 := P.exp_add X Y
  have h6 := P.cov_eq X Y
  rw [h5] at h1
  linarith

theorem var_smul {N : ℕ} (P : FiniteProb N) (c : ℝ) (X : Fin N → ℝ) :
    P.var (fun ω => c * X ω) = c ^ 2 * P.var X := by
  unfold var
  rw [P.exp_smul]
  have h1 : (fun ω => (c * X ω - c * P.exp X) ^ 2) =
      (fun ω => c ^ 2 * (X ω - P.exp X) ^ 2) := by
    ext ω; ring
  rw [h1, P.exp_smul]

theorem cov_smul_left {N : ℕ} (P : FiniteProb N) (c : ℝ) (X Y : Fin N → ℝ) :
    P.cov (fun ω => c * X ω) Y = c * P.cov X Y := by
  rw [P.cov_eq, P.cov_eq, P.exp_smul]
  have h1 : (fun ω => c * X ω * Y ω) = (fun ω => c * (X ω * Y ω)) := by ext ω; ring
  rw [h1, P.exp_smul]
  ring

/-- Conditional mean-zero `E[δ₂ | δ₁ = y] = 0` for every fiber `y` implies exact orthogonality
`E[h(δ₁) * δ₂] = 0` for any measurable/arbitrary function `h : ℝ → ℝ` (and `E[δ₂] = 0`). -/
theorem exp_mul_eq_zero_of_cond_mean_zero {N : ℕ} (P : FiniteProb N)
    (δ₁ δ₂ : Fin N → ℝ) (h : ℝ → ℝ)
    (hcond : ∀ y : ℝ, ∑ ω ∈ Finset.univ.filter (fun ω => δ₁ ω = y), P.w ω * δ₂ ω = 0) :
    P.exp (fun ω => h (δ₁ ω) * δ₂ ω) = 0 := by
  classical
  unfold exp
  rw [← Finset.sum_fiberwise_of_maps_to (t := Finset.univ.image δ₁) (g := δ₁)
      (fun ω hω => Finset.mem_image_of_mem δ₁ hω)]
  apply Finset.sum_eq_zero
  intro y _
  have hrewrite :
      ∑ ω ∈ Finset.univ.filter (fun ω => δ₁ ω = y), P.w ω * (h (δ₁ ω) * δ₂ ω) =
      h y * ∑ ω ∈ Finset.univ.filter (fun ω => δ₁ ω = y), P.w ω * δ₂ ω := by
    rw [Finset.mul_sum]
    apply Finset.sum_congr rfl
    intro ω hω
    have hδ : δ₁ ω = y := (Finset.mem_filter.1 hω).2
    rw [hδ]
    ring
  rw [hrewrite, hcond y, mul_zero]

/-- **Theorem W4.4-MSE1 (`mse_composition_orthogonal`):**
For any two-stage composition `g(f(x) + δ₁) + δ₂` on a finite probability space `FiniteProb N`
where `g` is `L_g`-Lipschitz, `|E[δᵢ]| ≤ bᵢ`, `Var(δᵢ) ≤ vᵢ`, and `δ₂` is orthogonal to
`g(f(x) + δ₁) - g(f(x))`, the composed MSE satisfies the exact `ErrorTriplet` monoid bound:
`E[(err_total)^2] ≤ (L_g * b₁ + b₂)^2 + (L_g^2 * v₁ + v₂)`. -/
theorem mse_composition_orthogonal {N : ℕ} (P : FiniteProb N)
    (f g : ℝ → ℝ) (x L_g b₁ v₁ b₂ v₂ : ℝ) (δ₁ δ₂ : Fin N → ℝ)
    (hL : 0 ≤ L_g) (hb₁ : 0 ≤ b₁) (hb₂ : 0 ≤ b₂)
    (hLip : ∀ u v, |g u - g v| ≤ L_g * |u - v|)
    (hE1 : |P.exp δ₁| ≤ b₁) (hV1 : P.var δ₁ ≤ v₁)
    (hE2 : |P.exp δ₂| ≤ b₂) (hV2 : P.var δ₂ ≤ v₂)
    (hOrth : P.exp (fun ω => (g (f x + δ₁ ω) - g (f x)) * δ₂ ω) = 0) :
    let err_total : Fin N → ℝ := fun ω => (g (f x + δ₁ ω) + δ₂ ω) - g (f x)
    P.mse err_total ≤ (L_g * b₁ + b₂) ^ 2 + (L_g ^ 2 * v₁ + v₂) := by
  let err₁ : Fin N → ℝ := fun ω => g (f x + δ₁ ω) - g (f x)
  have herr_eq : (fun ω => (g (f x + δ₁ ω) + δ₂ ω) - g (f x)) = (fun ω => err₁ ω + δ₂ ω) := by
    ext ω; dsimp [err₁]; ring
  dsimp only
  rw [herr_eq, P.mse_add err₁ δ₂, hOrth]
  have h1_pointwise : ∀ ω, (err₁ ω) ^ 2 ≤ L_g ^ 2 * (δ₁ ω) ^ 2 := by
    intro ω
    have hlip := hLip (f x + δ₁ ω) (f x)
    have hsub : f x + δ₁ ω - f x = δ₁ ω := by ring
    rw [hsub] at hlip
    have habs : |err₁ ω| ≤ L_g * |δ₁ ω| := hlip
    have hsq : |err₁ ω| ^ 2 ≤ (L_g * |δ₁ ω|) ^ 2 := by
      nlinarith [abs_nonneg (err₁ ω), mul_nonneg hL (abs_nonneg (δ₁ ω))]
    simpa [mul_pow, sq_abs] using hsq
  have h1 : P.mse err₁ ≤ L_g ^ 2 * P.mse δ₁ := by
    calc P.mse err₁
        ≤ P.exp (fun ω => L_g ^ 2 * (δ₁ ω) ^ 2) := P.exp_mono h1_pointwise
      _ = L_g ^ 2 * P.mse δ₁ := P.exp_smul (L_g ^ 2) (fun ω => (δ₁ ω) ^ 2)
  have hE1sq : (P.exp δ₁) ^ 2 ≤ b₁ ^ 2 := by
    have : |P.exp δ₁| ^ 2 ≤ b₁ ^ 2 := by nlinarith [abs_nonneg (P.exp δ₁)]
    simpa [sq_abs] using this
  have hE2sq : (P.exp δ₂) ^ 2 ≤ b₂ ^ 2 := by
    have : |P.exp δ₂| ^ 2 ≤ b₂ ^ 2 := by nlinarith [abs_nonneg (P.exp δ₂)]
    simpa [sq_abs] using this
  have hmse1 : P.mse δ₁ ≤ b₁ ^ 2 + v₁ := by
    rw [P.mse_eq_sq_exp_add_var]; linarith
  have hmse2 : P.mse δ₂ ≤ b₂ ^ 2 + v₂ := by
    rw [P.mse_eq_sq_exp_add_var]; linarith
  have h1' : P.mse err₁ ≤ L_g ^ 2 * (b₁ ^ 2 + v₁) :=
    le_trans h1 (mul_le_mul_of_nonneg_left hmse1 (sq_nonneg L_g))
  have hcross : 0 ≤ 2 * (L_g * b₁) * b₂ := by positivity
  nlinarith

/-- **Theorem W4.4-MSE2 (`mse_composition_cond_mean_zero`):**
Same exact bound when `δ₂` is conditionally mean-zero given `δ₁`
(every fiber `{ω | δ₁ ω = y}` satisfies `∑_{δ₁ ω = y} w(ω) δ₂(ω) = 0`), as in keyed stochastic
rounding (THM-H10 / THM-I3). -/
theorem mse_composition_cond_mean_zero {N : ℕ} (P : FiniteProb N)
    (f g : ℝ → ℝ) (x L_g b₁ v₁ b₂ v₂ : ℝ) (δ₁ δ₂ : Fin N → ℝ)
    (hL : 0 ≤ L_g) (hb₁ : 0 ≤ b₁) (hb₂ : 0 ≤ b₂)
    (hLip : ∀ u v, |g u - g v| ≤ L_g * |u - v|)
    (hE1 : |P.exp δ₁| ≤ b₁) (hV1 : P.var δ₁ ≤ v₁) (hV2 : P.var δ₂ ≤ v₂)
    (hcond : ∀ y : ℝ, ∑ ω ∈ Finset.univ.filter (fun ω => δ₁ ω = y), P.w ω * δ₂ ω = 0) :
    let err_total : Fin N → ℝ := fun ω => (g (f x + δ₁ ω) + δ₂ ω) - g (f x)
    P.mse err_total ≤ (L_g * b₁ + b₂) ^ 2 + (L_g ^ 2 * v₁ + v₂) := by
  have hOrth : P.exp (fun ω => (g (f x + δ₁ ω) - g (f x)) * δ₂ ω) = 0 :=
    P.exp_mul_eq_zero_of_cond_mean_zero δ₁ δ₂ (fun u => g (f x + u) - g (f x)) hcond
  have hE2_zero : P.exp δ₂ = 0 := by
    have := P.exp_mul_eq_zero_of_cond_mean_zero δ₁ δ₂ (fun _ => 1) hcond
    simpa using this
  have hE2 : |P.exp δ₂| ≤ b₂ := by rw [hE2_zero, abs_zero]; exact hb₂
  exact P.mse_composition_orthogonal f g x L_g b₁ v₁ b₂ v₂ δ₁ δ₂
    hL hb₁ hb₂ hLip hE1 hV1 hE2 hV2 hOrth

/-- **Theorem W4.4-MSE3 (`mse_composition_affine_uncorrelated`):**
For an affine/linearized stage `g(u) = A * u + c` with `|A| ≤ L_g` and uncorrelated perturbations
`Cov(δ₁, δ₂) = 0` (allowing arbitrary nonzero deterministic biases `b₁, b₂ ≥ 0`), composition
preserves BOTH `ErrorTriplet` invariants inductively (`|E[err_total]| ≤ (t₂ * t₁).b` and
`Var(err_total) ≤ (t₂ * t₁).v`), and hence satisfies the exact composed MSE bound. -/
theorem mse_composition_affine_uncorrelated {N : ℕ} (P : FiniteProb N)
    (f : ℝ → ℝ) (x A c L_f L_g b₁ v₁ b₂ v₂ : ℝ) (δ₁ δ₂ : Fin N → ℝ)
    (hA : |A| ≤ L_g)
    (hE1 : |P.exp δ₁| ≤ b₁) (hV1 : P.var δ₁ ≤ v₁)
    (hE2 : |P.exp δ₂| ≤ b₂) (hV2 : P.var δ₂ ≤ v₂)
    (hCov : P.cov δ₁ δ₂ = 0) :
    let g : ℝ → ℝ := fun u => A * u + c
    let err_total : Fin N → ℝ := fun ω => (g (f x + δ₁ ω) + δ₂ ω) - g (f x)
    let tComp : ErrorTriplet := ErrorTriplet.mk L_g b₂ v₂ * ErrorTriplet.mk L_f b₁ v₁
    |P.exp err_total| ≤ tComp.b ∧
    P.var err_total ≤ tComp.v ∧
    P.mse err_total ≤ tComp.b ^ 2 + tComp.v := by
  have herr : (fun ω => (A * (f x + δ₁ ω) + c + δ₂ ω) - (A * f x + c)) =
      (fun ω => A * δ₁ ω + δ₂ ω) := by
    ext ω; ring
  have hL : 0 ≤ L_g := le_trans (abs_nonneg A) hA
  have hAsq : A ^ 2 ≤ L_g ^ 2 := by
    have : |A| ^ 2 ≤ L_g ^ 2 := by nlinarith [abs_nonneg A]
    simpa [sq_abs] using this
  have hvar1_nonneg : 0 ≤ P.var δ₁ := P.exp_nonneg (fun ω => sq_nonneg _)
  dsimp only [ErrorTriplet.mul_def, ErrorTriplet.comp]
  rw [herr]
  have hBias : |P.exp (fun ω => A * δ₁ ω + δ₂ ω)| ≤ L_g * b₁ + b₂ := by
    rw [P.exp_add, P.exp_smul]
    calc |A * P.exp δ₁ + P.exp δ₂|
        ≤ |A * P.exp δ₁| + |P.exp δ₂| := abs_add_le _ _
      _ = |A| * |P.exp δ₁| + |P.exp δ₂| := by rw [abs_mul]
      _ ≤ L_g * b₁ + b₂ := by
          have hmul : |A| * |P.exp δ₁| ≤ L_g * b₁ :=
            mul_le_mul hA hE1 (abs_nonneg _) hL
          linarith
  have hVar : P.var (fun ω => A * δ₁ ω + δ₂ ω) ≤ L_g ^ 2 * v₁ + v₂ := by
    rw [P.var_add, P.var_smul, P.cov_smul_left, hCov, mul_zero, mul_zero, add_zero]
    have hmul : A ^ 2 * P.var δ₁ ≤ L_g ^ 2 * v₁ :=
      mul_le_mul hAsq hV1 hvar1_nonneg (sq_nonneg L_g)
    linarith
  refine ⟨hBias, hVar, ?_⟩
  rw [P.mse_eq_sq_exp_add_var]
  have hBsq : (P.exp (fun ω => A * δ₁ ω + δ₂ ω)) ^ 2 ≤ (L_g * b₁ + b₂) ^ 2 := by
    have hb1 : 0 ≤ b₁ := le_trans (abs_nonneg _) hE1
    have hb2 : 0 ≤ b₂ := le_trans (abs_nonneg _) hE2
    have : |P.exp (fun ω => A * δ₁ ω + δ₂ ω)| ^ 2 ≤ (L_g * b₁ + b₂) ^ 2 := by
      nlinarith [abs_nonneg (P.exp (fun ω => A * δ₁ ω + δ₂ ω))]
    simpa [sq_abs] using this
  linarith

/-- **Necessity Witness (`mse_composition_nonlinear_rectification_counterexample`):**
For nonlinear `1`-Lipschitz `g(u) = |u|`, independent zero-mean `δ₁ ∈ {-1, +1}` (`b₁ = 0, v₁ = 1`)
and deterministic `δ₂ = 1` (`b₂ = 1, v₂ = 0`) have zero covariance `Cov(err₁, δ₂) = 0`, yet
rectification creates a coherent bias `err₁ = |δ₁| = 1`, yielding `E[err_total^2] = 4 > 2`.
This formally certifies that orthogonality (`E[err₁ * δ₂] = 0`) or linearity/bias-preservation
is genuinely required for `mse_composition_orthogonal`. -/
theorem mse_composition_nonlinear_rectification_counterexample :
    let P := FiniteProb.uniform 2 (by norm_num)
    let g : ℝ → ℝ := fun u => |u|
    let δ₁ : Fin 2 → ℝ := ![-1, 1]
    let δ₂ : Fin 2 → ℝ := ![1, 1]
    let err₁ : Fin 2 → ℝ := fun ω => g (0 + δ₁ ω) - g 0
    let err_total : Fin 2 → ℝ := fun ω => (g (0 + δ₁ ω) + δ₂ ω) - g 0
    (∀ u v, |g u - g v| ≤ 1 * |u - v|) ∧
    |P.exp δ₁| ≤ 0 ∧ P.var δ₁ ≤ 1 ∧
    |P.exp δ₂| ≤ 1 ∧ P.var δ₂ ≤ 0 ∧
    P.cov err₁ δ₂ = 0 ∧
    P.mse err_total = 4 ∧
    ((1 : ℝ) * 0 + 1) ^ 2 + ((1 : ℝ) ^ 2 * 1 + 0) < P.mse err_total := by
  dsimp only
  refine ⟨?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_⟩
  · intro u v
    rw [one_mul]
    exact abs_abs_sub_abs_le_abs_sub u v
  · simp [FiniteProb.exp, FiniteProb.uniform, Fin.sum_univ_two]
  · simp [FiniteProb.var, FiniteProb.exp, FiniteProb.uniform, Fin.sum_univ_two]
    norm_num
  · simp [FiniteProb.exp, FiniteProb.uniform, Fin.sum_univ_two]
    norm_num
  · simp [FiniteProb.var, FiniteProb.exp, FiniteProb.uniform, Fin.sum_univ_two]
    norm_num
  · simp [FiniteProb.cov, FiniteProb.exp, FiniteProb.uniform, Fin.sum_univ_two]
    norm_num
  · simp [FiniteProb.mse, FiniteProb.exp, FiniteProb.uniform, Fin.sum_univ_two]
    norm_num
  · simp [FiniteProb.mse, FiniteProb.exp, FiniteProb.uniform, Fin.sum_univ_two]
    norm_num

end FiniteProb

end Wave4BridgeAndMonoid.ErrorMonoid
