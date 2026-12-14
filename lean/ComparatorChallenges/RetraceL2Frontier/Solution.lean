import Mathlib

/-!
# Retrace / Trace-Cut `ℓ2(d_π)` Contraction Frontier

Sharp uniform `ℓ2(d)` contraction thresholds for the finite-horizon off-policy trace-cut
operator `T_c V = V + ∑_{t < L} (γ P_c)^t (b + γ P V - V)` on a finite state space `Fin S`,
where `P` is a row-stochastic target Bellman transition kernel, `0 ≤ P_c ≤ P` is any admissible
trace-cut kernel, and `d` satisfies `d ᵥ* P = d`.

Important modeling scope:
- The weighting `d` is the stationary distribution `d = d_π` of the target Bellman kernel `P`
  (`d ᵥ* P = d`), NOT an arbitrary off-policy behavior distribution `d_μ`.
- Contrasting with Touati et al. (ICML 2018), who showed divergence of Retrace under linear
  function approximation (`Π_d T_c`), these theorems show that the pure tabular trace-cut
  operator `T_c` itself already fails `ℓ2(d_π)` contraction as soon as `∑_{t=1}^L γ^{2t} ≥ 1`
  (giving strict contraction for each fixed finite horizon `L ≥ 1` iff `2 γ² ≤ 1`, i.e.,
  `|γ| ≤ 1 / √2`, where `ρ_L = √(1 - 2^{-L}) → 1` at `|γ| = 1 / √2`; a single horizon-uniform
  contraction factor `ρ < 1` across all `L` requires the strict inequality `2 γ² < 1`), while
  remaining a `γ`-contraction in unweighted `ℓ∞` for every admissible cut.
-/

namespace ComparatorChallenges.RetraceL2Frontier

open Matrix

noncomputable section

/-- Row-stochasticity of a transition kernel `P` on `Fin S`. -/
def IsStochastic {S : ℕ} (P : Matrix (Fin S) (Fin S) ℝ) : Prop :=
  (∀ s s', 0 ≤ P s s') ∧ ∀ s, ∑ s', P s s' = 1

/-- Admissible trace-cut kernel: `0 ≤ Pc ≤ P` entrywise (equivalently `Pc = c ∘ P` with
    trace-cut weights `c s s' ∈ [0, 1]`). -/
def IsCut {S : ℕ} (P Pc : Matrix (Fin S) (Fin S) ℝ) : Prop :=
  ∀ s s', 0 ≤ Pc s s' ∧ Pc s s' ≤ P s s'

/-- Multi-step trace-cut operator `T_c V = V + ∑_{t < L} (γ Pc)^t (b + γ P V - V)`. -/
def traceCutOp {S : ℕ} (γ : ℝ) (P Pc : Matrix (Fin S) (Fin S) ℝ) (L : ℕ) (b V : Fin S → ℝ) :
    Fin S → ℝ :=
  V + ∑ t ∈ Finset.range L, ((γ • Pc) ^ t) *ᵥ (b + γ • (P *ᵥ V) - V)

/-- Squared `d`-weighted `ℓ2` norm `‖V‖²_{2,d} = ∑_s d s * V s ^ 2`. -/
def sqNorm {S : ℕ} (d V : Fin S → ℝ) : ℝ :=
  ∑ s, d s * V s ^ 2

/-- The `d`-weighted `ℓ2` norm `‖V‖_{2,d} = √(∑_s d s * V s ^ 2)`. -/
def l2Norm {S : ℕ} (d V : Fin S → ℝ) : ℝ :=
  Real.sqrt (sqNorm d V)

/-- Lipschitz predicate for `F` in the `d`-weighted `ℓ2` norm. -/
def IsL2Lipschitz {S : ℕ} (d : Fin S → ℝ) (ρ : ℝ) (F : (Fin S → ℝ) → (Fin S → ℝ)) : Prop :=
  ∀ V1 V2, l2Norm d (F V1 - F V2) ≤ ρ * l2Norm d (V1 - V2)

/-- The `u`-weighted sup norm `‖V‖_{∞,u} = max_s |V s| / u s` (`0` if `S = 0`). -/
def wSupNorm {S : ℕ} (u V : Fin S → ℝ) : ℝ :=
  ⨆ s, |V s| / u s

/-- Lipschitz predicate for `F` in the `u`-weighted sup norm. -/
def IsWSupLipschitz {S : ℕ} (u : Fin S → ℝ) (ρ : ℝ) (F : (Fin S → ℝ) → (Fin S → ℝ)) : Prop :=
  ∀ V1 V2, wSupNorm u (F V1 - F V2) ≤ ρ * wSupNorm u (V1 - V2)

/-- Worst-case squared `ℓ2(d_π)` modulus `c_L(γ) = ∑_{t=1}^L γ^{2t}` across admissible cuts. -/
def l2Const (γ : ℝ) (L : ℕ) : ℝ :=
  ∑ t ∈ Finset.range L, (γ ^ 2) ^ (t + 1)

/-- Explicit 2-state primitive target chain `P = [[1/10, 9/10], [9/10, 1/10]]`. -/
def cexP : Matrix (Fin 2) (Fin 2) ℝ :=
  !![1 / 10, 9 / 10; 9 / 10, 1 / 10]

/-- Explicit `0/1` cut kernel `Pc = [[0, 9/10], [0, 1/10]]` (cutting on entering state `0`). -/
def cexPc : Matrix (Fin 2) (Fin 2) ℝ :=
  !![0, 9 / 10; 0, 1 / 10]

/-- Unique stationary distribution `d = (1/2, 1/2)` of `cexP` (`cexD ᵥ* cexP = cexD`). -/
def cexD : Fin 2 → ℝ :=
  ![1 / 2, 1 / 2]

/-! ### Internal helper definitions and lemmas -/

private def traceSum {S : ℕ} (γ : ℝ) (Pc : Matrix (Fin S) (Fin S) ℝ) (L : ℕ) :
    Matrix (Fin S) (Fin S) ℝ :=
  ∑ t ∈ Finset.range L, (γ • Pc) ^ t

private def traceCutLin {S : ℕ} (γ : ℝ) (P Pc : Matrix (Fin S) (Fin S) ℝ) (L : ℕ) :
    Matrix (Fin S) (Fin S) ℝ :=
  1 + traceSum γ Pc L * (γ • P - 1)

private lemma traceCutOp_eq {S : ℕ} (γ : ℝ) (P Pc : Matrix (Fin S) (Fin S) ℝ) (L : ℕ)
    (b V : Fin S → ℝ) :
    traceCutOp γ P Pc L b V = traceCutLin γ P Pc L *ᵥ V + traceSum γ Pc L *ᵥ b := by
  unfold traceCutOp traceCutLin
  rw [← Matrix.sum_mulVec]
  change V + traceSum γ Pc L *ᵥ (b + γ • (P *ᵥ V) - V) = _
  rw [Matrix.add_mulVec, Matrix.one_mulVec, ← Matrix.mulVec_mulVec, Matrix.sub_mulVec,
    Matrix.one_mulVec, Matrix.smul_mulVec, Matrix.mulVec_sub, Matrix.mulVec_sub,
    Matrix.mulVec_add]
  abel

private lemma traceCutOp_sub {S : ℕ} (γ : ℝ) (P Pc : Matrix (Fin S) (Fin S) ℝ) (L : ℕ)
    (b V1 V2 : Fin S → ℝ) :
    traceCutOp γ P Pc L b V1 - traceCutOp γ P Pc L b V2 = traceCutLin γ P Pc L *ᵥ (V1 - V2) := by
  rw [traceCutOp_eq, traceCutOp_eq, Matrix.mulVec_sub]
  abel

private lemma traceSum_mul_one_sub {S : ℕ} (γ : ℝ) (Pc : Matrix (Fin S) (Fin S) ℝ) (L : ℕ) :
    traceSum γ Pc L * (1 - γ • Pc) = 1 - (γ • Pc) ^ L :=
  geom_sum_mul_neg (γ • Pc) L

private lemma traceCutLin_eq_retrace {S : ℕ} (γ : ℝ) (P Pc : Matrix (Fin S) (Fin S) ℝ) (L : ℕ) :
    traceCutLin γ P Pc L = (γ • Pc) ^ L + γ • (traceSum γ Pc L * (P - Pc)) := by
  have h := traceSum_mul_one_sub γ Pc L
  have h2 : traceSum γ Pc L * (γ • P - 1) =
      γ • (traceSum γ Pc L * (P - Pc)) - traceSum γ Pc L * (1 - γ • Pc) := by
    rw [← Matrix.mul_smul, smul_sub, ← mul_sub]
    congr 1
    abel
  unfold traceCutLin
  rw [h2, h]
  abel

private lemma traceSum_succ {S : ℕ} (γ : ℝ) (Pc : Matrix (Fin S) (Fin S) ℝ) (L : ℕ) :
    traceSum γ Pc (L + 1) = 1 + (γ • Pc) * traceSum γ Pc L := by
  unfold traceSum
  rw [Finset.sum_range_succ', pow_zero, Finset.mul_sum, add_comm]
  congr 1
  exact Finset.sum_congr rfl fun t _ => pow_succ' _ _

private lemma traceCutLin_succ {S : ℕ} (γ : ℝ) (P Pc : Matrix (Fin S) (Fin S) ℝ) (L : ℕ) :
    traceCutLin γ P Pc (L + 1) = γ • (P - Pc) + (γ • Pc) * traceCutLin γ P Pc L := by
  unfold traceCutLin
  rw [traceSum_succ, smul_sub]
  simp only [add_mul, mul_add, one_mul, mul_one, mul_sub, mul_assoc]
  abel

private lemma traceCutLin_horizon_one {S : ℕ} (γ : ℝ) (P Pc : Matrix (Fin S) (Fin S) ℝ) :
    traceCutLin γ P Pc 1 = γ • P := by
  unfold traceCutLin traceSum
  simp

private lemma smul_apply_nonneg {S : ℕ} {γ : ℝ} {M : Matrix (Fin S) (Fin S) ℝ} (hγ : 0 ≤ γ)
    (hM : ∀ s s', 0 ≤ M s s') (s s' : Fin S) : 0 ≤ (γ • M) s s' := by
  rw [Matrix.smul_apply, smul_eq_mul]
  exact mul_nonneg hγ (hM s s')

private lemma traceSum_nonneg {S : ℕ} {γ : ℝ} {Pc : Matrix (Fin S) (Fin S) ℝ} (hγ : 0 ≤ γ)
    (hPc : ∀ s s', 0 ≤ Pc s s') (L : ℕ) (s s' : Fin S) : 0 ≤ traceSum γ Pc L s s' := by
  unfold traceSum
  rw [Matrix.sum_apply]
  exact Finset.sum_nonneg fun t _ => Matrix.pow_apply_nonneg (smul_apply_nonneg hγ hPc) t s s'

private lemma traceCutLin_nonneg {S : ℕ} {γ : ℝ} {P Pc : Matrix (Fin S) (Fin S) ℝ} (hγ : 0 ≤ γ)
    (hcut : IsCut P Pc) (L : ℕ) (s s' : Fin S) : 0 ≤ traceCutLin γ P Pc L s s' := by
  have hPc : ∀ i j, 0 ≤ Pc i j := fun i j => (hcut i j).1
  rw [traceCutLin_eq_retrace, Matrix.add_apply, Matrix.smul_apply, smul_eq_mul, Matrix.mul_apply]
  refine add_nonneg (Matrix.pow_apply_nonneg (smul_apply_nonneg hγ hPc) L s s')
    (mul_nonneg hγ (Finset.sum_nonneg fun j _ => mul_nonneg (traceSum_nonneg hγ hPc L s j) ?_))
  rw [Matrix.sub_apply]
  exact sub_nonneg.mpr (hcut j s').2

private lemma mulVec_one_apply {S : ℕ} (M : Matrix (Fin S) (Fin S) ℝ) (s : Fin S) :
    (M *ᵥ (1 : Fin S → ℝ)) s = ∑ s', M s s' := by
  rw [Matrix.mulVec_apply_eq_sum]
  simp

private lemma abs_le_wSupNorm_mul {S : ℕ} {u : Fin S → ℝ} (hu : ∀ s, 0 < u s) (V : Fin S → ℝ)
    (s : Fin S) : |V s| ≤ wSupNorm u V * u s := by
  have h : |V s| / u s ≤ wSupNorm u V :=
    le_ciSup (f := fun s => |V s| / u s) (Set.finite_range _).bddAbove s
  exact (div_le_iff₀ (hu s)).mp h

private lemma wSupNorm_self {S : ℕ} [Nonempty (Fin S)] {u : Fin S → ℝ} (hu : ∀ s, 0 < u s) :
    wSupNorm u u = 1 := by
  unfold wSupNorm
  have h : ∀ s, |u s| / u s = 1 := fun s => by
    rw [abs_of_pos (hu s), div_self (hu s).ne']
  simp only [h]
  exact ciSup_const

private lemma abs_mulVec_le {S : ℕ} {M : Matrix (Fin S) (Fin S) ℝ} (hM : ∀ s s', 0 ≤ M s s')
    {u V : Fin S → ℝ} {D : ℝ} (hV : ∀ s, |V s| ≤ D * u s) (s : Fin S) :
    |(M *ᵥ V) s| ≤ D * (M *ᵥ u) s := by
  rw [Matrix.mulVec_apply_eq_sum, Matrix.mulVec_apply_eq_sum]
  calc |∑ s', M s s' * V s'| ≤ ∑ s', |M s s' * V s'| := Finset.abs_sum_le_sum_abs _ _
    _ ≤ ∑ s', M s s' * (D * u s') := by
        refine Finset.sum_le_sum fun s' _ => ?_
        rw [abs_mul, abs_of_nonneg (hM s s')]
        exact mul_le_mul_of_nonneg_left (hV s') (hM s s')
    _ = D * ∑ s', M s s' * u s' := by
        rw [Finset.mul_sum]
        exact Finset.sum_congr rfl fun s' _ => by ring

private lemma traceCut_wSup_lipschitz_iff {S : ℕ} {γ : ℝ} {P Pc : Matrix (Fin S) (Fin S) ℝ}
    (hγ : 0 ≤ γ) (hcut : IsCut P Pc) (L : ℕ) (b : Fin S → ℝ) {u : Fin S → ℝ}
    (hu : ∀ s, 0 < u s) (ρ : ℝ) :
    IsWSupLipschitz u ρ (traceCutOp γ P Pc L b) ↔
      ∀ s, (traceCutLin γ P Pc L *ᵥ u) s ≤ ρ * u s := by
  have hM := traceCutLin_nonneg hγ hcut L
  constructor
  · intro h s
    have : Nonempty (Fin S) := ⟨s⟩
    have hn := h u 0
    rw [traceCutOp_sub, sub_zero, wSupNorm_self hu, mul_one] at hn
    have h1 := (abs_le_wSupNorm_mul hu (traceCutLin γ P Pc L *ᵥ u) s).trans
      (mul_le_mul_of_nonneg_right hn (hu s).le)
    exact (le_abs_self _).trans h1
  · intro hrow V1 V2
    rw [traceCutOp_sub]
    rcases isEmpty_or_nonempty (Fin S) with hE | hN
    · unfold wSupNorm
      rw [Real.iSup_of_isEmpty, Real.iSup_of_isEmpty, mul_zero]
    · refine ciSup_le fun s => (div_le_iff₀ (hu s)).mpr ?_
      have hD : 0 ≤ wSupNorm u (V1 - V2) :=
        Real.iSup_nonneg fun s' => div_nonneg (abs_nonneg _) (hu s').le
      calc |(traceCutLin γ P Pc L *ᵥ (V1 - V2)) s|
          ≤ wSupNorm u (V1 - V2) * (traceCutLin γ P Pc L *ᵥ u) s :=
            abs_mulVec_le hM (abs_le_wSupNorm_mul hu (V1 - V2)) s
        _ ≤ wSupNorm u (V1 - V2) * (ρ * u s) := mul_le_mul_of_nonneg_left (hrow s) hD
        _ = ρ * wSupNorm u (V1 - V2) * u s := by ring

private lemma sqNorm_nonneg {S : ℕ} {d : Fin S → ℝ} (hd : ∀ s, 0 ≤ d s) (V : Fin S → ℝ) :
    0 ≤ sqNorm d V :=
  Finset.sum_nonneg fun s _ => mul_nonneg (hd s) (sq_nonneg _)

private lemma sqNorm_smul {S : ℕ} (d : Fin S → ℝ) (c : ℝ) (V : Fin S → ℝ) :
    sqNorm d (c • V) = c ^ 2 * sqNorm d V := by
  unfold sqNorm
  rw [Finset.mul_sum]
  refine Finset.sum_congr rfl fun s _ => ?_
  simp only [Pi.smul_apply, smul_eq_mul]
  ring

private lemma l2Norm_le_of_sqNorm_le {S : ℕ} {d V W : Fin S → ℝ} {c : ℝ} (hd : ∀ s, 0 ≤ d s)
    (h : sqNorm d V ≤ c * sqNorm d W) : l2Norm d V ≤ Real.sqrt c * l2Norm d W := by
  unfold l2Norm
  rw [← Real.sqrt_mul' c (sqNorm_nonneg hd W)]
  exact Real.sqrt_le_sqrt h

private lemma sqNorm_single {S : ℕ} (d : Fin S → ℝ) (j : Fin S) :
    sqNorm d (Pi.single j (1 : ℝ)) = d j := by
  unfold sqNorm
  rw [Finset.sum_eq_single j]
  · simp
  · intro s _ hs
    simp [Pi.single_eq_of_ne hs]
  · intro hj
    exact absurd (Finset.mem_univ j) hj

private lemma l2Const_nonneg (γ : ℝ) (L : ℕ) : 0 ≤ l2Const γ L :=
  Finset.sum_nonneg fun _ _ => pow_nonneg (sq_nonneg γ) _

private lemma l2Const_one (γ : ℝ) : l2Const γ 1 = γ ^ 2 := by
  simp [l2Const]

private lemma l2Const_succ (γ : ℝ) (L : ℕ) : l2Const γ (L + 1) = γ ^ 2 * (1 + l2Const γ L) := by
  unfold l2Const
  rw [Finset.sum_range_succ', mul_add, mul_one, Finset.mul_sum, zero_add, pow_one, add_comm]
  congr 1
  exact Finset.sum_congr rfl fun t _ => by ring

private lemma l2Const_le_of_small {γ : ℝ} (hγ : 2 * γ ^ 2 ≤ 1) (L : ℕ) :
    l2Const γ L ≤ 1 - (1 / 2) ^ L := by
  induction L with
  | zero => simp [l2Const]
  | succ n ih =>
    rw [l2Const_succ]
    have h0 := l2Const_nonneg γ n
    have hx : γ ^ 2 ≤ 1 / 2 := by linarith
    calc γ ^ 2 * (1 + l2Const γ n) ≤ 1 / 2 * (1 + l2Const γ n) :=
          mul_le_mul_of_nonneg_right hx (by linarith)
      _ ≤ 1 / 2 * (1 + (1 - (1 / 2) ^ n)) :=
          mul_le_mul_of_nonneg_left (by linarith) (by norm_num)
      _ = 1 - (1 / 2) ^ (n + 1) := by ring

private lemma l2Const_closed_form (γ : ℝ) (L : ℕ) :
    (1 - γ ^ 2) * l2Const γ L = γ ^ 2 * (1 - (γ ^ 2) ^ L) := by
  have h : l2Const γ L = γ ^ 2 * ∑ t ∈ Finset.range L, (γ ^ 2) ^ t := by
    unfold l2Const
    rw [Finset.mul_sum]
    exact Finset.sum_congr rfl fun t _ => by ring
  rw [h, ← mul_neg_geom_sum (γ ^ 2) L]
  ring

private lemma l2Const_lt_one_all_iff (γ : ℝ) : (∀ L : ℕ, l2Const γ L < 1) ↔ 2 * γ ^ 2 ≤ 1 := by
  constructor
  · intro h
    by_contra hc
    rw [not_le] at hc
    rcases le_or_gt 1 (γ ^ 2) with h1 | h1
    · have h2 := h 1
      rw [l2Const_one] at h2
      linarith
    · have hx : 0 < 2 * γ ^ 2 - 1 := by linarith
      obtain ⟨n, hn⟩ := exists_pow_lt_of_lt_one hx h1
      have h2 := h n
      have h3 := l2Const_closed_form γ n
      have h4 : (1 - γ ^ 2) * l2Const γ n < (1 - γ ^ 2) * 1 :=
        mul_lt_mul_of_pos_left h2 (by linarith)
      have h5 : γ ^ 2 * (γ ^ 2) ^ n ≤ 1 * (γ ^ 2) ^ n :=
        mul_le_mul_of_nonneg_right h1.le (pow_nonneg (sq_nonneg γ) n)
      nlinarith
  · intro h L
    have h1 := l2Const_le_of_small h L
    have h2 : (0 : ℝ) < (1 / 2) ^ L := by positivity
    linarith

private lemma sq_add_le_of_split {S : ℕ} {a c v w : Fin S → ℝ} (ha : ∀ j, 0 ≤ a j)
    (hc : ∀ j, 0 ≤ c j) (hsum : ∑ j, a j + ∑ j, c j ≤ 1) :
    (∑ j, a j * v j + ∑ j, c j * w j) ^ 2 ≤ ∑ j, a j * v j ^ 2 + ∑ j, c j * w j ^ 2 := by
  have h := Finset.sum_sq_le_sum_mul_sum_of_sq_le_mul (Finset.univ : Finset (Fin S ⊕ Fin S))
    (r := Sum.elim (fun j => a j * v j) (fun j => c j * w j))
    (f := Sum.elim a c)
    (g := Sum.elim (fun j => a j * v j ^ 2) (fun j => c j * w j ^ 2))
    (by
      rintro (j | j) _
      · exact ha j
      · exact hc j)
    (by
      rintro (j | j) _
      · exact mul_nonneg (ha j) (sq_nonneg _)
      · exact mul_nonneg (hc j) (sq_nonneg _))
    (by
      rintro (j | j) _
      · exact le_of_eq (by simp only [Sum.elim_inl]; ring)
      · exact le_of_eq (by simp only [Sum.elim_inr]; ring))
  simp only [Fintype.sum_sum_type, Sum.elim_inl, Sum.elim_inr] at h
  have hX : 0 ≤ ∑ j, a j * v j ^ 2 + ∑ j, c j * w j ^ 2 :=
    add_nonneg (Finset.sum_nonneg fun j _ => mul_nonneg (ha j) (sq_nonneg _))
      (Finset.sum_nonneg fun j _ => mul_nonneg (hc j) (sq_nonneg _))
  calc (∑ j, a j * v j + ∑ j, c j * w j) ^ 2
      ≤ (∑ j, a j + ∑ j, c j) * (∑ j, a j * v j ^ 2 + ∑ j, c j * w j ^ 2) := h
    _ ≤ 1 * (∑ j, a j * v j ^ 2 + ∑ j, c j * w j ^ 2) := mul_le_mul_of_nonneg_right hsum hX
    _ = ∑ j, a j * v j ^ 2 + ∑ j, c j * w j ^ 2 := one_mul _

private lemma sqNorm_split_le {S : ℕ} {Q R : Matrix (Fin S) (Fin S) ℝ}
    (hQ : ∀ s s', 0 ≤ Q s s') (hR : ∀ s s', 0 ≤ R s s')
    (hrow : ∀ s, ∑ s', Q s s' + ∑ s', R s s' ≤ 1) {μ : Fin S → ℝ} (hμ : ∀ s, 0 ≤ μ s)
    (V W : Fin S → ℝ) :
    sqNorm μ (Q *ᵥ V + R *ᵥ W) ≤ sqNorm (μ ᵥ* Q) V + sqNorm (μ ᵥ* R) W := by
  have key : ∀ s, (Q *ᵥ V + R *ᵥ W) s ^ 2 ≤
      ∑ s', Q s s' * V s' ^ 2 + ∑ s', R s s' * W s' ^ 2 := fun s =>
    sq_add_le_of_split (hQ s) (hR s) (hrow s)
  have swap : ∀ (M : Matrix (Fin S) (Fin S) ℝ) (X : Fin S → ℝ),
      ∑ s, μ s * ∑ s', M s s' * X s' ^ 2 = sqNorm (μ ᵥ* M) X := by
    intro M X
    unfold sqNorm
    simp only [Matrix.vecMul_apply_eq_sum, Finset.mul_sum, Finset.sum_mul]
    rw [Finset.sum_comm]
    exact Finset.sum_congr rfl fun s' _ => Finset.sum_congr rfl fun s _ => by ring
  calc sqNorm μ (Q *ᵥ V + R *ᵥ W)
      ≤ ∑ s, μ s * (∑ s', Q s s' * V s' ^ 2 + ∑ s', R s s' * W s' ^ 2) :=
        Finset.sum_le_sum fun s _ => mul_le_mul_of_nonneg_left (key s) (hμ s)
    _ = sqNorm (μ ᵥ* Q) V + sqNorm (μ ᵥ* R) W := by
        simp only [mul_add, Finset.sum_add_distrib]
        rw [swap Q V, swap R W]

private lemma sqNorm_mono_weight {S : ℕ} {μ ν : Fin S → ℝ} (h : ∀ s, μ s ≤ ν s) (V : Fin S → ℝ) :
    sqNorm μ V ≤ sqNorm ν V :=
  Finset.sum_le_sum fun s _ => mul_le_mul_of_nonneg_right (h s) (sq_nonneg _)

private lemma vecMul_mono {S : ℕ} {M : Matrix (Fin S) (Fin S) ℝ} (hM : ∀ s s', 0 ≤ M s s')
    {x y : Fin S → ℝ} (hxy : ∀ s, x s ≤ y s) (s' : Fin S) : (x ᵥ* M) s' ≤ (y ᵥ* M) s' := by
  rw [Matrix.vecMul_apply_eq_sum, Matrix.vecMul_apply_eq_sum]
  exact Finset.sum_le_sum fun s _ => mul_le_mul_of_nonneg_right (hxy s) (hM s s')

private lemma traceCut_sqNorm_le_of_dominated {S : ℕ} {γ : ℝ} {P Pc : Matrix (Fin S) (Fin S) ℝ}
    (hP : IsStochastic P) (hcut : IsCut P Pc) {d : Fin S → ℝ} (hd : ∀ s, 0 ≤ d s)
    (hstat : d ᵥ* P = d) (V : Fin S → ℝ) {L : ℕ} (hL : 1 ≤ L) :
    ∀ μ : Fin S → ℝ, (∀ s, 0 ≤ μ s) → (∀ s, μ s ≤ d s) →
      sqNorm μ (traceCutLin γ P Pc L *ᵥ V) ≤ l2Const γ L * sqNorm d V := by
  have hPc : ∀ i j, 0 ≤ Pc i j := fun i j => (hcut i j).1
  have hdomP : ∀ (M : Matrix (Fin S) (Fin S) ℝ), (∀ i j, 0 ≤ M i j) → (∀ i j, M i j ≤ P i j) →
      ∀ μ : Fin S → ℝ, (∀ s, μ s ≤ d s) → ∀ s', (μ ᵥ* M) s' ≤ d s' := by
    intro M hM0 hMP μ hμd s'
    calc (μ ᵥ* M) s' ≤ (d ᵥ* M) s' := vecMul_mono hM0 hμd s'
      _ ≤ (d ᵥ* P) s' := by
          rw [Matrix.vecMul_apply_eq_sum, Matrix.vecMul_apply_eq_sum]
          exact Finset.sum_le_sum fun s _ => mul_le_mul_of_nonneg_left (hMP s s') (hd s)
      _ = d s' := by rw [hstat]
  induction L, hL using Nat.le_induction with
  | base =>
    intro μ hμ0 hμd
    rw [traceCutLin_horizon_one, Matrix.smul_mulVec, sqNorm_smul, l2Const_one]
    refine mul_le_mul_of_nonneg_left ?_ (sq_nonneg γ)
    have hJ := sqNorm_split_le (Q := P) (R := 0) hP.1 (fun _ _ => le_rfl)
      (fun s => by simp [hP.2 s]) hμ0 V 0
    have e0 : sqNorm (μ ᵥ* (0 : Matrix (Fin S) (Fin S) ℝ)) 0 = 0 := by simp [sqNorm]
    rw [Matrix.zero_mulVec, add_zero, e0, add_zero] at hJ
    exact hJ.trans (sqNorm_mono_weight (hdomP P hP.1 (fun _ _ => le_rfl) μ hμd) V)
  | succ n hn ih =>
    intro μ hμ0 hμd
    have hQ : ∀ i j, 0 ≤ (P - Pc) i j := fun i j => by
      rw [Matrix.sub_apply]
      exact sub_nonneg.mpr (hcut i j).2
    have hQP : ∀ i j, (P - Pc) i j ≤ P i j := fun i j => by
      rw [Matrix.sub_apply]
      linarith [hPc i j]
    have hrow : ∀ s, ∑ s', (P - Pc) s s' + ∑ s', Pc s s' ≤ 1 := fun s => by
      rw [← Finset.sum_add_distrib]
      simp only [Matrix.sub_apply, sub_add_cancel]
      exact (hP.2 s).le
    rw [traceCutLin_succ, Matrix.add_mulVec, Matrix.smul_mulVec, ← Matrix.mulVec_mulVec,
      Matrix.smul_mulVec, ← smul_add, sqNorm_smul, l2Const_succ, mul_assoc]
    refine mul_le_mul_of_nonneg_left ?_ (sq_nonneg γ)
    have hJ := sqNorm_split_le hQ hPc hrow hμ0 V (traceCutLin γ P Pc n *ᵥ V)
    have h1 : sqNorm (μ ᵥ* (P - Pc)) V ≤ sqNorm d V :=
      sqNorm_mono_weight (hdomP (P - Pc) hQ hQP μ hμd) V
    have h2 : sqNorm (μ ᵥ* Pc) (traceCutLin γ P Pc n *ᵥ V) ≤ l2Const γ n * sqNorm d V := by
      refine ih (μ ᵥ* Pc) (fun s' => ?_) (hdomP Pc hPc (fun i j => (hcut i j).2) μ hμd)
      rw [Matrix.vecMul_apply_eq_sum]
      exact Finset.sum_nonneg fun s _ => mul_nonneg (hμ0 s) (hPc s s')
    linarith

private lemma traceCut_l2_lipschitz_sharp {S : ℕ} {γ : ℝ} {P Pc : Matrix (Fin S) (Fin S) ℝ}
    (hP : IsStochastic P) (hcut : IsCut P Pc) {L : ℕ} (hL : 1 ≤ L) {d : Fin S → ℝ}
    (hd : ∀ s, 0 ≤ d s) (hstat : d ᵥ* P = d) (b : Fin S → ℝ) :
    IsL2Lipschitz d (Real.sqrt (l2Const γ L)) (traceCutOp γ P Pc L b) := by
  intro V1 V2
  rw [traceCutOp_sub]
  exact l2Norm_le_of_sqNorm_le hd
    (traceCut_sqNorm_le_of_dominated hP hcut hd hstat _ hL d hd (fun _ => le_rfl))

/-! ### Sharpness witness: cyclic shift on `Fin (m + 1)` -/

private def cycP (m : ℕ) : Matrix (Fin (m + 1)) (Fin (m + 1)) ℝ :=
  Matrix.of fun i j => if j = i + 1 then 1 else 0

private def cycPc (m : ℕ) : Matrix (Fin (m + 1)) (Fin (m + 1)) ℝ :=
  Matrix.of fun i j => if j = i + 1 ∧ j ≠ 0 then 1 else 0

private def cycD (m : ℕ) : Fin (m + 1) → ℝ :=
  fun _ => 1 / ((m : ℝ) + 1)

private lemma fin_add_one_eq_zero_iff {m : ℕ} (i : Fin (m + 1)) : i + 1 = 0 ↔ i.val = m := by
  constructor
  · intro h
    have h1 := Fin.val_add_one i
    rw [h] at h1
    by_contra hne
    have hl : i ≠ Fin.last m := fun hl => hne (by rw [hl]; rfl)
    simp [hl] at h1
  · intro h
    have hl : i = Fin.last m := Fin.ext h
    rw [hl, Fin.last_add_one]

private lemma fin_val_add_one_of_ne {m : ℕ} (i : Fin (m + 1)) (h : i.val ≠ m) :
    (i + 1).val = i.val + 1 := by
  have hl : i ≠ Fin.last m := fun hl => h (by rw [hl]; rfl)
  rw [Fin.val_add_one]
  simp [hl]

private lemma cycP_isStochastic (m : ℕ) : IsStochastic (cycP m) := by
  refine ⟨fun i j => ?_, fun i => ?_⟩
  · simp only [cycP, Matrix.of_apply]
    split_ifs <;> norm_num
  · simp [cycP]

private lemma cycD_pos (m : ℕ) (s : Fin (m + 1)) : 0 < cycD m s := by
  unfold cycD
  positivity

private lemma cycD_sum (m : ℕ) : ∑ s, cycD m s = 1 := by
  unfold cycD
  rw [Finset.sum_const, Finset.card_univ, Fintype.card_fin, nsmul_eq_mul]
  push_cast
  field_simp

private lemma cycD_stationary (m : ℕ) : cycD m ᵥ* cycP m = cycD m := by
  funext j
  rw [Matrix.vecMul_apply_eq_sum]
  simp only [cycD, cycP, Matrix.of_apply]
  rw [Finset.sum_eq_single (j - 1)]
  · simp
  · intro i _ hi
    have hne : j ≠ i + 1 := fun h => hi (by rw [h]; simp)
    simp [hne]
  · intro h
    exact absurd (Finset.mem_univ _) h

private lemma cyc_isCut (m : ℕ) : IsCut (cycP m) (cycPc m) := by
  intro i j
  simp only [cycP, cycPc, Matrix.of_apply]
  by_cases h1 : j = i + 1
  · by_cases h2 : j = 0
    · have h3 : ¬ (j = i + 1 ∧ j ≠ 0) := fun h => h.2 h2
      rw [ite_eq_right h3, ite_eq_left h1]
      exact ⟨le_rfl, zero_le_one⟩
    · have h3 : j = i + 1 ∧ j ≠ 0 := ⟨h1, h2⟩
      rw [ite_eq_left h3, ite_eq_left h1]
      exact ⟨zero_le_one, le_rfl⟩
  · have h3 : ¬ (j = i + 1 ∧ j ≠ 0) := fun h => h1 h.1
    rw [ite_eq_right h3, ite_eq_right h1]
    exact ⟨le_rfl, le_rfl⟩

private lemma cycQ_mulVec_single (m : ℕ) (i : Fin (m + 1)) :
    ((cycP m - cycPc m) *ᵥ Pi.single 0 1) i = if i.val = m then 1 else 0 := by
  rw [Matrix.mulVec_single_one]
  show (cycP m - cycPc m) i 0 = _
  simp only [Matrix.sub_apply, cycP, cycPc, Matrix.of_apply]
  by_cases h : i.val = m
  · have h0 : (0 : Fin (m + 1)) = i + 1 := ((fin_add_one_eq_zero_iff i).mpr h).symm
    simp [h, ← h0]
  · have h0 : (0 : Fin (m + 1)) ≠ i + 1 := fun h0 => h ((fin_add_one_eq_zero_iff i).mp h0.symm)
    simp [h, h0]

private lemma cycPc_mulVec (m : ℕ) (v : Fin (m + 1) → ℝ) (i : Fin (m + 1)) :
    (cycPc m *ᵥ v) i = if i.val = m then 0 else v (i + 1) := by
  rw [Matrix.mulVec_apply_eq_sum]
  simp only [cycPc, Matrix.of_apply]
  rw [Finset.sum_eq_single (i + 1)]
  · by_cases h : i.val = m
    · have h0 : i + 1 = 0 := (fin_add_one_eq_zero_iff i).mpr h
      simp [h, h0]
    · have h0 : i + 1 ≠ 0 := fun h0 => h ((fin_add_one_eq_zero_iff i).mp h0)
      simp [h, h0]
  · intro j _ hj
    simp [hj]
  · intro h
    exact absurd (Finset.mem_univ _) h

private lemma cyc_traceCutLin_mulVec_single (γ : ℝ) (m : ℕ) {k : ℕ} (hk : 1 ≤ k) :
    ∀ i : Fin (m + 1), (traceCutLin γ (cycP m) (cycPc m) k *ᵥ Pi.single 0 1) i =
      if m + 1 - i.val ≤ k then γ ^ (m + 1 - i.val) else 0 := by
  induction k, hk using Nat.le_induction with
  | base =>
    intro i
    have hQ := cycQ_mulVec_single m i
    have hPc := cycPc_mulVec m (Pi.single 0 1) i
    have e : (traceCutLin γ (cycP m) (cycPc m) 1 *ᵥ Pi.single 0 1) i =
        γ * ((cycP m - cycPc m) *ᵥ Pi.single 0 1) i + γ * (cycPc m *ᵥ Pi.single 0 1) i := by
      rw [traceCutLin_horizon_one, Matrix.smul_mulVec, Matrix.sub_mulVec]
      simp only [Pi.smul_apply, Pi.sub_apply, smul_eq_mul]
      ring
    rw [e, hQ, hPc]
    by_cases h : i.val = m
    · simp [h]
    · have hlt : i.val < m := by omega
      have h1 : ¬ (m + 1 - i.val ≤ 1) := by omega
      have h0 : i + 1 ≠ 0 := fun h0 => h ((fin_add_one_eq_zero_iff i).mp h0)
      simp [h, h1, h0]
  | succ n hn ih =>
    intro i
    have hQ := cycQ_mulVec_single m i
    have hPc := cycPc_mulVec m (traceCutLin γ (cycP m) (cycPc m) n *ᵥ Pi.single 0 1) i
    have e : (traceCutLin γ (cycP m) (cycPc m) (n + 1) *ᵥ Pi.single 0 1) i =
        γ * ((cycP m - cycPc m) *ᵥ Pi.single 0 1) i +
          γ * (cycPc m *ᵥ (traceCutLin γ (cycP m) (cycPc m) n *ᵥ Pi.single 0 1)) i := by
      rw [traceCutLin_succ, Matrix.add_mulVec, Matrix.smul_mulVec, ← Matrix.mulVec_mulVec,
        Matrix.smul_mulVec]
      rfl
    rw [e, hQ, hPc]
    by_cases h : i.val = m
    · simp [h]
    · have hlt : i.val < m := by omega
      have hv : (i + 1).val = i.val + 1 := fin_val_add_one_of_ne i h
      rw [ite_eq_right h, ite_eq_right h, ih (i + 1), hv]
      by_cases hc : m + 1 - i.val ≤ n + 1
      · have hc' : m + 1 - (i.val + 1) ≤ n := by omega
        have he : m + 1 - i.val = (m + 1 - (i.val + 1)) + 1 := by omega
        rw [ite_eq_left hc, ite_eq_left hc', he, pow_succ]
        ring
      · have hc' : ¬ (m + 1 - (i.val + 1) ≤ n) := by omega
        rw [ite_eq_right hc, ite_eq_right hc']
        ring

private lemma cycle_sqNorm_eq (γ : ℝ) (m : ℕ) :
    sqNorm (cycD m) (traceCutLin γ (cycP m) (cycPc m) (m + 1) *ᵥ Pi.single 0 1) =
      l2Const γ (m + 1) * sqNorm (cycD m) (Pi.single 0 1) := by
  rw [sqNorm_single]
  have hw : ∀ i : Fin (m + 1),
      (traceCutLin γ (cycP m) (cycPc m) (m + 1) *ᵥ Pi.single 0 1) i = γ ^ (m + 1 - i.val) := by
    intro i
    rw [cyc_traceCutLin_mulVec_single γ m (Nat.succ_le_succ (Nat.zero_le m)) i]
    have h : m + 1 - i.val ≤ m + 1 := Nat.sub_le _ _
    rw [ite_eq_left h]
  unfold sqNorm l2Const
  simp only [hw, cycD]
  rw [← Finset.mul_sum, mul_comm]
  congr 1
  have h1 : ∑ i : Fin (m + 1), (γ ^ (m + 1 - i.val)) ^ 2 =
      ∑ k ∈ Finset.range (m + 1), (γ ^ 2) ^ (m + 1 - k) := by
    rw [← Fin.sum_univ_eq_sum_range (fun k => (γ ^ 2) ^ (m + 1 - k)) (m + 1)]
    exact Finset.sum_congr rfl fun i _ => by ring
  rw [h1, ← Finset.sum_range_reflect (fun t => (γ ^ 2) ^ (t + 1)) (m + 1)]
  refine Finset.sum_congr rfl fun k hk => ?_
  have hk' : k < m + 1 := Finset.mem_range.mp hk
  have he : m + 1 - k = m + 1 - 1 - k + 1 := by omega
  rw [he]

private lemma cycle_l2_lower_bound (γ : ℝ) (m : ℕ) (b : Fin (m + 1) → ℝ) {ρ : ℝ}
    (hρ : IsL2Lipschitz (cycD m) ρ (traceCutOp γ (cycP m) (cycPc m) (m + 1) b)) :
    Real.sqrt (l2Const γ (m + 1)) ≤ ρ := by
  have h := hρ (Pi.single 0 1) 0
  rw [traceCutOp_sub, sub_zero] at h
  unfold l2Norm at h
  rw [cycle_sqNorm_eq, Real.sqrt_mul (l2Const_nonneg γ (m + 1))] at h
  have hpos : 0 < Real.sqrt (sqNorm (cycD m) (Pi.single 0 1)) := by
    rw [sqNorm_single]
    exact Real.sqrt_pos.mpr (cycD_pos m 0)
  exact le_of_mul_le_mul_right h hpos

open Fin.NatCast in
private lemma cycP_pow_apply (m k : ℕ) (i j : Fin (m + 1)) :
    (cycP m ^ k) i j = if j = i + (k : Fin (m + 1)) then 1 else 0 := by
  induction k generalizing j with
  | zero => simp [Matrix.one_apply, eq_comm]
  | succ n ih =>
    rw [pow_succ, Matrix.mul_apply, Finset.sum_eq_single (i + (n : Fin (m + 1)))]
    · rw [ih]
      simp [cycP, add_assoc]
    · intro l _ hl
      rw [ih]
      simp [hl]
    · intro h
      exact absurd (Finset.mem_univ _) h

open Fin.NatCast in
private lemma cycP_isIrreducible (m : ℕ) : (cycP m).IsIrreducible := by
  rw [Matrix.isIrreducible_iff_exists_pow_pos (cycP_isStochastic m).1]
  intro i j
  by_cases h : j = i
  · refine ⟨m + 1, Nat.succ_pos m, ?_⟩
    rw [cycP_pow_apply]
    have h0 : ((m + 1 : ℕ) : Fin (m + 1)) = 0 := Fin.natCast_self (m + 1)
    rw [h0]
    simp [h]
  · refine ⟨(j - i).val, Nat.pos_of_ne_zero fun h0 => h ?_, ?_⟩
    · have h1 : j - i = 0 := Fin.ext h0
      exact sub_eq_zero.mp h1
    · rw [cycP_pow_apply]
      simp

/-! ### Main theorems -/

/-- 1. Fixed-horizon uniform `ℓ2(d_π)` contraction frontier:
    for fixed discount `γ` and horizon `L ≥ 1`, the tabular trace-cut operator `T_c` is a strict
    `ℓ2(d)` contraction across all irreducible row-stochastic target kernels `P`, their positive
    stationary distributions `d` (`d ᵥ* P = d`, NOT arbitrary behavior distributions `d_μ`), and
    all admissible trace cuts `0 ≤ Pc ≤ P` if and only if `∑_{t=1}^L γ^{2t} < 1`. -/
theorem l2_uniform_strict_contraction_iff (γ : ℝ) {L : ℕ} (hL : 1 ≤ L) :
    (∀ (S : ℕ) (P Pc : Matrix (Fin S) (Fin S) ℝ) (d b : Fin S → ℝ),
        IsStochastic P → P.IsIrreducible → IsCut P Pc → (∀ s, 0 < d s) → ∑ s, d s = 1 →
        d ᵥ* P = d → ∃ ρ < 1, IsL2Lipschitz d ρ (traceCutOp γ P Pc L b)) ↔
      l2Const γ L < 1 := by
  constructor
  · intro h
    obtain ⟨m, rfl⟩ : ∃ m, L = m + 1 := ⟨L - 1, by omega⟩
    obtain ⟨ρ, hρ1, hρ⟩ := h (m + 1) (cycP m) (cycPc m) (cycD m) 0 (cycP_isStochastic m)
      (cycP_isIrreducible m) (cyc_isCut m) (cycD_pos m) (cycD_sum m) (cycD_stationary m)
    have hle := cycle_l2_lower_bound γ m 0 hρ
    have hlt : Real.sqrt (l2Const γ (m + 1)) < 1 := lt_of_le_of_lt hle hρ1
    by_contra hc
    rw [not_lt] at hc
    have h1 := Real.sqrt_le_sqrt hc
    rw [Real.sqrt_one] at h1
    linarith
  · intro hc S P Pc d b hP _ hcut hd _ hstat
    refine ⟨Real.sqrt (l2Const γ L), ?_,
      traceCut_l2_lipschitz_sharp hP hcut hL (fun s => (hd s).le) hstat b⟩
    calc Real.sqrt (l2Const γ L) < Real.sqrt 1 := Real.sqrt_lt_sqrt (l2Const_nonneg γ L) hc
      _ = 1 := Real.sqrt_one

/-- 2. All-finite-horizons `ℓ2(d_π)` strict-contraction frontier (`|γ| ≤ 1 / √2`):
    for EVERY fixed finite horizon `L ≥ 1`, the tabular trace-cut operator `T_c` admits a strict
    `ℓ2(d)` contraction factor `ρ_L < 1` across all irreducible row-stochastic target kernels `P`
    with target stationary distribution `d` (`d ᵥ* P = d`) and all admissible cuts `0 ≤ Pc ≤ P`
    if and only if `2 * γ^2 ≤ 1`.
    Note on quantifier order: at the boundary `2 * γ^2 = 1` (`|γ| = 1 / √2`), each fixed finite
    horizon `L ≥ 1` contracts strictly with `ρ_L = √(1 - 2^{-L}) < 1` (`ρ_L → 1` as `L → ∞`),
    whereas a single horizon-uniform contraction factor `ρ < 1` requires strict `2 * γ^2 < 1`. -/
theorem l2_uniform_all_horizons_iff (γ : ℝ) :
    (∀ (L : ℕ), 1 ≤ L → ∀ (S : ℕ) (P Pc : Matrix (Fin S) (Fin S) ℝ) (d b : Fin S → ℝ),
        IsStochastic P → P.IsIrreducible → IsCut P Pc → (∀ s, 0 < d s) → ∑ s, d s = 1 →
        d ᵥ* P = d → ∃ ρ < 1, IsL2Lipschitz d ρ (traceCutOp γ P Pc L b)) ↔
      2 * γ ^ 2 ≤ 1 := by
  rw [← l2Const_lt_one_all_iff]
  constructor
  · intro h L
    rcases Nat.eq_zero_or_pos L with h0 | hpos
    · rw [h0]
      simp [l2Const]
    · exact (l2_uniform_strict_contraction_iff γ hpos).mp (h L hpos)
  · intro h L hL
    exact (l2_uniform_strict_contraction_iff γ hL).mpr (h L)

private lemma cex_traceCutLin :
    traceCutLin (9 / 10) cexP cexPc 2 = !![7461 / 10000, 729 / 10000; 8829 / 10000, 81 / 10000] := by
  unfold traceCutLin traceSum
  rw [Finset.sum_range_succ, Finset.sum_range_one, pow_zero, pow_one]
  ext i j
  fin_cases i <;> fin_cases j <;>
    simp [cexP, cexPc, Matrix.mul_apply, Fin.sum_univ_two, Matrix.one_apply] <;> norm_num

/-- 3. Explicit 2-state primitive separation between `ℓ2(d_π)` expansion and `ℓ∞` contraction:
    for `cexP = [[1/10, 9/10], [9/10, 1/10]]`, `cexPc = [[0, 9/10], [0, 1/10]]`, target
    stationary distribution `cexD = (1/2, 1/2)` (`cexD ᵥ* cexP = cexD`), `γ = 9/10`, and `L = 2`:
    - `cexP` is stochastic and primitive, `cexD` is strictly positive, sums to `1`, and is
      stationary for `cexP`, and `cexPc` is an admissible cut;
    - For every offset `b : Fin 2 → ℝ`, the pure tabular operator `T_c` expands `V1 = (1, 0)` vs
      `V2 = 0` from squared `ℓ2(d_π)` norm `1/2` to `66808881/100000000`, so every `ℓ2(d_π)`
      Lipschitz constant satisfies `23/20 < ρ` (contrasting with Touati et al., ICML 2018, where
      divergence arose from linear function-approximation projection);
    - Simultaneously, the same operator contracts in unweighted `ℓ∞` with Lipschitz constant `9/10`
      and exact `ℓ∞` modulus `891/1000`. -/
theorem exists_l2_expansion_with_sup_contraction :
    IsStochastic cexP ∧
    cexP.IsPrimitive ∧
    (∀ s, 0 < cexD s) ∧
    (∑ s, cexD s = 1) ∧
    cexD ᵥ* cexP = cexD ∧
    IsCut cexP cexPc ∧
    ∀ b : Fin 2 → ℝ,
      sqNorm cexD (traceCutOp (9 / 10) cexP cexPc 2 b ![1, 0] -
          traceCutOp (9 / 10) cexP cexPc 2 b 0) = 66808881 / 100000000 ∧
      sqNorm cexD ((![1, 0] : Fin 2 → ℝ) - 0) = 1 / 2 ∧
      (∀ ρ : ℝ, IsL2Lipschitz cexD ρ (traceCutOp (9 / 10) cexP cexPc 2 b) → 23 / 20 < ρ) ∧
      IsWSupLipschitz (1 : Fin 2 → ℝ) (9 / 10) (traceCutOp (9 / 10) cexP cexPc 2 b) ∧
      IsLeast {ρ : ℝ | IsWSupLipschitz (1 : Fin 2 → ℝ) ρ (traceCutOp (9 / 10) cexP cexPc 2 b)}
        (891 / 1000) := by
  have hpos : ∀ s s', 0 < cexP s s' := fun i j => by
    fin_cases i <;> fin_cases j <;> norm_num [cexP]
  have hstoch : IsStochastic cexP := ⟨fun i j => (hpos i j).le, fun i => by
    fin_cases i <;> norm_num [cexP, Fin.sum_univ_two]⟩
  have hprim : cexP.IsPrimitive :=
    ⟨fun i j => (hpos i j).le, 1, one_pos, fun i j => by rw [pow_one]; exact hpos i j⟩
  have hd_pos : ∀ s, 0 < cexD s := fun s => by fin_cases s <;> norm_num [cexD]
  have hd_sum : ∑ s, cexD s = 1 := by norm_num [cexD, Fin.sum_univ_two]
  have hd_stat : cexD ᵥ* cexP = cexD := by
    funext j
    fin_cases j <;> norm_num [cexD, cexP, Matrix.vecMul_apply_eq_sum, Fin.sum_univ_two]
  have hcut : IsCut cexP cexPc := fun i j => by
    fin_cases i <;> fin_cases j <;> norm_num [cexP, cexPc]
  refine ⟨hstoch, hprim, hd_pos, hd_sum, hd_stat, hcut, fun b => ?_⟩
  have hsq1 : sqNorm cexD (traceCutOp (9 / 10) cexP cexPc 2 b ![1, 0] -
      traceCutOp (9 / 10) cexP cexPc 2 b 0) = 66808881 / 100000000 := by
    rw [traceCutOp_sub, cex_traceCutLin]
    simp [sqNorm, cexD, Fin.sum_univ_two, Matrix.mulVec, dotProduct]
    norm_num
  have hsq2 : sqNorm cexD ((![1, 0] : Fin 2 → ℝ) - 0) = 1 / 2 := by
    simp [sqNorm, cexD, Fin.sum_univ_two]
  have hexpand : ∀ ρ : ℝ, IsL2Lipschitz cexD ρ (traceCutOp (9 / 10) cexP cexPc 2 b) →
      23 / 20 < ρ := by
    intro ρ hρ
    by_contra hle
    rw [not_lt] at hle
    have h := hρ ![1, 0] 0
    unfold l2Norm at h
    rw [hsq1, hsq2] at h
    have hc : (0 : ℝ) ≤ Real.sqrt (1 / 2) := Real.sqrt_nonneg _
    have h' : Real.sqrt (66808881 / 100000000) ≤ 23 / 20 * Real.sqrt (1 / 2) :=
      h.trans (mul_le_mul_of_nonneg_right hle hc)
    have h'' := pow_le_pow_left₀ (Real.sqrt_nonneg _) h' 2
    rw [mul_pow, Real.sq_sqrt (by norm_num), Real.sq_sqrt (by norm_num)] at h''
    norm_num at h''
  have hiff := fun ρ : ℝ => traceCut_wSup_lipschitz_iff (γ := 9 / 10) (by norm_num) hcut 2 b
    (u := 1) (fun _ => zero_lt_one) ρ
  have hrow : ∀ ρ : ℝ, (∀ s, (traceCutLin (9 / 10) cexP cexPc 2 *ᵥ (1 : Fin 2 → ℝ)) s ≤
      ρ * (1 : Fin 2 → ℝ) s) ↔ 891 / 1000 ≤ ρ := by
    intro ρ
    rw [cex_traceCutLin, Fin.forall_fin_two]
    simp only [mulVec_one_apply, Fin.sum_univ_two, Pi.one_apply, mul_one]
    norm_num
    intro h
    linarith
  refine ⟨hsq1, hsq2, hexpand, (hiff _).mpr ((hrow _).mpr (by norm_num)),
    (hiff _).mpr ((hrow _).mpr le_rfl), fun ρ hρ => (hrow ρ).mp ((hiff ρ).mp hρ)⟩

end

end ComparatorChallenges.RetraceL2Frontier
