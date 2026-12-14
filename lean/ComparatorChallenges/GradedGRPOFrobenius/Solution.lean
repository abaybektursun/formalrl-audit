import Mathlib

/-!
# Binary `{0,1}` `1/|o_i|` Length-Normalized GRPO/GSPO Frobenius Obstruction, Asymptotic Graded Vandermonde Curl & Uncentered Batch-Length Curl

Standalone differential-geometric obstructions to potential / integrating-factor existence for
group-normalized and batch-length-normalized policy-gradient fields (scoped precisely as follows):

1. **Universal `∀ G ≥ 2` binary `{0,1}` `1/|o_i|` length-normalized GRPO/GSPO Frobenius obstruction**:
   for every group size `G ≥ 2` and every strictly antitone nonnegative binary `{0,1}` advantage
   profile `ψ : Fin G → ℝ` (`0 ≤ ψ_{G-1}`), the Bernstein-averaged 1-form
   `ω_{G,ψ}(p, A, C) = α_{G,ψ}(p) dA - α_{G,ψ}(1 - p) dC` on `ℝ³` (with binary success probability
   `p` and `1/|o_i|` length-normalized positive/negative score coordinates `A, C`) has strictly
   positive Frobenius 3-form `ω ∧ dω > 0` on `0 < p < 1`, admitting neither a local `C²` potential
   nor a local nonvanishing differentiable integrating factor. Concrete binary `{0,1}`
   instantiations include population-std (`popStdProfile`), Bessel-std (`besselStdProfile`),
   variance-regularized `√(Var + ε)` std (`epsVarStdProfile`), and additive-std `√Var + ε`
   (`epsAddStdProfile`).
2. **Simplex submersion and linear-statistics lifts (`m ≥ 4` outcomes)**: the finite-`G` binary
   `{0,1}` `1/|o_i|` Frobenius obstruction lifts along any `C²` submersion `φ : Δ^d → ℝ³` with
   `0 < φ(u)_0 < 1` (which exists iff `d ≥ 3`, i.e., `m = d + 1 ≥ 4` outcomes), and in particular
   along any surjective linear statistics map `L : ℝ^d →L[ℝ] ℝ³` whose first component is a
   nonempty block probability `∑_{i ∈ I} u_i` (with arbitrary linear statistics in the other two
   coordinates).
3. **Asymptotic `G → ∞` graded Vandermonde curl (`√(Var + ε)` regularizer)**: on `Δ^d` (`d ≥ 2`),
   the limiting graded-reward 1-form `ω_∞(x) = (Var_{p(x)}(r) + ε)^{-1/2} dJ(x)` satisfies the
   exact Vandermonde exterior derivative identity
   `curlN (omegaInf r ε) x a b = -((r_a - r_d)(r_b - r_d)(r_a - r_b)) / (2 (Var + ε) √(Var + ε))`,
   so `dω_∞ ≠ 0` (no local `C²` potential) iff `r` takes at least 3 distinct reward levels, while
   `ω_∞` remains conformally exact with global integrating factor `√(Var + ε)` (`frob3 = 0` on `Δ³`).
4. **Uncentered binary REINFORCE batch-mean-length normalization curl (`batchScoreFieldG`)**:
   dividing an uncentered `G`-sample binary `{0,1}` REINFORCE score estimator
   (`witnessPay = (0, 1, 0)`, no baseline subtraction) by the batch-mean length `L̄_G` induces an
   exact curl for all `G ≥ 2` that does NOT decay at `O(1/G)` or even tend to `0` when
   `len 0 ≠ len 2`, converging instead to the nonzero limit `(len 2 - len 0) / meanLen²` of
   `(1 / meanLen) dJ` (the same `G → ∞` limiting 1-form and curl shared with centered LOO
   batch-mean-length normalization).
-/

open scoped BigOperators Topology

namespace ComparatorChallenges.GradedGRPOFrobenius

noncomputable section

/-! ### Exterior calculus and simplex chart definitions -/

/-- Exterior derivative of a 1-form `θ` on a real normed space, evaluated on `(v, w)`. -/
def dForm {E : Type*} [NormedAddCommGroup E] [NormedSpace ℝ E]
    (θ : E → (E →L[ℝ] ℝ)) (y : E) (v w : E) : ℝ :=
  fderiv ℝ θ y v w - fderiv ℝ θ y w v

/-- Frobenius 3-form `θ ∧ dθ` at `y`, evaluated on a triple `(v₀, v₁, v₂)`. -/
def frobForm {E : Type*} [NormedAddCommGroup E] [NormedSpace ℝ E]
    (θ : E → (E →L[ℝ] ℝ)) (y : E) (v₀ v₁ v₂ : E) : ℝ :=
  θ y v₀ * dForm θ y v₁ v₂ + θ y v₁ * dForm θ y v₂ v₀ + θ y v₂ * dForm θ y v₀ v₁

/-- Pullback `(φ^* ω)_y = ω_{φ y} ∘ Dφ_y` of a 1-form along `φ : E → F`. -/
def pullback {E F : Type*} [NormedAddCommGroup E] [NormedSpace ℝ E]
    [NormedAddCommGroup F] [NormedSpace ℝ F]
    (φ : E → F) (ω : F → (F →L[ℝ] ℝ)) (y : E) : E →L[ℝ] ℝ :=
  (ω (φ y)).comp (fderiv ℝ φ y)

/-- Exterior derivative coordinate component `(dω)_{ab} = ∂_a ω_b - ∂_b ω_a` on `ℝ^d`. -/
def curlN {d : ℕ} (ω : (Fin d → ℝ) → ((Fin d → ℝ) →L[ℝ] ℝ)) (x : Fin d → ℝ)
    (a b : Fin d) : ℝ :=
  fderiv ℝ ω x (Pi.single a 1) (Pi.single b 1) - fderiv ℝ ω x (Pi.single b 1) (Pi.single a 1)

/-- Coefficient of `ω ∧ dω` with respect to `dx₀ ∧ dx₁ ∧ dx₂` on `ℝ³`. -/
def frob3 (ω : (Fin 3 → ℝ) → ((Fin 3 → ℝ) →L[ℝ] ℝ)) (x : Fin 3 → ℝ) : ℝ :=
  ω x (Pi.single 0 1) * curlN ω x 1 2 +
    ω x (Pi.single 1 1) * curlN ω x 2 0 +
    ω x (Pi.single 2 1) * curlN ω x 0 1

/-- Open chart domain `{u ∈ ℝ^d | u_i > 0, ∑ u_i < 1}` of the `(d + 1)`-outcome simplex. -/
def simplexChartDomain (d : ℕ) : Set (Fin d → ℝ) :=
  {u | (∀ i, 0 < u i) ∧ ∑ i, u i < 1}

/-- Outcome probabilities on `Fin (d + 1)` in standard simplex chart coordinates. -/
def simplexProb {d : ℕ} (x : Fin d → ℝ) (i : Fin (d + 1)) : ℝ :=
  if h : i.1 < d then x ⟨i.1, h⟩ else 1 - ∑ k : Fin d, x k

/-- Expected payoff `J(x) = ∑_i p_i(x) r_i` on `Δ^d`. -/
def expectedPayoff {d : ℕ} (r : Fin (d + 1) → ℝ) (x : Fin d → ℝ) : ℝ :=
  ∑ i : Fin (d + 1), simplexProb x i * r i

/-- Population payoff variance `Var_{p(x)}(r) = ∑_i p_i(x) (r_i - J(x))²` on `Δ^d`. -/
def payoffVar {d : ℕ} (r : Fin (d + 1) → ℝ) (x : Fin d → ℝ) : ℝ :=
  ∑ i : Fin (d + 1), simplexProb x i * (r i - expectedPayoff r x) ^ 2

/-! ### General-`G` Bernstein-averaged binary `{0,1}` `1/|o_i|` GRPO/GSPO 1-forms and concrete std profiles -/

/-- Degree-`(G - 1)` Bernstein average of a group-advantage profile `ψ : Fin G → ℝ`. -/
def alphaPsi (G : ℕ) (ψ : Fin G → ℝ) (p : ℝ) : ℝ :=
  ∑ k : Fin G, ((G - 1).choose k : ℝ) * p ^ (k : ℕ) * (1 - p) ^ (G - 1 - k) * ψ k

/-- Bernstein-averaged 1-form `ω_{G,ψ}(p, A, C) = α_{G,ψ}(p) dA - α_{G,ψ}(1 - p) dC` on `ℝ³`. -/
def omegaPsi (G : ℕ) (ψ : Fin G → ℝ) (x : Fin 3 → ℝ) : (Fin 3 → ℝ) →L[ℝ] ℝ :=
  alphaPsi G ψ (x 0) • ContinuousLinearMap.proj (R := ℝ) (1 : Fin 3) -
    alphaPsi G ψ (1 - x 0) • ContinuousLinearMap.proj (R := ℝ) (2 : Fin 3)

/-- Population-std binary GRPO advantage profile `ψ_k = √((G - 1 - k) / (k + 1))`. -/
def popStdProfile (G : ℕ) (k : Fin G) : ℝ :=
  Real.sqrt (((G : ℝ) - 1 - ((k : ℕ) : ℝ)) / (((k : ℕ) : ℝ) + 1))

/-- Bessel-corrected sample-std profile `ψ_k = √((G - 1)(G - 1 - k) / (G (k + 1)))`. -/
def besselStdProfile (G : ℕ) (k : Fin G) : ℝ :=
  Real.sqrt (((G : ℝ) - 1) * ((G : ℝ) - 1 - ((k : ℕ) : ℝ)) / ((G : ℝ) * (((k : ℕ) : ℝ) + 1)))

/-- Variance-regularized `√(Var + ε)` std profile `(1 - p̂) / √(p̂ (1 - p̂) + ε)` with
    `p̂ = (k + 1) / G`. -/
def epsVarStdProfile (G : ℕ) (ε : ℝ) (k : Fin G) : ℝ :=
  let t : ℝ := (((k : ℕ) : ℝ) + 1) / (G : ℝ)
  (1 - t) / Real.sqrt (t * (1 - t) + ε)

/-- Additive-std `√Var + ε` profile `(1 - p̂) / (√(p̂ (1 - p̂)) + ε)` with `p̂ = (k + 1) / G`. -/
def epsAddStdProfile (G : ℕ) (ε : ℝ) (k : Fin G) : ℝ :=
  let t : ℝ := (((k : ℕ) : ℝ) + 1) / (G : ℝ)
  (1 - t) / (Real.sqrt (t * (1 - t)) + ε)

/-! ### Asymptotic `G → ∞` 1-form (`√(Var + ε)` regularizer) -/

/-- Asymptotic `G → ∞` limiting 1-form `ω_∞(x) = (Var_{p(x)}(r) + ε)^{-1/2} dJ(x)` on `Δ^d`. -/
def omegaInf {d : ℕ} (r : Fin (d + 1) → ℝ) (ε : ℝ) (x : Fin d → ℝ) : (Fin d → ℝ) →L[ℝ] ℝ :=
  (1 / Real.sqrt (payoffVar r x + ε)) •
    ∑ k : Fin d, (r k.castSucc - r (Fin.last d)) • ContinuousLinearMap.proj (R := ℝ) k

/-! ### Uncentered binary REINFORCE batch-mean-length-normalized score field (`G`-sample i.i.d. batch on `Δ²`) -/

/-- Probability coordinates `(x₀, x₁, 1 - x₀ - x₁)` on the 3-outcome simplex. -/
def simplex3 (x : Fin 2 → ℝ) : Fin 3 → ℝ :=
  ![x 0, x 1, 1 - x 0 - x 1]

/-- Coordinate partial derivatives of `simplex3`: `∂_0 p = (1, 0, -1)`, `∂_1 p = (0, 1, -1)`. -/
def dSimplex3 : Fin 2 → Fin 3 → ℝ :=
  ![![1, 0, -1], ![0, 1, -1]]

/-- Outcome payoffs `(0, 1, 0)` for the batch-mean-length curl witness. -/
def witnessPay : Fin 3 → ℝ :=
  ![0, 1, 0]

/-- Expected `G`-sample uncentered binary REINFORCE batch-mean-length-normalized score vector field
    on `Δ²` (sharing the `G → ∞` limiting 1-form `(1 / meanLen) dJ` with centered LOO). -/
def batchScoreFieldG (G : ℕ) (len : Fin 3 → ℝ) (x : Fin 2 → ℝ) (k : Fin 2) : ℝ :=
  ∑ y : Fin G → Fin 3,
    (∏ g : Fin G, simplex3 x (y g)) *
      (((∑ g : Fin G, (dSimplex3 k (y g) / simplex3 x (y g)) * witnessPay (y g)) / (G : ℝ)) /
        ((∑ g : Fin G, len (y g)) / (G : ℝ)))

/-- 2D scalar curl `∂_0 F_1 - ∂_1 F_0` of a vector field `F : ℝ² → ℝ²`. -/
def curl2 (F : (Fin 2 → ℝ) → Fin 2 → ℝ) (x : Fin 2 → ℝ) : ℝ :=
  fderiv ℝ (fun y => F y 1) x (Pi.single 0 1) -
    fderiv ℝ (fun y => F y 0) x (Pi.single 1 1)

/-- Inverse-product moment `E[1 / ((a + S_n)(b + S_n))]` of `n` i.i.d. lengths drawn from `simplex3 x`. -/
def invProdMoment (len : Fin 3 → ℝ) (x : Fin 2 → ℝ) (n : ℕ) (a b : ℝ) : ℝ :=
  ∑ z : Fin n → Fin 3,
    (∏ g : Fin n, simplex3 x (z g)) /
      ((a + ∑ g : Fin n, len (z g)) * (b + ∑ g : Fin n, len (z g)))

/-- Mean length `∑_i p_i(x) len_i` of a single draw from `simplex3 x`. -/
def meanLen (len : Fin 3 → ℝ) (x : Fin 2 → ℝ) : ℝ :=
  ∑ i : Fin 3, simplex3 x i * len i

/-! ### Part 1 helpers: Bernstein averages, Frobenius obstruction, and std profiles -/

private def bernAvg (N : ℕ) (c : Fin (N + 1) → ℝ) (p : ℝ) : ℝ :=
  ∑ k : Fin (N + 1), (N.choose k : ℝ) * p ^ (k : ℕ) * (1 - p) ^ (N - k) * c k

private def alphaPsiDeriv (G : ℕ) (ψ : Fin G → ℝ) (p : ℝ) : ℝ :=
  ((G - 1 : ℕ) : ℝ) * ∑ k : Fin (G - 1),
    ((G - 2).choose k : ℝ) * p ^ (k : ℕ) * (1 - p) ^ (G - 2 - k) *
      (ψ ⟨k + 1, Nat.add_lt_of_lt_sub k.isLt⟩ - ψ ⟨k, lt_of_lt_of_le k.isLt (Nat.sub_le G 1)⟩)

private lemma alphaPsi_succ (N : ℕ) (ψ : Fin (N + 1) → ℝ) (p : ℝ) :
    alphaPsi (N + 1) ψ p = bernAvg N ψ p := rfl

private lemma alphaPsiDeriv_succ_succ (N : ℕ) (ψ : Fin (N + 2) → ℝ) (p : ℝ) :
    alphaPsiDeriv (N + 2) ψ p =
      ((N : ℝ) + 1) * bernAvg N (fun j => ψ j.succ - ψ j.castSucc) p := by
  have h : alphaPsiDeriv (N + 2) ψ p =
      ((N + 1 : ℕ) : ℝ) * bernAvg N (fun j => ψ j.succ - ψ j.castSucc) p := rfl
  rw [h]
  push_cast
  rfl

private lemma hasDerivAt_bernAvg_succ (N : ℕ) (c : Fin (N + 2) → ℝ) (p : ℝ) :
    HasDerivAt (bernAvg (N + 1) c)
      (((N : ℝ) + 1) * bernAvg N (fun j => c j.succ - c j.castSucc) p) p := by
  have hterm : ∀ k ∈ (Finset.univ : Finset (Fin (N + 2))),
      HasDerivAt
        (fun y : ℝ => ((N + 1).choose k : ℝ) * y ^ (k : ℕ) * (1 - y) ^ (N + 1 - k) * c k)
        ((((N + 1).choose k : ℝ) * (((k : ℕ) : ℝ) * p ^ ((k : ℕ) - 1)) * (1 - p) ^ (N + 1 - k) +
          ((N + 1).choose k : ℝ) * p ^ (k : ℕ) *
            (((N + 1 - k : ℕ) : ℝ) * (1 - p) ^ (N + 1 - k - 1) * (-1))) * c k) p := by
    intro k _
    exact (((hasDerivAt_pow (k : ℕ) p).const_mul _).fun_mul
      (((hasDerivAt_id' p).const_sub 1).fun_pow (N + 1 - k))).mul_const (c k)
  have hsum := HasDerivAt.fun_sum hterm
  refine hsum.congr_deriv ?_
  have e1 : ∀ j : Fin (N + 1),
      (((N + 1).choose ((j : ℕ) + 1) : ℕ) : ℝ) * (((j : ℕ) + 1 : ℕ) : ℝ) =
        ((N : ℝ) + 1) * ((N.choose j : ℕ) : ℝ) := by
    intro j
    have h := congrArg (Nat.cast : ℕ → ℝ) (Nat.add_one_mul_choose_eq N j)
    simp only [Nat.cast_mul, Nat.cast_add, Nat.cast_one] at h
    rw [h]
    push_cast
    ring
  have e2 : ∀ j : Fin (N + 1),
      (((N + 1).choose (j : ℕ) : ℕ) : ℝ) * ((N + 1 - (j : ℕ) : ℕ) : ℝ) =
        ((N : ℝ) + 1) * ((N.choose j : ℕ) : ℝ) := by
    intro j
    have h := congrArg (Nat.cast : ℕ → ℝ) (Nat.choose_mul_succ_eq N j)
    simp only [Nat.cast_mul, Nat.cast_add, Nat.cast_one] at h
    rw [← h]
    ring
  have hS : (∑ k : Fin (N + 2),
        ((N + 1).choose k : ℝ) * (((k : ℕ) : ℝ) * p ^ ((k : ℕ) - 1)) * (1 - p) ^ (N + 1 - k) *
          c k) =
      ∑ j : Fin (N + 1),
        ((N : ℝ) + 1) * ((N.choose j : ℝ) * p ^ (j : ℕ) * (1 - p) ^ (N - j) * c j.succ) := by
    rw [Fin.sum_univ_succ]
    simp only [Fin.val_zero, Nat.cast_zero, zero_mul, mul_zero, zero_add, Fin.val_succ,
      Nat.add_sub_cancel, Nat.add_sub_add_right]
    refine Finset.sum_congr rfl fun j _ => ?_
    linear_combination (p ^ (j : ℕ) * (1 - p) ^ (N - j) * c j.succ) * e1 j
  have hR : (∑ k : Fin (N + 2),
        ((N + 1).choose k : ℝ) * p ^ (k : ℕ) *
          (((N + 1 - k : ℕ) : ℝ) * (1 - p) ^ (N + 1 - k - 1) * (-1)) * c k) =
      ∑ j : Fin (N + 1),
        -(((N : ℝ) + 1) * ((N.choose j : ℝ) * p ^ (j : ℕ) * (1 - p) ^ (N - j) * c j.castSucc)) := by
    rw [Fin.sum_univ_castSucc]
    simp only [Fin.val_last, Nat.sub_self, Nat.cast_zero, zero_mul, mul_zero, add_zero,
      Fin.val_castSucc]
    refine Finset.sum_congr rfl fun j _ => ?_
    have hj : N + 1 - (j : ℕ) - 1 = N - j := by omega
    rw [hj]
    linear_combination (-(p ^ (j : ℕ) * (1 - p) ^ (N - j) * c j.castSucc)) * e2 j
  conv_lhs => simp only [add_mul, Finset.sum_add_distrib]
  rw [hS, hR, ← Finset.sum_add_distrib]
  unfold bernAvg
  rw [Finset.mul_sum]
  refine Finset.sum_congr rfl fun j _ => ?_
  ring

private lemma hasDerivAt_alphaPsi (G : ℕ) (ψ : Fin G → ℝ) (p : ℝ) :
    HasDerivAt (alphaPsi G ψ) (alphaPsiDeriv G ψ p) p := by
  rcases G with _ | _ | N
  · have h0 : alphaPsi 0 ψ = fun _ => (0 : ℝ) := funext fun _ => by simp [alphaPsi]
    have h1 : alphaPsiDeriv 0 ψ p = 0 := by simp [alphaPsiDeriv]
    rw [h0, h1]
    exact hasDerivAt_const p 0
  · have h0 : alphaPsi 1 ψ = fun _ => ψ 0 := funext fun _ => by simp [alphaPsi]
    have h1 : alphaPsiDeriv 1 ψ p = 0 := by simp [alphaPsiDeriv]
    rw [h0, h1]
    exact hasDerivAt_const p _
  · rw [alphaPsiDeriv_succ_succ]
    exact hasDerivAt_bernAvg_succ N ψ p

private lemma bernWeight_pos (N : ℕ) (k : Fin (N + 1)) (p : ℝ) (hp0 : 0 < p) (hp1 : p < 1) :
    0 < (N.choose k : ℝ) * p ^ (k : ℕ) * (1 - p) ^ (N - k) := by
  have hc : (0 : ℝ) < (N.choose k : ℝ) := by
    exact_mod_cast Nat.choose_pos (Nat.lt_succ_iff.mp k.isLt)
  have h1p : (0 : ℝ) < 1 - p := by linarith
  positivity

private lemma bernAvg_lt_bernAvg (N : ℕ) (c d : Fin (N + 1) → ℝ) (p : ℝ) (hp0 : 0 < p)
    (hp1 : p < 1) (hle : ∀ k, c k ≤ d k) (hlt : ∃ k, c k < d k) :
    bernAvg N c p < bernAvg N d p := by
  obtain ⟨k0, hk0⟩ := hlt
  exact Finset.sum_lt_sum
    (fun k _ => mul_le_mul_of_nonneg_left (hle k) (bernWeight_pos N k p hp0 hp1).le)
    ⟨k0, Finset.mem_univ _, mul_lt_mul_of_pos_left hk0 (bernWeight_pos N k0 p hp0 hp1)⟩

private lemma bernAvg_zero (N : ℕ) (p : ℝ) : bernAvg N (fun _ => 0) p = 0 := by
  simp [bernAvg]

private lemma alphaPsi_pos (G : ℕ) (ψ : Fin G → ℝ) (hnonneg : ∀ k, 0 ≤ ψ k) (hpos : ∃ k, 0 < ψ k)
    (p : ℝ) (hp0 : 0 < p) (hp1 : p < 1) : 0 < alphaPsi G ψ p := by
  rcases G with _ | N
  · obtain ⟨k, _⟩ := hpos
    exact k.elim0
  · rw [alphaPsi_succ, ← bernAvg_zero N p]
    exact bernAvg_lt_bernAvg N _ ψ p hp0 hp1 hnonneg hpos

private lemma alphaPsiDeriv_neg (G : ℕ) (ψ : Fin G → ℝ) (hanti : Antitone ψ)
    (hnonconst : ∃ i j, ψ i ≠ ψ j) (p : ℝ) (hp0 : 0 < p) (hp1 : p < 1) :
    alphaPsiDeriv G ψ p < 0 := by
  rcases G with _ | _ | N
  · obtain ⟨i, _⟩ := hnonconst
    exact i.elim0
  · obtain ⟨i, j, hij⟩ := hnonconst
    exact absurd (congrArg ψ (Fin.ext (by have := i.isLt; have := j.isLt; omega))) hij
  · rw [alphaPsiDeriv_succ_succ]
    have hle : ∀ j : Fin (N + 1), ψ j.succ - ψ j.castSucc ≤ 0 := fun j =>
      sub_nonpos.mpr (hanti (Fin.castSucc_lt_succ).le)
    have hlt : ∃ j : Fin (N + 1), ψ j.succ - ψ j.castSucc < 0 := by
      by_contra hcon
      push Not at hcon
      have hmono : Monotone ψ := Fin.monotone_iff_le_succ.mpr fun j => by
        have := hcon j
        linarith
      obtain ⟨i, j, hij⟩ := hnonconst
      rcases le_total i j with h | h
      · exact hij (le_antisymm (hmono h) (hanti h))
      · exact hij (le_antisymm (hanti h) (hmono h))
    have hneg : bernAvg N (fun j => ψ j.succ - ψ j.castSucc) p < 0 := by
      rw [← bernAvg_zero N p]
      exact bernAvg_lt_bernAvg N _ _ p hp0 hp1 hle hlt
    have hN : (0 : ℝ) < (N : ℝ) + 1 := by positivity
    exact mul_neg_of_pos_of_neg hN hneg

private lemma hasFDerivAt_coordForm (a b : ℝ → ℝ) (a' b' : ℝ) (x : Fin 3 → ℝ)
    (ha : HasDerivAt a a' (x 0)) (hb : HasDerivAt b b' (x 0)) :
    HasFDerivAt
      (fun y : Fin 3 → ℝ =>
        (a (y 0) • ContinuousLinearMap.proj (R := ℝ) (1 : Fin 3) +
          b (y 0) • ContinuousLinearMap.proj (R := ℝ) (2 : Fin 3) : (Fin 3 → ℝ) →L[ℝ] ℝ))
      ((a' • (ContinuousLinearMap.proj (R := ℝ) (0 : Fin 3) : (Fin 3 → ℝ) →L[ℝ] ℝ)).smulRight
          (ContinuousLinearMap.proj (R := ℝ) (1 : Fin 3) : (Fin 3 → ℝ) →L[ℝ] ℝ) +
        (b' • (ContinuousLinearMap.proj (R := ℝ) (0 : Fin 3) : (Fin 3 → ℝ) →L[ℝ] ℝ)).smulRight
          (ContinuousLinearMap.proj (R := ℝ) (2 : Fin 3) : (Fin 3 → ℝ) →L[ℝ] ℝ)) x := by
  have h0 : HasFDerivAt (fun y : Fin 3 → ℝ => y 0)
      (ContinuousLinearMap.proj (R := ℝ) (0 : Fin 3) : (Fin 3 → ℝ) →L[ℝ] ℝ) x :=
    hasFDerivAt_apply 0 x
  have hA := ha.comp_hasFDerivAt x h0
  have hB := hb.comp_hasFDerivAt x h0
  exact (hA.smul_const
      (ContinuousLinearMap.proj (R := ℝ) (1 : Fin 3) : (Fin 3 → ℝ) →L[ℝ] ℝ)).add
    (hB.smul_const (ContinuousLinearMap.proj (R := ℝ) (2 : Fin 3) : (Fin 3 → ℝ) →L[ℝ] ℝ))

private lemma frob3_coordForm (a b : ℝ → ℝ) (a' b' : ℝ) (x : Fin 3 → ℝ)
    (ha : HasDerivAt a a' (x 0)) (hb : HasDerivAt b b' (x 0)) :
    frob3 (fun y : Fin 3 → ℝ =>
        a (y 0) • ContinuousLinearMap.proj (R := ℝ) (1 : Fin 3) +
          b (y 0) • ContinuousLinearMap.proj (R := ℝ) (2 : Fin 3)) x =
      b (x 0) * a' - a (x 0) * b' := by
  have hD := (hasFDerivAt_coordForm a b a' b' x ha hb).fderiv
  unfold frob3 curlN
  rw [hD]
  simp only [Fin.isValue, add_apply, smul_apply, ContinuousLinearMap.proj_apply, ne_eq,
    one_ne_zero, not_false_eq_true, Pi.single_eq_of_ne, smul_eq_mul, mul_zero, Fin.reduceEq,
    add_zero, ContinuousLinearMap.smulRight_apply, zero_ne_one, zero_smul, zero_apply, sub_self,
    Pi.single_eq_same, mul_one, zero_add, zero_sub, mul_neg, sub_zero]
  ring

private lemma omegaPsi_eq_coordForm (G : ℕ) (ψ : Fin G → ℝ) :
    omegaPsi G ψ = fun y : Fin 3 → ℝ =>
      alphaPsi G ψ (y 0) • ContinuousLinearMap.proj (R := ℝ) (1 : Fin 3) +
        (-alphaPsi G ψ (1 - y 0)) • ContinuousLinearMap.proj (R := ℝ) (2 : Fin 3) := by
  funext y
  unfold omegaPsi
  module

private lemma hasDerivAt_neg_alphaPsi_reflect (G : ℕ) (ψ : Fin G → ℝ) (p : ℝ) :
    HasDerivAt (fun t : ℝ => -alphaPsi G ψ (1 - t)) (alphaPsiDeriv G ψ (1 - p)) p := by
  have h1 : HasDerivAt (fun t : ℝ => alphaPsi G ψ (1 - t)) (alphaPsiDeriv G ψ (1 - p) * (-1)) p :=
    (hasDerivAt_alphaPsi G ψ (1 - p)).comp p ((hasDerivAt_id' p).const_sub 1)
  have h2 := h1.fun_neg
  convert h2 using 1
  ring

private lemma differentiableAt_omegaPsi (G : ℕ) (ψ : Fin G → ℝ) (x : Fin 3 → ℝ) :
    DifferentiableAt ℝ (omegaPsi G ψ) x := by
  rw [omegaPsi_eq_coordForm]
  exact (hasFDerivAt_coordForm (alphaPsi G ψ) (fun t : ℝ => -alphaPsi G ψ (1 - t)) _ _ x
    (hasDerivAt_alphaPsi G ψ (x 0)) (hasDerivAt_neg_alphaPsi_reflect G ψ (x 0))).differentiableAt

private lemma frob3_omegaPsi (G : ℕ) (ψ : Fin G → ℝ) (x : Fin 3 → ℝ) :
    frob3 (omegaPsi G ψ) x =
      -(alphaPsi G ψ (1 - x 0) * alphaPsiDeriv G ψ (x 0) +
        alphaPsi G ψ (x 0) * alphaPsiDeriv G ψ (1 - x 0)) := by
  have h := frob3_coordForm (alphaPsi G ψ) (fun t : ℝ => -alphaPsi G ψ (1 - t)) _ _ x
    (hasDerivAt_alphaPsi G ψ (x 0)) (hasDerivAt_neg_alphaPsi_reflect G ψ (x 0))
  rw [omegaPsi_eq_coordForm]
  refine h.trans ?_
  ring

private lemma frob3_omegaPsi_pos (G : ℕ) (hG : 2 ≤ G) (ψ : Fin G → ℝ) (hψ : StrictAnti ψ)
    (hlast : 0 ≤ ψ ⟨G - 1, by omega⟩) (x : Fin 3 → ℝ) (hx0 : 0 < x 0) (hx1 : x 0 < 1) :
    0 < frob3 (omegaPsi G ψ) x := by
  have hnonneg : ∀ k : Fin G, 0 ≤ ψ k := fun k => by
    refine hlast.trans (hψ.antitone ?_)
    rw [Fin.le_def]
    have := k.isLt
    show (k : ℕ) ≤ G - 1
    omega
  have hnonconst : ∃ i j : Fin G, ψ i ≠ ψ j :=
    ⟨⟨0, by omega⟩, ⟨1, by omega⟩, (hψ (by rw [Fin.lt_def]; exact Nat.zero_lt_one)).ne'⟩
  have hpos : ∃ k : Fin G, 0 < ψ k := by
    obtain ⟨i, j, hij⟩ := hnonconst
    rcases lt_or_gt_of_ne hij with h | h
    · exact ⟨j, lt_of_le_of_lt (hnonneg i) h⟩
    · exact ⟨i, lt_of_le_of_lt (hnonneg j) h⟩
  have hq0 : 0 < 1 - x 0 := by linarith
  have hq1 : 1 - x 0 < 1 := by linarith
  have ha := alphaPsi_pos G ψ hnonneg hpos (x 0) hx0 hx1
  have ha' := alphaPsi_pos G ψ hnonneg hpos (1 - x 0) hq0 hq1
  have hd := alphaPsiDeriv_neg G ψ hψ.antitone hnonconst (x 0) hx0 hx1
  have hd' := alphaPsiDeriv_neg G ψ hψ.antitone hnonconst (1 - x 0) hq0 hq1
  rw [frob3_omegaPsi]
  have h1 := mul_neg_of_pos_of_neg ha' hd
  have h2 := mul_neg_of_pos_of_neg ha hd'
  linarith

private lemma frobForm_eq_zero_of_integratingFactor
    {E : Type*} [NormedAddCommGroup E] [NormedSpace ℝ E]
    (θ : E → (E →L[ℝ] ℝ)) (y : E)
    (h : ∃ (μ : E → ℝ) (U : E → ℝ), DifferentiableAt ℝ μ y ∧ μ y ≠ 0 ∧ ContDiffAt ℝ 2 U y ∧
      ∀ᶠ z in nhds y, fderiv ℝ U z = μ z • θ z) (v₀ v₁ v₂ : E) :
    frobForm θ y v₀ v₁ v₂ = 0 := by
  obtain ⟨μ, U, hμ, hμ0, hU, hev⟩ := h
  have hθ : DifferentiableAt ℝ θ y := by
    have hdU : DifferentiableAt ℝ (fderiv ℝ U) y :=
      (hU.fderiv_right (m := 1) (by norm_num)).differentiableAt one_ne_zero
    have hne : ∀ᶠ z in nhds y, μ z ≠ 0 := hμ.continuousAt.eventually_ne hμ0
    have hd : DifferentiableAt ℝ (fun z => (μ z)⁻¹ • fderiv ℝ U z) y :=
      (hμ.fun_inv hμ0).fun_smul hdU
    refine hd.congr_of_eventuallyEq ?_
    filter_upwards [hev, hne] with z hz hz0
    rw [hz, smul_smul, inv_mul_cancel₀ hz0, one_smul]
  have hsymm : IsSymmSndFDerivAt ℝ U y := hU.isSymmSndFDerivAt (by simp)
  have hfd : fderiv ℝ (fderiv ℝ U) y =
      μ y • fderiv ℝ θ y + (fderiv ℝ μ y).smulRight (θ y) := by
    have h1 : fderiv ℝ U =ᶠ[nhds y] fun z => μ z • θ z := hev
    rw [h1.fderiv_eq]
    exact (hμ.hasFDerivAt.fun_smul hθ.hasFDerivAt).fderiv
  have key : ∀ v w : E,
      μ y * dForm θ y v w = fderiv ℝ μ y w * θ y v - fderiv ℝ μ y v * θ y w := by
    intro v w
    have h2 := hsymm v w
    rw [hfd] at h2
    simp only [add_apply, smul_apply, ContinuousLinearMap.smulRight_apply, smul_eq_mul] at h2
    unfold dForm
    linarith
  have hmul : μ y * frobForm θ y v₀ v₁ v₂ = 0 := by
    unfold frobForm
    linear_combination (θ y v₀) * key v₁ v₂ + (θ y v₁) * key v₂ v₀ + (θ y v₂) * key v₀ v₁
  exact (mul_eq_zero.mp hmul).resolve_left hμ0

private lemma frobForm_eq_zero_of_potential
    {E : Type*} [NormedAddCommGroup E] [NormedSpace ℝ E]
    (θ : E → (E →L[ℝ] ℝ)) (y : E)
    (h : ∃ U : E → ℝ, ContDiffAt ℝ 2 U y ∧ ∀ᶠ z in nhds y, fderiv ℝ U z = θ z)
    (v₀ v₁ v₂ : E) : frobForm θ y v₀ v₁ v₂ = 0 := by
  obtain ⟨U, hU, hev⟩ := h
  refine frobForm_eq_zero_of_integratingFactor θ y
    ⟨fun _ => 1, U, differentiableAt_const _, one_ne_zero, hU, ?_⟩ v₀ v₁ v₂
  filter_upwards [hev] with z hz
  rw [hz, one_smul]

private lemma strictAnti_popStdProfile (G : ℕ) : StrictAnti (popStdProfile G) := by
  intro i j hij
  have hij' : ((i : ℕ) : ℝ) + 1 ≤ ((j : ℕ) : ℝ) := by
    exact_mod_cast (show (i : ℕ) + 1 ≤ j from hij)
  have hj : ((j : ℕ) : ℝ) + 1 ≤ (G : ℝ) := by exact_mod_cast j.isLt
  have hi0 : (0 : ℝ) ≤ ((i : ℕ) : ℝ) := Nat.cast_nonneg _
  unfold popStdProfile
  apply Real.sqrt_lt_sqrt
  · apply div_nonneg <;> linarith
  · rw [div_lt_div_iff₀ (by linarith) (by linarith)]
    nlinarith [mul_pos (show (0 : ℝ) < G by linarith)
      (show (0 : ℝ) < ((j : ℕ) : ℝ) - ((i : ℕ) : ℝ) by linarith)]

private lemma popStdProfile_last (G : ℕ) (h : G - 1 < G) : popStdProfile G ⟨G - 1, h⟩ = 0 := by
  unfold popStdProfile
  have hG : 0 < G := by omega
  have hc : ((G - 1 : ℕ) : ℝ) = (G : ℝ) - 1 := Nat.cast_pred hG
  rw [show (((⟨G - 1, h⟩ : Fin G) : ℕ) : ℝ) = (G : ℝ) - 1 from hc, sub_self, zero_div,
    Real.sqrt_zero]

private lemma strictAnti_besselStdProfile (G : ℕ) : StrictAnti (besselStdProfile G) := by
  intro i j hij
  have hij' : ((i : ℕ) : ℝ) + 1 ≤ ((j : ℕ) : ℝ) := by
    exact_mod_cast (show (i : ℕ) + 1 ≤ j from hij)
  have hj : ((j : ℕ) : ℝ) + 1 ≤ (G : ℝ) := by exact_mod_cast j.isLt
  have hi0 : (0 : ℝ) ≤ ((i : ℕ) : ℝ) := Nat.cast_nonneg _
  have hG : (0 : ℝ) < G := by linarith
  have hG1 : (0 : ℝ) < (G : ℝ) - 1 := by linarith
  unfold besselStdProfile
  apply Real.sqrt_lt_sqrt
  · apply div_nonneg
    · apply mul_nonneg <;> linarith
    · apply mul_nonneg <;> linarith
  · rw [div_lt_div_iff₀ (mul_pos hG (by linarith)) (mul_pos hG (by linarith))]
    nlinarith [mul_pos (mul_pos hG1 hG) (mul_pos hG
      (show (0 : ℝ) < ((j : ℕ) : ℝ) - ((i : ℕ) : ℝ) by linarith))]

private lemma besselStdProfile_last (G : ℕ) (h : G - 1 < G) :
    besselStdProfile G ⟨G - 1, h⟩ = 0 := by
  unfold besselStdProfile
  have hG : 0 < G := by omega
  have hc : ((G - 1 : ℕ) : ℝ) = (G : ℝ) - 1 := Nat.cast_pred hG
  rw [show (((⟨G - 1, h⟩ : Fin G) : ℕ) : ℝ) = (G : ℝ) - 1 from hc, sub_self, mul_zero, zero_div,
    Real.sqrt_zero]

private lemma strictAnti_epsVarStdProfile (G : ℕ) (ε : ℝ) (hε : 0 < ε) :
    StrictAnti (epsVarStdProfile G ε) := by
  intro i j hij
  have hi_lt_j : ((i : ℕ) : ℝ) < ((j : ℕ) : ℝ) := Nat.cast_lt.mpr hij
  have hj_le : ((j : ℕ) : ℝ) + 1 ≤ (G : ℝ) := by exact_mod_cast j.isLt
  have hG : (0 : ℝ) < (G : ℝ) := by linarith [Nat.cast_nonneg (α := ℝ) (j : ℕ)]
  set t1 : ℝ := (((i : ℕ) : ℝ) + 1) / (G : ℝ)
  set t2 : ℝ := (((j : ℕ) : ℝ) + 1) / (G : ℝ)
  have ht1_pos : 0 < t1 := by positivity
  have ht1_lt : t1 < t2 := div_lt_div_of_pos_right (by linarith) hG
  have ht2_le : t2 ≤ 1 := (div_le_one hG).mpr hj_le
  have h1t2 : 0 ≤ 1 - t2 := by linarith
  have h1t1 : 0 < 1 - t1 := by linarith
  have hd1 : 0 < t1 * (1 - t1) + ε := by nlinarith
  have hd2 : 0 < t2 * (1 - t2) + ε := by nlinarith
  show (1 - t2) / Real.sqrt (t2 * (1 - t2) + ε) < (1 - t1) / Real.sqrt (t1 * (1 - t1) + ε)
  rw [div_lt_div_iff₀ (Real.sqrt_pos.mpr hd2) (Real.sqrt_pos.mpr hd1)]
  have hsq : ((1 - t2) * Real.sqrt (t1 * (1 - t1) + ε)) ^ 2 <
      ((1 - t1) * Real.sqrt (t2 * (1 - t2) + ε)) ^ 2 := by
    rw [mul_pow, mul_pow, Real.sq_sqrt hd1.le, Real.sq_sqrt hd2.le]
    have hfact : (1 - t1) ^ 2 * (t2 * (1 - t2) + ε) - (1 - t2) ^ 2 * (t1 * (1 - t1) + ε) =
        (t2 - t1) * ((1 - t1) * (1 - t2) + ε * ((1 - t1) + (1 - t2))) := by ring
    have hpos_rhs : 0 < (t2 - t1) * ((1 - t1) * (1 - t2) + ε * ((1 - t1) + (1 - t2))) :=
      mul_pos (by linarith) (add_pos_of_nonneg_of_pos (mul_nonneg h1t1.le h1t2)
        (mul_pos hε (by linarith)))
    linarith
  exact lt_of_pow_lt_pow_left₀ 2 (mul_nonneg h1t1.le (Real.sqrt_nonneg _)) hsq

private lemma epsVarStdProfile_last (G : ℕ) (ε : ℝ) (h : G - 1 < G) :
    epsVarStdProfile G ε ⟨G - 1, h⟩ = 0 := by
  have hG : 0 < G := by omega
  have hc : ((G - 1 : ℕ) : ℝ) = (G : ℝ) - 1 := Nat.cast_pred hG
  have hGne : (G : ℝ) ≠ 0 := Nat.cast_ne_zero.mpr hG.ne'
  unfold epsVarStdProfile
  dsimp only
  rw [hc, sub_add_cancel, div_self hGne, sub_self, zero_div]

private lemma strictAnti_epsAddStdProfile (G : ℕ) (ε : ℝ) (hε : 0 < ε) :
    StrictAnti (epsAddStdProfile G ε) := by
  intro i j hij
  have hi_lt_j : ((i : ℕ) : ℝ) < ((j : ℕ) : ℝ) := Nat.cast_lt.mpr hij
  have hj_le : ((j : ℕ) : ℝ) + 1 ≤ (G : ℝ) := by exact_mod_cast j.isLt
  have hG : (0 : ℝ) < (G : ℝ) := by linarith [Nat.cast_nonneg (α := ℝ) (j : ℕ)]
  set t1 : ℝ := (((i : ℕ) : ℝ) + 1) / (G : ℝ)
  set t2 : ℝ := (((j : ℕ) : ℝ) + 1) / (G : ℝ)
  have ht1_pos : 0 < t1 := by positivity
  have ht1_lt : t1 < t2 := div_lt_div_of_pos_right (by linarith) hG
  have ht2_le : t2 ≤ 1 := (div_le_one hG).mpr hj_le
  have h1t2 : 0 ≤ 1 - t2 := by linarith
  have h1t1 : 0 < 1 - t1 := by linarith
  have hp1 : 0 ≤ t1 * (1 - t1) := by nlinarith
  have hp2 : 0 ≤ t2 * (1 - t2) := by nlinarith
  have hd1 : 0 < Real.sqrt (t1 * (1 - t1)) + ε := by linarith [Real.sqrt_nonneg (t1 * (1 - t1))]
  have hd2 : 0 < Real.sqrt (t2 * (1 - t2)) + ε := by linarith [Real.sqrt_nonneg (t2 * (1 - t2))]
  show (1 - t2) / (Real.sqrt (t2 * (1 - t2)) + ε) < (1 - t1) / (Real.sqrt (t1 * (1 - t1)) + ε)
  rw [div_lt_div_iff₀ hd2 hd1]
  have hsq : ((1 - t2) * Real.sqrt (t1 * (1 - t1))) ^ 2 ≤
      ((1 - t1) * Real.sqrt (t2 * (1 - t2))) ^ 2 := by
    rw [mul_pow, mul_pow, Real.sq_sqrt hp1, Real.sq_sqrt hp2]
    have hfact : (1 - t1) ^ 2 * (t2 * (1 - t2)) - (1 - t2) ^ 2 * (t1 * (1 - t1)) =
        (1 - t1) * (1 - t2) * (t2 - t1) := by ring
    have hnn : 0 ≤ (1 - t1) * (1 - t2) * (t2 - t1) :=
      mul_nonneg (mul_nonneg h1t1.le h1t2) (by linarith)
    linarith
  have hle : (1 - t2) * Real.sqrt (t1 * (1 - t1)) ≤ (1 - t1) * Real.sqrt (t2 * (1 - t2)) :=
    le_of_sq_le_sq hsq (mul_nonneg h1t1.le (Real.sqrt_nonneg _))
  nlinarith

private lemma epsAddStdProfile_last (G : ℕ) (ε : ℝ) (h : G - 1 < G) :
    epsAddStdProfile G ε ⟨G - 1, h⟩ = 0 := by
  have hG : 0 < G := by omega
  have hc : ((G - 1 : ℕ) : ℝ) = (G : ℝ) - 1 := Nat.cast_pred hG
  have hGne : (G : ℝ) ≠ 0 := Nat.cast_ne_zero.mpr hG.ne'
  unfold epsAddStdProfile
  dsimp only
  rw [hc, sub_add_cancel, div_self hGne, sub_self, zero_div]

/-! ### Part 2 helpers: pullback naturality and simplex submersions -/

private lemma fderiv_pullback_apply
    {E F : Type*} [NormedAddCommGroup E] [NormedSpace ℝ E]
    [NormedAddCommGroup F] [NormedSpace ℝ F]
    (φ : E → F) (ω : F → (F →L[ℝ] ℝ)) (y : E)
    (hφ : ContDiffAt ℝ 2 φ y) (hω : DifferentiableAt ℝ ω (φ y)) (v w : E) :
    fderiv ℝ (pullback φ ω) y v w =
      ω (φ y) (fderiv ℝ (fderiv ℝ φ) y v w) +
        fderiv ℝ ω (φ y) (fderiv ℝ φ y v) (fderiv ℝ φ y w) := by
  have hφ1 : DifferentiableAt ℝ φ y := hφ.differentiableAt two_ne_zero
  have hφ2 : DifferentiableAt ℝ (fderiv ℝ φ) y :=
    (hφ.fderiv_right (m := 1) (by norm_num)).differentiableAt one_ne_zero
  have hc : HasFDerivAt (fun z => ω (φ z)) ((fderiv ℝ ω (φ y)).comp (fderiv ℝ φ y)) y :=
    hω.hasFDerivAt.comp y hφ1.hasFDerivAt
  have h := hc.clm_comp hφ2.hasFDerivAt
  have e : pullback φ ω = fun z => (ω (φ z)).comp (fderiv ℝ φ z) := rfl
  rw [e, h.fderiv]
  rfl

private lemma dForm_pullback
    {E F : Type*} [NormedAddCommGroup E] [NormedSpace ℝ E]
    [NormedAddCommGroup F] [NormedSpace ℝ F]
    (φ : E → F) (ω : F → (F →L[ℝ] ℝ)) (y : E)
    (hφ : ContDiffAt ℝ 2 φ y) (hω : DifferentiableAt ℝ ω (φ y)) (v w : E) :
    dForm (pullback φ ω) y v w = dForm ω (φ y) (fderiv ℝ φ y v) (fderiv ℝ φ y w) := by
  have hsymm : IsSymmSndFDerivAt ℝ φ y := hφ.isSymmSndFDerivAt (by simp)
  unfold dForm
  rw [fderiv_pullback_apply φ ω y hφ hω v w, fderiv_pullback_apply φ ω y hφ hω w v, hsymm v w]
  ring

private lemma frobForm_pullback
    {E F : Type*} [NormedAddCommGroup E] [NormedSpace ℝ E]
    [NormedAddCommGroup F] [NormedSpace ℝ F]
    (φ : E → F) (ω : F → (F →L[ℝ] ℝ)) (y : E)
    (hφ : ContDiffAt ℝ 2 φ y) (hω : DifferentiableAt ℝ ω (φ y)) (v₀ v₁ v₂ : E) :
    frobForm (pullback φ ω) y v₀ v₁ v₂ =
      frobForm ω (φ y) (fderiv ℝ φ y v₀) (fderiv ℝ φ y v₁) (fderiv ℝ φ y v₂) := by
  unfold frobForm
  rw [dForm_pullback φ ω y hφ hω, dForm_pullback φ ω y hφ hω, dForm_pullback φ ω y hφ hω]
  rfl

private lemma pullback_omegaPsi_obstruction
    {E : Type*} [NormedAddCommGroup E] [NormedSpace ℝ E]
    (φ : E → (Fin 3 → ℝ)) (y : E)
    (hφ : ContDiffAt ℝ 2 φ y) (hsurj : Function.Surjective (fderiv ℝ φ y))
    (hy0 : 0 < φ y 0) (hy1 : φ y 0 < 1)
    (G : ℕ) (hG : 2 ≤ G) (ψ : Fin G → ℝ) (hψ : StrictAnti ψ)
    (hlast : 0 ≤ ψ ⟨G - 1, by omega⟩) :
    (∃ v₀ v₁ v₂ : E, 0 < frobForm (pullback φ (omegaPsi G ψ)) y v₀ v₁ v₂) ∧
    (¬ ∃ U : E → ℝ, ContDiffAt ℝ 2 U y ∧
      ∀ᶠ z in nhds y, fderiv ℝ U z = pullback φ (omegaPsi G ψ) z) ∧
    (¬ ∃ (μ : E → ℝ) (U : E → ℝ), DifferentiableAt ℝ μ y ∧ μ y ≠ 0 ∧ ContDiffAt ℝ 2 U y ∧
      ∀ᶠ z in nhds y, fderiv ℝ U z = μ z • pullback φ (omegaPsi G ψ) z) := by
  have hω : DifferentiableAt ℝ (omegaPsi G ψ) (φ y) := differentiableAt_omegaPsi G ψ (φ y)
  have hpos : 0 < frob3 (omegaPsi G ψ) (φ y) := frob3_omegaPsi_pos G hG ψ hψ hlast (φ y) hy0 hy1
  obtain ⟨v₀, h₀⟩ := hsurj (Pi.single 0 1)
  obtain ⟨v₁, h₁⟩ := hsurj (Pi.single 1 1)
  obtain ⟨v₂, h₂⟩ := hsurj (Pi.single 2 1)
  have hv : frobForm (pullback φ (omegaPsi G ψ)) y v₀ v₁ v₂ = frob3 (omegaPsi G ψ) (φ y) := by
    rw [frobForm_pullback φ (omegaPsi G ψ) y hφ hω, h₀, h₁, h₂]
    rfl
  refine ⟨⟨v₀, v₁, v₂, hv ▸ hpos⟩, ?_, ?_⟩
  · intro h
    exact hpos.ne' (hv ▸ frobForm_eq_zero_of_potential _ y h v₀ v₁ v₂)
  · intro h
    exact hpos.ne' (hv ▸ frobForm_eq_zero_of_integratingFactor _ y h v₀ v₁ v₂)

private lemma isOpen_simplexChartDomain (d : ℕ) : IsOpen (simplexChartDomain d) := by
  have h1 : IsOpen {u : Fin d → ℝ | ∀ i, 0 < u i} := by
    have e : {u : Fin d → ℝ | ∀ i, 0 < u i} = ⋂ i, {u : Fin d → ℝ | 0 < u i} := by
      ext u
      simp
    rw [e]
    exact isOpen_iInter_of_finite fun i => isOpen_lt continuous_const (continuous_apply i)
  have h2 : IsOpen {u : Fin d → ℝ | ∑ i, u i < 1} :=
    isOpen_lt (continuous_finsetSum _ fun i _ => continuous_apply i) continuous_const
  exact h1.inter h2

/-! ### Part 3 helpers: asymptotic `omegaInf` Vandermonde curl (`V1_3`) -/

private def linForm {d : ℕ} (c : Fin d → ℝ) : (Fin d → ℝ) →L[ℝ] ℝ :=
  ∑ k : Fin d, c k • ContinuousLinearMap.proj (R := ℝ) k

private lemma linForm_apply {d : ℕ} (c : Fin d → ℝ) (v : Fin d → ℝ) :
    linForm c v = ∑ k : Fin d, c k * v k := by
  simp [linForm]

private lemma linForm_single {d : ℕ} (c : Fin d → ℝ) (a : Fin d) :
    linForm c (Pi.single a 1) = c a := by
  rw [linForm_apply]
  simp [Pi.single_apply]

private lemma simplexProb_castSucc {d : ℕ} (x : Fin d → ℝ) (k : Fin d) :
    simplexProb x k.castSucc = x k := by
  simp [simplexProb]

private lemma simplexProb_last {d : ℕ} (x : Fin d → ℝ) :
    simplexProb x (Fin.last d) = 1 - ∑ k : Fin d, x k := by
  simp [simplexProb]

private lemma sum_simplexProb {d : ℕ} (x : Fin d → ℝ) :
    ∑ i : Fin (d + 1), simplexProb x i = 1 := by
  rw [Fin.sum_univ_castSucc]
  simp only [simplexProb_castSucc, simplexProb_last]
  ring

private lemma simplexProb_pos {d : ℕ} {x : Fin d → ℝ} (hx : x ∈ simplexChartDomain d)
    (i : Fin (d + 1)) : 0 < simplexProb x i := by
  unfold simplexProb
  split_ifs with h
  · exact hx.1 _
  · linarith [hx.2]

private lemma expectedPayoff_eq {d : ℕ} (s : Fin (d + 1) → ℝ) (x : Fin d → ℝ) :
    expectedPayoff s x =
      s (Fin.last d) + linForm (fun k => s k.castSucc - s (Fin.last d)) x := by
  have h : ∑ k : Fin d, (s k.castSucc - s (Fin.last d)) * x k =
      ∑ k : Fin d, x k * s k.castSucc - (∑ k : Fin d, x k) * s (Fin.last d) := by
    rw [Finset.sum_mul, ← Finset.sum_sub_distrib]
    exact Finset.sum_congr rfl fun k _ => by ring
  unfold expectedPayoff
  rw [Fin.sum_univ_castSucc, linForm_apply]
  simp only [simplexProb_castSucc, simplexProb_last]
  rw [h]
  ring

private lemma payoffVar_eq {d : ℕ} (r : Fin (d + 1) → ℝ) (x : Fin d → ℝ) :
    payoffVar r x = expectedPayoff (fun i => r i ^ 2) x - expectedPayoff r x ^ 2 := by
  have h1 := sum_simplexProb x
  have h2 : ∑ i : Fin (d + 1), simplexProb x i * (r i - expectedPayoff r x) ^ 2 =
      ∑ i : Fin (d + 1), simplexProb x i * r i ^ 2
        - 2 * expectedPayoff r x * ∑ i : Fin (d + 1), simplexProb x i * r i
        + expectedPayoff r x ^ 2 * ∑ i : Fin (d + 1), simplexProb x i := by
    rw [Finset.mul_sum, Finset.mul_sum, ← Finset.sum_sub_distrib, ← Finset.sum_add_distrib]
    exact Finset.sum_congr rfl fun i _ => by ring
  have h3 : ∑ i : Fin (d + 1), simplexProb x i * r i = expectedPayoff r x := rfl
  have h4 : ∑ i : Fin (d + 1), simplexProb x i * r i ^ 2 =
      expectedPayoff (fun i => r i ^ 2) x := rfl
  unfold payoffVar
  rw [h2, h3, h4, h1]
  ring

private lemma payoffVar_add_pos {d : ℕ} (r : Fin (d + 1) → ℝ) {ε : ℝ} {x : Fin d → ℝ}
    (hε : 0 < ε) (hx : x ∈ simplexChartDomain d) : 0 < payoffVar r x + ε := by
  have hnn : 0 ≤ payoffVar r x :=
    Finset.sum_nonneg fun i _ => mul_nonneg (simplexProb_pos hx i).le (sq_nonneg _)
  linarith

private lemma hasFDerivAt_expectedPayoff {d : ℕ} (s : Fin (d + 1) → ℝ) (x : Fin d → ℝ) :
    HasFDerivAt (expectedPayoff s) (linForm (fun k => s k.castSucc - s (Fin.last d))) x := by
  have h : expectedPayoff s =
      fun y => s (Fin.last d) + linForm (fun k => s k.castSucc - s (Fin.last d)) y :=
    funext fun y => expectedPayoff_eq s y
  rw [h]
  exact (linForm (fun k => s k.castSucc - s (Fin.last d))).hasFDerivAt.const_add _

private def varD {d : ℕ} (r : Fin (d + 1) → ℝ) (x : Fin d → ℝ) : (Fin d → ℝ) →L[ℝ] ℝ :=
  linForm (fun k => r k.castSucc ^ 2 - r (Fin.last d) ^ 2) -
    (2 * expectedPayoff r x) • linForm (fun k => r k.castSucc - r (Fin.last d))

private lemma varD_single {d : ℕ} (r : Fin (d + 1) → ℝ) (x : Fin d → ℝ) (a : Fin d) :
    varD r x (Pi.single a 1) =
      (r a.castSucc ^ 2 - r (Fin.last d) ^ 2) -
        2 * expectedPayoff r x * (r a.castSucc - r (Fin.last d)) := by
  simp only [varD, sub_apply, smul_apply, linForm_single, smul_eq_mul]

private lemma hasFDerivAt_payoffVar {d : ℕ} (r : Fin (d + 1) → ℝ) (x : Fin d → ℝ) :
    HasFDerivAt (payoffVar r) (varD r x) x := by
  have h : payoffVar r = fun y =>
      expectedPayoff (fun i => r i ^ 2) y - expectedPayoff r y * expectedPayoff r y :=
    funext fun y => by rw [payoffVar_eq, sq]
  have hJ := hasFDerivAt_expectedPayoff r x
  have hQ := hasFDerivAt_expectedPayoff (fun i => r i ^ 2) x
  rw [h]
  refine (hQ.sub (hJ.mul hJ)).congr_fderiv ?_
  unfold varD
  rw [two_mul, add_smul]

private lemma hasDerivAt_one_div_sqrt {t : ℝ} (ht : 0 < t) :
    HasDerivAt (fun s : ℝ => 1 / Real.sqrt s) (-(1 / (2 * t * Real.sqrt t))) t := by
  have hs : Real.sqrt t ≠ 0 := (Real.sqrt_pos.mpr ht).ne'
  have h2 : HasDerivAt (fun s : ℝ => 1 / Real.sqrt s)
      ((0 * Real.sqrt t - 1 * (1 / (2 * Real.sqrt t))) / Real.sqrt t ^ 2) t :=
    (hasDerivAt_const t (1 : ℝ)).fun_div (Real.hasDerivAt_sqrt ht.ne') hs
  have e : -(1 / (2 * t * Real.sqrt t)) =
      (0 * Real.sqrt t - 1 * (1 / (2 * Real.sqrt t))) / Real.sqrt t ^ 2 := by
    rw [Real.sq_sqrt ht.le]
    ring
  rw [e]
  exact h2

private lemma curlN_omegaInf {d : ℕ} (r : Fin (d + 1) → ℝ) (ε : ℝ) (x : Fin d → ℝ)
    (hpos : 0 < payoffVar r x + ε) (a b : Fin d) :
    curlN (omegaInf r ε) x a b =
      -((r a.castSucc - r (Fin.last d)) * (r b.castSucc - r (Fin.last d)) *
        (r a.castSucc - r b.castSucc)) /
      (2 * (payoffVar r x + ε) * Real.sqrt (payoffVar r x + ε)) := by
  have hV : HasFDerivAt (fun y => payoffVar r y + ε) (varD r x) x :=
    (hasFDerivAt_payoffVar r x).add_const ε
  have hg : HasFDerivAt (fun y => 1 / Real.sqrt (payoffVar r y + ε))
      ((-(1 / (2 * (payoffVar r x + ε) * Real.sqrt (payoffVar r x + ε)))) • varD r x) x :=
    HasDerivAt.comp_hasFDerivAt (h₂ := fun s : ℝ => 1 / Real.sqrt s)
      (f := fun y => payoffVar r y + ε) x (hasDerivAt_one_div_sqrt hpos) hV
  have hω : HasFDerivAt (omegaInf r ε)
      (((-(1 / (2 * (payoffVar r x + ε) * Real.sqrt (payoffVar r x + ε)))) • varD r x).smulRight
        (linForm (fun k => r k.castSucc - r (Fin.last d)))) x :=
    hg.smul_const (linForm (fun k => r k.castSucc - r (Fin.last d)))
  have hfd : ∀ v w : Fin d → ℝ,
      fderiv ℝ (omegaInf r ε) x v w =
        -(1 / (2 * (payoffVar r x + ε) * Real.sqrt (payoffVar r x + ε))) * varD r x v *
          linForm (fun k => r k.castSucc - r (Fin.last d)) w := by
    intro v w
    rw [hω.fderiv]
    simp only [ContinuousLinearMap.smulRight_apply, smul_apply, smul_eq_mul]
  unfold curlN
  rw [hfd, hfd]
  simp only [varD_single, linForm_single]
  ring

private lemma exists_castSucc_pair_of_three_values {d : ℕ} (r : Fin (d + 1) → ℝ)
    (h : ∃ i j k : Fin (d + 1), r i ≠ r j ∧ r i ≠ r k ∧ r j ≠ r k) :
    ∃ a b : Fin d, r a.castSucc ≠ r (Fin.last d) ∧ r b.castSucc ≠ r (Fin.last d) ∧
      r a.castSucc ≠ r b.castSucc := by
  have key : ∀ i : Fin (d + 1), r i ≠ r (Fin.last d) → ∃ a : Fin d, a.castSucc = i := by
    intro i hi
    exact Fin.exists_castSucc_eq.mpr (fun h' => hi (by rw [h']))
  obtain ⟨i, j, k, hij, hik, hjk⟩ := h
  by_cases hi : r i = r (Fin.last d)
  · have hj : r j ≠ r (Fin.last d) := fun h' => hij (hi.trans h'.symm)
    have hk : r k ≠ r (Fin.last d) := fun h' => hik (hi.trans h'.symm)
    obtain ⟨a, rfl⟩ := key j hj
    obtain ⟨b, rfl⟩ := key k hk
    exact ⟨a, b, hj, hk, hjk⟩
  · by_cases hj : r j = r (Fin.last d)
    · have hk : r k ≠ r (Fin.last d) := fun h' => hjk (hj.trans h'.symm)
      obtain ⟨a, rfl⟩ := key i hi
      obtain ⟨b, rfl⟩ := key k hk
      exact ⟨a, b, hi, hk, hik⟩
    · obtain ⟨a, rfl⟩ := key i hi
      obtain ⟨b, rfl⟩ := key j hj
      exact ⟨a, b, hi, hj, hij⟩

private lemma not_exists_potential_of_curlN_ne_zero {d : ℕ}
    (ω : (Fin d → ℝ) → ((Fin d → ℝ) →L[ℝ] ℝ)) (x : Fin d → ℝ) (a b : Fin d)
    (hc : curlN ω x a b ≠ 0) :
    ¬ ∃ U : (Fin d → ℝ) → ℝ,
      ContDiffAt ℝ 2 U x ∧ ∀ᶠ y in nhds x, fderiv ℝ U y = ω y := by
  rintro ⟨U, hU, hev⟩
  apply hc
  have hsymm : IsSymmSndFDerivAt ℝ U x := hU.isSymmSndFDerivAt (by simp)
  have heq : fderiv ℝ (fderiv ℝ U) x = fderiv ℝ ω x :=
    Filter.EventuallyEq.fderiv_eq hev
  unfold curlN
  rw [← heq]
  exact sub_eq_zero.mpr (hsymm _ _)

/-! ### Part 4 helpers: batch-mean-length curl (`X2 Part A`) -/

private def lenExp (p len : Fin 3 → ℝ) (n : ℕ) (φ : ℝ → ℝ) : ℝ :=
  ∑ z : Fin n → Fin 3, (∏ g : Fin n, p (z g)) * φ (∑ g : Fin n, len (z g))

private lemma sum_insertNth {N : ℕ} (g : Fin (N + 1)) (f : (Fin (N + 1) → Fin 3) → ℝ) :
    ∑ y : Fin (N + 1) → Fin 3, f y =
      ∑ i : Fin 3, ∑ z : Fin N → Fin 3, f (Fin.insertNth g i z) := by
  rw [← Fintype.sum_prod_type', ← (Fin.insertNthEquiv (fun _ => Fin 3) g).sum_comp f]
  rfl

private lemma prod_insertNth {N : ℕ} (g : Fin (N + 1)) (p : Fin 3 → ℝ) (i : Fin 3)
    (z : Fin N → Fin 3) :
    ∏ g' : Fin (N + 1), p (Fin.insertNth (α := fun _ => Fin 3) g i z g') =
      p i * ∏ g' : Fin N, p (z g') := by
  rw [Fin.prod_univ_succAbove _ g]
  simp

private lemma sum_len_insertNth {N : ℕ} (g : Fin (N + 1)) (len : Fin 3 → ℝ) (i : Fin 3)
    (z : Fin N → Fin 3) :
    ∑ g' : Fin (N + 1), len (Fin.insertNth (α := fun _ => Fin 3) g i z g') =
      len i + ∑ g' : Fin N, len (z g') := by
  rw [Fin.sum_univ_succAbove _ g]
  simp

private lemma lenExp_zero (p len : Fin 3 → ℝ) (φ : ℝ → ℝ) : lenExp p len 0 φ = φ 0 := by
  simp [lenExp]

private lemma lenExp_succ (p len : Fin 3 → ℝ) (n : ℕ) (φ : ℝ → ℝ) :
    lenExp p len (n + 1) φ = ∑ i : Fin 3, p i * lenExp p len n (fun s => φ (len i + s)) := by
  unfold lenExp
  rw [sum_insertNth 0]
  apply Finset.sum_congr rfl
  intro i _
  rw [Finset.mul_sum]
  apply Finset.sum_congr rfl
  intro z _
  rw [prod_insertNth, sum_len_insertNth, mul_assoc]

private lemma lenExp_succ_shift (p len : Fin 3 → ℝ) (n : ℕ) (φ : ℝ → ℝ) (j : Fin 3) :
    lenExp p len (n + 1) (fun s => φ (len j + s)) =
      ∑ i : Fin 3, p i * lenExp p len n (fun s => φ (len i + (len j + s))) := by
  rw [lenExp_succ]
  apply Finset.sum_congr rfl
  intro i _
  have e : (fun s => φ (len j + (len i + s))) = fun s => φ (len i + (len j + s)) :=
    funext (fun s => by rw [add_left_comm])
  rw [e]

private def dSimplex3CLM (i : Fin 3) : (Fin 2 → ℝ) →L[ℝ] ℝ :=
  dSimplex3 0 i • ContinuousLinearMap.proj (R := ℝ) (φ := fun _ : Fin 2 => ℝ) 0 +
    dSimplex3 1 i • ContinuousLinearMap.proj (R := ℝ) (φ := fun _ : Fin 2 => ℝ) 1

private lemma hasFDerivAt_simplex3 (i : Fin 3) (x : Fin 2 → ℝ) :
    HasFDerivAt (fun y : Fin 2 → ℝ => simplex3 y i) (dSimplex3CLM i) x := by
  have e : (fun y : Fin 2 → ℝ => simplex3 y i) =
      fun y => dSimplex3CLM i y + (![0, 0, 1] : Fin 3 → ℝ) i := by
    funext y
    fin_cases i <;> simp [simplex3, dSimplex3CLM, dSimplex3]
    ring
  rw [e]
  exact (dSimplex3CLM i).hasFDerivAt.add_const _

private lemma dSimplex3CLM_single_zero (i : Fin 3) :
    dSimplex3CLM i (Pi.single 0 1) = dSimplex3 0 i := by
  simp [dSimplex3CLM]

private lemma hasFDerivAt_lenExp_succ (len : Fin 3 → ℝ) (x : Fin 2 → ℝ) (n : ℕ) (φ : ℝ → ℝ)
    (D : Fin 3 → (Fin 2 → ℝ) →L[ℝ] ℝ)
    (hD : ∀ i, HasFDerivAt (fun y => lenExp (simplex3 y) len n (fun s => φ (len i + s)))
      (D i) x) :
    HasFDerivAt (fun y => lenExp (simplex3 y) len (n + 1) φ)
      (∑ i : Fin 3, (simplex3 x i • D i +
        lenExp (simplex3 x) len n (fun s => φ (len i + s)) • dSimplex3CLM i)) x := by
  have e : (fun y => lenExp (simplex3 y) len (n + 1) φ) =
      fun y => ∑ i : Fin 3, simplex3 y i * lenExp (simplex3 y) len n (fun s => φ (len i + s)) :=
    funext (fun y => lenExp_succ _ _ _ _)
  rw [e]
  exact HasFDerivAt.fun_sum (fun i _ => (hasFDerivAt_simplex3 i x).mul (hD i))

private lemma exists_hasFDerivAt_lenExp (len : Fin 3 → ℝ) (x : Fin 2 → ℝ) (n : ℕ) :
    ∀ φ : ℝ → ℝ, ∃ D : (Fin 2 → ℝ) →L[ℝ] ℝ,
      HasFDerivAt (fun y => lenExp (simplex3 y) len (n + 1) φ) D x ∧
      D (Pi.single 0 1) = ((n : ℝ) + 1) *
        (lenExp (simplex3 x) len n (fun s => φ (len 0 + s)) -
          lenExp (simplex3 x) len n (fun s => φ (len 2 + s))) := by
  have h00 : dSimplex3 0 0 = 1 := by simp [dSimplex3]
  have h01 : dSimplex3 0 1 = 0 := by simp [dSimplex3]
  have h02 : dSimplex3 0 2 = -1 := by simp [dSimplex3]
  induction n with
  | zero =>
    intro φ
    refine ⟨_, hasFDerivAt_lenExp_succ len x 0 φ (fun _ => 0) (fun i => ?_), ?_⟩
    · simp only [lenExp_zero]
      exact hasFDerivAt_const _ _
    · simp only [add_apply, smul_apply, smul_eq_mul, dSimplex3CLM_single_zero,
        Fin.sum_univ_three, h00, h01, h02, zero_apply]
      push_cast
      ring
  | succ n ih =>
    intro φ
    choose D hD hDv using fun i : Fin 3 => ih (fun s => φ (len i + s))
    refine ⟨_, hasFDerivAt_lenExp_succ len x (n + 1) φ D hD, ?_⟩
    have hB0 := lenExp_succ_shift (simplex3 x) len n φ 0
    have hB2 := lenExp_succ_shift (simplex3 x) len n φ 2
    simp only [add_apply, smul_apply, smul_eq_mul, dSimplex3CLM_single_zero, hDv,
      Fin.sum_univ_three, h00, h01, h02] at hB0 hB2 ⊢
    push_cast
    linear_combination (-((n : ℝ) + 1)) * hB0 + ((n : ℝ) + 1) * hB2

private lemma batchScoreFieldG_zero (G : ℕ) (len : Fin 3 → ℝ) (x : Fin 2 → ℝ) :
    batchScoreFieldG G len x 0 = 0 := by
  unfold batchScoreFieldG
  apply Finset.sum_eq_zero
  intro y _
  have h : ∀ i : Fin 3, (dSimplex3 0 i / simplex3 x i) * witnessPay i = 0 := by
    intro i
    fin_cases i <;> simp [dSimplex3, witnessPay]
  simp [h]

private lemma sum_marginal {N : ℕ} (g : Fin (N + 1)) (p len w : Fin 3 → ℝ) :
    ∑ y : Fin (N + 1) → Fin 3,
        (∏ g' : Fin (N + 1), p (y g')) * w (y g) / (∑ g' : Fin (N + 1), len (y g')) =
      ∑ i : Fin 3, p i * w i * lenExp p len N (fun s => 1 / (len i + s)) := by
  rw [sum_insertNth g]
  apply Finset.sum_congr rfl
  intro i _
  unfold lenExp
  rw [Finset.mul_sum]
  apply Finset.sum_congr rfl
  intro z _
  rw [prod_insertNth, sum_len_insertNth, Fin.insertNth_apply_same]
  ring

private lemma batchScoreFieldG_one (N : ℕ) (len : Fin 3 → ℝ) (x : Fin 2 → ℝ) (h1 : x 1 ≠ 0) :
    batchScoreFieldG (N + 1) len x 1 =
      ((N : ℝ) + 1) * lenExp (simplex3 x) len N (fun s => 1 / (len 1 + s)) := by
  unfold batchScoreFieldG
  have hG : ((N + 1 : ℕ) : ℝ) ≠ 0 := Nat.cast_ne_zero.mpr (Nat.succ_ne_zero N)
  have step1 : ∀ y : Fin (N + 1) → Fin 3,
      (∏ g : Fin (N + 1), simplex3 x (y g)) *
        (((∑ g : Fin (N + 1), (dSimplex3 1 (y g) / simplex3 x (y g)) * witnessPay (y g)) /
            ((N + 1 : ℕ) : ℝ)) /
          ((∑ g : Fin (N + 1), len (y g)) / ((N + 1 : ℕ) : ℝ))) =
      ∑ g : Fin (N + 1), (∏ g' : Fin (N + 1), simplex3 x (y g')) *
        ((dSimplex3 1 (y g) / simplex3 x (y g)) * witnessPay (y g)) /
          (∑ g' : Fin (N + 1), len (y g')) := by
    intro y
    rw [div_div_div_cancel_right₀ hG, Finset.sum_div, Finset.mul_sum]
    apply Finset.sum_congr rfl
    intro g _
    ring
  rw [Finset.sum_congr rfl (fun y _ => step1 y), Finset.sum_comm]
  have hw : ∀ i : Fin 3,
      simplex3 x i * ((dSimplex3 1 i / simplex3 x i) * witnessPay i) =
        if i = 1 then 1 else 0 := by
    intro i
    fin_cases i <;> simp [dSimplex3, witnessPay, simplex3, h1]
  have step3 : ∀ g : Fin (N + 1),
      ∑ y : Fin (N + 1) → Fin 3, (∏ g' : Fin (N + 1), simplex3 x (y g')) *
        ((dSimplex3 1 (y g) / simplex3 x (y g)) * witnessPay (y g)) /
          (∑ g' : Fin (N + 1), len (y g')) =
        lenExp (simplex3 x) len N (fun s => 1 / (len 1 + s)) := by
    intro g
    rw [sum_marginal g (simplex3 x) len
      (fun i => (dSimplex3 1 i / simplex3 x i) * witnessPay i)]
    simp only [hw]
    simp
  rw [Finset.sum_congr rfl (fun g _ => step3 g)]
  simp

private lemma curl2_batchScoreFieldG_succ2 (n : ℕ) (len : Fin 3 → ℝ) (hlen : ∀ i, 0 < len i)
    (x : Fin 2 → ℝ) (h1 : x 1 ≠ 0) :
    curl2 (batchScoreFieldG (n + 2) len) x =
      ((n : ℝ) + 2) * ((n : ℝ) + 1) * (len 2 - len 0) *
        invProdMoment len x n (len 0 + len 1) (len 1 + len 2) := by
  have hzero : fderiv ℝ (fun y => batchScoreFieldG (n + 2) len y 0) x (Pi.single 1 1) = 0 := by
    have h : (fun y : Fin 2 → ℝ => batchScoreFieldG (n + 2) len y 0) = fun _ => (0 : ℝ) :=
      funext (batchScoreFieldG_zero (n + 2) len)
    rw [h]
    simp
  have hone : fderiv ℝ (fun y => batchScoreFieldG (n + 2) len y 1) x (Pi.single 0 1) =
      ((n : ℝ) + 2) * ((n : ℝ) + 1) *
        (lenExp (simplex3 x) len n (fun s => 1 / (len 1 + (len 0 + s))) -
          lenExp (simplex3 x) len n (fun s => 1 / (len 1 + (len 2 + s)))) := by
    have hev : ∀ᶠ y : Fin 2 → ℝ in nhds x, y 1 ≠ 0 :=
      (continuous_apply (1 : Fin 2)).continuousAt.eventually_ne h1
    have heq : (fun y => batchScoreFieldG (n + 2) len y 1) =ᶠ[nhds x]
        (fun y => (((n + 1 : ℕ) : ℝ) + 1) *
          lenExp (simplex3 y) len (n + 1) (fun s => 1 / (len 1 + s))) :=
      hev.mono (fun y hy => batchScoreFieldG_one (n + 1) len y hy)
    rw [heq.fderiv_eq]
    obtain ⟨D, hD, hv⟩ := exists_hasFDerivAt_lenExp len x n (fun s => 1 / (len 1 + s))
    rw [(hD.const_mul _).fderiv]
    simp only [smul_apply, smul_eq_mul, hv]
    push_cast
    ring
  have hdiff : lenExp (simplex3 x) len n (fun s => 1 / (len 1 + (len 0 + s))) -
        lenExp (simplex3 x) len n (fun s => 1 / (len 1 + (len 2 + s))) =
      (len 2 - len 0) * invProdMoment len x n (len 0 + len 1) (len 1 + len 2) := by
    unfold lenExp invProdMoment
    rw [← Finset.sum_sub_distrib, Finset.mul_sum]
    apply Finset.sum_congr rfl
    intro z _
    have hS : 0 ≤ ∑ g : Fin n, len (z g) := Finset.sum_nonneg (fun g _ => (hlen _).le)
    have h0 := hlen 0; have h1' := hlen 1; have h2 := hlen 2
    have ha : len 1 + (len 0 + ∑ g : Fin n, len (z g)) ≠ 0 := by positivity
    have hb : len 1 + (len 2 + ∑ g : Fin n, len (z g)) ≠ 0 := by positivity
    have ha' : len 0 + len 1 + ∑ g : Fin n, len (z g) ≠ 0 := by positivity
    have hb' : len 1 + len 2 + ∑ g : Fin n, len (z g) ≠ 0 := by positivity
    field_simp
    ring
  unfold curl2
  rw [hone, hzero, sub_zero, hdiff]
  ring

private lemma simplex3_pos (x : Fin 2 → ℝ) (hx : x ∈ simplexChartDomain 2) (i : Fin 3) :
    0 < simplex3 x i := by
  have hx2 : x 0 + x 1 < 1 := by simpa [Fin.sum_univ_two] using hx.2
  fin_cases i
  · simpa [simplex3] using hx.1 0
  · simpa [simplex3] using hx.1 1
  · simp [simplex3]
    linarith

private lemma sum_simplex3 (x : Fin 2 → ℝ) : ∑ i : Fin 3, simplex3 x i = 1 := by
  simp [Fin.sum_univ_three, simplex3]

private lemma sum_prod_simplex3 (x : Fin 2 → ℝ) (n : ℕ) :
    ∑ z : Fin n → Fin 3, ∏ g : Fin n, simplex3 x (z g) = 1 := by
  rw [← Fintype.prod_sum (fun (_ : Fin n) (i : Fin 3) => simplex3 x i)]
  simp [sum_simplex3]

private lemma invProdMoment_pos (len : Fin 3 → ℝ) (hlen : ∀ i, 0 < len i) (x : Fin 2 → ℝ)
    (hx : x ∈ simplexChartDomain 2) (n : ℕ) :
    0 < invProdMoment len x n (len 0 + len 1) (len 1 + len 2) := by
  unfold invProdMoment
  apply Finset.sum_pos
  · intro z _
    have hS : 0 ≤ ∑ g : Fin n, len (z g) := Finset.sum_nonneg (fun g _ => (hlen _).le)
    have hP : 0 < ∏ g : Fin n, simplex3 x (z g) :=
      Finset.prod_pos (fun g _ => simplex3_pos x hx _)
    have h0 := hlen 0; have h1 := hlen 1; have h2 := hlen 2
    positivity
  · exact Finset.univ_nonempty

private lemma no_local_potential_of_curl2_ne_zero {F : (Fin 2 → ℝ) → Fin 2 → ℝ} {x : Fin 2 → ℝ}
    (hcurl : curl2 F x ≠ 0) :
    ¬ ∃ U : (Fin 2 → ℝ) → ℝ,
      ContDiffAt ℝ 2 U x ∧
      ∀ᶠ y in nhds x, ∀ k : Fin 2, fderiv ℝ U y (Pi.single k 1) = F y k := by
  rintro ⟨U, hU, hgrad⟩
  apply hcurl
  have hsymm : IsSymmSndFDerivAt ℝ U x := hU.isSymmSndFDerivAt (by simp)
  have hd : DifferentiableAt ℝ (fderiv ℝ U) x :=
    (hU.fderiv_right (m := 1) (by norm_num)).differentiableAt (by norm_num)
  have happly : ∀ v w : Fin 2 → ℝ,
      fderiv ℝ (fun y => fderiv ℝ U y w) x v = fderiv ℝ (fderiv ℝ U) x v w := by
    intro v w
    have h := hd.hasFDerivAt.clm_apply (hasFDerivAt_const w x)
    rw [h.fderiv]
    simp
  have e1 : (fun y => fderiv ℝ U y (Pi.single 1 1)) =ᶠ[nhds x] (fun y => F y 1) :=
    hgrad.mono (fun y hy => hy 1)
  have e0 : (fun y => fderiv ℝ U y (Pi.single 0 1)) =ᶠ[nhds x] (fun y => F y 0) :=
    hgrad.mono (fun y hy => hy 0)
  unfold curl2
  rw [← e1.fderiv_eq, ← e0.fderiv_eq, happly, happly, hsymm (Pi.single 0 1) (Pi.single 1 1),
    sub_self]

private def varLen (len : Fin 3 → ℝ) (x : Fin 2 → ℝ) : ℝ :=
  ∑ i : Fin 3, simplex3 x i * (len i - meanLen len x) ^ 2

private lemma lenExp_add (p len : Fin 3 → ℝ) (n : ℕ) (φ ψ : ℝ → ℝ) :
    lenExp p len n (fun s => φ s + ψ s) = lenExp p len n φ + lenExp p len n ψ := by
  unfold lenExp
  rw [← Finset.sum_add_distrib]
  exact Finset.sum_congr rfl fun z _ => by ring

private lemma lenExp_const_mul (p len : Fin 3 → ℝ) (n : ℕ) (c : ℝ) (φ : ℝ → ℝ) :
    lenExp p len n (fun s => c * φ s) = c * lenExp p len n φ := by
  unfold lenExp
  rw [Finset.mul_sum]
  exact Finset.sum_congr rfl fun z _ => by ring

private lemma lenExp_const (len : Fin 3 → ℝ) (x : Fin 2 → ℝ) (n : ℕ) (c : ℝ) :
    lenExp (simplex3 x) len n (fun _ => c) = c := by
  unfold lenExp
  rw [← Finset.sum_mul, sum_prod_simplex3, one_mul]

private lemma lenExp_centered (len : Fin 3 → ℝ) (x : Fin 2 → ℝ) (n : ℕ) :
    lenExp (simplex3 x) len n (fun s => s - n * meanLen len x) = 0 := by
  have hzero : ∑ i : Fin 3, simplex3 x i * (len i - meanLen len x) = 0 := by
    simp only [mul_sub, Finset.sum_sub_distrib, ← Finset.sum_mul, sum_simplex3, one_mul]
    exact sub_self _
  induction n with
  | zero => simp [lenExp_zero]
  | succ n ih =>
    rw [lenExp_succ]
    have hterm : ∀ i : Fin 3,
        lenExp (simplex3 x) len n (fun s => len i + s - ((n + 1 : ℕ) : ℝ) * meanLen len x) =
          len i - meanLen len x := by
      intro i
      have e : (fun s : ℝ => len i + s - ((n + 1 : ℕ) : ℝ) * meanLen len x) =
          fun s => (len i - meanLen len x) + (s - n * meanLen len x) := by
        funext s; push_cast; ring
      rw [e, lenExp_add, lenExp_const, ih, add_zero]
    rw [Finset.sum_congr rfl (fun i _ => by rw [hterm i])]
    exact hzero

private lemma lenExp_centered_sq (len : Fin 3 → ℝ) (x : Fin 2 → ℝ) (n : ℕ) :
    lenExp (simplex3 x) len n (fun s => (s - n * meanLen len x) ^ 2) = n * varLen len x := by
  induction n with
  | zero => simp [lenExp_zero]
  | succ n ih =>
    rw [lenExp_succ]
    have hterm : ∀ i : Fin 3,
        lenExp (simplex3 x) len n
            (fun s => (len i + s - ((n + 1 : ℕ) : ℝ) * meanLen len x) ^ 2) =
          (len i - meanLen len x) ^ 2 + n * varLen len x := by
      intro i
      have e : (fun s : ℝ => (len i + s - ((n + 1 : ℕ) : ℝ) * meanLen len x) ^ 2) =
          fun s => ((len i - meanLen len x) ^ 2 +
            (2 * (len i - meanLen len x)) * (s - n * meanLen len x)) +
              (s - n * meanLen len x) ^ 2 := by
        funext s; push_cast; ring
      rw [e, lenExp_add, lenExp_add, lenExp_const, lenExp_const_mul, lenExp_centered, ih]
      ring
    rw [Finset.sum_congr rfl (fun i _ => by rw [hterm i])]
    simp only [mul_add, Finset.sum_add_distrib, ← Finset.sum_mul, sum_simplex3, one_mul]
    unfold varLen
    push_cast
    ring

private lemma inv_prod_expansion (a b s m c : ℝ) (hc : 0 < c) (ham : c ≤ a + m) (hbm : c ≤ b + m)
    (has : c ≤ a + s) (hbs : c ≤ b + s) :
    0 ≤ 1 / ((a + s) * (b + s)) - 1 / ((a + m) * (b + m)) +
        (s - m) * ((a + m + (b + m)) / ((a + m) * (b + m)) ^ 2) ∧
    1 / ((a + s) * (b + s)) - 1 / ((a + m) * (b + m)) +
        (s - m) * ((a + m + (b + m)) / ((a + m) * (b + m)) ^ 2) ≤ 3 / c ^ 4 * (s - m) ^ 2 := by
  have hA0 : 0 < a + m := lt_of_lt_of_le hc ham
  have hB0 : 0 < b + m := lt_of_lt_of_le hc hbm
  have hA : 0 < a + s := lt_of_lt_of_le hc has
  have hB : 0 < b + s := lt_of_lt_of_le hc hbs
  have hid : 1 / ((a + s) * (b + s)) - 1 / ((a + m) * (b + m)) +
        (s - m) * ((a + m + (b + m)) / ((a + m) * (b + m)) ^ 2) =
      (s - m) ^ 2 * (1 / ((b + s) * (a + m) * (b + m) ^ 2) +
        1 / ((a + s) * (a + m) ^ 2 * (b + m)) +
        1 / ((a + s) * (b + s) * (a + m) * (b + m))) := by
    field_simp [hA0.ne', hB0.ne', hA.ne', hB.ne']
    ring
  rw [hid]
  have hR1 : 1 / ((b + s) * (a + m) * (b + m) ^ 2) ≤ 1 / c ^ 4 := by
    apply one_div_le_one_div_of_le (by positivity)
    calc c ^ 4 = c * c * c ^ 2 := by ring
      _ ≤ (b + s) * (a + m) * (b + m) ^ 2 := by gcongr
  have hR2 : 1 / ((a + s) * (a + m) ^ 2 * (b + m)) ≤ 1 / c ^ 4 := by
    apply one_div_le_one_div_of_le (by positivity)
    calc c ^ 4 = c * c ^ 2 * c := by ring
      _ ≤ (a + s) * (a + m) ^ 2 * (b + m) := by gcongr
  have hR3 : 1 / ((a + s) * (b + s) * (a + m) * (b + m)) ≤ 1 / c ^ 4 := by
    apply one_div_le_one_div_of_le (by positivity)
    calc c ^ 4 = c * c * c * c := by ring
      _ ≤ (a + s) * (b + s) * (a + m) * (b + m) := by gcongr
  constructor
  · positivity
  · calc (s - m) ^ 2 * (1 / ((b + s) * (a + m) * (b + m) ^ 2) +
          1 / ((a + s) * (a + m) ^ 2 * (b + m)) +
          1 / ((a + s) * (b + s) * (a + m) * (b + m)))
        ≤ (s - m) ^ 2 * (1 / c ^ 4 + 1 / c ^ 4 + 1 / c ^ 4) :=
          mul_le_mul_of_nonneg_left (add_le_add (add_le_add hR1 hR2) hR3) (sq_nonneg _)
      _ = 3 / c ^ 4 * (s - m) ^ 2 := by ring

private lemma det_approx (N μ a b lo hi : ℝ) (hN : 0 ≤ N) (hlo : 0 < lo) (hμ1 : lo ≤ μ)
    (hμ2 : μ ≤ hi) (ha1 : 2 * lo ≤ a) (ha2 : a ≤ 2 * hi) (hb1 : 2 * lo ≤ b)
    (hb2 : b ≤ 2 * hi) :
    |(N + 2) * (N + 1) / ((a + N * μ) * (b + N * μ)) - 1 / μ ^ 2| ≤
      4 * hi ^ 2 / ((N + 2) * lo ^ 4) := by
  have hμ0 : 0 < μ := lt_of_lt_of_le hlo hμ1
  have hhi : 0 < hi := lt_of_lt_of_le hμ0 hμ2
  have ha0 : 0 < a := by linarith
  have hb0 : 0 < b := by linarith
  have hNμ : N * lo ≤ N * μ := mul_le_mul_of_nonneg_left hμ1 hN
  have hA : (N + 2) * lo ≤ a + N * μ := by linarith
  have hB : (N + 2) * lo ≤ b + N * μ := by linarith
  have hA0 : 0 < a + N * μ := by positivity
  have hB0 : 0 < b + N * μ := by positivity
  have hid : (N + 2) * (N + 1) / ((a + N * μ) * (b + N * μ)) - 1 / μ ^ 2 =
      ((3 * N + 2) * μ ^ 2 - N * μ * (a + b) - a * b) /
        ((a + N * μ) * (b + N * μ) * μ ^ 2) := by
    field_simp
    ring
  have hden0 : 0 < (a + N * μ) * (b + N * μ) * μ ^ 2 := by positivity
  rw [hid, abs_div, abs_of_pos hden0]
  have hnum : |(3 * N + 2) * μ ^ 2 - N * μ * (a + b) - a * b| ≤ 4 * (N + 1) * hi ^ 2 := by
    have h1 : 0 ≤ N * μ * (a + b) := mul_nonneg (mul_nonneg hN hμ0.le) (by linarith)
    have h2 : 0 ≤ a * b := mul_nonneg ha0.le hb0.le
    have h3 : μ ^ 2 ≤ hi ^ 2 := pow_le_pow_left₀ hμ0.le hμ2 2
    have h4 : 0 ≤ (3 * N + 2) * (hi ^ 2 - μ ^ 2) := mul_nonneg (by linarith) (by linarith)
    have h5 : 0 ≤ (N + 2) * hi ^ 2 := by positivity
    have h6 : 0 ≤ (3 * N + 2) * μ ^ 2 := by positivity
    have h7 : N * μ * (a + b) ≤ N * hi * (4 * hi) :=
      mul_le_mul (mul_le_mul_of_nonneg_left hμ2 hN) (by linarith) (by linarith) (by positivity)
    have h8 : a * b ≤ (2 * hi) * (2 * hi) := mul_le_mul ha2 hb2 hb0.le (by positivity)
    rw [abs_le]
    constructor
    · nlinarith [h6, h7, h8]
    · nlinarith [h1, h2, h4, h5]
  have hden : (N + 2) ^ 2 * lo ^ 4 ≤ (a + N * μ) * (b + N * μ) * μ ^ 2 := by
    calc (N + 2) ^ 2 * lo ^ 4 = ((N + 2) * lo) * ((N + 2) * lo) * lo ^ 2 := by ring
      _ ≤ (a + N * μ) * (b + N * μ) * μ ^ 2 := by gcongr
  calc |(3 * N + 2) * μ ^ 2 - N * μ * (a + b) - a * b| / ((a + N * μ) * (b + N * μ) * μ ^ 2)
      ≤ 4 * (N + 1) * hi ^ 2 / ((N + 2) ^ 2 * lo ^ 4) :=
        div_le_div₀ (by positivity) hnum (by positivity) hden
    _ ≤ 4 * hi ^ 2 / ((N + 2) * lo ^ 4) := by
        rw [div_le_div_iff₀ (by positivity) (by positivity)]
        have h9 : 0 ≤ 4 * hi ^ 2 * (N + 2) * lo ^ 4 := by positivity
        nlinarith [h9]

private lemma tendsto_curl2_batchScoreFieldG (len : Fin 3 → ℝ) (hlen : ∀ i, 0 < len i)
    (x : Fin 2 → ℝ) (hx : x ∈ simplexChartDomain 2) :
    Filter.Tendsto (fun n : ℕ => curl2 (batchScoreFieldG (n + 2) len) x) Filter.atTop
      (nhds ((len 2 - len 0) / (meanLen len x) ^ 2)) := by
  have hp := simplex3_pos x hx
  set lo : ℝ := min (len 0) (min (len 1) (len 2))
  set hi : ℝ := len 0 + len 1 + len 2
  have hlo : 0 < lo := lt_min (hlen 0) (lt_min (hlen 1) (hlen 2))
  have hlo' : ∀ i, lo ≤ len i := fun i => by
    fin_cases i
    · exact min_le_left _ _
    · exact (min_le_right _ _).trans (min_le_left _ _)
    · exact (min_le_right _ _).trans (min_le_right _ _)
  have hhi : ∀ i, len i ≤ hi := fun i => by
    have h0 := hlen 0; have h1 := hlen 1; have h2 := hlen 2
    fin_cases i
    · show len 0 ≤ len 0 + len 1 + len 2; linarith
    · show len 1 ≤ len 0 + len 1 + len 2; linarith
    · show len 2 ≤ len 0 + len 1 + len 2; linarith
  have hμ1 : lo ≤ meanLen len x := by
    calc lo = ∑ i : Fin 3, simplex3 x i * lo := by rw [← Finset.sum_mul, sum_simplex3, one_mul]
      _ ≤ ∑ i : Fin 3, simplex3 x i * len i :=
          Finset.sum_le_sum fun i _ => mul_le_mul_of_nonneg_left (hlo' i) (hp i).le
  have hμ2 : meanLen len x ≤ hi := by
    calc ∑ i : Fin 3, simplex3 x i * len i
        ≤ ∑ i : Fin 3, simplex3 x i * hi :=
          Finset.sum_le_sum fun i _ => mul_le_mul_of_nonneg_left (hhi i) (hp i).le
      _ = hi := by rw [← Finset.sum_mul, sum_simplex3, one_mul]
  have hvar : varLen len x ≤ hi ^ 2 := by
    calc ∑ i : Fin 3, simplex3 x i * (len i - meanLen len x) ^ 2
        ≤ ∑ i : Fin 3, simplex3 x i * hi ^ 2 := by
          refine Finset.sum_le_sum fun i _ => mul_le_mul_of_nonneg_left ?_ (hp i).le
          exact sq_le_sq' (by linarith [hlo' i]) (by linarith [hhi i])
      _ = hi ^ 2 := by rw [← Finset.sum_mul, sum_simplex3, one_mul]
  have hrate : ∀ n : ℕ,
      |curl2 (batchScoreFieldG (n + 2) len) x - (len 2 - len 0) / (meanLen len x) ^ 2| ≤
        7 * |len 2 - len 0| * hi ^ 2 / lo ^ 4 / ((n : ℝ) + 2) := by
    intro n
    rw [curl2_batchScoreFieldG_succ2 n len hlen x (hx.1 1).ne']
    have hn0 : (0 : ℝ) ≤ (n : ℝ) := Nat.cast_nonneg n
    set c : ℝ := ((n : ℝ) + 2) * lo
    have hc : 0 < c := by positivity
    have hP : ∀ z : Fin n → Fin 3, 0 ≤ ∏ g : Fin n, simplex3 x (z g) := fun z =>
      Finset.prod_nonneg fun g _ => (hp _).le
    have hsum_ge : ∀ z : Fin n → Fin 3, (n : ℝ) * lo ≤ ∑ g : Fin n, len (z g) := fun z => by
      simpa using Finset.sum_le_sum fun (g : Fin n) (_ : g ∈ Finset.univ) => hlo' (z g)
    have hnμ : (n : ℝ) * lo ≤ n * meanLen len x := mul_le_mul_of_nonneg_left hμ1 hn0
    set a : ℝ := len 0 + len 1
    set b : ℝ := len 1 + len 2
    have hca : c ≤ a + n * lo := by linarith [hlo' 0, hlo' 1]
    have hcb : c ≤ b + n * lo := by linarith [hlo' 1, hlo' 2]
    have hexp : ∀ z : Fin n → Fin 3,
        0 ≤ 1 / ((a + ∑ g : Fin n, len (z g)) * (b + ∑ g : Fin n, len (z g))) -
            1 / ((a + n * meanLen len x) * (b + n * meanLen len x)) +
            ((∑ g : Fin n, len (z g)) - n * meanLen len x) *
              ((a + n * meanLen len x + (b + n * meanLen len x)) /
                ((a + n * meanLen len x) * (b + n * meanLen len x)) ^ 2) ∧
        1 / ((a + ∑ g : Fin n, len (z g)) * (b + ∑ g : Fin n, len (z g))) -
            1 / ((a + n * meanLen len x) * (b + n * meanLen len x)) +
            ((∑ g : Fin n, len (z g)) - n * meanLen len x) *
              ((a + n * meanLen len x + (b + n * meanLen len x)) /
                ((a + n * meanLen len x) * (b + n * meanLen len x)) ^ 2) ≤
          3 / c ^ 4 * ((∑ g : Fin n, len (z g)) - n * meanLen len x) ^ 2 := fun z =>
      inv_prod_expansion a b (∑ g : Fin n, len (z g)) (n * meanLen len x) c hc
        (by linarith) (by linarith) (by linarith [hsum_ge z]) (by linarith [hsum_ge z])
    have hkey : invProdMoment len x n a b -
          1 / ((a + n * meanLen len x) * (b + n * meanLen len x)) =
        ∑ z : Fin n → Fin 3, (∏ g : Fin n, simplex3 x (z g)) *
          (1 / ((a + ∑ g : Fin n, len (z g)) * (b + ∑ g : Fin n, len (z g))) -
            1 / ((a + n * meanLen len x) * (b + n * meanLen len x)) +
            ((∑ g : Fin n, len (z g)) - n * meanLen len x) *
              ((a + n * meanLen len x + (b + n * meanLen len x)) /
                ((a + n * meanLen len x) * (b + n * meanLen len x)) ^ 2)) := by
      have e : ∀ z : Fin n → Fin 3, (∏ g : Fin n, simplex3 x (z g)) *
          (1 / ((a + ∑ g : Fin n, len (z g)) * (b + ∑ g : Fin n, len (z g))) -
            1 / ((a + n * meanLen len x) * (b + n * meanLen len x)) +
            ((∑ g : Fin n, len (z g)) - n * meanLen len x) *
              ((a + n * meanLen len x + (b + n * meanLen len x)) /
                ((a + n * meanLen len x) * (b + n * meanLen len x)) ^ 2)) =
          (∏ g : Fin n, simplex3 x (z g)) /
              ((a + ∑ g : Fin n, len (z g)) * (b + ∑ g : Fin n, len (z g))) -
            (∏ g : Fin n, simplex3 x (z g)) *
              (1 / ((a + n * meanLen len x) * (b + n * meanLen len x))) +
            ((∏ g : Fin n, simplex3 x (z g)) * ((∑ g : Fin n, len (z g)) - n * meanLen len x)) *
              ((a + n * meanLen len x + (b + n * meanLen len x)) /
                ((a + n * meanLen len x) * (b + n * meanLen len x)) ^ 2) := fun z => by ring
      have hcent : ∑ z : Fin n → Fin 3, (∏ g : Fin n, simplex3 x (z g)) *
          ((∑ g : Fin n, len (z g)) - n * meanLen len x) = 0 := lenExp_centered len x n
      rw [Finset.sum_congr rfl (fun z _ => e z), Finset.sum_add_distrib, Finset.sum_sub_distrib,
        ← Finset.sum_mul, ← Finset.sum_mul, sum_prod_simplex3, hcent]
      unfold invProdMoment
      ring
    have hM1 : 0 ≤ invProdMoment len x n a b -
        1 / ((a + n * meanLen len x) * (b + n * meanLen len x)) := by
      rw [hkey]
      exact Finset.sum_nonneg fun z _ => mul_nonneg (hP z) (hexp z).1
    have hM2 : invProdMoment len x n a b -
        1 / ((a + n * meanLen len x) * (b + n * meanLen len x)) ≤
        3 / c ^ 4 * (n * varLen len x) := by
      rw [hkey]
      calc _ ≤ ∑ z : Fin n → Fin 3, (∏ g : Fin n, simplex3 x (z g)) *
              (3 / c ^ 4 * ((∑ g : Fin n, len (z g)) - n * meanLen len x) ^ 2) :=
            Finset.sum_le_sum fun z _ => mul_le_mul_of_nonneg_left (hexp z).2 (hP z)
        _ = 3 / c ^ 4 * ∑ z : Fin n → Fin 3, (∏ g : Fin n, simplex3 x (z g)) *
              ((∑ g : Fin n, len (z g)) - n * meanLen len x) ^ 2 := by
            rw [Finset.mul_sum]
            exact Finset.sum_congr rfl fun z _ => by ring
        _ = 3 / c ^ 4 * (n * varLen len x) := by rw [← lenExp_centered_sq len x n]; rfl
    have hdet := det_approx (n : ℝ) (meanLen len x) a b lo hi hn0 hlo
      hμ1 hμ2 (by linarith [hlo' 0, hlo' 1]) (by linarith [hhi 0, hhi 1])
      (by linarith [hlo' 1, hlo' 2]) (by linarith [hhi 1, hhi 2])
    have hcc : 0 ≤ ((n : ℝ) + 2) * ((n : ℝ) + 1) := by positivity
    have hrate_aux : ((n : ℝ) + 2) * ((n : ℝ) + 1) * (3 / c ^ 4 * ((n : ℝ) * hi ^ 2)) ≤
        3 * hi ^ 2 / (((n : ℝ) + 2) * lo ^ 4) := by
      have e : ((n : ℝ) + 2) * ((n : ℝ) + 1) * (3 / c ^ 4 * ((n : ℝ) * hi ^ 2)) =
          (((n : ℝ) + 2) * ((n : ℝ) + 1) * 3 * ((n : ℝ) * hi ^ 2)) / c ^ 4 := by ring
      rw [e, div_le_div_iff₀ (by positivity) (by positivity)]
      have hpos : 0 ≤ 3 * hi ^ 2 * lo ^ 4 * ((n : ℝ) + 2) ^ 2 * (3 * (n : ℝ) + 4) := by positivity
      dsimp only [c]
      nlinarith [hpos]
    have h1 : |((n : ℝ) + 2) * ((n : ℝ) + 1) *
        (invProdMoment len x n a b - 1 / ((a + n * meanLen len x) * (b + n * meanLen len x)))| ≤
        3 * hi ^ 2 / (((n : ℝ) + 2) * lo ^ 4) := by
      rw [abs_of_nonneg (mul_nonneg hcc hM1)]
      have h3 : 3 / c ^ 4 * (n * varLen len x) ≤ 3 / c ^ 4 * (n * hi ^ 2) :=
        mul_le_mul_of_nonneg_left (mul_le_mul_of_nonneg_left hvar hn0) (by positivity)
      exact le_trans (mul_le_mul_of_nonneg_left (le_trans hM2 h3) hcc) hrate_aux
    have e : ((n : ℝ) + 2) * ((n : ℝ) + 1) * (len 2 - len 0) * invProdMoment len x n a b -
          (len 2 - len 0) / (meanLen len x) ^ 2 =
        (len 2 - len 0) * (((n : ℝ) + 2) * ((n : ℝ) + 1) *
          (invProdMoment len x n a b -
            1 / ((a + n * meanLen len x) * (b + n * meanLen len x))) +
          (((n : ℝ) + 2) * ((n : ℝ) + 1) /
            ((a + n * meanLen len x) * (b + n * meanLen len x)) -
            1 / (meanLen len x) ^ 2)) := by ring
    rw [e, abs_mul]
    have hn2 : (0 : ℝ) < (n : ℝ) + 2 := by positivity
    have hlo4 : (0 : ℝ) < lo ^ 4 := by positivity
    calc |len 2 - len 0| * |((n : ℝ) + 2) * ((n : ℝ) + 1) *
            (invProdMoment len x n a b -
              1 / ((a + n * meanLen len x) * (b + n * meanLen len x))) +
            (((n : ℝ) + 2) * ((n : ℝ) + 1) /
              ((a + n * meanLen len x) * (b + n * meanLen len x)) -
              1 / (meanLen len x) ^ 2)|
        ≤ |len 2 - len 0| * (3 * hi ^ 2 / (((n : ℝ) + 2) * lo ^ 4) +
            4 * hi ^ 2 / (((n : ℝ) + 2) * lo ^ 4)) :=
          mul_le_mul_of_nonneg_left ((abs_add_le _ _).trans (add_le_add h1 hdet)) (abs_nonneg _)
      _ = 7 * |len 2 - len 0| * hi ^ 2 / lo ^ 4 / ((n : ℝ) + 2) := by
          field_simp
          ring
  have hC : Filter.Tendsto (fun n : ℕ =>
      7 * |len 2 - len 0| * hi ^ 2 / lo ^ 4 / ((n : ℝ) + 2)) Filter.atTop (nhds 0) := by
    have h := (tendsto_const_div_atTop_nhds_zero_nat
      (7 * |len 2 - len 0| * hi ^ 2 / lo ^ 4)).comp (Filter.tendsto_add_atTop_nat 2)
    refine h.congr (fun n => by simp [Function.comp])
  rw [tendsto_iff_dist_tendsto_zero]
  refine squeeze_zero (fun _ => dist_nonneg) (fun n => ?_) hC
  rw [Real.dist_eq]
  exact hrate n

/-! ### Challenge theorems -/

/-- 1. Universal `∀ G ≥ 2` binary `{0,1}` `1/|o_i|` length-normalized GRPO/GSPO Frobenius
    non-integrability and concrete std profiles:
    for every `G ≥ 2`, every strictly antitone binary profile `ψ : Fin G → ℝ` with `0 ≤ ψ_{G-1}`,
    and every `x : Fin 3 → ℝ` with `0 < x 0 < 1`:
    - `0 < frob3 (omegaPsi G ψ) x`, ruling out both a local `C²` potential and any local
      nonvanishing differentiable (in particular `C¹`) integrating factor;
    - concrete binary `{0,1}` instantiations `popStdProfile G`, `besselStdProfile G`,
      `epsVarStdProfile G ε` (`ε > 0`), and `epsAddStdProfile G ε` (`ε > 0`) are all strictly
      antitone with vanishing last entry `0`, hence all satisfy the Frobenius obstruction. -/
theorem universal_grpo_frobenius_obstruction :
    (∀ (G : ℕ) (hG : 2 ≤ G) (ψ : Fin G → ℝ),
      StrictAnti ψ → 0 ≤ ψ ⟨G - 1, Nat.sub_lt (Nat.lt_of_lt_of_le Nat.zero_lt_two hG) Nat.one_pos⟩ →
      ∀ x : Fin 3 → ℝ, 0 < x 0 → x 0 < 1 →
        0 < frob3 (omegaPsi G ψ) x ∧
        (¬ ∃ U : (Fin 3 → ℝ) → ℝ,
          ContDiffAt ℝ 2 U x ∧ ∀ᶠ y in nhds x, fderiv ℝ U y = omegaPsi G ψ y) ∧
        (¬ ∃ (μ : (Fin 3 → ℝ) → ℝ) (U : (Fin 3 → ℝ) → ℝ),
          DifferentiableAt ℝ μ x ∧ μ x ≠ 0 ∧ ContDiffAt ℝ 2 U x ∧
            ∀ᶠ y in nhds x, fderiv ℝ U y = μ y • omegaPsi G ψ y)) ∧
    (∀ (G : ℕ) (hG : 2 ≤ G),
      StrictAnti (popStdProfile G) ∧ popStdProfile G ⟨G - 1, Nat.sub_lt (Nat.lt_of_lt_of_le Nat.zero_lt_two hG) Nat.one_pos⟩ = 0 ∧
      StrictAnti (besselStdProfile G) ∧ besselStdProfile G ⟨G - 1, Nat.sub_lt (Nat.lt_of_lt_of_le Nat.zero_lt_two hG) Nat.one_pos⟩ = 0 ∧
      ∀ ε : ℝ, 0 < ε →
        StrictAnti (epsVarStdProfile G ε) ∧ epsVarStdProfile G ε ⟨G - 1, Nat.sub_lt (Nat.lt_of_lt_of_le Nat.zero_lt_two hG) Nat.one_pos⟩ = 0 ∧
        StrictAnti (epsAddStdProfile G ε) ∧ epsAddStdProfile G ε ⟨G - 1, Nat.sub_lt (Nat.lt_of_lt_of_le Nat.zero_lt_two hG) Nat.one_pos⟩ = 0) := by
  refine ⟨?_, ?_⟩
  · intro G hG ψ hψ hlast x hx0 hx1
    have hpos := frob3_omegaPsi_pos G hG ψ hψ hlast x hx0 hx1
    refine ⟨hpos, ?_, ?_⟩
    · intro h
      exact hpos.ne' (frobForm_eq_zero_of_potential (omegaPsi G ψ) x h
        (Pi.single 0 1) (Pi.single 1 1) (Pi.single 2 1))
    · intro h
      exact hpos.ne' (frobForm_eq_zero_of_integratingFactor (omegaPsi G ψ) x h
        (Pi.single 0 1) (Pi.single 1 1) (Pi.single 2 1))
  · intro G hG
    exact ⟨strictAnti_popStdProfile G, popStdProfile_last G (by omega),
      strictAnti_besselStdProfile G, besselStdProfile_last G (by omega),
      fun ε hε => ⟨strictAnti_epsVarStdProfile G ε hε, epsVarStdProfile_last G ε (by omega),
        strictAnti_epsAddStdProfile G ε hε, epsAddStdProfile_last G ε (by omega)⟩⟩

/-- 2. Lifting the finite-`G` binary `{0,1}` `1/|o_i|` GRPO/GSPO Frobenius obstruction to
    `m = d + 1 ≥ 4` simplex charts via general `C²` submersions and arbitrary linear statistics
    (no disjoint-block assumption):
    - along any `C²` submersion `φ : Δ^d → ℝ³` with `0 < φ(u)_0 < 1` on `simplexChartDomain d`,
      `pullback φ (omegaPsi G ψ)` has strictly positive `frobForm` on some tangent triple, no local
      `C²` potential, and no local nonvanishing differentiable integrating factor at every `u ∈ Δ^d`;
    - along any surjective continuous linear map `L : ℝ^d →L[ℝ] ℝ³` whose first component is
      `L u 0 = ∑_{i ∈ I} u_i` for a nonempty block `I` (with arbitrary linear statistics in
      components 1 and 2), `pullback L (omegaPsi G ψ)` satisfies the same obstruction everywhere
      on `simplexChartDomain d`;
    - such a `C²` submersion on `simplexChartDomain d` exists if and only if `3 ≤ d` (`m ≥ 4`). -/
theorem simplex_submersion_and_linear_statistics_lift :
    (∀ {d : ℕ} (φ : (Fin d → ℝ) → (Fin 3 → ℝ)),
      ContDiffOn ℝ 2 φ (simplexChartDomain d) →
      (∀ u ∈ simplexChartDomain d, Function.Surjective (fderiv ℝ φ u)) →
      (∀ u ∈ simplexChartDomain d, 0 < φ u 0 ∧ φ u 0 < 1) →
      ∀ (G : ℕ) (hG : 2 ≤ G) (ψ : Fin G → ℝ),
        StrictAnti ψ → 0 ≤ ψ ⟨G - 1, Nat.sub_lt (Nat.lt_of_lt_of_le Nat.zero_lt_two hG) Nat.one_pos⟩ →
        ∀ u ∈ simplexChartDomain d,
          (∃ v₀ v₁ v₂ : Fin d → ℝ, 0 < frobForm (pullback φ (omegaPsi G ψ)) u v₀ v₁ v₂) ∧
          (¬ ∃ U : (Fin d → ℝ) → ℝ, ContDiffAt ℝ 2 U u ∧
            ∀ᶠ z in nhds u, fderiv ℝ U z = pullback φ (omegaPsi G ψ) z) ∧
          (¬ ∃ (μ : (Fin d → ℝ) → ℝ) (U : (Fin d → ℝ) → ℝ),
            DifferentiableAt ℝ μ u ∧ μ u ≠ 0 ∧ ContDiffAt ℝ 2 U u ∧
              ∀ᶠ z in nhds u, fderiv ℝ U z = μ z • pullback φ (omegaPsi G ψ) z)) ∧
    (∀ {d : ℕ} (L : (Fin d → ℝ) →L[ℝ] (Fin 3 → ℝ)),
      Function.Surjective L →
      ∀ (I : Finset (Fin d)), I.Nonempty → (∀ u, L u 0 = ∑ i ∈ I, u i) →
      ∀ (G : ℕ) (hG : 2 ≤ G) (ψ : Fin G → ℝ),
        StrictAnti ψ → 0 ≤ ψ ⟨G - 1, Nat.sub_lt (Nat.lt_of_lt_of_le Nat.zero_lt_two hG) Nat.one_pos⟩ →
        ∀ u ∈ simplexChartDomain d,
          (∃ v₀ v₁ v₂ : Fin d → ℝ, 0 < frobForm (pullback L (omegaPsi G ψ)) u v₀ v₁ v₂) ∧
          (¬ ∃ U : (Fin d → ℝ) → ℝ, ContDiffAt ℝ 2 U u ∧
            ∀ᶠ z in nhds u, fderiv ℝ U z = pullback L (omegaPsi G ψ) z) ∧
          (¬ ∃ (μ : (Fin d → ℝ) → ℝ) (U : (Fin d → ℝ) → ℝ),
            DifferentiableAt ℝ μ u ∧ μ u ≠ 0 ∧ ContDiffAt ℝ 2 U u ∧
              ∀ᶠ z in nhds u, fderiv ℝ U z = μ z • pullback L (omegaPsi G ψ) z)) ∧
    (∀ d : ℕ,
      (∃ φ : (Fin d → ℝ) → (Fin 3 → ℝ), ContDiffOn ℝ 2 φ (simplexChartDomain d) ∧
        (∀ u ∈ simplexChartDomain d, Function.Surjective (fderiv ℝ φ u)) ∧
        (∀ u ∈ simplexChartDomain d, 0 < φ u 0 ∧ φ u 0 < 1)) ↔ 3 ≤ d) := by
  refine ⟨?_, ?_, ?_⟩
  · intro d φ hφ hsub hmaps G hG ψ hψ hlast u hu
    exact pullback_omegaPsi_obstruction φ u
      (hφ.contDiffAt ((isOpen_simplexChartDomain d).mem_nhds hu)) (hsub u hu)
      (hmaps u hu).1 (hmaps u hu).2 G hG ψ hψ hlast
  · intro d L hL I hI hL0 G hG ψ hψ hlast u hu
    have hφ : ContDiffAt ℝ 2 L u := L.contDiff.contDiffAt
    have hsurj : Function.Surjective (fderiv ℝ L u) := by
      rw [ContinuousLinearMap.fderiv]
      exact hL
    have h0 : 0 < L u 0 := by
      rw [hL0]
      exact Finset.sum_pos (fun i _ => hu.1 i) hI
    have h1 : L u 0 < 1 := by
      rw [hL0]
      exact lt_of_le_of_lt (Finset.sum_le_univ_sum_of_nonneg fun i => (hu.1 i).le) hu.2
    exact pullback_omegaPsi_obstruction L u hφ hsurj h0 h1 G hG ψ hψ hlast
  · intro d
    constructor
    · rintro ⟨φ, -, hsub, -⟩
      have hu : (fun _ : Fin d => (1 : ℝ) / ((d : ℝ) + 1)) ∈ simplexChartDomain d := by
        refine ⟨fun _ => by positivity, ?_⟩
        have hd : (0 : ℝ) < (d : ℝ) + 1 := by positivity
        rw [Finset.sum_const, Finset.card_univ, Fintype.card_fin, nsmul_eq_mul, mul_one_div,
          div_lt_one hd]
        linarith
      have h := LinearMap.finrank_le_finrank_of_surjective
        (f := (fderiv ℝ φ (fun _ => 1 / ((d : ℝ) + 1)) : (Fin d → ℝ) →ₗ[ℝ] (Fin 3 → ℝ)))
        (hsub _ hu)
      simpa using h
    · intro hd
      let i0 : Fin d := ⟨0, by omega⟩
      let i1 : Fin d := ⟨1, by omega⟩
      let i2 : Fin d := ⟨2, by omega⟩
      let L : (Fin d → ℝ) →L[ℝ] (Fin 3 → ℝ) :=
        ContinuousLinearMap.pi (φ := fun _ : Fin 3 => ℝ)
          ![ContinuousLinearMap.proj (R := ℝ) (φ := fun _ : Fin d => ℝ) i0,
            ContinuousLinearMap.proj (R := ℝ) (φ := fun _ : Fin d => ℝ) i1,
            ContinuousLinearMap.proj (R := ℝ) (φ := fun _ : Fin d => ℝ) i2]
      have hsurj : Function.Surjective L := by
        have h01 : i0 ≠ i1 := by intro h; have := congrArg Fin.val h; simp [i0, i1] at this
        have h02 : i0 ≠ i2 := by intro h; have := congrArg Fin.val h; simp [i0, i2] at this
        have h12 : i1 ≠ i2 := by intro h; have := congrArg Fin.val h; simp [i1, i2] at this
        intro w
        refine ⟨w 0 • Pi.single i0 1 + w 1 • Pi.single i1 1 + w 2 • Pi.single i2 1, ?_⟩
        funext a
        fin_cases a
        · simp [L, h01, h02]
        · simp [L, h01.symm, h12]
        · simp [L, h02.symm, h12.symm]
      refine ⟨L, L.contDiff.contDiffOn, fun u _ => by rw [ContinuousLinearMap.fderiv]; exact hsurj,
        fun u hu => ?_⟩
      show 0 < u i0 ∧ u i0 < 1
      refine ⟨hu.1 i0, lt_of_le_of_lt ?_ hu.2⟩
      exact Finset.single_le_sum (fun i _ => (hu.1 i).le) (Finset.mem_univ i0)

/-- 3. Exact asymptotic (`G → ∞`) graded Vandermonde curl under the `√(Var + ε)` regularizer:
    for every `d ≥ 2`, graded payoff vector `r : Fin (d + 1) → ℝ`, `ε > 0`, and
    `x ∈ simplexChartDomain d`:
    - `curlN (omegaInf r ε) x a b = -((r_a - r_d)(r_b - r_d)(r_a - r_b)) / (2 (Var + ε) √(Var + ε))`
      (where `(Var + ε) √(Var + ε) = (Var + ε)^{3/2}`);
    - `(∃ a b, curlN (omegaInf r ε) x a b ≠ 0) ↔` `r` takes at least 3 distinct reward levels, and
      in that case `omegaInf r ε` admits no local `C²` potential around `x`;
    - in contrast, `omegaInf r ε` is universally Level-1 conformally exact with global integrating
      factor `√(payoffVar r x + ε)` (`fderiv ℝ (expectedPayoff r) x = √(Var + ε) • omegaInf r ε x`),
      and on `Δ³` (`d = 3`), `frob3 (omegaInf r ε) x = 0` identically. -/
theorem asymptotic_vandermonde_curl_and_nonexactness :
    (∀ {d : ℕ} (r : Fin (d + 1) → ℝ) (ε : ℝ) (x : Fin d → ℝ),
      2 ≤ d → 0 < ε → x ∈ simplexChartDomain d →
      (∀ a b : Fin d,
        curlN (omegaInf r ε) x a b =
          -((r a.castSucc - r (Fin.last d)) *
            (r b.castSucc - r (Fin.last d)) *
            (r a.castSucc - r b.castSucc)) /
          (2 * (payoffVar r x + ε) * Real.sqrt (payoffVar r x + ε))) ∧
      ((∃ a b : Fin d, curlN (omegaInf r ε) x a b ≠ 0) ↔
        ∃ i j k : Fin (d + 1), r i ≠ r j ∧ r i ≠ r k ∧ r j ≠ r k) ∧
      ((∃ i j k : Fin (d + 1), r i ≠ r j ∧ r i ≠ r k ∧ r j ≠ r k) →
        ¬ ∃ U : (Fin d → ℝ) → ℝ,
          ContDiffAt ℝ 2 U x ∧ ∀ᶠ y in nhds x, fderiv ℝ U y = omegaInf r ε y) ∧
      fderiv ℝ (expectedPayoff r) x = Real.sqrt (payoffVar r x + ε) • omegaInf r ε x) ∧
    (∀ (r : Fin 4 → ℝ) (ε : ℝ) (x : Fin 3 → ℝ),
      0 < ε → x ∈ simplexChartDomain 3 → frob3 (omegaInf r ε) x = 0) := by
  refine ⟨?_, ?_⟩
  · intro d r ε x _ hε hx
    have hpos : 0 < payoffVar r x + ε := payoffVar_add_pos r hε hx
    have hcurl := curlN_omegaInf r ε x hpos
    have hiff : (∃ a b : Fin d, curlN (omegaInf r ε) x a b ≠ 0) ↔
        ∃ i j k : Fin (d + 1), r i ≠ r j ∧ r i ≠ r k ∧ r j ≠ r k := by
      constructor
      · rintro ⟨a, b, hab⟩
        by_contra hnot
        have h2 : ∀ i j k : Fin (d + 1), r i = r j ∨ r i = r k ∨ r j = r k := by
          intro i j k
          by_contra h3
          push Not at h3
          exact hnot ⟨i, j, k, h3.1, h3.2.1, h3.2.2⟩
        have hz : (r a.castSucc - r (Fin.last d)) * (r b.castSucc - r (Fin.last d)) *
            (r a.castSucc - r b.castSucc) = 0 := by
          rcases h2 a.castSucc b.castSucc (Fin.last d) with h | h | h <;> rw [h] <;> ring
        exact hab (by rw [hcurl a b, hz, neg_zero, zero_div])
      · intro h3
        obtain ⟨a, b, ha, hb, hab⟩ := exists_castSucc_pair_of_three_values r h3
        refine ⟨a, b, ?_⟩
        rw [hcurl a b]
        exact div_ne_zero
          (neg_ne_zero.mpr (mul_ne_zero (mul_ne_zero (sub_ne_zero.mpr ha) (sub_ne_zero.mpr hb))
            (sub_ne_zero.mpr hab)))
          (mul_pos (mul_pos two_pos hpos) (Real.sqrt_pos.mpr hpos)).ne'
    have hnopot : (∃ i j k : Fin (d + 1), r i ≠ r j ∧ r i ≠ r k ∧ r j ≠ r k) →
        ¬ ∃ U : (Fin d → ℝ) → ℝ,
          ContDiffAt ℝ 2 U x ∧ ∀ᶠ y in nhds x, fderiv ℝ U y = omegaInf r ε y := by
      intro h3
      obtain ⟨a, b, hc⟩ := hiff.mpr h3
      exact not_exists_potential_of_curlN_ne_zero _ x a b hc
    have hconf : fderiv ℝ (expectedPayoff r) x =
        Real.sqrt (payoffVar r x + ε) • omegaInf r ε x := by
      rw [(hasFDerivAt_expectedPayoff r x).fderiv]
      unfold omegaInf linForm
      rw [smul_smul, mul_one_div_cancel (Real.sqrt_pos.mpr hpos).ne', one_smul]
    exact ⟨hcurl, hiff, hnopot, hconf⟩
  · intro r ε x hε hx
    have hpos : 0 < payoffVar r x + ε := payoffVar_add_pos r hε hx
    have happ : ∀ k : Fin 3, omegaInf r ε x (Pi.single k 1) =
        (1 / Real.sqrt (payoffVar r x + ε)) * (r k.castSucc - r (Fin.last 3)) := fun k => by
      have h : omegaInf r ε x =
          (1 / Real.sqrt (payoffVar r x + ε)) •
            linForm (fun j => r j.castSucc - r (Fin.last 3)) := rfl
      rw [h, smul_apply, linForm_single, smul_eq_mul]
    unfold frob3
    rw [curlN_omegaInf r ε x hpos 1 2, curlN_omegaInf r ε x hpos 2 0,
      curlN_omegaInf r ε x hpos 0 1, happ 0, happ 1, happ 2]
    ring

/-- 4. Non-decaying uncentered binary REINFORCE batch-mean-length normalization curl (`X2 Part A`):
    for every positive length vector `len : Fin 3 → ℝ` and open-simplex point `x ∈ Δ²`:
    - for every batch size `G ≥ 2`, the uncentered binary REINFORCE field `batchScoreFieldG G len`
      (`witnessPay = (0, 1, 0)`, no baseline subtraction) satisfies
      `curl2 (batchScoreFieldG G len) x = G (G - 1) (len 2 - len 0) E[1/((len 0 + len 1 + S_{G-2})(len 1 + len 2 + S_{G-2}))]`;
    - as `G → ∞`, `curl2 (batchScoreFieldG G len) x` converges to `(len 2 - len 0) / (meanLen len x)²`,
      matching the curl of the limiting 1-form `(1 / meanLen) dJ` shared with centered LOO;
    - whenever `len 0 ≠ len 2`, this limit is strictly nonzero, no local `C²` potential exists for
      any `G ≥ 2`, and the curl neither tends to `0` nor decays at `O(1/G)`. -/
theorem batch_mean_length_curl_nondecay_and_limit
    (len : Fin 3 → ℝ) (hlen : ∀ i, 0 < len i)
    (x : Fin 2 → ℝ) (hx : x ∈ simplexChartDomain 2) :
    (∀ G : ℕ, 2 ≤ G →
      curl2 (batchScoreFieldG G len) x =
        (G : ℝ) * ((G : ℝ) - 1) * (len 2 - len 0) *
          invProdMoment len x (G - 2) (len 0 + len 1) (len 1 + len 2)) ∧
    Filter.Tendsto (fun G : ℕ => curl2 (batchScoreFieldG G len) x) Filter.atTop
      (nhds ((len 2 - len 0) / (meanLen len x) ^ 2)) ∧
    (len 0 ≠ len 2 →
      (len 2 - len 0) / (meanLen len x) ^ 2 ≠ 0 ∧
      (∀ G : ℕ, 2 ≤ G →
        ¬ ∃ U : (Fin 2 → ℝ) → ℝ, ContDiffAt ℝ 2 U x ∧
          ∀ᶠ y in nhds x, ∀ k : Fin 2, fderiv ℝ U y (Pi.single k 1) = batchScoreFieldG G len y k) ∧
      (¬ Filter.Tendsto (fun G : ℕ => curl2 (batchScoreFieldG G len) x) Filter.atTop (nhds 0)) ∧
      (¬ ∃ C : ℝ, ∀ n : ℕ, |curl2 (batchScoreFieldG (n + 2) len) x| ≤ C / ((n : ℝ) + 2))) := by
  have hformula : ∀ G : ℕ, 2 ≤ G →
      curl2 (batchScoreFieldG G len) x =
        (G : ℝ) * ((G : ℝ) - 1) * (len 2 - len 0) *
          invProdMoment len x (G - 2) (len 0 + len 1) (len 1 + len 2) := by
    intro G hG
    obtain ⟨n, rfl⟩ := Nat.exists_eq_add_of_le' hG
    rw [curl2_batchScoreFieldG_succ2 n len hlen x (hx.1 1).ne', Nat.add_sub_cancel]
    push_cast
    ring
  have hlim_shift := tendsto_curl2_batchScoreFieldG len hlen x hx
  have hlim : Filter.Tendsto (fun G : ℕ => curl2 (batchScoreFieldG G len) x) Filter.atTop
      (nhds ((len 2 - len 0) / (meanLen len x) ^ 2)) :=
    (Filter.tendsto_add_atTop_iff_nat 2).1 hlim_shift
  refine ⟨hformula, hlim, fun hne => ?_⟩
  have hmean_pos : 0 < meanLen len x := by
    unfold meanLen
    exact Finset.sum_pos (fun i _ => mul_pos (simplex3_pos x hx i) (hlen i)) Finset.univ_nonempty
  have hlim_ne : (len 2 - len 0) / (meanLen len x) ^ 2 ≠ 0 :=
    div_ne_zero (sub_ne_zero.mpr (Ne.symm hne)) (pow_pos hmean_pos 2).ne'
  have hnopot : ∀ G : ℕ, 2 ≤ G →
      ¬ ∃ U : (Fin 2 → ℝ) → ℝ, ContDiffAt ℝ 2 U x ∧
        ∀ᶠ y in nhds x, ∀ k : Fin 2, fderiv ℝ U y (Pi.single k 1) = batchScoreFieldG G len y k := by
    intro G hG
    obtain ⟨n, rfl⟩ := Nat.exists_eq_add_of_le' hG
    refine no_local_potential_of_curl2_ne_zero ?_
    rw [curl2_batchScoreFieldG_succ2 n len hlen x (hx.1 1).ne']
    have hpos := invProdMoment_pos len hlen x hx n
    have hc : 0 < ((n : ℝ) + 2) * ((n : ℝ) + 1) := by positivity
    exact mul_ne_zero (mul_ne_zero hc.ne' (sub_ne_zero.mpr (Ne.symm hne))) hpos.ne'
  have hnot0 : ¬ Filter.Tendsto (fun G : ℕ => curl2 (batchScoreFieldG G len) x) Filter.atTop
      (nhds 0) := by
    intro h0
    exact hlim_ne (tendsto_nhds_unique hlim h0)
  have hnotO : ¬ ∃ C : ℝ, ∀ n : ℕ,
      |curl2 (batchScoreFieldG (n + 2) len) x| ≤ C / ((n : ℝ) + 2) := by
    rintro ⟨C, hC⟩
    have hC0 : Filter.Tendsto (fun n : ℕ => C / ((n : ℝ) + 2)) Filter.atTop (nhds 0) := by
      have h := (tendsto_const_div_atTop_nhds_zero_nat C).comp (Filter.tendsto_add_atTop_nat 2)
      refine h.congr (fun n => by simp [Function.comp])
    have habs0 : Filter.Tendsto (fun n : ℕ => |curl2 (batchScoreFieldG (n + 2) len) x|)
        Filter.atTop (nhds 0) :=
      squeeze_zero (fun _ => abs_nonneg _) hC hC0
    have habs_lim := hlim_shift.abs
    have heq := tendsto_nhds_unique habs_lim habs0
    exact hlim_ne (abs_eq_zero.mp heq)
  exact ⟨hlim_ne, hnopot, hnot0, hnotO⟩

end

end ComparatorChallenges.GradedGRPOFrobenius
