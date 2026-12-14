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
  sorry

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
  sorry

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
  sorry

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
  sorry

end

end ComparatorChallenges.GradedGRPOFrobenius
