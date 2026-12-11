/-
# W10.2 — General group size: universal binary exactness and Bessel-std Frobenius obstruction

All results live in `namespace PureMathWave10.M2`.

* **Part A** (`M2_1_UniversalBinaryExactPotential`, `M2_1_StdNormalizedBinaryExact`):
  for every sample size `G ≥ 2`, every finite outcome space `Fin m`, every `{0,1}`-valued payoff
  `b : Fin m → Bool` and every peer-symmetric weighting rule `w : Bool → ℕ → ℝ`, the expected
  simplex 1-form `omega_bin` has the explicit polynomial potential `Phi_bin G w ∘ J_bin b`.
  `coeff_bin_eq_iid_expectation` shows that the binomial coefficient form is the genuine
  expectation over `G - 1` i.i.d. peer draws, and `stdWeight_binary` shows that population-std
  and Bessel-std normalised centred weights are peer-symmetric rules on binary payoffs.
* **Part B** (`M2_2`, `M2_3`, `M2_4`): on the 4-outcome simplex with payoffs `R = (0,1,2,3)`,
  the `G = 3` Bessel sample-std 1-form `ω3` has
  `ω ∧ dω = -9/14 - (2/7)√7 - (1/14)√21 < 0` at the barycenter, hence has neither a local
  `C^2` potential nor a local nonvanishing `C^1` integrating factor there.
* **Part C** (`M2_5`, `M2_6`): the same for `G = 4`, with `ω ∧ dω < -1` at the barycenter.

The value tables `A3_*`, `A4_*` and the closed forms `Q3_*`, `Q4_*` are exact (entries in
`ℚ(√2, √3, √6, √15, √21, √33, √57)`); every entry is proved from the definitions.
-/
import Mathlib

set_option autoImplicit false
set_option relaxedAutoImplicit false

open Finset Filter Topology

namespace PureMathWave10.M2

noncomputable section

/-! ## Part A — universal binary exactness -/

/-- Total probability mass of the `true`-valued outcomes: `J = ∑ i, [b i] p i`. -/
def J_bin {m : ℕ} (b : Fin m → Bool) (p : Fin m → ℝ) : ℝ :=
  ∑ i : Fin m, if b i then p i else 0

/-- Expected weight of outcome `i` when each of the `G - 1` independent peers is `true`-valued
with probability `J_bin b p`, and `w self k` is the weight of an outcome of value `self` facing
`k` `true`-valued peers (see `coeff_bin_eq_iid_expectation` for the i.i.d. tuple form). -/
def coeff_bin {m : ℕ} (G : ℕ) (b : Fin m → Bool) (w : Bool → ℕ → ℝ) (p : Fin m → ℝ)
    (i : Fin m) : ℝ :=
  ∑ k ∈ Finset.range G,
    ((Nat.choose (G - 1) k : ℝ) * (J_bin b p) ^ k * (1 - J_bin b p) ^ (G - 1 - k)) * w (b i) k

/-- The induced expected 1-form evaluated on a direction `v`. -/
def omega_bin {m : ℕ} (G : ℕ) (b : Fin m → Bool) (w : Bool → ℕ → ℝ) (p v : Fin m → ℝ) : ℝ :=
  ∑ i : Fin m, coeff_bin G b w p i * v i

/-- The scalar integrand `f(t) = ∑ k, C(G-1,k) (w true k - w false k) t^k (1-t)^(G-1-k)`. -/
def f_bin (G : ℕ) (w : Bool → ℕ → ℝ) (t : ℝ) : ℝ :=
  ∑ k ∈ Finset.range G,
    (Nat.choose (G - 1) k : ℝ) * (w true k - w false k) * t ^ k * (1 - t) ^ (G - 1 - k)

/-- The `false`-valued (baseline) coefficient, as a function of `t = J`. -/
def base_bin (G : ℕ) (w : Bool → ℕ → ℝ) (t : ℝ) : ℝ :=
  ∑ k ∈ Finset.range G,
    ((Nat.choose (G - 1) k : ℝ) * t ^ k * (1 - t) ^ (G - 1 - k)) * w false k

/-- Explicit polynomial antiderivative of `f_bin G w`, obtained by expanding
`(1 - t)^(G-1-k) = ∑ j, (-1)^j C(G-1-k, j) t^j` and integrating term by term. -/
def Phi_bin (G : ℕ) (w : Bool → ℕ → ℝ) (t : ℝ) : ℝ :=
  ∑ k ∈ Finset.range G, ∑ j ∈ Finset.range (G - k),
    (Nat.choose (G - 1) k : ℝ) * (w true k - w false k) *
      ((-1) ^ j * (Nat.choose (G - 1 - k) j : ℝ)) * (t ^ (k + j + 1) / ((k + j + 1 : ℕ) : ℝ))

/-- Binomial expansion of `(1 - t)^n`. -/
theorem one_sub_pow_expand (t : ℝ) (n : ℕ) :
    (1 - t) ^ n = ∑ j ∈ Finset.range (n + 1), (-1) ^ j * (Nat.choose n j : ℝ) * t ^ j := by
  have h := add_pow (-t) 1 n
  rw [sub_eq_neg_add, h]
  refine Finset.sum_congr rfl fun j _ => ?_
  rw [neg_pow, one_pow]
  ring

/-- `Phi_bin G w` is an antiderivative of `f_bin G w` on all of `ℝ`. -/
theorem hasDerivAt_Phi_bin (G : ℕ) (w : Bool → ℕ → ℝ) (t : ℝ) :
    HasDerivAt (Phi_bin G w) (f_bin G w t) t := by
  unfold Phi_bin f_bin
  refine HasDerivAt.fun_sum fun k hk => ?_
  have hk' : G - 1 - k + 1 = G - k := by
    have := Finset.mem_range.1 hk
    omega
  rw [one_sub_pow_expand, hk', Finset.mul_sum]
  refine HasDerivAt.fun_sum fun j _ => ?_
  have h := ((hasDerivAt_pow (k + j + 1) t).div_const ((k + j + 1 : ℕ) : ℝ)).const_mul
    ((Nat.choose (G - 1) k : ℝ) * (w true k - w false k) *
      ((-1) ^ j * (Nat.choose (G - 1 - k) j : ℝ)))
  convert h using 1
  have hne : ((k + j + 1 : ℕ) : ℝ) ≠ 0 := by positivity
  rw [Nat.add_sub_cancel]
  field_simp
  ring

theorem Phi_bin_zero (G : ℕ) (w : Bool → ℕ → ℝ) : Phi_bin G w 0 = 0 := by
  simp [Phi_bin]

/-- `Phi_bin G w` is a polynomial, hence smooth (indeed analytic) of every order. -/
theorem contDiff_Phi_bin (G : ℕ) (w : Bool → ℕ → ℝ) {n : WithTop ℕ∞} :
    ContDiff ℝ n (Phi_bin G w) := by
  unfold Phi_bin
  fun_prop

/-- `J_bin b` as a continuous linear functional. -/
def J_binL {m : ℕ} (b : Fin m → Bool) : (Fin m → ℝ) →L[ℝ] ℝ :=
  ∑ i : Fin m, if b i then ContinuousLinearMap.proj i else 0

theorem J_binL_apply {m : ℕ} (b : Fin m → Bool) (v : Fin m → ℝ) : J_binL b v = J_bin b v := by
  unfold J_binL J_bin
  rw [_root_.sum_apply]
  refine Finset.sum_congr rfl fun i _ => ?_
  split_ifs <;> simp

/-- The coefficient only depends on `i` through `b i`: baseline plus `f_bin` on `true` outcomes. -/
theorem coeff_bin_eq {m : ℕ} (G : ℕ) (b : Fin m → Bool) (w : Bool → ℕ → ℝ) (p : Fin m → ℝ)
    (i : Fin m) :
    coeff_bin G b w p i
      = base_bin G w (J_bin b p) + f_bin G w (J_bin b p) * (if b i then 1 else 0) := by
  unfold coeff_bin base_bin f_bin
  cases b i
  · simp
  · simp only [ite_true, mul_one, ← Finset.sum_add_distrib]
    refine Finset.sum_congr rfl fun k _ => ?_
    ring

/-- `omega_bin` splits into a multiple of `∑ v` (which dies on tangent vectors) and `f_bin • J`. -/
theorem omega_bin_eq {m : ℕ} (G : ℕ) (b : Fin m → Bool) (w : Bool → ℕ → ℝ) (p v : Fin m → ℝ) :
    omega_bin G b w p v
      = base_bin G w (J_bin b p) * ∑ i : Fin m, v i + f_bin G w (J_bin b p) * J_bin b v := by
  unfold omega_bin
  simp only [coeff_bin_eq]
  unfold J_bin
  rw [Finset.mul_sum, Finset.mul_sum, ← Finset.sum_add_distrib]
  refine Finset.sum_congr rfl fun i _ => ?_
  split_ifs <;> ring

/-- The Fréchet derivative of the potential `q ↦ Phi_bin G w (J_bin b q)` at `p`. -/
def dPhi_bin {m : ℕ} (G : ℕ) (b : Fin m → Bool) (w : Bool → ℕ → ℝ) (p : Fin m → ℝ) :
    (Fin m → ℝ) →L[ℝ] ℝ :=
  f_bin G w (J_bin b p) • J_binL b

/-- The potential is Fréchet differentiable everywhere with derivative `dPhi_bin`. -/
theorem hasFDerivAt_Phi_bin_comp {m : ℕ} (G : ℕ) (b : Fin m → Bool) (w : Bool → ℕ → ℝ)
    (p : Fin m → ℝ) :
    HasFDerivAt (fun q : Fin m → ℝ => Phi_bin G w (J_bin b q)) (dPhi_bin G b w p) p := by
  have hJ : HasFDerivAt (fun q : Fin m → ℝ => J_bin b q) (J_binL b) p := by
    have h := (J_binL b).hasFDerivAt (x := p)
    have he : (fun q : Fin m → ℝ => J_bin b q) = ⇑(J_binL b) := by
      funext q
      rw [J_binL_apply]
    rw [he]
    exact h
  exact (hasDerivAt_Phi_bin G w (J_bin b p)).comp_hasFDerivAt p hJ

/-- On simplex tangent directions the derivative of the potential is the 1-form `omega_bin`. -/
theorem dPhi_bin_apply_tangent {m : ℕ} (G : ℕ) (b : Fin m → Bool) (w : Bool → ℕ → ℝ)
    (p v : Fin m → ℝ) (hv : ∑ i : Fin m, v i = 0) :
    dPhi_bin G b w p v = omega_bin G b w p v := by
  rw [omega_bin_eq, hv, mul_zero, zero_add]
  simp [dPhi_bin, J_binL_apply]

/-- Free-coordinate embedding of the `(n+1)`-outcome simplex: last coordinate `1 - ∑ x`. -/
def pSimplex {n : ℕ} (x : Fin n → ℝ) : Fin (n + 1) → ℝ :=
  Fin.snoc (α := fun _ => ℝ) x (1 - ∑ a : Fin n, x a)

/-- Differential of `pSimplex`: a free direction `v` lifts to the tangent vector `(v, -∑ v)`. -/
def tangentLift {n : ℕ} (v : Fin n → ℝ) : Fin (n + 1) → ℝ :=
  Fin.snoc (α := fun _ => ℝ) v (-∑ a : Fin n, v a)

theorem sum_pSimplex {n : ℕ} (x : Fin n → ℝ) : ∑ i : Fin (n + 1), pSimplex x i = 1 := by
  simp [pSimplex, Fin.sum_univ_castSucc]

theorem sum_tangentLift {n : ℕ} (v : Fin n → ℝ) : ∑ i : Fin (n + 1), tangentLift v i = 0 := by
  simp [tangentLift, Fin.sum_univ_castSucc]

/-- The 1-form `omega_bin` pulled back to free simplex coordinates. -/
def omega_free {n : ℕ} (G : ℕ) (b : Fin (n + 1) → Bool) (w : Bool → ℕ → ℝ) (x : Fin n → ℝ) :
    (Fin n → ℝ) →L[ℝ] ℝ :=
  ∑ a : Fin n, (coeff_bin G b w (pSimplex x) a.castSucc
      - coeff_bin G b w (pSimplex x) (Fin.last n)) • ContinuousLinearMap.proj a

/-- `omega_free` is the pullback of `omega_bin` along `pSimplex`. -/
theorem omega_free_apply {n : ℕ} (G : ℕ) (b : Fin (n + 1) → Bool) (w : Bool → ℕ → ℝ)
    (x v : Fin n → ℝ) :
    omega_free G b w x v = omega_bin G b w (pSimplex x) (tangentLift v) := by
  simp [omega_free, omega_bin, tangentLift, Fin.sum_univ_castSucc, Finset.mul_sum, sub_mul,
    Finset.sum_sub_distrib]
  ring

/-- Real-valued indicator of `b`. -/
def betaBin {m : ℕ} (b : Fin m → Bool) (i : Fin m) : ℝ := if b i then 1 else 0

/-- Linear part of `x ↦ J_bin b (pSimplex x)`. -/
def J_freeL {n : ℕ} (b : Fin (n + 1) → Bool) : (Fin n → ℝ) →L[ℝ] ℝ :=
  ∑ a : Fin n, (betaBin b a.castSucc - betaBin b (Fin.last n)) • ContinuousLinearMap.proj a

theorem J_freeL_apply {n : ℕ} (b : Fin (n + 1) → Bool) (v : Fin n → ℝ) :
    J_freeL b v = ∑ a : Fin n, (betaBin b a.castSucc - betaBin b (Fin.last n)) * v a := by
  simp [J_freeL]

theorem J_bin_pSimplex {n : ℕ} (b : Fin (n + 1) → Bool) (y : Fin n → ℝ) :
    J_bin b (pSimplex y) = betaBin b (Fin.last n) + J_freeL b y := by
  have h : ∀ (i : Fin (n + 1)) (r : ℝ), (if b i then r else 0) = betaBin b i * r := by
    intro i r
    unfold betaBin
    split_ifs <;> simp
  rw [J_freeL_apply]
  simp only [J_bin, h, pSimplex, Fin.sum_univ_castSucc, Fin.snoc_castSucc, Fin.snoc_last,
    sub_mul, Finset.sum_sub_distrib, ← Finset.mul_sum]
  ring

theorem hasFDerivAt_J_free {n : ℕ} (b : Fin (n + 1) → Bool) (x : Fin n → ℝ) :
    HasFDerivAt (fun y : Fin n → ℝ => J_bin b (pSimplex y)) (J_freeL b) x := by
  have hfun : (fun y : Fin n → ℝ => J_bin b (pSimplex y))
      = fun y => betaBin b (Fin.last n) + J_freeL b y := funext (J_bin_pSimplex b)
  rw [hfun]
  exact (J_freeL b).hasFDerivAt.const_add _

theorem f_bin_smul_J_freeL {n : ℕ} (G : ℕ) (b : Fin (n + 1) → Bool) (w : Bool → ℕ → ℝ)
    (x : Fin n → ℝ) :
    f_bin G w (J_bin b (pSimplex x)) • J_freeL b = omega_free G b w x := by
  ext v
  simp only [omega_free, J_freeL_apply, FunLike.coe_smul, Pi.smul_apply,
    smul_eq_mul, FunLike.coe_sum, Finset.sum_apply, ContinuousLinearMap.proj_apply,
    Finset.mul_sum, coeff_bin_eq]
  refine Finset.sum_congr rfl fun a _ => ?_
  unfold betaBin
  ring

/-- Global exactness in free simplex coordinates. -/
theorem hasFDerivAt_Phi_free {n : ℕ} (G : ℕ) (b : Fin (n + 1) → Bool) (w : Bool → ℕ → ℝ)
    (x : Fin n → ℝ) :
    HasFDerivAt (fun y : Fin n → ℝ => Phi_bin G w (J_bin b (pSimplex y)))
      (omega_free G b w x) x := by
  rw [← f_bin_smul_J_freeL]
  exact HasDerivAt.comp_hasFDerivAt (h₂ := Phi_bin G w)
    (f := fun y : Fin n → ℝ => J_bin b (pSimplex y)) x
    (hasDerivAt_Phi_bin G w (J_bin b (pSimplex x))) (hasFDerivAt_J_free b x)

/-! ### Part A.2 — the binomial coefficient form really is the i.i.d. expectation -/

/-- Number of `true`-valued draws in a tuple `s` of `n` outcomes. -/
def trueCount {m n : ℕ} (b : Fin m → Bool) (s : Fin n → Fin m) : ℕ :=
  ∑ j : Fin n, if b (s j) then 1 else 0

/-- Binomial sum `∑ k ≤ n, C(n,k) J^k D^(n-k) g k`. -/
def binomSum (n : ℕ) (J D : ℝ) (g : ℕ → ℝ) : ℝ :=
  ∑ k ∈ Finset.range (n + 1), (Nat.choose n k : ℝ) * J ^ k * D ^ (n - k) * g k

theorem binomSum_succ (n : ℕ) (J D : ℝ) (g : ℕ → ℝ) :
    binomSum (n + 1) J D g = J * binomSum n J D (fun k => g (k + 1)) + D * binomSum n J D g := by
  unfold binomSum
  rw [Finset.sum_range_succ' _ (n + 1)]
  have h1 : ∀ k ∈ Finset.range (n + 1),
      ((n + 1).choose (k + 1) : ℝ) * J ^ (k + 1) * D ^ (n + 1 - (k + 1)) * g (k + 1)
        = J * ((n.choose k : ℝ) * J ^ k * D ^ (n - k) * g (k + 1))
          + (n.choose (k + 1) : ℝ) * J ^ (k + 1) * D ^ (n - k) * g (k + 1) := by
    intro k _
    rw [Nat.choose_succ_succ, Nat.cast_add, Nat.add_sub_add_right]
    ring
  rw [Finset.sum_congr rfl h1, Finset.sum_add_distrib, ← Finset.mul_sum]
  have h2 : ∑ k ∈ Finset.range (n + 1),
        (n.choose (k + 1) : ℝ) * J ^ (k + 1) * D ^ (n - k) * g (k + 1)
      = D * ∑ k ∈ Finset.range n,
        (n.choose (k + 1) : ℝ) * J ^ (k + 1) * D ^ (n - (k + 1)) * g (k + 1) := by
    rw [Finset.sum_range_succ, Nat.choose_succ_self, Finset.mul_sum]
    simp only [Nat.cast_zero, zero_mul, add_zero]
    refine Finset.sum_congr rfl fun k hk => ?_
    have hk' : n - k = (n - (k + 1)) + 1 := by
      have := Finset.mem_range.1 hk
      omega
    rw [hk', pow_succ]
    ring
  have h3 : ∑ k ∈ Finset.range (n + 1), (n.choose k : ℝ) * J ^ k * D ^ (n - k) * g k
      = ∑ k ∈ Finset.range n,
          (n.choose (k + 1) : ℝ) * J ^ (k + 1) * D ^ (n - (k + 1)) * g (k + 1)
        + D ^ n * g 0 := by
    rw [Finset.sum_range_succ']
    simp
  rw [h2, h3]
  simp only [Nat.choose_zero_right, Nat.cast_one, pow_zero, Nat.sub_zero]
  ring

/-- **I.i.d. collapse.** The expectation of a function `g` of the number of `true`-valued draws
among `n` independent draws from the (unnormalised) weights `p` is the binomial sum in
`J = J_bin b p` and `∑ p - J`. -/
theorem iid_trueCount_expectation {m : ℕ} (b : Fin m → Bool) (p : Fin m → ℝ) (n : ℕ)
    (g : ℕ → ℝ) :
    ∑ s : Fin n → Fin m, (∏ j : Fin n, p (s j)) * g (trueCount b s)
      = binomSum n (J_bin b p) ((∑ i : Fin m, p i) - J_bin b p) g := by
  induction n generalizing g with
  | zero => simp [binomSum, trueCount]
  | succ n ih =>
    rw [binomSum_succ, ← ih, ← ih, ← (Fin.consEquiv fun _ : Fin (n + 1) => Fin m).sum_comp,
      Fintype.sum_prod_type]
    have hstep : ∀ a : Fin m,
        ∑ s : Fin n → Fin m,
          (∏ j : Fin (n + 1), p ((Fin.consEquiv fun _ : Fin (n + 1) => Fin m) (a, s) j))
            * g (trueCount b ((Fin.consEquiv fun _ : Fin (n + 1) => Fin m) (a, s)))
        = (if b a then p a else 0)
            * ∑ s : Fin n → Fin m, (∏ j : Fin n, p (s j)) * g (trueCount b s + 1)
          + (p a - if b a then p a else 0)
            * ∑ s : Fin n → Fin m, (∏ j : Fin n, p (s j)) * g (trueCount b s) := by
      intro a
      rw [Finset.mul_sum, Finset.mul_sum, ← Finset.sum_add_distrib]
      refine Finset.sum_congr rfl fun s _ => ?_
      have hc : trueCount b ((Fin.consEquiv fun _ : Fin (n + 1) => Fin m) (a, s))
          = trueCount b s + if b a then 1 else 0 := by
        simp [trueCount, Fin.sum_univ_succ, add_comm]
      rw [hc, Fin.consEquiv_apply, Fin.prod_univ_succ]
      simp only [Fin.cons_zero, Fin.cons_succ]
      split_ifs <;> simp <;> ring
    rw [Finset.sum_congr rfl fun a _ => hstep a, Finset.sum_add_distrib, ← Finset.sum_mul,
      ← Finset.sum_mul, Finset.sum_sub_distrib]
    rfl

/-- On the simplex (`∑ p = 1`) the coefficient `coeff_bin G b w p i` is exactly the expected
weight `𝔼 w (b i) (#true peers)` of outcome `i` under `G - 1` i.i.d. peer draws from `p`. -/
theorem coeff_bin_eq_iid_expectation {m : ℕ} (G : ℕ) (hG : 2 ≤ G) (b : Fin m → Bool)
    (w : Bool → ℕ → ℝ) (p : Fin m → ℝ) (hp : ∑ i : Fin m, p i = 1) (i : Fin m) :
    coeff_bin G b w p i
      = ∑ s : Fin (G - 1) → Fin m, (∏ j : Fin (G - 1), p (s j)) * w (b i) (trueCount b s) := by
  rw [iid_trueCount_expectation, hp]
  unfold coeff_bin binomSum
  have hG' : G - 1 + 1 = G := by omega
  rw [hG']

/-! ### Part A.3 — population-std and Bessel-std normalisations are peer-count weights -/

/-- Std-normalised centred weight of entry `j0` of a sample `r : Fin G → ℝ`:
`(r j0 - mean) / (std + ε)` where `std² = ∑ (r j - mean)² / (G - ddof)`
(`ddof = 0`: population std, `ddof = 1`: Bessel sample std). -/
def stdWeight {G : ℕ} (ddof : ℕ) (ε : ℝ) (r : Fin G → ℝ) (j0 : Fin G) : ℝ :=
  (r j0 - (∑ j : Fin G, r j) / G)
    / (Real.sqrt ((∑ j : Fin G, (r j - (∑ l : Fin G, r l) / G) ^ 2) / ((G : ℝ) - ddof)) + ε)

/-- The peer-count weighting rule induced by `stdWeight` on `{0, 1}`-valued samples: own value
`self`, `k` of the `G - 1` peers equal to `1`. -/
def w_binStd (G ddof : ℕ) (ε : ℝ) (self : Bool) (k : ℕ) : ℝ :=
  ((if self then 1 else 0) - ((k : ℝ) + (if self then 1 else 0)) / G)
    / (Real.sqrt ((((k : ℝ) + (if self then 1 else 0))
        * ((G : ℝ) - ((k : ℝ) + (if self then 1 else 0))) / G) / ((G : ℝ) - ddof)) + ε)

theorem binary_sum_sq_dev {G : ℕ} (hG : 0 < G) (r : Fin G → ℝ) (hr : ∀ j, r j = 0 ∨ r j = 1) :
    ∑ j : Fin G, (r j - (∑ l : Fin G, r l) / G) ^ 2
      = (∑ l : Fin G, r l) * ((G : ℝ) - ∑ l : Fin G, r l) / G := by
  have hG' : (G : ℝ) ≠ 0 := by positivity
  set T : ℝ := ∑ l : Fin G, r l with hT
  have h : ∀ j : Fin G, (r j - T / G) ^ 2 = r j - 2 * (T / G) * r j + (T / G) ^ 2 := by
    intro j
    rcases hr j with h | h <;> rw [h] <;> ring
  rw [Finset.sum_congr rfl fun j _ => h j, Finset.sum_add_distrib, Finset.sum_sub_distrib,
    ← Finset.mul_sum, ← hT, Finset.sum_const, Finset.card_univ, Fintype.card_fin, nsmul_eq_mul]
  field_simp
  ring

/-- On a `{0, 1}`-valued sample the std-normalised weight depends only on the own value and on
the number of `1`-valued peers, through `w_binStd`. -/
theorem stdWeight_binary {G : ℕ} (hG : 0 < G) (ddof : ℕ) (ε : ℝ) (r : Fin G → ℝ)
    (hr : ∀ j, r j = 0 ∨ r j = 1) (j0 : Fin G) (self : Bool) (k : ℕ)
    (hself : r j0 = if self then 1 else 0)
    (hk : ∑ j : Fin G, r j = (k : ℝ) + (if self then 1 else 0)) :
    stdWeight ddof ε r j0 = w_binStd G ddof ε self k := by
  unfold stdWeight w_binStd
  rw [binary_sum_sq_dev hG r hr, hk, hself]

/-- **M2.1 (Universal binary exactness).** For every sample size `G ≥ 2`, every finite outcome
space `Fin m`, every `{0,1}`-valued payoff `b` and every peer-symmetric weighting rule `w`, the
explicit polynomial `Phi_bin G w` composed with `J_bin b` is a global scalar potential of the
induced expected 1-form `omega_bin`. -/
theorem M2_1_UniversalBinaryExactPotential (G : ℕ) (_hG : 2 ≤ G) (w : Bool → ℕ → ℝ) :
    (∀ t : ℝ, HasDerivAt (Phi_bin G w) (f_bin G w t) t) ∧
    (∀ (m : ℕ) (b : Fin m → Bool) (p : Fin m → ℝ),
      HasFDerivAt (fun q : Fin m → ℝ => Phi_bin G w (J_bin b q)) (dPhi_bin G b w p) p ∧
      ∀ v : Fin m → ℝ, ∑ i : Fin m, v i = 0 → dPhi_bin G b w p v = omega_bin G b w p v) ∧
    (∀ (n : ℕ) (b : Fin (n + 1) → Bool) (x : Fin n → ℝ),
      fderiv ℝ (fun y : Fin n → ℝ => Phi_bin G w (J_bin b (pSimplex y))) x = omega_free G b w x ∧
      (∀ v : Fin n → ℝ, omega_free G b w x v = omega_bin G b w (pSimplex x) (tangentLift v)) ∧
      ∀ v : Fin n → ℝ, ∑ i : Fin (n + 1), tangentLift v i = 0) :=
  ⟨hasDerivAt_Phi_bin G w,
    fun _ b p => ⟨hasFDerivAt_Phi_bin_comp G b w p, dPhi_bin_apply_tangent G b w p⟩,
    fun _ b x => ⟨(hasFDerivAt_Phi_free G b w x).fderiv, omega_free_apply G b w x,
      sum_tangentLift⟩⟩

/-- **M2.1, std-normalised instances.** Global exactness in free simplex coordinates for the
population-std (`ddof = 0`) and Bessel-std (`ddof = 1`) normalised centred weights, for every
`G ≥ 2`, every outcome count and every regulariser `ε ≥ 0`. -/
theorem M2_1_StdNormalizedBinaryExact (G : ℕ) (hG : 2 ≤ G) (ε : ℝ) (_hε : 0 ≤ ε) (n : ℕ)
    (b : Fin (n + 1) → Bool) (x : Fin n → ℝ) :
    fderiv ℝ (fun y : Fin n → ℝ => Phi_bin G (w_binStd G 0 ε) (J_bin b (pSimplex y))) x
        = omega_free G b (w_binStd G 0 ε) x ∧
    fderiv ℝ (fun y : Fin n → ℝ => Phi_bin G (w_binStd G 1 ε) (J_bin b (pSimplex y))) x
        = omega_free G b (w_binStd G 1 ε) x :=
  ⟨((M2_1_UniversalBinaryExactPotential G hG _).2.2 n b x).1,
    ((M2_1_UniversalBinaryExactPotential G hG _).2.2 n b x).1⟩

/-! ## Parts B and C — shared framework on the 4-outcome simplex `Δ_3` -/

/-- The four outcome payoffs `R = (0, 1, 2, 3)`. -/
def R4 : Fin 4 → ℝ := ![0, 1, 2, 3]

/-- Free-coordinate embedding of the 4-outcome simplex. -/
def pSimplex3 (x : Fin 3 → ℝ) : Fin 4 → ℝ := ![x 0, x 1, x 2, 1 - x 0 - x 1 - x 2]

theorem R4_zero : R4 0 = 0 := rfl
theorem R4_one : R4 1 = 1 := rfl
theorem R4_two : R4 2 = 2 := rfl
theorem R4_three : R4 3 = 3 := rfl

theorem pSimplex3_zero (x : Fin 3 → ℝ) : pSimplex3 x 0 = x 0 := rfl
theorem pSimplex3_one (x : Fin 3 → ℝ) : pSimplex3 x 1 = x 1 := rfl
theorem pSimplex3_two (x : Fin 3 → ℝ) : pSimplex3 x 2 = x 2 := rfl
theorem pSimplex3_three (x : Fin 3 → ℝ) : pSimplex3 x 3 = 1 - x 0 - x 1 - x 2 := rfl

theorem sum_pSimplex3 (x : Fin 3 → ℝ) : ∑ i : Fin 4, pSimplex3 x i = 1 := by
  simp only [Fin.sum_univ_four, pSimplex3_zero, pSimplex3_one, pSimplex3_two, pSimplex3_three]
  ring

/-- `pSimplex3` is the `n = 3` instance of the general free-coordinate embedding of Part A. -/
theorem pSimplex3_eq_pSimplex (x : Fin 3 → ℝ) : pSimplex3 x = pSimplex x := by
  funext i
  fin_cases i
  · exact (Fin.snoc_castSucc (α := fun _ => ℝ) (1 - ∑ a : Fin 3, x a) x 0).symm
  · exact (Fin.snoc_castSucc (α := fun _ => ℝ) (1 - ∑ a : Fin 3, x a) x 1).symm
  · exact (Fin.snoc_castSucc (α := fun _ => ℝ) (1 - ∑ a : Fin 3, x a) x 2).symm
  · have h : pSimplex x (Fin.last 3) = 1 - ∑ a : Fin 3, x a :=
      Fin.snoc_last (α := fun _ => ℝ) (1 - ∑ a : Fin 3, x a) x
    have h3 : pSimplex3 x (Fin.last 3) = 1 - x 0 - x 1 - x 2 := rfl
    change pSimplex3 x (Fin.last 3) = pSimplex x (Fin.last 3)
    rw [h, h3, Fin.sum_univ_three]
    ring

@[fun_prop]
theorem differentiable_pSimplex3_apply (j : Fin 4) :
    Differentiable ℝ (fun x : Fin 3 → ℝ => pSimplex3 x j) := by
  fin_cases j
  · exact differentiable_apply 0
  · exact differentiable_apply 1
  · exact differentiable_apply 2
  · change Differentiable ℝ (fun x : Fin 3 → ℝ => 1 - x 0 - x 1 - x 2)
    fun_prop

/-- The barycenter of `Δ_3` in free coordinates. -/
def xUnif : Fin 3 → ℝ := fun _ => 1 / 4

theorem xUnif_line_0_0 (t : ℝ) : (xUnif + t • (Pi.single 0 1 : Fin 3 → ℝ)) 0 = 1 / 4 + t := by
  simp [xUnif]
theorem xUnif_line_0_1 (t : ℝ) : (xUnif + t • (Pi.single 0 1 : Fin 3 → ℝ)) 1 = 1 / 4 := by
  simp [xUnif]
theorem xUnif_line_0_2 (t : ℝ) : (xUnif + t • (Pi.single 0 1 : Fin 3 → ℝ)) 2 = 1 / 4 := by
  simp [xUnif]
theorem xUnif_line_1_0 (t : ℝ) : (xUnif + t • (Pi.single 1 1 : Fin 3 → ℝ)) 0 = 1 / 4 := by
  simp [xUnif]
theorem xUnif_line_1_1 (t : ℝ) : (xUnif + t • (Pi.single 1 1 : Fin 3 → ℝ)) 1 = 1 / 4 + t := by
  simp [xUnif]
theorem xUnif_line_1_2 (t : ℝ) : (xUnif + t • (Pi.single 1 1 : Fin 3 → ℝ)) 2 = 1 / 4 := by
  simp [xUnif]
theorem xUnif_line_2_0 (t : ℝ) : (xUnif + t • (Pi.single 2 1 : Fin 3 → ℝ)) 0 = 1 / 4 := by
  simp [xUnif]
theorem xUnif_line_2_1 (t : ℝ) : (xUnif + t • (Pi.single 2 1 : Fin 3 → ℝ)) 1 = 1 / 4 := by
  simp [xUnif]
theorem xUnif_line_2_2 (t : ℝ) : (xUnif + t • (Pi.single 2 1 : Fin 3 → ℝ)) 2 = 1 / 4 + t := by
  simp [xUnif]

/-- The 1-form on `Fin 3 → ℝ` with coefficient vector `c`: `v ↦ ∑ a, c a * v a`. -/
def mkForm (c : Fin 3 → ℝ) : (Fin 3 → ℝ) →L[ℝ] ℝ :=
  ∑ a : Fin 3, c a • ContinuousLinearMap.proj a

theorem mkForm_apply (c v : Fin 3 → ℝ) : mkForm c v = ∑ a : Fin 3, c a * v a := by
  simp [mkForm]

theorem mkForm_apply_single (c : Fin 3 → ℝ) (a : Fin 3) : mkForm c (Pi.single a 1) = c a := by
  rw [mkForm_apply]
  simp [Pi.single_apply]

theorem hasFDerivAt_mkForm {c : (Fin 3 → ℝ) → Fin 3 → ℝ} {x : Fin 3 → ℝ}
    (hc : ∀ a, DifferentiableAt ℝ (fun y => c y a) x) :
    HasFDerivAt (fun y => mkForm (c y))
      (∑ a : Fin 3, (fderiv ℝ (fun y => c y a) x).smulRight
        (ContinuousLinearMap.proj (R := ℝ) (φ := fun _ : Fin 3 => ℝ) a)) x := by
  unfold mkForm
  exact HasFDerivAt.fun_sum fun a _ =>
    HasFDerivAt.smul_const (F := (Fin 3 → ℝ) →L[ℝ] ℝ) (hc a).hasFDerivAt
      (ContinuousLinearMap.proj a)

theorem fderiv_mkForm_apply {c : (Fin 3 → ℝ) → Fin 3 → ℝ} {x : Fin 3 → ℝ}
    (hc : ∀ a, DifferentiableAt ℝ (fun y => c y a) x) (u v : Fin 3 → ℝ) :
    fderiv ℝ (fun y => mkForm (c y)) x u v = ∑ a : Fin 3, fderiv ℝ (fun y => c y a) x u * v a := by
  rw [(hasFDerivAt_mkForm hc).fderiv]
  simp

/-- Standard curl (antisymmetrised derivative) of a 1-form in coordinates `a`, `b`. -/
def curl3 (ω : (Fin 3 → ℝ) → (Fin 3 → ℝ) →L[ℝ] ℝ) (x : Fin 3 → ℝ) (a b : Fin 3) : ℝ :=
  fderiv ℝ ω x (Pi.single a 1) (Pi.single b 1) - fderiv ℝ ω x (Pi.single b 1) (Pi.single a 1)

/-- Frobenius 3-form coefficient `ω ∧ dω` (in the basis `dx₀ ∧ dx₁ ∧ dx₂`). -/
def frob3 (ω : (Fin 3 → ℝ) → (Fin 3 → ℝ) →L[ℝ] ℝ) (x : Fin 3 → ℝ) : ℝ :=
  ω x (Pi.single 0 1) * curl3 ω x 1 2 + ω x (Pi.single 1 1) * curl3 ω x 2 0
    + ω x (Pi.single 2 1) * curl3 ω x 0 1

theorem curl3_mkForm {c : (Fin 3 → ℝ) → Fin 3 → ℝ} {x : Fin 3 → ℝ}
    (hc : ∀ a, DifferentiableAt ℝ (fun y => c y a) x) (a b : Fin 3) :
    curl3 (fun y => mkForm (c y)) x a b
      = fderiv ℝ (fun y => c y b) x (Pi.single a 1)
        - fderiv ℝ (fun y => c y a) x (Pi.single b 1) := by
  unfold curl3
  rw [fderiv_mkForm_apply hc, fderiv_mkForm_apply hc]
  simp [Pi.single_apply]

/-- A coordinate derivative can be read off from the restriction to a coordinate line. -/
theorem fderiv_single_eq_of_line {f : (Fin 3 → ℝ) → ℝ} {x : Fin 3 → ℝ}
    (hf : DifferentiableAt ℝ f x) (e : Fin 3) {c0 c1 c2 c3 : ℝ}
    (h : ∀ t : ℝ, f (x + t • Pi.single e 1) = c0 + c1 * t + c2 * t ^ 2 + c3 * t ^ 3) :
    fderiv ℝ f x (Pi.single e 1) = c1 := by
  have hline : HasDerivAt (fun t : ℝ => x + t • (Pi.single e 1 : Fin 3 → ℝ)) (Pi.single e 1) 0 := by
    have h0 := ((hasDerivAt_id (0 : ℝ)).smul_const (Pi.single e 1 : Fin 3 → ℝ)).const_add x
    simpa using h0
  have h1 : HasDerivAt (fun t : ℝ => f (x + t • Pi.single e 1))
      (fderiv ℝ f x (Pi.single e 1)) 0 :=
    HasFDerivAt.comp_hasDerivAt_of_eq (l := f) (f := fun t : ℝ => x + t • Pi.single e 1) 0
      hf.hasFDerivAt hline (by simp)
  have h2 : HasDerivAt (fun t : ℝ => c0 + c1 * t + c2 * t ^ 2 + c3 * t ^ 3) c1 0 := by
    have h3 := (((hasDerivAt_id (0 : ℝ)).const_mul c1).const_add c0).add
      (((hasDerivAt_pow 2 (0 : ℝ)).const_mul c2).add ((hasDerivAt_pow 3 (0 : ℝ)).const_mul c3))
    have h4 : (fun t : ℝ => c0 + c1 * t + c2 * t ^ 2 + c3 * t ^ 3)
        = ((fun t : ℝ => c0 + c1 * id t) + ((fun t : ℝ => c2 * t ^ 2) + fun t : ℝ => c3 * t ^ 3)) := by
      funext t
      simp only [Pi.add_apply, id]
      ring
    rw [h4]
    convert h3 using 1
    simp
  have h5 : (fun t : ℝ => f (x + t • Pi.single e 1))
      = fun t : ℝ => c0 + c1 * t + c2 * t ^ 2 + c3 * t ^ 3 := funext h
  rw [h5] at h1
  exact h1.unique h2

/-- **Frobenius obstruction.** If `μ • ω` is locally the derivative of a function `U`
(`μ` differentiable at `x₀`, `μ x₀ ≠ 0`, `ω` differentiable at `x₀`), then `ω ∧ dω = 0` at `x₀`. -/
theorem frob3_eq_zero_of_integrating_factor
    {ω : (Fin 3 → ℝ) → (Fin 3 → ℝ) →L[ℝ] ℝ} {x₀ : Fin 3 → ℝ} (hω : DifferentiableAt ℝ ω x₀)
    {U μ : (Fin 3 → ℝ) → ℝ} (hμ : DifferentiableAt ℝ μ x₀) (hμ0 : μ x₀ ≠ 0)
    (hU : ∀ᶠ x in 𝓝 x₀, HasFDerivAt U (μ x • ω x) x) : frob3 ω x₀ = 0 := by
  have hη : HasFDerivAt (fun x => μ x • ω x)
      (μ x₀ • fderiv ℝ ω x₀ + (fderiv ℝ μ x₀).smulRight (ω x₀)) x₀ :=
    hμ.hasFDerivAt.smul hω.hasFDerivAt
  have hsymm := second_derivative_symmetric_of_eventually hU hη
  have key : ∀ u v : Fin 3 → ℝ,
      μ x₀ * (fderiv ℝ ω x₀ u v - fderiv ℝ ω x₀ v u)
        = fderiv ℝ μ x₀ v * ω x₀ u - fderiv ℝ μ x₀ u * ω x₀ v := by
    intro u v
    have h := hsymm u v
    simp only [_root_.add_apply, _root_.smul_apply, ContinuousLinearMap.smulRight_apply,
      smul_eq_mul] at h
    linarith
  have h12 := key (Pi.single 1 1) (Pi.single 2 1)
  have h20 := key (Pi.single 2 1) (Pi.single 0 1)
  have h01 := key (Pi.single 0 1) (Pi.single 1 1)
  have hz : μ x₀ * frob3 ω x₀ = 0 := by
    unfold frob3 curl3
    linear_combination ω x₀ (Pi.single 0 1) * h12 + ω x₀ (Pi.single 1 1) * h20
      + ω x₀ (Pi.single 2 1) * h01
  exact (mul_eq_zero.1 hz).resolve_left hμ0

/-- No local potential and no local integrating factor at a point where `ω ∧ dω ≠ 0`. -/
theorem no_potential_or_integrating_factor_of_frob3_ne_zero
    {ω : (Fin 3 → ℝ) → (Fin 3 → ℝ) →L[ℝ] ℝ} {x₀ : Fin 3 → ℝ} (hω : DifferentiableAt ℝ ω x₀)
    (hfrob : frob3 ω x₀ ≠ 0) :
    (¬ ∃ U : (Fin 3 → ℝ) → ℝ, ContDiffAt ℝ 2 U x₀ ∧ ∀ᶠ x in 𝓝 x₀, fderiv ℝ U x = ω x) ∧
    (¬ ∃ U μ : (Fin 3 → ℝ) → ℝ, ContDiffAt ℝ 2 U x₀ ∧ ContDiffAt ℝ 1 μ x₀ ∧ μ x₀ ≠ 0 ∧
        ∀ᶠ x in 𝓝 x₀, fderiv ℝ U x = μ x • ω x) := by
  have main : ∀ U μ : (Fin 3 → ℝ) → ℝ, ContDiffAt ℝ 2 U x₀ → DifferentiableAt ℝ μ x₀ →
      μ x₀ ≠ 0 → (∀ᶠ x in 𝓝 x₀, fderiv ℝ U x = μ x • ω x) → False := by
    intro U μ hU hμ hμ0 hEq
    have hd : ∀ᶠ x in 𝓝 x₀, DifferentiableAt ℝ U x :=
      (hU.eventually (by simp)).mono fun x hx => hx.differentiableAt (by norm_num)
    have hF : ∀ᶠ x in 𝓝 x₀, HasFDerivAt U (μ x • ω x) x := by
      filter_upwards [hd, hEq] with x hx hxe
      rw [← hxe]
      exact hx.hasFDerivAt
    exact hfrob (frob3_eq_zero_of_integrating_factor hω hμ hμ0 hF)
  refine ⟨?_, ?_⟩
  · rintro ⟨U, hU, hEq⟩
    refine main U (fun _ => 1) hU (differentiableAt_const _) one_ne_zero ?_
    filter_upwards [hEq] with x hx
    rw [hx, one_smul]
  · rintro ⟨U, μ, hU, hμ, hμ0, hEq⟩
    exact main U μ hU (hμ.differentiableAt (by norm_num)) hμ0 hEq

/-! ### Exact square-root identities used below -/

theorem sq2 : Real.sqrt 2 ^ 2 = 2 := Real.sq_sqrt (by norm_num)
theorem sq3 : Real.sqrt 3 ^ 2 = 3 := Real.sq_sqrt (by norm_num)
theorem sq6 : Real.sqrt 6 ^ 2 = 6 := Real.sq_sqrt (by norm_num)
theorem sq15 : Real.sqrt 15 ^ 2 = 15 := Real.sq_sqrt (by norm_num)
theorem sq21 : Real.sqrt 21 ^ 2 = 21 := Real.sq_sqrt (by norm_num)
theorem sq33 : Real.sqrt 33 ^ 2 = 33 := Real.sq_sqrt (by norm_num)
theorem sq57 : Real.sqrt 57 ^ 2 = 57 := Real.sq_sqrt (by norm_num)

theorem sqrt3_mul_sqrt21 : Real.sqrt 3 * Real.sqrt 21 = 3 * Real.sqrt 7 := by
  have h : (21 : ℝ) = 3 * 7 := by norm_num
  rw [h, Real.sqrt_mul (by norm_num : (0 : ℝ) ≤ 3), ← mul_assoc, Real.mul_self_sqrt (by norm_num)]

/-! ## Part B — `G = 3` Bessel sample-std weights -/

/-- Bessel-corrected (`1/(3-1)`) sample standard deviation of three values. -/
def besselStd3 (r0 r1 r2 : ℝ) : ℝ :=
  let m := (r0 + r1 + r2) / 3
  Real.sqrt (((r0 - m) ^ 2 + (r1 - m) ^ 2 + (r2 - m) ^ 2) / 2)

/-- Sample-std-normalised centred weight of the first of three values. -/
def A_bessel3 (r0 r1 r2 : ℝ) : ℝ :=
  if besselStd3 r0 r1 r2 = 0 then 0 else (r0 - (r0 + r1 + r2) / 3) / besselStd3 r0 r1 r2

theorem A_bessel3_of_pos {r0 r1 r2 c a : ℝ} (hc : 0 < c)
    (h : 2 * c ^ 2 = (r0 - (r0 + r1 + r2) / 3) ^ 2 + (r1 - (r0 + r1 + r2) / 3) ^ 2
      + (r2 - (r0 + r1 + r2) / 3) ^ 2)
    (ha : a * c = r0 - (r0 + r1 + r2) / 3) : A_bessel3 r0 r1 r2 = a := by
  have hs : besselStd3 r0 r1 r2 = c := by
    unfold besselStd3
    simp only
    rw [← h, mul_div_cancel_left₀ _ (two_ne_zero), Real.sqrt_sq hc.le]
  unfold A_bessel3
  rw [hs]
  split_ifs with h0
  · exact absurd h0 hc.ne'
  · rw [← ha, mul_div_cancel_right₀ _ hc.ne']

theorem A_bessel3_const (r : ℝ) : A_bessel3 r r r = 0 := by
  have hs : besselStd3 r r r = 0 := by
    unfold besselStd3
    simp only
    have h : ((r - (r + r + r) / 3) ^ 2 + (r - (r + r + r) / 3) ^ 2 + (r - (r + r + r) / 3) ^ 2) / 2
        = 0 := by ring
    rw [h, Real.sqrt_zero]
  simp [A_bessel3, hs]

/-- Expected weight of outcome `i` under two i.i.d. peer draws from `pSimplex3 x`. -/
def μ3 (x : Fin 3 → ℝ) (i : Fin 4) : ℝ :=
  ∑ j : Fin 4, ∑ k : Fin 4, pSimplex3 x j * pSimplex3 x k * A_bessel3 (R4 i) (R4 j) (R4 k)

/-- Components of the induced simplex 1-form in free coordinates. -/
def ω3_comp (x : Fin 3 → ℝ) (a : Fin 3) : ℝ := μ3 x a.castSucc - μ3 x 3

/-- The `G = 3` Bessel 1-form: `ω3 x v = ∑ a, ω3_comp x a * v a`. -/
def ω3 (x : Fin 3 → ℝ) : (Fin 3 → ℝ) →L[ℝ] ℝ := mkForm (ω3_comp x)

theorem ω3_apply (x v : Fin 3 → ℝ) : ω3 x v = ∑ a : Fin 3, ω3_comp x a * v a := mkForm_apply _ _

theorem ω3_comp_0 (x : Fin 3 → ℝ) : ω3_comp x 0 = μ3 x 0 - μ3 x 3 := rfl
theorem ω3_comp_1 (x : Fin 3 → ℝ) : ω3_comp x 1 = μ3 x 1 - μ3 x 3 := rfl
theorem ω3_comp_2 (x : Fin 3 → ℝ) : ω3_comp x 2 = μ3 x 2 - μ3 x 3 := rfl

theorem differentiable_ω3_comp (a : Fin 3) : Differentiable ℝ (fun x => ω3_comp x a) := by
  unfold ω3_comp μ3
  fun_prop

theorem differentiable_ω3 : Differentiable ℝ ω3 := fun _ =>
  (hasFDerivAt_mkForm (c := ω3_comp) fun a => (differentiable_ω3_comp a).differentiableAt
    ).differentiableAt

theorem curl3_ω3 (x : Fin 3 → ℝ) (a b : Fin 3) :
    curl3 ω3 x a b = fderiv ℝ (fun y => ω3_comp y b) x (Pi.single a 1)
      - fderiv ℝ (fun y => ω3_comp y a) x (Pi.single b 1) :=
  curl3_mkForm (c := ω3_comp) (fun a => (differentiable_ω3_comp a).differentiableAt) a b

theorem ω3_apply_single (x : Fin 3 → ℝ) (a : Fin 3) : ω3 x (Pi.single a 1) = ω3_comp x a :=
  mkForm_apply_single _ _

/-! #### Exact value table of `A_bessel3` on `R = (0, 1, 2, 3)` (64 entries) -/

theorem A3_0_0_0 : A_bessel3 0 0 0 = 0 := A_bessel3_const _
theorem A3_0_0_1 : A_bessel3 0 0 1 = (-(1/3)) * Real.sqrt 3 :=
  A_bessel3_of_pos (c := (1/3) * Real.sqrt 3) (by positivity)
    (by linear_combination (2/9) * sq3) (by linear_combination (-(1/9)) * sq3)
theorem A3_0_0_2 : A_bessel3 0 0 2 = (-(1/3)) * Real.sqrt 3 :=
  A_bessel3_of_pos (c := (2/3) * Real.sqrt 3) (by positivity)
    (by linear_combination (8/9) * sq3) (by linear_combination (-(2/9)) * sq3)
theorem A3_0_0_3 : A_bessel3 0 0 3 = (-(1/3)) * Real.sqrt 3 :=
  A_bessel3_of_pos (c := 1 * Real.sqrt 3) (by positivity)
    (by linear_combination 2 * sq3) (by linear_combination (-(1/3)) * sq3)
theorem A3_0_1_0 : A_bessel3 0 1 0 = (-(1/3)) * Real.sqrt 3 :=
  A_bessel3_of_pos (c := (1/3) * Real.sqrt 3) (by positivity)
    (by linear_combination (2/9) * sq3) (by linear_combination (-(1/9)) * sq3)
theorem A3_0_1_1 : A_bessel3 0 1 1 = (-(2/3)) * Real.sqrt 3 :=
  A_bessel3_of_pos (c := (1/3) * Real.sqrt 3) (by positivity)
    (by linear_combination (2/9) * sq3) (by linear_combination (-(2/9)) * sq3)
theorem A3_0_1_2 : A_bessel3 0 1 2 = (-1) :=
  A_bessel3_of_pos (c := 1) (by norm_num) (by norm_num) (by norm_num)
theorem A3_0_1_3 : A_bessel3 0 1 3 = (-(4/21)) * Real.sqrt 21 :=
  A_bessel3_of_pos (c := (1/3) * Real.sqrt 21) (by positivity)
    (by linear_combination (2/9) * sq21) (by linear_combination (-(4/63)) * sq21)
theorem A3_0_2_0 : A_bessel3 0 2 0 = (-(1/3)) * Real.sqrt 3 :=
  A_bessel3_of_pos (c := (2/3) * Real.sqrt 3) (by positivity)
    (by linear_combination (8/9) * sq3) (by linear_combination (-(2/9)) * sq3)
theorem A3_0_2_1 : A_bessel3 0 2 1 = (-1) :=
  A_bessel3_of_pos (c := 1) (by norm_num) (by norm_num) (by norm_num)
theorem A3_0_2_2 : A_bessel3 0 2 2 = (-(2/3)) * Real.sqrt 3 :=
  A_bessel3_of_pos (c := (2/3) * Real.sqrt 3) (by positivity)
    (by linear_combination (8/9) * sq3) (by linear_combination (-(4/9)) * sq3)
theorem A3_0_2_3 : A_bessel3 0 2 3 = (-(5/21)) * Real.sqrt 21 :=
  A_bessel3_of_pos (c := (1/3) * Real.sqrt 21) (by positivity)
    (by linear_combination (2/9) * sq21) (by linear_combination (-(5/63)) * sq21)
theorem A3_0_3_0 : A_bessel3 0 3 0 = (-(1/3)) * Real.sqrt 3 :=
  A_bessel3_of_pos (c := 1 * Real.sqrt 3) (by positivity)
    (by linear_combination 2 * sq3) (by linear_combination (-(1/3)) * sq3)
theorem A3_0_3_1 : A_bessel3 0 3 1 = (-(4/21)) * Real.sqrt 21 :=
  A_bessel3_of_pos (c := (1/3) * Real.sqrt 21) (by positivity)
    (by linear_combination (2/9) * sq21) (by linear_combination (-(4/63)) * sq21)
theorem A3_0_3_2 : A_bessel3 0 3 2 = (-(5/21)) * Real.sqrt 21 :=
  A_bessel3_of_pos (c := (1/3) * Real.sqrt 21) (by positivity)
    (by linear_combination (2/9) * sq21) (by linear_combination (-(5/63)) * sq21)
theorem A3_0_3_3 : A_bessel3 0 3 3 = (-(2/3)) * Real.sqrt 3 :=
  A_bessel3_of_pos (c := 1 * Real.sqrt 3) (by positivity)
    (by linear_combination 2 * sq3) (by linear_combination (-(2/3)) * sq3)
theorem A3_1_0_0 : A_bessel3 1 0 0 = (2/3) * Real.sqrt 3 :=
  A_bessel3_of_pos (c := (1/3) * Real.sqrt 3) (by positivity)
    (by linear_combination (2/9) * sq3) (by linear_combination (2/9) * sq3)
theorem A3_1_0_1 : A_bessel3 1 0 1 = (1/3) * Real.sqrt 3 :=
  A_bessel3_of_pos (c := (1/3) * Real.sqrt 3) (by positivity)
    (by linear_combination (2/9) * sq3) (by linear_combination (1/9) * sq3)
theorem A3_1_0_2 : A_bessel3 1 0 2 = 0 :=
  A_bessel3_of_pos (c := 1) (by norm_num) (by norm_num) (by norm_num)
theorem A3_1_0_3 : A_bessel3 1 0 3 = (-(1/21)) * Real.sqrt 21 :=
  A_bessel3_of_pos (c := (1/3) * Real.sqrt 21) (by positivity)
    (by linear_combination (2/9) * sq21) (by linear_combination (-(1/63)) * sq21)
theorem A3_1_1_0 : A_bessel3 1 1 0 = (1/3) * Real.sqrt 3 :=
  A_bessel3_of_pos (c := (1/3) * Real.sqrt 3) (by positivity)
    (by linear_combination (2/9) * sq3) (by linear_combination (1/9) * sq3)
theorem A3_1_1_1 : A_bessel3 1 1 1 = 0 := A_bessel3_const _
theorem A3_1_1_2 : A_bessel3 1 1 2 = (-(1/3)) * Real.sqrt 3 :=
  A_bessel3_of_pos (c := (1/3) * Real.sqrt 3) (by positivity)
    (by linear_combination (2/9) * sq3) (by linear_combination (-(1/9)) * sq3)
theorem A3_1_1_3 : A_bessel3 1 1 3 = (-(1/3)) * Real.sqrt 3 :=
  A_bessel3_of_pos (c := (2/3) * Real.sqrt 3) (by positivity)
    (by linear_combination (8/9) * sq3) (by linear_combination (-(2/9)) * sq3)
theorem A3_1_2_0 : A_bessel3 1 2 0 = 0 :=
  A_bessel3_of_pos (c := 1) (by norm_num) (by norm_num) (by norm_num)
theorem A3_1_2_1 : A_bessel3 1 2 1 = (-(1/3)) * Real.sqrt 3 :=
  A_bessel3_of_pos (c := (1/3) * Real.sqrt 3) (by positivity)
    (by linear_combination (2/9) * sq3) (by linear_combination (-(1/9)) * sq3)
theorem A3_1_2_2 : A_bessel3 1 2 2 = (-(2/3)) * Real.sqrt 3 :=
  A_bessel3_of_pos (c := (1/3) * Real.sqrt 3) (by positivity)
    (by linear_combination (2/9) * sq3) (by linear_combination (-(2/9)) * sq3)
theorem A3_1_2_3 : A_bessel3 1 2 3 = (-1) :=
  A_bessel3_of_pos (c := 1) (by norm_num) (by norm_num) (by norm_num)
theorem A3_1_3_0 : A_bessel3 1 3 0 = (-(1/21)) * Real.sqrt 21 :=
  A_bessel3_of_pos (c := (1/3) * Real.sqrt 21) (by positivity)
    (by linear_combination (2/9) * sq21) (by linear_combination (-(1/63)) * sq21)
theorem A3_1_3_1 : A_bessel3 1 3 1 = (-(1/3)) * Real.sqrt 3 :=
  A_bessel3_of_pos (c := (2/3) * Real.sqrt 3) (by positivity)
    (by linear_combination (8/9) * sq3) (by linear_combination (-(2/9)) * sq3)
theorem A3_1_3_2 : A_bessel3 1 3 2 = (-1) :=
  A_bessel3_of_pos (c := 1) (by norm_num) (by norm_num) (by norm_num)
theorem A3_1_3_3 : A_bessel3 1 3 3 = (-(2/3)) * Real.sqrt 3 :=
  A_bessel3_of_pos (c := (2/3) * Real.sqrt 3) (by positivity)
    (by linear_combination (8/9) * sq3) (by linear_combination (-(4/9)) * sq3)
theorem A3_2_0_0 : A_bessel3 2 0 0 = (2/3) * Real.sqrt 3 :=
  A_bessel3_of_pos (c := (2/3) * Real.sqrt 3) (by positivity)
    (by linear_combination (8/9) * sq3) (by linear_combination (4/9) * sq3)
theorem A3_2_0_1 : A_bessel3 2 0 1 = 1 :=
  A_bessel3_of_pos (c := 1) (by norm_num) (by norm_num) (by norm_num)
theorem A3_2_0_2 : A_bessel3 2 0 2 = (1/3) * Real.sqrt 3 :=
  A_bessel3_of_pos (c := (2/3) * Real.sqrt 3) (by positivity)
    (by linear_combination (8/9) * sq3) (by linear_combination (2/9) * sq3)
theorem A3_2_0_3 : A_bessel3 2 0 3 = (1/21) * Real.sqrt 21 :=
  A_bessel3_of_pos (c := (1/3) * Real.sqrt 21) (by positivity)
    (by linear_combination (2/9) * sq21) (by linear_combination (1/63) * sq21)
theorem A3_2_1_0 : A_bessel3 2 1 0 = 1 :=
  A_bessel3_of_pos (c := 1) (by norm_num) (by norm_num) (by norm_num)
theorem A3_2_1_1 : A_bessel3 2 1 1 = (2/3) * Real.sqrt 3 :=
  A_bessel3_of_pos (c := (1/3) * Real.sqrt 3) (by positivity)
    (by linear_combination (2/9) * sq3) (by linear_combination (2/9) * sq3)
theorem A3_2_1_2 : A_bessel3 2 1 2 = (1/3) * Real.sqrt 3 :=
  A_bessel3_of_pos (c := (1/3) * Real.sqrt 3) (by positivity)
    (by linear_combination (2/9) * sq3) (by linear_combination (1/9) * sq3)
theorem A3_2_1_3 : A_bessel3 2 1 3 = 0 :=
  A_bessel3_of_pos (c := 1) (by norm_num) (by norm_num) (by norm_num)
theorem A3_2_2_0 : A_bessel3 2 2 0 = (1/3) * Real.sqrt 3 :=
  A_bessel3_of_pos (c := (2/3) * Real.sqrt 3) (by positivity)
    (by linear_combination (8/9) * sq3) (by linear_combination (2/9) * sq3)
theorem A3_2_2_1 : A_bessel3 2 2 1 = (1/3) * Real.sqrt 3 :=
  A_bessel3_of_pos (c := (1/3) * Real.sqrt 3) (by positivity)
    (by linear_combination (2/9) * sq3) (by linear_combination (1/9) * sq3)
theorem A3_2_2_2 : A_bessel3 2 2 2 = 0 := A_bessel3_const _
theorem A3_2_2_3 : A_bessel3 2 2 3 = (-(1/3)) * Real.sqrt 3 :=
  A_bessel3_of_pos (c := (1/3) * Real.sqrt 3) (by positivity)
    (by linear_combination (2/9) * sq3) (by linear_combination (-(1/9)) * sq3)
theorem A3_2_3_0 : A_bessel3 2 3 0 = (1/21) * Real.sqrt 21 :=
  A_bessel3_of_pos (c := (1/3) * Real.sqrt 21) (by positivity)
    (by linear_combination (2/9) * sq21) (by linear_combination (1/63) * sq21)
theorem A3_2_3_1 : A_bessel3 2 3 1 = 0 :=
  A_bessel3_of_pos (c := 1) (by norm_num) (by norm_num) (by norm_num)
theorem A3_2_3_2 : A_bessel3 2 3 2 = (-(1/3)) * Real.sqrt 3 :=
  A_bessel3_of_pos (c := (1/3) * Real.sqrt 3) (by positivity)
    (by linear_combination (2/9) * sq3) (by linear_combination (-(1/9)) * sq3)
theorem A3_2_3_3 : A_bessel3 2 3 3 = (-(2/3)) * Real.sqrt 3 :=
  A_bessel3_of_pos (c := (1/3) * Real.sqrt 3) (by positivity)
    (by linear_combination (2/9) * sq3) (by linear_combination (-(2/9)) * sq3)
theorem A3_3_0_0 : A_bessel3 3 0 0 = (2/3) * Real.sqrt 3 :=
  A_bessel3_of_pos (c := 1 * Real.sqrt 3) (by positivity)
    (by linear_combination 2 * sq3) (by linear_combination (2/3) * sq3)
theorem A3_3_0_1 : A_bessel3 3 0 1 = (5/21) * Real.sqrt 21 :=
  A_bessel3_of_pos (c := (1/3) * Real.sqrt 21) (by positivity)
    (by linear_combination (2/9) * sq21) (by linear_combination (5/63) * sq21)
theorem A3_3_0_2 : A_bessel3 3 0 2 = (4/21) * Real.sqrt 21 :=
  A_bessel3_of_pos (c := (1/3) * Real.sqrt 21) (by positivity)
    (by linear_combination (2/9) * sq21) (by linear_combination (4/63) * sq21)
theorem A3_3_0_3 : A_bessel3 3 0 3 = (1/3) * Real.sqrt 3 :=
  A_bessel3_of_pos (c := 1 * Real.sqrt 3) (by positivity)
    (by linear_combination 2 * sq3) (by linear_combination (1/3) * sq3)
theorem A3_3_1_0 : A_bessel3 3 1 0 = (5/21) * Real.sqrt 21 :=
  A_bessel3_of_pos (c := (1/3) * Real.sqrt 21) (by positivity)
    (by linear_combination (2/9) * sq21) (by linear_combination (5/63) * sq21)
theorem A3_3_1_1 : A_bessel3 3 1 1 = (2/3) * Real.sqrt 3 :=
  A_bessel3_of_pos (c := (2/3) * Real.sqrt 3) (by positivity)
    (by linear_combination (8/9) * sq3) (by linear_combination (4/9) * sq3)
theorem A3_3_1_2 : A_bessel3 3 1 2 = 1 :=
  A_bessel3_of_pos (c := 1) (by norm_num) (by norm_num) (by norm_num)
theorem A3_3_1_3 : A_bessel3 3 1 3 = (1/3) * Real.sqrt 3 :=
  A_bessel3_of_pos (c := (2/3) * Real.sqrt 3) (by positivity)
    (by linear_combination (8/9) * sq3) (by linear_combination (2/9) * sq3)
theorem A3_3_2_0 : A_bessel3 3 2 0 = (4/21) * Real.sqrt 21 :=
  A_bessel3_of_pos (c := (1/3) * Real.sqrt 21) (by positivity)
    (by linear_combination (2/9) * sq21) (by linear_combination (4/63) * sq21)
theorem A3_3_2_1 : A_bessel3 3 2 1 = 1 :=
  A_bessel3_of_pos (c := 1) (by norm_num) (by norm_num) (by norm_num)
theorem A3_3_2_2 : A_bessel3 3 2 2 = (2/3) * Real.sqrt 3 :=
  A_bessel3_of_pos (c := (1/3) * Real.sqrt 3) (by positivity)
    (by linear_combination (2/9) * sq3) (by linear_combination (2/9) * sq3)
theorem A3_3_2_3 : A_bessel3 3 2 3 = (1/3) * Real.sqrt 3 :=
  A_bessel3_of_pos (c := (1/3) * Real.sqrt 3) (by positivity)
    (by linear_combination (2/9) * sq3) (by linear_combination (1/9) * sq3)
theorem A3_3_3_0 : A_bessel3 3 3 0 = (1/3) * Real.sqrt 3 :=
  A_bessel3_of_pos (c := 1 * Real.sqrt 3) (by positivity)
    (by linear_combination 2 * sq3) (by linear_combination (1/3) * sq3)
theorem A3_3_3_1 : A_bessel3 3 3 1 = (1/3) * Real.sqrt 3 :=
  A_bessel3_of_pos (c := (2/3) * Real.sqrt 3) (by positivity)
    (by linear_combination (8/9) * sq3) (by linear_combination (2/9) * sq3)
theorem A3_3_3_2 : A_bessel3 3 3 2 = (1/3) * Real.sqrt 3 :=
  A_bessel3_of_pos (c := (1/3) * Real.sqrt 3) (by positivity)
    (by linear_combination (2/9) * sq3) (by linear_combination (1/9) * sq3)
theorem A3_3_3_3 : A_bessel3 3 3 3 = 0 := A_bessel3_const _

/-- Closed form of `μ3 · 0` as a polynomial in the four outcome probabilities. -/
def Q3_0 (p0 p1 p2 p3 : ℝ) : ℝ :=
    ((-(2/3)) * Real.sqrt 3) * p0 * p1
    + ((-(2/3)) * Real.sqrt 3) * p0 * p2
    + ((-(2/3)) * Real.sqrt 3) * p0 * p3
    + ((-(2/3)) * Real.sqrt 3) * p1 ^ 2
    + ((-2)) * p1 * p2
    + ((-(8/21)) * Real.sqrt 21) * p1 * p3
    + ((-(2/3)) * Real.sqrt 3) * p2 ^ 2
    + ((-(10/21)) * Real.sqrt 21) * p2 * p3
    + ((-(2/3)) * Real.sqrt 3) * p3 ^ 2

/-- Closed form of `μ3 · 1` as a polynomial in the four outcome probabilities. -/
def Q3_1 (p0 p1 p2 p3 : ℝ) : ℝ :=
    ((2/3) * Real.sqrt 3) * p0 ^ 2
    + ((2/3) * Real.sqrt 3) * p0 * p1
    + ((-(2/21)) * Real.sqrt 21) * p0 * p3
    + ((-(2/3)) * Real.sqrt 3) * p1 * p2
    + ((-(2/3)) * Real.sqrt 3) * p1 * p3
    + ((-(2/3)) * Real.sqrt 3) * p2 ^ 2
    + ((-2)) * p2 * p3
    + ((-(2/3)) * Real.sqrt 3) * p3 ^ 2

/-- Closed form of `μ3 · 2` as a polynomial in the four outcome probabilities. -/
def Q3_2 (p0 p1 p2 p3 : ℝ) : ℝ :=
    ((2/3) * Real.sqrt 3) * p0 ^ 2
    + (2) * p0 * p1
    + ((2/3) * Real.sqrt 3) * p0 * p2
    + ((2/21) * Real.sqrt 21) * p0 * p3
    + ((2/3) * Real.sqrt 3) * p1 ^ 2
    + ((2/3) * Real.sqrt 3) * p1 * p2
    + ((-(2/3)) * Real.sqrt 3) * p2 * p3
    + ((-(2/3)) * Real.sqrt 3) * p3 ^ 2

/-- Closed form of `μ3 · 3` as a polynomial in the four outcome probabilities. -/
def Q3_3 (p0 p1 p2 p3 : ℝ) : ℝ :=
    ((2/3) * Real.sqrt 3) * p0 ^ 2
    + ((10/21) * Real.sqrt 21) * p0 * p1
    + ((8/21) * Real.sqrt 21) * p0 * p2
    + ((2/3) * Real.sqrt 3) * p0 * p3
    + ((2/3) * Real.sqrt 3) * p1 ^ 2
    + (2) * p1 * p2
    + ((2/3) * Real.sqrt 3) * p1 * p3
    + ((2/3) * Real.sqrt 3) * p2 ^ 2
    + ((2/3) * Real.sqrt 3) * p2 * p3

theorem μ3_eq_0 (x : Fin 3 → ℝ) :
    μ3 x 0 = Q3_0 (x 0) (x 1) (x 2) (1 - x 0 - x 1 - x 2) := by
  simp only [μ3, Q3_0, Fin.sum_univ_four, pSimplex3_zero, pSimplex3_one, pSimplex3_two,
    pSimplex3_three, R4_zero, R4_one, R4_two, R4_three,
    A3_0_0_0, A3_0_0_1, A3_0_0_2, A3_0_0_3, A3_0_1_0, A3_0_1_1, A3_0_1_2, A3_0_1_3, A3_0_2_0,
    A3_0_2_1, A3_0_2_2, A3_0_2_3, A3_0_3_0, A3_0_3_1, A3_0_3_2, A3_0_3_3]
  ring

theorem μ3_eq_1 (x : Fin 3 → ℝ) :
    μ3 x 1 = Q3_1 (x 0) (x 1) (x 2) (1 - x 0 - x 1 - x 2) := by
  simp only [μ3, Q3_1, Fin.sum_univ_four, pSimplex3_zero, pSimplex3_one, pSimplex3_two,
    pSimplex3_three, R4_zero, R4_one, R4_two, R4_three,
    A3_1_0_0, A3_1_0_1, A3_1_0_2, A3_1_0_3, A3_1_1_0, A3_1_1_1, A3_1_1_2, A3_1_1_3, A3_1_2_0,
    A3_1_2_1, A3_1_2_2, A3_1_2_3, A3_1_3_0, A3_1_3_1, A3_1_3_2, A3_1_3_3]
  ring

theorem μ3_eq_2 (x : Fin 3 → ℝ) :
    μ3 x 2 = Q3_2 (x 0) (x 1) (x 2) (1 - x 0 - x 1 - x 2) := by
  simp only [μ3, Q3_2, Fin.sum_univ_four, pSimplex3_zero, pSimplex3_one, pSimplex3_two,
    pSimplex3_three, R4_zero, R4_one, R4_two, R4_three,
    A3_2_0_0, A3_2_0_1, A3_2_0_2, A3_2_0_3, A3_2_1_0, A3_2_1_1, A3_2_1_2, A3_2_1_3, A3_2_2_0,
    A3_2_2_1, A3_2_2_2, A3_2_2_3, A3_2_3_0, A3_2_3_1, A3_2_3_2, A3_2_3_3]
  ring

theorem μ3_eq_3 (x : Fin 3 → ℝ) :
    μ3 x 3 = Q3_3 (x 0) (x 1) (x 2) (1 - x 0 - x 1 - x 2) := by
  simp only [μ3, Q3_3, Fin.sum_univ_four, pSimplex3_zero, pSimplex3_one, pSimplex3_two,
    pSimplex3_three, R4_zero, R4_one, R4_two, R4_three,
    A3_3_0_0, A3_3_0_1, A3_3_0_2, A3_3_0_3, A3_3_1_0, A3_3_1_1, A3_3_1_2, A3_3_1_3, A3_3_2_0,
    A3_3_2_1, A3_3_2_2, A3_3_2_3, A3_3_3_0, A3_3_3_1, A3_3_3_2, A3_3_3_3]
  ring

theorem ω3_line_0_0 (t : ℝ) :
    ω3_comp (xUnif + t • Pi.single 0 1) 0
      = ((-(1/4)) + (-(1/2)) * Real.sqrt 3 + (-(3/28)) * Real.sqrt 21) + (0) * t
        + (0) * t ^ 2 + (0) * t ^ 3 := by
  rw [ω3_comp_0, μ3_eq_0, μ3_eq_3]
  simp only [xUnif_line_0_0, xUnif_line_0_1, xUnif_line_0_2, Q3_0, Q3_3]
  ring

theorem ω3_line_0_1 (t : ℝ) :
    ω3_comp (xUnif + t • Pi.single 1 1) 0
      = ((-(1/4)) + (-(1/2)) * Real.sqrt 3 + (-(3/28)) * Real.sqrt 21) + ((-1)) * t
        + ((-(4/3)) * Real.sqrt 3 + (8/21) * Real.sqrt 21) * t ^ 2 + (0) * t ^ 3 := by
  rw [ω3_comp_0, μ3_eq_0, μ3_eq_3]
  simp only [xUnif_line_1_0, xUnif_line_1_1, xUnif_line_1_2, Q3_0, Q3_3]
  ring

theorem ω3_line_0_2 (t : ℝ) :
    ω3_comp (xUnif + t • Pi.single 2 1) 0
      = ((-(1/4)) + (-(1/2)) * Real.sqrt 3 + (-(3/28)) * Real.sqrt 21) + ((-1)) * t
        + ((-(4/3)) * Real.sqrt 3 + (10/21) * Real.sqrt 21) * t ^ 2 + (0) * t ^ 3 := by
  rw [ω3_comp_0, μ3_eq_0, μ3_eq_3]
  simp only [xUnif_line_2_0, xUnif_line_2_1, xUnif_line_2_2, Q3_0, Q3_3]
  ring

theorem ω3_line_1_0 (t : ℝ) :
    ω3_comp (xUnif + t • Pi.single 0 1) 1
      = ((-(1/4)) + (-(1/3)) * Real.sqrt 3 + (-(5/84)) * Real.sqrt 21) + ((1/2) + 1 * Real.sqrt 3 + (-(3/14)) * Real.sqrt 21) * t
        + ((2/21) * Real.sqrt 21) * t ^ 2 + (0) * t ^ 3 := by
  rw [ω3_comp_1, μ3_eq_1, μ3_eq_3]
  simp only [xUnif_line_0_0, xUnif_line_0_1, xUnif_line_0_2, Q3_1, Q3_3]
  ring

theorem ω3_line_1_1 (t : ℝ) :
    ω3_comp (xUnif + t • Pi.single 1 1) 1
      = ((-(1/4)) + (-(1/3)) * Real.sqrt 3 + (-(5/84)) * Real.sqrt 21) + ((1/3) * Real.sqrt 3 + (-(2/21)) * Real.sqrt 21) * t
        + (0) * t ^ 2 + (0) * t ^ 3 := by
  rw [ω3_comp_1, μ3_eq_1, μ3_eq_3]
  simp only [xUnif_line_1_0, xUnif_line_1_1, xUnif_line_1_2, Q3_1, Q3_3]
  ring

theorem ω3_line_1_2 (t : ℝ) :
    ω3_comp (xUnif + t • Pi.single 2 1) 1
      = ((-(1/4)) + (-(1/3)) * Real.sqrt 3 + (-(5/84)) * Real.sqrt 21) + ((-(1/2)) + (-(1/14)) * Real.sqrt 21) * t
        + (2 + (-(4/3)) * Real.sqrt 3) * t ^ 2 + (0) * t ^ 3 := by
  rw [ω3_comp_1, μ3_eq_1, μ3_eq_3]
  simp only [xUnif_line_2_0, xUnif_line_2_1, xUnif_line_2_2, Q3_1, Q3_3]
  ring

theorem ω3_line_2_0 (t : ℝ) :
    ω3_comp (xUnif + t • Pi.single 0 1) 2
      = ((-(1/6)) * Real.sqrt 3 + (-(1/21)) * Real.sqrt 21) + ((1/2) + 1 * Real.sqrt 3 + (-(3/14)) * Real.sqrt 21) * t
        + ((-(2/21)) * Real.sqrt 21) * t ^ 2 + (0) * t ^ 3 := by
  rw [ω3_comp_2, μ3_eq_2, μ3_eq_3]
  simp only [xUnif_line_0_0, xUnif_line_0_1, xUnif_line_0_2, Q3_2, Q3_3]
  ring

theorem ω3_line_2_1 (t : ℝ) :
    ω3_comp (xUnif + t • Pi.single 1 1) 2
      = ((-(1/6)) * Real.sqrt 3 + (-(1/21)) * Real.sqrt 21) + (1 * Real.sqrt 3 + (-(1/7)) * Real.sqrt 21) * t
        + (0) * t ^ 2 + (0) * t ^ 3 := by
  rw [ω3_comp_2, μ3_eq_2, μ3_eq_3]
  simp only [xUnif_line_1_0, xUnif_line_1_1, xUnif_line_1_2, Q3_2, Q3_3]
  ring

theorem ω3_line_2_2 (t : ℝ) :
    ω3_comp (xUnif + t • Pi.single 2 1) 2
      = ((-(1/6)) * Real.sqrt 3 + (-(1/21)) * Real.sqrt 21) + ((-(1/2)) + (2/3) * Real.sqrt 3 + (-(5/42)) * Real.sqrt 21) * t
        + (0) * t ^ 2 + (0) * t ^ 3 := by
  rw [ω3_comp_2, μ3_eq_2, μ3_eq_3]
  simp only [xUnif_line_2_0, xUnif_line_2_1, xUnif_line_2_2, Q3_2, Q3_3]
  ring

theorem ω3_comp_xUnif_0 : ω3_comp xUnif 0 = (-(1/4)) + (-(1/2)) * Real.sqrt 3 + (-(3/28)) * Real.sqrt 21 := by
  simpa using ω3_line_0_0 0

theorem ω3_comp_xUnif_1 : ω3_comp xUnif 1 = (-(1/4)) + (-(1/3)) * Real.sqrt 3 + (-(5/84)) * Real.sqrt 21 := by
  simpa using ω3_line_1_0 0

theorem ω3_comp_xUnif_2 : ω3_comp xUnif 2 = (-(1/6)) * Real.sqrt 3 + (-(1/21)) * Real.sqrt 21 := by
  simpa using ω3_line_2_0 0

theorem fderiv_ω3_comp_0_0 :
    fderiv ℝ (fun y => ω3_comp y 0) xUnif (Pi.single 0 1) = 0 :=
  fderiv_single_eq_of_line (differentiable_ω3_comp 0).differentiableAt 0 (ω3_line_0_0)

theorem fderiv_ω3_comp_0_1 :
    fderiv ℝ (fun y => ω3_comp y 0) xUnif (Pi.single 1 1) = (-1) :=
  fderiv_single_eq_of_line (differentiable_ω3_comp 0).differentiableAt 1 (ω3_line_0_1)

theorem fderiv_ω3_comp_0_2 :
    fderiv ℝ (fun y => ω3_comp y 0) xUnif (Pi.single 2 1) = (-1) :=
  fderiv_single_eq_of_line (differentiable_ω3_comp 0).differentiableAt 2 (ω3_line_0_2)

theorem fderiv_ω3_comp_1_0 :
    fderiv ℝ (fun y => ω3_comp y 1) xUnif (Pi.single 0 1) = (1/2) + 1 * Real.sqrt 3 + (-(3/14)) * Real.sqrt 21 :=
  fderiv_single_eq_of_line (differentiable_ω3_comp 1).differentiableAt 0 (ω3_line_1_0)

theorem fderiv_ω3_comp_1_1 :
    fderiv ℝ (fun y => ω3_comp y 1) xUnif (Pi.single 1 1) = (1/3) * Real.sqrt 3 + (-(2/21)) * Real.sqrt 21 :=
  fderiv_single_eq_of_line (differentiable_ω3_comp 1).differentiableAt 1 (ω3_line_1_1)

theorem fderiv_ω3_comp_1_2 :
    fderiv ℝ (fun y => ω3_comp y 1) xUnif (Pi.single 2 1) = (-(1/2)) + (-(1/14)) * Real.sqrt 21 :=
  fderiv_single_eq_of_line (differentiable_ω3_comp 1).differentiableAt 2 (ω3_line_1_2)

theorem fderiv_ω3_comp_2_0 :
    fderiv ℝ (fun y => ω3_comp y 2) xUnif (Pi.single 0 1) = (1/2) + 1 * Real.sqrt 3 + (-(3/14)) * Real.sqrt 21 :=
  fderiv_single_eq_of_line (differentiable_ω3_comp 2).differentiableAt 0 (ω3_line_2_0)

theorem fderiv_ω3_comp_2_1 :
    fderiv ℝ (fun y => ω3_comp y 2) xUnif (Pi.single 1 1) = 1 * Real.sqrt 3 + (-(1/7)) * Real.sqrt 21 :=
  fderiv_single_eq_of_line (differentiable_ω3_comp 2).differentiableAt 1 (ω3_line_2_1)

theorem fderiv_ω3_comp_2_2 :
    fderiv ℝ (fun y => ω3_comp y 2) xUnif (Pi.single 2 1) = (-(1/2)) + (2/3) * Real.sqrt 3 + (-(5/42)) * Real.sqrt 21 :=
  fderiv_single_eq_of_line (differentiable_ω3_comp 2).differentiableAt 2 (ω3_line_2_2)

theorem curl3_ω3_1_2 : curl3 ω3 xUnif 1 2 = (1/2) + 1 * Real.sqrt 3 + (-(1/14)) * Real.sqrt 21 := by
  rw [curl3_ω3, fderiv_ω3_comp_2_1, fderiv_ω3_comp_1_2]
  ring

theorem curl3_ω3_2_0 : curl3 ω3 xUnif 2 0 = (-(3/2)) + (-1) * Real.sqrt 3 + (3/14) * Real.sqrt 21 := by
  rw [curl3_ω3, fderiv_ω3_comp_0_2, fderiv_ω3_comp_2_0]
  ring

theorem curl3_ω3_0_1 : curl3 ω3 xUnif 0 1 = (3/2) + 1 * Real.sqrt 3 + (-(3/14)) * Real.sqrt 21 := by
  rw [curl3_ω3, fderiv_ω3_comp_1_0, fderiv_ω3_comp_0_1]
  ring

/-- **M2.2** Exact value of the Frobenius 3-form of the `G = 3` Bessel 1-form at the barycenter. -/
theorem M2_2_SampleStd3ExactFrobeniusValue :
    frob3 ω3 xUnif = -(9 : ℝ) / 14 - (2 / 7) * Real.sqrt 7 - (1 / 14) * Real.sqrt 21 := by
  unfold frob3
  rw [ω3_apply_single, ω3_apply_single, ω3_apply_single, ω3_comp_xUnif_0, ω3_comp_xUnif_1,
    ω3_comp_xUnif_2, curl3_ω3_1_2, curl3_ω3_2_0, curl3_ω3_0_1]
  linear_combination (-(1/3)) * sq3 + (1/196) * sq21 + (-(2/21)) * sqrt3_mul_sqrt21

/-- **M2.3** The Frobenius 3-form is strictly negative (indeed `< -9/14`) at the barycenter. -/
theorem M2_3_SampleStd3FrobeniusStrictlyNegative :
    frob3 ω3 xUnif < -(9 : ℝ) / 14 ∧ frob3 ω3 xUnif < 0 ∧ frob3 ω3 xUnif ≠ 0 := by
  have h7 : 0 < Real.sqrt 7 := Real.sqrt_pos.2 (by norm_num)
  have h21 : 0 < Real.sqrt 21 := Real.sqrt_pos.2 (by norm_num)
  have h : frob3 ω3 xUnif < -(9 : ℝ) / 14 := by
    rw [M2_2_SampleStd3ExactFrobeniusValue]
    linarith
  exact ⟨h, by linarith, by linarith⟩

/-- **M2.4** Near the barycenter the `G = 3` Bessel 1-form has no local `C^2` potential and no
local nonvanishing `C^1` integrating factor. -/
theorem M2_4_SampleStd3NoPotentialOrIntegratingFactor :
    (¬ ∃ U : (Fin 3 → ℝ) → ℝ, ContDiffAt ℝ 2 U xUnif ∧
        ∀ᶠ x in 𝓝 xUnif, fderiv ℝ U x = ω3 x) ∧
    (¬ ∃ U μ : (Fin 3 → ℝ) → ℝ, ContDiffAt ℝ 2 U xUnif ∧ ContDiffAt ℝ 1 μ xUnif ∧
        μ xUnif ≠ 0 ∧ ∀ᶠ x in 𝓝 xUnif, fderiv ℝ U x = μ x • ω3 x) :=
  no_potential_or_integrating_factor_of_frob3_ne_zero differentiable_ω3.differentiableAt
    M2_3_SampleStd3FrobeniusStrictlyNegative.2.2

/-! ## Part C — `G = 4` Bessel sample-std weights -/

/-- Bessel-corrected (`1/(4-1)`) sample standard deviation of four values. -/
def besselStd4 (r0 r1 r2 r3 : ℝ) : ℝ :=
  let m := (r0 + r1 + r2 + r3) / 4
  Real.sqrt (((r0 - m) ^ 2 + (r1 - m) ^ 2 + (r2 - m) ^ 2 + (r3 - m) ^ 2) / 3)

/-- Sample-std-normalised centred weight of the first of four values. -/
def A_bessel4 (r0 r1 r2 r3 : ℝ) : ℝ :=
  if besselStd4 r0 r1 r2 r3 = 0 then 0
  else (r0 - (r0 + r1 + r2 + r3) / 4) / besselStd4 r0 r1 r2 r3

theorem A_bessel4_of_pos {r0 r1 r2 r3 c a : ℝ} (hc : 0 < c)
    (h : 3 * c ^ 2 = (r0 - (r0 + r1 + r2 + r3) / 4) ^ 2 + (r1 - (r0 + r1 + r2 + r3) / 4) ^ 2
      + (r2 - (r0 + r1 + r2 + r3) / 4) ^ 2 + (r3 - (r0 + r1 + r2 + r3) / 4) ^ 2)
    (ha : a * c = r0 - (r0 + r1 + r2 + r3) / 4) : A_bessel4 r0 r1 r2 r3 = a := by
  have hs : besselStd4 r0 r1 r2 r3 = c := by
    unfold besselStd4
    simp only
    rw [← h, mul_div_cancel_left₀ _ (three_ne_zero), Real.sqrt_sq hc.le]
  unfold A_bessel4
  rw [hs]
  split_ifs with h0
  · exact absurd h0 hc.ne'
  · rw [← ha, mul_div_cancel_right₀ _ hc.ne']

theorem A_bessel4_const (r : ℝ) : A_bessel4 r r r r = 0 := by
  have hs : besselStd4 r r r r = 0 := by
    unfold besselStd4
    simp only
    have h : ((r - (r + r + r + r) / 4) ^ 2 + (r - (r + r + r + r) / 4) ^ 2
        + (r - (r + r + r + r) / 4) ^ 2 + (r - (r + r + r + r) / 4) ^ 2) / 3 = 0 := by ring
    rw [h, Real.sqrt_zero]
  simp [A_bessel4, hs]

/-- Expected weight of outcome `i` under three i.i.d. peer draws from `pSimplex3 x`. -/
def μ4 (x : Fin 3 → ℝ) (i : Fin 4) : ℝ :=
  ∑ j : Fin 4, ∑ k : Fin 4, ∑ l : Fin 4,
    pSimplex3 x j * pSimplex3 x k * pSimplex3 x l * A_bessel4 (R4 i) (R4 j) (R4 k) (R4 l)

/-- Components of the induced simplex 1-form in free coordinates. -/
def ω4_comp (x : Fin 3 → ℝ) (a : Fin 3) : ℝ := μ4 x a.castSucc - μ4 x 3

/-- The `G = 4` Bessel 1-form: `ω4 x v = ∑ a, ω4_comp x a * v a`. -/
def ω4 (x : Fin 3 → ℝ) : (Fin 3 → ℝ) →L[ℝ] ℝ := mkForm (ω4_comp x)

theorem ω4_apply (x v : Fin 3 → ℝ) : ω4 x v = ∑ a : Fin 3, ω4_comp x a * v a := mkForm_apply _ _

theorem ω4_comp_0 (x : Fin 3 → ℝ) : ω4_comp x 0 = μ4 x 0 - μ4 x 3 := rfl
theorem ω4_comp_1 (x : Fin 3 → ℝ) : ω4_comp x 1 = μ4 x 1 - μ4 x 3 := rfl
theorem ω4_comp_2 (x : Fin 3 → ℝ) : ω4_comp x 2 = μ4 x 2 - μ4 x 3 := rfl

theorem differentiable_ω4_comp (a : Fin 3) : Differentiable ℝ (fun x => ω4_comp x a) := by
  unfold ω4_comp μ4
  fun_prop

theorem differentiable_ω4 : Differentiable ℝ ω4 := fun _ =>
  (hasFDerivAt_mkForm (c := ω4_comp) fun a => (differentiable_ω4_comp a).differentiableAt
    ).differentiableAt

theorem curl3_ω4 (x : Fin 3 → ℝ) (a b : Fin 3) :
    curl3 ω4 x a b = fderiv ℝ (fun y => ω4_comp y b) x (Pi.single a 1)
      - fderiv ℝ (fun y => ω4_comp y a) x (Pi.single b 1) :=
  curl3_mkForm (c := ω4_comp) (fun a => (differentiable_ω4_comp a).differentiableAt) a b

theorem ω4_apply_single (x : Fin 3 → ℝ) (a : Fin 3) : ω4 x (Pi.single a 1) = ω4_comp x a :=
  mkForm_apply_single _ _

/-! #### Exact value table of `A_bessel4` on `R = (0, 1, 2, 3)` (256 entries) -/

theorem A4_0_0_0_0 : A_bessel4 0 0 0 0 = 0 := A_bessel4_const _
theorem A4_0_0_0_1 : A_bessel4 0 0 0 1 = (-(1/2)) :=
  A_bessel4_of_pos (c := (1/2)) (by norm_num) (by norm_num) (by norm_num)
theorem A4_0_0_0_2 : A_bessel4 0 0 0 2 = (-(1/2)) :=
  A_bessel4_of_pos (c := 1) (by norm_num) (by norm_num) (by norm_num)
theorem A4_0_0_0_3 : A_bessel4 0 0 0 3 = (-(1/2)) :=
  A_bessel4_of_pos (c := (3/2)) (by norm_num) (by norm_num) (by norm_num)
theorem A4_0_0_1_0 : A_bessel4 0 0 1 0 = (-(1/2)) :=
  A_bessel4_of_pos (c := (1/2)) (by norm_num) (by norm_num) (by norm_num)
theorem A4_0_0_1_1 : A_bessel4 0 0 1 1 = (-(1/2)) * Real.sqrt 3 :=
  A_bessel4_of_pos (c := (1/3) * Real.sqrt 3) (by positivity)
    (by linear_combination (1/3) * sq3) (by linear_combination (-(1/6)) * sq3)
theorem A4_0_0_1_2 : A_bessel4 0 0 1 2 = (-(3/22)) * Real.sqrt 33 :=
  A_bessel4_of_pos (c := (1/6) * Real.sqrt 33) (by positivity)
    (by linear_combination (1/12) * sq33) (by linear_combination (-(1/44)) * sq33)
theorem A4_0_0_1_3 : A_bessel4 0 0 1 3 = (-(1/2)) * Real.sqrt 2 :=
  A_bessel4_of_pos (c := 1 * Real.sqrt 2) (by positivity)
    (by linear_combination 3 * sq2) (by linear_combination (-(1/2)) * sq2)
theorem A4_0_0_2_0 : A_bessel4 0 0 2 0 = (-(1/2)) :=
  A_bessel4_of_pos (c := 1) (by norm_num) (by norm_num) (by norm_num)
theorem A4_0_0_2_1 : A_bessel4 0 0 2 1 = (-(3/22)) * Real.sqrt 33 :=
  A_bessel4_of_pos (c := (1/6) * Real.sqrt 33) (by positivity)
    (by linear_combination (1/12) * sq33) (by linear_combination (-(1/44)) * sq33)
theorem A4_0_0_2_2 : A_bessel4 0 0 2 2 = (-(1/2)) * Real.sqrt 3 :=
  A_bessel4_of_pos (c := (2/3) * Real.sqrt 3) (by positivity)
    (by linear_combination (4/3) * sq3) (by linear_combination (-(1/3)) * sq3)
theorem A4_0_0_2_3 : A_bessel4 0 0 2 3 = (-(5/6)) :=
  A_bessel4_of_pos (c := (3/2)) (by norm_num) (by norm_num) (by norm_num)
theorem A4_0_0_3_0 : A_bessel4 0 0 3 0 = (-(1/2)) :=
  A_bessel4_of_pos (c := (3/2)) (by norm_num) (by norm_num) (by norm_num)
theorem A4_0_0_3_1 : A_bessel4 0 0 3 1 = (-(1/2)) * Real.sqrt 2 :=
  A_bessel4_of_pos (c := 1 * Real.sqrt 2) (by positivity)
    (by linear_combination 3 * sq2) (by linear_combination (-(1/2)) * sq2)
theorem A4_0_0_3_2 : A_bessel4 0 0 3 2 = (-(5/6)) :=
  A_bessel4_of_pos (c := (3/2)) (by norm_num) (by norm_num) (by norm_num)
theorem A4_0_0_3_3 : A_bessel4 0 0 3 3 = (-(1/2)) * Real.sqrt 3 :=
  A_bessel4_of_pos (c := 1 * Real.sqrt 3) (by positivity)
    (by linear_combination 3 * sq3) (by linear_combination (-(1/2)) * sq3)
theorem A4_0_1_0_0 : A_bessel4 0 1 0 0 = (-(1/2)) :=
  A_bessel4_of_pos (c := (1/2)) (by norm_num) (by norm_num) (by norm_num)
theorem A4_0_1_0_1 : A_bessel4 0 1 0 1 = (-(1/2)) * Real.sqrt 3 :=
  A_bessel4_of_pos (c := (1/3) * Real.sqrt 3) (by positivity)
    (by linear_combination (1/3) * sq3) (by linear_combination (-(1/6)) * sq3)
theorem A4_0_1_0_2 : A_bessel4 0 1 0 2 = (-(3/22)) * Real.sqrt 33 :=
  A_bessel4_of_pos (c := (1/6) * Real.sqrt 33) (by positivity)
    (by linear_combination (1/12) * sq33) (by linear_combination (-(1/44)) * sq33)
theorem A4_0_1_0_3 : A_bessel4 0 1 0 3 = (-(1/2)) * Real.sqrt 2 :=
  A_bessel4_of_pos (c := 1 * Real.sqrt 2) (by positivity)
    (by linear_combination 3 * sq2) (by linear_combination (-(1/2)) * sq2)
theorem A4_0_1_1_0 : A_bessel4 0 1 1 0 = (-(1/2)) * Real.sqrt 3 :=
  A_bessel4_of_pos (c := (1/3) * Real.sqrt 3) (by positivity)
    (by linear_combination (1/3) * sq3) (by linear_combination (-(1/6)) * sq3)
theorem A4_0_1_1_1 : A_bessel4 0 1 1 1 = (-(3/2)) :=
  A_bessel4_of_pos (c := (1/2)) (by norm_num) (by norm_num) (by norm_num)
theorem A4_0_1_1_2 : A_bessel4 0 1 1 2 = (-(1/2)) * Real.sqrt 6 :=
  A_bessel4_of_pos (c := (1/3) * Real.sqrt 6) (by positivity)
    (by linear_combination (1/3) * sq6) (by linear_combination (-(1/6)) * sq6)
theorem A4_0_1_1_3 : A_bessel4 0 1 1 3 = (-(5/38)) * Real.sqrt 57 :=
  A_bessel4_of_pos (c := (1/6) * Real.sqrt 57) (by positivity)
    (by linear_combination (1/12) * sq57) (by linear_combination (-(5/228)) * sq57)
theorem A4_0_1_2_0 : A_bessel4 0 1 2 0 = (-(3/22)) * Real.sqrt 33 :=
  A_bessel4_of_pos (c := (1/6) * Real.sqrt 33) (by positivity)
    (by linear_combination (1/12) * sq33) (by linear_combination (-(1/44)) * sq33)
theorem A4_0_1_2_1 : A_bessel4 0 1 2 1 = (-(1/2)) * Real.sqrt 6 :=
  A_bessel4_of_pos (c := (1/3) * Real.sqrt 6) (by positivity)
    (by linear_combination (1/3) * sq6) (by linear_combination (-(1/6)) * sq6)
theorem A4_0_1_2_2 : A_bessel4 0 1 2 2 = (-(5/22)) * Real.sqrt 33 :=
  A_bessel4_of_pos (c := (1/6) * Real.sqrt 33) (by positivity)
    (by linear_combination (1/12) * sq33) (by linear_combination (-(5/132)) * sq33)
theorem A4_0_1_2_3 : A_bessel4 0 1 2 3 = (-(3/10)) * Real.sqrt 15 :=
  A_bessel4_of_pos (c := (1/3) * Real.sqrt 15) (by positivity)
    (by linear_combination (1/3) * sq15) (by linear_combination (-(1/10)) * sq15)
theorem A4_0_1_3_0 : A_bessel4 0 1 3 0 = (-(1/2)) * Real.sqrt 2 :=
  A_bessel4_of_pos (c := 1 * Real.sqrt 2) (by positivity)
    (by linear_combination 3 * sq2) (by linear_combination (-(1/2)) * sq2)
theorem A4_0_1_3_1 : A_bessel4 0 1 3 1 = (-(5/38)) * Real.sqrt 57 :=
  A_bessel4_of_pos (c := (1/6) * Real.sqrt 57) (by positivity)
    (by linear_combination (1/12) * sq57) (by linear_combination (-(5/228)) * sq57)
theorem A4_0_1_3_2 : A_bessel4 0 1 3 2 = (-(3/10)) * Real.sqrt 15 :=
  A_bessel4_of_pos (c := (1/3) * Real.sqrt 15) (by positivity)
    (by linear_combination (1/3) * sq15) (by linear_combination (-(1/10)) * sq15)
theorem A4_0_1_3_3 : A_bessel4 0 1 3 3 = (-(7/6)) :=
  A_bessel4_of_pos (c := (3/2)) (by norm_num) (by norm_num) (by norm_num)
theorem A4_0_2_0_0 : A_bessel4 0 2 0 0 = (-(1/2)) :=
  A_bessel4_of_pos (c := 1) (by norm_num) (by norm_num) (by norm_num)
theorem A4_0_2_0_1 : A_bessel4 0 2 0 1 = (-(3/22)) * Real.sqrt 33 :=
  A_bessel4_of_pos (c := (1/6) * Real.sqrt 33) (by positivity)
    (by linear_combination (1/12) * sq33) (by linear_combination (-(1/44)) * sq33)
theorem A4_0_2_0_2 : A_bessel4 0 2 0 2 = (-(1/2)) * Real.sqrt 3 :=
  A_bessel4_of_pos (c := (2/3) * Real.sqrt 3) (by positivity)
    (by linear_combination (4/3) * sq3) (by linear_combination (-(1/3)) * sq3)
theorem A4_0_2_0_3 : A_bessel4 0 2 0 3 = (-(5/6)) :=
  A_bessel4_of_pos (c := (3/2)) (by norm_num) (by norm_num) (by norm_num)
theorem A4_0_2_1_0 : A_bessel4 0 2 1 0 = (-(3/22)) * Real.sqrt 33 :=
  A_bessel4_of_pos (c := (1/6) * Real.sqrt 33) (by positivity)
    (by linear_combination (1/12) * sq33) (by linear_combination (-(1/44)) * sq33)
theorem A4_0_2_1_1 : A_bessel4 0 2 1 1 = (-(1/2)) * Real.sqrt 6 :=
  A_bessel4_of_pos (c := (1/3) * Real.sqrt 6) (by positivity)
    (by linear_combination (1/3) * sq6) (by linear_combination (-(1/6)) * sq6)
theorem A4_0_2_1_2 : A_bessel4 0 2 1 2 = (-(5/22)) * Real.sqrt 33 :=
  A_bessel4_of_pos (c := (1/6) * Real.sqrt 33) (by positivity)
    (by linear_combination (1/12) * sq33) (by linear_combination (-(5/132)) * sq33)
theorem A4_0_2_1_3 : A_bessel4 0 2 1 3 = (-(3/10)) * Real.sqrt 15 :=
  A_bessel4_of_pos (c := (1/3) * Real.sqrt 15) (by positivity)
    (by linear_combination (1/3) * sq15) (by linear_combination (-(1/10)) * sq15)
theorem A4_0_2_2_0 : A_bessel4 0 2 2 0 = (-(1/2)) * Real.sqrt 3 :=
  A_bessel4_of_pos (c := (2/3) * Real.sqrt 3) (by positivity)
    (by linear_combination (4/3) * sq3) (by linear_combination (-(1/3)) * sq3)
theorem A4_0_2_2_1 : A_bessel4 0 2 2 1 = (-(5/22)) * Real.sqrt 33 :=
  A_bessel4_of_pos (c := (1/6) * Real.sqrt 33) (by positivity)
    (by linear_combination (1/12) * sq33) (by linear_combination (-(5/132)) * sq33)
theorem A4_0_2_2_2 : A_bessel4 0 2 2 2 = (-(3/2)) :=
  A_bessel4_of_pos (c := 1) (by norm_num) (by norm_num) (by norm_num)
theorem A4_0_2_2_3 : A_bessel4 0 2 2 3 = (-(7/38)) * Real.sqrt 57 :=
  A_bessel4_of_pos (c := (1/6) * Real.sqrt 57) (by positivity)
    (by linear_combination (1/12) * sq57) (by linear_combination (-(7/228)) * sq57)
theorem A4_0_2_3_0 : A_bessel4 0 2 3 0 = (-(5/6)) :=
  A_bessel4_of_pos (c := (3/2)) (by norm_num) (by norm_num) (by norm_num)
theorem A4_0_2_3_1 : A_bessel4 0 2 3 1 = (-(3/10)) * Real.sqrt 15 :=
  A_bessel4_of_pos (c := (1/3) * Real.sqrt 15) (by positivity)
    (by linear_combination (1/3) * sq15) (by linear_combination (-(1/10)) * sq15)
theorem A4_0_2_3_2 : A_bessel4 0 2 3 2 = (-(7/38)) * Real.sqrt 57 :=
  A_bessel4_of_pos (c := (1/6) * Real.sqrt 57) (by positivity)
    (by linear_combination (1/12) * sq57) (by linear_combination (-(7/228)) * sq57)
theorem A4_0_2_3_3 : A_bessel4 0 2 3 3 = (-1) * Real.sqrt 2 :=
  A_bessel4_of_pos (c := 1 * Real.sqrt 2) (by positivity)
    (by linear_combination 3 * sq2) (by linear_combination (-1) * sq2)
theorem A4_0_3_0_0 : A_bessel4 0 3 0 0 = (-(1/2)) :=
  A_bessel4_of_pos (c := (3/2)) (by norm_num) (by norm_num) (by norm_num)
theorem A4_0_3_0_1 : A_bessel4 0 3 0 1 = (-(1/2)) * Real.sqrt 2 :=
  A_bessel4_of_pos (c := 1 * Real.sqrt 2) (by positivity)
    (by linear_combination 3 * sq2) (by linear_combination (-(1/2)) * sq2)
theorem A4_0_3_0_2 : A_bessel4 0 3 0 2 = (-(5/6)) :=
  A_bessel4_of_pos (c := (3/2)) (by norm_num) (by norm_num) (by norm_num)
theorem A4_0_3_0_3 : A_bessel4 0 3 0 3 = (-(1/2)) * Real.sqrt 3 :=
  A_bessel4_of_pos (c := 1 * Real.sqrt 3) (by positivity)
    (by linear_combination 3 * sq3) (by linear_combination (-(1/2)) * sq3)
theorem A4_0_3_1_0 : A_bessel4 0 3 1 0 = (-(1/2)) * Real.sqrt 2 :=
  A_bessel4_of_pos (c := 1 * Real.sqrt 2) (by positivity)
    (by linear_combination 3 * sq2) (by linear_combination (-(1/2)) * sq2)
theorem A4_0_3_1_1 : A_bessel4 0 3 1 1 = (-(5/38)) * Real.sqrt 57 :=
  A_bessel4_of_pos (c := (1/6) * Real.sqrt 57) (by positivity)
    (by linear_combination (1/12) * sq57) (by linear_combination (-(5/228)) * sq57)
theorem A4_0_3_1_2 : A_bessel4 0 3 1 2 = (-(3/10)) * Real.sqrt 15 :=
  A_bessel4_of_pos (c := (1/3) * Real.sqrt 15) (by positivity)
    (by linear_combination (1/3) * sq15) (by linear_combination (-(1/10)) * sq15)
theorem A4_0_3_1_3 : A_bessel4 0 3 1 3 = (-(7/6)) :=
  A_bessel4_of_pos (c := (3/2)) (by norm_num) (by norm_num) (by norm_num)
theorem A4_0_3_2_0 : A_bessel4 0 3 2 0 = (-(5/6)) :=
  A_bessel4_of_pos (c := (3/2)) (by norm_num) (by norm_num) (by norm_num)
theorem A4_0_3_2_1 : A_bessel4 0 3 2 1 = (-(3/10)) * Real.sqrt 15 :=
  A_bessel4_of_pos (c := (1/3) * Real.sqrt 15) (by positivity)
    (by linear_combination (1/3) * sq15) (by linear_combination (-(1/10)) * sq15)
theorem A4_0_3_2_2 : A_bessel4 0 3 2 2 = (-(7/38)) * Real.sqrt 57 :=
  A_bessel4_of_pos (c := (1/6) * Real.sqrt 57) (by positivity)
    (by linear_combination (1/12) * sq57) (by linear_combination (-(7/228)) * sq57)
theorem A4_0_3_2_3 : A_bessel4 0 3 2 3 = (-1) * Real.sqrt 2 :=
  A_bessel4_of_pos (c := 1 * Real.sqrt 2) (by positivity)
    (by linear_combination 3 * sq2) (by linear_combination (-1) * sq2)
theorem A4_0_3_3_0 : A_bessel4 0 3 3 0 = (-(1/2)) * Real.sqrt 3 :=
  A_bessel4_of_pos (c := 1 * Real.sqrt 3) (by positivity)
    (by linear_combination 3 * sq3) (by linear_combination (-(1/2)) * sq3)
theorem A4_0_3_3_1 : A_bessel4 0 3 3 1 = (-(7/6)) :=
  A_bessel4_of_pos (c := (3/2)) (by norm_num) (by norm_num) (by norm_num)
theorem A4_0_3_3_2 : A_bessel4 0 3 3 2 = (-1) * Real.sqrt 2 :=
  A_bessel4_of_pos (c := 1 * Real.sqrt 2) (by positivity)
    (by linear_combination 3 * sq2) (by linear_combination (-1) * sq2)
theorem A4_0_3_3_3 : A_bessel4 0 3 3 3 = (-(3/2)) :=
  A_bessel4_of_pos (c := (3/2)) (by norm_num) (by norm_num) (by norm_num)
theorem A4_1_0_0_0 : A_bessel4 1 0 0 0 = (3/2) :=
  A_bessel4_of_pos (c := (1/2)) (by norm_num) (by norm_num) (by norm_num)
theorem A4_1_0_0_1 : A_bessel4 1 0 0 1 = (1/2) * Real.sqrt 3 :=
  A_bessel4_of_pos (c := (1/3) * Real.sqrt 3) (by positivity)
    (by linear_combination (1/3) * sq3) (by linear_combination (1/6) * sq3)
theorem A4_1_0_0_2 : A_bessel4 1 0 0 2 = (1/22) * Real.sqrt 33 :=
  A_bessel4_of_pos (c := (1/6) * Real.sqrt 33) (by positivity)
    (by linear_combination (1/12) * sq33) (by linear_combination (1/132) * sq33)
theorem A4_1_0_0_3 : A_bessel4 1 0 0 3 = 0 :=
  A_bessel4_of_pos (c := 1 * Real.sqrt 2) (by positivity)
    (by linear_combination 3 * sq2) (by linear_combination 0 * sq2)
theorem A4_1_0_1_0 : A_bessel4 1 0 1 0 = (1/2) * Real.sqrt 3 :=
  A_bessel4_of_pos (c := (1/3) * Real.sqrt 3) (by positivity)
    (by linear_combination (1/3) * sq3) (by linear_combination (1/6) * sq3)
theorem A4_1_0_1_1 : A_bessel4 1 0 1 1 = (1/2) :=
  A_bessel4_of_pos (c := (1/2)) (by norm_num) (by norm_num) (by norm_num)
theorem A4_1_0_1_2 : A_bessel4 1 0 1 2 = 0 :=
  A_bessel4_of_pos (c := (1/3) * Real.sqrt 6) (by positivity)
    (by linear_combination (1/3) * sq6) (by linear_combination 0 * sq6)
theorem A4_1_0_1_3 : A_bessel4 1 0 1 3 = (-(1/38)) * Real.sqrt 57 :=
  A_bessel4_of_pos (c := (1/6) * Real.sqrt 57) (by positivity)
    (by linear_combination (1/12) * sq57) (by linear_combination (-(1/228)) * sq57)
theorem A4_1_0_2_0 : A_bessel4 1 0 2 0 = (1/22) * Real.sqrt 33 :=
  A_bessel4_of_pos (c := (1/6) * Real.sqrt 33) (by positivity)
    (by linear_combination (1/12) * sq33) (by linear_combination (1/132) * sq33)
theorem A4_1_0_2_1 : A_bessel4 1 0 2 1 = 0 :=
  A_bessel4_of_pos (c := (1/3) * Real.sqrt 6) (by positivity)
    (by linear_combination (1/3) * sq6) (by linear_combination 0 * sq6)
theorem A4_1_0_2_2 : A_bessel4 1 0 2 2 = (-(1/22)) * Real.sqrt 33 :=
  A_bessel4_of_pos (c := (1/6) * Real.sqrt 33) (by positivity)
    (by linear_combination (1/12) * sq33) (by linear_combination (-(1/132)) * sq33)
theorem A4_1_0_2_3 : A_bessel4 1 0 2 3 = (-(1/10)) * Real.sqrt 15 :=
  A_bessel4_of_pos (c := (1/3) * Real.sqrt 15) (by positivity)
    (by linear_combination (1/3) * sq15) (by linear_combination (-(1/30)) * sq15)
theorem A4_1_0_3_0 : A_bessel4 1 0 3 0 = 0 :=
  A_bessel4_of_pos (c := 1 * Real.sqrt 2) (by positivity)
    (by linear_combination 3 * sq2) (by linear_combination 0 * sq2)
theorem A4_1_0_3_1 : A_bessel4 1 0 3 1 = (-(1/38)) * Real.sqrt 57 :=
  A_bessel4_of_pos (c := (1/6) * Real.sqrt 57) (by positivity)
    (by linear_combination (1/12) * sq57) (by linear_combination (-(1/228)) * sq57)
theorem A4_1_0_3_2 : A_bessel4 1 0 3 2 = (-(1/10)) * Real.sqrt 15 :=
  A_bessel4_of_pos (c := (1/3) * Real.sqrt 15) (by positivity)
    (by linear_combination (1/3) * sq15) (by linear_combination (-(1/30)) * sq15)
theorem A4_1_0_3_3 : A_bessel4 1 0 3 3 = (-(1/2)) :=
  A_bessel4_of_pos (c := (3/2)) (by norm_num) (by norm_num) (by norm_num)
theorem A4_1_1_0_0 : A_bessel4 1 1 0 0 = (1/2) * Real.sqrt 3 :=
  A_bessel4_of_pos (c := (1/3) * Real.sqrt 3) (by positivity)
    (by linear_combination (1/3) * sq3) (by linear_combination (1/6) * sq3)
theorem A4_1_1_0_1 : A_bessel4 1 1 0 1 = (1/2) :=
  A_bessel4_of_pos (c := (1/2)) (by norm_num) (by norm_num) (by norm_num)
theorem A4_1_1_0_2 : A_bessel4 1 1 0 2 = 0 :=
  A_bessel4_of_pos (c := (1/3) * Real.sqrt 6) (by positivity)
    (by linear_combination (1/3) * sq6) (by linear_combination 0 * sq6)
theorem A4_1_1_0_3 : A_bessel4 1 1 0 3 = (-(1/38)) * Real.sqrt 57 :=
  A_bessel4_of_pos (c := (1/6) * Real.sqrt 57) (by positivity)
    (by linear_combination (1/12) * sq57) (by linear_combination (-(1/228)) * sq57)
theorem A4_1_1_1_0 : A_bessel4 1 1 1 0 = (1/2) :=
  A_bessel4_of_pos (c := (1/2)) (by norm_num) (by norm_num) (by norm_num)
theorem A4_1_1_1_1 : A_bessel4 1 1 1 1 = 0 := A_bessel4_const _
theorem A4_1_1_1_2 : A_bessel4 1 1 1 2 = (-(1/2)) :=
  A_bessel4_of_pos (c := (1/2)) (by norm_num) (by norm_num) (by norm_num)
theorem A4_1_1_1_3 : A_bessel4 1 1 1 3 = (-(1/2)) :=
  A_bessel4_of_pos (c := 1) (by norm_num) (by norm_num) (by norm_num)
theorem A4_1_1_2_0 : A_bessel4 1 1 2 0 = 0 :=
  A_bessel4_of_pos (c := (1/3) * Real.sqrt 6) (by positivity)
    (by linear_combination (1/3) * sq6) (by linear_combination 0 * sq6)
theorem A4_1_1_2_1 : A_bessel4 1 1 2 1 = (-(1/2)) :=
  A_bessel4_of_pos (c := (1/2)) (by norm_num) (by norm_num) (by norm_num)
theorem A4_1_1_2_2 : A_bessel4 1 1 2 2 = (-(1/2)) * Real.sqrt 3 :=
  A_bessel4_of_pos (c := (1/3) * Real.sqrt 3) (by positivity)
    (by linear_combination (1/3) * sq3) (by linear_combination (-(1/6)) * sq3)
theorem A4_1_1_2_3 : A_bessel4 1 1 2 3 = (-(3/22)) * Real.sqrt 33 :=
  A_bessel4_of_pos (c := (1/6) * Real.sqrt 33) (by positivity)
    (by linear_combination (1/12) * sq33) (by linear_combination (-(1/44)) * sq33)
theorem A4_1_1_3_0 : A_bessel4 1 1 3 0 = (-(1/38)) * Real.sqrt 57 :=
  A_bessel4_of_pos (c := (1/6) * Real.sqrt 57) (by positivity)
    (by linear_combination (1/12) * sq57) (by linear_combination (-(1/228)) * sq57)
theorem A4_1_1_3_1 : A_bessel4 1 1 3 1 = (-(1/2)) :=
  A_bessel4_of_pos (c := 1) (by norm_num) (by norm_num) (by norm_num)
theorem A4_1_1_3_2 : A_bessel4 1 1 3 2 = (-(3/22)) * Real.sqrt 33 :=
  A_bessel4_of_pos (c := (1/6) * Real.sqrt 33) (by positivity)
    (by linear_combination (1/12) * sq33) (by linear_combination (-(1/44)) * sq33)
theorem A4_1_1_3_3 : A_bessel4 1 1 3 3 = (-(1/2)) * Real.sqrt 3 :=
  A_bessel4_of_pos (c := (2/3) * Real.sqrt 3) (by positivity)
    (by linear_combination (4/3) * sq3) (by linear_combination (-(1/3)) * sq3)
theorem A4_1_2_0_0 : A_bessel4 1 2 0 0 = (1/22) * Real.sqrt 33 :=
  A_bessel4_of_pos (c := (1/6) * Real.sqrt 33) (by positivity)
    (by linear_combination (1/12) * sq33) (by linear_combination (1/132) * sq33)
theorem A4_1_2_0_1 : A_bessel4 1 2 0 1 = 0 :=
  A_bessel4_of_pos (c := (1/3) * Real.sqrt 6) (by positivity)
    (by linear_combination (1/3) * sq6) (by linear_combination 0 * sq6)
theorem A4_1_2_0_2 : A_bessel4 1 2 0 2 = (-(1/22)) * Real.sqrt 33 :=
  A_bessel4_of_pos (c := (1/6) * Real.sqrt 33) (by positivity)
    (by linear_combination (1/12) * sq33) (by linear_combination (-(1/132)) * sq33)
theorem A4_1_2_0_3 : A_bessel4 1 2 0 3 = (-(1/10)) * Real.sqrt 15 :=
  A_bessel4_of_pos (c := (1/3) * Real.sqrt 15) (by positivity)
    (by linear_combination (1/3) * sq15) (by linear_combination (-(1/30)) * sq15)
theorem A4_1_2_1_0 : A_bessel4 1 2 1 0 = 0 :=
  A_bessel4_of_pos (c := (1/3) * Real.sqrt 6) (by positivity)
    (by linear_combination (1/3) * sq6) (by linear_combination 0 * sq6)
theorem A4_1_2_1_1 : A_bessel4 1 2 1 1 = (-(1/2)) :=
  A_bessel4_of_pos (c := (1/2)) (by norm_num) (by norm_num) (by norm_num)
theorem A4_1_2_1_2 : A_bessel4 1 2 1 2 = (-(1/2)) * Real.sqrt 3 :=
  A_bessel4_of_pos (c := (1/3) * Real.sqrt 3) (by positivity)
    (by linear_combination (1/3) * sq3) (by linear_combination (-(1/6)) * sq3)
theorem A4_1_2_1_3 : A_bessel4 1 2 1 3 = (-(3/22)) * Real.sqrt 33 :=
  A_bessel4_of_pos (c := (1/6) * Real.sqrt 33) (by positivity)
    (by linear_combination (1/12) * sq33) (by linear_combination (-(1/44)) * sq33)
theorem A4_1_2_2_0 : A_bessel4 1 2 2 0 = (-(1/22)) * Real.sqrt 33 :=
  A_bessel4_of_pos (c := (1/6) * Real.sqrt 33) (by positivity)
    (by linear_combination (1/12) * sq33) (by linear_combination (-(1/132)) * sq33)
theorem A4_1_2_2_1 : A_bessel4 1 2 2 1 = (-(1/2)) * Real.sqrt 3 :=
  A_bessel4_of_pos (c := (1/3) * Real.sqrt 3) (by positivity)
    (by linear_combination (1/3) * sq3) (by linear_combination (-(1/6)) * sq3)
theorem A4_1_2_2_2 : A_bessel4 1 2 2 2 = (-(3/2)) :=
  A_bessel4_of_pos (c := (1/2)) (by norm_num) (by norm_num) (by norm_num)
theorem A4_1_2_2_3 : A_bessel4 1 2 2 3 = (-(1/2)) * Real.sqrt 6 :=
  A_bessel4_of_pos (c := (1/3) * Real.sqrt 6) (by positivity)
    (by linear_combination (1/3) * sq6) (by linear_combination (-(1/6)) * sq6)
theorem A4_1_2_3_0 : A_bessel4 1 2 3 0 = (-(1/10)) * Real.sqrt 15 :=
  A_bessel4_of_pos (c := (1/3) * Real.sqrt 15) (by positivity)
    (by linear_combination (1/3) * sq15) (by linear_combination (-(1/30)) * sq15)
theorem A4_1_2_3_1 : A_bessel4 1 2 3 1 = (-(3/22)) * Real.sqrt 33 :=
  A_bessel4_of_pos (c := (1/6) * Real.sqrt 33) (by positivity)
    (by linear_combination (1/12) * sq33) (by linear_combination (-(1/44)) * sq33)
theorem A4_1_2_3_2 : A_bessel4 1 2 3 2 = (-(1/2)) * Real.sqrt 6 :=
  A_bessel4_of_pos (c := (1/3) * Real.sqrt 6) (by positivity)
    (by linear_combination (1/3) * sq6) (by linear_combination (-(1/6)) * sq6)
theorem A4_1_2_3_3 : A_bessel4 1 2 3 3 = (-(5/22)) * Real.sqrt 33 :=
  A_bessel4_of_pos (c := (1/6) * Real.sqrt 33) (by positivity)
    (by linear_combination (1/12) * sq33) (by linear_combination (-(5/132)) * sq33)
theorem A4_1_3_0_0 : A_bessel4 1 3 0 0 = 0 :=
  A_bessel4_of_pos (c := 1 * Real.sqrt 2) (by positivity)
    (by linear_combination 3 * sq2) (by linear_combination 0 * sq2)
theorem A4_1_3_0_1 : A_bessel4 1 3 0 1 = (-(1/38)) * Real.sqrt 57 :=
  A_bessel4_of_pos (c := (1/6) * Real.sqrt 57) (by positivity)
    (by linear_combination (1/12) * sq57) (by linear_combination (-(1/228)) * sq57)
theorem A4_1_3_0_2 : A_bessel4 1 3 0 2 = (-(1/10)) * Real.sqrt 15 :=
  A_bessel4_of_pos (c := (1/3) * Real.sqrt 15) (by positivity)
    (by linear_combination (1/3) * sq15) (by linear_combination (-(1/30)) * sq15)
theorem A4_1_3_0_3 : A_bessel4 1 3 0 3 = (-(1/2)) :=
  A_bessel4_of_pos (c := (3/2)) (by norm_num) (by norm_num) (by norm_num)
theorem A4_1_3_1_0 : A_bessel4 1 3 1 0 = (-(1/38)) * Real.sqrt 57 :=
  A_bessel4_of_pos (c := (1/6) * Real.sqrt 57) (by positivity)
    (by linear_combination (1/12) * sq57) (by linear_combination (-(1/228)) * sq57)
theorem A4_1_3_1_1 : A_bessel4 1 3 1 1 = (-(1/2)) :=
  A_bessel4_of_pos (c := 1) (by norm_num) (by norm_num) (by norm_num)
theorem A4_1_3_1_2 : A_bessel4 1 3 1 2 = (-(3/22)) * Real.sqrt 33 :=
  A_bessel4_of_pos (c := (1/6) * Real.sqrt 33) (by positivity)
    (by linear_combination (1/12) * sq33) (by linear_combination (-(1/44)) * sq33)
theorem A4_1_3_1_3 : A_bessel4 1 3 1 3 = (-(1/2)) * Real.sqrt 3 :=
  A_bessel4_of_pos (c := (2/3) * Real.sqrt 3) (by positivity)
    (by linear_combination (4/3) * sq3) (by linear_combination (-(1/3)) * sq3)
theorem A4_1_3_2_0 : A_bessel4 1 3 2 0 = (-(1/10)) * Real.sqrt 15 :=
  A_bessel4_of_pos (c := (1/3) * Real.sqrt 15) (by positivity)
    (by linear_combination (1/3) * sq15) (by linear_combination (-(1/30)) * sq15)
theorem A4_1_3_2_1 : A_bessel4 1 3 2 1 = (-(3/22)) * Real.sqrt 33 :=
  A_bessel4_of_pos (c := (1/6) * Real.sqrt 33) (by positivity)
    (by linear_combination (1/12) * sq33) (by linear_combination (-(1/44)) * sq33)
theorem A4_1_3_2_2 : A_bessel4 1 3 2 2 = (-(1/2)) * Real.sqrt 6 :=
  A_bessel4_of_pos (c := (1/3) * Real.sqrt 6) (by positivity)
    (by linear_combination (1/3) * sq6) (by linear_combination (-(1/6)) * sq6)
theorem A4_1_3_2_3 : A_bessel4 1 3 2 3 = (-(5/22)) * Real.sqrt 33 :=
  A_bessel4_of_pos (c := (1/6) * Real.sqrt 33) (by positivity)
    (by linear_combination (1/12) * sq33) (by linear_combination (-(5/132)) * sq33)
theorem A4_1_3_3_0 : A_bessel4 1 3 3 0 = (-(1/2)) :=
  A_bessel4_of_pos (c := (3/2)) (by norm_num) (by norm_num) (by norm_num)
theorem A4_1_3_3_1 : A_bessel4 1 3 3 1 = (-(1/2)) * Real.sqrt 3 :=
  A_bessel4_of_pos (c := (2/3) * Real.sqrt 3) (by positivity)
    (by linear_combination (4/3) * sq3) (by linear_combination (-(1/3)) * sq3)
theorem A4_1_3_3_2 : A_bessel4 1 3 3 2 = (-(5/22)) * Real.sqrt 33 :=
  A_bessel4_of_pos (c := (1/6) * Real.sqrt 33) (by positivity)
    (by linear_combination (1/12) * sq33) (by linear_combination (-(5/132)) * sq33)
theorem A4_1_3_3_3 : A_bessel4 1 3 3 3 = (-(3/2)) :=
  A_bessel4_of_pos (c := 1) (by norm_num) (by norm_num) (by norm_num)
theorem A4_2_0_0_0 : A_bessel4 2 0 0 0 = (3/2) :=
  A_bessel4_of_pos (c := 1) (by norm_num) (by norm_num) (by norm_num)
theorem A4_2_0_0_1 : A_bessel4 2 0 0 1 = (5/22) * Real.sqrt 33 :=
  A_bessel4_of_pos (c := (1/6) * Real.sqrt 33) (by positivity)
    (by linear_combination (1/12) * sq33) (by linear_combination (5/132) * sq33)
theorem A4_2_0_0_2 : A_bessel4 2 0 0 2 = (1/2) * Real.sqrt 3 :=
  A_bessel4_of_pos (c := (2/3) * Real.sqrt 3) (by positivity)
    (by linear_combination (4/3) * sq3) (by linear_combination (1/3) * sq3)
theorem A4_2_0_0_3 : A_bessel4 2 0 0 3 = (1/2) :=
  A_bessel4_of_pos (c := (3/2)) (by norm_num) (by norm_num) (by norm_num)
theorem A4_2_0_1_0 : A_bessel4 2 0 1 0 = (5/22) * Real.sqrt 33 :=
  A_bessel4_of_pos (c := (1/6) * Real.sqrt 33) (by positivity)
    (by linear_combination (1/12) * sq33) (by linear_combination (5/132) * sq33)
theorem A4_2_0_1_1 : A_bessel4 2 0 1 1 = (1/2) * Real.sqrt 6 :=
  A_bessel4_of_pos (c := (1/3) * Real.sqrt 6) (by positivity)
    (by linear_combination (1/3) * sq6) (by linear_combination (1/6) * sq6)
theorem A4_2_0_1_2 : A_bessel4 2 0 1 2 = (3/22) * Real.sqrt 33 :=
  A_bessel4_of_pos (c := (1/6) * Real.sqrt 33) (by positivity)
    (by linear_combination (1/12) * sq33) (by linear_combination (1/44) * sq33)
theorem A4_2_0_1_3 : A_bessel4 2 0 1 3 = (1/10) * Real.sqrt 15 :=
  A_bessel4_of_pos (c := (1/3) * Real.sqrt 15) (by positivity)
    (by linear_combination (1/3) * sq15) (by linear_combination (1/30) * sq15)
theorem A4_2_0_2_0 : A_bessel4 2 0 2 0 = (1/2) * Real.sqrt 3 :=
  A_bessel4_of_pos (c := (2/3) * Real.sqrt 3) (by positivity)
    (by linear_combination (4/3) * sq3) (by linear_combination (1/3) * sq3)
theorem A4_2_0_2_1 : A_bessel4 2 0 2 1 = (3/22) * Real.sqrt 33 :=
  A_bessel4_of_pos (c := (1/6) * Real.sqrt 33) (by positivity)
    (by linear_combination (1/12) * sq33) (by linear_combination (1/44) * sq33)
theorem A4_2_0_2_2 : A_bessel4 2 0 2 2 = (1/2) :=
  A_bessel4_of_pos (c := 1) (by norm_num) (by norm_num) (by norm_num)
theorem A4_2_0_2_3 : A_bessel4 2 0 2 3 = (1/38) * Real.sqrt 57 :=
  A_bessel4_of_pos (c := (1/6) * Real.sqrt 57) (by positivity)
    (by linear_combination (1/12) * sq57) (by linear_combination (1/228) * sq57)
theorem A4_2_0_3_0 : A_bessel4 2 0 3 0 = (1/2) :=
  A_bessel4_of_pos (c := (3/2)) (by norm_num) (by norm_num) (by norm_num)
theorem A4_2_0_3_1 : A_bessel4 2 0 3 1 = (1/10) * Real.sqrt 15 :=
  A_bessel4_of_pos (c := (1/3) * Real.sqrt 15) (by positivity)
    (by linear_combination (1/3) * sq15) (by linear_combination (1/30) * sq15)
theorem A4_2_0_3_2 : A_bessel4 2 0 3 2 = (1/38) * Real.sqrt 57 :=
  A_bessel4_of_pos (c := (1/6) * Real.sqrt 57) (by positivity)
    (by linear_combination (1/12) * sq57) (by linear_combination (1/228) * sq57)
theorem A4_2_0_3_3 : A_bessel4 2 0 3 3 = 0 :=
  A_bessel4_of_pos (c := 1 * Real.sqrt 2) (by positivity)
    (by linear_combination 3 * sq2) (by linear_combination 0 * sq2)
theorem A4_2_1_0_0 : A_bessel4 2 1 0 0 = (5/22) * Real.sqrt 33 :=
  A_bessel4_of_pos (c := (1/6) * Real.sqrt 33) (by positivity)
    (by linear_combination (1/12) * sq33) (by linear_combination (5/132) * sq33)
theorem A4_2_1_0_1 : A_bessel4 2 1 0 1 = (1/2) * Real.sqrt 6 :=
  A_bessel4_of_pos (c := (1/3) * Real.sqrt 6) (by positivity)
    (by linear_combination (1/3) * sq6) (by linear_combination (1/6) * sq6)
theorem A4_2_1_0_2 : A_bessel4 2 1 0 2 = (3/22) * Real.sqrt 33 :=
  A_bessel4_of_pos (c := (1/6) * Real.sqrt 33) (by positivity)
    (by linear_combination (1/12) * sq33) (by linear_combination (1/44) * sq33)
theorem A4_2_1_0_3 : A_bessel4 2 1 0 3 = (1/10) * Real.sqrt 15 :=
  A_bessel4_of_pos (c := (1/3) * Real.sqrt 15) (by positivity)
    (by linear_combination (1/3) * sq15) (by linear_combination (1/30) * sq15)
theorem A4_2_1_1_0 : A_bessel4 2 1 1 0 = (1/2) * Real.sqrt 6 :=
  A_bessel4_of_pos (c := (1/3) * Real.sqrt 6) (by positivity)
    (by linear_combination (1/3) * sq6) (by linear_combination (1/6) * sq6)
theorem A4_2_1_1_1 : A_bessel4 2 1 1 1 = (3/2) :=
  A_bessel4_of_pos (c := (1/2)) (by norm_num) (by norm_num) (by norm_num)
theorem A4_2_1_1_2 : A_bessel4 2 1 1 2 = (1/2) * Real.sqrt 3 :=
  A_bessel4_of_pos (c := (1/3) * Real.sqrt 3) (by positivity)
    (by linear_combination (1/3) * sq3) (by linear_combination (1/6) * sq3)
theorem A4_2_1_1_3 : A_bessel4 2 1 1 3 = (1/22) * Real.sqrt 33 :=
  A_bessel4_of_pos (c := (1/6) * Real.sqrt 33) (by positivity)
    (by linear_combination (1/12) * sq33) (by linear_combination (1/132) * sq33)
theorem A4_2_1_2_0 : A_bessel4 2 1 2 0 = (3/22) * Real.sqrt 33 :=
  A_bessel4_of_pos (c := (1/6) * Real.sqrt 33) (by positivity)
    (by linear_combination (1/12) * sq33) (by linear_combination (1/44) * sq33)
theorem A4_2_1_2_1 : A_bessel4 2 1 2 1 = (1/2) * Real.sqrt 3 :=
  A_bessel4_of_pos (c := (1/3) * Real.sqrt 3) (by positivity)
    (by linear_combination (1/3) * sq3) (by linear_combination (1/6) * sq3)
theorem A4_2_1_2_2 : A_bessel4 2 1 2 2 = (1/2) :=
  A_bessel4_of_pos (c := (1/2)) (by norm_num) (by norm_num) (by norm_num)
theorem A4_2_1_2_3 : A_bessel4 2 1 2 3 = 0 :=
  A_bessel4_of_pos (c := (1/3) * Real.sqrt 6) (by positivity)
    (by linear_combination (1/3) * sq6) (by linear_combination 0 * sq6)
theorem A4_2_1_3_0 : A_bessel4 2 1 3 0 = (1/10) * Real.sqrt 15 :=
  A_bessel4_of_pos (c := (1/3) * Real.sqrt 15) (by positivity)
    (by linear_combination (1/3) * sq15) (by linear_combination (1/30) * sq15)
theorem A4_2_1_3_1 : A_bessel4 2 1 3 1 = (1/22) * Real.sqrt 33 :=
  A_bessel4_of_pos (c := (1/6) * Real.sqrt 33) (by positivity)
    (by linear_combination (1/12) * sq33) (by linear_combination (1/132) * sq33)
theorem A4_2_1_3_2 : A_bessel4 2 1 3 2 = 0 :=
  A_bessel4_of_pos (c := (1/3) * Real.sqrt 6) (by positivity)
    (by linear_combination (1/3) * sq6) (by linear_combination 0 * sq6)
theorem A4_2_1_3_3 : A_bessel4 2 1 3 3 = (-(1/22)) * Real.sqrt 33 :=
  A_bessel4_of_pos (c := (1/6) * Real.sqrt 33) (by positivity)
    (by linear_combination (1/12) * sq33) (by linear_combination (-(1/132)) * sq33)
theorem A4_2_2_0_0 : A_bessel4 2 2 0 0 = (1/2) * Real.sqrt 3 :=
  A_bessel4_of_pos (c := (2/3) * Real.sqrt 3) (by positivity)
    (by linear_combination (4/3) * sq3) (by linear_combination (1/3) * sq3)
theorem A4_2_2_0_1 : A_bessel4 2 2 0 1 = (3/22) * Real.sqrt 33 :=
  A_bessel4_of_pos (c := (1/6) * Real.sqrt 33) (by positivity)
    (by linear_combination (1/12) * sq33) (by linear_combination (1/44) * sq33)
theorem A4_2_2_0_2 : A_bessel4 2 2 0 2 = (1/2) :=
  A_bessel4_of_pos (c := 1) (by norm_num) (by norm_num) (by norm_num)
theorem A4_2_2_0_3 : A_bessel4 2 2 0 3 = (1/38) * Real.sqrt 57 :=
  A_bessel4_of_pos (c := (1/6) * Real.sqrt 57) (by positivity)
    (by linear_combination (1/12) * sq57) (by linear_combination (1/228) * sq57)
theorem A4_2_2_1_0 : A_bessel4 2 2 1 0 = (3/22) * Real.sqrt 33 :=
  A_bessel4_of_pos (c := (1/6) * Real.sqrt 33) (by positivity)
    (by linear_combination (1/12) * sq33) (by linear_combination (1/44) * sq33)
theorem A4_2_2_1_1 : A_bessel4 2 2 1 1 = (1/2) * Real.sqrt 3 :=
  A_bessel4_of_pos (c := (1/3) * Real.sqrt 3) (by positivity)
    (by linear_combination (1/3) * sq3) (by linear_combination (1/6) * sq3)
theorem A4_2_2_1_2 : A_bessel4 2 2 1 2 = (1/2) :=
  A_bessel4_of_pos (c := (1/2)) (by norm_num) (by norm_num) (by norm_num)
theorem A4_2_2_1_3 : A_bessel4 2 2 1 3 = 0 :=
  A_bessel4_of_pos (c := (1/3) * Real.sqrt 6) (by positivity)
    (by linear_combination (1/3) * sq6) (by linear_combination 0 * sq6)
theorem A4_2_2_2_0 : A_bessel4 2 2 2 0 = (1/2) :=
  A_bessel4_of_pos (c := 1) (by norm_num) (by norm_num) (by norm_num)
theorem A4_2_2_2_1 : A_bessel4 2 2 2 1 = (1/2) :=
  A_bessel4_of_pos (c := (1/2)) (by norm_num) (by norm_num) (by norm_num)
theorem A4_2_2_2_2 : A_bessel4 2 2 2 2 = 0 := A_bessel4_const _
theorem A4_2_2_2_3 : A_bessel4 2 2 2 3 = (-(1/2)) :=
  A_bessel4_of_pos (c := (1/2)) (by norm_num) (by norm_num) (by norm_num)
theorem A4_2_2_3_0 : A_bessel4 2 2 3 0 = (1/38) * Real.sqrt 57 :=
  A_bessel4_of_pos (c := (1/6) * Real.sqrt 57) (by positivity)
    (by linear_combination (1/12) * sq57) (by linear_combination (1/228) * sq57)
theorem A4_2_2_3_1 : A_bessel4 2 2 3 1 = 0 :=
  A_bessel4_of_pos (c := (1/3) * Real.sqrt 6) (by positivity)
    (by linear_combination (1/3) * sq6) (by linear_combination 0 * sq6)
theorem A4_2_2_3_2 : A_bessel4 2 2 3 2 = (-(1/2)) :=
  A_bessel4_of_pos (c := (1/2)) (by norm_num) (by norm_num) (by norm_num)
theorem A4_2_2_3_3 : A_bessel4 2 2 3 3 = (-(1/2)) * Real.sqrt 3 :=
  A_bessel4_of_pos (c := (1/3) * Real.sqrt 3) (by positivity)
    (by linear_combination (1/3) * sq3) (by linear_combination (-(1/6)) * sq3)
theorem A4_2_3_0_0 : A_bessel4 2 3 0 0 = (1/2) :=
  A_bessel4_of_pos (c := (3/2)) (by norm_num) (by norm_num) (by norm_num)
theorem A4_2_3_0_1 : A_bessel4 2 3 0 1 = (1/10) * Real.sqrt 15 :=
  A_bessel4_of_pos (c := (1/3) * Real.sqrt 15) (by positivity)
    (by linear_combination (1/3) * sq15) (by linear_combination (1/30) * sq15)
theorem A4_2_3_0_2 : A_bessel4 2 3 0 2 = (1/38) * Real.sqrt 57 :=
  A_bessel4_of_pos (c := (1/6) * Real.sqrt 57) (by positivity)
    (by linear_combination (1/12) * sq57) (by linear_combination (1/228) * sq57)
theorem A4_2_3_0_3 : A_bessel4 2 3 0 3 = 0 :=
  A_bessel4_of_pos (c := 1 * Real.sqrt 2) (by positivity)
    (by linear_combination 3 * sq2) (by linear_combination 0 * sq2)
theorem A4_2_3_1_0 : A_bessel4 2 3 1 0 = (1/10) * Real.sqrt 15 :=
  A_bessel4_of_pos (c := (1/3) * Real.sqrt 15) (by positivity)
    (by linear_combination (1/3) * sq15) (by linear_combination (1/30) * sq15)
theorem A4_2_3_1_1 : A_bessel4 2 3 1 1 = (1/22) * Real.sqrt 33 :=
  A_bessel4_of_pos (c := (1/6) * Real.sqrt 33) (by positivity)
    (by linear_combination (1/12) * sq33) (by linear_combination (1/132) * sq33)
theorem A4_2_3_1_2 : A_bessel4 2 3 1 2 = 0 :=
  A_bessel4_of_pos (c := (1/3) * Real.sqrt 6) (by positivity)
    (by linear_combination (1/3) * sq6) (by linear_combination 0 * sq6)
theorem A4_2_3_1_3 : A_bessel4 2 3 1 3 = (-(1/22)) * Real.sqrt 33 :=
  A_bessel4_of_pos (c := (1/6) * Real.sqrt 33) (by positivity)
    (by linear_combination (1/12) * sq33) (by linear_combination (-(1/132)) * sq33)
theorem A4_2_3_2_0 : A_bessel4 2 3 2 0 = (1/38) * Real.sqrt 57 :=
  A_bessel4_of_pos (c := (1/6) * Real.sqrt 57) (by positivity)
    (by linear_combination (1/12) * sq57) (by linear_combination (1/228) * sq57)
theorem A4_2_3_2_1 : A_bessel4 2 3 2 1 = 0 :=
  A_bessel4_of_pos (c := (1/3) * Real.sqrt 6) (by positivity)
    (by linear_combination (1/3) * sq6) (by linear_combination 0 * sq6)
theorem A4_2_3_2_2 : A_bessel4 2 3 2 2 = (-(1/2)) :=
  A_bessel4_of_pos (c := (1/2)) (by norm_num) (by norm_num) (by norm_num)
theorem A4_2_3_2_3 : A_bessel4 2 3 2 3 = (-(1/2)) * Real.sqrt 3 :=
  A_bessel4_of_pos (c := (1/3) * Real.sqrt 3) (by positivity)
    (by linear_combination (1/3) * sq3) (by linear_combination (-(1/6)) * sq3)
theorem A4_2_3_3_0 : A_bessel4 2 3 3 0 = 0 :=
  A_bessel4_of_pos (c := 1 * Real.sqrt 2) (by positivity)
    (by linear_combination 3 * sq2) (by linear_combination 0 * sq2)
theorem A4_2_3_3_1 : A_bessel4 2 3 3 1 = (-(1/22)) * Real.sqrt 33 :=
  A_bessel4_of_pos (c := (1/6) * Real.sqrt 33) (by positivity)
    (by linear_combination (1/12) * sq33) (by linear_combination (-(1/132)) * sq33)
theorem A4_2_3_3_2 : A_bessel4 2 3 3 2 = (-(1/2)) * Real.sqrt 3 :=
  A_bessel4_of_pos (c := (1/3) * Real.sqrt 3) (by positivity)
    (by linear_combination (1/3) * sq3) (by linear_combination (-(1/6)) * sq3)
theorem A4_2_3_3_3 : A_bessel4 2 3 3 3 = (-(3/2)) :=
  A_bessel4_of_pos (c := (1/2)) (by norm_num) (by norm_num) (by norm_num)
theorem A4_3_0_0_0 : A_bessel4 3 0 0 0 = (3/2) :=
  A_bessel4_of_pos (c := (3/2)) (by norm_num) (by norm_num) (by norm_num)
theorem A4_3_0_0_1 : A_bessel4 3 0 0 1 = 1 * Real.sqrt 2 :=
  A_bessel4_of_pos (c := 1 * Real.sqrt 2) (by positivity)
    (by linear_combination 3 * sq2) (by linear_combination 1 * sq2)
theorem A4_3_0_0_2 : A_bessel4 3 0 0 2 = (7/6) :=
  A_bessel4_of_pos (c := (3/2)) (by norm_num) (by norm_num) (by norm_num)
theorem A4_3_0_0_3 : A_bessel4 3 0 0 3 = (1/2) * Real.sqrt 3 :=
  A_bessel4_of_pos (c := 1 * Real.sqrt 3) (by positivity)
    (by linear_combination 3 * sq3) (by linear_combination (1/2) * sq3)
theorem A4_3_0_1_0 : A_bessel4 3 0 1 0 = 1 * Real.sqrt 2 :=
  A_bessel4_of_pos (c := 1 * Real.sqrt 2) (by positivity)
    (by linear_combination 3 * sq2) (by linear_combination 1 * sq2)
theorem A4_3_0_1_1 : A_bessel4 3 0 1 1 = (7/38) * Real.sqrt 57 :=
  A_bessel4_of_pos (c := (1/6) * Real.sqrt 57) (by positivity)
    (by linear_combination (1/12) * sq57) (by linear_combination (7/228) * sq57)
theorem A4_3_0_1_2 : A_bessel4 3 0 1 2 = (3/10) * Real.sqrt 15 :=
  A_bessel4_of_pos (c := (1/3) * Real.sqrt 15) (by positivity)
    (by linear_combination (1/3) * sq15) (by linear_combination (1/10) * sq15)
theorem A4_3_0_1_3 : A_bessel4 3 0 1 3 = (5/6) :=
  A_bessel4_of_pos (c := (3/2)) (by norm_num) (by norm_num) (by norm_num)
theorem A4_3_0_2_0 : A_bessel4 3 0 2 0 = (7/6) :=
  A_bessel4_of_pos (c := (3/2)) (by norm_num) (by norm_num) (by norm_num)
theorem A4_3_0_2_1 : A_bessel4 3 0 2 1 = (3/10) * Real.sqrt 15 :=
  A_bessel4_of_pos (c := (1/3) * Real.sqrt 15) (by positivity)
    (by linear_combination (1/3) * sq15) (by linear_combination (1/10) * sq15)
theorem A4_3_0_2_2 : A_bessel4 3 0 2 2 = (5/38) * Real.sqrt 57 :=
  A_bessel4_of_pos (c := (1/6) * Real.sqrt 57) (by positivity)
    (by linear_combination (1/12) * sq57) (by linear_combination (5/228) * sq57)
theorem A4_3_0_2_3 : A_bessel4 3 0 2 3 = (1/2) * Real.sqrt 2 :=
  A_bessel4_of_pos (c := 1 * Real.sqrt 2) (by positivity)
    (by linear_combination 3 * sq2) (by linear_combination (1/2) * sq2)
theorem A4_3_0_3_0 : A_bessel4 3 0 3 0 = (1/2) * Real.sqrt 3 :=
  A_bessel4_of_pos (c := 1 * Real.sqrt 3) (by positivity)
    (by linear_combination 3 * sq3) (by linear_combination (1/2) * sq3)
theorem A4_3_0_3_1 : A_bessel4 3 0 3 1 = (5/6) :=
  A_bessel4_of_pos (c := (3/2)) (by norm_num) (by norm_num) (by norm_num)
theorem A4_3_0_3_2 : A_bessel4 3 0 3 2 = (1/2) * Real.sqrt 2 :=
  A_bessel4_of_pos (c := 1 * Real.sqrt 2) (by positivity)
    (by linear_combination 3 * sq2) (by linear_combination (1/2) * sq2)
theorem A4_3_0_3_3 : A_bessel4 3 0 3 3 = (1/2) :=
  A_bessel4_of_pos (c := (3/2)) (by norm_num) (by norm_num) (by norm_num)
theorem A4_3_1_0_0 : A_bessel4 3 1 0 0 = 1 * Real.sqrt 2 :=
  A_bessel4_of_pos (c := 1 * Real.sqrt 2) (by positivity)
    (by linear_combination 3 * sq2) (by linear_combination 1 * sq2)
theorem A4_3_1_0_1 : A_bessel4 3 1 0 1 = (7/38) * Real.sqrt 57 :=
  A_bessel4_of_pos (c := (1/6) * Real.sqrt 57) (by positivity)
    (by linear_combination (1/12) * sq57) (by linear_combination (7/228) * sq57)
theorem A4_3_1_0_2 : A_bessel4 3 1 0 2 = (3/10) * Real.sqrt 15 :=
  A_bessel4_of_pos (c := (1/3) * Real.sqrt 15) (by positivity)
    (by linear_combination (1/3) * sq15) (by linear_combination (1/10) * sq15)
theorem A4_3_1_0_3 : A_bessel4 3 1 0 3 = (5/6) :=
  A_bessel4_of_pos (c := (3/2)) (by norm_num) (by norm_num) (by norm_num)
theorem A4_3_1_1_0 : A_bessel4 3 1 1 0 = (7/38) * Real.sqrt 57 :=
  A_bessel4_of_pos (c := (1/6) * Real.sqrt 57) (by positivity)
    (by linear_combination (1/12) * sq57) (by linear_combination (7/228) * sq57)
theorem A4_3_1_1_1 : A_bessel4 3 1 1 1 = (3/2) :=
  A_bessel4_of_pos (c := 1) (by norm_num) (by norm_num) (by norm_num)
theorem A4_3_1_1_2 : A_bessel4 3 1 1 2 = (5/22) * Real.sqrt 33 :=
  A_bessel4_of_pos (c := (1/6) * Real.sqrt 33) (by positivity)
    (by linear_combination (1/12) * sq33) (by linear_combination (5/132) * sq33)
theorem A4_3_1_1_3 : A_bessel4 3 1 1 3 = (1/2) * Real.sqrt 3 :=
  A_bessel4_of_pos (c := (2/3) * Real.sqrt 3) (by positivity)
    (by linear_combination (4/3) * sq3) (by linear_combination (1/3) * sq3)
theorem A4_3_1_2_0 : A_bessel4 3 1 2 0 = (3/10) * Real.sqrt 15 :=
  A_bessel4_of_pos (c := (1/3) * Real.sqrt 15) (by positivity)
    (by linear_combination (1/3) * sq15) (by linear_combination (1/10) * sq15)
theorem A4_3_1_2_1 : A_bessel4 3 1 2 1 = (5/22) * Real.sqrt 33 :=
  A_bessel4_of_pos (c := (1/6) * Real.sqrt 33) (by positivity)
    (by linear_combination (1/12) * sq33) (by linear_combination (5/132) * sq33)
theorem A4_3_1_2_2 : A_bessel4 3 1 2 2 = (1/2) * Real.sqrt 6 :=
  A_bessel4_of_pos (c := (1/3) * Real.sqrt 6) (by positivity)
    (by linear_combination (1/3) * sq6) (by linear_combination (1/6) * sq6)
theorem A4_3_1_2_3 : A_bessel4 3 1 2 3 = (3/22) * Real.sqrt 33 :=
  A_bessel4_of_pos (c := (1/6) * Real.sqrt 33) (by positivity)
    (by linear_combination (1/12) * sq33) (by linear_combination (1/44) * sq33)
theorem A4_3_1_3_0 : A_bessel4 3 1 3 0 = (5/6) :=
  A_bessel4_of_pos (c := (3/2)) (by norm_num) (by norm_num) (by norm_num)
theorem A4_3_1_3_1 : A_bessel4 3 1 3 1 = (1/2) * Real.sqrt 3 :=
  A_bessel4_of_pos (c := (2/3) * Real.sqrt 3) (by positivity)
    (by linear_combination (4/3) * sq3) (by linear_combination (1/3) * sq3)
theorem A4_3_1_3_2 : A_bessel4 3 1 3 2 = (3/22) * Real.sqrt 33 :=
  A_bessel4_of_pos (c := (1/6) * Real.sqrt 33) (by positivity)
    (by linear_combination (1/12) * sq33) (by linear_combination (1/44) * sq33)
theorem A4_3_1_3_3 : A_bessel4 3 1 3 3 = (1/2) :=
  A_bessel4_of_pos (c := 1) (by norm_num) (by norm_num) (by norm_num)
theorem A4_3_2_0_0 : A_bessel4 3 2 0 0 = (7/6) :=
  A_bessel4_of_pos (c := (3/2)) (by norm_num) (by norm_num) (by norm_num)
theorem A4_3_2_0_1 : A_bessel4 3 2 0 1 = (3/10) * Real.sqrt 15 :=
  A_bessel4_of_pos (c := (1/3) * Real.sqrt 15) (by positivity)
    (by linear_combination (1/3) * sq15) (by linear_combination (1/10) * sq15)
theorem A4_3_2_0_2 : A_bessel4 3 2 0 2 = (5/38) * Real.sqrt 57 :=
  A_bessel4_of_pos (c := (1/6) * Real.sqrt 57) (by positivity)
    (by linear_combination (1/12) * sq57) (by linear_combination (5/228) * sq57)
theorem A4_3_2_0_3 : A_bessel4 3 2 0 3 = (1/2) * Real.sqrt 2 :=
  A_bessel4_of_pos (c := 1 * Real.sqrt 2) (by positivity)
    (by linear_combination 3 * sq2) (by linear_combination (1/2) * sq2)
theorem A4_3_2_1_0 : A_bessel4 3 2 1 0 = (3/10) * Real.sqrt 15 :=
  A_bessel4_of_pos (c := (1/3) * Real.sqrt 15) (by positivity)
    (by linear_combination (1/3) * sq15) (by linear_combination (1/10) * sq15)
theorem A4_3_2_1_1 : A_bessel4 3 2 1 1 = (5/22) * Real.sqrt 33 :=
  A_bessel4_of_pos (c := (1/6) * Real.sqrt 33) (by positivity)
    (by linear_combination (1/12) * sq33) (by linear_combination (5/132) * sq33)
theorem A4_3_2_1_2 : A_bessel4 3 2 1 2 = (1/2) * Real.sqrt 6 :=
  A_bessel4_of_pos (c := (1/3) * Real.sqrt 6) (by positivity)
    (by linear_combination (1/3) * sq6) (by linear_combination (1/6) * sq6)
theorem A4_3_2_1_3 : A_bessel4 3 2 1 3 = (3/22) * Real.sqrt 33 :=
  A_bessel4_of_pos (c := (1/6) * Real.sqrt 33) (by positivity)
    (by linear_combination (1/12) * sq33) (by linear_combination (1/44) * sq33)
theorem A4_3_2_2_0 : A_bessel4 3 2 2 0 = (5/38) * Real.sqrt 57 :=
  A_bessel4_of_pos (c := (1/6) * Real.sqrt 57) (by positivity)
    (by linear_combination (1/12) * sq57) (by linear_combination (5/228) * sq57)
theorem A4_3_2_2_1 : A_bessel4 3 2 2 1 = (1/2) * Real.sqrt 6 :=
  A_bessel4_of_pos (c := (1/3) * Real.sqrt 6) (by positivity)
    (by linear_combination (1/3) * sq6) (by linear_combination (1/6) * sq6)
theorem A4_3_2_2_2 : A_bessel4 3 2 2 2 = (3/2) :=
  A_bessel4_of_pos (c := (1/2)) (by norm_num) (by norm_num) (by norm_num)
theorem A4_3_2_2_3 : A_bessel4 3 2 2 3 = (1/2) * Real.sqrt 3 :=
  A_bessel4_of_pos (c := (1/3) * Real.sqrt 3) (by positivity)
    (by linear_combination (1/3) * sq3) (by linear_combination (1/6) * sq3)
theorem A4_3_2_3_0 : A_bessel4 3 2 3 0 = (1/2) * Real.sqrt 2 :=
  A_bessel4_of_pos (c := 1 * Real.sqrt 2) (by positivity)
    (by linear_combination 3 * sq2) (by linear_combination (1/2) * sq2)
theorem A4_3_2_3_1 : A_bessel4 3 2 3 1 = (3/22) * Real.sqrt 33 :=
  A_bessel4_of_pos (c := (1/6) * Real.sqrt 33) (by positivity)
    (by linear_combination (1/12) * sq33) (by linear_combination (1/44) * sq33)
theorem A4_3_2_3_2 : A_bessel4 3 2 3 2 = (1/2) * Real.sqrt 3 :=
  A_bessel4_of_pos (c := (1/3) * Real.sqrt 3) (by positivity)
    (by linear_combination (1/3) * sq3) (by linear_combination (1/6) * sq3)
theorem A4_3_2_3_3 : A_bessel4 3 2 3 3 = (1/2) :=
  A_bessel4_of_pos (c := (1/2)) (by norm_num) (by norm_num) (by norm_num)
theorem A4_3_3_0_0 : A_bessel4 3 3 0 0 = (1/2) * Real.sqrt 3 :=
  A_bessel4_of_pos (c := 1 * Real.sqrt 3) (by positivity)
    (by linear_combination 3 * sq3) (by linear_combination (1/2) * sq3)
theorem A4_3_3_0_1 : A_bessel4 3 3 0 1 = (5/6) :=
  A_bessel4_of_pos (c := (3/2)) (by norm_num) (by norm_num) (by norm_num)
theorem A4_3_3_0_2 : A_bessel4 3 3 0 2 = (1/2) * Real.sqrt 2 :=
  A_bessel4_of_pos (c := 1 * Real.sqrt 2) (by positivity)
    (by linear_combination 3 * sq2) (by linear_combination (1/2) * sq2)
theorem A4_3_3_0_3 : A_bessel4 3 3 0 3 = (1/2) :=
  A_bessel4_of_pos (c := (3/2)) (by norm_num) (by norm_num) (by norm_num)
theorem A4_3_3_1_0 : A_bessel4 3 3 1 0 = (5/6) :=
  A_bessel4_of_pos (c := (3/2)) (by norm_num) (by norm_num) (by norm_num)
theorem A4_3_3_1_1 : A_bessel4 3 3 1 1 = (1/2) * Real.sqrt 3 :=
  A_bessel4_of_pos (c := (2/3) * Real.sqrt 3) (by positivity)
    (by linear_combination (4/3) * sq3) (by linear_combination (1/3) * sq3)
theorem A4_3_3_1_2 : A_bessel4 3 3 1 2 = (3/22) * Real.sqrt 33 :=
  A_bessel4_of_pos (c := (1/6) * Real.sqrt 33) (by positivity)
    (by linear_combination (1/12) * sq33) (by linear_combination (1/44) * sq33)
theorem A4_3_3_1_3 : A_bessel4 3 3 1 3 = (1/2) :=
  A_bessel4_of_pos (c := 1) (by norm_num) (by norm_num) (by norm_num)
theorem A4_3_3_2_0 : A_bessel4 3 3 2 0 = (1/2) * Real.sqrt 2 :=
  A_bessel4_of_pos (c := 1 * Real.sqrt 2) (by positivity)
    (by linear_combination 3 * sq2) (by linear_combination (1/2) * sq2)
theorem A4_3_3_2_1 : A_bessel4 3 3 2 1 = (3/22) * Real.sqrt 33 :=
  A_bessel4_of_pos (c := (1/6) * Real.sqrt 33) (by positivity)
    (by linear_combination (1/12) * sq33) (by linear_combination (1/44) * sq33)
theorem A4_3_3_2_2 : A_bessel4 3 3 2 2 = (1/2) * Real.sqrt 3 :=
  A_bessel4_of_pos (c := (1/3) * Real.sqrt 3) (by positivity)
    (by linear_combination (1/3) * sq3) (by linear_combination (1/6) * sq3)
theorem A4_3_3_2_3 : A_bessel4 3 3 2 3 = (1/2) :=
  A_bessel4_of_pos (c := (1/2)) (by norm_num) (by norm_num) (by norm_num)
theorem A4_3_3_3_0 : A_bessel4 3 3 3 0 = (1/2) :=
  A_bessel4_of_pos (c := (3/2)) (by norm_num) (by norm_num) (by norm_num)
theorem A4_3_3_3_1 : A_bessel4 3 3 3 1 = (1/2) :=
  A_bessel4_of_pos (c := 1) (by norm_num) (by norm_num) (by norm_num)
theorem A4_3_3_3_2 : A_bessel4 3 3 3 2 = (1/2) :=
  A_bessel4_of_pos (c := (1/2)) (by norm_num) (by norm_num) (by norm_num)
theorem A4_3_3_3_3 : A_bessel4 3 3 3 3 = 0 := A_bessel4_const _

/-- Closed form of `μ4 · 0` as a polynomial in the four outcome probabilities. -/
def Q4_0 (p0 p1 p2 p3 : ℝ) : ℝ :=
    ((-(3/2))) * p0 ^ 2 * p1
    + ((-(3/2))) * p0 ^ 2 * p2
    + ((-(3/2))) * p0 ^ 2 * p3
    + ((-(3/2)) * Real.sqrt 3) * p0 * p1 ^ 2
    + ((-(9/11)) * Real.sqrt 33) * p0 * p1 * p2
    + ((-3) * Real.sqrt 2) * p0 * p1 * p3
    + ((-(3/2)) * Real.sqrt 3) * p0 * p2 ^ 2
    + ((-5)) * p0 * p2 * p3
    + ((-(3/2)) * Real.sqrt 3) * p0 * p3 ^ 2
    + ((-(3/2))) * p1 ^ 3
    + ((-(3/2)) * Real.sqrt 6) * p1 ^ 2 * p2
    + ((-(15/38)) * Real.sqrt 57) * p1 ^ 2 * p3
    + ((-(15/22)) * Real.sqrt 33) * p1 * p2 ^ 2
    + ((-(9/5)) * Real.sqrt 15) * p1 * p2 * p3
    + ((-(7/2))) * p1 * p3 ^ 2
    + ((-(3/2))) * p2 ^ 3
    + ((-(21/38)) * Real.sqrt 57) * p2 ^ 2 * p3
    + ((-3) * Real.sqrt 2) * p2 * p3 ^ 2
    + ((-(3/2))) * p3 ^ 3

/-- Closed form of `μ4 · 1` as a polynomial in the four outcome probabilities. -/
def Q4_1 (p0 p1 p2 p3 : ℝ) : ℝ :=
    ((3/2)) * p0 ^ 3
    + ((3/2) * Real.sqrt 3) * p0 ^ 2 * p1
    + ((3/22) * Real.sqrt 33) * p0 ^ 2 * p2
    + ((3/2)) * p0 * p1 ^ 2
    + ((-(3/19)) * Real.sqrt 57) * p0 * p1 * p3
    + ((-(3/22)) * Real.sqrt 33) * p0 * p2 ^ 2
    + ((-(3/5)) * Real.sqrt 15) * p0 * p2 * p3
    + ((-(3/2))) * p0 * p3 ^ 2
    + ((-(3/2))) * p1 ^ 2 * p2
    + ((-(3/2))) * p1 ^ 2 * p3
    + ((-(3/2)) * Real.sqrt 3) * p1 * p2 ^ 2
    + ((-(9/11)) * Real.sqrt 33) * p1 * p2 * p3
    + ((-(3/2)) * Real.sqrt 3) * p1 * p3 ^ 2
    + ((-(3/2))) * p2 ^ 3
    + ((-(3/2)) * Real.sqrt 6) * p2 ^ 2 * p3
    + ((-(15/22)) * Real.sqrt 33) * p2 * p3 ^ 2
    + ((-(3/2))) * p3 ^ 3

/-- Closed form of `μ4 · 2` as a polynomial in the four outcome probabilities. -/
def Q4_2 (p0 p1 p2 p3 : ℝ) : ℝ :=
    ((3/2)) * p0 ^ 3
    + ((15/22) * Real.sqrt 33) * p0 ^ 2 * p1
    + ((3/2) * Real.sqrt 3) * p0 ^ 2 * p2
    + ((3/2)) * p0 ^ 2 * p3
    + ((3/2) * Real.sqrt 6) * p0 * p1 ^ 2
    + ((9/11) * Real.sqrt 33) * p0 * p1 * p2
    + ((3/5) * Real.sqrt 15) * p0 * p1 * p3
    + ((3/2)) * p0 * p2 ^ 2
    + ((3/19) * Real.sqrt 57) * p0 * p2 * p3
    + ((3/2)) * p1 ^ 3
    + ((3/2) * Real.sqrt 3) * p1 ^ 2 * p2
    + ((3/22) * Real.sqrt 33) * p1 ^ 2 * p3
    + ((3/2)) * p1 * p2 ^ 2
    + ((-(3/22)) * Real.sqrt 33) * p1 * p3 ^ 2
    + ((-(3/2))) * p2 ^ 2 * p3
    + ((-(3/2)) * Real.sqrt 3) * p2 * p3 ^ 2
    + ((-(3/2))) * p3 ^ 3

/-- Closed form of `μ4 · 3` as a polynomial in the four outcome probabilities. -/
def Q4_3 (p0 p1 p2 p3 : ℝ) : ℝ :=
    ((3/2)) * p0 ^ 3
    + (3 * Real.sqrt 2) * p0 ^ 2 * p1
    + ((7/2)) * p0 ^ 2 * p2
    + ((3/2) * Real.sqrt 3) * p0 ^ 2 * p3
    + ((21/38) * Real.sqrt 57) * p0 * p1 ^ 2
    + ((9/5) * Real.sqrt 15) * p0 * p1 * p2
    + (5) * p0 * p1 * p3
    + ((15/38) * Real.sqrt 57) * p0 * p2 ^ 2
    + (3 * Real.sqrt 2) * p0 * p2 * p3
    + ((3/2)) * p0 * p3 ^ 2
    + ((3/2)) * p1 ^ 3
    + ((15/22) * Real.sqrt 33) * p1 ^ 2 * p2
    + ((3/2) * Real.sqrt 3) * p1 ^ 2 * p3
    + ((3/2) * Real.sqrt 6) * p1 * p2 ^ 2
    + ((9/11) * Real.sqrt 33) * p1 * p2 * p3
    + ((3/2)) * p1 * p3 ^ 2
    + ((3/2)) * p2 ^ 3
    + ((3/2) * Real.sqrt 3) * p2 ^ 2 * p3
    + ((3/2)) * p2 * p3 ^ 2

theorem μ4_eq_0 (x : Fin 3 → ℝ) :
    μ4 x 0 = Q4_0 (x 0) (x 1) (x 2) (1 - x 0 - x 1 - x 2) := by
  simp only [μ4, Q4_0, Fin.sum_univ_four, pSimplex3_zero, pSimplex3_one, pSimplex3_two,
    pSimplex3_three, R4_zero, R4_one, R4_two, R4_three,
    A4_0_0_0_0, A4_0_0_0_1, A4_0_0_0_2, A4_0_0_0_3, A4_0_0_1_0, A4_0_0_1_1, A4_0_0_1_2,
    A4_0_0_1_3, A4_0_0_2_0, A4_0_0_2_1, A4_0_0_2_2, A4_0_0_2_3, A4_0_0_3_0, A4_0_0_3_1,
    A4_0_0_3_2, A4_0_0_3_3, A4_0_1_0_0, A4_0_1_0_1, A4_0_1_0_2, A4_0_1_0_3, A4_0_1_1_0,
    A4_0_1_1_1, A4_0_1_1_2, A4_0_1_1_3, A4_0_1_2_0, A4_0_1_2_1, A4_0_1_2_2, A4_0_1_2_3,
    A4_0_1_3_0, A4_0_1_3_1, A4_0_1_3_2, A4_0_1_3_3, A4_0_2_0_0, A4_0_2_0_1, A4_0_2_0_2,
    A4_0_2_0_3, A4_0_2_1_0, A4_0_2_1_1, A4_0_2_1_2, A4_0_2_1_3, A4_0_2_2_0, A4_0_2_2_1,
    A4_0_2_2_2, A4_0_2_2_3, A4_0_2_3_0, A4_0_2_3_1, A4_0_2_3_2, A4_0_2_3_3, A4_0_3_0_0,
    A4_0_3_0_1, A4_0_3_0_2, A4_0_3_0_3, A4_0_3_1_0, A4_0_3_1_1, A4_0_3_1_2, A4_0_3_1_3,
    A4_0_3_2_0, A4_0_3_2_1, A4_0_3_2_2, A4_0_3_2_3, A4_0_3_3_0, A4_0_3_3_1, A4_0_3_3_2,
    A4_0_3_3_3]
  ring

theorem μ4_eq_1 (x : Fin 3 → ℝ) :
    μ4 x 1 = Q4_1 (x 0) (x 1) (x 2) (1 - x 0 - x 1 - x 2) := by
  simp only [μ4, Q4_1, Fin.sum_univ_four, pSimplex3_zero, pSimplex3_one, pSimplex3_two,
    pSimplex3_three, R4_zero, R4_one, R4_two, R4_three,
    A4_1_0_0_0, A4_1_0_0_1, A4_1_0_0_2, A4_1_0_0_3, A4_1_0_1_0, A4_1_0_1_1, A4_1_0_1_2,
    A4_1_0_1_3, A4_1_0_2_0, A4_1_0_2_1, A4_1_0_2_2, A4_1_0_2_3, A4_1_0_3_0, A4_1_0_3_1,
    A4_1_0_3_2, A4_1_0_3_3, A4_1_1_0_0, A4_1_1_0_1, A4_1_1_0_2, A4_1_1_0_3, A4_1_1_1_0,
    A4_1_1_1_1, A4_1_1_1_2, A4_1_1_1_3, A4_1_1_2_0, A4_1_1_2_1, A4_1_1_2_2, A4_1_1_2_3,
    A4_1_1_3_0, A4_1_1_3_1, A4_1_1_3_2, A4_1_1_3_3, A4_1_2_0_0, A4_1_2_0_1, A4_1_2_0_2,
    A4_1_2_0_3, A4_1_2_1_0, A4_1_2_1_1, A4_1_2_1_2, A4_1_2_1_3, A4_1_2_2_0, A4_1_2_2_1,
    A4_1_2_2_2, A4_1_2_2_3, A4_1_2_3_0, A4_1_2_3_1, A4_1_2_3_2, A4_1_2_3_3, A4_1_3_0_0,
    A4_1_3_0_1, A4_1_3_0_2, A4_1_3_0_3, A4_1_3_1_0, A4_1_3_1_1, A4_1_3_1_2, A4_1_3_1_3,
    A4_1_3_2_0, A4_1_3_2_1, A4_1_3_2_2, A4_1_3_2_3, A4_1_3_3_0, A4_1_3_3_1, A4_1_3_3_2,
    A4_1_3_3_3]
  ring

theorem μ4_eq_2 (x : Fin 3 → ℝ) :
    μ4 x 2 = Q4_2 (x 0) (x 1) (x 2) (1 - x 0 - x 1 - x 2) := by
  simp only [μ4, Q4_2, Fin.sum_univ_four, pSimplex3_zero, pSimplex3_one, pSimplex3_two,
    pSimplex3_three, R4_zero, R4_one, R4_two, R4_three,
    A4_2_0_0_0, A4_2_0_0_1, A4_2_0_0_2, A4_2_0_0_3, A4_2_0_1_0, A4_2_0_1_1, A4_2_0_1_2,
    A4_2_0_1_3, A4_2_0_2_0, A4_2_0_2_1, A4_2_0_2_2, A4_2_0_2_3, A4_2_0_3_0, A4_2_0_3_1,
    A4_2_0_3_2, A4_2_0_3_3, A4_2_1_0_0, A4_2_1_0_1, A4_2_1_0_2, A4_2_1_0_3, A4_2_1_1_0,
    A4_2_1_1_1, A4_2_1_1_2, A4_2_1_1_3, A4_2_1_2_0, A4_2_1_2_1, A4_2_1_2_2, A4_2_1_2_3,
    A4_2_1_3_0, A4_2_1_3_1, A4_2_1_3_2, A4_2_1_3_3, A4_2_2_0_0, A4_2_2_0_1, A4_2_2_0_2,
    A4_2_2_0_3, A4_2_2_1_0, A4_2_2_1_1, A4_2_2_1_2, A4_2_2_1_3, A4_2_2_2_0, A4_2_2_2_1,
    A4_2_2_2_2, A4_2_2_2_3, A4_2_2_3_0, A4_2_2_3_1, A4_2_2_3_2, A4_2_2_3_3, A4_2_3_0_0,
    A4_2_3_0_1, A4_2_3_0_2, A4_2_3_0_3, A4_2_3_1_0, A4_2_3_1_1, A4_2_3_1_2, A4_2_3_1_3,
    A4_2_3_2_0, A4_2_3_2_1, A4_2_3_2_2, A4_2_3_2_3, A4_2_3_3_0, A4_2_3_3_1, A4_2_3_3_2,
    A4_2_3_3_3]
  ring

theorem μ4_eq_3 (x : Fin 3 → ℝ) :
    μ4 x 3 = Q4_3 (x 0) (x 1) (x 2) (1 - x 0 - x 1 - x 2) := by
  simp only [μ4, Q4_3, Fin.sum_univ_four, pSimplex3_zero, pSimplex3_one, pSimplex3_two,
    pSimplex3_three, R4_zero, R4_one, R4_two, R4_three,
    A4_3_0_0_0, A4_3_0_0_1, A4_3_0_0_2, A4_3_0_0_3, A4_3_0_1_0, A4_3_0_1_1, A4_3_0_1_2,
    A4_3_0_1_3, A4_3_0_2_0, A4_3_0_2_1, A4_3_0_2_2, A4_3_0_2_3, A4_3_0_3_0, A4_3_0_3_1,
    A4_3_0_3_2, A4_3_0_3_3, A4_3_1_0_0, A4_3_1_0_1, A4_3_1_0_2, A4_3_1_0_3, A4_3_1_1_0,
    A4_3_1_1_1, A4_3_1_1_2, A4_3_1_1_3, A4_3_1_2_0, A4_3_1_2_1, A4_3_1_2_2, A4_3_1_2_3,
    A4_3_1_3_0, A4_3_1_3_1, A4_3_1_3_2, A4_3_1_3_3, A4_3_2_0_0, A4_3_2_0_1, A4_3_2_0_2,
    A4_3_2_0_3, A4_3_2_1_0, A4_3_2_1_1, A4_3_2_1_2, A4_3_2_1_3, A4_3_2_2_0, A4_3_2_2_1,
    A4_3_2_2_2, A4_3_2_2_3, A4_3_2_3_0, A4_3_2_3_1, A4_3_2_3_2, A4_3_2_3_3, A4_3_3_0_0,
    A4_3_3_0_1, A4_3_3_0_2, A4_3_3_0_3, A4_3_3_1_0, A4_3_3_1_1, A4_3_3_1_2, A4_3_3_1_3,
    A4_3_3_2_0, A4_3_3_2_1, A4_3_3_2_2, A4_3_3_2_3, A4_3_3_3_0, A4_3_3_3_1, A4_3_3_3_2,
    A4_3_3_3_3]
  ring

theorem ω4_line_0_0 (t : ℝ) :
    ω4_comp (xUnif + t • Pi.single 0 1) 0
      = ((-(35/64)) + (-(3/16)) * Real.sqrt 2 + (-(9/64)) * Real.sqrt 3 + (-(3/64)) * Real.sqrt 6 + (-(9/160)) * Real.sqrt 15 + (-(3/64)) * Real.sqrt 33 + (-(9/304)) * Real.sqrt 57) + (0) * t
        + ((-(9/4)) + (3/4) * Real.sqrt 3) * t ^ 2 + (0) * t ^ 3 := by
  rw [ω4_comp_0, μ4_eq_0, μ4_eq_3]
  simp only [xUnif_line_0_0, xUnif_line_0_1, xUnif_line_0_2, Q4_0, Q4_3]
  ring

theorem ω4_line_0_1 (t : ℝ) :
    ω4_comp (xUnif + t • Pi.single 1 1) 0
      = ((-(35/64)) + (-(3/16)) * Real.sqrt 2 + (-(9/64)) * Real.sqrt 3 + (-(3/64)) * Real.sqrt 6 + (-(9/160)) * Real.sqrt 15 + (-(3/64)) * Real.sqrt 33 + (-(9/304)) * Real.sqrt 57) + ((23/32) + (3/8) * Real.sqrt 2 + (3/32) * Real.sqrt 3 + (-(9/32)) * Real.sqrt 6 + (-(9/80)) * Real.sqrt 15 + (-(63/352)) * Real.sqrt 33 + (-(9/152)) * Real.sqrt 57) * t
        + ((-(13/8)) + (-(3/8)) * Real.sqrt 3 + (-(3/8)) * Real.sqrt 6 + (9/20) * Real.sqrt 15 + (3/88) * Real.sqrt 33 + (-(3/76)) * Real.sqrt 57) * t ^ 2 + ((-(13/2)) + (3/2) * Real.sqrt 3 + (15/38) * Real.sqrt 57) * t ^ 3 := by
  rw [ω4_comp_0, μ4_eq_0, μ4_eq_3]
  simp only [xUnif_line_1_0, xUnif_line_1_1, xUnif_line_1_2, Q4_0, Q4_3]
  ring

theorem ω4_line_0_2 (t : ℝ) :
    ω4_comp (xUnif + t • Pi.single 2 1) 0
      = ((-(35/64)) + (-(3/16)) * Real.sqrt 2 + (-(9/64)) * Real.sqrt 3 + (-(3/64)) * Real.sqrt 6 + (-(9/160)) * Real.sqrt 15 + (-(3/64)) * Real.sqrt 33 + (-(9/304)) * Real.sqrt 57) + ((23/32) + (3/8) * Real.sqrt 2 + (3/32) * Real.sqrt 3 + (-(9/32)) * Real.sqrt 6 + (-(9/80)) * Real.sqrt 15 + (-(63/352)) * Real.sqrt 33 + (-(9/152)) * Real.sqrt 57) * t
        + ((-(27/8)) + (3/2) * Real.sqrt 2 + (-(3/8)) * Real.sqrt 3 + (-(3/8)) * Real.sqrt 6 + (9/20) * Real.sqrt 15 + (3/88) * Real.sqrt 33 + (3/76) * Real.sqrt 57) * t ^ 2 + ((-3) + (-3) * Real.sqrt 2 + (3/2) * Real.sqrt 3 + (21/38) * Real.sqrt 57) * t ^ 3 := by
  rw [ω4_comp_0, μ4_eq_0, μ4_eq_3]
  simp only [xUnif_line_2_0, xUnif_line_2_1, xUnif_line_2_2, Q4_0, Q4_3]
  ring

theorem ω4_line_1_0 (t : ℝ) :
    ω4_comp (xUnif + t • Pi.single 0 1) 1
      = ((-(11/32)) + (-(3/32)) * Real.sqrt 2 + (-(3/32)) * Real.sqrt 3 + (-(3/64)) * Real.sqrt 6 + (-(3/80)) * Real.sqrt 15 + (-(3/64)) * Real.sqrt 33 + (-(21/1216)) * Real.sqrt 57) + ((19/32) + (-(3/8)) * Real.sqrt 2 + (15/32) * Real.sqrt 3 + (3/32) * Real.sqrt 6 + (-(9/80)) * Real.sqrt 15 + (69/352) * Real.sqrt 33 + (-(9/152)) * Real.sqrt 57) * t
        + ((-(3/4)) + (3/8) * Real.sqrt 3 + (3/20) * Real.sqrt 15 + (-(3/22)) * Real.sqrt 33 + (3/76) * Real.sqrt 57) * t ^ 2 + ((-(3/2)) + (3/2) * Real.sqrt 3) * t ^ 3 := by
  rw [ω4_comp_1, μ4_eq_1, μ4_eq_3]
  simp only [xUnif_line_0_0, xUnif_line_0_1, xUnif_line_0_2, Q4_1, Q4_3]
  ring

theorem ω4_line_1_1 (t : ℝ) :
    ω4_comp (xUnif + t • Pi.single 1 1) 1
      = ((-(11/32)) + (-(3/32)) * Real.sqrt 2 + (-(3/32)) * Real.sqrt 3 + (-(3/64)) * Real.sqrt 6 + (-(3/80)) * Real.sqrt 15 + (-(3/64)) * Real.sqrt 33 + (-(21/1216)) * Real.sqrt 57) + ((9/16) + (3/16) * Real.sqrt 3 + (-(3/40)) * Real.sqrt 15 + (-(21/304)) * Real.sqrt 57) * t
        + ((-(11/8)) + (3/4) * Real.sqrt 3 + (3/44) * Real.sqrt 33 + (-(15/152)) * Real.sqrt 57) * t ^ 2 + (0) * t ^ 3 := by
  rw [ω4_comp_1, μ4_eq_1, μ4_eq_3]
  simp only [xUnif_line_1_0, xUnif_line_1_1, xUnif_line_1_2, Q4_1, Q4_3]
  ring

theorem ω4_line_1_2 (t : ℝ) :
    ω4_comp (xUnif + t • Pi.single 2 1) 1
      = ((-(11/32)) + (-(3/32)) * Real.sqrt 2 + (-(3/32)) * Real.sqrt 3 + (-(3/64)) * Real.sqrt 6 + (-(3/80)) * Real.sqrt 15 + (-(3/64)) * Real.sqrt 33 + (-(21/1216)) * Real.sqrt 57) + ((15/32) + (3/32) * Real.sqrt 3 + (-(9/32)) * Real.sqrt 6 + (-(9/80)) * Real.sqrt 15 + (-(3/352)) * Real.sqrt 33 + (-(3/76)) * Real.sqrt 57) * t
        + ((-(33/8)) + (3/4) * Real.sqrt 2 + (-(3/8)) * Real.sqrt 3 + (3/20) * Real.sqrt 15 + (6/11) * Real.sqrt 33 + (-(15/152)) * Real.sqrt 57) * t ^ 2 + ((-3) + (3/2) * Real.sqrt 3 + (3/2) * Real.sqrt 6 + (-(15/22)) * Real.sqrt 33) * t ^ 3 := by
  rw [ω4_comp_1, μ4_eq_1, μ4_eq_3]
  simp only [xUnif_line_2_0, xUnif_line_2_1, xUnif_line_2_2, Q4_1, Q4_3]
  ring

theorem ω4_line_2_0 (t : ℝ) :
    ω4_comp (xUnif + t • Pi.single 0 1) 2
      = ((-(13/64)) + (-(3/32)) * Real.sqrt 2 + (-(3/64)) * Real.sqrt 3 + (-(3/160)) * Real.sqrt 15 + (-(15/1216)) * Real.sqrt 57) + ((19/32) + (-(3/8)) * Real.sqrt 2 + (15/32) * Real.sqrt 3 + (3/32) * Real.sqrt 6 + (-(9/80)) * Real.sqrt 15 + (69/352) * Real.sqrt 33 + (-(9/152)) * Real.sqrt 57) * t
        + ((-(3/2)) + (3/8) * Real.sqrt 3 + (-(3/20)) * Real.sqrt 15 + (3/22) * Real.sqrt 33 + (-(3/76)) * Real.sqrt 57) * t ^ 2 + ((-(3/2)) + (3/2) * Real.sqrt 3) * t ^ 3 := by
  rw [ω4_comp_2, μ4_eq_2, μ4_eq_3]
  simp only [xUnif_line_0_0, xUnif_line_0_1, xUnif_line_0_2, Q4_2, Q4_3]
  ring

theorem ω4_line_2_1 (t : ℝ) :
    ω4_comp (xUnif + t • Pi.single 1 1) 2
      = ((-(13/64)) + (-(3/32)) * Real.sqrt 2 + (-(3/64)) * Real.sqrt 3 + (-(3/160)) * Real.sqrt 15 + (-(15/1216)) * Real.sqrt 57) + ((27/32) + (15/32) * Real.sqrt 3 + (3/32) * Real.sqrt 6 + (-(9/80)) * Real.sqrt 15 + (9/352) * Real.sqrt 33 + (-(3/38)) * Real.sqrt 57) * t
        + ((-(1/4)) + (3/8) * Real.sqrt 3 + (3/8) * Real.sqrt 6 + (-(3/20)) * Real.sqrt 15 + (3/88) * Real.sqrt 33 + (-(21/152)) * Real.sqrt 57) * t ^ 2 + ((3/2) * Real.sqrt 3 + (-(3/11)) * Real.sqrt 33) * t ^ 3 := by
  rw [ω4_comp_2, μ4_eq_2, μ4_eq_3]
  simp only [xUnif_line_1_0, xUnif_line_1_1, xUnif_line_1_2, Q4_2, Q4_3]
  ring

theorem ω4_line_2_2 (t : ℝ) :
    ω4_comp (xUnif + t • Pi.single 2 1) 2
      = ((-(13/64)) + (-(3/32)) * Real.sqrt 2 + (-(3/64)) * Real.sqrt 3 + (-(3/160)) * Real.sqrt 15 + (-(15/1216)) * Real.sqrt 57) + ((3/4) + (3/8) * Real.sqrt 3 + (-(3/16)) * Real.sqrt 6 + (-(3/20)) * Real.sqrt 15 + (3/176) * Real.sqrt 33 + (-(15/304)) * Real.sqrt 57) * t
        + ((-(3/2)) + (3/4) * Real.sqrt 2 + (3/4) * Real.sqrt 3 + (-(3/8)) * Real.sqrt 6 + (15/88) * Real.sqrt 33 + (-(21/152)) * Real.sqrt 57) * t ^ 2 + (0) * t ^ 3 := by
  rw [ω4_comp_2, μ4_eq_2, μ4_eq_3]
  simp only [xUnif_line_2_0, xUnif_line_2_1, xUnif_line_2_2, Q4_2, Q4_3]
  ring

theorem ω4_comp_xUnif_0 : ω4_comp xUnif 0 = (-(35/64)) + (-(3/16)) * Real.sqrt 2 + (-(9/64)) * Real.sqrt 3 + (-(3/64)) * Real.sqrt 6 + (-(9/160)) * Real.sqrt 15 + (-(3/64)) * Real.sqrt 33 + (-(9/304)) * Real.sqrt 57 := by
  simpa using ω4_line_0_0 0

theorem ω4_comp_xUnif_1 : ω4_comp xUnif 1 = (-(11/32)) + (-(3/32)) * Real.sqrt 2 + (-(3/32)) * Real.sqrt 3 + (-(3/64)) * Real.sqrt 6 + (-(3/80)) * Real.sqrt 15 + (-(3/64)) * Real.sqrt 33 + (-(21/1216)) * Real.sqrt 57 := by
  simpa using ω4_line_1_0 0

theorem ω4_comp_xUnif_2 : ω4_comp xUnif 2 = (-(13/64)) + (-(3/32)) * Real.sqrt 2 + (-(3/64)) * Real.sqrt 3 + (-(3/160)) * Real.sqrt 15 + (-(15/1216)) * Real.sqrt 57 := by
  simpa using ω4_line_2_0 0

theorem fderiv_ω4_comp_0_0 :
    fderiv ℝ (fun y => ω4_comp y 0) xUnif (Pi.single 0 1) = 0 :=
  fderiv_single_eq_of_line (differentiable_ω4_comp 0).differentiableAt 0 (ω4_line_0_0)

theorem fderiv_ω4_comp_0_1 :
    fderiv ℝ (fun y => ω4_comp y 0) xUnif (Pi.single 1 1) = (23/32) + (3/8) * Real.sqrt 2 + (3/32) * Real.sqrt 3 + (-(9/32)) * Real.sqrt 6 + (-(9/80)) * Real.sqrt 15 + (-(63/352)) * Real.sqrt 33 + (-(9/152)) * Real.sqrt 57 :=
  fderiv_single_eq_of_line (differentiable_ω4_comp 0).differentiableAt 1 (ω4_line_0_1)

theorem fderiv_ω4_comp_0_2 :
    fderiv ℝ (fun y => ω4_comp y 0) xUnif (Pi.single 2 1) = (23/32) + (3/8) * Real.sqrt 2 + (3/32) * Real.sqrt 3 + (-(9/32)) * Real.sqrt 6 + (-(9/80)) * Real.sqrt 15 + (-(63/352)) * Real.sqrt 33 + (-(9/152)) * Real.sqrt 57 :=
  fderiv_single_eq_of_line (differentiable_ω4_comp 0).differentiableAt 2 (ω4_line_0_2)

theorem fderiv_ω4_comp_1_0 :
    fderiv ℝ (fun y => ω4_comp y 1) xUnif (Pi.single 0 1) = (19/32) + (-(3/8)) * Real.sqrt 2 + (15/32) * Real.sqrt 3 + (3/32) * Real.sqrt 6 + (-(9/80)) * Real.sqrt 15 + (69/352) * Real.sqrt 33 + (-(9/152)) * Real.sqrt 57 :=
  fderiv_single_eq_of_line (differentiable_ω4_comp 1).differentiableAt 0 (ω4_line_1_0)

theorem fderiv_ω4_comp_1_1 :
    fderiv ℝ (fun y => ω4_comp y 1) xUnif (Pi.single 1 1) = (9/16) + (3/16) * Real.sqrt 3 + (-(3/40)) * Real.sqrt 15 + (-(21/304)) * Real.sqrt 57 :=
  fderiv_single_eq_of_line (differentiable_ω4_comp 1).differentiableAt 1 (ω4_line_1_1)

theorem fderiv_ω4_comp_1_2 :
    fderiv ℝ (fun y => ω4_comp y 1) xUnif (Pi.single 2 1) = (15/32) + (3/32) * Real.sqrt 3 + (-(9/32)) * Real.sqrt 6 + (-(9/80)) * Real.sqrt 15 + (-(3/352)) * Real.sqrt 33 + (-(3/76)) * Real.sqrt 57 :=
  fderiv_single_eq_of_line (differentiable_ω4_comp 1).differentiableAt 2 (ω4_line_1_2)

theorem fderiv_ω4_comp_2_0 :
    fderiv ℝ (fun y => ω4_comp y 2) xUnif (Pi.single 0 1) = (19/32) + (-(3/8)) * Real.sqrt 2 + (15/32) * Real.sqrt 3 + (3/32) * Real.sqrt 6 + (-(9/80)) * Real.sqrt 15 + (69/352) * Real.sqrt 33 + (-(9/152)) * Real.sqrt 57 :=
  fderiv_single_eq_of_line (differentiable_ω4_comp 2).differentiableAt 0 (ω4_line_2_0)

theorem fderiv_ω4_comp_2_1 :
    fderiv ℝ (fun y => ω4_comp y 2) xUnif (Pi.single 1 1) = (27/32) + (15/32) * Real.sqrt 3 + (3/32) * Real.sqrt 6 + (-(9/80)) * Real.sqrt 15 + (9/352) * Real.sqrt 33 + (-(3/38)) * Real.sqrt 57 :=
  fderiv_single_eq_of_line (differentiable_ω4_comp 2).differentiableAt 1 (ω4_line_2_1)

theorem fderiv_ω4_comp_2_2 :
    fderiv ℝ (fun y => ω4_comp y 2) xUnif (Pi.single 2 1) = (3/4) + (3/8) * Real.sqrt 3 + (-(3/16)) * Real.sqrt 6 + (-(3/20)) * Real.sqrt 15 + (3/176) * Real.sqrt 33 + (-(15/304)) * Real.sqrt 57 :=
  fderiv_single_eq_of_line (differentiable_ω4_comp 2).differentiableAt 2 (ω4_line_2_2)

theorem curl3_ω4_1_2 : curl3 ω4 xUnif 1 2 = (3/8) + (3/8) * Real.sqrt 3 + (3/8) * Real.sqrt 6 + (3/88) * Real.sqrt 33 + (-(3/76)) * Real.sqrt 57 := by
  rw [curl3_ω4, fderiv_ω4_comp_2_1, fderiv_ω4_comp_1_2]
  ring

theorem curl3_ω4_2_0 : curl3 ω4 xUnif 2 0 = (1/8) + (3/4) * Real.sqrt 2 + (-(3/8)) * Real.sqrt 3 + (-(3/8)) * Real.sqrt 6 + (-(3/8)) * Real.sqrt 33 := by
  rw [curl3_ω4, fderiv_ω4_comp_0_2, fderiv_ω4_comp_2_0]
  ring

theorem curl3_ω4_0_1 : curl3 ω4 xUnif 0 1 = (-(1/8)) + (-(3/4)) * Real.sqrt 2 + (3/8) * Real.sqrt 3 + (3/8) * Real.sqrt 6 + (3/8) * Real.sqrt 33 := by
  rw [curl3_ω4, fderiv_ω4_comp_1_0, fderiv_ω4_comp_0_1]
  ring

/-! #### Rational enclosures -/

theorem sqrt2_lb : (7071/5000) < Real.sqrt 2 := by
  rw [Real.lt_sqrt (by norm_num)]
  norm_num

theorem sqrt2_ub : Real.sqrt 2 < (14143/10000) := by
  rw [Real.sqrt_lt' (by norm_num)]
  norm_num

theorem sqrt3_lb : (433/250) < Real.sqrt 3 := by
  rw [Real.lt_sqrt (by norm_num)]
  norm_num

theorem sqrt3_ub : Real.sqrt 3 < (17321/10000) := by
  rw [Real.sqrt_lt' (by norm_num)]
  norm_num

theorem sqrt6_lb : (12247/5000) < Real.sqrt 6 := by
  rw [Real.lt_sqrt (by norm_num)]
  norm_num

theorem sqrt6_ub : Real.sqrt 6 < (4899/2000) := by
  rw [Real.sqrt_lt' (by norm_num)]
  norm_num

theorem sqrt15_lb : (38729/10000) < Real.sqrt 15 := by
  rw [Real.lt_sqrt (by norm_num)]
  norm_num

theorem sqrt15_ub : Real.sqrt 15 < (3873/1000) := by
  rw [Real.sqrt_lt' (by norm_num)]
  norm_num

theorem sqrt33_lb : (11489/2000) < Real.sqrt 33 := by
  rw [Real.lt_sqrt (by norm_num)]
  norm_num

theorem sqrt33_ub : Real.sqrt 33 < (28723/5000) := by
  rw [Real.sqrt_lt' (by norm_num)]
  norm_num

theorem sqrt57_lb : (37749/5000) < Real.sqrt 57 := by
  rw [Real.lt_sqrt (by norm_num)]
  norm_num

theorem sqrt57_ub : Real.sqrt 57 < (75499/10000) := by
  rw [Real.sqrt_lt' (by norm_num)]
  norm_num

theorem w0_ω4_bounds : (-(941/500)) ≤ ω4_comp xUnif 0 ∧ ω4_comp xUnif 0 ≤ (-(1881/1000)) := by
  rw [ω4_comp_xUnif_0]
  constructor <;> linarith [sqrt2_lb, sqrt2_ub, sqrt3_lb, sqrt3_ub, sqrt6_lb, sqrt6_ub, sqrt15_lb, sqrt15_ub, sqrt33_lb, sqrt33_ub, sqrt57_lb, sqrt57_ub]

theorem w1_ω4_bounds : (-(1299/1000)) ≤ ω4_comp xUnif 1 ∧ ω4_comp xUnif 1 ≤ (-(649/500)) := by
  rw [ω4_comp_xUnif_1]
  constructor <;> linarith [sqrt2_lb, sqrt2_ub, sqrt3_lb, sqrt3_ub, sqrt6_lb, sqrt6_ub, sqrt15_lb, sqrt15_ub, sqrt33_lb, sqrt33_ub, sqrt57_lb, sqrt57_ub]

theorem w2_ω4_bounds : (-(583/1000)) ≤ ω4_comp xUnif 2 ∧ ω4_comp xUnif 2 ≤ (-(291/500)) := by
  rw [ω4_comp_xUnif_2]
  constructor <;> linarith [sqrt2_lb, sqrt2_ub, sqrt3_lb, sqrt3_ub, sqrt6_lb, sqrt6_ub, sqrt15_lb, sqrt15_ub, sqrt33_lb, sqrt33_ub, sqrt57_lb, sqrt57_ub]

theorem c12_ω4_bounds : (46/25) ≤ curl3 ω4 xUnif 1 2 ∧ curl3 ω4 xUnif 1 2 ≤ (1841/1000) := by
  rw [curl3_ω4_1_2]
  constructor <;> linarith [sqrt2_lb, sqrt2_ub, sqrt3_lb, sqrt3_ub, sqrt6_lb, sqrt6_ub, sqrt15_lb, sqrt15_ub, sqrt33_lb, sqrt33_ub, sqrt57_lb, sqrt57_ub]

theorem c20_ω4_bounds : (-(2537/1000)) ≤ curl3 ω4 xUnif 2 0 ∧ curl3 ω4 xUnif 2 0 ≤ (-(317/125)) := by
  rw [curl3_ω4_2_0]
  constructor <;> linarith [sqrt2_lb, sqrt2_ub, sqrt3_lb, sqrt3_ub, sqrt6_lb, sqrt6_ub, sqrt15_lb, sqrt15_ub, sqrt33_lb, sqrt33_ub, sqrt57_lb, sqrt57_ub]

theorem c01_ω4_bounds : (317/125) ≤ curl3 ω4 xUnif 0 1 ∧ curl3 ω4 xUnif 0 1 ≤ (2537/1000) := by
  rw [curl3_ω4_0_1]
  constructor <;> linarith [sqrt2_lb, sqrt2_ub, sqrt3_lb, sqrt3_ub, sqrt6_lb, sqrt6_ub, sqrt15_lb, sqrt15_ub, sqrt33_lb, sqrt33_ub, sqrt57_lb, sqrt57_ub]

/-- **M2.5** The Frobenius 3-form of the `G = 4` Bessel 1-form is `< -1` at the barycenter
(numerically `≈ -1.64719`). -/
theorem M2_5_SampleStd4FrobeniusStrictlyNegative : frob3 ω4 xUnif < -(1 : ℝ) := by
  unfold frob3
  rw [ω4_apply_single, ω4_apply_single, ω4_apply_single]
  obtain ⟨hw0l, hw0u⟩ := w0_ω4_bounds
  obtain ⟨hw1l, hw1u⟩ := w1_ω4_bounds
  obtain ⟨hw2l, hw2u⟩ := w2_ω4_bounds
  obtain ⟨hc12l, hc12u⟩ := c12_ω4_bounds
  obtain ⟨hc20l, hc20u⟩ := c20_ω4_bounds
  obtain ⟨hc01l, hc01u⟩ := c01_ω4_bounds
  nlinarith [mul_nonneg (sub_nonneg.2 hw0u) (sub_nonneg.2 hc12l),
    mul_nonneg (sub_nonneg.2 hw0l) (sub_nonneg.2 hc12u),
    mul_nonneg (sub_nonneg.2 hw1u) (sub_nonneg.2 hc20l),
    mul_nonneg (sub_nonneg.2 hw1l) (sub_nonneg.2 hc20u),
    mul_nonneg (sub_nonneg.2 hw2u) (sub_nonneg.2 hc01l),
    mul_nonneg (sub_nonneg.2 hw2l) (sub_nonneg.2 hc01u)]

theorem frob3_ω4_xUnif_ne_zero : frob3 ω4 xUnif ≠ 0 := by
  have h := M2_5_SampleStd4FrobeniusStrictlyNegative
  linarith

/-- **M2.6** Near the barycenter the `G = 4` Bessel 1-form has no local `C^2` potential and no
local nonvanishing `C^1` integrating factor. -/
theorem M2_6_SampleStd4NoPotentialOrIntegratingFactor :
    (¬ ∃ U : (Fin 3 → ℝ) → ℝ, ContDiffAt ℝ 2 U xUnif ∧
        ∀ᶠ x in 𝓝 xUnif, fderiv ℝ U x = ω4 x) ∧
    (¬ ∃ U μ : (Fin 3 → ℝ) → ℝ, ContDiffAt ℝ 2 U xUnif ∧ ContDiffAt ℝ 1 μ xUnif ∧
        μ xUnif ≠ 0 ∧ ∀ᶠ x in 𝓝 xUnif, fderiv ℝ U x = μ x • ω4 x) :=
  no_potential_or_integrating_factor_of_frob3_ne_zero differentiable_ω4.differentiableAt
    frob3_ω4_xUnif_ne_zero

end

end PureMathWave10.M2
