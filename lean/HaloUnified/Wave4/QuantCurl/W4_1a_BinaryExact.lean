import HaloUnified.Wave4.QuantCurl.Core
import Mathlib.Data.Nat.Choose.Sum
import Mathlib.Data.Finset.Powerset
import Mathlib.Analysis.Calculus.Deriv.Pow

open scoped BigOperators Topology

namespace Wave4QuantCurl

/-! ### Bernstein Potential Antiderivative (Universal for All `G ≥ 2`) -/

/-- General Bernstein-basis 1D field `∑_{k=0}^{m} C(m, k) c_k x^k (1 - x)^{m - k}`. -/
def bernsteinField (m : ℕ) (c : ℕ → ℝ) (x : ℝ) : ℝ :=
  ∑ k ∈ Finset.range (m + 1), (Nat.choose m k : ℝ) * c k * x ^ k * (1 - x) ^ (m - k)

/-- Telescoping prefix sum `H(n) = ∑_{j < n} c_j`. -/
def bernsteinH (c : ℕ → ℝ) (n : ℕ) : ℝ :=
  ∑ j ∈ Finset.range n, c j

/-- Degree-`(m + 1)` Bernstein antiderivative whose derivative is `bernsteinField m c`. -/
noncomputable def bernsteinPotential (m : ℕ) (c : ℕ → ℝ) (x : ℝ) : ℝ :=
  ((1 : ℝ) / ((m + 1 : ℕ) : ℝ)) *
    ∑ n ∈ Finset.range (m + 2),
      (Nat.choose (m + 1) n : ℝ) * bernsteinH c n * x ^ n * (1 - x) ^ (m + 1 - n)

private lemma choose_mul_self_eq (m k : ℕ) :
    Nat.choose (m + 1) (k + 1) * (k + 1) = (m + 1) * Nat.choose m k := by
  have h := Nat.add_one_mul_choose_eq m k
  linarith

private lemma choose_mul_sub_eq (m k : ℕ) (hk : k ≤ m) :
    Nat.choose (m + 1) k * (m + 1 - k) = (m + 1) * Nat.choose m k := by
  have h1 : m + 1 - k = (m - k) + 1 := by omega
  have hsym1 : Nat.choose (m + 1) k = Nat.choose (m + 1) (m + 1 - k) :=
    (Nat.choose_symm (by omega)).symm
  have hsym2 : Nat.choose m k = Nat.choose m (m - k) :=
    (Nat.choose_symm hk).symm
  rw [hsym1, hsym2, h1]
  exact choose_mul_self_eq m (m - k)

private lemma hasDerivAt_bernstein_monomial (N n : ℕ) (x : ℝ) :
    HasDerivAt (fun t : ℝ => t ^ n * (1 - t) ^ (N - n))
      ((n : ℝ) * x ^ (n - 1) * (1 - x) ^ (N - n) -
        ((N - n : ℕ) : ℝ) * x ^ n * (1 - x) ^ (N - n - 1)) x := by
  have h1 : HasDerivAt (fun t : ℝ => t ^ n) ((n : ℝ) * x ^ (n - 1)) x :=
    hasDerivAt_pow n x
  have h1mx : HasDerivAt (fun t : ℝ => 1 - t) (-1) x := by
    simpa using (hasDerivAt_id x).const_sub (1 : ℝ)
  have h2 : HasDerivAt (fun t : ℝ => (1 - t) ^ (N - n))
      (((N - n : ℕ) : ℝ) * (1 - x) ^ (N - n - 1) * (-1)) x :=
    (hasDerivAt_pow (N - n) (1 - x)).comp x h1mx
  have hmul := h1.mul h2
  convert hmul using 1
  ring

theorem hasDerivAt_bernsteinPotential (m : ℕ) (c : ℕ → ℝ) (x : ℝ) :
    HasDerivAt (bernsteinPotential m c) (bernsteinField m c x) x := by
  have hm1_ne : ((m + 1 : ℕ) : ℝ) ≠ 0 := by positivity
  have hterm : ∀ n ∈ Finset.range (m + 2),
      HasDerivAt (fun t : ℝ => (Nat.choose (m + 1) n : ℝ) * bernsteinH c n *
          t ^ n * (1 - t) ^ (m + 1 - n))
        ((Nat.choose (m + 1) n : ℝ) * bernsteinH c n *
          ((n : ℝ) * x ^ (n - 1) * (1 - x) ^ (m + 1 - n) -
            ((m + 1 - n : ℕ) : ℝ) * x ^ n * (1 - x) ^ (m + 1 - n - 1))) x := by
    intro n hn
    have hbase := hasDerivAt_bernstein_monomial (m + 1) n x
    have hmul := hbase.const_mul ((Nat.choose (m + 1) n : ℝ) * bernsteinH c n)
    convert hmul using 1
    funext t; ring
  have hsum := HasDerivAt.fun_sum hterm
  have hpot := hsum.const_mul ((1 : ℝ) / ((m + 1 : ℕ) : ℝ))
  have hfun : (fun t : ℝ => ((1 : ℝ) / ((m + 1 : ℕ) : ℝ)) *
      ∑ n ∈ Finset.range (m + 2),
        (Nat.choose (m + 1) n : ℝ) * bernsteinH c n * t ^ n * (1 - t) ^ (m + 1 - n)) =
      bernsteinPotential m c := rfl
  rw [hfun] at hpot
  convert hpot using 1
  symm
  -- Evaluate the telescoping sum algebraically
  have hsplit :
      (∑ n ∈ Finset.range (m + 2),
        (Nat.choose (m + 1) n : ℝ) * bernsteinH c n *
          ((n : ℝ) * x ^ (n - 1) * (1 - x) ^ (m + 1 - n) -
            ((m + 1 - n : ℕ) : ℝ) * x ^ n * (1 - x) ^ (m + 1 - n - 1))) =
      (∑ n ∈ Finset.range (m + 2),
        (Nat.choose (m + 1) n : ℝ) * (n : ℝ) * bernsteinH c n *
          x ^ (n - 1) * (1 - x) ^ (m + 1 - n)) -
      (∑ n ∈ Finset.range (m + 2),
        (Nat.choose (m + 1) n : ℝ) * ((m + 1 - n : ℕ) : ℝ) * bernsteinH c n *
          x ^ n * (1 - x) ^ (m + 1 - n - 1)) := by
    rw [← Finset.sum_sub_distrib]
    refine Finset.sum_congr rfl fun n _ => by ring
  rw [hsplit]
  -- First sum: drop n = 0 (factor n = 0), shift n = k + 1
  have hS1 :
      (∑ n ∈ Finset.range (m + 2),
        (Nat.choose (m + 1) n : ℝ) * (n : ℝ) * bernsteinH c n *
          x ^ (n - 1) * (1 - x) ^ (m + 1 - n)) =
      ((m + 1 : ℕ) : ℝ) * ∑ k ∈ Finset.range (m + 1),
        (Nat.choose m k : ℝ) * bernsteinH c (k + 1) * x ^ k * (1 - x) ^ (m - k) := by
    rw [Finset.sum_range_succ']
    simp only [Nat.cast_zero, mul_zero, zero_mul, add_zero, Nat.add_sub_cancel]
    rw [Finset.mul_sum]
    refine Finset.sum_congr rfl fun k _ => ?_
    have hch : ((Nat.choose (m + 1) (k + 1) : ℝ) * ((k + 1 : ℕ) : ℝ)) =
        ((m + 1 : ℕ) : ℝ) * (Nat.choose m k : ℝ) := by
      exact_mod_cast choose_mul_self_eq m k
    have hsub : m + 1 - (k + 1) = m - k := by omega
    rw [hsub]
    calc (Nat.choose (m + 1) (k + 1) : ℝ) * ((k + 1 : ℕ) : ℝ) * bernsteinH c (k + 1) *
            x ^ k * (1 - x) ^ (m - k)
        = (((m + 1 : ℕ) : ℝ) * (Nat.choose m k : ℝ)) * bernsteinH c (k + 1) *
            x ^ k * (1 - x) ^ (m - k) := by rw [hch]
      _ = ((m + 1 : ℕ) : ℝ) * ((Nat.choose m k : ℝ) * bernsteinH c (k + 1) *
            x ^ k * (1 - x) ^ (m - k)) := by ring
  -- Second sum: drop n = m + 1 (factor m + 1 - n = 0)
  have hS2 :
      (∑ n ∈ Finset.range (m + 2),
        (Nat.choose (m + 1) n : ℝ) * ((m + 1 - n : ℕ) : ℝ) * bernsteinH c n *
          x ^ n * (1 - x) ^ (m + 1 - n - 1)) =
      ((m + 1 : ℕ) : ℝ) * ∑ k ∈ Finset.range (m + 1),
        (Nat.choose m k : ℝ) * bernsteinH c k * x ^ k * (1 - x) ^ (m - k) := by
    rw [Finset.sum_range_succ]
    simp only [Nat.sub_self, Nat.cast_zero, mul_zero, zero_mul, add_zero]
    rw [Finset.mul_sum]
    refine Finset.sum_congr rfl fun k hk => ?_
    have hkle : k ≤ m := Nat.lt_succ_iff.mp (Finset.mem_range.mp hk)
    have hch : ((Nat.choose (m + 1) k : ℝ) * ((m + 1 - k : ℕ) : ℝ)) =
        ((m + 1 : ℕ) : ℝ) * (Nat.choose m k : ℝ) := by
      exact_mod_cast choose_mul_sub_eq m k hkle
    have hsub : m + 1 - k - 1 = m - k := by omega
    rw [hsub]
    calc (Nat.choose (m + 1) k : ℝ) * ((m + 1 - k : ℕ) : ℝ) * bernsteinH c k *
            x ^ k * (1 - x) ^ (m - k)
        = (((m + 1 : ℕ) : ℝ) * (Nat.choose m k : ℝ)) * bernsteinH c k *
            x ^ k * (1 - x) ^ (m - k) := by rw [hch]
      _ = ((m + 1 : ℕ) : ℝ) * ((Nat.choose m k : ℝ) * bernsteinH c k *
            x ^ k * (1 - x) ^ (m - k)) := by ring
  rw [hS1, hS2, ← mul_sub, ← mul_assoc, one_div, inv_mul_cancel₀ hm1_ne, one_mul,
    ← Finset.sum_sub_distrib]
  unfold bernsteinField
  refine Finset.sum_congr rfl fun k _ => ?_
  have hstep : bernsteinH c (k + 1) - bernsteinH c k = c k := by
    unfold bernsteinH
    rw [Finset.sum_range_succ]
    ring
  calc (Nat.choose m k : ℝ) * bernsteinH c (k + 1) * x ^ k * (1 - x) ^ (m - k) -
        (Nat.choose m k : ℝ) * bernsteinH c k * x ^ k * (1 - x) ^ (m - k)
      = (Nat.choose m k : ℝ) * (bernsteinH c (k + 1) - bernsteinH c k) * x ^ k * (1 - x) ^ (m - k) := by
          ring
    _ = (Nat.choose m k : ℝ) * c k * x ^ k * (1 - x) ^ (m - k) := by rw [hstep]

/-! ### Binary-Reward Effective Quantized Reward Collapse -/

/-- Effective scalar coefficient `c_k = Q(1 - k/(G-1)) - Q(-k/(G-1))` for binary rewards. -/
noncomputable def binaryQuantCoeff (Q : ℝ → ℝ) (G : ℕ) (k : ℕ) : ℝ :=
  Q (1 - (k : ℝ) / ((G : ℝ) - 1)) - Q (-(k : ℝ) / ((G : ℝ) - 1))

/-- Explicit degree-`G` scalar potential `Φ_Q(J)` for binary-reward quantized LOO REINFORCE. -/
noncomputable def binaryQuantPotential (Q : ℝ → ℝ) (G : ℕ) (x : ℝ) : ℝ :=
  bernsteinPotential (G - 1) (binaryQuantCoeff Q G) x

/-- Grouping a finite product sum by an indicator subset `S ⊆ Fin m`. -/
private lemma sum_peers_binary_collapse {Ω : Type*} [Fintype Ω] (m : ℕ)
    (p : Ω → ℝ) (P : Ω → Prop) [DecidablePred P] (hsum : ∑ ω : Ω, p ω = 1)
    (f : ℕ → ℝ) :
    let J : ℝ := ∑ ω : Ω, if P ω then p ω else 0
    ∑ peers : Fin m → Ω,
      (∏ j : Fin m, p (peers j)) * f ((Finset.univ.filter (fun j => P (peers j))).card) =
    ∑ k ∈ Finset.range (m + 1),
      (Nat.choose m k : ℝ) * f k * J ^ k * (1 - J) ^ (m - k) := by
  intro J
  have h1mJ : (∑ ω : Ω, if ¬ P ω then p ω else 0) = 1 - J := by
    have hadd : (∑ ω : Ω, if P ω then p ω else 0) + (∑ ω : Ω, if ¬ P ω then p ω else 0) =
        ∑ ω : Ω, p ω := by
      rw [← Finset.sum_add_distrib]
      refine Finset.sum_congr rfl fun ω _ => ?_
      by_cases h : P ω <;> simp [h]
    linarith [hadd, hsum]
  -- Group `peers` by the subset `S = {j | P (peers j)}`
  have hfib1 :
      ∑ peers : Fin m → Ω,
        (∏ j : Fin m, p (peers j)) * f ((Finset.univ.filter (fun j => P (peers j))).card) =
      ∑ S : Finset (Fin m),
        ∑ peers ∈ Finset.univ.filter (fun peers : Fin m → Ω =>
            Finset.univ.filter (fun j => P (peers j)) = S),
          (∏ j : Fin m, p (peers j)) * f S.card := by
    rw [← Finset.sum_fiberwise_of_maps_to (g := fun peers : Fin m → Ω =>
        Finset.univ.filter (fun j => P (peers j))) (t := Finset.univ)
        (fun _ _ => Finset.mem_univ _)]
    refine Finset.sum_congr rfl fun S _ => Finset.sum_congr rfl fun peers hpeers => ?_
    rw [(Finset.mem_filter.mp hpeers).2]
  rw [hfib1]
  -- Evaluate each subset fiber via `Fintype.prod_sum`
  have hS : ∀ S : Finset (Fin m),
      (∑ peers ∈ Finset.univ.filter (fun peers : Fin m → Ω =>
          Finset.univ.filter (fun j => P (peers j)) = S),
        (∏ j : Fin m, p (peers j)) * f S.card) =
      f S.card * J ^ S.card * (1 - J) ^ (m - S.card) := by
    intro S
    rw [← Finset.sum_mul, Finset.sum_filter]
    have hprod_eq :
        (∑ peers : Fin m → Ω,
          if Finset.univ.filter (fun j => P (peers j)) = S then ∏ j : Fin m, p (peers j) else 0) =
        ∏ j : Fin m, if j ∈ S then J else 1 - J := by
      have hfactor : ∀ j : Fin m,
          (if j ∈ S then J else 1 - J) =
          ∑ ω : Ω, if (P ω ↔ j ∈ S) then p ω else 0 := by
        intro j
        by_cases hj : j ∈ S
        · simp [hj, J]
        · simp only [hj, ↓reduceIte, iff_false]
          exact h1mJ.symm
      simp_rw [hfactor]
      rw [Fintype.prod_sum]
      refine Finset.sum_congr rfl fun peers _ => ?_
      by_cases hmatch : Finset.univ.filter (fun j => P (peers j)) = S
      · rw [ite_eq_left hmatch]
        refine Finset.prod_congr rfl fun j _ => ?_
        have hiff : P (peers j) ↔ j ∈ S := by
          rw [← hmatch, Finset.mem_filter]
          simp
        simp [hiff]
      · rw [ite_eq_right hmatch]
        have hex : ∃ j : Fin m, ¬ (P (peers j) ↔ j ∈ S) := by
          by_contra hall
          push Not at hall
          apply hmatch
          ext j
          simp [hall j]
        obtain ⟨j₀, hj₀⟩ := hex
        symm
        exact Finset.prod_eq_zero (Finset.mem_univ j₀) (ite_eq_right_iff.mpr fun h => absurd h hj₀)
    rw [hprod_eq]
    have hpow : (∏ j : Fin m, if j ∈ S then J else 1 - J) = J ^ S.card * (1 - J) ^ (m - S.card) := by
      rw [Finset.prod_ite, Finset.prod_const, Finset.prod_const]
      have hc1 : (Finset.univ.filter (fun j : Fin m => j ∈ S)).card = S.card := by
        congr 1; ext j; simp
      have hc2 : (Finset.univ.filter (fun j : Fin m => j ∉ S)).card = m - S.card := by
        have hcompl : Finset.univ.filter (fun j : Fin m => j ∉ S) = Sᶜ := by
          ext j; simp
        rw [hcompl, Finset.card_compl, Fintype.card_fin]
      rw [hc1, hc2]
    rw [hpow]; ring
  simp_rw [hS]
  -- Group subsets `S : Finset (Fin m)` by cardinality `k = S.card ∈ range (m + 1)`
  rw [← Finset.sum_fiberwise_of_maps_to (g := fun S : Finset (Fin m) => S.card)
      (t := Finset.range (m + 1))
      (fun S _ => Finset.mem_range.mpr (Nat.lt_succ_of_le (by
        simpa [Fintype.card_fin] using Finset.card_le_univ S)))]
  refine Finset.sum_congr rfl fun k hk => ?_
  have hconst : ∀ S ∈ Finset.univ.filter (fun S : Finset (Fin m) => S.card = k),
      f S.card * J ^ S.card * (1 - J) ^ (m - S.card) = f k * J ^ k * (1 - J) ^ (m - k) := by
    intro S hS'
    rw [(Finset.mem_filter.mp hS').2]
  rw [Finset.sum_congr rfl hconst, Finset.sum_const, nsmul_eq_mul]
  have hcard : (Finset.univ.filter (fun S : Finset (Fin m) => S.card = k)).card = Nat.choose m k := by
    have hset : Finset.univ.filter (fun S : Finset (Fin m) => S.card = k) =
        Finset.powersetCard k (Finset.univ : Finset (Fin m)) := by
      ext S
      simp [Finset.mem_powersetCard]
    rw [hset, Finset.card_powersetCard, Finset.card_univ, Fintype.card_fin]
  rw [hcard]; ring

/-- For ANY binary reward `R : Ω → {0, 1}`, ANY `G ≥ 2`, and ANY quantizer `Q : ℝ → ℝ`,
the policy-dependent effective reward `effQuantReward Q R G p ω` depends ONLY on `(R ω, J)`. -/
theorem effQuantReward_binary {Ω : Type*} [Fintype Ω] (Q : ℝ → ℝ) (R : Ω → ℝ) {G : ℕ} (hG : 2 ≤ G)
    (p : Ω → ℝ) (hsum : ∑ ω : Ω, p ω = 1) (hbin : ∀ ω, R ω = 0 ∨ R ω = 1) (ω : Ω) :
    effQuantReward Q R G p ω =
      ∑ k ∈ Finset.range G,
        (Nat.choose (G - 1) k : ℝ) *
          Q (R ω - (k : ℝ) / ((G : ℝ) - 1)) *
          (expectedVal p R) ^ k * (1 - expectedVal p R) ^ (G - 1 - k) := by
  classical
  have hJ : (∑ x : Ω, if R x = 1 then p x else 0) = expectedVal p R := by
    unfold expectedVal
    refine Finset.sum_congr rfl fun x _ => ?_
    rcases hbin x with h0 | h1
    · simp [h0]
    · simp [h1]
  have hGeq : G - 1 + 1 = G := by omega
  have hcol := sum_peers_binary_collapse (G - 1) p (fun x => R x = 1) hsum
    (fun k => Q (R ω - (k : ℝ) / ((G : ℝ) - 1)))
  simp only [hJ, hGeq] at hcol
  rw [← hcol]
  unfold effQuantReward
  refine Finset.sum_congr rfl fun peers _ => ?_
  congr 2
  have hsumR : (∑ j : Fin (G - 1), R (peers j)) =
      ((Finset.univ.filter (fun j : Fin (G - 1) => R (peers j) = 1)).card : ℝ) := by
    rw [Finset.card_filter, Nat.cast_sum]
    refine Finset.sum_congr rfl fun j _ => ?_
    rcases hbin (peers j) with h0 | h1
    · simp [h0]
    · simp [h1]
  rw [hsumR]
  ring

/-! ### Theorem W4.1a (General Binary-Reward Exactness, Fin 2 Exactness, and Fin 3 G = 4 Exactness) -/

/-- **General Binary-Reward Quantized LOO Exactness (`W4_1a_GeneralBinaryLOOQuantExact`):**
For EVERY finite outcome space `Ω`, EVERY normed parameter space `E`, EVERY `G ≥ 2`,
EVERY deterministic quantizer `Q : ℝ → ℝ`, EVERY binary reward `R : Ω → {0, 1}`, and
EVERY differentiable positive policy `p_θ`, the expected quantized LOO policy gradient
is the EXACT Fréchet derivative of the scalar potential `Φ_Q(J(θ))`! -/
theorem W4_1a_GeneralBinaryLOOQuantExact {Ω E : Type*} [Fintype Ω]
    [NormedAddCommGroup E] [NormedSpace ℝ E] {G : ℕ} (hG : 2 ≤ G)
    (p : E → Ω → ℝ) (Q : ℝ → ℝ) (R : Ω → ℝ) (θ : E)
    (hbin : ∀ ω, R ω = 0 ∨ R ω = 1)
    (hpos : ∀ ω, 0 < p θ ω)
    (hdiff : ∀ ω, DifferentiableAt ℝ (fun θ' => p θ' ω) θ)
    (hsum : ∀ᶠ θ' in 𝓝 θ, ∑ ω : Ω, p θ' ω = 1) :
    expectedGroupGrad (G := G) p (quantLOOAdv (G := G) Q R) θ =
      fderiv ℝ (fun θ' => binaryQuantPotential Q G (expectedVal (p θ') R)) θ := by
  have hq : ∑ ω : Ω, p θ ω = 1 := sum_prob_eq_one_at hsum
  have hS0 : ∑ ω : Ω, fderiv ℝ (fun θ' => p θ' ω) θ = 0 := by
    have h := expected_score_eq_zero hpos hdiff hsum
    simpa [score_mul_prob (hpos _) (hdiff _)] using h
  rw [expectedGroupGrad_quantLOO hG p Q R θ hpos hdiff]
  -- Define g₀(J) and g₁(J)
  set J : ℝ := expectedVal (p θ) R
  let g : ℝ → ℝ := fun r =>
    ∑ k ∈ Finset.range G,
      (Nat.choose (G - 1) k : ℝ) * Q (r - (k : ℝ) / ((G : ℝ) - 1)) * J ^ k * (1 - J) ^ (G - 1 - k)
  have heff : ∀ ω : Ω, effQuantReward Q R G (p θ) ω = g 0 + R ω * (g 1 - g 0) := by
    intro ω
    rw [effQuantReward_binary Q R hG (p θ) hq hbin ω]
    rcases hbin ω with h0 | h1
    · simp only [h0, zero_mul, add_zero]; rfl
    · simp only [h1, one_mul, add_sub_cancel]; rfl
  simp_rw [heff, add_smul, Finset.sum_add_distrib, ← Finset.smul_sum, hS0, smul_zero, zero_add]
  have hgrad : (∑ ω : Ω, (R ω * (g 1 - g 0)) • fderiv ℝ (fun θ' => p θ' ω) θ) =
      (g 1 - g 0) • fderiv ℝ (fun θ' => expectedVal (p θ') R) θ := by
    rw [← expectedVal_fderiv R hpos hdiff, Finset.smul_sum]
    refine Finset.sum_congr rfl fun ω _ => ?_
    rw [← score_mul_prob (hpos ω) (hdiff ω), smul_smul, smul_smul]
    congr 1; ring
  rw [hgrad]
  -- Match `g 1 - g 0` with `bernsteinField (G - 1) (binaryQuantCoeff Q G) J`
  have hfield : g 1 - g 0 = bernsteinField (G - 1) (binaryQuantCoeff Q G) J := by
    have hGeq : G - 1 + 1 = G := by omega
    unfold bernsteinField binaryQuantCoeff
    rw [hGeq]
    dsimp only [g]
    rw [← Finset.sum_sub_distrib]
    refine Finset.sum_congr rfl fun k _ => ?_
    have hneg : (0 : ℝ) - (k : ℝ) / ((G : ℝ) - 1) = -(k : ℝ) / ((G : ℝ) - 1) := by ring
    rw [hneg]; ring
  rw [hfield]
  have hJdiff : HasFDerivAt (fun θ' => expectedVal (p θ') R)
      (fderiv ℝ (fun θ' => expectedVal (p θ') R) θ) θ :=
    (expectedVal_hasFDerivAt R hpos hdiff).differentiableAt.hasFDerivAt
  have hPhi : HasDerivAt (binaryQuantPotential Q G)
      (bernsteinField (G - 1) (binaryQuantCoeff Q G) J) J :=
    hasDerivAt_bernsteinPotential (G - 1) (binaryQuantCoeff Q G) J
  exact (hPhi.comp_hasFDerivAt θ hJdiff).fderiv.symm

/-- **2-Outcome Arbitrary-Reward 1-Simplex Exactness (`W4_1a_Fin2LOOQuantExact`):**
On `Fin 2` with ANY reward `R : Fin 2 → ℝ` (binary or arbitrary), ANY `G ≥ 2`, and ANY
deterministic quantizer `Q : ℝ → ℝ`, the quantized LOO 1D simplex field `(p, 1 - p)` is
globally conservative with an explicit polynomial scalar potential `U : ℝ → ℝ`! -/
theorem W4_1a_Fin2LOOQuantExact {G : ℕ} (hG : 2 ≤ G) (Q : ℝ → ℝ) (R : Fin 2 → ℝ) :
    ∃ U : ℝ → ℝ,
      (∀ p : ℝ, HasDerivAt U
        (effQuantReward Q R G ![p, 1 - p] 0 - effQuantReward Q R G ![p, 1 - p] 1) p) ∧
      (∀ p : ℝ, 0 < p → p < 1 →
        expectedGroupGrad (G := G) (fun t : ℝ => ![t, 1 - t]) (quantLOOAdv (G := G) Q R) p =
          fderiv ℝ U p) := by
  let c : ℕ → ℝ := fun k =>
    let b : ℝ := ((k : ℝ) * R 0 + ((G - 1 - k : ℕ) : ℝ) * R 1) / ((G : ℝ) - 1)
    Q (R 0 - b) - Q (R 1 - b)
  have hdiff_eq : ∀ p : ℝ,
      effQuantReward Q R G ![p, 1 - p] 0 - effQuantReward Q R G ![p, 1 - p] 1 =
        bernsteinField (G - 1) c p := by
    intro p
    have hsum : ∑ ω : Fin 2, (![p, 1 - p] : Fin 2 → ℝ) ω = 1 := by
      rw [Fin.sum_univ_two]; simp
    have hJ : (∑ ω : Fin 2, if ω = 0 then (![p, 1 - p] : Fin 2 → ℝ) ω else 0) = p := by
      rw [Fin.sum_univ_two]; simp
    have hGeq : G - 1 + 1 = G := by omega
    have hval : ∀ a : Fin 2,
        effQuantReward Q R G ![p, 1 - p] a =
          ∑ k ∈ Finset.range G,
            (Nat.choose (G - 1) k : ℝ) *
              Q (R a - ((k : ℝ) * R 0 + ((G - 1 - k : ℕ) : ℝ) * R 1) / ((G : ℝ) - 1)) *
              p ^ k * (1 - p) ^ (G - 1 - k) := by
      intro a
      have hcol := sum_peers_binary_collapse (G - 1) ![p, 1 - p] (fun ω : Fin 2 => ω = 0) hsum
        (fun k => Q (R a - ((k : ℝ) * R 0 + ((G - 1 - k : ℕ) : ℝ) * R 1) / ((G : ℝ) - 1)))
      simp only [hJ, hGeq] at hcol
      rw [← hcol]
      unfold effQuantReward
      refine Finset.sum_congr rfl fun peers _ => ?_
      congr 2
      set S := Finset.univ.filter (fun j : Fin (G - 1) => peers j = 0)
      have hsumR : (∑ j : Fin (G - 1), R (peers j)) =
          (S.card : ℝ) * R 0 + ((G - 1 - S.card : ℕ) : ℝ) * R 1 := by
        have hsplit : (∑ j : Fin (G - 1), R (peers j)) =
            (∑ j ∈ S, R (peers j)) + (∑ j ∈ Sᶜ, R (peers j)) :=
          (Finset.sum_add_sum_compl S _).symm
        rw [hsplit]
        have h1 : ∑ j ∈ S, R (peers j) = (S.card : ℝ) * R 0 := by
          have : ∀ j ∈ S, R (peers j) = R 0 := fun j hj => by
            rw [(Finset.mem_filter.mp hj).2]
          rw [Finset.sum_congr rfl this, Finset.sum_const, nsmul_eq_mul]
        have h2 : ∑ j ∈ Sᶜ, R (peers j) = ((G - 1 - S.card : ℕ) : ℝ) * R 1 := by
          have : ∀ j ∈ Sᶜ, R (peers j) = R 1 := fun j hj => by
            have hne : peers j ≠ 0 := by
              intro h0
              exact (Finset.mem_compl.mp hj) (Finset.mem_filter.mpr ⟨Finset.mem_univ j, h0⟩)
            have h1' : peers j = 1 := by
              apply Fin.ext
              have hlt : (peers j).val < 2 := (peers j).isLt
              have hv : (peers j).val ≠ 0 := fun hv => hne (Fin.ext hv)
              omega
            rw [h1']
          rw [Finset.sum_congr rfl this, Finset.sum_const, nsmul_eq_mul,
            Finset.card_compl, Fintype.card_fin]
        rw [h1, h2]
      rw [hsumR]; ring
    rw [hval 0, hval 1]
    unfold bernsteinField
    rw [hGeq, ← Finset.sum_sub_distrib]
    refine Finset.sum_congr rfl fun k _ => by dsimp only [c]; ring
  refine ⟨bernsteinPotential (G - 1) c, fun p => ?_, fun p hp0 hp1 => ?_⟩
  · rw [hdiff_eq p]
    exact hasDerivAt_bernsteinPotential (G - 1) c p
  · have hpos : ∀ ω : Fin 2, 0 < (![p, 1 - p] : Fin 2 → ℝ) ω := by
      intro ω; fin_cases ω <;> simp <;> linarith
    have hdiff0 : HasDerivAt (fun t : ℝ => (![t, 1 - t] : Fin 2 → ℝ) 0) 1 p := by
      change HasDerivAt (fun t : ℝ => t) 1 p
      exact hasDerivAt_id p
    have hdiff1 : HasDerivAt (fun t : ℝ => (![t, 1 - t] : Fin 2 → ℝ) 1) (-1) p := by
      change HasDerivAt (fun t : ℝ => 1 - t) (-1) p
      simpa using (hasDerivAt_id p).const_sub (1 : ℝ)
    have hdiff : ∀ ω : Fin 2, DifferentiableAt ℝ (fun t : ℝ => (![t, 1 - t] : Fin 2 → ℝ) ω) p := by
      intro ω; fin_cases ω
      · exact hdiff0.differentiableAt
      · exact hdiff1.differentiableAt
    rw [expectedGroupGrad_quantLOO hG (fun t : ℝ => ![t, 1 - t]) Q R p hpos hdiff, Fin.sum_univ_two]
    have hU : HasDerivAt (bernsteinPotential (G - 1) c)
        (effQuantReward Q R G ![p, 1 - p] 0 - effQuantReward Q R G ![p, 1 - p] 1) p := by
      rw [hdiff_eq p]
      exact hasDerivAt_bernsteinPotential (G - 1) c p
    ext
    rw [hdiff0.hasFDerivAt.fderiv, hdiff1.hasFDerivAt.fderiv, hU.hasFDerivAt.fderiv]
    simp only [FunLike.coe_add, FunLike.coe_smul, Pi.add_apply, Pi.smul_apply,
      ContinuousLinearMap.toSpanSingleton_apply, smul_eq_mul]
    ring

/-- **Theorem `W4_1a_BinaryLOOQuantExact` (3-Outcome Binary-Reward `G = 4` Exactness):**
On `Fin 3` with binary reward `R = ![1, 0, 0]` and group size `G = 4`, for EVERY deterministic
quantizer `Q : ℝ → ℝ`:
1. The policy-dependent effective reward `R̃_Q(ω; p)` on `simplex3 p = (p_0, p_1, 1 - p_0 - p_1)`
   depends ONLY on `J = p_0` (independent of `p_1`), and `R̃_Q(1; p) = R̃_Q(2; p)`;
2. The induced simplex 1-form `(F_0, F_1) = (R̃_Q(0) - R̃_Q(2), R̃_Q(1) - R̃_Q(2))` satisfies
   `F_1 ≡ 0` and has IDENTICALLY ZERO exterior derivative `∂_0 F_1 - ∂_1 F_0 = 0` everywhere on `ℝ × ℝ`;
3. On `Δ_2°`, `expectedGroupGrad simplex3 (quantLOOAdv Q R) p = fderiv ℝ (fun q => Φ_Q q.1) p`;
4. Pulled back to `softmax3`, `expectedGroupGrad softmax3 (quantLOOAdv Q R) θ = fderiv ℝ (fun θ' => Φ_Q (softmax3 θ' 0)) θ` everywhere on `ℝ × ℝ`! -/
theorem W4_1a_BinaryLOOQuantExact (Q : ℝ → ℝ) :
    let R : Fin 3 → ℝ := ![1, 0, 0]
    let Rtilde : ℝ × ℝ → Fin 3 → ℝ := fun p ω => effQuantReward Q R 4 (simplex3 p) ω
    let F₀ : ℝ × ℝ → ℝ := fun p => Rtilde p 0 - Rtilde p 2
    let F₁ : ℝ × ℝ → ℝ := fun p => Rtilde p 1 - Rtilde p 2
    (∀ p : ℝ × ℝ, ∀ ω : Fin 3, Rtilde (p.1, p.2) ω = Rtilde (p.1, 0) ω) ∧
    (∀ p : ℝ × ℝ, F₁ p = 0) ∧
    (∀ p : ℝ × ℝ, fderiv ℝ F₁ p (1, 0) - fderiv ℝ F₀ p (0, 1) = 0) ∧
    (∀ p : ℝ × ℝ, 0 < p.1 → 0 < p.2 → p.1 + p.2 < 1 →
      expectedGroupGrad (G := 4) simplex3 (quantLOOAdv (G := 4) Q R) p =
        fderiv ℝ (fun q : ℝ × ℝ => binaryQuantPotential Q 4 q.1) p) ∧
    (∀ θ : ℝ × ℝ,
      expectedGroupGrad (G := 4) softmax3 (quantLOOAdv (G := 4) Q R) θ =
        fderiv ℝ (fun θ' : ℝ × ℝ => binaryQuantPotential Q 4 (softmax3 θ' 0)) θ) := by
  intro R Rtilde F₀ F₁
  have hbin : ∀ ω : Fin 3, R ω = 0 ∨ R ω = 1 := by
    intro ω; fin_cases ω <;> simp [R]
  have hsum_s3 : ∀ p : ℝ × ℝ, ∑ ω : Fin 3, simplex3 p ω = 1 := by
    intro p; rw [Fin.sum_univ_three]; simp [simplex3]
  have hJ_s3 : ∀ p : ℝ × ℝ, expectedVal (simplex3 p) R = p.1 := by
    intro p; unfold expectedVal; rw [Fin.sum_univ_three]; simp [simplex3, R]
  have hRtilde_eq : ∀ (p : ℝ × ℝ) (ω : Fin 3),
      Rtilde p ω = ∑ k ∈ Finset.range 4,
        (Nat.choose 3 k : ℝ) * Q (R ω - (k : ℝ) / ((4 : ℝ) - 1)) *
          p.1 ^ k * (1 - p.1) ^ (3 - k) := by
    intro p ω
    dsimp only [Rtilde]
    rw [effQuantReward_binary Q R (by omega : 2 ≤ 4) (simplex3 p) (hsum_s3 p) hbin ω, hJ_s3 p]
    norm_num
  have hdep : ∀ (p : ℝ × ℝ) (ω : Fin 3), Rtilde (p.1, p.2) ω = Rtilde (p.1, 0) ω := by
    intro p ω
    rw [hRtilde_eq (p.1, p.2) ω, hRtilde_eq (p.1, 0) ω]
  have hF1_zero : ∀ p : ℝ × ℝ, F₁ p = 0 := by
    intro p
    dsimp only [F₁]
    rw [hRtilde_eq p 1, hRtilde_eq p 2]
    have hR12 : R 1 = R 2 := by simp [R]
    rw [hR12, sub_self]
  have hF0_eq : ∀ p : ℝ × ℝ, F₀ p = bernsteinField 3 (binaryQuantCoeff Q 4) p.1 := by
    intro p
    dsimp only [F₀]
    rw [hRtilde_eq p 0, hRtilde_eq p 2]
    unfold bernsteinField binaryQuantCoeff
    rw [← Finset.sum_sub_distrib]
    refine Finset.sum_congr rfl fun k _ => ?_
    have hR0 : R 0 = 1 := rfl
    have hR2 : R 2 = 0 := rfl
    rw [hR0, hR2]
    have hneg : (0 : ℝ) - (k : ℝ) / ((4 : ℝ) - 1) = -(k : ℝ) / ((4 : ℝ) - 1) := by ring
    have hcast4 : ((4 : ℕ) : ℝ) = (4 : ℝ) := by norm_num
    rw [hneg, hcast4]; ring
  have hcurl : ∀ p : ℝ × ℝ, fderiv ℝ F₁ p (1, 0) - fderiv ℝ F₀ p (0, 1) = 0 := by
    intro p
    have hF1fun : F₁ = fun _ : ℝ × ℝ => (0 : ℝ) := funext hF1_zero
    have hF0fun : F₀ = fun q : ℝ × ℝ => bernsteinField 3 (binaryQuantCoeff Q 4) q.1 :=
      funext hF0_eq
    have hd1 : fderiv ℝ F₁ p (1, 0) = 0 := by
      rw [hF1fun, fderiv_const_apply]; rfl
    have hpoly : DifferentiableAt ℝ (bernsteinField 3 (binaryQuantCoeff Q 4)) p.1 := by
      unfold bernsteinField
      apply DifferentiableAt.fun_sum
      intro k _
      exact (((differentiableAt_const _).mul (differentiableAt_id.pow k)).mul
        (((differentiableAt_const (1 : ℝ)).sub differentiableAt_id).pow (3 - k)))
    have hcomp : HasFDerivAt F₀
        ((fderiv ℝ (bernsteinField 3 (binaryQuantCoeff Q 4)) p.1).comp
          (ContinuousLinearMap.fst ℝ ℝ ℝ)) p := by
      rw [hF0fun]
      exact hpoly.hasFDerivAt.comp p (hasFDerivAt_fst (𝕜 := ℝ) (E := ℝ) (F := ℝ) (p := p))
    rw [hd1, hcomp.fderiv]
    simp
  refine ⟨hdep, hF1_zero, hcurl, ?_, ?_⟩
  · intro p hp1 hp2 hp12
    have hpos : ∀ ω : Fin 3, 0 < simplex3 p ω := by
      intro ω; fin_cases ω <;> simp [simplex3] <;> linarith
    have hdiff : ∀ ω : Fin 3, DifferentiableAt ℝ (fun q : ℝ × ℝ => simplex3 q ω) p := by
      intro ω; fin_cases ω
      · exact differentiableAt_fst
      · exact differentiableAt_snd
      · exact ((differentiableAt_const (1 : ℝ)).sub differentiableAt_fst).sub differentiableAt_snd
    have hsum_nhds : ∀ᶠ q in 𝓝 p, ∑ ω : Fin 3, simplex3 q ω = 1 :=
      Filter.Eventually.of_forall hsum_s3
    have hgen := W4_1a_GeneralBinaryLOOQuantExact (by omega : 2 ≤ 4) simplex3 Q R p hbin hpos hdiff hsum_nhds
    have hJfun : (fun q : ℝ × ℝ => binaryQuantPotential Q 4 (expectedVal (simplex3 q) R)) =
        (fun q : ℝ × ℝ => binaryQuantPotential Q 4 q.1) := by
      funext q; rw [hJ_s3 q]
    rwa [hJfun] at hgen
  · intro θ
    have hZpos : ∀ θ' : ℝ × ℝ, 0 < Real.exp θ'.1 + Real.exp θ'.2 + 1 := fun _ => by positivity
    have hpos : ∀ ω : Fin 3, 0 < softmax3 θ ω := by
      intro ω
      have hZ := hZpos θ
      fin_cases ω <;> simp only [softmax3] <;> positivity
    have hdiff : ∀ ω : Fin 3, DifferentiableAt ℝ (fun θ' : ℝ × ℝ => softmax3 θ' ω) θ := by
      have h1 : ContDiff ℝ 2 (fun θ' : ℝ × ℝ => Real.exp θ'.1) := Real.contDiff_exp.comp contDiff_fst
      have h2 : ContDiff ℝ 2 (fun θ' : ℝ × ℝ => Real.exp θ'.2) := Real.contDiff_exp.comp contDiff_snd
      have hZ : ContDiff ℝ 2 (fun θ' : ℝ × ℝ => Real.exp θ'.1 + Real.exp θ'.2 + 1) :=
        (h1.add h2).add contDiff_const
      intro ω; fin_cases ω
      · exact (h1.div hZ (fun θ' => ne_of_gt (hZpos θ'))).differentiable two_ne_zero θ
      · exact (h2.div hZ (fun θ' => ne_of_gt (hZpos θ'))).differentiable two_ne_zero θ
      · exact ((contDiff_const (c := (1 : ℝ))).div hZ (fun θ' => ne_of_gt (hZpos θ'))).differentiable two_ne_zero θ
    have hsum_nhds : ∀ᶠ θ' in 𝓝 θ, ∑ ω : Fin 3, softmax3 θ' ω = 1 := by
      refine Filter.Eventually.of_forall fun θ' => ?_
      rw [Fin.sum_univ_three]
      have hZ : Real.exp θ'.1 + Real.exp θ'.2 + 1 ≠ 0 := ne_of_gt (hZpos θ')
      simp [softmax3]
      field_simp [hZ]
    have hgen := W4_1a_GeneralBinaryLOOQuantExact (by omega : 2 ≤ 4) softmax3 Q R θ hbin hpos hdiff hsum_nhds
    have hJfun : (fun θ' : ℝ × ℝ => binaryQuantPotential Q 4 (expectedVal (softmax3 θ') R)) =
        (fun θ' : ℝ × ℝ => binaryQuantPotential Q 4 (softmax3 θ' 0)) := by
      funext θ'
      congr 1
      unfold expectedVal
      rw [Fin.sum_univ_three]
      simp [R]
    rwa [hJfun] at hgen

end Wave4QuantCurl
