import HaloUnified.Wave5.THMD2D7.D7_1_CenteredExcessMassEntropyMonoid
import Mathlib.Analysis.Calculus.MeanValue
import Mathlib.Analysis.SpecialFunctions.ExpDeriv
import Mathlib.Analysis.SpecialFunctions.Log.Deriv

/-!
# THM-D7 (Part 2): Softmax Log-Ratio & Grönwall Relative Entropy Stability

Formalizes Theorem 3 (and the exact entropy gradient of Theorem 1) of `THM-D7`:
- **Softmax / LSE / Log-Prob Perturbation Bounds (`D7_2_SoftmaxRatioStability`)**:
  If `∀ i, |zhat i - z i| ≤ Δ` (`Δ ≥ 0`), then:
  * `exp(-2Δ) * softmax z i ≤ softmax zhat i ≤ exp(2Δ) * softmax z i`,
  * `|logSumExp zhat - logSumExp z| ≤ Δ`,
  * `|log (softmax zhat i) - log (softmax z i)| ≤ 2Δ`.
- **Key Structural Deviation Bound (`D7_2_ExpectedAbsDeviationLeTwoEntropy`)**:
  `E_p |z - μ| ≤ 2 * (m - μ) ≤ 2 * H(softmax z)` for ALL logit vectors `z : Fin n → ℝ`
  (down to arbitrarily small near-one-hot entropy `H → 0⁺`), with `H(softmax z) > 0` whenever
  `2 ≤ n`.
- **Exact Entropy Directional Derivative (`D7_2_EntropyDirectionalDeriv`)**:
  `d/dt H(softmax (z + t δ)) = - ∑_i p_i(t) * (z_i(t) - μ(t)) * δ_i`.
- **Grönwall Relative Entropy Stability (`D7_2_GronwallEntropyStability`)**:
  Integrating `|h'(t)| ≤ 2Δ * h(t)` along the logit segment `z + t(zhat - z)` proves:
  * `exp(-2Δ) * H(z) ≤ H(zhat) ≤ exp(2Δ) * H(z)` unconditionally for all `z, zhat`,
  * `H(zhat) / H(z) ∈ [exp(-2Δ), exp(2Δ)]` for every `H(z) > 0`,
  * `|H(zhat) - H(z)| ≤ (exp(2Δ) - 1) * H(z)` (relative error independent of how small `H` is!).
- **Excess-Mass `log1p` Arithmetic Stability (`D7_2_Log1pRelativeStability`)**:
  `|log(1 + x(1 + θ)) - log(1 + x)| ≤ |θ| * log(1 + x)` for all `x ≥ 0` and `|θ| ≤ 1`.
-/

open scoped BigOperators

namespace Wave5THMD2D7

/-! ### Part 1: Softmax Multiplicative Ratio, LSE 1-Lipschitz, and Log-Prob 2-Lipschitz Bounds -/

lemma sum_exp_perturbation_bounds {n : ℕ} {z zhat : Fin n → ℝ} {Δ : ℝ}
    (hΔ : ∀ i, |zhat i - z i| ≤ Δ) :
    Real.exp (-Δ) * (∑ i, Real.exp (z i)) ≤ ∑ i, Real.exp (zhat i) ∧
    ∑ i, Real.exp (zhat i) ≤ Real.exp Δ * (∑ i, Real.exp (z i)) := by
  have hlo : ∀ i : Fin n, Real.exp (-Δ) * Real.exp (z i) ≤ Real.exp (zhat i) := by
    intro i
    rw [← Real.exp_add]
    apply Real.exp_le_exp.mpr
    have hi := (abs_le.mp (hΔ i)).1
    linarith
  have hhi : ∀ i : Fin n, Real.exp (zhat i) ≤ Real.exp Δ * Real.exp (z i) := by
    intro i
    rw [← Real.exp_add]
    apply Real.exp_le_exp.mpr
    have hi := (abs_le.mp (hΔ i)).2
    linarith
  constructor
  · rw [Finset.mul_sum]
    exact Finset.sum_le_sum (fun i _ => hlo i)
  · rw [Finset.mul_sum]
    exact Finset.sum_le_sum (fun i _ => hhi i)

/-- **THM-D7 Theorem 3(a-b) (`D7_2_SoftmaxRatioStability`)**:
Under `ℓ_∞` logit perturbation `∀ i, |zhat i - z i| ≤ Δ`:
1. Softmax probabilities satisfy `exp(-2Δ) * p_i ≤ p̂_i ≤ exp(2Δ) * p_i` for every `i`.
2. Log-Sum-Exp is 1-Lipschitz: `|logSumExp zhat - logSumExp z| ≤ Δ`.
3. Log-probabilities are 2-Lipschitz: `|log p̂_i - log p_i| ≤ 2Δ`. -/
theorem D7_2_SoftmaxRatioStability {n : ℕ} (hn : 0 < n)
    {z zhat : Fin n → ℝ} {Δ : ℝ}
    (hΔ : ∀ i, |zhat i - z i| ≤ Δ) :
    (∀ i, Real.exp (-2 * Δ) * softmax z i ≤ softmax zhat i ∧
          softmax zhat i ≤ Real.exp (2 * Δ) * softmax z i) ∧
    |logSumExp zhat - logSumExp z| ≤ Δ ∧
    (∀ i, |Real.log (softmax zhat i) - Real.log (softmax z i)| ≤ 2 * Δ) := by
  set Z : ℝ := ∑ j, Real.exp (z j)
  set Zhat : ℝ := ∑ j, Real.exp (zhat j)
  have hZ : 0 < Z := sum_exp_pos hn z
  have hZhat : 0 < Zhat := sum_exp_pos hn zhat
  obtain ⟨hZ_lo, hZ_hi⟩ := sum_exp_perturbation_bounds hΔ
  have hsoft : ∀ i, Real.exp (-2 * Δ) * softmax z i ≤ softmax zhat i ∧
      softmax zhat i ≤ Real.exp (2 * Δ) * softmax z i := by
    intro i
    have hi := abs_le.mp (hΔ i)
    have hnum_lo : Real.exp (-Δ) * Real.exp (z i) ≤ Real.exp (zhat i) := by
      rw [← Real.exp_add]; exact Real.exp_le_exp.mpr (by linarith)
    have hnum_hi : Real.exp (zhat i) ≤ Real.exp Δ * Real.exp (z i) := by
      rw [← Real.exp_add]; exact Real.exp_le_exp.mpr (by linarith)
    constructor
    · unfold softmax
      have h1 : Real.exp (-Δ) * Real.exp (z i) / (Real.exp Δ * Z) ≤ Real.exp (zhat i) / Zhat := by
        calc
          Real.exp (-Δ) * Real.exp (z i) / (Real.exp Δ * Z)
              ≤ Real.exp (zhat i) / (Real.exp Δ * Z) :=
                div_le_div_of_nonneg_right hnum_lo (le_of_lt (mul_pos (Real.exp_pos Δ) hZ))
          _ ≤ Real.exp (zhat i) / Zhat :=
                div_le_div_of_nonneg_left (le_of_lt (Real.exp_pos _)) hZhat hZ_hi
      have hsimp : Real.exp (-Δ) * Real.exp (z i) / (Real.exp Δ * Z) =
          Real.exp (-2 * Δ) * (Real.exp (z i) / Z) := by
        have hratio : Real.exp (-Δ) / Real.exp Δ = Real.exp (-2 * Δ) := by
          rw [← Real.exp_sub]; ring_nf
        calc
          Real.exp (-Δ) * Real.exp (z i) / (Real.exp Δ * Z)
              = (Real.exp (-Δ) / Real.exp Δ) * (Real.exp (z i) / Z) := by ring
          _ = Real.exp (-2 * Δ) * (Real.exp (z i) / Z) := by rw [hratio]
      simpa [hsimp] using h1
    · unfold softmax
      have h1 : Real.exp (zhat i) / Zhat ≤ Real.exp Δ * Real.exp (z i) / (Real.exp (-Δ) * Z) := by
        calc
          Real.exp (zhat i) / Zhat
              ≤ Real.exp (zhat i) / (Real.exp (-Δ) * Z) :=
                div_le_div_of_nonneg_left (le_of_lt (Real.exp_pos _))
                  (mul_pos (Real.exp_pos (-Δ)) hZ) hZ_lo
          _ ≤ Real.exp Δ * Real.exp (z i) / (Real.exp (-Δ) * Z) :=
                div_le_div_of_nonneg_right hnum_hi (le_of_lt (mul_pos (Real.exp_pos (-Δ)) hZ))
      have hsimp : Real.exp Δ * Real.exp (z i) / (Real.exp (-Δ) * Z) =
          Real.exp (2 * Δ) * (Real.exp (z i) / Z) := by
        have hratio : Real.exp Δ / Real.exp (-Δ) = Real.exp (2 * Δ) := by
          rw [← Real.exp_sub]; ring_nf
        calc
          Real.exp Δ * Real.exp (z i) / (Real.exp (-Δ) * Z)
              = (Real.exp Δ / Real.exp (-Δ)) * (Real.exp (z i) / Z) := by ring
          _ = Real.exp (2 * Δ) * (Real.exp (z i) / Z) := by rw [hratio]
      simpa [hsimp] using h1
  have hlse : |logSumExp zhat - logSumExp z| ≤ Δ := by
    unfold logSumExp
    have hlo_log : -Δ + Real.log Z ≤ Real.log Zhat := by
      have h1 := Real.log_le_log (mul_pos (Real.exp_pos (-Δ)) hZ) hZ_lo
      rwa [Real.log_mul (ne_of_gt (Real.exp_pos (-Δ))) (ne_of_gt hZ), Real.log_exp] at h1
    have hhi_log : Real.log Zhat ≤ Δ + Real.log Z := by
      have h1 := Real.log_le_log hZhat hZ_hi
      rwa [Real.log_mul (ne_of_gt (Real.exp_pos Δ)) (ne_of_gt hZ), Real.log_exp] at h1
    exact abs_le.mpr ⟨by linarith, by linarith⟩
  have hlogp : ∀ i, |Real.log (softmax zhat i) - Real.log (softmax z i)| ≤ 2 * Δ := by
    intro i
    rw [log_softmax_eq hn zhat i, log_softmax_eq hn z i]
    have hrew : (zhat i - logSumExp zhat) - (z i - logSumExp z) =
        (zhat i - z i) - (logSumExp zhat - logSumExp z) := by ring
    rw [hrew]
    calc
      |(zhat i - z i) - (logSumExp zhat - logSumExp z)|
          ≤ |zhat i - z i| + |logSumExp zhat - logSumExp z| := abs_sub _ _
      _ ≤ Δ + Δ := add_le_add (hΔ i) hlse
      _ = 2 * Δ := by ring
  exact ⟨hsoft, hlse, hlogp⟩

/-! ### Part 2: Nonnegativity, Positivity, and the Key Deviation Bound `E_p |z - μ| ≤ 2 H(z)` -/

lemma shannonEntropy_softmax_nonneg {n : ℕ} (hn : 0 < n) (z : Fin n → ℝ) :
    0 ≤ shannonEntropy (softmax z) := by
  obtain ⟨st, _, _, _, _, _, _, _, _, hent, hlog_nn, hrat_nn, _, _, _, _⟩ :=
    D7_1_CenteredExcessMassEntropyMonoid hn z ⟨0, hn⟩
  rw [hent]
  exact add_nonneg hlog_nn hrat_nn

/-- For any multi-class distribution (`2 ≤ n`), softmax Shannon entropy is strictly positive
(certifying that the `THM-D7` Theorem 3 ratio form `H(zhat)/H(z) ∈ [e^{-2Δ}, e^{2Δ}]` is
non-vacuous for all `z : Fin n → ℝ`). -/
theorem shannonEntropy_softmax_pos {n : ℕ} (hn : 2 ≤ n) (z : Fin n → ℝ) :
    0 < shannonEntropy (softmax z) := by
  have hn0 : 0 < n := lt_of_lt_of_le (by decide : 0 < 2) hn
  obtain ⟨st, _, hm, _, _, _, _, _, herase, hent, _, hrat_nn, _, _, _, _⟩ :=
    D7_1_CenteredExcessMassEntropyMonoid hn0 z ⟨0, hn0⟩
  have hne : (Finset.univ : Finset (Fin n)).Nonempty := ⟨⟨0, hn0⟩, Finset.mem_univ _⟩
  obtain ⟨i_star, _, hz_star⟩ := Finset.exists_mem_eq_sup' hne z
  have hz_star_eq : z i_star = st.m := by rw [hm, hz_star]
  have hs'_eq := herase i_star hz_star_eq
  -- Pick a second index `j ≠ i_star` since `2 ≤ n`.
  have hex_other : ∃ j : Fin n, j ≠ i_star := by
    by_cases h0 : (⟨0, hn0⟩ : Fin n) = i_star
    · refine ⟨⟨1, hn⟩, ?_⟩
      intro heq
      have h01 : (⟨0, hn0⟩ : Fin n) = ⟨1, hn⟩ := h0.trans heq.symm
      have : (0 : ℕ) = 1 := congrArg Fin.val h01
      omega
    · exact ⟨⟨0, hn0⟩, h0⟩
  obtain ⟨j, hj_ne⟩ := hex_other
  have hj_mem : j ∈ Finset.univ.erase i_star := Finset.mem_erase.mpr ⟨hj_ne, Finset.mem_univ j⟩
  have hs'_pos : 0 < st.s' := by
    rw [hs'_eq]
    exact Finset.sum_pos' (fun k _ => le_of_lt (Real.exp_pos _))
      ⟨j, hj_mem, Real.exp_pos _⟩
  have hlog_pos : 0 < Real.log (1 + st.s') := Real.log_pos (by linarith)
  rw [hent]
  linarith

/-- **Key Structural Inequality of `THM-D7` §4(c) (`D7_2_ExpectedAbsDeviationLeTwoEntropy`)**:
For every nonempty logit vector `z : Fin n → ℝ` with `m = max_i z_i` and `μ = ∑_i p_i z_i`:
1. `∑_i p_i * |z_i - μ| ≤ 2 * (m - μ)`,
2. `m - μ ≤ H(softmax z)`,
3. `∑_i p_i * |z_i - μ| ≤ 2 * H(softmax z)`. -/
theorem D7_2_ExpectedAbsDeviationLeTwoEntropy {n : ℕ} (hn : 0 < n) (z : Fin n → ℝ) :
    let p := softmax z
    let m := Finset.univ.sup' ⟨⟨0, hn⟩, Finset.mem_univ _⟩ z
    let μ := ∑ i, p i * z i
    (∑ i, p i * |z i - μ| ≤ 2 * (m - μ)) ∧
    (m - μ ≤ shannonEntropy p) ∧
    (∑ i, p i * |z i - μ| ≤ 2 * shannonEntropy p) := by
  dsimp only
  set p := softmax z
  have hne : (Finset.univ : Finset (Fin n)).Nonempty := ⟨⟨0, hn⟩, Finset.mem_univ _⟩
  set m := Finset.univ.sup' hne z
  set μ := ∑ i, p i * z i
  obtain ⟨st, _, hm, _, _, _, _, _, _, hent, hlog_nn, _, _, _, _, hmean⟩ :=
    D7_1_CenteredExcessMassEntropyMonoid hn z ⟨0, hn⟩
  have hm_gap : m - μ = st.t / (1 + st.s') := by
    have hm_eq : m = st.m := hm.symm
    have hμ_eq : μ = st.m - st.t / (1 + st.s') := hmean
    linarith
  have hgap_le_H : m - μ ≤ shannonEntropy p := by
    change m - μ ≤ shannonEntropy (softmax z)
    rw [hent, hm_gap]
    linarith
  have hm_ge_μ : 0 ≤ m - μ := by
    have hterm : ∀ i : Fin n, 0 ≤ p i * (m - z i) := fun i =>
      mul_nonneg (le_of_lt (softmax_pos hn z i))
        (sub_nonneg.mpr (Finset.le_sup' (f := z) (Finset.mem_univ i)))
    have hsum_gap : ∑ i : Fin n, p i * (m - z i) = m - μ := by
      have : ∀ i : Fin n, p i * (m - z i) = p i * m - p i * z i := fun i => by ring
      simp_rw [this]
      rw [Finset.sum_sub_distrib, ← Finset.sum_mul, softmax_sum_one hn z, one_mul]
    rw [← hsum_gap]
    exact Finset.sum_nonneg (fun i _ => hterm i)
  have hdev_le : ∑ i : Fin n, p i * |z i - μ| ≤ 2 * (m - μ) := by
    have hpt : ∀ i : Fin n, p i * |z i - μ| ≤ p i * ((m - μ) + (m - z i)) := by
      intro i
      have hmzi : 0 ≤ m - z i := sub_nonneg.mpr (Finset.le_sup' (f := z) (Finset.mem_univ i))
      have habs : |z i - μ| ≤ (m - μ) + (m - z i) := by
        have hrew : z i - μ = (m - μ) - (m - z i) := by ring
        rw [hrew]
        calc
          |(m - μ) - (m - z i)| ≤ |m - μ| + |m - z i| := abs_sub _ _
          _ = (m - μ) + (m - z i) := by rw [abs_of_nonneg hm_ge_μ, abs_of_nonneg hmzi]
      exact mul_le_mul_of_nonneg_left habs (le_of_lt (softmax_pos hn z i))
    have hsum_rhs : ∑ i : Fin n, p i * ((m - μ) + (m - z i)) = 2 * (m - μ) := by
      have : ∀ i : Fin n, p i * ((m - μ) + (m - z i)) =
          p i * (2 * m - μ) - p i * z i := fun i => by ring
      simp_rw [this]
      rw [Finset.sum_sub_distrib, ← Finset.sum_mul, softmax_sum_one hn z, one_mul]
      ring
    calc
      ∑ i : Fin n, p i * |z i - μ|
          ≤ ∑ i : Fin n, p i * ((m - μ) + (m - z i)) := Finset.sum_le_sum (fun i _ => hpt i)
      _ = 2 * (m - μ) := hsum_rhs
  exact ⟨hdev_le, hgap_le_H, by linarith⟩

/-! ### Part 3: Exact Directional Derivative of Softmax Shannon Entropy -/

/-- Helper: `HasDerivAt` for finite sums over `Finset`. -/
lemma hasDerivAt_finset_sum {ι : Type*} (s : Finset ι) (f f' : ι → ℝ → ℝ) (t : ℝ)
    (hf : ∀ i ∈ s, HasDerivAt (f i) (f' i t) t) :
    HasDerivAt (fun x : ℝ => ∑ i ∈ s, f i x) (∑ i ∈ s, f' i t) t := by
  induction s using Finset.cons_induction with
  | empty => simpa using hasDerivAt_const t (0 : ℝ)
  | cons a s ha ih =>
      simp only [Finset.sum_cons]
      have ha' := hf a (Finset.mem_cons_self a s)
      have hs' := ih (fun i hi => hf i (Finset.mem_cons_of_mem hi))
      exact ha'.add hs'

/-- **Exact Directional Derivative of Softmax Shannon Entropy (`THM-D7` Theorem 1 & §4(c))**:
Along any ray `γ(s) = z + s • δ`,
`d/ds H(softmax (z + s δ))|_{s=t} = - ∑_i p_i(t) * (γ(t)_i - μ(t)) * δ_i`. -/
theorem D7_2_EntropyDirectionalDeriv {n : ℕ} (hn : 0 < n) (z δ : Fin n → ℝ) (t : ℝ) :
    let γ : ℝ → Fin n → ℝ := fun s i => z i + s * δ i
    let p := softmax (γ t)
    let μ := ∑ j, p j * γ t j
    HasDerivAt (fun s => shannonEntropy (softmax (γ s)))
      (- ∑ i, p i * (γ t i - μ) * δ i) t := by
  dsimp only
  set γ : ℝ → Fin n → ℝ := fun s i => z i + s * δ i
  set Z : ℝ → ℝ := fun s => ∑ i, Real.exp (γ s i)
  set W : ℝ → ℝ := fun s => ∑ i, Real.exp (γ s i) * γ s i
  set Z' : ℝ := ∑ i, Real.exp (γ t i) * δ i
  set W' : ℝ := ∑ i, Real.exp (γ t i) * δ i * (γ t i + 1)
  have hγ_deriv : ∀ i : Fin n, HasDerivAt (fun s => γ s i) (δ i) t := by
    intro i
    have h : HasDerivAt (fun s : ℝ => z i + s * δ i) (1 * δ i) t :=
      ((hasDerivAt_id t).mul_const (δ i)).const_add (z i)
    rwa [one_mul] at h
  have hexp_deriv : ∀ i : Fin n,
      HasDerivAt (fun s => Real.exp (γ s i)) (Real.exp (γ t i) * δ i) t :=
    fun i => (hγ_deriv i).exp
  have hZ_deriv : HasDerivAt Z Z' t :=
    hasDerivAt_finset_sum Finset.univ (fun i s => Real.exp (γ s i))
      (fun i s => Real.exp (γ s i) * δ i) t (fun i _ => hexp_deriv i)
  have hW_deriv : HasDerivAt W W' t := by
    refine hasDerivAt_finset_sum Finset.univ
      (fun i s => Real.exp (γ s i) * γ s i)
      (fun i s => Real.exp (γ s i) * δ i * (γ s i + 1)) t ?_
    intro i _
    have hmul := (hexp_deriv i).mul (hγ_deriv i)
    have hsimp : Real.exp (γ t i) * δ i * γ t i + Real.exp (γ t i) * δ i =
        Real.exp (γ t i) * δ i * (γ t i + 1) := by ring
    rw [← hsimp]
    exact hmul
  have hZt_pos : 0 < Z t := sum_exp_pos hn (γ t)
  have hZt_ne : Z t ≠ 0 := ne_of_gt hZt_pos
  have hlogZ_deriv : HasDerivAt (fun s => Real.log (Z s)) (Z' / Z t) t :=
    hZ_deriv.log hZt_ne
  have hWZ_deriv : HasDerivAt (fun s => W s / Z s) ((W' * Z t - W t * Z') / Z t ^ 2) t :=
    hW_deriv.div hZ_deriv hZt_ne
  have hsub_deriv : HasDerivAt (fun s => Real.log (Z s) - W s / Z s)
      (Z' / Z t - (W' * Z t - W t * Z') / Z t ^ 2) t :=
    hlogZ_deriv.sub hWZ_deriv
  have hfun_eq : (fun s => shannonEntropy (softmax (γ s))) =
      (fun s => Real.log (Z s) - W s / Z s) := by
    funext s
    rw [shannonEntropy_softmax_eq hn (γ s)]
    unfold logSumExp softmax
    have hsum : ∑ i : Fin n, Real.exp (γ s i) / Z s * γ s i = W s / Z s := by
      rw [Finset.sum_div]
      refine Finset.sum_congr rfl ?_
      intro i _
      ring
    exact congrArg (Real.log (Z s) - ·) hsum
  have hder_eq : Z' / Z t - (W' * Z t - W t * Z') / Z t ^ 2 =
      - ∑ i : Fin n, softmax (γ t) i * (γ t i - ∑ j, softmax (γ t) j * γ t j) * δ i := by
    set μ : ℝ := ∑ j, softmax (γ t) j * γ t j
    have hμ_eq : W t / Z t = μ := by
      dsimp only [μ, softmax, W, Z]
      rw [Finset.sum_div]
      refine Finset.sum_congr rfl ?_
      intro j _
      ring
    have hZ'_div : Z' / Z t = ∑ i, softmax (γ t) i * δ i := by
      dsimp only [softmax, Z', Z]
      rw [Finset.sum_div]
      refine Finset.sum_congr rfl ?_
      intro i _
      ring
    have hW'_div : W' / Z t = ∑ i, softmax (γ t) i * δ i * (γ t i + 1) := by
      dsimp only [softmax, W', Z]
      rw [Finset.sum_div]
      refine Finset.sum_congr rfl ?_
      intro i _
      ring
    have hsplit : Z' / Z t - (W' * Z t - W t * Z') / Z t ^ 2 =
        Z' / Z t - W' / Z t + (W t / Z t) * (Z' / Z t) := by
      field_simp [hZt_ne]
      ring
    rw [hsplit, hμ_eq, hZ'_div, hW'_div, Finset.mul_sum]
    rw [← Finset.sum_sub_distrib, ← Finset.sum_add_distrib, ← Finset.sum_neg_distrib]
    refine Finset.sum_congr rfl ?_
    intro i _
    ring
  rw [hfun_eq, ← hder_eq]
  exact hsub_deriv

/-! ### Part 4: Grönwall Relative Entropy Stability (`THM-D7` Theorem 3(c)) -/

/-- **THM-D7 Theorem 3(c) (`D7_2_GronwallEntropyStability`)**:
For ANY `n > 0`, ANY logits `z, zhat : Fin n → ℝ`, and ANY `Δ ≥ 0` with `∀ i, |zhat i - z i| ≤ Δ`:
1. Unconditional multiplicative Grönwall stability:
   `exp(-2Δ) * H(softmax z) ≤ H(softmax zhat) ≤ exp(2Δ) * H(softmax z)`.
2. Relative / additive error bound independent of how small `H` is:
   `|H(softmax zhat) - H(softmax z)| ≤ (exp(2Δ) - 1) * H(softmax z)`.
3. Exact ratio bound whenever `H(softmax z) > 0` (which holds automatically for all `2 ≤ n`):
   `exp(-2Δ) ≤ H(softmax zhat) / H(softmax z) ≤ exp(2Δ)`. -/
theorem D7_2_GronwallEntropyStability {n : ℕ} (hn : 0 < n)
    {z zhat : Fin n → ℝ} {Δ : ℝ} (hΔ_nn : 0 ≤ Δ)
    (hΔ : ∀ i, |zhat i - z i| ≤ Δ) :
    (Real.exp (-2 * Δ) * shannonEntropy (softmax z) ≤ shannonEntropy (softmax zhat) ∧
     shannonEntropy (softmax zhat) ≤ Real.exp (2 * Δ) * shannonEntropy (softmax z)) ∧
    |shannonEntropy (softmax zhat) - shannonEntropy (softmax z)| ≤
      (Real.exp (2 * Δ) - 1) * shannonEntropy (softmax z) ∧
    (0 < shannonEntropy (softmax z) →
      Real.exp (-2 * Δ) ≤ shannonEntropy (softmax zhat) / shannonEntropy (softmax z) ∧
      shannonEntropy (softmax zhat) / shannonEntropy (softmax z) ≤ Real.exp (2 * Δ)) := by
  set δ : Fin n → ℝ := fun i => zhat i - z i
  set γ : ℝ → Fin n → ℝ := fun s i => z i + s * δ i
  set h : ℝ → ℝ := fun s => shannonEntropy (softmax (γ s))
  set h' : ℝ → ℝ := fun s =>
    - ∑ i, softmax (γ s) i * (γ s i - ∑ j, softmax (γ s) j * γ s j) * δ i
  have hh_deriv : ∀ t : ℝ, HasDerivAt h (h' t) t :=
    fun t => D7_2_EntropyDirectionalDeriv hn z δ t
  -- Pointwise differential inequality `|h'(t)| ≤ 2Δ * h(t)` for every `t : ℝ`.
  have hbound : ∀ t : ℝ, |h' t| ≤ 2 * Δ * h t := by
    intro t
    have hdev := (D7_2_ExpectedAbsDeviationLeTwoEntropy hn (γ t)).2.2
    have hstep1 : |h' t| ≤ ∑ i : Fin n,
        |softmax (γ t) i * (γ t i - ∑ j, softmax (γ t) j * γ t j) * δ i| := by
      dsimp only [h']
      rw [abs_neg]
      exact Finset.abs_sum_le_sum_abs _ _
    have hstep2 : ∑ i : Fin n,
        |softmax (γ t) i * (γ t i - ∑ j, softmax (γ t) j * γ t j) * δ i| ≤
        Δ * ∑ i : Fin n, softmax (γ t) i * |γ t i - ∑ j, softmax (γ t) j * γ t j| := by
      rw [Finset.mul_sum]
      refine Finset.sum_le_sum ?_
      intro i _
      have hp_pos : 0 ≤ softmax (γ t) i := le_of_lt (softmax_pos hn (γ t) i)
      rw [abs_mul, abs_mul, abs_of_nonneg hp_pos]
      have hmul := mul_le_mul_of_nonneg_left (hΔ i)
        (mul_nonneg hp_pos (abs_nonneg (γ t i - ∑ j, softmax (γ t) j * γ t j)))
      dsimp only [δ]
      linarith
    have hstep3 : Δ * ∑ i : Fin n, softmax (γ t) i * |γ t i - ∑ j, softmax (γ t) j * γ t j| ≤
        Δ * (2 * h t) :=
      mul_le_mul_of_nonneg_left hdev hΔ_nn
    linarith
  have hγ0 : γ 0 = z := by funext i; simp [γ]
  have hγ1 : γ 1 = zhat := by funext i; simp [γ, δ]
  -- Upper Grönwall integration via `g₁(t) = exp(-2Δ t) * h(t)`, nonincreasing on `ℝ`.
  have hupper : h 1 ≤ Real.exp (2 * Δ) * h 0 := by
    set g₁ : ℝ → ℝ := fun t => Real.exp (-(2 * Δ) * t) * h t
    have hg₁_deriv : ∀ t : ℝ, HasDerivAt g₁
        (Real.exp (-(2 * Δ) * t) * (h' t - 2 * Δ * h t)) t := by
      intro t
      have hexp : HasDerivAt (fun s : ℝ => Real.exp (-(2 * Δ) * s))
          (Real.exp (-(2 * Δ) * t) * (-(2 * Δ))) t := by
        have hlin : HasDerivAt (fun s : ℝ => -(2 * Δ) * s) (-(2 * Δ)) t := by
          simpa using (hasDerivAt_id t).const_mul (-(2 * Δ))
        exact hlin.exp
      have hprod := hexp.mul (hh_deriv t)
      have hsimp : Real.exp (-(2 * Δ) * t) * -(2 * Δ) * h t + Real.exp (-(2 * Δ) * t) * h' t =
          Real.exp (-(2 * Δ) * t) * (h' t - 2 * Δ * h t) := by ring
      rw [← hsimp]
      exact hprod
    have hg₁_diff : Differentiable ℝ g₁ := fun t => (hg₁_deriv t).differentiableAt
    have hg₁_nonpos : ∀ t : ℝ, deriv g₁ t ≤ 0 := by
      intro t
      rw [(hg₁_deriv t).deriv]
      have hle : h' t ≤ 2 * Δ * h t := (abs_le.mp (hbound t)).2
      exact mul_nonpos_of_nonneg_of_nonpos (le_of_lt (Real.exp_pos _)) (by linarith)
    have hanti : Antitone g₁ := antitone_of_deriv_nonpos hg₁_diff hg₁_nonpos
    have h01 : g₁ 1 ≤ g₁ 0 := hanti (by norm_num : (0 : ℝ) ≤ 1)
    have h1 : Real.exp (-(2 * Δ)) * h 1 ≤ h 0 := by
      simpa [g₁] using h01
    have hmul := mul_le_mul_of_nonneg_left h1 (le_of_lt (Real.exp_pos (2 * Δ)))
    have hcancel : Real.exp (2 * Δ) * (Real.exp (-(2 * Δ)) * h 1) = h 1 := by
      rw [← mul_assoc, ← Real.exp_add]
      norm_num
    rw [hcancel] at hmul
    exact hmul
  -- Lower Grönwall integration via `g₂(t) = exp(2Δ t) * h(t)`, nondecreasing on `ℝ`.
  have hlower : Real.exp (-2 * Δ) * h 0 ≤ h 1 := by
    set g₂ : ℝ → ℝ := fun t => Real.exp ((2 * Δ) * t) * h t
    have hg₂_deriv : ∀ t : ℝ, HasDerivAt g₂
        (Real.exp ((2 * Δ) * t) * (h' t + 2 * Δ * h t)) t := by
      intro t
      have hexp : HasDerivAt (fun s : ℝ => Real.exp ((2 * Δ) * s))
          (Real.exp ((2 * Δ) * t) * (2 * Δ)) t := by
        have hlin : HasDerivAt (fun s : ℝ => (2 * Δ) * s) (2 * Δ) t := by
          simpa using (hasDerivAt_id t).const_mul (2 * Δ)
        exact hlin.exp
      have hprod := hexp.mul (hh_deriv t)
      have hsimp : Real.exp ((2 * Δ) * t) * (2 * Δ) * h t + Real.exp ((2 * Δ) * t) * h' t =
          Real.exp ((2 * Δ) * t) * (h' t + 2 * Δ * h t) := by ring
      rw [← hsimp]
      exact hprod
    have hg₂_diff : Differentiable ℝ g₂ := fun t => (hg₂_deriv t).differentiableAt
    have hg₂_nonneg : ∀ t : ℝ, 0 ≤ deriv g₂ t := by
      intro t
      rw [(hg₂_deriv t).deriv]
      have hge : -(2 * Δ * h t) ≤ h' t := (abs_le.mp (hbound t)).1
      exact mul_nonneg (le_of_lt (Real.exp_pos _)) (by linarith)
    have hmono : Monotone g₂ := monotone_of_deriv_nonneg hg₂_diff hg₂_nonneg
    have h01 : g₂ 0 ≤ g₂ 1 := hmono (by norm_num : (0 : ℝ) ≤ 1)
    have h1 : h 0 ≤ Real.exp (2 * Δ) * h 1 := by
      simpa [g₂] using h01
    have hmul := mul_le_mul_of_nonneg_left h1 (le_of_lt (Real.exp_pos (-(2 * Δ))))
    have hcancel : Real.exp (-(2 * Δ)) * (Real.exp (2 * Δ) * h 1) = h 1 := by
      rw [← mul_assoc, ← Real.exp_add]
      norm_num
    rw [hcancel] at hmul
    have hneg : -(2 * Δ) = -2 * Δ := by ring
    rwa [hneg] at hmul
  have hlo' : Real.exp (-2 * Δ) * shannonEntropy (softmax z) ≤ shannonEntropy (softmax zhat) := by
    simpa [h, hγ0, hγ1] using hlower
  have hhi' : shannonEntropy (softmax zhat) ≤ Real.exp (2 * Δ) * shannonEntropy (softmax z) := by
    simpa [h, hγ0, hγ1] using hupper
  -- Relative error `|H(zhat) - H(z)| ≤ (exp(2Δ) - 1) * H(z)` using `exp(2Δ) + exp(-2Δ) ≥ 2`.
  have hrel : |shannonEntropy (softmax zhat) - shannonEntropy (softmax z)| ≤
      (Real.exp (2 * Δ) - 1) * shannonEntropy (softmax z) := by
    have hH_nn : 0 ≤ shannonEntropy (softmax z) := shannonEntropy_softmax_nonneg hn z
    have hcosh : 2 ≤ Real.exp (2 * Δ) + Real.exp (-2 * Δ) := by
      have hsq : 0 ≤ (Real.exp Δ - Real.exp (-Δ)) ^ 2 := sq_nonneg _
      have hexp2 : Real.exp Δ ^ 2 = Real.exp (2 * Δ) := by
        rw [sq, ← Real.exp_add]; ring_nf
      have hexpm2 : Real.exp (-Δ) ^ 2 = Real.exp (-2 * Δ) := by
        rw [sq, ← Real.exp_add]; ring_nf
      have hprod : Real.exp Δ * Real.exp (-Δ) = 1 := by
        rw [← Real.exp_add]; norm_num
      nlinarith
    have hsym : 1 - Real.exp (-2 * Δ) ≤ Real.exp (2 * Δ) - 1 := by linarith
    have hmul_sym : (1 - Real.exp (-2 * Δ)) * shannonEntropy (softmax z) ≤
        (Real.exp (2 * Δ) - 1) * shannonEntropy (softmax z) :=
      mul_le_mul_of_nonneg_right hsym hH_nn
    exact abs_le.mpr ⟨by linarith, by linarith⟩
  have hratio : 0 < shannonEntropy (softmax z) →
      Real.exp (-2 * Δ) ≤ shannonEntropy (softmax zhat) / shannonEntropy (softmax z) ∧
      shannonEntropy (softmax zhat) / shannonEntropy (softmax z) ≤ Real.exp (2 * Δ) := by
    intro hHpos
    exact ⟨(le_div_iff₀ hHpos).mpr hlo', (div_le_iff₀ hHpos).mpr hhi'⟩
  exact ⟨⟨hlo', hhi'⟩, hrel, hratio⟩

/-- **Complete `THM-D7` Theorem 3 Stability Suite (`D7_2_FullStabilitySuite`)**:
For every multi-class distribution (`2 ≤ n`) under `∀ i, |zhat i - z i| ≤ Δ` (`Δ ≥ 0`),
certifies simultaneously:
- Softmax multiplicative stability `exp(-2Δ) * p_i ≤ p̂_i ≤ exp(2Δ) * p_i`,
- LSE 1-Lipschitz bound `|lse(zhat) - lse(z)| ≤ Δ`,
- Log-prob 2-Lipschitz bound `|log p̂_i - log p_i| ≤ 2Δ`,
- Strict positivity `0 < H(softmax z)`, and
- Exact Grönwall relative entropy ratio `H(softmax zhat) / H(softmax z) ∈ [exp(-2Δ), exp(2Δ)]`. -/
theorem D7_2_FullStabilitySuite {n : ℕ} (hn : 2 ≤ n)
    {z zhat : Fin n → ℝ} {Δ : ℝ} (hΔ_nn : 0 ≤ Δ)
    (hΔ : ∀ i, |zhat i - z i| ≤ Δ) :
    (∀ i, Real.exp (-2 * Δ) * softmax z i ≤ softmax zhat i ∧
          softmax zhat i ≤ Real.exp (2 * Δ) * softmax z i) ∧
    |logSumExp zhat - logSumExp z| ≤ Δ ∧
    (∀ i, |Real.log (softmax zhat i) - Real.log (softmax z i)| ≤ 2 * Δ) ∧
    0 < shannonEntropy (softmax z) ∧
    Real.exp (-2 * Δ) ≤ shannonEntropy (softmax zhat) / shannonEntropy (softmax z) ∧
    shannonEntropy (softmax zhat) / shannonEntropy (softmax z) ≤ Real.exp (2 * Δ) := by
  have hn0 : 0 < n := lt_of_lt_of_le (by decide : 0 < 2) hn
  obtain ⟨hsoft, hlse, hlogp⟩ := D7_2_SoftmaxRatioStability hn0 hΔ
  have hHpos : 0 < shannonEntropy (softmax z) := shannonEntropy_softmax_pos hn z
  obtain ⟨_, _, hratio⟩ := D7_2_GronwallEntropyStability hn0 hΔ_nn hΔ
  obtain ⟨hrlo, hrhi⟩ := hratio hHpos
  exact ⟨hsoft, hlse, hlogp, hHpos, hrlo, hrhi⟩

/-! ### Part 5: Arithmetic `log1p` Relative Stability (`THM-D7` §4(c)) -/

/-- **Excess-mass `log1p` relative stability (`THM-D7` §4(c))**:
For all excess masses `x ≥ 0` and relative perturbations `|θ| ≤ 1`:
`|log(1 + x(1 + θ)) - log(1 + x)| ≤ |θ| * log(1 + x)`.
Because `log1p(x)` amplifies relative error by at most `1`, accumulating nonnegative excess
mass `s'` preserves `O(u)` relative accuracy in `H = log1p(s') + t/(1+s')` all the way to
one-hot (`s' → 0⁺`). -/
theorem D7_2_Log1pRelativeStability {x θ : ℝ} (hx : 0 ≤ x) (hθ : |θ| ≤ 1) :
    |Real.log (1 + x * (1 + θ)) - Real.log (1 + x)| ≤ |θ| * Real.log (1 + x) := by
  have h1x : 0 < 1 + x := by linarith
  have hlog_nn : 0 ≤ Real.log (1 + x) := Real.log_nonneg (by linarith)
  by_cases hsign : 0 ≤ θ
  · -- Case `θ ≥ 0`: use `log(1 + u) ≤ u` and `x / (1 + x) ≤ log(1 + x)`.
    have h1xθ : 0 < 1 + x * (1 + θ) := by nlinarith
    have hge : Real.log (1 + x) ≤ Real.log (1 + x * (1 + θ)) :=
      Real.log_le_log h1x (by nlinarith)
    have hlog_diff : Real.log (1 + x * (1 + θ)) - Real.log (1 + x) =
        Real.log ((1 + x * (1 + θ)) / (1 + x)) :=
      (Real.log_div (ne_of_gt h1xθ) (ne_of_gt h1x)).symm
    have hle1 : Real.log ((1 + x * (1 + θ)) / (1 + x)) ≤
        (1 + x * (1 + θ)) / (1 + x) - 1 :=
      Real.log_le_sub_one_of_pos (div_pos h1xθ h1x)
    have hsimp : (1 + x * (1 + θ)) / (1 + x) - 1 = θ * (x / (1 + x)) := by
      field_simp [ne_of_gt h1x]
      ring
    have hx_le_log : x / (1 + x) ≤ Real.log (1 + x) := by
      have h := Real.one_sub_inv_le_log_of_pos h1x
      have hrew : 1 - (1 + x)⁻¹ = x / (1 + x) := by
        field_simp [ne_of_gt h1x]
        ring
      rwa [hrew] at h
    have hle2 : θ * (x / (1 + x)) ≤ θ * Real.log (1 + x) :=
      mul_le_mul_of_nonneg_left hx_le_log hsign
    rw [abs_of_nonneg (sub_nonneg.mpr hge), abs_of_nonneg hsign]
    linarith
  · -- Case `-1 ≤ θ < 0`: let `c = 1 + θ ∈ [0, 1]` and show `φ(u) = log(1 + c u) - c log(1 + u) ≥ 0`.
    push Not at hsign
    set c : ℝ := 1 + θ
    have hc_nn : 0 ≤ c := by have := (abs_le.mp hθ).1; linarith
    have hc_le1 : c ≤ 1 := by linarith
    have hle : Real.log (1 + x * c) ≤ Real.log (1 + x) := by
      have h1xc : 0 < 1 + x * c := by nlinarith
      exact Real.log_le_log h1xc (by nlinarith)
    have hconc : c * Real.log (1 + x) ≤ Real.log (1 + x * c) := by
      set φ : ℝ → ℝ := fun u => Real.log (1 + u * c) - c * Real.log (1 + u)
      have hφ_deriv : ∀ u ∈ Set.Ici (0 : ℝ),
          HasDerivAt φ (c / (1 + u * c) - c / (1 + u)) u := by
        intro u hu
        have hu' : 0 ≤ u := hu
        have h1uc : 0 < 1 + u * c := by nlinarith
        have h1u : 0 < 1 + u := by linarith
        have hlin1 : HasDerivAt (fun s : ℝ => 1 + s * c) c u := by
          have h : HasDerivAt (fun s : ℝ => 1 + s * c) (1 * c) u :=
            ((hasDerivAt_id u).mul_const c).const_add (1 : ℝ)
          rwa [one_mul] at h
        have hlog1 : HasDerivAt (fun s : ℝ => Real.log (1 + s * c)) (c / (1 + u * c)) u :=
          hlin1.log (ne_of_gt h1uc)
        have hlin2 : HasDerivAt (fun s : ℝ => 1 + s) 1 u :=
          (hasDerivAt_id u).const_add (1 : ℝ)
        have hlog2 : HasDerivAt (fun s : ℝ => Real.log (1 + s)) (1 / (1 + u)) u :=
          hlin2.log (ne_of_gt h1u)
        have hmul2 : HasDerivAt (fun s : ℝ => c * Real.log (1 + s)) (c * (1 / (1 + u))) u :=
          hlog2.const_mul c
        have hrew : c * (1 / (1 + u)) = c / (1 + u) := by ring
        rw [hrew] at hmul2
        exact hlog1.sub hmul2
      have hφ_cont : ContinuousOn φ (Set.Ici (0 : ℝ)) := fun u hu =>
        (hφ_deriv u hu).continuousAt.continuousWithinAt
      have hφ_diff : DifferentiableOn ℝ φ (interior (Set.Ici (0 : ℝ))) := by
        intro u hu
        exact (hφ_deriv u (interior_subset hu)).differentiableAt.differentiableWithinAt
      have hφ_nonneg : ∀ u ∈ interior (Set.Ici (0 : ℝ)), 0 ≤ deriv φ u := by
        intro u hu
        have hu_mem : u ∈ Set.Ici (0 : ℝ) := interior_subset hu
        have hu' : 0 ≤ u := hu_mem
        rw [(hφ_deriv u hu_mem).deriv]
        have h1uc : 0 < 1 + u * c := by nlinarith
        have h1u : 0 < 1 + u := by linarith
        have hle_den : 1 + u * c ≤ 1 + u := by nlinarith
        have hinv : (1 + u)⁻¹ ≤ (1 + u * c)⁻¹ := inv_anti₀ h1uc hle_den
        have hmul := mul_le_mul_of_nonneg_left hinv hc_nn
        simpa [div_eq_mul_inv] using sub_nonneg.mpr hmul
      have hmono : MonotoneOn φ (Set.Ici (0 : ℝ)) :=
        monotoneOn_of_deriv_nonneg (convex_Ici (0 : ℝ)) hφ_cont hφ_diff hφ_nonneg
      have h0x : φ 0 ≤ φ x := hmono (Set.mem_Ici.mpr le_rfl) (Set.mem_Ici.mpr hx) hx
      have hφ0 : φ 0 = 0 := by simp [φ]
      rw [hφ0] at h0x
      dsimp only [φ] at h0x
      linarith
    rw [abs_of_nonpos (sub_nonpos.mpr hle), abs_of_neg hsign]
    have hc_def : c = 1 + θ := rfl
    linarith

end Wave5THMD2D7
