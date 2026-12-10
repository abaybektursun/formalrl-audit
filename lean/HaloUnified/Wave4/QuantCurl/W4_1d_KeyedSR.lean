import HaloUnified.Wave4.QuantCurl.Core

open scoped BigOperators Topology

namespace Wave4QuantCurl

/-! ### 1. Formalization of `k`-Bit Uniform Stochastic Rounding (`THM-H10` Theorem 1) -/

/-- `k`-bit uniform stochastic rounding onto a dyadic grid of spacing `g > 0`:
decomposes `x / g = ⌊x / g⌋ + frac` (`frac ∈ [0, 1)`) and adds the uniform `k`-bit
dither key `ξ ∈ Fin (2 ^ k)`, rounding up iff `2^k * frac + ξ ≥ 2^k`. -/
noncomputable def srGrid (k : ℕ) (g : ℝ) (x : ℝ) (ξ : Fin (2 ^ k)) : ℝ :=
  let q : ℤ := ⌊x / g⌋
  let frac : ℝ := x / g - (q : ℝ)
  if (2 ^ k : ℝ) * frac + (ξ.val : ℝ) < (2 ^ k : ℝ) then
    (q : ℝ) * g
  else
    ((q : ℝ) + 1) * g

/-- Exact uniform expectation `E_ξ[srGrid k g x ξ]` over `ξ ~ Unif(Fin (2 ^ k))`. -/
noncomputable def srGridExp (k : ℕ) (g : ℝ) (x : ℝ) : ℝ :=
  ((1 : ℝ) / ((2 ^ k : ℕ) : ℝ)) * ∑ ξ : Fin (2 ^ k), srGrid k g x ξ

/-- Higher-precision dyadic subgrid predicate: `x` is representable at `k` extra bits
below grid spacing `g` (`x = m * (g / 2^k)` for some integer `m`, with `g > 0`). -/
def OnSubgrid (k : ℕ) (g x : ℝ) : Prop :=
  0 < g ∧ ∃ m : ℤ, x = (m : ℝ) * (g / ((2 ^ k : ℕ) : ℝ))

/-- Every 24-bit significand floating-point number (binary32 / FP32) lies on the `16`-bit
subgrid of its `(1, 8, 7)` BF16 binade spacing `g = 2^(e - 7)`. -/
theorem onSubgrid_fp32_to_bf16 (m e : ℤ) :
    OnSubgrid 16 ((2 : ℝ) ^ (e - 7)) ((m : ℝ) * (2 : ℝ) ^ (e - 23)) := by
  refine ⟨by positivity, m, ?_⟩
  have hpow : (2 : ℝ) ^ (e - 7) = (2 : ℝ) ^ (e - 23) * (2 : ℝ) ^ (16 : ℕ) :=
    zpow_shift_two (e - 23) (e - 7) 16 (by omega)
  rw [hpow]
  have h216 : ((2 ^ 16 : ℕ) : ℝ) ≠ 0 := by norm_num
  push_cast
  field_simp [h216]
  norm_num

private lemma card_fin_lt (N c : ℕ) (hc : c ≤ N) :
    (Finset.univ.filter (fun ξ : Fin N => ξ.val < c)).card = c := by
  have hbij : (Finset.univ.filter (fun ξ : Fin N => ξ.val < c)).card =
      (Finset.range c).card := by
    refine Finset.card_bij (fun ξ _ => ξ.val)
      (fun ξ hξ => Finset.mem_range.mpr (Finset.mem_filter.mp hξ).2)
      (fun a _ b _ hab => Fin.ext hab)
      (fun b hb => ?_)
    have hlt : b < c := Finset.mem_range.mp hb
    exact ⟨⟨b, lt_of_lt_of_le hlt hc⟩, Finset.mem_filter.mpr ⟨Finset.mem_univ _, hlt⟩, rfl⟩
  rw [hbij, Finset.card_range]

/-- Exact closed-form expectation of `k`-bit uniform stochastic rounding on any real `x`:
`E_ξ[SR_k(x)] = (⌊x / g⌋ + ⌊2^k * frac(x / g)⌋ / 2^k) * g`. -/
theorem srGridExp_eq_floor (k : ℕ) (g x : ℝ) :
    let q : ℤ := ⌊x / g⌋
    let frac : ℝ := x / g - (q : ℝ)
    let r : ℕ := ⌊(2 ^ k : ℝ) * frac⌋.toNat
    srGridExp k g x = ((q : ℝ) + (r : ℝ) / ((2 ^ k : ℕ) : ℝ)) * g := by
  intro q frac r
  set N : ℕ := 2 ^ k
  have hNpos : (0 : ℝ) < (N : ℝ) := by positivity
  have hNne : (N : ℝ) ≠ 0 := ne_of_gt hNpos
  have hNcast : (N : ℝ) = (2 ^ k : ℝ) := by simp [N]
  have hfrac0 : 0 ≤ frac := sub_nonneg.mpr (Int.floor_le (x / g))
  have hfrac1 : frac < 1 := by
    have := Int.lt_floor_add_one (x / g)
    linarith
  set t : ℝ := (2 ^ k : ℝ) * frac
  have ht0 : 0 ≤ t := mul_nonneg (by positivity) hfrac0
  have htN : t < (N : ℝ) := by
    rw [hNcast]
    have h2pos : (0 : ℝ) < (2 ^ k : ℝ) := by positivity
    nlinarith
  have hr_int : (r : ℤ) = ⌊t⌋ := Int.toNat_of_nonneg (Int.floor_nonneg.mpr ht0)
  have hr_le_t : (r : ℝ) ≤ t := by
    have : ((r : ℤ) : ℝ) ≤ t := by rw [hr_int]; exact Int.floor_le t
    exact_mod_cast this
  have ht_lt_r1 : t < (r : ℝ) + 1 := by
    have : t < ((r : ℤ) : ℝ) + 1 := by rw [hr_int]; exact Int.lt_floor_add_one t
    exact_mod_cast this
  have hr_lt_N : r < N := by
    have : (r : ℝ) < (N : ℝ) := lt_of_le_of_lt hr_le_t htN
    exact_mod_cast this
  -- Characterize the carry-free set `{ξ | t + ξ < N} = {ξ | ξ.val < N - r}`
  have hiff : ∀ ξ : Fin N, t + (ξ.val : ℝ) < (2 ^ k : ℝ) ↔ ξ.val < N - r := by
    intro ξ
    rw [← hNcast]
    constructor
    · intro hlt
      have h1 : (r : ℝ) + (ξ.val : ℝ) < (N : ℝ) := by linarith
      have h2 : r + ξ.val < N := by exact_mod_cast h1
      omega
    · intro hlt
      have h1 : r + ξ.val + 1 ≤ N := by omega
      have h2 : (r : ℝ) + (ξ.val : ℝ) + 1 ≤ (N : ℝ) := by exact_mod_cast h1
      linarith
  -- Compute the finite sum over `Fin N`
  set S : Finset (Fin N) := Finset.univ.filter (fun ξ : Fin N => ξ.val < N - r)
  have hsum_split : (∑ ξ : Fin N, srGrid k g x ξ) =
      (∑ ξ ∈ S, (q : ℝ) * g) + (∑ ξ ∈ Sᶜ, ((q : ℝ) + 1) * g) := by
    rw [← Finset.sum_add_sum_compl S (fun ξ : Fin N => srGrid k g x ξ)]
    congr 1
    · refine Finset.sum_congr rfl fun ξ hξ => ?_
      have hlt : ξ.val < N - r := (Finset.mem_filter.mp hξ).2
      have hc : (2 ^ k : ℝ) * frac + (ξ.val : ℝ) < (2 ^ k : ℝ) := (hiff ξ).mpr hlt
      unfold srGrid
      exact ite_eq_left hc
    · refine Finset.sum_congr rfl fun ξ hξ => ?_
      have hge : ¬ (ξ.val < N - r) := fun hlt =>
        (Finset.mem_compl.mp hξ) (Finset.mem_filter.mpr ⟨Finset.mem_univ ξ, hlt⟩)
      have hc : ¬ ((2 ^ k : ℝ) * frac + (ξ.val : ℝ) < (2 ^ k : ℝ)) :=
        fun h => hge ((hiff ξ).mp h)
      unfold srGrid
      exact ite_eq_right hc
  have hcardS : S.card = N - r := card_fin_lt N (N - r) (Nat.sub_le N r)
  have hcardSc : Sᶜ.card = r := by
    rw [Finset.card_compl, Fintype.card_fin, hcardS]
    omega
  unfold srGridExp
  change ((1 : ℝ) / (N : ℝ)) * (∑ ξ : Fin N, srGrid k g x ξ) =
    ((q : ℝ) + (r : ℝ) / (N : ℝ)) * g
  rw [hsum_split, Finset.sum_const, Finset.sum_const, nsmul_eq_mul, nsmul_eq_mul,
    hcardS, hcardSc]
  have hsub_cast : ((N - r : ℕ) : ℝ) = (N : ℝ) - (r : ℝ) := Nat.cast_sub (le_of_lt hr_lt_N)
  rw [hsub_cast]
  field_simp [hNne]
  ring

/-- **`THM-H10` Theorem 1 (Bias Bound + Exact Unbiasedness on Higher-Precision Subgrid):**
1. For EVERY `k : ℕ`, EVERY grid spacing `g > 0`, and EVERY real number `x : ℝ`:
   `0 ≤ x - E_ξ[SR_k(x)]` and `x - E_ξ[SR_k(x)] < g / 2^k`.
2. Whenever `x` lies on the `k`-bit higher-precision subgrid (`OnSubgrid k g x`, i.e.,
   `x = m * (g / 2^k)` with `g > 0`), stochastic rounding is **EXACTLY UNBIASED**:
   `E_ξ[SR_k(x)] = x` identically! -/
theorem W4_1d_THM_H10_SRUnbiased (k : ℕ) (g x : ℝ) (hg : 0 < g) :
    (0 ≤ x - srGridExp k g x ∧ x - srGridExp k g x < g / ((2 ^ k : ℕ) : ℝ)) ∧
    (OnSubgrid k g x → srGridExp k g x = x) := by
  set q : ℤ := ⌊x / g⌋
  set frac : ℝ := x / g - (q : ℝ)
  set N : ℕ := 2 ^ k
  have hNpos : (0 : ℝ) < (N : ℝ) := by positivity
  have hNne : (N : ℝ) ≠ 0 := ne_of_gt hNpos
  have hNcast : (N : ℝ) = (2 ^ k : ℝ) := by simp [N]
  set t : ℝ := (2 ^ k : ℝ) * frac
  set r : ℕ := ⌊t⌋.toNat
  have hfrac0 : 0 ≤ frac := sub_nonneg.mpr (Int.floor_le (x / g))
  have ht0 : 0 ≤ t := mul_nonneg (by positivity) hfrac0
  have hr_int : (r : ℤ) = ⌊t⌋ := Int.toNat_of_nonneg (Int.floor_nonneg.mpr ht0)
  have hr_le_t : (r : ℝ) ≤ t := by
    have : ((r : ℤ) : ℝ) ≤ t := by rw [hr_int]; exact Int.floor_le t
    exact_mod_cast this
  have ht_lt_r1 : t < (r : ℝ) + 1 := by
    have : t < ((r : ℤ) : ℝ) + 1 := by rw [hr_int]; exact Int.lt_floor_add_one t
    exact_mod_cast this
  have hexp : srGridExp k g x = ((q : ℝ) + (r : ℝ) / (N : ℝ)) * g := srGridExp_eq_floor k g x
  have hx_eq : x = ((q : ℝ) + t / (N : ℝ)) * g := by
    have hgne : g ≠ 0 := ne_of_gt hg
    have htf : t / (N : ℝ) = frac := by
      dsimp only [t]
      rw [← hNcast, mul_div_cancel_left₀ _ hNne]
    rw [htf]
    dsimp only [frac]
    field_simp [hgne]
    ring
  have hdiff : x - srGridExp k g x = ((t - (r : ℝ)) / (N : ℝ)) * g := by
    rw [hexp]
    conv_lhs => rw [hx_eq]
    ring
  refine ⟨⟨?_, ?_⟩, ?_⟩
  · rw [hdiff]
    have htr : 0 ≤ t - (r : ℝ) := sub_nonneg.mpr hr_le_t
    exact mul_nonneg (div_nonneg htr (le_of_lt hNpos)) (le_of_lt hg)
  · rw [hdiff]
    have htr : t - (r : ℝ) < 1 := by linarith
    have hdiv : (t - (r : ℝ)) / (N : ℝ) < 1 / (N : ℝ) := div_lt_div_of_pos_right htr hNpos
    have hmul : ((t - (r : ℝ)) / (N : ℝ)) * g < (1 / (N : ℝ)) * g :=
      mul_lt_mul_of_pos_right hdiv hg
    linarith [show (1 / (N : ℝ)) * g = g / (N : ℝ) by ring]
  · rintro ⟨_, m, hm⟩
    have hgne : g ≠ 0 := ne_of_gt hg
    have ht_int : t = ((m - q * (N : ℤ) : ℤ) : ℝ) := by
      dsimp only [t, frac]
      rw [hm, ← hNcast]
      push_cast
      field_simp [hgne, hNne]
      rw [hNcast]
    have hfloor_eq : ⌊t⌋ = m - q * (N : ℤ) := by
      rw [ht_int, Int.floor_intCast]
    have hr_eq_t : (r : ℝ) = t := by
      have : ((r : ℤ) : ℝ) = ((m - q * (N : ℤ) : ℤ) : ℝ) := by
        rw [hr_int, hfloor_eq]
      rw [ht_int]
      exact_mod_cast this
    rw [hexp, hr_eq_t, ← hx_eq]

/-! ### 2. Independent Keyed-SR Policy Gradient & Exact Zero-Curl Restoration -/

/-- Expected group policy-gradient estimator under independent per-rollout `k`-bit keyed
stochastic rounding `SR_k(A_g; ξ_g)` with spacing schedule `gStep : ℝ → ℝ`, averaged over
all `ξ : Fin G → Fin (2 ^ k)` (`THM-H10` Thm 2 independent keys). -/
noncomputable def expectedSRGroupGrad {Ω E : Type*} [Fintype Ω]
    [NormedAddCommGroup E] [NormedSpace ℝ E] {G : ℕ}
    (p : E → Ω → ℝ) (R : Ω → ℝ) (gStep : ℝ → ℝ) (k : ℕ) (θ : E) : E →L[ℝ] ℝ :=
  ((1 : ℝ) / (((2 ^ k : ℕ) : ℝ) ^ G)) •
    ∑ ξ : Fin G → Fin (2 ^ k),
      expectedGroupGrad (G := G) p
        (fun g τ => srGrid k (gStep (looAdv (G := G) R g τ)) (looAdv (G := G) R g τ) (ξ g)) θ

/-- Marginalizing independent per-rollout keys `ξ : Fin G → Fin (2 ^ k)` over all coordinates
other than `g` yields `srGridExp`. -/
private lemma avg_srGrid_keys {G : ℕ} (hG : 1 ≤ G) (k : ℕ) (gStep x : ℝ) (g : Fin G) :
    ((1 : ℝ) / (((2 ^ k : ℕ) : ℝ) ^ G)) *
      ∑ ξ : Fin G → Fin (2 ^ k), srGrid k gStep x (ξ g) =
    srGridExp k gStep x := by
  set N : ℕ := 2 ^ k
  have hNne : (N : ℝ) ≠ 0 := by positivity
  rw [sum_split_at g]
  have hinner : ∀ (ξ₀ : Fin (2 ^ k)),
      ∑ ξ' : ({j : Fin G // j ≠ g} → Fin (2 ^ k)),
        srGrid k gStep x ((Equiv.piSplitAt g (fun _ : Fin G => Fin (2 ^ k))).symm (ξ₀, ξ') g) =
      ((N : ℝ) ^ (G - 1)) * srGrid k gStep x ξ₀ := by
    intro ξ₀
    have hconst : ∀ ξ' : ({j : Fin G // j ≠ g} → Fin (2 ^ k)),
        srGrid k gStep x ((Equiv.piSplitAt g (fun _ : Fin G => Fin (2 ^ k))).symm (ξ₀, ξ') g) =
        srGrid k gStep x ξ₀ := fun ξ' => by rw [piSplitAt_symm_apply_self]
    simp_rw [hconst, Finset.sum_const, Finset.card_univ, nsmul_eq_mul]
    congr 1
    rw [Fintype.card_fun, Fintype.card_fin]
    have hcard_sub : Fintype.card {j : Fin G // j ≠ g} = G - 1 := by
      rw [← Fintype.card_congr (peerIndexEquiv hG g), Fintype.card_fin]
    rw [hcard_sub, Nat.cast_pow]
  simp_rw [hinner, ← Finset.mul_sum]
  unfold srGridExp
  change ((1 : ℝ) / ((N : ℝ) ^ G)) * ((N : ℝ) ^ (G - 1) * ∑ ξ₀ : Fin N, srGrid k gStep x ξ₀) =
    ((1 : ℝ) / (N : ℝ)) * ∑ ξ₀ : Fin N, srGrid k gStep x ξ₀
  have hpow : (N : ℝ) ^ G = (N : ℝ) ^ (G - 1) * (N : ℝ) := by
    have : G = (G - 1) + 1 := by omega
    conv_lhs => rw [this, pow_succ]
  rw [hpow]
  have hpow_ne : (N : ℝ) ^ (G - 1) ≠ 0 := pow_ne_zero _ hNne
  field_simp [hNne, hpow_ne]

/-- **Theorem `W4_1d_KeyedSRRestoresExactGradient` (`THM-H10` Cohomological Restoration):**
For EVERY finite outcome space `Ω`, EVERY normed parameter space `E`, EVERY reward `R : Ω → ℝ`,
EVERY group size `G ≥ 2`, EVERY `k : ℕ`, EVERY grid-spacing schedule `gStep : ℝ → ℝ` on whose
`k`-bit subgrid every realized LOO advantage `looAdv R g τ` is representable, and EVERY
differentiable positive policy `p : E → Ω → ℝ` with `∀ᶠ θ' in 𝓝 θ, ∑ ω, p θ' ω = 1`:
1. *(Exact gradient restoration)* The expected keyed-SR quantized LOO policy gradient equals
   **`fderiv ℝ J θ`** identically (`expectedSRGroupGrad p R gStep k θ = fderiv ℝ (fun θ' => expectedVal (p θ') R) θ`);
2. *(Exact zero-curl restoration, `dω_SR ≡ 0`)* Whenever `p` is `C^2` at `θ`, the exterior
   derivative of `expectedSRGroupGrad p R gStep k` vanishes identically at `θ`:
   `∀ u v : E, fderiv ℝ (expectedSRGroupGrad p R gStep k) θ u v - fderiv ℝ (expectedSRGroupGrad p R gStep k) θ v u = 0`! -/
theorem W4_1d_KeyedSRRestoresExactGradient {Ω E : Type*} [Fintype Ω]
    [NormedAddCommGroup E] [NormedSpace ℝ E] {G : ℕ} (hG : 2 ≤ G)
    (p : E → Ω → ℝ) (R : Ω → ℝ) (gStep : ℝ → ℝ) (k : ℕ) (θ : E)
    (hgrid : ∀ (g : Fin G) (τ : Fin G → Ω),
      OnSubgrid k (gStep (looAdv (G := G) R g τ)) (looAdv (G := G) R g τ))
    (hpos : ∀ ω, 0 < p θ ω)
    (hdiff : ∀ ω, DifferentiableAt ℝ (fun θ' => p θ' ω) θ)
    (hsum : ∀ᶠ θ' in 𝓝 θ, ∑ ω : Ω, p θ' ω = 1) :
    expectedSRGroupGrad (G := G) p R gStep k θ =
      fderiv ℝ (fun θ' => expectedVal (p θ') R) θ := by
  have hG1 : 1 ≤ G := by omega
  -- Swap expectation over keys `ξ` inside the policy-gradient expectation
  have hswap : expectedSRGroupGrad (G := G) p R gStep k θ =
      expectedGroupGrad (G := G) p (looAdv (G := G) R) θ := by
    unfold expectedSRGroupGrad expectedGroupGrad
    -- Push scalar `1 / (2^k)^G` and `∑ ξ` all the way inside `∑ τ, ∑ g`
    have hinner : ∀ (ξ : Fin G → Fin (2 ^ k)),
        (∑ τ : Fin G → Ω, rolloutProb (p θ) τ •
          (((1 : ℝ) / G) • ∑ g : Fin G,
            srGrid k (gStep (looAdv (G := G) R g τ)) (looAdv (G := G) R g τ) (ξ g) •
              scoreFn p θ (τ g))) =
        ∑ τ : Fin G → Ω, ∑ g : Fin G,
          (rolloutProb (p θ) τ * ((1 : ℝ) / G) *
            srGrid k (gStep (looAdv (G := G) R g τ)) (looAdv (G := G) R g τ) (ξ g)) •
              scoreFn p θ (τ g) := by
      intro ξ
      refine Finset.sum_congr rfl fun τ _ => ?_
      rw [smul_smul, Finset.smul_sum]
      refine Finset.sum_congr rfl fun g _ => ?_
      rw [smul_smul]
    simp_rw [hinner]
    rw [Finset.sum_comm]
    have hswap2 : ∀ τ : Fin G → Ω,
        (∑ ξ : Fin G → Fin (2 ^ k), ∑ g : Fin G,
          (rolloutProb (p θ) τ * ((1 : ℝ) / G) *
            srGrid k (gStep (looAdv (G := G) R g τ)) (looAdv (G := G) R g τ) (ξ g)) •
              scoreFn p θ (τ g)) =
        ∑ g : Fin G, ∑ ξ : Fin G → Fin (2 ^ k),
          (rolloutProb (p θ) τ * ((1 : ℝ) / G) *
            srGrid k (gStep (looAdv (G := G) R g τ)) (looAdv (G := G) R g τ) (ξ g)) •
              scoreFn p θ (τ g) := fun τ => Finset.sum_comm
    simp_rw [hswap2, Finset.smul_sum]
    refine Finset.sum_congr rfl fun τ _ => ?_
    refine Finset.sum_congr rfl fun g _ => ?_
    simp_rw [smul_smul]
    rw [← Finset.sum_smul]
    congr 1
    have havg := avg_srGrid_keys hG1 k (gStep (looAdv (G := G) R g τ)) (looAdv (G := G) R g τ) g
    have hunb : srGridExp k (gStep (looAdv (G := G) R g τ)) (looAdv (G := G) R g τ) =
        looAdv (G := G) R g τ :=
      (W4_1d_THM_H10_SRUnbiased k _ _ (hgrid g τ).1).2 (hgrid g τ)
    calc ∑ ξ : Fin G → Fin (2 ^ k),
          ((1 : ℝ) / (((2 ^ k : ℕ) : ℝ) ^ G)) *
            (rolloutProb (p θ) τ * ((1 : ℝ) / G) *
              srGrid k (gStep (looAdv (G := G) R g τ)) (looAdv (G := G) R g τ) (ξ g))
        = (rolloutProb (p θ) τ * ((1 : ℝ) / G)) *
            (((1 : ℝ) / (((2 ^ k : ℕ) : ℝ) ^ G)) *
              ∑ ξ : Fin G → Fin (2 ^ k),
                srGrid k (gStep (looAdv (G := G) R g τ)) (looAdv (G := G) R g τ) (ξ g)) := by
            rw [Finset.mul_sum, Finset.mul_sum]
            refine Finset.sum_congr rfl fun ξ _ => by ring
      _ = rolloutProb (p θ) τ * ((1 : ℝ) / G * looAdv (G := G) R g τ) := by
            rw [havg, hunb]; ring
  rw [hswap]
  exact expectedGroupGrad_loo_exact hG p R θ hpos hdiff hsum

/-- **Zero-Curl Corollary (`W4_1d_KeyedSRZeroCurl`):**
Under `C^2` regularity of the positive policy `p` at `θ`, `THM-H10` keyed stochastic rounding
identically annihilates the exterior derivative (`dω_SR ≡ 0`) for EVERY finite `Ω`, EVERY
reward `R : Ω → ℝ`, and EVERY `G ≥ 2`! -/
theorem W4_1d_KeyedSRZeroCurl {Ω E : Type*} [Fintype Ω]
    [NormedAddCommGroup E] [NormedSpace ℝ E] {G : ℕ} (hG : 2 ≤ G)
    (p : E → Ω → ℝ) (R : Ω → ℝ) (gStep : ℝ → ℝ) (k : ℕ) (θ : E)
    (hgrid : ∀ (g : Fin G) (τ : Fin G → Ω),
      OnSubgrid k (gStep (looAdv (G := G) R g τ)) (looAdv (G := G) R g τ))
    (hpos : ∀ ω, 0 < p θ ω)
    (hc2 : ∀ ω, ContDiffAt ℝ 2 (fun θ' => p θ' ω) θ)
    (hsum : ∀ᶠ θ' in 𝓝 θ, ∑ ω : Ω, p θ' ω = 1) :
    ∀ u v : E,
      fderiv ℝ (expectedSRGroupGrad (G := G) p R gStep k) θ u v -
      fderiv ℝ (expectedSRGroupGrad (G := G) p R gStep k) θ v u = 0 := by
  intro u v
  have hpos_nhds : ∀ᶠ θ' in 𝓝 θ, ∀ ω : Ω, 0 < p θ' ω := by
    refine Filter.eventually_all.mpr fun ω => ?_
    exact (hc2 ω).continuousAt.eventually
      ((isOpen_lt continuous_const continuous_id).mem_nhds (by change 0 < p θ ω; exact hpos ω))
  have hdiff_nhds : ∀ᶠ θ' in 𝓝 θ, ∀ ω : Ω, DifferentiableAt ℝ (fun θ'' => p θ'' ω) θ' := by
    refine Filter.eventually_all.mpr fun ω => ?_
    have hc1 : ContDiffAt ℝ 1 (fun θ' => p θ' ω) θ := (hc2 ω).of_le (by norm_num)
    exact (hc1.eventually (by norm_num)).mono fun θ' hθ' => hθ'.differentiableAt one_ne_zero
  have hsum_nhds : ∀ᶠ θ' in 𝓝 θ, ∀ᶠ θ'' in 𝓝 θ', ∑ ω : Ω, p θ'' ω = 1 :=
    eventually_eventually_nhds.mpr hsum
  have heq_nhds : ∀ᶠ θ' in 𝓝 θ,
      expectedSRGroupGrad (G := G) p R gStep k θ' =
        fderiv ℝ (fun θ'' => expectedVal (p θ'') R) θ' := by
    filter_upwards [hpos_nhds, hdiff_nhds, hsum_nhds] with θ' hpos' hdiff' hsum'
    exact W4_1d_KeyedSRRestoresExactGradient hG p R gStep k θ' hgrid hpos' hdiff' hsum'
  have hJ_c2 : ContDiffAt ℝ 2 (fun θ' => expectedVal (p θ') R) θ := by
    unfold expectedVal
    exact ContDiffAt.sum fun ω _ => (hc2 ω).mul contDiffAt_const
  have hfEq : fderiv ℝ (expectedSRGroupGrad (G := G) p R gStep k) θ =
      fderiv ℝ (fderiv ℝ (fun θ' => expectedVal (p θ') R)) θ :=
    Filter.EventuallyEq.fderiv_eq heq_nhds
  rw [hfEq]
  have hmin2 : minSmoothness ℝ 2 ≤ (2 : WithTop ℕ∞) := by simp
  rw [hJ_c2.isSymmSndFDerivAt hmin2 u v, sub_self]

end Wave4QuantCurl
