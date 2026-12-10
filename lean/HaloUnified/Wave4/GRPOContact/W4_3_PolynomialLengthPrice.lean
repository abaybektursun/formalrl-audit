import Mathlib.Data.Nat.Choose.Basic
import HaloUnified.Wave4.GRPOContact.Core

open scoped BigOperators Topology

namespace Wave4GRPOContact

/-! ### W4.3: Closing `THM-E9 GAP-L1` — Exact Zero-Curl Polynomial-in-`J` Length Price -/

/-- Polynomial-in-`J` length-penalized scalar objective of arbitrary degree `d`:
`U(θ) = J(θ) - β * (∑_{k=0}^d c_k J(θ)^k) * E[L](θ)`. -/
noncomputable def polyObjectiveU {Ω E : Type*} [Fintype Ω]
    (p : E → Ω → ℝ) (R L : Ω → ℝ) (β : ℝ) {d : ℕ} (c : Fin (d + 1) → ℝ) (θ : E) : ℝ :=
  expectedVal (p θ) R -
    β * (∑ k : Fin (d + 1), c k * (expectedVal (p θ) R) ^ (k : ℕ)) * expectedVal (p θ) L

/-- Disjoint-peer U-statistic for `J^k` using only `k`-subsets of peers `j ≠ g` (zero extra rollouts):
`U^{(k)}_R(g, τ) = (1 / C(G - 1, k)) ∑_{s ⊆ Fin G \ {g}, |s| = k} ∏_{j ∈ s} R(τ_j)`. -/
noncomputable def peerProdUStat {Ω : Type*} {G : ℕ} (f : Ω → ℝ) (k : ℕ)
    (g : Fin G) (τ : Fin G → Ω) : ℝ :=
  (1 / ((Nat.choose (G - 1) k : ℕ) : ℝ)) *
    ∑ s ∈ (Finset.univ.erase g).powersetCard k, ∏ j ∈ s, f (τ j)

/-- Disjoint-peer mixed U-statistic for `J^m * E[L]` using a peer `h ≠ g` for `L(τ_h)`
and a disjoint `m`-subset `s ⊆ Fin G \ {g, h}` for `∏_{j ∈ s} R(τ_j)` (zero extra rollouts). -/
noncomputable def peerMixUStat {Ω : Type*} {G : ℕ} (R L : Ω → ℝ) (m : ℕ)
    (g : Fin G) (τ : Fin G → Ω) : ℝ :=
  (1 / (((G - 1 : ℕ) : ℝ) * ((Nat.choose (G - 2) m : ℕ) : ℝ))) *
    ∑ h ∈ Finset.univ.erase g,
      L (τ h) * ∑ s ∈ ((Finset.univ.erase g).erase h).powersetCard m, ∏ j ∈ s, R (τ j)

/-- Exact zero-curl peer-U-statistic advantage for polynomial-in-`J` length price of arbitrary degree `d`:
`A_g(τ) = (1 - β ∑_{k=1}^d k c_k U^{(k-1)}_{R,L}(g, τ)) (R(τ_g) - bR_g(τ))`
`         - β (∑_{k=0}^d c_k U^{(k)}_R(g, τ)) (L(τ_g) - bL_g(τ))`. -/
noncomputable def polyLPAdvantage {Ω : Type*} {G d : ℕ}
    (R L : Ω → ℝ) (bR bL : Fin G → (Fin G → Ω) → ℝ)
    (β : ℝ) (c : Fin (d + 1) → ℝ)
    (g : Fin G) (τ : Fin G → Ω) : ℝ :=
  (1 - β * ∑ k : Fin (d + 1),
      if (k : ℕ) = 0 then 0
      else ((k : ℕ) : ℝ) * c k * peerMixUStat R L ((k : ℕ) - 1) g τ) *
    (R (τ g) - bR g τ) -
  β * (∑ k : Fin (d + 1), c k * peerProdUStat R (k : ℕ) g τ) *
    (L (τ g) - bL g τ)

/-! #### Exclusivity (`τ_{-g}`-Measurability) of Peer U-Statistics -/

lemma peerProdUStat_excl {Ω : Type*} {G : ℕ} (f : Ω → ℝ) (k : ℕ) :
    IsExclMeasurable (peerProdUStat (G := G) f k) := by
  intro g τ₁ τ₂ h
  unfold peerProdUStat
  congr 1
  refine Finset.sum_congr rfl fun s hs => ?_
  have hsub : s ⊆ Finset.univ.erase g := (Finset.mem_powersetCard.mp hs).1
  refine Finset.prod_congr rfl fun j hj => ?_
  rw [h j (Finset.mem_erase.mp (hsub hj)).1]

lemma peerMixUStat_excl {Ω : Type*} {G : ℕ} (R L : Ω → ℝ) (m : ℕ) :
    IsExclMeasurable (peerMixUStat (G := G) R L m) := by
  intro g τ₁ τ₂ h
  unfold peerMixUStat
  congr 1
  refine Finset.sum_congr rfl fun h' hh' => ?_
  have hh'_ne : h' ≠ g := (Finset.mem_erase.mp hh').1
  rw [h h' hh'_ne]
  congr 1
  refine Finset.sum_congr rfl fun s hs => ?_
  have hsub : s ⊆ (Finset.univ.erase g).erase h' := (Finset.mem_powersetCard.mp hs).1
  refine Finset.prod_congr rfl fun j hj => ?_
  have hj' : j ∈ Finset.univ.erase g := (Finset.mem_erase.mp (hsub hj)).2
  rw [h j (Finset.mem_erase.mp hj').1]

/-! #### Exact Unbiasedness of Disjoint-Peer U-Statistics via `Fintype.prod_sum` -/

lemma expected_finset_prod {Ω : Type*} [Fintype Ω] {G : ℕ}
    (q : Ω → ℝ) (hq : ∑ ω : Ω, q ω = 1) (f : Ω → ℝ) (s : Finset (Fin G)) :
    ∑ τ : Fin G → Ω, rolloutProb q τ * (∏ j ∈ s, f (τ j)) =
      (expectedVal q f) ^ s.card := by
  have hprod : ∀ τ : Fin G → Ω,
      rolloutProb q τ * (∏ j ∈ s, f (τ j)) =
      ∏ j : Fin G, (q (τ j) * if j ∈ s then f (τ j) else 1) := by
    intro τ
    unfold rolloutProb
    rw [Finset.prod_mul_distrib]
    congr 1
    have hite : ∏ j : Fin G, (if j ∈ s then f (τ j) else 1) = ∏ j ∈ s, f (τ j) := by
      rw [← Finset.prod_subset (Finset.subset_univ s)]
      · refine Finset.prod_congr rfl fun j hj => by simp [hj]
      · intro j _ hj; simp [hj]
    exact hite.symm
  simp_rw [hprod]
  rw [← Fintype.prod_sum (fun (j : Fin G) (ω : Ω) => q ω * if j ∈ s then f ω else 1)]
  have hfactor : ∀ j : Fin G,
      (∑ ω : Ω, q ω * if j ∈ s then f ω else 1) = if j ∈ s then expectedVal q f else 1 := by
    intro j
    by_cases hj : j ∈ s
    · simp only [hj, ↓reduceIte]; rfl
    · simp only [hj, ↓reduceIte, mul_one, hq]
  simp_rw [hfactor]
  rw [← Finset.prod_subset (Finset.subset_univ s)]
  · calc ∏ j ∈ s, (if j ∈ s then expectedVal q f else 1)
        = ∏ _j ∈ s, expectedVal q f := Finset.prod_congr rfl fun j hj => by simp [hj]
      _ = (expectedVal q f) ^ s.card := Finset.prod_const _
  · intro j _ hj; simp [hj]

lemma expected_finset_mix_prod {Ω : Type*} [Fintype Ω] {G : ℕ}
    (q : Ω → ℝ) (hq : ∑ ω : Ω, q ω = 1) (R L : Ω → ℝ)
    (h : Fin G) (s : Finset (Fin G)) (hhs : h ∉ s) :
    ∑ τ : Fin G → Ω, rolloutProb q τ * (L (τ h) * ∏ j ∈ s, R (τ j)) =
      (expectedVal q R) ^ s.card * expectedVal q L := by
  have hsub : s ⊆ Finset.univ.erase h := by
    intro j hj
    exact Finset.mem_erase.mpr ⟨fun hjeq => hhs (hjeq ▸ hj), Finset.mem_univ j⟩
  have hprod : ∀ τ : Fin G → Ω,
      rolloutProb q τ * (L (τ h) * ∏ j ∈ s, R (τ j)) =
      ∏ j : Fin G, (q (τ j) * if j = h then L (τ j) else if j ∈ s then R (τ j) else 1) := by
    intro τ
    unfold rolloutProb
    rw [Finset.prod_mul_distrib]
    congr 1
    symm
    rw [← Finset.mul_prod_erase Finset.univ _ (Finset.mem_univ h)]
    simp only [↓reduceIte]
    congr 1
    rw [← Finset.prod_subset hsub]
    · refine Finset.prod_congr rfl fun j hj => by
        have hne : j ≠ h := fun hjeq => hhs (hjeq ▸ hj)
        simp [hne, hj]
    · intro j hj hjs
      have hne : j ≠ h := (Finset.mem_erase.mp hj).1
      simp [hne, hjs]
  simp_rw [hprod]
  rw [← Fintype.prod_sum (fun (j : Fin G) (ω : Ω) =>
    q ω * if j = h then L ω else if j ∈ s then R ω else 1)]
  have hfactor : ∀ j : Fin G,
      (∑ ω : Ω, q ω * if j = h then L ω else if j ∈ s then R ω else 1) =
        if j = h then expectedVal q L else if j ∈ s then expectedVal q R else 1 := by
    intro j
    by_cases hjh : j = h
    · simp only [hjh, ↓reduceIte]; rfl
    · by_cases hjs : j ∈ s
      · simp only [hjh, hjs, ↓reduceIte]; rfl
      · simp only [hjh, hjs, ↓reduceIte, mul_one, hq]
  simp_rw [hfactor]
  rw [← Finset.mul_prod_erase Finset.univ _ (Finset.mem_univ h)]
  simp only [↓reduceIte]
  rw [mul_comm]
  congr 1
  rw [← Finset.prod_subset hsub]
  · calc ∏ j ∈ s, (if j = h then expectedVal q L else if j ∈ s then expectedVal q R else 1)
        = ∏ _j ∈ s, expectedVal q R := Finset.prod_congr rfl fun j hj => by
            have hne : j ≠ h := fun hjeq => hhs (hjeq ▸ hj)
            simp [hne, hj]
      _ = (expectedVal q R) ^ s.card := Finset.prod_const _
  · intro j hj hjs
    have hne : j ≠ h := (Finset.mem_erase.mp hj).1
    simp [hne, hjs]

lemma expected_peerProdUStat {Ω : Type*} [Fintype Ω] {G : ℕ}
    (q : Ω → ℝ) (hq : ∑ ω : Ω, q ω = 1) (f : Ω → ℝ)
    {k : ℕ} (hk : k ≤ G - 1) (g : Fin G) :
    ∑ τ : Fin G → Ω, rolloutProb q τ * peerProdUStat f k g τ =
      (expectedVal q f) ^ k := by
  have hcard_erase : (Finset.univ.erase g).card = G - 1 := by
    rw [Finset.card_erase_of_mem (Finset.mem_univ g), Finset.card_univ, Fintype.card_fin]
  have hchoose_pos : 0 < Nat.choose (G - 1) k := Nat.choose_pos hk
  have hchoose_ne : ((Nat.choose (G - 1) k : ℕ) : ℝ) ≠ 0 := by exact_mod_cast ne_of_gt hchoose_pos
  unfold peerProdUStat
  calc ∑ τ : Fin G → Ω,
        rolloutProb q τ * ((1 / ((Nat.choose (G - 1) k : ℕ) : ℝ)) *
          ∑ s ∈ (Finset.univ.erase g).powersetCard k, ∏ j ∈ s, f (τ j))
      = (1 / ((Nat.choose (G - 1) k : ℕ) : ℝ)) *
          ∑ τ : Fin G → Ω, ∑ s ∈ (Finset.univ.erase g).powersetCard k,
            rolloutProb q τ * (∏ j ∈ s, f (τ j)) := by
          rw [Finset.mul_sum]
          refine Finset.sum_congr rfl fun τ _ => ?_
          rw [← mul_assoc, mul_comm (rolloutProb q τ), mul_assoc, Finset.mul_sum]
    _ = (1 / ((Nat.choose (G - 1) k : ℕ) : ℝ)) *
          ∑ s ∈ (Finset.univ.erase g).powersetCard k,
            ∑ τ : Fin G → Ω, rolloutProb q τ * (∏ j ∈ s, f (τ j)) := by
          rw [Finset.sum_comm]
    _ = (1 / ((Nat.choose (G - 1) k : ℕ) : ℝ)) *
          ∑ _s ∈ (Finset.univ.erase g).powersetCard k, (expectedVal q f) ^ k := by
          congr 1
          refine Finset.sum_congr rfl fun s hs => ?_
          rw [expected_finset_prod q hq f s, (Finset.mem_powersetCard.mp hs).2]
    _ = (1 / ((Nat.choose (G - 1) k : ℕ) : ℝ)) *
          ((((Finset.univ.erase g).powersetCard k).card : ℕ) : ℝ) * (expectedVal q f) ^ k := by
          rw [Finset.sum_const, nsmul_eq_mul, mul_assoc]
    _ = (expectedVal q f) ^ k := by
          rw [Finset.card_powersetCard, hcard_erase, one_div, inv_mul_cancel₀ hchoose_ne, one_mul]

lemma expected_peerMixUStat {Ω : Type*} [Fintype Ω] {G : ℕ}
    (q : Ω → ℝ) (hq : ∑ ω : Ω, q ω = 1) (R L : Ω → ℝ)
    {m : ℕ} (hG : 2 ≤ G) (hm : m ≤ G - 2) (g : Fin G) :
    ∑ τ : Fin G → Ω, rolloutProb q τ * peerMixUStat R L m g τ =
      (expectedVal q R) ^ m * expectedVal q L := by
  have hcard1 : (Finset.univ.erase g).card = G - 1 := by
    rw [Finset.card_erase_of_mem (Finset.mem_univ g), Finset.card_univ, Fintype.card_fin]
  have hGm1_ne : ((G - 1 : ℕ) : ℝ) ≠ 0 := by
    have : 0 < G - 1 := by omega
    exact_mod_cast ne_of_gt this
  have hchoose_ne : ((Nat.choose (G - 2) m : ℕ) : ℝ) ≠ 0 := by
    exact_mod_cast ne_of_gt (Nat.choose_pos hm)
  have hden_ne : ((G - 1 : ℕ) : ℝ) * ((Nat.choose (G - 2) m : ℕ) : ℝ) ≠ 0 :=
    mul_ne_zero hGm1_ne hchoose_ne
  unfold peerMixUStat
  calc ∑ τ : Fin G → Ω,
        rolloutProb q τ * ((1 / (((G - 1 : ℕ) : ℝ) * ((Nat.choose (G - 2) m : ℕ) : ℝ))) *
          ∑ h ∈ Finset.univ.erase g,
            L (τ h) * ∑ s ∈ ((Finset.univ.erase g).erase h).powersetCard m, ∏ j ∈ s, R (τ j))
      = (1 / (((G - 1 : ℕ) : ℝ) * ((Nat.choose (G - 2) m : ℕ) : ℝ))) *
          ∑ τ : Fin G → Ω, ∑ h ∈ Finset.univ.erase g,
            ∑ s ∈ ((Finset.univ.erase g).erase h).powersetCard m,
              rolloutProb q τ * (L (τ h) * ∏ j ∈ s, R (τ j)) := by
          rw [Finset.mul_sum]
          refine Finset.sum_congr rfl fun τ _ => ?_
          rw [← mul_assoc, mul_comm (rolloutProb q τ), mul_assoc, Finset.mul_sum]
          congr 1
          refine Finset.sum_congr rfl fun h _ => ?_
          rw [Finset.mul_sum, Finset.mul_sum]
    _ = (1 / (((G - 1 : ℕ) : ℝ) * ((Nat.choose (G - 2) m : ℕ) : ℝ))) *
          ∑ h ∈ Finset.univ.erase g,
            ∑ s ∈ ((Finset.univ.erase g).erase h).powersetCard m,
              ∑ τ : Fin G → Ω, rolloutProb q τ * (L (τ h) * ∏ j ∈ s, R (τ j)) := by
          congr 1
          rw [Finset.sum_comm]
          refine Finset.sum_congr rfl fun h _ => Finset.sum_comm
    _ = (1 / (((G - 1 : ℕ) : ℝ) * ((Nat.choose (G - 2) m : ℕ) : ℝ))) *
          ∑ h ∈ Finset.univ.erase g,
            ∑ _s ∈ ((Finset.univ.erase g).erase h).powersetCard m,
              ((expectedVal q R) ^ m * expectedVal q L) := by
          congr 1
          refine Finset.sum_congr rfl fun h _ => Finset.sum_congr rfl fun s hs => ?_
          have hsub : s ⊆ (Finset.univ.erase g).erase h := (Finset.mem_powersetCard.mp hs).1
          have hhs : h ∉ s := fun hmem => (Finset.mem_erase.mp (hsub hmem)).1 rfl
          rw [expected_finset_mix_prod q hq R L h s hhs, (Finset.mem_powersetCard.mp hs).2]
    _ = (1 / (((G - 1 : ℕ) : ℝ) * ((Nat.choose (G - 2) m : ℕ) : ℝ))) *
          ∑ _h ∈ Finset.univ.erase g,
            (((Nat.choose (G - 2) m : ℕ) : ℝ) * ((expectedVal q R) ^ m * expectedVal q L)) := by
          congr 1
          refine Finset.sum_congr rfl fun h hh => ?_
          have hcard2 : ((Finset.univ.erase g).erase h).card = G - 2 := by
            rw [Finset.card_erase_of_mem hh, hcard1]; omega
          rw [Finset.sum_const, Finset.card_powersetCard, hcard2, nsmul_eq_mul]
    _ = (expectedVal q R) ^ m * expectedVal q L := by
          rw [Finset.sum_const, hcard1, nsmul_eq_mul]
          field_simp [hGm1_ne, hchoose_ne]

/-! #### Exact Fréchet Derivative of `polyObjectiveU` -/

lemma polyObjectiveU_fderiv {Ω E : Type*} [Fintype Ω]
    [NormedAddCommGroup E] [NormedSpace ℝ E]
    (p : E → Ω → ℝ) (R L : Ω → ℝ) (β : ℝ) {d : ℕ} (c : Fin (d + 1) → ℝ) (θ : E)
    (hpos : ∀ ω, 0 < p θ ω)
    (hdiff : ∀ ω, DifferentiableAt ℝ (fun θ' => p θ' ω) θ) :
    fderiv ℝ (polyObjectiveU p R L β c) θ =
      (1 - β * ∑ k : Fin (d + 1),
          if (k : ℕ) = 0 then 0
          else ((k : ℕ) : ℝ) * c k * ((expectedVal (p θ) R) ^ ((k : ℕ) - 1) * expectedVal (p θ) L)) •
        fderiv ℝ (fun θ' => expectedVal (p θ') R) θ -
      (β * ∑ k : Fin (d + 1), c k * (expectedVal (p θ) R) ^ (k : ℕ)) •
        fderiv ℝ (fun θ' => expectedVal (p θ') L) θ := by
  have hJ : HasFDerivAt (fun θ' => expectedVal (p θ') R)
      (fderiv ℝ (fun θ' => expectedVal (p θ') R) θ) θ :=
    (expectedVal_hasFDerivAt R hpos hdiff).differentiableAt.hasFDerivAt
  have hL : HasFDerivAt (fun θ' => expectedVal (p θ') L)
      (fderiv ℝ (fun θ' => expectedVal (p θ') L) θ) θ :=
    (expectedVal_hasFDerivAt L hpos hdiff).differentiableAt.hasFDerivAt
  have hterm : ∀ k : Fin (d + 1),
      HasFDerivAt (fun θ' => c k * (expectedVal (p θ') R) ^ (k : ℕ))
        ((if (k : ℕ) = 0 then 0
          else ((k : ℕ) : ℝ) * c k * (expectedVal (p θ) R) ^ ((k : ℕ) - 1)) •
            fderiv ℝ (fun θ' => expectedVal (p θ') R) θ) θ := by
    intro k
    have hpow := (hJ.pow (k : ℕ)).const_mul (c k)
    convert hpow using 1
    by_cases hk0 : (k : ℕ) = 0
    · simp [hk0]
    · simp only [hk0, ↓reduceIte]
      ext v
      simp only [FunLike.coe_smul, Pi.smul_apply, smul_eq_mul]
      ring
  have hP : HasFDerivAt
      (fun θ' => ∑ k : Fin (d + 1), c k * (expectedVal (p θ') R) ^ (k : ℕ))
      ((∑ k : Fin (d + 1),
          if (k : ℕ) = 0 then 0
          else ((k : ℕ) : ℝ) * c k * (expectedVal (p θ) R) ^ ((k : ℕ) - 1)) •
            fderiv ℝ (fun θ' => expectedVal (p θ') R) θ) θ := by
    simpa [Finset.sum_smul] using HasFDerivAt.fun_sum fun k _ => hterm k
  have hβP : HasFDerivAt
      (fun θ' => β * ∑ k : Fin (d + 1), c k * (expectedVal (p θ') R) ^ (k : ℕ))
      ((β * ∑ k : Fin (d + 1),
          if (k : ℕ) = 0 then 0
          else ((k : ℕ) : ℝ) * c k * (expectedVal (p θ) R) ^ ((k : ℕ) - 1)) •
            fderiv ℝ (fun θ' => expectedVal (p θ') R) θ) θ := by
    simpa [smul_smul] using hP.const_mul β
  have hprod := hβP.fun_mul hL
  have hU := hJ.fun_sub hprod
  unfold polyObjectiveU
  rw [hU.fderiv]
  ext v
  simp only [FunLike.coe_sub, FunLike.coe_add, FunLike.coe_smul,
    Pi.sub_apply, Pi.add_apply, Pi.smul_apply, smul_eq_mul]
  have hsumEL :
      (∑ k : Fin (d + 1),
        if (k : ℕ) = 0 then 0
        else ((k : ℕ) : ℝ) * c k * ((expectedVal (p θ) R) ^ ((k : ℕ) - 1) * expectedVal (p θ) L)) =
      expectedVal (p θ) L *
        ∑ k : Fin (d + 1),
          if (k : ℕ) = 0 then 0
          else ((k : ℕ) : ℝ) * c k * (expectedVal (p θ) R) ^ ((k : ℕ) - 1) := by
    rw [Finset.mul_sum]
    refine Finset.sum_congr rfl fun k _ => ?_
    by_cases hk0 : (k : ℕ) = 0
    · simp [hk0]
    · simp only [hk0, ↓reduceIte]; ring
  rw [hsumEL]
  ring

/-! #### Main Theorem W4.3: Exact Polynomial Length Price (Closing `THM-E9 GAP-L1`) -/

/-- **General Exact Polynomial Length Price Theorem (`G ≥ d + 1`)**:
In full Banach-space generality (`NormedSpace ℝ E`), for ANY polynomial degree `d : ℕ`,
group size `G ≥ d + 1`, polynomial coefficients `c : Fin (d + 1) → ℝ`, and ANY
`τ_{-g}`-measurable baselines `bR, bL`, the disjoint-peer U-statistic advantage `polyLPAdvantage`
(using zero extra rollouts!) has exact expectation `∇_θ U` where
`U(θ) = J(θ) - β (∑_{k=0}^d c_k J(θ)^k) E[L](θ)`! -/
theorem W4_3_PolynomialLengthPrice_general {Ω E : Type*} [Fintype Ω]
    [NormedAddCommGroup E] [NormedSpace ℝ E]
    {d G : ℕ} (hG : d + 1 ≤ G)
    (p : E → Ω → ℝ) (R L : Ω → ℝ)
    (bR bL : Fin G → (Fin G → Ω) → ℝ)
    (β : ℝ) (c : Fin (d + 1) → ℝ) (θ : E)
    (hpos : ∀ ω, 0 < p θ ω)
    (hdiff : ∀ ω, DifferentiableAt ℝ (fun θ' => p θ' ω) θ)
    (hsum : ∀ᶠ θ' in 𝓝 θ, ∑ ω : Ω, p θ' ω = 1)
    (hbR : IsExclMeasurable bR) (hbL : IsExclMeasurable bL) :
    expectedGroupGrad p (polyLPAdvantage R L bR bL β c) θ =
      fderiv ℝ (polyObjectiveU p R L β c) θ := by
  have hGne : (G : ℝ) ≠ 0 := by
    have : 1 ≤ G := by omega
    exact_mod_cast Nat.ne_of_gt (Nat.pos_of_ne_zero (by omega))
  have hq : ∑ ω : Ω, p θ ω = 1 := sum_prob_eq_one_at hsum
  have hS0 : ∑ ω : Ω, p θ ω • scoreFn p θ ω = 0 := expected_score_eq_zero hpos hdiff hsum
  have hdR : ∑ ω : Ω, p θ ω • (R ω • scoreFn p θ ω) = fderiv ℝ (fun θ' => expectedVal (p θ') R) θ := by
    rw [← expectedVal_fderiv R hpos hdiff]
    refine Finset.sum_congr rfl fun ω _ => by rw [smul_smul]
  have hdL : ∑ ω : Ω, p θ ω • (L ω • scoreFn p θ ω) = fderiv ℝ (fun θ' => expectedVal (p θ') L) θ := by
    rw [← expectedVal_fderiv L hpos hdiff]
    refine Finset.sum_congr rfl fun ω _ => by rw [smul_smul]
  let αR : Fin G → (Fin G → Ω) → ℝ := fun g τ =>
    1 - β * ∑ k : Fin (d + 1),
      if (k : ℕ) = 0 then 0
      else ((k : ℕ) : ℝ) * c k * peerMixUStat R L ((k : ℕ) - 1) g τ
  let αL : Fin G → (Fin G → Ω) → ℝ := fun g τ =>
    β * ∑ k : Fin (d + 1), c k * peerProdUStat R (k : ℕ) g τ
  have hαR_excl : IsExclMeasurable αR := by
    intro g τ₁ τ₂ h
    dsimp only [αR]
    congr 2
    refine Finset.sum_congr rfl fun k _ => ?_
    split_ifs
    · rfl
    · rw [peerMixUStat_excl R L ((k : ℕ) - 1) g τ₁ τ₂ h]
  have hαL_excl : IsExclMeasurable αL := by
    intro g τ₁ τ₂ h
    dsimp only [αL]
    congr 1
    refine Finset.sum_congr rfl fun k _ => ?_
    rw [peerProdUStat_excl R (k : ℕ) g τ₁ τ₂ h]
  have hEαR : ∀ g : Fin G,
      ∑ τ : Fin G → Ω, rolloutProb (p θ) τ * αR g τ =
        1 - β * ∑ k : Fin (d + 1),
          if (k : ℕ) = 0 then 0
          else ((k : ℕ) : ℝ) * c k *
            ((expectedVal (p θ) R) ^ ((k : ℕ) - 1) * expectedVal (p θ) L) := by
    intro g
    dsimp only [αR]
    simp_rw [mul_sub, mul_one, Finset.sum_sub_distrib, sum_rolloutProb_eq_one (p θ) hq]
    congr 1
    calc ∑ τ : Fin G → Ω, rolloutProb (p θ) τ *
            (β * ∑ k : Fin (d + 1),
              if (k : ℕ) = 0 then 0
              else ((k : ℕ) : ℝ) * c k * peerMixUStat R L ((k : ℕ) - 1) g τ)
        = β * ∑ τ : Fin G → Ω, ∑ k : Fin (d + 1),
            rolloutProb (p θ) τ *
              (if (k : ℕ) = 0 then 0
               else ((k : ℕ) : ℝ) * c k * peerMixUStat R L ((k : ℕ) - 1) g τ) := by
            rw [Finset.mul_sum]
            refine Finset.sum_congr rfl fun τ _ => ?_
            rw [← mul_assoc, mul_comm (rolloutProb (p θ) τ), mul_assoc, Finset.mul_sum]
      _ = β * ∑ k : Fin (d + 1), ∑ τ : Fin G → Ω,
            rolloutProb (p θ) τ *
              (if (k : ℕ) = 0 then 0
               else ((k : ℕ) : ℝ) * c k * peerMixUStat R L ((k : ℕ) - 1) g τ) := by
            rw [Finset.sum_comm]
      _ = β * ∑ k : Fin (d + 1),
            if (k : ℕ) = 0 then 0
            else ((k : ℕ) : ℝ) * c k *
              ((expectedVal (p θ) R) ^ ((k : ℕ) - 1) * expectedVal (p θ) L) := by
            congr 1
            refine Finset.sum_congr rfl fun k _ => ?_
            by_cases hk0 : (k : ℕ) = 0
            · simp [hk0]
            · simp only [hk0, ↓reduceIte]
              have hG2 : 2 ≤ G := by omega
              have hkm : (k : ℕ) - 1 ≤ G - 2 := by omega
              calc ∑ τ : Fin G → Ω,
                    rolloutProb (p θ) τ *
                      (((k : ℕ) : ℝ) * c k * peerMixUStat R L ((k : ℕ) - 1) g τ)
                  = (((k : ℕ) : ℝ) * c k) *
                      ∑ τ : Fin G → Ω, rolloutProb (p θ) τ * peerMixUStat R L ((k : ℕ) - 1) g τ := by
                      rw [Finset.mul_sum]
                      refine Finset.sum_congr rfl fun τ _ => by ring
                _ = ((k : ℕ) : ℝ) * c k *
                      ((expectedVal (p θ) R) ^ ((k : ℕ) - 1) * expectedVal (p θ) L) := by
                      rw [expected_peerMixUStat (p θ) hq R L hG2 hkm g]
  have hEαL : ∀ g : Fin G,
      ∑ τ : Fin G → Ω, rolloutProb (p θ) τ * αL g τ =
        β * ∑ k : Fin (d + 1), c k * (expectedVal (p θ) R) ^ (k : ℕ) := by
    intro g
    dsimp only [αL]
    calc ∑ τ : Fin G → Ω, rolloutProb (p θ) τ *
            (β * ∑ k : Fin (d + 1), c k * peerProdUStat R (k : ℕ) g τ)
        = β * ∑ τ : Fin G → Ω, ∑ k : Fin (d + 1),
            rolloutProb (p θ) τ * (c k * peerProdUStat R (k : ℕ) g τ) := by
            rw [Finset.mul_sum]
            refine Finset.sum_congr rfl fun τ _ => ?_
            rw [← mul_assoc, mul_comm (rolloutProb (p θ) τ), mul_assoc, Finset.mul_sum]
      _ = β * ∑ k : Fin (d + 1), ∑ τ : Fin G → Ω,
            rolloutProb (p θ) τ * (c k * peerProdUStat R (k : ℕ) g τ) := by
            rw [Finset.sum_comm]
      _ = β * ∑ k : Fin (d + 1), c k * (expectedVal (p θ) R) ^ (k : ℕ) := by
            congr 1
            refine Finset.sum_congr rfl fun k _ => ?_
            have hk : (k : ℕ) ≤ G - 1 := by omega
            calc ∑ τ : Fin G → Ω, rolloutProb (p θ) τ * (c k * peerProdUStat R (k : ℕ) g τ)
                = c k * ∑ τ : Fin G → Ω, rolloutProb (p θ) τ * peerProdUStat R (k : ℕ) g τ := by
                    rw [Finset.mul_sum]
                    refine Finset.sum_congr rfl fun τ _ => by ring
              _ = c k * (expectedVal (p θ) R) ^ (k : ℕ) := by
                    rw [expected_peerProdUStat (p θ) hq R hk g]
  have hsingle : ∀ g : Fin G,
      ∑ τ : Fin G → Ω,
        rolloutProb (p θ) τ • (polyLPAdvantage R L bR bL β c g τ • scoreFn p θ (τ g)) =
      fderiv ℝ (polyObjectiveU p R L β c) θ := by
    intro g
    have hdecomp : ∀ τ : Fin G → Ω,
        rolloutProb (p θ) τ • (polyLPAdvantage R L bR bL β c g τ • scoreFn p θ (τ g)) =
        rolloutProb (p θ) τ • (αR g τ • (R (τ g) • scoreFn p θ (τ g))) -
        rolloutProb (p θ) τ • ((αR g τ * bR g τ) • scoreFn p θ (τ g)) -
        rolloutProb (p θ) τ • (αL g τ • (L (τ g) • scoreFn p θ (τ g))) +
        rolloutProb (p θ) τ • ((αL g τ * bL g τ) • scoreFn p θ (τ g)) := by
      intro τ
      ext v
      unfold polyLPAdvantage
      dsimp only [αR, αL]
      simp only [FunLike.coe_sub, FunLike.coe_add, FunLike.coe_smul,
        Pi.sub_apply, Pi.add_apply, Pi.smul_apply, smul_eq_mul]
      ring
    simp_rw [hdecomp, Finset.sum_add_distrib, Finset.sum_sub_distrib]
    have hT1 : ∑ τ : Fin G → Ω,
        rolloutProb (p θ) τ • (αR g τ • (R (τ g) • scoreFn p θ (τ g))) =
        (1 - β * ∑ k : Fin (d + 1),
          if (k : ℕ) = 0 then 0
          else ((k : ℕ) : ℝ) * c k *
            ((expectedVal (p θ) R) ^ ((k : ℕ) - 1) * expectedVal (p θ) L)) •
          fderiv ℝ (fun θ' => expectedVal (p θ') R) θ := by
      rw [factor_excl_expectation (p θ) hq g (αR g) (hαR_excl g) (fun ω => R ω • scoreFn p θ ω),
        hEαR g, hdR]
    have hT2 : ∑ τ : Fin G → Ω,
        rolloutProb (p θ) τ • ((αR g τ * bR g τ) • scoreFn p θ (τ g)) = 0 := by
      rw [factor_excl_expectation (p θ) hq g (fun τ => αR g τ * bR g τ)
        (fun τ₁ τ₂ h => by rw [hαR_excl g τ₁ τ₂ h, hbR g τ₁ τ₂ h]) (scoreFn p θ), hS0, smul_zero]
    have hT3 : ∑ τ : Fin G → Ω,
        rolloutProb (p θ) τ • (αL g τ • (L (τ g) • scoreFn p θ (τ g))) =
        (β * ∑ k : Fin (d + 1), c k * (expectedVal (p θ) R) ^ (k : ℕ)) •
          fderiv ℝ (fun θ' => expectedVal (p θ') L) θ := by
      rw [factor_excl_expectation (p θ) hq g (αL g) (hαL_excl g) (fun ω => L ω • scoreFn p θ ω),
        hEαL g, hdL]
    have hT4 : ∑ τ : Fin G → Ω,
        rolloutProb (p θ) τ • ((αL g τ * bL g τ) • scoreFn p θ (τ g)) = 0 := by
      rw [factor_excl_expectation (p θ) hq g (fun τ => αL g τ * bL g τ)
        (fun τ₁ τ₂ h => by rw [hαL_excl g τ₁ τ₂ h, hbL g τ₁ τ₂ h]) (scoreFn p θ), hS0, smul_zero]
    rw [hT1, hT2, hT3, hT4, sub_zero, add_zero, polyObjectiveU_fderiv p R L β c θ hpos hdiff]
  rw [expectedGroupGrad_eq_avg]
  simp_rw [hsingle]
  rw [Finset.sum_const, Finset.card_univ, Fintype.card_fin, ← Nat.cast_smul_eq_nsmul ℝ,
    smul_smul, one_div, inv_mul_cancel₀ hGne, one_smul]

/-- **W4.3 Headline Theorem (`THM-E9 GAP-L1` Closed)**:
For ANY degree `d : ℕ`, group size `G ≥ d + 2`, polynomial coefficients `c : Fin (d + 1) → ℝ`,
and ANY `(G - 1)`-measurable baselines `bR, bL`, the exact zero-curl peer-U-statistic advantage
`polyLPAdvantage` has exact expectation `fderiv ℝ (polyObjectiveU p R L β c) θ` in full
Banach-space generality (`NormedSpace ℝ E`)! -/
theorem W4_3_PolynomialLengthPrice_GAPL1 {Ω E : Type*} [Fintype Ω]
    [NormedAddCommGroup E] [NormedSpace ℝ E]
    {d G : ℕ} (hG : d + 2 ≤ G)
    (p : E → Ω → ℝ) (R L : Ω → ℝ)
    (bR bL : Fin G → (Fin G → Ω) → ℝ)
    (β : ℝ) (c : Fin (d + 1) → ℝ) (θ : E)
    (hpos : ∀ ω, 0 < p θ ω)
    (hdiff : ∀ ω, DifferentiableAt ℝ (fun θ' => p θ' ω) θ)
    (hsum : ∀ᶠ θ' in 𝓝 θ, ∑ ω : Ω, p θ' ω = 1)
    (hbR : IsExclMeasurable bR) (hbL : IsExclMeasurable bL) :
    expectedGroupGrad p (polyLPAdvantage R L bR bL β c) θ =
      fderiv ℝ (polyObjectiveU p R L β c) θ :=
  W4_3_PolynomialLengthPrice_general (by omega) p R L bR bL β c θ hpos hdiff hsum hbR hbL

/-- **Standard LOO Instantiation (`bR = looMean R`, `bL = looMean L`)**:
Works for EVERY degree `d : ℕ` (including `d = 0`) whenever `G ≥ d + 2`, with zero extra rollouts. -/
theorem W4_3_PolynomialLengthPrice_LOO_Corollary {Ω E : Type*} [Fintype Ω]
    [NormedAddCommGroup E] [NormedSpace ℝ E]
    {d G : ℕ} (hG : d + 2 ≤ G)
    (p : E → Ω → ℝ) (R L : Ω → ℝ)
    (β : ℝ) (c : Fin (d + 1) → ℝ) (θ : E)
    (hpos : ∀ ω, 0 < p θ ω)
    (hdiff : ∀ ω, DifferentiableAt ℝ (fun θ' => p θ' ω) θ)
    (hsum : ∀ᶠ θ' in 𝓝 θ, ∑ ω : Ω, p θ' ω = 1) :
    expectedGroupGrad p (polyLPAdvantage (G := G) R L (looMean R) (looMean L) β c) θ =
      fderiv ℝ (polyObjectiveU p R L β c) θ :=
  W4_3_PolynomialLengthPrice_GAPL1 hG p R L (looMean R) (looMean L) β c θ
    hpos hdiff hsum (looMean_excl R) (looMean_excl L)

/-! #### Exact Recovery of `THM-E9 Theorem LP` at Degree `d = 1` -/

lemma peerProdUStat_zero {Ω : Type*} {G : ℕ} (f : Ω → ℝ) (g : Fin G) (τ : Fin G → Ω) :
    peerProdUStat f 0 g τ = 1 := by
  unfold peerProdUStat
  simp [Finset.powersetCard_zero]

lemma peerProdUStat_one {Ω : Type*} {G : ℕ} (hG : 2 ≤ G)
    (f : Ω → ℝ) (g : Fin G) (τ : Fin G → Ω) :
    peerProdUStat f 1 g τ = looMean f g τ := by
  unfold peerProdUStat looMean
  have h1 : 1 ≤ G := by omega
  have hchoose : ((Nat.choose (G - 1) 1 : ℕ) : ℝ) = (G : ℝ) - 1 := by
    rw [Nat.choose_one_right, Nat.cast_sub h1]; simp
  rw [hchoose, Finset.powersetCard_one, Finset.sum_map]
  congr 1
  refine Finset.sum_congr rfl fun j _ => by simp

lemma peerMixUStat_zero {Ω : Type*} {G : ℕ} (hG : 2 ≤ G)
    (R L : Ω → ℝ) (g : Fin G) (τ : Fin G → Ω) :
    peerMixUStat R L 0 g τ = looMean L g τ := by
  unfold peerMixUStat looMean
  have h1 : 1 ≤ G := by omega
  simp [Finset.powersetCard_zero, Nat.cast_sub h1]

/-- At degree `d = 1` with `c = ![ℓ₀, ℓ₁]`, `polyLPAdvantage` recovers `THM-E9`'s exact
`theoremLPAdvantage` POINTWISE for all `G ≥ 2`, `g`, `τ`! -/
theorem W4_3_deg1_recovers_THM_E9 {Ω : Type*} {G : ℕ} (hG : 2 ≤ G)
    (R L : Ω → ℝ) (b : Fin G → (Fin G → Ω) → ℝ) (β ℓ₀ ℓ₁ : ℝ)
    (g : Fin G) (τ : Fin G → Ω) :
    polyLPAdvantage R L b (looMean L) β ![ℓ₀, ℓ₁] g τ =
      (1 - β * ℓ₁ * looMean L g τ) * (R (τ g) - b g τ) -
        β * (ℓ₀ + ℓ₁ * looMean R g τ) * (L (τ g) - looMean L g τ) := by
  unfold polyLPAdvantage
  rw [Fin.sum_univ_two, Fin.sum_univ_two]
  simp only [Fin.val_zero, Fin.val_one, ↓reduceIte, one_ne_zero, Matrix.cons_val_zero,
    Matrix.cons_val_one, Nat.cast_one, one_mul, Nat.sub_self, zero_add]
  rw [peerMixUStat_zero hG, peerProdUStat_zero, peerProdUStat_one hG]
  ring

end Wave4GRPOContact
