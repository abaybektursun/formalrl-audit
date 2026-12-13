import Mathlib

namespace ComparatorChallenges.KTO

noncomputable def sigmoid (x : ℝ) : ℝ := (1 + Real.exp (-x))⁻¹

/-- Log-odds gap Δ(q, ρ) = log(q/(1-q)) - log(ρ/(1-ρ)) for binary outputs {y_a, y_b}. -/
noncomputable def delta (q ρ : ℝ) : ℝ :=
  Real.log (q / (1 - q)) - Real.log (ρ / (1 - ρ))

/-- Exact two-output KTO Eq. (7) helper F(q) = σ(β(1-q)Δ) + σ(βqΔ). -/
noncomputable def ktoF (β ρ q : ℝ) : ℝ :=
  sigmoid (β * (1 - q) * delta q ρ) + sigmoid (β * q * delta q ρ)

/-- Exact two-output KTO Eq. (7) loss under λ_D = λ_U = λ and z_0 = KL(π_θ ‖ π_ref). -/
noncomputable def ktoLoss (β ρ p lam q : ℝ) : ℝ :=
  lam * (2 * p - (2 * p - 1) * ktoF β ρ q)

/-- Boundary limit `lim_{q → 1⁻} L_KTO(q) = λ(3 - 2p)/2`. -/
noncomputable def ktoLossAtOne (p lam : ℝ) : ℝ := lam * (3 - 2 * p) / 2

/-- Boundary limit `lim_{q → 0⁺} L_KTO(q) = λ(2p + 1)/2`. -/
noncomputable def ktoLossAtZero (p lam : ℝ) : ℝ := lam * (2 * p + 1) / 2

private lemma sigmoid_neg (x : ℝ) : sigmoid (-x) = 1 - sigmoid x := by
  unfold sigmoid
  rw [neg_neg, Real.exp_neg]
  have hexp : 0 < Real.exp x := Real.exp_pos x
  have h1 : 1 + Real.exp x ≠ 0 := by positivity
  have h2 : 1 + (Real.exp x)⁻¹ ≠ 0 := by positivity
  field_simp [h1, h2, ne_of_gt hexp]
  ring

private lemma tendsto_sigmoid_atTop : Filter.Tendsto sigmoid Filter.atTop (nhds 1) := by
  unfold sigmoid
  have h1 : Filter.Tendsto (fun x : ℝ => 1 + Real.exp (-x)) Filter.atTop (nhds (1 + 0)) :=
    tendsto_const_nhds.add (Real.tendsto_exp_atBot.comp Filter.tendsto_neg_atTop_atBot)
  have h2 : Filter.Tendsto (fun x : ℝ => (1 + Real.exp (-x))⁻¹) Filter.atTop (nhds (1 + 0)⁻¹) :=
    h1.inv₀ (by norm_num)
  simpa using h2

private lemma continuous_sigmoid : Continuous sigmoid := by
  unfold sigmoid
  exact (continuous_const.add (Real.continuous_exp.comp continuous_neg)).inv₀
    (fun x => ne_of_gt (add_pos zero_lt_one (Real.exp_pos (-x))))

private lemma tendsto_one_sub_Iio :
    Filter.Tendsto (fun q : ℝ => 1 - q) (nhdsWithin 1 (Set.Iio 1)) (nhdsWithin 0 (Set.Ioi 0)) := by
  rw [tendsto_nhdsWithin_iff]
  refine ⟨?_, ?_⟩
  · have h : Filter.Tendsto (fun q : ℝ => 1 - q) (nhds (1 : ℝ)) (nhds (1 - 1)) :=
      tendsto_const_nhds.sub Filter.tendsto_id
    simpa using h.mono_left nhdsWithin_le_nhds
  · filter_upwards [self_mem_nhdsWithin] with q hq
    exact Set.mem_Ioi.mpr (sub_pos.mpr (Set.mem_Iio.mp hq))

private lemma tendsto_one_sub_Ioi :
    Filter.Tendsto (fun q : ℝ => 1 - q) (nhdsWithin 0 (Set.Ioi 0)) (nhdsWithin 1 (Set.Iio 1)) := by
  rw [tendsto_nhdsWithin_iff]
  refine ⟨?_, ?_⟩
  · have h : Filter.Tendsto (fun q : ℝ => 1 - q) (nhds (0 : ℝ)) (nhds (1 - 0)) :=
      tendsto_const_nhds.sub Filter.tendsto_id
    simpa using h.mono_left nhdsWithin_le_nhds
  · filter_upwards [self_mem_nhdsWithin] with q hq
    exact Set.mem_Iio.mpr (sub_lt_self (1 : ℝ) (Set.mem_Ioi.mp hq))

private lemma tendsto_delta_at_one (ρ : ℝ) :
    Filter.Tendsto (fun q => delta q ρ) (nhdsWithin 1 (Set.Iio 1)) Filter.atTop := by
  unfold delta
  have hinv : Filter.Tendsto (fun q : ℝ => (1 - q)⁻¹) (nhdsWithin 1 (Set.Iio 1)) Filter.atTop :=
    tendsto_inv_nhdsGT_zero.comp tendsto_one_sub_Iio
  have hq : Filter.Tendsto (fun q : ℝ => q) (nhdsWithin 1 (Set.Iio 1)) (nhds 1) :=
    Filter.tendsto_id.mono_left nhdsWithin_le_nhds
  have hdiv : Filter.Tendsto (fun q : ℝ => q / (1 - q)) (nhdsWithin 1 (Set.Iio 1)) Filter.atTop := by
    simpa [div_eq_mul_inv] using Filter.Tendsto.pos_mul_atTop (by norm_num : (0 : ℝ) < 1) hq hinv
  exact (Real.tendsto_log_atTop.comp hdiv).atTop_add tendsto_const_nhds

private lemma tendsto_ktoF_at_one {β ρ : ℝ} (hβ : 0 < β) :
    Filter.Tendsto (ktoF β ρ) (nhdsWithin 1 (Set.Iio 1)) (nhds (3 / 2 : ℝ)) := by
  unfold ktoF
  have hterm1 :
      Filter.Tendsto (fun q : ℝ => β * (1 - q) * delta q ρ) (nhdsWithin 1 (Set.Iio 1)) (nhds 0) := by
    have hsplit :
        ∀ᶠ q in nhdsWithin (1 : ℝ) (Set.Iio 1),
          β * (1 - q) * delta q ρ =
            β * ((1 - q) * Real.log q - (1 - q) * Real.log (1 - q) -
              (1 - q) * Real.log (ρ / (1 - ρ))) := by
      have hpos : ∀ᶠ q in nhdsWithin (1 : ℝ) (Set.Iio 1), 0 < q :=
        nhdsWithin_le_nhds (Ioi_mem_nhds (by norm_num : (0 : ℝ) < 1))
      filter_upwards [hpos, self_mem_nhdsWithin] with q hq0 hq1
      have h1q : 0 < 1 - q := sub_pos.mpr (Set.mem_Iio.mp hq1)
      unfold delta
      rw [Real.log_div (ne_of_gt hq0) (ne_of_gt h1q)]
      ring
    have hq_nhds : Filter.Tendsto (fun q : ℝ => q) (nhdsWithin 1 (Set.Iio 1)) (nhds 1) :=
      Filter.tendsto_id.mono_left nhdsWithin_le_nhds
    have h1q_zero : Filter.Tendsto (fun q : ℝ => 1 - q) (nhdsWithin 1 (Set.Iio 1)) (nhds 0) := by
      simpa using (tendsto_const_nhds.sub hq_nhds :
        Filter.Tendsto (fun q : ℝ => 1 - q) (nhdsWithin 1 (Set.Iio 1)) (nhds (1 - 1)))
    have ha : Filter.Tendsto (fun q : ℝ => (1 - q) * Real.log q)
        (nhdsWithin 1 (Set.Iio 1)) (nhds 0) := by
      have hlog1 : Filter.Tendsto Real.log (nhds (1 : ℝ)) (nhds (Real.log 1)) :=
        (Real.continuousAt_log (by norm_num)).tendsto
      simpa using h1q_zero.mul (hlog1.comp hq_nhds)
    have hb : Filter.Tendsto (fun q : ℝ => (1 - q) * Real.log (1 - q))
        (nhdsWithin 1 (Set.Iio 1)) (nhds 0) := by
      have hml : Filter.Tendsto (fun t : ℝ => t * Real.log t) (nhds (0 : ℝ)) (nhds 0) := by
        simpa using (Real.continuous_mul_log.continuousAt (x := (0 : ℝ))).tendsto
      exact hml.comp h1q_zero
    have hc : Filter.Tendsto (fun q : ℝ => (1 - q) * Real.log (ρ / (1 - ρ)))
        (nhdsWithin 1 (Set.Iio 1)) (nhds 0) := by
      simpa using h1q_zero.mul (tendsto_const_nhds (x := Real.log (ρ / (1 - ρ))))
    have hcomb :
        Filter.Tendsto
          (fun q : ℝ => β * ((1 - q) * Real.log q - (1 - q) * Real.log (1 - q) -
            (1 - q) * Real.log (ρ / (1 - ρ))))
          (nhdsWithin 1 (Set.Iio 1)) (nhds 0) := by
      simpa using (tendsto_const_nhds (x := β)).mul ((ha.sub hb).sub hc)
    exact hcomb.congr' (hsplit.mono fun _ h => h.symm)
  have hsig1 :
      Filter.Tendsto (fun q : ℝ => sigmoid (β * (1 - q) * delta q ρ))
        (nhdsWithin 1 (Set.Iio 1)) (nhds (1 / 2 : ℝ)) := by
    have hs0 : sigmoid 0 = 1 / 2 := by unfold sigmoid; norm_num
    rw [← hs0]
    exact (continuous_sigmoid.continuousAt.tendsto).comp hterm1
  have hterm2 :
      Filter.Tendsto (fun q : ℝ => β * q * delta q ρ) (nhdsWithin 1 (Set.Iio 1)) Filter.atTop := by
    have hq1 : Filter.Tendsto (fun q : ℝ => q) (nhdsWithin 1 (Set.Iio 1)) (nhds 1) :=
      Filter.tendsto_id.mono_left nhdsWithin_le_nhds
    have hβq : Filter.Tendsto (fun q : ℝ => β * q) (nhdsWithin 1 (Set.Iio 1)) (nhds β) := by
      simpa using (tendsto_const_nhds (x := β)).mul hq1
    exact Filter.Tendsto.pos_mul_atTop hβ hβq (tendsto_delta_at_one ρ)
  have hsig2 :
      Filter.Tendsto (fun q : ℝ => sigmoid (β * q * delta q ρ))
        (nhdsWithin 1 (Set.Iio 1)) (nhds 1) :=
    tendsto_sigmoid_atTop.comp hterm2
  have hsum := hsig1.add hsig2
  have h32 : (1 / 2 : ℝ) + 1 = 3 / 2 := by norm_num
  rwa [h32] at hsum

private lemma sigmoid_strictMono : StrictMono sigmoid := by
  intro a b hab
  unfold sigmoid
  have h1 : Real.exp (-b) < Real.exp (-a) := Real.exp_lt_exp.mpr (neg_lt_neg hab)
  have hpos : 0 < 1 + Real.exp (-b) := by positivity
  exact inv_strictAnti₀ hpos (by linarith)

private lemma hasDerivAt_sigmoid (x : ℝ) :
    HasDerivAt sigmoid (Real.exp (-x) / (1 + Real.exp (-x)) ^ 2) x := by
  have h1 : HasDerivAt (fun t : ℝ => 1 + Real.exp (-t)) (-Real.exp (-x)) x := by
    have hneg : HasDerivAt (fun t : ℝ => -t) (-1) x := (hasDerivAt_id x).neg
    have hexp : HasDerivAt (fun t : ℝ => Real.exp (-t)) (Real.exp (-x) * (-1)) x :=
      hneg.exp
    simpa [mul_neg, mul_one] using hexp.const_add 1
  have hne : 1 + Real.exp (-x) ≠ 0 := by positivity
  have hinv := h1.inv hne
  have heq : - -Real.exp (-x) / (1 + Real.exp (-x)) ^ 2 =
      Real.exp (-x) / (1 + Real.exp (-x)) ^ 2 := by ring
  rw [heq] at hinv
  exact hinv

private lemma hasDerivAt_sigmoid_comp {g : ℝ → ℝ} {g' x : ℝ} (hg : HasDerivAt g g' x) :
    HasDerivAt (fun t => sigmoid (g t))
      (Real.exp (-g x) / (1 + Real.exp (-g x)) ^ 2 * g') x :=
  (hasDerivAt_sigmoid (g x)).comp x hg

private lemma hasDerivAt_delta {q ρ : ℝ} (hq0 : 0 < q) (hq1 : q < 1) :
    HasDerivAt (fun t => delta t ρ) (1 / q + 1 / (1 - q)) q := by
  unfold delta
  have hqne : q ≠ 0 := ne_of_gt hq0
  have h1qpos : 0 < 1 - q := by linarith
  have h1qne : 1 - q ≠ 0 := ne_of_gt h1qpos
  have hdiv : HasDerivAt (fun t : ℝ => t / (1 - t))
      ((1 * (1 - q) - q * (-1)) / (1 - q) ^ 2) q :=
    (hasDerivAt_id q).div ((hasDerivAt_id q).const_sub 1) h1qne
  have hpos : q / (1 - q) ≠ 0 := div_ne_zero hqne h1qne
  have hlog := (hdiv.log hpos).sub_const (Real.log (ρ / (1 - ρ)))
  convert hlog using 1
  field_simp [hqne, h1qne]
  ring

/-- 1a. Witness to ICML 2024 Theorem 4.3 determinism: at `β = 2, ρ = 1/5, p = 2/3, λ = 1`, the DPO
    majority-reversal hypothesis `p · ρ^β < (1 - p) · (1 - ρ)^β` (i.e. `π*_DPO(y_a) < 1/2`,
    here `(2/3) * (1/5)^2 < (1/3) * (4/5)^2`) holds, yet `L_KTO(1/2) = 4/5 < 5/6 = L_KTO(1⁻)`. -/
theorem kto_thm43_counterexample :
    (2 / 3 : ℝ) * (1 / 5) ^ 2 < (1 / 3) * (4 / 5) ^ 2 ∧
    ktoLoss 2 (1 / 5) (2 / 3) 1 (1 / 2) = 4 / 5 ∧
    ktoLossAtOne (2 / 3) 1 = 5 / 6 ∧
    ktoLoss 2 (1 / 5) (2 / 3) 1 (1 / 2) < ktoLossAtOne (2 / 3) 1 := by
  have hdelta : delta (1 / 2 : ℝ) (1 / 5) = Real.log 4 := by
    unfold delta
    have h1 : ((1 / 2 : ℝ) / (1 - 1 / 2)) = 1 := by norm_num
    have h2 : ((1 / 5 : ℝ) / (1 - 1 / 5)) = 4⁻¹ := by norm_num
    rw [h1, h2, Real.log_one, Real.log_inv]
    ring
  have hsig : sigmoid (Real.log 4) = 4 / 5 := by
    unfold sigmoid
    rw [Real.exp_neg, Real.exp_log (by norm_num : (0 : ℝ) < 4)]
    norm_num
  have hF : ktoF 2 (1 / 5) (1 / 2) = 8 / 5 := by
    unfold ktoF
    rw [hdelta]
    have ha : (2 : ℝ) * (1 - 1 / 2) * Real.log 4 = Real.log 4 := by ring
    have hb : (2 : ℝ) * (1 / 2) * Real.log 4 = Real.log 4 := by ring
    rw [ha, hb, hsig]
    norm_num
  have hL : ktoLoss 2 (1 / 5) (2 / 3) 1 (1 / 2) = 4 / 5 := by
    unfold ktoLoss
    rw [hF]
    norm_num
  have hL1 : ktoLossAtOne (2 / 3) 1 = 5 / 6 := by
    unfold ktoLossAtOne
    norm_num
  refine ⟨by norm_num, hL, hL1, ?_⟩
  rw [hL, hL1]
  norm_num

/-- 1b. Formal `q → 1⁻` boundary limit: `lim_{q → 1⁻} ktoLoss β ρ p lam q = ktoLossAtOne p lam`. -/
theorem kto_tendsto_at_one
    {β ρ p lam : ℝ} (hβ : 0 < β) (_hρ0 : 0 < ρ) (_hρ1 : ρ < 1) :
    Filter.Tendsto (ktoLoss β ρ p lam) (nhdsWithin 1 (Set.Iio 1)) (nhds (ktoLossAtOne p lam)) := by
  unfold ktoLoss ktoLossAtOne
  have h := (tendsto_const_nhds (x := lam)).mul
    ((tendsto_const_nhds (x := 2 * p)).sub
      ((tendsto_const_nhds (x := 2 * p - 1)).mul (tendsto_ktoF_at_one (ρ := ρ) hβ)))
  have hval : lam * (2 * p - (2 * p - 1) * (3 / 2 : ℝ)) = lam * (3 - 2 * p) / 2 := by ring
  rwa [hval] at h

/-- 2a. Positive companion (mirror step): for all q ∈ (0, 1/2), L(1 - q) < L(q). -/
theorem kto_strictly_prefers_mirror
    {β ρ p lam q : ℝ} (hβ : 0 < β) (_hρ0 : 0 < ρ) (_hρ1 : ρ < 1)
    (hp : 1 / 2 < p) (hlam : 0 < lam) (hq0 : 0 < q) (hq1 : q < 1 / 2) :
    ktoLoss β ρ p lam (1 - q) < ktoLoss β ρ p lam q := by
  have h1q : 0 < 1 - q := by linarith
  have hratio : q / (1 - q) < (1 - q) / q := by
    rw [div_lt_div_iff₀ h1q hq0]
    nlinarith
  have hdelta : delta q ρ < delta (1 - q) ρ := by
    unfold delta
    have hsub : 1 - (1 - q) = q := by ring
    rw [hsub]
    have hlog := Real.log_lt_log (div_pos hq0 h1q) hratio
    linarith
  have hF : ktoF β ρ q < ktoF β ρ (1 - q) := by
    unfold ktoF
    have hsub : 1 - (1 - q) = q := by ring
    rw [hsub]
    have ha : sigmoid (β * q * delta q ρ) < sigmoid (β * q * delta (1 - q) ρ) :=
      sigmoid_strictMono (mul_lt_mul_of_pos_left hdelta (mul_pos hβ hq0))
    have hb : sigmoid (β * (1 - q) * delta q ρ) < sigmoid (β * (1 - q) * delta (1 - q) ρ) :=
      sigmoid_strictMono (mul_lt_mul_of_pos_left hdelta (mul_pos hβ h1q))
    linarith
  unfold ktoLoss
  have h2p : 0 < 2 * p - 1 := by linarith
  have hprod : (2 * p - 1) * ktoF β ρ q < (2 * p - 1) * ktoF β ρ (1 - q) :=
    mul_lt_mul_of_pos_left hF h2p
  exact mul_lt_mul_of_pos_left (by linarith) hlam

/-- 2b. Positive companion (midpoint slope): F'(1/2) > 0, so q = 1/2 is never optimal. -/
theorem kto_midpoint_not_optimal
    {β ρ p lam : ℝ} (hβ : 0 < β) (_hρ0 : 0 < ρ) (_hρ1 : ρ < 1)
    (hp : 1 / 2 < p) (hlam : 0 < lam) :
    ∃ q ∈ Set.Ioo (1 / 2 : ℝ) 1, ktoLoss β ρ p lam q < ktoLoss β ρ p lam (1 / 2) := by
  set c := delta (1 / 2 : ℝ) ρ
  set u0 := β * (1 / 2 : ℝ) * c
  have hd : HasDerivAt (fun t => delta t ρ) 4 (1 / 2 : ℝ) := by
    have h := hasDerivAt_delta (q := (1 / 2 : ℝ)) (ρ := ρ) (by norm_num) (by norm_num)
    have h4 : (1 : ℝ) / (1 / 2) + 1 / (1 - 1 / 2) = 4 := by norm_num
    rwa [h4] at h
  have hg1 : HasDerivAt (fun t : ℝ => β * (1 - t) * delta t ρ)
      (β * (-1) * c + β * (1 - 1 / 2) * 4) (1 / 2 : ℝ) := by
    have h1 : HasDerivAt (fun t : ℝ => β * (1 - t)) (β * (-1)) (1 / 2 : ℝ) := by
      have := ((hasDerivAt_id (1 / 2 : ℝ)).const_sub 1).const_mul β
      have heq : β * (-1 : ℝ) = β * (-1) := rfl
      simpa using this
    have hmul := HasDerivAt.mul h1 hd
    simpa [Pi.mul_def, c] using hmul
  have hg2 : HasDerivAt (fun t : ℝ => β * t * delta t ρ)
      (β * 1 * c + β * (1 / 2) * 4) (1 / 2 : ℝ) := by
    have h2 : HasDerivAt (fun t : ℝ => β * t) (β * 1) (1 / 2 : ℝ) := by
      simpa using (hasDerivAt_id (1 / 2 : ℝ)).const_mul β
    have hmul := HasDerivAt.mul h2 hd
    simpa [Pi.mul_def, c] using hmul
  have hs1 : HasDerivAt (fun t => sigmoid (β * (1 - t) * delta t ρ))
      (Real.exp (-u0) / (1 + Real.exp (-u0)) ^ 2 * (β * (-1) * c + β * (1 - 1 / 2) * 4))
      (1 / 2 : ℝ) := by
    have heq : β * (1 - (1 / 2 : ℝ)) * delta (1 / 2 : ℝ) ρ = u0 := by
      dsimp only [u0, c]; ring
    have hc := hasDerivAt_sigmoid_comp hg1
    rw [heq] at hc
    exact hc
  have hs2 : HasDerivAt (fun t => sigmoid (β * t * delta t ρ))
      (Real.exp (-u0) / (1 + Real.exp (-u0)) ^ 2 * (β * 1 * c + β * (1 / 2) * 4))
      (1 / 2 : ℝ) := by
    have heq : β * (1 / 2 : ℝ) * delta (1 / 2 : ℝ) ρ = u0 := by
      dsimp only [u0, c]
    have hc := hasDerivAt_sigmoid_comp hg2
    rw [heq] at hc
    exact hc
  set dF := 4 * β * (Real.exp (-u0) / (1 + Real.exp (-u0)) ^ 2)
  have hFderiv : HasDerivAt (fun t => ktoF β ρ t) dF (1 / 2 : ℝ) := by
    have hsum : HasDerivAt (fun t => sigmoid (β * (1 - t) * delta t ρ) +
        sigmoid (β * t * delta t ρ))
        (Real.exp (-u0) / (1 + Real.exp (-u0)) ^ 2 * (β * (-1) * c + β * (1 - 1 / 2) * 4) +
          Real.exp (-u0) / (1 + Real.exp (-u0)) ^ 2 * (β * 1 * c + β * (1 / 2) * 4))
        (1 / 2 : ℝ) := hs1.add hs2
    have hdFeq :
        Real.exp (-u0) / (1 + Real.exp (-u0)) ^ 2 * (β * (-1) * c + β * (1 - 1 / 2) * 4) +
          Real.exp (-u0) / (1 + Real.exp (-u0)) ^ 2 * (β * 1 * c + β * (1 / 2) * 4) = dF := by
      dsimp only [dF]; ring
    rw [hdFeq] at hsum
    exact hsum
  have hdFpos : 0 < dF := by positivity
  have htend := hFderiv.tendsto_slope_zero_right
  have hev : ∀ᶠ h in nhdsWithin (0 : ℝ) (Set.Ioi 0),
      0 < h⁻¹ * (ktoF β ρ (1 / 2 + h) - ktoF β ρ (1 / 2)) :=
    htend.eventually (Ioi_mem_nhds hdFpos)
  have hev2 : ∀ᶠ h in nhdsWithin (0 : ℝ) (Set.Ioi 0), h < 1 / 2 :=
    nhdsWithin_le_nhds (Iio_mem_nhds (by norm_num : (0 : ℝ) < 1 / 2))
  have hev3 : ∀ᶠ h in nhdsWithin (0 : ℝ) (Set.Ioi 0), 0 < h :=
    self_mem_nhdsWithin
  obtain ⟨h, hhpos, hhlt, hslope⟩ := (hev3.and (hev2.and hev)).exists
  have hFlt : ktoF β ρ (1 / 2) < ktoF β ρ (1 / 2 + h) := by
    have hmul : 0 < ktoF β ρ (1 / 2 + h) - ktoF β ρ (1 / 2) := by
      have := mul_pos hhpos hslope
      rwa [mul_inv_cancel_left₀ (ne_of_gt hhpos)] at this
    linarith
  refine ⟨1 / 2 + h, ⟨by linarith, by linarith⟩, ?_⟩
  unfold ktoLoss
  have h2p : 0 < 2 * p - 1 := by linarith
  have hprod : (2 * p - 1) * ktoF β ρ (1 / 2) < (2 * p - 1) * ktoF β ρ (1 / 2 + h) :=
    mul_lt_mul_of_pos_left hFlt h2p
  exact mul_lt_mul_of_pos_left (by linarith) hlam

/-- 2c. Positive companion (`q → 0⁺` boundary closure): `lim_{q → 0⁺} ktoLoss β ρ p lam q = ktoLossAtZero p lam`
    and `ktoLossAtOne p lam < ktoLossAtZero p lam` for `p > 1/2, λ > 0`, closing global `q* > 1/2`. -/
theorem kto_boundary_zero_dominated
    {β ρ p lam : ℝ} (hβ : 0 < β) (hρ0 : 0 < ρ) (hρ1 : ρ < 1)
    (hp : 1 / 2 < p) (hlam : 0 < lam) :
    Filter.Tendsto (ktoLoss β ρ p lam) (nhdsWithin 0 (Set.Ioi 0)) (nhds (ktoLossAtZero p lam)) ∧
    ktoLossAtOne p lam < ktoLossAtZero p lam := by
  refine ⟨?_, ?_⟩
  · have hsym :
        ∀ᶠ q in nhdsWithin (0 : ℝ) (Set.Ioi 0),
          ktoF β ρ q = 2 - ktoF β (1 - ρ) (1 - q) := by
      have hlt1 : ∀ᶠ q in nhdsWithin (0 : ℝ) (Set.Ioi 0), q < 1 :=
        nhdsWithin_le_nhds (Iio_mem_nhds (by norm_num : (0 : ℝ) < 1))
      filter_upwards [self_mem_nhdsWithin, hlt1] with q hq0 hq1
      have h1q : 0 < 1 - q := sub_pos.mpr hq1
      have h1ρ : 0 < 1 - ρ := sub_pos.mpr hρ1
      have hdelta_sym : delta q ρ = -delta (1 - q) (1 - ρ) := by
        unfold delta
        have h1 : 1 - (1 - q) = q := by ring
        have h2 : 1 - (1 - ρ) = ρ := by ring
        rw [h1, h2, Real.log_div (ne_of_gt hq0) (ne_of_gt h1q),
            Real.log_div (ne_of_gt h1q) (ne_of_gt hq0),
            Real.log_div (ne_of_gt hρ0) (ne_of_gt h1ρ),
            Real.log_div (ne_of_gt h1ρ) (ne_of_gt hρ0)]
        ring
      unfold ktoF
      rw [hdelta_sym]
      have h1 : 1 - (1 - q) = q := by ring
      rw [h1]
      have ha : β * (1 - q) * -delta (1 - q) (1 - ρ) = -(β * (1 - q) * delta (1 - q) (1 - ρ)) := by ring
      have hb : β * q * -delta (1 - q) (1 - ρ) = -(β * q * delta (1 - q) (1 - ρ)) := by ring
      rw [ha, hb, sigmoid_neg, sigmoid_neg]
      ring
    have hF0 : Filter.Tendsto (ktoF β ρ) (nhdsWithin 0 (Set.Ioi 0)) (nhds (1 / 2 : ℝ)) := by
      have hcomp := (tendsto_ktoF_at_one (ρ := 1 - ρ) hβ).comp tendsto_one_sub_Ioi
      have hsub := (tendsto_const_nhds (x := (2 : ℝ))).sub hcomp
      have hval : (2 : ℝ) - 3 / 2 = 1 / 2 := by norm_num
      rw [hval] at hsub
      exact hsub.congr' (hsym.mono fun _ h => h.symm)
    unfold ktoLoss ktoLossAtZero
    have hL0 := (tendsto_const_nhds (x := lam)).mul
      ((tendsto_const_nhds (x := 2 * p)).sub
        ((tendsto_const_nhds (x := 2 * p - 1)).mul hF0))
    have hval : lam * (2 * p - (2 * p - 1) * (1 / 2 : ℝ)) = lam * (2 * p + 1) / 2 := by ring
    rwa [hval] at hL0
  · unfold ktoLossAtOne ktoLossAtZero
    nlinarith

end ComparatorChallenges.KTO
