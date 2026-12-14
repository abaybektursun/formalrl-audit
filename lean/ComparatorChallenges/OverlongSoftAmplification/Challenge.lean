import Mathlib

namespace ComparatorChallenges.OverlongSoftAmplification

/-!
Finite-group (`G ≥ 2`) and population (`G → ∞`) analysis of KEEP-in-mean vs DROP-from-mean
truncated-completion masking under a soft overlong penalty `c ≥ 0`.

Scope: models mean-centered GRPO (`scale_rewards="none"`, no group-std division) with a hard
length cutoff (`L_cache = 0`, not TRL's piecewise-linear soft overlong ramp) and i.i.d. group
draws `ω : Fin G → Fin 3` across classes `0 = success` (payoff `1`), `1 = failure` (payoff `0`),
and `2 = truncated` (payoff `-c`).
-/

/-- 3-class payoff vector `(1, 0, -c)` for `(success, failure, truncated)`. -/
def payVec (c : ℝ) : Fin 3 → ℝ :=
  ![1, 0, -c]

/-- Population KEEP baseline retaining truncated items (`p_s - c * p_tr`). -/
def meanKeep (p_s p_tr c : ℝ) : ℝ :=
  p_s - c * p_tr

/-- Population DROP baseline excluding truncated items (`p_s / (1 - p_tr)`). -/
noncomputable def meanDrop (p_s p_tr : ℝ) : ℝ :=
  p_s / (1 - p_tr)

/-- Population unmasked mean-centered weight `payVec c s - meanKeep p_s p_tr c`. -/
def weightUnmask (p_s p_tr c : ℝ) (s : Fin 3) : ℝ :=
  payVec c s - meanKeep p_s p_tr c

/-- Population KEEP-in-mean masked weight: `0` on `s = 2`, `payVec c s - meanKeep` otherwise. -/
def weightKeep (p_s p_tr c : ℝ) (s : Fin 3) : ℝ :=
  if s = 2 then 0 else payVec c s - meanKeep p_s p_tr c

/-- Population DROP-from-mean masked weight: `0` on `s = 2`, `payVec c s - meanDrop` otherwise. -/
noncomputable def weightDrop (p_s p_tr c : ℝ) (s : Fin 3) : ℝ :=
  if s = 2 then 0 else payVec c s - meanDrop p_s p_tr

/-- Failure-truncation boundary score along direction `(0, -1, +1)`: `-w 1 + w 2`. -/
def bdyScore (w : Fin 3 → ℝ) : ℝ :=
  -w 1 + w 2

/-- i.i.d. group product probability mass `∏ g, pVec (ω g)`. -/
def groupProb {G : ℕ} (pVec : Fin 3 → ℝ) (ω : Fin G → Fin 3) : ℝ :=
  ∏ g : Fin G, pVec (ω g)

/-- Finite-group mean payoff (truncated items retained in the mean). -/
noncomputable def groupMeanPay {G : ℕ} (c : ℝ) (ω : Fin G → Fin 3) : ℝ :=
  (∑ g : Fin G, payVec c (ω g)) / (G : ℝ)

/-- Finite-group unmasked centered weight of item `g`. -/
noncomputable def groupWeightUnmask {G : ℕ} (c : ℝ) (ω : Fin G → Fin 3) (g : Fin G) : ℝ :=
  payVec c (ω g) - groupMeanPay c ω

/-- Finite-group KEEP-in-mean masked weight of item `g`. -/
noncomputable def groupWeightKeep {G : ℕ} (c : ℝ) (ω : Fin G → Fin 3) (g : Fin G) : ℝ :=
  if ω g = 2 then 0 else payVec c (ω g) - groupMeanPay c ω

/-- Non-truncated ("active") items of a group configuration `ω`. -/
def activeItems {G : ℕ} (ω : Fin G → Fin 3) : Finset (Fin G) :=
  Finset.univ.filter fun g => ω g ≠ 2

/-- Number of non-truncated items in a group configuration `ω`. -/
def groupActiveCount {G : ℕ} (ω : Fin G → Fin 3) : ℕ :=
  (activeItems ω).card

/-- Finite-group DROP-from-mean baseline (mean over non-truncated items only). -/
noncomputable def groupMeanDrop {G : ℕ} (c : ℝ) (ω : Fin G → Fin 3) : ℝ :=
  (∑ g ∈ activeItems ω, payVec c (ω g)) / (groupActiveCount ω : ℝ)

/-- Finite-group DROP-from-mean masked weight of item `g`. -/
noncomputable def groupWeightDrop {G : ℕ} (c : ℝ) (ω : Fin G → Fin 3) (g : Fin G) : ℝ :=
  if ω g = 2 then 0 else payVec c (ω g) - groupMeanDrop c ω

/-- Conditional expected KEEP weight of item `g` given class `a`. -/
noncomputable def condExpWeightKeep {G : ℕ} (p_s p_f p_tr c : ℝ) (g : Fin G) (a : Fin 3) : ℝ :=
  (∑ ω : Fin G → Fin 3,
      groupProb ![p_s, p_f, p_tr] ω * (if ω g = a then groupWeightKeep c ω g else 0))
    / ![p_s, p_f, p_tr] a

/-- Conditional expected unmasked weight of item `g` given class `a`. -/
noncomputable def condExpWeightUnmask {G : ℕ} (p_s p_f p_tr c : ℝ) (g : Fin G) (a : Fin 3) : ℝ :=
  (∑ ω : Fin G → Fin 3,
      groupProb ![p_s, p_f, p_tr] ω * (if ω g = a then groupWeightUnmask c ω g else 0))
    / ![p_s, p_f, p_tr] a

/-- Conditional expected DROP weight of item `g` given class `a`. -/
noncomputable def condExpWeightDrop {G : ℕ} (p_s p_f p_tr c : ℝ) (g : Fin G) (a : Fin 3) : ℝ :=
  (∑ ω : Fin G → Fin 3,
      groupProb ![p_s, p_f, p_tr] ω * (if ω g = a then groupWeightDrop c ω g else 0))
    / ![p_s, p_f, p_tr] a

/-- Net expected KEEP weight `E[w_KEEP]` of item `g` in a group of size `G`. -/
noncomputable def expectedWeightKeep {G : ℕ} (p_s p_f p_tr c : ℝ) (g : Fin G) : ℝ :=
  ∑ ω : Fin G → Fin 3, groupProb ![p_s, p_f, p_tr] ω * groupWeightKeep c ω g

/-- Net expected DROP weight `E[w_DROP]` of item `g` in a group of size `G`. -/
noncomputable def expectedWeightDrop {G : ℕ} (p_s p_f p_tr c : ℝ) (g : Fin G) : ℝ :=
  ∑ ω : Fin G → Fin 3, groupProb ![p_s, p_f, p_tr] ω * groupWeightDrop c ω g

/-- Finite-group DROP attenuation `e_G = E[1 / (1 + N)] = (1 - p_tr ^ G) / (G * (1 - p_tr))`. -/
noncomputable def dropInvCount (G : ℕ) (p_tr : ℝ) : ℝ :=
  (1 - p_tr ^ G) / ((G : ℝ) * (1 - p_tr))

/-- 1. Exact finite-`G` (`∀ G ≥ 2`) KEEP-in-mean sign-flip conditions under soft overlong penalty
    `c ≥ 0` (mean-centered GRPO with `scale_rewards="none"`, hard cutoff `L_cache = 0`, i.i.d.
    draws):
    (i) on non-truncated classes `a ∈ {0, 1}`, `condExpWeightKeep = ((G - 1) / G) * weightKeep`;
    (ii) failure-outcome sign flip: failed non-truncated items receive strictly positive expected
         KEEP weight iff `c > p_s / p_tr`, zero iff `c = p_s / p_tr`, and negative iff
         `c < p_s / p_tr` (threshold independent of `G`);
    (iii) boundary/surviving sign flip: whenever `0 < c < p_s / p_tr`, the failure-truncation
          boundary score of KEEP-masked and unmasked conditional weights have opposite signs. -/
theorem finite_group_keep_sign_flips {G : ℕ} (hG : 2 ≤ G) (p_s p_f p_tr c : ℝ)
    (hs : 0 < p_s) (hf : 0 < p_f) (htr : 0 < p_tr) (hsum : p_s + p_f + p_tr = 1) (hc : 0 ≤ c)
    (g : Fin G) :
    (∀ a : Fin 3, a ≠ 2 →
      condExpWeightKeep p_s p_f p_tr c g a =
        (((G : ℝ) - 1) / (G : ℝ)) * weightKeep p_s p_tr c a) ∧
    (0 < condExpWeightKeep p_s p_f p_tr c g 1 ↔ p_s / p_tr < c) ∧
    (condExpWeightKeep p_s p_f p_tr c g 1 = 0 ↔ c = p_s / p_tr) ∧
    (condExpWeightKeep p_s p_f p_tr c g 1 < 0 ↔ c < p_s / p_tr) ∧
    bdyScore (condExpWeightKeep p_s p_f p_tr c g) =
      (((G : ℝ) - 1) / (G : ℝ)) * (p_s - c * p_tr) ∧
    bdyScore (condExpWeightUnmask p_s p_f p_tr c g) =
      (((G : ℝ) - 1) / (G : ℝ)) * (-c) ∧
    (0 < c → c < p_s / p_tr →
      bdyScore (condExpWeightKeep p_s p_f p_tr c g) *
        bdyScore (condExpWeightUnmask p_s p_f p_tr c g) < 0) := by
  sorry

/-- 2. Exact net `E[w_KEEP]` bias amplification ratio `1 + c * (1 - p_tr) / p_s` and `F3` rate
    evaluation:
    (i) for ALL finite `G ≥ 2`, `E[w_KEEP(c)] = ((G - 1) / G) * p_tr * (p_s + c * (1 - p_tr)) > 0`,
        and the net bias amplification ratio `E[w_KEEP(c)] / E[w_KEEP(0)]` equals
        `1 + c * (1 - p_tr) / p_s` (`> 1` for `c > 0`);
    (ii) in the `G → ∞` population KEEP-vs-DROP limit, `condExpWeightKeep - condExpWeightDrop`
         converges to `p_tr * (p_s / (1 - p_tr) + c)`, whose `c`-vs-`0` ratio equals
         `1 + c * (1 - p_tr) / p_s` (note: NOT claimed as a class-conditional finite-`G`
         KEEP/DROP ratio at `G = 2, c = 0`, where that shift vanishes; see theorem 3);
    (iii) concrete `F3` GSM8K Step-0 rate evaluation (`p_s = 79/128`, `p_f = 32/128`,
          `p_tr = 17/128`, `c = 1`, `N = 128` greedy eval `pass@1 = 0.6172`, `P_trunc = 0.1328`):
          exact ratio `190 / 79` (`2.40506...`), strictly exceeding `2.40` and `2.405`. -/
theorem net_keep_bias_amplification_and_f3_witness :
    (∀ (p_s p_f p_tr c : ℝ),
      0 < p_s → 0 < p_f → 0 < p_tr → p_s + p_f + p_tr = 1 → 0 ≤ c →
      (∀ (G : ℕ), 2 ≤ G → ∀ g : Fin G,
        expectedWeightKeep p_s p_f p_tr c g =
          (((G : ℝ) - 1) / (G : ℝ)) * (p_tr * (p_s + c * (1 - p_tr))) ∧
        0 < expectedWeightKeep p_s p_f p_tr c g ∧
        expectedWeightKeep p_s p_f p_tr c g / expectedWeightKeep p_s p_f p_tr 0 g =
          1 + c * (1 - p_tr) / p_s ∧
        (0 < c →
          1 < expectedWeightKeep p_s p_f p_tr c g / expectedWeightKeep p_s p_f p_tr 0 g)) ∧
      (∀ a : Fin 3, a ≠ 2 →
        Filter.Tendsto
          (fun n : ℕ =>
            condExpWeightKeep (G := n + 1) p_s p_f p_tr c 0 a -
              condExpWeightDrop (G := n + 1) p_s p_f p_tr c 0 a)
          Filter.atTop (nhds (p_tr * (p_s / (1 - p_tr) + c))) ∧
        (weightKeep p_s p_tr c a - weightDrop p_s p_tr c a) /
          (weightKeep p_s p_tr 0 a - weightDrop p_s p_tr 0 a) =
            1 + c * (1 - p_tr) / p_s)) ∧
    (∀ (G : ℕ), 2 ≤ G → ∀ g : Fin G,
      expectedWeightKeep (79 / 128) (32 / 128) (17 / 128) 1 g /
        expectedWeightKeep (79 / 128) (32 / 128) (17 / 128) 0 g = 190 / 79) ∧
    (240 : ℝ) / 100 < 190 / 79 ∧
    (2405 : ℝ) / 1000 < 190 / 79 ∧
    (190 : ℝ) / 79 < 2406 / 1000 := by
  sorry

/-- 3. Exact DROP-from-mean unbiased restoration and finite-`G` KEEP-minus-DROP boundary law:
    excluding truncated completions from both the gradient and the group mean yields:
    (i) pointwise zero-sum `∑_i groupWeightDrop c ω i = 0` in every group configuration `ω`;
    (ii) exact zero net expected weight `E[w_DROP] = 0` (zero truncation distortion for all `G ≥ 2`
         and all `c ≥ 0`);
    (iii) exact conditional DROP weight `(1 - e_G) * weightDrop` with `e_G ∈ (0, 1)`, completely
          invariant to the overlong penalty `c`, strictly positive on successes (`a = 0`) and
          strictly negative on failures (`a = 1`, no sign flip for any `c ≥ 0`);
    (iv) exact finite-`G` KEEP-minus-DROP shift identity showing that on failed items the shift
         is strictly positive iff `0 < c ∨ 3 ≤ G`, and vanishes identically at `G = 2, c = 0`. -/
theorem drop_from_mean_unbiased_restoration {G : ℕ} (hG : 2 ≤ G) (p_s p_f p_tr c : ℝ)
    (hs : 0 < p_s) (hf : 0 < p_f) (htr : 0 < p_tr) (hsum : p_s + p_f + p_tr = 1) (hc : 0 ≤ c)
    (g : Fin G) :
    (∀ ω : Fin G → Fin 3, ∑ i : Fin G, groupWeightDrop c ω i = 0) ∧
    expectedWeightDrop p_s p_f p_tr c g = 0 ∧
    0 < dropInvCount G p_tr ∧
    dropInvCount G p_tr < 1 ∧
    (∀ a : Fin 3, a ≠ 2 →
      condExpWeightDrop p_s p_f p_tr c g a =
        (1 - dropInvCount G p_tr) * weightDrop p_s p_tr c a ∧
      condExpWeightDrop p_s p_f p_tr c g a = condExpWeightDrop p_s p_f p_tr 0 g a) ∧
    0 < condExpWeightDrop p_s p_f p_tr c g 0 ∧
    condExpWeightDrop p_s p_f p_tr c g 1 < 0 ∧
    (∀ a : Fin 3, a ≠ 2 →
      condExpWeightKeep p_s p_f p_tr c g a - condExpWeightDrop p_s p_f p_tr c g a =
        (((G : ℝ) - 1) / (G : ℝ)) * (p_tr * (p_s / (1 - p_tr) + c)) +
          (dropInvCount G p_tr - 1 / (G : ℝ)) * weightDrop p_s p_tr c a) ∧
    (0 < condExpWeightKeep p_s p_f p_tr c g 1 - condExpWeightDrop p_s p_f p_tr c g 1 ↔
      0 < c ∨ 3 ≤ G) ∧
    (∀ g2 : Fin 2,
      condExpWeightKeep p_s p_f p_tr 0 g2 1 - condExpWeightDrop p_s p_f p_tr 0 g2 1 = 0) := by
  sorry

end ComparatorChallenges.OverlongSoftAmplification
