# Comparator Challenge 12: Overlong Truncation Masking Soft-Penalty Amplification & DROP Restoration

- **Targets:** Mean-centered GRPO (`scale_rewards="none"`, no group-std division) with hard length cutoff (`L_cache = 0`, not TRL's piecewise-linear soft overlong ramp), KEEP-in-mean vs DROP-from-mean truncated-completion masking (`TRL`, `DAPO`, `NeMo-RL`) under soft overlong penalty `c ≥ 0`.
- **Status:** `exact_characterization` (exact finite-`G` (`∀ G ≥ 2`) and `G → ∞` conditional/net weight laws for KEEP-in-mean vs DROP-from-mean under a 3-class payoff `(1, 0, -c)` on `(success, failure, truncated)`).
- **Deployed Algorithm Affected:** Under KEEP-in-mean masking (`scale_rewards="none"`, `L_cache = 0`), adding a negative overlong penalty `-c` amplifies net truncation bias `E[w_KEEP]` by `1 + c(1 - p_tr)/p_s` (`190/79 ≈ 2.405×` at `F3` GSM8K Step-0 rates) and induces failure/boundary sign flips; switching to DROP-from-mean restores `E[w_DROP] = 0` and penalty-invariant conditional signs for all `c ≥ 0`.

## Formalized Statements (`Challenge.lean`)
1. `finite_group_keep_sign_flips`: For all `G ≥ 2`, `p_s, p_f, p_tr > 0` (`p_s + p_f + p_tr = 1`), and `c ≥ 0`, proves `condExpWeightKeep = ((G - 1)/G) * weightKeep` on non-truncated classes, exact failure sign-flip threshold `condExpWeightKeep ... 1 > 0 ↔ c > p_s / p_tr`, and opposite-sign failure-truncation boundary scores between KEEP-masked and unmasked weights whenever `0 < c < p_s / p_tr`.
2. `net_keep_bias_amplification_and_f3_witness`: Proves for all `G ≥ 2` that `E[w_KEEP(c)] = ((G - 1)/G) * p_tr * (p_s + c(1 - p_tr)) > 0` with exact amplification ratio `E[w_KEEP(c)] / E[w_KEEP(0)] = 1 + c(1 - p_tr)/p_s`, proves the matching `G → ∞` population KEEP-vs-DROP limit, and evaluates the `F3` GSM8K Step-0 witness (`p_s = 79/128`, `p_f = 32/128`, `p_tr = 17/128`, `c = 1`) at exact `190/79 ∈ (2.405, 2.406)`.
3. `drop_from_mean_unbiased_restoration` *(Positive Companion)*: Proves pointwise zero-sum `∑_i groupWeightDrop = 0`, exact net unbiasedness `E[w_DROP] = 0`, penalty-invariant conditional weights `(1 - e_G) * weightDrop` (`e_G ∈ (0, 1)`) with zero failure sign flip for all `c ≥ 0`, and the exact finite-`G` KEEP-minus-DROP shift identity (strictly positive on failures iff `0 < c ∨ 3 ≤ G`, vanishing identically at `G = 2, c = 0`).

## Verification
```bash
cd lean
lake comparator --config ComparatorChallenges/OverlongSoftAmplification/comparator.json --paranoid
```
