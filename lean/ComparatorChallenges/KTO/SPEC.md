# Comparator Challenge 5: KTO Theorem 4.3 Interior Optimum Witness & Universal Majority Preference

- **Paper:** K. Ethayarajh, W. Xu, N. Muennighoff, D. Jurafsky, D. Kiela, *"KTO: Model Alignment as Prospect Theoretic Optimization"*, ICML 2024 (PMLR 235) / `arXiv:2402.01306` (v2–v5, Theorem 4.3).
- **Status:** `scope_refined` (KTO's qualitative majority-preference contrast over DPO holds universally via `q* > 1/2`; strict determinism `q* = 1` does not minimize literal Eq. (7) when `z_0 = KL(π_θ ‖ π_ref)`).
- **Deployed Algorithm Affected:** No — production KTO detaches `z_0` (stop-gradient), which avoids the literal Eq. (7) interior brake.

## Formalized Statements (`Challenge.lean`)
1. `kto_thm43_counterexample`: Exact rational witness (`β = 2, ρ = 1/5, p = 2/3, λ = 1`) satisfying the DPO hypothesis `2/75 < 16/75` while `L_KTO(1/2) = 4/5 < 5/6 = L_KTO(1⁻)`.
2. `kto_strictly_prefers_mirror` *(Positive Companion)*: For all `β > 0, ρ ∈ (0, 1), p ∈ (1/2, 1), λ > 0` and `q ∈ (0, 1/2)`, proves `L_KTO(1 - q) < L_KTO(q)`.
3. `kto_midpoint_not_optimal` *(Positive Companion)*: Proves `F'(1/2) > 0` universally, yielding `∃ q ∈ (1/2, 1), L_KTO(q) < L_KTO(1/2)` — together establishing every global minimizer satisfies `q* > 1/2`.

## Verification
```bash
cd lean
lake comparator --config ComparatorChallenges/KTO/comparator.json --paranoid
```
