# Comparator Challenge 6: Overlong Truncation Masking Exact Potential & Unified Ordering

- **Targets:** Hugging Face `TRL` (`mask_truncated_completions=True`), `DAPO` §3.4 (`arXiv:2503.14476`), `NeMo-RL` (`overlong_filtering` KEEP / DROP).
- **Status:** `exact_characterization` (closed-form potential for all `G ≥ 2` and all exchangeable zero-sum group advantages).
- **Deployed Algorithm Affected:** Flag-specific (`mask_truncated_completions=True` / `overlong_filtering`); unmasked Soft Overlong Punishment (`ρ = 0`) restores exact `∇J`.

## Formalized Statements (`Challenge.lean`)
1. `overlong_masking_exact_potential_algebra`: Proves `p · a_1 + (1 - p) · a_0 = 0 → partialMaskUpdate ρ a_1 a_0 dp dt = Q · p · (dp/p + ρ · dt)` identically for `Q = a_1 / (1 - p)`.
2. `overlong_keep_curve_potential`: Proves along any differentiable curve `θ ↦ (J θ, P_trunc θ)` that KEEP masking (`ρ = 1`) satisfies `E[U_KEEP] = Q · J(θ) · d/dθ (log J(θ) + P_trunc(θ))`.
3. `overlong_d1_ascent_reversal`: Witness `D1` (`c_S = 1/2, c_L = 1, τ = 3/5`) proving `d/dθ (log J + P_trunc) = (10 - 3θ) / (5(5 - θ)) > 0` on `[0, 1]` while `dJ/dθ = -1/10 < 0`.
4. `overlong_unified_ordering_and_restoration` *(Positive Companion)*: Proves exact `Q · dp` restoration at `ρ = 0`, exact DROP identity `F(1 - t) d(p/(1 - t))`, and universal potential ordering `log J ≤ log J + P_trunc ≤ log(J / (1 - P_trunc))`.

## Verification
```bash
cd lean
lake comparator --config ComparatorChallenges/OverlongMasking/comparator.json --paranoid
```
