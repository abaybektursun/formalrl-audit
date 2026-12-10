# KILL-B4 — shortcuts for SVD-free subspace extraction that do not reach sin-theta < 1e-6

Parent problem: B4 (`theorems/THM-B4-svdfree-subspace-tracking.md`). Recorded by `math-swarm-2-minimax-bilinear`.
Executable counterexamples: pytest nodes in `verify/test_thm_b4_svdfree_subspace_tracking.py` (≈ 12 s):
`test_three_slices_are_not_enough_at_high_kappa`, `test_flat_tail_needs_oversampling_beyond_cluster`; the floor argument
of B4-K1 is THM-B4 L4 with the binary32 accumulation level.

| id | conjecture (dead) | counterexample / reason | measured |
|---|---|---|---|
| B4-K1 | 2–3 (1,8,7) operand slices with plain binary32 accumulation suffice for `sin θ < 10⁻⁶` | Any normwise error `η|G||V|` per product gives a floor `≈ η‖G‖_F/(σ_k(1 − ρ))` (noisy subspace iteration, Hardt–Price); binary32 accumulation over `n` terms has `η ≈ u₃₂√n`, far above the target at `κ_top = 10²…10⁴`, gap 0.95. Fixed by exact 256-long K-tiles (block-fixed-point slices, partial sums `≤ 2²⁴`) + double-float accumulation across tiles | floor argued from L3/L4; fine phase with auto `S` reaches `0.8–2·10⁻⁷` |
| B4-K2 | A fixed `S = 3` block-fixed-point split is enough at any condition number | `κ_top = 10³`, gap 0.8: `S = 3` stalls at `1.56·10⁻⁵`; the automatic rule `S = clip(⌈(1 + log₂(64‖G‖_F/(s_k·tol·(1−ρ))))/9⌉, 3, 6)` reaches `1.17·10⁻⁷` | `test_three_slices_are_not_enough_at_high_kappa` |
| B4-K3 | Oversampling `p = max(16, k)` always gives the `(σ_{l+1}/σ_k)²` rate | Flat tail: 24 singular values equal to `s_{k+1}` (gap 0.95) with `p = 16` (`l` inside the cluster): `2·10⁻⁶` after 127 iterations; `p = 32` (`l` above the cluster): `6.9·10⁻⁷` in 26. Oversampling must exceed the near-gap cluster | `test_flat_tail_needs_oversampling_beyond_cluster` |
| B4-K7 | The coarse phase's 2-slice per-entry split has error `≈ 2⁻¹⁶|G||V|` (module docstring) | `impl/b4` `_run.mm` (and `b4_engine.Engine.mm`) computes `a@X + a@rn(X − rn X) + b@rn X`, i.e. `g_h·X` (full `X`) plus `g_h·X_lo` again: the low part is counted twice; it should be `a@rn(X)` (found by `probe-fix`, wave 5) | relative coarse-product error `≈ 1.6·10⁻³`, not `2⁻¹⁶`. Certificates are computed in the fine phase and are unaffected; iteration counts and every measured B4/B10/B12/B14 table reflect it. Not fixed this wave (would change every table); follow-up B17 |
