# KILL-B12 — where the adaptive slice count does not reach the 1.25x target

Parent problem: B12 (`theorems/THM-B12-adaptive-slice-tracking.md`). Recorded by `math-swarm-2-minimax-bilinear`.
Evidence: `benchmarks/b12_subspace/results_cost.json` (cost model), the `c="proven"` run in
`verify/test_thm_b12_adaptive_slice_tracking.py`, and `benchmarks/b12_subspace/results.json`.

| id | conjecture (dead) | counterexample / reason | measured |
|---|---|---|---|
| B12-K1 | An adaptive per-degree slice count gives >= 1.25x fewer slice-pair GEMMs than fixed-S B10 for N = 1024..32768 with a proven-safe rule | With the worst-case-proven constant `c_t = 128 q_t²(1−ρ)/(κ₀ρ)` the rule saves only 1.07x; B4's conservative cost model predicts 1.08–1.21x; warm starts begin at S = 4 (no estimate yet) and save nothing; `257×1031` saves 1.09x (+1 degree) | 1.25x is met only in measurement on cold starts with the calibrated `c = 64` (geo-mean 1.40, range 1.28–1.51) |
