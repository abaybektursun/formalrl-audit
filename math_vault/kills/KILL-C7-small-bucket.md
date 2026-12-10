# KILL-C7 — where the small-bucket E2M1 adjoint does not reach its training-step target

Parent problem: C7 (`theorems/THM-C7-small-bucket-e2m1-adjoint.md`). Recorded by `math-swarm-2-minimax-bilinear`; measurements
by the `c7-fastpath` sub-worker (Xeon 8488C, 1 thread, cold weights from a 128 MiB pool, 11 interleaved repeats, medians; load
average 5.8–10). Data: `benchmarks/c7_adjoint/results.json`.

| id | conjecture (dead) | counterexample | measured |
|---|---|---|---|
| C7-K1 | The small-bucket register path + fused single-read weight stream gives `≥ 1.15×` on the training step at `N = 1024`, `d ∈ {2880, 4096}` for the production expert banks | Buckets with `N_r ≥ 32` rows (every `E ≤ 64` at `N = 1024`, and all configurations at `N ≥ 4096`): C7's margin at `n = 32` is 1.11–1.26× (adjoint), 0.86–0.95× (forward), 1.10–1.18× (backward) — below the `1.24×` the guarded dispatch requires (`e = 0.107`), so dispatch keeps C5 (1.00×) | The step is FMA/decode-bound there, not weight-read-bound: single-core DRAM 11 GB/s makes `W` cost 0.057 ns/weight against `≥ 0.6` ns/weight of compute, so the proven 33 % W-byte cut does not show up. Met only for `E = 128, K = 2` (1.27–2.34×) and `E = 256, K ≤ 4` (2.07–2.16×); `d = 4096, E = 128, K = 4`: 1.08×. A quieter calibration (`e = 0.05`) reaches only 1.08–1.14× |
