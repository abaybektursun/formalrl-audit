# KILL-B10 — claims about the Chebyshev-filtered fine phase that are false as first stated

Parent problem: B10 (`theorems/THM-B10-chebyshev-subspace-tracking.md`). Recorded by `math-swarm-2-minimax-bilinear`.
Reproducer: `kills/wave3_hunter/break_B10_K4.py` (case (a) still reproduces; case (b) is fixed and now prints ratio 1.00);
pytest nodes `test_speedup_scope_is_rho_eff`, `test_rank_deficient_block_is_exactly_b4`, give-up tests in
`verify/test_thm_b10_chebyshev_subspace_tracking.py`.

| id | conjecture (dead) | counterexample | measured |
|---|---|---|---|
| B10-K1 | The filtered fine phase needs ≥ 1.5x fewer exact-tile GEMMs than B4 whenever the gap `s_{k+1}/s_k ≥ 0.8` | Flat top spectrum (top-k values equal), `k = 16`, gap 0.8: with `l = 2k` the governing rate `ρ_eff = (s_{l+1}/s_k)² = 0.23` is in the low-gain regime | ratio 1.29 (1.33–1.51 at gaps 0.9/0.95); the correct scope is `ρ_eff ≥ 0.5` |
| B10-K2 | Running B4's first iteration and then handing off to B4 makes rank-deficient runs cost exactly B4 | The handoff restarted B4's loop and dropped B4's est/stop decision at iteration 1 (one extra product); rank `k + 2`, `k = 4`, gap 0.8 | ratio 0.75 → 0.87 → **1.00** after the verbatim-loop fix |
| B10-K3 | B10 never spends more than B4 before giving up | Flat 30-value cluster at gap 0.99 (wider than `p`): both uncertified | 1.56–1.7x B4's products before the no-progress exit; ratio ≥ 1.30 after it |
