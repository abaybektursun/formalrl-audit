# KILL-A8-D2-wave2 — row normalisation to max 1 before 2-slicing; tail mass by subtraction

Coordinator `math-swarm-1-semisep-divergences`. Script: `python kills/kill_wave2_counterexamples.py` (< 2 s); output below
copied from a run on 2026-12-03. Theorems: `theorems/THM-A8-tiled-semisep-scan.md` §5, `THM-D2-topk-tail-reconstruction.md` §7.

| id | conjecture | verdict |
|---|---|---|
| A8-K1 | A power-of-two row normalisation to maximum ≈ 1 (both directions, or up-only) before splitting a binary32 operand into two (1,8,7) slices removes the low-slice underflow | **false** when a row mixes a large entry with a tiny one that carries the output |
| D2-K1 | The teacher tail mass `ε = 1 − Σ_I exp(y_i − log Z_q)` is accurate in binary32 | **false** for small `ε`: no correct digit at `ε = 1e−7` |

## A8-K1

64×32 operand `A`: column 1 = 72 (meets zero data), column 0 = `u·1e−37`, `u ~ U(1,2)` (normal binary32, carries the
output), right operand nonzero only in row 0 (representable). Outputs `|y| ≈ 4.4e−37` are normal.

    A8-K1  |y| ~ 4.4e-37 (normal binary32)
       row prescale max->1   rel. error 2.20e-02
       row prescale up-only  rel. error 1.90e-04
       row prescale impl     rel. error 2.76e-06

Normalising to max 1 scales the tiny entry *down* (two-sided) or leaves it (up-only); its low slice (`~2^{−8}` smaller) is
below the (1,8,7) normal range and loses its bits. The impl scales every row maximum to `2^40` (`PRESCALE_EXP`), which
keeps low slices normal for entries down to `2^{−158}` times the row maximum and leaves `2^88` of overflow headroom.
An earlier version of the impl used the up-only rule; the A8 suite did not catch the mixed-scale case, this script does.

## D2-K1

`M = 32768`, `K = 64`, teacher top-K logits `10 + N(0,1)`, tail shifted to the prescribed mass; all arithmetic binary32:

    D2-K1  M = 32768, K = 64, binary32:
       eps 1e-01: subtraction rel. err 2.38e-07   exp(log Z_tail - log Z_q) 3.87e-07
       eps 1e-03: subtraction rel. err 2.26e-04   exp(log Z_tail - log Z_q) 6.89e-08
       eps 1e-05: subtraction rel. err 1.06e-02   exp(log Z_tail - log Z_q) 3.39e-07
       eps 1e-07: subtraction rel. err 2.58e+00   exp(log Z_tail - log Z_q) 2.25e-07

The subtraction has absolute error `≈ (K + |log Z_q|)·u32` independent of `ε`. Fix: the oracle sends `log Z_tail` (one more
scalar per row) and `ε = exp(log Z_tail − log Z_q)`; the student tail is accumulated directly as `Z_tail`, never as
`Z_p − Σ_I e^{x_i}`.

## Addendum (suite audit by the counterexample subagent, `notes/coord1/HUNT-W2.md` §6) — two claims of mine, corrected

| id | claim (as first written) | verdict | executable evidence |
|---|---|---|---|
| A3-K1 | Masking the conv adjoint by a factor 0 (`w̄_{t,k} = (m_{t,k} v̄_t) ⊙ x_{t−k}`) is equivalent to the forward's select mask | **false**: an Inf/NaN in a masked-out window row leaves the forward finite but makes `w̄` (static) or `W̄_f, b̄_f, x̄` (dynamic) non-finite (`0·Inf = NaN`) | `scratch/coord1/hunt-w2/a3_suite_nan_masked.py`; now `test_masked_nonfinite_rows_never_leak` (fails on the old code) |
| D2-K2 | Exact worst case over `Q` of `‖q − ε/n‖_∞` for the uniform tail is `max(c − ε/n, ε/n − ℓ)` | **false** when no vertex coordinate reaches `c` (`c > ε − (n−1)ℓ`, confident teacher) or none sits at `ℓ`: `n=7, ε=0.1, ℓ=0.001, c=0.2` → exact 0.0797 vs 0.1857; `n=4, ε=0.39, ℓ=0, c=0.1` → 0.0075 vs 0.0975 | `test_gradient_bias_bounds_and_attainment` (brute force over all vertices); correct form `max(v_max − ε/n, ε/n − v_min)` over the vertex multiset |

Also corrected without a kill entry: the direct-ε error bound becomes `(|log Z_tail| + |log Z_q| + |log ε| + 4)·u32·1.01`
(the old form missed the subtraction rounding — 242/20000 production-range violations, worst 1.66× — and a `+2` constant
misses the binary32 `exp` error on small logs — 678/2e6 violations, worst 1.27×; confirmed independently by the precision
subagent on 8e7 draws), and the single-seed subtraction table was replaced by 12-seed statistics.
