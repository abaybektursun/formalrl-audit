# Audit wave 4: adversarial pass on G8, G9, H9 (w3-hunter, coord-4)

No G8 / G9 / H9 implementation existed when this pass ran (no `impl/g8_*`, `impl/g9_*`, `impl/h9_*`), so every claim
was attacked with independent scratch references against the existing THM-G2 / THM-G6 / THM-H3 code:
`scratch/coord-4/w3-hunter/` (`test_g8_survival.py` hypothesis fuzz, `g8_round.py`, `g8_ffd*.py`, `g9_ref.py`,
`g9_search.py`, `g9_band_tie.py`, `h9_cost.py`, `h9_probe.py`, `blas_probe*.py`, `k_*.py` = extracted kill snippets).
Every kill snippet exits 0 from the repository root in 0.01–0.10 s (re-run after writing).

## Verdicts

| claim | verdict | kill / evidence |
|---|---|---|
| G8-1 skip empty documents in BFD | **survives** for the non-empty assignments and the row count: zero weights sort last and never change a residual (3,000 hypothesis cases vs REF-BFD extended to `w = 0`). Edge case: an all-empty input opens 1 row under REF semantics and 0 when skipped. The G2 state machine rejects `hist[0] ≠ 0`, so G8 must filter empties before the histogram | `test_g8_survival.py::test_g8_1_skip_empty` |
| G8-2 parallel histogram + IS-BFD bit-exact for any p, N mod p ≠ 0 | **survives** when the histogram and scatter passes use the *same* contiguous partition (1,500 cases, `p ≤ 70`, including `p > N`, both ceil-chunk and libgomp `schedule(static)`). Pitfall, not a kill: mixing two partitions (ceil chunk in one loop, `omp for schedule(static)` in the other) is exact whenever `p ∣ N` and wrong at `N = 5, p = 4`. Also size per-thread tables by the *actual* team size (`omp_get_num_threads()` inside the region), not `omp_get_max_threads()` | `test_g8_survival.py::test_g8_2_*` |
| G8-3 single rounding α·B → (1,8,7) matches `rn_1_8_7(alpha*B)` | **refuted**: the reference double-rounds (binary64 → binary32 → bf16). `alpha = 1/sqrt(128)`, `B = -0.446084922536808`: single −0.039306640625, reference −0.03955078125 (rate 8.5e-6). Subnormal `2^-134 + 2^-160`: single `2^-133`, reference `0`. Binary32 multiply path mismatches at 1.05e-5. Bit trick without a NaN branch maps NaN `0x7FFFFFFF` to `-0.0` and NaN `0x7F800001` to `+Inf`. `VCVTNEPS2BF16` (present on this CPU) flushes subnormals | `kills/KILL-G8-3-double-rounding-187-staging.md` |
| G8-4 int32 offsets suffice (N = 10^6, len ≤ 32768) | **refuted**: overflow at document 65,537 for length 32768; at `N = 10^6` for any mean length > 2147. Safe iff `Σ len ≤ 2^31 − 1`. Weights from wrapped int32 differences stay exact (modular), addresses do not | `kills/KILL-G8-4-int32-csr-offsets.md` |
| G8-5 FFD and BFD give equal row counts on Zipf / log-normal | **refuted**: log-normal at `C = 32768`, `N = 32`, seed 335972779: FFD 11 rows, BFD 10. Zipf `C = 4096`, 16 lengths with `Σ = 7C`: FFD 8, BFD 7. Rare (≈ 1/1,250 draws with lengths comparable to `C`; 0/800 for many short sequences) | `kills/KILL-G8-5-ffd-bfd-row-count-seqlen.md` |
| G9-1 band never discards the optimum | **survives when consistent** (`f, h, φ, gap` at one μ, `gap ≥ UB − L(μ)`; 3-line proof; 808 random instances, 0 failures). **Refuted** for (a) band at a stale `μ' = 1` with the gap of `L(μ*)` and (b) any gap below `OPT − L(μ*)`, e.g. `UB − lb_c` with the grid-ceiled bound: the 2-stage instance (OPT 3, L 8/3) loses the optimum and the band DP returns 4 | `kills/KILL-G9-1-band-mu-gap-mismatch.md` |
| G9-2 band has O(N) states | **refuted**: identical stages with tied choices at μ* (generic, since μ* is a breakpoint). N = 67, G6 returns `gap` (bound 200, OPT 201): band = 2,278/2,278 `(i,P)` states and 55,806/55,806 `(i,P,E)` states (`> N³/8`), even with gap 0 | `kills/KILL-G9-2-band-is-whole-state-space.md` |
| G9-3 binding budget ⇒ E* = E_max | **refuted**: 3 stages, E_max = 4 achievable (T 101), unique optimum T 1 at E 3. True: `E* ≥ E_max − (OPT − L)/μ*`; search that E-window | `kills/KILL-G9-3-binding-budget-optimum-below-emax.md` |
| H9-1 compacted = uncompacted bitwise for survivors | **refuted** three ways: OpenBLAS `M = 1` dispatches to GEMV (228/256 entries differ at K = 2880); THM-H3's default SR draws noise by position (33% of entries); amax scale over the active set. Stable for `M ≥ 2` and row permutations on this OpenBLAS | `kills/KILL-H9-1-compaction-changes-surviving-rows.md` |
| H9-2 compaction never costs more than it saves | **refuted** in THM-H3's own roofline: P 48, H 2048, N 2048, hazard 0.001: compacted 10.52 ms > uncompacted 10.29 ms (97/504 grid settings, up to +2.2%). Per depth even when the gate is on (P 8, N 4096, h 0.02, depth 2: 0 tiles saved, 9.8 µs cost) | `kills/KILL-H9-2-compaction-overhead-exceeds-saving.md` |
| H9-3 unstable compaction order is output-identical | **refuted**: positional SR (33% of entries) and per-tile M-scales (86% of rows) change with the order. Row-local maps are order-free (control in snippet) | `kills/KILL-H9-3-unstable-compaction-order.md` |

## Actionable consequences for the builders

* **G8 staging parity**: replicate `double → float (RN) → bf16 (RNE bit trick) + explicit NaN → 0x7FC0`; do not use a
  single correctly-rounded conversion or `VCVTNEPS2BF16` in the parity path. Offsets: accept int32 only behind
  `offsets[N] ≤ INT32_MAX` (host O(1) check), otherwise int64.
* **G9**: compute `gap := UB − (φ(μ) − p·E_max)/q` at the multiplier the `f`/`h` tables were built with; the E-window
  inside the band is `[E_max − gap/μ, E_max]`; measure `|band|` after the two `Θ(N·W)` passes and fall back when it is
  `Θ(N·W)` (homogeneous stacks). The >400× target needs symmetry breaking or per-state Pareto filtering, not the band
  alone.
* **H9**: counter-based SR keyed on the original row id; fixed tile GEMM with padded `BLOCK_M` (never a library call
  with the live row count); compaction only when the live-tile count drops by at least `ρ_H = F/(6H·BW)` (2.4% at
  H = 2048, 0.74% at H = 6656) of the current layout, or hole-filling (moves only newly halted rows; requires the
  row-local conditions of KILL-H9-3). Update the guard to charge the policy executed.

## Not attempted / limits

* No compiled C++ was available to test; G8-2's survival is for the algorithm (Python simulation of the two-pass
  per-thread scheme), not for a binary.
* G9-1 under non-dyadic floating data (optimum exactly on the band boundary) was not demonstrated numerically; the
  kill file recommends a `2(N+2)u·φ` slack.
* BLAS behaviour is specific to numpy 2.5.5 + scipy-openblas 0.3.34 on a Xeon 8488C; the M ≥ 2 stability is an
  observation, not a guarantee.

## Addendum: re-check after `impl/h9_halting_compaction.py` landed (h9-kernel's reply, `h9_proofs.md` §3b)

* KILL-H9-1 and KILL-H9-3 stand as statements about unconditional bitwise equality. The H9 impl meets the
  row-determinism conditions the kills name: fixed padded tile GEMM, RN storage, per-row scales, stable scan, and
  stochastic rounding keyed on row id in its new test. Not re-attacked.
* KILL-H9-2 still applies to H3's `halting_guard`. `h9.plan` takes the argmin over fixed, in-place and the two
  compaction modes, so within its own model it is never slower than `min(fixed, in-place)`.
  Attacked further with **realised, tile-correlated depths**
  (`scratch/coord-4/w3-hunter/h9_plan_corr.py`): the choice comes from `plan(q)` (i.i.d. law) and is priced by
  `compaction_cost_model(depths=…)`. The grid has 360 settings per layout: P ∈ {8, 16, 48}, the four production
  H values, N ∈ {1024, 4096, 16384}, hazard 0.005–0.2. Layouts tested: sorted (similar depths share tiles), i.i.d., interleaved.
  * **Zero regression survives.** The chosen mode is never slower than fixed depth (worst ratio 1.0000) in any layout.
  * **Opportunity loss.** The choice can be slower than the best mode for the realised depths:
    * up to 7.4% with the sorted layout (P 16, H 2048, N 1024, hazard 0.02): `plan(q)` picks `fixed`, while in-place
      halting is better because clustered halting empties whole tiles;
    * up to 4.2% with i.i.d. depths (finite-sample effect plus the 2% margin).

    This is below the 1.15× bar, so it is not a kill. If the producer packs rows by length or document, call
    `plan(depths=…)` on a calibration batch instead of the i.i.d. law.
