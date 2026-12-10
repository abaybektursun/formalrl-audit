# H9: host-sync-free row compaction for adaptive-depth halting (proofs)

Drop-in: `impl/h9_halting_compaction.py` (249 lines). Test: `verify/test_thm_h9_halting_compaction.py` (27 tests, about 3 s).
Benchmark: `benchmarks/h9_compaction/` (roofline **model** with the H3 `HW` constants). Scratch, mutants and probes:
`scratch/coord-4/h9-kernel/`.

## 0. Kernel schedule (per depth l = 1..P, all launches enqueued up front, the host never reads device data)

Buffers:
* `X[2]` (N×H) and `ID[2]` (N): ping-pong;
* `out` (N×H): original row order;
* `cnt[P+2]`: zeroed once, with `cnt[1] = N`;
* status words `(P×T)`: zeroed once.

`T = ⌈N/BM⌉` is static for every launch.

| launch | grid | body |
|---|---|---|
| K1 | T × ⌈F/BN⌉ | exit iff `t·BM ≥ cnt[l]`; masked load of `X[cur]`; `h = st(tanh(x W1 + b1))` |
| K2 | T × ⌈H/BN⌉ | same exit; `y = st(x + h W2 + b2)`; epilogue: `out[id] ← y` (the final scatter) and the partial gate logits per column tile |
| K3 | T | same exit; logit = Σ of the column partials in a fixed order; `c_i = valid_i ∧ ¬halt_i`; local exclusive scan `e`; tile offset by decoupled look-back; `X[nxt][off_t + e_i] ← out[id_i]` and `ID[nxt][…] ← id_i` for `c_i = 1`; the last active tile writes `cnt[l+1]` |

`two_level` replaces K3 with three kernels: flags and tile sums, a one-block scan of the T sums, then the gather. The result is identical.

The tile loops are explicit `(BLOCK_M, BLOCK_N, BLOCK_K) = (128, 128, 64)`, with two stages of `(1,8,7)` A/B operands plus a binary32 accumulator. SRAM use is
`2·(BM·BK + BK·BN)·2 + BM·BN·4 = 128 KiB ≤ 192 KiB` (asserted at import). K3 holds `BM` flags, `BM·⌈H/BN⌉` partials and one
streamed `BN`-wide row chunk.

**State format: `(1,8,7)` storage (default), binary32 accumulation.**
* The inter-depth format must be the one the uncompacted baseline already uses. The gather is a bit copy, so the format never affects equality (Thm 1).
* `(1,8,7)` halves the gather traffic: `2sH` bytes per survivor, `s = 2`.
* fp32 storage (`mode="f32"`) is supported for residual streams that cannot tolerate per-depth `2^-8` rounding. It doubles the compaction overhead (§2 table C): 2.6 ms against 5.1 ms at H = 2048, N = 32768, P = 48.

**No host syncs.**
* The host issues `3P` launches (lookback) or `5P` launches (two-level) and reads nothing.
* `cnt[l]` is consumed only inside kernels, as the exit predicate and the mask.
* `cnt[l+1]` keeps its zero initialisation when no tile is active, so "everyone halted" needs no branch.

**Lemma 0 (look-back is deadlock-free and exact).** At depth `l` the non-exiting tiles are exactly the prefix
`{0, …, A_l − 1}`, with `A_l = ⌈cnt[l]/BM⌉`, because the exit predicate is monotone in `t`. An active tile's look-back visits only
indices `< t`, all of them active, so it never waits on an exited tile.

With tile tickets drawn from an atomic counter in issue order (Merrill–Garland), predecessors are always scheduled, so the protocol is live. The
offsets are integer sums, which are associative and exact, so the result does not depend on the order in which tiles resolve. The model resolves each
wave of `wave` CTAs in reverse order to exercise the longest aggregate chains.

## 1. Theorem 1 (bitwise equality) and the row-determinism condition

**Definition (RD, row-deterministic tile body).** Let the tile body at depth `l` be given:
* a `BM`-row tile;
* a row position `i`;
* the other rows' contents, including padding;
* the occupancy mask.

It returns `(y_i, z_i)`, the stored state and the gate logit of row `i`. It is RD if there is a map `φ_l` such that
`(y_i, z_i) = φ_l(x_i)` bitwise, for every position, every set of tile-mates, every padding content and every occupancy. The halting
coin must be a function of `(row id, l)` only. In `impl`, `halt_rule` uses splitmix64 keyed on `(id, l, seed)`.

Sufficient implementation conditions (all met by `residual_tile`):
* (a) every output element is reduced over `k` in a fixed order (the `_mma` sequential chain, the same `BLOCK_K` split and the same column-partial order for every tile);
* (b) no statistic is shared across rows;
* (c) the same kernel variant runs for full and partial tiles;
* (d) randomness is keyed by row id, not by buffer position or tile id;
* (e) the gather and scatter are bit copies, with no format conversion.

**Theorem 1.** Suppose the tile body is RD at every depth. Then for every input `x`, every `N ≥ 1`, every `BM ≥ 1` and both scan variants, the
compacted execution and the in-place execution (rows fixed, tile skipped iff it has no active row, masked stores)
produce bitwise-identical `out` and halting depths. Moreover, at every depth the multiset of (id, state) pairs of the surviving rows is
identical, and in the compacted buffer the ids appear in increasing order (stable compaction).

*Proof.* Induction on `l`. Invariant `I_l`, for both executions:
* the active set is `S_l = {r : τ_r ≥ l}`;
* each active row `r` holds state `s_l(r)` (the same bits in both executions);
* `out[r]` holds the state at depth `min(τ_r, l − 1)`;
* compacted only: `ID[cur][0 : |S_l|]` lists `S_l` in increasing order, `X[cur][j]` holds `s_l(ID[cur][j])`, and `cnt[l] = |S_l|`.

`I_1` holds by initialisation, with `S_1 = all rows` and `s_1 = st(x)`.

Step `l`:
* Every active row lies in some non-exiting tile: compacted tiles cover `[0, cnt[l])`, and in-place tiles run iff they contain an active row.
* By RD its `(y, z)` equals `φ_l(s_l(r))` in both executions, whatever its position or tile-mates and whatever the padding.
* Both write `y` to `out[r]` (the K2 epilogue scatter, or the masked in-place store) and leave inactive rows untouched.
* The halting decision is a function of `(z, r, l)`, so both executions compute the same `S_{l+1}`.

Compacted gather:
* Tile `t` holds positions `[t·BM, (t+1)·BM)` of an increasing id list.
* Row `i` with `c_i = 1` goes to `off_t + e_i`, where `off_t = Σ_{u<t} agg_u` (Lemma 0) and `e_i = Σ_{j<i} c_j`.
* The map is strictly increasing in `(t, i)`, so `ID[nxt][0 : |S_{l+1}|]` is `S_{l+1}` in increasing order.
* The copy `X[nxt][·] ← out[id]` moves bits unchanged.
* The last active tile writes `inc = |S_{l+1}|`, and if `S_l = ∅` the slot stays 0. So `I_{l+1}` holds.

After depth `P` every row has halted, and `out[r] = s_{τ_r+1}(r)` in both executions. ∎

Corollaries (tested):
* a row run alone (`N = 1`) gives the same bits as inside the batch;
* permuting the input rows permutes the outputs bitwise (deterministic gate);
* padding rows poisoned with NaN do not leak into valid rows.

Not masking the padding (feeding stale rows) is an *equivalent* mutant under RD, but masking remains mandatory: it prevents out-of-bounds reads at the end of the buffer and protects non-RD kernels.

**Proposition 2 (RD is necessary).**

Setup:
* At depth 1 both executions use the identity layout.
* At depth `l ≥ 2` row `r` sits at position `r mod BM` with the in-place mates `S_l ∩ tile(r)`, and at position `rank_{S_l}(r) mod BM` with compacted mates.
* With the id-keyed coin (or per-row gate biases), any subset `S_2 ⊂ [N]` is realisable.

Claim: if the tile body is not RD on such a pair of contexts, i.e. `φ` differs between the two contexts for some state `x_r`, then the
run with `x_r` in row `r` and that halting set produces a different `out[r]` at depth 2. The reason is that `out[r]` is
overwritten by the depth-2 result, and if `r` halts later the difference propagates as a different input.

So "bitwise equal for all inputs and all gates" ⇔ RD on all contexts that compaction can induce. RD includes **batch invariance**: the reduction order of every element must not depend on the launch's row count `M`. Compaction changes `M` from `N` to `cnt[l]` at every depth, so any kernel configuration keyed on `M` breaks equality. This matches the prior art (`notes/coord-4/literature/prior_art_w3_G8_G9_H9.md`, H9-4):
* Thinking Machines, "Defeating Nondeterminism in LLM Inference" (Sep 2025), states the requirement: "the reduction order for each element must be fixed regardless of the batch-size of the kernel". Split-K matmul, split-reduction RMSNorm and split-KV attention violate it.
* DREX (arXiv 2512.15705 v2, §6) observes it: with default kernels only 68–70% of documents are identical between N = 64 and N = 1; under vLLM's batch-invariant mode all 20,055 decisions agree, with bit-identical margins.

`impl` passes `launch_rows` (the `M` of the launch) to the tile body, so tests can model `M`-keyed heuristics; `residual_tile` ignores it.

Three concrete witnesses (in `test_row_determinism_is_necessary`) show differing rows, all of them at depth ≥ 2, as the proof predicts:

* **per-tile dynamic activation scale** (fp8/microscaling-style amax over the tile's rows), a statistic shared across rows. Rows differ bitwise in binary32 and in `(1,8,7)`.
* **batch-size-dependent split-K** (`tile_splitk_batch`): split-K = 2 whenever the launch has `M ≤ 256` rows, the cuBLAS-style small-M heuristic that DREX and Thinking Machines identify. In binary32, rows differ as soon as compaction drops `cnt[l]` below 256.
* **occupancy-dependent split-K** (partial tiles take a split-K = 2 kernel), a tile-shape choice keyed on the tile's own fill. Rows differ in binary32. In `(1,8,7)` the storage rounding hides most binary32 discrepancies: a flip needs the fp32 difference to cross a `2^-8` rounding boundary. Only 3–6 of 1200 rows differ (`scratch/coord-4/h9-kernel/splitk_f187.py`), so **a `(1,8,7)`-only test can miss an RD violation**: always test RD in binary32 (kill H9-1).

## 2. Cost model per depth (`compaction_cost_model`; `F, BW, launch` from H3 `HW`, `HW9` labelled as model)

Two model choices follow the prior art:
* **Scan, select and gather run at memcpy speed.** Merrill & Garland (NVR-2016-002, §1 and §5.2, Fig. 12) report that single-pass decoupled look-back scans and select-if move about 2n data and "match the performance ceiling of memcpy for large problems". CUB `DeviceSelect::If` keeps the original relative order. The model charges compaction bytes at `copy_eff·BW` with `copy_eff = 0.9`, the usual memcpy fraction of peak. The scan is over integer flags, so it is exact and deterministic. Run-to-run variation from look-back applies only to floating-point prefix sums.
* **Weight floor.** Every launch with at least one active row reads all `(1,8,7)` weights (`24H²` bytes), whatever its row count. Each group of `l2_rows = 1024` rows (GROUP_M = 8 swizzle × 128-row tiles) shares one HBM read of a weight panel through L2. Block time is `max(compute, weight bytes) + launch`. Below `F/BW ≈ 295` active rows the block is **weight-bound**: removing rows removes no time, so compaction saves about 0.

Notation:

| symbol | meaning |
|---|---|
| `n_l` | active rows at depth `l` |
| `A_l = ⌈n_l/BM⌉` | compacted active tiles |
| `pad_l = A_l·BM − n_l ∈ [0, BM)` | padding rows of the last tile |
| `U_l` | in-place tiles with ≥ 1 active row (exact from sampled depths; `T(1 − (1 − R_l)^BM)` for i.i.d. rows) |
| `fl = 24H²` | FLOPs per row of the block (attention `4H²` + MLP `8H²` parameters, in `(1,8,7)`) |
| `ncol = ⌈H/BN⌉` | column tiles |
| `s` | state bytes |

| term (depth l) | in place | compacted (look-back) | two-level adds |
|---|---|---|---|
| block | `max(fl·U_l·BM/F, fl·⌈U_l·BM/l2_rows⌉/BW) + launch` | `max(fl·A_l·BM/F, fl·⌈A_l·BM/l2_rows⌉/BW) + launch` (padding included) | — |
| exiting CTAs | `⌈2(T−U_l)·ncol/NSM⌉·t_exit` | `⌈2(T−A_l)·ncol/NSM⌉·t_exit` | — |
| gate (l < P) | `2H·n_l/F + 8·ncol·U_l·BM/BW + launch` | `2H·n_l/F + 8·ncol·A_l·BM/BW + launch` | — |
| scan (l < P) | — | status words `16·A_l` bytes, ids in `4·A_l·BM` bytes (at `copy_eff·BW`), `⌈A_l/NSM⌉·t_lb` | flags `8·A_l·BM` bytes, tile sums `8T` bytes, `+2·launch` |
| gather (l < P) | — | `(2sH + 4)·n_{l+1}` bytes at `copy_eff·BW` (state read + write, id write) | — |
| final scatter | 0 (in-place store) | 0 (the K2 epilogue writes `out[id]` in place of the in-place store) | — |

The test checks that `A_l`, `U_l` and the moved rows equal the counts the executed kernel model records.

Last-tile padding as a fraction of active row-depths, P = 48, BM = 128: 8.1% at N = 1024, 2.4% at 4096, 0.31% at 32768.

## 3. Guard (`plan`)

Write `ΔW = Σ_l [block_inplace − block_compact + exit_inplace − exit_compact]` (the tile work saved) and
`C = Σ_{l<P} [gate_c − gate_u + scan + gather]` (scan, gather, look-back and launch). Then, exactly,
`t_inplace − t_compact = ΔW − C`, so **compaction pays iff ΔW > C**. Halting (in either form) runs only if
`t_mode < (1 − 0.02)·t_fixed`, which gives zero regression by construction.

Per depth in the compute-bound regime, dropping the `O(BM)`-byte terms, depth `l` pays iff

`(U_l − A_l)·BM·24H²/F > (2sH + 4)·n_{l+1}/(copy_eff·BW) + launch + t_lb`,

which reads: the fraction of rows already halted must exceed `ρ_g·(n_{l+1}/N) + BM/N + launch·F/(24H²N)`, with
`ρ_g = (2sH+4)·F/(24H²·copy_eff·BW) ≈ 54.7·s/(2H)`: 2.7% at H = 2048 and 0.82% at H = 6656 for `(1,8,7)`; double that for fp32.
Since `U_l ≈ T` for BM ≥ 64 and P ≥ 8 (the slowest row of a 128-row tile is almost always still active), in-place
halting is worthless at N ≥ 1024: its best modelled speedup is 1.0034×.

In the weight-bound regime (`A_l·BM < F/BW`, about 295 rows) the left side is 0, because both modes pay the weight floor. The right side is positive, so the guard switches compaction off. This is the decode regime where DREX measures at most 7.0% (Table 7 ratios 0.96–1.01).

**Modelled guarded speedups** (soft-Snell law of H3, depths sampled per row, BM = 128, `(1,8,7)` state; full grid in
`benchmarks/h9_compaction/RESULTS.md`):

| P | H = 2048, N = 1024 | H = 2048, N = 32768 | H = 6656, N = 1024 | H = 6656, N = 32768 |
|---|---|---|---|---|
| 8 | 1.000× (guard off) | 1.035× | 1.038× | 1.054× |
| 16 | 1.042× | 1.113× | 1.100× | 1.135× |
| 48 | 1.325× | 1.574× | 1.429× | 1.613× |

* At P = 48 the range is 1.299–1.617× over every H, N ∈ {1024, …, 32768}, BM ∈ {64, 128} and state format, above the 1.25× target.
* The minimum over all configurations, including a "late" gate where 98% of rows run all depths and the decode shapes, is 1.000×.
* Look-back beats two-level everywhere: two launches fewer and no flag traffic. At N = 1024, H = 2048, P = 48 the two give 1.325× against 1.236×.

**Which regimes reach > 1.25× (honest statement, model).**

| regime | modelled guarded speedup | why |
|---|---|---|
| P = 48, soft-Snell law (E[depth]/P = 0.61), N ≥ 1024 | 1.30–1.62× | compute-bound for most depths; ceiling `P/E[depth] ≈ 1.63×` |
| P = 48, N = 512 | 1.10–1.27×; > 1.25× only at H = 6656 with BM = 64 | 20 of 48 depths weight-bound |
| P = 16 | ≤ 1.136× | E[depth]/P = 0.87 |
| P = 8 | ≤ 1.055×; guard off at N = 1024 for H ≤ 2880 | E[depth]/P = 0.94 |
| weight-bound decode, N ≤ 256 (every launch < 295 rows) | compaction chosen in 0 of 288 configs; raw look-back 0.86–0.99× at N = 64 and 256; guarded 1.000× | weight floor. At N = 16 raw look-back reaches 1.13× and the guard picks in-place halting (up to 1.13×). Both gains come from the whole 16-row batch exiting before depth P (SkipDecode-style), not from compacting rows |
| late-halting gate (98% of rows run to P) | 1.000× (guard off) | nothing to save |

So the > 1.25× target holds only for deep stacks (P = 48) with an early-halting stop law, in compute-bound batched or prefill shapes (N ≥ 1024). It does not hold for decode.

## 3b. Response to the w3-hunter kills (`kills/KILL-H9-{1,2,3}-*.md`)

The kills refute the *unconditional* statements. None of them breaks Theorem 1 as stated, which assumes RD and stable compaction, or the `plan` guard.

* **KILL-H9-1** (bitwise equality fails). The three mechanisms are:
  * GEMV dispatch at `M = 1` (OpenBLAS);
  * stochastic-rounding noise drawn by array position;
  * an amax scale over the active rows.

  Each one violates RD condition (a), (d) or (b). `impl` avoids all three:
  * a fixed tile GEMM is padded to `BLOCK_M` and never calls a library with the live count. `test_stable_order_and_final_scatter` runs a row alone (`N = 1`) and checks it matches the batch bitwise;
  * storage uses RN;
  * scales are per row.

  New test `test_stochastic_rounding_keyed_by_row_id_is_bitwise_positional_is_not`: SR keyed on `(seed, row id, depth, column)` stays bitwise equal under both scans. The same SR keyed on buffer slots changes more than 20% of rows, all of them at depth ≥ 2. The tile body now receives `row_ids`, `slots` and `depth`, so such variants are testable.
* **KILL-H9-3** (unstable order). Theorem 1 already requires the stable exclusive scan, which is also tested. Order-freedom holds only for row-local, slot-free maps, as the kill says, and that is RD.
* **KILL-H9-2** (eager compaction can cost more than it saves). The kill is true of a guard that compares only against fixed depth, which is H3's `halting_guard`. `plan` also prices in-place halting and the weight floor, so its choice is never slower than `min(fixed, in-place)`. On the hunter's 504-setting grid (geometric hazards 0.001–0.2) that holds in 0 violations of 504; hunter case 1 (`P = 48, H = 2048, N = 2048, h = 0.001`) gives `fixed`. This is tested on a subgrid in `test_guard_never_slower_than_inplace_or_fixed_hunter_grid`.

  The per-depth point stands. Eager compaction gathers at every depth, including depths that free no tile.

  **Lazy compaction (not implemented, quantified).** Compact at depth `l` only if the tiles it frees pay for that one gather:
  `T_B(tiles_run_l) − T_B(⌈n_l/BM⌉) ≥ (2sH+4)·n_l/(copy_eff·BW) + t_lb`.
  * Every executed compaction then pays for itself within one depth.
  * To keep the single-pass look-back, the decision must use the counts known when K3 starts (`tiles_run_l`, `n_l`), so it is one depth stale.
  * K2 must write `y` in place into the slot, and halted slots become holes until the next compaction.

  The most it can gain is the eager overhead it removes: on the soft-Snell grid where compaction is chosen, that is at most 5.3% of `t_compact` (median 1.8%; at most 3.2% at P = 8). That is below the CLAUDE.md follow-up bar (> 1.15×), so it is recorded here and not built.

**Correlated row order (w3-hunter re-check, `notes/coord-4/audit_wave4.md`).** The re-check priced `plan(q)` choices on realised depths in three row layouts: sorted, i.i.d. and interleaved, 360 settings each. The chosen mode was never slower than fixed depth (worst ratio 1.0000).

Following the i.i.d. law does give up some speed. With rows sorted so similar depths share tiles, in-place halting empties whole tiles: up to 7.4% is missed (P = 16, H = 2048, N = 1024, h = 0.02), and up to 4.2% with i.i.d. depths. Both are below the follow-up bar. The `plan` docstring now says to pass `depths=` from a calibration batch in production row order when rows are packed by length or document.

## 4. Refuted shortcuts

| kill | false | true |
|---|---|---|
| H9-1 | a bitwise test in `(1,8,7)` certifies row determinism | storage rounding hides a split-K violation in 99.5–99.75% of rows (3–6 of 1200 differ); test RD in binary32 |
| H9-2 | in-place halting with device-side tile skipping recovers part of the saving | at most 1.0034× at N ≥ 1024 (P = 8…48, BM = 128): tile occupancy is set by the slowest row |
| H9-4 | row compaction also pays in decode | weight-bound below about 295 rows per launch: raw 0.86–0.99× at N = 64 and 256, so the guard turns it off (DREX: ≤ 7.0% measured) |
| H9-3 | compaction state must be fp32 for exactness | exactness needs only that the gather is a bit copy; the format is the baseline's inter-depth format |

## 5. Not proven / limits

* All times come from the roofline **model**: the H3 `HW` constants, plus `HW9` values for the CTA-exit wave (0.5 µs), the look-back hop (1 µs), L2 weight-panel reuse (1024 rows) and memcpy efficiency (0.9). None of it is measured on a device.
* If rows are tokens of one sequence (attention), halted tokens must keep their K/V visible. Compaction then gathers queries only and must not shrink the KV set. The toy block is row-local, so this does not arise here.
* The model ignores occupancy effects of small grids, which are common to all modes.
* Liveness of the look-back assumes ticket-ordered tile ids. With `blockIdx` order and early-exit CTAs it holds by Lemma 0 only when the hardware schedules lower CTA ids no later than higher ones.
* The numpy `_mma` models a fixed-order MMA. A real port must check that the device MMA's reduction order does not depend on the row position, which holds for standard tensor-core MMA fragments of a fixed shape.
