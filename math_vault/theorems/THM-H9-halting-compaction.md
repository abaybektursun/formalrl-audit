# THM-H9 — Host-Sync-Free Row Compaction Between Halting Depths: Bitwise Equality under Row Determinism and a 1.30–1.62× Guarded Saving at P = 48

**Problem:** H9 (Track H, priority 1; follow-up of THM-H3). **Coordinator:** math-swarm-4-combinatorial-unification.
**Sources:** `notes/coord-4/h9_proofs.md` and `benchmarks/h9_compaction/RESULTS.md` (h9-kernel);
`notes/coord-4/literature/prior_art_w3_G8_G9_H9.md`.
**Drop-in:** `impl/h9_halting_compaction.py` (249 lines). **Test:** `verify/test_thm_h9_halting_compaction.py`
(27 tests, about 3 s; 7 of 8 mutants caught, and the survivor is provably equivalent).

## 0. Actionable summary

`run_adaptive_depth(x, blocks, gate, P, BLOCK_M, compact=True, mode, scan="lookback"|"two_level")` runs `P`
residual blocks with a halting gate. Between depths the surviving rows are compacted **on device**: all launches
are enqueued up front, and the host never reads device data. Per depth:

1. K1: the block tile kernel (`128 × 128 × 64` tiles, 128 KiB SRAM, fp32 accumulators, `(1,8,7)` state). Tiles
   whose start index is ≥ the device-side survivor count exit at once. The grid stays `ceil(N/BM)`.
2. K2: its epilogue writes every row's result to `out[id]` (the final scatter, in original row order) and
   produces the per-row continue flags.
3. K3: finalises the gate and computes tile offsets with a **decoupled look-back** scan (two-level available).
   A stable bit-copy gather writes survivors' `(id, state)` into a ping-pong buffer, and the last tile writes
   the survivor count.

**Guard** (`plan`): compact at a depth iff the saved tile work exceeds scan + gather + look-back + launch,
i.e. exactly `t_inplace − t_compact > 0`. Per depth it pays once more than about `49.2·s/(2H)` of the rows have
halted (2.4% at `H = 2048`, 0.74% at `H = 6656`).

## 1. Theorem (bitwise equality) and its necessary condition

**Definition (RD).** A tile body is *row-deterministic* if each row's output `(y_i, z_i)` is a fixed function
`φ_l(x_i)` of that row's input alone, bitwise, regardless of position, tile-mates, padding contents and
occupancy. Halting coins must be keyed by `(row id, depth)`. Sufficient conditions:
* a fixed `k`-reduction order and `BLOCK_K` split for every tile;
* no statistic shared across rows;
* the same kernel variant for full and partial tiles, **and for every launch size** (batch invariance: no
  split-K or tile-shape choice keyed on the launch's row count; the impl passes `launch_rows` to the body to
  test exactly this);
* row-id-keyed randomness;
* bit-copy gather and scatter.

**Theorem 1.** If the tile body is RD at every depth, then for every `x`, every `N ≥ 1`, every `BM` and both
scans, the compacted execution and the in-place execution (fixed rows, masked stores) produce bitwise-identical
outputs and halting depths. The compacted buffer also lists the survivors in increasing id order (stable).
*Proof.* Induction on depth with the invariant that both executions have the same active set and the same
state bits per active row. RD gives equal `(y, z)` in both; the halting decision depends only on
`(z, id, l)`. The look-back offsets make the gather map strictly increasing, and the copies move bits
unchanged. ∎ (note §1)

**Proposition 2 (RD is necessary).** For any context pair that compaction can induce (any survivor set is
realisable with id-keyed coins), a non-RD body gives a different `out[r]` at depth 2. Three tested witnesses:
* a per-tile dynamic activation scale (microscaling-style amax over the tile's rows);
* an occupancy-dependent split-K (small-M GEMM heuristics);
* a launch-size-dependent split-K (`tile_splitk_batch`: split-K = 2 when a launch has ≤ 256 rows), which
  diverges once compaction drops below 256 rows (cf. DREX §6, Thinking Machines on batch invariance).

*Caveat:* in `(1,8,7)` storage the split-K violation changes only 3–6 of 1200 rows, so **RD must be tested in
binary32**. A `(1,8,7)`-only test can miss it.

**Proposition 3 (cost model).** The per-depth bytes, FLOPs and launches of K1–K3, including last-tile
padding, match the executed tile counts exactly (tested).
* Block time is `max(compute, weight bytes) + launch`.
* Every launch with at least one active row reads all weights; L2 reuse is modelled as one weight read per
  1024 rows.
* Scan, select and gather run at memcpy speed (`0.9 ×` peak bandwidth; Merrill–Garland, CUB `DeviceSelect`).
* Below about 295 active rows a launch is **weight-bound**, and compaction saves nothing there.

Roofline constants are those of THM-H3 `HW`, labelled as a model.

## 2. Modelled guarded speedup (`(1,8,7)` state, soft-Snell stop law; roofline model)

| regime | guarded speedup |
|---|---|
| P = 48, N ≥ 1024, H ∈ {2048, …, 6656} | **1.30–1.62×** (e.g. 1.325× at N = 1024, H = 2048; 1.613× at N = 32768, H = 6656) |
| P = 48, N = 512 | 1.10–1.27× (20 of 48 depths weight-bound) |
| P = 16 | ≤ 1.136× |
| P = 8 | ≤ 1.055× (guard off at N = 1024 for H = 2048, 2880) |
| decode, N ≤ 256 | compaction chosen in 0 of 288 configurations (raw look-back 0.86–0.99×, consistent with DREX ≤ 7%) |
| "late" gate (98% run all depths) | 1.000× (guard off) |

* Halting without compaction tops out at 1.0034×.
* `plan` prices fixed depth, halting without compaction and halting with compaction, and is never slower than the
  faster of the first two (0 of 504 on the hunter's grid). Compacting only at depths that free a tile would add at
  most 5.3% (median 1.8%); this is recorded in the proof note and not built.
* Look-back beats the two-level scan everywhere.
* The guarded speedup is ≥ 1.000× in every configuration.

**Target (> 1.25× at P = 48, zero regression at P = 8 and N = 1024):** met under the model for N ≥ 1024. It is not met
for decode-sized batches, where the guard correctly declines.

## 3. The (1,8,7) clause

The stored state between depths is `(1,8,7)` in both executions. The gather is a bit copy, so the format cannot
affect equality, and it halves the gather bytes against fp32. In fp64 mode the result is within 1e-11 of a
binary64 oracle.

## 3a. Refuted shortcuts (kills H9-1 … H9-3) and a composition warning

| kill | false statement | true instead |
|---|---|---|
| H9-1 | compacted and uncompacted runs are always bitwise equal | numpy/BLAS matmul takes a different path with one surviving row (228 of 256 entries change); RD kernels (fixed `_mma` chain) are required |
| H9-2 | compaction never costs more than it saves | 10.52 ms against 10.29 ms at hazard 0.001; the guard compacts only when `t_inplace − t_compact > 0` |
| H9-3 | an unstable compaction order gives identical outputs after scatter | false under position-keyed randomness (33% of entries change); use a stable gather and id-keyed randomness |

**Composition with THM-H3.** H3's stochastic rounding of stored state draws its noise by **array position**.
Under compaction, positions change, so SR noise must be keyed by `(row id, depth)` (counter-based, as H9's halting
coin already is: splitmix64 on `(id, l, seed)`). Otherwise RD fails. H9 itself stores the state with
round-to-nearest, so it is unaffected. A test confirms that id-keyed SR stays bitwise equal under both scans,
while position-keyed SR changes more than 20% of rows.

## 4. Prior art

Stream compaction with decoupled look-back is known (CUB DeviceSelect, Merrill–Garland). Batch-invariant,
row-deterministic kernels are a known requirement (no split-K; DREX). DREX also reports only about 7% from
compaction in weight-bound decode. In this model the guard captures that regime: weights are read per tile
whatever the row count, so the guard turns compaction off when it does not pay.

New here:
* the RD condition as necessary and sufficient for bitwise equality under compaction, with its binary32 testing
  caveat;
* the exact per-depth cost model with padding;
* the never-regress guard;
* the integration with THM-H3's halting law.

## 5. Limits

* `plan(q)` decides from the stop-depth law. When rows with similar depths share tiles (rows packed by length or
  document), whole tiles empty out, which the law does not predict. Measured on actual depths: never slower than
  fixed depth (worst ratio 1.0000 over 3 × 360 settings), but it misses up to 7.4% (correlated layout) or 4.2%
  (independent depths) of available savings. Calibrating on a real batch of depths fixes this (`plan(..., depths=...)` in production row order, per the docstring); the gain is below
  the 1.15× follow-up bar.

* All speedups come from the roofline model (THM-H3 constants), not from device measurements.
* The weight-bound decode regime (small `N`) gains little, as in the literature, and the guard handles it.
