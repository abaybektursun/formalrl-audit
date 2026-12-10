# THM-A12 — Grouped short-segment scan programs (block-diagonal chunks over a slot-padded stream)

Problem A12 (priority 1). Coordinator `math-swarm-1-semisep-divergences`.
Implementation: `impl/a12_grouped_segment_scan.py` (148 lines) on top of `impl/a8_tiled_semisep_scan.py` (235 lines; the
planner moved to `impl/a8_plan.py` and is re-exported). Verification: `verify/test_thm_a12_grouped_segment_scan.py`
(24 tests, 1.6 s). Data: `benchmarks/a12_grouped_scan/thm_a12_cost.json`. Mutation check: `scratch/coord1/lead/w4_mutations.py`.
Inputs: THM-A11 (+ corrections), SYS-W3 A11 (grouped schedule, closed-form guard), ALG-W3 A11.3 (bitwise conditions),
sys-w4 (real-length MAC charge, guard sweep; `notes/coord1/SYS-W4.md`).

## 0. Status

| claim | status |
|---|---|
| Grouped programs (whole short segments packed next-fit into C-row programs, each piece in a 32-row-aligned slot, zero-token padding; long segments split from their own start) compute the packed scan exactly, forward and all 7 cotangents | proved (§2); vs per-row binary64 oracle `< 1e−11`, complex-step `< 1e−10`, 4 length sets × (C, slot) ∈ {(128, 32), (64, 32), (128, 16)} |
| Per-token outputs and cotangents (y, x, dt, B, C) bitwise equal to per-row runs with the same rule, (1,8,7)/binary32 engines | verified (bf16x1, bf16x2; 3 length sets incl. lengths 1, 15, 16, 17, 31, 32, 33, 63, 64, 96, 128, 129). hunt-w4 independently found 0 differing words, also against A8's default zero-padded per-row runs; A11-rule unpadded runs differ (ragged J tiles) |
| Segments isolated inside a program and across programs (NaN / Inf in x, B, C, dt or ȳ of one piece reach no other piece; backward included) | verified bitwise vs per-row runs (fp64, bf16x1); corrections in `kills/KILL-A8-A12-D9-wave4.md` |
| MACs = impl/a11's segment-aligned chunks (same diagonal blocks; pad-only sub-tiles skipped by the real-length table), 0.17–0.27× absolute chunks on short packs; no carried state | counted, asserted equal to a11 (rel 1e−12) |
| Programs: 2.3–4× fewer than impl/a11 on short packs (registry target > 1.15×); 1.0–2.0× absolute chunks on the production packs, guard bound ≤ 4× (accepted adversarial layouts reach 3.55–3.76×, hunt-w4) | counted (§3) |
| Guard: grouped only if programs ≤ 4·⌈T/C⌉ and ≥ 1 saved carried boundary per 4 extra programs; dense, long-segment and chunk-aligned packs keep the absolute schedule bit for bit | asserted on the production table; sys-w4's 7-model sweep (1,960 batches): worst modelled ratio 1.000 |
| SRAM ≤ 192 KiB per program | = A8's kernels (§4) |
| Accelerator time | not measured; modelled by sys-w4 (mean 0.65× of the baseline over its sweep, CONJECTURED) |

## 1. Schedule

Packed batch with lengths `L_b` (`cu_seqlens`), chunk `C = 128`, slot `S = 32` (lcm of A8's `BN_FWD = 32`, `BN_BWD = 16` and
the 16-wide MMA k-step).
1. **Padding.** Every segment is padded to `⌈L_b/S⌉·S` rows. The pad rows are *no-op tokens*: same segment id,
   `x = B = C = 0`, `dt = −10⁴` (so `Δ = max(0, dt_min)`). They contribute nothing to real rows: causality protects the
   forward, and since pad rows have `C = 0` and `ȳ = 0` they feed no costate backward.
2. **Programs.** A segment with padded length `> C` is split into C-row chunks from its own start, as in A11. Segments of
   padded length `≤ C` are packed next-fit in stream order into programs of `≤ C` rows. Each program is a contiguous range
   of whole pieces, and every piece starts at an offset `≡ 0 (mod S)` inside its program.
3. **Kernels.** These are A8's K1–K6 with explicit bounds. Two code paths are active only for explicit bounds, so the
   default uniform schedule is unchanged bit for bit (`scratch/coord1/lead/a8_bitwise_check.py`):
   (a) the double-single prefix sums **restart at every segment start inside a chunk**;
   (b) every J-tile GEMM is restricted to the rows `R = [j0, end of the segment run containing column j1 − 1)`, i.e. the
   block-diagonal and causal sub-tile skip. Together with the select resets (THM-A11), this keeps the masked cross-piece
   products `0 × x` out of every sum. Also `w_L` (K6 row cumsum) is a select.
4. **Port table** (`program_table`): per program, the start row and its pieces as (offset, real rows), at most `C/S = 4`
   entries, built on the host from `cu_seqlens`. A tile program skips every (16 × 16) sub-tile outside the pieces'
   diagonal blocks and every pad-only sub-tile. There is no data-dependent branch beyond this static-size table.

## 2. Theorem (exactness, bitwise per-row, isolation)

(i) *Exactness.* Every program is a contiguous chunk of the padded stream. A8's chunk recurrences hold for any contiguous
partition with segment resets (THM-A2 Thm 3, THM-A11 (i)). So the grouped run equals the scan of the padded stream. That
in turn equals the scan of the real tokens: pad rows come after their segment's real rows, carry no input (x = 0), have no
output weight (`C = 0`, `ȳ = 0`), and are followed by a reset. Cotangents of real tokens are gathered back. `dt_bias` is
summed over real tokens; `A_log` and `D` are reductions, equal only to rounding (pad rows contribute exact zeros).
(ii) *Bitwise per-row.* Fix a piece at offset `o ≡ 0 (mod 32)` in its program, and compare with the per-row run of the
same segment under the same rule (padded to a multiple of 32, one chunk). With (a), the piece's prefix sums are computed
from its own start, so `L`, `d` and `le` on the piece are the same floats. The piece occupies whole J tiles (offset and
padded length are multiples of 32 and 16), so every J tile meeting the piece has the same columns. By (b), every GEMM
on those tiles runs over exactly the piece's rows, with the same k-range and k-order as the per-row run. The K6 row
reductions (`w_Lx`, the flipped cumsum of `w_H`, `V`) see only exact zeros from other pieces (`le = 0` and `d = 0` across
resets, selects). The row prescale of the 2-slice engine is per row. Hence each output element is the same sequence of
IEEE operations on the same operands. This relies on row-independent GEMM results for the row-restricted calls; it was
verified with numpy/OpenBLAS, and on hardware it holds for a fixed MMA tiling. ∎
(iii) *Isolation.* By (b), no product of the program combines operands of two pieces. The remaining cross-piece couplings
are the carry terms, which are selects. So a non-finite value in one piece cannot reach another piece (asserted).
Absolute chunks still leak through masked GEMM entries (THM-A11).

## 3. Cost and guard (one MAC model for all schedules: tile terms at real rows rounded to 16; state terms only where a state is carried; H = 64, P = 64, G = 8, N = 128, C = 128)

| T | pack | schedule | MACs grouped / absolute (= a11 / absolute) | programs grouped / absolute / a11 | carried boundaries absolute → grouped |
|---|---|---|---|---|---|
| 1024 | RL 8–64 | grouped | 0.271 | 13 / 8 / 30 | 7 → 0 |
| 1024 | tiny 1–31 | grouped | 0.190 | 16 / 8 / 63 | 7 → 0 |
| 1024 | all 16 | absolute | 0.125 | 16 / 8 / 64 | 0 → 0 |
| 1024 | dense, 4 × 256 | absolute | 1.000 | 8 / 8 / 8 | unchanged |
| 4096 | RL 8–64 | grouped | 0.259 | 47 / 32 / 113 | 31 → 0 |
| 8192 | RL 8–64 | grouped | 0.261 | 95 / 64 / 225 | 62 → 0 |
| 8192 | tiny 1–31 | grouped | 0.183 | 129 / 64 / 513 | 58 → 0 |
| 8192 | SFT lognormal | grouped | 0.913 | 71 / 64 / 71 | 63 → 56 |
| 16384 | RL 8–64 | grouped | 0.263 | 197 / 128 / 474 | 121 → 0 |
| 32768 | RL 8–64 | grouped | 0.263 | 382 / 256 / 909 | 243 → 0 |
| 32768 | tiny 1–31 | grouped | 0.175 | 509 / 256 / 2035 | 238 → 0 |
| 32768 | all 16 | absolute (grouped on `invariant=True`) | 0.125 | 512 / 256 / 2048 | 0 → 0 |
| 32768 | dense, 4 × 8192 | absolute | 1.000 | 256 / 256 / 256 | unchanged |

(The full table, N = 1024..32768 × 6 packs, is in the JSON.) Against impl/a11 the grouped schedule has **equal MACs**
(the same diagonal blocks; sys-w4 PROVED this by tile enumeration) and **2.3–4× fewer programs**. Against absolute
chunks it has 4–8× fewer tile MACs on short packs, removes every carried state boundary (9 binary32 state passes, 18 MiB
each at this shape; SYS-W3 A11.0), and costs 1.0–2.0× the programs on the production packs (the guard admits up to 4×; [33, 1] × 960 reaches 3.76×). Most of that extra is pad rows: next-fit packing of
32-aligned slots.
**Guard** (`plan`, sys-w4): grouped iff more than one segment, `P12 ≤ 4⌈T/C⌉` (a static grid bound), saved carried
boundaries `≥ 0.25 (P12 − ⌈T/C⌉)`, and the schedule changes something (a saved boundary or ≥ 5 % MACs). Over 1,960
batches and 7 hardware models (program cost 0.5–8 µs, with and without overlap, MAC-only) its worst modelled ratio to the
baseline was 1.000 (κ = 0.0625 regressed, so 0.25 leaves a 4× margin; CONJECTURED time). Consequences:
* dense, long-segment and chunk-aligned packs, e.g. 16-token segments filling 128-row chunks exactly (absolute chunks
  then carry no state), keep the absolute schedule bit for bit;
* `invariant=True` always returns grouped (bitwise per-row), with 4× fewer programs than A11 even on all-16 packs.

**Guard semantics and residual risk** (sys-w4 follow-up). `saved` counts boundaries against an absolute kernel that,
like impl/a8, keeps no state at boundaries falling on segment starts (the elided path). Against that path the guard never
regresses under the 6 time models over 1,960 batches; the worst is 1.0000075, the 12 B/piece table read. Under the
MAC-only model one stress batch (N = 1024, 5 segments, P12 = 11 vs Q = 8, one boundary saved) is 3.4 % worse, from the
extra tail tiles of long segments split from their own start, which the full-square MAC convention here does not see.
The optional O(#pieces) fix is to also require causal MACs(A12) ≤ causal MACs(elided absolute); sys-w4 measured worst
1.0000/1.0010. It is not applied. Against Mamba-2-style kernels that carry state at every boundary, grouping gains more
(all-16: 0.24× modelled), and the guard is conservative there.
**Port note.** A program whose only piece has more than 112 real rows should use 64-row tiles. With 16-row tiles it costs
1.12× the MMA time; the results are bitwise unaffected, since rows are independent.

## 4. SRAM

A grouped program is an A8 program of ≤ C rows: K1–K6 buffers as in THM-A8 §3, plus 176 B of table. The table holds
the start and piece count (8 B), per piece the offset, real rows and token start (32 B for ≤ 4 pieces), a per-row slot id
(128 B) and a 36-bit tile mask (8 B). K3 is 170,160 B (166.2 KiB) and K6 190,640 B (186.2 KiB), against the
196,608 B limit (bf16x2 worst case, sys-w4 SYS-W4 §A12.4). The row-restricted GEMMs use sub-blocks of the same buffers.

## 5. Verification map

| claim | test |
|---|---|
| layout (alignment, ≤ C rows, whole pieces, token order, table) | `test_layout_properties` |
| exactness, all cotangents | `test_grouped_scan_equals_per_row_oracle` (12) |
| bitwise packed == per-row | `test_grouped_packed_is_bitwise_per_row` (6) |
| isolation inside a program; later-segment poison (C, ȳ) | `test_segments_isolated_inside_a_program` (2), `test_later_segment_poison_does_not_reach_earlier_programs` (2) |
| cost = a11 MACs, programs, guard, empty pack | `test_cost_table_and_guard` |

## 6. Limitations

* Slot padding adds 37–99 % rows to the materialised stream (x, B, C, dt, y gathered into the padded layout; hunt-w4
  `a12_padbytes.py`). These bytes are not in the guard. No guard-accepted layout flipped under SYS-W3's byte constants
  (CONJECTURED model), but a port should fold the gather into the producing kernel (cf. I5).

* Bitwise equality also needs fixed-order reductions. The K6 ā tile sum `np.sum(np.where(…), −1)` reduces a contiguous
  array, because `np.where` returns C-contiguous output, so its order is stable here. Under a sequential-order engine model
  alg-w4 found 63 dt mismatches when that reduction ran over a non-contiguous view. A port must fix the reduction order
  per tile (ALG-W4 A12.2, necessary condition 5).

The numpy reference computes full tiles inside the row range and counts the pad-only sub-tile skip only in `cost`.
Bitwise per-row needs slot 32; `slot=16` packs tighter and is exact, but matches per-row runs only to rounding (it is not
used by `plan`). Next-fit packing is not optimal (first-fit decreasing would reorder segments and break stream order). The
time claims are sys-w4's model, not measurements.
