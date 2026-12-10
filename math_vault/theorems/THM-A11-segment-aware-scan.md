# THM-A11 — Segment-aware chunking of the 1-semiseparable scan for packed short segments

Problem A11 (priority 1). Coordinator `math-swarm-1-semisep-divergences`.
Implementation: `impl/a11_segment_aware_scan.py` (93 lines) on top of `impl/a8_tiled_semisep_scan.py` (249 lines). A8
now accepts an arbitrary contiguous chunk list (`bounds=`). The default schedule is unchanged bit for bit when h0 is
given (checked against the pre-change module on all A8 test shapes and engines). With h0 = None the exact position-0
reset changes some low bits (hunt-w3 `a8_h0none_bits.py`). Verification: `verify/test_thm_a11_segment_aware_scan.py`
(21 tests, 1.0 s). Data: `benchmarks/a11_segment_scan/thm_a11_cost.json`. Mutation check:
`scratch/coord1/lead/w3_mutations.py` (A11 4/4, A8 3/3 caught).

**Revision (wave 3, after review).** Three corrections:
1. **Speed.** The first version's guard picked segment-aligned chunks for short-document packs on a MAC count alone (1.41× fewer MACs). Megatron #8852 / PR #8854 measured that schedule at **1.5× the time and 2× the forward peak** for 1024 documents of 64 tokens. The fused SSD kernel is latency/L2-bound per chunk, and the chunk count, with its states, grows 2–3.6×. The guard now also requires no extra chunks, so it never picks the segment schedule for speed on such packs. Segment alignment is a **bitwise batch-invariance feature** (`invariant=True`). Turning its MAC saving into time needs grouped programs (follow-up A12).
2. **Segment isolation** (hunt-w3 §1.3). The reset was multiplicative (0 × state), so a NaN, Inf or binary32 overflow in one segment leaked into every later segment. It is now a select, and a segment-opening chunk stores and reads no carry-in. Later segments equal their per-row runs bit for bit even next to poisoned segments (asserted).
3. **Retained states** (hunt-w3 §1.4, LIT-W3 §3.6). Boundary states are now kept only for continuation chunks: `Σ_s (⌈L_s/C⌉ − 1) < T/C` (0 for packs of segments ≤ C, instead of 3.5–8× the absolute count).

The record is in `kills/KILL-A9-A11-D8-wave3-corrections.md`.
**Wave-4 addendum.** hunt-w4 found that a NaN/Inf in `ȳ` or `C` of a *later* segment still reached the cotangents of
earlier segments through the K5 costate passing (`dl · L` with dl = 0) and K4 (`d · Ȳ` over all rows). Both are now
selects or contract only the carried-in prefix rows. The regression test is
`test_later_segment_poison_does_not_reach_earlier_programs` (THM-A12). With explicit bounds, impl/a8 also restarts prefix
sums per segment and restricts J-tile GEMMs to the meeting rows (THM-A12); A11 chunks hold one segment, so this changes
only bits, not values, and packed == per-row still holds.

## 0. Status

| claim | status |
|---|---|
| Segment-aligned chunks (a chunk opens at every segment start; segments split every C tokens) give exactly the per-row scan, forward and backward | proved (§2); vs independent per-row oracle `< 1e−11`, all 7 cotangents vs complex-step `< 1e−10`, 4 length sets × C ∈ {128, 16} |
| Packed == per-row **bitwise** in the (1,8,7)/binary32 engines for y and every per-token cotangent (x, dt, B, C), against a per-row run **with the same chunk rule** | verified (bf16x1, bf16x2; 3 length sets; independently by alg-w3 and hunt-w3). Against A8's default zero-padded per-row run, dt̄ differs in 2–7 words (ragged last tile reductions) |
| Segments isolated also for non-finite data (NaN / Inf / binary32 overflow in one segment) | asserted bitwise vs per-row runs, fp64 / bf16x1 / bf16x2 |
| Retained boundary states = continuation chunks only, `< T/C` | asserted |
| No cross-segment work: intra-chunk MACs `Σ len²` instead of `C²` per chunk | by construction; counted (§3) |
| Short segments (mean 36): 1.41–1.43× fewer MMA-granular MACs, but 3.3–3.6× the chunks | counted; **not a speedup** (Megatron measured 1.5× time for 1024×64); guard keeps absolute chunks |
| Wall-clock on accelerators | not measured here; Megatron PR #8854 (bf16): +2 % time for long-document packs, 1.08× for an RL bin, 1.5× for 1024×64 |

## 1. Setting

Packed batch (THM-I2): tokens of B documents concatenated, segment ids from `cu_seqlens`, the A8 scan with a state reset
at every segment start (`γ_t = 0` where `seg_t ≠ seg_{t−1}`). Absolute chunks `[kC, (k+1)C)` straddle segments; every
entry of `L∘(C B^T)` across a segment boundary is exactly 0 (`L_ij = 0` for `seg_i ≠ seg_j`) but is computed, and chunk
boundaries sit at document-dependent offsets.

## 2. Theorem (segment-aligned chunking)

Let `bounds` start a chunk at every non-empty segment start and split each segment `[a, b)` into `[a + kC, min(a + (k+1)C, b))`.
(i) The A8 forward/backward with these bounds equals the scan with any other contiguous chunking (THM-A2 Thm 3: the chunk
recurrences hold for every ragged partition) — hence equals the per-row scans. (ii) Every chunk lies inside one segment, so
its decay matrix has no masked entries, its carry-in is the previous chunk of the same segment or the zero state, and the
inter-chunk state passing never crosses a segment. (iii) A per-row run with the same rule produces the same chunk list for
that row (offset by its start), so each chunk performs the same IEEE operations on the same operands: packed == per-row
bit for bit for per-token outputs and cotangents. (iv) Isolation for non-finite data: decay × state products are
selects (`where(decay ≠ 0, decay·state, 0)`) in K2, K3 and K6, and an opener's carry-in is neither stored nor read, so
no operation of a later segment touches an earlier segment's values (absolute chunks still leak through masked GEMM
entries `0 × NaN` inside a straddling chunk; hunt-w3 §1.3). Reductions over tokens (`A_log`, `dt_bias`, `D` gradients) are summed in
a different order and are equal only to rounding.
**Initial-state convention (A8 change).** Without an initial state, position 0 is now treated as a reset (`a_0 := 0`,
`ā_0 := 0`). This is exact — with a zero initial state `∂L/∂a_0 = γ_0⟨Λ_0, H_{−1}⟩ = 0` — and it makes a row's first chunk
identical to that row's first chunk inside a pack (before the change, `a_0 = Δ_0 A` shifted the prefix sums and made dt
gradients differ at ~1e−8; precision and symbolic subagents' suggestion, now asserted by the bitwise test and a mutant).

## 3. Cost and guard

Per sequence pack, forward + backward MACs (THM-A8 §4 per chunk with `C → len`), the `C × C` tile terms charged at the
MMA row granularity `g = 16` (`len → ⌈len/16⌉·16`), the per-token `C N P` terms at the true length; H = 64, P = 64, G = 8,
N = 128:

| T | dense | RL-like (8–64 tokens, mean 36) | SFT lognormal (mean ~300–500) | uniform [1, 1024] |
|---|---|---|---|---|
| 1024 | 1.000 / ×1.00 / 7 | 0.708 / ×3.50 / 0 | 0.953 / ×1.25 / 6 | 0.969 / ×1.25 / 7 |
| 2048 | 1.000 / ×1.00 / 15 | 0.710 / ×3.31 / 0 | 0.984 / ×1.12 / 12 | 0.977 / ×1.19 / 14 |
| 4096 | 1.000 / ×1.00 / 31 | 0.699 / ×3.56 / 0 | 0.990 / ×1.16 / 29 | 0.979 / ×1.16 / 28 |
| 8192 | 1.000 / ×1.00 / 63 | 0.696 / ×3.59 / 0 | 0.978 / ×1.20 / 52 | 0.987 / ×1.11 / 57 |
| 16384 | 1.000 / ×1.00 / 127 | 0.703 / ×3.47 / 0 | 0.989 / ×1.12 / 112 | 0.981 / ×1.16 / 111 |
| 32768 | 1.000 / ×1.00 / 255 | 0.698 / ×3.60 / 0 | 0.983 / ×1.14 / 225 | 0.983 / ×1.14 / 223 |

(entries: segment/absolute MAC ratio / segment/absolute chunk ratio / retained states of the segment schedule; the
guard picks **absolute** in every cell). **Guard** (`plan`): segment-aligned chunks iff `invariant=True`, or they cost
≥ `PLAN_MARGIN = 5 %` fewer MMA-granular MACs **and** add ≤ 5 % chunks. A chunk boundary costs nine binary32 state
passes, 18 MiB at the production shape, against 52.5 KiB/token of activations (SYS-W3 A11.0). The chunk count with its
programs and states, not the MAC count, drives the measured time. A dense or single-segment batch runs the absolute
schedule bit for bit, so N = 1024 has zero regression. An empty pack returns `'empty'` (`scan_forward` raises).
**Where the speedup is** (SYS-W3 A11, LIT-W3 §3.5, both counted with modelled time): group segments ≤ C into
16/32-row-aligned slots of one C-row program with a host-computed block-diagonal tile predicate. Single-chunk segments
then need no K1/K2/K4/K5 work and no state traffic. Modelled time is 0.27–0.29 of the baseline for 8–64-token packs
(MACs 0.197, HBM 0.25), and a closed-form guard (`saved_boundaries ≥ 0.5·extra_programs`) shows no regression over 1,943
batches. Bitwise invariance then needs per-slot prefix-sum restarts and slot offsets ≡ 0 (mod 32) for A8's tiles (PROVED
necessary and sufficient, ALG-W3 A11.3; counterexamples at offset 16). This is follow-up A12.
**Prior art** (LIT-W3 §3): Megatron PR #8854 restarts chunks per sequence for bitwise packing invariance (numbers above;
not CUDA-graph capturable because of a host sync for the chunk layout); fla varlen uses per-segment chunks without
grouping; grouping short segments was not found.

## 4. Verification map

| claim | test |
|---|---|
| bounds properties | `test_segment_bounds_properties` |
| exactness vs per-row oracle, complex-step | `test_segment_aligned_scan_equals_per_row_oracle` (8) |
| bitwise packed == per-row | `test_segment_aligned_packed_is_bitwise_per_row` (6) |
| schedules agree | `test_absolute_and_segment_schedules_agree` |
| cost, guard (chunk count, invariance, Megatron shape), MMA granularity | `test_cost_table_and_guard`, `test_cost_charges_mma_row_granularity` |
| isolation for non-finite data, continuation-only states, empty pack | `test_segments_isolated_for_nonfinite_data_and_only_needed_states_kept` (3) |

## 5. Limitations

Cost is a count with an MMA-granularity charge, not a measurement. The guard's chunk condition is conservative: it
matches Megatron's measurements for a non-grouped implementation. Tiny segments still get one program each, with no
in-program grouping (A12). The numpy reference still computes K1/K2 local states for opener chunks; it only stops
storing and reading their carry-ins. Per-token outputs are bitwise per-row; token reductions (A_log, dt_bias, D) match
only to rounding.
