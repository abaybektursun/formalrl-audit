# THM-G8 — Zero-Copy CSR Sequence Packing with Bit-Exact Parallel Best-Fit-Decreasing, and a Bit-Exact Coalesced (1,8,7) Arena Stager

**Problem:** G8 (Track G, priority 0). **Coordinator:** math-swarm-4-combinatorial-unification.
**Sources:**
* `benchmarks/g8_csr_bfd/RESULTS.md` (g8-cpp);
* `notes/coord-4/g8_arena_rounding.md` and `verify/g8_arena_ref.py` (g8-arena-ref);
* `notes/coord-4/audit_wave4.md` (w3-hunter);
* `notes/coord-4/literature/prior_art_w3_G8_G9_H9.md`;
* algorithm and proofs: `theorems/THM-G2-interval-sweep-bfd.md`.

**Drop-in:** a C++17/OpenMP shared library built on first use (cached by a hash of sources and flags) into `impl/_build/`.
Every module is under 250 lines:

| file | lines |
|---|---|
| `impl/g8/core.hpp` | 202 |
| `impl/g8/machine.hpp` | 187 |
| `impl/g8/pack.cpp` | 217 |
| `impl/g8/arena.cpp` | 57 |
| `impl/g8/capi.cpp` | 25 |
| `impl/g8_csr_is_bfd.cpp` (unity build) | 29 |
| `impl/g8_csr_is_bfd.py` (ctypes wrapper; falls back to `impl/g2_interval_sweep_bfd.py` without a compiler) | 222 |

**Test:** `verify/test_thm_g8_csr_is_bfd.py`, 9 tests in 1.4–4.6 s warm and about 6.4 s cold with the compile.

## 0. What it does

**Packing.** `pack(offsets, C, threads)` reads `offsets[0..N]` (int32 or int64 numpy, zero-copy) with document
lengths `w_i = offsets[i+1] − offsets[i]`. It returns each document's row (bin) and the row count, **identical bit
for bit to sequential REF-BFD** (weight descending, index ascending; best fit = smallest residual ≥ w, ties to the
lowest row) for **every thread count**. It can also return each document's token offset inside its row.

Edge cases (defined, tested):

| case | behaviour |
|---|---|
| empty document (`w = 0`) | row −1, packing unaffected (claim G8-1 survived 3,000 hypothesis cases) |
| `w > C` | error, or row −2 with `oversize="mark"` |
| non-monotone offsets | error, nothing written |
| N = 0 | 0 rows |
| int64 offsets beyond 2^31 | supported |
| int32 offsets | a wrapped int32 cumsum is detected (it always decreases somewhere) and rejected with a "use int64" error (kill G8-4); the largest valid int32 total, 2^31 − 32768, still packs |

**Arena staging.** `stage(Bs, alphas, promote="input")` writes `rn_1_8_7(α_k·B_k)` as 16-bit words into one
64-byte-aligned arena: int64 offsets with `K+1` entries, segments padded to 32 elements with `0x0000`, row-major
flattening. It is multithreaded and **bit-identical to `verify/float_formats.rn_1_8_7(alpha*B)`**:
* α is cast to B's dtype and the product is formed in that dtype;
* float64 inputs round through fp32 first (the reference double-rounds; this changes 2^-17 of each binade, and a
  single-rounding implementation mismatches: kill G8-3, and GCC's `(__bf16)double` got 34,677 adversarial elements
  wrong);
* round-half-to-even on the low 16 bits by an explicit integer bit trick;
* every NaN becomes `0x7FC0`; overflow goes to inf; −0 and subnormals are preserved.

The hardware `vcvtneps2bf16` (`-march=native` AVX-512 bf16) is **not** used: it flushes subnormals and keeps NaN
payloads (952 mismatches); `objdump` confirms zero such instructions. `promote="numpy"` reproduces numpy's
promotion as an opt-in.

## 1. Correctness argument

Packing is THM-G2's IS-BFD, re-implemented:
1. a parallel stable counting sort over CSR lengths, histogram and scatter using the **same** static split per
   thread (claim G8-2 survived 1,500 cases up to 70 threads; mixing two splitting schemes breaks it);
2. the sequential `N`-independent interval state machine, in two interchangeable exact variants: a pairing heap
   per residual bucket, and lo-sorted slices per bucket in which a fully served prefix moves as one slice, chosen
   per run by record count with a work-budget fallback;
3. a dependence-free parallel expansion.

Both state-machine variants produce identical records; the fuzz gate checks 200k instances × 10 configurations
against a literal REF-BFD. The arena kernel follows the exact semantics of `verify/g8_arena_ref.py`, checked on 236k
adversarial elements, all scalar cases, both promotion modes, and 1, 3 and 16 threads.

## 2. Performance (`N = 10^6`, `C = 32768`; best thread count 4–8; shared Xeon 8488C, 8 cores × 2 SMT, 14-CPU quota)

| distribution | state machine, 1 thread (ms) | best total (ms) | < 2 ms target |
|---|---|---|---|
| uniform 1..C | 0.81 | 1.98 | yes |
| uniform 1..C/2 | 0.80 | 1.89 | yes |
| uniform C/4..C/2 | 0.26 | 0.97 | yes |
| few50 | 0.01 | 0.48 | yes |
| adv_chain | 0.01 | 0.59 | yes |
| zipf | 1.13 | 2.47 | **no** |
| adv_dense (T = 131k records) | 1.80 (was 2.61) | 2.79 (was 3.47) | **no** |

* **The `< 2 ms on 16 threads` target is met on 5 of 7 distributions.** 16 threads (SMT, passive wait) never beat 8 on
  the shared box. On zipf and adv_dense the sequential machine plus the remaining expansion keeps the total above
  2 ms. Overlapping the machine with expansion gained 0.3–0.5 ms, not enough.
* At `N = 5·10^6` only parallel rows reach 2–6 ms.
* Reading CSR offsets directly costs nothing measurable compared with G2's `is_fused_par`.
* Small-N guard: the sort-based path wins for every `N ≤ C`. At `N = 1024` it takes 9–27 µs, the same as G2's
  `is_small`, so there is no regression.
* Arena: about 31 GB/s single-threaded and 115–131 GB/s on 8 threads (L3-resident sizes).

The environment default `OMP_NUM_THREADS=2` was overridden only inside the benchmark driver.

## 3. Prior art and kills

BFD sequence packing exists (Ding et al. 2024, "Fewer Truncations") as single-threaded Python (about 10 s per 10^6
documents). TRL breaks ties first-in-first-out and packs per map batch, and NeMo has no best-fit option. No
multi-threaded or GPU exact BFD with bit-exact sequential parity was found.

Kills:
* G8-3: single rounding does not match the double-rounding reference;
* G8-4: int32 offsets overflow;
* G8-5: FFD and BFD row counts differ on sequence-length distributions (11 against 10 rows), so packing with
  "FFD-by-length" is not interchangeable with BFD.

## 4. Not done

* The 2 ms target on zipf and adv_dense. Untried levers: slot reuse in the slice store, and expanding finished runs
  before the machine ends. This connects to G4 (heap-free machine).
* Arena bandwidth was not re-timed after the final NaN-test change (bit-exactness was re-checked).
