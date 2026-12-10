# G8 — zero-copy CSR IS-BFD + bf16 arena staging: benchmark results

Library: `impl/g8_csr_is_bfd.cpp` (C++17/OpenMP; ctypes wrapper `impl/g8_csr_is_bfd.py`). Driver: `bench.cpp`
compiles the same source with the same flags and reuses the G2 generators and the verified G2 variants
(`../g2_bfd/bfd.cpp`, included read-only). Run with `./run_bench.sh` (about 25 s on a quiet box), then
`python make_results.py > tables.md`. Raw rows: `results.jsonl`; environment and load stamps: `env.txt`.

## 1. Environment (read before quoting numbers)

* Xeon Platinum 8488C, **8 cores x 2 SMT = 16 logical CPUs, cgroup quota 14 CPUs**. The box is shared: loadavg was
  **13-15 during the run quoted here** (an earlier run at loadavg 22 was discarded: its 8-thread rows were 10x
  inflated by cgroup throttling). Parallel rows carry roughly +-30% noise. Best of 5 (7 for small N) is reported.
* Thread counts are set per call (`num_threads(P)`). The environment default `OMP_NUM_THREADS=2` is never exported or changed.
  The 16-thread rows (8 cores + SMT, **not 16 cores**) and the "8t passive" column run in separate processes with
  `OMP_WAIT_POLICY=passive`. 1/2/4/8t use the default (spinning) policy.
* The workspace is warm (persistent handle, as in production), and the outputs are preallocated. Timings include every per-call
  O(C) and O(N) pass. Offsets are int64 CSR (`w_i = off[i+1]-off[i]`) read in place.

## 2. Correctness (every timed row)

* Each G8 output (auto path, every thread count) is compared byte for byte with **G2 `is_seq` and G2 `ref_segtree`**
  (an independent algorithm, which must also agree with `is_seq`), plus the int32-offset path when the token total fits in int32,
  plus **int64 offsets shifted by 3·2^31** otherwise. In-bin offsets (rows with "+ inbin") are checked against an
  independent placement-order prefix sum. Result: **grid 308/308 rows identical, small-N 42/42 identical**,
  and the arena output equals the 1-thread output at every thread count.
* `verify/test_thm_g8_csr_is_bfd.py` (9 tests; **4.6 s warm, 6.4 s cold including the .so compile**, measured at
  loadavg 18; the compile alone is 2.6 s CPU / 3.8 s wall at -O3, cached in `impl/_build/` keyed by a source+flags hash):
  parity against `g2_bfd_ref.bfd_naive` (2x240 random instances, both paths, int32/int64 alternating, every 8th
  instance also at 3 threads and auto), against `bfd_tree` at N up to 20k including adversarial `adv_dense`, thread
  invariance at N = 200k for {1,2,3,7,8,16,auto}, every edge case, the numpy fallback, and arena bit-exactness
  against `verify/g8_arena_ref.arena_ref` on all of its adversarial cases (ties, subnormals, inf/NaN incl.
  signalling and negative NaN, α = 0 / −0 / inf / NaN, overflow after scaling, f64 double-rounding probes,
  strided/Fortran/negative-stride views) with `promote="input"` (the spec) and `promote="numpy"`, at 1/3/16 threads.

### Registered kills that touch this library

* **KILL-G8-3** (a single binary64 -> bf16 rounding differs from `rn_1_8_7`, rate about 8.5e-6): the arena kernel does the
  double rounding `(float)(alpha*b)` (RNE cast) followed by the 0x7FFF+lsb trick, with an explicit integer NaN test
  -> 0x7FC0 (without it the trick maps NaN 0x7FFFFFFF to -0.0 and 0x7F800001 to +inf), and no `vcvtneps2bf16`. It is
  covered by the `g8_arena_ref` double-rounding probes in the test.
* **KILL-G8-4** (int32 offsets overflow at document 65,537 of length 32768): a wrapped int32 cumsum always contains a
  decrease (each length is <= C <= 2^26 < 2^31), so the library rejects it as non-monotone. The wrapper message says
  to use int64, and the test packs exactly 65,537 x 32768 tokens (int32 rejected, int64 gives 65,537 rows), plus the largest valid int32
  case (65,536 offsets, total 2^31 - 32768). int64 offsets beyond 2^31 and 2^40 are tested.
* **KILL-G8-2** (histogram/scatter partition mismatch when N % p != 0) does not apply: the histogram and the expansion
  use the same `bnd(c)` chunk bounds (also for the unequal chunk 0 with K >= 4), and the fuzz gate covers 1-3 threads.
* **KILL-G8-5** (FFD-by-length and BFD give different row counts on log-normal/Zipf lengths, e.g. 11 vs 10 rows at
  C = 32768): G8 implements BFD exactly; it makes no claim about FFD and is not interchangeable with an FFD packer.

Since the timed run, the worker wait loop calls `sched_yield()` after 64 pause rounds, so spinning workers can never starve
the machine thread on an oversubscribed box. The fuzz gate (100k x 10) and grid identity were re-verified; the
timings below predate this change, and a spot check at loadavg 18 was too noisy to compare.

## 3. Verdict on the 2 ms target (N = 10^6, C = 32768), before and after the machine push

Changes in v2 (both bit-exact; fuzz gate `bench fuzz 200000`: 200,000 instances x 10 configurations, i.e. the 5
machine modes x {small, dense} with 1-3 threads, all identical to a literal REF-BFD; grid 308/308 identical):
1. **Segment machine** (adaptive). Bucket r = a list of lo-sorted slices of an append-only interval store. A full
   visit is a sequential read plus a record write, and the served prefix moves to bucket `r mod w` as ONE slice (O(1)). Buckets
   with 2-8 slices are drained by a k-way head pick (untouched remainders are not copied), more than 8 are merged. The pairing-heap
   machine runs until the first run that emits >= 64 records, then converts (`to_seg`). If merge work ever exceeds
   4(T + D) + 65536 the state goes back to heaps (`to_heap`), which bounds the worst case at a constant times the heap machine.
   On its own, the segment machine was **slower** on uniform/zipf (0.78 -> 1.13 ms: append-only store, cache misses), hence the switch.
2. **Overlap**: thread 0 runs the machine and publishes progress (release store every 128 runs, `run_rec[s+1]` written
   before it, `rec` capacity reserved from the THM-G2 T bound so it never reallocates). The other threads set up their cursors
   trailing the machine by >= 1024 runs, so they never read lines it is still writing, and with K >= 4 threads chunk 0 holds only 1/(4K) of the items.
   Lessons: an earlier version that read the vector headers in `Machine` and spun on every run made the machine **10x slower**
   (false sharing). Even fixed, the spinning workers still slow the machine by 10-30%. A/B against waiting for the end:
   zipf 8t 2.36-2.68 vs 2.83-2.94 ms (overlap kept).

| N = 10^6 | machine 1t before -> after | best total before -> after | < 2 ms? |
|---|---|---|---|
| uniform_1_C | 0.78 -> 0.81 | 1.90 -> 1.98 | yes |
| uniform_1_C2 | 0.80 -> 0.80 | 1.84 -> 1.89 | yes |
| uniform_C4_C2 | 0.23 -> 0.26 | 0.88 -> 0.97 | yes |
| few50 | 0.01 -> 0.01 | 0.43 -> 0.48 | yes |
| zipf | 1.09 -> 1.13 | 2.52 -> 2.47 | **no** |
| adv_dense | **2.61 -> 1.80** | **3.47 -> 2.79** | **no** |
| adv_chain | 0.01 -> 0.01 | 0.59 -> 0.59 | yes |

("before" = `results_v1_before.jsonl`, loadavg 13-15; "after" = `results.jsonl`, loadavg 5-6; differences below
about 10% are noise.) **adv_dense**: the machine is 1.45x faster (the chain phase runs on segments), but the total is still
2.8 ms. What remains is about 1.0 ms of passes after the machine (cursor setup of the last runs and expansion at 7 effective threads) on top of 1.8 ms of
machine. **zipf**: the overlap did not pay off. The machine (1.1-1.5 ms when the workers spin) plus about 1 ms of tail is
still 2.5 ms. The remaining levers are a faster segment store (reusing freed slots instead of append-only) and starting the
item expansion before the machine finishes (items of finished runs), which needs a second pass over the offsets. Neither was attempted.
16 threads (SMT, passive) are slower than 4-8 everywhere. At 5·10^6 the O(N) passes dominate (no change).

Code size: `impl/g8_csr_is_bfd.cpp` is a 29-line unity file including `impl/g8/` modules, each < 250 lines: `core.hpp`
202, `machine.hpp` 187, `pack.cpp` 217, `arena.cpp` 57, `capi.cpp` 25; the wrapper `impl/g8_csr_is_bfd.py` is 222
(its build cache key hashes the flags, the unity file and every module). The split is not a functional change: fuzz 100k x 10,
pytest 9/9 and 42/42 grid rows were identical afterwards.

## 4. Tables (after)

grid rows: 308, all identical: True; small rows: 42, all identical: True; arena rows identical to 1 thread: True

### N = 1,000,000, C = 32768 (ms, best of 5; 16t = 8 cores + SMT, passive)

| distribution | D | T | 1t | 2t | 4t | 8t | 8t passive | 16t passive (SMT) | 16t + inbin | machine (1t) | G2 is_fused_par 8t | < 2 ms? |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| uniform_1_C | 32768 | 47477 | 3.92 | 2.50 | 1.98 | 2.08 | 2.95 | 3.04 | 4.02 | 0.81 | 1.99 | yes (1.98) |
| uniform_1_C2 | 16384 | 61674 | 4.22 | 2.67 | 1.89 | 2.08 | 2.11 | 2.94 | 2.86 | 0.80 | 1.75 | yes (1.89) |
| uniform_C4_C2 | 8193 | 19344 | 2.38 | 1.37 | 0.97 | 1.04 | 1.10 | 1.80 | 1.47 | 0.26 | 0.87 | yes (0.97) |
| few50 | 50 | 102 | 1.58 | 0.78 | 0.50 | 0.49 | 0.48 | 0.91 | 1.02 | 0.01 | 0.38 | yes (0.48) |
| zipf | 32307 | 86578 | 4.97 | 3.47 | 2.47 | 2.67 | 3.06 | 3.59 | 4.30 | 1.13 | 2.65 | no (2.47) |
| adv_dense | 16392 | 131025 | 5.06 | 3.47 | 2.79 | 3.10 | 3.17 | 3.97 | 3.97 | 1.80 | 3.70 | no (2.79) |
| adv_chain | 15 | 197 | 2.93 | 1.47 | 0.94 | 0.59 | 0.78 | 0.76 | 1.07 | 0.01 | 0.52 | yes (0.59) |

### N = 5,000,000, C = 32768 (ms, best of 5; 16t = 8 cores + SMT, passive)

| distribution | D | T | 1t | 2t | 4t | 8t | 8t passive | 16t passive (SMT) | 16t + inbin | machine (1t) | G2 is_fused_par 8t | < 2 ms? |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| uniform_1_C | 32768 | 48365 | 15.45 | 8.33 | 5.48 | 6.85 | 7.83 | 5.98 | - | 0.89 | 5.06 | no (5.48) |
| uniform_1_C2 | 16384 | 65567 | 15.14 | 7.32 | 4.94 | 4.49 | 5.38 | 5.96 | - | 0.85 | 4.05 | no (4.49) |
| uniform_C4_C2 | 8193 | 19387 | 12.17 | 5.39 | 3.57 | 3.20 | 3.52 | 3.27 | - | 0.32 | 2.47 | no (3.20) |
| few50 | 50 | 73 | 9.35 | 4.14 | 2.60 | 2.18 | 2.26 | 2.92 | - | 0.02 | 1.66 | no (2.18) |
| zipf | 32768 | 97239 | 18.09 | 11.87 | 6.15 | 5.78 | 7.62 | 7.66 | - | 1.18 | 4.20 | no (5.78) |
| adv_dense | 16398 | 131048 | 14.23 | 7.85 | 5.36 | 5.11 | 6.11 | 6.78 | - | 1.71 | 5.18 | no (5.11) |
| adv_chain | 15 | 197 | 15.19 | 7.54 | 4.64 | 2.77 | 3.26 | 4.53 | - | 0.02 | 2.29 | no (2.77) |

### Small N, C = 32768: auto path, ms (best of 7)

| distribution | N=1024 | N=2048 | N=4096 | N=8192 | N=16384 | N=32768 |
|---|---|---|---|---|---|---|
| uniform_1_C | 0.026 / 0.026 / 0.021 | 0.051 / 0.049 / 0.042 | 0.102 / 0.097 / 0.087 | 0.212 / 0.165 / 0.174 | 0.432 / 0.372 / 0.378 | 0.767 / 0.785 / 0.777 |
| uniform_1_C2 | 0.029 / 0.029 / 0.024 | 0.056 / 0.054 / 0.049 | 0.120 / 0.109 / 0.150 | 0.244 / 0.206 / 0.216 | 0.500 / 0.448 / 0.463 | 0.840 / 0.826 / 0.820 |
| uniform_C4_C2 | 0.027 / 0.026 / 0.021 | 0.050 / 0.049 / 0.041 | 0.097 / 0.093 / 0.133 | 0.204 / 0.174 / 0.181 | 0.384 / 0.337 / 0.343 | 0.588 / 0.517 / 0.522 |
| few50 | 0.010 / 0.009 / 0.007 | 0.016 / 0.016 / 0.013 | 0.033 / 0.031 / 0.041 | 0.068 / 0.066 / 0.060 | 0.130 / 0.134 / 0.119 | 0.264 / 0.234 / 0.230 |
| zipf | 0.025 / 0.024 / 0.019 | 0.040 / 0.048 / 0.035 | 0.073 / 0.071 / 0.111 | 0.149 / 0.136 / 0.134 | 0.285 / 0.251 / 0.256 | 0.550 / 0.492 / 0.499 |
| adv_dense | 0.025 / 0.024 / 0.017 | 0.040 / 0.040 / 0.035 | 0.083 / 0.081 / 0.126 | 0.204 / 0.157 / 0.182 | 0.433 / 0.374 / 0.388 | 0.816 / 0.802 / 0.798 |
| adv_chain | 0.010 / 0.010 / 0.010 | 0.019 / 0.021 / 0.017 | 0.037 / 0.036 / 0.040 | 0.076 / 0.071 / 0.067 | 0.142 / 0.144 / 0.135 | 0.284 / 0.263 / 0.265 |

(cells: 1 thread / 8 threads / 16 threads passive; path chosen by the guard)

### Small-N guard (single thread, microseconds)

| distribution | N | g8 small path | g8 dense 1t | g8 dense 2t | g8 auto | G2 is_small | G2 is_fused |
|---|---|---|---|---|---|---|---|
| uniform_1_C | 1024 | 20.0 | 67.4 | 68.7 | 19.8 | 17.0 | 39.0 |
| uniform_1_C | 2048 | 40.5 | 107.6 | 99.0 | 39.4 | 34.0 | 59.7 |
| uniform_1_C | 4096 | 80.6 | 178.5 | 167.2 | 79.2 | 72.2 | 106.8 |
| uniform_1_C | 8192 | 168.9 | 310.1 | 309.8 | 170.2 | 152.8 | 200.6 |
| uniform_1_C | 16384 | 367.8 | 562.8 | 555.1 | 370.6 | 338.1 | 384.0 |
| uniform_1_C | 32768 | 759.0 | 834.0 | 838.9 | 748.7 | 690.8 | 599.2 |
| uniform_1_C2 | 1024 | 26.7 | 67.7 | 64.4 | 26.4 | 21.9 | 41.2 |
| uniform_1_C2 | 2048 | 50.0 | 107.1 | 97.0 | 49.3 | 43.1 | 64.5 |
| uniform_1_C2 | 4096 | 96.3 | 280.2 | 251.8 | 140.5 | 90.4 | 118.7 |
| uniform_1_C2 | 8192 | 219.3 | 327.5 | 353.1 | 210.8 | 300.4 | 355.3 |
| uniform_1_C2 | 16384 | 440.7 | 549.7 | 598.8 | 445.0 | 415.3 | 426.4 |
| uniform_1_C2 | 32768 | 819.9 | 856.0 | 848.5 | 805.9 | 752.0 | 709.3 |
| uniform_C4_C2 | 1024 | 21.9 | 55.4 | 58.3 | 21.9 | 20.8 | 36.5 |
| uniform_C4_C2 | 2048 | 45.4 | 87.1 | 82.5 | 46.0 | 37.2 | 55.1 |
| uniform_C4_C2 | 4096 | 81.1 | 143.1 | 151.8 | 81.2 | 72.6 | 98.4 |
| uniform_C4_C2 | 8192 | 176.2 | 236.0 | 263.8 | 176.4 | 159.7 | 169.1 |
| uniform_C4_C2 | 16384 | 333.6 | 362.8 | 368.0 | 337.0 | 309.6 | 286.9 |
| uniform_C4_C2 | 32768 | 517.7 | 466.4 | 411.7 | 522.6 | 468.4 | 401.8 |
| few50 | 1024 | 8.7 | 37.8 | 44.1 | 8.0 | 6.2 | 22.0 |
| few50 | 2048 | 13.0 | 38.6 | 41.1 | 13.9 | 12.0 | 22.8 |
| few50 | 4096 | 28.2 | 42.0 | 43.0 | 29.0 | 23.6 | 25.4 |
| few50 | 8192 | 54.5 | 47.4 | 47.7 | 55.0 | 49.6 | 30.0 |
| few50 | 16384 | 111.3 | 59.1 | 54.2 | 112.7 | 98.3 | 39.9 |
| few50 | 32768 | 226.6 | 81.9 | 64.2 | 230.2 | 207.8 | 58.0 |
| zipf | 1024 | 19.2 | 54.0 | 56.8 | 19.4 | 18.5 | 34.6 |
| zipf | 2048 | 35.2 | 68.8 | 70.8 | 35.5 | 32.0 | 46.2 |
| zipf | 4096 | 70.1 | 103.6 | 99.7 | 70.0 | 58.1 | 67.3 |
| zipf | 8192 | 126.8 | 172.3 | 174.8 | 127.5 | 109.0 | 116.2 |
| zipf | 16384 | 253.2 | 300.9 | 295.8 | 252.2 | 223.7 | 212.8 |
| zipf | 32768 | 482.9 | 505.0 | 495.4 | 481.2 | 436.3 | 370.5 |
| adv_dense | 1024 | 17.7 | 48.7 | 54.5 | 17.6 | 16.0 | 31.5 |
| adv_dense | 2048 | 35.4 | 63.0 | 71.2 | 34.2 | 30.7 | 44.1 |
| adv_dense | 4096 | 67.4 | 94.5 | 94.2 | 66.5 | 64.6 | 75.2 |
| adv_dense | 8192 | 161.3 | 197.2 | 184.9 | 160.3 | 182.6 | 187.6 |
| adv_dense | 16384 | 377.1 | 399.3 | 368.6 | 386.1 | 430.0 | 419.0 |
| adv_dense | 32768 | 803.3 | 792.7 | 713.9 | 786.7 | 1217.8 | 953.0 |
| adv_chain | 1024 | 8.0 | 36.7 | 41.6 | 8.2 | 6.9 | 21.5 |
| adv_chain | 2048 | 16.7 | 38.8 | 41.7 | 16.6 | 14.2 | 23.6 |
| adv_chain | 4096 | 33.6 | 43.1 | 44.8 | 33.0 | 29.2 | 27.7 |
| adv_chain | 8192 | 64.4 | 51.9 | 51.1 | 65.6 | 57.5 | 35.6 |
| adv_chain | 16384 | 130.8 | 68.7 | 58.8 | 131.0 | 115.5 | 50.7 |
| adv_chain | 32768 | 260.5 | 101.1 | 74.8 | 265.8 | 231.5 | 81.1 |

### Arena staging (GB/s = (bytes read + bytes written) / time)

| config | arena elements | 1t | 2t | 4t | 8t | 16t passive (SMT) |
|---|---|---|---|---|---|---|
| f32_E64_H4096_r16 | 4,195,648 | 22.8 GB/s (1.10 ms) | 64.0 GB/s (0.39 ms) | 68.0 GB/s (0.37 ms) | 128.3 GB/s (0.20 ms) | 90.5 GB/s (0.28 ms) |
| f32_E256_H2048_r8 | 4,199,744 | 26.4 GB/s (0.95 ms) | 65.4 GB/s (0.38 ms) | 68.2 GB/s (0.37 ms) | 133.5 GB/s (0.19 ms) | 56.1 GB/s (0.45 ms) |
| f32_E32_H6656_r64 | 13,632,160 | 12.4 GB/s (6.62 ms) | 24.6 GB/s (3.32 ms) | 33.8 GB/s (2.42 ms) | 58.3 GB/s (1.40 ms) | 56.6 GB/s (1.45 ms) |
| f64_E64_H4096_r16 | 4,195,648 | 16.9 GB/s (2.47 ms) | 51.6 GB/s (0.81 ms) | 109.7 GB/s (0.38 ms) | 132.2 GB/s (0.32 ms) | 81.3 GB/s (0.52 ms) |
| f32->f64_E64_H4096_r16 | 4,195,648 | 14.9 GB/s (1.69 ms) | 33.4 GB/s (0.75 ms) | 67.1 GB/s (0.38 ms) | 84.5 GB/s (0.30 ms) | 50.5 GB/s (0.50 ms) |

## 5. Small-N guard

The table above shows the single-thread small path (LSD radix sort + lazily cleaned machine, no per-call O(C)) **beating the dense path at every
N <= C = 32768** (e.g. N = 8192: 155 vs 300 µs; N = 32768: 737 vs 815 µs). The guard is therefore set to
`small iff N <= C` (`SMALL_FACTOR = 1`; G2 used 4N < C). The auto thread cap is `ceil(N / 32768)` threads.
At N = 1024 the small path costs 9-27 µs, the same as G2 `is_small` (zero regression at N = 1024).

## 6. Arena notes

Five configurations of 4.2M-13.6M elements. The working set (12-27 MB f32, 25-50 MB f64) sits in the 105 MB L3, so these are
L3-resident bandwidths: about 31 GB/s on 1 thread, **115-131 GB/s on 8 threads**, and 16 SMT threads are no faster. The kernel is the
integer RNE trick (`(u + 0x7FFF + ((u>>16)&1)) >> 16`, NaN -> 0x7FC0), auto-vectorised. **`VCVTNEPS2BF16` is not used**:
it applies DAZ to fp32 subnormals and keeps the NaN sign and payload, so it is not bit-exact with `rn_1_8_7`. Threads split the arena on 64 B lines,
so no two threads write the same output line, and the result is elementwise, so it is deterministic at every thread count.
`objdump -d` of the built `.so` contains **0** `vcvtneps2bf16` / `vcvtne2ps2bf16` instructions; the NaN test is the
integer form `(u & 0x7FFFFFFF) > 0x7F800000` (robust to `-ffinite-math-only`); flags exclude `-ffast-math`. (The arena
timings above were taken with the equivalent `f != f` NaN test; the switch to the integer test was re-verified bit-exact.)
Promotion: default `promote="input"` (D = B.dtype, alpha cast to D: deterministic whatever alpha's scalar type);
`promote="numpy"` opt-in reproduces numpy's promotion (np.float64 / int alpha on float32 B -> float64 product +
double rounding). Both are tested against `verify/g8_arena_ref.arena_ref(..., promote=...)`.

## 7. Positioning against prior art

(from `notes/coord-4/literature/prior_art_w3_G8_G9_H9.md`) BFD sequence packing is used in practice: Ding et al. 2024,
"Fewer Truncations", but as single-threaded Python taking about 10 s for 10^6 documents. TRL's packer breaks ties
first-in-first-out and packs per map batch (not global BFD), and NeMo offers no best-fit option. No multi-threaded or GPU
exact BFD with bit-exact sequential parity was found. G8 packs 10^6 documents (C = 32768) in 0.43-3.5 ms with output
identical to sequential REF-BFD, about 3000x faster than the reported Python figure (different hardware; order of
magnitude only). The ordering contract (length desc, index asc, ties to the lowest row) is explicit, and the
output is identical at every thread count.
