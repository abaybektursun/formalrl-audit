# THM-C7 — Small-bucket register paths and a single-read fused recompute/X̄ stream for the frozen E2M1 adjoint

**Problem:** C7 (follow-up of THM-C5 / THM-C1-F2). **Worker:** `math-swarm-2-minimax-bilinear` (C7 sub-worker).
**Drop-in:** `impl/c7_small_bucket_e2m1_adjoint.cpp` (247 lines, C++17/OpenMP/AVX-512; it `#include`s the shipped C5
source for the identical `LUT` / `scale_f32` / `vrn187`) + `impl/c7_small_bucket_e2m1_adjoint.py` (249 lines: ctypes
wrapper, cached build `impl/_build/libc7.so`, calibrated guarded dispatch; it falls back to C5 when AVX-512 is absent).
**Gate 2:** `verify/test_thm_c7_small_bucket_e2m1_adjoint.py` (31 tests; 10.5 s including both compiles from scratch, 1.9 s
with cached builds). **Data:** `benchmarks/c7_adjoint/run_bench.py` writes `results.json` (raw timings, fits, exact C7 dispatch ranges,
3 × 144-row N-tables, traffic table, dispatch check, direct N = 1024 step loops). No shipped C1/C2/C5 file is modified.

| claim | status |
|---|---|
| Bit identity of all three C7 kernels with C5 (adjoint) / C2 (forward) / C1 epilogue order, any tile, thread count or chunking | **PROVEN** (Thm 1) + tested (`array_equal`) |
| W read once per backward in the recompute regime (C5 baseline: twice), given L2 ≥ 208·d_p B | **PROVEN** in the set-associative cache model (Thm 2) |
| Guarded dispatch is never slower than C5 when fit error ≤ e; regret ≤ R(e)² | **PROVEN** (Thm 3 = THM-C5 Thm 2, made pointwise) |
| Adjoint ≥ 1.3× for N_r ≤ 16 | **MET (MEASURED)**: 1.52–5.86× at every N_r ≤ 16, d ∈ {2880, 4096} |
| Training step ≥ 1.15× at N = 1024 | **MET for E = 128/K = 2 and E = 256/K ≤ 4** (uniform-bucket model 1.27–2.34×; direct loops at E = 256/K = 2: 2.07–2.16×). **MISSED (kill C7-K1)** for E ≤ 64 with uniform buckets (N_r ≥ 32, C7 guarded off: 1.00×) and at d = 4096, E = 128/K = 4 (direct loop 1.08×), see §7 |

## 1. Operators and fixed orders (unchanged from THM-C5 / THM-C2)

Storage: nibble codes plus the top 16 bits of each (1,8,7) block scale (5 bits/weight), `Ŵ[j,k] = s[j,⌊k/16⌋]·c[j,k]`.

* adjoint (C5): `X̄[i,k] = fma(c[M−1,k], p[M−1], … fma(c[0,k], p[0], init))`, `p[j] = rn187(fl32(Z̄[i,j]·s[j,⌊k/16⌋]))`, j ascending;
* forward (C2): `Z[i,m]`: `z = +0; for b: p = +0; for j < 16: p = fma(c[m,16b+j], x[i,16b+j], p); z = fma(s[m,b], p, z)`;
* C1 gate/up bucket backward with recompute (THM-C1, SiLU, engine binary32): `Z = X·GUᵀ + gu`, `v = βz_g`,
  `e = exp(−|v|)`, `σ = (v ≥ 0 ? 1 : e)/(1 + e)`, `f = z_gσ`, `φ' = σ(1 + v(1 − σ))`, `H = f·z_u`,
  `Z̄_G = (hb·φ')·z_u`, `Z̄_U = hb·f`, `X̄ = Z̄·GU`, with `hb = w ⊙ (Ȳ·D)` (the K3 product; D is read once, before).

## 2. Kernels and tile budgets (`BLOCK_M = 16` rows, `BLOCK_N = 256` features, `BLOCK_K = 128` reduction rows)

**(i) Register adjoint for N_r = n ≤ 16** (`strip<NR, BB>`, all 16 NR instantiated). Vectorise over *output features*
(16 lanes = one scale block), not samples, so the work scales with n instead of 16⌈n/16⌉. A pass covers BB = largest power of
two with n·BB ≤ 16 blocks and holds n·BB accumulators. P lanes `l = i·BB + b` hold `rn187(z[i]·s[b])`, so one rounding
vector serves n·BB FMAs.
```
parallel for column tile t (16 blocks):                      # threads own disjoint X̄ columns: no reduction
  for k0 = 0, 128, ... (ascending):                          # acc carried through X̄ in memory (exact)
    for each BB-block pass b0 (power-of-two remainder passes for the tail):
      P[jj][l] = rn187(perm(z_jj)[l] * perm(s_jj,b0..)[l])   # staged K tile of P: 8 KiB, L1, no store forwarding
      acc[i][b] = load X̄ (lanes permuted) or 0
      for j in [k0, k0+128):  w_b = vpermps(LUT, srlv(bcast64(codes[j, b0+b]), SHV))   # 2 uops / 16 weights
                              acc[i][b] = fma(w_b, bcast(P[j][i·BB+b]), acc[i][b])        # n·BB FMAs
                              (first pass of the tile: prefetch the 2 code lines of row j+32)
      store acc (lanes un-permuted)
```
The decoded weights never go to memory: there is no 64 KiB staged tile, only the 8 KiB P tile. Per 16 weights the
µops are 2 (decode) + n (FMA) + 6/BB (P: 1 mul + 4-µop rounding + ≤ 2 permutes). For C5 the count is ≈ 3 decode + 1 store +
6 + 16 FMA, whatever n is. Tile working set `TILE_ADJ` = 128·(128 + 32 + 64 + 64) + 16·256·4 = **52 KiB**.

**(ii) Transposed forward for n ≤ 16** (`fwd16<NR>`, lanes = 16 weight rows). The 16 × 64 B code lines of 16 rows go
through an in-register 16 × 16 dword transpose (64 shuffles per 2048 weights). Column j of block b over the 16 rows is then
one shift plus one `vpermps`. Per (row, sample) the C2 chain runs unchanged, with BF ∈ {1, 2, 4, 8} blocks in flight
(BF·n ≥ 8 independent chains). Scales are staged per 8-block line (16 × 8 floats). `TILE_FWD` = **18 KiB**.

**(iii) Single-read fused backward** (`c7_fused_backward`), with packed gate|up rows in the C1 panel order
(`panel_perm` = THM-C1 `_pack_perm`, 64 gate + 64 up rows per panel):
```
for panel p (128 packed rows, ascending):        # the panel's codes stay L2-resident between their two uses
  omp for (chunk of 16 samples, 16-row group):  Z[:, panel] = fwd16(...)              # recompute (C2 order)
  omp for samples:  Z += bias; (Z̄_G, Z̄_U, H) = SiLU epilogue(Z, hb)  -> Z̄ panel in the C5 [j][16] layout
  omp for (chunk, column tile):  X̄ += strip(...) over rows [128p, 128p+128)            # adjoint, same rows
```
Any n works: samples are processed in chunks of 16, and only the first chunk misses in L2. The L2 working set is one
code+scale panel (80·d_p B) plus the X and X̄ chunks (2·64·d_p B) = **208·d_p B** (832 KiB at d = 4096, 1.35 MiB at
d = 6656, all ≤ 2 MiB; the test asserts ≤ 1.5 MiB).

None of the weight loops branches on data. The only branches are on shape: the prefetch flag, the tail recursion and the
`r < mr` row mask. The epilogue's SiLU select is an operand blend. All accumulators are binary32. The dispatch constants
(CAL, γ, C7_MAX_ROWS) are copy-paste constants (§5).

## 3. Theorem 1 — bit identity (PROVEN; tested with `array_equal`)

*Statement.* `small_adjoint` equals `c5.adjoint` (SIMD and scalar). `small_forward` equals `c2_fused_forward`. The fused
stream's `Z` equals `c2_fused_forward + bias`, its `(Z̄, H)` equal `silu_epilogue(Z)`, and its `X̄` equals
`c5.adjoint(Z̄)` on the panel-ordered storage. This holds bit for bit for every shape, tiling, chunking and thread count.

*Lemma 1.1 (rounding).* `rn187_4(u) = ((u + 0x7FFF) + [bit16(u)]) & 0xFFFF0000` equals C5's
`(u + 0x7FFF + ((u ≫ 16) & 1)) & 0xFFFF0000` as an integer function mod 2³². The two expressions add the same three
integers, and addition mod 2³² is associative.

*Lemma 1.2 (permuted-lane decode).* `set1_epi64(q)` puts the 8 code bytes `q` in every qword, so dword lane l holds dword
`l & 1` of `q`, which is nibbles `8(l&1) … 8(l&1)+7`. Shifting right by `SHV[l] = 4⌊l/2⌋` leaves nibble
`c(l) = 8(l&1) + ⌊l/2⌋` in bits [3:0]. `vpermps` reads only bits [3:0], so lane l receives `LUT[code(c(l))]` exactly.
`c` is a bijection on {0..15}, and `COF = c` and `CINV = c⁻¹` are applied at the accumulator load and store. Every other
operation (mul, rounding, FMA, broadcast) is lane-wise, so feature k is computed in lane `c⁻¹(k)` with the same operands.

*Lemma 1.3 (transpose).* `tr16` composes `unpack{lo,hi}_epi32`, `unpack{lo,hi}_epi64` and `shuffle_i32x4` with immediates
`0x88/0xDD`. Each of these copies dwords, so the composition is a dword permutation. Tracing the four stages gives output
register `s` = dword column `CT(s)` (bits 0 and 1 of s swapped) across rows 0..15. Dword column `2b + h` of a row's 64 B line
holds nibbles `8h … 8h+7` of block b, so shifting by `4(j & 7)` and applying `vpermps` yields code value `c[m, 16b + j]` in
lane m. Masked loads zero only blocks `≥ nb` and rows `≥ mr`. Those blocks are never processed (`nbl`) and those rows are
never stored.

*Proof of the theorem.* (Adjoint) For output (k, i): `p = rn187(fl32(z·s))`, where the IEEE multiply is the same in any
lane and the rounding uses Lemma 1.1. `fma(w, p, acc) = fma(p, w, acc)` because a fused multiply-add rounds the exact
`w·p + acc` once. Rows j are visited in ascending order inside each K tile, and K tiles are visited in ascending order with
`acc` carried through memory exactly (the P tile too is an exact store and load). Different rows i never interact, so
16-row chunking is exact. Each thread owns a disjoint set of column tiles, so the result does not depend on the thread
count. (Forward) Lane = row m; per sample the chain `p = fma(c, x, p)` runs j = 0..15 from +0, then `z = fma(s, p, z)` runs
with b ascending (BF groups and their power-of-two tails keep that order), using Lemma 1.3. (Fused) The forward is the
previous case, followed by one binary32 add of the bias as in THM-C1. The epilogue is one scalar function, also exported as
`c7_silu_epilogue`. Panels are visited in ascending order and rows inside a panel in ascending order, so the adjoint visits
j = 0..2M−1 in ascending order, which is C5's order on the same storage. ∎

Tested: non-divisible shapes (d % 16 ≠ 0, nb % 16 ≠ 0, M % 128 ≠ 0, partial last panel), N_r ∈ {1, 15, 16, 17, 33}, all
16 NR templates with block tails, 25 hypothesis shapes, thread counts 1/2/3, zero/subnormal/κ = 10⁸ cotangents, scales
2^±60, expert-bank strided / Fortran-order / int32 weight words (the kill C5-K1 class). Also: the binary64 oracle
(THM-C2 II.3a and II.2a componentwise bounds, plus C5's fp64 path `< 10⁻¹¹` for (1,8,7) Z̄), and (1,8,7) parity at
H = 2880, N_r = 16 (relative L2 error equal to C5's, `< 3·10⁻³`, and below the materialised path).

## 4. Theorem 2 — weight traffic (PROVEN in the cache model; table from `results.json` `traffic`)

*Statement.* Let `B_W = 2M·d·5/8` bytes be the frozen GU matrix of one active expert. Per training step, the DRAM bytes of
W are: lean saved state (no recompute), `2·B_W` for both C5 and C7. Recompute regime (THM-C1 bucket-subset checkpointing),
`3·B_W` for C5 (forward, recompute, adjoint) and `2·B_W` for C7 (forward, fused backward), provided
`L2 ≥ 208·d_p B` with ≥ 16 ways. That is a **33.3 % cut** of W bytes, at every N.

*Proof.* Between the forward and adjoint uses of panel p, the fused loop touches only: panel p (a contiguous byte range of
`64·d_p` code bytes plus a contiguous `8·d_p` range of scales), the X chunk (`64·d_p` B, contiguous), the X̄ chunk
(`64·d_p` B, contiguous), and the Z/Z̄ panel buffers (≤ 16 KiB). With 2 MiB pages (THP; NumPy madvises large arrays), a
contiguous range of S bytes occupies at most `⌈S/(64·n_sets)⌉` ways of every set of a physically-indexed cache with `n_sets`
sets of 64 B lines. At d = 4096 on the 2 MiB, 16-way L2 (2048 sets) the ranges need 2 + 1 + 2 + 2 + 1 + 1 = 9 ≤ 16 ways
(d = 6656: 13 ≤ 16). Hence no line of panel p is evicted under LRU/PLRU, the adjoint pass reads panel p from L2, and each
weight crosses the DRAM interface once per backward. ∎ *With 4 KiB pages* the set index depends on the page colour (32
colours). Under random colouring the ways used per colour are Poisson with mean 208·d_p/(4096·32): 4.6 / 6.5 / 10.6 at
d = 2880 / 4096 / 6656. The probability that some colour exceeds 16 ways is ≈ 0 / 1.4 % / ≈ 1 per panel, and an overflow
evicts only the excess pages of that colour. So the single-read guarantee is deterministic with huge pages, holds for
≥ 98.6 % of panels at d ≤ 4096 with 4 KiB pages, and at d = 6656 requires huge pages. There the X and X̄ chunks
dominate, so halving the panel still leaves a mean of 8.7 ways per colour.

| d | E (active) | W per read | lean step (C5 = C7) | recompute step C5 | recompute step C7 |
|---|---|---|---|---|---|
| 2880 | 32 | 10.4 MB | 0.66 GB | 1.00 GB | **0.66 GB** |
| 2880 | 256 | 10.4 MB | 5.31 GB | 7.96 GB | **5.31 GB** |
| 4096 | 32 | 21.0 MB | 1.34 GB | 2.01 GB | **1.34 GB** |
| 4096 | 64 | 21.0 MB | 2.68 GB | 4.03 GB | **2.68 GB** |
| 4096 | 256 | 21.0 MB | 10.74 GB | 16.11 GB | **10.74 GB** |

(Per GU matrix per step. Every expert is active for N ∈ {1024, …, 32768} with K ≥ 2, so the table holds for all six N.)
Activation bytes per bucket are `n·d·4` (X) + `n·d·4` (X̄) + `n·2M·4` (Z̄): ≤ 0.6 % of `B_W` for n ≤ 16.

**Machine balance (MEASURED, honest reading).** Single-core DRAM streaming read is 11.0 GB/s (LLC 25 GB/s), so a W read
costs 0.057 ns/weight. The cheapest C7 pass at n = 1 costs ≥ 0.10 ns/weight. At one core, no configuration is
DRAM-bandwidth-bound. The 1/3 byte cut turns into wall time only when about ≥ 2 cores share one core's bandwidth share
(t_pass·BW/0.625 ≈ 2–4 at n = 1). What the fused stream does fix on this machine is **DRAM latency of the adjoint's
access pattern**: the adjoint walks 128 B per row at a 2 KiB stride, which prefetches poorly, while the forward walks rows
sequentially. Measured: fused vs the two separate C7 passes (forward + epilogue + adjoint) is **1.43× / 1.91× at n = 1**
and **1.11× / 1.14× at n = 16** (d = 2880 / 4096), i.e. the adjoint's second W stream is served from L2.

## 5. Dispatch re-fit (Theorem 3; PROVEN given the fit error, MEASURED e)

**Lemma 3.0.** THM-C5 Theorem 2(a) and (c) use only the pointwise bound `|ĉ_σ(n) − c_σ(n)| ≤ e·c_σ(n)`, not
affinity (affinity enters only in part (b), the threshold location). They therefore hold for the piecewise models below.

**Models** (ns per weight, `Md = M·d`, GU height M = 2d):
* C5 adjoint `a + b·n_p` (n_p = 16⌈n/16⌉);
* C2 forward and C5 backward (C2 recompute → epilogue → C5) `a + b·n_p + c·(passes(n_p) − 1)`, where passes is C2's greedy
  V ∈ {4, 2, 1} tiling; the backward adds the epilogue term `ε·n·M/2`;
* each C7 kernel, one 16-row chunk `a + b·n + c/BB(n)`; later chunks are scaled by a fitted warm factor ω.

Fit: weighted NNLS on relative residuals over 128 recorded cells. **e = 0.1067** (worst: `c7_adj` at d = 2880, n = 1).
Then γ = (1 − e)/(1 + e) = 0.807, R(e) = 1.239, R(e)² = 1.535.

**Copy-paste rule** (`dispatch(n, d, op)`): use C7 iff `n ≤ 64 (C7_MAX_ROWS)` and `ĉ_C7(n) < 0.807·ĉ_C5(n)`. By
THM-C5 2(c) it is **never slower than C5** at any n, N or routing when the fit error is ≤ e, and its regret against the
optimum is ≤ R² = 1.535. The cap at 64 removes extrapolation beyond the measured range.

**The C7 set is not an interval** (correction after hunter-w5). C5 and C2 pay for 16⌈n/16⌉ rows, so their cost is a
sawtooth in n that jumps at n = 17, 33, 49. C7's margin is therefore largest just above each multiple of 16 and smallest
just below the next one. `dispatch` evaluates the per-n inequality above; it is not a threshold.
`c7_ranges(d, op)` returns the exact C7 set, and a test checks it against `dispatch` and `results.json`:

| d | adjoint | forward | backward (recompute + X̄) | unguarded (e = 0): adj / fwd / bwd |
|---|---|---|---|---|
| 2880 | 1–40, 49–52 | 1–14, 17–21, 33–37 | 1–28, 33–41 | 1–64 / 1–29, 33–50 / 1–64 |
| 4096 | 1–28, 33–34 | 1–15, 17–20, 33–35 | 1–27, 33–37 | 1–59 / 1–27, 33–46 / 1–55 |

Every N_r ≤ 16 bucket takes C7 for the adjoint and for the fused backward. For the forward at n = 15–16, C7 is 1.13–1.17×
faster, below the guard's 1.24×, so C2 is kept. The N-tables and step loops call `dispatch` per bucket, so their numbers
do not depend on any threshold reading.

**Empirical check** (`dispatch_check`, 86 recorded cells): the chosen path was measured no slower than C5 in **86/86**.
Maximum regret against the measured best is 1.18 (≤ R² = 1.535). In 16 cells C7 was faster by 1.01–1.18× but the guard
kept C5; that is the price of e = 0.107.

## 6. Measurements

**Machine and method.** Intel Xeon Platinum 8488C under KVM: 16 vCPU shared by 4 coordinators, load average 5.8–7.7
during runs, 2 MiB L2 per core, 105 MiB LLC, AVX-512, turbo 3.75 GHz (measured 7.5 G 512-bit FMA/s per core).
OMP_NUM_THREADS = 1, 11 repetitions per cell, interleaved in a fresh random order each round, medians reported. Spread
(IQR/median): median 4.8 %, worst cell 28 % (d = 4096). Weights come round-robin from a pool of distinct GU matrices
totalling > 128 MiB (> LLC), so **every kernel streams cold W**. The C5 baseline backward runs recompute then adjoint back
to back on one matrix, so its second read is LLC-warm, which favours the baseline. Scales are 2^−7..2^−5 so that |Z| = O(1).

Medians in ms, GU matrix M = 2d. Each speedup is C5-baseline / C7. "fused vs sep." is fused / (C7 fwd + epilogue + C7 adj).

| d | N_r | adjoint C5 / C7 | adj × | forward C2 / C7 | fwd × | bwd w/ recompute C5 / C7-fused | bwd × | fused vs sep. | IQR % (max) |
|---|---|---|---|---|---|---|---|---|---|
| 2880 | 1 | 12.58 / 2.15 | **5.86** | 7.27 / 2.04 | 3.56 | 19.68 / 2.95 | **6.67** | 1.43 | 4 |
| 2880 | 2 | 12.58 / 2.81 | **4.47** | 7.27 / 2.36 | 3.08 | 19.36 / 4.07 | **4.75** | 1.29 | 7 |
| 2880 | 4 | 12.58 / 3.65 | **3.44** | 7.27 / 2.87 | 2.53 | 19.33 / 5.62 | **3.44** | 1.19 | 4 |
| 2880 | 8 | 12.58 / 5.36 | **2.35** | 7.27 / 3.82 | 1.90 | 19.60 / 8.39 | **2.34** | 1.13 | 4 |
| 2880 | 12 | 12.58 / 6.86 | **1.83** | 7.27 / 5.18 | 1.40 | 19.54 / 10.80 | **1.81** | 1.15 | 4 |
| 2880 | 16 | 12.58 / 7.96 | **1.58** | 7.27 / 6.19 | 1.17 | 19.50 / 13.22 | **1.47** | 1.11 | 4 |
| 2880 | 24 | 19.31 / 12.71 | **1.52** | 11.75 / 10.12 | 1.16 | 30.26 / 21.08 | **1.44** | 1.12 | 4 |
| 2880 | 32 | 19.31 / 15.35 | **1.26** | 11.75 / 12.41 | 0.95 | 30.28 / 25.65 | **1.18** | 1.13 | 7 |
| 2880 | 48 | 25.86 / 22.61 | **1.14** | 18.70 / 18.42 | 1.02 | 43.02 / 38.43 | **1.12** | 1.11 | 4 |
| 2880 | 64 | 32.48 / 29.62 | **1.10** | 19.81 / 24.22 | 0.82 | 50.03 / 51.19 | **0.98** | 1.09 | 5 |
| 4096 | 1 | 26.78 / 7.05 | **3.80** | 16.56 / 4.14 | 4.00 | 42.88 / 5.90 | **7.27** | 1.91 | 21 |
| 4096 | 2 | 26.78 / 8.49 | **3.16** | 16.56 / 4.79 | 3.45 | 42.95 / 8.17 | **5.26** | 1.64 | 21 |
| 4096 | 4 | 26.78 / 9.16 | **2.93** | 16.56 / 5.80 | 2.86 | 43.11 / 11.18 | **3.86** | 1.36 | 15 |
| 4096 | 8 | 26.78 / 11.98 | **2.24** | 16.56 / 7.76 | 2.13 | 42.31 / 16.96 | **2.49** | 1.19 | 18 |
| 4096 | 12 | 26.78 / 15.31 | **1.75** | 16.56 / 10.51 | 1.58 | 42.38 / 22.55 | **1.88** | 1.18 | 16 |
| 4096 | 16 | 26.78 / 17.58 | **1.52** | 16.56 / 14.59 | 1.13 | 42.89 / 28.94 | **1.48** | 1.14 | 9 |
| 4096 | 24 | 38.92 / 29.25 | **1.33** | 24.93 / 22.07 | 1.13 | 62.81 / 45.66 | **1.38** | 1.16 | 15 |
| 4096 | 32 | 38.92 / 35.13 | **1.11** | 24.93 / 28.84 | 0.86 | 64.09 / 58.32 | **1.10** | 1.13 | 8 |
| 4096 | 48 | 52.51 / 52.22 | **1.01** | 41.08 / 42.72 | 0.96 | 89.86 / 87.42 | **1.03** | 1.12 | 20 |
| 4096 | 64 | 63.81 / 64.61 | **0.99** | 41.56 / 58.31 | 0.71 | 103.39 / 116.70 | **0.89** | 1.09 | 27 |

Why C7 wins at small N_r: C5 and C2 pay for 16⌈n/16⌉ lanes whatever n is, and C5 also pays the staged-tile write
(4 B/weight) plus L2 reload. C7 pays n FMAs plus a fixed 2-µop register decode. The "a_adj" fixed cost THM-C5 attributed to
staging is visible in the fits: per-call cost a = 0.35–0.42 ns/weight for C5 against 0.12–0.19 for C7 (cold W, one thread).
In total, C5 at n ≤ 16 costs 0.76–0.80 ns/weight and C7 at n = 1 costs 0.13–0.21 ns/weight.

## 7. Training step at N = 1024 (target ≥ 1.15×)

Step = forward + backward per GU matrix, summed over buckets. "lean" = forward + adjoint; "recompute" = forward + recompute
+ adjoint (THM-C1). C5 baseline = C2 forward, C5 adjoint, C2+C5 backward. C7 = the guarded dispatch per bucket (it falls back
to exactly the baseline kernels). Model totals use the fitted per-bucket costs (`n_table_*`, 432 rows, guarded ≤ C5 in every
row). Shown as lean ×/recompute ×:

| d | E, K (N_r = NK/E) | uniform buckets | random top-K routing | capped Zipf(1) router |
|---|---|---|---|---|
| 2880 | 256, 2 (8) | **2.18 / 2.20** | **2.09 / 2.19** | **2.29 / 2.38** |
| 2880 | 256, 4 (16) | **1.29 / 1.28** | **1.50 / 1.50** | **1.67 / 1.70** |
| 2880 | 256, 8 (32) | 1.14 / 1.00 | **1.23 / 1.20** | **1.28 / 1.29** |
| 2880 | 128, 2 (16) | **1.29 / 1.28** | **1.49 / 1.50** | **1.64 / 1.67** |
| 2880 | 128, 4 (32) | 1.14 / 1.00 | **1.22 / 1.19** | **1.27 / 1.27** |
| 2880 | 64, 2 (32) | 1.14 / 1.00 | **1.24 / 1.20** | **1.25 / 1.26** |
| 2880 | 64, 8 / 32, any (≥ 64) | 1.00 / 1.00 | 1.00 / 1.00 | 1.00–1.10 |
| 4096 | 256, 2 (8) | **2.11 / 2.34** | **2.11 / 2.33** | **2.20 / 2.53** |
| 4096 | 256, 4 (16) | **1.27 / 1.31** | **1.46 / 1.53** | **1.65 / 1.77** |
| 4096 | 256, 8 (32) | 1.00 / 1.00 | 1.07 / 1.11 | **1.27 / 1.31** |
| 4096 | 128, 2 (16) | **1.27 / 1.31** | **1.46 / 1.54** | **1.63 / 1.74** |
| 4096 | 128, 4 (32) | 1.00 / 1.00 | 1.08 / 1.12 | **1.26 / 1.29** |
| 4096 | 64, 2 (32) | 1.00 / 1.00 | 1.08 / 1.13 | **1.24 / 1.27** |
| 4096 | 64, 8 / 32, any (≥ 64) | 1.00 / 1.00 | 1.00 / 1.00 | 1.00–1.07 |

**Direct measurement** (`run_bench.py step`, `results.json["step"]`). These loops run the actual dispatched kernel
sequence over every bucket of one sampled top-K routing at N = 1024, with cold W from the > LLC pool, 3 interleaved
C5/C7 repetitions, wall-clock medians, and spread as min–max over the repetitions:

| d | E, K | bucket sizes (min / mean / max) | C5 lean / C7 lean (s) | lean × | C5 rec. / C7 rec. (s) | recompute × | model × | load |
|---|---|---|---|---|---|---|---|---|
| 2880 | 256, 2 | 1 / 8 / 17 | 4.92 / 2.31 (±0.3 %) | **2.13** | 6.49 / 3.05 | **2.13** | 2.08 / 2.19 | 6.7 |
| 2880 | 128, 4 | 18 / 32 / 47 | 4.60 / 3.62 (±1 %) | **1.27** | 6.25 / 5.34 | **1.17** | 1.23 / 1.18 | 6.9 |
| 4096 | 256, 2 | 1 / 8 / 17 | 10.22 / 4.94 (C5 max 11.85) | **2.07** | 13.67 / 6.32 | **2.16** | 2.11 / 2.34 | 9.1 |
| 4096 | 128, 4 | 18 / 32 / 47 | 9.64 / 8.94 (C5 max 14.09) | 1.08 | 13.44 / 12.49 | 1.08 | 1.08 / 1.11 | 10.1 |

The model totals match the direct loops to ≤ 8 %. The fourth row is a measured miss of the 1.15× target (C7-K1, below).

**Kill C7-K1 (target miss, MEASURED).** With uniform buckets, the 1.15× step target is not met at N = 1024 for E ≤ 64 at
any K ≥ 2, nor for E = 128/K ≥ 4 at d = 4096. In those configurations N_r ≥ 32. C7's measured margin at n = 32 is 1.11–1.26×
(adjoint), 0.86–0.95× (forward) and 1.10–1.18× (backward), below the 1/γ = 1.24× the guard demands at e = 0.107, so
dispatch keeps C5 (1.00×, zero regression). The traffic model gives the reason: at N_r ≥ 32 the step is FMA/decode-bound,
not weight-read-bound. W costs 0.057 ns/weight against ≥ 0.6 ns/weight of compute, and C5's per-call fixed cost is
amortised over ≥ 2 sample vectors. A quieter calibration with e = 0.05 would extend the C7 sets to 41–62 rows. That lifts the N_r = 32
rows to 1.08–1.14× lean and 1.00–1.10× recompute, and leaves the N_r = 64 rows at 1.00×: still short of 1.15×. At N ≥ 4096 every uniform configuration has N_r ≥ 32 and
C7 is ≈ 1.00× (ragged and skewed routers keep 1.01–1.32× at N = 4096 for E ≥ 128; E = 256/K = 2: 1.08–1.32×).

## 8. Zero regression at N = 1024

Three facts combine: Thm 3 (guarded rule ≤ C5 when the fit error is ≤ e); `c7_le_c5` holds in all 432 model rows (three
routings × 144); and 86/86 recorded cells passed. Where C7 is not faster, dispatch falls back to the C5/C2 kernels
themselves, and the outputs are identical either way (Thm 1). Tested: `test_dispatch_never_slower_on_recorded_table`,
`test_n_table_zero_regression_and_N1024_rows`.

## 9. Caveats (MEASURED)

* **Weight layout (kill C5-K1 class, fixed).** Every C7 entry point coerces `codes`/`sc16` through `c5._w`: C-contiguous
  uint8/uint16 with a range check, plus a shape assert. Expert-bank views `bank[:, e, :]`, Fortran order and int32 words
  therefore give the contiguous bits; `kills/wave5_hunter/break_C7_C5_strided_weights.py` prints "NOT reproduced";
  `test_weight_views_and_word_types` covers it.

* **Subnormal cotangents.** In synthetic data with unit scales, |Z| ≈ 150 and the SiLU cotangents underflow. The FMA
  microcode assists then slowed the fused stream 2.5–4.5×. With 50 % subnormal Z̄, C5 goes 11.9 → 56.1 ms and C7
  6.9 → 51.0 ms (the same ~45 ms of assists, since the IEEE operations are identical). FTZ/DAZ would remove this but would
  change bits on subnormal data, so it is not done. Real pre-activations (|βz| ≲ 80) do not underflow.
* The epilogue (scalar `expf`) costs 12–15 ns per (row, feature), about 3–4 % of the fused stream at n = 16. It is
  included in both the baseline and C7.
* AVX-512 only. Without it, `dispatch` reports C5 and `small_adjoint` delegates to C5.

## Follow-ups

Vectorised exp in the epilogue (−3 %); a quiet-machine recalibration (e ≈ 0.05 extends the guarded C7 sets to about
41–62 rows); C2-style two-vector C7 passes for 17 ≤ N_r ≤ 64, so the forward stops losing to C2 at 32–64 rows; multi-core
DRAM-contention measurement of the 1/3 W-byte cut.
