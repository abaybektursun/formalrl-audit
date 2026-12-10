# SYS-W2 — A3 production tile kernels (SRAM-tiled loop nest), cost model, radix trees (agent sys-w2)

All numbers below are generated from the JSON files by `scratch/coord1/sys-w2/make_tables.py` (this file is
`make_tables.py --render SYS-W2.template.md ...`; no hand transcription). Scripts, data and logs:
`/workspace/claude-work/scratch/coord1/sys-w2/`. Part P (production tiles) is this round's deliverable; parts 0–8
are the earlier wave-2 results, kept for reference (the D2 cost model, §7, was dropped from my charter — the
coordinator's own D2 model supersedes it).

| file | content |
|---|---|
| `a3_tiles.py` | **the loop nest**: tile programs `k_fwd`, `k_bwd`, `k_sbar`, `k_wfbar`, `k_finalize`, `k_reduce` (numpy, 1 function = 1 GPU tile program), host grids, padded HBM layout, `sram_bytes`, `choose_tiles` |
| `a3_tiles_verify.py` → `a3_tiles_verify.json` | tile programs vs the coordinator's reference (`verify/test_thm_a3_gated_shortconv_branch_algebra.py`, imported read-only); (1,8,7)/binary32 errors; tile-size invariance |
| `a3_tiles_model.py` → `a3_tiles_table.json` | exact SRAM accounting, chosen (BLOCK_T, BLOCK_D), production grid (H × T × K), HBM bytes, partial buffers |
| `a3_tiles_kern.cpp`, `a3_tiles_bench.py` → `a3_tiles_bench.json` | C++ port of the static tile programs (1:1) + unfused op-by-op baseline, both bf16 HBM; exact-build check vs numpy; wall times; stage ablation |
| `a3_kern.cpp` | C++17/OpenMP kernels (float/double): op-by-op U kernels, fused forward / ring-buffer backward (F, C), store-fused S |
| `a3_schemes.py` | numpy reference (dtype generic, complex step works) + schemes U, S, F, C, Cw (ctypes, BLAS for the projection) |
| `a3_verify.py` → `a3_verify_results.json` | adjoint vs complex step / central FD; all schemes vs reference (binary64) |
| `a3_count.py` | instrumented scalar implementation (every flop/exp counted; outputs checked vs reference) |
| `a3_model.py` → `a3_model_table.json` | closed forms (flops, exps, retained/peak bytes, array passes, halo), validation, tables, guard |
| `a3_bench.py` → `a3_bench_results.json` | wall times, binary32, 1 thread, medians of 5, schemes interleaved |
| `a3_tree.py` → `a3_tree_table.json` | tree evaluation vs flattened paths (binary64 check), star / random radix / chain counters |
| `d2_model.py` → `d2_model_table.json` | (dropped task) D2 cost model + instrumented streaming/sharded (K+1)-bucket implementation |
| `make_tables.py` | prints every table as markdown / renders this report |

Labels: **[PROVED]** (argument given), **[VERIFIED]** (numerically; precision, inputs, script given), **[MEASURED]**
(wall time on this machine), **[CONJECTURED]**.

## P. Production tiles: SRAM-tiled fused gated causal conv (H ∈ {2048, 2880, 4096, 6656}, T = 1024…32768, K = 4 (3, 5))

### P0. Summary

* **Loop nest** (`a3_tiles.py`): one function per GPU tile program, host code only enumerates grids. Boundaries are
  handled by a padded extended HBM layout (row t + K − 1 of `XE` holds x_t, rows 0..K−2 hold X0, so tile 0's K−1 halo
  rows *are* X0; segment ids `SE` likewise with a sentinel for padding), segment masks by predication (`np.where`),
  T and H tails by zero padding — no data-dependent branch anywhere; the only `if` is the program-id predicate
  `i == 0` that stores X̄0. (1,8,7) casts on every HBM operand load, binary32 accumulators and elementwise math,
  activations / activation gradients stored in (1,8,7), parameter gradients and tile partials in binary32.
* **Halo**: forward reads K−1 rows before the tile. Backward, two modes: *lookahead* (static default) recomputes v̄ for
  the next tile's first K−1 tokens, so the tile's own x̄ rows are complete and bitwise tile-size invariant (+(K−1)/BT
  recompute, 2.3 % at BT = 128); *partial* (dynamic default: no extra projection rows) writes its K−1 halo rows of
  partial x̄ to a buffer that the next-level `k_finalize` adds (deterministic, not tile-invariant in binary32).
* **w̄ reduction**: per-tile partials (fixed pairwise tree over the tile's own BT rows) → `k_reduce` fixed-order
  pairwise tree over the Bt·nT partials per channel. Error ≤ γ_{1+⌈log2 BT⌉+⌈log2 n⌉}·Σ|v̄ x| relative to the
  computed v̄ [PROVED, standard pairwise bound + one product rounding]: γ_19 ≈ 1.1e−6 at BT = 128, n = 2048
  (batch 8, T = 32768), vs γ_262144 ≈ 1.6e−2 for one sequential binary32 sum.
* **Chosen tiles** (≤ 192 KiB working set, BLOCK_D = 64 divides every production H, 128 does not divide 2880):
  forward static 256 × 64 (130 KiB), backward static 128 × 64 (151 KiB), forward dynamic 64 × 64 with BE = 32
  (138 KiB), backward dynamic 64 × 64 with BE = 16 (176 KiB), K = 4; table P2.
* **Verification** [VERIFIED]: binary64 tile programs = reference to 8.9e−16 on 72 configurations (all modes, both halo
  modes, padded T and H, segments, masked X0 rows); (1,8,7)/binary32 normwise errors ≤ 0.87 u8 on stored activations
  and ≤ 4.8 u32 on binary32 parameter gradients; y, z̄, x̄, X̄0, ē bitwise identical across tilings (lookahead halo);
  the C++ port equals the numpy tile programs bitwise except ≤ 1 bf16 ulp on ≤ 0.0023 % of entries (expf vs numpy exp).
* **Measured (CPU, 1 core, bf16 HBM) — fused loses the backward.** GPU-sized tiles: fused/unfused forward 1.50–1.97,
  backward 1.40–1.76 (the 130–151 KiB tile spills the 48 KiB L1). L1-sized tiles (16 × 64): forward **0.61–0.75**,
  backward 1.19–1.54, total 0.96–1.24. With bf16 storage the unfused backward is ≈ 3 ns/element (28 B at 9 GB/s) and
  the fused backward is compute-bound at ≈ 4.5 ns/element: its recompute + elementwise core alone (≈ 97 ms) already
  equals the whole unfused backward (102 ms), per the stage ablation (P5). This differs from the f32 result of §4
  (row-streamed fused 0.45–0.65 × unfused): halving the storage width halves the unfused traffic, not the fused
  compute.
* **GPU** [CONJECTURED, model only, not measured]: static unfused moves 46 B/element (bf16) vs 16.2 B fused; the fused
  kernel needs ≈ 57 flops + 4 exp per element ≈ 3.5 flop/B, far below a GPU's balance, so both are memory-bound and
  fused should win by ≈ 2.8×.

### P1. The loop nest (static filter; dynamic differences below)

```
# HBM: XE (Bt, Tp+2(K-1), Hp) = [X0; x; 0], SE (Bt, Tp+2(K-1)) = [seg0; seg; SENT], Z, YB (Bt, Tp+K-1, Hp)
# forward, grid (Bt, nT, nD), BLOCK_T = 256, BLOCK_D = 64
for b, i, j:                                              # one tile program each
    t0, d = i*BT, slice(j*BD, (j+1)*BD)
    X = cast187(XE[b, t0 : t0+BT+K-1, d]);  S = SE[b, t0 : t0+BT+K-1]     # K-1 halo rows (tile 0: X0)
    w = cast187(W[:, d]);  v = broadcast(bias[d])                          # binary32 accumulators
    for k in 0..K-1:                                                       # fixed tap order = reference
        m = S[K-1-k : K-1-k+BT] == S[K-1 : K-1+BT]                         # predicate, no branch
        v = v + where(m, w[k] * X[K-1-k : K-1-k+BT], 0)
    z = cast187(Z[b, t0:t0+BT, d]);  Y[b, t0:t0+BT, d] = rn187((v*sig(v)) * (z*sig(z)))
# backward, grid (Bt, nT, nD), BLOCK_T = 128, BLOCK_D = 64, lookahead LA = K-1, n = BT+LA
for b, i, j:
    X = cast187(XE[b, t0 : t0+n+K-1, d]);  S = SE[...];  z, yb = cast187(Z|YB[b, t0 : t0+n, d])
    v = conv as above for n rows (masks M_k kept);  s = sig(v);  sz = sig(z)
    vb = (yb*(z*sz)) * (s*(1+v*(1-s)));   zb = (yb*(v*s)) * (sz*(1+z*(1-sz)))
    ZB[b, t0:t0+BT, d] = rn187(zb[:BT])
    PB[b,i,d] = tree(vb[:BT]);  PW[b,i,k,d] = tree(where(M_k[:BT], vb[:BT]*X[K-1-k : K-1-k+BT], 0))  (k = 0..K-1)
    XB = 0;  for k: XB[K-1-k : K-1-k+n] += where(M_k, w[k]*vb, 0)        # rows t0-K+1 .. t0+n-1
    XBAR[b, t0:t0+BT, d] = rn187(XB[K-1 : K-1+BT])                         # complete rows (lookahead)
    if i == 0: X0BAR[b, :, d] = rn187(XB[0 : K-1])                         # program-id predicate only
# second level, grid (nD,):  wbar[:, d] = tree_{b,i} PW[b,i,:,d];  biasbar[d] = tree_{b,i} PB[b,i,d]
```

Dynamic filters: the forward tile computes its filter tile W = bf + Σ_{Din chunks of BE} cast187(s rows) @
cast187(Wf rows of the K taps of channel block j)ᵀ in binary32 (GEMM with a K-tap conv epilogue: W_t never reaches
HBM) and uses W[r, k] in place of w[k]. The backward (partial halo) recomputes W for its BT rows, writes the w̄ tile
(BT × K × BD, (1,8,7)) to HBM per tap together with the b̄_f partial; s̄ = w̄ Wf (grid Bt × nT × nE, reduction over
K·H in BKD chunks) and W̄_f = Σ w̄ᵀ s (grid nKD × nE, fixed order over (b, token chunks)) are GEMM tile programs, and
`k_finalize` forms x̄ = rn187(partial + halo of tile i+1 + s̄). The w̄ tile must reach HBM because s̄ and W̄_f reduce
over K·H and over tokens, dimensions a BT × BD tile does not own (fusing them would need BD = H or a recompute of the
projection per Din chunk).

### P2. Exact SRAM accounting and chosen tiles

Working set = every buffer a tile program holds (registers + shared memory), operands staged in (1,8,7) = 2 B,
accumulators binary32 = 4 B, segment ids int32 = 4 B, GEMM operand chunks double-buffered; budget 192 KiB; selection
rule (`choose_tiles`): largest BLOCK_T·BLOCK_D within budget, BLOCK_D dividing all of 2048/2880/4096/6656, ties →
larger BLOCK_D (128-byte coalesced (1,8,7) rows), then larger BLOCK_T (halo overhead (K−1)/BLOCK_T).

| kernel (grid) | K=3: BLOCK_T x BLOCK_D, KiB | K=4 | K=5 |
|---|---|---|---|
| fwd_static (Bt, nT, nD) | 256 x 64, 129.9 | 256 x 64, 130.1 | 256 x 64, 130.4 |
| bwd_static (Bt, nT, nD), lookahead | 128 x 64, 149.0 | 128 x 64, 150.8 | 128 x 64, 152.6 |
| bwd_static_partial (Bt, nT, nD), partial halo | 128 x 64, 147.3 | 128 x 64, 148.1 | 128 x 64, 149.0 |
| fwd_dyn (Bt, nT, nD), BE = 32 | 64 x 64, 113.5 | 64 x 64, 137.9 | 64 x 64, 162.3 |
| bwd_dyn (Bt, nT, nD), BE = 16 | 64 x 64, 155.2 | 64 x 64, 176.1 | 128 x 32, 189.4 |
| sbar (Bt, nT, nE) | 128 x 128 (BKD 64), 128.0 | 128 x 128 (BKD 64), 128.0 | 128 x 128 (BKD 64), 128.0 |
| wfbar (nKD, nE) | 64 x 128 (BKD 128), 128.0 | 64 x 128 (BKD 128), 128.0 | 64 x 128 (BKD 128), 128.0 |
| finalize (Bt, nT, nD) | 128 x 64, 64.5 | 128 x 64, 64.8 | 128 x 64, 65.0 |
| reduce (nD,) | 128 x 64, 65.0 | 128 x 64, 81.2 | 128 x 64, 97.5 |

Itemised, K = 4 — forward static:

| buffer (K = 4, BLOCK_T = 256, BLOCK_D = 64) | bytes |
|---|---|
| x tile + K-1 halo rows (1,8,7) | 33152 |
| segment ids (BT+K-1) | 1036 |
| z tile (1,8,7) | 32768 |
| bias (binary32) | 256 |
| v / a / y accumulators (binary32, in place) | 65536 |
| w taps (1,8,7) | 512 |
| **total** | **133260 (130.1 KiB)** |

Backward static (lookahead):

| buffer (K = 4, BLOCK_T = 128, BLOCK_D = 64) | bytes |
|---|---|
| x tile + halo rows (1,8,7) | 17152 |
| segment ids | 536 |
| tap masks n x K (bytes) | 524 |
| ybar tile (1,8,7) | 16768 |
| z tile (1,8,7) | 16768 |
| zbar staging (binary32) | 32768 |
| bias (binary32) | 256 |
| v -> vbar (binary32, in place) | 33536 |
| xbar accumulators rows t0-K+1..t0+n-1 (binary32) | 34304 |
| bias-bar partial (binary32) | 256 |
| wbar / bf-bar partial K x BD (binary32) | 1024 |
| w taps (1,8,7) | 512 |
| **total** | **154404 (150.8 KiB)** |

Forward dynamic (BE = 32):

| buffer (K = 4, BLOCK_T = 64, BLOCK_D = 64) | bytes |
|---|---|
| x tile + K-1 halo rows (1,8,7) | 8576 |
| segment ids (BT+K-1) | 268 |
| z tile (1,8,7) | 8192 |
| bias (binary32) | 256 |
| v / a / y accumulators (binary32, in place) | 16384 |
| W_t tile accumulators (binary32) BT x K x BD | 65536 |
| bf (binary32) | 1024 |
| GEMM stage: s chunk BT x BE (1,8,7) x stages | 8192 |
| GEMM stage: Wf chunk K*BD x BE (1,8,7) x stages | 32768 |
| **total** | **141196 (137.9 KiB)** |

Backward dynamic (partial halo, BE = 16):

| buffer (K = 4, BLOCK_T = 64, BLOCK_D = 64) | bytes |
|---|---|
| x tile + halo rows (1,8,7) | 8576 |
| segment ids | 268 |
| tap masks n x K (bytes) | 256 |
| ybar tile (1,8,7) | 8192 |
| z tile (1,8,7) | 8192 |
| zbar staging (binary32) | 16384 |
| bias (binary32) | 256 |
| v -> vbar (binary32, in place) | 16384 |
| xbar accumulators rows t0-K+1..t0+n-1 (binary32) | 17152 |
| bias-bar partial (binary32) | 256 |
| wbar / bf-bar partial K x BD (binary32) | 1024 |
| W_t tile accumulators (binary32) n x K x BD | 65536 |
| bf (binary32) | 1024 |
| wbar tap slice BT x BD (binary32) | 16384 |
| GEMM stage: s chunk n x BE (1,8,7) x stages | 4096 |
| GEMM stage: Wf chunk K*BD x BE (1,8,7) x stages | 16384 |
| **total** | **180364 (176.1 KiB)** |

HBM bytes per element (bf16 activations, K = 4, chosen tiles; projection weights excluded, they are GEMM-amortised):

| filter | fused fwd | fused bwd | unfused fwd | unfused bwd | retained fused | retained unfused | note |
|---|---|---|---|---|---|---|---|
| static | 6.023 | 10.188 | 18 | 28 | 0 | 6 | lookahead recompute +2.3 % of the conv/act work |
| dynamic | 6.0 | 50.0 | 34 | 64 | 0 | 14 | + projection recompute: flops x 1.333 |

Production grid (K = 4, batch 8; GB = 1e9 bytes):

| H | T | tiles fwd static | tiles bwd static | partials MB | reduce terms / channel | static HBM GB fused (f+b) | unfused (f+b) | retained unfused GB | dynamic HBM GB fused | unfused |
|---|---|---|---|---|---|---|---|---|---|---|
| 2048 | 1024 | 1024 | 2048 | 2.6 | 64 | 0.27 | 0.77 | 0.10 | 0.94 | 1.64 |
| 2048 | 2048 | 2048 | 4096 | 5.2 | 128 | 0.54 | 1.54 | 0.20 | 1.88 | 3.29 |
| 2048 | 4096 | 4096 | 8192 | 10.5 | 256 | 1.09 | 3.09 | 0.40 | 3.76 | 6.58 |
| 2048 | 8192 | 8192 | 16384 | 21.0 | 512 | 2.18 | 6.17 | 0.81 | 7.52 | 13.15 |
| 2048 | 16384 | 16384 | 32768 | 41.9 | 1024 | 4.35 | 12.35 | 1.61 | 15.03 | 26.31 |
| 2048 | 32768 | 32768 | 65536 | 83.9 | 2048 | 8.70 | 24.70 | 3.22 | 30.06 | 52.61 |
| 2880 | 1024 | 1440 | 2880 | 3.7 | 64 | 0.38 | 1.09 | 0.14 | 1.32 | 2.31 |
| 2880 | 2048 | 2880 | 5760 | 7.4 | 128 | 0.76 | 2.17 | 0.28 | 2.64 | 4.62 |
| 2880 | 4096 | 5760 | 11520 | 14.7 | 256 | 1.53 | 4.34 | 0.57 | 5.28 | 9.25 |
| 2880 | 8192 | 11520 | 23040 | 29.5 | 512 | 3.06 | 8.68 | 1.13 | 10.57 | 18.50 |
| 2880 | 16384 | 23040 | 46080 | 59.0 | 1024 | 6.12 | 17.36 | 2.26 | 21.14 | 36.99 |
| 2880 | 32768 | 46080 | 92160 | 118.0 | 2048 | 12.24 | 34.73 | 4.53 | 42.28 | 73.99 |
| 4096 | 1024 | 2048 | 4096 | 5.2 | 64 | 0.54 | 1.54 | 0.20 | 1.88 | 3.29 |
| 4096 | 2048 | 4096 | 8192 | 10.5 | 128 | 1.09 | 3.09 | 0.40 | 3.76 | 6.58 |
| 4096 | 4096 | 8192 | 16384 | 21.0 | 256 | 2.18 | 6.17 | 0.81 | 7.52 | 13.15 |
| 4096 | 8192 | 16384 | 32768 | 41.9 | 512 | 4.35 | 12.35 | 1.61 | 15.03 | 26.31 |
| 4096 | 16384 | 32768 | 65536 | 83.9 | 1024 | 8.70 | 24.70 | 3.22 | 30.06 | 52.61 |
| 4096 | 32768 | 65536 | 131072 | 167.8 | 2048 | 17.41 | 49.39 | 6.44 | 60.13 | 105.23 |
| 6656 | 1024 | 3328 | 6656 | 8.5 | 64 | 0.88 | 2.51 | 0.33 | 3.05 | 5.34 |
| 6656 | 2048 | 6656 | 13312 | 17.0 | 128 | 1.77 | 5.02 | 0.65 | 6.11 | 10.69 |
| 6656 | 4096 | 13312 | 26624 | 34.1 | 256 | 3.54 | 10.03 | 1.31 | 12.21 | 21.37 |
| 6656 | 8192 | 26624 | 53248 | 68.2 | 512 | 7.07 | 20.07 | 2.62 | 24.43 | 42.75 |
| 6656 | 16384 | 53248 | 106496 | 136.3 | 1024 | 14.14 | 40.13 | 5.23 | 48.86 | 85.50 |
| 6656 | 32768 | 106496 | 212992 | 272.6 | 2048 | 28.29 | 80.26 | 10.47 | 97.71 | 170.99 |

### P3. Verification of the loop nest

| check | result |
|---|---|
| b64 tile programs vs reference (every output, 72 configs: K 3/4/5 x static/self/stream x 4 (act, gate) x 2 halo modes; T = 37 (padded to 40), D = 10 (padded to 12), BT = 8, BD = 4, Bt = 2, 3 segments, masked + live X0 rows) | max rel err 8.9e-16 |
| b32 ((1,8,7) operands, binary32 acc., (1,8,7) stores) vs binary64 reference on the same operands, normwise (T = 67, D = 24, BT = 16, BD = 8) | y 0.77 u8, x 0.84 u8, X0 0.80 u8, z 0.87 u8, Wf 0.76 u8, e 0.78 u8; binary32 outputs: bias 4.8 u32, w 2.6 u32, bf 3.2 u32 |
| tile-size invariance, b32, lookahead halo, tilings (8,4), (16,8), (32,24), K 3/4/5, all modes | bitwise: y, x, X0, z, e; not bitwise: bias, w, bf, Wf |
| tile-size invariance, b32, partial halo, tilings (8,4), (16,8), (32,24), K 3/4/5, all modes | bitwise: y, x, X0, z, e; not bitwise: bias, w, bf, Wf |
| tile-size invariance, b32raw, lookahead halo, tilings (8,4), (16,8), (32,24), K 3/4/5, all modes | bitwise: y, x, X0, z, e; not bitwise: bias, w, bf, Wf |
| tile-size invariance, b32raw, partial halo, tilings (8,4), (16,8), (32,24), K 3/4/5, all modes | bitwise: y, X0, z, e; not bitwise: x, bias, w, bf, Wf |
| lookahead vs partial halo (b32raw, static) | xbar max diff 4.5e-08 x max; bitwise: y, X0, z, bias, w |
| lookahead vs partial halo (b32raw, self) | xbar max diff 5.1e-08 x max; bitwise: y, X0, z, bias, bf, Wf |

[PROVED] tile-size invariance in the lookahead mode: every element of y, z̄, x̄, X̄0 (and ē) is produced by the same
sequence of IEEE operations as an untiled evaluation with the same tap order — the tiling only decides which program
executes it (for dynamic filters: provided the per-output dot-product order depends only on the Din chunking BE,
which held for the BLAS used here [VERIFIED], and holds for a GPU tile GEMM with a fixed K-loop). The partial mode
computes x̄ rows within K−1 of a tile end as fl(own partial + next tile's halo), a different association
(VERIFIED: 4.5e−8 relative difference before the (1,8,7) store, invisible after it in these tests).

C++ port (exact IEEE build, `-fno-fast-math -ffp-contract=off`) vs the numpy tile programs, and both C++ schemes vs
the binary64 reference on the same (1,8,7) operands (Bt = 2, T = 512, H = 128, 5 segments; normwise errors in
u8 = 2^-8):

| K | C++ exact build vs numpy tile programs (bf16 outputs: fraction bitwise, max ulp) | wbar, biasbar rel diff | fused err (u8): y, x, z, w, bias | unfused err (u8): y, x, z, w, bias |
|---|---|---|---|---|
| 3 | y 1.000000 / 0, xbar 0.999977 / 1, zbar 0.999992 / 1, X0bar 1.000000 / 0 | 9.5e-08, 1.1e-07 | 0.62, 0.74, 0.57, 3.5e-05, 3.7e-05 | 1.3, 1.2, 1.2, 0.89, 0.91 |
| 4 | y 1.000000 / 0, xbar 0.999985 / 1, zbar 1.000000 / 0, X0bar 1.000000 / 0 | 1.6e-07, 9.2e-08 | 0.6, 0.43, 0.62, 3.2e-05, 2.1e-05 | 1.4, 1.3, 1.4, 0.99, 0.63 |
| 5 | y 0.999985 / 1, xbar 0.999977 / 1, zbar 1.000000 / 0, X0bar 1.000000 / 0 | 1.2e-07, 1.0e-07 | 0.54, 0.6, 0.63, 3.3e-05, 3.8e-05 | 1.5, 1.3, 1.4, 1.1, 0.78 |

The fused tile programs are also more accurate: the unfused baseline rounds v, a, g, ā, ḡ, v̄ to (1,8,7) between
kernels, which costs ≈ 1 u8 on every output and on the parameter gradients (w̄, b̄ias ≈ 0.6–1.1 u8 vs ≈ 3e−5 u8 for
the fused binary32 partials).

### P4. Measured wall times (C++ port, fast build `-O3 -march=native -mprefer-vector-width=512 -ffast-math`,
1 thread, bf16 HBM, medians of 5, fused and unfused interleaved)

| H | T | Bt | K | tiles (BT fwd, BT bwd, BD) | fused fwd / bwd ms | unfused fwd / bwd ms | fused/unfused fwd | bwd | total | implied GB/s fused / unfused |
|---|---|---|---|---|---|---|---|---|---|---|
| 4096 | 4096 | 2 | 3 | 256, 128, 64 | 115.8 / 155.5 | 61.1 / 96.7 | 1.895 | 1.608 | 1.720 | 2.0 / 9.8 |
| 4096 | 4096 | 2 | 3 | 16, 16, 64 | 42.8 / 137.6 | 61.7 / 96.7 | 0.693 | 1.423 | 1.139 | 3.2 / 9.7 |
| 2048 | 1024 | 2 | 4 | 256, 128, 64 | 14.2 / 19.7 | 9.5 / 14.1 | 1.496 | 1.397 | 1.431 | 2.0 / 8.2 |
| 2048 | 1024 | 2 | 4 | 16, 16, 64 | 5.8 / 16.6 | 9.3 / 14.0 | 0.620 | 1.186 | 0.961 | 3.3 / 8.3 |
| 2048 | 4096 | 2 | 4 | 256, 128, 64 | 62.7 / 88.5 | 32.0 / 50.2 | 1.959 | 1.764 | 1.843 | 1.8 / 9.4 |
| 2048 | 4096 | 2 | 4 | 16, 16, 64 | 23.1 / 75.3 | 30.9 / 49.7 | 0.748 | 1.516 | 1.239 | 3.0 / 9.6 |
| 2880 | 1024 | 2 | 4 | 256, 128, 64 | 19.4 / 27.1 | 10.6 / 17.0 | 1.831 | 1.598 | 1.687 | 2.0 / 9.8 |
| 2880 | 1024 | 2 | 4 | 16, 16, 64 | 8.3 / 26.9 | 11.2 / 17.7 | 0.739 | 1.519 | 1.212 | 3.0 / 9.4 |
| 2880 | 4096 | 2 | 4 | 256, 128, 64 | 84.0 / 115.5 | 45.7 / 71.1 | 1.837 | 1.625 | 1.713 | 1.9 / 9.3 |
| 2880 | 4096 | 2 | 4 | 16, 16, 64 | 32.1 / 107.6 | 44.9 / 70.6 | 0.714 | 1.524 | 1.210 | 3.0 / 9.4 |
| 4096 | 1024 | 2 | 4 | 256, 128, 64 | 30.7 / 42.8 | 15.6 / 24.9 | 1.969 | 1.719 | 1.809 | 1.9 / 9.5 |
| 4096 | 1024 | 2 | 4 | 16, 16, 64 | 10.8 / 36.6 | 15.3 / 24.7 | 0.705 | 1.483 | 1.187 | 3.2 / 9.7 |
| 4096 | 4096 | 2 | 4 | 256, 128, 64 | 122.4 / 170.6 | 63.6 / 101.7 | 1.924 | 1.677 | 1.772 | 1.9 / 9.3 |
| 4096 | 4096 | 2 | 4 | 64, 64, 64 | 113.6 / 151.5 | 64.2 / 102.2 | 1.770 | 1.482 | 1.596 | 2.1 / 9.3 |
| 4096 | 4096 | 2 | 4 | 32, 32, 64 | 110.0 / 144.6 | 64.9 / 102.5 | 1.694 | 1.411 | 1.521 | 2.2 / 9.2 |
| 4096 | 4096 | 2 | 4 | 16, 16, 64 | 44.3 / 155.2 | 65.3 / 102.4 | 0.678 | 1.515 | 1.189 | 3.0 / 9.2 |
| 6656 | 1024 | 2 | 4 | 256, 128, 64 | 48.6 / 66.4 | 27.6 / 42.7 | 1.760 | 1.557 | 1.648 | 1.9 / 8.9 |
| 6656 | 1024 | 2 | 4 | 16, 16, 64 | 17.3 / 61.3 | 27.2 / 42.0 | 0.636 | 1.458 | 1.138 | 3.1 / 9.1 |
| 6656 | 4096 | 2 | 4 | 256, 128, 64 | 190.5 / 252.1 | 109.7 / 168.8 | 1.737 | 1.493 | 1.587 | 2.0 / 9.0 |
| 6656 | 4096 | 2 | 4 | 16, 16, 64 | 68.3 / 255.6 | 112.0 / 169.8 | 0.610 | 1.506 | 1.152 | 3.0 / 8.9 |
| 4096 | 4096 | 2 | 5 | 256, 128, 64 | 125.0 / 187.8 | 65.2 / 106.9 | 1.916 | 1.757 | 1.781 | 1.7 / 8.8 |
| 4096 | 4096 | 2 | 5 | 16, 16, 64 | 46.7 / 167.7 | 67.6 / 108.8 | 0.691 | 1.541 | 1.216 | 2.9 / 8.8 |

### P5. Where the fused kernel loses, and why

* **GPU-sized tiles on a CPU** (130–151 KiB working set vs a 48 KiB L1): forward 1.50–1.97 ×, backward 1.40–1.76 ×
  slower than unfused. The forward drops to **0.61–0.75 ×** with L1-sized 16 × 64 tiles, so this is a cache-level
  effect, not fusion itself.
* **The backward with bf16 storage, any tile size** (1.19–1.54 × at 16 × 64): the unfused backward moves 28 B per
  element at ≈ 9 GB/s (its exps hide under the memory time), the fused backward moves 10.2 B but is compute-bound.
  Stage ablation (remove one stage at a time; differences are the stage costs):

| variant (H = 4096, T = 4096, Bt = 2, K = 4, tiles 16 x 64) | fused fwd ms | fused bwd ms | stage cost in bwd ms | unfused bwd ms |
|---|---|---|---|---|
| full | 46.2 | 152.4 | - | 101.7 |
| no exp (sigmoid -> rational) | 34.1 | 138.2 | 14.1 | 97.7 |
| no wbar partials (products + trees) | 44.4 | 128.9 | 23.5 | 102.0 |
| no xbar accumulation | 44.6 | 141.3 | 11.1 | 101.5 |
| no lookahead rows (LA = 0) | 47.1 | 144.9 | 7.4 | 102.2 |

  Even without exp, w̄ partials, x̄ accumulation or the lookahead, the remaining recompute + elementwise core
  (≈ 97 ms) equals the entire unfused backward. With f32 storage (§4) the unfused baseline is twice as heavy and
  the row-streamed fused kernel wins (0.45–0.65 ×).
* **Dynamic filters**: recomputing the projection costs +33 % flops (measured 1.12–1.33 × with BLAS, §4); the fused
  dynamic backward still writes and twice reads w̄ (K values per element) because s̄ and W̄_f reduce over dimensions
  the tile does not own: 50 vs 64 B per element in the backward, 6 vs 34 B in the forward.
* **Partial halo**: x̄ is not tile-size invariant in binary32 (association), deterministic only.

**Guard (production).** GPU: fused static forward + backward at T ≥ 1024 [CONJECTURED from the roofline; must be
confirmed by a GPU measurement]; dynamic: fused forward (GEMM + conv epilogue) always, backward keeps the projected
filters if T·K·H·2 B per batch row fits the budget, else recomputes them (+33 % flops). CPU [MEASURED]: fused forward
with L1-sized tiles, unfused (stored) backward under bf16 storage, fused (ring-buffer) backward under f32 storage —
zero regression at T = 1024 against the unfused baseline in each of these measured settings (forward 0.62–0.74 at
T = 1024; the backward choice is the baseline itself).


## 0. Key results (earlier wave 2: f32 schemes, cost model, trees, D2)

* **Static filter: the fused, recompute-everything kernel (F) never loses.** [MEASURED] F/U = 0.454–0.647 and
  F/S = 0.707–0.931 (S = fused kernels that *store* v, a, g) over 9 interleaved runs, T = 1024…16384, D = 1024/4096,
  K = 3/4/5, including the cache-resident Bt = 1, T = 1024 case. It keeps nothing between the passes (U and S keep
  3·Bt·T·D scalars) and moves 8 instead of 14 (S) / 23 (U) arrays per element, at (2K+2) extra backward flops per
  element (total flops F/U = 1.195/1.213/1.226 for K = 3/4/5). Where it comes closest to losing: its **backward**
  alone is at parity with S's backward at K = 5 (F_bwd/S_bwd up to 0.997); the forward (1 array written instead of 4)
  carries the total.
* **Dynamic filter: the projection W_f x_t (2·K·D·Ds flops per token) dominates everything.** Recomputing it (C)
  costs +33 % flops (model) and 1.12–1.33 × U (measured); keeping only the projected filters and recomputing v, a, g
  (Cw) is time-neutral (0.92–1.03 × U, 7 runs) with 43 % less retained memory (K vs K+3 arrays) and 0.55–0.80 of
  U's backward peak; token-streamed fusion (F) loses 9.0 × (per-token GEMM re-reads W_f, bandwidth-bound).
  Cw also loses when chunks are too small (Cw32 1.085 ×, C16 1.50 ×): at D = 512, 512 rows per chunk (Bt·L) give
  0.93 ×; at D = 1024, 1024 rows give 1.03 × and 4096 rows 0.95–1.02 ×.
* **Guard** (zero regression at T = 1024): static → F always; dynamic → U if its backward peak (2K+3)·Bt·T·D·b fits
  the budget, else Cw (Bt·L ≥ 4096), else C. Details §5.
* **Context parallel**: halo of (K−1)·D scalars per boundary and batch row forward and the same backward
  (172 032 scalars per pass in total at P = 8, D = 1024, K = 4, Bt = 8): K−1 = 3 rows against a shard of T/P rows,
  i.e. **2.3 %** of a shard's activations at T = 1024 and 0.07 % at T = 32768; filters are token-local so the
  dynamic case has the same halo.
* **Trees**: tree evaluation = flattened paths to 2.8e−14 (72 random radix trees with edges shorter than K−1 whose
  states reach back up to 3 edges); cost per edge (K−1)·D copies forward + (K−1)·D adds backward, independent of how
  far back the state reaches (incremental states + ring merges). Tree/flat flops ≈ (P + B·L_b)/(B·(P + L_b));
  the tree loses only without sharing (chain of 1-token edges: +4–6 % flops static, one kernel call per edge).
* **D2**: oracle wire 2K+1 scalars (8K+4 bytes) vs M teacher logits per row: 64×–2016× fewer bytes; same student
  work as dense logits read from the wire, half the exps, half the streaming workspace; the only extra cost is
  K+1 vs 3 collective scalars per row when coordinates are sharded. Dense is preferable iff exactness is required
  (per row, ε_row > ε_tol) or the teacher runs co-located with the student shards (§7).

## 1. A3 implementations and verification

Setting exactly as BRIEF_WAVE2 §1 (per batch row b, token t, channel c; taps k = 0..K−1; masks m_{t,k} =
[σ_t = σ_{t−k}], rows t−k < 0 from X0 with per-row segment ids). Schemes (all exact):

* **U** (unfused, op by op, autograd-like): conv → SiLU → SiLU(z) → product, each a separate kernel; keeps v, a, g
  (the product's backward needs both factors; the brief's "v and act(v)" variant keeps 2 arrays and recomputes g);
  dynamic: also keeps the projected filters W_t (K·D per token); backward = mul_bwd, silu_bwd(z), silu_bwd(v),
  conv_bwd (ring buffer), then the two projection GEMMs.
* **S** (store-fused baseline, static/SiLU/gate only): one fused forward kernel that writes y, v, a, g; one fused
  backward that reads v, a, g. Same flops and retained bytes as U; isolates *recompute vs store* from *fusion*.
* **F** (fused, token-streamed): nothing kept; backward recomputes W_t (dynamic), v, a, g token by token, descending
  in t, with a ring buffer of K−1 partial x-cotangent rows (slot r mod (K−1) holds row r; each x̄ row is written
  exactly once; after token 0 the ring *is* X̄0). Dynamic: one (Bt × Ds)(Ds × KD) GEMM per token per pass.
* **C** (fused, chunked, L tokens): static — chunks independent (forward reads its K−1 halo rows; backward with a
  fresh ring per chunk, then a fix-up pass adds each chunk's ring into the K−1 rows below it = the context-parallel
  protocol, valid also for chunks shorter than K−1); dynamic — per-chunk GEMMs, chunks descending with the ring
  carried. **Cw** = C keeping the projected filters (no projection recompute).

| check | worst | cases |
|---|---|---|
| adjoint vs complex step (rel) | 4.3e-15 | 36 configs (K 3/4/5 x static/dyn-x/dyn-e x act x gate), segments, X0 live+masked |
| adjoint vs central FD h=1e-6 (rel) | 5.7e-10 | same |
| U, S (static SiLU+gate), F, C(L=8), C(L=2 < K-1), Cw vs reference (max rel) | 5.5e-15 | same + T=1000, D=64 |
| binary32 schemes vs binary64 reference (max rel) | U 4.6e-07, F 5.6e-07, C 4.8e-07, Cw 4.8e-07 | dyn-x, T=300, D=32 |

[VERIFIED] binary64, seeds in `a3_verify.py` (20261203), inputs: Bt = 2, T = 37 (not divisible by L = 8),
D = 5, De = 3, packed segments (T//7 random boundaries, segments shorter than K−1), X0 live on even rows and masked
(seg0 ≠ seg(0)) on odd rows. Complex step: h = 1e−30 on the reference; FD: h = 1e−6 (its 5.7e−10 is FD truncation).

## 2. A3 exact counters

Convention: one flop per +, −, ×, ÷; a multiply-add into an accumulator = 2 (also the first into a zero
accumulator); exp counted separately; masked taps cost nothing (tables: no segment boundaries = worst case); GEMMs
2mnk (+mn when accumulating, BLAS β = 1). [PROVED by construction + VERIFIED]: instrumented scalar implementation: 132 (config, scheme) pairs, counted == closed form for all: True; its outputs vs numpy reference: max abs err 2.7e-15
(`a3_count.py`, Bt = 2, T = 7, D = 3, L = 3, all 36 configurations × schemes).

Per element (b, t, c); "bwd F" also holds for C and Cw (the conv/act/gate part is recomputed in all three):

| filter | K | act | gate | fwd flops/elem | exp fwd | bwd U | bwd F=C(=Cw) | exp bwd | U retained arrays |
|---|---|---|---|---|---|---|---|---|---|
| static | 3 | silu | 1 | 13 | 2 | 28 | 36 | 2 | 3 |
| static | 3 | silu | 0 | 9 | 1 | 19 | 25 | 1 | 1 |
| static | 3 | identity | 1 | 10 | 1 | 21 | 28 | 1 | 2 |
| static | 3 | identity | 0 | 6 | 0 | 12 | 12 | 0 | 0 |
| static | 4 | silu | 1 | 15 | 2 | 32 | 42 | 2 | 3 |
| static | 4 | silu | 0 | 11 | 1 | 23 | 31 | 1 | 1 |
| static | 4 | identity | 1 | 12 | 1 | 25 | 34 | 1 | 2 |
| static | 4 | identity | 0 | 8 | 0 | 16 | 16 | 0 | 0 |
| static | 5 | silu | 1 | 17 | 2 | 36 | 48 | 2 | 3 |
| static | 5 | silu | 0 | 13 | 1 | 27 | 37 | 1 | 1 |
| static | 5 | identity | 1 | 14 | 1 | 29 | 40 | 1 | 2 |
| static | 5 | identity | 0 | 10 | 0 | 20 | 20 | 0 | 0 |
| dynamic | 3 | silu | 1 | 13 | 2 | 25 | 33 | 2 | 3 + K (filters) |
| dynamic | 3 | silu | 0 | 9 | 1 | 16 | 22 | 1 | 1 + K (filters) |
| dynamic | 3 | identity | 1 | 10 | 1 | 18 | 25 | 1 | 2 + K (filters) |
| dynamic | 3 | identity | 0 | 6 | 0 | 9 | 9 | 0 | 0 + K (filters) |
| dynamic | 4 | silu | 1 | 15 | 2 | 28 | 38 | 2 | 3 + K (filters) |
| dynamic | 4 | silu | 0 | 11 | 1 | 19 | 27 | 1 | 1 + K (filters) |
| dynamic | 4 | identity | 1 | 12 | 1 | 21 | 30 | 1 | 2 + K (filters) |
| dynamic | 4 | identity | 0 | 8 | 0 | 12 | 12 | 0 | 0 + K (filters) |
| dynamic | 5 | silu | 1 | 17 | 2 | 31 | 43 | 2 | 3 + K (filters) |
| dynamic | 5 | silu | 0 | 13 | 1 | 22 | 32 | 1 | 1 + K (filters) |
| dynamic | 5 | identity | 1 | 14 | 1 | 24 | 35 | 1 | 2 + K (filters) |
| dynamic | 5 | identity | 0 | 10 | 0 | 15 | 15 | 0 | 0 + K (filters) |

Closed forms (E = Bt·T·D elements, N = Bt·T rows, act = SiLU, gate on; exps 2/element per pass in every scheme):

* static: fwd = E(2K+7); bwd U = S = E(4K+16) + (K+1)D; bwd F = E(6K+18) + (K+1)D + Bt(K−1)D; bwd C = E(6K+18) +
  ⌈T/L⌉((K+1)D + Bt(K−1)D). Recompute costs 2K (conv) + 2 (a, g) per element.
* dynamic (Ds = source width, [s = x] = 1 when the filter is computed from x itself): fwd = 2N·KD·Ds + N·KD +
  E(2K+7); bwd U = E(3K+16) + N·Ds·[s = x] + D + 4N·KD·Ds + (N−1)KD; bwd Cw = E(5K+18) + N·Ds·[s = x] + 4N·KD·Ds +
  N·KD + n_calls(D + KD·Ds) + Bt(K−1)D (n_calls = ⌈T/L⌉); bwd C = bwd Cw + 2N·KD·Ds + N·KD; F = C with n_calls = T. Leading ratio C/U = 6KD·Ds/(4KD·Ds) for
  the backward, 8/6 = 1.333 for forward+backward.
* retained between passes (scalars): U = S = 3E (+N·K·D dynamic); F = C = 0; Cw = N·K·D.
* peak live during the backward (tape still alive + transients + outputs allocated so far): static U = S = 5E,
  F ≈ C ≈ 2E (x̄, z̄) + rings; dynamic U = max(N·K·D + 5E, 2N·K·D + 3E) = (2K+3)E for Ds = D; Cw = (K+2)E +
  K·D·Ds + Bt·L(K·D + 2Ds); C = 2E + K·D·Ds + Bt·L(2K·D + 2Ds). Forward peak: U = 4E (+N·K·D), F = C = E.
* array passes over E-sized arrays (static): U 9 + 14, S 6 + 8, F = C 3 + 5.

[VERIFIED] retained bytes equal the scheme tapes exactly; peaks agree with tracemalloc to 0.93–1.00 (the model omits
a few O(Bt·K·D) temporaries; C++ scratch rows of O(K·D) per thread are not traced):

| filter | scheme | T | retained B measured = model | fwd peak tracemalloc | model/meas | bwd peak tracemalloc | model/meas |
|---|---|---|---|---|---|---|---|
| static | U | 512 | 3145728 = | 4195947 | 0.9996 | 5245347 | 0.9995 |
| static | F | 512 | 0 = | 1051322 | 0.9974 | 2119652 | 0.9976 |
| static | C | 512 | 0 = | 1051906 | 0.9968 | 2162771 | 0.9976 |
| static | S | 512 | 3145728 = | 4197127 | 0.9993 | 5257994 | 0.9993 |
| dyn | U | 512 | 7340032 = | 8390499 | 0.9998 | 11545318 | 0.9997 |
| dyn | F | 64 | 0 = | 149286 | 0.9329 | 1357876 | 0.9962 |
| dyn | C | 512 | 0 = | 1705606 | 0.9990 | 4608355 | 0.9717 |
| dyn | Cw | 512 | 4194304 = | 5900054 | 0.9997 | 8277895 | 0.9843 |

**Context parallel** [PROVED]: shard p owns tokens [t0, t1). Token t uses rows t−k, k ≤ K−1, so the shard needs the
K−1 rows t0−1 … t0−K+1 from its predecessor(s); with contiguous segments a row t0−j is used by some t ≥ t0 iff
σ(t0−j) = σ(t0), so only min(K−1, t0 − start of σ(t0)'s segment) rows are actually needed. Backward: those rows'
cotangents receive Σ_{t∈[t0, t0+K−1−j]} m w ⊙ v̄_t from this shard only, i.e. exactly the shard's final ring (K−1
rows) is sent back. Wire per boundary and batch row: ≤ (K−1)·D each way; P−1 boundaries. A shard shorter than K−1
receives from several predecessors (and its ring reaches them) — [VERIFIED] by the C scheme with L = 2 < K−1. The
dynamic filter is token-local: same halo. Parameter gradients are all-reduced once per step: parameter-gradient all-reduce per step (independent of T): static (K+1) D scalars; dynamic K D Ds + K D + D = 4199424 scalars at D = Ds = 1024, K = 4 (ring wire total 2(P-1) x that: 58791936 at P = 8).

## 3. A3 tables (binary32, b = 4 bytes, Bt = 8, K = 4, L = 128; bytes scale linearly with b)

Static, D = 1024 (S has U's flops and bytes):

| T | fwd flops | bwd U | bwd F | total F/U | retained U MB | retained F MB | bwd peak U MB | bwd peak F MB | halo fwd = bwd, P=4 / P=8 (scalars) | activations per shard P=8 |
|---|---|---|---|---|---|---|---|---|---|---|
| 1024 | 1.258e+08 | 2.684e+08 | 3.524e+08 | 1.213 | 100.7 | 0.0 | 167.8 | 67.3 | 73728 / 172032 | 1.049e+06 |
| 2048 | 2.517e+08 | 5.369e+08 | 7.047e+08 | 1.213 | 201.3 | 0.0 | 335.5 | 134.4 | 73728 / 172032 | 2.097e+06 |
| 4096 | 5.033e+08 | 1.074e+09 | 1.409e+09 | 1.213 | 402.7 | 0.0 | 671.1 | 268.7 | 73728 / 172032 | 4.194e+06 |
| 8192 | 1.007e+09 | 2.147e+09 | 2.819e+09 | 1.213 | 805.3 | 0.0 | 1342.2 | 537.1 | 73728 / 172032 | 8.389e+06 |
| 16384 | 2.013e+09 | 4.295e+09 | 5.637e+09 | 1.213 | 1610.6 | 0.0 | 2684.4 | 1074.0 | 73728 / 172032 | 1.678e+07 |
| 32768 | 4.027e+09 | 8.590e+09 | 1.127e+10 | 1.213 | 3221.2 | 0.0 | 5368.7 | 2147.7 | 73728 / 172032 | 3.355e+07 |

Static, D = 4096:

| T | fwd flops | bwd U | bwd F | total F/U | retained U MB | retained F MB | bwd peak U MB | bwd peak F MB | halo fwd = bwd, P=4 / P=8 (scalars) | activations per shard P=8 |
|---|---|---|---|---|---|---|---|---|---|---|
| 1024 | 5.033e+08 | 1.074e+09 | 1.409e+09 | 1.213 | 402.7 | 0.0 | 671.1 | 269.3 | 294912 / 688128 | 4.194e+06 |
| 2048 | 1.007e+09 | 2.148e+09 | 2.819e+09 | 1.213 | 805.3 | 0.0 | 1342.2 | 537.7 | 294912 / 688128 | 8.389e+06 |
| 4096 | 2.013e+09 | 4.295e+09 | 5.637e+09 | 1.213 | 1610.6 | 0.0 | 2684.4 | 1074.6 | 294912 / 688128 | 1.678e+07 |
| 8192 | 4.027e+09 | 8.590e+09 | 1.127e+10 | 1.213 | 3221.2 | 0.0 | 5368.7 | 2148.4 | 294912 / 688128 | 3.355e+07 |
| 16384 | 8.053e+09 | 1.718e+10 | 2.255e+10 | 1.213 | 6442.5 | 0.0 | 10737.4 | 4295.8 | 294912 / 688128 | 6.711e+07 |
| 32768 | 1.611e+10 | 3.436e+10 | 4.510e+10 | 1.213 | 12884.9 | 0.0 | 21474.8 | 8590.8 | 294912 / 688128 | 1.342e+08 |

Dynamic (Ds = D, s = x), D = 1024:

| T | fwd flops | bwd U | bwd Cw | bwd C | total Cw/U | total C/U | retained U MB | retained Cw MB | retained C MB | bwd peak U MB | bwd peak Cw MB | bwd peak C MB | halo fwd = bwd, P=4 / P=8 (scalars) | activations per shard P=8 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 1024 | 6.888e+10 | 1.377e+11 | 1.378e+11 | 2.066e+11 | 1.001 | 1.333 | 234.9 | 134.2 | 0.0 | 369.2 | 243.5 | 126.1 | 73728 / 172032 | 1.049e+06 |
| 2048 | 1.378e+11 | 2.754e+11 | 2.757e+11 | 4.132e+11 | 1.001 | 1.333 | 469.8 | 268.4 | 0.0 | 738.3 | 444.8 | 193.2 | 73728 / 172032 | 2.097e+06 |
| 4096 | 2.755e+11 | 5.509e+11 | 5.513e+11 | 8.263e+11 | 1.001 | 1.333 | 939.5 | 536.9 | 0.0 | 1476.5 | 847.5 | 327.4 | 73728 / 172032 | 4.194e+06 |
| 8192 | 5.510e+11 | 1.102e+12 | 1.103e+12 | 1.653e+12 | 1.001 | 1.333 | 1879.0 | 1073.7 | 0.0 | 2952.9 | 1652.8 | 595.8 | 73728 / 172032 | 8.389e+06 |
| 16384 | 1.102e+12 | 2.203e+12 | 2.205e+12 | 3.305e+12 | 1.001 | 1.333 | 3758.1 | 2147.5 | 0.0 | 5905.7 | 3263.4 | 1132.7 | 73728 / 172032 | 1.678e+07 |
| 32768 | 2.204e+12 | 4.407e+12 | 4.411e+12 | 6.611e+12 | 1.001 | 1.333 | 7516.2 | 4295.0 | 0.0 | 11811.3 | 6484.6 | 2206.4 | 73728 / 172032 | 3.355e+07 |

Dynamic, D = 4096:

| T | fwd flops | bwd U | bwd Cw | bwd C | total Cw/U | total C/U | retained U MB | retained Cw MB | retained C MB | bwd peak U MB | bwd peak Cw MB | bwd peak C MB | halo fwd = bwd, P=4 / P=8 (scalars) | activations per shard P=8 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 1024 | 1.100e+12 | 2.200e+12 | 2.201e+12 | 3.301e+12 | 1.000 | 1.333 | 939.5 | 536.9 | 0.0 | 1476.8 | 1175.3 | 705.6 | 294912 / 688128 | 4.194e+06 |
| 2048 | 2.200e+12 | 4.400e+12 | 4.402e+12 | 6.601e+12 | 1.000 | 1.333 | 1879.0 | 1073.7 | 0.0 | 2953.2 | 1980.6 | 974.0 | 294912 / 688128 | 8.389e+06 |
| 4096 | 4.401e+12 | 8.801e+12 | 8.804e+12 | 1.320e+13 | 1.000 | 1.333 | 3758.1 | 2147.5 | 0.0 | 5906.0 | 3591.3 | 1510.9 | 294912 / 688128 | 1.678e+07 |
| 8192 | 8.801e+12 | 1.760e+13 | 1.761e+13 | 2.641e+13 | 1.000 | 1.333 | 7516.2 | 4295.0 | 0.0 | 11811.6 | 6812.5 | 2584.6 | 294912 / 688128 | 3.355e+07 |
| 16384 | 1.760e+13 | 3.520e+13 | 3.522e+13 | 5.281e+13 | 1.000 | 1.333 | 15032.4 | 8589.9 | 0.0 | 23622.7 | 13254.9 | 4732.1 | 294912 / 688128 | 6.711e+07 |
| 32768 | 3.520e+13 | 7.040e+13 | 7.043e+13 | 1.056e+14 | 1.000 | 1.333 | 30064.8 | 17179.9 | 0.0 | 47245.0 | 26139.8 | 9027.1 | 294912 / 688128 | 1.342e+08 |

K dependence (T = 1024 and 32768; ratios are T-independent up to per-call terms):

| filter | D | K | T | total F(or C)/U flops | Cw/U | retained U MB | retained Cw MB | bwd peak U MB | bwd peak F/C MB | halo P=8 |
|---|---|---|---|---|---|---|---|---|---|---|
| static | 1024 | 3 | 1024 | 1.195 | - | 100.7 | - | 167.8 | 67.3 | 114688 |
| static | 1024 | 3 | 32768 | 1.195 | - | 3221.2 | - | 5368.7 | 2147.6 | 114688 |
| static | 1024 | 4 | 1024 | 1.213 | - | 100.7 | - | 167.8 | 67.3 | 172032 |
| static | 1024 | 4 | 32768 | 1.213 | - | 3221.2 | - | 5368.7 | 2147.7 | 172032 |
| static | 1024 | 5 | 1024 | 1.226 | - | 100.7 | - | 167.8 | 67.4 | 229376 |
| static | 1024 | 5 | 32768 | 1.226 | - | 3221.2 | - | 5368.7 | 2147.8 | 229376 |
| static | 4096 | 3 | 1024 | 1.195 | - | 402.7 | - | 671.1 | 269.0 | 458752 |
| static | 4096 | 3 | 32768 | 1.195 | - | 12884.9 | - | 21474.8 | 8590.5 | 458752 |
| static | 4096 | 4 | 1024 | 1.213 | - | 402.7 | - | 671.1 | 269.3 | 688128 |
| static | 4096 | 4 | 32768 | 1.213 | - | 12884.9 | - | 21474.8 | 8590.8 | 688128 |
| static | 4096 | 5 | 1024 | 1.226 | - | 402.7 | - | 671.1 | 269.6 | 917504 |
| static | 4096 | 5 | 32768 | 1.226 | - | 12884.9 | - | 21474.8 | 8591.1 | 917504 |
| dynamic | 1024 | 3 | 1024 | 1.333 | 1.001 | 201.3 | 100.7 | 302.1 | 113.4 | 114688 |
| dynamic | 1024 | 3 | 32768 | 1.333 | 1.001 | 6442.5 | 3221.2 | 9663.7 | 2193.8 | 114688 |
| dynamic | 1024 | 4 | 1024 | 1.333 | 1.001 | 234.9 | 134.2 | 369.2 | 126.1 | 172032 |
| dynamic | 1024 | 4 | 32768 | 1.333 | 1.001 | 7516.2 | 4295.0 | 11811.3 | 2206.4 | 172032 |
| dynamic | 1024 | 5 | 1024 | 1.333 | 1.001 | 268.4 | 167.8 | 436.3 | 138.7 | 229376 |
| dynamic | 1024 | 5 | 32768 | 1.333 | 1.001 | 8589.9 | 5368.7 | 13958.8 | 2219.1 | 229376 |
| dynamic | 4096 | 3 | 1024 | 1.333 | 1.000 | 805.3 | 402.7 | 1208.2 | 604.6 | 458752 |
| dynamic | 4096 | 3 | 32768 | 1.333 | 1.000 | 25769.8 | 12884.9 | 38655.0 | 8926.1 | 458752 |
| dynamic | 4096 | 4 | 1024 | 1.333 | 1.000 | 939.5 | 536.9 | 1476.8 | 705.6 | 688128 |
| dynamic | 4096 | 4 | 32768 | 1.333 | 1.000 | 30064.8 | 17179.9 | 47245.0 | 9027.1 | 688128 |
| dynamic | 4096 | 5 | 1024 | 1.333 | 1.000 | 1073.7 | 671.1 | 1745.4 | 806.5 | 917504 |
| dynamic | 4096 | 5 | 32768 | 1.333 | 1.000 | 34359.7 | 21474.8 | 55835.1 | 9128.0 | 917504 |

## 4. A3 measurements — where each scheme loses

Machine: Xeon Platinum 8488C (KVM), 1 thread, g++ 13.3 `-O3 -march=native -ffast-math -fopenmp` (exp vectorised
via libmvec), OpenBLAS 0.3.34 single-threaded (190 GFLOP/s binary32 GEMM, 16 GB/s copy bandwidth measured).
Buffers pre-faulted and reused (caching allocator); medians of 5 with the schemes interleaved round-robin in each
repetition; host load average 8–9 from other agents, run-to-run variation up to ~10 % (repeated runs `name#k`).
[MEASURED]

| config (binary32, 1 thread) | scheme | fwd ms | bwd ms | total / U |
|---|---|---|---|---|
| S-cache-B1-T1k-D1k-K4 | U | 4.9 | 4.6 | 1.000 |
| S-cache-B1-T1k-D1k-K4 | S | 2.9 | 3.1 | 0.626 |
| S-cache-B1-T1k-D1k-K4 | F | 1.4 | 2.9 | 0.457 |
| S-cache-B1-T1k-D1k-K4 | C128 | 1.5 | 3.2 | 0.499 |
| S-B8-T1k-D1k-K3 | U | 25.0 | 41.3 | 1.000 |
| S-B8-T1k-D1k-K3 | S | 16.8 | 27.6 | 0.670 |
| S-B8-T1k-D1k-K3 | F | 13.2 | 23.1 | 0.549 |
| S-B8-T1k-D1k-K3 | C128 | 13.4 | 23.6 | 0.559 |
| S-B8-T1k-D1k-K4 | U | 25.4 | 42.7 | 1.000 |
| S-B8-T1k-D1k-K4 | S | 17.4 | 28.5 | 0.676 |
| S-B8-T1k-D1k-K4 | F | 14.0 | 27.2 | 0.608 |
| S-B8-T1k-D1k-K4 | C128 | 14.3 | 27.9 | 0.620 |
| S-B8-T1k-D1k-K5 | U | 25.4 | 43.9 | 1.000 |
| S-B8-T1k-D1k-K5 | S | 18.2 | 30.0 | 0.695 |
| S-B8-T1k-D1k-K5 | F | 14.9 | 29.9 | 0.647 |
| S-B8-T1k-D1k-K5 | C128 | 14.9 | 30.0 | 0.648 |
| S-B8-T4k-D1k-K4 | U | 102.2 | 172.6 | 1.000 |
| S-B8-T4k-D1k-K4 | S | 70.0 | 115.5 | 0.675 |
| S-B8-T4k-D1k-K4 | F | 55.8 | 102.5 | 0.576 |
| S-B8-T4k-D1k-K4 | C128 | 56.9 | 105.1 | 0.590 |
| S-B8-T1k-D4k-K4 | U | 107.2 | 172.4 | 1.000 |
| S-B8-T1k-D4k-K4 | S | 72.7 | 112.4 | 0.661 |
| S-B8-T1k-D4k-K4 | F | 56.7 | 109.0 | 0.592 |
| S-B8-T1k-D4k-K4 | C128 | 57.1 | 118.6 | 0.627 |
| S-B2-T16k-D1k-K4 | U | 101.6 | 170.7 | 1.000 |
| S-B2-T16k-D1k-K4 | S | 69.8 | 116.5 | 0.685 |
| S-B2-T16k-D1k-K4 | F | 56.7 | 106.3 | 0.599 |
| S-B2-T16k-D1k-K4 | C128 | 59.8 | 115.7 | 0.647 |
| Dy-B4-T1k-D512-K4 | U | 63.7 | 118.5 | 1.000 |
| Dy-B4-T1k-D512-K4 | F | 455.8 | 1199.1 | 9.041 |
| Dy-B4-T1k-D512-K4 | C16 | 74.5 | 199.3 | 1.497 |
| Dy-B4-T1k-D512-K4 | C128 | 53.7 | 163.0 | 1.185 |
| Dy-B4-T1k-D512-K4 | C512 | 54.1 | 166.7 | 1.206 |
| Dy-B4-T1k-D512-K4 | Cw128 | 59.1 | 110.5 | 0.928 |
| Dy-B4-T4k-D512-K4 | U | 253.7 | 494.3 | 1.000 |
| Dy-B4-T4k-D512-K4 | C128 | 211.4 | 618.5 | 1.121 |
| Dy-B4-T4k-D512-K4 | Cw128 | 233.4 | 449.4 | 0.923 |
| Dy-B8-T1k-D1k-K4 | U | 398.4 | 826.9 | 1.000 |
| Dy-B8-T1k-D1k-K4 | C128 | 390.3 | 1220.1 | 1.325 |
| Dy-B8-T1k-D1k-K4 | Cw128 | 401.8 | 854.8 | 1.026 |
| Dy-B8-T1k-D1k-K4-chunks | U | 392.4 | 919.3 | 1.000 |
| Dy-B8-T1k-D1k-K4-chunks | Cw32 | 451.4 | 972.8 | 1.085 |
| Dy-B8-T1k-D1k-K4-chunks | Cw512 | 408.0 | 833.8 | 0.950 |
| Dy-B8-T1k-D1k-K4-chunks | C512 | 389.7 | 1193.7 | 1.211 |
| Dy-B8-T1k-D1k-K4-guard#1 | U | 392.0 | 854.3 | 1.000 |
| Dy-B8-T1k-D1k-K4-guard#1 | Cw512 | 424.1 | 859.1 | 1.019 |
| Dy-B8-T1k-D1k-K4-guard#1 | C512 | 389.2 | 1197.3 | 1.264 |
| Dy-B8-T1k-D1k-K4-guard#2 | U | 393.8 | 831.2 | 1.000 |
| Dy-B8-T1k-D1k-K4-guard#2 | Cw512 | 412.4 | 826.4 | 1.009 |
| Dy-B8-T1k-D1k-K4-guard#2 | C512 | 391.0 | 1202.4 | 1.298 |
| Dy-B4-T1k-D512-K4-guard#1 | U | 64.6 | 121.3 | 1.000 |
| Dy-B4-T1k-D512-K4-guard#1 | Cw1024 | 59.8 | 117.2 | 0.948 |
| Dy-B4-T1k-D512-K4-guard#1 | C1024 | 54.8 | 166.0 | 1.182 |
| S-cache-B1-T1k-D1k-K4#2 | U | 5.1 | 5.0 | 1.000 |
| S-cache-B1-T1k-D1k-K4#2 | S | 3.1 | 3.5 | 0.643 |
| S-cache-B1-T1k-D1k-K4#2 | F | 1.6 | 3.1 | 0.454 |
| S-cache-B1-T1k-D1k-K4#2 | C128 | 1.6 | 3.4 | 0.485 |
| S-B8-T1k-D1k-K4#2 | U | 25.8 | 42.8 | 1.000 |
| S-B8-T1k-D1k-K4#2 | S | 17.3 | 29.0 | 0.675 |
| S-B8-T1k-D1k-K4#2 | F | 14.2 | 26.8 | 0.598 |
| S-B8-T1k-D1k-K4#2 | C128 | 14.3 | 27.4 | 0.609 |

Ratios pooled over repeated runs:

| config | scheme: min-max of total/U over runs |
|---|---|
| S-cache-B1-T1k-D1k-K4 | S 0.626-0.643 (2); F 0.454-0.457 (2); C128 0.485-0.499 (2) |
| S-B8-T1k-D1k-K3 | S 0.670-0.670 (1); F 0.549-0.549 (1); C128 0.559-0.559 (1) |
| S-B8-T1k-D1k-K4 | S 0.675-0.676 (2); F 0.598-0.608 (2); C128 0.609-0.620 (2) |
| S-B8-T1k-D1k-K5 | S 0.695-0.695 (1); F 0.647-0.647 (1); C128 0.648-0.648 (1) |
| S-B8-T4k-D1k-K4 | S 0.675-0.675 (1); F 0.576-0.576 (1); C128 0.590-0.590 (1) |
| S-B8-T1k-D4k-K4 | S 0.661-0.661 (1); F 0.592-0.592 (1); C128 0.627-0.627 (1) |
| S-B2-T16k-D1k-K4 | S 0.685-0.685 (1); F 0.599-0.599 (1); C128 0.647-0.647 (1) |
| Dy-B4-T1k-D512-K4 | F 9.041-9.041 (1); C16 1.497-1.497 (1); C128 1.185-1.185 (1); C512 1.206-1.206 (1); Cw128 0.928-0.928 (1); Cw1024 0.948-0.948 (1); C1024 1.182-1.182 (1) |
| Dy-B4-T4k-D512-K4 | C128 1.121-1.121 (1); Cw128 0.923-0.923 (1) |
| Dy-B8-T1k-D1k-K4 | C128 1.325-1.325 (1); Cw128 1.026-1.026 (1); Cw32 1.085-1.085 (1); Cw512 0.950-1.019 (3); C512 1.211-1.298 (3) |

Traffic check (array-pass model × measured time): U and S run at 10–12 GB/s (bandwidth-bound, near the 16 GB/s copy
rate), F/C at 6–8 GB/s (exp/compute-bound) — consistent with F winning by moving 8 instead of 14/23 arrays:

| config | scheme | array passes/elem (model) | ns/elem | implied GB/s |
|---|---|---|---|---|
| S-cache-B1-T1k-D1k-K4 | U | 23 | 9.08 | 10.1 |
| S-cache-B1-T1k-D1k-K4 | S | 14 | 5.68 | 9.9 |
| S-cache-B1-T1k-D1k-K4 | F | 8 | 4.15 | 7.7 |
| S-cache-B1-T1k-D1k-K4 | C128 | 8 | 4.53 | 7.1 |
| S-B8-T1k-D1k-K3 | U | 23 | 7.90 | 11.6 |
| S-B8-T1k-D1k-K3 | S | 14 | 5.29 | 10.6 |
| S-B8-T1k-D1k-K3 | F | 8 | 4.33 | 7.4 |
| S-B8-T1k-D1k-K3 | C128 | 8 | 4.41 | 7.3 |
| S-B8-T1k-D1k-K4 | U | 23 | 8.10 | 11.4 |
| S-B8-T1k-D1k-K4 | S | 14 | 5.47 | 10.2 |
| S-B8-T1k-D1k-K4 | F | 8 | 4.92 | 6.5 |
| S-B8-T1k-D1k-K4 | C128 | 8 | 5.03 | 6.4 |
| S-B8-T1k-D1k-K5 | U | 23 | 8.27 | 11.1 |
| S-B8-T1k-D1k-K5 | S | 14 | 5.75 | 9.7 |
| S-B8-T1k-D1k-K5 | F | 8 | 5.35 | 6.0 |
| S-B8-T1k-D1k-K5 | C128 | 8 | 5.36 | 6.0 |
| S-B8-T4k-D1k-K4 | U | 23 | 8.19 | 11.2 |
| S-B8-T4k-D1k-K4 | S | 14 | 5.53 | 10.1 |
| S-B8-T4k-D1k-K4 | F | 8 | 4.72 | 6.8 |
| S-B8-T4k-D1k-K4 | C128 | 8 | 4.83 | 6.6 |
| S-B8-T1k-D4k-K4 | U | 23 | 8.34 | 11.0 |
| S-B8-T1k-D4k-K4 | S | 14 | 5.52 | 10.2 |
| S-B8-T1k-D4k-K4 | F | 8 | 4.94 | 6.5 |
| S-B8-T1k-D4k-K4 | C128 | 8 | 5.23 | 6.1 |
| S-B2-T16k-D1k-K4 | U | 23 | 8.11 | 11.3 |
| S-B2-T16k-D1k-K4 | S | 14 | 5.55 | 10.1 |
| S-B2-T16k-D1k-K4 | F | 8 | 4.86 | 6.6 |
| S-B2-T16k-D1k-K4 | C128 | 8 | 5.25 | 6.1 |
| S-cache-B1-T1k-D1k-K4#2 | U | 23 | 9.78 | 9.4 |
| S-cache-B1-T1k-D1k-K4#2 | S | 14 | 6.29 | 8.9 |
| S-cache-B1-T1k-D1k-K4#2 | F | 8 | 4.44 | 7.2 |
| S-cache-B1-T1k-D1k-K4#2 | C128 | 8 | 4.74 | 6.8 |
| S-B8-T1k-D1k-K4#2 | U | 23 | 8.17 | 11.3 |
| S-B8-T1k-D1k-K4#2 | S | 14 | 5.52 | 10.1 |
| S-B8-T1k-D1k-K4#2 | F | 8 | 4.89 | 6.5 |
| S-B8-T1k-D1k-K4#2 | C128 | 8 | 4.98 | 6.4 |

Where each scheme loses [MEASURED unless marked]:

* **U** loses everywhere for the static filter (1.55–2.2 × F); for the dynamic filter it is the time baseline but
  has the largest footprint ((K+3)E kept, (2K+3)E backward peak).
* **S** loses to F everywhere (F/S 0.71–0.93): storing v, a, g costs more traffic than recomputing them.
* **F (static)** never loses in total; its backward is at parity with S at K = 5 (0.997). [CONJECTURED] for K ≥ 6
  (outside the brief's range) or where exp is cheap relative to bandwidth, F's backward becomes slower than S's;
  F still wins the total while the forward saving (3 fewer arrays written per element) exceeds that deficit.
* **C (static)** is 0–9 % slower than F single-threaded (per-chunk rings, fix-up pass, call overhead); its point is
  parallel chunks / context parallelism, not measured here.
* **F (dynamic, token-streamed)** loses 9.0 × (per-token GEMM reads the whole W_f per token per pass).
* **C (dynamic)** loses 1.12–1.33 × (projection recomputed; model 1.333 × in flops); C16 loses 1.50 × (small GEMMs).
* **Cw** ties U (0.92–1.03 × over 7 runs; 3 of them ≥ 1.0 at D = 1024) and loses with small chunks (Cw32 1.085 ×):
  each chunk reads/writes W̄_f (K·D·Ds) and reads W_f, an overhead ≈ 3 b π/(4 β · rows) of the GEMM time
  (≈ 57/rows here) [model, consistent with the trend 32 → 128 → 512].

## 5. Crossover guard (zero regression at T = 1024)

* **static**: always fused (F; C when chunks run in parallel): retained 0 vs 3*Bt*T*D*b, 8 array passes per element vs 14 (S, store-fused) and 23 (U, op-by-op), (2K+2) extra flops per element in the backward.  Measured never slower: F/U 0.454-0.647, F/S 0.707-0.931 over 9 interleaved runs (T = 1024..16384, D = 1024/4096, K = 3/4/5, incl. the cache-resident Bt = 1 case).  The backward alone is at parity with S at K = 5 (F_bwd/S_bwd up to 0.997): recompute stops paying in the backward for K >~ 5 on this CPU; the forward (1 written array instead of 4) carries the total.  Roofline t = max(f/pi, m/beta): F is slower than S iff f_F/pi > m_S/beta, i.e. machine balance pi/beta < f_F/m_S = (8K+26+4c_e)/(14 b) flop/byte (~2.1 at K = 4, b = 4, c_e = 15 flop-equivalents per exp); this CPU kernel runs F at 6-8 GB/s (compute-bound) and S/U at 10-12 GB/s (bandwidth-bound).
* **dynamic**: U iff its peak backward (2K+3)*Bt*T*D*b fits the budget (zero regression by construction, T = 1024: 369 MB at Bt = 8, D = 1024, K = 4); else Cw with chunk rows Bt*L >= 4096 (retained K*Bt*T*D*b, peak (K+2)*Bt*T*D*b + O(Bt*L*K*D); measured 0.93-1.02 x U); else C (nothing retained; projection recomputed: +2*K*D*Ds flops per token, measured 1.12-1.33 x U).  Never the token-streamed F (per-token GEMM re-reads W_f, 9.0 x U measured at D = 512).

[PROVED] for the dynamic rule: at any T where U's peak fits, U is chosen, so there is no regression against U by
construction; at T = 1024 (Bt = 8, D = 1024, K = 4) U needs 369 MB, i.e. any budget ≥ 369 MB keeps U. Example with
a 4 GB per-layer budget (Bt = 8, D = 1024, K = 4, b = 4): U for T ≤ 8192, Cw for T = 16384, C for T = 32768.
For the static rule the zero-regression statement at T = 1024 is [MEASURED] (F/U ≤ 0.647, F/S ≤ 0.931 at T = 1024,
Bt = 8, K = 3/4/5; ≤ 0.457 / ≤ 0.73 at Bt = 1), not proved for other machines: by the roofline t = max(f/π, m/β), F
is slower than S only if π/β < f_F/m_S = (8K+26+4c_e)/(14b) ≈ 2.1 flop/byte (K = 4, b = 4, c_e ≈ 15
flop-equivalents per exp) — below the balance of current CPUs (single core ≈ 6–20) and GPUs (≈ 50–300).

## 6. Branched prefixes and radix trees

Algorithm (`a3_tree.py`, fused kernels per edge): forward in topological order, state(child) = last K−1 rows (and
segment ids) of [state(parent); tokens(parent)] — (K−1)·D copies per edge regardless of edge lengths (a state that
reaches back across several short edges is built incrementally, never by walking ancestors); backward in reverse
topological order, ring(parent) at entry = Σ_children roll(final ring(child), ℓ_parent mod (K−1)) — (K−1)·D adds per
non-root edge; the parent's own backward carries the part of the children's cotangent that lies below its first
token into its own final ring, so reach across short edges costs nothing extra.

[PROVED] Tree evaluation equals flattening every root-to-leaf path, with prefix cotangents summed over branches: the
output at token t depends only on the K−1 preceding rows of its (unique) root path and their segment ids, identical
in the tree and in every path through t; the flattened loss Σ_π⟨ȳ^π, y^π⟩ composed with the copy map x ↦ (x^π)_π is
the tree loss with ȳ_t = Σ_{π∋t} ȳ^π_t, and the chain rule through a copy map sums the cotangents of the copies
(parameters: shared by all paths, gradients sum). The ring merge computes exactly these sums, edge by edge.
[VERIFIED] tree evaluation (fused kernels per edge, incremental states, ring merges) vs flattened paths: 72 random radix trees (K 3/4/5, static/dynamic, act x gate, segment boundaries inside edges and at edge starts, edges shorter than K-1 with state reach up to 3 edges): max abs err 2.8e-14; gather counts = model: True

Star trees (prefix P, B branches of length L_b, D = 1024, K = 4, scheme F flops; retained bytes of U shown to
indicate activation memory):

| filter | P | B | L_b | tokens tree/flat | flops tree/flat (F) | gather copies fwd = merge adds bwd | retained U tree MB | retained U flat MB |
|---|---|---|---|---|---|---|---|---|
| static | 1024 | 2 | 1 | 0.5005 | 0.4962 | 6144 | 12.6 | 25.2 |
| static | 1024 | 2 | 2 | 0.5010 | 0.4967 | 6144 | 12.6 | 25.2 |
| static | 1024 | 2 | 64 | 0.5294 | 0.5251 | 6144 | 14.2 | 26.7 |
| static | 1024 | 2 | 1024 | 0.7500 | 0.7467 | 6144 | 37.7 | 50.3 |
| static | 1024 | 4 | 1 | 0.2507 | 0.2475 | 12288 | 12.6 | 50.4 |
| static | 1024 | 4 | 2 | 0.2515 | 0.2482 | 12288 | 12.7 | 50.4 |
| static | 1024 | 4 | 64 | 0.2941 | 0.2906 | 12288 | 15.7 | 53.5 |
| static | 1024 | 4 | 1024 | 0.6250 | 0.6209 | 12288 | 62.9 | 100.7 |
| static | 1024 | 8 | 1 | 0.1259 | 0.1240 | 24576 | 12.7 | 100.8 |
| static | 1024 | 8 | 2 | 0.1267 | 0.1248 | 24576 | 12.8 | 100.9 |
| static | 1024 | 8 | 64 | 0.1765 | 0.1740 | 24576 | 18.9 | 107.0 |
| static | 1024 | 8 | 1024 | 0.5625 | 0.5582 | 24576 | 113.2 | 201.3 |
| static | 1024 | 16 | 1 | 0.0634 | 0.0624 | 49152 | 12.8 | 201.5 |
| static | 1024 | 16 | 2 | 0.0643 | 0.0633 | 49152 | 13.0 | 201.7 |
| static | 1024 | 16 | 64 | 0.1176 | 0.1159 | 49152 | 25.2 | 213.9 |
| static | 1024 | 16 | 1024 | 0.5312 | 0.5269 | 49152 | 213.9 | 402.7 |
| static | 32768 | 2 | 1 | 0.5000 | 0.4957 | 6144 | 402.7 | 805.3 |
| static | 32768 | 2 | 2 | 0.5000 | 0.4957 | 6144 | 402.7 | 805.4 |
| static | 32768 | 2 | 64 | 0.5010 | 0.4966 | 6144 | 404.2 | 806.9 |
| static | 32768 | 2 | 1024 | 0.5152 | 0.5108 | 6144 | 427.8 | 830.5 |
| static | 32768 | 4 | 1 | 0.2500 | 0.2468 | 12288 | 402.7 | 1610.7 |
| static | 32768 | 4 | 2 | 0.2500 | 0.2468 | 12288 | 402.8 | 1610.7 |
| static | 32768 | 4 | 64 | 0.2515 | 0.2482 | 12288 | 405.8 | 1613.8 |
| static | 32768 | 4 | 1024 | 0.2727 | 0.2693 | 12288 | 453.0 | 1660.9 |
| static | 32768 | 8 | 1 | 0.1250 | 0.1231 | 24576 | 402.8 | 3221.3 |
| static | 32768 | 8 | 2 | 0.1251 | 0.1232 | 24576 | 402.8 | 3221.4 |
| static | 32768 | 8 | 64 | 0.1267 | 0.1248 | 24576 | 408.9 | 3227.5 |
| static | 32768 | 8 | 1024 | 0.1515 | 0.1493 | 24576 | 503.3 | 3321.9 |
| static | 32768 | 16 | 1 | 0.0625 | 0.0615 | 49152 | 402.8 | 6442.6 |
| static | 32768 | 16 | 2 | 0.0626 | 0.0615 | 49152 | 403.0 | 6442.8 |
| static | 32768 | 16 | 64 | 0.0643 | 0.0633 | 49152 | 415.2 | 6455.0 |
| static | 32768 | 16 | 1024 | 0.0909 | 0.0895 | 49152 | 604.0 | 6643.8 |
| dynamic | 1024 | 2 | 1 | 0.5005 | 0.5004 | 6144 | 29.4 | 58.8 |
| dynamic | 1024 | 2 | 2 | 0.5010 | 0.5009 | 6144 | 29.5 | 58.8 |
| dynamic | 1024 | 2 | 64 | 0.5294 | 0.5294 | 6144 | 33.0 | 62.4 |
| dynamic | 1024 | 2 | 1024 | 0.7500 | 0.7500 | 6144 | 88.1 | 117.4 |
| dynamic | 1024 | 4 | 1 | 0.2507 | 0.2507 | 12288 | 29.5 | 117.6 |
| dynamic | 1024 | 4 | 2 | 0.2515 | 0.2514 | 12288 | 29.6 | 117.7 |
| dynamic | 1024 | 4 | 64 | 0.2941 | 0.2941 | 12288 | 36.7 | 124.8 |
| dynamic | 1024 | 4 | 1024 | 0.6250 | 0.6250 | 12288 | 146.8 | 234.9 |
| dynamic | 1024 | 8 | 1 | 0.1259 | 0.1258 | 24576 | 29.6 | 235.1 |
| dynamic | 1024 | 8 | 2 | 0.1267 | 0.1267 | 24576 | 29.8 | 235.3 |
| dynamic | 1024 | 8 | 64 | 0.1765 | 0.1764 | 24576 | 44.0 | 249.6 |
| dynamic | 1024 | 8 | 1024 | 0.5625 | 0.5625 | 24576 | 264.2 | 469.8 |
| dynamic | 1024 | 16 | 1 | 0.0634 | 0.0634 | 49152 | 29.8 | 470.2 |
| dynamic | 1024 | 16 | 2 | 0.0643 | 0.0643 | 49152 | 30.3 | 470.7 |
| dynamic | 1024 | 16 | 64 | 0.1176 | 0.1176 | 49152 | 58.7 | 499.1 |
| dynamic | 1024 | 16 | 1024 | 0.5312 | 0.5312 | 49152 | 499.1 | 939.5 |
| dynamic | 32768 | 2 | 1 | 0.5000 | 0.5000 | 6144 | 939.6 | 1879.1 |
| dynamic | 32768 | 2 | 2 | 0.5000 | 0.5000 | 6144 | 939.6 | 1879.2 |
| dynamic | 32768 | 2 | 64 | 0.5010 | 0.5010 | 6144 | 943.2 | 1882.7 |
| dynamic | 32768 | 2 | 1024 | 0.5152 | 0.5151 | 6144 | 998.2 | 1937.8 |
| dynamic | 32768 | 4 | 1 | 0.2500 | 0.2500 | 12288 | 939.6 | 3758.2 |
| dynamic | 32768 | 4 | 2 | 0.2500 | 0.2500 | 12288 | 939.8 | 3758.3 |
| dynamic | 32768 | 4 | 64 | 0.2515 | 0.2515 | 12288 | 946.9 | 3765.4 |
| dynamic | 32768 | 4 | 1024 | 0.2727 | 0.2727 | 12288 | 1057.0 | 3875.5 |
| dynamic | 32768 | 8 | 1 | 0.1250 | 0.1250 | 24576 | 939.8 | 7516.4 |
| dynamic | 32768 | 8 | 2 | 0.1251 | 0.1250 | 24576 | 940.0 | 7516.7 |
| dynamic | 32768 | 8 | 64 | 0.1267 | 0.1267 | 24576 | 954.2 | 7530.9 |
| dynamic | 32768 | 8 | 1024 | 0.1515 | 0.1515 | 24576 | 1174.4 | 7751.1 |
| dynamic | 32768 | 16 | 1 | 0.0625 | 0.0625 | 49152 | 940.0 | 15032.8 |
| dynamic | 32768 | 16 | 2 | 0.0626 | 0.0626 | 49152 | 940.4 | 15033.3 |
| dynamic | 32768 | 16 | 64 | 0.0643 | 0.0643 | 49152 | 968.9 | 15061.7 |
| dynamic | 32768 | 16 | 1024 | 0.0909 | 0.0909 | 49152 | 1409.3 | 15502.1 |

Random radix trees (≤ 200 edges, depth ≤ 8, root 16–4096 tokens, up to 4 children, edge length < K−1 with
probability P(short), else 1 + Geometric(1/128); 40 trees per row; D = 1024):

| K | P(short edge) | filter | trees | mean edges | mean leaves | frac edges < K-1 | state reach max / mean (edges) | tokens tree/flat (median) | flops tree/flat median / max | merge adds share max |
|---|---|---|---|---|---|---|---|---|---|---|
| 3 | 0.0 | static | 40 | 170.9 | 101.9 | 0.000 | 1 / 1.00 | 0.1111 | 0.1092 / 0.5315 | 3.51e-04 |
| 3 | 0.0 | dynamic | 40 | 170.9 | 101.9 | 0.000 | 1 / 1.00 | 0.1111 | 0.1111 / 0.5365 | 6.99e-07 |
| 3 | 0.5 | static | 40 | 178.3 | 106.7 | 0.496 | 2 / 1.48 | 0.0649 | 0.0637 / 0.6902 | 7.31e-04 |
| 3 | 0.5 | dynamic | 40 | 178.3 | 106.7 | 0.496 | 2 / 1.48 | 0.0649 | 0.0649 / 0.6943 | 1.46e-06 |
| 3 | 0.9 | static | 40 | 193.1 | 116.0 | 0.893 | 2 / 1.88 | 0.0187 | 0.0183 / 0.2383 | 4.23e-03 |
| 3 | 0.9 | dynamic | 40 | 193.1 | 116.0 | 0.893 | 2 / 1.88 | 0.0187 | 0.0187 / 0.2409 | 8.45e-06 |
| 4 | 0.0 | static | 40 | 189.1 | 113.0 | 0.008 | 2 / 1.01 | 0.0766 | 0.0754 / 0.6016 | 4.59e-04 |
| 4 | 0.0 | dynamic | 40 | 189.1 | 113.0 | 0.008 | 2 / 1.01 | 0.0766 | 0.0766 / 0.6057 | 7.98e-07 |
| 4 | 0.5 | static | 40 | 185.2 | 111.2 | 0.497 | 3 / 1.53 | 0.0511 | 0.0503 / 0.5418 | 1.02e-03 |
| 4 | 0.5 | dynamic | 40 | 185.2 | 111.2 | 0.497 | 3 / 1.53 | 0.0511 | 0.0511 / 0.5460 | 1.77e-06 |
| 4 | 0.9 | static | 40 | 185.7 | 111.0 | 0.877 | 3 / 2.03 | 0.0222 | 0.0219 / 0.4999 | 4.29e-03 |
| 4 | 0.9 | dynamic | 40 | 185.7 | 111.0 | 0.877 | 3 / 2.03 | 0.0222 | 0.0222 / 0.5042 | 7.47e-06 |
| 5 | 0.0 | static | 40 | 177.3 | 106.8 | 0.017 | 2 / 1.02 | 0.0865 | 0.0854 / 0.5931 | 5.74e-04 |
| 5 | 0.0 | dynamic | 40 | 177.3 | 106.8 | 0.017 | 2 / 1.02 | 0.0865 | 0.0865 / 0.5968 | 9.09e-07 |
| 5 | 0.5 | static | 40 | 190.2 | 114.6 | 0.491 | 4 / 1.53 | 0.0550 | 0.0543 / 0.5163 | 1.02e-03 |
| 5 | 0.5 | dynamic | 40 | 190.2 | 114.6 | 0.491 | 4 / 1.53 | 0.0550 | 0.0550 / 0.5201 | 1.62e-06 |
| 5 | 0.9 | static | 40 | 183.0 | 109.0 | 0.870 | 4 / 2.05 | 0.0188 | 0.0186 / 0.5636 | 7.00e-03 |
| 5 | 0.9 | dynamic | 40 | 183.0 | 109.0 | 0.870 | 4 / 2.05 | 0.0188 | 0.0188 / 0.5672 | 1.12e-05 |

Where the tree loses — no sharing (one path of 1024 tokens cut into edges of length ℓ):

| filter | K | edge length | edges | flops tree/flat | state moves per token / D | kernel calls tree vs flat | state reach max |
|---|---|---|---|---|---|---|---|
| static | 3 | 1 | 1024 | 1.0408 | 1.998 | 1024 vs 1 | 2 |
| static | 3 | 2 | 512 | 1.0204 | 0.998 | 512 vs 1 | 1 |
| static | 3 | 3 | 341 | 1.0136 | 0.664 | 341 vs 1 | 1 |
| static | 3 | 4 | 256 | 1.0102 | 0.498 | 256 vs 1 | 1 |
| static | 3 | 8 | 128 | 1.0051 | 0.248 | 128 vs 1 | 1 |
| static | 3 | 64 | 16 | 1.0006 | 0.029 | 16 vs 1 | 1 |
| static | 3 | 1024 | 1 | 1.0000 | 0.000 | 1 vs 1 | 0 |
| static | 4 | 1 | 1024 | 1.0526 | 2.997 | 1024 vs 1 | 3 |
| static | 4 | 2 | 512 | 1.0263 | 1.497 | 512 vs 1 | 2 |
| static | 4 | 3 | 341 | 1.0175 | 0.996 | 341 vs 1 | 1 |
| static | 4 | 4 | 256 | 1.0131 | 0.747 | 256 vs 1 | 1 |
| static | 4 | 8 | 128 | 1.0065 | 0.372 | 128 vs 1 | 1 |
| static | 4 | 64 | 16 | 1.0008 | 0.044 | 16 vs 1 | 1 |
| static | 4 | 1024 | 1 | 1.0000 | 0.000 | 1 vs 1 | 0 |
| static | 5 | 1 | 1024 | 1.0615 | 3.996 | 1024 vs 1 | 4 |
| static | 5 | 2 | 512 | 1.0307 | 1.996 | 512 vs 1 | 2 |
| static | 5 | 3 | 341 | 1.0205 | 1.328 | 341 vs 1 | 2 |
| static | 5 | 4 | 256 | 1.0153 | 0.996 | 256 vs 1 | 1 |
| static | 5 | 8 | 128 | 1.0076 | 0.496 | 128 vs 1 | 1 |
| static | 5 | 64 | 16 | 1.0009 | 0.059 | 16 vs 1 | 1 |
| static | 5 | 1024 | 1 | 1.0000 | 0.000 | 1 vs 1 | 0 |
| dynamic | 3 | 1 | 1024 | 1.0001 | 1.998 | 1024 vs 1 | 2 |
| dynamic | 3 | 2 | 512 | 1.0000 | 0.998 | 512 vs 1 | 1 |
| dynamic | 3 | 3 | 341 | 1.0000 | 0.664 | 341 vs 1 | 1 |
| dynamic | 3 | 4 | 256 | 1.0000 | 0.498 | 256 vs 1 | 1 |
| dynamic | 3 | 8 | 128 | 1.0000 | 0.248 | 128 vs 1 | 1 |
| dynamic | 3 | 64 | 16 | 1.0000 | 0.029 | 16 vs 1 | 1 |
| dynamic | 3 | 1024 | 1 | 1.0000 | 0.000 | 1 vs 1 | 0 |
| dynamic | 4 | 1 | 1024 | 1.0001 | 2.997 | 1024 vs 1 | 3 |
| dynamic | 4 | 2 | 512 | 1.0000 | 1.497 | 512 vs 1 | 2 |
| dynamic | 4 | 3 | 341 | 1.0000 | 0.996 | 341 vs 1 | 1 |
| dynamic | 4 | 4 | 256 | 1.0000 | 0.747 | 256 vs 1 | 1 |
| dynamic | 4 | 8 | 128 | 1.0000 | 0.372 | 128 vs 1 | 1 |
| dynamic | 4 | 64 | 16 | 1.0000 | 0.044 | 16 vs 1 | 1 |
| dynamic | 4 | 1024 | 1 | 1.0000 | 0.000 | 1 vs 1 | 0 |
| dynamic | 5 | 1 | 1024 | 1.0001 | 3.996 | 1024 vs 1 | 4 |
| dynamic | 5 | 2 | 512 | 1.0000 | 1.996 | 512 vs 1 | 2 |
| dynamic | 5 | 3 | 341 | 1.0000 | 1.328 | 341 vs 1 | 2 |
| dynamic | 5 | 4 | 256 | 1.0000 | 0.996 | 256 vs 1 | 1 |
| dynamic | 5 | 8 | 128 | 1.0000 | 0.496 | 128 vs 1 | 1 |
| dynamic | 5 | 64 | 16 | 1.0000 | 0.059 | 16 vs 1 | 1 |
| dynamic | 5 | 1024 | 1 | 1.0000 | 0.000 | 1 vs 1 | 0 |

[PROVED] tree/flat flops = (tokens_tree·c + (n_e−1)(K−1)D) / (tokens_flat·c + Σ_t (n_paths(t)−1)·D +
(#paths−1)·|θ|) with c the per-token cost and n_e the number of edges (`tree_counts`); the boundary-state traffic is
(n_e−1)(K−1)·D copies + the same number of adds, i.e. (K−1)·D/ℓ_e per token of an edge of length ℓ_e — it matters
only for ℓ_e ≲ K−1 without sharing.

## 7. D2: (K+1)-bucket streaming monoid vs dense teacher logits

Setting as D1 (student u = W0 h + B(A h) + b, M × d with d = 1024, r = 16; dense teacher d_q = 1024). Paths:
top-K streaming (forward: Z_tail = Σ_{j∉I} e^{x_j−τ} accumulated directly + gather x_I; backward: recompute x
block-wise, x̄_j = α e^{x_j−τ} for j ∉ I with α = 1/Z − ε/Z_tail, x̄_i = p_i − q_i on I; membership by merging with
the sorted index list), dense-local (teacher GEMM in place), dense-wire (teacher logits shipped/stored).
Sharded coordinates: one all-reduce of the K+1 bucket statistics per row (each shard fills its Z_tail part and the
x_i it owns); afterwards every shard forms the 2 broadcast scalars (1/Z, α) itself — no extra backward round.

[VERIFIED] binary64 streaming/sharded implementation vs the closed-form bucket loss/gradient and complex step;
instrumented passes, block visits, collective scalars and workspace equal the model (`d2_model.py`):

| M | K | P | blk | loss rel err | grad max abs err | complex-step rel | passes | block visits = model | collective = model | workspace = model |
|---|---|---|---|---|---|---|---|---|---|---|
| 5000 | 32 | 1 | 1000 | 3.8e-16 | 4.5e-17 | 6.0e-16 | 2 | 10 = | 0 = | 1098 = |
| 5000 | 32 | 4 | 1000 | 2.5e-16 | 2.8e-16 | 2.4e-16 | 2 | 16 = | 198 = | 1098 = |
| 20000 | 64 | 8 | 1000 | 8.3e-16 | 3.9e-16 | 6.3e-16 | 2 | 48 = | 910 = | 1194 = |
| 4097 | 128 | 3 | 1000 | 3.4e-16 | 6.9e-18 | 0.0e+00 | 2 | 12 = | 516 = | 1386 = |

Wire and collectives (per N rows; oracle = int32 index + binary32 value + 1 binary32 scalar; dense = bf16 logits;
collectives = ring all-reduce, total scalars on all links):

| M | K | N | oracle MB (int32 idx + f32 val + 1) | dense bf16 MB | dense/oracle | collective scalars P=4: topK / dense D1 | P=8: topK / dense | oracle->shards (P=8) | dense logits->shards |
|---|---|---|---|---|---|---|---|---|---|
| 32768 | 32 | 1024 | 0.27 | 67.1 | 252 | 2.028e+05 / 1.843e+04 | 4.731e+05 / 4.301e+04 | 7.373e+04 | 3.355e+07 |
| 32768 | 32 | 32768 | 8.52 | 2147.5 | 252 | 6.488e+06 / 5.898e+05 | 1.514e+07 / 1.376e+06 | 2.359e+06 | 1.074e+09 |
| 32768 | 64 | 1024 | 0.53 | 67.1 | 127 | 3.994e+05 / 1.843e+04 | 9.318e+05 / 4.301e+04 | 1.393e+05 | 3.355e+07 |
| 32768 | 64 | 32768 | 16.91 | 2147.5 | 127 | 1.278e+07 / 5.898e+05 | 2.982e+07 / 1.376e+06 | 4.456e+06 | 1.074e+09 |
| 32768 | 128 | 1024 | 1.05 | 67.1 | 64 | 7.926e+05 / 1.843e+04 | 1.849e+06 / 4.301e+04 | 2.703e+05 | 3.355e+07 |
| 32768 | 128 | 32768 | 33.69 | 2147.5 | 64 | 2.536e+07 / 5.898e+05 | 5.918e+07 / 1.376e+06 | 8.651e+06 | 1.074e+09 |
| 262144 | 32 | 1024 | 0.27 | 536.9 | 2016 | 2.028e+05 / 1.843e+04 | 4.731e+05 / 4.301e+04 | 7.373e+04 | 2.684e+08 |
| 262144 | 32 | 32768 | 8.52 | 17179.9 | 2016 | 6.488e+06 / 5.898e+05 | 1.514e+07 / 1.376e+06 | 2.359e+06 | 8.590e+09 |
| 262144 | 64 | 1024 | 0.53 | 536.9 | 1016 | 3.994e+05 / 1.843e+04 | 9.318e+05 / 4.301e+04 | 1.393e+05 | 2.684e+08 |
| 262144 | 64 | 32768 | 16.91 | 17179.9 | 1016 | 1.278e+07 / 5.898e+05 | 2.982e+07 / 1.376e+06 | 4.456e+06 | 8.590e+09 |
| 262144 | 128 | 1024 | 1.05 | 536.9 | 510 | 7.926e+05 / 1.843e+04 | 1.849e+06 / 4.301e+04 | 2.703e+05 | 2.684e+08 |
| 262144 | 128 | 32768 | 33.69 | 17179.9 | 510 | 2.536e+07 / 5.898e+05 | 5.918e+07 / 1.376e+06 | 8.651e+06 | 8.590e+09 |

Student-side work and workspace (K = 64; multiply-adds per D1 §7; workspace per row 4(blk + 3K + 2) bytes for top-K
vs 4(2·blk + 3) for dense streaming, blk = 4096):

| M | K | N | madds topK-stream | topK-mat | dense-wire-stream | dense-local-stream | dense-local-mat | exps topK-stream / dense-stream | workspace MB topK-stream / dense-stream / dense teacher logits materialised |
|---|---|---|---|---|---|---|---|---|---|
| 32768 | 64 | 1024 | 1.396e+11 | 1.047e+11 | 1.396e+11 | 2.084e+11 | 1.391e+11 | 6.711e+07 / 1.342e+08 | 17.57 / 33.6 / 134 |
| 32768 | 64 | 2048 | 2.793e+11 | 2.095e+11 | 2.793e+11 | 4.167e+11 | 2.782e+11 | 1.342e+08 / 2.684e+08 | 35.14 / 67.1 / 268 |
| 32768 | 64 | 4096 | 5.585e+11 | 4.190e+11 | 5.585e+11 | 8.334e+11 | 5.564e+11 | 2.684e+08 / 5.369e+08 | 70.29 / 134.3 / 537 |
| 32768 | 64 | 8192 | 1.117e+12 | 8.379e+11 | 1.117e+12 | 1.667e+12 | 1.113e+12 | 5.369e+08 / 1.074e+09 | 140.57 / 268.5 / 1074 |
| 32768 | 64 | 16384 | 2.234e+12 | 1.676e+12 | 2.234e+12 | 3.334e+12 | 2.226e+12 | 1.074e+09 / 2.147e+09 | 281.15 / 537.1 / 2147 |
| 32768 | 64 | 32768 | 4.468e+12 | 3.352e+12 | 4.468e+12 | 6.667e+12 | 4.451e+12 | 2.147e+09 / 4.295e+09 | 562.30 / 1074.1 / 4295 |
| 262144 | 64 | 1024 | 1.117e+12 | 8.376e+11 | 1.117e+12 | 1.666e+12 | 1.112e+12 | 5.369e+08 / 1.074e+09 | 17.57 / 33.6 / 1074 |
| 262144 | 64 | 2048 | 2.233e+12 | 1.675e+12 | 2.233e+12 | 3.333e+12 | 2.225e+12 | 1.074e+09 / 2.147e+09 | 35.14 / 67.1 / 2147 |
| 262144 | 64 | 4096 | 4.467e+12 | 3.350e+12 | 4.467e+12 | 6.666e+12 | 4.450e+12 | 2.147e+09 / 4.295e+09 | 70.29 / 134.3 / 4295 |
| 262144 | 64 | 8192 | 8.934e+12 | 6.701e+12 | 8.934e+12 | 1.333e+13 | 8.900e+12 | 4.295e+09 / 8.590e+09 | 140.57 / 268.5 / 8590 |
| 262144 | 64 | 16384 | 1.787e+13 | 1.340e+13 | 1.787e+13 | 2.666e+13 | 1.780e+13 | 8.590e+09 / 1.718e+10 | 281.15 / 537.1 / 17180 |
| 262144 | 64 | 32768 | 3.574e+13 | 2.680e+13 | 3.574e+13 | 5.333e+13 | 3.560e+13 | 1.718e+10 / 3.436e+10 | 562.30 / 1074.1 / 34360 |

**Guard** [PROVED as a dominance statement over the counted resources; exactness side from theo-d2]:
Compare at EQUAL student strategy (materialised vs streaming is D1's guard).  Use the dense path iff (a) exactness is required for the row (oracle tail mass eps_row > eps_tol: the (K+1)-bucket loss and gradient differ from the exact ones by O(eps), see theo-d2) -- per row: the oracle can send full logits for exactly those rows -- or (b) the teacher runs co-located with the student shards (teacher logits produced in local memory: dense then needs k = 3 collective scalars per row vs K+1, no top-K selection, and is exact).  Otherwise (teacher remote / offline / cached) use top-K: wire 2K+1 vs M scalars per row (x127..x4033 fewer; bytes 8K+4 vs 2M with bf16 logits), the same student multiply-adds as dense logits read from the wire (and N*M*d_q fewer per teacher pass than a local teacher GEMM), half the exps (2M vs 4M per row streaming, M vs 2M materialised), workspace 4(blk+3K+2) vs 4(2 blk+3) bytes per row; its only extra cost is 2(P-1)(K-2) collective scalars per row when the coordinates are sharded (0.07-5.4 % of the M teacher logits per row that dense-wire would ship, P in {4, 8}, K in {32..128}, M in {32768, 262144}).  Every term is linear in N, so the decision at N = 1024 is the decision at every N: zero regression at N = 1024 against the dense baseline whenever (a)/(b) select it, and no counted resource worse except those collective scalars otherwise.  Caveat: top-K streaming vs DENSE MATERIALISED (different student strategy) costs M*r more multiply-adds per row (+0.4%: the student logits are recomputed in the backward) -- that is the D1 streaming-vs-materialised trade, not a top-K cost.  Softcap shift: e^{x - tau} needs no running max while tau <= 43 (binary32: e^{-2 tau} stays normal); otherwise carry a running max: K+2 statistics.

## 8. Not done / caveats

* All timings are single-thread CPU; no GPU numbers; the 2-thread / parallel-chunk speedup of C was not measured
  (shared cores).
* The A2 composition (conv window + SSM state as the combined boundary state, brief item (v)) was not costed here.
* Masked taps reduce flops (each masked tap saves 2 forward + 2K-type backward flops); tables are worst case.
* The tree evaluation was verified in binary64 and costed by counters; its wall time (per-edge call overhead for
  very short edges) was not measured.
