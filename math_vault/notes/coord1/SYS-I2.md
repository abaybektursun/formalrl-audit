# SYS-I2: varlen (CSR) compaction cost model, length-distribution savings and guard calibration (agent sys-i2)

Every table below is produced from the JSON files by `scratch/coord1/sys-i2/make_tables.py`. This file is
`make_tables.py --render SYS-I2.template.md SYS-I2.md`, so no number was copied by hand.
Scripts, data and logs are in `/workspace/claude-work/scratch/coord1/sys-i2/`.
Labels: **[PROVED]** (argument given), **[VERIFIED]** (checked numerically: script, inputs, seed), **[MEASURED]** (wall
time on this machine: Xeon 8488C, 1 thread, medians of 5), **[MODEL]** (output of the stated cost model with stated
constants; not a measurement), **[CONJECTURED]**.

| file | content |
|---|---|
| `cost_model.py` | exact counters: tiles P0/P1/V1/V2/V3, chunks, rows; per-layer FLOP/byte specs; gather/scatter and all-to-all bytes; self-check against a brute-force mask |
| `xcheck_impl.py` | V3 counter vs `impl/i2_varlen_compaction.attention_tiles` (imported read-only) |
| `sweep.py` → `sweep_table.json` | 6 length distributions × Tmax × N × {static, dynamic padding}, R = 128 seeded batches per cell |
| `gs_kern.cpp`, `gs_bench.py` → `gs_bench.json` | gather/scatter (numpy and C++ memcpy loops, g++ -O3 -march=native), GEMM and MLP layer timings |
| `guard.py` → `guard_table.json` | roofline time model; exact worst-case attention over all batches; break-even pad ratio r* |
| `guard_sens.py` → `guard_sens.json` | r* sensitivity to packed-kernel efficiency loss η and to launch cost |
| `guard_mc.py` → `guard_mc.json` | guard decisions on 290,304 sampled batch × config evaluations (regressions, missed gains, time savings) |
| `make_tables.py` | renders every table / this report |

## 0. Summary

* **Savings track the pad ratio, not Σ L².** In every stack considered (pure attention, 1:3 and 1:7 attention:SSD
  hybrids, pure SSD, each with SwiGLU MLPs, H ∈ {2048, …, 6656}), per-token GEMMs dominate training FLOPs up to Tmax = 32768.
  The realised training-FLOP saving of packing is therefore r = pad_ratio plus a small attention bonus. That bonus is
  −0.001…+0.045 for the 1:3 hybrid and up to +0.12 for the pure-attention stack (Tmax = 32768, H = 2048)
  ([MODEL], exact counts, §2). The attention core on its own saves more (the 1 − Σ L²/(B Tpad²) effect: 0.56–0.67 for
  uniform lengths, 0.96–0.99 for RL-like tails), but it carries little weight in the total.
* **The "45–65 % of masked-padding FLOPs" claim** holds only for some distribution and padding-policy combinations
  (table T_claim):
  - Inside the range: uniform and SFT-like lognormal lengths padded to a fixed Tmax (0.48–0.56), and dynamic padding
    (pad to the batch maximum) when B ≥ 16 (0.47–0.54; B = 8 gives 0.41–0.47).
  - An underestimate: heavy-tailed lengths (chat, RL, geometric) at 0.73–0.95 with static padding, and one long + many
    short at up to 0.94.
  - An overestimate: dynamic padding with B ≤ 4 (uniform/SFT 0.20–0.40), and exactly 0 for B = 1.
  Read as "fraction of the padding waste recovered", packing recovers 0.96–1.00 of it. All-to-all bytes (expert-parallel
  dispatch/combine, Ulysses context parallel) shrink by exactly r [PROVED: linear in rows]. Ring/zigzag context
  parallel loses up to 0.05 to the per-segment 2·CP alignment (short segments, small B).
* **Guard.** With the recommended integration (pack once at the token-id level), the worst-case break-even pad ratio
  over every batch with a given (B, Tpad, T_tot) is r* ≤ 0.016 for all production shapes [MODEL, worst case exact,
  §3.1]. It stays ≤ 0.043 even if the packed attention and scan kernels are 10 % slower than the padded ones.
  So **0.05 is safe for N ≥ 4096**. At N ∈ {1024, 2048} it is not safe if GEMM time is quantised to 128-row M tiles:
  then r* = 128/N (0.125 and 0.0625), and a 0.05 guard regresses by up to 0.35–1.1 % [MODEL]. **Recommended guard:
  pack iff `N_pad − T_tot ≥ max(0.05·N_pad, 128)`** (at least one full 128-row GEMM tile of padding removed). On the
  Monte Carlo set it produced 0 regressions out of 290,304 evaluations, against 720 with the plain 0.05 guard (worst
  −0.75 %). A dense batch (pad_ratio = 0, including N = 1024) never packs under either guard. The cost is one host-side
  comparison of lengths the collator already knows, with no device synchronisation.
* **Gather/scatter is not the issue when packing is hoisted.** Measured on this CPU, the best gather+scatter costs
  387 ns per padded token (H = 2048, bf16 rows), which is 7.2e−4 of ONE binary32 MLP layer [MEASURED]. On the H100-class
  roofline model, hidden-state gather+scatter (forward + backward, N = 8192, r = 0.5) costs 0.13–0.43 % of ONE 1:3 hybrid
  block, for H = 6656 down to 2048 [MODEL]. numpy fancy indexing, as used in `impl/i2_varlen_compaction.pack/unpack`,
  is slow:
  - Gather `np.take`/`x[rows]`: 3.9–8.9 GB/s, against 13.7–27.8 GB/s for per-segment slice copies (2.8–4.0× faster).
  - Scatter `np.zeros` + `out[rows] = y`: 6.4–10.3 GB/s, against 12.4–25.7 GB/s for slices (1.9–2.7× faster).
  - C++ memcpy runs: 12.8–28.2 GB/s [MEASURED].
* **Where packing does not pay** (§4):
  - Unpad/repad around each attention layer only, with padded linear layers (HF-style). The break-even pad ratio is
    0.02–0.63 and falls as Tpad grows.
  - Hidden-state gather/scatter around a single block at small N (r* up to 0.083).
  - Near-dense batches.
  - Tiny dynamic batches, where the GEMMs are weight-bandwidth-bound.
  - Global block-diagonal tiling: it can do MORE attention work than padding [PROVED, counterexample L = (65, 64),
    Tpad = 128: 3 tiles vs 2].
  - The impl's schedule (global query tiles, per-segment key anchoring, "V3") does 0–14 % more attention tile work than
    per-segment tiling (V1) on multi-segment batches, and also loses to padding on the same counterexample.

## 1. Exact cost model

### 1.1 Layers (per token unless stated; FLOP = one multiply or one add, so a MAC is 2 FLOP; activations and weights in (1,8,7), 2 B)
* **Attention** (n_q = H/D query heads, GQA group 4 so n_kv·D = H/4):
  - Projections: 5H² FLOP/token (QKV 3H², O 2H²).
  - Core: 4·BM·BN·H FLOP per executed tile (QKᵀ + PV over all heads) and BM·BN·n_q exps.
  - HBM traffic: K/V tile loads of 2·BN·(H/4)·2 B per executed tile; Q-in, O-out and lse-out per query tile.
  - D cancels from the FLOPs (n_q·D = H). It enters only the exp count, lse bytes and kernel efficiency [PROVED].
* **SSD layer** (Mamba-2 type: d_in = 2H, P = 64, h = d_in/P heads, N = 128, G = 8 groups):
  - in_proj H → 2d_in + 2GN + h, out_proj d_in → H.
  - K = 4 depthwise conv over d_in + 2GN channels.
  - Scan per chunk (C = 128): 2C²(GN + hP) + 4ChNP + 2hNP FLOP and h·C(C+1)/2 exps. Chunk states in binary32
    (h·N·P·4 B, 4 passes: K1 write, K2 read+write, K3 read).
* **MLP**: SwiGLU, F = 8H/3 rounded to 128, 6HF FLOP/token.
* **Training multipliers** (backward/forward): GEMM 2, FlashAttention-style core 2.5, scan 2, conv 2; backward bytes
  2× forward.
* **Stacks per block**: `attn` = 1 attention + 1 MLP; `ssd` = 1 SSD + 1 MLP; `hyb13` = 1 attention + 3 SSD + 4 MLP;
  `hyb17` = 1 attention + 7 SSD + 8 MLP.

| H | F (SwiGLU) | attn lin FLOP/tok | attn GFLOP/tile | SSD lin FLOP/tok | conv FLOP/tok | scan MFLOP/tok | MLP FLOP/tok | act bytes/tok (attn+SSD+MLP) | weights MiB (attn+SSD+2 MLP) | scan state B/tok |
|---|---|---|---|---|---|---|---|---|---|---|
| 2048 | 5504 | 5.00 H² | 0.134 | 14.06 H² | 49,152 | 3.42 | 16.12 H² | 199,424.0 | 205 | 65,536 |
| 2880 | 7680 | 5.00 H² | 0.189 | 13.48 H² | 62,464 | 4.70 | 16.00 H² | 273,064.0 | 399 | 92,160 |
| 4096 | 10880 | 5.00 H² | 0.268 | 13.06 H² | 81,920 | 6.57 | 15.94 H² | 380,928.0 | 799 | 131,072 |
| 6656 | 17792 | 5.00 H² | 0.436 | 12.68 H² | 122,880 | 10.51 | 16.04 H² | 610,112.0 | 2102 | 212,992 |

### 1.2 Schemes and tile counts (BM = BN = 128, chunk C = 128) [PROVED unless marked]
* **P0, padded with masked padding:** B·n_T(n_T+1)/2 causal tiles, n_T = ⌈Tpad/128⌉; B·⌈Tpad/C⌉ scan chunks;
  B·Tpad GEMM rows.
* **P1, padded layout with length-aware attention and scan** (FlashAttention `seqused`): attention tiles as in V1,
  but every per-token kernel still runs on B·Tpad rows.
* **V1, per-segment tiling** (FlashAttention `cu_seqlens`): Σ_b n_b(n_b+1)/2 with n_b = ⌈L_b/128⌉.
  **V1 ≤ P0**, because n_b ≤ n_T.
* **V2, global tiling** of the packed stream with a block-diagonal mask. Query tile i runs exactly the key tiles
  j ∈ [⌊start(seg(128 i))/128⌋, ⌊last_i/128⌋].
  - Why the interval is exact: a tile j in the interval holds either a key k′ ≥ start(seg(128i)) with k′ ≤ 128i,
    which pairs with row 128i of the same segment, or a key k′ > 128i that is itself a row of tile i (the diagonal
    pair). Any key to the left of the interval precedes the start of every segment present in tile i.
    [VERIFIED: equals the brute-force "tile holds a nonzero mask entry" count on 3000 random cases with
    bm, bn ∈ {1, 2, 3, 4, 8, 16}, zero-length segments included, `cost_model.py`, seed 0.]
  - V2 can exceed P0. **Counterexample:** L = (65, 64), Tpad = 128 gives P0 = 2 tiles and V2 = 3, at pad_ratio 0.496.
  - Bound: V2 ≤ V1 + Σ_b(n_b + 1). Every executed tile contains a valid pair of some segment b, and segment b's pairs
    touch at most t_b(t_b+1)/2 tiles, with t_b ≤ n_b + 1 query tiles.
* **V3, the impl schedule** (`impl/i2_varlen_compaction.attention_tiles`): global query tiles, plus key tiles anchored
  at each segment's start for every segment present in the query tile.
  - For BM = BN, segment b costs V1_b if its offset mod 128 keeps it within n_b query tiles, otherwise V1_b + n_b.
    So V1 ≤ V3 ≤ V1 + Σ n_b.
  - [VERIFIED: the V3 counter equals the impl's visited-tile count on 2000 random cases, `xcheck_impl.py`, seed 7.]
  - Same counterexample: V3 = 3 > P0 = 2.
* **VB = min(V1, V2)** is computable on the host from cu_seqlens in O(B + T/128). It never exceeds P0 and is the
  recommended schedule.
* **Scan:** global chunking ⌈T/C⌉ ≤ per-segment Σ⌈L_b/C⌉ ≤ B⌈Tpad/C⌉, since ⌈Σx⌉ ≤ Σ⌈x⌉. A straddling chunk does
  full work, with resets through the L-mask and decay vectors (A8). The waste is at most one chunk per batch, not per
  segment.
* **Conv:** T rows plus a (K−1)-row halo per 128-row tile.
* **GEMMs:** T rows, ⌈T/128⌉ M-tiles.
* **Consequence:** under VB tiling with global scan chunks, every component's packed FLOP count is ≤ its P0 count, for
  every batch.
* **Metadata:**
  - cu_seqlens: (B+1)·4 B. Segment ids and positions: 2·T·4 B.
  - Per-program SRAM: 8 B for V1, (BM+BN)·4 = 1 KiB of segment ids for V2,
    i.e. 1 KiB of 192 KiB, and no data-dependent host branch is involved.

### 1.3 Gather/scatter and all-to-all bytes
Forward bytes; the backward pass moves the same amount, because the adjoint of an injective row gather is a
zero-filled scatter and vice versa [PROVED].
* **A, pack token ids:** int32 ids, positions and segment ids. The loss runs on the packed rows, so there is no
  hidden-state pass.
* **B, hidden states once around the stack:** gather reads and writes T rows; scatter reads T rows and writes all
  N_pad rows, because the padding is zero-filled. Total (3T + N_pad)·H·2 B. **Note:** `impl/i2 cost()` uses 4T·H·2 B,
  which undercounts the scatter's zero fill by (N_pad − T)·H·2 B (4T vs 5T at r = 0.5; 4T vs 13T at r = 0.9).
* **C, per attention layer** (HF-style unpad/repad): q, k, v gathered (H + 2H/4 columns), o scattered.

| H | Np (r = 0.5) | A: token-id packing MiB | B: hidden-state gather+scatter MiB | C: per-attention-layer MiB | one hyb13 block fwd activation MiB (padded) |
|---|---|---|---|---|---|
| 2048 | 1024 | 0.010 | 10.0 | 12.0 | 621 |
| 2048 | 8192 | 0.078 | 80.0 | 96.0 | 4966 |
| 2048 | 32768 | 0.313 | 320.1 | 384.1 | 19864 |
| 2880 | 1024 | 0.010 | 14.1 | 16.9 | 851 |
| 2880 | 8192 | 0.078 | 112.5 | 135.0 | 6805 |
| 2880 | 32768 | 0.313 | 450.1 | 540.1 | 27220 |
| 4096 | 1024 | 0.010 | 20.0 | 24.0 | 1188 |
| 4096 | 8192 | 0.078 | 160.0 | 192.0 | 9500 |
| 4096 | 32768 | 0.313 | 640.1 | 768.1 | 38000 |
| 6656 | 1024 | 0.010 | 32.5 | 39.0 | 1905 |
| 6656 | 8192 | 0.078 | 260.0 | 312.0 | 15240 |
| 6656 | 32768 | 0.313 | 1040.1 | 1248.1 | 60958 |

All-to-all per token per layer, P = 8 ranks, uniform routing:
* EP dispatch + combine: 2K·H·2 B·(P−1)/P.
* Ulysses: (2H + 2H/4)·2 B·(P−1)/P.
* Ring KV: 2·(H/4)·2 B·(P−1).

The saving is 1 − (packed rows)/(padded rows). Packed rows are aligned to P globally (EP, Ulysses) or to 2P per
segment (zigzag). This assumes padded tokens are routed and exchanged, which is the default when no mask is applied.
If a framework already drops padded tokens before routing, the EP saving is 0.

| H | EP dispatch+combine K=2 (B/token/layer, P=8) | K=4 | K=8 | Ulysses CP (q,k,v,o) | ring CP (KV, P-1 hops) |
|---|---|---|---|---|---|
| 2048 | 14,336 | 28,672 | 57,344 | 8,960 | 14,336 |
| 2880 | 20,160 | 40,320 | 80,640 | 12,600 | 20,160 |
| 4096 | 28,672 | 57,344 | 114,688 | 17,920 | 28,672 |
| 6656 | 46,592 | 93,184 | 186,368 | 29,120 | 46,592 |

## 2. Length distributions and realised savings
Distributions, all clipped to [1, Tmax]. The parameters are assumptions, chosen against the cited figures:
* `uniform`: U{1..Tmax}.
* `ln_sft`: lognormal, median 0.4·Tmax, σ = 0.6. Static pad ratio ≈ 0.5, matching "padding up to 50 % of tokens" in
  Krell et al. 2021, arXiv 2107.02027.
* `ln_chat`: lognormal, median Tmax/8, σ = 1.0. Short-heavy with a long tail, as NeMo's documentation describes
  fine-tuning sets. The parameters are an assumption.
* `ln_rl`: lognormal, median Tmax/28, σ = 1.15. RL rollouts with a longest-to-median ratio of 25–32× under a 16k cap
  (RollPacker, arXiv 2509.21009), using σ = ln 28 / z_{1−1/512}.
* `geometric`: mean Tmax/4.
* `one_long`: one row of Tmax plus B − 1 rows from U{1..Tmax/16}.

Grid and policies:
* N (padded token budget B·Tmax) and Tmax both range over {1024 … 32768}, with B = N/Tmax.
* Static policy: pad to Tmax. Dynamic policy: pad to max_b L_b.
* 128 batches per cell, seeded by `default_rng([dist, Tmax, N])`.
* All savings are exact counts of the §1 model, averaged over the batches [MODEL].

**Summary over cells with B ≥ 2** (min–max over the cell means). Columns: training-FLOP saving vs P0 for each stack
(H = 4096); "waste recovered" = (P0 − VB)/(P0 − element-exact work); bytes = forward HBM bytes including weights:

| dist | padding | cells (B≥2) | pad_ratio r | attn tile saving (VB) | train-FLOP saving attn | hyb13 | ssd | waste recovered (hyb13) | fwd HBM-bytes saving (hyb13) | EP/Ulysses a2a bytes | ring-zigzag CP=8 bytes |
|---|---|---|---|---|---|---|---|---|---|---|---|
| uniform | static | 15 | 0.48–0.52 | 0.56–0.67 | 0.48–0.57 | 0.48–0.53 | 0.48–0.52 | 1.00–1.00 | 0.31–0.52 | 0.48–0.52 | 0.47–0.52 |
| uniform | dynamic | 15 | 0.24–0.48 | 0.30–0.61 | 0.24–0.48 | 0.24–0.48 | 0.24–0.48 | 0.98–1.00 | 0.13–0.47 | 0.24–0.48 | 0.23–0.47 |
| ln_sft | static | 15 | 0.53–0.56 | 0.64–0.74 | 0.54–0.60 | 0.53–0.56 | 0.53–0.56 | 0.99–1.00 | 0.35–0.55 | 0.53–0.56 | 0.53–0.56 |
| ln_sft | dynamic | 15 | 0.20–0.54 | 0.27–0.67 | 0.20–0.54 | 0.20–0.54 | 0.20–0.54 | 0.96–1.00 | 0.11–0.52 | 0.20–0.54 | 0.20–0.53 |
| ln_chat | static | 15 | 0.78–0.83 | 0.87–0.92 | 0.79–0.83 | 0.79–0.83 | 0.78–0.83 | 1.00–1.00 | 0.54–0.79 | 0.78–0.83 | 0.78–0.82 |
| ln_chat | dynamic | 15 | 0.26–0.76 | 0.33–0.83 | 0.27–0.76 | 0.26–0.76 | 0.26–0.76 | 0.97–1.00 | 0.09–0.73 | 0.26–0.76 | 0.26–0.75 |
| ln_rl | static | 15 | 0.93–0.94 | 0.96–0.99 | 0.93–0.95 | 0.93–0.94 | 0.93–0.94 | 1.00–1.00 | 0.60–0.91 | 0.93–0.94 | 0.92–0.94 |
| ln_rl | dynamic | 15 | 0.29–0.81 | 0.35–0.82 | 0.29–0.81 | 0.29–0.81 | 0.29–0.81 | 0.96–1.00 | 0.07–0.75 | 0.29–0.81 | 0.27–0.79 |
| geometric | static | 15 | 0.75–0.77 | 0.84–0.90 | 0.75–0.81 | 0.75–0.78 | 0.75–0.77 | 1.00–1.00 | 0.49–0.77 | 0.75–0.77 | 0.75–0.77 |
| geometric | dynamic | 15 | 0.29–0.72 | 0.36–0.80 | 0.30–0.72 | 0.29–0.72 | 0.29–0.72 | 0.98–1.00 | 0.13–0.69 | 0.29–0.72 | 0.29–0.71 |
| one_long | static | 15 | 0.48–0.94 | 0.49–0.95 | 0.48–0.94 | 0.48–0.94 | 0.48–0.94 | 1.00–1.00 | 0.31–0.91 | 0.48–0.94 | 0.48–0.93 |
| one_long | dynamic | 15 | 0.48–0.94 | 0.49–0.95 | 0.48–0.94 | 0.48–0.94 | 0.48–0.94 | 1.00–1.00 | 0.31–0.91 | 0.48–0.94 | 0.48–0.93 |

Single-sequence batches (B = 1, static padding); with dynamic padding B = 1 gives r = 0:

| dist | r (B = 1, static Tmax) | train-FLOP saving hyb13 H=4096 | attn H=2048 |
|---|---|---|---|
| uniform | 0.48–0.53 | 0.48–0.54 | 0.49–0.61 |
| ln_sft | 0.51–0.57 | 0.52–0.60 | 0.54–0.69 |
| ln_chat | 0.79–0.82 | 0.79–0.83 | 0.81–0.89 |
| ln_rl | 0.91–0.94 | 0.91–0.95 | 0.92–0.97 |
| geometric | 0.70–0.80 | 0.73–0.80 | 0.77–0.84 |
| one_long | 0.00–0.00 | 0.00–0.00 | 0.00–0.00 |

Detail at Tmax = 4096, N = 32768 (B = 8), static padding. P1 is the padded layout with length-aware attention.
Tile efficiency is useful pairs divided by computed tile entries:

| dist | r [p05, p95] | attn P1 | attn V1 | attn V2 | tile eff P0 | tile eff VB | scan (global) | attn-stack H=2048 | attn-stack H=6656 | hyb13 H=4096 | hyb13 vs P1 | bytes hyb13 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| uniform | 0.504 [0.34, 0.67] | 0.653 | 0.653 | 0.640 | 0.317 | 0.910 | 0.503 | 0.532 | 0.514 | 0.507 | 0.498 | 0.494 |
| ln_sft | 0.534 [0.39, 0.67] | 0.700 | 0.700 | 0.687 | 0.273 | 0.904 | 0.532 | 0.565 | 0.545 | 0.537 | 0.528 | 0.523 |
| ln_chat | 0.808 [0.67, 0.90] | 0.911 | 0.911 | 0.906 | 0.077 | 0.809 | 0.806 | 0.827 | 0.815 | 0.810 | 0.805 | 0.786 |
| ln_rl | 0.929 [0.86, 0.97] | 0.980 | 0.980 | 0.978 | 0.015 | 0.600 | 0.927 | 0.939 | 0.932 | 0.930 | 0.928 | 0.901 |
| geometric | 0.751 [0.62, 0.86] | 0.872 | 0.872 | 0.866 | 0.113 | 0.855 | 0.749 | 0.774 | 0.759 | 0.754 | 0.748 | 0.732 |
| one_long | 0.846 [0.84, 0.86] | 0.872 | 0.872 | 0.865 | 0.122 | 0.953 | 0.844 | 0.851 | 0.848 | 0.846 | 0.842 | 0.820 |

Same, Tmax = 1024, N = 32768 (B = 32), static:

| dist | r [p05, p95] | attn P1 | attn V1 | attn V2 | tile eff P0 | tile eff VB | scan (global) | attn-stack H=2048 | attn-stack H=6656 | hyb13 H=4096 | hyb13 vs P1 | bytes hyb13 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| uniform | 0.493 [0.41, 0.58] | 0.575 | 0.575 | 0.528 | 0.303 | 0.712 | 0.490 | 0.497 | 0.494 | 0.493 | 0.489 | 0.476 |
| ln_sft | 0.542 [0.48, 0.62] | 0.656 | 0.656 | 0.607 | 0.241 | 0.698 | 0.540 | 0.548 | 0.544 | 0.542 | 0.538 | 0.524 |
| ln_chat | 0.807 [0.75, 0.86] | 0.878 | 0.878 | 0.865 | 0.070 | 0.551 | 0.805 | 0.811 | 0.809 | 0.808 | 0.805 | 0.781 |
| ln_rl | 0.933 [0.90, 0.96] | 0.955 | 0.955 | 0.963 | 0.013 | 0.304 | 0.931 | 0.935 | 0.933 | 0.933 | 0.932 | 0.902 |
| geometric | 0.756 [0.68, 0.82] | 0.838 | 0.838 | 0.819 | 0.099 | 0.599 | 0.754 | 0.761 | 0.758 | 0.757 | 0.754 | 0.732 |
| one_long | 0.938 [0.93, 0.94] | 0.942 | 0.942 | 0.949 | 0.029 | 0.565 | 0.936 | 0.938 | 0.938 | 0.938 | 0.937 | 0.907 |

Same as the first, dynamic padding:

| dist | r [p05, p95] | attn P1 | attn V1 | attn V2 | tile eff P0 | tile eff VB | scan (global) | attn-stack H=2048 | attn-stack H=6656 | hyb13 H=4096 | hyb13 vs P1 | bytes hyb13 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| uniform | 0.441 [0.27, 0.61] | 0.578 | 0.578 | 0.561 | 0.385 | 0.910 | 0.448 | 0.465 | 0.450 | 0.444 | 0.435 | 0.432 |
| ln_sft | 0.462 [0.31, 0.60] | 0.618 | 0.618 | 0.601 | 0.345 | 0.904 | 0.466 | 0.488 | 0.471 | 0.465 | 0.456 | 0.451 |
| ln_chat | 0.615 [0.42, 0.76] | 0.728 | 0.728 | 0.709 | 0.214 | 0.809 | 0.626 | 0.628 | 0.619 | 0.616 | 0.611 | 0.578 |
| ln_rl | 0.653 [0.44, 0.81] | 0.711 | 0.711 | 0.690 | 0.154 | 0.600 | 0.677 | 0.658 | 0.655 | 0.654 | 0.650 | 0.556 |
| geometric | 0.608 [0.46, 0.74] | 0.723 | 0.723 | 0.709 | 0.235 | 0.855 | 0.615 | 0.624 | 0.614 | 0.610 | 0.604 | 0.581 |
| one_long | 0.846 [0.84, 0.86] | 0.872 | 0.872 | 0.865 | 0.122 | 0.953 | 0.844 | 0.851 | 0.848 | 0.846 | 0.842 | 0.820 |

**Attention schedules** (static padding, N = 32768):

| dist | Tmax | B | attn saving V1 (per-segment) | V2 (global) | V3 (impl schedule) | VB = min(V1,V2) | P(V2 > V1) | P(V3 > V1) | tile efficiency VB |
|---|---|---|---|---|---|---|---|---|---|
| uniform | 1024 | 32 | 0.575 | 0.528 | 0.514 | 0.575 | 1.00 | 1.00 | 0.712 |
| uniform | 4096 | 8 | 0.653 | 0.640 | 0.639 | 0.653 | 1.00 | 1.00 | 0.910 |
| uniform | 16384 | 2 | 0.674 | 0.672 | 0.672 | 0.674 | 0.48 | 0.48 | 0.961 |
| ln_sft | 1024 | 32 | 0.656 | 0.607 | 0.595 | 0.656 | 1.00 | 1.00 | 0.698 |
| ln_sft | 4096 | 8 | 0.700 | 0.687 | 0.686 | 0.700 | 1.00 | 1.00 | 0.904 |
| ln_sft | 16384 | 2 | 0.735 | 0.733 | 0.733 | 0.735 | 0.45 | 0.45 | 0.966 |
| ln_chat | 1024 | 32 | 0.878 | 0.865 | 0.851 | 0.878 | 0.94 | 1.00 | 0.551 |
| ln_chat | 4096 | 8 | 0.911 | 0.906 | 0.906 | 0.911 | 0.98 | 1.00 | 0.809 |
| ln_chat | 16384 | 2 | 0.906 | 0.905 | 0.905 | 0.906 | 0.50 | 0.50 | 0.913 |
| ln_rl | 1024 | 32 | 0.955 | 0.963 | 0.944 | 0.963 | 0.03 | 1.00 | 0.304 |
| ln_rl | 4096 | 8 | 0.980 | 0.978 | 0.977 | 0.980 | 0.77 | 1.00 | 0.600 |
| ln_rl | 16384 | 2 | 0.979 | 0.979 | 0.979 | 0.980 | 0.45 | 0.45 | 0.759 |
| geometric | 1024 | 32 | 0.838 | 0.819 | 0.805 | 0.838 | 0.98 | 1.00 | 0.599 |
| geometric | 4096 | 8 | 0.872 | 0.866 | 0.865 | 0.872 | 0.98 | 1.00 | 0.855 |
| geometric | 16384 | 2 | 0.902 | 0.902 | 0.902 | 0.902 | 0.50 | 0.50 | 0.912 |
| one_long | 1024 | 32 | 0.942 | 0.949 | 0.929 | 0.949 | 0.00 | 1.00 | 0.565 |
| one_long | 4096 | 8 | 0.872 | 0.865 | 0.864 | 0.872 | 0.96 | 1.00 | 0.953 |
| one_long | 16384 | 2 | 0.499 | 0.495 | 0.495 | 0.499 | 0.52 | 0.52 | 0.992 |

**Verdict on the claim** [MODEL, exact counts]:
* "45–65 %" is right for uniform and SFT-like lengths padded to a fixed Tmax.
* It is conservative for heavy tails (0.73–0.95 static; one long + many short up to 0.94).
* It overstates the gain over dynamic padding when batches hold only a few sequences.
* The FLOP saving is within a few points of r because linear work dominates. Sum-of-squares attention savings add at
  most +0.045 (hybrid) or +0.12 (pure attention, H = 2048) at Tmax = 32768.
* HBM-byte savings are lower than FLOP savings at small N (0.31 for uniform static at N = 1024), because weights are a
  fixed cost.

## 3. Guard calibration

### 3.1 Worst-case attention for a given (B, Tpad, T) [PROVED, VERIFIED]
Every non-attention component depends on the batch only through T (rows, global chunks). For the attention core under
V1, the maximum of Σ_b n_b(n_b+1)/2 subject to Σ L_b = T and 0 ≤ L_b ≤ Tpad is:
* A row with n tiles needs at least 128(n−1)+1 tokens. With k nonempty rows, write m_b = n_b − 1, so
  Σ m_b ≤ ⌊(T−k)/128⌋.
* g(m) = (m+1)(m+2)/2 is convex. Moving a unit from a smaller interior coordinate to a larger one never decreases
  Σ g, so the optimum has j rows at n_T, one remainder row, and the rest at one tile. Maximise over k ≤ min(B, T).
* Equality versus inequality on Σ L does not matter, because slack can always be added to a non-full row without
  decreasing f.
* `guard.attn_worst_tiles` [VERIFIED: equals exhaustive enumeration on 672 cases, BM = 4, B ≤ 3, Tpad ≤ 14].

r* below is the smallest pad ratio above which packing never loses, for any batch, under this worst case.

### 3.2 Gather/scatter, measured [MEASURED, `gs_bench.py`, seed 12345, 1 thread, bitwise-checked against numpy]

| H | Tpad | B | r | dtype | lengths | gather GB/s: np.take / np slices / C++ runs / C++ rows | scatter GB/s: np zeros+index / prealloc+index / slices / C++ runs / C++ rows | best gather+scatter ns per padded token |
|---|---|---|---|---|---|---|---|---|
| 2048 | 1024 | 8 | 0.050 | bf16 | const | 5.6 / 15.6 / 17.5 / 16.9 | 6.7 / 9.6 / 17.0 / 20.5 / 14.3 | 835 |
| 2048 | 1024 | 8 | 0.500 | bf16 | const | 7.6 / 26.9 / 24.2 / 24.2 | 8.6 / 15.8 / 23.0 / 26.2 / 20.3 | 387 |
| 4096 | 1024 | 8 | 0.050 | bf16 | const | 3.9 / 14.6 / 15.6 / 13.9 | 7.0 / 8.6 / 14.5 / 15.5 / 9.4 | 2032 |
| 4096 | 1024 | 8 | 0.500 | bf16 | const | 4.1 / 15.5 / 18.1 / 19.0 | 6.6 / 9.7 / 13.2 / 13.4 / 10.3 | 1346 |
| 6656 | 1024 | 8 | 0.500 | bf16 | const | 3.9 / 15.5 / 17.1 / 14.9 | 6.4 / 9.3 / 13.3 / 14.1 / 9.7 | 2191 |
| 4096 | 2048 | 16 | 0.693 | bf16 | random | 3.9 / 13.7 / 13.9 / 11.6 | 6.4 / 9.5 / 12.4 / 12.8 / 9.1 | 1200 |
| 2880 | 4096 | 4 | 0.367 | fp32 | random | 4.0 / 14.8 / 15.0 / 14.2 | 6.9 / 9.6 / 14.3 / 14.3 / 9.8 | 2291 |
| 2048 | 128 | 64 | 0.443 | bf16 | random | 8.9 / 27.8 / 28.2 / 25.7 | 10.3 / 17.5 / 25.7 / 28.1 / 20.6 | 389 |

memcpy reference (1 thread): C++ 20.5 GB/s, np.copyto 20.6 GB/s (read + write bytes).  binary32 GEMM (M×H)·(H×H), 1 thread: M=1024,H=2048: 129 GFLOP/s, M=4096,H=2048: 136 GFLOP/s, M=1024,H=4096: 127 GFLOP/s, M=256,H=2048: 107 GFLOP/s, M=973,H=2048: 127 GFLOP/s, M=64,H=2048: 92 GFLOP/s.  One SwiGLU MLP layer (M=1024, H=2048, F=5504, binary32): 552 ms = 539 µs/token (125 GFLOP/s).

Measured ratio (CPU): best gather+scatter at H=2048, r=0.5 = 387 ns per padded token vs 538999 ns per token for ONE binary32 MLP layer → 7.18e-04 of one MLP layer (bf16 rows moved, binary32 GEMM).

### 3.3 Time model and break-even [MODEL]
* **Kernel time** = max(FLOP/(φ·peak), bytes/(φ_bw·BW)) + launches·λ, using the §1 FLOPs and bytes, forward +
  backward.
* **gpu_model** constants: 989 TFLOP/s dense bf16 and 3.35 TB/s (H100-SXM class). φ_GEMM = 0.70, φ_attn = 0.55
  (D = 128) or 0.40 (D = 64), φ_scan = 0.30, φ_bw = 0.80, λ = 4 µs. Packed attention and scan pay an efficiency loss
  η = 2 %. All are assumptions; §3.4 varies η and λ.
* **cpu_measured** constants: 128 GFLOP/s binary32 GEMM and 14.9 GB/s gather/scatter, both measured above.
* **Options:**
  - A: token-id packing, 1 launch.
  - B: hidden-state gather/scatter around the packed region (3 launches forward, 2 backward).
  - C: per attention layer (4 launches).
* **GEMM quantisation:** "none" treats GEMM time as proportional to M. "128-row" charges ⌈M/128⌉·128 rows, which is
  the pessimistic bound for small M.

The r* columns are the maximum over Tpad ≤ N, H ∈ {2048, 2880, 4096, 6656}, D ∈ {64, 128} and the four stacks. The
gain columns are minima over the same set:

| option | GEMM quant. | blocks | r* N=1024 | 2048 | 4096 | 8192 | 16384 | 32768 | min gain @ r=0.05 | min gain @ r=max(0.05,128/N) | min gain @ r=0 |
|---|---|---|---|---|---|---|---|---|---|---|---|
| A | none | 1 | 0.013 | 0.010 | 0.011 | 0.016 | 0.016 | 0.016 | +0.0337 | +0.0358 | -0.0152 |
| A | none | 4 | 0.005 | 0.006 | 0.009 | 0.016 | 0.016 | 0.016 | +0.0368 | +0.0374 | -0.0151 |
| A | none | 32 | 0.003 | 0.005 | 0.009 | 0.016 | 0.016 | 0.016 | +0.0378 | +0.0378 | -0.0151 |
| A | 128-row | 1 | 0.125 | 0.062 | 0.031 | 0.016 | 0.016 | 0.016 | -0.0112 | +0.0204 | -0.0152 |
| A | 128-row | 4 | 0.125 | 0.062 | 0.031 | 0.016 | 0.016 | 0.016 | -0.0045 | +0.0220 | -0.0151 |
| A | 128-row | 32 | 0.125 | 0.062 | 0.031 | 0.016 | 0.016 | 0.016 | -0.0035 | +0.0225 | -0.0151 |
| B | none | 1 | 0.083 | 0.061 | 0.048 | 0.042 | 0.039 | 0.037 | -0.0309 | +0.0019 | -0.0781 |
| B | none | 4 | 0.023 | 0.019 | 0.020 | 0.018 | 0.018 | 0.019 | +0.0246 | +0.0289 | -0.0206 |
| B | none | 32 | 0.005 | 0.007 | 0.010 | 0.016 | 0.016 | 0.016 | +0.0365 | +0.0368 | -0.0154 |
| B | 128-row | 1 | 0.125 | 0.062 | 0.062 | 0.047 | 0.039 | 0.039 | -0.0770 | -0.0135 | -0.0781 |
| B | 128-row | 4 | 0.125 | 0.062 | 0.031 | 0.031 | 0.023 | 0.020 | -0.0204 | +0.0135 | -0.0206 |
| B | 128-row | 32 | 0.125 | 0.062 | 0.031 | 0.016 | 0.016 | 0.016 | -0.0049 | +0.0214 | -0.0154 |
| C | none | 1 | 0.625 | 0.562 | 0.477 | 0.467 | 0.453 | 0.438 | -0.0746 | -0.0558 | -0.0761 |
| C | none | 4 | 0.625 | 0.562 | 0.477 | 0.467 | 0.453 | 0.438 | -0.0746 | -0.0558 | -0.0761 |
| C | none | 32 | 0.625 | 0.562 | 0.477 | 0.467 | 0.453 | 0.438 | -0.0746 | -0.0558 | -0.0761 |
| C | 128-row | 1 | 0.625 | 0.562 | 0.477 | 0.467 | 0.453 | 0.438 | -0.0746 | -0.0558 | -0.0761 |
| C | 128-row | 4 | 0.625 | 0.562 | 0.477 | 0.467 | 0.453 | 0.438 | -0.0746 | -0.0558 | -0.0761 |
| C | 128-row | 32 | 0.625 | 0.562 | 0.477 | 0.467 | 0.453 | 0.438 | -0.0746 | -0.0558 | -0.0761 |

Same model with the CPU-measured constants:

| option | GEMM quant. | blocks | r* N=1024 | 2048 | 4096 | 8192 | 16384 | 32768 | min gain @ r=0.05 | min gain @ r=max(0.05,128/N) | min gain @ r=0 |
|---|---|---|---|---|---|---|---|---|---|---|---|
| A | none | 1 | 0.003 | 0.005 | 0.008 | 0.016 | 0.016 | 0.016 | +0.0384 | +0.0384 | -0.0149 |
| A | none | 32 | 0.003 | 0.005 | 0.008 | 0.016 | 0.016 | 0.016 | +0.0384 | +0.0384 | -0.0149 |
| A | 128-row | 1 | 0.125 | 0.062 | 0.031 | 0.016 | 0.016 | 0.016 | -0.0033 | +0.0229 | -0.0149 |
| A | 128-row | 32 | 0.125 | 0.062 | 0.031 | 0.016 | 0.016 | 0.016 | -0.0033 | +0.0229 | -0.0149 |
| B | none | 1 | 0.004 | 0.006 | 0.009 | 0.016 | 0.016 | 0.016 | +0.0375 | +0.0375 | -0.0152 |
| B | none | 32 | 0.003 | 0.005 | 0.008 | 0.016 | 0.016 | 0.016 | +0.0384 | +0.0384 | -0.0150 |
| B | 128-row | 1 | 0.125 | 0.062 | 0.031 | 0.016 | 0.016 | 0.016 | -0.0041 | +0.0220 | -0.0152 |
| B | 128-row | 32 | 0.125 | 0.062 | 0.031 | 0.016 | 0.016 | 0.016 | -0.0033 | +0.0228 | -0.0150 |
| C | none | 1 | 0.125 | 0.125 | 0.125 | 0.141 | 0.141 | 0.152 | -0.0043 | -0.0043 | -0.0153 |
| C | none | 32 | 0.125 | 0.125 | 0.125 | 0.141 | 0.141 | 0.152 | -0.0043 | -0.0043 | -0.0153 |
| C | 128-row | 1 | 0.125 | 0.125 | 0.125 | 0.141 | 0.141 | 0.152 | -0.0043 | -0.0043 | -0.0153 |
| C | 128-row | 32 | 0.125 | 0.125 | 0.125 | 0.141 | 0.141 | 0.152 | -0.0043 | -0.0043 | -0.0153 |

Option C (attention-only packing) by padded length, attention stack:

| Tpad (N = 32768) | r* option C, D=64 (H range) | D=128 |
|---|---|---|
| 1024 | 0.371–0.375 | 0.433–0.438 |
| 2048 | 0.219–0.223 | 0.266–0.270 |
| 4096 | 0.113–0.113 | 0.156–0.160 |
| 8192 | 0.051–0.051 | 0.062–0.062 |
| 16384 | 0.027–0.027 | 0.035–0.035 |
| 32768 | 0.020–0.020 | 0.020–0.020 |

### 3.4 Sensitivity to η (packed attention and scan slower by η) and launch cost (GPU model, max over all shapes)

| eta | launch µs | option | blocks | GEMM quant. | r* N=1024 | 2048 | 4096 | 8192 | 16384 | 32768 |
|---|---|---|---|---|---|---|---|---|---|---|
| 0.00 | 4 | A | 32 | none | 0.001 | 0.001 | 0.001 | 0.001 | 0.001 | 0.001 |
| 0.00 | 4 | A | 32 | 128-row | 0.125 | 0.062 | 0.031 | 0.016 | 0.008 | 0.004 |
| 0.00 | 4 | B | 4 | none | 0.021 | 0.015 | 0.012 | 0.010 | 0.009 | 0.009 |
| 0.00 | 4 | B | 4 | 128-row | 0.125 | 0.062 | 0.031 | 0.016 | 0.016 | 0.012 |
| 0.00 | 4 | B | 32 | none | 0.003 | 0.002 | 0.002 | 0.002 | 0.002 | 0.002 |
| 0.00 | 4 | B | 32 | 128-row | 0.125 | 0.062 | 0.031 | 0.016 | 0.008 | 0.004 |
| 0.00 | 20 | A | 32 | none | 0.002 | 0.001 | 0.001 | 0.001 | 0.001 | 0.001 |
| 0.00 | 20 | A | 32 | 128-row | 0.125 | 0.062 | 0.031 | 0.016 | 0.008 | 0.004 |
| 0.00 | 20 | B | 4 | none | 0.071 | 0.040 | 0.024 | 0.017 | 0.013 | 0.011 |
| 0.00 | 20 | B | 4 | 128-row | 0.125 | 0.062 | 0.031 | 0.031 | 0.016 | 0.012 |
| 0.00 | 20 | B | 32 | none | 0.010 | 0.006 | 0.004 | 0.003 | 0.002 | 0.002 |
| 0.00 | 20 | B | 32 | 128-row | 0.125 | 0.062 | 0.031 | 0.016 | 0.008 | 0.004 |
| 0.02 | 4 | A | 32 | none | 0.003 | 0.005 | 0.009 | 0.016 | 0.016 | 0.016 |
| 0.02 | 4 | A | 32 | 128-row | 0.125 | 0.062 | 0.031 | 0.016 | 0.016 | 0.016 |
| 0.02 | 4 | B | 4 | none | 0.023 | 0.019 | 0.020 | 0.018 | 0.018 | 0.019 |
| 0.02 | 4 | B | 4 | 128-row | 0.125 | 0.062 | 0.031 | 0.031 | 0.023 | 0.020 |
| 0.02 | 4 | B | 32 | none | 0.005 | 0.007 | 0.010 | 0.016 | 0.016 | 0.016 |
| 0.02 | 4 | B | 32 | 128-row | 0.125 | 0.062 | 0.031 | 0.016 | 0.016 | 0.016 |
| 0.02 | 20 | A | 32 | none | 0.004 | 0.006 | 0.009 | 0.016 | 0.016 | 0.016 |
| 0.02 | 20 | A | 32 | 128-row | 0.125 | 0.062 | 0.031 | 0.016 | 0.016 | 0.016 |
| 0.02 | 20 | B | 4 | none | 0.074 | 0.044 | 0.031 | 0.024 | 0.021 | 0.020 |
| 0.02 | 20 | B | 4 | 128-row | 0.125 | 0.062 | 0.031 | 0.031 | 0.023 | 0.020 |
| 0.02 | 20 | B | 32 | none | 0.012 | 0.010 | 0.012 | 0.016 | 0.016 | 0.016 |
| 0.02 | 20 | B | 32 | 128-row | 0.125 | 0.062 | 0.031 | 0.016 | 0.016 | 0.016 |
| 0.05 | 4 | A | 32 | none | 0.007 | 0.011 | 0.021 | 0.021 | 0.023 | 0.023 |
| 0.05 | 4 | A | 32 | 128-row | 0.125 | 0.062 | 0.031 | 0.031 | 0.023 | 0.023 |
| 0.05 | 4 | B | 4 | none | 0.026 | 0.025 | 0.031 | 0.030 | 0.029 | 0.028 |
| 0.05 | 4 | B | 4 | 128-row | 0.125 | 0.062 | 0.031 | 0.031 | 0.031 | 0.031 |
| 0.05 | 4 | B | 32 | none | 0.009 | 0.013 | 0.021 | 0.021 | 0.023 | 0.023 |
| 0.05 | 4 | B | 32 | 128-row | 0.125 | 0.062 | 0.031 | 0.031 | 0.023 | 0.023 |
| 0.05 | 20 | A | 32 | none | 0.008 | 0.012 | 0.021 | 0.021 | 0.023 | 0.023 |
| 0.05 | 20 | A | 32 | 128-row | 0.125 | 0.062 | 0.031 | 0.031 | 0.023 | 0.023 |
| 0.05 | 20 | B | 4 | none | 0.077 | 0.050 | 0.034 | 0.031 | 0.031 | 0.030 |
| 0.05 | 20 | B | 4 | 128-row | 0.125 | 0.062 | 0.062 | 0.031 | 0.031 | 0.031 |
| 0.05 | 20 | B | 32 | none | 0.015 | 0.016 | 0.023 | 0.022 | 0.023 | 0.023 |
| 0.05 | 20 | B | 32 | 128-row | 0.125 | 0.062 | 0.031 | 0.031 | 0.023 | 0.023 |
| 0.10 | 4 | A | 32 | none | 0.014 | 0.021 | 0.031 | 0.031 | 0.039 | 0.043 |
| 0.10 | 4 | A | 32 | 128-row | 0.125 | 0.062 | 0.031 | 0.031 | 0.039 | 0.043 |
| 0.10 | 4 | B | 4 | none | 0.032 | 0.035 | 0.032 | 0.036 | 0.039 | 0.043 |
| 0.10 | 4 | B | 4 | 128-row | 0.125 | 0.062 | 0.062 | 0.047 | 0.039 | 0.043 |
| 0.10 | 4 | B | 32 | none | 0.015 | 0.022 | 0.031 | 0.031 | 0.039 | 0.043 |
| 0.10 | 4 | B | 32 | 128-row | 0.125 | 0.062 | 0.031 | 0.031 | 0.039 | 0.043 |
| 0.10 | 20 | A | 32 | none | 0.015 | 0.021 | 0.031 | 0.031 | 0.039 | 0.043 |
| 0.10 | 20 | A | 32 | 128-row | 0.125 | 0.062 | 0.031 | 0.031 | 0.039 | 0.043 |
| 0.10 | 20 | B | 4 | none | 0.082 | 0.061 | 0.045 | 0.043 | 0.039 | 0.043 |
| 0.10 | 20 | B | 4 | 128-row | 0.125 | 0.062 | 0.062 | 0.047 | 0.039 | 0.043 |
| 0.10 | 20 | B | 32 | none | 0.021 | 0.026 | 0.031 | 0.031 | 0.039 | 0.043 |
| 0.10 | 20 | B | 32 | 128-row | 0.125 | 0.062 | 0.031 | 0.031 | 0.039 | 0.043 |

### 3.5 Monte Carlo over sampled batches
Actual VB tiles; options A and B over 32 blocks; GEMM quantisation none and 128-row; stacks attn and hyb13;
H ∈ {2048, 4096}; D ∈ {64, 128}; 24 batches per cell.
* `dense_jitter{02,10,20}` sets L_b = Tmax − U{0..δ·Tmax}, which stresses the threshold region.
* Guard G05: r ≥ 0.05. Guard G2: N_pad − T ≥ max(0.05·N_pad, 128).

| dist | padding | batch×config evals | mean r | mean time gain if always packed | G05: frac packed / #regressions / worst / mean gain | G2: same |
|---|---|---|---|---|---|---|
| uniform | static | 16128 | 0.498 | +0.510 | 0.99 / 47 / -0.0043 / +0.509 | 0.98 / 0 / +0.0000 / +0.509 |
| uniform | dynamic | 16128 | 0.260 | +0.263 | 0.68 / 0 / +0.0000 / +0.264 | 0.68 / 0 / +0.0000 / +0.263 |
| ln_sft | static | 16128 | 0.561 | +0.577 | 0.99 / 24 / -0.0043 / +0.577 | 0.98 / 0 / +0.0000 / +0.577 |
| ln_sft | dynamic | 16128 | 0.255 | +0.259 | 0.68 / 0 / +0.0000 / +0.259 | 0.66 / 0 / +0.0000 / +0.257 |
| ln_chat | static | 16128 | 0.803 | +0.807 | 0.99 / 0 / +0.0000 / +0.807 | 0.99 / 0 / +0.0000 / +0.807 |
| ln_chat | dynamic | 16128 | 0.352 | +0.348 | 0.70 / 24 / -0.0075 / +0.349 | 0.65 / 0 / +0.0000 / +0.342 |
| ln_rl | static | 16128 | 0.935 | +0.927 | 1.00 / 0 / +0.0000 / +0.927 | 1.00 / 0 / +0.0000 / +0.927 |
| ln_rl | dynamic | 16128 | 0.370 | +0.348 | 0.70 / 139 / -0.0075 / +0.348 | 0.60 / 0 / +0.0000 / +0.335 |
| geometric | static | 16128 | 0.752 | +0.760 | 0.99 / 0 / +0.0000 / +0.760 | 0.99 / 0 / +0.0000 / +0.760 |
| geometric | dynamic | 16128 | 0.350 | +0.348 | 0.70 / 16 / -0.0075 / +0.348 | 0.67 / 0 / +0.0000 / +0.344 |
| one_long | static | 16128 | 0.506 | +0.502 | 0.71 / 0 / +0.0000 / +0.504 | 0.71 / 0 / +0.0000 / +0.504 |
| one_long | dynamic | 16128 | 0.506 | +0.502 | 0.71 / 0 / +0.0000 / +0.504 | 0.71 / 0 / +0.0000 / +0.504 |
| dense_jitter02 | static | 16128 | 0.010 | +0.004 | 0.00 / 0 / +0.0000 / +0.000 | 0.00 / 0 / +0.0000 / +0.000 |
| dense_jitter02 | dynamic | 16128 | 0.005 | +0.000 | 0.00 / 0 / +0.0000 / +0.000 | 0.00 / 0 / +0.0000 / +0.000 |
| dense_jitter10 | static | 16128 | 0.050 | +0.044 | 0.50 / 337 / -0.0049 / +0.030 | 0.45 / 0 / +0.0000 / +0.028 |
| dense_jitter10 | dynamic | 16128 | 0.022 | +0.019 | 0.06 / 0 / +0.0000 / +0.003 | 0.06 / 0 / +0.0000 / +0.003 |
| dense_jitter20 | static | 16128 | 0.098 | +0.098 | 0.88 / 133 / -0.0049 / +0.095 | 0.86 / 0 / +0.0000 / +0.095 |
| dense_jitter20 | dynamic | 16128 | 0.045 | +0.044 | 0.47 / 0 / +0.0000 / +0.039 | 0.46 / 0 / +0.0000 / +0.038 |

Configurations in which a guard regressed (both guards are listed; G2 never regresses):

| config (option quant stack H D) | guard | evals | regressions | worst |
|---|---|---|---|---|
| A True attn 2048 64 | G05 | 9072 | 60 | -0.0035 |
| A True attn 2048 128 | G05 | 9072 | 60 | -0.0027 |
| A True attn 4096 64 | G05 | 9072 | 60 | -0.0019 |
| A True attn 4096 128 | G05 | 9072 | 60 | -0.0014 |
| A True hyb13 2048 64 | G05 | 9072 | 23 | -0.0012 |
| A True hyb13 2048 128 | G05 | 9072 | 22 | -0.0012 |
| A True hyb13 4096 64 | G05 | 9072 | 32 | -0.0007 |
| A True hyb13 4096 128 | G05 | 9072 | 31 | -0.0007 |
| B False attn 2048 64 | G05 | 9072 | 1 | -0.0001 |
| B False attn 2048 128 | G05 | 9072 | 1 | -0.0001 |
| B True attn 2048 64 | G05 | 9072 | 60 | -0.0075 |
| B True attn 2048 128 | G05 | 9072 | 60 | -0.0075 |
| B True attn 4096 64 | G05 | 9072 | 60 | -0.0025 |
| B True attn 4096 128 | G05 | 9072 | 60 | -0.0023 |
| B True hyb13 2048 64 | G05 | 9072 | 30 | -0.0022 |
| B True hyb13 2048 128 | G05 | 9072 | 29 | -0.0022 |
| B True hyb13 4096 64 | G05 | 9072 | 37 | -0.0010 |
| B True hyb13 4096 128 | G05 | 9072 | 34 | -0.0010 |

Modelled wall-time saving (option A, GEMM quantisation none, H = 4096, D = 128, 32 blocks; cells with B ≥ 2):

| dist | padding | stack | r (cells B≥2) | modelled time saving, always packed | with guard G2 |
|---|---|---|---|---|---|
| uniform | static | attn | 0.45–0.55 | 0.47–0.58 | 0.47–0.58 |
| uniform | static | hyb13 | 0.45–0.55 | 0.46–0.55 | 0.46–0.55 |
| uniform | dynamic | attn | 0.22–0.50 | 0.22–0.50 | 0.22–0.50 |
| uniform | dynamic | hyb13 | 0.22–0.50 | 0.22–0.50 | 0.22–0.50 |
| ln_sft | static | attn | 0.52–0.60 | 0.53–0.62 | 0.53–0.62 |
| ln_sft | static | hyb13 | 0.52–0.60 | 0.53–0.60 | 0.53–0.60 |
| ln_sft | dynamic | attn | 0.18–0.53 | 0.18–0.53 | 0.14–0.53 |
| ln_sft | dynamic | hyb13 | 0.18–0.53 | 0.18–0.53 | 0.14–0.53 |
| ln_chat | static | attn | 0.74–0.83 | 0.75–0.86 | 0.75–0.86 |
| ln_chat | static | hyb13 | 0.74–0.83 | 0.74–0.83 | 0.74–0.83 |
| ln_chat | dynamic | attn | 0.26–0.77 | 0.25–0.77 | 0.18–0.77 |
| ln_chat | dynamic | hyb13 | 0.26–0.77 | 0.26–0.77 | 0.18–0.77 |
| ln_rl | static | attn | 0.91–0.94 | 0.88–0.95 | 0.88–0.95 |
| ln_rl | static | hyb13 | 0.91–0.94 | 0.87–0.94 | 0.87–0.94 |
| ln_rl | dynamic | attn | 0.29–0.82 | 0.13–0.82 | 0.09–0.82 |
| ln_rl | dynamic | hyb13 | 0.29–0.82 | 0.15–0.82 | 0.09–0.82 |
| geometric | static | attn | 0.71–0.82 | 0.72–0.84 | 0.72–0.84 |
| geometric | static | hyb13 | 0.71–0.82 | 0.71–0.82 | 0.71–0.82 |
| geometric | dynamic | attn | 0.28–0.72 | 0.25–0.72 | 0.20–0.72 |
| geometric | dynamic | hyb13 | 0.28–0.72 | 0.26–0.72 | 0.20–0.72 |
| one_long | static | attn | 0.48–0.94 | 0.48–0.94 | 0.48–0.94 |
| one_long | static | hyb13 | 0.48–0.94 | 0.48–0.94 | 0.48–0.94 |
| one_long | dynamic | attn | 0.48–0.94 | 0.48–0.94 | 0.48–0.94 |
| one_long | dynamic | hyb13 | 0.48–0.94 | 0.48–0.94 | 0.48–0.94 |
| dense_jitter02 | static | attn | 0.01–0.01 | 0.01–0.01 | 0.00–0.00 |
| dense_jitter02 | static | hyb13 | 0.01–0.01 | 0.01–0.01 | 0.00–0.00 |
| dense_jitter02 | dynamic | attn | 0.00–0.01 | -0.00–0.01 | 0.00–0.00 |
| dense_jitter02 | dynamic | hyb13 | 0.00–0.01 | 0.00–0.01 | 0.00–0.00 |
| dense_jitter10 | static | attn | 0.05–0.06 | 0.04–0.06 | 0.01–0.04 |
| dense_jitter10 | static | hyb13 | 0.05–0.06 | 0.04–0.06 | 0.01–0.04 |
| dense_jitter10 | dynamic | attn | 0.01–0.04 | 0.01–0.04 | 0.00–0.01 |
| dense_jitter10 | dynamic | hyb13 | 0.01–0.04 | 0.01–0.04 | 0.00–0.02 |
| dense_jitter20 | static | attn | 0.08–0.13 | 0.08–0.13 | 0.06–0.13 |
| dense_jitter20 | static | hyb13 | 0.08–0.13 | 0.08–0.12 | 0.06–0.12 |
| dense_jitter20 | dynamic | attn | 0.03–0.09 | 0.03–0.09 | 0.01–0.09 |
| dense_jitter20 | dynamic | hyb13 | 0.03–0.09 | 0.03–0.09 | 0.01–0.09 |

**Guard recommendation.**
* Use `pack = (N_pad − T_tot) >= max(0.05 * N_pad, 128)`. In terms of pad_ratio: pack iff
  pad_ratio ≥ max(0.05, 128/N_pad).
* **Valid for** (meaning r* ≤ max(0.05, 128/N) in every shape):
  - Option A (32 blocks) for η ≤ 10 % and λ ≤ 20 µs.
  - Option A at 1–4 blocks and option B at ≥ 4 blocks, at η = 2 % (T_guard).
  - Option B at 32 blocks for η ≤ 10 %, λ ≤ 20 µs.
  - Counter-case: option B over 4 blocks with η = 5 % and λ = 20 µs, or η = 10 %, needs 0.0625 at N = 4096
    (T_sens).
* **Margin:** worst-case gain at the threshold is ≥ +2.0 % (A) or ≥ +1.35 % (B, 4 blocks), versus −1.1 % / −2.0 % for
  plain 0.05 at N ≤ 2048 with 128-row quantisation.
* **What G2 forgoes:** gains for 0.05 ≤ r < 128/N_pad on small batches. That is at most ≈ 0.12 of the step (r just
  below 0.125 at N = 1024) in the continuous model, and nothing in the quantised one.
* **Exceptions:** option B around a single block needs r ≥ 0.083 (continuous) or 0.125 (128-row quantised) at
  N = 1024, and up to 0.0625 at N = 2048–4096. Option C
  needs the per-Tpad thresholds of T_optC (≥ 0.44 at Tpad = 1024, D = 128), so it is not recommended.
* **Dense batches:** a dense N = 1024 batch (r = 0) never packs. Its cost is exactly the padded cost, so there is zero
  regression by construction.

## 4. Where packing does not pay (or pays less than r)
1. **Near-dense batches:** r < r*. For option A this is ≤ 0.016 in the continuous model, or fewer than 128 padding
   rows at N ≤ 2048 with M-tile quantisation.
2. **Attention-only unpad/repad with padded GEMMs** (option C, HF `_upad_input` style): r* = 0.37–0.44 at
   Tpad = 1024 and 0.02 at 32768. The q/k/v gather plus o scatter costs about as much as the whole attention core at
   short Tpad, because the core is only 2.4–7.3 % of an attention block's time at Tpad = 1024 (GPU model,
   H = 6656 … 2048).
3. **Hidden-state gather/scatter wrapped around one block at small N:** launch-bound, with r* = 0.083 at N = 1024.
4. **Tiny dynamic batches** (N_pad of a few hundred rows; heavy-tailed lengths with B = 2): the packed GEMMs fall below
   the weight-bandwidth ridge (≈ 170 rows for the MLP in this model). The modelled time saving is then 0.13–0.17 while
   r is 0.29 (ln_rl, dynamic, B = 2).
5. **Global block-diagonal tiling (V2) and the impl's V3:**
   - Both can execute more attention tiles than padding (counterexample in §1.2).
   - On multi-segment batches they lose 0–6 points of attention saving to per-segment tiling, e.g. uniform,
     Tmax = 1024, B = 32: V1 0.575, V2 0.528, V3 0.514.
   - V2 wins only when segments are much shorter than 128 (ln_rl or one_long at Tmax = 1024), where it shares tiles
     across segments. Use VB = min(V1, V2), decided on the host.
6. **Ring/zigzag context parallel:** per-segment 2·CP alignment costs up to 0.05 of the a2a saving (ln_rl, dynamic,
   Tmax = 1024, B = 2), and typically 0.00–0.01.
   EP and Ulysses lose only the global P alignment.
7. **Already length-aware baselines:** against P1 (padded layout plus `seqused` attention), packing still saves about r
   on the GEMMs. Only the attention bonus disappears ("hyb13 vs P1" ≈ r − 0.01).
8. **Padded tokens not routed in EP:** if the framework masks them already, packing saves no EP all-to-all bytes.
9. [CONJECTURED] **Packed scan state passing:** the K2 chain is ⌈T/C⌉ chunks long instead of ⌈Tpad/C⌉ per row. Resets
   make it a segmented associative scan, so it parallelises. Its work (h·N·P per chunk) is negligible; only latency at
   N = 32768 could matter. Not modelled.

## 5. Notes for `impl/i2_varlen_compaction.py` (read-only review)
* `pack`/`unpack` use fancy indexing (`x[rows]`; `np.full` + `out[rows] = xp`). Per-segment slice copies measure 1.9–4.0×
  faster on this CPU (T_gs, columns np.take vs np slices; zeros+index vs slices), with bitwise-identical results.
  Suggested replacements:
  - `np.concatenate([xpad[b, :L_b] for b in range(B)])`
  - preallocate, then `out[b, :L_b] = xp[cu[b]:cu[b+1]]; out[b, L_b:] = 0`
* `attention_tiles` implements V3. Anchoring query tiles at segment starts (V1), or choosing min(V1, V2) per batch,
  removes 0–14 % of attention tile work (T_v2). V1 (and hence VB) never exceeds padded (P0); V2 and V3 can.
* `cost()`: the copy bytes should be (3T + B·Tmax)·H·2 per direction, not 4T·H·2, because scatter zero-fills the
  padding. The cost also omits the MLP, which is 6HF ≈ 16H² FLOP/token per MLP layer and ≈ 58 % of the per-token FLOPs of a
  hyb13 block at H = 4096 (§1.1 table).
* Guard constant: keep `PAD_THRESHOLD = 0.05` and add `MIN_PAD_ROWS = 128`, so that
  `plan()` returns 'packed' iff `B*Tmax - T >= max(PAD_THRESHOLD*B*Tmax, MIN_PAD_ROWS)`.

## 6. Reproduce (2 cores, each script < 60 s)
```
cd /workspace/claude-work/scratch/coord1/sys-i2
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python cost_model.py && python xcheck_impl.py && python sweep.py && python gs_bench.py
python guard.py && python guard_sens.py && python guard_mc.py
python make_tables.py --render SYS-I2.template.md /workspace/claude-work/notes/coord1/SYS-I2.md
```
