# D7 fused head kernels: Gate-3 tables

Tiles: BT=64, BV=1024 (logical LSE/shard tile), BH=128, MMA sub-tiles 256 (fwd) / 128 (bwd). SRAM per tile is 149760 B fwd and 165632 B bwd, against a 196608 B limit (bf16 operands, fp32 accumulators, no double buffering). A literal 64x1024 fp32 accumulator would already take 262144 B.

The GEMM FLOP model was checked exactly against an instrumented matmul counter on the impl: 8 runs, staged = 6*nA*M*H and recompute = 8*nA*M*H, also when sharded.

## Single node, per call (H = 4096). Bytes are compulsory HBM traffic, in GiB.

Compulsory traffic means bf16 h and W read once, fp32 grads written once, plus logit-sized traffic: naive 14 B/logit (z fp32 write and read, dz bf16 write and two reads), staged 8 B/logit, recompute 0. It does not include tile re-reads. Without L2 reuse, the loop nest's tile intensities are fwd 51.2, dh 42.7 and dW 64.0 flop/B; for the W-bar accumulation, use a row super-tile of R rows per flush (intensity 0.75 R flop/B).

| N | M | naive TFLOP | fused (guard) TFLOP | naive bytes | fused bytes | naive workspace | fused workspace | guard |
|---|---|---|---|---|---|---|---|---|
| 1024 | 131072 | 3.30 | 3.30 | 4.77 | 4.02 | 0.75 | 0.03 | fused_staged |
| 1024 | 202048 | 5.08 | 5.08 | 7.35 | 6.19 | 1.16 | 0.05 | fused_staged |
| 1024 | 262144 | 6.60 | 6.60 | 9.53 | 8.03 | 1.50 | 0.06 | fused_staged |
| 2048 | 131072 | 6.60 | 6.60 | 6.55 | 5.05 | 1.50 | 0.03 | fused_staged |
| 2048 | 202048 | 10.17 | 10.17 | 10.07 | 7.76 | 2.31 | 0.05 | fused_staged |
| 2048 | 262144 | 13.19 | 13.19 | 13.05 | 10.05 | 3.00 | 0.06 | fused_staged |
| 4096 | 131072 | 13.19 | 13.19 | 10.09 | 7.09 | 3.00 | 0.03 | fused_staged |
| 4096 | 202048 | 20.34 | 20.34 | 15.51 | 10.89 | 4.62 | 0.05 | fused_staged |
| 4096 | 262144 | 26.39 | 26.39 | 20.10 | 14.10 | 6.00 | 0.06 | fused_staged |
| 8192 | 131072 | 26.39 | 26.39 | 17.19 | 11.19 | 6.00 | 0.03 | fused_staged |
| 8192 | 202048 | 40.68 | 40.68 | 26.39 | 17.15 | 9.25 | 0.05 | fused_staged |
| 8192 | 262144 | 52.78 | 52.78 | 34.19 | 22.19 | 12.00 | 0.06 | fused_staged |
| 16384 | 131072 | 52.78 | 52.78 | 31.38 | 19.38 | 12.00 | 0.03 | fused_staged |
| 16384 | 202048 | 81.36 | 81.36 | 48.16 | 29.67 | 18.50 | 0.05 | fused_staged |
| 16384 | 262144 | 105.55 | 105.55 | 62.38 | 38.38 | 24.00 | 0.06 | fused_staged |
| 32768 | 131072 | 105.55 | 105.55 | 59.75 | 35.75 | 24.00 | 0.03 | fused_staged |
| 32768 | 202048 | 162.71 | 162.71 | 91.70 | 54.70 | 37.00 | 0.05 | fused_staged |
| 32768 | 262144 | 211.11 | 211.11 | 118.75 | 70.75 | 48.00 | 0.06 | fused_staged |

**Zero-regression guard:** the guard picks the staged path in every cell. In every cell (N = 1024 included, 9 cells at N = 1024) its FLOPs equal the naive path's and its bytes and workspace are no larger: **True**. The recompute path (8NMH, x1.33) is used only if one [BT, M] fp32 tile cannot be staged (STAGE_BUDGET = 256 MiB).

## Wire scalars per row, per shard (all-reduce algorithms: butterfly / Rabenseifner RS+AG / ring)

| P | H | fwd CE (m,s,zy) k=3 | fwd logp+entropy k=4 | bwd hbar k=H: butterfly / RS+AG / ring | JSD (rounds, k) | naive gather KL, M=262144 |
|---|---|---|---|---|---|---|
| 2 | 2880 | 3 (bfly) | 4 (bfly) | 2880 / 2880 / 2880 | 2, [2, 2] | 262144 |
| 2 | 4096 | 3 (bfly) | 4 (bfly) | 4096 / 4096 / 4096 | 2, [2, 2] | 262144 |
| 2 | 6656 | 3 (bfly) | 4 (bfly) | 6656 / 6656 / 6656 | 2, [2, 2] | 262144 |
| 4 | 2880 | 6 (bfly) | 8 (bfly) | 5760 / 4320 / 4320 | 2, [2, 2] | 393216 |
| 4 | 4096 | 6 (bfly) | 8 (bfly) | 8192 / 6144 / 6144 | 2, [2, 2] | 393216 |
| 4 | 6656 | 6 (bfly) | 8 (bfly) | 13312 / 9984 / 9984 | 2, [2, 2] | 393216 |
| 8 | 2880 | 9 (bfly) | 12 (bfly) | 8640 / 5040 / 5040 | 2, [2, 2] | 458752 |
| 8 | 4096 | 9 (bfly) | 12 (bfly) | 12288 / 7168 / 7168 | 2, [2, 2] | 458752 |
| 8 | 6656 | 9 (bfly) | 12 (bfly) | 19968 / 11648 / 11648 | 2, [2, 2] | 458752 |

The forward statistics are O(1) per row, so butterfly is best: latency dominates and the volume is 3*log2(P). The hbar all-reduce (H per row) is bandwidth-bound: RS+AG and ring send 2H(P-1)/P against H*log2(P) for butterfly. Wbar and bbar stay local. The pre-softcap mean penalty collapses to one H-vector all-reduce of wbar per W update (0 per row). The softcapped mean costs +1 scalar per row in the forward collective.

## LoRA (W = W0 + alpha*B*A): Abar reduction, RS+AG volume per row per shard

| P | d | r | N | hbar (d) | Abar via R_n (r per row) | Abar via r x d per batch | best |
|---|---|---|---|---|---|---|---|
| 2 | 1024 | 8 | 1024 | 1024 | 8.0 | 8.0 | R per row |
| 2 | 1024 | 8 | 32768 | 1024 | 8.0 | 0.2 | r x d per batch |
| 2 | 1024 | 32 | 1024 | 1024 | 32.0 | 32.0 | R per row |
| 2 | 1024 | 32 | 32768 | 1024 | 32.0 | 1.0 | r x d per batch |
| 2 | 4096 | 8 | 1024 | 4096 | 8.0 | 32.0 | R per row |
| 2 | 4096 | 8 | 32768 | 4096 | 8.0 | 1.0 | r x d per batch |
| 2 | 4096 | 32 | 1024 | 4096 | 32.0 | 128.0 | R per row |
| 2 | 4096 | 32 | 32768 | 4096 | 32.0 | 4.0 | r x d per batch |
| 4 | 1024 | 8 | 1024 | 1536 | 12.0 | 12.0 | R per row |
| 4 | 1024 | 8 | 32768 | 1536 | 12.0 | 0.4 | r x d per batch |
| 4 | 1024 | 32 | 1024 | 1536 | 48.0 | 48.0 | R per row |
| 4 | 1024 | 32 | 32768 | 1536 | 48.0 | 1.5 | r x d per batch |
| 4 | 4096 | 8 | 1024 | 6144 | 12.0 | 48.0 | R per row |
| 4 | 4096 | 8 | 32768 | 6144 | 12.0 | 1.5 | r x d per batch |
| 4 | 4096 | 32 | 1024 | 6144 | 48.0 | 192.0 | R per row |
| 4 | 4096 | 32 | 32768 | 6144 | 48.0 | 6.0 | r x d per batch |
| 8 | 1024 | 8 | 1024 | 1792 | 14.0 | 14.0 | R per row |
| 8 | 1024 | 8 | 32768 | 1792 | 14.0 | 0.4 | r x d per batch |
| 8 | 1024 | 32 | 1024 | 1792 | 56.0 | 56.0 | R per row |
| 8 | 1024 | 32 | 32768 | 1792 | 56.0 | 1.8 | r x d per batch |
| 8 | 4096 | 8 | 1024 | 7168 | 14.0 | 56.0 | R per row |
| 8 | 4096 | 8 | 32768 | 7168 | 14.0 | 1.8 | r x d per batch |
| 8 | 4096 | 32 | 1024 | 7168 | 56.0 | 224.0 | R per row |
| 8 | 4096 | 32 | 32768 | 7168 | 56.0 | 7.0 | r x d per batch |

The r-vector-per-row route wins iff N < d (batch r*d against N*r). Both are small next to hbar (d per row).

## Prior art (notes/coord-4/literature/prior_art_I3_D7.md) and what differs

* Prior art, not claimed: not writing the logits (CCE), computing the gradient in the forward pass (Liger FLCE), the softcap with the (1-(z/c)^2) factor (CCE, Liger), and the (m, sum e, sum z e) entropy stream (verl).
* The staged path is Liger-style chunking with chunk = BT = 64 rows: 6NMH FLOPs and a [BT, M] buffer. The recompute path is CCE-style (8NMH, O(N) workspace). Both are exact: no gradient filtering, unlike CCE's eps = 2^-12 skip.
* What differs: (1) one collective for the vocab-parallel forward. It is a custom (m, s, zy) reduction, or (m, s, t, zy) with entropy. Megatron, Liger and verl use 2-3 all-reduces (MAX, then SUMs). With a softcap, a fixed shift tau turns it into one native SUM (THM-D3 'static' mode). (2) The entropy carries a centred t = sum e^{z-m}(z-m), so H = log s - t/s has no cancellation against m. (3) The exact backward of softcapped entropy, dz = -g_H p (z - E_p z)(1 - (z/tau)^2), is tested against a complex-step-checked binary64 oracle; the scout found it in no kernel's docs. (4) There is no device-to-host sync: Liger checks torch.equal(grad_output, 1) in its backward.
