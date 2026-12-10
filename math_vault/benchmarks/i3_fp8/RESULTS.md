# I3 benchmark: block-128 E4M3 replay compression and the scaled-ssq global norm/clip

`python benchmarks/i3_fp8/run_bench.py` (wall 406 s; numpy on a shared Xeon 8488C, thread env defaults {'OMP_NUM_THREADS': '2', 'OPENBLAS_NUM_THREADS': '2'}). Implementation: `impl/i3_fp8_replay_and_fused_norm.py`; oracle: `verify/i3_fp8_ref.py`; gate tests: `verify/test_thm_i3_fp8_replay_and_fused_norm.py`.

## 0. Findings

* **Bytes:** E4M3 + E8M0 block scale = 1.9845x smaller than (1,8,7) (1.9842x at H=2880, where the 64-column tail block costs one extra scale byte). The binary32 scale gives 1.939x.
* **Drift target (< 1e-3) is met only as a bias statement.** SR with power-of-two scales gives E[xhat] == x bit-exactly for every element, so ||E[dW] - dW|| / ||dW|| = 0 for linear consumers. With the binary32 amax/448 scale the bias is 6e-9 to 3e-8. Re-using the buffer through SiLU leaves an O(u^2) bias of 3e-8 to 3e-4. RN is deterministic and does NOT meet 1e-3: its error is 0.33-3.4%, flat in N (about 2.7%) for incoherent dY and shrinking roughly like 1/sqrt(N) only for coherent dY. A single SR step has relative std 0.46-4.0% (about sqrt(2) x RN). With 3 mantissa bits the per-element error is up to 2^-4 (RN) or < 2^-3 (SR), so the per-step gradient error is percent-level whatever the rounding. Hence SR is the default (KILL-I3-1, KILL-I3-3).
* **Scale choice (KILL-I3-2):** both scales are rounded UP, so neither saturates (the OCP floor rule clips the block max by up to 12%). pow2 (E8M0) is the only exactly materialisable choice (q*2^k is exact in (1,8,7) and binary32; no division) and the only exactly unbiased one. The binary32 scale maps the block max exactly to 448, which roughly halves RN error when a block's energy sits in its max (outlier channels: 1.28e-2 vs 2.70e-2; t3: 2.22e-2 vs 2.66e-2; Gaussian: 2.57e-2 vs 2.67e-2).
* **Guard / zero regression:** under the device model (25 GB/s link, 2 TB/s HBM, 5 us launch) compression pays at every shape, including N=1024 (H=2048: 166 us saved vs 16 us codec). With the measured numpy host codec (23-35 ns/elem) it never pays, and the guard returns the raw (1,8,7) buffer, which is bit-identical to the baseline. The guard reads only shapes, so it needs no host sync.
* **Norm:** the scaled-ssq monoid is accurate to 1.2e-8 to 2.3e-8 relative (44.8M elements) for inputs scaled from 1e-30 to 1e30. The naive binary32 sum of squares underflows to 0 at 1e-30 and overflows at 1e20 and 1e30. An unclipped step is bit-identical, and a norm above the binary32 range still clips correctly. Both reductions are fixed pairwise trees (bitwise reproducible) within the theorist bound ((1 + d_tile + d_tree)/2 + 1) 2^-24. All-zero arrays give no NaN, and inf/NaN sets a device found_inf flag that zeroes the outputs instead of spreading NaN (KILL-I3-4).

## 1. Bytes, measured host time and crossover guard (all production shapes)

Baseline = keep the (1,8,7) buffer (2 B/elem). E4M3+E8M0 = 1 B/elem + 1 B per 128-block (a ragged tail block costs one more byte per row: H=2880 has 23 blocks). Times are numpy on this CPU (best of 3 below 2^24 elements, else 1 run) and are NOT a device kernel. Guard (device model): compress iff 2*saved/LINK > 2*LAUNCH + N*H*6 B/HBM, with LINK = 25 GB/s, HBM = 2 TB/s, LAUNCH = 5 us. Guard (host-measured): the same rule with the measured numpy codec cost per element (SR compress + decompress, the default path). Op counts: encoder 27 elementwise ops/elem (SR; 23 for RN) + 3 per block, of which 4 are FLOPs (scale ldexp, add, floor, mul; RN: 2); decoder 2 ops/elem (LUT gather + exact ldexp).

| N | H | (1,8,7) MiB | E4M3+E8M0 MiB | ratio | fp32-scale ratio | enc ops (SR) M | enc FLOPs M | dec ops M | RN compress ms | SR compress ms | decompress ms | copy ms | host codec ns/elem | model t_saved us | model t_codec us | guard device | guard host |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 1024 | 2048 | 4.0 | 2.02 | 1.9845 | 1.9394 | 56.7 | 8.4 | 4.2 | 44 | 50 | 6 | 0.5 | 26.7 | 166 | 16 | True | False |
| 1024 | 2880 | 5.6 | 2.83 | 1.9842 | 1.9381 | 79.7 | 11.8 | 5.9 | 55 | 71 | 9 | 0.7 | 26.9 | 234 | 19 | True | False |
| 1024 | 4096 | 8.0 | 4.03 | 1.9845 | 1.9394 | 113.3 | 16.8 | 8.4 | 88 | 103 | 13 | 1.0 | 27.6 | 333 | 23 | True | False |
| 1024 | 6656 | 13.0 | 6.55 | 1.9845 | 1.9394 | 184.2 | 27.3 | 13.6 | 146 | 180 | 21 | 1.9 | 29.5 | 541 | 30 | True | False |
| 2048 | 2048 | 8.0 | 4.03 | 1.9845 | 1.9394 | 113.3 | 16.8 | 8.4 | 89 | 103 | 13 | 1.0 | 27.5 | 333 | 23 | True | False |
| 2048 | 2880 | 11.2 | 5.67 | 1.9842 | 1.9381 | 159.4 | 23.6 | 11.8 | 121 | 146 | 18 | 1.5 | 27.9 | 468 | 28 | True | False |
| 2048 | 4096 | 16.0 | 8.06 | 1.9845 | 1.9394 | 226.7 | 33.6 | 16.8 | 189 | 229 | 33 | 4.6 | 31.3 | 666 | 35 | True | False |
| 2048 | 6656 | 26.0 | 13.10 | 1.9845 | 1.9394 | 368.4 | 54.5 | 27.3 | 324 | 401 | 57 | 8.1 | 33.6 | 1082 | 51 | True | False |
| 4096 | 2048 | 16.0 | 8.06 | 1.9845 | 1.9394 | 226.7 | 33.6 | 16.8 | 186 | 225 | 33 | 4.5 | 30.8 | 666 | 35 | True | False |
| 4096 | 2880 | 22.5 | 11.34 | 1.9842 | 1.9381 | 318.8 | 47.2 | 23.6 | 272 | 332 | 46 | 5.2 | 32.0 | 936 | 45 | True | False |
| 4096 | 4096 | 32.0 | 16.12 | 1.9845 | 1.9394 | 453.4 | 67.1 | 33.6 | 413 | 494 | 73 | 14.2 | 33.8 | 1332 | 60 | True | False |
| 4096 | 6656 | 52.0 | 26.20 | 1.9845 | 1.9394 | 736.7 | 109.1 | 54.5 | 698 | 844 | 122 | 23.9 | 35.4 | 2164 | 92 | True | False |
| 8192 | 2048 | 32.0 | 16.12 | 1.9845 | 1.9394 | 453.4 | 67.1 | 33.6 | 416 | 502 | 74 | 14.5 | 34.3 | 1332 | 60 | True | False |
| 8192 | 2880 | 45.0 | 22.68 | 1.9842 | 1.9381 | 637.6 | 94.4 | 47.2 | 604 | 727 | 106 | 19.5 | 35.3 | 1872 | 81 | True | False |
| 8192 | 4096 | 64.0 | 32.25 | 1.9845 | 1.9394 | 906.8 | 134.2 | 67.1 | 850 | 1029 | 149 | 29.2 | 35.1 | 2663 | 111 | True | False |
| 8192 | 6656 | 104.0 | 52.41 | 1.9845 | 1.9394 | 1473.5 | 218.1 | 109.1 | 1389 | 1696 | 245 | 48.1 | 35.6 | 4328 | 174 | True | False |
| 16384 | 2048 | 64.0 | 32.25 | 1.9845 | 1.9394 | 906.8 | 134.2 | 67.1 | 862 | 1059 | 151 | 30.1 | 36.1 | 2663 | 111 | True | False |
| 16384 | 2880 | 90.0 | 45.36 | 1.9842 | 1.9381 | 1275.2 | 188.7 | 94.4 | 1215 | 1483 | 214 | 42.1 | 36.0 | 3745 | 152 | True | False |
| 16384 | 4096 | 128.0 | 64.50 | 1.9845 | 1.9394 | 1813.5 | 268.4 | 134.2 | 1724 | 2076 | 305 | 60.1 | 35.5 | 5327 | 211 | True | False |
| 16384 | 6656 | 208.0 | 104.81 | 1.9845 | 1.9394 | 2947.0 | 436.2 | 218.1 | 2788 | 3382 | 493 | 96.9 | 35.5 | 8656 | 337 | True | False |
| 32768 | 2048 | 128.0 | 64.50 | 1.9845 | 1.9394 | 1813.5 | 268.4 | 134.2 | 1735 | 2094 | 306 | 60.9 | 35.8 | 5327 | 211 | True | False |
| 32768 | 2880 | 180.0 | 90.72 | 1.9842 | 1.9381 | 2550.3 | 377.5 | 188.7 | 2451 | 3011 | 434 | 84.8 | 36.5 | 7489 | 293 | True | False |
| 32768 | 4096 | 256.0 | 129.00 | 1.9845 | 1.9394 | 3627.0 | 536.9 | 268.4 | 3544 | 4223 | 604 | 119.7 | 36.0 | 10654 | 413 | True | False |
| 32768 | 6656 | 416.0 | 209.62 | 1.9845 | 1.9394 | 5893.9 | 872.4 | 436.2 | 5603 | 6879 | 987 | 199.3 | 36.1 | 17312 | 664 | True | False |

Op counts per element (encoder): 1 abs + 1 max (block amax), 1 exact ldexp, 1 frexp, 1 rint (RN) or 1 add + 1 floor (SR), ~6 integer ops (field/mantissa/sign packing), 1 min (satfinite); per block: 1 frexp + 2 integer ops for the scale. Decoder: 1 LUT gather + 1 exact ldexp. No floating-point division anywhere on the pow2 path. Norm leaf: 1 abs/max + 1 exact ldexp + 1 FMA (2 flops) per element; combine: 1 ldexp + 1 add per tile; clip: 1 ldexp + 1 mul per element.

## 2. Element error of the codec (N=4096, H=2880)

Max relative error is over elements in the E4M3 normal range after scaling (|x/s| >= 2^-6), where RN guarantees <= 2^-4 = 0.0625 and SR < 2^-3. Smaller elements fall in the subnormal range, with absolute error <= 2^-10 s (RN).

| activations | scale | rounding | rel L2 error | max rel error (normal range) | elements below normal | their energy share |
|---|---|---|---|---|---|---|
| gaussian | pow2 | rn | 2.6657e-02 | 0.0588 | 1.01e-04 | 7.2e-13 |
| gaussian | pow2 | sr | 3.7486e-02 | 0.1163 | 1.01e-04 | 7.2e-13 |
| gaussian | fp32 | rn | 2.5701e-02 | 0.0588 | 7.54e-05 | 2.5e-13 |
| gaussian | fp32 | sr | 3.6362e-02 | 0.1243 | 7.54e-05 | 2.5e-13 |
| student_t3 | pow2 | rn | 2.6587e-02 | 0.0588 | 3.18e-04 | 3.4e-11 |
| student_t3 | pow2 | sr | 3.7727e-02 | 0.1163 | 3.18e-04 | 3.4e-11 |
| student_t3 | fp32 | rn | 2.2221e-02 | 0.0588 | 2.25e-04 | 1.3e-11 |
| student_t3 | fp32 | sr | 3.1449e-02 | 0.1243 | 2.25e-04 | 1.3e-11 |
| outlier | pow2 | rn | 2.6990e-02 | 0.0588 | 5.75e-04 | 1.9e-10 |
| outlier | pow2 | sr | 3.8103e-02 | 0.1163 | 5.75e-04 | 1.9e-10 |
| outlier | fp32 | rn | 1.2839e-02 | 0.0588 | 4.01e-04 | 5.6e-11 |
| outlier | fp32 | sr | 1.8206e-02 | 0.1244 | 4.01e-04 | 5.6e-11 |

## 3. Weight-gradient drift through the replay buffer, dW = A_hat^T dY (H=2880, K=64)

`rn_rel_err` = ||dW_RN - dW|| / ||dW|| (deterministic). `sr_pow2_exact_bias` = ||E[dW_SR] - dW|| / ||dW|| with E taken exactly from the two-point law (`E[xhat] == x` holds elementwise, so this is 0). `sr_fp32scale_exact_bias` is the same for the amax/448 binary32 scale. `sr_rel_std` = sqrt(E||dW_SR - dW||^2) / ||dW|| (exact), `mc8` = the measured error of an 8-sample mean. `fp32 acc` = binary32-accumulation error of the exact product, for scale. SiLU rows: the buffer is re-used through a nonlinearity (recompute), and SR is then only unbiased to O(u^2).

| act | N | dY | RN rel err | RN fp32-scale | SR bias pow2 | x == E[xhat] | SR bias fp32-scale | SR rel std | mc8 err (expected) | fp32 acc | SiLU SR bias | SiLU RN err |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| gaussian | 1024 | incoherent | 2.66e-02 | 2.57e-02 | 0.0e+00 | True | 3.2e-08 | 3.75e-02 | 1.32e-02 (1.33e-02) | 3.4e-07 | 3.1e-04 | 3.1e-02 |
| gaussian | 1024 | coherent | 2.29e-02 | 2.21e-02 | 0.0e+00 | True | 2.8e-08 | 3.23e-02 | 1.14e-02 (1.14e-02) | 3.1e-07 | 2.5e-04 | 2.9e-02 |
| gaussian | 4096 | incoherent | 2.66e-02 | 2.58e-02 | 0.0e+00 | True | 3.2e-08 | 3.75e-02 | 1.33e-02 (1.33e-02) | 3.8e-07 | 3.0e-04 | 3.2e-02 |
| gaussian | 4096 | coherent | 1.72e-02 | 1.66e-02 | 0.0e+00 | True | 2.1e-08 | 2.42e-02 | 8.53e-03 (8.54e-03) | 2.6e-07 | 2.1e-04 | 2.3e-02 |
| gaussian | 16384 | incoherent | 2.67e-02 | 2.57e-02 | 0.0e+00 | True | 3.2e-08 | 3.75e-02 | 1.33e-02 (1.32e-02) | 3.9e-07 | 3.0e-04 | 3.2e-02 |
| gaussian | 16384 | coherent | 1.04e-02 | 1.00e-02 | 0.0e+00 | True | 1.2e-08 | 1.46e-02 | 5.15e-03 (5.14e-03) | 1.8e-07 | 1.4e-04 | 1.4e-02 |
| student_t3 | 1024 | incoherent | 2.71e-02 | 2.16e-02 | 0.0e+00 | True | 3.1e-08 | 3.74e-02 | 1.32e-02 (1.32e-02) | 3.5e-07 | 1.5e-04 | 3.0e-02 |
| student_t3 | 1024 | coherent | 3.40e-02 | 9.13e-03 | 0.0e+00 | True | 1.3e-08 | 3.97e-02 | 9.87e-03 (1.40e-02) | 5.1e-07 | 4.9e-05 | 3.7e-02 |
| student_t3 | 4096 | incoherent | 2.65e-02 | 2.22e-02 | 0.0e+00 | True | 3.2e-08 | 3.74e-02 | 1.32e-02 (1.32e-02) | 3.7e-07 | 1.6e-04 | 2.9e-02 |
| student_t3 | 4096 | coherent | 1.77e-02 | 1.37e-02 | 0.0e+00 | True | 2.0e-08 | 2.50e-02 | 8.50e-03 (8.85e-03) | 2.6e-07 | 1.2e-04 | 2.2e-02 |
| student_t3 | 16384 | incoherent | 2.67e-02 | 2.22e-02 | 0.0e+00 | True | 3.2e-08 | 3.74e-02 | 1.32e-02 (1.32e-02) | 3.9e-07 | 1.6e-04 | 2.9e-02 |
| student_t3 | 16384 | coherent | 1.09e-02 | 8.62e-03 | 0.0e+00 | True | 1.3e-08 | 1.52e-02 | 5.23e-03 (5.37e-03) | 1.9e-07 | 8.1e-05 | 1.5e-02 |
| outlier | 1024 | incoherent | 2.74e-02 | 1.22e-02 | 0.0e+00 | True | 3.3e-08 | 3.84e-02 | 1.35e-02 (1.36e-02) | 3.3e-07 | 1.4e-06 | 2.6e-02 |
| outlier | 1024 | coherent | 1.13e-02 | 4.87e-03 | 0.0e+00 | True | 1.4e-08 | 1.59e-02 | 5.82e-03 (5.61e-03) | 1.9e-07 | 1.2e-07 | 1.4e-02 |
| outlier | 4096 | incoherent | 2.66e-02 | 1.32e-02 | 0.0e+00 | True | 3.2e-08 | 3.66e-02 | 1.33e-02 (1.29e-02) | 3.7e-07 | 1.5e-06 | 2.8e-02 |
| outlier | 4096 | coherent | 5.78e-03 | 3.00e-03 | 0.0e+00 | True | 9.8e-09 | 8.69e-03 | 3.13e-03 (3.07e-03) | 1.4e-07 | 6.6e-08 | 8.4e-03 |
| outlier | 16384 | incoherent | 2.77e-02 | 1.56e-02 | 0.0e+00 | True | 3.4e-08 | 3.84e-02 | 1.35e-02 (1.36e-02) | 3.9e-07 | 1.5e-06 | 2.8e-02 |
| outlier | 16384 | coherent | 3.34e-03 | 1.90e-03 | 0.0e+00 | True | 6.1e-09 | 4.61e-03 | 1.70e-03 (1.63e-03) | 1.1e-07 | 3.5e-08 | 4.5e-03 |

## 4. Global norm over 8 arrays (44804929 elements, incl. ragged, 1-element and empty arrays)

| input scale | binary64 ref | scaled-ssq monoid rel err | naive binary32 sum of squares |
|---|---|---|---|
| 1e-30 | 1.1566e-26 | 2.3e-08 | underflow (0) |
| 1e-20 | 1.1566e-16 | 2.0e-08 | 7.7e-08 |
| 1e+00 | 1.1566e+04 | 1.2e-08 | 6.4e-09 |
| 1e+20 | 1.1566e+24 | 1.4e-08 | overflow (inf) |
| 1e+30 | 1.1566e+34 | 2.1e-08 | overflow (inf) |

Host numpy time: global_norm 4.87 ns/elem, clip_grads (norm + scale) 6.83 ns/elem, naive binary32 norm 1.13 ns/elem.
