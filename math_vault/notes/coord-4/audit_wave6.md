# Audit wave 6 — adversarial pass on G10, H10, H5 (w5-hunter)

Scratch: `scratch/coord-4/w5-hunter/`, containing:
* `g10_12.py`, the hypothesis fuzz for G10-1 and G10-2;
* `g10_litmus*.cpp`, the C++ litmus tests;
* `h10_1.py`, `h10_2*.py`, `h10_3.py` and `h10_4.py`;
* `h5_5*.py` and `h5_6.py`;
* `snip/`, the extracted kill snippets.

Every kill snippet was extracted from its `.md` and run from the repository root. All exit 0, in 0.08–0.56 s each;
the G10-3 snippet includes two `g++` compiles. Neither the G10 nor the H10 implementation existed during this pass,
so the claims were attacked with reference constructions: the canonical SR bit trick, splitmix keys, and the
`g2_bfd_ref` records.

| claim | verdict | evidence |
|---|---|---|
| G10-1 an item's bin depends only on its own run's records, so run d can be expanded when run d ends | **survives** | 1,500 hypothesis instances (C ≤ 40, N ≤ 60). Earlier items' bins are unchanged after every later run; each run's records tile exactly `[base_d, base_d + n_d)`, and expanding only run d's records reproduces REF-BFD for run d's items. In the C++ machines, records are written once (`emit`) into a buffer sized by the THM-G2 bound, which is never reallocated. G8's slice-to-heap fallback happens only at run boundaries, so no published run is ever rewritten. Caveat: publish *completed-run* counts (`done`), never the running `T`, which includes the current run's partial records |
| G10-2 per-chunk within-run ranks from per-chunk histograms, before the machine | **survives** | Same fuzz, with K = 1..9 chunks and non-divisible bounds (`N·c/K`): `start[w] + Σ_{c'<c} n_w^{(c')} + local rank` equals the stable-sort position for every item. Condition: the histogram chunks must be **exactly** the expansion chunks (G8's `bnd()` gives chunk 0 only `N/(4K)` items when K ≥ 4; cf. G8-2). The rank table costs `4(C+1)·#chunks` bytes, 2 MB at K = 16 and 32 MB at 256 chunks. |
| G10-3 relaxed publish of the per-run record count is safe (x86 TSO) | **refuted** | `kills/KILL-G10-3-relaxed-run-count-publish.md`: GCC 13.3 and Clang 18 `-O2` hoist plain loads (the record-buffer pointer `R`) above a relaxed poll; the asm reloads `R` every iteration only under acquire. The worker reads 100% stale records (81,920 of 81,920) when relaxed, and 0 with release/acquire. TSan could not run here (mmap entropy; `setarch -R` is not permitted) |
| H10-1 16 random bits make SR exactly unbiased for every fp32 input | **refuted at the top of the range; survives elsewhere** | `kills/KILL-H10-1-sr-top-of-range-overflow.md`: exhaustive over all 2^16 noise values, the mean is exact for every finite input up to `0x7F7F0000`, subnormals included. For `0x7F7F0001…0x7F7FFFFF`, P(inf) > 0 so E = inf (0.99998 at FLT_MAX), and `float_formats.sr_1_8_7` has the same problem. The unmasked H3 fallback formula (`impl/h3_stochastic_soft_snell.py:41-43`) turns NaN `0x7FFFFFFF` into −0.0 with probability 65535/65536 |
| H10-2 keying by (seed, row, depth, col) gives independent noise | **refuted for weak mixers / overlapping packings** | `kills/KILL-H10-2-weak-mixer-depth-correlated-noise.md`: with a single splitmix round and the low 16 bits, the noise is identical at every depth (P = 1) and rows r, r^2^14 collide. With `x^(x>>31)`, adjacent columns have correlation 1. On THM-H3's Z̃ tape the gate-logit RMS becomes 2.27× (P = 16) and 3.30× (P = 48) that of full splitmix64. A 16-bit column field with M > 2^16 collides with depth+1. The full splitmix64 finalizer with the high 16 bits gives \|ρ\| < 3e-3 |
| H10-3 keyed SR is bitwise invariant under resharding | **refuted as stated; true under (a) global ids, (b) bitwise-invariant fp32 input** | `kills/KILL-H10-3-keyed-sr-resharding.md`: a row-parallel TP = 2 GEMM changes 91% of the fp32 inputs, and 913 of 2.1M SR outputs then differ even with identical global keys. Local column ids change 25%. Column resharding with global ids is bit-identical |
| H10-4 keyed SR keeps the H3 batch-mean bias at the 9.5e-5 floor (near-identical tokens) | **survives with globally unique row ids; fails otherwise** | Reproduced on `tables.py`'s setup (P = 16, 8,192 tokens): RN 3.9e-3, position SR 1.1e-4, keyed SR with global ids 8.6e-5–9.7e-5. Local ids over 8 shards give 2.2e-4–2.5e-4, position-in-sequence ids repeated 64× give 5.1e-4, and one shared id gives 1.1e-2–1.4e-2 (> RN). Recorded in KILL-H10-3 |
| H5-5 TWO_BIT beats IF4 on every distribution | **refuted (no strict / material gain on lattice inputs); never-worse survives** | `kills/KILL-H5-5-two-bit-vs-if4-lattice-inputs.md`: TWO_BIT ⊇ IF4, so it is never worse per block (fp64 and e4m3). Ternary with α = 6·2^j gives 0 = 0. INT4-lattice inputs + 1% noise give ratio 0.9999 (fp64) and 0.995–0.9985 (E4M3) with ≤ 0.3% of blocks improved, against 0.81 on Gaussian, 0.65 on t3, and 0.26–0.95 on spike/sparse |
| H5-6 rotation flag = one inverse FWHT_16, no accuracy loss rotating in (1,8,7) | **refuted (accuracy); cost survives** | `kills/KILL-H5-6-rotation-flag-bf16-decode.md`: with E4M3 scales, unrotated E2M1 blocks are bit-exact in (1,8,7), but rotated outputs need up to 12 significant bits. With ROT1_46, 21 rotated blocks (0.52%) end up worse than the best unrotated candidate (worst 1.026×) and the tensor relMSE rises 0.036%. With TWO_BIT: 58 blocks (1.4%), +0.13%. Exact fp32 butterflies + 1 final rounding: 16 blocks, +0.026% |

Recommendations to the builders:
* **g10-pipeline:**
  * keep release/acquire on `done`. Publish completed-run counts only, never the running record count `T`;
  * capture `rec.data()` and `run_rec.data()` only after a barrier or an acquire that follows `begin()`;
  * use identical chunk bounds for the rank histograms and the expansion, and assert it.
* **h10-keyed-sr / h10-stats:**
  * use the full splitmix64 finalizer (high 16 bits) or Philox-4x32-10, with asserted, non-overlapping field
    widths (128-bit counter if `M > 2^16`);
  * use global row and column ids;
  * add a non-finite mask and an explicit saturate-or-inf policy above `0x7F7F0000`;
  * state invariance as conditional on a bitwise-invariant fp32 input (THM-H9 RD);
  * test with a depth-correlation check and a TP = 2 split-K check.
* **h5-finisher:**
  * restate H5-5 as "never worse than IF4; 0.65–0.81× on Gaussian and heavy-tailed data; no gain on lattice-aligned
    inputs";
  * for (1,8,7) consumers, run the inverse FWHT in fp32 and select on the error of the decoder's actual output
    (as in KILL-H5-3).
