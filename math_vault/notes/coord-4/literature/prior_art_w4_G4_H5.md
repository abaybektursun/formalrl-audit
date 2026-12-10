# Prior art for G4 / H5 (coord-4 literature scout, wave 4, 2026-12-03)

Scope: practical prior art only, as `CLAUDE.md` requires. This note adds to `prior_art_G.md` (BFD baselines,
Brandão–Pedroso) and `prior_art_H2_D3.md` (Four Over Six, MR-GPTQ, ScaleSearch, ScaleSweep). It does not
repeat them.

**Evidence tags:** `[FULL]` = full text retrieved and the cited passage read. `[ABS]` = abstract or
bibliographic record only. `[SEC]` = statement read in another paper or a search snippet. `[SCOUT]` = my own
inference; it must be checked before it goes into a theorem file.
Extracted texts are in `/workspace/claude-work/scratch/coord-4/lit-g4h5/txt/<name>.txt` (name given per row).

---------------------------------------------------------------------------------------------------
## Verdict table

### G4: monotone priority structures for the BFD state machine

| # | Claim / question | Verdict | Citation (URL) | Read |
|---|---|---|---|---|
| G4-1 | Radix heap: O(log C) amortized per operation, Dijkstra in O(m + n log C); two-level version O(m + n log C / log log C); with Fibonacci heaps O(m + n√log C) | **KNOWN**. It needs **monotone** keys: every insert must be ≥ the last extracted minimum | Ahuja, Mehlhorn, Orlin, Tarjan, *J. ACM* 37(2):213–223, 1990, doi:10.1145/77600.77615. Survey: Costa, Castro, de Freitas, arXiv:2409.06061 (`monopq`) | AMOT: SEC (the TR URL returned 404). Survey: FULL §5 |
| G4-2 | Bucket, multilevel-bucket and HOT queues (heap-on-top: buckets layered over a heap) | **KNOWN**. Also monotone-only | Cherkassky, Goldberg, Silverstein, *SIAM J. Comput.* 28(4):1326–1346, 1999 | ABS/SEC (via `monopq` §4.3) |
| G4-3 | Practical vEB / y-fast / B-tree predecessor structures | **KNOWN**. At least 4× faster than `std::set`, using under 1/3 of its memory. "Naïve solutions can be more practical … on sufficiently small inputs" | Dinklage, Fischer, Herlez, SEA 2021, https://arxiv.org/abs/2104.06740 (`dinklage`). Dementiev, Kettner, Mehnert, Sanders, 32-bit stratified tree, https://ae.iti.kit.edu/documents/people/sanders/papers/veb.pdf | Dinklage: FULL §1, §7. Dementiev: SEC (the PDF's font encoding could not be extracted) |
| G4-4 | Thorup integer priority queues; priority queues are equivalent to sorting | **KNOWN**. If you can sort in S(n) per key, you get insert/delete in O(S(n)). On the word RAM that means O(log log n) expected update | Thorup, *J. ACM* 54(6) art. 28, 2007, doi:10.1145/1314690.1314692 | ABS/SEC |
| G4-5 | Benchmarks: sequence heap, pairing heap, radix heap, d-ary heaps | **KNOWN** (numbers below) | Breitling, Groot Koerkamp, Williams, *SimdQuickHeap*, ESA 2026, https://arxiv.org/abs/2604.25681 (`simdqh`). Larkin, Sen, Tarjan, ALENEX 2014, https://arxiv.org/abs/1403.0252 (`lst14`). Sanders, *JEA* 5 (2000), doi:10.1145/351827.384249 | simdqh: FULL Table 1. lst14: FULL (results text). Sanders: ABS |
| G4-6 | 64-ary bitmap successor tree (tzcnt per level, O(log₆₄ U) successor) | **PARTIAL**: engineering folklore; no peer-reviewed head-to-head benchmark found. The closest are the 2¹⁶-root stratified tree and the bit-vector limit of Dinklage's universe sampling | Dinklage §4 and §7. Non-academic: Celerity `HierarchicalBitSet` PR #532; xstd-bits issue #436 | SEC |
| G4-7 | Fast exact BFD/FFD with practical per-item cost | **KNOWN, but not bit-exact.** Ding et al. run BFD over a segment tree indexed by residual capacity: O(N log L), counting sort, 2.48× faster than FFD at 2B documents. A capacity-to-bin map returns *any* bin with the best residual, so there is no smallest-index tie-break | Ding et al., *Fewer Truncations Improve Language Modeling*, ICML 2024, https://arxiv.org/abs/2404.10830 (`bfdseg`) §3, Table 1. Brandão–Pedroso and Johnson: see `prior_art_G.md` §1, §3 | FULL §3 |
| G4-8 | An Ω((T+D) log D) lower bound for ordering intervals inside a bucket | **NOT FOUND**. `[SCOUT]` It cannot hold on the word RAM with integer keys: by G4-4 the cost is at most integer sorting, which is o(log D) per key. It could only hold in a comparison model, and CLAUDE.md §1.2 bans that detour | — | — |

### H5: best-of-K per-block FP4 encoding selection

| # | Claim / question | Verdict | Citation (URL) | Read |
|---|---|---|---|---|
| H5-1 | Per-block choice among several 4-bit grids, chosen by MSE, with selector bits | **KNOWN**, many times over in 2025–26 | BlockDialect (ICML 2025) https://arxiv.org/abs/2501.01144 (`blockdialect`); LO-BCQ (TMLR 2025) https://arxiv.org/abs/2502.05376 (`lobcq`); IF4 https://arxiv.org/abs/2603.28765 (`if4`); MixFP4 (ICML 2026) https://arxiv.org/abs/2605.31035 (`mixfp4`); Grid Games / SFP4 https://arxiv.org/abs/2605.12327 (`learnedgrid`); RaZeR https://arxiv.org/abs/2501.04052 (`razer`); AdaMX https://arxiv.org/abs/2608.03867 (`hetmx`) | FULL (the sections cited below) |
| H5-2 | Per-block *scale* choice (amax/6 vs amax/4) | **KNOWN**: Four Over Six. **Zero selector bits**, because the choice is absorbed into the E4M3 scale value. It needs a tensor scale with 256 in place of 448. ScaleSearch generalises it to K offsets | https://arxiv.org/abs/2512.02010. ScaleSearch https://arxiv.org/abs/2605.12464 | FULL (see `prior_art_H2_D3.md`) |
| H5-3 | A **free** selector bit on NVFP4 | **KNOWN**: the E4M3 block-scale sign bit is never used. IF4, MixFP4 and RaZeR all use it as the selector. Weights can free a 2nd bit by narrowing E4M3 to E3M3, with "no accuracy loss" (RaZeR) or "negligible" loss (Grid Games). For MXFP4, E8M0 has no spare bit. AdaMX instead re-partitions the 8-bit E8M0 into an E4 scale, a per-channel bias and 4 metadata bits | `if4` §3; `mixfp4` §1; `razer` §4.1–4.2; `learnedgrid` §4.4; `hetmx` Table I | FULL |
| H5-4 | Per-block choice between **no rotation and block-RHT**, with a flag | **NOT FOUND**. Closest: per-block rotation applied always (BRQ, DuQuant++, MR-GPTQ); global RHT combined with per-block grid choice (MixFP4, Grid Games App. D); rotation switched per head dimension (FLAMIA, a static choice) | BRQ https://arxiv.org/abs/2511.04214 (`brq`); DuQuant++ https://arxiv.org/abs/2604.17789 (`duquantpp`); FLAMIA https://arxiv.org/abs/2611.03344 (`flamia`) | FULL (brq §3–4, duquantpp §1–3); FLAMIA: grep-level |
| H5-5 | Rotation can hurt fine-grained block FP4 | **KNOWN** (empirically) | BRQ §3 finding C; AMXFP4 https://arxiv.org/abs/2411.09909 (`amxfp4`) §1; MixFP4 Table 3; MR-GPTQ | FULL |
| H5-6 | Selector bits vs smaller blocks at the same bit budget | **KNOWN (PARTIAL)**: at equal bit width, codebook selectors beat a finer scale. At +0.5 bit/elem, block-8 slightly beats a free selector, and the two compose | LO-BCQ §4.3; BlockDialect Table 1; IF4 Table 6 | FULL |
| H5-7 | Theory: per-block selection gains vanish as block size → ∞; competitive factor against the best static grid | **KNOWN**: Grid Games Thm 1 (no asymptotic advantage, bounded support), Lemma 2 (concavity), Cor. 3. IF4's pair is β ≈ 1.10 (Normal) and 1.13 (t₅) worse than the best single learned grid at g=16 | `learnedgrid` §3 | FULL |
| H5-8 | Any4, MicroScopiQ, HALO, QuaRot as per-block selectors | **Not per-block selectors.** any4: learned per-row LUT, 4.3125 bits including group-128 scales. MicroScopiQ: outlier bits redistributed to pruned slots, Blk-128 E8M0 FP4+INT4 (ISCA'25). HALO: where to place Hadamards in training. QuaRot: global rotation | https://arxiv.org/abs/2507.04610 (`any4`); https://arxiv.org/abs/2411.05282 (`microscopiq`); https://arxiv.org/abs/2501.02625 (`halo`); https://arxiv.org/abs/2404.00456 | any4: FULL §3. MicroScopiQ, HALO: ABS plus AdaMX Table I. QuaRot: ABS |

---------------------------------------------------------------------------------------------------
## G4 details and consequences

**Benchmark numbers that decide the design** (SimdQuickHeap Table 1, MonotoneConstantSize workload, i64 keys, ns per push+pop) `[FULL]`:

| structure | n = 2¹⁰ | 2¹⁵ | 2²⁰ | 2²⁵ |
|---|---|---|---|---|
| BinaryHeap | 27.4 | 45.8 | 104.2 | 439.6 |
| 4-ary heap (Orx / own) | 20.3 / 23.8 | 35.3 / 43.5 | 64.1 / 73.8 | 348.5 / 320.5 |
| RadixHeap (Akiba, github.com/iwiwi/radix-heap) | 36.6 | 39.0 | 42.6 | 44.9 |
| SequenceHeap (Sanders) | 41.7 | 65.5 | 92.0 | 117.2 |
| PairingHeap | 179.3 | 300.4 | 750.3 | 1963.7 |
| SimdQuickHeap AVX-512 | 23.5 | 26.3 | 29.4 | 32.2 |

* At 2¹⁰ live elements the radix heap is 1.5–1.8× *slower* than an implicit 4-ary heap. At 2¹⁵ the
  two are about equal (39.0 vs 35.3–43.5 ns). The radix heap wins clearly only from about 2²⁰, where
  binary heaps become cache-miss bound. The Larkin–Sen–Tarjan conclusion agrees: implicit d-ary heaps are best when
  decrease-key is not needed, and pairing heaps are the best of the Fibonacci-family heaps.
* `[SCOUT]` In the G2 state machine at most 2D intervals are alive, with D ≤ C ≤ 32768, so the
  heaps stay ≤ 2¹⁶ and usually far smaller. **Swapping the per-bucket heap for a radix heap cannot
  give the CLAUDE.md >1.15× speedup at these sizes.** In any case the radix heap's monotonicity
  precondition fails inside a bucket (G2 kill G2-K1: intervals reach a bucket with arbitrary `lo`).
* Dinklage et al. (§1, §7): on small sets, naïve solutions beat sophisticated structures (linear
  scans of unsorted lists, binary search in plain arrays). `[SCOUT]` For 2D ≤ a few hundred, a
  sorted array with memmove insertion is a credible replacement for the per-bucket heap.

**Bucket-by-residual BFD is not new.** Brandão–Pedroso already keep "the rolls grouped by gap"
(`prior_art_G.md` §3). Ding et al. 2024 use a max-segment tree over residuals 1..L
(L = context length): Python, single thread, 2B documents in 22,244 s (≈ 11 µs per item), against
55,074 s for an FFD on an N-leaf segment tree. **Neither is bit-exact**: equal-residual bins are
interchangeable in both. G2/G4's novelty is therefore (i) the smallest-index tie-break and (ii) a cost
counted per record, not per item. The theorem file should say exactly that.

**Testable conjectures** (all `[SCOUT]`; check against `verify/g2_bfd_ref.py`):

* **C-G4-a (single ordered key set).** Key each live interval by the packed integer
  `key = r·2³² + lo`. By Lemma 2 of THM-G2, a run of weight w visits intervals in ascending key order
  starting from `succ(w·2³²)`. My reading of Lemma 2's case analysis gives two properties:
  * every insertion made *during* a run lands below w·2³²: a full visit sends the interval to
    `r mod w < w`, and a partial visit sends its f served bins to `r mod w`;
  * insertions with key ≥ w·2³² happen only when the run ends: the k-loaded bin, the untouched rest
    of a split interval, and new bins.

  If so, one ordered set with finger iteration replaces both the per-residual heaps and the successor
  structure over {0..C}. The cost is then 1 successor query per run, O(1) per visited interval, plus
  T insertions. That gives O(N + C + D·succ + T·ins), where ins is an O(log D) B-tree / 4-ary
  structure, or O(log log D) expected with Thorup. Test: assert the "mid-run insertions < w·2³²"
  invariant on 10⁵ fuzzed instances.
* **C-G4-b (64-ary bitmap successor).** For the residual-occupancy set with C ≤ 32768, use 3 levels
  (64³ = 262144 ≥ C+1) at 4.2 KiB. Successor costs ≤ 3 `tzcnt` plus 3 masked loads, replacing the
  segment tree's ⌈log₂ C⌉ = 15 levels. Prediction: no measurable wall-time change at N ≤ 10⁶, because
  the state machine is a negligible fraction of the O(N) counting sort and the expansion. Measure
  before claiming anything.

---------------------------------------------------------------------------------------------------
## H5 details and consequences

**Reported MSE at g = 16, i.i.d. data, per element, unit variance (×10⁻³)** `[FULL]`:

| source | NVFP4 (amax/6) | 4/6 | NVINT4 | IF4 (1 free bit) | SFP4 (2 bits in scale) | PO2(NF4) | best single grid G_opt |
|---|---|---|---|---|---|---|---|
| IF4 Table 1, N(0,1), E4M3 scale | 9.0 | 7.5 | 7.4 | **6.2** | — | — | — |
| Grid Games Table 2, Normal | 8.9 | — | 7.6 (INT4) | 6.2 | 7.0 | 5.1 | 5.4 |
| Grid Games Table 2, Student-t₅ | 13.8 | — | 17.6 | 11.2 | 11.3 | 9.1 | 10.7 |

Cross-check: our earlier Monte Carlo (amax/6, real scale, G=16) gave 8.91e-3 (`prior_art_H2_D3.md` §H2.1),
which matches both tables.

* **The bar for H5's "≥ 20% vs four-over-six" target.** IF4 already gets −17% vs 4/6 on Gaussian
  data with **zero** extra bits. ScaleSearch reports −27% MSE for NVFP4. RaZeR reports a 34.6% / 31.2%
  cut in average perplexity loss vs NVFP4 (weight-only / W+A). **For H5 to add anything, the
  best-of-K {rotation × scale} result must beat IF4 (< 6.2e-3 on N(0,1)) and SFP4 at equal storage,
  not only 4/6.** Grid Games' best E2M1-native, TensorCore-decodable method (SFP4) reaches 7.0e-3.
* **Selector budget on NVFP4** `[FULL]` + `[SCOUT]`:
  * One bit is free: the scale sign bit (IF4, MixFP4, RaZeR).
  * A second bit is free on weights via E3M3 (RaZeR §4.1; Grid Games §4.4).
  * The 4/6 choice costs no bit at all, because it lives in the scale value.
  * `[SCOUT]` So K = 4 = {none, RHT} × {amax/6, amax/4} costs **0 extra bits/elem** on NVFP4. Adding
    the 2 sign patterns (K = 8) is also free on weights with E3M3. H5's "≤ 0.25 extra bits/elem" is
    therefore slack: the real cost is in the decoder, not in storage.
  * MXFP4/E8M0 has no spare bit. AdaMX shows that E8M0 → E4 + a per-channel bias frees 4 bits/block
    at equal equivalent bit width.
* **Selectors vs smaller blocks** `[FULL]`:
  * LO-BCQ §4.3: "When comparing configurations with same bitwidth … larger number of codebooks is
    better than smaller block array … per-block metadata is better utilized for codebook selectors
    than scale factors." Below block length 8, selector overhead gives diminishing returns.
  * BlockDialect (16 dialects, 4-bit id per 32-block, effective 4.28 bits) vs MXFP4 with block 16
    (4.31 bits), LLaMA3-8B linear layers: Wiki2 PPL **7.05 vs 8.20**. Here the selector clearly beats
    halving the block size.
  * IF4 Table 6, average Wiki2 PPL over 4 Qwen3.5 models:

    | format | bits/elem | PPL |
    |---|---|---|
    | NVFP4 | 4.5 | 8.37 |
    | 4/6 | 4.5 | 8.31 |
    | IF4 | 4.5 | 8.27 |
    | NVFP4-BS8 | 5.0 | 8.22 |
    | NVFP4-BS8 + 4/6 | 5.0 | 8.31 |
    | IF4-BS8 | 5.0 | 8.11 |

    At +0.5 bit/elem the smaller block beats the free selector slightly, and the two compose.
    **4/6 stops helping at block 8** (8.31 vs 8.22). `[SCOUT]` The likely cause is its
    tensor-scale cut from 448 to 256.
* **Rotation per block.** No paper chooses identity vs RHT per block with a flag (searched 3 ways;
  see H5-4). Supporting evidence that a choice is needed:
  * MixFP4 Table 3: RHT makes NVFP4 *worse* (Llama-3.1-8B 8.26 → 8.55; Qwen3-4B 17.34 → 19.22) and
    also reorders the ranking of the formats.
  * BRQ finding C: random rotation degrades every group-wise format.
  * MixFP4 Fig. 5: under RHT the per-block format choice becomes *more* skewed.
* **Decoder cost: a trap H5 must address** `[SCOUT]`. A per-block rotation flag on W changes the
  inner product unless the matching activation block is rotated the same way. When different rows
  of W choose differently for the same K-block, the GEMM needs both x_b and H·x_b: two activation
  quantizations, and either two masked MMAs or a correction GEMM. This is the same structure as
  SFP4's "main NVFP4 GEMM + correction GEMM over block sums", which Grid Games measures at ≈ 50%
  over plain NVFP4 for large shapes (App. F.1). Two cases avoid it:
  * weight-only paths that dequantize to bf16 (cost: one inverse 16-point FWHT, 64 adds, per flagged
    block);
  * a flag shared by a whole K-block across all rows, which turns it into a per-column-block static
    choice.
* **Selection rule.** Four Over Six and MixFP4 find MSE beats L1 and max-error. BlockDialect's
  two-stage heuristic for activations, which needs no MSE, is within about 0.04 PPL of exact-MSE
  selection.

---------------------------------------------------------------------------------------------------
## Searches that found nothing (for the record)

* `per-block adaptive rotation selection FP4 quantization selector bit Hadamard or identity per block`
  (extended), `per-group choice between Hadamard rotation and no rotation microscaling FP4 selective
  rotation flag 2026 arXiv` (extended): no per-block identity/RHT selector.
* `"block size" versus "scale" bits budget NVFP4 block 8 vs 16 MSE comparison equal bits per element`
  (extended): no controlled MSE study. The PPL-level comparisons are those in H5-6.
* `best fit bin packing implementation integer capacity segment tree O(n log C) …`: found only Ding et al.
  (not bit-exact).
* `radix heap C++ implementation benchmark versus std::priority_queue …`: only SimdQuickHeap Table 1.

Failed fetches: the Princeton TR of AMOT (404); core.ac.uk copy of Dinklage (403, used arXiv instead);
Dementiev vEB PDF (downloaded but its Type-3 font encoding was not extractable).
