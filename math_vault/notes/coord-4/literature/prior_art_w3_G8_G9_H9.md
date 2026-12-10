# Prior art for G8 / G9 / H9 (coord-4 literature scout, wave 3, 2026-12-03)

Scope: practical prior art for REGISTRY G8 (compiled exact IS-BFD library + bf16 arena staging), G9 (exact
closure of genuine Lagrangian gaps in the G6 precision-remat DP by a near-tight band) and H9 (host-sync-free row
compaction between halting depths). BFD exactness, P-completeness and the pattern-based BFD baselines were already
covered in `prior_art_G.md` §1–3 and are not repeated.

**Evidence tags** (same as `prior_art_G.md` / `prior_art_w2_*`):

* `[FULL]` — full text (or source code) retrieved and the passage read verbatim. For three PDFs (Carlyle–Royset–Wood,
  Merrill–Garland, DREX v2) the web fetcher returned raw bytes; I extracted the text with a zlib/Tj parser and read the
  quoted passages myself. Figure numbers pulled from extracted plot labels are marked *(extraction)*: the mapping of
  numbers to bars may be off.
* `[FULL/sum]` — that part came from the fetch tool's model summary of an unread tail.
* `[ABS]` — abstract / bibliographic record only. `[SEC]` — search-result snippet or another paper, not the source.
* `[UNVERIFIED-RECALL]` — memory only, not confirmed this session. `[SCOUT]` — my own inference; check before use.

## Verdict table

| # | Claim | Verdict | Key citations | Read level |
|---|---|---|---|---|
| G8-1 | BFD packing of variable-length documents into fixed-length rows; capacity-indexed segment tree, O(N log L) | **KNOWN** | Ding et al., ICML 2024, arXiv 2404.10830 §3.1, Tables 1–2 | FULL (§3, Tables 1–2), FULL/sum (App. B, C.1) |
| G8-2 | Production packers (HF TRL, NeMo Megatron-Bridge, NeMo RL, torchtune): algorithms | **KNOWN**: TRL `bfd` = BFD with a capacity segment tree, FIFO ties, pure Python; NeMo = FF/FFD/FF-shuffle (+MFFD, greedy knapsack in NeMo RL), **no best-fit**; torchtune = greedy sequential | TRL `trl/data_utils.py` (`_SegmentTree`, `_pack_bfd`); Megatron-Bridge `bridge.data.packing.algorithms`; NeMo RL 0.8.0 `nemo_rl.data.packing.algorithms`; torchtune `PackedDataset` | FULL (TRL source, Bridge docs) / FULL+sum (NeMo RL) / SEC (torchtune) |
| G8-3 | Multi-threaded or GPU exact BFD/FFD library | **NOT FOUND**. Only CPU-sequential FFD in GPU projects (GPUTreeShap) and parallel approximations with a *different* packing (Anderson–Mayr–Warmuth 1989) | GPUTreeShap arXiv 2010.13972; `prior_art_G.md` §2 | SEC |
| G8-4 | Parallel packer that guarantees bit-exact equality with sequential BFD | **NOT FOUND**. Ding et al. make no exactness claim; TRL packs per `datasets.map` batch (local, not global, BFD) | 2404.10830 §3.1; TRL source | FULL |
| G8-5 | Reported times at 10^6 items | **KNOWN**: Ding OBFD 10 s / FFD 17 s for 1M documents (Python, 1 thread); 1B in 10,816 s. Histogram packer SPFHP: 16M sequences in ≈0.02 s (not item-exact BFD) | 2404.10830 Table 1; Krell et al. arXiv 2107.02027 (via Papers-with-Code snippet) | FULL / SEC |
| G8-6 | Fast fp32→bf16 round-to-nearest-even via integer bit trick | **KNOWN**: `u += 0x7FFF + ((u >> 16) & 1); u >>= 16` with a separate NaN branch | AMD Composable Kernel `bfloat16.hpp`; llama.cpp PR 7843; Rust `half` crate (round/sticky variant) | SEC (source snippets) |
| G8-7 | Hardware `VCVTNEPS2BF16` (AVX512-BF16 / AVX-NE-CONVERT) equals the bit trick | **FALSE for subnormals**: RNE, but input denormals always treated as zero and outputs flushed; MXCSR ignored | felixcloutier.com/x86/vcvtneps2bf16; LLVM bug 138424 | SEC (Intel-SDM-derived page) |
| G8-8 | Coalesced multi-array scale-and-cast arena staging kernel | **NOT SEARCHED IN DEPTH** (standard fused scale+cast+copy; no specific prior art sought) | — | — |
| G9-1 | Close a Lagrangian duality gap exactly by enumerating solutions whose Lagrangian cost lies in [z_LB, z_UB], pruning partial solutions with exact backward (cost-to-go) labels | **KNOWN** (CSPP): Handler–Zang 1980 (K-shortest paths); Carlyle–Royset–Wood 2008 (near-shortest-path enumeration = A* with exact backward Lagrangian distances, band shrinks as incumbent improves, "reprocessing") | CRW *Networks* 52(4) 2008, doi 10.1002/net.20247 (2007 preprint) | FULL (preprint §2–5) / SEC (Handler–Zang) |
| G9-2 | Fathoming DP states with relaxation bounds (hybrid DP / branch-and-bound) | **KNOWN** | Morin & Marsten, *Oper. Res.* 24(4) 1976 611–627 | ABS |
| G9-3 | Multiple-choice knapsack: Lagrangian plus B&B / expanding core / two-constraint knapsack | **KNOWN** | Aggarwal–Deo–Sarkar, *NRL* 39(2) 1992 (MCKP, Lagrangian then ranked B&B); Pisinger, *EJOR* 83 1995 (expanding-core DP, mcknap); Martello–Toth, *Oper. Res.* 51(5) 2003 (two-constraint 0-1 KP: Lagrangian/surrogate + reduction + B&B) | ABS |
| G9-4 | Reported band widths and speedups | **KNOWN (empirical only)**: CRW ≈ an order of magnitude over label setting when the duality gap is small (grids); blow-up when the gap is large (aircraft routing: 117% duality gap, 153 s against 0.16 s for a neighbouring instance) | CRW §5.3–5.4 (table numbers not pinned) | FULL |
| G9-5 | A band-width model that predicts when closure is cheap | **NOT FOUND** (only CRW's empirical link between gap size and run time) | — | — |
| G9-6 | 2024 state of the art for weight-constrained shortest paths | **KNOWN**: bidirectional A* with reverse-search lower bounds, bucket queues (Ahmadi, Tack, Harabor, Kilby, Jalili, *Networks* 2024) | arXiv 2207.14744 | ABS |
| H9-1 | Single-pass scan (decoupled look-back), ~2n traffic, close to memcpy; select-if / partition built on it, in place | **KNOWN** | Merrill & Garland, NVR-2016-002 §1, §5.2, Fig. 12 | FULL (extracted) |
| H9-2 | Scan/compaction is deterministic | **PARTIAL**: float prefix sums by decoupled look-back are *not* run-to-run deterministic; integer flag scans are exact, and `DeviceSelect::If` keeps the original relative order (stated for `If`; not found stated for `Flagged`) | NVR-2016-002 §6; CUB `DeviceSelect` docs | FULL / SEC |
| H9-3 | Adaptive-depth batching systems: compacting survivors between depths | **KNOWN**: MoD (static top-k capacity, exact identity for skipped tokens); continuous depth-wise batching (Relaxed Recursive Transformers, Mixture-of-Recursions); DREX (per-row skipping vs cross-iteration batching); SkipDecode (one exit point per batch); Apparate | 2404.02258; 2410.20672; 2507.10524; 2512.15705 v2; Apparate SOSP'24 | FULL (MoD partial, MoR, DREX v2) / SEC |
| H9-4 | Compacted run is bitwise equal to the non-compacted run for surviving rows | **PARTIAL**: holds only with batch-invariant kernels (reduction order independent of M); demonstrated in DREX under vLLM's batch-invariant mode (20,055/20,055 decisions agree, bit-identical margins); fails in default kernels (68–70% of documents identical) | Thinking Machines blog (Sep 2025); DREX v2 §6 | FULL |
| H9-5 | Cost of compaction relative to block compute | **PARTIAL**: select-if reaches memcpy-class throughput (Fig. 12); no system reports gather cost per layer (MoR excludes KV-cache time explicitly). Measured end-to-end: per-row skipping in decode gains ≤7.0% (weight-bound) | NVR-2016-002; MoR App. E; DREX v2 Table 7 | FULL |

## G8 — details

**Ding et al. 2024, "Fewer Truncations Improve Language Modeling"** <https://arxiv.org/html/2404.10830v2> `[FULL]`
* §3: documents are first cut into chunks of at most L tokens, then packed by BFD. §3.1: "The tree has L leaf nodes.
  The value of the i-th leaf is i if there exists at least one bin whose remaining capacity is i, and zero otherwise";
  internal nodes hold the max; query goes left "if the left child is no less than the item weight"; a
  "capacity-to-bin map is used to retrieve the best-fit bin". Complexity O(N log L), with an O(N) count sort.
* Tie-breaking among bins with equal remaining capacity: **not specified** ("in BFD we do not distinguish among
  bins with the same remaining capacity").
* No claim of equality with naive BFD. No parallelism: Table 1 caption "implemented in Python and run on a single
  CPU thread". OBFD / FFD seconds: 1M 10 / 17; 10M 106 / 205; 100M 1,066 / 2,311; 1B 10,816 / 26,354; 2B 22,244 / 55,074.
* Table 2: extra sequences vs concatenation 0.0024% (RefinedWeb, L = 2048), 0.00063% (L = 8192), 0.0028% (Stack, 2048).

**HF TRL** `trl/data_utils.py` (main branch) `[FULL source]`
* `_SegmentTree(seq_length)` over remaining-space values; `segment_tree.add(seq_length)` keeps the empty-bin leaf always
  present; `search` returns the smallest remaining space ≥ the item (best fit).
* `space_to_bin = defaultdict(deque)`; `bin = space_to_bin[space].popleft()` → **FIFO among equal-space bins** (the bin
  that reached that space first), **not smallest bin index**.
* `lengths.sort("descending", by=0)` (pyarrow; stability not documented). `"bfd"` truncates overlong sequences,
  `"bfd_split"` splits them. Pure Python search; the packer runs inside `dataset.map(_pack_bfd, batched=True, ...)`,
  so **each map batch is packed independently** (`datasets` default batch size 1000 `[UNVERIFIED-RECALL]`).

**NeMo** `[FULL]` Megatron-Bridge `bridge.data.packing.algorithms`: `first_fit` ("segment-tree index over per-bin
remaining capacity ... O(N log N)"), `first_fit_decreasing`, `first_fit_shuffle`; `PACKING_ALGOS = ['first_fit_decreasing',
'first_fit_shuffle']`; no best-fit. NeMo RL 0.8.0: Concatenative, FFD, FF-shuffle, Modified-FFD, GreedyKnapsack
("O(n log n)"), BalancedGreedyKnapsack ("O(n log n) ... plus O(n * m)"); FFD placement O(n·m) per the page summary `[FULL/sum]`.
**torchtune** `PackedDataset`: greedy sequential packing at init, `split_across_pack` carries overflow to the next pack `[SEC]`.

**Implications for G8** `[SCOUT]`
1. The <2 ms / 10^6 items / 16 threads target has no published competitor: the best item-level number found is
   ≈10 s single-thread Python (Ding). The only sub-second figure (SPFHP, 0.02 s for 16M) is a histogram packer that does
   not reproduce BFD's item-to-bin map. A compiled O(N + C + T log T) IS-BFD is therefore ≥10^3× faster than any shipped
   item-exact packer.
2. Parity tests must pin the tie-break. For BFD the multiset of remaining capacities after each item does not depend
   on which equal-space bin is chosen, so bin count and the multiset of bin loads agree between FIFO (TRL) and
   smallest-index (THM-G2), but `bin[]` labels differ. Compare against TRL only after canonicalising labels. For
   equal-length items the oracle should use a stable sort, because TRL's sort stability is not documented.
3. bf16 staging: the integer trick `u + 0x7FFF + ((u>>16)&1)` with a NaN guard (`(u & 0x7FFFFFFF) > 0x7F800000 → (u>>16) | 0x40`)
   is the reference. **Do not let `-march=native` lower the cast to `vcvtneps2bf16`** on AVX512-BF16 / AVX-NE-CONVERT
   hosts: it flushes subnormal inputs to ±0, so the outputs differ from the bit trick for |x| < 2^-126. Write the integer
   code explicitly, and add a test with subnormal and NaN inputs (and RNE ties `0x....8000` with even and odd LSB).

## G9 — details

**Carlyle, Royset, Wood, "Lagrangian relaxation and enumeration for solving constrained shortest-path problems"**,
*Networks* 52(4):256–270, 2008. Preprint read: <https://faculty.nps.edu/mcarlyle/docs/CarlyleRoysetWoodCSP.pdf> `[FULL]` (15 March 2007 version)
* Method (LRE): optimise the Lagrangian, find a feasible incumbent, then "close any optimality gap by enumerating
  near-shortest paths, measured with respect to the Lagrangianized length", with an ε "that equals the current optimality gap".
* Phase 1 needs |I|+2 backward shortest-path solves: the Lagrangian distance d(v) to t with lengths c + λF, the true
  distance d_0(v), and the weight distances d_i(v). Phase 2 extends subpath P(u) along e = (u, v) iff
  (1) `L(u) + (c_e + Σ λ_i f_ie) + d(v) ≤ z̄` (Lagrangian band), (2) `L_0(u) + c_e + d_0(v) < z̄` (true cost below the incumbent),
  (3) `L_i(u) + f_ie + d_i(v) ≤ g_i` for every i (feasibility completion), (4) no loop. They call it "a non-heuristic version of A* search".
* Correctness is Theorem 1 / Corollary 1 (implicit in Handler–Zang 1980): every optimal x lies in the set with Lagrangian cost ≤ z̄.
* Distance labels are **not recomputed** as the subpath changes: "an algorithm that does not recompute distances can be
  orders of magnitude faster than one that does". "Reprocessing" reapplies edge elimination when z̄ improves, and is
  "substantially faster for difficult instances".
* Results: "often an order of magnitude faster than a state-of-the-art label-setting algorithm" (Dumitrescu–Boland LS-P)
  on singly constrained grids (largest grid 135,002 nodes: 0.99 s vs 13.5 s; mean time reduction 82%). Multi-constraint:
  LS-P is faster at |I| = 2, LRE at least as fast at |I| > 2. Aircraft routing ("potentially large duality gaps"):
  fuel limit 310 has a 264% initial gap and 117% duality gap, solved in 153 s; fuel limit 320 in 0.16 s. "The long run
  times correspond to problems with large duality gaps."
* Lineage cited there: Handler & Zang, "A Dual Algorithm for the Constrained Shortest Path Problem", *Networks* 10
  (1980) 293–310 (Lagrangian plus K-shortest paths); Beasley & Christofides 1989 (Lagrangian B&B, reoptimised per node).

**Knapsack side** `[ABS]`: Aggarwal, Deo, Sarkar, "The knapsack problem with disjoint multiple-choice constraints",
*NRL* 39(2):213–227, 1992, doi 10.1002/nav.3220390206 (polynomial-time optimal multiplier, then B&B that "ranks the
solutions" so the optimum is found at shallow depth). Pisinger 1995, *EJOR* 83:394–410 (LP by median search, then DP on
an expanding core, adding classes "as needed"). Martello & Toth 2003, *Oper. Res.* 51(5):826–835 (two-constraint 0-1 KP:
optimal Lagrangian and surrogate multipliers, reduction, B&B). Morin & Marsten 1976, *Oper. Res.* 24(4):611–627 (DP
states fathomed by relaxation bounds; "dramatic savings" in storage and computation on the nonlinear knapsack).
Ahmadi et al., *Networks* 2024, arXiv 2207.14744 (bidirectional A* for weight-constrained shortest paths).

**Implications for G9** `[SCOUT]`
1. G9's band `f_i(P) + h_i(P) ≤ φ* + gap` is exactly CRW condition (1), with h_i the backward Lagrangian cost-to-go
   (their d(v)). CRW conditions (2) and (3) carry over directly as two extra prunes: true objective plus true cost-to-go
   strictly below the incumbent, and error budget used so far plus the minimum completion error ≤ E_max. Condition (3)
   needs one more backward table, the minimum achievable error from layer i on. Precedent says it cuts the band by a
   lot in tightly constrained instances.
2. Compute h once at λ* and do not re-optimise λ inside the band (CRW, as opposed to Beasley–Christofides). Shrink the band
   whenever the incumbent improves ("reprocessing"), and start from the best repaired primal of the λ sweep, because
   run time tracks the gap (CRW §5.4).
3. No published model predicts band size. A testable conjecture for G9's band-width model: band population ≈
   #{states whose Lagrangian reduced cost ≤ gap}, which can be estimated before closure by a histogram of
   f_i + h_i − φ* over the λ*-tight DP. Calibrate it against the 3-D DP at N ≤ 320.

## H9 — details

**Merrill & Garland, "Single-pass Parallel Prefix Scan with Decoupled Look-back"**, NVR-2016-002
<https://research.nvidia.com/sites/default/files/pubs/2016-03_Single-pass-Parallel-Prefix/nvr-2016-002.pdf> `[FULL, extracted]`
* "~2n data movement" against "~3n" for reduce-then-scan and "~4n" for scan-then-propagate. For Kepler and Maxwell,
  "CUB throughput is able to match the performance ceiling of memcpy for large problems".
* §5.2: select-if, partition-if, reduce-by-key and RLE are built on the same single pass, and work **in place**
  ("without requiring a separate storage for the compacted output"). For compaction "this efficiency constraint can be
  twice as tight if no output items are actually produced". Fig. 12(a), select_if on int32 with 50% selected, 32M items:
  CUB ≈26.7 G items/s vs Thrust ≈6.5 on GTX Titan *(extraction)*.
* Determinism: "scan results are not necessarily deterministic for pseudo-associative operators ... the prefix sum
  across a given floating point dataset may vary from run to run". With integer halt flags the scan, and therefore the
  scatter map, is exact.
* CUB `DeviceSelect`: `If` items "maintain their original relative ordering"; `d_num_selected_out` is written to
  device memory; output must not overlap the input or flags (the out-of-place API). `[SEC]`

**Adaptive-depth systems**
* **Mixture-of-Depths** (Raposo et al. 2024, arXiv 2404.02258) `[FULL, first 40k chars]`: expert-choice top-k with
  capacity fixed a priori → "static computation graph with known tensor sizes". A skipped token's output is exactly its
  input (Eq. 1). Training steps up to 60–66% faster than the isoFLOP baseline; "upwards of 50% faster to step during
  post-training sampling" (basis not in the read portion). Causal sampling uses an auxiliary BCE router loss (0.2–0.3% LM
  cost) or a small predictor (99% accuracy). No gather/scatter overhead reported.
* **Relaxed Recursive Transformers** (Bae et al., ICLR 2025, arXiv 2410.20672) `[SEC]`: continuous depth-wise batching,
  2–3× *simulated* throughput with oracle exits. **Mixture-of-Recursions** (arXiv 2507.10524) `[FULL]`: measured up to
  2.06× over a vanilla model that already uses continuous sequence-wise batching (360M models, H100). App. E: "we
  exclude the time spent on caching and updating for KV pairs"; there is no gather/router cost measurement.
* **DREX** (Liu et al., arXiv 2512.15705; v2 retitled "Batched Early-Exit LLM Inference Done Right with DREX") `[FULL, extracted v2]`:
  "per-row skipping compacts each step's deep pass to its continuing tokens" (the vSkipper design) and "gains at most
  7.0%" in decode on Llama-2-70B. Table 7 ratios are 0.96–1.01 across weight-, attention- and compute-bound models at
  N = 16 or full memory. DREX "keeps vLLM's asynchronous scheduling by planning each deep pass from exit counts of earlier
  steps": buckets are sized from counters two steps old, and "an undersized bucket thus costs latency, never correctness".
  Bitwise: with default kernels, 68–70% of DREX documents (84–88% for non-EE) stay identical between N = 64 and N = 1.
  Under vLLM's batch-invariant mode "all 20,055 decisions compared on identical prefixes agree ... with bit-identical ramp margins".
* SkipDecode uses one exit point per batch (sidesteps compaction); Apparate (SOSP'24) handles early-exit batching in
  serving `[SEC]`. CALM (Schuster et al. 2022) and DeeBERT were not fetched. DeeBERT's speedups are reported at batch
  size 1 `[UNVERIFIED-RECALL]`.

**Batch invariance** (Thinking Machines, "Defeating Nondeterminism in LLM Inference", Sep 2025,
<https://thinkingmachines.ai/blog/defeating-nondeterminism-in-llm-inference/>) `[FULL]`: the requirement is "the reduction
order for each element must be fixed regardless of the batch-size of the kernel". Split-K matmul, split-reduction
RMSNorm and split-KV attention break it, because the split choice depends on M. The fix is one kernel configuration for
all shapes, or a fixed split *size* for attention. Cost: "about 20%" vs cuBLAS for matmul. End to end on Qwen3-8B: 26 s
default, 55 s unoptimised deterministic, 42 s with an improved attention kernel.

**Implications for H9** `[SCOUT]`
1. The bitwise-equality theorem must assume, and the impl must enforce, an M-independent reduction order in every
   reduction a surviving row passes through: no split-K or autotuned tile choice keyed on `M_alive`, a fixed MMA
   instruction shape, and a fixed split size in norm and attention. A row's result then depends only on its own data,
   not on its tile slot. Default cuBLAS/FlashAttention heuristics break this (DREX: 68–70% identical).
2. If rows are tokens of one sequence, halted tokens must keep their K/V visible (MoD notes routing also decides "which
   tokens are made available to attend to"). Compaction must gather queries only, not shrink the KV set, or the
   non-halted outputs change.
3. Use integer flags with a stable exclusive scan, a deterministic gather and a device-resident count. The count can be
   one stage stale for sizing (DREX's plan-ahead), with tiles exiting on `row >= count`. That keeps zero host syncs.
4. Cost model: gathering the bf16 state costs ≈4·N_alive·H bytes per compaction (read and write) against ≈24·N·H² FLOP
   per block layer. With machine balance β ≈ 300 FLOP/B, that is ≲ β/(6H·P_stage) of block time: ≈1.2% at H = 4096 for one
   layer per stage, falling as 1/P_stage. Tile padding (≤ BLOCK_M − 1 dead rows per tile) and the **weight-bandwidth floor**
   matter more. Arithmetic intensity against bf16 weights is ≈ N_alive FLOP/B, so once N_alive drops below β (≈300 rows on an H100-class part),
   the layer is weight-bound and compaction saves ≈0. DREX's ≤7% decode result is this regime. The zero-regression guard
   at N = 1024 should therefore use max(compute, weight-bytes, gather-bytes) per stage, not the FLOP count alone.

## Not done / gaps
* Did not open the CALM or DeeBERT papers, the full Pisinger / Aggarwal–Deo–Sarkar / Martello–Toth texts, the CCCL source for
  `DeviceSelect::Flagged` stability, or a primary source for Krell et al.'s SPFHP timing.
* Megatron-LM pretraining (not NeMo) packing was not checked.
