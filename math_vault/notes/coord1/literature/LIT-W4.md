# LIT-W4: literature check for coord1 wave 4 (D9 clipped student tail, A12 grouped short-segment scan, A10 selective 2-slice tiles)

Scout: `lit-w4` (coord1). Fetch date for every FETCHED or CODE-READ item: 2026-12-03. Scope: material that supports,
refutes or sharpens `notes/coord1/BRIEF_W4.md`. LIT-W3 items (Barron 2610.31642, Liger, verl tail_kl, Megatron
#8852/#8854, fla varlen, mamba_ssm internals) are not repeated; they are cited as "LIT-W3 §x". No personal or project
data was used in any query. Local copies: `scratch/coord1/lit-w4/dl/`. Own checks: `scratch/coord1/lit-w4/chk/`.

## 0. Flags

| Flag | Meaning |
|---|---|
| FETCHED | I read the source text this session. Text in "double quotes" is verbatim. |
| CODE-READ | I read the source from the default branch. Revisions: flashinfer `ad03a35d8d`, flash-attention `a135446e42`, fla `cb596f0`, mamba `e9594ce`, DistillKit `59573b8bfe`, vLLM PR #53267 head `bd9c8dd770`, triton `main` (semantic.py). Not executed (no GPU here). |
| MEASURED-EXT | A number measured by the cited authors, copied from their text. |
| SEARCH | Seen only in a search-engine summary. Unverified. |
| RECALLED | From memory. Not verified this session. |
| OWN-PROVED / OWN-CHECKED / OWN-CONJECTURED | My own short argument (not machine-checked) / a numpy check with script, inputs and seed stated (a sanity check, not a theorem test) / untested. |

---

## 1. Summary (read this first)

**D9 (clipped student tail)**

1. **The floor path is numerically dead at softcap 30. Guard it or drop it.** (OWN-PROVED, §2.5) Every floored token
   has target ℓ = e^{−τ_q}/Z_q ≤ e^{−τ_q−y_1}, where y_1 = max teacher logit. Hence:
   - floored mass ≤ (V−K)·e^{−τ_q−y_1};
   - the L1 change to the target is ≤ 2(V−K)ℓ;
   - for τ_q = 30 and V = 262144 this is **≤ 4.9e−8·e^{−y_1}**.

   That is below binary32 resolution of the tail target unless ε ≲ 1e−6. Proposed guard: use the floor only if
   `(V−K)·e^{−τ_q−log Z_q} > 2^{−24}·ε`; otherwise set ℓ = 0. Then the min test and the floored pass-2 branch vanish
   for production softcaps, and more rows take the bitwise-D8 path.
2. **No a-priori bound sizes mc.** (OWN-PROVED + OWN-CHECKED, §2.5)
   - Each capped token carries exactly c, so A ≤ ⌊ε/c⌋. If ε < c the cap cannot bind at all.
   - For Zipf teachers (s = 0.8–2, K = 32–128, V = 131072), ε/c ranges from 31 to 1920. So the bound never certifies
     A < mc ≤ 16, and "ε < c" essentially never holds.
   - The certificate must come from the sorted candidates, as the brief plans.
3. **The candidate structure is the real cost. Gate it per row, not per program.**
   - vLLM PR #53267 (MEASURED-EXT, A800, TP1, 64K prompt tokens) fuses the LM head with top-K candidates and LSE. In
     the fused kernel, top-32 tracking raises time from 420.8 to 693.5 ms (+65 %) over the K=0 fused path. On the
     materialised path, torch top-k adds +50–53 %.
   - Its kernel is a WarpSelect: one warp per row, compare against the K-th lane threshold, ballot, buffer 32
     admissions, then bitonic sort32 plus merge32 (CODE-READ).
   - My stream model (OWN-CHECKED, §2.6): a per-row gate merges 0.2–7 % of the 128-wide vocab tiles for mc = 8–16.
     A Triton program that branches when *any* of its BM = 64 rows needs a merge hits 69–84 % of tiles under random
     vocab order, versus 1.3–2.9 % under frequency-correlated order.

   Measure the merged-tile fraction on real student logits before choosing between a tile-uniform branch and
   warp-per-row select.
4. **D9's target is provably at least as close to the true teacher as D8's.** (OWN-PROVED via Csiszár's Pythagorean
   inequality, §2.4)
   - D8's bucket target is the I-projection q̂₈ = argmin KL(q‖p) over the linear family (top-K fixed, tail sum ε).
     D9's q̂₉ is the I-projection onto the box-constrained subset, which contains the true teacher q*.
   - Therefore KL(q*‖q̂₉) ≤ KL(q*‖q̂₈) − KL(q̂₉‖q̂₈), and L_D8 ≤ L_D9 ≤ KL(q*‖p).
   - Both losses remain lower bounds on the true KL ("optimistic").
5. **Training evidence on tail treatment** (FETCHED):
   - RS-KD Table 2 (ACL 2025, 300M student, K = 50) reports the share of the CE→FullKD gap each treatment closes:
     - ghost token (= D8 bucket): 59 %;
     - uniform smoothing: −73 %, i.e. worse than CE;
     - "remaining probability to ground truth": 83 % at K = 50 and 97 % at K = 100.
   - Busbridge et al.: renormalised top-128 costs +0.11 nats. Mixing with CE at λ = 0.7 brings it within 0.01 nats.
   - 2610.03529: a tail bucket inflates student entropy as k decreases.
   - No paper uses the k-th-probability cap or water-filling. **D9 is novel in KD.**

**A12 (grouped short-segment programs)**

6. **Still no prior art for grouping short segments inside one chunk-scan program.** I checked fla, mamba_ssm,
   Megatron #8854 (unchanged since 2026-11-05) and the 2025–2026 papers.
   - Closest prior art: PackInfer (attention inference; short requests share one T-tile domain; TBT −13–20 %, TTFT up to
     −18.6 %), FlexAttention 128-blocks, and the SSE masking-vs-varlen result.
7. **A static, CUDA-graph-safe grid already exists in fla, and its bound covers A12.** (CODE-READ + OWN-PROVED, §3.3)
   - fla `prepare_chunk_indices_static` uses `nt_max = ⌈T/C⌉ + N_max − 1`, rows with sentinel `i_n = −1` that exit
     early, and on-device `searchsorted`.
   - Next-fit grouping never uses more programs than per-segment alignment, so the same static bound holds for A12.
   - FA3 uses a persistent grid of `num_sm` CTAs, a device-side prepare kernel and an optional LPT sort. FlashInfer uses
     a persistent fixed grid with a plan computed on the CPU.
8. **The bitwise rule matches published batch-invariance practice.** (FETCHED) Thinking Machines: the reduction order
   for a token "must not depend on" the other tokens processed with it; use a "fixed split-size" split. Their 80+48 vs
   128 example shows that boundaries shifted relative to sequence start change the order. The 32-aligned slots
   implement this. The per-row reference must also use 32-wide J tiles.

**A10 (selective 2-slice tiles)**

9. **On trained checkpoints the skip saves too little to reach 1.15×.** (OWN-CHECKED, §4.5) I range-fetched `A_log`
   and `dt_bias` from public checkpoints:
   - mamba2-2.7b: 5120 heads, median a = A·softplus(dt_bias) = 0.030/token.
   - Nemotron-H-8B: 3072 heads, median 0.029/token.
   - A 32-token gap decays below 2^−8 for only 6.7 % and 25.7 % of heads respectively.
   - Intra-chunk lo-tile skipping gives **1.02–1.12×** (B = 16/32). The brief's init distribution gives 1.06–1.18×.
     B = 64 at C = 128 gives 0 %: adjacent tiles are never skippable with a tile-max predicate.
10. **A bigger lever: split one side only.**
    - fla's GDN backward uses `tf32x3` for fp32 `ds` × bf16 `k` (CODE-READ). Its comment reads "tf32 rounding breaks
      QK/KK cancellation in dg under strong fp32 decay".
    - When one operand is bf16-exact, tf32x3 wastes one product. bf16x2 costs 2 bf16 MMAs; tf32x3 costs 3 TF32 MMAs ≈
      6 bf16-equivalents on Hopper (RECALLED rates). A one-sided bf16x3 reaches about 2^−24 for 3 MMAs.
    - The dg-cancellation comment marks where A10 must be validated: the dA/ddt cotangent on strong-decay heads, which
      is exactly where skipping fires.
11. **Criterion literature exists, but only at per-GEMM, per-iteration or per-tile-norm granularity.**
    - cuBLAS ADP/ESC: slice count per GEMM from block-coarsened exponent spans, GPU-resident, "without host–device
      synchronization".
    - Adaptive Cholesky: slices per iteration, up to 29 % faster than fixed 7 slices.
    - Tile-norm criterion n‖A_ij‖_F/‖A‖_F < ε_high/ε_low.
    - Componentwise |x| ≤ ε_a/τ with |E| ≤ (1+γ)ε_a + γ|L||U|.

    BF16x6 vs BF16x9 (cuBLAS paper): "doing only two-thirds of the work does not yield the full implied savings",
    because slicing and data movement are shared. Per-tile skipping saves only MMAs, not the split cost.

---

## 2. D9 findings

### 2.1 Training-quality evidence for top-K tail treatments

**Anshumann et al., "Sparse Logit Sampling" (arXiv 2503.16870, ACL 2025 oral; FETCHED Tables 1–2)**

- Setup: 300M student, 3B teacher, forward KL, 10B tokens.
- Table 1: vanilla top-K is "worse than just … CE" below 25 tokens. Top-K 50 → LM loss 2.8038 (4.9 % of the
  CE→FullKD gap). Top-K 300 → 2.7604 (77 %). FullKD 2.74698.
- Table 2 (K = 50 unless stated):

  | Treatment | LM loss | % of CE→FullKD gap | ECE |
  |---|---|---|---|
  | **Smoothing** (residual spread uniformly) | 2.8502 | −72.9 % | 0.37 |
  | **Ghost Token** (= D8 bucket) | 2.7713 | 59.2 % | 0.38 |
  | **Naive Fix** (residual → ground-truth token), K = 20 / 50 / 100 | 2.7630 / 2.7570 / 2.7486 | 73 / 83 / 97 % | – |
  | **RS-KD** (12 unique sampled tokens) | – | ≈ FullKD | – |

- On RS-KD: "angular difference of 4° … cosine similarity of 0.998" vs FullKD gradient.
- Quote: "With the ghost token, the Top-K tokens receive the same gradient as FullKD, while the remaining tokens receive
  gradients proportional to the student confidence … still worse compared to FullKD – indicating that explicit
  supervision in the tail is essential."
- Reading for D9: D9 adds feasibility information (cap, floor) to the ghost token. It does not add label signal. The
  Naive Fix result suggests the label token matters more than the tail shape. The Naive Fix target can violate the cap
  (label mass > q_K), yet it helps.

**Busbridge et al., "Distillation Scaling Laws" (arXiv 2502.08606, ICML 2025; FETCHED §G.4)**

- "at k=128, validation loss increases by 0.11 nats compared to full distillation (k=32768), while Top-p with p=0.9
  degrades by 0.13 nats".
- "Using λ=0.7 with k=128 maintains performance within 0.01 nats".

**Peng et al., "Pre-training Distillation … Design Space" (arXiv 2410.16215, ACL 2025; FETCHED)**

- Top-p-k truncation (p = 0.95, then top-100, renormalised): "no significant difference between various p and k
  values". k = 50 was best. Storage 4000× smaller.

**"Divergence controls entropy in distillation" (arXiv 2610.03529; FETCHED §3.6, A.2.2)**

- "with the tail bucket, entropy increases as k decreases, whereas renormalizing leaves it roughly independent of k".
- OWN-CONJECTURED: D9's cap and floor both flatten the tail target. D9 may therefore raise student entropy further
  relative to D8 when the cap binds. Measure entropy, not only KL.

**ResOPD (arXiv 2610.04882, InternLM; FETCHED abstract, intro)**

- Setting: reverse-KL on-policy distillation. It "aggregates the unobserved vocabulary into an observable coarse tail
  event, computes its exact aggregate gradient, and samples only the fine-grained within-tail residual".
- It uses the sampled token's teacher log-prob, which stock servers return.
- The HETS baseline injects "460–470 such spikes" per 30K-token trace even at 98.4 % head coverage.
- Relevance: a one-extra-pair wire (label or sampled token: index plus teacher log-prob) gives exact q for one tail
  token. It is strictly more information than D9's box.

**DistillKit (Arcee; CODE-READ `lossfuncs/kl.py`, `missing_probability.py`, README)**

- Default `missing_probability_handling: zero`, i.e. KL over top-k with no tail term.
- `SYMMETRIC_UNIFORM` is the ghost bucket computed by subtraction:
  `log1p(-teacher_prob_sum.clamp(min=eps, max=1 - eps))`.
- Offline compression: exact top-`exact_k` (16) plus a polynomial fit of the sorted log-prob curve up to k = 128
  (`polynomial_terms: [0,1,2,3,4,"sqrt"]`, "~300 bytes/token").
- Relevance: a monotone sorted-logprob curve is another teacher-side tail descriptor. It would tighten the cap from c to
  a rank-dependent cap.

**Not found:** any KD method that bounds tail tokens by the K-th teacher probability, floors by the softcap, or
water-fills. Closest are the max-entropy completion in 2601.03195 (FETCHED; listed as an option, no algorithm) and
"Tail-aware decoupling" 2602.20816 (LIT-W3).

### 2.2 Streaming top-k / candidate structures inside fused kernels

**vLLM PR #53267, "Fuse vocab-parallel LM head projection for small-K prompt logprobs" (open, 2026-08-21)**

FETCHED description; CODE-READ `cute_dsl/_lm_head_logprobs_mainloop.py`.

- Design: "processes the vocabulary incrementally while retaining only compact Top-K and softmax statistics". It is a
  CuTe DSL kernel, BF16 inputs, FP32 accumulation, "K=0 and a shared Top-32 specialization".
- Algorithm: each warp handles one row (`rows_per_warp` loop), lane i holds the i-th of a sorted top-32. Per element:
  - `threshold = shuffle(selected_value, num_topk-1)`; `do_add = v > threshold or (v == threshold and id < threshold_id)`;
  - `vote_ballot_sync`; accepted lanes are compacted into a 32-entry smem buffer;
  - when the buffer is full: `_warp_bitonic_sort32_desc` then `_warp_bitonic_merge32_desc`.
- Smem budget `_TOPK_REQUIRED_SMEM = 144 * 1024`.
- MEASURED-EXT, TP1, A800, Qwen3.5-4B (hidden-to-logprobs ms):

  | P | baseline K=0 | baseline K=32 | compact K=0 | compact K=32 |
  |---|---|---|---|---|
  | 4K | 24.07 | 36.38 | 26.54 | 44.59 |
  | 64K | 383.99 | 577.00 | 420.75 | 701.63 |

  - Top-K (K = 4–32) costs +50–53 % (materialised) and +65–67 % (fused). The fused path runs at 0.79–0.92× the speed of the unfused one at TP1 for P ≥ 1K. It wins
    only with TP ≥ 2 (1.7–2.0×) because communication drops from O(PV) to O(PK).
- Relevance: the closest published analogue of D9 pass 1 (LSE plus per-row top candidates in the head epilogue). It
  says the candidate structure is not free. D9 should keep mc ≤ 16 and gate admissions per row.

**LiteTopK (arXiv 2607.11976; FETCHED §3–4)**

- Design: a fused indexer plus top-k kernel, "sample-filter-select". The gate is "an FFMA for the bin ID and a
  comparison". When scores come from tensor cores, the gate "overlaps with the matrix multiplication of subsequent
  tiles and introduces negligible overhead".
- Threshold handling:
  - the initial threshold is conservative: a sample's k-th score is ≤ the global k-th;
  - an idle warp refreshes the threshold bin with plain overwrites ("a stale threshold merely loosens the gate");
  - passing candidates are staged per warp and flushed in batches of 32–64.
- Result: GLM-5.2 prefill 1.26× (LiteTopK alone).
- Relevance: an admission gate fused into a tensor-core-bound kernel is cheap. The expensive part is the merge.

**FlashInfer top-k (CODE-READ `include/flashinfer/topk.cuh`, `flashinfer/topk.py`)**

- Two standalone backends over materialised rows:
  - multi-CTA radix select (256-bucket histograms, global row state 1 MiB);
  - `FilteredTopK` ("Based on sgl-kernel's filter algorithm"): coarse 8-bit histogram, then up to
    `NUM_REFINE_ROUNDS = 4`, `FILTERED_TOPK_MAX_K = 2048`, **128 KB dynamic smem** per row block.
- `dsa_graph_safe` forces FilteredTopK.
- Relevance: not fusable within 192 KiB beside the GEMM tiles. It is useful only as the "stage logits then select"
  fallback for uncertified rows.

**Qrita (arXiv 2602.01518, NeurIPS 2026; FETCHED)**

- Pivot-based exact top-k/top-p in Triton; vLLM's default Triton sampler.
- Gaussian σ-truncation "delivers the biggest speedup of all techniques used, providing 74% latency reduction". On a
  miss it falls back to the full search. End-to-end up to 1.41×.
- Relevance: logit statistics (mean, σ from the running LSE pass) can seed a conservative admission threshold.

**FlashSampling (arXiv 2603.15854; FETCHED abstract)**

- Gumbel-max fused into LM-head tiles; per-tile reduction; logits never written.
- OWN-REMARK: the Gumbel-top-k extension gives a sampled (RS-KD-like) tail estimator inside the head.

**Triton**

- `tl.topk` requires k to be a power of two and only the last dimension (docs, SEARCH).
- There is no streaming or heap primitive. A per-tile merge in Triton is a full `tl.sort`/`tl.topk` on [BM, BV+mc]
  (OWN-REMARK).

### 2.3 What D9 can reuse from these

- Admission gate per element: one compare against the row's current mc-th candidate (vLLM, LiteTopK). Cost ≈ 1 FSETP
  per element, hidden under the MMA when the epilogue overlaps.
- The merge must be per row (warp-select) or rare. See §2.6 for when a tile-uniform branch stays rare.
- Fallback for uncertified rows: stage logits and run FilteredTopK-style select (CODE-READ), or the brief's
  safeguarded Newton.

### 2.4 OWN-PROVED: D8 ⊂ D9 ⊂ truth ordering (I-projections)

Definitions:

- Q₈ = {q : q_I = teacher top-K values, Σ_tail q = ε}. This is a linear family.
- Q₉ = Q₈ ∩ {ℓ ≤ q_j ≤ c on the tail}. This is convex.
- The true teacher q* ∈ Q₉: tail logits are ≤ y_K and ≥ −τ_q.
- q̂₈ = argmin_{Q₈} KL(q‖p) is p scaled on the tail.
- q̂₉ = argmin_{Q₉} KL(q‖p) = clip(λp, ℓ, c).

Proof sketch:

- For q ∈ Q₈ the Pythagorean identity holds for linear families: KL(q‖p) = KL(q‖q̂₈) + KL(q̂₈‖p).
- So q̂₉ also minimises KL(·‖q̂₈) over Q₉.
- Csiszár's inequality (Ann. Prob. 1975, RECALLED) on the convex set Q₉ then gives, for all q ∈ Q₉,
  KL(q‖q̂₈) ≥ KL(q‖q̂₉) + KL(q̂₉‖q̂₈).

Consequences:

- KL(q*‖q̂₉) ≤ KL(q*‖q̂₈), strict by KL(q̂₉‖q̂₈) whenever a clip binds. The D9 target is never further from the truth
  than D8's in this divergence.
- L_D8 = KL(q̂₈‖p) ≤ L_D9 = KL(q̂₉‖p) ≤ KL(q*‖p). Both are lower bounds, so the loss is "optimistic".
- The gradient-error metric in the brief (an L2/L1 norm of q̂ − q*) is not guaranteed to improve. Pinsker only links
  the norm to √KL. The ">20 % lower gradient error" target should be stated in a norm and tested empirically.

### 2.5 OWN-PROVED: two one-line bounds

- **Capped count.** Σ_tail q̂ = ε and capped tokens carry c, so A·c + (n_tail − A)·ℓ ≤ ε. Hence
  A ≤ (ε − n_tail·ℓ)/(c − ℓ) ≤ ε/c. In particular **ε < c ⇒ no cap**.
  - OWN-CHECKED (`chk/d9_stream_topk.py`, seed 0), Zipf teacher q_k ∝ k^−s, V = 131072:
    - s = 1, K = 32: ε/c = 266;
    - s = 2, K = 32: 31.5;
    - s = 0.8, K = 128: 1920.

    The bound never certifies A < 16, and ε < c never holds.
- **Floor mass.** Teacher logits lie in (−τ_q, τ_q), so ℓ = e^{−τ_q − log Z_q} ≤ e^{−τ_q − y_1}. The floored set's
  total target mass is ≤ (V−K)ℓ, and λ moves by a relative O((V−K)ℓ/ε).
  - τ_q = 30, V = 262144: (V−K)e^{−30} = 2.45e−8, times e^{−y_1}.
  - τ_q = 15 would give 0.08·e^{−y_1}, where the floor matters.
  - Guard on the wire: floor active iff (V−K)·e^{−τ_q−log Z_q} > 2^{−24}·ε.

### 2.6 OWN-CHECKED: admission and merge counts (`chk/d9_stream_topk.py`, numpy, seed 0, < 2 min)

Model: student logits z = −1.1·log(rank) + N(0, 2²), V = 131072, BV = 128 (1024 tiles). Two vocab orders: random, and
"frequency-sorted" (id = rank, a proxy for BPE id order). A tile is merged when its max exceeds the row's current
mc-th value.

| order | mc | per-row merged tiles | BM = 16 program-uniform | BM = 64 program-uniform |
|---|---|---|---|---|
| random | 8 | 4.8 % | 31.8 % | 68.7 % |
| random | 16 | 7.3 % | 46.4 % | 83.5 % |
| freq-sorted | 8 | 0.2 % | 0.7 % | 1.3 % |
| freq-sorted | 16 | 0.4 % | 1.3 % | 2.9 % |

Reading:

- The cost depends on the correlation between token id and logit. The real value is unknown and must be measured.
- If BM = 64 program-uniform merges exceed about 30 %, a Triton port effectively merges every tile: a full tile sort
  per tile, plausibly the +65 % regime of vLLM #53267. Use warp-per-row select or a LiteTopK gate instead.

---

## 3. A12 findings

### 3.1 Grouping short sequences: what exists

**PackInfer (arXiv 2602.06072; FETCHED)**

- Inference attention. "short requests are grouped together to avoid wasted computation, while long requests are
  partitioned across multiple groups". "more than 60% of requests have input lengths shorter than 128 tokens".
- Grouping: greedy least-loaded assignment after a length sort.
- MEASURED-EXT: TBT −13.0–20.1 %, TTLT −3.8–20.2 %, TTFT up to −18.6 % vs FlashAttention.
- It packs into a shared T-tile domain. Sub-tile skipping details are not given.

**FlexAttention (arXiv 2412.05496; PyTorch blog; FETCHED)**

- Document masks become 128×128 BlockMask blocks. Fully masked blocks are skipped. Partial blocks evaluate `mask_mod`
  per element: no sub-tile skip inside a block.
- "accelerate torchtune's sample packing throughput by 71%".
- 0.68–1.43× FA2 on standard variants. Later about 60 % of FA3 (blog, SEARCH).
- This is the attention analogue of "physical chunk + mask" (mamba_ssm seq_idx), not of A12's grouping.

**Sparse State Expansion (arXiv 2507.16577; FETCHED §4, App. B)**

- Upgrades LIT-W3's SEARCH entry: "the masking-based approach offers competitive efficiency for short sequences
  (≤1k), whereas the varlen implementation is more efficient for longer sequences".
- "chunk-wise linear attention operators … become inefficient when L/N falls below the optimal sizes (e.g., 64 or
  128), or even below minimum thresholds (e.g., 16)".

**PackMamba (arXiv 2408.03865; FETCHED)**

- Mamba-1 selective scan and conv with packed position indices.
- MEASURED-EXT on A100: "3.06x to 5.05x" vs single-sequence (bf16); kernel 3.91× vs padding.
- Recurrent scan, not chunked SSD. Not comparable to A12's chunk grouping.

**Others**

- FCP (arXiv 2605.08524; FETCHED): context-parallel bin-packing of fixed-size blocks; short sequences "packed into
  minimal number of blocks" using the varlen API.
- K-Search (arXiv 2602.19128; SEARCH): a 16-row tile straddling two sequences is resolved in-kernel.

**Megatron PR #8854**: no update since 2026-11-05 (FETCHED via API). The LIT-W3 §3.1 numbers stand: 1024×64 docs cost
about 1.5× time and 2× forward peak. The fixed layout costs 1.9× SSD time.

### 3.2 Static / CUDA-graph grids for varlen (CODE-READ)

**fla `prepare_chunk_indices_static`** (`fla/ops/utils/index.py:235-260`; used in `fla/ops/kda/chunk.py:66-80`)

- "Device-side, fixed-shape chunk-index construction for graph capture".
- `nt_max = (T + chunk_size - 1)//chunk_size + max_num_seqs - 1`.
- `i_n = searchsorted(chunk_offsets, slots, right=True) - 1`. Invalid rows get `i_n = -1`: "kernels must return
  immediately on a negative segment id".
- `cu_seqlens` is padded with zero-length sequences to `max_num_seqs + 1`.
- `solve_tril` gained `use_graph` ("fixed-shape table whose sentinel rows the kernels skip").

**FA3 `VarlenDynamicPersistentTileScheduler`** (`hopper/tile_scheduler.hpp:492-730`, `hopper/flash_prepare_scheduler.cu`)

- `get_grid_shape` returns `num_sm`.
- A device prepare kernel computes `num_m_blocks` per batch, resets `tile_count_semaphore`, and optionally sorts batches
  descending (`cub::BlockMergeSort`, LPT).
- Each CTA maps a linear tile index to (batch, m_block) with `warp_prefix_sum` over 31 batches at a time plus
  `__ballot_sync`.
- One m-block per (batch, head): short sequences still occupy a full kBlockM tile. `PackGQA` packs heads, not sequences.

**FlashInfer (arXiv 2501.01005; FETCHED)**

- "Both attention and contraction stage use persistent kernel and the grid size is fixed once compiled".
- The plan is computed on the CPU and copied asynchronously; "plan function is not captured by CUDAGraph".

### 3.3 OWN-PROVED: static bound for the grouped layout

- Next-fit packing puts at least one segment in every bin. So grouped short programs ≤ n_short, and the total grouped
  program count ≤ Σ_s⌈L_s/C⌉ (the aligned count) ≤ ⌈T/C⌉ + n − 1.
- fla's `nt_max` is therefore a valid CUDA-graph grid for A12, with sentinel early exit.
- With a persistent grid (FA3/FlashInfer style), the cost is set by tiles and MMA work, not programs. Report
  MMA-granular MACs as the primary A12 metric and programs as the secondary one.

### 3.4 Bitwise invariance: published principle (FETCHED, Thinking Machines "Defeating Nondeterminism in LLM Inference")

- "the reduction order for a given token does not depend on how many other tokens from its sequence are being
  simultaneously processed".
- Their example: 80 cached + 48 new elements need "five total blocks … when we only have four total blocks", which
  "will definitely change our reduction order".
- Fix: "we fix the size of each split and then end up with a varying number of splits".
- This supports A12's slots at offsets ≡ 0 (mod 32), with block boundaries relative to segment start, and LIT-W3 §3.7.
- Also needed: the per-row reference must use the same 32-wide J tiles and the same K-loop order. Zero-padded gap
  columns contribute exact +0, which is bitwise-neutral.

---

## 4. A10 findings

### 4.1 Split-GEMM emulation: what libraries do

**cuBLAS BF16x9 (arXiv 2605.16617; FETCHED)**

- "One could select the six most significant products and drop the three potentially smaller products". BF16x6 "on
  average behaves quite similarly to BF16x9, … the worst case error tends to be slightly more accurate for BF16x9".
- **"Since BF16x6 and BF16x9 share the same slicing and memory movement for the BF16 matrices, doing only two-thirds of
  the work does not yield the full implied savings."**
- GB200: up to 3× vs native FP32. ecTrans GEMMs 2.4×, end-to-end 1.4×.
- Hardware "integrated scaling" (`tcgen05.mma` scale-input-d) avoids up to 40 % tensor-core idle time.

**cuBLAS ADP / ESC (arXiv 2511.13778; FETCHED §4–5)**

- ESC = exp(x_p) + exp(y_q) − exp(z_r) (+1), coarsened by blocks of length b using max/min exponents. It is provably
  conservative.
- "all of the above steps … are implemented as CUDA kernels running entirely on the GPU. No host–device
  synchronization is required".
- The slice count is chosen per GEMM, not per tile.

**Adaptive-precision Cholesky (arXiv 2611.19687; FETCHED)**

- Row/column ufp bounds g_i = ufp(max_j|a_ij|), f_j = ufp(max_i|b_ij|) give
  |AB − C̃^{(p)}| ≤ Σ_q |A^{(q)}||R_B^{(p−q+1)}| + |R_A^{(p)}||B|, which is O(n·2^{−8p}·g fᵀ).
- Slices are chosen per iteration against an element-wise bound. Up to 29 % faster than fixed 7 slices and 69 % faster
  than cuBLAS ADP.
- It cites Cao et al. 2026 (hal-05793453): "picking the precision of each tile using the ratio between the norm of the
  tile and the norm of the input matrix".

**Tile-norm criterion (arXiv 2410.09819; FETCHED)**

- "n‖A_ij‖_F/‖A‖_F < ε_high/ε_low" selects a lower precision for tile (i,j) (FP64/FP32/FP16/FP8 tiles).

**Componentwise adaptive precision (arXiv 2611.28235, adaptive ILU; FETCHED)**

- Store an entry in τ = max{τ : |x| ≤ ε_a/τ}. This gives |E| ≤ (1+γ)ε_a·J + γ|L̂||Û|, "an absolute quantity"; take
  ε_a = ε‖A‖ for a normwise bound.
- Same criterion family as Graillat–Jézéquel–Mary–Molina's adaptive SpMV (SISC 2024, SEARCH).
- **This is exactly the form of the brief's acceptable "additive θ·Σ_skipped|·|" term.**

**Triton (CODE-READ `semantic.py`; PR #7592 FETCHED)**

- `input_precision` accepts `"tf32x3"`, `"bf16x3"`, `"bf16x6"` (NVIDIA and AMD).
- PR #7592: on MI350, "3 BF16 dots" gives +60–70 % over fp32 and 6 dots +10–15 %.

### 4.2 fp32-accuracy modes in linear-attention / SSD kernels (CODE-READ)

**fla, `gated_delta_rule/chunk_bwd.py:18,303-313`**

- `DOT_PRECISION = 'tf32x3' if IS_TF32_SUPPORTED else 'ieee'`.
- Comment: "tf32 rounding breaks QK/KK cancellation in dg under strong fp32 decay".
- Applied to `dot(b_ds, b_k)`, `dot(trans(b_ds), b_q)`, `dot(b_dA, b_k)`, `dot(trans(b_dA), b_kb)`. Each is an fp32
  intermediate × a bf16 operand: A10's exact setting.

**fla, `gated_delta_rule/chunk_fwd.py:35-49`, `kda/chunk_fwd_intra.py`, `utils/solve_tril.py`**

- `FLA_TRIL_PRECISION ∈ {ieee, tf32, tf32x3, bf16x3}`. Default on Triton ≥ 3.6 is `tf32x3` (diagonal) plus `bf16x3`
  (off-diagonal dots).
- "non-`ieee` modes also enable recursive doubling".

**mamba_ssm**: no `input_precision` or `allow_tf32` anywhere in `mamba_ssm/` (grep). Operands are cast to bf16 before
`tl.dot` (LIT-W3 §1.5).

**OWN-REMARK: one-sided split.**

- When B is bf16-exact, an s-slice split of A costs s MMAs.
- tf32x3 on the same pair costs 3 TF32 MMAs, one of them multiplying a zero `b_lo`. That is ≈ 6 bf16-MMA-equivalents on
  A100/H100 (dense TF32 = ½ BF16 rate, RECALLED).
- So A8's bf16x2 (≈ 2^−16 operand error) is about 3× cheaper than fla's tf32x3 (≈ 2^−22). A one-sided bf16x3 (about
  2^−24) is 2× cheaper than tf32x3.

### 4.3 Criterion mapped to A10 (OWN, consistent with §4.1)

- For tile (I,J), J < I, of the decayed operand S = L∘(C Bᵀ), with cum the prefix sum of a_t = A·dt_t ≥ 0:
  - max|S_IJ| ≤ exp(−(cum[I·B] − cum[(J+1)·B − 1])) · max_{i∈I}|C_i| · max_{j∈J}|B_j|;
  - the hi-only error is ≤ 2^{−8}·max|S_IJ|·Σ_{j∈J}|x_j| (per-row power-of-two prescale; RNE (1,8,7)).
- Skip-lo predicate: 2^{−8}·M_IJ ≤ θ·2^{−16}·M_ref. M_ref is a per-row or per-chunk scale: the diagonal-tile bound for a
  componentwise-style bound, or the chunk norm for the tile-norm style.
- End-to-end additive term: Σ_skipped 2^{−8}|S_ij||x_j| ≤ θ·2^{−16}·n_J·M_ref.
- The predicate needs two scalar loads of cum per tile pair plus the tile maxima of |C|, |B|. No host sync.
- **Adjacent tiles (I = J+1) always contain a decay ≈ 1 entry, so they are never skippable.**

### 4.4 Trained dt/A distributions: literature

- No published per-head histograms of trained Mamba-2 `A_log`/`dt` were found.
- LongMamba (2504.16053, SEARCH) splits S6 channels into "local" and "global".
- DeciMamba (2406.14528, SEARCH): Δ-sums grow linearly in local layers.
- So I measured public checkpoints directly (§4.5).

### 4.5 OWN-CHECKED: decay rates of public checkpoints and skippable fraction

Scripts: `chk/a10_checkpoint_decay.py`, `chk/a10_skip_fraction.py` (numpy, seed 0). Tensors came from HTTP range reads
of `AntonV/mamba2-2.7b-hf/model.safetensors` (a conversion of state-spaces/mamba2-2.7b) and
`nvidia/Nemotron-H-8B-Base-8K` shards 1–3. They are saved in `dl/hf/*/tensors.json`. Here a = exp(A_log)·softplus(dt_bias)
is the per-token log-decay at zero dt-projection input.

| model | heads | A median [p5, p95] | dt0 median | a median [p25, p75, p95] | heads with 32a ≥ ln 256 |
|---|---|---|---|---|---|
| mamba2-2.7b | 5120 | 1.61 [0.15, 10.3] | 0.0161 | 0.030 [0.007, 0.074, 0.205] | 6.7 % |
| Nemotron-H-8B | 3072 | 0.25 [0.02, 65.7] | 0.110 | 0.029 [0.004, 0.180, 4.69] | 25.7 % |

Skip model: C = 128, θ = 1, per-token a·exp(N(0, σ²)). Reduction is in intra-chunk lo+hi MACs vs plain bf16x2.

| distribution | B = 16 | B = 32 | B = 64 |
|---|---|---|---|
| brief init (A∼U[1,16], dt log-U[1e−3, 0.1] per token) | 1.184× | 1.100× | 1.000× |
| brief init, dt per head | 1.120× | 1.061× | 1.000× |
| synthetic 70 % local / 30 % global | 1.253× | 1.118× | 1.000× |
| mamba2-2.7b (σ = 0 / 1) | 1.037 / 1.067× | 1.018 / 1.035× | – |
| Nemotron-H-8B (σ = 0 / 1) | 1.094 / 1.118× | 1.054 / 1.066× | – |

Reading:

- Trained models decay much more slowly than the init range suggests (A drifts down).
- With tile-max predicates, the intra-chunk saving on trained checkpoints is 2–12 %.
- The whole-engine saving is smaller still, unless the state GEMMs (chunk-state and state-output, same predicate along
  j or i) are included. CONJECTURED: comparable fractions there.
- Caveat: actual dt = softplus(x·W + dt_bias) can spike at boundaries; σ = 1 is a guess.

---

## 5. Testable claims that would change the design

| # | Claim (label) | Test | Expected effect |
|---|---|---|---|
| D9-F | With τ_q = 30, dropping the floor (ℓ = 0) changes q̂ by ≤ 2(V−K)e^{−30−y_1} in L1 and the gradient by < 1e−7 relative for ε ≥ 1e−6 (OWN-PROVED §2.5) | dense binary64 water-filling oracle, ℓ on vs off, V ∈ {131072, 262144}, ε ∈ [1e−9, 0.5] | Removes the floored set, the min test and one pass-2 branch. More rows bitwise = D8. |
| D9-A | Rows with ε < c never cap; but for realistic teachers ε/c ≥ 31, so mc cannot be sized from the wire (OWN-CHECKED) | count rows with ε < c on production-like teachers | Confirms the candidate certificate is needed; mc = 8–16 is set by measured A, not by a bound. |
| D9-M | The fraction of vocab tiles needing a candidate merge, for BM = 64 rows sharing a branch, is < 10 % on real logits (vocab order correlated with frequency) (OWN-CONJECTURED from §2.6: random order 84 %, frequency-sorted 3 %) | instrument pass 1 on real student logits, mc ∈ {8, 16}, BV = 128 | If < 10 %: a tile-uniform branch with tl.topk merges costs < 5 % of pass 1. If > 30 %: use warp-per-row WarpSelect (vLLM #53267 pattern) or the cost approaches +65 %. |
| D9-K | KL(q*‖q̂₉) ≤ KL(q*‖q̂₈) always (OWN-PROVED §2.4); the L2 gradient error improves ≥ 20 % only on rows where the cap binds | sweep student/teacher pairs, report the cap-binding fraction and error per row class | Restate the > 20 % target as conditional on binding rows; report the binding frequency. |
| D9-E | With the cap binding, student entropy rises vs D8 (OWN-CONJECTURED; 2610.03529 shows the bucket already inflates entropy) | toy training (synthetic teacher, V = 4096) for D8 vs D9, track entropy and ECE | Decides whether D9 needs CE mixing (Busbridge λ = 0.7) to stay calibrated. |
| A12-G | fla's `nt_max = ⌈T/C⌉ + N_max − 1` with sentinel early exit is a valid static grid for the grouped layout (OWN-PROVED §3.3) | assert grouped programs ≤ aligned programs ≤ nt_max for random packings | CUDA-graph capture with no host sync; empty programs cost only launch slots. |
| A12-B | Bitwise packed = per-row holds iff slot offsets ≡ 0 mod the J-tile width and the reference uses the same tile width (§3.4; LIT-W3 §3.7) | offsets 32 vs 16 vs 8, J-tile 32 vs 64 | Fixes the slot alignment to the J-tile width, not to 32 by default. |
| A10-R | On trained checkpoints, intra-chunk lo-tile skipping gives ≤ 1.12× MAC reduction (B ≤ 32), and 1.00× at B = 64 (OWN-CHECKED §4.5) | apply the predicate to A_log/dt_bias of the target model plus measured dt traces | Likely fails the 1.15× target. Re-scope A10 or include the state GEMMs. |
| A10-S | A one-sided split (bf16x2: 2 MMAs; bf16x3: 3 MMAs) matches tf32x3 accuracy classes at 3× and 2× fewer bf16-equivalent MMAs when the other operand is bf16-exact (OWN-REMARK §4.2) | emulate in `verify/float_formats.py`: bf16x2, bf16x3, tf32x3 on fp32 ds × bf16 k; measure dg relative error under strong decay (fla's failure case) | A larger, safer saving than tile skipping. Choose bf16x3 where dg cancellation needs more than 2^−16. |
| A10-C | Skipping lo slices on strong-decay tiles keeps the dA/ddt cotangent within 5e−5 relative only if θ ≤ 0.25 (OWN-CONJECTURED from fla's dg cancellation comment) | dg relative error vs binary64 for θ ∈ {1, 0.25, 0.0625} on Nemotron-H-like heads | Sets θ, or shows that the dg path must stay 2-slice. |

## 6. Sources

D9:
- [Sparse Logit Sampling, arXiv 2503.16870](https://arxiv.org/abs/2503.16870) (FETCHED)
- [Distillation Scaling Laws, arXiv 2502.08606](https://arxiv.org/abs/2502.08606) (FETCHED §G.4)
- [Pre-training Distillation design space, arXiv 2410.16215](https://arxiv.org/abs/2410.16215) (FETCHED)
- [Divergence controls entropy in distillation, arXiv 2610.03529](https://arxiv.org/abs/2610.03529) (FETCHED)
- [ResOPD, arXiv 2610.04882](https://arxiv.org/abs/2610.04882) (FETCHED)
- [The Gradient That Top-k Distillation Never Computes, arXiv 2610.15589](https://arxiv.org/abs/2610.15589) (FETCHED; no cap or water-fill)
- [Sparse KD framework, arXiv 2601.03195](https://arxiv.org/abs/2601.03195) (FETCHED)
- [DistillKit](https://github.com/arcee-ai/DistillKit) (CODE-READ)
- [vLLM PR #53267](https://github.com/vllm-project/vllm/pull/53267) (FETCHED + CODE-READ)
- [LiteTopK, arXiv 2607.11976](https://arxiv.org/abs/2607.11976) (FETCHED)
- [FlashInfer topk.cuh](https://github.com/flashinfer-ai/flashinfer/blob/main/include/flashinfer/topk.cuh) (CODE-READ)
- [Qrita, arXiv 2602.01518](https://arxiv.org/abs/2602.01518) (FETCHED)
- [FlashSampling, arXiv 2603.15854](https://arxiv.org/abs/2603.15854) (FETCHED abstract)
- [Triton tl.topk docs](https://triton-lang.org/main/python-api/generated/triton.language.topk.html) (SEARCH)
- Warmuth–Kuzmin capping / Wang–Lu capped simplex [arXiv 1503.01002](https://arxiv.org/abs/1503.01002) (SEARCH; Euclidean, not KL)
- Csiszár 1975, I-divergence geometry (RECALLED)

A12:
- [PackInfer, arXiv 2602.06072](https://arxiv.org/abs/2602.06072) (FETCHED)
- [FlexAttention, arXiv 2412.05496](https://arxiv.org/abs/2412.05496) and the [blog](https://pytorch.org/blog/flexattention/) (FETCHED)
- [Sparse State Expansion, arXiv 2507.16577](https://arxiv.org/abs/2507.16577) (FETCHED)
- [PackMamba, arXiv 2408.03865](https://arxiv.org/abs/2408.03865) (FETCHED)
- [FCP, arXiv 2605.08524](https://arxiv.org/abs/2605.08524) (FETCHED)
- [K-Search, arXiv 2602.19128](https://arxiv.org/abs/2602.19128) (SEARCH)
- [fla utils/index.py](https://github.com/fla-org/flash-linear-attention/blob/main/fla/ops/utils/index.py), [kda/chunk.py](https://github.com/fla-org/flash-linear-attention/blob/main/fla/ops/kda/chunk.py) (CODE-READ)
- [FA3 tile_scheduler.hpp](https://github.com/Dao-AILab/flash-attention/blob/main/hopper/tile_scheduler.hpp), [flash_prepare_scheduler.cu](https://github.com/Dao-AILab/flash-attention/blob/main/hopper/flash_prepare_scheduler.cu) (CODE-READ)
- [FlashInfer, arXiv 2501.01005](https://arxiv.org/abs/2501.01005) (FETCHED)
- [Thinking Machines, Defeating Nondeterminism in LLM Inference](https://thinkingmachines.ai/blog/defeating-nondeterminism-in-llm-inference/) (FETCHED)
- [Megatron-LM PR #8854](https://github.com/NVIDIA/Megatron-LM/pull/8854) (FETCHED via API; unchanged)

A10:
- [cuBLAS BF16x9, arXiv 2605.16617](https://arxiv.org/abs/2605.16617) (FETCHED)
- [ADP/ESC, arXiv 2511.13778](https://arxiv.org/abs/2511.13778) (FETCHED)
- [Adaptive Precision Cholesky, arXiv 2611.19687](https://arxiv.org/abs/2611.19687) (FETCHED)
- [Mixed-precision OOC Cholesky, arXiv 2410.09819](https://arxiv.org/abs/2410.09819) (FETCHED)
- [Adaptive Precision ILU, arXiv 2611.28235](https://arxiv.org/abs/2611.28235) (FETCHED)
- [Graillat et al. adaptive SpMV](https://hal.archives-ouvertes.fr/hal-03561193) (SEARCH)
- [EmuGEMM, arXiv 2606.25453](https://arxiv.org/abs/2606.25453) (FETCHED; no per-tile selection)
- [Ootomo et al. automatic precision selection, arXiv 2303.08989](https://arxiv.org/abs/2303.08989) (FETCHED)
- [Triton semantic.py](https://github.com/triton-lang/triton/blob/main/python/triton/language/semantic.py) (CODE-READ)
- [Triton PR #7592](https://github.com/triton-lang/triton/pull/7592) (FETCHED)
- [fla gated_delta_rule chunk_bwd.py](https://github.com/fla-org/flash-linear-attention/blob/main/fla/ops/gated_delta_rule/chunk_bwd.py), chunk_fwd.py, utils/solve_tril.py (CODE-READ)
- Checkpoints: [AntonV/mamba2-2.7b-hf](https://huggingface.co/AntonV/mamba2-2.7b-hf), [nvidia/Nemotron-H-8B-Base-8K](https://huggingface.co/nvidia/Nemotron-H-8B-Base-8K) (A_log and dt_bias range-read)
- [LongMamba, arXiv 2504.16053](https://arxiv.org/abs/2504.16053) and [DeciMamba, arXiv 2406.14528](https://arxiv.org/abs/2406.14528) (SEARCH)

## 7. Local copies and scripts

- `scratch/coord1/lit-w4/dl/arxiv/*.{html,txt}`: papers. `dl/{flashinfer,fa3,triton,distillkit,gh,blog}/`: code, PRs
  and blogs. `dl/fla_repo`, `dl/mamba_repo`: shallow clones. `dl/hf/*/tensors.json`: checkpoint `A_log`/`dt_bias`.
- `scratch/coord1/lit-w4/tools/h2t.py`: stdlib HTML to text. `tools/st_fetch.py`: safetensors range reader.
- `scratch/coord1/lit-w4/chk/d9_stream_topk.py`: admission and merge model, ε/c table (§2.5–2.6), seed 0.
- `scratch/coord1/lit-w4/chk/a10_skip_fraction.py`: skippable lo-tile model, init and synthetic distributions (§4.5),
  seed 0.
- `scratch/coord1/lit-w4/chk/a10_checkpoint_decay.py`: checkpoint decay statistics and skip fractions (§4.5), seed 0.
