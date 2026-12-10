# LIT-I1-I2 — literature scout report (lit-i, coord1 wave 3)

Scope: I1 (wide / asymmetric tiled online softmax, GQA group broadcast, band + sink, backward) and I2 (CSR varlen
compaction, segmented operators, packing statistics, CP/EP traffic, guard thresholds).
Scratch: `/workspace/claude-work/scratch/coord1/lit-i/` (`dl/` = downloaded sources, `calc/` = two small model scripts).

Provenance labels (every item carries one):
- **CODE-READ** — source file downloaded this session and read; `repo:path:line` given (main branch, 2026-12-03, unless a commit is named).
- **FETCHED** — web page / paper / issue downloaded this session and read.
- **SNIPPET** — seen only in a search-engine summary, not opened. Weak evidence.
- **RECALLED** — from memory, not re-checked this session. Weak evidence.
- Statements of my own: **PROVED** (proof given), **VERIFIED NUMERICALLY** (script + seed given), **CONJECTURED**.

---------------------------------------------------------------------------------------------------------------------

## §1 Summary (the 12 points that matter for I1/I2)

1. **No production kernel keeps a 512-wide fp32 O accumulator in ≤192 KiB of SRAM.** FlashMLA (SM90 dense decode,
   D_QK=576, D_V=512): BLOCK_M=64, BLOCK_N=64, **≈225 KiB of SMEM** (Q 72 KiB + two K buffers 72 KiB each, V aliased
   onto K) **plus a 64×512 fp32 O in registers (128 KiB)**, split into two 64×256 halves, one per warpgroup, with a
   shared running max ("seesaw" schedule). FA4/SM100 MLA: `num_hdimv_splits = 2`, O0/O1 live in TMEM (512 columns).
   FA3 hdim 256: tile 128×80 "hits the limit of smem", O in registers. So the charter's 192 KiB budget, if it counts
   the binary32 accumulators, is about 2× tighter than what shipping kernels use (CODE-READ, FETCHED).
2. **Asymmetric 192/128 is native in the forward of FA3 (Hopper only), FA4 (SM100), cuDNN, and FlexAttention, but
   the backward usually pads.** FA3 backward sets `head_size_v_rounded = head_size_rounded = round(max(192,128))`
   and only compiles hdim==hdim_v backward kernels. FlexAttention rounds `QK_HEAD_DIM_ROUNDED = next_power_of_two(192)
   = 256` inside the Triton kernel (so QK^T work is 33 % larger). FA2 requires V to have the QK head dim. Native
   192 = 128 + 64 split-K is the way to avoid the padding in a power-of-two tile language (CODE-READ).
3. **GQA without replication is done three ways:** (i) the q-head → kv-head index map, with one program per q head
   and K/V reuse through L2 (FA2 forward, Flex forward); (ii) **PackGQA**, where the G q-heads go into the rows of
   one tile, row = token·G + head (FA3 forward, FA4 forward and SM100 backward, vLLM's FA3 fork); (iii)
   **KV-stationary group loop in backward**, where dK/dV stay in fp32 on-chip across all G heads (Flex backward,
   FA4 SM100 backward `head_loop` / pack). FA3 published a guard for (ii): pack iff
   `nopack_eff < 0.9 · pack_eff` (tile-quantization efficiency), and always pack for varlen (CODE-READ).
4. **PROVED + VERIFIED NUMERICALLY (§2.3):** with the same rows per program, PackGQA never visits more causal K/V
   tiles than per-head programs, and visits the same number when R = BN. Its gain is tile quantization at short or
   varlen q and no ×G HBM footprint. It does not save K/V traffic in long prefill. Saving traffic needs a head loop
   with G accumulators, or the backward's dK/dV (which are shared across the group anyway).
5. **Sinks have three conventions in the wild.** vLLM FA3 fork and FA4 fold the sink into the softmax denominator,
   and their returned lse **includes** the sink. FlashMLA returns lse **excluding** the sink and rescales
   `o ← o·e^{lse}/(e^{lse}+e^{s})`. The gpt-oss Triton reference initialises the running max to the sink.
   FA4 is max-safe (rescale correction when s > row max). vLLM's finalize computes `exp2(log2e·s − max)` with no
   guard, so its lse overflows to +inf when s − max > ~88.7 (CODE-READ). dsink formula everywhere:
   `ds_h = −Σ_t exp(s_h − lse_t)·Δ_t`, with Δ_t = rowsum(dO∘O) (− dLSE) (CODE-READ FA4, FETCHED MagiAttention).
6. **GQA backward accumulation varies widely.** FA2 allocates dK/dV "expanded" ×G in the *input dtype* (bf16),
   then `at::sum_out`, which means G per-head roundings to (1,8,7) before the group sum. FA3 does fp32 TMA
   bulk-reduce-add into `dk_accum/dv_accum`; its deterministic mode orders the G adds with semaphores and is
   unsupported for hdim 256. FA4 SM100 keeps dK/dV in TMEM across the packed group, with no fp32 accumulate and no
   postprocess. FA2 deterministic mode allocates `nsplits = ceil(#SM/(B·H))` copies of the fp32 dQ accumulator
   (CODE-READ).
7. **FA varlen tiles never straddle segments.** The grid runs per (sequence, m-block), out-of-range m-blocks return
   early, and FA3/FA4 precompute per-sequence block counts and use a varlen persistent scheduler. Straddling tiles
   appear only with "document masking over one packed stream" (FlexAttention BlockMask). Flex reports that applying
   the mask elementwise costs **15–20 %**, hence the "full vs partial block" split (CODE-READ, FETCHED).
8. **The Mamba-2/causal-conv1d varlen paths have a documented bug class at segment boundaries.**
   - Masking by multiplying with 0 spreads `0·inf = NaN` across segments that share a chunk (mamba #1082, fix PR
     #1083 uses select plus a chunk-purity skip).
   - Gradients of padding (seq_idx < 0) leaked into dW/db/initial state (causal-conv1d #140; the fix costs
     +18–21 % backward time).
   - Out-of-bounds seq_idx tail reads in the channel-last forward (#117).
   - uint32 offsets silently wrap at 2^32 elements (#114).
   - 2·#seq+1 host syncs per call (#969).
   - Triton re-specialises when the length changes 1023→1025 (#1056).
   (FETCHED, all 2025–2026.)
9. **Straddling-chunk policy for the chunked scan:** mamba_ssm masks *physical* chunks by seq_idx, so a chunk can
   straddle segments. vLLM splits into *logical* chunks at both sequence and physical-chunk boundaries (no
   straddling, per-sequence initial states). Megatron feeds padded cu_seqlens and turns trailing padding into an extra
   sequence. Model numbers (§3.8): for short SFT-like sequences (median 100) logical/physical chunk programs = 1.93×;
   for RL-like (median 1000) = 1.07×.
10. **Packing statistics (published):**
    - Up to 50 % padding in common NLP datasets and 89 % on GLUE-CoLA@128; packing gives 2× on BERT phase 2
      (Krell et al.).
    - Mistral-7B, FLAN-20k: random padding 1671 tok/s; minibatch packing with position ids 2289 (1.37×); offline
      packing with position ids 3191–3314 (1.91–1.98×).
    - Cross-contamination (no position ids) raised validation loss to 1.294 vs 1.221 at equal steps (Kundu et al.).
    - RL rollouts: the longest response is 25–32× the median (RollPacker).
    - No paper or framework publishes a pad_ratio threshold for *when* unpadding pays. HF unpads whenever an
      attention mask is present (threshold 0, per layer, with 2 host syncs).
11. **Parallelism padding is easy to miss.**
    - TE's THD context parallelism splits each sequence's *padded* length into 2·CP chunks (`cu_seqlens_padded`),
      so packed CP still pads each sequence to a multiple of 2·CP.
    - Megatron MoE `pad_routing_map` flips 0→1 in the routing map so every expert gets a multiple of the
      quantization alignment. That is extra dispatched rows ≤ E·(m−1).
    - Dynamic-CP: 1.48× (GitHub) and 1.25× (CommonCrawl) over pure packing. ByteScale names "redundant
      communication" from packing to the context length.
12. **Biggest gaps:**
    - No published dense *training* kernel (fwd+bwd) for D_QK = D_V = 512 with GQA. FA4 accepts (512,512) and
      (64,512) in the forward, and the only 512-wide backward found is sparse-MLA-specific.
    - No published measured pad_ratio distribution for RL training micro-batches.
    - No published crossover threshold for compaction.

---------------------------------------------------------------------------------------------------------------------

## §2 I1 findings

### 2.1 (a) Wide heads: D = 512 / 576

**FlashMLA, Hopper dense decode** (commit `ba89a34`, the last one with SM90; `main` has since dropped Hopper per the
2026-09-30 notice in the README, FETCHED):
- `csrc/kernels/sm90/decode/dense/config.h` (CODE-READ): `BLOCK_SIZE_M = 64`, `PAGE_BLOCK_SIZE = 64`,
  `HEAD_DIM_K = 576`, `HEAD_DIM_V = 512`.
- `traits.h` (CODE-READ):
  - 256 threads, i.e. two warpgroups.
  - QK^T is one GEMM of shape M=64, N=64, K=576. PV is two GEMMs of shape M=64, N=**256 (=512/2)**, K=64.
  - `SharedMemoryPlan` holds sQ (64×576 bf16) and sK0, sK1 (64×576 each); sV is a transposed *view* of sK (MLA:
    V = first 512 columns of K). It also holds sP0 (64×64), plus m/l/scale vectors and 9+9 TMA barriers.
  - My arithmetic: 3·73,728 + 8,192 + 1,280 + 144 ≈ 230.8 KB ≈ **225.4 KiB SMEM**.
- Deep-dive doc `docs/20250422-new-kernel-deep-dive.md` (FETCHED):
  - "Each 64×512 output matrix occupies 32,768 32-bit registers" (128 KiB). O is split into O_L, O_R (64×256),
    one per warpgroup.
  - The "seesaw" schedule interleaves two KV blocks with a **shared running max** m. The order is: WG0 computes
    p0, m_new0, scale0 and updates O_L; WG1 computes p1, m_new1 and updates
    `O_R·(scale0·scale1) + p1·V_1R`; then WG0 rescales `p0 ← p0·scale1`; then WG1 adds `p0·V_0R`; then WG0
    updates `O_L·scale1 + p1·V_1L`.
  - The doc says this is mathematically equivalent to online softmax.
  - Fine-grained pipelining: a 64×576 K block arrives as 9 TMA copies of 64×64, and each GEMM k-step starts as
    soon as its piece lands.
  - Compute/memory ratio ≈ 2·h_q·s_q. The kernel is compute-bound on H800 when h_q·s_q ≥ 128 (throttled
    865 TFLOP/s ÷ 3.35 TB/s ÷ 2).
  - Measured: up to 660 TFLOP/s and 3000 GB/s on H800.
- Takeaway for I1(a), CONJECTURED design consequences:
  1. Splitting D_V across *slices that share one S/P tile* costs nothing in FLOPs. Only the row statistics
     (m, l) have to be shared, and FlashMLA shares m through SMEM between the warpgroups.
  2. Splitting D_QK is a K-dimension (reduction) split into one fp32 S tile. It must finish before the softmax.
  3. Giving each D_V slice its own program means recomputing S once per slice: with 4 slices that is
     4·(2·R·BN·512) QK FLOPs plus 4·(2·R·BN·128) PV FLOPs, i.e. **2.5×** the FLOPs of one program. See Q2 in §5.

**FA3 (Hopper) — `hopper/tile_size.h` (CODE-READ):**
- hdim ≤ 64 with `headdim_v == 512` (the "qv"/absorbed-MLA mode): tile {64, 64}, line 18.
- hdim 192: {128, 128} when hdim_v ≤ 128, otherwise {128, 112} — "128 x 112 hits the limit of smem" (line 37).
- hdim 256: {128, 80} — "128 x 80 hits the limit of smem" (line 39).
- `hopper/flash_api.cpp:782-791` (CODE-READ): different V head dim is allowed only for
  (Q/K ∈ (128,192], V ∈ (96,128]) or (Q/K ≤ 64, V ≤ 512); **Hopper only**; V > 256 needs fp16/bf16.
- `q_v` (MLA absorbed query) requires hdim_v ≥ 256 (`flash_api.cpp:1030`).
- `generate_kernels.py:139-145`: forward kernels exist for (192,128), (64,256) and (64,512); **backward kernels only
  for hdim == hdim_v ∈ {64, 96, 128, 192, 256}**.

**FA4 / CuTeDSL (Hopper + Blackwell), `flash_attn/cute/interface.py:134-150` (CODE-READ):**
- SM90 accepts any 8 ≤ d ≤ 256.
- SM100/SM110 accepts:
  - d ≤ 128;
  - `is_deepseek_shape` (192,128);
  - `is_deepseek_mla_absorbed_shape`: (64,512) **or (512,512)**;
  - (256,256).
- `flash_fwd_mla_sm100.py:224,273-285`: `num_hdimv_splits = 2`, `SM100_TMEM_CAPACITY_COLUMNS = 512`, S stages plus
  O0 and O1 (each hdimv/2 per CTA-group) allocated in TMEM, with an assert that they fit.
- **Lazy rescaling:** `interface.py:1225` sets `mla_fwd_rescale_threshold = 8.0` (0 for sparse KV with grad).
  `softmax.py:357-361` keeps the old max and skips the O rescale when the max rose by less than τ = 8 in log2
  units, so P ≤ 2^8 before the final normalisation (CODE-READ).
  - Exactness argument (PROVED, short): the final O/l uses one consistent reference max per row, so the result is
    algebraically identical. The only cost is P values up to 2^τ, which is safe for fp32 accumulators and for
    bf16 P (relative rounding).
  - For fp8 e4m3 P (max 448), τ ≤ 8 is needed (2^8 = 256 < 448).
- Backward with D_V = 512 exists only for **sparse MLA**: `flash_bwd_mla_sm100.py`, plus separate dQ/dQv and dK
  GEMM kernels (`flash_bwd_mla_dq_dqv_sm100.py`, `flash_bwd_mla_dk_sm100.py`, CODE-READ headers).
  - "recompute_P" option: recompute S^T = V_latent·Qv^T (+ K_rope·Q_rope^T) instead of saving P.
  - Deterministic mode is not supported there (`interface.py:2954`).
- I found **no dense GQA training backward for D_QK = D_V = 512** in FA2/FA3/FA4/FlashMLA. FlashMLA's "dense MHA
  prefill/backward" on SM100 is NVIDIA's CUTLASS FMHA, with up to 1460 TFLOP/s fwd and 1000 TFLOP/s bwd on B200
  per the README (FETCHED). The README does not state its head-dim coverage.

**ThunderMLA** (Hazy Research blog, 2025-03-04, FETCHED): a decode megakernel driven by an instruction tensor, with a
static scheduler and a "makespan backwards" scheduler for variable-length requests. The claim is 20–35 % faster than
FlashMLA on diverse workloads, from tail-effect removal. The blog states no 576/512 tile details.

### 2.2 (b) Asymmetric D_QK = 192, D_V = 128

| implementation | forward | backward | evidence |
|---|---|---|---|
| FA2 (csrc) | **must pad**: `CHECK_SHAPE(v, ..., head_size)` | same | CODE-READ `csrc/flash_attn/flash_api.cpp:442,888` |
| FA3 (hopper) | native (192,128) kernel, SM90 only | **V padded to 192 inside the kernel**: `head_size_rounded = round_up_headdim(max(hd, hd_v)); head_size_v_rounded = head_size_rounded` | CODE-READ `hopper/flash_api.cpp:1371-1372`, `generate_kernels.py:144-145` |
| FA4 (cute) | native on SM100 (`is_deepseek_shape`), SM90 generic ≤256 | dK/dV accum allocate `head_dim_v_rounded` separately (`interface.py:2421-2455`); whether the main bwd kernel computes on 128 or pads was not checked | CODE-READ |
| cuDNN SDPA | 192/128 supported (Hopper, Blackwell DC); SM120 bwd = two-kernel split where "d_v may pad" | same | SNIPPET (cuDNN docs, support matrix "9.18.1") |
| FlexAttention (Triton) | `QK_HEAD_DIM_ROUNDED = next_power_of_two(192) = 256`, `V_HEAD_DIM_ROUNDED = 128`, masked loads (`SAFE_HEAD_DIM=False`) | same rounding in bwd template (`dk` is `BLOCK_N1×QK_HEAD_DIM_ROUNDED` fp32) | CODE-READ `torch/_inductor/kernel/flex/common.py:473-490`, `flex/templates/flex_backwards.py.jinja` |
| vLLM MLA prefill | slices outputs `[..., :v_head_dim]` after the prefill/context kernels, which implies some backends return padded-V outputs | — | CODE-READ `vllm/model_executor/layers/attention/mla_attention.py:3601-3602`; RECALLED: older vLLM padded V to the QK dim for FA2 |

CONJECTURED consequence for I1(b):
- In a power-of-two tile language, "native 192" means QK^T = Q[:, :128]·K[:, :128]^T + Q[:, 128:]·K[:, 128:]^T,
  two dots accumulated into one fp32 S tile.
- Under padding to 256, QK^T costs 256/192 = 1.33×. Under padding V to 192 (FA2-style), PV costs 192/128 = 1.5×.
  In SRAM, the V tile and dO/dV tiles grow 1.5×.

### 2.3 (c) GQA without K/V replication

- **FA2 decode trick** (CODE-READ `csrc/flash_attn/flash_api.cpp:432-436`): when seqlen_q = 1 and h > h_k (no
  window, no dropout, no alibi), `q` is reshaped from (b, 1, h_k·G, d) to (b, G, h_k, d). The G heads then become
  the seqlen_q dimension ("seqlenq_ngroups_swapped").
- **FA3 PackGQA** (CODE-READ `hopper/heuristics.h:9-17`, `hopper/flash_api.cpp:426-439`):
  - Always on for SM8x, paged-KV-non-TMA, and split-KV.
  - For varlen q: **always** packs.
  - Otherwise packs iff `seqlen_q/roundup(seqlen_q, BM) < 0.9 · (seqlen_q·G)/roundup(seqlen_q·G, BM)`.
  - The grid runs over num_head_k when packed (`hopper/tile_scheduler.hpp:19`).
- **Packed row layout:** in vLLM's FA3 fork, `bidh_mi = (row % qhead_per_khead) + bidh_kv*qhead_per_khead`
  (CODE-READ `vllm-project/flash-attention:hopper/mainloop_fwd_sm90_tma_gmma_ws.hpp:1213`), i.e. row = token·G +
  head (token-major, head-minor). FA4: "row r of the packed sequence = head r % qh at token r // qh"
  (`flash_attn/cute/pack_gqa.py:40-47`).
- **FA2/Flex forward:** one program per q head, with the kv head obtained as h // G. K/V reuse across the G programs
  depends on L2. FA3's dynamic scheduler swizzles head sections so that K/V of a section fit a 32 MB L2 budget
  (`hopper/tile_scheduler.hpp:222-260`, CODE-READ).
- **The gpt-oss reference Triton kernel replicates:** `k.repeat_interleave(repeat_kv, dim=2)`
  (CODE-READ `openai/gpt-oss:gpt_oss/triton/attention.py:118-119`).

**PROVED (counting), VERIFIED NUMERICALLY.**

Claim: for causal attention with R rows per program and key tile BN, the number of K/V tiles visited by token-major
PackGQA is at most that of per-head programs, with equality when R = BN and G | R.

Proof:
- Per-head: V_u = G·Σ_{i=1}^{N/R} ⌈iR/BN⌉.
- Packed: program j covers tokens up to ⌈jR/G⌉ − 1, so V_p = Σ_{j=1}^{GN/R} ⌈(jR/G)/BN⌉.
- With R = BN, the packed term is ⌈j/G⌉, which takes each value m = 1..N/R exactly G times. So
  V_p = G·Σ m = V_u.
- In general, a finer token granularity per program can only lower each ceiling.

Script `scratch/coord1/lit-i/calc/packgqa_count.py`, exhaustive grid N∈{1000,1024,4096,4100}, G∈{1,2,4,8},
R∈{32,64,128,192}, BN∈{32,64,80,128,176}:
- 0 cases with packed > unpacked.
- N=4096, G=4, R=BN=128: 2112 = 2112.
- R=128, BN=80: 3432 → 3354 (−2.3 %).

Consequence: "each loaded K/V tile serves the 4 heads" removes the ×4 HBM footprint and helps short or varlen q. It
does **not** cut long-prefill K/V tile traffic per query row unless one program keeps the K/V tile while it loops
over G row blocks, which needs G O-accumulators.

### 2.4 (d) Sliding window and learned sinks

**Windows.**
- FA2/FA3 semantics: `window_size=(left,right)`; query i sees `[i + Sk − Sq − left, i + Sk − Sq + right]`
  (README, FETCHED).
- Tile skipping: `n_block_min = (m_block·BM + Sk − Sq − left)/BN` (CODE-READ `csrc/flash_attn/src/flash_fwd_kernel.h:92-95`).
- FA3 adds `attention_chunk` (chunked local attention), which clamps both window sides to `chunk − 1`
  (`hopper/flash_api.cpp:154-157`).
- FA3 local mode uses smaller BN (hdim 256 local: 64; hdim 192 local: 96).
- gpt-oss Triton band kernel: `lo = max(start_q, start_q + start_m·BM − BANDWIDTH)`,
  `too_old = k < q − BANDWIDTH + 1`, which is the brief's band t−W < j ≤ t (CODE-READ `gpt_oss/triton/attention.py:62-71`).
- RECALLED: gpt-oss alternates dense and banded layers with W = 128.

**Sinks (one logit per q head, no value vector).**
- **gpt-oss reference fwd** (CODE-READ `attention.py:54,90-92`):
  - `m_i` is initialised to the sink, which makes the max sink-safe.
  - Finalisation: `z = l + exp(sink − m)`, `o = acc/z`.
  - The stored M is `m + log(l)`, which **excludes** the sink.
  - The kernel is forward-only (no backward in the autograd Function). It uses fp32 P·V with `allow_tf32=False`, so
    P is not rounded to bf16 before PV.
- **vLLM FA3 fork `s_aux`** (CODE-READ `vllm-project/flash-attention:hopper/softmax.h:156-174`,
  `mainloop_fwd_sm90_tma_gmma_ws.hpp:1188-1220`, `flash_api.cpp:1245-1255`):
  - The sink is added only in `finalize_aux`: `sum = row_sum + exp2(log2e·s − max_scaled)`.
  - lse **includes** the sink.
  - Under split-KV it is added only for split 0.
  - `s_aux` must be bf16.
  - Under PackGQA the sink is looked up per row as `row % G`.
  - **No max guard:** if s − rowmax > ~88.7, `sum = inf`, so o = 0 (the correct limit) but lse = +inf (wrong).
    CONJECTURED from code; not run.
  - Forward-only: vLLM is an inference engine.
- **FA4 `apply_learnable_sink`** (CODE-READ `flash_attn/cute/softmax.py:47-73`):
  - If the sink exceeds the row max, it rescales by `correction = exp2(rowmax − s)` and makes the sink the new max.
    Otherwise it adds `exp2(s − rowmax)`.
  - Docstring: "If all keys are masked, a finite sink gives zero output and LSE equal to the sink."
  - lse includes the sink. Accepted dtypes are fp16/bf16/fp32.
- **FlashMLA** (FETCHED README): `attn_sink` scales the output by `exp(lse)/(exp(lse)+exp(attn_sink))` and "has no
  effect on the returned `lse`". So lse **excludes** the sink, which is the opposite convention to FA4/vLLM.
- **MagiAttention "FFA with Attention Sink"** (FETCHED, sandai-org blog):
  - Forward: `LSE~ = log(exp(LSE) + exp(LSE_sink))`, `O~ = O·exp(LSE − LSE~)`, applied as post-processing.
  - Backward: Δ~ = rowsum(O~∘dO) is unchanged; dS is unchanged given LSE~;
    `dsink = −Σ_i exp(sink − LSE~_i)·Δ~_i`, computed as a pre-processing kernel.
  - The dsink reduction is deterministic: a block-reduce, then the last block finishes after a memory fence.
  - Supports 1–8 sink tokens per head, sink dtype fp32 only.
  - Under context parallelism, dsink partials need an all-reduce (`MAGI_ATTENTION_DSINK_ALL_REDUCE_OP`).
- **FlexAttention:**
  - No sink argument. `return_aux=AuxRequest(lse=True)` exists (SNIPPET, PyTorch docs).
  - Gradient flow through the returned lse is RECALLED/uncertain.
  - Unsloth implements gpt-oss sinks via FlexAttention and says FA3 lacks a sink backward (SNIPPET).
  - A MiniMax paper (arXiv 2606.13392) found no consistent perplexity gain from GPT-OSS sinks (SNIPPET).

### 2.5 (e) Backward kernels: dK/dV accumulation across the group, and determinism

| impl | dK/dV for GQA | precision / workspace | deterministic mode | evidence |
|---|---|---|---|---|
| FA2 | per-q-head CTAs write `dk_expanded/dv_expanded` of shape (b, s_k, **h**, d) in **input dtype**, then `at::sum_out` over G | ×G workspace in bf16; each per-head dK is rounded to (1,8,7) before the group sum | `dq_accum` zero-initialised with `nsplits = ceil(#SM/(b·h))` fp32 copies | CODE-READ `csrc/flash_attn/flash_api.cpp:927-946,1006-1010,1162,1239-1242` |
| FA3 | per-q-head CTAs, fp32 `SM90_BULK_REDUCE_ADD` (TMA) or `atomicAdd` into `dk_accum/dv_accum` (h_k, s_k_rounded·d), then a convert kernel | fp32 accumulation; workspace 2·h_k·s_k·d·4 B; G reduce-adds per KV tile | semaphores `dk_semaphore/dv_semaphore[(n_block, b, h_k)]` serialise the G adds; **not supported for hdim 256** | CODE-READ `hopper/epilogue_bwd.hpp:323-510`, `hopper/flash_api.cpp:1373,1488-1547` |
| FA4 SM100 | **PackGQA in bwd**: G heads in the Q-tile rows, one tile per KV head, "dK/dV stay in TMEM across the group (no fp32 accumulate, no dK/dV postprocess)". `head_loop` for hdim 256 loops the remaining sub-groups inside the CTA. Fold candidates: powers of 2 dividing G, capped by tile_m (and by `_BWD_MAX_PACK`, value not read) | single rounding of dK/dV | dQ semaphores; dK/dV semaphores only when the postprocess path is used; no determinism on SM120 or in sparse MLA bwd | CODE-READ `flash_attn/cute/pack_gqa.py:40-47`, `interface.py:2351-2470`, `config.py:2560-2960` |
| FA4 dsink | `dsink_row_term = −exp(s − lse)·dpsum` (prob 1 if lse = −inf), one CTA per head (`DSinkReduceKernel`) or folded into the dQ postprocess | fp32 | fixed-order block reduction | CODE-READ `flash_attn/cute/flash_bwd_postprocess.py:37-108` |
| FlexAttention | KV-stationary dK/dV program: "load K and V: they stay in SRAM throughout the inner loop", `for off_g in range(0, GQA_SHARED_HEADS)` accumulates fp32 `dk, dv` (BLOCK_N1×D_rounded); dQ computed by *separate* programs (`num_pids = NUM_KV_BLOCKS + NUM_Q_BLOCKS·GQA_SHARED_HEADS`) | no atomics, no ×G buffer | deterministic by construction; the blog says it "recomputes more intermediates than FAv2" (90 % fwd / 85 % bwd of FA2) | CODE-READ `torch/_inductor/kernel/flex/templates/flex_backwards.py.jinja:59-62,285-292`; FETCHED pytorch.org/blog/flexattention |

---------------------------------------------------------------------------------------------------------------------

## §3 I2 findings

### 3.1 FlashAttention varlen (`*_varlen_func`, cu_seqlens, unpad/pad)

**Tiles never straddle segments.**
- FA2 launches a grid over (m_block up to ⌈max_seqlen_q/BM⌉, batch, head) and returns early when
  `m_block·kBlockM ≥ actual_seqlen_q` (CODE-READ `csrc/flash_attn/src/flash_fwd_kernel.h:90`). Causal and local
  limits come from each sequence's own lengths.
- FA3 runs `prepare_varlen_num_blocks` with a `VarlenDynamicPersistentTileScheduler` (CODE-READ
  `hopper/flash_api.cpp:607-658`, `tile_scheduler.hpp:506-533`).
- FA4 builds a per-batch tile cumsum (`_compute_tile_cumsum`) and uses a binary-search batch lookup above a batch
  threshold (`interface.py:330-411,2473-2498`).
- The only waste is per-sequence tile quantization: Σ_b (⌈L_b/BM⌉·BM − L_b) rows.
- FA4 scratch for varlen backward adds "one tile of slack per sequence" (`interface.py:2401-2406`).

**`flash_attn/bert_padding.py:98-128` (CODE-READ):**
- `unpad_input` does `torch.nonzero(mask)` and `seqlens.max().item()`, which are **two device→host syncs**. It then
  gathers rows with `torch.gather` ("faster than indexing").
- `pad_input` scatters rows back into zeros.
- HF transformers keeps the `.item()`: "required to prevent a performance regression (#46693)" (CODE-READ
  `src/transformers/modeling_flash_attention_utils.py:345`).
- HF unpads **inside every attention layer** whenever `attention_mask is not None` (`:847-853`). No threshold.

**HF padding-free docs** (FETCHED `huggingface.co/docs/transformers/main/padding_free`):
- `DataCollatorWithFlattening` packs once at the input.
- Inferring boundaries from position_ids "forces device-to-host syncs" and graph breaks.
- Linear-attention and conv models (GDN, Mamba) need `return_seq_idx=True`. "Without the right kernels, the model
  falls back to reference implementations that ignore the boundary kwargs and mix tokens across samples … Nothing
  raises an error or warning."

### 3.2 Masked packing in one stream (FlexAttention document masking)

From pytorch.org/blog/flexattention (FETCHED):
- `mask_mod = document_id[q] == document_id[kv]` (plus causal).
- `BlockMask` stores per-q-block KV-block lists, split into **full** blocks (no mask applied) and **partial**
  blocks (mask applied).
- "applying masking to every single computed element is actually quite expensive – our benchmarks see about a
  **15-20 % degradation**."
- Recomputing the BlockMask costs "hundreds of microseconds" and is needed whenever the document layout changes,
  i.e. every batch.
- Default block 128. FlexAttention reaches 90 % of FA2 forward and 85 % of FA2 backward.

### 3.3 Mamba-2 SSD and causal-conv1d varlen

**mamba_ssm** (CODE-READ `mamba_ssm/ops/triton/ssd_combined.py`):
- `seq_idx` has shape (batch, seqlen). Chunks are *physical* (chunk_size), so a chunk can contain several segments.
- Cross-segment terms are masked by `scale = tl.where(seq_idx_m == seq_idx_last, exp(min(dA_last − dA_m, 0)), 0)`
  (`:158`). Note the `min(·,0)` clamp guarding exp overflow.
- `cu_seqlens` is used only to return per-sequence final states (`varlen_states`), and only with batch == 1
  (`:392-397`).
- Upstream allows one `initial_states` per batch row, not per packed sequence.

**causal-conv1d:**
- `seq_idx` is **channel-last only** (`TORCH_CHECK`, CODE-READ `csrc/causal_conv1d.cpp:193,315`).
- `seq_idx` and `return_final_states` are mutually exclusive.
- The reference implementation masks taps by `seq_idx_window == seq_idx` and zeroes outputs where seq_idx < 0
  (`causal_conv1d_interface.py:150-175`).
- Megatron requires causal-conv1d ≥ 1.4.0 for `seq_idx` (CODE-READ `megatron/core/ssm/packed_seq_helpers.py:61-73`).

**vLLM** (CODE-READ `vllm/v1/attention/backends/mamba2_attn.py:27-87`, `layers/mamba/ops/ssd_chunk_scan.py`, `ssd_combined.py`):
- `compute_varlen_chunk_metadata` splits into **logical chunks** at both sequence boundaries and physical-chunk
  boundaries (`room = chunk_size − (pos % chunk_size)`).
- Kernels launch one program per logical chunk (`cu_chunk_seqlens`) and mask only by `chunk_size_limit`.
- Per-sequence `initial_states` of shape (B, H, P, N) are supported.
- All metadata is built on the CPU from `query_start_loc` (`async_tensor_h2d`).

**Megatron** (CODE-READ `megatron/core/ssm/packed_seq_helpers.py:26-58`, `mamba_mixer.py:1042-1092`):
- `build_packed_seq_idx` uses `cu_seqlens_q_padded` when available. Tokens after `cu_seqlens[-1]` become one extra
  "sequence".
- `repeat_interleave(..., output_size=total_tokens)` avoids a host sync.
- The inference prefill path "avoids `.item()` calls and data-dependent control flow, enabling CUDA graph
  compatibility".
- Megatron also ships `causal_conv1d_varlen_carry_states` and `mamba_chunk_scan_combined_varlen`.

**PackMamba** (arXiv 2408.03865, FETCHED abstract): modified parallel operators avoid passing information between
sequences; 3.06× (1.4B) and 2.62× (2.8B) over single-sequence processing on A100.

### 3.4 Known bugs at segment boundaries (all FETCHED via GitHub API, 2025–2026)

| ref | failure | lesson for impl/ and verify/ |
|---|---|---|
| state-spaces/mamba #1082, fix PR #1083 (open, 2026-11-18) | In a packed batch, inf/NaN in sequence A's x or B makes sequence B's output and final state non-finite. Three kernels mask with `scale = where(match, decay, 0)` and then **multiply**; `0·inf = NaN`. The fix selects with `tl.where` and sanitises only chunks that straddle a boundary ("chunk-purity skip", since seq_idx is non-decreasing within a chunk). | Mask with select, never multiply. Test: inf in one segment ⇒ other segments finite. (a3 `conv_bwd` already selects: `impl/a3_short_conv.py:48`.) |
| Dao-AILab/causal-conv1d #140 (open, 2026-11-29) | Padding (seq_idx < 0) received nonzero gradient: "128 input entries, 64 weights, 16 biases and 48 initial-state entries" in a 2-row example. Backward matched negative ids to each other and summed all output gradients into the bias. The fix made the CUDA-graph bwd 45.7→54.2 µs (all ids valid) and 45.9→55.4 µs (half padded). | Padding rows must have zero cotangent *and* must not feed dW/db. Test with NaN in padding upstream gradients across a tile boundary. |
| causal-conv1d #117 (open, 2026-08-01) | Out-of-bounds `seq_idx` read in the channel-last fwd when the length does not fill the last kernel chunk. Regression lengths 63/64/65, 127/128/129, 256/257. | Non-divisible edge lengths around tile multiples. |
| causal-conv1d #114 (open, 2026-07-27) | `uint32` offsets wrap once the buffer spans ≥ 2^32 elements: **silent corruption, no fault, no NaN**. The Triton varlen kernel uses int32. | Production shapes hit this: T_tot·C ≥ 2^31 (signed) at T_tot ≥ 524,288 for C = 4096, ≥ 322,639 for C = 6656 (my arithmetic). Packed buffers need int64 offsets. |
| causal-conv1d #67, #101 | IMA (illegal memory access) with seq_idx in training | — |
| mamba #969 (open, 2026-06-11) | `compute_dacs_segsum_triton_varlen` (Mamba-3) does `2·num_sequences+1` `.item()` syncs per call: "~3,700 pipeline stalls (~100–200 ms) per prefill wave" for 29 layers × 64 prompts. Proposed fix: on-device `searchsorted`. | Zero-host-sync rule: the CSR metadata must be built once, on device or by the loader. |
| mamba #1056 (open, 2026-10-06) | Triton re-specialises SSD kernels when the length changes (1023 → 1025), through integer-argument divisibility specialisation. The fix adds `do_not_specialize` to 14 kernels. | Varlen compaction makes T_tot change every step, so JIT re-specialisation is a hidden cost. |
| mamba #782 / #783 (open, 2025-08-29) | Varlen vs one-at-a-time Nemotron-H outputs differ by up to 0.0039 (hidden) and up to 2.0 (SSM state). Appending a dummy padding segment changes real-token outputs by 0.0039. | CONJECTURED: 0.0039 ≈ 2^−8 is bf16-level reordering (different GEMM shapes/chunking), not contamination. Packed ≡ padded holds exactly only in exact arithmetic. verify/ should test rel-L2 parity, not bitwise equality. |

### 3.5 Packing statistics, and cross-contamination vs masked packing

**Krell et al.**, arXiv 2107.02027 (FETCHED abstract):
- "up to 50 % of all tokens can be padding" in common NLP datasets; up to **89 %** on GLUE-CoLA at length 128.
- Packing gives 2× on BERT phase-2 pretraining.
- Proves mathematical equivalence of packed models when the masking and position adjustments are done right.

**Kundu et al.**, arXiv 2407.09105v6 (FETCHED, Table 4: Mistral-7B, FLAN_20k, 8×A100):

| method | tok/s | train loss | val loss |
|---|---|---|---|
| RandomSampling + Padding | 1671 | — | 1.117 |
| GroupByLength + Padding | 2306 | — | 1.120 |
| MiniBatchPacking + PosID | 2289 | — | 1.123 |
| FixedLengthPacking + PosID (35 steps) | 3191–3314 | — | 1.221 |
| FixedLengthPacking, **no PosID** (= cross-contamination, 35 steps) | — | 1.372 | **1.294** |

- At gas = 4 (281 steps): no PosID gives val loss 1.252–1.288; with PosID 1.154–1.170.
- FLAN's mode is ~100 tokens and OrcaMath's ~400. The paper notes that the *variance* of lengths drives the
  minibatch-padding gain.
- HF/IBM blog: 1.4× throughput on OrcaMath (SNIPPET).

**Other quality and statistics results:**
- **Zhao et al.**, arXiv 2402.13991 (FETCHED abstract): intra-document causal masking "significantly" improves
  pretraining over plain concatenation.
- **Ding et al.** (ICML 2024), arXiv 2404.10830 (FETCHED abstract): best-fit packing removes truncation. Results:
  +4.7 % reading comprehension, +16.8 % context following, +9.2 % program synthesis.
- **Wang et al.**, arXiv 2410.08081 (FETCHED abstract): SFT packing vs padding on 69K–1.2M samples, 8B–70B models.
- **RollPacker**, arXiv 2509.21009 (SNIPPET): in RL rollouts the longest response is 25–32× the median.
- No published per-micro-batch pad_ratio for RL training was found; this is a gap.
- **Mishra (HF blog, padding-free layers)** (SNIPPET), activation memory, FA vs padding-free: 0.721 → 0.411 GB at
  length 512; 2.882 → 1.642 GB at length 2048.
- RECALLED: Llama 3 uses intra-document masks and reports them important mainly for very long continued
  pretraining.

### 3.6 Context and expert parallelism traffic

**TransformerEngine THD + CP** (CODE-READ `transformer_engine/pytorch/attention/dot_product_attention/context_parallel.py:216-240`):
- `seqlens_padded = (cu_seqlens_padded_on_cp_rank diff) // 2`, and each rank takes chunks `cp_rank` and
  `2·cp − cp_rank − 1`.
- So each sequence's padded length is split into 2·CP equal chunks. DERIVED: per-sequence padding to a multiple of
  2·CP, total ≤ B·(2·CP − 1) tokens.
- TE also disables FusedAttention with a2a CP unless `num_heads` and `num_gqa_groups` are even
  (`utils.py:1421-1427`).
- NeMo Automodel emits `cu_seqlens_padded` only when padding lives between sub-sequences, i.e. the CP case
  (SNIPPET).

**Throughput results (FETCHED / SNIPPET):**
- **Megatron Dynamic-CP** (NVIDIA blog, FETCHED): chooses the CP size per packed micro-batch. Llama-13B, GBS 2048,
  PP=8, CP=8: 1.48× (GitHub) and 1.25× (CommonCrawl) over pure packing; >35 % end-to-end at multi-thousand-GPU
  scale. Loss is normalised over valid tokens.
- **ByteScale**, arXiv 2502.21231 (SNIPPET): packing short sequences up to the context length causes "redundant
  communication"; hybrid DP×CP; up to 7.89× at 256K–2048K context, >12k GPUs.
- **WLB-LLM**, OSDI'25, arXiv 2503.17924 (FETCHED abstract): variable-length packing balanced per micro-batch, plus
  per-document CP sharding; 1.23× average.
- **SlimPack**, arXiv 2509.26246 (FETCHED abstract): slice-level packing with asymmetric fwd/bwd partitioning; up to
  2.8×.

**MoE / EP** (CODE-READ `megatron/core/transformer/moe/moe_utils.py:788-818,1771-1788`):
- `pad_routing_map` converts 0→1 entries so each expert's token count is a multiple of `pad_multiple` (the
  quantization alignment: `get_fp8_align_size(recipe)` / fp4 / TE grouped-tensor alignment).
- DERIVED: up to E·(m − 1) extra dispatched rows per step.
- CONJECTURED: if padding tokens are not dropped before routing, EP all-to-all bytes scale with B·Tmax·K rather than
  T_tot·K, so compaction cuts dispatch bytes by exactly pad_ratio. Whether a given framework already drops pad
  tokens at the router was not checked.

### 3.7 Published guard thresholds (closest analogues; none is a pad_ratio threshold)

- FA3 `should_pack_gqa`: pack iff `nopack_eff < 0.9·pack_eff`; always pack for varlen
  (CODE-READ `hopper/heuristics.h:9-17`).
- FA3 `num_splits_heuristic` (CODE-READ `hopper/heuristics.h:26-58`):
  - Use 1 split if CTAs ≥ 0.8·#SM, unless one KV head exceeds a 50 MB L2 and the query blocks number ≥ 2·#SM
    (non-causal only).
  - Use 1 split if `num_n_blocks ≤ 4`.
  - Otherwise use the smallest number of splits reaching ≥ 85 % of the best wave efficiency.
- FA3 TMA paged-KV heuristic: use TMA only when `seqlen_q·G > kBlockM` (`hopper/flash_api.cpp:420-424`).
- HF transformers: unpad iff an attention mask is present, i.e. threshold 0.
- mamba PR #1083: sanitise only chunks that straddle a boundary.
- causal-conv1d #140: the packed path costs +18–21 % in the backward call even when all ids are valid, which sets
  a minimum per-call price for "segment-aware" kernels.

### 3.8 Model numbers (VERIFIED NUMERICALLY for the stated model; representativeness is CONJECTURED)

Script `scratch/coord1/lit-i/calc/padstats.py`, numpy, seed 20261203, 20 batches per row. Tile sizes
BM = BN = 128; scan chunk Q = 128; lengths clipped to [1, Tmax].

Columns:
- pad_s / pad_d: pad ratio with static padding to Tmax / dynamic padding to the batch max.
- attn_s: causal attention FLOP saving, 1 − ΣL²/(B·Tdyn²).
- tile_vl / tile_bd: causal tile saving of per-sequence varlen tiling / of block-diagonal masking over one packed
  stream.
- bd/vl: block-diagonal tiles ÷ varlen tiles.
- log/phys: vLLM logical chunks ÷ physical chunks.
- seqpad/phys: per-sequence padded chunks ÷ physical chunks.
- strad: fraction of physical chunks that contain a segment boundary.

| model distribution | B | Tmax | pad_s | pad_d | attn_s | tile_vl | tile_bd | bd/vl | log/phys | seqpad/phys | strad |
|---|---|---|---|---|---|---|---|---|---|---|---|
| SFT-like lognormal(median 400, σ 0.9) | 16 | 4096 | 0.852 | 0.668 | 0.814 | 0.791 | 0.772 | 1.091 | 1.213 | 1.103 | 0.206 |
| same | 64 | 4096 | 0.860 | 0.779 | 0.906 | 0.893 | 0.884 | 1.076 | 1.220 | 1.112 | 0.214 |
| short (FLAN-like) lognormal(100, 0.8) | 64 | 2048 | 0.933 | 0.794 | 0.922 | 0.865 | 0.853 | 1.091 | 1.926 | 1.469 | 0.664 |
| RL-like lognormal(1000, 1.1) | 32 | 32768 | 0.941 | 0.808 | 0.909 | 0.905 | 0.902 | 1.027 | 1.068 | 1.035 | 0.067 |
| same | 128 | 32768 | 0.947 | 0.897 | 0.968 | 0.966 | 0.965 | 1.024 | 1.072 | 1.036 | 0.072 |
| near-dense U(0.9,1.0)·8192 | 8 | 8192 | 0.054 | 0.041 | 0.080 | 0.077 | 0.064 | 1.014 | 1.014 | 1.007 | 0.014 |
| dense, all L = 1024 | 16 | 1024 | 0 | 0 | 0 | 0 | 0 | 1.000 | 1.000 | 1.000 | 0 |

- The RL-like model gives mean max/median = 18.4 at B = 128, which is *below* RollPacker's 25–32×. Real RL batches
  are therefore likely more skewed than this row.
- Reading: the brief's "45–65 %" saving is conservative for SFT/RL-like dynamic padding, where these models give
  67–90 %. It is far too high for near-dense pretraining-style batches (~4–8 %).
- Block-diagonal masking over one stream visits 2–9 % more tiles than per-sequence (FA-varlen) tiling. Flex's
  15–20 % per-masked-tile overhead then applies on top.

---------------------------------------------------------------------------------------------------------------------

## §4 Gaps (searched, not found)

1. A dense GQA *training* kernel (forward + backward) with D_QK = D_V = 512. FA4 accepts (512,512) and (64,512) only
   in the forward; the only 512-wide backward is sparse MLA. There is no published tile schedule for a 512-wide
   backward under ~192 KiB.
2. A published pad_ratio (or cost-model) threshold for compaction. Frameworks either always unpad when a mask
   exists (HF) or always pack (collators, verl `use_remove_padding`, OpenRLHF `--packing_samples`).
3. Measured per-micro-batch pad ratios for RL training (only rollout-length skew, from RollPacker).
4. Whether gradients flow through FlexAttention's returned lse, which would allow sink post-correction under
   autograd. Only SNIPPETs.
5. A Megatron SSD varlen backward. `ssd_combined.py` was not found at the guessed path (404); the docs pages
   returned empty to curl.
6. Exact FP8/FP4 alignment values in Megatron `get_fp8_align_size` (not read).

---------------------------------------------------------------------------------------------------------------------

## §5 Testable follow-up questions with measurable payoff

**Q1 — GQA dK/dV accumulation (I1e). Payoff: >30 % workspace and strictly tighter precision.**
- Compare three schedules on the impl/ fp64 oracle, N ∈ {1024, 4096, 8192}, D ∈ {128, (192,128), 512}, G = 4:
  - (A) FA2-style: per-head dK/dV rounded to (1,8,7), then summed. Workspace 2·G·N·D·2 B per KV head.
  - (B) FA3-style: fp32 reduce-add of G per-head tiles. Workspace 2·N·D·4 B plus a convert pass.
  - (C) KV-stationary group loop (Flex/FA4): fp32 on-chip across all G heads, one rounding. Zero workspace.
- Conjecture: (C) has relative L2 error ≤ (A)'s, with (A) carrying an extra ≈ √G·u8/√3 component from the G
  per-head roundings. Workspace drops from 16·N·D B (A) and 8·N·D B (B) to 0 (C).
- Also check that (C) is deterministic with no semaphores.

**Q2 — Wide D = 512 under the 192 KiB budget (I1a). Payoff: >1.15× wall time or traffic.**
- Pick between:
  - (i) one program with R rows: Q R·1 KiB, O R·2 KiB fp32, K and V tiles BN·1 KiB each, S R·BN·4 B;
  - (ii) per-slice programs that recompute S: 2.5× FLOPs, but 4× more rows per program;
  - (iii) FlashMLA-style split O across two "sub-programs" sharing m, l.
- Metric: HBM bytes per query row ∝ 1/R, against tensor FLOPs.
- Also measure the fraction of O-rescales skipped by FA4's lazy threshold τ = 8. Conjecture: >90 % skipped after
  the first 4 KV tiles for Gaussian logits; output identical up to rounding (proof in §2.1).

**Q3 — Sink numerics and lse convention (I1d). Payoff: strictly tighter finite-precision stability.**
- Adversarial cases:
  - s_h − max_j S_tj ∈ {80, 89, 100, 1000};
  - rows whose only admissible key is j = t;
  - padding rows with no admissible key.
- Requirements: o finite, lse = s for empty rows, ds exact.
- Check that the backward uses lse *including* the sink. Feeding a FlashMLA-style lse that excludes the sink must
  measurably corrupt dQ/dK. The fwd/bwd pair must document which convention it uses.
- Reference: vLLM's finalize gives lse = +inf at s − max > 88.7; FA4's correction path does not.

**Q4 — Straddling-chunk policy for the semiseparable scan (I2 iii). Payoff: >1.15× fewer chunk programs, NaN isolation.**
- Compare on impl/a8 (program count and wall time):
  - (P) physical chunks masked by segment, with select-masks and a chunk-purity skip;
  - (L) vLLM-style logical chunks;
  - (S) per-sequence padded chunks.
- Model predictions (§3.8): L/P = 1.93 and S/P = 1.47 for median-100 sequences; L/P = 1.07 for median 1000.
- Required test: inf/NaN in one segment leaves every other segment finite in fwd and bwd (mamba #1082 class).

**Q5 — Guard calibration (I2). Payoff: zero regression at N = 1024 dense.**
- Replace "pad_ratio ≥ 0.05" with a cost model:
  - gather/scatter bytes 2·T·C·2 B in each direction, once per model (collator-style) or once per layer (HF-style);
  - versus saved work pad_ratio·FLOPs_layer·L_layers;
  - plus per-sequence tile-quantization waste Σ(⌈L_b/128⌉·128 − L_b);
  - plus CP padding ≤ B·(2·CP − 1).
- Conjecture: with whole-model compaction, the break-even pad_ratio is < 0.01 for C ≥ 2048, so 0.05 is safe.
  Per-layer unpad (HF) shifts it by ×L_layers.
- Also require int64 offsets whenever T_tot·C ≥ 2^31 (causal-conv1d #114 class).

**Q6 — All-to-all honesty (I2, CP/EP). Payoff: claim check (>30 % bytes).**
- For the §3.8 distributions, compute packed+aligned all-to-all bytes against padded bytes, including:
  - THD-CP per-sequence padding to 2·CP;
  - MoE per-expert alignment padding of E·(m − 1) rows;
  - whether padding tokens are routed at all in the baseline.
- Report the net saving per distribution. This decides whether "45–65 % of all-to-all bytes" can be claimed.

---------------------------------------------------------------------------------------------------------------------

## §6 Sources

**Code read (raw GitHub, main unless noted):**
- Dao-AILab/flash-attention: `README.md`; `hopper/{tile_size.h, heuristics.h, flash_api.cpp, generate_kernels.py,
  epilogue_bwd.hpp, tile_scheduler.hpp}`; `csrc/flash_attn/{flash_api.cpp, src/flash_fwd_kernel.h}`;
  `flash_attn/bert_padding.py`; `flash_attn/cute/{interface.py, pack_gqa.py, softmax.py, config.py,
  flash_bwd_postprocess.py, flash_fwd_mla_sm100.py, flash_bwd_mla_sm100.py, flash_bwd_mla_dk_sm100.py}`.
- vllm-project/flash-attention: `hopper/{flash_api.cpp, softmax.h, mainloop_fwd_sm90_tma_gmma_ws.hpp,
  flash_fwd_kernel_sm90.h}`.
- deepseek-ai/FlashMLA: `README.md`; @ba89a34: `docs/20250422-new-kernel-deep-dive.md`,
  `csrc/kernels/sm90/decode/dense/{config.h, traits.h}`.
- openai/gpt-oss: `gpt_oss/triton/attention.py`.
- pytorch/pytorch: `torch/_inductor/kernel/flex/{common.py, templates/flex_backwards.py.jinja}`.
- state-spaces/mamba: `mamba_ssm/ops/triton/ssd_combined.py`.
- Dao-AILab/causal-conv1d: `causal_conv1d/causal_conv1d_interface.py`, `csrc/causal_conv1d.cpp`.
- vllm-project/vllm: `vllm/v1/attention/backends/mamba2_attn.py`,
  `vllm/model_executor/layers/mamba/ops/{ssd_combined.py, ssd_chunk_scan.py}`,
  `vllm/model_executor/layers/attention/mla_attention.py`.
- NVIDIA/Megatron-LM: `megatron/core/ssm/{packed_seq_helpers.py, mamba_mixer.py}`,
  `megatron/core/transformer/moe/moe_utils.py`.
- NVIDIA/TransformerEngine: `transformer_engine/pytorch/attention/dot_product_attention/{context_parallel.py, utils.py}`.
- huggingface/transformers: `src/transformers/modeling_flash_attention_utils.py`.

**Pages / issues fetched:**
- [FlashMLA deep dive](https://github.com/deepseek-ai/FlashMLA/blob/ba89a3466e9470ad08ab39738d4e7bb66989e1e7/docs/20250422-new-kernel-deep-dive.md)
- [FlexAttention blog](https://pytorch.org/blog/flexattention/)
- [MagiAttention: FFA with sink](https://sandai-org.github.io/MagiAttention/blog/ffa_with_sink)
- [ThunderMLA](https://hazyresearch.stanford.edu/blog/2025-03-04-thundermla)
- [HF padding-free docs](https://huggingface.co/docs/transformers/main/padding_free)
- [NVIDIA Dynamic-CP blog](https://developer.nvidia.com/blog/speeding-up-variable-length-training-with-dynamic-context-parallelism-and-nvidia-megatron-core)
- [arXiv 2407.09105](https://arxiv.org/abs/2407.09105)
- [arXiv 2107.02027](https://arxiv.org/abs/2107.02027)
- [arXiv 2404.10830](https://arxiv.org/abs/2404.10830)
- [arXiv 2402.13991](https://arxiv.org/abs/2402.13991)
- [arXiv 2410.08081](https://arxiv.org/abs/2410.08081)
- [arXiv 2408.03865](https://arxiv.org/abs/2408.03865)
- [arXiv 2503.17924](https://arxiv.org/abs/2503.17924)
- [arXiv 2509.26246](https://arxiv.org/abs/2509.26246)
- GitHub issues: [mamba #1082](https://github.com/state-spaces/mamba/issues/1082),
  [#1083](https://github.com/state-spaces/mamba/pull/1083), [#969](https://github.com/state-spaces/mamba/issues/969),
  [#1056](https://github.com/state-spaces/mamba/issues/1056), [#782](https://github.com/state-spaces/mamba/issues/782),
  [#783](https://github.com/state-spaces/mamba/issues/783),
  [causal-conv1d #140](https://github.com/Dao-AILab/causal-conv1d/pull/140), [#117](https://github.com/Dao-AILab/causal-conv1d/pull/117),
  [#114](https://github.com/Dao-AILab/causal-conv1d/pull/114), [#67](https://github.com/Dao-AILab/causal-conv1d/issues/67)

**Snippets only:**
- [cuDNN attention support matrix](https://docs.nvidia.com/deeplearning/cudnn/latest/operations/Attention.html)
- [Unsloth gpt-oss long context](https://docs.unsloth.ai/new/long-context-gpt-oss-training)
- [RollPacker arXiv 2509.21009](https://arxiv.org/abs/2509.21009)
- [ByteScale arXiv 2502.21231](https://arxiv.org/abs/2502.21231)
- [Padding-free transformer blog](https://huggingface.co/blog/mayank-mishra/padding-free-transformer)
- [PyTorch flex_attention docs](https://docs.pytorch.org/docs/stable/nn.attention.flex_attention.md)
- [Megatron MoE utils docs](https://docs.nvidia.com/megatron-core/developer-guide/latest/apidocs/core/core.transformer.moe.moe_utils.html)
