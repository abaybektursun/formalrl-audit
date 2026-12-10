# Prior art for D7 (fused linear cross-entropy / entropy) and I3 (FP8 block activation compression, grad-norm clipping)

coord-4 literature scout, 2026-12-03. The scope is practical: kernels, tile sizes, memory claims, scale formats and where host syncs happen.

**Evidence tags:**

* `[FULL]`: full text or source file retrieved and the passage read.
* `[ABS]`: abstract only.
* `[SEC]`: read in a secondary source or search snippet.
* `[SCOUT]`: my own inference, to be checked.

**Where the files are:**

* Paper texts: `/workspace/claude-work/scratch/coord-4/lit-h2d3/txt/` (cce, liger, dsv3, dsinsights, coat, fp8lm, mxfp8).
* Source code fetched as text, never executed: `/workspace/claude-work/scratch/coord-4/lit-h2d3/dl/{cce_src,liger_src,verl_src,mcore_src,clip_src}/`.

## Verdict table

| # | Claim / item | Verdict | Source |
|---|---|---|---|
| D7.1 | Linear-CE that never writes the N×V logits to HBM | **KNOWN** (CCE). Forward computes LSE only; backward recomputes the logits block by block | Wijmans et al., ICLR 2025 |
| D7.2 | Gradient computed inside the forward pass | **KNOWN** (Liger FLCE, chunked over tokens). CCE does **not** do this; it recomputes in backward | Liger paper + source |
| D7.3 | Softcapped logits c·tanh(z/c) inside the fused kernel, with the chain-rule factor (1 − tanh²) | **KNOWN** (CCE, Liger). Not present in Megatron CE | CCE `tl_utils.py`; Liger `cross_entropy.py` |
| D7.4 | Fused per-token entropy (no logits) | **KNOWN** (verl Triton kernel, streaming merge of (m, Σe, Σz·e); TP-aware) | verl `linear_cross_entropy/triton/lce_cuda.py` |
| D7.5 | Skipping gradient blocks below bf16 resolution | **KNOWN** (CCE gradient filtering with ε = 2⁻¹², plus vocabulary sorting) | CCE §4.3 |
| D7.6 | A tight error bound for that filtering, or an exact no-filter variant at CCE speed | **NOT FOUND**. CCE gives an empirical justification and a Kahan option | — |
| I3.1 | FP8 E4M3, 1×128 activation tiles / 128×128 weight blocks, online amax, FP32 promotion every N_C = 128 | **KNOWN** | DeepSeek-V3 report §3.3 |
| I3.2 | FP8 dispatch with power-of-two scales; combine kept in BF16 | **KNOWN** | DeepSeek-V3 §3.3.3; ISCA'25 "Insights" §3.2 |
| I3.3 | Power-of-two scales avoid extra error when re-tiling 1×128 → 128×1 | **KNOWN as a claim** (DeepSeek-V3). An exact statement of when re-tiling is lossless is **NOT FOUND** | DeepSeek-V3 §3.3.3 |
| I3.4 | Block-wise 128×128 quantization of activation gradients diverges (16B MoE, 300B tokens) | **KNOWN** (empirical) | DeepSeek-V3 App. B.2 |
| I3.5 | E8M0 scale must round **up** (ceil) to avoid saturation; OCP v1 floor rule hurts MXFP8 | **KNOWN** | Mishra et al. 2025 (MXFP8 recipes) Alg. 1 |
| I3.6 | SR versus RN for FP8 activation compression or EP communication | **No head-to-head found.** Every FP8 source read uses RN (MXFP8: RN plus saturation; COAT: RN). Unbiased schemes appear only in INT / random-compression work (RCMoE `[ABS]`) and in FP4 backward-pass work | — |
| I3.7 | Global grad-norm clipping with no host sync | **KNOWN** (PyTorch `clip_grad_norm_` with foreach uses a clamp instead of a branch; Megatron is sync-free only when the TE `multi_tensor_scale_tensor` is available) | PyTorch / Megatron / apex sources |

---------------------------------------------------------------------------------------------------
## D7. Fused linear cross-entropy kernels

### Cut Cross-Entropy (CCE)

Wijmans, Huval, Hertzberg, Koltun, Krähenbühl (Apple), *Cut Your Losses in Large-Vocabulary Language Models*, arXiv:2411.09009, ICLR 2025.
`[FULL]` `cce.txt`; code: https://github.com/apple/ml-cross-entropy `[FULL]`, files in `dl/cce_src/`.

* **Forward** (Alg. 2). Output tiles have shape V_B × N_B, with a K-loop over D_B.
  * Each CUDA block computes its own block LSE, then merges it into LSE[n] with a *spin-lock on a global atomic* (log-add-exp).
  * The target logit comes from a separate indexed dot product (Alg. 1); in practice it is merged into the backward kernel.
  * The only HBM output is LSE ∈ ℝ^N.
* **Backward** (Alg. 3).
  * Recompute A = CᵀE per tile, then S = exp(A − LSE). Skip the tile if all(S < ε).
  * Otherwise accumulate ∇E and ∇C with *locking thread-safe* global updates, in the gradient dtype (usually bf16).
  * **The gradient is not computed during the forward pass.**
* **Gradient filtering:** ε = 2⁻¹² ("smallest bf16 value not truncated"). They report < 0.02% non-zero softmax entries. Effect: 3.5× faster backward; without it the backward is 3.4× slower (357 vs 145 ms).
* **Vocabulary sorting:** the forward records the average logit per vocab item. This costs an O(|V|) buffer, "≈1 MB". Sorting is worth 15% of time.
* **Tiles.** Default `_cce_best_config` is BLOCK_B = 128, BLOCK_V = 128, BLOCK_D = 32, 4 warps, 4 stages; the fp32 variant uses BLOCK_B = 32. The autotune set spans 64–256 × 32–256 × 32–128.
  A source comment says forward and backward *must use the same config*, so the recomputed logits are bit-identical: "differing can cause the logits to differ between forward and backward, which really hurts the gradient".
* **Memory claims** (Gemma 2 2B, N = 8192, |V| = 256k, D = 2304, A100):
  * Loss memory: 24 GB → 1 MB.
  * Classifier head loss + grad: 28 GB → 1 GB.
  * Table 1, loss + grad, peak memory / time:
    * CCE: 1,164 MB, 145 ms.
    * Liger: 1,474 MB, 304 ms.
    * torch.compile: 16,000 MB, 143 ms.
    * Baseline: 28,000 MB, 208 ms.
    * Lower bound (∇E and ∇C buffers): 1,161 MB.
  * Memory scaling: CCE O(N + |V|); Liger O(N × D); others O(N × |V|).
* **Precision.** The bf16 global accumulation of gradients loses accuracy in pretraining.
  * CCE-Kahan: memory 2,326 MB.
  * CCE-Kahan-FullC (no filtering on ∇C): 313 ms. They say this variant is needed to match torch.compile perplexity in pretraining.
* **Softcap.** `tl_softcapping(v, c) = tanh(v/c)·c` is applied to the accumulator in both forward and backward. The backward applies `d·(1 − (v/c)²)` with v the *capped* value. Gemma 2 is supported. A z-loss test also exists.
* **Vocab-parallel option** (`vocab_parallel/utils.py`).
  * Forward: AllReduce(MAX, lse), AllReduce(SUM, rescaled lse), AllReduce(SUM, correct logit), i.e. 3 collectives.
  * Backward: one AllReduce on ∇E.

### Liger Kernel: FusedLinearCrossEntropy (FLCE)

Hsu et al., *Liger Kernel: Efficient Triton Kernels for LLM Training*, arXiv:2410.10989 `[FULL]` `liger.txt` §3.
Source: https://github.com/linkedin/Liger-Kernel `src/liger_kernel/ops/fused_linear_cross_entropy.py`, `cross_entropy.py` `[FULL]`.

* **Gradient in forward:** **yes.**
  * Hidden states (BT × H) are processed in token chunks. Each chunk does logits = chunk @ Wᵀ (chunk × V, materialized in HBM).
  * The CE kernel then runs an online-softmax pass (m, d), and a second pass writes ∇logits = softmax − onehot *in place* over the logits.
  * Then grad_input[chunk] = ∇logits @ W, and grad_weight += ∇logitsᵀ @ chunk.
  * The backward only multiplies the stored grads by grad_output, using an element_mul Triton kernel with BLOCK = min(32768, next_pow2(H)).
* **Chunk size:** inc_factor = ⌈V / (chunk_mem_const · H)⌉ with chunk_mem_const = 1, and chunk = next_pow2(⌈BT / inc_factor⌉), capped at BT.
  So the transient logits are about BT × H elements. Paper example: BT = 16384, V = 32000, H = 4096 → chunk 2048.
* The CE row kernel uses BLOCK_SIZE = min(32768, next_pow2(V)) on CUDA (2048 on NPU), with one program per row.
* **Mean-reduction scaling:** chunk gradients are rescaled by chunk / total non-ignored tokens. The paper's "Remark" calls the unscaled version an approximation issue.
* **Softcap:** supported (`softcap·tanh(x/softcap)`, with the chain-rule factor (1 − tanh²) at lines ≈223–256 of `cross_entropy.py`). z-loss, label smoothing and class weights are also supported.
* **Host sync** `[FULL]` source: `fused_linear_cross_entropy_backward` runs `torch.equal(grad_output, torch.tensor(1.0, ...))`. That is a **device→host sync per backward**.
* **Memory claims:** "60% reduction in GPU memory" on average; Gemma 256k vocab: a 16.8 GB bf16 logit tensor at batch 8 × 4096.
  CCE measured Liger at 1,474 MB and 304 ms (2.1× CCE time) on its benchmark.
* Liger also ships `vocab_parallel_cross_entropy.py`: AllReduce MAX, then SUM(predicted), SUM(sum_exp), plus an optional SUM for label smoothing.
  A code comment says the two sum_exp variants are "stacked so TP>1 reduces both in one AllReduce". It also has CuTe-DSL SM90/SM100 FLCE back ends (not read).

### Megatron-LM vocab-parallel CE

Source `megatron/core/ops/loss/{cross_entropy,fused_cross_entropy}.py` `[FULL]`; see also `prior_art_H2_D3.md` D3.3.

* Logits [N, V/P] *are* materialized per TP rank, because the LM-head GEMM is a separate op.
* The fused path overwrites them in place with exp(logits − max): "no logits-sized temporary is allocated". These exp values are the saved softmax for backward. Memory: N·V/P elements.
* Collectives:
  * Unfused: 3 (MAX, SUM pred, SUM sumexp).
  * Fused: 2 (MAX, then SUM of `cat(predicted, sum_exp)`).
* **No softcap** in these files. `megatron/core/ops/loss/liger_cross_entropy.py` integrates Liger. There is no native fused *linear* CE file in Megatron main.
* Yeung et al. 2024 (arXiv:2411.05288) reach one "barrier" for the whole vocab layer by precomputing softmax′W and GW with *local* statistics and rescaling afterwards.

### Fused entropy (verl)

Source: https://github.com/volcengine/verl `verl/utils/kernel/linear_cross_entropy/triton/lce_cuda.py` `[FULL]`. Header: "linear cross entropy with token entropy kernel". Not a paper; no memory claim found.

* The mainloop tile is BLOCK_M = 128, BLOCK_N = 256, BLOCK_K = 32, 8 warps, 3 stages. The epilogue tile is 16 × 64.
* Per token, over vocabulary splits it streams:
  * m (running max);
  * accu = Σ e^{z−m}, rescaled by e^{m_old − m_new};
  * entropy_b = Σ z·e^{z−m}, rescaled the same way;
  * the target logprob.
  The epilogue gives entropy = log(accu) + m − entropy_b/accu, i.e. H = LSE − E_p[z]. Temperature is applied as z ← z·(1/T).
* Under TP: AllReduce MAX, AllReduce SUM(logprobs), AllReduce SUM([accu, entropy_b]), i.e. 3 collectives.
* Backward modes (`BackwardEnum`):
  * `_Total_Fuse_MN`: fuses d_logits, d_hidden and d_weight with no intermediate buffer; needs fp32 d_hidden / d_weight.
  * `_Total_Separate`: stores d_logits.
  * Split variants along N or M.
* Others: the TRL-lib `fused-linear-ce` (Hugging Face) returns entropy and token accuracy from hidden states `[SEC]`. NeMo-AutoModel has `linear_ce` `[SEC]`.

### D7 takeaways `[SCOUT]`

* The (m, Σe, Σz·e) streaming monoid for entropy, softcap inside the tile, and in-forward gradients are all **prior art**. Novelty has to come from elsewhere, for example:
  1. a proven forward/backward bit-consistency or error bound that makes ε-filtering safe;
  2. a single-collective vocab-parallel version (one AllReduce of a custom (m, s, Σz·e, target) reduction instead of 2–3);
  3. fusing *softcapped entropy*, where E_p[z] uses the capped z. I found no source stating its gradient.
* Exact gradient of entropy under softcap, from the standard derivation with g = c·tanh(z/c): ∂H/∂zᵢ = −pᵢ(gᵢ − E_p[g])·(1 − tanh²(zᵢ/c)). Not seen written in any kernel docs.

---------------------------------------------------------------------------------------------------
## I3. FP8 block-wise activation compression; scales; rounding; grad-norm clipping

### DeepSeek-V3 technical report (arXiv:2412.19437v2) `[FULL]` `dsv3.txt` §3.3, App. B

* **Granularity.** Activations use 1×128 tiles ("per token per 128 channels"); weights use 128×128 blocks. Scales sit along the GEMM inner dimension K.
  The amax is computed online, per tile, with no delayed scaling.
* **E4M3 everywhere**, including Dgrad and Wgrad (no E5M2), "feasible because of fine-grained scaling".
* **Accumulation.** H800 FP8 Tensor Core accumulation keeps ≈14 bits; with K = 4096 the maximum relative error is ≈2%.
  Fix: promote partial sums to FP32 CUDA-core registers every N_C = 128 elements (4 WGMMAs), and apply the per-group dequant scale there.
* **Activation storage.** Linear inputs are cached in FP8 for Wgrad. Exceptions:
  1. The input of the Linear after attention (reused in the attention backward) uses a **custom E5M6** format. It is converted 1×128 → 128×1 for backward, with "all the scaling factors … integral power of 2" to "avoid introducing extra quantization error".
  2. SwiGLU inputs in MoE are cached in fine-grained FP8 and the output is recomputed.
* **Communication.**
  * The activation before the MoE up-projection is quantized to FP8 *before dispatch*, with **power-of-two scales**. The same applies to the activation gradient before the MoE down-projection.
  * **Forward and backward combine are kept in BF16.**
  * Optimizer moments are BF16; master weights and accumulated grads are FP32.
* **Transposition cost.** The backward reads the 1×128 tiles, dequantizes, transposes, re-quantizes to 128×1 and writes to HBM. They ask hardware for transposed shared-memory reads.
* **App. B.2.** 128×128 block quantization of *activation gradients* (Dgrad) diverged on a 16B MoE at ≈300B tokens. Hypothesis: token-correlated outliers.
* **Overall:** relative loss error < 0.25% vs BF16 at ≈1T tokens on V2-Lite and V2-scale models.
* **Rounding mode:** not stated (no mention of stochastic rounding).

### DeepSeek ISCA'25 "Insights into DeepSeek-V3" (arXiv:2505.09343) `[FULL]` `dsinsights.txt` §3.2

* Dispatch in fine-grained FP8 halves the volume vs BF16. Combine stays BF16 "due to accuracy requirements". They are testing FP8, E5M6 and FP8-BF16 mixes.
* **LogFMT-nBit** on 1×128 tiles: log|x| quantized uniformly between the tile's min and max log, with min ≥ max − log(2³²) (an E5-like range).
  They note it is "important to round in the original Linear space, instead of the Log space, for the unbiased activation quantization".
  LogFMT-8 beats E4M3/E5M2 for the simulated combine; LogFMT-10 is about equal to BF16.
  It was abandoned for GPU encode/decode cost (log/exp bandwidth, register pressure).
* **DeepEP** (code not reliably read; the repository was restructured): vLLM's wrapper asserts hidden % 128 == 0 for FP8 dispatch and passes `use_fp8`, `round_scale`, `use_ue8m0` `[SEC]`.
  DeepGEMM README: SM90 takes FP32 scales; SM100 takes packed UE8M0 `[SEC]`. DeepSeek-V3.1 reportedly trained with UE8M0 scales `[SEC, news only]`.

### COAT (Xi et al., arXiv:2410.19313, ICLR 2025) `[FULL]` `coat.txt`

* Optimizer states: FP8 with per-group 1×128 scales, plus **Dynamic Range Expansion** f(x) = sign(x)|x|^k with k = log_{R_X}(R_E4M3), so the group's dynamic range fills E4M3's 448·512 ≈ 2.3e5.
  E4M3 is better than E5M2 for both moments.
* Activations, **mixed granularity**:
  * Non-linear layers use **per-group 1×G** (1×16 in experiments). Quantizing across the token axis is markedly worse at equal group size, so they use 1×G rather than B×B.
  * Linear layers use per-tensor scaling with **Group Scaling**: a two-stage max (per-1×G max, then a max over those), instead of delayed scaling.
* Quantizer: S = amax/448, **round-to-nearest**.
* Claims: 1.54× end-to-end memory reduction vs BF16, 1.43× speedup.

### FP8-LM (Peng et al., arXiv:2310.18313) `[FULL]` `fp8lm.txt` §2

* FP8 gradients plus FP8 **all-reduce**, with per-tensor scales.
* **Automatic scaling** μ: halve it if more than 0.001% of values hit the FP8 maximum; otherwise grow it toward ×2 over 1000 steps.
* **Shared-scale all-reduce:** gather the scales, take the global minimum s′_g, requantize g″ᵢ = FP8(s′_g · g′ᵢ/s′ᵢ), then run a standard NCCL all-reduce. Result: g = Σ g″ᵢ with s = N·s′_g, at the cost of one extra scalar collective.
* Pre-scaling underflows and post-scaling overflows; that is the motivation.
* FP8 optimizer: first moment in FP8, second moment FP16, master weights FP16 with tensor scaling.
* Claims (GPT-175B, H100): −39% real memory, 75% faster than BF16 Megatron, 63–65% less weight-gradient communication.

### MXFP8 recipes (Mishra et al., arXiv:2506.08027) `[FULL]` `mxfp8.txt`

* E4M3 for all tensors, including activation gradients; E5M2 gradients degrade perplexity.
* Conversion: RN-ties-to-even plus **saturating** casts. The E8M0 scale is **rounded up**: exp = ⌈log₂(amax / destmax)⌉, so no scaled value overflows.
  The OCP v1 floor rule "effectively rounds down", causing overflow and clipping noise and MXFP8 training issues (their Fig. 5).
* One search snippet claims Mishra et al. pair power-of-two scales with SR. **Not supported by the text I read.**

### Global grad-norm clipping without host sync

* **PyTorch** `torch/nn/utils/clip_grad.py` (main) `[FULL]`.
  * `_get_total_norm` groups tensors by (device, dtype), calls `torch._foreach_norm(tensors, p)` per group, then `vector_norm(stack(norms), p)`.
  * `_clip_grads_with_norm_` computes `clip_coef = max_norm/(total_norm + 1e-6)` and `clamp(max=1.0)`, then `_foreach_mul_(grads, coef)`.
    A source comment: multiplying by the clamped coefficient "avoids a `if clip_coef < 1:` conditional which can require a CPU <=> device synchronization".
  * **Sync-free unless `error_if_nonfinite=True`**, which evaluates `logical_or(isnan, isinf)` on the host.
  * Two-level reduction: per-tensor norms, then the norm of the norms. There is no overflow-safe rescaling for p = 2.
* **apex** `csrc/multi_tensor_l2norm_kernel.cu` + `multi_tensor_apply.cuh` `[FULL]`.
  * One launch covers many tensors: up to 110 tensors / 320 blocks per launch at depth 1; chunk = 2048·32 = 65,536 elements (`multi_tensor_applier = MultiTensorApply(2048 * 32)`); BLOCK_SIZE = 512, ILP = 4.
  * fp32 accumulation; block partials go to `output[blockIdx.x] += final` in a 320-slot buffer, then a 512-thread `cleanup` kernel finishes the sum and the sqrt.
  * A non-finite value sets a `noop` flag through a racy write ("These will race but that's ok").
  * The partial-slot order is fixed by the launch partition, so the result is deterministic for a fixed tensor list `[SCOUT]`.
* **Megatron** `megatron/core/optimizer/clip_grads.py` `[FULL]`.
  * Uses TE's (else apex's) `multi_tensor_l2norm` and squares the norm, then all-reduces it over the DP group (FSDP case) and over the grad-stats (model-parallel) group.
  * **If TE's `multi_tensor_scale_tensor` is present**, the norm stays on device (`total_norm.pow(1/p)`), the coefficient is a tensor, it is clamped with `clamp_max_(1.0)`, and the scaling is applied on device. That is sync-free.
  * Otherwise `total_norm.item()` forces a **host sync** and the code branches on `clip_coeff < 1.0`.
  * The apex path takes the sqrt and then squares again before the all-reduce, which costs about 1 ulp of extra rounding `[SCOUT]`.

### I3 takeaways and testable conjectures `[SCOUT]`

1. **Lossless re-tiling with power-of-two scales.** Let a value v·2^a sit in a 1×128 tile (v ∈ E4M3) and be moved to a 128×1 tile with scale 2^b.
   v·2^{a−b} is exact iff two things hold:
   * It does not exceed 448. This holds automatically when b is the power-of-two scale computed from the new tile's amax of the *dequantized* values.
     Caveat: if b is computed from the original high-precision amax and rounded to nearest rather than up, a value that RN pushed upward can saturate.
   * It does not land below E4M3's normal minimum 2⁻⁶ with more significant bits than a subnormal can hold.
   So re-tiling error is **exactly zero** unless the shift b − a > 0 pushes v into the subnormals. Then at most 2⁻¹⁰·2^b per element is lost (half the subnormal spacing 2⁻⁹).
   This sharpens DeepSeek's "avoid extra quantization error" into a checkable statement (and the same holds for E5M6).
2. FP32-scale tiles have no such exactness. Re-tiling double-rounds, which is the "double quantization error" of FP8-Flow-MoE (arXiv:2511.02302 `[ABS]`).
3. SR vs RN for dispatch: no data found. With power-of-two scales and RN, the bias per element is ≤ u·|x| with u = 2⁻⁴. A Rao–Blackwell or variance comparison is open.
4. A fully sync-free fused clip: per-tensor `_foreach_norm` (or apex partials), then a device all-reduce of Σ‖g‖², then coef = min(1, c/√S) on device, then `_foreach_mul_`.
   This is existing practice (PyTorch, Megatron+TE). Only an overflow-safe or deterministic-order variant, or fusing the norm into the optimizer step, could be new.
5. Watch for hidden syncs in fused-loss kernels: Liger FLCE `torch.equal(grad_output, 1.0)`, and Megatron's apex fallback `.item()`.

## Sources and read status

| Source | URL | Read |
|---|---|---|
| CCE paper | https://arxiv.org/abs/2411.09009 | FULL (§4–5, Table 1) |
| CCE code | https://github.com/apple/ml-cross-entropy | FULL (cce_lse_forward, cce_backward, tl_autotune, tl_utils, linear_cross_entropy, vocab_parallel/utils) |
| Liger paper | https://arxiv.org/abs/2410.10989 | FULL (§3) |
| Liger code | https://github.com/linkedin/Liger-Kernel | FULL (ops/fused_linear_cross_entropy, ops/cross_entropy, ops/vocab_parallel_cross_entropy) |
| Megatron-LM loss + clip | https://github.com/NVIDIA/Megatron-LM | FULL (ops/loss/*, optimizer/clip_grads.py) |
| verl fused CE/entropy | https://github.com/volcengine/verl | FULL (triton/lce_cuda.py, partial) |
| Vocabulary Parallelism | https://arxiv.org/abs/2411.05288 | FULL (§4) |
| DeepSeek-V3 report | https://arxiv.org/abs/2412.19437 | FULL (§3.3, App. B) |
| DeepSeek ISCA'25 Insights | https://arxiv.org/abs/2505.09343 | FULL (§3.2) |
| COAT | https://arxiv.org/abs/2410.19313 | FULL (§3–5) |
| FP8-LM | https://arxiv.org/abs/2310.18313 | FULL (§2) |
| MXFP8 recipes | https://arxiv.org/abs/2506.08027 | FULL (§2–3) |
| PyTorch clip_grad.py | https://github.com/pytorch/pytorch/blob/main/torch/nn/utils/clip_grad.py | FULL |
| apex multi_tensor_l2norm | https://github.com/NVIDIA/apex/blob/master/csrc/multi_tensor_l2norm_kernel.cu | FULL |
| FP8-Flow-MoE; MXFP4-on-Hopper MoE; CIERA; MegaScale-MoE | https://arxiv.org/abs/2511.02302 ; https://arxiv.org/abs/2603.02731 ; https://arxiv.org/abs/2609.04609 ; https://arxiv.org/abs/2505.11432 | ABS |
| DeepEP / DeepGEMM / V3.1 UE8M0 | vLLM docs, DeepGEMM README, news | SEC |
