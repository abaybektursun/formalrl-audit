# LIT-W3: literature check for coord1 wave 3 (A9 fused conv+scan, A11 segment-aware chunk scan, D8 top-K distillation head)

Scout: `lit-w3` (coord1). Fetch date for every FETCHED or CODE-READ item: 2026-12-03. Scope: only material that
supports, refutes or sharpens the claims in `notes/coord1/BRIEF_W3.md` §1–§3. No personal data was used in any query.
Local copies: `scratch/coord1/lit-w3/dl/<source>/`. My own checks: `scratch/coord1/lit-w3/chk/`.

## 0. Flags

| Flag | Meaning |
|---|---|
| FETCHED | I read the source text this session. Text in "double quotes" is verbatim. |
| CODE-READ | I fetched and read the source code from the default branch on raw.githubusercontent.com. Tree SHAs: mamba `e9594ce1c7`, fla `416f41794c`, Liger `0669dc360d`, verl `4525109047`, apple CCE `3de376c106`. Not executed (no GPU here). |
| SEARCH | Seen only in a search-engine summary. Unverified. |
| RECALLED | From memory. Not verified this session. |
| OWN-PROVED / OWN-CHECKED / OWN-CONJECTURED | My own remark: a short argument given here, not machine-checked / a float or arithmetic check with the script, inputs and seed stated (a sanity check, not a theorem test) / untested. |

---

## 1. Summary (read this first)

**A9 (fused K=4 conv + chunk scan)**

1. **The retained-workspace claim is wrong against the default upstream path.** `mamba_split_conv1d_scan_combined` (the
   default, `use_mem_eff_path=True`) already does not keep u. It saves `zxbcdt, conv weight/bias, out_x, A, D, dt_bias,
   initial_states, seq_idx, rmsnorm_weight, rstd, outproj_weight/bias`. In the backward it recomputes the conv
   ("# Recompute x, B, C"), the CB product, the chunk states and the state passing (CODE-READ). So against that path the
   brief's fused kernel saves **0 retained bytes**. It does save **transient** memory: u and dxBC, 2·(HP+2GN)·2 B per
   token, materialised in HBM during forward and backward. It also saves about **6 HBM passes over a T×(HP+2GN) bf16
   slab** per training step, and kernel launches. Against the naive path (`use_mem_eff_path=False`) u is **≈25 % of the
   mixer's retained bytes** for d_model ∈ {2048…6656} (OWN-CHECKED arithmetic, §2.7). That is below the brief's
   ">30 %" unless the accounting stops at conv+scan only. **The baseline and the accounting boundary must be fixed
   before the claim is tested.**
2. **The retained saving is real for GDN/KDA-style layers.** fla's `chunk_gated_delta_rule` saves the post-conv
   `q, k, v` (CODE-READ `fla/ops/gated_delta_rule/chunk.py:333`), so a conv fused into those kernels does remove a
   retained T×(2K+V) slab.
3. **No published fused conv+scan training kernel (forward and backward).** Every true SRAM/register fusion I found is
   inference/prefill-only:
   - The PyTorch/Dao-AILab fused-SSD blog (Feb 2026) proposes "the SSD could load d_conv extra along the seqlen
     dimension and load the conv weights to perform the convolution in registers or shared memory" but did not do it.
   - TokenSpeed PR #3978 (Kimi KDA on MI350X): conv+prepare went from 124.6 µs to 100.2 µs at 8,192 tokens.
   - flywheel-tpu: Pallas `fused_conv1d_gdn` / `fused_conv1d_kda`, "inference-only (no backward pass)".

   Megatron PR #8854 (open) copies the mamba_ssm mem-eff design (conv recomputed as a separate kernel).
4. **Mamba-3 removes the external short conv** (arXiv 2603.15569: ppl 15.72 without conv vs 15.85 "+ conv" at 440M).
   Its SISO kernel handles the implicit width-2 trapezoid "conv" in place: it reads a **+1-token halo** straight from HBM
   (`offs_seqlen + 1`), and uses `Input_K_State`/`Input_V_State` as the K−1 = 1 boundary state (CODE-READ). So A9's
   value is limited to Mamba-2 hybrids (Granite 4.0, Nemotron-H, …) and GDN/KDA.
5. **The accuracy claim ("fused keeps u in binary32") is mostly vacuous.** Upstream casts operands to bf16 right before
   every `tl.dot`. So x and CB get exactly one rounding in both designs. Only `B·(dt·decay)` in chunk_state (two
   roundings become one) and the fp32 D-residual gain anything (OWN-PROVED from CODE-READ casts, §2.7). The claim should
   be restated as "≤ 1 operand rounding removed on the scaled-B path".
6. **The backward reduction structure permits the fusion.** Upstream dB/dC are fp32 partials `(b, T, nsplits, G, N)`
   summed over head-splits (CODE-READ `ssd_chunk_state.py:938-940`). The conv backward is linear in u-bar, so conv^T
   can be applied per split before the sum. That keeps it deterministic and needs no atomics. The K−1 halo cotangent
   can go to a side buffer of (nchunks·(K−1)·width), which avoids cross-program atomics (OWN, §2.8).

**A11 (segment-aware chunk scan)**

7. **The key measurement exists, and it contradicts the naive form of the claim.** Megatron issue #8852 / PR #8854
   (Nov 2026, FETCHED) implement exactly "chunks restart at every sequence start" for training, forward and backward:
   - **bitwise packing invariance** of the `out_proj` input in 11 TP/CP/SP combinations;
   - long docs: "+2% conv1d + SSD time and 1.3x the transient forward peak";
   - RL bin (17 seqs / 1026 slots): "1.08x time and 1.7x forward peak";
   - **1024 docs × 64 tokens: "about 1.5x time and 2x forward peak"**;
   - a fixed CUDA-graph-friendly layout: 1.9x SSD time and 2x backward peak.

   So alignment alone is slower for short segments. The grouping of short segments in the brief is what is needed,
   and it is new: I found no implementation that groups short segments with sub-tile skipping.
8. **The FLOP saving is bounded by the sub-tile granularity, and FLOPs are not the bottleneck.** OWN-CHECKED model (§3.5):
   - 4096 segments × 16 tokens, C=128: grouped vs physical work is 4.5x less at 16×16 sub-tiles but only 1.5x at 64×64.
   - 1024×64: aligned does 0.56x the MACs of physical, yet Megatron measures 1.5x the time.
   - The fused SSD is L2/latency-bound at "25% occupancy" and 40–50% compute utilisation (PyTorch blog).

   **Measure programs and state bytes, not MACs.**
9. **New lever (OWN-PROVED, §3.6): store only "needed" states.** Chunk states are only needed for chunks that have a
   successor in the same segment. Their count is Σ_s(⌈L_s/C⌉−1) ≤ ⌊T/C⌋, the physical-layout count, for any
   segmentation. The 2x forward peak that Megatron measures matches the 2x chunk count (1024 vs 512 logical chunks at
   C=128). Allocating states at the physical-layout size is therefore **static (CUDA-graph friendly) and removes the
   1.3–2x peak**. For 1024×64 the needed state count is 0.
10. **Bitwise caveat for grouping (OWN-CONJECTURED, §3.7).** A segment placed at a non-zero offset inside a grouped
    program splits its j-range at different MMA/BLOCK_K boundaries than when it runs alone. That gives a different
    accumulation tree, so "bitwise packed == per-row" can fail unless group offsets are multiples of BLOCK_K (or the
    per-row reference uses the same alignment). Exact-zero masked terms are harmless; the tree shape is not.

**D8 (top-K distillation inside the fused softcapped head)**

11. **Every top-K + tail implementation found computes the tail by subtraction or from normalised logs.** None
    accumulates the student tail directly or takes a teacher log-tail input:
    - verl `forward_kl_topk_tail` (CODE-READ): `student_tail = (1 - student_topk_mass).clamp(min=1e-6)`; below the
      clamp it silently switches to a different gradient.
    - TA-OPD (arXiv 2608.14728): logsumexp + `log1mexp(clamp_max(·, −eps))`.
    - LFM2 DTK (arXiv 2511.23404): Bernoulli KL on P_T(𝒯).
    - Ryskulov et al. (arXiv 2608.03796), the only fused top-K head found (78→58 GB on H200): no tail bucket at all,
      `L = H − C + M log Z`.

    vLLM-served teachers return only top-k log-probs (verl docs, TA-OPD). So **log Z_tail^q is not available from
    stock inference servers**, and the 2K+2 oracle in the brief needs a teacher-side change.
12. **Precision state of the art moved in Oct–Dec 2026.** Barron–Gnanapragasam–Tschannen (arXiv 2610.31642) name
    *Softmax Collapse* (fp32 cliff at margin 16.6, bf16 at 5.5) and *Softmax Cancellation*. In the latter, standard
    soft-target CE has a non-zero gradient at z_S = z_T, which Adam amplifies into drift (bf16 ~1e-3, fp32 ~1e-8
    residual). Their fix computes q − p from the **logit difference δ centred under p** (Eq. 9). Two production
    adoptions:
    - Liger `fused_linear_kl_div` (CODE-READ, PR #1555 merged 2026-12-02, "2-3% slower"): argmax-excluded sum `log1p`,
      argmax gradient = −Σ others, and a small-KL reformulation with `e^-d − 1 + d` (= φ).
    - Marin PR #10682: k3 = `expm1(r) − r`.

    Liger's kernel takes a **dense** target Q (BT×V) and has no softcap.
13. **OWN-CHECKED (§4.5, numpy fp32 emulation, V=131072, K=32, τ=30, seed 0).** The brief's form (t_c = log P_c − log Q_c
    from normalised logs) is ε-uniform but **not** uniform as the student approaches the teacher. At η=1e-6 logit
    perturbation its gradient relative error is 0.1–1.8 (O(1)). The verl subtraction form is worse everywhere (KL
    relative error up to 7e6). A **centred bucket form** (Barron Eq. 9 lifted to K+1 cells: δ_i = z_i − y_i,
    δ_T = m + log s_T − log Z_tail^q) gives gradient relative error ≤ 1.3e-4 in all 16 cases and exactly 0 at η = 0. It
    costs no extra vocab pass. **Recommend D8 adopt it, and restate the claim as "O(u) in ε and in the student–teacher
    gap for the top-K cells; tail cell floor ε·ulp(|log Z_tail|)".**

---

## 2. A9 findings

### 2.1 mamba_ssm `MambaSplitConv1dScanCombinedFn`: what is stored and what is recomputed (CODE-READ `mamba_ssm/ops/triton/ssd_combined.py`, `modules/mamba2.py`)

- **Default path.** `Mamba2(d_conv=4, chunk_size=256, use_mem_eff_path=True)` (`mamba2.py:42,59,60`) dispatches to
  `mamba_split_conv1d_scan_combined` whenever `inference_params is None` (`:184`).
- **Forward** (`ssd_combined.py:842-899`):
  - `xBC_conv = causal_conv1d_fwd_function(xBC, w, b, seq_idx, None, None, silu)`. The conv initial and final states
    are `None` (fused-path limitation already noted in LIT-A3-D2 §2.2).
  - Then `_mamba_chunk_scan_combined_fwd` runs 5 kernels: cumsum → chunk_state → state_passing → bmm(CB) → chunk_scan.
  - xBC_conv is a full T×(HP+2GN) HBM tensor that lives only during the forward.
- **Saved set** (`:888-889`): `zxbcdt, conv1d_weight, conv1d_bias, out_x, A, D, dt_bias, initial_states, seq_idx,
  rmsnorm_weight, rstd, outproj_weight, outproj_bias`. **Not saved:** xBC_conv (u), dt after softplus, dA_cumsum, the
  chunk states, and the out_proj input (recomputed when out_proj is fused, `recompute_output`).
- **Backward** (`:903-980`):
  - "# Recompute x, B, C": one extra full conv kernel, giving u in HBM again.
  - `dxBC = torch.empty_like(xBC)`: a second T×(HP+2GN) bf16 buffer.
  - `_mamba_chunk_scan_combined_bwd` recomputes `CB`, `_chunk_state_fwd` and `_state_passing_fwd` (`:443-445`), then
    runs dz, dstates, state-passing-bwd, dx, dB, dC and dCB kernels.
  - Last, `causal_conv1d_bwd_function(xBC, w, b, dxBC, seq_idx, …, silu)` maps dxBC → dxBC_given (`:969-974`). The
    conv backward recomputes the pre-activation internally (LIT-A3-D2 §2.1).
- **Naive path for comparison** (`use_mem_eff_path=False`): `causal_conv1d_fn` saves its input xBC (a view, which keeps
  the whole `zxbcdt` storage alive). `MambaChunkScanCombinedFn` saves `out/out_x, x, dt, dA_cumsum, A, B, C, D, z, …`
  (`:606`), i.e. **u = (x, B, C) is retained** and dA_cumsum (fp32) is retained. This is the "unfused" baseline the
  brief describes.
- **Megatron PR #8854** (FETCHED body, open, 2026-11-03): "Fused split + conv1d + varlen SSD autograd Function, following
  `MambaSplitConv1dScanCombinedFn`. It keeps the same activations for the backward as the fused path and recomputes
  conv1d." It adds "a 4-byte per-token sequence index".

### 2.2 PyTorch blog "Accelerating Mamba2 with Kernel Fusion" (Astra, Dao, Hoque; 2026-02-06, updated 2026-05-04; FETCHED)

- Fuses the 5 SSD **prefill (forward)** kernels into one Triton kernel. It gets 1.50–2.51x on the SSD and an 8–20 %
  end-to-end speedup (Mamba-2 2.7B; ~20 % at 1K context from launch overhead). Inter-chunk order uses atomics on
  matched grids.
- **Conv fusion is proposed, not done:** "Since the convolution is depth-wise (no channel mixing), the SSD could load
  d_conv extra along the seqlen dimension and load the conv weights to perform the convolution in registers or shared
  memory."
- Layernorm fusion "with limited benefit": reading y from L2 was not enough, and syncing across heads stalled.
- Resource limits relevant to A9's SRAM budget:
  - "This fused kernel only gets 25% occupancy in the current config, limited by registers and shared memory."
  - The kernel is "effectively L2-bound rather than DRAM-bound."
  - Optimal chunk size drops from 256 (unfused) to **128** (fused).

  OWN-REMARK: adding K−1 halo rows and the conv weights to SRAM raises pressure on an already occupancy-limited kernel.
  The A9 test should report occupancy, not only bytes.
- "Relaxed dtypes" (fp16 for some internals, about 16 % faster) leave ≈1/3 of outputs non-bitwise. All are within
  1e-2, and >99.7 % are within 1e-3.

### 2.3 Inference-only true conv fusions

- **TokenSpeed PR #3978** (FETCHED, merged 2026-12-01; Kimi-K3.1 KDA, gfx950):
  - "the gfx950 prepare kernel now applies the short convolution and SiLU to the projection rows itself".
  - Fused conv+prepare **124.6 → 100.2 µs** at 8,192 tokens on MI350X; row-load conv 87.5 → 60.9 µs.
  - "changes results by rounding, through FP32 tap accumulation and an approximate SiLU reciprocal, while its
    convolution windows remain bit-identical".
  - Forward only.
- **flywheel-tpu** (README FETCHED): Pallas `fused_conv1d_gdn` / `fused_conv1d_kda`, "causal depthwise conv1d + silu over
  the packed qkv projection, then the chunked delta rule". Conv state `(num_slots, kernel_size - 1, dim)` (minimal K−1
  rows), kernel_size 2–17. "Both are inference-only (no backward pass)".
- fla PR #661 (SEARCH): fuses head-wise L2 norm into the short conv. Not conv-into-scan.

### 2.4 Mamba-3 (arXiv 2603.15569, Lahoti et al., FETCHED; mamba_ssm `modules/mamba3.py`, `ops/triton/mamba3/mamba3_siso_fwd.py` CODE-READ)

- "Combined with explicit B,C bias terms, Mamba-3 can empirically replace the short causal convolution". In the 440M
  ablation: "Mamba-3 15.72, Mamba-3 + conv 15.85". `mamba3.py` contains no conv at all.
- The internal width-2 "convolution on the state-input B_t x_t" is handled inside one program per (batch, head), with a
  sequential loop over chunks:
  - The gates of token t+1 are read directly from HBM (`dt_ptr + (offs_seqlen + 1)`, `trap_ptr + (offs_seqlen + 1)`,
    `mamba3_siso_fwd.py:293-306`), giving `scale = shifted_gamma + gamma`.
  - The chunk/sequence boundary uses `Input_K_State`/`Input_V_State`: one extra rank-1 step
    `acc += v_state k_stateᵀ · dt · (1 − trap)` (`:360-371`).

  This is a working example of the "halo read directly from neighbouring rows + (K−1)-row boundary state" pattern, for
  K = 2.

### 2.5 Where the retained saving does exist: GDN/KDA (fla, CODE-READ)

- `chunk_gated_delta_rule` saves `q, q_rstd, k, k_rstd, v, g, beta, A, …, w, v_new` (`gated_delta_rule/chunk.py:333`).
  q, k, v here are the **post-conv** activations; the L2 norm is recomputed from rstd.
- The conv module is separate (`fla/modules/causal_conv1d/ops.py`) and recomputes `y` in its backward (comment at
  `:507`). A conv fused into the GDN chunk kernels therefore removes a retained T×(2·K_dim + V_dim) slab.

### 2.6 Halo and segment handling (cross-reference)

- Packed batches: the K−1 halo rows read from the previous chunk must be segment-masked (`seq_idx` equality), and the
  halo cotangent must not cross a segment start. The known upstream bugs are listed in LIT-I1-I2 §3.4: causal-conv1d
  #140 (padding gets gradient), mamba #1082/#1083 (`0·inf` from mask-by-multiply), causal-conv1d #117 (OOB at lengths
  63/64/65, 127/128/129) and #114 (uint32 offset wrap).
- causal-conv1d's own backward halo with fused SiLU is 2(K−1) input rows + (K−1) dout rows (LIT-A3-D2 §2.1).

### 2.7 OWN-CHECKED arithmetic: retained bytes, HBM passes, accuracy (`chk/a9_bytes.py`)

Assumptions: expand 2 (HP = 2·d_model), P = 64, G = 1, N = 128, d_nonssm = 0, bf16 activations, RMSNorm and out_proj
fused. Boundary = mixer only; in_proj's saved input is shown separately.

| d_model | naive retained B/token | mem-eff (default) | fused (A9) | u share of naive | … incl. in_proj input | transient u + dxBC (mem-eff) |
|---|---|---|---|---|---|---|
| 2048 | 34 180 | 25 220 | 25 220 | 25.5 % | 22.7 % | 17 408 B/token |
| 2880 | 47 648 | 35 256 | 35 256 | 25.3 % | 22.5 % | 24 064 |
| 4096 | 67 332 | 49 924 | 49 924 | 25.1 % | 22.4 % | 33 792 |
| 6656 | 108 772 | 80 804 | 80 804 | 24.9 % | 22.2 % | 54 272 |

- If the boundary is "conv+scan only", with xBC counted as a standalone tensor, u's share rises to ≈ (HP+2GN)/(2(HP+2GN)+HP)
  ≈ 34 %. **The > 30 % claim depends entirely on the boundary and the baseline.**
- HBM passes over a T×(HP+2GN) bf16 slab per step that the fused design removes vs mem-eff: forward conv read + write (2),
  backward recompute read + write (2), dxBC write + read (2) = **6**. The fused design adds (K−1)/C halo re-reads per
  consuming kernel; u is consumed by about 3 forward and 5 backward kernels.
- **Accuracy (OWN-PROVED from CODE-READ casts).**
  - chunk_state: `b = load(B).to(fp32); b *= scale; b = b.to(bf16); acc += dot(x, b)` (`ssd_chunk_state.py:241-254`).
  - chunk_scan: `cb.to(bf16)` before `dot(cb, x)`, and `x_residual.to(fp32) * D` (`ssd_chunk_scan.py:148-166`).

  An fp32 u in SRAM is cast to bf16 before every dot. So x and the CB inputs see exactly one rounding in both designs,
  and the results are bitwise equal given the same conv accumulation order. Only `B·scale` (2 roundings → 1) and the
  D-residual (1 → 0) improve. The conv recompute's extra MACs (K = 4 per element per recompute, about 8 recomputes) are
  < 1 % of SSD MACs at P = 64, N = 128, C = 128. The cost is registers/occupancy (§2.2), not MACs (OWN-CONJECTURED).

### 2.8 Backward structure (CODE-READ + OWN)

- dB/dC: `nheads_per_program = max(min(ceil(b·nchunks·H / sm_count), H/G), 1)`, `nsplits = cdiv(H/G, nheads_per_program)`.
  The buffers are `dB, dC = empty(b, T, nsplits, G, N, fp32)` (`ssd_chunk_state.py:938-940`, `ssd_chunk_scan.py:1486-1488`).
  dx is per head, with no reduction.
- OWN-PROVED: `xBC-bar = convᵀ(SiLU'(pre) ⊙ u-bar)` is linear in u-bar. So each split can apply convᵀ to its partial
  dB/dC, and the existing nsplits sum stays deterministic. The left halo (K−1 rows into the previous chunk) is a
  write-write conflict between programs. A per-chunk side buffer `halo[nchunks, K−1, width]` (fp32) plus one tiny
  add-kernel keeps it deterministic. Its size is (K−1)/C ≈ 2.3 % of one slab at C = 128.

---

## 3. A11 findings

### 3.1 Megatron issue #8852 / PR #8854: chunks restart per sequence, in training (FETCHED, both open, 2026-11-03)

- Problem as stated: "the chunk boundaries inside a sequence move with its offset, so the accumulation order changes and
  the output is not bitwise stable. In one MambaMixer (TP1), placing a 1000-token sequence at offsets 0, 300 and 977 of
  a 1977-token pack changed about 28K elements of its output."
- Results (bf16), quoted:
  - "The `out_proj` input is bitwise identical across packings in all 11 tested TP/CP/SP combinations (TP and CP up to
    8), with a pinned kernel config across processes".
  - "Errors against an FP64 reference are on par with mamba_ssm's backward."
  - **Cost:** "for packs of long documents, about +2% conv1d + SSD time and 1.3x the transient forward peak; the backward
    peak and saved activations are unchanged. An RL bin with 17 sequences in 1026 slots costs about 1.08x time and 1.7x
    forward peak. Many short documents cost more, since chunks no longer span sequences (1024 documents of 64 tokens:
    about 1.5x time and 2x forward peak)."
- Limitations, quoted:
  - "cannot be captured in CUDA graphs (the chunk layout needs a host sync)".
  - "A pack must have fewer than 65536 / g chunks".
  - "No `initial_states` or final-state outputs".
- Rejected alternatives, quoted:
  - Pad every sequence to a multiple of C ("adds padded tokens and a gather/scatter").
  - "A fixed-size chunk layout in `PackedSeqParams`, which would allow CUDA graphs … took 1.9x the SSD time and 2x the
    backward peak".
- Tests: FP64 reference, "bitwise packing invariance", bit-exact deterministic replay; atomics by default and ordered
  workspaces in deterministic mode.

### 3.2 fla varlen: per-segment chunks, no grouping (CODE-READ `fla/ops/utils/index.py`, `fla/ops/common/chunk_o.py`)

- `prepare_chunk_indices(cu_seqlens, BT)` returns pairs `(seg_id, intra_chunk_idx)` with `chunk_counts = cdiv(len, BT)`.
  This is exactly the brief's alignment: each segment is split into ≤ BT chunks from its own start.
- Each kernel program loads `(i_n, i_t)`, then `bos, eos` from `cu_seqlens`, then `T = eos − bos`
  (`chunk_o.py:90-98`). Out-of-range rows are zero-padded by `boundary_check`, so **a short segment still pays a full
  BT×BT tile**. The grid is `len(chunk_indices)`. There is no packing of several short segments into one program.
- `chunk_h_split.py` handles the opposite regime: few long sequences, split for parallelism.
- `index.py` comments on host syncs: "With CUDA `counts`, `repeat_interleave` reads `counts.sum()` on the host (one
  device sync). Pass host-side counts to avoid it."

### 3.3 vLLM logical chunks; fused-SSD varlen (cross-reference and FETCHED)

- vLLM splits into logical chunks at sequence and physical-chunk boundaries, launches one program per logical chunk and
  masks by `chunk_size_limit` (LIT-I1-I2 §3.3, CODE-READ there).
- PyTorch blog: in the fused SSD kernel, vLLM's "pseudo chunks" are processed by "a for loop to process all pseudo chunks
  in the current chunk … We use masking based on the sequence index instead, since masking provides a speedup. Both
  offsetting and masking read/write the same amount of data at runtime, but the masking might be more predictable for
  the compiler".

### 3.4 mamba_ssm physical chunks: what is skipped (CODE-READ `ssd_chunk_scan.py:135-150`)

- `K_MAX = chunk_size_limit if not IS_CAUSAL else min((pid_m + 1) * BLOCK_SIZE_M, chunk_size_limit)`; the loop runs
  `for k in range(0, K_MAX, BLOCK_SIZE_K)`. Only causal (upper-triangle) sub-tiles are skipped.
- Comment at `:139-140`: "If there's seq_idx, we already set cb[i, j] = 0 for seq_idx[i] != seq_idx[j]. So we don't need
  masking wrt seq_idx here." Cross-segment entries are computed in bmm, zeroed, then multiplied.
- OWN-REMARK: the one-line sub-tile skip is `K_MIN = floor((seg_start(row offs_m[0]) − chunk_start)/BLOCK_K)·BLOCK_K`.
  It only helps when segments are longer than BLOCK_M.

### 3.5 OWN-CHECKED layout model (`chk/a11_layouts.py`, arithmetic, no GPU)

Work is counted in b×b causal sub-tiles actually multiplied. "grouped" = aligned for segments > C/4, plus first-fit
packing of segments ≤ C/4 into one C-slot program with block-diagonal sub-tile skip. States = fp32 P×N per head per
chunk stored. C = 128.

| scenario | b | work phys / aligned / grouped / ideal Σℓ²/2 | programs phys / aligned / grouped | states phys / aligned / grouped-needed |
|---|---|---|---|---|
| 1024×64 (Megatron #8852) | 16 | 18432 / 10240 / 10240 / 8192 | 512 / 1024 / 1024 | 512 / 1024 / **0** |
| 1024×64 | 64 | 1536 / 1024 / 1024 / 512 | 512 / 1024 / 1024 | 512 / 1024 / 0 |
| 4096×16 | 16 | 18432 / 4096 / 4096 / 2048 | 512 / 4096 / **512** | 512 / 4096 / 0 |
| 4096×16 | 64 | 1536 / 4096 / 1024 / 128 | 512 / 4096 / 512 | 512 / 4096 / 0 |
| lognormal (n=114, T=32768) | 32 | 2560 / 2515 / 2517 / 1888 | 256 / 312 / 310 | 256 / 312 / 198 |
| 4×8192 | 32 | 2560 / 2560 / 2560 / 2048 | 256 / 256 / 256 | 256 / 256 / 252 |

Reading:

- For 1024×64, aligned does 0.56x the multiplied sub-tiles of physical but has 2x the programs and 2x the states, and
  Megatron measures **1.5x the time and 2x the forward peak**. The states ratio (2.0) matches the peak ratio.
  OWN-CONJECTURED: the state tensor dominates the forward transient.
- With 64×64 tiles, aligned is *worse* than physical for 16-token segments (4096 vs 1536). Grouping is required.
- The brief's "C² → Σ len²" is the ideal column. The realisable saving at tensor-core tile sizes is the
  physical/grouped ratio: 1.5–4.5x for 16-token segments, ~1.5x for 64-token segments.

### 3.6 OWN-PROVED: needed-state bound

A chunk's state is read only by the next chunk of the same segment, and by the final-state output if one is requested.
Needed states = Σ_s (⌈L_s/C⌉ − 1) ≤ Σ_s (L_s − 1)/C < T/C. So a state buffer of ⌊T/C⌋ (+ n_seg final states only if
requested) is enough for **any** segmentation. Consequences:

- The buffer can be allocated statically from T alone. That removes the host sync for allocation, though not for the
  grid; see the next bullet.
- The aligned-layout 1.3–2x forward peak goes away.
- Single-chunk segments skip chunk_state and state_passing entirely: y = (L∘CBᵀ)x + Dx with a zero initial state.

Grid bound (OWN-PROVED, simple): with the C/4 grouping threshold, programs ≤ 5·T_long/C + 2·T_short/C + 1 ≤ 5T/C + 1. A
static grid of that size with early exit avoids the per-microbatch host sync that blocks CUDA graphs in #8854. It
still needs an on-device chunk table (searchsorted / scan); see mamba #969 in LIT-I1-I2 §3.4.

### 3.7 OWN-CONJECTURED: bitwise invariance hazard for grouped programs

Masked cross-segment terms are exact zeros and do not change the sum. But a segment at offset o inside a group has its
j-range cut at BLOCK_K/MMA-k boundaries shifted by o mod BLOCK_K. That gives a different accumulation tree than the
per-row run, which starts at 0. Prediction: bitwise packed == per-row holds iff every group offset ≡ 0 (mod BLOCK_K),
or the per-row reference uses the same phase. In numpy (1,8,7)/binary32 emulation, the result depends on the
accumulation order implemented. Make the order canonical relative to the segment start.

### 3.8 Related

- Sparse State Expansion (arXiv 2507.16577, abstract FETCHED): SEARCH-level claim that a "masking-based approach offers
  competitive efficiency for short sequences (≤1k), whereas the varlen implementation is more efficient for longer
  sequences". Not verified in their text.
- Dispatch-Aware Ragged Attention (arXiv 2604.15408, abstract FETCHED): for ≤197-token segments, "host-side kernel
  dispatch consumes ~50 μs regardless of workload". Their Triton kernel's floor is ~24 μs (2.17x lower than FA2 varlen).
  This supports measuring launches/programs for many short segments.

---

## 4. D8 findings

### 4.1 Barron, Gnanapragasam, Tschannen, "A Fix for Softmax and Cross-Entropy" (arXiv 2610.31642v3, 2026-10-22/29; FETCHED)

- **Softmax Collapse.** Once the margin m > c_d, "standard implementations form the denominator 1+e^{−m}, which rounds
  to 1". The target gradient becomes 0 while the non-target gradients stay positive. Cliffs: "≈5.5 in bf16, 16.6 in
  fp32, and 36.7 in fp64". Fix (Eq. 5): exclude the argmax from the sum, `logsoftmax = z̃ − log1p(s_others)`, and set
  the argmax gradient to −Σ others (Eq. 7).
- **Softmax Cancellation** (§3): "computing q and p separately and subtracting them … loses precision when z_S is close
  to z_T". Also "q and p do not match to machine precision even when z_S = z_T, leaving a non-zero gradient". Fix (Eq. 9):
  - d_k = δ_k − Σ_i p_i δ_i with δ = z_S − z_T;
  - s_k = d_k − log1p(Σ_i p_i expm1(d_i));
  - u_k = p_k expm1(s_k), falling back to q − p when |s_k| ≥ 1;
  - g = u − q Σu.
- **Distillation** (§7): student initialised to the teacher, T = 4. Standard soft CE drifts: bf16 residual ~1e-3 "drives
  the student away from the teacher and degrades test accuracy"; fp32 shows "an initial KL spike and a ~1e-6 floor".
  The fixed version stays at KL = 0.
- Erratum worth copying into tests: an earlier code version gave NaN when all but one logit were −∞, because
  `softplus(log s)` differentiates through log 0 at s = 0. Use `log1p(s)`.

### 4.2 Liger-Kernel (CODE-READ at `0669dc360d`; PRs FETCHED)

- **`ops/fused_linear_kl_div.py`** (added by PR #1423, merged 2026-09-14; collapse fix in PR #1555, merged 2026-12-02).
  Chunked over BT, it computes logits per chunk (`input_chunk @ W.t()`, native dtype in HBM, fp32 in registers) against
  a **dense** target `Q (BT, V)` of probabilities.
  - Pass 2 sums the max entries apart: `log_s = where(n_max == 1, log1p(s_others), log(s))` (`:120`), citing "arXiv
    2610.31642, Eq. 5".
  - Argmax gradient: `d_argmax = scale·(a2_others − a2·s_others/s)/T`, used when `(x == m) & (s < 2)` (`:126,151`).
  - Small-KL branch when `max_gap ≤ 0.5`: `KL = a2 log a2 + Σ Q(e^−gap − 1 + gap) + a2(log1p(B) − B) + a2 log1p(R)`
    (`:158-162`), with `_exp_excess(d)` a degree-8 Taylor of `e^−d − 1 + d` for |d| ≤ 0.5 (`:45`). This is the φ-form
    plus an off-support mass term R.
  - **No softcap, no top-K, no tail bucket.** `eps = 1e-10` clamps log Q.
  - Memory (PR #1423, RTX 4060 Laptop, H = 4096, V = 128256, bf16): BT = 2048 6537 → 4310 MB; BT = 4096 12072 → 6594 MB;
    BT = 1024 4793 → 4244 MB, "Runtime is at parity with the baseline at BT=1024 (0.89x)".
  - PR #1555 overhead: "fused KL is 2-3% slower, fused JSD 1-2%" (3090 Ti, bf16, H = 4096). "Not touched: … the chunked
    distillation losses".
- **`ops/fused_linear_jsd.py`**:
  - `_project_to_float32` asks the GEMM for fp32 output, because "Casting *after* the matmul … is precision-inert: the
    logits are already rounded to the input dtype by then, and JSD is a difference of nearly-equal distributions where
    that rounding cancels catastrophically in `dx`".
  - The teacher is dense (teacher hidden @ teacher W per chunk).
  - Chunk-memory constant: "constant 16 beats constant 8 by … −19.9% (BT=1024)" on B300.
- **`ops/cross_entropy.py`** supports softcap with gradient `(1 − tanh²(x/softcap))` (`:255-256`), recomputed from the
  softcapped value. The KL/JSD kernels do not support softcap.
- `chunked_loss/fused_linear_distillation.py`: dense teacher via `torch.func.grad_and_value` + `torch.compile`,
  `chunk_size=1024` rows, `log_softmax(student.float())`. No top-K.

### 4.3 verl `forward_kl_topk_tail` (docs FETCHED; CODE-READ `verl/trainer/distillation/tail_kl.py`, `fsdp/losses.py`, `megatron/losses.py`)

- Loss: `Σ_{T_k} ν log(ν/π) + (1 − P_k) log((1 − P_k)/(1 − Q_k))`. The docs say: "This is the exact KL after
  coarse-graining the vocabulary into the k selected tokens plus one tail bucket".
- Tail by subtraction:
  - `teacher_tail = (1.0 - teacher_topk_mass.float()).clamp(0, 1)`;
  - `student_tail = (1.0 - student_topk_mass.float()).clamp(min=tail_mass_eps)`, default `tail_mass_eps = 1e-6`
    (`tail_kl.py:36-37`). The docs: "only guards log(0) when the student top-k mass rounds to one in finite precision".
- **Gradient regime switch:** `tail_is_active = raw_student_tail > tail_mass_eps`. When inactive, the out-of-top-k
  scale becomes `teacher_topk_mass`, which drops the tail term (`:59-65`). So below a student tail of 1e-6 the gradient
  is a different objective. OWN-REMARK: this is a silent discontinuity.
- Masses come from `Σ exp(top-k log-probs)` (vLLM logprobs for the teacher). In the FSDP path, the student log-probs
  stream `logsumexp + gather` over chunks "without materializing [B, T, V]". The Megatron path uses vocab-parallel
  log-softmax with all-reduces.
- "current inference servers return log-probabilities for the sampled token and the teacher top-k tokens, but do not
  support gathering log-probabilities at arbitrary token IDs."

### 4.4 Other top-K and fused-head work

| Source | Tail handling | Fused head? | Precision notes |
|---|---|---|---|
| TA-OPD, Huang & Wei, arXiv 2608.14728 (FETCHED App. D.2) | reverse KL over top-k + tail token. `log(1−p_tail) = logsumexp(top-k log-probs)`, then `log1mexp(clamp_max(·, −eps))` | no | "numerical error can make the sum … exceed one … producing NaN gradients". The log1mexp route keeps the absolute-error floor of normalised logs (LIT-A3-D2 §3.6: ε lost for ε ≲ 1e-6) |
| LFM2 DTK, arXiv 2511.23404 (FETCHED §3.3, App. A) | Bernoulli KL on P_T(𝒯) + P_T(𝒯)·τ²·KL of tempered conditionals, K = 32 | no | none; also says "naive Top-K+temperature" KL grows as τ² |
| Ryskulov et al., arXiv 2608.03796 (FETCHED) | **no tail, no renormalisation**: `L = Σ_S p log p − Σ_S p z + M log Z`, K = 100 | **yes**: chunked fused projection; 78 (dense) → 62 (fwd-chunked) → 58 GB (fused) at 8K on H200; ≈128 GB vs ≈250 GB at 32K | none. OWN-REMARK: the gradient on tail logits is M·q_j > 0, so the minimiser is the renormalised teacher with student tail → 0 |
| Dasgupta et al., arXiv 2602.20816 (FETCHED abstract) | teacher tail = 1 − Σ top-K | no | none |
| Khanbayov & Kurban, arXiv 2610.15589 (FETCHED abstract) | analysis: renormalised top-k has exactly zero gradient along tail-mass directions ("2-3×10^−15 of the gradient"); tail drifts. Full distribution recoverable from k = d+1 logits | – | – |
| Shen et al., arXiv 2607.07050 (FETCHED abstract) | top-32 "retains 99.99% mass" yet misses the decision token; "mass displayed as 1.000000" | – | OWN-REMARK: a display-precision symptom of 1 − Σ |
| DisaggKD, arXiv 2610.17644 (FETCHED excerpts) | full vocab, windowed over vocab shards, exact | yes (ModelOpt-based) | with an fp8 teacher head the KD loss reads 0.505–0.665 vs 0.249–0.290 with bf16 |
| arXiv 2605.16826 (FETCHED App. H.2) | full vocab, streaming online-LSE over vocab tiles | yes | none |
| Gemma 3 report, arXiv 2503.19786 (FETCHED) | "sample 256 logits per token … renormalized" | – | Gemma 3 replaced Gemma 2's (attention) soft-capping with QK-norm. RECALLED: Gemma 2 used a final-logit softcap of 30 |
| Marin PR #10682 (FETCHED, merged 2026-11-11) | – | Triton, one pass per row | collapse fix; "k3 … `exp(r) - 1 - r` … uses `expm1`". H100, V = 151,936, 32,768 tokens: training logprobs + entropy 67.4 ms / 9.56 GiB → 29.6 ms / 9.27 GiB. Before the fix, 20 % of active tokens had entropy exactly 0 in bf16 |
| Apple CCE (CODE-READ) | – | yes (CE) | `filter_eps="auto" = finfo(dtype).eps/32` (2^−12 for bf16) skips whole gradient blocks. **Logits are cast to bf16 before softcap and softmax** (`cce_backward.py:182`). Softcap gradient is `dv·(1 − v²)` on v = output/softcap |

**Not found:** a fused head that (a) takes top-K teacher logits plus a teacher log-tail scalar, (b) accumulates the
student tail sum directly during the vocab stream, or (c) supports softcap for KD. Liger's KL has (b)-like care for
the argmax only.

### 4.5 OWN-CHECKED: three evaluation forms of the bucket KL (`chk/d8_forms.py`)

Setup: numpy float32 emulation (pairwise summation, not a tiled kernel). V = 131072, K = 32, softcap τ = 30, seed 0.
Teacher pre-softcap logits are N(−5, 1) with K entries lifted to set the teacher tail ε. Student = softcap(a + η·n). The
oracle sends fp32 y_I, log Z_q and log Z_tail^q, each rounded from exact fp64. The reference is fp64 on the same fp32
z and y.

The three forms:
- **A** = verl-style subtraction (CODE-READ formulas).
- **B** = brief as written: t_c = log P_c − log Q_c, s_T accumulated directly, φ = expm1(t) − t, g_c = Q_c·expm1(t_c).
- **C** = centred bucket form: δ_i = z_i − y_i, δ_T = (m + log s_T) − log Z_tail^q, d = δ − Σ_c Q_c δ_c,
  t = d − log1p(Σ_c Q_c expm1(d)), then the same φ and g as B.

| ε | η | KL_ref | rel err KL: A / B / C | rel err cell gradient: A / B / C |
|---|---|---|---|---|
| 1e-2 | 0 | 0 | 7.8e-8 / 0 / 0 (abs) | 1.2e-7 / 0 / 0 (abs) |
| 1e-2 | 1e-6 | 3.3e-13 | 1.2e5 / 4.2e-2 / 1.0e-2 | 0.85 / 0.10 / 1.3e-4 |
| 1e-2 | 1e-2 | 3.5e-5 | 3.8e-3 / 9.0e-6 / 1.1e-5 | 1.5e-4 / 3.2e-6 / 2.1e-6 |
| 1e-5 | 1e-6 | 3.2e-13 | 1.1e5 / 0.93 / 1.4e-3 | 5.1 / 1.0 / 7.4e-7 |
| 1e-7 | 0 | 0 | 2.4e-7 / 2.7e-14 / 0 (abs) | 1.2e-7 / 4.4e-8 / 0 (abs) |
| 1e-7 | 1e-6 | 3.1e-13 | 7.6e5 / 0.22 / 1.5e-2 | 0.17 / 0.48 / 2.5e-7 |
| 1e-7 | 1e-2 | 1.4e-5 | 1.7e-2 / 1.8e-5 / 1.8e-5 | 7.0e-5 / 4.3e-5 / 2.4e-7 |
| 1e-9 | 1e-6 | 1.4e-13 | 7.2e6 / 2.9 / 2.0e-2 | 1.9 / 1.8 / 9.0e-7 |
| 1e-9 | 1e-2 | 5.3e-6 | 0.18 / 2.5e-5 / 2.8e-5 | 2.9e-4 / 2.8e-4 / 9.4e-7 |

(The full 16 rows are in the script output.)

Interpretation:
- B's KL value is ε-uniform at moderate gaps (≤ 2.5e-5 at η = 1e-2), but its gradient error scales like
  ulp(|log Z|)/|t|. It reaches O(1) as student → teacher; this is Softmax Cancellation at the bucket level.
- C's gradient error is ≤ 1.3e-4 in all 16 cases and ≤ 1e-6 whenever ε ≤ 1e-5.
- C's KL floor at η = 1e-6 (1e-3–2e-2 relative on a KL of ~3e-13) comes from the tail cell. δ_T is a difference of two
  O(30) fp32 numbers, so its absolute error is about ulp(|log Z_tail|) ≈ 2e-6, weighted by ε. This floor is set by the
  wire format.
- C returned exactly 0 at η = 0 in all 4 cases with this seed. In general, expect |t_T| ≤ a few ulp(|log Z_tail|).
- The OWN-CHECKED caveats from LIT-A3-D2 (log1mexp fails for ε ≲ 1e-6; direct Z_tail ≤ 2.1e-6 down to ε = 7.9e-11) are
  consistent with columns A and B.

---

## 5. Gaps (searched, not found)

- A fused conv + scan **training** kernel with a backward that emits xBC-bar directly. The halo-cotangent handling is
  unpublished; every true fusion found is inference-only.
- Any measurement of retained vs transient memory for conv fusion. The only conv-fusion timing is TokenSpeed's
  forward-only 124.6 → 100.2 µs.
- Grouping several short segments into one chunk program with block-diagonal sub-tile skipping, in mamba_ssm, vLLM,
  fla, Megatron or any paper. Physical-chunk masking (mamba_ssm) and per-segment alignment (fla/vLLM/Megatron) are the
  only two designs.
- Chunk-state elision for single-chunk segments, or a static state-buffer bound.
- A fused head that combines softcap and top-K KD; a teacher server API that returns log Z or log Z_tail (vLLM returns
  top-k log-probs only, per verl and TA-OPD); any precision analysis of the tail bucket beyond "clamp to eps".
- Measured quality impact of tail-bucket precision. Barron et al. show drift only for dense soft CE on a toy MLP.

## 6. Testable follow-ups (measurable payoff, charter rule 4)

1. **A11-S: needed-state elision plus a static buffer.**
   - Claim: allocating chunk states only for chunks with a same-segment successor (≤ ⌊T/C⌋, §3.6) and skipping
     chunk_state/state_passing for single-chunk segments gives bitwise-identical outputs and gradients to the aligned
     layout, with a state buffer of ⌊T/C⌋ for any packing.
   - Test: impl/a8 engine; packs {1024×64, 4096×16, RL-like 17 in 1026 slots, 4×8192} at C = 128, P = 64, N = 128,
     H = 64. Assert bitwise equality, and assert state bytes ≤ ⌊T/C⌋·H·P·N·4.
   - Payoff: removes the measured 1.3–2x forward peak of #8852 (> 30 % peak-workspace cut for short-doc packs). Static
     allocation also enables CUDA graphs.
2. **A11-G: grouped short segments with BLOCK_K-aligned offsets.**
   - Claim: grouping segments ≤ C/4 into one program, with offsets rounded up to multiples of BLOCK_K, keeps
     packed == per-row bitwise (§3.7) and cuts programs from Σ⌈L/C⌉ to ≈ T/C.
   - Counter-test: unaligned offsets must break bitwise equality but stay within rel-L2 1e-6 (binary32).
   - Payoff: programs 4096 → 512 and multiplied sub-tiles 4096 → 1024 (64-tiles) for 4096×16 (§3.5), i.e. > 1.15x
     wall-time vs aligned for short-doc packs. Guard: use grouping only if n_seg ≥ T/C (otherwise identical to aligned),
     so there is zero regression for dense batches.
3. **A9-R: fix the baseline and boundary, then measure transient memory.**
   - Claim: against mamba_ssm mem-eff, the fused kernel saves 0 retained bytes, 2·(HP+2GN)·2 B/token of transient
     memory and 6 slab passes per step.
   - Claim: against the naive path, it saves (HP+2GN)·2 B/token retained, ≈25 % of the mixer (table §2.7).
   - Claim: against fla GDN, it saves T·(2K_dim+V_dim)·2 B retained.
   - Test: an analytic byte counter in impl/ that checks the three numbers per d_model ∈ {2048, 2880, 4096, 6656}.
   - Accuracy test: the x and CB operands are bitwise equal to the unfused path given the same conv order; only the
     scaled-B and D-residual paths differ.
   - Payoff: avoids certifying a false > 30 % claim. The peak-transient cut is real: 54 KB/token at d_model = 6656.
4. **D8-C: centred bucket form.**
   - Claim: computing t_c = d_c − log1p(Σ Q expm1(d)) from δ_i = z_i − y_i and δ_T = m + log s_T − log Z_tail^q gives
     cell-gradient relative error ≤ 1e-3 for η ≥ 1e-6 and every ε ∈ [1e-9, 1e-2], and g ≡ 0 at z = y.
   - Form B (log-difference) fails the η = 1e-6 rows with relative error ≥ 0.1 (§4.5).
   - Test: `chk/d8_forms.py` inputs against `impl/d7_fused_head_kernels.py` streaming.
   - Payoff: strictly tighter finite-precision stability. Cost: one log1p and K+1 expm1 per row.
5. **D8-W: a wire format that survives stock teachers.**
   - Claim: with only vLLM top-k log-probs, no log Z_tail, the tightest achievable ε is limited by the absolute error of
     the top-k log-probs, about ulp(|log Z|) ≈ 2–4e-6. So the tail term is unreliable for ε ≲ 1e-5. A teacher-side
     direct Z_tail accumulation (2K + 2 scalars) removes the limit.
   - Test: emulate vLLM fp32 logprob rounding, sweep ε.
   - Payoff: decides whether D8 needs a teacher-kernel change, and sets the guard `use_tail_term iff ε_reported ≥ 1e-5`
     for log-prob-only teachers.

## 7. Sources

A9:
- [mamba_ssm ssd_combined.py](https://github.com/state-spaces/mamba/blob/main/mamba_ssm/ops/triton/ssd_combined.py) (CODE-READ)
- [mamba2.py](https://github.com/state-spaces/mamba/blob/main/mamba_ssm/modules/mamba2.py) (CODE-READ)
- [ssd_chunk_state.py](https://github.com/state-spaces/mamba/blob/main/mamba_ssm/ops/triton/ssd_chunk_state.py) (CODE-READ)
- [ssd_chunk_scan.py](https://github.com/state-spaces/mamba/blob/main/mamba_ssm/ops/triton/ssd_chunk_scan.py) (CODE-READ)
- [mamba3.py](https://github.com/state-spaces/mamba/blob/main/mamba_ssm/modules/mamba3.py) (CODE-READ)
- [mamba3_siso_fwd.py](https://github.com/state-spaces/mamba/blob/main/mamba_ssm/ops/triton/mamba3/mamba3_siso_fwd.py) (CODE-READ)
- [PyTorch blog: Accelerating Mamba2 with Kernel Fusion](https://pytorch.org/blog/accelerating-mamba2-with-kernel-fusion/) (FETCHED)
- [Mamba-3, arXiv 2603.15569](https://arxiv.org/abs/2603.15569) (FETCHED)
- [TokenSpeed PR #3978](https://github.com/lightseekorg/tokenspeed/pull/3978) (FETCHED)
- [flywheel-tpu](https://github.com/MITEGithub/flywheel-tpu) (README FETCHED)
- [fla PR #661](https://github.com/fla-org/flash-linear-attention/pull/661) (SEARCH)
- [fla gated_delta_rule/chunk.py](https://github.com/fla-org/flash-linear-attention/blob/main/fla/ops/gated_delta_rule/chunk.py) (CODE-READ)

A11:
- [Megatron-LM issue #8852](https://github.com/NVIDIA/Megatron-LM/issues/8852) (FETCHED)
- [Megatron-LM PR #8854](https://github.com/NVIDIA/Megatron-LM/pull/8854) (FETCHED)
- [fla utils/index.py](https://github.com/fla-org/flash-linear-attention/blob/main/fla/ops/utils/index.py) (CODE-READ)
- [fla common/chunk_o.py](https://github.com/fla-org/flash-linear-attention/blob/main/fla/ops/common/chunk_o.py) (CODE-READ)
- [Sparse State Expansion, arXiv 2507.16577](https://arxiv.org/abs/2507.16577) (abstract FETCHED; the masking vs varlen claim is SEARCH)
- [Dispatch-Aware Ragged Attention, arXiv 2604.15408](https://arxiv.org/abs/2604.15408) (abstract FETCHED)
- vLLM `docs.vllm.ai` mamba2_attn / ssd_combined pages (SEARCH; CODE-READ in LIT-I1-I2)

D8:
- [Barron et al., arXiv 2610.31642](https://arxiv.org/abs/2610.31642) (FETCHED)
- [Liger fused_linear_kl_div.py](https://github.com/linkedin/Liger-Kernel/blob/main/src/liger_kernel/ops/fused_linear_kl_div.py) (CODE-READ)
- [Liger PR #1423](https://github.com/linkedin/Liger-Kernel/pull/1423) (FETCHED)
- [Liger PR #1555](https://github.com/linkedin/Liger-Kernel/pull/1555) (FETCHED)
- Liger `fused_linear_jsd.py`, `cross_entropy.py`, `chunked_loss/fused_linear_distillation.py` (CODE-READ)
- [verl OPD docs](https://verl.readthedocs.io/en/latest/algo/opd.html) (FETCHED)
- [verl tail_kl.py](https://github.com/verl-project/verl/blob/main/verl/trainer/distillation/tail_kl.py) (CODE-READ)
- [TA-OPD, arXiv 2608.14728](https://arxiv.org/abs/2608.14728) (FETCHED)
- [LFM2 report, arXiv 2511.23404](https://arxiv.org/abs/2511.23404) (FETCHED)
- [Ryskulov et al., arXiv 2608.03796](https://arxiv.org/abs/2608.03796) (FETCHED)
- [Dasgupta et al., arXiv 2602.20816](https://arxiv.org/abs/2602.20816) (FETCHED abstract)
- [Khanbayov & Kurban, arXiv 2610.15589](https://arxiv.org/abs/2610.15589) (FETCHED abstract)
- [Shen et al., arXiv 2607.07050](https://arxiv.org/abs/2607.07050) (FETCHED abstract)
- [DisaggKD, arXiv 2610.17644](https://arxiv.org/abs/2610.17644) (FETCHED excerpts)
- [arXiv 2605.16826](https://arxiv.org/abs/2605.16826) (FETCHED excerpt)
- [Gemma 3 report, arXiv 2503.19786](https://arxiv.org/abs/2503.19786) (FETCHED excerpt)
- [Marin PR #10682](https://github.com/marin-community/marin/pull/10682) (FETCHED)
- [Apple ml-cross-entropy](https://github.com/apple-aiml-research/ml-cross-entropy) (CODE-READ)
- [whitecircle/halo issue #95](https://github.com/whitecircle/halo/issues/95) (SEARCH: log1mexp tail bin proposal)
- RECALLED: Schulman's k3 KL estimator (blog "Approximating KL Divergence", 2020): Σ_c Q_c φ(t_c) is its exact expectation over the K+1 cells.

## 8. Local copies and scripts

- `scratch/coord1/lit-w3/dl/{mamba,fla,liger,verl,cce}/`: source files read
- `scratch/coord1/lit-w3/dl/{arxiv,ptblog,megatron,gh}/`: html/txt/json of the papers, blog, PRs and issues
- `scratch/coord1/lit-w3/chk/a9_bytes.py`: retained-byte table (§2.7)
- `scratch/coord1/lit-w3/chk/a11_layouts.py`: layout work/program/state model (§3.5), seed 0
- `scratch/coord1/lit-w3/chk/d8_forms.py`: bucket-KL forms A/B/C in fp32 emulation (§4.5), seed 0, < 10 s
