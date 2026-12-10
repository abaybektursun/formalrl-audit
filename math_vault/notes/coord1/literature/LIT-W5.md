# LIT-W5: literature check for coord1 wave 5 (A4 complex-diagonal and gated-delta chunk scans, I4 D=512 attention, I5 fused varlen gather/scatter)

Scout: `lit-w5` (coord1). Fetch date for every FETCHED or CODE-READ item: 2026-12-03. Scope: material that supports,
refutes or sharpens `notes/coord1/BRIEF_W5.md`. Items already in LIT-I1-I2 (FlashMLA seesaw, FA3/FA4 hdim tables, HF
per-layer unpad, FA varlen grids), LIT-W3 and LIT-W4 are cited, not repeated. No personal or project data was used in any
query. Local copies: `scratch/coord1/lit-w5/dl/`. Own checks: `scratch/coord1/lit-w5/chk/`.

## 0. Flags

| Flag | Meaning |
|---|---|
| FETCHED | I read the source text this session. Text in "double quotes" is verbatim. |
| CODE-READ | I read the source code. Revisions: fla `cb596f05` (2026-12-02, local clone from lit-w4), mamba `e9594ce1` (local clone), triton `af075062` (main), CUTLASS `main` (examples 36, 52), FA3 PR #2467 head `353b308f`. Not executed (no GPU here). |
| MEASURED-EXT | A number measured by the cited authors, copied from their text. |
| SEARCH | Seen only in a search-engine summary. Unverified. |
| RECALLED | From memory. Not verified this session. |
| OWN-PROVED / OWN-CHECKED / OWN-CONJECTURED | My own short argument / a numpy check with script, inputs and seed stated (a sanity check, not a theorem test) / untested. |

---

## 1. Summary (read this first)

**A4(b): gated delta rule, WY/UT chunk form**

1. **The adjoint of the triangular inverse needs no second solve and no T^T(.)T^T triple product.** fla's fused backward
   uses (CODE-READ `fla/ops/gated_delta_rule/chunk_bwd.py:167,210`)
   `dA = -strict_lower(Gamma o ((T^T dv_new) v_new^T))`, where v_new = U - W S_prev is the delta-corrected value, which
   the forward already writes.
   - Derivation (OWN-PROVED, §2.3): dT = dU X_u^T + dW X_w^T, together with dW = -dv_new S^T, collapses to the formula
     above.
   - OWN-CHECKED: matches central finite differences to 3.2e-10 (`chk/a4b_checks.py` (3)).
   - Cost: one C×C×d_v GEMM for T^T dv and one for dv_b v_new^T. It is the same identity as `Abar = -strict_lower(Y Dl^T)`
     in `impl/a4_gated_delta_chunk.py`, which is consistent.
2. **The inverse has bounded entries. This is a theorem, not just a test result** (OWN-PROVED §2.6, OWN-CHECKED).
   - Notation: X = (I + M)^{-1}, M = strict_lower(diag(beta) (Gamma o K K^T)).
   - Closed form: X_ji = -beta_j Gamma_ji k_j^T [prod_{m=j-1..i+1} (I - beta_m k_m k_m^T)] k_i for j > i. For KDA, the
     diagonal decays are interleaved in the product.
   - Bound: |X_ji| <= beta_j ||k_j|| ||k_i|| prod_m ||I - beta_m k_m k_m^T||. With unit keys, beta in [0,2] and decays
     <= 1 this gives **|X_ji| <= beta_j <= 2 for every C**.
   - The bound is attained: 300 adversarial trials at C = 64 give max |X_ji| = 2.000000.
   - Unnormalised keys grow like |1 - beta||k||^2|^(C-2). Examples: 1.2e4 at ||k||^2 = 2.15 (exactly fla's `bidiag 1.15`
     test) and 1.4e19 at beta = 2, ||k||^2 = 1.5.
   - Consequences:
     - The growth question in the brief reduces to "are keys L2-normalised". DeltaNet, GDN, KDA and DeltaProduct all
       require it (FETCHED quotes, §2.5).
     - A binary32 forward substitution is accurate to 2.7e-7 median and 2.3e-6 max (relative, in W).
     - fla's tf32x3/bf16x3/ieee solve modes therefore matter only for fp32 inputs.
3. **The remaining (1,8,7) hazard is how T is stored, not how it is solved.** fla stores the 64×64 T in `k.dtype` (bf16;
   `chunk_fwd.py:497`) and uses it as a bf16 GEMM operand. OWN-CHECKED at the end-to-end level (`chk/a4b_output_err.py`,
   `chk/a4b_parallel_keys.py`):
   - For random keys, rounding T once costs nothing beyond the operand-rounding floor: 3.8e-3 with T in one slice vs
     3.8e-3 with two slices.
   - For **near-parallel keys with beta in (1, 2)** (beta = 2 itself is exact) the error rises by up to 10x:
     - 1-slice T: 5.7e-2;
     - 2-slice T: 6.0e-3.
   - This supports `mm2` in `impl/a4_gated_delta_chunk.py`. It is also a concrete weakness of fla under
     `allow_neg_eigval=True`.
4. **How fla computes T** (CODE-READ `chunk_fwd.py`, `utils/solve_tril.py`):
   - Hierarchical, C = 64 in 16×16 blocks.
   - Each 16×16 diagonal inverse uses recursive block doubling, `M_{k+1} = M_k + (M_k N_k) M_k` (3 dot levels at
     `tf32x3`). It falls back to fp32 forward substitution when TF32 or Triton ≥ 3.6 is unavailable.
   - Merges `Ai10 = -Ai11 A10 Ai00`, then the 64-wide merge `Ai20 = -Ai23 A20 Ai01`, at `bf16x3`.
   - Fused with the W/U GEMMs so the inverse never round-trips HBM in fp32.
   - Retained per token and head: T (C·2 B = 128 B at C = 64), plus q, k, v, g, beta. W, U and the states are
     recomputed in the backward.
5. **Decay inside the solve.**
   - GDN (scalar decay): exp2(g_i - g_j) masked onto KK^T after the GEMM. g is a **chunk-local** cumsum (reset every
     chunk), so its magnitude never grows with T.
   - KDA (per-channel decay) cannot factor the decay out of the GEMM. fla offers two paths:
     - an fp32 CUDA-core token-parallel path;
     - `safe_gate` (CODE-READ `kda/chunk.py:290-299`, `chunk_bwd_intra.py:385,476`): the gate is clamped to
       [lower_bound, 0), "Recommended value: -5". The anchor is g_ref = g_first - 0.5(BC-1)|lb|/ln2, so every exp2
       argument lies within ±0.5·15·5/ln2 = ±54.1. That makes the M = 16 tensor-core path safe in bf16.
   - Exact rule (OWN-PROVED): 0.5(BC-1)|lb|/ln2 < 127 means |lb| < 11.7 at BC = 16 and |lb| < 5.7 at BC = 32.
6. **fla's dg is the differenced (row-sum minus column-sum) form**, and the code says so: "tf32 rounding breaks QK/KK
   cancellation in dg under strong fp32 decay" (`chunk_bwd.py:303`). KDA: "TF32 rounding makes safe-gate gradient error
   grow with context length; bf16x3 reduces it" (`chunk_bwd_intra.py:20`). LIT-A1's rectangle form (THM-A1) is the
   cancellation-free replacement. **This is a cheap precision win that should carry over to A4(b).**

**A4(a): complex-diagonal recurrences via the RoPE trick**

7. **Mamba-3 ships exactly the planned route.** Its paper calls the transition a "scalar decayed block-diagonal matrix of
   2×2 data-dependent rotation matrices (e^{Δ_t A_t} R_t)" (FETCHED, Prop. 2/3). Code details (CODE-READ):
   - θ = π·tanh(raw), so the per-unit-dt rate is in (-π, π).
   - The angle is shared across heads but scaled by the per-head dt.
   - Default `rope_fraction = 0.5`: only half of the state pairs rotate.
   - Angle accumulation: fp32 `tl.cumsum` per 64-chunk plus a carried state, then
     `x - TWO_PI*floor(x/TWO_PI)` per position and per chunk state (`angle_dt.py:94-117`).
   - cos/sin use `cos.approx.f32` / `sin.approx.f32`.
   - Backward: the rotation adjoint gives dΦ, then a reverse cumsum computed as `chunk_sum - fwd_cumsum + x`
     (`angle_dt.py:312`, cancellation-prone).
   - Rotated Q/K are written to an HBM scratch buffer and reloaded, "an artifact of Triton's lack of programmatic access
     to shared memory".
   - Prefill cost vs Mamba-2: 16.22 vs 16.22 at 16K and 4.01 vs 4.02 at 4K (Table 7, MEASURED-EXT). **The rotation is
     free in time.**
8. **Mamba-3's angle reduction drifts linearly.** OWN-CHECKED, `chk/a4a_angle.py`.
   - Cause: TWO_PI rounds to fp32, which is 1.748e-7 rad too large, so each wrap adds a deterministic error. The drift is
     ≈ (Φ_total/2π)·1.75e-7.
   - Measured at T = 32768: 3.7e-5 rad for dt ~ U[1e-3, 0.1]; 1.2e-3 rad at maximum rotation rate.
   - Unreduced fp32 accumulation is far worse: up to 0.61 rad.
   - Two exact fixes are 6–13× better (≤ 1.5e-4 rad at maximum rate, 7e-6 for typical dt):
     - Cody–Waite two-constant 2π;
     - angles in **turns**, where `x - floor(x)` is exact. Hardware sin is MUFU.SIN, which takes its argument in turns
       after an `FMUL.RZ` by 1/2π (FETCHED NVIDIA forum, njuffa).
   - With bf16 operands even Mamba-3's drift is below u8, but it matters for the binary32 engine and for fp32 oracles.
9. Grazzi et al. E.4 (FETCHED) already proposed carrying signs separately for log-space products ("products of signs
   are … addition modulo 2"). The rotation angle is the continuous version of that idea: log-space decays stay positive.
   **A per-pair decay** (LRU/S5-style complex diagonal with α varying per pair) keeps the RoPE trick but turns the real
   scan into a diagonal-decay (GLA/KDA-type) scan. It is not A8's scalar SSD.

**I4: D_QK = D_V = 512**

10. **The real target exists: Gemma 4 global layers.**
    - 31B: 32 q heads, 4 KV heads (G = 8), d = 512.
    - 26B-A4B: 8 q / 4 KV.
    - **K = V structure ("attention_k_eq_v")**: V = RMSNorm(k_proj), and K = w ⊙ V with RoPE on 128 of 512 dims. A
      640-value row [k_R | v_U | v_R], read through two strided views with a folded query q' = [q_R | q_U ⊙ w_U], is
      exact in real arithmetic. It moves **37.5 % fewer K/V bytes** with an unchanged kernel (FETCHED arXiv 2611.23035).
    - If the I4 target is Gemma-like, this composes with, and is larger than, the D_V split's byte saving.
11. **The shipping analogue shares S, not recomputes it.** FA3 PR #2467 (open; Gemma-4-31B, H200):
    - `kBlockM=64, kBlockN=32`, 2 stages, ~197 KB SMEM plus a 64×512 fp32 O in registers.
    - "WG1: computes QK^T → softmax → writes P to SMEM → computes half of P×V; WG0 (mma_pv): only computes P×V".
    - **≈ 480 TFLOPS causal prefill, ~4× the Triton kernel** (MEASURED-EXT).
    - FlashMLA (LIT-I1-I2) splits O the same way across two warpgroups.
    - The two-program split is the charter-budget substitute for this design.
12. **Q-streaming single program (FFPA "Split-D") beats the two-program split in the brief's own byte model.**
    (OWN-CHECKED arithmetic, `chk/i4_bytes.py`.)
    - Configuration: R = 64 rows, BN = 128, DS = 16, Q streamed with K/V in D-slices, O resident. Per-program SRAM is
      186.8 KiB.
    - Against I1 (R = 32):
      - Q-streaming: **0.625× the operand bytes at 1.00× FLOPs**;
      - SPLIT2: 0.75× bytes at **1.50×** FLOPs (184.8 KiB).
    - At BN = 64 Q-streaming ties SPLIT2 on bytes, still with no recompute.
    - FFPA results (MEASURED-EXT):
      - 1.4–1.5× end-to-end Gemma4-31B training throughput (8×H200; NeMo AutoModel PR #2436, "3× fwd / 6× bwd vs SDPA");
      - 1517/763 TFLOPS fwd/bwd at D = 512 on B200.
    - **Implement it as the comparator, or instead of SPLIT2.**
13. **Byte savings translate weakly into time, and the level of the memory hierarchy matters.**
    - Measured on FP8 D = 512 attention kernels (H100), elasticity of time to DRAM bytes: **0.16–0.24**, so removing a
      fraction f of the bytes removes ≈ 0.2f of the time (arXiv 2611.23035, MEASURED-EXT).
    - FA3's scheduler reserves "32 MB for K & V" of L2 and sections heads to fit it (CODE-READ `tile_scheduler.hpp:255`).
    - At D = 512 a KV head is 2 KiB·N, i.e. 32 MiB at N = 16384. Below that, re-reads are mostly L2 hits: **the split
      saves L2→SM traffic, not HBM bytes**, until N ≥ 16–32K.
    - The ">30 % HBM-byte" acceptance test should state which level it measures.
14. **The backward cannot be D_V-split** (OWN-PROVED). dP = dO V^T contracts over all of D_V. Every dS, and hence dQ and
    dK, needs both halves. Practice:
    - FA3 PR #2467 is forward-only.
    - DualKV's d = 512 backward uses B_M = 64, B_N = 32, 8 warps, "holds V in registers, and single-buffers the KV
      pipeline".
    - flex_attention needed BLOCK_M = BLOCK_N = 16 to fit on H100 (FETCHED issue comment).
    - This matches the existing I4 plan of reusing I1's backward.

**I5: fused varlen gather/scatter**

15. **Gather-on-load is cheap; scatter-in-epilogue is not**, when the scatter goes through synchronous per-row stores.
    SonicMoE (ICLR 2026; MEASURED-EXT; table below). SonicMoE therefore uses a contiguous TMA store plus a separate
    gather-and-sum kernel, which gives 20 % higher TFLOPS than fused scatter + sum.

    | Fused operation | H100 | B300 |
    |---|---|---|
    | Gather on M | −6.3 % TFLOPS (cp.async) | −3.4 % |
    | Gather on K (dW) | −8.5 % | −0.1 % |
    | Scatter in epilogue | "~20 %" TFLOPS loss: "requires a synchronous SMEM-to-GMEM store instruction on Hopper" | not given |

16. **Varlen unpad is not an arbitrary gather.** Rows of a sequence are contiguous in both layouts.
    - A packed tile that does not straddle a segment is **one TMA box** with base row `idx[r0]`, for both the load and
      the store (OWN-PROVED from the index formula already in `impl/i5_fused_varlen_io.py`).
    - Straddling tiles need per-row gather/scatter. Options:
      - cp.async (CUTLASS ex. 52 "KernelCpAsyncWarpSpecialized": TMA "cannot be used by the fused kernel due to hardware
        constraints");
      - Blackwell TMA `gather4`/`scatter4` (Triton `async_gather`/`async_scatter`; `triton_kernels` maps −1 → INT_MAX so
        TMA drops masked rows).
    - Straddle fraction (OWN-CHECKED, `chk/i5_tiles.py`, BM = 128):
      - 48 % of tiles at median length 100;
      - 26 % at 300;
      - 6.3 % at 1000;
      - 0.9 % at 4000.
    - **Use a tile-uniform branch: TMA for pure tiles, per-row for straddlers.** This keeps the scatter asynchronous for
      long-sequence batches.
17. **The unpad scatter is injective**, so the dX scatter needs no atomics, unlike MoE top-K. Pad rows need explicit
    zeros only if a consumer reads them. The realistic baseline still unpads per layer: NeMo AutoModel's FFPA path
    "reus[es] transformers' `_upad_input` / `_pad_input`" (FETCHED), and HF does the same (LIT-I1-I2 §3.1). Against
    collator-level packing the saving is 0.

---

## 2. A4(b) findings: gated delta rule / KDA / DeltaNet chunk form

### 2.1 fla forward pipeline (CODE-READ `fla/ops/gated_delta_rule/{chunk.py,chunk_fwd.py,wy_fast.py}`, `fla/ops/common/chunk_delta_h.py`)

- `chunk_gated_delta_rule_fwd`:
  1. `chunk_gate_cumsum_fwd` computes the **chunk-local** cumsum of the log2 gate (`scale=RCP_LN2`).
  2. `chunk_gated_delta_rule_fwd_intra` returns w, u and A, with A = (I+M)^{-1} stored as [B, T, HV, BT].
  3. `chunk_gated_delta_rule_fwd_h` returns the chunk states h and v_new.
  4. `chunk_fwd_o`.
- Chunk sizes: `chunk_size ∈ {16, 32, 64}`, default 64. The intra kernels use BC = 16 sub-blocks.
- w and u: `w = A·(k ∘ beta ∘ exp2(g))` (`chunk_fwd.py:321,391,414`) and `u = A·(v ∘ beta)`. Both use bf16 operands with
  fp32 accumulation, and `allow_tf32=False` for u.
- State kernel `..._fwd_kernel_h_blockdim64`:
  - Grid is (V/BV)·N·HV. Each program runs sequentially over the chunks of one sequence.
  - fp32 state is held as up to four 64×BV blocks (K ≤ 256), i.e. 64 KiB at K = 256, BV = 64 (`chunk_delta_h.py:106`).
  - Per chunk: `v_new = v - w·h`, with h cast to bf16 for the dot. Then v_new is scaled by exp2(g_last - g) and cast to
    bf16. Then `h = h·exp2(g_last) + k^T v_new`.
  - Per-chunk states are stored in `k.dtype` (`:683`); the final state is stored in fp32.
- Retained for the backward (`chunk.py:333`): q, q_rstd, k, k_rstd, v, g, beta_raw, beta, A, initial_state and gate
  parameters. w, h and v_new are saved only with `disable_recompute=True`; otherwise the backward recomputes them.
- Layer defaults (`fla/layers/gated_deltanet.py:94-95,229`):
  - `head_dim=256`, `expand_v=2`, so d_k = 256 and d_v = 512.
  - Inference uses `fused_recurrent` when `q_len <= 64 and not self.training`. This is fla's own zero-regression guard,
    for inference only.
  - Kimi Linear uses d_k = d_v = 128 (FETCHED).
- FLOP model (Kimi Linear, FETCHED §6.3): "FLOPs_KDA(T; C, d_h) = 6 T d_h^2 + 3 T C d_h + T C^2" per head, C = 64.
  - At d_h = 128 this is 127 kFLOP per token per head.
  - KDA vs general DPLR: "nearly 2× the speed of DPLR for sequence lengths up to 64k". It removes "two secondary chunking
    steps" and "roughly three matrix multiplications".

### 2.2 How T = (I + M)^{-1} is computed and at what precision (CODE-READ `chunk_fwd.py:34-49,160-215,360-375`, `utils/solve_tril.py:35-130`)

- Precision selection (module level):
  - If `FLA_TRIL_PRECISION` is set, use it, with unsupported modes falling back to `ieee`.
  - Otherwise, if Triton ≥ 3.6, TF32 is available and the device is not an NPU: `SOLVE_TRIL_DIAG_PRECISION='tf32x3'` and
    `SOLVE_TRIL_DOT_PRECISION='bf16x3'`.
  - Otherwise: ieee diagonal blocks and tf32 dots.
  - `USE_RECURSIVE_DOUBLING = (diag precision != 'ieee')`.
- 16×16 diagonal block, recursive doubling. Docstring: "Double the exact block-diagonal inverse across levels:
  M_1 = I + N_0; M_{k+1} = M_k + (M_k @ N_k) @ M_k … so every intermediate M_k stays bounded as the exact 2^k×2^k
  block-diagonal inverse". The fallback is a forward-substitution sweep on 16 rows (`forward_substitution_16x16`).
- 32 and 64 merges (block Schur): `b_A10 = dot(b_A10, b_Ai00)`, then `b_Ai10 = -dot(b_Ai11, b_A10)` (`:195,202`). Then
  `b_A20 = dot(b_Ai23, b_A20)` and `b_Ai20 = -dot(b_A20, b_Ai01)` (`:373-374`). The 64-wide merge is fused with the w/u
  GEMMs ("avoids re-reading A from HBM").
- Storage:
  - `A = torch.empty(B, T, HV, BT, dtype=k.dtype)`: **bf16 in training**.
  - `Ai` (the 2·BC diagonal inverses) is fp32 (`:497-498`).
  - The w/u GEMMs use `b_A01 = b_Ai01.to(k.dtype)`, i.e. T rounded to (1,8,7).
- Stress tests (`tests/ops/test_solve_tril.py:120-160`, tolerance 1e-4 vs fp64 inverse):
  - `rank1_beta2`: A = 2·tril(ones, -1), i.e. identical keys at beta = 2.
  - `lowrank_beta2`: rank-4 normalised keys, beta = 2.
  - `bidiag`: subdiagonal 1.15, which grows as 1.15^63 ≈ 6.7e3.
  - The varlen test comments: "otherwise inverse's condition number might be too large to measure the error"
    (normalised keys, sigmoid beta).

### 2.3 Backward through T (CODE-READ `chunk_bwd.py:150-330`; OWN-PROVED identity)

Kernel `chunk_gated_delta_rule_bwd_kernel_wy_dqkg_fused`:
- `b_A` = T^T masked. Then `b_dvb = T^T dv`, `dv2 = dvb ∘ beta`, `db += rowsum(dvb ∘ v)`.
- `b_dA = dvb · v_new^T` (`:167`, accumulated over V-blocks at `:194`). Then
  `b_dA = where(strict_lower, -b_dA * exp2(g_i - g_j), 0).to(k.dtype)` (`:210`).
- dk, dq, db and dg follow from `b_dA`, `b_ds = do·v_new^T` and the state terms.

Identity (OWN-PROVED). Notation: X = (I+M)^{-1}, U = X·X_u, W = X·X_w, v_new = U - W·S. The only use of W is through
v_new, so dW = -dv_new S^T. Then:
- dX = dU X_u^T + dW X_w^T;
- dM = -X^T dX X^T = -(X^T dU) U^T - (X^T dW) W^T = -(X^T dv)(U - W S)^T = **-(X^T dv) v_new^T**, restricted to the
  strict lower triangle;
- the Gamma, beta and K dependence then enter through M's definition.

OWN-CHECKED (`chk/a4b_checks.py` (3); C = 16, unit keys, beta ∈ [0,2], gated, carry-in state): relative error 3.18e-10
against central finite differences in fp64.
Design consequence: the backward needs only T (stored) and v_new (stored or recomputed). No T^T X T^T product and no
second triangular solve.

### 2.4 Decay gating inside the solve: GDN vs KDA

- GDN (scalar): the decay is applied elementwise after the KK^T GEMM, `b_A *= exp2(g_i - g_j)` on the strict lower
  triangle (`chunk_fwd.py:165`). The arguments are ≤ 0 because g is a chunk-local cumsum of non-positive gates.
- KDA (per-channel, CODE-READ `kda/chunk_fwd_intra.py`, `kda/chunk.py`, `kda/gate.py`):
  - Token-parallel fp32 path (`chunk_kda_fwd_kernel_intra_token_parallel`): per (token, sub-chunk column),
    `sum(k_i * k_j * exp2(g_i - g_j))` on CUDA cores.
  - `safe_gate=True`:
    - The gate is `lower_bound * sigmoid(exp(A_log)*(g + dt_bias))` ∈ [lb, 0). Docs: "Whether to enable M=16 TensorCore
      acceleration for bounded gates … Recommended value: -5 (i.e., per-step decay exp(-5) ≈ 0.0067)".
    - The 16×16 diagonal sub-blocks use `b_gm = g - (g_first - 0.5*(BC-1)*GATE_SHIFT)` with
      `GATE_SHIFT = -lower_bound/ln2`. Then `q·exp2(b_gm)` and `k·exp2(-b_gm)` feed one tensor-core dot.
    - The backward uses the same anchor: "match the forward anchor so shared query/key diagonal gate factors cancel"
      (`chunk_bwd_intra.py:384-385`).
  - Kimi Linear paper (FETCHED): "the reciprocal of the cumulative decay term 1/Γ in chunkwise form (Eq. 9) can introduce
    numerical instability. While we can resolve this issue by secondary chunking [GLA] it incurs additional computation".
- `impl/a4_gated_delta_chunk.py` (coordinator) uses a different anchor. Columns before the 16-row block go through one GEMM
  with reference G_{i0-1}, so both exponents are ≤ 0, and the diagonal block is elementwise. This is overflow-free with
  no bounded-gate assumption. **It is a stronger guarantee than fla's safe_gate** (OWN remark): fla needs lb ≥ -11.7 at
  BC = 16.

### 2.5 Stability literature: normalisation and beta ∈ [0, 2]

- DeltaNet (Yang et al., NeurIPS 2024, arXiv 2406.06484, FETCHED):
  - Keys are L2-normalised after SiLU. "For stability, it is crucial to ensure that the norm of each eigenvalue of the
    transition matrices does not exceed one. The eigenvalues of I - β_t k_t k_t^T are 1 with multiplicity d-1 and
    1 - β_t ||k_t||_2 [sic] with multiplicity 1."
  - UT form: T = (I + tril(diag(β) K K^T, -1))^{-1} diag(β), W = T K, U = T V. "The inverse of lower triangular matrices
    could be solved efficiently using forward substitution."
- Kimi Linear (arXiv 2510.26692, FETCHED): "q and k representations are further normalized using L2Norm to ensure
  eigenvalues stability"; β = Sigmoid(·) ∈ [0, 1]; d_k = d_v = 128.
- DeltaProduct (Siems et al., arXiv 2502.10297, FETCHED): H_j = I - β_j k_j k_j^T with unit k and β_j ∈ [0, 2]. "all
  eigenvalues λ satisfy |λ| ≤ 1". Identical directions collapse: "∏ (I - β_j k k^T) = I - β* k k^T". "(Gated)
  DeltaProduct has a stable recurrence since the spectral norm of every state-transition matrix is always ≤ 1."
- Grazzi et al. (ICLR 2025, arXiv 2411.12537, FETCHED): β ∈ [0, 2] gives eigenvalues in [-1, 1] and solves parity
  (DeltaNet [-1,1] parity 1.000 vs 0.017). E.4 notes the log-space incompatibility (§3.4 below).
- fla exposes this as `allow_neg_eigval` (`fused_beta_sigmoid(beta_raw, scale=2.0 if allow_neg_eigval else 1.0)`, `chunk.py:299`).

### 2.6 OWN-PROVED entry bound and OWN-CHECKED confirmations (`chk/a4b_checks.py`, seed 20261203, fp64)

- **Closed form.** Write X = (I+M)^{-1}, M_jl = β_j Γ_jl k_j·k_l for j > l. Then X_ji = δ_ji - Σ_l M_jl X_li, and by
  induction on j - i:
  - GDN: X_ji = -β_j Γ_ji k_j^T (I - β_{j-1}k_{j-1}k_{j-1}^T) ⋯ (I - β_{i+1}k_{i+1}k_{i+1}^T) k_i.
  - KDA (diagonal per-step decays a_m): X_ji = -β_j k_j^T diag(a_j)(I - β_{j-1}k k^T)diag(a_{j-1}) ⋯ diag(a_{i+1}) k_i.
  - Checked against np.linalg.solve: max |diff| 1.9e-16 (GDN) and 1.0e-16 (KDA).
- **Bound.** For unit keys, β ∈ [0, 2] and decays in (0, 1], every factor is a contraction, so
  |X_ji| ≤ β_j ≤ 2 and |T_ji| = |X_ji| β_i ≤ 4, for **any chunk size**.
  - Adversarial set: random, AR(1)-correlated, ±near-identical, rank ≤ 2 keys; d ∈ {1, 2, 4, 16, 128}; β ∈ {2, 1.999,
    1, 0.5} or uniform [0, 2]; 300 trials at C = 64.
  - Result: max |X_ji| = 2.000000 and max |X_ji|/β_j = 1.000000, so the bound is tight.
- **Unnormalised keys** grow like |1 - β||k||^2|^(C-2) (aligned keys, C = 64):

  | ||k||^2 | β | max \|X\| |
  |---|---|---|
  | 1.5 | 1 | 1.5 |
  | 2.15 | 1 | 1.25e4 |
  | 1.5 | 2 | 1.38e19 |

- **Solve accuracy.** A binary32 forward substitution of X (row recurrence, fp32 accumulate), C = 64, d_k = 128, gives a
  relative L2 error in W = X(βK) of median 2.7e-7, max 2.3e-6 (40 trials, random and near-collinear keys).

### 2.7 OWN-CHECKED: what (1,8,7) storage of T costs end to end

Engine model: `matmul_1_8_7_acc32` for every GEMM; T computed in fp32 and then used either as one (1,8,7) slice (fla) or
as a 2-slice hi+lo (`impl/a4_gated_delta_chunk.mm2`). Single chunk, C = 64, d = 128, carry-in state, unit keys. The
quantity is the relative L2 error of O against fp64.

| keys | β | T as 1 slice | T as 2 slices | script |
|---|---|---|---|---|
| random | U[0,2] | 3.8e-3 (max 3.9e-3) | 3.8e-3 | `a4b_output_err.py` (seed 7) |
| base + 0.05 noise | U[0,2] | 9.5e-3 (max 1.2e-2) | 8.9e-3 (max 1.0e-2) | same |
| ±base + 1e-2 noise | 1.99 | 2.1e-2 | 7.8e-3 | `a4b_parallel_keys.py` (seed 5) |
| ±base + 1e-3 noise | 1.99 | 3.0e-2 | 9.4e-3 | same |
| ±base exact | 1.99 | **5.7e-2** | 6.0e-3 | same |
| ±base exact | 2.00 | 7.3e-3 | 7.3e-3 (T entries ±2 exact) | same |
| any | 1.00 | 2.4–3.0e-3 | same | same |

- Reading: the operand-rounding floor (q, k, v, W, v_new to bf16) is ≈ 2.5–4e-3. Single-slice T only matters for
  near-parallel keys at non-representable β ∈ (1, 2). There it is ≈ 10× the floor, consistent with the hunter's report
  cited in `impl/a4_gated_delta_chunk.py`.

### 2.8 Testable claims for A4(b)

| # | Claim | Expected effect | Basis |
|---|---|---|---|
| B1 | |X_ji| ≤ β_j ≤ 2 for unit keys, β ∈ [0,2], any decays ≤ 1 (GDN and KDA), any C | exact; hypothesis property test | OWN-PROVED + checked |
| B2 | dM = -strict_lower((X^T dv_new) v_new^T) is the complete T-adjoint | ≤ 1e-11 vs fp64 per-step oracle | fla CODE-READ + OWN-CHECKED FD |
| B3 | 2-slice T: error ≤ 1.5× the operand floor in all cases; 1-slice T: up to 10× for near-parallel keys at β ∈ (1,2) | 5.7e-2 → 6e-3 | OWN-CHECKED |
| B4 | binary32 forward substitution vs tf32x3/bf16x3 recursive doubling: indistinguishable after (1,8,7) rounding of T | < 1e-5 relative in W | B1 + OWN-CHECKED 2.7e-7 |
| B5 | Rectangle-form dg (THM-A1) vs fla differenced dg: ≥ 10× lower dg error under strong decay (g_C − g_0 ≤ −20) | fla comment admits the cancellation | CODE-READ + LIT-A1 |
| B6 | Retained bytes per token-head = C·2 (T) + inputs; W, U, h recomputed | T = 0.5× the key bytes at d_k = 128, C = 64 | CODE-READ |

---

## 3. A4(a) findings: complex/oscillatory recurrences

### 3.1 Mamba-3 (Lahoti et al., ICLR 2026, arXiv 2603.15569; FETCHED paper; CODE-READ `mamba_ssm/modules/mamba3.py`, `ops/triton/mamba3/{angle_dt,mamba3_siso_fwd,mamba3_siso_bwd,mamba3_siso_combined,utils}.py`)

- Prop. 2: a complex SSM "Diag(A(t) + iθ(t))" under exponential-Euler is equivalent to the real SSM
  h_t = e^{Δ_t A_t} R_t h_{t-1} + Δ_t B_t x_t, with R_t = Block({R(Δ_t θ_t[i])}).
  - "its transition matrix is a scalar decayed block-diagonal matrix of 2×2 data-dependent rotation matrices"; A_t is a
    real scalar per head.
  - Prop. 3: this equals a scalar SSM with "data-dependent rotary embedding applied on the B, C components", with
    rotations "aggregated across time-steps", which they call the "RoPE trick".
  - Prop. 4 extends it to the exponential-trapezoidal rule.
- Code facts:
  - `angle_dt.py:94`: `angle_vals = tanh_approx(angle_vals) * PI`, i.e. θ ∈ (-π, π) per unit dt.
  - `:104-117`: fp32 `tl.cumsum` per CHUNK_SIZE = 64 block, plus a carried state. Then
    `out_vals = out_vals - TWO_PI * tl.floor(out_vals / TWO_PI)`, and the same for the state after every chunk.
  - `mamba3.py:53,202`: `rope_fraction=0.5` (only d_state/4 angles per head). Angles are shared across heads
    (`expand(-1,-1,nheads,-1)`) and multiplied by per-head dt.
  - `mamba3_siso_fwd.py:327-349`: `cos_approx`/`sin_approx` are PTX `cos.approx.f32`/`sin.approx.f32`. Rotation:
    `ko0 = k0*cos - k1*sin; ko1 = k0*sin + k1*cos`, the same for q, then cast back to the input dtype (one bf16 rounding
    of the rotated B/C).
  - Kernel structure: grid `(nheads, batch)` (`:630`), a single program running sequentially over all chunks. Phase 1
    rotates and stores Q/K to HBM scratch; phase 2 reloads them via TMA. "Design choice to store: Q_store, K_store,
    QK_store, is primarily an artifact of Triton's lack of programmatic access to shared memory … to prevent register
    spilling" (`:527`).
  - Backward (`mamba3_siso_bwd.py:1042-1051`):
    `dtheta_q = dQ_in_r0*(-Q_r0*sin - Q_r1*cos) + dQ_in_r1*(Q_r0*cos - Q_r1*sin)`, plus the same for K, summed. This is
    the rotation adjoint <dX, J R X>.
  - `angle_dt_bwd`: reverse cumsum per chunk as `rev_cumsum = chunk_sum - fwd_cumsum + grad_out` (`:312`); no mod in the
    backward; `grad_angle = grad·dt·π·sech²(raw)` (`:326`).
- Overhead (Table 7, MEASURED-EXT, H100, batch 128, prefill): Mamba-2 vs Mamba-3 SISO is 4.02 vs 4.01 at 4096 tokens and
  16.22 vs 16.22 at 16384. MIMO R = 4: 19.44 at 16384.

### 3.2 Hardware sin/cos (FETCHED NVIDIA forum thread "__sin2pi intrinsic", 2025-10)

- njuffa: "For compute capability >= 7.0 it maps to an FMUL.RZ with 1/(2*PI) followed by MUFU.SIN". dbergh: "MUFU.SIN
  which apparently takes its argument in cycles".
- So the hardware works in turns. Reducing angles in turns (x − floor(x), exact in binary32 for |x| < 2^23) matches it.
- RECALLED (CUDA guide): `__sinf` max absolute error 2^-21.41 for x in [-π, π], "larger otherwise". Mamba-3 reduces to
  [0, 2π), so half of the arguments lie outside the documented range (OWN remark). Reducing to [-π, π) (turns in
  [-0.5, 0.5)) stays inside it.

### 3.3 OWN-CHECKED angle accumulation in binary32 (`chk/a4a_angle.py`, seed 11)

Errors are wrapped |Φ̂ − Φ| in radians, against an fp64 cumsum of the same fp32 increments; maximum over t. θ = π tanh(r),
r ~ N(1, 2²).

| T | dt regime | Φ_total (rad) | naive fp32 | Mamba-3 (fp32 2π) | Cody–Waite 2π | turns |
|---|---|---|---|---|---|---|
| 4096 | U[1e-3, 0.1] | 2.3e2 | 3.4e-4 | 5.2e-6 | 5.0e-6 | 4.1e-6 |
| 4096 | logU[1e-3, 1] | 6.7e2 | 1.2e-3 | 1.1e-5 | 8.3e-6 | 7.8e-6 |
| 4096 | dt = 1 | 4.6e3 | 6.7e-3 | 1.8e-4 | 5.4e-5 | 4.0e-5 |
| 32768 | U[1e-3, 0.1] | 1.9e3 | 4.7e-3 | 3.7e-5 | 6.9e-6 | 7.3e-6 |
| 32768 | logU[1e-3, 1] | 5.3e3 | 2.0e-2 | 1.1e-4 | 1.8e-5 | 1.4e-5 |
| 32768 | dt = 1 | 3.6e4 | **6.1e-1** | 1.2e-3 | 8.8e-5 | 1.5e-4 |

- fp32(2π) − 2π = +1.748e-7 rad. The Mamba-3 column follows (Φ_total/2π)·1.75e-7: predicted 1.0e-3 at Φ = 3.6e4,
  observed 1.2e-3.
- The angle error enters B̃ and C̃ as a relative perturbation of the same size. With bf16 operands (u8 = 3.9e-3) the
  Mamba-3 scheme is already below the rounding floor. For the binary32 engine and fp32 oracles, use turns or Cody–Waite.
- `impl/a4_complex_diag_scan.angles` accumulates in binary64 and then reduces, which is fine for the reference. The tiled
  binary32 path should use per-chunk carry plus turns.

### 3.4 Related designs

- Grazzi et al. E.4 (FETCHED): "some diagonal models such as Mamba2, GLA, and mLSTM take advantage of the fact that all
  values of the state-transition matrices are positive to compute their repeated products in log-space. Our change would
  not allow us to do this directly … it would be possible to do products in log space by converting each value … to the
  product of its absolute value and sign … products of signs are … addition modulo 2, i.e. parity". Mamba-3's angle
  cumsum is the continuous version: a real-negative eigenvalue is angle π.
- Per-pair decay (LRU/S5-style complex diagonals with α_j varying per pair). The rotation still factors out (it commutes
  within each pair). The remaining real recurrence then has a **diagonal** decay, so it needs the GLA/KDA chunk machinery
  (anchored exponent splitting), not A8's scalar SSD. OWN remark. Mamba-3 avoids this by tying the decay per head.
- SEARCH only: the unofficial `mamba3-ssm` PyPI package also exposes `rope_fraction` (default 0.5).

### 3.5 Testable claims for A4(a)

| # | Claim | Expected effect | Basis |
|---|---|---|---|
| C1 | Rotated-frame A8 scan == complex recurrence (scalar decay) | ≤ 1e-11 fp64 | Mamba-3 Prop. 2/3 |
| C2 | Mamba-3-style fp32-2π reduction drifts by (Φ_total/2π)·1.75e-7 rad; turns/Cody–Waite stay ≤ 2e-4 rad at T = 32768, max rate | 6–13× lower angle error | OWN-CHECKED |
| C3 | Reverse cumsum as `S − cumsum + x` has error ∝ u32·|chunk sum|; a true reverse scan has error ∝ u32·|suffix| | relative dθ error on tails | CODE-READ + OWN |
| C4 | Rotation costs ≈ 0 % prefill time (an elementwise prologue on B, C) | 4.01 vs 4.02 (Table 7) | MEASURED-EXT |
| C5 | rope_fraction = 0.5: half of the pairs need no rotation (skip their cos/sin and dθ) | −50 % rotation work | CODE-READ |

---

## 4. I4 findings: D_QK = D_V = 512

### 4.1 Who needs it: Gemma 4 (FETCHED arXiv 2611.23035 App. F; FA issue #2427; DualKV arXiv 2605.15422)

- Gemma 4 31B: "Hidden size 5,376; 60 layers (50 sliding-window layers with window 1,024, head size 256 and 16 KV heads;
  10 global layers with head size 512 and 4 KV heads); 32 query heads; RoPE on the global layers with p=0.25 and base
  10^6".
- 26B-A4B: global layers have 8 query heads and 4 KV heads, head_dim 512 (issue #2427).
- K = V: "they have no value projection. The value is the RMS-normalized key projection, and the key is that value
  multiplied by the key-norm weight, with rotary position encoding (RoPE) on 128 of the 512 dimensions". "The 26B-A4B and
  12B models use the same design".
- Compact row: r = [k_R (128) | v_U (384) | v_R (128)] ∈ R^640. The K view is the first 512 values with the folded query
  q' = [q_R | q_U ⊙ w_U]; the V view is the last 512 values in permuted order. "In real arithmetic the scores and the
  outputs equal those of the stock cache. In 16-bit arithmetic the method is not bit-exact."

### 4.2 Shipping and research kernels

- **FA3 PR #2467** (open, 2026-04-17; FETCHED body):
  - "symmetric head_dim=512 on SM90 … Forward only … Reuses the existing LargeHeadDimV two-warp-group path originally
    built for MLA".
  - Tile `kBlockM=64, kBlockN=32, kStages=2`. SMEM: Q 64 KB + K 64 KB (2 stages) + V 64 KB + P 4 KB ≈ 197 KB. O is
    64×512 fp32 in registers.
  - "WG1: Computes QK^T … → softmax → writes P to SMEM → computes half of P×V; WG0 (mma_pv): Only computes P×V … This
    avoids cross-WG softmax reduction".
  - H200 prefill (MEASURED-EXT): 369.7 TFLOPS at 1024², 478.7 at 4096², 477.6 at 8192², 463–465 at bs 8–16 × 4096,
    versus Triton 93–108. Decode reaches 4.4 TB/s at bs = 64.
  - Tri Dao in issue #2427: "hdim fwd for 512 isn't too hard on Hopper (we kinda have it in FA3, not hard to port to
    FA4). On Blackwell might be harder".
- **FFPA** (README FETCHED; tech report PDF not parsed):
  - "Split-D chunks the D axis, keeping SRAM fixed at B_r × 16 (with B_r = B_c) for Q, K and V, yielding constant SRAM
    complexity O(B_r×16)"; "A persist-D layout keeps Q resident in SRAM at O(D) (D=512 ⇒ 192KB > 99KB per-CTA limit on
    sm_8x/sm_120)".
  - Registers: "M8N1 … at D=512 this already reaches 256 regs/thread, over the 255 architectural limit and spilling …
    M4N2 … halves it".
  - Throughput: B200 D = 512 "1517 TFLOPS forward and 763 TFLOPS backward" (tcgen05 2-CTA); H200 CuTe-DSL "up to 535
    TFLOPS".
  - NeMo AutoModel PR #2436 (closed, FETCHED) "FFPA D=512 attention backend for Gemma4 (3× fwd / 6× bwd vs SDPA)". The
    README claims 1.4–1.5× end-to-end on 8×H200.
- **DualKV App. H** (FETCHED): FA2-based; forward B_M = B_N = 64, 4 warps; backward B_M = 64, B_N = 32, 8 warps, "holds V
  in registers, and single-buffers the KV pipeline".
- Workarounds seen in the FA issue (FETCHED):
  - flex_attention on H100 "fails due to Triton SRAM OOM" unless `BLOCK_M=16, BLOCK_N=16, num_stages=1`;
  - the SimpleTuner KohakuFA-CuTe kernels claim "4x or greater" over CUTLASS efficient attention at d = 512 (claim only).
- FlashMLA dense decode (d_v = 512, LIT-I1-I2 §2.1): O split into two 64×256 halves, one per warpgroup, sharing the row
  max via SMEM ("seesaw").

### 4.3 Bandwidth effects (MEASURED-EXT, arXiv 2611.23035 §5.4, App. D)

- "in three families of FP8 attention kernels for head size 512, the time elasticity to DRAM bytes was 0.16 to 0.24, so
  removing a fraction f of the bytes removed only about 0.2f of the time".
- A100: the compact row saved 2.7–9.7 % of read time for 37.5 % fewer bytes. A40 / RTX 4090: 28–37 %. These are
  exploratory runs and include decode.
- FA3 `tile_scheduler.hpp:226-261` (CODE-READ): "we have to make sure K & V still fit into L2 cache, so we perform
  scheduling on 'sections' of the head & batch dimension … `size_l2 = 32 * 1024 * 1024; // 32 MB for K & V`". The
  prepare kernel comments "50 MB" and uses 8 MB, "underestimate seems better in practice"
  (`flash_prepare_scheduler.cu:224-225`).

### 4.4 OWN-CHECKED byte/SRAM arithmetic (`chk/i4_bytes.py`)

Forward, per KV head, non-causal. Ratios to I1 hold for causal up to diagonal tiles. R is the number of stacked rows per
program. SRAM counts Q, O, K/V slices, S fp32, P bf16 and m/l.

| config | SRAM KiB | operand bytes / I1 | FLOPs / I1 |
|---|---|---|---|
| I1: R = 32, BN = 64, DS = 128, Q resident | 140.4 | 1.000 | 1.00 |
| SPLIT2: 2 programs × D_V/2, R = 64, Q resident | 184.8 | 0.750 | **1.50** |
| QSTREAM: 1 program, R = 64, BN = 64, DS = 64, Q streamed | 176.8 | 0.750 | 1.00 |
| QSTREAM: 1 program, R = 64, BN = 128, DS = 16, Q streamed | 186.8 | **0.625** | 1.00 |

- General formula: bytes per (stacked row × key) are (2·D + 2·D_V,prog)·S_prog/R for Q-resident designs. For Q streaming
  add 2·D/BN. QSTREAM's limit as BN → ∞ is 0.5.
- Gemma-4-31B global layer, causal forward, operand bytes streamed (GB):

  | N | I1 | SPLIT2 | QSTREAM-128 |
  |---|---|---|---|
  | 1024 | 1.07 | 0.81 | 0.67 |
  | 4096 | 17.2 | 12.9 | 10.7 |
  | 16384 | 275 | 206 | 172 |
  | 32768 | 1100 | 825 | 687 |

- KV bytes per head: 2 MiB at N = 1024, 32 MiB at N = 16384, 64 MiB at N = 32768. Below about 16K the streamed bytes are
  L2 hits (FA3's 32 MB section budget).
- With the Gemma K = V row, K + V per key row is 640 instead of 1024 values, which multiplies every K/V term by 0.625.
  This holds in every config.

### 4.5 Backward (OWN-PROVED)

- dP_ij = Σ_{d ≤ D_V} dO_id V_jd. dS = P ∘ (dP − Δ) needs the full contraction, and dQ = dS K, dK = dS^T Q need dS.
- A D_V split of the backward therefore either recomputes the full dP in both programs, which saves no reads, or splits
  by output: one program computes dV = P^T dO (with the S recompute), the other computes dS → dQ, dK.
- Δ = rowsum(dO ∘ O) is precomputed over the full D_V and is unaffected.

### 4.6 Testable claims for I4

| # | Claim | Expected effect | Basis |
|---|---|---|---|
| D1 | QSTREAM (R = 64, BN = 128, DS = 16) fits 192 KiB and moves 0.625× I1's operand bytes at 1.00× FLOPs; SPLIT2 moves 0.75× at 1.50× | −37.5 % vs −25 % bytes; −33 % FLOPs vs SPLIT2 | OWN-CHECKED arithmetic, FFPA design |
| D2 | SPLIT2 lse/o bitwise equal I1 (same S, same order) | exact | impl already asserts |
| D3 | Gemma K = V compact row: −37.5 % K/V bytes, exact in real arithmetic, not bit-exact in bf16 | composes with D1 | FETCHED |
| D4 | Time saving ≈ 0.2 × byte saving when the kernel is not purely bandwidth-bound | a −25 % byte cut gives ≈ −5 % time | MEASURED-EXT elasticity |
| D5 | HBM bytes, as opposed to L2→SM bytes, change only for N ≥ 16K per KV head (L2 = 32–50 MB) | the guard should key on N·(D_QK + D_V)·2·(heads in flight) > L2 | FA3 CODE-READ |

---

## 5. I5 findings: gather-on-load / scatter-in-epilogue GEMMs

### 5.1 Measured costs (SonicMoE, Guo, Mishra, Cheng, Stoica, Dao; arXiv 2512.14080 v2, ICLR 2026; FETCHED)

- Mechanism: "fetching the routed token indices for each expert and then … using these indices to gather activations via
  the cp.async instruction". "Fusing this gather reduces the IO cost by 2TKd bytes."
- On Blackwell 2-CTA, cp.async "can only signal completion within the same CTA", so "CTA 1 requires a dedicated relay
  warp".
- App. F.1, MEASURED-EXT:
  - Gather on M: the average relative TFLOPS difference with and without gather fusion is **6.3 % (H100)** and
    **3.4 % (B300)**. "Triton official example also implements gather fusion with TMA on Blackwell GPUs, but the
    difference … is 6.3 %".
  - Gather on K (dW): **8.5 % (H100)**, **−0.1 % (B300)**, "virtually does not induce any throughput degradation".
- Scatter: "SonicMoE does not fuse the scatter with HBM store where ScatterMoE and MoMoE both choose to fuse … the scatter
  fusion requires a synchronous SMEM-to-GMEM store instruction on Hopper GPUs … The synchronous GMEM store blocks the
  execution of MMA of next tile and largely degrades the TFLOPS (∼20%) in the case of heavy HBM store". "Although
  asynchronous st.async.release.global instruction is available on Blackwell GPUs, the repeated index fetching would
  still make scatter a less favorable option."
- App. F.3: GEMM plus a separate gather-with-sum gives "20% higher TFLOPS" than GEMM with fused scatter plus sum
  (H100, identical tiles).
- Comparison table: DeepGEMM's grouped GEMM "assumes the inputs are already contiguously packed and padded to multiples of
  128, which requires a separate kernel launch for gather and pad".

### 5.2 Hardware/API constraints (CODE-READ)

- **CUTLASS ex. 52** (`examples/52_hopper_gather_scatter_fusion/52_hopper_gather_scatter_fusion.cu:139-150,200-215`):
  - The mainloop is `KernelCpAsyncWarpSpecialized`.
  - The unfused baselines include "an optimized one that utilizes advanced features (such as TMA units) that cannot be
    used by the fused kernel due to hardware constraints".
  - "Gather/scatter operations are always performed along a strided dimension in order to preserve vectorized
    loads/stores".
- **CUTLASS ex. 36** (Ampere): "The gather/scatter operation works best when we can still keep the biggest alignment …
  if A is row major and C/D is column major, we cannot gather A and scatter C/D at the same time".
- **Triton Gluon tutorial 09** (`python/tutorials/gluon/09-tma-gather-scatter.py`):
  - `async_gather` / `async_scatter` map to the PTX `gather4`/`scatter4` warp-level instructions ("loads to or stores from
    4 consecutive rows in shared memory"); SM100+.
  - The descriptor block is `[1, BLOCK_Y]`.
  - Alternatives: "async_copy … or gl.load … are much slower than TMA and async gather and scatter".
  - The row-offset layout must broadcast 4-element chunks across the warp. "give the load and epilogue partitions more
    than 1 warp to increase instruction issue throughput".
  - Search summary (SEARCH): BLOCK_Y ≥ 16 for bf16, 16-B aligned column offset.
- **`triton_kernels` matmul** (`matmul_details/_p_matmul.py:241-244,334-349,603-615,835-839`):
  - `GatherIndx` / `WriteBackIndx` with TMA modes: `X.gather(offs_x_m, k)` and `Y.scatter(out, offs_y_m, n)`.
  - Negative indices mark inactive rows: "Convert -1 offsets to INT_MAX … clearing the leading bit", so TMA drops those
    rows as out of bounds.
  - Pointer fallback uses masked `tl.load`/`tl.store`.

### 5.3 Structure specific to varlen unpad (OWN-PROVED / OWN-CHECKED)

- Index formula (as in `impl/i5_fused_varlen_io.row_index`): idx[r] = b·Tmax + r − cu_b for cu_b ≤ r < cu_{b+1}. It is
  strictly increasing with unit steps inside a segment.
- For a packed tile [r0, r0 + BM) with seg(r0) = seg(r0 + BM − 1) ("pure"), the padded rows are [idx[r0], idx[r0] + BM),
  one contiguous box. Both the load (gather) and the store (scatter) are a single TMA box at base row idx[r0]. No
  per-row index fetch is needed, so SonicMoE's synchronous-scatter penalty does not apply.
- A straddling tile covers ≥ 2 runs. Use per-row cp.async / `gather4` loads and masked `st.global` / `scatter4` stores, or
  `triton_kernels`' −1 → INT_MAX trick.
- The branch is tile-uniform (computed from cu on device): no host sync and no per-row branch in the inner loop.
- Straddle fraction (`chk/i5_tiles.py`; lognormal lengths, σ = 1, T_tot ≥ 32768, seed 3):

  | median length | segments | pad_ratio | straddle % (BM 64 / 128) | per-segment-alignment row waste % (64 / 128) |
  |---|---|---|---|---|
  | 100 | 182 | 0.91 | 29.6 / 48.2 | 17.8 / 37.7 |
  | 300 | 74 | 0.85 | 13.6 / 25.7 | 6.2 / 14.0 |
  | 1000 | 18 | 0.67 | 3.1 / 6.3 | 2.0 / 3.8 |
  | 4000 | 4 | 0.60 | 0.4 / 0.9 | 0.4 / 0.7 |

  Per-segment tile alignment, the FA-varlen style that never straddles, wastes compute: 38 % at median 100 with BM = 128.
  Packed tiles with a straddle branch waste none.
- Backward:
  - dX for the gathered first projection is a scatter of packed rows into padded rows. The map is injective, so there are
    no atomics, unlike MoE top-K where K > 1.
  - Pad rows need zero writes only if a consumer reads them, i.e. (B·Tmax − T_tot)·H·2 extra bytes.
  - dW = X_gatheredᵀ dY is a gather on the K dimension: −0.1 % (B300) to −8.5 % (H100) GEMM throughput, per SonicMoE.

### 5.4 Testable claims for I5

| # | Claim | Expected effect | Basis |
|---|---|---|---|
| E1 | Fused gather on the first projection costs ≤ 6.3 % (Hopper cp.async) / ≤ 3.4 % (Blackwell) of GEMM time while removing 2·T_tot·H·2 bytes | the net win needs (gather pass time) > 0.063 × GEMM time | MEASURED-EXT |
| E2 | Scatter via per-row synchronous stores costs ~20 % GEMM TFLOPS on Hopper; via TMA on pure tiles ≈ 0 | keep TMA for pure tiles; per-row only on the straddle fraction (§5.3 table) | MEASURED-EXT + OWN |
| E3 | Pure/straddle tile classification from cu: straddlers ≤ min(#tiles, B − 1) | exact | OWN-PROVED |
| E4 | Against per-layer unpad (HF / AutoModel), the saving is ≈ 4·T_tot·H·2 bytes per attention layer; against collator packing, 0 | the baseline must be named | FETCHED |
| E5 | dX scatter is injective (no atomics); fused == separate bitwise when tile order is preserved | exact | impl claim + OWN |

---

## 6. Gaps (searched, not found)

- No published stability analysis of the UT-transform inverse for β ∈ [0, 2]. I found only tests (fla) and the spectral
  argument for the per-step transition. The entry bound in §2.6 appears to be new as a written statement.
- No published measurement of fla's dg error under strong decay, and no comparison of tf32x3 against bf16x3 beyond the
  code comments.
- No angle-precision discussion for Mamba-3 (paper or issues). No comparison of mod-2π against turns.
- No published two-program D_V-split attention kernel. All splits found are intra-CTA (warpgroups, TMEM halves, 2-CTA
  MMA).
- No measured comparison of TMA `gather4` against cp.async gather in a dense (non-MoE) GEMM. No varlen-unpad-specific
  fused GEMM paper: the closest are SonicMoE and ScatterMoE (MoE) and HF/AutoModel per-layer unpad.
- FFPA tech report body not read (PDF tools unavailable). Only README claims are used.

## 7. Sources

Papers (FETCHED, arXiv HTML; local `dl/arxiv/*.txt`):
- Mamba-3, arXiv 2603.15569: https://arxiv.org/abs/2603.15569
- DeltaNet parallelization, arXiv 2406.06484: https://arxiv.org/abs/2406.06484
- Gated DeltaNet, arXiv 2412.06464 (downloaded; not quoted): https://arxiv.org/abs/2412.06464
- Kimi Linear, arXiv 2510.26692: https://arxiv.org/abs/2510.26692
- DeltaProduct, arXiv 2502.10297: https://arxiv.org/abs/2502.10297
- Grazzi et al., negative eigenvalues, arXiv 2411.12537: https://arxiv.org/abs/2411.12537
- SonicMoE, arXiv 2512.14080: https://arxiv.org/abs/2512.14080
- DualKV, arXiv 2605.15422: https://arxiv.org/abs/2605.15422
- Gemma 4 K=V cache, arXiv 2611.23035: https://arxiv.org/abs/2611.23035
- ScatterMoE, arXiv 2403.08245 (downloaded; cited via SonicMoE only): https://arxiv.org/abs/2403.08245

Code (CODE-READ):
- fla `cb596f05`: `fla/ops/gated_delta_rule/{chunk,chunk_fwd,chunk_bwd,wy_fast}.py`, `fla/ops/utils/solve_tril.py`,
  `fla/ops/common/chunk_delta_h.py`, `fla/ops/kda/{chunk,chunk_fwd_intra,chunk_bwd_intra,gate}.py`,
  `fla/layers/gated_deltanet.py`, `tests/ops/test_solve_tril.py`, `ENVs.md`.
  https://github.com/fla-org/flash-linear-attention
- mamba `e9594ce1`: `mamba_ssm/modules/mamba3.py`, `mamba_ssm/ops/triton/mamba3/*`. https://github.com/state-spaces/mamba
- FA3 `hopper/tile_scheduler.hpp`, `hopper/flash_prepare_scheduler.cu` (lit-w4 copies).
  https://github.com/Dao-AILab/flash-attention
- CUTLASS examples 36 and 52: https://github.com/NVIDIA/cutlass/tree/main/examples
- Triton `af075062`: `python/tutorials/gluon/09-tma-gather-scatter.py`,
  `python/triton_kernels/triton_kernels/matmul_details/_p_matmul.py`. https://github.com/triton-lang/triton

Issues, PRs, READMEs, forums (FETCHED via GitHub/Discourse JSON):
- FA issue #2427 (Gemma 4 hdim 512): https://github.com/Dao-AILab/flash-attention/issues/2427
- FA PR #2467 (FA3 SM90 hdim 512 fwd): https://github.com/Dao-AILab/flash-attention/pull/2467
- NeMo AutoModel PR #2436 (FFPA for Gemma4): https://github.com/NVIDIA-NeMo/Automodel/pull/2436
- FFPA README: https://github.com/xlite-dev/ffpa-attn
- NVIDIA forum "__sin2pi intrinsic": https://forums.developer.nvidia.com/t/sin2pi-intrinisc/348014

SEARCH only: Triton docs "Native TMA Gather and Scatter"; Mojo `cp_async_bulk_tensor_2d_gather4` docs; LightLLM PR #1100;
vLLM issue #38887 and Discourse thread on Gemma 4 head_dim 512 SMEM OOM.

## 8. Files

- Checks:
  - `scratch/coord1/lit-w5/chk/a4b_checks.py`: chunk vs per-step, closed form of X, entry bound, adjoint vs FD, solve
    error.
  - `scratch/coord1/lit-w5/chk/a4b_output_err.py`, `scratch/coord1/lit-w5/chk/a4b_parallel_keys.py`: (1,8,7) T storage,
    end to end.
  - `scratch/coord1/lit-w5/chk/a4a_angle.py`: angle drift.
  - `scratch/coord1/lit-w5/chk/i4_bytes.py`: SRAM, bytes, FLOPs.
  - `scratch/coord1/lit-w5/chk/i5_tiles.py`: straddle fraction.
- Downloads: `scratch/coord1/lit-w5/dl/{arxiv,gh,pdf}/`. Earlier clones are reused from `scratch/coord1/lit-w4/dl/`
  (`fla_repo`, `mamba_repo`, `fa3`) and `scratch/coord1/lit-i/dl/`.
