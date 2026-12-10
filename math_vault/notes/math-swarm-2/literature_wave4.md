# Literature wave 4: B11 (fp8 e4m3 + 128-element promotion), B12 (adaptive precision / slice count in subspace iteration), C8 (per-half saved precision in gated MLPs)

Literature scout, math-swarm-2. Fetched 2026-12-03.

Tags:
- **VERIFIED**: I read the statement in primary text (arXiv TeX, author preprint, or library source code on the `main` branch, fetched 2026-12-03).
- **VERIFIED-SRC**: read in production source code. File and line numbers are given; they can drift.
- **SNIPPET**: search-engine summary only. Do not cite constants from it.
- **OWN-INFERENCE**: my derivation. Please check it.

Not repeated here: the wave 3 material (B9.1 per-architecture T-FDPA table, DeepSeek-V3 14-bit and N_C = 128 quotes, C6.1 production storage, AGoQ first-order formulas).

---

## 0. Read first

1. **DeepGEMM SM90 fp8 (VERIFIED-SRC).** The tensor-core accumulator chain is exactly 4 QGMMA blocks of L = 32, and it restarts from c = 0 for every 128-wide K block. The promotion is an fp32 FFMA on CUDA cores with the per-block scale product, `final += (sa*sb)*accum`. On the tensor core this means 4 blocks of RZ-to-E8M13 truncation, and the first block uses the special c = 0 encoding. On the CUDA cores it means one RN for `sa*sb` (exact when scales are powers of two) and one RN for the FFMA. Lemma T for B11 should be stated for exactly this chain (§B11.1).
2. **TransformerEngine does not promote in the forward GEMM by default (VERIFIED-SRC).** For per-tensor recipes (DelayedScaling, Float8CurrentScaling), `_2X_ACC_FPROP = False` means cuBLASLt `FAST_ACCUM = 1`: no periodic promotion, so the whole-K chain runs in the 14-bit E8M13 accumulator on Hopper. dgrad and wgrad do promote. The blockwise recipe (1x128 activations, 128x128 weights) *asserts* promotion for all three GEMMs (§B11.2). If B11 offers a fast-accumulation option, it must use the unpromoted chained bound (41 % worst case at K = 4096), not the per-128 bound.
3. **Krylov relaxation (Simoncini–Szyld) does not carry over to plain subspace iteration (VERIFIED rule + OWN-INFERENCE).** In Krylov methods the allowed product error *grows* like 1/‖r_{k−1}‖. That works because later basis vectors enter the solution with coefficients bounded by ‖r_k‖. Subspace iteration has no such coefficient memory, so the allowed error must *shrink* with the current subspace error. That is exactly B12's S_t rule. The exception is the residual-form recurrence (R-ChFSI), where a *fixed* low precision suffices (§B12.1).
4. **Relaxing precision inside one Chebyshev filter is worth less than one slice for δ ≤ 0.05 and degree p ≤ 20 (OWN-INFERENCE, §B12.4).** Put B12's effort into the across-filter S_t rule.
5. **No production system stores the gate half and the up half of a GLU pre-activation in different precisions.** Everything I found (Megatron, TransformerEngine, DeepSeek-V3, COAT, OLMo-core, FP8-Flow-MoE) uses one format for the whole [gate | up] tensor. Megatron's `activation_func_fp8_input_store` is an **unscaled** RNE cast of both halves to e4m3fn (§C8.1). C8's up-only lean16 appears to be new. I searched arXiv 2023–2026 and the framework sources.

---

## B11. FP8 e4m3 tensor-core paths with 128-element promotion

### B11.1 DeepGEMM SM90 kernel, exact accumulation schedule (VERIFIED-SRC)

Source: `deepseek-ai/DeepGEMM`, `deep_gemm/include/deep_gemm/impls/sm90_fp8_gemm_1d2d.cuh` and `mma/sm90.cuh`, main branch.

- `DG_STATIC_ASSERT(BLOCK_K == 128, "Only support per-128-channel FP8 scaling")` (l.56).
- FP8 WGMMA has `K = 32` (`mma/sm90.cuh` l.28). The inner loop `for k in 0 .. BLOCK_K/WGMMA::K` issues 4 WGMMAs with `scale_d = (k != 0)` (l.310–313 and sm90.cuh l.17–23, `ScaleOut::Zero` when k = 0). So **each 128-wide K block starts from a zeroed accumulator** and chains 4 FDPA blocks.
- Promotion (l.329–343): `scale_0_0 = scale_a_0 * scale_b_0`, then `final_accum[i] += scale * accum[i]`, with fp32 registers on CUDA cores. The comment says the predicate form beats two loops "very important for performance".
- Scale formats (README, VERIFIED): SM90 uses FP32 scales; SM100 uses packed UE8M0 (4 per `int32`).
- README news, 2026-11-26 (VERIFIED): "GEMM FP8 stochastic rounding & bias support" was added (PR #525). I did not open the PR, so I do not know where the stochastic rounding happens (likely in output quantisation).
- Since 2025-07-20 the FFMA-interleaving SASS post-pass has been removed, because NVCC 12.9 does it automatically.

**Lemma T constants for this chain (OWN-INFERENCE, using the wave 3 sharp constant Δ_blk = max((L + 2^neab − 1)·2^−F, (L−1)·2^−(F+1) + 2^−p_out)).** Use L = 32, F = 13, neab = −10, and output precision p_out = 13 (E8M13).
- Per FDPA block: Δ_blk = 32·2^−13 = 3.9e-3.
- Per 128-chunk (4 blocks, first with c = 0): relative loss ≤ 1 − (1 − Δ_blk)^4 ≈ 1.55e-2 one-sided for nonnegative data, then one RN fp32 FFMA.
- Whole dot product of length K: K/128 · 1.55e-2 in the |a||b| sense from the tensor-core part, plus γ_{K/128}(2^−24) from the fp32 chain.
- K = 8192 gives 64 chunks. **Per-chunk errors do not compound multiplicatively across chunks.** Each chunk's error is relative to that chunk's own |a||b| sum, so the total is ≤ 1.55e-2·Σ|a||b| + γ_64·|Σ|. The `fp8-cert` team should check this against the wave 3 per-block constant.

### B11.2 TransformerEngine recipe facts (VERIFIED-SRC)

- `transformer_engine/common/gemm/cublaslt_gemm.cu` l.634: `fastAccuMode = use_split_accumulator ? 0 : use_fp8`. So `use_split_accumulator=True` means **promotion** (FAST_ACCUM off).
  - The docstring in `recipe/__init__.py` l.62 ("Use FP8 fast accumulation") reads backwards. The code is authoritative.
- `pytorch/module/base.py` l.89–91: `_2X_ACC_FPROP = False`, `_2X_ACC_DGRAD = True`, `_2X_ACC_WGRAD = True`. This is the default for per-tensor recipes, so the forward GEMM is unpromoted.
- `Float8CurrentScaling` sets fprop `use_split_accumulator=False` and dgrad/wgrad `True` (l.332–334).
- `Float8BlockScaling` (`recipe/__init__.py` l.428–497):
  - `x_block_scaling_dim = 1` (1x128 activations), `w_block_scaling_dim = 2` (128x128 weights).
  - Power-of-2 scales by default. FP32 scales are allowed only on Hopper (`NVTE_FP8_BLOCK_SCALING_FP32_SCALES=1`); "Blackwell and newer require power-of-2 scales".
  - **All three GEMMs assert split accumulation**: "FP8 block scaling requires split accumulation for numerical accuracy".
  - The quantised tensor and its transpose are computed separately from the high-precision input, "to avoid double quantization errors".
- `MXFP8BlockScaling`: blocks of 32, E8M0 scales, rowwise and columnwise copies quantised separately. An optional `backward_override` in {`high_precision`, `dequantized`} keeps or dequantises the saved operands for backward.

### B11.3 Blackwell MXFP8 (VERIFIED)

- MMA-Sim arXiv:2511.10909, `model.tex` l.183 and table l.373/381. MXFP8/6/4 on B200 `UTCQMMA` (tcgen05) and on RTX Blackwell `QMMA.SF` are modelled by **ST-FDPA**: T-FDPA with the E8M0 scale *exponents added to the product exponents*. Parameters: **L = 32, F = 25, RZ_FP32**, the same as unscaled B200 fp8.
  - The block size is K_block = 32 = L, so each FDPA block carries exactly one scale pair, and **no promotion is needed** (F = 25 replaces Hopper's 13).
- GST-FDPA (MXFP4/NVFP4): exact per-group dot product with G = 16, then L = 64, F = 35.
- Mishra, Stosic, Layton, Micikevicius, "Recipes for pre-training LLMs with MXFP8", arXiv:2506.08027 (VERIFIED, Alg. `alg:scale`, App. "UE8M0 rounding"):
  - X = 2^{clamp(⌈log2(amax/destmax)⌉, −127, 127)}, with destmax = 448 for e4m3.
  - Elements: RNE with saturating conversion.
  - The OCP v1 suggestion (floor) "effectively rounds down the scale factor". This overflows scaled values and caused MXFP8 training issues (their Fig. `ocp_vs_ours`).
  - In emulation, compute the ceiling in bit space, because a device `log2` rounds to nearest.
  - Consequence (OWN-INFERENCE): after scaling, amax/X ∈ (224, 448]. The element relative precision stays 2^−4 (e4m3 RNE, u = 2^−4). At most one binade of headroom is wasted.

### B11.4 Newton–Schulz / polar factor in fp8: published evidence (all small-scale)

- **HiMuon**, arXiv:2606.27216, §"Capacity robustness to low precision", Table `tab:precision_recovery` (VERIFIED).
  - Setup: NS inner GEMMs in fp64 / fp32 / bf16 / **fp8e4m3 with per-tensor scaling**, on an L40S, with d = 1024 and K = 5 NS steps.
  - Operator gap δ_F to fp64 for full Muon: **bf16 0.062, fp8e4m3 0.019**.
  - HiMuon-512: 0.061 / 0.027; HiMuon-256: 0.058 / 0.039; HiMuon-128: 0.052 / 0.059.
  - The downstream metric changes by ≤ 1 item out of about 500.
  - OWN-INFERENCE: fp8 beating bf16 suggests the fp8 path kept iterates and outputs in fp32 (`_scaled_mm` output), while the bf16 path rounded each iterate to bf16. **What sets the error is the precision the iterates are stored in, not the operand format.** That fits the B2 finding that the κ horizon is set by how A₀ is held. For B11: e4m3 *operands* with fp32 or (1,8,7)-hi/lo *iterates* are the configuration to certify.
- **Huang (NVIDIA)**, "How Much Orthogonalization Does Muon Need?", arXiv:2606.00371 (VERIFIED).
  - bf16 effective lower bound l₀ = 7e-3 < ε_bf16 = 2^−7. Target band [0.7, 1.3].
  - A five-step *cubic* schedule uses 10 dominant GEMMs against 15 for five quintic steps.
  - All runs are bf16. There is no fp8.
- Polar Switch, arXiv:2610.26742 (VERIFIED by grep): no fp8 content.
- Dion3, arXiv:2608.11612 (SNIPPET): Gram NS divergence comes from negative Gram eigenvalues caused by half precision. This is consistent with wave 2 §2.1.
- **No 2024–2026 report found of fp8 NS / polar inside a full LLM training run, successful or failing.** An e4m3 Gram (A₀ = XXᵀ with e4m3 operands) carries operand error 2^−4 per entry. With the wave 2 relation κ_max ≈ √(τ/u_G), at τ = 0.3 and u_G = 2^−4 this gives **κ_max ≈ 2.2** (OWN-INFERENCE). e4m3 operands are therefore safe only where the input is already well conditioned:
  - late ladder squarings;
  - contractions applied to near-orthogonal iterates.
  The first Gram / first squaring needs a refusal.

---

## B12. Adaptive precision / slice count in subspace iteration and ChFSI

### B12.1 Krylov relaxation rule (VERIFIED, constants)

Simoncini–Szyld, "Relaxed Krylov subspace approximation", PAMM (author preprint `dm.unibo.it/~simoncin/proceed8.pdf`, VERIFIED). The full theory is in Simoncini–Szyld, SISC 25(2) (2003) 454–477; van den Eshof–Sleijpen, SIMAX 26(1) (2004) is related.

- Inexact Arnoldi: A V_m = V_{m+1}H_{m+1,m} − [E_1v_1, …, E_mv_m] =: V_{m+1}H + F_m.
- Prop. 2.1: y_m = [y_k; 0] + d_m with ‖d_m‖ ≤ γ_m‖r_k‖. Here γ_m = ‖H_m^{−1}‖ for FOM and σ_min(H_{m+1,m})^{−1} for GMRES. Hence |η_j| ≤ γ_m‖r_k‖ for j > k.
- **Rule:** ‖E_k v_k‖ ≤ ε / (m·γ_m·‖r_{k−1}‖) for all k ⇒ ‖F_m y_m‖ ≤ ε.
- It is proved for linear systems, shift-invert eigenproblems and rational functions. The eigen version is Simoncini, SINUM 43(3) (2005) 1155–1174 (SNIPPET only): the allowed error is inversely proportional to the eigen-residual. Freitag–Spence extended it to implicitly restarted Arnoldi (SNIPPET).

**Why it does not apply to B4/B10 subspace iteration (OWN-INFERENCE).**
- The mechanism is the coefficient decay |η_j| ≤ γ‖r_{j−1}‖ of *later* basis vectors.
- In subspace iteration (or ChFSI without residual form), X_{t+1} = orth(p(A)X_t + E_t). The error E_t enters the next iterate with weight 1, and later iterations only contract its unwanted part by ρ per step.
- So the sustainable error floor is ‖E_t‖ ≲ c·gap·sin θ_t. This is the noisy power method condition (Hardt–Price 5‖G‖ ≤ ε·gap) applied at the *current* ε = sin θ_t.
- The precision must therefore increase as θ_t falls: S_t ∝ log2(1/est_t). That is B12's rule, and the Krylov literature gives no license to relax it.
- Inexact *inverse* subspace iteration follows the same direction: the solve tolerance decreases in proportion to the eigenresidual and keeps the linear rate. Robbé–Sadkane–Spence, SIMAX 31(1) (2009) 92–113 (SNIPPET).

### B12.2 Residual-form recurrence: fixed low precision suffices (VERIFIED)

- R-ChFSI (arXiv:2503.22652) is already in wave 3. New: its production use in arXiv:2605.30128 ("Towards exascale fully relativistic pseudopotential DFT … residual based subspace iteration", `innovations.tex` l.47–78, 193, 200, 244), VERIFIED.
  - All filter GEMMs run in **FP32 (TF32 on Intel PVC)** for the whole run. Only the residual R = HX − MXΛ and the eigenvalue recurrence Λ_k stay in FP64, "ensuring that the R-ChFSI convergence bound holds".
  - Filtering is up to 2x faster than FP64 with similar convergence.
  - BF16 *communication* of Z_k gives another 1.3–1.5x, but for "harder pseudopotentials" the 8-bit mantissa "can increase the number of SCF iterations".
  - Rayleigh–Ritz split (l.244): Y_q Q_offdiag in FP32 and Y_q Q_diag in FP64.
- **For B12 this gives a second concrete algorithm to benchmark against the S_t rule (OWN-INFERENCE):**
  - filter the residual Z = AX − XΛ with a fixed small S (2–3 slices);
  - add XΛ_p back in binary32.
  
  The residual-form error is ∝ ‖R‖ ≈ ‖A‖ sin θ, so a fixed S gives a rate that does not stall. Cost: one extra GEMM per filter (forming R) against S(S+1)/2 − 3 saved slice-pair GEMMs per degree. **Suggested crossover test:** residual-form fixed S = 2 against the adaptive S_t rule, at sin θ = 1e-6.

### B12.3 Empirical switch thresholds and device-side slice selection (VERIFIED)

- BEAST mixed precision (arXiv:1806.01036, `secBEAST.tex` l.73–186):
  - Start in fp32 and switch to fp64 "if single precision barrier has been reached". The thresholds are residual **1e-5 (BEAST-P, BEAST-C)** and **1e-4 (BEAST-M)**, about 170·u₃₂ and 1700·u₃₂.
  - Speedups: 1.2x (P), 1.4x (C), **0.9x (M, a slowdown)**.
  - Switching 2–4 iterations late only stalls convergence temporarily.
  - This is the 2-level precursor of S_t.
- **ESC / ADP** (Schwarz, Anders, Brower, Bayraktar, Gunnels, Clark, Xu, Rodriguez, Cayrols, "Guaranteed DGEMM accuracy while using reduced precision tensor cores through extensions of the Ozaki scheme", arXiv:2511.13778, VERIFIED §5–6). This is the cuBLAS FP64-emulation slice selector.
  - Per dot product: ESC = e(x_p) + e(y_q) − e(z_r) + 1.
    - e(x_p), e(y_q): the maximum exponents of the two vectors.
    - e(z_r): the maximum of e(x_i) + e(y_i).
    - +1 covers the product significand in [1, 4).
    - The slices must hold target bits + ESC.
  - **Coarsened, safe estimate:** keep the max and min exponent per block of length b, and take z_r ≥ max_i max(Max(xb_i) + Min(yb_i), Min(xb_i) + Max(yb_i)). The proof shows it never underestimates the slice count. It is computed with DPX instructions in a GEMM-like kernel.
  - **No host–device synchronisation:** scan, ESC and heuristic are all GPU kernels, with fallback to native FP64. Total overhead < 10 %.
  - **Unsigned slicing:** the leading slice is rounded toward −∞, so remainders are ≥ 0 and later slices are u8. 53 bits fit in 7 slices instead of 8, a "22 % reduction in compute" for Ozaki-I, whose GEMM count is quadratic in the slice count.
  - Transfer to B12 (OWN-INFERENCE):
    1. S_t must be chosen on device. A per-launch uniform S from a device-side est_t, used by predicated slice-pair GEMMs, matches the zero-host-sync rule in CLAUDE.md.
    2. Check whether the B4/B10 split already gains the sign bit (the "9 bits per slice" in the S_t formula suggests RN splitting with |remainder| ≤ ½ulp). If not, the RD-leading-slice trick is worth one slice.

### B12.4 Relaxing precision inside one filter: a 5-line bound that rules it out (OWN-INFERENCE)

- Setup: degree-p Chebyshev recurrence, wanted end x = 1 + 2δ, ρ = x + √(x² − 1).
- Error injected at step j with relative size u_j: its unwanted part is propagated by U_{p−j−1}, with |U| ≤ p − j on [−1, 1]. The iterate norm is ≈ T_j(x).
- So its contribution to tan θ is ≈ (p − j)·u_j·T_j(x)/T_p(x) ≈ (p − j)·u_j·ρ^{−(p−j)}.
- Step j can therefore drop ⌊((p − j)·log2 ρ − log2(p − j))/9⌋ slices.
- Maximum relaxable bits (at j = 0):

| δ | log2 ρ per step | p = 10 | p = 20 | p = 40 |
|---|---|---|---|---|
| 0.005 | 0.204 | 0.2 | 0.2 | 2.8 |
| 0.02 | 0.407 | 0.8 | 3.8 | 11.0 |
| 0.05 | 0.640 | 3.1 | 8.5 | 20.3 |
| 0.2 | 1.251 | 9.2 | 20.7 | 44.7 |

- **Fewer than 9 bits (less than one slice) for every δ ≤ 0.05 at p ≤ 20.** Within-filter relaxation is worthless in the small-gap fine phase. Spend the effort on the across-filter S_t rule.

---

## C8. Saved precision of gate vs up halves

### C8.1 What production code saves

- **Megatron-LM** (VERIFIED-SRC, `megatron/core/transformer/transformer_config.py` l.281–283, l.4023–4025; `megatron/core/fusions/fused_bias_swiglu.py` l.300–355, 375–427, 440–462).
  - Config: `activation_func_fp8_input_store: bool = False`, "Store the input of MLP activation function in FP8 for backprop to save memory. The stored input is casted back to the original precision before backprop computation." It is allowed only for SwiGLU (`ValueError` otherwise).
  - Implementation: `input_for_backward = input.to(torch.float8_e4m3fn) if fp8_input_store else input`, applied to the **whole concatenated [gate | up] tensor**. **No scale factor** (the cast is per element, not per tile). It is up-cast with `.to(ctx.ori_input_dtype)` in backward. The same applies to the bias, Triton and weighted (MoE-prob) variants.
  - PyTorch e4m3fn cast semantics (VERIFIED-SRC, `torch/headeronly/util/Float8_e4m3fn.h` l.172–245):
    - RNE.
    - |z| < 2^−6 becomes subnormal (absolute spacing 2^−9); |z| < 2^−10 flushes to 0.
    - |z| ≥ 480 maps to 448. Since PR #178817 (2026-04-17), finite overflow and Inf **saturate** to 448 on the CPU/C++ path; NaN stays NaN.
  - So Megatron's option has relative error 2^−4 on [2^−6, 448], is *absolute* below 2^−6, and is unscaled. For C8 this is the aggressive production precedent: both halves at 3 mantissa bits.
- **TransformerEngine `LayerNormMLP`** (VERIFIED-SRC, `pytorch/module/layernorm_mlp.py` l.749–811, 898–940).
  - The fc1 GEMM output (the [gate | up] pre-activation) is produced with `out_dtype=activation_dtype` (bf16) and saved as `fc1_out` in bf16.
  - The activation output `act_out` is quantised by `fc2_input_quantizer` (FP8) and saved for the fc2 wgrad.
  - So TE saves the GLU *input* in 16 bit (both halves) and the GLU *output* in FP8.
  - `checkpoint=True` saves only the module inputs and recomputes.
- **FP8-Flow-MoE** (arXiv:2511.02302, `sections/04-fp8-flow.tex` l.182–188, VERIFIED). Everything stays FP8 "except for two specific boundaries":
  1. between the first grouped_linear output and the activation function;
  2. between the second grouped_linear and combine/dispatch in backward.
  
  These boundaries are kept in BF16 because nonlinear transforms "can amplify small quantization errors". Again one format for both halves.
- DeepSeek-V3 (FP8 1x128 for SwiGLU inputs), COAT (FP8 with G = 16), OLMo-core (FP8 `up_gate_q`): see wave 3. All use one format for gate and up.
- torchao MXFP8 MoE (SNIPPET, pytorch.org blog / ao docs): quantises grouped-GEMM operands to MXFP8, and the all-to-all is mxfp8 forward / bf16 backward. I did not find what it saves for SwiGLU backward.

### C8.2 Gate vs up sensitivity

- The only published training-side analysis is AGoQ's first-order formulas (wave 3). In those, δy (gate) enters both cotangents with SiLU-derivative factors, while δx (up) enters ∂/∂y only, with factor xσ(y)(1 + y(1 − σ(y))) = x·φ'(y).
- OWN-INFERENCE, consistent with C6-K3:
  - dG = g ⊙ Z_U ⊙ φ'(Z_G) is *linear* in Z_U, so relative error in Z_U passes through with condition number exactly 1, componentwise, in every regime.
  - dU = g ⊙ φ(Z_G) and dG both carry κ_φ(z) = |1 + z(1 − σ(z))| (unbounded ~|z| as z → −∞) and κ_φ'(z) (unbounded at z ≈ −1.2785).
  - So "up in 16 bit, gate in 32 bit" removes every regime-dependent factor. The bound is u₁₆ from Z_U plus the engine terms.
- Inference-side *weight* quantisation studies disagree on gate vs up (SNIPPET only; they concern weights, not saved pre-activations): FloE arXiv:2505.05950 (INT2/INT1: gate more sensitive than up), arXiv:2603.08747 (FP4: up/down dominate, gate less sensitive). Not transferable to C8.
- **No paper or framework found with mixed per-half saved precision or a regime gate.** C8's per-bucket κ_φ' > 8 fraction gate has no precedent.

---

## Testable statements (OWN-INFERENCE unless noted)

1. **B11-T1.** For the DeepGEMM chain (4 QGMMA blocks, c = 0 start, FFMA promote), |ŝ − s| ≤ (1 − (1 − 2^−8)^4)·Σ_chunk |a||b| + γ_{⌈K/128⌉}(2^−24)·Σ|a||b|, with 2^−8 = 32·2^−13. The exact one-sided form holds for nonnegative products. Test: bit-accurate simulator against DeepSeek's "nearly 2 %" at K = 4096 without promotion and well below 1e-2 with promotion.
2. **B11-T2.** With TE per-tensor fprop (FAST_ACCUM = 1), the K = 4096 worst case is the unpromoted 1 − (1 − 2^−8)^128 ≈ 0.39. Any B11 drop-in exposing this path must refuse certification or force split accumulation.
3. **B11-T3.** The fp8 NS operator gap is set by the iterate storage format. e4m3 operands with fp32 iterates should beat bf16 operands with bf16 iterates (HiMuon: 0.019 vs 0.062). Reproduce with the B1 drop-in at d = 1024 and K = 5.
4. **B12-T1.** At sin θ = 1e-6, compare residual-form fixed S = 2 against the adaptive S_t rule in slice-pair GEMM counts. Predicted: residual form wins when the number of fine filters exceeds about 3, because it saves S(S+1)/2 − 3 GEMMs per degree for one extra GEMM per filter.
5. **B12-T2.** Within-filter relaxation saves < 1 slice for δ ≤ 0.05 and p ≤ 20 (table above). It is a refusal, not an option.
6. **C8-T1.** The up-only lean16 cotangent bound has regime-independent constant 1·u₁₆ from Z_U. Megatron's unscaled e4m3 store of both halves is the stress baseline: expect failure at |z| < 2^−6 (absolute error 2^−10) and near z ≈ −1.28.

## Sources

- DeepGEMM `sm90_fp8_gemm_1d2d.cuh`, `mma/sm90.cuh`, README: https://github.com/deepseek-ai/DeepGEMM
- TransformerEngine `recipe/__init__.py`, `module/base.py`, `module/layernorm_mlp.py`, `gemm/cublaslt_gemm.cu`: https://github.com/NVIDIA/TransformerEngine
- Megatron-LM `transformer_config.py`, `fused_bias_swiglu.py`: https://github.com/NVIDIA/Megatron-LM
- PyTorch `Float8_e4m3fn.h`: https://github.com/pytorch/pytorch
- [MMA-Sim arXiv:2511.10909](https://arxiv.org/abs/2511.10909)
- [MXFP8 recipes arXiv:2506.08027](https://arxiv.org/abs/2506.08027)
- [HiMuon arXiv:2606.27216](https://arxiv.org/abs/2606.27216)
- [Huang arXiv:2606.00371](https://arxiv.org/abs/2606.00371)
- [Polar Switch arXiv:2610.26742](https://arxiv.org/abs/2610.26742)
- [Dion3 arXiv:2608.11612](https://arxiv.org/abs/2608.11612)
- [Simoncini–Szyld PAMM preprint](https://www.dm.unibo.it/~simoncin/proceed8.pdf)
- [Simoncini SINUM 2005, DOI 10.1137/040605333](https://epubs.siam.org/doi/10.1137/040605333)
- [DFT exascale R-ChFSI arXiv:2605.30128](https://arxiv.org/abs/2605.30128)
- [BEAST mixed precision arXiv:1806.01036](https://arxiv.org/abs/1806.01036)
- [ESC/ADP arXiv:2511.13778](https://arxiv.org/abs/2511.13778)
- [FP8-Flow-MoE arXiv:2511.02302](https://arxiv.org/abs/2511.02302)
- [FloE arXiv:2505.05950](https://arxiv.org/abs/2505.05950)
- [FP4 sensitivity arXiv:2603.08747](https://arxiv.org/abs/2603.08747)
