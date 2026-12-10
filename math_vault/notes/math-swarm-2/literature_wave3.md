# Literature wave 3: B9 (truncating accumulators), B10 (Chebyshev / block-Krylov fine phase), C6 (16-bit saved pre-activations)

Scout for coordinator `math-swarm-2-minimax-bilinear`, 2026-12-03. Tags:
**VERIFIED** = I read the statement in the arXiv TeX source (or in PDF text for fhlm22).
**UNVERIFIED** = abstract, snippet or memory only.
**OWN-INFERENCE / OWN-COMPUTATION** = derived here (mpmath, 30 digits) and not taken from a paper.
Sources were downloaded to the session scratchpad only, not into the workspace.

---

## B9. Accumulation models for matrix engines

### B9.0 Correction to `literature_wave2.md` §1.4 (H100 "final add to c is RNE")

That sentence is wrong for fp16/bf16 inputs. Khattak–Mikaitis arXiv:2512.07004 (VERIFIED, `manuscript.tex` l.697–705, Table `tab:nf`) says the *late* addition of c with RNE happens **only** for fp8 inputs issued through `mma.sync` on H100/H200. That path is lowered to fp16 `HMMA.16816`, and its 32 products are split over two interleaved block FMAs of 16. In **every other case c is summed together with the products (early), and the final rounding to fp32 is truncation.**

### B9.1 Per-architecture parameters, fp32 output (both sources agree bit for bit)

Notation: L = N_FMA (products fused per block), F = fractional bits kept after aligning to the block's maximum exponent (F = 23 + neab), ρ = rounding of the fused sum into the output format.

| GPU / instr. | inputs | L = N_FMA | F (neab) | c handling | ρ (to fp32 out) | e_min^lim |
|---|---|---|---|---|---|---|
| V100 `HMMA` | fp16 | 4 | 23 (0) | early, truncated with products | RZ (trunc) | – |
| T4 (Turing) | fp16 | 8 | 24 (1) | early | RZ | – |
| A100 / A30 / L40S `HMMA` | bf16, fp16 | 8 | 24 (1) | early | RZ | −132 |
| A100 | tf32 | 4 | 24 | early | RZ | −132 |
| H100/H200 `HMMA`/`HGMMA` | bf16, fp16 | **16** | **25 (2)** | early | RZ | −133 |
| H100/H200 | tf32 | 8 | 25 | early | RZ | −133 |
| H100/H200 `QGMMA` (wgmma) | fp8 e4m3/e5m2 | **32** | **13 (−10)** | early | **RZ to E8M13** | – |
| L40S / Ada `QMMA` | fp8 | 16 | 13 | early | RZ to E8M13 | – |
| B200 / RTX PRO 6000 `UTCHMMA` | bf16, fp16 | 16 | 25 | early | RZ | −133 |
| B200 `UTCQMMA` | fp8/fp6/fp4 | 32 | **25** | early | RZ fp32 | – |
| B200 `UTCOMMA` | MXFP4 / NVFP4 (GST-FDPA, G = 16) | 64 | 35 | early | RZ fp32 | – |
| any NVIDIA `DMMA` | fp64 | 1 | – | – | IEEE FMA chain, configurable RN/RZ/RU/RD | – |
| MI100 (CDNA1) | bf16 / fp16 | 2 / 4 | exact (E-FDPA) | early | RNE | – |
| MI250 (CDNA2) | bf16 / fp16 | 2 (4 with `_1k`) / 4 | FTZ-Add/FTZ-Mul (each RNE) | sequential | RNE, subnormals flushed | – |
| **MI300X/A (CDNA3)** | bf16, fp16 | 8 | 24 (1), products truncated | **late**: c aligned with RD at 24 frac bits, product sum with RD at 32; normalised sum RD to 32 bits | **RNE** | −126 |
| MI300X/A | tf32 | 4 | 24 | late, as above | RNE | −126 |
| MI300X/A | fp8 | 16, as two odd/even groups of 8 | 24 | late; group sums RD; c dropped if e_c < e_max − F − 1 | RNE | – |

Sources:
- Xie, Xu, Wang, Yang, Yang (Microsoft Research), "MMA-Sim: Bit-accurate reference model of tensor cores and matrix cores", arXiv:2511.10909 (VERIFIED, `model.tex` Table `tab:models-and-params` with the T-FDPA / TR-FDPA / GTR-FDPA algorithms).
- Khattak–Mikaitis arXiv:2512.07004, Table `tab:nf` (VERIFIED). Column "Prd. Align. (2,F)" means 2 integer bits and F fractional bits. Products stay **denormalised**, with significand in [1,4). Accumulator widths: 28 (V100), 30 (A100), 32 (H100 bf16/fp16), 21 (H100 fp8), 33 (B200 fp8).
- Khattak, Mikaitis, Graziani, "Accurate models of AMD matrix cores", arXiv:2609.14845 (VERIFIED, `sims/feature_table.tex` and §CDNA3 text l.618–675).

**Exact T-FDPA model (MMA-Sim Alg. `t-fdpa`, VERIFIED).** Use it verbatim in the simulator:
1. Form the exact products s_k = sig(a_k)·sig(b_k) with exponent e_k = exp(a_k) + exp(b_k).
2. Set s_L = sig(c), e_L = exp(c), and e_max = max_{0..L} e_k.
3. Align and truncate: s_k' = RZ_{2^{−F}Z}(s_k·2^{e_k−e_max}). Each term is truncated **toward zero** in sign-magnitude.
4. Sum exactly: S = Σ s_k'.
5. Output d = ρ(S·2^{e_max}).

Special case: c = 0 is treated as 0·2^{−108−F} (fp32 out), not as a subnormal. The fp32 accumulator in the register is the c of the next K-chunk, so a length-K dot product chains ⌈K/L⌉ blocks.

Discrepancy example (MMA-Sim Table `tab:d00`, VERIFIED). Inputs: c = 2^23, products −2^23, −0.5, −0.25, −0.125, exact answer −0.875.

| Device / path | Output |
|---|---|
| V100 | 0.0 |
| A100 | −0.5 |
| H100 / B200 bf16 | −0.75 |
| H100 fp8 | 0.0 |
| B200 fp8 | −0.75 |
| MI100 | −0.875 |
| MI300 bf16 | −0.5 |
| MI300 fp8 | −1.0 |

This is a ready-made unit test for the simulator.

### B9.2 FP8 on Hopper: DeepSeek-V3 (arXiv:2412.19437, VERIFIED, `content/fp8.tex` l.70–83, `main.tex` l.663)

- "the accumulation precision of FP8 GEMM on NVIDIA H800 GPUs is limited to retaining around 14 bits … GEMM … with K = 4096 … maximum relative error of nearly 2%."
- `main.tex` l.663: "After aligning 32 mantissa products by right-shifting based on the maximum exponent, the Tensor Core only uses the highest 14 bits of each mantissa product for addition, and truncates bits exceeding this range. The accumulation of addition results into registers also employs 14-bit precision."
  - "14 bits" = 1 integer bit + F = 13 fractional bits, and "registers" = RZ to E8M13. This is consistent with the B9.1 table.
- Fix: "promoting to CUDA Cores at an interval of N_C = 128 elements" (= 4 WGMMAs). "Partial results will be copied to FP32 registers on CUDA Cores, where full-precision FP32 accumulation is performed", after multiplying by the 1×128 / 128×128 scaling factors. "N_C = 128 … represents the minimal accumulation interval that can significantly improve precision without introducing substantial overhead."
- This is FABsum with b = 128 (fast = tensor core, accurate = fp32 FMA). Blackwell `UTCQMMA` removes the problem (F = 25).

### B9.3 Published error bounds for block FMAs

- **Blanchard–Higham–Lopez–Mary–Pranesh**, SISC 42(3):C124–C141 (2020), Thm 3.1. VERIFIED only as restated in Fasi–Higham–Lopez–Mary–Mikaitis, "Matrix multiplication in multiword arithmetic: error analysis and application to GPU tensor cores", SISC 45(1) (2023), MIMS eprint 2846, eq. (2.1). The original PDF timed out again (lip6 and HAL).
  - Statement: for A, B already in low precision and the "TC32" variant (u = u_high), Ĉ = C + ΔC with |ΔC| ≤ γ_n^{high}|A||B|, γ_n = nu/(1 − nu).
  - Assumption: round-to-nearest, u_high = 2^{−24}. Under RZ/truncation, the unit roundoff of a directed rounding is 2^{−23} = 2u. Using a γ_n bound with u = 2^{−24} on truncating hardware is invalid by a factor up to 2 per rounding.
- **fhlm22 §4.3** (VERIFIED, PDF text):
  - "these units compute dot products using round-toward-zero (RZ) rather than … (RN)".
  - "since the sign of the partial sums in the dot products remains constant throughout the computation, RZ always rounds in the same direction, and the rounding errors all have the same sign."
  - So √n probabilistic bounds fail for nonzero-mean data. The paper's cure is FABsum blocked summation (CUTLASS SplitK, block b, inter-block in fp32 or fp64), with tested b ∈ {128, 256}.
- Multiword bound (fhlm22 Thm 2.1, VERIFIED): |E| ≤ ((p+1)u_low^p + γ^{high}_{n+p²−1})|A||B| + O(u_high·u_low + u_low^{p+1}).
- No paper found that states a closed-form one-sided bound for the T-FDPA truncation model. The next block is my own.

**SUPERSEDED by tc-model's sharp constant (proved; tested near-tight, ratio 0.992 attained; simulator matches the Khattak–Mikaitis GPU dumps bit for bit for A100/H100/B200 bf16 and V100 fp16):**

  Δ_blk = max((L + 2^neab − 1)·2^−F, (L−1)·2^−(F+1) + 2^−23).

  It holds one-sided for nonnegative addends and two-sided relative to Σ|x_i|. It is sharper than mine for two reasons: the addend that sets e_max is never truncated, and the normalisation loss is ≤ 2^{E−23} − q.

  | Device / path | Δ_blk |
  |---|---|
  | V100 | 4·2^−23 |
  | **A100** | **9·2^−24** (wave2 §1.4 and the B5 text should use 9·2^−24, not 11·2^−24) |
  | H100/B200 bf16 | 19·2^−25 |
  | H100 fp8 | 32·2^−13 = 3.9e-3 |
  | B200 fp8 | 35·2^−25 = 1.04e-6 |

  The fp8 rows use the formula with p_out in place of 23 and are not simulated. A subnormal or clamp-set e_max adds an absolute 5·2^−149 per block.

  The d00 test values are asserted in `verify/tc_piece_model.py`. My original, looser derivation is kept below for the record.

**OWN-INFERENCE (original, looser per-block constant):**
- Per-block relative error. For one T-FDPA block with all L+1 addends ≥ 0, the sum is at least the largest term, which is ≥ 2^{e_max} (significand ≥ 1). Each truncated term loses < 2^{e_max−F}, and the output RZ loses < 2^{−23}|d|. So

  d_exact·(1 − ε_blk) ≤ d̂ ≤ d_exact, with ε_blk = (L+1)·2^{−F} + 2^{−23}.

  If c is the largest term, L·2^{−F} replaces (L+1)·2^{−F}.

  | Device / path | ε_blk | Value |
  |---|---|---|
  | V100 | 5·2^{−23} + 2^{−23} = 6·2^{−23} | 7.15e-7 |
  | A100 | 9·2^{−24} + 2^{−23} = 11·2^{−24} | 6.56e-7 (matches wave2) |
  | H100/B200 bf16 | 17·2^{−25} + 2^{−23} = 21·2^{−25} | 6.26e-7 |
  | **H100 fp8 QGMMA** | 33·2^{−13} + 2^{−13} = 34·2^{−13} | **4.15e-3** |
  | B200 fp8 | 33·2^{−25} + 2^{−23} = 37·2^{−25} | 1.10e-6 |

- Chained over K (no promotion): the relative loss is ≤ 1 − (1 − ε_blk)^{⌈K/L⌉}.
  - H100 bf16, K = 8192: 512 blocks, ≤ 3.2e-4.
  - H100 fp8, K = 4096 without promotion: ⌈4096/32⌉ = 128 blocks, a worst case of 41%. DeepSeek measured "nearly 2%" on random data.
  - With N_C = 128 promotion: 4 blocks, ≤ 1.7e-2 per chunk, then RN fp32 across chunks.
- Two-sided bound (mixed signs, e.g. Schatten-ladder squarings):

  |d̂ − d| ≤ (L+1)·2^{e_max−F} + 2^{−23}|d̂|, with 2^{e_max} ≤ max(|c|, max_k |a_k b_k|).

  The error is relative to the largest addend, not to |d|. This is the "|a||b|" form with constant (L+1)·2^{−F} per block plus 2^{−23} per output.
- On MI300 the final RNE plus RD stages make the error two-sided even for nonnegative data. No one-sided certificate is possible there; use ε_blk ≈ L·2^{−24} + 2^{−31} + 2^{−24} (UNVERIFIED composition of the RD stages).

---

## B10. Chebyshev-filtered and block-Krylov fine phase

### B10.1 Exact-arithmetic rates (THM-B4 has gap ratio r = s_{l+1}/s_k; iterate on GᵀG or GGᵀ; 1 degree = 1 subspace step = 2 GEMMs)

- Filter on [0, a] with a = s_{l+1}². The lower end 0 is exact for a PSD Gram, so no Lanczos bound is needed there.
- Map x(λ) = 2λ/a − 1. Target x_k = 1 + 2δ with δ = s_k²/s_{l+1}² − 1 = 1/r² − 1.
- Per filter of degree d: tan θ_new ≤ tan θ_old / T_d(1 + 2δ). This is Kodali–Ramakrishnan–Motamarri, arXiv:2503.22652, Thm `accurateConv` (VERIFIED): tan∠(S^{(i+1)}, S) ≤ |C_p(λ_{n+1}) / C_p(λ_n)|·tan∠(S^{(i)}, S).
- T_d(1+2δ) = cosh(d·arccosh(1+2δ)) ≥ ½·e^{2d·asinh(√δ)}. Plain subspace iteration contracts by r² per step.

OWN-COMPUTATION. Columns: δ; Chebyshev rate per degree, arccosh(1+2δ); power rate per step, ln(1/r²); ratio of the two (the GEMM-count saving); subspace steps needed for 1e-6; Chebyshev degree needed for 1e-6.

| r | δ | Chebyshev rate | power rate | ratio | steps for 1e-6 | degree for 1e-6 |
|---|---|---|---|---|---|---|
| 0.5 | 3.0 | 2.634 | 1.386 | 1.90 | 10.0 | 5.5 |
| 0.8 | 0.5625 | 1.386 (= ln 4) | 0.446 | 3.11 | 31.0 | 10.5 |
| 0.9 | 0.2346 | 0.934 | 0.211 | 4.43 | 65.6 | 15.5 |
| 0.95 | 0.1080 | 0.646 | 0.103 | 6.30 | 134.7 | 22.5 |
| 0.98 | 0.0412 | 0.403 | 0.040 | 9.98 | 342 | 36 |

Asymptotically ratio → 2/√δ ≈ √2/√(1−r) for r → 1 (check: r = 0.98 gives 10.0). The B10 target of ≥ 1.5× is met by a wide margin at r ≥ 0.8. At N = 1024 the GEMM count is the same order, so the first filter must not exceed the old step count (see the degree rule below).

- Choosing a: Ritz values satisfy θ_j ≤ λ_j (interlacing), so setting a = θ_l (the smallest Ritz value of the l-block from the previous Rayleigh–Ritz step) gives a ≤ s_l². If a < s_{l+1}², the rate degrades gracefully to T_d(x_a(s_{l+1}²))/T_d(x_a(s_k²)). If a > s_{l+1}², it degrades to 1/T_d(x_a(s_k²)). Never divergent. (OWN-INFERENCE; this is the standard ChFSI practice of Zhou–Saad 2007 / Zhou et al. 2006, UNVERIFIED citation detail.)
- **Degree rule, ChASE** (Winkelmann–Springer–Di Napoli, ACM TOMS 2019, arXiv:1805.10121, Alg. 5, VERIFIED from PDF text):
  - t = (λ̃_a − c)/e, with c = interval centre and e = half-width.
  - |ρ| = max{|t − √(t²−1)|, |t + √(t²−1)|}.
  - deg = ⌈log(Res_a/tol) / log|ρ|⌉; deg = min(deg + degExtra, degMax), degExtra ≈ 2; round up to an even number.
  - degMax = 36 in double precision: "too large of a degree causes the filtered subspace to become rank deficient". Advice: initial degree > 20 in double when not optimising, and the initial filter at low degree.
  - Per-vector degrees save up to 20% of FLOPs. For binary32 / (1,8,7) operands a smaller cap is advisable (OWN-INFERENCE: cap at ≈ 36·(log u₃₂ / log u₆₄) ≈ 16, to be tested).
- **Scaled three-term recurrence, overflow-safe** (Zhou–Saad form, as in arXiv:2503.22652 Alg. `chebFilt`, VERIFIED):
  - Setup: e = (λ_max − λ_T)/2, c = (λ_max + λ_T)/2, σ = e/(λ_min − c), σ₁ = σ, γ = 2/σ₁.
  - Y = (σ₁/e)(H − cI)X.
  - For k = 2..p: σ₂ = 1/(γ − σ); X ← (2σ₂/e)(HY − cY) − σσ₂X; swap(X, Y); σ = σ₂.
  - For the top-SVD problem use H = −GᵀG (or flip the interval) so that the wanted end is outside [0, a].
- **Fixed-coefficient momentum = asymptotic Chebyshev** (Xu, He, De Sa, Mitliagkas, Ré, "Accelerated stochastic power iteration", AISTATS 2018, arXiv:1707.02670, VERIFIED):
  - Update W_{t+1} = A W_t − β W_{t−1} with p_{t+1}(x) = x p_t(x) − β p_{t−1}(x), p_0 = 1, p_1 = x/2 (scaled Chebyshev).
  - Rate (app. Thm): 1 − (u₁ᵀw_t)²/‖w_t‖² ≤ tan²θ₀ · 4·(2√β/(λ₁ + √(λ₁² − 4β)))^{2t} for λ₂ < 2√β. Optimal β = λ₂²/4.
  - Stable block form (`stability.tex`, VERIFIED): W̃_{t+½} = A W̃_t − β W̃_{t−1} R_t^{−1}, then W̃_{t+1} = W̃_{t+½} R_{t+1}^{−1}, with R_{t+1} from QR of W̃_{t+½} and R₁ = I. This allows a QR every step without changing the polynomial, which suits the exact-tile GEMM pipeline.

### B10.2 Block Krylov alternatives (counts are in units of "depth" q; each depth step = 2 GEMMs)

- **Chen, Epperly, Meyer, Musco, Rao**, "Does block size matter in randomized block Krylov low-rank approximation?", arXiv:2508.06486 (VERIFIED, `content.tex` Thm `LRA_gap`):
  - Setup: gap_{k→ℓ} = (σ_k² − σ_ℓ²)/σ_k², t = ⌈ℓ/b⌉.
  - Depth: q = O( (t/√gap)·log(κ_{ℓ'}/Δ_min,ℓ') + (1/√gap)·log(n/(δε)) ).
  - Total matvecs: bq = O( (ℓ/√gap)·log(…) + (b/√gap)·log(n/(δε)) ).
  - The gap-independent version is Õ(k/√ε) for any 1 ≤ b ≤ k.
  - Practice: fewest matvecs at b = 1, but the fastest wall-clock at intermediate b (b = 20 for k = 200 in their test). With exact-tile GEMMs, take b = l (the current B4 block) and depth 2–4.
- Imported result (MMM24 = Meyer–Musco–Musco SODA 2024, arXiv:2305.02535, app. F): s = O(log(nL/ε)/√gap_{k→ℓ}) when the start block is (ℓ, L)-good (VERIFIED as quoted in 2508.06486).
- The rate per depth equals the Chebyshev rate 1/T_q(1+2δ), since Rayleigh–Ritz on the Krylov space is at least as good as any degree-q polynomial (Saad 1980 SINUM 17, block-Lanczos bound with T_{q−i}(1+2γ_i), UNVERIFIED constants).
- Advantage: no a-estimate is needed. Cost: memory (q+1)·l·n, plus a QR / Rayleigh–Ritz on (q+1)l columns. For B4 with l ≤ 64 and q ≤ 4 this is ≤ 320 columns.

### B10.3 Inexact products (the noisy-filter floor)

- **ChFSI with inexact matvecs, arXiv:2503.22652** (Kodali–Ramakrishnan–Motamarri; title in v5: "Residual-based Chebyshev filtered subspace iteration for Hermitian eigenvalue problems tolerant to inexact matrix-vector products"; VERIFIED, Thm `apprxConv`):
  - Let Δ_p = (computed C_p(H)X) − C_p(H)X. Then
    tan∠_new ≤ (|C_p(λ_{n+1})| + ‖Δ_p‖csc∠) / (|C_p(λ_n)| − ‖Δ_p‖sec∠) · tan∠.
  - Necessary condition for progress: ‖Δ_p‖ < (|C_p(λ_n)| − |C_p(λ_{n+1})|)/(2√2).
  - **Floor**: ∠_∞ ≈ (γ_m η_p) / (|C_p(λ_n)| − |C_p(λ_{n+1})|), where η_p collects ‖A‖‖C_p(H)‖ times a recurrence-growth factor g¹_{p−1}. Their g-constants are products of ‖F_j‖ and very crude.
- **Fix, R-ChFSI** (Prop. + Thm `dkboundGen`, VERIFIED):
  - Run the recurrence on the residual Z_k = C_k(H)X − X C_k(Λ) instead of on Y_k:
    Z_{k+1} = a_k H Z_k + b_k Z_k + c_k Z_{k−1} + a_k R Λ_k, with Z₀ = 0, Z₁ = (σ₁/e)R, R = HX − XΛ,
    Λ_{k+1} = a_k Λ_k Λ + b_k Λ_k + c_k Λ_{k−1}, a_k = 2σ_{k+1}/e, b_k = −2σ_{k+1}c/e, c_k = −σ_kσ_{k+1}.
  - Then Y_p = Z_p + X Λ_p, and ‖Δ_k‖ ≤ (γ_m η_k)·‖R‖ ≤ 2‖H‖ γ_m η_k sin∠. **The floor disappears**: the low-precision product error scales with the residual.
  - Reported 2.1–2.7× GPU speedups with reduced precision.
  - This is the drop-in for B4's exact-tile / block-fixed-point products: filter the residual in the cheap format and add back XΛ_p in binary32.
- **Sharper propagation constant (OWN-INFERENCE, standard three-term recurrence algebra; please prove).**
  - For the unscaled recurrence Y_{k+1} = 2xY_k − Y_{k−1} + e_k, the final error is Σ_j U_{p−j−1}(x)·e_j, with U Chebyshev polynomials of the second kind.
  - On the wanted end x = 1 + 2δ: |U_m(x)| ≤ T_{m+1}(x)/√(x²−1). So relative to the signal T_p(x), the step-j error is amplified by ≤ T_{p−j}(x)/(T_p(x)·√(x²−1)) ≤ 1/(2√(δ(1+δ))) up to an O(ρ^{−j}) decay.
  - On the damped interval: |U_m| ≤ m+1.
  - Hence a per-filter noise floor ≈ (p+1)·η_GEMM / (T_p(1+2δ)·…) for the unwanted part, plus η_GEMM/(2√δ) for the wanted part.
  - This replaces Hardt–Price's 5‖E‖ ≤ ε·gap by roughly ‖E‖ ≲ ε·√δ·gap: noise tolerance worsens by only √δ, not by T_p.
  - Related: Musco–Musco–Sidford, "Stability of the Lanczos method for matrix function approximation", SODA 2018 (Chebyshev-recurrence stability lemma with O(k²) growth; UNVERIFIED constant).
- Noisy power method baselines are as in THM-B4 L4 (Hardt–Price 2014; Balcan et al. 2016). The momentum paper's "breaking-point variance" (VERIFIED wording, `convergence.tex`) shows that acceleration is lost once the noise exceeds a gap-dependent threshold. This is the stochastic analogue of the R-ChFSI floor.

---

## C6. 16-bit / 8-bit saved pre-activations for gated MLP backward

### C6.1 What production systems store

- **BF16 mixed precision (the de facto baseline): SwiGLU inputs are saved in BF16.**
  - COAT (Xi et al., ICLR 2025, arXiv:2410.19313), Table 1 (VERIFIED). Llama-style activation memory in U = B·S·H·2 bytes (BF16): "Act Func (SiLU & Multiply)" = 8U under BF16 and under TE-FP8; COAT FP8 = 4U.
  - AGoQ (arXiv:2605.00539, VERIFIED): "SiLU & Multiply activations from 12U" in Megatron-LM BF16 down to 2U at ≈ 4 bits. Footnote: "in Megatron-LM with BF16 training, RMSNorm still uses FP32".
  - So C6's (1,8,7) storage of Z = [Z_G | Z_U] is exactly standard bf16 practice. C1's binary32 storage is the conservative outlier.
- **DeepSeek-V3** (arXiv:2412.19437, VERIFIED, `content/fp8.tex` l.107–109):
  - "(2) Inputs of the SwiGLU operator in MoE. … we cache the inputs of the SwiGLU operator and recompute its output in the backward pass. These activations are also stored in FP8 with our fine-grained quantization method". The method is 1×128 tiles with an online amax scale.
  - "(1) Inputs of the Linear after the attention operator … sensitive to precision. We adopt a customized E5M6 data format", with power-of-two scales.
  - The tile layout is 1×128 in forward and 128×1 in backward.
- **COAT** (VERIFIED, `4_activation.tex`):
  - FP8 saved inputs for non-linear layers, with per-group 1×G quantization and G = 16 for activations (Appendix "Group Size Analysis": "group size = 16 achieves a good balance"). Per-tensor quantization for linear layers.
  - Warning (l.5): "GLU activation will amplify the spike in activations, resulting in significant quantization errors if not carefully handled".
- **OLMo-core MoE** (arXiv:2611.18956, VERIFIED, appendix A):
  - In SwiGLU-recompute mode it saves `up_gate_q/scales` (FP8), restores BF16 `up_gate` in backward, recomputes h = swiglu(up_gate) and uses it for the down-projection Wgrad.
  - The production recipe disables this mode.
- **Smooth-SwiGLU** (Fishman et al., ICLR 2025, arXiv:2409.12517, VERIFIED):
  - SwiGLU is quadratic in the input, so w₁/w₂ alignment under ℓ₂ regularisation produces outliers after ≈ 200B tokens and FP8 divergence.
  - This matters for any storage-error bound in C6: ‖Z‖_∞ is not O(1) late in training.
- **Few-bit backward** (Novikov et al., ICML 2023, arXiv:2202.00441, VERIFIED): stores only a k-interval index of φ'(x). Weighted-L2 error of the Swish derivative on [−10, 10]: 1/2/3/4 bits → 0.2150 / 0.0479 / 0.0170 / 0.0045. This **does not apply to gated units**: dU needs φ(Z_G) itself, not only φ'.

### C6.2 Published gradient-error analyses (first-order only, no rigorous bound found)

- **AGoQ** (Lin, Huang, Zhang, Li, Bao, Zhang, ICML 2026 submission, arXiv:2605.00539, app. "SiLU & Multiply", VERIFIED). Setup: z = x·y·σ(y), x = up, y = gate, x' = x(1+δx), y' = y(1+δy).
  - Case 1 (store the quantised inputs, recompute σ):
    - Δ∂z/∂x ≈ (σ(y) + yσ'(y))·y·δy.
    - Δ∂z/∂y ≈ xσ(y)(1 + y(1−σ(y)))δx + xσ(y)(1−σ(y))(2 + y(1−2σ(y)))·y·δy.
  - Case 2 (also cache σ with error δs) is strictly worse. Conclusion: "store only quantized inputs and recompute".
  - Measured normalised L2 gradient error at ≈ 4-bit block-128 storage: SiLU 0.051, LayerNorm 0.003, Attention 0.14–0.15 (attention is excluded from quantisation).
- No paper found with a rigorous (non-first-order) componentwise cotangent bound for 16-bit saved SwiGLU/GeGLU inputs (searched arXiv 2023–2026, ActNN/GACT/Jetfire/COAT/AGoQ line). **C6's bound would be new.**

### C6.3 Constants for the rigorous version (OWN-COMPUTATION, mpmath 30 digits)

SiLU s(y) = yσ(y):

| Quantity | Value |
|---|---|
| s'(y) | σ(y)(1 + y(1−σ(y))) |
| sup s' | **1.0998393201** at y = 2.3993572805 |
| inf s' | −0.0998393201 at y = −2.3993572805 |
| ⇒ sup \|s'\| | 1.0998393201 |
| s''(y) | σ(1−σ)(2 + y(1−2σ)) |
| sup \|s''\| | **0.5**, at y = 0 |
| max_{y>0} y(1−σ(y)) | **0.2784645428** at y = 1.2784645428 (= W(1/e)) |

Consequences for stored ŷ = y(1+δ), |δ| ≤ u = 2^{−8} (RN to (1,8,7)):
- Conditioning: κ_s(y) = |y s'(y)/s(y)| = |1 + y(1−σ(y))|, which is ≤ 1.2785 for y ≥ 0 and grows like |1+y| for y < 0.
- Absolute: |s(ŷ) − s(y)| ≤ 1.0999·|y|·u and |s'(ŷ) − s'(y)| ≤ 0.5·|y|·u (mean value theorem, exact).

Softcap φ(y) = c·tanh(y/c):
- φ' = sech²(y/c) ≤ 1.
- |φ''| = (2/c)·sech²·|tanh|, with sup = 4/(3√3 c) = **0.7698003589/c**, at y/c = 0.6584789485.

Bilinear cotangents with h = φ(Z_G) ⊙ Z_U and saved Ẑ = Z(1+Δ):
- Ū = h̄ ⊙ φ(Ẑ_G): absolute error ≤ |h̄|·sup|φ'|·|Z_G|·u.
- Ḡ = h̄ ⊙ Ẑ_U ⊙ φ'(Ẑ_G): error ≤ |h̄|·(|Z_U|·sup|φ''|·|Z_G| + sup|φ'|·|Z_U|)·u + O(u²).
- These feed the weight cotangents through one GEMM each, so the C1 engine-mode bound picks up an additive O(u_bf16) term that does not depend on the contraction length.

---

## Sources (arXiv TeX unless noted)
- [MMA-Sim arXiv:2511.10909](https://arxiv.org/abs/2511.10909)
- [Khattak–Mikaitis, Accurate models of NVIDIA tensor cores, arXiv:2512.07004](https://arxiv.org/abs/2512.07004)
- [Khattak–Mikaitis–Graziani, Accurate models of AMD matrix cores, arXiv:2609.14845](https://arxiv.org/abs/2609.14845)
- [DeepSeek-V3 technical report, arXiv:2412.19437](https://arxiv.org/abs/2412.19437)
- [Fasi–Higham–Lopez–Mary–Mikaitis, multiword MM on tensor cores (MIMS eprint PDF)](https://eprints.maths.manchester.ac.uk/2846/1/fhlm22.pdf)
- [Blanchard et al. block FMA (HAL record; PDF unreachable)](https://hal.archives-ouvertes.fr/hal-02491076)
- [R-ChFSI, arXiv:2503.22652](https://arxiv.org/abs/2503.22652)
- [ChASE, arXiv:1805.10121](https://arxiv.org/abs/1805.10121)
- [Accelerated stochastic power iteration, arXiv:1707.02670](https://arxiv.org/abs/1707.02670)
- [Does block size matter, arXiv:2508.06486](https://arxiv.org/abs/2508.06486)
- [Single-vector Krylov, arXiv:2305.02535](https://arxiv.org/abs/2305.02535)
- [COAT, arXiv:2410.19313](https://arxiv.org/abs/2410.19313)
- [Smooth-SwiGLU, arXiv:2409.12517](https://arxiv.org/abs/2409.12517)
- [Few-bit backward, arXiv:2202.00441](https://arxiv.org/abs/2202.00441)
- [AGoQ, arXiv:2605.00539](https://arxiv.org/abs/2605.00539)
- [OLMo-core MoE, arXiv:2611.18956](https://arxiv.org/abs/2611.18956)
- [Low-precision flash-attention failure (biased rounding), arXiv:2510.04212](https://arxiv.org/abs/2510.04212). Side note for B9: biased (same-sign) rounding errors drive a loss explosion. This is independent evidence that bias, not variance, is the hazard under directed rounding.
