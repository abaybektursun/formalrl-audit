# Literature wave 5: B14 (R-ChFSI), B16 (a-posteriori certificates), C7 (small-bucket E2M1 adjoint)

Scout for `math-swarm-2-minimax-bilinear`, 2026-12-03. Labels:
- VERIFIED: read in the source text (arXiv HTML, or PDF text extracted locally).
- SUMMARY: seen only through a fetch-tool summary of the part of the page that was not read verbatim.
- OWN: my own derivation or inference. It still needs a proof or test.

Earlier waves already cover R-ChFSI basics (wave 3 §B10.3), its production use in arXiv:2605.30128 (wave 4 §B12.2),
Rump BIT 2011/2006 and the vDHV probabilistic bounds (wave 2), and DeepGEMM's fp8 chain (wave 4). This wave adds the exact
hypotheses, the cost model and the parts of the problem statements they contradict.

---

## A. B14: R-ChFSI (arXiv:2503.22652v5, Kodali–Ramakrishnan–Motamarri, "Residual-based Chebyshev filtered subspace iteration", CPC submission)

### A.1 Recurrence (VERIFIED, Eq. 10–12, Prop. 3.3, Alg. 3)

Setup:
- e = (λmax − λT)/2, c = (λmax + λT)/2, σ1 = e/(λmin − c), σ_{k+1} = 1/(2/σ1 − σ_k).
- a_k = 2σ_{k+1}/e, b_k = −2σ_{k+1}c/e, c_k = −σ_kσ_{k+1}.
- R = HX − XΛ, Z_k = C_k(H)X − X C_k(Λ), Λ_k = C_k(Λ).

Recurrence:
```
Z_0 = 0,  Z_1 = (σ1/e) R
Λ_0 = I,  Λ_1 = (σ1/e)(Λ − cI)
Z_{k+1} = a_k H Z_k + b_k Z_k + c_k Z_{k−1} + a_k R Λ_k
Λ_{k+1} = a_k Λ_k Λ + b_k Λ_k + c_k Λ_{k−1}
Y_p = Z_p + X Λ_p                      (add-back; generalized form: Y_p = D⁻¹ Z_p + X Λ_p)
```

- Λ is diag(Ritz values) in the paper, so the Λ recurrence is O(k) scalars.
- The paper's symbols are not fully consistent between Eq. 11 (D H D⁻¹), Eq. 13 and Alg. 3 (A D⁻¹ R_Y). Implement from the
  standard form above.
- **OWN:** the identity C_k(H)X = X C_k(Λ) + Z_k holds exactly for *any* k×k Λ, with R := HX − XΛ. Proof: HY_k = HZ_k + (XΛ + R)Λ_k,
  and Λ commutes with Λ_k. So Λ = XᵀHX (full, symmetric) also works, and no eigendecomposition is needed inside the filter.
  The Rayleigh quotient is still needed so that ‖R‖ = O(sin θ) (see A.3).
- No orthonormalization between degrees. Rayleigh–Ritz (RR) runs once per filter cycle, on the non-orthogonal filtered block.

### A.2 Precision split

- VERIFIED, v5 §4: "we store RX and RY in FP32 and the computation of AD⁻¹RY is done using FP32 arithmetic".
  - TF32 variant: the same with TF32 tensor cores.
  - TF32B variant: halo exchange in BF16.
  - "using BF16 arithmetic does not provide any noticeable performance improvement during the filtering step and instead
    slows down the convergence."
- **Not stated in v5:** the precision of R, the add-back XΛ_p, the Λ_k recurrence, and RR.
- VERIFIED in the production paper arXiv:2605.30128 (wave 4): R = HX − MXΛ and the Λ_k recurrence stay in **FP64**, "ensuring
  that the R-ChFSI convergence bound holds". RR is split: Y Q_offdiag in FP32, Y Q_diag in FP64.

### A.3 Theorems and their hypotheses (VERIFIED unless marked)

- **Thm 2.2 (exact arithmetic):** tan∠(S⁺, S) ≤ |C_p(λ_{n+1})/C_p(λ_n)|·tan∠(S, S).
- **Thm 3.1 (inexact products):** tan∠⁺ ≤ (|C_p(λ_{n+1})| + ‖Δ_p‖csc θ)/(|C_p(λ_n)| − ‖Δ_p‖sec θ)·tan θ.
  - Necessary condition for progress: ‖Δ_p‖ < (|C_p(λ_n)| − |C_p(λ_{n+1})|)/(2√2).
  - Plain ChFSI floor (Eq. 9): θ_∞ ≈ (γ_m η_p + ζη̃_p)/(|C_p(λ_n)| − |C_p(λ_{n+1})|).
- **Thm 3.4 (R-ChFSI):** ‖Δ_k‖ ≤ (γ_m η_k + ζη̃_k)·‖R‖, k = 0..p, with no additive term.
  - η_k = 2f_k‖B^{1/2}‖‖D⁻¹‖²‖D‖‖A‖‖D⁻¹B‖ g¹_{k−1} g⁰_{k−1} (App. C).
  - The g-factors are products and sums of ‖F_j‖, so they are crude (SUMMARY).
  - γ_m = m²ε/(1 − mε) for dense matrices (Lemma A.1, SUMMARY). This is a deterministic, normwise model.
- **Lemma A.4:** ‖R‖ ≤ 2‖H‖ sin θ. The proof uses ‖R‖ = ‖(I − XX†)HX‖, which needs X†R = 0, i.e. X†HX = Λ (Rayleigh quotient).
- **Thm 3.5 (progress condition):** |C_p(λ_n)| − |C_p(λ_{n+1})| > 2‖H‖(γ_m η_p + ζη̃_p)(1 + tan θ).
  - Once it holds at i0, it holds for all i > i0. The induction is not written out.
  - Precision therefore enters as a **condition** (a threshold on γ_m relative to the filter gain), not as a floor.
- **Hypotheses, as stated or used:**
  - X is (B-)orthonormal from RR.
  - S ∩ S⊥ = {0}.
  - Λ = Rayleigh quotient.
  - **R is exact.** The analysis never includes the error of forming R, and the paper says nothing about the precision R needs.

### A.4 Measured (VERIFIED unless marked)

- **Dense test:** m = 1000, n = 10, p = 8, κ ≈ 203. With perturbed products, ChFSI stagnates at O(ε) and R-ChFSI reaches machine
  precision. With a generalized-problem inverse error ζ = 1e-2, R-ChFSI reaches only 6e-8 after 100 iterations (Eq. 5 is
  marginal there).
- **DFT-FE on Aurora (Intel GPU Max):** 1.7M–85.8M DoF, 3000–13500 eigenpairs, target residual 1e-8.
  - Filter speedup vs FP64 R-ChFSI: up to 1.8× (TF32) and 2.6× (TF32B), real case. Complex case: 2.3× / 2.7× (SUMMARY).
  - Full eigensolver: 1.6× / 2.0× real, 1.9× / 2.1× complex (SUMMARY for complex).
  - Remark 4.1: the filter SpMM is bandwidth-bound. The 2× data-volume bound for FP32 gives a measured 1.5–1.8×.
- **Degree p:** speedups are reported for p = 40, 60, 80.
  - p = 20 did not converge within the time limit.
  - At p = 100 and 120, "numerical instabilities" appeared, attributed to violating Eq. 5.
  - No rule for choosing p is given.

### A.5 Related work (VERIFIED headers; content mostly SUMMARY)

- arXiv:2602.23778 (Terao–Ozaki–Imamura–Ogita, 2026): Ogita–Aishima-type refinement of k eigenvectors.
  - Iteration: W = AX̂, V = Ĥᵀ(W − X̂D̃).
  - Converges linearly under a separation condition, ε ≤ min(√(gap/(2η k‖A‖)), …) with η < 7.
  - All experiments are in double. A low-precision-product variant is explicitly "left for future work", so it gives no u_low
    floor result.
- arXiv:2505.00281 (Xu–Zhang–Chen–Saad–Xi, OFRR): FP16 matvecs, B = VᵀW and M = VᵀV in FP32, pencil solved in FP64.
  - "half-double" error is ≈ 1e-4, so there is a u_low-level floor when no residual form is used.
  - No accuracy-vs-u theorem.
- arXiv:1806.01036 (BEAST mixed precision): switch fp32 → fp64 at residual 1e-5 / 1e-4 (wave 4).
- ChASE: no mixed-precision residual-switch rule found.

### A.6 Consequences for B14 (OWN, checked against the hypotheses above)

1. **The floor moves; it does not disappear.**
   - The product error becomes ∝ ‖R‖ only if R is formed with relative error δ_R ≪ sin θ·(gap-scale).
   - Forming R = Gᵀ(GX) − XΛ in the exact-tile model with S slices has error ≈ δ_A(S)‖G‖‖X‖. That is an additive term that
     re-creates the floor ≈ δ_A(S_R)/(1 − ρ) with S_R = the slice count used for R.
   - So "S = 3 everywhere" is **not** what the theorem supports.
   - Supported split: S = 3 for the 2p filter products on Z; S_R = S_tol (4–5) or binary64 for the 2 products forming R once per
     cycle; Λ_k and the add-back in binary32 or binary64. Production practice keeps R and Λ_k in FP64.
2. **Z must carry its own scale.**
   - The block-fixed-point (BFP) scale of the Z operand must be recomputed from Z (per tile or per column) at every degree.
   - If Z is quantized on X's exponent grid, the error is ∝ ‖X‖ and the floor returns.
   - The G-slice truncation error ΔG·Z is already ∝ ‖Z‖.
3. **Other floors that remain:**
   - Storage of X and the add-back XΛ_p in binary32: about u32 = 6e-8 per cycle. This is below the 1e-6 target.
   - The RR / CholeskyQR precision.
4. **Per-degree RR is incompatible as written.**
   - R-ChFSI assumes one base (X, Λ) per cycle, with RR at cycle end. THM-B10 rotates the pair (X_{j−1}, X_j) by RR at
     *every* degree.
   - So B14 needs either (a) per-cycle RR with a short cycle d, or (b) a re-derived residual form for rotated pairs.
   - B10's own argument applies to (a): plain ChFSI amplifies the u32 top-direction contamination of column k by
     ≈ κ_top^{2d}. Bound d by κ_top^{2d}·u_Z < 1, where u_Z is the precision of the Z block.
   - Right-scaling by the diagonal Λ_k commutes with H, so per-column normalisation Ẑ_k = Z_kΛ_k⁻¹ is exact. It keeps the
     columns at O(1) magnitude but does not remove the contamination effect.
5. **Slice-pair cost model** (one cycle of degree d; each product = G and Gᵀ; S(S+1)/2 slice-pairs per product):
   - R-ChFSI: 2d·6 + 2·S_R(S_R+1)/2. Plain filter at S_tol: 2d·S_tol(S_tol+1)/2.
   - Ratio at S_tol = S_R = 4: d = 4 → 1.18, d = 6 → 1.30, d = 8 → 1.38.
   - Ratio at S_tol = S_R = 5: d = 2 → 1.11, d = 3 → 1.36, d = 4 → 1.54, d = 8 → 1.90.
   - So the ≥ 1.3× target needs d ≥ 6 (when S_tol = 4) or d ≥ 3 (when S_tol = 5).
   - Against B12's adaptive S_t, the gain only appears in the last cycles, where S_t has reached S_tol.

---

## B. B16: rigorous a-posteriori bounds

### B.1 Collatz–Wielandt upper bounds (VERIFIED, Rump, "Entrywise lower and upper bounds for the Perron vector", LAA preprint 2022, Ru22.pdf)

- Eq. (1): for x > 0, min_i (Ax)_i/x_i ≤ ρ(A) ≤ max_i (Ax)_i/x_i.
- Under x^{(r+1)} = Ax^{(r)}: α_0 ≤ α_1 ≤ … ≤ ρ ≤ … ≤ β_1 ≤ β_0.
- Table 1 (3×3 example, x0 = 1): gap δ = β − α of 0.023, 0.0064, 0.0021, 0.00057 after r = 3, 5, 7, 9.
- Thm 1 gives entrywise Perron-vector bounds when δ < x_k A_ik. B16 does not need these.
- OWN, elementary: the upper bound needs no irreducibility, since ρ(A) ≤ ‖D⁻¹AD‖_∞ with D = diag(x) for any A ≥ 0, x > 0.
- Rump BIT 2011 (wave 2): ‖B‖₂² ≤ max_i (Bᵀ(Bx))_i/x_i. It improves monotonically and costs two nonnegative matvecs per step.
- **Practical form (OWN):**
  - ‖ |A||B| ‖₂² ≤ max_i (|B|ᵀ|A|ᵀ|A||B|x)_i/x_i, using 4 nonnegative matvecs, O(mk + kn) each, without forming |A||B|.
  - ‖E‖₂ ≤ ‖ |E| ‖₂ ≤ (max_i (|E|ᵀ|E|x)_i/x_i)^{1/2}.
  - For E = rn_bf16(X) − X with X in binary32, every entry of E is exactly representable in binary32/64, so this bound is rigorous
    up to the matvec rounding only.

### B.2 Rigour in round-to-nearest without directed rounding

- Jeannerod–Rump, "Improved error bounds for inner products in floating-point arithmetic", SIMAX 34(2) 2013, DOI
  10.1137/120894488. VERIFIED-SECONDARY: abstract and snippets; full text refused (403).
  - Statement: |fl(xᵀy) − xᵀy| ≤ n·u·|x|ᵀ|y| for any evaluation order under RN with no underflow or overflow. There is no O(u²) term
    and no restriction on n (the restriction-free claim comes from the snippet).
  - Matrix form: |Ĉ − AB| ≤ nu|A||B|.
- **Certificate recipe (OWN):**
  - For nonnegative data, xᵀy ≤ fl(xᵀy)/(1 − nu).
  - So β_rig = max_i fl(fl(y_i)/x_i)·(1 + u)/∏_j(1 − n_j u) over the chain of matvecs, plus an underflow term n·η if tiny entries
    occur.
  - In binary64 with n ≤ 32768 and 4 matvecs, the inflation is 1 + 1.5e-11. That cost is nothing.
  - The tensor-core truncation model (wave 2, Khattak–Mikaitis) matters only for the GEMMs being certified, not for the binary64
    certificate matvecs.
- Carson–Ma–Shao, arXiv:2610.35420 (2026): uses γ_n = (1−u)^{−n} − 1, which needs no nu < 1 condition, and γ_k + γ_j + γ_kγ_j = γ_{k+j}.
  Thm 1: (1−u)^{−n} − 1 < 2nu if u ≤ 1/6 and nu ≤ 1. It has a modular "local kernel bound" interface (VERIFIED partial). That fits a
  B16 per-stage plug-in design.

### B.3 Polar certificates

- **Rump–Ogita, "Verified error bounds for matrix decompositions" (RuOg24a.pdf, preprint; VERIFIED from PDF text):**
  - §7: polar bounds come from a verified SVD inclusion (Q = UV*, P = VΣV*). This needs an O(Pp²) verified SVD with error-free
    dot products, which is too heavy for B16.
  - Lemma 5.1 (from their ref. [34]): α := ‖I − X*X‖, δ := ‖X − Y‖, and V an n-dimensional subspace containing the columns of Y. Then
    there exists Q with Q*Q = I spanning V and ‖Q − X‖ ≤ α + √2δ. "The bound is sharp", and it stays true even for α > 1.
  - Table 6/9 sensitivities show orthogonal factors grow ∝ cond(A) while R and Σ stay ≈ 5e-16.
- **Cheap a-posteriori certificate (OWN, elementary):**
  - ‖X − polar(X)‖₂ = max_i |σ_i − 1| ≤ α/(1 + √(1 − α)) ≤ α, with α a rigorous Collatz/Frobenius bound on ‖I − XᵀX‖₂.
  - This certifies the orthogonality defect with no calibrated α or ω.
  - The forward error against polar(A) still needs a conditioning term: real square κ = 2/(σ_n + σ_{n−1}), rectangular 1/σ_n
    (Higham FM Thm 8.9, wave 1). That requires B5's certified σ_min lower bound.
- No paper found with a floating-point (bf16/fp8) rounding analysis of Newton–Schulz or Polar Express.
  - arXiv:2608.04607 (Do–Dereich–Jentzen, 2026): its error analysis is stochastic-optimisation (mini-batch) only, per the abstract.
    The full text was not readable.
  - Nakatsukasa–Higham 2012: NS is backward stable only for ‖X0‖₂ safely < √3 (wave 1).

### B.4 Effective accumulation constant at run time: no rigorous method exists

- **V-ABFT, arXiv:2602.08043 (2026), VERIFIED Eq. 23–25:**
  - Runtime checksum threshold, with μ, σ the per-row and per-column means and standard deviations:
    T = e_max·( N|μ_A|Σ_k|μ_Bk| + c_σ√(Nμ_A²Σσ_Bk² + N²σ_A²Σμ_Bk²) + c_σ√N σ_A√(Σσ_Bk²) ).
  - σ² ≤ (m − μ)(μ − l) from max, min and mean, so the cost is O(n). c_σ = 2.5.
  - e_max is calibrated: measured 2.6–7.1u for GPU FP32/FP64 and ≈ 2u for GPU BF16/FP16 outputs.
  - Threshold/actual ratio: 7–20× (FP32/FP64), 48–158× (BF16), against A-ABFT's 160–4200×.
  - It is explicitly an "engineering threshold", not a bound.
  - The mean term N|μ| grows **linearly**, so nonzero-mean data gets no √N relief.
  - Quote: "Online (Fused Kernel) ABFT performs verification before quantization while the result is still in the FP32
    accumulator".
- **Bhola–Duraisamy, arXiv:2404.12556 (v3 2026), VERIFIED Thm 5:**
  - |θ_n| ≤ exp(t + n|μ̂|) − 1, with μ̂ = E log(1+δ) entering linearly and σ̂² under √ in t.
  - OWN: for truncation (RZ, the tensor-core alignment), μ̂ ≈ −u/2, so the constant is ≈ nu/2 with no √n. This is consistent
    with wave 2's warning.
  - The moments come from a model, not from run-time data.
- **Bhola–Duraisamy, arXiv:2411.18747 (tensor-core MPFMA bounds, SUMMARY):** observed GEMM error is ≈ 10³–10⁴× below the
  deterministic bound (m = 2¹⁰, n = 8, fp16 in, H100).
- **Hallman–Ipsen, Numer. Math. 155 (2023), arXiv:2203.15928, VERIFIED Thm 2.4:**
  - |e_n| ≤ λ_h u Σ_{k≥2}|s_k| with exact partial sums, λ_h = (1+u)^h.
  - Remark 2.5 cites |e_n| ≤ uΣ|ŝ_k| with **computed** partial sums. That bound is a-posteriori and evaluable.
  - Probabilistic version (SUMMARY): u√(2ln(2/δ))(1+φ)√(Σs_k²).
- **OWN conclusion:**
  - What can be measured rigorously at run time is the norm-ratio factor ‖|A||B|‖₂/(‖A‖‖B‖) (worst case m, often O(1)), via
    B.1–B.2.
  - The per-entry rounding constant in |fl(AB) − AB| ≤ c·u·|A||B| cannot be measured rigorously short of recomputing AB exactly.
    It must stay a priori: γ_K, or the one-sided block-truncation constant of waves 2–4.
  - Probing E·v = fl(AB)v − A(Bv) in binary64 gives a rigorous **lower** bound on ‖E‖, and only a probabilistic upper bound
    (vDHV, failure probability ε).
  - So B16's "replace worst-case α by a run-time bound" is rigorous only if α denotes the |·|-norm ratio.

---

## C. C7: small-bucket and single-read E2M1 adjoint

### C.1 Recompute-plus-gradient while the operand is resident

- **CCE, Wijmans et al., ICLR 2025, arXiv:2411.09009v2, VERIFIED Alg. 3:**
  - For each (token block n, vocab block v): A_nv = Σ_d C_{v,d}ᵀE_{n,d} (recomputed on chip), S = exp(A − LSE_n), skip if all S < ε,
    then for each d-block: ∇E_{n,d} += S'C_{v,d}, ∇C_{v,d} += S'ᵀE_{n,d}.
  - The classifier tile is streamed twice per (n, v) (recompute, then gradient). The second read is a cache hit, which is the same
    structure as C1's double read.
  - Updates are lock-protected bf16 accumulations in global memory, so the order is not fixed.
  - ε = 2^-12: "a 3.5x speedup without loss of precision". Recompute costs +45 ms, which is "more than offset" (SUMMARY).
  - Gemma-2-2B gradient: 1163 MB / 100 ms vs Liger loss+gradient 1474 MB / 304 ms.
- **DASH, arXiv:2601.21824 (ICLR 2026), VERIFIED:**
  - FA3 deterministic backward loses "up to 37.9%" throughput (H800). The cause: "a direct conflict between the tile scheduling and
    a rigid, pre-determined accumulation order".
  - dK/dV are owner-reduced in registers. dQ needs a cross-tile reduction.
  - Shift schedule: SM i processes KV blocks (i, i+1, …, n−1, 0, …, i−1). It recovers up to 1.28×, but regresses at 16k (remote-L2
    latency).
- **SonicMoE, arXiv:2512.14080 (ICLR 2026):**
  - It caches X and the pre-activation H, "does not need any GEMM recomputation".
  - The dH kernel computes dA' = dO·W2ᵀ with dO gathered in the load, and fuses dSwiGLU and dS = ⟨dA', A⟩ in the epilogue
    (SUMMARY).
  - M tile is 128. Token rounding to tile multiples gives +6.1–11.8% backward TFLOPS at 128–256 experts (SUMMARY).
  - MXFP4 is future work.
- **No source fuses the forward recompute X·W with the dgrad Ȳ·Wᵀ in one weight stream for low-bit MoE weights.**
  - NeMo AutoModel's MXFP4 grouped GEMM "re-dequantizes in backward instead of saving the dequantized tensor", with separate
    passes (VERIFIED doc).

### C.2 Tiny-M register paths

- **KTransformers, SOSP'25 (VERIFIED, PDF text §4):**
  - The AVX-512 kernel is "fully compatible with the AMX memory layout". It beats AMX "when ARI is four or fewer tokens per
    expert".
  - Hybrid dispatch: up to 1.20× decode vs pure AMX and 10.81× prefill vs pure AVX-512.
  - Int4 is "packed into Int8-sized blocks and unpacked using SIMD intrinsics".
  - Weights are split into L2-fitting blocks. Inputs are loaded once from L3, weights once from DRAM.
  - Gate/Up are merged across experts, so MoE runs as "two fused batches".
  - Throughput: AMX kernel 21.3 TFLOPS per socket (3.98× oneDNN). oneDNN AMX 5.4 vs AVX-512 1.8 TFLOPS.
- **ReSET, arXiv:2606.13233 (2026), VERIFIED intro, kernel SUMMARY:**
  - Tensor-core M tile of 128 gives < 6.25% occupancy at M ≤ 8.
  - CUDA-core NVFP4 GEMV: the weight tile is streamed once and reused for all M tokens, 2 accumulator chains per thread,
    cvt e2m1x2→f16x2 in registers, no shared-memory staging or barriers.
  - 1.57–2.49× vs vLLM-CUTLASS at M = 1–8 (B200).
  - Dispatch: CUDA cores at M ≤ 2, tensor cores at M ≥ 128, measured in between.
  - Latencies (Table 11, down_proj 5120×25600): 15.0 µs at M = 1, 27.5 µs at M = 4, 58.3 µs at M = 8.

### C.3 Grouped-GEMM fixed overheads (VERIFIED docs unless marked)

- **TensorRT-LLM "MoE as dense GEMM" (B200, NVFP4):**
  - At ≤ 32 tokens, "Fixed overheads dominate". At 32–320 tokens the kernels are memory-bound.
  - AI_FC1 ≈ 4M; the empirical crossover is M ≈ 336.
  - Grouped-path latencies (SUMMARY table): 26.8 µs (1 token), 117 µs (32), 141.7 µs (64). The dense path has a fixed weight-load
    cost of ≈ 145 µs.
- **cuDNN grouped GEMM + dGLU (SM100):**
  - The dGLU epilogue is fused into the block-scaled dgrad and uses the saved forward C.
  - Per-expert M is aligned to 256, with tiles (128|256) × 256. A 1-row bucket costs a full 256-row tile.
- **DeepGEMM:**
  - Contiguous layout: expert segments are aligned to the M block.
  - Masked layout: for CUDA-graph decode.
  - A K-grouped kernel handles the weight backward.

### C.4 Consequences for C7 (OWN)

- The N_r ≤ 16 no-staging path matches KTransformers and ReSET:
  - Decode nibbles in registers with a 16-entry LUT in one zmm (vpermb or vpshufb).
  - Reuse each decoded weight vector across all N_r ≤ 16 rows. N_r accumulators fit in the 32 zmm registers.
  - Use the *same packed layout* as the staged path, so the dispatch is a pure function of N_r.
- The single-read fused stream (recompute Z = XW on a panel, then the elementwise Z̄ step, then X̄ += Z̄ Wᵀ on the same panel) is
  the CCE / FA-backward pattern.
  - X̄ becomes a cross-panel reduction. To keep C5's bit identity, give each thread a fixed panel order (DASH-style cyclic shift)
    or reduce the partials with a fixed tree.
  - DASH's 37.9% shows how expensive an order/schedule mismatch is.
  - A panel W[:, j-block] of d_in × 64 at 5 bits/weight is 160 KiB at d_in = 4096. It fits in L2, but not twice per core alongside
    the Z̄ tile.

---

## Sources

- [R-ChFSI arXiv:2503.22652v5](https://arxiv.org/html/2503.22652v5); [exascale DFT R-ChFSI arXiv:2605.30128](https://arxiv.org/abs/2605.30128)
- [Terao et al. arXiv:2602.23778](https://arxiv.org/abs/2602.23778); [OFRR arXiv:2505.00281](https://arxiv.org/abs/2505.00281); [BEAST mixed precision arXiv:1806.01036](https://arxiv.org/abs/1806.01036)
- [Rump, Perron vector bounds (Ru22.pdf)](https://www.tuhh.de/ti3/paper/rump/Ru22.pdf); [Rump–Ogita, verified decompositions (RuOg24a.pdf)](https://www.tuhh.de/ti3/paper/rump/RuOg24a.pdf); [Rump BIT 2011 (Ru10a.pdf)](https://www.tuhh.de/ti3/paper/rump/Ru10a.pdf)
- [Jeannerod–Rump SIMAX 2013](https://epubs.siam.org/doi/abs/10.1137/120894488); [Carson–Ma–Shao arXiv:2610.35420](https://arxiv.org/abs/2610.35420)
- [V-ABFT arXiv:2602.08043](https://arxiv.org/abs/2602.08043); [Bhola–Duraisamy arXiv:2404.12556](https://arxiv.org/abs/2404.12556); [Bhola–Duraisamy arXiv:2411.18747](https://arxiv.org/abs/2411.18747); [Hallman–Ipsen arXiv:2203.15928](https://arxiv.org/abs/2203.15928); [MUON error analysis arXiv:2608.04607](https://arxiv.org/abs/2608.04607)
- [CCE arXiv:2411.09009](https://arxiv.org/html/2411.09009v2); [DASH arXiv:2601.21824](https://arxiv.org/html/2601.21824); [SonicMoE arXiv:2512.14080](https://arxiv.org/html/2512.14080v1)
- [KTransformers SOSP'25](https://madsys.cs.tsinghua.edu.cn/publication/ktransformers-unleashing-the-full-potential-of-cpu/gpu-hybrid-inference-for-moe-models/SOSP25-chen.pdf); [ReSET arXiv:2606.13233](https://arxiv.org/html/2606.13233)
- [TensorRT-LLM MoE as dense GEMM](https://nvidia.github.io/TensorRT-LLM/1.3.0rc29/blogs/tech_blog/blog24_MoE_as_Dense_GEMM.html); [cuDNN grouped GEMM dGLU](https://docs.nvidia.com/cudnn/fe-oss-apis/gemm_fusions/grouped_gemm_dglu.md); [NeMo MXFP4](https://docs.nvidia.com/nemo/automodel/nemo-automodel/nemo_automodel/components/quantization/mxfp4.md); [DeepGEMM](https://github.com/deepseek-ai/DeepGEMM)

Could not read: Jeannerod–Rump full text (core.ac.uk 403); KTransformers numbers beyond the PDF text; the full text of
arXiv:2608.04607 (HTML 404); the Ozaki–Ogita–Oishi NLAA 2016 a-posteriori validation paper (not located).
