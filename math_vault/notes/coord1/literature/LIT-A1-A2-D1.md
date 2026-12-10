# LIT-A1-A2-D1 — literature check for coord1 theorems A1, A2, D1

Scout: `lit-scout` (coord1). Fetch date of every FETCHED item: 2026-12-03. Not a survey: only items that cite, prove,
refute or sharpen the claims in `notes/coord1/BRIEF_COMMON.md` §1–§3.

## 0. How to read this file

**Source flags**

| Flag | Meaning |
|---|---|
| FETCHED | I read the source text this session (local copy under `scratch/coord1/lit-scout/dl/<name>/`). Text in "double quotes" is verbatim. |
| FETCHED-ABS | Only the abstract / landing page was read. |
| FETCHED-PDF | Read through my crude stdlib PDF text extractor: prose is verbatim, **formulas are garbled and were reconstructed by me**; check the original before quoting a formula. |
| SEARCH | Seen only in a search-engine summary; not opened. Treat as unverified. |
| RECALLED | From memory, unverified this session. |

**Status flags for my own remarks** (never from the literature): OWN-PROVED (elementary proof given here, not
machine-checked), OWN-CHECKED (float64 spot check, fixed seed, by `scratch/coord1/lit-scout/bin/check_own.py`; inputs
and observed numbers are stated next to each use; this is a sanity check, not a theorem test), OWN-CONJECTURED
(untested).

Code citations are to the `main` branch as served by raw.githubusercontent.com on the fetch date. I did not record commit
hashes: pin a commit before citing a line in a theorem document.

Bibliographic details: titles, authors, DOIs and arXiv identifiers were read from the fetched pages unless marked.
Journal volume, issue and page numbers that the fetched page did not show are from memory; verify them before they go
into a reference list.

---

## 1. Findings that change or sharpen the coord1 claims

1. **The rectangle identity and the 4-term chunk-boundary decomposition are already implemented in the official Mamba-2
   Triton backward** (`_chunk_scan_bwd_ddAcs_stable_kernel`, `_chunk_state_bwd_db_kernel`, `_chunk_scan_bwd_dc_kernel`,
   `_state_passing_bwd_kernel`). The "plain autodiff" form `Sbar = rowsum − colsum`, then reverse cumsum, is in the same
   repository, commented as numerically unstable and kept "for reference". The paper's only trace is one acknowledgment
   sentence. I found no paper that states the identity, proves it, or gives a rounding bound. Novelty for A1 is therefore
   the proof, the rounding analysis and the bf16-engine interplay, not the formula. (§2.4)
2. **The costate form `abar_t = gamma_t <Lam_t, H_{t-1}>` is the textbook adjoint of a recurrence** (Johnson's MIT notes,
   eq. (2); Maclaurin et al. 2015 Alg. 2 for a scalar decay; Xu et al. 2025 Prop. 2 for SSMs). Cite, do not claim. (§2.4)
3. **No published scheme uses fewer than 3 low-precision products for two generic 2-slice operands, and I found no
   lower bound either.** Every source gives 4 (full) or 3 (drop the low×low term): Markidis 4 → Ootomo–Yokota 3;
   Ozaki-I `d^2` → fast mode `d(d+1)/2`; Ozaki-II table "2 slices → 3 multiplications". The brief's "Ozaki-2" with an
   elementwise floating-point split is the Ootomo–Yokota 3-term correction, not Ozaki's shared-exponent scheme. (§2.1)
4. **The brief's engine model ("binary32 accumulate, round to nearest") matches x86 only.** Arm `BFDOT` with
   `FPCR.EBF=0` uses round-to-odd and flushes subnormals; NVIDIA tensor cores accumulate with round-toward-zero in an
   un-normalised accumulator. Products of two bf16 values are exact on all three. Bounds stated with `u32 = 2^-24` need
   `2 u32` per accumulation step to cover Arm and NVIDIA. (§2.2)
5. **Cumsum-difference `L = exp(S_i − S_j)` is documented as unstable** by the Mamba-2 authors (blog: NaNs "even with
   FP32"; NeurIPS 2026 poster: "monotonicity violations and catastrophic cancellation ... observed in real pretraining").
   The production kernels still use a chunk-local fp32 difference clamped at 0. (§2.3)
6. **A2: retaining only chunk-boundary states is published practice** (GLA, TFLA), and Mamba-1/-2 go further and store
   no states at all (recompute). Exact reversal instead of storage is ruled out for decaying recurrences by
   MacKay et al. 2018 and Maclaurin et al. 2015: `log2(1/gamma)` bits per unit per step must be stored. (§3)
7. **D1: the single-pass KL monoid is published** (StreamKL, arXiv:2606.20005, five scalars, split-K merge associative,
   two-pass backward; NVIDIA `flash_kd`, forward only). Neither mentions JSD or any other divergence. (§4.5)
8. **D1: no citable local (bounded-interval) Levi-Civita / Anselone–Korevaar theorem was found.** All fetched statements
   are global (R, R^d, groups, semigroups) except a half-line result of Anselone–Korevaar that I have only second-hand.
   A short in-house proof for smooth `f` is sketched in §4.6. (§4.6)
9. **D1: an impossibility theorem must fix `k` independently of `M` and assume regularity of `T`.** For fixed `M` a
   continuous exact sum-decomposition always exists with latent dimension `O(M)` (Wagstaff et al.; Tabaghi–Wang `2DN`).
   No lower bound for a specific function such as JSD exists in that literature. (§4.7)
10. **D1: the sketching lower bounds (Guha–Indyk–McGregor) are about a different model** and do not transfer. In our
    model JSD is exactly computable in two streaming passes with O(1) memory (OWN-PROVED, trivial); the only obstruction
    to one pass is the unknown shift `s = log(Z_p/Z_q)`. That obstruction is weak: JSD is the maximum over the shift of
    a concave function with curvature at most 1/4, and one-pass interpolation in the shift converged geometrically in
    my spot check (7.9e-12 to 1.4e-11 with 36 scalars per row at `τ = 1`). (§4.8, §6 items 11–12)

---

## 2. A1 — mixed-precision GEMM on a bf16-operand / binary32-accumulate engine

### 2.1 Product counts and error statements of Ozaki / EFT schemes (question 1)

**[OY22] FETCHED.** H. Ootomo, R. Yokota, "Recovering single precision accuracy from Tensor Cores while surpassing the
FP32 theoretical peak performance", Int. J. High Perform. Comput. Appl. 36(4) (2022), DOI 10.1177/10943420221090256,
arXiv:2203.03341v3. https://arxiv.org/html/2203.03341v3
- Markidis' baseline is 4 products: `A_F16 B_F16 + ΔA B_F16 + A_F16 ΔB + ΔA ΔB`.
- Their scheme is 3 products: `C ← A_F16 B_F16 + (ΔA_F16 B_F16 + A_F16 ΔB_F16) / 2^11`.
- "We remove one of the three error-correction terms, and reduce the amount of computation on Tensor Cores to 75%
  without loss of any accuracy."
- "The absolute value of each element in Δ(2)=ΔA_F16 ΔB_F16 is at least 2^22 times smaller than Δ(0)=A_F16 B_F16 ...
  Thus, we ignore this term".
- "The accumulator inside Tensor Cores has at least 2 extra bits of mantissa and RZ is used for rounding [6]." They add
  the terms outside the tensor core, in FP32 with RN, for that reason.
- The residual `ΔA` is scaled by `2^11` before conversion to FP16 to avoid underflow. With an RN split they report an
  expected 22.75 of 23 mantissa bits kept.
- Relevance: this is exactly the brief's "symmetric 2-term [3 GEMM]" scheme with FP16 in place of bf16. For bf16 the
  analogue of "2^22 times smaller" is 2^16.

**[Muk20] FETCHED.** D. Mukunoki, K. Ozaki, T. Ogita, T. Imamura, "DGEMM using Tensor Cores, and Its Accurate and
Reproducible Versions", ISC High Performance 2020, LNCS 12151, pp. 230–248, DOI 10.1007/978-3-030-50743-5_12.
https://link.springer.com/chapter/10.1007/978-3-030-50743-5_12
- "For d split matrices, the number of GEMM is d^2 in the standard method and d(d+1)/2 in fast mode." Fast mode omits
  the products `A^(p) B^(q)` with `p+q > d+1`.
- "Splitting can be understood as a translation from a floating-point representation to a fixed-point representation."

**[OOY24] FETCHED.** H. Ootomo, K. Ozaki, R. Yokota, "DGEMM on integer matrix multiplication unit", Int. J. High Perform.
Comput. Appl. 38(4) (2024), arXiv:2306.11975. https://arxiv.org/abs/2306.11975
- "The number of GEMM operations (line 6 in Algorithm 1 and 3) is (s+1)×s/2, where s is the number of splits."

**[UOI25] FETCHED.** Y. Uchino, K. Ozaki, T. Imamura, "Performance enhancement of the Ozaki scheme on integer matrix
multiplication unit", Int. J. High Perform. Comput. Appl. (online 2025), arXiv:2409.13313.
https://arxiv.org/html/2409.13313
- Definitions: `g_i := ufp(max_j |a_ij|)`, `f_j := ufp(max_i |b_ij|)`, `β` bits per slice, `k` slices, inner dimension `n`.
- Truncation error of the triangular (fast-mode) sum, their eq. (18):
  `| AB − Σ_{i=1..k} Σ_{j=1..k−i+1} A_i B_j | ≤ 4 (k+1) n 2^{−βk} g f^T`.
- It follows from `AB − Σ Σ A_i B_j = Σ_{i=1..k} A_i W_{k−i+1} + V_k B` with `|V_i| ≤ 2^{−βi+1} g e^T`,
  `|W_i| ≤ 2^{−βi+1} e f^T`.
- Group-wise accumulation of all products with `i+j = const` in the engine's INT32 accumulator saves high-precision
  additions; the number of products stays `k(k+1)/2`. RN-based slicing can make `k` slices as accurate as `k+1`
  bitmask slices.
- Note the shape of the bound: it is relative to `g f^T` (row maximum times column maximum), not to `|A||B|`. That is
  the price of the shared-exponent fixed-point slices.

**[OUI25] FETCHED.** K. Ozaki, Y. Uchino, T. Imamura, "Ozaki Scheme II: A GEMM-oriented emulation of floating-point
matrix multiplication using an integer modular technique", arXiv:2504.08009. https://arxiv.org/html/2504.08009v1
- Their eq. (3) for scheme I: `AB = Σ_{i+j≤k} A_i B_j + Σ_{i=1..k−1} A_i \underline{B}_{k+1−i} + \underline{A}_k B`,
  requiring "computation of k(k+1)/2 matrix products".
- Table 2, slices → multiplications for scheme I: 2→3, 3→6, 4→10, 5→15, ..., 10→55.
- "When the number of matrix multiplications is small, the accuracy of Ozaki scheme II is worse than that of Ozaki
  scheme I."
- "Note that Ozaki et al. (2025) also proposed an alternative form of AB, but this is not considered in this paper."
  That reference (Ozaki, Mukunoki, Ogita, "Extension of accurate numerical algorithms for matrix multiplication based
  on error-free transformation") was **not fetched**. It is the one place where a different product structure might be
  hiding.

**[OOOR12] FETCHED-ABS (body RECALLED).** K. Ozaki, T. Ogita, S. Oishi, S. M. Rump, "Error-free transformations of
matrix multiplication by using fast routines of matrix multiplication and its applications", Numer. Algorithms 59
(2012) 95–118, DOI 10.1007/s11075-011-9478-1. Paywalled.
- RECALLED: `A` and `B` are split into `n_A` and `n_B` shared-exponent slices so that each of the `n_A n_B` slice
  products is computed without rounding error; all error is in the final summation. The numbers of slices for `A` and
  `B` may differ.

**Follow-ups, all FETCHED-ABS, none changes the count:**
- Y. Uchino, K. Ozaki, T. Imamura, "Double-Precision Matrix Multiplication Emulation via Ozaki-II Scheme with FP8
  Quantization", arXiv:2603.10634.
- D. Mukunoki, "DGEMM without FP64 Arithmetic - Using FP64 Emulation and FP8 Tensor Cores with Ozaki Scheme",
  arXiv:2508.00441.
- Y. Uchino, K. Ozaki, T. Imamura, "High-Performance and Power-Efficient Emulation of Matrix Multiplication using INT8
  Matrix Engines", arXiv:2508.03984.
- A. Schwarz et al., "Guaranteed DGEMM Accuracy While Using Reduced Precision Tensor Cores Through Extensions of the
  Ozaki Scheme", arXiv:2511.13778.
- S. Kawakami, D. Takahashi, "Improved Scaling for Fast Mode of Ozaki Scheme II", arXiv:2606.29129.
- S. Matsuoka, "Ozaki 2.5: Engineering the Deconstruction Path of fp64-Emulated Dense Matrix Multiplication on FP8
  Tensor Cores", arXiv:2609.09095.
- E. Carson, Y. Ma, "Adaptive accuracy-driven splitting in Ozaki matrix multiplication and application to block LU
  factorization", arXiv:2611.03158. Abstract: "we derive normwise and componentwise criteria that determine how many
  split products are required to achieve a given accuracy requirement". This is the closest published thing to a
  "how few products for a target accuracy" theorem; the body was not read.

**Rounding-error analyses of the 1-term engine product (baseline for the brief's "1-term [1 GEMM]"):**
- **[BD24] FETCHED.** S. Bhola, K. Duraisamy, "Deterministic and Probabilistic Rounding Error Analysis for
  Mixed-Precision Arithmetic on Modern Computing Units", arXiv:2411.18747. https://arxiv.org/html/2411.18747v1
  Theorem 3.8 ("Tensor cores with representation error"), inputs given in a format finer than `u_low`:
  `|D̂ − D| / |D| ≤ (2 u_low + u^2 + ζ (1 + u_low)^2) |A||B| / |AB|`, with
  `ζ := γ_{n−1}^{ū} + γ_q^{u_FMA} + γ_{n−1}^{ū} γ_q^{u_FMA}` the accumulation term. (The `u^2` is printed so; I read
  it as `u_low^2`.)
- **[BHLMP20] RECALLED (citation FETCHED from [BD24]'s reference list).** P. Blanchard, N. J. Higham, F. Lopez, T. Mary,
  S. Pranesh, "Mixed precision block fused multiply-add: Error analysis and application to GPU tensor cores", SIAM J.
  Sci. Comput. 42(3) (2020) C124–C141. The author PDF timed out. RECALLED: block-FMA bound of the same shape,
  `2 u_low + u_low^2` from operand conversion plus an accumulation term in `u_high` that shrinks with the block size.

**Answer to question 1.** Published count for a 2×2-slice product: 4 (Markidis; Ozaki standard mode) or 3 (Ootomo–Yokota;
Ozaki fast mode; Ozaki-II Table 2). Published scheme with fewer than 3 for two generic 2-slice operands: **none found.**
Published lower bound saying 3 is necessary: **none found.**

**Own remarks.**
- OWN-PROVED. The target `A_h B_h + A_h B_l + A_l B_h` equals `A_h (B_h + B_l) + A_l B_h`, so its bilinear rank in the
  slice index is 2. The two-product form is unusable on the engine because `B_h + B_l` has 16 significant bits and the
  engine re-rounds it to `B_h`.
- OWN-CONJECTURED (candidate lower-bound statement). If every engine operand must be an exactly bf16-representable
  linear combination `α A_h + β A_l`, then for generic data only `αβ = 0` (up to powers of two) qualifies, each call
  realises one monomial `A_s B_t`, and 3 calls are necessary. This is a statement about one model of "scheme"; it says
  nothing about schemes that change the splitting.
- OWN-PROVED (cost accounting). Concatenation does not help: `[A_h  A_h  A_l] · [B_h; B_l; B_h]` is one engine call
  with inner dimension `3K`, i.e. still 3 GEMM-equivalents in the brief's cost unit.
- OWN-PROVED. With Ozaki-style integer slices of magnitude at most `2^β`, an engine product with inner dimension `K` is
  exact in binary32 whenever `K 2^{2β} ≤ 2^24`, under any accumulation order and any rounding mode, because every
  partial sum is an integer below `2^24`. For 8-bit slices with magnitude at most 255 the condition is
  `K · 255^2 < 2^24`, i.e. `K ≤ 258` (`258 · 65025 = 16 776 450 < 16 777 216`). All brief sizes (`K ≤ 256`) qualify.
  OWN-CHECKED: `K = 258`, entries in `[−255, 255]` including an all-255 row and column, sequential binary32
  accumulation, error exactly 0 against int64. The elementwise floating-point split of the brief has no such
  property: its accumulation error is `O(K u32)`.
- OWN-PROVED. Two RN slices satisfy `|A − A_h − A_l| ≤ 2^-17 ufp(A) ≤ 2^-17 |A|` (about 7.63e-6), one bit better than
  `u8^2`. Reason: `r = A − A_h` has `|r| ≤ 2^-8 ufp(A)`; either `|r| = 2^-8 ufp(A)`, a power of two that `rn` keeps
  exactly, or `ufp(r) ≤ 2^-9 ufp(A)` and `|r − rn(r)| ≤ 2^-8 ufp(r)`. (No underflow; `A − A_h` is exact in binary32.)
  OWN-CHECKED: Gaussian binary32 matrices, `n = 64, 128, 256`: observed maximum 7.61e-6.
- OWN-PROVED (upper bound; I did not look for an attaining example). The symmetric 3-product scheme has first-order
  componentwise error at most `(2 · 2^-17 + 2^-16) |A||B| = 2^-15 |A||B| ≈ 3.05e-5 |A||B|`: two representation terms
  plus the dropped `|A_l||B_l| ≤ 2^-16 ufp(A) ufp(B)`, before any accumulation error. The worst-case bound is above
  the 1e-5 forward target, so a deterministic bound alone cannot certify the target.
- OWN-CHECKED (one distribution only: square Gaussian binary32 `A`, `B`, `n = 64, 128, 256`, one seed, products
  accumulated exactly in float64 so that only the split error is seen). Relative L2 error: 1-term `A_h B_h` 2.34e-3 to
  2.36e-3; asymmetric 2-term `(A_h + A_l) B_h` 1.63e-3 to 1.65e-3; symmetric 3-product 4.42e-6 to 4.54e-6. So on
  benign data the 3-product scheme sits a factor of about 2.2 below the 1e-5 target before accumulation error, and
  the asymmetric 2-product scheme misses it by two orders of magnitude unless one operand is exactly bf16.

### 2.2 Hardware semantics of bf16 dot-product instructions (question 2)

**[x86-VDPBF16PS], [x86-TDPBF16PS] FETCHED** (unofficial mirror of the Intel SDM, snapshot December 2023; the page
itself says to use Intel's documentation "for anything serious").
https://www.felixcloutier.com/x86/vdpbf16ps and https://www.felixcloutier.com/x86/tdpbf16ps
- Both: "“Round to nearest even” rounding mode is used when doing each accumulation of the FMA. Output denormals are
  always flushed to zero and input denormals are always treated as zero. MXCSR is not consulted nor updated."
- VDPBF16PS pseudocode, per destination element `i`: comment "FP32 FMA with daz in, ftz out and RNE rounding", then
  `srcdest.fp32[i] += make_fp32(src1.bfloat16[2*i+1]) * make_fp32(t.bfloat[1])` followed by the same with index
  `2*i+0`. Two sequential FMAs into the destination.
- TDPBF16PS pseudocode: two temporaries per output element, `temp1.fp32[2*n+0]` and `temp1.fp32[2*n+1]`, each
  accumulated over `k` by "FP32 FMA with DAZ=FTZ=1, RNE rounding"; then `tmpf32 := temp1.fp32[2*n] + temp1.fp32[2*n+1]`
  and `tsrcdest.row[m].fp32[n] := tsrcdest.row[m].fp32[n] + tmpf32`. Even- and odd-indexed products are summed in
  separate chains and merged once per tile row.

**[Arm-BFDOT] FETCHED** (HTML mirror of the Arm A64 instruction-set XML release).
https://www.scs.stanford.edu/~zyedidia/arm64/bfdot_advsimd_vec.html and
https://www.scs.stanford.edu/~zyedidia/arm64/shared_pseudocode.html
- `FPCR.EBF = 0` (default): "Performs an unfused sum-of-products of each pair of adjacent BFloat16 elements ... The
  intermediate single-precision products are rounded before they are summed, and the intermediate sum is rounded
  before accumulation into the single-precision destination element ... Uses the non-IEEE 754 Round-to-Odd rounding
  mode, which forces bit 0 of an inexact result to 1 ... Flushes denormalized inputs and results to zero".
- `FPCR.EBF = 1` (FEAT_EBF16): "Performs a fused sum-of-products ... products are not rounded before they are summed,
  but the intermediate sum is rounded before accumulation ... Follows all other floating-point behaviors ... governed
  by FPCR.RMode, FPCR.FZ, FPCR.AH, and FPCR.FIZ."
- Shared pseudocode: `prod = FPAdd_BF16(BFMulH(op1_a, op2_a, fpcr), BFMulH(op1_b, op2_b, fpcr), fpcr);`
  `result = FPAdd_BF16(addend, prod, fpcr);`. QEMU's `target/arm/tcg/vec_helper.c` (`is_ebf`, `bfdotadd`,
  `bfdotadd_ebf`) implements the same two paths (FETCHED).
- `BFMMLA` was not fetched separately; RECALLED that it is defined through the same `BFDotAdd` helper.

**[FHMP21] FETCHED** (via PubMed Central). M. Fasi, N. J. Higham, M. Mikaitis, S. Pranesh, "Numerical behavior of
NVIDIA tensor cores", PeerJ Comput. Sci. 7:e330 (2021). https://pmc.ncbi.nlm.nih.gov/articles/PMC7959640/
- "the product of two binary16 numbers requires at most 22 bits for the significand ... and thus can be represented
  exactly in binary32"; "we conclude that partial products are held exactly."
- "In summary, each entry of D in (1) can have up to four rounding errors, and the 5-operand additions that compute
  each element are performed starting from the largest summand in absolute value."
- "we conclude that the additions in (2) are performed in round-towards-zero."
- "the internal format used by the accumulator has higher precision and ... the partial sums are not normalized";
  "the internal significand of the tensor cores is most likely 27 bits wide in Volta cards and 28 bits wide in Turing
  and Ampere cards". The dot product is shown to be non-monotonic as a consequence.
- Tested hardware: V100, T4, A100, binary16 inputs. Nothing newer and no bf16 mode was tested there.

**Answer to question 2.**

| Engine | Pairwise products | Accumulation | Subnormals |
|---|---|---|---|
| x86 AVX512-BF16 `VDPBF16PS` | fused (never rounded separately) | binary32, RNE, one rounding per FMA | DAZ in, FTZ out |
| x86 AMX `TDPBF16PS` | fused | binary32, RNE, two interleaved chains then merged | DAZ in, FTZ out |
| Arm `BFDOT`, EBF=0 | rounded to binary32 (a no-op for 16-bit products) | pair sum rounded, then accumulate; round-to-odd | flushed |
| Arm `BFDOT`, EBF=1 | not rounded | pair sum rounded, then accumulate; `FPCR.RMode` | per `FPCR` |
| NVIDIA tensor cores (binary16 inputs) | exact | round toward zero, un-normalised, largest magnitude first, 4 products + addend per block | see [FHMP21] |

**Own remarks.**
- OWN-PROVED. A product of two bf16 values has at most 16 significant bits, so it is exact in binary32 unless it
  underflows. The brief's "each scalar product ... is exact in binary32" is correct on all listed engines away from
  underflow.
- Consequence for bounds: with RNE one accumulation step costs relative error at most `u32 = 2^-24`; with round-to-odd
  or round-toward-zero it costs up to `2 u32` (one ulp). A bound stated for "unspecified order, RN" does not cover
  Arm EBF=0 or NVIDIA without doubling the accumulation constant.
- OWN-CONJECTURED (adversarial case for the hunter). `exp(S_i − S_j)` reaches `e^-80 ≈ 2^-115.4`. A product of such an
  entry (times a small `G_ij`) with an `x` entry below about `2^-11` is under `2^-126` and is flushed to zero on x86
  and Arm. Rows whose diagonal term vanishes (`<c_i, b_i> ≈ 0`) and whose other terms are all heavily decayed should
  then show O(1) relative error in `y_i`. The Frobenius-norm target hides this; a row-wise target would not.

### 2.3 Mamba-2 SSD: decomposition, `segsum`, precision and memory (question 3)

**[DG24] FETCHED.** T. Dao, A. Gu, "Transformers are SSMs: Generalized Models and Efficient Algorithms Through
Structured State Space Duality", ICML 2024, arXiv:2405.21060. https://arxiv.org/html/2405.21060
- Block decomposition in four steps: diagonal blocks (intra-chunk outputs); right ("B") factors = final state of each
  chunk assuming zero initial state; centre ("A") factors = a 1-SS scan over chunk states; left ("C") factors = state
  to output.
- Listing 1's `segsum` carries the comment "Naive segment sum calculation": it is the cumsum difference.
- Acknowledgments: "We thank Angela Wu for the suggestion on how to efficiently compute the gradient of Δ in a
  numerically stable manner." This is the only place in the paper that touches the decay gradient.

**[DG-blog] FETCHED.** T. Dao, A. Gu, "State Space Duality (Mamba-2) Part III - The Algorithm", 2024.
https://tridao.me/blog/2024/mamba2-part3-algorithm/
- "even in log space, these cumsums can be fairly large, which runs into catastrophic cancellation when subtracted. So
  we really have to find a way to compute this matrix with only additions".
- "Instead of computing a single cumsum and then subtracting, we find a way to use a batch of independent cumsums that
  immediately produces the right answer without subtraction."
- "Without the right implementation of these primitives, the basic SSD algorithm produces NaNs immediately during
  training (even with FP32)."

**[M2-minimal] FETCHED.** `mamba_ssm/modules/ssd_minimal.py`.
https://github.com/state-spaces/mamba/blob/main/mamba_ssm/modules/ssd_minimal.py
- `segsum_unstable`: `x_cumsum[..., :, None] - x_cumsum[..., None, :]`, masked with `-inf` above the diagonal.
- `segsum` ("More stable segment sum calculation"): repeat `x` to `T×T`, zero everything except the strict lower
  triangle (`tril(-1)`), `cumsum(dim=-2)`, mask with `-inf`. Additions only.
- The einsums: `Y_diag = einsum("bclhn,bcshn,bhcls,bcshp->bclhp", C, B, L, X)`;
  `states = einsum("bclhn,bhcl,bclhp->bchpn", B, decay_states, X)`;
  `new_states = einsum("bhzc,bchpn->bzhpn", decay_chunk, states)`;
  `Y_off = einsum('bclhn,bchpn,bhcl->bclhp', C, states, state_decay_out)`.

**[M2-triton] FETCHED.** `mamba_ssm/ops/triton/{ssd_combined,ssd_chunk_scan,ssd_chunk_state,ssd_state_passing}.py`.
https://github.com/state-spaces/mamba/tree/main/mamba_ssm/ops/triton
- The production kernels do **not** use the direct `segsum`. They form `exp(min(dA_cs_m − dA_cs_n, 0))` from a
  chunk-local cumsum in fp32, i.e. a clamped cumsum difference.
- `MambaChunkScanCombinedFn.forward` saves only inputs and the output:
  `(out or out_x, x, dt, dA_cumsum, A, B, C, D, z, dt_bias, initial_states, seq_idx)`. The backward recomputes
  `dA_cumsum`, `CB`, the chunk states and the state passing. No per-step state is stored.
- Precision policy in the backward: "Do computation in fp32 but convert dstates and states to fp16/bf16 since dstates
  and states will be used in matmul in the next kernels."
- Decay-gradient kernels: see §2.4.

**Published or public statements on (i) fp16/bf16 problems.**
- **[NeurIPS26-GPU] FETCHED-ABS.** B. Chen, C. Wang, A. S. Lahoti, K. Li, J. Shah, J. Carlisle, T. Liu, M. Guo,
  Z. Kolter, A. Gu, T. Dao, "GPU Hierarchy Meets Structured Matrices: Fast Algorithms for State-Space Models", NeurIPS
  2026 poster. https://neurips.cc/virtual/2026/poster/149931
  "Existing kernels use the fast *diff segsum* (prefix subtraction), which suffers monotonicity violations and
  catastrophic cancellation---failures observed in real pretraining (e.g., Nemotron-H); the stable alternative
  (*direct segsum*) materializes the dense mask and is ~30% slower. Our *hierarchy-aware segsum* decomposes the SS mask
  into 1-SS diagonal blocks and rank-one off-diagonal blocks". Only the abstract was read; no paper text.
- **[ST26] FETCHED.** C. Santoni, R. Thapar, "Compiler-First State Space Duality and Portable O(1) Autoregressive
  Caching for Inference", arXiv:2603.09555. §3.5 lists "Decay parameters in log-space (float32)"; §5.7.2: "BF16
  truncation in the decay compounds through the 130M checkpoint's 24 layers ... The float32 upcast is a correctness
  requirement." Their Table 5 reports a maximum absolute logit error of 0.013 with the decay in bf16. Inference only.
- **[M2-issues] FETCHED** (GitHub API; user-generated content, unverified claims).
  https://github.com/state-spaces/mamba/issues/352 "Loss NaN in Mamba2", under bf16; maintainer: "We were able to
  reproduce the NaN gradients when sequence length is not a multiple of 256. We pushed a fix, can you guys try v2.0.4?"
  Issue #6 (bf16 overflow; maintainers: use PyTorch AMP, "Model parameters should be in fp32"). Issue #1017 (2026-08:
  a Mamba-3 kernel deviates by 3–7.5% and is "masked by bf16 rtol=1e-1"; the attribution to a bf16 cast is a
  third-party comment). Issue #1059 (keep cumulative angles in fp32).

**(ii) Backward-pass memory of the 5-D/6-D einsum intermediates.** Nothing found in a paper. The only public trace is
issue #439 (Mamba-2 using more memory than Mamba-1 at small dimensions; maintainers note the reference
`ssd_chunk_scan_combined_ref` is "not used to train models, only for testing").

**(iii) Custom memory-efficient backward passes.** The official Triton backward above (recompute, hand-written
gradients). A third-party Rust port, `burn-mamba`, advertises "serial_recalculated: Serial-over-chunks SSD with a custom
recompute backward" (FETCHED, README only). The PyTorch blog "Accelerating Mamba2 with Kernel Fusion" covers forward
fusion only (FETCHED). Also seen, not directly relevant: Hu et al., "On Structured State-Space Duality",
arXiv:2510.04944; Secrieru et al., "Sliding Window Recurrences for Sequence Models", arXiv:2512.13921 (both
FETCHED-ABS).

**Own remark.** OWN-CONJECTURED. A binary32 difference of two prefix sums of magnitude up to 80 carries absolute error of
order `2 u32 · 80 ≈ 1e-5` in the exponent for a single rounding of each prefix sum (more if rounding errors pile up
over the `C` additions), hence the same relative error in `L_ij`. That is the size of the A1 forward target. The
direct (additions-only) segsum has error proportional to `|S_i − S_j|` instead of `max |S|`.

### 2.4 Closed form for the log-decay cotangent (question 4)

**Rectangle form — prior art in code, not in any paper I found.**

**[M2-triton] FETCHED.** `ssd_chunk_scan.py::_chunk_scan_bwd_ddAcs_stable_kernel`, core lines verbatim:

```
acc = tl.dot(dout, x)
...
acc *= cb
...
acc *= dt_n
...
acc *= tl.exp(tl.minimum((dA_cs_m[:, None] - dA_cs_n[None, :]), 0.0))
mask = offs_m[:, None] >= offs_n[None, :] + 1
acc = tl.where(mask, acc, 0.0)
acc = tl.cumsum(acc, axis=1)
acc = tl.where(mask, acc, 0.0)
ddA_cs = tl.sum(acc, axis=0)
...
tl.store(ddAcs_ptrs + stride_ddAcs_csize_n, ddA_cs, mask=offs_n < chunk_size - 1)
```

Reading (mine): `acc[m,n]` is `W_mn` on the strict lower triangle; the cumsum along `n` gives `Σ_{j≤n} W_mj`; the
second mask keeps rows `m > n`; the column sum gives `Σ_{m>n} Σ_{j≤n} W_mj`, stored at index `n+1`. With `r = n+1`
this is `abar_r = Σ_{i≥r} Σ_{j<r} W_ij`: the brief's rectangle identity, evaluated as prefix-cumsum along rows then a
masked column sum (the brief proposes suffix-cumsum down columns then a row sum; same rectangle).

The remaining three terms of the brief's chunk-boundary decomposition are also there:
- `ssd_chunk_scan.py::_chunk_scan_bwd_dc_kernel`: `ddA_cs = tl.sum(dc * c, axis=1)`. This is `wH_i`.
- `ssd_chunk_state.py::_chunk_state_bwd_db_kernel`: `ddA_cs = tl.sum(db * b, axis=1)` with scale
  `exp(min(dA_cs_last − dA_cs_m, 0)) · dt_m`, comment "This is the gradient wrt (dA_cs_last - dA_cs_m), i.e. the
  exclusive reverse cumsum", stored at index `m+1` and followed by `torch.cumsum(ddA_cumsum, dim=-1)`. This is
  `Σ_{j<r} wL_j`.
- `ssd_state_passing.py::_state_passing_bwd_kernel`: `ddA = tl.sum(out * dstates) * scale` and
  `dstates = scale * dstates + dout`. This is the chunk-level costate recursion and `exp(S_e − S_{s−1}) <Lin, Hin>`.
- Assembly in `ssd_combined.py::_mamba_chunk_scan_combined_bwd`:
  `ddA_cumsum_prev[..., -1] += ddA_chunk_cumsum`, `ddA_prev = ddA_cumsum_prev.flip([-1]).cumsum(dim=-1).flip([-1])`,
  `ddA = _chunk_scan_bwd_ddAcs_stable(x, dt, dA_cumsum, dout, CB)`, `ddA += ddA_next + ddA_prev`.

**Differenced ("plain autodiff") form — documented as unstable in Mamba-2, used in flash-linear-attention.**
- **[M2-triton] FETCHED.** Comment in `_mamba_chunk_scan_combined_bwd`: "Formula for ddA_cumsum, assuming out is the
  output of the forward pass before adding x * D. ddA_cumsum = torch.einsum("bclhp,bclhp->bhcl", out.float(),
  dout.float()) - ddt * dt. However, this is numerically unstable: when we do the reverse cumsum on ddA_cumsum, there
  might be a lot of underflow." Docstring of `_chunk_scan_bwd_ddAcs_unstable`: "Not numerically stable and should not
  be used. Leaving here for reference." In the brief's notation `out·dout` is `rowsum_i(W)` and `ddt·dt` is
  `colsum_i(W)`.
- **[FLA-GLA] FETCHED.** `fla/ops/gla/chunk.py::chunk_gla_bwd_kernel_inter`, flash-linear-attention (S. Yang, Y. Zhang
  et al.). https://github.com/fla-org/flash-linear-attention/blob/main/fla/ops/gla/chunk.py
  `b_dgk += tl.sum(b_h * b_dh, axis=0)`; `b_dgk *= exp2(b_gn)`; `b_dgk += tl.sum(b_dk * b_k, axis=0)`;
  `b_dg = b_q * b_dq - b_k * b_dk`;
  `b_dg = b_dg - tl.cumsum(b_dg, axis=0) + tl.sum(b_dg, axis=0)[None, :] + b_dgk[None, :]`.
  Reading (mine): the gate cotangent is the inclusive suffix sum of `q∘dq − k∘dk` (row sum minus column sum, per key
  channel) plus a chunk-boundary term `exp2(g_last) Σ h∘dh + Σ dk∘k`. This is the differenced form, in fp32.

**Costate form — textbook.**
- **[Joh07] FETCHED-PDF.** S. G. Johnson, "Adjoint methods and sensitivity analysis for recurrence relations", notes
  for MIT 18.336, created October 2007, updated 9 November 2011. https://math.mit.edu/~stevenj/18.336/recurrence2.pdf
  For `x^n = f(x^{n−1}, p, n)`, `x^0 = b(p)`: adjoint recurrence `λ^{n−1} = (f_x^n)^T λ^n` with `λ^N = (g_x^N)^T`, and
  eq. (2): `dg^N/dp = g_p^N + Σ_{n=1..N} (λ^n)^T f_p^n + (λ^0)^T b_p` (formulas reconstructed). Verbatim prose: "In the
  adjoint method, all of the x^n must be stored, because they are used in the backwards recurrence for λ^n once x^N is
  reached, requiring O(NM) storage." With `p = a_t` and `f_p^t = gamma_t H_{t−1}` this is `abar_t = gamma_t <Lam_t, H_{t−1}>`.
- **[MDA15] FETCHED.** D. Maclaurin, D. Duvenaud, R. P. Adams, "Gradient-based Hyperparameter Optimization through
  Reversible Learning", ICML 2015, arXiv:1502.03492. Algorithm 2: `dγ_t = dv^T (v_t + g_t)` followed by `dv = γ_t dv`.
  A decay cotangent written as costate times state.
- **[XTAB25] FETCHED.** X. Xu, A. Tavanaei, K. Asadi, K. Bouyarmane, "Adjoint sharding for very long context training of
  state space models", arXiv:2501.00692. Prop. 1 is the adjoint recurrence (citing Cao–Li–Petzold and Johnson). Prop. 2:
  `dl^t/dθ = [Σ_i vjp_{A^i}(dl^t/dy^t λ^{t,i} ⊗ h^{i−1})] ⊕ [Σ_i vjp_{B^i}(dl^t/dy^t λ^{t,i} ⊗ x̂^i)] ⊕ vjp_{C^t}(dl^t/dy^t ⊗ h^t)`
  with `λ^{t,τ} = C^t Π A`. Claims "reduces memory usage by up to 3X".
- **[GLA] FETCHED** (footnote; full citation in §3): "Mao (2022, Sect. 3.1) claim that gated linear attention
  transformers cannot employ Katharopoulos et al. (2020, Algorithm 1) to avoid materialization because the gradients
  w.r.t. data-dependent decay terms depend on the hidden states."

**Answer to question 4.** The costate form is standard. The rectangle form exists as code in Mamba-2 with a one-line
acknowledgment; I found no written statement, proof or error analysis of it anywhere.

**Own remark.** OWN-PROVED. Equivalence of the two forms in exact arithmetic:
`Σ_{t≥r} (rowsum_t − colsum_t) = Σ_{i≥r} Σ_{j<i} W_ij − Σ_{j≥r} Σ_{i>j} W_ij = Σ_{i≥r} Σ_{j<r} W_ij`, because the terms
with `i > j ≥ r` occur once in each sum. (With a non-zero diagonal the `W_ii` cancel the same way.) The differenced
form adds and subtracts the triangle `{i > j ≥ r}`; this matches the brief's description and Mamba-2's comment.

---

## 3. A2 — memory-efficient / reversible reverse mode for linear recurrences and chunked scans

**Store nothing, recompute.**
- **[GD23] FETCHED.** A. Gu, T. Dao, "Mamba: Linear-Time Sequence Modeling with Selective State Spaces",
  arXiv:2312.00752. "Finally, we must also avoid saving the intermediate states, which are necessary for
  backpropagation. We carefully apply the classic technique of recomputation to reduce the memory requirements: the
  intermediate states are not stored but recomputed in the backward pass when the inputs are loaded from HBM to SRAM."
- **[M2-triton] FETCHED.** The Mamba-2 backward stores no state and recomputes chunk-boundary states (§2.3).

**Store only chunk-boundary states.**
- **[GLA] FETCHED.** S. Yang, B. Wang, Y. Shen, R. Panda, Y. Kim, "Gated Linear Attention Transformers with
  Hardware-Efficient Training", ICML 2024, arXiv:2312.06635v3. "Compared with the recurrent form, only the chunk-level
  hidden states of size L/C × d_k × d_v need to be materialized; it is numerically more stable than the parallel form
  because the sigmoid gates do not need to accumulate beyond a single chunk." Also: "For the block-parallel form, one
  needs to materialize a 2D hidden state into HBM for each chunk."
- **[TFLA] FETCHED.** M. Beck, K. Pöppel, P. Lippe, S. Hochreiter, "Tiled Flash Linear Attention: More Efficient Linear
  RNN and xLSTM Kernels", arXiv:2503.14376. "first splitting the sequence into chunks and materializing the first RNN
  state of each chunk in GPU memory"; `N_c = ⌈T/L⌉` states; the chunk size trades memory against the quadratic
  intra-chunk cost.
- **[KVPF20] FETCHED.** A. Katharopoulos, A. Vyas, N. Pappas, F. Fleuret, "Fast Transformers with Linear Attention"
  ("Transformers are RNNs"), ICML 2020, arXiv:2006.16236, §3.3.1: "we derive the gradients of the numerator in equation
  9 as cumulative sums. This allows us to compute both the forward and backward pass of causal linear attention in
  linear time and constant memory." No decay there; see the [GLA] footnote in §2.4 for why decay breaks it.

**Why exact reversal cannot replace storage when the recurrence forgets.**
- **[MVBG18] FETCHED.** M. MacKay, P. Vicol, J. Ba, R. Grosse, "Reversible Recurrent Neural Networks", NeurIPS 2018,
  arXiv:1810.10999. "perfectly reversible RNNs, which require no storage of the hidden activations, are fundamentally
  limited because they cannot forget information from their hidden state"; "If the hidden state h is stored in fixed
  point, multiplication of h by z (whose entries are less than 1) destroys information ... These errors from
  information loss accumulate exponentially over timesteps"; "in the idealized case, the number of bits stored equals
  the number of bits forgotten". Their eq. (16) gives `log_2(1/z_{i,h})` bits per step per hidden unit. Reported: 10–15×
  memory reduction with 2–3 bits per unit per step; reversible backprop costs 2–3× compute.
- **[MDA15] FETCHED** (citation in §2.4), §2.2–2.3. "In practice, Algorithm 2 fails utterly due to finite numerical
  precision. The problem is the momentum decay term γ ... each multiplication by γ<1 shifts bits to the right,
  destroying the least significant bits ... Errors accumulate exponentially"; "If we want to reverse the dynamics,
  there is no choice but to store the extra bits discarded by the γ operation." For γ = 7/8 one "should store less
  than one (log_2(8/7)=0.19)" bit per step.

**Checkpointing.**
- **[GMDLG16] FETCHED.** A. Gruslys, R. Munos, I. Danihelka, M. Lanctot, A. Graves, "Memory-Efficient Backpropagation
  Through Time", NeurIPS 2016, arXiv:1606.03401. Cost `C(t,1) = t(t+1)/2`; `C(t,m) = 2t − 1` for `m ≥ t` when hidden
  states are stored; Chen's `√t` algorithm has `O(√t)` memory and one extra forward pass on average; the recursive
  variant has `O(k log_{k+1} t)` memory and `O(t log_k t)` time. Headline: "saves 95% of memory ... 33% more time" at
  length 1000.
- **[SW10] FETCHED-PDF.** P. Stumm, A. Walther, "New Algorithms for Optimal Online Checkpointing", SIAM J. Sci. Comput.
  (page headers 837–853 seen; volume 32(2), 2010, pp. 836–854 RECALLED). https://tu-dresden.de/mn/math/wir/ressourcen/dateien/forschung/publikationen/pdf2010/new_algorithms_for_optimal_online_checkpointing.pdf
  Verbatim prose with the formula reconstructed: "For the development of the offline checkpointing strategies, the
  binomial coefficients β(c,r) ≡ C(c+r, c), where c denotes the number of available checkpoints and the integer r is
  found to be the repetition number, play an important role. Hence, during the adjoint calculation, no time step is
  executed more than r times." Also: "If the number of time steps ... is known a priori, one can compute optimal
  checkpointing schedules in advance to achieve for a given number of checkpoints an optimal, i.e., minimal, runtime
  increase [4]. This procedure is referred to as offline checkpointing and implemented in the package revolve [4]."
- **[GW00] RECALLED (primary not fetched).** A. Griewank, A. Walther, "Algorithm 799: revolve: an implementation of
  checkpointing for the reverse or adjoint mode of computational differentiation", ACM Trans. Math. Softw. 26(1)
  (2000) 19–45. The statement that `β(c,r) = C(c+r,c)` is the maximal number of steps reversible with `c` checkpoints
  and at most `r` repetitions is supported here only by [SW10] and by J. R. Maddison, arXiv:2305.09568 (FETCHED): "The
  revolve algorithm [9] is optimal, in the sense that it requires a minimal number of forward steps to solve the
  forward and adjoint problems and minimizes the number of times a checkpoint is stored."

**What this means for "retain only chunk-boundary states".**
- It is single-level uniform checkpointing (Chen's `√t` scheme in [GMDLG16]'s terms) and is what GLA and TFLA ship.
- A sharper point that I did not find stated in any paper: for this operator the intra-chunk part of every cotangent,
  including `abar`, is a function of the `C×C` kernel `W` alone, so no intra-chunk state is ever needed. Mamba-2's
  code exploits this. Memory is `T/C` boundary states, or zero stored states plus one recomputation pass.
- OWN-CONJECTURED. Reversing `H_{t−1} = (H_t − b_t x_t^T)/gamma_t` across a chunk with total log-decay `−σ` amplifies
  a rounding error by `e^σ`. With `σ` up to 80 (`e^80 ≈ 5.5e34`) reversal is hopeless in binary32; it can only meet a
  tolerance `ε` when `σ ≲ ln(ε/u32)`, about 6.7 for `ε = 5e-5`. This is [MVBG18]/[MDA15] specialised to the brief's
  ranges and is a natural kill-file entry.

---

## 4. D1 — streaming O(1)-memory divergences between softmax laws

Subsections 4.5 to 4.9 are numbered after questions 5 to 9 of the brief.

### 4.5 Online softmax and blockwise KL / distillation (question 5)

**[MG18] FETCHED.** M. Milakov, N. Gimelshein, "Online normalizer calculation for softmax", arXiv:1805.02867.
https://arxiv.org/abs/1805.02867
- Theorem 1: "lines 1-6 of the algorithm 3 compute m_V = max_k x_k and d_V = Σ_j e^{x_j − m_V}".
- Merge: `[m_i; d_i] ⊕ [m_j; d_j] = [max(m_i, m_j); d_i e^{m_i − max(m_i,m_j)} + d_j e^{m_j − max(m_i,m_j)}]`.
- "The operation ⊕ is associative ... It is also commutative ... We omit the proofs for these two statements for
  brevity."

**[StreamKL] FETCHED.** G. Liu, Y. Wang, C. Li, W. Chen, J. Lin, Y. Yao, D. Ke, W. Ding, J. Zhao, "StreamKL: Fast and
Memory-Efficient KL Divergence for Boosting Attention Distillation", arXiv:2606.20005. https://arxiv.org/abs/2606.20005
- Eq. (8): `L = KL(P1 || P2) = acc / l1 + LSE2 − LSE1` with `acc = Σ_i e^{S1^i − m1} (S1^i − S2^i)`.
- "the five scalars (m1, l1, m2, l2, acc) can all be online updated"; the split-K merge "is associative".
- Backward: it "recomputes attention probabilities tile-by-tile" with the log-sum-exps known from the forward pass;
  extra HBM drops "from O(N_Q N_K) to O(1)".
- No JSD, no skew divergence, no other f-divergence.
- Relevance: this is the `k = 3` additive KL statistic of D1 (five scalars once the two running maxima are counted)
  together with the two-pass forward/backward structure of the brief. Published June 2026; cite as prior art.

**[flash_kd] FETCHED.** NVIDIA Model Optimizer documentation, module `modelopt.torch.puzzletron.utils.flash_kd`.
https://nvidia.github.io/Model-Optimizer/ (module page). Vocabulary-chunked cross-entropy and `KL(P_teacher||P_student)`
"without ever materializing the full [num_tokens, vocab_size] logits/probability tensors", using the "online-softmax
(running max + rescale) trick". "Only the forward pass is implemented ... no gradients, no Triton".

**[CCE] FETCHED (abstract and introduction only).** E. Wijmans, B. Huval, A. Hertzberg, V. Koltun, P. Krähenbühl, "Cut
Your Losses in Large-Vocabulary Language Models", arXiv:2411.09009 (author list RECALLED). "We propose Cut Cross-Entropy
(CCE), a method that computes the cross-entropy loss without materializing the logits for all tokens into global
memory." Cross-entropy only; I found no KL or distillation variant in the text I read.

**Answer to question 5.** Blockwise KL over a huge output dimension with O(1) extra memory is published (StreamKL,
flash_kd). Blockwise JSD or any divergence involving the mixture `m` is not.

### 4.6 Finite-dimensional translation-invariant spaces and the Levi-Civita equation (question 6)

**Global statements.**
- **[SS23] FETCHED.** M. Sablik, E. Shulman, "Exponential Rationals", Results Math. 78 (2023), DOI
  10.1007/s00025-023-02060-9 (open access). "More than hundred years ago Stéphanos [14], Levi-Cività [7] and Stäkel
  [13] have shown that the only differentiable functions on R satisfying the equation f(x+y) = Σ_{k=1}^n u_i(x)v_i(y),
  with some u_i, v_i, are exponential polynomials, that is the functions of the form f(x) = Σ_k p_k(x)e^{λ_k x} ...
  This result was subsequently extended to continuous and measurable functions on R, then to functions on R^n (see
  the book by Aczél [1]), a paper of Székelyhidi [16] on Abelian groups ..., and to (continuous) functions on
  arbitrary (topological) semigroups by the second author [10]". Primary references as listed there: T. Levi-Civita,
  Atti Accad. Naz. Lincei Rend. (5) 22 (1913) 181–183; P. Stäckel, ibid. 392–393; C. Stéphanos, Rend. Circ. Mat.
  Palermo 18 (1904) 360–362; J. Aczél, Lectures on Functional Equations and Their Applications, Academic Press 1966;
  L. Székelyhidi, Convolution Type Functional Equations on Topological Abelian Groups, World Scientific 1991;
  E. Shulman, Aequationes Math. 79 (2010) 13–21.
- **[Eng70] FETCHED-PDF** (scanned; text layer is OCR). M. Engert, "Finite dimensional translation invariant subspaces",
  Pacific J. Math. 32(2) (1970) 333–343, DOI 10.2140/pjm.1970.32.333. https://msp.org/pjm/1970/32-2/p06.xhtml
  Abstract: "It is known that every finite dimensional translation invariant subspace of the continuous functions on
  the real line consists of exponential polynomials. The purpose of this paper is to prove an analogous result under
  the hypotheses that the functions involved are measurable instead of continuous (and two functions are considered
  identical if they are equal almost everywhere) and that the functions are defined on a σ-compact locally compact
  abelian group." Theorem 1: "Let V be a translation invariant finite dimensional complex linear space of measurable
  functions on a locally compact abelian group G. Then every function in V is an exponential polynomial." Attribution
  of the continuous case: "Proofs of the result for continuous functions can be found in Anselone and Korevaar [1] and
  Loewner [5] along with generalizations to the case of distributions in [1]".
- **[AK64] NOT FETCHED (ams.org returned HTTP 403 twice); statement second-hand via [Alm13].** P. M. Anselone,
  J. Korevaar, "Translation invariant subspaces of finite dimension", Proc. Amer. Math. Soc. 15 (1964) 747–752.
- **[Alm13] FETCHED.** J. M. Almira, "Montel's Theorem and subspaces of distributions which are Δ^m-invariant",
  arXiv:1303.4089. With `X` the continuous functions `R → C` or the Schwartz distributions: Anselone–Korevaar
  "characterizes the finite dimensional subspaces of X which are translation invariant as the spaces of solutions of
  the homogeneous linear differential equations with constant coefficients" (basis `t^{k−1} e^{λt}`). Two weakenings
  are attributed to them: "if V is a finite dimensional subspace of X and τ_{h1}(V) ⊆ V, τ_{h2}(V) ⊆ V for certain
  non-zero real numbers h1, h2 such that h1/h2 ∉ Q, then V is translation invariant"; and "if V is a finite
  dimensional subspace of the space of continuous complex valued functions defined on the semi-infinite interval
  (0,∞) and τ_{h_k}(V) ⊆ V for an infinite sequence of positive real numbers {h_k} which converges to zero, then V
  admits an algebraic basis of the form (1.1)."
- **[AS17] FETCHED.** J. M. Almira, E. Shulman, "On certain generalizations of the Levi-Civita and Wilson functional
  equations", Aequationes Math. 91 (2017) 921–931, arXiv:1612.03756. Theorem 3: continuous `f_i` on `R^d` with
  `Σ τ_{c_i y}(f_i) ∈ W` (finite-dimensional) for all `y` are exponential polynomials. "the continuity restrictions on
  solutions and coefficients of (1) can be weakened at least to local integrability."

**Local version.** Not found in a citable form.
- The half-line statement above is the nearest fetched result: the domain `(0,∞)` is still invariant under positive
  shifts, which a bounded interval is not.
- SEARCH only: L. Székelyhidi, "On the extension of exponential polynomials", Math. Bohem. 125 (2000) 365–370 (extension
  from subgroups, not from open sets); A. Járai, "Regularity Properties of Functional Equations in Several Variables",
  Springer 2005 (regularity theory for equations posed on open sets: measurable solutions are smooth). Járai's book is
  the most likely home of a citable local regularity theorem; I could not open it.

**Own proof sketch of the local statement for smooth `f` (OWN-PROVED as a sketch; have the symbolic algebraist check it).**
Let `I`, `J` be open intervals, `f ∈ C^∞(I+J)` and `f(x+y) = Σ_{k=1..n} g_k(x) h_k(y)` for `x ∈ I`, `y ∈ J`.
1. Take `n` minimal, so the `g_k` are linearly independent on `I` and the `h_k` on `J`. Pick `y_1..y_n ∈ J` with
   `det[h_k(y_m)] ≠ 0`. Then each `g_k` is a linear combination of the functions `f(· + y_m)|_I`, so
   `G := span{g_k} = span{f(· + y)|_I : y ∈ J}` and `G ⊂ C^∞(I)`. Symmetrically the `h_k` are smooth.
2. Differentiate in `y`: `f'(x+y) = Σ g_k(x) h_k'(y)`, so `f'(· + y)|_I ∈ G` for every `y ∈ J`. Hence `d/dx` maps `G`
   into `G`.
3. `G` is a finite-dimensional space of smooth functions invariant under `D = d/dx`. By Cayley–Hamilton every element
   satisfies `χ(D) u = 0` on `I`, a constant-coefficient linear ODE of order at most `n`. So `f` is an exponential
   polynomial on each `I + y`, hence on `I + J`.
For merely continuous `f` the same works after integrating the equation against test functions in `y`
(the classical regularity bootstrap, RECALLED from Aczél's book). D1 does not need that: `ell` is real-analytic.

**Why `ell(v) = log(lam + (1−lam) e^v)` is not an exponential polynomial on any interval (OWN-PROVED, two routes).**
- Complex route: `ell` is real-analytic on `R`; if it agreed with an exponential polynomial `E` on an interval it
  would agree on `R`, and `E` is entire, while `ell` has logarithmic singularities at
  `v = log(lam/(1−lam)) + iπ(2m+1)`.
- Real route: `ell'(v) = sigmoid(v − c)` with `c = log(lam/(1−lam))` is bounded on `R` with limits 0 and 1 at `∓∞`.
  A bounded exponential polynomial on `R` is a trigonometric polynomial (standard lemma, RECALLED), which has limits at
  `±∞` only if constant.

### 4.7 Sum-decomposition and latent dimension (question 7)

**[WFEPO19] FETCHED.** E. Wagstaff, F. Fuchs, M. Engelcke, I. Posner, M. Osborne, "On the Limitations of Representing
Functions on Sets", ICML 2019 (PMLR 97), arXiv:1901.09006. https://arxiv.org/abs/1901.09006
- Definition 2.2: `f` is sum-decomposable via `Z` if `f(X) = ρ(Σ_{x∈X} φ(x))` with `φ: X → Z`, `ρ: Z → R`;
  continuously sum-decomposable if `φ` and `ρ` are continuous.
- Theorem 4.1: "Let M > N ∈ N. Then there exist permutation invariant continuous functions f: R^M → R which are not
  continuously sum-decomposable via R^N."
- Theorem 4.3: "Let f: R^M → R be continuous. Then f is permutation-invariant if and only if it is continuously
  sum-decomposable via R^M."
- "Theorem 4.1 does not imply all functions require N=M. Some functions, such as the mean, can be represented in a
  lower dimensional space."

**[WFEOP22] FETCHED.** E. Wagstaff, F. Fuchs, M. Engelcke, M. Osborne, I. Posner, "Universal Approximation of Functions
on Sets", J. Mach. Learn. Res. 23(151) (2022), arXiv:2107.01959. Theorem 7: "Let M,N ∈ N with M > N, and let
I_M := [−1,1]^M. Then there exists a continuous permutation-invariant function f: I_M → R which has no continuous
approximate sum-decomposition via R^N."

**Multi-dimensional elements (our elements are pairs `(x_i, y_i)`, so `D = 2`), all FETCHED-ABS.**
- P. Tabaghi, Y. Wang, "Universal Representation of Permutation-Invariant Functions on Vectors and Tensors",
  arXiv:2310.13829: "a sum-decomposable model for general continuous multiset functions only requires a latent
  dimension of 2DN", with continuous encoder and decoder.
- P. Wang, S. Yang, S. Li, Z. Wang, P. Li, "Polynomial Width is Sufficient for Set Representation with
  High-dimensional Features", ICLR 2024, arXiv:2307.04001: latent dimension `poly(N, D)` suffices.
- N. Dym, S. Gortler, arXiv:2205.02956; T. Amir et al., NeurIPS 2023, arXiv:2306.06529; A. Zweig, J. Bruna,
  arXiv:2206.01266: related injectivity / width results; abstracts only, not needed for D1.
- **[Zaheer17] RECALLED.** M. Zaheer et al., "Deep Sets", NeurIPS 2017, arXiv:1703.06114. Not fetched.

**What these do and do not give D1.**
- They are existence statements over the class of all continuous invariant functions with scalar or vector elements.
  None gives a lower bound on the latent dimension of one named function. They cannot be cited as proof that JSD is
  not finitely streamable.
- They do force two hypotheses into any D1 impossibility theorem. First, `k` must be independent of `M`: for each
  fixed `M`, a continuous exact decomposition of JSD exists with `k ≤ 2·2·M` (Tabaghi–Wang with `D = 2`, `N = M`).
  Second, `T` must be regular: OWN-CONJECTURED (standard Hamel-basis argument, RECALLED) that with an arbitrary
  discontinuous `T` whose values are Q-linearly independent, `k = 1` already determines the multiset and hence any
  symmetric function.

### 4.8 Sketching information divergences (question 8)

**[GIM08] FETCHED-PDF.** S. Guha, P. Indyk, A. McGregor, "Sketching information divergences", Machine Learning 72
(2008) 5–19, DOI 10.1007/s10994-008-5054-x (conference version COLT 2007).
https://ac.cs.dartmouth.edu/Teach/CS49-Fall11/Papers/guha-sketchingdivs.pdf
- Abstract: "Our main result is an impossibility result that shows that no small-space sketches exist for the
  multiplicative approximation of any commonly used f-divergences and Bregman divergences with the notable exceptions
  of ℓ1 and ℓ2 where small-space sketches exist. We then present data-stream algorithms for the additive approximation
  of a wide range of information divergences."
- Model (Definition 1, paraphrased from garbled text): a stream of `m` items, each `(r, i)` with `r ∈ {p, q}` and
  `i ∈ [n]`; `p_i` is the fraction of `p`-items equal to `i`. Unit increments, empirical distributions.
- Theorem 7 ("Shift Invariance Theorem", paraphrased): for `φ: [0,1]^2 → R^+` with `φ(x,x) = 0` satisfying a
  shift-variation condition, any algorithm that estimates `Σ_i φ(p_i, q_i)` within a factor `α` with probability 3/4
  needs `Ω(n)` space, even with a constant number of passes. The exact condition (their eq. 2) was unreadable in my
  extraction: **check the original before quoting it.**
- Corollary 8: "Given an f-divergence D_f, if f is twice differentiable and f'' is strictly positive, then no
  polynomial factor approximation of D_f is possible in o(n) bits of space."
- "We note that ℓ1 and ℓ2^2, which can be sketched, are the only commonly used divergences that do not satisfy the
  relevant conditions."
- Theorem 13: one-pass additive approximation "for any bounded f-divergence". Theorem 14: "Any (ε,1/4)-additive-
  approximation of an unbounded D_f requires Ω(n) bits of space ... Any (ε,1/4)-additive-approximation of a bounded D_f
  requires Ω(ε^-2) bits".
- Open question in §5: "Our first open question concerns multiplicative approximation of information divergences in
  the aggregate data-stream model in which all elements of the form ⟨r,i⟩ appear consecutively for each i ∈ [n],
  r ∈ {p,q}. It is easy to (1+ε) multiplicatively approximate the Hellinger divergence in this model ... The
  Jensen-Shannon divergence is constant factor related to Hellinger and therefore there exists a constant factor
  approximation to Jensen-Shannon in O(polylog m) space. How much space is required to find an (1+ε)-approximation?"

**[AKMVV16] FETCHED.** A. Abdullah, R. Kumar, A. McGregor, S. Vassilvitskii, S. Venkatasubramanian, "Sketching,
Embedding, and Dimensionality Reduction for Information Spaces", AISTATS 2016 (PMLR 51), arXiv:1503.05225.
- "Guha, Indyk, and McGregor (2007) proved an impossibility result, showing that a large class of information
  divergences cannot be sketched in sublinear space, even if we allow for constant factor approximations. This result
  holds in the strict turnstile streaming model ... They left open the question of whether these divergences can be
  sketched in the aggregate streaming model, where each element of the stream gives the i-th coordinate of x or y in
  its entirety, but the coordinates may appear in an arbitrary order. We answer this in the affirmative for ... the
  Jensen–Shannon and χ² divergences."
- "A set of points P under the Jensen–Shannon (JS) or χ² divergence can be deterministically embedded into
  O(d²/ε log(d/ε)) dimensions under ℓ2² with ε additive error. The same space bound holds when sketching JS or χ² in
  the aggregate stream model." Corollary 13: a `(1+ε)` multiplicative factor "using O(1/ε² log(1/ε) log d) space".
- Method: "Quantizing and truncating the kernel yields the sketching result", the kernel of JS being
  infinite-dimensional. They cite "Fuglede and Topsøe (2004), and then ... Vedaldi and Zisserman (2012)" for the
  embedding of JS into an infinite-dimensional Hilbert space.

**[GMV06] FETCHED-ABS.** S. Guha, A. McGregor, S. Venkatasubramanian, "Streaming and Sublinear Approximation of Entropy
and Information Distances", SODA 2006, arXiv:cs/0508122. Tight bounds for bounded symmetric f-divergences in the
combined oracle model, including "optimal algorithms for estimating ... the Jensen-Shannon divergence and the Hellinger
distance".

**How the model differs from ours.**

| | Guha–Indyk–McGregor / Abdullah et al. | D1 |
|---|---|---|
| Input per item | a unit increment, or one coordinate of `p` or of `q` alone | the pair `(x_i, y_i)` jointly |
| What is given | counts or normalised probabilities | unnormalised logits; `Z_p`, `Z_q` known only at the end |
| Output | randomised approximation | deterministic, exact |
| Space measure | bits, polylog in `n` | `k` real numbers, `k` independent of `M` |
| Source of hardness | communication complexity of separated `p`- and `q`-updates | the shift `s = log(Z_p/Z_q)` inside `ell(d_i + s)` |

- OWN-PROVED (trivial). If `Z_p` and `Z_q` were known in advance, JSD would need two additive scalars:
  `Σ_i e^{x_i} ell(d_i + s)` and `Σ_i e^{y_i} [ell(d_i + s) − (d_i + s)]`. So JSD is exact with O(1) memory in **two**
  forward passes (pass 1: `Z_p`, `Z_q`; pass 2: the two sums). The D1 impossibility claim is specifically about one
  pass, equivalently about a mergeable statistic. The theorem statement should say so.
- OWN-PROVED, OWN-CHECKED. Write `J(σ) := −(lam/Z_p) Σ_i e^{x_i} ell(d_i + σ) − ((1−lam)/Z_q) Σ_i e^{y_i} [ell(d_i + σ) − (d_i + σ)]`
  for a free shift `σ`. Then `J` is concave (`ell(v)` and `ell(v) − v` are convex), `J'(s) = 0` at the true
  `s = log(Z_p/Z_q)` (both terms equal `±lam(1−lam) Σ p_i q_i / m_i`), and `|J''| ≤ 1/4`. Hence
  `JSD_lam = max_σ J(σ)` and `0 ≤ JSD_lam − J(σ) ≤ (σ − s)^2 / 8`. A one-pass evaluation at a guessed shift `σ` is a
  certified lower bound with an a-posteriori error bound, since `s` is known when the pass ends. Checked at
  `M = 2000`, `τ = 1`, `lam ∈ {0.5, 0.3}`: `|J'(s)| ≤ 7.7e-11` by central differences, `J''(s) = −0.19, −0.17`.
- OWN-PROVED, OWN-CHECKED. Exact adjoint, from `∂JSD/∂p_i = lam log(p_i/m_i)`, `∂JSD/∂q_i = (1−lam) log(q_i/m_i)` and
  the softmax Jacobian: `xbar_i = −lam p_i [ell(d_i + s) + KL(p||m)]`,
  `ybar_i = (1−lam) q_i [(d_i + s) − ell(d_i + s) − KL(q||m)]`. The streaming backward therefore needs only the four
  scalars `Z_p, Z_q, KL(p||m), KL(q||m)` per row. Checked against central finite differences on 8 coordinates:
  maximum deviation 6.7e-10 with `max |xbar| = 2.2e-4`.
- The lower bounds of [GIM08] do not transfer to D1, and D1's obstruction is not implied by them. The aggregate-model
  positive result of [AKMVV16] is the closest analogue of a finite-`k` approximate scheme: a truncated kernel.

### 4.9 Single-pass JSD or its non-decomposability (question 9)

Nothing found that states exact single-pass JSD over logits is impossible, or that gives such an algorithm. The
searches returned only the sketching literature above.

Pointers that bear on follow-up work:
- **[Nie19] FETCHED-ABS.** F. Nielsen, "On a generalization of the Jensen-Shannon divergence and the JS-symmetrization
  of distances relying on abstract means", Entropy 21(5) (2019) 485, arXiv:1904.04017. "we first show that the
  geometric mean is well-suited for exponential families, and report two closed-form formula for (i) the geometric
  Jensen-Shannon divergence between probability densities of the same exponential family".
- OWN-PROVED (two-line derivation, not checked numerically). For softmax laws the geometric-mean JSD is finitely
  streamable. With `G ∝ p^{1−α} q^α`, `Z_G = Σ_i e^{(1−α)x_i + α y_i}`:
  `KL(p||G) = α Σ_i p_i (x_i − y_i) − log Z_p + log Z_G`, and symmetrically for `q`. The statistics are
  `Σ e^{x_i}`, `Σ e^{y_i}`, `Σ e^{(1−α)x_i + α y_i}`, `Σ e^{x_i}(x_i − y_i)`, `Σ e^{y_i}(x_i − y_i)`: `k = 5`,
  exponential-polynomial in `(x_i, y_i)` as the Levi-Civita theorem requires.
- **RECALLED, unverified.** N. Harvey, J. Nelson, K. Onak, "Sketching and streaming entropy via approximation theory",
  FOCS 2008: entropy from a few moments by interpolation, the same idea as the finite-`k` approximation below.
  B. Fuglede, F. Topsøe, "Jensen-Shannon divergence and Hilbert space embedding", ISIT 2004 (cited by [AKMVV16]).

---

## 5. Could not find or could not verify

| Item | Status |
|---|---|
| Lower bound "3 products are necessary" for 2×2 slices | Not found. |
| Any scheme with fewer than 3 products for two generic 2-slice operands | Not found. |
| Ozaki, Mukunoki, Ogita 2025 "alternative form of AB" | Cited by [OUI25]; not fetched. |
| [OOOR12] body and its a-priori error statement | Paywalled; abstract only. |
| [BHLMP20] theorem text | Author PDF timed out; recalled only. |
| Carson–Ma arXiv:2611.03158 criteria | Abstract only. |
| `BFMMLA` pseudocode | Not fetched separately. |
| bf16-mode numerics of NVIDIA tensor cores | [FHMP21] tested binary16 inputs only. |
| Intel semantics from Intel's own SDM | Read through an unofficial mirror dated December 2023. |
| Written statement or proof of the rectangle identity | Not found outside Mamba-2 code. |
| Anything on backward memory of `ssd_minimal`'s einsum intermediates | Not found. |
| NeurIPS 2026 poster 149931 | Abstract only; no paper text. |
| [AK64] original text | HTTP 403; statements via [Alm13] and [Eng70]. |
| A local (bounded-interval) Levi-Civita theorem | Not found; Járai 2005 not opened. |
| [GIM08] eq. (2), the shift-variation condition | Unreadable in extraction. |
| [GW00] primary statement of the binomial bound | Recalled; supported by [SW10] and Maddison only. |
| [Zaheer17], Harvey–Nelson–Onak, Fuglede–Topsøe | Recalled only. |
| A lower bound on latent dimension for a specific function | Not found in the Deep Sets literature. |
| Any paper on exact single-pass JSD over logits | Not found. |

---

## 6. Testable statements handed to the swarm (all OWN; untested unless an item says OWN-CHECKED)

**A1 / A2**
1. Slice-monomial lower bound. In the model "each engine operand is an exactly bf16-representable linear combination
   of the slices of one matrix", 3 calls are necessary for `A_h B_h + A_h B_l + A_l B_h` on generic data. Hunter:
   look for non-generic structure (shared exponents, power-of-two relations) that breaks it.
2. Integer-slice exactness. With shared-exponent integer slices bounded by 255 and `K ≤ 258`, the engine product is
   bit-exact under RNE, round-to-odd and round-toward-zero accumulation in any order. Then the whole error of a
   2-slice scheme is truncation, bounded as in [UOI25] eq. (18) with `β = 8`, `k = 2`. Compare against the
   floating-point split at `C = 256`.
3. Worst case versus typical case. The symmetric 3-product floating-point scheme has componentwise bound
   `2^-15 |A||B| ≈ 3.05e-5 |A||B|` but 4.4e-6 to 4.5e-6 relative L2 on Gaussian data (§2.1). Precision analyst and
   hunter: find the data that attains the worst case inside the actual pipeline (`L o G` has a huge dynamic range,
   unlike Gaussian matrices) and decide whether the 1e-5 forward target needs `A_ll` there.
4. Rounding-mode robustness. Every A1 bound should be re-derived with accumulation constant `2 u32` and checked under
   a round-to-odd and a round-toward-zero accumulator, to cover Arm EBF=0 and NVIDIA.
5. Flush-to-zero rows. Construct rows with `<c_i, b_i> = 0` and all other terms decayed by `e^-80` with small `x`;
   predict O(1) row-wise relative error under DAZ/FTZ.
6. Rectangle versus differenced form. Conjecture: the differenced form has condition number
   `Σ_{t≥r} (|rowsum_t| + |colsum_t|) / |abar_r|`, which grows with the triangle `{i > j ≥ r}`, while the rectangle
   form has `Σ_rect |W| / |Σ_rect W|`. Build the adversarial family where the triangle dominates the rectangle.
7. Segsum error. Chunk-local fp32 cumsum difference has relative error about `2 u32 · max|S|` in `L_ij`; the
   additions-only segsum has about `u32 · |S_i − S_j| · (i − j)`-type growth. Measure both at `S_C − S_0 = −80`.
8. Reversal kill. State reversal across a chunk amplifies error by `exp(S_{s−1} − S_e)`; it fails for any chunk with
   total log-decay beyond about `ln(ε/u32)`.

**D1**
9. Two-pass exactness (OWN-PROVED, OWN-CHECKED, §4.8). JSD from `(Z_p, Z_q)` in pass 1 and two additive scalars in
   pass 2; the backward needs only `Z_p, Z_q, KL(p||m), KL(q||m)` and one streaming pass. Three streaming passes in
   total against two for KL.
10. One-pass impossibility, precise form (OWN-CONJECTURED). For every fixed `k`, there are no continuous (or `C^1`)
    `T: R^2 → R^k` and `F: R^k → R` with `F(Σ_i T(x_i, y_i)) = JSD_lam` for all `M` and all bounded logits. The
    reduction from a general `F` to the separable equation `ell(d + s) = Σ g_k(d) h_k(s)` on intervals is the step
    that needs a proof; the literature does not supply it.
11. One-pass approximation with geometric convergence (rate OWN-CONJECTURED, behaviour OWN-CHECKED). `|s| < 2τ`
    always. Accumulate both sums of §4.8 at `n+1` Chebyshev shifts `σ_j ∈ [−2τ, 2τ]` in the single pass
    (`k = 2(n+1) + 2` additive scalars) and interpolate at the true `s` afterwards. For every `d` the function
    `σ ↦ ell(d + σ)` has its singularities at imaginary part `±π`, so the Bernstein-ellipse bound (RECALLED) predicts
    error `O(ρ^{-n})` with `ρ = π/(2τ) + sqrt(1 + (π/(2τ))^2)`, uniformly in `M` and in the data.
    Observed worst error over 20 random instances (`M = 3000`, float64):

    | `τ`, `lam` | `ρ` | n=4 | n=8 | n=12 | n=16 | n=24 | n=32 |
    |---|---|---|---|---|---|---|---|
    | 1, 0.5 | 3.433 | 1.1e-3 | 8.6e-7 | 1.6e-8 | 7.9e-12 | 2.3e-15 | 2.0e-15 |
    | 1, 0.3 | 3.433 | 1.2e-3 | 1.7e-6 | 1.3e-8 | 1.4e-11 | 1.1e-15 | 1.4e-15 |
    | 2, 0.5 | 2.057 | 2.3e-2 | 3.3e-4 | 5.6e-6 | 1.0e-7 | 7.6e-11 | 1.8e-13 |

    Every entry above the float64 floor is below `ρ^{-n}`. So "JSD is not finitely streamable" is true only for exact
    evaluation; at `τ = 1`, `n = 16` (36 scalars per row) gave 7.9e-12 and 1.4e-11. The rate degrades as `τ` grows (`ρ → 1`); a
    piecewise or rational-in-`e^σ` basis is a job for the minimax synthesizer. Not checked: conditioning in binary32,
    the backward pass through the interpolant.
12. Variational lower bound (OWN-PROVED, §4.8): `0 ≤ JSD_lam − J(σ) ≤ (σ − s)^2/8` for any guessed shift `σ`, with
    `k = 4`. Follow-up: is `1/8` sharp, and what is the best `σ`-free bound from the statistics at two shifts?
13. Geometric JSD as an exactly streamable surrogate with `k = 5` (§4.9; OWN-CHECKED to 1.1e-16 at `M = 500`).

---

## 7. Local copies

- Downloads (untrusted data, one directory per source): `/workspace/claude-work/scratch/coord1/lit-scout/dl/<name>/`.
- Helper scripts: `/workspace/claude-work/scratch/coord1/lit-scout/bin/` (`get.sh`, `html2text.py`, `pdf2text.py`,
  `qcheck.py`, `show_issue.py`, `grep_issue.py`).
- `check_own.py` produces every OWN-CHECKED number in this file (seed 20261203, a few seconds):
  `OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 python3 /workspace/claude-work/scratch/coord1/lit-scout/bin/check_own.py`.
  It imports `verify/float_formats.py` read-only for `rn_1_8_7`.
- `qcheck.py` re-checks that 49 of the verbatim quotes above occur in the downloaded text
  (`python3 -I bin/qcheck.py /workspace/claude-work/scratch/coord1/lit-scout/dl`). Last run: 47 found; the two misses
  were wrong directory names in the check list (`uchino_perf` and `streamkl` hold abstracts only; the quotes are in
  `uchino_perf_full` and `streamkl_full`, verified separately).
