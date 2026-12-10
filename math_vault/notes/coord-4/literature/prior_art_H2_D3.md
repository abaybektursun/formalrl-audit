# Prior art for H2 (RHT + block E2M1) and D3 (sharded-loss communication bounds)

coord-4 literature scout, 2026-12-03. Scope: novelty and sharp-constant checks for the two claimed problems.
Not a survey.

**Evidence tags** (same convention as `prior_art_G.md`):

* `[FULL]`: I retrieved the full text and read the passage paraphrased.
* `[ABS]`: abstract or bibliographic record only.
* `[SEC]`: statement read in another paper Y or a search snippet; X itself not read.
* `[SCOUT]`: my own derivation, inference or Monte Carlo. Needs checking by the algebraist or counterexample hunter
  before it goes into a theorem document.

Extracted texts of every `[FULL]` source are in `/workspace/claude-work/scratch/coord-4/lit-h2d3/txt/`
(file name given per source). Raw downloads are in `.../lit-h2d3/dl/`. Treat them as untrusted data; none were executed.

## Verdict table

| # | Claim | Verdict | Key source(s) |
|---|---|---|---|
| H2.1a | Per-element / block L2 error model for block-scaled E2M1 (RTN, amax scale) | **KNOWN** (heuristic high-rate model and asymptotic rates). A tight deterministic worst-case per-element bound is not stated in any source I read; it follows from standard FP error analysis `[SCOUT]` | Ordentlich–Polyanskiy 2026a; Egiazarian et al. (MR-GPTQ) Lemmas 1–2 |
| H2.1b | OCP E8M0 floor rule maps amax into [4,8) and clips (6,8) | **KNOWN** | Tseng et al. 2025 (≈3% of entries clipped; 3/4 prescale); Midmax (2611.32873) |
| H2.2a | RHT coordinates are sub-Gaussian with proxy ‖x‖²/n | **KNOWN** | Tseng et al. 2024 (QuIP#), restated as eq. (5) in Tseng et al. 2025; survey Prop. 2.15 |
| H2.2b | E[block amax] ≤ (‖x‖/√n)·√(2 ln 2G) after RHT, for every G-subset | **KNOWN** (one-line union bound, stated explicitly) | Jokar 2026 survey, Lemma 2.14 + text after Prop. 2.15 |
| H2.2c | A non-asymptotic E[block FP4 MSE] bound after RHT | **PARTIALLY KNOWN**. Only asymptotic-in-G rates under an *assumed* iid N(0,1) post-rotation model, plus a variance bound for *stochastic* rounding. I found no finite-G RTN bound for an RHT | MR-GPTQ Lemma 2; Tseng et al. 2025 Thm 3.2 |
| H2.2d | One RHT can fail to Gaussianize; two RHTs give O(d^-1/2) marginals | **KNOWN** | Ben-Basat et al. 2026 |
| H2.3a | Exact global MSE-optimal *continuous* scale by breakpoint enumeration | **KNOWN** (any fixed codebook, O(NK log K) after sorting) | Idelbayev et al., CVPR 2021 |
| H2.3b | Exact optimum over *hardware-representable* (E4M3) scales; bounded sweep | **KNOWN** (exhaustive sweep is exact; proven sweep window [-3,+7] codes for MSE at G=16) | ScaleSearch (2605.12464); ScaleSweep (2606.07618) Lemmas 4.1–4.3 |
| H2.3c | Reported gains of MSE scale search over amax | **KNOWN**: −27% MSE NVFP4, −8% MXFP4, −26% synthetic Gaussian (ScaleSearch); 4/6 rule gives perplexity gains | ScaleSearch; Four Over Six |
| H2.4 | Rotation can *increase* block-FP4 error | **PARTIALLY KNOWN**. Asymptotic and empirical evidence that it hurts NVFP4 at G=16 and that global rotation hurts MXFP4. On ideal FP grids it can hurt matmul error via anti-alignment. No single-vector *proof* with an explicit input was found | MR-GPTQ; Jokar 2026 survey §8.2; NVIDIA NVFP4 pretraining; Shao et al. 2511.04214 |
| D3.1 | Abelson: #real messages ≥ rank ∂²f/∂x∂y (C² protocols) | **KNOWN**, exact statement below (two parties, total messages, any number of rounds) | Abelson 1980, as restated in Luo–Tsitsiklis 1993 Thm 5.1 |
| D3.1' | One-way local complexity = dim span{∂f/∂xᵢ(x*,·)} | **KNOWN** | Abelson 1978 (TCS 6), as restated in Luo–Tsitsiklis 1993 Thm 3.1 |
| D3.2 | Finite-dim translation-invariant spaces of C(ℝ) are exponential polynomials | **KNOWN** (Anselone–Korevaar 1964; extensions by Engert 1970, Székelyhidi 1982) | Almira 2013; Engert 1970 |
| D3.2' | Dilation version on (0,∞): basis u^λ (log u)^k | **KNOWN as an immediate corollary** via u = e^t `[SCOUT]`. Not seen stated for f-divergences | — |
| D3.2'' | Classification of f-divergences D_f(softmax x ‖ softmax y) that admit one-round sharded evaluation with O(1) scalars | **NOT FOUND** (apparently new). The closest is Guha–Indyk–McGregor 2008, which uses a *different* partition (p vs q in a stream) | GIM 2008 |
| D3.3a | Online softmax / (max, sum) merge | **KNOWN** | Milakov–Gimelshein 2018 |
| D3.3b | Vocab-parallel CE uses 3 all-reduces (unfused) or 2 (fused: MAX, then SUM of [pred_logit, sumexp]) | **KNOWN** (checked in source code) | Megatron-Core `ops/loss/{cross_entropy,fused_cross_entropy}.py` |
| D3.3c | Forward+backward vocab layer with 1 "communication barrier" | **KNOWN**, but a barrier is not a round: inside it there are still sequential AllReduce(max) → AllReduce(sum) → Reduce(∇X) | Yeung et al. 2024 (2411.05288) Alg. 2 |
| D3.3d | Round-complexity lower bounds for sharded softmax / CE / KL / JSD | **NOT FOUND** | — |

Nothing in the H2/D3 problem statements is **contradicted** outright. Two framings must be narrowed (last section).

---------------------------------------------------------------------------------------------------
## H2. Randomized Hadamard + block E2M1 quantization

Grid: E2M1 magnitudes {0, 0.5, 1, 1.5, 2, 3, 4, 6}. Steps are 0.5 on [0,2], 1 on [2,4], 2 on [4,6].
NVFP4: G=16, E4M3 block scale, FP32 tensor scale. MXFP4: G=32, E8M0 block scale.

### H2.1 Known L2 / MSE bounds

1. **Ideal-FP (IEIN) high-rate model.** Ordentlich & Polyanskiy, *High-Rate Quantized Matrix Multiplication I*,
   arXiv:2601.17187 (2026), §B, eqs. (13)–(18). `[FULL]` `op26a.txt`. They model Q_FP(z) = z(1 + ρ_z ē_z) with
   ē_z ~ U(2^-M[−½,½)), ρ_z = 2^-U, U ~ U[0,1), all independent (exact under their dithered-absmax scheme). For a dot product:
   E[e²] ≲ 2·C_FP·2^{-2M}/12 · Σᵢ xᵢ²yᵢ² = (‖x‖²‖y‖²/n²)·2^{-2R_eff}·Δ_FP(x,y), with C_FP = E[2^{-2U}] ≈ 0.541,
   R_eff = M + ½ log₂(12/C_FP) ≈ M + 2.2356, and **Δ_FP(x,y) = n Σᵢ (xᵢ²/‖x‖²)(yᵢ²/‖y‖²)**.
   *Single-vector corollary* `[SCOUT]`: in the same model, E‖x − Q(x)‖² ≈ C_FP·2^{-2M}/12·‖x‖². This is **rotation-invariant**.
   For E2M1 (M=1) it gives a relative MSE of ≈ 0.541/48 ≈ **1.13e-2**. Therefore any rotation effect on single-vector block-FP4 MSE
   comes only from what the model ignores: the subnormal/dead zone {0, 0.5}, saturation at 6, and the scale (amax pinning, E8M0 / E4M3 rounding).
2. **Egiazarian et al. (MR-GPTQ)**, *Bridging the Gap Between Promise and Performance for Microscaling FP4 Quantization*,
   arXiv:2509.23202v2, ICLR 2026. `[FULL]` `mrgptq.txt` §3.
   Their model: native data are Laplace and rotated data are N(0,1). The rotated model is **assumed and validated by fitting**, not proven for RHT. The scale is unquantized, s = max|Xᵢ|.
   * Lemma 1: for x ~ N(0,I_G) and a Hadamard rotation, MSE on the original top coordinate = (1/G)E‖ε_y‖² = per-element MSE.
     Remark 2: with no rotation, absmax scaling gives MSE_top = 0.
   * Lemma 2 (rates): with the dead-zone half-width δ = q_min/2 in normalized units, R(G) := 1 − MSE(G) satisfies
     R_Laplace(G) = Θ((log G)² G^{−δ}) and R_Normal(G) = Θ(√(log G) G^{−δ²}). This predicts a **crossover**: rotation hurts at small G and helps at large G.
     (For E2M1, q_min = 0.5/6 = 1/12, so δ = 1/24 `[SCOUT]` arithmetic.)
   * §3.2 / Lemma 4: with E4M3 scales the top element inherits E4M3 precision. With E8M0 scales it inherits E2M1 precision.
3. **Tseng, Yu, Park**, *Training LLMs with MXFP4*, arXiv:2502.20586 (AISTATS 2025). `[FULL]` `mxfp4train.txt`.
   The OCP rule shared_exp = ⌊log₂ m⌋ − 2 maps the block max into [4,8), so values in (6,8) are clipped ("roughly 3% of entries").
   Their fix: prescale by 3/4, then stochastic rounding (SR), giving an unbiased estimate of 3/4·x.
   Thm 3.2 (SR): Var[Q(A)ᵀQ(B)] = O(bΔ⁴‖A‖∞‖B‖∞). With RHT, w.p. ≥ (1−ε)², it is O(Δ⁴‖A‖‖B‖ log(2b/ε)). Δ is the largest gap in the grid.
4. **Midmax** (arXiv:2611.32873, 2026) `[FULL]` `mxfp4interact.txt` §2–3. Same clipping diagnosis. It rounds the E8M0 exponent up
   when the scaled max ≥ v_mid = 7 (E2M1). It improves on floor rounding in 67% of A4W4 configurations.
5. **Four Over Six** (Cook et al., arXiv:2512.02010v3) `[FULL]` `fouroversix.txt` §2. NVFP4 error is dominated by FP4 rounding of
   *near-maximal* values (scaled values around 5, with smaller spikes at 2.5 and 3.5). E4M3 scale error has minimal effect on downstream accuracy.
6. **Deterministic worst-case bound** `[SCOUT]`, not found stated in any source I read. Take a real scale s = amax/6, RTN, ties excluded, uᵢ = xᵢ/s ∈ [−6,6].
   E2M1 has p = 2 significand bits, so the tight RTN relative bound is 2^{-p}/(1+2^{-p}) = **1/5** in the normal range. The absolute bound is 0.25 in the subnormal range. Hence
   **|xᵢ − Q(xᵢ)| ≤ max(|xᵢ|/5, amax/24)**, with equality at |uᵢ| ∈ {0.25, 0.75, 1.25, 2.5, 5}, and
   ‖x − Q(x)‖² ≤ Σᵢ max(xᵢ²/25, amax²/576). Quantizing the scale to E4M3 (relative error ≤ 1/17) can push the max element just above 6. With saturation, this adds at most ≈ 6/17·s to that element.
7. **Monte Carlo reference values** `[SCOUT]`: 20 000 blocks, seed 0, real (unquantized) scale. Script:
   `/tmp/claude-1000/-workspace-claude-work/2b7a1091-99c8-40b9-b811-5dd80eaee9ee/scratchpad/fp4mc.py`. MSE per element for unit variance:

   | input | G | amax/6 | OCP E8M0 floor | best continuous scale (grid search, amax/s ∈ [3,8]) |
   |---|---|---|---|---|
   | N(0,1) | 16 | 8.91e-3 | 1.39e-2 | 6.12e-3 (−31%) |
   | N(0,1) | 32 | 1.02e-2 | 1.32e-2 | 7.83e-3 (−23%) |
   | Laplace | 16 | 8.40e-3 | — | — |
   | Laplace | 32 | 1.05e-2 | — | — |

   Cross-checks: Quartet (arXiv:2505.14669v4, Table 2, `[FULL]` `quartet.txt`) reports Gaussian MSE 1.37e-2 for RTN-AbsMax MXFP4 and
   1.32e-2 for Hadamard+RMSE clipping (QuEST). This matches the OCP column. **Laplace < Gaussian at G=16 but Laplace > Gaussian at G=32**, so
   the MR-GPTQ crossover falls between 16 and 32 in this model.

### H2.2 Sub-Gaussianity after RHT; E[amax]; block MSE

* **Tseng et al. 2025, eq. (5)** `[FULL]`, citing Tseng et al. 2024a (QuIP#): P(|eᵢᵀHSx| ≥ a) ≤ 2 exp(−a²k / (2‖x‖²)) for block size k.
  QuIP# (arXiv:2402.04396) Lemma A.3 `[FULL]` `quipsharp.txt` proves the matrix-incoherence version:
  max |eᵢᵀHSUeⱼ| ≤ √((2/n)·log(2n²/ε)) w.p. ≥ 1−ε (the PDF extraction of the normalizer is garbled; check the original).
* **Jokar**, *Transforms for LLM Quantization: The Great Inversion and Format Co-Design*, arXiv:2608.25188 (Aug 2026, survey of 200 works).
  `[FULL]` `inversion.txt` pp. 15–16. Statements:
  * Lemma 2.14: for z₁..z_G mean-zero sub-Gaussian with proxy τ², E maxₖ|zₖ| ≤ τ√(2 ln 2G) and P[max ≥ t] ≤ 2G e^{−t²/2τ²}. Only the marginals are needed, so dependence is irrelevant.
  * Prop. 2.15 (credited to Suresh et al. 2017; Chee et al. 2023; Tseng et al. 2024a): R = HD (random signs) or Haar. Then the coordinates of Rw are
    identically distributed and sub-Gaussian with proxy ‖w‖²/d. A deterministic H, or a random signed permutation, gives no such guarantee
    (counterexample: w = Hᵀe₁ maps to e₁).
  * Text after Prop. 2.15: **for every G-subset, E max_{k∈g}|(Rw)_k| ≤ (‖w‖/√d)·√(2 ln 2G)**. A per-group crest-factor bound does *not*
    follow, because the realized group RMS can collapse. Example: Sylvester H, d=2048, w with equal mass on coordinates 1 and 1025. The two columns agree on the
    first group, so that group's RMS is 0 or √2·τ with probability ½ each. In general σ_g² = τ²Σ_c (A_c^(g))²/‖w‖², where the classes are indices
    congruent mod G. If w has at most one coordinate per class, then σ_g = τ for every group and every sign draw.
* **Ben-Basat, Kuszmaul, Mitzenmacher, Portnoy, Vargaftik**, *Quantizing With Randomized Hadamard Transforms: Efficient Heuristic Now
  Proven*, arXiv:2605.06014v2 (2026). `[FULL]` `benbasat.txt`.
  * One RHT on (1/√2, 1/√2, 0, …, 0) gives coordinates in {0, ±√2/d} (as printed), not a near-Gaussian law.
  * For worst-case inputs, the single-RHT coordinate tail can be ≈ 3.2× the Gaussian tail (citing the QUIC-FL analysis).
  * Composing **two** RHTs puts every fixed coordinate's marginal within O(d^{-1/2}) of N(0,1) in Kolmogorov and W₁ distance.
  * Three RHTs give decaying dependence across fixed-size blocks, which vector quantization needs.
* **PeRQ** (arXiv:2601.22347v2, 2026) `[FULL]` `perq.txt`. Prop. 3.1 is deterministic: ‖XR‖∞ ≤ δ√d‖X‖∞ with δ = ‖X‖₁/(d‖X‖∞), i.e. ‖XR‖∞ ≤ ‖X‖₁/√d.
  Prop. 3.2 is the block-Hadamard version. In the deterministic worst case, post-rotation outliers are minimized when the ℓ₁ mass is equal across blocks.
* **Quantitative block MSE after rotation**: only MR-GPTQ Lemma 2 (asymptotic, assumed Gaussian) and the SR variance bound of Tseng et al. 2025.
  **No finite-G, RTN, RHT-specific E[block-MSE] bound was found.** This is a genuine gap that H2 could fill. It needs either the two-RHT
  Berry–Esseen route (Ben-Basat) or a direct Rademacher-sum argument.

### H2.3 MSE-optimal versus amax block scale

* **Exact continuous optimum is known.** Idelbayev, Molchanov, Shen, Yin, Carreira-Perpiñán, Alvarez, *Optimal Quantization Using Scaled
  Codebook*, CVPR 2021. `[FULL]` `idelbayev.txt`. Problem: min_{α, assignment} Σₙ (wₙ − α c_{zₙ})² for **any** fixed codebook C.
  For fixed α the optimal assignment is nearest-codeword (this includes saturation). The α-axis splits into O(NK) regions at breakpoints α = wₙ/m_k,
  where m_k are codeword midpoints. Each region has a closed-form optimal α, computed from prefix sums. Total time O(NK log K) after sorting.
  They note earlier literature believed the problem "hard" or exponential. **Exact per-block FP4 scale optimisation by breakpoint
  enumeration is therefore not new.** For G=16, K=8, there are at most 16·7 = 112 breakpoints `[SCOUT]` arithmetic.
* **Hardware-representable scales.** ScaleSearch (Gupta et al., *Search Your Block Floating Point Scales!*, arXiv:2605.12464, MLSys 2026)
  `[FULL]` `scalesearch.txt` §4. It sweeps integer offsets f of the E4M3 bit pattern of roundE4M3(amax/6) and keeps the MSE-best one.
  A full sweep (f ∈ [−127,127]) is exactly optimal; in practice f ∈ [−2, 6]. The optimal offsets cluster at 0 and 4–5 (≈ 1.5× scale, i.e. the 4/6 effect).
  Reported: **−27% MSE for NVFP4, −8% for MXFP4, −11% for MXFP6; ≈26% on synthetic Gaussian data**. The gain shrinks with block size.
  For MXFP4, only two offsets are ever used and "no offset" is the most common.
* **Proven sweep window.** ScaleSweep (Lin & Wan, arXiv:2606.07618, 2026) `[FULL]` `scalesweep.txt` §4.
  * Lemma 4.1: if s > max|xᵢ|/3.5 then L(s) ≥ L(s/2). So the optimum is ≤ (12/7)·s_base, where s_base = amax/6.
  * Lemma 4.3: for n = 16, if (11/7)·s_base^FP8 ≤ 448, then argmin over E4M3 scales ≥ (4/5)·s_base^FP8.
  * In bit-pattern terms: offsets [−3, +7] for MSE and [−8, +7] for weighted MSE.
  * Restated `[SCOUT]`: the MSE-optimal real scale satisfies amax/s* ∈ [3.5, 7.5] for G=16. That is a provable bracket H2 can reuse.
* **Four Over Six** `[FULL]`: per block, choose amax→6 or amax→4 by MSE. MSE works better than L1 or max-error.
  The tensor-scale constant 448 is replaced by 256 so that a 1.5× block scale stays representable in E4M3 (256·1.5 = 384).
  It cannot work for MXFP4, because E8M0 has no 1.5× step.
* MR-GPTQ `[FULL]`: alternating optimization of the tensor scale and block scales. It helps NVFP4 without rotation. For rotated MXFP4,
  a single static value is enough. SoScale (arXiv:2611.16426) `[ABS]`: Hessian-weighted scale-code search plus GPTQ.
  OSFP4 (arXiv:2610.08231) `[ABS]`: joint diagonal smoothing and block scales for NVFP4.

### H2.4 Can rotation increase block-FP4 error?

* **MR-GPTQ** `[FULL]`: "rotations improve MXFP4 accuracy, but hurt NVFP4" (abstract and §3, backed by the asymptotic Lemma 2 crossover).
  In Fig. 3, MSE_rel at G=16 gets worse with Hadamard on Laplace samples and on real Llama-3.1-8B tensors. §5: for RTN, adding a
  Hadamard to NVFP4 hurts accuracy.
* **Jokar 2026 survey §8.2** `[FULL]` pp. 58–59.
  * Measured SQNR on real activation groups (G=128, 4-bit AbsMax): INT4 goes 13.1 → 19.3 dB, FP4 goes 16.6 → 19.4 dB. FP gains less, but still gains.
  * The sign reversal for FP is attributed to Ordentlich–Polyanskiy 2026a: real weight–activation pairs are *anti-aligned* (Δ_FP < 1), and a common rotation drives Δ_FP back toward 1.
    This is a **matmul** effect. Under the IEIN model, single-vector error is rotation-invariant `[SCOUT]`, see H2.1.
  * Global QuaRot Hadamard on MXFP4 scores 6.4 points below plain per-block RTN; a block-diagonal Hadamard helps. The survey leaves this unexplained.
  * Toy example at G=2: x ∝ (1,0,0,1). Every randomized *global* Hadamard pays Σ_g M_g² = E (the ceiling). Every group-aligned block pair pays the floor E/G.
* **NVIDIA, Pretraining LLMs with NVFP4**, arXiv:2509.25149v2 §4.2 `[FULL]` `nvfp4pre.txt`.
  * RHT shows "no measurable benefit for Fprop and Dgrad at smaller scales", so it is applied to Wgrad inputs only.
  * They choose d = 16: better than d = 4, similar to d = 128.
  * Random signs matter only for larger models and longer horizons. One sign vector is shared across all layers.
* Shao et al., *Block Rotation is All You Need for MXFP4 Quantization*, arXiv:2511.04214 `[ABS]`: global rotation conflicts with power-of-two scales; block-aligned rotation fixes it.
  Midmax paper (2611.32873) `[ABS]`: NVFP4 gains less from rotation than MXFP4.
  Chen et al., INT vs FP, arXiv:2510.25602 `[ABS]`: with Hadamard, NVINT4 can beat NVFP4.
* **No explicit single-input proof that RHT strictly increases block-FP4 MSE was found.** Candidate counterexamples `[SCOUT]` for the hunter to verify:
  1. Any block already on the scaled grid has zero error; after rotation it is generically off-grid.
     Concrete: G=2, x = (6,4)·s. Then H x/√2 ∝ (10, 2)/√2. Rescaled, 10→6 and 2→1.2, which rounds to 1, so the error is > 0.
  2. Caution: e₁ and (1/√2)(e₁+e₂) are **not** counterexamples. After one RHT, every nonzero entry has equal magnitude, so both inputs are exactly representable before and after.
  3. Distributional version: iid Laplace at G=16 has lower expected MSE than Gaussian (Monte Carlo above). So a Haar rotation, which makes block entries nearly Gaussian, increases expected NVFP4-style MSE at G=16 with a real scale.

---------------------------------------------------------------------------------------------------
## D3. Communication lower bounds for sharded losses

### D3.1 Abelson; Luo–Tsitsiklis: exact statements and hypotheses

Sources:
* Abelson, *Lower bounds on information transfer in distributed computations*, J. ACM 27(2):384–392 (1980), DOI 10.1145/322186.322200.
  Earlier versions: MIT-LCS-TM-102 (1978) and FOCS 1978, pp. 151–158. **Not read**: MIT DSpace returned HTTP 429. `[ABS]` (bibliographic).
* Luo & Tsitsiklis, *On the communication complexity of distributed algebraic computation*, J. ACM 40(5):1019–1047 (1993),
  https://www.mit.edu/~jnt/Papers/J047-93-luo-algebr.pdf. `[FULL]` `luo93.txt`. All Abelson statements below are `[SEC]` via this paper.
* Tsitsiklis & Luo, *Communication complexity of convex optimization*, J. Complexity 3:231–243 (1987). `[SEC]` (bit model, ε-accuracy). Not needed.

**Model** (LT93 §1.1). Two processors. P₁ holds x ∈ ℝ^m, P₂ holds y ∈ ℝ^n. Each message is a *real number* given by a function of the sender's input and all earlier messages.
The complexity counts the **total number of messages** in a two-way protocol, which may use any number of rounds. One processor outputs f via a final evaluation function h.
Protocol classes (Table I): Π₁ C¹, Π₂ C², Π_∞ C^∞, Π_rat rational, Π_poly polynomial messages with rational final function, Π_lin linear messages.
Smoothness is essential. With no smoothness, one message suffices, by interleaving the digits of x (LT93 p. 1021).

* **Theorem 5.1 (Abelson 1980).** Let f be C² on an open D_f ⊆ ℝ^m × ℝ^n. For any open D ⊆ D_f and any p ∈ D:
  **C₂(f; D) ≥ rank H_xy(f)(p)**, where H_xy is the m×n matrix [∂²f/∂xᵢ∂yⱼ].
  Corollary 5.1 takes the maximum over p ∈ D. The proof is in [Abelson 1980] for real f on ℝ^{m+n}; LT93 note it also holds over ℂ.
* **Corollary 5.2 (LT93).** C₂(f; D) ≥ max_{p∈D, c∈ℝ} rank( H_xy f(p) + c ∇_x f(p) ∇_y f(p)ᵀ ). The displayed formula was lost in extraction.
  I reconstructed it from the printed proof (apply Thm 5.1 to g∘f with c = g″/g′). It improves the bound by at most 1. Example: a linear f has C = 1, while Thm 5.1 gives 0.
* Tightness: Thm 5.2 says f = xᵀQy has C₁ = rank Q, achieved by a **one-way linear** protocol (SVD).
  Thms 5.3–5.4: tight for f = g(x+y) with g a homogeneous polynomial in ≤ 4 variables (via Gordan–Noether).
  Not tight in general: §6, entry of (x+y)⁻¹ for n×n matrices needs ≥ n² − 1 messages for rational protocols, while Abelson gives only Ω(n).
  Thm 5.6: C₂(fg) ≥ max_{V(f)} rank H_xy(f) − 2 for coprime polynomials.
* **One-way, Theorem 3.1 (Abelson 1978, TCS 6:41–67).** Let f be C^∞.
  (a) C_∞(f; D) ≤ r iff f(x,y) = h(y, m₁(x), …, m_r(x)) on D, with smooth mᵢ and h.
  (b) Around any (x*, y*) there is an open D with C_∞(f; D) ≤ r **iff dim span{ y ↦ ∂f/∂xᵢ(x*, y) : i = 1..m } ≤ r**.
  The span is taken in functions of y near y*. LT93 footnote: Abelson proved this for Π₁ (C¹); the proof carries over.
  The local bound says nothing about global tightness, and the messages need not be polynomial even for polynomial f. LT93 §3 fixes this for polynomials:
  polynomial protocols cost at most +1 message and work on almost all of ℝ^{m+n}.
  Thm 3.2 (s functions): C_∞(f; D) ≥ max rank[∇_x g_i^α(x,y)] over all y-derivatives g_i^α.
* **What is not covered** `[SCOUT]`:
  * There is no P-party version. For P shards, apply the two-party bound to each cut (S | Sᶜ). This bounds the messages crossing the cut, not the collective rounds.
  * No result counts rounds.
  * Floating-point range safety (the reason for the MAX all-reduce) is outside the model.

### D3.2 Exponential polynomials (Anselone–Korevaar)

* Anselone & Korevaar, *Translation invariant subspaces of finite dimension*, Proc. AMS 15:747–752 (1964). **Not read** `[SEC]`, statements via:
  * Almira, arXiv:1303.4089 §1 `[FULL]` `almira13.txt`. A finite-dimensional translation-invariant subspace of C(ℝ), or of distributions, is the solution space of a
    constant-coefficient linear ODE, with basis t^{k−1}e^{λt}, λ ∈ ℂ. Invariance under **two** translations h₁, h₂ with h₁/h₂ ∉ ℚ already suffices.
    On **(0,∞)**, invariance under a sequence hₖ ↓ 0 suffices. That gives a *local* version, which is what a neighbourhood-only argument needs.
  * Engert, *Finite dimensional translation invariant subspaces*, Pacific J. Math. 32(2) (1970) `[FULL]` `engert70.txt`: the same for **measurable** functions (a.e.) on
    σ-compact LCA groups. The continuous case is credited to Anselone–Korevaar and to Loewner.
  * Székelyhidi, Pacific J. Math. 103 (1982) `[SEC]`: continuous functions on arbitrary commutative topological groups.
    Levi-Civita equation f(x+y) = Σᵢ gᵢ(x)hᵢ(y): solutions are exponential polynomials `[SEC]`.
* **Dilation corollary** `[SCOUT]`: substitute u = e^t. A finite-dimensional dilation-invariant subspace of C(0,∞) has basis u^λ(log u)^k.
  Hence span{u ↦ f(cu) : c near 1} is finite-dimensional iff f(u) = Σⱼ pⱼ(log u) u^{λⱼ}.
* **Proposed application** `[SCOUT]`. With p = softmax(x), q = softmax(y) and coordinates sharded, D_f = (1/Z_q) Σᵢ e^{yᵢ} f(c·e^{xᵢ−yᵢ}) where c = Z_q/Z_p.
  A one-round O(1)-scalar evaluation needs finite span of f(c·) (via Thm 3.1(b) applied to a cut).
  * Inside the class: KL (u log u), reverse KL (−log u), χ², squared Hellinger, α / Tsallis / power divergences, and Rényi (log of a power sum).
  * Outside it: JSD and skew JSD_λ (log(1+u) terms), total variation, triangle discrimination.
  **I found no paper stating this classification.**
* Closest prior art: Guha, Indyk, McGregor, *Sketching Information Divergences*, COLT 2007 / Machine Learning 72 (2008).
  `[FULL]` `gim07.txt`. Their partition is different: decomposable d(p,q) = Σφ(pᵢ,qᵢ) with p and q given as a stream, which is in effect an x-vs-y split.
  * Shift Invariance Theorem (Thm 7).
  * Corollary 8: if f is C² with f″ > 0, there is no polynomial-factor approximation of D_f in o(n) bits.
  * For bounded D_f, additive approximation is possible in a single pass.
  The results do not transfer directly to coordinate sharding, where pᵢ and qᵢ sit on the same shard.

### D3.3 One-pass and sharded softmax / CE prior art

* Milakov & Gimelshein, *Online normalizer calculation for softmax*, arXiv:1805.02867 (2018) `[ABS]` + `[SEC]`. One pass computes the max and the normalizer together;
  memory accesses per element drop from 4 to 3; up to 1.3× (softmax) and 5× (softmax + top-k). The (m, s) merge is associative.
* **Megatron-Core** source `[FULL]`: https://raw.githubusercontent.com/NVIDIA/Megatron-LM/main/megatron/core/ops/loss/cross_entropy.py
  (lines ≈220–254) and `fused_cross_entropy.py` (lines ≈123–158).
  * Unfused: AllReduce(MAX, logits_max), AllReduce(SUM, predicted_logits), AllReduce(SUM, sum_exp_logits). That is **3 collectives**.
  * Fused: AllReduce(MAX), then one AllReduce(SUM) of `torch.cat((predicted_logits, sum_exp_logits))`. That is **2 rounds**, with 1 + 2 scalars per token.
* Yeung et al., *Balancing Pipeline Parallelism with Vocabulary Parallelism*, arXiv:2411.05288 `[FULL]` `vocabpar.txt` §4.3–4.4.
  * Eq. (5): softmax(Y) = softmax′(Y)·sum′·e^{m′−m}/sum, using the local max and sum.
  * Alg. 1: 2 barriers. Alg. 2: **1 barrier for forward + backward**, by precomputing A = softmax′(Y)W and B = GW and then reducing ∇X = Reduce(A·rescale − B).
  * A "barrier" groups communications. Inside it there are still sequential AllReduce(m) → AllReduce(sum) → Reduce(∇X).
* Sharded KD / KL in NeMo-RL, NeMo-AutoModel and DisaggKD (arXiv:2610.17644) `[SEC]`: all use the MAX + SUM all-reduce pattern. No lower bounds.
* **Round-complexity lower bounds for sharded softmax, CE, KL or JSD: none found** (searched arXiv, the systems docs above, and general web).

---------------------------------------------------------------------------------------------------
## Novelty framings to narrow, and sharpened conjectures

1. **H2**: do **not** claim exact per-block MSE-optimal scale search as new. Cite Idelbayev et al. 2021 for continuous scales, and
   ScaleSearch / ScaleSweep for E4M3 codes, including the proven [−3, +7] code window at G=16.
   Do **not** claim the sub-Gaussian amax bound as new (Tseng et al.; Jokar Lemma 2.14).
   New contributions could still be:
   * (a) a finite-G, RTN, single- or two-RHT E[block-MSE] bound with explicit constants;
   * (b) an explicit, verified input family on which RHT strictly increases NVFP4 / MXFP4 block MSE, with a proof;
   * (c) a proof that under exact FP (IEIN) single-vector MSE is rotation-invariant, so every rotation effect is a dead-zone / saturation / scale effect.
   Testable conjecture `[SCOUT]`: for iid Laplace blocks with real scale amax/6, E[MSE](Haar-rotated) > E[MSE](native) at G=16 and < at G=32.
   (Monte Carlo above: Laplace 8.40e-3 vs Gaussian 8.91e-3 at G=16; Laplace 1.05e-2 vs Gaussian 1.02e-2 at G=32.)
2. **D3**: the Abelson bound counts messages, not rounds, and is two-party. Any "round lower bound" is new territory, and so is the
   f-divergence one-round classification.
   Sharp conjecture `[SCOUT]`: under coordinate sharding, D_f(softmax x ‖ softmax y) can be computed in one simultaneous round with O(1) smooth scalars per shard,
   for all x, y in an open set, **iff** f(u) = Σⱼ pⱼ(log u) u^{λⱼ}. The needed scalar count equals the dimension of that span plus the normalizer statistics.
   JSD_λ therefore needs ≥ 2 rounds, or Ω(shard size) scalars, for exact evaluation.
   Note also that in exact arithmetic CE needs only one SUM round of (Σe^{xᵢ}, x_t·1[t∈S]). The MAX round exists only for range safety.
   A separate, well-posed question: is one round of a custom (m, s) monoid reduction optimal under a bounded-exponent format?

## Sources and read status

| Source | URL | Read |
|---|---|---|
| Luo & Tsitsiklis, J. ACM 1993 | https://www.mit.edu/~jnt/Papers/J047-93-luo-algebr.pdf | FULL |
| Abelson, J. ACM 1980 | https://dspace.mit.edu/handle/1721.1/148930 (TM-102) | not read (429); via LT93 |
| Abelson, TCS 1978 | — | not read; via LT93 |
| Anselone & Korevaar, PAMS 1964 | — | not read; via Almira, Engert |
| Almira 2013 | https://arxiv.org/abs/1303.4089 | FULL (§1) |
| Engert 1970 | https://msp.org/pjm/1970/32-2/pjm-v32-n2-p05-p.pdf | FULL (intro) |
| Guha–Indyk–McGregor 2008 | https://www.cs.dartmouth.edu/~ac/Teach/CS49-Fall11/Papers/guha-sketchingdivs.pdf | FULL (§1, §3) |
| Milakov & Gimelshein 2018 | https://arxiv.org/abs/1805.02867 | ABS |
| Megatron-Core loss sources | https://github.com/NVIDIA/Megatron-LM (megatron/core/ops/loss/) | FULL (code) |
| Yeung et al. 2024 (Vocabulary Parallelism) | https://arxiv.org/abs/2411.05288 | FULL (§4) |
| MR-GPTQ (Egiazarian et al.) | https://arxiv.org/abs/2509.23202 | FULL (§3–5) |
| Four Over Six | https://arxiv.org/abs/2512.02010 | FULL |
| Quartet | https://arxiv.org/abs/2505.14669 | FULL (§4, Table 2) |
| Jokar 2026 survey | https://arxiv.org/abs/2608.25188 | FULL (pp. 1–2, 15–17, 58–59) |
| Ben-Basat et al. 2026 | https://arxiv.org/abs/2605.06014 | FULL (§1, §5) |
| Ordentlich & Polyanskiy 2026a | https://arxiv.org/abs/2601.17187 | FULL (§B) |
| Ordentlich & Polyanskiy 2026b | https://arxiv.org/abs/2605.13768 | ABS |
| Tseng et al. 2025 (MXFP4 training) | https://arxiv.org/abs/2502.20586 | FULL (§3) |
| QuIP# | https://arxiv.org/abs/2402.04396 | FULL (Lemma A.3) |
| NVIDIA NVFP4 pretraining | https://arxiv.org/abs/2509.25149 | FULL (§4.2) |
| PeRQ | https://arxiv.org/abs/2601.22347 | FULL (Props 3.1–3.2) |
| Idelbayev et al. CVPR 2021 | https://openaccess.thecvf.com/content/CVPR2021/papers/Idelbayev_Optimal_Quantization_Using_Scaled_Codebook_CVPR_2021_paper.pdf | FULL (§1, §4) |
| ScaleSearch | https://arxiv.org/abs/2605.12464 | FULL (§4) |
| ScaleSweep | https://arxiv.org/abs/2606.07618 | FULL (§4) |
| Midmax / MXFP4 interactions | https://arxiv.org/abs/2611.32873 | FULL (§2–3) |
| Block Rotation is All You Need | https://arxiv.org/abs/2511.04214 | ABS |
| INT vs FP (Chen et al.) | https://arxiv.org/abs/2510.25602 | ABS |
| SoScale; OSFP4; TORQ | https://arxiv.org/abs/2611.16426 ; https://arxiv.org/abs/2610.08231 ; https://arxiv.org/abs/2605.19561 | ABS |
| QuaRot; SpinQuant; HadaCore; HALO | https://arxiv.org/abs/2404.00456 ; https://arxiv.org/abs/2405.16406 ; https://arxiv.org/abs/2412.08832 ; https://arxiv.org/abs/2501.02625 | ABS (bibliographic only; none gives an FP4 MSE bound) |
