# Prior art for B5 / B2, wave 2 (literature scout, math-swarm-2)

Compiled 2026-12-03. Tags as in `literature.md`:
**VERIFIED** = I read the statement in the primary text (arXiv TeX source or author/publisher PDF).
**VERIFIED-SECONDARY** = read as quoted inside another paper whose text I opened (source named).
**ABSTRACT-ONLY**, **UNVERIFIED** = what the words say.
**OWN-COMPUTATION / OWN-INFERENCE** = mine; treat as conjecture.

(Downloaded sources and scratch check scripts were removed in the end-of-wave scratch cleanup; every source is cited above by arXiv id / DOI.)

Not repeated here (already in `literature.md` or known to the coordinator): Polar Express, CANS, Dion3, Chen–Chow, Li 1995, Gawlik–Leok.

---

## 0. Read first: points that change how B5 and B2 should be stated

1. **On current NVIDIA tensor cores the accumulation step truncates; it does not round to nearest.** (Khattak–Mikaitis, arXiv:2512.07004, VERIFIED.) The truncation happens at significand alignment and after normalisation, in fp32 output mode, for fp16/bf16/tf19 inputs, on V100, A100, H100/H200 and B200. Any γ_n bound that assumes round-to-nearest (RN) is the wrong model for the "(1,8,7) operand / binary32 accumulate" engine. Truncation errors all have the same sign for sums of nonnegative terms, so (a) a computed trace or Frobenius norm can only *undershoot*, and (b) the errors do not cancel like random RN errors, so √n-type probabilistic bounds do not apply to the bias. (§1.4)
2. **Rump's floating-point Cholesky certificate cannot be used in bf16, and in binary32 it only works for small m.** The shift must exceed roughly γ_{n+1}·tr(A) (Rump 2006, bound I, VERIFIED). In bf16 γ_{n+1} ≥ 1 once n ≥ 127. In binary32, certifying ‖G‖₂ ≤ (1+e)σ̃ through isspd(α²I − GGᵀ) needs about e ≳ m²u₃₂, i.e. m ≲ 400 for 1 % tightness (OWN-COMPUTATION, §1.3). B5's certified σ_min lower bound at m = 8192 therefore needs binary64 (or an Ozaki-split) Cholesky.
3. **A probabilistic *upper* bound from k power or Lanczos steps already exists in closed form**: van Dorsselaer–Hochstenbach–van der Vorst, SIMAX 22 (2000), Thm 3.2 (VERIFIED, CWI report version). Its failure parameter is δ ≈ ε·√(π/(2n)). The power-method form, σ₁ ≤ (‖Aᵏv‖/δ)^{1/(2k)}, has overshoot factor δ^{-1/(2k)}. At m = 8192 and ε = 1e-6 that factor is 3.10 (k = 8), 1.76 (k = 16), 1.33 (k = 32). For comparison, the deterministic Schatten factor m^{1/(2p)} is 1.76 at p = 8 and 1.33 at p = 16. (§1.1, OWN-COMPUTATION)
4. **The stability of B2 is the stability of *inverse-factorisation refinement* (Niklasson 2004; Rubensson et al. 2018) versus the *coupled / dual-channel* Newton–Schulz form.**
   - Polar Express Alg. 4 recomputes R_t = Q_{t−1}ᵀ Y Q_{t−1} from the Gram matrix Y. That is the refinement form. Its Fréchet derivative at the fixed point is idempotent, so it is stable and self-correcting.
   - Dion3 updates R_t = Z_t R_{t−1} Z_t. That is the coupled form, where "any accuracy lost during the iterations cannot be recovered" (Rubensson et al., VERIFIED).
   - Both cost two m×m×m products per stage. (§2.2)
5. **B2's κ horizon is set by the precision in which A₀ = X₀X₀ᵀ is *held*, not by the polynomial schedule.** The Gram-formation error E gives orthogonality error ‖E‖/σ_min² ≈ κ²u_G, exactly as in CholeskyQR (Yamamoto et al. 2015: ‖ŶᵀŶ − I‖₂ ≤ (5/64)δ², δ = 8κ√(mnu + n(n+1)u), VERIFIED). With A₀ stored in bf16 (u_G = 2^-8), κ_max ≈ √(τ/u_G) ≈ 9 for tolerance τ = 0.3. That is consistent with Dion3's observed −4e-4 spurious eigenvalues. A two-term bf16 split of A₀ (Habib et al. 2024 style, VERIFIED construction) gives u_G ≈ 2^-16 and κ_max ≈ 140. (§2.1, §3)
6. **The worst-case CholeskyQR theorems do not formally apply at B2 sizes in binary32.** They assume mnu ≤ 1/64, and m = 1024, n = 32768, u = 2^-24 gives mnu = 2.0 (OWN-COMPUTATION). Any B2 theorem at those sizes has to be probabilistic (Higham–Mary type) or state binary64 / split accumulation.

---

## B5. Certified spectral-norm brackets

### 1.1 Probabilistic bounds with explicit failure probability

**Kuczyński–Woźniakowski, SIMAX 13(4):1094–1122 (1992), DOI 10.1137/0613066.** The full text sits behind a bot wall at Columbia Academic Commons (open-access copy doi:10.7916/d8b56svv), and I did not bypass it. The statements below come from the abstract (Crossref) and from verified restatements.

- Abstract (VERIFIED via Crossref): the problem cannot be solved with a deterministic start. With a random start the probabilistic relative failure goes to zero "roughly as √n(1−ε)^k for the power algorithm and at most as √n e^{−(2k−1)√ε} for the Lanczos algorithm". These are worst-case bounds over eigenvalue distributions (the worst case may depend on k).
- **Lanczos, KW92 Thm 4.2** (VERIFIED-SECONDARY, Urschel arXiv:2003.09362 eq. (kwprob), and vDHV 2000 eq. (6.3)): sup over SPD A of P_{b∼U(S^{n−1})}[(λ₁ − λ₁^{(k)})/λ₁ > ε] ≤ **1.648 √n e^{−√ε(2k−1)}**.
- **Lanczos average error, KW92 Thm 3.2** (VERIFIED-SECONDARY, Urschel): sup E[(λ₁ − λ₁^{(k)})/λ₁] ≤ 0.103 ln²(n(k−1)⁴)/(k−1)², for n ≥ 8 and k ≥ 4.
- **Power method**: the constant is UNVERIFIED. I believe it is 0.824√n(1−ε)^{k−1/2} (note 1.648 = 2·0.824), but I could not open the theorem. Use the abstract's "√n(1−ε)^k" form, or derive it directly from vDHV (below).
- **Martinsson–Tropp, Acta Numerica 2020, arXiv:2002.01387, Thms 6.1/6.2** (VERIFIED, TeX), with ω ∼ N(0, I) and q iterations:
  - power: E e_q ≤ 0.871 log n/(q−1) for q ≥ 2, and E e_q ≤ 1.254√n γ e^{−qγ} with relative gap γ;
  - Krylov: E f_q ≤ 2.575 (log n/(q−1))² for q ≥ 4, and E f_q ≤ 2.589√n e^{−2(q−1)√γ}.
  - MT note that the 1.254 gap bound "does not appear explicitly in KW92".
  - Burn-in of q ≈ log n iterations is necessary for any matvec algorithm (Simchowitz–El Alaoui–Recht).
- **Urschel, "Uniform error estimates for the Lanczos method", arXiv:2003.09362, Lemma** (VERIFIED): for n ≥ 100, k ≥ 10, p ≥ 1, max over symmetric A of E[((λ₁ − λ₁^{(k)})/(λ₁ − λ_n))^p]^{1/p} ≤ 0.068 ln²(n(k−1)^{8p})/(k−1)².

**KW 1994, SIMAX 15(2):672–691, "Thm 3"** (VERIFIED-SECONDARY via vDHV eq. (5.1)). For SPD A, t > 1 and v₁ ∼ U(S^{n−1}):
P(λ_max ≤ t·θ_k) ≥ 1 − 2/(B((n−1)/2, 1/2)·√(t−1)·U_{2(k−1)}(√t)),
where θ_k is the largest Ritz value after k Lanczos steps and U_j is the Chebyshev polynomial of the second kind (u_{j−1} = c_j′/j). **This is an a-posteriori multiplicative upper bound t_k·θ_k with failure ≤ ε.** vDHV Thm 5.1 solves ε·2/(B·√(t−1)·U_{2(k−1)}(√t)) = 1 for t_k, then λ_up = t_kθ_k + (t_k − 1)σ_shift.

**van Dorsselaer, Hochstenbach, van der Vorst, "Computing probabilistic bounds for extreme eigenvalues of symmetric matrices with the Lanczos method", SIMAX 22(3) (2000) 837–852; CWI report MAS-R9934** (VERIFIED, report PDF).
- Lemma 3.1: for v₁ ∼ U(S^{n−1}) and γ_n the component along an extreme eigenvector,
  P(|γ_n| ≤ δ) = 2B((n−1)/2, 1/2)^{-1} ∫₀^{arcsin δ} cos^{n−2}t dt.
- Thm 3.2: with δ chosen so that this probability is ε, the largest zero λ_up > θ_k^{(k)} of f_L(t) = p_k(t) − 1/δ (p_k the Lanczos polynomial, normalised so that ‖p_k(A)v₁‖ = 1) is an upper bound for the spectrum with probability ≥ 1 − ε. They also give Ritz-polynomial and Chebyshev variants. "Lanczos-polynomial bounds are the sharpest in most cases."
- OWN-COMPUTATION: δ = ε·√(π/(2n))·(1 + O(1/n)). For n = 1024 the ratio δ√(2n/π)/ε is 1.00073; for n = 8192 it is 1.00009.
- **Power-method corollary (OWN-INFERENCE, Dixon-type, elementary).** Since ‖Aᵏv‖ ≥ λ₁ᵏ|γ₁| for unit v and PSD A, we get λ₁ ≤ (‖Aᵏv‖/δ)^{1/k} with probability ≥ 1 − ε. For A = GGᵀ the σ-overshoot factor is δ^{-1/(2k)}:

| m | ε | k=2 | k=4 | k=8 | k=16 | k=32 |
|---|---|---|---|---|---|---|
| 1024 | 1e-3 | 12.64 | 3.555 | 1.885 | 1.373 | 1.172 |
| 1024 | 1e-6 | 71.07 | 8.43 | 2.904 | 1.704 | 1.305 |
| 8192 | 1e-3 | 16.39 | 4.049 | 2.012 | 1.419 | 1.191 |
| 8192 | 1e-6 | 92.18 | 9.601 | 3.099 | 1.76 | 1.327 |

Compare the deterministic Schatten ladder factor m^{1/(2p)} (for p = 1, 2, 4, 8, 16, 32):
- m = 1024: 32, 5.657, 2.378, 1.542, 1.242, 1.114;
- m = 8192: 90.5, 9.514, 3.084, 1.756, 1.325, 1.151.

The power bound is the actual upper bound (‖Aᵏv‖/δ)^{1/(2k)}. It is usually much tighter than δ^{-1/(2k)}·σ₁ because ‖Aᵏv‖ ≈ λ₁ᵏ·|γ₁| with |γ₁| ≈ 1/√m typically, so the realised overshoot is about (1/(√m·δ))^{1/(2k)} ≈ (√(2/π)/ε)^{1/(2k)}.

**Dixon, SIAM J. Numer. Anal. 20(4):812–814 (1983), DOI 10.1137/0720053.** Closed access; no restatement with constants found. UNVERIFIED. HMT say their a-posteriori estimator is "inspired by" Dixon. The vDHV/KW94 results above supersede it for our purposes.

**Halko–Martinsson–Tropp, SIREV 2011, arXiv:0909.4061, Lemma 4.1 (§4.3)** (VERIFIED, TeX). For real B (m×n), integer r and α > 1, with independent standard Gaussian ω^{(i)}:
‖B‖ ≤ α√(2/π)·max_{i≤r}‖Bω^{(i)}‖ except with probability α^{−r}. Proof in Woolfe–Liberty–Rokhlin–Tygert 2008 §3.4.
- OWN-COMPUTATION: the factor α√(2/π) at failure 1e-6 is 797,885 for r = 1, 797.9 for r = 2, 25.23 for r = 4 and 4.487 for r = 8. This is useless for pre-scaling unless it is combined with powers (apply it to B = A^k and take the 1/k root).

### 1.2 Deterministic upper bounds and estimator failure modes

**Rump, "Verified bounds for singular values, in particular for the spectral norm of a matrix and its inverse", BIT 51(2):367–384 (2011), DOI 10.1007/s10543-010-0294-0** (VERIFIED, author PDF Ru10a).
- "Any nontrivial vector x implies a lower bound ‖Ax‖/‖x‖ … there is no proof" that power iterates capture ‖A‖. Every power, Lanczos or Hager-type estimate is a lower bound and never overshoots, which is the wrong direction for pre-scaling.
- Cheap rigorous upper bounds: ‖A‖_F, √(‖A‖₁‖A‖_∞), and ‖A‖₂ ≤ ‖|A|‖₂ (3.2). All can overestimate by √n. Numerical evidence says the overestimate is "in general, not far from √n/2". The √n is sharp for Hadamard and Fourier matrices (Elsner).
- For B ≥ 0, Collatz gives ‖B‖² ≤ max_i (Bᵀ(Bx))_i/x_i for any x > 0 (3.3), and the bound improves monotonically under power steps from x = 𝟙.
- Methods 1–3 (39n³, 28n³, 20n³ flops) need an approximate SVD or eigendecomposition. **Method 4**: verify α²I − AᴴA ⪰ 0 with isspd (floating-point Cholesky, Rump 2006). For symmetric A, check αI ± A ⪰ 0 (14/3·n³ general, 4/3·n³ symmetric). The condition number of α²I − AᴴA is about 1/(2e) when α = (1+e)‖A‖.

**Hager / Higham 1-norm estimator** (Higham 1988 TOMS; Higham–Tisseur SIMAX 21(4) 2000; ASNA Ch. 15). UNVERIFIED in this pass, from memory: the estimates are lower bounds, and counterexamples exist with arbitrarily large underestimation. Not usable as a "never undershoots" device.

### 1.3 Certified lower bounds on λ_min / σ_min in floating point

**Rump, "Verification of positive definiteness", BIT 46:433–452 (2006), DOI 10.1007/s10543-006-0056-1** (VERIFIED, author PDF Ru06c). Model: IEEE RN, relative unit eps, underflow unit eta.

- **Thm 2.3.** Let s(i,j) be the number of nontrivial products in computing r_ij (at most min(i,j) − 1). Set α_ij = γ_{s(i,j)+2} (0 if s = 0), d_j = ((1 − α_jj)^{−1}a_jj)^{1/2), M = 3(2n + max a_νν), and Δ(A)_ij = α_ij·d_i·d_j + M·eta. If floating-point Cholesky of A runs to completion, then λ_min(A) > −‖Δ(A)‖₂. Underflow is allowed.
- **Cor 2.4.** If ‖Δ(A)‖₂ ≤ c, Ã keeps the off-diagonal of A with ã_ii ≤ a_ii − c, and fl-Cholesky(Ã) completes, then A is positive definite. Without directed rounding, use ã_ii = fl(d − φ|d|) with d = fl(a_ii − c) and φ = eps(1 + 2eps) (Lemma 2.5, (2.11)).
- **Thm 2.8 / Cor 2.9 (converse).** If Cholesky breaks down, then λ_min(A) < ‖Δ(A)‖₂.
- **Practical bound I.** ‖Δ(A)‖₂ ≤ γ_{n+1}(1 − γ_{n+1})^{−1}·tr(A) + nM·eta, "basically" Demmel's bound (Higham ASNA Lemma 10.5). Bounds II/III use the envelope or column counts t_j: δ_i = ((1 − β_i)^{−1}β_i·a_ii)^{1/2} with β_i = γ_{t_i+2}.
- Demmel's backward bound as quoted by Rump 2011 (VERIFIED-SECONDARY): G̃ᵀG̃ = A + ΔA with |ΔA| ≤ γ_{n+1}/(1 − γ_{n+1})·ddᵀ, d_i = a_ii^{1/2}.

**Applicability (OWN-COMPUTATION, bound I)**, with r_s = tr(A)/λ_max the stable rank:
- binary32: γ_{n+1} = 7.7e-6 (n = 128), 6.1e-5 (n = 1024), 4.9e-4 (n = 8192). The certifiable λ_min/λ_max is at least ≈ γ_{n+1}·r_s. For m = 8192 and r_s = m this exceeds 1 (useless). With r_s = 100 it is 0.049, i.e. σ_min/σ₁ ≥ 0.22 at best.
- bf16 with RN (u = 2^-8): γ_{n+1} ≥ 1 for n ≥ 127, so there is no certificate.
- binary64: 9.1e-13 at n = 8192, so it is fine.
- Norm-upper-bound version (Rump 2011, Method 4) on B = αI − GGᵀ: tr(B) ≈ (m(1+e) − r_s)λ_max, so it needs e/(1+e) ≳ (m+1)u·(m(1+e) − r_s), roughly **e ≳ m²u**. In binary32, m²u is 9.8e-4 (m = 128), 0.0625 (m = 1024) and 4.0 (m = 8192).

Later work: Rump–Jeannerod, "Improved backward error bounds for LU and Cholesky factorizations", SIMAX 35(2) (2014), replaces γ_k by k·u-type constants. UNVERIFIED in this pass; it would shave the 1/(1 − γ) factor only.

**Boutsikas–Drineas–Ipsen, "Small singular values can increase in lower precision", SIMAX 45(3) (2024), arXiv:2303.03547** (VERIFIED theorem headers, TeX). They give lower bounds on λ_min of a perturbed PSD matrix via a Schur-complement partition (Thms "first/second lower bound") and σ_min(A+E) bounds. The take-away (abstract) is that downcasting raises tiny singular values to about the new roundoff. This supports ℓ₀ ≈ u heuristics, but these are perturbation bounds, not certificates.

Related: "Stochastic rounding increases small singular values", arXiv:2606.00312 (VERIFIED statement header). With probability ≥ 1 − 3n^{−a}, σ_d(Ã) ≥ c₀ρ√n under a noise model with d ≤ η₀n. It is probabilistic and about a random noise model.

### 1.4 Matrix-engine arithmetic models (needed for rigorous inflation)

**Khattak–Mikaitis, "Accurate models of NVIDIA tensor cores", arXiv:2512.07004, ACM TACO 2026** (VERIFIED, TeX), bit-accurate after 10^7 random comparisons.
- **A100**, fp16/bf16 input with fp32 output: N_FMA = 8, one extra alignment bit (neab = 1). "The rounding mode at both the alignment and post-normalization stages is truncation." In fp16 output mode the final rounding is RNE.
- **V100**: N_FMA = 4, neab = 0. Bits beyond the accumulator are truncated, with no sticky bits. Products can enter unnormalised, so results depend on how a product was formed (2.25 = 1.5·1.5 versus 1·2.25 give different sums).
- **H100/H200/B200**: neab = 2. Aligned bits beyond 23 + 2 fractional bits are truncated for fp16/bf16/tf19, and "upon normalization, results are truncated rather than rounded". Inner products of 32 use two halves, each normalised and truncated to fp32. The final add to c is RNE.
- Earlier "round-toward-zero" claims are corrected: the behaviour is truncation, which is subtly different (Valpey et al., SMT formalisation, arXiv:2502.15999, ABSTRACT-ONLY).

Earlier RN-model analyses, for contrast:
- Blanchard–Higham–Lopez–Mary–Pranesh, SISC 42(3):C124–C141 (2020), mixed-precision block FMA. I could not download it (lip6 server timed out), so UNVERIFIED constants.
- Bhola–Duraisamy, arXiv:2411.18747, Thm (tensor cores without representation error) (VERIFIED): |d̂ − d|/|d| ≤ (γ_{n−1}^{ū} + γ_q^{u_FMA} + γ_{n−1}^{ū}γ_q^{u_FMA})·|a||b|/|ab|. This is RN-based, so it is not valid as a one-sided model on truncating hardware.

**OWN-INFERENCE (testable, B5-critical).**
1. When every addend is ≥ 0 (for example diag(BBᵀ) = Σ_k B_ik², or tr(BᵀB) = ‖B‖_F²), every truncation (alignment or normalisation) can only decrease the result. So the computed value is ≤ the exact value. The A100 per-block relative loss is at most (N_FMA + 1)·2^{−(23+neab)} + 2^{−23} = 11·2^{−24}. Hence exact ≤ computed·(1 − 11·2^{−24})^{−⌈n/8⌉}, which is about 1 + 6.7e-4 at n = 8192.
2. The final trace or Frobenius step of the Schatten ladder can therefore be certified one-sidedly. The intermediate squarings B_j = fl(B_{j−1}²) have mixed-sign addends and need a two-sided bound (truncation toward zero on mixed signs is not monotone).
3. Rounding B_j to (1,8,7) for the next operand adds a componentwise relative error ≤ 2^{−8} (RN conversion) or < 2^{−7} if the conversion truncates. That has to be checked per platform.

---

## B2. Gram-space accumulation

### 2.1 CholeskyQR family: the closest analysed analogue

Dictionary to B2: their X is tall m×n (m ≥ n). B2's X₀ is wide m×n (m ≤ n), so swap roles: Gram size = small side, contraction length = long side.

**Yamamoto, Nakatsukasa, Yanagisawa, Fukaya, "Roundoff error analysis of the CholeskyQR2 algorithm", ETNA 44:306–326 (2015)** (VERIFIED, ETNA PDF).
- Assumption (2.1): δ ≡ 8κ₂(X)√(mnu + n(n+1)u) ≤ 1, which implies mnu ≤ 1/64 and n(n+1)u ≤ 1/64.
- Lemma 3.1 (one CholeskyQR pass): ‖ŶᵀŶ − I‖₂ ≤ (5/64)δ², which equals 5κ²(mnu + n(n+1)u).
- Cor 3.2: κ₂(Ŷ) ≤ 1.1.
- Thm 3.3 (CholeskyQR2): ‖ẐᵀẐ − I‖₂ ≤ 6(mnu + n(n+1)u).
- Thm 3.5: ‖ẐÛ − X‖_F/‖X‖₂ ≤ 5n²√n·u.

**Fukaya, Kannan, Nakatsukasa, Yamamoto, Yanagisawa, "Shifted Cholesky QR for computing the QR factorization of ill-conditioned matrices", SISC 42(1) (2020), arXiv:1809.11085** (VERIFIED, TeX).
- Assumptions: 6n²uκ₂(X) < 1; mnu ≤ 1/64; n(n+1)u ≤ 1/64; and the shift satisfies 11(mn + n(n+1))u‖X‖₂² ≤ s ≤ ‖X‖₂²/100.
- Thm (one shifted step): κ₂(Q̂) ≤ 2√3·√(1 + ακ₂(X)²) with √α = √s/‖X‖₂. Lemma: ‖Q̂ᵀQ̂ − I‖₂ < 2, so ‖Q̂‖₂ < √3. Residual ≤ 2n²u.
- Thm (shiftedCholeskyQR3): ‖Q̂ᵀQ̂ − I‖_F ≤ 6(mn + n(n+1))u and ‖Q̂R̂ − X‖_F/‖X‖₂ ≤ 15n²u. This is guaranteed when κ(X) ≤ u^{−1}/(96(mn + n(n+1))).

**OWN-INFERENCE.**
- (a) A Gram-space polar iteration started from fl(X₀X₀ᵀ) inherits the CholeskyQR first-pass error: QQᵀ = Â₀^{−1/2}A₀Â₀^{−1/2}, so ‖QQᵀ − I‖ ≤ ‖E‖/σ_min² ≈ c·nu_G·κ². No polynomial schedule can remove this term; only a re-Gram restart can (the analogue of CholeskyQR2).
- (b) The shifted-CholeskyQR shift, rewritten for B2 (s ≥ 11(mn + m(m+1))u‖X₀‖₂²), is the certified analogue of Polar Express's ad hoc "+1e-3·I". It keeps Â₀ + sI ⪰ 0, which avoids Dion3's negative-eigenvalue blow-up (r_t = r h(r)² diverges for r < 0 because h(r) > h(0) = a ≈ 3–8).
- (c) At B2 sizes these worst-case conditions fail in binary32 (mn·2^{−24} = 2.0 at m = 1024, n = 32768), so the shift exceeds ‖X‖²/100. Use a probabilistic model, or a fp64/split Gram.

### 2.2 Inverse-factorisation refinement versus coupled Newton–Schulz

**Rubensson, Artemov, Kruchinina, Rudberg, "Localized inverse factorization", IMA J. Numer. Anal. (2021), arXiv:1812.04919, §§2.3–2.5** (VERIFIED, TeX).
- **Refinement** Z_{i+1} = Z_iΣ_{k=0}^m b_kδ_i^k with δ_i = I − Z_i*SZ_i, where b₀ = 1 and b_k = ((2k−1)/(2k))·b_{k−1}. The error recursion is δ_{i+1} = Σ_{k=m+1}^{2m+1} c_kδ_i^k with Σ|c_k| = 1. So it converges iff ‖δ₀‖₂ < 1, with ‖δ_{i+1}‖₂ < ‖δ_i‖₂^{m+1}.
- **Stability** (Higham's definition: powers of the Fréchet derivative at the fixed point are bounded): at Z*SZ = I, L_{g_m}(Z;E) = ½(E − ZE*SZ), which is **idempotent**, so the iteration is stable for every m.
- **Dual-channel (δ updated, not recomputed)**: L^p(Z,0;E,F) = [E + ½ZF + (p−1)·¼Z(F − F*); ½(F − F*)]. This grows linearly in p unless δ is kept exactly symmetric ("store only the upper triangle").
- **Coupled Newton–Schulz** Y_{i+1} = ½(3Y_i − Y_iZ_iY_i), Z_{i+1} = ½(3Z_i − Z_iY_iZ_i): "any accuracy lost during the iterations cannot be recovered".
- Z_{i+1} = Z_i + ½Z_i(I − Z_iSZ_i) and Z_{i+1} = (3/2)Z_i − ½Z_i³S are "unstable unless S is extremely well conditioned" (Bini 2005; Philippe 1987). Their experiments use the Wilson matrix.

**Habib, Finkelstein, Niklasson, "Efficient mixed-precision matrix factorization of the inverse overlap matrix … with AI-hardware and GPUs", arXiv:2404.19163 (2024)** (VERIFIED, TeX).
- Iteration: Z_{n+1} = Z_n(a₀I + a₁X_n + a₂X_n²) with X_{n+1} = Z_{n+1}ᵀSZ_{n+1}. This is the refinement form, with X recomputed from S.
- For m = 2, X_{n+1} − I = (5/8)δ³ − (15/64)δ⁴ + (9/64)δ⁵. The coefficients are (15/8, −5/4, 3/8), i.e. the quintic Newton–Schulz polynomial.
- Parameter-free stop: halt when ‖X_n − I‖_F > ‖X_{n−1} − I‖_F³.
- On an A100 with fp16 input and fp32 accumulation ("(h)(h)"), N = 16384, the iteration stalls at ‖X − I‖₂ ≈ 1e-3. The three-product split (h)(h)+(h)(l)+(l)(h) is about 5× more accurate. One FP32 refinement step after the stall reaches single-precision accuracy. The split representation A = A^{(h)} + A^{(l)} has |E_ij| ≤ u_half²·|A_ij| = 2^{−22}|A_ij|.

**Mapping to B2 (OWN-INFERENCE, testable).**
- Polar Express Alg. 4 (R_t = Q_{t−1}ᵀYQ_{t−1}, Q_t = Q_{t−1}h_t(R_t)) is the refinement form.
- Dion3's Gram Newton–Schulz (R_t = Z_tR_{t−1}Z_t, Q_t = Q_{t−1}Z_t) is the coupled form, i.e. the M-form of coupled Newton–Schulz for A₀^{−1/2}, with M_k = Z_kY_k.
- Both cost two m³ products per stage for the R update.
- **Linearisation for general odd p(x) = x·h(x²) with h(1) = 1.** In coordinates E = GW at WA₀Wᵀ = I, the refinement map W ↦ h(WA₀Wᵀ)W has derivative L(G) = G + h′(1)(G + Gᵀ). The symmetric part is multiplied by p′(1) = 1 + 2h′(1); the skew part is unchanged (neutral rotation drift, plausibly Dion3's "eigenvector drift"). So it is stable iff |p′(1)| ≤ 1, and the symmetric-error components die in one step when p′(1) = 0 (Newton–Schulz cubic: h′(1) = −½).
- **Coupled form.** A perturbation (F, E) of (R, Q) maps to (p′(1)F, E + h′(1)QF). Q errors are never damped: the rounding errors of all T stages add up, about T·u·‖Q‖ ≈ T·u·κ/σ_max relative to the output.

### 2.3 Stability notion and coupled square-root iterations

- Higham, "Stable iterations for the matrix square root", Numer. Algorithms 15:227–242 (1997). Eprint PDF at eprints.maths.manchester.ac.uk/367/; I found the URL but did not read it. ABSTRACT-ONLY: a quadratically convergent, multiplication-only Schulz-type coupled iteration that converges only locally.
- The Fréchet-derivative stability definition (Cheng–Higham–Kenney–Laub 2001; Higham FM Def. 4.17; Higham–Mackey–Mackey–Tisseur 2005) is VERIFIED-SECONDARY as restated in Rubensson et al.

### 2.4 Muon-specific numerics, 2024–2026 (new beyond wave 1)

- No paper found with a rounding-error theorem for Newton–Schulz or Gram Newton–Schulz in bf16/fp8. Searches covered arXiv, the Higham/Mary line and the Muon literature.
- Closest items:
  - Bhola–Duraisamy (RN-model mixed-precision FMA and tensor-core bounds, VERIFIED, §1.4).
  - Becker, "Singular value soft-thresholding via the polar decomposition", arXiv:2607.22484 (VERIFIED text). Empirical only: Polar Express in bf16 stagnates after 4–6 iterations; "error is always unacceptably large for some values of τ close to σ_max".
  - HiMuon arXiv:2606.27216 (ABSTRACT/search-snippet only: bf16/fp8 inner GEMMs do not change a recovery metric).
  - Do–Dereich–Jentzen arXiv:2608.04607 (stochastic or batch error, not rounding; already listed in wave 1).

---

## 3. Testable statements for the swarm (all OWN-INFERENCE unless a source is named)

**B5**

- **[B5-T1] One-sided trace on truncating engines.** For any B with (1,8,7)-representable entries, the A100-model computed value of ‖B‖_F² = Σ_ij B_ij² (computed as diag(BBᵀ), summed) satisfies computed ≤ exact ≤ computed·(1 − 11·2^{−24})^{−⌈n/8⌉ − 1}.
  - Test bit-exactly with the Khattak–Mikaitis MATLAB/Python model (github north-numerical-computing/MATLAB-tensor-core).
  - Expected counterexample if the model is RN instead: computed > exact for some inputs.
- **[B5-T2] Schatten-ladder certificate.** With B₀ = fl(GGᵀ) and B_j = fl_{(1,8,7)}(fl₃₂(B_{j−1}²)), the deflated estimate ν̂_p = (ρ_p·‖B_{j−1}‖_F²)^{1/(2p)}, p = 2^j, never undershoots σ₁(G) when the inflation ρ_p ≥ Π_j(1 + c₁u₈ + c₂⌈n/8⌉u₃₂)^{2^{j'}}. Constants are to be derived; the exponents double each level.
  - Prediction: for p ≥ 16 the required inflation (at least (1 + 2^{−8})^{p/2}) exceeds the gain m^{1/(2p)} → 1. **There is an optimal p\* (conjecture: p\* = 8 for m = 8192 with (1,8,7) operands)** beyond which squaring stops helping.
- **[B5-T3] Probabilistic power bound.** σ₁ ≤ (‖(GGᵀ)ᵏv‖/δ)^{1/(2k)} with δ = ε√(π/(2m))(1 + O(1/m)) fails with probability exactly ε in exact arithmetic (vDHV Lemma 3.1).
  - Verify the failure rate by Monte Carlo on the adversarial spectrum λ₁ = 1, λ₂..m = 1 − ε′.
  - Realised overshoot is about (√(2/π)/ε)^{1/(2k)}·(1 + o(1)): 1.39 at k = 16, ε = 1e-6.
- **[B5-T4] Probe blocks.** With b independent probes, min_i(‖Aᵏv_i‖/δ_b)^{1/k}, where P(|γ| ≤ δ_b) = ε^{1/b}, is an upper bound with probability ≥ 1 − ε. Equivalently, b probes buy the same failure probability with δ_b ≈ ε^{1/b}√(π/(2m)) per probe.
  - Example: b = 8, ε = 1e-6 gives δ_b = 0.178·√(π/(2m)), reducing the needed k by a factor of about log(1/δ)/log(1/δ_b).
- **[B5-T5] Lanczos variant.** vDHV Thm 3.2 (largest root of p_k(t) = 1/δ) applied to GGᵀ beats [B5-T3] at equal k. Predicted factor: e^{O(log(√m/ε)/k²)} versus e^{O(log(√m/ε)/k)}.
- **[B5-T6] Rump certificate horizon.** In binary32, isspd-style certification of ‖G‖₂ ≤ (1+e)σ̃ succeeds only if e ≳ (m+1)u₃₂·(m(1+e) − r_s). It fails for every e < 1 at m = 8192, r_s ≥ 1; succeeds at m = 128 for e ≥ 1e-3; and certification of σ_min is impossible in bf16 beyond n = 126.
- **[B5-T7] Hager/power failure direction.** Every Rayleigh-quotient estimate undershoots, so using it unscaled as u₀ in B1 with p_t(x) unbounded above u_t drives singular values above u₀ toward divergence (Polar Express "1+ε grows to ∞"). Quantify the required safety factor as (1 + KW failure quantile).

**B2**

- **[B2-T1] κ² floor.** For Q = W_T X₀ with W_T exactly A₀^{−1/2} applied to Â₀ = A₀ + E, ‖QQᵀ − I‖₂ ≤ ‖E‖₂/(σ_min² − ‖E‖₂).
  - With Â₀ held in format u_G: ‖E‖₂ ≲ u_G‖A₀‖_F (deterministic). This gives κ_max(τ) ≈ √(τ/(u_G·√m_eff)), with m_eff a stable-rank-type factor.
  - Predict κ_max ≈ 9 for a bf16 Gram, ≈ 25 for fp16, ≈ 140 for a two-term bf16 split, at τ = 0.3.
- **[B2-T2] Shift certificate.** Replacing A₀ by A₀ + sI with s ≥ ‖E‖₂ keeps every Gram eigenvalue nonnegative and removes Dion3's divergence. The shift changes σ_i to √(σ_i² + s), which costs s/(2σ_i²) relative error. So s is the *effective ℓ₀²*: s = 1e-3 matches ℓ₀ = 0.032, not 1e-3. Polar Express's +1e-3·I is therefore much more than "a tiny regulariser".
- **[B2-T3] Refinement versus coupled.** At equal flops, the refinement form (A_t = W_tA₀W_tᵀ recomputed; Polar Express Alg. 4) has orthogonality error ‖Q_TQ_Tᵀ − I‖ that does not grow with T beyond the [B2-T1] floor. The coupled form (R_t = Z_tR_{t−1}Z_t; Dion3) has error growing about linearly in T·u·κ.
  - Test in (1,8,7)/fp32 emulation with T = 5..12, κ ∈ {10, 30, 100}, n/m ∈ {4, 64}.
  - Kill condition: if both grow identically, record it in `kills/`.
- **[B2-T4] Skew-drift neutrality.** In the refinement form the symmetric component of G = (W − W_exact)W_exact^{−1} is multiplied by p_t′(1) per stage, while the skew component is preserved. Symmetrising W_t after each stage (exact W_t is a polynomial in A₀, hence symmetric) removes the skew drift to first order.
  - Check that W − Wᵀ = 0 implies G − Gᵀ = O(‖E‖·κ) and not 0. If so, symmetrisation is insufficient and a restart is needed. This is the precise Dion3 "eigenvector drift" question.
- **[B2-T5] Restart rule.** Adopt Habib et al.'s parameter-free rule adapted to minimax stages: restart (re-form X_tX_tᵀ) when the measured ‖R_t − I‖_F exceeds the exact-arithmetic prediction ε(d, ℓ_t, u_t) by a factor of 2. Conjecture: this triggers at most once for κ ≤ u_G^{−1/2}, and at stage t ≤ 3 (cf. Dion3's empirical "restart after 2", Polar Express's "every 3").

---

## 4. Sources opened in this wave

- Martinsson–Tropp arXiv:2002.01387 (TeX); HMT arXiv:0909.4061 (TeX); Urschel arXiv:2003.09362 (TeX)
- van Dorsselaer–Hochstenbach–van der Vorst, CWI MAS-R9934 (PDF); Del Corso SIMAX 1997 (PDF, background only)
- Rump BIT 2006 Ru06c.pdf; Rump BIT 2011 Ru10a.pdf (author copies, tuhh.de)
- Yamamoto et al. ETNA 44 (2015) PDF; Fukaya et al. arXiv:1809.11085 (TeX)
- Rubensson et al. arXiv:1812.04919 (TeX); Habib–Finkelstein–Niklasson arXiv:2404.19163 (TeX)
- Khattak–Mikaitis arXiv:2512.07004 (TeX); Bhola–Duraisamy arXiv:2411.18747 (TeX)
- Boutsikas–Drineas–Ipsen arXiv:2303.03547 (TeX); arXiv:2606.00312 (TeX); Becker arXiv:2607.22484 (TeX)
- Crossref abstract of KW92

Could not open:
- KW92 full text (Columbia bot wall; not bypassed)
- Fasi et al. PeerJ CS 2021 (Cloudflare wall)
- Dixon 1983 (closed access)
- Blanchard et al. 2020 block-FMA PDF (server timeout)
- Higham 1997 eprint PDF (URL found, not read)
- Hochstenbach J. Sci. Comput. 2013 (mirror returned HTML)
