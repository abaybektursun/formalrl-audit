# H5 theory: per-block best-of-K FP4 E2M1 encoding

Author: h5-theorist (coord-4). Scripts are in `scratch/coord-4/h5-theorist/`:
* `common.py`: quantiser, scale rules and rotations;
* `gauss_mc.py`: per-block candidate errors;
* `rules.py`: rule table and correlation model;
* `quad_4o6.py`: four-over-six quadrature;
* `mc_4o6_check.py`;
* `structured.py`: outlier and sparse tensors.

Labels: **[PROVED]** means a full proof is given here. **[QUAD]** means deterministic quadrature, converged to about 1e-10.
**[NUM]** means Monte Carlo with 2^20 blocks (Gaussian) or 2^19 blocks (heavy-tailed). Standard errors come from 16 batches and are about 2e-6
absolute (Gaussian), or 0.03–0.5% relative for ratios.

Notation follows `h2_theory.md`. relMSE = Σ_B err_B / Σ_B ‖x_B‖². Scale rules:
* S6 = amax/6 and S4 = amax/4, both exact;
* Q6 and Q4 = the same values rounded to E4M3 (4 significant bits, exponent range ignored);
* E8 = 2^ceil(log2(amax/6)), the rounded-up E8M0 rule;
* E8d = E8/2, one binade lower, which saturates the top entries.

Rotations, all of size b:
* I;
* H = H_b/√b (Sylvester);
* HB = H·D1 and HB2 = H·D2, where D1_i = (−1)^(x0x1 ⊕ x2x3) is a bent sign pattern and D2_i = (−1)^(x0x2 ⊕ x1x3 ⊕ x0x1), with x_k the bits of i;
* HR = H·(random signs).

## 0. Answer: which encoder setting to use

> **Superseded by §6 for the 2-bit budget.** {I,H}×{FP,INT}×{6,4} gives 5.02e-3, better than {MUB4}×{Q6,Q4} at 5.30e-3.
> At 1 bit, the rotation flag ties IF4 on Gaussian data (IF4 is 2% better) and beats it by 8–12% on heavy tails.
> The table below is the rotation × scale-only analysis.

| deployment | candidate set (encoder takes the per-block argmin) | side bits | Gaussian relMSE vs four-over-six in the same format | b=8 alternative |
|---|---|---|---|---|
| NVFP4-like, b=16, E4M3 scale | {I, H, HB, HB2} × {Q6, Q4} | 2 per block = **+0.125 bpe** | **0.702×** (−29.8%) | b=8 Q-4o6: 0.723× at +0.5 bpe |
| b=16, fp32 or (1,8,7) scale | {I, H, HB, HB2} × {S6, S4} | +0.125 bpe | **0.694×** | b=8 4o6: 0.705× at +0.5 bpe |
| MXFP4-like, b=32, E8M0 scale | {I, H, HB, HR} × {E8, E8d} | 2 per block = +0.0625 bpe | **0.685×** vs plain E8 | b=16 E8: 0.943× at +0.25 bpe |
| cheapest | {I, H} × {S6, S4} | +0.0625 bpe | 0.827× | |

**Bits.** A scale choice costs **0 side bits**: the decoder multiplies by whatever scale is stored, and S4 and S6
(or Q4 and Q6, or E8 and E8d) are each representable in their own scale field. Only the rotation index costs
⌈log2 #rot⌉ bits per block.

**Spend the bits on candidates, not on smaller blocks.**
* b=16 best-of-4 with 4o6 at 4.625 bpe gives 5.131e-3. That is lower than b=8 four-over-six at 5.0 bpe (5.212e-3),
  with 0.375 fewer bits per element.
* Efficiency is **12.7 dB per bit** for best-of-4, against **3.0 dB per bit** for halving b at 16 → 8.
* With E8M0 at b=32 the gap is larger: 26 dB per bit for best-of-4, against 1.0 dB per bit for b 32 → 16.

## 1. Gaussian blocks

### 1a. Exact facts [PROVED]

1. **Marginals.** For x ~ N(0, I_b) and any orthogonal R, Rx ~ N(0, I_b). So every rotation candidate taken alone has exactly
   the unrotated constant: κ_G(16) = 0.008863117222 for S6, and similarly for any scale rule. All of the gain
   comes from the per-block minimum, never from the rotation itself. The pair (x, Rx) is jointly Gaussian with covariance
   [[I, Rᵀ], [R, I]], and every candidate error is a deterministic function of x. So E min_c err_c is a
   b-dimensional Gaussian integral.
2. **Two-candidate identity.** E min(A, B) = E A − E(A − B)^+. When the two marginals are equal, as in item 1, this is
   E min = μ − E|A − B|/2. The gain over any single member is exactly the expected positive part of the difference.
3. **The sign pattern does not matter for K=2.** err(Dx) = err(x) for any sign flip D, and Dx has the same law as x. Hence
   E min(err(x), err(H D x)) = E min(err(x), err(Hx)) for every D. With three or more rotations the transition matrices
   R_j R_iᵀ matter.
4. **Mutually unbiased bases.** I, H, H·D1 and H·D2 are mutually unbiased bases: every R_j R_iᵀ has all entries ±1/4.
   This holds because D1, D2 and D1·D2 are bent functions on F_2^4 (Kerdock-type set). The check is in `common.py`:
   all |entries|·√b = 1.
   * For b = 8 or 32 (m odd) there is no bent function. The near-bent pattern gives entries in {0, √2/√b}.
   * Random D gives entries up to 2.5/√b.

### 1b. Four-over-six by quadrature [QUAD]

Condition on the amax M = m. Its density is b·f(m)F(m)^{b−1}, with f = 2φ and F = 2Φ − 1. The other b−1 values,
normalised as τ = t/m, are i.i.d. with density m f(mτ)/F(m) on [0, 1]. Then:
* err6 = m² Σ a(τ_i) with a(τ) = (τ − RN(6τ)/6)²;
* err4 = m² Σ c(τ_i) with c(τ) = (τ − RN(4τ)/4)²;
* min(err6, err4) = err6 − m²(Σ d_i)^+ with d = a − c.

The law of Σ d_i (15 or 31 terms) is computed exactly for a mean-preserving lattice binning of d, by an FFT power
of the binned law. The τ integrals use 300 Gauss–Legendre nodes on each smooth piece, and the m integral uses 400 nodes on [0, 10].
Halving the lattice changes the result by less than 2e-10. The script recovers κ_G(16) to 12 digits as a check.

| b | κ amax/6 | **κ four-over-six** | ratio | MC (two independent runs) |
|---|---|---|---|---|
| 16 | 0.008863117222 | **0.0073969561** | 0.834577 | 7.3905e-3 ± 2.3e-6; 7.3991e-3 ± 1.1e-6 |
| 32 | 0.010220448893 | **0.0092667664** | 0.906689 | 9.2693e-3 ± 2.0e-6; 9.2665e-3 ± 1.3e-6 |

### 1c. Best-of-K with rotations [NUM]

All values are κ = relMSE. `/amax6` is relative to I/S6, and `/4o6` is relative to four-over-six in the same scale format.

| b=16 | bpe | κ | /amax6 | /4o6 |
|---|---|---|---|---|
| {I}×{S6} | 4.5 | 8.863e-3 | 1 | 1.199 |
| {I}×{S6,S4} (4o6) | 4.5 | 7.390e-3 | 0.834 | 1 |
| {I,H}×{S6} | 4.5625 | 6.984e-3 | **0.788** | 0.945 |
| {I,H,HB}×{S6} | 4.625 | 6.144e-3 | 0.693 | 0.831 |
| {I,H,HB,HB2}×{S6} | 4.625 | 5.644e-3 | 0.637 | 0.764 |
| {I,H}×{S6,S4} | 4.5625 | 6.111e-3 | 0.690 | 0.827 |
| {I,H,HB,HB2}×{S6,S4} | 4.625 | **5.131e-3** | 0.579 | **0.694** |
| {I,H,HB,HB2,HR}×{S6,S4} | 4.6875 | 4.867e-3 | 0.549 | 0.659 |
| {I,H,HB,HB2}×{Q6,Q4} vs Q-4o6 (7.554e-3) | 4.625 | 5.303e-3 | – | **0.702** |
| {I,H,HB,HB2}×{E8,E8d} vs E8 (1.2825e-2) | 4.625 | 7.889e-3 | – | 0.615 |
| *b=8* 4o6 exact / Q-4o6 / E8 | 5.0 | 5.212e-3 / 5.462e-3 / 1.212e-2 | | |
| *b=8* {I,H,HB,HR}×{S6,S4} | 5.25 | 2.951e-3 | | 0.566 |

At b=32, with {I,H,HB,HR}, the results are:
* ×{S6,S4}: 7.219e-3 (0.779 of 4o6);
* ×{Q6,Q4}: 0.781;
* ×{E8,E8d}: 9.325e-3, which is 0.685 of plain E8 (1.3605e-2).

Plain E8 at b=16 is 1.2825e-2 (0.943×) and costs +0.25 bpe.

**Exhaustive subset search** (`analyze.py`, b=16) covers all subsets of up to 8 candidates from 5 rotations × each scale
family, and from the brief's set {S6, S4, E8}.
* The best K-subset is always "add another rotation" first. For K = 2..5 the winners are pure rotation sets at S6.
* S4 enters only at K ≥ 6, and E8 is never selected when an exact or E4M3 scale is available.
* MUB triples and random-sign triples tie to within 0.1% on Gaussian data.

### 1d. Why the minimum helps: an independent-draws model [NUM, with exact identity 1a.2]

Block energy is rotation-invariant, so the minimum over rotations is the minimum of the per-block *relative* error
r_c = err_c/‖x‖². On Gaussian blocks the r_c of distinct MUB candidates are **uncorrelated** (mean pairwise ρ = −0.001 at b=8,
−0.005 at b=16, +0.001 at b=32). The raw errors correlate at 0.5–0.73 only because they share ‖x‖². The coefficient of variation is
CV(r) = 0.550, 0.375 and 0.261 at b = 8, 16 and 32. For K exchangeable, equicorrelated, roughly Gaussian draws,

  `E min / E r ≈ 1 − CV·√(1−ρ)·e_K`,  with e_K = E max of K i.i.d. N(0,1) = 0.5642, 0.8463, 1.0294 (K = 2, 3, 4).

| b | K=2 model / measured | K=4 model / measured |
|---|---|---|
| 16 | 0.7877 / 0.7878 | 0.613 / 0.637 |

This explains the 0.79× measured in H2: it is CV·e_2 = 0.375 × 0.564.
* For K ≥ 3 the model is 1–2.5 points optimistic, because r is right-skewed and its left tail is lighter than Gaussian.
* A scale alternative on the same rotation is strongly correlated with S6 (ρ = 0.60–0.75), so it buys less per candidate than a rotation does.
* The gain shrinks with b like CV(r) ~ b^{-1/2}. That is why best-of-K pays most at b=16, and why b=8 gains even more but costs 0.5 bpe.

**Rule of thumb.** Expected gain ≈ CV(r)·e_K. Ordered by bits, the most efficient sets are: rotations first (MUB), then the
free scale alternative S4 (or E8d), then more rotations. With 3 bits (K=8 rotations), the model with the measured skew correction
predicts about 0.55× amax/6 at b=16. Only K=5 was measured: 0.599×.

## 2. Heavy-tailed blocks and outliers [NUM]

Ratios of {I,H,HB,HB2}×{4o6 pair} to four-over-six with no rotation, in the same format, at b=16 (+0.125 bpe):

| input | exact S | E4M3 Q | E8M0 {E8,E8d} vs E8 |
|---|---|---|---|
| Gaussian | 0.694 | 0.702 | 0.615 |
| i.i.d. Student t3 | 0.724 | 0.714 | **0.462** |
| i.i.d. Student t5 | 0.709 | 0.709 | 0.529 |
| i.i.d. Laplace | 0.701 | 0.700 | 0.523 |
| outlier channels, 1% at ×20 | 0.749 | 0.710 | 0.473 |
| 8 outlier channels at ×100 | 0.891 | 0.898 | 0.870 |
| lognormal channel scales | 0.762 | 0.741 | 0.485 |
| sparse 5% | 0.483 | – | 0.779 |
| t3 at b=32 | 0.671 | 0.661 | **0.411** |

The E8M0 column has two different references:
* i.i.d. rows (`rules.py`) are measured against plain E8;
* the outlier, lognormal and sparse rows (`structured.py`, 2048×4096 tensors) are measured against I×{E8,E8d}, which is stricter.

**Bound [PROVED].** For any input, E min ≤ min_c E err_c, so the gain is never negative, and it is at least
E(err_I − err_R)^+ (identity 1a.2).

**Observed behaviour.**
* With heavy tails the relative-error CV is unchanged (0.376–0.378). The marginals differ, though: rotation lowers err for spiky
  blocks and raises it for flat ones. That asymmetry makes the gain larger than for Gaussian blocks under E8M0, where the
  unrotated saturation and binade loss are large, and about equal under exact or E4M3 scales.
* A few huge channels (8 at ×100) give the smallest gain, 0.89×. In those blocks the identity candidate already wins
  almost always: one entry dominates, and the rest of the block quantises to 0 under every rotation.
* **Target status.** The target of ≥ 20% reduction against four-over-six at ≤ 0.25 bpe is **met** with K=4 at b=16 (0.125 bpe) for
  every input above except the 8×100 outlier tensor, which reaches −11%.

## 3. Bits against MSE

Here "bpe" means bits per element including the scale. b=16 plain uses 4.5 bpe with an 8-bit scale.

| rule | extra bpe | relMSE ratio | dB | dB per extra bit |
|---|---|---|---|---|
| b=16: {I,H}×4o6 vs 4o6 | 0.0625 | 0.827 | 0.83 | **13.2** |
| b=16: {MUB4}×4o6 vs 4o6 | 0.125 | 0.694 | 1.59 | **12.7** |
| b=16: {MUB4+HR}×4o6 (3-bit index) | 0.1875 | 0.659 | 1.81 | 9.7 |
| b=8 4o6 vs b=16 4o6 | 0.5 | 0.705 | 1.52 | 3.0 |
| scale (1,8,7) instead of E4M3 at b=16 | 0.5 | 0.979 | 0.09 | 0.2 |
| E8M0 b=32: {4 rot}×{E8,E8d} vs E8 | 0.0625 | 0.685 | 1.64 | **26** |
| E8M0: b=16 E8 vs b=32 E8 | 0.25 | 0.943 | 0.26 | 1.0 |

High-rate scalar quantisation gives about 6 dB per bit. Best-of-K beats that rate and beats halving b by 4× or more.
* **K = 4 (2 bits) is the knee.** Moving to 3 bits gives 9.7 dB per bit, against about 13 dB per bit for 1 and 2 bits.
* **Recommended setting.** Use K = 4 MUB rotations, with the free four-over-six scale pair inside each rotation.

## 4. Never-worse guarantee and guard rule [PROVED]

Let c0 = (I, the deployed baseline scale, e.g. amax/6 or Q6). The encoder picks c* = argmin_c err_c over a set that contains c0,
with ties going to c0. Then err_{c*} ≤ err_{c0} block by block. Summing over blocks gives
Σ err_{c*} ≤ Σ err_{c0} for every n (1024..32768 or any other), every input and every data distribution.
The same holds against four-over-six if both S4 and S6 are in the set.

**Ragged tail.** If the last block is zero-padded, the identity candidate has zero error on the padding. A rotated candidate's error
on the kept entries is at most its full-block error. The bound therefore still holds when the decoder drops the padding.

**Floating point.** For c = R, the identity ‖x − Rᵀ Q(Rx)‖ = ‖Rx − Q(Rx)‖ holds only in exact arithmetic.
* *Decode-in-the-loop guard.* Compute err_c from the block as the deployed decoder reconstructs it: one inverse size-b FWHT in
  fp32, 4 add/sub per element at b=16. Never-worse then holds **exactly** in the deployed arithmetic.
* *Alternative margin.* Choose c ≠ c0 only if err_c(y) + 2γ‖x‖·√err_c + γ²‖x‖² < err_{c0}, with γ = (1+u_32)^{log2 b + 1} − 1 ≈ 3e-7 at b=16.
* amax = 0 blocks must use s = 1, because log2(0) gives NaN in the E4M3 and E8M0 rounding.

**Cost.**
* Encoder: 3 size-16 FWHTs (12 add/elem), plus 8 scale or quantise trials (about 4 × 19.3 ops/elem for the 4o6 pairs), plus the guard. That is about 90–100 ops/elem, against 19.3 for 4o6. It suits weights and KV caches, and runs online within a tile.
* Decoder: a 2-bit index per block. Rotated blocks get a fixed sign XOR and an inverse FWHT16 (64 add/sub per block) after the dequant multiply. Unrotated blocks are unchanged.

## 5. Not done / open

* No closed form for E min over ≥ 2 rotations: it is a b-dimensional integral. Values are MC with SE about 2e-6, and only the
  four-over-six (scale-only) case has quadrature.
* No proof that MUB rotation sets are optimal. Random signs tie on Gaussian data. MUB is recommended because it is deterministic
  and has the provable flat-transition property.
* E4M3 is modelled with an unbounded exponent; NVFP4's per-tensor fp32 scale makes this realistic.
* K = 8 is predicted, not measured. Real activations or weights were not tested; the synthetic outlier, sparse and lognormal-channel tensors stand in for them.

## 6. Against IF4 and SFP4 at equal selector bits [NUM] (lead request, wave 4b)

The script is `if4_compare.py`, with 2^19 Gaussian blocks and 2^18 blocks per heavy-tailed law. All columns are measured in the same harness.
Each column is relMSE ×1e-3, i.i.d. b=16, E4M3 scale (4 significant bits).

Definitions:
* **IF4** (arXiv 2603.28765, §3): per block, choose between E2M1 at s = RN_E4M3(amax/6) and INT {−7..7}·(6/7)·s with the same s.
  The choice costs 1 bit, which is free in the E4M3 scale sign bit.
* **SFP4** (arXiv 2605.12327, §4.4): grids E2M1 and E2M1 ± 0.5 at the same s, costing 2 bits taken from the scale byte.
  The 2-bit loss of scale precision is *not* modelled, which favours SFP4.
* The 4/6 choice costs no bits in every rule.

| rule | selector bits | Gaussian | t5 | t3 | Laplace |
|---|---|---|---|---|---|
| NVFP4 amax/6 | 0 | 9.05 | 8.53 | 8.20 | 8.59 |
| 4/6 | 0 | 7.57 | 7.51 | 7.54 | 7.59 |
| **IF4** | 1 | **6.16** | 6.81 | 7.20 | 7.00 |
| **{I,H}×{6,4}** (rotation flag in the free sign bit) | 1 | 6.29 | **6.28** | **6.32** | **6.29** |
| IF4 + 4/6 | 1 | 5.97 | 6.61 | 7.04 | 6.79 |
| SFP4 / SFP4 + 4/6 | 2 | 7.19 / 6.66 | 7.05 / 6.71 | 7.12 / 6.91 | 7.05 / 6.74 |
| {I,H,HB,HB2}×{6,4} | 2 | 5.30 | 5.33 | 5.40 | 5.33 |
| **{I,H}×{FP,INT}×{6,4}** | 2 | **5.02** | **5.10** | **4.73** | **5.17** |
| {I,H,HB,HB2}×{FP,INT}×{6,4} | 3 | 4.30 | 4.25 | 3.88 | 4.29 |

The harness reproduces the papers' Gaussian numbers: IF4 6.16 against 6.2 reported, and NVFP4 9.05 against 9.0.
Grid Games' t5 column (13.8 / 11.2) equals ours × 5/3, the variance of t5. Their t5 data were evidently not standardised.

**Answer.**
* *One free bit (0 extra bpe on NVFP4).* The rotation flag and the IF4 INT/FP flag are about equal.
  * On Gaussian data IF4 wins by 2% (6.16 against 6.29).
  * On heavy tails the rotation flag wins by 8–12% (t5, Laplace, t3). There INT4 is poor (NVINT4 is ×1.39–1.74 worse than 4/6), whereas the rotation flag is distribution-free: its gain is about CV·e_2, and the CV is unchanged by the tails (§2).
  * So best-of-K does **not** strictly beat IF4 at 1 bit on Gaussian data. It does beat IF4 on every heavy-tailed law tested.
* *Two bits* (free on weights via E3M3, else +0.0625 bpe). The selectors compose almost independently.
  * **{I,H}×{FP,INT}×{6,4}** gives 5.02e-3 on Gaussian data: 0.81× IF4, 0.75× SFP4+4/6 and 0.66× 4/6.
  * On t3, t5 and Laplace it gives 0.66–0.75× IF4.
  * It beats the 4-rotation set (5.30) because an INT/FP flag is less correlated with the rotation flag than a third or fourth rotation is.
  * **This is the recommended 2-bit setting.**
* *Three bits.* 4 MUB × {FP,INT} × {6,4} gives 0.70× IF4 (Gaussian) and 0.54× IF4 (t3).

**Decoder caveat** (prior-art note, verified algebraically: w_B·a_B = q·(R_c a_B)).
* *Weight-only / dequant-to-bf16 paths and KV caches.* A rotation flag on W is cheap: one inverse FWHT16 (64 adds) per flagged block.
* *W4A4 tensor-core GEMM.* Each activation block must be presented as both a_B and R_c a_B whenever rows disagree, which roughly doubles activation quantisation and the MMA work. The INT/FP and 4/6 selectors do not have this problem.
* *Practical rule.* For W4A4, use IF4 + 4/6, and add the rotation bit only if the flag is shared per K-block. For weight-only paths and KV caches, use {I,H}×{FP,INT}×{6,4}.

**Never-worse.** The §4 guard applies unchanged: (I, FP, amax/6) is in every set.
