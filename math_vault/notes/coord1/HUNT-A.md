# HUNT-A — adversarial audit of the A1/A2 claims (coord1)

Agent `hunt-a`. Scripts and logs: `/workspace/claude-work/scratch/coord1/hunt-a/` (outputs are the `.out` files next to the scripts;
`k1_k4_kills.py` → `k1.out`, `k2_k4.out`; `k5_two_products.py` → `k5_part1.out`, `k5_part2.out`, `k5_part3.out`). Every script runs in under 60 s single-threaded,
except `a2_split_exhaustive.py`, which takes exponent-field ranges and was run in four slices of at most 47 s.
All implementations are my own, written from `BRIEF_COMMON.md` §1–§2; nothing imported from other agents.
Labels: **BROKEN** (explicit counterexample), **SURVIVED** (N cases, coverage stated), **DOMAIN** (true only on the stated domain),
**HEURISTIC** (argument, not a proof). Reference values are binary64 computed from the binary32 inputs unless exact rationals are used.
Notation: `u32 = 2^-24`, `γ_k = k·u32/(1-k·u32)`, `rn = rn_1_8_7`.

## 0. Verdict table

| # | Claim | Verdict |
|---|---|---|
| 1a | Costate adjoint (`cbar, bbar, xbar, abar, Hbar_0`) | SURVIVED, 15 433 exact-rational cases. Convention caveat: the direct cotangent of `H_T` must be `γ_{T+1}·Lam_{T+1}`, not `Lam_{T+1}` (M5) |
| 1b | Chunked forward == sequential forward | SURVIVED (same cases) |
| 1c | Rectangle identity, rowsum−colsum, column-suffix-cumsum form | SURVIVED (same cases) |
| 1d | Four-term chunk-boundary decomposition with every `exp(S_i−S_j)` → `L_ij` | SURVIVED. "Every" is necessary: masking only the Rect term is wrong (M2) |
| 2i | `A − rn(A)` exact in binary32; `\|A_l\| ≤ 2^-8\|A\|` | DOMAIN: all finite `A` with `\|A\| < 0x1.ffp127` (exhaustive) |
| 2i | `A_h + A_l + A_ll == A` | DOMAIN: `2^-110 ≤ \|A\| < 0x1.ffp127`. BROKEN below `2^-110` (134 217 728 positive bit patterns) and for the top 32 768 patterns (`Inf − Inf = NaN`) |
| 2ii | Product of two (1,8,7) values exact in binary32 | DOMAIN: `2^-134 ≤ \|pq\| < 2^128`. BROKEN below (`p = q = (1+2^-7)·2^-75`) and above (`2^64·2^64`) |
| 2iii | Power-of-two scaling commutes with `rn` | DOMAIN: `rn(x)` finite and `\|2^k x\| ≥ 2^-126`. BROKEN below (`x = 1+3·2^-8`, `k = −130`) |
| 3 | Rectangle form: error ≤ `γ_{2C}·κ_rect` | SURVIVED as a statement about summing a given binary32 `W` (846 arrays, max err/bound 0.16). BROKEN as a statement about `abar` of the inputs, for three reasons unrelated to `κ_rect` (§3) |
| 3 | rowsum−colsum can have O(1) relative error | CONFIRMED norm-wise: relative L2 error 1.000 with `κ_rect = 1.00`, inside the stated ranges (§3) |
| K1 | 1 GEMM + any diagonal equilibration reaches 1e-5 | KILLED: best found 1.40e-3 (140× the target) |
| K2 | Rank-k residual correction recovers 2-term accuracy | KILLED for generic operands: 1.2e-3 at `k = n/4` (Eckart–Young optimum). Works only when the operands themselves are low rank |
| K3 | Average of K < 3 stochastically rounded GEMMs reaches 1e-5 | KILLED: 3.3e-3/√K measured to K = 1024; K ≈ 1.1e5 needed |
| K4 | Asymmetric 2-term split reaches 1e-5 for generic operands | KILLED: 1.65e-3 |
| K5 | Two products suffice (2^-14; scalar < 2^-12) | NOT ACHIEVED: best scalar max error 2^-10.81, rms 2^-13.19; 2-GEMM matrix error 1.1e-4. Floor ≈ 1.68·q^1.5 = 1.1e-4 from an exact variance identity plus HEURISTIC quantisation steps (§4) |
| 5 | No hidden failure at `S_C` down to −80 | BROKEN in four ways (§5) |

## 1. Exact identities (attack 1) — `a1_exact_identities.py` (41 s), `a1_mutations.py`

Everything in `fractions.Fraction`; `γ_t` is an arbitrary rational in (0,1] (or 0 at a reset), `d/da_t := γ_t·d/dγ_t`,
gradients by exact forward-mode dual numbers for every scalar input, compared with `==`.

* Deterministic sweep, 15 001 cases: `(T,n,p) ∈ {(1,1,1),(2,1,1),(3,1,2),(4,2,1),(5,1,1),(5,2,2),(6,1,1)}`; **all** `2^T` reset patterns ×
  **all** `2^(T−1)` chunkings for `T ≤ 4`, a 30 % sample for `T = 5, 6`; `H_0 = 0` and `≠ 0`; final-state cotangent absent, with
  `γ_{T+1} = 1/2`, and with a reset at `T+1`; zeroed `b_t`, `c_t`, `x_t` rows; `γ ∈ {1, 1/2, 1/3, 2/3, 1/1000}`.
  This covers resets at chunk first/last steps, consecutive resets, reset at `t = 1`, length-1 chunks, `γ = 0` (reset) versus `γ = 1` (`a_t = 0`).
* Hypothesis, 400 cases (`T ≤ 7`, `n, p ≤ 3`, derandomised); single-chunk rectangle sweep, 32 cases (`T ≤ 8`).
* Checked in every case: the five adjoint formulas; chunked `Y` and `H_T`; four-term `abar` (both with the rectangle and with
  rowsum−colsum); matrix forms `Cbar = N B + diag(L_{i,s−1}) Ybar Hin^T`, `Bbar = N^T C + diag(L_{e,j}) X Lin^T`,
  `Xbar = M^T Ybar + diag(L_{e,j}) B Lin`; carry-out costate.

No failure. Teeth check (`a1_mutations.py`, minimal exact counterexamples for plausible shortcuts, all `n = p = 1`):

| Mutant | Minimal input | Exact | Mutant |
|---|---|---|---|
| M1 `abar_t = exp(a_t)<Lam_t,H_{t−1}>` at a reset | T=2, γ = (1/2, reset), data 1 | `abar = (0, 0)` | `(0, 1/2)` |
| M2 resets masked only in Rect, `exp` kept in `wH, wL`, cross term | T=3, reset at step 2, chunk 2..3, `H_0 = Hbar_T = 1` | `(0, 1)` | `(2, 2)` |
| M3 rectangle with `j ≤ r` | T=2, γ = 1/2 | `(0, 1/2)` | `(3/2, 3/2)` |
| M4 rectangle identity with `H_0 ≠ 0` | same, `H_0 = 1` | `(3/4, 3/4)` | `(0, 1/2)` |
| M5 `Lam_{T+1} := dl/dH_T` with `γ_{T+1} = 1/2` | T=1 | `1/2` | `1/4` |
| M6 reset as `a_t = −inf` inside the prefix sum | binary64 | — | `exp(−inf + inf) = NaN` for all later pairs |
| M6' reset emulated by `a_t = −1e4` in binary32 | — | `exp(−0.3)` | relative error 1.95e-4 |

## 2. Float claims (attack 2) — `a2_split_exhaustive.py`, `a2_products_scaling.py`

Exhaustive over **all 2 139 095 040 non-negative finite binary32 bit patterns** (negatives are the mirror image; spot-checked):

| Claim | Violations | Where |
|---|---|---|
| `A − A_h`, `A − A_h − A_l` exact in binary32 | 0 | — |
| `\|A_l\| ≤ 2^-8\|A\|` | 0 | — |
| `A_h + A_l + A_ll == A` | 134 217 728 | all in `[2^-149, 2^-110)`; none for `\|A\| ≥ 2^-110` |
| `\|A − A_h − A_l\| ≤ 2^-16\|A\|` | 62 947 328 | all in `[2^-149, 2^-118)` |
| `\|A − A_h\| ≤ 2^-8\|A\|` | 4 194 304 | all below `2^-126` |
| `rn(A)` finite | 32 768 | `\|A\| ≥ 0x1.ffp127 = 3.39617752923046e38`: `A_h = Inf`, `A − A_h = −Inf`, sum `NaN` |

Other edge cases: `A = −0` gives `A_h = −0`, `A_l = +0`, and `A_h + A_l + A_ll = +0` (value equal, sign lost). `A = ±Inf` gives `NaN` low parts.
The cause of every underflow failure is that `rn` below `2^-126` rounds to the absolute grid `2^-133`.

Products (all 128×128 significand pairs × every product exponent, 6 651 904 products): largest inexact product
`0x1.fc02p-135 = 2^-134.011`; smallest overflow `2^128`. Counterexample: `p = q = (1+2^-7)·2^-75` gives `2^-149` instead of `0x1.0404p-150`.

Scaling (2 126 905 344 pairs `(x, k)`, all 2^17 low-bit patterns, 9 exponents, `k ∈ [−300, 300]`): 79 757 213 mismatches, every one with
`|2^k x| < 2^-126`; a further 8 290 304 only because `rn(x)` itself is `Inf`; **zero** mismatches when `rn(x)` is finite and `|2^k x| ≥ 2^-126`.
Minimal: `x = 1 + 3·2^-8`, `k = −130`: `rn(2^k x) = 2^-130`, `2^k rn(x) = 0x1.04p-130`.

## 3. Binary32 evaluation of abar (attack 3) — `a3_abar_rect.py`, `a3b_abar_engine.py`

**Summation-only claim survives.** 846 lower-triangular binary32 arrays (`C` from 3 to 256; Gaussian, Cauchy, range `e^±60`,
near-cancelling pairs, decaying bands, subnormals): `|rect_hat − rect| ≤ γ_{2C}·Σ|W|` always, worst ratio 0.162.

**rowsum−colsum loses everything, norm-wise, inside the ranges.** `C = n = p = 64`, `a_t = −80/64`, `b_j = x_j = e_j`,
`c_i = e_i + 1e-4·|N(0,1)|`, `ybar_i = e_i + 1e-4·|N(0,1)|` (seed 0). All off-diagonal `W_ij > 0`, `κ_rect = 1.00`, diagonal `W_ii ≈ 1`:

| Form | relative L2 error of `abar` |
|---|---|
| rectangle | 7.7e-8 |
| rowsum−colsum | **1.000** (every component lost) |

Same at `C = 128` (1.000) and `C = 256, n = p = 128` (1.000); with noise 3e-3 the error is 0.47. With generic Gaussian data
rowsum−colsum is only 2–6× worse norm-wise (6.2e-7 vs 2.7e-7), but a single step `a_32 = −40` gives `abar_32 = 5.28e-17` exactly,
`5.2819e-17` from the rectangle and `−6.77e-5` from rowsum−colsum (relative error 1.3e12).

**Rectangle form bad for reasons other than `κ_rect`** (all with `κ_rect = 1`, all `W > 0`):

| Cause | Input | `abar` error | Compare |
|---|---|---|---|
| C1 `L = exp(S_i − S_j)` from a binary32 prefix sum that stagnates | `a_1 = −79.5`, `a_t = −3.7e-6` (t ≥ 2); `S` has 1 distinct value; `G`, `Z` and the summation exact | componentwise 1.19e-4 (C=64), 2.37e-4 (128), 4.76e-4 (256) | 15.6× `γ_{2C}`; above the 5e-5 target. With a TwoSum-compensated `S`: ≤ 9.8e-9 |
| C1b same, non-stagnating | `a_1 = −79.5`, `a_t ~ −U(0, 2e-3)`, 5 seeds | 4.7e-6 … 5.2e-5 | `γ_{2C}` = 7.6e-6 (C=64), 3.1e-5 (C=256) |
| C2 cancellation inside `G = C B^T` | `c_i ⟂ span(b)` plus `δ·w`, `a = 0`, seed 42 | plain binary32 `G`: 5.8e-5 (δ=1e-3), 5.4e-4 (1e-4), 4.9e-3 (1e-5). Ozaki-2 engine `G`, `Z`: 2.3e-5 (δ=0.1), 2.3e-4 (0.01), 2.3e-3 (1e-3) | `γ_{2C}` = 7.6e-6 |
| C3 `M = L∘G` subnormal although `W` is normal | only `b_1 ≠ 0`, `a_2 = −80`, `G ≈ 7e-10`, `Z ≈ 7e9` | `(L∘G)∘Z`: 1.8e-3. `L∘(G∘Z)`: 1.7e-7 | reuse of the forward `M` is the hazard |

So the claim is true relative to the exact rectangle sum of the computed `W`; relative to the true `abar` it needs an accurate `L`,
a condition number built from `|C||B|^T ∘ |Ybar||X|^T`, and no underflow in `M`. On generic Gaussian data the engine rectangle form
with Ozaki-2 `G`, `Z` gives 3.4e-6 … 1.0e-5 (12 runs).

## 4. Kills K1–K5 — `k1_k4_kills.py [k1|k2|k3|k4|x1]`, `k5_*.py`

Reference levels on 64×64 Gaussian binary32 operands: 1 GEMM 2.3e-3, Ozaki-2 (3 GEMMs) 4.3–4.5e-6.

**K1.** Power-of-two equilibration leaves the rounded operands bitwise unchanged up to scaling (verified), so the error is
identical. Arbitrary real diagonal scalings `D1^-1·MM(D1 A D2, D2^-1 B D3)·D3^-1`, applied exactly in binary64, optimised by
150 random draws plus a full coordinate sweep (8 candidates per coordinate, all three scalings):

| Data | n | 1 GEMM | best equilibrated |
|---|---|---|---|
| Gaussian | 64 | 2.29–2.39e-3 | 1.73–1.77e-3 |
| Gaussian | 128 | 2.36–2.38e-3 | 2.30–2.35e-3 (random search only) |
| log-uniform `e^±6` | 64 | 2.36–2.41e-3 | 1.40–1.43e-3 |
| log-uniform | 128 | 2.37–2.38e-3 | 2.25–2.30e-3 (random search only) |

**K2.** `A − rn(A)` has a flat spectrum: `σ_1/σ_median = 2.5`, top `n/4` singular values hold 63 % of the energy (Gaussian, n = 64, 128).
Error after the best possible rank-k correction of the product (Eckart–Young, a lower bound for any rank-k fix) / after rank-k
truncation of the operand residuals:

| Data, n | k=1 | k=4 | k=n/8 | k=n/4 |
|---|---|---|---|---|
| Gaussian, 64 | 2.18e-3 / 2.18e-3 | 1.92e-3 / 2.01e-3 | 1.63e-3 / 1.80e-3 | 1.21e-3 / 1.36e-3 |
| Gaussian, 128 | 2.31e-3 / 2.32e-3 | 2.17e-3 / 2.21e-3 | 1.72e-3 / 1.85e-3 | 1.26e-3 / 1.43e-3 |
| log-uniform, 64 | 2.32e-3 / 2.34e-3 | 2.00e-3 / 2.09e-3 | 1.66e-3 / 1.82e-3 | 1.14e-3 / 1.37e-3 |

Exception worth knowing: when `A` and `B` are rank 1 the correction term is rank 2 up to `2^-16`, and the product-level rank-2
correction reaches 3.7e-5 (n=64) / 5.3e-6 (n=128). Operand-level truncation never works (≥ 1.2e-2 at n=64, ≥ 1.4e-3 at n=128).

**K3.** `sr_1_8_7`, n = 64, 3 seeds: K=1 3.3e-3, K=2 2.35e-3, K=3 1.9e-3, K=16 8.2e-4, K=256 2.1e-4, K=1024 1.05e-4.
`err·√K = 3.3e-3` throughout, so K ≈ 1.1e5 for 1e-5. A single SR GEMM is √2 worse than a single RN GEMM (2.3e-3).

**K4.** Split A only: 1.657e-3 (Gaussian), 1.647e-3 (log-uniform). Split B only: 1.644e-3, 1.778e-3. It works only when the
unsplit operand is already (1,8,7)-exact (2.5e-6).

**K5.** Scalar problem exactly as posed (`a, b ∈ [1,2)`, 16 significant bits, `p_t, q_t` 8-bit floats).
Construction with ratio parameter `k` (formula-based, valid for any binary32 input):

    p1 = rn8(a·k/(k+1)),  p2 = rn8(a − p1),  q1 = rn8(b),  q2 = rn8(b − k·(q1 − b))
    f − ab = (p1 + p2 − a)·b + (q1 − b)(p1 − k·p2) + p2·(q2 − (b − k(q1 − b)))

The three error terms are about `2^-8/(k+1)`, `2^-16·k`, `2^-8/(k+1)`; the optimum is `k ≈ 2^4.5`.

| Variant | max rel. error | rms | Scope |
|---|---|---|---|
| formula, k = 21 | 6.098e-4 = 2^-10.68 | 1.190e-4 | exact over all 2^30 pairs |
| formula, k = 28 | 6.567e-4 = 2^-10.57 | 1.074e-4 = 2^-13.18 | exact over all 2^30 pairs |
| per-value tables after alternating lattice search from k = 21 | **5.584e-4 = 2^-10.81** | 1.219e-4 | exact over all 2^30 pairs; stalls after round 0 |
| 225-member family with lattice redundancy and non-dyadic decoder weight | best 5.894e-4 = 2^-10.73 | — | exact max; every best member has no redundancy |
| 245 rms-tuned variants | 5.70e-4 | **1.072e-4 = 2^-13.19** | 4096×4096 sample |
| 2 GEMMs, 64×64 Gaussian / log-uniform binary32 operands, k = 23…31 | — | 1.06e-4 … 1.20e-4 Frobenius | 3 seeds each |
| reference: 1 product | 7.77e-3 | 2.26e-3 | full grid |

So `2^-12` in the max norm is not reached (best is 2.3× above), `2^-14` is not reached in rms either (1.76× above), and the
A1 target 1e-5 is 11× away. Two elementwise products give about 1.5·8 = 12 bits, between 1 product (8) and 3 products (16).

Why this is a floor and not a lack of imagination (`k5_anova.py`). Put `u(a) = (p1, p2)/a`, `w(b) = (q1, q2)/b`, `m = E_a u`,
`w̄ = E_b w`, `Σ_u = Cov_a u`, `Σ_w = Cov_b w`. Then, exactly,

    E_{a,b}(<u,w> − 1)² = (<m,w̄> − 1)² + w̄ᵀ Σ_u w̄ + mᵀ Σ_w m + tr(Σ_u Σ_w)
                            bias          a-side repr.  b-side repr.  interaction

(verified on the full grid: 1.0738e-4 from both sides for k = 28). Let `q ≈ 1.64e-3` be the rms relative rounding error of an
8-bit float (measured 1.60e-3 … 1.69e-3 for `rn8(c·a)`, eight values of `c`; `rn` is pointwise optimal), and `ρ = m_2 w̄_2` the
share of the second product.

* Each coordinate of `u` and `w` is an 8-bit float divided by its argument, so its variance is at least `q²` times its squared
  mean. If the two representation terms are small, `Σ_u` and `Σ_w` are nearly rank one, orthogonal to `w̄` and `m`, and these
  coordinate bounds force `tr(Σ_u Σ_w) ≥ q⁴((1−ρ)/ρ)²`. Measured interaction against `q²(1−ρ)/ρ`: 3.895e-5 / 3.873e-5 (k=15),
  5.415e-5 / 5.399e-5 (k=21), 7.177e-5 / 7.180e-5 (k=28), 1.023e-4 / 1.024e-4 (k=40).
* Each representation term is about `q·ρ` (the rounding of the small factor). Choosing among N lattice candidates divides it by
  N but multiplies the spread, hence the interaction, by N on that side; the optimum is N = 1 (confirmed by both scans).
* Minimising `2(qρ)² + (q²(1−ρ)/ρ)²` over `ρ` gives **1.10e-4 ≈ 1.68·q^1.5**, at `ρ ≈ 1/29`. The construction sits on it (1.07e-4).

Status: the identity is exact and checked; the two quantisation steps are HEURISTIC (argued and measured, not proved for
arbitrary maps). Conclusion: two elementwise products cannot reach `2^-14` or 1e-5 in the Frobenius sense unless this
argument has a hole. For the scalar max norm the same argument only gives max ≥ rms ≈ 2^-13.2, so "max below 2^-12" is not
excluded; I found no construction within 2.3× of it.

**X1 (not asked, relevant to the target).** The symmetric 3-GEMM scheme misses 1e-5 in the worst case:
`A = B = (1+2^-8)·ones(64,64)` gives 1.514e-5; every entry `0x1.01008p0 = 1 + 2^-8 + 2^-17` gives **3.034e-5**, also with random
signs and exponents (3.034e-5). Generic Gaussian: 4.3–4.5e-6.

## 5. Hidden failure modes at the stated ranges (attack 5) — `a5_ranges.py`, `a5b_accumulate.py`, `a5c_lrec_coherent.py`

Thresholds at `L = e^-80 = 2^-115.42`: the 2-term split of `M = L∘G` is accurate only for `|M| ≥ 2^-118`, i.e. `|G_ij| ≥ 0.167`;
the 3-term split is exact only for `|G_ij| ≥ 42.7`; `rn` keeps its relative bound for `|G_ij| ≥ 6.5e-4`. `exp(S_i − S_j)` itself
stays normal down to −87.3.

All-Ozaki-2 forward (6 GEMMs) on generic Gaussian data: 5.8e-6 … 6.8e-6 for every `C`, `n`, `p`, `S_C` tried, a margin of 1.5×.

| Failure | Input (all inside the ranges) | Forward relative L2 error | Fix, verified |
|---|---|---|---|
| F1 stagnating binary32 prefix sum | `a_1 = −79.5`, `a_t = −3.7e-6`, Gaussian data | 9.8e-5 (C=64), **3.8e-4** (C=256) | compensated `S`: 6.6e-6, 6.3e-6 |
| F1b same, generic small decays | `a_1 = −79.5`, `a_t ~ −U(0, 2e-3)` | 1.28e-5 (C=64), 2.34e-5 (C=256) | compensated `S`: 6.5e-6, 6.4e-6 |
| F2 underflow of the low split `M_l` | only `b_1 ≠ 0`, `c_1 = 0`, `a_2 = −80`, so every output carries `e^-80` | 1.9e-5 (`\|G\| ~ 0.1`), 1.9e-4 (0.01), **1.9e-3** (0.001) | scale `M` by `2^100` before splitting: 6.7e-6, 6.9e-6, 6.4e-6 |
| F3 adversarial significands | every entry of `Cmat`, `Bmat`, `X` has significand `0x1.01008p0` | 3.9e-5 | none within 3 GEMMs |
| F4 accumulation order | 256 positive exact products chosen greedily against sequential summation | 8.2e-6 from accumulation alone (`γ_255` = 1.52e-5) | an order assumption or a probabilistic bound |

Remarks.

* F2 contradicts the statement in `PREC-A1.md` §1 that the `2^-134` absolute errors are "invisible in `Y`". They are invisible
  only when some entry of the row is not damped by `e^-80`. Generic Gaussian census at `C = 256`: 0.8 % of the entries of `M`
  are below `2^-118` when the decay sits in one step, none when it is uniform; `W` goes subnormal for 1.9 % (ybar scale 1e-3)
  to 50 % (1e-6) of the entries when the decay sits in one step.
* F1 is the same mechanism as E1 in `PREC-A1.md` and P3 in `ALG-A2.md`, but 60× worse than the worst they report (6.4e-6).
* The log-domain column recurrence survives a targeted attack: constant decays make its rounding coherent, and the worst of
  200 000 constants gives 7.7e-7 on `Y` (`a = −0x1.0d02cp-7`, C = 256), 8× the quoted floor but harmless.
* 256 copies of one exact 16-bit product sum with zero error in binary32, for all 7 102 distinct products.
