# PREC-W2: floating-point analysis for A3 (gated causal depthwise conv, trees, recompute) and D2 (top-K teacher tail mass)

Agent: `prec-w2` (coord1, wave 2). Scripts, raw JSON and logs: `/workspace/claude-work/scratch/coord1/prec-w2/` (index in §5).
Labels: **PROVED** (proof given here), **VERIFIED** (numerically; precision, inputs, script and seed stated), **FAILED** (counterexample
given), **CONJECTURED**. Every bound below is asserted in a script. The tables give the measured worst ratio (error / bound).

## Notation and platform constants

`u8 = 2^-8`, `v8 = u8/(1+u8)` (sharp relative error of `rn = rn_1_8_7` on normal numbers; PREC-A1 Lemma 1), `u32 = 2^-24`, `u64 = 2^-53`,
`γ_k = k·u32/(1−k·u32)`, `γ64_k` is the same with `u64`. `F8` is the set of (1,8,7) numbers. The depth `d_i` of a summand is the
number of binary32 roundings it passes through in a given summation tree.

* `u_e := 4·u32`, the assumed relative-error bound of binary32 `exp` with normal output. VERIFIED EXHAUSTIVELY for numpy: it holds for every
  binary32 `x` with `2^-40 ≤ |x| < 88.72` and `exp(x) ≥ 2^-126`, with max 3.57·u32 at `x = −62.0295`. CUDA `expf` is documented ≤ 2 ulp ≤ 4·u32.
  With subnormal outputs (`x < −87.34`) the max is 6.15·u32, so those outputs need an additive `2^-150` term. Measured on random samples only:
  4.17·u32.
* `u_l := 6·u32` for binary32 `log`. VERIFIED EXHAUSTIVELY on 42 sampled binades in `[2^-60, 2^60)`, including `[1/2, 2)`: max 4.58·u32.
* `L1 = max|SiLU'| = 1.0998393` at `v = 2.39936`; `max|SiLU''| = 1/2` at `v = 0`; min SiLU = −0.27846 at `v = −1.27847`.

## P. Production-shape addendum: the two key deliverables

Scope set by the coordinator: H ∈ {2048, 2880, 4096, 6656}, T ∈ {1024…32768}, batch B ∈ {1, 16} for A3; M ∈ {131072, 202048, 262144} and
K ∈ {32, 64, 128} for D2. Pure lower bounds (the condition-number statement in §D2.1) are not needed for these deliverables.

### P.1 A3: recommended block size for the `w̄` (and `b̄ias`) reduction — **R64**

**Recommendation.**
- Each thread sums a **sequential run of b = 64 tokens**, strided by 32 lanes, so loads stay coalesced.
- A **warp-shuffle tree** combines the 32 lanes. One (CTA, channel tile) therefore covers a chunk of **L = 2048 tokens**.
- The `m = ⌈N/2048⌉` chunk partials (K·H floats each) are merged by a **deterministic pairwise tree**, in binary32 or binary64.
- Products `fl32(v̄·x̃)` cost one extra rounding.

**PROVED** (Theorem A3-2):

    |w̄̂_{k,c} − w̄_{k,c}| ≤ γ_{63 + 5 + ⌈log2 m⌉ + 1} · Σ_n |v̄_{n,c} x̃_{n−k,c}|   ≤ γ_77 = 4.59e-6   for every production shape (N ≤ 2^19).

The bound is per channel and independent of H. H enters only through workspace and grid size.

| shape | m (partials) | bound γ_eff | partial workspace (K = 4) | CTAs (8 channels × 32 lanes) |
|---|---|---|---|---|
| T = 1024, B = 1 (all H) | 1 → no merge pass | 4.11e-6 | 0 extra (single chunk) | 256 (H = 2048) … 832 (H = 6656) |
| T = 32768, B = 1 | 16 | 4.35e-6 | 0.5 MiB (H = 2048) … 1.6 MiB (H = 6656) | 4096 … 13312 |
| T = 32768, B = 16 | 256 | 4.59e-6 | 8 MiB … 26 MiB | 65536 … 212992 |

Comparison at T = 32768, B = 16 (N = 2^19):
- plain sequential, or fp32 atomics over the partials: γ_N = **3.2e-2**;
- sequential blocks of √N, sequential across blocks: 9.2e-5;
- the coordinator suite's 256-block + binary64 scheme: 1.5e-5;
- R16: 1.85e-6, but 4× the workspace (104 MiB at H = 6656);
- R256: 1.59e-5.

**Crossover guard:** for N ≤ 2048 there is one chunk, so the kernel is a single sequential-run + warp-tree reduction with no partial buffer and
no merge pass. That is zero overhead against the baseline at N = 1024. At the largest shape the merge pass reads 26 MiB, against ≈ 21 GB of
`x̃`/`v̄` traffic (0.12 %).

**VERIFIED** (`a3_prod_wbar.py`, seed 20261204, 28 s).
- Every T ∈ {1024…32768} × B ∈ {1, 16}, 24 sampled channels per shape.
- All H channels at (H = 6656, N = 1024) and (H = 2048, N = 16384).
- Production-like terms: `v̄ = ȳ·SiLU(z)·SiLU'(v)` in binary32, `x̃` in (1,8,7), channel scales spanning 10^±1, and four correlation levels
  between `v̄` and `x`.
- Every bound is asserted. Worst ratio over all shapes: R64 0.041, b256_f64 0.031, sequential 0.031.

Max error / Σ|a| over all shapes: R64 **2.9·u32**, b256_f64 8.0·u32, √N-blocks 17·u32, sequential **6351·u32**.
Gradient relative error `|ŵ − w|/|w|` at N = 2^19:

| family (median Σ|a|/|w|) | sequential | √N blocks, rec-rec | 256-blocks + binary64 | **R64** | R16 |
|---|---|---|---|---|---|
| aligned (1) | **3.8e-4** | 5.2e-7 | 5.0e-8 | 8.1e-8 | 8.1e-8 |
| corr50 (1.6) | 7.4e-5 | 8.8e-7 | 4.7e-8 | 8.5e-8 | 8.5e-8 |
| corr05 (16) | 2.9e-5 | 7.4e-7 | 6.1e-8 | 6.6e-8 | 8.6e-8 |
| uncorr (396, i.e. heavy cancellation) | **1.5e-3** | 8.5e-5 | 3.1e-5 | 5.6e-5 | 5.9e-6 |

In the uncorrelated row the error is set by the cancellation `Σ|a|/|w| ≈ 400` times ≈ 1.4·u32. Only a shorter sequential run lowers it.

Full-H maximum over channels (aligned): sequential 31·u32 / 133·u32 against R64 2.5·u32 / 2.9·u32, at (H = 6656, N = 1024) /
(H = 2048, N = 16384). The coordinator suite's choice (b = 256, binary64 across blocks) is also safe at production shapes (bound 1.5e-5,
measured ≤ 8·u32). Its workspace, if partials are materialised in binary64, is 16× R64's. Implemented with binary64 atomics instead, it needs
no workspace but is bitwise reproducible only up to the final rounding.

**Dynamic filter `W̄_f`.** Split-K workspace is not feasible at production H: one partial is K·H²·4 B = 709 MB at H = 6656. Instead, fold the
fp32 MMA accumulator into a second fp32 register accumulator every C tokens. That is the "rec-rec, b = √N" schedule: depth ≈ 2√(N/κ),
`γ ≤ 9.2e-5` at N = 2^19, measured ≤ 17·u32 (the `rr_sqrt` column), which is ≥ 40× below the (1,8,7) operand term `v8` of `w̄_t`
(§A3.2). **PROVED** (Theorem A3-2 with depth b−1+m−1).

### P.2 D2: the "oracle sends log Z_tail" fix at production shapes

**PROVED** (Theorem D2-D) and **VERIFIED** (`d2_prod.py`, seed 31337, 288 instances = 3 M × 3 K × 4 ε-decades × 2 students × 2 seeds,
ε = target·10^U(−0.3, 0.3), τ = 30, 22 s). Every bound is asserted.

Instance-free a-priori bounds on `|ε̂/ε − 1|` (valid for ε ∈ [target/2, 2·target]):
- With a binary32 oracle pipeline (pairwise sums): `θ = (1+ρ_t)(1+γ_{⌈log2 M⌉}) − 1`, `ρ_t = e^{2τu32}(1+u_e) − 1`.
  - Fix A (send `log Z_tail`, `log Z_q`): `Δ ≤ 2θ' + u_l(|log ε| + 2 log M) + 2u32(τ + log M) + u32|log ε|`.
  - Fix B (send `log ε`): the same `Δ` without the `2u32(τ + log M)` term.
  - Here `θ' = −log(1−θ)`, and `rel ≤ e^Δ(1+u_e) − 1`.
- With an exactly rounded binary64 oracle:
  - A: `rel ≤ e^{u32(|LZT|+|L|+|log ε|)}(1+u_e) − 1`;
  - B: `rel ≤ e^{u32|log ε|}(1+u_e) − 1`.

| M | ε | fix A, b32 oracle | fix B, b32 oracle | fix A, exact oracle | fix B, exact oracle | **measured max** (A / B, b32 oracle) | subtraction form, measured |
|---|---|---|---|---|---|---|---|
| 131072 | 1e-1 | 2.5e-5 | 2.0e-5 | 5.4e-6 | 4.2e-7 | 9.3e-7 / 1.8e-7 | 9.1e-6 |
| 131072 | 1e-7 | 3.0e-5 | 2.5e-5 | 6.2e-6 | 1.2e-6 | 2.1e-6 / 1.1e-6 | **8.0 (KL non-finite 6/12)** |
| 202048 | 1e-3 | 2.7e-5 | 2.2e-5 | 5.7e-6 | 6.9e-7 | 1.1e-6 / 4.3e-7 | 5.7e-4 |
| 202048 | 1e-7 | 3.1e-5 | 2.6e-5 | 6.3e-6 | 1.2e-6 | 1.0e-6 / 8.4e-7 | **18.9 (7/12)** |
| 262144 | 1e-5 | 2.9e-5 | 2.4e-5 | 6.0e-6 | 9.7e-7 | 1.2e-6 / 7.6e-7 | 0.13 |
| 262144 | 1e-7 | 3.1e-5 | 2.6e-5 | 6.3e-6 | 1.2e-6 | 1.3e-6 / 1.3e-6 | **11.0 (6/12)** |

Worst ratios: 0.149 (fix A, instance bound), 0.070 / 0.048 (A / B, a-priori), 0.54 / 0.72 (exact oracle A / B).

Measured at production shapes:
- Student `p_tail` by direct masked accumulation: ≤ 2.1e-7 relative, versus 2.3 by subtraction at ε = 1e-7.
- KL value, non-negative shared-shift form: ≤ 3.6e-6 relative, versus 3.9e-3–9.2e-3 for the log-ratio form at a close student (KL ≈ 1e-4).
- Gradient with the K+2-scalar projection: ℓ1 relative error ≤ 2.0e-5.
- (1,8,7) teacher logits `y_I`: 5–7 % error in ε already at ε = 0.1.
- `log ε` sent in (1,8,7): up to 6.4e-2 at ε = 1e-7.
- ε sent in (1,8,7): ≤ 3.8e-3.

**FAILED: the coordinator suite's stated direct-form bound** (`verify/test_thm_d2_topk_tail_reconstruction.py`, lines 497–509:
`rel_dir ≤ (|log Z_t| + |log Z_q| + 2)·u32·1.01`).
- It omits the rounding of the difference (`u32|log ε|`) and undercounts the binary32 `exp` error (up to 3.57·u32, measured exhaustively).
- Counterexample: `log Z_t = 0.0974836455501098`, `log Z_q = 16.112984638038927` gives `rel = 1.96e-6`, against a stated bound of `1.10e-6`.
- 506950 of 8·10^7 random production-range draws violate it; worst ratio 1.79. The test itself passes on its single instance per ε.
- **Corrected (PROVED):** `rel ≤ e^{u32(|log Z_t| + |log Z_q| + |d̂|/(1−u32))}(1+u_e) − 1 ≤ (|log Z_t| + |log Z_q| + |log ε| + 4)·u32·1.01`.
  Worst ratios on the same 8·10^7 draws: 0.953 and 0.944 (`d2_direct_bound_search.py`).

**Protocol recommendation (precision only).**
- Send `log ε` computed in the oracle from its **directly accumulated** tail (fix B). It is the most accurate, since no |L|-sized
  intermediate is rounded: ≤ 2.6e-5 a priori with a binary32 oracle, ≤ 1.2e-6 with a binary64 oracle.
- Or send `log Z_tail` together with `log Z_q` (fix A), when the shared-shift NN form is used: ≤ 3.1e-5 a priori, measured ≤ 2.1e-6.
- Either way: binary32 scalars, `y_I` in binary32, direct student `Z_tail`. Never `1 − Σ_I q_i` or `1 − Σ_I p_i`.

## 0. Verdicts

| # | Item | Verdict | Worst ratio measured / bound | Main consequence |
|---|---|---|---|---|
| A3.0 | Lemma P (`fl32(ab) = ab` for `a,b ∈ F8`, `ab = 0` or `|ab| ≥ 2^-134`) | **PROVED**, asserted on every forward product | exact | FMA and mul+add give bitwise identical results on the (1,8,7) engine |
| A3.0 | Lemma X (n products with lsb-exponent spread r are summed exactly in any order if `n ≤ 2^(8−r)`) | **PROVED**, VERIFIED (2400 trials, 3 random orders each); fails beyond the bound (n = 300, r = 0) | exact | explains why tree, flat and other orders are usually bitwise equal for K ≤ 5 |
| A3.1 | forward `v_t`, (1,8,7) operands, binary32 accumulation: `|v̂−v| ≤ γ_K|b| + Σ_k[(1+v8)²(1+γ_{d_k})−1]|w_k x_{t−k}|` | **PROVED**, sharp | 0.9961 (adversarial ties), ≤ 0.95 random; arithmetic part 0.9999997 | relative error ≤ (2v8+…)·κ_t; measured ≤ 1.88·u8·κ for κ up to 5.6e14 |
| A3.1 | gate `SiLU(v)·g` in binary32 | **PROVED** for `v̂, z > −88.72` | 0.9961 (attained at `v = 2.399`) | below −88.72 the computed value is −0 and the absolute error is < 2.7e-37·|g| |
| A3.1 | adjoint `x̄` (K-term correlation), `v̄` elementwise, end to end | **PROVED** | 0.99997 (fp32 path), 0.9961 (engine), 0.9999998 (arithmetic); `v̄` ≤ 0.93; end to end ≤ 0.86 | needs an additive underflow term `(1+γ)(2^-150 + 2^-134|w|[|v̄|<2^-126])`; **FAILED** without it ('wide' family, v̄ ≈ 1e-41) |
| A3.2 | reductions for `w̄`, `b̄ias` over N = T·batch ≤ 524288, all schedules | **PROVED**, attained | ≥ 0.996 for every schedule (tie family; 0.939 for recursive at N = 2^19) | **plain recursive binary32 has γ_N = 3.2e-2 > u8** and measured 7.3e-3 relative on constant data. Recommended: hierarchical (16 sequential, tree over 256 lanes, pairwise over chunks): γ_31 = 1.85e-6 |
| A3.2 | dynamic filter `W̄_f` on the engine | **PROVED**, attained | 0.94 (tie operands) | the (1,8,7) rounding of the per-token `w̄_t` (v8) dominates the error, not the accumulation (once split-K is used) |
| A3.3 | recompute v in backward | **PROVED** (conditions), VERIFIED bitwise | — | bitwise identical iff the same ops run on the same bits in the same order; FMA is irrelevant with (1,8,7) operands; FTZ/DAZ and cache precision are the hidden traps |
| A3.3 | mismatch when the order differs: `≤ Σ(γ_{dF}+γ_{dB})|a_i| ≤ 2γ_K(|b|+Σ|π|)` | **PROVED**, attained (K = 3) | 0.9999996 | O(K·u32): harmless numerically but breaks bitwise determinism tests |
| A3.4 | tree forward = flattened forward | **PROVED**, VERIFIED bitwise (3 trees, edges shorter than K−1, all paths) | exact | same per-token arithmetic |
| A3.4 | prefix cotangents, tree vs flattened: `≤ Σ(γ_{dA}+γ_{dB})|π| ≤ 2γ_{n_s−1}Σ|π|`, `n_s ≤ 1 + B(K−1)` | **PROVED** | 0.64 (tie data), 0.21 (random) | only the summation order differs; usually bitwise equal by Lemma X |
| D2.1 | subtraction `ε̂ = 1 − Σ_I q̂_i`: `|ε̂−ε| ≤ (1−ε)[(1+ρ)(1+γ_{K−1})−1]` | **PROVED**; the condition number (1−ε)/ε is attained | 0.999 (construction C1); ≤ 0.23 on logit data | relative error ≈ c/ε with c ≈ 10–21·u32 (binary32), 1.5–3.2·u8 ((1,8,7) logits). Sending ε this way **FAILS**: the KL is non-finite in 18/24 logit cases at ε = 1e-7, and ε̂ = 0 exactly in constructions C2/C3 |
| D2.2 | direct `Z_tail` / send `log Z_tail` or `log ε` (binary32): relative error of ε independent of ε | **PROVED** | ≤ 0.16 | measured ≤ 1.4e-6 for every ε ∈ [1e-7, 1e-1]; the bound is ≤ 239·u32 = 1.4e-5 |
| D2.2 | `log ε` sent in (1,8,7) | **PROVED** bound `e^{Δ+v8|log ε|}(1+u_e)−1` | — | 6.9e-3 measured at ε = 1e-7 (bound 6.5e-2). Send ε itself in (1,8,7) (≤ v8) or log ε in binary32 |
| D2.3 | KL value: log-ratio vs non-negative shared-shift form | **PROVED** (bound for NN form), VERIFIED | NN bound ratio ≤ 0.092 | log-ratio form: relative error 5e-3–8e-3 at KL ≈ 1.4e-4 even with direct tails; NN form: ≤ 2.1e-6 |
| D2.3 | gradient: common-shift error `c·p`; projection from K+2 scalars | **PROVED** to first order, VERIFIED | — | ℓ1 relative error 8.8e-5 → 1.5e-5 (ε = 0.1) and → ≤ 1.04e-6 (ε ≤ 1e-3) |
| D2.4 | coarse term `ε log(ε/p_tail)` and `ε φ(log(p_tail/ε))`, binary32 and (1,8,7) transport/arithmetic | **PROVED** | ≤ 0.52 | (1,8,7) transport of (ε, p_tail) makes the log-ratio KL wrong by up to 2.8× (fp32 arithmetic) and 8.7× ((1,8,7) arithmetic) at ε = 0.1 with a close student; the NN form errs by 1.6e-2 / 8.6e-2 |

Things you did not ask for but should know:

1. **The worst A3 failure is ordinary recursive accumulation of `w̄`.** It is not a corner case. A constant summand (for example `v̄·x` locally
   constant) summed recursively over 2^19 terms gives 1.22e5·u32 = **7.3e-3** relative error. That is more than u8 and therefore worse than storing
   the result in (1,8,7). fp32 `atomicAdd` over batch×chunks is recursive in a nondeterministic order.
2. **(1,8,7) teacher logits are fatal for the subtraction form even at ε = 0.1:** 9 % error, and ε̂ < 0 already at ε = 1e-3. The oracle must send
   `y_I` (or `log q_i`) in binary32.
3. **Recompute is more accurate than storing `v` in (1,8,7).** A stored-(1,8,7) `v` mismatches the forward by up to `v8|v̂|`. The recompute
   mismatches by 0 under the conditions of §A3.3.
4. **A conv-state cache kept in (1,8,7) while the flat path used binary32 `x` gives a u8-level tree-vs-flat mismatch, not a u32-level one.**
   Measured ≤ 0.88·u8 relative to the cached taps, on the first K−1 tokens after each boundary.
5. All forms in binary32 share a **common log-partition error c ≈ 1e-6–5e-6**. In the gradient it appears as the vector `c·p`, with ℓ1 norm `|c|`.
   It is removed by `ĝ ← ĝ − μ p̂` with `μ` computed from K+2 scalars, so no extra pass over M is needed (§D2.3).

---------------------------------------------------------------------------------------------------------------------------

# Part A3: gated causal depthwise convolution

Per channel (depthwise; all statements are per channel and componentwise): `v_t = b + Σ_{k=0}^{K−1} m_k(t) w_k x_{t−k}`, with segment mask
`m_k(t) = [σ_t = σ_{t−k}]`; `y_t = SiLU(v_t)·g_t`, `g_t = SiLU(z_t)`; `v̄_t = ȳ_t g_t SiLU'(v_t)`; `x̄_s = Σ_k m_k(s+k) w_k v̄_{s+k}`
(rows `s = 2−K … 0` give `X̄0`). Engine model: operands `x̃ = rn(x)`, `w̃ = rn(w)` (and `rn(v̄)` in the backward), binary32 accumulation.

## A3.0 Three lemmas

**Lemma P (exact products). PROVED.** Let `a, b ∈ F8` and suppose `ab = 0` or `2^-134 ≤ |ab| < 2^128`. Then `fl32(ab) = ab`.
*Proof.* `a = A·2^α`, `b = B·2^β` with integers `|A|, |B| < 2^8`, so `ab = AB·2^{α+β}` with `|AB| < 2^16`. If `|ab| ≥ 2^-126`, the 16
significant bits fit into 24. If `2^-134 ≤ |ab| < 2^-126`, the least significant bit of `ab` is `≥ 2^{−134−15} = 2^-149`, so `ab` is a binary32
subnormal. ∎
**Corollary.** `fma(w̃, x̃, acc) = fl(w̃x̃ + acc) = fl(fl(w̃x̃) + acc)`: FMA contraction cannot change any result of the (1,8,7) engine.
VERIFIED bitwise (`a3_q3q4_recompute_tree.py`, K = 3, 4, 5, T = 4096, D = 32). With binary32 operands, 40–45 % of outputs differ.

**Lemma X (exact sums of engine products). PROVED.** Let `π_1, …, π_n` be products of (1,8,7) numbers with least-significant-bit exponents
`e_i` (so `π_i ∈ 2^{e_i}·Z`, `|π_i| < 2^{e_i+16}`). Let `r := max e_i − min e_i`. If `n ≤ 2^{8−r}`, every summation order in binary32 is exact.
*Proof.* Every partial sum lies in `2^{e_min}·Z` and has magnitude `< n·2^{e_max+16} ≤ 2^{e_min+24}`, so it is representable. ∎
VERIFIED in `a3_exactness_lemma.py` (seed 1): 2400 trials at the boundary `n = 2^{8−r}`, r = 0…7, mixed signs, 3 random orders each, all
exact. Beyond the bound, n = 300 maximal products with r = 0 are not exact. Consequence: for K ≤ 5 taps and bias 0, whenever the products span
≤ 8 − ⌈log2 K⌉ binades, `v` is computed exactly and does not depend on the order. Most of the bitwise agreement observed in §A3.3–A3.4 comes
from this lemma. The bias, a 24-bit binary32 number, is what makes rounding possible.

**Lemma D (summation trees; difference of two evaluations). PROVED** (Higham, ASNA §4.2). If `ŝ` evaluates `s = Σ a_i` in binary32 through any
binary tree and `a_i` passes through `d_i` roundings, then `|ŝ − s| ≤ Σ_i γ_{d_i}|a_i| ≤ γ_{n−1}Σ|a_i|`. Binary32 additions have no
underflow error, because subnormal results are exact. For two evaluations A, B of the same summands,
`|ŝ_A − ŝ_B| ≤ Σ_i (γ_{d_i^A} + γ_{d_i^B})|a_i| ≤ 2γ_{n−1}Σ|a_i|`.

## A3.1 Forward, gate, adjoint (Q1)

**Theorem A3-1. PROVED.** Assume no overflow; operands are normal or zero, so the relative bound of `rn` holds. Underflow is handled by the
explicit additive terms below. Evaluate with the Mamba order `acc = b; acc += π_{K−1}; …; acc += π_0`, `π_k = m_k w̃_k x̃_{t−k}`
(Lemma P: exact). The depths are `d_b = d_{K−1} = K` and `d_k = k+1` for `k ≤ K−2`. For any other order, substitute its depths.

(F-arith) `|v̂_t − ṽ_t| ≤ γ_K|b| + Σ_k γ_{d_k}|π_k| ≤ γ_K(|b| + Σ_k|π_k|)`  (`ṽ` is the exact value with the rounded operands)

(F-total) `|v̂_t − v_t| ≤ γ_K|b| + Σ_k[(1+v8)²(1+γ_{d_k}) − 1]·|w_k x_{t−k}| ≤ γ_K|b| + [(1+v8)²(1+γ_K) − 1]Σ_k|w_k x_{t−k}| =: Δv_t`.
If `x` is already stored in (1,8,7), replace `(1+v8)²` by `(1+v8)`.

(G) For `v̂_t, z_t > −88.72`, with `ŷ = fl(silu32(v̂)·silu32(z))` and `silu32(v) = fl(v/fl(1+fl(exp(−v))))`:
`|ŷ_t − y_t| ≤ ρ_y|y_t| + (1+ρ_y)·L1·|g_t|·Δv_t`, where `ρ_y = (1+θ(v̂))(1+θ(z))(1+u32) − 1` and `θ(v) = (1+u32)/((1−u_e(1−σ(v)))(1−u32)) − 1`
(≈ `u_e(1−σ) + 2u32`).

(B) Adjoint. On the engine, with `v̄` rounded and order `k = 0, 1, …` (depths `K−1, K−1, K−2, …, 1`):
`|x̄̂_s − x̄_s| ≤ Σ_k { [(1+v8)^r(1+γ_{d_k+ρ}) − 1]·|w_k v̄_{s+k}| + (1+γ_{d_k+ρ})·U_k }`. Here `r = 2`, `ρ = 0` on the engine;
`r = 1`, `ρ = 1` for binary32 `v̄` times (1,8,7) `w` on CUDA cores; and `U_k = 2^-150 + 2^-134|w_k|[|v̄| < 2^-126]` (underflow).

(V̄) Elementwise `v̄̂ = fl(fl(ȳ·ĝ)·dsilu32(v̂))`, with `dsilu32(v) = s·(1+v·(1−s))` and `s = σ̂(v)`:
`|v̄̂ − v̄| ≤ |ȳ g|{(1+ρ_b)(F_d(v̂) + ½Δv) + ρ_b|SiLU'(v)|}`, where `ρ_b = (1+θ(z))(1+u32)² − 1` and
`F_d(v) = σ|B|[(1+θ)(1+u32)²−1] + σ(1+θ)(1+u32)²|v|[(1−σ)γ_2 + σθ(1+γ_2)]`, `B = 1 + v(1−σ)`.
The term `|v|σθ` is real: `1 − σ̂` carries an absolute error of order `u32` that is multiplied by `v`.

*Proof.* (F-arith) is Lemma D applied to the exact products (Lemma P). (F-total): `v̂ − v = Σ_k[π_k(1+θ_k) − w_k x_{t−k}] + bθ_b` with
`|θ_k| ≤ γ_{d_k}` and `π_k = w_k x_{t−k}(1+η_k)(1+ξ_k)`, `|η|, |ξ| ≤ v8`. Then
`|π_k(1+θ_k) − w_k x| ≤ [(1+v8)²(1+γ_{d_k}) − 1]|w_k x|`. (G): `exp(−v)(1+α)`, `|α| ≤ u_e`, gives
`1 + ê = (1+e^{−v})(1 + α(1−σ))(1+β_1)`. The quotient then has relative error at most `θ(v)`, and the same holds for `g`. Writing
`ŷ − y = [SiLU(v̂) − SiLU(v)]g(1+r) + y·r` with `|1+r| ≤ 1+ρ_y`, the mean value theorem with `|SiLU'| ≤ L1` finishes the bound.
(B) is the same argument as (F) with the correlation's depths. Underflow enters only through `rn` of subnormal inputs
(`|rn(a) − a| ≤ v8|a| + 2^-134`) and through the rounding of a product below `2^-126` (`≤ 2^-150`); additions are exact. (V̄): expand the six
roundings of `dsilu32`. Use `1 − σ̂ = (1−σ) − σθ` (exact by Sterbenz when `σ̂ ≥ ½`), then `|SiLU'(v̂) − SiLU'(v)| ≤ ½|v̂ − v|`. ∎

Outside the domain (`v̂ ≤ −88.72`), `exp(−v)` overflows, `silu32 = −0` and `dsilu32 = −0`. The true values satisfy `|SiLU(v)| ≤ |v|e^v`
(< 2.42e-37 at −88.8, 7.4e-38 at −90) and `|SiLU'(v)| ≤ (1+|v|)e^v`. The relative error is 100 %, the absolute error is < 2.7e-37·|ȳ g|. The
script asserts this additive term.

**VERIFIED** by `a3_q1_forward_adjoint.py` (seed 20261203; T = 2048, D = 32, K ∈ {3, 4, 5}; random segment masks with mean length 40; 0.5 s).
Families: `normal`; `wide` (magnitudes 10^±4, so subnormal `v̄` and exp overflow occur: 31–41 % of entries are outside the gate domain);
`cancel` (κ_t up to 5.6e14); `adv_op` (`x = w = v̄ = 1+2^-8`, which are ties rounding to 1, bias chosen so that `v = 2.399`); `adv_acc`
(`b = 1`, products `2^-24`, every addition a lost tie).

| ratio measured/bound (max over K = 3, 4, 5) | normal | wide | cancel | adv_op | adv_acc |
|---|---|---|---|---|---|
| F-arith | 0.915 | 0.987 | 0.990 | 0.127 | **0.9999997** |
| F-total | 0.924 | 0.952 | 0.944 | **0.99610** | 0.9923 |
| G | 0.748 | 0.838 | 0.819 | **0.99606** | 0.379 |
| V̄ | 0.920 | 0.837 | 0.932 | 0.004 | 0.077 |
| B engine (total / arith) | 0.917 / 0.987 | 0.948 / 0.998 | 0.937 / 0.954 | **0.99611** / 0 | 0 / **0.9999998** |
| B fp32 path | 0.942 | 0.937 | 0.998 | **0.99997** | 0.0001 |
| end to end x̄ | 0.854 | 0.691 | 0.756 | — | — |

Sharpness: the `adv_op` ratio `0.99610 = (2^-7+2^-16)/(2^-7+2^-15+2^-16+…)` is the exact value of `(1+u8)²−1` against `[(1+v8)²−1](1+u8)²`,
i.e. `1 − 2^-8`. With `u8` in place of `v8` the ratio would be 0.992. Relative-error form: `|v̂−v|/|v| ≤ (2v8 + v8² + (1+v8)²γ_K)κ_t` with
`κ_t = (|b| + Σ|w_k x_{t−k}|)/|v_t|`. Measured `max relerr/κ = 1.88·u8` (bound 1.99·u8) at κ up to 5.6e14.

## A3.2 The `w̄`, `b̄ias`, `W̄_f` reductions over N = T·batch (Q2)

**Theorem A3-2. PROVED** (Lemma D). For `s = Σ_{n=1}^{N} a_n`, with summands either exact engine products (`ρ = 0`) or `a_n = fl32(v̄_n x̃_n)`
(`ρ = 1`), `|ŝ − s| ≤ γ_{D+ρ}·Σ|a_n|`, where D is the maximal depth of the schedule:

| schedule | D (max depth) | γ_{D+1} at N = 2^19 |
|---|---|---|
| recursive | N − 1 | 3.23e-2 (> u8!) |
| blocked b, recursive inside and outside (m = ⌈N/b⌉) | b − 1 + m − 1; optimum b ≈ √N gives 2√N − 2 | 9.15e-5 (b = 1024) |
| blocked b, pairwise outside | b − 1 + ⌈log2 m⌉ | 1.59e-5 (b = 256) |
| blocked b, binary64 outside, final rounding to binary32 | `(1+u32)[γ_{b−1+ρ} + γ64_{m−1}(1+γ_{b−1+ρ})]Σ|a| + u32|s|` | 6.1e-5 (b = 1024), 1.5e-5 (b = 256) |
| pairwise | ⌈log2 N⌉ | 1.19e-6 |
| **hierarchical** (chunk L = rP tokens; P lanes each sequential over r strided tokens; tree over lanes; pairwise over chunks) | r − 1 + log2 P + ⌈log2⌈N/L⌉⌉ | **1.85e-6** (r = 16, P = 256) |

**Attainment. PROVED and VERIFIED.** Take `a_0 = 1`, and for every merge on the path of leaf 0 make the merged sub-sum exactly `2^-24` (one leaf;
the rest are 0, as masked tokens are). Every such addition `1 + 2^-24` is a tie lost to even, so the error is exactly `D·2^-24` and the ratio is
`1/(1+D·u32)²·(1−D·u32)…`, i.e. → 1. The summands are realizable as engine products (`1·1`, `2^-12·2^-12`, `0`).

**VERIFIED** (`a3_q2_reductions.py`, seed 7, 21 s; N ∈ {1024, 32768, 524288, 524251 (non-divisible)}). Error / Σ|a| in units of u32 at
N = 524288. The worst ratio for each family over all schedules and N: tie 0.999999, pos_uniform 0.14, pos_const 0.25, pos_random 0.087,
signed 0.011, bias 0.074.

| schedule | bound | tie | pos_uniform (v̄, x ~ U[1,2)) | pos_const (worst of 64 constants) | pos_random | signed | bias (b̄) |
|---|---|---|---|---|---|---|---|
| recursive | 541200 | 5.08e5 (0.939) | 530 | **1.22e5 (7.3e-3 rel.)** | 1020 | 1.1 | 330 |
| blk64 rec-rec | 8259 | 8250 | 20 | 1880 | 37 | 0.04 | 33 |
| blk256 rec-rec | 2303 | 2300 | 28 | 488 | 7.8 | 0.03 | 16 |
| blk1024 rec-rec | 1535 | 1530 | 6.0 | 354 | 5.3 | 0.04 | 12 |
| blk64, pairwise outside | 77 | 76 | 1.3 | 16 | 2.0 | 0.01 | 1.3 |
| blk256, pairwise outside | 267 | 266 | 1.6 | 59 | 1.5 | 0.02 | 1.0 |
| blk256, binary64 outside | 257 | 255 | 1.1 | 59 | 1.1 | 0.02 | 0.6 |
| blk1024, binary64 outside | 1025 | 1020 | 0.27 | 252 | 0.44 | 0.03 | 0.9 |
| pairwise | 20 | 19 | 1.2 | 0 (exact) | 1.1 | 0.005 | 0.7 |
| hier 2048,128 | 31 | 30 | 0.5 | 3.8 | 0.8 | 0.006 | 0.9 |
| hier 4096,256 | 31 | 30 | 1.1 | 4.2 | 0.9 | 0.007 | 0.8 |

**Recommendation.** Within a CTA, use a chunk of L = 2048–4096 tokens. Each of P = 128–256 lanes sums r = 16 strided tokens sequentially, the
lanes are combined by a shared-memory/shuffle tree, and the ⌈N/L⌉ chunk partials are combined deterministically, either pairwise (fp32) or in
binary64. This gives

`|w̄̂_k − w̄_k| ≤ γ_{r−1+⌈log2 P⌉+⌈log2⌈N/L⌉⌉+1} Σ_n|v̄_n x_{n−k}|` (`= γ_31 ≈ 1.85e-6` for N = 2^19, `γ_26 ≈ 1.55e-6` for N = 2^14).

The workspace is `⌈N/L⌉·K·D` floats (128 partials × K = 4 → 2 KiB per channel). If a single "block size" is wanted: b ≤ 256 sequential with a
pairwise or binary64 outer level (`γ_{b+⌈log2 m⌉}` ≤ 1.6e-5). Never use recursive-recursive with b = √N (9e-5 worst case, 2.9e-5 measured on
constants), and never plain recursive or fp32 atomics across chunks. Bounds at N = 16·T, products rounded:

| T (batch 16) | recursive | rec-rec b = √N | blk256 + pairwise | blk1024 + fp64 | pairwise | hier 4096,256 |
|---|---|---|---|---|---|---|
| 1024 | 9.8e-4 | 1.5e-5 | 1.56e-5 | 6.1e-5 | 8.9e-7 | 1.55e-6 |
| 2048 | 2.0e-3 | 2.3e-5 | 1.57e-5 | 6.1e-5 | 9.5e-7 | 1.61e-6 |
| 4096 | 3.9e-3 | 3.1e-5 | 1.57e-5 | 6.1e-5 | 1.0e-6 | 1.67e-6 |
| 8192 | 7.9e-3 | 4.6e-5 | 1.58e-5 | 6.1e-5 | 1.1e-6 | 1.73e-6 |
| 16384 | 1.6e-2 | 6.1e-5 | 1.59e-5 | 6.1e-5 | 1.1e-6 | 1.79e-6 |
| 32768 | 3.2e-2 | 9.2e-5 | 1.59e-5 | 6.1e-5 | 1.2e-6 | 1.85e-6 |

All schedules cost the same N − 1 additions. `b̄ias = Σ v̄_n`: same theorem with `ρ = 0` (measured in the 'bias' column). Reproducibility:
fp32 atomics reorder nondeterministically, so the result is not bitwise reproducible, and the bound is that of recursive summation over the
partials. binary64 atomics of fp32 chunk partials give `γ64_m + u32` and are bitwise reproducible except when the binary64 sum lies within about
`m·2^-53` (relative) of a binary32 rounding boundary.

**Dynamic filter `W̄_f = Σ_n w̄_n x̃_n^T`** (`w̄_{n,k,c} = v̄_{n,c} x̃_{n−k,c}`, a GEMM with reduction length N). **PROVED:**
`|Ŵ̄ − W̄| ≤ [(1+u32)(1+v8)(1+γ_eff) − 1]·|w̄|^T|x̃|`. Here `(1+u32)` is the per-token product, `(1+v8)` the rounding of `w̄_n` to (1,8,7) for
the engine, and `γ_eff = γ_{N−1}` for one shot in any order, `γ_{L−1+⌈log2 m⌉}` for split-K L with pairwise partials. VERIFIED
(`a3_q2b_dynamic_filter_gemm.py`, seed 11, T = 32768, batch 16, K = 4, D = 4; 0.7 s):

| family | engine one-shot (bound 608587 u32) | engine split-K 4096 + pairwise (69401 u32) | engine split-K + fp64 | binary32 split-K + pairwise (4105 u32) |
|---|---|---|---|---|
| pos_uniform | 101 u32 (ratio 2e-4) | 96 u32 | 96 u32 | 3.3 u32 |
| signed | 197 u32 | 197 u32 | 197 u32 | 0.1 u32 |
| tie operands (`w̄ = 1+2^-8 → 1`) | 65281 u32 = v8 | **ratio 0.94** | 0.94 | 0 |

The (1,8,7) rounding of `w̄_t` dominates: `v8 = 65280·u32` componentwise in the worst case. On random data the rounding errors average out to
about 100–200·u32. If better than u8 is needed in the worst case, use a 2-term split `w̄ = hi + lo` (2 GEMMs; operand term `u8²/2`,
PREC-A1 Lemma 2) or binary32 CUDA-core accumulation. OpenBLAS's internal order is not sequential, so the measured one-shot error is small. A
tensor-core kernel that accumulates N/κ k-tiles sequentially in one fp32 accumulator has `γ ≈ N/κ` and must use split-K.

## A3.3 Recompute-in-backward (Q3)

**Proposition A3-3. PROVED; VERIFIED** (`a3_q3q4_recompute_tree.py`, seed 3, T = 4096, D = 32).
(a) **Bitwise identity.** The recomputed `v_t` equals the stored forward `v_t` bit for bit if and only if the two programs apply the same sequence
of IEEE operations to the same bit patterns. In detail:
 1. the same operand bits: the window `x̃_{t−K+1..t}` the forward consumed (in particular the boundary rows of the conv state; see (e)), the same
    `w̃` or the same dynamic `w_t` bits (see (f)), and the same `b`;
 2. the same tap order and association, including where the bias is added;
 3. the same FMA-contraction decisions. This is automatically satisfied on the (1,8,7) engine by Lemma P; with binary32 operands it is not
    (40–45 % of outputs differ);
 4. the same rounding mode and the same subnormal handling. A forward kernel compiled with flush-to-zero and a backward without it differ
    whenever a partial sum is subnormal;
 5. masked taps handled the same way. "Skip" and "multiply by 0" differ only in the sign of a zero result and in NaN propagation (`0·Inf`).

IEEE operations are deterministic functions of their operands, so 1–5 suffice. Necessity: (c) and (e) exhibit differences when 2 or 1 fails.
VERIFIED bitwise for (1,8,7) and binary32 operands, K = 3, 4, 5.
(b) **Recompute vs storing `v`.** Storing `rn(v̂)` for the backward mismatches by up to `v8|v̂|`; the recompute under (a) mismatches by 0.
Recompute is cheaper in memory and also more accurate.
(c) **Different order.** `|v^F − v^B| ≤ Σ_i(γ_{d_i^F}+γ_{d_i^B})|a_i| ≤ 2γ_K(|b|+Σ_k|π_k|)` (Lemma D). This is attained for K = 3: with b = 1 and
π = 2^-24, oldest-first with bias first loses three ties (−3·2^-24), while bias last rounds `1 + 3·2^-24` to `1 + 2^-22` (+2^-24). The difference
is 4·2^-24 against a bound of 4·u32, ratio 0.9999996. For K = 4, 5 the same construction gives 0.80 and 0.67. Random data: 10–19 % of outputs
differ, ratio ≤ 0.55.
(d) **Effect on the gradient** (exact arithmetic after the mismatch): `|Δv̄| ≤ ½|ȳ g||Δv|` and `|Δz̄| ≤ L1|ȳ||SiLU'(z)||Δv|`, i.e.
O(K·u32)·Σ|terms|. That is ≈ 2^15/K times below the forward's own operand error 2v8: harmless numerically, but it breaks bitwise determinism tests.
(e) **Cache-precision mismatch.** If the boundary state (K−1 rows) is cached in (1,8,7) while the live path consumed binary32 `x`:
`|Δv_t| ≤ v8·Σ_{k: t−k cached}|w_k x_{t−k}| + 2γ_{K+1}(1+v8)(|b| + Σ_k|w_k x_{t−k}|)`. This affects the first K−1 tokens after the boundary.
Measured ratio ≤ 0.89; the mismatch reaches 0.88·u8 of the cached taps' Σ|w x|. **Condition:** cache exactly the bits the kernel consumed.
(f) **Dynamic filter.** `w_t = W_f x_t + b_f` recomputed with another reduction order (different GEMM tile or split-K heuristic, e.g. because the
tree batches a different number of rows than the flat path) changes 81 % of entries. The difference satisfies
`|Δw| ≤ (γ_{d^F}+γ_{d^B})(|W_f||x_t|+|b_f|)` (measured ratio 0.013 for sequential vs pairwise, D = 256). Condition for bitwise recompute: use the
same kernel configuration with a reduction order independent of M, or store `w_t` (K·D floats per token).

## A3.4 Tree / branch evaluation (Q4)

**Proposition A3-4. PROVED; VERIFIED** (`a3_q3q4_recompute_tree.py`, seed 3). Radix trees with edges *shorter than K−1*, so that windows
reach back across several levels: K = 3 (116 tokens, 18 leaves), K = 4 (186 tokens, 24 leaves), K = 5 (373 tokens, 48 leaves; edges of lengths
1–3 and 1–2 over four levels). D = 16; families `random` ((1,8,7) data) and `tie` (`w_0 v̄ = 1`, all other products `2^-24`).
(a) **Forward.** Token `t` reads the window `(x_{anc_{K−1}(t)}, …, x_t)` along its predecessor chain. On every root-to-leaf path through `t`, the
K−1 tokens before `t` are exactly these ancestors. The same tap order therefore applies the same operations to the same bits, and the outputs
are bitwise identical. The conditions are those of A3-3(a), plus segment comparisons along the chain and a dynamic-filter GEMM whose per-row
result does not depend on how many rows are batched. VERIFIED: every token on every path is bitwise equal (assert).
(b) **Prefix cotangents.** `x̄_s = Σ_{(t,k): anc_k(t)=s} w_k v̄_t` has `n_s ≤ 1 + Σ_{k=1}^{K−1} N_k(s)` summands, where `N_k(s)` is the number of
tree positions at distance k below `s`. For a prefix with B branches, `n_s ≤ 1 + B(K−1)` (maximum at the last prefix token). Each summand
`fl(w̃_k v̄_t)` is the same binary32 number in every schedule. Three schedules were compared: T1 (scatter-add in token order), T2 (gather per
position), and F (flattened: a K-term correlation per path with `v̄` masked to the tokens that path owns, then path partials summed in leaf
order). All three sum the **same multiset**, which the script asserts, so
`|x̄^A_s − x̄^B_s| ≤ Σ_i(γ_{d_i^A}+γ_{d_i^B})|π_i| ≤ 2γ_{n_s−1}Σ_i|π_i|` (Lemma D, with depths tracked exactly by an instrumented accumulator).

| K (n_s max) | random: entries differing (of n·D) | random worst ratio (depth / 2γ bound) | tie: entries differing | tie worst ratio (depth / 2γ) |
|---|---|---|---|---|
| 3 (13) | 0 of 1856 | 0 / 0 | 208 | 0.571 / 0.500 |
| 4 (30) | 2 of 2976 | 0.036 / 0.018 | 384 | 0.500 / 0.414 |
| 5 (56) | ≤ 29 of 5968 | 0.207 / 0.103 | 768 | 0.636 / 0.519 |

Bitwise agreement on random data is Lemma X at work. Exact agreement holds whenever both implementations use the same summation tree for each
`s`, e.g. branch boundary cotangents (K−1 rows per branch) are accumulated into the prefix buffer in the same leaf order. fp32 atomics break this.
The same argument covers every additive fan-in of prefix cotangents from later layers.

---------------------------------------------------------------------------------------------------------------------------

# Part D2: top-K teacher and residual tail mass

**Model.** Teacher logits `y` (binary32 data), `L = log Z_q`, `q_i = e^{y_i−L}`, `ε = Σ_{j∉I} q_j = 1 − Σ_I q_i`. Student `x`, `p`,
`p_tail = Σ_{j∉I} p_j`. Softcap τ = 30, M ∈ {32768, 131072}, K ∈ {32, 64, 128}. The oracle runs a binary32 pipeline:
`m = max y`, `t_j = exp32(fl(y_j − m))`, `Ẑ = pairwise32(t)`, `L̂ = fl(m + log32 Ẑ)`, `λ := L̂ − L`.
Tail statistics: `Ẑ_t = pairwise32(t·[j∉I])`, `LẐT = fl(m + log32 Ẑ_t)`, `log ε̂_or = fl(log32 Ẑ_t − log32 Ẑ)`.
The student does the same for `x`.

## D2.1 Subtraction form (Q5)

**Theorem D2-S. PROVED.** Let `q̂_i = q_i(1+ρ_i)`, `|ρ_i| ≤ ρ` for i ∈ I, `Ŝ` any binary32 summation of `q̂_I` of depth ≤ K−1, and
`ε̂ = fl(1 − Ŝ)`. Then
`|ε̂ − ε| ≤ (1−ε)·[(1+ρ)(1+γ_{K−1}) − 1]` (+ `u32|ε̂|` if `Ŝ < ½`), and hence `|ε̂/ε − 1| ≤ ((1−ε)/ε)·[ρ + γ_{K−1}(1+ρ)]`.
**Lower bound:** `(1−ε)/ε` is the exact relative condition number of `q_I ↦ 1 − Σq_i` under componentwise relative perturbations, and it is
attained by `ρ_i ≡ ρ`. No reordering or compensated summation of the K terms can repair it once `q̂_I` carry relative errors.
For `q̂_i = exp32(fl(ỹ_i − L̂))` (with `ỹ = rn(y)` if the logits are sent in (1,8,7)):
`ρ ≤ max_i e^{Δ_i}(1+u_e) − 1`, `Δ_i = [ỹ=rn(y)]·v8|y_i| + |λ| + u32|ỹ_i − L̂|`, and
`|λ| ≤ −log(1−θ_M) + u_l|log Ẑ| + u32|L̂|/(1−u32)`, `θ_M = (1+ρ_t)(1+γ_{⌈log2 M⌉}) − 1`, `ρ_t = e^{u32·max|y−m|}(1+u_e) − 1`.
*Proof.* `Ŝ = Σ q̂_i(1+θ_i)`, `|θ_i| ≤ γ_{K−1}`, so `|Ŝ − (1−ε)| ≤ [(1+ρ)(1+γ_{K−1})−1]Σq_i`. `1 − Ŝ` is exact by Sterbenz for `Ŝ ∈ [½, 2]`.
For the exponent: `fl(ỹ − L̂) − (y − L) = (ỹ − y) − λ + δ(ỹ − L̂)`, then `exp32` contributes `(1+α)`. For `λ`: the summands of `Ẑ` are positive
with relative error ≤ ρ_t each, `log32` adds `u_l|log Ẑ|` and the final addition `u32|L̂|`. Condition number:
`∂ε/∂q_i·q_i/ε = −q_i/ε`, so `Σ_i|q_i/ε| = (1−ε)/ε`. ∎

**VERIFIED** (`d2_tail_precision.py`, seed 2026, 96 logit instances: 2 M × 3 K × 4 ε × {close, far} student × 2 seeds; ε hit by bisection;
I is not a memory prefix). Bound ratios: S32 ≤ 0.136, S32x ≤ 0.127, S8 ≤ 0.228, Sq8 ≤ 0.229, λ ≤ 0.227. The λ bound is ≈ 4× pessimistic. The
realized error is dominated by the common factor `e^{−λ}` on every `q_i`: `(ε̂ − ε)/((1−ε)(1−e^{−λ}))` has median 1.09 over ε ≤ 1e-5.
Measured absolute error, which is roughly independent of ε:
**10–21·u32** (L̂ binary32), 3.3–8.8·u32 (L in binary64, "S32x"), 1.5–3.2·**u8** (y_I in (1,8,7)), 0.10–0.23·u8 (q_I sent in (1,8,7)).
Max relative error of ε̂:

| ε | S32 | S32x (L binary64) | S8 (y in (1,8,7)) | Sq8 (q in (1,8,7)) | **D (log Z_tail)** | **Dle (log ε)** | D8e (ε in (1,8,7)) | D8l (log ε in (1,8,7)) | p_tail subtract | **p_tail direct** |
|---|---|---|---|---|---|---|---|---|---|---|
| 1e-1 | 8.0e-6 | 4.5e-6 | 9.0e-2 | 5.4e-3 | 1.4e-6 | 3.1e-7 | 9.8e-4 | 5.7e-3 | 2.3e-6 | 1.4e-7 |
| 1e-3 | 8.8e-4 | 3.7e-4 | 8.0 | 0.89 | 5.4e-7 | 5.4e-7 | 5.5e-4 | 1.5e-3 | 3.1e-4 | 1.6e-7 |
| 1e-5 | 0.13 | 5.2e-2 | 1.3e3 | 63 | 1.3e-6 | 5.7e-7 | 1.4e-3 | 1.3e-2 | 4.2e-2 | 1.6e-7 |
| 1e-7 | **7.3** | 2.2 | 6.3e4 | 5.5e3 | 2.3e-7 | 2.3e-7 | 1.2e-3 | 6.9e-3 | **2.2** | 1.4e-7 |

**Counterexamples (subtraction form). FAILED, exact constructions** (asserted in `constructions()`):

| id | data | exact ε | computed ε̂ | consequence |
|---|---|---|---|---|
| C1 | K = 64, q_i = 2^-7(1+2^-8), sent in (1,8,7) (ties to even → 2^-7) | 0.498046875 | 0.5 | attains Theorem D2-S: ratio **0.99903** |
| C2 | K = 64, q_i = 2^-6(1−2^-9), sent in (1,8,7) | 2^-9 = 1.95e-3 | **0** | `ε̂ log(ε̂/p_tail) = 0·(−∞) = NaN` |
| C3 | binary32 logits: y_I = 0 (K = 64), M = 32768, tail logit c with ε = 2^-25 | 2.98e-8 | **0** (q̂_i = 2^-6 exactly) | KL NaN; with an identical student, the tail gradient factor `1 − ε̂/p̂_tail = 0/0 = NaN`. The direct form on the same data: relative error 5.3e-7 |

Sweep instances (K = 64, first seed, fp32 unless stated):

| M | student | ε | ε̂ S32 | rel. err | ε̂ S8 | ε̂ Sq8 | p_tail | p̂_tail subtract | KL log-ratio, subtract |
|---|---|---|---|---|---|---|---|---|---|
| 32768 | close | 1.0e-3 | 9.996e-4 | 3.7e-4 | **−1.95e-3** | 1.61e-3 | 9.9995e-4 | 9.9993e-4 | finite |
| 32768 | close | 1.0e-5 | 1.037e-5 | 3.7e-2 | −7.6e-4 | −1.8e-4 | 9.99e-6 | 1.0014e-5 | finite |
| 32768 | close | 1.0e-7 | 4.17e-7 | **3.17** | −5.5e-4 | −3.4e-4 | 1.0011e-7 | **−1.19e-7** | **NaN** |
| 131072 | far | 1.0e-7 | **0** | 1.00 | −3.0e-3 | −1.4e-4 | 2.54e-7 | 3.58e-7 | **NaN** |
| 131072 | close | 1.0e-3 | 1.0002e-3 | 1.7e-4 | **−1.5e-4** | 1.53e-3 | 9.974e-4 | 9.975e-4 | finite |

Over the sweep, the log-ratio KL with subtracted tails is non-finite in **18 of 24** cases at ε = 1e-7 (8/12 close, 10/12 far).

## D2.2 Direct accumulation, and sending log Z_tail or log ε (Q5, the fix)

**Theorem D2-D. PROVED.**
(i) `Ẑ_t = Z_t(1+θ_T)`, `|θ_T| ≤ (1+ρ_t)(1+γ_B) − 1`, where B is the depth of the tail summation (⌈log2 M⌉ pairwise). All summands are
positive, so no ε appears. Tail terms satisfy `e^{y_j−m} ≥ e^{−2τ} ≫ 2^-126` for τ ≤ 43, so `u_e` applies.
(ii) **Fix A: the oracle sends `LZT = log Z_tail` (binary32); the student forms `log ε̂ = fl(LẐT − L̂)`.**
`|log ε̂ − log ε| ≤ λ_T + λ + u32|log ε̂|/(1−u32)`, with `λ_T ≤ −log(1−θ_T) + u_l|log Ẑ_t| + u32|LẐT|/(1−u32)`. Then `ε̂ = exp32(log ε̂)` has
`|ε̂/ε − 1| ≤ e^{Δ}(1+u_e) − 1`.
(iii) **Fix B: the oracle sends `log ε̂ = fl(log32 Ẑ_t − log32 Ẑ)`.**
`|Δ| ≤ −log(1−θ_T) − log(1−θ_M) + u_l(|log Ẑ_t| + |log Ẑ|) + u32|log ε̂|/(1−u32)`.
(iv) Student `p̂_tail = fl(Ẑ^p_t/Ẑ^p)` with direct masked accumulation: `|p̂_tail/p_tail − 1| ≤ (1+θ^p_T)(1+u32)/(1−θ^p_M) − 1`.
(v) (1,8,7) transport: sending ε itself gives `(1+b_D)(1+v8) − 1 ≈ v8`. Sending **log ε** gives `e^{Δ+v8|log ε|}(1+u_e) − 1 ≈ v8|log ε|`, which is
16× worse at ε = 1e-7. If (1,8,7) is used for transport, send ε (a scalar in (1,8,7) has exponent range 2^-133); otherwise send log ε in binary32.
*Proof.* (i): each `t_j = e^{y_j−m}e^{δ_j(y_j−m)}(1+α_j)`; positive summands; Lemma D. (ii)/(iii): propagate the absolute errors of
`log32` (`u_l|·|`) and of the additions (`u32|·|`); `|log(1+θ)| ≤ −log(1−|θ|)`. (iv) is a quotient of two positive sums. (v) is a single `rn`. ∎
VERIFIED on the same 96 instances. Bound values: ε ≤ 239·u32 = 1.4e-5 (A), ≤ 222·u32 (B), p_tail ≤ 106·u32. Measured relative error
≤ 1.4e-6 at **every** ε ∈ {1e-1, 1e-3, 1e-5, 1e-7}; worst ratio 0.157 (A). (1,8,7) transport: D8e ≤ 1.4e-3, D8l ≤ 1.3e-2.

## D2.3 Effect on the (K+1)-bucket KL(q‖p) value and gradient (Q5)

Value forms: **LR** = `Σ_I q̂_i(lq_i − lp_i) + ε̂(log ε̂ − log p̂_tail)`, with `lq = fl(y−L̂)` and `lp = fl(fl(x−m_x) − log Ẑ_p)`.
**NN** = non-negative shared-shift form `Σ_b q̂_b φ(ℓ̂_b)`, with `φ(ℓ) = e^ℓ−1−ℓ`, `ℓ̂_i = fl(fl(x_i−y_i) − ŝ)`,
`ℓ̂_t = fl(fl(LẐT^p − LẐT^q) − ŝ)` and the **same** `ŝ = fl(L̂_p − L̂_q)` in every bucket. The tail bucket then has the same structure as the
others, which is a reason to prefer sending `log Z_tail` over `log ε`. `φ` is evaluated in binary32 by Horner for |ℓ| < ½ and as `expm1 − ℓ`
otherwise; its max error is 5.07·u32 (asserted ≤ 16·u32 on 1.1e6 points).

**Theorem D2-KL (NN form). PROVED.** Write `ℓ̂_b = ℓ_b + c + e_b` with c the common-shift error and `e_b` bucket-specific. The pilot identity of
THM-D1 §6(b), applied to the (K+1)-bucket laws (`Σ q_b = Σ p_b = 1`), gives `Σ_b q_b φ(ℓ_b + c) = KL + φ(c)`. Hence
`|K̂L − KL| ≤ ½c²e^{|c|} + Σ_b q_b|e_b|(e^{|ℓ_b|+|c|+|e_b|} − 1) + Σ_b ρ_b q_b φ(ℓ̂_b)/(1−u_φ) + [(1+u_φ)(1+u32)(1+γ_K)/((1−u_φ)(1−u32)) − 1]·Σ_b n̂_b`,
with `|c| ≤ λ_p + λ_q + u32|ŝ|/(1−u32)`, `|e_i| ≤ u32(|x_i−y_i| + |ℓ̂_i|)/(1−u32)`, and `|e_t| ≤ λ^p_T + λ^q_T + u32(|LẐT^p−LẐT^q| + |ℓ̂_t|)/(1−u32)`.
The leading term is `max|e|·Σ_b q_b|ℓ_b| ≲ max|e|·√(2KL)`. The common shift enters only at second order, `φ(c) ≈ c²/2`. VERIFIED: ratio ≤ 0.092;
the bound itself is ≤ 4.0e-5 relative.

Measured (max over M, K, 2 seeds; KL ≈ 1.4e-4 for the close student, ≈ 0.2 for the far one):

| ε | student | KL rel. LR, subtract | LR, direct | **NN, direct** | grad ℓ1 rel. S / D / NN / **NN + projection** | tail-grad ℓ1 rel. S / D / NN |
|---|---|---|---|---|---|---|
| 1e-1 | close | 3.0e-3 | 6.8e-3 | **2.1e-6** | 1.5e-4 / 8.3e-5 / 8.8e-5 / **1.5e-5** | 0.39 / 3.3e-2 / 5.5e-2 |
| 1e-1 | far | 3.3e-6 | 3.8e-6 | 8.6e-7 | 2.5e-6 / 1.2e-6 / 1.6e-6 / — | 5.6e-6 / 5.5e-7 / 6.6e-7 |
| 1e-3 | close | 3.9e-3 | 6.0e-3 | **7.5e-7** | 1.4e-4 / 5.3e-5 / 9.1e-5 / **6.8e-7** | **9.9** / 8.2e-3 / 2.0e-2 |
| 1e-3 | far | 7.7e-6 | 6.7e-6 | 1.1e-6 | 3.7e-6 / 1.7e-6 / 3.5e-6 / — | 4.5e-4 / 3.4e-7 / 7.1e-7 |
| 1e-5 | close | 2.7e-3 | 8.3e-3 | **1.4e-6** | 1.7e-4 / 8.0e-5 / 1.1e-4 / **1.0e-6** | **2.1e2** / 2.1e-3 / 1.6e-3 |
| 1e-5 | far | 7.1e-6 | 6.1e-6 | 1.1e-6 | 4.4e-6 / 1.9e-6 / 2.7e-6 / — | 5.8e-2 / 6.3e-7 / 7.5e-7 |
| 1e-7 | close | **NaN (8/12)** | 5.2e-3 | **6.3e-7** | NaN / 4.8e-5 / 7.5e-5 / **6.8e-7** | NaN / 3.2e-4 / 6.4e-4 |
| 1e-7 | far | **NaN (10/12)** | 4.9e-6 | 8.8e-7 | 7.8e-6 / 1.4e-6 / 3.1e-6 / — | 17 / 5.5e-7 / 8.0e-7 |

(The "NN + projection" column is the maximum over both students. The far-student values are ≤ the close ones.)

Reading the table:
1. With subtraction tails the coarse bucket is noise once ε ≲ 1e3·u32. The KL value and the tail gradient become NaN at ε = 1e-7, and the
   tail-gradient error is 9.9× / 210× at ε = 1e-3 / 1e-5.
2. Direct tails remove all ε-dependence.
3. The log-ratio form still has an absolute error `O(u32·(τ + log M))` whatever KL is, so its relative error is `≈ 1e-6/KL`. This is the D1 §6(a)
   phenomenon. The NN shared-shift form removes it.
4. The gradient error is dominated, in every form, by the common shift: `ĝ − g ≈ c·p` (ℓ1 ≈ |c| ≈ 1e-6–5e-6).

**Projection fix. PROVED to first order; VERIFIED.** The exact gradient satisfies `Σ_j g_j = Σp − Σq̂ = 0`. With
`ĝ = g + c·p + E`, `μ := Σ_j ĝ_j = c + ΣE` can be computed from K+2 scalars: `μ = Σ_I ĝ_i + f̂_t·p̂_t`, `f̂_t = −expm1(−ℓ̂_t)`. Then
`ĝ − μp̂ = g + c(p − p̂) + E − (ΣE)p̂ + O(K u32|μ|)p̂`, so the c-term shrinks by the factor `‖p − p̂‖_1 ≈ ρ_p`. Measured ℓ1 relative error:
8.8e-5 → 1.5e-5 (ε = 0.1, close) and ≤ 1.04e-6 for ε ≤ 1e-3. The update fuses into the gradient write (`ĝ_j = p̂_j(f̂ − μ)` on the tail), so no
extra pass is needed.

The tail gradient alone, `p_j(1 − ε/p_tail)`, is inherently ill-conditioned when `p_tail ≈ ε`: it equals `−p_j expm1(−ℓ_t)`, and `ℓ_t` is known
only to `|e_t + c| ≈ 1e-6`. The 1e-2–5e-2 relative tail-gradient error at ε = 0.1 with the close student (`|ℓ_t| ≈ 1e-4`) is that conditioning,
not an algorithmic loss. In absolute terms it is ≤ 1.5e-5 of ‖g‖_1.

## D2.4 The coarse term `ε log(ε/p_tail)` and its non-negative form (Q6)

**Theorem D2-T. PROVED.** Let `ε̂ = ε(1+a)` and `p̂_t = p_t(1+b)`, and let the logs carry absolute errors `Δ_ε, Δ_p`. Put `r = log(ε/p_t)` and
`ℓ = −r`.
(LR) `T̂ = fl(ε̂·fl(log ε̂ − log p̂_t))`: `|T̂ − T| ≤ |a|ε(|r| + Δ_r) + εΔ_r + u|T̂|/(1−u)`, where `Δ_r = Δ_ε + Δ_p + u|r̂|/(1−u)`.
(NN) `N = εφ(ℓ) = ε log(ε/p_t) − ε + p_t ≥ 0`, `N̂ = fl(ε̂·φ̂(ℓ̂))`:
`|N̂ − N| ≤ |a|εφ(ℓ̂)/(1−u_φ) + εΔ_ℓ(e^{|ℓ|+Δ_ℓ} − 1) + ε(1+|a|)φ(ℓ̂)u_φ/(1−u_φ) + u|N̂|/(1−u)`.
*Proof.* Expand the products. For NN use the mean value theorem with `φ'(ξ) = e^ξ − 1`. ∎
Interpretation: the absolute error is `ε(Δ_ε+Δ_p)` for LR and `ε·Δ_ℓ·|ℓ|` for NN. Both have relative error `∝ 1/|ℓ|` as `p_t → ε`, which is
inherent: `ℓ` is known only to `Δ_ℓ`. Only NN keeps the *KL sum* free of cancellation, since every bucket term is ≥ 0.
In binary32 with direct tails, D2-D gives `Δ ≈ 1e-6`. (1,8,7) transport of ε and p_tail (`a, b ≤ v8`) gives `Δ ≈ 2v8`. With (1,8,7) arithmetic
for log/sub/mul, `u → (1+u)(1+v8)−1` and `u_l → (1+u_l)(1+v8)−1`.
VERIFIED (`d2_tail_precision.py`, both forms, binary32 and both (1,8,7) variants). Worst ratios: LR binary32 0.091, NN binary32 0.092,
LR (1,8,7)-transport fp32/bf16-arith 0.51/0.52, NN 0.45/0.26.
Effect of (1,8,7) transport of (ε, p_tail) on the **total KL**, max relative error:

| ε | close: LR fp32 / bf16-arith | close: **NN** fp32 / bf16-arith | far: LR | far: NN |
|---|---|---|---|---|
| 1e-1 | **2.8 / 8.7** | 1.6e-2 / 8.6e-2 | 9.7e-4 / 4.2e-3 | 1.3e-3 / 4.9e-3 |
| 1e-3 | 3.0e-2 / 2.7e-2 | 1.7e-4 / 4.8e-5 | 1.2e-5 / 1.5e-4 | 3.4e-5 / 2.4e-4 |
| 1e-5 | 1.9e-4 / 5.3e-4 | 8.5e-7 / 1.4e-6 | 1.4e-7 / 2.4e-6 | 3.2e-7 / 4.0e-6 |
| 1e-7 | 3.3e-6 / 3.5e-6 | 9.3e-9 / 8.4e-9 | 3.4e-9 / 2.8e-8 | 4.9e-9 / 6.3e-8 |

## D2.5 Precision recommendations for the D2 protocol

1. Oracle → student per row: `I` and `y_I` (or `log q_i = y_i − L`) **in binary32**, plus `L = log Z_q` and **`log Z_tail` computed by direct
   masked accumulation** (or `log ε`), in binary32. That is K + 2 binary32 scalars beyond the indices. Never `ε = 1 − Σ q_I`; never `y_I` in
   (1,8,7); never `log ε` in (1,8,7).
2. Student: accumulate `Z^p_tail` directly in the streaming pass, as one extra masked accumulator (the (K+1)-bucket monoid statistic). Never use
   `p_tail = 1 − Σ_I p_i`.
3. Value: non-negative shared-shift form `Σ_b q_b φ(ℓ_b)`, in binary32, with relative error ~1e-6 down to KL ≈ 1e-4 and the bound of D2-KL.
4. Gradient: `q_i expm1(ℓ_i)` on I, `−p_j expm1(−ℓ_t)` on the tail, then the K+2-scalar projection `ĝ ← ĝ − μp̂`.
5. `L` in binary64 is unnecessary once 1–4 are used: the common error enters the value at second order and is projected out of the gradient.

---------------------------------------------------------------------------------------------------------------------------

## 5. Script index (all in `/workspace/claude-work/scratch/coord1/prec-w2/`, run with `OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1`)

| script | covers | runtime | output |
|---|---|---|---|
| `common.py` | constants (`u_e`, `u_l`, L1), binary32 SiLU / σ / SiLU', bounds θ, F_d | — | — |
| `a3_q1_forward_adjoint.py` | A3.1: F-arith, F-total, G, V̄, B (engine / fp32), end to end, κ sweep, underflow | 0.5 s | `a3_q1_results.json` |
| `a3_q2_reductions.py` | A3.2: 13 schedules × 6 families × N ∈ {1024, 32768, 524288, 524251} | 21 s | `a3_q2_results.json` |
| `a3_q2b_dynamic_filter_gemm.py` | A3.2: `W̄_f` on the engine, split-K, binary64 partials, binary32 path | 0.7 s | `a3_q2b_results.json` |
| `a3_q3q4_recompute_tree.py` | A3.3 (a)–(f), A3.4 (a)–(b), with exact FMA emulation | 0.6 s | `a3_q3q4_results.json` |
| `check_fma32.py` | validates the FMA emulation against rational arithmetic (30000 cases, 0 mismatches) | 0.6 s | stdout |
| `a3_exactness_lemma.py` | Lemma X | 0.2 s | stdout |
| `d2_tail_precision.py` | D2: constructions C1–C3, 96-instance sweep, every D2 bound asserted | 6 s | `d2_results.json`, `d2_summary.txt` |
| `a3_prod_wbar.py` | §P.1: production-shape `w̄` reduction (6 schedules, H ∈ {2048…6656}, T ∈ {1024…32768}, B ∈ {1, 16}), bound / workspace / CTA table | 28 s | `a3_prod_wbar_results.json` |
| `d2_prod.py` | §P.2: production-shape D2 (M ∈ {131072, 202048, 262144}, K ∈ {32, 64, 128}), a-priori and exact-oracle bounds | 22 s | `d2_prod_results.json` |
| `d2_direct_bound_search.py` | §P.2: counterexample to the coordinator-suite direct bound; corrected bound | 4 s | stdout |

Every script ends without error only if every asserted bound holds. A failure raises `AssertionError`.
