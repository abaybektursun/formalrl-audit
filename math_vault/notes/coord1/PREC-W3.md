# PREC-W3: floating-point analysis for D8 (stable top-K distillation head) and A9 (fused conv + chunk scan)

Agent `prec-w3`, coord1 wave 3. Scripts, raw JSON and text tables are in `/workspace/claude-work/scratch/coord1/prec-w3/`
(index in §5).

Labels:
- **PROVED**: a proof is given here.
- **VERIFIED**: checked numerically; the precision, inputs, script and seed are stated.
- **FIRST ORDER**: an expansion that is not a rigorous bound.

Every rigorous bound below is asserted in a script. "Ratio" means measured error / bound, maximised over all instances.

## Notation and measured constants

- `u32 = 2^-24`, `u8 = 2^-8`, `v8 = u8/(1+u8)` (the sharp relative error of `rn_1_8_7`), `γ_k = k·u32/(1−k·u32)`.
- numpy binary32 elementary-function errors, measured exhaustively on selected binades and on 2·10^7 random inputs (`consts32.py`, seed 7):

  | function | max measured | constant used |
  |---|---|---|
  | `exp` | 3.45 u32 | `u_e = 4u32` |
  | `expm1` | 3.41 u32 | `u_em1 = 4u32` |
  | `log1p` | 3.40 u32 | `u_lp = 4u32` |
  | `log` | 4.58 u32 | `u_l = 6u32` |
  | `φ(t) = expm1(t) − t` (degree-10 Horner for `|t| < ½`, `expm1 − t` otherwise) | 5.10 u32 | `u_φ = 6u32` |
  | softcap `τ tanh(u/τ)` (D7 `_cap`, relative) | 5.88 u32 | `u_cap = 8u32` |

  The softcap's absolute error reaches 2.97·τ·u32 = 5.3e-6 at `τ = 30`.
- Engine model, identical to `impl/d7_fused_head_kernels.py`:
  - pre-cap logits `u = Σ_{BH=128 tiles} fl32(rn(h) rn(W)^T) + rn(b)`, binary32 accumulation; `z = cap32(u)`;
  - streamed online LSE over sub-tiles of 256 vocabulary columns, with the D7 excess-mass state `(m, s' = s − 1)` plus a
    **directly accumulated masked tail sum** `s_T`;
  - merges exactly as D7 `_merge` (mode "plain"), or with the per-row merge state carried in binary64 (mode "merge64").

---------------------------------------------------------------------------------------------------------------------------

## 0. Verdicts

| # | Item | Verdict | Worst ratio | Consequence |
|---|---|---|---|---|
| D8.1 | Lemma S: streamed positive sums (online LSE, rescales, merges) | **PROVED** | 0.13 (instance bound) | Plain D7 merges are accurate on average but **swamp small tile sums** once the head tile is found: measured error up to **112 u32** in `S` at M = 262144. A binary64 per-row merge state removes this (≤ 1.2 u32) at no cost. |
| D8.2 | Theorem D8-V: NN bucket-KL error bound | **PROVED** | 0.039 (form C, plain), 0.35 (any form, any mode) | `rel ≤ ω + E·‖P−Q‖₁/D + O((C+E)²)/D`. This is uniform in ε. It grows as `E·√(2/D)` when q → p. |
| D8.3 | Brief's claim "relative error O(u32) uniformly in ε" | **TRUE for ε; FALSE as q → p** (conditioning, not an algorithmic loss) | — | Measured (form C): ≤ 2.5e-7 for D ≥ 0.1, 8.5e-6 for D ≥ 1e-5, 1.5e-4 for D ≥ 1e-7, 5.2e-3 for D ≥ 1e-9. At every KL level this is 3–30× below the error coming from the student logits themselves. |
| D8.4 | Log-ratio form (Theorem D8-LR) | **PROVED** bound; absolute floor `|η| + C + E ≈ 1e-6` | 0.33 | Relative error 1.5e-3 at D ~ 1e-2, 0.13 at D ~ 1e-4, 15 at D ~ 1e-6. |
| D8.5 | Tail-by-subtraction forms | **FAILS** | — | Non-finite KL at ε = 1e-7 in 29/64 (teacher subtracted), 43/64 (student) and 53/64 (both) cases. With binary32 oracle scalars, `1 − Σ_I q_i` is off by `|η|` ≤ 1.9e-6 even in exact arithmetic. |
| D8.6 | Theorem D8-G: gradient-coefficient relative accuracy | **PROVED** | 0.43 | `rel(f_c) ≤ (e^{Λ_c}−1)/|e^{ℓ_c}−1| + u_em1 ≈ Λ_c/|ℓ_c|`. The tail coefficient is limited by `E_T/|ℓ_T|` in every form; it is uniform in ε only with direct tails. The `−expm1` and `1 − ε/p_T` forms are equivalent there (2 digits). Head coefficients become relatively accurate (1.2e-4 to 2.5e-3 for D ≥ 1e-5) only with TwoSum heads **and** the K+2-scalar projection. |
| D8.7 | Theorem D8-P: effect of the logit error (value and gradient) | **PROVED** | — | Value `≤ (‖P−Q‖₁+|η|)Δ + (1+ε)Δ²`. Gradient per entry `≤ (e^{2Δ}−1)(p_j + q̂_j)`. |
| D8.8 | Test thresholds vs the binary64 oracle (value, `g`, `ū`, `h̄`, `W̄`, `b̄`) | **PROVED**, asserted at 4 production shapes | 0.35 (value), 0.32 (`g`, `ū`), 0.17 (`W̄`), 0.12 (`h̄`) | The oracle **must** consume the same `rn(h), rn(W), rn(b)`. Use the **measured** logit deviation: the a-priori GEMM bound is 4000× pessimistic. |
| A9.1 | Theorem A9-1: (1,8,7) storage of `u` as an input perturbation of the scan | **PROVED**, near-sharp | 0.997 | Effect on y: 1.6e-3 rel. L2, independent of the scan engine. This is the floor of every unfused design. |
| A9.2 | Proposition A9-S: with `bf16x1` and the shipped `bf16x2`, fused and unfused feed bit-identical x/B/C operands to the GEMMs | **PROVED** (inspection) + VERIFIED | `y − Dx` errors equal to 3 digits | Fusion helps only where `u` is used elementwise: the skip `D·x`, `D̄`, `⟨X̃̄, x⟩`, the `ā` decay terms and the K1 operand. |
| A9.3 | Theorem A9-3: (1,8,7) storage of `ū` before the conv backward | **PROVED**, attained (ratio 1.0000) | 1.000 | +1.3e-3 rel. L2 on `xBC̄`, `w̄`, `cb̄`. This is 3.7–5.0× the fused error with bf16x1 and up to 6.6× with bf16x2. |
| A9.4 | End to end, fused vs unfused | **VERIFIED** (4 shapes up to `Dc = 6144`, T ∈ {1000, 1024, 4096}) | — | bf16x1: y 1.6e-3 → 3.3e-4 (skip term only); `D̄` 1.5e-3 → 6e-7. Shipped bf16x2: the same picture. The new bf16x2f (3 GEMMs per product) **with fusion**: every output ≤ 1e-5. |

Things you did not ask for but should know:
1. **D7's online merge swamps.** Once the max tile is found, later tile sums are added to a much larger running `s'` and lose
   their low bits. The worst rows are confident K-token heads (ε ≈ 1e-5, `S ≈ 8`): 112 u32 relative error in `S` at M = 262144.
   The rigorous bound is `≈ (4R + 3n_t)·u32`, where `n_t` is the number of sub-tiles and R the number of rescales.
   Carrying the per-row `(s', s_T)` merge chain in binary64 (or TwoSum-compensated) costs O(n_t) scalar ops per row. It brings
   the error to ≤ 1.2 u32 and tightens every rigorous threshold below by up to 70×. Whether D7's own CE/entropy claims suffer at
   production M was **not checked**: there the swamping needs a few dominant tiles, which a confident one-hot row does not have.
2. **The KL evaluation is not the accuracy bottleneck; the student logits are.** The binary32 GEMM accumulation plus the binary32
   softcap give Δ ≤ 6.2e-6. This moves D by 3–30× more than the evaluation error of the NN form at every KL level (§1.6).
3. **An oracle with unrounded operands is useless for tests.** If the oracle consumes binary32 `h, W` instead of
   `rn(h), rn(W)`, the logits differ by up to 2.5e-2 (rms 5.8e-3), against 6e-6. Every threshold would scale by 4000×.
4. **A9: the skip term dominates y.** With `D = 1` and `Δ ∈ [1e-3, 1e-1]`, `‖Dx‖/‖y − Dx‖ ≈ 5.6`, so y is mostly the skip term.
   The end-to-end fused/unfused ratio for y therefore depends on D and on Δ. The scan part `y − Dx` is identical in both designs
   unless the engine splits x, B, C (bf16x2f).
5. **A9: the shipped bf16x2 assumes representable inputs.** It assumes x, B, C are (1,8,7)-representable (THM-A8 §7). Fed
   binary32 `u`, it silently rounds them at the input-input GEMMs, which leaves 1.5e-3 on the scan part. An A9 implementation
   that wants accuracy from fusion must split those operands too.

---------------------------------------------------------------------------------------------------------------------------

# Part D8: bucket KL(q‖p) inside the fused softcapped head

## 1.0 Model and forms (binary32 unless stated)

**Student side.**
- Engine logits `x̂` (all M); `m` is the exact running max.
- `ls = log1p(ŝ')` (log s − m) and `lsT = log(ŝ_T)` (log s_T − m).
- `lp̂_i = fl(fl(x̂_i − m) − ls)` and `lp̂_T = fl(lsT − ls)`. Here m cancels exactly: this is `log p_T = log s_T − log s` from the
  direct tail.

**Oracle side.** Binary32 `y_I`, `LZq`, `LZT`.
- `lq̂_i = fl(y_i − LZq)`, `lq̂_T = fl(LZT − LZq)` (= log ε).
- `Q̂ = exp32(lq̂)`.

**Value forms.** Each is `Σ_c Q̂_c φ32(ℓ̂_c)` over the K+1 cells, summed in binary32; they differ in how `ℓ̂_c` is formed.
- **A** (separate logs): `ℓ̂_c = fl(lp̂_c − lq̂_c)`.
- **B** (shared shift):
  - `ŝ = fl(fl(m − LZq) + ls)`;
  - head `ℓ̂_i = fl(fl(x̂_i − y_i) − ŝ)`;
  - tail `ℓ̂_T = fl(lp̂_T − lq̂_T)`.
- **C** (B with TwoSum heads):
  - `(dh, dl) = TwoSum(x̂_i, −y_i)`;
  - `ℓ̂_i = fl(fl(dh − ŝ) + dl)`;
  - costs 6 flops × K per row.
- **LR**: `Σ_c Q̂_c fl(lq̂_c − lp̂_c)`.

**Subtraction variants.**
- `S_teacher`: `ε̂ = 1 − Σ_I Q̂_i`.
- `S_student`: `p̂_T = 1 − Σ_I exp(lp̂_i)`.
- `S_both`.
- `LR_sub`: the common implementation.

**Target.** The **generalized** bucket KL of the engine logits and the oracle scalars:
- `D* = Σ_c Q*_c φ(ℓ*_c) = Σ_c (P*_c − Q*_c − Q*_c log(P*_c/Q*_c)) ≥ 0`;
- `η := Σ_c Q*_c − 1` comes from rounding the oracle scalars to binary32 (measured `|η|` ≤ 1.9e-6).

The NN form computes exactly this quantity. It equals the true bucket KL up to the scalars' own rounding: the common part of η
enters at second order, the bucket-specific part at first order times `ℓ_T`. Measured effect ≤ 1.9e-6 relative for D ≥ 1e-3
(§1.6).

**Data** (`d8_gen.py`, `d8_configs.py`, seeds `[1000 + M%997 + H, ·]` and `[4242, M, H]`).
- Shapes: (M, H) ∈ {(131072, 2048), (131072, 4096), (202048, 2880) (ragged last tile), (262144, 2048)}.
- Weights: W ~ N(0, 6.25/H) generated tile by tile, h ~ N(0, 1), b ~ N(0, 0.09), softcap τ = 30.
- Student head: a confident K-token head made by `w_j += G h/|h|²`, with G bisected to hit the teacher tail mass
  ε ∈ {1e-1, 1e-3, 1e-5, 1e-7}.
- Teacher: `y = fl32(x64 + s0 + κξ)`, κ ∈ {1, 1e-1, …, 1e-4, 0}, s0 ∈ {3.7, −17.3}; K ∈ {32, 128}.
- Adversarial rows: 4 rows sorted by ascending logit, so the running max increases at every sub-tile (R = n_t − 1).
- Total: 400 rows. KL spans 1e-12 … 0.7.

## 1.1 Lemma S (streamed positive sums). PROVED

Let `t_j = e^{x̂_j − m}`. The stream works as follows:
- it visits sub-tiles of ≤ 256 logits;
- per sub-tile it computes the local max `m_t`, `e_j = exp32(fl(x̂_j − m_t))`, and a depth-8 pairwise sum (+1 rounding for the
  excess-mass integer);
- it merges as D7: the side with the smaller max is rescaled by `r̂ = exp32(fl(m_S − m_L))`.

Then `Ŝ = Σ_j t_j(1+α_j)` with

`|α_j| ≤ e^{u32(m − x̂_j)}·(1+u_e)^{1+r_j}·(1+u32)^{a_j} − 1`,

where:
- `r_j` = number of rescales applied to the partial sum that holds `t_j`;
- `a_j` ≤ 9 + (3 per merge on the smaller side, 1 per merge on the larger side).

Hence `|Ŝ/S − 1| ≤ max_j|α_j|`, and the same holds for `ŝ_T` over tail terms. Worst-case structural bound for plain mode:
`θ_plain = e^{2τu32}(1+u_e)^{n_t}(1+u32)^{9+3(n_t−1)} − 1`.

With the per-row merge chain in binary64 (`r = exp64(m_S − m_L)`, binary64 adds, a final rounding to binary32):
`θ_64 = e^{2τu32}(1+u_e)(1+u32)^{10}(1+2u64)^{n_t}(1+γ64_{3n_t}) − 1 ≈ (2τ + 14)·u32`.

*Proof.*
- The local subtraction gives `exp((x̂_j − m_t)(1+δ))`, an argument error `≤ u32(m_t − x̂_j)`; exp32 adds `(1+u_e)`.
- Each rescale has argument error `≤ u32(m_L − m_S)`, plus `(1+u_e)` for exp32 and `(1+u32)` for the product.
- Along any term's path the reference maxima increase from `m_t` to `m`, so the argument errors telescope to
  `≤ u32(m − x̂_j) ≤ 2τu32`.
- Every summand is positive, so the relative perturbations multiply and the sum's relative error is at most the largest one
  (Higham, ASNA Lemma 3.1).
- The excess-mass form omits an exact 1, which can only shrink the relative error of `S = 1 + s'`. ∎

**VERIFIED** (`d8_lse_err.py`, `d8_main.py`; 100 rows per shape). Measured relative error of the sums:

| M | `S`, plain | `S`, merge64 | `S_T`, plain | `S_T`, merge64 | θ (plain, instance R ≈ 5–8 / adversarial R = n_t−1) | θ_64 |
|---|---|---|---|---|---|---|
| 131072 | 3.1e-6 (52 u32) | 5.8e-8 | 9.4e-7 | 6.6e-8 | 3.6e-5 / 2.2e-4 | 3.2e-6 |
| 202048 | 6.5e-6 (110 u32) | 7.4e-8 | 1.1e-6 | 5.5e-8 | 5.3e-5 / 3.3e-4 | 3.2e-6 |
| 262144 | 6.7e-6 (112 u32) | 4.5e-8 | 1.3e-6 | 6.1e-8 | 6.8e-5 / 4.3e-4 | 3.2e-6 |

Measured/θ ≤ 0.13 (instance θ).

The worst plain rows are confident K-token heads (ε = 1e-5, `S ≈ 8`). Once the max tile is found, each later tile sum is about
`ε·S/n_t`, below ½ulp of `s'`, and is rounded away. Adversarial ascending order (R = n_t − 1) gives only 4e-8 to 1.1e-7: the
rescale errors are random and do not accumulate in practice. The binary64 merge state is the fix. It costs n_t scalar exps and
adds per row, about 1e-3 of the tile work.

## 1.2 Theorem D8-V (NN form). PROVED

Write `ℓ̂_c = ℓ*_c + c + e_c`, where `c` is common to all K+1 cells.

**Value bound.** Then

`|KL̂ − D*| ≤ ω·D* + (1+ω)·[ φ(C) + |η|·C + Σ_c E_c·|P*_c − Q*_c| + E_max(e^{C+E_max} − 1) ]`

where `|c| ≤ C`, `|e_c| ≤ E_c`, `E_max = max_c E_c`, and
- `ω = (1+κ)(1+u_φ)(1+u32)(1+γ_K) − 1`, with `κ = max_c e^{u32|lq̂_c|/(1−u32)}(1+u_e) − 1`;
- `λ = −log(1−θ) + u_lp|ls|/(1−u_lp)` and `λ_T = −log(1−θ_T) + u_l|lsT|/(1−u_l)`.

**Per-form constants** (`u' = u32/(1−u32)`):

| form | `C` | head `E_i` | tail `E_T` |
|---|---|---|---|
| A | `λ` | `u'(|x̂_i − m| + |lp̂_i| + |lq̂_i| + |ℓ̂_i|)` | `λ_T + u'(|lp̂_T| + |lq̂_T| + |ℓ̂_T|)` |
| B | `λ + u'(|fl(m−LZq)| + |ŝ|)` | `u'(|fl(x̂_i − y_i)| + |ℓ̂_i|)` | the A expression `+ u'(|fl(m−LZq)| + |ŝ|)` |
| C | as B | `u'(|fl(dh − ŝ)| + |ℓ̂_i|) ≈ 2u32|ℓ_i|`, i.e. **relative** to `ℓ_i` | as B |

*Proof.*
1. **Exact identity.** `Σ_c Q*_c φ(ℓ*_c + c) − D* = φ(c) − ηc`. Use `Σ_c P*_c = 1` (exact sums of x̂) and
   `Σ_c Q*_c = 1 + η`: `Σ Q(e^{ℓ+c} − 1 − ℓ − c) = e^c − (1+η)(1+c) − ΣQℓ` and `D* = −η − ΣQℓ`.
2. **Bucket errors.** By the mean value theorem, `Q_c|φ(a+e) − φ(a)| ≤ |e|·max_{|t|≤|e|}|P_c e^{c+t} − Q_c|
   ≤ |e|(|P_c − Q_c| + P_c(e^{|c|+|e|} − 1))`. Sum over c using `Σ P_c = 1`.
3. **Roundings.** Q̂ (subtraction, then exp32), φ32, the product and the sum of K+1 **non-negative** terms each contribute a
   factor `(1 + ω_c)` with `|ω_c| ≤ ω` (no cancellation).
4. **Expressions for `c` and `e_c`.** Propagate one `(1+δ)` per operation (`|δ| ≤ u32`; an absolute error `≤ u'|result|`).
   The S-errors enter as `log(1+σ)` with `|σ| ≤ θ`. In forms B and C the student `log(1+σ)` and the log1p rounding appear in
   every cell (in the tail through `lp̂_T = lsT − ls`), so they belong to `c`. ∎

**Corollary (behaviour as q → p and as ε → 0).**
`|KL̂ − D*|/D* ≤ ω + (1+ω)[Σ_I E_i|P_i − Q_i| + E_T·ε|e^{ℓ_T} − 1| + φ(C) + |η|C + E(e^{C+E}−1)]/D*`.
Pinsker for the normalised `Q/(1+η)` gives `‖P−Q‖₁ ≤ √(2D*/(1+η)) + |η|`, hence `rel ≲ ω + E_max√(2/D*) + (C² + 2E²)/(2D*)`.
- **ε → 0.** `E_T` grows only like `u32·7|log ε|` (from the `u_l|lsT|`, `|lq̂_T|` and `|lp̂_T|` terms), and the tail term carries
  the factor `|P_T − Q_T| = ε|e^{ℓ_T}−1|`. The bound is therefore uniform in ε, and so is the measured error.
- **q → p.** The bound grows like `E√(2/D)`. This is the conditioning of KL at its minimum with respect to bucket-level
  perturbations of size E: the computed value is the exact generalized KL of log-probabilities perturbed by `c + e_c`.
  Elementwise binary32 `exp` already puts `≈ u32` into every `e_c` (§1.6 shows that the logits carry 3–30× more). With form C, the
  head cells contribute only relatively (`E_i ∝ |ℓ_i|`), and the residual `E_T·ε|e^{ℓ_T}−1|/D` vanishes as ε → 0.

A-priori magnitudes at τ = 30, M = 262144, ε = 1e-7, merge64: `C ≲ 190 u32`, `E_T ≲ 270 u32`. With plain D7 merges, θ adds up
to 7000 u32.

## 1.3 Theorem D8-LR (log-ratio form). PROVED

`|KL̂_LR − D*| ≤ |η| + (1+|η|)C_A + Σ_c Q*_c E^A_c + ω_LR Σ_c Q*_c|ℓ̂^A_c|`, with `ω_LR = (1+κ)(1+u32)(1+γ_K) − 1`.

*Proof.* `Σ_c Q*_c(−ℓ*_c) = D* + η` exactly (same identity as above). The computed terms are
`Q*_c(1+κ_c)(−ℓ*_c − c − e_c)(1+δ)(1+θ_c)`. ∎

The floor `|η| + C + ΣQE ≈ 1e-6` does not shrink with D*, so the relative error is about `1e-6/D*`.

## 1.4 Subtraction forms

**PROVED** (PREC-W2 Theorem D2-S plus one new observation).
- `ε̂ = 1 − Σ_I Q̂_i = Q_T − η + (rounding)`. Even in exact arithmetic the binary32 oracle scalars make it wrong by `|η|`
  (≤ 1.9e-6 measured). At ε = 1e-7 that is a relative error of 19, often with `ε̂ ≤ 0`. No summation scheme repairs it.
- `p̂_T = 1 − Σ_I P̂_i` has an absolute error of about the LSE error `λ`, which at ε = 1e-7 exceeds `p_T`.

## 1.5 Measurements: value (isolated = binary64 on the engine logits; 400 rows; plain merges unless stated)

**VERIFIED** (`d8_main.py`, `d8_summary.py`). Maximum relative error `|KL̂ − D*|/D*`. Parenthesised counts are non-finite
results; all of them occur at ε = 1e-7.

| D* range | n | A | B | **C** | LR | S_teacher | S_student | S_both | LR_sub | C, merge64 |
|---|---|---|---|---|---|---|---|---|---|---|
| [1e-1, 1) | 64 | 1.9e-7 | 5.7e-7 | **2.5e-7** | 1.9e-5 | 8.2e-6 (6) | 4.0e-5 (10) | 4.2e-5 (12) | 4.2e-5 (12) | 1.9e-7 |
| [1e-3, 1e-1) | 64 | 1.6e-6 | 6.6e-6 | **6.1e-7** | 1.5e-3 | 6.1e-4 (7) | 1.0e-3 (11) | 9.3e-4 (15) | 9.3e-4 (15) | 4.8e-7 |
| [1e-5, 1e-3) | 79 | 1.5e-5 | 7.3e-5 | **8.5e-6** | 0.13 | 6.6e-2 (7) | 8.2e-2 (14) | 7.7e-2 (16) | 7.5e-2 (16) | 6.7e-6 |
| [1e-7, 1e-5) | 65 | 1.3e-4 | 6.9e-4 | **1.5e-4** | 15 | 3.0 (9) | 9.4 (8) | 8.5 (10) | 8.5 (10) | 7.9e-5 |
| [1e-9, 1e-7) | 64 | 4.4e-3 | 6.4e-3 | **5.2e-3** | 2.7e3 | 8.2e2 (10) | 8.7e2 (9) | 9.1e2 (14) | 9.1e2 (14) | 1.2e-3 |
| < 1e-11 (κ = 0) | 64 | 37 | 49 | 48 | 1.1e7 | 1.4e6 | 6.2e6 | 7.0e6 | 7.1e6 | 1.2 |

Reading the table:
- The last row is `y = x + s0` rounded to binary32; there the second-order terms `c²/2 ~ D` dominate.
- Form C wins whenever teacher and student logits differ by more than a factor 2. With s0 = −17.3, `x̂_i − y_i` is inexact
  (single-row example: B 4.4e-4 against C 1.1e-6). With s0 = 3.7, Sterbenz makes B = C.
- merge64 also lowers the common shift `c`. This matters only at D ≲ 1e-9.

By ε, over rows with D* ≥ 1e-7 (maximum relative error):

| ε | C | LR | S_teacher | S_student | S_both | LR_sub |
|---|---|---|---|---|---|---|
| 1e-1 | 1.5e-4 | 3.4 | 1.0e-3 | 6.2e-4 | 6.6e-4 | 0.61 |
| 1e-3 | 3.0e-6 | 2.7 | 2.1e-3 | 1.9e-3 | 2.0e-3 | 0.22 |
| 1e-5 | 5.9e-5 | 15 | 8.6e-2 | 9.4 | 8.5 | 8.5 |
| 1e-7 | 6.8e-7 | 5.6 | 3.0 (29/64 non-finite) | 0.37 (43/64) | 1.2 (53/64) | 1.2 (53/64) |

Form C shows no trend in ε.

**Bound ratios** (maximum, plain / merge64): A 0.078 / 0.152, B 0.248 / 0.346, C 0.039 / 0.195, LR 0.128 / 0.325.

**Error scale.** The measured `|err_C|/(u32·‖P−Q‖₁)` is ≤ 1.8 for every row with D ≥ 1e-9 (median 0.01–0.5). This is the
first-order term of the corollary with an effective `E ≈ u32`.

## 1.6 End-to-end decomposition (what a binary64 oracle on the same rounded operands sees)

**VERIFIED.** Maximum `|ΔD|/D` per range, for the three error sources:

| D range | oracle scalars rounded to binary32 | student logits (binary32 GEMM accumulation + binary32 softcap, Δ ≤ 6.2e-6) | evaluation, form C |
|---|---|---|---|
| [1e-1, 1) | 1.8e-6 | 5.0e-6 | 2.5e-7 |
| [1e-3, 1e-1) | 1.9e-6 | 1.5e-5 | 6.1e-7 |
| [1e-5, 1e-3) | 7.4e-6 | 2.6e-4 | 8.5e-6 |
| [1e-7, 1e-5) | 6.5e-5 | 2.7e-3 | 1.5e-4 |
| [1e-9, 1e-7) | 1.4e-3 | 1.5e-2 | 5.2e-3 |

The logits dominate everywhere: 18–31× the evaluation error for D ≥ 1e-7, 3× at D ~ 1e-8. The softcap's own rounding (up to 3τu32) is comparable to the GEMM accumulation error
(≤ 2.8e-6 measured pre-cap).

## 1.7 Theorem D8-G (gradient coefficients). PROVED

Let `g_j = p_j f_{a(j)}` with `f_c = −expm1(−ℓ_c)`:
- head: `p_i − q_i = p_i f_i`;
- tail: `p_j(1 − ε/p_T) = p_j f_T`.

Let `f̂_c = fl(−expm1(−ℓ̂_c))` and `Λ_c = C + E_c` (from D8-V). Then

`|f̂_c − f*_c| ≤ (1+u_em1)·e^{−ℓ*_c}(e^{Λ_c} − 1) + u_em1|f*_c|`, i.e. `|f̂_c/f*_c − 1| ≤ (1+u_em1)(e^{Λ_c}−1)/|e^{ℓ*_c}−1| + u_em1 ≈ Λ_c/|ℓ*_c|`.

*Proof.* `f(ℓ+δ) − f(ℓ) = e^{−ℓ}(1 − e^{−δ})` and `|1 − e^{−δ}| ≤ e^{|δ|} − 1`; expm1 adds `u_em1`. Finally
`e^{−ℓ}/|f(ℓ)| = 1/|e^{ℓ}−1|`. ∎

Consequences:
- **Tail coefficient.** With direct tails, `Λ_T` is independent of ε except for logarithmic terms, so the relative accuracy
  `≈ E_T/|ℓ_T|` is uniform in ε but unbounded as `ℓ_T → 0` (logit conditioning). With subtraction tails, `Λ_T ≥ |log(ε̂/ε)|`,
  which is unbounded as ε → 0.
- **`−expm1` versus `1 − ε̂/p̂_T`.** Both have the same leading term. expm1 removes only the final subtraction's `u32/|ℓ|`, which
  is negligible against `E_T ≫ u32`.
- **Projection** (PREC-W2 §D2.3). `μ̂ = Σ_c P̂_c f̂_c` uses K+2 scalars, and then `f̃_c = f̂_c − μ̂`, fused into the gradient write.
  To FIRST ORDER, `f̃_c − f**_c ≈ −c·f*_c + (e^{−ℓ_c}e_c − Σ_b Q_b e_b) − Σ_b P_b ρ_b f*_b`, with `f** = f* + η`. The common
  shift becomes a relative error, which makes `Σ_j ĝ_j = 0` exact up to rounding and consistent with the computed `D_gen`.
  - With TwoSum heads, `e_i ≈ 2u32|ℓ_i|`, so the head coefficients become relatively accurate up to the residual `εE_T/|ℓ_i|`.
- Bound ratio ≤ 0.152 (plain), 0.434 (merge64), over 400 rows × forms B and C.

**VERIFIED.** Maximum relative error of the coefficients:

| `|ℓ_T|` | n | tail `−expm1` | tail `1 − ε/p_T` | tail with subtraction-formed ε̂, p̂_T |
|---|---|---|---|---|
| [1e-1, 10) | 37 | 2.2e-5 | 2.2e-5 | non-finite |
| [1e-3, 1e-1) | 143 | 4.6e-3 | 4.6e-3 | non-finite |
| [1e-5, 1e-3) | 131 | 0.37 | 0.37 | non-finite |
| < 1e-5 | 89 | 65 | 66 | non-finite |

| D range | head, unprojected (B) | head, projected (B) | **head, projected + TwoSum (C)** | naive `p̂_i − Q̂_i` |
|---|---|---|---|---|
| [1e-1, 1) | 1.3e-2 | 3.9e-3 | **1.2e-4** | 1.3e-2 |
| [1e-3, 1e-1) | 7.4e-2 | 1.2e-2 | **2.0e-4** | 6.0e-2 |
| [1e-5, 1e-3) | 41 | 2.0 | **2.5e-3** | 25 |
| [1e-7, 1e-5) | 2.5 | 0.84 | **9.5e-2** | 2.6 |
| [1e-9, 1e-7) | 1.9e2 | 10 | **0.38** | 1.8e2 |

The remaining projected-C errors come from ε ≈ 0.1 rows (the `εE_T/|ℓ_i|` term).

## 1.8 Theorem D8-P (logit perturbation). PROVED

Let `x' = x + δ` with `|δ_j| ≤ Δ`, `g = p − q̂` (`q̂_i = Q_i` on I, `q̂_j = Q_T p_j/P_T` on the tail) and `ε := Q_T`.

(i) `|g_j(x') − g_j(x)| ≤ (e^{2Δ}−1)(p_j + q̂_j[j∈T])`, hence `‖g(x') − g(x)‖₁ ≤ (e^{2Δ}−1)(1+ε)`.

(ii) `|D(x') − D(x)| ≤ (‖P−Q‖₁ + |η|)Δ + (1+|η|+ε)·Δ·((e^{2Δ}−1)/(2Δ) − 1)`, which is about `‖P−Q‖₁Δ + (1+ε)Δ²`.

*Proof.*
- (i) `p_j(x') = p_j e^{δ_j}/Σ_k p_k e^{δ_k} ∈ p_j[e^{−2Δ}, e^{2Δ}]`. The ratio `p_j/P_T` is a softmax restricted to T and obeys
  the same bound. `q̂_i` on I is constant.
- (ii) The exact gradient of `D_gen` is `g' = p·ΣQ − q̂`, with `‖g'(x)‖₁ = Σ_c|P_c(1+η) − Q_c|`. Bound
  `|d/dt D(x+tδ)| ≤ ‖g'(x+tδ)‖₁Δ` using (i), and integrate. ∎

(iii) Engine vs oracle on the same rounded operands. Products are exact (PREC-W2 Lemma P), so

`|x̂_j − x_j| ≤ J_j·γ_{H+1}(|h̃||W̃|^T + |b̃|)_j + u_cap(|x_j| + J_jγ_{H+1}(…))/(1−u_cap)`, with
`J_j = sech²(max(0, |u_j| − γ_{H+1}(…))/τ)`.

Measured: Δ ≤ 6.2e-6, against an a-priori bound of 0.97e-2 to 2.7e-2. Sequential binary32 accumulation is a random walk in
practice. With unrounded operands the deviation is 2.5e-2 (§0, item 3).

## 1.9 Test acceptance thresholds vs the binary64 oracle. PROVED (D8-V, D8-G and D8-P combined), asserted

**Implementation:** `scratch/coord1/prec-w3/d8_thresholds.py`; the functions can be copied into a verify test.

**Oracle (binary64, same `rn(h), rn(W), rn(b)`).** It provides `u_j`, `x_j`, `m`, `S`, `S_T`, `P_c`, `Q_c` (from the binary32
scalars), `ℓ_c`, `D`, `f_c`, `g_j`, `ū_j = g_j sech²(u_j/τ)`.

**Logit deviation Δ.**
- *Conditional* (recommended): `Δ = max_j|x̂_j − x_j|`. The impl's staged pre-cap buffer provides the engine logits (the D7
  staged path).
- *A-priori*: (iii) above.

**Structural θ (Lemma S).** Plain D7 merges, worst case: R = n_t − 1, A = 9 + 3(n_t − 1). merge64: `θ_64`.

**Inflation.** Every computed magnitude in `C`, `E_c`, `ω` is replaced by its oracle value plus `2Δ + C` (for example
`|ŝ| ≤ |m + log S − LZq| + 2Δ + 1e-3`, `|ls| ≤ log M + …`).

**Value.**
`thr_V = ω(D + π) + (1+ω)[φ(C) + |η|C + Σ_c E_c|P_c − Q_c| + E_max(e^{2Δ}−1) + E_max(e^{C+E_max}−1)] + π`,
with `π = (‖P−Q‖₁ + |η|)Δ + (1+|η|+ε)Δ((e^{2Δ}−1)/(2Δ) − 1)`.

**Gradient, per entry.**
`thr_g_j = p_j e^{2Δ}[F_{a(j)}(1+ρ_j)(1+u32) + f̄_{a(j)}((1+ρ_j)(1+u32) − 1)] + (e^{2Δ}−1)(p_j + q̂_j[j∈T])`, where
- `F_c = (1+u_em1)e^{−ℓ_c+2Δ}(e^{Λ_c}−1) + u_em1 f̄_c`;
- `f̄_c = |f_c| + e^{−ℓ_c}(e^{2Δ}−1)`;
- `ρ_j = e^{λ + u'(|x_j − m| + Δ + |log p_j| + 2Δ)}(1+u_e) − 1`.

**`ū`** (D7 jac computed from the pre-cap u).
`thr_ū_j = J_j thr_g_j + (|g_j| + thr_g_j)ΔJ_j + u'(|ū_j| + …)`, where
- `ΔJ_j = U_JAC(a)J_j + 0.77 Δu_j/τ`;
- `U_JAC(a) = (1+α)(1+u32)²/(1−u32)³ − 1`, with `α = e^{2au32/(1−u32)}(1+u_e) − 1` and `a = |u|/τ`;
- 0.77/τ bounds `|d sech²(u/τ)/du|`.

**`h̄`** (engine `rn(ū)` operands, D7 order: sequential over vocab sub-tiles of 128).
`thr_k = (v8 + γ_d(1+v8))(|ū||W̃|)_k + (1+v8)(1+γ_d)(thr_ū|W̃|)_k`, with `d = 128 + ⌈M/128⌉`.

**`W̄_j`**: the same formula with `|h̃|` and `d` = number of rows.

**`b̄_j`**: `γ_N Σ_n|ū_nj| + (1+γ_N)Σ_n thr_ū_nj`.

**VERIFIED.** 4 shapes × 100 rows; `h̄`/`W̄`/`b̄` on 24 rows at (131072, 2048) and (202048, 2880), with `W̄` on sampled tiles that
include every head tile. Every threshold is asserted.

| check | max err/thr, plain | max err/thr, merge64 |
|---|---|---|
| value, conditional Δ | 0.154 | 0.351 |
| `g`, per entry | 0.034 | 0.32 |
| `ū`, per entry | 0.034 | 0.32 |
| `h̄` | 0.12 | — |
| `W̄` | 0.17 | — |
| `b̄` | 1.5e-4 | — |

The relative L2 error of `h̄` itself is 1.6e-3 to 2.2e-3. That is the `v8` rounding of the `ū` operand: the (1,8,7)-parity level.

**Sensitivity** (median `thr_V/D`, conditional Δ):

| D range | plain | merge64 | a-priori Δ | median `thr_ℓ1/‖g‖₁` (plain / merge64) | measured `max‖ĝ−g‖₁/‖g‖₁` |
|---|---|---|---|---|---|
| [1e-1, 1) | 1.6e-5 | 1.4e-5 | 2.3e-2 | 7.1e-4 / 3.1e-5 | 1.0e-5 |
| [1e-3, 1e-1) | 1.3e-4 | 6.7e-5 | 0.24 | 4.4e-3 / 2.2e-4 | 1.0e-4 |
| [1e-5, 1e-3) | 5.8e-3 | 6.5e-4 | 5.9 | 3.9e-2 / 2.1e-3 | 9.0e-4 |
| [1e-7, 1e-5) | 0.53 | 6.9e-3 | 3.2e2 | 0.41 / 2.2e-2 | 1.1e-2 |
| [1e-9, 1e-7) | 50 | 0.12 | 4.1e4 | 4.2 / 0.20 | 9.1e-2 |

**Test recipe.**
1. Choose rows with D ∈ [1e-5, 1e-2] and ε ∈ {1e-1, 1e-7}. There the merge64 threshold (≤ 6.5e-4 relative) separates the
   correct NN form from the LR form (relative error up to 0.13) and from subtraction bugs (NaN or O(1)).
2. Use the conditional Δ. A-priori thresholds are only good for D ≳ 0.1.
3. Compare the unprojected gradient against `p − q̂`. For the projected one, add `|μ̂||p̂_j − p_j| + p_j(Σ thr_g + γ_{K+1}ΣP̂|f̂|)`
   (rigorous but loose), or compare against `p(1+η) − q̂` with the unprojected threshold (this held: max ratio 0.32).

## 1.10 D8 precision recipe (deliverable)

1. **Value.** NN form C:
   - shared shift `ŝ = fl(fl(m − LZq) + log1p(s'))`;
   - TwoSum heads `ℓ_i = fl(fl(dh − ŝ) + dl)`;
   - tail `ℓ_T = fl(fl(log s_T − log1p s') − fl(LZT − LZq))`, with m cancelled exactly;
   - `φ` by degree-10 Horner for `|ℓ| < ½`, `expm1 − ℓ` otherwise.
   Never LR, never `1 − Σ`.
2. **Tails.** Direct on both sides: the oracle sends `log Z_tail^q` (binary32); the student accumulates `s_T` in the same stream.
3. **Merge state.** Carry the per-row merge chain `(s', s_T)` in binary64, or TwoSum-compensated binary32. Only the binary64
   variant was tested; the compensated variant keeps the `(1+u_e)^R` factor in its bound.
4. **Gradient.**
   - `g_j = p̂_j·(−expm1(−ℓ̂_{a(j)}))`; `p̂_j = exp32(fl(fl(x̂_j − m) − log1p s'))` in the sweep.
   - Optional projection `f ← f − μ̂`, with `μ̂ = Σ_I p̂_i f̂_i + p̂_T f̂_T`.
   - Then `ū = g·sech²(u/τ)` from the pre-cap `u`.
5. **Tests.** As in §1.9: the oracle uses the same rounded operands, Δ measured from the staged logits, thresholds from
   `d8_thresholds.py`.

---------------------------------------------------------------------------------------------------------------------------

# Part A9: fused K = 4 conv + chunk scan, fused vs unfused accuracy

## 2.0 Setup

**Block.**
- `v = cb + Σ_k [seg] w_k xBC_{t−k}` (impl/a3 `conv_fwd` order); `u = SiLU(v)`; split u into `x (T,H,P)`, `B, C (T,G,N)`.
- A8 scan with `dt`, `A_log`, `dt_bias`, `D = 1`, 3 resets.
- Backward: A8 `ssd_backward` gives `ū = (x̄, B̄, C̄)`; then `v̄ = ū·SiLU'(v)` and impl/a3 `conv_bwd` (v recomputed) give
  `xBC̄`, `w̄`, `cb̄`.

**Inputs.** `xBC`, `w`, `cb`, `dt`, `ȳ` are (1,8,7)-representable (bf16 HBM tensors and compute copies).
- `xBC ~ N(0,1)`, `w, cb ~ U(−½, ½)`, `Δ ∈ [1e-3, 1e-1]`, `A ∈ [1, 16]`.

**Designs.**
- *Unfused*: stores `rn(u32)`; the backward stores `ū` in (1,8,7) (ub8) or in binary32 (ub32).
- *Fused*: the scan program sees `u32` (binary32 conv + SiLU); `ū` stays binary32.

**Engines.**
- A8 `bf16x1`.
- A8 `bf16x2` as shipped: splits only the binary32-intermediate operands.
- `bf16x2f`: monkeypatched in the script. Every operand is split into 2 slices after the A8 power-of-two prescale, and
  `hh + hl + lh` is computed in 3 GEMMs.

**Reference.** The binary64 block on the same inputs.

**Shapes** (P = 64, N = 128, G = H/8):

| T | heads H | channel width `Dc = HP + 2GN` |
|---|---|---|
| 1024 | 64 | 6144 |
| 1000 | 32 | 3072 |
| 4096 | 16 | 1536 |
| 1024 | 16 | 1536 |

Script: `a9_fused_unfused.py`, seed `[9, T, H]`, 11–41 s per shape.

## 2.1 Theorem A9-1 (scan input perturbation, exact arithmetic). PROVED

Let `Y(x, B, C)` be the A8 operator with `D = 0` and `h0 = 0`, for fixed dt, A_log and seg. For any componentwise
`|δx| ≤ Δx`, `|δB| ≤ ΔB`, `|δC| ≤ ΔC`:

`|y(x+δx, B+δB, C+δC) − y(x,B,C)| ≤ Y(|x|+Δx, |B|+ΔB, |C|+ΔC) − Y(|x|, |B|, |C|) + |D|·Δx.`

For (1,8,7) storage, `Δ = v8|u| + 2^-134`, so the bound is `≤ ((1+v8)³ − 1)·Y(|x|,|B|,|C|) + v8|D||x|`.

*Proof.* `y_t = D x_t + Σ_{s≤t} Σ_n L_ts Δ_s C_tn B_sn x_s` with `L_ts ≥ 0` (0 across resets) and `Δ_s ≥ 0`. For each monomial,
`|a'b'c' − abc| ≤ (|a|+α)(|b|+β)(|c|+γ) − |a||b||c|`. Summing with the non-negative weights gives exactly the difference of the
two abs-value scans. ∎

**VERIFIED.** The fp64 scan on `rn(u32)` vs on `u32`, with the instance Δ:
- max ratio 0.9949–0.9971 over the 4 shapes (near-sharp);
- the storage effect alone is **1.6e-3 relative L2 on y** at every shape;
- the componentwise bound is ≤ 6.3e-3·(Y + |x|).

**Theorem A9-2.** The same statement with `Δ = |u32 − u64|` (binary32 conv + SiLU). VERIFIED: ratio ≤ 0.997; effect 4e-8
relative.

## 2.2 Proposition A9-S (where fusion can matter with the shipped engines). PROVED by inspection of `impl/a8_tiled_semisep_scan.py`

In `bf16x1`, `mm` rounds both operands with `rn`. In the shipped `bf16x2`, the side that is not split is rounded once with `rn`
(`Bq = rn(B)` under `split='A'`), and the products `C Bᵀ`, `Ȳ X_Jᵀ` and `C B_Jᵀ` are not split at all. Since
`rn(rn(u32)) = rn(u32)`, the fused program (u32) and the unfused program (`rn(u32)`) feed **bit-identical** operands to every
GEMM whose operand is x, B or C itself:
- K3: `G = C Bᵀ`, the `X_J` operand, `C` in `C·Hb`;
- K6: `C`, `B_J`, `X_J`.

They differ only where `u` enters arithmetic before a cast:
- (a) the skip `D·x` and `D̄ = Σ⟨ȳ, x⟩` (epilogue);
- (b) the K1 left operand `(le∘Δ)·B`: one rounding of a binary32 product instead of two;
- (c) the K6 elementwise terms `gxx = ⟨X̃̄, x⟩` (the Δ̄ chain), `wH = d⟨C, ȲHbᵀ⟩` and `wL = le⟨B, X LinᵀΔ⟩` (the `ā` terms).

**VERIFIED.** The scan part `y − D·x` has relative error **2.02e-3 (fused) vs 2.03e-3 (unfused)** with bf16x1 and
**1.73e-3 vs 1.74e-3** with bf16x2 at (T, H) = (1024, 64); every shape agrees to 2–3 digits.

**Bitwise check.** The fused provider path (A8 `provider=`; u recomputed per chunk from `xBC` plus the K−1 = 3 halo rows) gives a
forward output **bitwise equal** to the stored-binary32-u run, at all 4 shapes. Numerically, fusion ≡ storing u in binary32.

## 2.3 Theorem A9-3 (`ū` storage before the conv backward, exact arithmetic). PROVED

The conv backward is linear in `ū`. With `|δū| ≤ v8|ū| + 2^-134`:
- `|δ xBC̄_s| ≤ v8 Σ_k [seg] |w_k| |SiLU'(v_{s+k})| |ū_{s+k}|`;
- `|δ w̄_k| ≤ v8 Σ_t [seg] |SiLU'(v_t)| |ū_t| |xBC_{t−k}|`.

The first bound is **attained** whenever the active taps' terms share a sign: always at segment-final rows (one tap), and in
about 14 % of entries overall.

**VERIFIED.** Asserted with a binary64-noise allowance:
- xBC̄: ratio 1.0000;
- w̄: ratio ≤ 0.33;
- effect 1.66e-3 relative L2 on `xBC̄` and on `w̄`.

## 2.4 End-to-end measurements

**VERIFIED.** Relative L2 error vs the binary64 block at (T, H, Dc) = (1024, 64, 6144). In brackets: range over all 4 shapes.

| engine : design | y | y − Dx | xBC̄ | w̄ | cb̄ | dt̄ | Ā_log | D̄ | dt_bias̄ |
|---|---|---|---|---|---|---|---|---|---|
| bf16x1 : unfused, ū (1,8,7) | 1.64e-3 | 2.03e-3 | 1.72e-3 | 1.71e-3 | 1.55e-3 | 3.18e-3 | 2.27e-3 | 1.52e-3 [1.5–2.4e-3] | 2.94e-3 |
| bf16x1 : unfused, ū binary32 | 1.64e-3 | 2.03e-3 | 4.48e-4 | 4.60e-4 | 5.07e-4 | 3.18e-3 | 2.27e-3 | 1.52e-3 | 2.94e-3 |
| bf16x1 : **fused** | **3.34e-4** [2.8–3.5e-4] | 2.02e-3 | 4.48e-4 [3.4–4.6e-4] | 4.59e-4 | 5.06e-4 | 2.70e-3 | 2.07e-3 | **6.2e-7** [4.7e-7–1.6e-6] | 3.25e-3 |
| bf16x2 (shipped) : unfused, ū (1,8,7) | 1.63e-3 | 1.74e-3 | 1.70e-3 | 1.69e-3 | 1.54e-3 | 2.66e-3 | 2.20e-3 | 1.52e-3 | 2.26e-3 |
| bf16x2 (shipped) : unfused, ū binary32 | 1.63e-3 | 1.74e-3 | 3.56e-4 | 3.64e-4 | 4.09e-4 | 2.66e-3 | 2.20e-3 | 1.52e-3 | 2.26e-3 |
| bf16x2 (shipped) : **fused** | **2.86e-4** | 1.73e-3 | 3.55e-4 | 3.63e-4 | 4.08e-4 | 2.06e-3 | 2.05e-3 | **6.2e-7** | 2.25e-3 |
| bf16x2f : unfused (either ū) | 1.63e-3 | 1.74e-3 | 1.70e-3 / 3.56e-4 | 1.69e-3 / 3.64e-4 | 1.54e-3 / 4.09e-4 | 2.66e-3 | 2.20e-3 | 1.52e-3 | 2.26e-3 |
| bf16x2f : **fused** | **6.2e-7** [5.1–6.3e-7] | **3.7e-6** [3.0–3.7e-6] | **7.8e-7** | **8.6e-7** | **9.2e-7** | **4.6e-6** | **2.9e-6** [0.9–3.7e-6] | **6.2e-7** | **3.2e-6** [3.2–9.4e-6] |

bf16x2f gives the same result as bf16x2 on the unfused design (bit for bit to 3 digits): the stored u is representable, so its
low slice is 0.

Reading the table:
- **Forward.** With the shipped engines, the fused gain is the skip term only: y improves 4.7–6.8× because `‖Dx‖/‖y−Dx‖ ≈ 5.6`.
  `D̄` improves 1e3 to 4e3×. The scan part is unchanged (Proposition A9-S).
- **Backward.**
  - `xBC̄`, `w̄`, `cb̄`: fused is 3.7–6.6× better than unfused with a (1,8,7) `ū`, and identical to unfused with a binary32 `ū`
    (Theorem A9-3 accounts for the whole difference).
  - `dt̄`, `Ā_log`, `dt_bias̄`: the ratio unfused/fused ranges from 0.9 to 2.3; there is no systematic gain.
- **bf16x2f.** Only the fused design benefits: every output ≤ 1e-5, about 400–4000× below any unfused design, whose floor (1.5–2e-3 on
  `y − Dx`) is the storage perturbation of Theorem A9-1, whatever the engine.
- **Cost of bf16x2f.**
  - MACs: every scan product becomes 3 GEMMs, so **3.0× bf16x1**, i.e. 1.59× the shipped bf16x2 (1.89× bf16x1, THM-A8 §4).
    Products with the representable `Ȳ` need only 2, so 3.0× is an upper bound.
  - SRAM: the slice buffers for x, B, C double, which K3/K6 must fit inside the 192 KiB plan. This is **not checked here**
    (see sys-w3).

## 2.5 A9 precision recipe

1. To claim "fused is more accurate", state what improves:
   - the skip/`D̄` epilogue: free;
   - `xBC̄`, `w̄`, `cb̄` against an unfused design that stores `ū` in bf16;
   - everything, but only with bf16x2f (3× MACs).
   With the shipped bf16x1 or bf16x2 engines, the scan part is bit-identical to the unfused design.
2. If the unfused baseline stores `u` and `ū` in binary32, fusion brings **no** accuracy change; it is a pure memory win. The
   forward provider path was verified bitwise.
3. A fused implementation must recompute `u` with the **same op order** as the forward (A3 `conv_fwd`: bias first, taps
   k = 0…K−1). Otherwise the recompute differs by O(K·u32) (PREC-W2 §A3.3) and bitwise tests break. The halo rows must be the
   exact binary32-consumed bits.
4. The test oracle for A9 is the binary64 block on the same representable inputs. Expected parity: ≈ 1.7e-3 relative L2
   (bf16x1/bf16x2, any design) on `y − Dx` and `x̄`. Fused with binary32 `ū`: ≈ 4.6e-4 on `xBC̄`. bf16x2f fused: ≤ 1e-5.

---------------------------------------------------------------------------------------------------------------------------

## 5. Script index

All scripts are in `/workspace/claude-work/scratch/coord1/prec-w3/`. Run them with `OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1`.
Each one exits with an error if an asserted bound fails.

| script | covers | runtime | output |
|---|---|---|---|
| `consts32.py` | binary32 function error constants (exhaustive binades + 2e7 random, seed 7) | 85 s (one-off) | stdout |
| `d8lib.py` | engine model (D7 logits, cap, streamed LSE plain/merge64), forms A/B/C/LR/subtraction, coefficients, Lemma S bound | — | — |
| `d8_gen.py M H` | cached base logits at production shapes (W generated per tile from seeds) | 8–15 s | `cache_M*_H*.npz` |
| `d8_configs.py` | the 100 config rows per shape (ε bisection, κ, s0, K, adversarial order) | — | — |
| `d8_main.py M H` | Theorem D8-V (A, B, C), D8-LR, D8-G, all asserted; isolated and end-to-end references | 2–4 s | `d8_M*_H*.json` (+ `_value.txt`, `_coef.txt`) |
| `d8_lse_err.py` | Lemma S, measured plain vs merge64 | 6 s | `d8_lse_err.txt` |
| `d8_thresholds.py M H [hbar]` | §1.9: thresholds for value / g / ū / h̄ / W̄ / b̄, asserted | 4–24 s | `d8thr_M*_H*.json`, `.txt` |
| `d8_summary.py`, `d8_report*.py` | aggregation tables | < 1 s | `d8_summary.txt` |
| `a9_fused_unfused.py T H` | Theorems A9-1/2/3 asserted; Proposition A9-S; end-to-end table; provider bitwise check; bf16x2f engine | 11–41 s | `a9_T*_H*.json` |

Not done:
- the clipped student tail (THM-D2 Thm 2) inside the D8 pass;
- a compensated-binary32 merge variant (only binary64 was tested);
- A9 SRAM accounting for bf16x2f;
- device timings.
