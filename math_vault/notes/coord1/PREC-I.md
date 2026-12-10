# PREC-I: floating-point analysis of I1 (tiled online softmax, wide/asymmetric, GQA, sink: forward and backward) and I2 (packed vs padded)

Agent: `prec-i` (coord1, wave 3). Scripts, raw JSON and logs are in `/workspace/claude-work/scratch/coord1/prec-i/`; §7 indexes them.

Labels:
- **PROVED**: proof given here.
- **VERIFIED**: checked numerically. The precision, inputs, script and seed are stated.
- **MODEL**: a probabilistic rounding model, validated numerically.
- **CONJECTURED**.

Every deterministic bound is asserted elementwise in a script. The tables give the measured worst ratio, error/bound. A ratio ≤ 1 is required, and a ratio near 1 means the bound is attained.

## Notation and platform constants

`u8 = 2^-8`, `v8 = u8/(1+u8)` (sharp RNE relative error to (1,8,7), normal range), `u32 = 2^-24`, `γ_k = k·u32/(1−k·u32)`.

* `u_e = 4·u32` is the bound on the binary32 `exp` relative error for normal outputs, with `exp(0) = 1` exactly. This is PREC-W2's exhaustive check of numpy; CUDA `expf` is ≤ 2 ulp.
* `u_l = 6·u32` is the bound for binary32 `log`.
* `Le = −log(1−u_e)`.
* `c = 1/√D_QK`, and `ĉ = fl32(c)`.
* `A_tj = Σ_i |q_ti||k_ji|`.
* `vrel(x) = (ulp8(x)/x)²/12` is the variance of the relative RNE error of a non-representable `x` under the uniform-residual model. It is 0 for representable `x`.
* `σ8 = 0.4246·u8` is the RMS of that error for log-uniform mantissas. VERIFIED: 0.4213 u8 for `exp(U[−8,0])`, 0.4244 u8 for N(0,1).

**Numerics model.** It is identical to alg-i's `tiled_fwd`/`tiled_bwd` (`scratch/coord1/alg-i/i1_ref.py`, read and compared) and to the impl.

Forward, per key block of BN = 128 keys:
```
a   = Σ_slices fl32(Q̂_s K̂_s^T)        D=512: 4×128; D_QK=192: 128+64 (native)
S̃   = fl32(a·ĉ)                         masked entries: S̃ = −∞ by select
m'  = max(m, rowmax S̃)
α   = fl(exp(fl(m − m')))
p̃   = fl(exp(fl(S̃ − m')))
P̂   = rn(p̃)
ℓ   = fl(fl(α·ℓ) + rowsum)              rowsum of p̃ (variant F) or of P̂ (variants C, C2)
acc = fl(fl(α·acc) + fl32(P̂ V̂))
```
- Sink at initialisation: `m0 = s`, `ℓ0 = 1`, `acc0 = 0`.
- Outputs: `ô = fl(acc/ℓ)`, then `Ô = rn(ô)` when stored; `lse = fl(m + fl(log ℓ))`.
- Variants:
  - **F**: FlashAttention-2/3, alg-i and impl.
  - **C**: ℓ from `P̂`.
  - **C2**: normalise by Σ`P̂` but take `lse` from a second binary32 rowsum.
  - **P32**: P kept in binary32.

Backward (deterministic):
```
D_t = fl32(Σ_d dO_td Ô_td)
P   = fl(exp(fl(S̃ − lse)))              S̃ recomputed bitwise
dP  = fl32(dO V̂^T)
dS  = fl(P·fl(dP − D))
dV_J += rn(P)^T dO
dK_J += rn(dS)^T Q̂                       over (query block, head) pairs: the GQA head sum stays in the binary32 accumulator
dQ_I += rn(dS) K̂_J                       key blocks in order
dK = fl(ĉ·acc),  dQ = fl(ĉ·acc)
```

**Differences reported by alg-i, and why the bounds cover them (PROVED).**
1. **QK slices.** alg-i chains the 4 slices into one binary32 accumulator; the impl `_mm` sums fresh per-slice partials. Both are summation trees of depth ≤ D_QK − 1, which is all Theorem F1 step 1 uses. They differ by ~1 ulp of `Σ|q k|/√D`.
2. **MMA model.** alg-i sums exact products in binary64 groups of 16, then adds each group to binary32 with one rounding. This has fewer binary32 roundings (`⌈K/16⌉`) plus a binary64 group error ≤ `15·u64·Σ|terms|`, which is below one γ step. So γ_{K−1} still bounds it.
3. **Sink.** `ℓ0 = [s finite]` and `μ = 0` when `m' = −∞` agree with the model above except on rows with no admissible key, which are excluded by alg-i's assert.
4. **D_t.** The sequential sum of `rn(dO)·rn(O)` is the model's `D_t` (dO is representable).
5. **Outputs and GQA.** Outputs are binary32 (no final cast). The GQA head sum is inside the MMA reduction over stacked rows. Its depth is ≤ the sequential `G·n_I` used in Theorem B.
6. **Tiles.** The impl uses `i1.tiles()`:
   - D = 512: BN = 64 forward; backward BNB = 16, BMB = 4.
   - D ≤ 256: BN = 64 forward; backward BNB = 64, BMB = 8.

   All bounds take BN/BM as parameters.

**VERIFIED with the impl tiles** (`PREC_FBN/PREC_BN/PREC_BM` env in `i1_forward.py`/`i1_backward.py`; `fwd_*_BN64.json`, `bwd_*_T*.json`):
- Forward, BN = 64, N = 1024: worst ratio 0.895 (advF), random families 0.48–0.72. lse ratios F/C2 ≤ 0.056, C 0.89.
- Backward:
  - 192/128 at (64, 64, 8), all blocks: dV 0.78, dK 0.26, dQ 0.28, D_t 0.21.
  - 512 at (64, 16, 4), 3+3 blocks: dV 0.69, dK 0.06, dQ 0.09.
  - Errors and σ-model predictions are unchanged at the 3-digit level, except dQ at D = 512, which is noisy on 12 sampled rows.
- At worst-case depth, `BMB = 4` makes the dK/dV accumulation chain long.
  - With the heads stacked inside one MMA (impl, alg-i), the depth is ≈ `16 + N/BMB` = N/4. At N = 32768 that gives `γ_8192 = 4.9e-4 = 0.125·u8` (deterministic, worst case).
  - Theorem B's sequential count `BM + G·n_I` gives the looser `γ_N`.
  - The probabilistic size is `√(N/4)·u32 ≈ 5e-6`, which is invisible in the σ-model.
  - If a strict worst-case statement at N ≥ 16384 matters, accumulate dK/dV over ≥ 64 query rows per binary32 add.
  - **sys-i1 (SYS-I1.md §5): this does not fit 192 KiB at these tiles.**
    - A second binary32 partial needs 226 / 256 KiB.
    - R = 32 rows per add fits only single-staged (164 KiB, no double buffering). It halves the depth: 0.125 → 0.063·u8 worst case.
    - Query-range splits with HBM partials cost S × 537 / 168 MB.
    - **Decision: keep the tiles and state the worst-case term.** The realistic size (≈ 5e-6) is invisible next to the 1.6e-3 – 1.8e-3 of the (1,8,7) roundings.
  - The sequential-per-row CPU reference (depth 4N) has worst case `γ_{4N} ≈ 7.8e-3` (≈ 2·u8) at N = 32768. Its realistic size is `√(4N)·u32 ≈ 2e-5`. It is a reference, not the kernel, and it matches the dense emulation at N = 1024.

## 0. Summary

| deliverable | result | label |
|---|---|---|
| I1 forward bound | Lemma W + Theorem F1: componentwise, any key-block partition, variants F/C/C2/P32, tiny-key and sink handling. Leading order: `|Δo| ≤ v8·Σ_j p|v| + (cγ_{D+1}max A + 87u32 + (1+R)u_e)·Σ p|v−o| + 2γ_{BN+2B}Σ p|v| + u32|o|` (F). The softmax condition number is `Σ_j p_tj|v_j|/|o_t|`; for C/C2 it is the centred `Σ p|v−o|/|o|` | PROVED; asserted on 36 × 4 runs, worst ratio **0.895** (adversarial, attained); random data 0.2–0.72 |
| P rounding vs binary32 P | binary32 output error 1.3e-3 → 2e-7. After (1,8,7) storage: 2.1e-3 → 1.66e-3 | VERIFIED |
| lse | Theorem L. F/C2: measured ≤ 5.9e-5 (bound ≤ 2.4e-3, ratio ≤ 0.11). C: error up to v8, attained at 0.894 → use C2 | PROVED + VERIFIED |
| D_t, backward | Theorems D, B: componentwise bounds for dV, dK, dQ with the GQA sum in binary32. Worst ratios dV 0.79, dK 0.32, dQ 0.68, D_t 0.22. Rel L2 on iid data 1.6e-3 – 1.8e-3 (binary32 out), 2.3e-3 – 2.5e-3 (bf16 out) | PROVED; asserted |
| D_t amplification | O stored in (1,8,7) → `ΔD_t` enters dQ coherently as `c·ΔD_t·k̄_t`: dQ error **4.3e-2 – 4.8e-2** (25×) on shared-mean K/V. Free fix: rank-1 defect correction (2.8–10×, data-dependent, zero regression; general form includes the dlse term; per-segment μ_K keeps I2 bitwise). dK fix: binary32 O for D_t | VERIFIED; fix PROVED exact |
| GQA head sum | binary32 accumulator: free. Per-head (1,8,7) then sum: +24% (bf16 out); bf16 sum: +52% | VERIFIED |
| parity threshold | `τ_X = 2·√(Φ_X + Ω_X)/‖X‖ + 64u32` (σ-model, per-entry ulp variances, `prec_threshold.py`). Measured/model 0.80–1.10 over 64 runs; measured/τ ≤ 0.533 on fresh seeds. Closed form for iid data: `τ = 2σ8√(a_X + n_out)`, i.e. o 3.4e-3, dV 3.5e-3, dK 4.9e-3, dQ 5.4e-3 for binary32 outputs. Bias statistic for RZ | MODEL + VERIFIED |
| I2 bitwise | Theorem I2-A. Bitwise: conv y/x̄ (any packing); attention o/lse/dQ/dK/dV with segment-anchored or 128-aligned tiles; scan y/x̄/dt̄/B̄/C̄ with 128-aligned packing **and** `reset[0] = True` (one-line a8 change). Not bitwise: token reductions (3e-7 rel); absolute-tile attention (3e-4 vs its 1.2e-3 error, 37% of rows bitwise); unaligned scan (bf16x1 2.9e-4, bf16x2 4.6e-7, fp64 8e-16) | PROVED + VERIFIED |
| extra | folding 1/√D into the (1,8,7) Q (D ∉ {64, 256}): o error +53–57% (gauss) to 5× (peaked), lse ×4200–7300 → do not | VERIFIED |

## 1. I1 forward

### Lemma W (perturbed weighted average) — PROVED

**Setting.** Let `π_j > 0` for `j ∈ J ∪ {sink}`, `p_j = π_j/Σπ`, `v_sink = 0` and `o = Σ_j p_j v_j`. Suppose a computation returns

    ô = (1+θ) · Σ_j π_j(1+κ_j)(1+μ_j) v_j / Σ_j π_j(1+κ_j)(1+λ_j)

The three kinds of perturbation are:
- `κ_j` is **common**: it is applied to weight j in both the numerator and the denominator.
- `μ_j` is **numerator-only**. It may depend on the output coordinate d.
- `λ_j` is **denominator-only**.

Let `|κ_j| ≤ κ* < 1`, `|λ_j| ≤ λ* < 1` and `|θ| ≤ u32`. Then, componentwise,

    |ô − o| ≤ Σ_j p_j|κ_j|·|v_j − o| / (1−κ*)  +  (1+κ*)/((1−κ*)(1−λ*)) · Σ_j p_j(|μ_j| + λ*)|v_j|  +  γ_1|ô|.

*Proof.*
1. Set `1+κ̄ = Σ p_j(1+κ_j)` and `p'_j = p_j(1+κ_j)/(1+κ̄)`, so that `Σ p'_j = 1`. Set `λ̄' = Σ p'_j λ_j`. Then `ô/(1+θ) = Σ p'_j(1+μ_j)v_j/(1+λ̄')`.
2. Split the error: `ô/(1+θ) − o = (Σ p'_j v_j − o) + Σ p'_j(μ_j − λ̄')v_j/(1+λ̄')`.
3. First term: `Σ(p'_j − p_j)v_j = Σ p_j(κ_j − κ̄)v_j/(1+κ̄)`.
   - Since `Σ p_j(κ_j − κ̄) = 0`, this equals `Σ p_j(κ_j − κ̄)(v_j − o)/(1+κ̄)`.
   - Since `Σ p_j(v_j − o) = 0` (the sum includes the sink), this equals `Σ p_j κ_j (v_j − o)/(1+κ̄)`.
   - Finally `|1+κ̄| ≥ 1−κ*`.
4. Second term: `p'_j ≤ p_j(1+κ*)/(1−κ*)` and `|λ̄'| ≤ λ*`.
5. Last term: `|ô − ô/(1+θ)| ≤ u32|ô|/(1−u32)`. ∎

**Remarks.**
- The common part is centred: it multiplies `|v_j − o|`, not `|v_j|`.
- No factor 2 appears. An earlier draft had `2κ*`; the identity `Σ p_j(v_j − o) = 0` removes it.

### Theorem F1 (componentwise forward bound, any key-block partition, variants F / C / C2 / P32) — PROVED

**Setting.** Fix a row t and one head. Inputs are (1,8,7)-representable. The exact values are those of the rounded inputs.
- `B_t` = number of key blocks containing an admissible key. Fully masked blocks change no bit: `m` is unchanged, `α = exp(0) = 1`, and `p̃ = 0`.
- `k(j)` = rank of the block of key j.
- `R_j` = number of later blocks in which the running max strictly increases.
- `M` = final computed max, which includes `s`.
- `r_j = M − S̃_j`. Key j is **tiny** if `r_j > 87`.

**Statement.** For every non-tiny admissible key, the hypotheses of Lemma W hold with

    |log(1+κ_j)| ≤ e_j + u32·r_j + (1+R_j)·Le,        e_j := c·γ_{D_QK+1}·A_tj         (logit error)
    F:   μ_j = (1+δ_j)(1+θ_{d_j}) − 1, |δ_j| ≤ v8;   λ_j = θ'_{d_j};    d_j = BN + (B_t − k(j)) + R_j
    C/C2: δ_j moves into κ_j: (1+κ_j)(1+δ_j);   μ_j = θ_{d_j}
    P32: μ_j = θ_{d_j+1}  (no δ; binary32 × (1,8,7) products are rounded)

Here `|θ_d| ≤ γ_d`.
- Sink: `|log(1+κ_s)| ≤ u32(M − s) + R_s·Le` and `λ_s = θ_{B_t+R_s}`. There is no initial exp, because `ℓ0 = 1` exactly.
- No sink: `m0 = −∞` and `ℓ0 = 0`. The first α is exactly 0 and contributes no error. An all-masked row prefix uses the guard `m' = −∞ → exponent shift 0`, which is exact.
- Tiny keys add at most `3·n_tiny·e^{−86}·max_j|v_jd|` in absolute terms.

*Proof.*
1. **Logits.** Products of (1,8,7) numbers are exact in binary32 (16 ≤ 24 significant bits). Any summation tree over the D_QK slice products has depth ≤ D_QK − 1, so `|â − a| ≤ γ_{D−1}A` [Higham 2002, §3.1, §4.2]. Two further roundings come from `ĉ` and the product: `|S̃_j − S_j| ≤ cγ_{D+1}A_tj`.
2. **Exponent arguments.** The weight that reaches the end is `p̃_j·Π_{k'>k(j)} α_{k'}`. In exact arithmetic this is `e^{S̃_j − M}`, because the arguments `(S̃_j − m_k) + Σ(m_{k'−1} − m_{k'})` telescope to `S̃_j − M`.
   - Each argument is rounded once, with absolute error `u32·|arg|`. The arguments have total absolute value `(m_k − S̃_j) + Σ(m_{k'} − m_{k'−1}) = M − S̃_j`.
   - The path performs `1 + R_j` exps. An α with `m_{k'} = m_{k'−1}` is `exp(fl(0)) = 1` exactly, so it contributes nothing.
   - Every exp argument on the path is ≥ `−r_j ≥ −87 > ln 2^{−126}`, so every output is normal and the `u_e` model applies.
   - The same computed α multiplies both acc and ℓ, so these errors are common to numerator and denominator (κ).
3. **Roundings on the accumulation path.** Term j passes through BN−1 additions inside the block's binary32 matmul (or rowsum) and 1 addition into `α·acc`. Each later active block adds 1 addition and, when α ≠ 1, 1 multiplication. The multiplications `fl(α·acc)` and `fl(α·ℓ)` are separate roundings, so they belong to μ and λ respectively.
4. **Rounded P.**
   - F: `P̂_j = p̃_j(1+δ_j)` enters only the numerator.
   - C/C2: `P̂_j` also feeds ℓ, so δ_j is common.
5. **Division.** `θ` with `|θ| ≤ u32`.
6. **Masked keys.** They contribute exact zeros (`p̃ = exp(−∞) = 0`; `0·v = 0` for finite v).
7. **Tiny keys.** The α chain of a non-tiny key involves only normal α's, because a subnormal α implies a max jump > 87 after the key's block, which makes the key tiny. Tiny keys have exact and computed weights ≤ e^{−86} relative to the max weight. Their total effect on numerator and denominator (ℓ̂ ≥ 1 − O(u)) is therefore ≤ `3n·e^{−86}·max|v|`.
8. Apply Lemma W. ∎

**Corollary F2 (leading order, the form to quote).** Let `cond_F(t,d) = Σ_j p_tj|v_jd| / |o_td|` and `cond_C(t,d) = Σ_{j∪s} p_tj|v_jd − o_td| / |o_td|`.

    F  (FA-2/3):  |ô_td − o_td|/|o_td| ≤ (v8 + 2γ_{BN+2B_t}) · cond_F  +  (c γ_{D+1} max_j A_tj + 87 u32 + (1+R_t) u_e) · cond_C  +  u32
    C, C2:        |ô_td − o_td|/|o_td| ≤ (v8 + c γ_{D+1} max_j A_tj + 87 u32 + (1+R_t) u_e) · cond_C  +  2γ_{BN+2B_t} · cond_F  +  u32
    P32:          the same as F with v8 removed

Here `R_t ≤ B_t − 1` and `B_t ≤ ⌈N/BN⌉`, all to first order. For D = 512, N = 32768, BN = 128:
- `γ_{BN+2B_t} ≤ γ_640 = 3.8e-5` (≤ 0.01·v8);
- `(1+R_t)u_e ≤ 6.1e-5`;
- `c γ_{513} max A ≈ 4.4e-4` for unit-variance data (worst-case summation).

**The (1,8,7) rounding of P is the only u8-level term.** The normwise per-row form is `‖ô_t − o_t‖₂/‖o_t‖₂ ≤ v8·‖P_t|V|‖₂/‖o_t‖₂ + …` (F). The softmax condition number is therefore `‖Σ_j p_tj|v_j|‖/‖o_t‖`, or its centred version `‖Σ_j p_tj|v_j − o_t|‖/‖o_t‖` for C/C2.

**Operand rounding (Lemma F0, PROVED by Lemma W).** If Q, K, V are not (1,8,7)-representable, casting them adds, on top of F1:
- common `|log(1+κ_j)| ≤ c(2v8+v8²)A_tj`;
- numerator-only `|μ_j| ≤ v8` from V.

So a binary32 Q/K gives a logit error of `≈ 2v8·cA_tj`, which is u8-level. Test inputs should therefore be representable (§3).

**VERIFIED** (`i1_forward.py`, seeds 0, 600k-key adversarial pool; `fwd_*_s0.json`; table below; rows sampled per case: 127 at N = 1024, 48 at N = 4096; G = 4; every entry of ô checked).
- The elementwise bound holds in all 36 × 4 (case, variant) runs.
- The worst ratio is **0.895**. It is attained on the adversarial families:
  - **advF**: P̂ rounding errors `δ_j ≤ −0.85 v8` and `v_j > 0`. This attains the F term `v8 Σ p|v|`.
  - **advC**: `sign(v_j) = −sign(δ_j)`. This attains the centred term.
- The gap to 1 is the 0.85 selection threshold plus the exactly representable max key (`p̃ = 1`).

| D_QK/D_V | N | data | F: rel o | F: rel Ô (bf16) | F: max err/bound | C: rel o | C: max err/bound | P32: rel o | P32: rel Ô | σ-model (simple) F / C |
|---|---|---|---|---|---|---|---|---|---|---|
| 512/512 | 1024 | gauss | 1.28e-03 | 2.09e-03 | 0.539 | 1.25e-03 | 0.475 | 2.0e-07 | 1.66e-03 | 1.67e-03 / 1.50e-03 |
| 512/512 | 1024 | peaked | 6.23e-04 | 1.77e-03 | 0.589 | 5.97e-04 | 0.409 | 3.9e-07 | 1.66e-03 | 1.66e-03 / 1.02e-03 |
| 512/512 | 1024 | shifted | 1.64e-04 | 1.52e-03 | 0.519 | 5.19e-05 | 0.558 | 1.2e-07 | 1.51e-03 | 2.14e-04 / 6.39e-05 |
| 512/512 | 1024 | outlier | 4.86e-04 | 1.73e-03 | 0.514 | 4.55e-04 | 0.533 | 8.7e-07 | 1.66e-03 | 1.65e-03 / 7.90e-04 |
| 512/512 | 1024 | sinkheavy | 1.67e-03 | 2.35e-03 | 0.551 | 1.65e-03 | 0.550 | 2.8e-07 | 1.66e-03 | 1.67e-03 / 1.65e-03 |
| 512/512 | 1024 | nosink | 1.20e-03 | 2.01e-03 | 0.537 | 1.18e-03 | 0.469 | 1.9e-07 | 1.61e-03 | 1.67e-03 / 1.42e-03 |
| 512/512 | 1024 | band | 1.28e-03 | 2.10e-03 | 0.539 | 1.25e-03 | 0.475 | 2.1e-07 | 1.66e-03 | 1.67e-03 / 1.50e-03 |
| 512/512 | 1024 | advF | 3.45e-03 | 4.08e-03 | 0.893 | 4.04e-05 | 0.858 | 1.3e-07 | 2.00e-03 | 1.38e-04 / 1.84e-05 |
| 512/512 | 1024 | advC | 8.82e-02 | 8.82e-02 | 0.893 | 8.80e-02 | 0.889 | 3.2e-07 | 1.58e-03 | 3.52e-03 / 3.41e-03 |
| 512/512 | 4096 | gauss | 1.31e-03 | 2.12e-03 | 0.424 | 1.29e-03 | 0.431 | 2.2e-07 | 1.66e-03 | 1.65e-03 / 1.52e-03 |
| 512/512 | 4096 | peaked | 6.27e-04 | 1.77e-03 | 0.372 | 6.05e-04 | 0.370 | 4.5e-07 | 1.66e-03 | 1.66e-03 / 1.10e-03 |
| 512/512 | 4096 | shifted | 9.69e-05 | 1.51e-03 | 0.234 | 3.09e-05 | 0.316 | 1.1e-07 | 1.51e-03 | 1.22e-04 / 3.68e-05 |
| 512/512 | 4096 | outlier | 4.46e-04 | 1.72e-03 | 0.498 | 4.30e-04 | 0.446 | 1.2e-06 | 1.66e-03 | 1.67e-03 / 8.01e-04 |
| 512/512 | 4096 | sinkheavy | 1.66e-03 | 2.35e-03 | 0.438 | 1.65e-03 | 0.434 | 2.9e-07 | 1.66e-03 | 1.67e-03 / 1.66e-03 |
| 512/512 | 4096 | nosink | 1.26e-03 | 2.05e-03 | 0.424 | 1.24e-03 | 0.431 | 2.1e-07 | 1.62e-03 | 1.65e-03 / 1.46e-03 |
| 512/512 | 4096 | band | 1.36e-03 | 2.15e-03 | 0.424 | 1.34e-03 | 0.431 | 2.3e-07 | 1.66e-03 | 1.66e-03 / 1.57e-03 |
| 512/512 | 4096 | advF | 3.48e-03 | 4.52e-03 | 0.895 | 2.02e-05 | 0.803 | 1.4e-07 | 1.59e-03 | 7.59e-05 / 9.41e-06 |
| 512/512 | 4096 | advC | 7.42e-02 | 7.42e-02 | 0.894 | 7.41e-02 | 0.891 | 1.9e-07 | 1.63e-03 | 1.62e-03 / 1.49e-03 |
| 192/128 | 1024 | gauss | 1.28e-03 | 2.09e-03 | 0.699 | 1.25e-03 | 0.690 | 2.1e-07 | 1.66e-03 | 1.68e-03 / 1.51e-03 |
| 192/128 | 1024 | peaked | 6.25e-04 | 1.77e-03 | 0.543 | 5.96e-04 | 0.513 | 4.0e-07 | 1.66e-03 | 1.66e-03 / 1.02e-03 |
| 192/128 | 1024 | shifted | 1.65e-04 | 1.52e-03 | 0.386 | 5.13e-05 | 0.447 | 1.1e-07 | 1.51e-03 | 2.21e-04 / 6.35e-05 |
| 192/128 | 1024 | outlier | 3.44e-04 | 1.65e-03 | 0.719 | 3.37e-04 | 0.640 | 1.6e-06 | 1.61e-03 | 1.67e-03 / 6.03e-04 |
| 192/128 | 1024 | sinkheavy | 1.68e-03 | 2.36e-03 | 0.627 | 1.66e-03 | 0.627 | 2.8e-07 | 1.65e-03 | 1.67e-03 / 1.65e-03 |
| 192/128 | 1024 | nosink | 1.23e-03 | 2.01e-03 | 0.699 | 1.21e-03 | 0.597 | 1.9e-07 | 1.59e-03 | 1.68e-03 / 1.45e-03 |
| 192/128 | 1024 | band | 1.28e-03 | 2.10e-03 | 0.699 | 1.26e-03 | 0.690 | 2.1e-07 | 1.66e-03 | 1.68e-03 / 1.52e-03 |
| 192/128 | 1024 | advF | 3.42e-03 | 3.96e-03 | 0.891 | 3.67e-05 | 0.857 | 1.0e-07 | 2.00e-03 | 1.63e-04 / 1.84e-05 |
| 192/128 | 1024 | advC | 4.92e-02 | 4.92e-02 | 0.889 | 4.90e-02 | 0.885 | 2.1e-07 | 1.58e-03 | 2.38e-03 / 2.15e-03 |
| 192/128 | 4096 | gauss | 1.36e-03 | 2.14e-03 | 0.370 | 1.33e-03 | 0.378 | 2.2e-07 | 1.65e-03 | 1.67e-03 / 1.55e-03 |
| 192/128 | 4096 | peaked | 6.31e-04 | 1.77e-03 | 0.412 | 6.08e-04 | 0.421 | 4.8e-07 | 1.66e-03 | 1.66e-03 / 1.10e-03 |
| 192/128 | 4096 | shifted | 9.64e-05 | 1.51e-03 | 0.196 | 2.99e-05 | 0.257 | 1.1e-07 | 1.51e-03 | 1.21e-04 / 3.66e-05 |
| 192/128 | 4096 | outlier | 3.26e-04 | 1.61e-03 | 0.559 | 3.24e-04 | 0.458 | 1.3e-06 | 1.58e-03 | 1.68e-03 / 6.07e-04 |
| 192/128 | 4096 | sinkheavy | 1.67e-03 | 2.35e-03 | 0.290 | 1.66e-03 | 0.288 | 2.9e-07 | 1.66e-03 | 1.67e-03 / 1.67e-03 |
| 192/128 | 4096 | nosink | 1.31e-03 | 2.08e-03 | 0.370 | 1.29e-03 | 0.374 | 2.1e-07 | 1.62e-03 | 1.67e-03 / 1.50e-03 |
| 192/128 | 4096 | band | 1.39e-03 | 2.16e-03 | 0.370 | 1.37e-03 | 0.378 | 2.4e-07 | 1.66e-03 | 1.67e-03 / 1.59e-03 |
| 192/128 | 4096 | advF | 3.47e-03 | 4.30e-03 | 0.893 | 1.84e-05 | 0.725 | 1.0e-07 | 1.66e-03 | 8.94e-05 / 9.46e-06 |
| 192/128 | 4096 | advC | 5.07e-02 | 5.08e-02 | 0.892 | 5.06e-02 | 0.889 | 1.9e-07 | 1.60e-03 | 1.29e-03 / 1.10e-03 |

**Reading the table.**
- On random data the realised error is far below the componentwise bound. The normwise ratio `‖err‖/‖bound‖` is 0.02–0.08, because the δ_j cancel. The bound is still attained (0.89) by adversarial data.
- **P-rounding vs binary32 P.** P32 cuts the binary32 output error from about 1.3e-3 to 2e-7 (6000×). After the output is stored in (1,8,7), the gain shrinks to `2.1e-3 → 1.66e-3` (gauss), because the output rounding alone is σ8 = 1.66e-3.
- **C vs F.**
  - On realistic data C/C2 is only 2–3% better (gauss) to 3.2× better (shifted V, where `|v_j| ≫ |v_j − o|`).
  - On advF, C is 85–190× better: `3.45e-3 → 1.8e-5 – 4.0e-5`.
  - Once the output is stored in bf16 the forward difference does not matter. C2 matters for the backward (§2.3).
  - **Independently reproduced by alg-i** (`i1_ref.tiled_fwd(rowsum=…)`; N = 512, G = 4, D = 64, binary32 outputs):
    - o error: gauss 1.20e-3 (F) → 1.16e-3 (C2); 3σ-mean V 1.90e-4 → 6.32e-5 (3.0×).
    - lse error: 5.3e-7 for both F and C2, but 1.1e-3 for plain C.
    - Adopted in ALG-I.md §1.3.
- **Model check.** The σ-model column is the simple model `σ8·√(Σp²v²)/‖o‖`. It over-predicts peaked data by 2.7×, because the max key's `p̃ = 1` is exact. The per-entry model of §3 corrects this (`pred_u`, within 2–12%).

### Theorem L (lse) — PROVED

    |lse_hat − lse| ≤ −log(1 − Σ_{j∪s} p_j κ̃_j) + u_l |log ℓ̂| + γ_1 |lse_hat|   (+ 2Σ_{tiny} p_j inside the log)

Here `κ̃_j` is the total perturbation of weight j inside ℓ̂: `(1+κ_j)(1+λ_j) − 1` from F1.
- Variant **C**: `κ_j` contains δ_j, which gives a v8-level term.
- Variant **C2** (lse from a binary32 rowsum): no v8 term.

*Proof.*
1. `ℓ̂ e^M = Σ_j e^{S_j}(1+κ̃_j)`, so `M + log ℓ̂ = lse + log(1 + Σ p_j κ̃_j)`.
2. `fl(log ℓ̂) = log ℓ̂ (1+θ_l)` with `|θ_l| ≤ u_l`.
3. The final addition contributes one rounding. ∎

Leading order: `|Δlse_t| ≲ cγ_{D+1}Σ_j p_tj A_tj + u32 Σ p_j r_j + (1+R_t)u_e + γ_{BN+2B_t} + 6u32·log(n+1) + u32|lse_t|`, with `+ v8` for C.

**VERIFIED** (same runs):
- F/C2: max measured `|Δlse|` = 4.4e-7 – 5.9e-5, against bounds 1.7e-5 – 2.4e-3. The worst ratio is 0.109. The bound is dominated by the worst-case dot-product term `cγ_{D+1}A`.
- **C**: `|Δlse|` up to 3.5e-3 = 0.89·v8, ratio 0.894. The v8 term is attained on advF.
- **Consequence: never take lse from the rounded-P rowsum.** C2 keeps the forward benefit of C and lse at binary32 level.

## 2. I1 backward

### Theorem D (error of D_t = dO_t·o_t) — PROVED

    |D̂_t − D_t| ≤ Σ_d |dO_td| (|Ô_td − ô_td| + B^{F1}_td) + γ_{D_V−1+[Ô binary32]} Σ_d |dO_td||Ô_td|,

with `|Ô − ô| ≤ v8|ô|` when O is stored in (1,8,7), and 0 when it is stored in binary32.

*Proof.* The products dO·Ô are exact for (1,8,7)·(1,8,7) and rounded once otherwise. Summation depth is ≤ D_V − 1. Add the triangle inequality through ô. ∎

There is no useful relative bound: D_t can be ≈ 0. What matters is the absolute error, which enters `dS_tj = p_tj(dP_tj − D_t)` **coherently for all j of row t**.

**VERIFIED.** The assertion holds in all backward runs, with max ratio 0.22. Measured relative L2 of D:
- O stored in bf16: 1.5e-3 – 2.2e-3;
- O in binary32: 1.2e-3 – 1.3e-3 on gauss, where the forward P-rounding error of ô remains, and 5e-5 – 1.6e-4 on shifted data.

### Theorem B (componentwise backward bounds; GQA head sum in the binary32 accumulator) — PROVED

**Setting.** `Λ_t` is the Theorem L bound and `ε^D_t` the Theorem D bound. Define:

    P̃_tj = p_tj(1+π_tj),  |log(1+π_tj)| ≤ e_tj + Λ_t + u32(|S_tj − lse_t| + e_tj + Λ_t) + Le
    ε^dP_tj = γ_{D_V−1} Σ_d |dO_td||v_jd|
    X = dP − D (exact)
    ζ_tj = p π (1+γ_2)(|X| + ε^dP + ε^D) + p(γ_2|X| + (1+γ_2)(ε^dP + ε^D))
    η_tj = ζ(1+v8) + v8|dS_tj|            (bound on |rn(dS_comp) − dS|)

**Statement.**

    |ΔdV_jd| ≤ Σ_{h,t} [p((1+π)(1+v8) − 1)(1+γ_{d_V}) + γ_{d_V} p] |dO_td|,       d_V = BM + G·n_I
    |ΔdK_ji| ≤ c Σ_{h,t} [η(1+γ_{d_K+2}) + γ_{d_K+2}|dS_tj|] |q_ti|,               d_K = d_V
    |ΔdQ_ti| ≤ c Σ_j     [η(1+γ_{d_Q+2}) + γ_{d_Q+2}|dS_tj|] |k_ji|,               d_Q = BN + n_J

Entries with `S − lse < −86` use the absolute forms `|P̃ − p| ≤ 2p + 2^{−140}` and `|P̂ − p| ≤ 3p + 2^{−133}`. A bf16-stored output adds `v8|X̂|`.

*Proof.* This is standard Higham-style bookkeeping on the op sequence of the numerics model:
1. `P̃` from F1 step 2 with lse replacing M, using Theorem L.
2. `dP` is a binary32 dot product of exact products.
3. `dS = fl(P̃ fl(dP̂ − D̂))` has two roundings.
4. `rn(dS)` adds a relative `v8`, plus `2^{−134}` for subnormals.
5. The final accumulation has depth `d` and its error is bounded by `γ_d Σ|terms|`, where `|rn(dS)| ≤ |dS| + η`.
6. The scale contributes `ĉ` plus one product rounding. ∎

**Leading order.**
- `|ΔdV| ≲ (v8 + π*)Σ_{h,t} p|dO|`.
- `|ΔdQ_t| ≲ c Σ_j [v8|dS_tj| + p_tj(γ_{D_V}Σ_d|dO_td||v_jd| + |ΔD_t|)]|k_j|`.

The `ΔD_t` term enters as `c·ΔD_t·Σ_j p_tj k_j = c·ΔD_t·k̄_t`, which **does not average out over j**.

**VERIFIED** (`i1_backward.py`, seed 0, G = 4, BN = BM = 128, D_t from (1,8,7)-stored O, GQA sum in binary32; `bwd_*.json`).
- Every entry of dV, dK, dQ (and D_t) is checked against Theorem B (and D). The worst ratios are **dV 0.79, dK 0.32, dQ 0.68, D_t 0.22**.
- N = 1024 uses every key and query block. N = 4096 uses key blocks {0, 16, 31} and query blocks {0, 16, 31}, simulated with the exact kernel op order.
- The "σ-model" column is the per-entry probabilistic prediction of §3, for binary32 outputs. On advF the σ-model does not apply, because the forward rounding errors are coherent by construction. The deterministic bounds still hold there.

| D_QK/D_V | N (blocks) | data | dV rel (σ-model) | dK rel (σ-model) | dQ rel (σ-model) | ds rel | max err/bound dV / dK / dQ / D_t |
|---|---|---|---|---|---|---|---|
| 512/512 | 1024 (all) | gauss | 1.62e-03 (1.65e-03) | 1.78e-03 (1.80e-03) | 1.79e-03 (1.80e-03) | 2.2e-03 | 0.69 / 0.06 / 0.05 / 0.03 |
| 512/512 | 1024 (all) | peaked | 1.61e-03 (1.61e-03) | 2.34e-03 (2.38e-03) | 2.37e-03 (2.41e-03) | 1.1e-03 | 0.47 / 0.06 / 0.09 / 0.04 |
| 512/512 | 1024 (all) | shifted | 1.64e-03 (1.65e-03) | 5.25e-03 (5.21e-03) | 4.32e-02 (4.25e-02) | 1.3e-03 | 0.33 / 0.02 / 0.09 / 0.03 |
| 512/512 | 1024 (all) | outlier | 1.49e-03 (1.49e-03) | 3.33e-03 (3.43e-03) | 4.50e-03 (4.55e-03) | 2.0e-03 | 0.55 / 0.11 / 0.12 / 0.08 |
| 512/512 | 1024 (all) | sinkheavy | 1.66e-03 (1.66e-03) | 1.65e-03 (1.66e-03) | 1.66e-03 (1.67e-03) | 2.5e-03 | 0.41 / 0.06 / 0.52 / 0.04 |
| 512/512 | 1024 (all) | nosink | 1.56e-03 (1.62e-03) | 1.82e-03 (1.85e-03) | 1.83e-03 (1.85e-03) | - | 0.63 / 0.06 / 0.05 / 0.02 |
| 512/512 | 1024 (all) | advF | 1.65e-03 (1.60e-03) | 3.12e-02 (1.91e-02) | 1.06e-01 (5.26e-02) | 2.0e-03 | 0.63 / 0.01 / 0.07 / 0.11 |
| 512/512 | 4096 (3+3) | gauss | 1.76e-03 (1.66e-03) | 1.77e-03 (1.82e-03) | 1.83e-03 (1.89e-03) | 9.2e-03 | 0.50 / 0.03 / 0.24 / 0.03 |
| 512/512 | 4096 (3+3) | shifted | 1.63e-03 (1.67e-03) | 5.46e-03 (5.28e-03) | 2.86e-02 (2.90e-02) | 1.1e-03 | 0.57 / 0.02 / 0.18 / 0.04 |
| 512/512 | 4096 (3+3) | outlier | 1.41e-03 (1.43e-03) | 4.69e-03 (3.83e-03) | 5.42e-03 (5.35e-03) | 2.4e-03 | 0.60 / 0.13 / 0.39 / 0.09 |
| 192/128 | 1024 (all) | gauss | 1.64e-03 (1.64e-03) | 1.75e-03 (1.78e-03) | 1.79e-03 (1.81e-03) | 3.7e-03 | 0.58 / 0.09 / 0.13 / 0.09 |
| 192/128 | 1024 (all) | peaked | 1.63e-03 (1.61e-03) | 2.44e-03 (2.41e-03) | 2.53e-03 (2.48e-03) | 4.3e-03 | 0.74 / 0.08 / 0.13 / 0.10 |
| 192/128 | 1024 (all) | shifted | 1.67e-03 (1.66e-03) | 5.77e-03 (5.44e-03) | 4.80e-02 (4.85e-02) | 2.7e-03 | 0.52 / 0.04 / 0.23 / 0.07 |
| 192/128 | 1024 (all) | outlier | 1.37e-03 (1.39e-03) | 4.60e-03 (4.89e-03) | 7.08e-03 (7.40e-03) | 8.1e-04 | 0.77 / 0.26 / 0.30 / 0.21 |
| 192/128 | 1024 (all) | advF | 1.64e-03 (1.60e-03) | 6.05e-02 (2.56e-02) | 1.52e-02 (9.43e-03) | 3.5e-03 | 0.71 / 0.01 / 0.06 / 0.19 |
| 192/128 | 4096 (3+3) | gauss | 1.70e-03 (1.71e-03) | 1.75e-03 (1.81e-03) | 1.76e-03 (1.87e-03) | 8.8e-04 | 0.46 / 0.12 / 0.10 / 0.07 |
| 192/128 | 4096 (3+3) | shifted | 1.67e-03 (1.71e-03) | 4.88e-03 (5.15e-03) | 3.10e-02 (3.18e-02) | 1.8e-03 | 0.79 / 0.02 / 0.07 / 0.08 |
| 192/128 | 4096 (3+3) | outlier | 1.33e-03 (1.34e-03) | 4.95e-03 (4.93e-03) | 7.69e-03 (8.20e-03) | 1.6e-03 | 0.69 / 0.32 / 0.19 / 0.22 |
| 192/128 | 4096 (3+3) | sinkheavy | 1.68e-03 (1.68e-03) | 1.65e-03 (1.66e-03) | 1.67e-03 (1.67e-03) | 2.1e-03 | 0.57 / 0.07 / 0.66 / 0.06 |

### 2.1 D_t error amplifies dQ (and dK) when keys and values share a mean — VERIFIED; mitigation PROVED

**Mechanism.** With O stored in (1,8,7), `ΔD_t ≈ dO_t·(rn(o_t) − o_t)`. Its size is `σ8·(Σ_d dO_td² o_td²)^{1/2}`, which is proportional to `|o_t|`.
- In `dQ_t` it appears as the coherent term `c·ΔD_t·k̄_t` with `k̄_t = Σ_j p_tj k_j`.
- The useful signal `dQ_t` contains no key mean, because `Σ_j dS_tj = p_sink D_t`.

Hence, from the σ-model (§3):

    rel(dQ) ≈ σ8·[1 + n_eff·(μ_V/σ_V)²·‖μ_K‖²/‖k‖²]^{1/2},     n_eff = 1/Σ_j p_tj²   (per row, averaged)

dK gets a smaller analogous term through `c Σ_t p_tj ΔD_t q_t` (the mean of Q).

On 'shifted' data (μ_K = 1.5σ, μ_V = 3σ, μ_Q = 0.5σ), rel(dQ) is **4.3e-2 – 4.8e-2**, 25× the 1.8e-3 seen on iid data, and the σ-model predicts it (4.25e-2 / 4.85e-2). rel(dK) is 5.3e-3 – 5.8e-3. HUNT-I item 5 is the extreme case of the same effect: a rank-1 K makes `dQ ≈ 0`, so the relative error is unbounded and the error has to be judged against `c|dS||K|`, as Theorem B does.

**Options measured** (N = 1024; table below):
1. **D_t from a binary32 O** (keep the binary32 epilogue value of o for the backward, or a (1,8,7) residual `rn(o − rn(o))`). Cost: +2 bytes per O element.
   - dQ improves 8.6–9× (shifted: 4.3e-2 → 5.0e-3).
   - dK improves to 1.87e-3.
   - Gauss improves by 6%.
2. **Variant C2 plus option 1.** Removes the remaining coherent part `Σ_j p δ_j v_j` of ô: dQ 2.6e-3 – 2.7e-3, dK 1.67e-3 – 1.74e-3.
   - C2 alone, with O still in bf16, gives nothing: the output rounding dominates ΔD.
3. **Rank-1 defect correction of dQ ("dc").** Zero extra memory and no extra operand rounding:

       dQ_t = ĉ·[ Σ_j rn(dS_tj) k_j  −  δ_t μ_K ],     δ_t = fl32(Σ_j rn(dS_tj)) − E_t,
       E_t = p_sink,t D̂_t + (1 − p_sink,t)·dlse_t,     μ_K = binary32 mean of the keys (any fixed vector is exact)

   - PROVED exact in exact arithmetic. With an lse cotangent, `dS_tj = p_tj(dP_tj − D_t + dlse_t)`, so
     `Σ_j dS_tj = dO_t·o_t − (1 − p_sink,t)(D_t − dlse_t) = p_sink,t D_t + (1 − p_sink,t) dlse_t`.
     - `E_t = p_sink,t D_t` is the `dlse = 0` special case. That is the case for impl/i1 today, which has no dlse input.
     - Any z-loss or lse-merge produces `dlse ≠ 0`, and then the short form is wrong by O(1). This was found by alg-i.
     - VERIFIED in binary64 (`check_dlse_identity.py`, random dlse): the general identity holds to 6e-16 – 2.4e-15 relative. The `p_sink D` form is off by 0.24 – 1.0 relative.
   - With `dlse ≠ 0`, Theorem B carries one more rounding in `fl(dP − D + dlse)`: replace `γ_2` by `γ_3` in ζ. `ds_h = Σ_t p_sink,t(dlse_t − D_t)`.
   - **I2 (alg-i, verified there):** compute μ_K **per segment**, in the same order as a per-row run would. Then packed (segment-tiled) dQ stays bitwise equal to the per-row runs. A batch-global μ_K is still exact, but it breaks bitwise equality.
   - The correction replaces `k_j` by `k_j − μ_K` in both coherent error terms, ΔD and the δ-noise of rn(dS).
   - Cost: one binary32 rowsum of rn(dS) per tile (BN adds per row), plus a rank-1 epilogue per query row (D_QK MACs). This is < 0.1% of the five backward GEMMs.
   - **VERIFIED** (`bwd_*_dc.json`):
     - shifted, F, bf16 O: dQ 4.32e-2 → **4.28e-3** (D = 512) and 4.80e-2 → **4.96e-3** (192/128).
     - The gain depends on the data, through `n_eff·(μ_V/σ_V)²·‖μ_K‖²/‖k‖²`. alg-i's independent check, with short segments [50, 1, 70, 39] at 192/128, gives 1.37e-2 → 4.93e-3 (2.8×) on shifted data and 4.03e-3 → 4.00e-3 on gauss.
     - Zero regression where keys have no shared mean: gauss 1.79e-3 → 1.79e-3, peaked 2.53e-3 → 2.52e-3, outlier 7.08e-3 → 7.09e-3. No guard is needed.
     - With C2 and binary32 O: dQ **1.26e-3** on shifted data, below the iid level.
   - dc cannot fix dK, because column sums `Σ_t dS_tj` satisfy no exact identity. dK needs an accurate D_t (option 1).
4. **Explicit key centring of the dQ operand ("kc"**, `rn(k_j − μ_K)` as a second (1,8,7) K tensor).
   - Fixes shifted data (4.3e-2 → 4.4e-3).
   - Costs +32% dQ error on zero-mean keys (1.79e-3 → 2.37e-3), from the extra operand rounding.
   - Superseded by option 3.

| D | data | variant | O used for D_t | dQ fix | rel D_t | rel dK | rel dQ | rel dK (bf16 out) | rel dQ (bf16 out) |
|---|---|---|---|---|---|---|---|---|---|
| 512 | gauss | F | bf16 | - | 2.2e-03 | 1.78e-03 | 1.79e-03 | 2.42e-03 | 2.44e-03 |
| 512 | gauss | F | binary32 | - | 1.3e-03 | 1.67e-03 | 1.69e-03 | 2.34e-03 | 2.36e-03 |
| 512 | gauss | C | bf16 | - | 2.1e-03 | 1.78e-03 | 1.79e-03 | 2.42e-03 | 2.44e-03 |
| 512 | gauss | C2 | bf16 | - | 2.1e-03 | 1.76e-03 | 1.77e-03 | 2.41e-03 | 2.42e-03 |
| 512 | gauss | C2 | binary32 | - | 1.3e-03 | 1.67e-03 | 1.68e-03 | 2.34e-03 | 2.36e-03 |
| 512 | gauss | F | bf16 | kc | 2.2e-03 | 1.78e-03 | 2.38e-03 | 2.42e-03 | 2.90e-03 |
| 512 | gauss | C2 | binary32 | kc | 1.3e-03 | 1.67e-03 | 2.30e-03 | 2.34e-03 | 2.84e-03 |
| 512 | gauss | F | bf16 | dc | 2.2e-03 | 1.78e-03 | 1.79e-03 | 2.42e-03 | 2.44e-03 |
| 512 | gauss | C2 | binary32 | dc | 1.3e-03 | 1.67e-03 | 1.68e-03 | 2.34e-03 | 2.36e-03 |
| 512 | shifted | F | bf16 | - | 1.5e-03 | 5.25e-03 | 4.32e-02 | 5.50e-03 | 4.33e-02 |
| 512 | shifted | F | binary32 | - | 1.6e-04 | 1.87e-03 | 5.00e-03 | 2.49e-03 | 5.26e-03 |
| 512 | shifted | C | bf16 | - | 1.5e-03 | 5.27e-03 | 4.27e-02 | 5.51e-03 | 4.27e-02 |
| 512 | shifted | C2 | bf16 | - | 1.5e-03 | 5.24e-03 | 4.27e-02 | 5.50e-03 | 4.27e-02 |
| 512 | shifted | C2 | binary32 | - | 5.3e-05 | 1.74e-03 | 2.63e-03 | 2.39e-03 | 3.10e-03 |
| 512 | shifted | F | bf16 | kc | 1.5e-03 | 5.25e-03 | 4.43e-03 | 5.50e-03 | 4.74e-03 |
| 512 | shifted | C2 | binary32 | kc | 5.3e-05 | 1.74e-03 | 1.70e-03 | 2.39e-03 | 2.38e-03 |
| 512 | shifted | F | bf16 | dc | 1.5e-03 | 5.25e-03 | 4.28e-03 | 5.50e-03 | 4.59e-03 |
| 512 | shifted | C2 | binary32 | dc | 5.3e-05 | 1.74e-03 | 1.26e-03 | 2.39e-03 | 2.09e-03 |
| 512 | outlier | F | bf16 | - | 1.7e-03 | 3.33e-03 | 4.50e-03 | 3.69e-03 | 4.80e-03 |
| 512 | peaked | F | bf16 | - | 1.8e-03 | 2.34e-03 | 2.37e-03 | 2.87e-03 | 2.89e-03 |
| 192 | gauss | F | bf16 | - | 2.1e-03 | 1.75e-03 | 1.79e-03 | 2.42e-03 | 2.44e-03 |
| 192 | gauss | F | binary32 | - | 1.3e-03 | 1.68e-03 | 1.71e-03 | 2.36e-03 | 2.38e-03 |
| 192 | gauss | C | bf16 | - | 2.0e-03 | 1.76e-03 | 1.78e-03 | 2.42e-03 | 2.44e-03 |
| 192 | gauss | C2 | bf16 | - | 2.0e-03 | 1.75e-03 | 1.77e-03 | 2.41e-03 | 2.43e-03 |
| 192 | gauss | C2 | binary32 | - | 1.2e-03 | 1.67e-03 | 1.69e-03 | 2.36e-03 | 2.37e-03 |
| 192 | gauss | F | bf16 | kc | 2.1e-03 | 1.75e-03 | 2.37e-03 | 2.42e-03 | 2.90e-03 |
| 192 | gauss | C2 | binary32 | kc | 1.2e-03 | 1.67e-03 | 2.30e-03 | 2.36e-03 | 2.84e-03 |
| 192 | gauss | F | bf16 | dc | 2.1e-03 | 1.75e-03 | 1.79e-03 | 2.42e-03 | 2.44e-03 |
| 192 | gauss | C2 | binary32 | dc | 1.2e-03 | 1.67e-03 | 1.69e-03 | 2.36e-03 | 2.37e-03 |
| 192 | shifted | F | bf16 | - | 1.5e-03 | 5.77e-03 | 4.80e-02 | 5.98e-03 | 4.80e-02 |
| 192 | shifted | F | binary32 | - | 1.6e-04 | 1.85e-03 | 5.33e-03 | 2.47e-03 | 5.58e-03 |
| 192 | shifted | C | bf16 | - | 1.5e-03 | 5.69e-03 | 4.72e-02 | 5.94e-03 | 4.72e-02 |
| 192 | shifted | C2 | bf16 | - | 1.5e-03 | 5.69e-03 | 4.72e-02 | 5.91e-03 | 4.72e-02 |
| 192 | shifted | C2 | binary32 | - | 5.1e-05 | 1.67e-03 | 2.70e-03 | 2.34e-03 | 3.17e-03 |
| 192 | shifted | F | bf16 | kc | 1.5e-03 | 5.77e-03 | 5.09e-03 | 5.98e-03 | 5.35e-03 |
| 192 | shifted | C2 | binary32 | kc | 5.1e-05 | 1.67e-03 | 1.72e-03 | 2.34e-03 | 2.39e-03 |
| 192 | shifted | F | bf16 | dc | 1.5e-03 | 5.77e-03 | 4.96e-03 | 5.98e-03 | 5.23e-03 |
| 192 | shifted | C2 | binary32 | dc | 5.1e-05 | 1.67e-03 | 1.26e-03 | 2.34e-03 | 2.08e-03 |
| 192 | outlier | F | bf16 | - | 1.6e-03 | 4.60e-03 | 7.08e-03 | 4.77e-03 | 7.25e-03 |
| 192 | outlier | F | bf16 | dc | 1.6e-03 | 4.60e-03 | 7.09e-03 | 4.77e-03 | 7.26e-03 |
| 192 | peaked | F | bf16 | - | 1.8e-03 | 2.44e-03 | 2.53e-03 | 2.94e-03 | 3.01e-03 |
| 192 | peaked | F | bf16 | dc | 1.8e-03 | 2.44e-03 | 2.52e-03 | 2.94e-03 | 3.01e-03 |

### 2.2 Summing dK/dV over the G = 4 GQA heads — VERIFIED

Three reductions were compared:
- **'fp32'**: one binary32 accumulator per (key-tile) program, heads inner. This is alg-i's stacked-row MMA.
- **'head16'**: per-head binary32 accumulators, each rounded to (1,8,7), then summed in binary32. This is what a ×4-replicated-K/V kernel with a bf16 per-head dK followed by a reduction does.
- **'bf16sum'**: the per-head (1,8,7) values summed in (1,8,7).

| D | data | GQA reduction | rel dV (binary32 out) | rel dV (bf16 out) | rel dK (binary32 out) | rel dK (bf16 out) |
|---|---|---|---|---|---|---|
| 512 | gauss | fp32 | 1.62e-03 | 2.32e-03 | 1.78e-03 | 2.42e-03 |
| 512 | gauss | head16 | 2.33e-03 | 2.87e-03 | 2.42e-03 | 2.95e-03 |
| 512 | gauss | bf16sum | 3.53e-03 | 3.53e-03 | 3.62e-03 | 3.62e-03 |
| 512 | shifted | fp32 | 1.64e-03 | 2.33e-03 | 5.25e-03 | 5.50e-03 |
| 512 | shifted | head16 | 2.34e-03 | 2.88e-03 | 5.51e-03 | 5.76e-03 |
| 512 | shifted | bf16sum | 3.53e-03 | 3.53e-03 | 6.12e-03 | 6.12e-03 |
| 192 | gauss | fp32 | 1.64e-03 | 2.35e-03 | 1.75e-03 | 2.42e-03 |
| 192 | gauss | head16 | 2.33e-03 | 2.93e-03 | 2.42e-03 | 2.95e-03 |
| 192 | gauss | bf16sum | 3.58e-03 | 3.58e-03 | 3.57e-03 | 3.57e-03 |
| 192 | shifted | fp32 | 1.67e-03 | 2.35e-03 | 5.77e-03 | 5.98e-03 |
| 192 | shifted | head16 | 2.40e-03 | 2.93e-03 | 5.99e-03 | 6.20e-03 |
| 192 | shifted | bf16sum | 3.68e-03 | 3.68e-03 | 6.58e-03 | 6.58e-03 |

**Findings.**
- The binary32 head sum is free. It adds `≤ 3·n_I` roundings to the accumulation depth, which raises `d_V` from `BM + n_I` to `BM + 4n_I` (≤ γ_1152 = 6.9e-5 at N = 32768 in the worst case). It is invisible next to v8 (Theorem B).
- 'head16' costs **+44% (binary32 out) / +24% (bf16 out)** error on dV and dK. This is one extra (1,8,7) stage weighted by `κ_G = Σ_h‖dK^h‖²/‖Σ_h dK^h‖² ≈ 1` for independent heads.
- 'bf16sum' costs **+118% / +52%**.
- Keep the head sum inside the binary32 accumulator, as alg-i's kernel does.

### 2.3 lse, C vs C2, and ds

- Variant C's lse error, up to v8, raises dV error by 4–5% on gauss data (1.62e-3 → 1.70e-3).
- C2 gets C's forward benefit without this cost. **Use C2**: two rowsums per tile (binary32 p for lse, rounded P̂ for the normaliser), which adds BN adds per row per tile.
- `ds_h = −Σ_t p_sink,t D_t` is a G-vector with heavy cancellation. Its relative error ranges 8e-4 – 9e-3, and the σ-model ratio fluctuates between 0.40 and 1.71: a χ² with 4 degrees of freedom. Use λ = 4 for it (§3).

## 3. Recommended "tight (1,8,7) relative-L2 parity" threshold (deliverable 2)

### 3.1 Why the deterministic bounds are not the test threshold

On random data the realised errors are 12–50× below the normwise value of the componentwise bounds (forward `‖err‖/‖B‖` = 0.02–0.08). The reason is that the (1,8,7) rounding errors of P and dS cancel like a random walk.

The bounds stay necessary: they are attained (0.89) by advF/advC, and they are what certifies the kernel. But a test that uses them can miss bugs up to ~20× the noise level.

The right tool is the probabilistic rounding model, in the style of Higham–Mary 2019 and Connolly–Higham–Mary 2021:
- the RNE errors of the (1,8,7) casts of P (forward PV), P (dV), dS (dQ/dK) and of the stored O (inside D_t) are independent and mean zero;
- each has per-entry variance `vrel(x) = (ulp8(x)/x)²/12`, and 0 when x is representable.

A first-order expansion of Theorems F1/B then gives, with exact binary64 quantities on the right:

    E‖ΔO‖²  ≈ Φ_O  = Σ_{t,j,d} p_tj² vrel(w_tj) v_jd²          (F;  C/C2: (v_jd − o_td)²),   w_tj = e^{S_tj − M_t}
    E‖ΔdV‖² ≈ Φ_dV = Σ_{h,t,j,d} p_tj² vrel(p_tj) dO_td²
    E‖ΔdQ‖² ≈ Φ_dQ = c² Σ_{h,t,j,i} dS_tj² vrel(dS_tj) k_ji²  +  c² Σ_{h,t} VD_t ‖k̄_t‖²
    E‖ΔdK‖² ≈ Φ_dK = c² Σ_{h,t,j,i} dS_tj² vrel(dS_tj) q_ti²  +  c² Σ_{h,t,j} p_tj² VD_t ‖q_t‖²
    E|Δds_h|² ≈ Σ_t p_sink,t² VD_t,      VD_t = Σ_d dO_td² [Σ_j p_tj² vrel(w_tj) v_jd² + o_td² vrel(o_td)·1(O stored (1,8,7))]

A (1,8,7)-stored output adds `Ω_X = Σ X² vrel(X)`. The binary32 accumulation and exp/log errors are dropped: they are ≤ 1e-6 relative here, against ≥ 1e-3.

**MODEL, VERIFIED.**

| check | measured / σ-model |
|---|---|
| O, dV, dK, dQ, seed 0 (`bwd_*.json`, all non-adversarial families, F/C/C2, both O storages; N = 1024 and the N = 4096 subsets) | O 0.79–1.00, dV 0.96–1.06, dK 0.92–1.22, dQ 0.94–1.02 |
| ds (G = 4 entries), same runs | 0.40–1.71 |
| `i1_threshold.py val` (`thr_*.json`): 64 runs, D ∈ {64/64, 128/128, 192/128, 512/512} × {gauss, peaked, shifted, outlier, sinkheavy} × seeds 1–3 at N = 1024, plus 128/128 at N = 2048 | O 0.82–1.01, dV 0.89–1.03, dK 0.80–1.10, dQ 0.82–1.02 (binary32 outputs); O 0.84–1.01, dV 0.95–1.02, dK 0.79–1.09, dQ 0.83–1.02 ((1,8,7) outputs); ds 0.21–1.61 |

The simpler constant-variance version (`σ8²` in place of vrel) over-predicts peaked and outlier forward errors by up to 3.6× (ratio 0.28). It is valid as an upper estimate (max ratio 1.03), but it is not tight.

### 3.2 The threshold

    τ_X = λ_X · √(Φ_X + Ω_X) / ‖X_oracle‖_F  +  64·u32,       λ_X = 2 for tensors (o, dQ, dK, dV),  λ_X = 4 for ds (≤ 64 entries)
    assert ‖X_kernel − X_oracle‖_F / ‖X_oracle‖_F ≤ τ_X          (inputs (1,8,7)-representable, oracle binary64 on the same values)

**Where the constants come from.**
- `λ = 2`. The worst measured σ-model ratio over all non-adversarial runs is 1.22 (dK, N = 4096 outlier). λ = 2 keeps a ≥ 1.6× margin, and still catches any defect that adds noise comparable to one extra (1,8,7) stage (√2× the error).
- `λ = 4` for ds, because a 4-entry error vector behaves like a χ²₄.
- The floor `64·u32` bounds `2·u32·√(D_QK + BN + N/BN)` (≤ 60 u32 for D_QK = 512, N ≤ 32768), the probabilistic binary32 accumulation level. It matters only for kernels with no (1,8,7) P/dS rounding (P32: measured 1e-7 – 1.6e-6).

**Implementation.** `prec_threshold.parity_thresholds(q, k, v, dO, sink, mask, o_stored_bf16=True, out_bf16=False, rowsum="fp32")` is a dense binary64 implementation, ~70 lines, for test shapes N ≤ 4096. It costs about 3× the dense oracle.

**VERIFIED** (`i1_tau_check.py`, `tau_*.json`). The kernel simulation was checked against `prec_threshold.parity_thresholds` on fresh seeds 4–5, 48 runs, D ∈ {64, 128, 192/128, 512}, all families:

| | o | dQ | dK | dV | ds |
|---|---|---|---|---|---|
| max measured/τ, non-adversarial (asserted ≤ 1) | 0.503 | 0.517 | 0.533 | 0.510 | 0.433 |

On adversarial data the σ-threshold is wrong by design: o reaches 9.8–11.3× τ, and dQ up to 1.07×.

**Closed form for i.i.d. zero-mean Gaussian test data** (as in `verify/test_thm_i1_*.py::problem`: no shared means, logit std ≤ 3, F rowsum, D_t from (1,8,7) O):

    τ = 2·σ8·√(a_X + n_out),   σ8 = 0.4246·u8 = 1.659e-3,   a_O = 1.05, a_dV = 1.1, a_dK = 2.2, a_dQ = 2.6,   n_out = 1 if X is stored in (1,8,7) else 0
    → binary32 outputs:  τ_O = 3.4e-3,  τ_dV = 3.5e-3,  τ_dK = 4.9e-3,  τ_dQ = 5.4e-3
      (1,8,7) outputs:   τ_O = 4.8e-3,  τ_dV = 4.8e-3,  τ_dK = 5.9e-3,  τ_dQ = 6.3e-3

The `a_X` values are the worst σ-model values `(pred_u/σ8)²` over gauss/peaked/sinkheavy, all seeds and all D, rounded up: O 1.02, dV 1.06–1.10, dK 2.11–2.17, dQ 2.23–2.59. The worst measured/τ over gauss/peaked/sinkheavy/nosink/band, all seeds and D is 0.47–0.51.
- The coordinator's current test numbers (`o 1.17e-3, dQ 1.66e-3, dK 1.65e-3, dV 1.60e-3`, binary32 outputs) sit at 0.31–0.46 of these thresholds.
- The current asserts `o < 2^-8` and `grads < 2^-6` are 1.15× (o) and 2.9–4.5× (grads) looser than τ.
- **The closed form is wrong for data with shared means or outlier channels** (shifted dQ 4.3e-2, outlier dQ 7e-3). Use the data-adaptive τ for those.

**Detection power** (`i1_threshold.py bugs`, one seed; measured error/τ_O16 with τ_O16 the data-adaptive threshold on the stored output):

| injected defect | gauss 512 | gauss 192/128 | peaked 192/128 | shifted 192/128 | sinkheavy 192/128 |
|---|---|---|---|---|---|
| none (correct kernel), error/τ | 0.50 | 0.50 | 0.49 | 0.50 | 0.50 |
| P cast by truncation (RZ) instead of RNE | 0.73 ✗ | 0.72 ✗ | 0.58 ✗ | 0.99 ✗ | 0.79 ✗ |
| P cast to 3 mantissa bits | 4.8 ✓ | 4.9 ✓ | 2.9 ✓ | 1.01 ✓ | 5.7 ✓ |
| accumulator not rescaled by α | 83 ✓ | 78 ✓ | 252 ✓ | 181 ✓ | 0.50 ✗ (the sink is always the max, so α ≡ 1) |
| causal mask j < t | 79 ✓ | 72 ✓ | 37 ✓ | 7.7 ✓ | 12.6 ✓ |
| sink dropped from ℓ | 41 ✓ | 44 ✓ | 15 ✓ | 18.5 ✓ | 419 ✓ |
| scale 1/√D_V instead of 1/√D_QK | n/a | 67 ✓ | 72 ✓ | 7.0 ✓ | 99 ✓ |

(`bugs_512_1024.json`, `bugs_192_1024_shifted-peaked.json`; the gauss/sinkheavy 192/128 rows come from `run_rest.log`, whose JSON file was overwritten. ✓ means detected (> 1); ✗ means missed. On shifted data the 3-bit cast is caught only marginally (1.01), because the error is dominated by the (1,8,7) output rounding there.)

**RZ is invisible to an L2 test.** It needs a second statistic, the **bias** `β_X = ⟨X_k − X_o, X_o⟩/‖X_o‖²`, with threshold `4·max|X_o|·√Φ_X/‖X_o‖² + u8²`. The `u8²` term covers RNE's own second-order relative bias, which was measured at −3e-6 on shifted data.
- VERIFIED (`bias_test.json`, O, 192/128): RNE `β` = −7.5e-8 / −3.0e-6 / 1.6e-6 against thresholds 1.4e-4 / 1.7e-5 / 4.9e-5 (gauss / shifted / peaked).
- RZ `β` = −1.66e-3 / −2.61e-3 / −4.2e-4, i.e. 8.6–154× over the threshold.

**Test-design notes.**
1. Make inputs representable, because operand rounding (Lemma F0) otherwise adds a u8-level logit error.
2. Test the sink with a large sink logit (s = 6). At s = 0 the sink holds ≈ 1/(1+Σe^S) ≈ 1e-3 of the mass, so dropping it changes o by less than the noise.
3. Keep at least one shared-mean case (K, V with common components) together with the data-adaptive τ. This is the case that exposes D_t handling.
4. Never use a σ-threshold on adversarial data (advF/advC break independence by design: error/τ_O = 9.8–11.3). Use Theorem F1 there.

## 4. Folding 1/√D_QK into the (1,8,7) Q operand (alg-i `fold_scale=True`) — VERIFIED

`Q' = rn(Q·ĉ)` is exact only when `ĉ` is a power of two, i.e. D_QK ∈ {64, 256, 1024}. For D_QK ∈ {128, 192, 512} it re-rounds every q entry. This is a common logit perturbation `|ΔS_tj| ≤ v8·cA_tj` (Lemma F0): a u8-level term in κ, compared with the u32-level term when S is scaled in binary32.

| D_QK/D_V | data | fold exact? | rel o (binary32) | rel Ô (bf16) | max abs Δlse | rel dQ | rel dK | rel dV |
|---|---|---|---|---|---|---|---|---|
| 64/64 | gauss | yes (ĉ = 2^-3) | 1.26e-3 → 1.26e-3 | 2.08e-3 → 2.08e-3 | 6.1e-7 → 6.1e-7 | 1.87e-3 → 1.87e-3 | 1.83e-3 → 1.83e-3 | 1.66e-3 → 1.66e-3 |
| 128/128 | gauss | no | 1.29e-3 → 1.98e-3 | 2.10e-3 → 2.58e-3 | 5.8e-7 → **2.5e-3** | 1.79e-3 → 2.33e-3 | 1.78e-3 → 2.84e-3 | 1.67e-3 → 2.24e-3 |
| 128/128 | peaked | no | 6.22e-4 → 3.10e-3 | 1.77e-3 → 3.52e-3 | 3.2e-6 → **1.5e-2** | 2.58e-3 → 4.17e-3 | 2.44e-3 → 4.45e-3 | 1.63e-3 → 3.45e-3 |
| 192/128 | gauss | no | 1.22e-3 → 1.91e-3 | 2.06e-3 → 2.53e-3 | 5.6e-7 → 4.1e-3 | 1.81e-3 → 2.29e-3 | 1.78e-3 → 2.82e-3 | 1.67e-3 → 2.24e-3 |
| 192/128 | peaked | no | 6.25e-4 → 3.08e-3 | 1.77e-3 → 3.50e-3 | 3.0e-6 → 1.3e-2 | 2.41e-3 → 4.16e-3 | 2.33e-3 → 4.46e-3 | 1.64e-3 → 3.44e-3 |
| 512/512 | gauss | no | 1.28e-3 → 2.00e-3 | 2.10e-3 → 2.60e-3 | 5.8e-7 → 3.2e-3 | 1.74e-3 → 2.34e-3 | 1.74e-3 → 2.88e-3 | 1.68e-3 → 2.29e-3 |
| 512/512 | peaked | no | 6.32e-4 → 3.13e-3 | 1.78e-3 → 3.54e-3 | 2.5e-6 → 1.3e-2 | 2.43e-3 → 4.15e-3 | 2.40e-3 → 4.45e-3 | 1.61e-3 → 3.47e-3 |

(`i1_fold.py`, seed 5, N = 1024, G = 4, sink 0. Each cell is scale-S-in-binary32 → fold-into-Q.)

Effect of folding when it is not exact:
- Output error +53–57% (gauss) and 4.9–5.0× (peaked).
- lse error ×4200–7300: from binary32 level to v8 level.
- dK +58–91%, dV +34–112%.

**Recommendation.** Keep the scale in binary32: scale S, or fold `ĉ·log2 e` into the binary32 exp2 argument. Fold into Q only when D_QK is a power of 4.

## 5. I2: packed (CSR) vs padded — bitwise equalities and the size of the rest

### Theorem I2-A (bitwise packed ≡ per-row) — PROVED

**Conditions.** A token's result is bitwise identical (up to the sign of zeros) between the packed evaluation and the per-row evaluation if all of the following hold:
- (a) the sequence of IEEE operations that has a non-zero operand coming from the token's own segment is the same in both evaluations, with the same operands in the same order;
- (b) every other operation in either evaluation is an exact-zero update, with all values finite:
  - `x + (±0) = x`;
  - `fl(α·x)` with `α = exp(0) = 1`;
  - `0·finite = ±0`;
  - masked logits are set by select to −∞, so `exp(−∞) = 0`.

*Proof.* Take the two operation sequences of a token. Delete the exact-zero updates from both; this changes no value. What remains is identical by (a). ∎

**Consequences** (the three operators, finite inputs):

**(ii) Short conv (K = 4), any packing.**
- `v_t = cb + Σ_k [seg_t = seg_{t−k}] w_k x_{t−k}` uses the same k-order per token. In the per-row run, out-of-row taps multiply the zero initial window (w·0 = ±0). In the packed run they are masked (+0).
- The same holds for x̄, whose padding cotangents are 0.
- **Bitwise: y, v, x̄.**
- **Not bitwise: w̄, b̄ias̄.** These are token reductions, so the partition changes. PROVED: `|w̄_packed − w̄_padded| ≤ (γ_{d1} + γ_{d2})·Σ_t |v̄_t x_{t−k}|`, where d1 and d2 are the two reduction depths.

**(i) Attention.**
- Segment-anchored tiles (FlashAttention-varlen, alg-i `tiling='segment'`) never straddle a segment. Equivalently, the packing aligns every segment start to lcm(BM, BN) = 128.
- In both cases each token's rows and columns occupy the same in-tile positions as in the per-row run. Slots past the segment end are masked (causal in the per-row run, segment mask or zero-fill in the packed run).
- This requires deterministic cross-tile reductions (no fp32 atomics for dQ) and finite padding values.
- **Bitwise: o, lse, dQ, dK, dV.**
- **Not bitwise: ds_h** (a token reduction).
- **Absolute tiling (tiles at multiples of 128 of the packed position) is not bitwise.**
  1. The key-block partition changes, so the running max at the time each key is processed changes. Then `p̃ = e^{S̃ − m}` changes by a non-power-of-two factor, and its (1,8,7) rounding δ_j is effectively re-drawn. The difference is O(u8), not O(u32).
  2. In the backward, `P = e^{S̃ − lse}` differs only at the u32 level through lse. But `D_t = dO·Ô` inherits the O(u8) forward difference.
- PROVED: `|o_abs − o_anch| ≤ B^{F1}_abs + B^{F1}_anch`, because Theorem F1 holds for any partition. MODEL: `E‖Δ‖² ≤ 2Φ_O` (independent re-draws).

**(iii) Chunked scan (chunk 128).**
- If every segment start is a multiple of 128 (chunk-aligned packing), each chunk holds one segment plus zero-filled tail tokens (x = B = C = ȳ = 0, any finite dt).
- The tail affects only positions after the segment end, plus the outgoing state and costate. Those are multiplied by the exact reset factors `d = 0`, `δ = 0` of the next segment's chunk.
- **Bitwise: y and the per-token gradients (x, dt, B, C)**, provided the per-row run uses the same convention at its first token as a packed segment start (no decay: `a = 0` there).
  - a8 as shipped applies `a_0 = Δ_0·A` at t = 0, so it violates condition (a) in the first chunk of every later segment.
  - With `reset[0] = (h0 is None)` the theorem applies. This is exact, because with `h0 = 0` the first decay multiplies a zero state.
- **Not bitwise:** the reductions `A_log`, `dt_bias`, `D`.
- **Unaligned packing is not bitwise, even in binary64**, because the chunk boundaries move.

**VERIFIED** (`i2_packed.py`, seed 0; `i2_*.json`):
- B = 8 rows for conv, 4 for attention and scan; Tmax = 1024; lengths [902, 1024, 623, 425], so segment offsets mod 128 = [0, 6, 6, 117].
- Conv: C = 2048. Attention: G = 4, BN = BM = 128, sink 0, binary32 outputs. Scan: H = 4, P = 32, N_state = 32.
- 'aligned' = every segment start at a multiple of 128, which equals segment-anchored tiling.

| operator | output | packing | equal values / bits | rel. difference packed vs per-row | rel. error vs binary64 (scale) |
|---|---|---|---|---|---|
| conv K=4 (binary32 and bf16-valued data) | y, x̄ | any | yes / yes | 0 | — |
| conv | w̄, b̄ias̄ | any | no | 3.3e-7, 3.4e-7 (diff ≤ 0.80·u32·Σ\|v̄x\|) | 2.9e-7 – 3.0e-7 |
| attention 128/128 and 192/128 | o, lse, dQ, dK, dV | aligned (= anchored) | yes / yes | 0 | o 1.23e-3 / 1.25e-3 |
| attention 128/128 | o / lse / dQ / dK / dV | absolute tiles, unaligned | no (37% / 0% / 39% / 31% / 35% of rows bitwise) | 3.0e-4 / 1.9e-8 / 4.9e-4 / 4.6e-4 / 5.8e-6 | o 1.22e-3 |
| attention 192/128 | same | absolute tiles, unaligned | no (37% / 0% / 39% / 31% / 35%) | 3.1e-4 / 1.9e-8 / 4.1e-4 / 4.1e-4 / 1.1e-5 | o 1.24e-3 |
| scan, a8 as shipped (`reset[0] = False`) | y / x̄ … | aligned | y bitwise in bf16x1; x̄ 1 row off; bf16x2 and fp64 differ in the first chunk of each later segment (≤ 4e-9 rel) | bf16x1 y 0, x̄ 5.9e-11; bf16x2 4.2e-9; fp64 1.6e-16 | 1.6e-3 (bf16x1) |
| scan, `reset[0] = True` (copy `a8_reset0.py`) | y, x̄, dt̄, B̄, C̄ | aligned | **yes / yes in fp64, bf16x1 and bf16x2** | 0 (A_log, dt_bias reductions: 1e-15) | — |
| scan | y / x̄ / B̄ | unaligned | no | bf16x1 2.9e-4 / 2.8e-4 / 3.0e-4; bf16x2 4.6e-7 / 4.1e-7 / 4.6e-7; fp64 8e-16 | bf16x1 1.6e-3; bf16x2 2.4e-6 |

**Scan finding (actionable for a8).**
- The shipped a8 applies the decay `a_0 = Δ_0·A` at the first token of a row. Algebraically that decay multiplies the zero initial state, but it shifts the in-chunk binary32 cumsum. A packed segment start instead has `a = 0` (reset).
- With chunk-aligned packing, the *only* remaining packed/per-row difference is this convention. Setting `reset[0] = (h0 is None)` makes the two bitwise equal in all three engines.
- This is exact in exact arithmetic: with `h0 = 0`, `a_0` has no effect and zero gradient.

**Size of the non-bitwise parts.**
- Unaligned (absolute-tile) attention differs by 0.25×–0.4× its own error against binary64: 3e-4 against 1.2e-3. Only the rows whose running-max history or key-block grouping changed contribute. 63% of the o rows differ.
- The unaligned bf16x1 scan differs by 0.18× its error (2.9e-4 against 1.6e-3).
- Parameter-gradient reductions differ at 3e-7 (binary32 conv w̄), within the PROVED γ bound.

### 5.1 Practical rule

- Run attention with segment-anchored tiles. This is free: no extra tokens, the same tile count up to ≤ 1 partial tile per segment and side.
- Optionally pack with 128-aligned segment starts. Then the scan is bitwise too. The cost is ≤ 127 zero tokens per segment: mean waste 63.5/L̄, which is 6.2% at L̄ = 1024.
- The only non-bitwise outputs that remain are the parameter-gradient reductions (conv w̄/b̄, scan A_log/D/dt_bias, sink ds). Their differences are bounded by the reduction γ's above, and measured at the 1e-7 – 1e-6 level.

## 6. Actionable recommendations for the I1 kernel (alg-i / impl)

1. **Keep the standard pieces; they are already correct and cost-free:**
   - S scaled in binary32;
   - P rounded to (1,8,7) before PV;
   - the GQA head sum in the binary32 accumulator;
   - a deterministic dQ (no atomics).

   The forward error is set by the P cast (Corollary F2). All binary32 effects, including 4 QK slices, up to 256 key blocks and up to 255 rescales, are ≤ 0.17·u8 in the worst case (unit-variance data, D = 512, N = 32768) and ≈ 1e-7 measured.
2. **Add the rank-1 defect correction to the dQ epilogue (§2.1 option 3).** One binary32 rowsum of `rn(dS)` per tile plus `dQ_t −= ĉ·(rowsum_t − E_t)·μ_K`.
   - `E_t = p_sink,t D_t + (1 − p_sink,t) dlse_t`. Keep the dlse term even though impl has no dlse input today.
   - Compute μ_K per segment for I2 bitwise equality.
   - On my shared-mean data it cuts the 24–27× dQ blow-up by 10×, to 2.4–2.8× the iid level. On alg-i's short-segment data it gives 2.8×.
   - Zero regression elsewhere, and no memory.
   - μ_K is the binary32 mean of the head's keys: one N×D_QK reduction, which can be fused into the forward K load.
3. **Use rowsum variant C2:**
   - normalise by `Σ rn(p̃)`;
   - keep a second binary32 rowsum for lse (BN adds per row per tile).

   Never take lse from the rounded rowsum (variant C): its lse error is v8, attained at 0.894.
4. **When V and/or Q carry shared means and dK accuracy matters**, keep o in binary32 for `D_t` (or a (1,8,7) residual `rn(o − rn(o))`). The cost is +2 bytes per O element.
   - This fixes dK: 5.3e-3 → 1.7e-3 – 1.9e-3 on shifted data.
   - Together with C2 and dc it brings dQ to 1.26e-3.
   - Guard (heuristic from the σ-model, CONJECTURED as a rule of thumb): enable it when `n_eff·(μ_V/σ_V)²·‖μ_Q‖²/‖q‖² ≥ 1`. Below that, the dK amplification is ≤ √2.
   - The exact test is `Φ_D(dK) ≥ Φ_dS(dK)`, computable with `prec_threshold.py` on a calibration batch.
5. **Do not fold 1/√D_QK into the (1,8,7) Q** unless D_QK ∈ {64, 256}: output error +53% to 5×, lse error ×4200–7300.
6. **Tests:**
   - replace `o < 2^-8`, `grads < 2^-6` by τ_X of §3.2 (data-adaptive, `prec_threshold.py`), or by the closed form for iid data;
   - add the bias statistic for P-cast rounding mode;
   - add one shared-mean case and one large-sink case;
   - keep `fp64 < 1e-11` as is.
7. **I2:**
   - segment-anchored tiles make attention bitwise per-row (forward and dQ/dK/dV);
   - for a bitwise scan, pack with 128-aligned segment starts and set `reset[0] = (h0 is None)` in a8;
   - conv is bitwise as is;
   - only the parameter-gradient reductions (w̄, b̄, A_log, D, dt_bias, ds) differ, within γ.

## 7. Files

All files are in `/workspace/claude-work/scratch/coord1/prec-i/`.

| file | purpose |
|---|---|
| `common.py` | constants (u8, v8, u32, u_e, u_l, σ8), `rn`, `vrel`, γ, ratio, data families |
| `kern.py` | bit-level simulator of the I1 kernel numerics (forward variants F/C/C2/P32; deterministic backward; GQA modes fp32/head16/bf16sum; kc/dc dQ; segment mask; scale override) and the binary64 oracle |
| `bounds.py` | Theorem F1 / Lemma W / Theorem L bounds, evaluated in binary64 |
| `i1_forward.py` → `fwd_*.json`, `run_fwd.log` | forward bound check (asserted), rel L2, P-rounding, lse; adversarial constructions advF/advC |
| `i1_backward.py` → `bwd_*.json`, `run_bwd.log`, `run_dc.log` | Theorems D/B (asserted), σ-model, D_t amplification, C/C2, kc/dc, GQA reductions |
| `i1_threshold.py` → `thr_*.json`, `bugs_*.json` | σ-model validation over seeds/D/families; injected-bug detection |
| `prec_threshold.py` | **drop-in** `parity_thresholds(...)`: τ for o, dQ, dK, dV, ds from the binary64 oracle |
| `i1_tau_check.py` → `tau_*.json` | asserts measured ≤ τ on fresh seeds (max 0.533) |
| `i1_fold.py` → `fold_*.json` | fold-scale study |
| `i2_packed.py` → `i2_*.json`; `a8_reset0.py`, `dbg_scan.py`, `i2_scan_reset0_*.json` | I2 bitwise checks; a8 copy with `reset[0] = True` |
| `bias_test.json` | bias statistic (RNE vs RZ) |
| `check_dlse_identity.py` | binary64 check of `Σ_j dS_tj = p_sink D_t + (1 − p_sink) dlse_t` |
| `run_fwd.sh`, `run_bwd.sh`, `run_rest.sh`, `run_dc.sh` | the exact command sequences (`OMP_NUM_THREADS=1`; every invocation < 60 s) |
| `make_tables.py`, `agg_*.py` | rebuild the tables of this report from the JSON |
