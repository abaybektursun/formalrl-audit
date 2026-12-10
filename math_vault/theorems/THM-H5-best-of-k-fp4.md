# THM-H5 — Per-block best-of-K FP4 encoding (rotation × grid × scale rule) with a never-worse guard

**Problem:** H5 (Track H, priority 1). **Coordinator:** math-swarm-4-combinatorial-unification. **Status:** DRAFT.
**Sources:** `notes/coord-4/h5_theory.md` (h5-theorist; quadrature, §6 IF4/SFP4 harness),
`notes/coord-4/literature/prior_art_w4_G4_H5.md`, `kills/KILL-H5-1..4-*.md`.
**Impl:** `impl/h5_best_of_k_fp4.py` (246 lines). **Test:** `verify/test_thm_h5_best_of_k_fp4.py` (24 tests, about 4 s).
**Bench:** `benchmarks/h5_best_of_k/RESULTS.md` (from `run_bench.py` → `results.json` → `render_md.py`, 64 seeds, 239 s).

## 0. Actionable summary

1. **Weight-only and KV-cache paths: use `TWO_BIT` = {none, RHT₁} × {E2M1, INT4·6/7} × {amax/6, amax/4}.**
   It costs 2 side bits per block (+0.125 bit/elem at b = 16, +0.0625 at b = 32). Measured relMSE against four-over-six:
   * Gaussian: 0.655× (exact scale), 0.663× (E4M3 scale);
   * t3 / t5 / Laplace: 0.64 / 0.68 / 0.68×;
   * outlier tensors: 0.42–0.73×;
   * against IF4: 0.81× on Gaussian, 0.66–0.70× on heavy tails.
   Decoding costs one inverse FWHT₁₆ per rotated block (64 add/sub) and one grid LUT gather.
2. **W4A4 tensor-core GEMM: use `IF4_46` = {E2M1, INT4} × {amax/6, amax/4}.** This is 1 side bit, free in the E4M3 scale sign bit, and does not rotate.
   * Gaussian: 0.78×. Heavy tails: 0.87–0.95×.
   * Rotating a weight block would force a second, rotated copy of the activation block, so no rotation here.
3. **Guard.** Every shipped set contains `none/a6` and `none/a4`, and selection uses the true error at the *stored, rounded* scale.
   * The result is never worse than plain amax or four-over-six, per block and per tensor, for every n (Theorem 1).
   * A proxy selector breaks this guarantee (KILL-H5-3).
   * `choose_K(b, budget)` picks the cheapest set that meets the target within a side-bit budget.
4. **Target verdict** (≥ 20% below four-over-six at ≤ 0.25 extra bit/elem): **met by `TWO_BIT` at 0.125 bit/elem on every non-degenerate input tested** (§5).
   * That includes the 8-channel ×100 outlier tensor: 0.729×.
   * The E2M1-only 4-rotation set `EXT8` misses there (0.889×, the "11%" in h5_theory §2).
   * No set meets the target on *every* distribution. Spike blocks (1, 2⁻⁶, 0, …) gain exactly 0% for all 20 candidates (KILL-H5-1).

## 1. Encoder and decoder

Block x ∈ ℝᵇ, b ∈ {16, 32}. Each candidate c = (t, g, r) is made of three parts:
* a transform R_t ∈ {I, H_b D₁/√b, H_b D₂/√b, H_b D₃/√b}. These use Sylvester H_b and fixed sign masks D_k, with every D_i ⊕ D_j bent (b = 16) or plateaued (b = 32);
* a grid G_g. G_FP = E2M1 {0, ½, 1, 3/2, 2, 3, 4, 6}. G_INT = {0, 1, …, 7}·6/7, which is IF4's INT4; both top out at 6;
* a scale rule r ∈ {amax/6, amax/4, 2^⌈log₂(amax/6)⌉}.

```
y_c = R_t x,  s_c = fl_fmt(rule_r(max_i |y_c,i|))     (fmt ∈ {fp32, (1,8,7), E4M3}; s = 1 if amax = 0)
q_c = sign(y_c) · RN_{G_g}(|y_c| / s_c)              (nearest, ties to even index, saturate at 6)
err_c = ‖x − R_tᵀ (s_c q_c)‖²                        (= ‖y_c − s_c q_c‖² by Parseval when n % b = 0)
c* = first argmin_c err_c ;  store (codes(q_c*), s_c*, class(c*))
decode: x̂ = R_tᵀ (s · G_g[code]),  (t, g) = class
```

**Side-bit accounting (KILL-H5-4).** The decoder reads the scale *value* and never the rule that produced it. A block therefore stores only its (t, g) class:
`side_bits = ⌈log₂ #{(t, g)}⌉` per block, not ⌈log₂ K⌉.

| set | K | (t, g) classes | side bits/block | bit/elem b = 16 (E4M3 scale) |
|---|---|---|---|---|
| plain amax {N6} | 1 | 1 | 0 | 4.5 |
| four-over-six {N6, N4} | 2 | 1 | 0 | 4.5 |
| IF4 {N6, N_i6} / IF4_46 {N6, N4, N_i6, N_i4} | 2 / 4 | 2 | 1 | 4.5625 (free in the scale sign bit) |
| ROT1_46 {I, RHT₁} × {6, 4} | 4 | 2 | 1 | 4.5625 |
| **TWO_BIT** {I, RHT₁} × {FP, INT} × {6, 4} | 8 | 4 | **2** | **4.625** |
| EXT8 {I, RHT₁₋₃} × {6, 4} | 8 | 4 | 2 | 4.625 |
| THREE_BIT {I, RHT₁₋₃} × {FP, INT} × {6, 4} | 16 | 8 | 3 | 4.6875 |

The test `test_kill_h5_4_scale_rule_costs_zero_side_bits` collapses each selector to its class representative and checks that the decode is bit-identical.
The rotation bit alone is a fair coin on Gaussian data: P = ½ ± 4σ (tested). It is therefore incompressible (KILL-H5-4).

## 2. Theorem 1 (never worse) and proof

**Theorem 1.** Let C be any candidate set and C₀ ⊆ C. Assume:
* the encoder evaluates err_c exactly as the decoder reconstructs it, including the stored, rounded scale s_c and the padding mask;
* it keeps the first minimum.

Then err_{c*}(x_B) ≤ min_{c∈C₀} err_c(x_B) for every block B. Hence Σ_B err_{c*} ≤ min_{c∈C₀} Σ_B err_c for every tensor and every n.
With C₀ = {none/a6} this is "never worse than plain amax". With C₀ = {none/a6, none/a4} it is "never worse than four-over-six".
With C₀ = IF4 it is "never worse than IF4".

*Proof.* c* minimises err over C ⊇ C₀ by definition, so err_{c*} ≤ err_c for every c ∈ C₀. Summing over blocks
preserves the inequality, and Σ_B min_{c∈C₀} err_c ≤ min_{c∈C₀} Σ_B err_c. Ties do not matter because only the minimum value is
used. Two cases need care.
* *Ragged tail:* err_c is measured on the valid entries only, so the inequality holds for exactly what the decoder returns.
* *Floating point:* err_c is the fp64 error of the emitted reconstruction itself, not the Parseval identity, on the padded tail
  path. On full blocks, the Parseval form deviates by ≤ γ_{log₂b+1}‖x‖². ∎

**Where it fails** (KILL-H5-3), with both cases reproduced on the impl in `test_kill_h5_3_*`:
* *selection at the unrounded scale, with the E4M3 scale stored afterwards:* 5.9% of Gaussian blocks end up worse than amax/6, the worst by 2.45×;
* *the proxy "rotate iff amax drops":* tensor MSE ×4.6 on spike-plus-noise blocks.

## 3. Gaussian constants (b = 16; ×10⁻³ relMSE; 2¹⁹ blocks × 2^U, s.e. ≈ 0.003)

| set | exact scale (impl MC) | theorist | E4M3 scale (impl MC) | theorist §6 |
|---|---|---|---|---|
| plain amax | 8.865 | 8.8631 (quadrature) | 9.057 | 9.05 |
| four-over-six | 7.395 | **7.3969561 (quadrature)** | 7.563 | 7.57 |
| IF4 | 5.966 | – | 6.159 | 6.16 (paper: 6.2) |
| IF4_46 | 5.776 | – | 5.969 | 5.97 (FP6, FP4, INT6) |
| ROT1_46 | 6.107 | 6.111 | 6.276 | 6.29 |
| **TWO_BIT** | **4.852** | – | **5.013** | 5.02 |
| EXT8 | 5.128 | 5.131 | 5.300 | 5.30 |
| THREE_BIT | 4.156 | – | 4.295 | 4.30 |

All entries agree with the theorist to within about 2 s.e. Four-over-six at b = 32 is 9.261e-3, against 9.2667664e-3 by quadrature.
* Exact facts (h5_theory §1a): every rotation candidate taken alone has the unrotated Gaussian constant, so the whole gain comes from the per-block minimum.
* The relative errors of distinct MUB candidates are uncorrelated (ρ ≈ 0), so the gain ≈ CV(r)·e_K.
* An INT/FP flag is less correlated with the rotation flag than a 3rd or 4th rotation is. That is why TWO_BIT (4.85) beats EXT8 (5.13) at the same 2 bits.

## 4. Comparison at equal side bits (b = 16, ratio to four-over-six in the same scale format)

| rule | side bits | Gaussian | t5 | t3 | Laplace | 8 ch ×100 | source |
|---|---|---|---|---|---|---|---|
| NVFP4 amax/6 (E4M3) | 0 | 1.197 | 1.131 | 1.091 | 1.134 | 1.250 | impl |
| four-over-six | 0 | 1 | 1 | 1 | 1 | 1 | impl |
| IF4 (E4M3) | 1 | 0.814 | 0.907 | 0.955 | 0.921 | 1.17 | impl |
| IF4_46 (E4M3) | 1 | 0.788 | 0.881 | 0.932 | 0.893 | 0.944 | impl |
| ROT1_46 (E4M3) | 1 | 0.829 | 0.835 | 0.835 | 0.828 | 0.943 | impl |
| SFP4 + 4/6 | 2 | 0.88 | 0.89 | 0.92 | 0.89 | – | h5_theory §6 (scale-bit loss not modelled) |
| EXT8 (E4M3) | 2 | 0.698 | 0.710 | 0.712 | 0.701 | 0.898 | impl |
| **TWO_BIT (E4M3)** | **2** | **0.661** | **0.680** | **0.631** | **0.683** | **0.724** | impl |
| THREE_BIT (E4M3) | 3 | 0.566 | 0.569 | 0.520 | 0.564 | 0.666 | impl |
| b = 8 four-over-six (+0.5 bit/elem) | – | 0.705 | – | ≈ 0.61 | – | – | h5_theory §1c; t3 from KILL-H5-2 (other harness) |

* TWO_BIT (4.625 bit/elem) beats b = 8 four-over-six (5.0 bit/elem) on Gaussian data, 4.85 against 5.21e-3, while using 0.375 bit/elem less.
* On t3, b = 8 is still slightly better per tensor (≈ 0.61 against 0.63), but it costs 3× the extra bits.
* KILL-H5-2 (halving b wins in absolute MSE) applies to the rotation×scale-only best-of-4, and partly still to TWO_BIT on heavy tails.

## 5. Verdict on the target (≥ 20% vs four-over-six at ≤ 0.25 extra bit/elem)

**Met, by TWO_BIT at 0.125 bit/elem (b = 16) and 0.0625 bit/elem (b = 32).** The numbers below are TWO_BIT/four-over-six from `RESULTS.md`, with fp64 scale. With E4M3 scale they are within ±0.03 on dense and outlier inputs; sparse 5% is 0.50 / 0.49.

| input | b = 16 | b = 32 |
|---|---|---|
| Gaussian, at n = 1024 / 4096 / 32768 | 0.654 / 0.658 / 0.656 | 0.739 / 0.735 / 0.737 |
| t3 / t5 / Laplace | 0.637 / 0.678 / 0.680 | 0.61 / 0.72 / 0.72 |
| outlier channels, 1% ×50 / 1% ×20 / **8 ch ×100** | 0.51–0.54 / 0.42 / **0.729** | 0.39 / 0.31 / 0.62 |
| lognormal channel scales / sparse 5% | 0.60 / 0.32 | 0.52 / 0.43 |
| sparse_k16 / sparse_1pct | 0.15–0.33 | 0.16–0.35 |
| on_grid / const_mag | 0/0 (exact for every set) | 0/0 |
| spike (1, 2⁻⁶, 0, …), KILL-H5-1 | **1.000 (0%) for every set** | 1.000 |

* **The worst dense case is 0.738× (b = 32 Gaussian), a 26% reduction.** The worst structured case is 0.729× (8 ch ×100, b = 16).
* The theorist's "−11% on 8 ch ×100" is correct for the E2M1-only EXT8 (0.889×, reproduced). Swapping two rotations for the INT grid fixes it.
* On Gaussian data alone, 1 bit is already enough: IF4_46 gives 0.781×. `choose_K(16, 1/16, robust=False)` returns it.
* The robust guard needs 2 bits: `choose_K(16, 2/16) == TWO_BIT`, which is tested.
* The ratio at n = 1024 equals the ratio at n = 32768, so there is **zero regression at n = 1024**, per block and by construction.

## 6. Cost and tile schedule

| b = 16, E4M3 scale | enc ops/elem | dec ops/elem | bit/elem | bytes, n = 1024 / 2048 / 4096 / 8192 / 16384 / 32768 |
|---|---|---|---|---|
| plain amax | 6.1 | 2 | 4.5 | 576 / 1152 / 2304 / 4608 / 9216 / 18432 |
| four-over-six | 21.3 | 2 | 4.5 | 576 / 1152 / 2304 / 4608 / 9216 / 18432 |
| IF4_46 | 41.7 | 2 | 4.5625 | 584 / 1168 / 2336 / 4672 / 9344 / 18688 |
| **TWO_BIT** | **89.4** | **9** | **4.625** | **592 / 1184 / 2368 / 4736 / 9472 / 18944** |
| EXT8 | 103.2 | 9 | 4.625 | 592 / 1184 / 2368 / 4736 / 9472 / 18944 |
| THREE_BIT | 184.8 | 9 | 4.6875 | 600 / 1200 / 2400 / 4800 / 9600 / 19200 |

* At b = 32, TWO_BIT costs 89.7 encode ops and 10 decode ops per element at 4.3125 bit/elem: 552 B at n = 1024, up to 17664 B at n = 32768.
* Storage overhead against plain amax is +2.8% at b = 16 and +1.5% at b = 32, for every n.
* The encoder does about 4.2× the work of four-over-six. It is meant for offline weights and for online KV writes inside a tile.

**Tile loop** (`encode`): T = 256 blocks per tile, a static loop over the K candidates, and a branch-free running argmin (`np.where`).
* fp32 working set: 4·T·b·(1 + #rot) + 2·T·b + 24·T bytes.
* TWO_BIT: 46 KiB at b = 16 and 86 KiB at b = 32. THREE_BIT at b = 32: 150 KiB. All are ≤ 192 KiB.
* The decoder computes one shared inverse FWHT per tile and selects per block. Unrotated blocks skip it with a select, so there is no host sync.

## 7. Verification (`verify/test_thm_h5_best_of_k_fp4.py`, 24 tests, about 4 s)

* **Oracle parity.** A naive binary64 oracle built from the H2 reference, plus an independent INT4 and E4M3 rounding, is checked over 6 distributions × b ∈ {16, 32} × divisible and non-divisible n × 8 candidate sets.
  * The chosen error is ≤ the oracle minimum, both per block and per tensor.
  * For the same pick, the reconstruction agrees to < 1e-11. Exact INT-grid RN ties, such as v = 27/7 on (1,8,7) inputs, are accepted only when the block error is equal.
* **E4M3 scales.** `_scale(·, "e4m3")` equals the independent 4-significant-bit RNE.
* **(1,8,7).** Inputs and 2-byte (1,8,7) scales give exact oracle parity and L₂ parity of 1–2% against the binary64 path.
* **Kills.**
  * H5-1: spike blocks gain 0% for all 20 candidates, exactly.
  * H5-3: the rounded-scale selection is never worse; the unrounded-scale proxy is worse on more than 2% of blocks and by up to 1.5×; the amax proxy gives ×1.5 or more on the tensor.
  * H5-4: class-collapsed decode is bit-identical, and the rotation bit is a fair coin.
* **IF4 baseline.** The Gaussian E4M3 constants 7.57 / 6.16 / 6.29 / 5.02 e-3 are matched within 3%. TWO_BIT ≤ IF4 per block on t3, outlier and 2^±40 inputs.
* **Verdict test.** TWO_BIT is below 0.80× on Gaussian, t3 and outlier data, and below 0.78× on 8 ch ×100 in both scale formats. EXT8 is above 0.85× there.

## 8. Prior art (`notes/coord-4/literature/prior_art_w4_G4_H5.md`)

* **Per-block grid selection by MSE is known:**
  * BlockDialect (arXiv 2501.01144) uses 16 dialects with a 4-bit id per 32-block;
  * LO-BCQ (2502.05376) uses learned codebooks;
  * IF4 (2603.28765) is the FP/INT flag in the scale sign bit, Gaussian 6.2e-3;
  * Grid Games / SFP4 (2605.12327) uses E2M1 ± ½ grids;
  * MixFP4 (2605.31035) and RaZeR (2501.04052) are related.
* **The free scale choice** is Four Over Six (2512.02010). It needs a tensor scale with 256 in place of 448.
* **New here:**
  * the per-block {identity, block-RHT} flag (not found in prior work);
  * its composition with the IF4 grid flag into TWO_BIT;
  * MUB sign masks;
  * the never-worse theorem at the stored scale;
  * the exact Gaussian quadrature for four-over-six.
* Grid Games Thm 1 (per-block selection gains vanish as b → ∞) agrees with the CV(r) ~ b^{-1/2} model: the gains at b = 32 are smaller than at b = 16.

## 9. Kills

| id | claim killed | survives as |
|---|---|---|
| KILL-H5-1 | best-of-4 is ≥ 20% better on every distribution | spike blocks give 0% for every set. Gaussian rotation×scale best-of-4 gives 17.4%; TWO_BIT gives 34% |
| KILL-H5-2 | best-of-4 at +0.125 bit beats b = 8 | b = 8 four-over-six wins in absolute MSE against rotation×scale K = 4. TWO_BIT beats b = 8 on Gaussian (4.85 against 5.21e-3) at 0.375 fewer bits; per bit, best-of-K always wins |
| KILL-H5-3 | adding candidates never hurts, under any selector | true only for true-error selection at the stored scale (Theorem 1) |
| KILL-H5-4 | selector entropy < log₂ K | rotation bits are incompressible on Gaussian data. Scale-rule bits cost 0, which is why side bits = log₂ #(t, g) |

## 10. Open

* Real LLM weight and KV tensors were not tested; the synthetic outlier, lognormal and sparse tensors stand in for them.
* The E4M3 exponent range is not modelled; the fp32 tensor scale is assumed to handle it.
* No closed form exists for E min over ≥ 2 rotations; those values are MC.
* A compiled fp32 kernel was not written. The numpy reference runs at 318 ns/elem encode and 34 ns/elem decode for TWO_BIT, b = 16 (orientation only).
