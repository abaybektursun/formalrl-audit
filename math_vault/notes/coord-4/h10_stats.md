# H10: statistical quality of keyed stochastic-rounding noise

Scope: the counter-based noise `noise(seed, row, depth, col)` used for stochastic rounding (SR) of the (1,8,7) state tape.
Scripts are in `scratch/coord-4/h10-stats/`: `mixers.py` (known-answer tests pass for Philox4x32-10 and splitmix64), `battery.py`, `srq.py`, `targeted.py` and `verify_on_mixers.py`.
Checks that pytest can call are in `verify/h10_stats_checks.py`.

## Recommendation

**sm1: one splitmix64 finalizer round on an injective packed key, with k = 16.**

```
G = 0x9E3779B97F4A7C15
fmix64(z): z = (z ^ z>>30) * 0xBF58476D1CE4E5B9;  z = (z ^ z>>27) * 0x94D049BB133111EB;  return z ^ z>>31
seed_key = fmix64(seed*G + G)                  # scalar, once per step, on the host or in the kernel prologue
key      = row<<32 | depth<<16 | col           # assert row < 2^32, depth < 2^16, col < 2^16 (injective)
h        = fmix64(key + seed_key);  noise16 = h >> 48
SR:  out_bits = (x_f32_bits + noise16) & 0xFFFF0000      (finite x; matches verify/float_formats.sr_1_8_7)
```

Optional variant with 4 lanes: hash `key(row, depth, col>>2)` once and use `(h >> 16*(col&3)) & 0xFFFF`.
It passes every test below.
On a GPU it divides the hashing work by 4.
In NumPy it is not faster (12.7 against 9.7 ns per element), so the reference implementation should keep one hash per element.

### Exact properties (proofs in one line each)

1. **Exactly unbiased over the seed.** `G` is odd and `fmix64` is a bijection of Z/2^64.
   So for every fixed key, `seed -> h` is a bijection.
   With a uniform 64-bit seed, `h` is uniform, `noise16` is exactly uniform on [0, 2^16), and E[SR(x)] = RD(x) + ulp·frac16/2^16 = x exactly for every finite binary32 x.
2. **The 4 lanes of one hash are exactly independent over the seed.** The 64-bit word is uniform, so its four 16-bit fields are independent.
3. **No two keys ever share a hash input.** The packing is injective and the seed key is added to every key.
   Distinct keys therefore give distinct 64-bit hashes, and the noise is a deterministic function of the key alone.
   This is the H9 row-determinism condition: the result is bitwise invariant under compaction, resharding and batch size.
4. **k = 16 is sufficient. k = 23 is bit-identical for binary32 inputs.** Rounding binary32 to (1,8,7) discards exactly 16 bits.
   The test `noise23 < frac16<<7` is the same as `noise23>>7 < frac16`.
   The `srq.py` runs give identical numbers for k = 16 and k = 23.
   k > 16 matters only if a binary64 input is rounded directly without a binary32 cast.
   In that case the bias per element is below 2^-k ulp; at k = 16 that is 2^-24 relative, far below H3's SR batch error of 9.5e-5.

Training uses a step counter as the seed, not a uniform seed. In that setting, unbiasedness and decorrelation are empirical.
The tests below include consecutive seeds 0..4095 as an axis.

## 1. Hash battery

Setup: 2954 tests per mixer, 10 seeds (0..9), and 2^20 keys per grid.
The grids are: consecutive rows; 16 rows × 65536 consecutive columns; 16384 rows × 64 consecutive depths; and 1024 × 1024 rows by columns.
The tests are:
- balance of each of the 23 noise bits;
- lagged correlation of u = noise/2^k at lags 1, 2, 3, 4, 8, ..., 4096 along each axis, for k = 16 and k = 23;
- lag-1 correlation of each bit;
- 256-bin chi-square on the top 8 and the low 8 bits;
- 16×16 chi-square on neighbour pairs;
- birthday spacings: 256 × 4096 birthdays in 2^32 days, expected ~ Poisson(1024);
- 23-bit collisions among 2^20 keys (exact occupancy moments);
- correlation between consecutive seeds on identical keys.

A mixer passes if the Bonferroni family-wise p-value is above 1e-3.

| mixer | work per hash | result | Bonferroni p | tests with p < 1e-6 | worst test |
|---|---|---|---|---|---|
| bare Weyl `key*G` | 1 mul64 | FAIL | ~0 | 1874 | lagged correlation along rows, p < 1e-300 |
| xorshift-multiply, 1 round | 1 mul64 | FAIL | ~0 | 1806 | lagged correlation along rows, p < 1e-300 |
| 32-bit mixer, 1 multiply (hoisted chain) | 1 mul32 | FAIL | ~0 | 181 | neighbour-pair chi-square along columns, p < 1e-300 |
| Philox4x32-R, R = 2, 3, 4, 5 | 2R wide mul32 per 128 bits | FAIL | ~0 | 2154 / 2564 / 941 / 124 | correlation, balance, pair chi-square |
| Philox4x32-6 | 12 wide mul32 per 128 bits | FAIL | 2e-108 | 81 | lag-1 correlation of the noise MSB along depth, p = 7e-112 |
| Philox4x32-4, 4 lanes | | FAIL | ~0 | 980 | lag-4 correlation along columns |
| **sm1 (recommended)** | 2 mul64 | PASS | 0.20 | 0 | (fraction of p < 0.01 is 1.02%) |
| sm1 with seed key XORed instead of added | 2 mul64 | PASS | 0.10 | 0 | |
| sm2 (2 rounds), sm2h (row-hoisted) | 4 / 2 mul64 | PASS | 0.41 / 0.65 | 0 | |
| lowbias32, hoisted (seed, row, depth) chain | 2 mul32 per element | PASS | 0.64 | 0 | |
| murmur3 fmix32, hoisted chain | 2 mul32 per element | PASS | 1.0 | 0 | |
| Philox4x32-7 / -10 (per element and 4 lanes) | 14 / 20 wide mul32 per 128 bits | PASS | 1.0 / 0.11 / 0.045 | 0 | |

The Philox counter was `(col, depth, row, 0)` with key `(seed_lo, seed_hi)`.
With these structured counters, **at least 7 rounds are required**; 6 rounds fails in the most significant bit.

## 2. SR quality: coherent errors

The statistic is S(seed) = Σ_i g_i (SR(x_i) − x_i), measured in ulp, over 4096 consecutive seeds.
For ideal independent SR, E S = 0 and Var S = Σ g² f(1−f).
In each table cell, z_mean is the z-score of the mean of S over seeds (the bias), and var_ratio is Var_keyed / Var_ideal; the standard error of var_ratio is 0.022.
Scenarios with constant x model H3's near-identical tokens.
- **rows**: 8192 rows (tokens), f = 0.3; g = 1, g alternating, f = 0.5, or random x with Gaussian g.
- **cols**: 6656 columns.
- **depth**: 128 rows × 64 depths; g = 0.9^depth (the H3 Z-recursion weights), or g = 1 with f = 0.7.
- **rows × cols**: 128 rows × 64 columns.

Each cell shows z_mean / var_ratio.

| mixer | rows, g=1 | rows, alternating | rows, f=.5 | rows, random | cols, g=1 | cols, alternating | depth, 0.9^d | depth, g=1 | rows × cols |
|---|---|---|---|---|---|---|---|---|---|
| **sm1** | +0.1/0.989 | +0.7/0.983 | +0.3/0.952 | +0.0/1.004 | −0.9/1.045 | +0.2/1.021 | +0.0/1.023 | −0.0/0.962 | −1.4/0.996 |
| sm1, 4 lanes | −0.7/0.973 | −2.1/1.026 | +0.6/1.009 | −0.1/1.012 | −0.1/0.984 | −0.2/1.009 | +0.8/0.980 | −0.4/1.031 | −0.9/1.023 |
| lowbias32 | −2.8/1.007 | −0.4/1.011 | −2.2/0.987 | −0.1/0.998 | +1.1/0.984 | −0.3/1.019 | +0.4/1.003 | −0.2/1.017 | −0.8/0.995 |
| Weyl | +0.0/**0.078** | +0.5/**0.70** | +0.0/**0.0005** | +0.9/**0.82** | −0.0/**0.0005** | −0.1/**0.004** | +0.6/**7.16** | −0.4/**0.43** | −0.1/**0.018** |
| xorshift-multiply, 1 round | +0.3/1.07 | −1.6/**2.04** | −0.3/**0.73** | +1.4/0.97 | +0.0/**0.005** | −0.0/**0.005** | **+5.8/18.99** | **−12.6/38.1** | −0.9/**0.36** |
| 32-bit, 1 multiply | −1.1/0.957 | +0.1/1.008 | −1.5/1.010 | −1.2/1.007 | +0.3/1.002 | −0.1/**0.513** | −0.7/0.994 | +0.9/1.015 | +0.2/1.023 |
| Philox-6 | all scenarios above pass; on depth with f = 0.5 and alternating g: +0.5/**1.112** (z_var = 5.1) |
| Philox-7 | all cells within 4 SE |

Findings:
- **Correlated keys do produce coherent errors that do not average out.**
  - The single-round xorshift-multiply inflates the variance of a depth-summed gradient by 19–38×.
  - It also leaves a **bias of z = −12.6** over 4096 consecutive seeds. This is the failure H10 exists to prevent: an RN-like batch bias.
  - The bare Weyl sequence either cancels almost completely (var_ratio 0.0005) or amplifies (7.2×), depending on g. Both mean the error is not white.
- **Re-check with 16384 seeds (`dccheck.py`):** row-summed SR across 8 (depth, col) key sets gives mean var_ratio 1.008 for sm1 (pooled z = 2.2) and 1.003 for lowbias32 (z = 0.8).
  The values of 0.93–0.99 that `check_sr_fn` gives at 256–2048 seeds are sampling noise.
- **sm1, its 4-lane variant and lowbias32 all match ideal SR within 4 SE in every scenario.** Their spectra along rows are flat: the maximum periodogram over 4095 frequencies is 1.057 against an expected tail of about 1.06.

## 3. Cost per element (for the kernel epilogue)

Estimated 32-bit integer instructions on the GPU:

| mixer | per hash | per noise value |
|---|---|---|
| sm1 | ≈ 20 (2 mul64 ≈ 6 IMAD, 3 shift64, 3 xor64, 1 add64) | 20; 5 with 4 lanes |
| lowbias32 (hoisted) | ≈ 9 | 4.5 using 2 × 16-bit lanes |
| Philox-7 | ≈ 50 | ≈ 6 using 8 × 16-bit lanes |
| Philox-10 | ≈ 70 | ≈ 9 using 8 × 16-bit lanes |

The SR store of a 2-byte state element is bandwidth-bound and has a budget of more than 30 integer instructions per element, so every passing mixer is free.

NumPy cost (2 cores, including key build): sm1 9.7, lowbias32 11.9, Philox-7 76 and Philox-10 117 ns per element.

**Choosing sm1 over the cheaper lowbias32:**
- sm1 has a 64-bit injective input, so it has no input collisions.
- The lowbias32 hoisted chain collides for a pair of keys with probability about 2^-32. Colliding keys get identical noise, which inflates the variance of a sum over n elements by about 1 + n/2^32: +0.05% at n = 2^21 (32768 tokens × 64 depths), and 2× at n = 2^32.
- sm1 is exactly unbiased over a 64-bit seed space, against 32 bits for lowbias32.
- Use lowbias32 only if 64-bit multiplies are unavailable.

## 4. verify/h10_stats_checks.py

API: `noise_fn(seed, row, depth, col) -> int array in [0, 2^k)`. It must broadcast, and seed may have shape (S, 1).
The optional `sr_fn(x_f32, seed, row, depth, col) -> float32` has the same keys.

`run_all(noise_fn, k=16, sr_fn=None)` takes about 2 s and runs:
- `check_bit_balance`
- `check_axis_correlation` (lags along rows, columns and depths, lag 1 per bit, consecutive seeds)
- `check_chi2_bins`
- `check_birthday_collisions` (2^20 words of 32 bits)
- `check_sr_coherence` (S statistic over 1024 seeds)
- `check_sr_fn`, if `sr_fn` is given (output must be one of the two (1,8,7) neighbours, plus unbiasedness and variance ratio)

Each threshold is Bonferroni-corrected at family error 1e-4.
`selftest_power()` asserts that the checks reject the bare Weyl sequence and the single xorshift-multiply round.

Results across mixers (`verify_on_mixers.py`):
- PASS: sm1, sm1 with 4 lanes, lowbias32, fmix32, Philox-7, Philox-10.
- FAIL: Weyl, xorshift-multiply, the 1-multiply 32-bit mixer, Philox-4, Philox-5 and Philox-6.

These verdicts agree with the full battery.

## 5. Battery on the shipped `impl/h10_keyed_sr.py`

> **SUPERSEDED for splitmix.** The splitmix columns below test the old stream construction (row key, then (depth, stream) key, then one fmix64 per column block). The impl has since replaced it with `mixer="splitmix1"`; see §6. The Philox columns still apply, because the Philox path is bitwise unchanged.

This section tests the impl itself: `keyed_bits` and `keyed_sr_1_8_7` are imported from the file.
Two hashes are tested:
- Philox-4x32-10, with counter (col block, row, depth, stream), 8 × 16-bit or 4 × 32-bit lanes;
- splitmix, with a row key, then a (depth, stream) key, then one fmix64 per column block, giving 4 × 16-bit or 2 × 32-bit lanes.

Script: `scratch/coord-4/h10-stats/impl_battery.py`.
Outputs: `impl_battery_{philox,splitmix}.json`, `impl_battery_table.txt`.

Grids (2^20 keys each):
- consecutive rows;
- 16 rows × 65536 columns;
- 16384 rows × 64 depths;
- 64 consecutive streams × 16384 rows;
- seeds 0..9;
- a seed axis of 4096 consecutive seeds × 1024 keys.

Each cell gives the worst statistic, the Bonferroni p, and in some cells the number of tests n.

| test | philox k16 | philox k23 | splitmix k16 | splitmix k23 |
|---|---|---|---|---|
| bit balance | 3.04, 1.00 | 3.93, 0.08 | 2.89, 1.00 | 3.22, 1.00 |
| lagged correlation (lags 1..4096, all axes) | 2.93, 1.00 | 4.02, 0.03 | 3.24, 0.56 | 2.93, 1.00 |
| per-bit lag-1 correlation | 3.10, 1.00 | 3.75, 0.16 | 3.58, 0.23 | 3.00, 1.00 |
| 256-bin chi-square (top 8 / low 8 bits) | 306, 1.00 | 327, 0.12 | 304, 1.00 | 300, 1.00 |
| neighbour-pair chi-square | 301, 1.00 | 300, 1.00 | 320, 0.15 | 316, 0.24 |
| lane-boundary correlation (each residue c mod L, including the block edge) | 2.43, 1.00 | 2.49, 0.51 | 2.52, 0.47 | 1.78, 1.00 |
| lane-boundary pair chi-square | 313, 0.59 | 322, 0.11 | 290, 1.00 | 293, 1.00 |
| intra-call lane bit cross-correlation | 4.56, n=71680, 0.36 | 3.61, 1.00 | 4.33, 0.23 | 3.97, 0.18 |
| joint chi-square of the two 16-bit halves of one word (65536 cells) | 66140, 0.48 | – | 65748, 1.00 | – |
| birthday spacings on 32-bit words (expect 1024) | 970, 0.56 | 1077, 0.62 | 979, 0.98 | 979, 0.98 |
| 23-bit collisions | 2.56, 0.06 | 1.79, 0.44 | 2.21, 0.16 | 2.21, 0.16 |
| correlation between consecutive seeds | 3.25, 0.04 | 1.93, 1.00 | 2.48, 0.47 | 2.32, 0.73 |

The value of 0.04 for philox k16 does not hold up. Over seeds 0..99 on 2^18 keys: max|z| = 2.67, KS p = 0.67, Bonferroni p = 0.75.

### SR coherence through `keyed_sr_1_8_7`

Setup: 2048 consecutive seeds, x = 1 + 0.3 ulp held constant.
Each cell gives z_mean / var_ratio; the standard error of var_ratio is 0.031.

| scenario | philox k16 | philox k23 | splitmix k16 | splitmix k23 |
|---|---|---|---|---|
| 8192 rows, g = 1 | −1.01/1.023 | +0.78/1.002 | −0.03/1.017 | −0.43/1.005 |
| 8192 rows, alternating | +0.62/1.019 | +0.77/0.971 | −0.90/1.003 | +0.31/1.042 |
| 6656 columns, alternating | +0.07/0.980 | +0.69/1.067 | +0.41/1.003 | +0.22/0.967 |
| 6656 columns, lane period (+1 when c%8 < 4) | +1.81/1.008 | −1.00/1.048 | −2.39/1.049 | +1.84/1.023 |
| 64 × 128 columns, word halves (even +1, odd −1) | +0.74/0.978 | −0.86/0.986 | −1.03/0.998 | +0.45/0.977 |
| 128 rows × 64 depths, weights 0.9^d | −0.14/0.993 | −0.12/0.965 | −0.18/0.969 | +0.75/1.000 |
| 64 streams × 128 rows, g = 1 | +0.14/1.020 | −0.34/0.943 | −0.61/1.012 | −1.34/0.964 |

All 28 cells are within 4 SE: the largest |z_mean| is 2.39 and the largest |z_var| is 2.15.

**Verdict:** both hashes are good enough for unbiased SR, at both kbits values.

**Use kbits = 16.**
- In the impl, kbits = 23 uses 32-bit lanes, so it halves the lanes per hash call (twice the hash work).
- For binary32 input it makes the same up-or-down decision from the top 16 bits of a lane, so it gives no gain.

**splitmix stream construction: no defect.**
- The column direction of each (row, depth, stream) is the SplitMix64 generator itself.
- Per-row and per-(depth, stream) keys are distinct, by injectivity plus fmix64 bijectivity.
- Two streams overlap only if their keys differ by jG with |j| < nblk. The expected number of overlapping pairs per step is about T^2·nblk/2^64, about 0.01 at production sizes.

**Status of the two unbiasedness claims.**
- For splitmix, exact unbiasedness over a uniform 64-bit seed is a theorem, because the chain is made of bijections.
- For Philox, it holds only in the PRF model, or as an empirical statement. Philox is a bijection of the counter for a fixed key, not of the key for a fixed counter.
- What does hold exactly for Philox is that the noise is never reused.

## 6. Battery on `mixer="splitmix1"` (current impl)

Construction: `h = fmix64(pack*G + fmix64(seed*G + G))`, where `pack = row<<32 | (depth<<3 | stream)<<16 | col//L`.
L is 4 lanes × 16 bits (k ≤ 16) or 2 lanes × 32 bits.
This is sm1's 4-lane form with a golden stride.
`check_keys` enforces depth < 2^13, stream < 8 and col < 2^18.

Exact properties:
- G is odd, so `pack -> pack*G` is a bijection. The map from keys to fmix64 inputs therefore stays injective.
- For a fixed key, `seed -> h` is a chain of bijections, so each lane is exactly uniform over a uniform 64-bit seed. The lanes of one word are exactly independent.

Script: `scratch/coord-4/h10-stats/impl_battery_sm1fix.py`. It is `impl_battery.py` with the stream grid set to the supported 8 streams × 131072 rows.
Output: `impl_battery_splitmix1_fixed.json`.

**Do not cite `scratch/coord-4/h10-keyed-sr/ib_splitmix1.log` (05:31) for the stream grid.**
- That run used 64 streams before `keyed_bits` called `check_keys`.
- With depth = 2, stream s and stream s + 16 alias: for example (2<<3)|16 = (2<<3)|0.
- The aliasing produced duplicated keys, hence the chi-square of about 567 against 255 and the "stream" failures in that log.
- This was an artefact of out-of-range keys in the test harness, not a weakness of the mixer. `keyed_bits` now rejects stream ≥ 8.

Each cell gives the worst statistic and the Bonferroni p.

| test | splitmix1 k16 | splitmix1 k23 |
|---|---|---|
| bit balance | 3.97, 0.047 | 3.25, 1.00 |
| lagged correlation | 2.82, 1.00 | 3.04, 0.97 |
| per-bit lag-1 correlation | 3.21, 0.88 | 3.34, 0.78 |
| 256-bin chi-square | 315, 0.52 | 321, 0.26 |
| neighbour-pair chi-square | 342, 0.009 (\*) | 305, 0.71 |
| lane-boundary correlation | 2.41, 0.64 | 2.09, 0.74 |
| lane-boundary pair chi-square | 291, 1.00 | 295, 0.85 |
| intra-call lane bit cross-correlation | 4.53, 0.09 | 3.49, 1.00 |
| joint chi-square of word halves | 65813, 1.00 | – |
| birthday spacings (expect 1024) | 981, 1.00 | 1077, 0.62 |
| 23-bit collisions | 2.03, 0.25 | 2.92, 0.021 (\*) |
| correlation between consecutive seeds | 2.67, 0.27 | 1.98, 1.00 |
| valid stream grids: 8 streams, and depth×stream as 64 consecutive values, seeds 0..9 | all 10 families pass, smallest Bonferroni p 0.043 | smallest Bonferroni p 0.22 |

(\*) Re-checked over 50 seeds:
- **Depth-axis neighbour-pair chi-square:** p-values are uniform (KS p = 0.64), and only seed 5 is below 0.01.
- **23-bit collisions on column words:** the mean z is −0.12 ± 0.14 (k32) and −0.12 (k16), with KS-normal p of 0.34 and 0.44.

Both flagged values are chance.

**SR coherence**, from h10-keyed-sr's run with 8 streams; the coherence case was not affected by the aliasing.
All 14 cells are within 4 SE: the largest |z_mean| is 2.70 (depth, 0.9^d, k16), and the variance ratios lie in 0.968–1.054.

**Verdict: splitmix1 passes. Keep the theorem's "cheaper option" row.** Philox remains the default.
