# H10 proofs: counter-based keyed stochastic rounding to (1,8,7)

Code: `impl/h10_keyed_sr.py` (208 lines). Tests: `verify/test_thm_h10_keyed_sr.py` (27 tests, about 11 s on the
shared 2-core host; 11 of 11 mutants caught by `scratch/coord-4/h10-keyed-sr/mutants.py`). The suite also runs
h10-stats' battery, `verify/h10_stats_checks.py`, on both mixers. Numbers below come from
`scratch/coord-4/h10-keyed-sr/measure.py` and `benchmarks/h10_keyed_sr/run_bench.py`.

## 0. Definitions

`G` is the (1,8,7) grid: binary32 values whose low 16 bits are zero. For finite `x` below the overflow threshold:
* `RD(x)` truncates `x` toward zero onto `G`;
* `g(x) = 2^(max(e, -126) - 7)` is the spacing of `G` at `|x|`, where `2^e <= |x| < 2^(e+1)`. Subnormals have
  spacing `2^-133`;
* `t = (|x| - |RD(x)|)/g ∈ [0, 1)` is the dropped fraction.

If the input has `d` bits below the (1,8,7) LSB, then `t ∈ 2^-d Z`:
* binary32: `d = 16`, in both the normal and the subnormal range, since fp32 subnormals are spaced `2^-149`;
* binary64: `d = 45`.

**Key.** The element `(row r, column c)` at depth `l` of tensor `s` (the stream) is keyed by
`(seed, r, l, c, s)`, using the global row id `r`. Philox-4x32-10 runs with:
* key `(seed mod 2^32, seed >> 32)`;
* counter `(⌊c/L⌋, r, l, s)`;
* lane `c mod L`. With `k <= 16` there are `L = 8` lanes, each one 16-bit half of a word (lane `2w + h`); with
  `16 < k <= 32` there are `L = 4` lanes, one per 32-bit word.

The noise `r_k` is the top `k` bits of the lane. The test `test_philox_lane_layout` pins this down for a hardware
port. The generator matches all three Random123 `philox4x32_10` known-answer vectors.

**Fast option, `mixer="splitmix1"`.** One SplitMix64 finalizer per 64-bit word, at golden-ratio stride:
* `pack = r << 32 | (l << 3 | s) << 16 | ⌊c/L⌋`, with `L = 4` lanes of 16 bits (`L = 2` lanes of 32 bits for
  `k > 16`);
* `h = fmix64(pack·γ + fmix64(seed·γ + γ))`, `γ = 0x9E3779B97F4A7C15`;
* lane `j = (h >> 16j) & 0xFFFF`.

The pack is injective for `r < 2^32`, `l < 2^13`, `s < 8` and `c < 2^18`. `check_keys` raises outside these limits,
once per call on the host and never inside the tile loop. Philox's limits are `2^32` for each field. Production
values (`H ≤ 6656`, `P ≤ 48`, 5 streams) are far inside both.

The `γ` stride matters. `fmix64` applied to a unit-stride counter fails PractRand at 2^19 bytes (literature note
`prior_art_w5_G10_H10.md`, row H10-11). With the stride, each column run is exactly the standard SplitMix64 sequence.
h10-stats validated the unit-stride form ("sm1"). The suite re-runs their battery on the strided form; it passes.

**Rounding.** For fp32 input: `out = (bits(x) + r16) & 0xFFFF0000`, where `r16 = r_k >> (k - 16)` for `k >= 16`
(`r_k << (16 - k)` otherwise). For fp64 input, one exact rounding on `G`: round up iff
`⌊2^k t⌋ + r_k >= 2^k`. Both forms are branch-free selects.

## 1. Exact unbiasedness and the k-bit bias law

**Lemma 0 (carry = next grid point).** Write `B` for the high 16 bits of `x`, i.e. the pattern of `RD(x)`, and
`f = 2^16 t` for the low 16. Then `(bits + r16) & 0xFFFF0000` equals `B` when `f + r16 < 2^16`, and `B + 1`
otherwise. IEEE sign-magnitude patterns are ordered by magnitude, so `B + 1` is the next grid point away from zero.
Its distance from `RD(x)` is exactly `g(x)`, including at the top of a binade (`(2 - 2^-7)2^e -> 2^(e+1)`), across the
subnormal/normal boundary, and at the top finite value, where the next pattern is Inf. Hence
`SR(x) = RD(x) + sign(x) g(x) 1[r16 >= 2^16 - f]`. ∎

**Theorem 1.** Let `r_k` be uniform on `{0, ..., 2^k - 1}`. For finite `x` below `0x7F7F0000`:
1. `P(up) = ⌊2^k t⌋ / 2^k`, and `E SR(x) - x = -sign(x) g(x) 2^-k frac(2^k t)`.
2. The bias therefore lies in `(-2^-k g, 0]` in the direction of `|x|` (toward zero), and it is zero iff
   `2^k t ∈ Z`.
3. If `d <= k`, the bias is zero for every input. fp32 input with `k = 16` (or `k = 23`) is **exactly unbiased**.
4. `Var SR(x) = g^2 p(1 - p) <= g^2/4`, `MSE <= g^2(1/4 + 2^-k)`, and `|SR(x) - x| < g`. For normal `x`,
   `g <= 2^-7 |x|`, so `RMS <= 2^-8 |x| = u`: the THM-H3 per-step SR constant.

*Proof.* fp64 path: the event `r_k >= 2^k - ⌊2^k t⌋` has `⌊2^k t⌋` favourable values, so
`E = |RD| + g ⌊2^k t⌋ 2^-k = |x| - g(t - ⌊2^k t⌋ 2^-k)`.

fp32 path with `k >= 16`: `r16 = ⌊r_k / 2^(k-16)⌋` is uniform on `2^16` values. By Lemma 0, `P(up) = f/2^16 = t`,
which matches the formula because `2^k t ∈ Z`. With `k < 16`, `add = r_k 2^(16-k)`, and the carry occurs iff
`r_k >= 2^k - ⌊f 2^(k-16)⌋`, which again matches the formula. The variance is that of `g·Bernoulli(p)`. For the MSE,
`E(SR - x)^2 = g^2[t(1 - t) + (t - p)(2t - 1)]` with `0 <= t - p < 2^-k`. ∎

*Checks.*
* fp32, all `2^16` noise values enumerated for 46 edge values: the mean equals `x` exactly in binary64, and the
  count of round-ups equals `f`.
* fp64, all `2^16` and all `2^23` values enumerated: the bias equals the formula exactly. For example,
  `x = 1 + 2^-30` gives `-2^-30` at `k = 16` and `0` at `k = 23`.

*Corollary (fp64 tapes).* THM-H3 casts fp64 state to fp32 with RN before applying SR, so its bias is
`RN32(x) - x`, up to `2^-24 |x|` and not mean-zero. A single keyed rounding with `k = 23` has bias at most
`2^-30 |x|`, 64 times smaller.

## 2. Independence across elements, depths and tensors

**Assumption (PRF).** For each key, Philox-4x32-10 behaves as an independent uniformly random function from 128-bit
counters to 128-bit outputs. This is an assumption about the generator, not a theorem. It is supported by the
analysis and BigCrush results of Salmon et al. (Philox-4x32 is Crush-resistant at 7 rounds, so 10 rounds leaves a
margin) and by the checks in §2a.

**Theorem 2.** The map `(r, l, s, c) -> (counter, lane)` is injective on `r, l, s < 2^32` and `c < 2^32 L`.
Under the PRF assumption, the noises `{r_e}` of all distinct elements are therefore i.i.d. uniform on `{0..2^k-1}`,
across columns, rows, depths, tensors and lanes of one call; the lanes are disjoint bit fields of one uniform word.

Order the rounding events by execution: depth, then stream. Let `F_e` be generated by the data and by all noise used
before event `e`. The input `x_e` is computed only from the data and from earlier noise, so it is `F_e`-measurable,
while `r_e` is never used earlier and is therefore independent of `F_e`. Hence, with the bias zero when `d <= k`,

* `E[δ_e | F_e] = bias(x_e)`,
* `E[δ_e^2 | F_e] <= g(x_e)^2/4`.

So the rounding errors form a martingale-difference sequence. This is exactly the hypothesis used by THM-H3 Thm Z2
(the `Z~` recursion is multi-affine in the errors) and by the probabilistic analysis of Connolly–Higham–Mary.

*Operational conditions* (each with a test or a kill):
* **K1:** every rounded tensor at a depth must have its own stream (`STREAMS` registry). Reusing a stream gives the
  same noise to two tensors, with correlation 1.
* **K2:** the step must be folded into the seed. With a fixed seed, a constant input is rounded the same way every
  step and never averages out: the 64-step mean stays exactly `g/2` off at `t = 1/2`, against 5 SE when the step is
  folded in.
* Recomputing a depth (rematerialisation) with the same key replays the same bits. This is desired.

**Why depth (and stream) must be in the key.** Suppose noise were reused across stages, i.e. `r_e = r_e'` for
two rounding events `e'` before `e`. Then `x_e` depends on `δ_e'`, which is a function of `r_e'`. So `r_e` is not
independent of `F_e`, and `E[δ_e | F_e] = 0` can fail.

Both THM-H3 Thm Z2 and the Connolly–Higham–Mary Lemma 4.5 assume fresh randomness at every event, and they lose that
hypothesis. Even when the inputs are equal, the errors become perfectly correlated rather than uncorrelated, and they
add coherently.

Kill K4 measures this. Rounding a value with `t = 1/2` at 48 depths with the depth dropped from the key multiplies the
variance of the summed error by 48, where it should stay at 1 (`test_kill_stream_reuse_and_seed_reuse`).

**splitmix1: injectivity and marginal exactness.** The composition `pack ↦ pack·γ + K_seed ↦ fmix64` is a bijection
of `Z/2^64` (odd multiplier; `fmix64` is bijective). Distinct elements therefore get distinct 64-bit words, and their
lanes are disjoint fields, so no noise is ever reused.

Moreover, for a fixed element, `seed ↦ h` is a bijection (h10-stats). With a uniformly random 64-bit seed, each
element's noise is therefore exactly uniform, and `E SR(x) = x` holds without any assumption on the mixer. Joint
independence across elements still rests on the PRF model.

For Philox, `key ↦ output` maps 64 bits to 128 bits, so the marginal statement also uses the PRF model. In exchange,
Philox's counter is a native 128-bit space and it is Crush-resistant with a margin. That is why it is the default.

### 2a. Empirical hash checks in pytest (both mixers, `k ∈ {16, 23}`, `2^19` values each)

* Bit balance per bit position is within 5 SE.
* Lag-1 correlation across column, row, depth, stream, seed and lane boundaries (columns `8b - 1` and `8b`) is
  below `5/√n`.
* The 256-bin chi-square has `p > 1e-4`.
* The 16 × 16 neighbour-pair chi-square for columns, rows and depths has `p > 1e-4`.
* Avalanche: flipping one bit of the seed (bit 33), the row id (bit 20), the depth (bit 9) or the stream (bit 2)
  flips each output bit with frequency `1/2` within 5 SE.

**h10-stats battery** (`notes/coord-4/h10_stats.md`; `verify/h10_stats_checks.py`; scripts in
`scratch/coord-4/h10-stats/`). It runs 2954 tests per mixer over consecutive rows, columns and depths, seeds 0..9 and
the cross-seed axis. The tests cover bit balance, lagged correlations, 256-bin and 2-D pair chi-square, birthday
spacings on `2^20` keys and 23-bit collisions.

* **Pass:** sm1 (Bonferroni `p = 0.20`), its 4-lane form, two-round splitmix, lowbias32 and Philox4x32-7.
* **Fail (`p < 1e-100`):** a bare Weyl sequence, a single xorshift-multiply round, a 1-multiply 32-bit mixer, and
  Philox4x32 with 2 to 6 rounds. Philox-6 fails the depth-axis bit-0 lag-1 correlation at `p = 1e-112`. **Use at
  least 7 rounds.** The default is 10.
* **SR coherence.** The statistic is `S(seed) = Σ g_i (SR(x_i) − x_i)` over 4096 consecutive seeds, with `x` constant
  across 8192 rows, across 6656 columns, or across 64 depths with `g = 0.9^d`. For sm1, `|z| ≤ 1.4` and
  `Var/Var_ideal ∈ [0.95, 1.045]` (SE 0.022). For the weak mixers the ratios are 19–38× (xorshift-multiply) and
  0.0005–7.2× (Weyl).

**Battery on this implementation** (`scratch/coord-4/h10-stats/impl_battery.py`, `impl_battery_table.txt`;
`h10_stats.md` §5). It ran on `keyed_bits` and `keyed_sr_1_8_7` imported from the file, with `2^20` keys per grid.
The axes are consecutive rows, columns, depths and streams, plus 4096 consecutive seeds.

Philox-10 passes every family at `k = 16` and `k = 23`:
* bit balance, lagged and per-bit correlations, and 256-bin and pair chi-square;
* lane-boundary correlation and chi-square per residue `c mod L`;
* cross-correlation between the lanes of one call;
* the joint chi-square of the 16-bit halves of one word;
* birthday spacings and 23-bit collisions;
* consecutive-seed correlation.

No family has a Bonferroni `p` below 0.027, and about 1% of individual tests have `p < 0.01`, which is the null rate.
SR coherence through `keyed_sr_1_8_7` over 2048 seeds passes in all 28 scenario × configuration cells:
* the largest `|z_mean|` is 2.39 and the largest `|z_var|` is 2.15;
* the variance ratios lie in 0.943–1.067 (SE 0.031).

Those runs also covered the earlier stream-based splitmix variant. It passed too, but `splitmix1` has since replaced
it, so those columns are superseded. A copy of the battery adapted to `splitmix1` is at
`scratch/coord-4/h10-keyed-sr/impl_battery_sm1.py`, with output in `ib_splitmix1.log` in the same directory.

Kill K6: the first run used the original 64-stream grid. Streams `≥ 8` are outside splitmix1's limits, and
`(2 << 3) | s` aliases streams 16–23 onto streams 0–7, so keys were duplicated and the 256-bin and pair chi-square
failed at `p ≈ 1e-24`. This is an artefact of the out-of-range keys, not a defect of the mixer. As a result,
`keyed_bits` now checks its launch scalars (stream, scalar depth and column range), and the battery copy uses
8 streams.

**Result of the corrected run (splitmix1).** Every family passes at `k = 16` and `k = 23`. The smallest family
Bonferroni `p` is 0.0094 (`k = 16`, neighbour-pair chi-square on the depth grid). SR coherence passes in all 14
cells:
* the largest `|z_mean|` is 2.7 (`k = 16`, depth weights `0.9^d`);
* the variance ratios lie in 0.968–1.054 (SE 0.031).

In the log, the streams cell is still labelled "64 streams", but it summed 8.
h10-stats reran the battery independently with a valid stream grid of 8 × 131072
(`scratch/coord-4/h10-stats/impl_battery_sm1fix.py`, `impl_battery_splitmix1_fixed.json`; `h10_stats.md` §6). All
families pass. The borderline values (depth pair chi-square, Bonferroni `p` 0.009; `k = 23` collisions, `p` 0.021)
are chance over 50 seeds.

**In our pytest:** the quick subset h10-stats recommends (bit balance, axis correlation, chi-square, and the
end-to-end `check_sr_fn` with 128 seeds on `keyed_sr_1_8_7`) passes for Philox-10 and for the strided splitmix1.
The full `run_all` also passed in an earlier revision; the full battery results are above.
`C.selftest_power()` confirms that the battery rejects the Weyl and xorshift-multiply controls. The pointwise
`keyed_noise` equals the tiled `keyed_bits` bitwise.

## 3. Bitwise invariance

**Theorem 3.** For element `e`, `SR(x_e)` is a function of `(x_e, seed, r_e, l_e, c_e, s_e)` alone. Bits are
therefore unchanged under all of the following:
* row permutation;
* stable or unstable compaction (gather);
* row sharding, as long as global ids are passed;
* column sharding, with `col_offset`;
* changes of batch size;
* the tile shape `(BLOCK_M, BLOCK_N)`.

A tile body whose only randomness is keyed SR on the stable row id (H9's `ID` buffer, not the slot) is
row-deterministic in the sense of THM-H9. THM-H9 Thm 1 then gives compacted == in-place, bitwise, at every depth.
∎

Tested on `N = 301`, `H = 77`, with random global ids and shards at `(0, 1, 130, 301)` rows and `(0, 3, 40, 77)`
columns; tiles `(1, 77)`, `(7, 13)` and `(512, 1024)`; and the `u16` and `f32` outputs. As negative controls,
position-keyed SR differs on more than 30% of elements under a permutation, and a slot-keyed H9 body differs on more
than 20% of rows.

## 4. THM-H3's bounds are preserved

* **Deterministic bound (Thm 4).** It uses only `|δ| < g` per step, and keyed SR has the same support. The tests
  run `pc.bound_Z` and `pc.bound_W` (mode `"sr"`) on the whole H3 precision grid, for `P ∈ {8, 16, 48}` and both tape
  forms: all pass. THM-H3's own `soft_snell` runs with its SR stores routed through `keyed_sr_1_8_7` (monkeypatched
  in the test; no H3 code is edited).
* **SR RMS bound (Thm Z2).** By §2, the same recursion `V_l = v + (1+v)(1-λ*_l)^2 V_{l+1}`, `v = 2^-16`, holds.
  Measured over 48 seeds at `P ∈ {8, 48}`: `RMS <= 1.2 √V_1`, and the mean is within `4 RMS/√T`.
* **Batch-mean bias floor.** THM-H3's setting is 8192 identical tokens, `β = 0.05`, `P = 48`. The batch-mean
  logit errors, with all means taken in binary64, are:

  | storage | batch-mean logit error |
  |---|---|
  | keyed SR (5 seeds) | 0.71–1.7e-4 |
  | position-keyed SR (THM-H3, 1 seed) | 9.6e-5 |
  | RN | 4.3e-3 |

  The per-token RMS is `3.6e-3` in both SR variants, so the SR figures are at the noise floor `RMS/√N` times the
  maximum over depths. The `9.5e-5` in THM-H3 is the same quantity.

  *Measurement caveat:* averaging fp32 logits over 8192 rows in fp32 drifts by about 7e-4. Compute the batch means
  in fp64.

  The bitwise invariance of the H3 tape was tested on a random 3000-row subset in permuted order.

**Integration with H9.** The H9 tile body rounds the hidden layer (stream 0), the residual output (stream 1) and the
forward soft-Snell partition tape `F_l = F_{l-1} + p0(l) e^{-ℓ_l/β}` (last state column, stream `tape_F`) with keyed
SR. Here `ℓ_l = |y|^2/H` is computed by H9's fixed-order MMA. The compacted runs (look-back and two-level) and the
in-place runs agree bitwise on all states and halting depths, with `N = 301`, `P = 6`, a stochastic halting coin and
tiles of 32 rows. The tape is (1,8,7)-valued and positive.

## 5. Cost

* **ALU** (32-bit integer ops per element; keys are uniform per launch): Philox `k = 16` costs `80/8 + 7 = 17`,
  Philox `k = 23` costs 27, and splitmix1 `k = 16` costs `25/4 + 7 = 13.25`.
* **Against the block.** That is at most `5.5e-4` of the block's `24H` FLOPs per stored element at `H = 2048`, and
  `1.1e-4` at `H = 6656` for Philox `k = 16`.
* **Bytes.** No extra bytes: there is no RNG state and no noise tensor.
* **Zero regression at `N = 1024`.** The work per element is independent of `N`.
* **numpy throughput (2 cores).**

  | kernel | Melem/s |
  |---|---|
  | Philox, k = 16 | 61–66 |
  | Philox, k = 23 | 53–56 |
  | splitmix1, k = 16 | 87–94 |
  | `float_formats.sr_1_8_7` (C PCG64, not invariant) | 132–207 |

  These are numpy figures on a host shared with other agents, not device numbers.

## 6. Limits

* Independence rests on the PRF assumption about Philox. The tests are evidence, not proof.
* The key limits are enforced by `check_keys`:
  * Philox: row, depth and stream each below `2^32`, and columns below `2^35`;
  * splitmix1: row below `2^32`, depth below `2^13`, stream below 8, and columns below `2^18`.
* With `d > k` (fp64 input, `k <= 32`), a bias of up to `2^-k g` remains, directed toward zero.
* Finite values above `0x7F7F0000` round to Inf with probability `t`, as in `float_formats.sr_1_8_7`.
* Stream ids and step-folded seeds are caller discipline (kills K1 and K2). Depth in the key is mandatory (kill K4).
