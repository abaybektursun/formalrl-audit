# THM-H10 (draft): Counter-Based Keyed Stochastic Rounding to (1,8,7), Exactly Unbiased and Bitwise Invariant under Compaction and Resharding

**Problem:** H10 (Track H, priority 1; follow-up of THM-H3 and THM-H9). **Coordinator:** math-swarm-4-combinatorial-unification.
**Sources:**
* `notes/coord-4/h10_proofs.md` (full proofs);
* `benchmarks/h10_keyed_sr/RESULTS.md`;
* `notes/coord-4/h10_stats.md` with `verify/h10_stats_checks.py` (h10-stats);
* `notes/coord-4/literature/prior_art_w5_G10_H10.md`.

**Drop-in:** `impl/h10_keyed_sr.py` (208 lines). **Test:** `verify/test_thm_h10_keyed_sr.py`, 27 tests in about 11 s
on a shared 2-core host, including the h10-stats quick battery on both mixers (full battery run offline); 11 of 11
mutants caught.

## 0. Actionable recipe

```python
y16 = keyed_sr_1_8_7(acc_f32_tile, seed=fold(global_seed, step), row_ids=ID[tile], depth=l,
                     col_offset=shard_col0, kbits=16, stream=STREAMS["block_out"], out="u16")
```

| decision | default | why |
|---|---|---|
| noise source | Philox-4x32-10. Key: `(seed lo, seed hi)`. Counter: `(col // L, global row id, depth, stream)`. 8 × 16-bit lanes per call | no counter is ever reused (injective); matches the Random123 KAT vectors; 17 integer ops per element, 0 extra bytes |
| random bits | `kbits = 16` for fp32 inputs; `23` for fp64 inputs | fp32 has exactly 16 dropped bits, so `k = 16` is **exactly** unbiased. For fp64, a single rounding with `k = 23` has bias at most `2^-30|x|`, against `2^-24|x|` for RN-to-fp32 then SR |
| row key | the **stable global row id** (THM-H9's `ID` buffer), never the buffer slot | keying by slot breaks compaction on more than 20% of rows |
| stream | one id per rounded tensor per depth (`STREAMS`) | a shared stream gives two tensors identical noise (kill K1) |
| seed | fold the step in | a fixed seed freezes the noise across steps (kill K2) |
| cheaper option | `mixer="splitmix1"`: `h = fmix64(pack·γ + fmix64(seed·γ + γ))`, `pack = row<<32 \| (depth<<3 \| stream)<<16 \| col//4`, 4 × 16-bit lanes; 13.25 ops per element | the pack is injective for `row < 2^32`, `depth < 2^13`, `stream < 8`, `col < 2^18`, and `check_keys` raises outside these limits. The `γ` stride is required: fmix64 on a unit-stride counter fails PractRand at 512 KiB. Passes the h10-stats battery (2954 tests; SR-coherence variance ratio 0.95–1.045) |
| Philox rounds | 10 | Philox ≤ 6 rounds fails the depth-axis lag-1 test at `p = 1e-112` (h10-stats); 7 is the Crush-resistant minimum |

## 1. Theorems

The (1,8,7) quantities: `g` is the spacing at `|x|` (`2^-133` for subnormals) and `t ∈ [0, 1)` is the dropped
fraction, with `t ∈ 2^-d Z`; `d = 16` for fp32 inputs and `45` for fp64 inputs.

**Theorem 1 (exact k-bit law).** Let the noise be uniform on `k` bits. Then:
* `P(up) = ⌊2^k t⌋/2^k`;
* `E SR(x) − x = −sign(x) g 2^-k frac(2^k t) ∈ (−2^-k g, 0]·sign(x)`;
* this is zero iff `2^k t ∈ Z`, and hence zero for every input when `d ≤ k`;
* `Var = g^2 p(1−p) ≤ g^2/4`, `|SR(x) − x| < g`, and `RMS ≤ 2^-8|x|` for normal `x`.

*Proof:* the integer add of `r16` carries into the 16-bit pattern iff `r16 ≥ 2^16 − f`. The carry moves to the next
grid point, at distance exactly `g`, including at binade, subnormal and overflow boundaries. Count the favourable
noise values. ∎

Checked by enumerating every noise value: all `2^16` for 46 fp32 edge values, and all `2^16` and `2^23` for fp64.

**Theorem 2 (independence).** Assume the mixer is a pseudorandom function (PRF). Each mixer maps
`(row, depth, stream, col)` injectively to `(counter, lane)` inside its key limits, so the noise is i.i.d. uniform
over all elements, depths and tensors.

Remark (marginals without the PRF assumption, splitmix1). For a fixed element, `seed ↦ h` is a bijection of
`Z/2^64`, so with a uniformly random seed each element's noise is exactly uniform and `E SR(x) = x` (h10-stats).

Depth and stream must be in the key. Reusing noise across stages makes a later input depend on the noise it is
rounded with, which breaks fresh randomness: the hypothesis of THM-H3 Thm Z2 and of Connolly–Higham–Mary Lemma 4.5
(kill K4). The input to each rounding event is measurable with respect to the data and the
earlier noise, so the errors form a martingale-difference sequence:
* `E[δ | past] = 0` when `d ≤ k`;
* `E[δ^2 | past] ≤ g^2/4`. ∎

**Theorem 3 (bitwise invariance).** `SR(x_e)` depends only on `(x_e, seed, row id, depth, col, stream)`. Its bits
are therefore unchanged under:
* row permutation;
* compaction;
* row or column resharding (pass global ids and `col_offset`);
* batch size;
* tile shape.

A body whose only randomness is this SR is row-deterministic, so THM-H9 Thm 1 holds: compacted equals in-place,
bitwise. ∎

**Theorem 4 (THM-H3 preserved).** Keyed SR has the same support as position-keyed SR, so THM-H3 Thm 4's
deterministic bounds hold unchanged. Theorems 1 and 2 supply the hypotheses of THM-H3 Thm Z2, which gives the same
RMS recursion `V_l = v + (1+v)(1−λ*_l)^2 V_{l+1}`, `v = 2^-16`. Being unbiased with independent noise across rows,
keyed SR also has the same batch-mean bias floor. ∎

## 2. Measured

| check | result |
|---|---|
| H3 rigorous bounds (`bound_Z`, `bound_W`, mode `sr`), `P ∈ {8, 16, 48}`, full precision grid, keyed tape | all pass |
| H3 SR RMS over 48 seeds, `P ∈ {8, 48}` | `≤ 1.2 √V_1`; mean within 4 RMS/√T |
| batch-mean logit error, 8192 identical tokens (THM-H3 setting; fp64 means) | keyed 0.71–1.7e-4 (5 seeds), positional 9.6e-5, **RN 4.3e-3** |
| unbiasedness over 400 seeds, 1024 values across `e^±5` | max \|z\| < 5, aggregate \|z\| < 4; variance ratio within 4 SE of 1 |
| invariance: permutation, H9 gather, row and column shards, tiles `(1,77)`, `(7,13)`, `(512,1024)` | bitwise equal; position-keyed differs on > 30% |
| H3 forward partition tape and keyed hidden/output states inside an H9 compacted run (look-back and two-level) | bitwise equal to in-place; slot-keyed differs on > 20% of rows |
| own hash checks (both mixers, `k` = 16 and 23): bit balance; lag-1 correlation across column, row, depth, stream, seed and lane boundaries; 256-bin and 16×16 pair chi-square; avalanche | all pass |
| h10-stats full battery on this impl: 2^20 keys per grid; rows, columns, depths, streams and 4096 consecutive seeds; lane boundaries; word halves; birthday spacings; collisions; SR coherence over 2048 seeds | Philox-10: all families pass (min Bonferroni p 0.027), SR coherence 28 of 28 cells pass. splitmix1: all families pass (min p 0.0094), SR coherence 14 of 14 cells pass (variance ratio 0.968–1.054) |
| h10-stats battery in pytest (`run_all`: bit balance, axis correlation, chi-square, birthday and collisions, SR coherence, end-to-end `check_sr_fn`) on Philox-10 and splitmix1; `selftest_power` rejects the Weyl and xorshift-multiply controls | all pass |

**Cost** (device ops are a model; throughput is numpy on 2 cores; N ∈ {1024, …, 32768} × H ∈ {2048, 2880, 4096, 6656}; table in `benchmarks/h10_keyed_sr/RESULTS.md`):

| variant | int ops / elem | ÷ block FLOPs per element (H = 2048 / 6656) | extra bytes | numpy Melem/s |
|---|---|---|---|---|
| Philox k=16 | 17 | 3.5e-4 / 1.1e-4 | 0 | 61–66 |
| Philox k=23 | 27 | 5.5e-4 / 1.7e-4 | 0 | 53–56 |
| splitmix1 k=16 | 13.25 | 2.7e-4 / 8.3e-5 | 0 | 87–94 |

The work per element is independent of `N`, so there is no regression at `N = 1024`.

## 3. Prior art

Sources: `prior_art_w5_G10_H10.md`. Entries marked "from memory" were not re-fetched.

**Known.**
* Counter-based generators: Philox and Threefry (Salmon, Moraes, Dror, Shaw, SC'11; Random123). Random123 already
  keys noise by application variables, e.g. atom id and timestep, so that redundant computation reproduces the same
  draws; keying by logical ids is that pattern. The Random123 known-answer vectors are used in the test.
* JAX partitionable Threefry keys by the global flattened element index. It is identical across shardings, but
  the index changes under compaction or a change of batch size.
* PyTorch's CUDA dropout (Philox) and Transformer Engine's NVFP4 SR (Philox-10) key by launch geometry and thread
  position. Neither is invariant under resharding or compaction.
* Minimal exact random bits: `r = q − p`, i.e. 16 for binary32 → (1,8,7) (El arar, Fasi, Filip, Mikaitis 2026
  survey); few-bit SR bias (Fitzgibbon–Felix). Theorem 1 states the exact pointwise law.
* SR errors are mean-independent given fresh randomness (Connolly, Higham, Mary, SISC 2021, Lemmas 4.4–4.5).
* Hardware `cvt.rs` uses add-and-carry with 16 random bits per bf16 element.
* fmix64 on a unit-stride counter fails PractRand (Evensen; O'Neill; Vigna).
* Batch-invariant kernels: THM-H9, DREX, Thinking Machines.

**Related application (noted neutrally; not legal analysis).** A pending NVIDIA patent application (Chang and Yu;
DE102024129914A1 and related filings, which the scout did not read) describes reproducible SR whose LFSRs are
seeded by block or layer position. The scout flagged it as the closest prior art to position- or id-seeded
reproducible SR.

**Not found, hence new here.**
* Keying the SR noise by **(global row id, depth, column, stream)**, so that SR composes with host-sync-free
  compaction, resharding and batch-size changes under the THM-H9 row-determinism theorem.
* The stream, depth and seed discipline, stated as kills K1, K2 and K4.
* The `k = 23` single-rounding recipe for fp64 tapes.
* The integration tests against THM-H3's rigorous bounds.

## 4. Kills

| kill | false statement | true instead |
|---|---|---|
| H10-K1 | keying by (seed, row, depth, column) is enough | two tensors rounded at the same depth then share noise exactly; add a stream id |
| H10-K2 | a fixed seed is fine because noise is i.i.d. within a step | the noise repeats every step; a constant input never averages out (error stays g/2 at t = 1/2). Fold the step into the seed |
| H10-K3 | an fp32 batch mean of fp32 logits measures the SR bias | it drifts by about 7e-4 at N = 8192; measure in fp64 |
| H10-K4 | depth can be left out of the key, since rows and columns already differ | the same element then reuses its noise at every stage; the summed error over 48 depths has variance ×48 instead of ×1 |
| H10-K6 | a packed key with out-of-range fields only degrades quality gracefully | fields alias exactly: with `depth = 2`, streams 16–23 OR onto the same pack values as streams 0–7. The h10-stats grid with 64 streams then fails the 256-bin and pair chi-square at `p ≈ 1e-24`. `check_keys` now runs in `keyed_bits` (launch scalars) and in `keyed_sr_1_8_7` (row and depth arrays) |
| H10-K5 | one fmix64 round on a packed counter is a good enough mixer | with unit stride it fails PractRand at 512 KiB (literature); use the golden stride (splitmix1) or Philox |

## 5. Limits

* Theorem 2 rests on the PRF assumption about Philox; the empirical checks are evidence, not proof.
* The key limits (Philox: `2^32` per field; splitmix1: depth `< 2^13`, stream `< 8`, col `< 2^18`) are checked at
  runtime.
* fp64 inputs keep a bias of up to `2^-k g`.
* Values above `0x7F7F0000` can round to Inf.
* There are no device measurements; the op counts are a model.
