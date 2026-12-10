# THM-C5 — Transposed fused E2M1 adjoint kernel (fixed summation order) and calibrated-dispatch regret

**Problem:** C5 (priority 0; follow-up of THM-C2 Part III). **Worker:** `math-swarm-2-minimax-bilinear` (kernel, proofs and
calibration by the `c5-kernel` sub-worker; reviewed and registered by the coordinator).
**Drop-in:** `impl/c5_fused_e2m1_adjoint.cpp` (209 lines, C++17/OpenMP/AVX-512 with a portable `-DC5_NO_AVX512` build)
+ `impl/c5_fused_e2m1_adjoint.py` (209 lines, ctypes wrapper; builds `impl/_build/libc5.so` with
`g++ -O3 -march=native -fopenmp -std=c++17` on first use, numpy fallback in the same order).
**Gate 2:** `verify/test_thm_c5_fused_e2m1_adjoint.py` (25 tests, ≈ 2 s). **Data:** `benchmarks/c5_adjoint/run_bench.py`
(`fit` mode re-fits from stored raw data) → `results.json` (raw timings, fits, thresholds, 144-row N-table, empirical regret,
accuracy at production shape).

## 1. Operator and fixed order

`Ŵ[j,k] = Sc[j, ⌊k/16⌋]·C[j,k]` (`M × d_p`, `d_p = 16⌈d/16⌉`, zero-padded codes); storage as the C2 forward kernel: nibble
codes + the top 16 bits of each (1,8,7) scale (5 bits/weight). Computes `X̄ = Z̄·Ŵ` with **scale-before-round** (THM-C2
Theorem II.3a). Fixed order for every output `(k, i)`:

```
acc = 0 (or X_init);  for j = 0 .. M-1 ascending:  p = rn187(fl32(Zbar[i,j] * Sc[j, k/16]));  acc = fma(C[j,k], p, acc)
```

**Theorem 1 (bit identity; PROVEN).** The SIMD tiled kernel, the scalar C++ reference, the portable build and the numpy
fallback return identical bits. *Proof.* `p ∈ F` and codes have ≤ 2 significant bits, so `c·p` has ≤ 10 bits and is exact
(THM-C2 Lemma 0.2) ⇒ `fma(c, p, acc) = fl(acc + c·p)` (numpy without FMA agrees); each `(k, i)` belongs to exactly one
16-lane strip per K-tile; K-tiles run in ascending order carrying `acc` through memory (exact store/load); `jj` ascends
inside a strip; threads own disjoint column tiles (no cross-thread reduction); vector multiply and FMA are correctly
rounded and the integer `rn187` is the same function on every path. ∎

## 2. Kernel and tile budget (`BLOCK_M = 64` samples, `BLOCK_N = 64` features = 4 scale blocks, `BLOCK_K = 256` rows `j`)

```
parallel for column tile t:
  for k0 = 0, 256, ... (ascending):
    stage Wdec[jj][16 l per block] = LUT[codes]; s[jj][b] = scale            # decode once per weight per call
    for sample tile, block b, 16-sample vector i:
      acc[0..15] = (k0 == 0 && !accumulate) ? 0 : load xbt[16b + l][i]
      for jj < kk:  P = rn187(load(zt[k0 + jj][i]) * bcast(s[jj][b]))        # one rounding shared by 16 FMAs
                    for l < 16: acc[l] = fma(bcast(Wdec[jj][b][l]), P, acc[l])
      store acc
```

No data-dependent branch in the `jj` loop (fused vs dense is a template parameter). `TILE_BYTES = 65536` (decoded codes) +
4096 (scales) + 8192 (packed codes) + 65536 (`Z̄` tile) + 16384 (accumulator tile) = **156 KiB ≤ 192 KiB**
(`static_assert` in C++, asserted in Python, tested); thread-private scratch 68 KiB. Cost per call: `2NMd` FMA FLOPs +
`NMd/16` scale multiplies + `NMd/16` roundings (5 integer ops each); weight bytes 5/8 B per weight read exactly once;
`Z̄` re-read `⌈d/64⌉` times, `X̄` `2⌈M/256⌉` times. The low-rank adjoint `P = mm(Z̄, B)`, `X_lr = fl₃₂(α·mm(P, A))` is
included with (1,8,7) operand casts in ascending fixed order (bounds `(1+u')²(1+γ_{M−1}) − 1` for `P`, THM-C2
`c_lowrank(M, s)` for `X_lr`).

## 3. Rounding guarantee

**PROVEN** (THM-C2 II.3a with a sequential tree, each leaf through ≤ `M − 1` additions):
`|X̄ − Z̄Ŵ| ≤ [(1+ρ)(1+γ_{M−1}) − 1]|Z̄||Ŵ|`, `ρ = u + u₃₂` for binary32 `Z̄`, `ρ = u' = 1/257` for `Z̄ ∈ F`; tested
componentwise on 6 shapes × 2 `ρ`, row scalings to `κ = 10⁸`, scales `2^{±60}`, zero code rows. **MEASURED** at
`d = M ∈ {2880, 4096}`, `N = 16`: max err/bound 0.050 / 0.055; relative Frobenius error SBR `1.65·10⁻³` vs materialised
`2.22·10⁻³` (1.34× better, consistent with THM-C2's 1.35–1.40×); binary64 path `< 10⁻¹¹` vs the oracle for exact operands.

## 4. Theorem 2 — regret of calibrated dispatch (PROVEN; tested on 4000 random menus per `e` and 3000 two-strategy instances)

Finite strategy menu, true per-bucket costs `c_σ(n) = a_σ + b_σn` (`a, b ≥ 0`), fitted `ĉ_σ` with `|ĉ_σ(n) − c_σ(n)| ≤
e·c_σ(n)` for all `n ≥ 0` (implied by coefficientwise relative error `≤ e`); rule `σ̂(n) = argmin_σ ĉ_σ(n)`.

* **(a)** `c_σ̂(n) ≤ R(e)·min_σ c_σ(n)`, `R(e) = (1+e)/(1−e)`; summing over buckets, `J(σ̂) ≤ R(e)J*`. *Proof.*
  `c_σ̂ ≤ ĉ_σ̂/(1−e) ≤ ĉ_{σ*}/(1−e) ≤ (1+e)c_{σ*}/(1−e)`. Tight: `c_A = n`, `c_B = (R − ε)n` with `b̂_A = 1+e`,
  `b̂_B = (1−e)(R−ε)`.
* **(b)** Two strategies with one crossing (THM-C2 Lemma III.1: `a_A > a_B`, `b_A < b_B`, `n* = (a_A − a_B)/(b_B − b_A)`),
  with `κ_a = (a_A + a_B)/(a_A − a_B)`, `κ_b = (b_A + b_B)/(b_B − b_A)`: the fitted threshold satisfies
  `n̂*/n* ∈ [(1 − eκ_a)/(1 + eκ_b), (1 + eκ_a)/(1 − eκ_b)]` (upper end `∞` if `eκ_b ≥ 1`); misdispatch only for `n` strictly
  between `n*` and `n̂*`, with absolute regret `≤ (b_B − b_A)|n̂* − n*|`. Nearly equal slopes (`κ_b ≫ 1`) make the
  *location* of the threshold ill-conditioned while the cost regret stays `≤ R(e)`.
* **(c) Guarded rule** (copy-paste): materialise iff `ĉ_M < γ·ĉ_F`, `γ = (1−e)/(1+e)`. Then `c_σ̂(n) ≤ c_F(n)` for every `n`
  — **zero regression against pure fused at every N, including N = 1024, under calibration error** — and
  `c_σ̂ ≤ R(e)²c_opt`. *Proof.* If M is chosen, `c_M ≤ ĉ_M/(1−e) < γĉ_F/(1−e) ≤ c_F`; if F is chosen while M is optimal,
  `c_F ≤ ĉ_F/(1−e) ≤ ĉ_M/(γ(1−e)) ≤ R²c_M`. ∎

## 5. Calibration (MEASURED; Xeon 8488C, 2 threads, load ≈ 7.5, min over ≤ 25 repetitions per cell)

`a` in ns/weight per call, `b` in ns/(weight·row):

| d | fused fwd `a, b` | fused adj `a, b` | materialise `a` | dense fwd `a, b` | dense adj `a, b` |
|---|---|---|---|---|---|
| 2880 | 0.0595, 0.00722 | 0.137, 0.00943 | 0.101 | 0.0824, 0.00644 | 0.0985, 0.00952 |
| 4096 | 0.0168, 0.00701 | 0.0880, 0.00959 | 0.102 | 0.0490, 0.00689 | 0.285, 0.00845 |

Calibration error `e = 0.328` (dominated by materialisation noise), so `R(e) = 1.97`, `R(e)² = 3.90`. Fitted thresholds
`n*` (inference / training `ρ = 1` / training `ρ = 2`): `d = 2880`: 158 / 122 / 267; `d = 4096`: 1182 / 264 / 346. Since
`κ_b ∈ [17, 122]` (slopes differ by 1–8 %), the misdispatch interval at `e = 0.33` is `[8.5–19, ∞)` in every case: the
threshold location is **not identifiable on this machine**; only the regret bound is informative. Empirical regret of the
fitted rule over 24 `(d, n, mode)` points: max 1.36 (within `R(e)`); the guarded rule never materialises at `e = 0.33`
(it equals pure fused, max regret 1.15).

**Disagreements with the model (MEASURED).** The fused-adjoint slope is 1.33–1.37× the forward slope (6 extra µops — 1
multiply + 5 integer `rn187` ops — per 16 FMAs share the FMA ports); the fused adjoint has a per-call fixed cost
`a = 0.09–0.14` ns/weight from staging the decoded tile, yet still beats the dense adjoint at `n = 16` (4.2 vs 7.5 ms at
`d = 4096`); the dense-adjoint slope is close to the fused one.

## 6. N-table (fitted model, uniform `N_r = NK/E`, 144 rows)

Hybrid ≤ min(F, M) in every row (THM-C2 Theorem III.2) and the guarded rule ≤ F in every row. At `N = 1024` Hybrid = fused
in every configuration except `d = 2880, E = 64, K = 8`, training `ρ = 1` (Hy/F = 0.998). Example `d = 4096, E = 64, K = 8`
(ms, F / M / Hy): `N = 1024` inference 980.9 / 1109.3 / 980.9, training 2393 / 2576 / 2393; `N = 32768` inference
30830 / 30475 / 30475, training 73087 / 67929 / 67929 (−7.1 %). With `E = 256, K = 2` at `d = 4096`, Hy = F up to
`N = 32768`.

**Status.** PROVEN: Theorems 1 and 2(a–c), the tile budget, Hy ≤ min in the model. MEASURED: timings, fits, `e`,
thresholds, empirical regret, accuracy ratios (shared machine; recalibration on a quiet machine with `e ≲ 0.05` would make
the misdispatch interval finite where `κ_b < 20`).

## Follow-ups (appended to FRONTIER_QUEUE.md)

Skip tile staging when `n ≤ 16` (removes `a_adj`); AVX512-BF16 conversion for the rounding (fewer µops, DAZ semantics differ
on subnormals); shard-order reproducibility (a pipelined fixed shard chain gives identical bits, a tree all-reduce does
not); quiet-machine recalibration.

## Wave-5 fix (kill C5-K1)

The ctypes wrapper passed raw pointers without contiguity or dtype checks, so expert-bank views (`bank[:, e, :]`), Fortran-ordered
weights or `int32` scale words produced silently wrong gradients (0.22–0.36 of `max|Z̄||Ŵ|`). `adjoint` now coerces `codes`/`sc16`
to C-contiguous `uint8`/`uint16` (`_w`, with a range check), asserts their shapes against `Zbar`, and `_p` asserts C-contiguity;
the kernel and its fixed summation order are unchanged (suite: 25 tests pass). Wrapper: 220 lines.
