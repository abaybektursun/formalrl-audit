# PREC-A1 — floating-point analysis of the single-chunk 1-semiseparable contraction on a (1,8,7)-operand / binary32-accumulate matrix engine

Agent: `prec-a1` (coord1). Scripts and raw numbers: `/workspace/claude-work/scratch/coord1/prec-a1/` (index in §7).
Status labels: **PROVED** (proof given here), **VERIFIED** (numerically, scope stated), **FAILED** (counterexample given), **CONJECTURED**.

Notation: `u8 = 2^-8`, `v = u8/(1+u8)`, `u32 = 2^-24`, `γ_k = k·u32/(1-k·u32)`, `|·|` entrywise, `F8` = set of (1,8,7)-representable binary32 numbers,
`rn` = `rn_1_8_7`, `MM(A,B) = fl32(rn(A) rn(B))`. Splits `A_h = rn(A)`, `A_l = rn(A-A_h)`, `A_ll = rn(A-A_h-A_l)`, `E_A := A-A_h-A_l`.
Reference values are binary64 computed from the same binary32 inputs (validated against 40-digit mpmath: relative deviation of the
binary64 `Y`, `abar`, `L` references ≤ 2.6e-16, `ref_check.json`).

---------------------------------------------------------------------------------------------------------------------------

## 0. Verdicts

| Item | Verdict | Worst observed ratio (error / bound) | Correction / remark |
|---|---|---|---|
| H1 | **PROVED** absent product under/overflow | 0.9988 (random families), 0.9917–0.9922 (adversarial, sequential order, n=4096…2) | **FAILS under product underflow** (ratio 2.3e6): add `+ n(1+γ_{n-1})·2^-150` |
| H2 | **PROVED** | 0.9961 (adversarial), 0.9826 (random) | sharp constant is `2v+v²`; ratio vs sharpened bound 0.99997 |
| H3 | **PROVED** (exhaustion over whole binades + scaling) for `2^-117 ≤ \|A\| < (2-2^-8)·2^127` | `\|A_l\|/(u8\|A\|)` ≤ 0.9981; `\|E_A\|/(u8²\|A\|)` ≤ 0.49902 | sharper: `\|E_A\| ≤ u8²/2·\|A\|`. **Fails** for `\|A\| < 2^-118` (2-term bound), `\|A\| < 2^-110` (3-slice exactness), and at overflow (top 32768 binary32 values round to Inf). `A-rn(A)` is exact for every finite non-overflowing `A`, subnormals included |
| H4 asym, generic B | **PROVED** | 0.9941 | sharp: `v(1+u8²/2)+u8²/2`, ratio 0.99997 |
| H4 asym, B ∈ F8 | **PROVED**, loose by 2× | 0.4989 | sharp: `u8²/2 + γ'`, ratio 0.9902 |
| H4 sym (3 GEMM) | **PROVED**, loose by 1.5× | 0.6559 | sharp: `2u8² + u8⁴/4 + γ''` (no `u8³` term), ratio 0.9826; max error found `1.973·u8²·\|A\|\|B\|` |
| H5 power-of-two part | **PROVED**, bitwise verified (24 product trials × 4 schemes × 2 engines, 5 full-pipeline trials × 3 schemes) | exact | — |
| H5 non-power-of-two part | holds for 2-norm / balancing equilibration (ratio 1.00 ± 0.02); **FAILS as a universal statement** | — | max-abs scaling gives a reproducible 2–9 % gain; best-of-64 mantissa-aware row scale 4–30 %; lattice-structured data arbitrarily large gain (2.6e-3 → 2.5e-8). None is remotely enough to replace a split (need ≈ 400×) |
| E1 expectation "binary32 cumsum difference costs up to ~1e-5 at \|S\|~80" | **CONFIRMED** entrywise (max rel. err of `L` 4.4e-5 on entries ≥ 1e-6, rms 9e-6); effect on `Y` is 1.8e-6 (uniform −80) and up to 6.4e-6 (spiky) | — | cause is *representing S in binary32*, not the accumulation: a correctly rounded `S` is no better. Cancellation-free alternatives (all-binary32) bring it to the exp32 floor 5e-8 |
| Targets | representable regime: scheme D (3 fwd / 7 bwd GEMM, 1.67 per contraction) **passes** both targets empirically with ≥ 2.3× margin when `L` is computed cancellation-free; generic regime: only Ozaki-2 everywhere (3.00 per contraction) passes, forward margin only 1.16× | — | **no scheme is certified by a worst-case bound**; aligned-tie inputs make Ozaki-2 miss both targets (3.8e-5 / 6.0e-5) |

Things you did not ask for but should know:

1. The "uniform" profiles as literally specified (`a_t = S_C/C` with `S_C ∈ {-8,-80}`, `C ∈ {64,128,256}`) are **degenerate**: every `a_t` and every partial
   sum is exactly representable in binary32, so the binary32 cumsum is error-free and E1 shows nothing. I ran both the literal profiles (`u8x`, `u80x`, `tinyx`)
   and jittered ones (`a_t ∝ U(0.5,1.5)`, same `S_C`); the tables below use the jittered ones unless marked `x`.
2. On this box OpenBLAS `sgemm` accumulates in **strictly sequential inner-index order** whenever the inner dimension is ≤ 300 (bitwise equal to my explicit
   sequential simulator on 8 shapes covering every pipeline product, `blas_order_check.json`; not so for inner dimension 1024). All pipeline numbers are therefore
   for sequential accumulation; reverse and pairwise orders change the forward results of schemes D/E/sym by < 1.2e-7 (§3.6).
3. numpy's binary32 `exp` has max relative error 2.05e-7 = 3.4·u32 on [−87, 0] (sampled on 4·10⁵ points; not ≤ 1 ulp); this is the error floor of every `L`
   variant (≈ 4–5e-8 on `Y`).

---------------------------------------------------------------------------------------------------------------------------

## 1. Lemmas on `rn` and the splits (H3)

**Lemma 1 (rn).** Let `x` be binary32 with `2^-126 ≤ |x| < (2-2^-8)·2^127`. Then `rn(x) = x(1+δ)`, `|δ| ≤ v = u8/(1+u8)`, and `rn(2^k x) = 2^k rn(x)` whenever
`2^k x` is in the same range. For `|x| < 2^-126`, `|rn(x)-x| ≤ 2^-134` (the (1,8,7) subnormal half-spacing; no relative bound). For
`|x| ≥ (2-2^-8)·2^127` (bit pattern ≥ `0x7F7F8000`), `rn(x) = ±Inf`. **PROVED** (round-to-nearest to 8 significant bits; Higham, ASNA Thm 2.2) and
**VERIFIED** exhaustively (max ratio 0.996109 = 1/(1+u8) in every tested binade).

**Lemma 2 (splits).** Let `x` be a finite binary32 number that does not overflow under `rn`, `x = m·2^e`, `m` integer, `|m| < 2^24`
(`|m| ≥ 2^23` if normal).

1. `d := x - x_h = k·2^e` with `|k| ≤ 2^15`, hence `fl32(x - x_h) = d` **exactly** (always, including subnormals).
2. `|x_l| ≤ u8|x|` (always).
3. If `|x| ≥ 2^-117`: `|E_x| = |d - x_l| ≤ 2^(e+6) ≤ 2^-17|x| = (u8²/2)|x|`. If `2^-118 ≤ |x| < 2^-117` only `|E_x| ≤ u8²|x|`. For all `x`: `|E_x| ≤ max(u8²/2·|x|, 2^-134)`.
4. `d2 := d - x_l = k2·2^e`, `|k2| ≤ 2^6`, so `fl32(d - x_l) = d2` exactly, and if `|x| ≥ 2^-110` then `x_ll = d2`, i.e. `x = x_h + x_l + x_ll` **exactly**
   (the third slice needs only 7 bits).

*Proof.* (1) `x_h` is a multiple of the 8-bit ulp `2^(e+16)` and `|x-x_h| ≤ 2^(e+15)`; `x` is a multiple of `2^e`; so `d = k2^e`, `|k| ≤ 2^15`, which has ≤ 16
significant bits. (2) `rn` is monotone and `2^(e+15)` is a power of two. (3) If `|k| = 2^15` or `|k| < 2^8`, `d ∈ F8` and `E_x = 0`. Otherwise
`2^j ≤ |k| < 2^(j+1)`, `8 ≤ j ≤ 14`; the 8-bit grid in that binade has spacing `2^(j-7)·2^e`, so `|E_x| ≤ 2^(j-8)2^e ≤ 2^(e+6)`, and `|x| ≥ 2^(e+23)`.
This needs the (1,8,7) grid at `d` to be the 8-significant-bit grid, not the coarser subnormal grid `2^-133`; that is where the thresholds come from.
(4) `d2` is a multiple of `2^e` bounded by `2^(e+6)`: 7 significant bits, representable iff `2^e ≥ 2^-133`, i.e. `|x| ≥ 2^-110`. ∎

*Exhaustive verification* (`h3_exhaustive.py`, 25 s): all `2^23` mantissas of exponent fields 0…25, 127, 128, 253, 254 (plus the negative field 127).
For fields 24…252 all nonzero `d`, `d2` are ≥ `2^-126`, so the result for field 127 transfers by exact power-of-two scaling; fields ≤ 25 and ≥ 253 are
covered directly. Results: residual subtractions exact in every case; `max |x_l|/(u8|x|) = 0.99805`; `max |E_x|/(u8²|x|) = 0.499022` for fields ≥ 11
(`|x| ≥ 2^-116`), `0.499996` field 10, `0.999985` field 9, `1.99994` field 8, …, `255.0` field 1, `65536` subnormals; 3-slice identity violated for fields ≤ 16
and exact for fields ≥ 17; 32768 overflows in field 254; the underflow-safe form `|E_x| ≤ max(u8²/2|x|, 2^-134)` has no violation anywhere.

**Consequence for H3:** true as stated on `2^-118 ≤ |A| < (2-2^-8)2^127` (two-term part) and `|A| ≥ 2^-110` (three-slice part), and the two-term
residual constant can be halved. Ties and powers of two are harmless (ties-to-even only ever makes the error smaller than `v`). Relevance to A1:
`M = L∘G` with `S_C = -80` has entries down to `e^-80·|G| ≈ 2^-115·|G|`, i.e. inside the 3-slice failure band and at the edge of the 2-slice band; the
absolute errors there are ≤ `2^-134`, invisible in `Y`.

---------------------------------------------------------------------------------------------------------------------------

## 2. Single-product theorems (H1, H2, H4, H5)

Assumption (N): no scalar product `rn(a_ik)rn(b_kj)` underflows or overflows in binary32, and all split operands satisfy `|x| ≥ 2^-117` or `x = 0`.
`n` is the inner dimension. All bounds hold for **any** accumulation order and with or without FMA.

**Theorem 1 (H1). PROVED.** If `A, B ∈ F8` then `|MM(A,B) - AB| ≤ γ_{n-1}|A||B|`.
*Proof.* A product of two 8-bit significands has ≤ 16 bits, so it is exact in binary32 (an FMA `fl(s + ab)` therefore equals `fl(s + fl(ab))`). The computed sum of
`n` floating-point numbers in any order is `Σ x_k(1+θ_k)`, `|θ_k| ≤ γ_{n-1}`, because each summand passes through at most `n-1` additions (ASNA §4.2). ∎
*Sharpness:* `A = [1, t, …, t]`, `B = [1, t', …]ᵀ` with `t t' = 2^-24(1+2^-7)`, sequential order: every addition rounds up by almost a full `u32`; ratio 0.99219
(n=2) … 0.99170 (n=4096). *Underflow:* without (N) the theorem is false — `A = Bᵀ = 2^-75(1+2^-7)·[1,…,1]` (n=8, representable) gives ratio 2.3e6 (abs. error
5.52e-45). Corrected: `|MM(A,B) - AB| ≤ γ_{n-1}|A||B| + n(1+γ_{n-1})2^-150`.

**Theorem 2 (H2). PROVED.** For binary32 `A, B`: `|MM(A,B) - AB| ≤ (2v + v² + γ_{n-1}(1+v)²)|A||B| ≤ (2u8 + u8² + γ_{n-1}(1+u8)²)|A||B|`.
*Proof.* `rn(A) = A + ΔA`, `|ΔA| ≤ v|A|`, same for `B`; `rn(A)rn(B) - AB = ΔA·B + A·ΔB + ΔA·ΔB`; add Theorem 1 with `|rn(A)| ≤ (1+v)|A|`. ∎
*Sharpness:* all entries `1+2^-8+2^-23` (round up): ratio 0.99607 vs H2, 0.99997 vs the `v` form.

**Theorem 3 (H4, sharpened). PROVED.** Under (N):

| scheme | GEMMs | bound on `\|Ĉ - AB\|` in units of `\|A\|\|B\|` | your bound | worst ratio: yours / sharpened |
|---|---|---|---|---|
| asym (split A), generic B | 2 | `v(1+u8²/2) + u8²/2 + γ_n(1+v)(1+2u8)` | `u8+u8²+…` | 0.9941 / 0.99997 |
| asym, `B ∈ F8` | 2 | `u8²/2 + γ_n(1+2u8)` | `u8² + γ'` | 0.4989 / 0.9902 |
| sym (Ozaki-2) | 3 | `2u8² + u8⁴/4 + γ_{n+1}(1+u8)(1+3u8)` | `3u8² + O(u8³) + γ'` | 0.6559 / 0.9826 |
| 3-slice A, `B ∈ F8` | 3 | `γ_{n+1}(1+2u8+u8²/2)` (no rounding term at all) | — | — / 0.635 |

*Proof.* By Lemma 2, `A = A_h + A_l + E_A`, `|A_l| ≤ u8|A|`, `|E_A| ≤ (u8²/2)|A|`, `|A_h| ≤ (1+v)|A|`, and `A_h, A_l ∈ F8`.
Asym: `(A_h+A_l)rn(B) - AB = (A-E_A)ΔB - E_A B`. Sym: `AB - (A_hB_h + A_hB_l + A_lB_h) = A_lB_l + E_A B + (A_h+A_l)E_B`, bounded by
`u8² + u8²/2 + (1+u8²/2)u8²/2`. Accumulation: each GEMM is exact-product (Theorem 1), and the `g-1` additions of `g` GEMM results give every scalar product at
most `n-2+g` additions; `|A_h|+|A_l| ≤ (1+2u8)|A|`, `|B_h|+|B_l| ≤ (1+2u8)|B|`. ∎
*Sharpness of `2u8²`:* `a = b = 1 + 2^-8 - 2^-15 + 2^-17` gives `a_h = 1`, `a_l = 2^-8 - 2^-15`, `E_a = 2^-17`, all three neglected terms positive: error
`1.973·u8²·ab`. A search over all pairs in the family `1 + k2^-23`, `|k| ≤ 2^15` finds the same maximum. The `3u8²` in H4 cannot be attained because
`|A_l| ≈ u8|A|` and `|E_A| ≈ u8²|A|` are mutually exclusive.

**Theorem 4 (H5, first half). PROVED.** Let `D1, D, D2` be diagonal with power-of-two entries and assume no under/overflow. Then `rn(D1 A D) = D1 rn(A) D`,
the splits commute likewise, and for a fixed accumulation order `MM(D1 A D, D^-1 B D2) = D1·MM(A,B)·D2` **bitwise**; the same holds for asym, sym, 3-slice, and
for the whole pipeline (`Cm → D1 Cm D`, `Bm → D2 Bm D^-1`, `X → D2^-1 X D3` gives `Ŷ → D1 Ŷ D3`).
*Proof.* Multiplication by `2^k` is exact and commutes with rounding in both formats; inside entry `(i,j)` every scalar product carries the same factor
`d1_i d2_j` (the inner factors cancel exactly within each product), so the whole summation is an exact rescaling. ∎ Verified bitwise in every trial.
In particular an inner-only scaling `MM(AD, D^-1B)` returns the *identical* matrix.

**H5, second half (non-power-of-two) — numerically, 40 seeds, 64×128×64, 1-term MM, error measure rms of `err/(|A||B|)`; ratio = equilibrated/plain:**

| data | row 2-norm | column 2-norm | inner balancing | max-abs rows & columns |
|---|---|---|---|---|
| Gaussian | 0.996 ± 0.015 | 0.997 ± 0.015 | 1.000 ± 0.020 | **0.950 ± 0.018** |
| graded (rows, inner, cols × 10^U(−4,4)) | 1.000 ± 0.015 | 0.995 ± 0.017 | 1.000 ± 0.020 | 0.984 ± 0.019 |
| entrywise range 10^U(−3,3) | 0.999 ± 0.021 | 0.994 ± 0.022 | 1.001 ± 0.025 | **0.908 ± 0.026** |

(± is the standard deviation over seeds; standard error is 0.0024–0.0041.) Norm-based equilibration: no effect, as conjectured. Max-abs scaling is a small but
real gain: the dominant entry of each row becomes exactly ±1 and the other large entries sit just below a binade boundary where the relative rounding error is
halved. Two further counterexamples to "never helps": (i) picking, per row, the best of 64 scalar scales in [1,2) lowers the rms relative rounding error by
30 % (row length 16), 15 % (64), 11 % (128), 4 % (1024) — a selection effect; (ii) `A = 0.3·sign` matrix: scaling by `1/0.3` makes `A` representable and the error
drops from 2.6e-3 to 2.5e-8. **Conclusion:** equilibration cannot change the order `u8` of the 1-term error for generic data (statement holds in the sense that
matters), but the literal claim "no improvement beyond noise" is false.

**Random-family stress test** (`h_tests.py`, 5 seeds × 7 shapes `n ∈ {1,2,8,64,128,1024,4096}` × 10 families × 5 accumulation orders; families: Gaussian,
nonnegative, entrywise dynamic range 10^±3/±8/±12, graded inner scaling 10^±6, `A·A⁺` with κ = 1e4, 1e8 (median `|A||B|/|AB|` ≈ 2e8), ties, double-ties). Maximum of
error/bound per family:

| family | H1 | H2 | H4 asym | H4 asym B∈F8 | H4 sym | sharpened: H2 | asym | asym B∈F8 | sym | 3-slice |
|---|---|---|---|---|---|---|---|---|---|---|
| gauss | 0.604 | 0.887 | 0.888 | 0.435 | 0.474 | 0.890 | 0.893 | 0.866 | 0.710 | 0.478 |
| range3 | 0.991 | 0.900 | 0.953 | 0.472 | 0.432 | 0.903 | 0.959 | 0.937 | 0.647 | 0.619 |
| range8 | 0.994 | 0.894 | 0.982 | 0.467 | 0.476 | 0.897 | 0.988 | 0.919 | 0.711 | 0.635 |
| range12 | 0.982 | 0.875 | 0.976 | 0.476 | 0.422 | 0.878 | 0.982 | 0.945 | 0.632 | 0.620 |
| graded6 | 0.846 | 0.905 | 0.915 | 0.443 | 0.385 | 0.908 | 0.920 | 0.882 | 0.577 | 0.479 |
| cond1e4 / 1e8 | 0.093 / 0.102 | 0.900 | 0.900 | 0.381 | 0.319 | 0.903 | 0.905 | 0.760 | 0.478 | 0.488 |
| ties | 0.9988 | 0.970 | 0.985 | 0.038 | 0.318 | 0.974 | 0.990 | 0.057 | 0.476 | 0.552 |
| double-ties | 0.143 | 0.983 | 0.992 | 0.499 | 0.651 | 0.986 | 0.998 | 0.990 | 0.975 | 0.328 |

(The nonnegative family gives the same row as Gaussian, because the maxima occur at `n ≤ 2` where signs do not matter.)
No ratio exceeds 1 anywhere. The maxima are attained at `n ≤ 2`; the γ terms are very loose for random data at large `n`
(H1 ratio 0.16 at n=64, 0.105 at n=128, 0.020 at n=4096), while the sequential adversarial construction keeps 0.992 at every `n`.

---------------------------------------------------------------------------------------------------------------------------

## 3. Pipeline experiments

Setup (`pipeline.py`): `C ∈ {64,128,256}`, `n, p ∈ {64,128}` (12 shapes), 10 seeds, i.e. 120 cases per (profile, regime) cell; inputs `Cm, Bm, X, Ybar` i.i.d. N(0,1)
binary32 ("gen") or the same rounded with `rn` ("rep"); `H_0 = 0`, no resets. Profiles: `u8` (`S_C = -8`, `a_t ∝ U(0.5,1.5)`), `u80` (`S_C = -80`),
`spiky` (`a_t = -0.01·U(0.5,1.5)`, three random `a_t = -20`, so `S_C ≈ -61…-63`), `tiny` (`a_t = -1e-4·U(0.5,1.5)`), plus the literal exact-uniform
`u8x`, `u80x`, `tinyx` for E1. Tail behaviour: a further 1300 seeds per (profile, regime) over four shapes (`tail_study.py`).

### 3.1 E1 — error of `L`

Methods (everything binary32 unless stated):

| tag | definition | engine-legal | worst-case error of the exponent `D_ij = S_i - S_j` |
|---|---|---|---|
| `c32` | binary32 cumsum, `exp(fl(S_i - S_j))` | yes | `u32(Σ_{r=j+1..i}\|S_r\| + \|D_ij\|)` — grows with the **offset** `\|S\|`, even for `i = j+1` |
| `c64cast` | binary64 cumsum, rounded to binary32, binary32 difference | no | `u32(\|S_i\| + \|S_j\| + \|D_ij\|)` |
| `c64` | binary64 cumsum **and** difference, then binary32 exp | no | `u32\|D_ij\|` |
| `ds32` | double-single (TwoSum) cumsum, TwoDiff difference, ≈ 10 flops per entry | yes | ≈ `2u32\|D_ij\|` (sketch, not fully proved; results bitwise identical to `c64` in every run) |
| `lrec32` | log-domain column recurrence `D_ij = D_{i-1,j} + a_i`, `D_jj = 0`; then exp | yes | `γ_{i-j-1}\|D_ij\|` (**PROVED**: same-sign summands, `D_{j+1,j} = a_{j+1}` exact) |
| `rec32` | multiplicative recurrence `L_ij = L_{i-1,j}·exp(a_i)` | yes | relative error of `L_ij` ≤ `(i-j)(u32 + ε_exp)`, `ε_exp ≤ 3.4u32` measured — **not** damped by `\|D\|` |

Maxima over the 240 cases per profile (both regimes). "relevant" = entries with `L_ij ≥ 1e-6`. "Y effect" / "abar effect" = relative L2 error of `Y` / `abar`
when only `L` is replaced and everything else is exact.

| profile | method | max rel. err `L` (all) | max (relevant) | rms (relevant) | Y effect max (median) | abar effect max |
|---|---|---|---|---|---|---|
| u8 | c32 | 5.2e-06 | 5.2e-06 | 2.3e-06 | 6.0e-07 (2.8e-07) | 1.4e-06 |
| u8 | c64cast | 7.1e-07 | 7.1e-07 | 1.9e-07 | 1.6e-07 (1.5e-07) | 2.9e-07 |
| u8 | c64 = ds32 | 4.2e-07 | 4.2e-07 | 9.6e-08 | 5.0e-08 (4.7e-08) | 1.2e-07 |
| u8 | lrec32 | 4.7e-06 | 4.7e-06 | 9.8e-07 | 9.5e-08 (6.4e-08) | 2.7e-07 |
| u8 | rec32 | 2.4e-06 | 2.4e-06 | 7.1e-07 | 2.2e-07 (1.3e-07) | 3.8e-07 |
| u80 | c32 | 6.7e-05 | **4.4e-05** | 9.0e-06 | **1.8e-06** (8.4e-07) | 3.7e-06 |
| u80 | c64cast | 8.0e-06 | 7.7e-06 | 2.0e-06 | 1.6e-06 (1.0e-06) | 4.4e-06 |
| u80 | c64 = ds32 | 4.0e-06 | 6.4e-07 | 2.0e-07 | 4.2e-08 (3.0e-08) | 7.5e-08 |
| u80 | lrec32 | 7.2e-05 | 4.6e-06 | 7.7e-07 | 4.7e-08 (3.1e-08) | 1.0e-07 |
| u80 | rec32 | 4.6e-06 | 1.9e-06 | 4.7e-07 | 7.2e-08 (3.3e-08) | 1.4e-07 |
| spiky | c32 | 3.9e-05 | **2.4e-05** | 8.2e-06 | **6.4e-06** (2.6e-06) | **1.2e-05** |
| spiky | c64cast | 4.8e-06 | 3.9e-06 | 1.6e-06 | 1.7e-06 (1.1e-06) | 5.7e-06 |
| spiky | c64 = ds32 | 2.1e-06 | 2.2e-07 | 5.2e-08 | 4.8e-08 (4.4e-08) | 1.3e-07 |
| spiky | lrec32 | 3.9e-05 | 9.1e-07 | 1.5e-07 | 7.6e-08 (4.8e-08) | 2.6e-07 |
| spiky | rec32 | 2.7e-06 | 1.9e-06 | 5.4e-07 | 3.9e-07 (1.7e-07) | 9.7e-07 |
| tiny | c32 / c64cast / c64 / ds32 / lrec32 | 1.2–1.3e-07 | same | 4.3e-08 | 4.4e-08 (4.2e-08) | 1.1e-07 |
| tiny | rec32 | 3.0e-06 | 3.0e-06 | 1.1e-06 | 1.1e-06 (2.5e-07) | 1.3e-06 |
| u8x, u80x | c32 / c64cast / c64 / ds32 / lrec32 (cumsum exact — degenerate) | 1.4–1.5e-07 | 1.4e-07 | 4.8–7.1e-08 | 5.3–7.0e-08 | 7.8–8.8e-08 |
| u8x | rec32 | 2.1e-05 | 2.1e-05 | 8.3e-06 | **1.7e-06** (4.0e-08) | 4.8e-06 |
| u80x | rec32 | 3.0e-05 | 5.1e-06 | 2.9e-06 | 2.2e-07 (7.0e-08) | 5.1e-07 |
| tinyx | c32 … lrec32 | 1.1–1.3e-07 | same | 4.3–4.5e-08 | 4.4–4.5e-08 | 0.95–1.1e-07 |
| tinyx | rec32 | 5.2e-06 | 5.2e-06 | 2.0e-06 | **2.0e-06** (9.7e-07) | 2.7e-06 |

Findings (**VERIFIED** on the stated inputs; the `lrec32` bound is **PROVED**):

* Your expectation holds entrywise: `c32` gives relative errors of `L` up to 4.4e-5 on entries that matter at `|S| ≈ 80`. The damage to `Y` is smaller
  (≤ 1.8e-6) for uniformly fast decay because few entries per row matter, and largest for **slow decay after a large offset** (`spiky`: 6.4e-6 on `Y`,
  1.2e-5 on `abar`; in the 1300-seed tail up to 2.5e-5 on `abar`). It grows slowly with `C` (u80: 7.4e-7, 1.2e-6, 1.8e-6 for C = 64, 128, 256).
* A binary64 cumsum does **not** help unless the *difference* is also formed in binary64 (`c64cast` ≈ `c32` for `u80`): the error is the half-ulp of `S`
  (3.8e-6 at `|S| ∈ [64,128)`), an absolute exponent error that hits near-diagonal entries with `L ≈ 1`.
* `lrec32` and `ds32` are binary32-only, cost `O(C²)` elementwise work, and reach the exp32 floor (≤ 9.5e-8 on `Y`).
* The multiplicative recurrence is fine for jittered decays (≤ 3.9e-7) but accumulates the *same* exp rounding error coherently when the `a_t` are equal:
  2.0e-6 on `Y` (`tinyx`, C = 256), 1.7e-6 (`u8x`, C = 256), growing linearly in `C`.

### 3.2 E2 — forward error `||Ŷ - Y||_F / ||Y||_F`, max (median) over 120 cases per row

`L` by `lrec32`:

| regime | profile | 1-term (2 GEMM) | asym (4) | sym / Ozaki-2 (6) | D: G 1-term, M 2-slice (3) | E: G 1-term, M 3-slice (4) |
|---|---|---|---|---|---|---|
| gen | u8 | 3.6e-03 (3.3e-03) | 2.5e-03 (2.4e-03) | 6.8e-06 (6.3e-06) | 3.1e-03 (2.9e-03) | 3.1e-03 (2.9e-03) |
| gen | u80 | 4.0e-03 (3.4e-03) | 2.9e-03 (2.4e-03) | 8.0e-06 (6.3e-06) | 3.6e-03 (2.9e-03) | 3.6e-03 (2.9e-03) |
| gen | spiky | 3.7e-03 (3.3e-03) | 2.5e-03 (2.4e-03) | 6.8e-06 (6.3e-06) | 3.1e-03 (2.9e-03) | 3.1e-03 (2.9e-03) |
| gen | tiny | 3.5e-03 (3.3e-03) | 2.5e-03 (2.4e-03) | 6.7e-06 (6.3e-06) | 3.0e-03 (2.9e-03) | 3.0e-03 (2.9e-03) |
| rep | u8 | 1.8e-03 (1.7e-03) | = D | = D | 2.7e-06 (2.5e-06) | 1.3e-07 (1.1e-07) |
| rep | u80 | 2.0e-03 (1.7e-03) | = D | = D | 3.1e-06 (2.5e-06) | 1.1e-07 (8.0e-08) |
| rep | spiky | 1.8e-03 (1.7e-03) | = D | = D | 2.8e-06 (2.4e-06) | 1.2e-07 (9.6e-08) |
| rep | tiny | 1.7e-03 (1.7e-03) | = D | = D | 2.7e-06 (2.5e-06) | 1.3e-07 (1.1e-07) |

(In the representable regime the low slices of `Cm, Bm, X` vanish, so asym, sym and D return bitwise identical results.)

`L` by `c32`: identical to two digits except where the exponent error shows: gen/spiky sym 9.2e-06 (6.9e-06); rep/u8 E 6.1e-07; rep/u80 D 3.1e-06 (2.7e-06),
E 1.8e-06; rep/spiky D **6.9e-06** (3.5e-06), E 6.4e-06 (2.6e-06).

### 3.3 A statistical model that predicts every median (**VERIFIED**, not a bound)

Measured on 2²¹ Gaussian samples: rms of the one-slice rounding error, `ρ1 = rms(x_h - x)/rms(x)/u8 = 0.4256`; rms of the two-slice residual,
`ρ2 = rms(E_x)/rms(x)/u8² = 0.1608`. If rounding residuals are treated as independent zero-mean and the summands have random signs, the relative L2
error of a contraction equals the root-sum-square of the per-operand relative residuals, independent of `C, n, p`, the decay profile and the conditioning:

| quantity | model | predicted | measured median |
|---|---|---|---|
| gen, 1-term forward (4 rounded operands) | `2ρ1·u8` | 3.32e-3 | 3.32–3.35e-3 |
| gen, asym forward | `√2·ρ1·u8` | 2.35e-3 | 2.35–2.36e-3 |
| gen, D forward (G 1-term, X rounded) | `√3·ρ1·u8` | 2.88e-3 | 2.88–2.91e-3 |
| gen, sym forward (two Ozaki-2 products) | `√2·(2ρ2² + ρ1⁴)^½·u8²` | 6.27e-6 | 6.25–6.29e-6 |
| rep, 1-term forward (only M rounded) | `ρ1·u8` | 1.66e-3 | 1.65–1.66e-3 |
| rep, D forward (only `E_M`) | `ρ2·u8²` | 2.453e-6 | 2.44–2.45e-6 |
| gen, sym `abar` | same as sym forward | 6.27e-6 | 6.2–7.3e-6 |

### 3.4 E3 — error of `abar`, and its condition numbers

Definitions (0-based `r`, `W = L∘G∘Z`): `R_r = Σ_{i≥r>j}|W_ij|`, `T_r = Σ_{i≥j≥r}|W_ij|` (the triangle that rowsum−colsum adds and subtracts, diagonal
included), `κ_rect(r) = R_r/|abar_r|`, `κ_rowcol(r) = (R_r + 2T_r)/|abar_r|`, aggregated `K_rect = ||R||_2/||abar||_2`,
`K_rowcol = ||R+2T||_2/||abar||_2`, and `K_gemm = ||Σ_rect L∘(|C||B|ᵀ∘|Z| + |G|∘|Ybar||X|ᵀ)||_2/||abar||_2` (sensitivity to GEMM operand perturbations).

Rigorous structure (**PROVED**, first order): with `Ŵ = W + ΔW`, both reductions satisfy
`|abar_hat_r - abar_r| ≤ Σ_rect|ΔW| + γ_{2C}·N_r` with `N_r = R_r` (rect) or `N_r = R_r + 2T_r` (rowcol): entry errors of `Ŵ` inside the triangle cancel exactly in
rowsum−colsum because the same computed `Ŵ` is added and subtracted; only the *summation* rounding sees the triangle. Hence the GEMM scheme and `L` fix the leading
term for both reductions and the reduction matters at the `u32·κ` level only.

`abar` relative L2 error, max (median) over 120 cases, `L` by `lrec32`; last two columns: worst componentwise relative error over `r ≥ 1` and all cases:

| regime | profile | G,Z scheme | rowcol L2 | rect L2 | rowcol worst component | rect worst component |
|---|---|---|---|---|---|---|
| gen | u8 | 1-term | 5.8e-03 (3.2e-03) | 5.8e-03 (3.2e-03) | 6.5e+01 | 6.5e+01 |
| gen | u8 | asym | 4.4e-03 (2.3e-03) | 4.4e-03 (2.3e-03) | 4.3e+01 | 4.3e+01 |
| gen | u8 | sym | 1.2e-05 (6.2e-06) | 1.2e-05 (6.2e-06) | 6.1e-02 | 6.0e-02 |
| gen | u80 | 1-term | 5.1e-03 (3.4e-03) | 5.1e-03 (3.4e-03) | 3.5e+01 | 3.5e+01 |
| gen | u80 | asym | 3.7e-03 (2.3e-03) | 3.7e-03 (2.3e-03) | 2.2e+01 | 2.2e+01 |
| gen | u80 | sym | 1.1e-05 (6.5e-06) | 1.1e-05 (6.3e-06) | 5.6e-02 | 5.6e-02 |
| gen | spiky | 1-term | 8.9e-03 (3.4e-03) | 8.9e-03 (3.4e-03) | 6.1e+04 | 2.6e+01 |
| gen | spiky | asym | 6.7e-03 (2.5e-03) | 6.7e-03 (2.5e-03) | 5.2e+04 | 1.6e+01 |
| gen | spiky | sym | 2.3e-05 (6.3e-06) | 2.3e-05 (6.3e-06) | **7.0e+04** | 4.3e-02 |
| gen | tiny | 1-term | 1.4e-02 (3.1e-03) | 1.4e-02 (3.1e-03) | 9.3e+01 | 9.3e+01 |
| gen | tiny | asym | 9.8e-03 (2.1e-03) | 9.8e-03 (2.1e-03) | 2.9e+01 | 2.9e+01 |
| gen | tiny | sym | 1.7e-05 (7.3e-06) | 1.7e-05 (7.2e-06) | 3.3e-01 | 3.3e-01 |
| rep | u8 | 1 GEMM each | 2.1e-06 (4.4e-07) | 4.3e-07 (1.7e-07) | 7.8e-03 | 4.1e-03 |
| rep | u80 | 1 GEMM each | 4.3e-06 (1.4e-06) | 2.1e-07 (1.3e-07) | 4.3e-02 | 5.1e-03 |
| rep | spiky | 1 GEMM each | 1.4e-06 (3.2e-07) | 4.3e-07 (1.5e-07) | **5.1e+04** | 1.1e-03 |
| rep | tiny | 1 GEMM each | 9.4e-07 (2.5e-07) | 5.8e-07 (2.0e-07) | 1.6e-02 | 8.7e-04 |

With `L` by `c32` the rep rows become: u8 1.7e-06 / 1.4e-06, u80 5.0e-06 / 3.7e-06, spiky **1.3e-05 / 1.2e-05**, tiny 9.2e-07 / 5.5e-07 (rowcol / rect);
the gen rows change by < 10 %.

Condition numbers (generic regime; median [max] over 120 cases) and the summation-only error (exact `W` rounded to binary32, binary32 reductions):

| profile | `K_rect` | `K_rowcol` | median_r `κ_rect` | median_r `κ_rowcol` | `K_gemm` | sum-only rect L2 (max) | sum-only rowcol L2 (max) | rect worst component | rowcol worst component |
|---|---|---|---|---|---|---|---|---|---|
| u8 | 18.1 [55.7] | 194 [592] | 22.8 | 206 | 279 [768] | 1.8e-07 | 2.3e-06 | 1.9e-03 | 1.6e-02 |
| u80 | 2.27 [5.08] | 269 [542] | 3.25 | 401 | 33.3 [81.9] | 8.8e-08 | 3.7e-06 | 7.3e-04 | 7.2e-03 |
| spiky | 18.7 [70.1] | 133 [394] | 19.1 | 154 | 275 [975] | 2.7e-07 | 1.6e-06 | 6.2e-04 | **5.5e+04** |
| tiny | 39.2 [137] | 126 [436] | 45.1 | 124 | 642 [2120] | 7.9e-07 | 8.3e-07 | 9.0e-03 | 1.0e-02 |

Do the errors scale with the condition numbers? (960 cases for the first three lines.)

* Componentwise bound: `|err_r| ≤ 3.15·u32·R_r` (rect) and `≤ 1.63·u32·(R_r+2T_r)` (rowcol) in every case — far inside `γ_{2C}` (ratio ≤ 0.023 / 0.013). **Yes, as upper bounds.**
* L2 level: `err/(u32·K)` has median 0.111, 5–95 % range 0.044–0.64, max 1.05 for rect; median 0.043, range 0.014–0.136, max 0.37 for rowcol. An affine fit gives
  `err ≈ u32·(1.07 + 0.040·K_rect)` (corr 0.79) and `err ≈ u32·(0.88 + 0.050·K_rowcol)` (corr 0.53): a floor of about one `u32` plus a term proportional to `K`.
  **Proportional only within a factor ≈ 3–6 either way** — the summation errors behave like a random walk, not like the worst case.
* Full pipeline, gen/sym (200–500 seeds per shape): log-log slope of the `abar` error against `K_rect` is 0.93–1.24 for u8, u80, tiny (correlation 0.57–0.75) and
  0.42–0.51 for spiky (correlation 0.43–0.52). **Roughly linear in `K_rect` for the non-spiky profiles.**
* Practical consequence: in L2 both reductions are far below 5e-5 once `G`, `Z`, `L` are accurate. In the representable regime rowcol is 1.4–10× worse than rect in
  the median (u80: 1.3e-6 vs 1.3e-7) and up to 27× at the maximum (5.5e-6 vs 2.0e-7; over all profiles the maxima are 5.5e-6 vs 1.2e-6, 1300 seeds). Rowcol
  **loses all relative accuracy on small components**: at a spike (`a_r = -20`) the true `abar_r` is ~1e-9 of the others and rowcol returns rounding noise
  (relative error 5e4), while the worst component of rect is 1.1e-3 on the spiky profile (5.1e-3 over all profiles, representable regime). `abar_0`, which is
  exactly 0, comes out as noise from rowcol and as exact 0 from rect.

### 3.5 Tails over 1300 seeds per cell (`tail_study.py`: shapes (64,64,64)×500, (128,64,128)×300, (256,64,64)×300, (256,128,128)×200)

median / 99th percentile (worst shape) / maximum:

| profile | gen sym fwd, `lrec32` | gen sym fwd, `c32` | gen sym abar (rect) | rep D fwd, `lrec32` | rep D fwd, `c32` | rep abar rect, `lrec32` | rep abar rowcol, `lrec32` | rep abar rowcol, `c32` |
|---|---|---|---|---|---|---|---|---|
| u8 | 6.3e-06 / 6.8e-06 / 7.1e-06 | 6.3e-06 / 6.8e-06 / 7.1e-06 | 6.2e-06 / 1.3e-05 / 1.3e-05 | 2.5e-06 / 2.8e-06 / 3.3e-06 | 2.5e-06 / 2.8e-06 / 3.3e-06 | 1.8e-07 / 3.5e-07 / 6.7e-07 | 5.5e-07 / 2.1e-06 / 2.7e-06 | 7.5e-07 / 2.4e-06 / 2.6e-06 |
| u80 | 6.3e-06 / 7.6e-06 / **8.6e-06** | 6.4e-06 / 7.6e-06 / 8.6e-06 | 6.3e-06 / 1.0e-05 / 1.2e-05 | 2.4e-06 / 3.4e-06 / **4.4e-06** | 2.7e-06 / 3.4e-06 / 4.3e-06 | 1.3e-07 / 1.9e-07 / 2.0e-07 | 1.3e-06 / 4.7e-06 / 5.5e-06 | 2.4e-06 / 4.9e-06 / 6.5e-06 |
| spiky | 6.3e-06 / 6.7e-06 / 6.9e-06 | 7.0e-06 / 1.1e-05 / **1.27e-05** | 6.4e-06 / 1.8e-05 / 2.5e-05 | 2.5e-06 / 2.7e-06 / 2.8e-06 | 3.9e-06 / 9.1e-06 / **1.11e-05** | 1.7e-07 / 4.3e-07 / 9.6e-07 | 3.6e-07 / 1.4e-06 / 2.3e-06 | 3.5e-06 / 1.6e-05 / 2.5e-05 |
| tiny | 6.3e-06 / 6.7e-06 / 6.8e-06 | 6.3e-06 / 6.7e-06 / 6.8e-06 | 6.3e-06 / 2.2e-05 / **3.1e-05** | 2.5e-06 / 2.6e-06 / 2.7e-06 | 2.5e-06 / 2.6e-06 / 2.7e-06 | 2.3e-07 / 7.9e-07 / 1.2e-06 | 3.1e-07 / 1.2e-06 / 2.2e-06 | 3.2e-07 / 1.3e-06 / 1.9e-06 |

Fraction of seeds above target: gen sym forward with `c32`, spiky: 0–2.0 % depending on shape; rep D forward with `c32`, spiky: 0–0.67 %; every other cell 0 %.
One further generic sym case outside this study reached `abar` error 3.3e-5 (`extras.py order`, C=256, n=p=128, tiny).

### 3.6 Accumulation order and adversarial inputs

* Order (`engine_order.json`, 3 seeds, two shapes, three profiles): replacing sequential-forward by sequential-reverse or pairwise changes sym forward by < 0.05e-6
  and D forward by < 0.02e-6; E forward ranges over 0.7e-7 … 2.2e-7; the generic sym `abar` error moves by < 3 %, the `u32`-level `abar` errors of the
  representable regime by up to 45 % (all ≤ 3.3e-6).
* In-situ check of Theorem 3 on the actual `Ŷ = MM(M̂_h,X)+MM(M̂_l,X)` of every case: max ratio 0.64 (rep, vs `u8²/2+γ_C(1+2u8)`), 0.99 (gen, vs the generic-B bound).
* **Aligned-tie inputs** (`adversarial_pipeline.json`; all entries `(1+2^-8-2^-15+2^-17)·2^k`, `k ∈ {-2..2}`, positive; "tie-up" = `(1+2^-8+2^-23)·2^k`):

| input | 1-term fwd / abar | asym | sym (Ozaki-2) | full 2×2 split (4 GEMM per product) |
|---|---|---|---|---|
| double-tie | 1.15e-2 / 1.54e-2 | 7.7e-3 / 7.7e-3 | **3.78e-5 / 6.02e-5** | 2.28e-5 / 3.04e-5 |
| tie-up | 1.17e-2 / 1.57e-2 | 7.8e-3 / 7.8e-3 | **1.57e-5 / 3.10e-5** | 0.6–0.9e-6 / 0.5–0.8e-6 |

  (same to 3 digits for C = 64 and 256, profiles u8 and tiny). So in the generic regime Ozaki-2 misses the forward target by 3.8× and the `abar` target by 1.2× on a
  perfectly well-conditioned (all-positive) input: the worst-case constant `2u8² = 3.05e-5` per product is already above 1e-5.
* Nonnegative representable inputs (condition number 1), scheme D: forward 2.6e-7 … 7.2e-7, `abar` rect 3.9e-8 … 9.6e-8 — far *better* than the random-sign case,
  because relative residuals average down. The rigorous bound for this case is `u8²/2 + γ_C(1+2u8) + γ_{n-1} + 4u32` = 1.5e-5 (C=64, n=64), 3.1e-5 (C=256, n=128),
  dominated by the worst-case accumulation term `γ_C`.

---------------------------------------------------------------------------------------------------------------------------

## 4. E4 — scheme table

Errors are the maxima over every run made (120 cases × 4 profiles from §3.2/3.4, plus 1300 seeds × 4 profiles for sym-gen and D-rep), with the recommended
`L = lrec32` and, in brackets, with `L = c32`. `abar` by the rectangle sum (rowcol in brackets where it differs). Targets: forward < 1e-5, `abar` < 5e-5.
GEMM counts are dense GEMM-equivalents; `abar` needs no GEMM beyond `G` and `Z`; backward = `Z`, `Xbar = MᵀYbar`, `Cbar = N Bm`, `Bbar = NᵀCm`.

| regime | scheme | fwd GEMM (2 contr.) | bwd GEMM (4 contr.) | avg per contraction | forward error | `abar` error | `Xbar` / `Cbar` / `Bbar` error | forward < 1e-5 | `abar` < 5e-5 |
|---|---|---|---|---|---|---|---|---|---|
| gen | 1-term everywhere | 2 | 4 | 1.00 | 4.0e-03 | 1.4e-02 | 4.0e-03 / 4.1e-03 / 4.0e-03 | FAIL | FAIL |
| gen | asym 2-term (split left operand) | 4 | 8 | 2.00 | 2.9e-03 | 9.8e-03 | 2.9e-03 / 2.8e-03 / 2.7e-03 | FAIL | FAIL |
| gen | sym 2-term (Ozaki-2) everywhere | 6 | 12 | **3.00** | 8.6e-06 [1.27e-05] | 3.3e-05 [3.1e-05] | 8.3e-06 / 7.9e-06 / 7.8e-06 | PASS, margin 1.16× [FAIL with `c32`: up to 2 % of spiky seeds] | PASS, margin 1.5× |
| gen | D: G,Z 1-term, M,N 2-slice | 3 | 7 | 1.67 | 3.6e-03 | 1.4e-02 | 3.6e-03 / 3.7e-03 / 3.6e-03 | FAIL | FAIL |
| gen | E: G,Z 1-term, M,N 3-slice | 4 | 10 | 2.33 | 3.6e-03 | 1.4e-02 | 3.6e-03 / 3.7e-03 / 3.6e-03 | FAIL | FAIL |
| rep | 1-term everywhere | 2 | 4 | 1.00 | 2.0e-03 | as D (same `G`, `Z`) | 2.0e-03 / 2.0e-03 / 2.1e-03 | FAIL | PASS |
| rep | **D: G,Z 1 GEMM; M,N 2-slice** | 3 | 7 | **1.67** | 4.4e-06 [1.11e-05] | 1.2e-06 (rowcol 5.5e-06) [2.5e-05] | 3.0e-06 / 3.2e-06 / 3.2e-06 | PASS, margin 2.3× [FAIL with `c32`: up to 0.7 % of spiky seeds] | PASS, margin 40× (rect, `lrec32`), 9× (rowcol), 2× (`c32`) |
| rep | E: G,Z 1 GEMM; M,N 3-slice | 4 | 10 | 2.33 | 1.3e-07 [6.4e-06] | as D | 2.2e-07 / 1.3e-07 / 2.2e-07 | PASS | PASS |

(In the representable regime asym and sym coincide bitwise with D at 2.00 and 3.00 GEMM per contraction.)

Reading of the "< 3 GEMM-equivalents per contraction" requirement:

* Representable regime: D meets it with dense GEMMs (1.67).
* Generic regime: the only passing scheme costs exactly 3.00 dense — **not below 3** — and only becomes < 3 through triangularity (below), or by relaxing what
  the targets do not cover: Ozaki-2 for `G`, `Y`, `Z` and 1-term for `Xbar`, `Cbar`, `Bbar` gives 12 GEMMs / 6 contractions = 2.00, with forward and `abar` as in
  the sym row but `Xbar`, `Cbar`, `Bbar` at the 1-term level (2–4e-3; this mixed configuration was not run separately).

**Triangular structure.** Every contraction is triangular in the step index: `G` and `Z` are needed only on `i ≥ j`; `Y = M X`, `Xbar = MᵀYbar`, `Cbar = N Bm`,
`Bbar = NᵀCm` have a triangular `C×C` operand. With `b×b` tiles on the step index, `T = C/b`, a tile-blocked triangular product performs `T(T+1)/2` of the `T²`
tile products, i.e. a fraction `(T+1)/(2T) = 1/2 + b/(2C)` of the dense multiply-adds (entrywise limit `(C+1)/(2C)`):

| C | b = 16 | b = 32 | entrywise |
|---|---|---|---|
| 64 | 0.6250 | 0.7500 | 0.5078 |
| 128 | 0.5625 | 0.6250 | 0.5039 |
| 256 | 0.5313 | 0.5625 | 0.5020 |

Dense-equivalents per contraction after tiling: Ozaki-2 everywhere 1.88 / 1.69 / 1.59 (b=16; C = 64/128/256) and 2.25 / 1.88 / 1.69 (b=32); scheme D
1.04 / 0.94 / 0.89 (b=16) and 1.25 / 1.04 / 0.94 (b=32). These are multiply-add counts only; I did not benchmark a tiled kernel.

---------------------------------------------------------------------------------------------------------------------------

## 5. What is and is not guaranteed

**PROVED (first-order, entrywise), scheme D, representable inputs, assumption (N):** with `L̂ = L∘(1+Δ_L)`, `|Δ_L| ≤ ε_L`,

    |Ŷ - Y| ≤ (u8²/2 + γ_C(1+2u8) + ε_L + u32)·|M||X| + γ_{n-1}·(L∘(|Cm||Bm|ᵀ))|X| + higher order,
    |abar_hat_r - abar_r| ≤ (ε_L + 2u32)·R_r + γ_{n-1}·Σ_rect L∘|Cm||Bm|ᵀ∘|Z| + γ_{p-1}·Σ_rect L∘|G|∘|Ybar||X|ᵀ + γ_{2C}·N_r + higher order.

(Theorem 3 applied to `(M̂, X)`, Theorem 1 to `G` and `Z`, standard model for the Hadamard products.) Measured condition factors
`|| |M||X| ||_F/||Y||_F` = 1.4–6 (median by profile) and `||(L∘|Cm||Bm|ᵀ)|X| ||_F/||Y||_F` = 10–46, `K_gemm` = 33–640 (max 2120). Inserting them, the forward bound is
≈ 5e-4 for C = 256, n = 128 — **two hundred times the measured 2.5e-6 and fifty times the target**. Even the rounding term alone, `u8²/2 = 7.6e-6` times the
condition factor, exceeds 1e-5.

So the honest statement is: **the targets are met in distribution, not in the worst case.** Evidence: the model of §3.3 predicts every median to 1–2 %, the error is
independent of `C, n, p` and of the decay profile, 1300 seeds per cell show a forward spread of only ±15 % (max 4.4e-6 for D, 8.6e-6 for sym), and the tail of the
`abar` error follows `K_rect`. Counter-evidence that the worst case is real: the aligned-tie inputs of §3.6. Whether inputs with aligned rounding residuals can occur
in practice (e.g. activations that are constant, quantised on a lattice, or produced by a previous low-precision stage) is outside what I tested.

**CONJECTURED (not proved here):** a probabilistic bound in the style of Higham–Mary giving `rel. error ≤ λ·ρ2·u8²` with high probability for scheme D under
independent-residual assumptions; the `ds32` exponent bound `≈ 2u32|D_ij|`.

Recommendations that follow from the measurements:

1. Compute `L` cancellation-free (`lrec32` or `ds32`); with the plain binary32 cumsum the exponent error (up to 6.4e-6 on `Y`, 2.5e-5 on `abar`) is the largest
   term of scheme D and pushes both D and sym over the forward target in 0.3–2 % of spiky cases. Do not use the multiplicative recurrence when `a_t` can be
   (nearly) constant.
2. Use the rectangle sum for `abar`: same cost order, 2–20× smaller L2 error in the representable regime, exact zero for `abar_0`, and relative accuracy on small
   components where rowsum−colsum returns noise.
3. Representable inputs: scheme D. Generic inputs: Ozaki-2 everywhere is the only passing option and has almost no forward margin; if the 1e-5 forward target is
   firm for generic inputs, it needs either a guarantee that inputs are (1,8,7)-representable or a third slice.

Suggested follow-ups (for `FRONTIER_QUEUE.md`, coordinator's call):

* F1. Probabilistic error theorem for scheme D and Ozaki-2 with explicit constants `ρ1`, `ρ2` (closed forms for log-uniform mantissas: unweighted
  `ρ1 = (E[m^-2]/3)^½ = 0.4247`, matching the measured 0.4245), including the `K_rect` dependence of the `abar` tail.
* F2. Stochastic rounding (`sr_1_8_7`) for the low slice: does it turn the aligned-tie worst case (3.8e-5) into the random-case 2.5e-6 without bias?
* F3. Chunk-boundary terms `wH_i`, `wL_j`, `exp(S_e - S_{s-1})<Lin,Hin>` on this engine: they contain the same `S` differences with the largest offsets, so the
  `c32` problem is expected to be worst there.
* F4. Tiled triangular kernel: measure real cost against the `(T+1)/(2T)` count, including the diagonal tiles.

---------------------------------------------------------------------------------------------------------------------------

## 6. Limits of this study

* Inputs are i.i.d. Gaussian (plus the adversarial and nonnegative cases); no heavy-tailed, sparse, low-rank or correlated `Cm/Bm/X/Ybar` in the pipeline runs.
* Single chunk, `H_0 = 0`, no resets; the carry-in terms were not analysed.
* Accumulation order in the pipeline runs is sequential-forward (what OpenBLAS does here); reverse and pairwise were only spot-checked.
* The pipeline bounds of §5 are first-order; the single-product theorems of §2 are exact (no higher-order terms dropped).
* `exp` is numpy's binary32 implementation (3.4 u32 max error); another library changes the 4–5e-8 floor.

---------------------------------------------------------------------------------------------------------------------------

## 7. Files and reproduction

All under `/workspace/claude-work/scratch/coord1/prec-a1/`; run with `OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1`; every script < 30 s.

| file | content |
|---|---|
| `common.py` | engine `MM`, sequential / pairwise simulators, splits, the product schemes |
| `h3_exhaustive.py` → `h3_results.json` | Lemma 1–2 over 31 whole binades (25 s) |
| `h_tests.py [random\|adv\|h5]` → `h_results.json` | H1, H2, H4 ratios by family / `n` / accumulation order (19 s), adversarial constructions, H5 |
| `pipeline.py <C> 10` → `pipeline_C{64,128,256}.json` | E1–E4 raw per-case numbers (2 s, 5 s, 15 s); seeds `10007·s + C + 3n + 5p`, `s = 0..9` |
| `tail_study.py <C> <n> <p> <nseeds>` → `tail_C*_n*_p*.json` | 1300-seed tails; seeds `77000 + s` |
| `extras.py [adv\|order\|pow2\|ref\|blas]` → `adversarial_pipeline.json`, `engine_order.json`, `pow2_pipeline.json`, `ref_check.json`, `blas_order_check.json` | aligned-tie inputs, accumulation order, bitwise power-of-two invariance of the pipeline, mpmath check of the reference, BLAS `sgemm` vs explicit sequential accumulation on 9 shapes (15 s in total) |
| `aggregate.py` → `pipeline_results.json`, `agg_tables.txt` | merged tables (all numbers of §3–4) |
| `results.json` | everything in one file: `H` (`h_results.json`), `H3` (`h3_results.json`), `pipeline` (`pipeline_results.json`) |

Reproducing counterexamples: H1 underflow — `h_tests.py adv`, key `adversarial.H1_underflow_counterexample`; H3 thresholds — `h3_exhaustive.py` (fields 0–16);
Ozaki-2 target failure — `extras.py adv`, keys `*.tie2.sym`; `c32` target failures — `tail_study.py 256 64 64 300` (spiky, `frac_*_c32_over_1e-5`);
H5 non-power-of-two — `h_tests.py h5`, keys `H5.nonpow2_error_ratio_equilibrated_over_plain`, `H5.structured_counterexample`, `H5.best_of_64_row_scales_generic`.

---------------------------------------------------------------------------------------------------------------------------

## 8. Addendum — separable `L_ij = e_i·f_j` and exponential operand scaling (after a note from sys-a2)

sys-a2 measured, with plain binary32 GEMMs (T = 1024, C = 256), that entrywise `exp(S_i - S_j)` from binary32 prefix sums costs 1.0–1.4e-6 on `y` and
1.8–2.3e-6 on `abar`, against 1.6e-7 / 2.2e-7 for `e_i·f_j`, `e_i = exp(S_i - m)`, `f_j = exp(m - S_j)`, built from binary64 prefix sums; the two changes
(binary64 prefix sum, separable form) were not separated. Their first pair of numbers agrees with §3.1 (`c32`, u80: 0.84e-6 median, 1.8e-6 max on `Y`; up to
3.7e-6 on `abar`). `sep_variants.py` separates the ingredients (10 seeds, n = p = 64, mid-range pivot `m`, only `L` inexact; maxima over seeds, C = 256;
C = 64 is in `sep_variants.json`):

| variant | arithmetic of the exponent | u80: max rel. err `L` (relevant) | u80: `Y` | u80: `abar` | spiky: max rel. err `L` | spiky: `Y` | spiky: `abar` |
|---|---|---|---|---|---|---|---|
| `sep64` (sys-a2's) | binary64 cumsum, binary64 `exp`, `e`, `f` rounded once | 1.6e-07 | 4.5e-08 | 4.9e-08 | 1.5e-07 | 4.3e-08 | 7.6e-08 |
| `sep64_exp32` | binary64 cumsum, `S - m` rounded to binary32, binary32 `exp` | 3.8e-06 | 7.4e-07 | 1.2e-06 | 2.1e-06 | 7.2e-07 | 1.4e-06 |
| `sep32` | everything binary32 | 3.6e-05 | 1.8e-06 | 2.8e-06 | 2.7e-05 | 6.1e-06 | 1.1e-05 |
| `sepds32` | double-single cumsum, `e = exp32(d)·(1+r)`, everything binary32 | 3.7e-07 | 9.4e-08 | 1.1e-07 | 3.6e-07 | 9.7e-08 | 1.9e-07 |
| `c32` (entrywise) | binary32 cumsum difference | 3.6e-05 | 1.7e-06 | 2.8e-06 | 2.7e-05 | 6.1e-06 | 1.1e-05 |
| `lrec32` (entrywise) | binary32 log-domain recurrence | 4.8e-06 | 4.6e-08 | 8.5e-08 | 7.2e-07 | 8.1e-08 | 2.0e-07 |

**VERIFIED** on these inputs:

1. Separability by itself changes nothing: `sep32` equals `c32` to two digits.
2. A binary64 prefix sum by itself is not enough: if `S - m` is rounded to binary32 before the `exp`, the error on `Y` is 16× that of `sep64` (same mechanism as
   `c64cast` in §3.1). What matters is that an exponent of magnitude tens is never rounded to binary32.
3. A separable form that uses only binary32 operations exists (`sepds32`) and stays within about 2× of the `exp` floor.
4. Separable forms return `L_ii = 1 ± 3.0e-7` at worst instead of exactly 1.

**Interaction with the (1,8,7) engine** (representable inputs, 10 seeds, 4 profiles, C ∈ {64, 256}; `e`, `f` as in `sep64`; `Y` by the 2-slice product of scheme D):

| where `e`, `f` are applied | GEMMs for `M` | forward error max (median) | `abar` error max |
|---|---|---|---|
| to the GEMM result: `M = tril(e_i·MM(Cm,Bmᵀ)_ij·f_j)` | 1 | 2.75e-06 (2.39–2.47e-06) | 4.0e-07 |
| to the GEMM operands: `MM(e∘Cm, (f∘Bm)ᵀ)` | 1 | **2.5e-03** (2.29–2.39e-03) | **9.3e-03** |
| to the operands, with Ozaki-2 | 3 | 6.1e-06 (5.03–5.18e-06) | 9.8e-06 |
| power-of-two part of `e`, `f` to the operands, mantissa part to the result | 1 | identical to the first row | identical |

Exponential row or column scaling of the *operands* removes representability (none of the scaled entries stayed representable), so the GEMM loses its
exact-product property and the error rises by three orders of magnitude, to the generic 1-term level `√2·ρ1·u8 = 2.35e-3`. This is Theorem 1 and Theorem 4 at
work: only power-of-two scalings commute with `rn` (the power-of-two variant returned a bitwise-scaled `G` in every run).

**Range.** sys-a2 also reported `inf·0 = NaN` when the unused upper triangle `e_i·f_j > 1` overflows and is then multiplied by a 0/1 mask. The numbers in this
report are not affected: all runs have range ≤ 80 (largest exponent `e^80 = 5.5e34`, finite in binary32) and every `L` here is built with `np.tril`, a selection.
Beyond the A1 range, in my own implementation of the formula with binary32 `e`, `f` and a mid-range pivot (`sep_range_hazard.json`, C = 64): the lower triangle
is finite with `|L_ii - 1| ≤ 1.2e-7` up to an in-chunk range of 177, and at 197 it has 16 non-finite entries, 7 of them on the diagonal (`f` overflows) — masking
cannot repair those. I did not run sys-a2's code.

*Follow-up from sys-a2 (their file `scratch/coord1/sys-a2/a2_sep_guard_check.json`, which I read but did not rerun):* their code uses the separable form only
up to an in-chunk range of 160 (`SEP_RANGE` in `a2_schemes.py`) and falls back above that to an entrywise exp of the binary64 difference rounded to binary32,
so it never reaches the 177 limit. Their check shows finite results for in-chunk ranges 122–452, with max entrywise relative error 1.6e-7 on the separable path
and 3.9e-6 on the fallback (entries > 1e-30, diagonal exact). The fallback is the `c64` variant of §3.1, whose rounding error `u32·|D_ij|` is large only where
`L_ij` is negligible; my `c64` row shows the same 4.0e-6 maximum over all entries and a 4e-8 effect on `Y`.

Files: `sep_variants.py` → `sep_variants.json`, `sep_range_hazard.json` (1 s); both are merged into `results.json`.
