# G8 arena staging: exact rounding semantics of `rn_1_8_7(alpha * B)` and a C++ recipe that matches it bit for bit

Reference: `verify/g8_arena_ref.py`. Its self-check, `python verify/g8_arena_ref.py`, takes about 5 s.
The scratch C++ check is `scratch/coord-4/g8-arena-ref/{recipe.cpp,check_recipe.py}`.
Everything stated as MEASURED below was run on this machine: a Sapphire Rapids 8488C, g++ 13.3, numpy 2.5.5.

## 1. Semantics [PROVED from the code and the numpy rules; MEASURED bit-exact]

Let `D = B.dtype`, either float32 or float64. The word produced for each element `b` is:

| step | operation | rounding |
|---|---|---|
| R0 | `a = D(alpha)` | RN-even when `D = float32`. A Python-float alpha is cast first under NEP 50, so `alpha*B == np.float32(alpha)*B` bit for bit. `|alpha| >= 2^128-2^103` gives inf, and `1e-40` becomes an fp32 subnormal that keeps only 17 bits. |
| R1 | `p = a*b` in D | One IEEE multiply: RN-even, gradual underflow, overflow to ±inf. `0*inf` gives NaN. |
| R2 | `f = float32(p)` | Only when `D = float64`. RN-even (cvtsd2ss), gradual underflow, `|p| >= 2^128-2^103` gives inf. |
| R3 | `w = (u + 0x7FFF + ((u>>16)&1)) >> 16` with `u = bits(f)` | RN-even on the low 16 bits of the sign-magnitude pattern. This is IEEE RN-even onto (1,8,7), including at binade edges and in the subnormal range. |
| NaN | `w = 0x7FC0` | Applies to every NaN: either sign, any payload, signalling or quiet, from float32 or float64. Only NaN inputs and `0*inf` produce NaN. |

Two promotion traps sit outside the pinned semantics:
- `np.float64(alpha) * B32` promotes to float64, so R2 then applies.
- `np.float32(alpha) * B64` is float64, with alpha upcast exactly.

The wrapper should pass alpha as a Python float or as `D(alpha)`. `numpy_oracle_bits(alpha, B, product_dtype=...)` can model either trap.

**Open spec decision for the lead.** `g8-cpp` proposed taking the product dtype from numpy's own promotion, `(np.zeros(1,B.dtype)*alpha).dtype`. Under numpy 2.5 that differs from the spec rule, `dt = B.dtype`, only for strong numpy scalars on float32 B: np.float64, np.int32 and np.int64 alpha all promote to float64.
- This is the common case, because iterating over an `np.array` of alphas yields np.float64 scalars.
- With alpha = np.float64(0.7071), 16 of 4M words differ between the two rules.
- An np.longdouble alpha would give float128 under numpy's rule, and is rejected.

Recommended: default to `"input"`, with `"numpy"` as an opt-in. `arena_ref(..., promote=)` implements both.

**Arena layout, agreed with `g8-cpp`.**
- `offsets` is int64[K+1], in elements: `offsets[0] = 0` and `offsets[k+1] = offsets[k] + ceil32(n_k)`.
- Padding words are 0x0000, and the base address is 64-B aligned.
- Segment k holds the words of `ascontiguousarray(B_k).ravel()`, in C order.

The reference is `arena_ref(Bs, alphas, promote)`, and the adversarial multi-array cases come from `adversarial_arena_cases()`.

Special cases, all checked against an exact rational chain by `exact_bits`:
- ±inf gives `0x7F80` / `0xFF80`.
- Overflow goes to inf; nothing saturates. `|f| >= 0x7F7F8000 = 2^128 - 2^119` gives inf: at the tie, `0x7F7F` is odd, so it rounds up. `0x7F7F7FFF` gives `0x7F7F`, the maximum finite value `2^128 - 2^120 = 3.3895e38`.
- `-0` gives `0x8000`. A negative value that rounds to zero keeps its sign: `-2^-149` gives `0x8000`.
- (1,8,7) subnormals start at `2^-133`, the word `0x0001`.
  - `0x00008000 = 2^-134` is a tie and goes to `0x0000`.
  - `0x00008001` gives `0x0001`.
  - `0x00018000` gives `0x0002`, and `0x007F8000` gives `0x0080`, the smallest normal: both are ties that round to even.
  - The largest fp32 subnormal, `0x007FFFFF`, gives `0x0080`.
- Ties go to even at every exponent: `0x3F808000` gives `0x3F80`, and `0x3F818000` gives `0x3F82`.
- Inverse: `bits_to_f32(w) = (uint32(w) << 16).view(float32)`, which is exact.

For float64 input there are three roundings in total: R1, R2 and R3. For float32 input there are up to three as well: R0 (when alpha is not representable in fp32), R1 and R3.

## 2. Double rounding R3∘R2 compared with a single rounding (float64 input) [PROVED + MEASURED]

**Statement.** Take a finite double `y` and let `m = RN32(y)`. The double rounding `RN187(RN32(y))` differs from the correctly rounded `RN187(y)` exactly when three conditions all hold:
- the low 16 bits of `m` are `0x8000`, so `m` is a (1,8,7) midpoint;
- `y != m`;
- `y` lies strictly on the side of the **odd** (1,8,7) neighbour of `m`.

With `h32` equal to half a binary32 ulp at `m`, the mismatch set is the interval `|y|` in `(|m|, |m|+h32]` when bit 16 of `m` is 0, and `[|m|-h32, |m|)` when bit 16 of `m` is 1.

**Proof.** `RN32` is monotone. If `m` is not a midpoint, then `m` lies on the same side of every (1,8,7) midpoint as `y` (or on a (1,8,7) point), so both paths give the same result. If `m` is a midpoint, R3 breaks the tie towards the even neighbour, which is wrong exactly when `y` lies on the odd side.

The endpoint `|m| ± h32` belongs to the interval. It is a binary32 tie, and `m` is even in binary32 because its low bit is 0, so RN32 sends it to `m`. QED

**Count.** In every normal binary32 binade, for each sign, each of the 128 midpoints has a window of `h32/ulp64 = 2^28` doubles. That is **2^35 of the 2^52 doubles in the binade, a fraction of 2^-17 = 7.63e-6**. In the fp32-subnormal range a window holds `2^(-98 - floor(log2 m))` doubles.

This count was MEASURED:
- **Census.** Probes were placed at `m`, `m ± ulp64`, `m ± h32` and `m ± (h32+ulp64)` around every midpoint of every binade, exponent fields 0 through 254, for both signs: 456,960 probes. The predicted mismatch set (130,560 probes) equals the actual set exactly. The actual set comes from `single_rounding_bits_f64`, a round-to-odd emulation that was itself checked against exact rationals.
- **Random sample.** 2^23 uniform doubles in [1,2) gave 62 mismatches; 64 were expected.

Explicit cases (numpy result vs single rounding):

| y | numpy (R3∘R2) | single rounding | note |
|---|---|---|---|
| `1 + 2^-8 + 2^-40` | `0x3F80` | `0x3F81` | the example from g1 §A3 |
| `2^-134 + 2^-160` | `0x0000` | `0x0001` | the subnormal tie goes to 0 |
| `2^128 - 2^119 - 2^75` (3.3961775292304597e38) | `0x7F80` (inf) | `0x7F7F` | the whole window `[2^128-2^119-2^103, 2^128-2^119)` overflows only under double rounding |

In the adversarial set, 34,462 of 180,821 float64 elements differ. They were built to.

The R1 product rounding (in fp64) adds no further constraint: C++ reproduces it with one `double` multiply. Relative to the exact `alpha*b`, the result is a triple rounding by definition.

## 3. What a non-matching C++ implementation gets wrong [MEASURED]

Each variant was compiled with `-O3 -march=native` and run through ctypes against the oracle, on 55,262 float32 adversarial elements and 180,821 float64 adversarial elements:

| variant | mismatches |
|---|---|
| Recommended recipe below (scalar code, `#pragma omp parallel for simd`) | **0 / 236,083** |
| `_mm512_cvtneps_pbh` (AVX512_BF16 VCVTNEPS2BF16) | 952 / 55,262. The instruction forces DAZ (fp32 subnormal input becomes ±0) and keeps the NaN sign and payload. My model `vcvtneps2bf16_bits` agrees with the hardware exactly. |
| `(__bf16)float` (GCC 13 calls libgcc `__truncsfbf2`) | 177 / 55,262, all NaN (it keeps the payload) |
| `(__bf16)double`, a single rounding | 34,677 / 180,821. It is otherwise a correct single rounding. On random data the rate is about 2^-17. |
| float32 path without R0: `(float)((double)alpha*b)` | 41 / 55,262 adversarial (alpha in {1e39, 3.4028235677973366e38, 1e-45, 5e-324, 1e±300, 1+2^-24}). On random data with alpha = 0.7071 or 1.2605 the rate is about 4e-6. |
| float32 path, exact double product, then a single rounding to bf16 | about 7.3e-6, which is 2^-17 |

## 4. Recommended C++ recipe (branch-free; matches the oracle bit for bit, MEASURED 0 mismatches)

```cpp
static inline uint16_t f32_to_187(float f) {           // R3 + NaN
    uint32_t u; std::memcpy(&u, &f, 4);
    uint32_t w   = (u + 0x7FFFu + ((u >> 16) & 1u)) >> 16; // unsigned: wraps only for NaN patterns
    uint32_t nan = (u & 0x7FFFFFFFu) > 0x7F800000u;        // integer NaN test
    return (uint16_t)(nan ? 0x7FC0u : w);                  // compiles to a blend, not a branch
}
// float32 B:  const float a = (float)alpha;  out[i] = f32_to_187(a * b[i]);          // R0, R1
// float64 B:  out[i] = f32_to_187((float)(alpha * b[i]));                             // R1, R2
```

Vector form with AVX-512, float64 path, 8 lanes:
1. `_mm512_mul_pd`
2. `_mm512_cvtpd_ps`, which is RNE under MXCSR
3. `srli_epi32(u,16) & 1`, then `add(add(u,0x7FFF),lsb)`, then `srli 16`
4. `cmpgt_epi32(u & 0x7FFFFFFF, 0x7F800000)`. A signed compare is fine because the masked value is never negative.
5. A blend with `0x7FC0`
6. `cvtepi32_epi16` (vpmovdw, a truncating pack)

The float32 path is the same with `_mm512_mul_ps` and 16 lanes. g++ 13 auto-vectorises the scalar version. A 4096×4096 float32 stage took 5.2 ms with the default of 2 OpenMP threads, and the output was bit-identical.

Build rules:
- Do not use `-ffast-math` or `-Ofast`. `-ffinite-math-only` removes `f != f`, and before GCC 13, `-shared` builds link `crtfastmath.o`, which sets FTZ/DAZ for the whole process, including numpy.
- Do not use VCVTNEPS2BF16 or `__bf16` / `std::bfloat16_t` conversions.
- Do not round double straight to bf16.
- Do not form the float64 product in fp32.
- `-O3 -march=native -fopenmp` is safe: `-ffp-contract=fast` has nothing to fuse here.
- Both numpy and the kernel assume the default MXCSR: RNE, with FTZ and DAZ off.

## 5. Adversarial generator (`adversarial_cases()`, 236k elements, about 5 s including the exact chain)

The generator covers the following, each for float32 B and for float64 B unless noted:
- **Bit-pattern sweep.** All 256 binary32 exponent fields, including subnormals, inf and NaN, with top-mantissa bits `{0,1,0x3E,0x3F,0x40,0x41,0x7E,0x7F}`, low-16 bits `{0,1,0x7FFE,0x7FFF,0x8000,0x8001,0xFFFE,0xFFFF}`, and both signs.
- **Special values.** ±0, ±inf, signalling and negative NaN payloads in fp32 and fp64, FLT_MAX, `0x7F7F8000`, `0x7F7F7FFF`, the subnormal boundaries, DBL_MAX, double subnormals, and the R2 and R3 overflow thresholds.
- **Special alpha values.** These are crossed with the special values: alpha in {0, −0, ±inf, NaN, 5e-324, 2^-149, 1e-45, 1e-40, 1e±300, 1e39, FLT_MAX, the fp32 overflow threshold, 1±2^-23..2^-25, 1+2^-8, 1/3, 2^±24, ...}.
- **Near FLT_MAX.** Values that overflow only after alpha scaling.
- **Subnormal products.** Products that reach the subnormal range through alpha in {0.5, 0.75, 2^-8, 2^-16, 2^-24, ...}, with R1 ties at 2^-150.
- **float64 double-rounding probes** around every midpoint. They are rescaled exactly by 2^±20 and −1/8, and also produced through a random non-power-of-two alpha, so that R1 lands in the window.
- **float32 product tie.** `(1+2^-23)*(1+2^-8-2^-23)` rounds to the tie `1+2^-8`, which then gives `0x3F80`.
- **Random values.** Log-uniform over the whole fp32 range, with 5 values of alpha.
