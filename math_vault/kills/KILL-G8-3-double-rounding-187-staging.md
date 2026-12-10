# KILL-G8-3 — a single rounding binary64 → (1,8,7) does not match `float_formats.rn_1_8_7(alpha*B)`

**False statement (G8-3).** "Rounding `alpha*B` to `(1,8,7)` in C++ with a single rounding (binary64 → bf16, RNE)
matches `float_formats.rn_1_8_7(alpha*B)` for float64 inputs."

**Why it is false.** The reference is itself a *double* rounding: `rn_1_8_7` first casts its input to binary32
(`np.asarray(x, np.float32)`, RNE) and then rounds binary32 → `(1,8,7)` (RNE by the `0x7FFF + lsb` trick). When
the binary64 value lies within half a binary32 ulp of a `(1,8,7)` midpoint, the first rounding lands exactly on
the midpoint and ties-to-even then goes the other way. A correctly rounded single conversion disagrees.

**Counterexamples.**
1. `alpha = 1/sqrt(128) = 0.08838834764831843`, `B = -0.446084922536808` (a standard-normal draw), `x = alpha*B =
   -0x1.42ffff131ab05p-5`. Single rounding: `-0x1.42p-5 = -0.039306640625`. Reference: `-0x1.44p-5 =
   -0.03955078125`, one `(1,8,7)` ulp apart. Rate on standard-normal `B` with this `alpha`:
   8.5e-6 (17 per 2·10^6), so every production arena of a few million entries hits it.
2. Subnormal range: `x = 2^-134 + 2^-160`. Single rounding → `2^-133` (just above the midpoint of the bf16
   subnormal quantum `2^-133`); reference → `+0.0` (binary32 rounds to exactly `2^-134`, a tie, then to even).
3. Computing the product in binary32 (`(float)alpha * (float)B`) and then rounding mismatches at rate 1.05e-5.

```python
import sys; sys.path.insert(0, "verify")
import numpy as np
from fractions import Fraction
from float_formats import rn_1_8_7

def rn187_single(x: float) -> float:
    """Correctly rounded binary64 -> (1,8,7) (8 significant bits, emin = -126, subnormal quantum 2^-133), RNE."""
    X = Fraction(x)
    if X == 0: return 0.0
    e = max(abs(X).numerator.bit_length() - abs(X).denominator.bit_length(), -140)
    while Fraction(2) ** e > abs(X): e -= 1
    while Fraction(2) ** (e + 1) <= abs(X): e += 1
    q = Fraction(2) ** (max(e, -126) - 7)                # spacing of the (1,8,7) grid at |x|
    k, r = divmod(X / q, 1)
    k = int(k) + (1 if (r > Fraction(1, 2) or (r == Fraction(1, 2) and int(k) % 2 == 1)) else 0)
    return float(k * q)

alpha, B = 1 / np.sqrt(128.0), -0.446084922536808
x = float(alpha * B)
assert x.hex() == "-0x1.42ffff131ab05p-5"
ref, single = float(rn_1_8_7(np.float64(x))), rn187_single(x)
assert single == -0.039306640625 and ref == -0.03955078125, (single, ref)

x2 = 2.0 ** -134 + 2.0 ** -160
assert rn187_single(x2) == 2.0 ** -133 and float(rn_1_8_7(np.float64(x2))) == 0.0

# the reference is reproduced exactly by the two-step path (binary64 -> binary32 RNE -> (1,8,7) RNE)
two_step = lambda v: rn187_single(float(np.float32(v)))
assert two_step(x) == ref and two_step(x2) == float(rn_1_8_7(np.float64(x2)))
print("KILL-G8-3 reproduced")
```

**What is true instead.**
* Bit parity with `float_formats.rn_1_8_7(alpha*B)` requires the same two roundings in C++:
  `double p = alpha*B; float f = (float)p; uint32 u = bits(f); u = (u + 0x7FFF + ((u >> 16) & 1)) & 0xFFFF0000;`
  with an explicit NaN branch (`isnan(f) ? 0x7FC00000`), because the bit trick maps NaN `0x7FFFFFFF` to `-0.0` and
  signalling NaN `0x7F800001` to `+Inf`; the reference returns `+NaN` for every NaN (sign and payload dropped).
* If the multiply is done in binary32 the result is a third rounding path; it also differs (1.05e-5).
* Hardware `VCVTNEPS2BF16` (AVX512-BF16, present on this Xeon) treats binary32 subnormal inputs as zero and keeps
  the NaN sign, so it is not bit-identical to the reference for `|f| < 2^-126` or negative NaN either; do not use it
  for a parity-tested path without a subnormal fix-up.
* Whether single or double rounding is "better" is a numerical choice (single rounding is the correctly rounded
  one); the claim fails only as a parity statement against the existing reference.
