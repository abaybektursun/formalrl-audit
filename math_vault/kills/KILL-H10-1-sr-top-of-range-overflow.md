# KILL-H10-1 — 16-bit SR to (1,8,7) is not unbiased for every fp32 input

**Claim (H10-1).** "k = 16 random bits make stochastic rounding to `(1,8,7)` exactly unbiased for every fp32 input."
The rounding is `(bits(x) + r) & 0xFFFF0000` with `r` uniform on `{0, …, 2^16−1}`. This is the formula of
`verify/float_formats.sr_1_8_7` and of the fallback in `impl/h3_stochastic_soft_snell.py:41-43`.

**What survives.** Over all 2^16 values of `r`, `E[SR(x)] = x` holds exactly for every finite `|x| ≤ 0x7F7F0000`,
including every fp32 subnormal: 0x00000001, 0x0000FFFF and 0x007FFFFF give an exact mean, because fp32 and bf16
subnormals share the 2^16 spacing ratio. It also holds at the binade carries.

**Counterexample 1 (top of the range).** Take an fp32 `x` with `0x7F7F0000 < bits(x) ≤ 0x7F7FFFFF`, i.e. above the
largest finite bf16 value `3.3895e38`. That is 65,535 fp32 values per sign. Such an `x` rounds up to **+inf** with
probability `(bits & 0xFFFF)/2^16 > 0`, so `E[SR(x)] = +inf ≠ x`. At `FLT_MAX`, `P(inf) = 0.99998`. The
`np.isfinite` mask in `float_formats.sr_1_8_7` does not help, because the input is finite.

**Counterexample 2 (NaN, H3 fallback formula, no finite mask).** `0x7FFFFFFF` (a NaN) becomes **−0.0** with
probability 65535/65536, because the add carries into the sign bit. `0xFFFFFFFF` becomes `+0.0`, and `0x7F800001`
becomes `+inf`. A NaN in the state tape is silently turned into a finite zero.

```python
import numpy as np
def sr(x, r):                                    # H3 fallback / H10 bit trick, exhaustive noise
    b = np.asarray(x, np.float32).view(np.uint32)
    return ((b + r) & np.uint32(0xFFFF0000)).view(np.float32)
r = np.arange(1 << 16, dtype=np.uint32)
f = lambda u: np.full(1 << 16, np.uint32(u)).view(np.float32)
for u in (0x3F80ABCD, 0x00000001, 0x0000FFFF, 0x007FFFFF, 0x7F7F0000):   # finite, <= max bf16: exactly unbiased
    assert np.mean(sr(f(u), r).astype(np.float64)) == float(f(u)[0])
y = sr(f(0x7F7FFFFF), r)                         # FLT_MAX
assert np.mean(np.isinf(y)) > 0.9999 and not np.isfinite(np.mean(y.astype(np.float64)))
assert np.mean(np.isinf(sr(f(0x7F7F0001), r))) == 2.0 ** -16          # smallest offender
z = sr(f(0x7FFFFFFF), r)                         # NaN -> -0.0
assert np.mean((z.view(np.uint32) == 0x80000000)) == 65535 / 65536
import sys; sys.path.insert(0, "verify")
from float_formats import sr_1_8_7               # masked reference: NaN kept, but overflow remains
g = sr_1_8_7(f(0x7F7FFFFF)[:4096], np.random.default_rng(0))
assert np.isinf(g).sum() > 4000
```

**What is true instead.** 16-bit SR is exactly unbiased on `{x finite : |x| ≤ 0x7F7F0000}`, subnormals included.
Outside that set it needs an explicit policy:
* *saturate*: map `|x| > 0x7F7F0000` to `±0x7F7F`. This is biased by at most `2^-8·|x|` and stays finite;
* *or* treat it as overflow (`inf`), as RN does from `0x7F7F8000` up; SR merely moves the threshold down to
  `0x7F7F0001`.

Pass non-finite inputs through unchanged with a mask, as `float_formats` does. The H3 fallback formula lacks the mask
and must not be copied into H10. For the recentred `Z̃ ∈ (0, 1]` tape of THM-H3 the overflow case cannot occur. It
does occur for the `W` tape and for any generic "SR store" API.
