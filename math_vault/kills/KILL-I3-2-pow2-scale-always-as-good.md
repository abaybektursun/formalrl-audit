# KILL-I3-2: "a power-of-two block scale is always as good as a real (amax/448) scale"

Problem I3(a). Hunter: h-hunter. Scratch: `scratch/coord-4/h-hunter/i3_attack.py`.

**False statement.** For every block, quantising with s2 = 2^ceil(log2(amax/448)) (or the OCP-MX shared exponent
floor(log2 amax) - 8) gives an error no larger than with the real scale s = amax/448.

**Counterexamples (b = 128, bit-exact E4M3FN RNE).**
* (448, 416, 384, 352, 320, 288, 256, 240)/3, tiled to 128: the real scale gives rel. err **1.3e-16** (exact). The pow2 and
  MX scales give **2.7e-2**, because the factor 1/3 is not a power of two.
* The converse also fails, so neither choice dominates. (1, 1.125, 1.25, 1.5) tiled: real **3.0e-2**, pow2 **0** (exact).
* **OCP-MX floor scaling saturates.** For the block (511, 1, ..., 1), amax/2^(floor(log2 511) - 8) = 511 > 448 clips to 448:
  a relative error of **12.3%** on the block maximum. The ceil pow2 scale gives 0.2% and the real scale 0.
* Average over 400 Gaussian blocks with random magnitude: real 0.02571, pow2-ceil 0.02651, MX-floor 0.02772. pow2-ceil is
  worse in 257/400 blocks.

```python
import numpy as np
V = np.array(sorted((m / 8) * 2.0**-6 if e == 0 else (1 + m / 8) * 2.0**(e - 7) for e in range(16) for m in range(8) if not (e == 15 and m == 7)))
def rne(y):  # bit-exact RNE onto OCP E4M3FN magnitudes, saturating at 448; ties -> even code (index parity)
    a = np.abs(y); i = np.clip(np.searchsorted(V, a), 1, len(V) - 1); lo, hi = V[i - 1], V[i]
    q = np.where((a - lo > hi - a) | ((a - lo == hi - a) & (i % 2 == 0)), hi, lo)
    return np.sign(y) * np.where(a >= 448, 448.0, q)
def bq(x, b=128, scale="real"):  # block-b amax scaling; "pow2" = ceil power of two, "mx" = OCP-MX floor(log2 amax) - 8
    X = x.reshape(-1, b); amax = np.abs(X).max(1, keepdims=True)
    s = amax / 448 if scale == "real" else 2.0**np.ceil(np.log2(amax / 448)) if scale == "pow2" else 2.0**(np.floor(np.log2(amax)) - 8)
    return (rne(X / s) * s).reshape(x.shape)
rel = lambda a, b: np.linalg.norm(a - b) / np.linalg.norm(b)
a = np.tile([448, 416, 384, 352, 320, 288, 256, 240], 16) / 3.0
b = np.tile([1, 1.125, 1.25, 1.5], 32)
c = np.r_[511.0, np.ones(127)]
print(rel(bq(a), a), rel(bq(a, scale="pow2"), a), rel(bq(b), b), rel(bq(b, scale="pow2"), b), bq(c, scale="mx")[0])
assert rel(bq(a), a) < 1e-15 < 1e-2 < rel(bq(a, scale="pow2"), a)
assert rel(bq(b, scale="pow2"), b) == 0 < 1e-2 < rel(bq(b), b)
assert bq(c, scale="mx")[0] == 448.0
```

**What is true instead.** For a power-of-two scale, every normal-range element keeps its own mantissa. The relative error
then depends only on x, never on the block, and the scale multiplication is exact, giving bit-reproducibility and a free
dequant. The cost is up to one binade of headroom (amax maps into (224, 448]), so more of the block's tail falls into
subnormals, plus about 3% higher average error on Gaussian blocks. Use **ceil**, not the MX floor rule, unless the
saturating clip is intended. A real scale must be stored with the block (fp32 or (1,8,7)); in (1,8,7) its rounding
adds <= 2^-8 relative, and amax/s stays < 464, so no NaN appears even in non-saturating mode.
