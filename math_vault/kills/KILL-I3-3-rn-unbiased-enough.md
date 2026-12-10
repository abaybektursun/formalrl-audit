# KILL-I3-3: "round-to-nearest E4M3 is unbiased enough for the backward pass-through"

Problem I3(a) ("unbiased backward pass-through"). Hunter: h-hunter. Scratch: `scratch/coord-4/h-hunter/i3_attack.py`.

**False statement.** RN quantisation error behaves like zero-mean noise, so accumulated STE gradients sum_t g_t Q(a_t)
converge to sum_t g_t a_t in relative terms as the number of rows N grows.

**Counterexample.** One channel holds the constant value a = 1.0625 - 1e-9 in every row, just below the 1.0 | 1.125
midpoint, and a sentinel 448 in the block fixes the scale at 1. With g = 1 the weight-gradient entry is N*a.
| N | RN rel. err | SR rel. err |
|---|---|---|
| 128 | 5.88e-2 | 2.8e-3 |
| 4096 | **5.88e-2** | 5.7e-5 |
| 65536 | **5.88e-2** | 8.3e-5 |

RN error is a deterministic function of the value, so any repeated or slowly varying value (constant channels, bias-like
features, padding, positional features) contributes a coherent bias that never averages out. Underflow adds a second,
one-sided bias: entries below 2^-10 * s flush to 0 (KILL-I3-1), which systematically shrinks gradients.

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
rng = np.random.default_rng(0)
for N in (128, 65536):
    blk = np.zeros((N, 128)); blk[:, 2] = 448.0; blk[:, 1] = 1.0625 - 1e-9
    q = bq(blk.ravel()).reshape(N, 128)
    e_rn = abs(q[:, 1].sum() - blk[:, 1].sum()) / blk[:, 1].sum()
    # SR between E4M3 neighbours: E[Q] = x
    a = blk[:, 1]; i = np.searchsorted(V, a, side="right"); lo, hi = V[i - 1], V[i]
    qs = np.where(rng.random(N) < (a - lo) / (hi - lo), hi, lo)
    e_sr = abs(qs.sum() - a.sum()) / a.sum(); print(N, e_rn, e_sr)
    assert e_rn > 0.058
assert e_sr < 1e-3
```

**What is true instead.** RN gives an error bounded by 2^-4 relative per element but **biased**: E[Q(x) - x | x] != 0.
Stochastic rounding, with probability (x - lo)/(hi - lo) of rounding up, is exactly unbiased inside the range, so the
accumulated relative error decays like 2^-4/sqrt(N). Within (1,8,7) and E4M3 it costs 1 random draw per element. Two
caveats remain for SR: saturation at 448 (fine with the amax scale, which never exceeds it) and flush below 2^-9*s,
where SR between 0 and 2^-9 stays unbiased. So "unbiased" in I3 requires SR (or dithering), not RN.
