# KILL-I3-1: "block-128 E4M3 activation compression with STE pass-through keeps relative gradient drift < 1e-3"

Problem I3(a) (priority 0). Hunter: h-hunter. Scratch: `scratch/coord-4/h-hunter/e4m3.py`, `i3_attack.py`.
E4M3 = OCP E4M3FN (bias 7, max 448, min subnormal 2^-9, RNE, saturating), implemented bit-exactly by code-table enumeration.
`verify/float_formats.py` lists fp8_e4m3 in its docstring **but has no E4M3 function**. Self-checks: the code table is monotone,
all 254 finite magnitudes round-trip exactly, and ties go to the even code (1.0625 -> 1, 1.1875 -> 1.25, 2^-10 -> 0).

**False statement.** Storing the saved activations A (replay or dispatch buffer) as block-128 E4M3 with scale amax/448,
and using them in the backward with straight-through pass-through, gives ||G^T Q(A) - G^T A|| / ||G^T A|| < 1e-3.

**Counterexamples.**
| activations A (N = 2048, H = 1024), cotangent G | drift |
|---|---|
| A ~ N(0,1), G ~ N(0,1) (incoherent) | **2.57e-2** (26x the claim); equals ||Q(A)-A||/||A|| = 2.57e-2 |
| A = 1 + 0.3 N(0,1), G ≈ 1 (coherent mean signal) | 9.2e-4 (the claim holds only here) |
| one 128-block whose single outlier is 1e4 / 1e5 / 1e6 x the other entries | the other 127 entries have rel. err 0.046 / **0.33 (62 flushed to 0)** / **1.0 (all 127 flushed)** |

E4M3 has 3 mantissa bits, so u = 2^-4 and the RMS relative error of an amax-scaled Gaussian block is about 2.6e-2. When G
is not aligned with the mean of A, the weight-gradient error does not average down. One outlier pushes the rest of its
block into the subnormal range (|x|/s < 2^-6) or below 2^-10, where everything flushes to 0.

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
A = rng.standard_normal((1024, 512)); G = rng.standard_normal((1024, 128))
d = rel(G.T @ bq(A), G.T @ A); print("incoherent drift", d); assert d > 2e-2
x = rng.standard_normal(128); x[0] = 1e6 * np.abs(x[1:]).max()
q = bq(x); print("outlier block: flushed", int(np.sum(q[1:] == 0))); assert np.all(q[1:] == 0)
```

**What is true instead.** For STE weight gradients the drift is about rho_E4M3 = ||Q(A)-A||/||A|| ≈ 2.6e-2 for Gaussian blocks
(E4M3 RN error is at most 2^-4 relative per normal element). It drops below 1e-3 only when the gradient sums N
independent errors against a coherent signal, scaling like rho/sqrt(N_eff), and that needs N_eff ≳ 700. Even
(1,8,7) misses a worst-case < 1e-3 target: its measured RMS is 1.66e-3 on N(0,1). fp16 (10 mantissa bits) reaches
2.1e-4, which is twice the memory of E4M3. So the honest I3 target is "drift ≈ 2.6e-2 RMS, zero-mean under SR"
(KILL-I3-3), or < 1e-3 only for coherent gradients with N_eff ≥ 700. Outlier blocks need an outlier
split: keep |x| > T*median in a sparse side buffer, or use a smaller block or a two-level scale.
