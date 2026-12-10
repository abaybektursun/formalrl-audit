# KILL-H5-2 — best-of-4 at +0.125 bit/element does not beat halving the block size (b = 8)

**Statement attacked (H5-2).** "Best-of-K (K = 4 = {none, size-16 RHT} × {amax/6, amax/4}) at b = 16, +0.125 bits
per element, beats simply halving the block size to b = 8."

**Counterexample.** MSE(b = 8) / MSE(best-of-4, b = 16), `2¹⁹`–`2²⁰` elements, true-error selection:

| input | b = 8 four-over-six | b = 8 plain amax/6 |
|---|---|---|
| Gaussian | **0.85** | 1.15 |
| t3 | **0.72** | **0.86** |
| Cauchy | **0.16–0.77** (seed-volatile) | **0.17–0.79** |
| sparse 5% / smooth / outlier channels (16384-wide rows) | **0.98 / 0.56 / 0.56** | 1.82 / 0.57 / 0.61 |

With the same scale rule, halving wins on every distribution tested. Even plain amax/6 at b = 8 wins on heavy tails,
smooth signals and outlier channels. Best-of-4 beats only the *weaker* b = 8 amax/6 baseline, and only on
Gaussian, uniform and sparse inputs.

```python
import numpy as np
G = np.array([0, .5, 1, 1.5, 2, 3, 4, 6]); MID = (G[1:] + G[:-1]) / 2
def rn(v): return np.sign(v) * G[np.searchsorted(MID, np.abs(v))]
def err(V, s): return ((V - s[:, None] * rn(V / s[:, None])) ** 2).sum(1)
def fo6(V): am = np.abs(V).max(1); return np.minimum(err(V, am / 6), err(V, am / 4))
def amax(V): return err(V, np.abs(V).max(1) / 6)
H = np.array([[1.0]])
for _ in range(4): H = np.block([[H, H], [H, -H]])
H /= 4.0
rng = np.random.default_rng(1); d = rng.choice([-1.0, 1.0], 16)
def best4_16(X): V = X.reshape(-1, 16); return np.minimum(fo6(V), fo6((V * d) @ H.T)).sum()
res = {}
for name, X in [("gauss", rng.standard_normal(2 ** 19)), ("t3", rng.standard_t(3, 2 ** 19)),
                ("cauchy", rng.standard_cauchy(2 ** 19))]:
    b4 = best4_16(X); h_fo6 = fo6(X.reshape(-1, 8)).sum(); h_amax = amax(X.reshape(-1, 8)).sum()
    res[name] = (h_fo6 / b4, h_amax / b4)
assert all(r[0] < 0.9 for r in res.values())          # b = 8 four-over-six beats best-of-4 @ b = 16 everywhere
assert res["t3"][1] < 0.9 and res["cauchy"][1] < 0.9   # even b = 8 plain amax/6 beats it on heavy tails
assert res["gauss"][1] > 1.1                           # (best-of-4 does beat b = 8 plain amax on Gaussian)
print("KILL-H5-2 reproduced: MSE(b=8)/MSE(best-of-4, b=16) =", {k: tuple(round(float(x), 3) for x in v) for k, v in res.items()})
```

**What is true instead.** Halving costs +0.5 bit/element with 8-bit scales (4× the selector budget), so the fair
comparison is per bit. Gaussian: best-of-4 buys `log₂(1/0.826)/0.125 = 2.2` (log₂ MSE per extra bit) against
`log₂(1/(0.85·0.826))/0.5 = 1.0` for halving, so best-of-K is the better buy. Cauchy and t3: halving is better even
per bit (≈ 2 against ≈ 0.4–1.9). A deployable guard is "best-of-K for near-Gaussian or rotated activations; smaller
blocks for heavy-tailed or outlier-channel tensors". The claim as an absolute MSE statement is false.
