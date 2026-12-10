# KILL-H2-1: "a random Hadamard rotation never increases the expected block-FP4 MSE"

Track H2 (randomized Hadamard + block E2M1). Coordinator `math-swarm-4-combinatorial-unification`. Hunter: h-hunter.
Scratch: `scratch/coord-4/h-hunter/h2_1.py`.

**False statement.** For every x in R^n and the rotation x -> H D x (H the normalised Sylvester-Hadamard matrix, D = diag of
i.i.d. uniform signs), E_D ||Q_b(HDx) - HDx||^2 <= ||Q_b(x) - x||^2, where Q_b is block E2M1 quantisation with block scale amax/6.

**Counterexamples.** n = b = 16; the expectation is computed **exactly** by enumerating all 2^16 sign matrices D.
H is orthogonal, so the error in the rotated domain equals the reconstruction error after the inverse rotation.

| x (one block of 16) | MSE, no rotation | exact E_D MSE(HDx) |
|---|---|---|
| on grid: (6,-4,3,2,-1.5,1,.5,0, 6,4,-3,2,1.5,-1,.5,0) | 0 | 0.07517 |
| constant magnitude, signs (+-1) | 0 | 0.002899 |
| **generic Gaussian draw** (below) | 0.002942 | 0.008023 (x2.73) |

These are not measure-zero accidents. With exact enumeration over D, rotation increases the expected MSE for **101/200**
i.i.d. N(0,1)^16 blocks (median ratio 1.009) and **81/200** i.i.d. U[-1,1]^16 blocks (maximum ratio 2.53). It does not hurt
a one-hot or two-hot block (both errors are 0). For a block whose magnitudes are an evenly spaced ramp, the ratio is 0.82.

```python
import itertools, numpy as np
from scipy.linalg import hadamard
POS = np.array([0, .5, 1, 1.5, 2, 3, 4, 6.]); MID = (POS[1:] + POS[:-1]) / 2
def Q(t): return POS[np.minimum(np.searchsorted(MID, t), 7)]          # nearest E2M1 magnitude, saturating
def sse(X):                                                             # one block per row, exact scale amax/6
    s = np.abs(X).max(-1, keepdims=True) / 6
    return np.sum((np.sign(X) * s * Q(np.abs(X) / s) - X) ** 2, -1)
n = 16; H = hadamard(n) / np.sqrt(n)
D = np.array(list(itertools.product([1.0, -1.0], repeat=n)))           # all 2^16 sign patterns
def exact(x): return sse(x[None])[0] / n, sse((D * x) @ H.T).mean() / n
ongrid = np.array([6, -4, 3, 2, -1.5, 1, .5, 0, 6, 4, -3, 2, 1.5, -1, .5, 0])
gauss = np.array([0.12, 0.257, 0.614, -1.267, -0.595, -0.095, 1.601, -2.36, 0.439, -0.54, 0.431, -0.492,
                  0.365, 1.565, 0.354, 0.433])
m0, mr = exact(ongrid); print("on-grid :", m0, mr); assert m0 == 0 and mr > 0.07
m0, mr = exact(gauss);  print("gaussian:", m0, mr); assert mr > 2.7 * m0
```

**What is true instead.** The rotation is an orthogonal change of basis, so it helps only through the block statistics:
it Gaussianises a block, which lowers the crest factor amax/rms of heavy-tailed or spiky blocks and raises it for blocks
that are already flat or near-grid (uniform, constant-magnitude, on-grid). The correct claim is distributional, for
example "E over D and over a heavy-tailed input law", or a guarantee after adding a guard (keep the rotation only when
the per-tensor kurtosis exceeds a threshold, or compare both errors per block). No inequality that holds for every x exists.
