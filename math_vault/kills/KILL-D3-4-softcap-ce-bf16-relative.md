# KILL-D3-4: "softcapped cross-entropy statistics stored in (1,8,7) keep relative error <= c*u"

Track D3. Hunter: h-hunter. Scratch: `scratch/coord-4/h-hunter/d3_34.py`. u = 2^-8 (round to nearest, 7 stored mantissa bits).

**False statement.** With z = tau*tanh(x/tau), computing the per-row statistics (m, s) = (max z, sum e^{z-m}) in
binary32 and **storing** them in (1,8,7) gives CE = m + log s - z_t with relative error <= c*u for a modest constant c.
The same is claimed for the softcap backward computed from the stored activations.

**Counterexamples** (tau = 30, 16 logits, pre-cap x = (150, 7 x 15), target index 0, CE_true = 1.363e-9):
* Store m and s independently: relative error 2.0e6, i.e. **5.1e8 u**. Rounding m (≈ 29.997 -> 30.0) alone shifts CE by about 3e-3.
* Store m~ = rn(m) and recompute s against m~, so the shift cancels: relative error still 8.7e5 (**2.2e8 u**). rn(s) has
  absolute log-error up to u, while CE is ≈ 1e-9.
* LSE itself: z_i = -log 16 for all i gives true LSE = 0 and stored-statistics LSE = -8.8e-4, an infinite relative error.
* Softcap backward from stored z: tanh'(x/tau) = 1 - (z/tau)^2. At x = 150, z rounds to 30.0, so the computed derivative
  is **0** against a true 1.82e-4 (relative error 1). At x = 90 the relative error is 0.157 = 40u.

```python
import sys; sys.path.insert(0, "/workspace/claude-work/verify")
import numpy as np
from float_formats import rn_1_8_7
u, tau = 2.0**-8, 30.0
bf = lambda v: float(rn_1_8_7(np.float32(v)))
x = np.r_[150.0, np.full(15, 7.0)]; z = tau * np.tanh(x / tau)
ce_true = np.log1p(np.sum(np.exp(z[1:] - z[0])))
m = z.max(); ce_i = bf(m) + np.log(bf(np.sum(np.exp(z - m)))) - z[0]
mt = bf(m); ce_ii = mt + np.log(bf(np.sum(np.exp(z - mt)))) - z[0]
r_i, r_ii = abs(ce_i - ce_true) / ce_true, abs(ce_ii - ce_true) / ce_true
print(ce_true, r_i / u, r_ii / u); assert r_i > 1e6 * u and r_ii > 1e6 * u
assert abs(ce_ii - ce_true) <= 1.01 * u                          # but the ABSOLUTE error of variant (ii) is <= u
zt = bf(tau * np.tanh(150 / tau)); d_est = 1 - (zt / tau)**2; d_true = 4 / (np.exp(5) + np.exp(-5))**2
print(d_est, d_true); assert d_est == 0.0 and d_true > 1e-4
```

**What is true instead.** (i) An absolute bound holds. If s is computed against the *stored* shift m~ and only s is rounded,
|CE~ - CE| <= -log(1 - u) ≈ u, plus binary32 evaluation error. Storing m and s independently gives |CE~ - CE| <= |m|u + u,
which is <= 0.12 + u for tau = 30. (ii) The softmax probabilities p_i = e^{z_i - m~}/s~ keep relative error <= ~2u, so the
CE gradient (p - e_t) is fine *except* at the target coordinate, where 1 - p_t has the same cancellation as CE. (iii) A
relative bound for CE needs CE to be computed in a cancellation-free form, CE = log1p(sum_{i != t} e^{z_i - z_t}) when z_t
is the max, with that tail sum stored. Small CE then has relative error O(u). (iv) The softcap backward must use the
pre-cap x (sech^2(x/tau) = 4/(e^{x/tau} + e^{-x/tau})^2) or store 1 - (z/tau)^2 in binary32. Recomputing it from (1,8,7)
z has unbounded relative error as |x|/tau grows.
