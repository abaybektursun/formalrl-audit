# KILL-H2-2: "the amax scale s = amax/6 is within X% of the MSE-optimal scale (in MSE)"

Track H2. Hunter: h-hunter. Scratch: `scratch/coord-4/h-hunter/h2_2.py`.

**False statement.** There is a constant X such that for every block, MSE(amax/6) <= (1 + X) * min_s MSE(s).

**Counterexample (exact supremum = +infinity, attained).** Block x = (4, 3, 1.5, 0, ..., 0) (b = 16). At s = 1 every entry
lies on the grid, so min_s MSE = 0. At s = amax/6 = 2/3 the normalised values are (6, 4.5, 2.25), giving SSE = 0.1389 and
MSE = 0.00868. The ratio is therefore infinite. Perturbing it generically keeps the ratio unbounded:
(4, 3, 1.5, 1)*(1 + eps*N(0,1)) gives ratios 189, 8.9e6 and 2.4e10 for eps = 1e-2, 1e-4, 1e-6.

The objective e(s) = sum_i (|x_i| - s*Q(|x_i|/s))^2 is piecewise quadratic, with breakpoints at |x_i|/m_k (m_k = the 7 grid
midpoints). The exact optimum is therefore the best of the clipped vertex of each piece, and the snippet enumerates them.

Typical-case numbers, for calibration (exact optimum, 3000 N(0,1) blocks): ratio MSE(amax)/MSE(opt) has median 1.32,
p99 3.03 and max 4.49 for b = 16; median 1.23, p99 2.42 and max 4.16 for b = 32. The largest normalised excess found,
(MSE_amax - MSE_opt)/||x||^2, is 0.0265 (b = 16, coordinate search). That is only a lower bound on the supremum of the excess.

```python
import numpy as np
POS = np.array([0, .5, 1, 1.5, 2, 3, 4, 6.]); MID = (POS[1:] + POS[:-1]) / 2
def Q(t): return POS[np.minimum(np.searchsorted(MID, t), 7)]
def sse(x, s): a = np.abs(x); return float(np.sum((a - s * Q(a / s)) ** 2))
def opt(x):  # exact global min: e(s) is quadratic between consecutive breakpoints |x_i|/MID_k
    a = np.abs(x); a = a[a > 0]; bp = np.unique((a[:, None] / MID).ravel()); best = (np.sum(a * a), np.inf)
    for lo, hi in zip(np.r_[bp[0] * 1e-6, bp], np.r_[bp, bp[-1] * 10]):
        g = Q(a / (0.5 * (lo + hi))); d = np.sum(g * g)
        for s in (lo, hi) + ((min(max(np.sum(a * g) / d, lo), hi),) if d else ()):
            if sse(a, s) < best[0]: best = (sse(a, s), s)
    return best[1], best[0]
x = np.r_[4.0, 3.0, 1.5, np.zeros(13)]
s_opt, e_opt = opt(x); e_amax = sse(x, 4.0 / 6)
print(s_opt, e_opt, e_amax); assert e_opt == 0.0 and s_opt == 1.0 and e_amax > 0.13
```

**What is true instead.** No multiplicative constant exists, because the optimum can be exact while amax/6 is not. Two
bounded statements hold. (i) Additive: per element |x_i - s*Q(x_i/s)| <= s at s = amax/6 (the largest half-gap is the
4-6 gap), so SSE(amax/6) <= b*amax^2/36. (ii) Typical-case: the ratio has median about 1.2 to 1.3 and stays below 5 on
Gaussian blocks. Use the exact piecewise-quadratic search above when the optimum matters; it costs O(7b log(7b)) per block.
