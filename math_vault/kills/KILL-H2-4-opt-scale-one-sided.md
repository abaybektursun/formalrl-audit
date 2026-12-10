# KILL-H2-4: "the MSE-optimal scale is always >= amax/6" (and the converse "always <= amax/6")

Track H2. Hunter: h-hunter. Scratch: `scratch/coord-4/h-hunter/h2_2.py`.

**False statements.** (a) s_opt >= amax/6 for every block (clipping never pays). (b) s_opt <= amax/6 for every block.

**Counterexamples (exact optimum from the piecewise-quadratic enumeration).**
* (a) fails: x = (6.2, 4, 4, ..., 4) (b = 16). s_opt = 277.2/276 = 1.004348 < amax/6 = 1.033333. The value 6.2 is clipped
  to 6 so that the fifteen 4's land on the grid: SSE(opt) = 0.03478 against SSE(amax/6) = 0.2667.
* (b) fails: x = (4, 3, 1.5, 0, ...). s_opt = 1 = amax/4 > amax/6 = 0.667; the block's maximum maps to grid point 4, not 6.
* Both cases are common: on 3000 N(0,1) blocks, s_opt < amax/6 in 1151 (b = 16) and 1301 (b = 32), and s_opt > amax/6
  in the remainder.

```python
import numpy as np
POS = np.array([0, .5, 1, 1.5, 2, 3, 4, 6.]); MID = (POS[1:] + POS[:-1]) / 2
def Q(t): return POS[np.minimum(np.searchsorted(MID, t), 7)]
def sse(x, s): a = np.abs(x); return float(np.sum((a - s * Q(a / s)) ** 2))
def opt(x):
    a = np.abs(x); a = a[a > 0]; bp = np.unique((a[:, None] / MID).ravel()); best = (np.sum(a * a), np.inf)
    for lo, hi in zip(np.r_[bp[0] * 1e-6, bp], np.r_[bp, bp[-1] * 10]):
        g = Q(a / (0.5 * (lo + hi))); d = np.sum(g * g)
        for s in (lo, hi) + ((min(max(np.sum(a * g) / d, lo), hi),) if d else ()):
            if sse(a, s) < best[0]: best = (sse(a, s), s)
    return best[1], best[0]
xa = np.r_[6.2, np.full(15, 4.0)]; sa, ea = opt(xa)
xb = np.r_[4.0, 3.0, 1.5, np.zeros(13)]; sb, eb = opt(xb)
print(sa, 6.2 / 6, ea, sse(xa, 6.2 / 6)); print(sb, 4 / 6)
assert sa < 6.2 / 6 - 0.02 and ea < sse(xa, 6.2 / 6) / 7     # (a) is false
assert sb > 4 / 6 + 0.3                                       # (b) is false
```

**What is true instead.** A two-sided bracket always holds:
amax*(1 - sqrt(b-1)/6)/6 <= s_opt <= 4*amax. For the lower end, SSE(amax/6) <= (b-1)(amax/6)^2, because the max element is
exact and every other element is within one half-gap <= s, while clipping costs >= (amax - 6s)^2. For the upper end, any
s > 4*amax rounds every entry to 0. The lower end is informative only for b <= 36 (b = 16 gives s_opt >= amax/16.9). Inside
the bracket the optimum is the vertex of one quadratic piece, s* = sum|x_i|g_i / sum g_i^2, for that piece's grid
assignment g, and it can sit on either side of amax/6. A search restricted to one side loses up to 7.7x in SSE (case (a)).
