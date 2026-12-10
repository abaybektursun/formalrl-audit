# KILL-H2-5: "the optimal-scale objective is unimodal in s, so golden-section search finds the global optimum"

Track H2. Hunter: h-hunter. Scratch: `scratch/coord-4/h-hunter/h2_2.py`.

**False statement.** e(s) = sum_i (|x_i| - s*Q(|x_i|/s))^2 is unimodal on a bracket around amax/6, so golden-section
search (GSS) over the bracket returns the global minimiser.

**Counterexample.** b = 16 block (one N(0,1) draw rounded to 3 decimals):
x = (-0.737, -0.526, -0.781, 0.996, 0.289, -0.956, -0.774, 0.812, 0.426, 1.011, -0.542, -0.089, -0.02, -0.512, -0.949, -0.803).
amax = 1.011. The exact global minimiser is s* = 0.253024 = amax/3.996, with SSE 0.020296, so the block maximum maps to
grid point 4. It lies strictly inside the bracket [amax/10, amax/3.5] = [0.1011, 0.2889]. GSS on that bracket converges
to s = 0.175417 with SSE 0.067328, which is **3.32x** the optimum. The amax rule gives SSE 0.078049. On
[amax/8, amax/4], a 200001-point grid finds 5 strict local minima: (0.1431, 0.1004), (0.1484, 0.1060),
(0.1558, 0.1157), (0.1754, 0.0673), (0.1993, 0.1437), plus the endpoint minimum at amax/4. Across 3000 N(0,1) blocks,
GSS on [amax/8, amax/4] misses the global minimum of the bracket in **1209/3000** cases (worst ratio 3.32).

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
def gss(f, lo, hi, it=100):
    r = (np.sqrt(5) - 1) / 2; c, d = hi - r * (hi - lo), lo + r * (hi - lo); fc, fd = f(c), f(d)
    for _ in range(it):
        if fc < fd: hi, d, fd = d, c, fc; c = hi - r * (hi - lo); fc = f(c)
        else: lo, c, fc = c, d, fd; d = lo + r * (hi - lo); fd = f(d)
    return 0.5 * (lo + hi)
x = np.array([-0.737, -0.526, -0.781, 0.996, 0.289, -0.956, -0.774, 0.812, 0.426, 1.011, -0.542, -0.089,
              -0.02, -0.512, -0.949, -0.803])
amax = np.abs(x).max(); lo, hi = amax / 10, amax / 3.5
s_opt, e_opt = opt(x); s_g = gss(lambda s: sse(x, s), lo, hi)
print(s_opt, e_opt, s_g, sse(x, s_g))
assert lo < s_opt < hi and sse(x, s_g) > 3.3 * e_opt
ss = np.linspace(amax / 8, amax / 4, 20001); es = np.array([sse(x, s) for s in ss])
nmin = int(np.sum((es[1:-1] < es[:-2]) & (es[1:-1] < es[2:]))); print("strict local minima:", nmin); assert nmin >= 4
```

**What is true instead.** e(s) is continuous and piecewise quadratic, with at most 7b breakpoints |x_i|/m_k. It is convex
on each piece and multimodal in general. Its exact global minimum takes O(7b log(7b)) work (sort the breakpoints and
evaluate the clipped vertex of each piece). An incremental sweep that updates sum|x|g and sum g^2 at each breakpoint
brings this to O(7b) after sorting. The exact search is cheap enough to replace GSS outright. Any heuristic must at least
be seeded at the candidates amax/6, amax/4 and amax/3 (block maximum mapped to 6, 4 or 3).
