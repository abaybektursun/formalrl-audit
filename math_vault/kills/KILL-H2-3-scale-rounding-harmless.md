# KILL-H2-3: "rounding the block scale amax/6 to (1,8,7) by round-to-nearest is harmless"

Track H2. Hunter: h-hunter. Target: the reference `verify/float_formats.py::quantize_fp4_e2m1_block` (NOT edited).
Scratch: `scratch/coord-4/h-hunter/h2_3.py`.

**False statement.** Replacing the exact scale s = amax/6 by rn_1_8_7(s), as `quantize_fp4_e2m1_block` does, never
increases the block error beyond a negligible O(u) relative amount, for every finite or non-finite float32 input block.

**Counterexamples** (all using the unmodified reference quantizer):
1. **Normal range, saturation from a downward-rounded scale (mild).** x = c*(6,4,3,2,1.5,1,.5,0, 6,-4,-3,-2,-1.5,-1,-.5,0),
   c = 1 + 2^-8 - 2^-20. The exact scale is c, which gives zero error. rn_1_8_7(c) = 1, so the block maximum normalises to
   6.0234 and clips to 6. SSE = 2.09e-3, an infinite ratio to the exact-scale SSE, yet only 1.5e-5 of ||x||^2. The worst
   extra error found in the normal range is (SSE_rn - SSE_exact)/||x||^2 = 9.5e-4, for blocks (6s, (4..5)s x15) with the
   scale rounded down; that is a 3.9% relative increase in SSE.
2. **Subnormal scales destroy the block (severe).** A block with 0 < amax <= 6*2^-134 ≈ 2.75e-40 (amax = 2.0e-40, for
   example) gets rn_1_8_7(amax/6) = 0. The `scale > 0` guard then **resets the scale to 1.0**, and every entry quantizes
   to 0: 100% relative error, against 0 for the exact scale. In the bf16-subnormal band the scale keeps only a few bits:
   amax = 8.21e-40 gives a relative RMS error of 0.285, and amax = 1e-39 gives 0.102.
3. **NaN laundering.** With one NaN in a block, amax = NaN, `NaN > 0` is False, and the scale becomes 1.0. The NaN
   dequantizes to the **finite value -6**, and every other element is quantized at scale 1: (NaN, 100, -50, 1) -> (-6, 6, -6, 1).
4. **Inf sign flip and block poisoning.** (+inf, 100, -50, 1) -> (**-inf**, NaN, NaN, NaN). The scale is inf, inf/inf = NaN
   argmins to grid index 0 (= -6), and 0*inf gives NaN.
5. **Asymmetric ties (side finding).** argmin on the ascending grid sends every tie toward -infinity:
   Q(5) = 4 but Q(-5) = -6, Q(0.75) = 0.5 but Q(-0.75) = -1, Q(0.25) = 0 but Q(-0.25) = -0.5. The quantizer is not odd,
   and on bf16/fp8 inputs, where ties occur with positive probability, it is biased negative. The hardware convention is
   round-to-nearest-even (5 -> 4 and 0.75 -> 1 for both signs).

```python
import sys; sys.path.insert(0, "/workspace/claude-work/verify")
import numpy as np
from float_formats import quantize_fp4_e2m1_block as qb
np.seterr(all="ignore")
def deq(x):
    q, s = qb(np.asarray(x, np.float32), 16); return q * s[..., None].repeat(16, -1).reshape(q.shape)
c = np.float32(1 + 2**-8 - 2**-20)
g = np.array([6, 4, 3, 2, 1.5, 1, .5, 0, 6, -4, -3, -2, -1.5, -1, -.5, 0], np.float32); x = g * c
e1 = float(np.sum((deq(x).astype(float) - x.astype(float))**2)); print("1:", e1); assert e1 > 2e-3   # exact scale gives 0
x = np.zeros(16, np.float32); x[:3] = [2.0e-40, 1.0e-40, -0.6e-40]
d = deq(x); print("2:", d[:3], qb(x)[1]); assert np.all(d == 0) and qb(x)[1][0] == 1.0             # block wiped
x = np.array([np.nan, 100, -50, 1] + [0] * 12, np.float32)
d = deq(x); print("3:", d[:4]); assert d[0] == -6 and d[1] == 6 and d[2] == -6                     # NaN -> -6
x = np.array([np.inf, 100, -50, 1] + [0] * 12, np.float32)
d = deq(x); print("4:", d[:4]); assert d[0] == -np.inf and np.isnan(d[1])                         # +inf -> -inf
x = np.array([6, 5, -5, .75, -.75, .25, -.25] + [0] * 9, np.float32); q = qb(x)[0]
print("5:", q[:7]); assert q[1] == 4 and q[2] == -6 and q[3] == 0.5 and q[4] == -1                 # not odd
```

**What is true instead.** In the bf16 **normal** range (amax/6 >= 2^-126), round-to-nearest of the scale changes it by
a relative factor (1 - d) with |d| <= 2^-8. Each per-element error |x_i - s*Q(x_i/s)| is 6-Lipschitz in s, so
SSE_rn - SSE_exact <= sum_i (2 e_i d amax + d^2 amax^2) <= b*amax^2*(d/3 + d^2). That is <= 0.021*amax^2 for b = 16,
and the worst observed case is 9.5e-4*||x||^2: effectively harmless. Rounding the scale **up** (ceil to (1,8,7)) removes
saturation entirely. The claim fails only at the edges, and the remedies belong in a new quantizer (float_formats.py is
frozen). Flush blocks with amax/6 < 2^-126 deliberately, or use a power-of-two E8M0 scale chosen by ceil. Map a
non-finite amax to a NaN scale explicitly. Use an odd, round-half-even quantizer (sign * Q(|t|)).
