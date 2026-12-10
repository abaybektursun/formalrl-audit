# KILL-D7-3: "the softcap z = tau*tanh(x/tau) and its derivative are safe for all finite inputs in fp32"

Problem D7(a). Hunter: h-hunter. Scratch: `scratch/coord-4/h-hunter/d7_attack.py`; see also `kills/KILL-D3-4-softcap-ce-bf16-relative.md`.

**False statements and counterexamples** (binary32, tau = 30).
1. *Forward via the exp ratio* tanh(y) = (e^{2y} - 1)/(e^{2y} + 1), the usual hand-written form when a kernel language
   lacks tanh: e^{2y} overflows for y > 44.36, i.e. **x >= 1331**, and gives inf/inf = **NaN**. Measured: x = 1340 -> NaN,
   x = 1400 -> NaN. The negative side is fine (e -> 0 gives -1). np.tanh gives 30.0.
2. *Backward via 1 - tanh^2* (or 1 - (z/tau)^2): fp32 tanh(y) rounds to exactly 1 for y >~ 9.0. At x = 300 (y = 10) it
   computes **0** against a true sech^2 = 8.2e-9, a relative error of 1. From (1,8,7)-stored z this happens already at
   y >~ 3.1 (KILL-D3-4). The absolute error is <= 4e^{-2|y|}, so this matters only for relative-error claims and for
   logit-growth diagnostics.

```python
import numpy as np
np.seterr(all="ignore"); f32 = np.float32; tau = f32(30.0)
def tanh_naive(y): e = np.exp(f32(2) * y); return (e - 1) / (e + 1)
v = tau * tanh_naive(f32(1340.0) / tau); print(v); assert np.isnan(v)
y = f32(300.0) / tau; d = 1 - np.tanh(y)**2; true = 4 / (np.exp(10.0) + np.exp(-10.0))**2
print(d, true); assert d == 0 and true > 8e-9
```

**What is true instead.** Use the odd, overflow-free form tanh(y) = sign(y)*(1 - 2/(e^{2|y|} + 1)), or
-expm1(-2|y|)/(1 + e^{-2|y|}) for accuracy near 0. It is finite for all finite y and saturates exactly at +-1. Compute
sech^2(y) = 4e^{-2|y|}/(1 + e^{-2|y|})^2 from the pre-cap x, which the fused kernel has in registers (acc), rather
than from z. With these forms the forward has relative error <= 2u and the derivative <= 4u for all finite x.
