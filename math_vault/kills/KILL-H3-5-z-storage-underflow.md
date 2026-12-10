# KILL-H3-5: "storing Z = e^{−W/β} in (1,8,7) is safe for β ≥ 1e-2"

Problem H3, THM-F1 A6.5(a) (affine Z-recursion). Hunter: w2-hunter (coord-4, wave 3). Scratch: `scratch/coord-4/w2-hunter/`.

**False statement.** The affine form Z_l = λ0 e^{−ℓ_l/β} + (1−λ0) Z_{l+1} can be stored in (1,8,7) for β ≥ 10⁻².

**Counterexample.** (1,8,7) has the binary32 exponent range: the smallest subnormal is 2⁻¹³³ ≈ 9.18e−41 and the smallest normal is
2⁻¹²⁶ ≈ 1.18e−38. At β = 10⁻² the stored Z is **0** for every W ≥ 0.93, which includes every cross-entropy-sized loss
(W = 2.3 → Z = 0 → W = −β log 0 = **+inf**). Negative W (rewards, centred losses) overflows: W = −0.9 → Z = +inf → W = −inf. For
0.874 < W < 0.93, Z is subnormal and loses precision: W = 0.91 gives an 8.6 % relative error in Z, far above u = 2⁻⁸. Any
β < W_max/87.3 is unsafe, so β = 1e−2 is safe only for |W| < 0.87.

```python
import math, numpy as np
def rn_1_8_7(x):                                      # bit-exact RNE binary32 -> (1,8,7) (as verify/float_formats.py)
    b = np.asarray(x, np.float32).view(np.uint32); b = (b + np.uint32(0x7FFF) + ((b >> np.uint32(16)) & np.uint32(1))) & np.uint32(0xFFFF0000)
    return b.view(np.float32)
beta = 1e-2
with np.errstate(divide="ignore", over="ignore"):
    for W, expect in [(0.93, np.inf), (2.3, np.inf), (-0.9, -np.inf)]:   # CE-sized W; a negative (reward) W
        Z = rn_1_8_7(np.float32(math.exp(-W/beta)) if W > 0 else np.float32(np.inf))
        Wb = -beta*np.log(np.float64(Z)); print(W, "->", Z, Wb); assert Wb == expect
    Z = rn_1_8_7(np.float32(math.exp(-0.91/beta))); assert abs(-beta*math.log(Z) - 0.91) > 8*beta*2**-8   # subnormal: 8.6% rel. error in Z
```

**What is true instead.** Keep the recursion in the log domain (THM-F1 P9, Theorem 9.2: W stored directly, softmin via
`min − β·log1p(exp(−|x−y|/β))`, errors not amplified). Alternatively store a *shifted* Z̃_l = e^{−(W_l − c_l)/β} with a per-row
reference c_l (e.g. c_l = min_{j≥l} ℓ_j), so that Z̃ ∈ [e^{−(Λ−c)/β}, 1]. Plain Z storage is safe iff |W|/β ≤ 87.3 (binary32/(1,8,7)
normal range); for fp8 e4m3, iff W/β ≤ 6.2.
