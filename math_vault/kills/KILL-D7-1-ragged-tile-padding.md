# KILL-D7-1: "the online (m, s) LSE over V-tiles is exact for a ragged last tile with a plain masked load"

Problem D7(a) (priority 0). Hunter: h-hunter. Scratch: `scratch/coord-4/h-hunter/d7_attack.py`.

**False statement.** With BV = 1024 and M = 202048 (198 tiles; the last has **320** valid columns and **704** padding
columns), loading the last tile with a masked load whose fill value is 0.0 (the common `other=0.0` default, or a
zero-padded W/b), or masking with -inf *before* the softcap, leaves the online LSE and the CE unchanged.

**Counterexamples** (binary32, tau = 30, z = tau*tanh(x/tau)):
| row | fill | CE computed | CE true | rel. err |
|---|---|---|---|---|
| confident: x_t = 12, others -60 | 0.0 (z = 0) | **7.86e-3** | 6.24e-13 | **1.3e10** |
| diffuse: x ~ N(-2, 2.5^2) | 0.0 | 14.05993 | 14.05876 | 8.3e-5 |
| all x near -tau saturation (x = -84) | -inf *before* softcap (z = -tau, not -inf) | 11.36094 | 11.35815 | 2.5e-4 |
| any | -inf *after* softcap | exact (1.3e-9, fp32 noise) | | |

Each padding column adds e^{z_fill - m} to s. With fill z = 0 that is 704 e^{-m}, which dominates confident rows. The
backward is wrong in the same way: p_pad = e^{-LSE} != 0 is written into nonexistent columns of dW/dlogits, and the
target gradient is p_t - 1 = -7.9e-3 instead of -6e-13.

```python
import numpy as np
np.seterr(all="ignore"); f32 = np.float32; tau = f32(30.0); M, BV = 202048, 1024; T = -(-M // BV)
x = np.full(M, -60.0, f32); x[7] = 12.0
z = tau * np.tanh(x / tau)
true = np.log1p(np.sum(np.exp(np.delete(z, 7).astype(float) - float(z[7]))))
def online(ztiles):
    m, s = f32(-np.inf), f32(0)
    for zt in ztiles:
        mn = max(m, zt.max()); s = s * np.exp(m - mn) + np.sum(np.exp(zt - mn), dtype=f32); m = mn
    return m + np.log(s)
xp = np.zeros(T * BV, f32); xp[:M] = x                                  # other=0.0
ce0 = float(online((tau * np.tanh(xp / tau)).reshape(T, BV)) - z[7])
zp = np.full(T * BV, -np.inf, f32); zp[:M] = z                           # mask AFTER softcap
ce1 = float(online(zp.reshape(T, BV)) - z[7])
print(M - (T - 1) * BV, true, ce0, ce1)
assert M - (T - 1) * BV == 320 and ce0 > 1e8 * true and abs(ce1 - true) < 1e-6
```

**What is true instead.** The online LSE is exact for ragged tiles when the fill is applied to the **post-softcap**
logits and equals -inf, i.e. `z = tl.where(col < M, tau*tanh(acc/tau), -inf)`, and the backward stores p only under the
same column mask. With M = 202048 and BV = 1024 the last tile is 31.25% full. Masking before the softcap leaks
704*e^{-tau-m} per row: harmless only when e^{-tau-m} << u*s, i.e. for m >= -tau + 17 in fp32. Do not rely on it.
