# KILL-D7-4: "Shannon entropy computed as H = LSE - sum_i p_i z_i is accurate (relative error <= c*u) in fp32"

Problem D7(b) ("single-pass selective log-prob + Shannon entropy"). Hunter: h-hunter. Scratch: `scratch/coord-4/h-hunter/d7_attack.py`.

**False statement.** Accumulating LSE (online m, s) and sum p z in binary32 and subtracting gives H with small relative error.

**Counterexamples.** Near-one-hot rows with z_max = 29.9 (close to tau = 30) and the other logits gap lower (+0.01 N(0,1)).
Truth is from mpmath at 40 digits.
| gap, M | H true | naive fp32 | rel. err | stable fp32 (below) | rel. err |
|---|---|---|---|---|---|
| 25, 1024 | 3.694e-7 | **0** | **1.0** | 3.694036e-7 | 1.8e-8 |
| 20, 1024 | 4.430e-5 | 4.387e-5 | 9.7e-3 | 4.429744e-5 | 8.9e-8 |
| 18, 202048 | 5.829e-2 | | 3.5e-5 | | 1.1e-7 |
| 12, 202048 | 7.4536 | | 3.2e-7 | | 1.2e-7 |

The absolute error of the naive form is about u*|z_max| ≈ 1.8e-6, independent of H. Entropy bonuses and entropy
monitoring are therefore meaningless below about 1e-4 in fp32, and below about 0.1 if any statistic is (1,8,7).

```python
import numpy as np, mpmath as mp
f32 = np.float32; mp.mp.dps = 40
rng = np.random.default_rng(0)
zr = (np.full(1024, 4.9) + 0.01 * rng.standard_normal(1024)).astype(f32); zr[0] = f32(29.9)
m = zr.max(); e = np.exp(zr - m, dtype=f32); s = np.sum(e, dtype=f32); p = e / s
H_naive = (m + np.log(s)) - np.sum(p * zr, dtype=f32)
H_stable = np.log1p(np.sum(e[1:], dtype=f32)) + np.sum(p[1:] * (m - zr[1:]), dtype=f32)
zz = [mp.mpf(float(v)) for v in zr]; S = mp.fsum(mp.e**(v - zz[0]) for v in zz)
H_true = float(mp.log(S) - mp.fsum(mp.e**(v - zz[0]) / S * (v - zz[0]) for v in zz))
print(H_true, H_naive, H_stable)
assert abs(H_naive - H_true) / H_true > 0.5 and abs(H_stable - H_true) / H_true < 1e-5
```

**What is true instead.** Use H = log1p(t) + w/(1 + t), where, relative to the running max m,
t = sum_{i != argmax} e^{z_i - m} (tail mass; s = 1 + t) and w = sum_i e^{z_i - m}(m - z_i) >= 0. Every term is
non-negative, so the relative error is O(u) for every row (measured <= 1.2e-7 above). Associative tile merge, for
(m1, t1, w1) and (m2, t2, w2) with m1 >= m2: d = m1 - m2, r = e^{-d}, then m = m1, t = t1 + r(1 + t2),
w = w1 + r(w2 + d(1 + t2)). These are additions of non-negative terms only, and the identity is (-inf, -1, 0) with r := 0.
That is 3 fp32 scalars per row (plus z_y for the selective log-prob), the same wire cost as (m, s, z_y) + 1. The merge
is checked against mpmath: worst relative error 1.8e-6 (about 30u, from the fp32 summation of 4096 terms) over 200 near-one-hot rows split into 7 ragged tiles.
