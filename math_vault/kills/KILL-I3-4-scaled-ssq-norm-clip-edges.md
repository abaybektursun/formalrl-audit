# KILL-I3-4: "the single-pass scaled sum-of-squares global L2 norm + clip is safe for all gradient arrays"

Problem I3(b) (priority 0). Hunter: h-hunter. Scratch: `scratch/coord-4/h-hunter/i3_norm.py`.

**False statement.** A one-pass associative global norm over many arrays is robust to overflow, underflow, inf/NaN and
all-zero arrays. Two forms are attacked. (i) Naive: fp32 sum of squares. (ii) Scaled (LAPACK-lassq style) monoid with
leaf (s, q) = (max|a|, sum (a/s)^2), combine s = max(s1, s2), q = q1 (s1/s)^2 + q2 (s2/s)^2, and norm = s sqrt(q).
Clip: g <- g * min(1, max_norm/(norm + eps)).

**Counterexamples (binary32).**
| input | naive fp32 | scaled monoid | true |
|---|---|---|---|
| 1000 N(0,1) grads + **one all-zero array** (frozen or unused expert) | 30.92 (ok) | **NaN**: the leaf computes 0/0, and every clipped grad becomes NaN | 30.92 |
| 4 entries of 2e19 | **inf**: the clip coefficient max_norm/inf = 0 **zeroes all grads** | 4.0e19 (ok, coefficient 2.5e-20) | 4.0e19 |
| 1000 entries of 1e-23 | **0**: squares flush below 1.4e-45 | 3.162e-22 (ok) | 3.162e-22 |
| one +inf entry | inf, so the clip silently zeroes the finite grads | **NaN** (inf/inf), so all grads become NaN | inf (step should be skipped) |
| 2^25 ones, sequential fp32 accumulation | norm 4096 (sum stalls at 2^24; **-29%**) | n/a | 5792.6 |

The all-zero case is the dangerous one for a production run. Mixture-of-experts layers with an idle expert, or frozen
embeddings, give exactly-zero gradient arrays every step, and **one** of them makes the scaled norm NaN, which then
propagates into every parameter.

```python
import numpy as np
np.seterr(all="ignore"); f32 = np.float32
def leaf(a): a = a.astype(f32); s = np.max(np.abs(a)); return s, np.sum(np.square(a / s), dtype=f32)
def comb(p, q): s = np.maximum(p[0], q[0]); return s, p[1] * (p[0] / s)**2 + q[1] * (q[0] / s)**2
def scaled(arrs):
    st = (f32(0), f32(0))
    for a in arrs: st = comb(st, leaf(a))
    return st[0] * np.sqrt(st[1])
naive = lambda arrs: np.sqrt(sum(np.sum(np.square(a.astype(f32)), dtype=f32) for a in arrs))
g = [np.random.default_rng(0).standard_normal(1000).astype(f32), np.zeros(10, f32)]
n = scaled(g); coef = np.minimum(f32(1), f32(1.0) / (n + f32(1e-6))); print("scaled, zero array:", n, coef)
assert np.isnan(n) and np.isnan(coef)
big = [np.full(4, 2e19, f32)]; n = naive(big); print("naive, 2e19:", n, f32(1.0) / (n + f32(1e-6)))
assert np.isinf(n) and f32(1.0) / (n + f32(1e-6)) == 0
assert naive([np.full(1000, 1e-23, f32)]) == 0
assert np.isnan(scaled([np.array([np.inf, 1.0], f32)]))
```

**What is true instead.** The scaled monoid is exact and overflow/underflow-free in binary32 (relative error about
(log2 P + n_leaf) u) once guarded. (1) leaf of an all-zero or empty array = (0, 0), with no division. (2) combine:
if s = 0 return (0, 0), and treat a q_i with s_i = 0 as 0. (3) Use a power-of-two s = 2^ceil(log2 max|a|), so a/s and
the rescale (s_i/s)^2 are exact. (4) Carry a separate non-finite flag (any inf/NaN) through the reduction and skip the
step, or raise, instead of producing 0 or NaN coefficients. (5) Write the clip as c = max_norm / max(norm, max_norm),
or min(1, max_norm/(norm + eps)) with eps <= 1e-6 * max_norm, so that norm = max_norm gives c = 1 exactly. Every guard
is a select, not a branch, so the kernel keeps zero host syncs: one fused flag plus (s, q) per block, one all-reduce.
