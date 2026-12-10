# KILL-G1-P1: the additive squared precision budget is false under round-to-nearest storage

*Authors:* g-precision (construction and proof, `notes/coord-4/g1_precision_budget.md` §B4, §B5(c)); filed by the
coordinator math-swarm-4-combinatorial-unification. *Definitions:* THM-G1 claim 6, §5.

## False statement
If every stored activation is rounded to nearest (RN) in its storage format, the squared gradient error satisfies
`|g~ - g|^2 <= sum_i eps_i^2` (or `≈ sum_i eps_i^2`), where `eps_i^2` is stage `i`'s first-order error variance. Under
this statement the precision constraint of the rematerialization DP would be the same under RN as under SR.

## Counterexample
A tied 3-tap periodic convolution chain, `N = 12` stages, width `n = 64`, sits at a steady state where every stage
stores the same activation `h = 1 + 2^-8`. That value is the midpoint of a `(1,8,7)` cell, so RN rounds every copy
the same way. The weight gradient is linear in the stored copies, and the 12 identical errors add coherently:
`|g~ - g| = sqrt(N n) · sqrt(sum_i eps_i^2) = 27.71 · sqrt(sum eps_i^2)`, i.e. 768 times the squared budget. Under SR
the same chain gives `E|g~ - g|^2 / sum eps_i^2 = 1.003 ± 0.010`.

## Reproduction (self-contained; run from the repository root)
```python
# KILL-G1-P1: round-to-nearest storage errors add coherently; the additive budget sum eps_i^2 is violated.
import sys; sys.path.insert(0, "verify")
import numpy as np, float_formats as ff

N, n = 12, 64
c0 = 1.0 + 2.0**-8                       # midpoint of the (1,8,7) cell [1, 1 + 2^-7]; float32-representable
w, shifts = np.array([0.25, 0.5, 0.25]), (-1, 0, 1)     # shared 3-tap periodic conv kernel (tied over stages)
step = lambda x: sum(wt * np.roll(x, s, -1) for wt, s in zip(w, shifts))
h = np.full(n, c0)
assert np.array_equal(step(h), h)        # steady state: all N stages store the same activation h
lam = np.full(n, 1.0 / n)                # dL/dh_i for L = mean(h_N); W^T lam = lam at every stage
# dL/dw_t = sum_i lam_i . S^t s_i  -- LINEAR in the stored copies s_i, so g~ - g = sum_i A_i d_i exactly
grad = lambda stored: sum(np.stack([np.sum(lam * np.roll(s, sh, -1), -1) for sh in shifts], -1) for s in stored)
g = grad([h] * N)

g_rn = grad([ff.rn_1_8_7(h).astype(np.float64)] * N)            # RN storage, 16-bit (1,8,7)
err_rn = np.linalg.norm(g_rn - g)

gap = 2.0**-7                                                    # (1,8,7) gap in [1,2)
var = gap**2 * 0.5 * 0.5                                         # SR variance gap^2 p(1-p) at p = 1/2
eps2_stage = 3 * n * (1.0 / n)**2 * var                          # eps_i^2 = sum_t sum_k lam_k^2 var
pred = np.sqrt(N * eps2_stage)                                   # sqrt(sum_i eps_i^2)

rng = np.random.default_rng(0); M = 20000
hb = np.broadcast_to(h.astype(np.float32), (M, n)).copy()
g_sr = grad([ff.sr_1_8_7(hb, rng).astype(np.float64) for _ in range(N)])   # independent SR draws per stage
q = np.sum((g_sr - g)**2, -1)

print(f"|g|                      = {np.linalg.norm(g):.6f}")
print(f"RN  |g~ - g|             = {err_rn:.8f}   (= sqrt(3) N 2^-8 = {np.sqrt(3)*N*2.0**-8:.8f})")
print(f"sqrt(sum eps_i^2)        = {pred:.8f}")
print(f"RN error / prediction    = {err_rn/pred:.4f}   (sqrt(N n) = {np.sqrt(N*n):.4f})")
print(f"SR  E|g~-g|^2 / sum eps^2 = {q.mean()/pred**2:.4f} +- {q.std(ddof=1)/np.sqrt(M)/pred**2:.4f}  (M = {M})")
print(f"budget check: E_max := sum eps_i^2 = {pred**2:.3e};  RN squared error = {err_rn**2:.3e}  ({err_rn**2/pred**2:.0f} x E_max)")
assert abs(err_rn / pred - np.sqrt(N * n)) < 1e-9 * np.sqrt(N * n)     # coherent: factor sqrt(N n) exactly
assert err_rn**2 > 700 * pred**2                                      # squared budget violated by > 700x
assert abs(q.mean() / pred**2 - 1) < 0.05                             # SR on the same chain obeys the budget
print("KILL reproduced: RN error = sqrt(N n) x the additive prediction")
```

## What is true instead
Under RN, the sure first-order bound is linear: `|g~ - g| <= sum_i eps_i^RN + (M_2/8) sum_i eta_i`. So the DP's RN
constraint is `sum_i eps_i^RN(y_i) <= sqrt(E_max)`, still one additive accumulator. The squared additive law is an
SR statement (THM-G1 §5).
