# KILL-G1-P2: under SR, the first-order additive variance budget underestimates long weight-tied chains

*Authors:* g-precision (construction, `notes/coord-4/g1_precision_budget.md` §B8); trimmed reproduction by the
coordinator math-swarm-4-combinatorial-unification. *Definitions:* THM-G1 claim 6, §5.

## False statement
Under unbiased stochastic rounding (SR), `E|g~ - g|^2 = sum_i eps_i^2` holds to within a constant-factor-free error
for chains of any length (equivalently: the SR rounding bias is negligible whatever the depth).

## Counterexample
Take the tied tanh fixed-point chain `h_i = h_{i-1} + (tanh(h_{i-1}) - tanh(h*))/N` at its fixed point `h*`, with E4M3
SR storage of `h*` at every stage. The second-order rounding bias `b_i = (1/2) sum_k sigma_ik^2 B_ik` has the same sign
at every stage, so it adds coherently, growing like `N^2` against the variance's `N`. At `N = 768`:
`E|lam~ - lam|^2 / sum eps_i^2 = 1.24 ± 0.009`, more than 25 standard errors above 1. The bias-corrected prediction
`1 + (|sum b_i|^2 + tau)/sum eps_i^2 = 1.236` matches. At `N = 12` the ratio is 0.99.

## Reproduction (self-contained; run from the repository root; about 6 s)
```python
import sys; sys.path.insert(0, "verify")
import numpy as np, g_storage_formats as sf
rng = np.random.default_rng(0); n = 64
hstar, c = rng.standard_normal(n), rng.standard_normal(n)
t = np.tanh(hstar); p1 = 1 - t*t; p2 = -2*t*p1; p3 = -2*p1*(1 - 3*t*t)
ratios = {}
for N in (12, 768):                               # tied tanh fixed-point chain, E4M3 storage with SR
    w = 1.0 / N
    var, mu3 = sf.store_variance(hstar, "Q"), sf.store_third_moment(hstar, "Q")
    lam0 = c * (1 + w*p1)**N
    a = lam0 * w * p2 / (1 + w*p1); B = lam0 * w * p3 / (1 + w*p1)
    eps2 = N * np.sum(a*a*var); b = N * 0.5 * B * var; tau = N * np.sum(mu3 * a * B)
    M = 2000; lam = np.broadcast_to(c, (M, n)).copy()
    for i in range(N):
        ts = np.tanh(sf.store(hstar, "Q", "sr", rng, batch=M)); lam *= 1 + w*(1 - ts*ts)
    q = np.sum((lam - lam0)**2, 1)
    r, se, corr = q.mean()/eps2, q.std(ddof=1)/np.sqrt(M)/eps2, 1 + (np.sum(b*b) + tau)/eps2
    ratios[N] = r
    print(f"N={N:4d}  E|lam~-lam|^2 / sum eps_i^2 = {r:.4f} +- {se:.4f}   bias-corrected prediction = {corr:.4f}")
    assert abs(r - corr) < 6 * se + 0.01          # the second-order bias term explains the excess
assert ratios[12] < 1.05 and ratios[768] > 1.15    # first-order law underestimates by > 15% (> 25 SE) at N = 768
print("KILL reproduced: SR first-order budget underestimates the tied-chain error by", round(ratios[768], 2), "x")
```

## What is true instead
`E|F|^2 = sum_i eps_i^2` holds exactly for the linearised error. The full error obeys
`E|g~ - g|^2 <= sum_i eps_i^2 + (sum_i beta_i)^2 + tau + V_2`, so a budget that is safe for long tied chains carries two
additive accumulators, `sum_i eps_i^2 + (sum_i beta_i)^2 <= E_max` (THM-G1 §5). For `(1,8,7)` storage the bias term
is `2^8` times smaller.
