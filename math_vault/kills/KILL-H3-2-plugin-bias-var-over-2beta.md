# KILL-H3-2: "the plug-in soft-Snell target W(ℓ̂) is biased by at most Var/(2β)"

Problem H3, THM-F1 §7 (A6.2, A6.4). Hunter: w2-hunter (coord-4, wave 3). Scratch: `scratch/coord-4/w2-hunter/`.

**False statement.** 0 ≤ W(E ℓ̂) − E W(ℓ̂) ≤ Var(ℓ̂_l)/(2β), with Var the per-depth variance.

**Counterexample.** Losses that are failure indicators, ℓ̂_l = 1 − r_l with r_l ~ Bernoulli(ε) iid over depths.
This is the usual sampled-reward case. P = 8, ε = 0.002, β = 0.2, λ0 = 0.25. Exact enumeration over the 256 outcomes gives
bias = **0.007049** against Var/(2β) = 0.004990, a ratio of **1.41**. The ratio grows with P and as ε → 0
(P = 16: 2.37; with q* spread over many depths it tends to 2β²(e^{1/β} − 1) − 2β ≈ 11.4 at β = 0.2). It is unbounded as β → 0.
A Bernoulli variable with small ε has a sub-Gaussian proxy ≫ ε(1 − ε): a rare success is a large negative deviation, and the softmin
amplifies it exponentially.

```python
import itertools, math, numpy as np
from scipy.special import logsumexp
P, eps, beta, lam0 = 8, 0.002, 0.2, 0.25                     # ell_hat_l = 1 - Bernoulli(eps) success, iid over depths
lp = np.log([lam0*(1-lam0)**l for l in range(P-1)] + [(1-lam0)**(P-1)])
W = lambda L: -beta*logsumexp(-L/beta + lp, axis=-1)          # = W_1 of the soft Snell recursion (A6.2)
R = np.array(list(itertools.product([0, 1], repeat=P)), float); pr = eps**R.sum(1)*(1-eps)**(P-R.sum(1))
bias = W(np.full(P, 1-eps)) - pr @ W(1-R); var = eps*(1-eps)
print(f"bias={bias:.6f}  Var/(2beta)={var/(2*beta):.6f}  ratio={bias/(var/(2*beta)):.3f}")
assert bias > 1.4*var/(2*beta)
```

**What is true instead.** W_1 = −β log Σ_l p0(l) e^{−ℓ_l/β} exactly, so with δ = ℓ̂ − ℓ:
bias = β E log Σ_l q*_l e^{−δ_l/β} ∈ [0, β log Σ_l q*_l E e^{−δ_l/β}] (Jensen), which is at most max_l β K_{−δ_l}(1/β) (CGF). Consequences:
(i) for Gaussian noise the bound is exactly σ²/(2β), with any correlation; (ii) for sub-Gaussian noise use the
*proxy* variance σ_ψ²/(2β), not Var; (iii) always bias ≤ E max_l(−δ_l) (softmin is 1-Lipschitz in sup norm);
(iv) only to second order is bias ≈ E Var_{q*}(δ)/(2β) ≤ Σ q*_l(1−q*_l)σ_l²/(2β). With a single noisy depth the curvature bound
|∂²W| ≤ 1/(4β) gives σ²/(8β) globally. The violation needs several noisy depths and a heavy lower tail.
