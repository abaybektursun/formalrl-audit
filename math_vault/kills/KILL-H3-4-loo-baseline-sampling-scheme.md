# KILL-H3-4: "the score-function gate gradient with a leave-one-out baseline over K halts is unbiased" (as used in practice)

Problem H3. Hunter: w2-hunter (coord-4, wave 3). Scratch: `scratch/coord-4/w2-hunter/`.

**What survives.** With K halts drawn **i.i.d.** from q_a, ĝ = (1/K)Σ_k (c_k − mean_{j≠k} c_j) ∇_a log q_a(τ_k),
c = ℓ̂_τ + β log(q_τ/p0(τ)), is exactly unbiased for dL/da (A6.3(b)). This holds also when one noisy loss vector ℓ̂ is shared
by all K halts (verified by enumeration, error 0).

**False in the deployed variants.** P = 3, β = 0.3, λ0 = 0.25, a = (−0.4, 0.6), ℓ = (1, 0.6, 0.8). True gradient
(0.10443, 0.04240).
1. *K distinct halts* (sampling without replacement, a common choice for diversity), K = 2: E ĝ = (0.16258, 0.05859).
2. *Standardised advantages* (LOO baseline then divide by the group std, GRPO style), K = 4: E ĝ = (0.48832, 0.16056).
   This is 4.7× and 3.8× the truth, so the direction changes too, not just the scale.
3. *K = 1*: the LOO baseline is 0/0 = NaN.

```python
import itertools, math, numpy as np
from scipy.special import expit
P, beta, lam0 = 3, 0.3, 0.25; a = np.array([-0.4, 0.6]); ell = np.array([1.0, 0.6, 0.8])
lam = expit(a); S = np.concatenate([[1.0], np.cumprod(1-lam)]); q = np.concatenate([S[:-1]*lam, [S[-1]]])
p0 = np.array([lam0, lam0*(1-lam0), (1-lam0)**2]); c = ell + beta*np.log(q/p0)      # per-halt cost
score = lambda t: np.array([(1-lam[l]) if t == l else (-lam[l] if t > l else 0.0) for l in range(P-1)])
truth = sum(q[t]*c[t]*score(t) for t in range(P))                                    # = dL/da (A6.3b)
est = lambda ts: np.mean([(c[t]-np.mean([c[u] for j, u in enumerate(ts) if j != k]))*score(t) for k, t in enumerate(ts)], 0)
iid = sum(q[t1]*q[t2]*est((t1, t2)) for t1 in range(P) for t2 in range(P))
wor = sum(q[t1]*q[t2]/(1-q[t1])*est((t1, t2)) for t1, t2 in itertools.permutations(range(P), 2))
grpo = sum(np.prod(q[list(ts)])*est(ts)/(np.std(c[list(ts)])+1e-8) for ts in itertools.product(range(P), repeat=4))
print("truth", truth, "iid", iid, "w/o replacement", wor, "LOO/std", grpo)
assert np.allclose(iid, truth, atol=1e-15) and np.abs(wor-truth).max() > 0.05 and np.abs(grpo/truth - 1).max() > 2
```

**What is true instead.** LOO is unbiased iff τ_k is independent of the other halts (τ_j)_{j≠k} and of everything that
enters b_k. For K distinct halts use the unordered-set estimator with importance weights q(τ)/P(τ ∈ sample)
(Kool et al. 2019, "Buy 4 REINFORCE samples"). Do not divide by a sample std; if scaling is needed, use a constant
or a scale estimated on independent data. Fall back to no baseline at K = 1.
