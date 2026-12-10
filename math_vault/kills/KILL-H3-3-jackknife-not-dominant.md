# KILL-H3-3: "the jackknife-corrected soft-Snell target is never worse than plug-in"

Problem H3. Hunter: w2-hunter (coord-4, wave 3). Scratch: `scratch/coord-4/w2-hunter/`.

**False statement.** For n i.i.d. loss vectors, W_JK = n W(ℓ̄) − (n−1)·mean_i W(ℓ̄_{−i}) has MSE (and |bias|) no larger than
the plug-in W(ℓ̄).

**Counterexample.** P = 3 depths with Bernoulli failure losses, failure probabilities (0.1, 0.3, 0.5), n = 3 samples,
β = 0.02, λ0 = 0.4. Exact enumeration over 512 sample sets gives MSE plug-in **0.01759** and jackknife **0.04260**, i.e. **2.42×** worse.
The jackknife also over-corrects the bias. In a grid search over P ≤ 3, n ≤ 4 the worst case was |bias_JK| = 16.7 × |bias_plug|
(P = 2, n = 4, failure probabilities (0.95, 0.05), β = 0.01). For small β, W is close to the non-smooth min, so its bias is not
a/n + O(n⁻²). The delete-one correction then inflates variance by about (n−1)² times the spread of the leave-one-out values.

```python
import itertools, numpy as np
from scipy.special import logsumexp
P, n, beta, lam0, p = 3, 3, 0.02, 0.4, np.array([0.1, 0.3, 0.5])   # per-depth failure losses Bernoulli(p), n samples
lp = np.log([lam0, lam0*(1-lam0), (1-lam0)**2]); W = lambda L: -beta*logsumexp(-L/beta + lp, axis=-1)
Wt = W(p); outs = np.array(list(itertools.product([0, 1], repeat=P)), float)
po = np.prod(np.where(outs == 1, p, 1-p), 1); mp = mj = 0.0
for idx in itertools.product(range(len(outs)), repeat=n):
    X = outs[list(idx)]; pr = np.prod(po[list(idx)]); wp = W(X.mean(0))
    wj = n*wp - (n-1)*W((X.sum(0)-X)/(n-1)).mean()                  # delete-one jackknife
    mp += pr*(wp-Wt)**2; mj += pr*(wj-Wt)**2
print(f"MSE plug-in={mp:.5f}  MSE jackknife={mj:.5f}  ratio={mj/mp:.2f}"); assert mj > 2.4*mp
```

**What is true instead.** Concavity gives W_JK ≥ W(ℓ̄), so the correction always moves in the right direction, but by too much
or with too much variance when β ≲ σ/√n. A safe rule is to apply the jackknife only when β ≥ c·max_l σ_l/√n (smooth
regime, bias ~ E Var_{q*}(δ̄)/(2β) = O(1/n)), or to choose between plug-in and jackknife by a cross-validated MSE estimate.
Otherwise use plug-in with the upper bound of KILL-H3-2.
