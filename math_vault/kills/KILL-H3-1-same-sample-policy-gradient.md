# KILL-H3-1: "plugging unbiased noisy losses into the fixed-policy gate gradient dL/da is unbiased, even when the same samples choose the policy"

Problem H3, THM-F1 §7 A6.3(b). Hunter: w2-hunter (coord-4, wave 3). Scratch: `scratch/coord-4/w2-hunter/`.

**False statement.** E[dL/da(a(ℓ̂), ℓ̂)] = E[dL/da(a(ℓ̂), ℓ)] when the policy logits `a` are fitted to the same
samples `ℓ̂` (for example `a = a*(ℓ̂)` from A6.2, or a gate distilled from noisy soft-Snell targets).

**What survives.** For a policy fixed independently of `ℓ̂`, dL/da (A6.3(b)) is affine in ℓ, because `V_{l+1}` is linear in ℓ
for fixed hazards. Plug-in is then exactly unbiased, also with noise correlated across depths. This is asserted in the
snippet, error 0 at `atol=1e-15`.

**Counterexample.** P = 2, ℓ = (0.5, 0.3), β = 0.2, λ0 = 0.3, ℓ̂_1 = 0.5 ± 0.3 (equiprobable), ℓ̂_2 = 0.3. With
`a = a*(ℓ̂)` the plug-in gradient is identically 0, because of the envelope property A6.3(a). The true gradient at the
chosen policy has mean **+0.0315**. The bias is Cov(A(a(ℓ̂)), ℓ̂ − ℓ), where A(a) is the coefficient of ℓ in the affine map.

```python
import math, numpy as np
from scipy.special import expit
def dLda(a, ell, beta, lam0):                       # THM-F1 A6.3(b), fixed policy
    P = len(ell); lam = expit(a); a0 = math.log(lam0/(1-lam0)); V = ell[-1]; g = np.zeros(P-1)
    kl = lambda x: x*math.log(x/lam0) + (1-x)*math.log((1-x)/(1-lam0))
    Vs = [0.0]*P; Vs[-1] = V
    for l in range(P-2, -1, -1): Vs[l] = lam[l]*ell[l] + beta*kl(lam[l]) + (1-lam[l])*Vs[l+1]
    S = np.concatenate([[1.0], np.cumprod(1-lam)])
    return np.array([S[l]*lam[l]*(1-lam[l])*(ell[l]-Vs[l+1]+beta*(a[l]-a0)) for l in range(P-1)])
def a_star(ell, beta, lam0):                         # A6.2 optimal logits fitted to the (noisy) losses
    a0 = math.log(lam0/(1-lam0)); W = ell[-1]; out = []
    for l in range(len(ell)-2, -1, -1):
        out.append(a0 + (W-ell[l])/beta); W = -beta*np.logaddexp(math.log(lam0)-ell[l]/beta, math.log(1-lam0)-W/beta)
    return np.array(out[::-1])
ell, beta, lam0 = np.array([0.5, 0.3]), 0.2, 0.3
noise = [np.array([-0.3, 0.0]), np.array([0.3, 0.0])]          # ell_hat unbiased (equiprobable atoms)
corr = [np.array([0.3, 0.45]), np.array([-0.3, -0.45])]          # fixed policy, correlated across depths: still unbiased
a = np.array([0.2]); assert np.allclose(np.mean([dLda(a, ell+n, beta, lam0) for n in corr], 0), dLda(a, ell, beta, lam0), atol=1e-15)
est = np.mean([dLda(a_star(ell+n, beta, lam0), ell+n, beta, lam0) for n in noise], 0)   # plug-in, same samples
tru = np.mean([dLda(a_star(ell+n, beta, lam0), ell, beta, lam0) for n in noise], 0)     # true gradient at the chosen policy
print("E[plug-in] =", est, " E[true] =", tru); assert abs(est[0]) < 1e-15 and tru[0] > 0.03
```

**What is true instead.** dL/da(a, ℓ̂) is unbiased iff `a` is independent of the noise in `ℓ̂`, i.e. conditionally on `a`
we have E[ℓ̂ | a] = ℓ. Use cross-fitting: fit or choose the gate on sample half 1 and evaluate ℓ̂ on half 2. Equivalently, draw
the loss samples used in the gradient independently of everything that set the logits. The bias is exactly
Σ_l Cov(∂g/∂ℓ_l(a(ℓ̂)), ℓ̂_l). It vanishes at first order only if the coefficients do not depend on the samples.
