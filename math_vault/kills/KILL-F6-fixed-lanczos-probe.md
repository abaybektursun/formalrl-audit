# KILL-F6 (fixed Lanczos probe): certify_postnorm certifies an unstable fixed point with its default probe

*Status:* written by `cx5` (coord-3 wave 5), 2026-12-03, and sent to `f6-theorist` and `builder2` with the fix. *Reproduction:* the script
below exits 0 in under 1 s through `impl/f6_extrapolation_certificate.py`. Source copy:
`scratch/coord-3/wave5/cx/kill_scripts/kill_f6_fixed_probe.py`.

## False statement
`impl/f6_extrapolation_certificate.py` docstring, (1) and (3). Tier "lanczos" (used by tier "auto" for d > D_EXACT = 4096):
"kappa <= m = sqrt(F xi) with prob >= 1 - delta over the probe only ... certified => unique u* in C_{r-}(ubar),
dist(Phi^k ubar, u*) <= q^k r_-, ||M^k|| <= q^k, rho(M) <= q at u*". The default is `seed = 0`
(`certify_postnorm(..., tier="auto", seed=0)`, `m_lanczos(..., seed=0)`).

PART_F6 Prop 2 itself is correct: "P(kappa^2 > F xi) <= delta over the probe only (independent of the data)". The broken part
is the drop-in. With a fixed seed, the probe is a deterministic function of d and is not independent of the block.

## Counterexample (default arguments, d = 4100)
- Block: r = 1, W1 = v1^T, b1 = 0, W2 = 3 v1, b2 = ubar. This plants a fixed point with radial gain c = 1, so
  M = DPhi(ubar)|_T = 0.5 P_T + 1.5 v1 v1^T and ||M|| = rho(M) = 2: an **unstable** fixed point.
- v1 is chosen orthogonal to ubar and to the projected default probe P_ubar(default_rng(0).standard_normal(d)).
- `certify_postnorm` returns **certified = True**, m = 0.546, q = rho_M_bound = 0.546, h = 1e-10, r_- = 2.9e-10.
- Ground truth: Phi(ubar) = ubar to 1e-15 and DPhi(ubar) v1 = 2 v1 exactly. Starting at distance r_-/2 along v1, the
  distance to ubar is 0.5, 1, 2, 4, ..., 1024 x r_-: the orbit leaves the certified cap after two steps.
- With seed = 1, m_low = 2.0 and the certificate is refused.

## Mechanism
On v1-perp ∩ T_ubar, K v = v/2, so K^T K x = x/4 exactly for any x in that subspace. Lanczos from the fixed probe breaks
down after one step with xi = 1/4. The Chebyshev / KW factor sqrt(F) ≈ 1.09 only covers a top eigenvector that the probe
touches with weight c^2 >= eps. A probe chosen independently of the block gives c^2 > 0 almost surely; a fixed probe
gives c^2 = 0 for every block in a codimension-1 set.

Realistic routes:
- Goodhart: the certificate's m (or F1-A.3's power-iteration surrogate with the same fixed probe) is used as a training-time
  penalty, and gradient descent rotates the expanding direction out of the probe's Krylov space.
- Adversarially chosen checkpoints.

## Fix
- Default `seed=None` (fresh OS entropy, never stored with the model).
- State in the docstring that the probe must be independent of the weights, and that delta is conditional on that.
- For training-time use, draw a fresh probe at every step. Or use the deterministic exact tier, which is affordable up to
  d = 4096 by PART_F6's cost table.

## What survives
- PART_F6 Prop 2 as stated, with an independent probe.
- The deterministic tier `kappa_bound`: never below the exact kappa on 400 adversarial blocks (kappa(W) up to 1e10,
  saturated tanh, r in {1, d, 2d}) against a 50-digit SVD oracle, with min m/kappa = 1 + 1.8e-15. The negative-m defect for
  rel_y >= 1 is reported separately and is not reachable through `certify_postnorm`.
- The Lipschitz constant (Thm 1): an adversarial Nelder-Mead search over d <= 4 blocks reaches at most 0.866 of the bound.
- The A5.3 assembly and the rounding of s.

## Reproduction
```python
"""KILL-F6 (fixed Lanczos probe): impl/f6 certify_postnorm with DEFAULT arguments (tier "auto" -> Lanczos for d > 4096,
seed = 0) certifies an UNSTABLE fixed point.  The Lanczos tier's guarantee 'kappa <= m with prob >= 1 - delta over the
probe' needs a probe independent of the block; seed = 0 makes the probe a deterministic function of d, so a block whose
expanding tangent direction v1 is orthogonal to that probe is never seen by the Krylov space (K^T K x = x/4 exactly:
breakdown after one step, xi = 1/4, m = 0.5 sqrt(F) ~ 0.55) while kappa(ubar) = 2 and DPhi(ubar) has eigenvalue 2.
Block (r = 1, planted fixed point, c = 1): W1 = alpha v1^T, b1 = 0, W2 = beta v1, b2 = ubar, alpha beta = 3, v1 ⟂ ubar,
v1 ⟂ P_ubar(probe).  Then Phi(ubar) = ubar and M = DPhi(ubar)|_T = 0.5 P_T + 1.5 v1 v1^T (||M|| = rho(M) = 2)."""
import math, os, sys
import numpy as np
_d = os.path.dirname(os.path.abspath(__file__))
while not os.path.isdir(os.path.join(_d, "impl")) and os.path.dirname(_d) != _d:
    _d = os.path.dirname(_d)
sys.path.insert(0, os.path.join(_d, "impl"))
import f6_extrapolation_certificate as F6  # noqa: E402

d = F6.D_EXACT + 4                                         # 4100: tier "auto" uses Lanczos
rng = np.random.default_rng(12345)
ub = rng.standard_normal(d); ub *= math.sqrt(d) / np.linalg.norm(ub)
x = np.random.default_rng(0).standard_normal(d)            # the impl's default probe (seed = 0) ...
x -= ub * (ub @ x) / (ub @ ub)                             # ... projected on T_ubar, exactly as m_lanczos does
v1 = rng.standard_normal(d)
for b in (ub / np.linalg.norm(ub), x / np.linalg.norm(x)):  # v1 ⟂ ubar and v1 ⟂ probe (two Gram-Schmidt passes)
    v1 -= b * (b @ v1)
for b in (ub / np.linalg.norm(ub), x / np.linalg.norm(x)):
    v1 -= b * (b @ v1)
v1 /= np.linalg.norm(v1)
alpha, beta = 1.0, 3.0
W1, b1, W2, b2 = alpha * v1[None, :], np.zeros(1), beta * v1[:, None], ub.copy()

phi = lambda u: F6.postnorm_step(W1, W2, u, b1, b2)
print("fixed point residual |Phi(ubar) - ubar| =", np.linalg.norm(phi(ub) - ub))
# exact tangent map at ubar on span(v1): DPhi(ubar) v1 = c0 P_y (v1 + W2 D W1 v1) = (1/2)(1 + 3) v1 = 2 v1
K, Kt = F6.tangent_ops(W1, W2, ub, b1, b2)
kv = K(v1)
print("DPhi(ubar) v1 = %.6f v1  (kappa(ubar) >= 2, eigenvalue 2: unstable)" % (kv @ v1))
import inspect
default_seed = inspect.signature(F6.certify_postnorm).parameters["seed"].default
print("certify_postnorm default seed:", default_seed, "(the attack targets the known probe seed = 0)")
cert = F6.certify_postnorm(W1, W2, ub, b1, b2, seed=0)     # = the DEFAULT arguments while default seed == 0
print({k: cert[k] for k in ("m", "m_low", "s", "L", "h", "q", "r_minus", "delta_total", "certified", "rho_M_bound")})
assert abs(kv @ v1 - 2.0) < 1e-12
assert cert["certified"] and cert["m"] < 1 and cert["rho_M_bound"] < 1          # false certificate: claims rho(M) <= q < 1
# the claimed contraction on C_{r_-} fails: a point at distance r_-/2 along v1 is pushed OUT of the cap
r = cert["r_minus"]
u0 = ub * math.cos(r / 2 / math.sqrt(d)) + math.sqrt(d) * v1 * math.sin(r / 2 / math.sqrt(d))
dist = lambda a, b: 2 * math.sqrt(d) * math.atan2(np.linalg.norm(a / np.linalg.norm(a) - b / np.linalg.norm(b)),
                                                  np.linalg.norm(a / np.linalg.norm(a) + b / np.linalg.norm(b)))
u, ds = u0, []
for k in range(12):
    ds.append(dist(u, ub)); u = phi(u)
print("dist(Phi^k(u0), ubar)/r_-:", [round(v / r, 3) for v in ds])
assert ds[1] > 1.9 * ds[0] and ds[2] > r                   # expands by ~2 per step and leaves C_{r_-}
# a fresh probe (any other seed) sees the expanding direction and refuses
c2 = F6.certify_postnorm(W1, W2, ub, b1, b2, seed=1)
print("seed = 1:", {k: c2[k] for k in ("m", "m_low", "certified")})
assert not c2["certified"] and c2["m_low"] > 1.9
print("KILL-F6 fixed Lanczos probe: reproduced")
```
