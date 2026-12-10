# KILL-H5-1 — best-of-4 at b = 16 does not give ≥ 20% lower MSE than four-over-six on every input distribution

**Statement attacked (H5-1).** "Best-of-K with K = 4 at b = 16 gives ≥ 20% lower MSE than four-over-six on every input
distribution" (K = 4 = {no rotation, size-16 RHT} × {amax/6, amax/4}, true-error selection per block).

**Counterexamples.**
1. *Deterministic, 0% gain for every subset of the H5 family.* Block `v = (1, 2⁻⁶, 0, …, 0)` (any signs, positions, or
   scale). Unrotated: `2⁻⁶/s ≤ 6·2⁻⁶ < 0.25` rounds to 0 under amax/6, amax/4 and the rounded-up E8M0 scale, so the
   error is `ε²` with `ε = 2⁻⁶`. Rotated by `H D/4` for any `D`: 8 entries of magnitude `(1+ε)/4` and 8 of magnitude
   `(1−ε)/4`. Both scales put the smaller ones on the same code as the larger ones (`6(1−ε)/(1+ε) > 5`,
   `4(1−ε)/(1+ε) > 3.5`), so the error is `8(ε/2)² = 2ε²`. The best of all 6 candidates is therefore exactly the
   four-over-six error. The point mass on `v` (or "one dominant entry per block plus tiny noise") is a distribution
   with **0%** gain.
2. *The registry's own target, i.i.d. Gaussian:* best-of-4 / four-over-six = **0.826 ± 0.0003** (400,000 blocks), a
   17.4% reduction. Laplace gives 17.4% and t3 15.4%. Cauchy gives 3.7%, and 5% even for best-of-9
   ({none, RHT₁, RHT₂} × {/6, /4, E8M0}).

```python
import numpy as np
G = np.array([0, .5, 1, 1.5, 2, 3, 4, 6]); MID = (G[1:] + G[:-1]) / 2
def rn(v): return np.sign(v) * G[np.searchsorted(MID, np.abs(v))]       # E2M1 RN, saturating; ties do not change |err|
def err(V, s): return ((V - s[:, None] * rn(V / s[:, None])) ** 2).sum(1)
H = np.array([[1.0]]);
for _ in range(4): H = np.block([[H, H], [H, -H]])
H /= 4.0                                                                    # orthonormal H_16
def cands(V, d):                                                            # {none, size-16 RHT} x {amax/6, amax/4}
    out = []
    for W in (V, (V * d) @ H.T):
        am = np.abs(W).max(1); out += [err(W, am / 6), err(W, am / 4)]
        e8 = 2.0 ** np.ceil(np.log2(am / 6)); out.append(err(W, e8))         # rounded-up E8M0 (used for best-of-6)
    return out
rng = np.random.default_rng(0); d = rng.choice([-1.0, 1.0], 16)
# (a) deterministic block, exactly 0 % gain for every subset of {none, RHT(any signs)} x {/6, /4, E8M0}
eps = 2.0 ** -6
v = np.zeros((1, 16)); v[0, 0], v[0, 1] = 1.0, eps
c = cands(v, d); fo6 = min(c[0], c[1]); best = min(c)
assert c[0] == eps ** 2 and c[1] == eps ** 2 and c[2] == eps ** 2               # unrotated: tiny entry -> 0, error eps^2
assert abs(c[3] - 2 * eps ** 2) < 1e-15 and abs(c[4] - 2 * eps ** 2) < 1e-15    # rotated: 8 entries off by eps/2
assert best == fo6 > 0                                                          # best-of-6 = four-over-six: 0 % gain
# (b) i.i.d. Gaussian blocks (the registry's own target distribution): 17.4 % < 20 %
V = rng.standard_normal((60000, 16)); c = cands(V, d)
fo6 = np.minimum(c[0], c[1]); best4 = np.minimum.reduce([c[0], c[1], c[3], c[4]])
r = best4.sum() / fo6.sum()
assert 0.82 < r < 0.835, r                                                      # 1 - r = 0.174 +- 0.001
# (c) Cauchy blocks: even best-of-6 gains only ~5 %
V = rng.standard_cauchy((60000, 16)); c = cands(V, d)
r6 = np.minimum.reduce(c).sum() / np.minimum(c[0], c[1]).sum()
assert r6 > 0.9, r6
print(f"KILL-H5-1 reproduced: spike block gain 0 %, Gaussian best-of-4 gain {100*(1-r):.1f} %, Cauchy best-of-6 gain {100*(1-r6):.1f} %")
```

**What is true instead.** Best-of-K ⊇ four-over-six is never worse per block (true-error selection). The gain is
distribution-dependent: on Gaussian data ≈17.4% at K = 4 and ≈26% at K = 9 (`log₂9 = 3.17` bits/block = 0.198
bits/element, inside the registry's 0.25-bit budget). It is near 0 on spike-dominated and Cauchy-like blocks, and
large on sparse (≈51%) and smooth (≈56%) inputs. The 20% target is reachable on Gaussian data only with K ≥ 5–9,
and no K reaches it on every distribution.
