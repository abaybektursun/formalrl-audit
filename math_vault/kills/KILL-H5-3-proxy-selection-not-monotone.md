# KILL-H5-3 — "adding a candidate never increases the selected error" fails as soon as selection uses a proxy

**Statement attacked (H5-3, false variant).** "Adding a candidate never increases the selected per-block error (hence
never the per-tensor expected error)", applied to selectors that rank by a proxy.

**What survives.** With selection by the **true** error of what is stored, `min` over a superset ≤ `min` over the
subset, block by block (and the tensor sum follows). Ties are harmless because only the minimum value matters.
Checked on every distribution of KILL-H5-1: 0 violations.

**Counterexamples (proxy selection).**
1. *Proxy "rotate iff block amax² drops"* (the THM-H2 §0 proxy). Spike-plus-noise blocks `e₀ + 10⁻³·N(0, I)`: the RHT
   always lowers the amax (`≈ 1 → ≈ 1/4`), so the proxy always picks it, and the tensor MSE rises by **4.6×**
   relative to {none} alone. In the noiseless limit `(1, ε, 0, …)` the ratio is exactly 2 (KILL-H5-1, item 1).
2. *Proxy "error at the unrounded scale", scale stored in E4M3 afterwards* (four-over-six as deployed with FP8 scales).
   On Gaussian blocks **5.9%** of blocks end up worse than amax/6 alone, the worst by **2.45×**. In this case the
   tensor expectation still drops (0.853×), so per-block monotonicity fails while the per-tensor expectation is
   preserved. Case 1 breaks both.

```python
import numpy as np
G = np.array([0, .5, 1, 1.5, 2, 3, 4, 6]); MID = (G[1:] + G[:-1]) / 2
def rn(v): return np.sign(v) * G[np.searchsorted(MID, np.abs(v))]
def err(V, s): return ((V - s[:, None] * rn(V / s[:, None])) ** 2).sum(1)
H = np.array([[1.0]])
for _ in range(4): H = np.block([[H, H], [H, -H]])
H /= 4.0
# (a) proxy = "rotate iff block amax^2 drops" (THM-H2 sec. 0 item 2). Spike-plus-noise blocks.
rng = np.random.default_rng(2); d = rng.choice([-1.0, 1.0], 16)
X = 1e-3 * rng.standard_normal((20000, 16)); X[:, 0] += 1.0
R = (X * d) @ H.T
eN, eR = err(X, np.abs(X).max(1) / 6), err(R, np.abs(R).max(1) / 6)
pick_R = np.abs(R).max(1) ** 2 < np.abs(X).max(1) ** 2           # proxy picks the rotation on every block
assert pick_R.all()
sel = np.where(pick_R, eR, eN)
assert sel.sum() > 1.5 * eN.sum()                                 # adding the candidate raises the tensor MSE ~2x
assert np.minimum(eN, eR).sum() <= eN.sum()                       # true-error selection: never worse
# (b) proxy = error with the UNROUNDED scale, then the scale is stored in E4M3 (four-over-six as deployed)
def rn_e4m3(x): e = np.maximum(np.floor(np.log2(x)), -6); u = 2.0 ** (e - 3); return np.minimum(np.round(x / u) * u, 448.0)
V = rng.standard_normal((100000, 16)); am = np.abs(V).max(1)
pick4 = err(V, am / 4) < err(V, am / 6)
e6, e4 = err(V, rn_e4m3(am / 6)), err(V, rn_e4m3(am / 4))
sel = np.where(pick4, e4, e6)
frac = (sel > e6).mean(); worst = (sel / e6).max()
assert frac > 0.04 and worst > 1.5                                # ~6 % of blocks worse than amax/6 alone, up to ~2x
assert sel.sum() < e6.sum()                                       # ... but here the tensor expectation still drops
print(f"KILL-H5-3 reproduced: E4M3 tensor ratio x{sel.sum()/e6.sum():.3f}; amax-proxy spike tensor MSE ratio "
      f"{np.where(pick_R, eR, eN).sum()/eN.sum():.2f}; E4M3 post-rounding: {100*frac:.1f} % blocks worse, worst x{worst:.2f}")
```

**What is true instead.** The never-worse guarantee holds only if the selector evaluates the exact error of the
encoding that is actually emitted, including the rounded stored scale (E4M3 / E8M0) and the same tie rule. Any
cheaper proxy needs its own regret bound, and the amax proxy has none: its regret is ≥ 2× on the simple block
`(1, ε, 0, …)` and ≥ 4.9× in THM-H2. Implementation rule: compute the candidate errors after scale rounding,
then take the argmin.
