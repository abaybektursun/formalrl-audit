# KILL-H5-4 — selector bits cannot in general be entropy-coded below log₂ K

**Statement attacked (H5-4).** "The best-of-K selector bits can be entropy-coded to below log₂ K bits per block."

**Counterexamples (exact, on i.i.d. Gaussian blocks, the registry's target distribution).**
1. *K = 2, {none, size-b RHT with any sign vector D}.* For `g ~ N(0, I_b)`, `A = H_b D/√b`: the error is invariant
   under coordinate sign flips, so `(err g, err Ag)` has the law of `(err g, err H g/√b)`. `H/√b` is a symmetric
   orthogonal involution and `Hg/√b ~ g`, so the pair is exchangeable. The selector is a fair coin, i.i.d. across
   blocks: entropy exactly **1 bit = log₂ 2**. Measured P(RHT wins) = 0.4993 ± 0.0008.
2. *K = 4, rotation set {I, H₂⊗I₈, I₂⊗H₈, H₁₆}* (all normalised), a Klein four-group of involutions
   (`(H₂⊗I₈)(I₂⊗H₈) = H₁₆`). For any finite group `𝒢` of orthogonal maps, the law of `(err(Mg))_{M∈𝒢}` on Gaussian input is
   invariant under the (transitive) regular action `M ↦ MC` (because `Cg ~ g`), so each candidate wins with
   probability exactly 1/K (ties have probability 0): **2 bits = log₂ 4**. Measured entropy:
   1.99999 bits.

No lossless code beats the entropy of an i.i.d. source, so these selectors cannot be compressed.

```python
import numpy as np
G = np.array([0, .5, 1, 1.5, 2, 3, 4, 6]); MID = (G[1:] + G[:-1]) / 2
def rn(v): return np.sign(v) * G[np.searchsorted(MID, np.abs(v))]
def err(V, s): return ((V - s[:, None] * rn(V / s[:, None])) ** 2).sum(1)
def fo6(V): am = np.abs(V).max(1); return np.minimum(err(V, am / 6), err(V, am / 4))
def had(n): H = np.array([[1.0]]); [H := np.block([[H, H], [H, -H]]) for _ in range(int(np.log2(n)))]; return H / np.sqrt(n)
H16, H8, H2 = had(16), had(8), had(2)
A = np.kron(H2, np.eye(8)); B = np.kron(np.eye(2), H8)
assert np.allclose(A @ B, H16) and np.allclose(A @ B, B @ A)        # {I, A, B, H16}: Klein four-group of involutions
rng = np.random.default_rng(3); d = rng.choice([-1.0, 1.0], 16); n = 80000
V = rng.standard_normal((n, 16))
# K = 2, selector = {none, size-16 RHT with any signs d}: exchangeable pair on N(0, I) => fair coin
p = (fo6((V * d) @ H16.T) < fo6(V)).mean()
assert abs(p - 0.5) < 4 * np.sqrt(0.25 / n)
# K = 4, selector over the group {I, A, B, H16}: each wins with probability exactly 1/4 => 2 bits, incompressible
E = np.stack([fo6(V @ M.T) for M in (np.eye(16), A, B, H16)], 1)
w = np.bincount(E.argmin(1), minlength=4) / n
Hsel = -(w * np.log2(w)).sum()
assert np.all(np.abs(w - 0.25) < 4 * np.sqrt(0.1875 / n)) and Hsel > 1.9995
print(f"KILL-H5-4 reproduced: P(RHT wins) = {p:.4f}; group-of-4 selector probs {np.round(w, 4)}, entropy {Hsel:.5f} bits")
```

**What is true instead.**
* *Scale-rule choices cost 0 side bits.* When the block scale is stored explicitly (FP32, E4M3, E8M0), the decoder
  needs only the stored scale, not which rule produced it. So {amax/6, amax/4, E8M0} × rotation needs only the
  rotation bits, `log₂(#rotations)`, not `log₂ K`.
* *Rotation bits:* about 1 bit per block on near-Gaussian data, as shown. They are compressible only on structured
  inputs: sparse and smooth blocks almost always pick "none", and spike blocks always do. For example, the joint
  (rotation, scale) selector of {none, RHT} × {/6, /4} on Gaussian data has entropy 1.963 < 2 bits, but every bit
  of that saving comes from the scale part, which costs nothing anyway.
* A per-tensor static mask (one bit per tensor or per channel group) is the cheap alternative when the selection is
  skewed.
