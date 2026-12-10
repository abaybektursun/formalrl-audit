# KILL-H10-2 — keying by (seed, row, depth, column) does not by itself give independent noise

**Claim (H10-2).** "Keying by `(seed, row id, depth, column)` gives independent noise across all elements."

**Verdict: refuted** for weak mixers and for overlapping key packings. Independence is a property of the mixer and
the packing, not of the key tuple.

**Counterexample.** Pack the key as `seed<<56 | row<<32 | depth<<16 | col` and take the 16 SR noise bits from the
low bits of a single splitmix round, `((x ^ x>>30) * 0xBF58476D1CE4E5B9) & 0xFFFF`. The low 16 bits of a product
depend only on the low 16 bits of `x ^ x>>30`, which are `col ^ (row<<2)` and contain no depth bits. Hence:
* the noise is **identical at every depth** for a given `(row, col)`: P(equal) = 1.0000, correlation 1.0000;
* rows `r` and `r ^ 2^14` get identical noise. That pairs every row with another one at N = 32768;
* `x ^ (x >> 31)` alone gives identical noise across depth and correlation 1.0000 between adjacent columns.

Consequence for THM-H3's `(1,8,7)` `Z̃` tape: the per-step SR errors become coherent across depth instead of
independent. With the same rows, ell and seed, the per-token gate-logit RMS error is **2.27× (P = 16) and 3.30×
(P = 48)** that of the same key under the full splitmix64 finalizer, which breaks THM-H3 Thm 4's `√P`-type SR RMS
bound.

A packing overlap is a second failure mode: with a 16-bit column field and `col ≥ 2^16` (state widths
`M ∈ {131072, …}`), `(depth, col + 2^16)` and `(depth + 1, col)` produce the same key for every even depth, so the
noise is identical even under a perfect mixer.

```python
import sys
import numpy as np
sys.path.insert(0, "verify")
import h3_precision_checks as h
np.seterr(over="ignore")
U = np.uint64
def key(seed, row, depth, col):
    return (U(seed) << U(56)) | (np.asarray(row).astype(U) << U(32)) | (np.asarray(depth).astype(U) << U(16)) | np.asarray(col).astype(U)
def smx(x):
    x = x + U(0x9E3779B97F4A7C15)
    x = (x ^ (x >> U(30))) * U(0xBF58476D1CE4E5B9)
    x = (x ^ (x >> U(27))) * U(0x94D049BB133111EB)
    return x ^ (x >> U(31))
MIX = {"full": lambda x: smx(x) >> U(48), "one_round": lambda x: ((x ^ (x >> U(30))) * U(0xBF58476D1CE4E5B9)) & U(0xFFFF)}
rng = np.random.default_rng(0)
row, col, dep = rng.integers(0, 32768, 100000), rng.integers(0, 4096, 100000), rng.integers(0, 47, 100000)
w = MIX["one_round"]
assert np.all(w(key(1, row, dep, col)) == w(key(1, row, dep + 1, col)))          # same noise at every depth
assert np.all(w(key(1, row, dep, col)) == w(key(1, row ^ 16384, dep, col)))      # rows r, r^2^14 collide
f = MIX["full"]
assert np.mean(f(key(1, row, dep, col)) == f(key(1, row, dep + 1, col))) < 1e-3
c = rng.integers(0, 65536, 100000); ev = 2 * (dep // 2)                           # packing overlap, M > 2^16
assert np.all(f(key(1, row, ev, c + 65536)) == f(key(1, row, ev + 1, c)))
class Keyed:                                         # SR noise source for h3_precision_checks.run, depth = call count
    def __init__(self, n, mix): self.rid, self.mix, self.d = np.arange(n).astype(U), MIX[mix], 0
    def integers(self, lo, hi, size=None, dtype=None):
        k = key(1, self.rid, self.d, 0); self.d += 1
        return self.mix(k).astype(np.uint32).reshape(size)
P, N = 48, 4096
ell = (rng.random((N, P)) * 3).astype(np.float32); beta = np.full(N, 1.0, np.float32); lam0 = np.full(N, 0.05)
ref = h.reference(ell, beta, lam0)
rms = {m: np.sqrt(np.mean((h.run(ell, beta, lam0, "Z", "sr", Keyed(N, m))["a"].astype(np.float64) - ref["a"]) ** 2))
       for m in MIX}
print(rms)
assert rms["one_round"] > 2.5 * rms["full"]
```

**What is true instead.** Independence across all elements requires two things.
1. *Injective key packing.* Assert the field widths: `col < 2^cw`, `depth < 2^dw`, `row < 2^rw`, with
   `cw + dw + rw + seed bits ≤ 64`. For `M > 2^16` use a 128-bit counter (Philox-4x32 takes a 128-bit counter and a
   64-bit key).
2. *A full-avalanche mixer.* Use the full splitmix64 finalizer (3 rounds) and take the **high** 16 bits, or
   Philox-4x32-10. Then the measured correlations are |ρ| < 3e-3 and the noise is equal with probability ≈ 2^-16,
   i.e. statistically independent at test resolution.

"Independent" then means computationally indistinguishable, not provably independent. The unbiasedness claim only
needs the marginal of each element to be uniform on 2^16 values.
