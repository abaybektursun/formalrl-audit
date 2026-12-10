# KILL-H10-3 — keyed SR is not bitwise invariant under resharding in general

**Claim (H10-3).** "Keyed SR is bitwise invariant under resharding."

**Verdict: refuted as stated; true under two explicit preconditions.** Keyed SR is a deterministic function of the
pair `(fp32 input bits, key)`. It is invariant under exactly those reshardings that preserve **both**.

**Counterexample 1: the fp32 input changes with tensor parallelism, global keys correct.** Take a row-parallel
TP = 2 GEMM, `x = A[:, :K/2] @ B[:K/2] + A[:, K/2:] @ B[K/2:]`, against TP = 1, `x = A @ B`, with N = 1024,
K = H = 2048 and binary32. 91% of the fp32 inputs differ in their low bits, and SR with identical global keys then
gives **913 of 2,097,152 outputs that differ**. That is about `Σ|Δbits|/2^16`, the probability that a perturbation
crosses an SR threshold. RN has the same issue, so keyed SR does not *fix* reduction-order non-invariance; it only
removes the noise-position source.

**Counterexample 2: local ids.** Sharding columns 4 ways with **local** column ids (or rows with local row ids)
changes 25.0% of outputs (= 3/4 × 1/3). Shards also share noise: local id `j` on shard `s` draws the same noise as on
shard 0. With THM-H3's 8,192 near-identical tokens (the setup of `scratch/coord-4/h3-precision/tables.py`), local row
ids over 8 shards raise the batch-mean gate-logit bias from 8.6e-5 (global ids) to **2.2e-4** (about √8×). A single
shared id gives **1.4e-2**, which is worse than RN's 3.9e-3. These are the snippet's values; the scratch run
`h10_4.py`, with another key layout, gives 9.7e-5, 2.5e-4 and 1.06e-2, and 5.1e-4 for position-in-sequence ids
repeated 64×.

```python
import sys
import numpy as np
sys.path.insert(0, "verify")
import h3_precision_checks as h
np.seterr(over="ignore")
U = np.uint64
def smx(x):
    x = x + U(0x9E3779B97F4A7C15)
    x = (x ^ (x >> U(30))) * U(0xBF58476D1CE4E5B9)
    x = (x ^ (x >> U(27))) * U(0x94D049BB133111EB)
    return x ^ (x >> U(31))
def ksr(x, rows, cols, seed=3, depth=5):          # counter-based keyed SR, full splitmix64, high 16 bits
    k = (U(seed) << U(56)) | (rows.astype(U)[:, None] << U(32)) | (U(depth) << U(24)) | cols.astype(U)[None, :]
    b = np.ascontiguousarray(x, np.float32).view(np.uint32)
    return (b + (smx(k) >> U(48)).astype(np.uint32)) & np.uint32(0xFFFF0000)
rng = np.random.default_rng(0)
N, H, K = 1024, 2048, 2048
A = rng.standard_normal((N, K)).astype(np.float32); B = rng.standard_normal((K, H)).astype(np.float32)
rows, cols = np.arange(N), np.arange(H)
x1 = A @ B
x2 = A[:, :K // 2] @ B[:K // 2] + A[:, K // 2:] @ B[K // 2:]
y1 = ksr(x1, rows, cols)
ndiff = int((ksr(x2, rows, cols) != y1).sum())
cs = [slice(s * H // 4, (s + 1) * H // 4) for s in range(4)]
y_glob = np.concatenate([ksr(x1[:, c], rows, cols[c]) for c in cs], 1)
y_loc = np.concatenate([ksr(x1[:, c], rows, np.arange(H // 4)) for c in cs], 1)
print(ndiff, np.mean(y_loc != y1))
assert ndiff > 100                                   # TP=2 reduction order -> SR outputs differ
assert np.array_equal(y_glob, y1)                    # column resharding with global ids: invariant
assert 0.2 < np.mean(y_loc != y1) < 0.3              # local column ids: ~25% differ
class Keyed:                                         # noise for h3_precision_checks.run keyed by (row id, depth)
    def __init__(self, rid): self.rid, self.d = np.asarray(rid).astype(U), 0
    def integers(self, lo, hi, size=None, dtype=None):
        k = (U(7) << U(56)) | (self.rid << U(16)) | U(self.d); self.d += 1
        return (smx(smx(k)) >> U(48)).astype(np.uint32).reshape(size)
P, T = 16, 8192
base = rng.random(P)
ell = (base[None, :] * 10 + 1e-6 * rng.random((T, P))).astype(np.float32)
beta, lam0 = np.full(T, 1.0, np.float32), np.full(T, 0.3)
ref = h.reference(ell, beta, lam0)
bias = lambda r: np.abs((h.run(ell, beta, lam0, "Z", "sr", r)["a"].astype(np.float64) - ref["a"]).mean(0)).max()
b_glob, b_loc, b_same = bias(Keyed(np.arange(T))), bias(Keyed(np.arange(T) % (T // 8))), bias(Keyed(np.zeros(T)))
print(b_glob, b_loc, b_same)
assert b_glob < 2e-4 and b_loc > 2 * b_glob and b_same > 5e-3
```

**What is true instead.** Keyed SR output is bitwise invariant under compaction, permutation, batch size and
resharding **iff**:
* (a) every key uses **global** row ids and **global** column offsets, plus a seed and depth that do not depend on
  the shard;
* (b) the fp32 pre-rounding value is itself bitwise invariant: a fixed reduction order and split, the THM-H9 RD
  condition. A TP all-reduce or a split-K whose split depends on the shard count violates (b).

Under (a) and (b) the THM-H3 batch-mean bias floor is kept: 8.6e-5–9.7e-5 measured, against 9.5e-5 for position-keyed SR.
So H10-4 survives, but only with globally unique row ids.
