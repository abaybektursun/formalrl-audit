# KILL-D3-1: "the (max, sum-exp) monoid is exact for any shard split, including empty shards and -inf logits"

Track D3. Hunter: h-hunter. Scratch: `scratch/coord-4/h-hunter/d3_attack.py`.

**False statement.** With local state (m, s) = (max z, sum exp(z - m)), combine
(m1,s1) + (m2,s2) = (M, s1 e^{m1-M} + s2 e^{m2-M}) with M = max(m1, m2), and LSE = m + log s, the result equals
log sum exp(z) for every shard split, including empty shards (identity (-inf, 0)) and shards whose logits are all -inf.

**Counterexamples** (IEEE binary64, NumPy):
| input | result | true |
|---|---|---|
| identity + identity, i.e. two empty shards | (-inf, **NaN**) | (-inf, 0) |
| local state of an all-masked shard [-inf, -inf] | s = exp(-inf - (-inf)) = **NaN** | s = 0 |
| shards [0, 1] and [-inf, -inf] | LSE = **NaN** | 1.31326 |
| fully masked row, 2 shards | **NaN** | -inf |
| shards [+inf, 0] and [1] | **NaN** | +inf |

One all-masked shard (causal or vocabulary masking, or padding a vocabulary of 50257 up to P*ceil) poisons the whole row,
because NaN propagates through the combine. The float32 result was bitwise split-independent for P in {1,2,3,4,7,8} on
one random row. That is an observation, not a guarantee: the reassociation of s is not exact in floating point.

```python
import numpy as np
np.seterr(all="ignore")
def local(z):
    m = np.max(z) if z.size else -np.inf
    return m, np.sum(np.exp(z - m))
def comb(a, b):
    M = max(a[0], b[0]); return M, a[1] * np.exp(a[0] - M) + b[1] * np.exp(b[0] - M)
lse = lambda st: st[0] + np.log(st[1])
assert np.isnan(comb((-np.inf, 0.0), (-np.inf, 0.0))[1])                                 # identity is not an identity
assert np.isnan(local(np.array([-np.inf, -np.inf]))[1])                                 # masked shard
assert np.isnan(lse(comb(local(np.array([0., 1.])), local(np.array([-np.inf, -np.inf])))))   # poisons a valid row
assert np.isnan(lse(comb(local(np.array([np.inf, 0.])), local(np.array([1.0])))))        # +inf logit
# the guarded combine is exact on the same inputs
def glocal(z):
    m = np.max(z) if z.size else -np.inf
    return (m, 0.0) if m == -np.inf else (m, float(np.sum(np.exp(z - m)))) if np.isfinite(m) else (m, 1.0)
def gcomb(a, b):
    M = max(a[0], b[0])
    if M == -np.inf: return (M, 0.0)
    if M == np.inf: return (M, 1.0)
    return M, (0.0 if a[1] == 0 else a[1] * np.exp(a[0] - M)) + (0.0 if b[1] == 0 else b[1] * np.exp(b[0] - M))
assert abs(lse(gcomb(glocal(np.array([0., 1.])), glocal(np.array([-np.inf, -np.inf])))) - np.log(1 + np.e)) < 1e-15
assert lse(gcomb(glocal(np.array([-np.inf])), glocal(np.array([-np.inf])))) == -np.inf
print("D3-1 counterexamples reproduced; guarded combine exact")
```

**What is true instead.** The monoid is exact over the extended reals once two guards are added. (i) Represent the
identity and all-masked shards as (-inf, 0), and evaluate s_i e^{m_i - M} as 0 whenever s_i = 0, before forming m_i - M.
(ii) Treat M = +inf as an absorbing state (+inf, 1). With these guards the combine is associative and commutative and
has a true identity, so LSE is split-invariant in exact arithmetic. In floating point the result depends on the split
by at most about (log2 P + n_local)*u relative in s, i.e. an absolute O(u log P) in LSE. Bitwise reproducibility needs a
fixed reduction tree. The softmax backward exp(z - LSE) inherits the NaN unless an LSE of -inf maps to p = 0.
