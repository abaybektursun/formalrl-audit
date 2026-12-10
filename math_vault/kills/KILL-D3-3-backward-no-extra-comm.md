# KILL-D3-3: "the backward pass of every one-round loss needs no extra communication"

Track D3. Hunter: h-hunter. Scratch: `scratch/coord-4/h-hunter/d3_34.py`.

**False statement.** If a loss L(z), with z split into shards, has a one-round forward protocol (each shard sends a
summary, a fixed combine produces L, and every shard receives the combined state), then every shard can compute its
block of dL/dz from its own data and the received state, with no further communication.

**Counterexample 1 (smooth, even polynomial).** L(z) = prod_i z_i, a likelihood-product or geometric-mean loss. The
forward is one all-reduce of shard products (1 scalar). Take shard A = (0, 2) and compare shard B = (3, 5) with
B' = (1, 7). Shard A's local data and the received L = 0 are identical in both cases, but dL/dz_A1 = 2*15 = 30 versus
2*7 = **14**. No function of what shard A holds can return both, so the backward needs at least one more scalar
(prod_{q != A} z_q, or a zero count). The chain-rule argument behind the claim breaks because the product combine is not
cancellative: d(prod)/d(phi_A) = prod_{q != A} phi_q cannot be recovered from (prod, phi_A) when phi_A = 0.

**Counterexample 2 (non-smooth, max with first-index subgradient).** L = max_i z_i, forward = all-reduce max. Fix shard
B = (5, 2). With A = (5, 1), B's correct gradient is (0, 0) because index 0 wins the tie. With A = (4, 1) it is (1, 0).
B receives max = 5 in both cases and cannot tell them apart.

```python
import numpy as np
A = np.array([0.0, 2.0]); grads = []
for B in (np.array([3.0, 5.0]), np.array([1.0, 7.0])):
    z = np.r_[A, B]; L = np.prod(A) * np.prod(B)
    assert L == 0.0                                                # same all-reduced message
    grads.append(np.prod(np.delete(z, 0)))                         # dL/dz_0 (owned by shard A)
print("dL/dz_A0:", grads); assert grads[0] != grads[1]
Bs = np.array([5.0, 2.0]); gB = []
for As in (np.array([5.0, 1.0]), np.array([4.0, 1.0])):
    z = np.r_[As, Bs]; assert max(As.max(), Bs.max()) == 5.0          # same all-reduced message
    g = np.zeros(4); g[np.argmax(z)] = 1.0; gB.append(g[2:])
print("grad on B:", gB); assert not np.array_equal(gB[0], gB[1])
```

**What is true instead.** The claim holds under three conditions together. (a) The one-round forward is an all-reduce
or all-gather, not a reduce to a root; a root-only reduce costs one broadcast of grad_phi F (k scalars). (b) The
summaries phi_p are C^1. (c) The combine is a *group* operation, or more generally for each p the partial derivative
d(phi_1 + ... + phi_P)/d phi_p is a function of (total, phi_p). Sums satisfy this, and so does the guarded
(max, sum-exp) monoid away from ties, since LSE is shift-invariant. Then grad_{z_p} L = D phi_p^T grad F(total) is local.
Otherwise, lift the state to a cancellative one in the same round: (sign, zero-count, sum log|z|) for products, or
(max, first-argmax index) for max. The backward is then local again, at the cost of 1 or 2 extra forward scalars.
