# KILL-H6-1: "stacking all branch queries against the prefix KV tiles is bitwise equal to the per-node schedule" (literal / Hydragen form)

Problem H6, THM-H1 Thm 2. Hunter: w2-hunter (coord-4, wave 3). Scratch: `scratch/coord-4/w2-hunter/`.

**False in the literal form.** "Prefix KV tiles" includes the partial tile [jB_k, P) that holds the fork P. Stacking it for all
branches and then processing the branch keys [P, (j+1)B_k) separately is two online-softmax updates instead of one. The same
holds for the Hydragen decomposition (prefix attention and suffix attention merged by LSE). Both differ from the per-node
schedule bitwise. Fork at 40 inside a 64-key block, binary32, sink: **19/50** random rows differ.

**What survives.** The owner rule in `impl/h6_batched_prefix_tree_attention.py`: the block straddling a fork is owned by each
child and processed per branch. Recursively, owner = path node holding min((j+1)B_k − 1, t), which handles two forks in one
block. I fuzzed `fwd_stacked` against H1 `attn_fwd(det=True)` on 250 adversarial trees: forests, zero-length nodes, ends at internal
nodes, nested forks inside one block, B_k ∈ {4, 5, 8, 16}, B_q ∈ {1, 3, 8}, W ∈ {∞, 1, 2, B_k, B_k+1, 7}, s ∈ {−inf, 0.3, 5},
binary32 / binary64 / (1,8,7) inputs. Result: **0 bit mismatches**. `bwd_stacked` vs `bwd_pernode`: 0/80 mismatches.

```python
import numpy as np
rng = np.random.default_rng(0); d, Bk, P, nb = 16, 64, 40, 64     # fork at P = 40 inside key block [0, 64)
def upd(q, K, V, m, l, acc):                         # one online-softmax tile update (row-deterministic)
    S = (K @ q).astype(np.float32); mn = max(m, S.max()); a = np.exp(np.float32(m - mn)); p = np.exp(S - mn)
    l2 = l*a; acc2 = acc*a
    for j in range(len(S)): l2 = l2 + p[j]; acc2 = acc2 + p[j]*V[j]
    return np.float32(mn), np.float32(l2), acc2.astype(np.float32)
bad = 0
for trial in range(50):
    q = rng.standard_normal(d).astype(np.float32); K = rng.standard_normal((nb, d)).astype(np.float32); V = rng.standard_normal((nb, d)).astype(np.float32)
    st = (np.float32(0.0), np.float32(1.0), np.zeros(d, np.float32))        # sink s = 0
    m1, l1, a1 = upd(q, K, V, *st)                                          # per-node: straddling block in ONE update
    s1 = upd(q, K[:P], V[:P], *st); m2, l2, a2 = upd(q, K[P:], V[P:], *s1)  # prefix part stacked, branch part after
    bad += not np.array_equal((a1/l1).view(np.uint32), (a2/l2).view(np.uint32))
print("bit mismatches", bad, "/ 50"); assert bad > 0
```

**What is true instead.** Bitwise equality ⇔ every (row, absolute key block) pair is one update with the same key set. Only blocks
lying entirely inside one node may be stacked over that node's subtree. A block containing a fork must be processed per
owner (the deepest path node holding the block end or the row). An LSE merge of prefix and suffix results is algebraically equal
but not bitwise.
