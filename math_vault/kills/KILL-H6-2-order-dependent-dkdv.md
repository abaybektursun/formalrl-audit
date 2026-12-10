# KILL-H6-2: "accumulating prefix dK/dV across branches in any order is bitwise reproducible"

Problem H6. Hunter: w2-hunter (coord-4, wave 3). Scratch: `scratch/coord-4/w2-hunter/`.

**False statement.** Floating-point addition is not associative. Summing 4 branches' binary32 dK contributions to one 64×128
prefix tile in each of the 24 orders gives **12 distinct bit patterns**. So any atomic-add or split-KV backward whose branch order
depends on scheduling is not run-to-run reproducible. The fixed-order `bwd_stacked` (preorder rank, then position) is bitwise equal to
`bwd_pernode` (0/80 fuzz mismatches). It differs from the H1 GEMM backward `attn_bwd` in 80/80 cases (same algebra, different order), so
it is not bitwise equal to the flattened gradient either.

```python
import itertools, numpy as np
rng = np.random.default_rng(1)
contrib = [rng.standard_normal((64, 128)).astype(np.float32) * s for s in (1.0, 1e-3, 30.0, 0.5)]  # 4 branches' dK of prefix
outs = set()
for perm in itertools.permutations(range(4)):
    acc = np.zeros((64, 128), np.float32)
    for b in perm: acc += contrib[b]
    outs.add(acc.tobytes())
print("distinct bit patterns over 24 orders:", len(outs)); assert len(outs) > 1
```

**What is true instead.** Reproducibility needs a *fixed* order, e.g. preorder of query nodes and then position, with one CTA owning each dK/dV
tile (KV-stationary), as in h6's `bwd_stacked`. Order independence needs exact accumulation, e.g. int64 fixed-point with a per-tile power-of-two
scale, or error-free expansions such as the `exact_wsum` of THM-H1 Thm 4, at roughly 2× accumulator traffic. Bitwise equality with the
flattened gradient additionally needs the flattened model to use that same order.
