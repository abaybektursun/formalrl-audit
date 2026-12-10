# KILL-H9-3 — an unstable (any-order) compaction does not give identical outputs after scatter

**False statement (H9-3).** "An unstable compaction (any order) still gives identical final outputs after scatter."

**Counterexample.** Same survivors, two orders: the stable order (exclusive scan) and an arbitrary permutation of it
(what an atomic-counter compaction or hole filling produces; the order also varies run to run). After scattering
back to original row ids:
1. **Stochastic rounding** of the `(1,8,7)` state (THM-H3 default, `sr_1_8_7(x, rng)`): each row gets the noise of
   its compacted *position*, so 33% of the surviving entries differ between the two orders, and between two runs
   with different atomic orders.
2. **Per-tile scale along M** (`BLOCK_M = 16` rows share one amax scale, as in tile-scaled fp8 staging): the order
   decides which rows share a tile, so every row whose tile changed is quantized on a different grid (86% of the
   surviving rows in the snippet).
What survives on this machine: an OpenBLAS GEMM on the permuted batch at fixed `M ≥ 2` returned bitwise-identical rows
after un-permuting (0 differences at `M = 64` and `1024`; `scratch/coord-4/w3-hunter/blas_probe*.py`). That is an
observation about one library build, not a guarantee (`M = 1` already differs, KILL-H9-1).

```python
import sys; sys.path.insert(0, "verify")
import numpy as np
from float_formats import rn_1_8_7, sr_1_8_7
rng = np.random.default_rng(0); N, H, BM = 128, 2048, 16
X = rng.standard_normal((N, H)).astype(np.float32) * rng.lognormal(0, 1, (N, 1)).astype(np.float32)
live = np.flatnonzero(rng.random(N) < 0.6)                     # survivors, stable order (exclusive scan)
perm = live[rng.permutation(len(live))]                        # same survivors, unstable order
bits = lambda a: np.ascontiguousarray(a, np.float32).view(np.uint32)

def run(order, step):
    out = np.zeros((N, H), np.float32)
    out[order] = step(X[order])                                # compact -> block -> scatter
    return out[live]

sr = lambda Z: sr_1_8_7(Z, np.random.default_rng(42))
assert (bits(run(live, sr)) != bits(run(perm, sr))).mean() > 0.2          # 1. positional SR noise

def tile_scaled(Z):
    pad = (-len(Z)) % BM
    T = np.concatenate([Z, np.zeros((pad, H), np.float32)]).reshape(-1, BM, H)
    s = np.abs(T).max((1, 2), keepdims=True) / np.float32(448)
    return (rn_1_8_7(T / s) * s).reshape(-1, H)[:len(Z)]
d = (bits(run(live, tile_scaled)) != bits(run(perm, tile_scaled))).any(1)
assert d.mean() > 0.5                                                      # 2. tile co-residents decide the grid

rowlocal = lambda Z: rn_1_8_7(Z * np.float32(0.7))                         # control: row-local map is order-free
assert np.array_equal(bits(run(live, rowlocal)), bits(run(perm, rowlocal)))
print("KILL-H9-3 reproduced")
```

**What is true instead.** Final outputs are order-independent iff the per-row map is a function of the row's own data
and its *original* id only: counter-based SR noise keyed on `(seed, original row id, depth, column)` carried through
the gather, per-row (or per-row, per-K-block) scales, and a GEMM whose per-row reduction order does not depend on the
row's slot or on the live count (fixed tile kernel, padded `BLOCK_M`, no split-K). Under those conditions any
compaction order, including nondeterministic atomic slot allocation and hole filling, is bit-exact after scatter;
without them, even a stable compaction is not bit-exact against the uncompacted run (KILL-H9-1).
