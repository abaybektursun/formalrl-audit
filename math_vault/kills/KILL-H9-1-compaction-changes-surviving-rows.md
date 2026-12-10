# KILL-H9-1 — compacted and uncompacted executions are not bitwise equal for surviving rows

**False statement (H9-1).** "Compacted and uncompacted executions are bitwise equal for surviving rows."

It holds only if the per-row map is independent of which other rows share the call or the tile. Three standard
block implementations violate that on this machine (numpy 2.5.5 + scipy-openblas 0.3.34, Xeon 8488C):

1. **BLAS changes kernel with the row count.** `(M×K)@(K×N)` with `M = 1` is dispatched to GEMV, whose
   `K`-reduction order differs from the GEMM microkernel. When compaction leaves a single surviving row (the last
   depths of every halting run), its output differs from the same row inside the uncompacted batch in 228 of 256
   entries (`K = 2880`; 236–249 of 256 for `K ∈ {2048, 4096, 6656}`). For `M ≥ 2` and for row permutations at
   fixed `M`, this OpenBLAS was bitwise stable in every probe (`scratch/coord-4/w3-hunter/blas_probe*.py`), so
   tests with ≥ 2 survivors miss it. `np.einsum` uses yet another order (15.8k of 16.4k entries differ from `@`).
2. **Stochastic rounding of the `(1,8,7)` state draws noise by position.** THM-H3 makes SR the default
   (`sr_1_8_7(x, rng)` draws `rng.integers(..., size=x.shape)`): in the compacted array a surviving row receives
   the noise of a different position, so 33% of its rounded entries change (every entry whose two candidate noises
   straddle the rounding threshold).
3. **Per-tensor (or per-tile along M) amax scaling** for an fp8/`(1,8,7)`-scaled state: the scale
   `amax(active rows)/448` changes when halted rows leave the tensor, so every surviving entry is re-quantized on a
   different grid.

```python
import sys; sys.path.insert(0, "verify")
import numpy as np
from float_formats import rn_1_8_7, sr_1_8_7
rng = np.random.default_rng(0); N, H, O = 64, 2880, 256
X = rng.standard_normal((N, H)).astype(np.float32)
W = rn_1_8_7(rng.standard_normal((H, O)) * 0.02)
bits = lambda a: np.ascontiguousarray(a, np.float32).view(np.uint32)

alive = np.zeros(N, bool); alive[5] = True                       # one survivor after compaction
Yu, Yc = (rn_1_8_7(X) @ W)[alive], rn_1_8_7(X[alive]) @ W        # uncompacted vs compacted block GEMM
assert (bits(Yu) != bits(Yc)).sum() > O // 2                     # 1. GEMV vs GEMM: different bits

alive = np.random.default_rng(1).random(N) < 0.5
alive[np.abs(X).max(1).argmax()] = False                        # the amax row has halted
Su = sr_1_8_7(X, np.random.default_rng(7))[alive]                # same seed, uncompacted
Sc = sr_1_8_7(X[alive], np.random.default_rng(7))                # same seed, compacted
assert (bits(Su) != bits(Sc)).mean() > 0.2                       # 2. positional SR noise

q = lambda x, s: rn_1_8_7(x / s) * s                             # scaled (1,8,7) state, s = amax / 448
su, sc = np.float32(np.abs(X).max() / 448), np.float32(np.abs(X[alive]).max() / 448)
assert su != sc and (bits(q(X, su)[alive]) != bits(q(X[alive], sc))).mean() > 0.5   # 3. scale from co-residents
print("KILL-H9-1 reproduced")
```

**What is true instead.** Bitwise equality of surviving rows holds iff every operation in the block is
*row-local and shape-independent*:
* GEMM: one fixed tile kernel (fixed `BLOCK_K` order, no split-K, no GEMV/small-`M` dispatch); pad the compacted
  batch to a whole `BLOCK_M` tile instead of calling a library GEMM with the live row count. A tile language with an
  explicit `(BLOCK_M, BLOCK_N, BLOCK_K)` loop does this by construction.
* Stochastic rounding: counter-based noise keyed on `(seed, original row id, depth, column)` (Philox/Threefry),
  carried with the row through the gather; never a sequential generator over the compacted array.
* Scales: per-row or per-(row, K-block) only; no amax over the active set or along `M`.
* Reductions over rows (batch statistics, load-balancing losses) are excluded by definition.
