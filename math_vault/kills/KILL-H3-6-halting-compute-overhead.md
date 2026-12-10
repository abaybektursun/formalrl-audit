# KILL-H3-6: "halting never costs more compute than running all P depths (gate overhead included)"

Problem H3. Hunter: w2-hunter (coord-4, wave 3). Scratch: `scratch/coord-4/w2-hunter/`.

**False statement.** E[compute with gate] ≤ P·c_block.

**Counterexamples.** The gate costs c_g > 0 at depths 1..P−1, and a block is skipped only where the hardware can skip it.
1. *Dense tiles (no row compaction).* A BLOCK_M = 128 row tile skips depth l only if all its rows have halted. With hazard
   0.3 per depth and P = 8 the per-row expected depth is 3.14 (a 61 % saving), but the tile's expected depth is 7.99998. Cost
   ratio, gate included: **1.0000157 > 1** (d = 4096, c_block = 24d², c_gate = 2d + 8).
2. *Low hazards.* a_l = −14 gives per-row ratio **1.0000149 > 1** even with perfect per-row exit.

```python
import numpy as np
P, BM, lam, d = 8, 128, 0.3, 4096
cb, cg = 24*d*d, 2*d + 8                        # block FLOPs per row vs gate (dot + sigmoid) FLOPs per row
S = (1-lam)**np.arange(P)                         # P(row still running at depth l), l = 1..P
row = (S.sum()*cb + S[:-1].sum()*cg)/(P*cb)       # ideal per-row early exit (needs row compaction)
tile = 1 - (1-S)**BM                              # a dense BLOCK_M tile skips depth l only if all 128 rows halted
dense = (tile.sum()*cb + tile[:-1].sum()*cg)/(P*cb)
lam2 = 1/(1+np.exp(14.0)); S2 = (1-lam2)**np.arange(P); low = (S2.sum()*cb + S2[:-1].sum()*cg)/(P*cb)   # a_l = -14
print(f"per-row {row:.4f}  dense tile {dense:.7f}  low-hazard per-row {low:.7f}"); assert dense > 1 and low > 1
```

**What is true instead.** Cost/row = c_block·Σ_{l=1}^{P} S̄_{l−1} + c_gate·Σ_{l=1}^{P−1} S̄_{l−1}, where S̄ is the *execution-granularity* survival
(per row with compaction; 1 − (1 − S)^{BLOCK_M} for dense tiles). Halting saves compute iff
c_block·Σ_l (1 − S̄_{l−1}) > c_gate·Σ_{l<P} S̄_{l−1} + compaction traffic (≈ 2·d·bytes per surviving row per depth for gather/scatter).
For dense tiles this needs a tile-level hazard. Guard: enable halting only if the modelled tile-level E[depth] ≤ P − 1.
