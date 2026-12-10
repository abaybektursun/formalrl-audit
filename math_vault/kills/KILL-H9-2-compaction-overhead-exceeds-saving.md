# KILL-H9-2 — compaction can cost more than it saves

**False statement (H9-2).** "Compaction never costs more than it saves."

**Counterexamples** (THM-H3 roofline model `impl/h3_stochastic_soft_snell.halting_guard`, H100-class constants,
`BLOCK_M = 128`; geometric stop law with hazard `h` per depth, truncated at `P`):
1. **Late halting, production shape.** `P = 48`, `H = 2048`, `N = 2048`, `h = 0.001`: only 4.7% of rows halt
   before `P`, so the compacted batch never drops below 16 tiles, the same as the uncompacted batch. Compaction
   pays the scan (`8N` B) and the gather (`4H` B per surviving row) at all 47 depths for zero tiles saved:
   `t_halt = 10.521 ms` compacted against `10.291 ms` uncompacted (+2.2%) and `10.150 ms` fixed depth. Over the
   grid `P ∈ {8, 16, 48}`, `H ∈ {2048, 2880, 4096, 6656}`, `N ∈ {1024..32768}`, `h ∈ {0.001..0.2}`, compaction is
   slower than no compaction in 97 of 504 settings, by up to 2.22% (`scratch/coord-4/w3-hunter/h9_cost.py`).
2. **Per depth, even when halting is worth enabling.** `P = 8`, `H = 2048`, `N = 4096`, `h = 0.02`: the guard enables
   halting (2.9% saving), but at depth 2 the 4,014 surviving rows still fill all 32 tiles: that depth's compaction
   saves no tile and costs `(8N + 4H·n_2)/BW = 9.8 µs` (2.4% of the depth's 0.417 ms block).

```python
import sys; sys.path.insert(0, "impl")
import numpy as np
from h3_stochastic_soft_snell import halting_guard, HW

def geo(P, h):
    q = h * (1 - h) ** np.arange(P); q[-1] = (1 - h) ** (P - 1); return q

c = halting_guard(48, 2048, q=geo(48, 0.001), N=2048, compact=True)
u = halting_guard(48, 2048, q=geo(48, 0.001), N=2048, compact=False)
assert c["t_halt"] > u["t_halt"] > c["t_fixed"] and c["t_halt"] / u["t_halt"] > 1.02
reach = np.flip(np.cumsum(np.flip(geo(48, 0.001))))
assert np.all(np.ceil(2048 * reach / 128) == 16)                  # compaction never removes a tile

P, H, N, q = 8, 2048, 4096, geo(8, 0.02)
g = halting_guard(P, H, q=q, N=N, compact=True)
assert g["use_gate"] and g["saving"] > 0.02                       # halting is worth it overall ...
n2 = N * np.flip(np.cumsum(np.flip(q)))[1]
assert np.ceil(n2 / 128) == N // 128                              # ... but depth 2 keeps every tile
cost2 = (8 * N + 4 * H * n2) / HW["hbm_bw"]
block2 = 24 * H * H * np.ceil(n2 / 128) * 128 / HW["peak_flops"]
assert cost2 > 0.02 * block2                                      # pure overhead at that depth
print("KILL-H9-2 reproduced")
```

**What is true instead.** Compaction at depth `l` pays iff the tiles it removes are worth more than its traffic:
`Δ_l · 24H²·B_M/F > (8N + 4H·m_l)/BW`, where `Δ_l` = tiles removed relative to the layout in use and `m_l` = rows
moved. With a full gather (`m_l = n_l`, as the guard models it) and `n_l ≈ B_M·tiles`, this is a *relative* tile drop
`Δ_l/tiles > ρ_H := F/(6H·BW)` = 2.4% (`H = 2048`), 1.7% (2880), 1.2% (4096), 0.74% (6656). Removing a single tile does
**not** pay once `n_l > 6H·B_M·BW/F` (5,328 rows at `H = 2048`). Two host-sync-free fixes:
* **Lazy compaction:** keep the current layout and compact only when the device count satisfies
  `tiles_current − ⌈n_l/B_M⌉ ≥ ⌈ρ_H·tiles_current⌉` (predicated scan + gather; tiles past the count exit). Every
  executed compaction then pays for itself; case 1 reduces to the uncompacted cost.
* **Hole-filling compaction** (move live rows from the tail into the holes left by halted rows in the head): moves at
  most the number of newly halted rows instead of all survivors, so `m_l ≪ n_l` at small hazards. It permutes rows,
  which is only safe with a position-independent per-row map (see KILL-H9-3).
The guard must charge the policy actually executed; today it charges a full scan and gather at every depth.
