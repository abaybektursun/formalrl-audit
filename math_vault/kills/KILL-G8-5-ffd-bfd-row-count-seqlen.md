# KILL-G8-5 — FFD-by-length and BFD do not give the same number of rows on sequence-length distributions

**False statement (G8-5).** "FFD-by-length packing and BFD give the same number of rows for sequence-length
distributions (Zipf, log-normal)."

**Counterexamples** (both sorted by length descending, ties by index; FFD = lowest-index row that fits, BFD = REF-BFD
of THM-G2, computed with `verify/g2_bfd_ref.bfd_naive`):
* log-normal, production capacity `C = 32768`, `N = 32` lengths `round(LogNormal(ln C − 1.5, 1.0))` clipped to
  `[1, C]`, `numpy.random.default_rng(335972779)`: **FFD 11 rows, BFD 10 rows**.
* log-normal, `C = 8192`, `N = 16`, `σ = 1.0`, seed 500957320: FFD 7, BFD 6 (lower bound `⌈Σw/C⌉ = 6`).
* Zipf lengths `256·min(Zipf(1.3), 17)` clipped to `C = 4096`, `N = 16`, seed 308465486: lengths
  `[512,1536,512,1536,512,768,512,2816,4096,768,1024,4096,256,4096,1536,4096]`, `Σw = 7C`:
  **FFD 8 rows, BFD 7 rows** (BFD is perfect, FFD wastes a whole row).

Frequency (random search, this file's scratch `scratch/coord-4/w3-hunter/g8_ffd2.py`, `g8_ffd3.py`): 12 hits in
15,000 draws (half log-normal; all 12 hits log-normal) with `N ≤ 256` and lengths comparable to `C`; 3 in 657,000 small Zipf draws; none in
800 draws of 600 short sequences (`C = 4096`, mean length ≪ C), where both reach `⌈Σw/C⌉`. Differences are rare
but real, so a test that asserts equal row counts on a few seeds passes by luck.

```python
import sys; sys.path.insert(0, "verify")
import numpy as np
from g2_bfd_ref import bfd_naive

def ffd_rows(w, C):
    res = []
    for i in sorted(range(len(w)), key=lambda i: (-w[i], i)):
        for j, r in enumerate(res):
            if r >= w[i]: res[j] -= w[i]; break
        else: res.append(C - w[i])
    return len(res)

C = 32768
w = np.clip(np.rint(np.random.default_rng(335972779).lognormal(float(np.log(C) - 1.5), 1.0, 32)), 1, C).astype(np.int64)
assert (ffd_rows(list(w), C), bfd_naive(w, C)[1]) == (11, 10)

C = 4096
w = np.array([512,1536,512,1536,512,768,512,2816,4096,768,1024,4096,256,4096,1536,4096], np.int64)
assert w.sum() == 7 * C and (ffd_rows(list(w), C), bfd_naive(w, C)[1]) == (8, 7)
print("KILL-G8-5 reproduced")
```

**What is true instead.** FFD and BFD are different maps (kill G2-K2) and their row counts differ in both directions in
general; on long-tailed sequence-length laws with lengths comparable to `C` BFD was never worse in this search, but
that is an observation, not a theorem. Only the bound `11/9·OPT + 6/9` is shared. A packer that must reproduce BFD
row counts has to run BFD (THM-G2 IS-BFD), not FFD.
