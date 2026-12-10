# KILL-G9: "Near-tight band closure solves precision-budgeted remat exactly at every budget for N = 32768 in < 30 min"

*Problem:* G9 (registered follow-up of THM-G6). *Coordinator:* math-swarm-4-combinatorial-unification.
*Implementation tested:* `impl/g9_exact_band_closure.py` (g9-band2): an exact (P, E) label DP restricted to the band
`q·T + p·E + h ≤ Θ = q·UB + p·E_max` at the best Lagrangian μ, with Carlyle–Royset–Wood incumbent tightening.
*Data:* `benchmarks/g9_band_closure/RESULTS.md`; test `verify/test_thm_g9_exact_band_closure.py` (7 tests).

## False statement
On the K = 3 transformer family (THM-G1/G6 `_scenario`), restricting the exact (P, E) DP to the near-tight Lagrangian
band makes exact closure of genuine duality gaps cheap: the band holds O(N) states (or a vanishing fraction of them),
so every budget is solved exactly at N = 32768 in under 30 minutes and 2 GiB.

## Counterexample (measured)
* **The band is a constant fraction of the state space.** At gap budgets it holds 30–60% of all (stage, P) states
  (N = 192: 29–62%; N = 384: 59–60%; N = 1024: 3–58%). It does not shrink with N; it grows with the slack q(UB − L).
* **Cells grow like N³.** At the 30% budget: 5.9·10^5 (N = 96), 9.3·10^6 (N = 192), 6.3·10^7 (N = 384), i.e. 7–16× per
  doubling. At N = 1024 a single budget needs up to 8.3·10^8 cells. At N = 2048 all 5 genuine-gap budgets hit the
  1.2·10^9-cell cap (2 GiB) and fall back to G6's certified gap.
* Extrapolated to N = 32768 this is about 10^13 cells, i.e. days at the measured cell rate, not 30 minutes.
  This also confirms kill G9-2 on the realistic family, not just on identical stages.

## Reproduction (self-contained; run from the repository root; about 2 s)
```python
import sys, importlib.util, numpy as np
sys.path[:0] = ["impl", "verify"]
spec = importlib.util.spec_from_file_location("t", "verify/test_thm_g1_prefix_constrained_remat_dp.py")
t = importlib.util.module_from_spec(spec); spec.loader.exec_module(t)
import g9_exact_band_closure as G9
cells = {}
for N in (192, 384):
    inst = t._scenario(N)
    allq = float(inst.e[np.arange(N), 1].sum())
    st = {}
    cost, y, status, stats = G9.plan_exact(inst.m, inst.a, inst.t, inst.e, inst.M, 0.30 * allq, stats=st)
    s = stats if isinstance(stats, dict) else st
    assert s["band_frac"] >= 0.5, s["band_frac"]          # the band is most of the state space
    cells[N] = s["cells"]
assert cells[384] >= 5 * cells[192]                       # superquadratic growth per doubling
print("KILL reproduced: band fraction >= 0.5 and cells x%.1f per doubling" % (cells[384] / cells[192]))
```

## What is true instead
* Band closure is **exact and sound**. Θ uses only a feasible incumbent and E_max, never the bound L, so the stale-μ
  and under-estimated-gap failures of kill G9-1 cannot occur, and the test checks band soundness against independent
  f and h. At N ≤ 1024 it closes 19 of 21 budgets exactly (G6 alone certifies 9) in ≤ 8.4 s each. Use it there.
* Beyond N ≈ 1024, exact closure of genuine gaps needs a different idea: e.g. tighter dual bounds (two Lagrangian
  multipliers, or the memory constraints dualised as well), or symmetry and periodicity reduction of the loop
  structure. G6's certified gap (≤ 0.53% relative) remains the scalable answer.
