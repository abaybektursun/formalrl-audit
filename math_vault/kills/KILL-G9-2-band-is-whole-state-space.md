# KILL-G9-2 — the near-tight band is not O(N): on homogeneous layer stacks it is the whole state space

**False statement (G9-2).** "The band `{(i, P) : f_i(P) + h_i(P) ≤ φ* + q·gap}` contains O(N) states."

**Mechanism.** When the budget binds and the gap is genuine, `μ*` is a breakpoint of the concave dual, so at least
two choices tie in Lagrangian cost `t + μ*e`. If the stages are identical (a stack of equal transformer blocks),
any interleaving of the tied choices is tight, and the tight plans pass through every reachable memory level `P` at
every stage. Then `f_i(P) + h_i(P) = φ*` everywhere, and the band equals the full reachable `(i, P)` set
(`Θ(N·W)`), *even with `gap = 0`*. Inside it the `E` coordinate is not determined by `P`, so the band-restricted
3-D DP keeps `Θ(N³)` `(i, P, E)` states: exactly as many as the unrestricted 3-D DP.

**Counterexample** (`N = 67 > EXACT_N`, so G6 cannot fall back to its exact DP). Every stage has the choices
`A = (m 1, t 0, e 6)`, `D = (m 1, t 3, e 3)`, `B = (m 0, t 6, e 0)`, `C = (m 0, t 1, e 100)`, `a = 0`, no memory
limit, `E_max = 3N + 1 = 202` (50% of the all-`A` error `6N`). `A, D, B` all cost `t + e = 6` at `μ* = 1`; `C` only makes the `t`-grid 1 so that the
grid certificate `γ⌈L/γ⌉` cannot close the gap. `L(μ*) = 6N − E_max = 200`, `OPT = 6N − 201 = 201` (E must be a
multiple of 3), genuine gap 1. `impl/g6_precision_remat_planner.plan_with_precision` returns `status = "gap"`, bound 200,
`μ = 1`, `E = 201` (checked in `scratch/coord-4/w3-hunter/g9_band_tie.py`, 0.9 s). The band holds all 2,278 reachable `(i, P)`
states (100%) and all 55,806 `(i, P, E ≤ E_max)` states of the full 3-D DP (100%, `> N³/8`).

```python
import numpy as np
N, mu = 67, 1; Emax = 3 * N + 1
CH = [(1, 0, 6), (1, 3, 3), (0, 6, 0), (0, 1, 100)]          # (m, t, e): A, D, B, C
cost = [t + mu * e for m, t, e in CH]
f = [np.full(N + 1, np.inf) for _ in range(N + 1)]; f[0][0] = 0
for i in range(N):
    for m, c in zip([c[0] for c in CH], cost):
        f[i + 1][m:] = np.minimum(f[i + 1][m:], f[i][:N + 1 - m] + c)
h = [np.full(N + 1, np.inf) for _ in range(N + 1)]; h[N][:] = 0
for i in range(N - 1, -1, -1):
    for m, c in zip([c[0] for c in CH], cost):
        h[i][:N + 1 - m] = np.minimum(h[i][:N + 1 - m], h[i + 1][m:] + c)
phi = f[N].min()
L = lambda u: N * min(t + u * e for _, t, e in CH) - u * Emax         # dual (memory unconstrained)
assert phi == 6 * N and phi - mu * Emax == 200
assert all(phi - mu * Emax >= L(u) for u in (0.5, 0.9, 0.99, 1.01, 1.5, 2.0))     # mu* = 1 maximises the dual
# exact OPT by a DP over E (memory is unconstrained): min T subject to E <= Emax
best = np.full(Emax + 1, np.inf); best[0] = 0
for _ in range(N):
    nb = np.full(Emax + 1, np.inf)
    for _, t, e in CH:
        if e <= Emax: nb[e:] = np.minimum(nb[e:], best[:Emax + 1 - e] + t)
    best = nb
OPT = best.min()
assert OPT == 201 and OPT - (phi - mu * Emax) == 1                     # genuine gap; t-grid is 1 (choice C)
reach = sum(int(np.isfinite(f[i]).sum()) for i in range(N))
band = sum(int((f[i] + h[i] <= phi + 0).sum()) for i in range(N))      # even with gap = 0
assert reach == N * (N + 1) // 2 == 2278 and band == reach              # band = 100% of the (i, P) states
S, full3, band3 = {(0, 0)}, 0, 0                                         # (P, E) sets: 3-D states with E <= Emax
for i in range(N):
    full3 += len(S); band3 += sum(1 for P, E in S if f[i][P] + h[i][P] <= phi + 1)
    S = {(P + m, E + e) for P, E in S for m, _, e in CH if E + e <= Emax}
assert band3 == full3 == 55806 and full3 > N ** 3 // 8                  # Theta(N^3): nothing is pruned
print("KILL-G9-2 reproduced")
```

**What is true instead.**
* The band size is governed by the number of Lagrangian ties at `μ*`, not by `N`: `O(N)` only when the tight
  subgraph is (nearly) a single path. For homogeneous stacks it is `Θ(N·W)`, and the band-restricted 3-D DP costs
  the same as the unrestricted one. The ">400×" target cannot come from the band alone on such inputs.
* A band-width model must count ties: measure `|band|` from the two `Θ(N·W)` passes that build `f` and `h` before
  allocating the 3-D table, and fall back (or switch to a dominance/Pareto filter on `(T, E)` per state, which here
  collapses each `(i, P)` to its `O(P)` Pareto points) when `|band| · E-window` exceeds the memory budget.
* Symmetry breaking (fixing the order of tied choices across identical stages, i.e. counting plans by multiset)
  removes the blow-up for homogeneous stacks; it does not apply to heterogeneous stages.
