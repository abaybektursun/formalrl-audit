# KILL-G9-3 — a binding precision budget does not force E = E_max at the optimum

**False statement (G9-3).** "The optimum always has `E = E_max` exactly when the budget binds."

**Counterexample 1 (E_max achievable, optimum strictly below it).** `N = 3`, two choices per stage, no memory
limit (`m = a = 0`, `M = ∞`), `(t, e)`: stage 1 `A (0, 3)`, `B (5, 0)`; stage 2 `A (0, 2)`, `B (1, 0)`; stage 3
`A (0, 0)`, `B (100, 1)`; `E_max = 4`. The unconstrained optimum AAA has `E = 5 > 4`, so the budget binds;
`E = 4` is achievable (ABB, `T = 101`), yet the unique optimum is ABA with `T = 1`, `E = 3 < E_max`.

**Counterexample 2 (lattice).** The G9-2 instance (`kills/KILL-G9-2-…`): every `E` is a multiple of 3 and
`E_max = 202`, so the optimum has `E = 201`; this is the generic situation whenever `E_max` is not on the
`gcd(e)` lattice, which is every real budget set as "x% of the all-Q error".

```python
import itertools
t = [(0, 5), (0, 1), (0, 100)]
e = [(3, 0), (2, 0), (0, 1)]
Emax = 4
plans = [(sum(t[i][c] for i, c in enumerate(y)), sum(e[i][c] for i, c in enumerate(y)), y)
         for y in itertools.product((0, 1), repeat=3)]
unc = min(plans)
assert unc[1] > Emax                                         # budget binds
assert any(E == Emax for _, E, _ in plans)                   # E_max is achievable
feas = sorted(p for p in plans if p[1] <= Emax)
assert feas[0][:2] == (1, 3) and feas[1][0] > 1              # unique optimum ABA: T = 1, E = 3 < E_max
print("KILL-G9-3 reproduced")
```

**What is true instead.** Binding only means `μ* > 0` and that every *Lagrangian-tight* plan with `E = E_max` would
be optimal (THM-G6 Thm 3); the optimum itself can have any `E` with `μ*(E_max − E*) ≤ OPT − L(μ*)`, i.e. its
`E`-slack is bounded by the duality gap divided by `μ*` (here `E* ≥ E_max − (OPT − L)/μ*`). The closure DP must
search the window `E ∈ [E_max − gap/μ*, E_max]`, not the single value `E_max`; this window is also the right
`E`-range to allocate inside the band.
