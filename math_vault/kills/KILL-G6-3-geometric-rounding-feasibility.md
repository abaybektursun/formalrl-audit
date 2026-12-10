# KILL-G6-3: "rounding e to a (1+ε) grid keeps the optimum feasible for the true E_max"

Problem G6. Hunter: w2-hunter (coord-4, wave 3). Scratch: `scratch/coord-4/w2-hunter/`.

**False statement.** Solving PC-MCK with e_i replaced by its (1+ε)-geometric grid value yields an optimum that is feasible
for the true E_max and optimal (or (1+ε)-optimal in cost).

**Counterexample (ε = 0.05).** Rounding *up*: e(Q) = 1.02 → 1.05, E_max = 2.04. The true optimum (Q, Q), cost 0 and error
2.04, is excluded, and the solver returns cost **1**, an unbounded cost ratio. Rounding *down*: e(Q) = 1.04 → 1.0, E_max = 2.05. The
solver returns (Q, Q) with true error **2.08 > 2.05**.

```python
import math, itertools
eps = 0.05; grid = lambda x, f: (1+eps)**f(math.log(x)/math.log(1+eps))
t = [1.0, 0.0]                                  # choices (R, Q) of one class of 2 stages; memory slack
def solve(e, E_max):
    ys = [y for y in itertools.product(range(2), repeat=2) if sum(e[yi] for yi in y) <= E_max + 1e-12]
    return min(ys, key=lambda y: sum(t[yi] for yi in y))
eQ = 1.02; E_max = 2.04                         # exact optimum: Q, Q (cost 0, error 2.04 <= 2.04)
up = solve([0, grid(eQ, math.ceil)], E_max)     # round up: optimum excluded -> cost 1
dn = solve([0, grid(1.04, math.floor)], 2.05)   # round down: returns Q, Q with true error 2.08 > 2.05
print("round-up", up, "round-down", dn); assert up == (0, 1) and dn == (1, 1) and 2*1.04 > 2.05
```

**What is true instead.** Geometric rounding gives only a *bicriteria* guarantee: round down, then cost ≤ OPT(E_max) with
true error ≤ (1+ε)E_max; or round up, then error ≤ E_max with cost ≤ OPT(E_max/(1+ε)). Under H1, E is a function of the class
counts, so no rounding is needed (Π_k C(n_k+2, 2) exact values). Rounding is only needed for position-dependent ε_i², and then
it must be reported as resource augmentation, not as exactness.
