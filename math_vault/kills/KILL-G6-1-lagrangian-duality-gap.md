# KILL-G6-1: "Lagrangian relaxation of E_max plus rounding gives the exact optimum on class-structured instances"

Problem G6, THM-G1 PC-MCK. Hunter: w2-hunter (coord-4, wave 3). Scratch: `scratch/coord-4/w2-hunter/`.

**False statement.** max_μ min_y [Σ t + μ(Σ e − E_max)] = OPT, and some Lagrangian minimiser (any μ, any tie-break),
rounded to feasibility, is optimal.

**Counterexample (class-structured, H1–H3 hold).** Class A = 1 stage (R cost 3; Q: e = 2), class B = 2 stages (R cost 2; Q:
e = 1.5). X never fits in memory, E_max = 3. OPT = **3** (A: R, B: Q, Q). Dual bound = **8/3** (at μ = 4/3), a gap of 1/3. Over all
μ ∈ [0, 6] and all tie-breaks, the Lagrangian minimisers never include the optimum (A: R, B: QQ); the best feasible one costs **4**.
This is the knapsack non-supported-solution phenomenon: the budget is a knapsack over the counts (q_A, q_B).

```python
import itertools, numpy as np
# PC-MCK, choices (R, Q, X); class A = stage 0, class B = stages 1, 2 (class-shared m, a, t, e).  X never fits memory.
cls = [0, 1, 1]; m = [0, 1, 9]; a = [0, 1, 9]; M = 5.0; E_max = 3.0
t = {0: [3, 0, 0], 1: [2, 0, 0]}; e = {0: [0, 2.0, 0], 1: [0, 1.5, 0]}
def ev(y):
    P = 0; ok = True
    for i, yi in enumerate(y):
        ok &= P + a[yi] <= M; P += m[yi]
    return ok, sum(t[cls[i]][yi] for i, yi in enumerate(y)), sum(e[cls[i]][yi] for i, yi in enumerate(y))
Y = [y for y in itertools.product(range(3), repeat=3) if ev(y)[0]]
OPT = min(ev(y)[1] for y in Y if ev(y)[2] <= E_max)
dual, lag = -np.inf, set()
for mu in sorted(set(np.linspace(0, 6, 3001)) | {4/3, 1.5}):          # grid + all breakpoints
    vals = {y: ev(y)[1] + mu*ev(y)[2] for y in Y}; lo = min(vals.values()); dual = max(dual, lo - mu*E_max)
    lag |= {y for y, v in vals.items() if v <= lo + 1e-12}
best_lag = min(ev(y)[1] for y in lag if ev(y)[2] <= E_max)
print("OPT", OPT, "dual", round(dual, 4), "best feasible Lagrangian minimiser", best_lag)
assert OPT == 3 and abs(dual - 8/3) < 1e-12 and best_lag == 4 and (0, 1, 1) not in lag
```

**What is true instead.** The Lagrangian gives a lower bound (gap ≤ max single-stage t-range in the class-count knapsack)
and a feasible upper bound. To close the gap exactly, enumerate class counts: E = Σ_k (q_k e_k(Q) + x_k e_k(X)) depends only
on counts, so an exact branch-and-bound over (q_k, x_k) pruned by the Lagrangian bound works. Alternatively use the exact 2-D
memory DP for each of the Π_k(n_k+1) values of the precision-relevant counts, or a DP over E in exact integer quanta. Under
H1, threshold enumeration with the budget inside the feasibility walk (THM-G1 claim 4) is already exact.
