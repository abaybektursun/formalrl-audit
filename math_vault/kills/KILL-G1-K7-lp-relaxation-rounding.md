# KILL-G1-K7: Rounding the LP relaxation is not optimal

*Status:* DRAFT kill, written by the coord-4 adversarial auditor (g-hunter). Reproduction verified (39 lines, 0.3s, exit 0).
*Definitions:* `notes/coord-4/SPEC.md`.

## False statement
Solving the LP relaxation of PC-MCK and rounding the (single) fractional stage down to the feasible choice gives an optimal integer solution.

## Counterexample
N = 2, M = 2, (s, c) = (1, 2), (2, 3). LP relaxation (x_i = stored fraction, constraints x_1 <= 2, x_1 + 2 x_2 <= 2): unique optimum x = (1, 1/2), value 1.5. Rounding down stores stage 1 only: cost 3. Rounding up is infeasible (1 + 2 > 2). Integer optimum: store stage 2 only: cost 2.

## Reproduction (self-contained; paste into `python -`; source copy: `scratch/coord-4/g-hunter/kill_snippets/G1-K7.py`)
```python
import itertools
def solve(m, a, t, M):
    """brute force PC-MCK (no precision budget): m,a,t = per-stage (R,Q,X) triples, M = per-stage caps."""
    best, arg = None, []
    for y in itertools.product(range(3), repeat=len(M)):
        P, ok = 0, True
        for i, c in enumerate(y):
            ok = ok and P + a[i][c] <= M[i]; P += m[i][c]
        if ok:
            cost = sum(t[i][c] for i, c in enumerate(y))
            if best is None or cost < best: best, arg = cost, [y]
            elif cost == best: arg.append(y)
    return best, arg
def monotone(m, y): return all(m[i][y[i]] <= m[i + 1][y[i + 1]] for i in range(len(y) - 1))
def H3(m, a): return all(a[c] - m[c] >= a[d] - m[d] for c in range(3) for d in range(3) if m[c] < m[d])


def knap(s, c):                 # stage i: R=(m 0, a 0, t c_i), Q=X=(m s_i, a s_i, t 0); own class each; H1-H3 hold
    return [(0, x, x) for x in s], [(0, x, x) for x in s], [(y, 0, 0) for y in c]
def greedy(s, c, M, order):     # start all-R, try to store stages in the given order, keep if feasible
    y = [0] * len(s)
    for i in order:
        y[i] = 2; P = 0; ok = True
        for j in range(len(s)):
            aj = s[j] if y[j] else 0; ok = ok and P + aj <= M; P += aj
        if not ok: y[i] = 0
    return sum(c[i] for i in range(len(s)) if y[i] == 0), y

from scipy.optimize import linprog
s, c, M = (1, 2), (2, 3), 2
# LP relaxation, x_i = stored fraction: min sum c_i (1-x_i)  s.t.  sum_{j<i} s_j x_j + s_i x_i <= M for every i
r = linprog([-c[0], -c[1]], A_ub=[[s[0], 0], [s[0], s[1]]], b_ub=[M, M], bounds=[(0, 1)] * 2, method="highs")
x = [round(v, 9) for v in r.x]
assert x == [1.0, 0.5] and abs(sum(c) + r.fun - 1.5) < 1e-9             # unique LP optimum, value 1.5
down = [int(v) for v in x]                                               # round the fractional stage down (keeps feasibility)
cost_down = sum(c[i] for i in range(2) if not down[i])
opt, arg = solve(*knap(s, c), [M] * 2)
assert opt == 2 and cost_down == 3 and s[0] * 1 + s[1] * 1 > M           # rounding up is infeasible, down is suboptimal
print("KILL reproduced: LP value 1.5, rounded cost", cost_down, "> integer optimum", opt)
```
Output (last line): `KILL reproduced: LP value 1.5, rounded cost 3 > integer optimum 2`

## Notes / what is true instead
Integrality gap 2/1.5 on a 2-stage instance; LP rounding can only be a bound inside branch-and-bound.
