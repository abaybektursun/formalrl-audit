# KILL-G1-K2: T3 fails without H2 (non-increasing M_i)

*Status:* DRAFT kill, written by the coord-4 adversarial auditor (g-hunter). Reproduction verified (28 lines, 0.0s, exit 0).
*Definitions:* `notes/coord-4/SPEC.md`.

## False statement
T3 holds under H1 and H3 alone, for arbitrary per-stage budgets M_i.

## Counterexample
(a) One class with default shape, (m, a, t): R = (0, 3, 2), Q = (1, 1, 1), X = (2, 2, 0) (net 3, 0, 0: H3 holds), N = 3, M = (1, 7, 2). The only feasible assignment is (Q, R, Q), sizes 1, 0, 1. (b) N = 2 needs a time-inverted choice: R = (0, 2, 1), Q = (1, 1, 2), X = (0, 2, 0), M = (1, 4): unique optimum (Q, X), sizes 1 then 0.

## Reproduction (self-contained; paste into `python -`; source copy: `scratch/coord-4/g-hunter/kill_snippets/G1-K2.py`)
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

# (a) default-shaped class (m and t monotone, H3 holds: net = (3,0,0)), N=3, caps NOT non-increasing
m1, a1, t1 = (0, 1, 2), (3, 1, 2), (2, 1, 0)
M = [1, 7, 2]
assert H3(m1, a1) and not all(M[i] >= M[i + 1] for i in range(2))
best, arg = solve([m1] * 3, [a1] * 3, [t1] * 3, M)
assert arg == [(1, 0, 1)] and best == 4              # the ONLY feasible assignment is (Q, R, Q): sizes 1, 0, 1
# (b) N=2 (needs t(Q) > t(X) although m(Q) > m(X); H3 holds: net = (2,0,2))
m2, a2, t2 = (0, 1, 0), (2, 1, 2), (1, 2, 0)
assert H3(m2, a2)
best2, arg2 = solve([m2] * 2, [a2] * 2, [t2] * 2, [1, 4])
assert arg2 == [(1, 2)] and best2 == 2 and not monotone([m2] * 2, arg2[0])      # (Q, X): sizes 1 then 0
print("KILL reproduced: without H2 no optimal solution is class-monotone")
```
Output (last line): `KILL reproduced: without H2 no optimal solution is class-monotone`

## Notes / what is true instead
For N = 2 with t non-increasing in m a counterexample is impossible (two-line case analysis), so N = 3 is minimal for default-shaped classes. H2 fails in practice whenever some U_i decreases along the chain (a boundary buffer or gradient accumulator is freed).
