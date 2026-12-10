# KILL-G1-K1: T3 (class-monotone optimum) fails without H3

*Status:* DRAFT kill, written by the coord-4 adversarial auditor (g-hunter). Reproduction verified (25 lines, 0.0s, exit 0).
*Definitions:* `notes/coord-4/SPEC.md`.

## False statement
T3 holds under H1 and H2 alone: there is always an optimal solution whose persistent sizes are non-decreasing in position within each class, even if the net transient a(y) - m(y) is not non-increasing in m(y).

## Counterexample
One class, N = 2, constant cap M = (4, 4). (m, a, t) per choice: R = (0, 0, 2), Q = (1, 1, 1), X = (2, 4, 0); net transients (0, 0, 2) increase with m (X needs a 2-byte encode scratch). Unique optimum: (X, Q), cost 1, persistent sizes 2 then 1. The monotone mirror (Q, X) is infeasible: P_1 + a(X) = 1 + 4 = 5 > 4; (X, X) needs 6.

## Reproduction (self-contained; paste into `python -`; source copy: `scratch/coord-4/g-hunter/kill_snippets/G1-K1.py`)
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

# one class, N=2, constant cap (H1, H2 hold).  X has a 2-byte encode transient: net = a-m = (0,0,2) INCREASES with m -> H3 fails
m1, a1, t1 = (0, 1, 2), (0, 1, 4), (2, 1, 0)
m, a, t, M = [m1] * 2, [a1] * 2, [t1] * 2, [4, 4]
assert not H3(m1, a1) and M[0] >= M[1]
best, arg = solve(m, a, t, M)
assert best == 1 and arg == [(2, 1)]                 # unique optimum (X, Q): persistent sizes 2 then 1
assert not any(monotone(m, y) for y in arg)
# the monotone mirror (Q, X) is infeasible: P_1 + a(X) = 1 + 4 = 5 > 4
print("KILL reproduced: without H3 the unique optimum is (X,Q), cost", best)
```
Output (last line): `KILL reproduced: without H3 the unique optimum is (X,Q), cost 1`

## Notes / what is true instead
H3 is exactly what makes the exchange step feasible at the later stage j'. Any choice whose encode/decode scratch exceeds that of a smaller-footprint choice breaks T3/T4 ('store the LAST passes').
