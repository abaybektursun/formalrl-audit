# KILL-G1-K3: T3 fails if one stage of a class has perturbed parameters (H1)

*Status:* DRAFT kill, written by the coord-4 adversarial auditor (g-hunter). Reproduction verified (23 lines, 0.0s, exit 0).
*Definitions:* `notes/coord-4/SPEC.md`.

## False statement
T3 is robust to small per-stage deviations inside a class (H1 is only needed for the search-space count).

## Counterexample
N = 2, M = (1, 1); both stages: m = (0, 1, 1), a = (0, 1, 1); t = (5, 0, 0) for stage 1 and (1, 0, 0) for stage 2 (only the recompute cost differs). Optima: (Q, R) and (X, R), cost 1 - the EARLIER stage is stored. The monotone alternative (R, X) costs 5.

## Reproduction (self-contained; paste into `python -`; source copy: `scratch/coord-4/g-hunter/kill_snippets/G1-K3.py`)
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

# two stages of the "same" class, but stage 1 has recompute cost 5 instead of 1 (H1 broken); H2, H3 hold (net = 0)
m = [(0, 1, 1), (0, 1, 1)]; a = [(0, 1, 1), (0, 1, 1)]; t = [(5, 0, 0), (1, 0, 0)]; M = [1, 1]
assert all(H3(m[i], a[i]) for i in range(2))
best, arg = solve(m, a, t, M)
assert best == 1 and sorted(arg) == [(1, 0), (2, 0)]         # store stage 1 (Q or X), recompute stage 2
assert not any(monotone(m, y) for y in arg)                  # the monotone (R, X) costs 5
print("KILL reproduced: without H1 the optimum stores the EARLIER stage, cost", best)
```
Output (last line): `KILL reproduced: without H1 the optimum stores the EARLIER stage, cost 1`

## Notes / what is true instead
Stages with different cost must be different classes; the threshold search is then over K = number of distinct parameter tuples, not the number of operator types.
