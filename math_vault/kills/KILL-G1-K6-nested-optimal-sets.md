# KILL-G1-K6: Optimal stored sets are not nested across memory budgets

*Status:* DRAFT kill, written by the coord-4 adversarial auditor (g-hunter). Reproduction verified (36 lines, 0.0s, exit 0).
*Definitions:* `notes/coord-4/SPEC.md`.

## False statement
The optimal set of stored stages for budget M is contained in the optimal set for any budget M' > M (so the frontier can be traced by greedily adding stages).

## Counterexample
N = 2, (s, c) = (2, 3), (1, 2). M = 1: unique optimum stores {stage 2} (cost 3). M = 2: unique optimum stores {stage 1} (cost 2). {2} is not a subset of {1}.

## Reproduction (self-contained; paste into `python -`; source copy: `scratch/coord-4/g-hunter/kill_snippets/G1-K6.py`)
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

s, c = (2, 1), (3, 2)
stored = {}
for M in (1, 2):
    opt, arg = solve(*knap(s, c), [M] * 2)
    sets = {frozenset(i for i in range(2) if y[i]) for y in arg}
    assert len(sets) == 1; stored[M] = next(iter(sets))                  # optimal stored set is unique
assert stored[1] == {1} and stored[2] == {0} and not stored[1] <= stored[2]
print("KILL reproduced: optimal stored sets", dict(stored), "are not nested in the budget")
```
Output (last line): `KILL reproduced: optimal stored sets {1: frozenset({1}), 2: frozenset({0})} are not nested in the budget`

## Notes / what is true instead
The time-memory frontier needs the Pareto DP (T2); incremental/greedy frontier tracing is unsound.
