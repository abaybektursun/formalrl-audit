# KILL-G1-K4: Greedy by density t/m is not optimal for PC-MCK

*Status:* DRAFT kill, written by the coord-4 adversarial auditor (g-hunter). Reproduction verified (33 lines, 0.0s, exit 0).
*Definitions:* `notes/coord-4/SPEC.md`.

## False statement
Storing stages in decreasing order of saved-time per persistent byte (skipping those that do not fit) is optimal.

## Counterexample
N = 2, M = (2, 2); stage 1: s = 1, c = 2 (density 2.0); stage 2: s = 2, c = 3 (density 1.5); R = (m 0, a 0, t c), Q = X = (m s, a s, t 0). Greedy stores stage 1, then stage 2 no longer fits: cost 3. Optimum: store stage 2 only: cost 2. H1-H3 hold (every stage its own class).

## Reproduction (self-contained; paste into `python -`; source copy: `scratch/coord-4/g-hunter/kill_snippets/G1-K4.py`)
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

s, c, M = (1, 2), (2, 3), 2
opt, arg = solve(*knap(s, c), [M] * 2)
g, y = greedy(s, c, M, sorted(range(2), key=lambda i: -c[i] / s[i]))     # density t/m = 2.0, 1.5
assert opt == 2 and (g, y) == (3, [2, 0])
print("KILL reproduced: greedy-by-density cost", g, "> optimum", opt)
```
Output (last line): `KILL reproduced: greedy-by-density cost 3 > optimum 2`

## Notes / what is true instead
PC-MCK contains 0/1 knapsack (a = m, constant M), so no density rule can be exact.
