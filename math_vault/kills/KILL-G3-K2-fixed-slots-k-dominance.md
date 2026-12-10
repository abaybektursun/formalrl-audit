# KILL-G3-K2: Variant F: neither k = 2 nor k = 3 dominates

*Status:* DRAFT kill, written by the coord-4 adversarial auditor (g-hunter). Reproduction verified (23 lines, 0.0s, exit 0).
*Definitions:* `notes/coord-4/SPEC.md`.

## False statement
R4 (variant F, slot size M/k): one of k = 2 / k = 3 is always at least as good as the other.

## Counterexample
(a) k = 2 strictly better: s = (1,1,1,1), M = 4, alpha_g = 0, beta_g = 1, alpha_w = 1, beta_w = 1: k = 2 (slots of 2): 8; k = 3 (slots of 4/3, forced singletons): 9. (b) k = 3 strictly better: s = (1,2,1,2), M = 6, alpha_g = 0, beta_g = 1, alpha_w = 0, beta_w = 1: k = 2 (slots of 3): 9; k = 3 (slots of 2): 8. Both k are feasible in both instances (3 max s_j <= M).

## Reproduction (self-contained; paste into `python -`; source copy: `scratch/coord-4/g-hunter/kill_snippets/G3-K2.py`)
```python
import itertools
def makespan(s, cuts, k, M, ag, bg, aw, bw, fixed=False):
    """SPEC recurrence (t_q = tau = 0). cuts = chunk boundaries. Variant V unless fixed=True (variant F)."""
    b = [0] + list(cuts) + [len(s)]
    ch = [(b[i + 1] - b[i], sum(s[b[i]:b[i + 1]])) for i in range(len(b) - 1)]
    if any((B * k > M) if fixed else (B > M) for _, B in ch): return None
    G, W = [0], [0]
    for i, (n, B) in enumerate(ch, 1):
        l = i
        while l > 1 and i - l + 2 <= k and (fixed or sum(x[1] for x in ch[l - 2:i]) <= M): l -= 1
        g = max(G[-1], W[l - 1]) + ag * n + bg * B
        G.append(g); W.append(max(g, W[-1]) + aw + bw * B)
    return W[-1]
def opt(s, k, M, *p, fixed=False):
    v = {c: makespan(s, c, k, M, *p, fixed=fixed) for r in range(len(s)) for c in itertools.combinations(range(1, len(s)), r)}
    return min((x, c) for c, x in v.items() if x is not None)

# variant F (slot = M/k), both k feasible in both instances
a2 = opt((1, 1, 1, 1), 2, 4, 0, 1, 1, 1, fixed=True); a3 = opt((1, 1, 1, 1), 3, 4, 0, 1, 1, 1, fixed=True)
assert a2[0] == 8 and a3 == (9, (1, 2, 3))               # k=2 strictly better (alpha_w=1: k=3 forces 4 chunks)
b2 = opt((1, 2, 1, 2), 2, 6, 0, 1, 0, 1, fixed=True); b3 = opt((1, 2, 1, 2), 3, 6, 0, 1, 0, 1, fixed=True)
assert b2[0] == 9 and b3 == (8, (1, 2, 3))               # k=3 strictly better (alpha_w=0: deeper pipelining wins)
print("KILL reproduced: variant F: k=2 beats k=3 (8<9) on one instance and k=3 beats k=2 (8<9) on another")
```
Output (last line): `KILL reproduced: variant F: k=2 beats k=3 (8<9) on one instance and k=3 beats k=2 (8<9) on another`

## Notes / what is true instead
With alpha_w > 0 the smaller slots of k = 3 force more chunks (more per-chunk wire overhead); with alpha_w = 0 the deeper pipeline of k = 3 wins. k must be optimised jointly with the partition.
