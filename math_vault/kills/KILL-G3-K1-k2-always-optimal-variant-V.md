# KILL-G3-K1: Variant V: k = 3 strictly beats k = 2 under the same byte cap

*Status:* DRAFT kill, written by the coord-4 adversarial auditor (g-hunter). Reproduction verified (22 lines, 0.0s, exit 0).
*Definitions:* `notes/coord-4/SPEC.md`.

## False statement
R4 (variant V): under a fixed byte cap M a ring with k = 2 chunks is always makespan-optimal; a third slot never helps.

## Counterexample
Shards s = (1, 1, 2), M = 4, alpha_g = 0, beta_g = 2, alpha_w = 1, beta_w = 2, t_q = tau = 0. Optimal over all 4 partitions: k = 2: C_max = 14 (e.g. [1,1 | 2]); k = 3: C_max = 13 with [1 | 1 | 2] (G = 2, 4, 8; W = 5, 8, 13). Under k = 2 the same partition gives 14: chunk 3 may not start gathering before W_1 = 5 although the gatherer is free at G_2 = 4. T = 3 is minimal for every parameter choice (with T = 2 there are at most 2 chunks, so k = 3 changes nothing); the instance is the smallest (T, sum s, M) hit of an exhaustive search over s_j in {1,2,3}, alpha_g in {0,1}, beta_g in {1,2}, alpha_w in {0,1,3}, beta_w in {1,2,4}, all M.

## Reproduction (self-contained; paste into `python -`; source copy: `scratch/coord-4/g-hunter/kill_snippets/G3-K1.py`)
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

s, M, par = (1, 1, 2), 4, (0, 2, 1, 2)            # alpha_g=0, beta_g=2, alpha_w=1, beta_w=2  (rho = beta_w/beta_g = 1)
assert opt(s, 2, M, *par)[0] == 14                # best over ALL partitions with k=2 (e.g. [1,1 | 2])
assert opt(s, 3, M, *par) == (13, (1, 2))         # best k=3 partition [1 | 1 | 2]: all three chunks alive at once (4 <= M)
assert makespan(s, (1, 2), 2, M, *par) == 14      # same partition under k=2: chunk 3 must wait for W_1 = 5 > G_2 = 4
print("KILL reproduced: variant V, same byte cap M=4: k=3 makespan 13 < k=2 makespan 14")
```
Output (last line): `KILL reproduced: variant V, same byte cap M=4: k=3 makespan 13 < k=2 makespan 14`

## Notes / what is true instead
Mechanism: a small chunk followed by a large one (indivisible shards), with gamma_3 > omega_2 while omega_1 > gamma_2: the gatherer idles behind the count limit, not behind the byte cap. k = 3 superset of k = 2 in variant V, so k = 3 is never worse.
