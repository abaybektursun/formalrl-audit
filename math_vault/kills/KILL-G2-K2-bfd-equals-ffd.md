# KILL-G2-K2: BFD and FFD differ, in assignment and in bin count (both directions)

*Status:* DRAFT kill, written by the coord-4 adversarial auditor (g-hunter). Reproduction verified (15 lines, 0.0s, exit 0).
*Definitions:* `notes/coord-4/SPEC.md`.

## False statement
For integer weights Best-Fit-Decreasing and First-Fit-Decreasing produce the same assignment; or at least the same number of bins.

## Counterexample
(a) assignment: C = 7, w = [5,3,3,1]: BFD [0,1,1,1], FFD [0,1,1,0] (N >= 4 is forced; smallest C for N = 4). (b) BFD better: C = 13, w = [9,5,5,3,2,2]: BFD 2 bins, FFD 3 bins. (c) FFD better: C = 16, w = [11,6,6,3,2,2,2]: BFD 3 bins, FFD 2 bins. (b), (c) are the first hits of an exhaustive search over all multisets with N <= 9, C <= 16 in lexicographic (N, C) order: within C <= 16 there is no count difference with N <= 5, and no 'BFD worse' instance with N <= 6; C > 16 was not searched for those N.

## Reproduction (self-contained; paste into `python -`; source copy: `scratch/coord-4/g-hunter/kill_snippets/G2-K2.py`)
```python
def pack(C, w, best_fit):
    order = sorted(range(len(w)), key=lambda i: (-w[i], i)); res = []; out = [None] * len(w)
    for i in order:
        fit = [b for b in range(len(res)) if res[b] >= w[i]]
        if fit: b = min(fit, key=lambda b: (res[b], b)) if best_fit else fit[0]
        else: res.append(C); b = len(res) - 1
        res[b] -= w[i]; out[i] = b
    return out, len(res)
# (a) different assignment, same count (smallest N; exhaustive over N<=3 / C<7 at N=4 finds none)
assert pack(7, [5, 3, 3, 1], True) == ([0, 1, 1, 1], 2) and pack(7, [5, 3, 3, 1], False) == ([0, 1, 1, 0], 2)
# (b) BFD strictly better: 2 bins vs 3 bins
assert pack(13, [9, 5, 5, 3, 2, 2], True)[1] == 2 and pack(13, [9, 5, 5, 3, 2, 2], False)[1] == 3
# (c) FFD strictly better: 3 bins vs 2 bins
assert pack(16, [11, 6, 6, 3, 2, 2, 2], True)[1] == 3 and pack(16, [11, 6, 6, 3, 2, 2, 2], False)[1] == 2
print("KILL reproduced: BFD != FFD in assignment and in bin count (both directions)")
```
Output (last line): `KILL reproduced: BFD != FFD in assignment and in bin count (both directions)`

## Notes / what is true instead
Consequence: IS-BFD cannot be validated against, or replaced by, an FFD segment-tree implementation; neither heuristic dominates the other.
