# KILL-G2-K3: Two weight runs cannot be swept in parallel on one snapshot and merged

*Status:* DRAFT kill, written by the coord-4 adversarial auditor (g-hunter). Reproduction verified (21 lines, 0.0s, exit 0).
*Definitions:* `notes/coord-4/SPEC.md`.

## False statement
Runs of two different weights can be processed in parallel against the same bucket snapshot and their placements merged (new bins renumbered by a prefix sum), giving the REF-BFD result.

## Counterexample
C = 10, weights 6, 3, 2. Sequential: 6 -> bin 0 (res 4), 3 -> bin 0 (res 1), 2 -> new bin 1. Parallel sweeps of the runs {3} and {2} on the snapshot after the 6 both choose bin 0: merged load 6+3+2 = 11 > 10 (infeasible packing). Without overflow: C = 10, weights 6, 4 from the empty snapshot: parallel opens two bins, sequential packs both items in bin 0.

## Reproduction (self-contained; paste into `python -`; source copy: `scratch/coord-4/g-hunter/kill_snippets/G2-K3.py`)
```python
def run(res, C, w, n):
    """L1 sweep of n items of weight w over residual list `res` (mutated). Returns the bin of each item."""
    out = []
    for r, b in sorted((r, b) for b, r in enumerate(res) if r >= w):
        k = min(r // w, n - len(out)); out += [b] * k; res[b] -= k * w
    while len(out) < n:
        k = min(C // w, n - len(out)); res.append(C - k * w); out += [len(res) - 1] * k
    return out
C = 10                                   # weights 6, 3, 2 (one item each)
# sequential (correct): state after the 6 is one bin with residual 4
st = [C - 6]; a = run(st, C, 3, 1); b = run(st, C, 2, 1)
assert (a, b, st) == ([0], [1], [1, 8])  # the 2 does NOT fit after the 3 -> second bin
# "parallel": runs of weight 3 and weight 2 both sweep the SAME snapshot, placements are then merged
snap = [C - 6]; pa = run(list(snap), C, 3, 1); pb = run(list(snap), C, 2, 1)
load0 = 6 + 3 * pa.count(0) + 2 * pb.count(0)
assert (pa, pb) == ([0], [0]) and load0 == 11 > C     # merged packing overfills bin 0: not even feasible
# even without overflow the result differs: C=10, weights 6,4 from the EMPTY snapshot (new bins renumbered by prefix sum)
e1 = run([], C, 6, 1); e2 = [x + 1 for x in run([], C, 4, 1)]   # parallel: 6 -> bin 0, 4 -> new bin 1
s = []; s1 = run(s, C, 6, 1); s2 = run(s, C, 4, 1)              # sequential: both in bin 0
assert (e1, e2) == ([0], [1]) and (s1, s2) == ([0], [0])
print("KILL reproduced: parallel run sweeps on one snapshot are wrong (overflow 11 > 10, or 2 bins instead of 1)")
```
Output (last line): `KILL reproduced: parallel run sweeps on one snapshot are wrong (overflow 11 > 10, or 2 bins instead of 1)`

## Notes / what is true instead
Only step (iii) of A1 (record expansion) is embarrassingly parallel. The record generation (ii) is inherently sequential in the weight order: sweep d+1 reads the buckets written by sweep d.
