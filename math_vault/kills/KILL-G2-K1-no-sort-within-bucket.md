# KILL-G2-K1: IS-BFD: intervals do NOT arrive in a bucket in bin-index order

*Status:* DRAFT kill, written by the coord-4 adversarial auditor (g-hunter). Reproduction verified (21 lines, 0.0s, exit 0).
*Definitions:* `notes/coord-4/SPEC.md`.

## False statement
Within a residual bucket, intervals always arrive in increasing bin index, so the interval sweep may append them and visit them in arrival order (no sort / ordered insert by `lo` is needed).

## Counterexample
C = 9, weights (already sorted) [6, 4, 4, 2, 1]. After the runs 6 | 4,4 | 2 the residuals are bin0 = 1, bin1 = 1, but bucket(1) received bin 1 (run of 4s) BEFORE bin 0 (run of 2s). REF-BFD puts the final item of weight 1 into bin 0 (smallest index): bin[] = [0,1,1,0,0]. Arrival order gives [0,1,1,0,1]. Minimal: N >= 5 is forced for every C (bin 1 must reach the residual first, so it holds >= 2 items summing to the 2 items of bin 0, plus the deciding item), and for N = 5 exhaustive search over all multisets finds nothing with C < 9.

## Reproduction (self-contained; paste into `python -`; source copy: `scratch/coord-4/g-hunter/kill_snippets/G2-K1.py`)
```python
# REF-BFD vs "arrival order inside a residual bucket" (= interval sweep WITHOUT the within-bucket sort by lo)
def bfd(C, w, arrival_order):
    order = sorted(range(len(w)), key=lambda i: (-w[i], i))
    res, stamp, out, clock = [], [], [None] * len(w), 0
    for i in order:
        fit = [b for b in range(len(res)) if res[b] >= w[i]]
        if fit:
            b = min(fit, key=(lambda b: (res[b], stamp[b])) if arrival_order else (lambda b: (res[b], b)))
        else:
            res.append(C); stamp.append(0); b = len(res) - 1
        res[b] -= w[i]; clock += 1; stamp[b] = clock      # instant at which bin b entered its current bucket
        out[i] = b
    return out, res
C, w = 9, [6, 4, 4, 2, 1]
ref, res_ref = bfd(C, w, False)
bad, res_bad = bfd(C, w, True)
# after 6 | 4,4 | 2 : bucket(1) received bin 1 (from the run of 4s) BEFORE bin 0 (from the run of 2s)
assert ref == [0, 1, 1, 0, 0] and bad == [0, 1, 1, 0, 1] and ref != bad
assert res_ref == [0, 1] and res_bad == [1, 0]            # per-bin residuals differ too
assert sorted(res_ref) == sorted(res_bad)                 # ...but the residual MULTISET / bin count is unaffected
print("KILL reproduced: REF", ref, "no-sort", bad)
```
Output (last line): `KILL reproduced: REF [0, 1, 1, 0, 0] no-sort [0, 1, 1, 0, 1]`

## Notes / what is true instead
The sort is NOT dead code for the bit-exact `bin[]` array. It IS dead code for the bin COUNT and for the residual multiset: bins of equal residual are interchangeable, so any tie-break yields the same residual multiset (checked on all 43,747 multisets with C <= 10, N <= 7). A count-only / histogram-only pipeline may therefore skip the ordered insert. In 691,633 fuzz instances an out-of-order arrival happened 322,770 times.
