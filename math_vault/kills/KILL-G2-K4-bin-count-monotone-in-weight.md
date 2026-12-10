# KILL-G2-K4: BFD bin count is not monotone in a single weight

*Status:* DRAFT kill, written by the coord-4 adversarial auditor (g-hunter). Reproduction verified (15 lines, 0.0s, exit 0).
*Definitions:* `notes/coord-4/SPEC.md`.

## False statement
The number of bins used by BFD is monotone non-decreasing when one item's weight is increased by 1.

## Counterexample
C = 27, w = [18,18,10,9,7,6,5,4,3] (sum 80): BFD uses 4 bins. Increase the 9 to 10 (sum 81 = 3*27): BFD uses 3 bins (a perfect packing). Second instance: C = 39, w = [26,25,15,14,10,9,6,6,4]: 4 bins; 25 -> 26: 3 bins.

## Reproduction (self-contained; paste into `python -`; source copy: `scratch/coord-4/g-hunter/kill_snippets/G2-K4.py`)
```python
def bfd_bins(C, w):
    res = []
    for x in sorted(w, reverse=True):
        fit = [b for b in range(len(res)) if res[b] >= x]
        if fit: b = min(fit, key=lambda b: (res[b], b))
        else: res.append(C); b = len(res) - 1
        res[b] -= x
    return len(res)
C = 27
w = [18, 18, 10, 9, 7, 6, 5, 4, 3]       # sum 80 -> BFD uses 4 bins (3 would suffice: 81 >= 80)
w_up = [18, 18, 10, 10, 7, 6, 5, 4, 3]   # ONE item heavier by 1 (9 -> 10), sum 81 = 3*27
assert bfd_bins(C, w) == 4 and bfd_bins(C, w_up) == 3
C2 = 39; v = [26, 25, 15, 14, 10, 9, 6, 6, 4]; v_up = [26, 26, 15, 14, 10, 9, 6, 6, 4]
assert bfd_bins(C2, v) == 4 and bfd_bins(C2, v_up) == 3
print("KILL reproduced: increasing one weight by 1 DEcreases the BFD bin count 4 -> 3")
```
Output (last line): `KILL reproduced: increasing one weight by 1 DEcreases the BFD bin count 4 -> 3`

## Notes / what is true instead
No such anomaly exists for N <= 9 with C <= 16 (exhaustive, all multisets and all single +1 perturbations), and none was found for 6 <= N <= 8, 17 <= C <= 48 in 4*10^6 random trials; N = 9, C = 27 is the smallest FOUND, not proven minimal. Consequence: bin count cannot be used as a monotone oracle in a binary search / sensitivity argument over weights.
