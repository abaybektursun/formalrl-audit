# KILL-G2-K5: binary32 residual arithmetic is not bit-exact BFD once C > 2^24 * 2^(e_min-7) (and N >= 65795)

*Status:* DRAFT kill, written by the coord-4 adversarial auditor (g-hunter). Reproduction verified (23 lines, 0.2s, exit 0).
*Definitions:* `notes/coord-4/SPEC.md`.

## False statement
BFD run in binary32 (residuals updated by float32 subtraction) on weights that are (1,8,7)-format numbers and a float32 capacity always yields the exact BFD assignment.

## Counterexample
e_min = 7 (g = 2^(e_min-7) = 1), C = 2^24 + 256 = 16777472, weights 255 x 65793, 129, 128 (N = 65795, sum = C). Exact BFD: one bin, perfectly full. binary32: the FIRST residual 2^24 + 1 is not representable and rounds (ties-to-even) to 2^24; every later subtraction is exact, the residual stays 1 too small, and the final item of weight 128 sees residual 127 -> a second bin is opened. binary64 is exact on this instance.

## Reproduction (self-contained; paste into `python -`; source copy: `scratch/coord-4/g-hunter/kill_snippets/G2-K5.py`)
```python
import numpy as np
def bfd_bins(C, ws, sub):
    res = []
    for w in ws:                                   # ws already sorted descending
        fit = [b for b in range(len(res)) if res[b] >= w]
        if fit: b = min(fit, key=lambda b: (res[b], b))
        else: res.append(C); b = len(res) - 1
        res[b] = sub(res[b], w)
    return len(res), res
ws = [255] * 65793 + [129, 128]                    # every weight has <= 8 significant bits: exact in (1,8,7); e_min = 7, g = 2^0
Cint = 2 ** 24 + 256                               # float32-representable capacity with C/g = 2^24 + 256 > 2^24
assert sum(ws) == Cint and float(np.float32(Cint)) == Cint
exact = bfd_bins(Cint, ws, lambda r, w: r - w)
f32 = bfd_bins(np.float32(Cint), [np.float32(x) for x in ws], lambda r, w: np.float32(r - w))
f64 = bfd_bins(np.float64(Cint), [np.float64(x) for x in ws], lambda r, w: r - w)
assert exact == (1, [0])                           # perfect fit, one bin
assert f64[0] == 1                                 # binary64 is exact here (needs C/g > 2^53 to fail)
assert f32[0] == 2                                 # binary32 opens a second bin for the last item
# root cause: the very first residual 2^24+256-255 = 2^24+1 is not a binary32 number (ties-to-even -> 2^24)
assert float(np.float32(Cint) - np.float32(255)) == 2 ** 24
# boundary: C = 2^24 * g (and even C <= 2^24 g + 128 g) is still exact for a first subtraction
assert all(float(np.float32(2 ** 24 + 128) - np.float32(x)) == 2 ** 24 + 128 - x for x in range(128, 256))
print("KILL reproduced: N=65795, exact BFD 1 bin, float32 BFD 2 bins")
```
Output (last line): `KILL reproduced: N=65795, exact BFD 1 bin, float32 BFD 2 bins`

## Notes / what is true instead
Exactness conditions (auditor-derived; argument in notes/coord-4/audit_report.md item c): (A) C <= 2^24 * g with g = 2^(e_min-7) => every residual is an integer multiple of g below 2^24 g, hence representable, hence float32 BFD == exact BFD (the conjectured strict '<' can be relaxed to '<=', and even to C <= 2^24 g + w_min for the first subtraction). (B) independently of C: a divergence needs one bin to absorb more than 2^16 further items after the first rounding error, so N <= 65536 = 2^(24-8) is also safe; the precision analyst (g-precision) reports a proof of the SHARP horizon N <= floor(2^24/255) + 1 = 65794 for any binary32-representable C (statement C3, to appear in notes/coord-4/g1_precision_budget.md Part C; general form N <= floor(2^p/(2^s-1)) + 1 for s-bit weights and a p-bit accumulator; the auditor sanity-checked the key step - below 2^24*l the float residual falls by at most 255*l per item - but did not audit the full proof). Under that proof the instance above (N = 65795, also confirmed with g-precision's own bfd()) is the exact minimum; it matches the exhaustive minimum in scaled-down formats (8->2 bit weights, 24->4 bit accumulator: N_min = 7; 3/5 bits: N_min = 6). binary64: same statement with 2^53 (divergence needs N > 2^45). Fuzz: 1,684 instances under (A) and 3,028 instances violating (A) with N <= 60: zero divergences.
