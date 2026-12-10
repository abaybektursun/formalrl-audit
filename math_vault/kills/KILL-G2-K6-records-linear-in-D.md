# KILL-G2-K6: Record count T is not O(D) and not <= D*log2(C+1): the factor 2 and the log C in L3 are both necessary

*Status:* DRAFT kill, written by the coord-4 adversarial auditor (g-hunter). Reproduction verified (38 lines, 0.0s, exit 0).
*Definitions:* `notes/coord-4/SPEC.md`.

## False statement
The number of interval-sweep records satisfies T <= D * log2(C+1) (or T = O(D), or T = O(D log C / log D)).

## Counterexample
(1) C = 64, D = 11, (weight, multiplicity) = (29,7),(26,578),(25,34),(24,1094),(23,10),(22,10),(11,1007),(10,2743),(5,1045),(3,1688),(1,2361): T = 76 > 11*log2(65) = 66.2. (2) Family: W = floor(C/3); creation runs (W+J, 3), (W+j, 4) for j = J-1..1 (each leaves TWO bins with distinct residuals in a band of width 2J just below C-2W); then a halving chain h_1 > h_2 > ... (h = floor(hi/2)+1 while h <= lo) with multiplicity 2J-1, each visiting all 2J-1 band intervals. Exactly T = 3J-1 + (2J-1)L records for D = J+L weights (verified for C = 2^10 .. 2^60). With a halving tail: C = 1024: D = 73, T = 829; C = 4096: D = 139, T = 2016; C = 32768: D = 206, T = 4039, i.e. T/(D log2(C+1)) = 1.135, 1.209, 1.307.

## Reproduction (self-contained; paste into `python -`; source copy: `scratch/coord-4/g-hunter/kill_snippets/G2-K6.py`)
```python
import bisect, math
def records(C, pairs):
    """canonical interval sweep (SPEC L2/A1, no merging): number of records T for (weight, multiplicity) runs"""
    B, nb, T = {}, 0, 0                                # B: residual -> sorted list of intervals (lo, hi)
    for w, n in pairs:
        add = []
        for r in sorted(x for x in B if x >= w):
            q, ivs = r // w, B[r]
            while ivs and n:
                lo, hi = ivs[0]; full = min(hi - lo, n // q); k = 0
                if full: add.append((r % w, lo, lo + full)); T += 1; n -= full * q
                if lo + full < hi and n: k = n; add.append((r - k * w, lo + full, lo + full + 1)); T += 1; n = 0
                cut = lo + full + (1 if k else 0)
                if cut < hi: ivs[0] = (cut, hi); break
                ivs.pop(0)
            if not ivs: del B[r]
            if not n: break
        if n:
            q = C // w; full, k = divmod(n, q)
            if full: add.append((C % w, nb, nb + full)); T += 1; nb += full
            if k: add.append((C - k * w, nb, nb + 1)); T += 1; nb += 1
        for r, lo, hi in add: bisect.insort(B.setdefault(r, []), (lo, hi))
    return T
def family(C, J):                                      # 2 band intervals per creation sweep, then a halving chain
    W = C // 3; pairs = [(W + J, 3)] + [(W + j, 4) for j in range(J - 1, 0, -1)]
    lo, hi, last = C - 2 * W - 2 * J, C - 2 * W - 2, W + 1
    while hi // 2 + 1 <= lo and hi // 2 + 1 < last:
        last = hi // 2 + 1; pairs.append((last, 2 * J - 1)); lo -= last; hi -= last
    h = min(last - 1, hi)
    while h >= 1: pairs.append((h, 2 * J - 1)); h //= 2
    return pairs
small = [(29, 7), (26, 578), (25, 34), (24, 1094), (23, 10), (22, 10), (11, 1007), (10, 2743), (5, 1045), (3, 1688), (1, 2361)]
assert records(64, small) == 76 > 11 * math.log2(65)             # C=64, D=11: T/D = 6.91 > log2(C+1) = 6.02
for C, J, T_expect in ((1024, 64, 829), (4096, 128, 2016), (32768, 192, 4039)):
    p = family(C, J); D = len(p); T = records(C, p)
    assert T == T_expect and D * math.log2(C + 1) < T <= 2 * D * (math.ceil(math.log2(C + 1)) + 1)
    print("C=%d D=%d T=%d  T/D=%.2f  T/(D log2(C+1))=%.3f" % (C, D, T, T / D, T / (D * math.log2(C + 1))))
print("KILL reproduced: T > D*log2(C+1); T/D grows ~ log C (11.4, 14.5, 19.6)")
```
Output (last line): `KILL reproduced: T > D*log2(C+1); T/D grows ~ log C (11.4, 14.5, 19.6)`

## Notes / what is true instead
The L3 bound T <= min(N, 2 D (ceil(log2(C+1)) + 1)) SURVIVES (never violated in 691,633 + 51,747 instances and in hill-climbing). The family shows it is tight up to a constant that tends to 1: T / (2D(ceil(log2(C+1))+1)) = 0.30, 0.39, 0.48, 0.57, 0.71, 0.77, 0.86 for C = 2^10, 2^12, 2^15, 2^20, 2^30, 2^40, 2^60 (L ~ log2(C/(12J)), so T/D -> 2 log2 C as J = polylog(C)). O(D log C / log D) is refuted only weakly: with J = log2 C the ratio T / (D log2 C / log2 D) is 4.07, 5.29, 6.48 at C = 2^15, 2^30, 2^60 (D = 29, 59, 119; T = 364, 1592, 6713; growing slowly, like log log C). A provable refinement to take the min with: T <= 2D(log2((C+1)/w_min) + 2) (intervals with residual < w_min are never revisited; held on 51,747 instances and under hill-climbing, max ratio 0.58).
