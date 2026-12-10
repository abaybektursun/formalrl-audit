"""Bit-exact Best-Fit-Decreasing (BFD) for integer weights in {1..C}  --  drop-in (THM-G2).

Semantics (REF-BFD): items sorted by (weight desc, original index asc); each item goes to the bin with the
smallest residual >= weight, ties -> smallest bin index; otherwise a new bin (bins numbered in opening order).

Algorithm (IS-BFD): stable sort -> N-independent interval state machine over the (weight, multiplicity)
runs -> dependence-free O(N) expansion of T records, T <= min(N, D(D+1), D(2 log2(C+1) + 1)).

    bins, nbins = bfd(weights, C)                  # bin index per ORIGINAL item index
    recs, nbins = bfd_records(pairs, C)            # high-multiplicity form: [(w, n), ...] -> records
    nbins = bfd_bin_count(pairs, C)                # bin count only, no per-item work
    ok = float32_residuals_exact(weights, C)       # THM-G2 claim 7: may a binary32 kernel be used?

A record (w, off, lo, hi, q): sorted positions off .. off+(hi-lo)*q-1 go to bin lo + (p-off)//q.
Only numpy and the standard library are used.
"""
from __future__ import annotations

import bisect
import heapq
import math

import numpy as np

# Crossover guard (benchmarks/g2_bfd/RESULTS.md section 6): below it the O(C) counting-sort tables cost
# more than the items; use a comparison sort and never touch a length-C array.
SMALL_N_FACTOR = 4                 # use the comparison path iff SMALL_N_FACTOR * N < C
FLOAT32_P, E187_S = 24, 8          # binary32 significand bits, (1,8,7) significant bits
FLOAT32_N_HORIZON = (1 << FLOAT32_P) // ((1 << E187_S) - 1) + 1     # = 65794 (THM-G2 claim 7b, sharp)


def bfd_records(pairs, C: int):
    """(weight, multiplicity) pairs with distinct weights in 1..C (any order) -> (records, nbins).

    Interval state machine of THM-G2 Lemma 2: buckets[r] = min-heap of bin intervals (lo, hi) whose bins all
    have residual r; `keys` = sorted residuals with a non-empty bucket.  Cost O((T + D) log) with no per-item
    work, so astronomically large multiplicities are fine (Python ints)."""
    C = int(C)
    buckets: dict[int, list] = {}
    keys: list[int] = []
    recs, off, nbins = [], 0, 0
    for w, n in sorted(((int(a), int(b)) for a, b in pairs), reverse=True):
        if not (1 <= w <= C) or n < 0:
            raise ValueError("weights must lie in 1..C and multiplicities be >= 0")
        moved = []                                  # intervals leaving their bucket in this run
        while n > 0:
            i = bisect.bisect_left(keys, w)         # smallest residual >= w
            if i == len(keys):
                break
            r = keys[i]
            h, q = buckets[r], r // w
            while h and n > 0:
                lo, hi = heapq.heappop(h)
                if n >= (hi - lo) * q:              # full visit: every bin of the interval takes q items
                    recs.append((w, off, lo, hi, q))
                    off += (hi - lo) * q
                    n -= (hi - lo) * q
                    moved.append((r % w, lo, hi))
                else:                               # the run ends inside this interval
                    f, k = divmod(n, q)
                    if f:
                        recs.append((w, off, lo, lo + f, q))
                        off += f * q
                        moved.append((r % w, lo, lo + f))
                    if k:
                        recs.append((w, off, lo + f, lo + f + 1, k))
                        off += k
                        moved.append((r - k * w, lo + f, lo + f + 1))
                    rest = lo + f + (1 if k else 0)
                    if rest < hi:
                        heapq.heappush(h, (rest, hi))
                    n = 0
            if not h:
                del buckets[r]
                keys.pop(i)
        if n > 0:                                   # open new bins, floor(C/w) items each
            q = C // w
            f, k = divmod(n, q)
            if f:
                recs.append((w, off, nbins, nbins + f, q))
                off += f * q
                moved.append((C % w, nbins, nbins + f))
                nbins += f
            if k:
                recs.append((w, off, nbins, nbins + 1, k))
                off += k
                moved.append((C - k * w, nbins, nbins + 1))
                nbins += 1
        for r, lo, hi in moved:                     # re-insert after the run (they are infeasible for it)
            if r not in buckets:
                buckets[r] = []
                bisect.insort(keys, r)
            heapq.heappush(buckets[r], (lo, hi))
    return recs, nbins


def bfd_bin_count(pairs, C: int) -> int:
    """Number of bins BFD opens, from (weight, multiplicity) pairs alone."""
    return bfd_records(pairs, C)[1]


def _sorted_order_and_pairs(w: np.ndarray, C: int):
    """Stable descending order of the items and the (weight, count) pairs, descending."""
    if SMALL_N_FACTOR * w.size < C:                 # guard: never touch a length-C table
        vals, cnt = np.unique(w, return_counts=True)
        return np.argsort(-w, kind="stable"), list(zip(vals[::-1].tolist(), cnt[::-1].tolist()))
    hist = np.bincount(w, minlength=C + 1)          # O(N + C)
    key = (C - w).astype(np.uint16) if C < 65536 else C - w
    order = np.argsort(key, kind="stable")          # radix sort for 16-bit keys: O(N), ties by index
    nz = np.flatnonzero(hist)[::-1]
    return order, list(zip(nz.tolist(), hist[nz].tolist()))


def bfd(weights, C: int):
    """Bit-exact BFD.  Returns (bins, nbins): bins[i] = bin of ORIGINAL item i (int64)."""
    w = np.asarray(weights, dtype=np.int64).ravel()
    C = int(C)
    if w.size == 0:
        return np.empty(0, dtype=np.int64), 0
    if C < 1 or w.min() < 1 or w.max() > C:
        raise ValueError("weights must be integers in 1..C")
    order, pairs = _sorted_order_and_pairs(w, C)
    recs, nbins = bfd_records(pairs, C)
    rec = np.asarray(recs, dtype=np.int64).reshape(-1, 5)
    cnt = (rec[:, 3] - rec[:, 2]) * rec[:, 4]
    rid = np.repeat(np.arange(rec.shape[0]), cnt)   # record of every sorted position
    p = np.arange(w.size, dtype=np.int64)
    bins = np.empty(w.size, dtype=np.int64)
    bins[order] = rec[rid, 2] + (p - rec[rid, 1]) // rec[rid, 4]
    return bins, nbins


def float32_residuals_exact(weights, C, s_bits: int = E187_S, p_bits: int = FLOAT32_P) -> bool:
    """True if a kernel keeping residuals in a p-bit RN float (binary32 by default) is guaranteed to give the
    exact BFD assignment for these s-bit weights (THM-G2 claim 7): C <= 2^p * g' or N <= floor(2^p/(2^s-1)) + 1,
    with g' the largest power of two dividing C and every weight.  Inputs: binary32-representable floats."""
    w = np.asarray(weights, dtype=np.float64).ravel()
    C = float(C)
    if w.size == 0:
        return True
    if float(np.float32(C)) != C or np.any(w.astype(np.float32) != w) or w.max() > C or w.min() <= 0:
        return False
    if w.size <= (1 << p_bits) // ((1 << s_bits) - 1) + 1:
        return True
    g = min(_lsb(v) for v in set(np.unique(w).tolist()) | {C})
    return C <= (2.0 ** p_bits) * g


def _lsb(x: float) -> float:
    """Largest power of two dividing the positive float x."""
    m, e = math.frexp(x)
    M = int(m * (1 << 53))
    return math.ldexp(1.0, e - 53 + (M & -M).bit_length() - 1)
