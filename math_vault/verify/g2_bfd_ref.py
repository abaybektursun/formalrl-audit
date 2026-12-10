"""
G2 reference implementations: bit-exact Best-Fit-Decreasing (BFD) with integer weights in {1..C}.

Definitions follow notes/coord-4/SPEC.md, section G2.

REF-BFD.  Items are processed in the order sorted by (weight descending, original index ascending).
Bins are numbered 0, 1, 2, ... in opening order and start with residual C.  An item of weight w goes to
the bin minimising res[b] subject to res[b] >= w, ties broken by the smallest b; if no bin fits, a new bin
is opened.  Output: bins[i] for every ORIGINAL index i, plus the number of bins.

Four independent implementations of the same map (all must return identical arrays):

    bfd_naive            literal definition, O(N * nbins)                     ground truth, small N
    bfd_tree             segment tree over residuals + per-residual heaps     O(N log C + N log N)
    bfd_l1_sweep         lemma L1 only (run sweep, per-bin, no intervals)     isolates L1 from L2
    bfd_interval_sweep   IS-BFD = algorithm A1 (L1 + L2)                      O(N + C + T log T)

plus
    counting_sort_desc            step (i) of A1
    interval_sweep_records        step (ii) of A1: histogram -> records (never touches the items)
    expand_records                step (iii) of A1: records -> per-item assignment
    bfd_bin_count_from_histogram  bin count from the weight histogram alone
    record_bound                  the L3 bound  min(N, 2 D (ceil(log2(C+1)) + 1))

A record is the tuple (w, off, lo, hi, q): the (hi - lo) * q consecutive sorted positions
off, off+1, ... all carry weight w, and sorted position p goes to bin  lo + (p - off) // q.
(A "partial" bin that receives only k < floor(r/w) items is the record (w, off, b, b+1, k).)

No side effects at import.  Only numpy and the standard library are used.
"""
from __future__ import annotations

import heapq
from bisect import bisect_left, insort

import numpy as np

__all__ = [
    "bfd_naive",
    "bfd_tree",
    "bfd_l1_sweep",
    "bfd_interval_sweep",
    "bfd_bin_count_from_histogram",
    "interval_sweep_records",
    "expand_records",
    "counting_sort_desc",
    "record_bound",
]


# ----------------------------------------------------------------------------------------------
# helpers
# ----------------------------------------------------------------------------------------------
def _as_weights(weights, C: int) -> np.ndarray:
    C = int(C)
    if C < 1:
        raise ValueError("capacity C must be >= 1")
    w = np.asarray(weights)
    if w.size == 0:
        return np.zeros(0, dtype=np.int64)
    if w.ndim != 1:
        raise ValueError("weights must be one-dimensional")
    if not np.issubdtype(w.dtype, np.integer):
        raise TypeError("weights must be integers")
    w = w.astype(np.int64, copy=False)
    if int(w.min()) < 1 or int(w.max()) > C:
        raise ValueError("weights must lie in {1..C}")
    return w


def counting_sort_desc(weights, C: int):
    """Step (i) of A1: stable counting sort by weight, descending.

    Returns (order, hist) where hist[v] is the multiplicity of weight v (length C+1, hist[0] == 0) and
    order[p] is the original index of the item at sorted position p, the sort key being
    (weight descending, original index ascending).

    start[v] = #items with weight > v is the first sorted position of the run of weight v, and the j-th
    item of weight v in index order lands at start[v] + j.  That permutation is unique, so it is obtained
    here with numpy's stable argsort; `_counting_sort_desc_literal` is the two-pass scatter loop that the
    C++ code runs, and the two are asserted equal in the fuzz tests.
    """
    w = _as_weights(weights, C)
    hist = np.bincount(w, minlength=C + 1).astype(np.int64)
    order = np.argsort(-w, kind="stable").astype(np.int64)
    return order, hist


def _counting_sort_desc_literal(weights, C: int):
    """The literal O(N + C) two-pass counting sort (pure Python loops; use for small N only)."""
    w = _as_weights(weights, C)
    N = len(w)
    hist = [0] * (C + 1)
    for v in w:
        hist[v] += 1
    start = [0] * (C + 2)
    run = 0
    for v in range(C, 0, -1):          # descending weights
        start[v] = run
        run += hist[v]
    order = np.empty(N, dtype=np.int64)
    for i in range(N):                 # ascending index => stable
        v = int(w[i])
        order[start[v]] = i
        start[v] += 1
    return order, np.asarray(hist, dtype=np.int64)


def record_bound(N: int, D: int, C: int) -> int:
    """L3 bound on the number of records: min(N, 2 D (ceil(log2(C+1)) + 1))."""
    ceil_log2 = int(C).bit_length()    # == ceil(log2(C+1)) for C >= 1
    return min(int(N), 2 * int(D) * (ceil_log2 + 1))


# ----------------------------------------------------------------------------------------------
# REF-BFD, literal
# ----------------------------------------------------------------------------------------------
def bfd_naive(weights, C: int):
    """Literal REF-BFD: for every item scan all open bins.  O(N * nbins).  Ground truth."""
    w = _as_weights(weights, C)
    N = len(w)
    order = sorted(range(N), key=lambda i: (-int(w[i]), i))
    res = []                                   # res[b] = residual capacity of bin b
    bins = np.empty(N, dtype=np.int64)
    for i in order:
        wi = int(w[i])
        best = -1
        for b, r in enumerate(res):
            # strict '<' keeps the smallest bin index among equal residuals
            if r >= wi and (best < 0 or r < res[best]):
                best = b
        if best < 0:
            res.append(C)
            best = len(res) - 1
        res[best] -= wi
        bins[i] = best
    return bins, len(res)


# ----------------------------------------------------------------------------------------------
# REF-BFD, O(N log C): segment tree over residual values + per-residual min-heap of bin indices
# ----------------------------------------------------------------------------------------------
def bfd_tree(weights, C: int):
    """Exact BFD in O(N log C + N log N).

    cnt[] is a segment tree over residual values 0..C counting the open bins of each residual; the query
    "smallest residual >= w that has a bin" is a leftmost-non-empty-leaf descent; heaps[r] is a min-heap
    of the bin indices with residual r, which realises the smallest-bin tie-break.
    """
    w = _as_weights(weights, C)
    N = len(w)
    order = np.argsort(-w, kind="stable")
    size = 1
    while size < C + 1:
        size *= 2
    cnt = [0] * (2 * size)
    heaps = {}

    def add(r, b):
        heapq.heappush(heaps.setdefault(r, []), b)
        i = r + size
        while i:
            cnt[i] += 1
            i >>= 1

    def pop_min(r):
        b = heapq.heappop(heaps[r])
        i = r + size
        while i:
            cnt[i] -= 1
            i >>= 1
        return b

    def first_at_least(x):
        """Smallest residual r >= x with at least one bin, or -1."""
        i = x + size
        if cnt[i]:
            return x
        while i > 1:
            if (i & 1) == 0 and cnt[i + 1]:    # left child whose right sibling is non-empty
                i += 1
                break
            i >>= 1
        else:
            return -1
        while i < size:
            i = 2 * i if cnt[2 * i] else 2 * i + 1
        return i - size

    bins = np.empty(N, dtype=np.int64)
    nbins = 0
    for i in order.tolist():
        wi = int(w[i])
        r = first_at_least(wi)
        if r < 0:
            b = nbins
            nbins += 1
            r = C
        else:
            b = pop_min(r)
        add(r - wi, b)
        bins[i] = b
    return bins, nbins


# ----------------------------------------------------------------------------------------------
# Lemma L1 alone: run sweep on individual bins (no interval compression)
# ----------------------------------------------------------------------------------------------
def bfd_l1_sweep(weights, C: int):
    """BFD computed run by run exactly as lemma L1 states it, on individual bins.

    For the run of weight w (n items, in original-index order): enumerate the bins with residual >= w in
    (residual ascending, bin index ascending) order AS THEY STAND AT THE START OF THE RUN; a bin of residual
    r takes the next floor(r/w) items (fewer if the run ends inside it); if the bins run out, new bins take
    floor(C/w) items each.  O(sum over runs of nbins log nbins): a test vehicle, not an algorithm.
    """
    w = _as_weights(weights, C)
    N = len(w)
    order, hist = counting_sort_desc(w, C)
    res = []
    bins = np.empty(N, dtype=np.int64)
    p = 0                                             # next sorted position
    for wv in range(C, 0, -1):
        n = int(hist[wv])
        if n == 0:
            continue
        end = p + n
        for r, b in sorted((r, b) for b, r in enumerate(res) if r >= wv):
            if p == end:
                break
            k = min(r // wv, end - p)
            bins[order[p:p + k]] = b
            res[b] = r - k * wv
            p += k
        while p < end:
            k = min(C // wv, end - p)
            bins[order[p:p + k]] = len(res)
            res.append(C - k * wv)
            p += k
    return bins, len(res)


# ----------------------------------------------------------------------------------------------
# IS-BFD step (ii): the interval state machine.  Input: the histogram only.
# ----------------------------------------------------------------------------------------------
def interval_sweep_records(hist, C: int, return_state: bool = False):
    """Interval-sweep state machine (A1 step ii).  Never looks at individual items.

    State: buckets[r] = min-heap (keyed by lo) of disjoint intervals [lo, hi) of consecutive bin indices,
    all of whose bins have residual r;  keys = sorted list of the residuals with a non-empty bucket (the
    successor structure; a hierarchical bitmap in the C++ code).

    Returns (records, nbins, counters) and, with return_state=True, additionally the final
    {residual: sorted list of (lo, hi)} mapping.

    counters:
      T_records             number of records emitted (= len(records))
      D                     number of distinct weights (= number of sweeps)
      interval_visits_full  whole intervals consumed by a sweep and moved from bucket r to bucket r mod w
      splits                sweeps that ended strictly inside an interval (<= 1 per sweep)
      new_intervals         net number of intervals created (split pieces + new-bin intervals)
      succ_queries          successor queries "smallest non-empty residual >= x"
      max_new_intervals_per_sweep, max_records_per_sweep, max_alive_intervals, N
    """
    C = int(C)
    if C < 1:
        raise ValueError("capacity C must be >= 1")
    hist = np.asarray(hist)
    if hist.ndim != 1 or len(hist) > C + 1:
        raise ValueError("hist must be 1-D with at most C+1 entries (hist[v] = multiplicity of weight v)")
    if len(hist) < C + 1:                        # e.g. np.bincount without minlength
        hist = np.concatenate([hist, np.zeros(C + 1 - len(hist), dtype=hist.dtype)])
    if int(hist[0]) != 0 or (hist < 0).any():
        raise ValueError("hist[0] must be 0 and all multiplicities non-negative")

    buckets = {}                 # residual -> heap of (lo, hi)
    keys = []                    # sorted residuals with non-empty bucket
    records = []
    ctr = dict(T_records=0, D=0, interval_visits_full=0, splits=0, new_intervals=0, succ_queries=0,
               max_new_intervals_per_sweep=0, max_records_per_sweep=0, max_alive_intervals=0, N=0)
    alive = 0                    # number of intervals currently stored
    nbins = 0
    off = 0                      # sorted position of the next unplaced item

    def put(r, lo, hi):
        heap = buckets.get(r)
        if heap is None:
            buckets[r] = [(lo, hi)]
            insort(keys, r)
        else:
            heapq.heappush(heap, (lo, hi))

    for w in range(C, 0, -1):                    # sweeps: distinct weights, descending
        rem = int(hist[w])                       # items of this run still to place
        if rem == 0:
            continue
        ctr["D"] += 1
        rec0, alive0 = len(records), alive

        # (a) existing bins with residual >= w, residual ascending, bin index ascending
        x = w
        while rem > 0:
            j = bisect_left(keys, x)             # successor query
            ctr["succ_queries"] += 1
            if j == len(keys):
                break
            r = keys[j]
            q, rm = divmod(r, w)                 # every bin of this bucket takes q items, ends at r mod w
            heap = buckets[r]
            while rem > 0 and heap:
                lo, hi = heap[0]
                cap = (hi - lo) * q
                if cap <= rem:                   # full visit: the whole interval moves to bucket r mod w
                    heapq.heappop(heap)
                    records.append((w, off, lo, hi, q))
                    off += cap
                    rem -= cap
                    put(rm, lo, hi)              # rm < w <= r: never re-visited by this sweep
                    ctr["interval_visits_full"] += 1
                else:                            # the run ends inside this interval: split in <= 3 pieces
                    f, k = divmod(rem, q)        # f bins completely filled, then one bin with k < q items
                    if f:
                        records.append((w, off, lo, lo + f, q))
                        off += f * q
                        put(rm, lo, lo + f)
                        alive += 1
                    if k:
                        records.append((w, off, lo + f, lo + f + 1, k))
                        off += k
                        put(r - k * w, lo + f, lo + f + 1)   # residual r - k w >= w: stays >= w
                        alive += 1
                    mid = lo + f + (1 if k else 0)
                    if mid < hi:                 # untouched suffix stays in bucket r, still its minimum
                        heapq.heapreplace(heap, (mid, hi))
                    else:                        # (only when k > 0 and the partial bin was the last one)
                        heapq.heappop(heap)
                        alive -= 1
                    rem = 0
                    ctr["splits"] += 1
            if not heap:                         # bucket emptied
                del buckets[r]
                keys.pop(bisect_left(keys, r))
            x = r + 1

        # (b) bins exhausted: open new bins, floor(C/w) items each, the last one possibly fewer
        if rem > 0:
            q, rm = divmod(C, w)
            f, k = divmod(rem, q)
            if f:
                records.append((w, off, nbins, nbins + f, q))
                off += f * q
                put(rm, nbins, nbins + f)
                nbins += f
                alive += 1
            if k:
                records.append((w, off, nbins, nbins + 1, k))
                off += k
                put(C - k * w, nbins, nbins + 1)
                nbins += 1
                alive += 1

        ctr["max_new_intervals_per_sweep"] = max(ctr["max_new_intervals_per_sweep"], alive - alive0)
        ctr["new_intervals"] += alive - alive0
        ctr["max_records_per_sweep"] = max(ctr["max_records_per_sweep"], len(records) - rec0)
        ctr["max_alive_intervals"] = max(ctr["max_alive_intervals"], alive)

    ctr["T_records"] = len(records)
    ctr["N"] = off
    if return_state:
        state = {r: sorted(h) for r, h in buckets.items()}
        return records, nbins, ctr, state
    return records, nbins, ctr


# ----------------------------------------------------------------------------------------------
# IS-BFD step (iii): expansion
# ----------------------------------------------------------------------------------------------
def expand_records(records, order, N: int) -> np.ndarray:
    """Records -> per-item assignment.  Sorted position p of record (w, off, lo, hi, q) goes to bin
    lo + (p - off) // q; `order[p]` is the original index of sorted position p.  O(N + T)."""
    N = int(N)
    bins = np.empty(N, dtype=np.int64)
    if N == 0:
        return bins
    rec = np.asarray(records, dtype=np.int64).reshape(-1, 5)
    off, lo, hi, q = rec[:, 1], rec[:, 2], rec[:, 3], rec[:, 4]
    cnt = (hi - lo) * q
    if int(cnt.sum()) != N or (cnt <= 0).any() or not np.array_equal(off, np.cumsum(cnt) - cnt):
        raise ValueError("records do not tile the sorted positions 0..N-1")
    rid = np.repeat(np.arange(len(rec)), cnt)            # record id of every sorted position
    p = np.arange(N, dtype=np.int64)
    bins[np.asarray(order, dtype=np.int64)] = lo[rid] + (p - off[rid]) // q[rid]
    return bins


# ----------------------------------------------------------------------------------------------
# IS-BFD (A1) and the histogram-only bin count
# ----------------------------------------------------------------------------------------------
def bfd_interval_sweep(weights, C: int, return_records: bool = False):
    """IS-BFD, algorithm A1: (i) stable counting sort, (ii) interval state machine, (iii) expansion.

    Returns (bins, nbins); with return_records=True returns (bins, nbins, records, counters).
    """
    w = _as_weights(weights, C)
    order, hist = counting_sort_desc(w, C)
    records, nbins, counters = interval_sweep_records(hist, C)
    bins = expand_records(records, order, len(w))
    if return_records:
        return bins, nbins, records, counters
    return bins, nbins


def bfd_bin_count_from_histogram(hist, C: int) -> int:
    """Number of bins BFD opens, from the weight histogram alone (hist[v] = multiplicity of weight v,
    length C+1).  O(C + T log T) with T <= 2 D (ceil(log2(C+1)) + 1) records; no per-item work."""
    _, nbins, _ = interval_sweep_records(hist, C)
    return nbins
