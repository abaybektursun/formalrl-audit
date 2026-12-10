# KILL-G4-2 — the min-`lo` popped from a residual bucket is not monotone over time; monotone bucket queues fail

**Statement attacked (G4-2).** "A bucket queue keyed by bin index with monotone pops (Dial / radix-heap style:
every insert has key ≥ the last extracted key) is valid for each residual bucket."

**Counterexample.** `C = 22`, weights `(18, 15, 5, 2, 2, 1)`. Runs 18 and 15 open bins 0 (res 4) and 1 (res 7). Run 5:
bin 1 → res 2 (bucket 2 = {1}). Run 2 (2 items): bucket 2 pops `lo = 1` (bin 1 → 0), then bucket 4: bin 0 takes 1
item, `4 → 2`, and is pushed into bucket 2 with `lo = 0 < 1` = the last key extracted from bucket 2. Run 1 must pop
`lo = 0` from bucket 2. The required pop sequence of bucket 2 is `1, 0`: **no** queue with monotone pops can produce
REF-BFD's output (`bins = [0, 1, 1, 1, 0, 0]`, 2 bins). A cursor-based monotone bucket queue does not see bin 0,
reports bucket 2 empty and opens a third bin. Pop-order decreases were found in a 40,000-instance fuzz, smallest
here after delta-debugging.

```python
import heapq

def bfd_naive(ws, C):
    res, out = [], [0] * len(ws)
    for i in sorted(range(len(ws)), key=lambda i: (-ws[i], i)):
        fit = [(r, b) for b, r in enumerate(res) if r >= ws[i]]
        b = min(fit)[1] if fit else len(res)
        if not fit: res.append(C)
        res[b] -= ws[i]; out[i] = b
    return out, len(res)

def is_bfd(ws, C, monotone):
    """IS-BFD (Lemma 2) with per-bucket queues keyed by lo. monotone=True: Dial/radix-style bucket queue with a
    per-bucket cursor that never moves backwards (pop = smallest lo >= cursor; keys below the cursor are not seen)."""
    order = sorted(range(len(ws)), key=lambda i: (-ws[i], i)); out = [0] * len(ws)
    hist = {}
    for v in ws: hist[v] = hist.get(v, 0) + 1
    B, cur, pops, p, nb = {}, {}, [], 0, 0
    def put(r, lo, hi): heapq.heappush(B.setdefault(r, []), (lo, hi))
    def live(r): return [x for x in B.get(r, []) if not monotone or x[0] >= cur.get(r, -1)]
    def emit(b, k):
        nonlocal p
        for _ in range(k): out[order[p]] = b; p += 1
    for w in sorted(hist, reverse=True):
        rem = hist[w]
        while rem:
            cand = [r for r in B if r >= w and live(r)]
            if not cand: break
            r = min(cand); q, rm = divmod(r, w)
            while rem and live(r):
                lo, hi = min(live(r)); B[r].remove((lo, hi)); heapq.heapify(B[r])
                pops.append((r, lo)); cur[r] = lo
                if (hi - lo) * q <= rem:
                    [emit(b, q) for b in range(lo, hi)]; rem -= (hi - lo) * q; put(rm, lo, hi)
                else:
                    f, k = divmod(rem, q); [emit(b, q) for b in range(lo, lo + f)]; emit(lo + f, k)
                    if f: put(rm, lo, lo + f)
                    if k: put(r - k * w, lo + f, lo + f + 1)
                    if lo + f + (k > 0) < hi: put(r, lo + f + (k > 0), hi)
                    rem = 0
        if rem:
            q, rm = divmod(C, w); f, k = divmod(rem, q)
            [emit(b, q) for b in range(nb, nb + f)]
            if f: put(rm, nb, nb + f); nb += f
            if k: emit(nb, k); put(C - k * w, nb, nb + 1); nb += 1
    return out, nb, pops

C, ws = 22, [18, 15, 5, 2, 2, 1]
ref = bfd_naive(ws, C)
out, nb, pops = is_bfd(ws, C, monotone=False)
assert (out, nb) == ref == ([0, 1, 1, 1, 0, 0], 2)
assert [lo for r, lo in pops if r == 2] == [1, 0]        # bucket 2 must serve lo = 1, later lo = 0: not monotone
mout, mnb, _ = is_bfd(ws, C, monotone=True)
assert mnb == 3 and mout[5] == 2                         # monotone bucket queue misses bin 0, opens a 3rd bin
print("KILL-G4-2 reproduced: required pop sequence of bucket 2 is 1, 0; a monotone bucket queue opens an extra bin")
```

**What is true instead.** Keys entering bucket `r'` come from buckets `r ≥ w > r'`, at times unrelated to the
bucket's own pops, so the per-bucket key sequence is arbitrary up to the interval invariant. What *is* monotone:
(i) within a single visit of a bucket inside one run, pops are increasing in `lo` (the heap minimum, then the
untouched suffix `mid > lo`); (ii) new-bin intervals always carry `lo = B`, larger than every existing key. A
radix/monotone structure may only be used per (bucket, run) segment. Removing the `log D` factor needs a non-monotone integer-key structure per bucket (e.g. a van Emde Boas /
y-fast trie over bin indices, `O(log log B)` per operation), not a monotone queue; that option is untested here.
