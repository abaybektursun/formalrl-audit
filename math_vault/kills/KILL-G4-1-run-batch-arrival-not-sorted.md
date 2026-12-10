# KILL-G4-1 — intervals pushed into one residual bucket during one run do not arrive in increasing `lo`

**Statement attacked (G4-1).** "Within a residual bucket, intervals pushed during one run arrive in increasing
`lo` order, so per-run sorted batches need no merge" (the shortcut that would remove the `log D` heap factor of
THM-G2 claim 4).

**Counterexample.** `C = 27`, weights `(23, 22, 18, 6, 4, 2, 2, 2, 1)` (N = 9, D = 7). After the runs 23, 22, 18, 6, 4
the residuals are bin 0: 0, bin 1: 5, bin 2: 3. The run of weight 2 (3 items) serves the buckets in residual order:
bucket 3 first (bin 2 takes 1 item, `3 → 1`, push `lo = 2` into bucket 1), then bucket 5 (bin 1 takes 2 items,
`5 → 1`, push `lo = 1` into bucket 1). Bucket 1 receives `lo = 2` **then** `lo = 1` in the same run. Two source
buckets `r₁ < r₂` with `r₁ ≡ r₂ (mod w)` feed the same target bucket in the order of `r`, which is unrelated to
bin index. The weight-1 item must go to bin 1 (REF-BFD); a machine that keeps each run's batch in arrival order
(merging only across batches) sends it to bin 2. Smallest instance found by delta-debugging 70,000 random
instances; the arrival inversion alone already occurs at `C = 10`, weights `(8, 8, 5, 4, 1, 1, 1)` (into the dead
bucket 0).

```python
import heapq

def bfd_naive(ws, C):                                   # REF-BFD: (weight desc, index asc); min (res, bin)
    res, out = [], [0] * len(ws)
    for i in sorted(range(len(ws)), key=lambda i: (-ws[i], i)):
        fit = [(r, b) for b, r in enumerate(res) if r >= ws[i]]
        b = min(fit)[1] if fit else len(res)
        if not fit: res.append(C)
        res[b] -= ws[i]; out[i] = b
    return out, len(res)

def is_bfd(ws, C, policy):
    """IS-BFD state machine (Lemma 2). policy 'heap': per-bucket min-heap on lo (THM-G2).
    policy 'batches': per bucket a list of per-run batches kept in ARRIVAL order (claim G4-1: arrival is sorted),
    pop = smallest batch head (merge across batches, no sort inside a batch)."""
    order = sorted(range(len(ws)), key=lambda i: (-ws[i], i)); out = [0] * len(ws)
    hist = {}
    for v in ws: hist[v] = hist.get(v, 0) + 1
    B, p, pushes = {}, 0, []                             # B[r] = list of [run, [(lo, hi), ...]]
    def put(run, r, lo, hi):
        pushes.append((run, r, lo))
        bl = B.setdefault(r, [])
        if policy == "heap": bl.append([0, [(lo, hi)]]); bl.sort(key=lambda x: x[1][0] if x[1] else 1 << 60)
        elif bl and bl[-1][0] == run: bl[-1][1].append((lo, hi))
        else: bl.append([run, [(lo, hi)]])
    def nonempty(r): return any(x[1] for x in B.get(r, []))
    def head(r): return min((x for x in B[r] if x[1]), key=lambda x: x[1][0])
    nb = 0
    def emit(b, k):
        nonlocal p
        for _ in range(k): out[order[p]] = b; p += 1
    for run, w in enumerate(sorted(hist, reverse=True)):
        rem = hist[w]
        while rem:
            cand = [r for r in B if r >= w and nonempty(r)]
            if not cand: break
            r = min(cand); q, rm = divmod(r, w)
            while rem and nonempty(r):
                hb = head(r); lo, hi = hb[1][0]
                if (hi - lo) * q <= rem:
                    hb[1].pop(0); [emit(b, q) for b in range(lo, hi)]; rem -= (hi - lo) * q; put(run, rm, lo, hi)
                else:
                    f, k = divmod(rem, q); [emit(b, q) for b in range(lo, lo + f)]; emit(lo + f, k)
                    if f: put(run, rm, lo, lo + f)
                    if k: put(run, r - k * w, lo + f, lo + f + 1)
                    mid = lo + f + (k > 0)
                    if mid < hi: hb[1][0] = (mid, hi)
                    else: hb[1].pop(0)
                    rem = 0
        if rem:
            q, rm = divmod(C, w); f, k = divmod(rem, q)
            [emit(b, q) for b in range(nb, nb + f)]
            if f: put(run, rm, nb, nb + f); nb += f
            if k: emit(nb, k); put(run, C - k * w, nb, nb + 1); nb += 1
    return out, nb, pushes

C, ws = 27, [23, 22, 18, 6, 4, 2, 2, 2, 1]
ref = bfd_naive(ws, C)
heap_out, heap_nb, pushes = is_bfd(ws, C, "heap")
assert (heap_out, heap_nb) == ref                       # THM-G2 machine is exact
run2 = [(r, lo) for run, r, lo in pushes if run == 5]   # run of weight 2 (6th distinct weight)
assert run2 == [(1, 2), (1, 1)]                         # bucket 1 receives lo = 2 THEN lo = 1 in the same run
bat_out, bat_nb, _ = is_bfd(ws, C, "batches")
assert ref[0][8] == 1 and bat_out[8] == 2               # REF puts the weight-1 item in bin 1, batch variant in bin 2
assert bat_out != ref[0]
print("KILL-G4-1 reproduced: per-run arrival order is not lo order; unsorted batches give a wrong assignment")
```

**What is true instead.** A run's pushes into one bucket are a merge of up to `(#source buckets)` increasing
sequences (one per source residual `r ≡ r' mod w`; within one source bucket the pops, hence the pushes, are in
increasing `lo`). So a per-run batch is sorted only after a k-way merge over its source buckets, and it must still
be merged with the bucket's older intervals (kill G2-K1). Exactness needs an ordered structure per bucket (THM-G2's
min-heap), or an explicit merge whose cost must be charged.
