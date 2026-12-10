# THM-G4 — Phase-Split IS-BFD State Machine: Heap-Free, Successor-Query-Free, O(1) Amortised per Record, Bit-Exact

**Problem:** G4 (Track G, priority 1; follow-up of THM-G2/G8). **Coordinator:** math-swarm-4-combinatorial-unification.
**Sources:** `notes/coord-4/g4_notes.md`, `benchmarks/g4_machine/RESULTS.md` (g4-machine);
`notes/coord-4/literature/prior_art_w4_G4_H5.md`; kills `KILL-G4-1`, `KILL-G4-2` (w4-hunter).

**Drop-in:** `impl/g4_fast_machine.hpp` (198 lines), `impl/g4_fast_sort.hpp` (86), `impl/g4_fast_capi.cpp`, and the
wrapper `impl/g4_fast_bfd.py` (`records_from_histogram`, `bfd`). **Test:** `verify/test_thm_g4_fast_machine.py` (14 tests, about 3.3 s cold including both compiles):
* the kill instances;
* 3,000 small fuzz instances against the literal REF-BFD;
* records identical to G2 and to all G8 machine modes;
* the `auto` guard.

## 0. Result

The IS-BFD records of THM-G2 (bit-exact BFD with smallest-index tie-break) are produced in **O(T + D + C/64)** word
operations, i.e. **O(1) amortised per record**, with no heap and no successor query on the hot path. Together with
the O(N + C) counting sort and the O(N) expansion this is an **O(N + T + C)** bit-exact BFD. That is the bound asked
for in G4, which THM-G2 achieved only with an extra `log` factor.

## 1. The phase-split observation and the structure

Bucket `r` (bins with residual `r`) receives full-visit insertions only while the current run weight is `> r`, and
it is read only once the weight is `≤ r`. Weights strictly decrease, so each bucket is first **filled** (unordered,
never read) and then **drained** (read; the only insertions are single split pieces).

* **Filling buckets** hold up to 3 inline intervals, then lo-sorted batches in an append-only log.
* **One stack** holds every readable interval, sorted by `(r, lo)` with the minimum on top.
* **Transition** (the weight drops from `w′` to `w`): the non-empty filling buckets with `r ∈ [w, w′)` are found
  with a flat bitmap and processed in descending `r`. Each is **sorted once** by `lo` and pushed so that its smallest
  `lo` is on top. The sort adapts to the bucket's shape:
  * a sorting network for at most 3 intervals;
  * a reversed copy for one batch;
  * a branchless merge for 2 runs;
  * insertion sort for `m ≤ 32`;
  * Huffman-ordered branchless merges for up to 48 runs, so geometric run sizes cost `O(m)`;
  * an 11-bit LSD radix sort otherwise.
* **Run:** pop from the top. A full visit costs one pop, one record and one log append. A split leaves the
  remainder on top and pushes the partial bin above it. New bins open only when the stack is empty.

Within a run, arrivals are **not** sorted (kill G4-1), and pops from a bucket are **not** monotone over time (kill
G4-2). The sort at the transition is therefore necessary; no monotone queue suffices.

## 2. Theorem (records identical to THM-G2/G8)

**Invariant.** After the transition at the start of run `w`, the stack holds exactly the live intervals with
residual `≥ w`, sorted by `(r, lo)`, and the filling buckets hold exactly those with residual `< w`.

*Proof sketch* (note §2):
* Transitions push larger `r` first, each in descending `lo`, so the stack stays sorted.
* A pop returns the `(r, lo)`-minimum interval with residual `≥ w`. That is exactly THM-G2's `succ(w)` + pop-min,
  and it is unique because the intervals are disjoint.
* Full visits and filled pieces go to residuals `< w`, i.e. into filling buckets.
* The partial piece has residual in `[w, r)`. Every key there has already been popped, so pushing it on top keeps
  the order.
* The visit sequence and the arithmetic (`q = ⌊r/w⌋`, `f`, `k`) are those of G2/G8, so the records and run
  boundaries are identical. ∎

**Complexity.**
* Each record costs O(1) stack work.
* Each interval is sorted once per drain phase, by the adaptive sort, at O(1) amortised per interval: the Huffman
  merge cost is bounded by the entropy of the batch sizes, which is at most the number of batches, and is
  amortised over the records that created them.
* The bitmap scans cost `C/64` words in total.

So the total is `O(T + D + C/64)`.

## 3. Measured (single-threaded machine time, shared Xeon; ratios ±10%)

Machine speed-up over G8's default machine:

| distribution | N = 10^5 | 10^6 | 5·10^6 |
|---|---|---|---|
| adv_dense (T ≈ 131k) | 1.69× | **1.52×** (1.655 → 1.090 ms) | 1.47× |
| zipf | 1.21× | 1.12× | 1.12× |
| uniform C/4..C/2 | 1.53× | 1.52× | 1.52× |
| uniform 1..C/2 | 1.21× | 1.16× | 1.16× |
| uniform 1..C | 0.95× | 0.91× | 0.97× |

On few50 and adv_chain the machine takes microseconds, so those ratios are noise.

* Zipf's 32k runs average about 2.7 records each, so per-run overhead dominates.
* On uniform 1..C, a few low-residual buckets collect thousands of single-interval batches, about 2 cache misses each.
* Projected end-to-end G8 totals at N = 10^6, if this machine replaced G8's: adv_dense 2.79 → about 2.17 ms, zipf
  2.47 → about 2.35 ms. Still above 2 ms; G10, pipelined expansion, is the remaining lever.
* Bucket headers take `32(C+1)` bytes.

**Guard:** `machine="auto"` is the default and keeps the old machine where G4's is slower; see §5.

## 4. Prior art

Radix and HOT queues need monotone keys, which this problem does not provide (kill G4-2). Heap swaps cannot reach
1.15× at ≤ 2^16 live intervals (SimdQuickHeap, ESA 2026). Residual-bucket BFD is known (Brandão–Pedroso; Ding et
al. 2024, with a segment tree over residuals) but returns *any* best-residual bin. Thorup's priority-queue/sorting
equivalence rules out an `Ω(log D)` integer lower bound, so none is claimed.

New here: the fill/drain phase split, which makes ordering a once-per-bucket sort instead of a priority queue,
giving `O(1)` amortised per record with smallest-index bit-exactness.

## 5. Zero-regression guard (`machine="auto"`, the default; `g4::prefer_g4`)

The rule uses cheap histogram features available before the sweep. Tiny-D, large-C histograms and dense balanced
ones (like uniform 1..C) go to G8's machine; the rest go to G4's. Both machines are exact, so records are identical
whichever is chosen.

Measured `auto` speed-up against G8's default at N = 10^6:

| distribution | auto speed-up | machine chosen |
|---|---|---|
| adv_dense | 1.53× | G4 |
| uniform C/4..C/2 | 1.50× | G4 |
| uniform 1..C/2 | 1.17× | G4 |
| zipf | 1.14× | G4 |
| uniform 1..C | 0.99× | G8 |
| few50, adv_chain | 1–2 µs | G8 |

Every row of 10 µs or more is within 1.05× of the faster machine, except 2 fitting-scan rows (worst 1.068×).
Held-out rows: 0 deviations in 144.

G8's small path (`N ≤ C`, so `N = 1024`) never consults the guard, so there is no regression at N = 1024.

**Target (≥ 1.3× machine speed-up on adv_dense and zipf without slowing the others):** met on adv_dense (1.53×);
zipf reaches 1.14×; there is no regression elsewhere under `auto`. The asymptotic G4 goal, an `O(N + T + C)`
bit-exact BFD, is met.
