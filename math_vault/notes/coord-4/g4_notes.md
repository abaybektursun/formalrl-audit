# G4 — phase-split IS-BFD state machine: structure, correctness and complexity

Code: `impl/g4_fast_machine.hpp` (177 lines) + `impl/g4_fast_sort.hpp` (86), C API `impl/g4_fast_capi.cpp`, wrapper
`impl/g4_fast_bfd.py` (`records_from_histogram`, `bfd`, plus a G8-oracle build for tests). Test
`verify/test_thm_g4_fast_machine.py`. Benchmark `benchmarks/g4_machine/`. No G2 or G8 file was edited.

## 1. The observation (phase split)

Use the notation of THM-G2: runs have weights `w_1 > w_2 > … > w_D`, and bucket `r` holds the intervals whose bins
have residual `r`.

* A **full visit** in run `w` moves an interval to residual `r mod w < w`. A split sends the `f` filled bins to
  `r mod w < w` and the partial bin to `r − k·w ∈ [w, r)`. New bins go to `C mod w < w` (the filled ones) and to
  `C − k·w ≥ w` (the partial one).
* Bucket `r` is visited only by runs with weight `≤ r`, and the weights strictly decrease.

So a bucket is **filled** first: all its full-visit insertions happen while the current weight is still `> r`, and
nothing reads it during that time. After that it is **drained**: once the weight is `≤ r` it is only read, and the
only insertions are single split pieces. The data structure follows this split:

* **Filling buckets** (`r` < current weight) are unordered. Each holds up to 3 inline intervals (stored in the bucket
  header, which the transition scan reads in order) and then a list of lo-sorted batches in an append-only log. A
  batch is the consecutive pops of one group, which leave in lo order.
* **Every readable interval** sits on one stack, sorted by `(r, lo)` with the minimum on top.
* **Transition.** When the weight drops from `w'` to `w`, the non-empty filling buckets in `[w, w')` are found with a
  flat bitmap and taken in descending `r`. Each is sorted by lo and pushed so that its smallest lo ends up on top.
  The sort adapts to the shape of the bucket:
  - inline only: a sorting network on at most 3 intervals;
  - 1 batch: a reversed copy;
  - 2 runs: one branchless (cmov) merge;
  - `m ≤ 32` intervals: insertion sort;
  - `k ≤ 48` runs: Huffman-ordered branchless merges, always the two shortest runs first;
  - otherwise: an 11-bit LSD radix sort on lo.
* **Run.** The run pops groups from the top. A full visit is one pop, one record write and one log append. A split
  leaves the remainder `(mid, hi)` on top and pushes the partial bin on top of it. New bins are opened only when the
  stack is empty.

There is no successor query on the hot path and no heap.

## 2. Correctness (records identical to G2 and G8)

**Invariant.** After the transition at the start of run `w`:

* the stack holds exactly the live intervals with residual `≥ w`, sorted by `(r, lo)` with the minimum on top;
* the filling buckets hold exactly those with residual `< w`.

*Transition.* Every stack element has residual `≥ w'` (inductively), and the buckets pushed have `r ∈ [w, w')`. They
are pushed largest `r` first, each in descending lo, so the stack stays sorted.

*During the run.*

* A popped interval is the `(r, lo)`-minimum interval with residual `≥ w`. This is exactly the interval that G2's
  `succ_𝓝(w)` followed by `pop-min` returns (THM-G2 Lemma 2 visiting order). Every lo is distinct because the
  intervals are disjoint, so the order is unique and there are no ties to break.
* Full visits and `f`-pieces go to residual `< w`, which is a filling bucket.
* The partial piece has key `(r − kw, lo+f)` with `w ≤ r − kw < r`. Every key with residual in `[w, r)` was popped
  before bucket `r` was reached, and the remainder has key `(r, mid)`. So pushing the piece on top keeps the stack
  sorted.
* New bins happen only after every residual `≥ w` has been consumed. The partial new bin, `C − kw ≥ w`, goes onto the
  empty stack.

The visits come in the same sequence and use the same arithmetic as the G2/G8 code (`q = ⌊r/w⌋`, `f`, `k`, `base`), so
the records `(w, off, lo, hi, q, base)` and the per-run record boundaries are identical. G4 drops intervals with
residual below the smallest weight, as G8 does; they are never visited again.

**Registered kills.**

* **KILL-G4-1.** The intervals that one run pushes into a bucket do not arrive in lo order. G4 never assumes they
  do. A batch is one group's consecutive pops, so it is lo-sorted. A second source group (another residual
  `r' ≡ r (mod w)`) opens a new batch unless it continues the old one in lo order: `add_batch` checks
  `L[a-1] < L[a]`. Inline intervals are sorted at transition, and the batches are merged then.
* **KILL-G4-2.** The lo values popped from one bucket are not monotone over time. G4 has no cursor. A split piece
  that arrives in an already readable bucket is pushed on the stack with key `(r − kw, lo+f)`, which is below every
  unread key, so the next pop returns it, as in the kill's `lo = 1, then 0` sequence.
* Both instances are tests in `test_registered_kills`, together with the second G4-1 instance (C = 10). A
  3,000-instance fuzz at the kills' delta-debugging scale (C ≤ 30, N ≤ 12) checks against the literal REF-BFD.

**Checked.**

* Every benchmark row compares all records and run boundaries against G8 (`identical: true` in `results.jsonl`):
  7 distributions × N ∈ {1e5, 1e6, 5e6}.
* pytest compares against the following, and covers greedy, adv_dense, adv-chain-like, zipf, edge and 1,500 fuzz
  instances:
  - G2 `interval_sweep_records`;
  - `bfd_naive` / `bfd_tree` bins;
  - all three G8 machine modes (adaptive, heap, slices);
  - `g8.pack` bins.

## 3. Complexity: O(1) amortised per record (word RAM)

**Stack work.** Each record is one pop, or one split piece: O(1).

**Transition scan.** Each run reads the bitmap words from `⌊(w'−1)/64⌋` down to `⌊w/64⌋`. Over all runs that is
`≤ C/64 + D` words.

**Sorting.** An interval is sorted once per transition, and every interval that transitions was inserted into a
filling bucket by a record or a new-bin step. So `Σ m ≤ T + 2D`. Each transition of `m` intervals in `k` runs costs
`O(m)` with a bounded constant:

| path | cost |
|---|---|
| insertion sort | `≤ 32m` |
| Huffman merges | `≤ m(log2 k + 1) ≤ 6.6m` |
| radix sort | `≤ 3 passes × 2m` + `3 × 2048` counters |

The radix path runs only when `k > 48`, and therefore `m ≥ 49`. Each batch belongs to exactly one transition, so the
`O(2048)` counter overhead per radix transition is bounded by `(T + 2D)/48 × 6144` word operations in total. This is a
worst-case constant; on the benchmark data it is negligible.

**Total.** `O(T + D + C/64)` word operations. G2's machine is `O((T + D)(log C + log D))` and G8's heap variant is the
same. The `log D` heap factor (the THM-G2 §4 gap) is gone, because ordering inside a bucket is paid only once per
transition, with merges and radix sorts.

**Memory.**

| array | size |
|---|---|
| bucket headers | `32(C+1)` bytes (1 MiB at C = 32768) |
| bitmap | `C/8` bytes |
| log and batches | `≤ 20(T_bound + 2D)` bytes |
| stack and groups | `≤ 16(2D + 8)` bytes |

At the API limit `C = 2^26` the headers need 2 GiB, 8× G8's `head` array. A production caller with `C ≤ 2^17` is
unaffected.

## 4. Where the time goes (measured)

`perf` and hardware counters are not available on this box (no `perf` binary, no PMU access), so this breakdown comes
from `gprof` on an `-O2 -pg` build. The helpers were marked `noinline`, so the split is indicative only. Shares of
machine time at N = 1e6:

| distribution | pops + record writes + scan (`run_core` self) | transition (bucket → stack) | sorting (`sort_runs` / radix) | `add_batch` (filling insert) | `new_bins` |
|---|---|---|---|---|---|
| adv_dense | 31% | 10% | **46%** (Huffman merges) | 6% | 4% |
| zipf | **51%** | 15% | 3% | 9% | 15% |
| uniform 1..C | 45% | 16% | 18% (radix on k > 48 buckets) | 11% | 5% |

* **adv_dense** is sort-bound: about 3.7 ns per record goes to merges. Huffman ordering already cut this from
  `m·⌈log2 k⌉`, which is 336k element moves, to about 2m.
* **zipf** is bound by per-run costs: 28k of its 32k runs open new bins, which costs 2 divisions and 2 random
  bucket accesses each. Its records are only about 2.7 per run.
* **uniform 1..C** pays for scattered gathers of single-interval batches, plus radix sorting of about 14k
  intervals in a handful of buckets.

## 5. Prior art and what is not claimed

* Grouping bins by residual is not new. Brandão and Pedroso group the rolls by gap: F. Brandão, J. P. Pedroso, "Fast
  Pattern-based Algorithms for Cutting Stock", TR DCC-2013-10, Univ. Porto, 2013; Computers & Operations Research
  48 (2014) 69–80, doi:10.1016/j.cor.2014.03.003.
* Ding et al. run BFD over a segment tree indexed by residual: "Fewer Truncations Improve Language Modeling",
  ICML 2024, arXiv:2404.10830, §3.
* Neither of them is bit-exact: equal-residual bins are interchangeable in both. G2, G8 and G4 add two things:
  (i) the smallest-index tie-break, reproduced bit for bit; (ii) cost charged per record rather than per item.
* G4's stack is the prior-art scout's conjecture C-G4-a, single ordered key `r·2³² + lo`
  (`notes/coord-4/literature/prior_art_w4_G4_H5.md`), carried further:
  - the invariant that every mid-run insertion lands below `w·2³²` is proven in §2 and exercised by every test;
  - the readable part then needs no ordered set at all, only a stack, because the one insertion at run end with
    key ≥ `w·2³²`, the partial bin, lands on top;
  - the unread part needs no order until its transition.
* The speed-up therefore comes from the structure, not from a faster priority queue. The literature note shows that
  swapping the per-bucket queue (for a 4-ary, radix or SimdQuickHeap) cannot reach 1.15× at ≤ 2^16 live intervals.
* **No lower bound is claimed.** By Thorup's equivalence between priority queues and sorting (J. ACM 54(6), 2007),
  an Ω(log D) bound on integer keys is ruled out. The O(1) amortised bound in §3 is an upper bound for this
  algorithm.

## 6. Zero-regression guard (`machine="auto"`)

Both machines are exact, so the choice between them affects only speed. `g4::prefer_g4(dw, dn, C)` in
`impl/g4_fast_machine.hpp` reads features off the histogram before the sweep, in O(D). It picks **G8's default
(adaptive) machine** in exactly two cases:

1. **Tiny D at large C** (`256·D < C`). Here G4's O(C/64) bitmap scan costs a few µs and G8's hierarchical bitmap
   does not.
2. **A dense, balanced histogram that spans all three weight ranges.** All three conditions must hold:
   - `D ≥ 0.45·min(C, N)`;
   - at least 15% of the items in each of `(C/4, C/2]` and `≤ C/4`;
   - balanced fill: `ρ = vol(w ≤ C/2) / Σ_{w > C/2} n_w (C − w) ∈ [0.8, 1.2]`.

   This is the uniform-1..C regime. The small items exactly use up the big bins' free space, which leaves many
   near-empty bins whose residuals `r mod w` keep landing in the same small buckets one interval per run (the gather
   cost of §4).

**Fitting and validation.**

* **Fit.** `benchmarks/g4_machine/guard_fit.{cpp,txt}`, 272 rows: 17 distributions × C ∈ {4096, 32768, 65536,
  131072} × N ∈ {1e5, 1e6} × seeds 2–3.
* **Held out.** `guard_holdout.{cpp,txt}`, 144 rows: new seeds 4–5, new C values (8192, 100000), new N values (3e5,
  2e6), and 4 new distributions. One of them, 40% big + uniform 1..C/2, broke a first rule based only on the fraction
  of big items. The feature was then changed to the fill balance ρ, which separates `big40` (ρ ≈ 1.5, G4 wins) from
  uniform 1..C (ρ ≈ 1.0).

| check | rows where the chosen machine is > 1.05× the faster one |
|---|---|
| held out | 0 (rows ≥ 10 µs) |
| fit | 2: `unif_1_3C4`, a coin-flip family at 0.93–1.08×, worst 1.068× |
| benchmark rows, small N included | only rows under 10 µs, by ≤ 0.6 µs |

pytest `test_auto_guard_within_5pct_on_measured_rows` turns the recorded measurements into a gate.
`test_auto_machine_exact_and_choice` checks that `auto`, `g4` and `g8` give identical records and bins, and which
machine `auto` picks.

**Small N.** The density threshold uses `min(C, N)`, because at N ≤ C the count D is limited by N. With `0.45·C` the
guard would have kept uniform 1..C at N = 4096 on G4: 84 µs against G8's 52 µs. G8's `pack()` takes its small path
for every N ≤ C (N = 1024 … 32768 at C = 32768), and that path calls G8's machine directly, so this guard never takes
part there. At N = 1024 both machines take 0.5–17 µs, and `g4.bfd(..., machine="auto")` is within 5% of the faster
one (or within 1 µs). A future swap of G8's machine has to carry `prefer_g4` into both of G8's paths.

## 7. What did and did not work (measured, `benchmarks/g4_machine/RESULTS.md`)

* **adv_dense: met (1.4–1.5× over G8's default).** Its buckets receive geometric run sizes: one batch per chain
  sweep, sizes 1, 2, 4, …. Huffman-ordered merging makes that `O(m)` rather than `O(m log k)`, and plain pairwise
  merging measured slower.
* **zipf: 1.1–1.2×, below the 1.3× goal.** Zipf is dominated by per-run overhead: 32k runs of about 2.7 records each,
  most ending in new bins.
* **uniform 1..C: slightly slower (about 0.9–0.97×).** A few buckets with small residuals collect thousands of
  single-interval batches from different runs, for example k = 3637 runs, m = 3718. Gathering them costs about 2
  cache misses per interval.
* Things tried and dropped:
  - `std::sort` for `k ≥ 3`, and plain pairwise merges: both slower on adv_dense and uniform;
  - per-bucket chunk chains for small batches: each append became a random miss, which was worse overall.
* Open levers:
  - storing single-interval batches inside the batch record (one miss per interval instead of two);
  - choosing G8's heap or G4 per instance by `D/T`.

The other distributions gain 1.1–1.6×: uniform 1..C/2 1.1–1.2×, C/4..C/2 about 1.5×, few50 and adv_chain within
noise.
