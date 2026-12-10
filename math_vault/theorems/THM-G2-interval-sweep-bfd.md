# THM-G2 — Interval-Sweep Structure of Best-Fit-Decreasing under Bounded Integer Weights

**Problem:** G2 (Track G). **Coordinator:** math-swarm-4-combinatorial-unification.
**Reference code:** `verify/g2_bfd_ref.py` · **Test:** `verify/test_thm_g2_interval_sweep_bfd.py` ·
**Benchmark:** `benchmarks/g2_bfd/` (C++17/OpenMP).

> Scope note on the three-gate standard. G2 is an integer combinatorial problem: its output is a
> bin index per item and there is no differentiable forward map, so the "reverse-mode adjoint" clause
> of Gate 1 has no counterpart here and none is claimed. What takes its place is a proof of *exact
> output identity* with the sequential reference. The low-mantissa clause of Gate 2 does have a real
> counterpart (§7: when is BFD on `(1,8,7)`-format weights exact in `binary32`?).

---

## 1. Definitions

* Capacity `C ≥ 1`, weights `w[0..N-1]` with `w[i] ∈ {1,…,C}` (integers).
* **REF-BFD.** Items are processed in the order `σ` sorted by (weight descending, original index
  ascending). Bins are numbered `0,1,2,…` in opening order; `res[b]` is the residual capacity of bin `b`
  (`C` when opened). An item of weight `w` is placed in the bin minimising `(res[b], b)`
  lexicographically among bins with `res[b] ≥ w`; if there is none, a new bin is opened. The output is
  `bin[i]` for every original index `i`.
* The distinct weights are `w_1 > w_2 > … > w_D` with multiplicities `n_1,…,n_D`; the items of weight
  `w_d` form *run* `d`, occupying consecutive positions of `σ` in increasing original index.
* `bucket(r)` = set of bins with residual `r`. `Λ := log2(C+1)`.
* An **interval** is a triple `(lo, hi, r)` asserting `res[b] = r` for all `lo ≤ b < hi`.
* A **record** `(off, lo, hi, q)` asserts: for `0 ≤ j < (hi-lo)·q`, the item at sorted position
  `off + j` is assigned to bin `lo + ⌊j/q⌋`.

## 2. Statement

**Theorem G2.** For every instance:

1. *(Run-sweep.)* REF-BFD restricted to run `d` (weight `w`, `n` items) equals the following sweep. Let
   `b_1 ≺ b_2 ≺ … ≺ b_m` be the bins with `res ≥ w` at the start of the run, ordered by
   `(res, index)` ascending. Bin `b_j` (residual `r_j`) receives the next `q_j = ⌊r_j/w⌋` items of the run
   and ends at residual `r_j mod w`; if fewer than `q_j` items remain, it receives all `k` of them and
   ends at `r_j − k·w ≥ w`. If items remain after `b_m`, new bins are opened, each receiving
   `⌊C/w⌋` items (the last possibly fewer).
2. *(Interval invariant.)* The bins can be kept partitioned into intervals so that a run moves a
   fully-served interval `(lo,hi,r)` to `(lo,hi,r mod w)` as a whole, splits at most one interval (into
   at most three), and creates at most two intervals of new bins. Within a bucket, intervals are served
   in increasing `lo`.
3. *(Record bound.)* The whole output of REF-BFD is described exactly by a list of `T` records with
   `T ≤ min( N, D·(D+1), D·(2Λ + 1), 2D·(log2((C+1)/w_D) + 2) )`,
   independent of `N` beyond the trivial cap. The middle term is the regime already implicit in
   Brandão & Pedroso (§5); the last term is the new one.
4. *(Algorithm IS-BFD.)* The assignment `bin[·]` is computable, bit-identically to REF-BFD, in
   `O(N + C + (T + D)·(log C + log D))  ⊆  O(N + C log² C)` time: one stable counting sort (`O(N + C)`), an
   `N`-independent state machine (`O((T + D)(log C + log D))`), and an `O(N)` expansion of the records
   that is a pure scatter with no cross-item dependence.
5. *(High-multiplicity form.)* Given only the pairs `(w_d, n_d)` and an arbitrary integer capacity `C`,
   the record list and the bin count are computable in `O(min(D², D·log C)·log D)` arithmetic operations
   on `O(log N + log C)`-bit words. (Polynomiality in the compact encoding is *not* new — §5; the
   `D log C` term is.)
6. *(Parallel/distributed form.)* With `p` threads, `T_p = O(N/p + C + D log² C)`; the sequential part
   does not depend on `N`. With the items held by `P` shards (contiguous index ranges), exact BFD takes
   one gather and one broadcast round with `P·C` histogram scalars up and `P·(4T + C)` scalars down,
   independent of `N`.
7. *(Low-precision residuals.)* For `(1,8,7)` weights with residuals in binary32, BFD is bit-exact (a) whenever
   `C ≤ 2^24·g′` (`g′` = largest power of two dividing `C` and every weight), and (b) for any representable
   `C` whenever `N ≤ ⌊2^24/255⌋ + 1 = 65,794`, in general `N ≤ ⌊2^p/(2^s−1)⌋ + 1`. (b) is sharp (§7).

## 3. Proofs

### Lemma 1 (run-sweep) — proof of claim 1

Fix a run of weight `w` and let `b_1 ≺ … ≺ b_m` and `r_1 ≤ … ≤ r_m` be as stated. We prove by induction on
the items of the run the invariant

> **(I)** if the bins `b_1,…,b_{j-1}` have each received `q_i = ⌊r_i/w⌋` items and `b_j` has received
> `t` items, `0 ≤ t < q_j`, then the next item is placed in `b_j`.

Under the hypothesis of (I), the residuals are: `r_i mod w < w` for `i < j`; `r_j − t·w` for `b_j`;
`r_i` for `i > j`. Since `t ≤ q_j − 1`, `r_j − t·w ≥ r_j − (q_j−1)w = (r_j mod w) + w ≥ w`, so `b_j` is
feasible; the bins `b_i`, `i<j`, are infeasible; bins not in the list were infeasible at the start of the
run and have not changed. If `t = 0`, `b_j` is the `≺`-minimum of the feasible bins `b_j,…,b_m` by
definition of `≺`, which is exactly REF-BFD's selection rule. If `t > 0`, then
`r_j − t·w < r_j ≤ r_i` for all `i > j`, so `b_j` has the strictly smallest feasible residual and is
selected regardless of index. This proves (I); iterating it, `b_j` receives items until it has `q_j` of
them (its residual then is `r_j mod w < w`, infeasible) or the run ends.

When `b_1,…,b_m` are all infeasible and items remain, REF-BFD opens a new bin `b` with residual `C` and
places the item, leaving `C − w`. As long as its residual stays `≥ w` it is the *only* feasible bin, so it
is selected again; it therefore receives `⌊C/w⌋` items in total (or fewer if the run ends) and ends at
`C mod w < w`, after which the argument repeats with the next new bin. ∎

### Lemma 2 (interval invariant) — proof of claim 2

Maintain a family `𝓘` of intervals partitioning the opened bins `[0, B)`. Initially `𝓘 = ∅`. Consider a
run of weight `w` with `n` items. Because the intervals are disjoint ranges of bin indices, listing the
intervals with `r ≥ w` by `(r, lo)` ascending and, inside each, the bins by index ascending, lists the
feasible bins exactly in the order `≺` of Lemma 1. Process the intervals in that order; for the current
interval `(lo,hi,r)` let `len = hi − lo`, `q = ⌊r/w⌋ ≥ 1`, and `n` the number of items of the run left.

* **Full visit** (`n ≥ len·q`). By Lemma 1 each of the `len` bins receives `q` consecutive items: this is
  the record `(off, lo, hi, q)`. The interval becomes `(lo, hi, r mod w)`; `off += len·q`, `n −= len·q`.
* **Final, partial visit** (`n < len·q`). Let `f = ⌊n/q⌋`, `k = n − f·q ∈ [0,q)`. Bins `lo..lo+f−1`
  receive `q` items each (record `(off, lo, lo+f, q)` if `f>0`), bin `lo+f` receives `k` items (record
  `(off+f·q, lo+f, lo+f+1, k)` if `k>0`), and the run ends. The interval is replaced by
  `(lo, lo+f, r mod w)`, `(lo+f, lo+f+1, r−k·w)` and the untouched `(lo+f+[k>0], hi, r)`, omitting empty
  ones: at most two more intervals than before.
* **New bins** (intervals exhausted, `n > 0`). With `q = ⌊C/w⌋`, `f = ⌊n/q⌋`, `k = n − f·q`: record
  `(off, B, B+f, q)` and interval `(B, B+f, C mod w)` if `f>0`; record `(off+f·q, B+f, B+f+1, k)` and
  interval `(B+f, B+f+1, C−k·w)` if `k>0`; `B += f + [k>0]`. At most two new intervals.

A run ends either in a partial visit or in the new-bin step (or exactly at an interval boundary), never
both, so each run adds at most two intervals and emits at most two records beyond its full visits. ∎

The within-bucket ordering by `lo` is necessary, not cosmetic: intervals reach a bucket from different
source buckets and different runs in an order unrelated to their bin indices (see §8, kill G2-K1).

### Lemma 3 (halving)

For integers `1 ≤ w ≤ r`: `r mod w ≤ (r−1)/2`, equivalently `(r mod w) + 1 ≤ (r+1)/2`.

*Proof.* Write `r = q·w + ρ` with `q ≥ 1` and `0 ≤ ρ ≤ w−1`. Then `r ≥ w + ρ ≥ (ρ+1) + ρ = 2ρ+1`. ∎

### Proof of claim 3 (record bound)

Let `F` be the total number of full visits over all runs. By Lemma 2, `T ≤ F + 2D`. Define the potential
`Φ(𝓘) = Σ_{(lo,hi,r)∈𝓘} log2(r+1) ≥ 0`, with `Φ(∅) = 0`.

* A full visit changes one term from `log2(r+1)` to `log2((r mod w)+1) ≤ log2(r+1) − 1` (Lemma 3):
  `Φ` drops by at least 1.
* A partial visit adds terms `log2((r mod w)+1) ≤ Λ − 1` and `log2(r−k·w+1) ≤ Λ` and leaves the
  untouched piece at `log2(r+1)`: `Φ` rises by at most `2Λ − 1`.
* The new-bin step adds `log2((C mod w)+1) ≤ Λ − 1` and `log2(C−k·w+1) ≤ Λ`: at most `2Λ − 1`.

Each run performs at most one of the last two. Hence `0 ≤ Φ_final ≤ D(2Λ−1) − F`, so
`F ≤ D(2Λ−1)` and `T ≤ F + 2D ≤ D(2Λ+1)`. Every record assigns at least one item and records are
disjoint, so also `T ≤ N`.

*The `D(D+1)` term.* By Lemma 2 at most `2(j−1)` intervals are alive when run `j` starts. Within one run
an interval is fully visited at most once: after a full visit its residual is `r mod w < w`, so it is
infeasible for the rest of the run, and the only interval created inside a run with residual `≥ w` (the
partially filled bin) ends the run. So run `j` makes at most `2(j−1)` full visits and emits at most
`2(j−1) + 2 = 2j` records, and `T ≤ Σ_{j=1}^{D} 2j = D(D+1)`.

*The `w_D` term* (`w_D` = smallest weight). An interval whose residual is below `w_D` is never visited
again. Use `ψ(r) = log2((r+1)/w_D) + 1` for `r ≥ w_D` and `ψ(r) = 0` for `r < w_D`, and
`Ψ = Σ_{𝓘} ψ(r)`. For `r ≥ w_D`, `ψ(r) > 1`. A full visit `r → r' = r mod w` lowers `ψ` by at least 1:
if `r' ≥ w_D` by Lemma 3, and if `r' < w_D` because `ψ(r) > 1 > 0 = ψ(r')`. A partial visit or the
new-bin step raises `Ψ` by at most `2ψ(C)`. Hence `F ≤ 2D·ψ(C)` and
`T ≤ F + 2D ≤ 2D(log2((C+1)/w_D) + 2)`; in particular `T = O(D)` when all weights are `≥ C/const`. ∎

*Remark (tightness of Lemma 3).* For `r = 2^j − 1` and `w = 2^{j−1}` the lemma holds with equality, and
the chain `C = 2^m − 1`, `w = 2^{m−1}, 2^{m−2}, …, 1` visits a single interval `m = Λ` times, so the
per-interval visit count `⌊Λ⌋` cannot be improved. Whether the *aggregate* bound `D(2Λ+1)` is tight in
`D` and `C` jointly is discussed in §6.

### Proof of claim 4 (algorithm IS-BFD)

1. **Counting sort.** Histogram `n_w`, prefix offsets over weights in descending order, stable scatter of
   original indices into `order[0..N-1]`. Stability gives ties by original index; `O(N + C)`.
2. **State machine.** Keep, for every residual `r`, a min-heap of the intervals in `bucket(r)` keyed by
   `lo`, and an ordered set `𝓝` of the residuals with a non-empty heap. For each run execute Lemma 2,
   obtaining the next interval by `r* = succ_𝓝(w)` followed by a pop-min. Each full visit is one pop and
   one push (into `bucket(r mod w)`); each run does `O(1)` further pushes. The number of successor
   queries is at most `T + D` (each either yields a visited interval or ends the bucket phase of a run).
   At most `2D` intervals are alive, so heap operations cost `O(log D)` and, with `𝓝` a balanced tree or
   a segment tree over `{0..C}`, successor queries cost `O(log C)`. Total `O((T + D)(log C + log D))`.
3. **Expansion.** `off` is non-decreasing along the emitted record list and consecutive records tile
   `[0,N)`. For every record and every `j`, write `bin[order[off+j]] = lo + ⌊j/q⌋`: `N` writes.

Correctness is Lemmas 1–2: the state machine reproduces REF-BFD's residual state after every run and
the records reproduce its placements, so `bin[·]` is identical. ∎

### Proof of claim 5 (high-multiplicity encoding)

Steps 1 and 3 are dropped; sort the `D` pairs (`O(D log D)`). Replace the per-residual array by a
balanced map from residual to heap; it never holds more than `2D` keys, so successor queries cost
`O(log D)`. All quantities (`n`, `len·q`, `off`, `B`) are bounded by `N` and all residuals by `C`.
Total `O((T + D) log D) = O(min(D², D·log C)·log D)` word operations by claim 3. The bin count is the
final `B`. ∎

### Proof of claim 6 (parallel and distributed forms)

*Shared memory.* Thread `τ` histograms its contiguous slice (`O(N/p + C)`); offsets
`start[w][τ] = Σ_{w'>w} n_{w'} + Σ_{τ'<τ} n_w^{(τ')}` are prefix sums over a `C × p` table; each thread
then scatters its slice. This is stable because slices are contiguous in original index. The expansion
is a parallel loop, over sorted positions or (as the C++ code does, to avoid false sharing on `bin[]`)
over original-index chunks whose items know their sorted rank; position `p` belongs to the unique record with
`off ≤ p < off + (hi−lo)q`, and each record's range can be cut anywhere. No write depends on another.

*Sharded.* Shard `s` owns a contiguous index range and sends its histogram `n^{(s)}` (`C` scalars). The
root sums them, runs the state machine, and broadcasts the `T` records (`4T` scalars) together with the
per-weight rank offsets `Σ_{s'<s} n_w^{(s')}` (`C` scalars per shard). Shard `s` computes the sorted
position of its `i`-th local item of weight `w` as `base_w + rankoffset_s[w] + i` and expands locally. ∎

## 4. What is *not* claimed and how it relates to known lower bounds

* No statement about approximation quality (BFD's `11/9·OPT + 6/9` guarantee is classical and untouched).
* `O(C log² C)` is a worst-case bound on the `N`-independent part, not a claim that it is optimal; the
  sort-free bound `O(N + C log C)` suggested in the problem statement is **not** proven here. The gap is
  the `log D` heap factor for ordering intervals inside a bucket (registered as a follow-up problem).
* IS-BFD does **not** parallelise BFD. First-fit-decreasing is P-complete even with unary-encoded sizes,
  and BFD is stated to be P-complete in the same source (Greenlaw–Hoover–Ruzzo, *Limits to Parallel
  Computation*, Problem A.4.7 and its Remarks, attributing both to Anderson–Mayr–Warmuth 1989; the
  primary paper's full text could not be retrieved, so its theorem is not quoted). The record generation
  is sequential over the `D` runs and stays so; only the `O(N)` counting sort and expansion are parallel.
  The two facts are consistent: the hardness reduction uses `Θ(N)` distinct sizes, where `T = Θ(N)`.
  The one positive corollary is that bit-exact BFD is in NC on families with
  `min(D², D log C) = polylog(N)` (for instance fixed `C`).
* Johnson's `Ω(n log n)` lower bound for implementations of FFD/BFD (as quoted by Brandão & Pedroso)
  needs `n` pairwise distinct weights and a comparison model. It is not contradicted: with `D = N` the
  bound of claim 4 reads `O(N log N)`, and for `D ≪ N` the algorithm uses integer keys (counting sort).

## 5. Relation to prior work

Sources and the level at which each was read are recorded in
`notes/coord-4/literature/prior_art_G.md`.

* **Known.** F. Brandão and J. P. Pedroso, *Fast Pattern-based Algorithms for Cutting Stock* (TR
  DCC-2013-10, Univ. Porto; Computers & OR 48 (2014) 69–80) give pattern-based FFD and BFD that are
  polynomial in the (size, multiplicity) encoding, prove that an FFD/BFD solution has at most `2m`
  distinct patterns (`m` = our `D`; their induction step is the "at most two new intervals per run" of
  Lemma 2), and bound the work and output by `O(min(m², n))` up to a logarithm. Their BFD variant is a
  one-paragraph remark without pseudo-code, proof of equivalence, tie-breaking rule or bin indices. The
  conventional baselines are `O(n log n)` (tree) and `O(n log min(n, C))` (bins grouped by gap).
* **New here** (no prior art found after the searches listed in the note):
  1. the halving potential (Lemma 3 and claim 3), which replaces `O(min(D², N))` by
     `O(min(D², D log C, N))` — an improvement exactly when `D > 2Λ`;
  2. a complete proof that the sweep equals item-by-item BFD *including* the smallest-index tie-break,
     hence bit-exact bin indices (Lemmas 1–2);
  3. the `N`-independent sequential core with an `O(N)` dependence-free expansion, and its one-round
     sharded form (claim 6).
* A real workload squarely in this regime: GPUTreeShap (Mitchell, Frank, Holmes, arXiv:2010.13972) packs
  integer path lengths into bins of capacity 32 with single-threaded BFD; there `D ≤ 32`, `Λ = log2 33`,
  so `T ≤ min(N, 1056, 354)` regardless of `N`.

## 6. Tightness of the record bound

* **Per interval.** Lemma 3 is tight (`r = 2^j − 1`, `w = 2^{j−1}`). The chain `C = 2^k − 1`,
  `w = 2^{k−1}, …, 1` with one item each visits a single bin `k` times (`T = k`, test
  `test_claim3_power_of_two_chain_meets_one_visit_per_halving`).
* **In aggregate (lower-bound family).** With `W = ⌊C/3⌋`, creation runs `(W+J, 3), (W+j, 4)` for
  `j = J−1, …, 1` leave `2J−1` single-bin intervals with distinct residuals inside a band of width `2J`
  just below `C − 2W`. A halving chain `h_1 > h_2 > …` (`h = ⌊hi/2⌋ + 1` while `h ≤ lo`) of `L` weights,
  each with multiplicity `2J − 1`, then visits all `2J − 1` band intervals in every run. The record count is
  exactly `T = 3J − 1 + (2J − 1)L` for `D = J + L` (asserted exactly in
  `test_claim3_lower_bound_family_is_theta_D_log_C`), with `L = Θ(log(C/J))`. Measured:

  | C | J | D | T | T / (D log2(C+1)) | T / (D(2Λ+1)) |
  |---|---|---|---|---|---|
  | 2^20 | 128 | 138 | 2,933 | 1.063 | 0.518 |
  | 2^30 | 256 | 275 | 10,476 | 1.270 | 0.625 |
  | 2^40 | 512 | 540 | 30,179 | 1.397 | 0.690 |
  | 2^60 | 1024 | 1,071 | 99,280 | 1.545 | 0.766 |

  Hence `T ≠ O(D)` and `T ≰ D·log2(C+1)` (kill G2-K6), and the `D·Λ` order of claim 3 is attained.
  The leading constant lies in `[≈1.55, 2]` for large `C`. Closing that gap is follow-up problem
  **G2-F2**. The largest ratio seen at moderate `C` is 1.387 (greedy search, `C = 4095`, `D = 34`, `T = 566`;
  `benchmarks/g2_bfd/RESULTS.md` §5).
* **On benchmark distributions** at `C = 32768`, `N = 10^6`: `T/(D log2(C+1))` is 0.10–0.25 for uniform,
  Zipf and few-distinct inputs, and 0.53 for the adversarial `adv_dense` family. `T ≤ 131,073` in every
  case, i.e. ≤ 13% of `N`.

## 7. `(1,8,7)` weights with binary32 residuals

This is the low-mantissa clause. Consider weights that are `(1,8,7)` numbers (8 significant bits) with
residuals kept in IEEE binary32 (`p = 24`, round-to-nearest), the setting where a GPU kernel would hold the
residuals in fp32 registers.

**Claim 7(a) (proved).** Let `g'` be the largest power of two dividing `C` and every weight. If
`C ≤ 2^24·g'`, binary32 BFD produces exactly the REF-BFD assignment.
*Proof.* Every residual that ever occurs is `C − (a sum of weights) ∈ [0, C]` and a multiple of `g'`, hence
of the form `k·g'` with `0 ≤ k ≤ 2^24`, which is a binary32 number. So every subtraction is exact, the
float run computes the same residuals as the integer run, and the comparisons `r ≥ w`, `(r, b) < (r', b')`
agree. ∎ (`test_claim7_binary32_bfd_on_187_weights_is_exact_within_the_horizon`, 120 instances with up to
115 multi-bin packings.)

**Claim 7(b) (sharp horizon; proved).** Let the weights have `s` significant bits (`w ≤ (2^s−1)·lsb(w)`,
where `lsb(w)` is the largest power of two dividing `w`), let residuals be held in a `p`-bit binary format
with round-to-nearest, and let `C ≥ max w` be any representable number. If
`N ≤ H := ⌊2^p/(2^s − 1)⌋ + 1`, the float assignment equals the exact one. This is sharp: kill G2-K5 gives
a 65,795-item binary32 instance (`C = 2^24 + 256`, weights `255 × 65,793, 129, 128`) that fits in one
bin exactly but opens a second in binary32. For binary32 and `(1,8,7)`, `H = 65,794`. The proof is due to
g-precision (`notes/coord-4/g1_precision_budget.md` §C1–C3); the coordinator checked every step, and it is
reproduced here.

*Lemma C1 (exact subtraction).* If `r` is representable, `0 < w ≤ r` and `r − w ≤ 2^p·lsb(w)`, then
`r − w` is representable. *Proof.* `r = M·ulp(r)` with `M < 2^p`. If `ulp(r) ≤ lsb(w)`, then `w` is a
multiple of `ulp(r)` and `r − w = M′·ulp(r)` with `0 ≤ M′ < 2^p`. Otherwise both `r` and `w` are multiples
of `lsb(w)`, and `r − w = M″·lsb(w)` with `M″ ≤ 2^p`. ∎

*Floor lemma.* Call a bin *dirty* from its first inexact subtraction on; let `w*` be that item and
`l = lsb(w*)`. By C1, the exact residual right after it is `x > 2^p·l`, and `RN(x) ≥ 2^p·l` because
`2^p·l` is representable and RN is monotone. Every later item has `w′ ≤ w* ≤ (2^s−1)·l`. Let `ρ` be the
float residual before placing `w′` and `y = ρ − w′`. Then `RN(y) ≥ min(2^p·l, ρ − (2^s−1)·l)`:
* if `y ≥ 2^p·l` this is monotonicity;
* if `y < 2^p·l` and `lsb(w′) ≥ l`, C1 gives `RN(y) = y`;
* if `lsb(w′) ≤ l/2`, then `w′ ≤ (2^s−1)·l/2` and `ulp(y) ≤ l`, so `RN(y) ≥ ρ − (2^s−1)·l/2 − l/2`.

Hence after `n` further placements both residuals of a dirty bin are `≥ (2^p − (2^s−1)·n)·l`. For
`n ≤ n_max := ⌊2^p/(2^s−1)⌋ − 1` this is `≥ (2^s−1)·l ≥` every later weight, so a dirty bin fits every
later item in both arithmetics.

*Invariant.* (I) The set of bins that fit the current item is the same in both arithmetics. (II) The orders
of all bins by `(residual, index)` coincide. Clean bins have identical residuals. Suppose (I) and (II)
hold before item `w`.
* If no bin fits, there is no dirty bin, and the new bin's residual `C − w` is either exact, or (if
  inexact) larger than `2^p·lsb(w) > w >` every old residual in both arithmetics.
* Otherwise the same bin `b*` is chosen in both.
  * Against a bin that also fits, `b*` was ahead in both orders and its residual only decreases, so it
    stays ahead.
  * Against a bin that does not fit (clean, residual `< w`): the comparison is exact if `b*` stays clean;
    if `b*` turns dirty, both of its residuals exceed `2^p·lsb(w) > w`; if it was already dirty, both are
    `≥ (2^s−1)·l ≥ w`.

No pair of dirty bins is ever compared afresh, so several dirty bins are harmless. Decisions therefore
coincide while every dirty bin has had at most `n_max` placements since turning dirty. A bin that has had
`n_max + 1` holds at least `n_max + 2 = H` items, so for `N ≤ H` this can only happen at the last
placement. ∎

*Machine checks.* Exhaustive in the toy formats `(p, s) = (4, 2)` and `(5, 3)`: every descending multiset of
up to `H` weights over 2–3 binades and every `p`-bit capacity over 4 binades, more than 20,000 instances,
all equal; an instance of size `H + 1` diverges (`test_claim7_horizon_exhaustive_in_toy_formats`). The
binary32 instance of size `H` on the kill's capacity stays exact although its residual is wrong
(`test_claim7_binary32_at_the_horizon`). In addition there are 2,174 random binary32 instances with
`C/g ∈ (2^24, 2^44]` and 0 mismatches (precision note).

*Beyond both horizons* (precision note §C4):
* a non-representable `C` fails at `N = 2`;
* ties-to-even drift moves a residual by one `l` per placement;
* absorption: with `C = 2^33·g` and weights `255·g`, bin 0 never fills.

## 8. Refuted shortcuts (kills)

Each file holds a self-contained reproduction that `test_g2_kill_files_reproduce` re-runs.

| kill | false statement | what is true instead |
|---|---|---|
| G2-K1 | intervals reach a bucket in bin-index order, so a FIFO per bucket suffices | they arrive out of order; a per-bucket min-heap (or another ordered structure) is needed (Lemma 2) |
| G2-K2 | BFD and FFD coincide on bounded integer weights | they differ in assignment and in bin count, in both directions |
| G2-K3 | two weight runs can be swept in parallel on one snapshot and merged | run `d+1` depends on the residuals produced by run `d`; consistent with P-completeness (§4) |
| G2-K4 | the BFD bin count is monotone in a single weight | it is not |
| G2-K5 | binary32 residuals give exact BFD on `(1,8,7)` weights for any representable `C` | exact under 7(a); fails at `N = 65,795` |
| G2-K6 | `T = O(D)` or `T ≤ D log2(C+1)` | `T = Θ(D log C)` in the worst case (§6) |

## 9. Complexity, crossover guards and measurements

**Operation / byte / wire model** (exact by construction; `T`, `D` measured; printed as JSON by
`test_gate3_operation_byte_wire_table_json`). Uniform weights, `P = 8` shards. "item visits" = touches of
`N`-sized arrays; "table steps" = `C`-length passes; workspace excludes the input `w[]` and the output
`bin[]` (`4N` bytes each). Wire: histogram protocol `P(2C + 4T)` scalars versus shipping the items
(`2N`); the guard picks the smaller.

| C | N | D | T | path | item visits | table steps | machine steps T+D | tree baseline N⌈log2(C+1)⌉ | workspace B | wire (guarded) | protocol |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 32768 | 1024 | 1005 | 1014 | is_small | 6,144 | 0 | 2,019 | 16,384 | 68,856 | 2,048 | central |
| 32768 | 2048 | 1988 | 2016 | is_small | 12,288 | 0 | 4,004 | 32,768 | 136,736 | 4,096 | central |
| 32768 | 4096 | 3884 | 3980 | is_small | 24,576 | 0 | 7,864 | 65,536 | 269,456 | 8,192 | central |
| 32768 | 8192 | 7266 | 7699 | is_seq | 40,960 | 98,307 | 14,965 | 131,072 | 812,532 | 16,384 | central |
| 32768 | 16384 | 12881 | 14304 | is_seq | 81,920 | 98,307 | 27,185 | 262,144 | 1,157,080 | 32,768 | central |
| 32768 | 32768 | 20692 | 24506 | is_seq | 163,840 | 98,307 | 45,198 | 524,288 | 1,676,608 | 65,536 | central |
| 32 | 1024 | 32 | 48 | is_seq | 5,120 | 99 | 80 | 6,144 | 6,520 | 2,048 | central |
| 32 | 2048 | 32 | 51 | is_seq | 10,240 | 99 | 83 | 12,288 | 10,676 | 2,144 | histogram |
| 32 | 8192 | 32 | 50 | is_seq | 40,960 | 99 | 82 | 49,152 | 35,232 | 2,112 | histogram |
| 32 | 32768 | 32 | 55 | is_seq | 163,840 | 99 | 87 | 196,608 | 133,636 | 2,272 | histogram |

The histogram protocol sends fewer scalars than shipping the items iff `N > P(C + 2T)`. At `C = 32768`
that never happens in this range, so the guard keeps the central protocol. At small `C` (the GPUTreeShap regime) it wins from
`N = 2048` on: wire becomes `N`-independent (`≈ 2,100` scalars versus `2N`).

**Small-`N` guard (zero regression at `N = 1024`).** The dense path pays a per-call `O(C)` cost (about
20–30 µs at `C = 32768`) and alone loses at `N = 1024` (up to 1.86× slower than the best `std::set`
baseline). Rule: **use `is_small` (radix sort + lazily cleaned persistent buckets, no per-call `O(C)`)
when `4N < C`, else `is_seq`.** Worst ratio over five distributions (time / best of four baselines,
warm calls, `benchmarks/g2_bfd/RESULTS.md` §6):

| N | 16 | 64 | 256 | 1024 | 2048 | 4096 | 8192 | 16384 | 32768 |
|---|---|---|---|---|---|---|---|---|---|
| dense `is_seq` | 67.2 | 21.5 | 5.32 | 1.86 | 1.23 | 1.04 | 0.93 | 0.68 | 0.49 |
| guarded `is_auto` | 1.08 | 1.42 | 1.06 | **0.95** | 0.87 | 0.78 | 0.93 | 0.68 | 0.49 |

At `N = 1024` the guarded path is no slower than any baseline (worst case 0.95, a tie on
`uniform{C/4..C/2}`). For `N < 1024` (outside the required range) it can be up to 1.42× slower than a
plain `std::sort` + `std::set` on 64 items, a 1 µs difference. A cold single call (fresh allocation) at
`N = 1024` roughly ties.

**Large `N`** (`C = 32768`, best of 5–7 warm runs, ms):

| N | best baseline | `is_seq` | `is_fused` | `is_par` 8 threads | `is_seq` speed-up |
|---|---|---|---|---|---|
| 10^5 | 2.7–7.0 | 0.25–2.59 | 0.13–2.71 | 0.14–2.30 | 2.2–16.8× |
| 10^6 | 26.6–83.7 | 4.5–12.5 | 1.2–5.2 | 0.6–4.7 | 2.9–9.2× |
| 5·10^6 | 136–576 | 20–52 | 6.0–14.2 | 3.5–12.7 | 5.5–13.3× |

Single-thread phase split at `N = 10^6`: counting sort 1.4–7.6 ms, state machine 0.01–2.6 ms (9–20 ns per
`T + D` step, independent of `N`), expansion 0.8–4.2 ms.

*Hardware and threads.* The machine is a Xeon Platinum 8488C with 8 physical cores × 2 SMT = 16 logical CPUs
under a 14-CPU cgroup quota, shared with other jobs (load 4–7). The environment default
`OMP_NUM_THREADS=2` was overridden explicitly inside the benchmark driver for the 2/4/8/16-thread rows only.
The 16-thread rows are SMT, not 16-core scaling, and use `OMP_WAIT_POLICY=passive`. Spinning waits exceed the
quota, throttle the cgroup and inflate those rows by up to 10×. Parallel speed-up is bounded by the
sequential state machine: geometric mean 4.0–4.6× at 8 threads for `N = 5·10^6`.

*Verification volume.* Every C++ variant (11 of them) matches a literal `O(N·bins)` REF-BFD on 500,000
fuzz instances, and 20,000 under ASan/UBSan. Python IS-BFD matches the naive reference on 33,000 random
plus 1,794 exhaustive instances and the tree on 124 mid-size ones. C++ and Python agree on 47 shared
instances, including three at `N = 10^6`. The pytest gate recompiles `bfd.cpp` and re-checks it
(`test_cpp_variants_bit_identical`).

## 10. Status of the claims

| claim | status |
|---|---|
| 1–4, 6 | proved (§3); machine-checked bit-for-bit |
| 5 | proved; independent pairs implementation in the test agrees record for record; `N > 10^14` handled |
| 7(a) | proved |
| 7(b) | proved (§7; proof by g-precision, checked by the coordinator); sharp (kill G2-K5); exhaustive toy-format checks |

## 11. Drop-in implementation (gate 4)

`impl/g2_interval_sweep_bfd.py` (153 lines, numpy only):
* `bfd(weights, C) -> (bins, nbins)` is bit-identical to REF-BFD;
* `bfd_records(pairs, C)` and `bfd_bin_count(pairs, C)` are the high-multiplicity form;
* `float32_residuals_exact(weights, C)` is the claim-7 guard: it says whether a binary32-residual kernel
  is safe.

Constants: `SMALL_N_FACTOR = 4` (use a comparison sort and never allocate a length-`C` table when
`4N < C`) and `FLOAT32_N_HORIZON = 65794`. Production-speed code is the C++17/OpenMP
`benchmarks/g2_bfd/bfd.cpp` (`is_auto`), which the test recompiles and cross-checks.

Tests (`test_impl_*`) run the module directly against the literal `O(N·bins)` oracle on 2,500 instances,
covering both guard branches, and against the tree reference at `N` up to 60,000. They also check the
float guard on the kill G2-K5 instance.
