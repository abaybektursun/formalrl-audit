# H6 — batched-prefix bitwise tree attention: rules and proofs

Implementation: `impl/h6_batched_prefix_tree_attention.py`. Tests: `verify/test_thm_h6_batched_prefix_tree_attention.py`
(37 tests, 7–13 s depending on machine load). Benchmark: `benchmarks/h6_tree_attn/`. Builds on THM-H1 Thm 2 (aligned blocks (A) plus a
row-deterministic kernel (R) give a bitwise forward) and Thm 3 (path-summed cotangents).

## 1. Owner rule and the straddling tile

Key blocks are `[jK, (j+1)K)` in absolute path positions, with K = BLOCK_K = 64 in every schedule. For a query at path
position t on node v and a block j with jK ≤ t, the **owner** is the node of path(v) that holds position
`e(j,t) = min((j+1)K − 1, t)`.

**Lemma 1.** Rows with the same owner o for block j attend exactly the key rows `idx[o][jK : (j+1)K]`. Only per-row
causal and window masks differ.

*Proof.* Key positions that are not masked are `≤ e(j,t)`, and all of them lie on path(o). The pool rows of path(o) are
common to every path through o. ∎

Work item (j, o) therefore loads one key tile for all of its rows. There are two cases:

* **Block inside node u.** Here (j+1)K − 1 < end(u). The owner is u for every row of subtree(u) with t ≥ jK, so it is
  one item shared by all branches below u.
* **Straddling block at a fork u → {c_b}.** It holds both end(u) − 1 and end(u). A branch row's owner is the child
  c_b, or a deeper node for short edges, because position (j+1)K − 1 lies in the branch. The tile is
  `prefix tail (P mod K rows) ‖ branch head` and differs per branch, so it is processed **per branch**. Rows of u itself
  own the block with only u's keys.

Splitting the straddling tile at the fork, so that the prefix part is shared and the branch part separate, is H1's
`segment` blocking. That changes the per-row op order: the test `test_sharing_a_split_straddle_tile_breaks_bitwise`
finds nonzero differences of at most 8 ulp-scale.

## 2. Bitwise forward

**Theorem 1.** `fwd_stacked` equals H1 `attn_fwd(det=True)` (any Bq) and the flattened model bit for bit. This holds for
any tree, window W, sink (including −∞), block size and number format.

*Proof.* Items are executed in increasing j. Each row belongs to exactly one item per block it needs: the item (j, owner)
for every j with jK ≤ t ≤ (j+1)K + W − 2. That is the same set of blocks H1 visits, minus blocks that are fully masked
for this row. H1 treats those as exact no-ops (`act = False` leaves m, l and acc unchanged). The tile body `_fwd_tile` is
H1's block body, op for op, and every operation in it is per row:

* `_scores` accumulates over channels in a fixed order;
* `max` is exact;
* `_rowsum` and `_pv` accumulate over columns in order;
* masked columns contribute an exact +0 or are skipped.

The column ranges differ from H1's (H1 trims them to `[max(jK,lo), min((j+1)K,hi))`), but that only adds masked
columns. Those are no-ops, because `P ≥ 0`, so `+0 + x = x`, and the accumulators never hold −0. So each row runs the
identical IEEE op sequence. H1 Thm 2 then gives equality with the flattened model. ∎

The (m, l, acc) state of a row is carried across items. In the hardware mapping it stays in registers: a cluster of
≤ 16 CTAs, one per branch query tile, receives each shared prefix tile by TMA multicast. The straddling and branch tiles
are loaded per CTA.

## 3. Fixed-order dK/dV accumulation (backward)

Fixed order: the contributions to dK[p] and dV[p] are added **one query row at a time**, in the order (preorder rank of
the row's node, position). Every per-row term (`dS_tp q_t`, `P_tp dO_t`) is computed with row-deterministic ops, so it
is identical in both schedules.

**Theorem 2.** `bwd_stacked` equals `bwd_pernode` bit for bit (dq, dk, dv, ds).

*Proof.*

* **dk, dv.** The items of block j partition the rows that need block j. Each item's rows form a contiguous preorder
  range. An item whose owner holds the end of the block contains all rows of the owner's subtree that need j. An
  "own-rows-only" item contains just node o, and o precedes its subtree. Sorting the items of block j by the rank of
  their first node and concatenating them therefore gives the preorder row order. `bwd_pernode` visits nodes in
  preorder, rows in position order, and blocks inside each chunk, so for every key it produces the same sequence of
  additions.
* **Masked rows** add `0·x = ±0`, and acc + ±0 = acc because acc starts at +0 and never becomes −0.
* **dq.** dq_t sums its per-block terms in increasing j in both schedules, and each term is the same `_pv` over a
  column set that differs only by masked, skipped columns.
* **ds.** ds is a per-row vector, reduced once in pool order in both schedules. ∎

Hardware mapping: this is a KV-stationary backward. One CTA owns a prefix KV tile and its fp32 dK/dV tile in SRAM, and
streams the query tiles of every branch through it in the fixed order. dK/dV is written once. The per-node schedule
instead has B branch passes, each doing a read-modify-write of fp32 partial sums. The same order makes the result
independent of the branch count and of how the work is sharded. fp64 mode matches a dense binary64 oracle to < 1e−11
for both `det=True` and `det=False` (BLAS).

## 4. Byte / FLOP model and guard

Each item has s query nodes, of which `own ∈ {0,1}` is the owner's own rows. When there are ≥ 2 descendant nodes, the
per-node schedule streams the tile s times and the stacked schedule streams it `own + ⌈(s − own)/16⌉` times. FLOPs are
identical in both schedules.

**Closed form for a fork** (`fork_counts`): prefix P, B branches of L tokens, K = 64, `J = ⌊P/K⌋`, `Pr = P mod K`,
`sh = [B ≥ 2 and J ≥ 1]`.

* shared pairs `F_sh = sh·B·L·J·K`;
* shared KV rows: per-node `sh·B·J·K`, stacked `sh·⌈B/16⌉·J·K`;
* rest pairs `K(JP − K·J(J−1)/2) + Pr² + B·Σ_{j=J}^{⌊(P+L−1)/K⌋} (P+L−max(P,jK))·min(K, P+L−jK) + (1−sh)·B·L·J·K`;
* rest KV rows `P + B(Pr + L) + (1−sh)·B·J·K`.

This equals the counts read off the schedule exactly (`test_closed_form_fork_guard_equals_schedule_model`). The saving
is `(B−1)·J·K` rows for B ≤ 16. In bytes that is `kvrow = 4·D·nkv` per row in the forward and `20·D·nkv` per row in the
backward.

**Time.** Phase-sum roofline: the shared phase plus the rest, each `max(FLOPs/F, bytes/BW)`, with F = 989e12 and
BW = 3.35e12. The stacked shared phase pays an assumed `STACK_SYNC_FRAC = 5 %` (cluster barrier, multicast latency,
branch imbalance). Without such a term the model could never predict the slowdowns reported at low sharing (§6).

**Guard `plan_fork(B, P, L, D, H, nkv)`**, a function of B, the prefix length, the suffix length and D:

* `B < 2` or `P < K`: nothing is shared, the bytes are identical, choose `pernode` (exactly 1.000).
* **Suffix-length screen.** The shared-phase intensity is `g·L` FLOP/B in the forward and `g·L/2` in the backward.
  If `g·L ≥ 2R`, with R = F/BW = 295, both directions are compute-bound and the speedup is
  `≤ 1/(1+STACK_SYNC_FRAC·share) < 1`, so choose `pernode`. This covers g = 1 with L ≥ 1024 and g = 4 with L ≥ 256.
* **Prefix-share effect.** Otherwise choose `stacked` iff the modelled speedup is ≥ 1.02. The saved time is about
  `(B−1)·P·kvrow/BW`, while the unchanged rest contains the prefix's own `≈ P²/2` compute-bound pairs. At a fixed L the
  gain therefore falls once P ≫ B·L: a high prefix share dilutes the gain relative to H1's tree baseline. Very short
  prefixes gain little, because the query-side bytes and the per-branch straddling tiles are not shared.
* D enters through the tile choice and the bytes. In the speedup it cancels to < 0.007, and the D = 64 and D = 128
  decisions are identical in all 1120 map cells.
* For general trees, `plan(T)` uses the same roofline on schedule counts.

The full decision map is in `benchmarks/h6_tree_attn/RESULTS.md` (marked **fb** where the guard falls back). In
summary, stacking pays (> 1.15×, B ≥ 4) for MHA with L ≤ 256 and for GQA g = 4 with L ≤ 64. It falls back for
L ≥ 1024 (MHA) and L ≥ 256 (g = 4), and in parts of L = 512 (MHA) and L = 128 (g = 4). Because both schedules are
bitwise equal, the guard's choice never changes the numbers, only the time.

## 5. Limitations

* numpy reference: the `det=True` kernels use sequential loops. The numpy timings mostly measure loop overhead, not HBM
  traffic.
* There is no GPU measurement. CLUSTER_MAX = 16 assumes Hopper non-portable clusters; portable clusters of 8 give
  ⌈B/8⌉ streams.
* The bitwise backward assumes the per-node reference uses the same row-sequential microkernel. H1 `attn_bwd` uses BLAS
  GEMMs and is exact only in ℝ.

## 6. Prior art (from `notes/coord-4/literature/prior_art_w2_H3_G6_H6.md`)

* **Prefix KV read once, inference.**
  * Hydragen (arXiv 2402.05099), §3.1–3.2: prefix/suffix split with LSE merge; all queries batched against the prefix.
  * FlashInfer cascade inference (blog 2024-02-02; arXiv 2501.01005): merge of (v, LSE) states.
  * ChunkAttention (arXiv 2402.15220) and DEFT (arXiv 2404.00242).

  All are exact in real arithmetic only. An LSE merge of separately reduced prefix and suffix states is *not* the
  sequential online-softmax order, so it is not bitwise equal to the flattened model. H6 instead carries (m, l, acc)
  through the blocks in absolute order.
* **Training with shared-prefix forward and backward.**
  * Tree Training (arXiv 2511.00413): §4.3 concedes a different accumulation order (bf16).
  * Prefix Grouper (arXiv 2506.05433): its suffix call replicates the prefix KV, so the KV is not read once.
  * AReaL-DTA (arXiv 2602.00482): slowdowns of 0.58× and 0.62× at low compression.
  * Schedule-Level Shared-Prefix Reuse (arXiv 2606.01143): gK/gV of the prefix accumulated across suffix micro-batches;
    §6 explicitly targets "numerical agreement … rather than bitwise identity"; Table 4 gives 1.13–3.80× at
    N = 4–16 against the flattened baseline, and 0.948× with compile at 2k/10k, N = 4.
  * FlashMask (arXiv 2410.01359): column-sparse masks.
  * HARTS (arXiv 2608.28158).

  No source claims or tests bitwise equality.
* **Closest stated mechanism.** Thinking Machines, "Defeating Nondeterminism in LLM Inference" (2025-09-10): use a
  fixed split size with a consistent KV layout, because boundary blocks change the reduction order. That is the
  inference analogue of H1's aligned-block condition and of the straddling-tile rule.
* **What H6 adds.** The owner rule, which makes the straddling tile per branch, with a bitwise-equality proof for
  forward *and* backward. The fixed preorder row order for the dK/dV accumulation, also bitwise. Tests on random
  non-preorder forests, windows, sinks, and (1,8,7) and underflow inputs. A guard over (B, P, L, D, g) relative to
  the *tree* baseline. That baseline explains why our incremental gains shrink with prefix share while the published
  gains, measured over the flattened baseline, grow.
