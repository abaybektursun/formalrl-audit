# THM-H6 — Batched-Prefix Tree Attention that is Bitwise Equal to the Flattened Model, with Fixed-Order Prefix dK/dV and a Roofline Guard

**Problem:** H6 (Track H, priority 1; follow-up of THM-H1 Thm 2). **Coordinator:** math-swarm-4-combinatorial-unification.
**Sources:**
* `notes/coord-4/h6_proofs.md` and `benchmarks/h6_tree_attn/RESULTS.md` (h6-kernel);
* `notes/coord-4/literature/prior_art_w2_H3_G6_H6.md`;
* `theorems/THM-H1-shared-prefix-engine.md` (another coordinator; reused, not modified).

**Drop-in:** `impl/h6_batched_prefix_tree_attention.py` (249 lines). **Test:** `verify/test_thm_h6_batched_prefix_tree_attention.py`.

## 0. Actionable summary

* **Schedule.** Key blocks are `[jK, (j+1)K)` in **absolute path positions** (`K = 64`). For each block, the
  queries are grouped by *owner*: the node holding position `min((j+1)K − 1, t)`.
  * A block that lies inside a node is **one work item shared by every branch below it**: all descendant
    query rows are stacked against one key-tile load.
  * The block that **straddles a fork** is processed **per branch**.
* **Forward:** H1's tile body is reused op for op, so the result is **bitwise equal** to H1's per-node forward
  and to the flattened model. This holds for any tree, sliding window, sink and number format (binary32,
  bf16/(1,8,7)).
* **Backward:** KV-stationary. Each prefix KV tile keeps its fp32 dK/dV in SRAM and streams every branch's
  query tiles through it, adding contributions **one query row at a time in (preorder node rank, position)
  order**. The result is bitwise equal to the per-node backward using the same row kernel, independent of
  branch count and sharding.
* **SRAM per tile** (`K = 64`):

  | D | forward | backward |
  |---|---|---|
  | 64 | 113 KiB | 112.5 KiB |
  | 128 | 128.5 KiB | 144.3 KiB |
  | 192 | 184.5 KiB | 176.1 KiB |

  All are ≤ 192 KiB.
* **Guard** (`plan_fork(B, P, L, D, H, n_kv)`; closed form, identical to the schedule-derived counts). Fall back
  to H1's per-node kernel when any of these holds:
  * `B < 2` or `P < K`: nothing is shared, speedup exactly 1.000×;
  * **the suffix is too long:** `g·L ≥ 590` (twice the 295 FLOP/byte roofline knee). The per-node schedule is then
    compute-bound both ways, and stacking would be a modelled 0.96–0.99× slowdown;
  * the modelled forward-plus-backward gain is below 1.02×, including an assumed 5% stacking/synchronisation
    overhead (`STACK_SYNC_FRAC`, to be calibrated on hardware).

  Decision map (1,120 cells; D = 64 and D = 128 give identical decisions):

  | case | decision |
  |---|---|
  | MHA, `L ≤ 256` | stack for every `P` with `B ≥ 2` (1.18–5.43× at `B = 16`) |
  | MHA, `L = 512` | partial |
  | MHA, `L ≥ 1024` | always fall back |
  | GQA `g = 4`, `L ≤ 64` | stack, except small `B` at `P ≥ 16k` |
  | GQA `g = 4`, `L = 128` | mostly fall back |
  | GQA `g = 4`, `L ≥ 256` | always fall back |

  Both schedules are bitwise equal, so the guard changes only time, never numbers. Unlike published
  prefix-sharing gains, which are measured against a flattened baseline that recomputes the prefix, our
  baseline (H1) already computes the prefix once. Only the KV-traffic saving remains, which is why the gain
  falls as the prefix share grows.

## 1. Statements

**Lemma 1 (owner rule).** Rows with the same owner `o` for block `j` attend exactly the key rows
`idx[o][jK:(j+1)K]`; only per-row causal and window masks differ.
*Proof.* The unmasked keys of a row at position `t` are at positions `≤ e(j, t) = min((j+1)K−1, t)`, all on
`path(o)`, and every path through `o` shares those pool rows. ∎

**Consequence (the straddling tile).** At a fork `u → {c_b}`, the block holding both `end(u) − 1` and `end(u)`
is `prefix tail ‖ branch head`, which differs per branch, so it must be processed per branch. Splitting it
into a shared prefix part and a per-branch part changes the per-row operation order. That is H1's
"segment" blocking, which the test shows is **not** bitwise (differences of a few ulp).

**Theorem 1 (bitwise forward).** `fwd_stacked` equals H1 `attn_fwd(det=True)` and the flattened model bit
for bit.
*Proof.* Each row belongs to exactly one item per block it needs: the same set H1 visits, minus fully
masked blocks, which are exact no-ops in H1. Items run in increasing `j`, and the tile body performs H1's
per-row operations in H1's order. The extra masked columns contribute an exact `+0`, and the accumulators
never hold `−0`. So every row executes the identical IEEE operation sequence, and H1 Thm 2 gives equality with
the flattened model. ∎

**Theorem 2 (bitwise backward).** `bwd_stacked` equals `bwd_pernode` bit for bit for `dq`, `dk`, `dv` and `ds`.
*Proof.* The items of block `j` partition its rows into contiguous preorder ranges, and the owner precedes
its subtree. Concatenating the items by first-node rank reproduces the per-node preorder row order. Each
per-row term (`dS_tp q_t`, `P_tp dO_t`) is row-deterministic, so the sequence of additions into each
`dK[p]`, `dV[p]` is identical; masked rows add `±0` to an accumulator that is never `−0`. `dq_t` sums its
block terms in increasing `j` in both schedules. ∎
(H1's own `attn_bwd` uses BLAS and matches only in exact arithmetic; in fp64 mode everything is within
1e-11 of a dense binary64 oracle.)

**Proposition 3 (bytes, FLOPs, intensity).** For a fork with `B ≤ 16` branches over a prefix of length `P`,
the forward saves `(B−1)·⌊P/K⌋·K` key rows, i.e. `(B−1)·⌊P/K⌋·K·4·D·n_kv` bytes, and the backward saves
`20·D·n_kv` per row. This matches all 576 benchmark cases exactly. FLOPs are unchanged. Shared-phase
arithmetic intensity rises from `g·L` to `g·L·min(B, 16)` FLOP per KV byte (`g` = query heads per KV head,
`L` = branch length).

**Corollary 4 (when it pays).** The whole-layer gain needs the per-node schedule to be memory-bound,
`g·L < 295` (roofline knee at 989 TFLOP/s and 3.35 TB/s).

## 2. Modelled whole-layer speedup (fwd + bwd, D = 128, MHA g = 1, L = 128; roofline model, not a GPU measurement)

| P | B=1 | B=4 | B=8 | B=16 |
|---|---|---|---|---|
| 1024 | 1.00 | 1.82 | 2.15 | 2.36 |
| 4096 | 1.00 | 1.55 | 1.97 | 2.45 |
| 16384 | 1.00 | 1.17 | 1.33 | 1.59 |
| 32768 | 1.00 | 1.09 | 1.17 | 1.33 |

The shared phase alone is 3.56–3.95×. Under GQA (`g = 4`) or with long branches (`L = 1024`) the gain is at
most 1.07× and the guard keeps the per-node schedule. Under a fully overlapped model the gains at
`P ≥ 16384` vanish.

**Verdict on the target (> 1.15× for B ≥ 4, zero regression at B = 1).**
* Zero regression at `B = 1`: met everywhere.
* `> 1.15×` for `B ≥ 4`: met in the memory-bound regime (MHA, short branches), except `B = 4` at `P = 32768`
  (1.09×). Not met for GQA `g = 4` or `L = 1024`; there the prefix's own causal attention is compute-bound.

This regime dependence matches the literature (1.13–3.8× reported, and slowdowns at low sharing).

## 3. Prior art

Prefix-batched attention is known for inference (Hydragen, FlashInfer cascade, RadixAttention) and for
training with a backward pass (Tree Training, Prefix Grouper, AReaL-DTA, arXiv 2606.01143). **None is
bitwise equal to the flattened computation**; 2606.01143 explicitly gives that up. New here:
* the owner rule with per-branch straddling tiles;
* the bitwise forward and fixed-order KV-stationary backward theorems;
* the exact byte model with a guard that never changes the numbers.

## 4. Refuted shortcuts (kills H6-1, H6-2)

* **H6-1:** splitting the straddling tile at the fork (the literal Hydragen form) is not bitwise: 19 of 50 rows
  differ. The owner rule has 0 mismatches over 250 adversarial fuzz trees.
* **H6-2:** prefix dK/dV accumulation is order-dependent: 24 orders give 12 bit patterns. Only the fixed
  (preorder, position) order is reproducible, and it matches the row-kernel per-node backward, not H1's
  GEMM backward.

## 5. Limitations

* The speedups come from a roofline model; the numpy timings are dominated by Python overhead (about 1.5×
  already at `B = 1`).
* More than 16 branches need a second multicast group.
* The guard's host-side planning costs about 0.15 ms at `P = 1024`, more than the modelled kernel time
  (0.09 ms), so **compute the plan once per tree structure and cache it**, not once per layer or step.
* With a sliding window `W`, the shared saving is `(B−1)·min(P, W)·K`-scale rather than `(B−1)·P` (8× smaller at
  `W = 4096`, `P = 32768`). The guard's model must use the window.
* An independent re-evaluation of the cost model (w2-hunter) gave 1.10× at `B = 8`, `P = 32768`, against 1.17×
  in the table above; the difference comes from model constants. Treat values near 1.15× as uncertain.
* Bitwise equality is relative to the row-deterministic H1 kernel, not to arbitrary vendor kernels.
