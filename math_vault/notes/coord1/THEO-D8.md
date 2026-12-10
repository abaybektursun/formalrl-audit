# THEO-D8 — clipped student tail inside the streamed fused softcapped head (in-pass λ, certificate, exact fallback)

Agent `theo-d8` (coord1 wave 3, D8 §3 optional extension of `notes/coord1/BRIEF_W3.md`). Everything is in
`/workspace/claude-work/scratch/coord1/theo-d8/`:

| file | content |
|---|---|
| `d8_clipped_tail.py` | numpy reference with documented API for porting into `impl/d8_topk_distill_head.py` (§7); uses the verified D7 helpers `_logits`, `_cap`, `_Prec` |
| `d8_dense_ref.py` | independent dense binary64 oracle: full-row softmax, exact water-filling on the whole tail (bisection, then the exact linear solve, then a KKT check), loss and gradient through the softcap into h, W, b |
| `d8_gen.py` | THEO-D2 production teacher/student families (copied from `theo-d2/prod_study.py`) plus 2 adversarial families |
| `test_d8_clipped_tail.py` | 33 tests, 3.7 s: `OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 python -m pytest -q test_d8_clipped_tail.py` |
| `prod_cert_study.py`, `prod_cert_tables.py` → `prod_cert_*.json`, `prod_cert_tables.out` | certificate rate, fallback passes, exactness, binary32 behaviour; 459 records at M ∈ {131072, 202048, 262144}, K ∈ {32, 64, 128} |
| `cost_study.py` → `cost_study.out` | forward comparison cost of the candidate structure under 3 vocab orders |
| `stress.py` / `stress_passes.py` → `.out` | 3000 random instances (×2 rows) incl. heavily tied integer logits |
| `proj_check.py`, `viol_check.py`, `bf16_parity.py` → `.out` | binary32 μ-projection effect, certificate slack, (1,8,7) parity |

Labels: **PROVED** (proof here), **VERIFIED** (numerically; script and precision stated), **CONJECTURED**.

## 0. Summary

| # | statement | status |
|---|---|---|
| S1 | **Per-row forward state:** online max `m`; residual tail sum `R` (direct, every term ≥ 0); the `mc` largest tail logits (values only, no indices); the `mlo` smallest (`mlo = 1`: running min); the K gathered logits. This is an exact monoid under tiling, any processing order and vocabulary sharding. `Z_tail = R + Σ_heap e^{v−m}` is still a direct sum, so the brief's "no 1 − Σ" property holds | PROVED Thm 1; VERIFIED `test_monoid_state_exact_and_shard_merge` |
| S2 | **λ from the candidates:** after the pass, λ for `q̂_j = clip(λp_j, ℓ, c)` is solved exactly in O(mc·(mlo+1)) per row (a pattern scan with suffix sums). **Certificate:** capped count `A < mc` and floored count `B < mlo` (with `mlo = 1`: `λ p_min ≥ ℓ`). When it holds, the candidate root *is* the water-filling root | PROVED Thm 2 |
| S3 | A priori, `#capped ≤ ⌊ε/c⌋` (`ε/c = e^{log Z_tail^q − y_K}` is known before the pass). If the candidate root is uncertified, it is still a lower bound `λ_C ≤ λ*` whenever no floor binds, and this holds for any candidate subset | PROVED Lemma 3; VERIFIED 399/399 cases |
| S4 | **Fallback:** safeguarded Newton on the clip pattern, one streaming pass per iteration over the staged logits (0 MACs). From `λ_C` it is monotone and exact without floors, with `≤ A* − A_0 + 2` passes. With floors it terminates finitely, and the stopping rule implies exactness | PROVED Thm 4 |
| S5 | **Loss and gradient.** The loss is the non-negative form `L = Σ_I q_i φ(t_i) + c Σ_cap φ(t_j) + ℓ Σ_flo φ(t_j) + ε_free φ(−log λ)`; every free cell collapses into the last term. The gradient is `z̄_j = p_j − q̂_j = −p_j expm1(−t_j)` (Danskin, no differentiation through λ). Each cell's log-ratio has the shared-shift form "(student log − teacher log) − sh". The μ-projection removes the common-shift error. If nothing clips, the loss reduces exactly to the D8 bucket loss | PROVED Thm 5; VERIFIED (FD, mpmath) |
| S6 | **The clip pattern is a threshold on z:** capped ⇔ `z_j ≥ θ_hi = y_K + sh − log λ`; floored ⇔ `z_j ≤ θ_lo = −τ_q + sh − log λ`. The backward needs per row `(logZp, sh, log λ, θ_hi, θ_lo, μ, w)`, i.e. **+2 scalars** over the unclipped head (θ_hi, θ_lo, both derived from the oracle's `y_K`, `τ_q`). It needs **0 extra wire**, and per element **+2 compares + 2 selects** | PROVED (Thm 5) |
| S7 | **Exactness.** Binary64 against the dense binary64 oracle: loss ≤ 2.9e-14 relative, `|Δ log λ|` ≤ 6.8e-14 at M up to 262144 (asserted < 1e-11 up to M = 32768, K ∈ {32, 64, 128}). Fused head (h, W, b): loss and grads < 1e-11 asserted (measured ≲ 1e-15) | VERIFIED |
| S8 | **Certificate rate (405 realistic production records):** mc = 128: **100 %** (0 extra passes); mc = 64: 95.8 %; mc = 32: 91.6 %; mc = 8: 62.5 %. Failures cost 2–4 passes (mean 1.9–2.9). The largest #capped seen was 109 | VERIFIED `prod_cert_tables.out` |
| S9 | **Adversarial families (fallback exercised):** flat teacher tail (45k–93k capped) → 6 passes; strong teacher softcap τ_q = 3 (12k–25k capped, 70k–143k floored) → 7–8 passes. All exact | VERIFIED |
| S10 | **Binary32 path** (state, finalize, Newton in binary32): same mode as binary64 in 100 %; λ relative error ≤ 4.7e-6; loss ≤ 6.0e-6. The μ-projection cuts the worst binary32 ℓ1 gradient error from 1.4e-5 to 2.4e-6. (1,8,7) fused: kernel-only hbar/Wbar 0.32u–0.49u (the du cast, as in D7), loss ≤ 3.1e-7 | VERIFIED |
| S11 | **Cost.** Extra state per row: mc + mlo floats (heap form, 516 B at mc = 128) or 2mc + mlo + 1 (port's buffered form, 1032 B). Forward: +1 compare (admission filter, folded into the base tail mask) + 1 min per element, and **0 extra exp**. Compactions cost 0.06–0.32 compare-exchanges per element in realistic vocab orders (40 in the adversarial ascending order → `COMPACTION_BUDGET = 64` guard). SRAM at BT = 32, K = 128, mc = 128: fwd 169.5 KiB, bwd 161.4 KiB ≤ 192 KiB. **0 extra MACs** at every N, including 1024 | PROVED counts; VERIFIED `cost_study.out` |

## 1. Setting

Student logits `z = τ tanh((hWᵀ + b)/τ)` are streamed over vocab tiles (D7); `p = softmax(z)`. The teacher oracle sends, per row,
`I` (top-K indices), `y_I`, `logZq`, `logZtq = log Z_tail^q` (directly accumulated, binary32): the wire is 2K + 2. The teacher softcap
`τ_q` is a global constant (`τ_q = ∞`: no floor). Derived without extra wire:
`y_K = min y_I`, `c = e^{y_K − logZq}` (cap), `ℓ = e^{−τ_q − logZq}` (floor), `ε = e^{logZtq − logZq}`, `n = M − K`.
Consistent teacher tails `Q = {ℓ ≤ q̂_j ≤ c, Σ_T q̂_j = ε}` (non-empty: `nℓ ≤ ε ≤ nc`).
Loss per row: `L(z) = min_{q̂∈Q} KL(q_I ∪ q̂ ‖ p)`. By THM-D2 Thm 2 the minimiser is `q̂* = clip(λ* p_T, ℓ, c)` with `G(λ*) = ε`, where
`G(λ) = Σ_T clip(λp_j, ℓ, c)` is continuous, nondecreasing and piecewise linear, and q̂* is unique.
Why clip: THM-D2 §0. On the 405-record study the clipped tail is never more than 0.5 % worse than the bucket (unclipped) tail and up to 6.4× better.
It is a certified lower bound on the true divergence for every consistent teacher, and is ≥ the bucket value.

## 2. Algorithm

### 2.1 Forward pass (one sweep per row tile, no extra GEMM)

Per row, alongside the base D8 accumulators:

| state | size | update per vocab tile |
|---|---|---|
| `m` | 1 | `m' = max(m, rowmax z)`; rescale `R` by `e^{m−m'}` (shared with the base LSE) |
| `R` | 1 (replaces base `Z_T`) | `+= Σ e^{z−m'}` over tail elements **not** admitted, plus over elements evicted from the candidate structure |
| candidates | `mc` (heap form) / `2mc + 1` (buffered form: buffer + threshold `thr`) | **port:** `adm = tail & (z > thr)`; append admitted; on overflow compact to the mc largest (bitonic sort), add evictions to R, `thr :=` mc-th largest |
| `bot` | `mlo` (= 1: running min) | `min` over tail elements |
| `x_I` | K | gather (base D8) |

Each tail element's exponential is computed exactly once: when it is rejected, when it is evicted, or at finalize if it ends in the heap.
Compaction-budget guard: when a row reaches `COMPACTION_BUDGET = 64` compactions it sets `thr = +∞` (everything then goes into R) and is marked *stale*. A stale row is routed to the fallback; this stays exact by Lemma 3(b) and Thm 4.
Vocabulary shards merge exactly (`state_merge`): top-mc of the union, R summed with rescaling, plus the evictions.

### 2.2 Finalize (per row, O(mc·(mlo+1)) scalar work)

1. Flush: heap = mc largest of the buffer, the rest goes into R. Sort the heap (descending).
   Then `s_T = R + Σ_heap e^{v−m}` (direct), `logZp = m + log(s_T + Σ_I e^{x_i−m})`, `sh = logZp − logZq`.
2. Candidate list `E` = heap (descending) followed by the `be = min(mlo, n − mc)` smallest (descending).
   The non-candidate mass `R_nc = R − Σ_bottom e^{v−m}`; this subtraction is benign because the bottom candidates are the smallest masses.
3. Pattern scan over capped prefix `A ∈ [0, mc]` and floored suffix `B ∈ [0, be]`:
   `log λ_{A,B} = (logZtq − m + sh) + log1p(−(A c + B ℓ)/ε) − log S_{A,B}`, with `S_{A,B} = R_nc + Σ_{free list} e^{v−m}`.
   Pick the pattern that is consistent with the thresholds `θ_hi`, `θ_lo`, then recompute `S` directly on that pattern and λ from it.
4. **Certificate** (Thm 2): `A < mc` and `B < be`, the consistency slack is ≤ tol, and the row is not stale. Rows with
   `n c ≤ ε` (all capped) or `n ℓ ≥ ε` (all floored) are degenerate: Q is a single point, and they take one evaluation pass.
5. Loss (NN form, Thm 5) from the K slots, the clipped list entries and the free term.
   Projection scalar `μ = Σ_I(−p_i expm1(−t_i)) + Σ_clipped(−p_j expm1(−t_j)) − expm1(log λ)·S_free`.
6. Backward scalars: `θ_hi = y_K + sh − log λ` and `θ_lo = −τ_q + sh − log λ`.

### 2.3 Fallback (uncertified rows only)

Each Newton pass streams the row's staged pre-cap logits; on D7's stage path this needs no GEMM. It accumulates 6 per-row statistics at the
current λ: `A = #{z ≥ θ_hi}`, `B = #{z ≤ θ_lo}`, `S_free` (direct), `Φ_c = Σ_cap φ(t)`, `Φ_ℓ = Σ_flo φ(t)`, `G_clip = Σ_clipped −p expm1(−t)`.
Update: `λ ← (ε − Ac − Bℓ)/S_free` when that lies inside the bracket, else bisect.
The bracket starts at `lo = log((ε − nℓ)/p_T)` (where G ≤ ε) and `hi = log(c/p_min)` (where G = nc ≥ ε).
Stop when the pattern repeats after an accepted Newton step (this is exact), or when `|G − ε| ≤ tol·ε`. The loss and μ come from the last pass's statistics.

### 2.4 Backward (second pass)

Per element: `p = e^{z − logZp}`, and
`t = select(z ≥ θ_hi, (z − y_K) − sh, select(z ≤ θ_lo, (z + τ_q) − sh, −log λ))` (on I slots: `(z − y_i) − sh`).
Then `z̄ = w·(−p·expm1(−t) − μ·p)`, `du = z̄·sech²(u/τ)`, and `hbar += du W`, `Wbar += duᵀ h`, `bbar += Σ du` (D7 nest).
A port without the per-element `expm1`: `z̄ = w·(select(cap, p − c, select(flo, p − ℓ, κ p)) − μ p)` with `κ = −expm1(log λ)` per row.
This has the same accuracy class, because t itself carries an absolute error of O(u·|z|).

### 2.5 Tile budgets (`sram_bytes`)

BT = 32 rows, BVS_F = 256 (forward), BVS_B = 128 (backward), BH = 128, (1,8,7) operands, binary32 accumulators:

| K | fwd, buffered (port) | fwd, heap only | bwd |
|---|---|---|---|
| 32 | 145.5 KiB | 129.4 KiB | 137.4 KiB |
| 64 | 153.5 KiB | 137.4 KiB | 145.4 KiB |
| 128 | 169.5 KiB | 153.4 KiB | 161.4 KiB |

BT = 64 does not fit at K = 128 (274 KiB). The K-slot data (`BT·K·8` B) costs more SRAM than the candidates (`BT·(2mc+1)·4` B = 32.1 KiB).
With mc = 64 the candidates take 16 KiB; that is 95.8 % certified, and failures cost ≤ 2 passes.

## 3. Theorems and proofs

**Theorem 1 (state exactness; PROVED).** For any tiling of the vocabulary, any processing order and any merge tree, after all columns:
`m = max_j z_j`; heap = the multiset of the mc largest tail values; bot = the mlo smallest; `x_I = z_I`; and
`R = Σ` of `e^{z_j − m}` over the multiset complement of the heap in the tail.
The buffered form gives the same state after `state_flush`.
*Proof.* Invariant after processing a column set S: heap = top-mc(T∩S) and R = mass of (T∩S) ∖ heap at shift `m_S`.
An update/merge uses top-mc(A ∪ B) = top-mc(top-mc(A) ∪ B). The new complement is the old complement plus the evicted set, a disjoint union, so R gains exactly the evicted masses; the rescale `e^{m_S − m_S'}` maintains the shift.
Buffered form: `thr` is the mc-th largest buffer value at the last compaction, and the buffer only grows between compactions. So `thr ≤` the current mc-th largest of T∩S, and every rejected value `v ≤ thr` lies outside some top-mc multiset (ties carry equal values). Hence top-mc(buffer) = top-mc(T∩S) at flush. ∎
Floating point: R is a sum of positive terms in another order, with relative error ≤ γ_depth (as for the base Z_T).

**Theorem 2 (exact λ from the candidates, certificate; PROVED).** Let `C = C_top ∪ C_bot` (mc largest, be smallest, disjoint), let
`N = T ∖ C` with mass `R_N`, so every `p_k` with `k ∈ N` lies in `[max p_bot, min p_top]`. Let `G_C(λ) = Σ_C clip(λp_j, ℓ, c) + λR_N`, with root `λ_C` and
pattern (A, B). If `N = ∅`, or `A < mc` and `B < be`, then `G(λ_C) = ε` and `clip(λ_C p_T, ℓ, c) = q̂*`.
*Proof.* `A < mc` means the smallest top candidate is not capped: `λ_C min p_top ≤ c`, so `λ_C p_k ≤ c` on N. Likewise `B < be` gives
`λ_C p_k ≥ ℓ` on N. So `clip(λ_C p_k, ℓ, c) = λ_C p_k` on N and `G(λ_C) = G_C(λ_C) = ε`. Uniqueness of q̂* (THM-D2 Thm 2) gives the rest. ∎
The numerical certificate also checks the four pattern inequalities at the computed λ, as threshold comparisons on z identical to the backward's.
The measured slack was exactly 0 in binary64 and binary32 on production rows (`viol_check.out`), so `tol` is only a safety net.

**Lemma 3 (PROVED).** (a) Every pattern consistent with `Σ q̂ = ε` has `A·c ≤ ε`, so `#capped ≤ ⌊ε/c⌋`, both for q̂* and for the candidate problem.
Hence if `ℓ = 0` and `mc > ε/c`, the certificate holds a priori.
(b) If `ℓ = 0`, or no coordinate is floored, then for **any** candidate subset C, `λ_C ≤ λ*`; and if the certificate fails, all mc top candidates are capped at λ*, so `A* ≥ mc`.
*Proof.* (a) Capped coordinates carry c each, inside a total of ε. (b) `min(λp_k, c) ≤ λp_k`, so `G ≤ G_C` pointwise. Then
`G_C(λ*) ≥ G(λ*) = ε = G_C(λ_C)`, and `G_C` is strictly increasing (slope ≥ R_N > 0), so `λ* ≥ λ_C`. Capping is monotone in λ. ∎
VERIFIED: `λ_C ≤ λ*` in all 399 uncertified (record, mc) cases without a binding floor. The a-priori condition is rarely met in practice: `ε/c` has median 341 on the study, and the guarantee covered 41 % / 13 % / 0 % of the rows at mc = 128 for K = 32 / 64 / 128. The a-posteriori certificate is what matters.

**Theorem 4 (Newton fallback; PROVED).** (a) No floor: `G(λ) = Σ min(λp_j, c)` is concave. Write `g_k(λ) = A_k c + λS_k` for the line of the pattern at `λ_k`; it lies above G.
Starting from `λ_0 ≤ λ*` (Lemma 3b), `λ_{k+1} = g_k^{−1}(ε)` satisfies `λ_k ≤ λ_{k+1} ≤ λ*`, since `G(λ_{k+1}) ≤ g_k(λ_{k+1}) = ε`. The capped set grows strictly until
the pattern repeats; then `G(λ_{k+1}) = g_k(λ_{k+1}) = ε`, which is exact. Passes ≤ `A* − A_0 + 2`, and no bisection step is ever taken.
(b) With floors (G is no longer concave): each pass makes λ_k a bracket endpoint. An accepted Newton step from pattern P always yields the same value
`λ(P)`, so it can be accepted at most once per pattern: a second time it would be an endpoint, and steps must land strictly inside. Bisection halves the bracket.
Once the bracket lies inside one linear piece, the Newton step hits the root and the next pass confirms it. So the iteration terminates, and the stopping rule (a repeated pattern after an accepted Newton step) gives `G(λ) = ε` exactly. ∎
VERIFIED pass counts: realistic failures 2–4; adversarial 6–8.
Random stress (`stress_passes.out`, n ≤ 300, often near-degenerate with ties): mean 4.0, 99th percentile 8 (floors) / 11 (no floor), max 16.
CONJECTURED: ≤ 8 passes for non-degenerate production rows.

**Theorem 5 (loss value, gradient, backward scalars; PROVED).**
(i) `Σ_cells Q(P/Q − 1) = ΣP − ΣQ = 0`, so `KL(Q‖P) = Σ_cells Q φ(log P − log Q)` with `φ(t) = expm1(t) − t ≥ 0`.
On the free cells, `log p_j − log q̂_j = −log λ`, so their terms sum to `λS_free φ(−log λ) = ε_free φ(−log λ)`, where `ε_free = ε(1 − (Ac + Bℓ)/ε)`.
Capped cells give `c φ((z_j − y_K) − sh)` and floored cells `ℓ φ((z_j + τ_q) − sh)`, because `log c = y_K − logZq` and `log p_j = z_j − logZp`.
(ii) Q is compact and independent of z, and the minimiser is unique. So by Danskin (THEO-D2 Thm B3) L is C¹ with `∇_z L = p − q*`.
Stopping the gradient through λ is therefore exact, and `p_j − q̂_j = −p_j expm1(−t_j)` per cell.
(iii) `λp_j ≥ c ⇔ z_j ≥ y_K + sh − log λ = θ_hi`, and `λp_j ≤ ℓ ⇔ z_j ≤ θ_lo`.
(iv) `Σ_j (p_j − q̂_j) = 0` exactly. The computed sum μ therefore isolates the common-shift rounding, and `z̄ − μp` removes it (PREC-W2 D2.3 extended to the clip cells).
(v) If the student-shaped tail is feasible (`λ_0 p_max ≤ c`, `λ_0 p_min ≥ ℓ`, `λ_0 = ε/p_T`), then `A = B = 0` and L equals the D8 bucket loss bit-for-bit in form: `ε φ(log p_T − log ε)` for the tail cell. ∎
VERIFIED: central differences of the dense loss match `p − q̂` with caps and floors active to < 1e-8 (`test_gradient_is_danskin_derivative`).
On a close student (KL ≈ 1e-6), 50-digit mpmath agrees with the stream and the dense NN form to < 1e-11. The direct form `Σ q log(q/p)` was off by 7.7e-11 there (`test_dense_oracle_and_stream_vs_mpmath`).
The bucket reduction is exact (`test_reduces_to_bucket_loss_when_unclipped`).

## 4. Machine verification (`test_d8_clipped_tail.py`, 33 tests, 3.7 s; binary64 unless stated)

| claim | test | tolerance |
|---|---|---|
| φ accuracy (binary64 / binary32 vs 60-digit) | `test_phi_accuracy` | 8e-16 / 16 u32 |
| Thm 1: streamed = direct state; ragged shards merged in a tree; buffered port form = reference (random / ascending / descending order) | `test_monoid_state_exact_and_shard_merge` (bvs ∈ {7, 256, 3001}), `test_buffered_update_gives_the_same_state` | bitwise heap/bot/x_I, R 1e-13 |
| Thm 2 at M ∈ {4099, 32768}, K ∈ {32, 64, 128}, 4 realistic families: all certified, pattern = dense, loss and dZ vs dense | `test_certified_rows_match_dense` | < 1e-11 |
| Thm 4: flat tail, floor-binding (mlo ∈ {1, 64}), forced failures (mc ∈ {2, 4}) | `test_newton_fallback_is_exact` | < 1e-11, ≤ 12 passes |
| degenerate Q (all capped, all floored); complete list (n < mc, floors) | `test_degenerate_rows_*`, `test_complete_candidate_list_small_vocab` | < 1e-11 |
| Thm 5 (v), (ii); mpmath | `test_reduces_to_bucket_loss_when_unclipped`, `test_gradient_is_danskin_derivative`, `test_dense_oracle_and_stream_vs_mpmath` | 1e-11 / 1e-8 / 1e-11 |
| soundness property: 60 random instances (n ≤ 400, mc ≤ 24, mlo ≤ 6, τ_q ∈ {∞, 2, 5, 30}, buffered or not); a-priori rule | `test_certificate_soundness_property` (hypothesis) | < 1e-10 |
| compaction-budget guard (ascending vocab order, budget 8) stays exact | `test_compaction_budget_guard_stays_exact` | < 1e-11 |
| fused head (h, W, b), shapes (37, 4099, 72, 32), (9, 32768, 64, 128), (40, 8192, 130, 64), (1, 1025, 16, 64); with forced fallback | `test_fused_fp64_matches_dense`, `test_fused_fp64_with_fallback_rows` | < 1e-11 |
| (1,8,7) operands, binary32 everything: (8, 4096, 2880, 64), (64, 8192, 256, 128) | `test_fused_bf16_parity` | kernel-only loss 2e-6, bbar 1e-5, hbar/Wbar 0.75u; total 2.5u |
| SRAM ≤ 192 KiB for K ∈ {32, 64, 128} | `test_sram_budget` | exact bytes |

Offline stress (`stress.out`): 3000 instances × 2 rows with heavily tied integer logits in 30 % of them, n ≤ 300, mc ≤ 32, mlo ≤ 8, the buffered form with budgets {1, 3, 64} in half of them.
Worst loss error 1.9e-14, worst gradient error 4.7e-15. Modes: 2036 certified, 3926 fallback, 38 degenerate; none unconverged.

## 5. Production study (`prod_cert_tables.out`; 405 realistic + 54 adversarial records, M ∈ {131072, 202048, 262144}, K ∈ {32, 64, 128})

Certificate rate without any extra pass. Brackets give [mean/max Newton passes] of the failures.

| teacher | student | max #capped | mc = 8 | mc = 16 | mc = 32 | mc = 64 | **mc = 128** | mc = 256 |
|---|---|---|---|---|---|---|---|---|
| llm_low | iid0.5 | 29 | 59 % [2.0/3] | 74 % [1.9/2] | 100 % | 100 % | 100 % | 100 % |
| llm_low | iid1.5 | 109 | 33 % [2.7/3] | 44 % [2.6/3] | 67 % [2.9/3] | 67 % [2.3/3] | 100 % | 100 % |
| llm_mid | iid1.5 | 35 | 30 % [2.2/3] | 52 % [2.1/3] | 96 % [2.0/2] | 100 % | 100 % | 100 % |
| llm_high | iid1.5 | 78 | 0 % [2.5/3] | 19 % [2.4/3] | 52 % [2.7/3] | 70 % [1.9/2] | 100 % | 100 % |
| zipf | iid1.5 | 63 | 0 % [2.4/4] | 30 % [2.6/4] | 59 % [2.5/3] | 100 % | 100 % | 100 % |
| s10_mid | iid1.5 | 20 | 70 % [1.9/2] | 85 % [2.0/2] | 100 % | 100 % | 100 % | 100 % |
| other 9 cells (iid0.5, temp0.8) | | ≤ 29 | 33–100 % | 70–100 % | 100 % | 100 % | 100 % | 100 % |
| **all 405** | | 109 | 62.5 % | 78.3 % | 91.6 % | **95.8 %** | **100 %** | 100 % |

By K at mc = 64: 100 % (K = 32), 100 % (K = 64), 87 % (K = 128).
Exactness at mc = 128, streamed, binary64: loss relative error ≤ 1.6e-14 (realistic) / 2.9e-14 (adversarial), `|Δ log λ|` ≤ 3.7e-15 / 6.8e-14.
Binary32 run (logits, state, finalize, Newton all binary32; compared with dense binary64 on the same binary32 logits):

* same mode in 100 % of records;
* λ relative error ≤ 2.3e-6 (realistic) / 4.7e-6 (adversarial);
* loss relative error ≤ 6.0e-6 / 1.4e-6;
* capped count equal to the dense count in 100 % of realistic records. In the adversarial records (tens of thousands of near-tied capped tokens) it matched in only 16.7 %, while λ stayed within 4.7e-6.

Adversarial families: flat_tail, K ≥ 64 (45,660–93,114 capped) → 6 passes (5 in binary32); floor_bind (12k–25k capped, 70k–143k floored) → 7–8 (6–7).

## 6. Cost (per row; M = vocab, N rows)

| item | unclipped D8 head | + clipped tail |
|---|---|---|
| teacher wire | 2K + 2 | **+0** (c from y_K, ℓ from global τ_q) |
| forward state | m, Z_T, x_I [K] | + mc (heap) or 2mc + 1 (buffered) + mlo floats; R replaces Z_T; values only, no indices |
| forward per element | max, exp, masked add, slot select | **+1 compare** (`z > thr`, folded into the tail mask) **+1 min**; **0 extra exp** |
| forward amortised | — | admissions: 0.27–1.2 % of elements in realistic orders; compactions 2–9 per row → 0.06–0.32 compare-exchanges per element. Ascending order: 40 → budget guard 64 |
| finalize | O(K) | + sort mc + O(mc·(mlo+1)) scan (258 candidate patterns at mc = 128) + O(mc) φ/exp |
| backward per-row scalars | logZp, sh, tail coefficient, μ, w (5) | logZp, sh, log λ, θ_hi, θ_lo, μ, w (**7**) |
| backward per element | sub, exp, mul, FMA | **+2 compares + 2 selects** (+1 sub; +1 expm1, or none with the select form) |
| vocab-sharded wire (forward) | K + 2 per shard | + mc + mlo (top-mc merge); backward 0 |
| extra passes | 0 | 0 if certified (405/405 at mc = 128); otherwise 2–4 realistic (6–8 adversarial) staged reads, 0 MACs |

Zero regression at every N, including N = 1024. The clipped tail adds no MACs. Its element-wise overhead (4 compares per element, forward and backward combined) is `4NM` against `3NMH` MACs on the staged head, i.e. `4/(3H)` = 3.3e-4 of the MAC count at H = 4096, whatever N is.

| N | head MACs (3NMH, M = 262144, H = 4096) | extra MACs | extra compares (4NM) | compaction compare-exchanges (realistic) | vocab-shard extra wire, P = 4 |
|---|---|---|---|---|---|
| 1024 | 3.30e12 | 0 | 1.07e9 | 4.6e7–8.6e7 | 3.96e5 |
| 2048 | 6.60e12 | 0 | 2.15e9 | 9.1e7–1.7e8 | 7.93e5 |
| 4096 | 1.32e13 | 0 | 4.29e9 | 1.8e8–3.4e8 | 1.59e6 |
| 8192 | 2.64e13 | 0 | 8.59e9 | 3.7e8–6.9e8 | 3.17e6 |
| 16384 | 5.28e13 | 0 | 1.72e10 | 7.3e8–1.4e9 | 6.34e6 |
| 32768 | 1.06e14 | 0 | 3.44e10 | 1.5e9–2.7e9 | 1.27e7 |

## 7. Porting notes for `impl/d8_topk_distill_head.py`

Constants: `BT, BVS_F, BVS_B, BH = 32, 256, 128, 128`; `MC = 128` (64 if SRAM-bound); `MLO = 1`; `COMPACTION_BUDGET = 64`;
certificate tolerance 1e-9 (binary64) / 1e-4 (binary32, log units; measured slack 0); Newton `max_pass = 60`, `tol_res` 1e-13 / 1e-6.

| reference function | port role |
|---|---|
| `oracle_rows(yI, logZq, logZtq, tau_q, dtype)` | per-row teacher scalars (y_K, log c, log ℓ, log ε, c/ε, ℓ/ε) |
| `state_init_buffered`, `state_update_buffered(st, z, sl, budget)`, `state_flush` | forward tile body: 1 compare per element, append, compaction |
| `state_merge` | vocabulary-shard merge |
| `finalize(st, o, n)` → `fin` | per-row λ, certificate/mode, loss, μ, (logZ, sh, loglam); θ = `y_K + sh − loglam`, `−τ_q + sh − loglam` |
| `newton_passes(tiles, fin, o, n, rows)` | uncertified/stale rows; `tiles(rows)` yields staged `(z, slot)` tiles |
| `dz_tile(z, sl, fin, o, w)` | backward coefficient; then D7's `sech²` and MMA nest |
| `fused_clipped_kd(...)` | end-to-end reference driver (fp64 / bf16) for the impl tests |

The minimal port subset is `oracle_rows`, the buffered update/flush, `finalize`, `_cells`/`_list_stats`, `newton_passes` and `dz_tile`, about 190 lines. With mlo = 1 the scan in `finalize` reduces to a single loop over A, plus the check `λ p_min ≥ ℓ`.
Reuse D8's slot scatter and the D7 driver (staging guard, active-row compaction, sharded hbar reduction).

## 8. Limitations

* The certificate rate is measured on the THEO-D2 synthetic families: Gaussian bulk + Zipf head, iid/temperature students, vocab order random as generated. Real vocabularies are frequency-ordered, which helps admissions (0.27 % vs 0.63 % of elements). An early or noisy real student could cap more than 109 tokens; then mc = 128 fails gracefully into 2–4 staged passes.
* Thm 4(b) proves termination with floors but gives no small explicit bound. The ≤ 8-pass statement for non-degenerate production rows is CONJECTURED.
* With floors and mlo = 1 the certificate requires that **no** coordinate is floored. The floor never bound on any realistic record; floor-binding teachers (τ_q ≈ 3) always take the fallback. mlo > 1 helps only when few coordinates are floored.
* The binary32 capped count can differ from the dense count when tens of thousands of capped tokens are near-tied. λ and the loss stay within 5e-6.
* No GPU timing; the costs above are operation counts.
