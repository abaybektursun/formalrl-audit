# HUNT-W4: adversarial audit of D9, A12, A10

Agent `hunt-w4`, coordinator `math-swarm-1-semisep-divergences`, wave 4.

**Method.** I wrote all reference code myself:
- `scratch/coord1/hunt-w4/ref_d9.py`: exact water-filling by breakpoint enumeration (no bisection, no tolerance). It is
  pinned to 50-digit mpmath on 300 random small rows: |Δ log λ| ≤ 1.9e−15 (`selftest_ref_d9.out`).
- `ref_scan.py`: a complex-safe per-step scan recurrence.

Every script lives in `/workspace/claude-work/scratch/coord1/hunt-w4/` and writes its output to the matching `.out`
file. Each runs in under 60 s with `OMP_NUM_THREADS=1`. hypothesis 6.170.27 was used.

**Versions attacked:**
- `impl/d9_clipped_tail_head.py`: 04:55:53, 05:06:13, 05:11:13, 05:12:16, 05:18:21, 05:21:49.
- `impl/a12_grouped_segment_scan.py`: 05:02:32, 05:06:10, 05:08:58, 05:18:18, 05:22:17.
- `impl/a8_tiled_semisep_scan.py`: 05:06:07, 05:14:06, 05:18:12, 05:22:13.
- A10: see §3.
- Snapshots of the 05:19 versions are in `snap/`.

**Regression watch** (05:25):
- verify A8 + A11 + D8: 61 passed.
- A9: 9 passed.
- D9 + A12: 40 passed.

Labels: **PROVED**, **VERIFIED** (script, seed, precision), **MEASURED**, **CONJECTURED**.

## 0. Verdict table

| claim | verdict | evidence (script, seed) |
|---|---|---|
| D9 loss = clipped-tail bucket KL, gradient `S_Q p − q̂`, fp64 < 1e−11 vs dense oracle | **SURVIVED** (final version) on every consistent wire. **Claim gap**: the floor-drop rule (ℓ := 0 when nℓ ≤ 2^−24 ε) gives 1.3e−8 to 7.6e−8 loss error when that tiny floor binds | `d9_impl_attack.py` (44 rows × fp64/bf16k), `d9_hypothesis.py` (150 examples, 260 rows, 111 clipped), `d9_ties_prod.py`, `d9_ties2.py`, `d9_bitwise.py` (fused vs oracle ≤ 5.3e−15); `d9_floor_drop.py` (seed 8) |
| D9 KILL-1: K = M − 1 or mc = 1 | **REFUTED 04:55** (ValueError, empty argmax); **FIXED 05:06** | `d9_kill_kM1.py` (seed 7) |
| D9 KILL-2: degenerate rows (n c ≤ ε, n ℓ ≥ ε) | **REFUTED 05:06–05:11**: the "0-pass closed form" left θ_hi/θ_lo at ±inf, so gW was wrong by **6.7e+05** relative (fp64) while the loss stayed right; **FIXED 05:12** | `d9_kill_degenerate.py` (seed 3), `d9_degenerate_rep.py` |
| D9 KILL-3: SRAM-limited K | **REFUTED 05:12** (K ∈ {59, 60, 250, 251, 632, 633} raised while D8 runs); **FIXED 05:21** with a smaller row tile, which costs bitwise-D8 gh (fp64) and gW/gb at those K | `d9_kill_klimit.py`, `d9_klimit_bitwise.py` (seed 2) |
| D9 certificate (A < mc capped, strict drop, no floor) is never a false positive | **SURVIVED**: tie groups of mc−1 / mc / mc+1 / 3mc, extra evicted copies, cap exactly at a 3-way tie (±1e−15), integer-tied logits, ascending vocab; certified only when A < mc; pass-2 classification = solve (exact value thresholds) | `d9_ties2.py` (seed 5), `d9_cases.py` C1/C2/C9, `d9_hypothesis.py` |
| D9 binary32 vs binary64 pattern | **SURVIVED**: kernel-level (no du cast, representable operands) loss ≤ 2.2e−7, dz ≤ 7.7e−7 relative; near-tie pattern flips change values only at u32 level | `d9_impl_attack.py` bf16k, `d9_ties_prod.py` |
| D9 = D8 bitwise on unclipped rows | **SURVIVED** (per-row loss and gh in mixed tiles; gW/gb when no row clips; fp64/bf16; stage on/off; 5 shapes; −1 rows, weight 0). **Except** at the KILL-3 K values after the fix (row tile differs) | `d9_bitwise.py` (seeds 1–5), `d9_ties_prod.py` (b), `d9_klimit_bitwise.py` |
| D9 ε = 0, −inf teacher logits, inactive rows, mis-declared τ_q (c < ℓ) | **SURVIVED** (D8 route for ε = 0; finite everywhere). The theo-d8 reference itself gives NaN for ε = 0 and for −inf in y_I; the impl does not inherit that | `d9_spec_attack.py` (theo-d8 ref), `d9_impl_attack.py` C6/C8, `d9_misdeclared_tauq.py` (seed 4) |
| D9 "uncertified rows: 2–8 staged passes"; THM "≤ 3 passes on floor-binding rows" | **NEEDS-REPAIR (wording)**. Degenerate rows now take 0 passes (04:55 needed 45–55), flat_tail 4–5, floor_bind **7** (fp64) / 6, near-degenerate 9. Geometric student tails with thousands of capped tokens take up to **22** passes at a 60-nat span and 34 at 120 nats. Every result is exact | `d9_ties_prod_v4.out`, `d9_newton_worst.py` (seed 0, 400 rows), `d9_newton_cap.py` |
| D9 KILL-4: Newton non-convergence | **REFUTED (low severity, open)**. tau=None with tail logits spanning > ~745 nats: free masses underflow, `_newton` stops at MAX_NEWTON = 60 and returns an unflagged inexact λ (log λ 330 vs 424, loss rel **4.9e−2**). Not reachable with a softcap | `d9_newton_cap.py`, `d9_newton_worst.py 1e9` |
| D9 cost "+1 compare per element (candidate filter)" | **NEEDS-REPAIR (port wording)**: the impl has no admission filter. Its pass-1 loop does a full top-mc selection of (mc + BVS_F) values per row per sub-tile; a 1-to-1 port of that loop nest is a sort-merge per tile, not 1 compare per element. THEO-D8's buffered threshold form is what the cost line describes | §1.6 |
| A12 exact (fp64), forward + 7 cotangents | **SURVIVED** (≤ 5.7e−14; lengths 1, 15, 16, 17, 31, 32, 33, C, C+1, 255–257, empty segments, dt_min = 0.02 so pads are not no-ops, C = 32/64/128) | `a12_attack.py` (1), `a12_hypothesis.py` (60 examples), `a12_nan_guard.py` (b) |
| A12 per-token bitwise = per-row with the same rule | **SURVIVED**: 0 differing words for y/x̄/dt̄/B̄/C̄ in bf16x1, bf16x2 and fp64, against padded per-row runs **and against A8-default zero-padded per-row runs**. Against A11-rule (unpadded, ragged) per-row runs: up to 800 y and 63 dt̄ words differ (bf16), as expected | `a12_attack.py` (2), `a12_hypothesis.py` |
| A12 / A11 segment isolation for non-finite data | **REFUTED 05:08 (A8 05:06)**: NaN ȳ or NaN/Inf C in a later segment poisoned x̄/dt̄/B̄ of **all earlier programs** (4128 words; also impl/a11, contradicting its docstring). **FIXED in A8 05:14** with my K4-prefix / K5-select repair; then 0 leaks over 22 poison cases × 3 engines | `a12_nan_guard.py` (a), `a12_nan_repair.py`, `a12_nan_extra.py` |
| A12 "programs ≤ 2× absolute chunks" | **REFUTED (wording)**: the guard bound is 4Q, and it accepts [33,1]×960 at **3.76×** and [17,1]×1820 at 3.55× | `a12_prog_ratio.out` |
| A12 guard (zero regression) | **SURVIVED** (dense, all_128, all_129/130, 129_then_1, alt_1_127, one_long+768×1, N = 1024 sets → absolute; padding blow-up layouts → absolute). Not modelled: the slot padding adds 37–99 % rows to the materialised stream (x, B, C, dt, y), but no guard-accepted layout flipped under SYS-W3's byte constants (CONJECTURED model) | `a12_nan_guard.py` (c), `a12_padbytes.py` |
| A10 selective lo-slice skip | see §3 | `a10_spec.py` |

---

## 1. D9

### 1.1 Oracle and harness
- `ref_d9.waterfill_exact` evaluates G at every breakpoint (log c − log p_j and log ℓ − log p_j) with suffix sums on the
  sorted tail, then solves the linear piece. It also reports infeasible wires (`ε > nc`, `ε < nℓ`).
- Exact logits are injected through `h = I_N, W = Zᵀ, b = 0, tau = None`; the gradient is read from gW.
- "bf16k" means the impl with representable operands and the cotangent cast disabled (a `_Prec` subclass), so dz is
  compared at kernel level. The plain bf16 gW carries the expected 2^−9 du cast.

### 1.2 Kill history
- **KILL-D9-1** (04:55): `mc = min(mc, M − K) = 1` made `np.arange(1, 1)` empty, so `argmax` raised for every row tile.
  Fixed at 05:06 by a `mc < 2` guard.
- **KILL-D9-2** (05:06–05:11): the degenerate fix finished such rows with `passes = 0`, but `clipped_kd` set the
  thresholds only `if npass:`.
  - Repro: flat teacher tail tied with y_K, fp64. Loss 7.7e−16, gW **6.7e+05**, gh 7.0e+05 relative. With the teacher
    tail at −τ_q: gW 2.3e−3.
  - Fixed at 05:12. fp64 ≤ 1.7e−15; kernel-level binary32 ≤ 6.1e−7.
- **KILL-D9-3** (05:12): at K ∈ {59, 60, 250, 251, 632, 633}, D8's row tile is within 768 B of 192 KiB, and D9's pass-2
  extra (16 B/row) does not depend on mc, so the code raised.
  - Fixed at 05:21: D9 picks a smaller row tile there.
  - At those K the unclipped rows are no longer bitwise D8. In fp64, gh differs in 17/36 words; gW/gb differ at 8.7e−19
    (fp64) and 3.5e−10 (bf16) (`d9_klimit_bitwise.out`).

### 1.2b KILL-D9-4 (open, low severity) and pass counts
- **Failure.** `_newton` sums the free mass as `nansum(exp(lp))`. When the tail logits span > ~745 nats (only possible
  with tau=None), the masses underflow. Newton and bisection then crawl, the solver stops at MAX_NEWTON = 60, and it
  returns the last λ without flagging anything.
- **Example.** Span 1164, M = 5001, K = 1, A* = 1835: log λ 330.4 vs 424.1, loss 4.9e−2 relative, gradient 5.6e−4.
- **Repair.** Shifted or log-space free mass; flag rows that reach MAX_NEWTON.
- **Pass counts at realistic spans.** At span ≤ 60 (softcap 30) the 400-row random search is always exact, with mean
  2.5, p99 15 and max 22 passes. The "2–8" wording should become "typically ≤ 8; ≤ ~25 on geometric tails with
  thousands of capped tokens".

### 1.3 Floor-drop claim gap (05:18+, open)
- The rule: line 166 sets `ll := −inf` when `log(M−K) + ll ≤ le − 24 log 2`.
- Test: the student sits e^−8 below a τ_q = 18/20 floor on 1000–3000 tail tokens (M = 4000, K = 16, seed 8). The floor
  binds on every such token (oracle B = 1000–3000).
- fp64 result: loss 1.3e−8 to 7.6e−8 relative and gradient 6e−11 to 9.3e−10 from the true-floor oracle. It matches the
  no-floor oracle to ≤ 1.4e−14.
- THM-D9 §0 lists "floors" under `< 1e−11`.
- Repair: apply the drop for `prec="bf16"` only, or restate the claim. Its ℓ1 target bound (≤ 2^−23 ε) holds; the loss
  moves more because each dropped floored token carries ℓ·φ(log p − log ℓ) with |log| ≈ 8.

### 1.4 Spec-level findings on the theo-d8 reference (`d9_spec_attack.py`)
The reference used for the port gives:
- NaN loss for ε = 0 with τ_q = None. Its mode test `n·rl ≤ 1` with `rl = e^{−inf−(−inf)}` = NaN routes the row to
  "all floored".
- NaN loss for −inf in y_I.

The impl avoids both: it routes ε = 0 to D8 through `QT > 0`, and takes y_K over finite entries. Inconsistent wires
(ε > nc, ε < nℓ, ε = 0 with τ_q given) give finite values in every version. The gradient convention there (S_Q from the
wire) is a definition, not an error.

### 1.5 Coverage summary (final version)

| input class | result |
|---|---|
| tie groups mc−1 / mc / mc+1 / 3mc at the top of the tail, extra copies evicted | certified iff A < mc; ≤ 1 Newton pass otherwise; ≤ 3.1e−15 |
| cap exactly at a 3-way tie, logZtq ± 1e−15 | A ∈ {0, 3} both consistent; loss ≤ 1.5e−15 |
| one / three floored tokens | Newton, 1–2 passes, ≤ 1.9e−15 |
| ε = n c and ε = n ℓ (±ulp, ±1e−9) | closed form (0 passes); ≤ 6.6e−14 |
| K = M − 1, τ_q ∈ {None, 4} | D8 route, ≤ 9.7e−16 |
| production M = 131072 / 262144, K = 32/64/128 (llm_low, llm_high, zipf, flat_tail 44k capped, floor_bind 12k capped + 71k floored) | fp64 ≤ 5e−15; bf16k loss ≤ 1.5e−7, dz ≤ 7.7e−7; passes ≤ 7 |
| hypothesis: integer ties, M ∈ {3 … 513}, K ∈ [1, M−1], mc ∈ {2, 3, 8, default}, τ_q ∈ {None, 1.5, 3, 8}, weight 0, −1 rows | 0 failures / 260 rows |

### 1.6 Pass-1 cost wording (NEEDS-REPAIR, port)
`_pass1` merges `cand ∪ tile tail` with an `argpartition` of mc + BVS_F = 384 values per row per 256-column sub-tile.
- A 1-to-1 port of that loop nest is a per-tile top-mc selection: a bitonic merge over 512 values costs about 11.5k
  compare-exchanges per 256 elements, i.e. about 45 per element (PROVED count for bitonic; not timed).
- `cost()` says "+1 compare (candidate filter)". That describes THEO-D8's buffered admission filter (`z > thr`, rare
  compactions), which is not in the impl.
- Repair: port the filter, or change the cost line. Either way the MACs are unchanged (still 0 extra).

## 2. A12

### 2.1 Exactness and bitwise: SURVIVED
- `a12_attack.py`: fp64 forward ≤ 4.9e−15; ⟨g, V⟩ against complex step for x, dt, B, C, dt_bias, A_log and D ≤ 5.7e−14.
  Layouts: [1, 15, 16, 17, 31, 32, 33, 1, 32, 33] at C = 32; edges up to 257 and 40 RL-like lengths at C = 128;
  leading/trailing empty segments; all-ones.
- Bitwise tables: (2) in `a12_attack.out` (05:08 and 05:14 versions, identical); `a12_hypothesis.py` (60 random
  layouts, C ∈ {32, 64, 128}) gives 0 failures.
- dt_min = 0.02, dt_max = 4: pads have Δ = dt_min, which is not a no-op, yet the result is still exact (fwd 5.6e−16;
  A_log/dt/dt_bias ≤ 4.6e−16).

### 2.2 Non-finite isolation: REFUTED, then FIXED
- 05:08 + A8 05:06, lengths [20, 9, 30, 17, 50, 3, 40, 12] (programs [[0,1,2,3],[4,5],[6,7]]), bf16x1:
  - NaN in C of segment 6 → 4128 non-finite x̄, 516 dt̄, 2064 B̄ in segments 0–5.
  - NaN in ȳ of segment 6 → 129 / 129 / 1032.
  - impl/a11's segment schedule leaks the same way. Its C = Inf in segment 2 also hits segments 0–1.
- Cause, K4: `U = mm(Cᵀ, d·Ȳ)` with d = 0 on opener rows computes 0·NaN or rn(Inf)·0.
- Cause, K5: `Lcur = U + dl·Lcur` computes 0·NaN.
- Repair (`a12_nan_repair.py`): K4 contracts only the d ≠ 0 prefix; K5 uses `_sel`. This gives 0 leaks and is bitwise
  equal on clean input. It was adopted in A8 05:14 (`nr` prefix + select).
- Re-verified on 05:22: `a12_nan_guard_v2.out` and `a12_nan_extra.out`. 0 leaks for x/B/C/dt ± inf/NaN and ȳ NaN, in
  first / middle / last pieces, across bf16x1, bf16x2 and fp64.

### 2.3 Guard and cost
- **Program count.** THM-A12's "≤ 2× absolute chunks" is false. The guard admits up to 4Q:
  - [33,1]×960: 3.76×, 182 % pad rows;
  - [17,1]×1820: 3.55×, 256 % pad;
  - [31,1,1]×1000: 2.91×, 191 % pad.
- **Materialised padding.** `scan_forward` materialises the padded stream, whereas SYS-W4 assumes masked loads (pad
  rows never touch HBM). With materialised pads, SYS-W3's byte constants give 1.036× the absolute schedule's bytes for
  [17,1]×1820, which the guard picks, before charging the 2.55·Q extra programs (CONJECTURED model). The port must use
  masked loads, and the impl/theorem should say so.

- MACs are equal to A11's in every set (ratio 1.000). The "> 1.15× vs a11" target is met through programs:
  all_17 1927 → 482, rl_8_64 900 → 383, geom_mean_32 1025 → 437.
- The guard keeps absolute for: all_1/2/8 (no boundary saved), all_128 (aligned), all_129/130, 129_then_1,
  alt_1_127, one_long + 768×1, every N = 1024 set, and my adversarial "k one-token segments + one long segment per
  chunk" layouts.
- Slot padding adds rows to the gathered stream: 37 % on RL 8–64, 57 % on geometric mean 32, 88–99 % on lengths 1–31
  and all_17. That is peak activation workspace and K3/K6 traffic that `cost`/`plan` do not count.
- With SYS-W3's constants (53768 B/token, 18 MiB per boundary; CONJECTURED model), no layout the guard accepts
  regresses on bytes. Ratios are 0.37–0.55 (`a12_padbytes.out`).
- Port note: K3 still computes `Gm = mm(Cc, Bcᵀ)` as a full C×C product before the J loop. Only the K6 J-tile GEMMs are
  row-restricted. A 1-to-1 port should compute Gm per J tile on rows R; otherwise the "MACs = a11" count is off by the
  Gm term, up to ×4 for 4 pieces/program, about +10 % of tile MACs (PROVED count).

## 3. A10 (selective 2-slice tiles)

### 3.1 Spec-level (before the impl; `a10_spec.py`, seed 20261203, 24 heads/family; C = 128, 32 × 32 tiles, impl/a8 bf16x2 slicing)
Each cell gives the worst error over 24 heads and the mean fraction of causal tiles whose lo slice is skipped.

| family | none | P_dec e^−6 | P_mag 2^−12 | P_full 1e−6 |
|---|---|---|---|---|
| realistic (A ∈ [1,16], dt log-U[1e−3, 1e−1]) | 3.2e−6 | 3.2e−6, 18 % | 3.8e−5, 25 % | 3.2e−6, 17 % |
| heavy-tailed dt (t₂) | 4.6e−6 | 4.6e−6, 29 % | 6.3e−5, 42 % | 4.6e−6, 28 % |
| x ×1e4 in tile 0, readout only in the last tile | 3.4e−6 | **3.1e−4**, 18 % | 5.6e−5, 20 % | 3.4e−6, 15 % |
| per-row metric, x / B / Δ spikes | 7.3e−6 to 2.5e−5 | **2–3e−3** | 3.6e−4 | 7.3e−6 to 2.5e−5 |

- A decay-only predicate (P_dec, prec-w4's "rule D") is **not safe**. A massive activation inside a decayed tile makes
  the skipped lo slice dominate the later rows.
- The row-block-relative bound P_full (`2^−8·max_i Σ_{j∈J} |A_ij| max_p|X_jp| ≤ θ Σ_{J'≤I}(same)`) is safe in every
  family. It needs only an in-program pre-pass over |L∘G∘Δ| tile maxima: 0 MACs, and no host sync as long as the
  decision is per (q, g, head, I, J).
- Skipping 15–30 % of causal K3 tiles gives K3 MACs × 1/(1 − f/2), i.e. 1.08–1.18×. That is borderline for > 1.15×.

### 3.2 Impl attack
(pending: filled in when the A10 change lands)
