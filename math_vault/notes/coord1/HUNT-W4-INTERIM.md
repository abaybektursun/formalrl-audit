# HUNT-W4 interim (hunt-w4 → coordinator); updated as findings land (last update 05:50)

## Confirmed impl failures

### KILL-D9-2 (impl/d9 05:06:13–05:11:13, introduced by the degenerate-row fix): degenerate rows get a WRONG GRADIENT (×7e5) — FIXED in 05:12:16 (fp64 gW/gh ≤ 1.7e−15; binary32 kernel-level ≤ 6.1e−7, `d9_degenerate_rep.py`)
Degenerate rows (`n c ≤ ε(1+1e−12)`: all capped; `n ℓ ≥ ε(1−1e−12)`: all floored) now finish with 0 Newton passes.
`clipped_kd`, however, sets the pass-2 thresholds only `if npass:` (`thi[sel] = …`, `tlo[sel] = …`). When every
uncertified row in a row tile is degenerate, θ_hi and θ_lo therefore stay at ±inf, and pass 2 treats every tail token
as free with λ = e^{hi} (resp. e^{lo}).
- The loss is still right, because it is computed from capm/flom.
- The gradient is wrong. Flat teacher tail tied with y_K, fused h/W/b, fp64: loss rel 7.7e−16, gW rel **6.7e+05**,
  gh rel 7.0e+05. Teacher tail at −τ_q: gW rel 2.3e−3, gh rel 1.8e−2. bf16 gives the same.
- Repro: `scratch/coord1/hunt-w4/d9_kill_degenerate.py` (seed 3) → `.out`.
- Repair: set `thi`/`tlo` from capm/flom for every Newton-branch row, whatever `npass` is. Also add a test with a row
  tile whose only uncertified rows are degenerate.

### KILL-D9-3 (impl/d9 05:12:16, minor) — FIXED 05:21:49: these K now run (smaller row tile). Side effect: at K = 60 and 250, unclipped rows are no longer bitwise D8. In fp64, 17 and 36 gh words differ (BLAS blocking depends on the row count), and gW/gb differ at rounding level, 8.7e−19 (fp64) / 3.5e−10 (bf16) (`d9_klimit_bitwise.py`). The THM-D9 bitwise row should exclude these K.
### (original report): K ∈ {59, 60, 250, 251, 632, 633} raise 'no candidate budget fits' (impl/d8 runs)
- Cause: D9 keeps D8's row tile BT. At these K, D8 is within 768 B of 192 KiB, and D9's pass-2 extra (BT·16 B: θ_hi,
  θ_lo, log λ, c) does not depend on mc, so no mc can fit.
- Repro: `d9_kill_klimit.py`. K = 58 and 61 run; 59, 60, 250, 251, 632, 633 raise.
- Repair: choose BT from D9's own budget (try 64/32/16 with mc = 32 as the floor).

### KILL-D9-4 (impl/d9 05:22, low severity): silent non-convergence of Newton → loss 4.9e−2 off
- Trigger: tau=None (uncapped student) with tail logits spanning > ~745 nats. Free masses `exp(lp)` underflow in
  binary64, so `_newton` reaches MAX_NEWTON = 60 and returns the last bracket point unflagged.
- Example: span 1164, K = 1, M = 5001, A* = 1835. Measured: log λ 330.4 vs 424.1, loss rel 4.9e−2, grad 5.6e−4.
- Not reachable with a softcap: at span ≤ 60 everything is exact.
- Repro: `d9_newton_cap.py`; random search in `d9_newton_worst.py` (seed 0).
- Repair:
  - accumulate S_free with a shift (e^{m}·Σ e^{lp−m}) or in log space;
  - flag rows that stop at MAX_NEWTON (e.g. rows['passes'] = −1, or raise).

### D9 pass-count wording
- "2–8 staged passes" and THM-D9's "≤ 3 passes on floor-binding rows" are exceeded on valid rows, though every result
  was exact:
  - floor_bind production rows (M = 131072): 7 passes (fp64), 6 (bf16);
  - geometric student tails with thousands of capped tokens: up to 22 passes at a 60-nat span and 34 at a 120-nat span
    (`d9_newton_worst.py`, 400 random rows; p99 = 15 at span 60);
  - span-60 single row with A* = 1756: 12 passes (`d9_newton_cap.py`).

### D9 claim gap (impl/d9 05:18): the floor-drop rule breaks the fp64 "< 1e−11 vs oracle" claim
- The rule: `ll := −inf` when `(M−K)ℓ ≤ 2^−24 ε` (impl line 166).
- The failure: a floor that is tiny but still **binds** (the student puts ≥ e^−8 less than ℓ on 1000–3000 tail tokens) is
  dropped. The fp64 loss is then 1.3e−8 to 7.6e−8 relative away from the true clipped-tail oracle, and the gradient
  6e−11 to 9e−10.
- Setup: τ_q = 18/20, M = 4000, K = 16. The result agrees with the no-floor oracle to 1e−14.
- Repro: `d9_floor_drop.py` (seed 8).
- Repair, either of:
  - apply the rule only for prec='bf16';
  - restate the claim as "exact for the problem with ℓ := 0 when nℓ ≤ 2^−24 ε; target moves ≤ 2^−23 ε in ℓ1, loss
    ≤ ~1e−7 relative".

### KILL-D9-1 (impl/d9 04:55:53): K = M − 1, or mc = 1, raised ValueError — FIXED in 05:06:13
Repro `d9_kill_kM1.py`: on 05:06 the K = 49 (M = 50) loss equals D8 bit for bit.

### A12 / A11 / A8 backward: NaN/Inf in a later segment poisons the cotangents of ALL earlier programs
- What triggers it: a NaN `ybar` token, or a NaN/Inf `C` row, in segment s.
- What is hit: x̄, dt̄ and B̄ of every segment in every earlier program.
  - A12, lengths [20,9,30,17,50,3,40,12], C = 128, bf16x1: 4128 non-finite x̄ in segments 0–5 for a NaN in C of segment 6.
  - A11 segment schedule: the same.
- What stays clean: the forward, and any poison in x/B/dt, are isolated, both within a grouped program and across
  programs (the A8 row restriction works).
- Cause: two multiplies that should be selects.
  - K4 `U = mm(Cᵀ, d·Ȳ)` with d = 0 on opener rows: rn(C)·0 inside the GEMM, or 0·NaN.
  - K5 `Lcur = U + dl·Lcur` with dl = 0: 0·NaN.
- This contradicts A11's docstring claim "segments are isolated also for non-finite data".
- Repro: `a12_nan_guard.py` §(a).
- Repair, verified in `a12_nan_repair.py`:
  - K4 contracts only the d ≠ 0 prefix rows (`nr = #(seg == seg_prev)` for continuation chunks, 0 for openers).
  - K5 uses `_sel(dl, Lcur)`.
  - Result: 0 non-finite in other segments, and bitwise equal to the current code on clean input.

### A12/A11 backward NaN leak: FIXED in impl/a8 05:13–05:14 (K4 prefix rows `nr`, K5 select). Re-verified below.

### A12 claim wording (05:22)
- **"Programs ≤ 2× absolute chunks" (THM-A12 §0) is REFUTED.** The guard (P12 ≤ 4Q) accepts layouts with 3.76×
  ([33, 1]×960), 3.55× ([17, 1]×1820) and 2.91× ([31, 1, 1]×1000) programs (`a12_prog_ratio.out`).
- **Padded-stream bytes.** `scan_forward` materialises the padded stream: 182 % / 256 % extra rows on those packs. A
  1-to-1 port of `_gather` would therefore read and write them.
  - SYS-W3 byte constants give grp/abs = 1.036 for [17, 1]×1820, which the guard picks, and that is before charging its
    2.55·Q extra programs (CONJECTURED model).
  - SYS-W4 assumes masked loads, i.e. pads never touch HBM, and the guard is only safe under that assumption.
  - The impl and theorem should say so, or the guard should charge pad rows when they are materialised.

## Survived so far
- D9 (05:06), fp64 < 1e−11 and binary32 kernel-level < 1e−6 against my exact water-filling oracle:
  - tie groups at A = mc−1, mc, mc+1 (certified only at mc−1), extra evicted copies, integer ties;
  - cap exactly at a 3-way tie; one or three floored tokens;
  - ε = 0, which takes the D8 route;
  - −inf in y_I; K = M−1;
  - ascending vocab; production rows M = 131072 and 262144, K = 32/64/128, including flat_tail (44k capped) and
    floor_bind (12k capped, 71k floored).
- D9 bitwise = D8 on unclipped rows: per-row loss and gh in mixed tiles, plus gW/gb on all-unclipped batches, for fp64
  and bf16, stage on and off, 5 shapes (`d9_bitwise.py`, `d9_ties_prod.py`).
- A12 (05:08), exactness: fp64 against my per-step oracle plus complex step for x, dt, B, C, dt_bias, A_log and D, at
  ≤ 5.7e−14. Lengths 1, 15, 16, 17, 31, 32, 33, C, C+1, 255–257, empty segments, dt_min = 0.02 (pads not no-ops).
- A12 bitwise: per-token y/x̄/dt̄/B̄/C̄ match padded per-row runs **and A8-default (zero-padded) per-row runs** with 0
  differing words, in bf16x1, bf16x2 and fp64, for C = 32 and 128. They do **not** match A11-rule (unpadded, ragged)
  per-row runs: up to 800 words of y and 63 of dt̄ differ in bf16. Wording should say "= A8 default per-row".

## A10 spec-level (impl not landed yet): a decay-only skip predicate fails; a row-block-relative bound survives
Emulator `scratch/coord1/hunt-w4/a10_spec.py` → `.out`: one K3 chunk, C = 128, 32 × 32 tiles, impl/a8 bf16x2 slicing,
24 heads per family, seed 20261203.

**P_dec**: skip the lo slice of tile (I, J) iff `exp(S[first row of I] − S[last column of J]) ≤ e^−6` (decay only).
- Global rel-L2 error is 3.2e−6 to 4.6e−6 on realistic, heavy-tailed and fast-decay families; it skips the lo slice on
  16–30 % of causal tiles.
- The global metric fails at **3.1e−4** (30× the 1e−5 target) on `x_spike_readout_late`: a massive activation (×1e4)
  in tile 0, with only the last tile reading out.
- The per-row error reaches 2–3e−3 (bf16x1 level) for tokens after a massive activation (`x_spike_*`), a B spike
  (`B_spike_early`) or a Δ spike (`dt_spike`).

**P_mag**: lo bound of the tile ≤ θ × the diagonal tile's bound. It fails at θ = 2^−8 (1e−3) and at θ = 2^−12
(3.7e−5 to 6.3e−5) on the realistic families.

**P_full**: `2^−8 · max_{i∈I} Σ_{j∈J} |A_ij| max_p |X_jp| ≤ 1e−6 · Σ_{J'≤I}` (the same bound over all causal tiles of
row block I).
- It holds at the baseline bf16x2 error in every family and both metrics, and skips 15–30 % of causal tiles.
- It needs only a pre-pass over |L∘G∘Δ| tile maxima and |X| row maxima inside the program: 0 MACs and no host sync.

**MAC fraction**: at 32-row tiles only 6 of the 10 causal tiles are off-diagonal. Skipping 15–30 % of the K3 lo slice
gives at most about 1.08–1.16× fewer K3 MACs, which is borderline for the > 1.15× target. Finer tiles, or extending the
skip to the K6 and d/le state GEMMs, are needed.
