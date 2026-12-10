# THM-A8 — Tile-scheduled 1-semiseparable chunk scan with segment resets: drop-in forward + exact adjoint

Problem A8 (priority 0). Coordinator `math-swarm-1-semisep-divergences`.
Implementation: `impl/a8_tiled_semisep_scan.py` (235 lines, numpy only; the planner `sram_plan`/`plan` lives in `impl/a8_plan.py` and is re-exported). Verification:
`verify/test_thm_a8_tiled_semisep_scan.py` (16 tests, 4.5 s; tests the impl against an independent per-step binary64
oracle). Data: `benchmarks/a8_tiled_scan/thm_a8_engine_errors.json`, `thm_a8_complexity.json`.
Builds on THM-A1 (engine error model, 2-slice products, row-prescale guard) and THM-A2 (chunk adjoint, four-term `ā`,
boundary states/costates, resets).

**Wave-3 changes (THM-A11, THM-A9).** The module is now 249 lines. (1) Arbitrary contiguous chunk lists (`bounds=`) and
provider/consumer hooks for a fused producer of x, B, C. (2) Without h0, position 0 is an exact reset (`a_0 := 0`); this
changes some low bits relative to the earlier module, which is otherwise bit for bit identical when h0 is given
(`scratch/coord1/lead/a8_bitwise_check.py`). (3) Decay × state products in K2, K3 and K6 are **selects**
(`where(decay ≠ 0, decay·state, 0)`), so a non-finite state never crosses a reset (0 × NaN = NaN before). (4) Boundary
states are stored only for chunks that do not open a segment: an opener's carry-in is never read. With the default
uniform chunks this is `⌈T/C⌉` minus the chunks that start at a reset; with segment-aligned chunks it is
`Σ_s (⌈L_s/C⌉ − 1)` (THM-A11).

**Wave-4 changes (THM-A12; explicit `bounds=` only, default schedule bit for bit unchanged).** (5) The double-single
prefix sums restart at every segment start inside a chunk. (6) Every J-tile GEMM in K3/K6 runs over the rows
`[j0, end of the segment run containing column j1 − 1)` only: the block-diagonal and causal skip. (7) The K6 row term
`w_L` is a select. Together with (3)–(4), these make a grouped program's pieces bitwise equal to their per-row runs and
isolate pieces inside a program.

## 0. Status

| claim | status |
|---|---|
| Forward and adjoint of the operator below, arbitrary interior resets, `T` not a multiple of `C`, groups | exact algebra (A2 Thms 1–5); impl vs per-step oracle `< 1e−11`; every cotangent vs complex-step of the oracle `< 1e−11`, with and without state retention |
| Per-program SRAM ≤ 192 KiB at `C=128, N=128, P=64, H/G=8` | accounting (`sram_plan`, asserted): max 186 KiB (K6) |
| (1,8,7) engine, production shape (`T=1000, H=64, G=8, P=64, N=128`), representable inputs | measured: `bf16x2` forward 2.4e−6, cotangents ≤ 2.5e−6; `bf16x1` 1.6e−3 |
| Two binary32 safeguards (double-single prefix sum; power-of-two row prescale to max ≈ 2^40) | load-bearing: adversarial inputs give 1.7e−3 / 1.6e−3 without them, 2.4e−6 / 3.3e−6 with them |
| A worst-case bound certifying `< 1e−5` for `bf16x2` | **not claimed** (THM-A1: the 2-slice error is componentwise `≲ u²/2` per GEMM; end-to-end is measured) |
| Faster than the sequential recurrence in multiply-adds | **no**: 4.25× more MACs (`bf16x1`); the chunked form trades MACs for matrix-engine work (§4) |

## 1. Operator

Per sequence (batch handled by the caller), heads `h = 1..H` in `G` groups (`h ↦ g(h) = ⌊h/(H/G)⌋`):

    u_t = dt_t + dt_bias,  Δ_t = clip(softplus(u_t), dt_min, dt_max),  A = −exp(A_log),
    a_t = A Δ_t  (set to 0 at reset positions),  γ_t = [seg_t = seg_{t−1}] exp(a_t),
    H_t = γ_t H_{t−1} + B_{t,g} (Δ_t x_t)^T,   y_t = H_t^T C_{t,g} + D x_t,   H_0 = h0.

Shapes `x (T,H,P)`, `dt (T,H)`, `B, C (T,G,N)`, `seg (T,)`, `h0 (H,N,P)`. A reset at `t` (`seg_t ≠ seg_{t−1}`) zeroes the
state before step `t`; nothing is assumed about where resets fall relative to chunk boundaries.

## 2. Algorithm (chunk `C = 128`; per chunk `q` with steps `s..e`)

Decay data from one prefix sum per chunk and head, `S_i = Σ_{k=s}^{i} a_k` computed as `hi + lo` (double-single:
`hi` = binary32 running sum, `lo` = running sum of the exact two-sum errors), and masks from segment ids only:

    L_ij = [i ≥ j][seg_i = seg_j] exp((hi_i − hi_j) + (lo_i − lo_j)),   d_i = [seg_i = seg_{s−1}] exp(S_i),
    le_j = [seg_j = seg_e] exp(S_e − S_j),   δ = d_e.

The exponent is masked *before* `exp` (no `inf·0`). With `X = x` (raw input, stays (1,8,7)-representable) and `Δ` folded
into the binary32 left operands:

| kernel (grid) | computation |
|---|---|
| K1 chunk_state (q, h) | `local_q = B^T diag(le∘Δ) x` |
| K2 state_passing (h; sequential in q) | `Hb_q = H_{s−1}`, `H_e = δ_q Hb_q + local_q` (boundary states, the only tensor kept) |
| K3 chunk_scan (q, g; heads looped) | `G = C B^T` once per group; `Y = d∘(C Hb_q) + Σ_J (L_{:,J}∘G_{:,J}∘Δ_J) x_J` over column tiles `J` of width 32 |
| K4 bwd local (q, h) | `U_q = C^T diag(d) Ȳ` |
| K5 costate passing (h; reverse in q) | `Lin_{Q−1} = Φ`, `Lin_{q−1} = U_q + δ_q Lin_q`, `h̄0 = U_0 + δ_0 Lin_0` |
| K6 chunk bwd (q, g; column tiles `J` of 16, heads inner) | below |

K6, with `Z̃_J = (Ȳ x_J^T)∘Δ_J`, `M_J = L_J∘G_J`, `N_J = L_J∘Z̃_J`, `W_J = M_J∘Z̃_J`:

    X̃̄_J = M_J^T Ȳ + le_J∘(B_J Lin),   B̄_J = Σ_{heads} N_J^T C + le_J∘(x_J Lin^T Δ_J),   C̄ = Σ_{heads} Σ_J N_J B_J + d∘(Ȳ Hb^T),
    ā_r = Σ_J Σ_{j∈J, j<r} V_rj  (V = suffix-sum over rows of W_J)  +  Σ_{i≥r} wH_i + Σ_{j<r} wL_j + δ ⟨Lin, Hb⟩,
    wH_i = d_i ⟨C_i, (Ȳ Hb^T)_i⟩,   wL_j = le_j ⟨B_j, (x Lin^T Δ)_j⟩.

The rectangle term adds exactly the entries `W_ij` with `i ≥ r > j` (THM-A1 Thm 1, cancellation-free); the tiling by
full-height column blocks lets each tile finish its own part. Chain to the inputs:
`x̄ = Δ X̃̄ + D ȳ`, `Δ̄ = ⟨X̃̄, x⟩ + A ā` (`ā := 0` at resets), `Ā_log = Σ_t ā_t A Δ_t`, `dt̄ = Δ̄ σ(u)[dt_min < softplus(u) < dt_max]`,
`dt_bias̄ = Σ_t dt̄`, `D̄ = Σ ⟨ȳ, x⟩`.

**Correctness.** K1–K6 are THM-A2 Theorems 2, 3 and 5 (chunk-local forward/backward with carries, reset handling via the
log-domain `L`, boundary states/costates by scalar-coefficient scans) with `X̃ = diag(Δ)x` substituted; the
substitution only moves the diagonal `Δ` between operands. Padding to a multiple of `C` uses `x = B = C = 0`, `a = 0`
and the last segment id, so pads change neither outputs nor the final state. Verified against an independent per-step
oracle for five shape families (`T ∈ {17, 64, 77, 128, 300}`, chunks 8/16/128, resets inside chunks and exactly at chunk
boundaries, `dt` clipping active on some entries) — forward and final state `< 1e−11`, all eight cotangents against
complex-step derivatives of the oracle `< 1e−11`, both for retained and recomputed boundary states.

**Engines.** `mm(A, B, eng, split)`: `'fp64'` exact; `'bf16x1'` rounds both operands to (1,8,7), binary32 accumulation;
`'bf16x2'` additionally splits the binary32 operand (`split='A'|'B'`: `L`-weighted tiles, states `Hb`, costates `Lin`,
`d∘Ȳ`) into `h = rn(2^{−e}A)`, `l = rn(2^{−e}A − h)` with `e = (exponent of the row maximum) − 40` and returns
`2^{e}(hB + lB)`. Products whose operands are both input tensors (`C B^T`, `Ȳ x^T`, `x Lin^T` after slicing `Lin`) use one
GEMM: for representable inputs their products are exact in binary32 (THM-A1 Lemma 2).

## 3. SRAM plan (bytes per program; bf16 operand 2 B, binary32 4 B; sliced operands count twice)

| kernel | resident buffers | KiB |
|---|---|---|
| K1 | state acc `N·P·4`, `(le Δ B)` slices `2·2·BK·N`, `x` slice `2·BK·P`, vectors | 54 |
| K2, K5 | state + carry `2·N·P·4` | 64 |
| K3 (q, g) | `G = C B^T` `C·C·4`, `C`/`B` slices, `L∘G∘Δ` tile binary32 + 2 slices, `x_J`, `Y` acc `C·P·4`, `C Hb` operands, vectors | 166 |
| K4 | `U` acc, `Ȳ Hb^T` acc `C·N·4`, slices, vectors | 162 |
| K6 (q, g) | `C` resident, `G_J`, `B_J`, `B̄_J` acc, `C̄` acc `C·N·4`, `ā` acc `(H/G)·C·4`, per head `x_J`, `Ȳ`, `Z_J`, `M/W_J` + slices, `L_J`, `X̄_J` acc, `Lin` slice, `x_J Lin^T` slice, vectors | 186 |

Tiles: `C = 128`, `BN = 32` (forward), `BN = 16` (backward), `BK = 32`. No `C×C` tensor leaves a program; the only
tensor kept between forward and backward is `Hb` (`⌈T/C⌉·H·N·P` floats, equal to `|x|·N/C`); `retain_states=False`
keeps nothing and recomputes K1/K2 in the backward.

## 4. Complexity and crossover (`batch = 8`, `H = 64`, `P = 64`, `G = 8`, `N = 128`, `C = 128`)

Multiply-adds (`s = 2` for `bf16x2`, else 1), per chunk:
forward `G C²N + H(s C²P + 2s CNP)`; backward `G C²N + H(C²P + s C²P + 2s C²N + 4s CNP)`.
"Reference" = the same chunked algorithm under autodiff, retaining `G` per group and `L`, `M` per head;
"sequential" = the per-step recurrence (`6NP` MACs per head-step fwd+bwd, retains all `T` states; not matrix-engine work).

| T | reference MACs / retained | A8 bf16x1 MACs / retained | A8 bf16x2 MACs | sequential MACs / retained |
|---|---|---|---|---|
| 1024 | 5.80e10 / 672 MiB | 5.80e10 / 128 MiB | 1.10e11 | 2.58e10 / 16 GiB |
| 2048 | 1.16e11 / 1.31 GiB | 1.16e11 / 256 MiB | 2.19e11 | 5.15e10 / 32 GiB |
| 4096 | 2.32e11 / 2.63 GiB | 2.32e11 / 512 MiB | 4.38e11 | 1.03e11 / 64 GiB |
| 8192 | 4.64e11 / 5.25 GiB | 4.64e11 / 1 GiB | 8.76e11 | 2.06e11 / 128 GiB |
| 16384 | 9.28e11 / 10.5 GiB | 9.28e11 / 2 GiB | 1.75e12 | 4.12e11 / 256 GiB |
| 32768 | 1.86e12 / 21 GiB | 1.86e12 / 4 GiB | 3.50e12 | 8.25e11 / 512 GiB |

**Against the production kernel (Mamba-2 SSD Triton, CODE-READ by the literature scout, `notes/coord1/literature/
LIT-A3-D2.md` §7).** Its backward keeps `CB = C B^T` per chunk and group in fp32 (`⌈T/C⌉·G·C²` floats: 32 MiB at
`T = 1024`, batch 8, `C = 128`) and recomputes `dt`, the decay sums, the chunk states and the passed states. So the
"reference" column above (an autodiff retention of `G`, `L`, `M`) overstates what production code keeps. A8 with
`retain_states=True` keeps the boundary states (`⌈T/C⌉·H·N·P` floats = 4× Mamba-2's `CB` at this shape); with
`retain_states=False` it keeps nothing and recomputes K1/K2 (+`H s CNP` MACs per chunk, ≤ 13 %). Pick
`retain_states=False` when matching Mamba-2's memory matters; the default trades 4× memory for skipping that recompute.
Other differences: Mamba-2 computes softplus as `log(exp(x)+1)` in the Triton ≥ 3 build (relative error 4e−4 at
`x = −10`, 0 output below −17, per the scout's float32 emulation); A8 uses `logaddexp`. Mamba-2 assigns the initial state
to segment id 0; A8 (like causal-conv1d) continues it into token 0's segment.

**Guard** (`plan()` in the impl, asserted): engine `bf16x1` — identical MACs to the reference at every `T`, hence zero
regression at `T = 1024`, with 5.25× less retained memory than the autodiff reference (but see the Mamba-2 comparison above) — unless a relative-error target below `4e−3` is requested,
then `bf16x2` (1.89× MACs, measured 2.4e−6). Boundary states are retained iff `batch·⌈T/C⌉·H·N·P·4` fits the budget
(default 4 GiB: all six sizes); otherwise they are recomputed (+`H·s·CNP` per chunk, ≤ 13 %).

## 5. Floating point (measured, `verify/test_thm_a8_*`)

Production shape, `T = 1000` (not a multiple of 128), 6 resets, representable `x, B, C, Ȳ`; relative L2 error against the
binary64 run of the same impl on the same inputs:

| engine | y | x̄ | dt̄ | Ā_log | B̄ | C̄ | dt_bias̄ |
|---|---|---|---|---|---|---|---|
| bf16x1 | 1.60e−3 | 1.59e−3 | 1.53e−3 | 2.61e−4 | 1.66e−3 | 1.66e−3 | 1.56e−3 |
| bf16x2 | 2.38e−6 | 2.34e−6 | 2.25e−6 | 4.11e−7 | 2.48e−6 | 2.49e−6 | 2.17e−6 |

Adversarial inputs (single chunk, `bf16x2`): (i) `a_0 = −79.5`, then `a_t = −3.7e−6` (below half an ulp of 79.5): a plain
binary32 prefix sum stagnates and all `L_ij` (`i, j ≥ 1`) become exactly 1; error 1.7e−3 without the double-single sum,
2.4e−6 with it. (ii) only `b_0 ≠ 0`, `C_0 = 0`, `a_1 = −80`: `M_i0 ≈ 2e−37` is normal but its low slice is below the
(1,8,7) normal range; error 1.6e−3 without the prescale, 3.3e−6 with it. Normalising rows to maximum ≈ 1 is not
enough (kill A8-K1, `kills/KILL-A8-D2-wave2.md`): a row holding 72 and a tiny entry `~1e−37` that carries the output gives
2.2e−2 (scaled to 1, both directions) or 1.9e−4 (scaled up only); scaling the row maximum to `2^40` keeps the low slice
of every entry down to `2^{−158}·max` normal (2.8e−6) and leaves `2^88` headroom before binary32 overflow of `hB`.
Outputs below the binary32 normal range (`|y| < 1.2e−38`) cannot be computed to relative accuracy by any binary32 engine.

Bounds that hold (THM-A1): every `bf16x2` GEMM with one representable operand has componentwise error
`≤ (u²/2 + γ_k)` times `|A||B|` above the underflow threshold; the end-to-end figure above is a measurement, not a bound.

## 6. Verification map

| claim | test |
|---|---|
| forward, final state vs oracle | `test_forward_matches_oracle_fp64` (5 shape families) |
| all cotangents vs complex-step | `test_backward_matches_complex_step_of_oracle` (retain and recompute) |
| dense resets, steep decays, no NaN | `test_resets_kill_gradient_and_never_produce_nan` |
| engine parity, production shape | `test_low_mantissa_engine_parity_production_shape` |
| safeguards are load-bearing | `test_stagnating_prefix_sum_needs_double_single_cumsum`, `test_low_slice_underflow_needs_power_of_two_prescale` |
| SRAM ≤ 192 KiB | `test_sram_plan_within_192_kib` |
| table, guard | `test_complexity_table_and_guard` |
Mutation check (`scratch/coord1/lead/a8_mutations.py`): dropping `wL`, including the diagonal in the rectangle, removing
the reset mask, plain prefix sum, removing the prescale, unmasking the clip gradient, wrong carry-in segment — each is
caught by at least one test.

## 7. Limitations

* Input contract (explicit `ValueError`s, added after the wave-3 adversarial audit): segment ids non-decreasing
  (reused ids would link separate runs through the `seg_i = seg_j` masks: measured error 0.66); engine name in
  {'fp64', 'bf16x1', 'bf16x2'}.

* numpy emulation: the program grid is a Python loop over chunks vectorised over groups/heads; the tile loops are
  explicit. Accumulation order inside one GEMM is the BLAS order, binary32 (numpy's sgemm may flush subnormals).
* `bf16x2` assumes `x, B, C, Ȳ` are (1,8,7)-representable (bf16 tensors); otherwise their rounding is an input
  perturbation of size `u` that no scheme removes.
* No wall-clock benchmark on a matrix engine; the MAC/byte table is a count.
* Batch is not vectorised inside the impl.
