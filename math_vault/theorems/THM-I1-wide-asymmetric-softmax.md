# THM-I1 — Tiled online softmax for wide (D = 512) and asymmetric (D_QK = 192, D_V = 128) heads with native GQA, band and sink

Problem I1 (priority 0). Coordinator `math-swarm-1-semisep-divergences`.
Implementation: `impl/i1_wide_asymmetric_softmax.py` (numpy, 238 lines). Verification:
`verify/test_thm_i1_wide_asymmetric_softmax.py` (142 tests, ~11 s; tests the impl against a dense binary64 oracle and
complex-step derivatives of it). Data: `benchmarks/i1_wide_softmax/`. Mutation check: `scratch/coord1/lead/i1_mutations.py`
(10/11 caught; the 11th — dropping the segment-equality mask — is an equivalent mutant under per-segment tiling).

## 0. Status

| claim | status |
|---|---|
| Forward (o, lse) = dense softmax with causal mask, band W, per-head sink, segment ids, GQA, D sliced | proved (§2); impl vs oracle `< 1e−11` on 72 configurations (D ∈ {512, 192/128, 64}, W ∈ {∞,1,2,3,5,64}, sink on/off, segments on/off, N not a tile multiple) |
| Backward (dQ, dK and dV summed over the G heads of a group, dsink), optionally with a cotangent on lse (used by context-parallel merges, z-losses) | proved; vs complex-step of the oracle `< 1e−11` on 54 + 3 configurations; independently derived and checked at 50 digits by the symbolic subagent (`notes/coord1/ALG-I.md`) |
| SRAM per program ≤ 192 KiB for D ∈ {512, 192/128, 128, 64} and any G (≤ 16 heads stacked per program; larger groups loop over sub-groups) | accounting asserted (§3), G up to 32 tested |
| (1,8,7)/binary32 at N = 1024 (bf16 inputs) | measured on random data: o 1.2e−3, lse 3.1e−8, dQ/dK/dV ≤ 1.7e−3 relative L2 (§4) — measurements, not bounds: dQ has no relative bound under cancellation (§7) |
| Native 192/128 saves 1/3 of PV FLOPs (14 % of all FLOPs, 8–9 % of bytes) vs padding D_V to 192; GQA stacking removes the ×4 replicated K/V tensor | exact counts from the kernels' schedule (§5) |
| Per-segment tiling makes packed (varlen) results bitwise equal to per-row results, forward and backward | verified bitwise in the (1,8,7)/binary32 engine on 3 length sets (THM-I2 §3) |
| Wall-clock on a GPU | **not measured** (numpy reference) |

## 1. Operator

Heads `h = 0..Hq−1`, KV head `h // G` (`G = 4`), positions `t, j`, segment ids `σ`:
admissible `A(t) = {j : j ≤ t, j > t − W, σ_j = σ_t}`; `S_tj = q_t·k_j/√D_QK`; sink logit `s_h` (value 0, `−∞` = none);
`lse_t = log(e^{s_h} + Σ_{j∈A(t)} e^{S_tj})`, `p_tj = e^{S_tj − lse_t}`, `o_t = Σ_j p_tj v_j`. Since `W ≥ 1`, `t ∈ A(t)`:
no row is empty.

## 2. Algorithm and correctness

**Forward program** (KV head `h`, query tile of `BM` positions): rows = `G·BM` (head, position) pairs, head-major, so
one K/V tile serves all `G` heads (no replication). State per row: `m = s_h`, `l = [s_h > −∞]`, `acc = 0` (the sink is
the online-softmax initial element: counted exactly once). For each key tile `J` (width `BN`): `S = (Q K_J^T)·(1/√D)`,
the QK contraction accumulated over D slices of 128 in binary32 (512 = 4 × 128; 192 = 128 + 64, no padding);
masked entries `−∞`; `m' = max(m, max_J S)`, `a = e^{m − m'}`, `P = e^{S − m'}`, `l ← a l + ΣP`, `acc ← a acc + P V_J`
(PV accumulated over D_V slices); inactive rows (no admissible key in `J`) keep their state exactly.
End: `o = acc/l`, `lse = m + log l`.
**Tile schedule (per-segment, FlashAttention-varlen style)**: query tiles and key tiles start at each segment's start
and are clipped at its end; a query tile `[p0, p1)` visits key tiles from `start + ⌊(max(start, p0 − W + 1) − start)/BN⌋·BN`
up to `p1`. Tiles entirely above the diagonal, below the band or in another segment are never formed, and no tile spans
two segments, so every row executes exactly the tile shapes and sequence it would execute if its segment were run alone
(packed == per-row bit for bit, THM-I2 §3). For unsegmented input this is the usual absolute alignment. (An earlier
version let query tiles straddle segments with key tiles anchored per segment: 0–14 % more tile work and only
near-bitwise; replaced after the systems subagent's comparison.)
*Correctness.* The online recurrence maintains `l·e^{m} = e^{s} + Σ_{processed j} e^{S_tj}` and
`acc·e^{m} = Σ_{processed j} e^{S_tj} v_j` (induction over tiles; masked entries contribute `e^{−∞} = 0`; the sink
enters only through the initial state). Every admissible key lies in exactly one visited key tile of its row's query tile, so
after the last tile `o = acc/l` and `lse = m + log l` are the dense values. Slicing D changes only the association of
the dot products. ∎

**Backward program** (KV head `h`, key tile `J` of width `BNB`): with `D_t = dO_t·o_t`, for each query tile meeting `J`
(causal, band `t < j + W`, segment end): `P = e^{S − lse}` (masked), `dV_J += P^T dO`, `dP = dO V_J^T`,
`dS = P∘(dP − D)`, `dK_J += dS^T Q/√D`, `dQ += dS K_J/√D` (fixed loop order; on hardware a separate dQ program or
deterministic atomics), and `dsink_h = −Σ_t e^{s_h − lse_t} D_t`. With a cotangent `dlse` on lse: replace `D_t` by
`D_t − dlse_t` (so `dS = P∘(dP − D + dlse)`, `dsink_h = Σ_t p_{t,sink}(dlse_t − D_t)`). `dK, dV` sum the `G` heads in-program.
*Proof.* Softmax Jacobian over the augmented key set {sink} ∪ A(t) with `v_sink = 0`:
`∂L/∂S_tj = p_tj(dO_t·v_j − D_t)`, `∂L/∂s_h = −Σ_t p_{t,sink} D_t`; the rest is the chain rule through `S = QK^T/√D`
and `o = PV`. ∎

## 3. SRAM plan (`sram_plan`, asserted; bf16 operand 2 B, binary32 4 B; G = 4)

| case | forward tile | forward bytes | backward tile | backward bytes |
|---|---|---|---|---|
| D_QK = D_V = 512 | 8 positions × 4 heads = 32 rows; BN = 64; K/V slices of 128 | Q 32 KiB, O_acc 64 KiB, K/V slices 32 KiB, S 8 KiB, P 4 KiB → 140.4 KiB | 4 positions × 4 heads = 16 rows; BN = 16 | K, V 32 KiB, dK/dV acc 64 KiB, Q/dO 32 KiB, S/dS 2 KiB + bf16 copies 1 KiB, dQ part 32 KiB → 163.1 KiB |
| D_QK = 192, D_V = 128 | 16 × 4 = 64 rows; BN = 64 | 24 + 32 + 16 + 16 + 16 + 8 KiB → 112.8 KiB | 8 × 4 = 32 rows; BN = 64 | 24 + 16 + 48 + 32 + 12 + 8 + 16 + 8 (bf16 P, dS copies) + 24 KiB → 188.2 KiB |

The stacked row counts are fixed (G·BM = 32 / 16 rows for D = 512, 64 / 32 for D ≤ 256) and at most `GMAX = 16` heads
are stacked per program (a larger group, e.g. multi-query attention with G = 32, loops over head sub-groups; dK/dV still
accumulate over the whole group in the key-tile program), so the plan holds for every G (asserted for G up to 32;
earlier versions overflowed at G = 8 and at G ≥ 23 — counterexample subagent).
The 512-wide binary32 output accumulator is what limits D = 512 to 32 rows per program: K/V tiles are then re-read
`N/8` times per KV head, so this case is K/V-read-bound (§5). The systems subagent's report (`notes/coord1/SYS-I1.md`)
compares alternatives (splitting D_V across programs and recomputing S).

## 4. Floating point ('bf16' engine: (1,8,7) casts on Q, K, V, P, dO, dS; binary32 accumulation, state and exp)

N = 1024, one KV head, G = 4, bf16-representable inputs; relative L2 against the binary64 run (which equals the oracle
to `5e−16`):

| case | o | lse | dQ | dK | dV |
|---|---|---|---|---|---|
| D = 512 | 1.17e−3 | 3.1e−8 | 1.66e−3 | 1.65e−3 | 1.60e−3 |
| 192/128 | 1.21e−3 | 3.1e−8 | 1.70e−3 | 1.69e−3 | 1.51e−3 |
| 192/128, W = 256, sink | 1.28e−3 | 3.2e−8 | 1.67e−3 | 1.65e−3 | 1.63e−3 |

Emulation detail: a D slice's product is a binary32 GEMM result, and the slices are added in order; a hardware
kernel chaining all slices into one accumulator differs by about one ulp of S (the symbolic subagent's reference
chains), invisible at the engine's error level. Tile sizes do matter at that level (BN 32 → 64 moves o by ~5e−4).
The output error is set by rounding `P` to (1,8,7) before PV (asserted: it is above `2^{−12}`, i.e. the rounding is in
effect, and below `2^{−8}`); `lse` stays at binary32 level because it is computed from the binary32 state.

**Bound and acceptance threshold** (precision subagent, `notes/coord1/PREC-I.md`, proved and asserted elementwise on 36
cases × 4 kernel variants, worst measured/bound 0.895 on adversarial data): to first order
`|Δo_t| ≤ v8·Σ_j p_tj|v_j| + (c·γ_{D+1}·max A + 87u32 + (1+R)u_e)·Σ_j p_tj|v_j − o_t| + O(u32)` — rounding `P` to (1,8,7)
is the only `u8`-level term; all binary32 effects stay ≤ 0.17 u8. Componentwise backward bounds hold for `D_t`, dV, dK,
dQ (worst ratios 0.22, 0.79, 0.32, 0.68). Test threshold `τ_X = 2·sqrt(Φ_X + Ω_X)/‖X‖ + 64u32` (Φ: predicted variance from
rounding `P`, `dS`; Ω: rounding of a (1,8,7)-stored output), within 0.80–1.10 of measured errors over 64 runs; for i.i.d.
Gaussian data `τ = 3.4e−3 (o), 3.5e−3 (dV), 4.9e−3 (dK), 5.4e−3 (dQ)` — now asserted by the production test.
Design choices this confirms: lse from a separate binary32 row sum (from the rounded `P` its error reaches `v8`); scale
applied to S after the GEMM (folding `1/√D_QK` into the (1,8,7) Q raises the output error 53 %–5× and the lse error
×4000–7000 unless D_QK ∈ {64, 256}); the G-head dK/dV sum in the binary32 accumulator (rounding per head first adds 24 %);
`D_t = dO·o` from the binary32 `o` — if O is stored in (1,8,7), dQ error grows 25× on data whose keys/values share a
mean. Even with binary32 `o`, rounding `dS` leaves a common error on every dQ row when keys share a mean (measured
1.48e−2 vs 1.69e−3 on Gaussian keys). **Rank-1 dQ epilogue (implemented)**: since `dQ_t = Σ_j dS_tj (k_j − m) + (Σ_j dS_tj) m`
for any `m`, the backward accumulates the row sums of the rounded `dS` it feeds to the dQ product and replaces them by the
exact value `Σ_j dS_tj = p_sink D_t + (1 − p_sink) dlse_t`, with `m` = the segment's key mean: shifted-mean dQ error
1.48e−2 → 1.97e−3, Gaussian unchanged (precision subagent proposed it; symbolic subagent added the dlse term and the
per-segment mean, which keeps packed == per-row bitwise). Exact in exact arithmetic (complex-step tests unchanged).
The precision subagent reran every bound with this module's own tiles (forward worst ratio 0.895 adversarial / 0.48–0.72
random; backward 192/128: dV 0.78, dK 0.26, dQ 0.28; D = 512: dV 0.69, dK 0.06, dQ 0.09 — all ≤ 1). Caveat: at D = 512 a
backward query tile has only 4 positions (16 stacked rows), so dK/dV are accumulated over ~N/4 binary32 adds and the
worst-case bound reaches 0.125 u8 at N = 32768 (192/128: 0.063 u8; realistic ≈ 5e−6, invisible next to the bf16
roundings). No fix fits 192 KiB at these tiles (systems subagent): a second binary32 dK/dV buffer for a two-level sum
needs 226 / 256 KiB; more rows per add fits for D = 512 only with single-buffered Q/dO (R = 32, 164 KiB, halving the
worst case at the cost of load/compute overlap); writing per-part partials to HBM adds S × 537 MB at N = 32768 against
873 MB of required backward traffic. Kept as a documented worst-case figure. Normalising o by the row sum of
the rounded P while keeping lse from a separate binary32 sum ("C2") gains 2–3 % on Gaussian data and ~3× when V has a
large mean, and nothing once o is stored in (1,8,7) — optional, not used; taking lse from the rounded sum ("C") makes
the lse error ~2000× worse (both subagents, independently reproduced).

## 5. Cost (per layer, Hq = 32, G = 4, training fwd+bwd, bf16 operands; counted from the kernels' own schedule)

`cost()` enumerates the same (query tile, key tile) visits the kernels execute (checked against instrumented counters,
`test_cost_counts_the_kernels_own_tile_visits`). FLOPs count computed tile entries (masked entries inside visited tiles
included; within 1–6 % of the admissible-pair count). Bytes: forward reads Q once and K/V once per visit, writes O and
lse; backward reads K/V once per key-tile program, Q, dO, lse, D once per visit, read-modify-writes the binary32 dQ
partial per visit and writes dK, dV.

| N | 512: TFLOP / GB (fwd + bwd) | 192/128 native: TFLOP / GB | 192/128 padded D_V: TFLOP / GB | replicated K/V (192/128): GB / storage |
|---|---|---|---|---|
| 1024 | 0.124 / 1.13 + 6.13 | 0.041 / 0.76 | 0.048 / 0.83 | 0.79 / 20 MiB (native 5) |
| 2048 | 0.488 / 4.25 + 24.3 | 0.159 / 2.90 | 0.186 / 3.17 | 2.95 / 40 MiB |
| 4096 | 1.94 / 16.5 + 96.6 | 0.628 / 11.3 | 0.733 / 12.4 | 11.4 / 80 MiB |
| 8192 | 7.72 / 65 + 386 | 2.49 / 44.7 | 2.91 / 48.8 | 44.9 / 160 MiB |
| 16384 | 30.8 / 258 + 1540 | 9.93 / 178 | 11.6 / 194 | 178 / 320 MiB |
| 32768 | 123 / 1030 + 6160 | 39.7 / 708 | 46.3 / 773 | 709 / 640 MiB |

Band `W = 4096`: 192/128 at N = 32768 drops to 9.4 TFLOP / 169 GB. Native 192/128 vs padding D_V to 192: PV FLOPs −33 %,
total FLOPs −14 %, bytes −8 to −9 %. **Guard / zero regression**: the native kernel never does more FLOPs or bytes than
either baseline at any N (asserted for all 18 rows), so it is selected unconditionally; at N = 1024 it equals the padded
kernel for D_QK = D_V. **Where the bytes go** (corrected after the adversarial audit): GQA stacking does not reduce K/V
tile reads relative to per-head programs with the same rows — it removes the replicated tensor (4× storage and a repeat
pass); at D = 512 the *backward* dominates the traffic (6.1 of 7.3 GB at N = 1024): with only 16 key positions per
backward program (SRAM), Q, dO, lse, D are re-read and the binary32 dQ partial is read-modify-written once per visit.
The alternative separate dQ program (FlashAttention-2 style) trades this traffic for +28 % FLOPs; follow-up I4 targets
both directions.

**Independent systems check** (`notes/coord1/SYS-I1.md`; C++ tile programs, binary64 build vs dense reference
≤ 3.7e−14 on 72 configurations; CPU measurements, 1 thread, medians of 5, N = 1024–4096; GPU numbers there are a model):
* native 192/128 vs padded 192/192: 0.84–0.87× forward, 0.86–0.88× backward time (FLOP ratios 0.833 / 0.857); vs padded
  256/256: 0.54–0.68× / 0.63–0.67×. Padding gives bitwise-identical results, so it has no numerical justification.
* GQA stacked vs one head per program: 0.94–0.98× / 0.89–0.98×; vs replicated K/V ×4: 0.92–0.98× / 0.88–0.99×. The "×4"
  does not appear in L2→SRAM K/V traffic at a fixed row budget (proved and counted, 1.001–1.08); it appears in HBM
  against a materialised repeat (×2.6 forward, ×2.8 backward) and in the backward, where stacking keeps the group's
  dK/dV sum in SRAM instead of writing and re-reading `G × N × (D_QK + D_V)` binary32 per-head gradients (HBM ratio 0.53).
* band W = 128: 0.10–0.41× / 0.08–0.36× of full causal; the guard `band iff 0 < W < N` has exactly zero regression
  (W ≥ N reduces to the causal tile set).
* D = 512: splitting D_V across programs and recomputing S is **not** the way out (×2: 1.44× slower, ×4: 2.23× measured;
  1.29× modelled on a GPU). Larger forward tiles fit if S/P are not double-buffered: R = 48 rows (188.4 KiB) for D = 512
  and R = 128 (177 KiB) for 192/128 in the subagent's accounting (needs 16-row MMA granularity for R = 48); relaxing the
  rule to keep accumulators in registers would be worth ≈ 1.33× forward / 2× backward (model).
* dQ: a separate deterministic dQ program costs 1.38–1.40× the MMA FLOPs (CPU 1.14–1.43× slower) and is modelled
  0.79–0.87× of fused atomics on a GPU — hardware-dependent; the impl accumulates dQ in a fixed order (deterministic).

## 6. Verification map

| claim | test |
|---|---|
| forward | `test_forward_matches_dense_oracle` (72) |
| backward | `test_backward_matches_complex_step` (54), `test_backward_with_lse_cotangent` (3) |
| engine semantics, P rounding | `test_engine_semantics_operand_rounding` |
| rank-1 dQ epilogue | `test_dq_rank1_correction_on_keys_with_shared_mean` |
| (1,8,7) parity, production | `test_low_mantissa_parity_production` |
| SRAM | `test_sram_plan_within_192_kib` |
| cost, guard | `test_cost_table_and_guard` |

## 7. Limitations

Input contract (enforced by explicit `ValueError` checks after the adversarial audit, `notes/coord1/HUNT-I.md`): `Hq` a multiple of `Hkv`;
segment ids non-decreasing (reused ids would make the equality mask link separate runs — the same requirement is now
asserted in `impl/a3_short_conv.py` and `impl/a8_tiled_semisep_scan.py`); engine names validated. A non-finite value in
V at a masked key poisons the earlier rows of the same diagonal tile (`0·NaN` inside the PV product, as in standard
kernels); because tiles never span two segments, this stays inside one document — a bad document cannot NaN another
one in a packed batch (tested forward and backward, `test_nonfinite_value_in_one_document_never_reaches_another`).
A straddling-tile kernel does leak across documents (reproduced by the systems subagent). The backward masks `dS`
with a select, so a NaN in dO no longer reaches dK of later keys even inside its own tile (symbolic subagent;
checked: NaN in dO at position 150 → no non-finite dK beyond key 150); dV of later keys in the same diagonal tile
still sees it through `0·NaN` inside the `P^T dO` product (as in standard kernels). `dQ` has no relative bound when
`Σ_j dS_tj k_j` cancels (all-equal keys: relative error 7e6, identical to an idealised `rn(dS)·K`); its bound is
normwise relative to `|dS||K|`.
numpy emulation (BLAS GEMMs inside a tile; row results can differ in the last bit with matrix shape); no GPU timing;
the D = 512 tile choice is SRAM-feasible but traffic-heavy; dQ is accumulated in a fixed loop order (deterministic)
rather than by atomics.

## 8. Prior art (literature scout, `notes/coord1/literature/LIT-I1-I2.md`; labels FETCHED / CODE-READ / RECALLED there)

* D = 512: FlashMLA's Hopper decode kernel (D_QK 576, D_V 512) uses ~225 KiB shared memory plus ~128 KiB of registers
  for the output accumulator and splits D_V into two 256-wide halves sharing one running max; FA4 also splits D_V.
  No dense training backward for D = 512 was found in FA2/FA3/FA4/FlashMLA. The plan here fits 192 KiB *including*
  the binary32 accumulators, at the price of small row counts (§5); splitting D_V is follow-up I4 (with FlashMLA as
  prior art for the forward).
* 192/128: FA2 pads V; FA3 has a native forward but pads V to 192 in the backward; FlexAttention rounds 192 up to 256.
  The 128 + 64 slice split used here avoids padding in both directions.
* PackGQA (heads stacked into tile rows) never visits more K/V tiles than per-head programs with the same rows and
  visits as many when rows = key-tile size — matching §5's caveat; its gains are no replicated K/V and better tile
  fill. In the backward the group's dK/dV are accumulated on-chip over all G heads with one rounding (as FA4 and
  FlexAttention do; FA2 rounds per head before summing).
* Sinks: vLLM and FA4 include the sink in the returned lse (as here); FlashMLA excludes it; vLLM's lse overflows when
  `s − rowmax > ~88.7`, which cannot happen here because the running max starts at `s`. `ds = −Σ_t e^{s − lse_t} D_t`
  everywhere.
