# THM-A9 — Fused K = 4 conv + chunk scan (Mamba block): the conv output is never materialised

Problem A9 (priority 1). Coordinator `math-swarm-1-semisep-divergences`.
Implementation: `impl/a9_fused_mamba_block.py` (110 lines) using `impl/a3_short_conv.py` and the provider/consumer
hooks added to `impl/a8_tiled_semisep_scan.py`. The default A8 schedule is unchanged bit for bit when h0 is given; with
h0 = None, position 0 is an exact reset, which changes some low bits (THM-A11 §2). Verification:
`verify/test_thm_a9_fused_mamba_block.py` (9 tests, 0.4 s). Data: `benchmarks/a9_fused_block/thm_a9_cost.json`.
Mutation check: `scratch/coord1/lead/w3_mutations.py` (4/4 caught).

**Revision (wave 3, after review).** The first version's headline "−42.9 % retained bytes" holds only against a naive
composition that keeps u, and only when the block input xBC is left out of the count. The default upstream Mamba-2
training path already recomputes the conv in its backward and keeps no u, so against it the retained saving is 0
(literature scout, `notes/coord1/literature/LIT-W3.md` §2.1, code-read of `mamba_split_conv1d_scan_combined`). The
corrected scope, the systems SRAM plan, and a memory-capacity guard are below; the record is in
`kills/KILL-A9-A11-D8-wave3-corrections.md`.

## 0. Status

| claim | status |
|---|---|
| Fused block = conv (K taps, SiLU, segment masks, initial window X0) followed by the A8 scan, forward and every cotangent (xBC, X0, conv w and bias, dt, A_log, dt_bias, D, h0) | proved (§2); vs independent oracle `< 1e−11`, vs complex-step `< 1e−10` for chunks of 128, 64, 16, 2 (shorter than the halo) and 1–6 segments |
| Same results as the unfused composition (H1 engine) | `< 1e−13`; forward bitwise per token in binary64, and in the (1,8,7) engines when the unfused path hands the scan u in the engine dtype (independent check, ALG-W3 A9.4; hunt-w3 A9-3). Backward x̄BC differs at rounding level on the K − 1 rows before each chunk start (halo cotangent added in a different order); a tap-ordered halo epilogue makes it bitwise (ALG-W3) |
| No conv output kept between forward and backward | asserted (`ctx` holds xBC and boundary states only; none with `retain_states=False`) |
| Retained bytes vs the **naive** layout (u kept): −42.9 % excluding xBC, −30.0 % counting xBC (−29.9 % with dt, seg; SYS-W3), −100 % of the non-input bytes with `retain_states=False`; at N = 256 state width the cut is 21–29 % (hunt-w3) | counted (§3) |
| Retained bytes vs the **upstream memory-efficient** path (`mamba_split_conv1d_scan_combined`, no u kept) | **0** (refuted as a saving); real gains there: no u / dx̄BC transients (17–54 KB/token), ~6 fewer HBM passes over a T × Dc slab per step, fewer launches (LIT-W3 §2.7; SYS-W3 A9.4: −8.4 % (V1) to −20.7 % (V2) HBM bytes) |
| Conv recompute +1.39 % of the scan MACs (5 conv evaluations per row in forward + backward: K1, K3, K4, K6 and the consumer's recompute) | counted (§3) |
| Retained saving is real where u is kept today: fla GDN/KDA keep post-conv q, k, v | cited (LIT-W3 §2.5), not implemented |
| (1,8,7)/binary32: fused no less accurate than unfused with u stored in (1,8,7) | measured (both engines). Where it helps (PREC-W3 A9.2, PROVED by inspection): fused and unfused feed **bit-identical** x/B/C operands to every GEMM (the operand cast rounds u to (1,8,7) in both), so the scan part `y − Dx` is identical. Fusion helps only where u is used elementwise: the skip `D·x`, `D̄`, `⟨X̃̄, x⟩`, the `ā` decay terms, and, if the unfused layout stores ū in (1,8,7), the conv backward (+1.3e−3 on x̄BC, w̄, c̄b avoided; PREC-W3 A9.3). End to end the y gain therefore depends on `‖Dx‖/‖y − Dx‖`: ~5 % at hunt-w3's shape, 1.6e−3 → 3.3e−4 at prec-w3's (D = 1, skip-dominated); `D̄` 1.5e−3 → 6e−7 (PREC-W3 A9.4) |
| SRAM ≤ 192 KiB per fused program | systems plan (SYS-W3 A9.1, buffer lists): forward K1f/K3f/K4f ≤ 179.5 KiB; backward V15 184.4 KiB (bf16x1), V1 188.4 KiB (bf16x2); the fully fused adjoint (V2, = the numpy consumer's placement) needs 200–208 KiB at BN = 16 and fits only with 8-column tiles (V2b8, 178–184 KiB). `impl` exports the table and `variant(eng)` |
| Speed | not a speed play: roofline V1 0.96–0.98× without overlap, 1.07–1.09× with (SYS-W3 A9.7, CONJECTURED); no GPU timing |

## 1. Operator

`u = SiLU(conv_K(xBC))` over `Dc = H·P + 2·G·N` channels (depthwise, segment masks `[seg_t = seg_{t−k}]`, initial window
X0 with ids seg0), `u → (x, B, C)`, then the A8 scan `y = SSD(x, dt, A_log, B, C; seg, D, h0)`.

## 2. Theorem (fused evaluation)

The scan reads x, B, C only through `_chunk(q)`. With a provider that returns, for chunk `[s, e)`, the conv of rows
`[s, e)` computed from their xBC rows and the K − 1 halo rows before them (extended array `(X0, xBC)`, rows `s..s+K−2`,
with their ids), every chunk sees exactly the unfused u rows: THM-A3 Thm 2 (the suffix of a causal conv depends on the
prefix only through the last K − 1 rows) applied at every chunk start — also when a chunk is shorter than K − 1 (the halo
then spans several earlier chunks or X0). Per token the operation sequence is that of the full conv, so u — and the
forward — are bitwise the unfused ones in binary64.
Backward: the scan adjoint produces, chunk by chunk, the cotangents `(x̄, B̄, C̄)` of that chunk's u rows (including the
D-skip term), handed to a consumer that runs the conv adjoint on the same rows and halo (u recomputed, THM-A3 fused
mode) and adds: the row cotangents to `xBC̄[s:e]`, the K − 1 halo cotangents to the earlier rows / X0 (THM-A3 Thm 2's
cotangent split), the weight and bias cotangents to accumulators. By linearity this is the composition of the two
adjoints. Rows past T in a uniformly padded last chunk are zeros (as for stored inputs). ∎
Reductions over tokens (w̄, c̄b, A_log, dt_bias, D) are summed per chunk, so they equal the unfused ones to rounding only.

## 3. Cost and guard (production: H = 64, P = 64, G = 8, N = 128, Dc = 6144, K = 4, C = 128; per sequence)

| T | unfused retained (u bf16 + states) | fused retained (states) | reduction | conv recompute / scan MACs |
|---|---|---|---|---|
| 1024 | 28 MiB | 16 MiB | 42.9 % | 1.39 % |
| 2048 | 56 MiB | 32 MiB | 42.9 % | 1.39 % |
| 4096 | 112 MiB | 64 MiB | 42.9 % | 1.39 % |
| 8192 | 224 MiB | 128 MiB | 42.9 % | 1.39 % |
| 16384 | 448 MiB | 256 MiB | 42.9 % | 1.39 % |
| 32768 | 896 MiB | 512 MiB | 42.9 % | 1.39 % |

Columns: naive unfused layout, xBC excluded. Counting xBC (kept in both layouts) the cut is 30.0 % at every T. Against
the upstream memory-efficient path it is 0.
The conv runs 5 times per row in forward + backward (K1, K3 in the forward; K4, K6 and the consumer's recompute in the
backward; 6 with `retain_states=False`). Against a naive layout that stores u, that is at most 4K extra MACs per xBC
element (5K without retained states). Against an unfused baseline whose conv backward already recomputes the
pre-activation, it is exactly 2K·D_c per token (ALG-W3 A9.3; SYS-W3 A9.6: 4.02 vs 2.02 conv evaluations per element,
+1.36 % of the block's multiply-adds), so the 1.39 % column is an upper bound. Fusion also removes the `T × Dc` write of u and turns its reads into reads of xBC.
**Guard** (`plan`): this is a memory-capacity guard, not a speed guard. Fuse iff the naive layout's materialised u
(batch·T·Dc·2 B per layer) exceeds the activation budget, default 1 GiB (SYS-W3 A9.8): at batch 8 the unfused reference
runs up to T = 8192 and fusion starts at T = 16384. At N = 1024 the reference runs whenever batch·Dc·2 KiB ≤ 1 GiB
(batch ≤ 60 at the widest production Dc = 8704), so there is zero MAC regression there. The earlier 128 MiB budget fused
at N = 1024 for batch 8 at H·P = 6656, G = 8 (hunt-w3 A9-6).
**Halo cotangents on a parallel grid.** The consumer adds chunk q's K − 1 halo cotangent rows to rows owned by programs
q − 1 (and q − 2, q − 3 when chunks are shorter than K − 1). On hardware they go to a `(Q, K−1, Dc)` binary32 side buffer
that a deterministic epilogue adds in tap order. That avoids a write race and makes x̄BC bitwise reproducible (and,
in tap order, bitwise equal to the unfused adjoint; ALG-W3 A9.4). The numpy reference serialises this step.

## 4. Floating point

In the (1,8,7)/binary32 engines the fused block keeps u in binary32 until the scan's GEMM operand cast; the realistic
unfused layout stores u in (1,8,7) between kernels. Measured (T = 256): fused error ≤ 1.05 × the unfused error and
`< 2^{−7}` for both bf16x1 and bf16x2 (asserted). The A8 bf16x2 engine treats x, B, C as representable inputs; conv outputs
are not, so they are rounded once at the operand cast — the same u8-level term in both layouts (THM-H1 §0 measured
≈ 2e−3 for the composed block). The precision subagent's analysis (`notes/coord1/PREC-W3.md`, Part A9) shows that the
scan part is bit-identical in both layouts with bf16x1 and the shipped bf16x2. Fusion pays off in accuracy only on the
elementwise paths (skip, D̄, ā, ū storage), and fully only with an engine that also splits the input-input GEMM operands
(their "bf16x2f", 3 GEMMs per product: every output ≤ 1e−5 with fusion). That engine is not shipped here.

## 5. Verification map

| claim | test |
|---|---|
| exactness, all cotangents | `test_fused_block_matches_oracle_and_complex_step` (5 shapes) |
| = unfused composition; no u kept; retain_states=False | `test_fused_equals_unfused_composition_and_keeps_no_u` |
| composes with segment-aligned chunks (A11) | `test_segment_aligned_chunks_compose` |
| (1,8,7) behaviour | `test_low_mantissa_fused_not_worse_than_unfused` |
| retained bytes, guard | `test_retained_bytes_and_guard_table` |

## 6. Limitations

numpy emulation: "never materialised" means the provider's u lives only for one chunk program. The 1 GiB budget stands
in for a system's memory pressure. K1f/K4f must be re-gridded to (q, g), or every head of a group recomputes the B/C
conv, 8× redundant (SYS-W3 A9.10). There is no accelerator timing. The retained saving matters most for layers that keep
post-conv activations today (GDN/KDA in fla); the Mamba-2 upstream path already avoids it.
