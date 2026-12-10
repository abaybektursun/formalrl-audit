# HUNT-W3: adversarial audit of A11, A9 and D8

Agent `hunt-w3`, coordinator `math-swarm-1-semisep-divergences`, wave 3. I wrote all reference code myself from
`BRIEF_COMMON.md` §1 and `BRIEF_W3.md`; it is in `scratch/coord1/hunt-w3/ref.py`. That file holds a per-step binary64
scan recurrence, the masked conv, the conv→scan block and a dense bucket KL, and all of it works with complex inputs.
Scripts live in `/workspace/claude-work/scratch/coord1/hunt-w3/`, and each `x.py` saves its output as `x.out`.
Every script runs in under 15 s with `OMP_NUM_THREADS=1`. hypothesis 6.170.27 was used (z3 is installed but was not needed), and mpmath ran at 40 digits.

**Versions attacked** (read-only):
- `impl/a8_tiled_semisep_scan.py` 04:10:40
- `impl/a11_segment_aware_scan.py` 04:10:38
- `impl/a9_fused_mamba_block.py` 04:10:35
- `impl/d8_topk_distill_head.py`: five versions. 04:15 is the original. 04:23–04:25 introduced the centred form. 04:28/**04:30:15 is the final version**, written after my interim message.
  - Each D8 row gives the failure history and the state on 04:30.
  - The D8 verify suite passes on 04:30 (23 tests).

**Regression watch:** I re-ran `verify/test_thm_a8_tiled_semisep_scan.py` after each impl change. The last run gave 16/16, and A8+A9+A11+D8 together gave 66 passed (D8 suite 23 tests on 04:30).

Labels: **PROVED**, **VERIFIED NUMERICALLY** (script, seed, precision), **CONJECTURED**.

## 0. Verdict table

| claim | verdict | evidence (script, seed) |
|---|---|---|
| A11-1 segment-aligned scan = per-row scan, forward + 7 cotangents (+h0 on the first segment, final-state cotangent via A8 `bounds`) | **SURVIVED** | `a11_impl_attack.py` (8 layouts: len 0/1/C−1/C/C+1/2C+1, resets at chunk edges, dt clipped on both sides; fwd ≤ 1.1e−15, bwd ≤ 1.6e−14); `a11_hypothesis.py` (80 examples, C ∈ {1,2,3,5,8}) |
| A11-2 packed == per-row **bitwise** (bf16x1, bf16x2) | **SURVIVED** when the per-row run uses the same chunk rule and inputs are finite; **NEEDS-REPAIR (wording)** otherwise | `a11_impl_attack.py` (seed 7), `a11_hypothesis.py` (60 examples); against the default zero-padded A8 per-row run the dt cotangent differs in 2–7 words per layout |
| A11 / A8 header: "default A8 schedule unchanged bit for bit" | **REFUTED for h0 = None** (true when h0 is given) | `a8_h0none_bits.py` (seed 12): bf16x2 y 5, x̄ 14, dt̄ 8, B̄ 10, C̄ 4 words differ |
| A11 Thm (ii): carry-in of a segment-opening chunk "is the zero state"; segments independent | **REFUTED as implemented** | `a11_nan_states.py` §1 (seed 99), `a11_select_repair.py` (seed 3) |
| A11 cost: Σlen² intra-chunk; guard keeps dense batches unchanged | **SURVIVED** (MMA-granular count; dense → absolute) | `a11_impl_attack.py`, `a11_nan_states.py` §2 |
| A11 workspace / program cost of the segment schedule | **NEEDS-REPAIR**: 3.5×–8× more retained boundary states, none of which is ever read, and no guard sees them | `a11_nan_states.py` §2 |
| A11 empty pack | **NEEDS-REPAIR (minor)**: IndexError in `A8._prep`, while `plan()` says 'absolute' | `a11_nan_states.py` §3 |
| A11 spec variant: grouping short segments into one program (BRIEF §1, SYS refinement) | **REFUTED for bitwise** unless prefix sums restart per segment and tiles align to segment starts; the cost claim C²→Σlen² overstates by the tile granularity; "mean < C/4" is not a valid guard | `a11_spec_bitwise.py`, `a11_spec_cost.py` (seed 7) |
| A9-1 fused block = conv→scan, forward + all 9 cotangents (xBC, X0, w, cb, dt, A_log, dt_bias, D, h0) | **SURVIVED** | `a9_impl_attack.py` (seed 909, 160 cases: K = 1..5, chunk 1/2/3/5/16 and A11 bounds, halos across chunk AND segment boundaries, X0 ids sentinel / continuing / mixed, h0, hfin_bar; fwd ≤ 3.5e−16, cotangents ≤ 3.8e−15) |
| A9-2 NaN/Inf in masked halo rows, X0 with sentinel ids | **SURVIVED for the conv** (select masks; X0̄ exactly 0). The whole block **does not isolate segments** (inherits A11-3) | `a9_impl_attack.py`, `a9_nan_isolate.py` |
| A9-3 forward bitwise = unfused composition | **SURVIVED** (also bf16x1/bf16x2 with binary32 inputs, chunks 128/16/2/1: 0 differing words) | `a9_impl_attack.py` |
| A9-4 retained bytes > 30 % | **SURVIVED at the stated shape** (42.9 %) and for N ≤ 128 under the impl's definition (min 34.2 %); **NEEDS-REPAIR (scope)**: N = 256 gives 21–29 %, and counting xBC gives 25.5–26.5 % at G = 1, N = 128 | `a9_bytes_guard.py` (a) |
| A9-5 conv recompute cost | **SURVIVED** (conservative). Instrumented: 5 conv evaluations per row (6 with `retain_states=False`). The theorem lists only 4 sites and omits the consumer's v recompute | `a9_bytes_guard.py` (c) |
| A9-6 zero MAC regression at N = 1024 under the guard | **NEEDS-REPAIR**: the guard fuses at T = 1024, batch 8 for H·P = 6656, G = 8 (+1.23 % MACs), and at batch 16 for 9 of 12 production configs | `a9_bytes_guard.py` (b) |
| A9-7 fused (u binary32) no less accurate than unfused (u (1,8,7)) | **SURVIVED as stated**; the gain is only ~5 % | `a9_spec_accuracy.py` (seed 31) |
| A9-8 SRAM ≤ 192 KiB per fused program | **UNVERIFIED**: there is no plan in the impl or the theorem, and SYS-W3.md was not present when I wrote this; a residency estimate exceeds the budget (CONJECTURED) | §2.4 |
| A9-9 halo cotangent "added to the previous chunk" | **NEEDS-REPAIR (port hazard)**: a cross-program write race on a parallel grid | §2.5 |
| D8-1 loss = bucket KL, gradient p − q̂, generic inputs (ragged M, K = 1, K = M−1, ties at K-th teacher logit) | **SURVIVED** | `d8_attack.py` (G) (fp64 rel ≤ 2.5e−15, grad ≤ 2.5e−16) |
| D8-2 ε = 0 (log Z_tail = −inf), K < M | **REFUTED 04:15–04:24** (loss 0.0495 vs 0.3287 exact; 04:23 gradient also wrong); **FIXED 04:25** | `d8_kills.py` K1; `d8_attack.out` / `_v2` / `_v3` (A) |
| D8-3 binary32-level relative error uniformly in ε | **REFUTED 04:15–04:25** below ε ≈ e^−88·P_T (ε = e^−95: inf loss, NaN gradient in 04:25); **FIXED 04:28**. Final: ≤ 2.9 u32 for ε = 0.37 … 4e−27 | `d8_attack_v4/_v5.out` (A), `d8_eps_sweep_v5.out` |
| D8-4 NaN-free with −inf (teacher logit −inf in y_I) | **REFUTED 04:15–04:25** (NaN loss; NaN gradient since 04:23); **FIXED 04:28** | `d8_kills.py` K3, `d8_kills_0430.out` |
| D8-5 softcap saturation | **REFUTED 04:23–04:25**: loss inf and gradients NaN in binary32 at τ = 30 for a strongly disagreeing student (centred-form regression). 04:15 failed only at τ ≥ 38.1. **FIXED 04:28** (τ = 30, 40, 50 finite and exact) | `d8_kills.py` K2, `d8_attack_v5.out` (C) |
| D8-6 student tail mass uniformly | **REFUTED for `tau=None`, 04:15–04:25**: tail 110 nats down gave inf (04:15), then loss 0 (04:25) instead of 10.40, with tail gradients 0. **FIXED 04:28** (tail has its own running max) | `d8_attack_v5.out` (D) |
| D8-7 duplicate / out-of-range / partial −1 indices | **SURVIVED** (ValueError) | `d8_attack.py` (E), `d8_inactive_klimit.out` |
| D8-8 inactive rows | **REFUTED 04:15–04:25** (weight-0 row with NaN h → NaN loss/gW/gb; −1 rows rejected); **FIXED 04:28**: whole −1 rows or weight 0 are skipped, and NaN h / y_I / log Z in them do not leak (gh row = 0) | `d8_kills_0430.out` K5, `d8_inactive_klimit.out`, `d8_fuzz.py` |
| D8-9 zero MAC regression vs the D7 CE head | **REFUTED 04:15–04:25** (×1.333 at every N: always recomputed); **FIXED 04:28** (D7's staging rule: ×1.000). THM-D8 §7 ("no staging option") is now stale | `d8_kills.py` K4 |
| D8-10 SRAM ≤ 192 KiB | **SURVIVED as accounted** for K ≤ 633 (`row_tile` raises above that, so K = M−1 fails for M > 634). The row tile halves at K ≥ 64, so W is streamed twice as often as in D7 (CONJECTURED bandwidth cost) | `d8_inactive_klimit.out`, `d8_attack_v5.out` (F, G) |
| D8-11 wire scalars 2K + 2 | **SURVIVED** (count) | — |
| D8-12 guard edge cases | **SURVIVED (04:28+)**: the stage/recompute decision is D7's rule (BT·M·4 ≤ STAGE_BUDGET); there is no separate `plan()`. **Randomised check of the final version**: 120 cases mixing ε = 0 rows, −inf teacher logits, inactive NaN rows, zero weights, stage on/off, τ ∈ {None, 10, 30}, ragged M and K up to M → loss / gh / gW / gb ≤ 4.5e−15 relative, 0 failures | `d8_fuzz.py` (seed 2026), `d8_fuzz_0430.out` |

---

## 1. A11: segment-aware chunk scan

### 1.1 Exactness: SURVIVED (VERIFIED NUMERICALLY)

**Seeded layouts** (`a11_impl_attack.py`, C = 16, binary64, seed 11):
- Layouts: `len1×9`, `[C−1, C, C+1]`, `[C+1]×3`, `[2C+1, 1, 2C]`, zero-length rows inside and leading, resets at absolute chunk edges, and 12 random lengths.
- Both schedules agree with my per-step oracle: forward ≤ 1.1e−15, and ⟨g, V⟩ against complex step ≤ 1.6e−14 for x, dt, A_log, B, C, dt_bias and D.

**Hypothesis run** (`a11_hypothesis.py`, 80 examples):
- C ∈ {1, 2, 3, 5, 8}, zero-length rows allowed.
- With a random `h0` it calls `ssd_forward(bounds=segment_bounds)` and adds a final-state cotangent.
- Exact to 1e−11 / 1e−10 in every example, and 'absolute' == 'segment' in fp64.
- `h0` is applied to the first segment only, as it should be.
- Note: `A11.scan_forward` itself takes no `h0` and returns no per-row final states, so A11 cannot be used for chunked prefill or cache continuation. That is a limitation, not an error.

### 1.2 Bitwise: SURVIVED with the theorem's own qualifier; wording repairs

- **Same chunk rule.** Packed `schedule="segment"` equals a per-row run with the same chunk rule bit for bit: y, x̄, dt̄, B̄, C̄, in bf16x1, bf16x2 and fp64. This held for 8 layouts plus 60 hypothesis examples (`a11_hypothesis.py`, `a11_impl_attack.py`).
- **Default per-row run.** The impl docstring says "the per-row result BIT FOR BIT" without the qualifier, but the default per-row run (`A8.ssd_forward` with uniform zero-padded chunks) differs. Under bf16x1/bf16x2 the dt cotangent differs in 2–7 words per layout (`a11_impl_attack.out`, "padded-ref").
  - Cause: the rectangle term `ab += np.sum(..., -1)` sums a ragged last tile (width < BN_BWD = 16) with numpy's 8-way unrolled reduction. Its order depends on the tile width, so 15 values and 15 values plus a zero round differently.
  - On hardware with fixed BN tiles this disappears.
  - Repair: write "per-row run with the same chunk rule" in the docstring as well, or pad tiles to BN in the reference.
- **"Default schedule unchanged bit for bit"** (THM-A11 and THM-A9 headers) holds only when `h0` is given. All A8 test shapes pass `h0`.
  - With `h0 = None`, the new `a_0 := 0` convention changes bits (`a8_h0none_bits.py`, seed 12, T = 300). bf16x1: dt̄ 8 words differ. bf16x2: y 5/9600, x̄ 14, dt̄ 8, B̄ 10, C̄ 4, dt_bias 1.
  - Exactness is unaffected, and §2 of THM-A11 itself explains the dt change. Only the header sentence is wrong.

### 1.3 Segment isolation: REFUTED as implemented (VERIFIED NUMERICALLY); 2-line repair

THM-A11 (ii) says the carry-in of a segment-opening chunk "is ... the zero state". In the code it is the **previous segment's final state times d = 0**:
- K3: `d * mm(C, Hb[q])`
- K2: `Hcur = delta * Hcur + local`
- The analogous terms in K5 and K6.

So 0·NaN = NaN carries any non-finite value forward into every later segment of the pack. Per-row runs of those segments are finite (`a11_nan_states.py` §1, seed 99, bf16x1):

| poison in segment 0 | segment schedule: non-finite entries in segment 1 | absolute schedule |
|---|---|---|
| one x = NaN (C = 16, lens [20, 30]) | y 30/720, dt̄ 29, C̄ 240 | same |
| one x = Inf | same | same |
| finite B = x = 3e38 in 3 rows (binary32 state overflow) | y 720/720 | y 192/720 |

**Repair check** (`a11_select_repair.py`):
- Replace the multiplicative reset by a select: `Hb[q] = 0` if the chunk opens a segment, and `where(delta != 0, delta*H, 0)`.
- With that, the **segment schedule isolates segments completely**: 0/144 non-finite in segment 2.
- The absolute schedule still leaks, because inside a straddling chunk the masked GEMM entries compute 0 × NaN, and no select can fix that.
- This is a real robustness advantage of A11 over A8 once the select is used, and is worth stating in the theorem. K5 and K6 need the same select for NaN cotangents.

### 1.4 Retained-state and traffic cost of the segment schedule: NEEDS-REPAIR

**What is stored.** `ssd_forward` retains `Hb[q]` for every chunk, and K3 and K6 load it again. For a chunk that opens a segment, `Hb[q]` is multiplied by d ≡ 0 and is never needed.

**How much** (`a11_nan_states.py` §2, H = 64, N = 128, P = 64, 2 MiB per chunk state, one sequence pack):

| lengths (T = 32768) | plan | chunks abs → seg | retained Hb abs → chosen | states ever read |
|---|---|---|---|---|
| RL-like 8–64 (theorem's case) | segment (MAC ratio 0.70) | 256 → 887 | 512 → 1774 MiB (×3.46) | 0 MiB |
| all len 16 | segment (0.51) | 256 → 2048 | 512 → 4096 MiB (×8) | 0 MiB |
| all len 65 | segment (0.87) | 256 → 505 | 512 → 1010 MiB (×1.97) | 0 MiB |

- **No guard sees this.** `plan()` counts MACs only. `A8.plan`'s `retain_states` budget uses ceil(T/C): it says "retain" for batch 8 at exactly 4 GiB, while the segment schedule needs ≈ 13.9 GiB.
- **Traffic.** Per RL pack, the extra states cost ≈ 1.2 GiB more writes (K2) and ≈ 2.5 GiB more reads (K3 + K6), against ~0.4 GiB of x/B/C activations. In a bandwidth-bound regime that can cancel the 1.41× MAC saving (CONJECTURED; there is no timing).
- **Repair.** The host knows from `cu` which chunks open a segment. Store and load Hb only for continuation chunks. Retained states then become Σ_s(⌈len_s/C⌉ − 1) ≤ ⌈T/C⌉: 0 MiB for RL-like packs, so A11 would then also be the better schedule for workspace.

### 1.5 Degenerate packs (minor)

`scan_forward` with all-empty rows (`cu = [0, 0, 0]`) raises `IndexError: list index out of range` inside `A8._prep`. `plan([0, 0])` returns 'absolute', whereas `i2.plan` returns 'empty'. Repair: validate `T > 0` with a clear error, or return empty outputs.

### 1.6 Spec-level attacks (grouped short segments; relevant to the SYS refinement, not to the shipped impl)

**Bitwise** (`a11_spec_bitwise.py`, seed 20261203): several segments in one program, emulated with A8 on one chunk.
- Lengths [5, 3, 8] in a C = 16 chunk: y identical (one 32-wide tile, zeros interleaved).
- [37, 50, 41] in C = 128: y differs in 691/4096 words, and gradients in 1103 words.
- Bitwise equality for grouped programs needs both of these:
  - the prefix sum restarted at every segment start (a segmented scan; otherwise `hi` keeps earlier segments' terms), and
  - column tiles (BN_FWD = 32, BN_BWD = 16) aligned to segment starts.

`a11_dbg2.py` separates the a_0 effect (now fixed by the `a_0 := 0` convention) from the prefix-sum effect: after patching a_0, the [1, 7, 1, 7] grouping still differs in 7 gradient words.

**Cost** (`a11_spec_cost.py`, T = 32768, C = 128). Score entries are given relative to A8 with upper-triangle sub-tiles skipped:

| layout | mean | ideal Σlen² | grouped (16,16) tiles | (32,32) | (64,32) | programs |
|---|---|---|---|---|---|---|
| all len 1 | 1 | 0.014 | 0.222 | 0.444 | 0.889 | ×1.00 |
| all len 33 | 33 | 0.458 | 0.574 | 1.005 | 1.436 | ×1.29 |
| all len 65 | 65 | 0.903 | 0.820 | 1.312 | 2.188 | ×1.97 |
| 50 % tokens in len 129, rest len 1 | 1.9 | 0.837 | 0.591 | 0.783 | 1.150 | ×1.28 |
| geometric, mean 24 | 24.4 | 0.641 | 0.607 | 0.931 | 1.333 | ×1.21 |

- For segments shorter than the tile width, a grouped program visits C/BM diagonal tiles, i.e. C·BN entries, not Σlen². The saving is capped at C/BN.
- "Mean < C/4" does not predict a saving. The mixed layout has mean 1.9 and still regresses with (64,32) tiles.
- The shipped impl does not group. Its `cost()` already charges 16-row granularity per chunk, so this applies only to the grouping refinement.

---

## 2. A9: fused conv + chunk scan

### 2.1 Exactness: SURVIVED (VERIFIED NUMERICALLY)

`a9_impl_attack.py` (seed 909) compares against my oracle `ref.mamba_ref`, a select-masked conv followed by the per-step scan. It covered 160 random cases:
- K ∈ {1..5} and T ∈ [1, 22].
- Chunks: uniform 1, 2, 3, 5, 16, or A11 segment bounds with C = 3. This covers chunks of 1 row with a 3-row halo spanning three earlier chunks and X0.
- Segments: random, all singletons, one segment, or resets at positions 1/2/4/5.
- seg0: sentinel −1, continuing (= seg[0]), or mixed `[−1, …, seg[0]]`.
- With and without h0, always with a final-state cotangent.

Results:
- Forward and final state ≤ 3.5e−16.
- All 9 cotangents (xBC, X0, w, cb, dt, A_log, dt_bias, D, h0) against complex step ≤ 3.8e−15.
- 0 failures.
- The uniformly padded last chunk (provider zero-padding added in A8 at 04:10) is exercised by T = 300 / chunk 128.

### 2.2 NaN/Inf: halo masks SURVIVED; block-level isolation inherits A11-3

- X0 = NaN or Inf with sentinel ids: segment-2 y, x̄BC, dt̄ and w̄ stay finite, and X0̄ is exactly 0 (`a9_impl_attack.out`).
- A NaN in a previous segment's rows makes the next segment non-finite. This happens whether the row lies inside its halo or not (row 0): the conv output u of segment 2 stays finite (`a9_nan_isolate.py`).
- So the leak is the scan's multiplicative reset (§1.3), not the halo. The §1.3 repair fixes it here as well when A11 bounds are used.

### 2.3 Claims audit (`a9_bytes_guard.py`, `a9_spec_accuracy.py`)

**Retained bytes.** The impl's definition is reduction = u/(u + states), with xBC excluded. The production grid H·P ∈ {2048, 2880, 4096, 6656}, P ∈ {64, 128}, N ∈ {64, 128, 256}, G ∈ {1, 8} gives:
- 42.9 % at the stated shape.
- At least 34.2 % for every config with N ≤ 128.
- 8 configs at or below 30 %, all with N = 256: 21.2 % at H·P = 6656, G = 1, up to 28.8 % at H·P = 6656, G = 8.
- If the block input xBC is counted (it is kept in both layouts), G = 1, N = 128 gives 25.5–26.5 %.
- Repair: state the scope (N ≤ 128, xBC excluded), or use `retain_states=False` (100 %).

**Recompute count.** Instrumenting `conv_fwd` shows 2 conv evaluations per row in the forward (K1, K3) and 5 in forward + backward (K4, K6, and the consumer's v recompute), 6 with `retain_states=False`.
- Against an unfused baseline that stores v, the extra is 4K/5K MACs, which is what the theorem says.
- Against A3's fused conv backward (v recomputed) it is 3K/4K.
- Either way the claim is conservative. The sentence "recomputed in K1, K3, K4, K6" omits the fifth site.

**Guard at T = 1024** (it fuses iff batch·T·Dc·2 B > 128 MiB):
- Batch 8: H·P = 6656 with G = 8 (Dc = 8704 > 8192) fuses: +1.23 % MACs at N = 1024. N = 256 also fuses (+0.86 %).
- Batch 16: 9 of 12 configs fuse. Batch 32: all 12.
- "Zero MAC regression at N = 1024" therefore holds only for batch·Dc ≤ 65536.
- Repair: add a `T > 1024` (or explicit memory-pressure) condition, or state the condition.

**Accuracy.** T = 384, H = 8, P = 64, G = 1, N = 64, rel-L2 against binary64 on the exact u:

| engine | fused (u binary32) | unfused (u (1,8,7)) |
|---|---|---|
| bf16x1 | 2.41e−3 | 2.51e−3 |
| bf16x2 | 1.99e−3 | 2.11e−3 |

The exact scan on the (1,8,7) u alone gives 2.11e−3. The theorem's "≤ 1.05× unfused" survives. Any stronger accuracy claim would be vacuous, because the GEMM operand cast rounds u to (1,8,7) in both layouts.

### 2.4 SRAM per fused program: UNVERIFIED (CONJECTURED estimate)

`a9_fused_mamba_block.py` has no SRAM plan, `A8.sram_plan` is unchanged, and THM-A9 defers to `SYS-W3.md`, which did not exist when I wrote this.

A8's K6 already uses 186 KiB (C = 128, N = 128, P = 64, Hg = 8). A fused K6 must also hold:
- the raw xBC_C rows with halo: (C+3)·N·2 = 32.8 KiB, needed both to recompute C and for v_C in the conv adjoint;
- the per-head raw xBC_x rows: (C+3)·P·2 = 16.4 KiB;
- the B-tile halo and the conv weights: ~5–10 KiB.

That is ≈ 240 KiB > 192 KiB. It fits only if the raw rows are re-streamed from HBM, or if u is computed in place. A causal conv can be done in place by processing rows in descending order. Keeping u in binary32 in SRAM (as the theorem's §4 describes) doubles those buffers. A plan is needed before "SRAM ≤ 192 KiB" can be claimed.

### 2.5 Halo-cotangent exchange: NEEDS-REPAIR (port hazard)

The consumer of chunk q runs `gxe[s : s+K−1] += Wb`. Those rows belong to program q−1, and to q−2 and q−3 when chunks are shorter than K−1, as happens with A11 bounds. On a parallel (q, g) grid this is a cross-program write race. Atomics would make binary32 x̄BC order-dependent, losing bitwise reproducibility.

Repair: write the halo cotangents to a side buffer of shape (Q, K−1, Dc), then run a deterministic epilogue that adds them to their target rows in reverse chunk order. That costs 3·Dc·Q extra bytes. The numpy reference serialises this, so its tests cannot see the issue.

---

## 3. D8: top-K distillation head

All bf16 rows in `d8_attack.py` and `d8_kills.py` drive the impl with non-representable W. Their loss errors (~1e−4–7e−3) are therefore the (1,8,7) logit cast, and only finiteness is meaningful there. `d8_eps_sweep.py` uses representable W (an exact logit GEMM) against mpmath.

### 3.1 Generic correctness: SURVIVED

`d8_attack.py` (G), fp64:
- M = 1000, K = 1
- M = 300, K = 299
- M = 2049, K = 7, with a tie between the K-th and (K+1)-th teacher logit
- M = 3157 (ragged in every tile)

Loss rel ≤ 2.5e−15 and gradient error ≤ 2.5e−16 against my dense oracle.

### 3.2 Kill history and final state; repro `d8_kills.py`

I sent an interim message to the coordinator with K1–K5. The outputs per version are `d8_kills.out` (04:24), the K1 row of `d8_kills.out` re-run on 04:25, `d8_kills_0428.out` and `d8_kills_0430.out`. **On 04:30 every kill below passes.**

- **K1. ε = 0 (log Z_tail = −inf, K < M).**
  - Failure: loss wrong by P_T (0.0495 vs 0.3287 in `d8_attack.out` (A); 0.236 vs 0.756 in K1), because `where(Q_T > 0, Q_T φ(r_T), 0)` drops the limit P_T. 04:23 also had a wrong gradient (error 0.176).
  - Fixed in 04:25: the tail term now uses its limit p_T.
- **K2. τ = 30, binary32, strongly disagreeing student.**
  - Setup: z = −29.9 on the teacher's top-1, +29.9 on its 2nd token, teacher tail −25. At M = 262144 a saturated student behaves the same.
  - Failure: loss inf and gradients NaN, exact 59.96.
  - Cause: the centred differences spanned more than 88.72, so `expm1` overflowed. This was a regression introduced by the centred form in 04:23. 04:15 overflowed only at τ > (88.72 − ln M)/2 = 38.1, via p_i·expm1(log q_i − log p_i).
  - Fixed in 04:28: exact at τ = 30, 40 and 50.
- **K3. −inf teacher logit in y_I.**
  - Failure: NaN loss, and from 04:23 a NaN gradient.
  - Fixed in 04:28: loss 6.76373 = exact, gradient S_Q·p − q̂.
- **ε below binary32 range.**
  - Failure: ε = e^−95 (subnormal Q_T) gave an inf loss in 04:15–04:25, and a NaN gradient in 04:25.
  - Fixed in 04:28.
- **Student tail underflow, `tau=None`.**
  - Failure: inf loss (04:15), then loss 0 (04:25) instead of 10.404, with tail gradients 0.
  - Fixed in 04:28: the tail has its own running max.
- **K4. MACs.**
  - Failure: always recomputed, ×1.333 against D7's staged count.
  - Fixed in 04:28: staged by D7's rule, ×1.000 at N = 1024 and N = 32768.
- **K5. Inactive rows.**
  - Failure: no compaction; weight-0 NaN rows poisoned loss, gW and gb; −1 sentinels were rejected.
  - Fixed in 04:28: whole −1 rows and weight-0 rows are skipped. NaN h, y_I and log Z in them do not leak, and their gh row is 0. Partial −1 rows raise.
- **Still open (minor).**
  - **K limit.** `row_tile` accepts K ≤ 633 only, so K = M − 1 is impossible for M > 634.
  - **W traffic (CONJECTURED, not timed).** The row tile drops 64 → 32 at K ≥ 64, so W is streamed twice per pass compared with D7. Whether that costs time depends on whether L2 absorbs it.
  - **Stale theorem.** THM-D8 (04:16) predates the 04:23–04:30 changes:
    - §1/§2 describe the old log-ratio form and gradient p − q̂ (now S_Q·p − q̂, the centred form, and the tail's own running max).
    - §0/§5 claim zero MAC regression, which only became true with staging.
    - §7 still says "no staging option".
    - Inactive rows and −inf handling are not described.
  - **Unchecked.** I did not re-audit the new SRAM accounting for the staging path. Staging is HBM workspace, BT·M·4 B, not SRAM.

### 3.3 Precision where the claim is meant to hold: SURVIVED (all versions; final numbers)

`d8_eps_sweep.py` (seed 4) ran against mpmath on the same binary32 logits and oracle scalars, with M = 4000, K = 32, τ = 30 and prec = 'bf16' with representable W.
- **Far student** (KL 13–26): relative error ≤ 3.8 u32 for ε from 0.37 down to 3.8e−27.
- **Near student:**
  - At KL = 2e−7, the error is 72.5 u32 (04:28), 263 u32 (04:24/04:25) and 470 u32 (04:15), so the final version gains 6.5×.
  - At KL ≈ 0.06, the error is 1–67 u32.
- The error scales like u32·|log P|/|t| as KL → 0. That is a conditioning effect, not a claim violation (the theorem does not claim uniformity in KL).

---

## 4. Repro index (all in `/workspace/claude-work/scratch/coord1/hunt-w3/`)

| script | purpose | output |
|---|---|---|
| `ref.py` | my binary64 references (scan, conv, block, bucket KL + gradient) | — |
| `a11_impl_attack.py` | A11 exactness (oracle + complex step), bitwise vs per-row (padded and same-rule) | `a11_impl_attack.out` |
| `a11_hypothesis.py` | hypothesis: exactness incl. h0 / hfin_bar, bitwise, C ∈ {1..8} | `a11_hypothesis.out` |
| `a11_nan_states.py` | cross-segment NaN leak, retained-state bytes, empty pack | `a11_nan_states.out` |
| `a11_select_repair.py` | select-reset repair: segment schedule isolates, absolute does not | `a11_select_repair.out` |
| `a11_spec_bitwise.py`, `a11_dbg2.py` | grouped-program bitwise; a_0 vs prefix-sum cause isolation | `.out` |
| `a11_spec_cost.py` | tile-granular cost of grouped programs vs Σlen² | `a11_spec_cost.out` |
| `a8_h0none_bits.py` | "default schedule unchanged bit for bit" at h0 = None | `a8_h0none_bits.out` |
| `a9_impl_attack.py` | A9 160-case exactness, NaN masks, bitwise vs unfused | `a9_impl_attack.out` |
| `a9_nan_isolate.py` | leak path: conv clean, scan carry leaks | `a9_nan_isolate.out` |
| `a9_bytes_guard.py` | >30 % grid, N = 1024 guard grid, conv-evaluation count | `a9_bytes_guard.out` |
| `a9_spec_accuracy.py` | fused vs unfused precision | `a9_spec_accuracy.out` |
| `d8_kills.py` | minimal D8 repros K1–K5 | `d8_kills.out` (04:24), `d8_kills_0428.out`, `d8_kills_0430.out` |
| `d8_attack.py` | D8 suite (A–G); per-version outputs | `d8_attack.out` (04:15), `d8_attack_v2.out` (04:23), `d8_attack_v3.out` (04:24), `d8_attack_v4.out` (04:25), `d8_attack_v5.out` (04:28) |
| `d8_eps_sweep.py` | mpmath precision sweep in ε, near/far student, row_tile limits, K = 0 | `d8_eps_sweep.out`, `_v2.out`, `_v5.out` |
| `d8_fuzz.py` | 120 random cases of the final D8 vs dense oracle + chain rule | `d8_fuzz.out`, `d8_fuzz_0430.out` |
| (inline) | inactive-row NaN isolation, partial −1 rows, K limit 633 | `d8_inactive_klimit.out` |
