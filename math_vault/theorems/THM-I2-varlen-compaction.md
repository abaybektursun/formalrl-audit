# THM-I2 — Zero-padding variable-length compaction and segmented-operator equivalence

Problem I2 (priority 0). Coordinator `math-swarm-1-semisep-divergences`.
Implementation: `impl/i2_varlen_compaction.py` (159 lines; uses `impl/i1_wide_asymmetric_softmax.py`,
`impl/a3_short_conv.py`, `impl/a8_tiled_semisep_scan.py`). Verification: `verify/test_thm_i2_varlen_compaction.py`
(37 tests, 1 s; per-row binary64 oracles written independently in the test files). Data: `benchmarks/i2_varlen/thm_i2_cost.json`.

## 0. Status

| claim | status |
|---|---|
| Packed (CSR) evaluation with per-segment reset = per-row evaluation of the unpadded rows, forward and backward, for causal/band/sink/GQA attention, the K = 4 short conv and the chunked 1-semiseparable scan | proved (§2); verified on 4 adversarial length sets (zeros, ones, tile and chunk edges, many tiny, one long), `< 1e−11` forward and vs complex-step |
| Packed conv is bitwise the per-row conv in binary32 | verified |
| Packed attention is BITWISE the per-row attention in the (1,8,7)/binary32 engine, forward and dQ/dK/dV (batch-composition invariant) | verified on 3 length sets incl. 40 one-token documents (§3) |
| Padding cotangents must be zero in a padded implementation | demonstrated (a nonzero padding cotangent changes valid-key gradients) |
| Savings 45–65 % | holds for uniform / SFT-lognormal lengths padded to a fixed Tmax; heavier tails save more (0.73–0.95), small dynamic batches less (0.20–0.40 at B ≤ 4, 0 at B = 1); for GEMM-dominated stacks the saving ≈ pad_ratio (§4) |
| Guard: pack iff padding saved ≥ max(5 % of B·Tmax, 128 tokens) → never regresses; dense batches never pack | calibrated by the systems subagent: 0 regressions in 290 304 Monte Carlo batches vs 720 (worst −0.75 %) for a plain 5 % rule; asserted edge cases |

## 1. Packing

Lengths `L_b` (`0 ≤ L_b ≤ Tmax`), `cu = [0, L_0, L_0+L_1, …]`, packed token `i ∈ [cu_b, cu_{b+1})` ↔ `(b, i − cu_b)`,
segment id `σ_i = b`. `pack` gathers valid rows in batch order; `unpack` scatters into zeros (padding positions receive
no cotangent). Empty rows contribute no tokens; consecutive ids may jump.

## 2. Theorem (segmented-operator equivalence)

Let `F` be causal and "resettable": its output at a token depends only on earlier tokens of the same sequence and on an
initial state that is zero at the sequence start. Running `F` on the packed sequence with a reset at every segment start
gives, for every token, exactly the output of `F` on that row alone; the cotangent map is the transpose, so packed
gradients equal the per-row gradients scattered into the packed layout. The three operators are resettable:
(i) attention: the mask `σ_j = σ_t` makes `A(t)` the row's own causal (band) set; the sink is per head and enters each
row once (THM-I1 §2); (ii) conv: taps `x_{t−k}` with `σ_{t−k} ≠ σ_t` are selected out, and the initial window carries a
sentinel id so the first segment's taps before position 0 are dropped (THM-A3 Thm 2; masks are selects, so garbage in
masked rows cannot leak — THM-A3 correction); (iii) scan: `γ_t = 0` where `σ_t ≠ σ_{t−1}` (THM-A8 §1), so the state is zero
at every segment start no matter where chunk boundaries fall (THM-A2 Thm 3). ∎
Right padding does not change valid outputs of causal operators, but in a padded implementation (i) a nonzero
cotangent on a padding position flows into valid tokens' key/value gradients, and (ii) even with zero padding
cotangents one non-finite padding entry makes every valid dK/dV non-finite (`0·NaN` in `dS^T Q`, `P^T dO`), so pads
must be zero-filled by select before the operator runs (symbolic subagent; `test_padding_cotangents_must_be_zero_in_the_padded_baseline`,
`test_padded_reference_needs_select_zero_filled_pads`). Packing removes both issues; with straddling tiles a NaN in Q, K,
V or dO of one document leaks into another's o / dq / dk / dv (Q → dk; K → dq; V → o, dq, dk; dO → dv, dk — symbolic and
systems subagents, reproduced on both kernels); with per-segment tiles it does not (tested for all four inputs).

## 3. Bitwise behaviour in the (1,8,7)/binary32 engines

* conv: the packed and per-row computations perform the same IEEE operations per token → bitwise (asserted).
* attention: the I1 kernel tiles every segment separately (query and key tiles start at the segment start and are
  clipped at its end), so a packed row runs the same tile shapes and operation sequence as when run alone: packed ==
  per-row **bitwise**, forward and dQ/dK/dV, verified on 3 length sets (asserted with `np.array_equal`). Earlier
  variants: absolute-position tiles differed by 9.8e−5 (10 % of the engine error — the kind of difference reported for
  Mamba varlen kernels), segment-anchored key tiles with straddling query tiles by 2.4e−8.
* scan: chunk boundaries move with the packing; algebraically exact, differences at the engine's level.
* General condition (symbolic subagent, `notes/coord1/ALG-I.md` task 3): per-token outputs are bitwise equal iff every
  per-token operation sequence is the same — attention: tiles anchored at segment starts (as here) or every segment start
  a multiple of all tile sizes; conv: always; scan: chunk boundaries at the same offsets from each segment start
  (follow-up A11); reductions over tokens (`dsink`, `w̄`, `c̄b`, `A_log/dt_bias/D` gradients) only with the per-row
  reduction order. Padding cotangents must be zeroed before a padded backward, not discarded after it.

## 4. Cost and guard (per layer forward MACs: attention `H_q = 32, D = 128` over computed tile entries with
`BM = BN = 128`, 4H² linear + K·H conv per token (H = 4096), chunk scan C = 128, N_state = 128; B = 16 rows)

| Tmax | dense: pad / saving / plan | uniform[1, Tmax] | lognormal (median Tmax/4, σ = 1) | one long + 15 short |
|---|---|---|---|---|
| 1024 | 0 / 0 / padded | 0.49 / 0.50 | 0.74 / 0.75 | 0.90 / 0.90 |
| 2048 | 0 / 0 / padded | 0.45 / 0.47 | 0.46 / 0.47 | 0.90 / 0.91 |
| 4096 | 0 / 0 / padded | 0.43 / 0.47 | 0.62 / 0.65 | 0.90 / 0.91 |
| 8192 | 0 / 0 / padded | 0.43 / 0.48 | 0.66 / 0.71 | 0.91 / 0.92 |
| 16384 | 0 / 0 / padded | 0.50 / 0.59 | 0.57 / 0.64 | 0.91 / 0.92 |
| 32768 | 0 / 0 / padded | 0.53 / 0.64 | 0.62 / 0.73 | 0.90 / 0.92 |

(each cell: pad_ratio / MAC saving; all non-dense rows plan `packed`). Attention entries are counted from the I1
kernel's per-segment schedule. In this mix (one attention + one conv + one scan per layer) attention work falls faster
than linear work (computed tile entries 2.1–15.5× fewer), so savings exceed the pad ratio at long Tmax. The systems
subagent's independent model (`notes/coord1/SYS-I2.md`, hybrid 1 attention : 3 SSD) finds GEMMs dominate up to
Tmax = 32768, so the saving is `pad_ratio − 0.001 … + 0.045` (pure attention: up to `+0.12`); the attention core alone
saves 0.56–0.67 for uniform lengths. The "45–65 %" figure therefore holds for uniform / SFT-lognormal lengths padded to a
fixed Tmax (0.48–0.56) and dynamic padding with B ≥ 16 (0.47–0.54); heavy-tailed chat/RL/geometric lengths give
0.73–0.95; dynamic padding with B ≤ 4 gives 0.20–0.40 and B = 1 gives 0. Packing recovers 0.96–1.00 of the padding
waste. All-to-all bytes of expert-parallel and Ulysses layouts shrink by exactly the pad ratio (ring/zigzag loses up to
0.05 to per-segment alignment). Copies: gather reads and writes `T_tot` rows, scatter reads `T_tot` and writes
`B·Tmax` rows including the zero fill: `(3 T_tot + B·Tmax)·H·2` bytes; per-segment slice copies run at 12–28 GB/s vs
3.9–10 GB/s for a fancy-index gather (measured by the systems subagent; the impl uses slice copies).
**Integration assumed by the guard**: the batch is packed once (token ids, at the collator / embedding) and stays packed through the stack (systems subagent's option A). Copying hidden states in and out around one packed block (option B) needs `r*` up to 0.083 (0.125 with 128-row tiles) at N = 1024; unpad/repad around every attention layer (option C, HF-style) needs 0.44–0.63 — do not use the guard there. The systems figures come from exact counts, an H100-class roofline with stated constants and gather/scatter timings on this CPU (387 ns per padded token, 7.2e−4 of one binary32 MLP layer); nothing was measured on a GPU.
**Guard**: pack iff the padding saved is at least `max(0.05·B·Tmax, 128)` tokens (`PAD_THRESHOLD`, `MIN_PAD_TOKENS`):
a plain 5 % rule loses up to 1.1 % at N = 1024/2048 with 128-row GEMM tiles (break-even `r* = 128/N`); with the token
floor 0 regressions in 290 304 Monte Carlo batches (plain rule: 720, worst −0.75 %). For N ≥ 4096 the break-even is
`r* ≤ 0.016` (≤ 0.043 if packed kernels were 10 % slower). A dense batch (pad_ratio 0, e.g. N = 1024 full rows) never
packs: zero overhead. Packing does **not** pay when it is redone around every attention layer only (HF-style
unpad/repad: break-even 0.02–0.63) or around a single block at N = 1024 (up to 0.125).

## 5. Verification map

| claim | test |
|---|---|
| packing, offsets, guard edges (exactly 5 %) | `test_pack_unpack_offsets_guard` |
| attention equivalence (3 settings × 4 length sets) | `test_packed_attention_equals_per_row` |
| conv equivalence + bitwise | `test_packed_conv_equals_per_row_and_is_bitwise` |
| scan equivalence (chunks straddling segments) | `test_packed_scan_equals_per_row` |
| padding cotangents | `test_padding_cotangents_must_be_zero_in_the_padded_baseline` |
| no cross-document NaN leak; padded-baseline hazard | `test_nonfinite_value_in_one_document_never_reaches_another` (Q, K, V, dO × fp64, bf16), `test_padded_reference_needs_select_zero_filled_pads` |
| bitwise packed attention; scan parity | `test_low_mantissa_packed_attention_is_bitwise_per_row` (3), `test_low_mantissa_packed_scan_close_to_per_row` |
| cost, guard | `test_cost_table_and_guard` |

## 6. Limitations

Cost is a model (counts); the guard constants come from the systems subagent's model and Monte Carlo study plus
measured copy bandwidth on this CPU, not from accelerator runs. Input contract (asserted after the
adversarial audit, explicit `ValueError`s): `plan()` returns `'empty'` for a batch without tokens (skip the layer); `L_b ≤ Tmax`;
`segment_offsets` must start at 0, be non-decreasing and end at the packed length. A non-finite value in one document
cannot reach another document: per-segment tiling means no attention tile spans two segments, and conv / scan masks are
selects (tested forward and backward). Inside the poisoned document it behaves as in standard kernels.

## 7. Prior art and known failure modes (literature scout, `notes/coord1/literature/LIT-I1-I2.md`)

* FlashAttention varlen launches per (sequence, query block): tiles never straddle sequences, the waste is rounding each
  sequence up to a tile — the I1 kernel now does the same (per-segment tiling).
  FlexAttention-style masking over one packed stream costs 15–20 % per masked tile (reported).
* Mamba-2 / causal-conv1d varlen bug class, each covered here: masking by multiplication (`0·Inf`) letting one
  sequence NaN another (mamba #1082 — selects here, THM-A3 correction); padding positions receiving gradient
  (causal-conv1d #140 — no padding in the packed path); out-of-bounds at lengths 63/65, 127/129 (#117 — those lengths
  are in the tests); 32-bit offsets silently wrapping once `T_tot·C ≥ 2^31` (524 288 tokens at C = 4096) (#114 — offsets
  here are int64); per-call host syncs in varlen helpers (#969 — `cu` is built once by the loader).
* Packed vs one-at-a-time outputs differing by ~2^−8 in bf16 (mamba #782) is reordering, not contamination; the
  per-segment attention tiling removes it for attention (bitwise, §3); the scan still moves chunk boundaries (vLLM
  splits chunks at sequence boundaries instead — follow-up A11).
* Krell et al. (arXiv:2107.02027): up to 50 % padding in common datasets (89 % on CoLA at length 128), 2× from packing
  in BERT pretraining. No published pad-ratio threshold for when unpadding pays (HF unpads whenever a mask is present).
