# coord1 wave 3 (math-swarm-1-semisep-divergences) — common spec for subagents: priority-0 problems I1 and I2

## 0. Hygiene (binding)
- Work ONLY under `/workspace/claude-work/scratch/coord1/<your-agent-name>/`; final report ONE file
  `/workspace/claude-work/notes/coord1/<REPORT-NAME>.md` (name in your brief; if a .md write is refused use .txt) and
  put the essentials in your final message.
- Do NOT touch `REGISTRY.json`, `FRONTIER_QUEUE.md`, `theorems/`, `verify/`, `kills/`, `impl/`, `scripts/` or other
  coordinators' directories. You may READ `impl/*.py` and `verify/*.py` (e.g. `impl/a3_short_conv.py`,
  `impl/a8_tiled_semisep_scan.py`, `impl/h1_tree_attention.py`).
- 2 shared CPU cores: prefix runs with `OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1`, scripts < 60 s, one heavy job at a
  time, no installs (numpy, scipy, sympy, mpmath, pytest; g++ is available — check before using anything else).
- Label every statement PROVED (with proof), VERIFIED NUMERICALLY (precision, inputs, script, seed) or CONJECTURED.
  Counterexamples are valuable. Do not round numbers in your favour. No abstract lower-bound detours (charter rule 2).
- `verify/float_formats.py`: `rn_1_8_7` (bf16 RNE), `matmul_1_8_7_acc32`. u8 = 2^-8, u32 = 2^-24.
- Production shapes (charter): N ∈ {1024, 2048, 4096, 8192, 16384, 32768}; channel widths H ∈ {2048, 2880, 4096, 6656};
  head widths D ∈ {64, 128, 192, 512}; tiles must keep per-program working SRAM ≤ 192 KiB with binary32 accumulators,
  (1,8,7) operand casts and no data-dependent host branches inside inner loops. A guard must give zero regression at
  N = 1024.

## 1. I1 — wide and asymmetric tiled online softmax with group broadcast
Per KV head, `G_kv = 4` query heads share K, V (GQA). Query position t, key position j (causal j ≤ t), optional band
`t − W < j ≤ t`, optional scalar sink logit `s` per query head (a key with logit `s` and value 0):
    S_tj = q_t·k_j / sqrt(D_QK),  p_tj = e^{S_tj} / (e^{s} + Σ_j e^{S_tj}),  o_t = Σ_j p_tj v_j,  lse_t = log(e^s + Σ_j e^{S_tj}).
Cases: (a) wide D_QK = D_V = 512, split into 4 slices of 128 for both QK^T and PV; (b) asymmetric D_QK = 192,
D_V = 128 computed natively (no padding to 256 / 192). Requirements: forward + backward (dQ, dK, dV, ds) as
FlashAttention-style tile programs, no N×N binary32 materialisation, no ×4 replication of K/V for GQA (the 4 query heads
of a group share each loaded K/V tile), tile skipping for causal/band structure, SRAM accounting per program,
(1,8,7)-operand / binary32-accumulate numerics (P rounded to (1,8,7) before PV is the standard choice — state it).
Backward: D_t = dO_t·o_t, dP = dO V^T, dS = P∘(dP − D), dQ = dS K/√d, dK = dS^T Q/√d (summed over the 4 heads),
dV = P^T dO (summed over the 4 heads), ds_h = −Σ_t p_{t,sink} D_t.

## 2. I2 — zero-padding variable-length (CSR) compaction and segmented-operator equivalence
A padded batch `X ∈ R^{B×Tmax×C}` with lengths `L_b` (0 ≤ L_b ≤ Tmax) is packed into `X_packed ∈ R^{T_tot×C}`,
`T_tot = Σ L_b`, with `segment_offsets = [0, L_0, L_0+L_1, …]` (cu_seqlens) and per-token segment ids. Operators that
must be exactly equivalent (per-row padded evaluation ≡ packed evaluation with per-segment reset), forward AND backward:
(i) causal softmax attention (block-diagonal: a token attends only within its segment; tiles that do not meet the block
diagonal are skipped), (ii) K = 4 causal depthwise short conv with segment masks (`impl/a3_short_conv.py`), (iii) the
chunked 1-semiseparable scan with resets at segment starts (`impl/a8_tiled_semisep_scan.py`; chunks of 128 straddle
segments). `pad_ratio = 1 − T_tot/(B·Tmax)`. Guard: compact iff `pad_ratio ≥ 0.05` (calibrate/justify), so a dense
batch (N = 1024, pad_ratio 0) pays nothing. Claimed savings: 45–65 % of masked-padding FLOPs and all-to-all bytes
(context/expert parallel) for realistic length distributions — to be quantified honestly, including the cost of the
gather/scatter passes and the wasted work in tiles that straddle segment boundaries.
