# coord1 wave 3 (math-swarm-1-semisep-divergences) — common spec for subagents: A11, A9, D8 (all priority 1)

## 0. Hygiene (binding)
- Work ONLY under `/workspace/claude-work/scratch/coord1/<your-agent-name>/`; report ONE file
  `/workspace/claude-work/notes/coord1/<REPORT-NAME>.md` (if a .md write is refused use .txt); essentials in your final
  message. Do NOT touch `REGISTRY.json`, `FRONTIER_QUEUE.md`, `theorems/`, `verify/`, `kills/`, `impl/`, `scripts/` or
  other coordinators' directories; you may READ everything (`impl/*.py`, `verify/*.py`, `theorems/*.md`, `notes/coord1/*`).
- 2 shared CPU cores: `OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1`, scripts < 60 s, one heavy job at a time, no installs.
- Label statements PROVED / VERIFIED NUMERICALLY (precision, inputs, script, seed) / CONJECTURED. No abstract
  lower-bound detours (charter rule 2). Production shapes: N ∈ {1024..32768}, H ∈ {2048, 2880, 4096, 6656},
  M ∈ {131072, 202048, 262144}, tiles ≤ 192 KiB SRAM, binary32 accumulators, (1,8,7) operand casts, zero regression at
  N = 1024 via an explicit guard.
- Existing verified building blocks: `impl/a8_tiled_semisep_scan.py` (chunk scan, THM-A8), `impl/a3_short_conv.py`
  (K-tap conv, THM-A3), `impl/h1_shared_prefix_engine.py` (conv + scan over trees, THM-H1), `impl/i2_varlen_compaction.py`
  (packing, THM-I2), `impl/d7_fused_head_kernels.py` (fused softcapped head by another coordinator, THM-D7),
  `theorems/THM-D2-topk-tail-reconstruction.md` (bucket KL, clipped tail, precision of ε).

## 1. A11 — segment-aware chunk scan for packed short segments
Packed batch (THM-I2) through the A8 scan: chunks of C = 128 at absolute positions straddle segments; every
cross-segment entry of `L ∘ (C B^T)` is exactly 0 but is computed. Proposal: chunk boundaries aligned to segment starts
(each segment split into chunks of ≤ C from its own start; short segments may be grouped into one program with a
block-diagonal / sub-tile skip predicate computed from segment offsets). Claims to establish: exact equivalence
(forward + adjoint), bitwise packed == per-row in the (1,8,7)/binary32 engine, FLOP saving `C² → Σ len²` per chunk
when mean segment length < C/4, program-count / tile-utilisation cost, a guard with zero regression for dense batches.

## 2. A9 — fused K = 4 conv + chunk scan (Mamba block)
`u = SiLU(conv_K(xBC))`, split into x, B, C, then the A8 scan. Unfused: u (T × (HP + 2GN)) is materialised and kept for
the backward. Fused: each scan program reads its chunk of xBC plus K − 1 halo rows (previous chunk or initial window),
recomputes u in SRAM (forward kernels K1, K3; backward K4, K6), and the backward emits xBC-bar directly, with the
cotangent of the K − 1 halo rows added to the previous chunk. Claims: exact equivalence, retained-workspace reduction
(> 30 % of the block's retained bytes), extra MACs (conv recompute, K per element per recompute), SRAM ≤ 192 KiB per
program, zero MAC regression at N = 1024 under a guard, accuracy (fused keeps u in binary32; unfused stores u in (1,8,7)).

## 3. D8 — stable top-K distillation head inside the fused softcapped head
Student logits `z = τ tanh((h W^T + b)/τ)` streamed over vocab tiles (as in D7); teacher oracle per row: top-K indices
I, logits y_I, `log Z_q`, `log Z_tail^q`. Loss: bucket KL(q‖p) over the K + 1 cells (THM-D2) computed with the
non-negative form `Σ_c Q_c φ(log P_c − log Q_c)`, `φ(t) = expm1(t) − t`, with `log p_T = log s_T − log s` from a directly
accumulated tail sum (no `1 − Σ`), `ε = exp(log Z_tail^q − log Z_q)`; gradient `p_j − q̂_j` (student-shaped tail,
coefficients via `−expm1(·)`), through the softcap into h, W, b. Claims: relative error O(u32) uniformly in ε (vs the
subtraction forms that fail at ε = 1e−7), zero MAC regression vs the dense-teacher head at N = 1024, wire scalars per row
`2K + 2`, SRAM ≤ 192 KiB. Optional extension: the clipped student tail (THM-D2 Thm 2) inside the same pass.
