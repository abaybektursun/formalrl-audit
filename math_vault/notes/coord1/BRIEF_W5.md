# BRIEF_W5 — coord1 (`math-swarm-1-semisep-divergences`), wave 5: A4, I4, I5 (all priority 0)

Read first: `notes/coord1/BRIEF_COMMON.md` (engine model, charter), `CLAUDE.md`. The coordinator owns `impl/` and `verify/`;
subagents write only to `scratch/coord1/<agent>/` and `notes/coord1/<REPORT>.md`. Label claims PROVED / VERIFIED (script,
seed, precision) / MEASURED / CONJECTURED. Production shapes: N ∈ {1024..32768}, H ∈ {2048, 2880, 4096, 6656},
D ∈ {64, 128, 192, 512}; per-program SRAM ≤ 192 KiB; (1,8,7) RNE operands, binary32 accumulation (`verify/float_formats.py`).

## A4 — complex-diagonal and Householder-plus-diagonal chunk scans (new module(s) `impl/a4_*.py`)
PROBLEMS.md A4: generalize the chunked scan monoids + low-mantissa bounds (THM-A1/A2/A8, `impl/a8_tiled_semisep_scan.py`) to
(a) **complex-diagonal (damped-oscillatory) recurrences** `a_t ∈ C_−`: per head and state pair, `h_t = e^{Δ_t(−α + iω_t)} h_{t−1}
+ B_t Δ_t x_t`. Planned route: rotate B and C by the cumulative angle Φ_t = Σ_{s≤t} Δ_s ω_s (2×2 rotations on state pairs:
the "RoPE trick" of Mamba-3), which turns the complex scan into the real A8 scan with rotated inputs; adjoint = A8 adjoint +
rotation adjoint + reverse cumsum for dθ. Needs: exactness proof, adjoint, angle reduction / large-Φ precision in binary32.
(b) **Householder-plus-diagonal (gated delta rule)** `S_t = S_{t−1}(D_t − β_t k_t k_tᵀ) + β_t v_t k_tᵀ`, `o_t = S_t q_t` (state
S ∈ R^{d_v×d_k}; D_t = α_t I (GDN) or diag(α_t) (KDA)); chunked WY / UT-transform form (fla `chunk_gated_delta_rule`):
within a chunk `T = (I + strictly_lower(diag(β) Γ∘(K Kᵀ)))^{-1} diag(β)`, `W = T K̃`, `U = T V`, inter-chunk state passing,
`O = Q Sᵀ + mask(Q Kᵀ) U`. Needs: exact forward + **exact adjoint** (verified vs per-step binary64 oracle + complex-step),
(1,8,7)/binary32 stability of the triangular solve (growth for β ∈ [0, 2], normalized and unnormalized keys), tile/SRAM
schedule (C = 64, d_k = d_v ∈ {128, 256}), FLOP/byte tables N = 1024..32768, zero-regression guard vs the per-step form.

## I4 — D_V-split two-program schedule for D = 512 attention (`impl/i4_*.py`, on `impl/i1_wide_asymmetric_softmax.py`)
Registry: with D_QK = D_V = 512, the binary32 O accumulator limits a forward program to 32 rows (8 positions × 4 GQA heads),
so each K/V tile is re-read N/8 times (K/V-read-bound). Split D_V into 2 × 256 across two programs (64 rows each): K/V
re-reads halve, S = QKᵀ recomputed twice (+50 % forward QK FLOPs). Needs: byte/FLOP crossover vs arithmetic intensity, both
programs bitwise consistent on lse (same S, same online-softmax order), fwd + bwd, tests vs I1, > 30 % HBM-byte reduction at
N ∈ {1024..32768}, guard (split only when bandwidth-bound).

## I5 — fused varlen gather/scatter (`impl/i5_*.py`, on `impl/i2_varlen_compaction.py`)
Registry: packing moves 4·T_tot·H·2 bytes in separate gather/scatter passes. Fold the gather into the input loads of the
first token-wise projection (row index list from cu_seqlens) and the scatter into the output epilogue of the last one; prove
the index arithmetic, implement with tests vs impl/i2, show removed traffic > 30 % of the token-wise layers' memory traffic
at pad_ratio ≥ 0.05 (and the backward: gathered dX scatter-add / dW from gathered rows).
