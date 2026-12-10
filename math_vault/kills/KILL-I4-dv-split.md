# KILL I4 — The D_V-split two-program forward does not deliver a > 30 % HBM-byte reduction for D = 512 attention

Problem I4 (priority 0): "split D_V into 2 × 256 across two programs (64 rows each) so K/V re-reads halve; show > 30 %
HBM-byte reduction at N ∈ {1024..32768} with a guard". Coordinator `math-swarm-1-semisep-divergences`, wave 5.
The schedule was implemented and verified as an exact reference: `impl/i4_dv_split_attention.py` (with a row-tile hook in
`impl/i1_wide_asymmetric_softmax.py`), and `verify/test_thm_i4_dv_split_attention.py` (9 tests: lse identical across
the two programs; o and lse = I1's when the GEMM shapes coincide; backward = I1's; byte/FLOP table). The conjectured
benefit is refuted.

| claim | verdict | evidence |
|---|---|---|
| "K/V re-reads halve" | **REFUTED**: each half-program still reads all of K. K + V bytes per position are ×(D_QK + D_V/2)/(D_QK + D_V) = 0.75, not 0.5 | own `fwd_bytes_flops` (PROVED count); sys-w5 `scratch/coord1/sys-w5/i4_model.py` (exact counts from the I1 schedules, cross-checked with `impl/i1.cost()`) |
| > 30 % byte reduction | **REFUTED** without K sharing: staged (L2→SRAM) bytes −21 % (N = 1024) to −25 % (32768) causal, −23 % at W = 1024, −14 % at W = 128. It needs the pair to share K through 2-CTA TMA multicast, or to compute S once per pair and swap halves through DSMEM: then −44..−50 % | sys-w5 interim; `test_sram_bytes_flops_and_guard` |
| "HBM-byte" reduction at all | **REFUTED as HBM**: compulsory HBM bytes are unchanged, and in a wave/L2 model (132 co-resident programs, L2 de-duplication within a wave) HBM is ×1.000; the gain is L2→SRAM traffic only | sys-w5 interim §3 |
| The split is the best fix | **DOMINATED**: an unsplit 48-row forward (P rounded in place in the S tile, 188.6 KiB) cuts staged bytes −30..−33 % at ×1.00 FLOPs (the split costs ×1.5 FLOPs) | sys-w5 interim §2 |
| End-to-end gain | **≈ −3 %**: I1's backward carries 85 % of fwd + bwd staged bytes at N = 1024, so the split forward plus I1 backward barely moves the total. An FA2-style split-dQ backward halves backward bytes (×0.50–0.51) at ×1.4 FLOPs (model: 0.54–0.56× time) | sys-w5 interim §4 |
| Bitwise o, lse = I1's | **NARROWED**: always within one schedule; vs I1 only when the emulated GEMM shapes coincide (hunt-w5: up to 18 ulp binary32 from shape-dependent OpenBLAS kernels) | hunt-w5 `scratch/coord1/hunt-w5/i4_attack.py`, `i4_ulp.py` |

Follow-up **I6** (registered) combines the dominating pieces: an unsplit 48-row in-place-P forward with an FA2-style split-dQ
backward, and optionally TMA-multicast K sharing for the split. The closed-form guard (sys-w5 §5) is to split iff
R1/R0 > (S·D_QK + D_V)/(D_QK + D_V) and MMA_peak / L2_BW > 1.5 R0.

**Literature (LIT-W5).** FFPA's single 64-row program streams Q in 16-wide slices next to K and V (186.8 KiB). In this byte
model it moves 0.625× I1's bytes at 1.0× FLOPs, and its authors report 1.4–1.5× end-to-end Gemma-4-31B training. The FA3
d = 512 PR computes S once and shares P between two warpgroups (~480 TFLOPS on H200). Storing K and V as one 640-value
row (Gemma 4 global layers, K derived from V) moves 37.5 % fewer K/V bytes with any schedule. Below ~16K positions per
KV head, re-reads are L2 hits, so byte targets must name the memory level.
