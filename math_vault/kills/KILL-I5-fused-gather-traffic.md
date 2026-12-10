# KILL I5 — Fused varlen gather/scatter is exact, but it does not remove > 30 % of the token-wise layers' traffic

Problem I5 (priority 0): "fold the gather into the first token-wise projection's loads and the scatter into the last
one's epilogue; prove the index arithmetic, implement with tests vs impl/i2, and show the removed traffic is > 30 % of the
memory traffic of the token-wise layers at pad_ratio ≥ 0.05". Coordinator `math-swarm-1-semisep-divergences`, wave 5.

**What is delivered and verified.** The implementation is `impl/i5_fused_varlen_io.py` (126 lines). Packed row r of segment b
is padded flat row `idx[r] = b·Tmax + (r − cu_b)`, which is strictly increasing, injective and hits exactly the valid
rows. Gather-on-load and scatter-in-epilogue use the same row-tiled GEMM as the separate path. The tests are in
`verify/test_thm_i5_fused_varlen_io.py` (13 tests):
* fused == pack→GEMM and GEMM→unpack **bit for bit**, forward and backward, in fp64 and (1,8,7);
* vs a dense binary64 oracle `< 1e−11`, with all four cotangents vs complex-step;
* padding rows are never read (garbage there) and padding cotangents are exactly 0;
* empty segments and an all-empty batch;
* non-contiguous `out` buffers are rejected (hunt-w5);
* SRAM 129 KiB per program.

hunt-w5 ran 495 adversarial checks and all survived.

**What is refuted.** The removed bytes are exactly the separate passes' bytes, 4·T·H per direction (`cost()`; 0 when
`plan()` keeps the padded layout). As a fraction of the token-wise layers' traffic:

| accounting (QKV, out, gated MLP; H = 2048..6656, pad 0.05..0.5, Tmax 1024..32768) | removed fraction | source |
|---|---|---|
| forward activations of one layer, padding zero-fill also dropped | 27.8–34.6 % (> 30 % only at high pad ratios) | sys-w5 `i5_model.json` (`frac_fwd_act_drop`) |
| forward + backward activations, one layer | 18.3–23.0 % | sys-w5 (`frac_act_*`) |
| + weights, fwd + bwd, one layer | 10–23 % (own `cost()`: 11 %) | sys-w5 (`frac_actw_*`), `impl/i5.cost` |
| first + last projections only (the two fused layers) | 20–22 % fwd + bwd with weights (MHA QKV 3H, gated F = 4H: own `cost()`, hunt-w5); 35–43 % activation-only and 24–43 % with weights (sys-w5, GQA / MHA). This base is not the registry's, which is all token-wise layers | `impl/i5.cost` (`frac_of_first_last`), hunt-w5 `i5_cost.py`, sys-w5 SYS-W5 §3 |
| all traffic, one layer | 7–11 % | sys-w5 (`frac_all_*`) |
| a 4-layer stack (the passes occur once per stack) | ≤ 8.6 % | sys-w5 (`gqa_L4`) |
| modelled time | 0.8–2.6 % of the block's token-wise GEMM time | sys-w5 (`time_frac_keep`, §3) |
| I2's token-id-level packing (option A) | 0 (no hidden-state copies exist to remove) | sys-w5 §3 |

Pack and unpack happen once per *layer stack*, not once per layer, so the share shrinks with depth. The > 30 % claim holds
only for forward activation bytes of a single layer at high pad ratio. It fails for forward + backward, with weights, and
per stack. **Verdict: KILLED as stated. The mechanism is kept** as an exact drop-in. It removes 100 % of the separate
pack/unpack passes and the packed-activation copy, worth 2.1–12.4 GiB per stack fwd + bwd at the production shapes. The
same mechanism applied where padding is materialised per layer is follow-up **I7** (A12's slot-padded stream:
+37–99 % rows).

**Literature (LIT-W5).** SonicMoE measured a fused gather at 3–8 % of GEMM throughput and a per-row epilogue scatter at about
20 % on Hopper. Unpadding is not an arbitrary gather: a tile inside one sequence is one contiguous box, so only tiles that
straddle a sequence boundary need per-row handling (48 % of tiles at median length 100, 6 % at 1000, < 1 % at 4000). A
port should classify tiles from cu_seqlens rather than carry a per-row index list. The saving exists only against
per-layer unpadding (HF, AutoModel); against packing in the data collator it is zero.
