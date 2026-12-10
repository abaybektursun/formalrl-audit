# THM-A3 — Gated causal short convolutions: exact adjoint, boundary factorisation, radix-tree branches

Problem A3 (priority 2). Coordinator `math-swarm-1-semisep-divergences`.
Verification: `verify/test_thm_a3_gated_shortconv_branch_algebra.py` (73 tests, 0.7 s). Drop-in module (static filter,
SiLU, segments, window): `impl/a3_short_conv.py` (fused: `conv_bwd(..., v=None, cb=...)` recomputes `v`; used that way
by `impl/h1_shared_prefix_engine.py`).

**Correction (after the counterexample subagent's suite audit).** The backward formed `w̄_{t,k} = c_{t,k} ⊙ x_{t−k}` with
the mask applied as a factor 0; an Inf/NaN in a masked-out row (stale window from another document, padding) left the
forward finite but made `w̄` (static) or `W̄_f, b̄_f, x̄` (dynamic) non-finite. Fixed in the reference and the impl
(select instead of ×0) and covered by `test_masked_nonfinite_rows_never_leak` (6 cases). The recompute test previously
compared the forward with itself; it now checks the `v` the backward actually used, and the dynamic-filter rank case
with a dead generator row is tested.
Data: `benchmarks/a3_shortconv/thm_a3_complexity.json`. Mutation check: `scratch/coord1/lead/a3_mutations.py` (6/6 caught).

## 0. Status

| claim | status |
|---|---|
| Thm 1 exact adjoint (static / dynamic-from-`x` / dynamic-from-stream filters; SiLU or identity; gate; segments; initial window) | proved; complex-step `< 1e−11` for 36 configurations; exact on integers |
| Thm 2 boundary factorisation at every split point | proved; bitwise (binary64) forward, `< 1e−13` backward, every `P` incl. `P < K−1` |
| Prop. 3 minimal boundary state `Σ_c min(r, k*_c)` | proved (5-line triangular-Jacobian argument); rank checked in 5 regimes × K ∈ {3,4,5} |
| Thm 4 radix-tree evaluation == flattened paths | proved; forward bitwise in binary32 and binary64, backward `< 1e−13`, exact on integers; edges of length 0..K+1 |
| Composite block (3 convs + A2 scan): boundary state = conv windows + SSM state | verified at 7 split points (forward bitwise, backward `< 1e−12`) + complex-step |
| (1,8,7)/binary32 forward bound; blocked filter-gradient reduction | proved; forward bound attained to 0.996 |
| Fused (no stored pre-activation) is cheaper in bytes, costs 4/3 multiply-adds | model (§6), not a wall-clock measurement |

## 1. Operator

Channels `c = 1..D`, steps `t = 1..T`, taps `k = 0..K−1`, initial window `X0 = (x_{2−K}, …, x_0)` with segment ids
`seg0`, segment ids `σ_t` (contiguous runs). Mask `m_{t,k} = [σ_t = σ_{t−k}]`.

    v_t = b + Σ_k m_{t,k} w_{t,k} ⊙ x_{t−k},   y_t = act(v_t) ⊙ g_t,   g_t = SiLU(z_t) (or 1),

with `w_{t,k} = w_k` (static), `w_t = reshape(W_f s_t + b_f)` with `s_t = x_t` ("self") or `s_t = e_t` ("stream").

## 2. Theorem 1 (adjoint)

Given `ȳ`: `z̄_t = ȳ_t ⊙ act(v_t) ⊙ SiLU'(z_t)`, `v̄_t = ȳ_t ⊙ g_t ⊙ act'(v_t)`, `c_{t,k} = m_{t,k} v̄_t`, and

    x̄_{t−k} += c_{t,k} ⊙ w_{t,k},   w̄_{t,k} = c_{t,k} ⊙ x_{t−k},   b̄ = Σ_t v̄_t,
    static: w̄_k = Σ_t w̄_{t,k};   dynamic: W̄_f = Σ_t vec(w̄_t) s_t^T,  b̄_f = Σ_t vec(w̄_t),  s̄_t = W_f^T vec(w̄_t)
    (s̄ added to x̄_t for "self", returned as ē_t for "stream");   X̄0 = the x̄ entries of positions 2−K..0.

*Proof.* Chain rule through the elementwise maps and the bilinear tap map; the dynamic case has the second path through
the filter. ∎ Tests: complex-step for every cotangent, 3 taps × 3 filter modes × 2 activations × 2 segment settings;
on integer data with identity activation the adjoint equals the explicit transposed Jacobian exactly.

## 3. Theorem 2 (boundary factorisation) and Proposition 3 (minimal state)

**Thm 2.** For any `0 ≤ P ≤ T`, let `B_P` = last `K−1` rows of `(X0, x_{1..P})` with their ids. Then
`y_{P+1..T}(x; X0) = y_{1..T−P}(x_{P+1..T}; B_P)` and the full cotangent is the prefix-local cotangent plus the suffix's
`X̄0` added to the `K−1` rows of `B_P` (which may lie partly in `X0` when `P < K−1`); parameter cotangents add.
*Proof.* `v_t` for `t > P` reads `x_{t−k}`, `k ≤ K−1`, i.e. only rows `≥ P−K+2`, all in `B_P` or the suffix; masks use
the same ids. Backward: linearity of the cotangent map in the per-token contributions. ∎ (Bitwise forward: the same
IEEE operations in the same order. **Assumption** for the bitwise statements here and in Thm 4: every per-token
quantity is computed by an op sequence that does not depend on the sequence length or batch shape — in particular the
dynamic filters `W_f s_t + b_f` use a fixed-order loop; one batched GEMM over all tokens breaks 11 bitwise assertions
(counterexample subagent). Algebraic equality holds regardless.)

**Prop. 3.** If the suffix continues the segment of `x_P`, let `r` = number of window rows in that segment and
`k*_c = max{k ≥ 1 : w_{k,c} ≠ 0}` (dynamic filters: tap `k` of channel `c` is live iff its generator row
`(W_f[kD+c, :], b_f[kD+c]) ≠ 0`). Then `rank ∂(y_{P+1..})/∂(window) = Σ_c min(r, k*_c)` (generic act'/gate factors);
it is `(K−1)D` for generic filters and 0 if the suffix starts a new segment. By THM-D1 Lemma 1 no differentiable
state of smaller dimension can replace the window. *Proof.* Per channel the Jacobian of `v_{P+j}` (`j = 1..K−1`) w.r.t.
window position `m` is `w_{j+K−1−m}` for `m ≥ j` — triangular; restricted to the `r` live columns and the rows where the
last nonzero tap `w_{k*}` sits on the diagonal it is triangular with nonzero diagonal of size `min(r, k*)`, and all other
rows are combinations of these. ∎ Rows from a different segment are dead because segments are contiguous runs.

## 4. Theorem 4 (radix trees of continuation branches)

Nodes carry token segments (length `L_n ≥ 0`), parents precede children. Node `n` is evaluated once with window = the
last `K−1` rows of `(X0, tokens on the root path up to its parent)` — gathered across as many ancestors as needed when
edges are shorter than `K−1`. Then (i) every node's outputs equal the outputs at the same positions of every flattened
root-to-leaf path through it (bitwise), (ii) for a tree loss `Σ_n ⟨ȳ_n, y_n⟩`, the tree backward (node-local backward +
window cotangents scattered to the referenced ancestor rows / `X0`) equals the sum over paths of flattened backwards in
which each node's `ȳ_n` is assigned to exactly one path through it. *Proof.* (i) is Thm 2 applied along each path;
(ii) the loss is linear in the per-node cotangent assignment, and Thm 2's cotangent split is the scatter. ∎
For a loss summed over paths (each path counts its prefix), use `ȳ_n = w_n ∂ℓ/∂y_n` with `w_n` = number of leaves below
`n` (`branch_weights` in the H1 impl). Tests: random trees with edge lengths `0..K+1`, all `K`, three filter modes,
segment jumps; integer-exact variant against the dense Jacobian of the whole tree.

**Composite (Mamba-type block).** Convs on the streams feeding `x`, `B`, `C` of the A2 scan: the exact boundary state at any
split is (three windows of `K−1` rows, SSM state `n×p`), the boundary costate is (three window cotangents, `H̄_0`).
Tree version with fork points that are not chunk multiples: THM-H1 §2.

## 5. Floating point ((1,8,7) operands, binary32 accumulation, tap order `k = 0..K−1`)

Products of two (1,8,7) values are exact in binary32 (above `2^{−134}`), hence

    |v̂_t − v_t| ≤ (2u + u²) S_t + γ_K (|b| + (1+u)² S_t),   S_t = Σ_k |w_k x_{t−k}|,   u = 2^{−8};

attained to 0.996 by `w = x = 1 + 2^{−8} + 2^{−20}`. Filter gradient `w̄_k = Σ_t v̄_t x_{t−k}` over `n = batch·T` terms:
sequential binary32 accumulation gives `γ_{n−1}` (1.96e−3 at `n = 32768`), row blocks of `b = 256` with a second-level
sum give `γ_{b−1} + γ_{⌈n/b⌉−1}` (impl: `_blocked_sum`); measured accumulation error on 32768 positive terms
2.9e−6 (sequential) vs 9.3e−10 (blocked, binary64 outer). Recomputing `v` in the backward with the same tap order is
bitwise identical to the forward; tree vs flattened forward is bitwise identical in binary32; only the scattered prefix
cotangent sums change order (measured `< 1e−5` relative to binary64 on a 10-node tree).

## 6. Complexity and crossover (`D = 4096`, batch 8, (1,8,7) storage 2 B; per layer)

Schemes: **U** stores `v` (and, for dynamic filters, `w_t`) for the backward; **F** stores nothing beyond the inputs and
recomputes them. Static, `K = 4`: multiply-adds U = 3K, F = 4K per token-channel (+33 %); traffic U = 10, F = 8 array
passes (F moves 20 % fewer bytes); retained U = `T·D·batch·2` B, F = 0.

| T | U MACs | F MACs | U retained | U traffic | F traffic | guard (512 MiB) | CP halo (P=4) vs gather |
|---|---|---|---|---|---|---|---|
| 1024 | 4.03e8 | 5.37e8 | 64 MiB | 640 MiB | 512 MiB | U | 2.9e5 vs 2.5e7 |
| 2048 | 8.05e8 | 1.07e9 | 128 MiB | 1.25 GiB | 1.0 GiB | U | 2.9e5 vs 5.0e7 |
| 4096 | 1.61e9 | 2.15e9 | 256 MiB | 2.5 GiB | 2.0 GiB | U | 2.9e5 vs 1.0e8 |
| 8192 | 3.22e9 | 4.29e9 | 512 MiB | 5.0 GiB | 4.0 GiB | U | 2.9e5 vs 2.0e8 |
| 16384 | 6.44e9 | 8.59e9 | 1 GiB | 10 GiB | 8 GiB | F | 2.9e5 vs 4.0e8 |
| 32768 | 1.29e10 | 1.72e10 | 2 GiB | 20 GiB | 16 GiB | F | 2.9e5 vs 8.1e8 |

Dynamic filters (`K = 4`, self): the projection dominates (`K·D` MACs per token-channel); U keeps `w_t` too
(320 MiB at `T = 1024`), F recomputes the projection (+33 % MACs, 56 % fewer bytes moved); guard chooses U only at
`T = 1024`. Branches: `B = 8` branches of 512 tokens on a shared 4096-token prefix cost `(P + B L)/(B(P + L)) = 2/9` of
the flattened work plus `B(K−1)D` window reads.
**Guard** (asserted): U whenever its retained bytes fit the budget — identical multiply-adds to the baseline, so zero
regression at `T = 1024` — otherwise F. Which one is faster in wall time depends on hardware and storage width (measured
below: on a CPU with bf16 storage the fused backward is slower, with binary32 storage it is faster; a GPU roofline
favours F but is not measured).

**Measured (systems subagent, `notes/coord1/SYS-W2.md`; C++ -O3, one CPU thread, medians of 5, shared host).** The
answer depends on the storage width:
* *binary32 storage*: row-streamed fused F / unfused U = 0.454–0.647 (static, T = 1024–16384, D = 1024/4096, K = 3–5).
* *bf16 storage* (production; SRAM-tiled loop nest `scratch/coord1/sys-w2/a3_tiles.py`, `H ∈ {2048, 2880, 4096, 6656}`,
  BLOCK_D = 64): fused **forward** 0.61–0.75 × unfused with L1-sized 16×64 tiles (1.50–1.97 × with GPU-sized 256×64
  tiles, which spill the 48 KiB L1); fused **backward 1.19–1.54 × slower at every tile size** — the unfused backward
  moves 28 B/element at ≈ 9 GB/s, the fused one moves 10.2 B but its recompute + elementwise core alone (≈ 97 ms) equals
  the whole unfused backward (102 ms) in a stage ablation.
* *dynamic filters*: keeping the projected filters and recomputing `v` ("Cw") 0.92–1.03 × U with 43 % less retained
  memory; recomputing the projection 1.12–1.33 ×; a per-token projection 9 ×.
**Recommendation.** CPU, bf16 storage (measured): fused forward with L1-sized tiles, unfused (stored-activation)
backward. CPU, binary32 storage (measured): fused both ways. GPU: the roofline (≈ 3.5 flop/B for the fused kernel, both
variants memory-bound, 16.2 vs 46 B/element) predicts fused wins by ≈ 2.8× — **conjectured, not measured**. Dynamic:
fused forward (projection + conv epilogue), backward keeps the projected filters when `T·K·H·2` bytes per row fit, else
recomputes them. The asserted guard in §6 (store when it fits) coincides with the measured CPU/bf16 backward choice.
The tiled loop nest (chosen tiles ≤ 192 KiB: forward static 256×64 130 KiB, backward static 128×64 151 KiB, dynamic
64×64 138/176 KiB) matches the reference to 8.9e−16 in binary64 on 72 configurations, its (1,8,7)/binary32 errors are
≤ 0.87 u8 on stored activations, and with the lookahead halo `y, z̄, x̄, X̄0, ē` are bitwise tile-size invariant. Fusion
is also more accurate: the unfused baseline rounds `v, a, g, v̄` to (1,8,7) between kernels (≈ 1 u8 on every output,
0.6–1.1 u8 on `w̄, b̄ias` vs ≈ 3e−5 u8 fused). Context-parallel halo: `(K−1)·D` scalars per boundary per row each way
(2.3 % of a shard's activations at T = 1024, P = 8; 0.07 % at 32768).

**Corrections from the adversarial and precision audits** (`notes/coord1/HUNT-W2.md`, `PREC-W2.md`).
* Bitwise recompute (§5) needs the identical op sequence: same tap order and bias position, same FMA policy, masks by
  select (not ×0: `0·Inf = NaN`), same GEMM blocking for `W_f x`. Changing any one of them altered 31–80 % of the
  recomputed values at K = 4; the gradient effect is ~1e−7 relative but can flip the sign of a cancelling `v`.
* The (1,8,7) adjoint bound for `x̄` needs an underflow term `(1+γ)(2^{−150} + 2^{−134}|w|[|v̄| < 2^{−126}])`; the forward
  bound holds above `2^{−134}`.
* Reductions: sequential binary32 over `N = 524288` terms measured 7.3e−3 on constant data. Recommended production
  schedule "R64" (precision subagent, proved and measured for `H ∈ {2048, 6656}`, `T` 1024–32768, `B ∈ {1, 16}`): each
  thread sums 64 tokens strided by 32 lanes, a warp-shuffle tree joins the lanes (2048 tokens per CTA), the
  `⌈N/2048⌉` chunk partials merge by a fixed pairwise tree. Bound ≤ 4.59e−6·Σ|v̄x| for every shape up to `N = 2^19`
  (measured ≤ 2.9 u32·Σ|a|, ratio 0.041), workspace ≤ 26 MiB (`H = 6656, T = 32768, B = 16`), and a single chunk with no
  partial buffer at `N ≤ 2048` (zero overhead at `N = 1024`). Plain sequential sums / fp32 atomics: bound 3.2e−2, measured
  gradient error up to 1.5e−3 under cancellation (R64: 5.6e−5). The impl's 256-row blocks with a binary64 outer sum are
  also safe (bound 1.5e−5). For `W̄_f` split-K partials would need 709 MB at `H = 6656`; folding into a second register
  accumulator every `√N` tokens gives ≤ 9.2e−5 with no workspace, ~40× below the (1,8,7) rounding of `w̄_t`.
* Minimal state: `Σ_c (K_eff,c − 1)` requires a live last tap per channel; for dynamic filters the condition is
  `(W_f[K−1, c, :], b_f[K−1, c]) ≠ 0`; filters generated by a second conv of length `K'` enlarge the state to
  `(K−1)D + (K'−1)D_e` (or `(max(K, K')−1)D` from `x` itself). Numerically `σ_min ≈ |w_{K−1}|^{K−1}/|w_{K−2}|^{K−2}`.
* Reused (non-contiguous) segment ids break the masked-window state (161/576 failures); raw windows with their ids are safe.

## 7a. Prior art (literature scout, `notes/coord1/literature/LIT-A3-D2.md` §1–2; flags there)

Static conv with initial/final K−1 states, `seq_idx` masks and recompute-in-backward is production code (Dao-AILab
`causal-conv1d`, K ∈ {2,3,4}); Tree Training (arXiv:2511.00413) and HARTS (arXiv:2608.28158) prepend/gather ancestor
windows in tree training, STree (arXiv:2505.14969) has an inference-only multi-level short-edge gather; fused dynamic
short convolutions exist (arXiv:2606.03825, fla `DynamicShortConvolution`) without state/CP analysis. New here: proofs,
the short-edge and empty-edge tree backward, the minimal-state formula, the composite state, the cost/precision analysis.

## 7. Verification map

| claim | test |
|---|---|
| Thm 1 | `test_adjoint_matches_complex_step` (36 cases), `test_identity_conv_backward_is_exact_on_integers` |
| Thm 2 | `test_split_at_any_point_is_exact` |
| Prop. 3 | `test_boundary_state_minimality_rank` |
| Thm 4 | `test_tree_equals_flattened_paths`, `test_tree_backward_matches_complex_step`, `test_tree_backward_exact_on_integers`, `test_tree_cost_counts_are_exact` |
| composite | `test_block_split_state_is_conv_windows_plus_ssm_state` |
| §5 | `test_forward_componentwise_bound_and_attainment`, `test_filter_gradient_reduction_bounds`, `test_recompute_in_backward_is_bitwise_and_tree_forward_is_bitwise`, `test_masked_nonfinite_rows_never_leak`, `test_impl_module_matches_reference` |
| §6 | `test_complexity_table_and_crossover_guard` |

## 8. Limitations

Segment ids must be contiguous runs (an id that reappears later would re-link through the equality mask; now rejected with a `ValueError` in `impl/a3_short_conv.py` — measured leak 1.93 before the check). Costs are
counts, not wall-clock measurements on a GPU. The impl module covers the static filter with SiLU (the Mamba case);
dynamic filters and the gate are verified in the reference inside the test file only.
