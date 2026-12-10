# THM-H1 — Shared-prefix (radix-tree) engine: exact tree forward/backward for conv + 1-semiseparable scan, attention with sinks and windows, and branch-weighted router counters

Problem H1 (priority 0). Coordinator `math-swarm-1-semisep-divergences`; attention/router part designed and proved by the
`alg-h1` subagent (`notes/coord1/ALG-H1.md`), ported and re-verified here.
Implementation: `impl/h1_shared_prefix_engine.py` (127 lines; Mamba block over trees, re-exports part 2) +
`impl/h1_tree_attention.py` (244 lines; Tree/pool layout, attention, router, cost, guard), using `impl/a3_short_conv.py`
and `impl/a8_tiled_semisep_scan.py`. Verification: `verify/test_thm_h1_shared_prefix_engine.py` (39 tests, 3.7 s; helper
`verify/h1_model_support.py`). Data: `benchmarks/h1_shared_prefix/thm_h1_tree_cost.json`.

## 0. Status

| claim | status |
|---|---|
| Thm 1: conv (K=4) + 1-semiseparable scan over trees, fork points not chunk multiples, resets at forks | proved; tree vs independent flattened oracle `< 1e−11`, backward vs complex-step `< 1e−10` |
| Thm 2: sink / sliding-window / shared-KV attention, tree forward **bitwise** equal to flattened under two kernel conditions | proved; 0 mismatched bits (binary32 and bf16 inputs, 6 windows, 3 block configs); both conditions shown necessary |
| Thm 3: tree backward with path-summed (branch-weighted) cotangents = flattened gradient, incl. sink logit and path-dependent losses | proved; `< 3.9e−15` vs flattened gradient, complex-step `3.6e−14` |
| Thm 4: branch-weighted top-k counters equal flattened counters exactly; aux/z-loss gradients exact; correctly rounded importance sums | proved; integer equality, `< 1e−15` |
| A non-bitwise forward can flip a top-k decision and change the integer counters | demonstrated (adversarial construction) |
| Thm 5: cost identity `flat − tree = Σ_v (m_v − 1) c_v ≥ 0`; guard picks flattened for chains | proved; numpy wall time within 3 % of the model on 5 cases (shared box) |
| Hybrid: the Mamba block runs on the attention engine's `Tree`/pool (forests, sequences ending at internal nodes) | verified against `Tree.flatten()`, `< 1e−11` |
| (1,8,7)/binary32 engines (A8 `bf16x1`, `bf16x2`) on trees | measured: tree vs flattened on the same engine 9.1e−5 / 3.7e−5; both ≈ 2e−3 from binary64, dominated by rounding the binary32 conv outputs to (1,8,7) GEMM operands |
| GPU kernels, wall-clock on accelerators | **not done**: numpy reference; the bitwise conditions are stated for porting |

## 1. Setting and the exactness statement

A rollout tree: node `n` holds `L_n ≥ 0` tokens and a parent (parents precede children); each root-to-leaf path is one
trajectory. The **flattened** model runs every path as an independent sequence; the **tree** engine computes every
node's tokens once, starting from boundary states cached at its parent. Let `w_n` = number of leaves below `n`
(`branch_weights`). For a training loss summed over paths, `ℓ = Σ_paths Σ_{t∈path} ℓ_t(y_t)`, each node's tokens occur in
`w_n` paths, so the tree must be fed `ȳ_n = w_n ∂ℓ_t/∂y_t` (or, for per-path different losses, the sum over the paths through
`n`). **Exactness target**: tree outputs = flattened outputs at the same positions, and tree cotangents = the gradient of
the flattened loss, for every parameter and every input token (once per node, not per path).

## 2. Theorem 1 (conv + 1-semiseparable scan at arbitrary fork points)

Block: `u = SiLU(conv_K(xBC))` (depthwise causal conv, `K = 4`, segment masks), split `u → (x, B, C)`, then the A8 scan
`H_t = γ_t H_{t−1} + B_t(Δ_t x_t)^T`, `y_t = H_t^T C_t + D x_t`. The boundary state of a path prefix is
`(window = last K−1 xBC rows with segment ids, H = SSM state)`; the boundary costate is `(K−1 window cotangent rows, H̄)`.

**Theorem 1.** Evaluate node `n` with `ssd_forward(…, h0 = H_{parent end})` (zeroed if the node's first token starts a
new segment) and conv window gathered from the last `K−1` rows of the root path up to its parent (across as many
ancestors as needed; `X0` rows of the root when the path is shorter). Then node outputs equal the flattened outputs, and
processing nodes children-first with (i) `hfin_bar(parent) = Σ_children h̄0(child)`, (ii) each child's window cotangent
scattered to the ancestor rows it was read from, (iii) parameter cotangents summed over nodes, gives exactly the
flattened gradient for `ȳ_n = w_n g_n`.
*Proof.* Forward: THM-A3 Thm 2 (conv windows) and THM-A2 Thm 3/5 (the scan restarted from a state, with the A8 reset
convention) applied along each path; a fork point need not be a chunk boundary because `ssd_forward` accepts any `T` and
`h0`. Backward: the flattened loss is `Σ_paths ⟨g, y_path⟩`; by linearity it equals the tree loss `Σ_n ⟨w_n g_n, y_n⟩`
evaluated on shared computations; reverse-mode through the shared state `H_{parent end}` (used by every child) sums the
children's `h̄0`, and through shared window rows sums the scattered cotangents. Segment resets at a fork cut both paths
(`h0 → 0`, window rows of the old segment masked). ∎

Verified (`verify/test_thm_h1_*`): four trees — fork at 130 (not a multiple of the chunk 128) with 70/141/3-token
branches; short edges (lengths 5, 1, 0, 2, 1, 40, 9: windows spanning three ancestors and an empty node); a wide fork
(8 branches of 17 on 200); segment resets exactly at fork points — tree outputs vs an independent flattened oracle
(conv + per-step recurrence) `< 1e−11`; tree backward vs complex-step of the flattened sum-over-paths loss for node
tokens, `dt`, root window `X0`, `h0`, conv weights and bias, `A_log`, `dt_bias`, `D`: `< 1e−10` relative. Mutations
(ignoring a fork reset, dropping the children's `h̄0`, dropping window scatter) are each caught.

**Cost** (`H = 64, P = 64, G = 8, N = 128, K = 4`, forward + backward MACs of the block, branches of 512 tokens):

| prefix | B | flattened | tree | ratio | fork cache |
|---|---|---|---|---|---|
| 1024 | 8 | 8.79e10 | 3.66e10 | 0.417 | 16.6 MiB |
| 4096 | 8 | 2.64e11 | 5.86e10 | 0.222 | 16.6 MiB |
| 32768 | 8 | 1.90e12 | 2.64e11 | 0.138 | 16.6 MiB |
| any | 1 | — | = flattened | 1.000 | 0 |

The ratio is the token ratio `(P + B·L)/(B(P + L))` (chunk padding aside); each fork caches `(K−1)(HP + 2GN) + HNP`
floats (2.07 MiB). Guard: `B = 1` or an empty prefix → flattened (zero regression at `N = 1024`).


## 3. Theorem 2 (attention over the tree: bitwise forward) — `impl/h1_tree_attention.py::attn_fwd`

Pool layout: each unique token is stored once; `idx[v]` (page table) lists the pool rows of the root-to-`v` path;
`off[v]` is the path position of `v`'s first token. For the query at path position `t`, keys `K(t) = {j on path(t) :
t − W < j ≤ t}` (`W = ∞`: full causal), `S_tj = q_t·k_j/√d`, a sink logit `s` with value 0:
`p_tj = e^{S_tj} / (e^{s} + Σ_{j∈K(t)} e^{S_tj})`, `o_t = Σ_j p_tj v_j`. The online softmax starts from the sink
(`m = s, l = 1, acc = 0`) — the sink enters exactly once. Shared-KV stages reuse a previous layer's `k, v` with new queries.

**Theorem 2.** If (A) both engines visit each query's keys in blocks aligned to **absolute path positions**
`[iB_k, (i+1)B_k)` in increasing `i`, and (R) the per-row block update is a fixed sequence of IEEE operations
independent of batch shape (masked keys exact no-ops), then the tree output equals the flattened output bit for bit
at every position of every sequence, for any `W ≥ 1`, block sizes, sink, number format, and through stacked layers.
*Proof* (ALG-H1 §3): induction over layers and rows — equal inputs at layer 0, per-token maps preserve equality, (A)
gives the same active blocks in the same order, (R) the same operations; the final division/log are elementwise. ∎
Both conditions are needed: restarting blocks at every tree edge (`blocking="segment"`) changed 1849 of 18192 outputs
(≤ 2.0e−7 relative), and a BLAS-GEMM kernel with batch-dependent shapes changed 968 — algebraically equal, not bitwise.
A paged GPU kernel satisfies (A) if pages are aligned to absolute positions (copy-on-write of a shared partial page) and
(R) with fixed MMA tile shapes and no split-KV (or splits at fixed absolute positions with a fixed merge order).

## 4. Theorem 3 (tree backward) and Theorem 4 (router)

**Theorem 3.** For a flattened loss `Σ_π Σ_i ℓ_{π,i}(Y_{π,i}) + R(Σ_π ω_π Σ_i g(Y_{π,i}))` (`ℓ` may depend on the path,
e.g. next-token targets at branch points; `R` a global term such as the router aux loss), one tree backward
(`attn_bwd`, scatter-add of `dk, dv` into the pool) seeded with the **path-summed** output cotangent
`Ȳ_u = Σ_{(π,i): idx_π[i]=u} ∇ℓ_{π,i} + w_{node(u)}·(R-part)` gives exactly the flattened gradient for every input row and
parameter, including the sink logit: `s̄ = −Σ_t p_{t,sink} (ō_t·o_t)`.
*Proof.* Causality makes `Φ_π(θ, DX)_i = Y_u` for every path through `u`, so `L_flat(θ, DX) = L_tree(θ, X)`
identically; the chain rule through the duplication map `D` sums over copies, and the attention backward is linear in
`ō`. ∎ For LM losses the last token of a node receives `Σ_children w_c ∇CE(target = first token of c) + ω_v ∇CE(end)`:
uniform `w·∇ℓ` is wrong at branch points.

**Theorem 4.** With token weight `w_t = w_{node(t)}`: counters `c_e = Σ_t w_t[e ∈ topk(t)]` (int64), importance
`I_e = Σ_t w_t π_te`, `N = Σ_t w_t`, `aux = E Σ_e (c_e/kN)(I_e/N)`, `zloss = Σ_t w_t lse(z_t)²/N` equal the flattened
values; gradients `∂aux/∂z_tj = (E w_t/N) π_tj (f_j − ⟨π_t, f⟩)`, `∂zloss/∂z_tj = (2w_t/N) lse_t π_tj` (top-k treated as
constant). `exact_wsum` (Veltkamp split + `fsum`) returns the correctly rounded importance, hence bitwise equal for tree,
flattened and any shard order (integral weights ≤ 2^26, normal probabilities). Since top-k is discontinuous, an
ulp-level difference in the forward can flip a routing decision (constructed in the tests): exact counters need the
bitwise forward of Thm 2. Token dropping/capacity limits break the equivalence (routing would depend on batch
composition).

## 5. Theorem 5 (cost) and the zero-regression guard

The work of a token depends only on its path position, so `flat − tree = Σ_v (m_v − 1) c_v ≥ 0` (`m_v` = sequences
through `v`, `c_v` = attention pairs + per-token linear work of `v`); the same identity holds for KV bytes and stored
activations. Per layer (Llama-8B-like: `D = 4096`, 32 heads × 128, 8 KV heads, SwiGLU 14336; training fwd+bwd),
speedup flat/tree in FLOPs | KV bytes, branches of `L = 256`, full causal:

| prefix P | B=2 | B=4 | B=8 | B=16 |
|---|---|---|---|---|
| 1024 | 1.66× / 1.67× | 2.48× / 2.50× | 3.29× / 3.33× | 3.94× / 4.00× |
| 2048 | 1.79× / 1.80× | 2.97× / 3.00× | 4.42× / 4.50× | 5.84× / 6.00× |
| 4096 | 1.88× / 1.89× | 3.36× / 3.40× | 5.53× / 5.67× | 8.19× / 8.50× |
| 8192 | 1.93× / 1.94× | 3.62× / 3.67× | 6.43× / 6.60× | 10.50× / 11.00× |
| 16384 | 1.96× / 1.97× | 3.78× / 3.82× | 7.04× / 7.22× | 12.39× / 13.00× |
| 32768 | 1.98× / 1.98× | 3.87× / 3.91× | 7.43× / 7.59× | 13.74× / 14.33× |

(`L = 2048`: 1.19×–7.14×; sliding window `W = 4096`, `L = 1024`: 1.32×–10.97×; regenerated by
`scratch/coord1/alg-h1/h1_cost_tables.py`.) Window gather per branch: `min(W−1, P)` ancestor KV rows through the page
table (no extra bytes for a paged kernel); across devices `2·n_kv·d_h·min(W−1, P)` scalars each way
(2.09e6 for `W = 512`). Mamba block (§2): ratio = token ratio, fork cache 2.07 MiB per branch.

**Guard** (`plan()`): run the tree only if the proved saving exceeds `node_overhead_tokens` (default 128) token-
equivalents of linear work per extra kernel segment; a chain (`B = 1`) saves exactly 0 → flattened, so zero regression
at `N = 1024` and everywhere for chains. Decisions: chain `P = L = 1024` → flat (1.000); `B = 2, P = 16` → flat (model
1.008); `B = 2, P = 128` → tree (1.057); `B = 16, P = 64, L = 64` → tree (1.880). The overhead constant is a per-system
calibration; on hardware the guard's zero-regression claim is conditional on it (measured only in numpy: within 3 % of
the model, chain 1.00×).

## 6. Verification map (`verify/test_thm_h1_shared_prefix_engine.py`)

| claim | tests |
|---|---|
| Thm 1 | `test_tree_forward_equals_flattened_paths`, `test_tree_backward_equals_complex_step_of_flattened_loss` (4 trees each), `test_engine_tree_vs_flattened_parity_low_mantissa` |
| Thm 2 | `test_forward_matches_dense_reference_f64` (6 windows), `test_forward_tree_bitwise_equals_flattened` (3 formats), `test_segment_blocking_is_not_bitwise` |
| Thm 3 | `test_backward_tree_equals_flattened_f64`, `test_complex_step_directional_derivative`, `test_attention_backward_alone_with_branch_weights` |
| Thm 4 | `test_router_counters_exact` (k = 2, 4, 8), `test_exact_wsum_is_correctly_rounded`, `test_router_gradient_finite_difference`, `test_nonbitwise_attention_can_flip_router_counts` |
| Thm 5 | `test_cost_identity_and_guard`, `test_branch_weights_and_tree_cost`, `test_tree_cost_model_and_guard` |
| radix trees, hybrid | `test_radix_tree_roundtrip`, `test_radix_tree_end_to_end_attention`, `test_mamba_block_on_attention_tree_equals_flattened` |

## 7. Limitations

* numpy reference, single head; the attention forward with `det=True` uses sequential loops (slow) to meet condition (R).
* The router equivalence assumes no token dropping or capacity limits.
* The guard's overhead constant must be calibrated per system; no GPU measurement.
* Initial-state segment convention: here (as in causal-conv1d) the initial state continues into token 0's segment;
  Mamba-2's SSD kernels assign it to segment id 0 (literature scout, CODE-READ). Mixing the two conventions in one cache is
  a bug source.

## 8. Prior art (literature scout `notes/coord1/literature/LIT-A3-D2.md` §2.3, §8; flags there)

* Prefix/suffix attention with an LSE merge: Hydragen (arXiv:2402.05099), FlashInfer cascade inference, vLLM
  `merge_attn_states`; sinks enter the merge once (vLLM code). Exact in ℝ, not bitwise.
* Tree-shaped training with branch-count loss weights: Tree Training (arXiv:2511.00413); HARTS (arXiv:2608.28158) also
  weights router z-loss and load-balancing counts by multiplicity (system design, no analysis) and gathers conv windows
  from true ancestors; STree (arXiv:2505.14969) has an inference-only tree conv/SSM scan.
* Recurrent-state prefix caching only at block boundaries (vLLM) or chosen checkpoints (SGLang); SGLang PR #33450
  documents wrong SSM states cached at non-chunk-aligned cut points.
What this document adds: the proofs (bitwise conditions with counterexamples, path-summed backward incl. sinks and
path-dependent losses, exact router equivalence and the flip phenomenon), windows across short/empty edges, exact
fork-point states for the conv + chunked scan at arbitrary cut points with resets, the cost identity and the guard.
