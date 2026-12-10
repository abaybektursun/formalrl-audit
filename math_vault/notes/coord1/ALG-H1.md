# ALG-H1: Shared-prefix engine over radix trees (problem H1)

Author: `alg-h1` (coordinator math-swarm-1-semisep-divergences). Scratch: `/workspace/claude-work/scratch/coord1/alg-h1/`.
Labels: **PROVED** (proof given here), **VERIFIED NUMERICALLY** (script, seed, precision given), **CONJECTURED**.

## 0. Status

| # | Statement | Status |
|---|---|---|
| H1.1 | Tree sink attention (full / window W / shared-KV) is **bitwise** equal to the flattened model at every shared position when (a) key blocks are aligned to absolute path positions and (b) the block kernel is row-deterministic | PROVED. VERIFIED: 0 mismatched bits, binary32 and bf16 inputs, 8 trees x 6 windows x 3 block configs x 2 sinks |
| H1.1' | Both conditions are needed: per-edge ("segment") blocking or a BLAS GEMM kernel breaks bitwise equality (ulp-level only) | VERIFIED (counterexamples) |
| H1.2 | Tree backward with **path-summed** output cotangents equals the gradient of the flattened loss. Branch weighting w_n is the special case. Covers dQ, dK, dV, the sink logit ds, shared-KV stages, and path-dependent losses such as next-token targets at branch points | PROVED. VERIFIED: max rel err 3.9e-15 against the flattened gradient; complex-step agreement 3.6e-14 |
| H1.3 | Branch-weighted top-k load counters equal the flattened counters exactly (int64). Aux-loss and z-loss gradients in tree form are exact | PROVED. VERIFIED (integers equal; dz < 1e-15 abs) |
| H1.4 | `exact_wsum` importance sums are correctly rounded, so they are bitwise equal for tree, flattened and any sharding order | PROVED. VERIFIED against `Fraction` |
| H1.5 | Non-bitwise attention can flip a top-k decision, so the integer counters change. A bitwise forward is required for exact counters | VERIFIED (adversarial construction) |
| H1.6 | Cost identity: flat - tree = Σ_v (m_v - 1) c_v ≥ 0 for FLOPs, KV bytes and activations. A chain (B = 1) saves exactly 0 | PROVED. VERIFIED by pair counting; numpy wall time within 3% of the model |
| H1.7 | Worst-case rounding bound of the tree backward is ≤ that of the flattened backward | PROVED (standard summation bound) |

## 1. Files

- `/workspace/claude-work/scratch/coord1/alg-h1/h1_engine.py` (244 lines including docstrings) is the production candidate for `impl/h1_shared_prefix_engine.py`. It contains `Tree` (pool, page table `idx`, `off`, `w`, `m`, `flatten()`), `radix_tree(seqs)`, `attn_fwd`, `attn_bwd`, `router_stats`, `exact_wsum`, `cost` and `plan` (the guard).
- `/workspace/claude-work/scratch/coord1/alg-h1/h1_model.py` is test support: random trees with 0-length edges and forests, an independent dense two-pass reference, and a tiny two-layer model. Layer 1 is sink attention. Layer 2 is a shared-KV stage that reuses the layer-1 K and V with its own queries, sink and window. A top-k router adds aux and z losses. The same model code runs on the tree and on its flattened chain forest.
- `/workspace/claude-work/scratch/coord1/alg-h1/test_h1_engine.py` holds 26 pytest tests. They take 3.0 s with `OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 python -m pytest -q test_h1_engine.py` and all pass.
- `/workspace/claude-work/scratch/coord1/alg-h1/h1_measure.py` reports measured error levels, mutation checks and the counterexample statistics.
- `/workspace/claude-work/scratch/coord1/alg-h1/h1_cost_tables.py` prints the cost tables in §5.
- `/workspace/claude-work/scratch/coord1/alg-h1/h1_bench.py` measures numpy wall time for tree vs flattened (§5.4).

## 2. Setting and notation

Nodes v = 0..n-1 have `parent[v] < v` (or -1; a forest is allowed) and `lens[v] = L_v ≥ 0`. `ends[v] = ω_v` is the weight of the sequences that end at v. By default it is 1 at leaves; an internal end means one sequence is a prefix of another. The terms are:

- **Pool.** Each unique token appears once. Node v owns rows `start[v] .. start[v]+L_v-1`.
- **off[v].** The path position of the first token of v.
- **idx[v].** The pool rows of the root-to-v path. This is the page table.
- **w_v.** Σ ω over the subtree of v (loss weight).
- **m_v.** The number of sequences through v (multiplicity, used for cost).
- **Flattened model.** Every sequence π (each v with ω_v ≠ 0) runs independently on the token copies `idx[v]`.

Attention for the query at path position t: K(t) = { j on path(t) : t - W < j ≤ t } (W = ∞ for full causal). The keys are gathered through `idx`, and a window may reach back across any number of short or empty edges.

S_tj = q_t·k_j/√d, lse_t = log(e^s + Σ_{j∈K(t)} e^{S_tj}), p_tj = e^{S_tj - lse_t}, p_t∅ = e^{s - lse_t}, o_t = Σ_j p_tj v_j.

The sink is a key with logit s and value 0; s = -∞ means no sink. The online softmax starts from the sink: m = s, l = 1, acc = 0. Each key block then applies m' = max(m, max S), a = e^{m - m'}, P = e^{S - m'}, l ← a l + Σ P, acc ← a acc + P V. Finally o = acc/l and lse = m + log l.

**Reverse mode** (derived from the softmax Jacobian over the augmented key set {∅} ∪ K(t) with v_∅ = 0):
D_t = ō_t·o_t, dS_tj = p_tj (ō_t·v_j - D_t), q̄_t = Σ_j dS_tj k_j/√d, k̄_j += dS_tj q_t/√d, v̄_j += p_tj ō_t, s̄ = -Σ_t p_t∅ D_t.
For the sink, ∂o_t/∂s = p_t∅(0 - o_t), so s̄ = Σ_t ō_t·(-p_t∅ o_t). In the tree, k̄_j and v̄_j of an ancestor key accumulate over all descendant queries by scatter into the pool.

## 3. Attention: forward bitwise exactness and backward exactness

**Lemma H1.1 (bitwise forward).** **PROVED.** The tree output equals the flattened output bit for bit at every position of every sequence through each node, including lse and the sign of zero, under two assumptions:

- **(A) Aligned blocks.** Both engines process the keys of query t in the absolute-position blocks B_i = [iB_k, (i+1)B_k) ∩ K(t), in increasing i. A block that a batch clips at its own lo or hi bound only removes keys that are masked for t.
- **(R) Row-deterministic kernel.** The state update of one query row on one block is a fixed sequence of IEEE operations. It depends only on that row's inputs (q_t, the active keys and values in ascending order, and its current state), not on other rows or the batch shape. Masked keys are exact no-ops, and a block with no active key leaves the row's state untouched.

Under (A) and (R), the tree output equals the flattened output at every position of every sequence through the node, in any binary format, for any window W ≥ 1, block size B_k, query tile B_q, and sink s ∈ ℝ ∪ {-∞}. The same holds layer by layer, including shared-KV stages.

*Proof.* Use induction over layers, then over the rows of one layer.

1. Path position t of sequence π and pool row u = idx_π[t] have bitwise-equal layer inputs: the induction hypothesis for the previous layer, or equal embeddings at layer 0.
2. q, k and v are per-token deterministic maps, so q_t, and k_j, v_j for every j on the path, are bitwise equal in both engines. The path before t is the same for every π through u.
3. By (A) both engines visit the same non-empty blocks in the same order. Within a block the same keys are active.
4. By (R) each block update performs identical operations on identical operands. The initial state comes from the sink alone and is identical.
5. The final division and log are elementwise. So o_t and lse_t are bitwise equal, and per-token layers (residual, projections, router) keep equality to the next layer. ∎

The reference kernel (`det=True` in `attn_fwd`) satisfies (R) as follows:

- Scores are sequential d-loops of elementwise multiply and add (no FMA contraction in numpy ufuncs).
- `max` is exact.
- Row sums are sequential. Masked P entries are exact +0 and partial sums are ≥ +0.
- P·V is sequential with masked keys skipped by `where`, which also preserves -0.
- Inactive rows use a = 1, and `where` keeps their state.

(R) also assumes elementwise `exp` and `log` are value-deterministic, regardless of array length or offset. That holds for numpy's SIMD loops on this box and is exercised by the tests, which use different batch shapes in the two engines.

**VERIFIED NUMERICALLY.** `test_forward_tree_bitwise_equals_flattened` compares uint views and finds 0 mismatches over:

- 8 trees: 6 random with 0-length edges, including 2 forests; a hand-made tree whose window reaches back across edges of length 0, 1, 0, 1; and a 4-branch star.
- W ∈ {∞, 1, 2, 3, 5, 40}. 40 exceeds every path length, so it also tests W larger than the path.
- (B_k, B_q tree, B_q flat) ∈ {(1, 2, 5), (4, 3, 64), (7, 1, 4)}.
- s ∈ {0.5, -∞}.
- Inputs in binary32 and bf16 (`rn_1_8_7`). With amp = 40 the logits are about 1e3, so most p underflow to 0.

Against the independent dense reference in binary64, the error is ≤ 1e-14 for o and ≤ 1e-13 for lse (`test_forward_matches_dense_reference_f64`).

**H1.1' (necessity).** **VERIFIED** (`h1_measure.py`, seed 2):

- **Segment blocking.** Blocks restart at every tree edge, which is the natural naive tree loop. With B_k = 7, 1849 of 18192 output entries differ from the aligned flattened run, with max relative difference 2.0e-7. A deterministic 4-branch counterexample is in `test_segment_blocking_is_not_bitwise`.
- **BLAS-GEMM kernel.** The kernel is aligned but not row-deterministic (`det=False`, OpenBLAS sgemm with different M and K shapes). 968 entries differ.

Exactness therefore needs both conditions; algebraic equivalence is not enough.

**Theorem H1.2 (tree backward = flattened gradient).** **PROVED.** Let the flattened loss be L_flat(θ, X) = Σ_π Σ_i ℓ_{π,i}(Y_{π,i}) + R(Σ_π ω_π Σ_i g(Y_{π,i})). Here Y_π = Φ_π(θ, X_π) is any causal stack of per-token maps and (shared-KV, sink, windowed) attention over the sequence. The ℓ_{π,i} may depend on π; for example, the next-token target of the last token of a node differs per child. R is a global term such as the router aux loss. Define the duplication map D: X ↦ (X_{idx_π[i]})_{π,i}.

Then ∇_X L_flat(θ, D X) = D* ∇L_flat (sum over copies) and ∇_θ is equal. Both are what reverse mode on the tree DAG computes when it receives these cotangents:

- **Output cotangent.** Ȳ_u = Σ_{(π,i): idx_π[i] = u} ∇ℓ_{π,i} (path-summed) plus the R-part with weight w_{node(u)}.
- **Branch-weighted loss.** For ℓ_{π,i} = ω_π ℓ_i this reduces to Ȳ_u = w_{node(u)} ∇ℓ_u.

*Proof.* By causality, Φ_π(θ, DX)_i depends only on the path prefix up to position i. That prefix is the same for all π through u, so Φ_π(θ, DX)_i = Y_u (Lemma H1.1, which holds in exact arithmetic without (A) or (R)). Hence L_flat(θ, DX) = L_tree(θ, X) := Σ_π Σ_i ℓ_{π,i}(Y_{idx_π[i]}) + R(Σ_u w_{node(u)} g(Y_u)) as an identity in (θ, X).

The chain rule gives ∇_X(L_flat∘D) = D*∇L_flat. L_tree is computed by the tree DAG, in which pool token u's k and v feed every descendant query. Reverse mode on this DAG is `attn_bwd` with scatter-add into the pool, and its seed is the cotangent above. Attention backward is linear in ō, so Σ_copies contrib(ō_copy) = contrib(Σ ō_copy). That is why one tree backward with summed cotangents replaces the per-copy backwards. ∎

**VERIFIED NUMERICALLY** (`test_backward_tree_equals_flattened_f64`, `h1_measure.py`, binary64). The test uses the two-layer shared-KV model with per-copy random linear loss coefficients (path-dependent cotangents), a branch-weighted quadratic term, and router aux and z losses. It covers 3 configurations ((W1, W2) ∈ {(∞, ∞), (4, 2), (1, 40)}, k ∈ {2, 4}) on 4 trees.

- Gradients w.r.t. X, Wq1, Wk, Wv, Wo1, Wq2, Wo2, Wr, s1 and s2: worst max|tree - flat| / max|flat| is 3.9e-15.
- Loss: relative error 1.3e-15.
- Complex step (h = 1e-30, random direction over all inputs and parameters, including the sink logits): relative error 3.6e-14 (`test_complex_step_directional_derivative`).

Mutation checks:

- Dropping the w weighting in dO gives a dK error of 1.0 (instead of 4.4e-16).
- Unweighted counters give [5 6 8 3 1 7 2 6] instead of [9 12 14 3 1 13 2 12].

**H1.7 (rounding).** **PROVED**, worst-case. For an ancestor key j, the flattened engine sums n_f = Σ_t m_t per-copy terms; the tree sums n_t ≤ n_f terms, each computed from fl(w ō_t). Standard recursive-summation bounds give:

- tree: |k̄_tree - k̄| ≤ γ_{n_t + c} Σ_t w_t |x_t|
- flattened: |k̄_flat - k̄| ≤ γ_{n_f + c} Σ_t w_t |x_t|

Here c is the per-term operation count (about d + 3) and γ_n = nu/(1 - nu). The tree bound is never larger. This is a worst-case statement, not a claim about every instance. The forward adds zero error relative to the flattened model (H1.1).

## 4. Router: branch-weighted top-k counters, aux loss and exact gradient

Per pool token: logits z_t ∈ ℝ^E, π_t = softmax(z_t), and topk(t) by stable argsort of -z, so ties go to the lower expert index. The token weight is w_t = w_{node(t)}. The statistics are:

- c_e = Σ_t w_t [e ∈ topk(t)] (int64 when the weights are integral)
- I_e = Σ_t w_t π_te
- N = Σ_t w_t (the flattened token count)
- f_e = c_e/(kN), so Σ f = 1
- P_e = I_e/N
- aux = E Σ_e f_e P_e (equals 1 at perfect balance)
- zloss = Σ_t w_t lse(z_t)²/N

The flattened model would compute the same sums with each node token repeated w times.

**Gradient** (f held constant, since top-k is piecewise constant; this is the standard straight-through convention):
∂aux/∂z_tj = (E w_t/N) π_tj (f_j - ⟨π_t, f⟩) and ∂zloss/∂z_tj = (2 w_t/N) lse_t π_tj.
*Derivation:* ∂aux/∂π_te = E f_e w_t/N and ∂π_te/∂z_tj = π_te(δ_ej - π_tj). Summing over e gives the first formula. The second follows from d lse = π.

**H1.3.** **PROVED.** The tree and flattened logits are identical, and top-k is a function of the logits only. The tree counter equals the flattened counter because Σ_π ω_π Σ_{i∈π} [·] = Σ_u w_{node(u)} [·], an integer identity. The gradient is the tree-form instance of H1.2.

**VERIFIED** (`test_router_counters_exact`):

- k ∈ {2, 4, 8}, E = 16, with exact ties injected.
- Counters are equal int64, and Σ c = k·N.
- Importance differs by < 1e-13·N.
- Loss differs by < 1e-13.
- Tree dz equals the scatter of flattened dz to < 1e-15 abs.
- The complex-step check of dz agrees to < 1e-13 (`test_router_gradient_finite_difference`).

**H1.4 (exact importance sums).** **PROVED.** `exact_wsum` applies a Veltkamp split (factor 2^27 + 1): x = hi + lo with 26-bit hi and lo. For integral |w| ≤ 2^26 and x = 0 or normal with |x| < 2^996, w·hi and w·lo are exact binary64 products. `math.fsum` then returns the correctly rounded value of the exact real Σ_t w_t π_te. That real number is the same for tree, flattened or any shard partition and order, so the results are bitwise equal. This gives reproducible importance counters across data-parallel and context-parallel layouts. Caveat: softmax probabilities that underflow to subnormal (logit gap > ~708) fall outside the exactness hypothesis. **VERIFIED** against `fractions.Fraction` (`test_exact_wsum_is_correctly_rounded`) and bitwise tree == flat in `test_router_counters_exact`.

**H1.5 (discrete routing amplifies ulps).** **VERIFIED** (`test_nonbitwise_attention_can_flip_router_counts`).

1. Run the segment-blocked forward; the output h differs from the flattened run by ulps in some rows.
2. Pick the row with the largest difference. Choose a router column u with u·(h_A + h_B) = 0 and u·(h_A - h_B) > 0, so expert 1's logit has opposite signs in the two runs.
3. The integer counters then differ. With the aligned det engine they are equal.

Consequence: "exact counters" require H1.1's bitwise forward, not just 1e-7 agreement. The same applies to any split-KV or merge-based attention variant.

## 5. Cost model, crossover and guard

**H1.6 (identity).** **PROVED.** The work of a query token (attention pairs Σ_{t} min(t+1, W) and per-token linear work) depends only on its path position. The tree does it once; the flattened model does it m_v times. Hence flat - tree = Σ_v (m_v - 1) c_v ≥ 0, with

c_v = c_tok L_v + c_pair [F_W(off_v + L_v) - F_W(off_v)], F_W(n) = Σ_{t<n} min(t+1, W).

The same identity holds for KV-cache bytes and stored activations (∝ tokens): flat/tree = Σ m_v L_v / Σ L_v. A chain (B = 1) gives exactly 0 savings.

**Star (B branches of length L, prefix P).**

- Savings: (B-1)[c_tok P + c_pair F_W(P)].
- KV ratio: B(P+L)/(P+BL).
- For fixed L and P → ∞, the ratio tends to B.

**VERIFIED.** `test_cost_identity_and_guard` checks that the formula equals an explicit count of the (query, key) pairs the engine evaluates, for all test trees and windows.

Model constants, per layer, training fwd+bwd:

- c_pair = 14·H·d_h: 4 fwd (QKᵀ, PV) plus 10 bwd (recompute S, dV, dP, dQ, dK).
- c_tok = 6·params.
- Llama-8B-like layer: D = 4096, H = 32, d_h = 128, n_kv = 8, SwiGLU F = 14336, so params = 218.1M per layer.
- KV in bf16: 4096 B per token per layer.

### 5.1 Speedup flat/tree (FLOPs) / KV-bytes ratio, full causal

L = 256:

| P | B=2 | B=4 | B=8 | B=16 |
|---|---|---|---|---|
| 1024 | 1.66x / 1.67x | 2.48x / 2.50x | 3.29x / 3.33x | 3.94x / 4.00x |
| 2048 | 1.79x / 1.80x | 2.97x / 3.00x | 4.42x / 4.50x | 5.84x / 6.00x |
| 4096 | 1.88x / 1.89x | 3.36x / 3.40x | 5.53x / 5.67x | 8.19x / 8.50x |
| 8192 | 1.93x / 1.94x | 3.62x / 3.67x | 6.43x / 6.60x | 10.50x / 11.00x |
| 16384 | 1.96x / 1.97x | 3.78x / 3.82x | 7.04x / 7.22x | 12.39x / 13.00x |
| 32768 | 1.98x / 1.98x | 3.87x / 3.91x | 7.43x / 7.59x | 13.74x / 14.33x |

L = 2048:

| P | B=2 | B=4 | B=8 | B=16 |
|---|---|---|---|---|
| 1024 | 1.19x / 1.20x | 1.31x / 1.33x | 1.39x / 1.41x | 1.43x / 1.45x |
| 2048 | 1.32x / 1.33x | 1.56x / 1.60x | 1.72x / 1.78x | 1.82x / 1.88x |
| 4096 | 1.47x / 1.50x | 1.92x / 2.00x | 2.27x / 2.40x | 2.50x / 2.67x |
| 8192 | 1.63x / 1.67x | 2.37x / 2.50x | 3.07x / 3.33x | 3.60x / 4.00x |
| 16384 | 1.76x / 1.80x | 2.82x / 3.00x | 4.05x / 4.50x | 5.17x / 6.00x |
| 32768 | 1.85x / 1.89x | 3.20x / 3.40x | 5.07x / 5.67x | 7.14x / 8.50x |

Sliding window W = 4096, L = 1024:

| P | B=2 | B=4 | B=8 | B=16 |
|---|---|---|---|---|
| 1024 | 1.32x / 1.33x | 1.58x / 1.60x | 1.75x / 1.78x | 1.85x / 1.88x |
| 8192 | 1.79x / 1.80x | 2.97x / 3.00x | 4.43x / 4.50x | 5.87x / 6.00x |
| 32768 | 1.94x / 1.94x | 3.66x / 3.67x | 6.59x / 6.60x | 10.97x / 11.00x |

The other rows are in the `h1_cost_tables.py` output.

Absolute numbers per layer for B = 8, L = 1024, full causal:

| P | flat TFLOP | tree TFLOP | attention share (tree) | KV flat MiB | KV tree MiB |
|---|---|---|---|---|---|
| 1024 | 22.40 | 12.81 | 0.06 | 64 | 36 |
| 2048 | 34.33 | 14.72 | 0.09 | 96 | 40 |
| 4096 | 59.62 | 18.73 | 0.14 | 160 | 48 |
| 8192 | 115.97 | 27.45 | 0.22 | 288 | 64 |
| 16384 | 251.76 | 47.80 | 0.33 | 544 | 96 |
| 32768 | 615.70 | 100.02 | 0.46 | 1056 | 160 |

Peak activation workspace has the same ratio as KV (per unique token: q, k, v, o, lse, and in backward dq, dk, dv). The page table is Σ_v ⌈(off_v + L_v)/page⌉ entries.

### 5.2 Window gather (per branch, per layer)

A branch node at off_v = P reads min(W-1, P) ancestor KV rows through the page table. With a paged kernel this costs no extra bytes compared with the flattened model, which reads the same rows contiguously. It only costs extra if the kernel needs a contiguous copy.

With prefix and branches on different devices, the wire traffic per branch is 2·n_kv·d_h·min(W-1, P) scalars forward (K, V halo) and the same backward (dK, dV halo). The prefix owner reduces the B halos.

- W = 512: 2.09M scalars (fwd+bwd) per branch, 2044 KiB halo.
- W = 4096 with P ≥ 4096: 16.8M scalars, 16 MiB.
- Full attention at P = 32768: 134M scalars.

### 5.3 Zero-regression guard (`plan`)

`plan` returns 'tree' only if the PROVED savings exceed `node_overhead_tokens` (default 128) × c_tok × (number of extra kernel segments). Extra segments = tree nodes with tokens minus sequences. Otherwise it returns 'flat' and the flattened code path runs. A chain (B = 1) has savings = 0, so 'flat' is chosen and there is zero regression by construction.

| case | decision | model flat/tree |
|---|---|---|
| B=1, P=1024, L=1024 (chain) | flat | 1.000 |
| B=2, P=16, L=1024 | flat | 1.008 |
| B=2, P=128, L=1024 | tree | 1.057 |
| B=2, P=1024, L=1024 | tree | 1.324 |
| B=16, P=64, L=64 | tree | 1.880 |

Zero regression holds provided the overhead charge upper-bounds the real per-segment overhead, which is a per-system calibration constant. CONJECTURED for real hardware; verified only for numpy below.

### 5.4 Measured (numpy, 1 thread, binary32, d = 64, B_k = B_q = 128, attention fwd+bwd, best of 2)

| case | W | t_flat s | t_tree s | measured | predicted (tile work) | pair ratio |
|---|---|---|---|---|---|---|
| P=1024, B=4, L=256 | full | 0.070 | 0.035 | 2.00x | 1.96x | 1.92x |
| P=2048, B=4, L=256 | full | 0.212 | 0.084 | 2.51x | 2.48x | 2.45x |
| P=2048, B=8, L=128 | 512 | 0.215 | 0.039 | 5.53x | 5.45x | 5.45x |
| B=1 chain, P=1024, L=1024 | full | 0.042 | 0.042 | 1.00x | 1.00x | 1.00x |
| P=16, B=4, L=512 | full | 0.015 | 0.015 | 1.01x | 1.00x | 1.00x |

**VERIFIED NUMERICALLY.** Measured speedups are within 3% of the exact tile-work count. The box is shared, so timings are noisy.

## 6. Porting notes for `impl/h1_shared_prefix_engine.py`

1. **Port as is.** `Tree`, `radix_tree`, `attn_fwd`, `attn_bwd`, `router_stats`, `exact_wsum`, `cost` and `plan` are self-contained (numpy and math only). Keep `det=True` for bitwise tests. `det=False` (GEMM) is for speed and value-level tests.
2. **Cotangent contract.** `attn_bwd` and `router_stats` expect path-summed or branch-weighted inputs. For LM loss, the last token of a node receives Σ_children w_c ∇CE(target = first token of c) + ω_v ∇CE(end target). Uniform w·∇ℓ is wrong at branch points.
3. **GPU kernel conditions for bitwise exactness (H1.1).**
   - Key tile = KV page aligned to absolute path positions. This follows automatically if the shared prefix's partial last page is copy-on-write duplicated into each branch, as block-aligned prefix caching does.
   - Fixed MMA tile shapes.
   - No split-KV, or splits at fixed absolute positions with a fixed merge order.
4. **Batched-prefix schedule (Hydragen-style inter-branch batching).** Stack all descendant queries against the shared prefix key tiles, and carry the per-row online state (m, l, acc) into each branch. This keeps bitwise equality if the stage boundary is at ⌊P/B_k⌋·B_k and the straddling tile is processed per branch. PROVED as a corollary of H1.1, since only the batching changes, not any row's op sequence. Not implemented or tested here (see F1).
5. **Prior art** (from memory, not re-checked in this session): RadixAttention/SGLang (radix-tree KV reuse, inference); Hydragen and FlashInfer cascade attention (prefix/suffix decomposition merged by LSE, which is exact in ℝ but not bitwise); ChunkAttention; block-aligned prefix caching in vLLM; batch-invariant kernel work (fixed split size for split-KV) on inference nondeterminism. The new points here are the training-side exact backward with path-summed cotangents (H1.2), the bitwise alignment conditions with counterexamples, and the routing-flip consequence.

## 7. Follow-up problems for FRONTIER_QUEUE

- **F1 (batched-prefix bitwise schedule).** Implement the §6.4 schedule. Prove and verify bitwise equality under the straddling-tile rule. Quantify the arithmetic-intensity gain: prefix KV is read once for B·L queries instead of B times, which saves (B-1)·P·4 KiB per layer of HBM reads. Find the crossover against the per-node schedule.
- **F2 (unified boundary state).** Combine with A2 (SSM state) and A3 (conv window K-1). Define one node-boundary state (conv window, SSM state H, attention page-table pointer and halo) and one tree engine for hybrid Mamba/attention stacks. Prove minimality of the combined state, and that the prefix cotangent is the sum over children of the boundary costates.
- **F3 (bitwise backward).** CONJECTURE: with an order-independent exact accumulator for k̄ and v̄ of prefix keys (fsum/Kulisch-style, as in H1.4), the tree backward is bitwise equal to the correctly rounded flattened gradient for every tree and sharding. Open: the overhead model versus binary32 atomics.
- **F4 (flip probability).** Bound P(top-k flip) for a non-bitwise forward with relative perturbation δ ≈ ulp in terms of the density of the k-th/(k+1)-th logit gap at 0. Measure on realistic router logits to decide when the flip-free guarantee matters.
