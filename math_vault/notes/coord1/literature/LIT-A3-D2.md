# LIT-A3-D2 — literature check for coord1 wave 2 (A3 short dynamic convolutions, D2 top-K teacher + tail)

Scout: `lit-w2` (coord1). Fetch date of every FETCHED item: 2026-12-03. Scope: only items that cite, prove,
refute or sharpen the claims in `notes/coord1/BRIEF_WAVE2.md` §1–§2. Local copies of everything fetched:
`scratch/coord1/lit-w2/dl/<name>/page.{html,txt}`. Own sanity scripts: `scratch/coord1/lit-w2/chk/`.

## 0. Flags

| Flag | Meaning |
|---|---|
| FETCHED | I read the source text this session. Text in "double quotes" is verbatim. |
| CODE-READ | Source code fetched and read (main/master branch as served by raw.githubusercontent.com on the fetch date; no commit hash recorded unless given). Not executed (no GPU here). |
| FETCHED-ABS | Only the abstract / landing page was read. |
| SEARCH | Seen only in a search-engine summary; not opened. Unverified. |
| RECALLED | From memory, unverified this session. |
| OWN-PROVED / OWN-CHECKED / OWN-CONJECTURED | My own remark: short proof given here (not machine-checked) / float sanity check with stated script, seed and numbers (not a theorem test) / untested. |

Bibliographic data (titles, authors, arXiv ids, submission dates) were read from the fetched arXiv abstract pages.

---

## 1. Summary (read this first)

**A3 — novelty is mostly in the proofs, the short-edge case and the dynamic-filter variants, not in the formulas.**

1. **Static conv with boundary states, segment masks and recompute-in-backward is production code** (Dao-AILab
   `causal-conv1d`, CODE-READ): backward stores only `x, weight, bias, seq_idx, initial_states` and recomputes the
   pre-activation; `dinitial_states` and `dfinal_states` are exact K−1-vector cotangents; when `seqlen < K−1` the final
   state contains part of the initial state and its cotangent is passed straight through. Widths are restricted to
   **K ∈ {2,3,4}** (K = 5 from the brief is unsupported). The `seq_idx` mask is the brief's `[σ_t = σ_{t−k}]` equality
   mask. (§2.1)
2. **Possible adjoint mismatch in causal-conv1d (CODE-READ, unexecuted):** the forward sets the output to 0 at padding
   tokens (`seq_idx < 0`), but the channel-last backward does not mask those positions in `dx`, `dweight` or `dbias`.
   It is the exact adjoint only if the incoming `dout` is 0 there. (§2.1, follow-up Q1)
3. **Branched prefixes are published engineering practice, without proofs.** *Tree Training* (arXiv:2511.00413) prepends
   the parent's last K−1 tokens. *HARTS* (arXiv:2608.28158) gathers "the most recent w−1 projected activations from its
   true ancestors". It also has an "indexed-gather backward [that] accumulates all reader gradients". Neither paper states
   or proves what happens when a parent edge is shorter than K−1, and neither gives a minimality result or a cost model.
   STree (arXiv:2505.14969) code has `tree_mask_conv1d`, an inference-only forward that gathers the ancestor indices for
   each tree node and fills the rest of the window from the pre-tree conv state, shifted by the path length. This is the
   only explicit multi-level short-edge construction I found. It has no backward. (§2.3)
4. **Dynamic (input-dependent) short convolutions are a 2026 topic with fused kernels but no state/CP theory.**
   Sieberling–Runwal–Panda–Kim (arXiv:2606.03825) use low-rank or head-wise filter generators, W ∈ {3,4,5}, and fused
   Triton kernels that "never" write the B×T×D×W filters to HBM. fla's `DynamicShortConvolution` (CODE-READ) stores
   `x, z (T×R), w2, b` and recomputes the filters inside the backward kernels. It raises an error under context
   parallelism and keeps a W-row cache, which is one row more than the minimal K−1. I found no published workspace
   analysis, no prefix/tree treatment and no minimality statement for dynamic filters. (§2.4)
5. **Context parallelism: both designs exist in code.** fla's halo design sends K−1 rows forward and K−1 cotangent rows
   backward, with a per-segment `valid_len`. It **requires ≥ W−1 tokens per rank**, so it has no multi-hop halo, and it
   does not support initial/final states under CP. Megatron's Mamba CP instead uses all-to-all to switch to channel
   sharding, which needs no halo because the conv is depthwise. (§2.5)

**D2 — the (K+1)-bucket loss and the student-shaped tail are published; the capped-simplex and precision results are not.**

6. **The (K+1)-bucket ("ghost token", "tail token", "bucket loss") is published at least six times (2025–2026).** Its
   gradient on tail logits equals full-KD towards the student-shaped target `ε p_j / p_tail`. Anshumann et al. 2025
   derive exactly this (App. A.5). The chain-rule split `KL = KL^{K+1} + ε·KL(tail-normalised)` is Eq. (2) of Dasgupta et
   al. 2026. The uniform tail is "label smoothing" in Anshumann et al. and underperformed there. Cite these. Do not
   present the student-shaped tail or the (K+1)-bucket as new. (§3.1–3.2)
7. **Not found anywhere:** the capped-simplex feasible set (cap `c = min_I q_i`, floor `ℓ` from a teacher softcap); the
   exact range `[min_Q, max_Q]` of `D_f(p‖q)`; gradient-bias bounds in terms of ε; a reverse-KL bound using a floor `ℓ`;
   and any treatment of the case where the cap makes the student-shaped tail infeasible. (§4)
8. **OWN-PROVED + OWN-CHECKED: the cap case is still f-universal.** Over `Q = {ℓ ≤ q_j ≤ c, Σ q_j = ε}`, the minimiser
   of `D_f(p‖q)` is the clipped proportional tail `q̂_j = clip(t·p_j, ℓ, c)`, with `t` fixed by the sum constraint. It
   is the same for every strictly convex differentiable f. Its value is `≥ D_f^{K+1}`, with equality iff no clip is
   active. On 40 random instances × 5 divergences it matched SLSQP to within 5e-9. (§3.5)
9. **Precision: every implementation I read computes the tail as `1 − Σ`.** Anshumann et al. (ghost token), Prasanna et
   al. (bucket loss) and DistillKit (`log1p(-sum)`) all do. In DistillKit, `clamp(max=1-1e-8)` rounds to 1.0 in float32,
   so it gives no protection: a teacher top-K sum that rounds to 1 gives `0·(−inf) = NaN` (OWN-CHECKED as a numpy float32
   emulation). Sending `log Z_q` and using `log1mexp` **does not help**: on a float32 test it returned ε = 0 for ε ≲ 1e-6.
   Direct `Z_tail` accumulation kept the relative error ≤ 2.1e-6 down to ε = 7.9e-11. (§3.6)

---

## 2. A3 findings

### 2.1 Dao-AILab `causal-conv1d` (CODE-READ: `causal_conv1d/causal_conv1d_interface.py`, `csrc/causal_conv1d_{fwd,bwd}.cu`, `csrc/causal_conv1d.cpp`, `causal_conv1d/causal_conv1d_varlen.py`, README)

- **What is stored / recomputed.** The autograd function saves `x, weight, bias, seq_idx, initial_states` and nothing
  else. Both backward kernels contain the comment "Recompute the output" and recompute the pre-activation `v_t` from `x`
  for the SiLU derivative. The derivative is computed as `dout·σ(v)(1 + v(1−σ(v)))`. The pre-activation is never stored.
- **Width restriction.** `TORCH_CHECK(width >= 2 && width <= 4, "causal_conv1d only supports width between 2 and 4")`
  appears in both forward and backward. The README says "Kernel size 2, 3, 4." **K = 5 (brief) is not covered.**
- **Layout.** `seq_idx`, `initial_states` and `final_states` are "only supported for channel last layout". Channel-last
  also requires `dim % 8 == 0`. With `seq_idx` set, `return_final_states` is asserted off ("If seq_idx is not None, we
  don't return final_states_out"). `initial_states` together with `seq_idx` is allowed. The initial state is assigned the
  first segment's id: `initial_state_seq_idx = initial_states == nullptr ? -1 : seq_idx[0]`.
- **Segment mask.** The tap is included iff `seq_idx_thread[i + w] == seq_idx_cur`, i.e. the brief's `[σ_t = σ_{t−k}]`.
  OWN-REMARK: this is an equality test, not a "same contiguous run" test. If ids repeat non-contiguously, a segment
  shorter than K−1 between two runs with the same id lets taps leak across it. Ids built from `cu_seqlens` are
  increasing, so this is safe in practice. The `−1` padding runs are an instance of repeated ids.
- **Boundary cotangents (channel-last backward).** `dx[t] += dfinal_states[t − (T − K + 1)]` for the last K−1
  positions. `dinitial_states[i]` collects the `w`-taps that reach into the state, masked by segment. It also gets
  `+= dfinal_states[i − T]` for `i ≥ T`, the short-sequence pass-through when `T < K−1`. The forward writes
  `final_states` from the shared-memory window that already contains the initial state, so for `T < K−1` the final
  state is the shift-register composition. The Python reference does the same:
  `final_states = F.pad(cat(initial_states, x), (K−1−len, 0))`.
- **Chunk halo inside the kernel.** Channel-last backward chunks are L = 64 (seqlen ≤ 128) or 128 tokens. Each chunk
  loads K−1 extra rows of `x` on the left, K−1 rows of `dout` on the right, and, with SiLU, K−1 more rows of `x` on the
  right. These are needed to recompute the K−1 right-neighbour pre-activations. OWN-REMARK: so with fused SiLU the
  backward halo is 2(K−1) input rows plus (K−1) `dout` rows per chunk, with (K−1)/L redundant recompute. A context-parallel
  design that sends `dv` (post-SiLU-derivative) cotangents instead needs only K−1 rows (fla does this, §2.5).
- **Weight-gradient workspace.** `dweight` and `dbias` are accumulated in fp32, either by `atomicAdd` or, in
  deterministic mode, as per-(batch, L-chunk, channel, tap) fp32 partials reduced afterwards: B·⌈T/L⌉·D·K floats.
- **CODE-READ hazard (Q1): padding positions.** The forward has "For padding tokens (seq_idx < 0), we skip the
  computation and set the output to 0". The backward never tests `seq_idx_cur < 0`. Padding `dout` enters `dbias`, the
  SiLU recompute (which includes the bias the forward skipped), and `dx`/`dweight` through taps whose ids are also −1.
  The Python reference uses `masked_fill`, whose autograd gives a zero gradient there. So kernel and reference differ
  whenever `dout ≠ 0` on padding. Harmless when the loss and downstream ops give zero cotangent on padding. Not executed.
- **Decode update.** `causal_conv1d_update(x, conv_state, ...)` takes `conv_state` with `state_len >= width - 1`. It has
  an optional circular-buffer mode (`cache_seqlens`) and `conv_state_indices` for continuous batching.
  `causal_conv1d_varlen_states` extracts the last `state_len` rows per packed sequence and sets to zero any row that
  "belong[s] to a different sequence" (segment-masked boundary state). It is forward-only.
- NVIDIA cuDNN frontend docs (SEARCH only): they mirror these state semantics for width 4 and say `seq_idx` "remains
  reserved".

### 2.2 Mamba / Mamba-2 conv state; fused conv+scan (CODE-READ: `state-spaces/mamba` `mamba_ssm/modules/mamba2.py`, `mamba_ssm/ops/triton/ssd_combined.py`)

- **Fused training path ignores the conv initial state.** `MambaSplitConv1dScanCombinedFn` calls
  `causal_conv1d_fwd_function(xBC, w, b, seq_idx, None, None, silu)`, so the conv initial and final states are `None`.
  The SSM `initial_states`/`dfinal_states` are supported. A combined boundary state (conv window + SSM state, brief A3(v))
  is therefore **not available in the fused path**. The backward saves the pre-conv `zxbcdt` and recomputes the conv
  ("# Recompute x, B, C") before calling `causal_conv1d_bwd_function`.
- **Cache size.** `allocate_inference_cache` allocates `conv_state` with `d_conv` = W rows. `step` does `roll(-1)`, then
  `conv_state[:, :, -1] = xBC`, then sums over all W rows, so the oldest row is dead before each step. The informative
  state is W−1 rows. Marconi (§2.3) also counts the conv state as "in_channels · conv_kernel · 2 bytes" (W, not W−1).
  OWN-REMARK: the brief's minimal K−1 is one row less than what these implementations store.
- **Prefill.** Prefill writes `conv_state.copy_(F.pad(xBC_t, (d_conv - len, 0)))`, i.e. it zero-pads when `len < W`.
  That is correct only from an empty state. The reference module does not support multi-token continuation from a cached
  conv state (`seqlen_offset > 0` → single-token `step`). STree had to patch exactly this (§2.3).

### 2.3 Prefix caching, tree decoding, tree training

- **Marconi** (Pan et al., arXiv:2411.19379, MLSys 2025; FETCHED). This is admission and eviction for hybrid-model prefix
  caches. SSM states are "all or nothing" because hits only occur on exact matches. It counts conv states as 6.1% of the
  state size for its 7B hybrid. It does not discuss conv windows across edges.
- **SGLang** (PyTorch blog "Hybrid models meet SGLang", FETCHED): "a Mamba pool for linear layers storing conv and
  temporal states"; it forks a state checkpoint at insert and copies at match. A unified radix cache is described in the
  lmsys blog of 2026-08-11 (FETCHED, conv not discussed). **vLLM** (design doc + blog, FETCHED): "Mamba state cached at
  block boundaries"; a Mamba page holds "the convolution state (Conv) and the state-space model state (SSM)". All of these
  snapshot the running conv window, so composition across short edges is implicit. None of them states it.
- **STree** (Wu, Qin, Wong, Soatto, arXiv:2505.14969, NeurIPS 2025; paper FETCHED, code CODE-READ at
  `wyc1997/stree` master `b9a0c24`). The paper never mentions the conv layer. The code has
  `mamba_ssm/ops/triton/tree_scan.py::tree_mask_conv1d` and `mask_index_gather`. For each tree node it gathers the last
  `state_len` ancestor indices from the tree mask. Window slots not covered by tree ancestors are read from the pre-tree
  `conv_state` at offset `state_idx + valid_len`, i.e. the old state shifted by the in-tree path length.
  `causal_conv1d_varlen.py` has the comment "if X is shorter [than] conv_state, We will fill left side of the conv_state
  not by 0, but by old conv_state shifted by the length of X". This is the single-edge shift composition, applied to a
  token tree whose edges all have length 1. Forward/inference only, no segment masks, static filter.
- **Tree Training** (Wang, Wang, Cui et al., arXiv:2511.00413, v4; FETCHED §3.1 "SSM Layers (GDN)"). Quote: "each chunk
  c uses ctx_{π(c)} —the last K_conv−1 output tokens of its parent chunk π(c), saved after processing the parent—as its
  left context: y_c = Conv([ctx_{π(c)}; x_c])_{[K_conv−1:]}". The figure caption says "the stored last K_conv−1 effective
  tokens of the parent". For the SSM state: "Sibling chunks share the same parent state tensor, so autograd accumulates
  their gradients there automatically". Gap: it does not say what ctx is when the parent node has fewer than K−1 tokens.
  The word "effective" suggests a recursively composed state, but no rule is given.
- **HARTS** (Meng, Bao, Liu, Zhu, Wang, Li, Pan, arXiv:2608.28158, 28 Aug 2026; FETCHED App. C.3). Quote: "A causal
  convolution of width w cannot treat neighboring packed sequences as history. Each independent sequence receives a
  temporary view of the most recent w−1 projected activations from its true ancestors. Segment identifiers prevent
  convolution windows from crossing sequences, and each compact token retains one post-convolution result. Replay
  gathers these results without reconvolving them; indexed-gather backward accumulates all reader gradients into the
  original projection/convolution graph." This is brief A3(iv) for static convs (KDA layers), as a systems contract. It
  has no proof, no minimality, no cost model, and no dynamic filters.
- **AReaL-DTA** (arXiv:2602.00482, FETCHED): prefix-tree RL rollouts traversed one root-to-leaf path at a time. "conv"
  does not occur.
- **Beam search with a K−1 window** (fairseq `DynamicconvLayer`, CODE-READ). The incremental buffer stores
  `x_unfold[..., -kernel_size + 1:]` (K−1 rows, minimal). `reorder_incremental_state` forks it with `index_select` over
  beams. This is an old example of branching a conv state.
- **fla short-sequence pass-through** (CODE-READ, `fla/modules/causal_conv1d/ops.py::compute_dh0_kernel`). Comment:
  "short sequences retain initial_state[:, i_w] in final_state[:, i_w - seq_len], so that slot's gradient passes straight
  through."

### 2.4 Dynamic / lightweight / static short convolutions

- **Wu et al. 2019**, "Pay Less Attention with Lightweight and Dynamic Convolutions" (arXiv:1901.10430, FETCHED-ABS):
  "We predict separate convolution kernels based solely on the current time-step". Lightweight conv uses
  softmax-normalised taps and channel-group weight sharing (RECALLED for the details; consistent with the fairseq code).
- **fairseq `dynamicconv_layer`** (CODE-READ). Training materialises the weights `weight_linear(x).view(T, B, H, K)`
  (optional softmax over K) and the CUDA autograd function saves `[x, weights]`. Filters are shared over R = C/H channels
  per head. In incremental mode the filters are computed from a separate `query` stream, which is the brief's variant
  "w_t depends on a separate input stream e_t".
- **Sieberling, Runwal, Panda, Kim, "Dynamic Short Convolutions Improve Transformers"** (arXiv:2606.03825; FETCHED).
  Eq. (2): `y_t = Σ_{k=0}^{W−1} w^{(t)}_k ⊙ x_{t−k}`, with "typically W ∈ {3,4,5}". Two parameterisations: low-rank R,
  and head-wise ("broadcasting each weight across a head of size H"). The generator has a bias, so the filters "are
  affine transformations of the input". On the fused kernel: "Rather than reading the materialized B×T×D×W dynamic
  convolution weights, the kernel reads the B×T×R low-rank inputs z and the R×(D·W) second projection U, generates the
  dynamic weights zU on-chip and immediately applies the convolution. The dynamic weights are never written to HBM". The
  paper reports 1.8–3.9× over torch.compile for fwd+bwd, and 22–25% end-to-end throughput loss for the all-linear
  variant. It has nothing on inference caches, packed segments, prefixes or CP. Code: github.com/OliverSieberling/dynamic-conv1d
  (not read).
- **fla `DynamicShortConvolution` / `dynamic_conv1d`** (CODE-READ, `fla/modules/dynamic_conv/{ops,naive}.py`).
  - Generator: `z_t = φ(W1 h_t)`, `w_t = reshape(W2 z_t + b, [D, W])`, with R ∈ [16, 128] enforced. h defaults to x
    (separate conditioning stream allowed).
  - Saved for backward: `x, z, w2, b, residual, initial_state` (z is T×R). The filters are recomputed inside the `dx`,
    `dz` and `dw2` kernels and never stored.
  - Workspace: an fp32 `dy_act` (T×D) when the output activation is on, and fp32 `dw2` partials of size
    `B·⌈T/256⌉ × D·W × R` plus `db` partials of size `B·⌈T/256⌉ × D·W`, reduced at the end.
  - The `dht` cotangent is added to the last W positions, with a COMPUTE_DH0 variant for the initial state.
  - Cache is `[N, D, W]` ("ordered oldest to newest") and `state_size = hidden_size * kernel_size`. The oldest slot is
    never read: `p_h0 = initial_state + ... + o_x + W` with `o_x ∈ [−W+1, −1]`, so the cache is one row larger than
    minimal.
  - `raise ValueError('DynamicShortConvolution does not support context parallelism')`.
  - In a grep of `fla/layers/*.py` no layer imports it (fetch date).
- **Static short convs as standard components** (RECALLED unless noted). H3 "shift SSM"; Hyena short explicit filters;
  Zoology/Based; xLSTM. fla `GatedDeltaNet` default `conv_size: int = 4` (CODE-READ). Canon layers (Allen-Zhu,
  arXiv:2512.17351, NeurIPS 2025; and arXiv:2611.24963; SEARCH): "residual causal convolution", K = 4.

### 2.5 Context / sequence parallelism

- **fla `CausalConv1dFunctionCP`** (CODE-READ, `fla/modules/causal_conv1d/cp.py`, `backends/cuda/cp.py`, `ops.py`
  docstring).
  - Forward: "Get tails from previous rank to construct initial_state" (`x_2d[-(W-1):]` via send/recv).
  - Backward: "add next rank's first W-1 token gradients to current rank's last W-1 tokens".
  - The halo is masked to the current sequence: `valid_len = min(W - 1, context.pre_num_conv_tokens)`, with the comment
    that otherwise gradients "leak into unrelated sequences".
  - Constraints: the zigzag layout asserts `part_len >= W - 1`; CUDA CP "requires at least `W - 1` tokens per rank";
    "CP does not support initial or final states".
  - So a single-hop halo only. A shard shorter than K−1 (the CP analogue of a short tree edge) is rejected, not composed.
- **Megatron-LM `MambaContextParallel`** (CODE-READ, `megatron/core/ssm/mamba_context_parallel.py`): "all-to-all"
  context parallel (`_all_to_all_cp2hp` on z, x, B, C, dt). The conv then runs over the full sequence on a slice of
  channels: `F.conv1d(..., groups=self.conv1d_channels())`. No halo is needed because the conv is depthwise. OWN-REMARK:
  for the conv alone, the halo design moves (K−1)·D scalars per boundary in each direction, against ~2·T·D·(P−1)/P per
  rank for the all-to-all. The all-to-all is paid anyway in Megatron because the SSM also runs channel-sharded.

### 2.6 Minimality of the K−1 state (RECALLED)

The minimal realisation of an FIR filter with taps `w_0..w_{K−1}`, `w_{K−1} ≠ 0`, has dimension K−1. Its Hankel matrix
has rank K−1 (Ho–Kalman 1966; Kailath, *Linear Systems*, 1980). H3's "shift SSM" is this realisation as a shift
register. I found nothing published for the input-dependent (bilinear) case. A Jacobian-rank argument is the natural
replacement. OWN-CONJECTURED: for the dynamic filter with `w_{t,K−1}` generically nonzero, the map from
(x_{P−K+2..P}) to future outputs has generic Jacobian rank (K−1)·D.

---

## 3. D2 findings

### 3.1 Top-K bias (the problem is known)

- **Anshumann, Zaidi, Kedia, Ahn, Kwon, Lee, Lee, Lee, "Sparse Logit Sampling: Accelerating Knowledge Distillation in
  LLMs"** (arXiv:2503.16870 v2, ACL 2025; FETCHED).
  - App. A.3: a renormalised top-K teacher has L1 error exactly `2(1 − a)` (a = top-K mass), minimised by choosing the
    top K, "However, note that this gives us a biased estimate".
  - App. A.4: truncated KL `Σ_{i∈K} t_i log(t_i/p_i)` has gradient `(Σ_K t_i) p_j − t_j`, so tail logits are pushed to 0
    and the student becomes overconfident in the top-K.
  - §3.1: the uniform tail ("distribute the residual probability over all the classes equally") is label smoothing; it
    "fixes the calibration error" but "leads to significant degradation".
  - §3.2 + App. A.5: the "ghost token" is the (K+1)-bucket, see §3.2.
  - Unbiased fix: importance-sampled teacher tokens. This is a different oracle (the teacher samples at cache time).
  - It cites Busbridge et al. 2025 (*Distillation scaling laws*) and Zadeh & Schmid 2021 for the same top-K bias (SEARCH
    via this paper only). Shum et al. 2024 stored top-5 and fixed overconfidence with temperature.
- **Gemma 3 Technical Report** (arXiv:2503.19786, FETCHED): "We sample 256 logits per token, weighted by teacher
  probabilities. ... The teacher's target distribution is set to zero probability for non-sampled logits, and
  renormalized."
- **Peng et al., "Pre-training Distillation for Large Language Models: A Design Space Exploration"** (arXiv:2410.16215,
  ACL 2025; SEARCH): top-p 0.95 then top-100 truncation; "no significant difference" across p and k.

### 3.2 The (K+1)-bucket and the student-shaped tail are published

| Source | Form | Tail computed as | Flag |
|---|---|---|---|
| Anshumann et al. 2025, §3.2 + App. A.5 "Ghost Token Backward" | forward KL on K+1 cells | `1 − Σ_{i∈K} p_i` (student), `1 − Σ t_i` (teacher) | FETCHED |
| DistillKit `MissingProbabilityHandling.SYMMETRIC_UNIFORM` (arcee-ai) | forward KL, JSD on K+1 cells ("act as though ... we have a k+1 dimensional distribution") | `log1p(-sum.clamp(eps, 1-eps))` | CODE-READ |
| Dasgupta, Cohn, Baldwin, "Don't Ignore the Tail" (arXiv:2602.20816, Feb 2026) | `KL = D_KL1 + α_K D_KL2`, where `D_KL1` includes "a (K+1)st term" and α_K = teacher tail mass (Eq. 2); then up-weights the tail term by β/mean(α) | needs the full teacher for D_KL2 | FETCHED |
| Prasanna, Tay, Westover, "Distillation for Incrimination and Distillation for Capabilities" (arXiv:2610.11012, Oct 2026), App. D.1 "bucket" loss, K = 20 | `−Σ_k p_k log q_k − (1−s) log(1 − Σ_k q_k)` | `1 − Σ` | FETCHED |
| Huang & Wei, TA-OPD (arXiv:2608.14728, Aug 2026) | reverse KL on top-k + "tail token" (Eq. 4); Props. 1–2: under the renormalised objective tail logits get zero gradient and the tail mass drifts (first-order formula); Prop. 3: gradient of the tail-token loss | (not checked) | FETCHED |
| Yang et al., ResOPD (arXiv:2610.04882, Oct 2026) | coarse (K+1) gradient `g_coarse = h + τ_p μ_B` plus a sampled residual correction (unbiased, needs the teacher log-prob of the sampled token) | `τ = 1 − P` | FETCHED |

- **The student-shaped tail is the ghost-token target, verbatim** (Anshumann et al. A.5). For j ∉ K: "The target
  probability for non top-k tokens is ((1−Σ_{i∈K} t_i)/(1−Σ_{i∈K} p_i)) p_j". Top-K tokens get the full-KD gradient
  `p_j − t_j`. In the brief's notation (teacher q, student p) the target is `ε p_j / p_tail`.
- The chain-rule decomposition KL(q‖p) = KL^{K+1}(q‖p) + ε·KL(q̃_tail‖p̃_tail) is Dasgupta et al. Eq. (2). With
  `q̂_tail ∝ p_tail` the second term vanishes, which gives brief claim (b) for KL in both directions.
- ResOPD App. A.1 proves the bias of three truncated reverse-KL forms (renormalised; scalar-truncated, with boundary term
  `−p_j Σ_{i∈S} p_i(r_i+1)` on omitted logits; stopped-coefficient). It also names "HETS" (Zhang & Ba 2026, EMA-PG) and
  TT-OPD (arXiv:2609.34447) as unbiased sampled-tail estimators.
- Reward-Gated OPD (arXiv:2607.04037, SEARCH summary) uses a reverse-KL top-K + aggregate tail bucket on the student's
  top-K.

### 3.3 Truncated (no-tail) streaming forms

- Ryskulov et al., "Efficient Knowledge Distillation for LLMs: Offline Top-K Logits and a Fused Chunked KL Loss"
  (arXiv:2608.03796, Aug 2026; FETCHED §3.2): K = 100, "we do not renormalise". The loss is
  `L = Σ_S p log p − Σ_S p z + M log Z`, so the per-row summary is the K gathered student logits plus the scalar log Z.
  This is truncated top-K KL (biased per Anshumann A.4), not the bucket.
- verl / VeOmni `chunk_topk_distill_function` (docs FETCHED): fused, never materialises [T, V] student logits. The KL is
  "Σ_k exp(log_p_t,k) · (log_p_t,k − log_q_s,k) on the top-k support" (truncated). `student_mass` and `teacher_mass` are
  reported as detached diagnostics.
- See LIT-A1-A2-D1 §4.5 for StreamKL (arXiv:2606.20005, five-scalar KL monoid) and NVIDIA `flash_kd`. I found no
  published fused kernel that accumulates `Z_tail` directly (complement log-sum-exp with an index mask).

### 3.4 Theory references for (a)–(c)

- **Data processing with equality iff the likelihood ratio is constant on cells** (coarse-graining sufficiency): Liese &
  Vajda, "On Divergences and Informations in Statistics and Information Theory", IEEE TIT 52(10):4394–4412, 2006. The
  bibliographic data is from a dblp search result; the equality theorem number is not verified (RECALLED).
- **"All f simultaneously" ⇔ relative majorization (Blackwell order of dichotomies).** For dichotomies (p, q), the sums
  `Σ q_i f(p_i/q_i)` over all convex f are a complete set of monotones, equivalent to lower Lorenz curve ordering.
  Sources: Renes, arXiv:1510.03695; Buscemi & Gour, arXiv:1607.05735 (SEARCH summaries only). The search did not find a
  statement that a constraint set has a single element minimal for all f at once. §3.5 gives one for the capped simplex.
- **Capped simplex**: Wang & Lu, "Projection onto the capped simplex", arXiv:1503.01002 (FETCHED-ABS), Euclidean
  projection only. Vertices of `{ℓ ≤ q ≤ c, Σq = ε}` have ⌊s⌋ coordinates at c, at most one fractional, the rest at ℓ,
  with s = (ε − nℓ)/(c − ℓ) (standard; RECALLED). A convex function attains its maximum over a polytope at a vertex
  (Rockafellar Cor. 32.3.1; RECALLED).
- **Maximum-entropy completion**: arXiv:2601.03195 (FETCHED) lists "Entropy matching: Find the maximum-entropy
  completion consistent with observed probabilities" and "Tail modeling: Assume a parametric form (e.g., Zipf)" as
  options for top-k APIs. OWN-REMARK: under `{c ≥ q_j ≥ 0, Σ = ε}` the max-entropy completion is the uniform tail, since
  `ε/(M−K) ≤ c` always holds. It coincides with label smoothing.
- **MiniLLM** (reverse KL), **DistiLLM** (skew KL / skew RKL) and DistiLLM-2: RECALLED, all assume full teacher
  distributions. No top-K treatment seen.

### 3.5 OWN-PROVED + OWN-CHECKED: f-universal clipped I-projection (answers brief D2(b) "the cap c can make it infeasible — what then")

Claim. Let `D_f(p‖q) = Σ_j q_j f(p_j/q_j)` with f strictly convex and C¹ on (0,∞), `p_j > 0` (tail of the student),
`Q = {q : ℓ ≤ q_j ≤ c, Σ_j q_j = ε}` nonempty. Then `q̂_j = clip(t p_j, ℓ, c)` minimises `D_f(p‖·)` over Q, with
`t > 0` the unique root of `Σ_j clip(t p_j, ℓ, c) = ε` (t is unique when `nℓ < ε < nc`). The minimiser is the same q̂
for every such f.

Proof sketch. The objective is separable and convex in q. `∂/∂q_j = g(p_j/q_j)` with `g(r) = f(r) − r f'(r)` and
`g'(r) = −r f''(r) < 0`. KKT conditions are sufficient: interior coordinates satisfy `g(p_j/q_j) = μ`, so `p_j/q_j = r*`
(common) and `q_j = p_j/r*`. Coordinates at c need `g(p_j/c) ≤ μ`, i.e. `p_j/r* ≥ c`. Coordinates at ℓ need
`p_j/r* ≤ ℓ`. Hence `q = clip(p/r*, ℓ, c)`. The scale `r*` is fixed by the sum constraint alone, so it does not depend
on f. Consequences:

- `min_Q D_f(p‖q) ≥ D_f^{K+1}` (data processing), with equality iff no clip is active.
- When a clip is active, `D_f(p‖q̂)` is a strictly sharper certified lower bound on `D_f(p‖q_true)` than the bucket
  divergence.
- `min_Q` in brief D2(c) is attained at q̂, not at the uniform tail.

Numerical sanity (OWN-CHECKED): `scratch/coord1/lit-w2/chk/clip_projection_check.py`, numpy/scipy float64,
`default_rng(1)`, 40 random instances with n = 8, 28 of them with the cap active. Five divergences: KL(p‖q), KL(q‖p),
χ², squared Hellinger, JS. Compared to the best of 4 SLSQP starts, infeasible SLSQP exits discarded (11 of 800). Max
`D(p‖q̂) − D(p‖SLSQP)` = 3.6e-12, 1.4e-13, 4.7e-9, 5.2e-15, 9.1e-16 respectively. This is consistent with optimality to
optimiser tolerance. An earlier run without the feasibility filter showed apparent gaps of up to 1.9e-2; all of them
came from SLSQP points violating Σq = ε by up to 7.6e-3.

Caveat for brief D2(a): uniform is minimax only for losses `L(q_tail, q̂)` that are jointly permutation-invariant
(symmetrisation, classical). The quantities that drive training, `D_f(p‖q)` and its x-gradient, depend on the
non-uniform student tail p. For those, the extreme points of Q are q̂ (min) and a capped-simplex vertex (max), not the
uniform tail.

### 3.6 Precision of the tail mass

- **Every implementation read computes the tail by subtraction.** Anshumann A.5 uses `1 − Σ_{i∈K} p_i` and
  `1 − Σ t_i`. Prasanna et al. use `log(1 − Σ q_k)`. DistillKit: `leftover = (1.0 - target_sum).clamp(0, 1)` in
  `get_target_logprobs`, and `torch.log1p(-teacher_prob_sum.clamp(min=eps, max=1 - eps))` with `eps = 1e-8` in
  `sparse_kl_div_inner`. In addition, `get_logprobs` returns both the student's and the teacher's sparse log-probs
  in `out_dtype` (`.to(out_dtype)`, so bf16 if the student logits are bf16). The fp32 sums `Σ exp(logprob)` are then
  formed from bf16-rounded log-probs, so the teacher top-K sum can exceed 1 before the clamp (CODE-READ).
- **DistillKit NaN path (OWN-CHECKED, numpy float32 emulation of the formula, `chk/clamp_check.py`).**
  `float32(1 − 1e-8) == 1.0` is True. If the float32 teacher top-K sum rounds to 1 (true tail < 2^-25 ≈ 2.98e-8), then
  `log_teacher_missing = −inf`, `missing_kl = exp(−inf)·(−inf − ls) = NaN`, and masking by multiplication keeps NaN
  (`NaN·0 = NaN`). That torch rounds the clamp bound identically is RECALLED: the output is stored as float32 either way,
  so the clamped value is 1.0.
- **References.** Mächler, "Accurately Computing log(1 − exp(−|a|))" (Rmpfr vignette 2012; R docs FETCHED: `log1mexp(a)
  = log1p(−exp(−a)) = log(−expm1(−a))` with cutoff log 2). Blanchard, D. J. Higham, N. J. Higham, "Accurate Computation
  of the Log-Sum-Exp and Softmax Functions" (arXiv:1909.03469; IMA J. Numer. Anal. 2021; FETCHED-ABS) give rounding
  analyses of shifted LSE and softmax. Neither addresses complement sums.
- **OWN-CHECKED (`chk/tail_mass_check.py`, float32 numpy, `default_rng(0)`, M = 32768, K = 64).** Teacher tail logits
  N(0,1); head logits gap + 0.5·N(0,1). The reference is float64 with a directly summed tail. Relative error of ε:

| gap | ε_ref | (a) `1 − Σ q_I` | (b) `−expm1(lse(y_I) − log Z)` | (c) `exp(lse(y_tail) − log Z)` |
|---|---|---|---|---|
| 10 | 3.67e-2 | 5.9e-6 | 2.4e-6 | 3.1e-7 |
| 15 | 2.45e-4 | 2.3e-3 | 4.6e-3 | 5.3e-7 |
| 20 | 1.45e-6 | 5.1e-1 | 1.00 (returns 0) | 6.3e-7 |
| 25 | 1.13e-8 | 5.4e+1 | 1.00 | 6.3e-7 |
| 30 | 7.88e-11 | 1.8e+4 | 1.00 | 2.1e-6 |

  OWN-REMARK: (b), which is what an oracle sending only `log Z_q` enables, fails just like (a). `lse(y_I)` and `log Z`
  round to the same float32 number once ε ≲ u32·|log Z|. Only a directly accumulated `Z_tail` (or an oracle that sends
  `log Z_tail` / `log ε`) keeps the relative accuracy. This supports brief D2(f). The precise bound is left to the
  precision analyst.

---

## 4. Not found (gaps; searched, nothing turned up)

A3
- A proof that tree evaluation equals flattened root-to-leaf paths for a conv whose window crosses several edges shorter
  than K−1, with the cotangent of a shared prefix equal to the sum over branches. Tree Training and HARTS state the
  mechanism for one level without proof; STree implements a multi-level forward only.
- Any backward/training treatment of the multi-hop case: a CP shard shorter than K−1 (fla rejects it), or a tree edge
  shorter than K−1 in training.
- Minimality (Hankel/Jacobian rank) of the boundary state for **dynamic** filters. Every implementation read stores W
  rows (Mamba-2, fla static and dynamic), except fairseq and causal-conv1d's `state_len >= width - 1` contract.
- A combined conv-window + SSM-state boundary for the fused Mamba-2 training path (the conv initial state is `None`
  there).
- Any CP, prefix-cache or segment-mask treatment of dynamic short convs (fla explicitly raises under CP; Sieberling et
  al. do not discuss it).
- A K = 5 static kernel in causal-conv1d (widths 2–4 only).

D2
- The capped-simplex feasible set using the top-K property (`q_j ≤ min_I q_i`) and a softcap floor ℓ; the exact range
  `[min_Q, max_Q]` of D_f; the clipped-proportional universality of §3.5.
- Gradient-bias bounds for the bucket/ghost gradient in terms of ε (ℓ1/ℓ2/ℓ∞) and their tightness. Anshumann A.3 gives
  only the L1 error `2(1−a)` of the renormalised *distribution*.
- A reverse-KL bound for the oracle setting using ℓ > 0. The OPD papers instead use a per-sample teacher log-prob, which
  is a stronger oracle.
- A minimality statement for the (K+1)-bucket streaming summary, and a fused kernel that accumulates `Z_tail` directly.
- Any published cancellation analysis or log-space fix for the tail mass in distillation.
- Interaction of temperature with bucketing. DistillKit tempers the bucket as `leftover.pow(alpha)`, which is not
  `Σ_tail q_j^α` (CODE-READ). I found no discussion of this.

---

## 5. Concrete testable follow-up questions

1. **(A3, adjoint and mask semantics.)** Write a float64 NumPy model of the causal-conv1d channel-last backward
   *as coded* (§2.1) and compare it with the exact adjoint of the masked forward (output := 0 where σ_t < 0).
   Conjecture: they agree iff `dout_t = 0` for every t with σ_t < 0. Second conjecture: with the equality mask
   `[σ_t = σ_{t−k}]`, a tap crosses documents iff some id occurs in two runs separated by a run of length < K−1. So
   exactness needs non-decreasing σ or a "same contiguous run" mask. Adversarial input: σ = (0,0,1,0,0) with K = 3 or 4.
2. **(A3, short edges.)** Conjecture: define the node state `S_v = last_{K−1}([S_{parent(v)}; x_v])`, which is STree's
   "shift old state by len(x)" rule. Then (i) for every radix tree with arbitrary edge lengths ≥ 1, tree evaluation equals
   flattened per-path evaluation exactly in float64; (ii) `S̄_parent = Σ_children Shift_{len(x_child)}^T S̄_child` plus
   local taps; (iii) the same recursion gives a multi-hop CP halo for shards shorter than K−1. Test on random trees with
   edge lengths in {1, …, K−1} and depth up to 2K, K ∈ {3,4,5}, static and dynamic filters, with segment masks.
3. **(A3, dynamic-filter workspace.)** Bytes stored between passes per token per layer, three policies: (P1) materialised
   filters K·D (fairseq); (P2) low-rank z, R (fla / Sieberling); (P3) recompute z from h, 0 extra, +2·R·D flops. With
   gradients checked equal to 1e-12 in float64. Crossover conjecture: P2 dominates P1 whenever R < K·D (always in
   practice, R ≤ 128). P3 is worth it only if HBM traffic per token exceeds 2RD/(arith. intensity); give the N-table.
4. **(D2, clipped projection.)** Promote §3.5 to a theorem, with the case `p_j = 0` (q̂_j = ℓ) and non-differentiable f
   (TV) handled by subgradients. Measure how often the cap is active on Zipf-like teachers with `c = min_I q_i` and
   student = perturbed teacher, K ∈ {32, 64, 128}. Report `D_f(p‖q̂) − D_f^{K+1}` as the improvement in the certified
   lower bound.
5. **(D2, precision.)** Conjecture: relative error of ε is ≈ `(1−ε)·γ_K/ε` for (a) and ≈ `u·|log Z|/ε` for (b), while (c)
   stays at ≈ `γ_{M−K}`-type summation error independent of ε. In (1,8,7) storage of teacher log-probs (u8 = 2^-8), (a)
   is useless for ε < ~K·2^-8. Propose that the oracle send `log Z_tail` (one scalar, same wire cost as `log Z_q`).
   Adversarial: the DistillKit NaN at ε < 2^-25.
6. **(D2, temperature.)** For the tempered teacher `q^α / Σ q^α`, the tail sum `T_α = Σ_{j∉I} q_j^α` is not determined
   by (q_I, ε). Conjecture: for α > 1, `T_α ∈ [n·(ε/n)^α (uniform, if ℓ ≤ ε/n ≤ c), max over vertices (⌊s⌋ entries c,
   one fractional, rest ℓ)]` (Schur-convexity); for α < 1 the order reverses. DistillKit's `ε^α` lies outside this
   interval in general. Quantify the resulting distillation-target error.

---

## 6. Source list

Code (CODE-READ):
- Dao-AILab/causal-conv1d: `causal_conv1d/causal_conv1d_interface.py`, `causal_conv1d/causal_conv1d_varlen.py`,
  `csrc/causal_conv1d_fwd.cu`, `csrc/causal_conv1d_bwd.cu`, `csrc/causal_conv1d.cpp`, `README.md`.
- state-spaces/mamba: `mamba_ssm/modules/mamba2.py`, `mamba_ssm/ops/triton/ssd_combined.py`.
- fla-org/flash-linear-attention: `fla/modules/dynamic_conv/{ops,naive,__init__}.py`,
  `fla/modules/causal_conv1d/{ops,cp}.py`, `fla/modules/causal_conv1d/backends/cuda/cp.py`, `fla/layers/gated_deltanet.py`.
- wyc1997/stree (master b9a0c24): `mamba_ssm/ops/triton/tree_scan.py`, `mamba_ssm/ops/triton/causal_conv1d_varlen.py`,
  `mamba_ssm/modules/mamba2.py`.
- facebookresearch/fairseq: `fairseq/modules/dynamicconv_layer/dynamicconv_layer.py`.
- NVIDIA/Megatron-LM: `megatron/core/ssm/mamba_context_parallel.py`.
- arcee-ai/DistillKit: `distillkit/lossfuncs/{kl,common,jsd}.py`.

Papers and docs (FETCHED unless marked):
- arXiv:2411.19379 Marconi; arXiv:2505.14969 STree; arXiv:2511.00413 Tree Training; arXiv:2608.28158 HARTS;
  arXiv:2602.00482 AReaL-DTA; arXiv:2606.03825 Dynamic Short Convolutions; arXiv:1901.10430 Wu et al. (abs).
- PyTorch blog "Hybrid models meet SGLang"; lmsys blog 2026-08-11 unified radix cache; vLLM hybrid KV cache manager
  design doc; PyTorch blog "Hybrid models as first-class citizens in vLLM".
- arXiv:2503.16870 Sparse Logit Sampling; arXiv:2503.19786 Gemma 3; arXiv:2602.20816 Don't Ignore the Tail;
  arXiv:2610.11012 Distillation for Incrimination; arXiv:2601.03195 Sparse KD framework; arXiv:2608.03796 chunked top-K
  KL; VeOmni verl top-k distillation doc; arXiv:2610.04882 ResOPD; arXiv:2608.14728 TA-OPD; arXiv:2609.34447 TT-OPD
  (abs + grep); arXiv:2607.04037 Reward-Gated OPD (abs; formulation from SEARCH).
- arXiv:1909.03469 Blanchard–Higham–Higham (abs); Rmpfr `log1mexp` documentation; arXiv:1503.01002 Wang–Lu (abs).
- A8/H1: state-spaces/mamba `ops/triton/{ssd_chunk_state,ssd_chunk_scan,ssd_state_passing,ssd_bmm,softplus}.py`
  (CODE-READ); vllm-project/vllm `v1/attention/ops/{triton_unified_attention,triton_attention_helpers}.py` (CODE-READ);
  vLLM `merge_attn_states` docs; SGLang hybrid-cache-checkpoints docs, PR #33450, PR #14792; arXiv:2508.10925 gpt-oss
  card; arXiv:2309.17453 StreamingLLM (abs); arXiv:2402.05099 Hydragen (abs); FlashInfer cascade-inference blog
  (all FETCHED).
- SEARCH only: arXiv:2410.16215 (Peng et al.); arXiv:2512.17351 and arXiv:2611.24963 (Canon layers); Liese–Vajda IEEE
  TIT 2006; arXiv:1510.03695, arXiv:1607.05735 (relative majorization); NVIDIA cuDNN causal_conv1d docs.

---

## 7. Addendum A8 — Mamba-2 SSD Triton kernels (CODE-READ: `state-spaces/mamba` main, `mamba_ssm/ops/triton/{ssd_chunk_state,ssd_chunk_scan,ssd_state_passing,ssd_bmm,ssd_combined,softplus}.py`, `mamba_ssm/modules/mamba2.py`)

**Short version.**
- Tiles are autotuned, not fixed. The defaults are chunk_size = 256 and `dt_limit = (0, inf)`.
- dt processing is `clamp(softplus(dt + dt_bias), dt_min, dt_max)` in fp32. In the Triton ≥ 3 build, softplus is computed
  as `log(exp(x)+1)`, which loses relative accuracy for x ≲ −8 and returns 0 for x ≲ −16.6.
- Segment resets in the middle of a chunk are exact. They come from four equality masks against the chunk's last or
  previous token.
- The backward saves no states. It recomputes dt, dA_cumsum, CB, the chunk states and the passed states.

- **Chunk size / tiles.** `Mamba2.__init__(..., chunk_size=256, ...)`.
  - The GEMM-like kernels (`_chunk_state_fwd`, `_chunk_scan_fwd`, `_bmm_chunk_fwd`, `_chunk_scan_bwd_dstates`,
    `_chunk_scan_chunk_state_bwd_dx`, `_chunk_state_bwd_dx`, ...) autotune over
    (BLOCK_SIZE_M, BLOCK_SIZE_N, BLOCK_SIZE_K, stages, warps) ∈ {(128,256,64,3,8), (64,256,32,4,4), (128,128,32,4,4),
    (128,64,32,4,4), (64,128,32,4,4), (128,32,32,4,4), (64,32,32,5,2|4), (32,64,32,5,2|4), (64,64,32,4,2|4)}.
  - `_chunk_scan_fwd` adds (128,64,64) and (64,128,64). Autotune keys are `chunk_size, hdim, dstate[, IS_CAUSAL]`.
  - The 2-D kernels (`*_bwd_db`, `*_bwd_dc`, `*_bwd_dcb`, `ddAcs_*`) use (M,N) ∈ {32,64,128}², 3 stages, 4 warps.
  - `_chunk_cumsum_{fwd,bwd}` autotune only `BLOCK_SIZE_H ∈ {1,…,64}` with `BLOCK_SIZE_CHUNK = next_pow2(chunk_size)`.
    `_state_passing_{fwd,bwd}` autotune `BLOCK_SIZE ∈ {64,…,2048}` over the flattened `hdim·dstate`.
  - In `_chunk_scan_fwd` the C·prev_states product does "1 iteration with larger BLOCK_SIZE_K, up to block size 128"
    over dstate.
- **Shared memory.** No explicit allocation; Triton derives it from tiles × stages. OWN estimate (formula RECALLED):
  `stages·(M·K + K·N)·bytes`, e.g. 3·(128·64 + 64·256)·2 B = 144 KiB for the largest config with bf16 operands. That
  fits H100 (≤ 227 KiB/block) and A100 (≤ 163 KiB); both limits are RECALLED. That the autotuner skips configs raising OutOfResources is RECALLED,
  not verified. HBM workspace kept between kernels:
  - `CB`: (B, nchunks, ngroups, Q, Q) fp32 (`output_dtype=torch.float32`), i.e. T·Q·ngroups·4 bytes, Q = chunk_size.
  - chunk states (B, nchunks, nheads, hdim, dstate) in fp32 (`states_in_fp32=True`).
  - `dt`, `dA_cumsum` (B, nheads, nchunks, Q) fp32.
- **dt processing** (`_chunk_cumsum_fwd_kernel`), verbatim order:
  1. `dt += dt_bias`
  2. `dt = tl.where(dt <= 20.0, softplus(dt), dt)`
  3. `dt = tl.minimum(tl.maximum(dt, dt_min), dt_max)` (comment: "tl.clamp is not available yet")
  4. padding positions are set to 0
  5. `dA = dt * A`, then `dA_cs = tl.cumsum(dA, axis=1)` within the chunk
  Defaults: `dt_limit=(0.0, inf)`. `dt_min=0.001, dt_max=0.1` in the module are only for initialising `dt_bias` via
  `inv_dt = dt + log(−expm1(−dt))`.
- **dt backward** (`_chunk_cumsum_bwd_kernel`): `ddt = ddA·A + ddt_out`, then `ddt = where(clamp_mask, 0, ddt)` with a
  strict-inequality `clamp_mask = (dt < dt_min) | (dt > dt_max)`, then `ddt *= sigmoid(dt_presoftplus)` for pre ≤ 20.
  `ddt_bias` and `dA` are reduced by `atomic_add`, or stored per (batch, chunk) under `DETERMINISTIC_REDUCTION`.
- **Softplus precision (OWN-CHECKED, numpy float32 emulation, `chk/softplus_check.py`; real GPU `tl.math` may differ).**
  `softplus.py`: Triton ≥ 3 uses `tl.math.log(tl.math.exp(dt) + 1)`, Triton < 3 uses `log1p(exp(dt))`. Relative error of
  `log(exp(x)+1)`: 2.3e-5 at x = −8, 4.1e-4 at −10, 8.9e-3 at −12, 5.9e-2 at −16, 1.00 (returns 0) at x ≤ −17. The
  `log1p` form stays ≤ 1.2e-7. In that range the backward still uses `sigmoid(x) ≈ e^x`, so it differs from the
  derivative of the computed forward.
- **seq_idx masking (segment resets mid-chunk).** The chunk grid ignores segment boundaries: in varlen mode, chunks
  straddle sequences. Exactness comes from four masks:
  1. `_bmm_chunk_fwd`: `CB[m,n] = 0` unless `seq_idx_m == seq_idx_n`. The scan relies on this ("we already set cb[i, j] =
     0 for seq_idx[i] != seq_idx[j]").
  2. `_chunk_state_fwd`: token k contributes to the chunk-end state only if `(seq_idx_last >= 0) & (seq_idx_k ==
     seq_idx_last)`, with decay `exp(min(dA_cs_last − dA_cs_k, 0))·dt_k`.
  3. `_state_passing_fwd`: `scale = exp(dA_chunk)` is zeroed if the seq_idx of the chunk's last token differs from that
     of the previous chunk's last token.
  4. `_chunk_scan_fwd`: `scale_m = where(seq_idx_m == seq_idx_prev, exp(dA_cs_m), 0)` for the inter-chunk term.
  CODE-READ caveat: `_state_passing` starts from `seq_idx = 0`, and `dinitial_states` uses `where(seq_idx == 0, …)`. So
  the **initial state belongs to segment id 0**. causal-conv1d instead assigns it to `seq_idx[0]` (§2.1). The two agree
  only when ids start at 0.
- **What the backward recomputes** (`_mamba_chunk_scan_combined_bwd`). Saved: `out` (or `out_x` if z), `x, dt (raw), A,
  B, C, D, z, dt_bias, initial_states, seq_idx`, plus a `dA_cumsum` that is not reused. Recomputed: `_chunk_cumsum_fwd`
  (dt, dA_cumsum), `_bmm_chunk_fwd` (CB), `_chunk_state_fwd` + `_state_passing_fwd` (chunk and passed states), and,
  with z, the gated output via `_chunk_scan_bwd_dz(recompute_output=...)`. Then: `dstates` (`_chunk_scan_bwd_dstates`),
  `_state_passing_bwd` (also `dinitial_states`, `ddA_chunk_cumsum`), fused `dx`
  (`_chunk_scan_chunk_state_bwd_dx`), `dB`, `dC`, `dCB → ddA` via the "stable" kernels, and finally
  `_chunk_cumsum_bwd`. The fused conv+scan variant additionally recomputes the conv (§2.2).
- **Non-aligned state extraction (relevant to H1).** `chunk_state_varlen` reconstructs the exact SSM state at arbitrary
  `cu_seqlens` ends from the global chunk grid plus the partial trailing chunk. SGLang PR #33450 (FETCHED, "Fix wrong SSM
  state cached by the mamba radix cache under extra_buffer", closes #31833) documents the failure mode: indexing the
  per-chunk `h` as if each request had its own chunk grid stores the state at the wrong flat position for non-aligned
  requests. The PR reports "every misaligned one is 100%+ off (up to 143%)". The conv snapshot was taken at the exact
  position, so "the conv and SSM halves of one cache entry were taken at different token counts". Merge status was not
  determined: both "Closed" and "Merged" markers appear on the page.

## 8. Addendum H1 — prefix sharing / tree decoding for hybrid models

**Short version.**
- The attention side is solved and published. Prefix/suffix attention is split and merged through a log-sum-exp
  "attention state" monoid (Hydragen, FlashInfer cascade, vLLM `merge_attn_states`). Sinks enter that monoid as its
  initial element, added exactly once (vLLM code says so explicitly).
- On the recurrent side, engines checkpoint states only at chosen cut points, and non-aligned cut points are a live bug
  source (SGLang #33450).
- Tree-shaped training weights the LM loss by branch count (Tree Training).
- Branch-count-weighted MoE router losses are published as a system design without analysis (HARTS: "Multiplicity
  weights its router z-loss ... Weighted routing probability mass and top-k assignment counts form the load-balancing
  auxiliary loss").

- **Attention sinks.**
  - StreamingLLM (Xiao, Tian, Chen, Han, Lewis, arXiv:2309.17453; FETCHED-ABS): "keeping the KV of initial tokens will
    largely recover the performance of window attention".
  - gpt-oss model card (arXiv:2508.10925; FETCHED): "Each attention head has a learned bias in the denominator of the
    softmax, similar to off-by-one attention and attention sinks ..., which enables the attention mechanism to pay no
    attention to any tokens". Layers alternate "banded window and fully dense", bandwidth 128, GQA with 8 KV heads.
  - vLLM `triton_attention_helpers.init_softmax_M` (CODE-READ) starts the online softmax at `M = sink, L = 1`: "In 3D
    mode only segment 0 loads — `reduce_segments` adds the sink contribution exactly once across segments, so other
    segments must start from `-inf`."
  - vLLM `merge_attn_states(output, prefix_output, prefix_lse, suffix_output, suffix_lse, ...)` (docs FETCHED) has no
    sink argument. OWN-REMARK: a learned sink is the monoid element `(v = 0, s = b_h)`. Under any prefix/suffix or
    split-KV merge it must enter exactly once. Adding it in each partial double-counts it, an easy adversarial test.
- **Shared-prefix attention.**
  - Hydragen (Juravsky, Brown, Ehrlich, Fu, Ré, Mirhoseini, arXiv:2402.05099, ICML 2024; FETCHED-ABS): "computes
    attention over the shared prefix and unique suffixes separately" and batches prefix queries across sequences.
  - FlashInfer "Cascade Inference" blog (2024-02-02; FETCHED): attention state `[v(I); s(I)]` with a binary merge ⊕
    generalised to any number of states. The shared KV is kept in SMEM; "up to 31x" over vLLM PageAttention.
  - DeFT (tree-structured attention), SpecInfer (tree verification), ChunkAttention: RECALLED.
- **Sliding window + shared KV engines** (vLLM hybrid KV cache manager doc, FETCHED; search summary for some
  sentences).
  - Sliding-window layers need only the last `sliding_window_size − 1` tokens cached for a prefix hit, with blocks outside
    the window freed.
  - "KV sharing refers to a layer using the KV cache of another layer, e.g., gemma-3n": the KVCacheManager allocates only
    for non-sharing layers (SEARCH-level wording).
  - Prefix-cache hit length is the intersection across KV-cache groups. Only "full attention + X" pairs are supported by
    `HybridKVCacheCoordinator`. Mamba state is cached "at block boundaries".
  - Cross-layer sharing designs: YOCO, CLA, and the systematic study arXiv:2410.14442 (SEARCH).
- **Recurrent-state prefix caching at non-chunk-aligned cut points.**
  - vLLM: Mamba state only at block boundaries; attention block size inflated to match the Mamba page size (vLLM issue
    #40696, SEARCH: block size 528 for Qwen3.5, prompts shorter than a block get no hit).
  - SGLang hybrid checkpoint docs (FETCHED): `--hybrid-cache-checkpoints-level` 2 (default) = "Where two requests'
    prompts diverge, and where each request ends". Level 3 adds "every prefill chunk and every `--mamba-track-interval`
    decode tokens". "A late fork may need more recomputation" because it resumes from "the nearest usable earlier
    checkpoint, even if more KV is cached". Models with sliding-window plus linear-attention layers checkpoint every
    prefill chunk.
  - SGLang PR #14792 (FETCHED, merged): branching-point caching via `--mamba-scheduler-strategy extra_buffer`;
    `no_buffer`: "Branching point caching support is feasible but not implemented".
  - SGLang PR #33450: the non-aligned Mamba-2 bug, §7.
  - Marconi (§2.3): admission/eviction only.
- **Tree attention masks for branched sampling / RL rollouts.**
  - Tree Training (§2.3): node-level shared-prefix FA3 mask; position id = sum of ancestor lengths + offset. "per-token
    loss is weighted by g_t/K", with g_t = number of root-to-leaf paths through the token's node, K = number of leaves.
  - AReaL-DTA (arXiv:2602.00482): one root-to-leaf path at a time.
  - HARTS: compact execution, multiplicity-restored log-probs.
  - STree: SSM tree scan via `A_tree = L·A_log` (paper Eq. 6).
- **MoE router losses over shared prefixes.**
  - HARTS §3.5 (FETCHED) is the only source found. It defines semantic multiplicity `q_c = |{s : m(s) = c}|` with
    `Σ q_c = S`. "Under deterministic top-k routing without token dropping, a compact hidden state undergoes routing,
    dispatch, and expert computation once. Multiplicity weights its router z-loss (Zoph et al., 2022). Weighted routing
    probability mass and top-k assignment counts form the load-balancing auxiliary loss. Expert-bias updates (Wang et al.,
    2024) use the same weighted assignment counts."
  - Tree Training mentions MoE (Qwen3-30B) only for speedups. I found no treatment of router losses there.
  - Not found: any analysis of whether multiplicity weighting is exactly equal to the flattened aux loss. OWN-REMARK: the
    Switch-style loss `N·Σ_e f_e·P_e` is a product of two batch means, so weighting both means by q_c reproduces the
    flattened value exactly. Token dropping or capacity limits break the equivalence because routing outcomes depend on
    batch composition.

**H1/A8 follow-up questions (testable).**
1. **Sink once:** with a learned sink `b_h`, prove merge(prefix, suffix) with the sink in exactly one partial equals
   monolithic attention. Double-counting changes the total token weight from `Z/(Z + e^{b})` to `Z/(Z + 2e^{b})`; check both in float64.
2. **Initial-state segment convention:** the A2/A3 combined boundary state must use one convention. With `seq_idx[0] ≠
   0`, test SSD (drops the initial state) against causal-conv1d (keeps it).
3. **Non-aligned checkpoints:** reconstruct an SSM state at an arbitrary packed position p from the chunk grid: grid
   state at ⌊p/Q⌋Q plus the partial chunk with segment masks. Compare to sequential recurrence (float64, random
   `cu_seqlens`, Q ∈ {64, 128, 256}). Pair it with a conv snapshot at the same p.
4. **Softplus:** replace `log(exp(x)+1)` with `log1p(exp(x))` or `x + log1p(exp(−x))` piecewise, and bound the forward
   error and the forward/backward derivative mismatch for x < −8 in fp32.
