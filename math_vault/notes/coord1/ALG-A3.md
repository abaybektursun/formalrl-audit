# ALG-A3 — gated causal short convolutions: exact adjoints, boundary factorisation, radix trees, composition with the A2 scan

Agent `alg-a3` (coordinator math-swarm-1-semisep-divergences, wave 2, problem A3; §12 serves H1). All code and logs:
`/workspace/claude-work/scratch/coord1/alg-a3/`. Test suite: `test_a3.py`, **118 tests pass in 6.4 s** on one core
(`OMP_NUM_THREADS=1 python -m pytest -q scratch/coord1/alg-a3/test_a3.py`), log in `pytest.log`.
Nothing outside `scratch/coord1/alg-a3/` and this report was written.

## 0. Status

| # | statement | status |
|---|---|---|
| T1 | forward map and exact adjoint (x̄, X̄0, z̄, ē, b̄ias, w̄ or W̄_f/b̄_f) for static, dynamic-self and dynamic-stream filters, act ∈ {SiLU, id}, gate ∈ {SiLU, id, none}, segment masks, initial state | PROVED §2; VERIFIED exactly (Fractions + Dual JVP, 36 cases, equal as rationals), symbolically (sympy, 36 spec × K combos, difference expands to 0), complex step binary64 (72 cases, worst rel. err 9.2e−16), 80-digit mpmath (closed form vs complex step 4.2e−81; binary64 vs 80-digit reference 1.9e−16) |
| P2 | zero retained workspace beyond inputs; ring-buffer streaming forward (K−1 rows) and reverse-time backward (K−1 accumulator rows); (K−1)D accumulators are necessary for a single reverse pass | PROVED §3; streaming = vectorised to 1e−13 (18 specs) |
| T3 | prefix-boundary factorisation: suffix depends on prefix only through the K−1-row window; prefix cotangent = K−1 vectors ξ (explicit formula); segment-masked reduction exact iff ids are contiguous | PROVED §4; VERIFIED exactly at every split P (9 specs × 10 splits); counterexample for non-contiguous ids |
| T4 | minimality: window Jacobian is anti-triangular Hankel, det = ±Π w_{K−1}^{K−1} (static) / ±Π_i w_{P+i,K−1} (dynamic); per-channel rank min(r, L_c); continuous-summary and cotangent-side minimality | PROVED §5; sympy determinants K = 3,4,5; exact rank sweep; numerical ranks incl. degenerate cases |
| T5 | radix-tree evaluation (edges shorter than K−1 allowed) = flattened per-path computation, forward and backward; prefix cotangent = sum over descendants; order-free token-level gather/scatter variant | PROVED §6; VERIFIED exactly (Fractions; K ∈ {3,4,5} × 3 modes × segs on/off × gate none/id × 2 trees, edge lengths 0..K+1) and binary64 SiLU (54 trees, worst rel. err 1.1e−15) |
| T6 | conv → A2 scan composite: boundary state (window, H_P), costate (ξ, K_P = γ_{P+1}Λ_{P+1}); tree identity | PROVED §7; VERIFIED exactly (Dual JVP + tree vs flattened, Fractions) and complex step (< 1e−13) |
| T6c | minimality of the composite state (K−1)(p+2n) + np: any single suffix has Jacobian rank ≤ (K−1)p + np, but the union over suffixes has trivial kernel | PROVED for static conv, act ∈ {id, SiLU}, w_0 and w_{K−1} entrywise ≠ 0; VERIFIED numerically (7 shapes static, 2 shapes dynamic-self — dynamic is numerical only) |
| F | (1,8,7)-operand/binary32 forward bound and x̄ bound; long-reduction bound for w̄ | PROVED (standard model, no under/overflow) §8; measured ratio ≤ 0.917 |
| C | complexity / workspace / wire model, crossover guard | §9 (closed forms, not instrumented) |
| H1 | **tree engine for conv(K) → chunked A2 scan** with fork points not multiples of C (state taken mid-chunk), resets anywhere: tree forward/backward = flattened paths; SSM fork costate = Σ branch H̄0, window costate = Σ branch X̄0 | proof sketch §12; VERIFIED: 96 random trees vs flattened aligned-chunk paths (worst 3.9e−15) and vs sequential recursion (4.5e−15); complex step on every input group (3.2e−15) and every coordinate of a 5-node tree; reset at a fork gives bitwise-zero costates; forward bitwise equal on the tree's chunk grid (`test_h1tree.py`, 34 tests, 2.4 s) |
| X | cross-check of the coordinator's `verify/test_thm_a3_gated_shortconv_branch_algebra.py` | agrees: 72 conv configurations (≤ 8.9e−16 fwd, 6.6e−16 rel. bwd), Mamba-type block for C ∈ {seq, 3, 4, 7} (7.1e−15), rank formula 18/18 (§13) |

## 1. Setting and notation

Channels c = 1..D (depthwise, ⊙ elementwise), steps t = 1..T, taps K. Extended index t ∈ {2−K, …, T}: `x_t` for t ≤ 0 are
the rows of the initial state `X0 = (x_{2−K}, …, x_0)` (oldest first); segment ids σ_t likewise (`seg0` for the X0 rows;
default: equal to σ_1). Mask `m_{t,k} := [σ_t = σ_{t−k}]` (m_{t,0} = 1).

    u_t     = x_t (dynamic-self)  |  e_t (dynamic-stream)
    w_{t,k} = w_k (static)        |  W_f[k] u_t + b_f[k]        (W_f[k] ∈ R^{D×Du}, k = 0..K−1)
    v_t     = bias + Σ_{k=0}^{K−1} m_{t,k} w_{t,k} ⊙ x_{t−k}
    y_t     = act(v_t) ⊙ gate(z_t)        (act ∈ {SiLU, id}; gate ∈ {SiLU, id, none ≡ 1})

SiLU(v) = v s(v), s = 1/(1+e^{−v}), SiLU'(v) = s(v)(1 + v(1 − s(v))). Loss L, ȳ_t := ∂L/∂y_t.

## 2. Theorem 1 (forward map and exact adjoint)

With `g_t = gate(z_t)`, `a_t = act(v_t)`:

    z̄_t   = ȳ_t ⊙ a_t ⊙ gate'(z_t),          v̄_t = ȳ_t ⊙ g_t ⊙ act'(v_t)
    ω_{t,k} := m_{t,k} v̄_t ⊙ x_{t−k}            (cotangent of the tap vector w_{t,k})
    b̄ias  = Σ_t v̄_t
    static : w̄_k = Σ_t ω_{t,k}
    dynamic: W̄_f[k] = Σ_t ω_{t,k} u_t^T,   b̄_f[k] = Σ_t ω_{t,k},   ū_t = Σ_k W_f[k]^T ω_{t,k}
    χ_s   := Σ_{k=0}^{K−1} [1 ≤ s+k ≤ T] m_{s+k,k} w_{s+k,k} ⊙ v̄_{s+k}        (s = 2−K..T)
    x̄_s   = χ_s + [dynamic-self] ū_s   (1 ≤ s ≤ T),    X̄0 = (χ_{2−K}, …, χ_0),    ē_t = ū_t (dynamic-stream)

In the dynamic-self case x_s reaches L along two paths: as a convolved signal (χ_s, through the taps of the K outputs
v_s..v_{s+K−1}) and as the filter input of its own step (ū_s, through W_f).

**Proof.** dL = Σ_t ⟨ȳ_t, dy_t⟩, dy_t = act'(v_t)⊙g_t⊙dv_t + a_t⊙gate'(z_t)⊙dz_t, so dL = Σ_t ⟨v̄_t, dv_t⟩ + Σ_t ⟨z̄_t, dz_t⟩.
dv_t = dbias + Σ_k m_{t,k}(dw_{t,k} ⊙ x_{t−k} + w_{t,k} ⊙ dx_{t−k}) and ⟨v̄, a⊙b⟩ = ⟨v̄⊙a, b⟩ give
Σ_t⟨v̄_t, dv_t⟩ = ⟨Σ_t v̄_t, dbias⟩ + Σ_{t,k} ⟨ω_{t,k}, dw_{t,k}⟩ + Σ_{t,k} ⟨m_{t,k} w_{t,k}⊙v̄_t, dx_{t−k}⟩.
Substituting s = t − k in the last sum (t = s+k ∈ [1,T]) gives Σ_s ⟨χ_s, dx_s⟩ over s = 2−K..T (rows s ≤ 0 are X0).
Static: dw_{t,k} = dw_k. Dynamic: dw_{t,k} = dW_f[k] u_t + W_f[k] du_t + db_f[k] and
⟨ω, dW u⟩ = ⟨ω u^T, dW⟩, ⟨ω, W du⟩ = ⟨W^T ω, du⟩. Collect coefficients; du_t = dx_t (self) or de_t (stream). ∎

Masks enter only as the fixed factors m_{t,k}; an X0 row whose segment is not that of any token within K−1 steps gets
χ_s = 0 exactly. Verification: `a3check.jvp_exact_all` (one Dual-number forward pass per input coordinate over Fractions,
an independent exact derivative oracle) equals `conv_backward` **as rationals** for all 3 modes × gate {none, id} × K ∈
{3,4,5} × segments on/off (identity activation); `sympy_check.py` part (b) builds L symbolically with sigmoid as an
undefined function `Sg` with `Sg' = Sg(1−Sg)` and checks `expand(diff(L, s) − closed form) == 0` for every input symbol in
all 36 (mode, act, gate, K ∈ {3,4}) combinations with a segment boundary and a masked X0 row; part (a) proves
`Sg' = Sg(1−Sg)` and the SiLU' formula by `simplify`. Log: `sympy_check.log`.

## 3. Proposition 2 (workspace-minimal fused forward/backward, streaming)

(a) **Nothing beyond the inputs (x, X0, z, e, σ) and parameters needs to be retained** between forward and backward: every
quantity in Theorem 1 is a function of ȳ_t and of the inputs in the window {t−K+1..t}; `conv_backward` recomputes v_t
(2K flops/token/channel), and in the dynamic case the taps w_{t,·} (2K·Du flops/token/channel). Storing v (N·D scalars)
or the taps (N·K·D scalars) removes the respective recomputation. PROVED (by inspection of Theorem 1).

(b) **Streaming.** Forward: a ring buffer of the K−1 previous inputs (+ ids) — exactly the boundary state of §4.
Backward in reverse time: at step t compute v̄_t and scatter m w ⊙ v̄_t into the accumulators of x̄_{t−K+1..t}; x̄_t is
final after step t, so K−1 pending accumulator rows are live; at the end they are X̄0 (`conv_backward_streaming`;
equality with the vectorised adjoint to < 1e−13 for all 18 SiLU specs, `test_ring_buffer_streaming_equals_vectorised`).
(c) **Necessity** (PROVED, linear summaries): in a single reverse pass that reads ȳ once, after token s+1 the remaining
output x̄_{≤s} depends on ȳ_{>s} exactly through the prefix cotangent ξ at split s (§4), and ξ is linear in ȳ_{>s} and
onto R^{(K−1)D} when the window Jacobian is invertible and act'(v)⊙g ≠ 0 (§5). A linear summary of ȳ_{>s} with m <
(K−1)D numbers has a kernel whose image under ȳ ↦ ξ has dimension ≥ (K−1)D − m > 0, so two inputs with the same summary
give different x̄. With random access to ȳ instead, the gather form x̄_s = Σ_k m w v̄_{s+k} needs no accumulators at the
price of recomputing each v̄ K times.

Flops per token per channel (static): forward 2K (+ activation: SiLU 1 exp + 3, gate 1 exp + 3, product 1); backward
2K (recompute v) + 2K (χ) + 2K (ω and w̄) = 6K (4K with v stored) + elementwise (v̄, z̄: ≈ 12 incl. SiLU' from the
recomputed sigmoids). Dynamic extra: forward 2K·Du; backward 2K·Du (recompute taps) + 2K·Du (W̄_f) + 2K·Du (ū) = 6K·Du
(4K·Du with taps stored). Masks: K−1 integer compares per token, shared across channels.

## 4. Theorem 3 (prefix-boundary factorisation)

Split at P ∈ {0..T}. Boundary state `B_P := (x_{P−K+2}, …, x_P)` with ids `(σ_{P−K+2}, …, σ_P)` (rows with index ≤ 0 come
from X0). Then:

(a) **Forward.** For t > P, (y_t)_{t>P} equals the output of the same operator run on the suffix (x, z, e, σ)_{P+1..T} with
`X0 := B_P`, `seg0 := σ-window`. *Proof.* v_t reads x_{t−k}, k ≤ K−1, i.e. indices ≥ P+1−(K−1) = P−K+2; its taps
w_{t,k} read only u_t, t > P; masks read σ_t, σ_{t−k} in the same index range; g_t reads z_t. ∎

(b) **Backward.** For s ≤ P: x̄_s = x̄_s^{pre} + [s ≥ P−K+2] ξ_s, where x̄^{pre} is the adjoint of the prefix run (ȳ
restricted to t ≤ P, same X0) and the **prefix cotangent** is the K−1 vectors

    ξ_{P−j} = Σ_{i=1}^{K−1−j} [P+i ≤ T] m_{P+i, i+j} w_{P+i, i+j} ⊙ v̄_{P+i},        j = 0..K−2,

which is exactly X̄0 of the suffix run. Parameter cotangents are the sum of the prefix and suffix ones; X̄0 of the full run
= X̄0^{pre} + the part of ξ that lands on X0 rows when P < K−1. *Proof.* Split Σ_t in Theorem 1 into t ≤ P and t > P; the
t > P part of χ_s for s ≤ P is the displayed sum (i = t − P, k = i + j); ū_s (dynamic-self) only involves t = s ≤ P. ∎
(`window_cotangent` implements ξ; tested equal to the suffix X̄0 and the recombination equal to the unsplit adjoint
exactly, at every P = 0..9 for 9 specs.)

(c) **Segment-masked reduction.** Assume ids are *contiguous* (each id occupies one run of consecutive positions,
X0 included). Then every window row with σ_s ≠ σ_{P+1} has m = 0 in every suffix term, so it may be replaced by 0
(forward and backward unchanged, its ξ row is exactly 0); the kept rows are a suffix of the window of length
r = #{s ∈ window: σ_s = σ_{P+1}} ∈ {0..K−1}; r = 0 when P+1 starts a new segment. *Proof.* If σ_s = σ_t with s ≤ P < t,
contiguity forces σ_{P+1} = σ_s. ∎ Without contiguity the reduction is **false**: K = 3, w ≡ 1, window (0, 5) with ids
(0, 0), suffix ids (1, 0), x = (1, 1): y_{P+2} = 6 with the full window and 1 with the reduced one
(`test_reduced_window_needs_contiguous_segment_ids`). In a tree the state is built before the child's first id is known;
store the rows of σ_P's run (r_P of them) plus that id.

(d) **Context parallelism.** The window consists of raw inputs, not computed states, so a shard of any length (also
< K−1) obtains its halo by fetching the last K−1 inputs before it directly: one exchange round, (K−1)D scalars (+ ids)
forward, (K−1)D cotangent scalars (ξ) backward, no prefix scan (contrast with the SSM state, A2 Thm 5).

## 5. Theorem 4 (minimality of the boundary state)

Fix a channel c and let the suffix continue σ_P's segment for K−1 steps. The Jacobian of (v_{P+1..P+K−1}) w.r.t.
(x_P, x_{P−1}, …, x_{P−K+2}) (rows i = 1..K−1, columns j = 0..K−2) is

    J_{ij} = m_{P+i,i+j} w_{P+i, i+j, c} [i + j ≤ K−1];          v_t for t ≥ P+K does not depend on B_P.

(a) Without masks J is anti-triangular: det J = (−1)^{(K−1)(K−2)/2} w_{K−1,c}^{K−1} (static) and
(−1)^{(K−1)(K−2)/2} Π_{i=1}^{K−1} w_{P+i,K−1,c} (dynamic). PROVED (anti-diagonal i + j = K−1; sympy confirms K = 3,4,5).
Hence the Jacobian over all D channels (block diagonal) has rank (K−1)D iff w_{K−1} ≠ 0 entrywise (static), resp.
w_{P+i,K−1} ≠ 0 entrywise for i = 1..K−1 (dynamic).

(b) **Exact per-channel dimension.** Let L_c := max{k : tap k of channel c is not identically zero} (static: w_{k,c} ≠ 0;
dynamic: (W_f[k,c,:], b_f[k,c]) ≠ 0) and r the number of window rows in the suffix's segment. Then the rank of J,
maximised over suffix inputs, is min(r, L_c), and the last min(r, L_c) rows of channel c are a sufficient state. So the
minimal boundary state is **Σ_c min(r, L_c) ≤ (K−1)D scalars**. *Proof.* Columns j ≥ r vanish (masks) and columns j ≥ L_c
vanish (they need a tap i+j ≥ j+1 > L_c), so rank ≤ μ := min(r, L_c) and the other rows are never read. Rows
i = L_c − a (a = 0..μ−1) and columns j = 0..μ−1 form a lower-triangular block (entry zero for j > a) with diagonal
w_{·,L_c,c}, nonzero for generic suffix inputs. ∎ Exact sweep over L ∈ {0..K−1}, r ∈ {0..K−1}, K = 3,4,5 with rational
taps (sympy `rank`): all equal min(r, L). Numerical: w_{3,0} = 0 → rank 5 of 6; additionally w_{2,0} = 0 → 4; dynamic
stream with e_{P+1} = 0, b_f[2,0] = 0 → rank 3 of 4 (the vanishing-dynamic-filter degeneracy) (`minimality.log`, tests).

(c) **What "minimal" covers.** Linear/differentiable summaries: if outputs = G(S(B), suffix) with S, G differentiable then
rank J ≤ dim S. Continuous summaries: with suffix inputs fixed, B ↦ (v_{P+1..P+K−1}) is an affine bijection
(static, w_{K−1} ≠ 0), so S must be injective; a continuous injection from an open subset of R^{(K−1)D} into R^m, m <
(K−1)D, does not exist (invariance of domain). For y = SiLU(v) ⊙ g the map is a local diffeomorphism wherever SiLU'(v) ≠ 0
and g ≠ 0 (SiLU' has a single zero at v ≈ −1.2785), which suffices for the same conclusion on a neighbourhood.
Cotangent side: ξ = J^T(v̄_{P+1..P+K−1}) is onto R^{(K−1)D}, so the K−1 prefix cotangent vectors cannot be compressed
either. PROVED.

## 6. Theorem 5 (radix trees with arbitrarily short edges)

Tree: nodes v with parent p(v) (root: p = −1), ℓ_v ≥ 0 tokens (x^v, z^v, e^v, σ^v); the root carries (X0, seg0). Path
sequence of v: X0 ‖ tokens(root) ‖ … ‖ tokens(v). Let τ(A) := last K−1 rows of A.

    win(−1) := X0,   win(v) := τ(win(p(v)) ‖ x^v),     y^v := Conv(x^v; X0 := win(p(v)), seg0 := ids of win(p(v)))

(a) **Window recursion.** win(v) = τ(path sequence of v), however short the edges (including ℓ = 0). *Proof.* If |A| ≥ K−1,
τ(A) ‖ B is a suffix of A ‖ B of length ≥ K−1, so τ(τ(A) ‖ B) = τ(A ‖ B); induct along the path. ∎ This is how a branch's
window reaches back over several levels without visiting them.

(b) **Forward equality.** y^v equals the outputs at v's positions of the flattened computation of *every* root-to-leaf path
through v. *Proof.* (a) + Theorem 3(a) at the split P = |path(p(v))|. ∎

(c) **Backward equality.** Let path λ carry per-token cotangents ȳ^{(λ)}, Π_λ the selection of λ's tokens from the tree
tokens (identity on parameters), and ȳ^{tree} := Σ_λ Π_λ^T ȳ^{(λ)} (each token's cotangent is the sum over the paths
through it). Then the tree adjoint J_G^T ȳ^{tree} equals Σ_λ Π_λ^T J_{F_λ}^T ȳ^{(λ)}, the sum of the per-path gradients
mapped back to tree tokens; in particular **every prefix token's cotangent is the sum over all descendants**. *Proof.* (b)
says Π_λ ∘ G = F_λ ∘ Π_λ as functions of all tree inputs and parameters; differentiate: Π_λ J_G = J_{F_λ} Π_λ; transpose
and sum over λ. ∎

(d) **Algorithm** (`a3tree.tree_backward`, reverse-mode over the node graph). In reverse topological order:
W̄(v) := Σ_{children c} X̄_in(c) (K−1 rows, cotangent of win(v)); catbar := 0 ∈ R^{(K−1+ℓ_v)×D}, catbar[ℓ_v:] = W̄(v);
g := Conv-adjoint of node v with X0 = win(p(v)); x̄^v = g.x + catbar[K−1:], X̄_in(v) = g.X0 + catbar[:K−1] → added to
W̄(p(v)) (root: X̄0). Rows of W̄(v) that belong to ancestors (short edges) are passed up through catbar[:K−1] — the
"leftover" path. Parameter/z/e cotangents are summed over nodes.

(e) **Order-free variant** (`a3gather.py`): give each token the global indices anc[i,k] of its k-th predecessor along its
root path; then v_i = bias + Σ_k m w ⊙ x[anc[i,k]] (gather) and x̄[anc[i,k]] += m w ⊙ v̄_i (scatter-add). Sums commute,
so all tokens can be processed in parallel; storage (K−1) int32 per token, no window copies, no per-node costate. Equal
to (d) exactly (`test_tree_token_gather_scatter_equals_node_recursion`: 12 random 9-node trees, K ∈ {3,4,5}, static and
dynamic-self, segments on/off, Fractions).

Verification (`test_tree_equals_flattened_exact`, `…_binary64_silu`, `test_context_parallel_shards_shorter_than_halo`):
random trees with 8 nodes, edge lengths uniform in 0..K+1, K ∈ {3,4,5}, all three modes, segment ids on/off (contiguous
along every path, new ids allocated globally), random per-path cotangents; outputs and all cotangents (x̄ per node, z̄, ē,
X̄0, parameters) equal **exactly** in Fractions (identity act, gate none/id) and to worst relative error 1.1e−15 in
binary64 with SiLU act and gate (54 trees; the only differences are summation order over branches).
Cost: tree work ∝ Σ_v ℓ_v vs flattened ∝ Σ_λ |λ|; never larger; shared prefix P with B branches of length L:
P + BL vs B(P + L) (tested). Extra data movement per child: K−1 window rows (or the anc table).

## 7. Theorem 6 (composition with the A2 scan)

Block: q_t ∈ R^{Dc}, Dc = p + 2n; s_t = Conv(q)_t (act ∈ {SiLU, id}, no conv gate); (x_t, b_t, c_t) = (s_t[:p],
s_t[p:p+n], s_t[p+n:]); r_t = [σ_t ≠ σ_{t−1}]; γ_t = (1 − r_t) γ^raw_t; H_t = γ_t H_{t−1} + b_t x_t^T;
y_t = H_t^T c_t + d ⊙ x_t; o_t = y_t ⊙ gate(z^g_t). (`a3composite.py`; the scan adjoint is THM-A2 Thm 1 with direct
final-state cotangent Φ: Λ_T = Φ + c_Tȳ_T^T, Λ_t = γ_{t+1}Λ_{t+1} + c_tȳ_t^T, c̄_t = H_tȳ_t, b̄_t = Λ_t x_t,
x̄_t = Λ_t^T b_t + d⊙ȳ_t, γ̄^raw_t = (1−r_t)⟨Λ_t, H_{t−1}⟩, H̄_0 = γ_1Λ_1, then s̄ = (x̄, b̄, c̄) feeds Theorem 1.)

(a) **Boundary state** at P: (B_P ∈ R^{(K−1)×Dc} raw conv inputs with ids, H_P ∈ R^{n×p}); **boundary costate**:
(ξ ∈ R^{(K−1)×Dc}, K_P := γ_{P+1}Λ_{P+1} ∈ R^{n×p}). Outputs after P depend on the prefix only through (B_P, H_P), and the
prefix adjoint is the prefix-run adjoint with Φ := K_P and ξ added to the last K−1 raw inputs. *Proof.* Theorem 3 for
s_t (t > P), and A2 Lemma 1: H_t = L_{tP} H_P + Σ_{j=P+1..t} L_{tj} b_j x_j^T with b_j, x_j functions of (B_P, suffix). ∎
If P+1 starts a new segment, γ_{P+1} = 0 and all masks vanish: the state is empty and the costate is 0.

(b) **Tree identity.** Node state (win(v), H(v)); children start from (win(p(v)), H(p(v))); backward costate of a node =
Σ_children (X̄_in, H̄_0) (+ the leaf's direct Φ). Proof as Theorem 5 (the SSM part is Markov, so only the window needs the
leftover mechanism). VERIFIED exactly (Fractions, identity act/gate) and in binary64/SiLU (< 1e−13) for K ∈ {3,4,5},
static and dynamic-self conv, segments on/off, 6-node trees with edge lengths 0..K+1 and random per-leaf Φ
(`test_composite_tree_equals_flattened`); the composite adjoint itself equals Dual-number JVPs exactly and complex step
to < 1e−13 (`test_composite_adjoint_*`).

(c) **Minimality of the combined state.** Let dim := (K−1)(p+2n) + np.
- For one fixed suffix the Jacobian of all future outputs w.r.t. (B_P, H_P) has rank ≤ (K−1)p + np < dim. PROVED: outputs
  after P+K−1 depend on the state only through H_{P+K−1} (np numbers), plus the (K−1)p outputs y_{P+1..P+K−1}.
- Over all suffixes the stacked Jacobian has trivial kernel, at every base state, if the conv is static with w_0 and
  w_{K−1} entrywise nonzero, act ∈ {id, SiLU}, γ^raw ranges over an interval, gate(z^g) ≠ 0. PROVED. *Proof.* Write the
  perturbation as α := A δB (A = the invertible window map of §5, so α = 0 ⇔ δB = 0) and δH. Because w_0 ≠ 0, the suffix
  input q_{P+t} makes v_{P+t} free in R^{Dc}; γ_t is free. Step 1: δy_1 = γ_1[δH^T c_1 + H_0^T Δc_1] + x_1(Δb_1·c_1 +
  b_1·Δc_1) + Δx_1(b_1·c_1 + d), with Δ = act'(v_1) ⊙ α_1. Identity act: δy_1 is a polynomial in the free (x_1, b_1, c_1,
  γ_1); its coefficients γ_1c_1 → δH = 0, x_1c_1 → Δb_1 = 0, x_1b_1 → Δc_1 = 0, b_1c_1 → Δx_1 = 0. SiLU act: the γ_1-part is
  a sum over j of functions of the single free variable v^c_j, each vanishing at −∞, hence each ≡ 0; evaluating at v = 0
  (SiLU(0) = 0, SiLU'(0) = 1/2) gives H_0[j,:]α^c_j = 0 and then δH[j,:] = 0; the remaining part, as a function of v^x_i,
  is SiLU(v^x_i)β + SiLU'(v^x_i)α^x_i(b·c + d_i) with SiLU, SiLU' linearly independent, giving α^x = 0 and β = 0, and β ≡ 0
  in (v^b_j, v^c_j) evaluated at 0 gives α^b = α^c = 0. Step t = 2..K−1: δH_{t−1} = 0 already; the γ_t-free part repeats
  the argument. Hence α = 0, δH = 0. ∎ So no differentiable summary of (B_P, H_P) valid for every continuation (e.g. a
  tree node serving all its children) has fewer than dim numbers, although every single continuation sees only
  (K−1)p + np directions.
- Numerically (complex-step Jacobians, 8 stacked suffixes, `minimality.log`): SiLU static (K,n,p) = (3,2,2), (4,2,2),
  (3,2,3), (4,3,2), (5,2,2): single-suffix rank 8, 10, 12, 12, 12 (= bound), stacked rank = dim = 16, 22, 20, 30, 28;
  identity act (3,2,2), (4,2,2): 16, 22; dynamic-self SiLU (3,2,2), (4,2,2): 16, 22 (dynamic: VERIFIED NUMERICALLY only).
  Degenerate: w_{K−1}[0] = 0 → 15 of 16 (as §5 predicts); w_0[0] = 0 → still 16 (the w_0 hypothesis is sufficient, not
  necessary).

## 8. Floating point (standard model, no under/overflow)

u8 = 2^−8, u32 = 2^−24, γ_k = k u32/(1 − k u32). Engine: x, w, bias rounded RNE to (1,8,7); products of two (1,8,7)
numbers are exact in binary32 (16 ≤ 24 significand bits); recursive binary32 sum in the order bias, k = 0..K−1.

    |v̂_t − v_t| ≤ (2u8 + u8²) S_t + u8|bias| + γ_K((1+u8)|bias| + (1+u8)² S_t),    S_t = Σ_k m_{t,k}|w_k||x_{t−k}|     (8.1)
    |χ̂_s − χ_s| ≤ (2u8 + u8²) R_s + γ_{K−1}(1+u8)² R_s,    R_s = Σ_k m|w_k||v̄_{s+k}|   (w, v̄ rounded, exact v̄)    (8.2)

PROVED (one rounding per operand, exact products, recursive-summation lemma). Measured max error/bound
(T = 4096, D = 64, seed 7, `precision.log`): (8.1) 0.900 / 0.917 / 0.830 and (8.2) 0.905 / 0.828 / 0.756 for K = 3/4/5 —
the bounds are tight to within 10–25 %. The **parameter cotangents** w̄, b̄ias, W̄_f, b̄_f are N-term reductions:
recursive binary32 γ_N (1.96e−3 at N = 32768), pairwise γ_{⌈log2 N⌉+1} (9.5e−7); measured relative to Σ|terms| on
random data: 1.3e−7 vs 2.5e−9. Recommendation: pairwise/blocked reduction over tokens for parameter cotangents.

## 9. Complexity, workspace, wire (D = 4096, K = 4, binary32, per batch element; `complexity.json`)

| N | fwd flops | bwd flops (v stored) | bwd (recompute v) | store-v bytes | retained (recompute) | streaming workspace fwd / bwd | CP wire per boundary fwd / bwd | choice (64 MiB budget) |
|---|---|---|---|---|---|---|---|---|
| 1024 | 3.355e7 | 6.711e7 | 1.007e8 | 16 MiB | 0 | 48 KiB / 48 KiB | 12288 / 12288 scalars | store v (= baseline) |
| 2048 | 6.711e7 | 1.342e8 | 2.013e8 | 32 MiB | 0 | same | same | store v |
| 4096 | 1.342e8 | 2.684e8 | 4.027e8 | 64 MiB | 0 | same | same | store v |
| 8192 | 2.684e8 | 5.369e8 | 8.053e8 | 128 MiB | 0 | same | same | recompute |
| 16384 | 5.369e8 | 1.074e9 | 1.611e9 | 256 MiB | 0 | same | same | recompute |
| 32768 | 1.074e9 | 2.147e9 | 3.221e9 | 512 MiB | 0 | same | same | recompute |

Dynamic filters add 2K·Du·N·D forward and 4K·Du·N·D (6K·Du·N·D with recompute) backward, or N·K·D stored taps.
Crossover guard: store v (the plain autodiff baseline's retention) whenever N·D·4 bytes fits the budget, so N = 1024 is
identical to the baseline (zero regression); recompute only above the budget (+2K flops/token/channel, +50 % of the conv
backward). Trees: tree ≡ flattened when no node has two leaves below it (chain), so the guard "flatten chains" also gives
zero regression; with sharing, P = 1024/4096/16384, B = 8, L = 1024: tree/flattened work 0.5625 / 0.300 / 0.176.
Context parallelism: one exchange round, (K−1)D scalars each way per boundary, independent of N (composite: + n·p per
head per boundary, but the SSM part needs the A2 boundary scan).

## 10. Code (documented API; all dtype-generic: float64/complex128/object of Fraction, mpf/mpc, Dual, sympy)

- `a3conv.py`: `Spec(K, mode, act, gate)`; `conv_forward(x, params, spec, X0=None, seg=None, seg0=None, z=None, e=None)`;
  `conv_backward(ybar, x, params, spec, X0, seg, seg0, z, e, return_v=False)` → dict `x, X0, bias, w | Wf, bf, z, e`;
  `conv_preact`, `conv_forward_naive` (scalar-loop reference), `boundary_window(x, K, X0, seg, seg0)`,
  `window_cotangent(vbar_suffix, x_suffix, params, spec, seg_suffix, wseg, e_suffix)` (= ξ),
  `reduce_window(win, wseg, next_seg)`, `conv_forward_streaming`, `conv_backward_streaming`, `init_params`, `Dual`,
  `silu`, `dsilu`, `sigmoid`, hook `OBJECT_SIGMOID`. Params: `bias [D]`, `w [K,D]` or `Wf [K,D,Du]`, `bf [K,D]`.
- `a3tree.py`: tree format (docstring), `tree_forward`, `tree_backward`, `flattened_forward_backward`,
  `tree_ybar_from_paths`, `random_tree`, `random_path_ybar`, `tree_cost`, `path_to`, `leaves`.
- `a3gather.py`: `build_index`, `gather_forward_backward` (order-free token formulation).
- `a3composite.py`: `ssm_forward`, `ssm_backward`, `block_forward`, `block_backward`, `tree_block_forward`,
  `tree_block_backward`, `flattened_block`, `random_block_tree`, `random_block_params`.
- `a3check.py`: oracles `jvp_exact_all` (Dual/Fraction), `complex_step_all`, `mp_complex_step_all`, `mp_reverse`,
  `make_case`, `max_rel_err`.
- Scripts with logs: `sympy_check.py` (.log, 9 s), `minimality.py` (.log), `precision.py` (.log), `complexity.py`
  (→ `complexity.json`), `measure_errors.py` (.log); tests `test_a3.py` (imports siblings from its own directory;
  `precision.py` reads `/workspace/claude-work/verify/float_formats.py`).

## 11. Follow-up problems (for FRONTIER_QUEUE)

1. CONJECTURED: composite minimality with dynamic-self conv (numerically full rank for 2 shapes; the proof of §7(c) uses a
   suffix-independent window map A).
2. Tree SSM state by pointer jumping: node states H(v) = δ_v H(p(v)) + R_v form the A2 transfer monoid along paths; all
   node states in ⌈log2 depth⌉ rounds, O(#nodes · log depth · np) work — conjecture this is optimal among order-free
   schemes; combine with the order-free conv gather (§6e) for a fully parallel tree Mamba block.
3. Precision of the tree backward: a token shared by B branches receives up to B(K−1)+K contributions; bound γ_{B(K−1)+K}
   recursive vs pairwise-over-branches, and the (1,8,7) analogue of (8.2) when v̄ is itself computed in low precision.
4. Kill record candidate: "drop window rows of other segments" is exact only for contiguous ids (§4c counterexample).

## 12. H1 shared-prefix tree engine: conv(K) → chunked A2 scan, fork points not multiples of C

Code: `scratch/coord1/alg-a3/h1tree.py` (module docstring = API spec), tests `test_h1tree.py` (34 tests, 2.4 s,
`pytest_h1.log`), measurements `h1_measure.py/.log`, cost model `h1_cost.py/.log/.json`. Imports `forward_chunked`,
`adjoint_chunked`, `forward_seq`, `adjoint_seq` from `verify/test_thm_a2_zero5d_chunked_adjoint.py`. When porting to
`impl/h1_shared_prefix_engine.py`, replace the `sys.path` line with the impl's own A2 kernels. The conv in this module is
static only; `a3conv.py` has dynamic filters if they are needed.

**Block on a path** (token t, absolute path position): σ_t = σ_{t−1} + r_t (path-relative ids); three static depthwise
convs q^s → (X, B, C) with masks [σ_t = σ_{t−k}] and per-stream activation (default x: SiLU, b: id, c: SiLU;
configurable); γ_t = (1 − r_t)e^{a_t}, H_t = γ_tH_{t−1} + B_tX_t^T, y_t = H_t^TC_t (+ dskip⊙X_t), o_t = y_t⊙SiLU(z_t)
(gate optional).

**State at a fork** (= OUT state of the parent node): `{'win': {x: [K−1,p], b: [K−1,n], c: [K−1,n]}, 'wseg': [K−1],
'last': id, 'H': [n,p], 'off': absolute position}`, i.e. (K−1)(p+2n) + np scalars per head plus ids (4672 for K = 4,
n = p = 64). **Costate** `{'win': {...}, 'H': [n,p]}`, same size.

**Chunking.** `cfg['align'] = 'global'`: boundaries at absolute multiples of C. A node starting at `off` with
off mod C ≠ 0 opens with a ragged chunk of length C − off mod C. The aligned chunk that contains the fork is thus split
into the parent's tail and each child's head, and the carry between them is H_{L_P} forward and K_{L_P} backward.
`'local'`: the grid restarts in each node. `C = None`: sequential A2 recursion.

**API** (all dtype-generic, complex step works through every function):
- `node_forward(P, cfg, nd, st_in, bounds=None)` → `(o, st_out)`
- `node_backward(P, cfg, nd, st_in, obar, cost_out, bounds=None)` → `(grads, cost_in)`. It recomputes the convs and the
  chunk boundary states from `st_in`, which is A2 scheme (iii) inside a node.
- `tree_forward(P, cfg, tree)` → `(o per node, OUT state per node)`
- `tree_backward(P, cfg, tree, obar_per_node, leaf_cost=None)` → per-node `qx, qb, qc, a, z`, parameter cotangents,
  `root` (IN costate of the root: X0 windows, H0) and `node_cost_out`
- References and helpers: `flattened_reference`, `path_forward_backward`, `tree_loss_via_paths`,
  `tree_ybar_from_paths`, `random_tree`, `random_params`, `random_path_cotangents`, `node_bounds`, `chunk_cost`,
  `tree_vs_flat_cost`.

**Proof sketch** (exact arithmetic).
1. *State sufficiency at any split P* (P independent of C). For t > P the conv outputs depend on the prefix only through
   the windows and ids (Theorem 3). For the scan, H_t = L_{tP}H_P + Σ_{P<j≤t} L_{tj} b_j x_j^T (THM-A2 Lemma 1), where
   L_{tj} uses only the suffix's (a, r). The carried `last` id makes the suffix's σ, and hence its masks and resets,
   identical to the flattened path. So (outputs after P, final state) = F_suffix(state at P, suffix inputs).
2. *Chunking invariance.* THM-A2 Theorem 3 holds for every partition into chunks (ragged, resets anywhere, including on
   either side of a boundary). Splitting the aligned chunk at L_P therefore changes only rounding. A node with ℓ = 0 maps
   its IN state to its OUT state unchanged, and its adjoint passes the costate through (H̄0 = Φ).
3. *Tree = flattened, forward.* Induct over nodes in topological order using 1 and 2. The `win` recursion is the
   associative "concatenate, keep the last K−1 rows" of Theorem 5(a), so windows reach across several short or empty
   edges correctly.
4. *Backward.* 1–3 give Π_λ∘G = F_λ∘Π_λ as functions (leaf OUT states included, so direct leaf costates are covered).
   Transposing the derivative gives tree gradient = Σ_λ Π_λ^T(path gradient). `tree_backward` is reverse mode over the
   node graph: a node's OUT state feeds every child's IN state, so its costate is the sum of the children's IN costates,
   **H̄_out(v) = Σ_children H̄0(child)** (+ Φ at a leaf) and **W̄_out(v) = Σ_children X̄0(child)**. The node adjoint is
   `adjoint_chunked` with Φ := H̄_out(v) (THM-A2 Thm 1, direct final-state cotangent), followed by the three conv
   adjoints, followed by the transposed window selection (the leftover rows of W̄_out go to the IN costate). The prefix
   backward runs once with the summed costate. This equals the sum of the B per-branch prefix backward passes because the
   adjoint is linear in (ȳ, Φ, W̄) for a fixed forward.
5. *Resets at a fork are exact zeros.* If a child's first token has r = 1, then γ = 0 there and its H̄0 = γ_1Λ_1 = 0. All
   window masks are 0, so its X̄0 = 0. Both are bitwise 0.0 in floating point (`test_reset_at_fork_gives_exactly_zero_costate`).
6. *Keeping the prefix chunk whole is also exact.* As an alternative to splitting, the mid-chunk fork state is the
   carry-out of the truncated chunk [s, L_P]. The summed branch costate is injected by `chunk_backward` of that truncated
   chunk with Ȳ = 0 and Lin = Φ, added to the whole chunk's adjoint. This is linearity again
   (`test_mid_chunk_state_and_costate_injection_without_splitting`, every interior m, resets included).

**Verification** (`test_h1tree.py`, binary64, relative tolerance 1e−12):
- (a) 96 random 7-node trees: K ∈ {3,4,5}; C ∈ {2,3,4,8}; global and local alignment; gate and dskip on/off; edge lengths
  0..2C+1; reset probability 0.15; random X0 windows (some rows from an earlier document); random H0; random per-leaf
  costates on H and the windows. Compared with flattened aligned-chunk paths (worst 3.9e−15) and with the flattened
  sequential recursion (4.5e−15). Every output, final state, per-node cotangent (q^x, q^b, q^c, a, z), parameter
  cotangent and root costate is checked.
- (b) Chain split at every P = 0..17 with C = 5 (every fork phase) and resets near the split. The prefix's OUT costate
  equals the complex-step derivative of the suffix loss with respect to each window and to H_P.
- (c) Complex step along random directions for all 16 input groups on 4 trees (worst 3.2e−15), and on every single
  coordinate of a 5-node tree with a reset inside the prefix and one exactly at a fork.
- (d) Reset at a fork, including across an empty edge, gives bitwise-zero H and window costates. A continuing child gives
  nonzero ones.
- (e) The tree forward is **bitwise** equal to the flattened forward run on the tree's chunk grid, so a fork only inserts
  a chunk boundary.
- (f) The cost model never exceeds the flattened cost (60 random trees, both alignments).

**Cost** (per head, A2 §8.1 chunk multiplies with α = 1, conv 2K(p+2n) per token forward and 6K(p+2n) backward;
K = 4, C = 64, n = p = 64, B = 4 branches of 512 tokens, fork at L_P = N + 17, so mid-chunk; `h1_cost.json`):

| L_P | tree / flattened fwd | tree / flattened bwd | aligned-restart / tree fwd | aligned-restart / tree bwd |
|---|---|---|---|---|
| 1041 | 0.4908 | 0.4903 | 1.0262 | 1.0270 |
| 2065 | 0.3949 | 0.3946 | 1.0196 | 1.0202 |
| 4113 | 0.3307 | 0.3305 | 1.0130 | 1.0134 |
| 8209 | 0.2928 | 0.2926 | 1.0078 | 1.0080 |
| 16401 | 0.2720 | 0.2720 | 1.0043 | 1.0045 |
| 32785 | 0.2612 | 0.2612 | 1.0023 | 1.0024 |

"Aligned-restart" is an engine that can resume branches only from aligned boundary states, so each branch re-runs the
prefix tail [⌊L_P/C⌋C, L_P). Taking the state mid-chunk saves exactly that work.

Claim, PROVED: in multiplies, tree ≤ Σ over flattened paths, for both alignments. Each node is computed once. The per-chunk
count c²(αn + p) + 2cnp is linear plus a superadditive quadratic. A partition of a path into pieces of length ≤ C never
has a larger Σc² than the greedy aligned one (the aligned vector majorises it, and c² is convex). Linear terms are equal.

Zero regression at N = 1024: a tree with no branching is a chain. With global alignment and the bounds of the plain
sequence, it performs exactly the flattened chunk grid apart from extra boundaries at node edges, and those never cost more.
The fork state and costate add 2·[(K−1)(p+2n) + np] scalars per head per fork.
Implementation note: the reference `node_backward` recomputes the node's whole forward, Y included, from the IN state.
That keeps it simple. A production engine would retain the per-node chunk boundary states (A2 scheme (ii)) or recompute
only the transfers. Y must be recomputed or kept whenever the gate is on, because z̄ needs y.

## 13. Cross-check of `verify/test_thm_a3_gated_shortconv_branch_algebra.py` (read-only import)

`crosscheck_verify_a3.py` / `.log`:
- (i) `conv_forward` / `conv_backward` against the independent `a3conv.py`: 72 configurations (K ∈ {3,4,5}; static,
  self, stream; (act, gate) ∈ {(silu, T), (id, F), (silu, F), (id, T)}; 1 or 3 segments; nonzero X0). Worst |Δy| = 8.9e−16,
  worst relative Δ(gradient) = 6.6e−16 over x, X0, bias, w or Wf/bf (their Wf [K·D, Din] is my Wf [K, D, Din]
  reshaped), z, e.
- (ii) Their Mamba-type `block_forward` / `block_backward` (3 convs + `forward_seq` / `adjoint_seq`) against
  `h1tree.node_forward` / `node_backward` with C ∈ {sequential, 3, 4, 7}: worst absolute difference 7.1e−15 over outputs,
  H_T, ā, per-stream x̄ / w̄ / b̄ias / X̄0 and H̄0.
- (iii) Their `predicted_rank` (Σ_c min(r, k*_c)) against complex-step Jacobian ranks from my code: 18/18 random static
  cases with random trailing-zero taps and window segment splits.

No discrepancy found. One scope note: for dynamic filters, `predicted_rank` uses k*_c = K−1, which is right
for generic W_f. The exact value is the last tap whose row (W_f[k,c,:], b_f[k,c]) is nonzero (§5(b)).
