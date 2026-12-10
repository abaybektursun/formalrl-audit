# coord1 wave 2 (math-swarm-1-semisep-divergences) — common spec for subagents: problems A3 and D2

## 0. Hygiene (binding)
- Work ONLY under `/workspace/claude-work/scratch/coord1/<your-agent-name>/` (scripts, data) and write your final report
  as ONE markdown file `/workspace/claude-work/notes/coord1/<REPORT-NAME>.md` (name given in your brief). If a `.md`
  write is refused, write `<REPORT-NAME>.txt` instead, and in any case put the essentials in your final message.
- Do NOT touch `REGISTRY.json`, `FRONTIER_QUEUE.md`, `theorems/`, `verify/`, `kills/`, `scripts/`, or other coordinators'
  directories. The coordinator integrates results and writes the gate artifacts.
- 2 shared CPU cores. Prefix runs with `OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1`, keep every script < 60 s wall, one
  heavy job at a time, no installs (numpy, scipy, sympy, mpmath, pytest are available; check before using cvxpy/numba/z3).
- Label every statement PROVED (give the proof), VERIFIED NUMERICALLY (precision, inputs, script path, seed), or
  CONJECTURED. Counterexamples and failed bounds are valuable results. Do not round numbers in your favour.
- `verify/float_formats.py` (read-only): `rn_1_8_7` (RNE to 8 significant bits, bfloat16), `sr_1_8_7(x, rng)`,
  `matmul_1_8_7_acc32(a, b)` (operands rounded to (1,8,7), binary32 accumulation). u8 := 2^-8 (unit roundoff of
  rn_1_8_7), u32 := 2^-24, γ_k := k·u32/(1 − k·u32).
- Required sizes for complexity tables: N (sequence length or rows) ∈ {1024, 2048, 4096, 8192, 16384, 32768}; a
  "crossover guard" must guarantee zero regression at N = 1024 against the plain baseline.
- Related finished work you may read (do not edit): `theorems/THM-A2-zero5d-chunked-adjoint.md` (chunked SSM scan,
  boundary states/costates), `theorems/THM-D1-streaming-divergence-monoids.md` (streaming divergence monoids, minimality
  lemma for differentiable block summaries, low-mantissa non-negative forms), `verify/test_thm_d1_*.py`.

## 1. Problem A3 — dynamic causal short-filter convolutions, gating, branched prefixes
Per channel c = 1..D (depthwise), steps t = 1..T, taps K ∈ {3, 4, 5}. Input x_t ∈ R^D, initial conv state
X0 = (x_{2−K}, …, x_0) (K−1 vectors; zero by default), optional segment ids σ_t (packed documents: taps never cross a
segment boundary, i.e. multiply tap k by [σ_t = σ_{t−k}]).
- static filter: v_t = bias + Σ_{k=0}^{K−1} w_k ⊙ x_{t−k}
- dynamic (input-dependent) filter: w_{t,k} = (W_f x_t + b_f)_{k,·} (a projection R^D → R^{K×D}), v_t = bias + Σ_k w_{t,k} ⊙ x_{t−k}
  (variants worth covering: w_t depends on x_t only; w_t depends on a separate input stream e_t)
- gated nonlinearity: y_t = act(v_t) ⊙ g_t with act ∈ {SiLU, identity}, gate g_t = SiLU(z_t) from another stream z_t
  (Mamba-style "conv1d + SiLU, then gate"); variant y_t = act(v_t) (no gate).
Required: (i) forward and exact reverse-mode adjoint (x̄_t, w̄ or W̄_f, b̄_f, b̄ias, z̄_t, X̄0) with segment masks;
(ii) workspace-minimal fused forward+backward (what must be stored between passes; recompute v_t from x in backward;
streaming with a ring buffer of K−1 rows); (iii) exact prefix-boundary factorisation: a sequence split at P continues
from the boundary state (last K−1 inputs, masked by segment) and the cotangent flowing back into the prefix is K−1
vectors; minimality of this state (Hankel/Jacobian-rank argument, generic w_{K−1} ≠ 0); (iv) B continuation branches
sharing a common prefix P, and more generally an arbitrary radix tree of segments (edges may be SHORTER than K−1, so a
branch's boundary state reaches back across several tree levels): tree evaluation equals flattening each root-to-leaf
path, prefix cotangents are the sum over branches; (v) composition with the A2 SSM scan (Mamba block: conv on the
inputs feeding x, B, C of the scan): combined boundary state = conv window + SSM state.
Cost: per token per channel, forward 2K flops (+ activation), backward recompute 2K + x̄ 2K + w̄ 2K; tree vs flattened
cost (shared prefix computed once); context-parallel sharding of T over P workers: halo of K−1 vectors per boundary
forward and K−1 cotangent vectors backward.

## 2. Problem D2 — top-K teacher + residual tail
Student logits x ∈ (−τ, τ)^M (softcapped, as in D1), p = softmax(x), fully computable by streaming over coordinates.
Teacher q = softmax(y) is NOT available: an oracle sends only the index set I (|I| = K ∈ {32, 64, 128}, the K largest
teacher logits), the values y_I, and the scalar log Z_q. Then q_I is exact and the tail mass ε := 1 − Σ_{i∈I} q_i is
known; for j ∉ I only constraints are known: 0 ≤ q_j ≤ c := min_{i∈I} q_i (top-K property), Σ_{j∉I} q_j = ε, and, if
the teacher is softcapped at τ_q, q_j ≥ ℓ := e^{−τ_q}/Z_q. Feasible set Q := {q_tail : ℓ ≤ q_j ≤ c, Σ q_j = ε} (a
capped simplex). Losses of interest: KL(q‖p) (forward distillation), KL(p‖q), skew JSD, general D_f, and their
gradients w.r.t. the student logits x (exact formulas: ∂KL(q‖p)/∂x_j = p_j − q_j, etc.).
Candidate reconstructions: uniform tail q̂_j = ε/(M−K); student-shaped tail q̂_j = ε p_j / p_tail (p_tail = Σ_{j∉I} p_j);
anything else you find.
Candidate statements to prove/refute: (a) for every permutation-invariant convex loss L(q_tail, q̂) the minimax
reconstruction min_{q̂} max_{q∈Q} L is the uniform tail (symmetrisation); (b) the student-shaped tail is the
I-projection: it minimises D_f(p‖q̂) over all reconstructions consistent with (q_I, ε) for EVERY f simultaneously, the
minimum equals the (K+1)-bucket divergence D_f^{K+1} (buckets I ∪ {tail}), and D_f^{K+1} ≤ D_f(p‖q) for every true q
(data processing); the cap c can make it infeasible — what then; (c) exact range [min_Q, max_Q] of D_f(p‖q) and the
minimax value estimate (midpoint); max over Q at vertices of the capped simplex; (d) gradient-bias bounds in terms of ε
(ℓ1 ≤ 2ε, ℓ2, ℓ∞), tightness; reverse KL needs ℓ > 0 (softcap) — give the bound; (e) a (K+1)-bucket streaming monoid
(statistics: tail partition sum Z_tail accumulated DIRECTLY plus the K gathered student logits) with exact cotangents
from K+2 broadcast scalars, minimality of its dimension, shard merge; (f) precision: p_tail = 1 − Σ_I p_i and
ε = 1 − Σ_I q_i cancel catastrophically when the tail is small — quantify under binary32/(1,8,7) and give the fix (direct
Z_tail accumulation; oracle sends log ε or log Z_tail instead of log Z_q).
