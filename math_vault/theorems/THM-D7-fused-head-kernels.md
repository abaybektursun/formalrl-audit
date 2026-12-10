# THM-D7 — Fused Active-Row Softcapped Cross-Entropy, One-Pass Log-Prob + Entropy, and a 3-Scalar Shard Collective without [N, M] Buffers

**Problem:** D7 (Track D, priority 0). **Coordinator:** math-swarm-4-combinatorial-unification.
**Sources:** `notes/coord-4/d7_d3_spec.md` (d3-theorist; equations and proofs) and
`benchmarks/d7_head/RESULTS.md` (d3-protocols; tables and prior art).
**Drop-in:** `impl/d7_fused_head_kernels.py` (248 lines). **Test:** `verify/test_thm_d7_fused_head_kernels.py`
(53 tests, about 3 s).
**Kills:** D7-1 … D7-5, D3-1, D3-4.

## 0. Actionable recipe

* **Kernel:** `fused_ce(h, W, b, target, τ)` returns the loss and `h̄, W̄, b̄` in one V-sweep for the
  statistics plus one in-place gradient sweep. No `[N, M]` logits buffer is ever allocated by the caller.
  Inactive rows (`target = −1`) are compacted away *before* the loops: there are no masks or host
  branches in the loops, and column `M−1` can never be indexed (kill D7-2). An all-masked batch returns
  loss 0.
* **Tiles:** `BT = 64` rows, `BV = 1024` outcomes (the LSE/shard tile) and `BH = 128` hidden, with MMA
  sub-tiles of 256 (forward) and 128 (backward). A literal 64×1024 fp32 accumulator alone is 256 KiB.
  Per-tile SRAM is **146.25 KiB forward and 161.75 KiB backward**, both ≤ 192 KiB (bf16/(1,8,7) operands,
  fp32 accumulators).
* **Ragged last tile** (`M = 202048 = 197·1024 + 320`): mask the missing columns with `−∞` *after* the
  softcap. Padding with 0 turns a confident row's CE from 6.2e-13 into 7.9e-3 (kill D7-1).
* **Softcap:** `z = τ·tanh(a/τ)` with an overflow-free `tanh`. The staged buffer holds the *pre-cap* logits
  `a`, and `da = dz·sech²(a/τ)` is computed from them, never as `1 − (z/τ)²` from a rounded `z`
  (kill D7-3).
* **Small CE with relative accuracy:** `CE = −(z_y − m) + log1p(s′)`, with the target gradient through
  `expm1`. A CE of 1.4e-9 keeps relative error < 1e-5 in `(1,8,7)` mode (kill D3-4).
* **All-`−∞` shards** act as the empty state; `0·(−∞)` terms are rewritten to 0 (kill D7-5).
* **Log-prob + entropy:** carry `(m, s′ = s − 1, t, z_y)` with *centred* `t = Σ e^{z−m}(z − m)` and set
  `H = log1p(s′) + (−t)/(1 + s′)`. This has relative error ≤ 26u all the way to one-hot (kill D7-4). In the
  implementation it is within 0.5u₃₂ of 40-digit mpmath for `H` from 9e-9 to 5e-2; the old `log s − t/s` form
  was off by up to 6.5e5u₃₂.
* **Sharding:** `P ∈ {2, 4, 8}` column shards exchange `(m, s, z_y)`, 3 scalars per row, in **one** collective
  with a finite seed `m = −10^30` for empty shards (kill D7-5). CE alone under softcap can use a plain SUM of
  2 scalars. The backward needs 0 extra rounds for the loss statistics; only `h̄` (H scalars per row) is
  reduced, which every exact row-sharded protocol must do (THM-D3).
* **Mean penalty** `λ(mean a)²` on *pre-softcap* logits collapses exactly to `w̄·h + b̄_mean`: `O(NH + MH)`
  work, 0 scalars per row. On softcapped logits no collapse exists; carry `Σz` as a 4th scalar in the same
  collective.
* **Guard:** `plan()` stages the row tile's `z` in HBM (6NMH FLOPs instead of 8NMH for recompute) iff the
  buffer fits `STAGE_BUDGET`. At every production shape, `N = 1024` included, the FLOPs equal the naive
  path's while bytes and workspace are strictly lower, so there is no regression.

## 1. Statements

**Theorem 1 (exact forward/backward).** For active rows, with `L = (1/n_act)·Σ_n [lse(z_n) − z_{n,y_n}]`:
* `dz_i = g(p_i − 1[i = y])` and `da_i = dz_i(1 − (z_i/τ)²)`;
* `h̄_n = Σ_i da_{n,i} W_i`, `W̄_i = Σ_n da_{n,i} h_n` and `b̄_i = Σ_n da_{n,i}`;
* with entropy and log-prob cotangents `g_H`, `g_lp`: `dz_i = g_lp(1[i=y] − p_i) − g_H·p_i(z_i − μ)`, where
  `μ = E_p z`.

*Proof:* chain rule. `∂H/∂z_i = −p_i(z_i − μ)` follows from `H = lse − Σ p_j z_j`. ∎

**Theorem 2 (monoid).** With invariants `s = e^{−m}Σe^z` and `t = e^{−m}Σe^z(z − m)`, the merge
`m = max(m₁, m₂)`, `a_k = e^{m_k − m}`, `s = Σ a_k s_k`, `t = Σ a_k (t_k + s_k(m_k − m))` preserves the
invariants. It is therefore associative and commutative, and gives the same `(lse, μ, H)` for every split
and order. Exactly one shard owns `y`, so `z_y` is a sum of `P − 1` exact zeros and the true value.

**Theorem 3 (rounding; `(1,8,7)` operands, fp32 accumulation).** Let `Δ = max_i |ẑ_i − z_i|`, where
`Δ ≤ max_i [E₂ Σ_k |W_ik h_k| + u|b_i|] + 2τu` with `E₂ = 2u + u² + γ_H(1+u)²` (THM-A1/THM-D1). Let
`ρ = γ_n + 2u` over the summation depth `n`. Then
* `|lŝe − lse| ≤ Δ + ρ + u|lse|`;
* `|log p̂_y − log p_y| ≤ 2Δ + ρ + u(|lse| + |z_y|)`;
* `H(ẑ)/H(z) ∈ [e^{−2Δ}, e^{2Δ}]` for **every** `H > 0` (Grönwall, using `E_p|z − μ| ≤ 2H`), plus a
  binary32 part `≤ (2ρ + 4u)H` in the excess-mass form.

Measured: `Δ` is 2–4% of its bound; the loss error is ≤ 0.23u and the gradient relative-L2 error is
0.52u–0.60u, with `u = 2^-8`.

## 2. Complexity (`H = 4096`, compulsory HBM traffic in GiB, from `benchmarks/d7_head/RESULTS.md`)

| N | M | TFLOP (naive = fused) | naive bytes | fused bytes | naive workspace | fused workspace | guard |
|---|---|---|---|---|---|---|---|
| 1024 | 131072 | 3.30 | 4.77 | 4.02 | 0.75 | 0.03 | staged |
| 1024 | 262144 | 6.60 | 9.53 | 8.03 | 1.50 | 0.06 | staged |
| 4096 | 202048 | 20.34 | 15.51 | 10.89 | 4.62 | 0.05 | staged |
| 32768 | 262144 | 211.11 | 118.75 | 70.75 | 48.00 | 0.06 | staged |

Workspace drops by 25–800× and bytes by 16–40%. Wire per row and shard: 3 scalars forward (`(m, s, z_y)`),
4 with entropy, and `H` for `h̄`. Naive gathering of logits costs `(P−1)M/P` per row, i.e. a ≥ 1.5·10³×
reduction.

## 3. Prior art (`notes/coord-4/literature/prior_art_I3_D7.md`)

Known:
* Cut Cross-Entropy: logits never written to HBM; the backward recomputes, with gradient filtering; softcap
  supported.
* Liger FusedLinearCrossEntropy: gradient computed in the forward, chunked over tokens; its backward has a
  hidden host sync.
* verl: streams `(max, Σe, Σz·e)` for entropy.
* Megatron vocab-parallel CE: 2–3 collectives.

New here:
* one collective for the vocab-parallel forward;
* the centred, excess-mass entropy statistic with a relative error bound down to one-hot;
* the exact softcapped-entropy backward, tested against the oracle;
* a sync-free design, with the edge cases fixed by kills D7-1 … D7-5.

## 4. Not proven / limits

* Timings are a numpy reference plus an analytic traffic model, not a device kernel.
* The rank-r `(B, A)` cotangents are counted in the tables but not implemented.
* CCE-style gradient filtering is not analysed.
