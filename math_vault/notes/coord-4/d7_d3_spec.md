# D7 specification and the practical part of D3 (coord-4, d3-theorist)

This note matches `impl/d7_fused_head_kernels.py` (d3-protocols). Notation is per row:
- h ∈ R^H, W ∈ R^{M×H} (row i = outcome i), b ∈ R^M;
- a = W h + b, z = τ tanh(a/τ), p = softmax z, y = target (y = −1 means inactive);
- n_act = #active rows; u_b = 2^{-8}, the unit roundoff of (1,8,7) (its machine epsilon is 2^{-7}); u = 2^{-24}, binary32.

Two scratch checks back the precision claims:
- `scratch/coord-4/d3-theorist/d7_entropy_forms.py`: entropy forms in binary32 vs a 50-digit reference.
- `scratch/coord-4/d3-theorist/d7_operand_bound.py`: (1,8,7)-operand bounds vs binary64.

## 1. Active-row softcapped CE: forward and in-place-grad backward

**Forward.** Over active rows only, L = (1/n_act) Σ_n [lse(z_n) − z_{n,y_n}], where lse = m + log s, m = max_i z_i and
s = Σ_i e^{z_i − m}.

**Backward.** These are exact; g = 1/n_act for the mean reduction.

    dz_i = g (p_i − 1[i = y]),          p_i = e^{z_i − lse}
    da_i = dz_i (1 − (z_i/τ)²)          (d/da τ tanh(a/τ) = 1 − tanh² — computed from z, no second tanh)
    h̄_n  = Σ_i da_{n,i} W_i,    W̄_i = Σ_n da_{n,i} h_n,    b̄_i = Σ_n da_{n,i}

- Inactive rows get h̄ = 0 and contribute nothing to W̄ or b̄. They are removed by compaction before the loops, so the
  loops have no masks and no host branches.
- The sum Σ_i dz_i = 0 is a free check of the result.

**Tile loop nest.** Logical tiles are BT = 64 rows, BV = 1024 outcomes (the LSE/shard granularity) and BH = 128 hidden.
MMA sub-tiles of a V tile are 256 in the forward and 128 in the backward, because a literal 64×1024 fp32 accumulator is
already 256 KiB. Operands are (1,8,7); accumulation is binary32.

    for row tile R (BT rows, active only):
      state[BT] = seed (m = −1e30, s = s' = t = zy = zs = 0)
      for V tile (BV outcomes), for sub-tile S (256):
        acc[BT,256] = Σ_{k-tiles BH} h[R,k] · W[S,k]ᵀ      (fp32 acc)
        z = τ tanh((acc + b[S])/τ);  store z → Zbuf[R,S]    (staged, fp32, [BT, M_local])
        state = merge(state, tile_stats(z))                  (§2)
      [collective over shards: §3]  →  lse, μ per row
      for V tile, sub-tile S (128):                          (in-place: Zbuf[R,S] is overwritten by da)
        Zbuf[R,S] ← da = (g_lp(1[i=y] − p) − g_H p (z − μ) + g_mean)(1 − (z/τ)²)
        b̄[S] += Σ_rows da
        for k-tile: h̄[R,k] += da·W[S,k];  W̄[S,k] += daᵀ·h[R,k]

**Per-tile SRAM** (bf16 operands, fp32 accumulators, no double buffering):

| nest | tiles | bytes |
|---|---|---|
| forward | h 64×128×2 + W 256×128×2 + acc 64×256×4 + b 256×4 + state 64×5×4 | 149 760 B = **146.25 KiB** |
| backward | da 64×128×2 + h 64×128×2 + W 128×128×2 + h̄ 64×128×4 + W̄ 128×128×4 + b̄ 128×4 + state 64×5×4 | 165 632 B = **161.75 KiB** |

Both are below 192 KiB. The h̄[R, all k] and W̄[S, all k] accumulators are read-modify-write in HBM per (S, k) step;
only one BH slice is resident.

Zbuf costs BT·M_local·4 B, e.g. 64 MiB at M = 262144 and P = 1. It removes the recompute GEMM, giving 6NMH instead of
8NMH. `plan()` stages iff the buffer fits STAGE_BUDGET, so N = 1024 is never slower than the naive materialised path.

## 2. Single-pass selective log-prob + entropy monoid

The state is (m, s, t, zy) with **centred** t := Σ e^{z_i−m}(z_i − m) ≤ 0.

    merge: m = max(m₁, m₂), a_k = e^{m_k − m},  s = a₁s₁ + a₂s₂,  t = Σ_k a_k (t_k + s_k(m_k − m)),  zy = zy₁ + zy₂
    finalise: lse = m + log s,  log p_y = zy − lse,  μ := E_p z = m + t/s,  H = log s − t/s

*Proof.*
- Invariants: s = e^{−m}Σe^{z} and t = e^{−m}Σe^{z}(z − m). Re-basing to a new m multiplies each term by e^{m_k − m}
  and adds (m_k − m) to the centred value.
- H = −Σ p_i(z_i − m − log s) = log s − t/s.
- Any bracketing gives the same invariant sums, so the merge is associative and commutative.

**Exact backward** for upstream cotangents g_lp of log p_y and g_H of H:

    ∂ log p_y/∂z_i = 1[i=y] − p_i,    ∂H/∂z_i = −p_i (z_i − μ),
    dz_i = g_lp (1[i=y] − p_i) − g_H p_i (z_i − μ),    da_i = dz_i (1 − (z_i/τ)²)

*Proof.* H = lse − Σ_j p_j z_j. Then ∂lse/∂z_i = p_i and ∂(Σ_j p_j z_j)/∂z_i = p_i + p_i z_i − p_i μ. ∎

- Per active row, 2 floats are saved (lse, μ); there is no [N, M] buffer.
- Each element costs one exp, which the forward reuses for s and t.

**Recommended refinement (precision, §4): carry the excess mass s' := s − 1** in place of s, excluding exactly one
arg-max term.
- Branch-free tile form: s' = Σ_i e^{d_i}·[d_i < 0] + (#{d_i = 0} − 1).
- Merge, with select rather than branch: s' = s'_big + a_small(1 + s'_small).
- Finalise: log s = log1p(s'), H = log1p(s') + (−t)/(1 + s').
- Both terms are ≥ 0, so nothing cancels.

## 3. P-shard collective (m, s, z_y): exactness, empty shards, backward

Shard k owns an arbitrary set O_k of outcomes; any split is allowed, including O_k = ∅ and ragged sizes. Its state is
(m_k, s_k, zy_k) with:
- m_k = max_{O_k} z, or the seed −1e30 if O_k is empty;
- s_k = Σ_{O_k} e^{z − m_k};
- zy_k = z_y·1[y ∈ O_k].

**Exactness.** The merge preserves s = e^{−m}Σe^{z} over the union, and exactly one shard owns y. So the merged
(m, s, zy) equals (max z, Σe^{z − max}, z_y) for every partition and every reduction order. In floating point, adding
the P − 1 exact zeros to zy is itself exact.

**Empty shards and −inf.** With the finite seed −1e30:
- against a non-empty shard, a = e^{−1e30 − m} = 0 exactly, and s_k(m_k − m) = 0·(finite) = 0;
- two empties give a = e^0 = 1 times s = 0, so the identity is preserved.

A true −∞ seed gives e^{−∞+∞} = NaN when both sides are empty. The guarded branch-free form is
a_k = where(s_k > 0, e^{m_k − m}, 0) and t-term = where(s_k > 0, s_k(m_k − m), 0). It gives the same result for every
split, with m = −∞ for an empty union. The finite seed is valid when every real logit exceeds
−1e30, which the softcap (|z| ≤ τ) guarantees. Keep the state in binary32.

**Backward: zero extra rounds for the loss statistics.** After the forward collective every shard knows lse, and μ when
entropy is used. Then dz, da, W̄_i and b̄_i on its own rows are local. The only further communication is h̄
(H scalars per row), which every exact protocol for row-sharded W needs (§5). Rank-r update W = W₀ + αBA:
- W̄₀ and B̄ rows are local: B̄_i = αΣ_n da_{n,i}(A h_n).
- h̄ picks up αAᵀR_n with R_n = Σ_i da_{n,i}B_i. Each shard adds αAᵀR_n^{(k)} to its h̄ partial, so the same reduction
  carries it.
- Ā = αΣ_n R_n h_nᵀ needs one reduction: either r scalars per row (reduce R) or r·H per step (reduce Ā). Reduce R iff
  N < H.

**Wire variants** (scalars per row and shard):

| variant | scalars | rounds | when |
|---|---|---|---|
| (m, s, zy), custom commutative op or all-gather + local fold | 3 | 1 | default; deterministic if the fold order is fixed |
| (l = m + log s, zy), logaddexp op | 2 | 1 | same information; the log/exp per merge is negligible |
| softcap static shift: s̃ = Σe^{z−τ}, zy, plain SUM all-reduce (NCCL) | 2 | 1 | CE only, τ ≤ 43 (e^{−2τ} stays normal in fp32/bf16) |
| (m) MAX, then (s, zy) SUM, standard ops without softcap | 1 + 2 | 2 | only if there is no custom op and no softcap |
| + entropy: add centred t (or s'), or use wire (l, H, zy) with the chain-rule merge below | +1 | same | entropy |

For the entropy wire, use (l, H) with the chain-rule merge. Let A be the side with the larger l, δ = l_A − l_B ≥ 0,
L₁ = log1p(e^{−δ}), w_A = 1/(1+e^{−δ}) and w_B = e^{−δ}/(1+e^{−δ}). Then

    l = l_A + L₁,   H = w_A H_A + w_B H_B + w_A L₁ + w_B (δ + L₁)

Every term is ≥ 0, so the merge is sign-definite, and μ = l − H for the backward. Do **not** use the static shift for
entropy: log s̃ < 0 and −t̃/s̃ > 0 cancel when z_max ≪ τ.

**Rank-1 coordinate-mean collapse (pre-softcap only).**
- Identity: mean_i a_i = w̄·h + b̄, with w̄ = (1/M)Σ_i W_i and b̄ = (1/M)Σ_i b_i. For R = λ(mean a)² per row, set
  c_n = 2λμ_n. Then h̄_n += c_n w̄; every row of W̄ gets the same (1/M)Σ_n c_n h_n (rank 1, local once μ_n is known);
  b̄_i += (1/M)Σ_n c_n.
- Cost: O(NH + MH) instead of O(NMH). The communication is one all-reduce of H + 1 scalars per W update, and 0 per row.
- For softcapped z no collapse exists, because tanh is nonlinear. Instead carry zs = Σz as a 4th scalar in the same
  collective; the cotangent term g_mean = 2λ·zs/M² is local.
- Selection:
  - inside the fused CE kernel, the logits are computed anyway, so +1 scalar per row in the existing collective;
  - for a standalone penalty, collapse.

## 4. Rounding bounds: (1,8,7) operands, binary32 accumulation

**(a) Logit error.** Δ := max_i |ẑ_i − z_i| ≤ max_i [E₂ Σ_k |W_ik h_k| + u_b|b_i|] + 2τu, with
E₂ = 2u_b + u_b² + γ_H(1+u_b)² (THM-A1 Thm 3(a), D1 §6). The softcap is 1-Lipschitz, and 2τu covers tanh and the
rounding of z − m.
Measured: Δ is 2–4 % of this bound at H ∈ {2880, 4096, 6656}.

**(b) LSE and log-prob.** Let ρ = γ_n + 2u, where n is the depth of the sum (sub-tile + tiles + log₂P merges).

    |lŝe − lse| ≤ Δ + ρ + u|lse|,       |log p̂_y − log p_y| ≤ 2Δ + ρ + u(|lse| + |z_y|)

This holds because lse is 1-Lipschitz in ‖·‖_∞ (its gradient p has ‖p‖₁ = 1), and ŝ = s(1 + θ) with |θ| ≤ ρ since all
terms are positive. Measured: |dlse| ≤ 0.31Δ; the binary32 part is ≤ 33u.

**(c) Entropy: a relative bound that holds all the way to p → one-hot.**
- *Logit part.* d/dλ H(z + λδ) = −Σ_i p_i(z_i − μ)δ_i, and E_p|z − μ| ≤ 2(m − μ) ≤ 2H, because H = log s + (m − μ) with
  log s ≥ 0. Grönwall gives

      H(ẑ)/H(z) ∈ [e^{−2Δ}, e^{2Δ}]      (relative error ≤ e^{2Δ} − 1, independent of how small H is).

- *Arithmetic part, excess-mass form.* s' and −t have non-negative summands, each with relative error ≤ ρ + u. Also
  log1p(x(1+θ)) has relative error ≤ |θ|, since x/((1+x)log1p x) ≤ 1. The final sum of two non-negative terms gives
  |Ĥ − H(ẑ)| ≤ (2ρ + 4u)H(ẑ).

**Which form of t avoids the one-hot cancellation** (measured worst relative error divided by u; M = 4096, P = 4,
τ = 30, rows with H from 8 down to 1.7e-17):

| H band | uncentred t = Σe^{z−m}z, H = m + log s − t/s | centred t, log s | centred t, log1p(s') (recommended) | wire (l, H) chain-rule merge |
|---|---|---|---|---|
| [0.1, 10) | 1.5e2 | 2.4 | 2.5 | 19 |
| [1e-4, 0.1) | 2.3e4 | 6.1e2 | 1.9 | 14 |
| [1e-8, 1e-4) | 1.7e7 (no correct digit) | 6.3e5 | 12 | 25 |
| < 1e-8 | 1.7e7 | 5.3e5 | 26 | 19 |

- The uncentred t has absolute error ≈ u(|m| + |μ|) ≈ 2τu, so its relative error is unbounded.
- The centred t with log s has an absolute floor of ≈ u from log ŝ when s ≈ 1.
- The centred t with excess mass s' is relative-accurate at every H.
- In practice the operand error e^{2Δ} − 1 (Δ ≈ 1e-2 here) dominates for H ≳ 1e-4. Below that, only the excess-mass
  form, or the (l, H) wire, keeps the binary32 contribution under it.

## 5. D3 practical: wire-volume table and the bounds that pick each protocol

Bytes sent per row per shard; M = 262144, logits bf16, scalars and h̄ fp32, ring collectives. Multiply by N for a step:
at N = 32768, P = 8 and H = 6656, the h̄ all-reduce moves 1.46 GB per shard and the 3-scalar forward 0.66 MB.

| P | gather full logit rows | (m,s,zy) custom AR | (m,s,zy) all-gather | (s̃,zy) SUM AR | h̄ all-reduce, H = 2880 / 4096 / 6656 | h̄ reduce-scatter, H = 2880 / 4096 / 6656 |
|---|---|---|---|---|---|---|
| 2 | 262 144 | 12 | 12 | 8 | 11 520 / 16 384 / 26 624 | 5 760 / 8 192 / 13 312 |
| 4 | 393 216 | 18 | 36 | 12 | 17 280 / 24 576 / 39 936 | 8 640 / 12 288 / 19 968 |
| 8 | 458 752 | 21 | 84 | 14 | 20 160 / 28 672 / 46 592 | 10 080 / 14 336 / 23 296 |

**Bounds that select each choice:**
1. *Gather rows vs the 3-scalar collective.* Gathering sends (P−1)M/P·2 ≥ 131 072 B per row, while the collective
   sends ≤ 84 B, a ratio of ≥ 1.5·10³. The local cotangent needs only (lse, μ), so the collective is always chosen. The
   crossover M/P < 6 never occurs.
2. *h̄ cannot be compressed below min(H, M/P) per row.* h̄ = Σ_k W_kᵀ da_k, and nobody but shard k holds W_k. With W_k
   free, the map da_k ↦ W_kᵀ da_k has rank min(H, M/P), so any smooth message from k has at least that dimension. Here
   M/P ≥ 16 384 > H, so the bound is H: send the partial h̄, never da.
3. *Reduce-scatter vs all-reduce.* A cut around shard k carries ≥ (P−1)/P·V scalars for a reduce-scatter of a V-vector
   (identity Jacobian onto the other blocks) and ≥ V for an all-reduce. The ring reduce-scatter attains (P−1)/P·V
   exactly. The ring all-reduce attains 2(P−1)/P·V, which is bandwidth-optimal (Patarasuk–Yuan 2009). **Use
   reduce-scatter iff the consumer of h̄ is row-sharded over the same P ranks (sequence parallel); otherwise
   all-reduce**, at twice the volume.
4. *Fold h̄ into the forward round, or use a second round.* The one-round fold needs 2H per row (Σ e^{z−m}c W and
   c_y W_y) and a custom op. Two rounds need 3, then H. The second round costs one latency α and saves H·4·N bytes. At
   NVLink-class α·β ≈ 1 MB and H·4·N ≥ 11.8 MB (N = 1024, H = 2880), **two rounds** are chosen at every production
   shape, so N = 1024 sees no regression.
5. *Forward collective algorithm.* The forward collective is latency-bound (≤ 84 B per row; ≤ 5.4 KB per BT tile).
   Use a butterfly / recursive-doubling all-reduce (log₂P steps, 3·log₂P scalars) or a one-shot all-gather. Ring
   (2(P−1) steps) is the wrong choice at this size.
