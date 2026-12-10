# THM-C1 — Packed gated-bilinear routed bank: lean saved state, exact recompute frontier, segmented bias adjoints

**Problem:** C1 (priority 0). **Worker:** `math-swarm-2-minimax-bilinear` (implementation and Pareto analysis by the
`impl-c1` sub-worker on top of the THM-C2 Part I algebra; reviewed, made self-contained and registered by the coordinator).
**Drop-in:** `impl/c1_packed_gated_bilinear.py` (205 lines, numpy only). **Gate 2:**
`verify/test_thm_c1_packed_gated_bilinear.py` (12 tests, ≈ 3.4 s). **Gate 3:** `benchmarks/c1_packed/c1_pareto.py` →
`c1_pareto.json` (192 configurations).

## Model

`y_i = Σ_{t: row_t = i} w_t (D_r h_t + d_r)`, `h_t = φ(G_r x_i + g_r) ⊙ (U_r x_i + u_r)`, `r = op_t`; packed weights
`GU_r = [G_r; U_r] ∈ ℝ^{2M×d}`, `gu_r = [g_r; u_r]`; `φ` = SiLU `zσ(βz)` or softcap `τ tanh(z/τ)`. Routing is COO
`(rows, ops, w)`: ragged, repeated `(row, op)` pairs and `w = 0` allowed. Production shapes: `H = d = M = p ∈ {2880, 4096}`,
`E ∈ {32, 128}`, `K ∈ {2, 4, 8}`, `N ∈ {1024, …, 32768}`.

## Exact cotangents (THM-C2 Theorem 4.1 with `A = I`, plus the output bias `d_r`)

Per bucket (`Ȳ⁰ = ȳ[I_r]`, unweighted): `H̄⁰ = Ȳ⁰D_r`; `Z̄G = w ⊙ H̄⁰ ⊙ φ'(ZG) ⊙ ZU`; `Z̄U = w ⊙ H̄⁰ ⊙ φ(ZG)`;
`D̄_r = (wȲ⁰)ᵀH`; `[Ḡ_r; Ū_r] = Z̄ᵀX_r` (**one** GEMM over `2M`); `X̄_r = Z̄·GU_r` (one GEMM), then an accumulating
scatter into `x̄`; `w̄_t = ⟨H̄⁰_t, H_t⟩ + ⟨ȳ_{row_t}, d_r⟩` (valid at `w_t = 0`); **segmented bias adjoints** `[ḡ_r; ū_r] =
Σ_{t∈bucket} Z̄_t`, `d̄_r = Σ_{t∈bucket} w_t ȳ_{row_t}` as contiguous CSR segment sums (counting sort: `2NK + E` index
operations, THM-C2 Prop III.5) — no one-hot matrix anywhere (a source-scan test enforces it).

## Algorithm and tile budget (`BM, BN, BK = 128, 128, 64`; 16-bit operands, binary32 accumulators)

Forward, per non-empty bucket:
* **K1** packed GEMM `Z = X_r·GU_rᵀ` with rows permuted so that output tile `c` is `[G_{c-block}; U_{c-block}]` (64 gate +
  64 up columns), epilogue `+bias`, writes `Z = [ZG | ZU]` (the saved state) and `H`. Working set `2(BM·BK + BK·BN) +
  4·BM·BN + 2·BM·BN/2` = **112 KiB**.
* **K2** `Y = rn(H)·rn(D_r)ᵀ` (96 KiB); `y += w(Y + d_r)` by accumulating scatter.

Backward, per bucket: re-run K1 if the bucket is in the recompute set; **K3** (fused, row tile × 64-column `M`-tile):
load `ZG, ZU`, recompute `f, φ', H` once (SiLU: one sigmoid gives `φ` and `φ'`; softcap: one tanh), one loop over `p` in
`BK` chunks accumulating both `H̄⁰ += Ȳ·D` and `D̄ += (wȲ)ᵀrn(H)`, then the `w̄` partial, then overwrite `Z` in place by
`Z̄` (**152 KiB**, the maximum; a module-level assert enforces ≤ 192 KiB); **K4** `[Ḡ; Ū] = rn(Z̄)ᵀrn(X_r)`; **K5**
`X̄_r = rn(Z̄)·rn(GU_r)` and scatter. `engine=True`: every GEMM operand rounded by `rn_1_8_7` (once per pass, entrywise ⇒
identical to per-tile rounding), binary32 accumulators/state/epilogues; `engine=False`: binary64 throughout.

## The workspace–FLOP frontier (per routed entry, `2pqr` FLOPs)

Training FLOPs `F₀ = 12Md + 6Mp` (forward `4Md + 2Mp`, backward `8Md + 4Mp`); recomputing one entry costs `4Md`.

| policy | saved scalars / entry | extra FLOPs |
|---|---|---|
| naive tape (`X_r, Z, F, H, Y_r`) | `d + 4M + p` | 0 |
| conventional `[N, 2M] + [N, M]` (Z and H) | `3M` | 0 |
| **lean** (Z only) | `2M` | 0 (two extra multiplies per `(t, j)`, no transcendentals) |
| bucket-subset recompute, fraction `θ` | `2M(1 − θ)` | `θ·4d/(12d + 6p) = 2θ/9` at `p = d` |
| none | 0 | `+22.2 %` |

* **(P1) PROVEN.** Lean strictly dominates the conventional and the "full" state: same GEMM FLOPs, 2/3 of the bytes; the
  conventional state must re-evaluate `σ` for `φ'` anyway. (`FULL_STATE = False`; with dense weights "full" = lean.)
* **(P2) PROVEN** (THM-C2 Prop 5.1). Any continuous entrywise saved state with zero contraction recompute needs 2 scalars
  per `(t, j)`; lean attains it.
* **(P3) PROVEN in the classical GEMM model.** Below lean every missing pre-activation scalar costs its length-`d` dot
  product (`2d` FLOPs), so the frontier is the straight line lean → none; bucket-subset checkpointing attains it up to
  bucket granularity via an exact subset-sum (`plan_recompute`, bitset DP, checked against brute force on 200 instances).
  Winograd-type preconditioned inner products are outside the model (strictly-below-the-line is open in general).
* **(P4) PROVEN.** Recompute is bit-identical to lean in both precisions (deterministic K1 re-run; `array_equal` in tests).

**Answer to "> 45 % saved workspace at < 10 % FLOPs".** Against the conventional `[N,2M] + [N,M]` buffers, lean alone saves
33.3 % at 0 % FLOPs; 45 % needs `θ ≥ 0.175` (+3.89 % FLOPs); the best inside the 10 % budget is `θ = 0.45`: **63.3 % saved
vs conventional, 81.7 % vs the naive tape**. Measured on random routing (`c1_pareto.json`): `H = 2880, K = 4, N = 32768`:
conventional 4.530 GB, lean 3.020 GB, 45 %-policy 2.464 GB (`E = 32`, 45.6 %, +4.09 %) / 2.491 GB (`E = 128`, 45.0 %,
+3.89 %), 10 %-policy 1.661 GB (`E = 128`, 63.3 %, +10.00 %); `H = 4096`: 6.442 / 4.295 / 2.362 GB. Every one of the 192
configurations reaches ≥ 45 % at < 10 % and ≥ 62 % at the 10 % budget.

**Guard (copy-paste).** `RECOMPUTE_MIN_ROWS = 256` (K1 recompute has arithmetic intensity ≈ `N_r` FLOP/B; machine ridge
≈ 150–300): smaller buckets are never recomputed unless the budget is infeasible without them. Default
`state_budget_bytes=None` ⇒ lean ⇒ **0 % FLOP regression at every N**; at `N = 1024`, `E = 128` the guarded 10 % policy
recomputes nothing (33.3 % cut, +0 %). Peak backward extra for recompute: one transient bucket, `max_r N_r·2M·4` B.

**Wire (expert-parallel).** Forward `nnz·(d + p)`, backward `nnz·(p + d)` scalars; recompute adds 0 wire if the expert
shard keeps `X_r` (else `+nnz·d` wire instead of `+d` state per entry).

## Rounding

* binary64 mode vs the THM-C2 dense row-looped oracle (`verify/c2_ref.py` with zero low-rank part, scale-1 code blocks,
  `d_r` added analytically): max-abs error `≤ 5.7·10⁻¹⁴` on `y` and every cotangent `(x, w, G, U, D, g, u, d)`, SiLU and
  softcap; complex-step dot-product test `< 10⁻¹¹`; edge dims `d = p = 70` (not a multiple of `BK`), `M = 150` (not a
  multiple of 64), a 140-row bucket (> `BM`), empty bucket, repeated route, zero weights (`w̄ ≠ 0` there).
* **Engine forward (PROVEN, componentwise).** With `ε_z = (2u + u² + γ_{d+1}(1+u)²)(|W||x| + |b|)`,
  `ε_h = Lε_g(|zu| + ε_u) + |φ|ε_u + O(u₃₂)` then `ε_h ← ε_h + u(|h| + ε_h)` (`L = sup|φ'|` = 1.0999 SiLU, 1 softcap):
  `|ŷ − y| ≤ Σ_t |w_t|[|D|ε_h + (u(1+u) + γ_M)|D|(|h| + ε_h)]` + binary32 epilogue/scatter terms; measured max
  err/bound 0.016.
* **Engine cotangents (MEASURED, not proven):** relative L2 error 0.87–1.08`u`, asserted `< 2u`, including the production
  width `H = d = p = M = 2880`, `E = 32` with 29 empty buckets.
  **Exception (kill C1-K1):** softcap with small `τ` (0.1) in saturation reaches `≈ 5u` because `φ' = 1 − t²` cancels in
  binary32; fixed in the drop-in by the cancellation-free form `φ' = 4e/(1+e)²`, `e = exp(−2|z|/τ)` (binary32 relative
  error of `φ'` at `τ = 0.1`: 13.5 → `2·10⁻⁶`; C1 + C6 suites still pass).

## Follow-ups (appended to FRONTIER_QUEUE.md)

C1-F1 lean16 (store `Z` in (1,8,7): half the bytes at 0 FLOPs, not gradient-exact — bound it within 2× the engine bound);
C1-F2 fused recompute + `X̄` weight stream (reads `W` once in the backward; needs `W` panels of `BN·d·2` B = 720 KiB at
`d = 2880`, i.e. L2 residency — traffic-model proof); C1-F3 rigorous componentwise cotangent bound replacing the measured
`2u`, and row-tile-granular recompute to remove bucket quantisation (45.6 % vs 45.0 %).
