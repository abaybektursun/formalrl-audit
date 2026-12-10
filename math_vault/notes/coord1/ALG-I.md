# ALG-I: exact references for I1 (sink + band + GQA attention, D_QK ≠ D_V, D slicing) and I2 (packed ≡ per-row)

Agent alg-i (symbolic algebraist), coordinator math-swarm-1-semisep-divergences, 2026-12-03.
Code is in `/workspace/claude-work/scratch/coord1/alg-i/`. It needs only numpy, sympy, mpmath and pytest, and every
script ran with `OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1`.

| file | content |
|---|---|
| `i1_ref.py` | Dense binary64 oracle for attention with sink, band, segments and GQA, also usable with complex128. Closed-form backward with an optional dlse cotangent. mpmath loss and gradient. Deterministic MMA model: (1,8,7) operands, exact products, k-step groups, binary32 accumulator. FlashAttention-style tile programs with fixed BM×BN tiles, the G heads stacked per K/V tile, D slices, three QK slice modes, absolute or segment-anchored tiling, and `fp64` / `bf16` engines. |
| `i2_ref.py` | CSR helpers (`offsets`, `seg_ids`, `pack`, `unpack`). Packed and per-row padded references for attention, the K = 4 conv and the scan. The scan has a sequential oracle with resets (select-based) plus an independent chunked forward and backward whose absolute chunks straddle segments. |
| `test_i1.py` | 43 tests, 8 s |
| `test_i2.py` | 49 tests, 9 s |
| `test_impl_crosscheck.py` | 21 tests, 5 s. Checks the current `impl/i1_wide_asymmetric_softmax.py` and `impl/i2_varlen_compaction.py` against these oracles. |
| `report_numbers.py` | Prints the worst-case numbers quoted below (8 s). |

Run with `cd scratch/coord1/alg-i && OMP_NUM_THREADS=1 python -m pytest -q test_i1.py test_i2.py test_impl_crosscheck.py`.

## 0. Summary

| # | Statement | Status |
|---|---|---|
| I1.1 | Exact backward of sink + band + segment + GQA attention for any D_QK, D_V, with the optional lse cotangent | **PROVED** (§1.2). Symbolic checks in sympy. mpmath at 50 digits agrees with central differences to 1.0e-30 relative. Complex-step agrees with the binary64 formula to 4.9e-16. |
| I1.2 | The online softmax with sink initialisation (m = s, l = [s > −∞]) equals the dense form for any key-tile partition and order | **PROVED**. The tile programs match the dense oracle to 3.6e-15 (binary64). |
| I1.3 | D slicing is algebraically exact. QK slices split a reduction and PV slices split a free index. In the backward the roles swap. | **PROVED** |
| I1.4 | Bitwise facts for slicing: free-index slicing never changes a bit. Chained one-accumulator slicing with kstep \| DS equals the unsliced K-loop. Fresh accumulators, reversed order, kstep ∤ DS, a different BN, or scale folding (unless D_QK = 4^k) each change bits. | **PROVED** (op-sequence argument) and **VERIFIED** in the model with measured counts |
| I1.5 | Edge cases. Empty rows give o = 0, lse = −∞ and zero cotangents. W = 1 has closed forms. W ≥ N, sink = −∞, and a finite sink whose e^{s−m} underflows are each bitwise identical to plain causal attention. | **PROVED** and **VERIFIED** |
| I2.0 | Exact tile-visit rule. The visited (query tile, key tile) pairs are exactly the pairs that contain an admissible entry. | **PROVED**. Brute-force check over 60 random cases. |
| I2.1 | Forward: packed ≡ per-row for attention, conv and scan, for any finite pad values | **PROVED**. Max relative difference 2.0e-15 (attention), 0 (conv y, x̄ are bitwise), 1.8e-13 (chunked scan) on 7 adversarial length vectors. |
| I2.2 | Backward equivalence holds iff pad output cotangents are ZERO. Merely discarding pad gradients afterwards is not enough. With zero pad cotangents the padded backward returns exact zeros at pads. | **PROVED**, with counterexamples for all three operators |
| I2.3 | Chunked scan whose chunks straddle segments equals the sequential scan with resets, forward and backward. Zeroing a_t at resets is algebraically irrelevant. | **PROVED**. Verified against my chunked oracle and impl/a8 in fp64, chunks 128 and 16. |
| I2.4 | Segment ids must form contiguous runs | **COUNTEREXAMPLE** for ids reused across runs (attention and conv break; the scan does not) |
| I2.5 | The zero-padded row's state at Tmax−1 is not the sequence's final state | **COUNTEREXAMPLE** |
| I2.6 | Bitwise (binary32) conditions for packed ≡ per-row, by operator and output (table in §3) | **PROVED** (op-sequence argument) and **VERIFIED** (model, impl/a3, impl/a8) |
| I2.7 | impl/a8 under chunk-aligned packing is not bitwise for the dt, B and C gradients because a8 resets a_t differently at a packed segment start and at position 0 of a lone sequence. The one-line change `a = Delta * A` fixes it. | **VERIFIED**. 52/7/10 mismatches become 0, and the variant still matches the binary64 oracle to < 1e-12. |
| I2.8 | A NaN or Inf in one co-packed sequence leaks into other sequences wherever a tile straddles segments, because masked entries still multiply data (0·NaN). In the padded reference, any non-finite pad poisons all valid dk and dv. | **VERIFIED**: leak map per input (Q→dk, K→dq, V→o/dq/dk, dO→dv) for absolute-tiled attention, plus impl/a8. Segment-anchored tiles and impl/a3 (select masks) isolate. |

Nothing in this report is left CONJECTURED. The open items in §5 are options I did not check.

---

## 1. I1: exact algebra

### 1.1 Definition and conventions

These are the conventions of `i1_ref.py`. Query head h belongs to KV head g = ⌊h/G⌋, with G = 4.

- Admissible key set: A(t) = {j : j ≤ t, j > t − W, seg_j = seg_t}. W = ∞ and no segments are allowed. An optional key-padding mask is also supported.
- Scores and partition function: S_tj = ⟨q_t, k_j⟩/√D_QK and Z_t = e^{s_h} + Σ_{j∈A(t)} e^{S_tj}.
- Outputs: p_tj = e^{S_tj}/Z_t, o_t = Σ_j p_tj v_j ∈ ℝ^{D_V}, lse_t = log Z_t.
- The sink is an extra key ★ with logit S_t★ = s_h and value v★ = 0. "No sink" is s_h = −∞.
- **Empty row** (A(t) = ∅ and s_h = −∞, so Z_t = 0): define o_t := 0, lse_t := −∞, and all cotangent contributions 0.
  - Justification by continuity: for an empty row with finite s, p_t★ = 1 and o_t = 0 for every s, and the backward gives dS ≡ 0, dq_t = 0 and ds-contribution dlse_t. Letting s → −∞ gives the definition above.
  - Kernel guards. Forward: μ = (m′ = −∞ ? 0 : m′). At the end, o = (l > 0 ? acc/l : 0) and lse = (l > 0 ? m + log l : −∞). Backward: use lse_b = (lse = −∞ ? +∞ : lse), so that e^{S − lse_b} = 0. This is the same as FA2's convention of storing +∞.
  - Empty rows cannot occur for causal + band with W ≥ 1, or for the I2 block-diagonal mask, because the diagonal key is always admissible. They do occur for W = 0, for key-padding masks (and so in a padded batch with a zero-length row, §2.6), and for cross-attention with empty KV.

### 1.2 Theorem I1.1: exact backward (PROVED)

For L = Σ_t ⟨dO_t, o_t⟩ + Σ_t dlse_t·lse_t (with dlse = 0 when lse is only a residual), and with all sums over the query heads h of group g:

```
D_t   = <dO_t, o_t>                                   (reduction over D_V)
dP_tj = <dO_t, v_j>                                   (reduction over D_V)
dS_tj = p_tj (dP_tj - D_t + dlse_t)       for j in A(t),  0 otherwise
dq_t  = sum_j dS_tj k_j / sqrt(D_QK)                      in R^{D_QK}
dk_j  = sum_{h in g} sum_t dS^h_tj q^h_t / sqrt(D_QK)     in R^{D_QK}   (GQA group sum)
dv_j  = sum_{h in g} sum_t p^h_tj dO^h_t                  in R^{D_V}    (GQA group sum)
ds_h  = sum_t p_{t,sink} (dlse_t - D_t)                  (= -sum_t p_{t,sink} D_t when dlse = 0)
```

*Proof.* Use the extended index set J(t) = A(t) ∪ {★}, so that p_t = softmax(S_t) over J(t).
- The Jacobians are ∂p_tj/∂S_tk = p_tj(δ_jk − p_tk) and ∂lse_t/∂S_tk = p_tk.
- Hence ∂L/∂S_tk = Σ_j dP_tj p_tj(δ_jk − p_tk) + dlse_t p_tk = p_tk(dP_tk − Σ_j p_tj dP_tj + dlse_t).
- Since dP_t★ = ⟨dO_t, 0⟩ = 0, the inner sum is Σ_j p_tj dP_tj = ⟨dO_t, o_t⟩ = D_t.
- For k = ★ this gives dS_t★ = p_t★(dlse_t − D_t). The sink s_h appears in every row of head h, so ds_h = Σ_t dS_t★.
- Keys outside A(t) do not enter Z_t, so skipping masked tiles is exact.
- The map (Q_h, K) ↦ S_h = Q_h K^T/√D_QK is bilinear. K is shared by the G heads, so dQ_h = dS_h K/√D_QK and dK = Σ_h dS_h^T Q_h/√D_QK. Likewise O_h = P_h V gives dV = Σ_h P_h^T dO_h and dP_h = dO_h V^T.
- D_QK enters only through the S contraction and the scale; D_V enters only through dP, D and dV. Nothing couples the two widths, so D_QK = 192, D_V = 128 needs no padding. ∎

*Verification.*
- `test_sympy_softmax_sink_layer` (N = 3, W = 2, D_V = 2, symbolic S, s, V, dO, dlse) simplifies every residual of the layer identity to 0.
- `test_sympy_bilinear_gqa_asym` (G = 2, D_QK = 3, D_V = 2) checks the bilinear and GQA pullbacks as exact polynomial identities.
- `test_mpmath_fd_50_digits` (N = 5, G = 4, D_QK = 3, D_V = 2, two segments, one sink-less head, W ∈ {1, 2, ∞}, dps = 50, h = 1e-20) gives worst relative FD-vs-analytic error 1.0e-30, 8.1e-31 and 8.0e-31. The binary64 `dense_bwd` agrees with the 50-digit gradient to < 1e-13.
- `test_complex_step` (h = 1e-30; N = 9, Hkv = 2, G = 4, D_QK = 6, D_V = 3; W ∈ {∞, 1, 3, 9, 50}; segments; mixed sinks; key-padding mask making 9 rows empty) gives worst relative error 4.9e-16 over every entry of q, k, v and s.

### 1.3 Theorem I1.2: tiled online softmax with sink initialisation (PROVED)

The program state is initialised as m₀ = s, l₀ = [s > −∞], acc₀ = 0. Each key tile T (masked S = −∞) then applies:

```
m'  = max(m, rowmax S_T)
mu  = (m' = -inf ? 0 : m')
alpha = e^{m - mu}
p   = e^{S_T - mu}
l   <- alpha*l + rowsum p
acc <- alpha*acc + p V_T
m   <- m'
```

*Invariant.* After any set J of processed keys, in any order:
- m = max(s, max_{j∈J} S_j),
- l = e^{−m}(e^s + Σ_J e^{S_j}),
- acc = e^{−m} Σ_J e^{S_j} v_j.

When m = −∞ the convention e^{−m}·0 := 0 applies; the μ guard keeps (m, l, acc) = (−∞, 0, 0).

*Proof.* Induction. Write α = e^{m−μ}. Then α·e^{−m}(…) = e^{−m′}(…) and Σ_T e^{S−μ} = e^{−m′}Σ_T e^{S}. Hence o = acc/l and lse = m + log l reproduce §1.1 exactly. ∎

*Verification.* The binary64 tile programs (forward grid (g, query tile); dK/dV grid (g, key tile); dQ and ds grid (g, query tile)) match the dense oracle to a worst 3.6e-15 relative. The cases were (D_QK, D_V) ∈ {(512, 512) in 4 × 128 slices, (192, 128) native, (192, 128) in 64- or 128-slices}, N = 150 (not a tile multiple), segments [1, 70, 33, 46], W ∈ {∞, 1, 33, 150, 10⁴}, and both tilings with two tile configurations (`test_tiled_matches_dense_fp64`, 20 parameter sets × 3 configs).

**Standard (1,8,7) choice (stated as required).**
- P is rounded to (1,8,7) before the PV MMA, while l accumulates the unrounded binary32 p (as FA2/FA3 do).
- Consequence (PROVED, one line): since |rn(p) − p| ≤ u8·p, the effective weights rn(p)/l sum to 1 within u8 = 2^-8. For example, constant-V rows are reproduced only to u8.
- Variants that accumulate l from rn(p) instead (prec-i's C and C2) are measured below. **VERIFIED** (`test_rowsum_variants_F_C_C2`, an independent reproduction of prec-i's data). Inputs were (1,8,7)-representable so that only kernel rounding is measured; N = 512, G = 4, D = 64, binary32 outputs.

  | data | o error, F | o error, C2 |
  |---|---|---|
  | gauss | 1.20e-3 | 1.16e-3 (−3 %) |
  | V with a 3σ shared mean | 1.90e-4 | 6.32e-5 (3.0× better) |

  - The lse error is unchanged at 5.3e-7.
  - Plain C, which also takes lse from Σ rn(p), has a u8-level lse error: 1.1e-3 here, versus 5.3e-7. Do not use C.
  - prec-i reports that the gain disappears once o is stored in bf16, and that C2 helps the backward only when D_t uses a binary32 o. Verdict, shared with prec-i: C2 is optional and worth adopting only together with a binary32 o for D_t; otherwise keep F.

### 1.4 Theorem I1.3: D slicing (PROVED)

| pass | contraction | index split by slicing | type |
|---|---|---|---|
| forward | S = Σ_c Q_c K_c^T (D_QK slices) | D_QK | **reduction** |
| forward | O[:, c] = P V[:, c] (D_V slices) | D_V | free |
| backward | dP = Σ_c dO_c V_c^T and D_t = Σ_c ⟨dO_{t,c}, o_{t,c}⟩ | D_V | **reduction** |
| backward | dQ[:, c] = dS K_c, dK[:, c] = dS^T Q_c, dV[:, c] = P^T dO_c | D_QK / D_V | free |

Both rows of each pass are exact by bilinearity: an inner product over a partitioned coordinate set is the sum of the partial inner products, and a column block of a product is the product with the column block. ∎

### 1.5 What changes bitwise (PROVED via the op-sequence lemma of §3.1, and VERIFIED in the model)

1. **Free-index slicing** (PV over D_V; dQ, dK over D_QK; dV over D_V) never changes a bit. No output element's operation sequence changes, as long as every slice uses the same P or dS tile (computed once, or recomputed by the identical code path).
   - VERIFIED: D = 512, DSV = 128 vs 512 gives 0 mismatches over o, lse, dq, dk, dv and ds (`test_bitwise_d_slicing_wide_512`).
2. **Reduction slicing, chained.** One binary32 accumulator, slices in increasing order, and the MMA k-step dividing the slice width. The per-element sequence is then the same as the unsliced K-loop, so the result is bitwise identical.
   - VERIFIED: DSQK = DSV = 128 vs unsliced, 0 mismatches.
3. **Any other association** gives a different S, which then propagates. Results for D = 512, N = 64, G = 4 (o has 131,072 entries):

| variant | o mismatches | lse mismatches | dq | dk | dv | ds | max relative difference |
|---|---|---|---|---|---|---|---|
| fresh accumulator per slice, then sum (this is the form `impl/i1 _mm` uses) | 81,489 | 56 | 1,048 | 2,078 | 0 | 2 | o 1.7e-7, dq 2.2e-4 |
| reversed slice order | 99,558 | 68 | 1,917 | 2,672 | 0 | 2 | o 2.7e-7 |
| k-step 48 (does not divide 128) | 59,998 | 30 | 47 | 57 | 0 | 1 | o 1.3e-7 |
| BN 32 → 64 (key-tile partition) | 41,736 | 14 | 19,437 | 32,234 | 0 | 2 | **o 4.8e-4**, dq 9.9e-4 |
| scale folded into Q (1/√512 = 2^-4.5) | 130,046 | 256 | – | – | – | – | **o 1.4e-3** |

Mechanism, measured on one 256 × 256 tile (`test_what_changes_under_slice_reordering`), going from S downstream:

| quantity | fraction changed (fresh / reverse) | note |
|---|---|---|
| S | 65 % / 74 % of entries | \|ΔS\| ≤ 1.07 / 1.65 · u32·Σ_d\|q_d k_d\|/√D: a few ulps of the absolute sum |
| row max m | 55 % / 63 % of rows | m is one of the S entries |
| binary32 e^{S−m} | 61 % / 69 % | |
| (1,8,7) PV operand rn(e^{S−m}) | 3.1e-5 / 1.5e-5 | flips have probability ~\|Δp\|/ulp_bf16 ≈ 2^-16 |
| l, o, lse | most entries | l is a binary32 sum of unrounded p, so they move at the u32 level |
| backward P (recomputed from S and lse) | – | inherits the change |
| dS and therefore dq, dk | – | change at the u8 level, because dS is rounded to (1,8,7) for the MMA |
| dv | unchanged | depends only on rn(P) |

Two variants are different in kind:
- **Changing BN, or folding the scale, moves results at the u8 level (~5e-4), not u32.** Each key-tile partition rounds P relative to a different running max, and folding rounds q·2^-4.5 to (1,8,7).
- **Scale folding is bitwise neutral iff 1/√D_QK is a power of two**, i.e. D_QK ∈ {64, 256, …}, barring under/overflow, because scaling by 2^e commutes with every rounding. VERIFIED: D_QK = 64 equal; 128 and 192 not (`test_scale_folding_power_of_four`).

### 1.6 Edge cases (PROVED and VERIFIED)

- **Empty rows** (`test_empty_rows`, W = 0 so every row is empty; dense, fp64 tiles, bf16 tiles):
  - No sink: o = 0, lse = −∞, all gradients exactly 0, no NaN.
  - Finite sink: o = 0, lse = s, ds_h = Σ_t dlse_t, other gradients 0.
  - Complex-step with a key-padding mask that empties 9 rows passes (§1.2).
- **W = 1, no sink.** Then p_tt = 1, o_t = v_t bitwise and lse_t = S_tt.
  - dS_tt = dlse_t, so dq_t = dlse_t k_t/√d and dk_t = Σ_h dlse_{h,t} q_{h,t}/√d. Both are 0 when dlse = 0. dv_t = Σ_h dO_{h,t}.
  - In the (1,8,7)/binary32 engine, dq and dk are **not** exactly 0. dP_tt and D_t are two differently rounded binary32 sums of the same exact products. Measured: max\|dq\| = 8.8e-6, which is 8.4e-7 of the W = 2 gradient scale, and 69 % of entries are nonzero (`test_W1_bf16_spurious_dq`). This is harmless; a kernel can special-case W = 1 without a sink.
- **W = 1 with a sink.** p_tt = σ(S_tt − s), o_t = p_tt v_t, ds_h = Σ_t (1 − p_tt)(dlse_t − p_tt⟨dO_t, v_t⟩), dS_tt = p_tt(1 − p_tt)⟨dO_t, v_t⟩ + p_tt dlse_t. VERIFIED to 1e-13 against the general backward.
- **W ≥ N** is bitwise identical to W = ∞: same tile list, same masks.
- **sink = −∞** is bitwise identical to no sink.
  - So is a finite sink with s < m₁ − 104 in binary32, where m₁ is the first tile's row max. There α = e^{s−m₁} underflows to 0 and erases l₀ = 1. Its ds is exactly 0.
  - VERIFIED for o, lse, dq, dk, dv and ds (`test_W_ge_N_and_sink_neg_inf_bitwise`).
- **Fully masked key tiles are bitwise no-ops**: α = e⁰ = 1, l·1 + 0 = l, acc·1 + Σ 0·v = acc, and the μ guard handles m = −∞. VERIFIED by inserting extra fully masked tiles before the band and above the diagonal, which gives 0 mismatches in all six outputs (`test_fully_masked_tiles_are_bitwise_noops`).

### 1.7 Independent check of prec-i's rank-1 dQ correction (PREC-I §2.1 option 3)

**PROVED.** From Theorem I1.1, Σ_j p_tj dP_tj = D_t and Σ_j p_tj = 1 − p_sink,t. Therefore:

```
sum_j dS_tj = p_sink,t D_t + (1 - p_sink,t) dlse_t  =: E_t
```

Hence dQ_t = c·[Σ_j dS_tj k_j − (Σ_j dS_tj − E_t) μ_t] is exact for **any** vector μ_t, including a different one per row. prec-i's form uses E_t = p_sink,t D_t, which is exact only when dlse = 0. If lse receives a cotangent (a z-loss, an lse-merge, or the dlse input of Theorem I1.1), the term (1 − p_sink,t) dlse_t must be included.

**VERIFIED**, with `i1_ref.tiled_bwd(dq_center="full" | "no_dlse")`, μ_t = binary32 mean of the row's segment keys. The setup was D_QK = 192, D_V = 128, G = 4, segments [50, 1, 70, 39], and "shifted" data, in which k, v and q carry shared mean vectors (1.5σ, 3σ and 0.5σ per dimension).

| check | result |
|---|---|
| exactness, binary64, `full` | matches the oracle to < 1e-14, with and without dlse |
| exactness, binary64, `no_dlse` with dlse ≠ 0 | error 4.8e-2 (gauss) and 1.3e-1 (shifted). **COUNTEREXAMPLE.** |
| bf16 dQ error, shifted data | rel L2 1.37e-2 → 4.93e-3 (2.8×). prec-i measured 10× on its own data and setup. |
| bf16 dQ error, gauss data | 4.03e-3 → 4.00e-3, no regression |
| I2 bitwise property | dq from the packed run (segment tiling) is still **bitwise** equal to per-row runs, provided μ is the **per-segment** mean computed in the same order as the per-row run. A batch-global μ keeps exactness but changes the operand values, so packed ≡ per-row dq is no longer guaranteed bitwise. |

Tests: `test_dq_rank1_correction_exactness_and_dlse_term` and `test_dq_rank1_correction_bf16_gain_and_bitwise_packing`.

**a8 fix alternatives.** prec-i proposes `reset[0] = (h0 is None)` plus 128-aligned packing. That is equivalent to my variant P1 restricted to h0 = None, so it is exact, and I also measured 0 mismatches for P1 (§3.3). My `a = Delta * A` (no zeroing anywhere) is exact for any h0. Either is fine; pick one.

---

## 2. I2: segmented-operator equivalence

**Setting.**
- Rows b = 0..B−1 have lengths 0 ≤ L_b ≤ Tmax and are **right-padded**.
- Packed position of (b, τ), for τ < L_b: π(b, τ) = cu_b + τ, with cu = [0, L_0, L_0 + L_1, …].
- seg_t = b for t ∈ [cu_b, cu_{b+1}).

**Assumptions.**
- (A1) Each id forms one contiguous run. cu_seqlens ids satisfy this, and zero-length rows produce no ids.
- (A2) Pads are finite. Zero-fill is recommended.
- (A3) Every operator is causal within a row (padded) or within a segment (packed).

### 2.0 Lemma I2.0: exact tile-visit rule (PROVED)

For a query tile I = [i0, i1), the union over t ∈ I of the admissible key sets is the single interval [lo, i1 − 1], with lo = max(start(seg_{i0}), i0 − W + 1).

*Proof.* The set for row t is [max(start(seg_t), t − W + 1), t]. It contains t, and its lower end is nondecreasing in t, so consecutive intervals overlap or touch. The minimum lower end is attained at t = i0. ∎

So the visited key tiles ⌊lo/BN⌋ … ⌊(i1−1)/BN⌋ are exactly the tiles that meet the structure. The transposed rule for a key tile J = [j0, j1) is: queries in [j0, min(end(seg_{j1−1}), j1 − 1 + W) − 1].

VERIFIED: the visited pairs equal the brute-force set {(I, J) : A[I, J] has an admissible entry} for 60 random length vectors (including 0 and 1), W ∈ {∞, 1, 5, 40}, four (BM, BN) pairs, and both tilings (`test_tile_visit_rule_is_exact`).

### 2.1 Theorem I2.1: forward equivalence (PROVED)

For t = π(b, τ), packed output_t = per-row output_τ of row b truncated to L_b = padded output_{b,τ}, for any finite pad values.

- **Attention.** By (A1), seg_j = seg_t ⇔ j ∈ [cu_b, cu_{b+1}). So A_pk(t) = π(b, A_row(τ)), with identical q, k and v, hence the same softmax.
  - In the padded row, A(τ) ⊆ [0, τ] ⊂ [0, L_b), so pads are never admissible: causality makes a key mask unnecessary for valid queries.
  - (A2) is still needed with select masks. A select on S protects the forward against non-finite K, but the PV MMA multiplies P = 0 by V, and 0·NaN = NaN. So a non-finite V pad reaches valid rows that share its diagonal tile (confirmed independently by sys-i1's C++ kernel). The backward is worse; see §2.2.
- **Conv.** v_t = c_b + Σ_k [seg_{t−k} = seg_t] w_k x_{t−k}. By (A1) the bracket equals [τ − k ≥ 0], which is the per-row zero initial window: a masked tap contributes the same 0 as w_k·0.
  - impl/a3 with X0 = 0 and the sentinel seg0 = −1 implements exactly this. VERIFIED < 1e-12.
- **Scan.** H_t = γ_t H_{t−1} + B_t x̃_t^T with γ_t = 0 at segment starts. Induction on τ gives H_{π(b,τ)} = H^row_{b,τ} with H^row_{−1} = 0, and y_t is a function of (H_t, C_t, x_t).

VERIFIED (binary64), worst relative difference over 7 length vectors:
- Length vectors: all-empty [0,0,0]; [1]×12; [0,1,0,1,0,0,1]; [127,128,129,1,255,256,257]; [450] + [1]×20 + [2,3,0,5]; [64,63,65,0,31,33,32,1]; and a random vector with zeros.
- Attention (G = 4, D_QK = 12 ≠ D_V = 8, mixed sinks, W ∈ {∞, 50}): 2.0e-15.
- Conv: y and x̄ are **bitwise** equal; w̄ and c̄b differ by 1.3e-15.
- Scan: sequential oracle, my chunked oracle with chunks 128 and 16, and impl/a8 `fp64` with chunks 128 and 16: worst 1.8e-13.
  - This worst case is the A_log/dt_bias gradient of *my* chunked oracle at chunk 128. Plain reverse mode through rowsum − colsum cancels there. a8's rectangle form does not have this cancellation.
- Tests: `test_attention_packed_equals_padded`, `test_conv_packed_equals_padded`, `test_scan_packed_equals_padded`. Pads held finite garbage (3·N(0,1)) in the forward to show they are invisible.

### 2.2 Theorem I2.2: pad cotangents must be zero, not ignored (PROVED, with counterexamples)

Split X = (X_v, X_p) and Y = (Y_v, Y_p) into valid and pad parts. Causality and right padding give Y_v = f(X_v), where f is the packed operator composed with the gather, and Y_p = h(X_v, X_p). Then:

```
Xbar_v = J_f^T Ybar_v + J_{h,X_v}^T Ybar_p
Xbar_p = J_{h,X_p}^T Ybar_p
thbar  = J_{f,th}^T Ybar_v + J_{h,th}^T Ybar_p     (parameters)
```

So the padded backward equals the packed backward on valid positions and parameters **iff J_{h,·}^T Ȳ_p = 0**, which is guaranteed by Ȳ_p = 0. Then X̄_p = 0 as well.

- Pads are *outputs that depend on valid inputs*: pad queries attend to valid keys, the conv window at τ ≥ L_b reaches valid x, and the scan state carries into pads. A nonzero Ȳ_p therefore flows into valid gradients. Discarding X̄_p after such a backward does not repair X̄_v.
- In IEEE arithmetic, Ȳ_p = 0 gives exact zeros only if the pad-side partials are finite (0·∞ = NaN). That is the second reason for (A2), and in the backward the effect is global, not tile-local.
  - **COUNTEREXAMPLE**, `test_padded_reference_nonfinite_pad_poisons_valid_grads`: a single NaN in a pad entry of Q, K, V or dO makes valid dk and dv NaN even with zero pad cotangents.
  - The reason is that pad queries legitimately attend valid keys, so their NaN rows of P (or of o, hence D_t) meet dO = 0 or dS = 0 as 0·NaN in every valid key's reduction.
  - Pads must be zero-filled, by select, before the operator runs.
- The packed side has no pads. Its scatter must fill pads with 0; `impl/i2.unpack(fill=0.0)` does.

VERIFIED:
- With zero pad cotangents the padded gradients are exactly 0 at pads for attention dq/dk/dv, conv x̄ and scan x/dt/B/C. Valid entries match < 1e-12.
- With pad cotangent 1.0, the following change, relative to their zero-pad-cotangent values:
  - attention dk and dv by > 1e-2 (dq of valid queries is unaffected, < 1e-12);
  - conv x̄ (last 3 valid tokens) and w̄ by > 1e-2;
  - scan x̄ by > 1e-2 and the A_log grad by > 1e-3.
- Tests: `test_attention_nonzero_pad_cotangent_breaks_equivalence`, `test_conv_…`, `test_scan_final_state_and_pad_cotangent_counterexamples`.

### 2.3 Theorem I2.3: chunked scan with straddling chunks (PROVED, fwd + bwd)

For a chunk [s, e) with cs_i = Σ_{k=s}^{i} a_k, and s ≤ j ≤ i < e:

```
prod_{k=j+1}^{i}   gamma_k = [seg_i = seg_j]     e^{cs_i - cs_j}       (L_ij)
prod_{k=s}^{i}     gamma_k = [seg_i = seg_{s-1}] e^{cs_i}              (d_i, carry-in)
prod_{k=j+1}^{e-1} gamma_k = [seg_j = seg_{e-1}] e^{cs_{e-1} - cs_j}   (le_j, carry-out)
```

*Proof.* A product of γ's is 0 iff a reset lies in its range. Under (A1) with nondecreasing ids, that happens iff the segment ids at the two ends differ. Otherwise every a_k in the range is a true log-decay, and the product is e^{Σ a_k}. A reset position k only enters ranges that contain a reset, and those are masked. ∎

Consequences:
- The chunk formulas y_i = d_i C_i^T H_in + Σ_j L_ij⟨C_i, B_j⟩ x̃_j and H_out = d_{e−1} H_in + Σ_j le_j B_j x̃_j^T are the unrolled recurrence. The backward is the adjoint of the same function, with ā := 0 at resets because a_t there enters no unmasked term.
- **Setting a_t := 0 at resets (as a8 does) or leaving a_t = Δ_t A gives identical algebra.** Only the rounding differs (§3).
- VERIFIED:
  - My independent chunked forward and backward (`scan_chunked_fwd/bwd`) equal the sequential oracle. The oracle's adjoint itself is checked by complex-step to < 1e-13 (`test_complex_step_conv_and_scan_oracles`).
  - impl/a8 `fp64` equals both.
  - The no-zeroing variant of a8 also equals the oracle (< 1e-12, chunks 128 and 16, 4 length vectors; `test_a8_no_zeroing_variant_is_exact`).

### 2.4 Contiguity of segment ids (COUNTEREXAMPLE)

With seg = [0, 0, 1, 0, 0] (an id reused, e.g. parity ids b mod 2):
- Attention and conv outputs differ from the contiguous relabelling [0, 0, 1, 2, 2]: the conv tap k = 2 at t = 3 reads t = 1.
- impl/a3 now rejects such ids with ValueError.
- The reset-based scan is unaffected, because it only uses seg_t ≠ seg_{t−1}.

Rule: ids must be nondecreasing; cu_seqlens-derived ids are (`test_segment_ids_must_be_contiguous`).

### 2.5 Final states (COUNTEREXAMPLE)

- Zero-padded pads have x = 0 but Δ = softplus(dt_pad + bias) > 0. The padded row's state at Tmax − 1 is therefore H_{L_b−1} decayed by exp(−e^{A_log} Σ_pad Δ), which differs from the true final state by > 1e-2 relative in the test.
- The packed stream gives H at each segment end exactly (`test_scan_final_state_…`).
- The conv's final K−1 window has the same issue: the padded last window holds zeros.
- Any inference-cache handoff must gather the state at cu_{b+1} − 1.
- impl/i2 `scan_forward` returns only the last segment's final state. Per-segment final states would need a gather at segment ends; I did not implement this.

### 2.6 Empty rows in the padded reference (COUNTEREXAMPLE)

A zero-length row combined with a key-padding mask and no sink gives rows with no admissible key.
- A naive softmax produces NaN there, and a multiplicative loss mask keeps it (0·NaN = NaN), so the whole batch loss becomes NaN.
- The guarded definition of §1.1 gives 0. The packed stream has no such rows.
- impl/a8 itself raises IndexError on an empty stream (T_tot = 0). impl/i2 guards this with `plan() == "empty"` and `_check`.
- Tests: `test_padded_empty_row_nan_with_key_padding_mask`, `test_a8_rejects_empty_stream`.

---

## 3. Which equalities are bitwise in binary32

### 3.1 Op-sequence lemma (PROVED)

IEEE-754 basic operations are deterministic functions of their operands. If two evaluations compute an output element by the same sequence of operations on bitwise-equal operands, the outputs are bitwise equal.

The following insertions are neutral:
- x + (+0) = x (except that −0 becomes +0, which only affects the sign of exact-zero results);
- x·1 = x;
- max(x, −∞) = x;
- e^{−∞} = 0;
- 0·(finite) = ±0.

So masked entries contribute exact zeros, and a reduction absorbs trailing exact zeros without rounding **if its structure does not depend on the reduction length**. That holds for a left-to-right sum, or for a fixed-size tile tree with zero-filled lanes. It fails for numpy's pairwise sum or BLAS calls over different lengths.

### 3.2 Model used for verification

`i1_ref.mma`:
- operands rounded to (1,8,7);
- exact products;
- k-step groups of 16 summed sequentially in binary64, then added to the binary32 accumulator with one rounding.

Every element's result depends only on its own operand vectors and the k-step grouping, as a hardware MMA does. Tiles have a fixed BM × BN with zero-filled predicated loads.

### 3.3 Table

Comparison: packed vs per-row (each sequence alone). "Aligned" means every cu_b is a multiple of the relevant tile.

| operator | output | segment-anchored tiles/chunks (FA-varlen) | absolute tiles, unaligned cu_b | absolute tiles, aligned cu_b |
|---|---|---|---|---|
| attention | o, lse | **bitwise** | not bitwise | **bitwise** (BN \| cu_b) |
| attention | dq | **bitwise** (deterministic dQ order, no atomics) | not | **bitwise** (BN_bwd \| cu_b) |
| attention | dk, dv (GQA sum = MMA reduction over stacked rows) | **bitwise** | not | **bitwise** (BM_bwd \| cu_b) |
| attention | ds (cross-token reduction) | not, unless the reduction tree is anchored per segment and combined in segment order (1 of 4 entries differed) | not | not |
| conv (a3) | y, x̄ (4 select-masked taps per token) | **bitwise for any offsets** | **bitwise** | **bitwise** |
| conv (a3) | w̄, c̄b (cross-token reductions) | rounding-level only (not bitwise unless the reduction tree matches the per-row one) | 31/32 entries differ, rel 5.2e-7 (L = [300,1,257,0,40,513]) | rounding-level (not tested) |
| scan (a8) | y, x̄ | **bitwise** (chunks start at segment starts; verified through chunk-aligned packing, which gives every segment its own chunks) | not (y 3,727 mismatches, rel 1.9e-4) | **bitwise** (128 \| cu_b) |
| scan (a8) | dt, B, C grads | **bitwise** if a_t is treated the same at position 0 and at segment starts | not | **not** with current a8 (52/7/10 mismatches); **bitwise** with `a = Delta * A` (0/0/0) |
| scan (a8) | A_log, dt_bias, D grads (cross-token) | rounding-level | rounding-level | rounding-level |
| all | per-row padded (zero pads, zero pad cotangents) vs truncated row | **bitwise** (attention model; a8 with lengths 45/130/128/1) | – | – |

Verified counts, from `test_bitwise_attention_tilings` and `test_bitwise_scan_a8`. Attention used L = [37, 64, 5, 0, 90, 33, 1], BM = BMb = BNb = 16, BN = 32, G = 4, D = 32/16.

| case | o | lse | dq | dk | dv | note |
|---|---|---|---|---|---|---|
| attention, absolute, unaligned, W = ∞ | 5,162 | 61 | 7,872 | 5,225 | 1,260 | |
| attention, absolute, unaligned, W = 20 | 4,394 | 74 | 5,270 | 4,501 | 725 | |
| attention, segment-anchored | 0 | 0 | 0 | 0 | 0 | |
| attention, absolute, aligned to 32 | 0 | 0 | 0 | 0 | 0 | gaps = zero tokens with their own ids |

| a8 case, L = [37, 150, 5, 90, 128, 1] | y | x | dt | B | C |
|---|---|---|---|---|---|
| unaligned | 3,727 | 3,945 | 1,091 | 7,249 | 6,000 |
| chunk-aligned | 0 | 0 | 52 | 7 | 10 |
| chunk-aligned + no zeroing | 0 | 0 | 0 | 0 | 0 |

**Proof sketch for the attention and scan rows.**
- For a row t, the operation sequence is determined by four things: the partition of its admissible keys into key tiles, the tile order, the positions of those keys inside each fixed-size tile, and the k-step grouping.
- Segment-anchored tiling reproduces the per-row partition and positions exactly. Absolute tiling does so iff BN \| cu_b.
- Extra tiles that are fully masked for a row (other segments in a straddling query tile) are no-ops by §1.6.
- dk and dv reduce over the stacked (head, row) query positions of each query tile, so they need BM_bwd \| cu_b.
- For the scan, the per-token sequence depends on the chunk partition (intra-chunk quadratic form vs. inter-chunk state) and on the origin of the chunk cumsums. Both coincide iff chunk boundaries sit at the same offsets from the segment start **and** the first token's log-decay is handled the same way.
- a8 zeroes a_t at a packed segment start but not at position 0 of an unpacked sequence (`reset[0] = False`). The cumsums then differ by a_0, which is equal in exact arithmetic but not bitwise. I verified this is the only cause: the variant with `reset[0] = True` also gives 0 mismatches, but it is wrong when h0 ≠ 0. **The recommended fix is `a = Delta * A`**, which is exact for any h0.

**Cost of aligned packing (arithmetic, not measured).** Pads per segment are uniform in [0, A − 1] on average, so the expected waste is (A − 1)/2 tokens per segment. For A = 128 that is 63.5 tokens: 3.2 % at a mean length of 2000 and about 21 % at a mean length of 300. Segment-anchored tiling gets bitwise equality without padding the stream (only partial last tiles).

### 3.4 Non-finite isolation across co-packed sequences (VERIFIED, `test_nan_isolation_across_segments`, `test_nan_leak_map_attention`)

Leak map for attention with absolute tiles, L = [20, 30]. The NaN is placed at token 19 or at token 25, so leaks are checked in both directions. Every non-finite input reaches the other segment through masked entries of straddling tiles:

| NaN in | reaches the other segment's | mechanism |
|---|---|---|
| Q | dk | dS^T Q with dS = 0 |
| K | dq | dS K. The forward S-select protects o, which matches sys-i1's "K never leaks" for the forward. |
| V | o, dq, dk | P V with P = 0, then D_t and dP |
| dO | dv; also dk if dS is formed as P∘(dP − D) without a select | dv: P^T dO with P = 0. dk: dP = dO·v = NaN, then 0·NaN in dS, then dS^T Q. Found by sys-i1. VERIFIED: select-masking dS (`i1_ref`'s choice) removes the dk path; the multiplicative form shows it. sys-i1's C++ kernel adopted the select: dO now leaks into dV only, and its finite-input results are unchanged. |

Segment-anchored tiles leak nothing.

Other operators, from the same test, with a NaN in the last token of sequence 0:
- Absolute-tiled attention: NaN reaches sequence 1's outputs, through P = 0 times V = NaN in the PV MMA.
- Segment-anchored tiles never load the other segment and stay clean.
- impl/a3 (select masks) stays clean.
- impl/a8 (multiplicative zero decays, and L entries times NaN in the matmuls) leaks.
- My sequential oracle uses select resets and stays clean.

Per-row padded evaluation always isolates rows. This matters for packed serving: one request's overflow can corrupt co-packed requests. In training the summed loss is NaN anyway.

---

## 4. Cross-check of the current impl (snapshot 03:29 UTC, `test_impl_crosscheck.py`, 21 passed)

- `impl/i1 attn_fwd/attn_bwd` `fp64` equals my dense oracle to < 1e-12. Cases: (D_QK, D_V) ∈ {(512, 512), (192, 128), (64, 32)}, W ∈ {∞, 1, 37, 150, 10⁴}, Hkv = 2, G = 4, sinks including −∞, segments [1, 70, 0, 33, 46].
- `impl/i1` `bf16` packed vs per-row: **0 mismatches** in o, lse, dq, dk and dv for L = [37, 64, 5, 90, 33, 1] with the current per-segment schedules.
  - The 03:20 version (absolute backward tiles; forward tiles clipped at N rather than at the segment end) gave 4,473 / 15 / 43,111 / 23,268 / 9,660 mismatches. I reported this to sys-i1 and it has since been fixed.
  - The module docstring still says "Key tiles are aligned to absolute positions". That is stale.
- `impl/i1 _mm` accumulates D slices into fresh binary32 partials that are then summed (row "fresh" in §1.5). This is exact algebra but not bitwise equal to an unsliced K-loop; chain one accumulator if that parity is wanted.
- `impl/i1 attn_bwd` has no dlse input. That is fine while lse is only a residual. If lse is consumed downstream, add dS += P·dlse and ds += Σ p★·dlse (Theorem I1.1).
- `impl/i2` pack/unpack and packed attention/conv/scan `fp64` equal my per-row padded references to < 1e-12. The length vectors were [1]×12, [0,1,0,1,0,0,1], [127,128,129,1,255,256,257], [64,63,65,0,31,33,32,1] and [300]+[1]×20+[2,3,0,5]. unpack writes exact zeros at pads.
- `impl/a8` still has the a_t-zeroing convention (§3.3) and the NaN leak (§3.4).

## 5. Not done / possible follow-ups

- I did not build SRAM tables, FLOP tables, byte counts or the `pad_ratio ≥ 0.05` calibration; per the brief these belong to sys-i1 and the lead.
- A segment-anchored reduction tree for ds, w̄, c̄b and the A_log/dt_bias/D gradients would make *all* outputs bitwise. One way: per-segment partials over segment-anchored blocks, combined in segment order, matching the per-row code's combine order. Not implemented.
- The alternative normaliser (C2) is now measured in §1.3, jointly with prec-i. Its effect on a training loss is not measured.
