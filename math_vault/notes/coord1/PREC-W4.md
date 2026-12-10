# PREC-W4 — A10: selective lo-slice (and hi-slice) GEMMs in the A8 bf16x2 engine; D9: centring of clipped-cell t

Agent `prec-w4` (coord1, wave 4). Scripts and raw data: `scratch/coord1/prec-w4/` (emulator `a10_selC.py`, driver
`a10_run3.py`, data `a10_data.py`, final sweep `sweep3.jsonl`, summaries `summ3.py`, `perprod.py`; bound checks
`thmA_check.py`; D9 `d9_t_error.py`). The emulator runs on a frozen copy of `impl/a8_tiled_semisep_scan.py`
(`a8_snapshot.py`, planner import removed) and is **bitwise identical to the impl's `bf16x2` when nothing is skipped**
(checked on every distribution: `check_v3.py`, `bitwise_vs_impl` in `sweep1.jsonl`).

## 0. Verdict table

MAC ratios are against **causal-tiled bf16x2** ("struct": sub-tiles with no `i ≥ j`, same-segment pair skipped for both
slices — exact, also available to bf16x1, and what production SSD kernels already do). Against the A8 dense schedule
(THM-A8 §4 count, 25.5 U per chunk) multiply by 1.33 (BM = 32) / 1.41 (BM = 16) / 1.20 (BM = 64).
Errors: relative L2 vs binary64 of the same impl, worst over the 7 cotangents x, dt, A_log, B, C, dt_bias, h0.
Production shape C = 128, H = 64, P = 64, G = 8, N = 128; T = 1024 (seed 1); x, B, C, ȳ (1,8,7)-representable.

| item | status | result |
|---|---|---|
| Per-product error of skipping (any skip set) | **PROVED** (Thm A), verified entrywise (`thmA_check.py`, 200 products, max err/bound 0.971; skip term attained to 0.995) | `|P̂−AB| ≤ ½u²|A_K||B| + u|A_S||B| + γ_{k+1}(1+2u)|A||B|`, u = 2⁻⁸ |
| Criterion D (decay only) | **PROVED** additive bound (Thm B) | lo slice of sub-block β skipped iff `λ_β ≤ τ`, hi too iff `λ_β ≤ uτ`; `λ_β` = one prefix-sum read (`L[i0,j1]`, `d[i0]`, `le[j1]`). Extra term `uτ·Φ` (undecayed skipped mass), `uτ_S ln(1/τ_S)·Ψ` in Ā_log, dt_bias̄ |
| Criterion B (decay + Frobenius budget) | **PROVED** (Thm C) | additionally `‖A_β‖_F‖X_β‖_F·(u or 1) ≤ θ‖O_near‖_F/n_O`; gives `‖E_skip(O)‖_F ≤ θ‖ |A||X| ‖_F` per output block — with θ = ½u² the normwise form of the 2-slice term itself |
| Recommended thresholds | derived + MEASURED | τ = 2⁻⁹ (= u/2) for L-tiles, carry, K1, K4, B·Lin; **τ_S = 2⁻¹²** for Ȳ Hb^T and x Lin^T (their errors reach Ā_log/dt_bias̄ amplified by ln(1/τ)); τ_hi = u·τ; θ = ½u² = 7.63e−6; BM ≤ 32 |
| MAC saving, rule B + hi (recommended) | MEASURED | vs struct bf16x2: init 1.19× (BM 32) / 1.23× (16); iid 1.29 / 1.35; trained-like 1.45 / 1.58; fast-forgetting 2.16 / 2.80; massive-activation 1.45 / 1.58 |
| errors, rule B + hi | MEASURED | identical to full bf16x2 to 2–3 digits everywhere: y ≤ 2.6e−6, cotangents ≤ 3.2e−6, per-row p99 unchanged |
| MAC saving, rule D + hi (lean) | MEASURED | init 1.24 / 1.30; iid 1.39 / 1.50; trained 1.52 / 1.68; fast 2.24 / 2.97 |
| errors, rule D + hi | MEASURED | y ≤ 2.7e−6, cotangents ≤ 6.0e−6 (realistic); **fails on structured adversaries**: y 2.6e−4, dt̄ 4.2e−4 (rule B on the same inputs: 1.7e−6 / 5.4e−6) |
| lo-slice only (the brief's literal idea), rule D | MEASURED | init 1.13 (BM 32) — **below 1.15** —, 1.17 (BM 16), 1.08 (BM 64); iid 1.22 / 1.26; trained 1.30 / 1.38 |
| Uniform τ = 2⁻⁹ (no τ_S) | MEASURED | Ā_log / dt_bias̄ error 2.7e−6 → 7.8e−6 (init), 1.4e−5 (iid, BM 16), 2.9e−5 (adv); τ = 2⁻⁵: 1.4e−4 (fails) |
| BM = 64 (wgmma M granularity) | MEASURED | init: 1.11 (B+hi), 1.13 (D+hi) — below 1.15; trained 1.24 / 1.27 |
| No-decay heads / zero regression | VERIFIED | slow-decay inputs: nothing skipped, bitwise = A8 bf16x2; skipping never adds MACs |
| Host synchronisation | none (argued §3) | rule D: loop extents from prefix sums in SRAM; rule B: + in-program reductions, warp-uniform predicates |
| D9: uncentred vs centred `t` on clipped cells | PROVED (1st order) + MEASURED | abs. error `≈|Δlse|` (2–9e−7 at M = 262144) vs `≈P_T|Δlse_T|`; matters when `|t| ≲ 1e−2` and P_T ≲ 0.1 (40–100× gain at P_T ≈ 1e−3); recommend the free shift `ŝ = (lse_T − log Z_tail^q) − t_T` from D8 |

## 1. Products, MAC shares, legality (C = 128, H = 64, P = 64, G = 8, N = 128)

Unit U = H·C²·P = 6.71e7 MACs per chunk. Dense bf16x2 = 25.5 U per chunk (fwd 6.25 U, bwd 19.25 U); lo slices = 12 U
(47 %). "struct" = fraction left after the exact causal/segment skip at BM = BN = 32 (2 resets per 1024 tokens).
"lo kept" = measured fraction of the struct lo MACs kept by rule D + hi at T = 1024 (init / trained-like).

| kernel: mm call | split operand | decay factor, block shape | dense MACs | share | struct | lo kept (init / trained) |
|---|---|---|---|---|---|---|
| K1: Bᵀ diag(le∘Δ) x | Bᵀdiag(leΔ) (N×C) | le_j, contraction blocks of BK | 2 U | 7.8 % | 0.91 | 0.67 / 0.49 |
| K3: C Bᵀ | — (inputs, 1 GEMM) | needed where L ≠ 0 | 0.25 U | 1.0 % | 0.63 | — |
| K3: C Hb (carry) | Hb (state) | d_i, output-row blocks of BM | 2 U | 7.8 % | 0.91 | 0.67 / 0.48 |
| K3: (L∘G∘Δ)_J x_J | the C×32 tile | L_ij, BM×32 sub-tiles | 2 U | 7.8 % | 0.63 | 0.89 / 0.81 |
| K4: Cᵀ diag(d) Ȳ | d∘Ȳ | d_i, contraction blocks of BK | 2 U | 7.8 % | 0.91 | 0.67 / 0.48 |
| K6: Ȳ Hbᵀ (→ C̄, wH→ā) | Hb | d_i, output rows; **τ_S** | 2 U | 7.8 % | 0.91 | 0.71 / 0.52 |
| K6: x Linᵀ (→ B̄, wL→ā) | Lin (costate) | le_j, output rows; **τ_S** | 2 U | 7.8 % | 0.91 | 0.72 / 0.53 |
| K6: B Lin (→ x̄) | Lin | le_j, output rows | 2 U | 7.8 % | 0.91 | 0.67 / 0.49 |
| K6: C B_Jᵀ, Ȳ x_Jᵀ | — (inputs) | needed where L ≠ 0 (ā uses W = M∘Z) | 1.25 U | 4.9 % | 0.61 | — |
| K6: M_Jᵀ Ȳ (→ x̄) | M = L∘G | L_ij, BM×16 sub-tiles (contraction) | 2 U | 7.8 % | 0.61 | 0.85 / 0.75 |
| K6: N_Jᵀ C (→ B̄) | N = L∘Z̃ | L_ij, sub-tiles (contraction) | 4 U | 15.7 % | 0.61 | 0.85 / 0.75 |
| K6: N_J B_J (→ C̄) | N | L_ij, sub-tiles (output rows) | 4 U | 15.7 % | 0.61 | 0.85 / 0.75 |

**Legal** for all ten split products: every sub-block's lo (or hi) slice contributes a disjoint set of terms to the
accumulation, so omitting it changes the result by exactly that set (Thm A); nothing else in the pipeline reads the
slices. The rectangle sums for ā use `W = M∘Z` elementwise (no slices) and are untouched; Z and G are still formed on
every structurally non-zero sub-tile. **Useful**: the six 1-D products give ≈ 75 % of the saving (structural ceiling
(C/BM − 1)/(C/BM) = 75 % at BM = 32: the block next to the chunk boundary always has decay ≈ 1); the 2-D products are
capped at 3 of 10 causal sub-tiles (BM = BN = 32), 21 of 36 (16×16).

## 2. Bounds

Notation: u = 2⁻⁸ (RNE to 8 significant bits), u32 = 2⁻²⁴, γ_k = k u32/(1 − k u32). A split product is P = A B with A a
binary32 intermediate, B ∈ F8 (representable), the bf16x2 engine forming `A_s = 2^{−e}A` (row prescale, exact),
`h = rn(A_s)`, `l = rn(A_s − h)`, `P̂ = 2^e(fl(hB) + fl(lB))`. The product is cut into sub-blocks β (2-D: rows I × cols J;
1-D: rows or contraction indices); A = Λ∘Ā with Λ ∈ [0, 1] the decay factor (L, d∘, ∘le) and Ā the undecayed operand.
`λ_β = max_β Λ`; since S is non-increasing, `λ_β = L[i0, j1]` (exactly 0 for the whole sub-tile iff a reset lies in
(j1, i0]), `d[i0]` (d non-increasing), `le[j1]` (le non-decreasing).

**Theorem A (selective two-slice product).** Let 𝒦 (lo kept), 𝒮₁ (hi only), 𝒮₀ (nothing) partition the entries of A by
sub-blocks, and P̂ = 2^e(fl((h∘1_{𝒦∪𝒮₁})B) + fl((l∘1_𝒦)B)). Then entrywise
`|P̂ − AB| ≤ ½u²|A_𝒦||B| + u|A_{𝒮₁}||B| + |A_{𝒮₀}||B| + γ_{k+1}(1 + 2u)|A||B|` (above the binary32 underflow
threshold, which the 2⁴⁰ prescale keeps out of reach for entries ≥ 2⁻¹⁵⁸·row max, THM-A8 §5).
*Proof.* For kept entries `h + l = A_s − ρ` with `|ρ| ≤ ½u²|A_s|` (THM-A1 L1); on 𝒮₁ the engine sums `h = A_s − r`,
`|r| ≤ u|A_s|`; on 𝒮₀ it sums nothing. All operands are in F8, so products are exact and only the binary32 accumulations
round: `γ_k(|h| + |l|)|B| ≤ γ_k(1+2u)|A_s||B|` plus one final addition. The power-of-two scaling is exact. □
Checked entrywise on 200 random products (decayed rows spanning e^±9, k ∈ {16, 32, 128}, decay and random skip masks):
max ratio 0.971. The u-term is attained: entries `1 + 0.999·2⁻⁸` give 0.995·u|A||B|.

**Corollary A1 (decay predicate).** If β ∈ 𝒮₁ ⇒ λ_β ≤ τ and β ∈ 𝒮₀ ⇒ λ_β ≤ τ_hi = uτ, the two skip terms merge into
`uτ·|Ā_𝒮||B|` (𝒮 = 𝒮₀ ∪ 𝒮₁) — the same coefficient as the kept-entry term ½u² when τ = u/2 = 2⁻⁹, but measured
against the *undecayed* operand. (Checked: max ratio 0.871.)

**Lemma H (homogeneous data).** If the per-step decay is constant within the chunk and the undecayed products
`|Ā_ij B_jp|` lie in [m, κm], then for every row the sub-tile corner predicate gives `Σ_{j∈𝒮(i)} L_ij ≤ τ Σ_j L_ij`, hence
skip term ≤ κτ·u·(row absolute mass) — i.e. ≤ κ × the 2-slice truncation bound ½u²·mass at τ = u/2. *Proof:* skipped
j have `i − j ≥ k*` with `e^{−αk*} ≤ τ`; geometric sums. □ (asserted for α ∈ [0.05, 3], τ ∈ {2⁻¹², 2⁻⁹, 2⁻⁷}.)
Heterogeneity κ is not bounded by any decay-only rule: that is what the structured adversary in §4 exploits.

**Lemma S (ā-reductions).** Within a chunk, `A Σ_{r≤i} Δ_r = |S_i|` and `A Σ_{r>j} Δ_r = ln(1/le_j)`. A skip error ε_i in
`wH_i = d_i⟨c_i, (ȲHbᵀ)_i⟩` enters every ā_r, r ≤ i, hence Ā_log with weight |S_i|; one in `wL_j` enters with weight
ln(1/le_j). So the coefficient of the Ȳ Hbᵀ / x Linᵀ skip terms in Ā_log (and, through σ'(u) ≈ Δ for small Δ, in dt_bias̄)
is `u·d|S| ≤ u·τ ln(1/τ)` (x ln(1/x) is increasing on (0, 1/e)) instead of uτ — 6.2× larger at τ = 2⁻⁹. Choosing
`τ_S ln(1/τ_S) ≤ τ` gives τ_S = 2⁻¹² (2⁻¹²·ln 2¹² = 2.03e−3 ≈ 2⁻⁹·1.04). K1/K4 errors reach ā only through
wH, wL, δ⟨Lin, Hb⟩ with weights ≤ 1/e (no τ ln(1/τ) factor). A hi-skipped Ȳ Hbᵀ / x Linᵀ row (λ ≤ uτ_S) drops the whole term and
enters with `uτ_S ln(1/(uτ_S))`, 1.7× the lo coefficient at τ_S = 2⁻¹² (set τ_hi,S = 2⁻²¹ for exact parity; measured
Ā_log / dt_bias̄ ≤ 6.0e−6 with τ_hi,S = 2⁻²⁰ under rule D, unchanged under rule B). Measured: uniform τ = 2⁻⁹ raises the Ā_log error 3–5×
(init 2.7e−6 → 7.8e−6, iid 1.4e−5, adversarial 2.9e−5); with τ_S = 2⁻¹² it stays at the bf16x2 value.

**Theorem B (end-to-end, rule D).** For each output Ω ∈ {y, h_T, x̄, B̄, C̄, ā, h̄₀}
`|Ω̂ − Ω| ≤ ε⁽²⁾_Ω + uτ·Φ_Ω + O(u³)`, and for the reductions Ā_log, dt_bias̄ the Ȳ Hbᵀ / x Linᵀ part of Φ carries
`uτ_S ln(1/τ_S)` instead. ε⁽²⁾_Ω is the error of full bf16x2 on the same inputs (no worst-case certificate exists at 1e−5,
THM-A1 remark; measured 2.4e−6). Φ_Ω ≥ 0 is the absolute-value majorant of Ω restricted to the skipped sub-blocks with
the skipped decay factor replaced by 1 (τ_S/τ in front of the YH, XL terms). Per head, chunk q, row i (Π δ = product of
the chunk decays in between, all |·| entrywise):

* `Φ_y,i = Σ_{j∈𝒮₃(i)} |G_ij|Δ_j|x_j| + [i∈𝒮_c] |c_i|ᵀ|H_q| + d_i|c_i|ᵀ Σ_{q'<q} Πδ Σ_{j∈𝒮₁(q')} Δ_j|b_j||x_j|ᵀ`
  (intra tiles, carry rows, state error from skipped K1 blocks); `h_T`: the last term at q = Q.
* `Φ_x̄,j = Δ_j[ Σ_{i∈𝒮_X(j)} |G_ij||ȳ_i| + [j∈𝒮_BL]|b_j|ᵀ|Λ_q| + le_j|b_j|ᵀ Σ_{q'>q} Πδ Σ_{i∈𝒮₄(q')} |c_i||ȳ_i|ᵀ ]`.
* `Φ_B̄,j`, `Φ_C̄,i`: the same with N = L∘Z̃ (|z_ij| = Δ_j|⟨ȳ_i, x_j⟩| in place of |G_ij|), summed over the heads of the
  group, plus (τ_S/τ) times the x Linᵀ (resp. Ȳ Hbᵀ) rows and the propagated costate (state) terms.
* `Φ_ā,r = (τ_S/τ)[Σ_{i≥r, i∈𝒮_YH} |c_i|ᵀ|H_q||ȳ_i| + Σ_{j<r, j∈𝒮_XL} Δ_j|b_j|ᵀ|Λ_q||x_j|]` + the K1/K4 errors propagated
  through wH, wL, δ⟨Λ, H⟩; dt̄ = (⟨X̃̄, x⟩ + Aā)σ'(u)1_act, Ā_log = AΣ ā_tΔ_t, dt_bias̄ = Σ dt̄ map these linearly (Lemma S).

*Proof.* Thm A/Cor A1 per product; every skip error is a perturbation of one intermediate that the rest of the exact
algebra (THM-A8 §2: K2/K5 recurrences with δ ∈ [0, 1], chain rule) carries linearly; products of a skip error with a
2-slice error are O(u³). □ Under Lemma H's homogeneity, Φ_Ω ≤ κ·(absolute mass of Ω) per path, so the skip term is ≤ κ
times the 2-slice truncation term.

**Theorem C (rule B).** Let a candidate β (λ_β ≤ τ) of a product feeding output block O be skipped only if
`u‖A_β‖_F‖B_β‖_F ≤ θ‖O_near‖_F/n_O` (hi slice also only if `‖A_β‖_F‖B_β‖_F ≤ θ‖O_near‖_F/n_O` and λ_β ≤ τ_hi), where
O_near is the sum of O's non-candidate contributions (computed with both slices) and n_O bounds the number of
candidates hitting O. Then `‖E_skip(O)‖_F ≤ θ‖R_O‖_F`, R_O = |A||B| on O's rows.
*Proof.* `‖r_βB_β‖_F ≤ ‖|r_β||B_β|‖_F ≤ u‖|A_β||B_β|‖_F ≤ u‖A_β‖_F‖B_β‖_F` (|r| ≤ u|A|, submultiplicativity), and
`‖O_near‖_F = ‖Σ_near A_βB_β‖_F ≤ ‖Σ_near |A_β||B_β|‖_F ≤ ‖R_O‖_F` (entrywise monotone); sum over the ≤ n_O skipped
candidates. □ With θ = ½u², `‖E_skip‖_F ≤ ½u²‖|A||B|‖_F` per product — the Frobenius form of the term full bf16x2 already
carries; composition along a path adds one such term per product (≤ 3 per output), and per-head references for B̄, C̄
(heads summed) cost a factor √(H/G) = 2.8. Not covered: ā through Ȳ Hbᵀ / x Linᵀ (their budget references are C̄, B̄);
there Thm B's τ_S term applies. References used (emulation in float64 of the binary32 operands; the kernel's accumulator
differs by O(u²)): K3 row block → near intra tiles (+ carry if not a candidate); K1, K4 → near contraction blocks;
x̄_J → near M_IJᵀȲ_I (+ B Lin rows); B̄_J (per head) → near N_IJᵀC_I (+ x Linᵀ rows); C̄_I (per head) → near N_IJ B_J
(+ Ȳ Hbᵀ rows). n_O = (#candidates) + 1.

**Thresholds.** τ = u/2 = 2⁻⁹ makes the skip coefficient equal ½u² (Cor A1); τ_S = 2⁻¹² from Lemma S; τ_hi = uτ keeps
the same coefficient for fully dropped blocks; θ = ½u². Rounding-noise model (THM-A1 §4): a skipped entry's error has
RMS σ₁λ_β|Ā| = 0.425u·λ|Ā| vs σ₂ = 0.16u² for kept ones, so at λ = τ = u/2 a skipped entry is 1.3× a kept one and most
skipped entries sit far below the corner value — which is why measured errors barely move.

## 3. In-program decision (no host synchronisation)

Rule D needs only the prefix sums already in SRAM for L, d, le. Per program, head and tile:

    # K3 (q, g), heads inner, full-height column tile J (BN = 32), row blocks of BM:
    lam[I]  = L_tile[i0(I), j1(J)]                      # nI binary32 reads; non-increasing in I (S monotone)
    i_lo(J) = min{ I : i0(I) > j1 and lam[I] <= tau }   # vector compare + reduction in registers
    i_hi(J) = min{ I : lam[I] <= u*tau }
    acc[rows < i_hi] += mma(hi(A_J)[rows < i_hi], x_J);  acc[rows < i_lo] += mma(lo(A_J)[rows < i_lo], x_J)
    # 1-D: d non-increasing  -> lo rows [0, i_d);  le non-decreasing -> lo rows [j_le, C)

Drop-in decision (numpy form of the emulator's `Pol.cand`; λ per sub-block as above):

    TAU, TAU_S, U8 = 2.0 ** -9, 2.0 ** -12, 2.0 ** -8      # TAU_S for Ybar Hb^T and x Lin^T only
    def keep(lam, tau):                                    # -> (hi kept, lo kept) per sub-block
        nz = lam > 0                                       # lam == 0: exact zero block, no MMA at all
        return nz & (lam > U8 * tau), nz & (lam > tau)
    # in mm(..., 'bf16x2'): h = where(hi_kept, h, 0); l = where(lo_kept, l, 0)  (== omitting those MMAs)

The extents are warp-uniform loop bounds computed on the device; no scalar leaves the program, so there is no host
sync and no data-dependent branch inside the MMA loop. Rule B adds per candidate one scalar compare of
`‖A_β‖_F‖X_β‖_F` (sum of squares fused into the elementwise formation of the L∘G∘Δ / M / N tile, ≈ C² + C·P flops per
head and chunk, < 0.5 % of the GEMM work, off the MMA units) against `θ‖acc_near‖_F/n` (one reduction of the
accumulator block); the lo/hi MMA of a row block is then predicated (warp-uniform). It needs near-first order: J loops
descending in K3 and K6 (correctness is order-free; only the reference grows), K1 contraction blocks from the chunk end,
K4 from the chunk start, and the carry / Ȳ Hbᵀ / x Linᵀ / B Lin products after the intra loops.

## 4. Measurements (`sweep3.jsonl`; columns: rel. L2 vs binary64; MAC ratio vs struct bf16x2 / vs A8 dense)

Distributions (`a10_data.py`): **init** A ~ U[1,16], softplus(dt_bias) ~ logU[1e−3, 1e−1], token jitter N(0, 0.58);
**iid** Δ ~ logU[1e−3, 1e−1] per (t, h); **trained** A = exp(U[log .5, log 32]), base Δ logU[1e−3, .3], t₃ jitter;
**fast** A = exp(U[0, log 64]), base Δ logU[1e−2, 1], t₃ jitter; **massive** = trained + x ×1000 on t = 0 and 0.3 % of
tokens; **slow** A ∈ [1, 4], Δ ∈ logU[1e−4, 1e−2]; **adv_orth** every head decays so that `L` at the first skipped
corner is τ/1.01, `b_31 = 2¹²e₀`, `c_i ⊥ e₀` for i < 64 and `c_i·e₀ = 1` for i ≥ 64 in each chunk (large G only on
skipped tiles); **adv_orth_bwd** the backward analogue on M_Jᵀ Ȳ (ȳ ×2¹² on row 64, c₆₄ = e₁, b_j·e₁ = 1 only for j < 32).
Configs: `τ:τ_S:θ:hi` (log₂ exponents; θ 'n' = rule D; hi 'u' = τ_hi = uτ, '0' = exact zeros only).

TABLE_T1024

TABLE_T4096

TABLE_SEEDS

## 5. D9 — binary32 error of t on clipped cells

Setting. Clipped rows of `impl/d9_clipped_tail_head.py` evaluate every cell log-ratio as the **uncentred**
`t_c = (z_c − y_c) − (lse − log Z_q)` (`sh = lse − lZ`; K slots y_c = y_i, capped y_c = y_K, floored y_c = −τ_q), and the
λ solve uses `m_T − lse`; unclipped rows use D8's **centred** `t_c = d_c − corr`, `d = δ − μ`, `corr = log1p(S_Q − 1 +
Σ Q expm1 d)`, which never touches lse. Exact identity on D8's K + 1 cells: `lse − log Z_q = μ + corr` (both equal
`log Σ_c Q_c e^{δ_c}` with the wire values), so a centred shift `ŝ = μ + corr` is available on every row for free.

**PROVED (first order; wire values y_I, log Z_q, log Z_tail^q and the binary32 logits z are the exact inputs).**
* Uncentred: `|t̂ − t| ≤ |Δlse| + u32(|z − y| + |lse − lZ| + |t|)`, Δlse = computed minus exact lse of the binary32 logits;
  the two inner subtractions are usually exact (Sterbenz), leaving `|Δlse| + u32|t|`. |Δlse| ≥ the representation error of
  lse (½ulp = 4.8e−7 … 1.9e−6 for lse ∈ [8, 64)) plus the log and sum errors (D8: ≤ 2.2 u32·|lse|).
* Centred shift: `|ŝ − (lse − lZ)| ≤ P_T|Δlse_T| + O(u32)(|μ| + |corr| + max|d_c|)`, since ∂corr/∂lse_T = Q_T e^{d_T}/Σ = P_T
  (the student tail mass) and nothing else in corr depends on a computed log-sum. So `t̂ = fl(z − y) − ŝ` has absolute
  error `≲ P_T|Δlse_T| + O(u32)`.
* Both are absolute errors. `Qφ(t) ≈ Qt²/2` and `P − Q = Q expm1(t) ≈ Qt`, so a cell's loss term has relative error
  `≈ 2|δt|/|t|` and `P_c − Q_c` (which forms c_I on the K slots) `≈ |δt|/|t|`.

**MEASURED** (`d9_t_error.py`; M = 262144, K = 64, student logits `30 tanh(z₀/30)` with z₀ ~ N(0, 2) and the K head
tokens shifted by `gap`; teacher = student + η·N(0,1) with the teacher's (K+1)-th token pushed over the cap so the row is
clipped (A = 1); lse, lse_T = max + log(sum) with a 1.2 u32 sum and binary32 log/add as in D8; median of 6 rows):

| gap → P_T | η | \|Δlse\| | \|δŝ\| uncentred | \|δŝ\| centred | median \|t_I\| | P−Q rel. err, unc / cen | loss rel. err, unc / cen |
|---|---|---|---|---|---|---|---|
| 0 → 0.94 | 1e−3 | 3.4e−7 | 3.4e−7 | 3.8e−7 | 7.1e−4 | 3.0e−4 / 3.6e−4 | 4.9e−5 / 4.6e−5 |
| 0 → 0.94 | 1e−5 | 1.3e−7 | 1.3e−7 | 2.9e−7 | 7.0e−6 | 1.3e−2 / 2.7e−2 | 2.8e−3 / 3.7e−3 |
| 12 → 0.094 | 1e−3 | 4.3e−7 | 4.3e−7 | 3.8e−8 | 6.7e−4 | 8.8e−4 / 4.1e−5 | 7.8e−6 / 6.4e−7 |
| 12 → 0.094 | 1e−5 | 2.1e−7 | 2.1e−7 | 3.1e−8 | 6.8e−6 | 3.7e−2 / 6.6e−3 | 2.9e−3 / 5.2e−4 |
| 20 → 6.5e−4 | 1e−2 | 8.2e−7 | 8.2e−7 | 3.9e−9 | 6.5e−3 | 9.9e−5 / 7.7e−7 | 1.5e−7 / 9.8e−9 |
| 20 → 6.5e−4 | 1e−3 | 6.4e−7 | 6.4e−7 | 1.3e−8 | 6.5e−4 | 7.5e−4 / 1.8e−5 | 1.1e−6 / 2.5e−8 |
| 20 → 6.5e−4 | 1e−4 | 7.5e−7 | 7.5e−7 | 1.7e−8 | 6.5e−5 | 1.1e−2 / 2.5e−4 | 7.3e−5 / 7.7e−7 |
| 28 → 9.1e−4 | 1e−5 | 6.9e−7 | 6.9e−7 | 7.4e−9 | 6.6e−6 | 8.3e−2 / 9.1e−4 | 5.9e−3 / 1.4e−4 |

**When the difference matters.** (i) Only on near-teacher cells: at |t| ≳ 0.1 both forms are below 1e−5 relative.
(ii) Only when the student tail mass P_T is small: the centred error is P_T|Δlse_T|, so at P_T ≳ 0.5 (flat teachers) both
forms sit at |Δlse| and centring gains nothing (rows 1–2); at P_T ≈ 1e−3 it gains 40–100× (rows 5–8). (iii) In the
(1,8,7) head the K-slot gradient already carries 1.5e−3 from the cast of du, so the uncentred c_I error is visible only
for |t| ≲ 5e−4; the binary32 loss value shows it from |t| ≲ 0.05. (iv) Capped and floored tokens' gradients
`S_Q p − c`, `S_Q p − ℓ` do not use t; free tail tokens use log λ, whose solve (`m_T − lse`) has the same |Δlse| error, so
`p((S_Q − 1) − expm1(log λ))` loses relative accuracy when λ ≈ 1 and S_Q ≈ 1 (near teacher). Clipping does occur near
the teacher (a tail token whose student logit crosses y_K), so (i) is a real regime.
**Recommendation (0 MACs):** take `ŝ = (lse_T − log Z_tail^q) − t_T` from D8's returned tail cell (= μ + corr up to two
roundings; when the tail cell is unused, Q_T = 0, compute μ + corr directly or keep lse − lZ) and use it in place of
`lse − log Z_q` in t_I, t_cap, t_floor and in the solve (`m_T − lse → m_T − log Z_q − ŝ`). Where D8 itself falls back
(an exponent above `EXP_SAFE`) its corr is `lse − lZ − μ`, so ŝ = lse − lZ: unchanged. Unclipped rows are untouched (bitwise D8). Not implemented
or run inside `impl/d9` by me (scratch-only rule); the error model above was measured on the isolated cell arithmetic.

## 6. Files

All under `scratch/coord1/prec-w4/` (no edits to `impl/` or `verify/`):
* `a8_snapshot.py` — frozen copy of `impl/a8_tiled_semisep_scan.py` (taken at the start of this task; planner import removed).
* `a10_selC.py` — the emulator (v3): `Pol.cand` (decay predicate, τ / τ_S / τ_hi), `Pol.budget2` (rule B), `mm2`/`mmB`
  (two-slice product with lo/hi slices restricted per sub-block — bitwise identical to omitting those MMAs), structural
  ledger; `a10_selB.py`, `a10_sel.py` earlier versions (v3 = v2 = v1 bitwise on shared configs, `check_v2.py`, `check_v3.py`).
* `a10_data.py` — distributions; `a10_run3.py` — driver (`python a10_run3.py T dist seed BM cfg…`, one JSON line per cfg).
* `sweep3.jsonl` (final), `sweep1.jsonl` (uniform-τ sweep, v1), `sweep2.jsonl` (rule D/B without hi-skip);
  `summ3.py`, `mktables.py`, `perprod.py` — summaries / the tables above.
* `thmA_check.py` — Theorem A entrywise, Corollary A1, Lemmas H and S.
* `d9_t_error.py` — §5.
Runtime: T = 1024 ≈ 4–7 s per configuration, T = 4096 ≈ 25 s (numpy, 1 thread).
