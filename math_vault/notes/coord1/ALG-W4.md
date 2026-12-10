# ALG-W4 — independent references and proofs for D9 (clipped tail) and A12 (grouped programs)

Agent `alg-w4` (coord1 wave 4). Everything is in `scratch/coord1/alg-w4/`. No code is shared with theo-d8, alg-w3 or
impl/d9. impl/ and verify/ were not edited. impl/a8 was patched only in-process, on a snapshot copy.
Suite: `OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 python -m pytest -q scratch/coord1/alg-w4/test_alg_w4.py`
gives **26 passed in 12 s**. binary64 unless stated. Seeds are fixed in the scripts.

| file | content |
|---|---|
| `d9_oracle.py` | dense binary64 water-filling by exact breakpoint search (no bisection on λ); per-token loss and `S_Q p − q̂`; fused h, W, b; complex-safe frozen-pattern loss; 80-digit mpmath version |
| `d9_symbolic.py` (`.out`) | SymPy S1–S4 and 80-digit M1–M2 (prints `ALL OK`) |
| `d9_threshold.py` (`.out`) | binary32 candidate solve (argmax rule) and the three pass-2 cap rules (value / log32 / clamp) on 47 rows |
| `d9_centred.py` (`.out`) | binary32 precision of t for clipped cells: uncentred vs centred, × S-form / plain / projection coefficients |
| `d9_impl_check.py` (`.out`) | read-only cross-check of impl/d9 (version on disk 05:11): fp64 exactness and binary32 precision near the teacher |
| `a12_patch.py` | patched copies of a8's K3/K6 (switches: engine mma16 / seq / blas, RESTART, PADJ, ROWRESTRICT, CONTIG, SELECT_LE, RECORD); next-fit slot layout with own-id zero-token gaps; per-row runner |
| `a12_oracle.py` | per-segment sequential scan (complex-safe) and complex-step gradients |
| `a12_bitwise.py` (`.out`) | 41 bitwise configurations, K6 cross-term counts, NaN isolation, the live impl/a8 |
| `a8_snapshot.py`, `a8_plan.py` | impl/a8 copied at 05:12 (it has the restart change and row restriction; later edits touched only K4) |

---

## D9 (a) — dense oracle and Danskin's gradient

**Definition (as implemented in `d9_oracle.row`).**
* `Q_i = e^{y_i − logZq}`, `c = e^{y_K − logZq}`, `ℓ = e^{−τ_q − logZq}` (0 if τ_q = None), `ε = e^{logZtq − logZq}`, n = M − K.
* Tail target: `q̂_j = clip(λp_j, ℓ, c)` with `Σ_tail q̂ = ε_eff := clip(ε, nℓ, nc)`.
* Degenerate rows: ε ≥ nc gives all capped; ε ≤ nℓ gives all floored. The latter includes ε = 0 with ℓ = 0, where q̂ = 0 and each cell contributes its limit p_j.
* Loss: `L = Σ_I Q_i φ(log p_i − log Q_i) + Σ_tail q̂_j φ(log p_j − log q̂_j)`, with `φ(t) = expm1(t) − t`. Large t uses `(P − Q) − Qt`.
* `S_Q := Σ_I Q_i + ε_eff`. This equals the sum of the wire Q on every non-degenerate row.

**Water-filling (`solve_tail`).** Let `G(β) = Σ clip(e^β p_j, ℓ, c)`. It is continuous and nondecreasing, and piecewise linear in λ = e^β.
* Breakpoints: `log c − log p_j` (capped iff β ≥ it) and `log ℓ − log p_j` (floored iff β ≤ it).
* The breakpoints are sorted and de-duplicated (tied tokens merge), and a binary search finds the bracketing pair.
* The pattern is read off the open interval, and `λ = (ε − Ac − Bℓ)/S_free` is computed with `math.fsum`.
* A KKT violation is returned in log units.

### Theorem D9.1 (PROVED)
Let 𝒬 = {q̂ : ℓ ≤ q̂_j ≤ c, Σ q̂ = ε_eff} and `F(z, q̂) = Σ_cells Q_c φ(log P_c − log Q_c)`. Then:
* (i) The minimiser of F over 𝒬 is unique and equals `clip(λp, ℓ, c)`.
* (ii) `L(z) = min_𝒬 F` is C¹ with `∇_z L = S_Q p − q̂*`, for any S_Q. No derivative through λ is needed.
* (iii) With the pattern frozen, the free tokens form one bucket cell (P = S_free, Q = ε_f). L is then exactly the D8 bucket loss over the partition {slots, each capped token, each floored token, free aggregate}.

*Proof.*
* (i) `F = ΣP − ΣQ + Σ Q log Q − Σ Q log P`. On 𝒬, ΣQ is constant and ΣP ≡ 1, so minimising F means minimising the strictly convex `Σ q̂ log(q̂/p)` over a compact polytope. The KKT stationarity condition `log(q̂_j/p_j) + 1 + ν + β_j − α_j = 0` gives `q̂_j = clip(p_j e^{−1−ν}, ℓ, c)`. The multipliers are `log(λp_j/c) ≥ 0` (capped), 0 (free) and `log(ℓ/λp_j) ≥ 0` (floored); this is S4.
* (ii) 𝒬 does not depend on z, F and ∇_z F are continuous on ℝ^M × 𝒬, and the minimiser is unique. Danskin's theorem therefore gives `∇L = ∇_z F(z, q̂*)`. Moreover `∂_z F = −Σ_c Q_c ∂ log P_c = −q̂ + (Σ_c Q_c) p = S_Q p − q̂`. The gradient is continuous because q̂*(z) is continuous (Berge: unique minimiser on a compact set), so L ∈ C¹.
* (iii) `Σ_free λp_j φ(−log λ) = ε_f φ(log S_f − log ε_f)` with λ = ε_f/S_f (S2). The cell derivative `Σ_c (P_c − Q_c)([j∈c] p_j/P_c − p_j)` gives `S_Q p_j − q̂_j`, using `ε_f p_j/S_f = λp_j` on the free cell. ∎

**VERIFIED.**
* SymPy S1: with a symbolic frozen pattern (2 slots, 1 capped, 2 free, 1 floored, general S_Q) and λ(z) re-solved, `dL/dz_k − (S_Q p_k − q̂_k)` simplifies to 0.
* M1: 80-digit central differences of the **re-solved** loss (water-filling recomputed at every evaluation) match the formula to 1.4e−54, with caps and floors active.
* M2: a token placed exactly on the cap boundary (|gap| = 2e−81) has left and right derivatives that agree with each other and with the formula to 3e−54. So L is C¹ across a pattern change.
* Oracle vs 80 digits (caps, caps + floors, integer ties, all-capped, all-floored, free): loss ≤ 1e−14 relative, dz ≤ 1e−15. Tied tokens receive identical q̂.
* M = 131072 rows (llm_low K64, zipf K32, floor_bind K32): KKT violation ≤ 1e−12 and `Σ q̂ = ε` to 1e−14. theo-d8's independent bisection oracle `dense_kd` agrees to 1e−12 (loss) and 1e−14 (dz).
* Complex-step (h = 1e−30) through λ(z) with the pattern frozen gives dz to 2e−16. Through the softcap into h, W, b (N = 3, M = 40, H = 5, τ = 3, τ_q = 2, row weights, caps and floors) it agrees to 1e−15.
* impl/d9 (fp64) matches the oracle to ≤ 2.6e−16 on cap rows, cap + floor rows (4 Newton passes) and > mc capped rows (A = 400; 2 passes).

## D9 (b) — certificate and the pass-2 cap threshold

Notation: candidates `v_(1) ≥ … ≥ v_(mc)` (the top-mc tail values); `R_N` is the mass of the non-candidates; z_min is the tail minimum; `S_{>A} = Σ_{k>A} p_(k)`.

### Theorem D9.2 (argmax rule; PROVED)
Let `G_C(λ) = Σ_k min(λp_(k), c) + λR_N` and `λ_A = (ε − Ac)/(S_{>A} + R_N)`. Then **λ_C = max_A λ_A**, and the maximisers are exactly the consistent patterns. The maximum is attained at a strict value drop (or A = 0).

*Proof.* The line `g_A(λ) = Ac + λ(S_{>A} + R_N)` satisfies g_A ≥ G_C pointwise, because min(x, c) ≤ c for k ≤ A and min(x, c) ≤ x for k > A. Since both are increasing, g_A(λ_A) = ε = G_C(λ_C) ≤ g_A(λ_C), so λ_A ≤ λ_C. Equality holds iff G_C(λ_A) = ε, i.e. iff A is consistent. For strict drops A_0 < A_1 < …, the intervals `[c/p_(A_k), c/p_(A_{k+1})]` on which pattern A_k is consistent tile [0, ∞), so some strict drop is consistent. ∎

The rule needs no threshold comparison. impl/d9 instead uses log-space consistency tests with a strict `<`. If λ lands exactly on a breakpoint, those tests can reject both patterns and send the row to Newton. That is exact, but it costs passes.

### Theorem D9.3 (certificate; PROVED)
If A* < mc and `λ_C p_min ≥ ℓ`, then λ_C = λ* and q̂* = (c on the top A* candidates, λ_C p elsewhere).

*Proof.* Every non-candidate has `z ≤ v_(mc) ≤ v_(A*+1)`, so `λ_C p ≤ λ_C p_(A*+1) ≤ c`. Every tail token has `λ_C p ≥ λ_C p_min ≥ ℓ`. Hence `G(λ_C) = G_C(λ_C) = ε`. Uniqueness follows because the free set is non-empty (it contains the candidates after A*). ∎

### Theorem D9.4 (value threshold; PROVED)
For A* at a strict drop with A* < mc, `{tail j : z_j ≥ v_(A*)}` is exactly the capped set (with θ = +∞ for A* = 0), **ties included**, provided pass 2 sees bitwise the pass-1 z.

*Proof.* Positions k ≤ A* have v ≥ v_(A*). Positions k > A* have v ≤ v_(A*+1) < v_(A*), by the strict drop. Non-candidates have z ≤ v_(mc) < v_(A*). Since p is increasing in z, top-A* by p equals {z ≥ v_(A*)}. ∎

Two consequences:
* A mid-tie A (v_(A) = v_(A+1)) cannot be reproduced by **any** threshold on z, so restricting the scan to strict drops is necessary.
* Pattern differences against the dense oracle can occur only where λp = c, and there the values coincide.

VERIFIED by the hypothesis property test: 40 instances, n ≤ 300, mc ≤ 24, integer-tied logits, τ_q ∈ {None, 3}. Whenever A* < mc and no floor binds, the certificate holds; λ matches to 1e−12; q̂ matches to 1e−13·c; no tie group is ever split. impl/d9 already uses `thi = v[A−1]` for certified rows and the exact min capped z for Newton rows.

### What can go wrong with θ_hi = y_K + sh − log λ in binary32 (VERIFIED, `d9_threshold.out`)
1. **Rounding.** On 45 realistic M = 131072 rows, `|θ32 − θ*| ≤ 1.2e−6`, while the closest tail logit was ≥ 4e−5 from θ*. Result: 0 pattern flips with binary32 or bf16-tied logits, and all three rules give identical gradients (1e−8–1e−6 rel-L1). A flip needs a logit within δθ of θ*, and costs ≤ c·δθ per flipped token. So the log threshold is safe whenever pass 2 uses λ from the same solve.
2. **Pattern drift.** If θ is recomputed from a *later* λ (for example after the final Newton update), or uses a different precision than the counting pass, tokens within δθ flip. Then the pass-2 Σq̂ ≠ ε, by ≤ #flips·c·δθ. Remedy: reuse the θ (or the value) that produced the counted pattern.
3. **Breakdown when ε_f = ε − Ac cancels.** When almost all tail mass is capped (`1 − A·c/ε` near u32), log λ is ±∞ or NaN. A NaN θ caps nothing (NaN compares false), an O(1) error on every capped token. The value threshold confines λ to the free tokens, whose total target is ε_f, so the error is ≤ |Δε_f|.
   * The bf16 "tie-cut" rows show the pattern there is **set by the wire**, not by the arithmetic: the binary32 solve picks A = 165/166, the binary64 oracle on the binary64 wire picks 168, and the binary64 oracle on the binary32-rounded log Z_tail^q picks 165/166.
   * One binary32 ulp of log Z_tail^q moves A from 165 to 168. The gradient difference is 6e−9–1.3e−8 rel-L1.
4. **The value threshold's own weakness.** It requires bitwise-identical pass-2 logits. With a ≤ 1-ulp difference (a non-deterministic recompute), the A-th token flips with error up to `c(e^{v_(A) − v_(A+1)} − 1)`; measured up to 1.5e−3 rel-L1 versus 2e−7 for log32. **Recommended rule:** `θ = min(v_(A), max(θ_log, next_up(v_(A+1))))`, with NaN replaced by v_(A). It is exact on bitwise logits (any θ in (v_(A+1), v_(A)] is) and as robust as log32 under recompute. VERIFIED: 0 flips in both regimes.

## D9 (c) — precision of t for clipped cells

**Centred form (PROVED; SymPy S3).** The cells and their δ, Q are:

| cell | δ | Q |
|---|---|---|
| slot i | z_i − y_i | Q_i |
| capped j | z_j − y_K | c |
| floored j | z_j + τ_q | ℓ |
| free aggregate | `lse_free − logZtq − log1p(−(Ac + Bℓ)/ε)` | ε_f |

Then `Σ_c Q_c e^{δ_c} = Z_p/Z_q` exactly. For **any** μ0, `sh = μ0 + log1p((S_Q − 1) + Σ_c Q_c expm1(δ_c − μ0))`, and `t_c = (δ_c − μ0) − ρ`. A first-order error in μ0 cancels in t_c. In binary64 the centred and uncentred t agree to 1e−14 (test). The capped-cell sums come from the candidate list (certified rows) or the Newton pass statistics.

**When it matters (VERIFIED, `d9_centred.out`).** Rows: bf16 llm_mid teacher with a 16-token tie at the top-K cut, so capped cells exist near the teacher; student z = y + 3 + ηg in binary32; M = 32768; 8 seeds. Entries are max rel-L2 of dz:

| η (KL median) | U/S-form | plain `S_Q p − c` | C/S-form | **U/proj** | C/proj |
|---|---|---|---|---|---|
| 1e−1 (3.6e−3) | 8.7e−6 | 9.3e−6 | 1.1e−6 | **2.5e−7** | 1.1e−6 |
| 1e−2 (2.2e−5) | 4.7e−4 | 5.0e−4 | 1.9e−5 | **3.4e−6** | 1.9e−5 |
| 1e−3 (2.6e−7) | 1.4e−3 | 1.3e−3 | 1.7e−4 | **8.1e−5** | 1.7e−4 |
| 1e−5 (3.6e−11) | 2.2e−1 | 2.2e−1 | 1.6e−2 | **2.4e−3** | 1.6e−2 |

* Without the projection, the uncentred S-form and the plain form lose digits as `u32·|lse|/|t|`. Centring gains 10–25×, but it has a floor: the per-cell rounding of δ_f (a large-magnitude `lse_free − logZtq`) enters every cell through μ with weight ε_f. This is D8's δ_T floor.
* With the projection `z̄ = −p expm1(−t) − μ_p p`, the uncentred form is best. Every lse/sh error is a common shift; the projection removes it, and the residual is proportional to z̄ itself. **Centring then does not matter.**
* Loss value: both forms are similar (U 2.2e−4, C 7.7e−4 at KL 3e−9). It is limited by the per-cell rounding u32·|δ|, giving relative error ≈ √(2/L)·u32|δ|.
* **impl/d9 (05:11) clipped rows:** in binary32 near the teacher, the error is 2.7e−5 / 1.7e−4 / 2.3e−4 / 2.4e−4 (η = 1e−1…1e−4), against U/proj 5.4e−7 / 3.8e−6 / 4.4e−6 / 4.2e−6. That is ≈ 50× worse, and almost entirely in the **slot cells**: its uncentred `cIC = Q expm1(t_I) + (S_Q − 1)p_I`, without projection (`d9_impl_check.out`). Unclipped rows keep D8's centred form and are unaffected.

---

## A12 — grouped short-segment programs on the A8 kernels

**Layout.**
* Segments ≤ C are packed next-fit, in stream order, into C-row programs, each at a slot offset ≡ 0 (mod align).
* Gap rows are zero tokens (x = B = C = 0, ȳ = 0, finite dt) and each gap has its **own** segment id.
* Segments > C are cut into C-chunks from their own start. Their remainder is either its own program or (`tail0`) slot 0 of the next grouped program, as a continuing piece with a carry-in.

### Theorem A12.1 (exact arithmetic; PROVED)
The A8 forward and adjoint over such programs equal the per-row scans, for y, x̄, dt̄, B̄, C̄ and the cross-token gradients dt_bias, A_log, D. This also holds with a continuing tail in slot 0.

*Proof.*
1. **Decay.** With restart, the prefix sums of each run of equal ids are the per-row ones. `L_ij = [i ≥ j][seg_i = seg_j]e^{S_i − S_j}` is block-diagonal over runs. `d = [seg = seg_prev]·…` is non-zero only on a first run that continues the previous chunk; `le = [seg = seg_last]·…` is non-zero only on the last run.
2. **Forward.** Y = (L∘G)diag(Δ)X + diag(d)C·Hin. Row i of segment s sums only over j ∈ s, which is the per-row chunk of s. The carry term is 0 for a whole segment (d = 0), as in its per-row run (Hin = 0). For a slot-0 tail, Hin is the carry from its previous C-chunk, a single-piece program identical to the per-row chunk.
3. **Costates.** Lin[q] = U[q+1] + δ_{q+1}Lin[q+1]. U[q+1] is non-zero only on rows of q+1 that continue q's last run; δ_{q+1} is non-zero only if q+1's last row continues. So the costate is non-zero only along a split segment, and it equals the per-row K5 chain.
4. **K6 per token.** X̄ = MᵀȲ + le·(B Lin), C̄ = N B + d·(Ȳ Hinᵀ), B̄ = Nᵀ C + le·(X̃ Lin), with M = L∘G and N = L∘Z block-diagonal.
5. **ā.** `ā_r = Σ_{i≥r>j} W_ij + Σ_{i≥r} wH_i + Σ_{j<r} wL_j + δ⟨Lin, Hin⟩`. A non-zero W_ij needs seg_i = seg_j, and i ≥ r > j then forces seg_r = seg_i, because runs are intervals. So the rectangle is the per-row one. wH lives on the first run and wL on the last.
6. **Gap rows.** They contribute exactly 0: x = B = C = 0 gives W = wH = wL = 0 and gxx = 0. The cross-token sums are therefore sums of the per-row contributions. ∎

VERIFIED (fp64, the patched program run against my sequential oracle and complex-step): align 8 / 16 at C = 32, and tail0 at C = 16. y ≤ 1.1e−15, x̄, dt̄, B̄, C̄ ≤ 1.7e−15, dt_bias, A_log, D ≤ 8.3e−16. The test asserts < 1e−13.

### Theorem A12.2 (per-token bitwise equality; sufficiency PROVED, necessity by counterexample)
For a real token, y, x̄, dt̄, B̄ and C̄ are bitwise equal (`==`, i.e. up to the sign of an exact zero) to the per-row run of its segment **with the same rules**, under these conditions:
* **(B1) Alignment.** Every slot offset ≡ 0 mod 32 = lcm(BN_FWD 32, BN_BWD 16, engine k-group 16).
* **(B2) Restart.** Prefix sums restart at every run start.
* **(B3) Fixed tile width.** Every J tile has full width BN in both runs (PADJ); alternatively, both runs use C-padded chunk extents.
* **(B4) Engine.** Each GEMM output entry is a fixed function of its k-sequence, independent of the M/N extents. Prepending or appending whole k-groups of exact-zero products, or zero-padding the last group, leaves it unchanged. Every other reduction (the ā tile sum, the cumsums) has a fixed order, independent of array layout.
* **(B5) Finite data.** Masked products are then exact ±0.

*Sufficiency (op-sequence lemma).*
* Decay values are identical (B2).
* The N- and P-contractions (Gm, GJ, ZJ) are row-independent (B4).
* K3: the 32-column tile partition of the segment coincides (B1). A tile never mixes two real segments, so other columns are gap columns, giving exact-zero products where the per-row run has padding (B3, B5). Tiles that miss the segment add an exact ±0.
* K6 (16-column tiles): C̄ and the ā tile sums are handled the same way.
* The row contractions for x̄ and B̄ (k = chunk rows) have the segment's terms at offset o_s ≡ 0 mod 16, so the k-groups align. Groups outside the segment are whole zero groups (B4).
* The bf16x2 row maxima range over exact zeros outside the segment, so the prescale is the same.
* The cumsums wLx, flip-cumsum(wH) and V carry only exact zeros across pieces (next item). Leading zeros in a sequential sum are neutral.

*K6 cumsums carry only exact zeros (PROVED; VERIFIED).*
* wL ≠ 0 only on the chunk's last run (le mask), and wH ≠ 0 only on the first (d mask).
* W_ij = 0 for seg_i ≠ seg_j, so every cross term of a V suffix sum is 0.
* For r > j with seg_r ≠ seg_j, every i ≥ r has seg_i > seg_j, so V_rj is a sum of zeros.
* The instrumented counts of **non-zero** cross terms are wL 0, wH 0, W 0, ab-terms 0, for whole segments at align 32 and 16, for long segments with tail0, and for bf16x2.

Measured mismatches y/x/dt/B/C (lengths 1–128, C = 128, H4 G2 P8 N16; `a12_bitwise.out`):

| configuration | MMA-16 | sequential | BLAS |
|---|---|---|---|
| align 32 + restart + padJ (also row-restricted; also vs C-padded per-row; bf16x2) | **0** | **0** | **0** |
| align 16 | y 130 | y 464 | y 801 |
| align 8 | all five | y, dt, C | y, dt, C |
| no restart | dt 75 | dt 77 | dt 77 |
| no padJ, per-row ragged | dt 28 | dt 28 | y 511, dt 28 |
| no padJ, per-row C-padded | 0 | 0 | 0 |
| a8's `np.sum(np.where(…), -1)` (layout-dependent order) | 0 | **dt 63** | 0 |
| long segments, tail0 (bf16x1, bf16x2) | 0 | — | C 1 (vs ragged), 0 (vs C-padded) |
| production dims H8 G1 P64 N128 | 0 | — | — |

Necessity, per output:
* y needs offsets ≡ 0 mod 32: the K3 tiles.
* C̄ and ā need offsets ≡ 0 mod 16: the K6 tiles, with any engine.
* x̄ and B̄ need offsets ≡ 0 mod g_engine: 16 for MMA-16; under a sequential engine and under this BLAS, align 8 left x̄/B̄ intact.
* Restart and padJ are each necessary (table above).
* BLAS violates row-independence (B4) in one C̄ word, for a ragged-M per-row chunk.

### NaN isolation (VERIFIED)
One NaN in a segment's x or B, in a shared program. With the old a8 K3/K6 and no row restriction, it leaks into 2048 y and 2048 C̄ entries of the other segments. With row restriction but `wL = le·(…)` multiplicative, dt̄ still leaks (252 entries, through the wLx cumsum). With both row restriction and an le select there are 0 leaks. The **live impl/a8** (05:19) already has both and isolates (0 leaks in bf16x1 and bf16x2).

### The live impl/a8 on the grouped layout (BLAS, restart, row-restricted, no padJ)
* Against per-row runs with a8's default C-padding: **0 mismatches**.
* Against per-row runs with the same segment-local ragged chunks: y 511, dt 28 (bf16x2: y 520). With a tail0 piece: y 213, dt 14, C 1. At align 16: y 1007.

## Plan changes I recommend
1. **D9 precision.** In clipped rows, use THEO-D8's projection coefficients `−p expm1(−t) − μp`, where μ is a per-row scalar over the slots, the capped list and the free aggregate. Measured ≈ 50× better than impl/d9's uncentred S-form, which loses D8's near-teacher guarantee (2.4e−4 vs 4e−6).
2. **D9 pass-2 threshold.** Keep the value threshold (proved exact). Make it recompute-robust with the clamp θ = min(v_(A), max(θ_log, next_up(v_(A+1)))), or assert that pass-2 logits are bitwise equal to pass 1 (staged or deterministic recompute).
3. **A12 bitwise reference.** Either pad ragged J tiles to BN, or define "per-row" as a8's C-padded run; the live a8 then already matches. Make the ā tile sum order-fixed (`np.ascontiguousarray`, or an explicit sequential sum): the reference's bitwise claim currently depends on numpy's stride choice.
4. **A12 extension.** A continuing remainder of a long segment in slot 0 is bitwise exact (MMA-16, bf16x2), so long-segment tails can be grouped too.

## Limits
* The MMA-16 and sequential engines are models. The bitwise *conditions* are engine-independent statements; the *counts* are not.
* No cost or SRAM work was done (out of scope).
* The cross-token reductions (dt_bias, A_log, D) are equal only to rounding (≤ 3e−15 relative).
* The D9 binary32 studies use synthetic THEO-D2 families plus constructed tie and near-teacher rows.
