# PREC-W5 — A4(b) gated-delta UT transform stability, A4(a) rotation angles, I4 lse consistency

Agent `prec-w5` (coord1, wave 5). Scripts and raw data: `scratch/coord1/prec-w5/`. Engine emulation `eng.py`
((1,8,7) RNE operands, binary32 accumulation, power-of-two prescale; schemes `x1` 1-slice, `x2` 2-slice
(GR/RG asymmetric 2 GEMMs, GG Ozaki-2 3 GEMMs), `x3` 3-slice (GR/RG 3 GEMMs, GG 6-term), `fp32` SIMT, `tf32`).
GDN model, chunk form and manual adjoint: `gdn.py`. The adjoint matches complex-step derivatives of the per-step
binary64 oracle to < 7e−16 (`check_gdn.py`). Errors below are relative L2 against the binary64 per-step oracle (forward)
or the binary64 chunk adjoint (cotangents). q, k, v, Ōbar are (1,8,7)-representable. u8 = 2⁻⁸, u32 = 2⁻²⁴.
"cot" = worst over dq, dk, dv, dβ, da (log-decay), dS0.

## 0. Verdict table

| # | item | status | result |
|---|---|---|---|
| G1 | closed form `T_im = −β_i β_m α_i k_mᵀ A_{m+1}⋯A_{i−1} k_i` (i > m), `A_s = α_s(I − β_s k_s k_sᵀ)`; entrywise bound | **PROVED**; VERIFIED (72 configs, max ratio 1.000) | `|T_im| ≤ β_i β_m ‖k_i‖‖k_m‖ Γ_im Π_{s=m+1}^{i−1} max(1, |1−β_s‖k_s‖²|)`. With unit keys and β ≤ 2, `|T| ≤ 4Γ`: **T does not grow with C**. T grows exponentially only when β‖k‖² > 2, and the recurrence then expands by the same factor |1−β‖k‖²| |
| G2 | row/column energy identities | **PROVED**; VERIFIED (max 0.999) | `Σ_{m<i} ((2−β̃_m)/β_m)(T_im/Γ_im)² ≤ β_i²‖k_i‖²` (and the column version), with β̃ = β‖k‖². If β ≤ β_max < 2, `‖T_{i,:}‖₂ ≤ β_i √(2/(2−β_max))`. The identity says nothing at β = 2: row sums of \|T\| reach 4(C−1) (measured: 62 at C = 64 with near-parallel keys and β ∈ [1.95, 2]) |
| G3 | binary32 forward substitution for `X = (I+L)^{-1}` | **PROVED** (first order); VERIFIED (max err/bound 0.12) | `|X̂ − X| ≤ |X| ΔL |X|`, with `ΔL = C u32|L| + β∘Γ∘(γ_d|K||K|ᵀ + (2|D|+6)u32|KKᵀ|)`. Measured `‖T̂−T‖_F/‖T‖_F`: ≤ 2.7e−7 when β‖k‖² ≤ 2, except near-parallel keys with β → 2 (≤ 3.6e−6); ≤ 7.7e−7 for expansive keys (β‖k‖² ≈ 16, max\|T\| = 3.2e5). The a-priori bound is 100–3000× pessimistic |
| G3b | blocked inverse (16×16 diagonal blocks + merge GEMMs) | MEASURED | merges in fp32 or x3: same error as plain substitution. Ozaki-2 merges: fine on benign data, 1.5e−4 on adversarial data even when everything else is x3. tf32 merges: 2e−5 to 5e−3, ✗. bf16 merges: 1.5e−4 to 3e−2, ✗ |
| G4 | errors across chunks contract | **PROVED** | `‖Ŝ_n − S_n‖ ≤ Σ_c ‖Δ_c‖ Π_{c'>c} γ^{(c')}`. Worst case grows linearly in the number of chunks, never exponentially. With decay the sum is geometric |
| G5 | second amplification mechanism: innovation cancellation `ρ_EK = ‖|E|ᵀ|K|‖/‖EᵀK‖` (also in P·E) | MEASURED (`canc.py`) + argument | median 3–4 (iid keys), 13 (near-parallel keys, β ≤ 1), 30 (near-parallel keys, β → 2). No a-priori bound. Repeated keys with fluctuating values give about min(C, memory) |
| E1 | x2 everywhere (2-slice every generic operand) | MEASURED, 11 input families × C ∈ {16,64} × d ∈ {64,128,256} | **forward ≤ 6.0e−6, cot ≤ 9.6e−6** on benign inputs (iid, β ∈ [0,2] with decay, strong/stagnating decay, predictive values, unnormalised keys). **✗ on adversarial inputs**: near-parallel keys 1.5e−5 / 4.8e−5; β → 2 with α = 1: 2.3e−5 / 3.1e−5; both together: 6.7e−5 / 3.2e−4 |
| E2 | which operands need 2-slice for 1e−5 / 5e−5 | MEASURED (ablation over 6 forward + 17 backward products) | **every non-representable operand.** Putting any single product back to 1-slice raises the error to 1e−4–3e−3. Only KKᵀ and QKᵀ (both operands are inputs) stay one GEMM |
| E3 | 1-slice everywhere (x1, fla-like) | MEASURED | at the bf16 level (forward 2.7–3.4e−3, cot 2.9–5.6e−3, within 1.5× of 2⁻⁸) on every input family where x2 meets the targets. Where x2 fails (coherent keys; near-reflections with α = 1): 6.4e−3–3.3e−2 forward and up to 8.8e−2 cot at N = 512; 3.3e−2 (β → 2, α = 1) and 4.6e−1 (repeated reflections) at N = 32768 |
| E4 | per-chunk guard escalating x2 → x3 | MEASURED, 44 configs | trip if `kbar > 0.5` or `max rowsum|T| > 16` or `p > 0.9` (definitions §1.8): **all ≤ 5.8e−6 forward, ≤ 9.6e−6 cot**. Escalated chunks cost 1.71× x2 MACs |
| E5 | long sequences, α = 1, N up to 32768 | MEASURED | β ∈ U(0,2): no growth with N; x2 9.5e−6–1.03e−5 (**borderline**), x3 2.4e−7. β ∈ [1.95,2]: error saturates; x2 5.5e−5 ✗, x3/guard 1.7e−6 ✓. β = 2 exactly with keys drawn from 8 directions: **even the binary32 chunk form fails** (7.8e−5; per-step binary32 recurrence 5.8e−6) |
| E6 | double-single prefix sum for the log-decay | MEASURED | load-bearing as in A8: stagnation input gives 7.0e−5 without it, 5.2e−6 with it |
| R1 | A4(a) angle scheme | error model + MEASURED | **Lds2** (local per-chunk angles; θ = Δω kept as exact hi+lo; renormalised double-single prefix sum; `cos(hi) − lo·sin(hi)`): **≤ 3.7e−7** from angles at Φ_max = 4.9e4, N = 32768. Global binary32 Φ: up to 4.8e−2. Per-step complex64 recurrence: up to 2.9e−5 |
| R2 | A4(a): rotated B̃, C̃ are generic operands | MEASURED | G̃ = C̃B̃ᵀ and the carry C̃·H need Ozaki-2. A8's G = CBᵀ was a single GEMM. x2 total 5.0e−6, x1 2.9e−3 |
| I1 | bitwise S, m, l, P, lse in both D_V-half programs | **PROVED** (determinism) + VERIFIED on `impl/i1` | holds when the S/softmax operation sequence is identical: one compiled kernel, half index used only in V/O addressing. impl/i1 with V split and BM doubled: lse of both halves and both O halves are **bitwise equal** to the unsplit run |
| I2 | discrepancy when not bitwise | bound + MEASURED | ≤ 6 ulp of lse (≤ 9.5e−7 absolute), l relative ≤ 1.1e−6, ≤ 9e−5 of bf16 O elements move by 1 ulp. The engine's own O error is 1.2e−3, so the mismatch is numerically negligible |

## 1. A4(b) — gated delta rule, UT transform

### 1.1 Model and chunk form used (all claims refer to this)

`S_t = α_t S_{t−1}(I − β_t k_t k_tᵀ) + β_t v_t k_tᵀ`, `o_t = S_t q_t`, S ∈ R^{dv×dk}, α_t = e^{a_t}. A brief that writes
`D_t − β k kᵀ` with D_t = α_t I is the same model after reparametrising β ← α β. Inside a chunk with
γ_i = Π_{s≤i} α_s, Γ_ij = γ_i/γ_j (i ≥ j), and the innovation `e_i := β_i(v_i − α_i S_{i−1}k_i)`, one has
`S_i = α_i S_{i−1} + e_i k_iᵀ`, which gives

    L = diag(β) strict_lower(Γ∘KKᵀ),  T = (I+L)^{-1} diag(β),  E = T(V − diag(γ) K S0ᵀ) = U − W S0ᵀ  (U = TV, W = T diag(γ) K),
    O = diag(γ) Q S0ᵀ + tril(Γ∘QKᵀ) E,      S_C = γ_C S0 + Eᵀ diag(γ_C/γ) K.

Orderings measured: A (fla: E = U − W S0ᵀ), B (E = T(V − K̃S0ᵀ)), and S (E by direct forward substitution on the
dv right-hand sides). The forward pass of all three, and the blocked inverse, match the oracle to 3e−16.

### 1.2 Theorem G1 (closed form and entrywise bound of T) — PROVED

E is linear in V with coefficient matrix T. Take S0 = 0 and only v_m = w ≠ 0. Then S_m = β_m w k_mᵀ and
S_{i−1} = S_m A_{m+1}⋯A_{i−1}, so `e_i = −β_i α_i S_{i−1} k_i = −β_i β_m α_i (k_mᵀ A_{m+1}⋯A_{i−1} k_i) w`. Hence
`T_im = −β_i β_m α_i k_mᵀ A_{m+1}⋯A_{i−1} k_i` and `T_mm = β_m`. Write `A_s = α_s(I − β̃_s k̂_s k̂_sᵀ)` with k̂ = k/‖k‖ and
β̃ = β‖k‖². Then `‖A_s‖₂ = α_s max(1, |1−β̃_s|)`, which gives the bound in the table. If β̃ ≤ 2 everywhere, then
`|T_im| ≤ β_i β_m ‖k_i‖‖k_m‖ Γ_im`, i.e. ≤ 4Γ_im for unit keys. Identical unit keys give
`T_im = −β_iβ_mΓ_im Π_{s=m+1}^{i−1}(1−β_s)`, so the bound is attained at β = 2 (|T_im| = 4), and the row sums are
`β + β²/(2−β)` for β ∈ [1, 2), or 4(C−1)+2 at β = 2. The same follows for `(I+L)^{-1} = T diag(β)^{-1}`, whose entries
are ≤ β_i‖k_i‖‖k_m‖Γ_im, by continuity also at β_m = 0. (`t_growth.py`: ratio ≤ 1.000 on 12 families × 6 shapes, including
unnormalised keys up to β̃ = 16, where max|T| = 3.2e5 at C = 64.)

### 1.3 Theorem G2 (energy identities) — PROVED

`‖(I − β k kᵀ)z‖² = ‖z‖² − β(2 − β‖k‖²)(kᵀz)²`. Set z_{i−1} = k_i and z_{m−1} = (I − β_m k_m k_mᵀ) z_m. The sum
telescopes: `Σ_{m<i} β_m(2−β̃_m)(k_mᵀz_m)² = ‖k_i‖² − ‖z_0‖² ≤ ‖k_i‖²`. Substituting `T_im = −β_iβ_mΓ_im k_mᵀz_m` gives the row
identity. The column identity follows from the same argument run forward from k_m. Consequences for unit keys and
β ≤ β_max < 2: `‖T_{i,:}‖₂² ≤ 2β_i²/(2−β_max)` and `‖T_{i,:}‖₁ ≤ β_i(1 + √((i−1)β_max/(2−β_max)))`. At β_max = 1 this
is ‖T_i‖₂ ≤ √2. Measured maxima: 0.999 (row and column).

### 1.4 Theorem G3 (binary32 forward substitution) — PROVED to first order, VERIFIED

X̂ is computed by row-oriented forward substitution in binary32, in any summation order, from
`L̂ = fl(β∘fl(Γ̂∘fl(KKᵀ)))` with K (1,8,7)-representable. Higham Thm 8.5 gives `(I + L̂ + F)x̂ = e_j` with
`|F| ≤ γ_{C−1}|L̂|` (unit diagonal, so no division). The products in KKᵀ are exact (THM-A1 L2), so its error is
accumulation only: γ_d|K||K|ᵀ. This is **not** relative to |KKᵀ|. For iid keys at d = 256 a bound written with |L|
alone fails by 3.4×, so the γ_d|K||K|ᵀ term is needed. Γ̂ has relative error (2|D_ij| + c_e)u32 with double-single
prefix sums (THM-A1 T4b). Two products contribute 2u32. Then `δX = −X δL X`. The bound holds with maximum ratio 0.12
over 72 configs (entries above 2⁻¹⁰⁰; below that, binary32 underflow gives O(1) componentwise error on negligible
entries). Normwise, `‖T̂−T‖/‖T‖` is 2e−9 to 2.7e−7 when β‖k‖² ≤ 2, except near-parallel keys with β → 2 (0.7–3.6e−6), and ≤ 7.7e−7 for expansive unnormalised keys.

Blocked inverse (fla-style 16×16 diagonal blocks inverted by substitution, then
`X_ib = −X_ii Σ_k L_ik X_kb` on the matrix engine), normwise T error at C = 64:

| merge GEMMs | iid | β∈[0,2] | near-par. keys | near-par. + β→2 | α=1, β→2 |
|---|---|---|---|---|---|
| fp32 / substitution | 1.6e−8 | 3.4e−8 | 1.9e−7 | 2.2e−6 | 1.2e−7 |
| Ozaki-2 (x2) | 3.2e−7 | 6.7e−7 | 3.7e−6 | 7.0e−5 | 3.6e−6 |
| tf32 operands | 2.5e−5 | 5.7e−5 | 2.6e−4 | 3.7e−3 | 2.7e−4 |
| bf16 operands | 2.2e−4 | 4.5e−4 | 2.2e−3 | 3.0e−2 | 2.2e−3 |

End to end (`blk_check.py`), with x3 everywhere else and Ozaki-2 merges, adversarial inputs give 1.5e−4. fp32 or x3
merges give 3.0e−6. **Rule: merges in binary32 SIMT or x3, never tf32 or bf16. Ozaki-2 is acceptable only in chunks
that the E4 guard does not escalate.**

### 1.5 Theorem G4 (across chunks) — PROVED

Exact: `S_{c+1} = S_c 𝒫_c + R_c` with `𝒫_c = A_1⋯A_C` and `‖𝒫_c‖₂ ≤ Π α ≤ 1` whenever β̃ ≤ 2. Computed:
`Ŝ_{c+1} = Ŝ_c𝒫_c + R_c + Δ_c`, where Δ_c is the local error (including the error of applying 𝒫 to Ŝ_c). Then
`Ŝ_n − S_n = Σ_c Δ_c 𝒫_{c+1}⋯𝒫_{n−1}`, which gives the bound in the table. O inherits the state error through the
`diag(γ)QS0ᵀ` term plus its own local error. Measured at N = 32768, α = 1 (§1.9): error constant in N when the β
spread makes the dynamics forget; saturating for β → 2; growing as √N for β = 2 exactly. In the last case the state
norm also grows as √N, and the per-step binary32 recurrence shows the same growth (0.7e−6 → 4.0e−6).

### 1.6 Where the 2-slice error is amplified (G5) — MEASURED

`canc.py`, C = 64, d = 128, medians over chunks. ρ(A,B) = ‖|A||B|‖/‖AB‖ is the factor by which a relative operand
perturbation is amplified in the product.

| case | max rowsum \|T\| | ρ(T,K̃) | ρ(W,S0ᵀ) | ρ(P,E) | ρ(cE,K) |
|---|---|---|---|---|---|
| iid, β∈[0,1] | 1.6 | 1.3 | 7.4 | 3.0 | 3.5 |
| β ∈ [1.95,2] | 8.5 | 2.3 | 7.2 | 3.7 | 4.4 |
| near-parallel keys, β ≤ 1 | 1.9 | 5.1 | 1.0 | **10.1** | **13.1** |
| near-parallel, β → 2 | **58** | **24.8** | 1.0 | **23.9** | **29.7** |
| α = 1, β → 2 | 21 | 4.9 | 7.2 | 5.1 | 6.6 |

Mechanism. With coherent keys, `Σ_j e_j k_jᵀ` (the state increment) is a sum of large rank-one terms that nearly
cancel. Along a repeated key, Σ e_j telescopes to s_C − s_0 while Σ|e_j| is the total variation of s. Any
representation of E with relative precision ε then gives state error `ε Σ_j |e_j|‖k_j‖`. This is intrinsic to the WY
form, not to T growth: it appears with β ≤ 1, where T is bounded by G2. The binary32 chunk form already shows it
(near-parallel keys with β → 2: 2.4e−6 vs 3.3e−7 for the per-step recurrence).

### 1.7 End-to-end measurements (`e2e.py`, `e2e_main.jsonl`; N = 512, 2 trials, C ∈ {16,64}, d ∈ {64,128,256})

Forward is max(O, S_N); cot is the worst cotangent; ranges are over the 6 shapes. The guard columns come from
`guard_run.py`, C ∈ {16,64}, d ∈ {64,128}.

| case | step32 | fp32 chunk | x1 fwd | x1 cot | x2 fwd | x2 cot | guard fwd | guard cot | escalated |
|---|---|---|---|---|---|---|---|---|---|
| iid (β∈[0,1], α∈[.9,1]) | 2.4e−7 | 2.3e−7 | 3.0e−3 | 3.3e−3 | 5.2e−6 | 5.3e−6 | 5.2e−6 | 5.3e−6 | 0 |
| β ∈ U(0,2) | 2.2e−7 | 2.3e−7 | 3.1e−3 | 3.6e−3 | 5.5e−6 | 5.9e−6 | 5.5e−6 | 5.9e−6 | 0 |
| β ∈ [1.95,2] | 2.3e−7 | 2.4e−7 | 3.4e−3 | 4.5e−3 | 6.0e−6 | 7.9e−6 | 1.5e−7 | 5.4e−7 | 1 |
| near-parallel keys | 2.0e−7 | 4.6e−7 | 8.7e−3 | 3.2e−2 | **1.5e−5** | 4.8e−5 | 3.3e−7 | 3.9e−6 | 1 |
| near-par. + β→2 | 3.8e−7 | 7.3e−6 | 3.3e−2 | 8.8e−2 | **6.7e−5** | **3.2e−4** | 4.0e−6 | 7.4e−6 | 1 |
| α = 1, β → 2 | 5.1e−7 | 1.1e−6 | 1.4e−2 | 2.7e−2 | **2.3e−5** | 3.1e−5 | 7.0e−7 | 8.5e−7 | 1 |
| strong (−60 jumps, α∈[.05,1]) | 1.3e−7 | 1.2e−7 | 2.8e−3 | 2.9e−3 | 4.9e−6 | 5.0e−6 | 4.9e−6 | 5.0e−6 | 0 |
| stagnation (−70, then −3e−6) | 1.5e−6 | 2.8e−7 | 3.2e−3 | 3.5e−3 | 5.8e−6 | 5.7e−6 | 5.8e−6 | 5.7e−6 | 0 |
| predictive v = Mk (E → 0) | 4.1e−7 | 3.2e−7 | 2.7e−3 | 5.6e−3 | 4.3e−6 | 9.6e−6 | 4.3e−6 | 9.6e−6 | 0 |
| unnormalised ‖k‖∈[.5,1.5], β∈[0,2] | 2.3e−7 | 2.3e−7 | 3.2e−3 | 3.9e−3 | 5.5e−6 | 6.3e−6 | 5.5e−6 | 6.0e−6 | 0.02 |
| same, β clamped to 2/‖k̂‖² | 2.2e−7 | 2.3e−7 | 3.2e−3 | 3.7e−3 | 5.5e−6 | 6.0e−6 | 5.5e−6 | 6.0e−6 | 0 |

Ordering S (direct substitution for E) is the most accurate x2 variant, but it does not fix the adversarial cases
(near-parallel + β→2: 2.6e−5). Ordering B is 0–40 % worse than A, except on predictive data (3.3e−6 vs 4.2e−6). The
Ozaki-2 low-low term (x2f, 4 GEMMs) gains ≤ 20 %.

### 1.8 Operand list, guard, and when 1-slice suffices — RECOMMENDATION

* **Single GEMM:** KKᵀ and QKᵀ (both operands are inputs, so products are exact). Nothing else.
* **2-slice (x2, default) for every other operand.** GR/RG products: slice the generic side, and fold diagonal decays
  into it (`T diag(γ)`, `diag(c)E`, `diag(γ)Ō`). GG products: Ozaki-2 for W·S0ᵀ and P·E in the forward; Ē·S0, Ēᵀ·W,
  cE·S̄, Tᵀ·Ē, Tᵀ·W̄, and Xᵀ X̄ Xᵀ in the backward. Ablation (`e2e_abl.jsonl`): putting any **single** one of the 6
  forward / 17 backward products back to 1-slice gives forward 1.1e−4–2.2e−3 and cot 1.0e−4–2.3e−3 on iid data. 1-slice
  is not enough for any operand.
* **Per-chunk guard: escalate the chunk to x3 if any of**
  - `kbar = mean_{i>j}|(KKᵀ)_ij| > 0.5` (key coherence, from the KKᵀ tile already in SRAM),
  - `max_i Σ_m |T_im| > 16` (β → 2 growth, from T already in SRAM),
  - `p = mean_t α_t|1 − β_t (KKᵀ)_tt| > 0.9` (reflection persistence).

  Escalated chunks also need fp32 or x3 merges (§1.4). The decision is a warp-uniform, in-program predicate with no
  host synchronisation, and the backward recomputes it identically. Coherence sweep (`coh.py`, C = 64, d = 128): x2
  stays within target up to kbar ≈ 0.6 (forward 7.0e−6 at β ≤ 1, 8.7e−6 at β → 2). At kbar = 0.9 it gives 1.1e−5 /
  1.7e−5 forward, and at kbar = 1 it gives 1.9e−5 / 7.4e−5 forward and 9.0e−5 / 6.6e−4 cot. x3 stays ≤ 3.9e−6 forward
  and ≤ 1.4e−5 cot at every coherence.
* **1-slice (x1, fla-like: T and states cast to bf16).** At the bf16 level (forward 2.7–3.4e−3, cot 2.9–5.6e−3,
  against 2⁻⁸ ≈ 3.9e−3) on every family where x2 passes. On coherent keys or near-reflections without decay it
  degrades by 2–25× (table E3). 1-slice is never within the 1e−5 / 5e−5 targets.
* **MAC cost** per chunk and head (C = 64; the backward includes its recompute of U, W, W·S0ᵀ, Q·S0ᵀ; SIMT
  substitution ≈ C³/6 is negligible). Formulas: forward `x1 5C²d+3Cd²`, `x2 9C²d+7Cd²`, `x3 14C²d+12Cd²`; backward
  `x1 13C²d+8Cd²+2C³`, `x2 26C²d+20Cd²+6C³`, `x3 41C²d+36Cd²+12C³`.

| d | x1 fwd+bwd | x2 fwd+bwd | x3 fwd+bwd | x2/x1 | x3/x2 |
|---|---|---|---|---|---|
| 128 | 21.5 M | 48.2 M | 82.3 M | 2.24 | 1.71 |
| 256 | 65.5 M | 151.6 M | 262 M | 2.31 | 1.73 |

### 1.9 Long sequences (`gdn_long.py`; α = 1, C = 64; state error at N = 1024 / 4096 / 16384 / 32768)

| case (d) | step32 | fp32 chunk | x1 | x2 | x3 / guard |
|---|---|---|---|---|---|
| β∈U(0,2) (64) | 2.8e−7 flat | 4.0e−7 flat | 6.0e−3 flat | 9.4e−6 → 9.7e−6 (O 1.03e−5) | 2.3e−7 / x2 (guard does not trip) |
| β∈U(0,2) (128, to 16384) | 3.8e−7 | 4.2e−7 | 5.5e−3 | 8.9e−6 (O 9.5e−6) | — |
| β∈[1.95,2] (64) | 6.8e−7 → 1.2e−6 | 1.4e−6 → 2.5e−6 | 1.9e−2 → 3.3e−2 | 3.1e−5 → **5.6e−5** | 9.3e−7 → 1.7e−6 |
| β∈[1.95,2] (128) | 6.7e−7 → 1.6e−6 | 1.1e−6 → 2.6e−6 | 1.3e−2 → 2.9e−2 | 2.1e−5 → **5.1e−5** | — |
| β = 2 exact (64), ‖S‖ ∝ √N | 7.2e−7 → 4.0e−6 | 1.5e−6 → 8.6e−6 | 1.9e−2 → 1.1e−1 | 3.2e−5 → 1.9e−4 | — |
| β = 2, 8 repeated key directions (64) | 1.0e−6 → 5.8e−6 | 5.3e−6 → **7.8e−5** | 8.7e−2 → 4.6e−1 | 1.4e−4 → 7.2e−4 | 4.9e−6 → **7.7e−5** |

For the last regime no chunked precision reaches 1e−5 at N ≳ 4096. That regime (exact reflections, repeated keys,
no decay) needs the per-step recurrence or smaller chunks; smaller chunks are not measured. With β = 2, bf16-rounded
unit keys give β‖k̂‖² up to 2.006. Folding `β' = fl(2/fl(‖k̂‖²))` (`b2fix`) makes every factor a binary32 reflection.
It made no measurable difference with varying keys, because both the oracle and the implementation see the same
k̂. It is still the right model-level clamp for β ∈ [0, 2]: β ≤ 2/‖k̂‖² computed from the representable key.

## 2. A4(a) — complex-diagonal recurrence via rotation

**Exactness (PROVED, one line).** With `h̃_t = e^{−iΦ_t}h_t`, one has `h̃_t = e^{−αΔ_t}h̃_{t−1} + (e^{−iΦ_t}b_t)Δ_t x_t`
and `y_t = Re((e^{−iΦ_t}c_t)^* h̃_t)`. This is the real-decay A8 scan with rotated B̃, C̃ (2×2 per pair). Local frame:
for a chunk starting at s, use φ_t = Φ_t − Φ_{s−1}. Then `h_e = R(φ_e)[L_{e,s−1}h_{s−1} + Σ_j L_ej B̃^{loc}_j Δ_j x_j]`,
and the carried state stays in the true frame. Verified: the chunk scan equals the oracle to binary32 rounding
(`rot_check.py`).

**Error model.** A pair (t, j) contributes with relative error ≈ |δφ_t − δφ_j|, with no damping beyond L_tj.

| scheme | angle error | measured worst y error (angle part; products in binary64) |
|---|---|---|
| G32: global binary32 running sum | representation u32\|Φ\| plus running-sum error ~u32·θ̄·t^{3/2} | 4.8e−2 (N = 32768, θ ≤ 3, αΔ = 1e−4), 1.4e−4 even at θ ≤ 0.01 |
| Gex: global Φ exact, then rounded to binary32 | u32·Φ_max (representation) | 1.0e−3 at Φ_max = 4.9e4; 3.5e−6 at 165 |
| Gds: global double-single, renormalised, first-order cos/sin correction | lo²/2 ≤ (u32Φ)²/8, plus θ rounding | 2.9e−6. Without renormalisation lo drifts to ≫ ulp(hi): 9.4e−3 (`rot_sweep_nonrenorm.log`) |
| L32: local binary32 | u32·C·θ̄ plus θ rounding | 1.0e−4 |
| Lds: local double-single, θ = fl(Δω) | θ rounding ~u32·θ̄·√(memory) | 2.8e−6 |
| **Lds2: local double-single, θ as exact hi+lo** | few u32, independent of Φ | **≤ 3.7e−7** over all 18 settings (≤ 4.2e−7 on the last 1024 positions; N ≤ 32768, θ ≤ 3, Φ_max ≤ 4.9e4) |
| step32: per-step complex64 recurrence | modulus/angle rounding per step, accumulated over the memory | 2.9e−5 (αΔ = 1e−4) |

**Recommendation (Lds2).** Per chunk, head and pair:
`th_hi = fl(Δ_t ω_t)`, `th_lo = fma(Δ_t, ω_t, −th_hi)` (exact); a renormalised double-single prefix sum
`(s,e) = two_sum(hi, th_hi); e += lo + th_lo; (hi,lo) = fast_two_sum(s,e)`, restarted at each chunk;
`cos φ = cos(hi) − lo·sin(hi)`, `sin φ = sin(hi) + lo·cos(hi)`; rotate b, c by R(−φ_t); at the chunk boundary rotate
the carried state by R(φ_C) computed the same way. Local angles satisfy |φ| ≤ C·θ_max, so argument reduction is never
stressed, and the hardware fast `sin`/`cos` stays inside its accurate range when θ_max·C ≲ π (not emulated).
**Precision cost:** B̃ and C̃ are generic, so G̃ = C̃B̃ᵀ and the carry C̃·H_s need Ozaki-2 (3 GEMMs; A8 had 1 and 2).
Lds2 with x2 GEMMs gives 5.0e−6, with x1 2.9e−3, with x3 2.9–3.6e−7 (N = 8192, αΔ = 1e−4, θ ≤ 0.01–3); global binary32 angles with x2 GEMMs give up to 7.8e−3. If the angle is shared by
all pairs of a head, a cheaper route exists (CONJECTURED, not measured):
`G̃ = cos(φ_t−φ_j)·Re(CᴴB) − sin(φ_t−φ_j)·Im(CᴴB)`, where the two Gram GEMMs have representable operands (exact
products) and the rotation is applied elementwise in binary32. **dθ remark (CONJECTURED, not measured):** with h0 = 0,
y depends only on differences Φ_t − Φ_j, so Σ_t Φ̄_t = 0 and `θ̄_r = Σ_{t≥r}Φ̄_t` has the same componentwise
cancellation as the decay cotangent (A1 T2). Use a per-chunk double-single reverse running sum plus the
boundary-rotation term.

## 3. I4 — D_V-split programs: bitwise lse/P

**Proposition I1 (PROVED).** Programs P0 and P1 share a 64-row block (16 positions × 4 GQA heads) and differ only in
the D_V half of V/O. Suppose they evaluate S, m, l, P and lse by the same sequence of IEEE binary32 operations on the
same operands:
- same key tiles (BN, alignment to absolute positions, visit order, masking);
- same D_QK slicing and slice order;
- same MMA instruction and per-element accumulation order;
- same scale application and FMA-contraction decisions;
- same `m_new = max`, `a = exp(m − m_new)`, `P = exp(S − m_new)`, and `l = l·a + rowsum(P)` with the same row-sum
  tree and exp/log implementation;
- same `lse = m + log l`.

Then all these values are bitwise identical, because no V/O data enters them and each binary32 operation is
deterministic. The O columns of both halves use the identical P and l. **Sufficient implementation contract:** one
compiled kernel with the D_V half as a grid coordinate used only in V/O pointer arithmetic: not a constexpr
specialisation, not autotuned per half, no split-K over D_QK, no atomics. Fully masked tiles are bitwise neutral if
`exp(0) = 1` and `P = 0` exactly (true for exp and ex2). **VERIFIED:** impl/i1 with V split into halves and BM doubled
(64 rows): lse_a ≡ lse_b ≡ lse_unsplit and O_a, O_b ≡ the halves of O_unsplit, bitwise (`lse_cons.py`). In emulation
BM itself is neutral because the per-row operations are independent of it.

**What breaks it.**
- Different BM per program. On hardware this can switch the MMA instruction (e.g. wgmma M = 64 vs mma.sync M = 16)
  and the warp layout, and so the row-sum tree.
- Different BN or tile alignment: a different rescale sequence.
- Per-half autotune (num_warps or stages) or constexpr specialisation: separate binaries, possibly different
  contraction.
- A different D_QK slice order or a split.
- exp vs exp2 with a folded, fused scale.
- Fast-math reassociation.

**Proposition I2 (bound; PROVED to first order).** Exact bf16 products, two summation orders:
`|Ŝ⁰_j − Ŝ¹_j| ≤ 2γ_{D_QK}·scale·|q|ᵀ|k_j|`. Then
`|lse⁰ − lse¹| ≤ max_j|δS_j| + 2(c_e + 2n_t + ⌈log₂BN⌉)u32 + O(ulp(lse))`, with n_t key tiles. **MEASURED**
(`lse_cons.py`, N = 1024; `lse_long.py`, N = 8192; programs differing in BN 32/128, full-512 vs slice order,
reversed slices, sequential or tree row sums, exp2 + FMA):

| variant | N = 1024: lse ulp / l rel / O bf16 flips | N = 8192 |
|---|---|---|
| identical | 0 / 0 / 0 | 0 / 0 / 0 |
| BN 32 or 128 | 2 / 3.1e−7 / 1.1e−5 | 1 / 9.6e−7 / 3.1e−5 |
| QK one 512-accumulation | 6 / 1.0e−6 / 4.2e−5 | 1 / 1.1e−6 / 9.2e−5 |
| row-sum sequential / tree | 2 / 3.9e−7 / ≤ 7.6e−6 | 1 / 2.8e−7 / 0 |
| exp2 + FMA | 4 / 4.1e−7 / 2.3e−5 | 1 / 5.0e−7 / 3.1e−5 |

All discrepancies are ≤ 9.5e−7 absolute in lse. The two O halves are normalised with l's that differ by ≤ 1.1e−6
relative, so ≤ 9e−5 of bf16 outputs move by 1 ulp. The bf16 engine's own error is 1.2e−3 (O) and 6.7e−7 (lse).
Numerically negligible; bitwise equality matters for determinism tests and for the backward invariant
`Σ_j P_tj + p_sink = 1` under D_t = dO·O. If bitwise cannot be guaranteed, let P0 alone write lse. **Backward note:**
dS = P∘(dP − D) needs dP = dO Vᵀ over the **full** D_V, so a D_V-split backward must either reduce partial dP
across the two programs (not bitwise equal to I1; error γ-level) or read all of V in the dK/dQ program.

## 4. Files (all under `scratch/coord1/prec-w5/`)

`eng.py` (engine), `gdn.py` (oracle, chunk forward/adjoint, guard), `check_gdn.py` (complex-step), `cases.py` (input
families), `t_growth.py` + `t_growth.json` (G1–G3, blocked merges), `e2e.py` + `e2e_main.jsonl`/`e2e_abl.jsonl`
(+ `summ_e2e.py`), `e2e_x3.py` + `e2e_x3.jsonl` (promotion ablation), `canc.py`, `coh.py` + `coh.jsonl`,
`guard_run.py` + `guard.jsonl`/`guard.log`, `gdn_long.py` + `long_d64*.json`, `long_d128.json`, `blk_check.py`,
`rot.py`, `rot_check.py`, `rot_sweep.py` + `rot_sweep.jsonl`/`.log` (`rot_sweep_nonrenorm.*` = earlier run with
un-renormalised double-single), `lse_cons.py`, `lse_long.py`, `lse_cons.json`, `lse_long.json`. Seeds are fixed in
each script (cases 7/11, coherence 3, long 5, rotation 1, lse 0).
