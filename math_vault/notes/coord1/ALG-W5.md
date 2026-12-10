# ALG-W5 — A4: chunked WY gated delta rule (GDN / KDA), forward and exact adjoint; complex-diagonal rotation reduction

Agent `alg-w5`, coord1, wave 5. Everything lives under `scratch/coord1/alg-w5/`. Nothing in `impl/` or `verify/` was touched.

| claim | label |
|---|---|
| Thm 1: chunked WY / UT forward, for GDN (scalar decay) and KDA (diagonal decay), in both conventions (§0) | **PROVED** (§1) and checked in SymPy: fully symbolic at C=3, dk=2, dv=1; exact-rational with symbolic gates at C=4, dk=3, dv=2 (`sympy_gdr.py`, output in `sympy_gdr.out`: ALL OK) |
| Thm 2: exact chunk adjoint, all six inputs q, k, v, g, β, S0 | **PROVED** (§2), with the same SymPy check (each derivative of the per-step loss equals the closed form) |
| `gdr_chunk.py` (167 lines): forward and backward match the per-step binary64 oracle | **VERIFIED**: forward and final state ≤ 1.3e−15; all six cotangents against a per-entry complex-step of the oracle ≤ 2.1e−15. Cases: T ∈ {37, 53, 70, 100} (ragged), chunk ∈ {16, 24, 64}, S0 given or zero, GDN and KDA, both variants. 80-digit mpmath oracle: forward ≤ 3.4e−16, directional derivative ≤ 3.8e−15 (`mp80_gdr.py`, seed 7). pytest: `test_alg_w5_gdr.py`, 31 tests, 3.0 s |
| `bf16` engine ((1,8,7) GEMM operands, binary32 accumulation), relative L2 error against fp64 | **MEASURED**: 2.0e−3 to 4.2e−3 for o, S_T and every cotangent. No growth from T=512 to T=8192. β ~ U[0,2], keys either L2-normalized or N(0, 1/dk) (`bf16_check.py`, `bf16_long.py`, seed 0) |
| Thm 3: the complex-diagonal scan equals the real A8 scan with B and C rotated by −Φ_t, together with its adjoint | **PROVED** (§5) and checked in SymPy: the general induction step, the full T=3 model, and the adjoint chain for ω, Δ, B, C, h0 (`sympy_rot.py`, output in `sympy_rot.out`) |
| `rot_a8.py` (adds the rotation on top of `impl/a8`) against a per-step complex/real-pair oracle | **VERIFIED**: y and h_T ≤ 4.7e−15; all nine cotangents (x, dt, A_log, ω, B, C, h0, D, dt_bias) against complex-step ≤ 5.2e−15, with groups G < H and ragged chunks. 80-digit mpmath: 1.2e−15 and directional derivative 5.6e−15 (`rot_errors.py`, `mp80_rot.py`). pytest: `test_alg_w5_rot.py`, 3 tests |
| Computing the angle in binary32 (§5.3) | **MEASURED** (`angle_prec.py`, seeds 0–2, T=32768): naive cumsum 8e−3 to 6e−2 rad; scheme (d) 1e−6 to 7e−6 rad. Recommended scheme (f), global Φ mod 2π with PREC-W5's exact-θ and first-order cos/sin: |cos/sin error| ≤ 2.1e−7 (`angle_prec2.py`, seeds 0–1) |

## 0. Convention: the brief's formula is not the published GDN

The brief writes S_t = S_{t−1}(D_t − β_t k_t k_tᵀ) + β_t v_t k_tᵀ. Published GDN (Yang et al. 2024) and KDA (Kimi Linear), and fla's
`chunk_gated_delta_rule` / `chunk_kda`, all use **S_t = S_{t−1} D_t (I − β_t k_t k_tᵀ) + β_t v_t k_tᵀ**: decay first, then the delta step.
fla's recurrent kernel does `h *= exp(g); v -= h·k; v *= β; h += k vᵀ`. The two differ unless α = 1. The brief's WY formula
T = (I + strictly_lower(diag(β) Γ∘KKᵀ))⁻¹ diag(β) with Γ_ij = e^{G_i − G_j} is the published one. The module therefore
defaults to `variant='fla'`. The brief's literal recurrence is `variant='additive'`. The only algebraic difference is that the
left key's decay uses G_{i−1} instead of G_i (Gl below). Both are proved and tested.

## 1. Theorem 1 (chunk forward)

Notation for one chunk with rows i = 1..C and carry-in state S (dv×dk):
- G = the in-chunk cumulative sum of g, with shape (C,1) for GDN and (C,dk) for KDA.
- Gl = G ('fla') or G − g ('additive').
- Q̃ = Q∘e^{G}, K̃ = K∘e^{Gl}, K̂ = K∘e^{G_C − G}.

The two decayed Gram matrices are

    P_ij = Σ_d k_id k_jd e^{Gl_id − G_jd}   (i > j, else 0),        R_ij = Σ_d q_id k_jd e^{G_id − G_jd}   (i ≥ j, else 0)
    Minv = (I + diag(β) P)⁻¹ (unit lower),   U = Minv (β∘V),   W = Minv (β∘K̃)                     [K1, chunk-parallel]
    Δ = U − W Sᵀ,   S_out = S∘e^{G_C} (column scaling) + Δᵀ K̂                                     [K2, sequential]
    O = Q̃ Sᵀ + R Δ                                                                             [K3, chunk-parallel]

*Proof.* Define pseudo-values δ_t = β_t(v_t − S_{t−1}D_t k_t), or β_t(v_t − S_{t−1}k_t) for 'additive'. Then S_t = S_{t−1}D_t + δ_t k_tᵀ.
Unrolling inside the chunk gives S_t = S Γ_t + Σ_{j≤t} δ_j k_jᵀ Γ_t Γ_j⁻¹ with Γ_t = diag(e^{G_t}). Substituting into δ_t:

    δ_t + β_t Σ_{j<t} P_tj δ_j = β_t (v_t − S K̃_tᵀ),   i.e.   (I + diag(β)P) Δ = β∘(V − K̃ Sᵀ),

so Δ = U − W Sᵀ. The same unrolling gives o_t = S_t q_t = (Q̃Sᵀ + RΔ)_t and S_C = SΓ_C + ΔᵀK̂. ∎

For g ≤ 0 every exponent above is ≤ 0. For KDA the code uses row blocks of BS=16. All columns j < i0 of a block are one
GEMM through the reference r = G_{i0−1}:
- (K_I∘e^{Gl_I − r})(K_j∘e^{r − G_j})ᵀ, where both exponents are ≤ 0 because Gl_i ≤ G_{i0−1} ≤ G_j.
- The BS×BS diagonal block is elementwise.

The factorization is exact. In a hardware port, loop over the BS rows of the diagonal block (a BS×dk working set). The
numpy code's BS×BS×dk tensor is only a vectorization convenience.

## 2. Theorem 2 (exact chunk adjoint)

Given Ō (C×dv) and S̄_out (the cotangent of the state leaving the chunk):

    costate pass (reverse over chunks):  Δ̄ = K̂ S̄_outᵀ + Rᵀ Ō,    S̄_in = S̄_out∘e^{G_C} + Ōᵀ Q̃ − Δ̄ᵀ W
    local pass (chunk-parallel, needs S_in = Hb[q], S̄_out = Lin[q]):
      R̄ = tril(Ō Δᵀ),  Q̃̄ = Ō S,  K̂̄ = Δ S̄_out,  Y = Minvᵀ Δ̄,  V̄ = β∘Y,  K̃̄ = −(β∘Y) S,
      Ā = −strict_lower(Y Δᵀ),  β̄ = rowsum(Y∘(V − K̃Sᵀ)) + rowsum(Ā∘P),  P̄ = diag(β) Ā,
      pair adjoints, for X = pair(L, GL, Rm, GR):  L̄_id = Σ_j X̄_ij Rm_jd E_ijd,  R̄m_jd = Σ_i X̄_ij L_id E_ijd   (E = masked e^{GL_i − GR_j})
      Q̄ = Q̃̄∘e^{G} + L̄^{(R)},   K̄ = K̂̄∘e^{G_C−G} + K̃̄∘e^{Gl} + L̄^{(P)} + R̄m^{(P)} + R̄m^{(R)}
      Ḡl = K̃∘K̃̄ + K∘L̄^{(P)},   Ḡ = Q̃∘Q̃̄ + Q∘L̄^{(R)} − K∘(R̄m^{(P)} + R̄m^{(R)}) − K̂∘K̂̄ + Ḡl,
      Ḡ_C += Σ_j K̂_j∘K̂̄_j + e^{G_C}∘Σ_v (S̄_out∘S)_v·,      ḡ = reverse-cumsum_in-chunk(Ḡ) − [additive] Ḡl.
    For GDN, sum each Ḡ term over d.   h̄0 = S̄_in of chunk 0.

*Proof.* This is the reverse-mode chain rule of Thm 1, using three lemmas.
- **L1 (inverse).** Δ = M⁻¹b with M = I + diag(β)P and b = β∘(V − K̃Sᵀ). Since d(M⁻¹) = −M⁻¹ dM M⁻¹, we get M̄ = −M⁻ᵀΔ̄Δᵀ = −YΔᵀ and b̄ = Y. Only
  the strictly lower part of M varies, which gives Ā. No division by β appears, which is why Minv is kept rather than T = Minv diag(β).
- **L2 (decay identity).** X depends on (L, GL) only through L∘e^{GL}, so ∂X/∂GL = L∘∂X/∂L, i.e. ḠL = L∘L̄. Likewise
  ḠR = −Rm∘R̄m. This holds for any evaluation order, including the reference-point blocks, so the blocked forward needs no
  separate G-derivation.
- **L3 (costate).** S̄_in is linear in (Ō, S̄_out) and independent of S. The costate pass therefore needs only K1 outputs
  (K̂, R, Q̃, W) and runs before the local pass, as in A8's K4/K5.

Every cotangent is checked exactly in `sympy_gdr.py` and numerically in the pytest. ∎

## 3. Kernels, SRAM, MACs (C = 64)

The only tensor kept between forward and backward is Hb: the boundary states, ⌈T/C⌉·H·dv·dk floats.

| kernel | resident set (dk = dv = 128; bf16 = 2 B, binary32 = 4 B) | KiB |
|---|---|---|
| K1 (q, h) | Q, K, V bf16 (48); P, R, Minv binary32 (48); U, W binary32 in BV = 64 column tiles (32); g, β vectors (GDN 1, KDA G binary32 32) | 129 / 161 |
| K2 (h, BV) sequential | state tile dk×BV binary32 (32), W, K̂ bf16 (32), U, Δ tiles (24) | 88 |
| K3 (q, h, BV) | Q̃ (16), state tile bf16 (16), R (16), Δ tile (16), O acc (16) | 80 |

This is **ACCOUNTING**, not asserted by code. For dk = dv = 256, stream K in BK = 64 tiles for P and R. A 64×dk binary32 KDA G
tile then does not fit alongside everything else, so recompute e^{G} per BK tile. This is the coordinator's port decision.

MACs per token and head (`gdr_costs.py`):
- forward: C(3dk + 2dv) + 3dk·dv + C²/6
- backward: C(7dk + 6dv) + 9dk·dv + C²/6

| dk = dv | chunked fwd | chunked bwd | per-step fwd | ratio fwd | ratio fwd+bwd |
|---|---|---|---|---|---|
| 128 | 90.8k | 254.6k | 65.5k | 1.39 | 1.76 |
| 256 | 279.2k | 803.5k | 262.1k | 1.07 | 1.38 |

With H = 32 and d = 128, the fwd+bwd MACs and retained memory are:

| T | MACs | boundary states (binary32) | per-step all states |
|---|---|---|---|
| 1024 | 1.13e10 | 32 MiB | 2 GiB |
| 32768 | 3.62e11 | 1 GiB | 64 GiB |

MACs scale linearly in T. The chunked form trades 1.1–1.8× more MACs for matrix-engine work, like A8.

## 4. Precision of the `bf16` engine (measured; growth analysis is left to the precision analyst)

Relative L2 error against fp64 on representable inputs, dk = dv = 128, C = 64, α ∈ [0.9, 1], β ∈ [0, 2]:
- o: 3.2e−3 (GDN), 3.5e−3 (KDA)
- S_T: 3.0e−3
- cotangents: 1.9e−3 to 4.2e−3

These numbers are flat from T = 512 to T = 8192 and are the same for normalized and N(0, 1/dk) keys. This is the expected
single-pass (1,8,7) level, comparable to A8 `bf16x1` at 1.6e−3. The triangular solve runs in binary32 by forward
substitution, and Minv is rounded to (1,8,7) only as a GEMM operand (as fla does).

## 5. Theorem 3 (complex-diagonal → rotated real; A4a)

Model, per head h, state pair m, channel p:

    h_t = e^{Δ_t(−α+iω_t)} h_{t−1} + B_t Δ_t x_t,   y_t = Re(conj(C_t) h_t) + D x_t,   α = e^{A_log}.

In real pairs, h_t = γ_t R(θ_t) h_{t−1} + B_t Δ_t x_t with γ_t = e^{−αΔ_t} and θ_t = Δ_t ω_t. Let Φ_t = Σ_{s≤t} θ_s and define
h̃_t = R(−Φ_t) h_t. Then

    h̃_t = γ_t h̃_{t−1} + B̃_t Δ_t x_t,   y_t = C̃_tᵀ h̃_t + D x_t,   B̃_t = R(−Φ_t)B_t,  C̃_t = R(−Φ_t)C_t,  h̃_0 = h_0,  h_T = R(Φ_T) h̃_T.

*Proof.* R(−Φ_t)R(θ_t) = R(−Φ_{t−1}), and R is orthogonal, so C_tᵀh_t = (R(−Φ_t)C_t)ᵀ(R(−Φ_t)h_t). Induct on t. ∎
Resets commute with the rotation (zeroing a state is rotation-invariant). Φ can be shifted by any constant per segment and
reduced mod 2π at any point. So: **run `ssd_forward(x, dt, A_log, B̃, C̃, h0=h0)` with G = H**, because B̃ depends on the head
through Δ.

### 5.1 Adjoint (on top of `ssd_backward`)
1. Call `ssd_backward(ȳ, c, hfin_bar = R(−Φ_T) h̄_T)`. It returns B̄̃, C̄̃ (T,H,2M), x̄, h̄0, D̄, Ā_log, and a dt̄ that so far holds only the A8 part.
2. Compute Φ̄_t = X(B̄̃_t, B̃_t) + X(C̄̃_t, C̃_t), plus [t = T] Σ_p X(h̃_T, R(−Φ_T)h̄_T), where X(U, W)_m = U_m W_{m+M} − U_{m+M} W_m. This follows from d/dΦ R(−Φ)b = −J R(−Φ)b.
3. θ̄ = reverse cumsum over t of Φ̄.
4. ω̄ = Δ∘θ̄.
5. dt̄ += (Σ_m ω θ̄)·σ(u)·act and dt_bias̄ += Σ_t of the same term.
6. B̄ = Σ_{h∈g} R(Φ_t) B̄̃, and the same for C̄.

The reference implementation is `rot_a8.py` (fp64, global Φ, 63 lines). It is verified against the oracle to 5e−15 on
every input.

### 5.2 Engine caveats (measured: `rot_engine.py`, `rot_consistency.py`, `rot_cancel.py`)
- **B̃ and C̃ are not (1,8,7)-representable.** A8's `bf16x2` computes C·Bᵀ as a single GEMM, which assumes representable
  inputs. On raw rotated inputs it therefore gives y error 2.0e−3 instead of 1.8e−6. *Correction after PREC-W5:*
  rounding B̃ and C̃ once restores 1.8e−6 **only relative to the model redefined on rn(B̃), rn(C̃)**. That model is itself
  about 2e−3 away from the exact complex model. For fidelity to the exact model, use Ozaki-2 for G̃ = C̃B̃ᵀ and for the
  carry C̃·H, as PREC-W5 R2 prescribes (x2 total 5.0e−6 there).
- **Use the same B̃ and C̃ in the cross terms of step 2 as in A8's GEMMs** (binary32 when 2-slicing, rn(·) when rounding). With unrounded values in the cross terms and rounded
  values inside A8, ω̄ has error 3.8e−2 (dt̄ 1.6e−2). Consistent use gives 4.1e−3 under `bf16x2` and 8.5e−3 under `bf16x1`.
- **The reverse cumsum of Φ̄ cancels.** With h0 = 0 and h̄_T = 0, Σ_t Φ̄_t = 0 exactly (y is invariant under a global
  rotation): θ̄_0/‖Φ̄‖ is 7e−17. The measured cancellation factor κ = ‖revcumsum|Φ̄|‖/‖θ̄‖ is 170–270 at T = 1000. Observed
  amplification of the A8 cotangent error is only about 4× (`bf16x2`: Φ̄ 2.4e−6 → θ̄ 9.5e−6). A cancellation-free
  "rectangle" form exists, θ̄_{r,m} = Σ_{i≥r>j} L_ij (C̃_{i,m}ᵀ J B̃_{j,m}) Z̃_ij (the A8 ā trick per pair), but it costs one C×C
  rectangle sum per state pair. **Not recommended** unless an ω̄ target below about 1e−5 is set. Accumulate θ̄ with the
  double-single reverse cumsum. This measurement confirms the cancellation that PREC-W5 §2 lists as a CONJECTURED dθ remark.

### 5.3 Binary32 cumulative angle (T = 32768; max wrapped error, rad; `angle_prec.py`)

| scheme | Δ~U[1e−3, 0.1], ω~U[0, π] (Φ_T ≈ 2.6e3) | θ ≈ 0.5 (Φ_T ≈ 1.6e4) | θ ~ N(0, 0.09) |
|---|---|---|---|
| (a) naive binary32 cumsum | 8.2e−3 | 5.7e−2 | 2.2e−4 |
| (b) double-single cumsum, arg = fl(hi+lo) | 1.2e−4 | 9.8e−4 | 3.8e−6 |
| (c) chunk-local double-single + binary32 fmod carry | 7.9e−5 | 8.5e−4 | 5.1e−6 |
| **(d) chunk-local double-single + double-single Cody–Waite carry** | **9.6e−7** | **7.3e−6** | **8.5e−7** |
| (e) chunk-local double-single + fp64 scalar carry | 1.6e−6 | 7.5e−6 | 1.1e−6 |

Scheme (d) uses only binary32 operations. Per chunk, compute the local angle with A8's `_ds_cumsum` as (lh, ll). Carry
the reduced offset (ph, pl) across chunks:
1. (ph, pl) ← two_sum(ph, lh_end) with ll_end and pl folded in.
2. k = rint(ph/2π).
3. ph ← ph − k·P1, where P1 = 6.28125 = 201/32 (exact for |k| < 2^15, Sterbenz).
4. (ph, pl) ← two_sum(ph, (pl − k·P2) − k·P3), where P2 = fl32(2π − P1) and P3 = fl32(2π − P1 − P2).

Then Φ_t = ph + (lh_t + (pl + ll_t)), with |Φ_t| ≤ π + C·max|θ|. The error floor of (d) is u32·|Φ_t|, with no growth in T.

**Recommended: scheme (f)** (`angle_prec2.py`, seeds 0–1, T = 32768, C = 128). It combines the (d) carry with PREC-W5's
Lds2 ingredients:
- θ is kept as exact hi + lo: th_lo = fma(Δ, ω, −th_hi).
- The local double-single prefix sum is renormalised after every step.
- Φ is evaluated as the double-single sum (hi, lo) = (ph, pl) + (h_t, l_t), then cos Φ = cos(hi) − lo·sin(hi) and sin Φ = sin(hi) + lo·cos(hi).

Max |cos/sin| error is 8.0e−8, 2.1e−7 and 8.4e−8 on the three cases above. Scheme (d) on the same inputs gives 1.6e−6,
6.5e−6 and 2.2e−6. So (f) is at least as accurate as PREC-W5's local-frame Lds2 (≤ 3.7e−7, on other inputs).

Because only Φ mod 2π enters, (f) stays "A8 with rotated inputs": no carried-state rotation at chunk boundaries, A8's
K2/K5 are untouched, and the adjoint of §5.1 (verified to 5e−15) applies unchanged. If the local frame of PREC-W5 is used
instead (state rotated by R(Θ_q) at each boundary, Θ_q = the chunk's total angle), the adjoint gains a boundary term:
- Θ̄_q = Σ_p X(H_e^pre, R(−Θ_q) H̄_e), where H_e^pre is the state before that rotation and H̄_e the cotangent after it.
- Θ̄_q is added to θ̄_t for every t in chunk q, and the carried costate is rotated by R(−Θ_q).

That local-frame adjoint is DERIVED but NOT VERIFIED here, which is a further reason to prefer (f).

## 6. Reconciliation with PREC-W5 (what the port must add to `gdr_chunk.py`)
`gdr_chunk.py`'s `'bf16'` engine is the 1-slice (x1) baseline only; its 2e−3 to 4e−3 is consistent with PREC-W5's x1 numbers.
The port needs:
- PREC-W5's x2 operand list (KKᵀ and QKᵀ one GEMM; generic×generic products Ozaki-2).
- The E4 per-chunk x3 guard.
- A double-single prefix sum for g. Use exponent differences (hi_i − hi_j) + (lo_i − lo_j) in E, in the reference-point factors and in e^{G_C − G}.
- Inverse merges in binary32 SIMT or x3, never tf32 or bf16. Forward substitution, as in `_unit_lower_inv`, is fine per PREC-W5.

None of this changes the algebra of Thms 1–2. Each item only changes how a product or prefix sum is evaluated.

## Files (all under `/workspace/claude-work/scratch/coord1/alg-w5/`)
`gdr_chunk.py` (deliverable, 167 lines), `gdr_oracle.py`, `test_alg_w5_gdr.py`, `sympy_gdr.py`(.out), `mp80_gdr.py`(.out),
`bf16_check.py`(.out), `bf16_long.py`(.out), `gdr_costs.py`(.out); `rot_a8.py`, `test_alg_w5_rot.py`, `sympy_rot.py`(.out),
`mp80_rot.py`(.out), `rot_errors.py`(.out), `rot_engine.py`(.out), `rot_consistency.py`(.out), `rot_cancel.py`(.out),
`angle_prec.py`(.out), `angle_prec2.py`(.out).

Run with: `OMP_NUM_THREADS=1 python -m pytest -q scratch/coord1/alg-w5/` (34 tests, 2.9 s).
