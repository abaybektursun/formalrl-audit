# THM-A4 — Complex-diagonal and Householder-plus-diagonal chunk scans: forward, exact adjoint, (1,8,7) behaviour

Problem A4 (priority 0). Coordinator `math-swarm-1-semisep-divergences`.
Implementations:
* `impl/a4_gated_delta_chunk.py` (208 lines): (b) the gated delta rule in chunked WY / UT-transform form, forward plus exact
  adjoint, scalar (GDN) and diagonal (KDA) decay, with a tile plan and cost model. The reference was derived and verified by
  the symbolic subagent (`notes/coord1/ALG-W5.md`, `scratch/coord1/alg-w5/`) and re-verified here against an independent
  oracle.
* `impl/a4_complex_diag_scan.py`: (a) the complex-diagonal (damped-oscillatory) scan, run through impl/a8 by
  cumulative-angle rotation.

Verification: `verify/test_thm_a4_semisep_extensions.py` (30 tests, 2.8 s). The per-step binary64 oracles in the test are
written independently of both modules. Data: `benchmarks/a4_semisep_ext/thm_a4_cost.json`.

## 0. Status

| claim | status |
|---|---|
| (b) Chunked WY forward + final state = per-step recurrence, both orders (fla `S D (I − βkkᵀ) + βvkᵀ`, literal `S (D − βkkᵀ) + βvkᵀ`), GDN and KDA decay, chunk 16 / 64, ragged T, S0 given or zero | `< 1e−11` (measured ≤ 1e−15) |
| (b) Exact adjoint for q, k, v, g, β, S0 (cotangents of o and of the final state) | vs complex-step of the oracle `< 1e−10` (measured ≤ 1.3e−14) |
| (b) Edge cases: β = 0, β = 2 with unit keys (reflection), strong decay, unnormalized keys, no initial state, hard reset g = −∞ | `< 1e−11`; g clamped at −110 (was NaN on the whole head; hunt-w5) |
| (b) (1,8,7)/binary32 engine: o, state, all cotangents at the (1,8,7) level for β ≤ 2, d ∈ {64, 128}; near-parallel keys at β = 1.99 at the per-step (1,8,7) level (hunt-w5 final sweep: 1.0×; 1.78× before the entry rounding / folding); ḡ at the floor under any decay | measured 2.4e−3–3.9e−3 (asserted 8e−3). Near-parallel keys: 2.1e−2 (was 13–18 before Minv became a 2-slice operand; hunt-w5) |
| (b) Tile plan ≤ 192 KiB for d ∈ {64, 128, 192, 256, 512} | asserted (C = 64 up to d = 192, 32 above; D_V column tiles where needed) |
| (a) Complex-diagonal scan = per-step recurrence with explicit rotations, forward, final state and 9 cotangents (incl. θ, h0, final-state cotangent), with segment resets | `< 1e−11` / complex-step `< 1e−10` (measured ≤ 1.2e−14) |
| (a) θ = 0 is bit for bit the real A8 scan in every engine; T = 8192 with Φ ≈ 1.2e4 rad stays at `< 1e−12` | asserted (blocked mod-2π angle accumulation; a single cumsum gave 5e−11 at T = 32768, hunt-w5) |
| (a) (1,8,7) engines: y, x̄, dt̄, B̄, C̄ and θ̄ at the (1,8,7) level (θ̄ 1.4–3.1× the backward-error floor; hunt-w5 final); bf16x2 does not reach its 2-slice level for θ ≠ 0 (follow-up A15) | measured (§4) |

## 1. Operators

**(b) Gated delta rule** (state `S ∈ R^{d_v×d_k}` per head):
* fla order: `S_t = S_{t−1} D_t (I − β_t k_t k_tᵀ) + β_t v_t k_tᵀ`, `o_t = S_t q_t`, `D_t = diag(e^{g_t})`. This is the published
  GDN / KDA recurrence and has WY matrix `T = (I + strict_lower(diag(β) Γ∘KKᵀ))⁻¹ diag(β)`.
* The brief's literal text `S_{t−1}(D_t − β k kᵀ) + β v kᵀ` is a different recurrence (`variant='additive'`). Its only
  change is the left-key decay `G_{i−1}` instead of `G_i` (ALG-W5).

**(a) Complex diagonal:** pairs (2j, 2j+1) of the N state dims form one complex state each:
`H_t = γ_t R(θ_t) H_{t−1} + B_t (Δ_t x_t)ᵀ`, `y_t = H_tᵀ C_t + D x_t`, with γ_t A8's real decay and `R(θ)` block-diagonal
2 × 2 rotations (θ per group and pair). Equivalently `h_t = e^{a_t + iθ_t} h_{t−1} + b_t Δ_t x_t` with `a_t ≤ 0`.

## 2. Theorems and algorithms

**Theorem A4.1 (rotation reduction).** Let `Φ_t = Σ_{s≤t, same segment} θ_s`, `H̃_t = R(−Φ_t) H_t`,
`B̃ = R(−Φ)B`, `C̃ = R(−Φ)C`. Then `H̃_t = γ_t H̃_{t−1} + B̃_t(Δ_t x_t)ᵀ` and `y_t = H̃_tᵀ C̃_t + D x_t`.
*Proof.* The 2 × 2 rotations on a pair commute, so `R(−Φ_t)R(θ_t) = R(−Φ_{t−1})`. Since `R(Φ)ᵀ = R(−Φ)`,
`H_tᵀ C_t = H̃_tᵀ R(Φ_t)ᵀ C_t = H̃_tᵀ C̃_t`. At a reset `γ = 0`, so the frame restarts freely. ∎
The complex scan is therefore exactly impl/a8's real scan on (B̃, C̃).
*Adjoint.* impl/a8 gives `(B̃̄, C̃̄)`. Then `B̄ = R(Φ)B̃̄` and `C̄ = R(Φ)C̃̄`. With `J(u, w) = (w, −u)` per pair,
`d/dΦ R(−Φ)M = J R(−Φ)M`, so `Φ̄_t = ⟨B̃̄_t, J B̃_t⟩ + ⟨C̃̄_t, J C̃_t⟩` pairwise, plus the final-state term
`⟨h̄_T, ∂(R(Φ_T)H̃_T)/∂Φ_T⟩`. Finally `θ̄_t = Σ_{s≥t, same segment} Φ̄_s`, a reverse cumsum that restarts at every reset.
Frame invariance makes the per-segment angle restart and this cut value-neutral on finite data: the Φ̄ of a segment
that starts from zero state sum to 0. They are what isolate segments for non-finite data. A subtraction-based cut,
`rc_t − rc_end`, did not isolate (NaN − NaN), so the code runs a true per-segment cumsum. The test runs with A11
segment-aligned chunks, because A8's uniform chunks leak 0 × NaN through masked entries.
*Angles* are accumulated in binary64 in 64-token blocks, with the running angle reduced mod 2π between blocks. Rotated
operands are then cast as GEMM operands.

**Theorem A4.2 (chunked WY form and its adjoint; ALG-W5 Thm 1–2, PROVED there, re-verified here).** Per chunk of C rows
(G = in-chunk cumsum of g, `Gl = G` for fla or `G − g` for the literal order):
* K1: `P_ij = Σ_d k_id k_jd e^{Gl_id − G_jd}` (i > j), `R_ij = Σ_d q_id k_jd e^{G_id − G_jd}` (i ≥ j),
  `Minv = (I + diag(β)P)⁻¹` (unit lower, forward substitution), `U = Minv diag(β) V`, `W = Minv diag(β)(K∘e^{Gl})`;
* K2: `Dl = U − W Sᵀ`, `S ← S∘e^{G_C} + Dlᵀ(K∘e^{G_C − G})`;
* K3: `O = (Q∘e^G)Sᵀ + R Dl`.

Every exponent is ≤ 0 for g ≤ 0. The diagonal-decay (KDA) Gram uses 16-row blocks with a reference point.
The adjoint runs a costate pass `Dl̄ = K̂ S̄ᵀ + Rᵀ Ō`, `S̄ ← S̄∘e^{G_C} + Ōᵀ Q̃ − Dl̄ᵀ W`. Per chunk it forms
`Y = Minvᵀ Dl̄`, `V̄ = βY`, `Ā = −strict_lower(Y Dlᵀ)`, and β̄; the decay cotangents come from `±X∘X̄`, and ḡ is their
reverse cumsum.

**Numerics (engine).** GEMM operands are (1,8,7) with binary32 accumulation, and the triangular solve is binary32. Minv
enters U, W and `Y = Minvᵀ Dl̄` as a **2-slice** operand. Minv has O(1) alternating entries for near-parallel keys,
and rounding it once broke the cancellation in `W K` (o error 13–18 at β = 1.99). The 2-slice operand costs
+2 C × C × (d_k + d_v) GEMM MACs per chunk.

## 3. Cost and tile plan (forward, per layer, H = 32 heads; chunk C from the tile plan)

| d_k = d_v | C | N | chunk FLOPs | per-step FLOPs | ratio | chunk bytes | per-step bytes |
|---|---|---|---|---|---|---|---|
| 64 | 64 | 1024 | 2.73e9 | 1.07e9 | 2.54 | 32 MiB | 16 MiB |
| 64 | 64 | 32768 | 8.73e10 | 3.44e10 | 2.54 | 1024 MiB | 512 MiB |
| 128 | 64 | 1024 | 7.02e9 | 4.29e9 | 1.64 | 96 MiB | 32 MiB |
| 128 | 64 | 32768 | 2.25e11 | 1.37e11 | 1.64 | 3072 MiB | 1024 MiB |
| 256 | 32 | 1024 | 1.67e10 | 1.72e10 | 0.97 | 576 MiB | 64 MiB |
| 256 | 32 | 32768 | 5.33e11 | 5.50e11 | 0.97 | 18 GiB | 2 GiB |

More than 99.8 % of the chunk FLOPs are GEMMs. The per-step recurrence has none: it runs `8 d_k d_v` FLOPs per token on
scalar units with the state resident. Chunk bytes include one binary32 boundary state written and read per chunk. That
dominates at d = 256 with C = 32; state elision or bf16 states would cut it (follow-up). The per-step form fits decode
(T = 1). Tile plan (`sram_plan`): K1 / K2 / K3 ≤ 192 KiB, with C = 64 for d ≤ 192 (BV = 64 at d = 192) and C = 32 for
d ∈ {256, 512}.

## 4. Floating point (measured; (1,8,7) operands, binary32 accumulation)

| case | quantity | relative ℓ2 error vs binary64 |
|---|---|---|
| (b) d = 64/128, β ≤ 2, unit keys, T = 512 | o, final state, q̄, k̄, v̄, ḡ, β̄ | 2.4e−3 – 3.9e−3 |
| (b) near-parallel keys (e1 + 1e−3 noise), β = 1.99 | o | 2.1e−2 (per-step (1,8,7) recurrence: 1.3e−2) |
| (b) near-parallel keys, β = 1.0 | o | 1.2e−2 (4.3–4.8× the per-step recurrence; the adjoint shows the same 6–8× residual). Cause (hunt-w5): the telescoping `R·Dl` product, not `W Sᵀ`. A 2-slice S leaves it unchanged. Verified repair (`a4b_residual2.py`, seeds 0, 1): 2-slice R and Dl in `R·Dl` (3–4 GEMMs) and a 2-slice Dl in the state update give 1.2e−2 → 2.4e−3 (per-step: 2.6e−3), and 8-key cycles 7.4e−3 → 3.6e−3. Not applied; follow-up A13 |
| (b) final state (decode hand-off), GDN, representable inputs | S_T | 2.6e−6 (g ~ −U(0, 1)), 3.5e−5 (U(0, 0.1)), better than the per-step binary32 recurrence (4.9e−5). Before the fix it was 2.7e−3: the representable K, V were re-rounded after row scaling. Fix (hunt-w5): fold diag(β), diag(β e^{Gl}) and e^{G_C−G} into the binary32 2-slice operands (Minv, Dl), so K and V enter raw, at one extra C × d_v × d_k GEMM per chunk. KDA: β still folds (U = mm2(Minv diag(β), V)), and the per-channel scaled K goes through Ozaki-2 in W and the state update, giving 3.9e−6 at −U(0, 1) and 3.3e−4 at −U(0, 0.1) (per-step: 9.5e−5 / 2.5e−4), at +1 C × C × d_k and +2 C × d_v × d_k GEMMs per chunk |
| (b) strong decay, g ~ −U(0, a), non-representable q, k | ḡ | 3.6e−3 – 4.9e−3 at a ∈ {0.1, 3, 30} (bf16 floor), asserted 1e−2. Before the fix it was 9.6e−2 at a = 30. Cause (hunt-w5): the GEMMs used rn(q), rn(k) while the element-wise decay-cotangent terms used q, k, and the cancelling ±X∘X̄ sums kept (k − rn(k)) residuals. Fix: the bf16 engine rounds q, k, v once on entry (inputs as (1,8,7) storage) |
| (a) bf16x1, θ ~ U(−1, 1) | y, x̄, dt̄, B̄, C̄ | 2.4e−3 – 3.0e−3 (real A8: 1.6e−3) |
| (a) bf16x2 | y | 2.5e−3 (real A8 bf16x2: 2.3e−6): B̃, C̃ are not (1,8,7)-representable, and A8's 2-slice engine assumes representable B, C (THM-A8 §7) |
| (a) both engines | θ̄ | 3.7e−3 (bf16x2) – 6.5e−3 (bf16x1), with Φ̄ formed from the engine-rounded B̃, C̃. Unrounded operands gave 3.6e−2 – 4.3e−2 (alg-w5) |

The θ̄ error was algorithmic in the first version: 10.5–11.2× the backward-error floor, while every other cotangent was
at 1.1–1.6× (hunt-w5 `a4a_thetabar_floor.py`). Most of that came from pairing A8's cotangents of the *rounded* B̃, C̃
with the unrounded B̃, C̃ in Φ̄. Using the rounded operands, as the engine saw them, brings it to 3.7e−3 – 6.5e−3. A common frame rotation of a segment leaves y unchanged, so
the reverse sum `Σ_{s≥t} Φ̄_s` cancels to ≈ 0 over the segment and amplifies the per-term (1,8,7) errors. A local
formula `θ̄_t = ⟨Λ_t, J R(θ_t) γ_t H_{t−1}⟩`, using per-token costates and states, would avoid the cancellation; it is not
implemented.

**Notes from the precision report (PREC-W5).**
* Growth (PROVED, 72 configs): `T_im = −β_i β_m α_i k_mᵀ A_{m+1}⋯A_{i−1} k_i`. With unit keys and β ≤ 2 this gives
  `|T_im| ≤ 4Γ_im`, so T does not grow with C. Unnormalized keys grow only when β‖k‖² > 2, and the recurrence itself then
  expands by the same factor. Binary32 forward substitution: ≤ 2.7e−7 (3.6e−6 with near-parallel keys at β → 2).
  Blocked inverses need binary32 or 3-slice merge products.
* Across chunks, state errors contract (at most linear growth, PROVED). The amplifier is cancellation among the
  innovations when keys are coherent (13–30×, also at β ≤ 1). That is the near-parallel residual in §4.
* An accurate (≤ 1e−5 / 5e−5) mode, not implemented here (follow-up A13), needs every non-raw operand as 2-slice (only KKᵀ
  and QKᵀ stay single GEMMs; restoring any one of the 23 products to 1-slice costs 1e−4–2e−3). It also needs a per-chunk
  guard that escalates to 3-slice when mean |k_i·k_j| > 0.5, or max row sum of |T| > 16, or mean α|1 − β‖k‖²| > 0.9. Then
  all 44 tested configs pass (≤ 5.8e−6 / 9.6e−6), and an escalated chunk costs 1.71× the 2-slice MACs. β = 2 exactly with
  keys from 8 directions and α = 1 is out of reach of every chunked precision (binary32: 7.8e−5) and needs the per-step
  recurrence. The shipped 1-slice engine (+ 2-slice Minv) is at the bf16 level only where 2-slice passes; elsewhere it is
  2–25× worse (cf. §4).
* (a) binary32 port, recommended scheme (ALG-W5 §6, scheme (f)): keep the *global* Φ mod 2π with a double-single
  Cody–Waite carry, θ = Δω as an exact hi + lo pair, and `cos(hi) − lo·sin(hi)`. That gives ≤ 2.1e−7 at T = 32768
  (`scratch/coord1/alg-w5/angle_prec2.py`), with no rotation of the carried state at chunk boundaries, so A8's K2/K5 and
  the verified adjoint apply unchanged. PREC-W5's per-chunk local frame (≤ 3.7e−7 up to Φ = 4.9e4) would need a
  boundary-rotation adjoint term that is derived but not verified. A global binary32 Φ gives up to 4.8e−2.
* The rotated G̃ and the carry product need Ozaki-2 operands to match the exact model at 2-slice accuracy (follow-up A15).
  A verified alternative needs no change to A8 (hunt-w5 `a4a_bf16x2_repair.py`): y is bilinear in (B̃, C̃), so
  A8(B̃_h, C̃_h) + A8(B̃_l, C̃_h) + A8(B̃_h, C̃_l), with D and h0 placed in the right terms, reaches 5.4e−6 at 3× the
  scan cost.
  Rounding B̃, C̃ once only matches a model redefined on rn(B̃), rn(C̃), which is ~2e−3 from the exact one.
* (b) port checklist for an accurate engine (ALG-W5 §6 + PREC-W5): the 2-slice operand list, the per-chunk 3-slice
  guard, a double-single prefix sum for g, and binary32 / 3-slice merges in blocked inverses. None of these change
  Theorems A4.1–A4.2.

**Notes from the literature, systems and algebra reports.**
* UT-inverse bound (LIT-W5, PROVED from a closed form): for unit keys, β ∈ [0, 2] and any decays ≤ 1, every entry of
  `(I + diag(β)P)⁻¹` is at most β_j ≤ 2 in magnitude, for any chunk size, GDN or KDA. Unnormalized keys grow like
  `|1 − β‖k‖²|^{C−2}` (up to 1e4–1e19), so key normalization is the guard.
* Port, angles in binary32 (ALG-W5 §5.3, LIT-W5): a naive binary32 cumsum drifts up to 6e−2 rad at T = 32768, and a
  binary32 2π constant drifts up to 1.2e−3 rad. Use per-chunk double-single sums with a Cody–Waite reduced carry
  (1e−6–7e−6 rad), or keep angles in turns.
* Port, kernel fusion (SYS-W5 §4): the three-kernel form moves ×4.0 / ×4.9 the per-step HBM bytes (d = 128 / 256). One
  sequential fused kernel with `Dl = Minv·β·(V − K̃Sᵀ)` forms neither W nor U, moves the per-step bytes at ×1.44–2.33
  FLOPs (≤ 184.5 KiB), and is modelled 5.5–9.5× faster than per-step. The guard is chunked for ≥ 64 tokens per call and
  per-step for decode.

## 5. Verification map

| claim | test |
|---|---|
| (b) forward + adjoint, both orders, GDN/KDA, chunks, ragged | `test_gated_delta_rule_forward_and_adjoint` (12) |
| (b) edges | `test_gated_delta_rule_edges` |
| (b) (1,8,7) engine | `test_gated_delta_rule_low_mantissa` (3) |
| (b) hard reset g = −∞, near-parallel keys | `test_gated_delta_rule_hard_reset_and_near_parallel_keys` |
| (b) ḡ under strong decay with non-representable q, k | `test_gated_delta_rule_decay_cotangent_under_strong_decay` |
| (b) final-state precision (GDN, KDA) | `test_gated_delta_rule_final_state_precision_scalar_decay`, `test_gated_delta_rule_final_state_precision_kda` |
| (b) tile plan, cost table | `test_tile_plan_and_cost_table` |
| (a) forward + adjoint with resets | `test_complex_diagonal_forward_and_adjoint` (4) |
| (a) θ = 0 bitwise = A8; huge angles | `test_complex_diagonal_zero_angle_is_a8_and_large_angles` |
| (a) (1,8,7) engines | `test_complex_diagonal_low_mantissa` (2) |
| (a) NaN isolation across segments (angle restart, θ̄ reset cut) | `test_complex_diagonal_segments_isolate_nonfinite_angles_and_cotangents` |

## 6. Limitations and follow-ups

* (b) has no segment input. Hard resets are encoded as `g = −∞` (clamped). Pad rows in the last chunk are exact no-ops.
* Near-parallel-key residual at β = 1 (4.3–4.8×): cause and repair identified (2-slice R, Dl in `R·Dl`; 2-slice Dl in the state update) but not applied. ḡ under strong decay: fixed (entry rounding). There is no plan / guard against the per-step form in code; SYS-W5's rule (chunked for ≥ 64 tokens per call) is documented in §4.
* (a) bf16x2 needs A8 to split B and C when they are rotated (non-representable); a 3-term bilinear expansion is the
  fallback.
* θ̄ cancellation, as above.
* No accelerator timing.
