# THM-B16 — A-posteriori rigorous orthogonality certificates for the (1,8,7) / fp8 polar chain

**Problem:** B16 (follow-up of THM-B11, kill B11-K4). **Worker:** `math-swarm-2-minimax-bilinear` (precision sub-worker, wave 5).
**Drop-in (Gate 4):** `impl/b16_aposteriori_polar_certificates.py` (247 lines, numpy only; imports `impl/b1`, `impl/b5`;
`impl/b1` untouched at 249 lines). **Gate 2:** `verify/test_thm_b16_aposteriori_polar_certificates.py` (24 tests, 3.6–6.5 s single-threaded).
**Tables:** `scratch/math-swarm-2/wave5/b16/`: `build_tables.py` (measured error, `‖F‖`, `eps_model`), `models.py` (Theorem 1 per
accumulator model + a-priori R8), `rand_column.py` (Theorem 2), `overhead.py` (timing) → `*.jsonl`; `format2.py` prints §6.
No adjoint: the polar map is a parameter-update projection (charter §1.2).

## Answer

| | Statement | Status |
|---|---|---|
| Thm 1 | **Deterministic a-posteriori certificate of the last `S_R` stage** (bf16 or fp8): every worst-case factor of Lemma R / R8 is replaced by a binary64 run-time quantity (table §2); the certificate needs *nothing* about earlier stages, the binary32 prefix, fp8 middle stages or the caller's κ | PROVEN |
| Prop 3 | Its floor `\|g₁\|·γ_A·ρ(\|X̃\|\|X̃\|ᵀ)` is the exact supremum of the Gram error over the accumulator model (Lemma T), and the model admits executions that realise it to first order up to `O(log m)` (exactly for flat eigenvectors); `ρ(\|X̃\|\|X̃\|ᵀ) = 0.637m` on dense iterates (measured) | PROVEN (sup, attainment); MEASURED (0.637) |
| Thm 2 | **Randomized certificate** of the final `Q` (opt-in): `max\|σᵢ(Q) − 1\| ≤ eps_randomized` except with probability `10⁻¹²` over fresh internal Gaussian probes, for inputs chosen independently of them; uses **no** model of the engine (accumulator, rounding, tensor core), only rigorously bounded binary64 matvec rounding | PROVEN (PRNG treated as Gaussian) |
| Prop 4 | A-priori worst case (`ω = √m`, `α = m`, THM-B11 R8) certifies **no** `SR_TABLE` chain at any `N ∈ {1024 … 32768}` (`m = N/4`) | PROVEN (evaluation, test G1) |

Result at production shapes (`m = N/4`, `n = N`, `κ = 100`, §6):

* **A priori** (THM-B11 R8, worst case `ω = √m, α = m`): uncertified at every `N`, under every accumulator model.
* **Theorem 1 with the default `ACC_MODEL = "tc_A100_chain"`: never certifies.** It is finite and rigorous —
  `5.8·10⁻³ / 2.4·10⁻² / 0.12 / 0.93` at `N = 1024 / 2048 / 4096 / 8192`, uncertified at 16384 — i.e. strictly tighter than the
  a-priori bound (and `8×` tighter than even the semi-calibrated `ω = 0.5, α = m` a-priori value `4.6·10⁻²` at `N = 1024`), but
  never `≤ 2⁻⁸`. Its floor `|g₁|γ_A(2/π)m` is intrinsic to the accumulator model (Prop 3).
* **Which model would certify:** a tile-promoted accumulator — `rn` (the simulated engine: `6.8·10⁻⁴ / 1.4·10⁻³ / 3.2·10⁻³`),
  promoted `tc_H100`/`tc_B200` (`4.3·10⁻⁴ / 9.3·10⁻⁴ / 2.2·10⁻³`), promoted `tc_A100` (`7.6·10⁻⁴ / 1.6·10⁻³ / 3.6·10⁻³`) —
  certifies up to `N = 4096`; `tc_H100_chain` only at `N = 1024`; nothing deterministic certifies from `N = 8192` on.
* **Theorem 2 (opt-in, randomized):** `7.1·10⁻⁶ … 1.56·10⁻⁵`, **3.5–5.2× the measured error `2.0–3.0·10⁻⁶`** at every measured
  `N` (1024 … 16384), independent of the accumulator model; probability over fresh internal probes.
* **Overhead** (CPU, robust interleaved protocol, §6.4): the default (Theorem 1 only) costs `4.1 / 2.2 / 1.5 %` at
  `N = 1024 / 2048 / 4096` and `< 0.5 %` from 8192 — within the `< 5 %` target at every production shape; the opt-in
  Theorem 2 adds `5.9 / 3.3 / 1.3 / 1.2 / 0.6 %`. Zero regression at `N = 1024` in any case: `polar_187` is unchanged and the
  certified `Q` is bit-identical.
* Scale-robust from `10⁻³⁰` to `10³⁰` (exact power-of-two prescale; `impl/b1.polar_187` itself crashes outside `≈[10⁻¹⁹, 10¹⁸]`,
  recorded as a B1 defect, §5b).

## 1. Setting (identical to `impl/b1.stage_sr`)

One `S_R` stage on input `X` (binary32, `m × n`, `m ≤ n`) with operand quantiser `q ∈ {rn₍₁,₈,₇₎, q8}` and parameters
`(g₀, g₁, g₂, c₀)` taken as the **binary32** numbers the engine uses (`F32(·)` of the `SR_TABLE` decimals — they differ from the
decimals by up to `2⁻²⁵` relative, and the certificate must describe the polynomial that is really evaluated):

`X̃ = q(X)`, `R̂ = mm(X̃, X̃ᵀ)` with `R̂ᵢᵢ ← fl(R̂ᵢᵢ − c₀)`, `R̃ = rn(R̂)`, `R̂₂ = mm(R̂, R̂) = fl(R̃R̃)`,
`M̂ = fl(g₁R̂ + g₂R̂₂)`, `M̃ = q(M̂)`, `Ĉ = mm(M̃, X̃)`, `X⁺ = fl(g₀X̃ + Ĉ)`.

Exact reference: `A = X̃X̃ᵀ`, `R = A − c₀I`, `M = g₁R + g₂R² = h(A) − g₀I`, `p(X̃) = h(A)X̃ = g₀X̃ + MX̃` with
`p(x) = x·h(x² − c₀)`, `h(z) = g₀ + g₁z + g₂z²`; `σ(p(X̃)) = |p|(σ(X̃))`.

`mm` re-rounds its operands to (1,8,7): `rn` is idempotent, so it sees `X̃` and `M̃` themselves; for e4m3 operands the identity
`rn(q8(·)) = q8(·)` is checked at run time (`lattice_ok`; fails only for e4m3 values below the bf16 normal range).
Accumulation (Lemma T, THM-B9): `|mm(a,b)ᵢⱼ − (ab)ᵢⱼ| ≤ γ(h_acc(K))(|a||b|)ᵢⱼ + Kη` with `impl/b1.ACC_MODEL` (default
`tc_A100_chain`); on fp8 stages the Gram and the contraction use `impl/b1.FP8_ACC`, `R̂₂` stays bf16 (THM-B11). Binary32
elementwise operations: `fl(a∘b) = (a∘b)(1+δ)`, `|δ| ≤ u₃₂ = 2⁻²⁴` (subtractions landing in the subnormal range are exact;
other underflow is covered by `ETA_ELEM = 2⁻¹⁰⁰`). Every run-time scalar is assembled in binary64 with outward rounding
(`nextafter`, `γ_k` of the arithmetic actually used for every matvec/sum, a final factor `OUT = 1 + 2⁻⁴⁰` per composite scalar).

**Run-time quantities** (all `O(mn)` or `O(m²)`):
`ρ_A ≥ ρ(|X̃||X̃|ᵀ)`, `ρ_R ≥ ρ(|R̃||R̃|ᵀ)` — Collatz–Wielandt `ρ(W) ≤ maxᵢ (Wx)ᵢ/xᵢ` for any `x > 0` and entrywise
`W ≥ 0` (no irreducibility needed: `ρ(W) ≤ ‖D⁻¹WD‖_∞`, `D = diag(x)`), `CW_ITERS = 2` sweeps from `x = 1` with **binary32**
matvecs on the engine's own binary32 data: for nonnegative sums the computed `(Wx)ᵢ ≥ (1−γ_{m+2})(1−γ_{n+2})(Wx)ᵢ` (any order),
so the rounding is divided out, and product underflow (`≤ 2⁻¹²⁶` each, flush-to-zero safe) enters as an absolute slack
(`xᵢ ≥ 2⁻⁴⁰`); 5× cheaper than a binary64 copy;
`d_R ≥ ‖R̃ − R̂‖₂`, `d_M ≥ ‖M̃ − M̂‖₂`, `d_X ≥ ‖X̃ − X‖₂` — Frobenius norms of the **exact** differences (a binary32 number
and its re-quantisation differ exactly, Sterbenz); Frobenius norms `f(·)` by binary64 accumulation of the exactly converted
entries (`γ_{N+1}(u₆₄)` and subnormal slack). These are minor terms; CW on `|D|` would gain 15–30 % on them at twice the cost.

## 2. Theorem 1 — deterministic a-posteriori stage certificate (PROVEN)

| worst-case factor in Lemma R / R8 | a-priori value | run-time replacement (this theorem) |
|---|---|---|
| `ω` for the iterate (`‖q(X) − X‖ ≤ ωu‖X‖`), enters via `[l′, u′] = [l − ωu, 1 + ωu]` | `√m` | **not needed**: `σ(X̃)` is enclosed directly from the engine's own Gram (iii); conditional route: `d_X` (exact difference) |
| spread `r ≥ ‖R‖` from the Weyl interval | `max(\|l′² − c₀\|, \|u′² − c₀\|)` | `r_d = min(ν_R + d_R, f(R̂)) + φ_F`, `ν_R` a Schatten-4 bound read off the engine's `R̂₂` |
| `α_a2`: `ρ(\|X̃\|\|X̃\|ᵀ) ≤ α_a2 u′²` (Gram accumulation) | `m` | `ρ_A` (CW, `2·CW_ITERS` passes over `X̃`) |
| `α_r2`: `ρ(\|R̃\|²) ≤ α_r2‖R̃‖²` (`R²` accumulation) | `m` | `ρ_R` (CW, `O(m²)`) |
| `α_c`: `‖\|M̃\|\|X̃\|‖ ≤ α_c‖M̃‖u′` (contraction accumulation) | `m` | `f(M̃)√ρ_A`, `f(M̃) ≤ f(M̂) + d_M` |
| `ω` for `rn(R̂)` and `q(M̂)` | `√m` | `d_R`, `d_M` (Frobenius of exact differences) |
| `supM ≥ ‖M‖` (interval sup of `\|h − h(c₀)\|`) | interval | not needed: the computed `M̂` enters through `f(M̂)`, `d_M`, and `‖M̂ − M‖ ≤ φ_M` |
| binary32 terms `γ₂√m(·)` | `√m ×` a-priori norms | Frobenius norms of the computed matrices |

What is replaced is R8's `α` read as the **|·|-norm ratio** (`ρ(|A||B|)` against `m‖A‖‖B‖`), which is measurable rigorously
by CW. The per-entry accumulation constant `γ(h_acc(K))` in `|fl(AB) − AB| ≤ γ|A||B|` is **not** measurable without
recomputing `AB` exactly; it stays a priori, i.e. it is the declared `ACC_MODEL` (lit-w5: no rigorous run-time method in the
2023–2026 literature; probing gives only lower or probabilistic bounds — which is what Theorem 2 does, on the final residual).

**Theorem 1.** With the quantities of §1, `γ_A, γ_R, γ_C` the Lemma-T constants of the Gram (`K = n`), `R̂₂` (`K = m`) and
contraction (`K = m`):

1. `‖R̂ − R‖₂ ≤ φ_F := γ_A ρ_A + 2mnη_A + (u₃₂/(1−u₃₂)) maxᵢ|R̂ᵢᵢ|`.
2. Let `K = (R̃ − R̃ᵀ)/2`, `a = f(R̂₂) + γ_R√ρ_R f(R̃) + 2m²η_R`, `t = fl(Σᵢ(R̂₂)ᵢᵢ)` and
   `k² := ½(f(R̃)²(1 + γ_R) − t + γ_m(u₆₄)Σᵢ|(R̂₂)ᵢᵢ| + m²η_R) ≥ ‖K‖_F²` (transpose-free). Then
   `‖R̃‖₂ ≤ ν_R := min(f(R̃), √ρ_R, k + √(a + 2k²) + k)`.
3. `‖R‖₂ ≤ r_d := min(ν_R + d_R, f(R̂)) + φ_F`, hence `σ(X̃) ⊂ [L, U] := [√max(c₀ − r_d, 0), √(c₀ + r_d)]`.
4. With `r := max(|L² − c₀|, |U² − c₀|)`, `e := φ_F + d_R`,
   `φ_M := u₃₂(|g₁|f(R̂) + |g₂|f(R̂₂)) + (u₃₂/(1−u₃₂))f(M̂) + |g₁|φ_F + |g₂|(γ_Rρ_R + 2m²η_R + 2 min(ν_R, r)e + e²) ≥ ‖M̂ − M‖₂`,
   `E_C := γ_C f(M̃)√ρ_A + 2m√(mn)η_A ≥ ‖Ĉ − M̃X̃‖₂` with `f(M̃) := f(M̂) + d_M`,
   `E_X := u₃₂|g₀|√ρ_A + 2u₃₂(|g₀|√ρ_A + (1+γ_C)f(M̃)√ρ_A + 2m√(mn)η_A) ≥ ‖X⁺ − (g₀X̃ + Ĉ)‖₂`, and
   **`‖X⁺ − p(X̃)‖₂ ≤ post := E_X + E_C + (d_M + φ_M)U + ETA_ELEM`.**
5. If `L > 0` and `a_p := min_{[L,U]} p > post`, then `σ(X⁺) ⊂ [a_p − post, b_p + post]`, `b_p := max_{[L,U]} p`.

*Corollary (chain).* Applied to the last engine stage, `eps_rigorous := max(1 − lo, hi − 1) ≥ maxᵢ|σᵢ(Q) − 1|`; `None`
(uncertified) if (5) fails. `info["certified"]` additionally requires `eps_rigorous ≤ EPS_TARGET = 2⁻⁸`. The value is a
function of the last stage's computed matrices only, so it stays valid if the caller's κ is wrong, the input is rank-deficient
(it then refuses), the prefix stages misbehave, or fp8 middle stages ran.

*Proof.* (1) Off the diagonal `R̂ᵢⱼ − Rᵢⱼ` is the Gram accumulation error, bounded entrywise by `γ_A(|X̃||X̃|ᵀ)ᵢⱼ + nη_A`
(Lemma T); on the diagonal add the binary32 subtraction `|fl(Âᵢᵢ − c₀) − (Âᵢᵢ − c₀)| ≤ u₃₂/(1−u₃₂)|R̂ᵢᵢ|`. For `|F| ≤ B`
entrywise, `‖F‖₂ ≤ ‖|F|‖₂ ≤ ‖B‖₂ = ρ(B)` for symmetric `B ≥ 0`; the constant part contributes `≤ m·nη_A`.
(2) `S = R̃ − K` is symmetric, so `‖S‖₂² = ‖S²‖₂ ≤ ‖S²‖_F`. From `R̃² = S² + SK + KS + K²`:
`‖S‖₂² ≤ ‖R̃²‖_F + 2‖S‖₂k + k²`, a quadratic inequality whose positive root gives `‖S‖₂ ≤ k + √(2k² + ‖R̃²‖_F)`; and
`‖R̃²‖_F ≤ f(R̂₂) + ‖R̂₂ − R̃²‖_F` with `|R̂₂ − R̃²| ≤ γ_R|R̃||R̃| + mη_R` and `‖|R̃||R̃|‖_F ≤ ‖|R̃|‖₂‖|R̃|‖_F = √ρ_R f(R̃)`.
Finally `‖R̃‖₂ ≤ ‖S‖₂ + ‖K‖₂`, `‖R̃‖₂ ≤ ‖|R̃|‖₂ ≤ √ρ_R`, `‖R̃‖₂ ≤ f(R̃)`. The engine Gram is **not** bitwise symmetric in
general (measured on `257 × 1031`), and a transposed comparison costs 7 ms at `m = 1024`, so `‖K‖_F` is bounded from
`‖R̃ − R̃ᵀ‖_F² = 2‖R̃‖_F² − 2tr(R̃²)`: `tr(R̃²) ≥ t − γ_m(u₆₄)Σ|(R̂₂)ᵢᵢ| − γ_RΣᵢ(|R̃||R̃|)ᵢᵢ − m²η_R` and
`Σᵢ(|R̃||R̃|)ᵢᵢ = Σᵢⱼ|R̃ᵢⱼ||R̃ⱼᵢ| ≤ ‖R̃‖_F²` (Cauchy–Schwarz). For symmetric `R̃` this costs `k ≈ √(γ_R/2)f(R̃)` (≤ 2 % on `ν_R`).
(3) `R = R̂ − F`, `‖R̂‖ ≤ min(‖R̃‖ + d_R, f(R̂))`; `σᵢ(X̃)² = c₀ + λᵢ(R)` (`m ≤ n`).
(4) `M̂ − M = [M̂ − (g₁R̂ + g₂R̂₂)] + g₁(R̂ − R) + g₂(R̂₂ − R̃²) + g₂(R̃² − R²)`. The first bracket is the binary32 forming of
`M̂` (`fl(fl(g₁R̂) + fl(g₂R̂₂))`, entrywise `≤ u₃₂|g₁R̂| + u₃₂|g₂R̂₂| + u₃₂/(1−u₃₂)|M̂|`, spectral ≤ Frobenius); the second is
(1); the third as in (2) with `‖|R̃||R̃|‖₂ ≤ ρ_R`; for the fourth, with `E = R̃ − R` (`‖E‖ ≤ e`), `R̃² − R² = R̃E + ER̃ − E² =
RE + ER + E²`, so `‖·‖ ≤ 2min(‖R̃‖, ‖R‖)e + e²`. Contraction: entrywise Lemma T, `‖|M̃||X̃|‖ ≤ ‖|M̃|‖‖|X̃|‖ ≤ f(M̃)√ρ_A`.
Axpy: `X⁺ = (fl(g₀X̃) + Ĉ)(1 + δ₂)`, so `|X⁺ − g₀X̃ − Ĉ| ≤ u₃₂|g₀X̃| + u₃₂/(1−u₃₂)|X⁺|` with
`|X⁺| ≤ (1+u₃₂)²(|g₀||X̃| + |Ĉ|)` and `‖|Ĉ|‖ ≤ (1+γ_C)f(M̃)√ρ_A + …`. Then
`X⁺ − p(X̃) = [X⁺ − g₀X̃ − Ĉ] + [Ĉ − M̃X̃] + [(M̃ − M̂) + (M̂ − M)]X̃` and `‖X̃‖ ≤ U`.
(5) `p(X̃) = U_X p(Σ) V_Xᵀ`, `σ(p(X̃)) = {|p(σᵢ)|} ⊂ [a_p, b_p]` when `a_p > 0`; Weyl for singular values. The range of `p` on
`[L, U]` is enclosed rigorously by a `GRID = 16385`-point binary64 evaluation plus the interpolation slack
`sup|p″|·h²/8` (`|p″| ≤ 6U(|g₁| + 2|g₂|z_max) + 8U³|g₂|`) and a `32u₆₄`-evaluation term; the slack is `< 3·10⁻¹²` for
`U − L ≤ 0.02` (test T3: within `10⁻¹¹` of a 400 001-point + critical-point evaluation; `10⁻⁷` on wide intervals). ∎

**First-order form.** At convergence (`‖R‖, ‖M̂‖ → 0`, `|g₁| → 1/2`, `|g₂| → 3/8`):
`eps_rigorous = |g₁|φ_F + d_M + max_{[L,U]}|p − 1| + O(u₃₂√ρ_A + φ_F ν_R + φ_F²)`, with `φ_F ≈ γ_A ρ_A`,
`max|p − 1| ≈ (5/2)(r_d/2)³` (the last stage is Newton–Schulz-like: `p(1+δ) − 1 ≈ (5/2)δ³`), and `d_M ≈ 0.4u₁₈₇ f(M̂)`.
The first term dominates at every production shape (§6.2: the full value is 3–9 % above it under `rn`, `N ≤ 16384`).

## 3. Proposition 3 — why the deterministic floor is what it is (5-line bound; selects the randomized certificate)

(a) `sup{‖F‖₂ : |F| ≤ γ_A|X̃||X̃|ᵀ entrywise} = γ_A ρ(|X̃||X̃|ᵀ)` (attained by `F = γ_A|X̃||X̃|ᵀ`), so `φ_F` loses only the CW
slack (`≤ 5·10⁻⁵` relative, measured) and the binary32-sweep correction (`≤ γ_{n+2}(u₃₂) ≤ 2·10⁻³`) against the Lemma-T model.
(b) The model admits, with all other operations exact, `F = τvvᵀ` for a unit eigenvector `v` of `R` and any
`|τ| ≤ γ_A minᵢⱼ (|X̃||X̃|ᵀ)ᵢⱼ/|vᵢvⱼ|`; then `F` commutes with `R` and the singular value of `X⁺` along `v` is `σ·h(σ² − c₀ + τ)`,
i.e. it moves by `σh′(σ² − c₀)τ ≈ g₁τ`. For dense near-orthogonal `X̃` (`(|X̃||X̃|ᵀ)ᵢⱼ ≈ 2/π`) this is
`|g₁|γ_A(2/π)/maxᵢvᵢ²`: `≈ |g₁|γ_A(2/π)m` for a flat eigenvector (`|vᵢ| = m^{−1/2}`), `≈ |g₁|γ_A(2/π)m/(2 ln m)` for a generic
delocalised one. **No certificate that uses only Lemma T for the Gram can beat `|g₁|γ_A ρ_A` by more than `O(log m)`**, whereas the *measured* Gram error is 3 900–52 900× smaller at `N = 1024 … 16384` (table §6.3). This selects the randomized certificate
(Thm 2), which measures the actual error instead of bounding the model's worst case.
(c) MEASURED: `ρ_A/m = 0.6370–0.6384` on every production-shape iterate (`2/π = 0.6366`); exactly `m` for Hadamard-type iterates
(test case `hadamard_rows`), smaller for block-structured / graded ones.

## 4. Theorem 2 — randomized model-free certificate (PROVEN, failure probability `≤ α^{−r}`)

Let `Q` be the final binary32 iterate, `E = QQᵀ − I` (symmetric), `ω₁ … ω_r` independent `N(0, I_m)` drawn **inside the
call from fresh OS entropy** (`seed=None`, the default) and therefore independent of `Q`, `k = 2q + 1` (`PROBES r = 12`, `POWER q = 1`, `ALPHA α = 10`). Compute in binary64 `ŷ₀ = ω`, `ŷⱼ = fl(Qfl(Qᵀŷⱼ₋₁) − ŷⱼ₋₁)`
for all probes at once (two thin GEMMs per application, `ẑⱼ = fl(Qᵀŷⱼ₋₁)`), `f_Q ≥ ‖Q‖_F ≥ ‖|Q|‖₂`,
`Aⱼ := maxᵢ(γ_n(u₆₄)f_Q‖ẑⱼ,ᵢ‖ + u₆₄/(1−u₆₄)‖ŷⱼ,ᵢ‖)`, `Bⱼ := maxᵢ γ_m(u₆₄)f_Q‖ŷⱼ₋₁,ᵢ‖`, `Y := maxᵢ‖ŷ_{k,i}‖`, `c := α√(2/π)`.
Let `x*` be the unique positive root of `P(x) = x^k − c(Y + Σⱼ (Aⱼ + Bⱼ(1 + x/2))x^{k−j})` (one sign change). Then, except
with probability `α^{−r} = 10⁻¹²`, `‖E‖₂ ≤ x*` and **`maxᵢ|σᵢ(Q) − 1| ≤ x*/(1 + √(1 − x*))`**.

*Proof.* Halko–Martinsson–Tropp (SIAM Rev. 2011) Lemma 4.1: for any matrix `B`, `‖B‖ ≤ α√(2/π) maxᵢ‖Bωᵢ‖` except with
probability `α^{−r}`. Apply it to `B = E^k`, `‖B‖ = ‖E‖^k` (`E` symmetric). Rounding: `ŷⱼ = Eŷⱼ₋₁ + ξⱼ` with
`ξⱼ = [fl(Qẑ) − Qẑ] + Q[ẑ − Qᵀŷⱼ₋₁] + [subtraction]`, `|fl(Qẑ) − Qẑ| ≤ γ_n|Q||ẑ|`, `|ẑ − Qᵀy| ≤ γ_m|Q|ᵀ|y|` (any BLAS
order, FMA or not) and `‖Q‖ = √‖I + E‖ ≤ √(1 + x) ≤ 1 + x/2` with `x = ‖E‖` itself, so
`‖ξⱼ‖ ≤ Aⱼ + Bⱼ(1 + x/2)`; then `‖E^kω − ŷ_k‖ ≤ Σⱼ‖E‖^{k−j}‖ξⱼ‖` and `x` satisfies `P(x) ≤ 0`, i.e. `x ≤ x*` (bisection keeps
`P(hi) > 0` evaluated with outward margins). Finally `|σ² − 1| ≤ ‖E‖` gives `σ ≥ √(1 − x*)` and `|σ − 1| = |σ² − 1|/(σ + 1)`. ∎
Bounding the rounding with the unknown `‖E‖` (instead of `‖Q‖ ≤ ‖Q‖_F`) matters at scale: the first version used
`e_abs = γ_{m+n}‖Q‖_F²`, whose term `cA₁ ≈ 8γ_{m+n}m√m` reaches `4.7·10⁻⁶ / 2.7·10⁻⁵` at `N = 16384 / 32768` — a floor above
the measured error; the version above is `≈ 8(γ_n + γ_m)m`, i.e. `√m` smaller (`3·10⁻⁷` at `N = 32768`).

**Scope of the probability (kill B16-K1, hunter-w5).** The `10⁻¹²` is over the certificate's *internal* randomness, for an
input chosen independently of it. The first version drew the probes from a fixed `default_rng(0)`; an input whose bad singular
direction is orthogonal to those 12 known vectors (a seed-aware κ lie) then gets `eps_randomized = 0.22–0.28` against an actual
`0.88–0.98`, deterministically (`kills/wave5_hunter/break_B16_randomized_seed.py`). Fixed: `seed=None` (fresh OS entropy per
call) is the default and an explicit seed is for tests only; with the default the reproducer is NOT reproduced (actual
`0.88–0.98`, `eps_randomized 2.2–2.9` over two runs; test R2 also asserts that the fixed-seed bound *is* defeated). The probes come from numpy's
PCG64 / ziggurat generator and are treated as exact Gaussians; the statement is about the probes, **not** about rounding errors
(no probabilistic rounding model). The randomized certificate is **opt-in** (`randomized=True`): it is not needed for the
deterministic result and it costs 1.2–5.9 % of the chain on the CPU (§6.4).

## 5. Per-stage enclosures and Lemma R with a-posteriori constants (`all_stages=True`, diagnostics)

With `interval = (lo, hi) ∋ σ(X)` (for the first engine stage the design premise `[key, 1]` of `SR_TABLE`, afterwards the
previous certified output), the Weyl enclosure `[lo − d_X, hi + d_X]` is intersected with (iii) and Theorem 1(4–5) re-run
(`L_cond, U_cond, lo_cond, hi_cond`). This is exactly Lemma R / R8 with `ω, α` replaced by run-time values; it is conditional on
the premise (the binary32 prefix is not certified) and reported as `eps_rigorous_cond`. MEASURED effective constants
(last stage, `256 × 1024` / `1024 × 4096`): `ω_x,eff = d_X/(u U) = 6.8 / 14.6` (vs `√m = 16 / 32`; the true spectral ratio
`‖X̃ − X‖/u` is `0.63 / 0.75` — `d_X` is a Frobenius bound on a sign-random matrix, `≈ 0.43√m`; CW on `|D|` gave
`4.6 / 9.6`, sym-w5 measured `0.28√m` — no entrywise bound sees the sign cancellation), `ρ_A/m = 0.637`
(vs 1), `ρ(|R̃|²)/‖R̃‖² = 42 / 116` (vs `m = 256 / 1024`). On the measured runs the direct
enclosure (iii) is at least as tight as the conditional one at the last stage (`eps_rigorous_cond = eps_rigorous`); the
conditional route only helps in early stages, where (iii) is vacuous (`L = 0`: the spread of `R̂` is `O(1)` and the
Schatten-4 bound overshoots by `≈ (m/8)^{1/4}`).

## 5b. Scale robustness (kill B16-K2, inherited from `impl/b1`)

`impl/b1.polar_187` squares binary32 entries in `frobenius_upper` / `power_lower`, so a scaled copy of a fine input crashes:
`ValueError('rho0 must be > 0')` for scale `≥ 10¹⁸` or `≤ 10⁻¹⁹`, `ZeroDivisionError` at `10⁻³⁰` (hunter-w5). The polar
factor is scale-invariant, so `polar_187_certified` pre-scales `G` (and a supplied `ν`) by the exact power of two `2^−k`,
`k = exponent(max|G|)`, whenever `max|G| ∉ [2⁻²⁴, 2²⁴]` (inside that range nothing changes, so `Q` stays bit-identical to
`polar_187`). Power-of-two scaling commutes with every rounding in the chain (binary32 cast, squares, sums, the division by
`ν`, correctly rounded `sqrt`) as long as nothing over- or underflows, hence `polar_187_certified(2ʲG)` returns the **same
bits** as for `G` (test S1: `j = −100, −63, −62, −40, 40, 59, 60, 100`, i.e. including the old crash points `2⁻⁶³ ≈ 10⁻¹⁹`,
`2⁶⁰ ≈ 10¹⁸`, with and without a supplied `ν`); `info["nu"] = 2ᵏν_scaled` refers to the caller's `G`. Decimal scales
`10⁻³⁰ … 10³⁰` (test S1): no crash, certified, `eps_rigorous ≥` measured; their `Q` is *not* bit-identical to the unscaled one
— `fl(10³⁰G)` is a different matrix, not `2ʲG` — and differs by `‖ΔQ‖₂ ≈ 6·10⁻³` (`≈ uκ`, the conditioning-limited polar
distance of THM-B1 §11), with the same certificate. Zero and non-finite `G` raise `ValueError`.
**`impl/b1` itself is not changed** (at 249 lines, and a clean fix needs 3 lines: scale `G` and `ν` by `2^−k` in
`polar_187`, report `info["nu"]` for the caller's `G` — B1 test line 540 uses `info["nu"]` with the original `G`); recorded
for the coordinator as a B1 defect with that patch.

## 6. Tables (`m = N/4`, `n = N`, `G = U diag(logspace(0, −2, m)) Vᵀ`, `polar_187(G, kappa=100)`)

### 6.1 Certificates (measured; `✓` = certified at `EPS_TARGET = 2⁻⁸`)

| N | m | chain (key, prefix+engine) | calibrated `eps_model` | a-priori worst (ω=√m, α=m) | a-priori semi (ω=0.5, α=m) default / rn | **Thm 1** default `tc_A100_chain` | **Thm 1** `rn` | **Thm 1** `tc_H100` | **Thm 2** randomized (opt-in) | measured max\|σ−1\| |
|---|---|---|---|---|---|---|---|---|---|---|
| 1024 | 256 | 1/8, 4+4 | 3.43e-05 | uncert. | 4.59e-02 / 1.10e-03 | 5.77e-03 | 6.79e-04 ✓ | 4.28e-04 ✓ | 7.13e-06 ✓ | 2.03e-06 |
| 2048 | 512 | 1/8, 4+4 | 6.87e-05 | uncert. | uncert. / 2.56e-03 | 2.41e-02 | 1.43e-03 ✓ | 9.26e-04 ✓ | 7.52e-06 ✓ | 1.95e-06 |
| 4096 | 1024 | 1/4, 7+4 | 1.37e-04 | uncert. | uncert. / 5.41e-03 | 0.12 | 3.22e-03 ✓ | 2.19e-03 ✓ | 1.14e-05 ✓ | 2.85e-06 |
| 8192 | 2048 | 1/4, 7+4 | 2.75e-04 | uncert. | uncert. / 1.94e-02 | 0.93 | 7.82e-03 | 5.71e-03 | 1.26e-05 ✓ | 2.73e-06 |
| 16384 | 4096 | 1/4, 8+4 | 5.50e-04 | uncert. | uncert. / uncert. | uncert. | 2.16e-02 | 1.71e-02 | 1.56e-05 ✓ | 3.02e-06 |
| 32768 | 8192 | 1/4, 8+4 | 1.10e-03 | uncert. | uncert. / uncert. | uncert. (model 5.74) | ≥ 5.94e-02 (model) | ≥ 5.15e-02 (model) | not run | not run |


Columns: calibrated `eps_model` = what `impl/b1.polar_187` reports (`max(SR_TABLE eps, γ(h_acc(n))/2)` under the default
model) — CALIBRATED, not a certificate. A-priori: THM-B11 `certify_chain` (Lemma R8) on the selected chain from its design
floor; "worst" `ω = √m, α = m` (uncertified under every model in 6.2), "semi" `ω = 0.5, α = m` (the K4d setting, itself not
rigorous). Theorem 1 values are final-code runs on the same last-stage iterate as the measured column. Theorem 2: `POWER = 1`,
12 probes, `δ = 10⁻¹²`, recomputed with the final rounding bound on the same `Q`. Measured: binary64 `eigvalsh(QQᵀ)`.
`N = 32768` "model" cells: first-order floor `|g₁|γ_A((2/π)(m−1)+1)` (approximately a lower bound on Theorem 1).
Ratios to measured: Theorem 2 3.5–5.2×; Theorem 1 (`rn`) 330–7 100×; `eps_model` 17–182× (conservative here, but violated by 4–5 orders of magnitude on rank-deficient or wrong-κ inputs, test K1).

### 6.2 Which accumulator model certifies (Theorem 1, last stage, same iterates as 6.1)

| N | `tc_A100_chain` | `tc_H100_chain` | `tc_A100` | `tc_H100` | `rn` | first-order floor abs(g₁)·γ_A·ρ_A, `rn` / `tc_A100` | a-priori worst, any model |
|---|---|---|---|---|---|---|---|
| 1024 | 5.77e-03 | 3.03e-03 ✓ | 7.64e-04 ✓ | 4.28e-04 ✓ | 6.79e-04 ✓ | 6.52e-04 / 7.34e-04 | uncert. |
| 2048 | 2.41e-02 | 1.24e-02 | 1.60e-03 ✓ | 9.26e-04 ✓ | 1.43e-03 ✓ | 1.38e-03 / 1.55e-03 | uncert. |
| 4096 | 0.12 | 5.46e-02 | 3.57e-03 ✓ | 2.19e-03 ✓ | 3.22e-03 ✓ | 3.07e-03 / 3.40e-03 | uncert. |
| 8192 | 0.93 | 0.31 | 8.53e-03 | 5.71e-03 | 7.82e-03 | 7.39e-03 / 8.05e-03 | uncert. |
| 16384 | uncert. | uncert. | 2.32e-02 | 1.71e-02 | 2.16e-02 | 1.98e-02 / 2.11e-02 | uncert. |


**Plainly:** with the default `ACC_MODEL = "tc_A100_chain"` (whole-K MMA chain, `γ_A = γ(9⌈n/8⌉) = 6.9·10⁻⁵ … 1.1·10⁻³`)
Theorem 1 **never certifies** at production shapes; the tightening over the a-priori bound is real (a-priori: uncertified for
every model and shape; semi-calibrated a-priori: `4.6·10⁻²` at `N = 1024` against Theorem 1's `5.8·10⁻³`, uncertified beyond)
but not enough. A tile-promoted accumulator (`rn` = the simulated engine, `tc_H100` / `tc_B200`, `tc_A100`: fresh MMA fragment per
128-long K-tile plus one RN fp32 add, THM-B9) certifies up to `N = 4096` (`tc_A100` there: `3.57·10⁻³`, just under `2⁻⁸`);
of the whole-K chain models only `tc_H100_chain` certifies, and only at `N = 1024`; nothing deterministic certifies from
`N = 8192` on (sym-w5's threshold: `|g₁|γ_h(2/π)m < 2⁻⁸` needs `m < 1302` at `h = 158`).

### 6.3 Where the deterministic floor comes from (last stage)

| N | `‖F‖₂` measured (engine Gram, binary64 oracle) | `‖F‖_F` measured | `φ_F` bound, `rn` | `φ_F / ‖F‖₂` | `ρ_A / m` |
|---|---|---|---|---|---|
| 1024 | 3.36e-07 | 2.63e-06 | 1.30e-03 | 3875 | 0.6370 |
| 2048 | 2.82e-07 | 2.78e-06 | 2.76e-03 | 9798 | 0.6372 |
| 4096 | 4.03e-07 | 5.61e-06 | 6.14e-03 | 15231 | 0.6371 |
| 8192 | 4.69e-07 | 7.24e-06 | 1.48e-02 | 31535 | 0.6371 |
| 16384 | 7.47e-07 | 1.45e-05 | 3.95e-02 | 52871 | 0.6372 |


`φ_F` is the Lemma-T bound on the Gram error, `‖F‖₂` the error the simulated engine actually made: the gap grows roughly
like `m`. That gap — not looseness of the CW/Frobenius bounds — is the deterministic floor (Prop 3).

### 6.4 Overhead over `polar_187` (CPU numpy simulation, `OMP_NUM_THREADS = 1`)

| N | chain [s] | Thm 1 side cost [ms] (paired) | **Thm 1 overhead** (default) | Thm 2 side cost [ms] | Thm 2 overhead (opt-in) | repeats (side / chain) |
|---|---|---|---|---|---|---|
| 1024 | 0.050 | 2.0 (1.9) | 4.1 % (paired 3.9 %) | 2.9 | 5.9 % | 41 / 9 |
| 2048 | 0.276 | 6.2 (5.8) | 2.2 % (paired 2.1 %) | 9.0 | 3.3 % | 21 / 5 |
| 4096 | 2.394 | 35.9 (33.4) | 1.5 % (paired 1.4 %) | 30.8 | 1.3 % | 9 / 3 |
| 8192 | 18.366 | noise (15.4) | below noise (paired 0.1 %) | 216.8 | 1.2 % | 5 / 1 |
| 16384 | 134.309 | 636.5 (636.5) | 0.5 % (paired 0.5 %) | 756.5 | 0.6 % | 3 / 1 |

Robust protocol (load average 7–14 on the shared 2-core machine): Theorem 1 side cost = median `certify_stage` minus median
`impl/b1.stage_sr` on the same last-stage input, interleaved, plus the prescale check; divided by the median `polar_187` time.
Whole-chain interleaved medians (31 / 11 / 5 repeats) agree within their noise: `+0.2 % / +2.0 %` at `N = 1024 / 2048`
(paired `+2.7 % / +1.9 %`), unresolvable at 4096 (`±10 %` run-to-run). The `< 5 %` target holds for the default at every
production shape; the opt-in Theorem 2 misses it at `N = 1024` (5.9 %).

## 7. Cost model

Side computation, last stage only. Theorem 1 (default): `CW_ITERS = 2` binary32 CW sweeps over `|X̃|` (`4 CW_ITERS·mn` FLOPs,
`2·CW_ITERS` passes) and `≈ 10` passes over `m × m` matrices (6 Frobenius norms, CW on `|R̃|`, a diagonal). Theorem 2 (opt-in):
`2(2q+1) = 6` binary64 thin-GEMM passes over `Q` with `r = 12` columns (`144mn` FLOPs). Chain: `T(4m²n + 2m³)`.

| N | side/chain FLOPs, det. | side/chain FLOPs, det. + rand. | H100 roofline time ratio, det. (bf16 `X̃` passes) | det. + rand. (fp32 `Q` passes + fp64 FLOPs) |
|---|---|---|---|---|
| 1024 | 4.1·10⁻³ | 2.0·10⁻² | 0.26 | 1.26 |
| 2048 | 2.1·10⁻³ | 9.9·10⁻³ | 0.13 | 0.63 |
| 4096 | 7.5·10⁻⁴ | 3.6·10⁻³ | 0.047 | 0.23 |
| 8192 | 3.8·10⁻⁴ | 1.8·10⁻³ | 0.023 | 0.11 |
| 16384 | 1.7·10⁻⁴ | 8.2·10⁻⁴ | 0.011 | 0.052 |
| 32768 | 8.6·10⁻⁵ | 4.1·10⁻⁴ | 0.005 | 0.026 |

(MODEL: chain compute-bound at 989 TFLOP/s bf16 for every stage — optimistic for the chain, hence pessimistic for the ratio;
side passes memory-bound at 3.35 TB/s; T from `select_chain` for `κ = 100`, Frobenius `ν`.) FLOP-wise the certificate is
negligible (`≤ 2 %` everywhere, test C1); on a GPU its *passes* are memory-bound: Theorem 1 alone is `< 5 %` of the chain from
`N = 4096` (0.047) but 13–26 % at `N ≤ 2048`, and Theorem 2 adds enough that the full certificate is `< 5 %` only for
`N ≥ 16384` — unless fused: the first CW half-sweep `|X̃|ᵀ1` fuses into the rounding pass `X̃ = rn(X)` that the
engine does anyway, and `Qᵀ[ω₁ … ω_r]` into the last stage's epilogue (open item). The CPU measurements (§6.4) are the numbers
asked for: the default (Theorem 1 only) costs `≤ 4.1 %` at every production shape — 4.1 / 2.2 / 1.5 % at `N = 1024 / 2048 /
4096`, 0.1–0.5 % from 8192 — after replacing binary64 copies by binary32 CW sweeps, transposed comparisons by the
trace bound, and CW on minor terms by Frobenius norms (first version: 6.5–14 % at `N = 1024`, 4–7 % at 2048).

**Zero regression at `N = 1024`:** `polar_187` and every `impl/b1` constant are untouched (test P1); the certificate is a separate
opt-in function that returns bit-identical `Q`.

## 8. Drop-in (`impl/b16_aposteriori_polar_certificates.py`)

```
Q, info = polar_187_certified(G, kappa=100.0)              # same arguments as impl/b1.polar_187; Q bit-identical
                                                            # (max|G| in [2^-24, 2^24]; outside, polar_187 crashes, 5b)
info["eps_rigorous"], info["certified"]                     # Thm 1 (deterministic), None / False when not certified
Q, info = polar_187_certified(G, kappa=100.0, randomized=True)    # opt-in Thm 2, fresh OS entropy (seed=None)
info["eps_randomized"], info["delta"], info["certified_randomized"]
info["eps_model"]                                           # impl/b1's calibrated value, comparison only
info["stage_bounds"]                                        # per certified stage: L, U, lo, hi, post, phi_F, rho_A, ...
Q, info = polar_187_certified(G, kappa=100.0, all_stages=True)   # + every engine stage, eps_rigorous_cond
Xp, sb = certify_stage(X, stage, fp8=False, acc=None, interval=None)   # one stage (bit-identical to impl/b1.stage_sr)
r = randomized_residual(Q)                                  # Thm 2 for any binary32 Q (any polar method); seed=None
info["nu"], info["scale_exp"]                               # nu for the caller's G; exact 2^-k prescale applied
```

Constants: `CW_ITERS = 2`, `OUT = 1 + 2⁻⁴⁰`, `GRID = 16385`, `PROBES, POWER, ALPHA = 12, 1, 10` (`δ = 10⁻¹²`),
`EPS_TARGET = 2⁻⁸`, `ETA_ELEM = 2⁻¹⁰⁰`. `acc` defaults to `impl/b1.ACC_MODEL` (`tc_A100_chain`); pass `"rn"` for the simulated
CPU engine or `"tc_H100"` / `"tc_A100"` for promoted tensor-core kernels (THM-B9). The certificate never falls back to
`eps_model`. No branch is added to any tiled GEMM loop (the side computation runs after the stage; the stage itself is
`impl/b1.mm`).

## 9. Status and open issues

PROVEN: Theorem 1 (under Lemma T for the declared accumulator model and RNE operand conversion), Proposition 3(a, b),
Theorem 2 (probability over fresh internal probes, inputs independent of them, PRNG treated as Gaussian), Proposition 4, the
scale invariance of §5b. MEASURED: all of §6, the effective constants, the overhead. MODEL: §7 roofline, the `N = 32768`
cells marked "model" (first-order floor `|g₁|γ_A((2/π)(m − 1) + 1)`; the full Theorem 1 value is 3–9 % above it at `N ≤ 16384`).
Independent audit (sym-w5, 80-digit mpmath) of the 05:26 version: `certify_stage` valid line by line, 896 exact stage
instances, 0 failures, max exact/post = 0.978. Changed since (for the overhead target) and **not re-audited**: binary32 CW
sweeps, the transpose-free skew bound, Frobenius instead of CW on `d_R, d_M, ‖|M̃|‖`; covered by tests T2/T3 here (all
enclosures and `‖X⁺ − p(X̃)‖ ≤ post` against binary64 oracles, CW ≥ true radius incl. an underflowing matrix). Kill labels
B16-K1/K2 below are provisional (coordinator assigns).

1. **With the default accumulator model `tc_A100_chain`, Theorem 1 never certifies at production shapes** (§6.1–6.2), and no
   deterministic certificate based on Lemma T can (Prop 3): its floor is `|g₁|γ_A(2/π)m`, `γ_A = γ(9⌈n/8⌉)`. It certifies
   (`≤ 2⁻⁸`) only with a tile-promoted accumulator (`rn`, `tc_H100`, `tc_A100`) and only up to `N = 4096` (`m < ≈1300`,
   sym-w5's decision threshold `|g₁|γ_h(2/π)m < 2⁻⁸`). Its practical value is a hardware-model-based **sanity certificate**:
   it refuses rank-deficient inputs and a wrong κ, where `eps_model` is silently violated by 4–5 orders of magnitude (test K1).
2. **Theorem 2 is the certificate that reaches calibrated accuracy** (3.5–5.2× measured, model-free) but is opt-in: CPU cost
   1.2–5.9 % of the chain (§6.4), and on GPU its probe passes are memory-bound (needs epilogue fusion to be `< 5 %` below
   `N = 16384`, §7). MEASURED tightness vs probe passes (`N = 1024 … 16384`, same `Q`): `POWER = 0` (2 passes) 72–252×
   measured, `POWER = 1` (6 passes, default) 3.5–5.2×, `POWER = 2` (10 passes) 2.0–2.5×.
3. Kills handled: B16-K1 (fixed probe seed defeated by a seed-aware input) — fresh entropy by default, scope of the probability
   stated; B16-K2 (scale crash inherited from `impl/b1`) — exact power-of-two prescale in B16. `kills/wave5_hunter/
   break_B16_randomized_seed.py` (updated by the hunter at 05:58 to pass `randomized=True`, Theorem 2 being opt-in) run
   unchanged against the live tree prints NOT reproduced (actual `0.88–0.98`, `eps_randomized 2.1–2.7`) and all scales run.
   The snapshot `scratch/math-swarm-2/wave5/probe/origtree/impl/` (05:39) still holds the pre-fix module.
4. **B1 defect (not fixed here):** `impl/b1.polar_187` still crashes outside `max|G| ∈ ≈[10⁻¹⁹, 10¹⁸]`; patch (3 lines, `impl/b1`
   is at 249): `k = exponent(max|G|)`, `G ← 2^−k G`, `ν ← 2^−k ν` before the estimates, and `info["nu"] = 2ᵏν`.
5. Not certified individually (not needed for the final certificate): the binary32 prefix and fp8 middle stages. The
   conditional per-stage route (§5) is diagnostics only. `N = 32768` was not run (one chain `≈ 15` min, a full table row `≈ 1` h
   on the shared 2-core machine).
6. Suggested registry follow-up (coordinator's call): fuse Theorem 2's probe passes into the last stage's epilogue, then report
   `eps_randomized` from `impl/b1` when a certificate is requested.

## Adversarial status (wave 5, coordinator)

`hunter-w5` re-attacked the final (05:58) rigorous path, including the binary32 Collatz–Wielandt sweeps, the transpose-free
skew bound and the Frobenius terms, with FTZ/DAZ genuinely enabled through MXCSR. **SURVIVED.** 0 violations of `eps_rigorous` or
the `σ(X̃)` / `σ(X₊)` enclosures against a binary64 SVD. Inputs:
- Hadamard matrices scaled into the subnormal range and by `2¹⁰⁰`;
- all-tie identities;
- Givens orthogonal matrices with subnormal entries;
- graded matrices with non-divisible shapes;
- half-rows at `2⁻¹²⁰`;
- rank-deficient inputs;
- 30k + 20k + 400 stage samples and 4k tiny full chains.

Minimum slacks: `eps_rigorous` 2.5 `u₃₂`, `σ(X₊)` 0.79 `u₃₂`. An earlier version that centred the enclosure on binary64 instead
of binary32 parameters was caught (3.5 `u₃₂` violation) and fixed before registration. The randomized path's seed attack (kill
B16-K1) and the scale crash (B16-K2) print "NOT reproduced".
