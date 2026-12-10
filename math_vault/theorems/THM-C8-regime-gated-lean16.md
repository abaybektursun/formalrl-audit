# THM-C8 — Up-only (`up16`) and regime-gated (`auto`) 16-bit saved state for the packed gated-bilinear backward

**Problem:** C8 (follow-up of THM-C6). **Worker:** `math-swarm-2-minimax-bilinear` (proofs, implementation and measurements by
the `c8-lean` sub-worker; adversarial pass by `hunter-w4`; review and registration by the coordinator).
**Drop-in:** `impl/c1_packed_gated_bilinear.py` (248 lines): `state_dtype ∈ {"f32", "bf187", "up16", "auto"}`, constant
`KAPPA_GATE = 1.5`, helpers `enc_up`/`dec_up`, `_d2`, `state_bytes`, `cache["gated"]`. **Gate 2:**
`verify/test_thm_c8_regime_gated_lean16.py` (19 tests, ≈ 10–13 s; C1 12 + C6 13 + C8 19 pass). Kills: `kills/KILL-C8-regime-gate.md`;
reproducers `kills/wave4_hunter/break_C8_K3.py`, `break_C8_K3b.py` (both now "NOT reproduced").

## Answer

* **`up16`** stores `ZG` exactly (binary32) and `ZU` as `rn_1_8_7(ZU − o)` with a per-column offset: `6H + ⌈H/8⌉/bucket` bytes
  per routed entry (−25 % vs C1-lean, −50 % vs conventional; worst case 24.90 % / 49.95 % at `N = 1024, E = 128`), `+0` GEMM
  FLOPs. `y, d̄, Ū, ū` are bit-identical to the f32 state; every other cotangent moves by at most **one extra relative
  `(u' + 3u₃₂)` rounding of `Z̄G` and `H`**, in every activation regime and with or without bias cancellation:
  **proven factor `1 + ρ = 1.2525` over the engine bound, `ρ = 0.252444`, independent of `d`.** The requested 1.1× is
  impossible (kill C8-K1; sharp constant in `[1.2125, 1.2525]`). Measured ratios to the f32 state are **not** bounded under
  column-structured `ȳ` (kill C8-K4): `w̄` up to 30× and `D̄` 3.4× (absolute `< 1.4u`); its other keys stay `≤ 1.26×`.
* **`auto`** (default) keeps `ZG` exact in a bucket iff some row's energy-weighted RMS `κ` of `φ'` or `φ` exceeds
  `KAPPA_GATE = 1.5`, otherwise stores the gate half as `rn(ZG − g)`; the up half always follows `up16`'s rule. Proven `≤` C6's
  guarantee (`1.502·B_eng`) on every key; measured: gates every C6-K3/C6-K4/hunter construction (`≤ 1.57×` on every key, asserted `≤ 2×`) and
  nothing on generic data (`4H + ⌈H/8⌉/bucket`: ≥ 49.9 % below C1-lean, 66.6 % below conventional). These measured ratios hold
  for the listed constructions (generic or row-skewed upstream gradients). Under column-structured `ȳ` (kill C8-K4) ungated
  `auto` reaches `ḡ` 19–66× (up to 289u), `Ḡ` 8.4×, `x̄` 2.2×, while staying within C8.3 (max `|Δ|/B_eng = 0.23`).

> **Wave-5 adversarial pass (kill C8-K4):** a white-box column-structured upstream gradient (`ȳ_t = s·D[:, J]`) on rows at the
> SiLU `φ'`-zero keeps `auto` ungated and breaks the *measured* `≤ 2×` claims (auto `ḡ` up to 66×/289u; auto and up16 `w̄` 30×,
> `D̄` 3.4×). Every **proven** bound holds entrywise on all 12 scan configurations (C8.1 attained to 0.99995 — sharp; full
> engine `|Δ| ≤ 0.11·B_eng` up16, `≤ 0.23·B_eng` auto). No forward-only gate can close it (section "Why no forward-only gate").

## Scheme

* **Up offset (`enc_up`):** `o_j = u_j` (C6's bias split) **only if** `|ZU_tj − u_j| ≤ |ZU_tj|` for every row `t` of the
  bucket's column `j`; otherwise `o_j = 0` (no split); 1 bit per (bucket, column); decode `ZÛ = dec(S) + o` (exact when `o = 0`).
  Hardware: per-column max-reduction in the K1 epilogue; encode after the decision (binary32 `ZU` transient per bucket, or a
  low plane plus a fix-up pass over the `o = 0` columns). The opposite rule ("no split only if better on every row") is defeated
  by one bias-carried row per column (kill C8-K3d); the plain C6 split by up-bias cancellation (kill C8-K3a).
* **Gate (`auto`):** per row `t` over its gate columns (`A = ZG − g`, the pre-bias accumulator), the K1 epilogue accumulates
  `q₀ = Σ(φ''A·zu)²`, `q₁ = Σ(φ'zu)²`, `q₂ = Σ(φ'A·zu)²`, `q₃ = Σ(φzu)²`; `ZG` is exact iff `∃t: q₀ > K²q₁ or q₂ > K²q₃`
  (`K = 1.5`). `w_t` and `‖ȳ_t‖` scale a row uniformly and cancel in each row's ratio (kill C8-K3b: a pooled bucket statistic
  missed 10 % bad rows with 1000× gradients). ≈ 24 FLOPs per gate scalar = `4.6·10⁻⁴` of training FLOPs at `H = 2880`
  (auto only); no data branch in the tile loop (source-scan test). `φ''`: SiLU `βs(1−s)(2 + v(1−2s))`, softcap `−(2/τ)tφ'`.

## Theorem C8.1 (PROVEN, exact)

With `ZG` exact and `ZÛ = ZU + δU`: `δZ̄U = 0`, `δZ̄G = wH̄⁰φ'(zg)δU`, `δH = φ(zg)δU` (exact identities), so
`δy = δd̄ = δŪ = δū = 0` (bit-identical; `array_equal` in both modes). **Offset lemma:** `e_U := |δU| ≤ (u' + 3u₃₂)|ZU| + 2⁻¹³⁴`
entrywise (`o = 0`: `u'|ZU|`; `o = u`: the rule gives `|ZU − u| ≤ |ZU|` and C6's lemma gives `(u' + 2u₃₂)|ZU − u| + u₃₂|ZU|`).
Hence `|δZ̄G| ≤ η|Z̄G|`, `|δH| ≤ η|H|` (`η = u' + 3u₃₂`) and linearly `|δḠ| ≤ η|Z̄G|ᵀ|X|`, `|δḡ| ≤ ηΣ_t|Z̄G_t|`,
`|δx̄_i| ≤ ηΣ_{row_t=i}|Z̄G_t||G|`, `|δw̄_t| ≤ ηΣ_j|H̄⁰||H|`, `|δD̄| ≤ η(|w||Ȳ⁰|)ᵀ|H|`. Interpretation: `up16` is exactly one extra
8-bit rounding of `Z̄G` and `H`; the engine already applies one to each (`rn(Z̄)` before K4/K5, `rn(H)` before K2 and `D̄`).

## Theorem C8.2 (PROVEN, first order in `u`)

`B_eng` = THM-C1's engine bound per channel (all terms `≥ 0`): `Z̄G` keys `|w||φ'|[|H̄⁰|ε_zU + c_pP|zu|]` + gate channel + K4/K5
casts (`ε_zU = c(|U||x| + |u|)`, `P = |Ȳ⁰||D| ≥ |H̄⁰|`, `c_p = 2u + u² + γ_p(1+u)²`); `w̄`: `Σ_j[|H̄⁰||f|ε_zU + c_pP|f||zu|]`;
`D̄`: `(|w||Ȳ⁰|)ᵀ[|f|ε_zU + c_D|f||zu|]`. **Lemma:** with `T = ε_zU + c*|zu|`, `c* ≥ m := 2u + u²`:
`e_U ≤ ρT`, `ρ = (u' + 3u₃₂)(1 + 1/(2m)) = 0.252444` (since `|ZU| ≤ |zu| + ε_zU`, `T ≥ 2m|zu|`, `ε_zU ≤ T`). Pairing each C8.1
term with its (up channel + backward cast) term of `B_eng` (`P ≥ |H̄⁰|`, `|H| = |f||zu|`): `B^{up16} ≤ B_eng + ρ(B^U + R^{min}) ≤
1.2525·B_eng` on `Ḡ, ḡ, x̄, w̄, D̄`, exactly `B_eng` on `y, d̄, Ū, ū`. Tested entrywise on binary32 engine data (`2^{±30}` dynamic
range, bias cancellation `zu ≈ 0`, coherent rows); both `|ZÛ − ZU| ≤ e_U` and `e_U ≤ ρT` are checked. **Sharpness (kill C8-K1):**
`d = 2`, `p = M = 1`, `G = g = u = 0`, `x, U, Ȳ, D` just below (1,8,7) midpoints, `acc_U = 2 + 2⁻⁷` a tie: f32 0.9716`B_eng`,
up16 1.2125`B_eng`. Against C6.2's `Z`-channel-only metric, up16 has `1 + θ ≤ 1.502`, the same as C6.

## Theorem C8.3 (`auto`, PROVEN)

Per entry: gate half `e ∈ {0, e_C6}`; up half `e ≤ max(e_C6, (u' + 2u₃₂)|ZU| + η)` (equal to `e_C6` on split columns). C6.1 is
monotone in `ε`, so `B_k(auto) ≤ B_k^{C6.1}(max(e_C6, e_rel))`, **`≤ 1.502·B_eng` on every key**, and `≤ 1.2525·B_eng` on gated
buckets. Strict componentwise dominance by C6.1 on every entry would require keeping the split on mixed columns — exactly the
carried-row attack (C8-K3d) — so robustness was chosen. Tested in fp64: `|Δ_k| ≤ B_k(e_auto)` on all keys.

## Gate constant (MODEL + MEASURED)

`K_d`, `K_f` = row-wise gradient-energy-weighted RMS amplifications of the stored-gate rounding into `φ'` (`Ḡ, ḡ, x̄`) and `φ`
(`w̄, D̄, Ū, ū`); under independent mean-zero rounding (Higham–Mary) `E‖δZ̄G_t^{gate}‖² = σ²K_{d,t}²‖Z̄G_t‖²` (likewise `K_f`).
`K = 1.5`: an ungated row's gate state adds at most 1.5× the perturbation up16 already accepts (total state RMS `≤ 1.04u'`).
Using `A = ZG − g` leaves bias-carried offsets ungated (tested: SiLU bias +6, softcap +3). Calibration (128 coherent cases):
every bf187 error `≥ 2u` has `K ≥ 3.7`; pooled `K ≤ 1.5` ⇒ bf187 `≤ 1.29u`, ratio `≤ 2.19` (only `w̄` above 2); C6-K3 points
`K = 5.85…390`; generic per-row maxima `≤ 1.24` (SiLU `β ∈ {1, 1.3, 1.702}`, softcap `τ = 1.7`; `H ∈ {1024, 2880, 4096}`): 1.2×
margin. The pointwise rule "fraction with `κ_φ' > 8`" misses softcap `z/τ ≈ 3`, `τ = 0.1` and SiLU `v = −6` (kill C8-K2); a bucket
max of pointwise `κ_φ'` gates all generic SiLU (loses the cut).

## Measured (relative L2 vs the binary64 drop-in; ratio to the f32-state engine)

* C6-K3: SiLU `φ' = 0`: bf187 `Ḡ` 4.37× | up16/auto 1.00×; softcap `z/τ ≈ 3`: bf187 `Ḡ` 2.83×, `ḡ` 3.47× | `≤ 1.04×`; `τ = 0.1`:
  bf187 3.13× / 3.92× | 1.00×. C6-K4 (coherent SiLU `v = −6`): bf187 2.6–4.5× on every key | up16/auto `≤ 1.03×`.
* Hunter wave-4 constructions (regression tests assert `≤ 2×` on every key; bf187 `> 2×` on all). The carried-row residual
  (a no-split column gives the bias-carried row relative error `u'` where the f32 state is near-exact — the C6-K1/K2 class) is
  capped near 1.4–1.6× by the backward floors unless `Ȳ` and `D` are also coherent; the hunter's re-attack with coherent
  `rn(u_j)` rounding across all rows and random or column-coherent `ȳ` reached 1.19× (survived). A per-entry offset flag in a
  mantissa bit ((1,8,6) storage) would fix carried rows but doubles the rounding on every other entry — not adopted.

| case | up16 / auto (worst key) | earlier versions |
|---|---|---|
| up-bias cancellation `U = 4c + noise`, `u = −4` | 1.00 / 1.00 | 7.6× (split up half, C8-K3a) |
| same + one carried row per column (`d = 128`, 64 rows/bucket) | `≤ 1.57` (`w̄`, 2.0u vs f32 1.27u; others `≤ 1.06`) | 7.1–7.26× (opposite offset rule, C8-K3d) |
| 10 % rows at `φ'`-zero, `ȳ × 1000` | `≤ 1.47` (`w̄`; `Ḡ` 1.06, `ḡ` 1.05) | auto 4.4× (pooled gate, C8-K3b) |
| 30 % rows at `φ'`-zero, `ȳ × 1000` | `≤ 1.24` | auto 5.1× |
| softcap `z ≈ 5`, 20 % rows | `≤ 1.5` (asserted) | auto 2.2–2.8× |

* Generic, 24 seeds (`H = 1024`, `E = 16`): auto gated 0/48 buckets; up16 vs always-split: medians and p90 identical on every key
  (`w̄` median 1.08/1.11 SiLU/softcap, p90 1.27/1.25, max 1.36/1.74; others `≤ 1.14`; `Ū = ū` 1.00); auto max `w̄` 1.50/1.86,
  others `≤ 1.23`.
* Production (one touched expert, 24 entries; the f32 `w̄` is itself ≈ 2u): `H = 2880, E = 32` SiLU and `H = 4096, E = 128` softcap —
  auto gates nothing; up16 `≤ 2×` on every key and `< 2u` (or `≤ 1.5×` where f32 is above `2u`); `w̄` at `H = 2880` 2.90u (1.26×).

## Gate 3 — saved state (GB; conventional 12H / C1-lean 8H / up16 6H / auto-ungated 4H per routed entry; up16/auto add `E_touched·⌈H/8⌉ ≤ 64 KiB`)

| H | K | N = 1024 | N = 32768 |
|---|---|---|---|
| 2880 | 2 | 0.0708 / 0.0472 / 0.0354 / 0.0236 | 2.265 / 1.510 / 1.132 / 0.755 |
| 2880 | 4 | 0.1416 / 0.0944 / 0.0708 / 0.0472 | 4.530 / 3.020 / 2.265 / 1.510 |
| 2880 | 8 | 0.2831 / 0.1887 / 0.1416 / 0.0944 | 9.060 / 6.040 / 4.530 / 3.020 |
| 4096 | 2 | 0.1007 / 0.0671 / 0.0503 / 0.0336 | 3.221 / 2.147 / 1.611 / 1.074 |
| 4096 | 4 | 0.2013 / 0.1342 / 0.1007 / 0.0671 | 6.442 / 4.295 / 3.221 / 2.147 |
| 4096 | 8 | 0.4027 / 0.2684 / 0.2013 / 0.1342 | 12.885 / 8.590 / 6.442 / 4.295 |

auto lies between the last two columns (`4H + 2H·` gated-entry fraction). GEMM FLOPs `+0` in every mode; gate `+4.6·10⁻⁴` (auto
only) ⇒ **zero regression at N = 1024**. `state_bytes` matches the formula for all modes; the recompute planner uses up16 row bytes
for auto (conservative).

## Guard (copy-paste)

Default `state_dtype="auto"` (`KAPPA_GATE = 1.5`). The guarantee is **bound-level, in every mode and for every upstream
gradient**: `up16` = C8.1 — exactly one extra 8-bit rounding of `Z̄G` and `H` (`|δZ̄G| ≤ η|Z̄G|`, `|δH| ≤ η|H|`,
`|δw̄_t| ≤ ηΣ_j|H̄⁰_{tj}||H_{tj}|`, `|δD̄| ≤ η(|w||Ȳ⁰|)ᵀ|H|`, `|δḡ| ≤ ηΣ_t|Z̄G_t|`, `|δḠ| ≤ η|Z̄G|ᵀ|X|`, `η = u' + 3u₃₂`; `y, d̄, Ū, ū`
bit-identical), hence `≤ 1.2525·B_eng`; `auto` = C8.3, `≤` C6.1 at `max(e_C6, e_rel)`, hence `≤ 1.502·B_eng`. Ratios measured
against the f32-state error are **not** guarantees for any 16-bit state: a white-box `ȳ_t = s·D_r e_J` concentrates `H̄⁰_t` on a
few columns whose coherent pre-activations make the f32 engine's own error ≈ `√d` below `ε_z`, while the 8-bit state rounding can
sit at a (1,8,7) midpoint (kill C8-K4). Use `"up16"` when bias and weight gradients of `φ'`-zero gate columns must stay at
f32-state accuracy under adversarial or column-structured `ȳ` (its `Ḡ, ḡ, x̄, Ū, ū` stayed `≤ 1.26×` in every C8-K4 construction;
`w̄`, `D̄` up to 30× / 3.4× but absolute `< 1.4u`, inside C8.1). Use `"f32"` when a measured `≤ 2×` of the binary32-state error is
needed on every key under arbitrary upstream gradients, or for pure-bf16 pipelines needing binary32-accurate `w̄`/bias gradients
(C6-K1) — no 16-bit state guarantees it. Prefer `auto`/`up16` over `bf187`: `bf187` carries C8-K3a and C6-K4.

## Why no forward-only gate closes C8-K4 (argument + MEASURED)

Gated `auto` is bitwise `up16`, and `up16` itself fails the measured 2× on C8-K4 (`w̄`, `D̄`): that residual sits in the 16-bit
up half shared by every 16-bit mode. For the gate half, a row's backward error is `Σ_j h_j²a_j²` (`a_j = φ''A·zu`, the 16-bit
rounding channel) against the f32 floor `Σ_j h_j²b_j²` (`b_j = φ'zu`), with weights `h_j = |H̄⁰_{tj}|` from `ȳ`, which the K1
epilogue never sees. The shipped statistic assumes `h ≡ 1`; its supremum over `h` is `max_j a_j²/b_j²` = pointwise `κ_φ'²`,
unbounded near every SiLU `φ'`-zero, so a gate on it fires on every generic bucket. Statistics between sum and max (column max,
power means) have an extreme-value tail that grows with bucket size (the column max calibrated at 18.9 reaches 24.6 on one generic
`H = 2880`, 1024-row bucket), and a spread attack over `k` columns evades them (`k = 8`: auto `ḡ` 9.95×). Whether a large
`a_j/b_j` costs more than 2× also depends on the coherence of `Σ_k x_kG_{jk}`, which needs `|G||x|` (a second absolute-value K1
GEMM, +100 % FLOPs) or `H̄⁰` (backward only). Footnote for C8.2: for binary64 inputs the (1,8,7) cast double-rounds through
binary32, so the cast unit is `u + u₃₂(1+u)`; `c` assumes binary32 inputs and is off by a relative `1.5·10⁻⁵` (immaterial).

## Status

PROVEN: C8.1 (exact), C8.2 (`1.2525`, first order), C8.3 (`auto ≤` C6.1 at `max(e_C6, e_rel)`, `≤ 1.502·B_eng`). MEASURED: the gate
calibration and every ratio. **Adversarial status:** proven bounds SURVIVE kill C8-K4 (`kills/wave5_hunter/break_C8_K3c.py`;
checked entrywise on 12 configurations — `d ∈ {1024, 2880}`, `s ∈ {100, 1000}`, seeds 0–2, 1 or 13 bad rows, non-identical rows;
state channel: C8.1 attained to 0.99995, auto `≤ 0.98` of C6.1; full engine `|Δ| ≤ 0.11·B_eng` up16, `≤ 0.23·B_eng` auto; regression
test `test_c8k4_column_structured_ybar_proven_bounds_hold_measured_2x_does_not`). The measured `≤ 2×` statements are BROKEN under
column-structured upstream gradients (auto `ḡ` 66×, `Ḡ` 8.4×, `x̄` 2.2×; auto and up16 `w̄` 30×, `D̄` 3.4×); the wave-4
constructions still pass at `≤ 1.57×` (`break_C8_K3.py`, `break_C8_K3b.py`: "NOT reproduced").
