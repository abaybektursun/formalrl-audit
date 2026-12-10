# THM-C6 — Lean16 saved state: (1,8,7)-stored bias-split pre-activations with a proven componentwise gradient bound

**Problem:** C6 (follow-up of THM-C1). **Worker:** `math-swarm-2-minimax-bilinear` (proof, implementation and measurements by
the `lean16-c6` sub-worker; reviewed and registered by the coordinator).
**Drop-in:** `impl/c1_packed_gated_bilinear.py`, flag `state_dtype="f32" | "bf187"` (default `"f32"`; 217 lines; C1's 12
tests unchanged and passing). **Gate 2:** `verify/test_thm_c6_lean16_saved_state.py` (13 tests, ≈ 11 s; with C1's file 25
tests in ≈ 15 s). Kills: `kills/KILL-C6-lean16.md`.

## Answer

Storing the C1 `lean` saved state in 16 bits **halves the saved bytes at zero GEMM FLOPs** (66.7 % below the
conventional `[N, 2M] + [N, M]` state, 50 % below C1-lean, at every `N, E, K, H`), and every cotangent's componentwise
bound grows by a factor **≤ 1.502** (proved), provided the bias is split off before rounding. Measured: 1.05–1.54× the
binary32-state engine error on generic data (all ten cotangent keys, gate and up halves separately). **The 2× statement
is proven only at the bound level** (`B_k(ε) ≤ θB_k(ε_z)`); the *measured* error-vs-error ratio exceeds 2× in three
regimes: (a) pure-bf16 operands (`w̄`, `[ḡ; ū]` lose binary32 accuracy; still `< 2u`), (b) a bias-carried gate offset
without the bias split (fixed by the shipped split), (c) a sign-coherent gate offset in `Gx` with `κ_φ' ≫ 1` — on `Ḡ`, `ḡ`
only (SiLU near the zero of `φ'`: 4.4–12.8×; softcap with `z/τ ≈ 3`: 2.8–3.5×, above `2u`).

## Scheme

* Save `S = rn_1_8_7(Z − b_r)` as `uint16`, `b_r = [g_r; u_r]` (**bias split**; on hardware the K1 epilogue stores `rn(acc)`
  before adding the bias). The backward uses `Ẑ = fl₃₂(dec(S) + b_r)` (a shift and one binary32 add per scalar in the K3
  prologue). The forward and `y` use the binary32 `Z`, so **`y` and `d̄` are bit-identical** to the f32 state.
* Hardware K3 writes `rn(Z̄)` in place into the 16-bit buffer (K4/K5 consume `rn(Z̄)` in engine mode anyway); `[ḡ; ū]` column
  sums are fused into the K3 epilogue on the unrounded binary32 `Z̄` (zero transient). `plan_recompute` uses 2-byte rows.

## Perturbation (PROVEN)

`|Ẑ − Z| ≤ ε := (u' + 2u₃₂)|Z − b| + u₃₂|Z| + 2⁻¹³⁴` (`u' = 1/257`, `u₃₂ = 2⁻²⁴`). *Proof.* `a = fl(Z − b) = (Z−b)(1+δ₁)`,
`q = rn(a) = a(1+δ₂)`, `Ẑ = (q + b)(1+δ₃)`, so `Ẑ − Z = (q − (Z − b)) + δ₃(q + b)` with `|δ₁|, |δ₃| ≤ u₃₂`, `|δ₂| ≤ u'`
(`2⁻¹³⁴` covers subnormals; assumes `|Z − b| < 3.39·10³⁸`). ∎

## Constants (80-digit mpmath; grid-checked in the tests)

SiLU (`v = βz`, `s = σ(v)`): `φ' = s(1 + v(1−s))`, `L₁ = sup|φ'| = 1.0998393201` (at `v = 2.39936`);
`φ'' = βs(1−s)(2 + v(1−2s))`, **`L₂ = β/2` exactly** (at `v = 0`, since `s(1−s) ≤ 1/4` and `v(1−2s) ≤ 0`);
`L₃ = sup|φ'''| = 0.308181515796β²` (at `v = ±1.03196`). Softcap `τ tanh(z/τ)` (`t = tanh(z/τ)`): `L₁ = 1`,
`L₂ = 4/(3√3τ) = 0.7698004/τ` (at `t = 1/√3`), `L₃ = 2/τ²` (`φ''' = −(2/τ²)(1−t²)(1−3t²)`).

## Theorem C6.1 (PROVEN, componentwise, every cotangent)

For any `|Ẑ − Z| ≤ ε = [e_G | e_U]` and exact backward arithmetic, per routed entry `t` and column `j` (`f, φ', φ''` at `zg`;
`H̄⁰ = Ȳ⁰D_r` does not depend on the state):
`α_f = e_G·min(L₁, |φ'| + L₂e_G) ≥ |Δφ|`, `α_d = e_G·min(L₂, |φ''| + L₃e_G) ≥ |Δφ'|`,
`α_H = α_f(|zu| + e_U) + |f|e_U ≥ |ΔH|`, `α_G = α_d(|zu| + e_U) + |φ'|e_U ≥ |Δ(φ'·zu)|`,
`β_t = |w_t||H̄⁰_t| ⊙ [α_G | α_f] ≥ |ΔZ̄_t|`, and

`|Δw̄_t| ≤ Σ_j|H̄⁰_{tj}|α_{H,tj}`, `|ΔD̄_r| ≤ (|w| ⊙ |Ȳ⁰|)ᵀα_H`, `|Δ[ḡ_r; ū_r]| ≤ Σ_{t∈r}β_t`, `|Δ[Ḡ_r; Ū_r]| ≤ βᵀ|X_r|`,
`|Δx̄_i| ≤ Σ_{row_t = i} β_t|GU_{op_t}|`, `Δd̄ = 0`, `Δy = 0`.

*Proof.* Mean value theorem with `|φ'(ξ)| ≤ min(L₁, |φ'(z)| + L₂|ξ − z|)` (likewise for `φ''`); split
`ΔH = (f̂ − f)ẑu + f(ẑu − zu)`, `|ẑu| ≤ |zu| + e_U`; every cotangent is linear in `(Z̄, H)` with state-independent
coefficients `(H̄⁰, w, Ȳ, X, GU)`. ∎

Componentwise *relative* accuracy fails (first order) where `κ_φ = |zφ'/φ|` or `κ_φ' = |zφ''/φ'|` is large: SiLU
`κ_φ ≈ |v|` as `v → −∞`, `κ_φ'` unbounded at the zero of `φ'` (`v = −1.2784645`); softcap `κ_φ' = 2|w|tanh|w|` in
saturation. The absolute errors there stay `≤ L₂u'|z||zu|`. For SiLU the failures are confined to `v < 0`: `max_{v>0} v(1−σ(v)) = W(1/e) = 0.27846`, so `κ_φ ≤ 1.2785` for `v ≥ 0` (large positive outliers are benign).

## Theorem C6.2 (PROVEN — within 2× of the engine bound)

With THM-C1's engine pre-activation bound `ε_z = c(|W||x| + |b|)`, `c = 2u + u² + γ_{d+1}(1+u)²`: componentwise
`ε ≤ θε_z` with **`θ = (u' + 3.01u₃₂)(1 + c)/c ≤ 0.50101`**. Each bound `B_k` of C6.1 is monotone and θ-subhomogeneous
(every `α` is `ε(a + bε)` with `a, b ≥ 0`, or a min of such), so `B_k(ε) ≤ θB_k(ε_z)`. `B_k(ε_z)` bounds the `Z`-channel
part of the f32-state engine error and the backward-rounding channel moves only at `O(u²)`, so any componentwise engine
bound `B_eng = B_k(ε_z) + R_k` becomes **`≤ 1.502·B_eng` for every cotangent** (factor exactly 1 for `y`, `d̄`).
Formal edge: with the subnormal term, `ε ≤ θε_z + 2⁻¹³⁴`, and `ε ≤ θε_z` whenever `|W||x| + |b| ≥ 2⁻¹²⁶/θ` (C6.1 is
unconditional). Without the
bias split `ε` would contain `u'|b|`, which is unbounded relative to the engine bound (kill C6-K2).

## Measured (relative L2 vs the binary64 drop-in; f32-state engine / bf187)

* Production widths (`N = 6`, `K = 4`, 2 touched experts): `H = 2880, E = 32`, SiLU: `x̄` 1.063u / 1.168u, `w̄` 0.934 / 1.316,
  `[Ḡ; Ū]` 1.063 / 1.159, `[ḡ; ū]` 0.891 / 1.003, `D̄` 1.005 / 1.153; `H = 4096, E = 128`, softcap: 1.138 / 1.205,
  1.113 / 1.228, 1.091 / 1.152, 0.872 / 0.953, 1.056 / 1.162. Ratio 1.05–1.41 (asserted ≤ 2× and `< 2u`); saved bytes exactly
  halved.
* Gate/up halves separately (generic production data): `H = 2880` SiLU `Ḡ` 1.096u → 1.188u, `Ū` 1.025 → 1.126, `ḡ`
  0.936 → 1.040, `ū` 0.841 → 0.961; `H = 4096` softcap `Ḡ` 1.105 → 1.185, `Ū` 1.075 → 1.116, `ḡ` 0.885 → 0.991, `ū`
  0.857 → 0.910 (the packed `[Ḡ; Ū]` metric of the first version hid the gate half; the suite now reports all ten keys).
* Seed sweep (24 runs, `H = 1024`): max ratio 1.54 (`w̄`); all other cotangents ≤ 1.23.
* **Regime (c), measured failure of the error-vs-error 2×** (kill C6-K3; hunter construction `x = c + noise`,
  `G_j = z*c + spread`, bias 0): SiLU near `v = −1.27846` — `Ḡ`, `ḡ` 21.9u → 95.6u (4.4×, `d = 256`), 22.5u → 286.7u (12.8×,
  `H = 2880`; the f32 state already exceeds THM-C1's measured `2u` here); softcap `z/τ ≈ 3` — `Ḡ` 1.03u → 2.91u (2.8×),
  `ḡ` 0.82u → 2.83u (3.5×). `x̄, Ū, ū, D̄, w̄` stay at 1.00–1.02×; C6.1 holds (`max|Δ|/B = 0.04–0.71`), C6.2 holds.
  Mechanism: `φ'(rn z)` has relative error `≈ κ_φ'u'` (`κ_φ' = |zφ''/φ'|`), while the engine's actual `Z` error is
  `≈ √d` below `ε_z` when the dot-product terms share a sign.
* State term alone (fp64 run; `d = 70`, `M = 150`, bucket > `BM`, empty bucket, repeated routes, `w = 0`): relative L2
  0.37–0.61u; `max|Δ|/B_k = 0.12–0.54` (bound tight within 2–8×). Softcap saturation `τ = 0.1`: ratio 1.00–1.04.

* **Regime (d), kill C6-K4 (wave 4):** coherent SiLU gate pre-activations at `v ≈ −6` break the measured 2× on **every**
  key (`x̄` 2.98, `w̄` 2.62, `Ḡ` 3.15, `Ū` 3.25, `ḡ` 3.99, `ū` 4.35, `D̄` 4.45; up to 3.3u), through `κ_φ ≈ 5` in `φ` (so even
  `Ū`, `ū` move, since `Z̄U = wH̄⁰φ(zg)`). Generic-data `w̄` can reach 2.01× (0.86u). The bound-level C6.2 still holds.
  THM-C8's up-only / gated state removes regimes (c) and (d).

* **Up-bias cancellation (kill C8-K3a, wave 4):** the bias split itself fails for the up half when `u` cancels a shared
  activation direction (`U_j = 4c + noise`, `u = −4`, `zu = O(0.3)`: `w̄` 7.6×, `Ḡ, ḡ, D̄` 7.2×). THM-C8's per-column offset
  choice fixes it; prefer `state_dtype="auto"` (THM-C8) over `"bf187"`.

## Gate 3 — saved state (GB; `nnz = N·K`; independent of `E`; bytes per routed entry: conventional `12M`, C1-lean `8M`, lean16 `4M`)

| H | K | conventional / lean / lean16 at N = 1024 | at N = 32768 |
|---|---|---|---|
| 2880 | 2 | 0.0708 / 0.0472 / 0.0236 | 2.265 / 1.510 / 0.755 |
| 2880 | 4 | 0.1416 / 0.0944 / 0.0472 | 4.530 / 3.020 / 1.510 |
| 2880 | 8 | 0.2831 / 0.1887 / 0.0944 | 9.060 / 6.040 / 3.020 |
| 4096 | 2 | 0.1007 / 0.0671 / 0.0336 | 3.221 / 2.147 / 1.074 |
| 4096 | 4 | 0.2013 / 0.1342 / 0.0671 | 6.442 / 4.295 / 2.147 |
| 4096 | 8 | 0.4027 / 0.2684 / 0.1342 | 12.885 / 8.590 / 4.295 |

GEMM FLOPs `+0`; `+2M` binary32 adds per entry in the backward (`1/(6H)` = `5.8·10⁻⁵` at `H = 2880`); forward `+0` on
hardware ⇒ **zero regression at N = 1024**. Combined with C1's subset recompute at `θ_rec = 0.45` (+10 % FLOPs): 81.7 %
below conventional. Wire unchanged (state is local).

## Prior art and practice (`notes/math-swarm-2/literature_wave3.md` §C6)

bf16 storage of SwiGLU inputs is the mainstream default (COAT, ICLR'25, arXiv:2410.19313, Table 1 baseline; AGoQ's
Megatron baseline); DeepSeek-V3 caches them in FP8 with 1×128 tile scales and recomputes the output in the backward. AGoQ
(arXiv:2605.00539) gives only a first-order `Δ` for `z = x·y·σ(y)` (matching `α_f`, `α_d` at first order) and finds that
caching `σ` is worse than recomputing it — what lean/lean16 do. No rigorous componentwise bound was found: C6.1/C6.2 are new.
SwiGLU pre-activations develop late-training outliers (Smooth-SwiGLU, arXiv:2409.12517); the bounds here are relative to
`|Z − b|` and assume no `‖Z‖_∞ = O(1)`. (1,8,7) has binary32's exponent range, so outliers only overflow at
`|Z − b| ≥ 3.39·10³⁸`; the outlier risk belongs to block-scaled FP8/E2M1 state, not to lean16.

## Guard (copy-paste)

Use `state_dtype="bf187"` by default for training with binary32 activations/weights; keep `"f32"` (or C1 lean) when
(i) the pipeline is pure bf16 *and* router-weight or bias gradients must be binary32-accurate (kill C6-K1), or (ii) gate
pre-activations cluster near the zero of `φ'` (SiLU `v ≈ −1.28`) or saturate (softcap `|z/τ| ≳ 2`) (kill C6-K3).
Follow-up idea (not shipped): an up-only lean16 (`ZG` in binary32, `rn(ZU − u)` in 16 bits) — 25 % below lean, 50 % below
conventional — removes regime (c), since `Ḡ`, `Ū`, `ū` depend on `ZU` only linearly.
