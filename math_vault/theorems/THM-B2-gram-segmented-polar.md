# THM-B2 — Gram-space polar factor on a (1,8,7) / binary32 engine: exact horizon of the 2-contraction scheme, shifted centred segments, and dispatch

**Problem:** B2. **Worker:** `math-swarm-2-minimax-bilinear` (final-contraction theorems, lower bound and shifted
segments by the `prec-b2` sub-worker; Gram algebra, defect lower bound, schedules and centred recursion by `mm-b2`;
adversarial inputs by `hunter-w2`; drop-in, dispatch and integration by the coordinator).
**Drop-in (Gate 4):** `impl/b2_gram_segmented_polar.py` (168 lines): `gram_polar(X, κ, scheme)`, `polar_dispatch(X, κ, ε)`.
**Gate 2:** `verify/test_thm_b2_gram_segmented_polar.py` (32 tests, ≈ 8 s). Libraries `verify/b2_prec.py`,
`verify/b2_gram.py`, `verify/b2_segments.py` (+ `b2_stage_cache.json`). **Tables:** `benchmarks/b2_gram/`
(`prec_*` by `prec_tables.py`, `prec_run_tik.py`, `prec_lb_*.py`; `mm_*` by `mm_build_b2_*.py`).
Kills: `kills/KILL-B2-gram-horizon.md` (B2-K1…K3).

## Answer

The two-contraction Gram scheme (`A₀ = X₀X₀ᵀ`, `W_T = w(A₀)` in `m×m` space, `Q = W_TX₀`) is limited by its **final
contraction**: rounding `W ≈ A₀^{−1/2}` costs `Θ(uκ)` (proved both ways), so it is usable only to `κ ≈ 15` at
orthogonality 0.05 — no polynomial, basis or scaling inside the Gram iteration can change this. The `m×m` work must be
binary32 (in the engine, *no* Gram method works beyond `κ ≈ 3.7`). Two cheap fixes lift the horizon to `κ ≥ 2¹²`:
**Tikhonov-shifted segments** (`W ≈ (A + μI)^{−1/2}`, `μ = 1/G²`, caps `‖W‖` at `G* ≈ 212`) and **centred contraction**
(`X⁺ = w₀X̃ + mm(W − w₀I, X̃)`), whose rounding is *multiplicative*. With 4–6 rectangular contractions this beats the
rectangular chain (THM-B1) by 1.3–2.6× in FLOPs at `n = 4m` and by 2.7–4× in wire volume.

## 1. Exact algebra (`mm-b2`, PROVEN)

**Prop A.** For the recursions R1 (`W⁺ = HW`, `A⁺ = HAH`) and R2 (`A⁺ = W⁺A₀W⁺ᵀ`) with `H = h_t(A_t)`: `W_t = ψ_t(A₀)`,
`A_t = φ_t(A₀)` with `φ_t(a) = f_t(√a)²`, `ψ_t(a) = f_t(√a)/√a`, so `QQᵀ = f(√A₀)²` and the singular values of `Q` are
exactly `f(σ_i)`. (Direct Chebyshev evaluation of `w` needs `(5^T−1)/2` products: dropped.)

**Thm G1 (exact split).** For the computed Gram `Â₀ = A₀ + D` and any `Ŵ`, with `e_G = ‖ŴÂ₀Ŵᵀ − I‖`,
`θ = ‖Â₀^{−1/2}DÂ₀^{−1/2}‖`: `θ(1 − e_G) − e_G ≤ ‖ŴA₀Ŵᵀ − I‖ ≤ e_G + (1 + e_G)θ`.

**Thm G2 (lower bound for ANY Gram-space algorithm).** If the algorithm sees only some `Â₀` with `‖Â₀ − A₀‖ ≤ u_in‖A₀‖`
and `x = u_inκ² ≤ 1`, every output has worst-case error `≥ x/(1 + x)` (two admissible Grams `A₀ ± u_in v vᵀ`,
`v = v_min`), so `κ_max ≤ √(ε/((1 − ε)u_in))`: **engine `m×m` arithmetic (`u_in = 2⁻⁸`): `κ_max(0.05) ≤ 3.67`**; binary32:
measured horizon 353 at 0.05 (R2), lower-bound 940.

## 2. The final contraction (`prec-b2`, PROVEN)

**Thm P1 (upper).** If `WXXᵀWᵀ = I`, `Q̂ = mm(W, X)`, `ω_W = ‖rn(W) − W‖/(u‖W‖)`, `ω_X` likewise:
`|σ_i(Q̂) − 1| ≤ η = κ[(1 + ω_Wu)(1 + ω_Xu)(1 + mγ_n) − 1] = (ω_W + ω_X)uκ + O(u²κ + mnu₃₂κ)`. In the Gram-consistent
case (`W` built from the Gram of `X̃ = rn(X)`) `ω_X = 0`. Measured `err/(uκ) ∈ [0.20, 1.07]`, independent of `m`.

**Thm P1-LB (lower; exhaustive with exact rationals).** For `X₀ = [I_{m/2} ⊗ S, 0]`, `S = [[a, b], [b, a]]` (`a > b > 0` in
(1,8,7)), the class `C = {I ⊗ [[x, y], [y, x]]}` is closed under every IEEE operation without FMA contraction, so **every**
Gram method's `W_T ∈ C` whatever its polynomial, basis, scaling or `m×m` precision; an error `≤ 1/2` confines `(x, −y)` to an
explicit box, giving a computable lower bound `L*(a, b)`. Over all (1,8,7) `a ∈ [1, 2)`, `b ∈ [a/3, a)`: any such method has
error `≥ 0.84uκ`; **`κ_max(0.05) < 15.0`, `κ_max(10⁻²) < 3.67`, `κ_max(2⁻⁸) < 2.0`**. The factor 2 in `2ω_Wuκ` is sharp.

**Ozaki split of W (3 rectangular products):** removes the `uκ` term but exposes the binary32 Gram term `≈ κ²u₃₂√n`
(the claim "`O(u²κ + u)`" is refuted): measured horizons `2⁸ / 2⁷ / 2⁶` for `0.05 / 10⁻² / 2⁻⁸`.

## 3. Shifted, centred segments

**Lemma S' (segment certificate, PROVEN).** For `X̃` with `σ ∈ [l, τ]`, `Â = mm(X̃, X̃ᵀ) = Ã + F_A`, `Ŵ = cP(Â + μI) + E_iter`
with chain residual `e`, and contraction `X⁺ = w₀X̃ + mm(Ŵ − w₀I, X̃)` (or its 2-slice split), with
`g_μ(x) = cx/√(x² + μ)`: `σ_i(X⁺) ∈ g_μ(σ_i(X̃))·[(1 − e)(1 − γ) − φ, (1 + e)(1 + γ) + φ]`,
`γ = 0.986‖F_A‖/(l² + μ)` (Prop T, via `B^{−1/2} = (2/π)∫₀^∞(B + t²)^{−1}dt`), `φ = (ε_W + ‖E_c‖)/H_min + ‖F_c‖/g_μ(l)`,
`‖E_c‖ ≤ ω_Wu‖Ŵ − w₀I‖` (`ω₂u²` for the split). The contraction rounding enters as `(I + E_cW'^{−1})W'X̃` — a
**multiplicative** perturbation of every singular value by `≤ ωu(G_eff − 1)/2` — which is why small singular values survive.

**Thm P2b (PROVEN in the first-order model M; MEASURED in the engine).** (i) Errors do not accumulate as `Suκ^{1/S}`
(refuted): earlier segments only lower the certified ratio, and the final error is `≈ ωu(1/r_{S−1} − 1) +
2‖F_A‖/r²_{S−1} + 2e`. (ii) The segment map `R_G(r)` is nondecreasing in `r`, so (THM-B1 Thm 1 induction) the **greedy
shift schedule is optimal** among shifted schedules with `S` segments; per-segment optimum `φ* = √2 − 1` at
`G* = 0.83/(ωu) ≈ 212/ω`, net gain `≈ 88/ω` per segment. (iii) Closed forms: `S = 1` centred `ε ≈ ωu(κ − 1) + 2κ²f`;
`S = 2`: `ε ≈ ω²u²(κ − 1) + 2ωuκ²f`. Conservative model horizons `log₂κ_max` (`ω = 1`, `f = 0.5u₃₂√n`, `N = 1024 → 32768`):

| scheme (rect. contractions) | ε = 0.05 | 10⁻² | 2⁻⁸ |
|---|---|---|---|
| G1-plain (2) | 3.5 | 1.25 | 0 |
| T1-oza (3) | 7.75 → 6.5 | 6.5 → 5.25 | 5.75 → 4.5 |
| **T2-cen (4)** | 10.0 → 9.75 | 8.0 → 7.75 | 7.25 → 7.0 |
| **T2-oza (5)** | 13.25 → 12.25 | 12.5 → 11.25 | 11.75 → 10.5 |
| **T3-cen (6)** | 14.0 → 13.75 | 13.25 → 13.0 | 13.0 → 12.5 |

**Prop C (exact certifiability of one Gram segment; PROVEN both directions, `prec-b2`).** With `X̃ = rn(X)`,
`‖E_X‖ ≤ ω_Xuτ`, applied operator `W' = W + E`, `‖E‖ ≤ ω_Wu‖W − w₀I‖`, `W = f(X̃X̃ᵀ)` with eigenvalues in `[H_min, H_max]`:
(a) if `ρ_s > ω_Xu` (segments `s ≥ 2`; for `s = 1` the input is `rn(X₀)` itself) and `β := ω_Wu‖W − w₀I‖/H_min < 1`, then
`σ_i(W'X̃) ≥ (1 − β)σ_i(WX̃)` (since `W'X̃ = (I + EW⁻¹)WX̃`); (b) if `β ≥ 1`, `E = −H_min vvᵀ` is admissible and the output is
singular; if `ρ_s ≤ ω_Xu`, an aligned `E_X` makes `X̃` singular. (c) `β = ω_Wuκ(W)` (plain) or `ω_Wu(κ(W) − 1)/2` (centred);
for ANY unshifted segment `κ(W) = 1/ρ_s` whatever its gain, so plain needs `ρ_s > ω_Wu`, centred `ρ_s ≳ ω_Wu/2` (compare
`S_H`: `ρ > 4ωu`, `S_R`: `ρ > 2.45υ`, THM-B1); a **shifted** segment has `κ(W) ≤ G` and is certifiable for any `ρ₁` when
`ω_WuG < 2` (centred). The error that kills certification lives in the TOP direction (where `W` has gain `H_min`).
*Measured self-correction law* (engine, `m ∈ {32, 128, 256}`, `n = 8m`, `κ ≤ 256`, adaptive chains on certified
intervals): `δ₁/(uκ) = 0.20–1.03`, `δ₂/(uδ₁) = 0.38–0.70`, `δ₃ = 2.8–3.6·10⁻⁶ ≈ 0.2u²` independent of `κ` and `m`; unshifted
plans fail exactly at the Prop C threshold (`κ = 256` at `m ≥ 128`, `κ = 1024` always); a shifted first segment (`G = 64`)
certifies `≤ 10⁻⁴` at `κ = 1024` with 5–6 rectangular products (`m = 256`, `n = 2048`: 2.49 GFLOP vs 4.00 for the rectangular
chain, −38 %). The a-posteriori certificate (actual `‖Δ_W‖`, `‖F_A‖`, `‖E_X‖`, `‖F_c‖`) is within 1.0–2.2× of the measured
error; the a-priori one with `ω = √m` is far more conservative (plain first segment `κ < 45 / 23 / 16` at `m = 32/128/256`).
Code: `verify/b2_steer.py`, `benchmarks/b2_gram/prec_run_steer.py` → `prec_steer_*.json`.

**Centring is mandatory** (`mm-b2`, measured at `κ = 64`): plain application `3.8·10⁻³`, centred `1.48·10⁻⁴` (binary32
state); with engine `m×m` polishing the centred state recursion R1c (`E = W − I`, `R = A − I`, `K = (g₀−1)I + R(g₁I +
g₂R + …)`, `E ← K + E + KE`, `J = 2K + K²`, `R ← R + J + JR`) is required (53×).

## 4. Drop-in (Gate 4)

Segment (pseudocode; rectangular products via B1's tiled engine GEMM, 128³ tiles, 128 KiB SRAM; `m×m` in binary32):

```
Xt = rn(X); A = mm(Xt, Xt^T); As = (A + mu tau^2 I) / (tau^2 (1 + mu));  rs = sqrt((r^2 + mu)/(1 + mu))
W  = prod_t (c1_t I + c3_t A_t), A_{t+1} = q_t^2 A_t   (closed-form optimal cubics on [0.9 rs, 1], residual 1e-7)
W' = W / tau (x 2/(1+rc) on the last segment);  w0 = (1 + 1/rs)/2 / tau;  X+ = w0 Xt + mm(W' - w0 I, Xt)   ['oza': split]
model: sigma(X+) in [g(r)(1-e)(1-phi), (1+e)(1+phi)],  phi = omega u (1/rs - 1)/2   (u -> u^2 for 'oza')
```

Schedules: `T2-cen` (shifted `μ = 1/212²`, then unshifted centred), `T2-oza` (last segment split), `T3-cen`.
`polar_dispatch(X, κ, ε)` picks the cheapest scheme whose horizon (table above, `N = 32768` column) covers `(κ, ε)` and
whose FLOPs are below the B1 rectangular chain; with `safe=True` a Gram scheme is allowed only if `X` is already
(1,8,7)-exact or `2√m κ/257 ≤ 1` — otherwise the first rounding `rn(X)` can drop the rank (kill B2-K3:
`X₀ = F + θ1hᵀ`, every Gram scheme returns error ≈ 1) and the B1 chain in safe mode (binary32 prefix) is used.

**Measured (tests, `OMP_NUM_THREADS=1`):** binary64 mode `< 10⁻¹¹` vs the SVD polar factor (`κ ≤ 10⁴`, `37×129`, `100×300`);
engine orthogonality (binary32 and (1,8,7)-exact inputs, log/half spectra, `100×300` and `256×1024`): T2-cen
`6.5·10⁻⁵ … 1.1·10⁻¹` (`κ = 16 … 4096`), **T2-oza `7·10⁻⁷ … 7.7·10⁻⁴`**, **T3-cen `1.4·10⁻⁵ … 3.9·10⁻³`** — each within the
`ε` whose horizon covers `κ`; the adversarial input is routed to the safe chain and comes out orthonormal to `< 2·10⁻⁵`.

## 5. Gate 3 — cost, wire, workspace, guard (`m = N/4`, `n = N`)

Drop-in FLOPs (GFLOP; rectangular `2m²n`, binary32 square `2m³`; rect = THM-B1 drop-in in safe mode with the Frobenius
design floor), ratio Gram/rect:

| N | κ | rect | T2-cen | T2-oza | T3-cen |
|---|---|---|---|---|---|
| 1024 | 16 / 256 / 1024 | 2.42 / 3.02 / 3.93 | 0.58 / 0.60 / 0.49 | 0.64 / 0.64 / 0.52 | 0.79 / 0.77 / 0.62 |
| 4096 | 16 / 256 / 1024 | 174 / 213 / 271 | 0.52 / 0.55 / 0.45 | 0.57 / 0.59 / 0.48 | 0.70 / 0.70 / 0.57 |
| 32768 | 16 / 256 / 1024 | 1.19e5 / 1.48e5 / 1.68e5 | 0.39 / 0.40 / 0.37 | 0.43 / 0.43 / 0.40 | 0.53 / 0.51 / 0.47 |

Against a matched-error rectangular chain at its noise-free greedy depth (+1 stage, `prec-b2`, `κ = 2¹⁰`): RC 2.42 GFLOP vs
T2-cen 1.68, T2-oza 1.81, T3-cen 2.12 at `N = 1024` (all columns ×8 per doubling of `N`). **Crossover (exact):** a Gram
schedule `{k_s, o_s}` beats `RC(T)` iff `n/m ≥ [Σ(4k_s − 3) − T]/[2T − Σ(2 + o_s)]` (T2-oza at `κ = 2¹⁰`: 2.36; T3-cen at
`κ = 2⁶`: 4.17 > 4 — would regress at `N = 1024`, so the dispatcher compares costs explicitly and never picks a scheme
above the rectangular chain: **zero regression at every N**). Per worker with replicated `m×m` work over `P = 4` shards the
rectangular chain wins unless `n/m > 3P/2 = 6`. **Wire** (Gram all-reduce `(P−1)m(m+1)` per segment): S = 2 uses
`0.39·10⁶` scalars at `N = 1024` vs `1.58·10⁶` for RC(T = 8) (2.7–4× less). **Workspace:** `4(2mn + 4m²)` bytes (+7 %
vs RC), +17 % with the split — the one dimension where Gram schemes cost more.

## Prior art (wave-2 literature scout, `notes/math-swarm-2/literature_wave2.md`)

The closest analysed analogue is the CholeskyQR family: Yamamoto–Nakatsukasa–Yanagisawa–Fukaya (ETNA 2015) bound
CholeskyQR2's orthogonality by `(5/64)δ²`, `δ = 8κ√(mnu + n(n+1)u)` — the same `κ²u_G` Gram-formation term as Thm G1/G2;
shifted CholeskyQR3 (Fukaya et al., SISC 2020) is the analogue of the Tikhonov shift. Coupled Newton–Schulz forms such as
Dion3's `R_t = Z_tR_{t−1}Z_t` cannot recover lost accuracy (Rubensson et al., IMA JNA 2021), consistent with the
self-correction shown here coming from *re-forming* the Gram each segment. Mixed-precision inverse factorisations with
two-term splits of the Gram (Habib–Finkelstein–Niklasson 2024) match the `κ_max ≈ √(τ/u_G)` scaling. The Gram trick itself
is in Polar Express (App.) and Dion3 without error analysis.

## 6. Status, limits, open

PROVEN: Prop A, G1, G2, P1, P1-LB (exhaustive), Lemma S', P2b in model M, the crossover formula, the dispatch
zero-regression (by explicit comparison). MEASURED: horizons, `ω` (0.13–0.69), the drop-in table. Open: the lower bound
for general (non-commutant) inputs; the FMA caveat in the closure argument; a rigorous `ε_W` for binary32 `m×m` chains
(measured only); a quintic/septic Gram chain table for the drop-in (it uses closed-form cubics, costing a few extra
squares). Prior art: the Gram trick appears in Polar Express (App.) and Dion3 without error analysis
(`notes/math-swarm-2/literature.md`).
