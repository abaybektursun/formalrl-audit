# THM-B5 — Certified spectral-norm brackets for polar pre-scaling on a (1,8,7) / binary32 engine

**Problem:** B5 (split out of B1). **Worker:** `math-swarm-2-minimax-bilinear` (rounding analysis by the `prec-b5`
sub-worker, algebra/probability by `alg-b5`, drop-in and integration by the coordinator).
**Drop-in (Gate 4):** `impl/b5_certified_spectral_brackets.py` (159 lines): `certified_nu`, `moment_lower`, `bracket`.
**Gate 2:** `verify/test_thm_b5_certified_spectral_brackets.py` (60 tests, ≈ 4 s). Libraries: `verify/b5_cert.py`
(Theorem L/C reference), `verify/b5_algebra.py` (probes, tails, ladder algebra), `verify/b5_mc.py` (Monte Carlo).
**Tables:** `benchmarks/b5_spectral/` (`tables.json` by `make_tables.py`, printed by `summarize.py`;
`algebra_tables.json` by `algebra_tables.py`). Kills: `kills/KILL-B5-naive-ladder.md`.

## Why this matters

THM-B1 certifies a polar chain only for `X₀ = G/ν` with **`ν ≥ σ₁(G)` certified**: noise-free quintic chains diverge if
`σ₁/ν = 1 + τ` with `τ ≈ 10⁻⁶…5·10⁻⁴` (kill B1-K3). Over-estimating costs `log(ν/σ₁)/log 4.257` quintic stages (THM-B1 gain
lemma). The Frobenius norm is certified but overshoots by up to `√m` (≈ 1.9 stages at `m = 256`). B5 delivers a
certified `ν` within `m^{1/32}` (≤ 1.33 for `m ≤ 8192`, measured 1.03–1.13) for 0.78 of a stage.

## Algorithm (drop-in, `certified_nu(G, J = 3)`)

```
kG  = exponent with 2^-kG ||G||_F in [1/2, 1);  G~ = rn(2^-kG G);  D_G = 2^-kG G - G~           (exact)
C_0 = mirror(mm(G~, G~^T))                         # engine GEMM, tiles 128^3, binary32 accumulator; mirror = exact symmetrisation
for j = 0..J:  k_j = min(expo ||C_j||_F, 0);  B_j = 2^-k_j C_j                                   (exact: scale up only)
               if j < J:  B~_j = rn(B_j);  D_j = B_j - B~_j (exact);  C_{j+1} = mirror(mm(B~_j, B~_j))
Phi_J = sqrt(S32(B_J) / (1 - gamma_{2m}))          # S32 = binary32 sum of squares, row sums then total
Phi_j = sqrt(2^k_{j+1} Phi_{j+1} + a_j) + d_j,  a_j = gamma_h rho~(|B~_j|)^2 + 2m^2 eta,  d_j = min(||D_j||_F, rho~(|D_j|))
lam   = 2^k_0 Phi_0 + gamma_hG rho~(|G~||G~|^T) + 2mn eta
nu^   = 2^kG ( sqrt(lam) + min(||D_G||_F, sqrt(||D_G||_1 ||D_G||_inf)) )
```

`ρ̃(W)` = Collatz–Wielandt bound `max_i (Wx)_i/x_i` after 8 binary64 power steps (valid for every `x > 0`, `W ≥ 0`);
scalars in binary64 with outward (`nextafter`) rounding; `η = 2⁻¹⁵⁰` (subnormal products); `h` = summation-tree
height of the tiled engine GEMM, `h = 127 + ⌈K/128⌉ − 1`. Cost: `2m²n + 2Jm³` FLOPs (Gram + `J` squarings) + `O(m²)`
binary64 matvecs; per-tile SRAM 128 KiB (B1's tile constants).

**Theorem L (PROVEN; `prec-b5`).** Under (A1) binary32 round-to-nearest with gradual underflow, (A2) every engine entry
is an inner product evaluated in some binary tree of height `≤ h` with exact products of (1,8,7) operands (except
subnormals, error `≤ η`), (A3) binary64 matvecs in the standard model: **`ν̂ ≥ σ₁(G)` always**; with no rounding,
`ν̂ = S_{2p}(G) = (Σσ_i^{2p})^{1/2p}`, `p = 2^{J+1}`, so `σ₁ ≤ ν̂ ≲ m^{1/2^{J+2}}σ₁`.
*Proof.* (i) Tree lemma: `|C_{j+1} − B̃_j²| ≤ γ_h|B̃_j|² + Kη 11ᵀ` entrywise (mirroring copies entries). (ii) `|F| ≤ W`,
`W ≥ 0` symmetric ⇒ `‖F‖₂ ≤ ρ(W)`, and `ρ(|B̃|²) = ρ(|B̃|)² ≤ ρ̃²`. (iii) `B̃_j` symmetric ⇒ `‖B̃_j‖₂² = ‖B̃_j²‖₂ ≤
2^{k_{j+1}}‖B_{j+1}‖₂ + a_j`. (iv) Weyl: `‖B_j‖₂ ≤ ‖B̃_j‖₂ + ‖D_j‖₂`, `‖D‖₂ ≤ min(‖D‖_F, ρ(|D|))`. (v) A sum of nonnegative
terms with `≤ 2m − 1` roundings per leaf is `≥ (1 − γ_{2m−1})·exact`, so `‖B_J‖₂ ≤ ‖B_J‖_F ≤ Φ_J`. (vi) `x ↦ √(sx + a) + d`
is monotone: downward induction gives `Φ_j ≥ ‖B_j‖₂`. (vii) `σ₁(G̃)² ≤ ‖C₀‖₂ + γ_{hG}‖|G̃|‖₂²`. (viii) `σ₁(G) ≤
2^{kG}(σ₁(G̃) + ‖D_G‖₂)`. ∎

**Depth (PROVEN first-order model, MEASURED numbers).** `log(ν̂/S_{2p}) ≲ δ_G/σ₁ + γ_{hG}α(G)²/2 +
Σ_{j<J} 2^{−(j+1)}[d_j/t_j + γ_hα(B_j)²/2]`, `α(X) = ‖|X|‖₂/‖X‖₂`: the level-`j` inflation is damped at the same rate
`2^{−(j+1)}` as the Schatten term, so deeper never hurts accuracy; the stopping rule is cost: stop when `2^{J+3} >
(F_stage/2m³)·log m/log 4.257 = 6.21 log m` (at `n = 4m`) ⇒ **`J* = 3` for every `m ∈ [173, 30000]`** (measured
`J* = 2` for `N ≤ 4096`, 3 for `N ≥ 8192` on Gaussian inputs). **Bounded-height accumulation is required for
`N ≥ 8192`**: with an arbitrary tree (`h = n − 1`) the Gram term floors the certificate at 1.15 / 1.49 / 2.39 for
`N = 8192 / 16384 / 32768`; the drop-in's 128-wide K-tiles give `h ≤ 382` at `n = 32768`.

Certified `ν̂/σ₁` at `J = 0…5` (`n = 4m`, chunked engine): `m = 2048` flat spectrum `6.721, 2.594, 1.613, 1.274,
1.132, 1.067` (worst case `m^{1/2p}`: `6.727, 2.594, 1.611, 1.269, 1.127, 1.061`); Gaussian `4.737, 1.977, 1.335,
1.128, 1.053, 1.026` (exact `S_{2p}`: `4.736, 1.972, 1.327, 1.117, 1.041, 1.012`).

**Hardware caveat — superseded by THM-B9.** Assumption (A1) (round-to-nearest binary32 accumulation) does not describe NVIDIA
tensor cores, which truncate inside fused `N_FMA`-product blocks. On that arithmetic the certificate as derived here can
undershoot (−2.3·10⁻⁴), and the interim advice "set the accumulator unit to `2⁻²²`" is **wrong** (still undershoots).
THM-B9 restores Theorem L by replacing the tree height with a per-architecture index `h_acc(K)`; the drop-in now defaults to
the chain-safe model `ACC_MODEL = "tc_A100_chain"` (use `"rn"` for the simulated engine, `"tc_H100"`/`"tc_A100"` for
promoted 128-tile kernels).

**Prior art.** Verified singular-value bounds in floating point: Rump, BIT 51 (2011) (spectral norm and its inverse; uses
binary64 arithmetic with directed rounding). The probabilistic upper bound of Thm 2.3 has a closed-form predecessor:
van Dorsselaer–Hochstenbach–van der Vorst, SIMAX 22 (2000), Thm 3.2 (power-method form `σ₁ ≤ (‖A^kv‖/δ)^{1/2k}`,
`δ ≈ ε√(π/2n)`); Kuczyński–Woźniakowski (1992, 1994) for worst-case failure probabilities of power/Lanczos; Halko–
Martinsson–Tropp (2011) Lemma 4.1 for the a-posteriori Gaussian estimator. The new content here is the rounding-certified
engine ladder (Theorem L), its depth rule, and the integration with the polar chains.

## Lower bound and probabilistic tightening (`alg-b5`)

**Deterministic lower bound.** `moment_lower`: power steps `y ← Ay/‖Ay‖` (`A = GGᵀ`, binary64 matvecs, `O(mn)` each);
every ratio `‖Ay‖` with `‖y‖ = 1` is `≤ λ₁`, so `l₀ = √(max_t ‖Ay_t‖)·(1 − 10⁻¹⁰) ≤ σ₁` regardless of the start vector.

**Theorem 2.2 (PROVEN).** For Gaussian `x ∈ ℝ^m`, `c² = (v₁ᵀx)²/‖x‖² ~ Beta(1/2, (m−1)/2)` and
`δ(ε, m) = P(c² < ε) = I_ε(1/2, (m−1)/2) ≤ √(2εm/π)` for every `m ≥ 1`; the constant is sharp (ratio 1.0001 at `m = 8192`;
`√(2/π) = 0.798` is Dixon's 1983 constant). *Proof.* `(1−t)^{(m−3)/2} ≤ 1` and Gautschi's inequality
`Γ(m/2)/Γ((m−1)/2) < √(m/2)`; `m = 2`: `asin t ≤ (π/2)t`. ∎

**Theorem 2.3 (PROVEN).** `θ_k = (xᵀA^k x/xᵀx)^{1/k} ≤ λ₁` always and `θ_k ≥ λ₁c^{2/k}`, so `λ₁ ≤ θ_k ε^{−1/k}` with failure
probability `≤ I_ε(1/2, (m−1)/2)`, attained for rank-one `G`. **Theorem 2.4 (PROVEN, self-contained Lanczos
certificate).** For the top Ritz value `ξ_k` and any `s ∈ (0,1)`: `ξ_k ≥ λ₁[1 − s − (1 − c²)/(c² T_{k−1}((1+s)/(1−s))²)]`
(test polynomial `T_{k−1}(2λ/τ − 1)`, `τ = (1−s)λ₁`), a square-root speed-up over the moment certificate.

Certified-with-probability overshoot at `m = 1024`, `δ = 10⁻⁶` (moment/power `k` counts `G`-products, Lanczos counts
`A`-products): `k = 16`: moment 2.90, KW-power 1.74, Lanczos (ours) 1.241, KW-Lanczos 1.221; `k = 32`: 1.70 / 1.31 /
1.058 / 1.042. **Prop 2.5:** at equal power `p` the deterministic ladder's worst case `m^{1/2p}` beats the probe's
`ε^{−1/2p}`; probes win only because a `G`-product costs `2mn` versus `2m³` per squaring. A probe failure is
catastrophic for a noise-free chain (B1-K3), so probes need `δ ≤ 10⁻¹²` or the deterministic ladder as backstop.

**Recommendation (copy-paste).** `nu = certified_nu(G)` (deterministic, `J = 3`, overshoot `≤ m^{1/32}`); `l0 =
moment_lower(G)`; pass `nu` to `polar_187`. Use a Lanczos probe (`k ≈ 10`) only to tighten `ν` near a stage boundary of
the THM-B1 depth table (each factor 4.257 in overshoot costs exactly one quintic stage; measured knife edges as low as
`F = 1.016` at `κ = 10³`, target `10⁻³`).

**Certified `σ_min` (Theorem C, PROVEN; limited).** If a Cholesky of `M = fl(C₀ − sI)` completes,
`λ_min(G̃G̃ᵀ) ≥ s − γ'·tr|M| − u·max_i|C₀,ii − s| − e_G`, `γ' = γ_{m+1}/(1 − γ_{m+1})` (Higham Thm 10.3 + Weyl). In binary32
it certifies only `κ ≲ 30–100` (`m = 64…256`) and is vacuous for `m ≳ 4096` (necessary condition
`κ² < 1/(γ_{hG}α² + γ_{m+1}r)`: `κ < 45` at `m = 8192`); a binary64-accumulated Cholesky certifies up to `κ ≈ 10⁶`.
**Refuted:** "binary32 certified `l₀ ≤ σ_min` over `κ ∈ [1, 10⁴]`." In practice `κ` (or `ρ₀`) is a caller-supplied
design assumption, as in `polar_187(G, kappa=…)`.

## Gate 3 — cost and zero-regression guard (`J* = 3`, `m = N/4`, `n = N`, `P = 4`)

| N | m | ladder FLOPs | ladder / quintic stage | bytes | wire scalars | worst `f = m^{1/32}` | extra stages (worst) | Gaussian `f` | Frobenius worst extra stages |
|---|---|---|---|---|---|---|---|---|---|
| 1024 | 256 | 2.349e8 | 0.776 | 1.18e6 | 1.97e5 | 1.189 | 0.120 | 1.176 | 1.91 |
| 2048 | 512 | 1.879e9 | 0.777 | 4.72e6 | 7.88e5 | 1.215 | 0.134 | 1.224 | 2.15 |
| 4096 | 1024 | 1.503e10 | 0.777 | 1.89e7 | 3.15e6 | 1.242 | 0.150 | 1.278 | 2.39 |
| 8192 | 2048 | 1.203e11 | 0.778 | 7.55e7 | 1.26e7 | 1.269 | 0.165 | 1.128 | 2.63 |
| 16384 | 4096 | 9.621e11 | 0.778 | 3.02e8 | 5.03e7 | 1.297 | 0.180 | 1.164 | 2.87 |
| 32768 | 8192 | 7.697e12 | 0.778 | 1.21e9 | 2.01e8 | 1.325 | 0.195 | 1.206 | 3.11 |

**Guard.** Against the certified Frobenius bound the ladder never loses (0.78 + 0.20 < 1.91 stages at `N = 1024`); against
an *uncertified* guess it is a net cost of ≈ 0.78 stage — which buys immunity to the divergence of B1-K3.
Untested refinement (follow-up): `C₀` and `B̃₀²` are the `A` and `A²` of the first polar stage up to `1/ν̂²`; reusing them
would cut the marginal cost to `2(J−1)m³` with zero extra wire.

## Measured end-to-end (tests)

`ν̂/σ₁ = 1.000008` (`1_{257×257}`), `1.0029` (rank one), `1.062` (Gaussian `256×1024`), always `≥ 1` including
tie-coherent and accumulation-only adversaries, `10⁻²⁰` and `10³⁰` scalings, tall inputs. With `polar_187(G, κ = 50,
ν = ν̂)` the design floor `ρ₀` rises versus the Frobenius default and the chain is never longer; orthogonality `< 2·10⁻⁵`.

## Recorded but not required by the charter

The exact gradient `∇ν_p = ν_p^{1−2p}A^{p−1}G` (and the adjoint of the executed ladder, HVP, surrogate error vs `u₁v₁ᵀ`) is
proved and tested in Part II (`alg-b5`); polar pre-scaling runs outside differentiation, so it is not part of the drop-in.

## Kills (`kills/KILL-B5-naive-ladder.md`)

B5-K1 naive ladder never undershoots — `1_{257×257}`: `257(256/257)^{1−2^{−J}}` (undershoot `1.95·10⁻³` at `J = 1`,
`3.65·10⁻³` at `J = 4`); B5-K2 binary32 near-tie input `x = 1 + 2⁻⁸ − 2⁻¹⁶`: undershoot up to `7.5·10⁻³`; B5-K3
accumulation-only (`8 × 32768`, rows `[1, 2⁻¹², …]`, sequential tree): undershoot `9.75·10⁻⁴`; B5-K4 binary32 certified
`σ_min` for `κ ≤ 10⁴`. All of K1–K3 exceed the B1 divergence window; the certified ladder overshoots by `≤ 1.5·10⁻⁵` on them.
