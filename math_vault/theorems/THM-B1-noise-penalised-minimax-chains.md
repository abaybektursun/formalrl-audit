# THM-B1 — Noise-penalised minimax odd-polynomial chains for the polar factor under (1,8,7) rounding

**Problem:** B1 part 1 (part 2, certified spectral-norm brackets, was split out as B5).
**Worker:** `math-swarm-2-minimax-bilinear`.
**Gate 2:** `verify/test_thm_b1_noise_penalised_minimax_chains.py` (45 tests incl. the minimax piece, ≈ 16 s). **Gate 4:** `impl/b1_noise_penalised_minimax_chains.py` (§10.5).
**Code:** `verify/b1_npr.py` (stage solver), `verify/b1_engine.py` (engine schemes, rigorous bounds, certified
chain design), `verify/b1_chainlib.py` (exact-rational polynomial ranges), `verify/polar_chain_ops.py` (forward +
adjoint), `verify/b1_costmodel.py` (Gate 3). **Data:** `benchmarks/b1_minimax/npr_chains.json`
(rebuild: `python benchmarks/b1_minimax/build_npr_chains.py 0.5`).

## 0. What is proved, and what is not new

Prior art (see `notes/math-swarm-2/literature.md`): in **exact arithmetic** the greedy composition of Remez-optimal
odd polynomials is optimal among all compositions (Amsel–Persson–Musco–Gower, *Polar Express*, arXiv:2505.16932,
`theorem:greedy`); the optimal cubic has a closed form (Chen–Chow 2014; Polar Express; Grishina–Smirnov–Rakhuba,
*CANS*, arXiv:2506.10935, Prop. 2). Finite precision is handled there only heuristically (safety factor 1.01,
"cushioning"). None of that is claimed here.

New in this document:

| | Statement | Status |
|---|---|---|
| Lemma H, Lemma R | Explicit a-priori spectral error bounds for one stage in the (1,8,7)-operand / binary32-accumulate engine, for the standard evaluation `S_H` and for a new evaluation `S_R` (round once, centred) | proved; checked in simulation |
| Prop. 1 | The noise-aware stage problem is a linear semi-infinite program; KKT multipliers certify global optimality | proved; multipliers checked numerically |
| Thm 1 | Greedy noise-penalised chains: certificate, attainment, and minimax lower bound `ε̃_T` over all chains and admissible perturbations (equal to the greedy value when the overshoot guard is inactive — Prop. 0); gauge freedom; `sup p_t ≤ 1 < √3` by construction | proved (guard-inactive: proved for `υ=0`, numerical otherwise) |
| Thm 2 | Exact stall criterion for `S_H`; closed-form certified horizon `κ_cert = 2/(1−√(1−4υw₃))` and floor; **no** certified progress at all once `4υw₃ ≥ 1` | proved |
| Thm 3 | `S_R` has certified floor `≈ υ²` instead of `≈ 2υ`, and a ≈1.65× wider certified window, at identical GEMM count | upper bound proved (explicit polynomial); optimal values bracketed numerically |
| §8 | Exact reverse-mode adjoint of the chain | proved; dot-product test < 1e-11 |

Honest scope: Theorems 1–3 are **worst-case** statements for the perturbation classes defined by Lemmas H/R.
With the deterministic constant `ω = √m` they are rigorous but conservative; with the measured `ω ≈ 0.5`
(§10.3) they are a calibrated *model* that predicts the observed floors of both schemes within a factor 2–3.

## 1. Setting and conventions

* `G ∈ ℝ^{m×n}`, `m ≤ n`; `X₀ = G/ν` with a certified `ν ≥ σ_max(G)` (e.g. `ν = ‖G‖_F`, or the Gelfand bound
  `‖(GGᵀ)^k‖_F^{1/2k}` of CANS; sharper certified brackets are problem B5). Then `σ(X₀) ⊂ [ρ₀, 1]`,
  `ρ₀ = σ_min(G)/ν`. **The certification of `ν ≥ σ_max` is load-bearing**: the cap `sup_{[0,1]} p_t ≤ 1` of Theorem 1(3)
  constrains `x ≤ 1` only. If `σ_max/ν = 1 + τ`, noise-free greedy chains fail at `τ ≈ 10⁻⁶…5·10⁻⁴` (quintic: upward
  runaway, log-derivative ≈ 13 per stage; cubic/septic: sign flip to the wrong polar factor) — kill B1-K3. An uncertain
  `ν` must be handled by designing for `[ρ₀/(1+τ), 1]` (optimal by Theorem 1 applied to the true interval; costs a factor
  `1+τ` in κ).
* Odd degree `d = 2q+1`; `𝒫_d` = real odd polynomials of degree ≤ d; `p(x) = x·h(x²)`,
  `h(y) = c₁ + c₃y + c₅y²` for `d = 5`. For `X = UΣVᵀ`: `p(X) = U p(Σ) Vᵀ = h(XXᵀ)X`.
* **Engine** (`verify/float_formats.py::matmul_1_8_7_acc32`): both operands of a matrix product are rounded to
  (1,8,7) by round-to-nearest-even, products are accumulated in binary32; scalar/axpy work is binary32.
* **Unit roundoff.** `u := 2⁻⁸` is the unit roundoff of round-to-nearest (1,8,7) (8-bit significand);
  PROBLEMS.md's "u = 2⁻⁷" is the ulp. `u₃₂ := 2⁻²⁴`, `γ_k := k u₃₂/(1 − k u₃₂)`.
* Assumptions: **(A1)** `|rn(x) − x| ≤ u|x|` for every operand entry (true for all binary32 `x` with
  `|x| ≥ 2⁻¹²⁶` or `x = 0` whose rounding does not overflow); **(A2)** every binary32 operation satisfies
  `fl(a∘b) = (a∘b)(1+θ)`, `|θ| ≤ u₃₂`, and inner products are accumulated in binary32 in any order. A product of
  two (1,8,7) numbers has ≤ 16 significant bits, hence is exact in binary32.
* For a matrix `Y`, componentwise `|ΔY| ≤ u|Y|` implies `‖ΔY‖₂ ≤ ‖ΔY‖_F ≤ u‖Y‖_F ≤ u√m‖Y‖₂` (for `Y` with
  `m` rows, rank ≤ m). We write `ω` for the constant in `‖rn(Y) − Y‖₂ ≤ ωu‖Y‖₂`: **`ω = √m` is always valid**;
  measured values are ≈ 0.25–0.85 (§10.3). `υ := ωu` is the *effective spectral rounding level*.

## 2. Two engine realisations of one stage

Both evaluate the same polynomial with 2 rectangular (`m×m×n`) and 1 square (`m³`) GEMM (`d = 5`).

**`S_H` (monomial Horner — the standard practice).**
`Â = mm(X, Xᵀ)`, `Â₂ = mm(Â, Â)`, `M̂ = c₃Â + c₅Â₂`, `X̂⁺ = c₁X + mm(M̂, X)`.

**`S_R` (round once, centred — new).** With a design-time centre `c₀` and `h(y) = g₀ + g₁(y−c₀) + g₂(y−c₀)²`:
`X̃ = rn(X)`, `Â = mm(X̃, X̃ᵀ)`, `R̂ = Â − c₀I`, `R̂₂ = mm(R̂, R̂)`, `M̂ = g₁R̂ + g₂R̂₂`, `X̂⁺ = g₀X̃ + mm(M̂, X̃)`.
The axpy uses `X̃`, not `X`. The parameters `(g₀,g₁,g₂,c₀)` are binary32 numbers and *define* the polynomial.

### Lemma H (error of `S_H`)
Let `‖X‖₂ ≤ 1`, `μ := ‖c₃A + c₅A²‖₂ ≤ |c₃| + |c₅|` (`A = XXᵀ`). Under (A1)–(A2),

`‖X̂⁺ − p(X)‖₂ ≤ B_H(c; m, n, ω) = ωu·(2|c₃| + 6|c₅| + 2μ) + O(ω²u² + γ_n m) ≤ ωu(4|c₃| + 8|c₅|) + h.o.t.`

with the complete expression given by `b1_engine.sh_bound`.

*Proof.* `dX := ‖X̃−X‖₂ ≤ ωu`, `‖X̃‖_F ≤ (1+u)√m`.
(i) `‖Â − A‖₂ ≤ ‖X̃X̃ᵀ − XXᵀ‖₂ + γ_{n−1}‖X̃‖_F² ≤ 2dX + dX² + γ_{n−1}(1+u)²m =: e_A` (the first term is
`‖δX Xᵀ + X δXᵀ + δXδXᵀ‖`, the second is the binary32 accumulation of `n` exact products, any order).
(ii) `α := 1 + e_A ≥ ‖Â‖₂`; rounding the operand: `dA := ‖rn(Â) − Â‖₂ ≤ ωuα`. Then
`‖Â₂ − A²‖₂ ≤ 2(e_A + dA) + (e_A + dA)² + γ_{m−1}((1+u)√m α)² =: e_{A2}`.
(iii) `‖M̂ − M‖₂ ≤ |c₃|e_A + |c₅|e_{A2} + γ₂√m(|c₃|α + |c₅|(1 + e_{A2})) =: e_M` (two multiplications and one
addition per entry in binary32).
(iv) `μ̂ := μ + e_M ≥ ‖M̂‖₂`, `dM := ‖rn(M̂) − M̂‖₂ ≤ ωuμ̂`, and
`‖fl(rn(M̂)X̃) − MX‖₂ ≤ (e_M + dM)(1 + dX) + μ·dX + γ_{m−1}(1+u)²m μ̂`.
(v) The final axpy adds `γ₂√m(|c₁| + ‖P̂‖₂)`.
Collecting first-order terms: `e_A → 2ωu`, `e_{A2} → 2(2ωu + ωu) = 6ωu`, `dM → ωuμ`, `μ·dX = ωuμ`. ∎

### Lemma R (error of `S_R`)
Let `σ(X) ⊂ [l, 1]`. Under (A1)–(A2): **(pre)** `σ(X̃) ⊂ [l', u'] := [l − ωu, 1 + ωu]`; and with
`R := X̃X̃ᵀ − c₀I`, `r ≥ ‖R‖₂` (`r = max(|l'² − c₀|, |u'² − c₀|)`), `supM := sup_{y∈[l'²,u'²]} |h(y) − h(c₀)|`,

**(post)** `‖X̂⁺ − p(X̃)‖₂ ≤ B_R = ωu·u'·(supM + 2|g₂|r²) + O(ω²u² r + γ_n m)`,

with the complete expression given by `b1_engine.sr_bound`. Moreover `supM = |h'(c₀)|r + |g₂|r²` when `c₀` is the
midpoint of `[l'², u'²]`.

*Proof.* (pre) is Weyl's inequality for `X̃ = X + δX`, `‖δX‖₂ ≤ ωu`. For (post) note that every product in the
stage has `X̃` (already on the (1,8,7) lattice, so `rn(X̃) = X̃`) as operand, hence the *only* (1,8,7) roundings
after the first are those of `R̂` and `M̂`:
(i) `‖R̂ − R‖₂ ≤ γ_{n−1}‖X̃‖_F² + u₃₂(r + γ_{n−1}‖X̃‖_F²) =: θ_R` (accumulation; one subtraction on the diagonal).
(ii) `e_R := ‖rn(R̂) − R‖₂ ≤ ωu(r + θ_R) + θ_R`, so
`‖R̂₂ − R²‖₂ ≤ 2r·e_R + e_R² + γ_{m−1}((1+u)√m(r+θ_R))² =: e₂`.
(iii) `‖M̂ − M‖₂ ≤ |g₁|θ_R + |g₂|e₂ + γ₂√m(|g₁|(r+θ_R) + |g₂|(r²+e₂)) =: e_M`, where `M = g₁R + g₂R² = h(X̃X̃ᵀ) − h(c₀)I`,
`‖M‖₂ ≤ supM`.
(iv) `X̂⁺ − p(X̃) = (rn(M̂) − M)X̃ +` binary32 terms, and `‖rn(M̂) − M‖₂ ≤ e_M + ωu(supM + e_M)`.
First order: `e₂ → 2ωu r²`, so `B_R → ωu·u'(supM + 2|g₂|r²)`.
For the last claim, `|g₁z + g₂z²| ≤ |g₁|r + |g₂|r²` on `|z| ≤ r` with equality at `z = r·sign(g₁g₂)`. ∎

**Why `S_R` is better.** `S_H`'s error is proportional to `|c₃| + |c₅|`, which stays ≈ 1.6 at convergence
(Newton–Schulz: `(15/8, −10/8, 3/8)`). `S_R`'s error is proportional to `supM + 2|g₂|r²`, i.e. to the *spread of
the spectrum*, and vanishes as the iteration converges; the unavoidable rounding of the iterate enters only as a
perturbation **before** a (super-linearly contracting) polynomial, not after it.

## 3. Certified interval propagation

**Lemma W.** If `σ(Y) ⊂ [a, b]` and `‖E‖₂ ≤ δ` then `σ(Y + E) ⊂ [a − δ, b + δ]` (Weyl).

*Stage models* (upper-anchored gauge: certified input interval `[ρ, 1]`). For `p ∈ 𝒫_d`:

* `S_H`: `a = min_{[ρ,1]} p`, `b = max_{[0,1]} p`, `δ = δ_H(p) := υ Σ_j w_{2j+1}|c_{2j+1}|` (first order:
  `w = (0, 4, 8)`; rigorous: `B_H`). Output interval `[a − δ, b + δ]`.
* `S_R`: `[l', u'] = [ρ − υ, 1 + υ]`, `a = min_{[l',u']} p`, `b = max_{[0,u']} p`,
  `δ = δ_R(p, ρ) := υu'(supM + 2|c₅|r²)` with `c₀, r` the midpoint and half-width of `[l'², u'²]` (rigorous: `B_R`).

In both cases the certified output ratio is `r(p, ρ) := (a − δ)/(b + δ)`, it is invariant under `p ↦ sp` (`s > 0`),
and **nondecreasing in ρ** for fixed `p`: `a` is a minimum over a shrinking set, `b` does not depend on `ρ`, and
`δ_H` does not depend on `ρ`; for `δ_R`, `supM + 2|c₅|r² = |h'(B − r)|r + 3|c₅|r²` (with `B = u'²` fixed) is
nondecreasing in `r` (a four-case sign check of the derivative), and `r` decreases as `ρ` increases.

## 4. The noise-penalised stage problem

**Definition.** `Ψ(ρ) := sup_{p∈𝒫_d} r(p, ρ)` (`Ψ_H`, `Ψ_R` for the two models). This is the **guarded** value:
`b` is the maximum over `[0, 1]` (resp. `[0, u']`), not only over the certified interval, so that the stage is
norm-non-expansive also for singular values *below* the certified floor (PROBLEMS.md's overshoot cap). The
**unguarded** value `Ψ̃(ρ) ≥ Ψ(ρ)` uses `b̃ = max_{[ρ,1]} |p|` instead. Both are nondecreasing in `ρ`.

**Proposition 0 (the guard is free).** (i) For `υ = 0`, `Ψ̃ = Ψ = R_d` (structure S3 below: the optimum is
increasing on `[0, x₁]`, so its supremum over `[0, 1]` is attained on `[ρ, 1]`). (ii) For the `S_H` model,
`0 ≤ Ψ̃(ρ) − Ψ(ρ) ≤ 4·10⁻⁸` on the sweep `d ∈ {3,5,7}`, `υ ∈ {0, 2⁻¹², 2⁻⁹, 2⁻⁸, 2⁻⁶, 2⁻⁵}`,
`ρ ∈ {10⁻³, …, 0.99}` (216 cases; the bound is the difference between the LP-relaxation value of the unguarded
problem — a certified upper bound on `Ψ̃` given an optimal LP solve — and the exactly evaluated guarded
optimum; the residual is solver tolerance, and in every case the unguarded optimiser itself satisfies the
guard). **Status: (i) proved; (ii) numerical certificate, not a proof; not checked for `Ψ_R`.**

**Proposition 1.**
1. Normalising `b + δ = 1`, `Ψ_H(ρ)` is the value of the linear semi-infinite program
   `max t` s.t. `p(x) − δ ≥ t (x∈[ρ,1])`, `p(x) + δ ≤ 1 (x∈[0,1])`, `δ ≥ υ Σ w_j|c_j|`
   (and analogously for `Ψ_R` with the additional linear constraints `|h(y) − h(c₀)| ≤ μ`, `y ∈ [l'², u'²]`,
   `δ ≥ υu'(μ + 2r²|c₅|)`). The supremum is attained.
2. (KKT certificate.) Let `p` be feasible with active points `L ⊂ [ρ,1]` (lower constraint) and `U ⊂ [0,1]`
   (upper), all weighted coefficients nonzero, `g_δ := υ(w_j sign c_j)_j`. If there are multipliers `λ_x ≥ 0`
   (`x∈L`), `μ_x ≥ 0` (`x∈U`) with `Σλ = 1` and `Σ_L λ_x(−v(x) + g_δ) + Σ_U μ_x(v(x) + g_δ) = 0`
   (`v(x) = (x, x³, …)`), then `p` is a global optimum.
3. `Ψ` is nondecreasing and lower semicontinuous in `ρ`; for `υ = 0` it equals `R_d(ρ) = (1−E_d)/(1+E_d)`, the
   classical Remez value; for the output-proportional model `δ = ηb` it equals `(R_d(ρ) − η)/(1 + η)`.

*Proof.* (1) `r(p,ρ)` is scale invariant and `a, −b, −δ` are concave in the coefficients, so after normalisation
the constraints are linear in `(c, |c|, δ, t)`; the feasible set is closed and `t ≤ 1`, and coefficients are bounded
because a polynomial of degree ≤ d bounded by 1 on `[0,1]` has bounded coefficients. (2) Weak duality: for any
feasible `(c', δ', t')`, `t' = Σλ t' ≤ Σ_L λ(p'(x) − δ') + Σ_U μ(1 − p'(x) − δ')` and `δ' ≥ g_δ·c'` by convexity
of `|·|`; substituting the stationarity identity gives `t' ≤ Σ_U μ_x`, with equality for `p`. (3) Monotone:
§3. Lower semicontinuous: supremum of functions continuous in `ρ`. Classical limits: Lemma A below. ∎

**Lemma A (ratio bound, classical).** For `p ∈ 𝒫_d` with `0 < a = min_{[l,u]}|p|`, `b = max_{[l,u]}|p|`:
`a/b ≤ R_d(l/u)`. *Proof.* `p` has constant sign on `[l,u]`; `p̃ = ±2p/(a+b)` satisfies `max|p̃ − 1| = (b−a)/(b+a)`,
so `E_d(l/u) ≤ (b−a)/(b+a)`. ∎ (This is the ratio argument of the Polar Express proof.)

**Structure of the classical optimum** (known; Polar Express App. / CANS Prop. 1; re-verified in the test suite for
`d ∈ {3,5,7}`): `{x, x³, …, x^d}` is a Chebyshev system on `[ρ,1]`, the optimum equioscillates at exactly `q+2`
points including both endpoints, the `q` interior points are the only positive zeros of `p'` (a degree-`q`
polynomial in `x²`), hence `p` is strictly increasing on `[0, x₁]`, `p(ρ)` is the low level, and
`sup_{[0,1]} p` equals the high level. The upper endpoint is at the high level iff `q` is even (so beyond the
design interval `p` runs away upward for `d = 5` and downward — eventually negative — for `d = 3, 7`).

Numerically (`b1_npr.solve_stage`): LP on a grid with exchange refinement, then a Remez-type exchange on the active
set; returned are a certified *achieved* ratio `r_lo` (exact extrema of the returned polynomial), the LP relaxation
value `r_up ≥ Ψ`, and the KKT multipliers. With `υ = 0` it reproduces the pure-greedy quintic on `[10⁻³, 1]`,
`(8.47032880, −25.10807471, 18.62927560)`, and the cubic closed form to 1e-11.

## 5. Theorem 1 — greedy optimality under per-stage perturbations

An *admissible execution* of a chain `(p₁,…,p_T)` from `X₀` is any sequence `X̂_t = p_t(X̂_{t−1}) + E_t`
(`S_R`: `X̂_t = p_t(X̂_{t−1} + F_t) + E_t`) with `‖E_t‖₂ ≤ δ_t`, `‖F_t‖₂ ≤ υ·top_{t−1}`, where `δ_t` is the
model budget of §3 evaluated on the certified interval of stage `t−1` (a design-time number).

**Theorem 1.** Let `ρ_t := Ψ(ρ_{t−1})`, `ε_T := (1 − ρ_T)/(1 + ρ_T)`, and let `p_t` attain `Ψ(ρ_{t−1})`, scaled so
that `b_t + δ_t = 1` for `t < T` and `b_T + δ_T = 2/(1 + ρ_T)`. Let `ρ̃_t := Ψ̃(ρ̃_{t−1})`, `ρ̃₀ = ρ₀`, and
`ε̃_T := (1 − ρ̃_T)/(1 + ρ̃_T) ≤ ε_T`.
1. *(Certificate.)* Every admissible execution from any `X₀` with `σ(X₀) ⊂ [ρ₀, 1]` satisfies
   `σ(X̂_t) ⊂ [ρ_t, 1]` for `t < T` and `σ(X̂_T) ⊂ [1 − ε_T, 1 + ε_T]`.
2. *(Optimality.)* For **every** chain in `𝒫_d^T` there are `X₀` with `σ(X₀) ⊂ [ρ₀,1]` and an admissible execution
   with `max_i |σ_i(X̂_T) − 1| ≥ ε̃_T` (`m ≥ 1`); for every *guarded* chain the same holds with `ε_T` for the
   certified error. Hence `ε̃_T ≤ (minimax worst-case error over all chains) ≤ ε_T`, with **equality whenever
   `Ψ̃ = Ψ` along the greedy path** (Proposition 0: always for `υ = 0`; to within `4·10⁻⁸` per stage on the tested
   `S_H` range). The greedy chain attains its own certificate: some admissible execution has error exactly `ε_T`.
   If the unguarded certified ratio of a chain reaches `≤ 0` at some stage, an admissible execution produces an
   exactly singular `X̂_T`.
3. *(Gauge freedom and overshoot guard.)* Replacing `(p_t, p_{t+1})` by `(s·p_t, p_{t+1}(·/s))` changes no certified
   ratio. In the normalisation of (1) every iterate satisfies `‖X̂_t‖₂ ≤ 1` and
   `sup_{x∈[0,1]} p_t(x) = 1 − δ_t ≤ 1 < √3`: the cap required in PROBLEMS.md holds by construction, with zero
   loss of optimality, also for singular values below the certified interval.

*Proof.* (1) Induction with Lemma W: stage `t` maps `[ρ_{t−1}, 1]` into `[a_t − δ_t, b_t + δ_t]`, whose ratio is
`Ψ(ρ_{t−1}) = ρ_t` and whose top is 1 (resp. `2/(1+ρ_T)`, giving `[1−ε_T, 1+ε_T]`).
(2) Let `I_t` be the *reachable* (unguarded) intervals of an arbitrary chain: `I₀ = [ρ₀, 1]`,
`I_t = |p_t|(J_{t−1}) + [−δ_t, δ_t]` (with `J_{t−1} = I_{t−1}`, or its `υ`-inflation for `S_R`), an interval
because `|p_t|` is continuous; `ρ(I) := min I/max I`. By definition of `Ψ̃`, `ρ(I_t) ≤ Ψ̃(ρ(I_{t−1}))`, and by
monotonicity and induction `ρ(I_t) ≤ ρ̃_t`. For any interval,
`max(1 − min I, max I − 1) ≥ (1 − ρ(I))/(1 + ρ(I))`, which is decreasing in `ρ(I)`; hence the worse endpoint `y_T`
of `I_T` has `|y_T − 1| ≥ ε̃_T`. It remains to realise `y_T`: every
`y_t ∈ I_t` equals `|p_t(y_{t−1} + f_t)| + e_t` with `y_{t−1} ∈ I_{t−1}`, `|e_t| ≤ δ_t`, `|f_t| ≤ υ·top`; iterate
backwards to a path `y_0 … y_T`. (For the greedy chain the lower end of every certified interval is reachable, and
`1 − ε_T` is the lower end of the last one; this is the attainment claim.) Take `X₀ = y₀·ũṽᵀ ⊕` (anything with spectrum in `[ρ₀,1]`), and
`E_t = ±e_t ũṽᵀ`, `F_t = f_t ũṽᵀ`: the budgets are fixed design-time numbers, so the execution is admissible and
`ũ` carries the singular value `y_t` at every stage. If some `I_t ∌` only positive numbers, choose `y_t = 0`
and `E_s = F_s = 0` afterwards; oddness keeps the zero.
(3) The model is homogeneous of degree 1, so rescaling maps certified intervals and admissible executions to
rescaled ones; the cap is the second LP constraint. ∎

*Remarks.* (a) With the budget tied to the actual norm, `‖E_t‖₂ ≤ η‖p_t(X̂_{t−1})‖₂`, part (2) still holds for
`m ≥ T + 1` (one extra "carrier" singular value per stage parked at `arg max |p_t|` keeps the budget full; for even `q`
`m ≥ 2` suffices because the top endpoint is itself an arg-max). The carrier requirement is real: for `d = 3`,
`η = 2⁻⁵`, `ρ₀ = 0.03`, `T = 2`, a two-singular-value adversary is beaten by a non-greedy second stage (0.8273 vs 0.8552;
kill B1-K4). Theorem 1 as stated (design-time budgets) needs only `m ≥ 1`.
(b) The test suite replays the adversary of (2) numerically and hits `ε_T` to 1e-10.
(c) For `υ = 0` Theorem 1 is the Polar Express theorem; the proof above is its ratio induction, which survives
because the noise models are scale-covariant and monotone in `ρ`.

## 6. Theorem 2 — exact stall criterion, certified horizon and floor for `S_H`

Let `g_j(ρ) := ρ(1 − ρ^{2j})/(1 + ρ) = ρ(1−ρ)(1 + ρ² + … + ρ^{2j−2})`, `j = 1..q`, and consider the model
`δ_H(p) = υ Σ_{j≥1} w_{2j+1}|c_{2j+1}|` (`w₁ = 0`).

**Theorem 2.**
1. *(Stall.)* `Ψ_H(ρ) = ρ` (the identity stage is optimal: no polynomial stage improves the certified ratio)
   **iff** `g_j(ρ) ≤ υ w_{2j+1}` for all `j = 1..q`. Otherwise `Ψ_H(ρ) > ρ`.
2. *(Window.)* Each `{g_j > υw_{2j+1}}` is an open interval (`g_j` is strictly concave on `[0,1]`, `g_j(0)=g_j(1)=0`).
   For the cubic term it is `(ρ₋, ρ₊)`, `ρ_± = (1 ± √(1 − 4υw₃))/2`. If `w_{2j+1} ≥ j·w₃` for all `j` (true for
   Lemma H: `w = (4, 8)`), the progress set is exactly `(ρ₋, ρ₊)`.
3. *(Horizon.)* If `ρ₀ ∉ (ρ₋, ρ₊)`, **no chain of any depth** can be certified to a ratio above `ρ₀`. In particular
   the certified horizon is `κ_cert = 1/ρ₋ = 2/(1 − √(1 − 4υw₃)) = 1/(υw₃) − 1 + O(υ)`.
4. *(Floor.)* If `ρ₀ ∈ (ρ₋, ρ₊)` the greedy ratios increase strictly and converge to `ρ₊`; the best certifiable error
   of any chain of any depth is `ε_floor = (1 − ρ₊)/(1 + ρ₊) = υw₃/2 + O(υ²)` (not attained in finitely many stages).
5. *(Collapse.)* If `υw₃ ≥ 1/4` (and `υw₅ ≥ max g₂ ≈ 0.3264`, etc.) the window is empty. For Lemma H with the
   deterministic constant, `υw₃ = 4u√m ≥ 1/4` iff `m ≥ 256`: **in the worst-case model the standard evaluation `S_H`
   admits no certified progress whatsoever in (1,8,7) arithmetic for `m ≥ 256`.**

*Proof.* (1, sufficiency) Let `(c, δ, t)` be feasible for the LP of Prop. 1. From the lower constraint at `x = ρ` and
`ρ ×` the upper constraint at `x = 1`: `t ≤ p(ρ) − δ + ρ(1 − p(1) − δ) = ρ + [p(ρ) − ρp(1)] − (1+ρ)δ`.
Now `p(ρ) − ρp(1) = −Σ_{j≥1} c_{2j+1} ρ(1 − ρ^{2j}) ≤ Σ_{j≥1}|c_{2j+1}|ρ(1−ρ^{2j})` and
`(1+ρ)δ ≥ (1+ρ)υΣ_{j≥1}w_{2j+1}|c_{2j+1}|`, so
`t ≤ ρ + (1+ρ) Σ_{j≥1} |c_{2j+1}|·[g_j(ρ) − υw_{2j+1}] ≤ ρ`. The identity attains `t = ρ`.
(1, necessity) If `g_j(ρ) > υw_{2j+1}`, take `p_s(x) = x − s x^{2j+1}`: for small `s > 0` it is increasing on
`[0,1]`, so `a = ρ − sρ^{2j+1}`, `b = 1 − s`, `δ = υw_{2j+1}s` and
`d/ds r(p_s, ρ)|_{s=0} = (1+ρ)(g_j(ρ) − υw_{2j+1}) > 0`.
(2) `g_1'' = −2`, `g_2'' = −2 + 6ρ − 12ρ² < 0`, `g_3'' < 0` on `[0,1]` (its maximum over `[0,1]` is ≈ −0.96);
`g_j ≤ j·g_1` gives the inclusion of the higher-degree intervals in the cubic one.
(3) The sufficiency argument of (1) uses the upper constraint only at `x = 1 ∈ [ρ, 1]`, so it bounds the
*unguarded* value as well: `Ψ̃_H(ρ₀) = ρ₀`. Hence `ρ̃_t = ρ₀` for all `t` and by Theorem 1(2) no chain does better.
(4) On `(ρ₋,ρ₊)`: `Ψ_H(ρ) > ρ`, and `Ψ_H(ρ) ≤ Ψ_H(ρ₊) = ρ₊` by monotonicity, so `ρ_t ↑ ρ_∞ ≤ ρ₊`. By lower
semicontinuity and monotonicity `lim Ψ_H(ρ_t) = Ψ_H(ρ_∞)`, so `ρ_∞` is a fixed point, hence `ρ_∞ = ρ₊`.
(5) `max g_1 = 1/4`, `max g_2 = 0.32645` (at `ρ = 0.6058`). ∎

For `υ = 2⁻⁸`, `w₃ = 4`: `ρ₋ = 0.0158771`, `κ_cert = 62.98`, `ρ₊ = 0.9841229`, `ε_floor = 8.002·10⁻³`. Near both ends
of the window the optimal quintic degenerates to a cubic (`c₅ = 0`): the `A²` product costs more noise than it buys.

## 7. Theorem 3 — the centred scheme `S_R`: floor `υ²`, wider window

**Theorem 3.**
1. *(Explicit certificate.)* In the `S_R` model, let the certified input ratio be `1 − e` and
   `ζ := (e + 2υ)/(2 − e)`. The centred Newton–Schulz cubic `p(x) = (3/2)(x/μ) − (1/2)(x/μ)³`,
   `μ = (l' + u')/2`, has certified output ratio `≥ 1 − F(e)`,
   `F(e) := (3/2)ζ² + ζ³/2 + 2υζ(1 + ζ)`.
   Consequently the certified error of the greedy `S_R` chain satisfies `ε_floor^R ≤ (7/4)υ²(1 + O(υ))` already for
   `d = 3`, versus `ε_floor^H = 2υ(1 + O(υ))` for `S_H` (Lemma H weights).
2. *(Optimal values.)* The stage optimum `Ψ_R` is bracketed by `[r_lo, r_up]` from `b1_npr.solve_stage_sr`; for
   `d = 5` and `υ ∈ [2⁻¹², 2⁻⁶]` the resulting fixed point is `ε_floor^R = υ²(1 + O(υ))` (ratio to `υ²` between 1.00
   and 1.12) and the lower end of the certified window is `ρ₋^R ≈ 2.45υ` versus `ρ₋^H ≈ 4υ` (table §10.1).
3. *(Greedy optimality.)* Theorem 1 holds verbatim for `Ψ_R`.

*Proof of (1).* `σ(X̃) ⊂ [l', u'] = [1 − e − υ, 1 + υ]`, so `x/μ ∈ [1−ζ, 1+ζ]` with `ζ = (u'−l')/(u'+l')`.
For `z ∈ [−ζ, ζ]`, `f(z) := (3/2)(1+z) − (1/2)(1+z)³ = 1 − (3/2)z² − z³/2 ∈ [f(ζ), 1]`. Here `h(y) = 3/(2μ) − y/(2μ³)`,
`g₂ = 0`, and with `c₀` the midpoint of `[l'², u'²]`, `r = (u'² − l'²)/2 = (u' − l')μ`, so
`supM = r/(2μ³) = ζ/μ` and `δ = υu'ζ/μ = υζ(1+ζ)`. The certified ratio is
`(f(ζ) − δ)/(1 + δ) ≥ f(ζ) − 2δ = 1 − F(e)`. For small `e, υ`: `F(e) = (3/8)e² + (5/2)υe + (7/2)υ² + …`, whose fixed
point is `e* = (7/2)υ²(1 + O(υ))`, i.e. `ε = e*/2 = (7/4)υ²`. For `d = 5` the `ζ²` term is replaced by `O(ζ³)` and
`e* = 2υ² + O(υ³)`. ∎

**Certified chains.** `b1_engine.design_chain` runs the greedy recursion with the *full* bounds `B_H`/`B_R`
(`ω = √m`), binary32 parameters, and exact-rational polynomial ranges (Sturm isolation, `b1_chainlib`), so every
stored interval in `npr_chains.json["rigorous"]` is a theorem about the simulated engine; the test suite re-derives
them and checks containment of every singular value at every stage.

## 8. Reverse-mode adjoint

Forward stage `X⁺ = c₁X + c₃AX + c₅A²X`, `A = XXᵀ`. Tangent:
`dX⁺ = c₁dX + c₃(dA·X + A·dX) + c₅(dA·AX + A·dA·X + A²dX)`, `dA = dX·Xᵀ + X·dXᵀ`.
Pairing with a cotangent `X̄⁺` and using `⟨X̄⁺, dA·X⟩ = ⟨X̄⁺Xᵀ, dA⟩`, `⟨X̄⁺, dA·AX⟩ = ⟨X̄⁺XᵀA, dA⟩`,
`⟨X̄⁺, A·dA·X⟩ = ⟨AX̄⁺Xᵀ, dA⟩`:

`S = X̄⁺Xᵀ`, `Σ_S = S + Sᵀ`, `K = c₃Σ_S + c₅(Σ_S A + AΣ_S)`, **`X̄ = (c₁I + c₃A + c₅A²)X̄⁺ + KX`**,

because `Ā = c₃S + c₅(SA + AS)` and `⟨Ā, dX·Xᵀ + X·dXᵀ⟩ = ⟨(Ā + Āᵀ)X, dX⟩` with `Ā + Āᵀ = K` (`A` symmetric).
The chain adjoint is the reversed composition; the tape is `X₀,…,X_{T−1}`. Per stage (given `X_t`): 4 rectangular
+ 2 square GEMMs (`A`, `A²` recomputed; `S`; `Σ_S A`; `h(A)X̄⁺`; `KX`). `S_H` and `S_R` evaluate the same
polynomial, so they share this adjoint (it is the adjoint of the exact stage map; rounding is treated
straight-through). Verified by the exact dot-product test `|⟨Q̄, DF[dX]⟩ − ⟨X̄, dX⟩| < 1e-11` for
`κ ∈ {10², 10⁴, 10⁸}` and by central differences.

## 9. Complexity and crossover model (Gate 3)

Counting a `p×q` by `q×r` product as `2pqr` FLOPs, one quintic stage costs
`F_stage = 4m²n + 2m³ + 2m² + 2mn` (cubic: `4m²n + m² + 2mn`; septic: `4m²n + 4m³ + …`), identically for `S_H`
and `S_R`; backward `8m²n + 4m³`. Forward workspace `2mn + 3m²` binary32 scalars; reverse mode adds the tape
`T·mn`. With `X` column-sharded over `P` workers, the only cross-shard object per stage is the Gram matrix:
`2(P−1)·m(m+1)/2` wire scalars per stage.

Baseline: the fixed quintic `(3.4445, −4.7750, 2.0315)`, 5 stages (residual `0.3182` on `[0.01, 1]`).
Ours: greedy chain, `T = 4` (noise-free certified error `0.0125` from `ρ₀ = 0.01`). `n = N`, `m = N/4`, `P = 4`:

| N | m | FLOPs / stage | baseline (5 st.) | ours (4 st.) | ours backward | fwd bytes | reverse bytes | wire scalars base / ours |
|---|---|---|---|---|---|---|---|---|
| 1024 | 256 | 3.026e8 | 1.513e9 | 1.211e9 | 2.416e9 | 2.88e6 | 8.65e6 | 9.87e5 / 7.90e5 |
| 2048 | 512 | 2.419e9 | 1.209e10 | 9.674e9 | 1.933e10 | 1.15e7 | 3.46e7 | 3.94e6 / 3.15e6 |
| 4096 | 1024 | 1.934e10 | 9.669e10 | 7.735e10 | 1.546e11 | 4.61e7 | 1.38e8 | 1.57e7 / 1.26e7 |
| 8192 | 2048 | 1.547e11 | 7.733e11 | 6.186e11 | 1.237e12 | 1.85e8 | 5.54e8 | 6.30e7 / 5.04e7 |
| 16384 | 4096 | 1.237e12 | 6.186e12 | 4.948e12 | 9.896e12 | 7.38e8 | 2.21e9 | 2.52e8 / 2.01e8 |
| 32768 | 8192 | 9.896e12 | 4.948e13 | 3.958e13 | 7.917e13 | 2.95e9 | 8.86e9 | 1.01e9 / 8.05e8 |

**Small-N guard.** The stage cost of the designed chains equals the baseline's at every size (same GEMMs; the
coefficients are free), so replacing the baseline by a greedy chain with `T ≤ 5` is a zero-regression change at
`N = 1024` and at every other size; `S_R` adds one `m×n` rounding pass and one `m`-entry diagonal subtraction
(`O(mn)`, below every GEMM term). The depth `T` is read off the tables of §10 for the target error.

## 10. Numerical tables (all reproduced by the builder script; assertions in the test suite)

### 10.1 Certified window and floor versus effective rounding level `υ = ωu` (first-order models, `d = 5`)

| υ | `S_H` κ_cert | `S_H` floor | `S_R` κ_cert | `S_R` floor | floor ratio |
|---|---|---|---|---|---|
| 2⁻⁴ | — (no progress) | — | 5.79 | 6.28e-3 | — |
| 2⁻⁵ | 6.83 | 7.90e-2 | 12.4 | 1.22e-3 | 65 |
| 2⁻⁶ | 14.9 | 3.47e-2 | 25.5 | 2.73e-4 | 127 |
| 2⁻⁷ | 31.0 | 1.64e-2 | 51.8 | 6.45e-5 | 254 |
| 2⁻⁸ | 63.0 | 8.00e-3 | 104.3 | 1.57e-5 | 510 |
| 2⁻⁹ | 127.0 | 3.95e-3 | 209.3 | 3.87e-6 | 1022 |
| 2⁻¹⁰ | 255.0 | 1.96e-3 | 419.4 | 9.60e-7 | 2046 |
| 2⁻¹² | 1023 | 4.89e-4 | 1680 | 5.97e-8 | 8190 |
| 2⁻¹⁶ | 16383 | 3.05e-5 | 26885 | 2.33e-10 | 1.3e5 |

`S_H` columns are the closed forms of Theorem 2; `S_R` columns are LP fixed points (certified achieved values).
Reading: with `ω = 1`, i.e. `υ = u = 2⁻⁸`, the standard evaluation cannot be certified beyond `κ ≈ 63` nor below
`8·10⁻³`; `S_R` reaches `1.6·10⁻⁵` and `κ ≈ 104`.

### 10.2 Rigorous certified chains (`ω = √m`, full bounds, 6 quintic stages) versus simulation

| m×n | ρ₀ | `S_H` certified ε | `S_H` observed | `S_R` certified ε | `S_R` observed |
|---|---|---|---|---|---|
| 8×32 | 0.2 | 2.44e-2 | 3.2e-3 | 1.41e-4 | 4.2e-6 |
| 16×64 | 0.1 | 1.92e-1 | 1.1e-1 | 3.08e-4 | 4.5e-6 |
| 16×64 | 0.2 | 3.76e-2 | 5.0e-3 | 3.08e-4 | 4.8e-6 |
| 32×128 | 0.2 | 7.40e-2 | 1.6e-2 | 7.17e-4 | 2.8e-6 |
| 32×32 | 0.25 | 6.00e-2 | 1.1e-2 | 6.10e-4 | 6.4e-6 |
| 64×256 | 0.3 | 1.15e-1 | 3.1e-2 | 1.85e-3 | 5.1e-6 |

"Observed" = max over random and clustered spectra of `max_i|σ_i − 1|` of the engine output (binary64 SVD used
only as an oracle). Every singular value of every iterate lies in its certified interval (asserted in the tests).

### 10.3 Calibrated model (`ω = 0.5`, binary32 treated as exact) versus simulation — **model, not theorem**

Measured `‖rn(X) − X‖₂/(u‖X‖₂)`: 0.57 (near-orthogonal `X`, `n = 8m`), 0.84 (square), 0.23–0.34 (spectrum spread
over `[0.05, 1]`), for `m` from 32 to 256 — far below `√m`.

| m×n | ρ₀ | T | `S_H` predicted / observed | `S_R` predicted / observed |
|---|---|---|---|---|
| 64×512 | 0.05 | 7 | 3.97e-3 / 1.9e-3 | 3.93e-6 / 1.2e-6 |
| 128×1024 | 0.05 | 7 | 3.97e-3 / 1.9e-3 | 3.93e-6 / 1.3e-6 |
| 128×1024 | 0.02 | 7 / 6 | 5.53e-3 / 3.5e-3 | 3.93e-6 / 1.8e-6 |
| 256×2048 | 0.02 | 7 / 6 | 5.53e-3 / 3.4e-3 | 3.93e-6 / 1.7e-6 |

For reference, the noise-free greedy coefficients evaluated with `S_H` saturate at `3.5·10⁻³` (≈ `u`) from the third
stage on at both 64×512 and 256×2048. A single calibration constant thus predicts both floors (`≈ 2υ` and `≈ υ²`)
to within a factor 2–3, conservatively.

### 10.4 Noise-free greedy errors (classical recursion, upper-anchored gauge), `ρ₀ = 10⁻³`

| T | 1 | 2 | 3 | 4 | 5 | 6 | 7 |
|---|---|---|---|---|---|---|---|
| d = 3 | 0.9948 | 0.9866 | 0.9657 | 0.9140 | 0.7956 | 0.5681 | 0.2651 |
| d = 5 | 0.9915 | 0.9646 | 0.8598 | 0.5459 | 0.1134 | 9.17e-4 | 4.8e-10 |
| d = 7 | 0.9882 | 0.9327 | 0.6730 | 0.1372 | 1.95e-4 | 7.9e-16 † | — |

† 50-digit recursion (minimax sub-worker; also `C₇(1−ρ₅)⁴ = 7.91·10⁻¹⁶`); the binary64 builder stores `3.3·10⁻¹⁵`, its
resolution floor. Independent 50-digit values of `E_d(ρ)` (brackets of width `< 10⁻⁵⁸`) are in
`benchmarks/b1_minimax/tables.json`; e.g. `E₅(0.1) = 0.4534169054`, `E₅(0.5) = 0.0240466371`.

Constants from the minimax sub-worker (`verify/b1_chainlib.py`): `ρ → 0` slopes `s₃ = 3√3`, `s₅ = 8.5143022738` (root of
`64s³ + 400s² − 4375s − 31250`), `s₇ = 11.8605733605` (`s₃` proved; `s₅, s₇` derived and confirmed to `5·10⁻²⁰`);
gain lemma `R_d(ρ) ≤ (s_d/2)ρ` (proved), i.e. at most ×2.60 / ×4.26 / ×5.93 per stage in the linear regime;
`ρ → 1`: `E_d(ρ) ≈ C_d(1−ρ)^{q+1}`, `C_d = 3/16, 5/64, 35/1024` with a proved two-sided bound for all `ρ`.

## 10.5 Drop-in implementation (Gate 4): `impl/b1_noise_penalised_minimax_chains.py`

```
Q, info = polar_187(G, kappa=100.0)        # kappa >= sigma_1/sigma_min supplied by the caller
Q, info = polar_187(G, rho0=r, nu=nu)      # or a certified design floor r <= sigma_min/nu, nu >= sigma_1 (B5)
Q = polar_fp64(G, rho0)                    # binary64 reference (greedy optimal cubics, closed form)
```

* **Constants.** `SR_TABLE`: seven pre-solved `S_R` quintic chains (stage parameters `(g₀, g₁, g₂, c₀)` in binary32) for
  design floors `ρ₀ ∈ {1/160, 1/128, 1/64, 1/32, 1/16, 1/8, 1/4}` (4–8 stages, calibrated model error `3.9–5.6·10⁻⁶`,
  re-certified in the tests). `PREFIX_TABLE`: binary32 (no (1,8,7) rounding) quintic prefixes from `ρ₀ = 10⁻³` (3 stages)
  and `10⁻⁴` (5 stages) to `ρ ≥ 1/16`. Guard `RHO_ENGINE_MIN = 1/160` (the calibrated `S_R` window, Table 10.1).
* **Safe mode (default `safe=True`).** A binary32 prefix (tabulated quintics, then closed-form optimal cubics) lifts the
  design floor to `safe_floor(m) = max(1/160, 2√m/257)` before any (1,8,7) stage: `‖rn(X) − X‖₂ ≤ u'‖X‖_F ≤ u'√m` for
  `‖X‖₂ ≤ 1`, so no engine rounding can erase a singular value above the floor. Without it, an adversarial
  (tie-coherent) input such as `X₀ = F + θ1hᵀ` (Hadamard `F`, `θ = 2⁻⁹(1 − 2⁻¹²)`, `κ = 64.5`, `m = 64`) loses a singular
  value in the first rounding: calibrated mode returns orthogonality error 1.0, safe mode `4·10⁻⁶` (test
  `test_impl_safe_mode_survives_rank_dropping_rounding`; kill B2-K3 is the same mechanism). `safe=False` (engine from
  `ρ = 1/160`) is faster and correct for generic inputs, not certified.
* **Scale.** Default `ν` = certified binary32 Frobenius upper bound (`γ_{m+n+1}` inflation); `ρ₀ = l₀/(κν)` with
  `l₀ ≤ σ₁` from four binary32 power steps (deflated by `2⁻¹⁰`). The Frobenius overshoot (`≤ √m`) costs about one or two
  stages (gain lemma); a certified Schatten-ladder `ν` from B5 removes it.
* **Tiles.** `BLOCK_M = BLOCK_N = BLOCK_K = 128`: two 16-bit operand tiles + one binary32 accumulator tile = 128 KiB
  ≤ 192 KiB; K-tiles accumulate into the binary32 tile in order; no data-dependent branch inside the loop nest. Per stage:
  2 rectangular + 1 square GEMM (identical count to the textbook Newton–Schulz stage).
* **Measured** (tests, `OMP_NUM_THREADS=1`): `max|σ_i(Q) − 1| ≤ 2·10⁻⁵` (typically `0.6–2.6·10⁻⁶`) for `κ ∈ {8, 10, 100,
  1000}` on `256×1024`, `200×700`, `130×300`, `64×4096`, log-uniform and half/half spectra; the tiled engine GEMM is
  within `γ_k` of the exact product of the rounded operands and bit-identical to the reference stage on a single tile;
  the binary64 path matches the SVD polar factor to `< 10⁻¹¹` (`κ` up to `10⁴`). As stated in §11, `‖Q − Polar(G)‖₂` is
  `≈ ωuκ` (`1.0–2.7·10⁻²` in these runs): orthogonality is certified, distance is conditioning-limited.

## 11. Limitations and open ends

* **Lemma H is pessimistic in early stages.** For the first noise-free quintic stage at `ρ = 0.01`
  (`c = (4.217, −12.308, 9.091)`) the first-order `S_H` model with `ω = 0.5` predicts `0.17`, while the measured stage
  error is `0.0054–0.0095` (`64×256`, `128×1024`): the `|c₃| + |c₅|` weighting does not see the cancellation inside
  `c₃A + c₅A²`. The worst-case horizon of Theorem 2 is therefore conservative for `S_H` in practice; it is a statement
  about the bound, attained only by adversarial rounding.

* **Orthogonality, not distance.** Every certificate here bounds the singular values of the computed matrix
  (`max_i|σ_i − 1|`), not its distance to the exact polar factor `Polar(G)`. The polar map has condition number
  `1/σ_min` (THM-B3, T6.4), so the `O(u)` representation error of the first rounded iterate alone moves the target by
  `O(υ/ρ₀)`; measured direction errors are `6·10⁻³` (`ρ₀ = 0.2`) and `1.1·10⁻²` (`ρ₀ = 0.1`) for chains whose
  orthogonality error is `4·10⁻⁶` (THM-B3, FP3).
* **Exact zeros.** `S_R`'s advantage requires the whole spectrum inside the certified interval. Structural zeros
  (rank deficiency, pre-projected nulling) make the spread around the centre `O(1)` and are *repelled* at rate
  `p'(0) > 1`; use reduced coordinates (THM-B3, FP1–FP2).
* The output of the chain is a binary32 matrix. If it is subsequently *stored* in (1,8,7), that rounding alone
  moves the singular values by up to `ωu`; `S_R` removes the computation error, not the representation error.
* Beyond the certified window (`κ₀ > κ_cert`) nothing can be certified by **any** chain in these models
  (Theorem 2(3), Theorem 1(2)); what real round-to-nearest does there is an empirical question (the directions with
  `σ_i/σ_max ≲ υ` are noise-dominated). This is why the heuristics of the literature (cushioning; `ℓ₀ ≈ u`) exist.
* Proposition 0(ii) (the overshoot guard costs nothing under noise) is a numerical certificate for `S_H` and
  unchecked for `S_R`; where it fails, Theorem 1 still gives the two-sided bound `ε̃_T ≤ minimax ≤ ε_T`.
* `S_R` is analysed for `d ∈ {3, 5}`; the lower-bound side of Theorem 3 (is `Θ(υ²)` optimal for *every* scheme with
  two rectangular GEMMs per stage?) is open. Theorem 2's closed forms are for the first-order functional; the
  rigorous chains use the full bounds.
* The adjoint differentiates the exact polynomial map (straight-through w.r.t. rounding).
* The spectral-norm estimators of B1 part 2 (Kuczyński–Woźniakowski, Gelfand/Schatten ladders) are problem B5.
* Possible earlier composition-optimality statements in Lee–Lee–No–Kim (IEEE TDSC 2022) could not be opened by the
  literature scout; Theorem 1's exact-arithmetic special case is in any event attributed to Polar Express.
