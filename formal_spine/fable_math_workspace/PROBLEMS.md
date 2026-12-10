# Wave-2 Pure Mathematics Formalization Suite (19 Theorems across 5 Modules)

All definitions and target propositions are frozen in `MathCert/Statements/P1..P5.lean`.

## P1 — Combinatorial Best-Fit-Decreasing (`MathCert/Proofs/P1_BinPacking.lean`)
1. `P1_HalvingLemma`: `1 ≤ w ≤ r → r % w ≤ (r - 1) / 2 ∧ (r % w) + 1 ≤ (r + 1) / 2`.
2. `P1_RunSweepEquiv`: Item-by-item smallest-`(res, idx)` placement (`refRun`) equals ascending-`(res, idx)` sweep (`sweepRun`) for any run `(w, n)`.
   - *Proof hint:* Induction on `n` keeping the invariant that feasible bins processed so far have residual `< w`, the active bin `b_j` has residual `r_j - t*w ≥ w` strictly smaller than all later feasible bins when `t > 0`, and once all initial feasible bins drop below `w`, newly opened capacity-`C` bins receive `⌊C/w⌋` items each.
3. `P1_RecordBound`: On valid strictly decreasing runs, IS-BFD emits `T` records with `T ≤ N`, `T ≤ D*(D+1)`, and `T ≤ D*(2 * Nat.log 2 (C + 1) + 2)`.
   - *Proof hint:* Each record covers `≥ 1` item (`T ≤ N`). Each run adds at most 2 intervals (`≤ 2D` total intervals created), and each full visit halves `r + 1` by `P1_HalvingLemma`, so an interval can undergo at most `Nat.log 2 (C + 1)` full visits (`Φ(ivs) = ∑ Nat.log 2 (r + 1)` drops by `≥ 1` per full visit, increases by `≤ 2 * Nat.log 2 (C + 1)` per run).
4. `P1_PhaseSplitEquiv`: The heap-free Phase-Split state machine (`psRunAll`) emits the exact same record list as `isRunAll`.
   - *Proof hint:* Maintain the invariant between runs: `(st_ps.stack ++ st_ps.buckets)` is a permutation of `st_is.intervals`, `st_ps.stack` is sorted by `Interval.lexLe` and contains exactly the intervals with `res ≥ w_prev` (or all with `res ≥ w` after `psTransition w`), and `st_ps.buckets` holds only intervals with `res < w`. Every partial split produces `res - k*w ∈ [w, res)` which lies strictly below every remaining stack residual, so prepending preserves sortedness.

## P2 — Exponential-Family Divergence Monoids (`MathCert/Proofs/P2_DivergenceMonoids.lean`)
5. `P2_ForwardMonoidIdentities`: Exact 1-pass additive monoid identities for KL, Jeffreys, α-affinity, and entropy-weighted KL.
6. `P2_JSDNonNegativeTwoPass`: Termwise non-negative decomposition of `kl p m` and `kl q m` via `φ(t) = e^t - 1 - t ≥ 0`.
7. `P2_JSDShiftStationarity`: `J(s) = skewJSD`, `J'(s) = 0`, `-1/4 ≤ J''(s') < 0` everywhere, and `0 ≤ skewJSD - J(s') ≤ (s' - s)² / 8` (via Taylor's theorem / mean value theorem on `J'`).
8. `P2_JSDRationalLinearIndependence`: On any nonempty open interval `(a, b)`, `∑ c_t (ℓ(d + s_t) - ℓ(d₁ + s_t)) = 0` for distinct `s_t` implies `c = 0`.
   - *Proof hint:* Differentiate in `d` to get `∑ c_t * (1 - lam / (lam + β_t * e^d)) = 0` where `β_t = (1 - lam) * e^(s_t)` are distinct and positive. Clear denominators on the infinite set `u = e^d ∈ (e^a, e^b)` to obtain a polynomial `P ∈ ℝ[X]` vanishing on `(e^a, e^b)`, hence `P = 0` (`Polynomial.eq_zero_of_infinite_isRoot`); evaluate `P` at the distinct real roots `u = -lam / β_r` to deduce `c_r = 0`!
9. `P2_PilotIdentity`: Exact pilot identity `∑ p_i φ(y_i - x_i + c) = kl p q + φ(c - s) ≥ kl p q`.

## P3 — Truncating Block-FMA Error Bounds (`MathCert/Proofs/P3_TruncatingAccum.lean`)
10. `P3_ProfileConstants`: Exact rational checks `Δ(4,0) = 8 u`, `Δ(8,1) = 9 u`, `Δ(16,2) = (19/2) u`.
11. `P3_Lemma1_OneBlock`: Sharp per-block bound `|X - d| ≤ Δ(N, neab) * A` and nonnegative two-sided bound `(1 - Δ) X ≤ d ≤ X`.
    - *Proof hint:* The addend `x*` attaining `binExp x* = E` is already a multiple of `2^(E - 23)`, hence an exact multiple of `q = 2^(E - 23 - neab)` and suffers `0` alignment truncation loss! At most `N` remaining addends are truncated, each losing strictly `< q`, so `|X - s| ≤ N * q` (in fact `< N * q` if any is lost). For `rz24(s)`, `|s - d| ≤ 2^(e_s - 23) - q` (since `s` is a multiple of `q`!). Split on `e_s ≤ E` (giving `(N + 2^neab - 1) * q`, with `2^E ≤ A`) versus `e_s ≥ E + 1` (giving `N * q + 2^(e_s - 23) - q = (N - 1) * q + 2^(e_s - 23)`, with `2^(E + 1) ≤ |s| ≤ A` and `2^e_s ≤ |s| ≤ A`!).
12. `P3_Thm2_ChainBound`: Multi-block induction `((1 + Δ)^B - 1) ∑ R_b`, Higham inequality `(1 + Δ)^B - 1 ≤ B Δ / (1 - B Δ)`, and nonnegative `(1 - Δ)^B ∑ P_b ≤ ĉ_B ≤ ∑ P_b`.
13. `P3_LemmaT_PromotedIndex`: Higham inequality `(1 + Δ)^Bt * (1 + u)^(T - 1) - 1 ≤ θ / (1 - θ)` for `θ = Bt * Δ + (T - 1) * u < 1`.

## P4 — Noise-Penalized Minimax Odd Polynomials (`MathCert/Proofs/P4_MinimaxPolar.lean`)
14. `P4_KKTGlobalOptimality`: Weak duality certificate `t' ≤ t` from `∑ lam = 1`, `δ' ≥ υ ∑ w_j s_j c'_j`, and stationarity.
15. `P4_StandardStallAndHorizon`:
    - Sufficiency: combine lower constraint at `x = ρ` with `ρ` times upper constraint at `x = 1`.
    - Necessity: take `c_0 = 1`, `c_j = -s` (`s > 0` small enough that `p_s(x) = x - s x^(2j+1)` is increasing on `[0, 1]`, e.g. `s ≤ 1 / (2j + 1)`), normalize by `b + δ = (1 - s) + υ w_j s`!
    - Cubic window & horizon: `g_1(ρ) = ρ(1 - ρ) > υ w₁ ↔ (ρ - 1/2)² < (1 - 4 υ w₁)/4`.
    - Collapse: show `g_j(ρ) ≤ j * g_1(ρ)` (since `1 - ρ^(2j) = (1 - ρ²)(1 + ρ² + ... + ρ^(2j-2)) ≤ j (1 - ρ²)` on `[0, 1]`) and `g_1(ρ) ≤ 1/4 ≤ υ w₁`, then invoke stall sufficiency!
16. `P4_CentredQuadraticFloor`: Algebraic cubic bounds on `[1 - ζ, 1 + υ]`, `r ≤ 2 ζ` (since `ζ ≥ υ`), `rR ≥ 1 - (1 - a + 2 δ_R)`, and explicit `e0 = 4 υ²` closure for `0 < υ ≤ 1/64` (`nlinarith`).

## P5 — Two-Product Oblivious Rounding Bounds (`MathCert/Proofs/P5_TwoProductRounding.lean`)
17. `P5_HiLoImpossibility`:
    - If `g = 0`, take `a = 1`.
    - If `g ≠ 0`, let `c = b0 / |g|` and choose `e ∈ ℤ` with `2^e ≤ c < 2^(e+1)`. Take `m_mid = (257/256) * 2^e` if `c ≤ (257/256) * 2^e`, else `m_mid = (257/256) * 2^(e+1)`. In both cases `c ≤ m_mid < 2 * c`, and `m_mid = (128 + 1/2) * 2^(e'-7)` is the exact midpoint of consecutive `𝔽_8` points `128 * 2^(e'-7)` and `129 * 2^(e'-7)` with `dist(m_mid, 𝔽_8) = (1/257) * m_mid` (almost `2×` larger than `2⁻⁹ * m_mid = (1/512) * m_mid`!). Setting `a = ⌊(m_mid / c) * 2^23⌋ / 2^23 ∈ 𝔽_24 ∩ [1, 2)` perturbs `a * c` by at most `2⁻²³ * c`, preserving `|p1 * g - a * b0| > 2⁻⁹ * (a * b0)` for every `p1 ∈ 𝔽_8`!
18. `P5_SterbenzExact`: Classical Sterbenz lemma on `InDyadic p`.
19. `P5_PropB_TightBound`: Exact 3-term identity (`ring`), tight triangle-inequality bound, and exact equality attainment at `(-u, u, -u, u + u32)`.
