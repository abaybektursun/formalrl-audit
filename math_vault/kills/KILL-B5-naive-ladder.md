# KILL-B5 — naive spectral-norm estimates that undershoot sigma_1 (fatal for noise-free polar chains)

Parent problem: B5 (`theorems/THM-B5-certified-spectral-brackets.md`). Recorded by `math-swarm-2-minimax-bilinear`.
Executable counterexamples: pytest nodes `test_impl_never_undershoots_where_naive_ladder_does`,
`test_impl_bracket_is_one_sided_and_tight` and the Part I nodes `test_precision_*adversarial*` / `test_precision_*naive*`
in `verify/test_thm_b5_certified_spectral_brackets.py` (≈ 4 s). Engine: (1,8,7) operands (`u = 2⁻⁸`), binary32 accumulation.

| id | conjecture (dead) | counterexample | measured |
|---|---|---|---|
| B5-K1 | The Schatten ladder computed naively in the engine, `‖A_J‖_F^{1/2^{J+1}}` (`A₀ = mm(G, Gᵀ)`, `A_{j+1} = mm(A_j, A_j)`), never undershoots `σ₁` | `G = 1_{257×257}` (exactly (1,8,7), `σ₁ = 257`): at every level `257·2^e` rounds to `256·2^e` by ties-to-even, so naive `= 257(256/257)^{1−2^{−J}}` | undershoot `1.95·10⁻³` (`J = 1`), `3.65·10⁻³` (`J = 4`), exactly the formula; certified `ν̂` overshoots by `≤ 1.5·10⁻⁵` |
| B5-K2 | Same, for binary32 inputs that are not (1,8,7) numbers | `G = x·1_{257×257}`, `x = 1 + 2⁻⁸ − 2⁻¹⁶` | undershoot `3.9·10⁻³` (`J = 0`), `7.5·10⁻³` (`J = 4`) |
| B5-K3 | Undershoot needs operand rounding; plain binary32 accumulation is safe | Sequential tree, `m = 8`, `n = 32768`, rows `[1, 2⁻¹², …]`: every `2⁻²⁴` term is lost to ties-to-even, naive `= √m` exactly | undershoot `1 − (1 + (n−1)2⁻²⁴)^{−1/2} = 9.75·10⁻⁴` |
| B5-K4 | A binary32 shifted-Cholesky (Rump-type) test certifies `l₀ ≤ σ_min` with `l₀/σ_min` near 1 for `κ ∈ [1, 10⁴]` | Necessary condition `κ² < 1/(γ_{hG}α(G)² + γ_{m+1}r)` gives `κ < 45` at `m = 8192` even for `r = 1`; measured: no certificate for `κ ≥ 100` (`m = 64`) / `κ ≥ 30` (`m = 256`, any tree) | the certificate stays valid when it exists; binary64 accumulation certifies to `κ ≈ 10⁶` |

All of K1–K3 are inside or beyond the window `τ ∈ [10⁻⁶, 5·10⁻⁴]` in which noise-free quintic chains diverge (kill B1-K3),
so an un-inflated ladder is not a safe pre-scaling. Random Gaussian inputs undershoot by at most `3.1·10⁻⁵` — the
failures are structured (tie-coherent) inputs, which is exactly what a production weight/gradient matrix can be.

## Wave-2 hunter additions (scripts in `kills/wave2_hunter/`, each exits 0 when it reproduces, < 5 s)

| id | conjecture (dead) | counterexample | script |
|---|---|---|---|
| B5-K5 | A relative inflation `(1 + u)^{1/2}` per ladder level (or any `O(u)` relative factor) makes the naive ladder safe | The engine rounds `G` itself: `G = (1 + 2⁻⁸ − 2⁻¹⁸)·1_{2×2}` has `rn(G) = 1`, every level returns 2 while `σ₁ = 2.0078`; a `J + cH` (Hadamard-signed) `511×1024` input with `rn(G) = F` gives `σ₁/ν_j = 1.0198, 1.0317, 1.0356, 1.0359` for `j = 1…4`. The undershoot grows like `2⁻⁸√m`; an **additive** input-rounding term (THM-B5 Theorem L's `δ_G`, or `σ₁(rn G) + ‖G‖_F/257`) is required | `break_J1_J2.py` |
| B5-K6 | The moment probe's failure probability `≤ √(2εm/π)` holds when the probe is evaluated in the engine | `A = (a/m)J`, `a = 1 + 0.999·2⁻⁸`, `m = 512`: `rn(A) = J/m`, the engine sees `λ₁/a`; `k = 16`, `ε = 10⁻⁸`: importance-sampled failure rate 1.088× the bound (15σ above); also `xᵀfl(A^k x)` is not a PSD form (can be negative). The bound holds in exact arithmetic (max ratio 0.999977 over `m ≤ 32768`) — the drop-in evaluates the probe in binary64 | `break_J3.py` |
| B5-K7 | A floating-point Cholesky of `A₀ − sI` that completes certifies `λ_min ≥ s/2` (naive Rump test, `s ≥ 10mu₃₂tr A₀`) | Subnormal: `A₀ = t(6I − J)`, `t = 2⁻¹⁴⁹`, `λ_min = 0`, `s = t`: every `r₁ⱼ² = 2⁻¹⁵¹` rounds to 0 and the test certifies `t/2`. Operand rounding: `G = [[129/128, 1], [c·129/128, c]]`, `c = 1 + 4065·2⁻²⁰` has rank 1 but `rn(G)` is regular: the engine Gram certifies `λ_min ≥ 2.4·10⁻⁶`, truth 0. THM-B5 Theorem C keeps both the `η` underflow term and the operand-rounding term `δ_G` | `break_J4.py` |
