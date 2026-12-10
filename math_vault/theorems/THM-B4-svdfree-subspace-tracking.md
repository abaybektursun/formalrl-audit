# THM-B4 — SVD-free top-k singular subspaces to 1e-6 with (1,8,7) contractions: block-fixed-point slicing, shifted CholeskyQR3, Jacobi Rayleigh–Ritz, warm-start tracking

**Problem:** B4 (priority 0). **Worker:** `math-swarm-2-minimax-bilinear` (algorithm, proofs and measurements by the
`b4-krylov` sub-worker; reviewed, made import-clean and registered by the coordinator).
**Drop-in:** `impl/b4_svdfree_subspace_tracking.py` (249 lines, numpy only, no binary64 arithmetic): `topk_subspace`,
`update_subspace` (unprobed), `iterations_needed`; warm entry point `impl/subspace_probe.py` (192 lines):
`update_subspace_probed`, `complement_probe`. **Gate 2:** `verify/test_thm_b4_svdfree_subspace_tracking.py` (23 tests, ≈ 14.5 s).
**Gate 3:** `benchmarks/b4_subspace/cost_model.py` → `results.json`. Kills: `kills/KILL-B4-subspace-shortcuts.md`.

> **Wave-4 adversarial pass — fixed (kills B4-K4, B10-K4/K5/K6, B12-K2 in `kills/KILL-B4-B10-B12-warm-certificate.md`):**
> every warm update path now runs the randomized complement probe (`impl/subspace_probe.py`, THM-B4 §"Warm-path complement
> probe") before returning `certified=True`; a 180-case sweep with the hunter's generator gives **0 false certificates** for
> probed B4, B10 and B12 and 0 certificates lost vs B4. The hunter's reproducers (`break_B10_K1b/K1c`, `break_B12_K2`) print
> "NOT reproduced". With the wave-5 probe the hunter's `k = 16` construction now certifies correctly (`sin θ = 8.9·10⁻⁸`);
> an uncertified warm stop with `est ≤ 100·tol` also runs the probe and reruns on failure, and otherwise reports `est = inf`,
> so a small `est` never coexists with a wrong subspace on warm paths.
> The documented warm entry point is `subspace_probe.update_subspace_probed` (raw `update_subspace` is kept bit-identical
> and marked UNPROBED); probe cost on ordinary updates +3.6–8.3 % FLOPs (asserted `≤ 10 %`).

> **Wave-5 adversarial pass — fixed (kills B4-K5, B4-K6, B10-K7):** the probe is now a three-verdict test (rigorous Frobenius
> verdict, adaptive block-Krylov with a gap-free Chebyshev lemma, undecided ⇒ rerun/cold), draws fresh OS entropy per call (all
> entry points default to `seed=None`), and B10/B12 filter only if `est₂ > EST_ROOM·tol` (`EST_ROOM = 4`). Both wave-5 reproducers
> print "NOT reproduced"; 0 false certificates on the hunter grids and K5 sweeps (THM-B4 §"Warm-path complement probe").

## Key finding

"Two or three (1,8,7) slices plus binary32 accumulation" is **not** enough for `sin θ < 10⁻⁶`: any error that is normwise
in `|G||V|` at level `η` sets a floor `≈ η‖G‖_F/(σ_k(1 − ρ))`, and plain binary32 accumulation gives
`η ≈ u₃₂√n` — far above `10⁻⁶` for `κ_top = 10²…10⁴` and gap 0.95. The fix is a **block-fixed-point Ozaki split with
exact 256-long K-tiles and double-float accumulation across tiles**: the contraction error no longer grows with `n` and its
level `2^{1−9S}` is set by the number of slices `S` (chosen automatically, 3–6).

## Algorithm

`G` is `m×n` binary32; oracle = binary64 SVD of the same `G`. Block size `l = k + p`, default `p = max(16, k)`;
rate per iteration `ρ = (σ_{l+1}/σ_k)²`.

```
normalise G by an exact power of 2; per-entry 2-slice split (hi, lo)                 # coarse phase
V = Gaussian(n, l)       (warm start: V = [V_prev | Gaussian])
for t = 0, 1, ...:
    Y = G V             # coarse: hi*hi + hi*lo + lo*hi (3 GEMMs); fine: S-slice exact tiles -> double-float (hi, lo)
    if t > 0: est = first-order estimate (below); stop if fine and est <= tol/4 (or stalled)
              switch coarse -> fine when est stalls or est < 64 * 2^-16 ||G||_F / s_k,
              S = clip(ceil((1 + log2(64 ||G||_F / (s_k tol (1 - rho)))) / 9), 3, 6)
    U, R = shifted CholeskyQR3(Y)   on the power-of-2 column-scaled block (shift 11(ml + l(l+1)) u32 ||Q||_F^2,
                                    Fukaya et al. 2020); rank-deficient fallback: binary32 eigh of the Gram
    R = W diag X^T                  # Rayleigh-Ritz: sgesdd (coarse) / one-sided Jacobi (fine)
    U = U W;  V = V X
    V, R = shifted CholeskyQR3(G^T U); RR; V = V W; U = U X                           # now G^T U = V diag(S)
return U[:, :k], V[:, :k], S[:k], info{est, certified, iters, slices, q_guard, gemm_flops}
```

Only `l×l` dense factorisations run in binary32 (Cholesky + triangular inverse inside shifted CholeskyQR3; sgesdd or
Jacobi for RR). They stay below the target because each block is column-scaled by exact powers of two before QR: after
RR the columns are graded (`y_j ≈ s_j u_j`), so the scaled block has `κ ≈ 1` and CholeskyQR's orthogonality error
`u₃₂κ²` stays `≈ u₃₂`; one-sided Jacobi is relatively accurate on the column-graded `R` (Demmel–Veselić), resolving the
`k`/`k+1` split to `≈ u₃₂/relgap` instead of `u₃₂σ₁/δ`. **Tiles:** `TM = 128, TN = 64, TK = 256`: `128·256·2 + 256·64·2 +
3·128·64·4 = 196 608` B = 192 KiB (at the limit, asserted).

## Error budget

* **L1 (PROVEN; tested on log-normal data, S = 3…5).** In each `256×256` block of `G` (and each 256-row block of a column of
  `V` or `U`), with `e` the frexp exponent of the block maximum, `unit_i = 2^{e−8−9i}`, `A_i = rint(R_i/unit_i)·unit_i`:
  `|A_i/unit_i| ≤ 256` (so `A_i` is exactly (1,8,7)), `R_{i+1} = R_i − A_i` is exact (Sterbenz), `|R_i| ≤ unit_i/2`, hence
  `|A − Σ_{i<S} A_i| ≤ 2^{e−9S} ≤ 2^{1−9S}·blockmax`.
* **L2 (PROVEN; tested bit-exact).** Every slice-pair product over a 256-long K-tile is a sum of 256 integers of size
  `≤ 2^{16}` in the shared unit, so all partial sums are `≤ 2^{24}`: the binary32 accumulator is **exact in any summation
  order**, with or without FMA (a unit guard `≥ 2⁻¹²⁶` covers blocks below `2⁻⁹⁰ max|G|`).
* **L3 (PROVEN; measured ≤ 0.007 of the bound).** With block maxima `B_G`, `B_V`:
  `|hi + lo − GV| ≤ 2^{1−9S}(B_G|V| + |G|B_V) + (2S(S−1) + 1)2^{−9S}B_GB_V + O(u₃₂²)` (double-float), independent of `n`;
  pairs `i + j ≤ S − 1` are kept: `S(S+1)/2` GEMMs.
* **L4 (PROVEN, from the literature).** Noisy subspace iteration (Hardt–Price 2014; Balcan et al. 2016 for the oversampled
  rate): if `5‖E‖ ≤ ε(s_k² − s_{l+1}²)` per step, then `tan θ ≤ ε` after `O(log(1/ε)/log(1/ρ))` steps. With L3,
  `‖E‖ ≲ c_S2^{1−9S}‖G‖_Fs₁`, i.e. a contraction floor `≈ 2^{1−9S}‖G‖_F/(s_k(1 − ρ))`. The guard constant 64 in the slice
  rule is calibrated (MEASURED), not proven.
* **Storage floor (MEASURED):** binary32 bases floor at `0.7–2.0·10⁻⁷` (worst case `≈ u₃₂√l/(1 − ρ)`).
* **Total:** `sin θ ≤ ρ^q tan θ₀ + F_S + F₃₂`.
* **Incremental update (PROVEN via Wedin):** the warm start has `ε₀ ≤ √2‖dG‖/(s_k − s_{k+1} − ‖dG‖)`, so
  `q_warm ≤ iterations_needed(s_k, s_{k+1}, ε₀) + O(1)`, `iterations_needed = ⌈log(tol/ε₀)/log ρ⌉` (tested with +3 slack).
* **A-posteriori estimate (MEASURED, not a certificate):** compensated residual `r_j = Gv_j − s_ju_j` (double-float `Y` minus
  Dekker TwoProduct), `C = Uᵀr`, `out = r − UC`, `est² = Σ_{j≤k<l} C_{lj}²/(s_j − s_l)² + Σ_{j≤k}‖out_j‖²/(s_j − s_{l,block})²`;
  `est/true ∈ [1.5, 4]` in every test (`certified = est ≤ tol`). A Wedin-form certificate cannot go below
  `u₃₂‖S_k‖_F/δ` with binary32 bases, hence the first-order form; a rigorous certificate via B5-type bounds on
  `‖(I − UUᵀ)G‖₂` is a follow-up.

## Measured accuracy (`sin θ` = max over `U`, `V`; tol `10⁻⁶`)

Cold start, `300×700`, `κ = 10⁴`, top block `κ_t = 10`, by `k` / gap `σ_{k+1}/σ_k` (iterations): `k = 4`: 0.5 → `1.5·10⁻⁷` (9),
0.8 → `1.0·10⁻⁷` (16), 0.95 → `1.2·10⁻⁷` (21); `k = 16`: 0.5 → `7.9·10⁻⁸` (10), 0.8 → `9.0·10⁻⁸` (15), 0.95 → `1.7·10⁻⁷` (19).
`κ_top = 10²`, gap 0.95: `2.0·10⁻⁷` (`S = 4`); `κ_top = 10⁴`, gap 0.8: `1.1·10⁻⁷` (`S = 5`). Non-divisible `257×1031`, `129×300`:
pass. Rank 17/20 with `k = 16` (`l = 32 >` rank): `≈ 8·10⁻⁸`. No gap: `est = 10⁻²`, `certified = False`, `q_guard = 200`
(reported, not claimed). Ritz values: relative error `< 10⁻⁶`. Update path (gap 0.8), `‖dG‖/s_k` → start → final
(iterations): `10⁻⁵`: `6.5·10⁻⁶ → 8.3·10⁻⁸` (5); `10⁻³`: `6.2·10⁻⁴ → 9.5·10⁻⁸` (7); `10⁻¹`: `6.6·10⁻² → 1.1·10⁻⁷` (11).

## Gate 3 — cost model (1 unit = one (1,8,7) GEMM FLOP; binary64 FLOP = 64 units; binary32 non-GEMM FLOP = 16 units; binary64 SVD `4m²n + 22m³` FLOPs)

Per iteration: coarse `12mnl + 96(m+n)l² + 24ml²`; fine `4P·mnl + (6P+60)(m+n)l² + 24ml²` (`P = S(S+1)/2`) + binary32
`14P·mnl/256 + 6S(m+n)l`, plus one slicing pass `6S·mn`; matches the instrumented GEMM count within 35 %.
`k = 16`, `m = N/4`, `n = N`, cold run 8 coarse + 18 fine iterations, `S = 4`:

| N | (1,8,7) GEMM FLOPs | units | SVD64 units | SVD64 / ours | workspace | wire scalars / iter |
|---|---|---|---|---|---|---|
| 1024 | 1.08e10 | 1.38e10 | 4.08e10 | 3.0 | 3.9 MiB | 24 576 |
| 2048 | 3.54e10 | 4.30e10 | 3.26e11 | 7.6 | 13.9 MiB | 40 960 |
| 4096 | 1.26e11 | 1.51e11 | 2.61e12 | 17.3 | 51.8 MiB | 73 728 |
| 8192 | 4.70e11 | 5.65e11 | 2.09e13 | 36.9 | 199.5 MiB | 139 264 |
| 16384 | 1.82e12 | 2.19e12 | 1.67e14 | 76.4 | 783 MiB | 270 336 |
| 32768 | 7.14e12 | 8.61e12 | 1.34e15 | 155.3 | 3102 MiB | 532 480 |

`k = 4`: 5.6, 13.2, 28.8, 60, 123, 248; `k = 64`: 0.2, 1.0, 3.0, 7.8, 17.6, 37.4; warm update (11 fine iterations):
5.8–280×. Wire assumes `G` sharded along `n`: `2ml` (double-float `GV` all-reduce) + `8l²`. **Zero-regression guard
(copy-paste):** use the SVD-free path only if `units < 64·SVD-FLOPs` — true at `N = 1024` for `k = 4, 16` (5.6, 3.0), false
for `k = 64` (0.2; `l = 128 = m/2`), also false for `k = 64` at `N = 2048`; otherwise call the binary64 SVD.

**Wall time (MEASURED, honest).** `1024×4096`, `k = 16`, this CPU, `OMP_NUM_THREADS=1`: binary64 SVD 1.34 s, ours 2.67 s
(26 iterations, `S = 4`, `sin θ = 1.4·10⁻⁷`) — **2× slower on a CPU** (binary32:binary64 throughput 2:1, engine simulated in
numpy). The 10–50× target is a model statement for `1:64`-FP64 hardware; it is met at `N = 4096–8192` for `k = 16` and `k = 4`,
not at `N ≤ 2048`.

## Warm-path complement probe (wave 5; verdict F PROVEN, Krylov lemma PROVEN, miss probability over internal randomness)

A warm start only sees `span(V_prev)`; `est` uses the in-block gap `θ_k − θ_l`, valid only if `‖GP_⊥‖₂` is small
(`P_⊥ = I − V_block V_blockᵀ`). Kill B4-K4 (wave 4): a hidden direction `dG = σuvᵀ`, `v ∈ null(G)`, `u ⊥ U_block`,
`σ = 1.1–1.5 s_k` was certified with `sin θ = 1`. The wave-4 probe (`q = 4` block-power steps, `r = 6`, pass iff `μ ≤ τ`) was then
broken by a wide flat complement cluster just below `τ` (kill B4-K5: `ρ_⊥ → 1`, 19/19 false certificates, miss bound vacuous)
and by its fixed public seed (kill B4-K6). `complement_probe` (`impl/subspace_probe.py`) now returns one of three verdicts, and
only `pass` lets a certificate stand:

* **(F) RIGOROUS, 0 products:** `GᵀU = VS` on the block, so `‖GP_⊥‖₂² ≤ ‖GP_⊥‖_F² ≤ ‖G‖_F² − Σs² = t_F`; pass if
  `t_F + 2⁻¹⁸‖G‖_F² ≤ τ²`. After `j` Krylov degrees the interlacing form `t_F − Σ_{i≥2}μ_i²` is also tested (decides low-rank
  complements).
* **(K) Krylov, PROBABILISTIC:** `K_j = span{Y₀, BY₀, …, B^jY₀}`, `B = P_⊥GᵀGP_⊥`, `r = 6`, coarse 2-slice products (`2j + 1` of
  width `r`), `j ≤ Q_MAX = 16`; **fail** iff `μ − η > τ` (rigorous up to the product allowance `η`: `μ ≤ ‖GP_⊥‖` by interlacing);
  **pass** iff `μ + η ≤ τ` and `ε(c², j) ≤ ε*`, `c = (μ + η)/(θ_k − η)`; undecided at `j = 16` counts as fail. On fail/undecided
  the probe's Ritz vectors replace the trailing block columns and the update reruns (≤ 2 retries, fresh `Ω` each), then restarts
  cold — also for an uncertified stop with `est ≤ 100·tol` whose probe does not pass (every non-passing chain ends in the cold
  start; hunter construction, 72 fresh-entropy runs: 0 false certificates, 0 wrong subspaces returned).
* **Threshold:** `τ = max((θ_k + θ_l)/2, t_max)`, `t_max = θ_k − (θ_k − θ_l)·est/tol` — if `‖GP_⊥‖ ≤ t`, `est`'s out-of-block term
  grows by at most `(θ_k − θ_l)/(θ_k − t)`, so `est ≤ tol` survives for `t ≤ t_max` (without it, rotated-tail updates caused
  2.5–6.5× rerun storms).

**Lemma (PROVEN, exact arithmetic, gap-free, any spectrum):** if `λ₁(B) ≥ θ_k²` and the top Ritz value of `K_j` is `μ`, then
`cos²(v₁, range P_⊥Ω) ≤ ε(c², j) = c²/((1 − c²)T_j(2/c² − 1)²)` (take `y = T_j(2B/μ² − 1)P_⊥Ωx`). **Probability:** for `G`, `V`
independent of `Ω`, `cos² ~ Beta(r/2, (N − r)/2)`, `N = n − l`, and `P(Beta ≤ ε*) ≤ (Nε*/2)^{r/2}/Γ(r/2 + 1)`; the stopping rule
passes only with `ε ≤ ε*` (a fixed threshold), so adaptive `j` is free: `P(pass and ‖GP_⊥‖ ≥ θ_k) ≤ 10⁻⁶/3` per probe, `≤ 10⁻⁶` per
update. `Ω` comes from `SeedSequence(seed).spawn()` — **fresh OS entropy per call when `seed=None` (the default)**, a fresh stream per
attempt; the probability is over this internal randomness, for inputs chosen independently of it. Floating point (not part of the
proof): `η = 2⁻¹⁴√(r(j+1))‖G‖_F`; exact-tile products are used if `η > 0.05θ_k`; rounding of the Krylov iterates is unmodelled.
The cold-start sketch had the same fixed-seed issue (a seed-aware input forced +33 % B4 iterations and made B10 fail, `sin θ = 0.70`):
all entry points now default to `seed=None`; suites pass `seed=0` explicitly.

**Cost** on ordinary updates (`300×700`, `‖dG‖ = 10⁻⁵…10⁻¹ s_k`): the probe stops at `j = 3` (7 width-6 coarse products, 42`mnr`
vs the old 60`mnr`): +1.9/2.6/4.4 % at `k = 16`, +3.0/4.2/9.0 % at `k = 4` (asserted `≤ 10 %`); gray-zone probes (`‖GP_⊥‖ ≈ 0.9t_max`,
`j = 6`) can cost +30–40 % on very short updates. **Result (MEASURED):** `break_B4_probe_flat.py` NOT reproduced (all 19 cases fail
the first probe, `μ/τ = 1.006–1.13`; 18 then certify correctly, 1 ends uncertified with the correct subspace); `break_B10_warm_floor.py`
NOT reproduced; hunter grids (72 rotated-tail + 24 make-warm, seed 0 and fresh entropy): 0 false certificates, 0 reruns; K5 sweep at
`700×1031`, `J = 450`: 0/48 false (old code: 12/16 on small variants); the hunter's seed-aware and flat-cluster re-attack: 0 false
certificates. Tests: the lemma as a deterministic implication on binary64 Krylov runs, `ε*` against scipy's Beta cdf, K5 flat
complement, K6 fresh entropy / seed-aware input, and "certified ⇒ correct; uncertified ⇒ correct or `est = inf`".

**Known defect, not fixed this wave (kill B4-K7):** the coarse 2-slice product computes `a@X + a@rn(X − rn X) + b@rn X`, which
counts `g_h·X_lo` twice (it should be `a@rn(X)`): relative error `≈ 1.6·10⁻³`, not the documented `2⁻¹⁶`. Certificates come from the
fine phase and are unaffected; iteration counts and every measured table reflect the defect (follow-up B17).

## Kills (`kills/KILL-B4-subspace-shortcuts.md`; wave 4: `kills/KILL-B4-B10-B12-warm-certificate.md`)

B4-K1 "2–3 slices + binary32 accumulation reach `10⁻⁶`" (floor `η‖G‖_F/(σ_k(1−ρ))` with `η ≈ u₃₂√n`); B4-K2 fixed `S = 3` at
`κ_top = 10³`, gap 0.8: `1.56·10⁻⁵` (auto `S`: `1.17·10⁻⁷`); B4-K3 oversampling `p = 16` with a flat tail of 24 values equal to
`s_{k+1}` (gap 0.95) reaches only `2·10⁻⁶` after 127 iterations (`p = 32`: `6.9·10⁻⁷` in 26): oversampling must exceed the
near-gap cluster.

## Follow-ups (FRONTIER_QUEUE)

Block-Krylov / Chebyshev-filtered fine phase (fewer `log/log(1/ρ)` iterations on flat tails); adaptive per-iteration `S`;
a rigorous a-posteriori certificate from B5-type upper bounds on `‖(I − UUᵀ)G‖₂`.
