# THM-B10 — Chebyshev-filtered fine phase with per-degree Rayleigh–Ritz for SVD-free subspace tracking

**Problem:** B10 (follow-up of THM-B4). **Worker:** `math-swarm-2-minimax-bilinear` (algorithm, proofs, implementation and
measurements by the `cheb-b10` sub-worker; review, adversarial pass and registration by the coordinator).
**Drop-in:** `impl/b10_chebyshev_subspace_tracking.py` (192 lines, numpy only; helpers `impl/b4_engine.py` (91 lines: `Engine`, verbatim B4 loop) and `impl/subspace_probe.py` (101 lines); B4 unchanged):
`topk_subspace_cheb`, `update_subspace_cheb`, `degrees_needed`, `cheb_rate`, `use_filter`; same contract as B4 plus `info`
keys `method` (`'cheb'` / `'b4'`), `fine_products`, `coarse_products`, `exact_tile_gemms`, `cycles`, `damping_b`.
**Gate 2:** `verify/test_thm_b10_chebyshev_subspace_tracking.py` (24 tests, ≈ 17–19 s at load average 7). Kills: `kills/KILL-B10-scope.md`. **Gate 3:** `benchmarks/b10_subspace/cost_table.py`
→ `results_cost.json` (B4 cost-model units); measured runs → `results.json`.

> **Wave-4 adversarial pass — fixed (kills B4-K4, B10-K4/K5/K6, B12-K2 in `kills/KILL-B4-B10-B12-warm-certificate.md`):**
> every warm update path now runs the randomized complement probe (`impl/subspace_probe.py`, THM-B4 §"Warm-path complement
> probe") before returning `certified=True`; a 180-case sweep with the hunter's generator gives **0 false certificates** for
> probed B4, B10 and B12 and 0 certificates lost vs B4. The hunter's reproducers (`break_B10_K1b/K1c`, `break_B12_K2`) print
> "NOT reproduced". With the wave-5 probe the hunter's `k = 16` construction now certifies correctly (`sin θ = 8.9·10⁻⁸`);
> an uncertified warm stop with `est ≤ 100·tol` also runs the probe and reruns on failure, and otherwise reports `est = inf`,
> so a small `est` never coexists with a wrong subspace on warm paths.
> Cost: B10 now runs B4's iterations 0–2 verbatim and starts the filter only when it is predicted to beat plain iteration
> (see "B4-first regime decision"); cliff spectra 0.75 → 1.00, no-gap K1d(ii) 0.22 → 1.11.

> **Wave-5 adversarial pass — fixed (kills B4-K5, B4-K6, B10-K7):** the probe is now a three-verdict test (rigorous Frobenius
> verdict, adaptive block-Krylov with a gap-free Chebyshev lemma, undecided ⇒ rerun/cold), draws fresh OS entropy per call (all
> entry points default to `seed=None`), and B10/B12 filter only if `est₂ > EST_ROOM·tol` (`EST_ROOM = 4`). Both wave-5 reproducers
> print "NOT reproduced"; 0 false certificates on the hunter grids and K5 sweeps (THM-B4 §"Warm-path complement probe").

## Algorithm (PROVEN in exact arithmetic)

`A = GᵀG`, damping interval `[0, b]`, `b = θ_l²` (smallest Ritz value of the `l`-block, clamped `b ≥ 2⁻²⁰θ_k²`),
`L(A) = (2/b)A − I`; recurrence `X₁ = LX₀`, `X_{j+1} = 2LX_j − X_{j−1}` — each degree costs one `G` and one `Gᵀ`
exact-tile product, the same as one B4 iteration. **Rayleigh–Ritz at every degree without breaking the recurrence:**
right-multiplying the pair `(X_{j−1}, X_j)` by the same invertible `M` commutes with the recurrence. One degree:

```
D = power-of-2 column scaling of X_j (applied to X_{j-1} too);  Q, Rx = shifted CholeskyQR3(X_j)
Y = G Q;  Uq, R = CholQR3(Y);  R = W diag(S) Xt^T (one-sided Jacobi)
U = Uq W;  V = Q Xt^T                       (G V = U S exactly)
X_{j-1} <- X_{j-1} D Rx^-1 Xt^T;  Z = G^T U  (A V = Z S);  est = B4 _estimate(Z - V S)
X_{j+1} = (4/b) Z S - 2 V - X_{j-1}
```

Every column stays aligned with one Ritz direction. A plain ChFSI that orthonormalises only after `d` degrees amplifies
the `≈ u₃₂` top-direction contamination of column `k` by `T_d(γ₁)/T_d(γ_k) ≈ (κ_top²)^d` — already `> 1/u₃₂` at `d = 1` for
`κ_top = 10⁴`; per-degree RR removes that loss and gives `est` at every degree (no overshooting degrees).
**`b = θ_l²` with no margin:** Ritz values interlace below the singular values, so `b ≤ s_l² < s_k²` and wanted directions
are never damped; an underestimate of `s_{l+1}²` only slows convergence. Measured: `b > θ_l²` (×1.1–1.3, or the oracle
`s_{l+1}²`) damps the in-block directions `k+1…l`, their Ritz values stop tracking, B4's `est` under-reports and the
flat-tail case misses `10⁻⁶`.

## Noisy-filter floor (PROVEN, first order in the product error; the rest of THM-B4's budget unchanged)

An error `E_j` injected into `X_{j+1}` propagates as `U_{d−1−j}(L)E_j` (Chebyshev polynomial of the second kind,
`|U_m| ≤ m + 1` on `[−1, 1]`); relative to the wanted signal each step contributes `2(γ+1)δ_A T_j/T_{j+1}`, with
`δ_A ≤ c(S+1)2^{1−9S}‖G‖_F/s_k` (THM-B4 L3). Per-cycle floor
`F_d = δ_A(γ+1)[d + 2Σ_{j=1}^{d−1}(d − j)T_j(γ)]/(T_d(γ) − 1)`, and the Fejér-type identity
`(x − 1)[d + 2Σ_{j<d}(d − j)T_j(x)] = T_d(x) − 1` gives **`F_d = δ_A/(1 − b/s_k²)` exactly, for every `d`** — the
plain-iteration floor with `ρ = b/s_k² ≤ θ_l²/θ_k²` (the quantity B4's `choose_slices` uses). Hence the `10⁻⁶` target is
reachable under exactly B4's condition and the slice count `S` does not change; the naive "sup|U|·d" (`d²` per cycle) is
loose. Binary32 storage noise factor `Σ_j(d − j)T_{j+1}/(T_d − 1) ≤ 0.95/(1 − ρ)` never exceeds the plain floor. Both
identities are asserted in the tests.

## B4-first regime decision and cost vs B4 (construction PROVEN; costs MEASURED, asserted)

Iterations 0–2 are B4's, run verbatim through `b4_engine.b4_loop` (bit-identical products and counters; a B4 stop there is
B4's result). The filter starts only if `ρ̂ = θ_l²/θ_k² ∈ [10⁻³, 1 − 10⁻⁶)`, the observed plain contraction `est₂/est₁`
exceeds `cheb_rate(ρ̂)`, `est₂ > EST_ROOM·tol` (`EST_ROOM = 4`; wave 5, kill B10-K7: at the warm precision floor `est₂/est₁`
cannot separate floor noise from real contraction — floor cases `≤ 1.95·tol`, legitimate warm `≥ 48·tol`, cold `≥ 6.5·10⁴·tol`) and
more than `Q_PLAIN = 4` plain iterations are still predicted; otherwise B4's loop continues and
the run **is** B4 (rank-deficient blocks, shape guard `l > m/4`, cliff spectra `ρ_eff ≪ ρ̂`, small warm updates;
`array_equal` to B4 on the rank-deficient tests). Inside the filter a completed fine cycle no better than plain
(`est_end > est_start·ρ̂^d`; compared per cycle because single-degree `est` ratios are non-monotone early) hands over to
B4's loop (B4's `Gᵀ` half-step on `Z`, history carried); the stall exit fires after 3 fine degrees (B10's `Z`-side `est` is
half a step ahead of B4's); no-progress exit (est not halved over a cycle of ≥ 4 degrees, or over 2 fine degrees after a
stall-triggered switch) → `certified=False`, `info["stalled"] = True`. Hunter cases (wave 4): cliff `k = 4/16` cold
0.75 → **1.00**, no-gap K1d(ii) 0.22 → 1.11, K1d(i)/(iii) 1.00, give-up flat30 1.00, rank 5/6/18 1.00 (asserted `≥ 1.0`).
180-case sweep (hunter generator; warm runs compared with the probed B4 entry point): B4/B10 median 1.00 (most runs keep
B4's loop), q75 1.63, q90 2.26; filtered runs median 1.69; 0 false certificates; 0 certificates lost vs B4.
**Exception (MEASURED, not capped): B10 costs more than B4 in 12/180 cases, every one with B4 uncertified at `e > 10⁻²`**
(B4's stall rule gave up early): in 4 of them B10 ends at `4.7–8.4·10⁻⁷` against B4's 0.58–0.83; the rest are both-fail runs
(worst: a tie at `s_k`, 3.8×). An exact "never above B4" cap would need B4's noisy stall point, which is unknown without
running B4, and would discard those correct answers. One case (cliff, gap 0.99, warm) B4 reaches `4.9·10⁻⁷` in 46 iterations
and B10 `1.4·10⁻⁶` in 16 — both uncertified.

## Guards (copy-paste)

Restart schedule `D_SCHED = (1, 2, 4, 8, 8, …)` (refresh `b` at each restart). Filter only if
`10⁻³ ≤ ρ̂ = θ_l²/θ_k² < 1 − 10⁻⁶`, `est₂/est₁ > cheb_rate(ρ̂)` and `> Q_PLAIN = 4` plain iterations predicted (at `ρ = 10⁻³`
the gain `log(1/r)/log(1/ρ)` is 1.2). Floor stop: stop if fine, `est ≤ tol` and `est_t > max(0.3, 2r̂)·est_{t−1}` (else B4's
`tol/4` and stall rules). Shape guard: if `l > m/4`, delegate to B4 bit-identically (`method = 'b4'`; the pair rotation costs
`12nl²` = `0.3l/m` of the per-degree products). Warm updates: certified stops pass `subspace_probe.complement_probe`
(THM-B4). Step model: `degrees_needed` accumulates `log T_d(γ)`, `γ = 2/ρ − 1`, over `D_SCHED`; asymptotic rate
`r = ρ/(1 + √(1 − ρ))²` per degree vs `ρ` for plain iteration.

**Block Krylov (considered, not implemented).** Block Golub–Kahan has a similar rate (`≈ exp(−2√(1−ρ))` per degree) but its
Lanczos residuals form by cancellation in binary32: an absolute `u₃₂s₁` error on the projected matrix gives Ritz error
`≈ u₃₂s₁/(s_k − s_{k+1})` = 1.2·10⁻⁵ at `κ_top = 10`, gap 0.95 (misses `10⁻⁶`); recovering B4's graded accuracy needs an
explicit `GQ_K` of width `ql` (+50 % products, `(m+n)ql` storage). Chebyshev with per-degree RR gives the larger saving.

## Speedup scope: set by `ρ_eff = (s_{l+1}/s_k)²`, not by the gap (MEASURED; asserted; cold starts only)

The gain is governed by the rate parameter of the oversampled block, `ρ_eff = (s_{l+1}/s_k)²` (`l = k + p`). Measured before
the wave-4 B4-first guard (`ρ_eff`: B4/B10 ratio): 0.124: 1.28, 0.127: 1.26, 0.207: 1.49, 0.232: 1.29 (flat top, hunter case
a), 0.301: 1.72, 0.310: 1.87, 0.349: 1.52, 0.367: 1.93, 0.375: 1.89, 0.387: 1.70, 0.390: 1.42 (flat top, `κ = 10²`), 0.398:
1.81, 0.416: 1.93, 0.429: 1.85, 0.506: 2.05, 0.539: 1.80 (flat top), 0.551: 2.13, 0.700: 2.38, 0.810: 2.71. **`≥ 1.5×` on
every spectrum with `ρ_eff ≥ 0.5`** (wider sweep 1.80–2.71; on the 38-spectrum set from `ρ_eff ≥ 0.39`); `0.3 ≤ ρ_eff < 0.5`:
graded top blocks (`κ_top ≥ 3`) 1.52–2.05, flat top blocks 1.42–1.65; `ρ_eff < 0.3`: 1.12–1.87. A gap `s_{k+1}/s_k ≥ 0.8`
does **not** imply `ρ_eff ≥ 0.5` (flat top `k = 16`, gap 0.8: `ρ_eff = 0.23`, ratio 1.29 — kill B10-K1). The guard costs up
to 0.25 on cold suite cases (`k = 4`, gap 0.8: 1.87 → 1.62; others 1.66–1.87; `κ = 10²`, `k = 16`, gap 0.95: 2.51;
`129×300`: 1.49 → 1.32, assertion relaxed to 1.3). **Post-guard rerun** (`benchmarks/b10_subspace/results_measured.json`,
38 cold spectra, 1 thread): `ρ_eff ≥ 0.5` (12 spectra) **1.75–2.83×** (min: flat top `k = 16`, gap 0.95, `κ = 10²`); every
spectrum with `ρ_eff ≥ 0.393` is `≥ 1.5×` (flat top at 0.390: 1.42×); overall min 1.12× (`k = 4`, gap 0.5, flat top,
`ρ_eff = 0.099`); give-up sweep 1.00–2.10× (several give-ups now run B4's loop exactly). Certification: B4 certifies and B10
not in 1/38 (B10 `sin θ = 1.6·10⁻⁷`, also uncertified before the guard); the reverse in 1/38. **Warm updates** are claimed only
`≥ 1.0×` vs the probed B4 entry point (small updates mostly keep B4's loop: `‖dG‖ = 10⁻⁵s_k` gives 1.00 vs probed B4, 0.94 vs
raw B4 = the probe overhead) — kill B10-K6. The suite pins `OMP_NUM_THREADS = OPENBLAS_NUM_THREADS = 1` before importing numpy
(iteration counts depend on the BLAS thread count) — run each suite on its own.

## Measured (`300×700`, ratio = B4/B10 exact-tile GEMM FLOPs counting all `G` products in both phases; every `sin θ < 10⁻⁶`; pre-guard unless stated)

* `κ = 10⁴`, `κ_t = 10`: `k = 4`: gap 0.8 1.87 (post-guard **1.62**; B4 16 iterations / B10 10 degrees pre-guard), 0.9
  1.70 (19/12), 0.95 1.85; `k = 16`: 0.8 1.72 (15/10), 0.9 1.89 (18/11), 0.95 1.93 (19/11). Post-guard: 1.62–1.87.
* `κ = 10²`, `k = 16`: gap 0.8 2.05, 0.95 2.38 (post-guard 2.51). `κ_top = 10²`, gap 0.95: 2.13; `κ_top = 10⁴`, gap 0.8: 1.81
  (`S = 5`).
* Non-divisible `257×1031`: 1.93; `129×300`: 1.49 (post-guard 1.32). Gap 0.5: 1.26 / 1.28. Ritz values: relative error
  `< 1.5·10⁻⁷`. Rank-deficient blocks: exactly B4 (ratio 1.00); with `κ_top = 10⁴` and rank 6 / 20: 1.40.
* Flat tail (24 values equal to `s_{k+1}`, `p = 16`): B10 reaches `sin θ < 10⁻⁶` in 33 degrees where B4 reaches only `2·10⁻⁶`
  in 127 iterations (kill B4-K3); 1.36× better than B4's passing configuration (`p = 32`) — but `est` stays above `tol`
  there (not certified; `est/true ≈ 10`).
* Update path, pre-probe, vs raw B4 (`‖dG‖/s_k = 10⁻⁵ / 10⁻³ / 10⁻¹`): 1.13 / 1.30 / 1.50; `‖dG‖ = 0.5s_k`: 1.72. Cluster with
  relgap `10⁻³` at `k` (unreachable floor `≈ u₃₂/relgap`, both uncertified): 1.52, `e = 2·10⁻⁶` vs B4 `8.5·10⁻⁶`.
* Ablation: floor-stop rule alone 1.13–1.28; filter alone 1.49–1.87 (`κ = 10⁴`), up to 2.5 (`κ = 10²`).

## Gate 3 — cost model (B4 units; `m = N/4`; +3 overhead iterations for both methods; with the B4-first guard)

| N | gap 0.8 | gap 0.9 | gap 0.95 |
|---|---|---|---|
| 1024 | 1.27–1.28 | 1.36–1.38 | 1.38–1.47 |
| 2048 | 1.49–1.50 | 1.77–1.79 | 1.86–1.88 |
| 4096 | 1.70–1.81 | 2.03–2.04 | 2.40–2.41 |
| 8192 | 1.90 | 2.41–2.42 | 3.05–3.06 |
| 16384 | 1.97 | 2.93 | 3.65 |
| 32768 | 2.10 | 2.80 | 4.05 |

(`k ∈ {4, 16}`; `k = 64`: 1.00 at `N = 1024` — delegated to B4, zero regression — 1.00–1.10 at `N = 2048`, up to 3.05 at
`N = 32768`.) The units ratio is `≥ 1.00` in every row (asserted). **Target status:** `≥ 1.5×` holds in measurement for
`ρ_eff ≥ 0.5` on cold starts; the gap-based model gives `≥ 1.5×` for every gap at `N ≥ 4096`, for gaps `≥ 0.9` at `N = 2048`
(gap 0.8: 1.49–1.50, asserted `≥ 1.45`), and 1.27–1.47 at `N = 1024`. B10 costs no more than B4 except the measured give-up
exception above (B4 uncertified in every such case).
