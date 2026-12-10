# THM-B12 — Adaptive per-degree slice count for exact-tile subspace tracking

**Problem:** B12 (follow-up of THM-B4 / THM-B10). **Worker:** `math-swarm-2-minimax-bilinear` (rule, proof, implementation and
measurements by the `b10b12` sub-worker; review and registration by the coordinator).
**Drop-in:** `impl/b12_adaptive_slice_tracking.py` (129 lines; imports `impl/b10`, `impl/b4_engine`, `impl/subspace_probe`;
plugs in through B10's `Engine.slice_rule` hook). **Gate 2:** `verify/test_thm_b12_adaptive_slice_tracking.py` (10 tests, ≈ 8 s).
**Gate 3:** `benchmarks/b12_subspace/cost_table.py` → `results_cost.json`; measured runs → `results.json`.
Kill: `kills/KILL-B12-model-target.md`.

## Answer

The fine phase of B4/B10 runs every `G` / `Gᵀ` exact-tile product at the final slice count `S_tol` (`S(S+1)/2` slice-pair
GEMMs per product, `S = 4–5`) from the first fine degree, although the contraction error only has to stay below the
*current* subspace error. Choosing `S_t` from the running estimate saves **1.40× slice-pair GEMMs (geo-mean over six cold
spectra; 1.28–1.51)** in measurement while keeping `sin θ < 10⁻⁶`, B10's degree count and B10's certificate. The rule with a
worst-case-*proven* constant saves only ≈ 1.07×; the shipped constant `c = 64` is MEASURED-safe (calibrated on THM-B4's slack),
and B4's cost model predicts 1.08–1.21× (not 1.25×).

> **Wave-4 adversarial pass — fixed (kills B4-K4, B10-K4/K5/K6, B12-K2 in `kills/KILL-B4-B10-B12-warm-certificate.md`):**
> every warm update path now runs the randomized complement probe (`impl/subspace_probe.py`, THM-B4 §"Warm-path complement
> probe") before returning `certified=True`; a 180-case sweep with the hunter's generator gives **0 false certificates** for
> probed B4, B10 and B12 and 0 certificates lost vs B4. The hunter's reproducers (`break_B10_K1b/K1c`, `break_B12_K2`) print
> "NOT reproduced". With the wave-5 probe the hunter's `k = 16` construction now certifies correctly (`sin θ = 8.9·10⁻⁸`);
> an uncertified warm stop with `est ≤ 100·tol` also runs the probe and reruns on failure, and otherwise reports `est = inf`,
> so a small `est` never coexists with a wrong subspace on warm paths.
> B12 never costs more exact-tile GEMMs than B10 (180-case sweep: min 1.00); corrected sweep statistics below.

> **Wave-5 adversarial pass — fixed (kills B4-K5, B4-K6, B10-K7):** the probe is now a three-verdict test (rigorous Frobenius
> verdict, adaptive block-Krylov with a gap-free Chebyshev lemma, undecided ⇒ rerun/cold), draws fresh OS entropy per call (all
> entry points default to `seed=None`), and B10/B12 filter only if `est₂ > EST_ROOM·tol` (`EST_ROOM = 4`). Both wave-5 reproducers
> print "NOT reproduced"; 0 false certificates on the hunter grids and K5 sweeps (THM-B4 §"Warm-path complement probe").

## Rule

At fine degree `t`, with `est_t` (B10's estimate), `ρ = θ_l²/θ_k²`, `r = cheb_rate(ρ)`, `S_tol = choose_slices(‖G‖_F, s_k, ρ, tol)`:

```
S_t = S_tol                                                                    if est_t * r <= CLAMP * tol   (CLAMP = 4)
S_t = min(S_tol, clip(ceil((1 + log2(c ||G||_F / (s_k est_t (1 - rho)))) / 9), 2, 6))   otherwise
```

Monotone: B10 only ever raises `S`, so the products that compute the stopping estimate run at `S_tol` — the final slices and
the `certified` flag equal B10's (asserted). Gram products keep `≥ 4` slices (`GRAM_MIN = 4`); warm starts begin at `S = 4`
(no estimate yet), so the gain comes from cold runs; delegated regimes (shape guard, rank-deficient block) are bit-identical to
B10/B4. Copy-paste constants: `C_ADAPT = 64`, `CLAMP = 4`, `S ∈ [2, S_tol]`, `S_HI = 6`, `GRAM_MIN = 4`, `KAPPA0 = 0.5`.

## Proof (PROVEN, first order on top of THM-B4's calibrated constant)

THM-B10: floor `F(S) = δ_A(S)/(1 − ρ)`, `δ_A(S) ≈ (S+1)2^{1−9S}‖G‖_F/s_k`. The rule enforces `F(S_t) ≤ θ·est_t`, `θ = 64/c`.
Noise `δ_j` injected at degree `j` of a cycle reaches its end with relative weight `(γ+1)(d−j)T_j/T_d` (doubled for `j ≥ 1`;
the `U_{d−1−j}` propagation), and the weights sum to `(1 − 1/T_d)/(1 − ρ)` (Fejér identity). With `δ_j = θ(1−ρ)e_j` and
`e_j = e₀/T_j` the total is exactly `θ·2(1−ρ)/ρ·d²·e₀/T_d`, so each cycle contracts by `(1 + 2θd²(1−ρ)/ρ)/T_d`. The final error
stays `≤ (1 + κ₀)×` the noise-free error iff `θ_t ≤ κ₀ρ/(2(1−ρ)q_t²)` (`q_t` = remaining degrees), i.e.
`c_t = 128q_t²(1−ρ)/(κ₀ρ)` — shipped as `c="proven"` with `κ₀ = 0.5`. Both identities are asserted. The `d²` weight is the
worst case (noise exactly at the damping edge).

**Why `c = 64` works (MEASURED):** THM-B4's products sit at `≤ 0.007` of the L3 bound — a `2⁷` slack that covers `2q²/κ₀` for
`q ≤ 4`. That is calibration, not proof: `c = 64` keeps `sin θ < 2·10⁻⁷` and B10's degree count (+1 degree in 1 of 12 sweep
spectra, 0 of 10 in the suite).

## Measured (`300×700`; B10/B12 exact-tile slice-pair GEMMs | all (1,8,7) `G`-product FLOPs; `sin θ < 10⁻⁶` everywhere)

| case | slice-pair GEMMs | FLOPs |
|---|---|---|
| `k = 4`, gap 0.95 | 1.36 | 1.26 |
| `k = 16`, gap 0.8 | 1.46 | 1.36 |
| `k = 16`, gap 0.95 | 1.36 | 1.27 |
| `k = 16`, gap 0.95, `κ = 10²` | 1.28 | 1.22 |
| `k = 4`, gap 0.8, `κ_top = 10⁴` (`S = 5`) | 1.51 | 1.49 |
| flat top, `k = 16` | 1.43 | 1.28 |

Geo-mean **1.40** (asserted `≥ 1.25`). Also: `κ_top = 10⁴`, gap 0.95: 1.57; `257×1031`: 1.09 (+1 degree); `129×300`: 1.25;
gap 0.5: 1.25; warm update `10⁻³`: 1.00; rank 17 (delegated): identical to B10; `c = "proven"`: 1.07. Wider sweep (12 spectra):
1.18–1.61, geo-mean 1.32.

## Gate 3 — cost model (B4 units; same spectra/degree model as THM-B10; estimate log-linear from the coarse switch to `tol`; B10 at `S = 4`)

Slice-pair ratio 1.08–1.21 for `k ∈ {4, 16}` at `N = 2048…32768`, 1.13–1.15 at `N = 1024`; `k = 64`: 1.00 at `N = 1024`
(delegated), 1.05–1.15 otherwise; units ratio 1.00–1.10; asserted `≥ 1.00` in every row (**zero regression, including
`N = 1024`**). The model is more conservative than measurement because the measured estimate falls faster early in the fine
phase.

## Scope after the wave-4 adversarial pass (MEASURED; asserted)

**Lock rule:** if `est ≥ thr` when the slice rule is first called, the coarse→fine switch can only have been stall-triggered,
so the rule returns `S_tol` and keeps B10's rule from then on — such runs are bit-identical to B10 (give-up case 0.59 → 1.00,
flat top `κ_t = 1`: 1.00; asserted `array_equal`). `≥ 1.25×` fewer exact-tile GEMMs holds on **full-rank cold starts with a
graded top block** (`κ_top ≥ 10`, threshold-triggered switch): 1.28–1.57×, geo-mean ≈ 1.37 (asserted per case); flat top,
flat tail and stall-switch runs: 1.00–1.10× (possibly one extra degree); warm starts and delegated runs: 1.00×; the hunter's
60-case random sweep: median 1.03×. B12 never costs more than B10 (`S` is only ever lowered below `S_tol`; when the fine
phase starts inside B4's first iterations the adaptive `S` takes over on the first Chebyshev degree).

**Corrected statistics (180-case sweep, hunter generator; B10/B12 exact-tile GEMMs; `benchmarks/b12_subspace/sweep_w4_seed{1,2,3}.json`,
`sweep_stats.py`):** all cases: min 1.00, q25 1.00, median 1.00, q75 1.09, q90 1.25, max 1.66 (14 % `≥ 1.25`; FLOPs median 1.00,
q90 1.22, max 1.58); both certified (99): median 1.00, q90 1.30, max 1.37 (18 % `≥ 1.25`); **cold, filtered and certified (27):
min 1.09, median 1.29, max 1.37 (67 % `≥ 1.25`)**; graded `κ_top ≥ 10`, full rank (22): median 1.25 (64 % `≥ 1.25`). Suite:
1.25–1.43 (every graded case asserted `≥ 1.25`, flat-top/give-up `≥ 1.0`). Hunter K2b: give-up 1.00, flat tail 1.56, flat top
`κ_t = 1` at `257×1031` 1.11. Accuracy: 3/180 uncertifiable runs (relgap `≤ 10⁻³`) end at `1.5–4.3·10⁻⁶` (B10 `0.8–2·10⁻⁶`).

## Status

PROVEN: the rule form, monotonicity, floor fraction and clamp, the Fejér `d²` identity, the `c_t` sufficiency (first order on
B4's calibrated constant). MEASURED: `c = 64` safety and every ratio. **Target status:** `≥ 1.25×` met in measurement on cold
starts with a graded top block (suite geo-mean 1.40; sweep median 1.29 on cold filtered certified runs, 1.00 over all runs); not met by the conservative cost model (1.08–1.21) nor by the worst-case-proven constant (1.07) — kill
B12-K1.
