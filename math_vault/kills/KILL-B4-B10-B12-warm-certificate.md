# KILL-B4/B10/B12 — the warm-start update path can certify a wrong subspace

Parents: B4 (`theorems/THM-B4-svdfree-subspace-tracking.md`), B10, B12. Recorded by `math-swarm-2-minimax-bilinear` from the
wave-4 hunter. Reproducers (exit 0 when reproduced): `kills/wave4_hunter/break_B10_K1c.py` (B10 and B4),
`kills/wave4_hunter/break_B12_K2.py` (B12), `kills/wave4_hunter/break_B10_K1b.py`, `break_B10_K1d.py`, `break_B10_K1e.py`,
`break_B12_K2b.py`.

| id | conjecture (dead) | counterexample | measured |
|---|---|---|---|
| B4-K4 | On the warm-start path (`update_subspace` from the previous `U_k, V_k`), `certified=True` implies `sin θ < 10⁻⁶` | Update `dG = σ u vᵀ` with `v ∈ null(G)`, `u ⊥ U_block`, `σ = 1.1–1.5 s_k`: a new dominant direction orthogonal to the warm block. The residual estimate only sees the block, so it converges to the old subspace and certifies it | `est = 2·10⁻⁷`, `certified=True`, `sin θ = 1.0` (B4, B10 and B12 alike). Cold starts (Gaussian sketch) are not affected (300 random cold cases: no false certificate). Fix in progress: randomized a-posteriori probe on the complement before certifying |
| B10-K4 | B10 never costs more exact-tile GEMMs than B4 | Cliff spectrum: a cluster below `s_{k+1}` fills the oversampled block, the rest of the tail at `10⁻⁶` (`ρ_eff ≈ 10⁻¹⁰`); the filter on `[0, θ_l²]` damps the tail only by `1/T_d` while B4's plain step damps it by `ρ_eff` | ratio 0.75 (cold, `k = 4/16`), 0.50 (warm); both certify |
| B10-K5 | B10's no-progress exit caps it at B4's cost in every give-up case | No-gap spectra | give-up 28 vs 7 degrees (ratio 0.22); random no-gap cases 0.16–0.84 |
| B10-K6 | The `ρ_eff ≥ 0.5 ⇒ ≥ 1.5×` scope holds for warm updates | Small warm updates `‖E‖ = 10⁻⁵ s_k` | 1.38 (sweep 1.12, 1.27): the scope is cold starts only |
| B12-K2 | The adaptive slice count saves ≥ 1.25× in measurement on typical cold spectra and never costs more than B10 | Broad sweep; full-rank cold `κ_t = 1` (one extra degree); give-up case | median 1.03, 45 % of cases ≥ 1.25; `κ_t = 1`: 1.03; give-up 0.59 (more expensive); warm / rank-deficient 1.00 |

## Resolution (wave 4, `b10b12` sub-worker; verified by the coordinator)

* **B4-K4 — fixed:** randomized complement probe `impl/subspace_probe.py` (THM-B4 §"Warm-path complement probe") on every warm
  update path; B4's documented warm entry point is `update_subspace_probed` (raw `update_subspace` kept bit-identical, marked
  UNPROBED). 180-case sweep: 0 false certificates; `break_B10_K1c.py` / `break_B12_K2.py` print "NOT reproduced". The `k = 16`
  construction ends `sin θ = 1` uncertified with `est = inf`, `probe_failed = True` (B10/B12; B4's probed entry point certifies it correctly).
* **B10-K4 — fixed:** B4-first regime decision (iterations 0–2 verbatim, filter only when observed plain contraction is slower
  than `cheb_rate`, per-cycle hand-back): cliff cold 0.75 → 1.00; warm 1.00 vs probed B4 (0.91/0.94 vs raw B4 = probe cost).
* **B10-K5 — mostly fixed, measured exception kept:** K1d(ii) 0.22 → 1.11, give-up flat30 1.00; in a 180-case sweep B10 costs
  more than B4 in 12 cases, all with B4 uncertified at `e > 10⁻²` (B10 correct in 4 of them; worst both-fail tie 3.8×).
* **B10-K6 — scope restated:** `ρ_eff ≥ 0.5 ⇒ ≥ 1.5×` is cold-only; warm updates claim `≥ 1.0×` vs probed B4.
* **B12-K2 — fixed/restated:** lock rule makes stall-switch runs bit-identical to B10 (give-up 0.59 → 1.00); never below B10 in the
  sweep; `≥ 1.25×` only on cold graded runs (sweep median 1.29 on cold filtered certified runs, 1.00 overall).

## Wave-5 adversarial pass (`hunter-w5`; reproducers in `kills/wave5_hunter/`, exit 0 + "BROKEN" when reproduced; verified by the coordinator)

| id | conjecture (dead) | counterexample | measured |
|---|---|---|---|
| B4-K5 | With the complement probe, `certified=True` on warm paths implies `sin θ < 10⁻⁶` ("0 false certificates") | `break_B4_probe_flat.py`: `700×1031` rank-200 base (spectrum 1, .46, .22, .1, 20-value shoulder .09–.085, geometric tail), warm block = certified cold `V_block`; `dG = α θ_k u₁v₁ᵀ + Σ_{j=2}^{450} 0.95τ u_j v_jᵀ` with `u_j ∈ null(G_oldᵀ)`, `v_j ∈ null(G_old)` — a hidden direction plus a wide flat complement cluster just below `τ`, so `ρ_⊥ → 1` | B4, B10, B12: 19/19 false certificates (`est 6.5–8.5·10⁻⁷`, `sin θ = 1.0`, probe `μ/τ = 0.965–0.991`); sweep 77/162 at `α ≤ 1.05` (0/54 at `α = 1.1`). The stated miss bound is vacuous (= 1) there, so the bound is not violated — the certification claim is |
| B4-K6 | The probe's miss probability protects against inputs chosen without knowledge of the probe | The probe draws `Ω = default_rng(seed + attempt + 7919)` with default `seed = 0`: a fixed, public sequence. `v₁` chosen orthogonal to the three probe start blocks | `α = 1.5` certified with `sin θ = 1` deterministically although the bound evaluates to `7·10⁻⁴`; on a gap-0.95 flat base the uncertified `est ≤ 100·tol` branch also passes (`est = 6·10⁻⁶` with `sin θ = 1`), so "a small `est` never coexists with a wrong subspace" fails too |
| B10-K7 | With the B4-first guard, B10/B12 never cost more than B4 where B4 certifies | `break_B10_warm_floor.py`: warm updates at the precision floor (THM-B4 `make(300, 700, 16, 0.5, kt=1)` + random `dG`, `‖dG‖ = 10⁻⁶s_k`; rotated tail `k = 4`, gap 0.9). There `est₂/est₁ ≈ 0.9–1.1`, the filter starts with nothing to gain and the `Z`-side stall exit costs one product more than B4 | ratio 0.905–0.932 in 54/72 rotated-tail cases with B4 certified; one case B4 certifies (`est 9.8·10⁻⁷`) while B10/B12 cost 1.10× and return **uncertified** (`est 1.23·10⁻⁶`) — a lost certificate |
