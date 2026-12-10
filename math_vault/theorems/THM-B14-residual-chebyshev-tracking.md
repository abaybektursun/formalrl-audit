# THM-B14: residual-recurrence (R-ChFSI) Chebyshev degrees for exact-tile subspace tracking. The floor does not move; the inner degrees drop to S = 3

**Problem:** B14 (priority 1, follow-up of THM-B10/B12). **Worker:** `math-swarm-2-minimax-bilinear` (b14 sub-worker).
**Drop-in:** `impl/b14_residual_chebyshev_tracking.py` (243 lines, numpy only; imports `impl/b10`, `impl/b4_engine`,
`impl/subspace_probe`, B4 helpers; nothing shipped was modified): `topk_subspace_res`, `update_subspace_res`,
`use_residual`, `res_cap`. Same contract as B10, plus `info` keys `kinds` ('f' = full S_tol degree, 'r' = residual degree),
`residual_products`, `residual_tiles`, `full_tiles`, `slice_pair_gemms` (fine + 3-GEMM coarse), `side_flops_187`.
`s_res=None` runs B10's iteration bit for bit (asserted). **Gate 2:** `verify/test_thm_b14_residual_chebyshev_tracking.py`
(14 tests, 7.3-8.6 s at load average 5-13). **Gate 3:** `benchmarks/b14_subspace/cost_table.py` → `results_cost.json`;
measured: `benchmarks/b14_subspace/measured.py` → `results_measured.json`. Kills: `kills/KILL-B14-residual-recurrence.md`.

## Answer

The residual recurrence does **not** remove THM-B4/B10's floor. **(PROVEN)** The error made in forming R₀ = AX − XΛ reaches
the filtered block through the divided difference of T_d. At the damping edge this is exactly THM-B10's Fejér identity, so a
resync product at S slices gives the same floor δ_A(S)/(1 − ρ) as running every degree at S. Without resyncs the error is
permanent drift. So the resync needs S_tol (kill B14-K1). What the recurrence does buy is that all **other** degrees of a
cycle can run their two products on the residual at **S = 3** (6 slice-pair GEMMs instead of 10-15). Their errors are
proportional to |R|, so they leave no floor; they only cap the cycle contraction at 2c₃ε₀/(1 − ρ).

To get there with binary32 storage, two fixes were needed (kill B14-K3):
- **Storage fold.** Every storage rounding of X (a compensated update plus exact-tile rotations) is folded into the next
  product operand, so the tracked (R, P) describe the stored X exactly. Without it, using `_mm32` rotations, the floor is
  2-3·10⁻⁷ and certificates are lost; correctly rounded rotations alone give 1.7·10⁻⁷, and with the fold 1.2-1.5·10⁻⁷.
- **Galerkin projection.** R_V ← (I − VVᵀ)R_V. Without it κ_top = 10⁴ diverges at the in-block u₃₂²κ³ rate.

**Results (MEASURED, 300×700 and non-divisible spectra, seed 0, OMP=1):**
- vs B10: **1.21-1.40× fewer slice-pair GEMMs, geo-mean 1.34** on the 12 cold spectra that B10 certifies (1.31 over all 13);
  all correct and certified wherever B10 certifies on these 12 (measured; hunter sweeps: see Certificates below).
- vs B12: 0.93-1.21× on those 12, geo-mean 1.06. The ≥ 1.3× target against B12 is **not reached**. Obstruction, kill B14-K2: two S_tol
  degrees per run are mandatory, and B12 already runs the early fine degrees at S = 3.
- Cost model (B12's degree model): B10/B14 = 1.36-1.51× for k ∈ {4, 16} at every N ≥ 1024; 1.00 where k = 64 is delegated or
  guarded; zero regression at N = 1024 (asserted).

**Resync with the final probe-fix (wave 5).**
- The regime decision now goes through B10's `eng=`/`cheb=` hooks (added by probe-fix), so B14 has no copy of it left
  (the module dropped from 249 to 243 lines). Outputs are array_equal to the pre-hook version on 3 runs, and the regenerated
  `results_measured.json` is identical to the previous run.
- The residual products and rotations now use `b4_engine.mm_fine`, bit-identical to `B4._mm_fine`; verified array_equal
  before and after on 3 runs.
- The probe and `probed_update` are imported: info keeps `est`, the full-l `sigma` and `V_block`, and defaults are seed=None.
- B4's coarse-product double count (probe-fix finding (a)) is left as is, in B4 and B14 alike, to keep bit-identity.
- Rerun with explicit seeds: the suite, `break_B4_probe_flat.py`, `break_B10_warm_floor.py` and
  `break_B14_highkappa_stall.py` all pass or print "NOT reproduced".

**Independent confirmation (wave 5).**
- **sym-w5** (sympy + 50-digit mpmath; scripts in `scratch/math-swarm-2/wave5/sym/t1_*.py`) proved the floor exactly, not
  only to first order. The fixed points of any residual-form iteration are the zeros of the computed residual
  fl(AX) − XΛ, because an exact-tile product of a zero operand is exactly 0. The floor is therefore δ_R/(1 − ρ), measured at
  2.78·10⁻¹⁰ = 10⁻¹⁰/0.36 against 2.78·10⁻³ for the plain filter at δ_lo = 10⁻³. sym-w5 obtained the same identity as
  Lemma DD (their I1). They also showed that the paper's per-cycle form, with one RR per cycle, fails on graded top blocks
  (d ≤ 2 at κ_top = 10², d = 1 at 10⁴, in binary32), which is why B14 keeps B10's per-degree RR and rotates the residual
  pair.
- **lit-w5** (arXiv:2503.22652v5): the paper's Thm 3.4 bound ‖Δ_k‖ ≤ (γ_m η_k + ζη̃_k)‖R‖ treats R as exact, and the
  production paper arXiv:2605.30128 keeps R and Λ_k in FP64 "ensuring that the R-ChFSI convergence bound holds". Same
  conclusion as Theorem 1. lit-w5's per-cycle slice-pair model needs d ≥ 6 (S_tol = 4) or d ≥ 3 (S_tol = 5) for 1.3×,
  consistent with the corollary below.
- **Leak (sym-w5, measured in B14).** Oversampling columns k+1..l never converge. Their residual-product errors leak into
  the wanted columns through the RR map M, leaving a floor c_leak·δ_G with c_leak = 10⁻⁴-3·10⁻³. In B14 this shows up as a
  floor about 1.3× B10's on near-gap shoulder spectra: in the probe-flat construction at 700×1031, the estimate stalls at
  1.0·10⁻⁶ against B10's 7.5·10⁻⁷. Running the oversampling columns at S_hi would remove the leak, but it costs (l − k)/l of
  the saving; it is not shipped. The stall rule after a residual phase (below) lets B10 degrees reach B10's floor, and that
  case then certifies with no cold restart.
- **Stall after a residual phase (hunter W5, `kills/wave5_hunter/break_B14_highkappa_stall.py`, kill B14-K5).** At
  κ_top = 10⁵, gap 0.85 (S_tol = 6), one cap-limited residual cycle shifts the restart phase (cycles [3, 2, 4] vs B10's
  [1, 2, 4, 8]). B10's single-degree stall test then fired on a within-cycle est bump (2.4·10⁻⁵ → 4.8·10⁻⁵): sin θ = 2.1·10⁻⁵,
  uncertified, while B10 certifies at 1.4·10⁻⁷. Fix: once a residual degree has run, the full-degree stall exit uses only
  full estimates. It fires either at a cycle end without a (1+ρ)/2 gain over the cycle, or when 3 consecutive full degrees
  give no new best. B10's rule is untouched before the first residual degree, so s_res=None stays bit-identical. Now: 1.6·10⁻⁷,
  certified, 1.06× fewer FLOPs than B10. The κ_top = 3·10⁴, gap 0.9 case is uncertified for both; B14 ends at 1.8·10⁻⁷
  against B10's 4.0·10⁻⁷, at 1.21× B10's FLOPs.

## Algorithm (fine phase; coarse phase, B4-first decision, guards and probe: B10 verbatim)

Notation: A = GᵀG; Λ = diag(θ²) holds the Ritz values of the previous degree; b = θ_l²; L(x) = 2x/b − 1; β = 4/b (2/b at
the first degree of a cycle). One residual degree is:

```
W = R + E/beta                                      # E = exact storage error of the stored X (fold)
GW = G W  (S_RES = 3 exact tiles);  AW = G^T GW (S_RES = 3)      # the only two G products: 2 x 6 slice-pair GEMMs
R  = beta AW - 2 R_v - R_p - E Lam     (first: beta AW - R_v - E Lam)      # residual of the stored X
P  = P_v (beta Lam - 2) - P_p + beta GW (first: P_v (beta Lam - 1) + beta GW)   # left image G X, no G Q product
D = power-of-2 column scaling of (X, X_p, R, R_v, P, P_v)
Rx = CholQR3(X);  Uq Ry = CholQR3(P Rx^-1);  Ry = W S Xt^T (one-sided Jacobi, graded: B4)
M = Rx^-1 Xt^T;  (V, E_v) = X M,  (X_p', E_p) = X_p M     # S_ROT = 4 exact tiles: stored value + exact rounding error
K = M o (Lam_i - S_k^2) (entrywise = Lam M - M S^2);  R_v' = [R X][M;K],  R_p' = [R_v X_p][M;K],  P_p' = P_v M
est, R_v' = B4 first-order estimate on R_v'/S, and (I - V V^T) R_v'          # Galerkin projection
X' = V (beta S^2 - 2) + beta R_v' - X_p'  (TwoProduct/TwoSum)  ->  E' = stored - exact = c E_v - E_p - rounding
```

**Cycle structure.** A cycle starts at a restart degree, which is a full B10 degree: G Q and Gᵀ U at S_tol, B10's certifying
estimate. That degree also performs the resync R_V = (compensated Z − VS)S, Galerkin-projected, with E_V = 0. The rest of the
cycle consists of residual degrees and is planned to end at e_end = max(tol/4, CAP_K·res_cap·ε₀), capped at D_RES_MAX = 12.
A tracked estimate never stops the run; a stop rule, a tracked stall, or est·r̂ ≤ tol/4 cuts the cycle, so the next degree is
a full restart and certificate.

**Tiles.** These are THM-B4's: (TM, TN, TK) = (128, 64, 256), 192 KiB, binary32 exact K-tiles, double-float across tiles.
S_RES = 3 uses the nested prefix of G's block-fixed-point split, so G is never re-sliced. The rotations are l×l with a single
K-tile (l ≤ 256).

## Theorem B14 (PROVEN; exact identities verified in binary64 to 10⁻¹¹ in the test)

**Lemma DD.** For x ∈ [−1, 1] and y > 1:
- Ψ_d(x, y) := U_{d−1}(x) + 2Σ_{j=1}^{d−1} U_{d−1−j}(x) T_j(y) = (T_d(y) − T_d(x))/(y − x);
- Σ_{u<s} U_{s−1−u}(x) U_u(y) = (U_s(y) − U_s(x))/(2(y − x)).

At x = 1 the first identity is THM-B10's Fejér identity (x − 1)[d + 2Σ(d − j)T_j] = T_d − 1. The proof uses generating
functions together with 2T_j = U_j − U_{j−2}.

**Theorem 1 (resync / R₀ error: the floor that remains).** Assume the recurrence is exact except for an error e in R₀. Then
X_d − T_d(L(A))X₀ = 𝒟_d(e), where 𝒟_d has the (μ, λ_i) eigen-entry (T_d(L(λ_i)) − T_d(L(μ)))/(λ_i − μ). The drift
D_j = e T_j(L(Λ)) grows with the signal, so without a resync the error is permanent. For the out-of-block part of column i
(μ ≤ b), the relative error lies in

  [(1 − 1/T_d), (1 + 1/T_d)]·|e_i|/(λ_i − b).

For an S-slice product, |e_k| ≈ (s_k + s_{l+1})·c(S+1)2^{1−9S}‖G‖_F (because Gᵀ(US − GV) + (Z − GᵀU)S). This is exactly THM-B4/B10's
floor δ_A(S)/(1 − ρ). The resync therefore needs S_tol (THM-B4's choose_slices), and the floor does not move.

**Theorem 2 (residual degrees: no floor, a contraction cap).** An error e_t injected into R_t reaches X_d as
(U_{d−t}(L(λ)) − U_{d−t}(L(μ)))/(λ − μ)·e_t. For a residual product, |e_t| ≤ (4/b)c_S‖G‖_F(2s_{l+1})|R_t|, and
|R_t,out| ≤ λ_k ε₀ (out-of-block residual components never grow). The relative contribution is therefore
≈ c_S ε₀ U_{d−t}(γ)/((1 − ρ)T_d(γ)) ≈ c_S ε₀/((1 − ρ)T_t); the first residual degree dominates. The end-of-cycle error is

  ≤ ε₀(1/T_d + 2c_S/(1 − ρ)) + floor(resync).

This is shipped as res_cap = 2C_RES(S+1)2^{1−9S}‖G‖_F/θ_l/(1 − ρ). With C_RES = 1 it is the THM-B4 L3 bound form; the
measured contamination is 0.04-0.26 of it at κ_top = 10³-10⁴ (MEASURED).

**Lemma S (storage).** Suppose X_{t+1} is stored with error F while R is untouched. Then X_d gains F·U_{d−t−1}(L(Λ)): the
error grows at the column's own rate, is never damped, and carries no 1/(1 − ρ) factor. The fix is exact algebra:
R(X + E) = β·A(R + E/β) − 2R − R_p − EΛ and P(X + E) = … + β·G(R + E/β). The fold therefore costs no extra product, and the
tracked (R, P) describe the stored X exactly. E is formed from TwoProduct/TwoSum and from the lo parts of exact-tile rotations.

**Lemma G (in-block amplification).** An in-block error c along v₁ in column k of R_V is multiplied by βθ₁² in the next R.
Cancelling it in R̂M + X̂K leaves u₃₂βθ₁²|c| in every direction, a growth of ≈ u₃₂κ_top²(4λ_k/b) per degree. The resync's
in-block error is ≈ u₃₂s₁s_k, from Gᵀ applied to the RR's left residual. This blows up for κ_top ≳ 10³ (MEASURED at
κ_top = 10⁴: 3.2·10⁻⁴ → 2.4·10⁻³ in one degree). The projection (I − VVᵀ)R_V is exact in exact arithmetic (VᵀR_V = 0 for a
Ritz residual), and it removes c before the multiplication by A.

**Corollary (cost bound, kill B14-K2).** Let F be the number of fine degrees, L the number of them that B12 runs at
S_tol = 4, and S_res = 3. Then

  B14 ≥ 2·2P(S_tol) + (F − 2)·2P(3) = 12F + 16,    B12 ≤ 12(F − L) + 20L.

So B12/B14 ≥ 1.3 requires L ≥ 0.45F + 2.6 (with L = F/2, F ≥ 52). At S_tol = 5 it requires L ≥ 0.2F + 2.6 (F ≥ 9).

## Guards and constants (copy-paste)

| constant | value | meaning |
|---|---|---|
| `S_RES` | 3 | residual products: 6 slice-pair GEMMs (B10: S_tol = 4-5 → 10-15) |
| `S_ROT` | 4 | exact-tile l×l rotations (gives the exact rounding error needed for the fold) |
| `CLAMP` | 0.25 | residual degree with est·r̂ ≤ tol/4 → the next degree is a full restart (certificate) |
| `C_RES` | 1.0 | res_cap calibration (bound form; ≥ 4× the measured value) |
| `CAP_K` | 4 | planning margin: cycles end at max(tol/4, CAP_K·res_cap·ε₀) |
| `D_RES_MAX` | 12 | longest residual cycle |
| `RES_GAIN` | 0.5 | a cycle delivering < 50% of its planned log-gain → B10 degrees for the rest of the run |
| `OVER_N`, `OVER_M` | 76, 24 | extra rotation FLOPs per residual degree: (76n + 24m)l² |

Further rules:
- `use_residual` admits residual degrees iff 2(S_tol(S_tol+1) − 12)mn ≥ (76n + 24m)l, i.e. only when they save B4 units.
- Residual cycles require ≥ 2 planned residual degrees (d_plan ≥ 3), a fine S_tol restart, and B10's filter range.
- The first fine degree after the coarse→fine switch is a full restart.
- A certifying full degree that does not stop switches off residual degrees.
- A stall on tracked estimates only cuts to a full degree; B10's stall rule runs on full-degree estimates.
- Inherited from B10: the regime decision including `EST_ROOM` (kill B10-K7), the shape guard, and the warm-path complement
  probe (`subspace_probe.probed_update`, imported, so its wave-5 adaptive probe and fresh seeds apply).
- The regime decision is B10's own code: B14 calls `B10._run(..., eng=ResEngine, cheb=<B14 residual loop>)`. The plain-B4
  exit returns B10's info, and B14 adds its keys there. Bit-identity is still tested: s_res=None equals B10 on cold and
  cliff runs, and B14 = B10 = probed B4 on the wave-5 warm-floor cases, both at s_res=None and at the default.
- After a residual phase, the stall exit compares full estimates per cycle or over 3 full degrees (no new best); it never
  uses a single-degree bump (kill B14-K5).
- `certified=True` only on a full degree.

## Gate 3: cost model (B4 units; B12's spectra and degree model: m = N/4, k_t = 10, κ = 10⁴, S_tol = 4)

Each cell gives slice-pair GEMMs B10/B14, slice-pair GEMMs B12/B14, units B10/B14, and the full + residual degree split.

| N | gap | k = 4 | k = 16 | k = 64 |
|---|---|---|---|---|
| 1024 | 0.8 | 1.36 / 1.18 / 1.11 (2f+4r) | 1.36 / 1.18 / 1.07 (2f+4r) | 1.00 / 1.00 / 1.00 (delegated) |
| 2048 | 0.8 | 1.40 / 1.16 / 1.19 (2f+5r) | 1.40 / 1.24 / 1.15 | 1.00 / 0.92 / 1.00 (use_residual false) |
| 4096 | 0.8 | 1.40 / 1.16 / 1.23 (2f+5r) | 1.40 / 1.24 / 1.21 | 1.36 / 1.18 / 1.07 |
| 8192 | 0.8 | 1.43 / 1.21 / 1.29 (2f+6r) | 1.43 / 1.21 / 1.27 | 1.40 / 1.24 / 1.16 |
| 16384 | 0.8 | 1.43 / 1.21 / 1.29 | 1.43 / 1.21 / 1.29 | 1.40 / 1.24 / 1.21 |
| 32768 | 0.8 | 1.43 / 1.21 / 1.30 | 1.43 / 1.29 / 1.30 | 1.43 / 1.29 / 1.28 |
| 1024 | 0.9 | 1.40 / 1.24 / 1.13 | 1.36 / 1.18 / 1.07 | 1.00 / 1.00 / 1.00 |
| 4096 | 0.9 | 1.45 / 1.26 / 1.27 (2f+7r) | 1.45 / 1.26 / 1.24 | 1.36 / 1.18 / 1.07 |
| 32768 | 0.9 | 1.49 / 1.32 / 1.34 (2f+9r) | 1.49 / 1.32 / 1.34 | 1.45 / 1.32 / 1.27 |
| 1024 | 0.95 | 1.36 / 1.18 / 1.11 | 1.36 / 1.18 / 1.06 | 1.00 / 1.00 / 1.00 |
| 4096 | 0.95 | 1.45 / 1.26 / 1.25 | 1.45 / 1.26 / 1.22 | 1.36 / 1.18 / 1.06 |
| 16384 | 0.95 | 1.51 / 1.37 / 1.35 (2f+11r) | 1.51 / 1.37 / 1.34 | 1.45 / 1.32 / 1.23 |
| 32768 | 0.95 | 1.42 / 1.30 / 1.30 (4f+11r, cap → 2 cycles) | 1.42 / 1.30 / 1.30 | 1.49 / 1.38 / 1.29 |

The full 54-row table is in `results_cost.json`. Asserted: B10/B14 ≥ 1.00 in slice-pair GEMMs and in units in every row
(**zero regression, including N = 1024**), and ≥ 1.3 for k ∈ {4, 16}. The `conservative` variant, which makes the OVER − 1
overhead degrees full, gives B10/B14 = 1.15-1.38. **Caveat:** B12's model underestimates B12 (THM-B12: model 1.08-1.21×,
measured 1.28-1.51× vs B10), so the model's B12/B14 column (1.16-1.38) overstates B14 against B12. The measured figure vs B12
is 1.06 (geo-mean, B10-certified cases).

## Measured (`results_measured.json`; slice-pair GEMMs of the fine G products; sin θ = max(U, V) vs binary64 SVD)

Columns: case, ρ_eff, sin θ B14 / B10, certified (B14, B10, B12), GEMMs B14 / B10 / B12, B10/B14, B12/B14, all G-product
GEMMs incl. coarse B10/B14, B4 units B10/B14, and the degree sequence (`kinds`).

| case | ρ_eff | sin θ B14 / B10 | cert | GEMMs B14/B10/B12 | B10/B14 | B12/B14 | all GEMMs | units | kinds |
|---|---|---|---|---|---|---|---|---|---|
| k = 4, gap 0.8 | 0.31 | 1.1e-7 / 9.8e-8 | 111 | 88/120/96 | **1.36** | 1.09 | 1.27 | 1.16 | `fffrrrrf` |
| k = 4, gap 0.9 | 0.39 | 1.4e-7 / 1.4e-7 | 111 | 88/120/96 | **1.36** | 1.09 | 1.26 | 1.15 | `ffffrrrrf` |
| k = 4, gap 0.95 | 0.43 | 1.5e-7 / 1.7e-7 | 111 | 100/140/108 | **1.40** | 1.08 | 1.29 | 1.17 | |
| k = 16, gap 0.8 | 0.30 | 1.3e-7 / 1.1e-7 | 111 | 76/100/76 | **1.32** | 1.00 | 1.23 | 1.09 | `fffrrrf` |
| k = 16, gap 0.9 | 0.38 | 1.5e-7 / 1.1e-7 | 111 | 88/120/82 | **1.36** | 0.93 | 1.27 | 1.10 | |
| k = 16, gap 0.95 | 0.42 | 1.4e-7 / 1.6e-7 | 111 | 88/120/96 | **1.36** | 1.09 | 1.26 | 1.10 | |
| k = 16, gap 0.8, κ = 10² | 0.51 | 1.4e-7 / 1.1e-7 | 111 | 100/140/108 | **1.40** | 1.08 | 1.28 | 1.10 | |
| k = 16, gap 0.95, κ = 10² | 0.70 | 1.6e-7 / 1.6e-7 | 000 | 208/200/160 | 0.96 | 0.77 | | | (all uncertified; post-residual stall rule +40) |
| k = 4, gap 0.8, κ_top = 10⁴ (S_tol = 5) | 0.40 | 1.9e-7 / 2.4e-7 | 111 | 240/330/284 | **1.38** | 1.18 | 1.36 | 1.29 | `frrfrrrff` |
| k = 4, gap 0.95, κ_top = 10² | 0.55 | 2.4e-7 / 1.6e-7 | 111 | 132/180/160 | **1.36** | 1.21 | 1.29 | 1.17 | |
| 257×1031 | 0.37 | 1.0e-7 / 1.0e-7 | 111 | 120/160/114 | **1.33** | 0.95 | 1.28 | 1.15 | |
| 129×300 | 0.21 | 9.9e-8 / 9.6e-8 | 111 | 116/140/124 | 1.21 | 1.07 | 1.18 | 1.03 | `frrrff` |
| k = 4, gap 0.5 | 0.13 | 7.9e-8 / 7.6e-8 | 111 | 64/80/64 | 1.25 | 1.00 | 1.18 | 1.11 | |
| cliff k = 4 (hunter W4) | ≈0 | 1.1e-7 / 1.1e-7 | 111 | 90/90/90 | 1.00 | 1.00 | 1.00 | 1.00 | B4 loop |
| cliff k = 16 | 0.62 | 2.3e-7 / 1.4e-7 | 111 | 124/180/140 | **1.45** | 1.13 | 1.33 | 1.12 | |
| flat top k = 16, gap 0.8 | 0.23 | 1.2e-7 / 1.1e-7 | 111 | 76/100/84 | **1.32** | 1.11 | 1.20 | 1.08 | |
| flat top, gap 0.95, κ = 10² | 0.54 | 3.1e-7 / 3.0e-7 | 000 | 184/160/160 | **0.87** | 0.87 | | | (all uncertified; post-residual stall rule +40) |
| flat tail 24, gap 0.95 | 0.90 | 3.2e-7 / 3.0e-7 | 000 | 324/400/316 | 1.23 | 0.98 | | | (all uncertified) |
| no gap, rank 32 = l | 0 | 5.8e-7 / 6.4e-7 | 000 | 84/80/80 | **0.95** | 0.95 | 0.96 | 0.87 | `frrf` (give-up) |
| give-up flat30, gap 0.99 | 0.98 | 0.78 / 0.78 | 000 | 90/90/90 | 1.00 | 1.00 | 1.00 | 1.00 | B4 loop |
| rank 6/17/20 | 0 | 6.5e-8-9.4e-8 | 111 | identical to B10 | 1.00 | 1.00 | 1.00 | 1.00 | B4 loop |
| cluster relgap 10⁻³ | 0.35 | 7.2e-6 / 3.5e-6 | 000 | 136/100/96 | **0.74** | 0.71 | | | (unreachable floor; 3-degree plateau rule) |

**Summary.**
- Cold spectra with a gap: 1.21-1.45× vs B10 (geo-mean 1.34 on the 12 that B10 certifies, 1.31 over all 13); vs B12
  0.93-1.21× (geo-mean 1.06).
- **B14 costs more than B10 only in runs that no method certifies:**
  - cluster relgap 10⁻³: 1.36×;
  - hunter κ_top = 3·10⁴: 1.21×;
  - flat top κ = 10²: 1.15×;
  - no-gap: 1.05× (2.1× before the tracked-stall cut);
  - κ = 10², gap 0.95: 1.04×.

  The post-residual stall rule needs 3 non-improving full degrees, which is the price of not exiting on a single-degree bump
  (kill B14-K5). The same rule lets the 700×1031 probe-flat case certify without a cold restart.
- Probe-flat (`kills/wave5_hunter/break_B4_probe_flat.py`, 700×1031, α = 1.02/1.05, 6 cases): 0 false certificates, all
  certified at 2.3-3.4·10⁻⁷ with no cold restart, 1.11-1.27× fewer FLOPs than B10.
- **Certificates (MEASURED over the tested sets only, not a guarantee).**
  - No false certificate in any set: the suite, the probe-flat cases, and hunter-w5's two 144-run sweeps
    (`scratch/math-swarm-2/wave5/hunter/e_b14_shoulder.py`, both parts) rerun on the current version.
  - Suite: B14 certifies in all 12 runs that B10 certifies.
  - Shoulder sweep (k 4/8, κ_top 10-10⁴, gap 0.88-0.97, clusters at the block edge): 0 lost, 23 gained. 22 of the gains are
    tol-edge flips with both errors below 10⁻⁶; in 1, B10 returned a wrong subspace. B14 is never less accurate than B10.
    Both-certified runs: median 1.19× fewer FLOPs than B10; 2 of 25 cost 1.06× and 1.10× more, at est within 4% of tol.
  - Large-κ sweep (k 4/8/16, κ_top 3·10⁴-3·10⁵, gap 0.6-0.9): 0 lost, 0 gained, 0 runs where B14 is accurate and B10 is not;
    115 both-certified runs at median 1.00× (the cap mostly disables residual degrees at κ_top ≥ 3·10⁴), 1 at 1.03× more.
  - Before the K5 fix the same sweeps gave 3 lost / 19 gained (shoulder) and 2 lost (large-κ).
  - Of the 96 shoulder runs that neither method certifies, B14 costs more in 76. In 52 of those, B14 returns the correct
    subspace (≤ 10⁻⁶) where B10 gives up at sin θ = 0.2-0.8, at 4.9-10.3× B10's FLOPs. In 15, both are correct but
    uncertified (1.02-1.2×). In 9, both are wrong (1.09×, one extra degree). In none is B14 wrong and B10 right.
  - The coarse→fine switch cut changes the restart phase even when the cap then plans no residual cycle, which is why
    all-'f' B14 runs can differ from B10.
- Accuracy is B10's: 0.8-2.4·10⁻⁷.

**Warm (gemm FLOPs B14 / B10 / probed B4).**
- ‖dG‖ = 10⁻⁵ and 10⁻³ s_k, and the warm cliff: identical to probed B4 (B4 loop, EST_ROOM).
- 0.1 s_k: 1.88 / 2.20 / 2.88 ·10⁹ (1.17× vs B10). 0.5 s_k: 1.24× vs B10.
- Hunter K1c hidden direction (k = 4 gap 0.8 σ = 1.5; k = 4 gap 0.95 σ = 1.1; k = 16 gap 0.8 σ = 1.5): probe → rerun, all
  correct (7.6·10⁻⁸-1.3·10⁻⁷) and certified, 1.07-1.14× vs B10.
- Wave-5 hunter `break_B10_warm_floor.py`: "NOT reproduced" for B14.

## Kills (`kills/KILL-B14-residual-recurrence.md`)

- **B14-K1 (PROVEN):** "the residual recurrence removes the floor". It does not, by Theorem 1.
- **B14-K2 (PROVEN bound + MEASURED):** "≥ 1.3× fewer GEMMs than B12". Not reachable on fine phases shorter than about 52
  degrees at S_tol = 4 (measured 1.05).
- **B14-K3 (MEASURED):** naive R-ChFSI with binary32 storage. Floor 2.2-2.9·10⁻⁷, 3 of 10 suite runs uncertified, κ_top = 10⁴
  diverges. Fixed by the fold and the projection.
- **B14-K5 (hunter W5, fixed):** "B10's single-degree stall exit is safe after a residual cycle". It fired on a within-cycle
  bump at κ_top = 10⁵ (sin θ 2.1·10⁻⁵ vs B10's 1.4·10⁻⁷). The exit is now per cycle, or no new best over 3 full degrees.
- **B14-K4 (MEASURED):** "S_res = 2 is better". The cap forces extra resyncs: 1.00-1.67× vs B10 (geo-mean 1.34 vs 1.33 at
  S_res = 3), no consistent gain.

## Status

**PROVEN:** Lemma DD, Theorems 1-2 and Lemmas S/G (first order on THM-B4's product model; exact identities asserted), the
corollary bound, and bit-identity at s_res=None.

**MEASURED:** C_RES calibration, every ratio, accuracy, warm/adversarial behaviour, and the cost-model degree structure.

**Target:**
- ≥ 1.3× fewer slice-pair GEMMs than **B10** at sin θ < 10⁻⁶: met in measurement on cold graded spectra (geo-mean 1.34 on the 12
  that B10 certifies; 10 of them ≥ 1.3, the exceptions being 129×300 at 1.21 and gap 0.5 at 1.25) and in the model (1.36-1.51 for k ≤ 16), with zero
  regression at N = 1024.
- Against **B12**: not met (kill B14-K2).
