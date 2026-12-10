# HUNT-W5: adversarial audit of A4 (a, b), I4 and I5

Agent `hunt-w5`, coordinator `math-swarm-1-semisep-divergences`, wave 5.

**Method.** I wrote all reference code myself.
- `scratch/coord1/hunt-w5/ref_gdn.py` is the per-step gated-delta-rule oracle. It covers both decay orders and GDN/KDA. It
  has a hand adjoint, complex-step checked to 1.7e-14 (`selftest_ref_gdn.out`), plus binary32 and (1,8,7) per-step
  baselines and a chunk model.
- `ref_cplx.py` is the per-step real-pair complex-diagonal oracle, checked against complex arithmetic to 4e-15
  (`selftest_ref_cplx.out`).
- Dense attention and index oracles are inline in the attack scripts.

Every script lives in `/workspace/claude-work/scratch/coord1/hunt-w5/` and writes its output to the matching `.out`
file (`_v2.out` = re-attack). Snapshots of the attacked versions are in `snap/`. All runs used `OMP_NUM_THREADS=1` and
took under 60 s each. hypothesis 6.170.27 was used.

**Versions attacked:**
- `impl/a4_gated_delta_chunk.py`: 05:49, 05:55, 06:07, 06:11, 06:15, 06:19.
- `impl/a4_complex_diag_scan.py`: 05:51, 05:56, 06:01, 06:04, 06:06.
- `impl/i4_dv_split_attention.py`: 05:45, 05:48, 05:59.
- `impl/i5_fused_varlen_io.py`: 05:42, 05:56, 06:00.

Labels: **PROVED**, **VERIFIED** (script, seed, precision), **MEASURED**, **CONJECTURED**.

## 0. Verdict table

| claim | verdict | evidence (script, seed) |
|---|---|---|
| A4(b) chunked WY forward + 6 cotangents = per-step recurrence (fp64) | **SURVIVED**. 76 grid cases + 120 hypothesis examples (both orders, GDN/KDA, T 1..140, chunk 1..64, beta 0/1e-12/2, zero/parallel/unnormalized keys, g spikes incl. -inf after the fix) <= 1.8e-13. Low: for KDA with d_k = 1, g-bar came back as (T, H), not the (T, H, 1) passed; fixed 06:07 | `a4b_attack.py` (0), `a4b_hypothesis.py` |
| A4(b) (1,8,7) engine at the per-step (1,8,7) level | **REFUTED 05:49**: near-parallel unit keys, beta = 1.99, g = 0, d = 128: o error **13..18** vs 2.8e-2 per-step. **FIXED 05:55** with my repair (Minv 2-slice): 3.7e-2. Residual: near-parallel keys at beta = 1 are 4.3-4.8x the per-step error. THM's "<= 1.6x" claim reaches 1.78x over 16 runs | `a4b_bf16_prec.py`, `a4b_minv_repair.py` (0,1,2), `a4b_bf16_prec_v2.out`, `a4b_np_seeds.py` |
| A4(b) hard reset g = -inf / strong decay | **REFUTED 05:49**: g = -inf NaN-poisons every row of the head, including rows before the reset; g = -1e30 gives finite garbage 0.17-0.41 (fp64 too). **FIXED 05:55** with my repair (clamp at -110): 1.1e-14..1.7e-14 fp64, bf16 at its unspiked level | `a4b_extreme.py`, `a4b_floor.py` (1), `_v2.out` |
| THM-A4: "beta = 1 residual is W S^T cancellation; a 2-slice S cures it" | **REFUTED**: 2-slice S leaves 1.2e-2 unchanged. **Localized + repair verified**: R and Dl both 2-slice in R Dl, plus Dl 2-slice in the S update, gives 2.4e-3 (per-step 2.5e-3). The adjoint has the same residual (6-8x the floor) | `a4b_residual.py`, `a4b_residual2.py` (0,1), `a4b_grad_np.py` |
| THM-A4: "g-bar at the (1,8,7) level (2.4e-3..3.9e-3)" | **REFUTED (scope)**: with non-representable q, k inputs the g-bar error grows with decay strength, to 4.5x the input-rounding floor at -U(0,1) and 17-26x at -U(0,10..30). **Cause verified**: GEMMs use rn(q), rn(k) but the elementwise G-bar terms use the unrounded values. **FIXED 06:11** (q, k, v rounded on entry): g-bar is 0.9-1.5x the floor at every decay. Representable (bf16-stored) inputs were never affected | `a4b_dg_decay.py`, `a4b_dg_diag2.py`, `a4b_dg_repair.py` |
| A4(b) final state vs per-step (decode hand-off) | **MEASURED gap**: 2.7e-3 vs 4.9e-5 per-step (g ~ -U(0,1), representable inputs). Re-rounding of the scaled K, V is the cause. **FIXED 06:15 for GDN** (fold adopted): 3.8e-6. KDA (2.7e-3 vs 9.5e-5 per-step) **FIXED 06:19** with Ozaki-2 operands (my repair): 3.4e-6 | `a4b_state_prec.py`, `a4b_state_prec2.py`, `a4b_state_kda.out`, `a4b_state_kda2.py` |
| A4(b) zero-regression guard vs the per-step form | **MISSING**: there is no guard or plan. The chunk form costs 1.64x the FLOPs and 3x the bytes at d = 128 (9x the bytes at d = 256); no timing model shows a win at N = 1024 | `impl/a4.cost()` |
| A4(b) cost() vs sram_plan at d >= 192 | **NEEDS-REPAIR**: the plan's dv tiles (3 at d = 192, 16 at 512) force K1 to be recomputed per tile (x1.51 / x2.09 FLOPs) or staged through HBM; cost() counts neither | `a4b_tileplan.out` |
| A4(a) rotation reduction, forward + 9 cotangents (fp64) | **SURVIVED**: 80/80 grid configs <= 1.2e-14 (resets, h0, D, clipping, hbar, G < H) + 60 hypothesis examples incl. A11-aligned bounds <= 1.6e-13. theta = 0 is value-identical to A8 in all 3 engines. Odd N is rejected | `a4a_attack.py` (0, 1) |
| A4(a) fp64 parity at production T with large Phi | **REFUTED 05:51**: 5.2e-11 at T = 32768 with theta ~ U(0,3). **FIXED 05:56** (blocked mod-2pi): 5.2e-13 | `a4a_angle_prec.py`, `_v2.out` |
| A4(a) bf16x2 engine | **REFUTED**: 2.9e-6 at theta = 0 but 2.0e-3 for any theta != 0, because the rotated B, C are rounded once. The THM now states it as a limitation. **Fallback verified**: 3 bf16x2 scans on the slices, A8(Bh,Ch) + A8(Bl,Ch) + A8(Bh,Cl), give 5.4e-6 | `a4a_bf16x2.py`, `a4a_bf16x2_repair.py` (0) |
| THM-A4: "theta-bar ~10x error is conditioning, not a defect" | **REFUTED 06:01**: it was 10.5-11.2x the backward-error floor (2^-9 input perturbations), while every other cotangent was at 1.1-1.6x, so it is algorithmic. **Mostly FIXED 06:06** (alg-w5: pairing with the rounded operands): now 2.9x (bf16x1) / 1.8x (bf16x2) | `a4a_thetabar_floor.py` (0), `_v2.out` |
| A4(a) segment isolation of theta-bar | **REFUTED 06:01**: the global reverse cumsum with subtraction carried NaN/Inf from a later segment into every earlier segment's theta-bar, even with segment-aligned A8 bounds. A 1e17-scaled finite later segment wrecked earlier theta-bar. **FIXED 06:04** with a segmented reverse cumsum: 0 leaks with aligned bounds. The default uniform chunks still leak through A8 (THM-A11) | `a4a_nan_seg.py perseg`, `a4a_seg_revcumsum_repair.py`, `_v2.out` |
| I4 two programs agree on lse bit for bit | **SURVIVED** (every config) | `i4_attack.py` (0) |
| I4 o, lse = I1's bit for bit (05:45 docstring; "on full query tiles" in 05:48; verify bf16 bound 2^-21) | **REFUTED**. N = 20/24 at G = 4 differ inside full query tiles, by up to 18 ulp (binary32) / 49 ulp (binary64); segments differ too. The test's own data violates its 2^-21 bound (lse 2.0e-6 at N = 24). Cause: OpenBLAS picks kernels by shape. Repair (verified, 0 words): zero-pad shapes in `I1._mm`. Narrowed in the 05:59 docstring | `i4_ulp.py`, `i4_where.py`, `i4_repro_min.py`, `blas_rowshape.py`, `i4_repair.py` |
| I4 FLOP/intensity model | **REFUTED 05:45** (FLOPs divided by BM: flop_ratio 0.75, intensity 8x low). **FIXED 05:48** | inline |
| I4 > 30 % HBM-byte cut | **REFUTED** without K sharing (20-25 %). Coordinator KILLED I4 (`kills/KILL-I4-dv-split.md`) | `I4.plan` |
| I5 index arithmetic, fused == separate bitwise, oracle, padding never read / exactly 0 | **SURVIVED**: 495 grid checks + 150 hypothesis examples (`i5_hypothesis.py`) (B = 0, T_tot = 0, Tmax = 0, empty rows, H_in 5/130/180, ragged tiles, NaN/Inf garbage in the padding) | `i5_attack.py` (0) |
| I5 `linear_scatter(out=...)` writes into the caller's buffer | **REFUTED 05:42** (low): a non-contiguous `out` was silently not written. **FIXED 05:56** (rejected with ValueError) | `i5_out_view.py` |
| I5 > 30 % of token-wise traffic | **REFUTED** by the impl's own cost(): 10-11 % of a layer, 20-22 % of the first + last projections. Removed bytes were counted for 'padded' plans (fixed 06:00). Coordinator KILLED I5 (`kills/KILL-I5-fused-gather-traffic.md`) | `i5_cost.py` |
| Mutation testing in place (`scratch/coord1/lead/w5_mutations.py`) | **HAZARD**: it writes mutants into impl/ on disk. Concurrent readers imported the mutants twice (06:16, 06:20), and one of my verify runs failed on the "no g clamp" mutant. Mutate a copy instead | §Process hazard |
| A8 uniform-chunk segment isolation (I2 packed scan path) | **Pre-existing, documented in THM-A11**: a NaN in packed sequence 1 makes all of sequence 0's y non-finite when they share a 128-chunk. I2.scan_forward uses this path. Segment-aligned bounds: 0 leaks | `i2_scan_nan_leak.py`, `a8_nan_seg_check.py` |

## 1. Spec-level results (Phase 1, before the impls landed)

- **PROVED (growth bound for the WY matrix).** Take unit keys, scalar or no decay, and 0 < beta_i <= b < 2. Then
  `||T||_2 <= 2b/(2-b)` for `T = (I + strict_lower(diag(beta) Gamma o KK^T))^{-1} diag(beta)`.
  - *Proof.* Write `B = diag(beta)`. Then `B^{-1}L = B^{-1} + strict_lower(G)`, whose symmetric part is
    `(B^{-1} - I/2) + G/2 >= (1/b - 1/2) I`. So `sigma_min(B^{-1}L) >= 1/b - 1/2`, and `T = (B^{-1}L)^{-1}`.
  - Scalar decay is a diagonal similarity `D_a (.) D_a^{-1}` with `a_i/a_j <= 1` below the diagonal, so it only shrinks
    the entries of T.
  - VERIFIED: max ratio 0.967 over 300 random and near-parallel trials (`t_growth.py` seed 0).
  - At beta = 2 the bound is void. Hill-climbing found `||T||_2` = 163 (C = 64; key dimension 1, which embeds into
    d_k = 128), with max |T_ij| = 4.
  - My conjecture max |T_ij| <= max(beta, beta^2), attained in every climb, now follows from PREC-W5's PROVED entry
    formula `T_im = -beta_i beta_m alpha_i k_m^T A_{m+1}...A_{i-1} k_i` with ||A|| <= 1.
  - Unnormalized keys with beta |k|^2 > 2 make T grow like (beta|k|^2 - 1)^n. That is honest, because the recurrence
    itself diverges.
- **My chunk model predicted the impl failure.** Rounding T (or Minv) to (1,8,7) gives 0.6-0.73 relative error on
  near-parallel keys at beta ~ 2, against 0.03-0.04 with T kept in binary32 (`gdn_precision.py` seeds 0, 1).
- **Large cumulative angles.** A plain binary32 cumsum of theta gives up to 5.7e-2 relative error at |Phi_T| ~ 5e4 with
  memory 1e4. Exact angles rounded once to binary32 give ~1e-3. A double-single sum with mod-2pi reduction tracks the
  per-step complex64 recurrence (`cplx_angle.py` seed 0).
- **Spec ambiguity.** The brief's text recurrence `S(D - beta k k^T) + beta v k^T` and its T formula differ (rel 0.16).
  The impl now ships both orders (`selftest_ref_gdn.out`).

## 2. Repairs I proposed that the coordinator adopted (all re-verified on the new version)

| item | repair | before -> after |
|---|---|---|
| A4(b) near-parallel keys | Minv as a 2-slice operand in U, W, Y | o 13..18 -> 3.7e-2 (per-step 2.8e-2) |
| A4(b) g = -inf / -1e30 | clamp g >= -110 | NaN / 0.4 -> 1.4e-14 fp64, unspiked bf16 level |
| A4(a) fp64 at large Phi | blocked mod-2pi accumulation | 5.2e-11 -> 5.2e-13 |
| A4(a) theta-bar isolation | segmented reverse cumsum | 400 leaked entries -> 0 (aligned bounds) |
| I5 `out=` view | reject non-contiguous out | silent drop -> ValueError |
| A4(b) g-bar under strong decay | round q, k, v on entry in 'bf16' | 26x floor -> 1.5x floor |
| A4(b) KDA d_k = 1 g-bar shape | `g2d` flag | (T, H) -> (T, H, 1) |
| A4(b) GDN final state | fold beta, e^{Gl}, e^{G_C-G} into the 2-slice Minv / Dl operands | 2.7e-3 -> 3.8e-6 (per-step 4.9e-5) |
| A4(b) KDA final state | fold beta; Ozaki-2 for the per-channel scaled K operands | 2.7e-3 -> 3.4e-6 (per-step 9.5e-5) |
| I4 / I5 cost models | FLOPs x BM; removed = 0 when 'padded' | flop_ratio 0.75 -> 1.5 |

## 3. Open items (verified repairs available unless noted)

1. **A4(b) residual on near-parallel keys at beta = 1** (4.3-4.8x the per-step error; the adjoint is 6-8x the floor).
   Repair verified (`a4b_residual2.py`): R and Dl both 2-slice in R Dl, plus Dl 2-slice in the S update. That gives
   2.4e-3 vs 2.6e-3 per-step. The THM's "2-slice S" does not help. The adjoint residual is operand rounding too: with
   all GEMMs in Ozaki-2 it is <= 0.9x the floor, g-bar 1.4-3.1x (`a4b_np_adj_diag.py`). The minimal backward split set
   is not yet identified.
2. ~~A4(b) g-bar vs decay strength~~: FIXED 06:11 with my repair (q, k, v rounded on entry; `a4b_dg_decay_v2.out`).
3. **A4(a) bf16x2.** Fallback verified: 3 bf16x2 scans on the (1,8,7) slices of Bt, Ct give 5.4e-6.
4b. ~~A4(b) KDA final-state precision~~: FIXED 06:19 with my Ozaki-2 repair, 2.7e-3 -> 3.4e-6 (`a4b_state_kda_v2.out`).
4. **A4(a) theta-bar** retains a ~3x residual after the alg-w5 fix. A local costate formula is untested.
5. **A4(b) cost and guard.** dv tiles force K1 to be recomputed (x1.51 FLOPs at d = 192, x2.09 at d = 512) and
   cost() omits it. There is no zero-regression guard vs the per-step form.
6. **Uniform-chunk A8.** I2.scan_forward and A4(a) by default leak NaN across packed sequences that share a chunk
   (documented in THM-A11). Pass segment-aligned bounds to fix it.
7. **I4 bitwise vs I1.** Verified shape-padding repair for `I1._mm`. I4 itself is KILLED.

## 4. Spec and claim notes that did not become failures

- A4(b) bf16 shows no error growth at T = 4096 (`a4b_longT.out`).
- KDA under strong per-channel decay, up to -U(0,100), is at the per-step level (`a4b_kda_fwd_bf16.out`).
- At beta = 1.99 with near-parallel keys the adjoint stays at 0.1-0.9x the floor, because that case is ill-conditioned
  (`a4b_grad_np.out`).
- I1 maps a NaN lse to -inf, so a NaN query row reports lse = -inf; o stays NaN. I4 inherits this.
- A4(a) bf16x1 / bf16x2 with segments and aligned bounds: y, hT and all cotangents incl. h0, A_log, dt_bias and theta
  (with hbar) are at 0.5-2.1x the 2^-9 input-perturbation floor (`a4a_bf16_all.out`).
- A4(b) 'additive' (literal) order in bf16 matches the 'fla' order's error levels (`a4b_additive_bf16.out`).
- THM-A4 (06:15) still has stale wording in its §0 status table.
  - Row (a) says "theta-bar ~10x worse (cancelling sum)", but it is now 1.4-3.1x the floor.
  - Row (b) says "g-bar degrades with decay strength", but that was fixed at 06:11.
  - Row (b) gives near-parallel beta = 1.99 as "1.6-1.8x"; it is 1.0x after the 06:15 fold.
  - §4 has the current numbers.

## Process hazard (coordinator tooling)
* **`scratch/coord1/lead/w5_mutations.py` mutates `impl/*.py` in place on disk** (`P.write_text(mutant)`, restored in
  `finally`). While it runs, any concurrent reader imports a mutant. That includes other subagents, other coordinators and
  this hunter. Twice I saw `impl/a4_gated_delta_chunk.py` with the "no q, k, v entry rounding" mutant (`pass`), at 06:16
  and 06:20. One of my verify runs failed `test_gated_delta_rule_hard_reset...` against the "no g clamp" mutant and
  passed on re-run. A SIGKILL or timeout between write and restore would leave a mutant in impl/.
  Repair: mutate a copy instead. Copy impl/ to a temp dir, apply the mutant there, and run pytest with that dir first on
  PYTHONPATH (or monkeypatch the module source in-process). Never write impl/ during a run.

## 5. Regression watch (06:20, latest versions; `run_final.sh` -> `run_final_v2.out`)

| check | result |
|---|---|
| verify A4 | 30 passed (06:19 version) |
| verify I4 + I5 + A8 + I1 + I2 | 219 passed (19.6 s) |
| fp64 suites | A4(b) 76/76 + hypothesis 120/120; A4(a) 80/80 + hypothesis 60/60 |
| I5 attack | 497/497 |
| I4 attack | only the known (narrowed) bitwise-vs-I1 differences; 0 oracle failures |
