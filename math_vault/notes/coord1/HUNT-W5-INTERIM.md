# HUNT-W5 interim (hunt-w5, coord1 wave 5) — confirmed impl failures, updated as they land

All scripts: `/workspace/claude-work/scratch/coord1/hunt-w5/` (outputs in matching `.out`), snapshots in `snap/`.

## A4(a) (`impl/a4_complex_diag_scan.py`, versions 05:51, 05:56, 06:01, 06:04, 06:06)
1. SURVIVED (fp64): y, hT and all 9 cotangents (x, dt, dt_bias, A_log, D, h0, B, C, theta) vs my per-step real-pair
   oracle with complex-step derivatives: 80/80 configs (seeds 0, 1; T in {1, 5, 64, 129, 300}, (H, G) in {(2,1), (4,2),
   (3,3)}, N in {2, 4, 6}, segments none / random / every token / last token alone, h0, D, dt clipping, hbar, chunk 16/32/64,
   theta scale 0.1 / 3 / 300) (`a4a_attack.py`). theta = 0: y, hT and every cotangent value-identical to impl/a8 in fp64,
   bf16x1, bf16x2 (B-bar / C-bar come back as float64 in the bf16 engines: dtype only). Odd N rejected.
2. **REFUTED (medium): the rotation trick collapses the bf16x2 engine to bf16x1 accuracy.** Representable x, B, C,
   T = 4096: bf16x2 rel error 2.9e-6 at theta = 0 but **2.0e-3 for any theta != 0** (theta ~ U(0, 1e-3) already), vs
   bf16x1 2.9e-3 (`a4a_bf16x2.py` seed 0). Cause: Bt = R(-Phi) B, Ct are binary32 values fed to A8 GEMMs as if
   representable (one (1,8,7) rounding of every Bt, Ct entry). Repair: in bf16x2, pass Bt/Ct through A8's 2-slice split
   (split operand) in every GEMM that consumes B or C, or ship only bf16x1 for A4(a) and say so.
   **Fallback VERIFIED** (`a4a_bf16x2_repair.py`): y is bilinear in (Bt, Ct) for fixed x, dt, so
   y = A8(Bh, Ch) + A8(Bl, Ch) + A8(Bh, Cl) with representable slices (Bl Cl ~ 2^-18 dropped). That is 3 bf16x2 scans
   and gives 5.4e-6..5.6e-6 for theta ~ U(0, 1e-3..3), vs 1.9e-3..2.0e-3 for the impl (theta = 0 level: 2.9e-6). The same
   linearity gives the cotangents (sum the three calls' B-bar / C-bar).
3. Minor (fixed 05:56): fp64 parity degrades with |Phi_T| (the binary64 cumsum of theta): T = 32768, theta ~ U(0, 3), long memory:
   **5.2e-11** (> the 1e-11 charter tolerance); theta ~ U(0, 100): 3.0e-9 (`a4a_angle_prec.py`). Repair: reduce mod 2 pi
   inside the running sum (per chunk: local cumsum + carried start angle reduced mod 2 pi, or A8's _ds_cumsum style).
   Hardware note: the docstring's "accumulated in binary64" must not become a plain binary32 cumsum in a port: that gives
   5.7e-2 at |Phi_T| ~ 5e4 and memory 1e4 (`cplx_angle.py`); double-single + mod 2 pi gives per-step accuracy.
   **FIXED 05:56** (blocked mod-2pi accumulation): 5.2e-11 -> 5.2e-13; theta ~ U(0, 100): 7.6e-12 (`a4a_angle_prec_v2.out`).
4. **REFUTED (medium) at 06:01: theta-bar breaks segment isolation.** `theta_bar = rc[:-1] - rc[end_of]` with rc a GLOBAL
   reverse cumsum. Any NaN/Inf theta, ybar, B or C in a later segment turns theta-bar of **every earlier segment**
   non-finite (400/400 entries at t < 200; per-segment A8 bounds, so A8 is clean there; `a4a_nan_seg.py perseg`). Even
   finite: a later segment scaled 1e17 makes the earlier segments' theta-bar 100 % wrong (cancellation;
   `a4a_seg_revcumsum_repair.py`). **Repair (verified)**: a segmented reverse cumsum (per segment flip/cumsum/flip,
   or a reset-masked scan). It equals the current formula to 1.2e-14 on finite data and gives 0 leaks.
   With the default uniform chunks it also inherits the A8 within-chunk leak (below).
   **FIXED 06:04** (segmented reverse cumsum): 0 leaks over 5 poisons x 2 engines with segment-aligned bounds
   (`a4a_nan_seg_perseg_v2.out`); fp64 suite 80/80 (`a4a_attack_v3*.out`); verify 26 passed. With the default uniform
   chunks (bounds=None) theta-bar still goes non-finite over the whole segment containing the straddling rows (via A8,
   `a4a_nan_seg_v2.out`): the documented THM-A11 limitation; consider defaulting to segment-aligned bounds when seg is
   given.
5. theta-bar precision: see THM-A4 claim checks below (10.5x -> 2.9x the floor at 06:06).

## A4(b) (`impl/a4_gated_delta_chunk.py`, versions 05:49, 05:55, 06:07)
1. SURVIVED (fp64): forward + all 6 cotangents (q, k, v, beta, g, S0) vs my per-step binary64 oracle + hand adjoint
   (itself complex-step checked, `selftest_ref_gdn.py`): 76/76 cases <= 1.8e-13 (GDN + KDA, both variants, T in {1, 7, 64,
   65, 100, 130, 140}, chunk in {1, 7, 40, 64}, S0 None/given, beta 0 / 1e-12 / 2, zero / parallel / unnormalized keys,
   g = 0, g ~ -U(0, 60)) (`a4b_attack.py` seed 0).
2. **REFUTED (high): bf16 engine on near-parallel keys.** Unit keys e1 + 1e-3 noise, beta = 1.99, g = 0, d_k = d_v = 128,
   T = 512: o relative error **13 to 18** (S: 47), vs 2.8e-2 for the per-step recurrence with the same (1,8,7) operands,
   i.e. ~600x worse (seeds 0, 1, 2; `a4b_bf16_prec.py`, `a4b_minv_repair.py`). Other geometries: 8-key cycles beta = 1.5
   4.5x, near-parallel beta = 1.0 4.8x, climbed keys beta = 2 3.7x the per-step error. Cause: Minv (entries O(1),
   alternating, slow decay) is rounded to (1,8,7) in U = mm(Minv, bV) and W = mm(Minv, bKt), and W K-rows cancel
   massively. **Repair (verified)**: Minv as a 2-slice binary32 operand in those two GEMMs (hi = rn(Minv), lo =
   rn(Minv - hi); +2 C x C x (d_k + d_v) GEMMs per chunk): 13..16 -> 3.9e-2 (1.4x per-step). Residual 4.7x on
   near-parallel beta = 1 is not cured by this (W S^T cancellation; split S too if it matters).
3. **REFUTED (medium): g = -inf (the natural hard-reset encoding; there is no seg/cu_seqlens input) NaN-poisons every
   output row of the head**, including rows before the reset (0 x NaN through the masked R @ Dl GEMM). g = -1e30 gives
   finite garbage (rel 0.17-0.41, fp64 too: G = cumsum absorbs the later small g's); fp64 misses 1e-11 from g <= -1e5,
   bf16 degrades from g <= -1e5 (1.1e-2) to 0.17 at -1e6 (`a4b_extreme.py`, `a4b_floor.py` seed 1).
   **Repair (verified)**: clamp g <- max(g, -110) on entry (e^-110 underflows in binary32; the gradient of the clamped
   entries is ~e^-110 ~ 0, as for the true alpha = 0): all spikes incl. -inf back to 1.1e-14..1.7e-14 (fp64) and
   4.5e-3..5.3e-3 (bf16, = the unspiked level).
**Re-attack of 05:55 (Minv 2-slice `mm2`, g clamp at -110):** both repairs confirmed. fp64 suite 76/76; spikes incl. -inf:
   fp64 1.1e-14..1.7e-14, bf16 4.5e-3..5.2e-3, gradients finite (`a4b_attack_v2.out`, `a4b_floor_v2.out`,
   `a4b_extreme_v2.out`); bf16 / per-step-bf16 ratio now <= 1.6x everywhere except near-parallel beta = 1 (4.3-4.8x) and
   8-key cycles (2.0-2.1x) (`a4b_bf16_prec_v2.out`). A 2-slice Dl operand (S update + R Dl) brings 8-key cycles to 1.1x
   but near-parallel beta = 1 only to 3.5x (`a4b_residual.py`): open, moderate.
5. **NEEDS-REPAIR (medium): bf16 dg degrades with decay strength** (05:55 version): rel error of g-bar vs the
   input-rounding floor (oracle gradients at (1,8,7)-rounded inputs): g ~ -U(0, 0.05) 1.1x, -U(0, 1) 4.5x, -U(0, 3)
   6-9x, -U(0, 10) 17-18x, -U(0, 30) 24-26x (GDN and KDA, T = 256, d = 64; `a4b_dg_decay.py` seed 0). All other
   cotangents stay at 0.7-1.3x the floor (`a4b_grad_bf16.py`). ~~CONJECTURED rectangle-identity cancellation~~
   **Cause VERIFIED** (06:12, `a4b_dg_diag.py`, `a4b_dg_diag2.py`): it is inconsistent rounding. The GEMMs see rn(q),
   rn(k) (and separately rounded rn(K o e^G)), while the elementwise G-bar terms (`c["q"][i] * QbR`, `K * (KbPr + KbR)`,
   ...) use the unrounded binary32 q, k. The cancelling +-X o X-bar sum then leaves (k - rn(k)) residuals, which strong
   decay amplifies. With representable inputs the g-bar error is 1.6e-3..2.8e-3 at every decay strength. Making only k
   non-representable gives 6.3e-2, only q 2.6e-2; v, beta, g, S0, do have no effect. With every GEMM in Ozaki-2 the
   error is 3e-6..9e-6. **Repair VERIFIED** (`a4b_dg_repair.py`): in the bf16 engine, round q and k to (1,8,7) once on
   entry. Against the oracle at the original inputs, g-bar goes 0.15 -> 1.9e-3 (floor 2.4e-3) at -U(0,30), and is at the
   floor for every decay, GDN and KDA. k-bar and q-bar are unchanged. Real bf16 pipelines (q, k stored in (1,8,7)) never
   see the problem.
   **FIXED 06:11** (q, k, v rounded on entry in 'bf16'): g-bar is 0.9-1.5x the floor at every decay -U(0, 0.05..30), GDN and
   KDA (`a4b_dg_decay_v2.out`). Every cotangent is at 0.7-1.9x the floor (`a4b_grad_bf16_v2.out`). The fp64 suite is
   76/76, hypothesis 120/120, spikes at the unspiked bf16 level, verify 27 passed. The near-parallel beta = 1 residual
   (4.3-4.8x) is unchanged, as expected.
**06:07**: d_k = 1 KDA g-bar shape FIXED (`g2d` flag). hypothesis 120/120, shape mismatches 0 (`a4b_hypothesis_v2.out`).
7. **MEASURED (low-medium): the final state is at the (1,8,7) level while the per-step recurrence keeps binary32.** This
   matters for the decode hand-off. Representable inputs, GDN, T = 256, d = 128. Final-state rel error is 2.7e-3..3.0e-3
   for the impl vs 4.9e-5 (g ~ -U(0,1)), 2.3e-4 (-U(0,0.1)) and 1.1e-3 (g = 0) per-step (`a4b_state_prec.py`). A 2-slice
   Dl alone gives 2.1e-3. The cause is that the representable K, V are re-rounded after scaling: rn(beta V),
   rn(beta K e^{Gl}), rn(K e^{G_C - G}). **Repair VERIFIED for GDN** (`a4b_state_prec2.py`): fold the row scalings into
   the binary32 2-slice operand, i.e. `U = mm2(Minv diag(beta), V)`, `W = mm2(Minv diag(beta e^{Gl}), K)` and
   `S += mm2((Dl o e^{G_C - G})^T, K)`. Final state goes to 3.8e-6 (g ~ -U(0,1)) and 3.2e-5 (-U(0,0.1)), better than
   per-step, and to 1.7e-3 at g = 0 (per-step 1.1e-3). The extra cost is one C x dv x dk GEMM per chunk. KDA's
   per-channel decay cannot be folded this way. KDA's final state: 2.7e-3 vs 9.5e-5 per-step (`a4b_state_kda.out`).
   **FIXED 06:15 for GDN** (fold adopted). Final state is 3.8e-6 / 3.2e-5 / 1.7e-3 at g ~ -U(0,1) / -U(0,0.1) / 0. o is
   unchanged at the bf16 level. bf16/per-step ratios: near-parallel beta = 1.99 1.0x (was 1.3x); residuals near-parallel
   beta = 1 4.3-4.8x and 8-key cycles 1.8-2.0x. Every cotangent is <= 1.6x the floor, g-bar 0.8-1.5x. fp64 76/76,
   hypothesis 120/120, spikes OK, verify 28 passed.
   **KDA repair VERIFIED** (`a4b_state_kda2.py`). beta is a per-row scalar, so it still folds into the 2-slice Minv for
   U. The per-channel scaled operands go through Ozaki-2: `W = oz(Minv diag(beta), K o e^{Gl})` and
   `S += oz(Dl^T, K o e^{G_C - G})`, 3 engine GEMMs each. KDA final state goes 2.7e-3 -> **3.4e-6** at g ~ -U(0,1)
   (per-step 9.5e-5), 2.9e-3 -> 2.3e-4 at -U(0,0.1) (per-step 2.5e-4), and 3.0e-3 -> 1.7e-3 at g = 0. The cost is
   +1 C x C x d_k and +2 C x d_v x d_k GEMMs per chunk.
   **FIXED 06:19** (adopted as `oz`). KDA final state is now 3.4e-6 / 2.3e-4 / 1.7e-3 (`a4b_state_kda_v2.out`). The full
   sweep is clean (`run_final_v2.out`); verify 30 passed. One verify run during the coordinator's edit failed transiently
   and passed on re-run.
6. Spec note: the brief's text form S_{t-1}(D_t - beta k k^T) and its T formula (Gamma o KK^T with Gamma_ij =
   exp(b_i - b_j)) describe different recurrences (rel 0.16 apart); the impl ships both ('fla' = the T formula, 'additive' =
   the text), both exact.

## Cross-module (pre-existing, affects A4(a) default path, I2/I5 packed pipeline)
* **REFUTED (medium): impl/a8 with uniform chunks (bounds=None, the default and impl/i2.scan_forward's path) does not
  isolate segments inside a straddling chunk.** Packed L = [100, 100]: a NaN in B at token 110 (sequence 1) makes all
  600 y entries of sequence 0 non-finite. A NaN ybar at token 110 poisons x-bar, dt-bar and B-bar of sequence 0
  (`i2_scan_nan_leak.py`; same in `a8_nan_seg_check.py`). The cause is 0 x NaN in L o Gm and in the chunk GEMMs. With
  segment-aligned `bounds=` (A11/A12 path) A8 shows 0 leaks. Repair: have I2 (and A4(a)) pass segment-aligned chunk
  bounds, or accept and document that packed isolation holds only for finite data.

## THM-A4 (05:58) claim checks
* **REFUTED: "near-parallel keys, beta = 1.0 ... `W S^T` cancellation; a 2-slice S would cure it" (§4, §6).** A 2-slice S in
  W S^T and Q S^T leaves the error at 1.2e-2 (unchanged); a 2-slice Dl gives 9.0e-3; both 8.9e-3, vs 2.6e-3 per-step
  (seeds 0, 1; `a4b_residual.py`). **Localized + repair VERIFIED** (`a4b_residual2.py`): the telescoping sum
  R Dl (R_ij ~ q_i . e1 nearly constant in j, Dl_j ~ v_j - v_{j-1}) needs BOTH operands in binary32. R and Dl as 2-slice
  operands in R Dl ((R_h + R_l)(Dl_h + Dl_l): 4 engine GEMMs, or 3 dropping lo x lo), plus Dl 2-slice in the S update:
  near-parallel beta = 1 1.2e-2 -> **2.4e-3** (per-step 2.5e-3..2.6e-3), 8-key cycles 7.4e-3 -> 3.6e-3 (per-step 3.6e-3),
  random unchanged. R split alone 8.8e-3, Dl split alone 9.0e-3. The adjoint shows the same residual (q-bar, v-bar, beta-bar,
  g-bar 6.3-8.3x the floor at near-parallel beta = 1; `a4b_grad_np.py`). VERIFIED to be operand rounding: with every GEMM in Ozaki-2 it drops to 0.5-0.9x (g-bar 1.4-3.1x) (`a4b_np_adj_diag.py`). The minimal set of backward splits has not been identified.
  This residual is NOT a mixed-rounding effect. With q, k, v pre-rounded the impl stays at 1.2e-2 while the per-step
  recurrence drops to 1.5e-3, so the gap grows to 8x (`a4b_residual3.py`). The R/Dl split is the needed repair.
* **REFUTED (scope): "(b) ... q-bar, k-bar, v-bar, g-bar, beta-bar at 2.4e-3 - 3.9e-3" (§0, §4).** True for weak decay only:
  g-bar reaches 1.5e-2 at g ~ -U(0, 1), 2.5e-2 to 3.2e-2 at -U(0, 3), 6.3e-2 at -U(0, 10) and 0.12 at -U(0, 30). That is
  4.5x to 26x the input-rounding floor (`a4b_dg_decay.py`). The forward stays at the per-step level for decays up to
  -U(0, 100), GDN and KDA (`a4b_kda_fwd_bf16.py`).
* **REFUTED: "the theta-bar error is a conditioning effect, not a defect" (§4).** The floor is the change in the exact
  theta-bar under random 2^-9 relative perturbations of x, dt, B, C, theta, ybar. At theta ~ U(+-1), A_log = -1 the floor
  is 3.0e-3, while bf16x1 gives 3.1e-2 (10.5x) and bf16x2 3.3e-2 (11.2x). At theta ~ U(+-0.1) it is 3.7x. The other
  cotangents are at 1.1-1.6x (`a4a_thetabar_floor.py` seed 0). So it is algorithmic: the cancelling reverse sum is
  forward-unstable. The local formula the THM mentions is the repair; label it NEEDS-REPAIR, not "conditioning".
  **Re-attack of 06:05/06:06** (alg-w5: pair theta-bar with the engine's rounded rn(Bt), rn(Ct)): theta-bar is now
  8.5e-3 bf16x1 (**2.9x** the floor) and 5.2e-3 bf16x2 (1.8x) in the worst case; theta ~ U(+-0.1): 3.1x / 2.0x
  (`a4a_thetabar_floor_v2.out`). Mostly repaired. A ~3x residual remains.
* NEEDS-REPAIR (cost wording): `sram_plan` forces dv tiles BV < dv at d = 192 (3 tiles), 256 (2) and 512 (16). With the
  grid (chunk, head, dv tile), K1 (P, R, Minv, W) must then be recomputed per dv tile, or written to HBM and re-read.
  Recomputing costs x1.51 the forward FLOPs at d = 192, x1.13 at 256 and x2.09 at 512; `cost()` counts K1 once and adds
  no K1 bytes (`a4b_tileplan.out`). K2 at d = 256 is exactly 196 608 B (zero slack).
* Gap: the brief asks for a zero-regression guard vs the per-step form. There is none. `cost()` shows the chunk form needs
  1.64x the FLOPs and 3x the HBM bytes at d = 128, and 0.97x the FLOPs but 9x the bytes at d = 256. Its only advantage is
  MMA vs scalar FLOPs, which no timing model quantifies. So there is no N = 1024 zero-regression evidence and no
  `plan()`/guard.

## I4 (`impl/i4_dv_split_attention.py`, versions 05:45 / 05:48)
1. **REFUTED: "o, lse equal I1's whenever both schedules run full query tiles" (05:48 docstring) and the 05:45 unconditional
   claim.** I4 internal lse consistency (program 0 vs 1) SURVIVED everywhere; I4 vs I1 differs on 55/165 grid configs
   (`i4_attack.py` seed 0). N = 20 / 24, G = 4, no segments: positions 0..15 (all inside full 8- and 16-position query
   tiles) differ; lse up to **18 ulp** (binary32 engine 'bf16') / 49 ulp ('fp64'), o up to 13 ulp at typical magnitude,
   rel 2.6e-7 (`i4_ulp.py`, `i4_where.py` seed 0). Segments (packed batches) also trigger it (N = 64/128/130/256).
   Root cause: OpenBLAS 0.3.34 SkylakeX picks a different kernel (summation order) by GEMM shape: a row of A @ B depends on
   the row count M (`blas_rowshape.py`: K = 512, M < 32 differs from M >= 32) and on ragged key-tile widths.
   **Repair (verified, `i4_repair.py`)**: make the emulated GEMM shape-invariant in `I1._mm` (zero-pad A rows to a multiple of
   128, contraction to >= 64, B columns to a multiple of 64, then slice): 377 180 differing words -> 0 on the 16 failing
   configs. Otherwise weaken the claim to "bitwise when N % 64 == 0 and no segments; <= 18 ulp observed otherwise".
   verify/test_thm_i4 (05:49) passes only on benign shapes (N = 300/320, tile-aligned segments). Its own stated bf16
   bound (2^-21 relative) is violated with its own `data()` generator at N = 20 (lse 4.85e-7) and N = 24 (lse
   **2.02e-6**), Hq = 8, Hkv = 2 (`i4_repro_min.py`); its "ragged N: fp64 bitwise" fails with non-representable inputs
   (N = 20, G = 4: lse 49 ulp, `i4_ulp.py`).
2. FIXED at 05:48 (was in 05:45): `fwd_bytes_flops` FLOPs were divided by BM (flop_ratio 0.75 instead of 1.5, intensity 8x low).
3. Claim note: byte cut without K sharing is 20..25 % (< 30 % target) at N = 1024..32768; >= 30 % needs `l2_pairing`
   (2-CTA multicast / L2 sharing of K between the paired programs). The unsplit baseline gets no L2 credit for adjacent
   query tiles re-reading the same K/V, so the comparison is asymmetric (CONJECTURED hardware assumption, label it).
4. Low: I1 maps a NaN lse to -inf (`l > 0` false for NaN), so a NaN query row reports lse = -inf ("no admissible key"),
   not NaN; o stays NaN. Not an I4 bug (I4 inherits it).

## I5 (`impl/i5_fused_varlen_io.py`, version 05:42)
1. SURVIVED: index arithmetic, fused == separate bitwise (fp64 + bf16), fp64 oracle < 1e-11, NaN/Inf garbage in padding
   rows of xpad / dypad never read, padding rows of dx exactly +0, empty rows / B = 0 / T_tot = 0 / Tmax = 0 / H_in = 180,
   130, 5 (non-multiples of BK) / rows not BM multiples (495 checks, `i5_attack.py` seed 0).
2. **REFUTED (low): `linear_scatter(..., out=buf)` silently does not write into `buf` when `buf` is non-contiguous**
   (a (B, Tmax, H) view into a larger activation buffer, or a transposed layout): `out.reshape` returns a copy, the epilogue
   scatter goes to the copy; the returned array is right, the caller's buffer keeps its old contents (`i5_out_view.py`).
   Repair: scatter through 2-D indices, `b, t = np.divmod(idx, Tmax); out[b, t] = yp`, or `_require(out.flags.c_contiguous)`.
   **FIXED 05:56**: `_require(out.flags.c_contiguous)` now rejects such buffers (raises instead of silently dropping);
   the rest of the suite still passes (492 checks).
3. Claim check: the impl's own `cost()` gives removed traffic = **10-11 % of one layer's token-wise traffic and 20-22 % of the
   first + last projections** at H = 2048..6656, pad 0.05..0.3 (`i5_cost.py`) — never the registry's "> 30 %". Also
   `cost()` reports removed bytes even when `plan` = 'padded' (no pack pass exists then; removed should be 0).

## Process hazard (coordinator tooling)
* **`scratch/coord1/lead/w5_mutations.py` mutates `impl/*.py` in place on disk** (`P.write_text(mutant)`, restored in
  `finally`). While it runs, any concurrent reader imports a mutant. That includes other subagents, other coordinators and
  this hunter. Twice I saw `impl/a4_gated_delta_chunk.py` with the "no q, k, v entry rounding" mutant (`pass`), at 06:16
  and 06:20. One of my verify runs failed `test_gated_delta_rule_hard_reset...` against the "no g clamp" mutant and
  passed on re-run. A SIGKILL or timeout between write and restore would leave a mutant in impl/.
  Repair: mutate a copy instead. Copy impl/ to a temp dir, apply the mutant there, and run pytest with that dir first on
  PYTHONPATH (or monkeypatch the module source in-process). Never write impl/ during a run.
