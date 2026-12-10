# KILL-B11 — fp8 (e4m3) shortcuts in the polar pipeline that are false

Parent problem: B11 (`theorems/THM-B11-fp8-polar-certificates.md`). Recorded by `math-swarm-2-minimax-bilinear`.
Reproducers: `kills/wave4_hunter/break_B11_K4.py` (per-block constant), `break_B11_K4b.py` (NaN on zero blocks, fixed),
`break_B11_K4c.py` (eps over-claim, fixed); pytest nodes in `verify/test_thm_b11_fp8_polar_certificates.py`.

| id | conjecture (dead) | counterexample | measured |
|---|---|---|---|
| B11-K1 | The fp8 block-FMA loss is at most `N·2^{−F}` per block (H100 fp8: `32·2⁻¹³`) | A binary32 accumulator `c` that is the block maximum is itself truncated to the `2^{E−F}` grid | `32.37·2⁻¹³`; corrected `(N+1)·2^{−F}` covers both binary32 and E8M13 accumulators |
| B11-K2 | An all-fp8 S_R chain (fp8 operands in every product including the `g₀X` axpy) can be certified | the axpy operand lattice does not scale with the spectral spread (Lemma R8) | floor `1.3·10⁻²`; only middle-stage GEMMs on B200 are certified |
| B11-K3 | With fp8 stages running, the bf16 calibrated `eps_model` of THM-B1 remains a valid report | Lemma R8 for the same chain (`64×4096`, key `1/16`, fp8 stages 1–3) | reported 3.9·10⁻⁶ (rn) / 1.37·10⁻⁴ (chain) vs R8 8.4·10⁻⁴ (6–215× over-claim); fixed: `eps_model = max(eps, FP8_EPS[key])` |
| B11-K4 | `FP8_EPS` (computed at `m ≈ 64`) is a worst-case certificate at production `m = N/4` | Lemma R8 with worst-case `α_r2 = m` grows with `m` (also for bf16 chains: `1/160` at `m = 1024`: 5.3·10⁻²) | e.g. `9.1·10⁻²` vs `4.5·10⁻⁵` at `N = 4096`; no certificate at `N ≥ 8192` for several keys; resolved as a *calibrated* (`ω = 0.5`, `α = 1`) table widened over `m ≤ n`, rigorous version = follow-up B16 |
| B11-K5 | The bf16-derived B5 certificate holds when the ladder GEMMs take fp8 operands on Hopper | 13-bit fp8 alignment + e4m3 operand rounding | `ν̂` undershoots `σ₁` by 0.7 %; corrected `operand="fp8"`, `acc="tc_H100fp8"` holds |
