# Audit wave 5 — adversarial pass on G4, H5, G9 (w4-hunter)

Scratch: `scratch/coord-4/w4-hunter/` (`g4_probe*.py`, `g4_min.py`, `h5_probe*.py`, `g9_4_fuzz.py`, `snip/`).
Every kill snippet was re-extracted from its `.md` and run from the repository root: exit 0, 0.02–0.83 s each.

| claim | verdict | evidence |
|---|---|---|
| G4-1 per-run pushes into a bucket arrive in increasing `lo` | **refuted** | `kills/KILL-G4-1-run-batch-arrival-not-sorted.md`: C = 27, w = (23,22,18,6,4,2,2,2,1); bucket 1 gets lo 2 then 1 in run "2"; batch-FIFO machine puts the weight-1 item in bin 2 instead of bin 1 |
| G4-2 monotone bucket queue keyed by bin index per residual bucket | **refuted** | `kills/KILL-G4-2-monotone-bucket-queue.md`: C = 22, w = (18,15,5,2,2,1); bucket 2 must pop lo 1 then lo 0; cursor queue opens a 3rd bin |
| G4-3 distinct non-empty buckets ever touched is O(D log C) | **survives** | each such bucket receives ≥ 1 push; pushes ≤ F + 2D ≤ D(2Λ+1) (THM-G2 claim 3), also ≤ C+1; 20,000 fuzz instances, max touched / (D(2Λ+1)) = 0.48. Caveat: a dense bitmap successor structure still costs O(C/64) to initialise |
| H5-1 best-of-4 ≥ 20% below four-over-six on every distribution | **refuted** | `kills/KILL-H5-1-…`: block (1, 2⁻⁶, 0, …) gives exactly 0% for every subset of the 9-candidate family; Gaussian 17.4% ± 0.03%, t3 15.4%, Cauchy ≈ 4–5% (even K = 9) |
| H5-2 best-of-4 (+0.125 b/e) beats halving to b = 8 | **refuted** (absolute MSE) | `kills/KILL-H5-2-…`: b = 8 four-over-six is lower on every distribution tested (Gaussian 0.85×, t3 0.72×); per bit best-of-K wins on Gaussian, loses on heavy tails |
| H5-3 adding a candidate never increases the selected error | **survives for true-error selection; refuted for proxies** | `kills/KILL-H5-3-…`: amax proxy gives 4.6× tensor MSE on spike+noise; selecting at the unrounded scale then storing E4M3 makes 5.9% of Gaussian blocks worse (up to 2.45×), tensor still 0.853× |
| H5-4 selector bits entropy-codable below log₂ K | **refuted** | `kills/KILL-H5-4-…`: on Gaussian blocks the {none, RHT} bit is an exact fair coin (exchangeability), and the Klein-4 rotation group {I, H₂⊗I₈, I₂⊗H₈, H₁₆} gives exactly 2 bits. Note scale-rule choices need 0 side bits (the stored scale carries them) |
| G9-4 tightening the incumbent UB never removes a state the optimum needs | **survives (with conditions)** | 2,447 (instance, μ) pairs × every feasible-plan UB ≥ OPT (11,035 bands, μ* and stale μ, gap measured at the same μ): 0 losses with `≤`. Proof: `q·OPT + p·E* ≤ q·UB + p·E_max`. Conditions: UB must be the exact cost of a plan feasible under the **true** e (not rounded-down e, kill G6-3); the test must be non-strict: with `<`, 1,329 of the UB = OPT bands drop the optimum. Incumbent tightening makes UB = OPT the *typical* end state, so the boundary case (and the rounding slack of KILL-G9-1) is the common case, not a corner case |
| G9-5 checkpointed recomputation of h_i(P) is bitwise identical to the stored table | **survives under the G6 data contract; not machine-checked against a G9 implementation (none exists yet)** | Each cell is a min over k of `c1[i,k] + h[i+1, P+m]` with a shared `c1` and disjoint targets per thread, so a replay is bit-identical for any thread count (min is exact; NaN-free since infeasible = +inf). With the G6 `exact` flag (integer data, `N(q·t_max + p·e_max) < 2⁵²·γ`) every value is an exact integer, so identity holds even under a different association. It can fail only if the replay changes arithmetic on inexact data: float32 checkpoint rows, FMA under `fastmath`, `c1` rebuilt from a rescaled `(p, q)`, or `h` recomputed only on band cells when the float band test drops an argmin successor. In exact arithmetic the argmin successor of an in-band state is in band, because `f + h` is non-increasing along it |

Recommendations to the builders:
* G4 (g4-machine): keep an ordered per-bucket structure. Monotone, radix and batch-FIFO shortcuts are unsound
  (G4-1, G4-2). Only (bucket, single visit) pop runs and new-bin pushes are monotone.
* H5 (h5-impl / h5-theorist): restate the target as "≥ 20% on Gaussian with K ≥ 5–9 (≤ 0.2 b/e)", not "every
  distribution". Select on the post-rounding error. Charge side bits for rotation choices only.
* G9 (g9-band): band test `≤` with the gap at the same μ as the tables, UB = exact cost of a re-checked feasible
  plan, plus the `2(N+2)u·φ` slack when not `exact`. Recompute `h` over full rows, or prove band-only replay under the
  `exact` flag.
