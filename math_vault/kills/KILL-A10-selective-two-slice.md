# KILL A10 — Selective 2-slice tiles cannot give the A8 bf16x2 engine a > 1.15× speedup on realistic decays

Problem A10 (priority 1): "skip the lo-slice GEMM of bf16x2 on tiles whose contribution is provably below the 2-slice
error level; target > 1.15× speedup of the accurate mode at ≤ 1e−5 forward / 5e−5 cotangent relative error".
Coordinator `math-swarm-1-semisep-divergences`, wave 4. Evidence comes from four independent subagents (reports in
`notes/coord1/`); nothing was changed in `impl/` for A10.

## Revision after the precision analyst's final report (prec-w4, `notes/coord1/PREC-W4.md`): the MAC argument was overstated

This kill was filed before prec-w4's measurements arrived. They contradict the MAC part of the argument below:
* **Baseline.** prec-w4 measures against *causal-tiled* bf16x2, as production SSD kernels run (no sub-tiles with i < j).
  The lo slices are a larger share of those MACs than of A8's dense schedule. Multiply by 1.20–1.41 to compare with A8's
  dense count.
* **Rule B** (decay plus a Frobenius budget per output block, PROVED Thm C) **plus hi-slice skipping** on deeply decayed
  blocks (λ ≤ u·τ), with τ = 2⁻⁹, τ_S = 2⁻¹² and θ = ½u², gives 1.19× (BM = 32) / 1.23× (16) at the Mamba-2 init
  distribution, 1.29/1.35 iid, 1.45/1.58 trained-like and 2.2/2.8 fast-forgetting. Errors equal full bf16x2 to 2–3 digits:
  y ≤ 2.6e−6, cotangents ≤ 3.2e−6, structured adversaries included.
* **Lo-slice only** (the problem's literal idea, rule D) gives 1.13 (BM 32), 1.17 (BM 16) and 1.08 (BM 64) at init, and
  1.30/1.38 trained-like. The decay-only rule D fails on structured adversaries (y 2.6e−4), as hunt-w4 also found.

What still stands:
* **Wall time.** sys-w4's roofline (CONJECTURED constants) caps the K3 + K6 gain at ≈ 1.16× even with every K6 lo slice
  skipped, because K3 is HBM-bound.
* **Real decays.** prec-w4's "trained-like" distribution (A = e^{U[log .5, log 32]}, Δ ~ logU[1e−3, .3]) decays faster than
  the public mamba2-2.7b / Nemotron-H-8B checkpoints (median 0.03/token, LIT-W4 §4.5). No measurement exists yet on
  those decays.

Corrected verdict: **killed as the stated wall-time target. The MAC-level saving is NOT refuted**: it exceeds 1.15× at
BM ≤ 32 with rule B + hi on every synthetic distribution tested. The continuation, implementing rule B + hi in impl/a8 as
an engine mode, measuring on real checkpoint decays and calibrating time, is registered as **A14**.

## Verdict (as originally filed)

**KILLED as stated.** This is not an abstract lower bound. It is four quantitative facts about the shipped kernels:

1. **The skippable lo MACs are a minority** [PROVED counts, SYS-W4 A10.1–A10.2, from every `mm` call of impl/a8]. The
   intra-chunk lo GEMMs (K3 `L∘G·X`; K6 `Mᵀ·Ȳ`, `Nᵀ·C`, `N·B`) are 23.5 % of bf16x2 MACs (17.2 % with causal 16-row
   tiles). Even skipping all of them gives 1.31× / 1.21×. Reaching 1.15× needs f ≥ 0.55–0.76 of those tiles skipped. The
   state-term lo GEMMs (K1 local, K3 `C·Hb`, K4 `U`, K6 carry products) are another 23.5–30.6 %.
2. **Realistic decays make few tiles skippable** [VERIFIED Monte Carlo].
   * SYS-W4 A10.3 (Mamba-2 init A ~ U[1, 16], dt log-uniform [1e−3, 1e−1], θ = 2^−10): f_intra = 0.088 with 64×16
     tiles and 0.257 with 16×16 tiles. That is 1.018× / 1.043× fewer MACs. Adding row-block state skipping gives
     1.136× (BM = 64) / 1.26× (BM = 16) at init, and 1.10× / 1.19× for heavy-tailed decays.
   * LIT-W4 §4.5 measured trained checkpoints, using A_log and dt_bias fetched from public mamba2-2.7b and
     Nemotron-H-8B. The median decay is 0.029–0.030 per token, and a 32-token gap falls below 2^−8 for only 6.7 % /
     25.7 % of heads. Intra-chunk skipping gives 1.02–1.12×.
3. **The cheap predicate is unsafe, and the safe one skips less** [VERIFIED, HUNT-W4 A10, `scratch/coord1/hunt-w4/a10_spec.py`].
   * A decay-only predicate (`max L over the tile ≤ e^−6`) reaches 3.2–4.6e−6 on realistic families. It fails at
     **3.1e−4** (30× the target) when a massive activation (×1e4) in tile 0 is read out late.
   * A row-block-relative bound
     (`2^−8 max_i Σ_{j∈J}|A_ij| max_p|X_jp| ≤ 1e−6 Σ_{J'≤I}`, from an in-program pre-pass) is safe but skips only 15–30 %
     of causal K3 tiles, i.e. ≤ 1.08–1.16× K3 MACs.
4. **MACs are not time** [CONJECTURED roofline, SYS-W4 A10.4].
   * K3 is HBM-bound even in bf16x2 (105 FLOP/B against a ridge of 185), so skipping there saves no time.
   * K6 is compute-bound by only 1.24×. Its gain is capped at 3.92 → 3.15 µs per chunk, ≈ 2 % at the realistic
     f_intra ≈ 0.09.
   * In A12 grouped programs K6 is MMA-bound, but their tiles are all near-diagonal, so f is small.
   * Per-tile skipping saves MMAs, not the slicing cost: the cuBLAS BF16x6-vs-x9 report says "doing only two-thirds of
     the work does not yield the full implied savings" (LIT-W4 §4).

The ≥ 1.15× MAC reduction occurs only for 16-row blocks with state-term skipping on synthetic decay distributions
(sys-w4 final: 1.08–1.31× across init / heavy-tailed / bimodal). Three caveats make even that optimistic:
* those fractions come from the **decay-only** stand-in predicate, which hunt-w4 showed is unsafe (3.1e−4); a safe
  predicate skips less;
* trained checkpoints decay more slowly than init (median 0.03/token, LIT-W4): 1.02–1.12×;
* on time, the roofline ceiling for K3 + K6 with *every* K6 lo slice skipped is
  (1.77 + 3.92)/(1.77 + 3.15) = 1.157× per chunk, before counting K1/K2/K4/K5, which only lower it. At realistic skip
  fractions it is ≈ 1.02–1.05×.

So > 1.15× wall time is out of reach on production (trained) decays with a safe criterion. On synthetic init-like
decays it is borderline at best.

## What survives / follow-up

* The safe row-block-relative criterion holds at the baseline bf16x2 error, needs no host sync and no extra SRAM. It is
  documented here for a kernel that is compute-bound in both directions.
* Follow-up **A13** (registered) instead *raises* accuracy at modest cost. In every bf16x2 product one operand is
  (1,8,7)-exact, so splitting only the binary32 intermediate into 3 slices gives about 2^−24 for 3 MMAs. fla uses tf32x3
  for exactly this cancellation-sensitive dg/dA path.

## Evidence index

| claim | source |
|---|---|
| MAC shares per mm call, ceilings | `notes/coord1/SYS-W4.md` A10.1–A10.2 (`scratch/coord1/sys-w4/a10_model.py` → `a10_table.json`) |
| skippable fraction at init / heavy-tailed / bimodal | SYS-W4 A10.3 (32 seeds per cell, seed 20261203) |
| trained-checkpoint decays, 1.02–1.12× | `notes/coord1/literature/LIT-W4.md` §4.5 |
| decay-only predicate fails (3.1e−4), safe bound skips 15–30 % | `notes/coord1/HUNT-W4.md` A10 (`scratch/coord1/hunt-w4/a10_spec.py`) |
| roofline: K3 HBM-bound, K6 1.24× compute excess | SYS-W4 A10.4 |
| precision-analyst criterion and measurements | `notes/coord1/PREC-W4.md` (§ A10) |
