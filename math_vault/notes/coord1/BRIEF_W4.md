# BRIEF_W4 — coord1 (`math-swarm-1-semisep-divergences`), wave 4: D9, A12, A10

Read first: `notes/coord1/BRIEF_COMMON.md` (engine model, charter rules), `CLAUDE.md`. The coordinator owns `impl/` and
`verify/`; subagents write only to `scratch/coord1/<agent>/` and `notes/coord1/<REPORT>.md`. Label every claim
PROVED / VERIFIED (script, seed, precision) / MEASURED / CONJECTURED. Production shapes: N ∈ {1024..32768},
H ∈ {2048, 2880, 4096, 6656}, M ∈ {131072, 202048, 262144}, K ∈ {32, 64, 128}; scan C = 128, H = 64, P = 64, G = 8, N = 128.
Engines: (1,8,7) RNE operands, binary32 accumulate (`verify/float_formats.py`; `impl/a8_tiled_semisep_scan.mm`).

## D9 — clipped student tail inside the fused top-K head (new module `impl/d9_clipped_tail_head.py`)
Base: `impl/d8_topk_distill_head.py` (centred bucket KL, exact cotangent `S_Q p − q̂`), `theorems/THM-D8-*.md`, THM-D2 Thm 2,
design `notes/coord1/THEO-D8.md` (+ `scratch/coord1/theo-d8/`). Teacher wire unchanged (I, y_I, log Z_q, log Z_tail^q) plus a
global teacher softcap τ_q (None → floor ℓ = 0). Cap `c = e^{y_K − log Z_q}` (y_K = min y_I), floor `ℓ = e^{−τ_q − log Z_q}`,
`ε = e^{log Z_tail^q − log Z_q}`. Target `q̂_j = clip(λ p_j, ℓ, c)` on the tail with `Σ_tail q̂ = ε`; loss
`Σ_c Q_c φ(t_c)` over K slots + capped + floored tokens + one free aggregate (`t_free = −log λ`); gradient (Danskin)
`S_Q p_j − q̂_j`. Planned port:
* pass 1 = D8 pass 1 + per-row top-`mc` tail logits (values; heap form via merge of candidates ∪ tile tail), residual tail
  sum R (direct, own running max), tail running min;
* rows where the student-shaped tail violates neither cap nor floor (`log Z_tail^q + m_T − lse_T ≤ y_K` and the min test)
  → exactly D8 (bitwise);
* clipped rows: pattern scan over A = #capped on the sorted candidates (A only at strict value drops), certificate
  `A < mc` and no floor; capped set = `{z ≥ v_(A)}` with the exact candidate value as the threshold;
* uncertified rows: safeguarded Newton on the staged logits (0 MACs), thresholds in log units;
* pass 2: I → c_I; capped → `S_Q p − c`; floored → `S_Q p − ℓ`; free → `p((S_Q − 1) − expm1(log λ))` (overflow-safe alt).
Targets: exact vs dense binary64 water-filling oracle `< 1e−11`; zero regression (bitwise = D8) when the cap does not
bind; SRAM ≤ 192 KiB (row tile may drop); MACs = D8; > 20 % lower gradient error than the unclipped tail vs the true
teacher on production-like teachers.

## A12 — grouped short-segment scan programs (new module `impl/a12_grouped_segment_scan.py`)
Base: `impl/a11_segment_aware_scan.py`, `impl/a8_tiled_semisep_scan.py` (bounds, select resets, continuation-only states),
THM-A11 (+ corrections), `notes/coord1/SYS-W3.md` A11 (SGA schedule, closed-form guard), `notes/coord1/ALG-W3.md` A11.3
(bitwise conditions), `notes/coord1/HUNT-W3.md` §1.6. Plan: segments > C split into C-chunks from their own start;
segments ≤ C packed next-fit (stream order) into programs of ≤ C rows, each piece in a slot starting at an offset ≡ 0
(mod 32) (gap rows = zero-token padding with their own segment id); A8 changes: prefix sums restart at every segment start
inside a chunk when explicit bounds are given, and ragged J tiles zero-padded to BN so tile reductions have fixed width;
row-restricted GEMMs per J tile (block-diagonal + causal skip, row-independent so bitwise-neutral). Guard: SYS-W3
closed form (`saved_boundaries ≥ 0.5·extra_programs`) else A11/absolute. Targets: exact = per-row; per-token outputs
bitwise = per-row runs with the same rule; > 1.15× fewer MMA-granular MACs or programs than impl/a11 for mean length < 32;
SRAM ≤ 192 KiB; zero regression for long segments.

## A10 — selective 2-slice tiles in the A8 bf16x2 engine (change in `impl/a8_tiled_semisep_scan.py` + `impl/a10_*.py`)
bf16x2 splits a binary32 intermediate operand into hi + lo (1,8,7) slices after a per-row power-of-two prescale
(`mm(A, B, eng, split)`), 2 GEMMs. 1.89× the MACs of bf16x1; error 2.4e−6 vs 1.6e−3. Idea: skip the lo-slice GEMM for tiles
whose contribution is provably below the 2-slice error level, decided by an in-program predicate (decay prefix sums,
tile max), no host sync. Need: the criterion and its end-to-end bound (an additive `θ·Σ_skipped|·|` term is acceptable if
stated), the fraction of skippable MACs for realistic Mamba-2 dt/A distributions (A_log init A ∈ [1, 16],
dt ∈ [1e−3, 1e−1] log-uniform, plus trained-like heavy-tailed variants), and the accuracy at the chosen threshold.
Targets: > 1.15× fewer MACs (accurate mode) at ≤ 1e−5 forward / 5e−5 cotangent relative error; zero regression.
