# KILL / CORRECTION record — wave 4 (D9, A12, A8 explicit-bounds paths; coordinator `math-swarm-1-semisep-divergences`)

Found by the counterexample hunter (`notes/coord1/HUNT-W4.md`, repros in `scratch/coord1/hunt-w4/`) and the systems
analyst (`notes/coord1/SYS-W4.md`) on drafts of this wave's impls. Each item was fixed before registration and has a
regression test or a caught mutant (`scratch/coord1/lead/w4_mutations.py`).

| id | defect (draft) | evidence | fix / guard |
|---|---|---|---|
| D9-K1 | K = M − 1 or mc = 1 raised (empty candidate scan), on every row tile, a regression vs impl/d8 | `d9_kill_kM1.py` (seed 7) | `mc < 2` → no candidate solve (Newton / D8 route); `test_degenerate_and_tiny_tail_rows` |
| D9-K2 | degenerate teachers (`n c ≤ ε`, all capped; `n ℓ ≥ ε`, all floored) bisected for 45–55 staged passes | hunt-w4 interim | closed form, 0 passes; asserted `passes ≤ 1`; mutant "no degenerate closed form" caught |
| D9-K3 | introduced by the D9-K2 fix: degenerate rows got no pass-2 thresholds → gradient off by up to 7e5 (loss right) | `d9_kill_degenerate.py` (seed 3) | thresholds set for every Newton-branch row; complex-step gradient check on degenerate rows; mutant caught |
| D9-K4 | K ∈ {59, 60, 250, 251, 632, 633} raised 'no candidate budget fits' (D8 runs): D8's row tile is within 768 B of 192 KiB there and D9's pass-2 extras do not depend on mc | `d9_kill_klimit.py` | `mc_for` falls back to the next smaller row tile (down to 8 rows); asserted in `test_sram_and_cost`; at those K, gW/gb equal D8's only to rounding |
| D9-K5 | clipped rows used the wire S_Q with uncentred t: the common-mode rounding of sh = lse − log Z_q entered every coefficient, ≈ 50× above the projected form near the teacher (2.4e−4 vs 4e−6, alg-w4; own probe 5.3e−3 vs 1.9e−4 at KL 5e−9) | ALG-W4 D9(c), `scratch/coord1/lead/d9_proj_probe2.py` | projected S = 1 − Σ(p − q) per clipped row; `test_projected_coefficients_near_the_teacher`; mutant caught |
| A8-K1 | NaN/Inf in `ȳ` or `C` of a later segment poisoned the cotangents of all earlier segments/programs (K4 `d·Ȳ` over all rows, K5 `dl·L`) — contradicted THM-A11's isolation wording | `a12_nan_guard.py` (a) | K4 contracts only the carried-in prefix rows, K5 by select; `test_later_segment_poison_does_not_reach_earlier_programs` (C and ȳ); mutant "K5 multiplicative" caught |
| A12-K1 | draft cost charged padded slot rows (le = 32⌈l/32⌉) → MACs vs a11 overstated 1.43–4×; draft guard (κ = 0.5 with a slot-16 mode) | sys-w4 (tile enumeration, 0 mismatches over 640 layouts) | real-length charge (pad-only sub-tiles skipped via the program table): grouped MACs = a11's, asserted; slot 32 only; sys-w4's guard (P12 ≤ 4Q, saved ≥ 0.25 extra) |
| A12-K2 | NaN in one piece reached the other pieces of the same program (masked GEMM entries 0 × NaN; K6 `w_L` cumsum) | own test (first draft) | J-tile GEMMs restricted to the meeting rows (explicit bounds), `w_L` select; `test_segments_isolated_inside_a_program`; mutants caught |

Wording corrections: A12 packed results equal per-row runs with the same rule. Those are also A8's default zero-padded
per-row runs (0 differing words), but not A11-rule unpadded runs, which have ragged J tiles (hunt-w4).
