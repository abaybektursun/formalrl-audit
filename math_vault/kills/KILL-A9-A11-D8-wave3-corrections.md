# KILL / CORRECTION record — wave 3 (A9, A11, D8; coordinator `math-swarm-1-semisep-divergences`)

These claims were registered as verified in wave 3 and then refuted or narrowed by this wave's literature scout
(`notes/coord1/literature/LIT-W3.md`), counterexample hunter (`notes/coord1/HUNT-W3.md`, repros in
`scratch/coord1/hunt-w3/`), independent algebraist (`notes/coord1/ALG-W3.md`) and systems analyst
(`notes/coord1/SYS-W3.md`). Every problem stays verified **with the corrected claims**: theorem docs, impls, tests and
benchmark JSONs are updated, and each refutation has a regression test or a mutant that is now caught.

| id | original claim | verdict | evidence | correction / regression guard |
|---|---|---|---|---|
| A9-K1 | "Retained bytes −42.9 %" (fused conv+scan vs unfused) | **REFUTED as a saving vs the upstream default**; holds only vs a naive layout that keeps u, with xBC excluded | upstream `mamba_split_conv1d_scan_combined` keeps no u and recomputes the conv (LIT-W3 §2.1, code-read); counting xBC: 30.0 % (29.9 % with dt, seg: SYS-W3 A9.3); N = 256: 21–29 % (hunt-w3 A9-4) | `retained_bytes` reports `reduction_excl_xbc / _incl_xbc / _vs_mem_eff (= 0)`; test asserts all three |
| A9-K2 | "Zero MAC regression at N = 1024" under the 128 MiB guard | **REFUTED** for batch 8 at H·P = 6656, G = 8 (+1.23 % MACs) and batch 16 for 9 of 12 production configs | hunt-w3 `a9_bytes_guard.py` (b) | memory-capacity guard with 1 GiB budget (SYS-W3 A9.8): fuse only from T = 16384 at batch 8; table asserted |
| A9-K3 | "SRAM per fused program: plan by the systems subagent" (implicitly ≤ 192 KiB) | **NARROWED**: fully fused adjoint (V2) needs 200–208 KiB at BN = 16 | SYS-W3 A9.1 buffer lists; hunt-w3 §2.4 estimate | `FUSED_SRAM_KIB`, `variant(eng)` → V15 (bf16x1) / V1 (bf16x2); asserted ≤ 192 KiB |
| A9-K4 | "keeps u in binary32 → more accurate" | **NARROWED** to ~5 %: every GEMM operand cast rounds u to (1,8,7) in both layouts | LIT-W3 §2.7 (code-read casts); hunt-w3 A9-7 | doc restated |
| A11-K1 | Guard: segment-aligned chunks for short-segment packs (1.41× fewer MACs) = faster | **REFUTED as a speed claim** | Megatron #8852 / PR #8854: 1.5× time and 2× forward peak for 1024 × 64 tokens; chunk count 2–3.6× (states 18 MiB per boundary, SYS-W3 A11.0) | `plan` also requires ≤ 5 % extra chunks; segment schedule on `invariant=True`; mutant "guard ignores chunk count" caught; speedup moved to A12 (grouping) |
| A11-K2 | Thm (ii): segments independent ("carry-in of an opener is the zero state") | **REFUTED as implemented** for non-finite data (0 × NaN) | hunt-w3 `a11_nan_states.py` (seed 99), `a11_select_repair.py` | A8 resets are selects, opener carry-ins neither stored nor read; isolation test (fp64/bf16x1/bf16x2) bitwise vs per-row; mutants "multiplicative reset", "opener carry-in stored" caught |
| A11-K3 | Retained states of the segment schedule (not modelled) | **REFUTED**: 3.5–8× the absolute count, none ever read | hunt-w3 §1.4 | continuation-only storage: `Σ_s(⌈L_s/C⌉−1) < T/C` (LIT-W3 §3.6, ALG-W3 A11.2); asserted |
| A11-K4 | "per-row result bit for bit"; "default A8 schedule unchanged bit for bit" | **NARROWED**: per-row run with the **same chunk rule**; A8 unchanged only when h0 is given | hunt-w3 §1.2, ALG-W3 A11.5, `a8_h0none_bits.py` | wording fixed in impl docstrings and THM-A8/A9/A11 |
| D8-K1 | Loss correct for every teacher (ε = 0 included) | **REFUTED** (04:15–04:24): ε = 0 returned KL + log(1 − p_T) | alg-w3 interim, hunt-w3 K1 | Q_c = 0 cells contribute P_c; `test_empty_teacher_tail_is_the_true_bucket_kl`, `test_adversarial_rows` |
| D8-K2 | "Binary32-level relative error"; φ-form "30× better near the teacher" | **REFUTED for the gradient near the teacher**: log-ratio cells give O(1) gradient error at a 1e−6 logit gap | LIT-W3 §4.5 (`chk/d8_forms.py`); own 20-seed table (THM-D8 §4: median 0.25 rel-L2) | centred form (Barron et al. Eq. 9 on K + 1 cells, with the S_Q − 1 term); `test_centred_form_near_the_teacher`; mutant "uncentred t" caught |
| D8-K3 | Finite for all inputs | **REFUTED**: centred form overflowed at τ = 30 for a flipped student (inf/NaN in binary32); −inf teacher logit → NaN; weight-0 rows with NaN h → NaN | hunt-w3 K2, K3, K5 | `EXP_SAFE` fallback, large-ratio `(P − Q) − Q t`, Q_c = 0 cells, compacted inactive rows; tests + mutants |
| D8-K4 | "Zero MAC regression vs the D7 CE head" | **REFUTED** (×4/3 at every N: always recomputed) | hunt-w3 K4 | stage the row tile of logits by D7's rule; test asserts `2·macs == D7.plan(...)["flops"]` |
| D8-K5 | Student tail mass handled uniformly | **REFUTED for `tau=None`** (tail 110 nats down underflowed on the shared max) | hunt-w3 D8-6 | tail log-sum with its own running max; adversarial-row test; mutant "tail sum on the shared max" caught |
| D8-K6 | SRAM for any K | **NARROWED**: K ≤ 630 (row tile 16) | hunt-w3 D8-10 | `row_tile` raises above; documented |

Regenerated after the fixes: `benchmarks/a9_fused_block/thm_a9_cost.json`, `benchmarks/a11_segment_scan/thm_a11_cost.json`,
`benchmarks/d8_topk_head/thm_d8_cost.json`. Mutation scripts: `scratch/coord1/lead/w3_mutations.py` (A9 4/4, A11 4/4,
A8 3/3), `scratch/coord1/lead/d8_mutations.py` (10/10).
