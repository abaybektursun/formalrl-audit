# THM-D8 — Numerically stable top-K distillation head inside the fused softcapped head

Problem D8 (priority 1). Coordinator `math-swarm-1-semisep-divergences`.
Implementation: `impl/d8_topk_distill_head.py` (162 lines; reuses D7's tile helpers `_logits`, `_cap`, `_Prec`, its tile
constants and `STAGE_BUDGET` from `impl/d7_fused_head_kernels.py`). Verification: `verify/test_thm_d8_topk_distill_head.py`
(24 tests, 0.8 s; dense binary64 oracle, complex-step, adversarial rows). Data: `benchmarks/d8_topk_head/thm_d8_cost.json`.
Mutation check: `scratch/coord1/lead/d8_mutations.py` (10/10 caught). Precision numbers: `scratch/coord1/lead/d8_doc_numbers.py`,
`d8_near_seeds.py`.

**Revision (wave 3, after review).** The first verified version (04:15) had five reproducible defects found by the
counterexample hunter (`notes/coord1/HUNT-W3.md` §3.2, repro `scratch/coord1/hunt-w3/d8_kills.py`): wrong loss at ε = 0,
NaN with a −inf teacher logit, NaN for inactive rows, ×4/3 MACs vs D7 (no staging), and the student tail underflowing
with `tau=None`. The literature scout (`notes/coord1/literature/LIT-W3.md` §4) showed that its log-ratio cells lose all
gradient digits near the teacher. All are fixed below and each has a regression test. The corrections are recorded in
`kills/KILL-A9-A11-D8-wave3-corrections.md`.

## 0. Status

| claim | status |
|---|---|
| Streamed loss = bucket KL(q‖p) (THM-D2) for softcapped student logits; N, M not tile multiples; K from 1 to 100; K = M; ε = 0; −inf teacher logits; inactive rows | vs dense binary64 oracle `< 1e−11` |
| Gradient = exact cotangent `S_Q p_j − q̂_j` (S_Q = Σ of the wire Q) through the softcap into h, W, b | vs complex-step / exact formula `< 1e−11` |
| Near the teacher, the centred form keeps the top-K gradient at the binary32 level; the log-ratio form loses all digits | measured (20 seeds, rel-L2): centred ≤ 5.9e−6 vs log-ratio median 0.25 at η = 1e−6, ε = 1.8e−5 (table §4) |
| Loss relative error at the binary32 level for teacher tail mass ε from 0.9 to 4e−10 and for student tail mass down to 1e−14 (direct tail sums, own running max); subtraction forms fail | measured 9.1e−9–1.5e−6; subtraction non-finite from ε ≈ 2e−8 |
| No overflow: a student strongly disagreeing with the teacher at τ = 30 (centred exponents > 88.7) | regression test (falls back to the log-ratio normaliser) |
| SRAM ≤ 192 KiB per program for K ≤ 630 | accounted (row tile 64 / 32 / 32 / 16 for K = 32 / 64 / 128 / 256–630) |
| MACs = D7 CE head's guarded count at every N (row tile of logits staged); teacher traffic 2K + 2 scalars per row | counted, asserted equal to `D7.plan` |

## 1. Operator

Student `z = τ tanh((h W^T + b)/τ)` (`h` N×H, `W` M×H), `p = softmax(z)`. Teacher oracle per row: indices `I` (K, distinct),
logits `y_I`, `log Z_q`, `log Z_tail^q = log Σ_{j∉I} e^{y_j}`, so `Q_i = e^{y_i − log Z_q}`, `Q_T = ε = e^{log Z_tail^q − log Z_q}`
(never `1 − Σ_I q_i`). Loss per row: the (K+1)-cell divergence `Σ_c Q_c φ(t_c)`, `t_c = log P_c − log Q_c`,
`φ(t) = expm1(t) − t ≥ 0`, `P_T = Σ_{j∉I} p_j`. When `Σ_c Q_c = Σ_c P_c = 1` this equals `KL(Q‖P)`. In general it equals
`S_Q KL(Q̄‖P̄) + S_Q φ(log S_P − log S_Q)` (ALG-W3 D8.1), which is the exact function of the wire values that the module
evaluates and differentiates. A cell with `Q_c = 0` contributes its limit `P_c`.
Practical note (ALG-W3 D8.7): `log Z_q = LSE(y_I, log Z_tail^q)` can be formed in binary64 on the receiver, so the wire
can drop to 2K + 1 scalars with `S_Q − 1 = O(1e−16)`. Production teachers served by vLLM return only top-k
log-probabilities, so `log Z_tail^q` needs a teacher-side change (LIT-W3 §4.3).

## 2. Algorithm and correctness

**Pass 1** (per row tile over vocabulary sub-tiles; pre-cap logits of the row tile staged when `BT·M·4 ≤ STAGE_BUDGET`,
D7's rule): two online log-sum-exps, one over all logits `(m, s)` and one over the tail `(m_T, s_T)` with its own running
max (so the tail log-sum cannot underflow), plus the gathered `z_I`. `lse = m + log s`, `lse_T = m_T + log s_T`.
Tile sums use the engine precision. The per-row merge chain (`s`, `s_T` and their rescales) is binary64: these are
per-row scalars with O(tiles) operations. Binary32 merges lose the low bits of small tile sums once the max tile has
been seen. prec-w3 proved and measured up to 112 u32 in `s` at M = 262144 with a binary32 chain, ≤ 1.2 u32 with binary64
(PREC-W3 D8.1). Own check (`scratch/coord1/lead/d8_swamp_probe.py`, M = 262144, confident rows): max error of
`lse` 8.9 → 2.2 u32, of `lse_T` 17.2 → 3.1 u32.

**Cells.** With `δ_i = z_i − y_i`, `δ_T = lse_T − log Z_tail^q`, `μ = Σ_c Q_c δ_c`, `d = δ − μ`:
`t_c = d_c − log Σ_c Q_c e^{d_c}` exactly (both sides equal `δ_c − (lse − log Z_q)`). The normaliser is evaluated as
* `log1p((S_Q − 1) + Σ_c Q_c expm1(d_c) + Σ_{Q_c = 0} e^{z_c − log Z_q − μ})`, the centred form (Barron–Gnanapragasam–
  Tschannen 2026, Eq. 9, lifted to K + 1 cells; the `S_Q − 1` term keeps it exact for rounded wire values), whenever every
  exponent is ≤ `EXP_SAFE = 80`;
* `lse − log Z_q − μ` otherwise (only when the student is far from the teacher, where there is nothing to cancel).

Cell terms are `Q φ(t)` for `t ≤ 1` and `(P − Q) − Q t` with `P = e^{log Q + t}` for `t > 1` (no expm1 overflow).
**Coefficients.** `c_i = (P_i − Q_i) + (S_Q − 1) p_i` on I (`S_Q p_i` if `Q_i = 0`); tail `dz_j = p_j ((S_Q − 1) − expm1(−t_T))`
if `t_T ≥ −1`, else `S_Q p_j − Q_T e^{z_j − lse_T}` (no overflow, no cancellation).
**Pass 2** (staged or recomputed logits): `dz_j = c_I[slot]` on I, the tail formula elsewhere; `du = dz · sech²(u/τ)`;
`h̄ += du W`, `W̄ += du^T h`, `b̄ += Σ du`. Per row: K indices, `c_I[K]`, `(lse, lse_T, S_Q, Q_T, t_T)`.
**Inactive rows** (weight 0, or a row of −1 indices) are compacted away: NaN in them does not leak.
*Correctness.* Pass 1 is the online-LSE recurrence on two masked sums. The cotangent of `Σ_c Q_c φ(t_c)` with respect to
`z_j` is `S_Q p_j − q̂_j`, with `q̂_j = Q_i` on I and `Q_T p_j / P_T` on the tail (PROVED independently in ALG-W3 D8.2, SymPy
and 80-digit mpmath). Each coefficient above is that expression rewritten without cancellation. Edge cases: K = M (no
tail cell); ε = 0 (tail term `P_T`, coefficient `S_Q p_j`); `y_i = −∞` (term `P_i`, coefficient `S_Q p_i`). ∎

## 3. SRAM (per program; bf16 operands 2 B, binary32 4 B)

D7's tile terms with row tile BT plus the D8 per-row state (pass 1: K int32 indices, `(m, s, m_T, s_T)`, `z_I[K]`;
pass 2: K indices, `(lse, lse_T, S_Q, Q_T, t_T)`, `c_I[K]`). `row_tile(K)` takes the largest BT ∈ {64, 32, 16} that fits:

| K | BT | pass 1 | pass 2 |
|---|---|---|---|
| 32 | 64 | 162.0 KiB | 177.8 KiB |
| 64 | 32 | 121.5 KiB | 145.1 KiB |
| 128 | 32 | 137.5 KiB | 161.1 KiB |
| 256 | 16 | 117.3 KiB | 144.8 KiB |
| 630 | 16 | 164.0 KiB | 191.6 KiB |

K > 630 raises (K = M − 1 is therefore unsupported for M > 631). A smaller row tile streams W more often than D7 does,
which costs bandwidth (CONJECTURED; hunt-w3 D8-10).

## 4. Floating point (measured; binary32 statistics, binary32 wire scalars)

**Teacher tail mass** (32 rows, M = 4000, K = 32, teacher = student + noise, teacher tail shifted to set ε; loss rel. err.):

| teacher tail shift | ε (median) | KL | this module | subtraction forms (`1 − Σ q_I`, `1 − Σ p_I`) |
|---|---|---|---|---|
| 0 | 0.91 | 1.1e−4 | 1.5e−6 | 3.5e−5 |
| 8 | 3.5e−3 | 2.44 | 4.5e−8 | 2.1e−8 |
| 16 | 1.2e−6 | 2.47 | 1.3e−8 | 3.0e−8 |
| 20 | 2.2e−8 | 2.47 | 9.1e−9 | non-finite |
| 24 | 4.0e−10 | 2.47 | 7.2e−8 | non-finite |

**Near the teacher** (one row, M = 4096, K = 32, teacher = student + η·noise, both tails shifted; relative L2 error of the
top-K gradient, 20 seeds, max for the centred form, median for the log-ratio form):

| η | tail shift (ε) | centred (this module) max | log-ratio cells median (max) |
|---|---|---|---|
| 1e−6 | 6 (7e−3) | 2.4e−3 | 0.24 (0.71) |
| 1e−6 | 12 (1.8e−5) | 5.9e−6 | 0.25 (0.71) |
| 1e−4 | 6 | 2.3e−5 | 2.5e−3 (6.7e−3) |
| 1e−2 | 6 | 2.7e−7 | 2.4e−5 (6.8e−5) |
| 1e−2 | 12 | 1.1e−7 | 2.6e−5 (7.2e−5) |

The centred form's remaining floor comes from `δ_T`. Its absolute error is about `ulp(|log Z_tail|)`, from the binary32
wire value and the binary32 student tail log-sum, and it enters every `t_i` through `μ` with weight ε. So it matters only
near the teacher with a large teacher tail. There it is set by the wire format; shipping `log Z_tail^q` in binary64, or
as hi + lo, removes it. When student = teacher on the wire, the top-K gradient is below `1e−6·max p` (asserted).
In the (1,8,7) engine, gradients carry a 1.5e−3–1.8e−3 relative error from the (1,8,7) cast of `du` in the backward GEMMs,
as in D7, independent of ε. Mid-range precision was checked independently in hunt-w3 (≤ 2.9 u32 for ε from 0.37 to 4e−27).

## 5. Cost (per evaluation; H = 4096, K = 64, training; row tile staged: 32·M·4 B = 32 MiB at M = 262144)

| N | MACs (M = 262144) | = D7 guarded count | dense teacher logits | oracle (2K + 2 scalars/row) |
|---|---|---|---|---|
| 1024 | 3.30e12 | yes | 0.50 GB | 0.53 MB |
| 2048 | 6.60e12 | yes | 1.00 GB | 1.06 MB |
| 4096 | 1.32e13 | yes | 2.00 GB | 2.11 MB |
| 8192 | 2.64e13 | yes | 4.00 GB | 4.23 MB |
| 16384 | 5.28e13 | yes | 8.00 GB | 8.45 MB |
| 32768 | 1.06e14 | yes | 16.0 GB | 16.9 MB |

MACs: logits (pass 1) plus the `h̄` and `W̄` GEMMs (pass 2). The logit recompute (×4/3) happens only when a row tile cannot
be staged, exactly as in D7. So there is zero MAC regression at every N, including N = 1024; the test asserts
`2·macs == D7.plan(N, M, H)["flops"]`. Extra per-element work: one comparison against the row's K indices and up to three
exponentials. Teacher traffic is 1008× smaller than dense bf16 teacher logits (K = 64).

## 6. Verification map

| claim | test |
|---|---|
| forward | `test_forward_matches_dense_oracle` (4) |
| gradients | `test_backward_matches_complex_step` (4) |
| validation, K = M | `test_input_validation_and_full_vocabulary_topk` |
| teacher-tail precision | `test_precision_direct_tail_vs_subtraction_binary32` (5) |
| student-tail precision | `test_precision_student_tail_tiny` |
| near-teacher gradient (centred form) | `test_centred_form_near_the_teacher` (5) |
| ε = 0 is the true bucket KL | `test_empty_teacher_tail_is_the_true_bucket_kl` |
| adversarial rows: ε = 0, flipped student at τ = 30, −inf teacher logit, tail underflow, S_Q ≠ 1 | `test_adversarial_rows` (fp64, bf16) |
| inactive rows, staging bitwise = recompute, MACs = D7 | `test_inactive_rows_staging_and_d7_mac_parity` |
| SRAM, cost table | `test_sram_and_cost_table` |

## 7. Prior art and limitations

The centred cells follow Barron et al. (arXiv 2610.31642, Eq. 9). Liger-Kernel's `fused_linear_kl_div` (PR #1555)
applies it to dense distillation. Every top-K tail implementation found (verl `tail_kl.py`, TA-OPD, LFM2) forms the
tail by subtraction (LIT-W3 §4). This module uses the student-shaped (unclipped) tail. The clipped tail recommended by
THM-D2 is follow-up D9; its design is in `notes/coord1/THEO-D8.md`, and the `K + 4`-scalar pass-2 form was proved in
ALG-W3 D8.6. Membership is a comparison against all K indices per element; on hardware this would use sorted indices
and a per-tile pointer. prec-w3 recommends a TwoSum on `z_i − y_i` (6 flops × K per row). It reports head-coefficient
accuracy 1.2e−4–2.5e−3 for KL ≥ 1e−5 with it, and notes that the student logits' own binary32 error (Δ ≤ 6.2e−6) moves
the KL 3–30× more than the evaluation does (PREC-W3 §1.6, §1.10). This module rounds `δ_i` once and does not apply it.
There is no accelerator timing.
