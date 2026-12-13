# `halo_lean_unified` — Unified 432-Certificate Lean 4.36 Verification Suite

A single, publication-ready Lean `v4.36.0` / Mathlib `v4.36.0` formal verification repository (`38,038` LOC across `102` `.lean` files; `1,689` Lean `theorem`/`lemma` declarations) shipping **432 curated certificates** (`229` RL/RLVR + `203` numerics/systems) unifying **Wave 1 (15)**, **Wave 2 (19)**, **Wave 3 (15)**, **Wave 4 (74)**, **Wave 5A (97)**, **Wave 5B (66)**, **Wave 6 (24)**, **Wave 7 (30)**, **Wave 8 (33)**, **Wave 9 (37)**, and **Wave 10 (22)** across **21 theorem families** (`THM-A1`, `B1`, `B2`, `B3`, `B9`, `C2`, `D1`, `D2`, `D3`, `D7`, `E2`, `E3`, `E9`, `E11`, `F1`, `G1`, `G2`, `G3`, `G4`, `H2`, `H10`) and **7 paper targets (`P1–P7`)**.

## Verification Guarantees

- **49 / 49 Frozen `SPEC PASS` (Waves 1–3):** Every frozen Wave 1–3 proof declaration remains byte-for-byte intact and is verified definitionally (`Meta.isDefEq`) AND kernel-checked (`example : Spec := Proof`) in `HaloUnified/Audit/CheckSpecs.lean`.
- **432 / 432 `AUDIT PASS` (Waves 1–10):** Every curated certificate depends **strictly** on the standard Lean 4 axiom whitelist `{propext, Classical.choice, Quot.sound}` (`G3_Claim5_DoubleBufferingRefutation` and `G3_Claim7_UnimodalityRefutation` constructive over `{propext, Quot.sound}` only).
- **External `leanchecker` Verification (Waves 6–10):** `scripts/verify_all.sh` runs Lean's external C++ kernel checker (`lake env leanchecker`) across all **28 Waves 6–10 substantive modules** (`146` RL/RLVR certificates); Waves 1–5 are verified by the full `lake build HaloUnified` + `CheckSpecs.lean` kernel audit.
- **Zero Forbidden Tokens:** Automated static hygiene gate rejects `sorry`, `admit`, `axiom `, `unsafe`, `partial`, `implemented_by`, `native_decide`, `ofReduceBool`, `trustCompiler`, and `sorryAx` across `HaloUnified.lean` and `Wave1/`..`Wave10/`.
- **Prebuilt Mathlib Cache:** Run `lake exe cache get` inside `lean/` to fetch the prebuilt Mathlib `v4.36.0` `.olean` cache into `.lake/packages` (zero Mathlib recompilation required).
- **Certificate Integrity:** All `432` curated declarations carry tag `PROVEN_LEAN` in [`certificates.json`](./certificates.json) with verified on-disk `proof_file`/`statement_file` SHA-256 digests (`0/432` hash mismatches).

## Quick Verification

```bash
./scripts/verify_all.sh
```

Expected final summary lines:

```text
Summary: SPEC PASS = 49/49 (frozen Waves 1-3) | AUDIT PASS = 432/432 (Waves 1-10) | FAIL = 0
=== ALL 432/432 UNIFIED LEAN 4.36 VERIFICATION GATES PASSED ===
```

## Exact Rational Errata: `THM-A1 §8.6 Proposition B`

Machine-checked formalization (`HaloUnified.Wave1.Proofs.A1.A1_PropB_Sterbenz` and `HaloUnified.Wave2.Proofs.P5.P5_PropB_TightBound`) identified and resolved a minor algebraic omission in the simplified display bound of `THM-A1 §8.6 Proposition B`:

- **Exact rational correction** at `k = 21`, `u = 2⁻⁸`: manuscript display `1037 / 1,441,792` (`7.192438e-4`) vs. sharp Lean-certified bound `69,639,609 / 94,489,280,512` (`7.370107e-4`, **`+2.4702%`** excess; leading omitted term is literally `+u² = 2⁻¹⁶` = `85.9%` of the gap) at `u32 = 0` and `4,563,921,134,777 / 6,192,449,487,634,432` (`7.370139e-4`) at `u32 = 2⁻²⁴`, with exact attainment at `δ = (-u, +u, -u, +(u + u32))`.
- **Optimal integer shift:** `k* = 22 -> 21`, validating the manuscript's chosen operating point `k = 21`.
- **Machine-readable record:** Recorded under `thm_a1_8_6_errata` in [`certificates.json`](./certificates.json).

## Coverage by Wave

| Wave | Scope & Highlights | Modules | Certificates |
| :--- | :--- | :---: | :---: |
| **Wave 1** | `THM-E9` (Theorem LP & Schwarz `dω ≠ 0`), `THM-H2`, `THM-G3`, `THM-B9`, `THM-A1` | 15 | 15 |
| **Wave 2** | `THM-G2/G4` (`P1`), `THM-D1` (`P2`), `THM-B9` (`P3`), `THM-B1` (`P4`), `THM-A1` (`P5`) | 10 | 19 |
| **Wave 3** | `THM-C2` (`Q1`), `THM-E3` (`Q2`), `THM-E11` (`Q3`), `THM-D3` (`Q4`), `THM-B2` (`Q5`) | 10 | 15 |
| **Wave 4** | **Quantization-Induced Curl + `THM-H10` SR**, **Universal Pfaffian Graded GRPO Contact-Form Theorem + Binary Miracle + `GAP-L1`**, **`P1` End-to-End Bridge + Sharp `+1` Bound**, **Associative `3×3` Matrix Error Monoid** | 12 | 74 |
| **Wave 5A** | **`THM-B3`** (Null-Space Polar & Bi-Orthogonal Erasure Cliff), **`THM-D2/D7`** (Water-Filling KKT & Centered Entropy Monoid + Grönwall), **`THM-F1`** (Post-Norm Disk & Duhamel Pass-Untying), **`THM-E2`** (Inclusive Subtree Bias), **`THM-G1`** (Timeline Lemma) | 15 | 97 |
| **Wave 5B** | **`THM-G1`** (Monotone Threshold `R..Q..X` + `K1/K2/K3` + State Count/Drift), **`THM-E2`** (Surprisal Curl + `α_crit` + Entropy `fderiv`), **`THM-F1`** (Terminal-Only Impossibility + 3-Depth Hilbert Minimax `√(1+4Λ²) < 1+2Λ`) | 9 | 66 |
| **Wave 6** | Cross-context shrinkage outlier (`W6.1`), dynamic-filtering selection curl (`W6.2`), geometric-mean ratio Jensen bias (`W6.3`), logistic margin collapse vs. quadratic (`W6.4`), discounted-chain non-exact curl (`W6.5`) | 5 | 24 |
| **Wave 7** | Weighted mean & Bessel scaling (`W7.1`), global batch whitening & mixture shift (`W7.2`), quadratic pairwise support shift (`W7.3`), dyadic binade-edge asymmetry (`W7.4`), retrospective selection bias (`W7.5`), masked ratio bias & positive drift (`W7.6`) | 6 | 30 |
| **Wave 8** | Cyclic tournament & Gibbs max (`W8.1`), asymmetric sigmoid utility obstructions (`W8.2`), length-divided partition obstruction (`W8.3`), log-odds boundary singularity (`W8.4`), zero-sum saddle vs. cyclic replicator (`W8.5`), linear-embedding likelihood displacement (`W8.6`) | 6 | 33 |
| **Wave 9** | Variable-horizon score & baseline (`W9.1`), metric steepest ascent & discount bias (`W9.2`), performance difference & mean-KL obstruction (`W9.3`), exponential TD telescoping & timeout bias (`W9.4`), clipped surrogate unboundedness & drop (`W9.5`), soft backup contraction & tanh singularity (`W9.6`), truncated importance contraction & shift (`W9.7`) | 7 | 37 |
| **Wave 10** | Submersion pullback obstruction (`W10.1`), general-group Bessel std Frobenius (`W10.2`), multi-context bilinear Frobenius (`W10.3`), literal mixed-group IS bias (`W10.4`) | 4 | 22 |
| **Root + Audit** | `HaloUnified.lean`, `HaloUnified/Audit/{AxiomCheck,CheckSpecs}.lean` | 3 | **432 / 432** |

## Coverage by Paper Target (`P1–P7`)

| Paper | Title | Theorem Families | Curated Certificates |
| :---: | :--- | :--- | :---: |
| `P1` | Combinatorial Sequence Packing, Rematerialization DP & Weight-Sync Scheduling | `THM-G1`, `THM-G2`, `THM-G3`, `THM-G4` | **47** |
| `P2` | Streaming Exponential-Family Divergence Monoids, Top-K Tail Reconstruction & Sharded Protocols | `THM-D1`, `THM-D2`, `THM-D3`, `THM-D7` | **29** |
| `P3` | Low-Precision Tensor-Core Accumulation, Block-FP4 Quantization & Keyed Stochastic Rounding | `THM-H2`, `THM-B9`, `THM-C2`, `THM-H10` | **49** |
| `P4` | Finite-Precision Polar Orthogonalization & Double-Sided Null-Space Projection | `THM-B1`, `THM-B2`, `THM-B3` | **33** |
| `P5` | Sub-3-GEMM Semiseparable Contractions & Oblivious Two-Product Rounding | `THM-A1` | **4** |
| `P6` | Non-Exact Policy Gradients, Contact Forms, Quantization-Induced Curl & Tree Shrinkage in RLVR | `THM-E2`, `THM-E3`, `THM-E9`, `THM-E11`, `THM-H10` | **229** |
| `P7` | Looped-Transformer Contractivity, Pre-Norm Disk Obstructions & Discrete Duhamel Pass-Untying | `THM-F1` | **41** |
| **Total** | **All 7 Papers (`229` RL/RLVR + `203` numerics/systems)** | **21 Theorem Families** | **432** |

See [`certificates.json`](./certificates.json) for the complete machine-generated registry (`schema_version 3.4.0`) mapping every declaration to its theorem family, source reference, paper target, verified SHA-256 digests, verified axiom set, and `PROVEN_LEAN` status.
