# `halo_lean_unified` — Unified 286-Theorem Lean 4.36 Certification Suite

A single, publication-ready Lean `v4.36.0` / Mathlib `v4.36.0` formal verification repository (`31,460` LOC) unifying **Wave 1 (15 theorems)**, **Wave 2 (19 theorems)**, **Wave 3 (15 theorems)**, **Wave 4 (74 theorems)**, **Wave 5A (97 theorems)**, and **Wave 5B Air-Gapped Fable 5.2 Pure-Math Completion (66 theorems)** across **21 Halo math-vault theorem families** (`THM-A1`, `B1`, `B2`, `B3`, `B9`, `C2`, `D1`, `D2`, `D3`, `D7`, `E2`, `E3`, `E9`, `E11`, `F1`, `G1`, `G2`, `G3`, `G4`, `H2`, `H10`) and **7 paper targets (`P1–P7`)**.

## Verification Guarantees

- **49 / 49 Frozen `SPEC PASS` (Waves 1–3):** Every frozen Wave 1–3 proof declaration remains byte-for-byte intact and is verified definitionally (`Meta.isDefEq`) AND kernel-checked (`example : Spec := Proof`) in `HaloUnified/Audit/CheckSpecs.lean`.
- **286 / 286 `AUDIT PASS` (Waves 1–5):** Every theorem depends **strictly** on the standard Lean 4 axiom whitelist `{propext, Classical.choice, Quot.sound}` (`G3_Claim5_DoubleBufferingRefutation` and `G3_Claim7_UnimodalityRefutation` constructive over `{propext, Quot.sound}` only).
- **72 / 72 External `leanchecker` PASS:** All `36` original Wave 1–3 substantive modules AND all `36` Wave 4 & Wave 5 substantive modules independently verified by Lean's external C++ kernel checker (`lake env leanchecker`).
- **Zero Forbidden Tokens:** Automated static hygiene gate rejects `sorry`, `admit`, `axiom `, `unsafe`, `partial`, `implemented_by`, `native_decide`, `ofReduceBool`, `trustCompiler`, and `sorryAx` across `HaloUnified.lean` and `Wave1/`..`Wave5/`.
- **Zero Mathlib Rebuild:** `.lake/packages` symlinks directly to the prebuilt Mathlib `v4.36.0` cache at `/home/ubuntu/halo-scratch/formal_spine/lean_cert/.lake/packages` (`lake build HaloUnified` completes in ~25–36 s with zero Mathlib recompilation).
- **Epistemic Status:** All `286` declarations carry `halo_contracts` tag `PROVEN_LEAN` in `certificates.json` with verified on-disk `vault_source_file` paths and SHA-256 digests (`0/286` broken paths).

## Quick Verification

```bash
./scripts/verify_all.sh
```

Expected final summary line:

```text
Summary: SPEC PASS = 49/49 (frozen Waves 1-3) | AUDIT PASS = 286/286 (Waves 1-5) | FAIL = 0
=== ALL 286/286 UNIFIED LEAN 4.36 VERIFICATION GATES PASSED ===
```

## Exact Rational Errata: `THM-A1 §8.6 Proposition B`

Machine-checked formalization (`HaloUnified.Wave1.Proofs.A1.A1_PropB_Sterbenz` and `HaloUnified.Wave2.Proofs.P5.P5_PropB_TightBound`) identified and resolved a minor algebraic omission in the simplified display bound of `THM-A1 §8.6 Proposition B`:

- **Exact rational correction** at `k = 21`, `u = 2⁻⁸`: manuscript display `1037 / 1,441,792` (`7.192438e-4`) vs. sharp Lean-certified bound `69,639,609 / 94,489,280,512` (`7.370107e-4`, **`+2.4702%`** excess; leading omitted term is literally `+u² = 2⁻¹⁶` = `85.9%` of the gap) at `u32 = 0` and `4,563,921,134,777 / 6,192,449,487,634,432` (`7.370139e-4`) at `u32 = 2⁻²⁴`, with exact attainment at `δ = (-u, +u, -u, +(u + u32))`.
- **Optimal integer shift:** `k* = 22 -> 21`, validating the manuscript's chosen operating point `k = 21`.
- **Full errata document:** [`THM_A1_8_6_ERRATA.md`](/home/ubuntu/halo-scratch/formal_spine/gold_mining/exp4_competition_audit/THM_A1_8_6_ERRATA.md).

## Coverage by Wave

| Wave | Scope & Highlights | Modules | Theorems |
| :--- | :--- | :---: | :---: |
| **Wave 1** | `THM-E9` (Theorem LP & Schwarz `dω ≠ 0`), `THM-H2`, `THM-G3`, `THM-B9`, `THM-A1` | 15 | 15 |
| **Wave 2** | `THM-G2/G4` (`P1`), `THM-D1` (`P2`), `THM-B9` (`P3`), `THM-B1` (`P4`), `THM-A1` (`P5`) | 10 | 19 |
| **Wave 3** | `THM-C2` (`Q1`), `THM-E3` (`Q2`), `THM-E11` (`Q3`), `THM-D3` (`Q4`), `THM-B2` (`Q5`) | 10 | 15 |
| **Wave 4** | **Quantization-Induced Curl + `THM-H10` SR**, **Universal Pfaffian Graded GRPO Contact-Form Theorem + Binary Miracle + `GAP-L1`**, **`P1` End-to-End Bridge + Sharp `+1` Bound**, **Associative `3×3` Matrix Error Monoid** | 12 | 74 |
| **Wave 5A** | Live-in-Halo Families: **`THM-B3`** (Null-Space Polar & Bi-Orthogonal Erasure Cliff), **`THM-D2/D7`** (Water-Filling KKT & Centered Entropy Monoid + Grönwall), **`THM-F1`** (Opens Family F! Post-Norm Disk & Duhamel Pass-Untying), **`THM-E2`** (Inclusive Subtree Bias), **`THM-G1`** (Timeline Lemma) | 15 | 97 |
| **Wave 5B** | Air-Gapped Fable 5.2 Pure-Math Completion: **`THM-G1`** (Monotone Threshold `R..Q..X` + `K1/K2/K3` + State Count/Drift), **`THM-E2`** (Surprisal Curl + `α_crit` + Entropy `fderiv`), **`THM-F1`** (Terminal-Only Impossibility + 3-Depth Hilbert Minimax `√(1+4Λ²) < 1+2Λ`) | 9 | 66 |
| **Audit** | `HaloUnified/Audit/{AxiomCheck,CheckSpecs}.lean` | 2 | **286 / 286** |

## Coverage by Paper Target (`P1–P7`)

| Paper | Title | Vault Theorem IDs | Certified Theorems |
| :---: | :--- | :--- | :---: |
| `P1` | Combinatorial Sequence Packing, Rematerialization DP & Weight-Sync Scheduling | `THM-G1`, `THM-G2`, `THM-G3`, `THM-G4` | **47** |
| `P2` | Streaming Exponential-Family Divergence Monoids, Top-K Tail Reconstruction & Sharded Protocols | `THM-D1`, `THM-D2`, `THM-D3`, `THM-D7` | **29** |
| `P3` | Low-Precision Tensor-Core Accumulation, Block-FP4 Quantization & Keyed Stochastic Rounding | `THM-H2`, `THM-B9`, `THM-C2`, `THM-H10` | **49** |
| `P4` | Finite-Precision Polar Orthogonalization & Double-Sided Null-Space Projection | `THM-B1`, `THM-B2`, `THM-B3` | **33** |
| `P5` | Sub-3-GEMM Semiseparable Contractions & Oblivious Two-Product Rounding | `THM-A1` | **4** |
| `P6` | Non-Exact Policy Gradients, Contact Forms, Quantization-Induced Curl & Tree Shrinkage in RLVR | `THM-E2`, `THM-E3`, `THM-E9`, `THM-E11`, `THM-H10` | **83** |
| `P7` | Looped-Transformer Contractivity, Pre-Norm Disk Obstructions & Discrete Duhamel Pass-Untying | `THM-F1` | **41** |
| **Total** | **All 7 Papers** | **21 Vault Theorem Families** | **286** |

See [`certificates.json`](./certificates.json) for the complete machine-generated registry (`schema_version 3.1.0`) mapping every declaration to its vault ID, verified vault path, paper target, SHA-256 digests, verified axiom set, and `halo_contracts` epistemic tag (`PROVEN_LEAN`).
