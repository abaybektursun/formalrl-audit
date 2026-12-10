# Claude Math Vault — Complete Cartography, Verification Audit, Kill Taxonomy & Wave 4 Frontier

> **Audit Date:** `2026-12-10` | **Safety Posture:** `/home/ubuntu/halo-scratch/` and `/home/ubuntu/projects/` treated strictly READ-ONLY (all pytest runs isolated in a writable scratch sandbox copy).
> **Machine-Readable Inventory:** [`vault_inventory.json`](file:///home/ubuntu/.gemini/antigravity-cli/brain/428ec3bb-c203-4b40-bd5c-82b526d49757/scratch/math_audit/vault_topo/vault_inventory.json)

---

## 1. Executive Telemetry & Vault Reconciliation

| Metric | Exact Count | Notes / Reconciliation |
|---|---:|---|
| Total `REGISTRY.json` problems (`A`–`I`) | **111** | `55` verified, `8` in_progress, `31` open, `13` deferred, `4` killed |
| Theorem manuscripts (`snapshot/theorems/THM-*.md`) | **57** | `55` verified in `REGISTRY.json` + `2` in-progress draft manuscripts (`THM-F6`, `THM-H10`) |
| Additional artifact-bearing IDs (no `THM-*.md`) | **6** | `3` in-progress with `impl/` (`E14`, `G10`, `H11`) + `3` killed with `impl/`+`verify/` (`G9`, `I4`, `I5`) -> **63 total** (`57+3=60` active) |
| Drop-in production modules (`snapshot/impl/`) | **67** | Python/NumPy/Numba + C++17/OpenMP/AVX-512 reference kernels |
| Verification pytest suites (`snapshot/verify/test_*.py`) | **62** | Live sandbox sweep: **55 PASS (`88.7%`)**, `5 FAIL`, `2 ERROR`, `0 TIMEOUT`, `2,157` passing cases |
| Lean 4.36 + Mathlib formalized (`halo_lean_unified`) | **14 / 57** (`24.6%`) | **49** zero-`sorry`, whitelist-axiom declarations across Waves 1–3 & Papers P1–P6 |
| **Unformalized manuscripts (Wave 4 goldmine)** | **43** | Includes **0%** coverage in Families `F` (`0/2`) & `I` (`0/3`), and **5** theorems live in Halo code |
| Wired into `halo_contracts` (`primitives_29.py`) | **30** | SRAM-verified kernel morphisms (`A`, `C`, `D`, `G6`, `H`, `I`) |
| Explicitly cited (`THM-*`) in live Halo worktrees | **11** | `A3, B1, B2, B3, D1, E2, E3, E9, G1, H1, H9` (plus implicit live adoption of `A1/A2/A8/C1/C2/D7/G2/G3/G4/H10`) |
| Adversarial kill artifacts (`snapshot/kills/`) | **125 `.md` + 39 `.py`** | **191** individual numbered kills registered in `REGISTRY.json` (`48` external paper/folklore `.md` docs!) |

### Family-Level Coverage Matrix (`A`–`I`)

| Family | Domain | Problems | Verified | In-Prog | Open | Deferred | Killed | Manuscripts | Lean IDs (Decls) | Unformalized MDs | Contracts | Kills (`.md`/`.py`) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **A** | Semiseparable SSD scans & gated short-conv | 16 | 8 | 0 | 4 | 3 | 1 | 8 | 1 (4) | **7** | 8 | 6 / 1 |
| **B** | Minimax polar chains, Gram space & subspace tracking | 18 | 11 | 0 | 4 | 3 | 0 | 11 | 3 (11) | **8** | 0 | 12 / 23 |
| **C** | Routed gated-bilinear MoE & fused E2M1+LoRA | 10 | 6 | 0 | 4 | 0 | 0 | 6 | 1 (3) | **5** | 6 | 6 / 11 |
| **D** | Streaming f-divergence monoids, Top-K tail & TP heads | 13 | 6 | 0 | 6 | 1 | 0 | 6 | 2 (8) | **4** | 6 | 9 / 1 |
| **E** | RLVR/GRPO baselines, prefix-tree RB & stale replay | 16 | 7 | 2 | 5 | 2 | 0 | 7 | 3 (10) | **4** | 0 | 18 / 0 |
| **F** | Iterated RMS-normalized looped dynamical systems | 6 | 1 | 3 | 1 | 1 | 0 | 2 | 0 (0) | **2** | 0 | 5 / 0 |
| **G** | PC-MCK rematerialization DP, IS-BFD & ring weight sync | 13 | 6 | 1 | 2 | 3 | 1 | 6 | 3 (8) | **3** | 1 | 33 / 0 |
| **H** | Cross-track radix trees, Hadamard FP4, soft-Snell & SR | 12 | 7 | 2 | 3 | 0 | 0 | 8 | 1 (5) | **7** | 6 | 29 / 0 |
| **I** | Wide/asym attention, varlen compaction & FP8 replay | 7 | 3 | 0 | 2 | 0 | 2 | 3 | 0 (0) | **3** | 3 | 7 / 0 |

---

## 2. Complete Cartography of All 63 Artifact-Bearing Vault Theorems & Drafts

Legend: **Lean** shows `Wave:Paper (N decls)` if in `certificates.json`, else `—`. **Verify** shows live sandbox sweep result (`PASS`/`FAIL`/`ERROR` + pass count). **Kills** shows `md / py / reg` counts.

| ID | Status | Lean 4.36 | Contract | Live Verify | Kills (md/py/reg) | Impl / Key Halo Consumers | Manuscript Title |
|---|---|---|---|---|---|---|---|
| [**A1**](file:///home/ubuntu/halo-scratch/claude-math-vault/snapshot/theorems/THM-A1-semisep-sub3gemm.md) | `verified` | **W1,W2:P5 (4)** | Yes | PASS (37p/0f) | 1/1/7 | *(theory/verify only)* | Sub-3-GEMM mixed-precision 1-semiseparable contraction and its decay cotangent |
| [**A2**](file:///home/ubuntu/halo-scratch/claude-math-vault/snapshot/theorems/THM-A2-zero5d-chunked-adjoint.md) | `verified` | — | Yes | PASS (34p/0f) | 1/0/1 | *(theory/verify only)* | Reset-aware chunked 1-semiseparable scan: exact adjoint with no retained C×C (5-D) tensor |
| [**A3**](file:///home/ubuntu/halo-scratch/claude-math-vault/snapshot/theorems/THM-A3-gated-shortconv-branch-algebra.md) | `verified` | — | Yes | PASS (73p/0f) | 0/0/1 | a3_short_conv.py · **LIVE(1 files)** | Gated causal short convolutions: exact adjoint, boundary factorisation, radix-tree branches |
| [**A4**](file:///home/ubuntu/halo-scratch/claude-math-vault/snapshot/theorems/THM-A4-semisep-extensions.md) | `verified` | — | Yes | PASS (30p/0f) | 0/0/0 | a4_complex_diag_scan.py, a4_gated_delta_chunk.py | Complex-diagonal and Householder-plus-diagonal chunk scans: forward, exact adjoint, (1,8,7) ... |
| [**A8**](file:///home/ubuntu/halo-scratch/claude-math-vault/snapshot/theorems/THM-A8-tiled-semisep-scan.md) | `verified` | — | Yes | PASS (17p/0f) | 2/0/1 | a8_plan.py, a8_tiled_semisep_scan.py | Tile-scheduled 1-semiseparable chunk scan with segment resets: drop-in forward + exact adjoint |
| [**A9**](file:///home/ubuntu/halo-scratch/claude-math-vault/snapshot/theorems/THM-A9-fused-mamba-block.md) | `verified` | — | Yes | PASS (9p/0f) | 1/0/0 | a9_fused_mamba_block.py | Fused K = 4 conv + chunk scan (Mamba block): the conv output is never materialised |
| [**A11**](file:///home/ubuntu/halo-scratch/claude-math-vault/snapshot/theorems/THM-A11-segment-aware-scan.md) | `verified` | — | Yes | PASS (21p/0f) | 0/0/0 | a11_segment_aware_scan.py | Segment-aware chunking of the 1-semiseparable scan for packed short segments |
| [**A12**](file:///home/ubuntu/halo-scratch/claude-math-vault/snapshot/theorems/THM-A12-grouped-segment-scan.md) | `verified` | — | Yes | PASS (24p/0f) | 0/0/0 | a12_grouped_segment_scan.py | Grouped short-segment scan programs (block-diagonal chunks over a slot-padded stream) |
| [**B1**](file:///home/ubuntu/halo-scratch/claude-math-vault/snapshot/theorems/THM-B1-noise-penalised-minimax-chains.md) | `verified` | **W2:P4 (3)** | — | PASS (45p/0f) | 1/0/7 | b1_noise_penalised_minimax_chains.py · **LIVE(1 files)** | Noise-penalised minimax odd-polynomial chains for the polar factor under (1,8,7) rounding |
| [**B2**](file:///home/ubuntu/halo-scratch/claude-math-vault/snapshot/theorems/THM-B2-gram-segmented-polar.md) | `verified` | **W3:P4 (3)** | — | PASS (32p/0f) | 1/0/3 | b2_gram_segmented_polar.py · **LIVE(1 files)** | Gram-space polar factor on a (1,8,7) / binary32 engine: exact horizon of the 2-contraction s... |
| [**B3**](file:///home/ubuntu/halo-scratch/claude-math-vault/snapshot/theorems/THM-B3-polar-double-sided-nulling.md) | `verified` | — | — | PASS (37p/0f) | 1/1/7 | b3_polar_double_sided_nulling.py · **LIVE(9 files)** | Polar factor under double-sided subspace nulling: exact spectral geometry, exact adjoints, m... |
| [**B4**](file:///home/ubuntu/halo-scratch/claude-math-vault/snapshot/theorems/THM-B4-svdfree-subspace-tracking.md) | `verified` | — | — | PASS (23p/0f) | 2/1/7 | b4_engine.py, b4_svdfree_subspace_tracking.py (+1) | SVD-free top-k singular subspaces to 1e-6 with (1,8,7) contractions: block-fixed-point slici... |
| [**B5**](file:///home/ubuntu/halo-scratch/claude-math-vault/snapshot/theorems/THM-B5-certified-spectral-brackets.md) | `verified` | — | — | PASS (60p/0f) | 1/0/7 | b5_certified_spectral_brackets.py | Certified spectral-norm brackets for polar pre-scaling on a (1,8,7) / binary32 engine |
| [**B9**](file:///home/ubuntu/halo-scratch/claude-math-vault/snapshot/theorems/THM-B9-truncating-accumulator-certificates.md) | `verified` | **W1,W2:P3 (5)** | — | PASS (40p/0f) | 1/2/5 | *(theory/verify only)* | Tensor-core-faithful certificates for the polar pipeline (B1 / B2 / B5) under truncating blo... |
| [**B10**](file:///home/ubuntu/halo-scratch/claude-math-vault/snapshot/theorems/THM-B10-chebyshev-subspace-tracking.md) | `verified` | — | — | FAIL (23p/1f) | 1/7/7 | b10_chebyshev_subspace_tracking.py, subspace_probe.py | Chebyshev-filtered fine phase with per-degree Rayleigh–Ritz for SVD-free subspace tracking |
| [**B11**](file:///home/ubuntu/halo-scratch/claude-math-vault/snapshot/theorems/THM-B11-fp8-polar-certificates.md) | `verified` | — | — | PASS (23p/0f) | 1/3/5 | *(theory/verify only)* | fp8 (e4m3) operands in the polar pipeline: where they are certified, where they are refused |
| [**B12**](file:///home/ubuntu/halo-scratch/claude-math-vault/snapshot/theorems/THM-B12-adaptive-slice-tracking.md) | `verified` | — | — | FAIL (9p/1f) | 1/2/2 | b12_adaptive_slice_tracking.py, subspace_probe.py | Adaptive per-degree slice count for exact-tile subspace tracking |
| [**B14**](file:///home/ubuntu/halo-scratch/claude-math-vault/snapshot/theorems/THM-B14-residual-chebyshev-tracking.md) | `verified` | — | — | FAIL (12p/2f) | 1/1/5 | b14_residual_chebyshev_tracking.py | residual-recurrence (R-ChFSI) Chebyshev degrees for exact-tile subspace tracking. The floor ... |
| [**B16**](file:///home/ubuntu/halo-scratch/claude-math-vault/snapshot/theorems/THM-B16-aposteriori-polar-certificates.md) | `verified` | — | — | PASS (24p/0f) | 1/1/4 | b16_aposteriori_polar_certificates.py | A-posteriori rigorous orthogonality certificates for the (1,8,7) / fp8 polar chain |
| [**C1**](file:///home/ubuntu/halo-scratch/claude-math-vault/snapshot/theorems/THM-C1-packed-gated-bilinear.md) | `verified` | — | Yes | PASS (12p/0f) | 1/0/1 | c1_packed_gated_bilinear.py | Packed gated-bilinear routed bank: lean saved state, exact recompute frontier, segmented bia... |
| [**C2**](file:///home/ubuntu/halo-scratch/claude-math-vault/snapshot/theorems/THM-C2-fused-e2m1-lowrank-contractions.md) | `verified` | **W3:P3 (3)** | Yes | PASS (116p/0f) | 1/6/12 | c2_fused_e2m1_lowrank.py | Fused block-E2M1 + thin low-rank contractions for sparse K-routed gated bilinear banks: exac... |
| [**C5**](file:///home/ubuntu/halo-scratch/claude-math-vault/snapshot/theorems/THM-C5-transposed-fused-e2m1-adjoint-dispatch-regret.md) | `verified` | — | Yes | PASS (25p/0f) | 1/1/1 | c5_fused_e2m1_adjoint.cpp, c5_fused_e2m1_adjoint.py | Transposed fused E2M1 adjoint kernel (fixed summation order) and calibrated-dispatch regret |
| [**C6**](file:///home/ubuntu/halo-scratch/claude-math-vault/snapshot/theorems/THM-C6-lean16-saved-state.md) | `verified` | — | Yes | PASS (13p/0f) | 1/1/4 | *(theory/verify only)* | Lean16 saved state: (1,8,7)-stored bias-split pre-activations with a proven componentwise gr... |
| [**C7**](file:///home/ubuntu/halo-scratch/claude-math-vault/snapshot/theorems/THM-C7-small-bucket-e2m1-adjoint.md) | `verified` | — | Yes | FAIL (17p/10f) | 1/1/1 | c7_small_bucket_e2m1_adjoint.cpp, c7_small_bucket_e2m1_adjoint.py | Small-bucket register paths and a single-read fused recompute/X̄ stream for the frozen E2M1 ... |
| [**C8**](file:///home/ubuntu/halo-scratch/claude-math-vault/snapshot/theorems/THM-C8-regime-gated-lean16.md) | `verified` | — | Yes | PASS (19p/0f) | 1/3/7 | *(theory/verify only)* | Up-only (`up16`) and regime-gated (`auto`) 16-bit saved state for the packed gated-bilinear ... |
| [**D1**](file:///home/ubuntu/halo-scratch/claude-math-vault/snapshot/theorems/THM-D1-streaming-divergence-monoids.md) | `verified` | **W2:P2 (5)** | Yes | PASS (68p/0f) | 1/1/3 |  · **LIVE(3 files)** | Streaming divergence monoids between softcapped-softmax laws: minimal dimensions, exact cota... |
| [**D2**](file:///home/ubuntu/halo-scratch/claude-math-vault/snapshot/theorems/THM-D2-topk-tail-reconstruction.md) | `verified` | — | Yes | PASS (35p/0f) | 0/0/2 | *(theory/verify only)* | Top-K teacher with residual tail: which tail to use, certified value range, gradient bias, (... |
| [**D3**](file:///home/ubuntu/halo-scratch/claude-math-vault/snapshot/theorems/THM-D3-shard-parallel-loss-protocols.md) | `verified` | **W3:P2 (3)** | Yes | PASS (38p/0f) | 3/0/3 | d3_shard_protocols.py | Round- and Scalar-Optimal Shard-Parallel Protocols for Softcapped CE, f-Divergences and Mean... |
| [**D7**](file:///home/ubuntu/halo-scratch/claude-math-vault/snapshot/theorems/THM-D7-fused-head-kernels.md) | `verified` | — | Yes | PASS (53p/0f) | 5/0/5 | d7_fused_head_kernels.py | Fused Active-Row Softcapped Cross-Entropy, One-Pass Log-Prob + Entropy, and a 3-Scalar Shard... |
| [**D8**](file:///home/ubuntu/halo-scratch/claude-math-vault/snapshot/theorems/THM-D8-topk-distill-head.md) | `verified` | — | Yes | PASS (24p/0f) | 0/0/0 | d8_topk_distill_head.py | Numerically stable top-K distillation head inside the fused softcapped head |
| [**D9**](file:///home/ubuntu/halo-scratch/claude-math-vault/snapshot/theorems/THM-D9-clipped-tail-head.md) | `verified` | — | Yes | PASS (19p/0f) | 0/0/0 | d9_clipped_tail_head.py | Clipped student tail inside the fused top-K distillation head (in-pass λ solve with certific... |
| [**E1**](file:///home/ubuntu/halo-scratch/claude-math-vault/snapshot/theorems/THM-E1-unbiased-baselines-shrinkage-tilt.md) | `verified` | — | — | PASS (53p/0f) | 3/0/3 | e1_unbiased_baselines_shrinkage_tilt.py | Unbiased score-function baselines under endogenous stopping lengths: complete characterisati... |
| [**E2**](file:///home/ubuntu/halo-scratch/claude-math-vault/snapshot/theorems/THM-E2-prefix-tree-rb-entropy-field.md) | `verified` | — | — | PASS (63p/0f) | 4/0/4 | e2_prefix_tree_rb_entropy_field.py · **LIVE(1 files)** | Prefix-tree score estimators and entropy-modulated score fields: exact bias laws, Rao–Blackw... |
| [**E3**](file:///home/ubuntu/halo-scratch/claude-math-vault/snapshot/theorems/THM-E3-stale-replay-cov-gate.md) | `verified` | **W3:P6 (3)** | — | PASS (77p/0f) | 3/0/3 | e3_stale_replay_cov_gate.py · **LIVE(1 files)** | Stale replay into all-zero groups and covariance gates: exact expectation, sharp truncation ... |
| [**E5**](file:///home/ubuntu/halo-scratch/claude-math-vault/snapshot/theorems/THM-E5-ews-crossfit-shrinkage.md) | `verified` | — | — | PASS (68p/0f) | 2/0/2 | e5_ews_crossfit_shrinkage.py | Energy-weighted cross-fitted shrinkage baseline (EWS): exact unbiasedness, forward risk iden... |
| [**E9**](file:///home/ubuntu/halo-scratch/claude-math-vault/snapshot/theorems/THM-E9-estimator-toolkit.md) | `verified` | **W1:P6 (4)** | — | PASS (50p/0f) | 0/0/0 | e9_estimator_toolkit.py · **LIVE(5 files)** | Drop-in advantage toolkit for group policy-gradient training: unbiased baselines, prefix-tre... |
| [**E11**](file:///home/ubuntu/halo-scratch/claude-math-vault/snapshot/theorems/THM-E11-tree-td-switch.md) | `verified` | **W3:P6 (3)** | — | PASS (42p/0f) | 4/0/4 | e11_tree_td_switch.py | Node-credibility shrinkage for prefix-tree TD advantages: exact unbiasedness, exact per-hist... |
| [**E13**](file:///home/ubuntu/halo-scratch/claude-math-vault/snapshot/theorems/THM-E13-energy-replay-gate.md) | `verified` | — | — | PASS (41p/0f) | 1/0/1 | e13_energy_replay_gate.py | Energy-aware importance-corrected selection and a bias-budgeted entropy gate: exact unbiased... |
| **E14** | `impl/in_prog` | — | — | *(none)* | 1/0/0 | e14_energy_guard_tree_td.py | Reward-Free Energy-Dispersion Guard for Node-Credibility Tree TD: k(h) = k0 (1 + c CV_e(h)^2... |
| [**F1**](file:///home/ubuntu/halo-scratch/claude-math-vault/snapshot/theorems/THM-F1-contractivity-extrapolation-halting.md) | `verified` | — | — | PASS (127p/0f) | 3/0/3 | f1_contractivity_extrapolation_halting.py | Iterated RMS-normalised blocks: stability and extrapolation laws, minimax multi-depth superv... |
| [**F6**](file:///home/ubuntu/halo-scratch/claude-math-vault/snapshot/theorems/THM-F6-extrapolation-certificate.md) | `draft/in_prog` | — | — | FAIL (26p/1f) | 2/0/0 | f6_exact_kappa.py, f6_extrapolation_certificate.py | Certified extrapolation for RMS-normalised tanh loops: explicit Lipschitz constants, certifi... |
| [**G1**](file:///home/ubuntu/halo-scratch/claude-math-vault/snapshot/theorems/THM-G1-prefix-constrained-remat-dp.md) | `verified` | — | — | PASS (30p/0f) | 10/0/10 | g1_prefix_constrained_remat_dp.py · **LIVE(4 files)** | Exact 3-Choice Rematerialization on Heterogeneous & Periodic Chains: Prefix-Constrained Mult... |
| [**G2**](file:///home/ubuntu/halo-scratch/claude-math-vault/snapshot/theorems/THM-G2-interval-sweep-bfd.md) | `verified` | **W2:P1 (3)** | — | PASS (24p/0f) | 6/0/6 | g2_interval_sweep_bfd.py | Interval-Sweep Structure of Best-Fit-Decreasing under Bounded Integer Weights |
| [**G3**](file:///home/ubuntu/halo-scratch/claude-math-vault/snapshot/theorems/THM-G3-arena-ring-schedule.md) | `verified` | **W1:P1 (4)** | — | PASS (19p/0f) | 4/0/4 | g3_arena_ring_schedule.py | Makespan-Optimal k-Slot Arena Ring Scheduling for Gather → Wire Pipelines |
| [**G4**](file:///home/ubuntu/halo-scratch/claude-math-vault/snapshot/theorems/THM-G4-phase-split-bfd-machine.md) | `verified` | **W2:P1 (1)** | — | PASS (13p/0f) | 2/0/2 | g4_fast_bfd.py, g4_fast_capi.cpp (+2) | Phase-Split IS-BFD State Machine: Heap-Free, Successor-Query-Free, O(1) Amortised per Record... |
| [**G6**](file:///home/ubuntu/halo-scratch/claude-math-vault/snapshot/theorems/THM-G6-precision-remat-planner.md) | `verified` | — | Yes | ERROR (0p/0f) | 3/0/3 | g6_precision_remat_planner.py | Certified Precision-Budgeted Rematerialization Planning at N = 32768 in Minutes (Lagrangian ... |
| [**G8**](file:///home/ubuntu/halo-scratch/claude-math-vault/snapshot/theorems/THM-G8-csr-is-bfd-library.md) | `verified` | — | — | PASS (9p/0f) | 3/0/3 | g8_csr_is_bfd.cpp, g8_csr_is_bfd.py | Zero-Copy CSR Sequence Packing with Bit-Exact Parallel Best-Fit-Decreasing, and a Bit-Exact ... |
| **G9** | `killed` | — | — | ERROR (0p/0f) | 4/0/4 | g9_exact_band_closure.py | Exact Precision-Budgeted Remat at Every Budget: Near-Tight Band Closure of Genuine Lagrangia... |
| **G10** | `impl/in_prog` | — | — | PASS (8p/0f) | 1/0/0 | g10_pipelined_bfd.hpp, g10_pipelined_bfd.py | Pipelined Run-Granular Expansion for CSR IS-BFD: Overlap the Sequential Machine with Paralle... |
| [**H1**](file:///home/ubuntu/halo-scratch/claude-math-vault/snapshot/theorems/THM-H1-shared-prefix-engine.md) | `verified` | — | Yes | PASS (39p/0f) | 0/0/0 | h1_shared_prefix_engine.py, h1_tree_attention.py · **LIVE(1 files)** | Shared-prefix (radix-tree) engine: exact tree forward/backward for conv + 1-semiseparable sc... |
| [**H2**](file:///home/ubuntu/halo-scratch/claude-math-vault/snapshot/theorems/THM-H2-hadamard-e2m1-block-quantization.md) | `verified` | **W1:P3 (5)** | Yes | PASS (4p/0f); PASS (11p/0f) | 5/0/5 | *(theory/verify only)* | Randomized Hadamard Rotation + Block-E2M1 Quantization: Exact Worst Cases, Gaussian Constant... |
| [**H3**](file:///home/ubuntu/halo-scratch/claude-math-vault/snapshot/theorems/THM-H3-stochastic-soft-snell-halting.md) | `verified` | — | — | PASS (41p/0f) | 6/0/6 | h3_stochastic_soft_snell.py | Stochastic Soft-Snell Halting: Unbiased Gate Gradients from Noisy Per-Depth Losses, Bias-Cor... |
| [**H5**](file:///home/ubuntu/halo-scratch/claude-math-vault/snapshot/theorems/THM-H5-best-of-k-fp4.md) | `verified` | — | Yes | PASS (24p/0f) | 6/0/4 | h5_best_of_k_fp4.py | Per-block best-of-K FP4 encoding (rotation × grid × scale rule) with a never-worse guard |
| [**H6**](file:///home/ubuntu/halo-scratch/claude-math-vault/snapshot/theorems/THM-H6-batched-prefix-tree-attention.md) | `verified` | — | Yes | PASS (38p/0f) | 2/1/2 | h6_batched_prefix_tree_attention.py | Batched-Prefix Tree Attention that is Bitwise Equal to the Flattened Model, with Fixed-Order... |
| [**H7**](file:///home/ubuntu/halo-scratch/claude-math-vault/snapshot/theorems/THM-H7-shift-equivariant-lowprec.md) | `verified` | — | — | PASS (55p/0f) | 2/0/2 | h7_shift_equivariant_lowprec.py | Shift-equivariant (1,8,7) advantage pipeline and exact hard decisions for the low-precision ... |
| [**H9**](file:///home/ubuntu/halo-scratch/claude-math-vault/snapshot/theorems/THM-H9-halting-compaction.md) | `verified` | — | Yes | PASS (27p/0f) | 3/0/3 | h9_halting_compaction.py · **LIVE(2 files)** | Host-Sync-Free Row Compaction Between Halting Depths: Bitwise Equality under Row Determinism... |
| [**H10**](file:///home/ubuntu/halo-scratch/claude-math-vault/snapshot/theorems/THM-H10-keyed-sr.md) | `draft/in_prog` | — | Yes | PASS (27p/0f) | 3/0/0 | h10_keyed_sr.py | Counter-Based Keyed Stochastic Rounding to (1,8,7), Exactly Unbiased and Bitwise Invariant u... |
| **H11** | `impl/in_prog` | — | — | *(none)* | 2/1/0 | h11_certified_fast_decisions.py | Certified Fast Exact Decisions for Low-Precision Advantage Pipelines: Bound-Based CI Guard, ... |
| [**I1**](file:///home/ubuntu/halo-scratch/claude-math-vault/snapshot/theorems/THM-I1-wide-asymmetric-softmax.md) | `verified` | — | Yes | PASS (142p/0f) | 1/0/2 | i1_wide_asymmetric_softmax.py | Tiled online softmax for wide (D = 512) and asymmetric (D_QK = 192, D_V = 128) heads with na... |
| [**I2**](file:///home/ubuntu/halo-scratch/claude-math-vault/snapshot/theorems/THM-I2-varlen-compaction.md) | `verified` | — | Yes | PASS (37p/0f) | 0/0/0 | i2_varlen_compaction.py | Zero-padding variable-length compaction and segmented-operator equivalence |
| [**I3**](file:///home/ubuntu/halo-scratch/claude-math-vault/snapshot/theorems/THM-I3-fp8-replay-and-fused-norm.md) | `verified` | — | Yes | PASS (27p/0f) | 4/0/4 | i3_fp8_replay_and_fused_norm.py | Block-128 E4M3 Replay Compression with Unbiased Pass-Through, and a Sync-Free Scaled Sum-of-... |
| **I4** | `killed` | — | — | PASS (10p/0f) | 1/0/1 | i4_dv_split_attention.py | D_V-Split Two-Program Schedule for D=512 Attention: Halve K/V Re-Reads at <=192 KiB |
| **I5** | `killed` | — | — | PASS (13p/0f) | 1/0/1 | i5_fused_varlen_io.py | Fused Varlen Gather/Scatter: Fold Unpad into the First Projection's Loads and Pad into the L... |

### Explicit Live Halo Worktree Adoptions (Read-Only Scan across `/home/ubuntu/projects/halo-*`)

| Theorem ID | Lean Status | Explicit Live Worktree References |
|---|---|---|
| **THM-A3** | **UNFORMALIZED** | `halo-wt-ft-inkling/halo/environments/tasks/kernelforge/triton_lowering.py` |
| **THM-B1** | PROVEN (3 decls) | `halo-wt-ft-inkling/halo/optimizers/spectral_polar.py` |
| **THM-B2** | PROVEN (3 decls) | `halo-wt-ft-inkling/halo/optimizers/spectral_polar.py` |
| **THM-B3** | **UNFORMALIZED** | `halo-wt-ft-inkling/halo/optimizers/muon.py`, `halo-wt-ft-inkling/halo/optimizers/spectral_polar.py`, `halo-wt-ft-inkling/scripts/environments/preparation/build_disjoint_sst_calib.py`, `halo-wt-ft-inkling/scripts/environments/preparation/kernelforge_sdpg_bakeoff.py` *(+5 more)* |
| **THM-D1** | PROVEN (5 decls) | `halo-wt-ft-inkling/halo/trainers/distillation/divergences.py`, `halo-wt-ft-inkling/scripts/environments/preparation/kernelforge_sdpg_bakeoff.py`, `halo-wt-ft-inkling/tests/cpu/environments/test_kernelforge_v7_math_hardening.py` |
| **THM-E2** | **UNFORMALIZED** | `halo-wt-ft-inkling/halo/environments/tasks/kernelforge/r3_sspo_switcher.py` |
| **THM-E3** | PROVEN (3 decls) | `halo-wt-ft-inkling/halo/environments/tasks/kernelforge/r3_sspo_switcher.py` |
| **THM-E9** | PROVEN (4 decls) | `halo-wt-ft-inkling/halo/environments/tasks/kernelforge/environment.py`, `halo-wt-ft-inkling/halo/environments/tasks/kernelforge/v7_reward.py`, `halo-wt-ft-inkling/scripts/environments/preparation/kernelforge_sdpg_bakeoff.py`, `halo-wt-ft-inkling/tests/cpu/environments/test_kernelforge_delta_p0_fixes.py` *(+1 more)* |
| **THM-G1** | **UNFORMALIZED** | `halo-wt-ft-inkling/halo/models/families/inkling2_selective_gc.py`, `halo-wt-ft-inkling/tests/cpu/environments/test_kernelforge_v7_efficiency.py`, `halo-wt-inkling/halo/models/families/inkling2_selective_gc.py`, `halo-wt-inkling/tests/cpu/models/test_inkling2_selective_gc_and_wlag.py` |
| **THM-H1** | **UNFORMALIZED** | `halo-wt-ft-inkling/halo/trainers/distillation/prefix_cache.py` |
| **THM-H9** | **UNFORMALIZED** | `halo-wt-ft-inkling/halo/environments/tasks/kernelforge/zygote_verifier.py`, `halo-wt-ft-inkling/tests/cpu/environments/test_kernelforge_v7_math_hardening.py` |

> **Key Insight:** Beyond explicit `THM-*` docstring citations, git commits across the 7 competition worktrees confirm live production adoption of **`THM-A1/A2/A8/A11/A12`** (`opt-nemotron-ssd`), **`THM-G1` & `THM-A3` & `THM-D7`** (`opt-inkling` 1.786× H200 geomean), **`THM-G2/G4/G8`** (`opt-hf` 12.93× C99 BFD-FIFO), **`THM-G3` & `THM-C1/C2`** (`opt-gpt-oss` 2-slot ring & CSR bias), **`THM-D7`** (`opt-meta` H=6656 SoftcapLinearCE), and **`THM-H10`** (`ft-inkling` M8-Fast merger).

---

## 3. Global Verification Sweep of `snapshot/verify/` (62 Suites)

### Summary Comparison: Live Writable Sandbox vs Stale `HARVEST_MANIFEST.json`

| Metric | Stale `HARVEST_MANIFEST.json` (2026-12-03) | **Live Isolated Sandbox Sweep (2026-12-10)** |
|---|---:|---:|
| Suites PASS | 37 / 62 (`59.7%`) | **55 / 62 (`88.7%`)** (+18 recovered!) |
| Suites FAIL | 21 / 62 | **5 / 62** (`1` hardcoded path + `4` genuine numerical/boundary asserts) |
| Suites ERROR | 4 / 62 | **2 / 62** (`numba` absent in CPU venv; both passed in Docker) |
| Timeouts (>35s / >60s compile) | 0 | **0** (slowest suite: `test_thm_b10` at `17.46s`; total wall time `81.3s + 37.0s`) |
| GPU / CUDA skips | 0 | **0** (100% pure CPU NumPy/SciPy/SymPy/C++17-AVX512 suites) |
| Individual test cases passed | *(not aggregated)* | **2157 passed**, `15` failed, `2` errors, `13` skipped, `1` xfailed |

### Two Vault-Infrastructure Bugs Uncovered by Our Sweep

1. **Read-Only Docker Mount Caused 18 False Failures in `HARVEST_MANIFEST.json`:** [`vault_daemon.py`](file:///home/ubuntu/halo-scratch/claude-math-vault/vault_daemon.py#L228-L236) invoked `docker run -v snapshot:/work:ro`, causing every test that writes benchmark JSONs (`benchmarks/*/thm_*.json`) or compiles C++17 `.so` extensions into `impl/_build/` (`c5`, `g4`, `g8`, `g10`) to fail with `OSError: [Errno 30] Read-only file system`. Running inside our isolated writable sandbox copy immediately restored **100% pass rates** across ALL of Track A (`8/8`), Track D (`6/6`), Track E (`7/7`), Track H (`9/9`), and Track I (`5/5`)!
2. **Prefix-Collision Bug in `HALO_HARVEST_CATALOG.md`:** [`vault_daemon.py`](file:///home/ubuntu/halo-scratch/claude-math-vault/vault_daemon.py#L332) matched tests via `stem_key[:6] in tname.lower()`, so `thm_a1` erroneously displayed `test_thm_a11`'s status, `thm_b1` displayed `test_thm_b10`, `thm_e1` displayed `test_thm_e11`, `thm_g1` displayed `test_thm_g10`, and `thm_h1` displayed `test_thm_h10`!

### Forensic Diagnosis of Every Non-Passing Suite (7 / 62) & Skipped Cases

| Suite | Status | Counts | Exact Root Cause & Category |
|---|---|---|---|
| [`test_thm_g6_precision_remat_planner.py`](file:///home/ubuntu/halo-scratch/claude-math-vault/snapshot/verify/test_thm_g6_precision_remat_planner.py) | **ERROR** | 1 error (0.47s) | **Env dependency (`numba` missing):** `impl/g6_precision_remat_planner.py:19` imports `numba` (`@njit`), absent from both `halo-cpu-venv` and `formal_spine/.venv`. Passed `19/19` in `math-swarm-box`. |
| [`test_thm_g9_exact_band_closure.py`](file:///home/ubuntu/halo-scratch/claude-math-vault/snapshot/verify/test_thm_g9_exact_band_closure.py) | **ERROR** | 1 error (0.47s) | **Env dependency (`numba` missing):** `impl/g9_exact_band_closure.py:17` imports `numba`. Passed `9/9` in `math-swarm-box`. |
| [`test_thm_c7_small_bucket_e2m1_adjoint.py`](file:///home/ubuntu/halo-scratch/claude-math-vault/snapshot/verify/test_thm_c7_small_bucket_e2m1_adjoint.py) | **FAIL** | 10 fail, 17 pass, 4 skip (1.87s) | **Hardcoded container path bug (`ROOT = "/workspace/claude-work"`):** Line 19 hardcodes `/workspace/claude-work`, causing `PermissionError: '/workspace'` when building `libc2fused.so` (`10` fails) and missing `results.json` (`4` skips). **Verified in sandbox:** pointing `ROOT` to the repo root yields **31/31 PASS in 1.70s** on Xeon 8488C AVX-512! |
| [`test_thm_b10_chebyshev_subspace_tracking.py`](file:///home/ubuntu/halo-scratch/claude-math-vault/snapshot/verify/test_thm_b10_chebyshev_subspace_tracking.py) | **FAIL** | 1 fail, 23 pass (17.46s) | **Genuine warm-floor boundary fragility:** `test_warm_floor_guard_k7_and_flat_complement_k5` asserts `i4['certified'] == True` on `rotated_tail()`, but `est_hist = [1.115e-6, 9.631e-7, 9.581e-7, 1.080e-6]` ticks just above `TOL = 1e-6` on iteration 3 (`certified=False`). Also failed in `HARVEST_MANIFEST.json`. |
| [`test_thm_b12_adaptive_slice_tracking.py`](file:///home/ubuntu/halo-scratch/claude-math-vault/snapshot/verify/test_thm_b12_adaptive_slice_tracking.py) | **FAIL** | 1 fail, 9 pass (7.65s) | **Genuine warm-floor boundary fragility:** Same `test_warm_floor_guard_k7_and_flat_complement_k5` (`i4['certified'] == False` on `rotated_tail()`). Also failed in `HARVEST_MANIFEST.json`. |
| [`test_thm_b14_residual_chebyshev_tracking.py`](file:///home/ubuntu/halo-scratch/claude-math-vault/snapshot/verify/test_thm_b14_residual_chebyshev_tracking.py) | **FAIL** | 2 fail, 12 pass (8.39s) | **Genuine boundary + tight-ratio asserts:** (1) `test_wave5_hunters_probe_flat_and_warm_floor` hits the same `certified=False` warm-floor edge; (2) `test_wave5_highkappa_no_premature_stall` achieves `sin_theta = 3.06e-7 < 1e-6` at `kappa_top = 1e5` (passes accuracy target!), but exceeds `1.2 * max(e10, 2e-7) = 2.40e-7` (BLAS reduction-order sensitivity vs `math-swarm-box`). |
| [`test_thm_f6_extrapolation_certificate.py`](file:///home/ubuntu/halo-scratch/claude-math-vault/snapshot/verify/test_thm_f6_extrapolation_certificate.py) | **FAIL** | 1 fail, 26 pass (1.82s) | **Genuine fp64 cancellation assert bug:** `test_geodesic_accuracy` at `d=64, th=1e-12` computes `s = 8.2415e-12` vs `th*sqrt(64) = 8.0e-12` (~3% fp64 cancellation in `u + 1e-12*w`), exceeding `1e-9` rel + `1e-14` abs tolerance. Also failed in `HARVEST_MANIFEST.json`. |

**Notes on Skips/Xfails in Passing Suites & Environment Bridging:**
- 8 suites (`c7, e1, e2, e9, f1, h5, h7, h9`) require `hypothesis` (present in `formal_spine/.venv` Python 3.12, absent from `halo-cpu-venv`); bridging `formal_spine/.venv/lib/python3.12/site-packages` on `PYTHONPATH` ran all 8 cleanly (`7/8 PASS`, `c7` hit hardcoded `/workspace`).
- `test_thm_f1` skipped `8/135` SDP checks solely because `cvxpy` is not installed in `halo-cpu-venv` (`127/127` closed-form/NumPy/SymPy checks passed; `135/135` passed in `HARVEST_MANIFEST.json`).
- `test_thm_g4` skipped `1/14` (`test_greedy_instances`) because the 534 MiB `snapshot/scratch/` tree was omitted from our lightweight sandbox copy (`13/13` core checks passed).
- `test_thm_h7` had `1` intentional `xfailed` test documenting the double-rounding kill boundary.

---

## 4. Taxonomy of Kills — Adversarial Self-Correction Analysis

The vault's adversarial red-team layer comprises **125 structured `KILL-*.md` manuscripts**, **39 executable Python hunter/break scripts** (`b_track_hunter`: 4, `wave2_hunter`: 7, `wave3_hunter`: 6, `wave4_hunter`: 12, `wave5_hunter`: 6, top-level drivers: 4), and **191 individual registered kills** in `REGISTRY.json`.

### 4.1 Scope Classification: External Published Literature / ML Folklore vs Internal Conjectures vs Implementation Bugs

| Kill Scope Category | `.md` Docs (`N=125`) | Share | `.py` Scripts (`N=39`) | Role in Research Pipeline |
|---|---:|---:|---:|---|
| **External Published Papers / Standard ML & HPC Folklore** | **48** | 38.4% | 0 | Publishable negative theorems & counterexamples refuting papers/libraries (Zeng et al., GRPO, AR3PO, TEMPO/HAPO, QuIP/QuaRot, NVFP4, Polar Express, Khattak-Mikaitis RN gap, Hydragen, PonderNet, TRL BFD/FFD) |
| **Internal Draft Conjectures & Speedup Shortcuts** | **43** | 34.4% | 0 | Saved GPU/engineering time by killing seductive but false shortcuts before implementation (e.g., `A10`, `G9`, `I4`, `I5`, tight-hypothesis necessity proofs `G1-K1..K3`, `H5` target limits) |
| **Implementation, Rounding Edge-Case & False-Certificate Breaks** | **34** | 27.2% | 39 | Hardened drop-in `impl/` modules via adversarial hunter scripts (`wave2..5_hunter/break_*.py`): strided layouts, empty shards, ragged tiles, int32/int64 overflow, warm-start false certificates, double rounding |

### 4.2 High-Impact Refutations of External Published Papers & Standard ML Folklore (Selected Highlights from All 48 Docs)

| Family | Kill Document(s) | Published Paper / ML Folklore Refuted | Exact Mathematical Obstruction / Counterexample |
|---|---|---|---|
| **E** | `KILL-E1-length-normalisation`, `KILL-E1-length-regression-own-length` | GRPO / RLVR per-sample & group-mean length normalization; own-length regression LOO | Endogenous stopping $L$ correlated with $R$ induces prompt-difficulty tilt $w(p) \neq \text{const}$; own-length regression bias $= -\mathbb{E}[\hat\beta]\nabla\mathbb{E}[L]$. |
| **E** | `KILL-E1-js-strict-dominance`, `KILL-E5-context-level-crossfit-outlier`, `KILL-E5-crossfit-plugin-dominance` | Zeng et al. / James–Stein empirical-Bayes cross-context RL baselines | Zeng plug-in minimizes wrong loss & loses to LOO even without endogeneity; EVERY context-level cross-fitted rule loses to LOO **linearly in one outlier's score energy**. |
| **E** | `KILL-E2-entropy-field-conservative`, `KILL-E2-surprisal-g2-ascent` | Entropy-modulated & surprisal-modulated advantage shaping ($A + \alpha\operatorname{sign}(A)H$) | **Non-exact 1-form** with nonzero curl for $K \ge 3$ (potential exists iff $K=2$); creates spurious zeros and opposes $\nabla J$ under shared parameters. |
| **E** | `KILL-E2-inclusive-subtree-td`, `KILL-E2-leaf-uniform-adaptive-fork` | TEMPO / HAPO / TreePO inclusive subtree-mean prefix-tree TD; leaf-uniform adaptive forking | Exact bias weight $w_G(\pi) = 1 - (1-(1-\pi)^G)/(G\pi)$ reverses gradient direction; equal leaf weights bias both $J$ and $\nabla J$. |
| **E** | `KILL-E3-replay-unbiased-up-to-staleness`, `KILL-E3-cov-gate-sign-and-variance`, `KILL-E3-priority-gamma-one` | AR3PO / arXiv 2610.11128 stale replay; covariance-gate token detachment; $|A|^\gamma$ replay priority | Stale injection shifts mean by $P_0^G\Gamma$; detaching 1 of 4 tokens reverses update to **$-17.32\|\nabla J\|^2$**; graded rewards reverse to **$-5.66\|\nabla J\|^2$**; variance-optimal weight is $|A|\|S\|w$. |
| **H** | `KILL-H2-1..5` (5 docs) | QuIP / QuaRot / SpinQuant Hadamard FP4 (`RHT never increases MSE`); NVFP4 absmax scale & RN rounding | Oblivious adversary $x = e_0 + e_1/11$ hits exact relative MSE $1/61$ (**288× worse** than unrotated) for EVERY sign vector; $\operatorname{MSE}(s)$ is non-unimodal and neither $\ge$ nor $\le \text{amax}/6$. |
| **B** | `KILL-B9-rn-certificates-on-tensor-cores`, `KILL-B1`, `KILL-B2`, `KILL-B3`, `KILL-B5` | Muon / Polar Express RN-accumulator certificates; 2-GEMM Gram polar; naive OPLoRA post-projection | Real NVIDIA Tensor Cores use truncating block-FMA (Khattak–Mikaitis 2025): RN certificates undershoot by $2.3\times 10^{-4}$ and B2 Gram loses rank (error $9.7\times 10^9$); naive post-projection breaks unit spectrum; ambient odd polynomials repel zeros at rate $p'(0) > 1$. |
| **C** | `KILL-C2-fused-e2m1-conjectures` (12 kills) | NVFP4 + LoRA weight-merging absorption (`|delta| < 2^-9|w|` absorbed) & naive dequant equivalence | 85/128 BF16 block scales are inexact under E2M1 dequantization (max $1/261$ at $k=174$); arbitrary-small $\delta = -2^{-24}$ at midpoint ties flips full ULP $> 2^{-8}|w|$. |
| **D** | `KILL-D1-onepass-jsd-and-canonical-basis`, `KILL-D7-4-entropy-cancellation` | One-pass streaming skew-JSD; standard $H = \operatorname{LSE} - \sum p_i z_i$ entropy formula | Exact one-pass JSD requires $\Omega(n)$ state (rational linear independence); standard $H$ suffers **$6.5\times 10^5 u$** catastrophic cancellation near one-hot (fixed to $\le 26 u$ by centred monoid). |
| **F** | `KILL-F1-terminal-only-fixed-point`, `KILL-F1-prenorm-disk` | Looped-transformer depth extrapolation from terminal loss; pre-norm sharing post-norm disk | Zero terminal loss at $P_{\text{train}}=3$ gives **unbounded** worst-case error at $P_{\text{eval}}=4,6,8$; pre-norm converges only algebraically (Gamma-ratio law), not on the post-norm geometric disk. |
| **G** | `KILL-G1-K4..K7`, `KILL-G1-P1`, `KILL-G2-K2/K4`, `KILL-G3-K1/K3`, `KILL-G8-5` | Greedy/LP checkpointing; RN quadrature error budgets; TRL `BFD == FFD` & monotonicity; `k=2` double-buffering & FIFO WLOG | RN remat errors add **linearly** (coherent blowup by $\sqrt{Nn}$ vs SR quadrature); BFD $\neq$ FFD and non-monotone in weight; $k=3$ strictly beats $k=2$ from $T=3$ (`[2,1,2]`), and non-FIFO beats FIFO (`74 < 78`). |
| **H/I** | `KILL-H3-1/2/4`, `KILL-H6-1`, `KILL-H10-1`, `KILL-I3-1..3` | PonderNet plug-in Gibbs bias $\le \text{Var}/(2\beta)$; Hydragen split straddling tile; unconditional BF16 SR unbiasedness; RN E4M3 STE | Exact Gibbs bias is $-\beta\mathbb{E}\log\sum q^* e^{-\tilde\varepsilon/\beta}$; Hydragen split breaks bitwise equality; BF16 SR is biased in top-of-range overflow binade; RN E4M3 causes 0.33–3.4% non-averaging drift. |

### 4.3 Recurring Mathematical Bug Patterns Across All Kills (Multi-Label Taxonomy)

| Rank | Recurring Mathematical Bug Pattern | `.md` Kills (`N=125`) | `.py` Hunter Scripts (`N=39`) | Canonical Vault Witnesses |
|---:|---|---:|---:|---|
| 1 | **Low-Precision Rounding, BF16/FP4 Tie-Point Fragility & Double-Rounding** | **55** | **24** | `KILL-C2` (Voronoi midpoint tie-flip at $387/256$), `KILL-H7-midpoint-double-rounding`, `KILL-H10-1` (BF16 SR top-of-range overflow), `KILL-G8-3` (fp64→BF16 double rounding), `KILL-H11-exact-fallback-int64-overflow` |
| 2 | **Catastrophic Cancellation, Saturation & Empty/Ragged Boundary Degeneracies** | **41** | **10** | `KILL-D7-4` ($H = \text{LSE} - \sum p_i z_i$ $6.5\times 10^5 u$), `KILL-A8-D2-wave2` ($\varepsilon$ by subtraction, $3.8\times$ rel err), `KILL-D7-3` (post-cap $\operatorname{sech}^2$), `KILL-D3-1` / `KILL-D7-5` (empty shard `-inf` NaN), `KILL-F6-kappa-bound-negative` |
| 3 | **False Dominance, Non-Monotonicity, Non-Unimodality & Outlier Breakdown** | **38** | **1** | `KILL-G2-K4` (non-monotone BFD bin count), `KILL-H2-5` (non-unimodal FP4 MSE), `KILL-H5-3` (non-monotone proxy selection), `KILL-E5-context-level-crossfit-outlier` (linear outlier loss), `KILL-E11-node-credibility-no-regression`, `KILL-G6-1` (Lagrangian duality gap) |
| 4 | **Action-Dependent Selection Bias, Future Leakage & Length-Reward Endogeneity** | **30** | **6** | `KILL-E1-length-normalisation`, `KILL-E1-length-regression-own-length`, `KILL-E2-inclusive-subtree-td`, `KILL-E11-structural-k` (radix future leakage bias $-1/54$), `KILL-H3-1/4` (noise-dependent halting) |
| 5 | **Truncating Block-FMA Accumulators & Non-Associative Reduction-Order Drift** | **27** | **11** | `KILL-B9-rn-certificates-on-tensor-cores` (Khattak–Mikaitis A100/H100 truncation), `KILL-H6-1/2` (straddling tile & 12 dK/dV bit patterns), `KILL-H9-1/3` (compaction order drift), `KILL-H10-3` (resharding SR mismatch) |
| 6 | **False Certificates, Probe Blind Spots & Rank-Collapse Scope Overclaims** | **21** | **15** | `wave4_hunter/break_B10_K1c.py` & `break_B12_K2.py` (warm-start false certificates!), `wave5_hunter/break_B4_probe_flat.py`, `wave5_hunter/break_B16_randomized_seed.py`, `KILL-F6-fixed-lanczos-probe`, `wave3_hunter/break_B9_K2.py` |
| 7 | **Cost-Model / Roofline Refutations & Memory-Layout / Stride Assumptions** | **21** | **3** | `KILL-A10-selective-two-slice`, `KILL-I4-dv-split`, `KILL-I5-fused-gather-traffic`, `KILL-G9-band-closure-does-not-scale`, `KILL-H9-2`, `wave5_hunter/break_C7_C5_strided_weights.py`, `KILL-G10-3-relaxed-run-count-publish` |
| 8 | **Non-Exact 1-Forms, Gradient Reversal & Expansive / Repulsive Dynamics** | **15** | **2** | `KILL-E2-entropy-field-conservative` (curl $\neq 0$), `KILL-E3-cov-gate-sign-and-variance` ($-17.32\|\nabla J\|^2$), `KILL-B3` (ambient zero repulsion $p'(0)>1$), `KILL-F1-terminal-only-fixed-point`, `KILL-B1` (Horner stall) |

### 4.4 Evolution of the Adversarial Hunter Wave Scripts (`39` `.py` Scripts)

- **Wave 1 (`b_track_hunter/`, 4 scripts + 4 top-level `kill_*_counterexamples.py`):** Attacked core `A1, B1, B3, D1` algebraic/rounding shortcuts.
- **Wave 2 (`wave2_hunter/`, 8 scripts):** Systematically attacked `C2` (`break_J1..J8`: SAA error on non-divisible `d`, absorbed closed-form tie cells `J8`) and `B2` Gram horizon.
- **Wave 3 (`wave3_hunter/`, 6 scripts):** Built an independent bit-accurate NVIDIA Tensor-Core truncating FMA simulator (`tcsim.py`) to break RN-derived `B5`/`B2` certificates (`break_B9_K1/K2`, `worst_promoted.py`), `C6` gate-half lean16 (`break_C6_K3`), and `B10` flat-top spectra (`break_B10_K4`).
- **Wave 4 (`wave4_hunter/`, 12 scripts):** Surgical multi-iteration red-team loop on `B10` (`K1, K1b–K1e`), `B11` FP8 (`K4, K4b, K4c`), `B12` (`K2, K2b`), and `C8` (`K3, K3b`) — uncovered the inherited warm-start false-certificate bug across `B4/B10/B12`, FP8 `eps_model` omission, and `up16` row-offset counterexamples!
- **Wave 5 (`wave5_hunter/`, 6 scripts):** Attacked the Wave-4 fixes themselves (`break_B4_probe_flat.py`, `break_B10_warm_floor.py`, `break_B14_highkappa_stall.py`, `break_B16_randomized_seed.py`, `break_C7_C5_strided_weights.py`, `break_C8_K3c.py`) — proving no forward-only gate can close `C8-K4` and exposing `B16`'s seed-dependent randomized certificate loophole!

---

## 5. Wave 4 Formalization Frontier & Paper Roadmap (Top 10 Unformalized Vault Theorems)

Out of **57** vault manuscripts, **14** theorem IDs (`49` declarations) are formally verified in [`halo_lean_unified/certificates.json`](file:///home/ubuntu/halo-scratch/formal_spine/halo_lean_unified/certificates.json) across Papers **P1–P6**. Below is the ranked **Top 10** out of the **43** unformalized manuscripts, scored out of **20** across **(a) Mathematical Beauty / Novelty**, **(b) Refutation of Published ML Folklore / Papers**, **(c) Feasibility in Lean 4.36 + Mathlib**, and **(d) Live Systems Impact in Halo**.

| Rank | Theorem | Family | Paper Target | Beauty | Folklore | Lean 4.36 | Halo Impact | **Total** | Live Halo Consumer / Payoff |
|---:|---|---|---|---:|---:|---:|---:|---:|---|
| **#1** | **THM-E2** | E | **P6** | 5.0 | 5.0 | 5.0 | 4.5 | **19.5/20** | halo-wt-ft-inkling/halo/environments/tasks/kernelforge/r3_sspo_switcher.py |
| **#2** | **THM-F1** | F | **P7 (new)** | 5.0 | 5.0 | 4.5 | 4.5 | **19.0/20** | Inkling-2-Mini 3x looped 48-layer flagship (INKLING2_LOOP) |
| **#3** | **THM-B3** | B | **P4** | 5.0 | 4.5 | 4.5 | 5.0 | **19.0/20** | 9 explicit live files in halo-wt-ft-inkling (muon.py, spectral_polar.py, build_disjoint_sst_calib.py, kernelforge_sdpg_bakeoff.py, 5 test suites) |
| **#4** | **THM-D2** | D | **P2** | 5.0 | 4.5 | 5.0 | 4.0 | **18.5/20** | halo_contracts (primitives_29.py) |
| **#5** | **THM-E1** | E | **P6** | 5.0 | 5.0 | 4.5 | 4.0 | **18.5/20** | halo/trainers/grpo/advantages.py |
| **#6** | **THM-G1** | G | **P1** | 4.5 | 4.5 | 4.5 | 5.0 | **18.5/20** | LIVE CHAMPION: halo-wt-inkling & halo-wt-ft-inkling inkling2_selective_gc.py (1.786x H200 geomean) |
| **#7** | **THM-H3** | H | **P7 (new)** | 4.5 | 4.5 | 5.0 | 4.0 | **18.0/20** | Inkling-2-Mini adaptive halting |
| **#8** | **THM-D7** | D | **P2** | 4.0 | 4.5 | 4.5 | 5.0 | **18.0/20** | LIVE KERNEL: softcap_linear_ce.py in halo-wt-inkling, halo-wt-meta (H=6656 L40S), halo-wt-ft-inkling, halo_contracts |
| **#9** | **THM-H10** | H | **P3** | 4.0 | 4.0 | 5.0 | 4.5 | **17.5/20** | halo_contracts Tier-1 morphism (primitives_29.py) |
| **#10** | **THM-A2** | A | **P5** | 4.5 | 3.5 | 4.5 | 5.0 | **17.5/20** | LIVE KERNEL: opt-nemotron-ssd segment-aware Triton Mamba-2 SSD kernels |

### #1. `THM-E2` — Prefix-Tree Rao-Blackwellization & Non-Conservative Entropy-Modulated Score Fields (**19.5/20**, Paper `P6`)
- **Scores:** Beauty/Novelty `5.0/5` · Folklore Refutation `5.0/5` · Lean 4.36 Feasibility `5.0/5` · Live Halo Impact `4.5/5`.
- **Refutes:** TEMPO/HAPO/TreePO inclusive subtree-mean TD; Leaf-uniform adaptive forking; Published entropy/surprisal-modulated advantage shaping (non-exact 1-form curl).
- **Recommended Lean 4.36 Declarations (Wave 4):** Inclusive subtree weight w_G(pi) & sign reversal; Exact curl != 0 for K>=3 (K=2 potential iff); Sharp tabular Lyapunov alpha_crit(G,K); No-UMVUE + HT admissibility / RB(naive) inadmissibility.
- **Live Halo Consumers:** `halo-wt-ft-inkling/halo/environments/tasks/kernelforge/r3_sspo_switcher.py`, `halo/trainers/grpo/advantages.py`.

### #2. `THM-F1` — Iterated RMS-Normalized Loops: Stability Disks, Extrapolation Impossibility & Minimax Multi-Depth Supervision (**19.0/20**, Paper `P7 (new)`)
- **Scores:** Beauty/Novelty `5.0/5` · Folklore Refutation `5.0/5` · Lean 4.36 Feasibility `4.5/5` · Live Halo Impact `4.5/5`.
- **Refutes:** Looped-transformer terminal-only depth extrapolation folklore; Pre-norm/post-norm shared stability disk myth; Finite-depth rho(M)^k convergence law.
- **Recommended Lean 4.36 Declarations (Wave 4):** Exact RMS Jacobian DPi(y) & post-norm stability disk |1+mu|<1+c; Pre-norm Gamma-ratio algebraic convergence; Terminal-only P_eval > P_train unboundedness; Exact 3-depth minimax bound sqrt(1+4*Lambda^2) strictly beating 2 depths; KL soft-Snell Gibbs optimality & exact adjoint dW_1/d_ell_l = q*_l.
- **Live Halo Consumers:** `Inkling-2-Mini 3x looped 48-layer flagship (INKLING2_LOOP)`, `ft-inkling`, `opt-inkling`.

### #3. `THM-B3` — Polar Factor under Double-Sided Principal Subspace Nulling: Exact Spectral Geometry & Ambient Zero-Repulsion (**19.0/20**, Paper `P4`)
- **Scores:** Beauty/Novelty `5.0/5` · Folklore Refutation `4.5/5` · Lean 4.36 Feasibility `4.5/5` · Live Halo Impact `5.0/5`.
- **Refutes:** Naive post-projection OPLoRA/SST spectral preservation myth; Ambient odd-polynomial polar nulling (repels structural zeros at rate p'(0)>1).
- **Recommended Lean 4.36 Declarations (Wave 4):** Polar(P_U G P_V) = U_perp Polar(U_perp^T G V_perp) V_perp^T; Constrained Procrustes uniqueness & quadratic growth sigma_min(H)/2; Exact spectrum {0^k, 1^(m-k-p'), sqrt(1-s_j^2)} of naive post-projection; Odd-polynomial commutation & ambient zero repulsion p'(0) > 1.
- **Live Halo Consumers:** `9 explicit live files in halo-wt-ft-inkling (muon.py, spectral_polar.py, build_disjoint_sst_calib.py, kernelforge_sdpg_bakeoff.py, 5 test suites)`.

### #4. `THM-D2` — Top-K Teacher + Residual Tail Distillation: Universal Data-Processing Lower Bound & Simultaneous Clipped KKT Minimizer (**18.5/20**, Paper `P2`)
- **Scores:** Beauty/Novelty `5.0/5` · Folklore Refutation `4.5/5` · Lean 4.36 Feasibility `5.0/5` · Live Halo Impact `4.0/5`.
- **Refutes:** Ad-hoc Top-K tail renormalization / uniform-only tail bias; Unbounded reverse KL without teacher softcap; Tail mass eps by fp32 subtraction (3.8x rel error at eps=1e-7).
- **Recommended Lean 4.36 Declarations (Wave 4):** Student-shaped tail = (K+1)-bucket universal f-divergence lower bound; Simultaneous KKT minimizer clip(lam*p_tail, l, c) for ALL strictly convex f; Minimax optimality of uniform tail under permutation-invariant convex loss; Anti-sorted max vertex via perspective submodularity & L1 bias <= 2(eps - n*l).
- **Live Halo Consumers:** `halo_contracts (primitives_29.py)`, `KernelForge-SDPG / real_sdpo top-K distillation (ft-inkling)`, `feeds THM-D8/D9`.

### #5. `THM-E1` — Unbiased Score-Function Baselines under Endogenous Stopping Lengths (+ E5 Outlier Shrinkage Impossibility) (**18.5/20**, Paper `P6`)
- **Scores:** Beauty/Novelty `5.0/5` · Folklore Refutation `5.0/5` · Lean 4.36 Feasibility `4.5/5` · Live Halo Impact `4.0/5`.
- **Refutes:** GRPO per-sample/group length normalization (prompt-difficulty tilt); Own-length regression LOO unbiasedness; Zeng et al. James-Stein / Empirical-Bayes RL baseline dominance (linear outlier explosion in E5).
- **Recommended Lean 4.36 Declarations (Wave 4):** Complete iff characterization of unbiased baselines under variable stopping lengths; Exact variance identity TrCov = V*/G + E|Delta|^2 & own-length bias -E[betahat] grad E[L]; Normalization tilt closed forms; E5 impossibility: unbounded linear loss vs LOO for every context-level cross-fitted rule.
- **Live Halo Consumers:** `halo/trainers/grpo/advantages.py`, `impl/e9_estimator_toolkit.py`, `ft-inkling & opt-gpt-oss online-grpo`.

### #6. `THM-G1` — Exact 3-Choice Prefix-Constrained Rematerialization DP: Timeline Lemma, Threshold Structure & SR-vs-RN Precision Budgets (**18.5/20**, Paper `P1`)
- **Scores:** Beauty/Novelty `4.5/5` · Folklore Refutation `4.5/5` · Lean 4.36 Feasibility `4.5/5` · Live Halo Impact `5.0/5`.
- **Refutes:** Greedy-by-density / largest-recompute-first / nested-sets / LP-rounding checkpointing myths; Additive squared precision budget under round-to-nearest storage (fails by sqrt(Nn)).
- **Recommended Lean 4.36 Declarations (Wave 4):** Timeline lemma under a_i >= m_i & phase-free U_i (+ counterexample without); Monotone threshold theorem (R..Q..X per class) + necessity of H1/H2/H3; Periodic loop closed form n* = min(N, floor((M-a_X)/s)+1); Exact SR variance budget E|F|^2 = sum eps_i^2 vs RN linear coherent bound.
- **Live Halo Consumers:** `LIVE CHAMPION: halo-wt-inkling & halo-wt-ft-inkling inkling2_selective_gc.py (1.786x H200 geomean)`.

### #7. `THM-H3` — Stochastic Soft-Snell Halting: Affine Unbiased Gate Gradients & Exact Plug-In Gibbs-Target Bias Law (**18.0/20**, Paper `P7 (new)`)
- **Scores:** Beauty/Novelty `4.5/5` · Folklore Refutation `4.5/5` · Lean 4.36 Feasibility `5.0/5` · Live Halo Impact `4.0/5`.
- **Refutes:** PonderNet / stochastic halting plug-in bias <= Var/(2*beta) myth; Same-sample noisy gate gradient unbiasedness; LOO-halt score-function baseline unbiasedness.
- **Recommended Lean 4.36 Declarations (Wave 4):** Affine fixed-policy gate gradient G(ell) = J*ell + G(0) with J*1 = 0; Exact plug-in Gibbs bias E[W(ell_hat)] - W = -beta E[log sum q* exp(-eps_tilde/beta)] <= 0; CRN variance scaling (1-rho); Recentred (1,8,7) tape gate-logit bound <= u*E[remaining depth] independent of beta.
- **Live Halo Consumers:** `Inkling-2-Mini adaptive halting`, `paired with THM-H9 (zygote_verifier.py) & THM-H10`.

### #8. `THM-D7` — Centred One-Pass Log-Prob + Shannon Entropy Monoid & Gronwall Softcap Perturbation Bounds (**18.0/20**, Paper `P2`)
- **Scores:** Beauty/Novelty `4.0/5` · Folklore Refutation `4.5/5` · Lean 4.36 Feasibility `4.5/5` · Live Halo Impact `5.0/5`.
- **Refutes:** Standard H = LSE - sum p_i z_i (6.5e5*u near-one-hot cancellation); Naive target=-1 zero-weight loss masking; Post-cap tanh saturation sech^2 formula; Unguarded empty-shard 3-scalar collectives.
- **Recommended Lean 4.36 Declarations (Wave 4):** Centred 4-scalar monoid (m, s'=s-1, t, z_y) associativity & exact H = log(1+s') - t/(1+s'); Gronwall multiplicative entropy stability H(z_hat)/H(z) in [exp(-2*Delta), exp(2*Delta)]; Exact rank-1 mean collapse for pre-softcap logits; Guarded empty-shard 3-scalar TP merge exactness.
- **Live Halo Consumers:** `LIVE KERNEL: softcap_linear_ce.py in halo-wt-inkling, halo-wt-meta (H=6656 L40S), halo-wt-ft-inkling, halo_contracts`.

### #9. `THM-H10` — Counter-Based Keyed Stochastic Rounding Exact k-Bit Unbiasedness, Overflow Obstruction & Bitwise Compaction Invariance (+ I3 Scaled-SSQ Monoid) (**17.5/20**, Paper `P3`)
- **Scores:** Beauty/Novelty `4.0/5` · Folklore Refutation `4.0/5` · Lean 4.36 Feasibility `5.0/5` · Live Halo Impact `4.5/5`.
- **Refutes:** Unconditional unbiasedness of 16-bit BF16 SR (fails in top-of-range overflow binade); Position-keyed SR invariance under compaction/resharding; RN FP8 E4M3 STE unbiasedness (I3).
- **Recommended Lean 4.36 Declarations (Wave 4):** Exact k-bit uniform SR unbiasedness E[SR_k(x)] = x below overflow threshold; Explicit top-of-range overflow bias witness (KILL-H10-1); Bitwise compaction/resharding invariance under immutable row-ID keying; Companion I3: exact associative scaled-SSQ monoid (k,q) -> 4^k q with q in [1/4, N].
- **Live Halo Consumers:** `halo_contracts Tier-1 morphism (primitives_29.py)`, `halo-wt-ft-inkling M8-Fast merger & halo/optimizers/stochastic_rounding.py`.

### #10. `THM-A2` — Reset-Aware Zero-5D Chunked 1-Semiseparable Adjoint, Conservation Law & Reversible-Inversion Impossibility (**17.5/20**, Paper `P5`)
- **Scores:** Beauty/Novelty `4.5/5` · Folklore Refutation `3.5/5` · Lean 4.36 Feasibility `4.5/5` · Live Halo Impact `5.0/5`.
- **Refutes:** Reversible backward state recomputation for decaying SSMs (exponential error blow-up); Chunk-aligned-only segment reset assumptions in Mamba-2 SSD.
- **Recommended Lean 4.36 Declarations (Wave 4):** Exact four-term rectangle decomposition of decay cotangent a_bar; Reset-aware log-domain mask L without log 0 & arbitrary chunk-straddling transfer monoid; Exact conservation law a_bar_t - a_bar_{t+1} = <y_t, y_bar_t> - <x_t, x_bar_t>; Exact checkpointing retention bound & reversible-inversion impossibility.
- **Live Halo Consumers:** `LIVE KERNEL: opt-nemotron-ssd segment-aware Triton Mamba-2 SSD kernels`, `halo_contracts (primitives_29.py)`.

### High-Value Wave 4 Runners-Up (#11–#15)

| Rank | Theorem | Paper | Total | Core Formalization Target |
|---:|---|---|---:|---|
| #11 | **THM-B5** | P4 | **17.5/20** | Deterministic Theorem L (Collatz–Wielandt inflated Schatten-$2p$ ladder never undershoots $\sigma_1$; closes B1 divergence window) + exact overshoot $\le m^{1/2^{J+2}}$. |
| #12 | **THM-I3** | P3 | **17.0/20** | Opens Family `I` (`0/3` formalized!): E4M3 unbiased SR backward pass-through + associative overflow-free scaled-SSQ monoid $(k,q) \mapsto 4^k q$. |
| #13 | **THM-H7** | P6/P3 | **17.0/20** | Shift-equivariant `(1,8,7)` advantage pipeline + exact proof of BF16 double-rounding midpoint flips (`KILL-H7-midpoint-double-rounding`). |
| #14 | **THM-C8 / C6** | P3/P5 | **16.5/20** | Exact SiLU/softcap Lipschitz constants ($L_2 = \beta/2$) + impossibility proof that no forward-only gate closes column-structured upstream gradient error (`C8-K4`). |
| #15 | **THM-A3 / H1** | P5 | **16.5/20** | Gated short-conv minimal boundary state $\sum_c \min(r, k_c^*)$ & bitwise radix-tree attention/scan equivalence (both live in `halo-wt-ft-inkling` & `halo-wt-inkling`!). |

### Proposed Unified Paper Roadmap (P1–P7 After Wave 4)

| Paper | Working Title | Existing Lean (Waves 1–3) | Wave 4 Additions (Top 10 + Runners-Up) |
|---|---|---|---|
| **P1** | Combinatorial Sequence Packing, Rematerialization & Pipeline Scheduling | `G2, G3, G4` (8 decls) | **`+ G1`** (PC-MCK threshold theorem & SR-vs-RN budget) |
| **P2** | Streaming Exponential-Family Divergence Monoids, Top-K Distillation & Sharded Heads | `D1, D3` (8 decls) | **`+ D2, D7`** (universal Top-K tail KKT & centred entropy Grönwall bound) |
| **P3** | Low-Precision Tensor-Core Accumulation, Block-FP4 Quantization & Keyed SR | `B9, C2, H2` (13 decls) | **`+ H10, I3`** (exact k-bit SR overflow & scaled-SSQ monoid; optional `C8`, `H5`) |
| **P4** | Noise-Penalized Minimax Polar Orthogonalization & Principal-Subspace Nulling | `B1, B2` (6 decls) | **`+ B3`** (+ runner-up **`B5`** spectral brackets; completes Muon/OPLoRA stack!) |
| **P5** | Sub-3-GEMM & Zero-5D Semiseparable State-Space Scans | `A1` (4 decls) | **`+ A2`** (+ runner-up **`A3`**; completes Mamba-2 SSD + ShortConv stack!) |
| **P6** | Exact Leave-One-Out Policy Gradients, Shrinkage Impossibility & Non-Exact 1-Forms in RL | `E3, E9, E11` (10 decls) | **`+ E2, E1 (+ E5)`** (complete RL foundation: prefix-tree RB, entropy curl, outlier impossibility!) |
| **P7 (New)** | Extrapolation Stability, Minimax Multi-Depth Supervision & Stochastic Soft-Snell Halting in Looped Networks | *(none — opens Family F!)* | **`+ F1, H3`** (post/pre-norm stability laws, $\sqrt{1+4\Lambda^2}$ 3-depth optimum, exact Gibbs-target bias!) |

---

## 6. Open Conjectures Still Unsolved (`PROBLEMS.md` & `FRONTIER_QUEUE.md`)

Across the `111` registered problems, **52 remain unsolved**: `8` `in_progress`, `31` `open`, and `13` `deferred` (plus `4` formally `killed`: `A10`, `G9`, `I4`, `I5`).

### 6.1 Unfinished Seeded Problems from `PROBLEMS.md` (4 Original Challenges Never Closed)

| ID | Status | Track | Unsolved Mathematical Challenge |
|---|---|---|---|
| **C3** | `open` (p=2) | C (MoE) | Asymmetric Gate-vs-Linear Fréchet leverage of $D(\phi(Gx) \odot Ux)$ on power-law covariance $\Sigma_x$ + $O(K^2 d)$ unbiased pairwise expert orthogonality estimators. |
| **E4** | `in_progress` (p=2) | E (RL) | Pontryagin-optimal dynamic bandit allocation under variance-peaked signal $I(p_q) = p_q^\alpha(1-p_q)^\beta$ and logistic drift $\dot p_q = \eta_q n_q p_q(1-p_q)$ + $O(\log Q)$ index algorithm. |
| **F2** | `in_progress` (p=2) | F (Looped) | Exact second-order spherical angular-drift compounding law $\theta^{(l)} = \arccos\langle\hat x^{(l)}, \hat x_0^{(l)}\rangle$ across $L=48$ RMS-normalized stages + optimal stage step-size scaling $\eta_l$. |
| **F3** | `in_progress` (p=2) | F (Looped) | Off-manifold rank-$m$ interior state perturbation estimators for escaping zero-payoff basins (Radon–Nikodym bias bounds & spherical clustering of $x_+ - x_-$). |

### 6.2 Highest-Leverage Priority-0 Open Systems Conjectures (`FRONTIER_QUEUE.md`, 7 Problems)

- **`A14` (p=0, Family A):** Decay-Aware Sub-Block Skipping for the A8 Engines (Rule B + Hi-Slice): Validate prec-w4's 1.19-1.58x MAC Cut on Real Checkpoint Decays
- **`A16` (p=0, Family A):** Segment-Aware Gated Delta Rule Chunks with Boundary-State Elision and (1,8,7) States: > 30 % Fewer Bytes at d = 256
- **`C9` (p=0, Family C):** Backward-Time Repair for 16-Bit Saved State: Detect Column-Concentrated H-bar on phi'-Zero Rows in the K3 Epilogue and Recompute Those Gate Pre-Activations Exactly
- **`E15` (p=0, Family E):** Energy-IS Backward Subsampling of Fresh Rollouts: Skip Half the Backward Pass with an Unbiased Gradient (impl/e13 energy_select at m = N/2)
- **`G11` (p=0, Family G):** Fused (1,8,7) Arena Staging in the Low-Rank GEMM Epilogue: Eliminate the Separate alpha*B Staging Pass
- **`H8` (p=0, Family H):** GQA-Aware Batched-Prefix Tree Attention: Query-Head Stacking + Split-K Prefix Backward to Beat 1.15x at g = 4
- **`I6` (p=0, Family I):** D=512 Attention: Unsplit 48-Row In-Place-P Forward + FA2-Style Split-dQ Backward (the Schedules That Dominate the D_V Split)

### 6.3 Nearly Finished `in_progress` Drafts Needing Closure (5 Artifact-Bearing IDs)

- **`E14` (`in_progress_impl_only`):** Reward-Free Energy-Dispersion Guard for Node-Credibility Tree TD: k(h) = k0 (1 + c CV_e(h)^2) (impl/e11 v2) — artifacts: `impl/e14_energy_guard_tree_td.py`.
- **`F6` (`draft_manuscript_in_progress`):** Certified Matrix-Free Extrapolation Bounds for RMS-Normalised Loops: sup_k ||M^k|| from O(1) Jacobian Products — artifacts: `impl/f6_exact_kappa.py, impl/f6_extrapolation_certificate.py, theorems/THM-F6-extrapolation-certificate.md`.
- **`G10` (`in_progress_impl_only`):** Pipelined Run-Granular Expansion for CSR IS-BFD: Overlap the Sequential Machine with Parallel Expansion to Reach < 2 ms on Every Distribution — artifacts: `impl/g10_pipelined_bfd.hpp, impl/g10_pipelined_bfd.py`.
- **`H10` (`draft_manuscript_in_progress`):** Counter-Based Row-Id-Keyed Stochastic Rounding for Halting State Tapes: Bitwise-Reproducible SR under Compaction and Resharding — artifacts: `impl/h10_keyed_sr.py, theorems/THM-H10-keyed-sr.md`.
- **`H11` (`in_progress_impl_only`):** Certified Fast Exact Decisions for Low-Precision Advantage Pipelines: Bound-Based CI Guard, Per-Context Shift Prior, Stochastic-Rounded Store — artifacts: `impl/h11_certified_fast_decisions.py`.

### 6.4 Deepest Pure-Math Open Conjectures (Deferred `p=9` Gems)

- **`A5` (`deferred`):** Second-Order Product-Count Lower Bound for (1,8,7) Two-Slice GEMMs: Is Theta(u^{3/2}) Optimal with 2 Engine Products?
- **`B6` (`deferred`):** Lower Bound on the (1,8,7) Orthogonality Floor of Polar Stages with Two Rectangular GEMMs
- **`D5` (`deferred`):** Exact Minimal Statistic Dimension for w(H(p)) D_f(p||q) with General Weights and Exponential-Polynomial Families
- **`E6` (`deferred`):** Variance Floor below V**/G: Can Within-Group Sample Splitting Beat Every Predictable Baseline Without Bias?
- **`F4` (`deferred`):** Multi-Depth Performance Estimation: gcd Reduction, Similarity Principle for Terminal-Only Supervision, and the sqrt(2) Nonexpansive Limit
- **`G5` (`deferred`):** Exact Extremal Record Count of BFD/FFD Interval Sweeps and High-Multiplicity FFD with O(D polylog C) Records

