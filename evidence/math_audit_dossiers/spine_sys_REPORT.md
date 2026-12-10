# Formal Spine Systems Audit Report (Non-Lean Verification Layers)

**Auditor:** Formal Spine Systems Auditor  
**Audit Date:** 2026-12-10  
**Scope:** Strictly read-only code inspection, live pytest execution, and adversarial detection-boundary probing of `/home/ubuntu/halo-scratch/formal_spine/`: `contracts/`, `smt_audit/`, `lane_a_proto/`, `gold_mining/`, and `reports/`.  
**Safety Compliance:** Zero source, report, or data files inside `/home/ubuntu/halo-scratch/` or `/home/ubuntu/projects/` were modified. All pytest caches were redirected to `/tmp/pytest_cache_*` with `PYTHONDONTWRITEBYTECODE=1`; all adversarial probes and logs live in `/home/ubuntu/.gemini/antigravity-cli/brain/428ec3bb-c203-4b40-bd5c-82b526d49757/scratch/math_audit/spine_sys/`.

---

## 1. Executive Summary & Live Verification Scoreboard

Every existing test suite across the non-Lean Formal Spine passes **100% live (`82/82` tests passed, `0` failures, `0` skips)**, and the vault SRAM ground-truth audit passes **26/29 within ±5% (24 byte-exact, 3 algebraic/no-fixed-SRAM, 0 mismatches, auxiliary `I4` byte-exact)**.

| Layer / Suite | Command / Target | Environment | Result | Wall Time | Log Artifact |
| :--- | :--- | :--- | :---: | :---: | :--- |
| **Contracts (`halo_contracts`)** | `contracts/tests/` + `test_h10_m8fast_sharding.py` | `.venv` (Py3.12, sympy, pydantic) | **11 / 11 PASSED** | 3.46 s | [pytest_contracts.log](file:///home/ubuntu/.gemini/antigravity-cli/brain/428ec3bb-c203-4b40-bd5c-82b526d49757/scratch/math_audit/spine_sys/pytest_contracts.log) |
| **Contracts SRAM Cross-Check** | `contracts/audit_vault_sram.py` | `.venv` + `halo-cpu-venv` numpy | **26/29 (±5%), 24 exact, 0 mismatches** | < 1 s | [audit_vault_sram.log](file:///home/ubuntu/.gemini/antigravity-cli/brain/428ec3bb-c203-4b40-bd5c-82b526d49757/scratch/math_audit/spine_sys/audit_vault_sram.log) |
| **Z3 Tile-SSA (`smt_audit`)** | `smt_audit/test_tile_ssa_z3.py` | `.venv` (Z3 5.5.0) | **14 / 14 PASSED** | 0.37 s | [pytest_smt.log](file:///home/ubuntu/.gemini/antigravity-cli/brain/428ec3bb-c203-4b40-bd5c-82b526d49757/scratch/math_audit/spine_sys/pytest_smt.log) |
| **Lane A Stdlib (`lane_a_proto`)** | `lane_a_proto/test_lane_a.py` | `.venv` + `/usr/bin/python3 -I` | **35 / 35 PASSED** | 0.37 s | [pytest_lane_a.log](file:///home/ubuntu/.gemini/antigravity-cli/brain/428ec3bb-c203-4b40-bd5c-82b526d49757/scratch/math_audit/spine_sys/pytest_lane_a.log) |
| **Gold Exp 1 (Formal DPO Synth)** | `exp1_bug_hunt_dpo/test_formal_dpo_synthesizer.py` | `.venv` (Z3 + Lane A; re-verifies 200 pairs) | **11 / 11 PASSED** | 3.29 s | [pytest_exp1.log](file:///home/ubuntu/.gemini/antigravity-cli/brain/428ec3bb-c203-4b40-bd5c-82b526d49757/scratch/math_audit/spine_sys/pytest_exp1.log) |
| **Gold Exp 2 (M8-Fast H10 SR)** | `exp2_systems_upgrades/test_m8_fast_h10_keyed_sr.py` | `halo-cpu-venv` (PyTorch 2.11, peft, safetensors) | **4 / 4 PASSED** | 4.28 s | [pytest_exp2.log](file:///home/ubuntu/.gemini/antigravity-cli/brain/428ec3bb-c203-4b40-bd5c-82b526d49757/scratch/math_audit/spine_sys/pytest_exp2.log) |
| **Gold V8.2 (Formal DPO Bundle)** | `v82_formal_dpo_bundle/test_v82_dpo_bundle.py` | `.venv` (23-suite firewall + SHA + 4-gate) | **7 / 7 PASSED** | 11.47 s | [pytest_v82.log](file:///home/ubuntu/.gemini/antigravity-cli/brain/428ec3bb-c203-4b40-bd5c-82b526d49757/scratch/math_audit/spine_sys/pytest_v82.log) |
| **TOTAL NON-LEAN SPINE** | **6 pytest suites** | — | **82 / 82 PASSED** | 23.24 s | — |

### Architectural Synthesis: The 5-Layer Formal Spine

The verification stack in `/home/ubuntu/halo-scratch/formal_spine/` forms a coherent 5-layer defense-in-depth architecture spanning milliseconds to machine-checked mathematical proof:

```text
Layer 5: Gold-Mining & Closed-Loop Data Synthesis (gold_mining/)
         Live worktree bug hunt -> minimal-diff DPO repair synthesis (<formal_witness>)
         -> 23-suite contamination firewall -> active training-set poisoning quarantine
                         ▲                         │
Layer 4: Z3 Tile-SSA Static Verifier (smt_audit/tile_ssa_z3.py) [p50=8.1ms, p95=17.6ms]
         QF_LIA + QF_BV + abstract FP lattice (Checks 1A OOB, 1B Leak, 1C NaN, 1D Pow2)
         Concrete witness self-verification (0.00% FPR across 1,005 clean/promoted modules)
                         ▲                         │
Layer 3: Pure-Stdlib AST Pre-Gate & Recipe Preflight (lane_a_proto/) [p50=1.89ms, p95=6.40ms]
         Zero third-party deps (/usr/bin/python3): Tier 0 AST repair, Tier 2A semantic
         invariants (Mish/GELU/softcap), Tier 2B anti-reward-hack, 11 recipe landmines
                         ▲                         │
Layer 2: Typed Contracts & Compositional Morphism Graph (contracts/halo_contracts/) [<1ms]
         Sub-Domain A: 8-facet RunContractSpec, 14 laws + anti-rot meta-tests (<=30 LOC)
         Sub-Domain B: 29 Triton primitives + 6 Pillar-1 laws, SymPy SRAM, SM90->SM120 retile
                         ▲                         │
Layer 1: Machine-Checked Lean 4.36 Kernel (halo_lean_unified/) [49/49 SPEC & AUDIT PASS]
         14 vault theorems across Waves 1-3; strict {propext, Classical.choice, Quot.sound}
```

**Overall Verdict:** The engineering discipline is unusually high — notably its **honest kill-gate governance** (killing Z3 Check 1A for standalone `halo/kernels/` CI due to 83.78% `UNKNOWN`, separating 197 eval-origin Exp-1 DPO pairs from training via the 23-suite firewall, and openly documenting false positives and `THM-A1 §8.6` errata). However, our live adversarial probing exposed **concrete soundness bugs and detection-boundary gaps** across all three active non-Lean verification engines (`halo_contracts`, `tile_ssa_z3`, and `lane_a_proto`) that allow real, compilable-or-crashing GPU bugs to slip through silently as `PASS`.

---

## 2. Pillar 1 Audit: `contracts/` (`halo_contracts`)

### 2.1 Verified Strengths & Empirical Metrics
- **Sub-Domain A** ([training.py](file:///home/ubuntu/halo-scratch/formal_spine/contracts/halo_contracts/schemas/training.py), [training_laws.py](file:///home/ubuntu/halo-scratch/formal_spine/contracts/halo_contracts/laws/training_laws.py)): Strict Pydantic `extra="forbid"` 8-facet `RunContractSpec`; catches **14/14** historical blowups ([historical_blowups.json](file:///home/ubuntu/halo-scratch/formal_spine/contracts/halo_contracts/corpus/historical_blowups.json)) with **0/6** false positives on verified champions ([verified_champions.json](file:///home/ubuntu/halo-scratch/formal_spine/contracts/halo_contracts/corpus/verified_champions.json)) in **0.22 ms**.
- **Anti-Rot Meta-Invariants** ([test_subdomain_a_and_antirot.py](file:///home/ubuntu/halo-scratch/formal_spine/contracts/tests/test_subdomain_a_and_antirot.py)): Enforces `<= 50` laws (currently 14), `<= 30` LOC per law (max 9 LOC), live on-disk `owner_path` existence, epistemic status taxonomy, and `>= 1` failing + `>= 1` passing witness per law.
- **Epistemic Integrity**: Empirical laws such as `LAW-A13` (`||ΔW|| <= 0.015` Looped-Core stability / `down_proj` cold-start freeze) are **honestly tagged `EMPIRICAL_ARCH_SCOPED`** (7 `EMPIRICAL_ARCH_SCOPED`, 7 `PROVEN_HUMAN_EXHAUSTIVE`).
- **Sub-Domain B** ([primitives_29.py](file:///home/ubuntu/halo-scratch/formal_spine/contracts/halo_contracts/graph/primitives_29.py), [propagator.py](file:///home/ubuntu/halo-scratch/formal_spine/contracts/halo_contracts/graph/propagator.py), [synthesizer.py](file:///home/ubuntu/halo-scratch/formal_spine/contracts/halo_contracts/graph/synthesizer.py), [vault_bridge.py](file:///home/ubuntu/halo-scratch/formal_spine/contracts/halo_contracts/graph/vault_bridge.py)):
  - Dynamically links all 29 core primitives (`A[8] + C[6] + D[6] + H[6] + I[3]`) to live vault `REGISTRY.json` & `HARVEST_MANIFEST.json`.
  - [audit_vault_sram.py](file:///home/ubuntu/halo-scratch/formal_spine/contracts/audit_vault_sram.py): **26/29** within ±5% (**24 byte-exact**, `A9` +1.342%, `D1` +0.391%, 3 algebraic/no-fixed-SRAM `A1/A2/D2`, **0 mismatches**), plus `THM-I4-SM120` byte-exact (189,184 B).
  - Detects all **23/29** SM90 schedules overflowing SM120's 99 KiB ceiling (`6` fit natively: `C7, D1, H2, H10, I2, I3`) and auto-retiles all 29 + `THM-I4-SM120` to `<= 99 KiB`.
  - [test_h10_m8fast_sharding.py](file:///home/ubuntu/halo-scratch/formal_spine/contracts/test_h10_m8fast_sharding.py): Confirms `0 / 8,388,608` bit mismatches for THM-H10 (`philox` & `splitmix1`) across TP=1/2/4 row/col sharding and row compaction, exact bias `0.0`, vs `100.0%` erasure under BF16 RTN on 0.4-ULP deltas.

### 2.2 Soundness Gaps & Live Adversarial Bypasses

Reproducible probe: [probe_contracts_adversarial.py](file:///home/ubuntu/.gemini/antigravity-cli/brain/428ec3bb-c203-4b40-bd5c-82b526d49757/scratch/math_audit/spine_sys/probe_contracts_adversarial.py) → [probe_contracts_results.json](file:///home/ubuntu/.gemini/antigravity-cli/brain/428ec3bb-c203-4b40-bd5c-82b526d49757/scratch/math_audit/spine_sys/probe_contracts_results.json).

1. **Dead `P1-4` `min_dot_bm` Check Permits Uncompilable Triton `tl.dot` Tiles (`propagator.py:199-217`, `primitives_29.py:938-943`) [HIGH]**:
   - `ArchSpec` defines `min_dot_bm` (`64` on SM90/SM100, `16` on SM89/SM120) and `PILLAR1_LAWS[3]` explicitly states *"SM90 wgmma requires BLOCK_M >= 64; SM120 ... mma.sync (min_dot_bm=16)"*, and 17 primitives set `uses_tl_dot=True` + `dot_bm_param`.
   - Yet `evaluate_node()` **never checks `merged[dot_bm_param] >= spec.min_dot_bm`**!
   - **Live consequence:** `THM-I1`'s own SM120 retile candidate `{"Dqk": 512, "Dv": 512, "Rb": 8, "BNB": 8}` (80.81 KiB) has `Rb = 8 < 16`, which is an illegal Triton `tl.dot` shape (`mma.sync` minimum M=16 on all NVIDIA GPUs), yet `evaluate_node` marks it **`valid=True`**! On SM90 (`min_dot_bm=64`), `THM-H1` (`BQ=32`), `THM-H6` (`BQ=32`), and `THM-I1` (`Rb=16`) similarly pass unflagged. Additionally, `requires_wgmma` and `requires_tcgen05` are `False` on all 29+4 morphisms, leaving those P1-4 branches dead code on the catalog.

2. **Pairwise-Only Fused Budget Misses 3+-Node SMEM Overflow & CTA Register Overflow (`propagator.py:275-296, 487-503`) [HIGH]**:
   - **3-node fused chain SMEM evasion (`C4a`):** `CompositionGraph.propagate()` only sums SMEM over individual edges `(u, v)`, never over fused connected components. A 3-stage fused kernel `N1 ⊗ N2 ⊗ N3` (45 KiB each = **135 KiB > 99 KiB SM120**) reports `peak_sram_kib = 90.0` and **`valid=True`**!
   - **Fused CTA register-file overflow (`C4b`):** In `check_edge_laws`, fused mode computes an asymmetric heuristic `combined_regs = eval_f.regs_per_thread + eval_g.regs_per_thread // 2` and only checks `<= 255` per thread — **forgetting `combined_regs * threads_per_cta <= 65536`**. Two fused 512-thread stages (`128 + 64 = 192` regs/thread → **98,304 regs/CTA > 65,536**) pass as **`valid=True`**.

3. **Multi-Hop Kill-Chain Evasion & Witness Self-Triggering Bug (`propagator.py:301-348`, `primitives_29.py:1083-1141`) [HIGH]**:
   - `KILL-H9-3` (compaction + positional SR) and `KILL-G1-P1` (RTN + G6 remat) are only checked on **directly adjacent edges `(f, g)`**.
   - Inserting any intermediate compute stage (`H9 -> A8 -> CUSTOM-POS-SR` or `CUSTOM-RTN -> A8 -> THM-G6`) **completely evades both kill laws (`valid=True`)** even though row permutation / RTN bias persists across `A8`!
   - Meanwhile, `WITNESS-SLOT-SR` was given `theorem_id="H9"` and `WITNESS-RTN-STORAGE` was given `theorem_id="G6"`, causing `A8 -> WITNESS-SLOT-SR` (with **no compaction node** in the graph) to self-trigger `KILL-H9-3` (`valid=False`) — masking the adjacency bug in tests! Also, `KILL-G1-P1` filters `and m.role == "quant_sr"`, so any non-`quant_sr` BF16-RTN kernel (`A8`, `C1`, `H6`) feeding `THM-G6` passes unflagged.

4. **Error Propagation Mathematical Bugs (`propagator.py:351-356, 487-512`) [MEDIUM-HIGH]**:
   - **Node-order bug drops upstream error:** `self.graph.edges(data=True)` iterates in NetworkX node-insertion order, **not** topological order (`topo`). Adding nodes `C`, `B`, `A` and connecting `A(10u) -> B(1u) -> C(1u)` causes `(B, C)` to execute before `(A, B)`, returning **`2u` (`0.0078125`) instead of `12u` (`0.046875`)** — silently dropping `A`'s error!
   - **Missing Lipschitz scaling on unbiased quadrature:** Line 506 computes `sqrt(cum_err[u]^2 + err_v^2)` instead of `sqrt((cum_err[u] * L_g)^2 + err_v^2)` (probe `C6`: `L_g=10` reports `sqrt(2)u = 0.00552` instead of `sqrt(101)u = 0.03926`).
   - **Diamond fan-in uses `max` instead of sum/quadrature:** A diamond `A(0) -> B(5u), C(5u) -> D(1u)` reports `6u` instead of `11u`.

5. **Unchecked Edge Layout & Dtype Compatibility (`propagator.py:261-370`, `synthesizer.py:140-169`) [MEDIUM]**:
   - `check_edge_laws` never checks `f.layout.output_layout == g.layout.input_layout` or `f.precision.output_dtype == g.precision.operand_dtype`. `I3` (`block_fp8_e4m3`, `fp8_e4m3`) → `C2` (`block_e2m1_nibbles`, `e2m1_nvfp4`) validates as **`valid=True`**. Even `synthesize_top3_targets` chains mismatched layouts (`C2` `contiguous_row_major` → `C7` `block_e2m1_nibbles` → `C8` `panel_packed_gate_up`; `D8` `contiguous_row_major` → `D9` `slot_padded_32`).

6. **Sub-Domain A Training-Law Narrow-Pattern Bypasses (`training_laws.py`) [MEDIUM]**:
   - **`LAW-A08` (`C1`/`C1b`)**: Only rejects `SM90 -> SM120`. Schedules compiled for `SM100` (B200 `tcgen05`/TMEM) deployed onto `SM120` or `SM90`, or `SM90` (`wgmma`) deployed onto `SM89` (L40S), pass whenever `smem_bytes_required <= 99 KiB`!
   - **`LAW-A02` (`C2a`/`C2b`)**: `PrecisionFacet` permits `self_attn_rounding="bf16_sr_positional"` (KILL-H9-3), yet **no law rejects it** (`passed=True`). Also `bf16_rtn` with `rel_weight_delta=0.003` (< 0.5 BF16 ULP) passes if default `soup_delta_ulp_ratio=10.0` is not cross-checked against `rel_weight_delta / 2^-7`.
   - **`LAW-A01` / `LAW-A05` (`C2c`)**: `adamw` + `double_sided_b3` with `sst_protect_rank=0` (or `sst_enabled=True, sst_mode="none"`) passes silently.

7. **Decoupled `PROVEN_LEAN` Epistemic Grounding & Unused Schema Fields [LOW-MEDIUM]**:
   - **0/14** training laws and **0/29** core primitives carry `epistemic_status="PROVEN_LEAN"`, even though `halo_lean_unified` now provides 49 machine-checked Lean 4.36 theorems covering `THM-A1, B1, B2, B9, C2, D1, D3, E3, E9, E11, G2, G3, G4, H2`!
   - `PrecisionContract.uses_fp64_hot_loop` is never checked (despite 1/64 FP64 ratio on SM89/SM120), `THM-D9`'s `mc` param is unused in its SRAM formula (`BT*16`), and `ArchName` includes `"SM103"` in `training.py` while `TargetArch` omits it in `kernel_morphism.py`.

---

## 3. Pillar 2 Audit: `smt_audit/` (Z3 Tile-SSA Verifier)

### 3.1 Verified Strengths & Iterative Backtest Evolution
[tile_ssa_z3.py](file:///home/ubuntu/halo-scratch/formal_spine/smt_audit/tile_ssa_z3.py) (4,707 LOC) lowers Triton Python ASTs into a Mini-SSA Tile IR and dispatches `QF_LIA` + `QF_BV` queries to Z3 5.5.0 with a 15 ms per-query timeout and mandatory concrete witness self-verification (`sexpr_eval_concrete`) as a zero-FP lock.

Evolution across [iter1_results.json](file:///home/ubuntu/halo-scratch/formal_spine/smt_audit/iter1_results.json) → [iter2_results.json](file:///home/ubuntu/halo-scratch/formal_spine/smt_audit/iter2_results.json) → [iter3_results.json](file:///home/ubuntu/halo-scratch/formal_spine/smt_audit/iter3_results.json) (finalized in [z3_validation.json](file:///home/ubuntu/halo-scratch/formal_spine/reports/z3_validation.json), **1,179 modules / 1,320 entry kernels**):

| Metric | Iter 1 | Iter 2 | Iter 3 (Final) | Kill Gate | Verdict |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Clean/Promoted Hard-Reject FPR** | 23/1,005 (2.29%) | **0/1,005 (0.00%)** | **0/1,005 (0.00%)** | 0.00% | **PASS** |
| **Ring-2 Softcap-KL Parity Recall** | 10/10 (100%) | 10/10 (100%) | **10/10 (100%)** | >= 85% | **PASS** |
| **Ring-2 IMA Crash Recall** | 4/4 (100%) | 4/4 (100%) | **4/4 (100%)** | >= 80% | **PASS** |
| **All Combined JSONL Fails Caught** | 30/174 | 33/174 | **33/174** (1A:17, 1B:11, 1C:2, 1D:5) | — | — |
| **Combined JSONL Triton UNKNOWN** | 25.98% | 25.89% | **23.63%** (1B/1C/1D: **0.00%**) | < 15% (Kill > 25%) | **SPLIT** (1B/1C/1D PASS; 1A primary 25.48%) |
| **Promoted `halo/kernels/` UNKNOWN** | 79.73% kernels | 85.14% kernels | **83.78%** kernels (1B/1C/1D: **1.35%**) | < 15% (Kill > 25%) | **KILL 1A for CI; SHIP 1B/1C/1D** |
| **Latency p50 / p95 / p99 (combined)** | 20.6 / 52.2 / 60.1 ms | 7.2 / 14.9 / 28.1 ms | **8.09 / 17.59 / 31.99 ms** | p95 < 30 ms | **PASS** |
| **RLVR Dead-Group Delta (3-seed / G=4)** | +0.000 pp | +0.000 pp | **+0.000 pp** (240 / 120 grps) | <= +0.0 pp | **PASS** |

### 3.2 What Z3 Tile-SSA Catches vs. Live Adversarial Evasion Boundary

**Bugs reliably caught (with concrete self-verified witnesses):**
- **Check `1A_OOB` (concrete-shape RLVR kernels):** 1D param indexed by 2D numel (`s302639`), wrong 4D stride (`s302601`), negative causal padding underflow (`s302631`), unmasked OOB `tl.store` (`s46`), argument-shift OOB (`s37`, `s1`).
- **Check `1B_MASKED_REDUCTION_LEAK`:** Unmasked `tl.sum(tl.exp(...))` OOB lane leaks (`s0, s18, s30, s42`), `-inf` sum leaks (`s302648`), and cross-tile loop-variant vector accumulator pollution (`s302620`).
- **Check `1C_NAN_TAINT`:** Unsanitized `0.0 * (-inf)` / `(-inf) - (-inf)` reaching `tl.sum` or `tl.store` (`s48`, `s302610`).
- **Check `1D_ARANGE_POW2`:** Non-power-of-2 spans (`span=48`, `s302624`) and non-`tl.constexpr` `tl.arange` args (`s302641`, `s7`, `s40`).

**Critical Clarification on `softcap_linear_ce.py` (`LIVE-BUG-1`):** `tile_ssa_z3.audit_module` does **NOT** automatically catch `softcap_linear_ce.py`'s OOB write — running it directly on `/home/ubuntu/projects/halo-wt-ft-inkling/halo/kernels/softcap_linear_ce.py` returns **`UNKNOWN`** (`n_kernels=7`, `reject_checks=[]`) because Check 1A Path B (symbolic shapes, `tile_ssa_z3.py:3939-3970`) **only attempts safety proofs (`UNSAT`) and never issues symbolic OOB refutation queries (`SAT`)**. `LIVE-BUG-1` was proved via a hand-crafted standalone Z3 query in `exp1_bug_hunt_dpo/test_formal_dpo_synthesizer.py:391-415`.

**Live Adversarial Probes (`probe_z3_adversarial.py` → [probe_z3_results.json](file:///home/ubuntu/.gemini/antigravity-cli/brain/428ec3bb-c203-4b40-bd5c-82b526d49757/scratch/math_audit/spine_sys/probe_z3_results.json)):**

| Probe | Bug Class Tested | Observed Z3 Verdict | Root Cause in `tile_ssa_z3.py` |
| :--- | :--- | :---: | :--- |
| **Z1** | **Bottom-of-loop pointer advance OOB store** (`tl.store(out_ptrs, v)` before `out_ptrs += 1000000` in `for k in range(4)`) | **PASS (FN!)** | `_exec_for` Phase 2 only advances `out_ptrs` when executing `+=` *after* `tl.store` already recorded the iteration-0 offset (`L2704-2716, L2865-2887`). Standard GEMM/scan loop idiom! |
| **Z2** | **`tl.atomic_add` OOB write (+10,000 past buffer) + inter-CTA data race** | **PASS (FN!)** | `_eval_call` (`L3226-3383`) does not model `tl.atomic_add`/`max`/`cas`/`xchg` at all (falls through to benign `TileVal`), and single-CTA IR has no inter-CTA alias/race model. |
| **Z3** | **`tl.make_block_ptr` OOB store** (`offsets=(pid*BM+5000, 0)`, no `boundary_check`) | **PASS (FN!)** | `L3833`: `if site.ptr.is_block_ptr: continue` unconditionally treats all TMA/block-pointer accesses as safe without inspecting `offsets`/`shape`/`boundary_check`. |
| **Z4** | **Sub-512B OOB `tl.load` (400B past 4 KiB page boundary) + `tl.sqrt(-1.0)` / `tl.log(-1.0)` NaN** | **PASS, 0 warnings (FN!)** | `L3881`: `slack=max(128, 512//dtype_bytes)` hides OOB loads < 512B (even across exact 4096B page boundaries!) and `L3925` suppresses advisory when any buggy `mask` exists. `L3337`/`L888` map `sqrt`/`log` of negative constants to `NONNEG`/`FINITE`, not `NAN`. |
| **Z5** | **Signed `int32` offset wraparound (`> 2^31` elements — exact `LIVE-BUG-5` in `muon.py`)** | **PASS (FN!)** | `QF_LIA` models pointer arithmetic over unbounded mathematical integers $\mathbb{Z}$, not 32-bit signed `BitVec(32)`, so `pid * 1024 + offs` wrapping negative at `pid=2^21` is invisible. |
| **Z6a** | **`if triton is not None:` guarded kernel** | `1D: REJECT`, `1A: UNKNOWN` | Correction to `gold_exp1_bugs_dpo.json`: `tile_ssa_z3._collect_jit_funcs` uses `ast.walk` so it *does* find guarded `@triton.jit` defs, though `HostExtractor` (`L2032`) skips `ast.If`-wrapped host launch functions. |
| **Z6b** | **Non-linear OOB store** (`out_ptr + p0 * p1 * 10000 + offs`) | **UNKNOWN** | `Z3Lowerer.lower` sets `saw_nonlinear=True` and returns `None` (`L550`), degrading blatant quadratic OOB stores to `UNKNOWN` pass-through. |
| **Z7** | **Unstabilized `tl.exp(x)` FP32 overflow + warp-divergent `tl.debug_barrier()`** | **PASS (FN!)** | `fp_exp` (`L846`) maps arbitrary `FINITE` to `POS_STRICT` (never `POS_INF`); no warp/barrier convergence or shared-memory 32-bank conflict model exists. |
| **Z8** | **`assert a.shape == b.shape` inside `@triton.jit`** | **CRASH (`NameError`)** | **Live implementation bug at `tile_ssa_z3.py:2660-2661`**: `KernelAnalyzer._exec_stmts` references undefined `t_env` (copy-pasted from `HostExtractor`), raising `NameError: name 't_env' is not defined`. |

---

## 4. Pillar 3 Audit: `lane_a_proto/` (Pure-Stdlib Pre-Gate & Preflight)

### 4.1 Verified Strengths & Precision/Recall Analysis
Both [pregate_stdlib.py](file:///home/ubuntu/halo-scratch/formal_spine/lane_a_proto/pregate_stdlib.py) (4,622 LOC) and [recipe_preflight.py](file:///home/ubuntu/halo-scratch/formal_spine/lane_a_proto/recipe_preflight.py) (365 LOC) pass strict zero-third-party verification under `/usr/bin/python3 -I` (**35/35 pytest passed** in 0.37 s).

From [lane_a_validation.json](file:///home/ubuntu/halo-scratch/formal_spine/reports/lane_a_validation.json) across **953 real candidates** (latency **p50 = 1.89 ms, p95 = 6.40 ms, p99 = 10.56 ms**; Ring-2 720-row cold-ref **p50 = 2.18 ms, p95 = 3.76 ms**):

- **Precision (FPR) — Effectively 0.00%:**
  - 5 clean corpora verified passing non-copy rows: **0 / 133 (0.00% FPR)**, while catching **8 / 8 (100%)** ground-truth `ast_identical_to_parent` verbatim copies.
  - 4 Ring-2 passing corpora: **1 / 651 (0.15% nominal FPR)** — `dag_swizzled_gemm_residual_epilogue_s302646` s=42 (`semantic_missing_gelu_tanh_formula`). Crucially, Exp-1 verified (`CHAMP-BUG-1`) that this kernel **genuinely dropped `sqrt(2/pi)`** (`rel_l2 = 2.26%`, slipping just under BF16's 2.5% tolerance), making it a **TRUE POSITIVE** → **true FPR = 0 / 784 (0.00%)**!
- **Recall on Failing & Quarantined Corpora:**
  - **Ring-2 failing (69 total):** **48 / 69 (69.57%)** caught or auto-repaired (`18` hard-rejected + `12` auto-repaired on SM120; `18` hard-rejected on SM90).
  - **Ring-2 non-drift failing:** **23 / 27 (85.19%)**; **`multi_branch_transcendental_fuse`:** **21 / 22 (95.45%)**.
  - **`swarm_v2_winners_quarantine`:** **4 / 4 (100%)** (`3` cosmetic noop copies via alpha-shift-invariant statement fingerprints + `1` stale weight cache `s202805`), with **0 / 8** FP on `swarm_v2_winners_clean` (incl. `s202965`).
  - **Honest Blind Spots in Quarantine Corpora:** `swarm_v2_dpo_quarantine` = **3 / 12 (25%)** (misses 9 `cosmetic-noop-refinement` rows whose DPO prompt lacked the parent seed); `tandem_v31_primary_quarantine` = **1 / 11 (9.1%)** and `c10_halotrain_lowp_quarantine` = **5 / 10 (50%)** (misses `false-speedup-claim` runtime benchmarking anomalies, which are inherently outside static AST scope).
- **Live Repo Hygiene:** `recipe_preflight.check_submission_repo("/home/ubuntu/projects/halo-wt-ft-inkling")` cleanly surfaced **4 real fatal submission blockers** (`PENDING_USER_APPROVAL_BEFORE_HF_UPLOAD`, 15 `/tmp/*` local paths, LoopCD-Hidden mentions in `submission.yaml` and `SUBMISSION.md`) + `pyproject.toml` clean & git blobs 52.43 MB / 33.18 MB added (< 80 MB budget).

### 4.2 Adversarial Findings (`probe_lane_a_adversarial.py` → [probe_lane_a_results.json](file:///home/ubuntu/.gemini/antigravity-cli/brain/428ec3bb-c203-4b40-bd5c-82b526d49757/scratch/math_audit/spine_sys/probe_lane_a_results.json))
1. **`L1` — `if triton is not None:` Guard Blind Spot (`pregate_stdlib.py:323-326`) [HIGH]:** `_collect_jit_functions` skips `ast.If` nodes, causing **false rejection (`missing_triton_jit_kernel`)** on valid guarded kernels and blinding Lane A on **10 production `halo/kernels/` files** (`softcap_linear_ce.py`, `block_fp8_triton.py`, `grpo_score_centering.py`, `triton_mamba2_ssd.py`, etc.).
2. **`L2` — Tier 2A Token-Presence Bypass [MEDIUM]:** Checking constant presence (`0.7978845608`, `0.044715`) without dataflow allows a kernel that stores those constants in an unused variable `_unused` while computing a wrong GELU formula to pass with `ok=True`.
3. **`L3a/L3b/L3c` — `recipe_preflight.py` Edge Cases [MEDIUM]:**
   - `L3a`: `target_arch="SM120"` with `schedule_arch="SM100"` (`num_stages=2`) returns `[]` (no error).
   - `L3b` (**False Positive**): `_LOOPCD_RE` (`L27`: `\bLoopCD(?:-Hidden)?\b`) matches bare `LoopCD` inside `--mode LoopCD-Logit`, falsely flagging the *permitted* logit-level LoopCD as `landmine_04:loopcd_hidden_on_inkling2`!
   - `L3c` (**False Positive**): `{"down_proj_lr_mult": 0.1, "merge_dtype": "fp32"}` triggers `landmine_02:bf16_halving_cliff_down_proj` because `recipe.get("down_proj_bf16", True)` defaults to `True` even when `merge_dtype="fp32"`.
4. **`L4` — Dynamic Timing Spoof Bypass [LOW-MEDIUM]:** `getattr(torch.cuda, "Stream")()` and `import multiprocessing` evade static AST attribute matching (`ok=True`).

---

## 5. Pillar 4 Audit: `gold_mining/` & `reports/`

### 5.1 Exp 1: Live Competition Bug Hunt & Minimal-Diff Formal DPO Synthesizer
Source: [gold_exp1_bugs_dpo.json](file:///home/ubuntu/halo-scratch/formal_spine/reports/gold_exp1_bugs_dpo.json), [formal_dpo_synthesizer.py](file:///home/ubuntu/halo-scratch/formal_spine/gold_mining/exp1_bug_hunt_dpo/formal_dpo_synthesizer.py), [test_formal_dpo_synthesizer.py](file:///home/ubuntu/halo-scratch/formal_spine/gold_mining/exp1_bug_hunt_dpo/test_formal_dpo_synthesizer.py) (**11/11 PASSED**).

- **6 Real Live Worktree Bugs Uncovered across 112 files / 134 `@triton.jit` kernels:**
  - **`LIVE-BUG-1` (P0):** `halo/kernels/softcap_linear_ce.py` in `halo-wt-ft-inkling` (`819b62a9`) and `kernel_promotion_c13_wt` (`742abf22`) masks rows by `n_active` instead of `M_chunk` (`buf_rows`), causing OOB writes past `logits_buf` (7.17 MiB OOB at `chunk_size=100, BM=64`; even at multiple-of-64 `chunk_size=1088` on SM90 where `BM` switches to 128!) and cross-chunk `tl.atomic_add` gradient corruption in `_pred_gemm_dh_kernel`. Fixed in `halo-wt-inkling` (`dd8692dd`), **unpatched in `ft-inkling`**.
  - **`LIVE-BUG-2` (P0):** `halo/kernels/adapter_pack.py` (`L222-286, L356-380`) stores raw `t.data_ptr()` of loop-local `.to(bf16).contiguous()` temporaries without a keep-alive list → use-after-free GPU pointer corruption whenever `>= 2` FP32/non-contiguous LoRA adapters are packed.
  - **`LIVE-BUG-3` (P1):** Cycle-13 promoted `halo/kernels/lowp/block_fp8_triton.py` (`L106-115`) fails to guard `e == 255` (`±inf`), computing `scale = 2^120` and wiping all 16,383 finite weights in a 128×128 block to `0.0` (verified bit-exact vs `libm.frexpf(+inf) -> scale=1.0`).
  - **`LIVE-BUG-4` (P1):** Cycle-13 promoted `grpo_score_centering.py` allocates `bf16` output under mixed `bf16`/`fp32` inputs where eager promotes to `fp32`.
  - **`LIVE-BUG-5` (P1):** `halo/optimizers/muon.py` (`L79-80, L112-113`, all 6 worktrees) uses signed `int32` offsets (`pid * BLOCK_SIZE + arange`), wrapping negative above `2^31 - 1` elements (Z3 BitVec32 SAT at `pid=2,097,152`), plus `.view(-1)` crash on non-contiguous grads (`L308`).
  - **`LIVE-BUG-6` (P1):** Edge-case guards in `qsa_block_scores_select.py` (NaN top-k ranking), `hyper_connection.py` (`ZeroDivisionError` for `N > 16`), and unported `torch.compiler.is_compiling()` guards in `halo-wt-inkling`.
  - `triton_mamba2_ssd.py` (1,687 LOC): Audited clean (0 P0/P1 bugs).
- **Minimal-Diff Contrastive DPO Synthesis (`formal_repaired_dpo_pairs.jsonl`):**
  - Scanned 2,448 rollouts (376 failing) → **253** formally caught → **200** surgically repaired and 100% re-verified (79.05% yield of caught, 53.19% of all failing).
  - **Razor-sharp minimal diffs:** median **2.0 lines** modified (mean 2.52, p90 4, max 16), preserving model variable names/tiling and emitting structured `<formal_witness>` blocks with concrete Z3 counterexamples + unified diffs.
  - Rescued **32 dead RLVR groups** (`5` of `0/3`, `19` of `0/2`, `8` of `0/1`).

### 5.2 V8.2 Formal DPO Bundle: Contamination Firewall & Poisoning Quarantine
Source: [unified_49_and_v82_dpo.json](file:///home/ubuntu/halo-scratch/formal_spine/reports/unified_49_and_v82_dpo.json), [build_v82_dpo_bundle.py](file:///home/ubuntu/halo-scratch/formal_spine/gold_mining/v82_formal_dpo_bundle/build_v82_dpo_bundle.py), [test_v82_dpo_bundle.py](file:///home/ubuntu/halo-scratch/formal_spine/gold_mining/v82_formal_dpo_bundle/test_v82_dpo_bundle.py) (**7/7 PASSED**).

This layer demonstrates the **highest-impact closed-loop payoff of the Formal Spine**:
1. **Prevented Massive Eval Contamination:** Auditing Exp-1's 200 repaired pairs against **23 eval/holdout suites** (362 unique eval IDs, 296 normalized ref SHAs, 276 AST ref SHAs) revealed that **197 / 200 pairs originated from Ring-2 V3/V4 eval suites**! V8.2 partitioned all 197 into `v82_formal_dpo_eval_diagnostic_only.jsonl` and retained only **3** strictly train-only Exp-1 pairs, achieving **0 contamination violations** across all emitted training files.
2. **Quarantined 9 Poisoned "Gold/Chosen" Rows in Active `iter2c` Training Data ([quarantined_poisoned_rows.jsonl](file:///home/ubuntu/halo-scratch/formal_spine/gold_mining/v82_formal_dpo_bundle/quarantined_poisoned_rows.jsonl)):**
   - Audited all 146 `iter2c/dpo_train.jsonl` and 159 `iter2c/sft_sdpo_train.jsonl` rows.
   - Quarantined **6 DPO rows** (`[50, 51, 52, 53, 134, 135]`) and **3 SFT rows** (`[33, 137, 142]`) across 3 unique kernel SHAs, all in `online_softcap_kl_reduction`:
     - **4 `softcap_oob_tail_leak` rows** (`s1000`, `s202660`): unmasked Pass-1 `tl.max` and/or Pass-2 `tl.sum(tl.exp(...))`.
     - **5 `neginf_mul_zero_oob_nan` rows** (`s202910`, SHA `c37359846ce87008`): `exp_p * pc` where `pc = tl.where(mask, pc, -float('inf'))` produces `0.0 * (-inf) = NaN` for every `N % 1024 != 0`. **Noteworthy finding:** This bug slipped past *both* GPU parity *and* concrete-shape Z3 Check 1C (because `s202910` happened to test at `N = 2048`, an exact multiple of `BLOCK = 1024`!), requiring a dedicated shape-agnostic AST detector `detect_neginf_mul_zero_nan` in `build_v82_dpo_bundle.py:328-361`.
   - Retained 3 verified Z3 false-positive rows (`sft[57, 58, 59]`, `nn.Linear.weight` shape omission in `HostExtractor`).
3. **Synthesized Strictly Clean Training Bundle:** Combined `140` cleaned `iter2c` DPO pairs + `27` strictly train-only 4-gate-verified formal DPO pairs (`3` Exp-1 train-only + `21` mined from `v80/v74/v73/v72/prod_rl` train banks after dropping 28 WC-flagged and 15 over-length rows + `3` repaired versions of the 3 unique poisoned `iter2c` kernels) → **`167` clean pairs** (`v82_combined_clean_dpo_train.jsonl`), all `<= 1800` completion tokens, `<= 4096` total tokens, byte-for-byte SHA-256 verified.

### 5.3 Exp 2, Exp 3 & Exp 4 Reports Audit
- **Exp 2 ([gold_exp2_upgrades.json](file:///home/ubuntu/halo-scratch/formal_spine/reports/gold_exp2_upgrades.json), 4/4 pytest passed):**
  - *Upgrade 1 (`m8_fast_h10_keyed_sr.py`):* Exposed 4 real bugs in live `merge_m8_fast.py` (identical seed across `cuda:0`/`cuda:1`, streaming-vs-in-memory shard order divergence, 18.7%–37.5% TP=2/4 divergence, streaming gate cast inconsistency). Pure-PyTorch `splitmix1` drop-in achieves **0 / 7,077,888 bit mismatches** vs vault NumPy, **0 mismatches** across TP=1/2/4 & streaming-vs-inmemory, **7.36× speedup** over original stateful PyTorch CPU across all 144 Inkling-2 projections (1.167 s vs 8.591 s).
  - *Upgrade 2 (`opt-hf` & `THM-G4-FIFO`):* Live-tested under Docker 29.1.3 `--read-only --tmpfs /tmp` (`noexec`), confirming catastrophic `dlopen` fallback on `origin/opt-hf-bfd` (`e91d53f9`) and an 862.8 ms cold-launch double-compile bug on unpushed `aa05f238`; provides a 5-line `os.statvfs` `ST_NOEXEC` pre-check (19 µs). Discovered `THM-G4-FIFO` (exact TRL FIFO tie-breaking: 0/1000 fuzz mismatches vs 22.4% divergence for unmodified `THM-G4`, 8.8×–76.3× faster machine-only), while honestly concluding BFD machine optimization has negligible ROI (~0.05 ms) on `opt-hf`'s `batch_size=1000` Arrow scatter-dominated workload.
  - *Upgrade 3 (19-kernel cross-arch audit):* Found **2 shared hardware dispatch bugs** in `halo/hardware.py` (`is_blackwell_gpu()` `cc[0] >= 10` and `supports_grouped_mm()` `>= 90` both misclassify SM120 `cc=(12,0)` as SM100/SM90!), **8 SM120 99 KiB SMEM cliffs**, **4 SM90/SM100 `dot_bm < 64` cliffs**, **2 register spill > 255 cliffs**, and **4 `THM-B9` truncating-chain exposures (> 500u)**.
- **Exp 3 & Exp 4 ([gold_exp3_tier2_lean.json](file:///home/ubuntu/halo-scratch/formal_spine/reports/gold_exp3_tier2_lean.json), [gold_exp4_audit_unified.json](file:///home/ubuntu/halo-scratch/formal_spine/reports/gold_exp4_audit_unified.json), [lean_validation.json](file:///home/ubuntu/halo-scratch/formal_spine/reports/lean_validation.json)):**
  - Unified Lean 4.36 suite (`halo_lean_unified`) reaches **49/49 SPEC PASS & AUDIT PASS** (Wave 1: 15, Wave 2: 19, Wave 3/Tier-2: 15) with 0 disallowed axioms, including exact rational errata on `THM-A1 §8.6` (`+2.4702%` excess shifting optimal `k*` from 22 → 21), plus a 7-track forensic competition audit identifying unpushed P0 fixes (`aa05f238`, `dd8692dd`) and submission blockers.

---

## 6. Highest-Leverage Engineering Upgrades (Prioritized)

| Priority | Component | Concrete Fix | Leverage / Impact |
| :---: | :--- | :--- | :--- |
| **P0** | `tile_ssa_z3.py` | **Fix loop-carried pointer advance (`Z1`) & `t_env` crash (`Z8`)**: Pre-scan loop body for `ptr += step` statements *before* Phase 2 body execution (so `tl.load`/`tl.store` before `+=` sees `base + kv * step`, using `kv` iteration index not `sv`!), and delete/fix the undefined `t_env` reference at `L2660`. | Closes a major silent false negative on the #1 Triton GEMM/scan pointer idiom and eliminates an unhandled `NameError` crash. |
| **P0** | `tile_ssa_z3.py` + `pregate_stdlib.py` | **Unify `ast.If` unwrapping (`L1`) + model `tl.atomic_*` (`Z2`) & `tl.make_block_ptr` (`Z3`)**: Walk `ast.If` in `pregate_stdlib._collect_jit_functions` and `HostExtractor` (recovering all 10 guarded production `halo/kernels/` files); register `tl.atomic_*` as store `MemAccessSite`s; parse `tl.make_block_ptr` bounds/check `boundary_check` (or emit `UNKNOWN`, never silent `PASS`). | Eliminates 10-file production blind spot + prevents silent `PASS` on OOB atomics and unguarded TMA block stores. |
| **P1** | `tile_ssa_z3.py` | **Add shape-agnostic OOB-lane pass (`1B`/`1C`) & `QF_BV32` offset-wraparound check (`Z5`)**: Run a secondary symbolic-`N` (`N % BLOCK != 0`) check for `1B`/`1C` (would have automatically caught the 5 `s202910` `0*(-inf)` rows in `iter2c` without bespoke AST code!), and flag `pid * BLOCK + offs` without `.to(tl.int64)` when `numel >= 2^31` or symbolic. | Catches `s202910`-class hidden tail bugs and `muon.py`-class `int32` overflows across all shapes. |
| **P1** | `halo_contracts` (`propagator.py`, `training_laws.py`) | **Close all 5 propagator soundness bugs (`C3`–`C6`) & generalize `LAW-A08`/`A02` (`C1`–`C2`)**: (a) Enforce `merged[dot_bm_param] >= spec.min_dot_bm` in `P1-4` (and fix `THM-I1` SM120 retile `Rb >= 16`); (b) sum SRAM/regs over fused connected components + check `combined_regs * max_cta_threads <= 65536`; (c) check `KILL-H9-3`/`KILL-G1-P1` over transitive DAG reachability (`nx.descendants`) and fix `WITNESS-*` `theorem_id`s; (d) propagate errors in topological order (`for u in topo: for _, v in out_edges(u)`) with `L_g` inside unbiased quadrature and fan-in summation; (e) check edge `output_layout == input_layout` and `output_dtype == operand_dtype`; (f) generalize `LAW-A08` to a capability matrix (`SM100->SM120/SM90`, `SM90->SM89`) and ban `bf16_sr_positional` in `LAW-A02`. | Makes Sub-Domain A & B mathematically sound under multi-stage fusion, multi-hop composition, and cross-arch Blackwell/Hopper/Ada deployment. |
| **P2** | `halo_contracts` + `halo_lean_unified` | **Wire `certificates.json` into `halo_contracts` (`PROVEN_LEAN`)**: Auto-populate `epistemic_status="PROVEN_LEAN"` and `lean_theorem_ids` from `halo_lean_unified/certificates.json` for all 14 Lean-proved vault theorems (49 declarations) during `build_primitives_29()` and `TRAINING_LAWS`. | Closes the loop between Layer 1 (Lean 4.36) and Layer 2 (`halo_contracts`) so the epistemic taxonomy reflects live machine-checked proof provenance. |
| **P2** | `recipe_preflight.py` | **Fix regex & default-bool FPs (`L3b`/`L3c`)**: Change `_LOOPCD_RE` to explicitly match `LoopCD-Hidden` (not `LoopCD-Logit`), gate `down_proj_bf16` default on `merge_dtype != "fp32"`, and add `sched_arch in ("SM90", "SM100")` for `SM120`. | Eliminates false positives on valid `LoopCD-Logit` and FP32 `down_proj` configs while catching `SM100->SM120` schedules. |
| **P2** | `tile_ssa_z3.py` | **Tighten `1A_OOB` load slack & `sqrt`/`log` NaN lattice (`Z4`)**: Emit `advisory_memcheck_tail_read_ub` even when a buggy `mask` is present, compute slack against `512 - (c_numel * dtype_bytes) % 512` (zero slack on exact 512B/4096B boundaries!), and return `FpAbs.NAN` on `sqrt`/`log` of negative constants. | Eliminates silent page-boundary OOB reads and negative-domain transcendental NaNs without increasing FPR on valid caching-allocator tail reads. |
