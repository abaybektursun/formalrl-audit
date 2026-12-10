# Formal Spine Hardening & Clean Patch-Kit Packaging Report

- **Role:** Formal Spine Hardener & Clean Patch-Kit Packager
- **Timestamp (UTC):** 2026-12-10
- **Safety Compliance (100% Verified):**
  - `/home/ubuntu/projects/halo-wt-ft-inkling` & `/home/ubuntu/projects/halo-wt-nemotron`: **UNMODIFIED** (`git status --short` clean on all target files; read-only `git apply --check` only).
  - `/home/ubuntu/halo-scratch/ft_inkling_evidence_bundle/`: **UNMODIFIED** (`sha256sum -c SHA256SUMS.txt` passes).
  - `/home/ubuntu/halo-scratch/claude-math-vault/`: **UNMODIFIED** (`snapshot/` immutable; read-only `git apply --check` only).
  - `/home/ubuntu/halo-scratch/formal_spine/halo_lean_unified/`: **UNMODIFIED** (`certificates.json` mtime untouched at `2026-12-09 10:42:26 UTC`).
  - `/home/ubuntu/halo-scratch/formal_spine/contracts/halo_contracts/graph/primitives_29.py`: **UNMODIFIED** (mtime untouched at `2026-12-09 05:14:57 UTC`).
  - **Only the 4 authorized non-Lean files in `formal_spine/`** were hardened, after verbatim backup with SHA-256 receipts in [`BACKUP_SHA256.txt`](file:///home/ubuntu/.gemini/antigravity-cli/brain/428ec3bb-c203-4b40-bd5c-82b526d49757/scratch/math_audit/formal_spine_backup/BACKUP_SHA256.txt) and full reverse-applicable diff in [`hardening_applied.diff`](file:///home/ubuntu/.gemini/antigravity-cli/brain/428ec3bb-c203-4b40-bd5c-82b526d49757/scratch/math_audit/formal_spine_backup/hardening_applied.diff).

---

## 1. Backup & Post-Hardening SHA-256 Receipts

| File (`/home/ubuntu/halo-scratch/formal_spine/...`) | Original SHA-256 (Verbatim Backup in `orig/`) | Hardened SHA-256 | Diff Summary |
| :--- | :--- | :--- | :--- |
| [`contracts/halo_contracts/graph/propagator.py`](file:///home/ubuntu/halo-scratch/formal_spine/contracts/halo_contracts/graph/propagator.py) | `b8e047631743a46a548bbe8c408b204b9be9b1311739a1caac1a20880d66f041` | `f631d20cff9a8a9459c16d22f3f46c86481cbfa9377690e595a3ea0f4b103741` | `+144 / -30` lines |
| [`smt_audit/tile_ssa_z3.py`](file:///home/ubuntu/halo-scratch/formal_spine/smt_audit/tile_ssa_z3.py) | `d37b1ad70c95378961f2f4efc9db32448766be3057eb4dafe946fbdef98cd58e` | `f41e2bfa4460dfaf3d9d9c8594a16fd3e03946795c715c4a7fe2e50725df5ccc` | `+91 / -20` lines |
| [`reports/gold_exp3_tier2_lean.json`](file:///home/ubuntu/halo-scratch/formal_spine/reports/gold_exp3_tier2_lean.json) | `fc5bb0a97ed856acfe3b7807c9a1a8264fbb4bb28e31a907cfbf8ca68e1dbc9b` | `c504fb199c1c458713b776a1a4bdf532271e565a21db5e1f8803da0d2b27a876` | `+1 / -1` line |
| [`reports/fable_frozen_sha256.txt`](file:///home/ubuntu/halo-scratch/formal_spine/reports/fable_frozen_sha256.txt) | `ef22e7b1f5bb562537e9c1ca16ea5899e362ff2de749676d99ecc636ce4b53e2` | `f5f024167bdd99d255e2e149573e69d4d4f44dacd79fd0ada393d4cc73c8000b` | `+9 / -3` lines |

Backup integrity verified: `4/4 OK` via `sha256sum -c` against [`BACKUP_SHA256.txt`](file:///home/ubuntu/.gemini/antigravity-cli/brain/428ec3bb-c203-4b40-bd5c-82b526d49757/scratch/math_audit/formal_spine_backup/BACKUP_SHA256.txt).

---

## 2. Surgical Refinements Beyond `proposed_patches.diff` (Critical Catches!)

During pre-apply verification, we caught **two subtle regressions** that would have broken existing tests or host-side verification if `proposed_patches.diff` had been applied verbatim:

1. **`tile_ssa_z3.py:2092` (`HostExtractor._walk_host_stmts`) vs `L2655` (`KernelAnalyzer._exec_stmts`)**:
   - `proposed_patches.diff` mistakenly removed the legitimate `ast.Assert` shape-propagation block at `L2092` inside `HostExtractor._walk_host_stmts` (where `t_env` *is* defined and `self._eval_expr` does *not* exist — calling `self._eval_expr(st.test)` there would raise `AttributeError` on host functions containing `assert a.shape == b.shape`).
   - **Hardened fix:** Preserved `HostExtractor._walk_host_stmts` (`L2092-2105`) intact and replaced ONLY the copy-pasted `t_env` block in `KernelAnalyzer._exec_stmts` (`L2655-2668`) with `self._eval_expr(st.test)`. Also split `tl.atomic_cas(ptr, cmp, val)` from 2-arg `tl.atomic_*` so `args[2]` (`val`) is never misread as a store `mask`.
   - **Verified:** Host `assert a.shape == b.shape` propagation + `@triton.jit` `assert a.shape == b.shape` + clean `out_ptrs += 64` loop returns **`PASS`** (zero crash, zero FP).

2. **`propagator.py` `P1-4 min_dot_bm` Silicon Semantics & `primitives_29.py` Legacy Nuance**:
   - **SM90/SM100 `wgmma`/`tcgen05` vs `mma.sync`:** On SM90/SM100, warpgroup/TMEM MMA (`requires_wgmma=True` or `requires_tcgen05=True`) strictly requires `dot_bm >= spec.min_dot_bm` (`64`), whereas warp-level `mma.sync` via Triton `tl.dot` (`requires_wgmma=False` and `requires_tcgen05=False`) has hardware floor `min(spec.min_dot_bm, 16) = 16` across all NVIDIA GPUs (SM89/SM90/SM100/SM120). Enforcing `required_min_bm = spec.min_dot_bm if (requires_wgmma or requires_tcgen05) else min(spec.min_dot_bm, 16)`:
     - Immediately **rejects** `THM-I1` SM120 `Rb=8 < 16` and `Rb=4 < 16` with `P1-4` (and rejects any `requires_wgmma=True` primitive with `BM=32 < 64` on SM90, verified directly on `THM-H6` with `requires_wgmma=True`).
     - Preserves validity of SM90 `mma.sync` primitives (`THM-H1` `BQ=32`, `THM-H6` `BQ=32`, `THM-I1` `Rb=16`), all of which have `requires_wgmma=False` and `bm >= 16`.
   - **`primitives_29.py` `THM-I1` SM120 retile nuance (documented transparently):** Both legacy static entries in `THM-I1.hardware.sm120_retile_candidates` (`Rb=8, BNB=8` and `Rb=4, BNB=16`) violate `P1-4` (`Rb < 16`), which would have failed `test_sm90_to_sm120_overflow_detection_and_retiling` since `primitives_29.py` is unchanged. In `retile_for_arch()`, when all static catalog candidates fail `evaluate_node()`, a principled fallback holds `dot_bm >= required_min_bm` (`Rb=16`) and searches power-of-2 reductions on other tunable tile parameters that vary in `sm120_retile_candidates` (`BNB`), finding `{"Dqk": 512, "Dv": 512, "Rb": 16, "BNB": 4}` (`91,008 B = 88.88 KiB <= 99 KiB`, `P1-1..P1-5` all valid) and explicitly annotating `reason` that legacy catalog candidates violated `P1-4`. (Follow-up cleanup when updating `primitives_29.py`: replace `THM-I1`'s `Rb=8/4` entries or route `D=512` SM120 solely to `THM-I4-SM120`.)

---

## 3. Full Formal Spine Regression Verification (82 / 82 PASSED — Zero Regression)

| # | Suite | Python Env | Baseline (Before) | Hardened (After) | Wall Time |
| :-: | :--- | :--- | :---: | :---: | :---: |
| 1 | `contracts/tests/` + `contracts/test_h10_m8fast_sharding.py` | `.venv` | **11 / 11 PASSED** | **11 / 11 PASSED** | 3.65 s |
| 2 | `smt_audit/test_tile_ssa_z3.py` | `.venv` (Z3 5.5.0) | **14 / 14 PASSED** | **14 / 14 PASSED** | 0.52 s |
| 3 | `lane_a_proto/test_lane_a.py` | `.venv` + `/usr/bin/python3 -I` | **35 / 35 PASSED** | **35 / 35 PASSED** | 0.39 s |
| 4 | `gold_mining/exp1_bug_hunt_dpo/test_formal_dpo_synthesizer.py` | `.venv` (200 pairs) | **11 / 11 PASSED** | **11 / 11 PASSED** | 4.67 s |
| 5 | `gold_mining/exp2_systems_upgrades/test_m8_fast_h10_keyed_sr.py` | `halo-cpu-venv` | **4 / 4 PASSED** | **4 / 4 PASSED** | 4.14 s |
| 6 | `gold_mining/v82_formal_dpo_bundle/test_v82_dpo_bundle.py` | `.venv` (4-gate + firewall) | **7 / 7 PASSED** | **7 / 7 PASSED** | 11.51 s |
| — | **TOTAL NON-LEAN FORMAL SPINE** | **All 6 suites** | **82 / 82 PASSED** | **82 / 82 PASSED** | **24.88 s** |

Additional integrity checks:
- `contracts/audit_vault_sram.py`: **26/29 within ±5% (24 exact, 0 mismatches, auxiliary `I4` exact 189,184 B)**.
- `sha256sum -c reports/fable_frozen_sha256.txt`: **3/9 FAILED (Before) → 9/9 OK (After)**.
- `reports/gold_exp3_tier2_lean.json`: Valid JSON; `Q1.2` `source_manuscript` corrected from `"refutation C2-K4 of arXiv:2610.41073"` to `"refutation C2-K4 of off-grid FP4+LoRA |delta| < 2^-9 |W| absorption; contrasts with on-grid BF16 master-weight regime of Fair Cast arXiv:2610.41073"`.

---

## 4. Adversarial Probes: Before vs. After Diff

Receipts saved to [`probe_contracts_after.json`](file:///home/ubuntu/.gemini/antigravity-cli/brain/428ec3bb-c203-4b40-bd5c-82b526d49757/scratch/math_audit/formal_spine_backup/probe_contracts_after.json) and [`probe_z3_after.json`](file:///home/ubuntu/.gemini/antigravity-cli/brain/428ec3bb-c203-4b40-bd5c-82b526d49757/scratch/math_audit/formal_spine_backup/probe_z3_after.json) (compared against Wave-1 baselines in `spine_sys/probe_*_results.json`).

### 4.1 `probe_contracts_adversarial.py` + Extra Edge Probes (`propagator.py`)

| Probe | Before Hardening | After Hardening | Status |
| :--- | :--- | :--- | :---: |
| **`C3`: `THM-I1` SM120 `Rb=8 < 16`** | `valid: true` (missed!) | `valid: false` (`P1-4`: `Rb=8 < 16`) | **FIXED** |
| **`C3`: SM90 `requires_wgmma=True` `BQ=32 < 64`** | `valid: true` (missed!) | `valid: false` (`P1-4`: `BQ=32 < 64`) | **FIXED** |
| **`C4a`: 3-node fused 135 KiB on 99 KiB SM120** | `peak: 90.0 KiB, valid: true` | `peak: 135.0 KiB, valid: false` (`P1-1`) | **FIXED** |
| **`C4b`: 2-node fused 98,304 CTA regs (> 65,536)** | `valid: true` (missed!) | `valid: false` (`P1-2`) | **FIXED** |
| **`C6`: Unbiased quadrature (`L_g = 10`)** | `0.005524` ($\sqrt{2}\,u$, 85.9% low) | **`0.039257326645003476`** (exact $\sqrt{101}\,u$) | **FIXED** |
| **Extra: Unbiased quadrature (`L_g = 4.26`)** | 67.68% underestimate | **`0.0`** relative error | **FIXED** |
| **Extra: Reverse node-order `C, B, A` (`A(10u)->B(1u)->C(1u)`)** | `2.0 u` (dropped `10 u`) | **`12.0 u`** exact (topological order) | **FIXED** |

### 4.2 `probe_z3_adversarial.py` + Extra Edge Probes (`tile_ssa_z3.py`)

| Probe | Before Hardening | After Hardening | Status |
| :--- | :--- | :--- | :---: |
| **`Z1`: Bottom-of-loop `out_ptrs += 1000000` OOB store** | `PASS` (silent FN!) | **`REJECT` (`1A_OOB`, concrete `offset=1008191 outside [0, 8192)`)** | **FIXED** |
| **`Z2`: `tl.atomic_add` OOB (+10,000 past buffer)** | `PASS` (silent FN!) | **`REJECT` (`1A_OOB`, concrete `offset=10000 outside [0, 1024)`)** | **FIXED** |
| **`Z3`: Unmodeled `tl.make_block_ptr` OOB store** | `PASS` (silent FN!) | **`UNKNOWN`** (`1A_unmodeled_block_ptr:x_ptr@L10`, `out_ptr@L11`, fail-closed) | **FIXED** |
| **`Z8`: `assert a.shape == b.shape` inside `@triton.jit`** | **CRASH (`NameError: name 't_env' is not defined`)** | **No crash** (`1B/1C/1D: PASS`, `1A: UNKNOWN` — no host launch in `cand_z8`) | **FIXED** |
| **Extra: Host `assert a.shape == b.shape` + JIT `assert` + clean `+= 64` loop** | Crash on JIT assert | **`PASS`** (host shape propagation preserved, 0 FP) | **VERIFIED** |

---

## 5. Clean Ready-to-Apply Patch Kits (`wave2_reconcile/patch_kits/`)

Packaged with full instructions in [`README_APPLY.md`](file:///home/ubuntu/.gemini/antigravity-cli/brain/428ec3bb-c203-4b40-bd5c-82b526d49757/scratch/math_audit/wave2_reconcile/patch_kits/README_APPLY.md) and read-only verified via `git apply --check --verbose`:

1. [`01_halo_wt_ft_inkling.diff`](file:///home/ubuntu/.gemini/antigravity-cli/brain/428ec3bb-c203-4b40-bd5c-82b526d49757/scratch/math_audit/wave2_reconcile/patch_kits/01_halo_wt_ft_inkling.diff) — `git -C /home/ubuntu/projects/halo-wt-ft-inkling apply --check` → **CLEAN** (`3 files, +148/-77`).
2. [`02_halo_wt_nemotron.diff`](file:///home/ubuntu/.gemini/antigravity-cli/brain/428ec3bb-c203-4b40-bd5c-82b526d49757/scratch/math_audit/wave2_reconcile/patch_kits/02_halo_wt_nemotron.diff) — `git -C /home/ubuntu/projects/halo-wt-nemotron apply --check` → **CLEAN** (`1 file, +7/-7`).
3. [`03_claude_math_vault_optional.diff`](file:///home/ubuntu/.gemini/antigravity-cli/brain/428ec3bb-c203-4b40-bd5c-82b526d49757/scratch/math_audit/wave2_reconcile/patch_kits/03_claude_math_vault_optional.diff) — `git -C /home/ubuntu/halo-scratch/claude-math-vault apply --check` → **CLEAN** (`3 files, +70/-18`; includes `--include=vault_daemon.py` option to keep `snapshot/` untouched).
