# Lean 4.36 Kernel & Formal Verification Metatheory Audit Report (`halo_lean_unified`)

- **Auditor Role:** Lean Kernel & Formal Verification Metatheory Auditor
- **Target Repository (read-only):** `/home/ubuntu/halo-scratch/formal_spine/halo_lean_unified`
- **Toolchain Verified:** `leanprover/lean4:v4.36.0` + Mathlib `v4.36.0` (symlinked read-only cache at `/home/ubuntu/halo-scratch/formal_spine/lean_cert/.lake/packages`)
- **Codebase Scale:** 10,195 LOC across 37 `.lean` files in `HaloUnified/` + `HaloUnified.lean`, containing **1,636** kernel constants and **49** audited theorem specifications across **14** vault theorem families and **6** paper targets (`P1–P6`).
- **Audit Logs Directory:** `/home/ubuntu/.gemini/antigravity-cli/brain/428ec3bb-c203-4b40-bd5c-82b526d49757/scratch/math_audit/lean_audit/`

---

## Executive Verdict

| Verification Pillar | Status | Exact Result & Key Caveat |
| :--- | :---: | :--- |
| **Live `./scripts/verify_all.sh`** | **PASS** | Exit code `0`; `SPEC PASS = 49/49`, `AUDIT PASS = 49/49`, `FAIL = 0`; zero source mutations verified via before/after mtime diff. |
| **External Kernel Checker (`leanchecker`)** | **PASS (36/36 modules; 100% of constants)** | All **36/36** substantive `HaloUnified.*` modules (`1,636 / 1,636` constants) passed `lake env leanchecker` with exit `0`. The **0-constant** empty umbrella root `HaloUnified.olean` hits a Lean `v4.36.0` `leanchecker` SIGSEGV (exit `139`, identically reproduced on Wave 1 `lean_cert` root `Halo`). |
| **TCB-Free `#print axioms` + Kernel Check** | **PASS (49/49)** | Independent scratch script (`independent_axiom_audit.lean`, zero dependency on `AxiomCheck.lean`/`CheckSpecs.lean`) exited `0`: **47/49** strictly `[propext, Classical.choice, Quot.sound]`, **2/49** constructive `[propext, Quot.sound]`. |
| **Static Hygiene & Sneaky-Construct Scan** | **PASS** | `0` hits for `sorry`, `admit`, `sorryAx`, `axiom`, `opaque`, `unsafe`, `partial`, `native_decide`, `ofReduceBool`, `trustCompiler`, `implemented_by`, `extern`, `csimp`, `local instance`, `Classical.choose`, `macro`/`elab`/`syntax`. Only 2 benign `set_option maxHeartbeats 4000000 in` lines (`Q3`). |
| **`certificates.json` SHA-256 Digests** | **PASS (98/98)** | All 49 `proof_sha256` and 49 `statement_sha256` digests match files on disk (`0` mismatches). |
| **Origin-to-Unified Lineage Diff** | **PASS (35/35)** | Every `Core/`, `Statements/`, and `Proofs/` file across Waves 1–3 is **byte-for-byte identical** to `lean_cert`, `fable_math_workspace`, and `gold_mining/fable_tier2_gold/workspace` modulo namespace renaming (`15 + 19 + 15 = 49` specs). |
| **Frozen Manifest SHA-256 Audits** | **MIXED (13/13 W3; 6/9 W2)** | Wave 3 `tier2` `frozen_sha256.txt`: **13/13 OK**. Wave 2 `reports/fable_frozen_sha256.txt`: **3/9 FAILED** (`P1`, `P2`, `P3`) — forensically proved via exact hash reversal to be a mandatory bugfix (`Δ < 1 → ` added to false `P3_Thm2_ChainBound_Spec`) and comment-only rewording (`admit`/`partial` tripping grep). |
| **Metadata Path Audit (`certificates.json`)** | **DEFECT (4/14 paths)** | 4 of 14 `vault_source_file` filenames (affecting 18/49 entries: `THM-B9`, `THM-E9`, `THM-G3`, `THM-H2`) do not exist under those names in `claude-math-vault/snapshot/theorems/`. |
| **Vacuity Audit (All 49 Theorems)** | **PASS (0/49 vacuous)** | Zero contradictory hypotheses, zero `x/0 = 0` or `Nat` underflow exploits, zero non-differentiable `deriv = 0` cheats. |
| **Spec Strength & Non-Redundancy Audit** | **6 REAL CAVEATS** | **1 strict theorem duplicate** (`P5_PropB_TightBound` ⊂ `A1_PropB_Sterbenz`, so **48** distinct theorems, not 49); **4 genuine abstraction/bridge gaps** (`P1` missing `expandRecords` bridge, `Q4` missing protocol-to-Hessian calculus layer, `Q3` general-`G` expectation-to-closed-form risk bridge, `P4`/`Q5` scalar-vs-matrix & greedy-glue boundaries). |

---

## 1. Live Independent Kernel Verification

### 1.1 `./scripts/verify_all.sh`
Executed from `/home/ubuntu/halo-scratch/formal_spine/halo_lean_unified` with `/home/ubuntu/.elan/bin` prepended to `PATH` (full transcript in `verify_all_output.log`):
- **Exit code:** `0`
- **Cache gate:** `CACHE PASS: prebuilt Mathlib v4.36.0 cache linked at /home/ubuntu/halo-scratch/formal_spine/lean_cert/.lake/packages`
- **Hygiene gate:** `HYGIENE PASS: zero forbidden tokens in HaloUnified.lean, Wave1/, Wave2/, and Wave3/`
- **Spec & Axiom audit gate:**
  `Summary: SPEC PASS = 49/49 | AUDIT PASS = 49/49 | FAIL = 0`
  `=== ALL 49/49 UNIFIED LEAN 4.36 VERIFICATION GATES PASSED ===`
- **Read-only integrity:** `diff -u mtimes_before.txt mtimes_after.txt` returned empty (`ZERO_SOURCE_MUTATIONS=true`).

### 1.2 External C++ Kernel Checker (`lake env leanchecker`)
To rule out any tactic, elaborator, or metaprogramming bypasses, we ran Lean's standalone kernel checker `lake env leanchecker` across every `.olean` module in `HaloUnified` (full log in `leanchecker_all_modules.log`):

- **Direct invocation on umbrella root (`lake env leanchecker HaloUnified`)**:
  - Exited with **SIGSEGV (exit code `139`)** in ~6.2 s, even under `ulimit -s unlimited` and `ulimit -n 8192`.
  - Root-cause verification:
    1. Running `inspect_root_olean.lean` directly on the built environment confirmed `HaloUnified.olean` defines **`own_constants = 0`** (38 direct imports only) out of **`1,636` total constants** across all 37 `HaloUnified*` modules.
    2. Identical SIGSEGV (exit `139`) reproduces on Wave 1's `lean_cert` umbrella root `Halo`, which likewise combines `Mathlib` imports with `Lean` compiler internals (`Audit.AxiomCheck`) in an empty root `.olean`.
- **Exhaustive Per-Module Kernel Check (all 36 substantive modules):**
  - **36 / 36 PASSED with exit code `0`** (`1,636 / 1,636 = 100.0%` of all `HaloUnified` constants externally kernel-checked):
    - Wave 1 (15/15 modules): `Core/{E9,H2,G3,B9,A1}`, `Statements/{E9,H2,G3,B9,A1}`, `Proofs/{E9,H2,G3,B9,A1}` — 3.3–4.4 s each.
    - Wave 2 (10/10 modules): `Statements/{P1..P5}`, `Proofs/{P1..P5}` — 2.9–4.3 s each.
    - Wave 3 (10/10 modules): `Statements/{Q1..Q5}`, `Proofs/{Q1..Q5}` — 3.0–4.2 s each, except `Proofs.Q2_ReweightedScoreFields` at **32.35 s** (verifying the full 256-tuple proof term in the C++ kernel).
    - Audit (1/1 module): `HaloUnified.Audit.AxiomCheck` — 2.93 s.

### 1.3 Independent TCB-Free `#print axioms` + Kernel Type-Check
Because `AxiomCheck.lean` relies on custom `CommandElabM` metaprogramming (`Lean.collectAxioms`, `Meta.isDefEq`), we wrote an independent audit file (`independent_axiom_audit.lean`) outside the repository containing raw kernel checks `example : <Spec> := <Proof>` and built-in `#print axioms <Proof>` for all 49 theorems and ran `lake env lean independent_axiom_audit.lean`:
- **Exit code:** `0` (`independent_axiom_audit.log`).
- **47 / 49** theorems depend exclusively on `[propext, Classical.choice, Quot.sound]`.
- **2 / 49** theorems (`G3_Claim5_DoubleBufferingRefutation`, `G3_Claim7_UnimodalityRefutation`) depend exclusively on `[propext, Quot.sound]` (constructive, choice-free).
- **Zero** occurrences of `sorryAx`, `Lean.ofReduceBool`, `Lean.trustCompiler`, or any custom axiom.

### 1.4 Static Hygiene & Sneaky-Construct Audit
Comprehensive regex scan across all 37 `.lean` files in `halo_lean_unified` (`lineage_and_hygiene_scan.log`):
- **`opaque`:** `0` hits
- **`axiom`:** `0` hits
- **`sorry` / `admit` / `sorryAx`:** `0` hits
- **`unsafe` / `partial`:** `0` hits
- **`native_decide` / `ofReduceBool` / `trustCompiler`:** `0` hits
- **`implemented_by` / `extern` / `csimp`:** `0` hits
- **`local instance` / `scoped instance`:** `0` hits
- **`Classical.choose`:** `0` hits in user source (only Mathlib's internal `Classical.choice` via classical tactics/definitions)
- **`macro` / `elab` / `syntax` / `initialize` / `run_cmd` / `run_meta`:** `0` hits
- **`set_option`:** **2 hits**, both benign heartbeat budget bumps (`set_option maxHeartbeats 4000000 in` at `Wave3/Proofs/Q3_ShrinkageImpossibility.lean:355` and `:388` for exact 64-tuple enumeration at `G = 3`).
- **`decide` (kernel-reduced, NOT `native_decide`):** 67 hits (all sound kernel reduction; checked by `leanchecker`).
- **`CheckSpecs.lean` & `AxiomCheck.lean` metatheory review:** Clean. `CheckSpecs.lean` pairs `#eval checkSpecMatches` and `#eval auditTheorems` with explicit kernel-level `example : Spec := Proof` witnesses (lines 11–112) that cannot be fooled by `Meta.isDefEq` tricks. `lakefile.toml` enforces `autoImplicit = false` and `relaxedAutoImplicit = false`, eliminating silent universally-quantified typo variables.

---

## 2. Cryptographic Integrity (SHA-256) & Lineage Audit

### 2.1 `certificates.json` Digest Verification & Broken Vault Paths
- **File Digests:** **98 / 98** SHA-256 hashes (49 `proof_sha256` + 49 `statement_sha256`) match the files on disk in `halo_lean_unified/` with **0 mismatches**.
- **Defect — Broken `vault_source_file` Links (4 / 14 families, 18 / 49 certificates):**
  The following four paths recorded in `certificates.json` do **not** exist on disk (mismatching the actual filenames in `/home/ubuntu/halo-scratch/claude-math-vault/snapshot/theorems/`):

| Vault ID | Certificates Affected | Non-Existent Path in `certificates.json` | Actual File on Disk |
| :--- | :---: | :--- | :--- |
| `THM-B9` | 5 | `.../THM-B9-truncating-block-fma-bounds.md` | `.../THM-B9-truncating-accumulator-certificates.md` |
| `THM-E9` | 4 | `.../THM-E9-length-penalised-policy-gradient.md` | `.../THM-E9-estimator-toolkit.md` |
| `THM-G3` | 4 | `.../THM-G3-weight-sync-arena-makespan.md` | `.../THM-G3-arena-ring-schedule.md` |
| `THM-H2` | 5 | `.../THM-H2-block-e2m1-rht-mse.md` | `.../THM-H2-hadamard-e2m1-block-quantization.md` |

The remaining 10/14 vault paths (`THM-A1`, `B1`, `B2`, `C2`, `D1`, `D3`, `E3`, `E11`, `G2`, `G4`) exist and match.

### 2.2 Origin-to-Unified Lineage Diff (`lean_cert`, `fable_math_workspace`, `tier2_gold`)
Every single file in `halo_lean_unified` was diffed against its upstream origin workspace (`lineage_and_hygiene_scan.log`):
- **Wave 1 (`lean_cert/Halo` → `HaloUnified/Wave1`):** **15 / 15** files (`Core`, `Statements`, `Proofs` for `A1, B9, E9, G3, H2`) are **byte-for-byte identical** modulo `Halo.` → `HaloUnified.Wave1.`.
- **Wave 2 (`fable_math_workspace/MathCert` → `HaloUnified/Wave2`):** **10 / 10** files (`Statements`, `Proofs` for `P1..P5`) are **byte-for-byte identical** modulo `MathCert.` → `HaloUnified.Wave2.`.
- **Wave 3 (`gold_mining/fable_tier2_gold/workspace/Tier2Cert` → `HaloUnified/Wave3`):** **10 / 10** files (`Statements`, `Proofs` for `Q1..Q5`) are **byte-for-byte identical** modulo `Tier2Cert.` → `HaloUnified.Wave3.`.
- **Theorem count inventory:** `lean_cert` (15) + `fable_math_workspace` (19) + `tier2_gold` (15) = **49** `_Spec` declarations in `halo_lean_unified`. Zero dropped or altered theorems during unification.

### 2.3 Frozen Manifest Audits (`fable_frozen_sha256.txt` & `tier2/frozen_sha256.txt`)
- **Wave 3 (`gold_mining/fable_tier2_gold/host_checks/frozen_sha256.txt`):** **13 / 13 OK** (`tier2_sha256_check.log`). Note: `tier2_gold/workspace` was originally verified inside a container mount and should not have host `lake` invoked inside it directly (a brief test invocation that began creating `.lake/packages/mathlib` was immediately killed; all 13/13 tracked files remained 100% hash-identical).
- **Wave 2 (`reports/fable_frozen_sha256.txt`):** **6 / 9 OK, 3 / 9 FAILED** (`fable_sha256_check.log`):
  - **OK (6):** `P4_MinimaxPolar.lean`, `P5_TwoProductRounding.lean`, `AxiomCheck.lean`, `CheckSpecs.lean`, `verify_all.sh`, `lakefile.toml`.
  - **FAILED (3):** `P1_BinPacking.lean`, `P2_DivergenceMonoids.lean`, `P3_TruncatingAccum.lean` (mtime `Dec 9 06:54`, one minute after `reports/fable_wave2.log` at `06:53`, versus `06:36` for `fable_frozen_sha256.txt`).
  - **Cryptographic Forensics (Exact Hash Reversal):**
    1. **`P3_TruncatingAccum.lean`:** Removing the single 8-character substring `"Δ < 1 → "` from line 95 (`P3_Thm2_ChainBound_Spec`) **reproduces the exact original frozen SHA-256 `6c21b666556158418419e26a1d5bae1772995a1b8668297d30cbfdf1c3b20f8b`**! This cryptographically proves that **not a single other byte** changed. As documented in `fable_wave2.log`, the originally frozen spec omitted `Δ < 1` (despite its docstring stating `0 ≤ Δ < 1`) and was **formally refuted as false in Lean** (`B = 2, Δ = 3, P = R = (1, 0, …), cHat = (0, 1, 1, …)` yields `(1-3)^2 = 4 ≤ 1`).
    2. **`P2_DivergenceMonoids.lean`:** Reverting the single docstring word `"satisfy"` → `"admit"` on line 64 **reproduces the exact original frozen SHA-256 `ccd7e065b51917da426e28705c03413bceb274625b58c4ba14dc5e79d8610e48`**! Zero Lean code or spec bytes changed; the English word `"admit"` in the docstring tripped `verify_all.sh`'s naive regex hygiene grep.
    3. **`P1_BinPacking.lean`:** Per `fable_wave2.log` line 24, two comment lines (189 and 223) contained the English word `"partial"`, tripping the same naive regex grep, and were reworded to `"split"` / `"remainder"`. No mathematical definitions or specs changed.
  - **Audit Recommendation:** `reports/fable_frozen_sha256.txt` should be accompanied by an explicit errata note documenting the 06:54 `P3` soundness repair (`Δ < 1`) and `P1`/`P2` comment hygiene edits so external auditors do not misdiagnose the 3 SHA mismatches as covert spec weakening.

---

## 3. Critical Adversarial Findings (Red-Team Summary)

While **0 / 49** theorems are vacuous, unsound, or axiom-tainted, a ruthless formal-methods audit uncovers **six concrete spec-strength, deduplication, and abstraction-boundary findings** that must be disclosed honestly:

1. **Strict Theorem Duplication (`49` nominal → `48` mathematically distinct theorems):**
   - `HaloUnified.Wave2.Proofs.P5.P5_PropB_TightBound` is **strictly subsumed by** `HaloUnified.Wave1.Proofs.A1.A1_PropB_Sterbenz`.
   - `A1_PropB_Sterbenz` proves the exact same 3-term identity, exact same `propBTightCoeff`, and exact same attainment witness `(-u, +u, -u, +(u+u32))` under **weaker** hypotheses (`0 < k, 0 ≤ u, 0 ≤ a, 0 ≤ b` vs `2 ≤ k, 0 < u, 0 < a, 0 < b` in `P5_PropB_TightBound`), plus two additional clauses (the Sterbenz cancellation identity and the strict excess over the manuscript display coefficient at `k=21, u=2^-8`).
   - Claiming "49 distinct certified theorems" double-counts `THM-A1 §8.6 Prop B`.

2. **Unclosed End-to-End Equivalence Bridge in `P1_BinPacking` (`THM-G2` / `THM-G4`):**
   - `P1_RunSweepEquiv` proves `refRun C w n bins = sweepRun C w n bins` (item-by-item REF-BFD = per-bin sweep for one run).
   - `P1_PhaseSplitEquiv` proves `(psRunAll ...).1 = (isRunAll ...).1` (Phase-Split emits identical `List Record` to Interval-Sweep).
   - **Missing middle link:** `expandRecord` and `expandRecords` are defined in `Statements/P1_BinPacking.lean` (lines 64–68) but **never referenced in any of the four specs**! The bridge `expandRecords (isRunAll C runs 0 ⟨0, []⟩).1 = refRunAll C runs` (showing that interval compression/expansion matches per-bin `sweepRun`/`refRun` across multiple runs) is **not formalized**.

3. **Missing Protocol-to-Hessian Calculus Layer in `Q4` (`THM-D3` Lower Bounds):**
   - `Q4_AbelsonAndMultiRoundRankLowerBound` proves pure linear-algebra rank bounds on *already-factored* matrices (`rank(DA_sᵀ Φ_st DA_t) ≤ k`, `rank(DA_sᵀ [B_w]) ≤ k`, `rank(G_β C J_stack) ≤ ∑ m_r`, kernel restriction `≤ ∑_{r≠0} m_r`). It does **not** define a smooth sharded communication protocol or apply the multivariable chain rule to prove that a smooth `k`-scalar protocol induces a factored mixed Hessian.
   - Likewise, `Q4_PointwiseRankFourAndStackedSeparation` Clause 1 proves `rank(R_sᵀ Y_t + E_sᵀ R_t) ≤ 4` as a bare sum of two rank-2 products (without differentiating `fDiv` to show its mixed Hessian has that form), and Clauses 2–3 prove exact calculus & linear independence / full-rank `n×n` witnesses for `jsdG`/`jsdH` without formally connecting those matrices to the mixed second partial derivatives of `fDiv` for `JSD_{1/2}`.

4. **Closed-Form vs. Ground-Truth Probabilistic MSE Bridge in `Q3` (`THM-E11`):**
   - `Q3_BLUPExactUnbiasednessAndRiskDecomposition` (also slightly misnamed: unbiasedness is proved in `Q3_RadixFutureLeakageBias`, not here) and `Q3_UniformShrinkageImpossibility` Clause 1 work on an **abstract closed-form algebraic expression** `stratumRisk` for general `G ≥ 3`, without deriving `stratumRisk` from `E[‖û - ∇J‖²]` over `Fin G → Tree`.
   - At `G = 3` on the symmetric 2-level binary tree, Clause 2 does ground-truth 64-tuple enumeration (`symTreeEnumDepth1MSE3`), though it only asserts equality of the *difference* `MSE(BLUP) - MSE(LOO) = Risk(BLUP) - Risk(LOO)` (our independent exact-rational Python verification confirmed `symTreeEnumDepth1MSE3 = symTreeDepth1Risk 3` identically with `diff = 0` at `LOO = 5/96`, `k=0 = 5/64`, `k=1 = 11/192`, `k=5 = 1235/23232`). For `G ≥ 4` and asymmetric trees, the expectation-to-`stratumRisk` derivation remains paper-level.

5. **Scalar/Model Abstraction Boundaries (Not Bugs, Must Be Stated Precisely in Papers):**
   - **`P4_CentredQuadraticFloor` (`THM-B1`):** Proves pure scalar algebraic inequalities on `p(x) = (3/2)x - (1/2)x^3`, `δR`, `rR`; does not formalize matrix singular values or prove the matrix-level rounding perturbation bound `δR`.
   - **`Q5_OptimalCenteredShiftRatio` (`THM-B2`):** Clauses 3 and 4 are not formally composed — Clause 3 proves monotonicity of `shiftedSegRatio α · μ` under an `(r1, μ)`-coupled condition `α(Geff(r1, μ) - 1) < 1`, while Clause 4 proves greedy optimality for a state-independent admissible shift set `A : ℝ → Prop`.
   - **`Q1_ThinBilinearContractionOptimality` (`THM-C2`):** Proves exact algebraic dominance of closed-form FLOP cost formulas (`costF`, `costM`), not kernel FLOP-count soundness.
   - **`A1_PropB_Sterbenz` & `P5_PropB_TightBound` (`THM-A1`) vs. `P5_SterbenzExact`:** Prop B assumes the abstract perturbation model (`a - p1` exact) without formally invoking `P5_SterbenzExact` on dyadic inputs `a, b ∈ 𝔽_24`.
   - **Floating-point normal/unbounded-exponent scope (`P3`, `P5`, `Q1`, `Q5`, `H2`):**
     - `P3_Lemma1_OneBlock` models exact sign-magnitude truncation in `ℚ` in the normal regime (omitting subnormal/FTZ floor `η = 5·2⁻¹⁴⁹` and overflow, explicitly stated as "Normal Regime").
     - `P5_HiLoImpossibility`, `P5_SterbenzExact`, `Q1_BlockScaleRoundingClassification`, `Q1_VoronoiMidpointTieFlip`, `Q5_CommutantLowerBound` use unbounded-exponent dyadic lattices `𝔽_p` / `IsRNE8Pos` (no subnormal underflow / Inf overflow).
     - `H2` uses exact real block scale `s = amax / 6` (hardware FP8 scale quantization is analyzed separately in `Q1`).

6. **Minor Syntactic / Docstring Discrepancies:**
   - `E9_NonExactOneForm`: Negates `∃ U, ContDiffAt ℝ 2 U θ ∧ ...` rather than all differentiable `U` (mathematically equivalent by regularity bootstrap since `J, EL` are `C^2`, though slightly weaker syntactically).
   - `P2_PilotIdentity`: Docstring states "with equality iff `c = s`"; omitted from the formal conjunct (immediate from `phi t = 0 ↔ t = 0`).
   - `P4_StandardStallAndHorizon`: Docstring states "`c = (1, 0, …, 0)` attains `t = ρ`"; omitted from formal conjunct 1 (trivial).
   - `Q3_RadixFutureLeakageBias`: Formal spec line 214 is **strictly stronger** than its docstring line 199 (allows `b g τ` to depend on `(τ g).1` as well as `τ_{-g}`).
   - `Q1_QuantizedTieFlip.lean`: Defines `InDyadic` (lines 34–35) without referencing it in any Q1 spec.
   - `G3_Claim1_NonFifoRefutation`: `IsFeasibleNonFifoV` models out-of-order freeing at `S.W i` (pool reclamation), faithfully matching `THM-G3` §1 & §3.1, though distinct from a strict circular head-pointer ring buffer.

---

## 4. Complete 49-Theorem Adversarial Audit Table

Legend for **Axiom Set**: `Std` = `[propext, Classical.choice, Quot.sound]`; `Constr` = `[propext, Quot.sound]` (choice-free).
Legend for **Spec Strength**: **Strong** (end-to-end mathematical formalization of claim), **Strong (Model-Scoped)** (tight proof within explicitly documented idealized model, e.g. unbounded dyadic lattice or exact real scale), **Partial/Algebraic** (proves algebraic/linear-algebraic core, missing a calculus/probabilistic/compression bridge to the full paper claim), **Duplicate** (strictly subsumed by another theorem in this suite).

| # | Wave | Lean Declaration (short) | Paper | Vault ID | Exact Mathematical Statement Summary | Vacuity Verdict | Spec Strength Verdict | Axiom Set | Red-Team Critique |
| :-: | :-: | :--- | :-: | :---: | :--- | :---: | :---: | :---: | :--- |
| 1 | W1 | `E9.E9_TheoremLP` | P6 | THM-E9 | For finite `Ω`, normed space `E`, `G ≥ 2`, `p_θ > 0` differentiable with `∑ p = 1` near `θ`, `τ_{-g}`-measurable `b`: `E[(1/G)∑ A_LP S_g] = fderiv U θ`. | Non-vacuous (`∑ p = 1` forces `Nonempty Ω`; `G ≥ 2` avoids `/0`) | **Strong** | `Std` | Finite `Ω` only (appropriate for finite-horizon LLM RL; no infinite-space measure-theoretic differentiation). Very clean genuine `fderiv` proof. |
| 2 | W1 | `E9.E9_NaiveFieldExpectation` | P6 | THM-E9 | Dropping `(1 - β ℓ₁ Lb_g)` yields exact expectation `dJ - β(ℓ₀ + ℓ₁ J) dE[L]`. | Non-vacuous | **Strong** | `Std` | Same finite-`Ω` scope as #1; genuinely proves exact score-function identity via `fderiv`. |
| 3 | W1 | `E9.E9_NonExactOneForm` | P6 | THM-E9 | If `J, EL` are `C^2` at `θ`, `β ℓ₁ ≠ 0`, and `dJ(u)dEL(v) ≠ dJ(v)dEL(u)`, then `¬∃ C^2` local potential `U` with `fderiv U = naiveOneForm` on `𝓝 θ`. | Non-vacuous (witnessed by #4) | **Strong** | `Std` | Minor syntactic nit: puts `ContDiffAt ℝ 2 U θ` inside negated existential (equivalent to `C^1` by regularity bootstrap since `J, EL ∈ C^2`). Uses genuine Schwarz symmetry. |
| 4 | W1 | `E9.E9_ConcreteWitness` | P6 | THM-E9 | Concrete 2-param `softmax3` on `Fin 3`, `R=(1,0,0), L=(1,2,3)`: strictly positive, sums to 1, `dJ ∧ dEL ≠ 0` at `(0,0)`, no local `C^2` potential for all `β ℓ₁ ≠ 0`. | Non-vacuous (constructive concrete witness) | **Strong** | `Std` | Directly certifies non-vacuity of #1–#3; note `dJ ∧ dEL = -1/27` value is in summary, formal spec proves `≠ 0`. |
| 5 | W1 | `H2.H2_NearestGridInhabited` | P3 | THM-H2 | Explicit odd-symmetric `rnE2M1` satisfies `IsNearestE2M1`. | Non-vacuous | **Strong** | `Std` | Dedicated non-vacuity certificate for #6–#9; prevents `IsNearestE2M1 q` from ever being empty. |
| 6 | W1 | `H2.H2_PhaseTransition` | P3 | THM-H2 | For `b ≥ 2`: `t=5` branch ≥ `t=1/4` branch `↔ 24(b-1) ≤ 540 ↔ b ≤ 23`; `R*(16) = 5/137`, `R*(32) = 31/607`. | Non-vacuous | **Strong** | `Std` | Pure closed-form algebraic specialization of `Rstar`; exact rational verification of NVFP4/MXFP4 constants. |
| 7 | W1 | `H2.H2_Claim1` | P3 | THM-H2 | For all `b ≥ 2` and every `IsNearestE2M1 q`: `blockRelMSE q v ≤ R*(b)` for all `v ≠ 0`, attained at `(6,5,…,5)` (`b ≤ 23`) and `(6,1/4,…,1/4)` (`b ≥ 24`). | Non-vacuous (`v ≠ 0` ensures `‖v‖² > 0`) | **Strong (Model-Scoped)** | `Std` | Brilliant tie-agnostic attainment (`5` and `1/4` are exact midpoints); assumes exact real scale `s = amax/6` (not FP8 E4M3/E8M0 scale; hardware scale rounding covered in `Q1`). |
| 8 | W1 | `H2.H2_Claim2b` | P3 | THM-H2 | For `n = 2^(m₁+m₂)` (`m₂ ≥ 1`), every `IsNearestE2M1 q`, and every sign `d ∈ {±1}^n`, `rhtRelMSE` of `x = e₀ + e₁/11` is identically `1/61`. | Non-vacuous (`m₂ ≥ 1 ⇒ n ≥ 2 ⇒ ‖x‖² = 122/121 > 0`) | **Strong (Model-Scoped)** | `Std` | End-to-end `Tᵀ Q(T x)` proof over every sign vector `d` and every tie rule; same exact-scale `s = amax/6` scope as #7. |
| 9 | W1 | `H2.H2_Claim3a` | P3 | THM-H2 | Exact Sylvester Kronecker factorization `H_{2^(m₁+m₂)} = H_{2^m₁} ⊗ H_{2^m₂}` and exact uniform sign-average MSE reduction to single-block `H_b z(d)`. | Non-vacuous (`x ≠ 0`; works even at `m₂ = 0`) | **Strong (Model-Scoped)** | `Std` | Genuine combinatorial Kronecker + bijection proof over `2^n` Rademacher sign vectors; exact-scale block model. |
| 10 | W1 | `G3.G3_Claim5_DoubleBufferingRefutation` | P1 | THM-G3 | On `[2,1,2]` (`M=6`): `k=3` achieves makespan `7` (Variant V & F), while every feasible `k=2` contiguous partition has makespan `≥ 8`. | Non-vacuous (all partitions exhaustively checked) | **Strong** | `Constr` | Choice-free constructive proof via proven-complete enumerator `allContigPartitions` + kernel `decide`. Concrete finite refutation (as claimed). |
| 11 | W1 | `G3.G3_Claim1_NonFifoRefutation` | P1 | THM-G3 | Scaled `×8` on `[2,1,1,1]`: every feasible FIFO partition has makespan `≥ 78`, while explicit non-FIFO Variant V schedule achieves `74`. | Non-vacuous | **Strong (Model-Scoped)** | `Std` | `IsFeasibleNonFifoV` models out-of-order freeing at `S.W i` (variable-slot pool, matching `THM-G3` §1 & §3.1; note distinction vs strict single-tail circular ring buffer). |
| 12 | W1 | `G3.G3_Claim7_UnimodalityRefutation` | P1 | THM-G3 | Scaled `×2` on `[1,1,1,1,1]`: non-unimodal `[[1,1],[1],[1,1]]` uniquely achieves `≤ 28` (`28`), every unimodal partition has makespan `≥ 29`. | Non-vacuous | **Strong** | `Constr` | Choice-free constructive refutation over all 16 contiguous partitions. Rock-solid. |
| 13 | W1 | `G3.G3_Claim3_BarrierDecomp` | P1 | THM-G3 | For any `K ≥ 1`, `γ, ω : Fin K → ℝ`, `l i ≤ i`: `∃ D : ℝ` (`barrierPathGW = ↑D`) with `C_max(θ) = max(C_0, θ + D)`, monotonicity, and exact `t_q` slack iff. | Non-vacuous (`1 ≤ K` forces `barrierPathGW ≠ ⊥`) | **Strong** | `Std` | Super clean tropical (`WithBot ℝ`) longest-path theorem; holds for all real durations without sign restrictions. |
| 14 | W1 | `B9.B9_H100PromDominance` | P3 | THM-B9 | For `K ≥ 20`: `h100PromReal K ≤ rnTreeReal K`; exact exception set `{1..10, 17, 18, 19}` for `K ≥ 1`; exact table checks at `K ∈ {128, 1024, 8192, 32768}`. | Non-vacuous (`K ≥ 1` avoids `Nat` `-1` underflow) | **Partial/Algebraic** | `Std` | Pure closed-form arithmetic comparison on index formulas (matches `THM-B9` §2 table identically); does not itself link to floating-point error (relies on Wave 2 `P3`). |
| 15 | W1 | `A1.A1_PropB_Sterbenz` | P5 | THM-A1 | 3-term algebraic identity, Sterbenz cancellation identity, tight bound `propBTightCoeff` for `k > 0, u ≥ 0, u32 ≥ 0`, exact attainment at `(-u,u,-u,u+u32)`, and `C_ms(21,2^-8) < C_tight(21,2^-8,0)`. | Non-vacuous | **Strong (Model-Scoped)** | `Std` | High-value errata theorem (+2.4702% gap!). Assumes abstract multiplicative rounding model (`a - p1` exact); not formally glued to `P5_SterbenzExact`. Subsumes #34 (`P5_PropB_TightBound`). |
| 16 | W2 | `P1.P1_HalvingLemma` | P1 | THM-G2 | For `1 ≤ w ≤ r` in `ℕ`: `r % w ≤ (r - 1) / 2` and `(r % w) + 1 ≤ (r + 1) / 2`. | Non-vacuous (`r ≥ 1` avoids `-1` underflow) | **Strong** | `Std` | Clean foundational arithmetic lemma. |
| 17 | W2 | `P1.P1_RunSweepEquiv` | P1 | THM-G2 | For `1 ≤ w ≤ C`, `∀ r ∈ bins, r ≤ C`: `refRun C w n bins = sweepRun C w n bins`. | Non-vacuous | **Strong** | `Std` | Genuine bit-exact equivalence between item-by-item BFD and ascending-`(res, idx)` bin sweep for a single run. See #19 for missing bridge to `isRunAll`. |
| 18 | W2 | `P1.P1_RecordBound` | P1 | THM-G2 | On any valid strictly decreasing run sequence (`1 ≤ C`): `T ≤ N`, `T ≤ D(D+1)`, `T ≤ D(2⌊log₂(C+1)⌋ + 2)` for `isRunAll`. | Non-vacuous | **Strong** | `Std` | Deep 1,327-line combinatorial proof bounding `IS-BFD` emitted record count. Rock-solid. |
| 19 | W2 | `P1.P1_PhaseSplitEquiv` | P1 | THM-G4 | On any valid strictly decreasing run sequence (`1 ≤ C`): `(psRunAll C runs 0 ⟨0,[],[]⟩).1 = (isRunAll C runs 0 ⟨0,[]⟩).1`. | Non-vacuous | **Partial/Algebraic** | `Std` | **Bridge gap:** Proves `PS-BFD = IS-BFD`, and #17 proves `REF-BFD = sweepRun`, but the middle step `expandRecords (isRunAll …).1 = refRunAll …` is **unproved** (`expandRecords` is defined on L67 and unused in all specs!). |
| 20 | W2 | `P2.P2_ForwardMonoidIdentities` | P2 | THM-D1 | For `M ≥ 1` (`[NeZero M]`), `x, y : Fin M → ℝ`, `α, κ : ℝ`: exact 1-pass additive sum identities for KL, Jeffreys, `α`-affinity, and `e^{-κ H(p)} KL(p‖q)`. | Non-vacuous (`[NeZero M] ⇒ Z > 0`) | **Strong** | `Std` | Exact real-arithmetic identities with zero edge-case flaws. |
| 21 | W2 | `P2.P2_JSDNonNegativeTwoPass` | P2 | THM-D1 | For `0 < λ < 1`, `[NeZero M]`: `φ(t) ≥ 0`, exact termwise non-negative Bregman decompositions of `KL(p‖m)` and `KL(q‖m)`. | Non-vacuous (`0 < λ < 1 ⇒ m > 0`) | **Strong** | `Std` | Clean, exact, non-vacuous. |
| 22 | W2 | `P2.P2_JSDShiftStationarity` | P2 | THM-D1 | For `0 < λ < 1`, `[NeZero M]`: `J(s) = JSD_λ`, `J'(s) = 0`, `-1/4 ≤ J''(s') < 0`, and `0 ≤ JSD_λ - J(s') ≤ (s' - s)² / 8`. | Non-vacuous (`J'' < 0` prevents non-diff `deriv = 0` cheat) | **Strong** | `Std` | Genuine global calculus + Taylor stability bound on `shiftedJ`. |
| 23 | W2 | `P2.P2_JSDRationalLinearIndependence` | P2 | THM-D1 | For `0 < λ < 1`, `a < b`, injective `s : Fin K → ℝ`: vanishing `∑ c_t (logMix(d + s_t) - logMix(d1 + s_t)) = 0` on `(a, b)` forces `c = 0`. | Non-vacuous | **Strong** | `Std` | Genuine analytic linear-independence core (note: proves the analytic engine, not the streaming communication protocol wrapper, which is in `Q4`). |
| 24 | W2 | `P2.P2_PilotIdentity` | P2 | THM-D1 | For `[NeZero M]`, `c : ℝ`: `∑ p_i φ(y_i - x_i + c) = KL(p‖q) + φ(c - s) ≥ KL(p‖q)`. | Non-vacuous | **Strong** | `Std` | Minor docstring gap: docstring adds "with equality iff `c = s`", which is omitted from the formal conjunct (immediate corollary). |
| 25 | W2 | `P3.P3_ProfileConstants` | P3 | THM-B9 | Exact rational evaluations `Δ(4,0) = 8u`, `Δ(8,1) = 9u`, `Δ(16,2) = (19/2)u`. | Non-vacuous | **Strong** | `Std` | Exact rational check of V100/A100/H100 constants. |
| 26 | W2 | `P3.P3_Lemma1_OneBlock` | P3 | THM-B9 | For `N ≥ 1`, `ValidBlockAddends N E addends`: `\|X - d\| ≤ Δ(N,neab) A`, and if all addends `≥ 0`, `(1 - Δ) X ≤ d ≤ X`. | Non-vacuous (`[1]` satisfies `ValidBlockAddends`) | **Strong (Model-Scoped)** | `Std` | Bit-faithful sign-magnitude truncating block-FMA model in `ℚ`! Explicitly scoped to normal-operand regime (omits subnormal/FTZ `η = 5·2⁻¹⁴⁹` and overflow). |
| 27 | W2 | `P3.P3_Thm2_ChainBound` | P3 | THM-B9 | For `0 ≤ Δ < 1`, `cHat 0 = 0`, blockwise recurrence: `((1+Δ)^B - 1) ∑ R_b`, Higham `BΔ/(1-BΔ)` (`BΔ < 1`), and nonnegative `(1-Δ)^B ∑ P_b ≤ cHat_B ≤ ∑ P_b`. | Non-vacuous | **Strong** | `Std` | **Forensic note:** `Δ < 1` was added at Dec 9 06:54 after original frozen spec (in `fable_frozen_sha256.txt`) was formally refuted at `B=2, Δ=3`. Soundness repair, not weakening. |
| 28 | W2 | `P3.P3_LemmaT_PromotedIndex` | P3 | THM-B9 | For `Δ, u ≥ 0`, `T ≥ 1`, `θ = B_t Δ + (T-1)u < 1`: `(1+Δ)^{B_t}(1+u)^{T-1} - 1 ≤ θ / (1 - θ)`. | Non-vacuous (`T ≥ 1` avoids `-1` underflow; `θ < 1` avoids `/0`) | **Strong** | `Std` | Clean Higham-style product-to-fraction bound underlying promoted 128-tile certificates. |
| 29 | W2 | `P4.P4_KKTGlobalOptimality` | P4 | THM-B1 | Weak-duality KKT global optimality certificate for the noise-penalized odd-polynomial LSIP (`t' ≤ t` for all feasible `(c', δ', t')`). | Non-vacuous (realized at stall point `c=(1,0,…), lam=[1], mu=[ρ]`) | **Strong** | `Std` | Clean, exact semi-infinite weak duality certificate for arbitrary degree `q` and active sets. |
| 30 | W2 | `P4.P4_StandardStallAndHorizon` | P4 | THM-B1 | Stall sufficiency (`∀ j ≥ 1, g_j ≤ υ w_j ⇒ t ≤ ρ`), stall necessity (`∃ j ≥ 1, g_j > υ w_j ⇒ ∃ t > ρ`), cubic window `(ρ₋, ρ₊)` & `1/ρ₋`, total collapse (`4υw₁ ≥ 1 ⇒ t ≤ ρ`). | Non-vacuous | **Strong** | `Std` | Genuine if-and-only-if stall characterization + collapse theorem. Minor docstring nit: trivial attainment `c=(1,0,…)` mentioned in docstring, omitted from conjunct 1. |
| 31 | W2 | `P4.P4_CentredQuadraticFloor` | P4 | THM-B1 | Scalar bounds on `p(x) = (3/2)x - (1/2)x^3`, `δR = υ u' r / 2`, `rR = (a - δR)/(1 + δR)`, proving `1 - rR(4υ²) ≤ 4υ²` for `0 < υ ≤ 1/64`. | Non-vacuous | **Partial/Algebraic** | `Std` | Proves pure scalar algebraic floor closure (`O(υ²)`); does **not** formalize matrix singular values or prove the matrix rounding error yields `δR`. |
| 32 | W2 | `P5.P5_HiLoImpossibility` | P5 | THM-A1 | For every `b0 > 0` and `g ∈ 𝔽_8`, `∃ a ∈ 𝔽_24 ∩ [1, 2)` such that `∀ p1 ∈ 𝔽_8`, `\|p1 g - a b0\| > 2^{-9} (a b0)`. | Non-vacuous | **Strong (Model-Scoped)** | `Std` | Stronger than manuscript (works for any real `b0 > 0`, not only `𝔽_24`). Unbounded-exponent dyadic lattice `𝔽_p`. |
| 33 | W2 | `P5.P5_SterbenzExact` | P5 | THM-A1 | For all `p ≥ 1` and `x, y ∈ 𝔽_p` with `0 < y` and `y/2 ≤ x ≤ 2y`, exact difference `x - y ∈ 𝔽_p`. | Non-vacuous | **Strong (Model-Scoped)** | `Std` | Clean textbook Sterbenz lemma over unbounded-exponent `𝔽_p`; not formally composed with #15/#34. |
| 34 | W2 | `P5.P5_PropB_TightBound` | P5 | THM-A1 | 3-term identity, tight bound `Ctight`, and exact attainment at `(-u,u,-u,u+u32)` for `k ≥ 2, u > 0, u32 ≥ 0, a > 0, b > 0`. | Non-vacuous | **Duplicate** | `Std` | **STRICTLY SUBSUMED BY #15 (`A1_PropB_Sterbenz`)!** Narrower domain (`k ≥ 2, u > 0, a,b > 0` vs `k > 0, u ≥ 0, a,b ≥ 0`) and drops two of #15's five clauses. |
| 35 | W3 | `Q1.Q1_BlockScaleRoundingClassification` | P3 | THM-C2 | Exact `(1,8,7)` RNE classification over all `k ∈ [128,255]`, `e, t : ℤ`: power-of-2 exact, 3-type residual & `≤ 1/261` attained at `k=174`, counts `85` inexact / `42` ties, `4 ∣ k` exact immunity. | Non-vacuous | **Strong (Model-Scoped)** | `Std` | Exhaustive over all 128 significands and all integer exponents `e, t`. Unbounded-exponent `IsRNE8Pos` (normal regime). Note: `InDyadic` in file is unused. |
| 36 | W3 | `Q1.Q1_VoronoiMidpointTieFlip` | P3 | THM-C2 | Exact Voronoi cell iff for `IsRNE8Pos` (incl. `U/4` at `k=128`), universal arbitrary-small-`ε` full-ULP tie-flip (`> 2^{-8} w`) across all 42 ties, concrete `w=387/256, δ=-2^{-24}` witness. | Non-vacuous (`Ulp8Pos` holds for all `w > 0`; Voronoi partition implies functionality of `IsRNE8Pos`) | **Strong (Model-Scoped)** | `Std` | Crown-jewel floating-point theorem; handles subtle binade-boundary `hMinus = U/4` exactly. Unbounded-exponent normal regime. |
| 37 | W3 | `Q1.Q1_ThinBilinearContractionOptimality` | P3 | THM-C2 | 4-cycle harmonic FLOP identity & `s ≤ dM/(d+M)` optimality, crossover dominance `costF < costM`, per-bucket hybrid zero-regression `∑ min ≤ min ∑`. | Non-vacuous (all denominators strictly positive) | **Partial/Algebraic** | `Std` | Pure algebraic FLOP-cost model inequalities; does not verify that a tensor contraction kernel executes those exact FLOP counts. |
| 38 | W3 | `Q2.Q2_GatedReweightingPotential` | P6 | THM-E3 | Exact `E[uLOO] = gradJ` & `E[uGated]` bias (`G ≥ 2`), `replayPotential` derivatives (`≥ 1`, `≤ 0`), 3-outcome graded sign reversal `< -5‖gradJ‖²`, `b/G` suboptimality bound. | Non-vacuous (`∑ p = 1 ⇒ Ω ≥ 1`; `deriv ≥ 1` prevents non-diff cheat; concrete `s` verified zero-mean) | **Strong** | `Std` | Abstract zero-mean score `s` (not tied to `fderiv log p`, unlike `E9`). Clause 3 uses the closed-form `eu` formula proved equal to `E[uGated]` in Clause 1. |
| 39 | W3 | `Q2.Q2_CovarianceGateReversal` | P6 | THM-E3 | General `ℓ₂` detachment bound `≤ √2 m M / G`, exact 256-tuple `G=4` top-1 cov-gate reversal `< -10‖gradJ‖²` at `(9/10, 51/100, 49/100)`, flat-payoff entropy-raising drift. | Non-vacuous | **Strong** | `Std` | Completely exact 256-tuple kernel-checked expectation (`leanchecker` took 32.3 s verifying the proof term!). Uses positive-multiple normalized cov score (exact argmax equivalence for `p0 = 9/10 > 1/2`). |
| 40 | W3 | `Q2.Q2_TruncationFrontierAndGuardImpossibility` | P6 | THM-E3 | Exact 2-branch Scarf/Lo variance frontier `scarfBound c V` with 2-point attainment for all `c > 1, V ≥ 0`, plus universal `(σ2_max, c, η, δ, N)` log-var & `N`-draw guard impossibility. | Non-vacuous | **Strong** | `Std` | One of the strongest theorems in the entire suite! Finite-support `Fin n` (standard for Scarf 2-point extremals); fully universal constructive adversary in Clause 2. |
| 41 | W3 | `Q3.Q3_BLUPExactUnbiasednessAndRiskDecomposition` | P6 | THM-E11 | BLUP weight normalization/boundaries/strict interior ordering, algebraic decomposition `stratumRisk - stratumRiskLOO = Δ_target + Δ_var + Δ_pair`, strict excess `> 0` when `V = Vbar, σ2 = σbar2` (`G ≥ 3`). | Non-vacuous (`G ≥ 2` ensures `G-1 ≥ 1`, `G-2 ≥ 0`) | **Partial/Algebraic** | `Std` | Two caveats: (1) Misnomer — unbiasedness is in #43, not here; (2) Operates on abstract closed-form `stratumRisk` without deriving it from `E[‖û - ∇J‖²]` for general `G`. |
| 42 | W3 | `Q3.Q3_UniformShrinkageImpossibility` | P6 | THM-E11 | Universal strict excess on `symTreeDepth1Risk G` for all `G ≥ 3, k ≥ 0`; exact 64-tuple `G=3` difference match; Cauchy-Schwarz `\|b*-V\| ≤ σ_Q CV_e`; opposite-side target amplification. | Non-vacuous | **Partial/Algebraic** | `Std` | Ground-truth probabilistic MSE is formally matched only at `G = 3` (difference equality; our Python check confirmed exact value match `diff = 0`). General `G ≥ 4` relies on paper derivation of `stratumRisk`. |
| 43 | W3 | `Q3.Q3_RadixFutureLeakageBias` | P6 | THM-E11 | Exact unbiasedness of any prefix-and-`τ_{-g}`-measurable baseline on 2-step binary tree for all `G ≥ 2`, plus `G = 3` witness where branch-dependent `bStruct` gives `-7/54 ≠ -1/9` (`bias = -1/54`). | Non-vacuous | **Strong** | `Std` | Formal spec L214 is actually *stronger* than docstring L199 (allows dependence on `(τ g).1`!). Exact `64`-tuple witness is rock-solid. |
| 44 | W3 | `Q4.Q4_UniversalTwoRoundFDivergence` | P2 | THM-D3 | Universal 2-round `2+2`-scalar shard decomposition of `fDiv` value and ALL `x_j`/`y_j` coordinate `HasDerivAt` gradients (`[NeZero M]`), plus associative commutative `MaxShiftState` monoid. | Non-vacuous (`[NeZero M] ⇒ Z > 0, r_i > 0, P ≥ 1`) | **Strong** | `Std` | Uses `HasDerivAt` (proves differentiability AND exact derivative!). Monoid laws proved over exact `ℝ` (FP associativity is approximate). |
| 45 | W3 | `Q4.Q4_AbelsonAndMultiRoundRankLowerBound` | P2 | THM-D3 | Matrix rank bounds: `(DA_sᵀ Φ_st DA_t).rank ≤ k`, stacked `S.rank ≤ k`, multi-round `(G_β (C J_stack)).rank ≤ ∑ m_r`, round-1 kernel restriction `≤ ∑_{r≠0} m_r`. | Non-vacuous | **Partial/Algebraic** | `Std` | **Major abstraction boundary:** Pure linear-algebra factorization-to-rank bounds. Does **not** formalize smooth sharded protocols or differentiate them via chain rule to derive the factored mixed Hessian. |
| 46 | W3 | `Q4.Q4_PointwiseRankFourAndStackedSeparation` | P2 | THM-D3 | `(R_sᵀ Y_t + E_sᵀ R_t).rank ≤ 4`; `HasDerivAt` for `jsdG`/`jsdGp` & 4-function linear independence; for every `n`, injective `d : Fin n → ℝ`, linear indep of `jsdH(d_i - s)` & `∃ s` with `rank = n`. | Non-vacuous | **Partial/Algebraic** | `Std` | Clauses 2–3 contain genuine calculus & analytic full-rank `n×n` matrix construction, but Clause 1 is a bare sum of two rank-2 matrices and the bridge from `fDiv` second mixed partials to `R_sᵀ Y_t + E_sᵀ R_t` / `jsdH` is unformalized. |
| 47 | W3 | `Q5.Q5_OptimalCenteredShiftRatio` | P4 | THM-B2 | Square identity & unique global max `φ* = √2 - 1`; finite-`α` unique max `G*` (`0 < α ≤ 1/2`); monotonicity of `shiftedSegRatio` when `α(Geff-1) < 1`; abstract greedy optimality for monotone `T` on state-independent `A`. | Non-vacuous | **Strong (Uncomposed)** | `Std` | Clauses 1–4 are each clean and non-vacuous, but Clauses 3 and 4 are **not composed** (Clause 3's monotonicity precondition depends on `(r1, μ)`, whereas Clause 4 assumes state-independent `A : ℝ → Prop`). |
| 48 | W3 | `Q5.Q5_CommutantLowerBound` | P4 | THM-B2 | `2×2` symmetric circulant algebra & Hadamard diagonalization; universal bound `≥ 214279/4194304 > 0.05 > 0.84·2⁻⁸·15` over ALL `x, y ∈ 𝔽_8` at `(7/4, 49/32)` (`κ=15`), attained at `(133/64, -152/64)`. | Non-vacuous | **Strong (Model-Scoped)** | `Std` | Impressive universal bound over the entire infinite unbounded-exponent dyadic lattice `𝔽_8 × 𝔽_8` (within the `2×2` symmetric circulant commutant of `A`). |
| 49 | W3 | `Q5.Q5_GramPerturbationAndCertifiability` | P4 | THM-B2 | Scalar Gram lower bound `x/(1+x)` with attainment; optimal centering halves spread; genuine `Matrix (Fin m) (Fin m) ℝ` two-sided certifiability threshold `β < 1` (sufficiency + rank-1 singularity necessity); Tikhonov shift rescue. | Non-vacuous (`v ≠ 0 ⇒ m ≥ 1, ‖v‖ > 0`) | **Strong** | `Std` | Clause 3 is a genuine full matrix-level sufficiency + adversarial rank-1 perturbation theorem; Clauses 1, 2, 4 are clean scalar spectral theorems. |

---

## 5. Strongest Formal-Methods Talking Points (Publication-Ready)

1. **Formalization Found Real Mathematical Bugs Twice (Not Just Rubber-Stamping):**
   - **Manuscript Errata (`THM-A1 §8.6 Prop B`):** Formal proof construction uncovered an omitted higher-order factor in the paper's simplified display coefficient (`1037/1,441,792` vs. exact tight bound `69,639,609/94,489,280,512`, **+2.4702%** excess), proved exact attainment at `(-u, +u, -u, +(u+u32))`, and proved that minimizing the exact bound shifts the integer optimum `k* = 22 → 21` (validating the operating point `k=21`).
   - **Spec Soundness Catch (`THM-B9` / `P3_Thm2_ChainBound`):** When the initial Wave 2 spec omitted `Δ < 1` from its docstring, the prover formally refuted the frozen spec (`B=2, Δ=3`) in the Lean kernel rather than weakening or cheating, forcing a clean, cryptographically auditable one-hypothesis repair.
2. **External Kernel & Zero-TCB Verification:**
   - **1,636 / 1,636** declarations across all **36/36** substantive modules pass Lean's standalone C++ kernel checker `leanchecker` with exit code `0`.
   - Zero `native_decide`, zero `sorryAx`, zero `opaque`, zero custom axioms, and `autoImplicit = false` enforced globally; 47/49 proofs use only `[propext, Classical.choice, Quot.sound]` and 2/49 (`G3` combinatorial refutations) are fully constructive over `[propext, Quot.sound]`.
3. **Genuine Deep Math (Not Toy Arithmetic):**
   - Highlights include Banach-space Fréchet derivatives + Schwarz symmetry (`E9`), exact IEEE `(1,8,7)` RNE Voronoi cells with asymmetric `U/4` power-of-two boundary + 42-tie full-ULP perturbation refutations (`Q1`), exact Scarf/Lo extremal variance frontier + universal finite-sample staleness-guard impossibility (`Q2`), universal lower bounds over the entire infinite dyadic lattice `𝔽_8 × 𝔽_8` (`Q5`), bit-faithful rational truncating block-FMA hardware modeling (`P3`), exact tie-agnostic RHT/E2M1 worst-case MSE & Sylvester Kronecker reduction (`H2`), and universal 2-round `f`-divergence coordinatewise `HasDerivAt` gradients (`Q4`).
4. **Honest Discipline on Scope & Count:**
   - Papers should cite **48 distinct Lean-certified theorems** (49 declarations in `halo_lean_unified`, noting `P5_PropB_TightBound` is subsumed by `A1_PropB_Sterbenz`), explicitly distinguish end-to-end mechanized theorems from algebra/linear-algebra core lemmas (`P1` interval-compression bridge, `Q4` protocol-to-Hessian chain rule, `Q3` `G ≥ 4` closed-form risk derivation, `P4` matrix-to-scalar floor reduction), and fix the 4 stale `vault_source_file` filenames in `certificates.json` before release.

---

## 6. Saved Audit Artifacts

All read-only audit logs and standalone verification scripts are archived under `/home/ubuntu/.gemini/antigravity-cli/brain/428ec3bb-c203-4b40-bd5c-82b526d49757/scratch/math_audit/lean_audit/`:
- `REPORT.md` (this report)
- `verify_all_output.log`, `mtimes_before.txt`, `mtimes_after.txt`
- `leanchecker_root.log`, `leanchecker_all_modules.log`
- `independent_axiom_audit.lean`, `independent_axiom_audit.log`
- `inspect_root_olean.lean`, `inspect_root_olean.log`
- `fable_sha256_check.log`, `tier2_sha256_check.log`, `lineage_and_hygiene_scan.log`
