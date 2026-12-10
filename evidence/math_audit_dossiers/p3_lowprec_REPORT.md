# Paper P3 Deep Forensic Audit Report: Low-Precision Tensor Cores, Block-FP4 Quantization, BF16 Tie-Point Perturbations & Keyed Stochastic Rounding

**Scope:** All 13 Lean 4.36 theorems for Paper P3 (`THM-H2`, `THM-B9` / `P3`, `THM-C2` / `Q1`), Vault Families C, H, B9, and I3 (`THM-C1, C2, C5, C6, C7, C8`, `THM-H2, H5, H7, H10`, `THM-B9`, `THM-I3`, plus `KILL-B9`, `KILL-C1..C8`, `KILL-H2-1..5`, `KILL-H5-1..6`, `KILL-H7-*`, `KILL-H10-1..3`, `KILL-H11-*`, `KILL-I3-1..4`), `arXiv:2610.41073` (Fair Cast), and `M8-Fast` (`m8_fast_h10_keyed_sr.py`).

**Safety Guarantee:** `/home/ubuntu/halo-scratch/` and `/home/ubuntu/projects/` were treated strictly **read-only**. All scratch scripts, JSON outputs, logs, and this report reside in `/home/ubuntu/.gemini/antigravity-cli/brain/428ec3bb-c203-4b40-bd5c-82b526d49757/scratch/math_audit/p3_lowprec/`.

---

## 1. Executive Verdict & High-Impact Forensic Catches

All **13 Lean 4.36 theorems** targeting Paper P3 (2,542 lines across 10 files, `0` forbidden tokens, `49/49` unified `SPEC PASS` & `AUDIT PASS` over standard axioms `{propext, Classical.choice, Quot.sound}`) are **mathematically sound and independently verified bit-for-bit**. Across the **14 existing verification test suites** (vault + M8-Fast), **405 tests pass** (plus 1 documented strict `xfail`) with **0 mathematical failures**.

However, our obsessive bit-level audit surfaced **5 critical subtleties / attribution errors / portability defects** that MUST be handled cleanly in Paper P3 and any downstream claims:

| # | Severity | Finding | Primary-Source Evidence |
|---|---|---|---|
| **F1** | **CRITICAL (Attribution / Domain Mismatch)** | **`Q1_VoronoiMidpointTieFlip` ("42 tie-points broken by a `2⁻²⁴` nudge") refutes `THM-C2` (`KILL-C2` C2-K4), NOT `arXiv:2610.41073` as stated!** `arXiv:2610.41073` (Fair Cast, Gao & Gao, Oct 29 2026) NEVER claimed `"|δ| < 2⁻⁹ |w|"` and NEVER studied E2M1 block-dequantized weights (`s · c`). Rather, `arXiv:2610.41073` §3 studies **on-grid BF16 weights** (`w ∈ 𝔽_8`) and writes `|Δ| < u(w)/2 ≈ |w|/256` (`2⁻⁸|w|`). On the BF16 lattice (`w ∈ 𝔽_8`, normal), `|δ| < 2⁻⁹ |w|` actually **HOLDS 100% (`0/256` violations)**! The attribution to `arXiv:2610.41073` was introduced ONLY in `gold_exp3_tier2_lean.json:112` (and already removed in `certificates.json:856`). Conversely, `arXiv:2610.41073`'s OWN loose formula `|Δ| < |w|/256` fails on **127/128** upward and **128/128** downward significands, and its `|Δ| < u(w)/2` fails downward at every power-of-two binade edge `k = 128` (`w = ±2^e`, true `h₋ = u(w)/4 = 2⁻⁹|w|`). | `bf16discard.txt:76-78,158-168`; `THM-C2:690-704`; `KILL-C2:13`; `Q1_QuantizedTieFlip.lean:16-134`; `gold_exp3_tier2_lean.json:112`; `certificates.json:856`; `res_q1_bf16_ties.json` |
| **F2** | **HIGH (Real vs IEEE-754 Binary32 Double-Rounding Witness Trap)** | **In `Q1_VoronoiMidpointTieFlip_Spec` clause 3, the concrete witness `w = 387/256, δ = -2⁻²⁴` flips in EXACT real arithmetic (`IsRNE8Pos`), but DOES NOT FLIP in real IEEE-754 `float32` addition OR in PyTorch `float64 → bfloat16`!** At `w = 387/256 = 0x3FC18000`, `ulp32(w) = 2⁻²³` and `LSB(w) = 0` (even), so `fl32(w - 2⁻²⁴)` is an exact binary32 tie that rounds BACK to `w` (and `torch.tensor([387/256 - 2**-24], dtype=float64).to(torch.bfloat16)` double-rounds via `float32` back to `388/256`!). Across ALL 42 ties, exact `-σ·2^(e_w-24)` yields **`0/42` flips in binary32**, whereas any nudge just above half-ULP32 (e.g., `-(2⁻²⁴ + 2⁻⁴⁰)`, STILL strictly `< 2⁻²⁴|w|` since `w > 2^e_w` for all 42 ties!) or `-2⁻²³` flips **`42/42` ties** in binary32 and PyTorch! | `Q1_QuantizedTieFlip.lean:128-133`; `res_q1_bf16_ties.json` (`q1_2_tie_flip_subtlety`); `KILL-H7-midpoint-double-rounding.md` |
| **F3** | **MEDIUM (Metadata Broken File Paths)** | In `halo_lean_unified/certificates.json`, `vault_source_file` has **two nonexistent filenames**: `THM-H2-block-e2m1-rht-mse.md` (actual: `THM-H2-hadamard-e2m1-block-quantization.md`) and `THM-B9-truncating-block-fma-bounds.md` (actual: `THM-B9-truncating-accumulator-certificates.md`). | `certificates.json:161,357,599` |
| **F4** | **MEDIUM (C7 Test Portability Defect)** | `verify/test_thm_c7_small_bucket_e2m1_adjoint.py:19` hardcodes `ROOT = "/workspace/claude-work"`, causing **10 `PermissionError` failures + 4 skips** off-container. Relocating `ROOT` (read-only scratch copy) yields **31/31 PASS** in 2.71s. | `test_thm_c7_small_bucket_e2m1_adjoint.py:19-38`; `pytest_c7_relocated.log` |
| **F5** | **INSIGHT (Hardware Unnormalized Exponents & Hopper FP8 14-bit Mantissa)** | (a) Real NVIDIA BFMA uses **unnormalized** product exponents `e_a + e_b` (`≤ binExp(p)`), differing from Lean `P3_TruncatingAccum`'s normalized `binExp` on `17–28%` of blocks with `s_a s_b ∈ [2, 4)`, yet always strictly **reducing** error (`max err/Δ`: `0.198` vs `0.276` on H100), so Lean's `Δ(N, neab)` is conservatively sound on silicon. (b) On **Hopper FP8** (`F = 13`, 14-bit mantissa / 22-bit internal accumulator), per-block `Δ_FP8 = N·2⁻¹³` is **`3,449×` (`N=16`) to `6,899×` (`N=32`) worse** than H100 BF16 (`9.5 u32`): at `K = 32,768`, whole-K chained Hopper FP8 loses **`-33.51%`** of Gaussian sum-of-squares energy (`100%` of `[1, 2⁻⁷, ...]` tail!), while DeepSeek-V3's 128-tile CUDA-core promotion cuts that **`519×`** to **`-0.0645%`** (`0.39%` tail loss). | `res_b9_p3_truncating.json`; `P3_TruncatingAccum.lean:54-58`; `tc_formats.py:8-12` |

---

## 2. Lean 4.36 Primary-Source Audit (Paper P3: 13/13 Theorems)

Static hygiene check across all 10 Paper P3 Lean files (`2,542` lines): **`0` forbidden tokens** (`sorry`, `admit`, `axiom`, `unsafe`, `partial`, `implemented_by`, `native_decide`, `ofReduceBool`, `trustCompiler`, `sorryAx`). All 13 declarations match their frozen `_Spec` via `Meta.isDefEq` and kernel `example : Spec := Proof` in `HaloUnified/Audit/CheckSpecs.lean` using only `{propext, Classical.choice, Quot.sound}`.

| Wave | Module | Theorem | Exact Statement Audited | Subtlety / Scope Notes |
|---|---|---|---|---|
| W1 | `Wave1/*/H2.lean` | `H2_NearestGridInhabited` | `rnE2M1` satisfies tie-agnostic `IsNearestE2M1` on 15-point E2M1 grid | Proves non-vacuity of `IsNearestE2M1`. |
| W1 | `Wave1/*/H2.lean` | `H2_PhaseTransition` | `b ≤ 23 ↔ 24(b-1) ≤ 540 ↔` `t=5` branch dominates `t=1/4`; `R*(16) = 5/137`, `R*(32) = 31/607` | Exact rational crossover between NVFP4 (`b=16`, `3.6496%`) and MXFP4 (`b=32`, `5.1071%`). |
| W1 | `Wave1/*/H2.lean` | `H2_Claim1` | For all `b ≥ 2`, tie-agnostic `q`, `v ≠ 0`: `blockRelMSE q v ≤ R*(b)`; attained at `(6,5,...,5)` (`b ≤ 23`) and `(6,1/4,...,1/4)` (`b ≥ 24`) | Exact scale `s = amax/6` (no scale rounding). Dinkelbach proof over 7 cells. |
| W1 | `Wave1/*/H2.lean` | `H2_Claim2b` | For `n = 2^(m₁+m₂)`, `b = 2^m₂ ≥ 2`, EVERY `d ∈ {±1}^n`, `x = e₀ + e₁/11` has `rhtRelMSE = 1/61` | Exact oblivious counterexample against unconditional RHT (`288×` worse than unrotated `1/17568`). |
| W1 | `Wave1/*/H2.lean` | `H2_Claim3a` | `H_{2^(m₁+m₂)} = H_{2^m₁} ⊗ H_{2^m₂}` and uniform average of `rhtRelMSE` equals `E[err(H_b z(d)) / (b‖x‖²)]` | Reduces full-length RHT to `b`-dim residue-class problem (`z_q`). |
| W1 | `Wave1/*/B9.lean` | `B9_H100PromDominance` | `h100PromReal K ≤ rnTreeReal K` for all `K ≥ 20`; exact 13 exceptions `{1..10, 17, 18, 19}`; table at `K=128..32768` | Charges full `9.5u` per partial block; with true partial-block `Δ(k, 2)`, only `{1, 2, 3, 4}` exceed RN! |
| W2 | `Wave2/*/P3_TruncatingAccum.lean` | `P3_ProfileConstants` | `Δ(4,0) = 8u`, `Δ(8,1) = 9u`, `Δ(16,2) = (19/2)u` (`u = 2⁻²⁴`) | Exact rationals matching V100 / A100 / H100-B200. |
| W2 | `Wave2/*/P3_TruncatingAccum.lean` | `P3_Lemma1_OneBlock` | Over `ℚ` (normal regime): `|X - d| ≤ Δ·A`; for `x_i ≥ 0`, `(1 - Δ)X ≤ d ≤ X` | Normal-operand regime (`ValidBlockAddends`, normalized `binExp`, no subnormal/ELIM term `η = 5·2⁻¹⁴⁹`). |
| W2 | `Wave2/*/P3_TruncatingAccum.lean` | `P3_Thm2_ChainBound` | `|ĉ_B - ∑P_b| ≤ ((1+Δ)^B - 1)∑R_b ≤ (BΔ/(1-BΔ))∑R_b`; nonnegative `(1-Δ)^B ∑P_b ≤ ĉ_B ≤ ∑P_b` | Pure rational Higham induction. |
| W2 | `Wave2/*/P3_TruncatingAccum.lean` | `P3_LemmaT_PromotedIndex` | `(1+Δ)^{B_t}(1+u)^{T-1} - 1 ≤ θ/(1-θ)` for `θ = B_t Δ + (T-1)u < 1` | Certifies DeepGEMM / DeepSeek-V3 promoted tile accumulation. |
| W3 | `Wave3/*/Q1_QuantizedTieFlip.lean` | `Q1_BlockScaleRoundingClassification` | Exact RNE8 classification of `s·c` (`k ∈ [128,255]`, E2M1 `c`): pow2 exact, 3-type residual `≤ 1/261` attained at `k=174`, `85` inexact, `42` ties, `4 | k` exact | Unbounded dyadic `𝔽_8` (normal range; excludes subnormals/overflow per `KILL-C2` C2-K12). |
| W3 | `Wave3/*/Q1_QuantizedTieFlip.lean` | `Q1_VoronoiMidpointTieFlip` | Exact closed/open Voronoi cell of `IsRNE8Pos`; universal tie-flip at all 42 ties (`|δ| ≤ εw` ⇒ jump `= U > 2⁻⁸w`); explicit `w = 387/256, δ = -2⁻²⁴` | See **F1** (attribution to `THM-C2` C2-K4, not `arXiv:2610.41073`) and **F2** (`δ = -2⁻²⁴` exact-real vs binary32 tie)! |
| W3 | `Wave3/*/Q1_QuantizedTieFlip.lean` | `Q1_ThinBilinearContractionOptimality` | 4-cycle harmonic FLOP identity (`s ≤ dM/(d+M)` always optimal), dominance vs dense cotangent `6s(d+M) ≤ (15/8)Md`, hybrid `∑ min ≤ min ∑` | Exact algebra (`THM-C2` Lemma 7.2, Cor 7.5, Prop 7.7). |

---

## 3. Existing Verification Suites: Exact Pass / Fail Matrix

Executed read-only (`PYTHONDONTWRITEBYTECODE=1`, `-p no:cacheprovider`, `OMP_NUM_THREADS=1`, Hypothesis database redirected to scratch).

| Suite | Environment | Passed | Failed | Skipped / Xfail | Wall Time | Notes |
|---|---|:---:|:---:|:---:|:---:|---|
| `test_thm_h2_hadamard_e2m1.py` | `halo-cpu-venv` | **11** | 0 | 0 | 2.82s | All exact bounds, quadrature, FWHT, guards pass. |
| `test_thm_b9_truncating_accumulator_certificates.py` | `halo-cpu-venv` | **40** | 0 | 0 | 7.57s | Bit-exact TC model, B1/B2/B5 certificates & kills pass. |
| `test_thm_c2_fused_e2m1_lowrank_contractions.py` | `halo-cpu-venv` | **116** | 0 | 0 | 9.03s | Parts I–III, exhaustive `(1,8,7)` set, C2-K1..K12 pass. |
| `test_thm_h7_shift_equivariant_lowprec.py` | `halo-cpu-venv` + `formal_spine/.venv` site-packages | **55** | 0 | **1 xfail** | 4.11s | Strict xfail is documented default b64 EWS exact-tie flip (`KILL-H7-ews-shift-ties`). |
| `test_thm_h10_keyed_sr.py` | `halo-cpu-venv` | **27** | 0 | 0 | 8.50s | Philox-10 KATs, splitmix1, stats battery, H9 compaction. |
| `test_thm_h5_best_of_k_fp4.py` | `halo-cpu-venv` + `hypothesis` | **24** | 0 | 0 | 2.41s | `TWO_BIT`, IF4 baseline, E4M3 oracle, H5-1..H5-4 pass. |
| `test_thm_c1_packed_gated_bilinear.py` | `halo-cpu-venv` | **12** | 0 | 0 | 3.31s | Packed GU, lean state, subset-sum DP, softcap fix. |
| `test_thm_c5_fused_e2m1_adjoint.py` | `halo-cpu-venv` + `PYTHONPATH=impl` | **25** | 0 | 0 | 1.96s | Prebuilt `libc5.so` bit-identity, regret Thm 2, C5-K1 fix. |
| `test_thm_c6_lean16_saved_state.py` | `halo-cpu-venv` | **13** | 0 | 0 | 11.38s | Lean16 bias-split bounds, C6-K1..K4 tests pass. |
| `test_thm_c7_small_bucket_e2m1_adjoint.py` *(unmodified)* | `halo-cpu-venv` + `hypothesis` | 17 | **10** | 4 skipped | 1.58s | **Portability bug:** line 19 hardcodes `ROOT = "/workspace/claude-work"` (`PermissionError` creating `/workspace/.../libc2fused.so`). |
| `test_thm_c7_small_bucket_e2m1_adjoint.py` *(relocated scratch copy)* | `halo-cpu-venv` + `hypothesis` | **31** | 0 | 0 | 2.71s | **100% PASS** once `ROOT` points to actual snapshot! |
| `test_thm_c8_regime_gated_lean16.py` | `halo-cpu-venv` | **19** | 0 | 0 | 7.93s | `up16` (`1.2525 B_eng`), `auto`, C8-K1..K4 regression pass. |
| `test_thm_i3_fp8_replay_and_fused_norm.py` | `halo-cpu-venv` | **27** | 0 | 0 | 1.62s | Block-128 E4M3 SR zero-drift, scaled-ssq monoid, I3-1..4. |
| `test_m8_fast_h10_keyed_sr.py` | `halo-cpu-venv` | **4** | 0 | 0 | 4.26s | Pure-PyTorch `splitmix1` bit-parity + streaming parity. |
| `test_h10_m8fast_sharding.py` | `halo-cpu-venv` | **1** | 0 | 0 | 2.26s | TP=1/2/4 row/col sharding bit-exact invariance. |
| **TOTAL (relocated C7)** | — | **405** | **0** | **1 xfail** | ~69s | **0 mathematical failures across all 14 suites.** |

---

## 4. Deep Dive: The "42 Tie-Points" & `arXiv:2610.41073` Forensic Analysis

Independent bit-level script: [`verify_q1_bf16_ties_and_arxiv2610.py`](./verify_q1_bf16_ties_and_arxiv2610.py) → [`res_q1_bf16_ties.json`](./res_q1_bf16_ties.json).

### 4.1 Why **42**? Exact Number-Theoretic Derivation
The number **42** is **NOT** "all BF16 rounding tie-points" (BF16 has `128` midpoints per normal binade × `254` normal binades × `2` signs = `65,024` normal midpoints). Instead, **42** is the exact count of **normal BF16 block-scale significands `k ∈ {128, ..., 255}`** whose dequantized product `w = s · c` with any **3-type E2M1 code** (`c ∈ {±3/2, ±3, ±6}`) lands **exactly on a BF16 midpoint tie-point**:
- `s = k · 2^(e-7)` (`128 ≤ k ≤ 255`). For power-of-two codes `c ∈ {±1/2, ±1, ±2, ±4}`, `s · c` shifts only the exponent and is **100% exact** (`0/128` inexact).
- For 3-type codes `|c| = 3 · 2^t`, `|w| = 3k · 2^(e-7+t)` with `3k ∈ [384, 765]`:
  1. **Lower sub-binade `128 ≤ k ≤ 170` (`3k ∈ [384, 510] ⊂ [256, 512)`):** BF16 grid spacing is `2` in these units (even integers).
     - Even `k` (`22` values: `128, 130, ..., 170`): `3k` even ⇒ **exact**.
     - Odd `k` (`21` values: `129, 131, 133, ..., 169`): `3k` odd ⇒ **EXACT BF16 MIDPOINT TIE!**
  2. **Upper sub-binade `171 ≤ k ≤ 255` (`3k ∈ [513, 765] ⊂ (512, 1024)`):** BF16 grid spacing is `4` in these units (multiples of 4).
     - `k ≡ 0 (mod 4)` (`21` values: `172, 176, ..., 252`): `3k ≡ 0 (mod 4)` ⇒ **exact**.
     - `k` odd (`43` values: `171, 173, ..., 255`): `3k ≡ 1` or `3 (mod 4)` ⇒ **quarter-ULP non-tie** (max relative error `1/513` at `k = 171`).
     - `k ≡ 2 (mod 4)` (`21` values: `174, 178, 182, ..., 254`): `3k ≡ 2 (mod 4)` ⇒ **EXACT BF16 MIDPOINT TIE!**
- **Grand partition of all 128 BF16 scale significands:**
  - `43` exact (`22 + 21`; includes all `32` scales with `4 | k`, i.e., **100% immunity for `≤ 6`-bit scales including E4M3**; 7-bit scales fail at all `21` values `k ≡ 2 mod 4, k ≥ 174`, starting at `k = 174`).
  - `43` quarter-ULP non-ties (`k` odd `≥ 171`, refuting `C2-K2`).
  - **`42` exact BF16 midpoint ties (`21 + 21`)!**
  - Total inexact: `85 / 128` significands = `510 / 1920 = 17/64` of all `(k, c)` pairs; sharp worst relative error **`1/261 = 0.0038314... = 0.98084 u`** attained uniquely at **`k = 174`** (`3 × 174 = 522 → 520`). Verified with **`0` mismatches** against both exact `fractions.Fraction` RNE8 and `torch.bfloat16`.

### 4.2 Catching the Attribution Error: `THM-C2` (C2-K4) vs `arXiv:2610.41073` (Fair Cast)
We read the downloaded full text of **`arXiv:2610.41073v1`** (*"bf16 Rounding Silently Discards Most RL Policy Updates: A Hidden Training-Inference Mismatch and an Unbiased One-Line Fix"*, Andrew Gao & William Gao, Stanford, 29 Oct 2026) at `snapshot/scratch/coord-3/wave4/lit/dl/bf16discard.txt`:
- **What `arXiv:2610.41073` actually says (§1 lines 76–78, §3 lines 158–162):**
  > *"bf16 has a 7-bit significand, so the spacing between representable values near `w` is `u(w) = 2^{⌊log₂|w|⌋ - 7} ≈ |w|/128`. Round-to-nearest maps an update `Δ` to zero whenever `|Δ| < u/2 ≈ |w|/256`. Because the fp32 master lies exactly on the bf16 grid at initialization, this condition is operative from the first step."*
- **What our bit-level verification proved across all 128 significands:**
  1. **On the normal BF16 lattice (`w ∈ 𝔽_8`, step 0 of `arXiv:2610.41073`):**
     - `|δ| < 2⁻⁹ |w|` (`|w|/512`) is **100% ABSORBED (`0 / 256` violations)**! (`THM-C2` line 697 itself confirms this!)
     - `arXiv:2610.41073`'s loose approximation `|Δ| < |w|/256` (`2⁻⁸|w|`) **FAILS on `127/128` significands upward** (`k ∈ [129, 255]`, since `u(w)/2 = 2^(e-8) < 2⁻⁸|w|`) and **`128/128` downward** (including `k = 128` where `h₋ = u(w)/4 = |w|/512`).
     - `arXiv:2610.41073`'s exact `u(w)/2` threshold holds upward on `128/128` and downward on `127/128`, failing downward **only at the binade lower edge `k = 128` (`w = ±2^e`)**, e.g. `w = 1.0, Δ = -3/1024` satisfies `|Δ| < u(1)/2 = 1/256` yet rounds to `255/256 ≠ 1.0`.
     - After step 1, `arXiv:2610.41073` Figure 3 explicitly depicts the FP32 master drifting off-grid until it crosses a midpoint and jumps — it is NOT claiming off-grid weights absorb `< 2⁻⁹|w|`.
  2. **Where `"|δ| < 2⁻⁹ |w| is absorbed — broken at all 42 tie-points"` actually comes from:**
     - It is **`KILL-C2` C2-K4** (`THM-C2` §II.5) — about merging a thin LoRA update `δ = α(BA)_jl` into an **unmaterialized E2M1×BF16 block-scaled weight `w = Ŵ_jl = s · c`**, which is ALREADY off the BF16 lattice at merge time (`42/128` significands sitting directly on BF16 tie-points!).
     - **`gold_exp3_tier2_lean.json:112` conflated C2-K4 with `arXiv:2610.41073`** (`"THM-C2 (Thm II.5, refutation C2-K4 of arXiv:2610.41073)"`). Paper P3 MUST NOT cite `Q1_VoronoiMidpointTieFlip` as a refutation of `arXiv:2610.41073` (which would be immediately rejected by a referee checking Gao & Gao 2026); instead:
       - Frame `Q1.2` accurately as refuting naive LoRA-merge absorption (`|δ| < 2⁻⁹|Ŵ|`) on **block-FP4 (`E2M1 × BF16`) dequantized weights** (`THM-C2` C2-K4), and separately note the genuine factor-of-2 binade-edge bug (`h₋ = u(w)/4 = |w|/512` at `w = ±2^e`) in `arXiv:2610.41073` §3's dead-zone formula `|Δ| < u(w)/2 ≈ |w|/256`.

### 4.3 Critical Binary32 Double-Rounding Subtlety in Q1's Witness `w = 387/256, δ = -2⁻²⁴`
| Evaluation Path | Input `w + δ` (`w = 387/256 = 0x3FC18000`) | Result | Flips `388/256 → 386/256`? |
|---|---|---|:---:|
| Exact real RNE8 (`Q1_QuantizedTieFlip.lean`, `IsRNE8Pos`) | `387/256 - 2⁻²⁴` | `386/256 = 1.5078125` | **YES (`42/42`)** |
| IEEE-754 `fl32(w + δ)` then BF16 RNE | `δ = -2⁻²⁴` (`= -0.5 · ulp32(w)`, even LSB tie!) | `388/256 = 1.515625` | **NO (`0/42`!)** |
| PyTorch `float64 → bfloat16` (`torch.tensor(w - 2⁻²⁴, float64).to(bfloat16)`) | Double-rounds via `float32`! | `388/256 = 1.515625` | **NO!** |
| IEEE-754 `fl32(w + δ)` with `δ = -(2⁻²⁴ + 2⁻⁴⁰)` (still `< 2⁻²⁴|w|`!) | Exceeds `0.5 · ulp32(w)` → `0x3FC17FFF` | `386/256 = 1.5078125` | **YES (`42/42`)** |
| IEEE-754 `fl32(w + δ)` with `δ = -2⁻²³` (`1 ulp32`) or `-2⁻²⁰` (`C2-K4`) | `0x3FC17FFF` / `0x3FC17FF8` | `386/256 = 1.5078125` | **YES (`42/42`)** |

**Takeaway:** In Paper P3 prose, never write that `w = 387/256, δ = -2⁻²⁴` flips under `float32` addition — state either exact real arithmetic (single rounding `ℝ → BF16`), OR use `δ = -2⁻²³` (1 `ulp32`, `|δ| < 2⁻²³|w|`) or `δ = -(2⁻²⁴ + 2⁻⁴⁰)` (`|δ| < 2⁻²⁴|w|`) so the counterexample survives real binary32 & PyTorch!

---

## 5. Independent Bit-Level Stress Testing: `THM-H2` (Hadamard + E2M1 FP4)

Independent script: [`verify_h2_hadamard_e2m1.py`](./verify_h2_hadamard_e2m1.py) → [`res_h2_hadamard_e2m1.json`](./res_h2_hadamard_e2m1.json).

1. **Claim 1 (`R*(b)` & `b = 23 → 24` Phase Transition):** Verified across `b ∈ {2, 4, 8, 16, 23, 24, 32, 64}` over **100,000 adversarial vectors per `b`** (`0` violations across all 4 tie rules `even/upper/lower/neginf`):
   - `b = 16` (NVFP4): `R*(16) = 5/137 = 0.03649635` (attained by `(6, 5, ..., 5)`; `t=1/4` gives `0.02538`).
   - `b = 23`: `R*(23) = 11/293 = 0.03754266` (`t=5` beats `t=1/4 = 0.036789`).
   - `b = 24`: `R*(24) = 23/599 = 0.03839733` (`t=1/4` overtakes `t=5 = 0.037643`).
   - `b = 32` (MXFP4): `R*(32) = 31/607 = 0.05107084` (attained by `(6, 1/4, ..., 1/4)`).
2. **Claim 2b (`x = e₀ + e₁/11` Oblivious Adversary):** Exact enumeration over ALL **`2¹⁶ = 65,536`** sign vectors `D` at `n = 16, b ∈ {16, 8, 2}` and 200 random `D` at `n = 1024, b ∈ {16, 32}` confirms rotated relMSE `= 1/61 = 0.01639344` identically for every `D` (max deviation `6.9e-18`), which is **exactly `288×` worse** than unrotated relMSE `1/17568 = 5.692168e-5`!
3. **Claim 3a & 3c (Kronecker Reduction & Exact Quadrature `κ_G`):** Exact `65,536`-sign enumeration for `(n=16, b=4)` matches LHS = RHS = `0.004520671795660234` with **`0.0` absolute difference**. Independent `scipy.integrate.quad` confirms **`κ_G(16) = 0.0088631172221837`** (diff `3.0e-16` vs vault) and **`κ_G(32) = 0.010220448892727`** (diff `0.0`).
4. **`KILL-H2-1` (When RHT Increases MSE — Verified Numerically):**
   - Exact `2¹⁶`-sign enumeration at `n = b = 16`:
     - On-grid vector: `0 → 0.008779` (`+∞×` worse).
     - Constant-magnitude `±1`: `0 → 0.002899` (`+∞×` worse).
     - Sparse spike `(1, 2⁻⁶, 0, ...)`: `2.441e-4 → 4.882e-4` (**exactly `2.000×` worse**).
     - 200 i.i.d. `N(0, 1)¹⁶` blocks: RHT hurts on **`111 / 200` (55.5%)** of draws (median ratio `1.060×`, max `2.958×`)!
   - At `n = 1024, b = 16` (200 trials):
     - **Exact `amax/6`:** RHT **HURTS** on `Student-t₃` (`0.00791 → 0.00887`, **`1.12×` worse**), `8 ch ×100` outliers (`0.00753 → 0.00865`, **`1.15×` worse**), and `5% sparse` (`0.00139 → 0.00894`, **`6.42×` worse**)!
     - **Power-of-two `E8M0 ceil` / `OCP floor`:** RHT **HELPS** on `Student-t₃` (`0.01729 → 0.01275`, `0.74×`) and `8 ch ×100` (`0.01248 → 0.01178`), while `OCP floor` is strictly worst across every distribution (`+9%` to `+23%` over `E8M0 ceil`) due to clipping.
5. **`KILL-H2-2..5` Verified:** Unbounded `MSE(amax/6)/MSE(s*)` (`0.1389 / 0 = ∞` at `(4, 3, 1.5, 0...)`); `float_formats.quantize_fp4_e2m1_block` wipes subnormal `2e-40` blocks to all zeros, launders `NaN → -6.0`, flips `+inf → -inf` while poisoning the rest of the block to `NaN`, and breaks odd symmetry (`Q(5) = 4, Q(-5) = -6`); `s_opt` occurs on both sides of `amax/6` (`1.0043 < 1.0333` for `(6.2, 4, ..., 4)`); multimodal golden-section search suffers `3.317×` excess SSE on the concrete `N(0,1)` block.

---

## 6. Independent Bit-Level Stress Testing: `THM-B9` / `P3` & Hopper FP8 14-Bit Accumulator

Independent script: [`verify_b9_p3_truncating_accum.py`](./verify_b9_p3_truncating_accum.py) → [`res_b9_p3_truncating.json`](./res_b9_p3_truncating.json).

### 6.1 Tightness of Lean `P3_Lemma1_OneBlock` Constants & Unnormalized Hardware Exponents
| Architecture | `(N_FMA, neab, F)` | Lean `Δ` (`u32 = 2⁻²⁴`) | Exact-Rational vs `tc_formats` Mismatches (200 blk) | Exact-Rational Adversary `err / (Δ·A)` | Real BF16-Product Adversary `err / (Δ·A)` | Unnorm vs Norm Max Ratio (20k blk w/ `s_a s_b ∈ [2,4)`) |
|---|---|---:|:---:|:---:|:---:|:---:|
| **V100** | `(4, 0, 23)` | `8.0 u32` | `0 / 200` | `0.9999995` | `0.992202` | `0.338` vs `0.573` |
| **A100 / L40S / Ada** | `(8, 1, 24)` | `9.0 u32` | `0 / 200` | `0.9999994` | `0.992202` | `0.293` vs `0.346` |
| **H100 / H200 / B200** | `(16, 2, 25)` | `9.5 u32` | `0 / 200` | `0.9999994` | `0.992202` | `0.198` vs `0.276` |

- `B9_H100PromDominance` verified exhaustively across **`K = 1..65,536`**: exact 13 exceptions `{1..10, 17, 18, 19}` under the uniform-block index `9.5 ⌈min(K,128)/16⌉`; under the true partial-block `Δ(k, 2) = (k+3)/2 · u32`, only **`K ∈ {1, 2, 3, 4}`** exceed RN!

### 6.2 Catastrophic Swamping: BF16 Chained vs Hopper FP8 14-Bit Mantissa (`F = 13`) vs 128-Tile Promotion vs IEEE-754 RN
On **Hopper `wgmma` FP8** (14-bit significand = `F = 13` fractional alignment bits = 22-bit internal accumulator, 10 bits truncated vs 24-bit FP32), per-block `Δ_FP8 = N · 2⁻¹³` = **`32,768 u32`** (`N = 16`, **`3,449×` H100 BF16**) or **`65,536 u32`** (`N = 32`, **`6,899×` H100 BF16**):

| `K` | BF16 Stagnation `[1, (255/256)·2⁻¹³, ...]` Rel Err: A100 Chain / H100 Prom128 | Hopper FP8 (`F=13`) Stagnation `[1, 2⁻⁷, ...]` Rel Err: Chain / DeepSeek-V3 Prom128 / RN32 | Hopper FP8 (`F=13`) Gaussian `∑x_i²` Rel Bias: Chain / DeepSeek-V3 Prom128 / RN32 |
|---:|---|---|---|
| `128` | `1.88e-6` / `1.88e-6` | `0.769%` (100% tail lost) / `0.769%` / `0%` | `-0.061%` / `-0.061%` / `-2.5e-6%` |
| `1,024` | `1.51e-5` / `1.77e-6` | `5.877%` (100% tail lost) / `0.730%` / `0%` | `-0.966%` / `-0.058%` / `-1.8e-6%` |
| `4,096` | `6.05e-5` / `1.42e-6` | `19.996%` (100% tail lost) / `0.620%` / `0%` | `-4.874%` / `-0.066%` / `-7.2e-5%` |
| `8,192` | `1.21e-4` / `9.41e-7` | `33.331%` (100% tail lost) / `0.517%` / `0%` | `-10.023%` / `-0.064%` / `-4.9e-4%` |
| `32,768` | `4.84e-4` / `1.91e-6` (`253×` better) | **`66.666%`** (`1.0` vs `2.99994`) / **`0.258%`** (`258×` better) / `0%` | **`-33.505%`** / **`-0.0645%`** (**`519×` better!**) / `-0.0042%` |

- **`KILL-B9` B9-K4 Gram Rank Collapse Reproduced (`2 × 32,768`, `κ = 33.68`):** Exact Gram eigenvalues `[1.7633e-3, 2.0]`; **BOTH A100 chained and H100 chained collapse completely to `[0.0, 2.0]` (singular!)**; H100 128-tile promoted preserves rank cleanly at `[1.7631e-3, 2.0]` (`0.0105%` error)!

---

## 7. Independent Bit-Level Verification: `THM-H10` (Keyed SR) & `M8-Fast`

Independent script: [`verify_h10_m8fast_keyed_sr.py`](./verify_h10_m8fast_keyed_sr.py) → [`res_h10_m8fast.json`](./res_h10_m8fast.json).

1. **Exhaustive `2¹⁶ = 65,536`-Noise Exact Rational Law (`THM-H10` Thm 1):** Verified across 10 critical FP32 bit patterns (normal midpoint `0x3F808000`, arbitrary normal `0x3F80ABCD`, binade carry `0x3FFFABCD`, negative normal, min subnormal `0x00000001`, subnormal midpoint `0x00008000`, max subnormal carry `0x007FFFFF`, `MAX_BF16 = 0x7F7F0000`, `±0.0`):
   - **Exact rational bias `E[SR(x)] - x == 0` identically** on all 10 cases.
   - **Exact rational variance `Var[SR(x)] == g² p(1-p) ≤ g²/4`** on all 10 cases.
   - **`0` bit mismatches** between `impl/h10_keyed_sr.py` and `m8_fast_h10_keyed_sr.py` (with `clamp_max_bf16=False`).
2. **`KILL-H10-1` (Top-of-Range Overflow & NaN Handling):**
   - At `0x7F7F0001` (`P(inf) = 2⁻¹⁶`) and `FLT_MAX = 0x7F7FFFFF` (`P(inf) = 65535/65536 = 0.999985`), unclamped `h10_keyed_sr` overflows to `+Inf` (breaking unbiasedness), whereas **`m8_fast` (`clamp_max_bf16=True` default)** clamps cleanly to `0x7F7F0000` (`100%` finite, max relative bias `-0.003906 = -2⁻⁸` at `FLT_MAX`). Both preserve `NaN = 0x7FFFFFFF` as quiet NaN (never laundering to `-0.0`).
3. **`KILL-H10-2` (Mixer Independence) & `KILL-H10-3` (Resharding Preconditions):**
   - Weak 1-round low-16-bit mixer has `100.0%` depth-lag-1 identity (`eq_rate = 1.0`); `h10` `splitmix1` (`ρ = -0.00396`) and `philox` (`ρ = +0.00110`) are statistically uncorrelated across depth.
   - Pure-PyTorch `m8_fast` `splitmix1` matches NumPy `h10_keyed_sr` with **`0` mismatches** across arbitrary shapes and non-aligned `col_offset`s.
   - Global `col_offset`/`row_offset` resharding gives **`0` bit mismatches** (vs **`25.13%` mismatches** with buggy local offsets).
   - **Critical `KILL-H10-3` precondition confirmed:** under a non-associative TP=2 split-K FP32 GEMM (`512 × 1024`), `90.59%` of pre-rounding FP32 values differ in low bits, producing **`186 / 524,288` BF16 bit flips** even with identical global keys! Keyed SR eliminates RNG-position divergence, NOT non-associative GEMM reduction drift.
   - **Inkling-2-Mini 24-layer key map (`derive_h10_key`):** All **`432` modules** (`24 × 6` attention + `24 × 12` controller projections) map injectively with **`0` collisions** and **`0` cross-format mismatches** between PEFT paths and raw ThinkingMachines keys.

---

## 8. Key Systems Implications (Hopper / Blackwell / LoRA / M8-Fast / Vault Families C & H & I3)

1. **Hopper (SM90) & Blackwell (SM100) GEMM Accumulation (`THM-B9` / `P3`):** Never deploy whole-K chained FP8 (`F=13`) or BF16 (`F=25`) tensor-core GEMMs inside precision-sensitive Newton-Schulz / Polar / Muon orthogonalization or long-K (`K ≥ 4096`) reductions without **DeepSeek-V3 / DeepGEMM-style `K = 128` CUDA-core FP32 promotion**. Promotion eliminates Hopper FP8's `-33.5%` Gaussian bias (`519×` cut) and prevents catastrophic Gram rank collapse (`λ_min → 0`), while on H100/B200 BF16 it achieves a **tighter** worst-case error certificate than IEEE-754 RN for all `K ≥ 20` (`K ≥ 5` with partial-block constants).
2. **Block-FP4 (`NVFP4 b=16` / `MXFP4 b=32`) Quantization (`THM-H2`, `THM-H5`, `THM-C2`):**
   - **Never apply RHT unconditionally** (`KILL-H2-1`, `1/61` oblivious adversary); use per-block 1-bit or 2-bit true-post-rounding-error selection (`THM-H5` `TWO_BIT` = `{I, RHT₁} × {E2M1, INT4} × {a6, a4}` at `+0.125` bit/elem cuts MSE `27–35%` vs four-over-six with zero regression, and always score on the decoder's actual rounded output per `KILL-H5-3`/`H5-6`).
   - **Use `≤ 6`-bit scales (e.g. NVFP4 E4M3)** or **fused scale-after-accumulate (`THM-C2` / `C5` / `C7`)** for E2M1 + thin LoRA: BF16 scales cause `85/128` significands to round on 3-type codes (`1/261` worst error) and `42/128` to sit on unstable BF16 tie-points (`Q1.2`); fused SAA avoids materializing `W`, beats merged BF16 accuracy whenever `‖αBA‖ ≲ 0.7‖Ŵ‖`, and eliminates `M×d` memory.
   - **Saved state for gated-bilinear SwiGLU/softcap (`THM-C1`, `C6`, `C8`):** Use `state_dtype="auto"` (or `"up16"` under adversarial column-structured `ȳ`) — halves saved state (`4H`–`6H` vs `12H` conventional) with proven bound `≤ 1.2525 B_eng` (`up16`) / `≤ 1.502 B_eng` (`auto`) while closing C6-K2/K3/K4 and C8-K3a/b/d.
3. **LoRA Merging & RL Export (`M8-Fast`, `THM-H10`, `THM-H7`, `THM-I3`, `arXiv:2610.41073`):**
   - **M8-Fast (`m8_fast_h10_keyed_sr.py`)** cleanly combines `arXiv:2610.41073` Fair Cast SR (`E[SR(x)] = x`, defeating RN dead-zone weight sticking), `THM-H10` `splitmix1` counter-keying (fixing multi-GPU noise reuse, CPU/CUDA PRNG divergence, streaming vs in-memory order mismatch, and TP=1/2/4 sharding divergence with `0/N` bit flips), and `KILL-H10-1` saturation clamping (`clamp_max_bf16=True`), while keeping sensitive `message_gate_down` & loop gates in FP32.
   - **Low-precision RL pipelines (`THM-H7`, `THM-I3`):** Always take hard decisions (PPO clip, cov-gate, EWS guards) **before** any SR store (`THM-H7`), use single-rounding `rn7` (never double-rounding `fp64 → fp32 → bf16`), shift rewards by a `τ`-free prior `c` (preserving exact unbiasedness while slashing BF16 error `~400×`), and use SR + rounded-up E8M0 scales for E4M3 replay buffers (`THM-I3`, zero linear gradient drift vs persistent `5.88%` RN bias in `KILL-I3-3`).

---

## 9. Artifacts Generated (All in Scratch Directory)

- [`REPORT.md`](./REPORT.md) — This comprehensive audit report.
- [`verify_q1_bf16_ties_and_arxiv2610.py`](./verify_q1_bf16_ties_and_arxiv2610.py) & [`res_q1_bf16_ties.json`](./res_q1_bf16_ties.json) — Exhaustive bit-level `Q1` / `THM-C2` / `arXiv:2610.41073` / `torch.bfloat16` / `Fraction` verification.
- [`verify_h2_hadamard_e2m1.py`](./verify_h2_hadamard_e2m1.py) & [`res_h2_hadamard_e2m1.json`](./res_h2_hadamard_e2m1.json) — Exact `R*(b)`, `1/61` oblivious adversary, Kronecker reduction, `κ_G` quadrature, and `KILL-H2-1..5` stress tests.
- [`verify_b9_p3_truncating_accum.py`](./verify_b9_p3_truncating_accum.py) & [`res_b9_p3_truncating.json`](./res_b9_p3_truncating.json) — Exact-rational BFMA, `Δ` sharpness, `B9` dominance, Hopper FP8 14-bit mantissa simulation, and `B9-K4` Gram collapse.
- [`verify_h10_m8fast_keyed_sr.py`](./verify_h10_m8fast_keyed_sr.py) & [`res_h10_m8fast.json`](./res_h10_m8fast.json) — Exhaustive `2¹⁶` SR law, `KILL-H10-1..3`, `M8-Fast` vs vault bit-exact parity, and 432-module Inkling-2-Mini key injectivity.
- `pytest_*.log`, `pytest_summary.txt`, `test_thm_c7_relocated.py`, `pytest_c7_relocated.log` — Full pytest execution logs for all 14 suites.
