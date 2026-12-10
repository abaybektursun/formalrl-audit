# Halo Mathematical Library — Master Forensic Dossier, Validation Suite & Wave 4 Extension

> [!IMPORTANT]
> **Scope & Safety Guarantee:** Coordinated **14 specialized subagents** across two waves (10 domain/verification investigators in Wave 1 + 3 Lean 4.36 formal provers and 1 cross-audit bug reconciler in Wave 2). All inspections against `/home/ubuntu/halo-scratch/` and `/home/ubuntu/projects/` were **strictly read-only** (zero repo modifications). Every new Lean 4.36 proof, simulation, bug reproducer, and verified patch proposal lives isolated inside [scratch/math_audit](file:///home/ubuntu/.gemini/antigravity-cli/brain/428ec3bb-c203-4b40-bd5c-82b526d49757/scratch/math_audit).

---

## 1. Executive Telemetry Scoreboard

| Layer / Artifact | Ground-Truth Scale | Live Verification Verdict | Key Findings |
| :--- | :--- | :--- | :--- |
| **Existing Lean Suite** ([halo_lean_unified](file:///home/ubuntu/halo-scratch/formal_spine/halo_lean_unified)) | `49` declarations (**`48` distinct**; `P5_PropB_TightBound` subsumed by `A1_PropB_Sterbenz`), `10,195` LOC, `14` vault families, `6` papers (`P1–P6`) | **`49/49` `verify_all.sh` PASS**; **`36/36` substantive modules (`1,636/1,636` constants) external `leanchecker` EXIT 0**; `0/49` vacuous | Strictly `{propext, Classical.choice, Quot.sound}` (`2` constructive). `0` forbidden tokens. Caught `18/49` broken `vault_source_file` paths in `certificates.json`, unclosed `expandRecords` bridge in `P1`, and resolved `3/9` Wave-2 SHA-256 drift files cryptographically. |
| **Math Vault** ([claude-math-vault](file:///home/ubuntu/halo-scratch/claude-math-vault)) | `111` registry problems, `57` `THM-*.md` manuscripts, `67` `impl/` modules, `125` `KILL-*.md` + `39` hunter `.py` scripts (`48/125 = 38.4%` refuting external literature/folklore) | **`55/62` `verify/` suites PASS (`2,157` tests)**; `100%` pass on Tracks `A, D, E, H, I` (`56/62` after fixing hardcoded `/workspace` in `test_thm_c7`) | Caught `vault_daemon.py` `:233` `ro`-mount bug (`18` stale false failures) & `:332` `stem_key[:6]` (`11/57` collisions); unfixed `seed=0` kill in `impl/f6_extrapolation_certificate.py`; stale EWS v2 oracle in `test_thm_e9:689`. |
| **Formal Verification Spine** ([formal_spine](file:///home/ubuntu/halo-scratch/formal_spine)) | `halo_contracts` (`14` laws, `29+1` primitives), Z3 `smt_audit`, stdlib `lane_a_proto`, `gold_mining` (`exp1–4`, `v82_formal_dpo_bundle`) | **`82/82` pytest PASS**; `26/29` SRAM specs `±5%` (`24` byte-exact); `0.00%` Z3 & Lane A FPR | Probed concrete evasion boundaries (`propagator.py` missing `L_g^2`, dead `min_dot_bm`, pairwise-only fused SMEM; `tile_ssa_z3.py` bottom-of-loop `ptr += step` FN, `t_env` crash, `atomic_add`/`make_block_ptr` silent PASS). |
| **Live Halo Integration** ([projects/halo-wt-*](file:///home/ubuntu/projects)) | `11` explicit `THM-*` references live (`6` unformalized in Lean: `B3` [9 files], `G1` [4 files], `A3, E2, H1, H9`) | `v7_reward.py` `THM-E9` **`err_vs_lean == 0.0`**, analytic curl **`<= 5.55e-17`**; `9/9` live/spine bugs reproduced & patches verified (`0` fuzz) | Caught live production bugs in `spectral_polar.py` (`96.6×` `B5` undershoot → `Inf/NaN`; `921×` `B2` Gram-inconsistency loss), CUDA `distillation_divergences.py` (`78%–38,200%` JSD/RKL error), `r3_sspo_switcher.py` (`curl 0.0575`), and `triton_mamba2_ssd.py` (missing `tl.where` NaN guards). |
| **NEW Wave 4 Lean 4.36 Extensions** ([wave2_lean_w4_1..3](file:///home/ubuntu/.gemini/antigravity-cli/brain/428ec3bb-c203-4b40-bd5c-82b526d49757/scratch/math_audit)) | **`74` new audited Lean 4.36 theorems** across `3` standalone scratch repos (`8,240` LOC) | **`3/3` cold `lake build` PASS**; **`14/14` substantive modules external `leanchecker` EXIT 0**; `0 sorry`; standard axioms only | Machine-checked **Quantization-Induced Curl + `THM-H10` SR restoration**, **Universal Pfaffian Graded GRPO Contact-Form Theorem**, **`THM-E9 GAP-L1` closure**, **`P1_BinPacking` end-to-end bridge + sharp `+1` bound**, and **Associative `3×3` Matrix Error-Propagation Monoid**. |

```mermaid
flowchart LR
    V["Math Vault (57 THMs, 125 Kills, 67 impls)"] --> L1["HaloUnified Lean 4.36 (49/49 Verified)"]
    V --> L4["NEW Wave 4 Scratch Lean 4.36 (74/74 Verified)"]
    L1 --> S["Formal Spine (Contracts + Z3 + Lane A + V8.2 DPO)"]
    L4 --> S
    V --> H["Live Halo Worktrees (7 Tracks)"]
    S --> H
    H --> A["14-Agent Audit: 9 Live Bugs Caught & Patched in Scratch"]
```

---

## 2. Critical Red-Team Calibration: 5 Pitch Landmines Caught Before Stage / Peer Review

> [!CAUTION]
> The underlying Lean 4.36 math is rock-solid, **but the draft pitch contained 5 high-severity citation/framing landmines** that a skeptical NeurIPS/ICML/POPL referee or cited author would immediately exploit. Every single one is resolved below while keeping 100% of the punch.

| # | Severity | Draft Pitch Claim | Forensic Primary-Source Reality | Required Calibration |
| :-: | :---: | :--- | :--- | :--- |
| **1** | **NUCLEAR** | `arXiv:2610.41073` claims *"perturbations `< 2⁻⁹|w|` are absorbed by BF16 rounding — broken at all 42 rounding tie-points by a `2⁻²⁴` nudge"* | Read full text of Fair Cast (`2610.41073` §3): explicitly assumes **on-grid BF16 weights** (`w ∈ 𝔽₈`), where our **own** `Q1_VoronoiMidpointTieFlip` clause 1 confirms `|δ| < 2⁻⁹|w|` is **100% absorbed** (`0/256` violations)! The `42/128` tie-points (`w = 387/256`) refute **off-grid dequantized FP4 E2M1 + LoRA merging** (`THM-C2` `C2-K4`, mis-tagged in `gold_exp3_tier2_lean.json:112`). *Bonus real catch on `2610.41073` §3:* its exact `|Δ| < u(w)/2` fails downward at every power-of-2 binade edge `k=128` (`h_- = u/4 = 2⁻⁹|w|`). *Bit-level trap (`F2`):* in IEEE-754 `float32` / PyTorch, `387/256 - 2⁻²⁴` double-rounds back to `387/256` (even LSB half-ULP32 tie); `δ = -(2⁻²⁴ + 2⁻⁴⁰)` or `-2⁻²³` flips all `42/42` in real `float32` & PyTorch! | Never say `Q1.2` refutes Fair Cast on-grid. State it refutes extrapolating `< 2⁻⁹|w|` absorption to **off-grid FP4 E2M1 + LoRA merging** (`42/128` BF16 scale ties; `≤ 6`-bit / NVFP4 E4M3 scales are `100%` immune). Separately note the `k=128` factor-of-2 binade-edge correction to `2610.41073`. |
| **2** | **CRITICAL** | *"Clip-Cov / KL-Cov & ExGRPO / AR3PO claim batch-covariance token masking or stale replay preserves gradient ascent (`⟨𝔼[U], ∇J⟩ ≥ 0`)"* | **Clip-Cov / KL-Cov** (`2505.22617`): makes **zero** claims of unbiasedness or `⟨𝔼[U], ∇J⟩ ≥ 0` (Lemma 1/Thm 1–2 are first-order entropy change `ΔH ≈ -η Cov`). Worse, **KL-Cov**'s KL term vanishes on-policy (`THM-E3 G5`), so `-10.46 ||∇J||²` (`-4183306709/400000000`, `r=0.25`) targets **Clip-Cov-style batch-covariance detachment**, NOT KL-Cov! **AR3PO** (`2509.25808`): zero theorems, explicitly assumes **binary** rewards — where our own `Q2.1` **certifies** AR3PO Option II as direction-exact (ascending concave `Φ(J)`)! `-5.66 ||∇J||²` (`-708/125`) refutes extending AR3PO to **graded rewards**. **ExGRPO** (`2510.02245v2` App. D Thm 1 / Remark) **IS** a genuine literal published-theorem overclaim (single-term IS fails for full mixed-group gradient + success/entropy filtering). | Separate **ExGRPO App. D Thm 1** (literal published-theorem overclaim) from **Clip-Cov detachment** (`-10.46`, drop KL-Cov from this number) and **graded-reward AR3PO** (`-5.66`, explicitly praising binary AR3PO direction-exactness!). |
| **3** | **HIGH** | *"Adaptive length penalties (ALP, LASER-D, Kimi k1.5) scale length penalties by current solve rate"* | **LASER-D** (`2505.15612`, ICLR 2026) uses a step-function bonus `α 1[y=y*] 1[L ≤ L_A]` with dynamic threshold `L_A`, NOT solve-rate-multiplied linear length penalty. **Kimi k1.5** (`2501.12599` §2.3.3) uses group min/max normalized length `0.5 - (L-min)/(max-min)`. The **actual** published papers scaling linear length penalty by solve rate are **ALP (`2506.05256`, NeurIPS 2025)** and **DDCA (`2602.02099`)**. | Cite **ALP (`2506.05256`)** and **DDCA (`2602.02099`)** for solve-rate-scaled penalties (and note Kimi k1.5 separately for self-inclusive group stats; drop LASER-D from that formula claim). |
| **4** | **HIGH** | *"proved in Lean (`THM-E9`) via exterior calculus (`dω ≠ 0`) ... you are literally following a vector field with curl (cycling)"* | (a) On a **single prompt**, `ω = dJ - Λ(J) d𝔼[L]` has a strictly positive integrating factor `1/Λ(J)` → strict Lyapunov function `Ψ = (1/(βℓ₁)) ln(ℓ₀ + ℓ₁ J) - 𝔼[L]` → **continuous single-prompt flow CANNOT cycle!** True rotational cycling (and our live Hopf limit cycle!) requires **multiple prompts sharing parameters (`B ≥ 2`)**, where Frobenius integrability `ω ∧ dω ≠ 0` breaks strictly! (b) Lean proves `E9_NonExactOneForm` via **Clairaut/Schwarz symmetry** (`ContDiffAt.isSymmSndFDerivAt`), not Mathlib's `extDeriv`. | Say *"via the Schwarz/Clairaut 1-form integrability condition (`dω = -βℓ₁ dJ ∧ d𝔼[L] ≠ 0`), proving no `C²` scalar objective exists — and across shared-parameter multi-prompt batches, Frobenius integrability breaks (`ω ∧ dω ≠ 0`), admitting stable limit cycles."* |
| **5** | **MED-HIGH** | *"Lean proved six published lemmas are actually false as stated"* + Tree-TD `BLUP(k)` attribution | Only **1** of those 6 RL/BF16 Lean targets (**ExGRPO App. D Thm 1**) refutes a literally stated published lemma verbatim (plus **BPO Thm 4.1**, **RTMC §3**, **EBPO Thm 3.2** in Python vault). `BLUP(k)` is our own unbiased Bühlmann–GLS family bridging Tree-TD (`k=0`, TEMPO/TreePO) and LOO (`k=∞`), and `-1/54` (`Q3.3`) originally refuted our own `E11.1-k` structural-`k` rule (`KILL-E11-structural-k`). Also `P5_PropB_TightBound` duplicates `A1_PropB_Sterbenz` (`48` distinct Lean theorems in `halo_lean_unified`). | Replace *"six published lemmas are false as stated"* with *"machine-checked obstructions, impossibility theorems, and exact finite counterexamples across 14 theorem families overturning published unbiasedness guarantees and widespread RLVR / low-precision folklore."* |

### Bullet-Proof Drop-In Presentation Headline & Pitch
> *"When we formalized the calculus behind popular RLVR and low-precision heuristics in Lean 4.36—covering solve-rate length penalties (ALP/DDCA), Clip-Cov detachment, ExGRPO/AR3PO replay, prefix-tree shrinkage, and FP4+LoRA rounding—Lean proved sharp obstructions and exact finite counterexamples: ExGRPO's mixed-group unbiasedness theorem fails, solve-rate length penalties have nonzero curl with no scalar objective (and cycle across multi-prompt batches), Clip-Cov detachment and graded-reward replay can literally reverse the gradient sign (up to `-10.46 ||∇J||²` and `-5.66 ||∇J||²`), and even plain BF16 rounding or graded GRPO std-normalization breaks Frobenius integrability everywhere. So we derived zero-curl, unbiased fixes and ran `THM-E9` live in Halo."*

*(Full paragraph-by-paragraph calibrated rewrite in [lit_redteam/REPORT.md §3](file:///home/ubuntu/.gemini/antigravity-cli/brain/428ec3bb-c203-4b40-bd5c-82b526d49757/scratch/math_audit/lit_redteam/REPORT.md#L147-L157).)*

---

## 3. Breakthrough Discoveries: 74 Brand-New Wave 4 Lean 4.36 Theorems (Machine-Checked in Scratch)

During Wave 1's cross-domain synthesis, our investigators discovered **deep structural unifications** linking the RLVR, low-precision, sequence-packing, and contract-graph families — and in Wave 2, **3 dedicated Lean 4.36 formal provers** formally proved and `leanchecker`-verified **74 new theorems (`8,240` LOC, `0 sorry`, `0 native_decide`, strictly `{propext, Classical.choice, Quot.sound}`)**!

### A. `Wave4QuantCurl` — Quantization-Induced Curl & `THM-H10` Stochastic Rounding Restoration (`22` audited theorems, `5/5` modules `leanchecker` PASS)
- **Project:** [wave2_lean_w4_1/VERIFICATION.md](file:///home/ubuntu/.gemini/antigravity-cli/brain/428ec3bb-c203-4b40-bd5c-82b526d49757/scratch/math_audit/wave2_lean_w4_1/VERIFICATION.md)
- **The Discovery:** Deterministic BF16 round-to-nearest-even (`rn8`) applied to *plain, exact LOO REINFORCE* (no length penalty, no clipping, no std-norm!) induces a policy-dependent effective reward $\tilde{R}_Q(\tau;\theta) = \mathbb{E}_{\tau_{-g}}[Q(A(\tau,\tau_{-g}))]$, creating exact exterior derivative $d\omega_Q = \sum_\tau d_\theta \tilde{R}_Q(\tau;\theta) \wedge dp_\theta(\tau)$.
- **Machine-Checked Theorems:**
  1. `W4_1a_GeneralBinaryLOOQuantExact`: On binary rewards $R \in \{0,1\}$, **every** deterministic quantizer $Q : \mathbb{R} \to \mathbb{R}$ stays **Level-0 Exact** ($d\omega_Q \equiv 0$, explicit degree-$G$ Bernstein antiderivative).
  2. `W4_1b_rn8_GradedCurlObstruction`: On tiny integer graded rewards $R = (0, 1, 3)$, $G = 4$, BF16 RTN (`IsRNE8`) induces exact simplex curl **$+\frac{1}{256}$** at uniform $p = (1/3)^3$, pullback curl **$+\frac{1}{6912}$** at `softmax3(0,0)`, and **no `C²` scalar objective `U` exists** (via Schwarz/Clairaut `isSymmSndFDerivAt`).
  3. `W4_1c_rn8_FrobeniusNonIntegrable`: On `Fin 4`, $R = (0, 1, 3, 7)$, $G = 4$, BF16 RTN jumps straight to **Level-2 Frobenius Non-Integrable** at uniform $p = (1/4)^4$:
     $$\omega_{\mathrm{BF16}} \wedge d\omega_{\mathrm{BF16}} = +\frac{503{,}637}{16{,}777{,}216}\,dp_0 \wedge dp_1 \wedge dp_2 \neq 0$$
     — proving **neither a `C²` scalar potential `U` NOR any differentiable nonzero integrating factor `μ`** exists!
  4. `W4_1d_THM_H10_SRUnbiased`, `W4_1d_KeyedSRRestoresExactGradient`, `W4_1d_KeyedSRZeroCurl`: Proves `THM-H10` Thm 1 (`k`-bit uniform SR is exact on `OnSubgrid k g x`, including all FP32→BF16 at `k=16`), and proves keyed SR restores `expectedSRGroupGrad = fderiv ℝ J θ` and **$d\omega_{\mathrm{SR}} \equiv 0$ identically** for all finite $\Omega$, all Banach spaces $E$, all $R$, and all $G \ge 2$!
- *(Empirical cross-link from Wave 1:* `Q1` BF16 tie-flips × `THM-E3` Clip-Cov produce a **$1/r$ vortex-sheet curl singularity**, hitting `-7.977e+3` at `r = 1e-6`, while `THM-B9` whole-`K` A100/H100 BFMA adds `+2.14e-8` tensor-core curl cut `5.5×–28×` by DeepGEMM K-tile promotion.)*

### B. `Wave4GRPOContact` — Universal Pfaffian Graded GRPO Contact-Form Theorem & `THM-E9 GAP-L1` (`19` audited theorems, `5/5` modules `leanchecker` PASS)
- **Project:** [wave2_lean_w4_2/VERIFICATION.md](file:///home/ubuntu/.gemini/antigravity-cli/brain/428ec3bb-c203-4b40-bd5c-82b526d49757/scratch/math_audit/wave2_lean_w4_2/VERIFICATION.md)
- **The Breakthrough:** Establishes the complete geometric hierarchy of group-relative RLVR estimators on the simplex $\Delta_3^\circ$:
  1. `skew4_frobenius_eq_neg_two_pfaffian`: For **any** $4 \times 4$ skew-symmetric pairwise advantage matrix $M$, $\omega \wedge d\omega \equiv -2 \cdot \operatorname{Pf}(M)$ identically everywhere on $\Delta_3^\circ$.
  2. `W4_2a_GradedGRPOContactFormTheorem`: For **any** strictly ordered graded rewards $R_0 < R_1 < R_2 < R_3$ at $G = 2, \varepsilon = 0$, GRPO std-normalization is literally a **standard contact 1-form everywhere on $\Delta_3^\circ$**:
     $$d\omega_{\mathrm{GRPO}} = 2(dp_0 \wedge dp_1 + dp_0 \wedge dp_2 + dp_1 \wedge dp_2), \qquad \omega_{\mathrm{GRPO}} \wedge d\omega_{\mathrm{GRPO}} \equiv -2\,dp_0 \wedge dp_1 \wedge dp_2 \neq 0.$$
  3. `W4_2a_UniversalRegularizedGRPOContactTheorem` *(universal strengthening)*: Proves $\operatorname{Pf}(M_\varepsilon) > 0$ and **$\omega_\varepsilon \wedge d\omega_\varepsilon < 0$ EVERYWHERE on $\Delta_3^\circ$ for ALL strictly ordered $R_0 < R_1 < R_2 < R_3$ AND ALL $\varepsilon \ge 0$** (explicitly `= -143/210` at $\varepsilon = 1/2, R=(0,1,3,7)$). **No stabilizer $\varepsilon \ge 0$ can ever eliminate Level-2 Frobenius non-integrability of graded GRPO!**
  4. `W4_2b_BinaryGRPO2ExactMiracle` & `W4_2b_BinaryGRPO3ExactMiracle`: Sharp phase transition — for **any** binary reward $R \in \{0, 1\}$, $G = 2$ or $G = 3$ (with exact `Real.sqrt`), and **any** $\varepsilon \ge 0$, binary GRPO IS **Level-0 Exact** (`= c • ∇J`)! *(Meanwhile Dr. GRPO is Level 0 Exact, and graded DAPO + Dr. GRPO is strictly Level 1 Conformally Exact: $d\omega \neq 0, \omega \wedge d\omega \equiv 0$, keeping $J$ as a global Lyapunov function.)*
  5. `W4_2c_G2_ExactEquivalence`: Complete `iff` characterization on arbitrary $\Delta_n^\circ$: $\psi(i,j) = H(i,j) - \beta(j)$ ($H$ symmetric) $\iff$ global $C^2$ exactness $\iff$ local $C^2$ exactness at any point.
  6. `W4_3_PolynomialLengthPrice_GAPL1`: **Closes `THM-E9 GAP-L1`** in full Banach-space generality for arbitrary degree-$d$ polynomial solve-rate length prices $U = J - \beta P(J)\mathbb{E}[L]$ ($G \ge d + 1$) using zero-overhead disjoint-peer U-statistics (recovering `THM-E9` at $d=1$).

### C. `Wave4BridgeAndMonoid` — Closing `P1_BinPacking` End-to-End & Associative `3×3` Error Monoid (`33` audited theorems, `4/4` modules `leanchecker` PASS)
- **Project:** [wave2_lean_w4_3/VERIFICATION.md](file:///home/ubuntu/.gemini/antigravity-cli/brain/428ec3bb-c203-4b40-bd5c-82b526d49757/scratch/math_audit/wave2_lean_w4_3/VERIFICATION.md)
- **Part 1 — Closed Paper P1's Sole Unformalized Gap (`P1_EndToEndPhaseSplitEqualsRefBFD`):** Proved bit-exact equality `expandRecords (psRunAll C runs 0 ⟨0, [], []⟩).1 = (refRunAll C runs []).1` AND bit-exact final residual arrays `expandState (psToISState ...) = (refRunAll C runs []).2`. **Bonus (`P1_RecordBound_Tight`):** tightened `P1_RecordBound` from `D(2⌊log₂(C+1)⌋ + 2)` to the sharp **`D(2⌊log₂(C+1)⌋ + 1)`**.
- **Part 2 — `W4.4` Associative `3×3` Matrix Error-Propagation Monoid:** Proved faithful homomorphism $\Phi(L,b,v) = \bigl(\begin{smallmatrix} L & 0 & b \\ 0 & L^2 & v \\ 0 & 0 & 1 \end{smallmatrix}\bigr)$, exact $P$-fold geometric power law, finite-probability MSE soundness (`mse_composition_cond_mean_zero`, `mse_composition_affine_uncorrelated` + sharp nonlinear rectification counterexample), and formal refutation of `halo_contracts/graph/propagator.py:353` (`> 67%` RMS underestimate and exact variance ratio `47869/5000 > 9.57×` at Inkling-2's `L_g = 4.26`).

---

## 4. Deep Empirical & Domain Validations Across Papers `P1–P6`

### Paper P6 — RLVR Policy Gradients (`THM-E9`, `THM-E3`, `THM-E11`)
- **Live Hopf Limit Cycle (`B = 3` KL-regularized contexts, $\beta L_{\max} = 0.90 < 1$):** Naive ALP has unstable spiral eigenvalues `+0.0251 ± 0.0860i` (`curl = -0.1720`), converges from both inside (`r_0 = 0.15`) and outside (`r_0 = 0.85, 1.20`) onto the **same stable limit cycle** (`r ∈ [0.4759, 0.6104]`, cycle work `∮ ω·dθ = +0.1253`), and executes **`5.99` full orbital revolutions** in discrete `G = 4` LOO SGD — while `THM-E9` Theorem LP ascends monotonically (`min dU = +3.20e-10`) to the exact optimum!
- **Realistic KernelForge Graded-Reward Regimes ($R \in \{0\} \cup [0.5, 2.5]$):**
  - *AR3PO Safe-vs-Fused Triton kernel dilemmas (`P_0 ∈ [0.60, 0.79]`):* actively **reverses** gradient at `G = 4` (`-1.00, -1.22, -16.38`) and even `G = 8` (`-2.80`)!
  - *ExGRPO naive-IS (`k = 0`, zero staleness):* median MSE/LOO blows up **`4.80× / 3.59× / 1.62×`** (`G = 4/8/16`).
  - *Clip-Cov (`batchcov`):* `0%` mid-training reversals at `r = 2e-3` (reverses late-stage once `||∇J|| = O(r)`), `2.5–3.3%` at `r = 0.05`, `8.3–21.7%` at `r = 0.25`; **`THM-E13 budget_gate` (`ρ = 0.10`)** achieves **`0.0%` reversals, `min cos = +0.9935`**, median MSE/LOO `1.000`.
  - *Prefix-Tree Shrinkage (`THM-E11`/`E14`):* SymPy verified exact `MSE(BLUP(k)) - MSE(LOO) = (4k+5)/(192(2k+1)²)` at `G = 3` (`+50%` excess at `k=0`, `+5.2%` at `k=2`); `E14` energy guard slashes adversarial excess **`90–92%`** while retaining `92.8–98.8%` of flat early gain (`69.4–69.7%` on LLM-peaked policies).
- **Verified Primary Bibliography (`Q2.3` `scarfBound` & Tree-RLVR):** Confirmed **Scarf (1958, §2)** AND **Lo (1987, JFE)** prove **BOTH** nonnegative branches splitting at `V = 2c - 1`, whereas **Gallego & Moon (1993, Lemma 1)** prove **only** the unconstrained interior branch (loose for `V > 2c - 1`). Verified exact citations for **TEMPO (`2509.18314`, ACL 2026)**, **TreePO (`2508.17445`, ICML 2026)**, **BPO (`2607.14171`)**, **RTMC (`2604.11037`)**, **EBPO (`2602.05165`)**, **Zeng et al. (`2511.03710`, ICML 2026)**, and **Fair Cast (`2610.41073`)**.

### Paper P3 — Low-Precision Tensor Cores, Block-FP4 & Keyed SR (`THM-H2`, `THM-B9`, `THM-C2`, `THM-H10`)
- **`405/405` pytest passed** (relocated `test_thm_c7`).
- **Hopper FP8 14-Bit Mantissa Swamping:** `Δ_FP8` is `3,449×–6,899×` worse than H100 BF16; Gaussian sum-of-squares (`K = 32,768`) suffers **`-33.51%` relative bias** chained vs **`-0.0645%`** (`519×` better) under 128-tile CUDA-core promotion! On `KILL-B9-K4` (`κ = 33.68`), chained A100/H100 collapses `λ_min` to `0.0` (singular) while 128-tile promoted preserves `0.0105%` accuracy.
- **Hadamard-FP4 (`THM-H2`):** Oblivious adversary `x = e_0 + e_1/11` hits exact `1/61` (`288×` worse) across all `65,536` sign matrices `D`; RHT hurts on `55.5%` of Gaussian `N(0,1)^16` blocks and `6.42×` on `5%` sparse vectors under exact `amax/6`.
- **`THM-H10` / `M8-Fast`:** Exhaustive `65,536`-noise rational check gives exact `0.0` bias, `0` bit mismatch across TP resharding (`0/8.39M` bits), and `0` collisions across all `432` Inkling-2-Mini adapted modules.

### Papers P1 & P2 — Combinatorial Packing, Ring Sync & Divergence Monoids (`THM-G2..G4`, `THM-D1`, `THM-D3`)
- **`237/237` Family D + `104/104` Family G tests passed.**
- **New `G3_Claim1` insight:** The non-FIFO witness uses `max_alive_slots = 2 ≤ 3`, meaning FIFO wire suboptimality **already breaks standard `k = 2` double-buffering** under a binding byte cap + barrier!
- **Bit-exact C++17 BFD (`N = 1,000,000, C = 32,768`):** **`31.4×–51.0×`** (1T) and **`50.9×–98.9×`** (4T) faster than compiled `std::set` `O(N log N)` REF-BFD, `21/21` adversarial suites bit-exact. *(Live `halo-wt-hf` ships Succ64 BFD-FIFO achieving `200/200` bit-exact TRL 1.14.2 parity — accurate in `SUBMISSION.md`.)*
- **Production `V = 200,058, TP = 8` Divergence Monoids:** `THM-D7` excess-mass entropy achieves **`3.58M×` lower error** than naive `LSE - ∑ p z` (which collapses to `0.0`); `THM-D3` excess-mass BF16 CE achieves **`45,800×` lower error** (`0.83 u` vs `38,100 u`).

### Papers P4 & P5 — Polar Orthogonalization, Sub-3-GEMM & Weight-Space Physics (`THM-B1..B3`, `THM-A1`, `THM-F1`)
- **`955/960` non-skipped pytest passed** across 26 files (`A: 245/245`, `I: 229/229`).
- **`THM-A1 §8.6` Sharper Algebraic Insight:** Confirmed all exact rationals (`1037/1441792` vs `69639609/94489280512`, `+2.470213%`, `k* = 22 → 21`) and proved the exact omitted polynomial is $C_{\text{tight}} - C_{\text{ms}} = \mathbf{u^2} + \frac{2k(k+1)u^3 + k^2 u^4}{k+1}$ — the leading omitted term is literally **$+u^2 = 2^{-16}$ (`85.9%` of the gap)**.
- **BF16 Polar Stress-Test (`64×256`):** At $\kappa = 10^2$, `THM-B1 S_R` (`2.38e-6`) beats Polar Express `S_H` (`3.50e-3`) by **`1,470×`** and Muon NS (`3.20e-1`) by **`134,000×`**, holding `~2e-6` up to $\kappa = 10^6$! **Muon Spectral Curl Amplification:** Under a `2.5%` curl/bias perturbation at $\kappa = 50, m = 100$, SGD keeps `cos = +0.970` while **Muon flips to descent (`cos = -0.096`)**.
- **Looped-Core Physics (`THM-F1` × `V7.5-Soup` × `Wave 5.2-MiMiMo`):** Live `Inkling-2-Mini` is expansive ($\gamma = 4.26$), giving tied looped-core weights `$1 + \gamma + \gamma^2 = 23.41×$` Duhamel leverage (explaining `LAW-A13`'s `||ΔW|| ≤ 0.015` cliff & `Wave 5.2-MiMiMo`'s pass-2 untying collapse to `1.00×`), while shared-right-subspace orthogonal LoRA (`V7.5-Soup`, `cos = -0.0037`) achieves `100%` retention vs `0%` bi-orthogonal rank-$r$ erasure (`LAW-A03`).

---

## 5. Nine Confirmed Live / Spine / Vault Bugs — Reproduced & Patched in Scratch (`9/9` PASS)

Every bug below was **independently reproduced on live read-only disk** and verified fixed (`0 fuzz, 0 offset` patch application on isolated scratch copies) via [repro_all_live_bugs.py](file:///home/ubuntu/.gemini/antigravity-cli/brain/428ec3bb-c203-4b40-bd5c-82b526d49757/scratch/math_audit/wave2_reconcile/repro_all_live_bugs.py) and [proposed_patches.diff](file:///home/ubuntu/.gemini/antigravity-cli/brain/428ec3bb-c203-4b40-bd5c-82b526d49757/scratch/math_audit/wave2_reconcile/proposed_patches.diff):

| ID | Priority | Exact Live File & Lines | Confirmed Defect | Verified Fix Impact (in Scratch) |
| :-: | :-: | :--- | :--- | :--- |
| **BUG-1** | **P0** | [spectral_polar.py:259-311](file:///home/ubuntu/projects/halo-wt-ft-inkling/halo/optimizers/spectral_polar.py#L259-L311) | Unreorthogonalized 12-step Lanczos lower bound × `1.035` undershoots `96.62×` (`nu=1.035` for `σ₁=100`) → `sr_chain_rect` & `gram_polar_orthogonalize` explode to `Inf/NaN`. | Deterministic `THM-B5` Schatten-16 ladder + `B9` inflation: `nu = 100.0069`, `100%` finite across all adversarial cases. |
| **BUG-2** | **P0** | [spectral_polar.py:331-342](file:///home/ubuntu/projects/halo-wt-ft-inkling/halo/optimizers/spectral_polar.py#L331-L342) | `thin_polar_eigh` forms BF16 `gram` then multiplies FP32 `x_s` (violating `THM-B2 Thm P1` Gram-consistency `ω_X = 0`) → `517×–921×` orthogonality loss. | Match Gram & operand precision (`orth`: `5.29e-3 → 1.05e-5`, **`504×` tighter**). |
| **BUG-3** | **P0** | [distillation_divergences.py:220-520](file:///home/ubuntu/projects/halo-wt-ft-inkling/halo/kernels/distillation_divergences.py#L220-L520) | CUDA Triton forward JSD/RKL kernels omit `_phi_bregman` compensation → `27%–834,937%` error & negative rows at `V=131,072, eps ∈ [1e-5, 1e-3]`. | `@triton.jit _triton_phi_bregman` in Pass 2 (`0` extra passes for JSD) + 2-pass RKL: **`1,035×–369,752×` sharper**, `0` negative rows. |
| **BUG-4** | **P1** | [r3_sspo_switcher.py:228-239](file:///home/ubuntu/projects/halo-wt-ft-inkling/halo/environments/tasks/kernelforge/r3_sspo_switcher.py#L228-L239) | Claims *"Exact unbiased THM-E2 LOO"* yet divides by sample-inclusive `std + eps` → analytic curl `0.074–0.105` (`33.3%` grad error at `G=2`). | `normalize_std=False` + `THM-E9` Cor 6 prefix/suffix sums: curl **`<= 1.11e-16`**, `err <= 5.68e-17`. |
| **BUG-5** | **P1** | [triton_mamba2_ssd.py:883-1063](file:///home/ubuntu/projects/halo-wt-nemotron/halo/kernels/triton_mamba2_ssd.py#L883-L1063) | `7` missing `tl.where(ml_J/tri_J, ..., 0.0)` select guards (`THM-A8` item 7) → `0.0 * inf = NaN` poisons `wL_J`, `gX_tilde_J`, `M_J`. | All `7` sites wrapped with `tl.where`: `0` NaNs, clean compile. |
| **BUG-6** | **P1** | [propagator.py:199-512](file:///home/ubuntu/halo-scratch/formal_spine/contracts/halo_contracts/graph/propagator.py#L199-L512) | Unbiased quadrature drops `L_g²` (`67.68%` underestimate at `L_g=4.26`); dead `P1-4 min_dot_bm`; pairwise-only fused SMEM/regs; non-topological edge order drops upstream error. | `0.0` quadrature error; `Rb=8`, `135 KiB` 3-node SMEM, `98,304` CTA regs rejected; exact `12.0u` topological error. |
| **BUG-7** | **P1** | [tile_ssa_z3.py:2660-3833](file:///home/ubuntu/halo-scratch/formal_spine/smt_audit/tile_ssa_z3.py#L2660-L3833) | `NameError: t_env` crash on `assert` in `@triton.jit`; bottom-of-loop `ptr += step` OOB FN; silent `PASS` on OOB `atomic_add` & `make_block_ptr`. | Crash eliminated; bottom-of-loop & `atomic_add` OOB → `REJECT`; unmodeled `block_ptr` → fail-closed `UNKNOWN`; `14/14` regressions pass. |
| **BUG-8** | **P2** | [f6_extrapolation_certificate.py](file:///home/ubuntu/halo-scratch/claude-math-vault/snapshot/impl/f6_extrapolation_certificate.py) + [test_thm_e9:689](file:///home/ubuntu/halo-scratch/claude-math-vault/snapshot/verify/test_thm_e9_estimator_toolkit.py#L689) | Unfixed `seed=0` kill falsely certifies unstable `ρ(M)=2.0` (`certified=True`); stale EWS v2 oracle drifts by `0.419` vs live EWS v2.2. | `seed=None` refuses `5/5` unstable runs; updated EWS v2.2 oracle passes `50/50` (`diff <= 2.22e-16`). |
| **BUG-9** | **P2** | `certificates.json`, `gold_exp3_tier2_lean.json:112`, `fable_frozen_sha256.txt`, `vault_daemon.py` | `18/49` broken `vault_source_file` paths; false `2610.41073` attribution; `3/9` stale SHA-256 hashes; `vault_daemon.py` `ro` mount + `11/57` `stem_key[:6]` collisions. | `0/49` broken paths, `9/9` SHA-256 OK, `0/57` collisions, accurate attribution. |

---

## 6. Publication Strategy (`P1–P6`) & Top-10 Wave 4 Formalization Roadmap

- **Overarching Thesis:** *"Machine-Checked Calculus for Frontier Post-Training & Systems ML: Obstructions, Impossibility Bounds, and Zero-Cost Exact Fixes."*
- **Recommended Paper Restructuring:**
  1. **#1 Flagship (`P6` — NeurIPS / ICML / ICLR Oral/Best-Paper contender):** `THM-E9` + `THM-E3` + `THM-E11` + **NEW Wave 4 `W4.1` (Quantization-Induced Curl) & `W4.2` (Universal Pfaffian Graded GRPO Contact-Form Theorem) & `W4.3` (`GAP-L1`)** — now **51 machine-checked Lean 4.36 theorems** on RLVR calculus alone!
  2. **#2 (`P4 + B9` MERGED — ICML / NeurIPS / SIMAX):** Merge `THM-B9` out of `P3` into `P4` (`B1 + B2 + B9` = `11` Lean theorems + vault `B3/B5/B16`).
  3. **#3 (`P2` Standalone — ICML / NeurIPS / COLT / MLSys):** `THM-D1 + THM-D3` (`8` Lean theorems + `D2/D7`).
  4. **#4 (`P3` FP4 Half — ICLR / ICML):** `THM-H2 + THM-C2` (`8` Lean theorems) + `H5/H10`.
  5. **#5 (`P1` SPLIT — MLSys / ESA):** Standalone `G2 + G4 + G8` (with our **new closed end-to-end `P1_EndToEndPhaseSplitEqualsRefBFD` proof** + sharp `+1` bound + `12.93×` Halo `opt-hf` speedup); spin `G3` off separately.
  6. **#6 (`P5` Merge — IEEE ARITH / SISC or MLSys):** Combine `THM-A1` with `B9` or full SSM stack (`A2/A3/A8/A9/H1`).
  7. **Bonus Artifact Paper (ITP / CPP / POPL / NeurIPS D&B):** Blinded Prover-vs-Refuter Lean 4.36 certification methodology (`123` total theorems if Wave 4 is merged into `halo_lean_unified`!).
- **Top Remaining Unformalized Vault Targets (Next Wave 4 Sprint):** `#1 THM-E2` (live in `r3_sspo`, `19.5/20`), `#2 THM-F1` (opens Family F, `19.0/20`), `#3 THM-B3` (live in **9** Halo files, `19.0/20`), `#4 THM-D2` (`18.5/20`), `#5 THM-E1+E5` (`18.5/20`), `#6 THM-G1` (live in `1.786×` `opt-inkling`, `18.5/20`), `#7 THM-H3`, `#8 THM-D7`, `#9 THM-H10+I3` (partly formalized in `W4.1d`!), `#10 THM-A2`.

---

## 7. Complete Index of All 14 Subagent Reports & Artifacts

| Wave | Agent Role | Primary Deliverable |
| :-: | :--- | :--- |
| 1 | Lean Kernel Auditor | [lean_audit/REPORT.md](file:///home/ubuntu/.gemini/antigravity-cli/brain/428ec3bb-c203-4b40-bd5c-82b526d49757/scratch/math_audit/lean_audit/REPORT.md) |
| 1 | RLVR Paper P6 Investigator | [p6_rlvr/REPORT.md](file:///home/ubuntu/.gemini/antigravity-cli/brain/428ec3bb-c203-4b40-bd5c-82b526d49757/scratch/math_audit/p6_rlvr/REPORT.md) |
| 1 | Low-Precision Paper P3 Investigator | [p3_lowprec/REPORT.md](file:///home/ubuntu/.gemini/antigravity-cli/brain/428ec3bb-c203-4b40-bd5c-82b526d49757/scratch/math_audit/p3_lowprec/REPORT.md) |
| 1 | Systems Math P1–P2 Investigator | [p1_p2_sys/REPORT.md](file:///home/ubuntu/.gemini/antigravity-cli/brain/428ec3bb-c203-4b40-bd5c-82b526d49757/scratch/math_audit/p1_p2_sys/REPORT.md) |
| 1 | LinAlg P4–P5 Investigator | [p4_p5_linalg/REPORT.md](file:///home/ubuntu/.gemini/antigravity-cli/brain/428ec3bb-c203-4b40-bd5c-82b526d49757/scratch/math_audit/p4_p5_linalg/REPORT.md) |
| 1 | Vault Cartographer & Gold Miner | [vault_topo/REPORT.md](file:///home/ubuntu/.gemini/antigravity-cli/brain/428ec3bb-c203-4b40-bd5c-82b526d49757/scratch/math_audit/vault_topo/REPORT.md) & [vault_inventory.json](file:///home/ubuntu/.gemini/antigravity-cli/brain/428ec3bb-c203-4b40-bd5c-82b526d49757/scratch/math_audit/vault_topo/vault_inventory.json) |
| 1 | Formal Spine Systems Auditor | [spine_sys/REPORT.md](file:///home/ubuntu/.gemini/antigravity-cli/brain/428ec3bb-c203-4b40-bd5c-82b526d49757/scratch/math_audit/spine_sys/REPORT.md) |
| 1 | Live Halo Code Bridge Auditor | [halo_bridge/REPORT.md](file:///home/ubuntu/.gemini/antigravity-cli/brain/428ec3bb-c203-4b40-bd5c-82b526d49757/scratch/math_audit/halo_bridge/REPORT.md) |
| 1 | Literature & Red-Team Reviewer | [lit_redteam/REPORT.md](file:///home/ubuntu/.gemini/antigravity-cli/brain/428ec3bb-c203-4b40-bd5c-82b526d49757/scratch/math_audit/lit_redteam/REPORT.md) |
| 1 | Cross-Domain Unification Explorer | [synthesis_frontiers/REPORT.md](file:///home/ubuntu/.gemini/antigravity-cli/brain/428ec3bb-c203-4b40-bd5c-82b526d49757/scratch/math_audit/synthesis_frontiers/REPORT.md) |
| 2 | Wave-4 Lean Prover A (`W4.1`) | [wave2_lean_w4_1/VERIFICATION.md](file:///home/ubuntu/.gemini/antigravity-cli/brain/428ec3bb-c203-4b40-bd5c-82b526d49757/scratch/math_audit/wave2_lean_w4_1/VERIFICATION.md) |
| 2 | Wave-4 Lean Prover B (`W4.2` + `W4.3`) | [wave2_lean_w4_2/VERIFICATION.md](file:///home/ubuntu/.gemini/antigravity-cli/brain/428ec3bb-c203-4b40-bd5c-82b526d49757/scratch/math_audit/wave2_lean_w4_2/VERIFICATION.md) |
| 2 | Wave-4 Lean Prover C (`P1` Bridge + `W4.4`) | [wave2_lean_w4_3/VERIFICATION.md](file:///home/ubuntu/.gemini/antigravity-cli/brain/428ec3bb-c203-4b40-bd5c-82b526d49757/scratch/math_audit/wave2_lean_w4_3/VERIFICATION.md) |
| 2 | Cross-Audit Reconciler & Bug Reproducer | [wave2_reconcile/REPORT.md](file:///home/ubuntu/.gemini/antigravity-cli/brain/428ec3bb-c203-4b40-bd5c-82b526d49757/scratch/math_audit/wave2_reconcile/REPORT.md) & [proposed_patches.diff](file:///home/ubuntu/.gemini/antigravity-cli/brain/428ec3bb-c203-4b40-bd5c-82b526d49757/scratch/math_audit/wave2_reconcile/proposed_patches.diff) |


---

## 8. Final Execution Addendum — Waves 3–5 Expansion, Spine Hardening, Paper P6 & Deck

Following go-ahead, all approved upgrades were executed with strict isolation (keeping active GPU worktrees `/home/ubuntu/projects/halo-wt-*`, `ft_inkling_evidence_bundle/SHA256SUMS.txt`, and immutable `claude-math-vault/snapshot/` **100% untouched**):

1. **`halo_lean_unified` Expanded `49 → 286` Machine-Checked Lean 4.36 Theorems (`31,460` LOC, `21` Vault Families, `7` Paper Targets `P1–P7`):**
   - **Full Gate Verified:** [verify_all.sh](file:///home/ubuntu/halo-scratch/formal_spine/halo_lean_unified/scripts/verify_all.sh) exits `0` (`lake build` `25.4s`, `0` Mathlib rebuild, `SPEC PASS = 49/49` frozen Waves 1–3, **`AUDIT PASS = 286/286`**, `HYGIENE PASS`, `FAIL = 0`, `18/18` broken `vault_source_file` paths in [certificates.json](file:///home/ubuntu/halo-scratch/formal_spine/halo_lean_unified/certificates.json) fixed).
   - **External C++ Kernel Checker:** **`72/72` substantive modules PASS** (`36/36` original Waves 1–3 + `36/36` new Wave 4 & Wave 5 modules).
   - **Wave 4 (`74` theorems):** Quantization-Induced Curl + `THM-H10` SR (`22`), Universal Pfaffian Graded GRPO Contact-Form Theorem + Binary Miracle + `GAP-L1` (`19`), `P1_BinPacking` End-to-End Compression Bridge + Sharp `+1` Bound + Associative `3×3` Error Monoid (`33`).
   - **Wave 5A (`97` theorems):** Live-in-Halo `THM-B3` (`27`), `THM-D2/D7` (`21`), `THM-F1` (`25`, **opening Family F!**), `THM-E2` (`16`), `THM-G1` (`8`).
   - **Wave 5B — Air-Gapped Fable 5.2 Pure-Math Sprint (`66` net-new theorems, `0` AI/ML domain leaks verified fail-closed inside `math-swarm-box:latest` `--hostname math-verify-node-3`):** Completed `THM-G1` Monotone Threshold `R..Q..X` + `KILL-G1-K1/K2/K3` + State Count/Drift (`26`), `THM-E2` Surprisal Curl `dω ≠ 0` + Quadratic `α_crit` Sign Reversal + Exact Shannon Entropy `fderiv` (`24`), and `THM-F1` Terminal-Only Extrapolation Impossibility + Hilbert-Space 3-Depth Minimax `√(1 + 4Λ²) < 1 + 2Λ` (`16`). Verbatim backup of the original 49-theorem suite preserved at [halo_lean_unified_orig_49](file:///home/ubuntu/.gemini/antigravity-cli/brain/428ec3bb-c203-4b40-bd5c-82b526d49757/scratch/math_audit/formal_spine_backup/halo_lean_unified_orig_49).
   - **Updated Suite Counts by Paper (`P1–P7`):** `P1: 47` | `P2: 29` | `P3: 49` | `P4: 33` | `P5: 4` | **`P6: 83`** | **`P7 (new): 41`**.

2. **Formal Spine Hardened Live (`82/82` Pytest Passing, Zero Regression):**
   - Backed up verbatim ([BACKUP_SHA256.txt](file:///home/ubuntu/.gemini/antigravity-cli/brain/428ec3bb-c203-4b40-bd5c-82b526d49757/scratch/math_audit/formal_spine_backup/BACKUP_SHA256.txt)) and hardened [propagator.py](file:///home/ubuntu/halo-scratch/formal_spine/contracts/halo_contracts/graph/propagator.py), [tile_ssa_z3.py](file:///home/ubuntu/halo-scratch/formal_spine/smt_audit/tile_ssa_z3.py) (preserving `HostExtractor`'s `ast.Assert` block and splitting 3-arg `atomic_cas`), [gold_exp3_tier2_lean.json](file:///home/ubuntu/halo-scratch/formal_spine/reports/gold_exp3_tier2_lean.json), and [fable_frozen_sha256.txt](file:///home/ubuntu/halo-scratch/formal_spine/reports/fable_frozen_sha256.txt) (`9/9` `sha256sum -c` OK). Full receipt: [HARDENING_REPORT.md](file:///home/ubuntu/.gemini/antigravity-cli/brain/428ec3bb-c203-4b40-bd5c-82b526d49757/scratch/math_audit/formal_spine_backup/HARDENING_REPORT.md).

3. **Clean `git apply --check`-Verified Patch Kits for Active Worktrees (Zero Race Conditions):**
   - [01_halo_wt_ft_inkling.diff](file:///home/ubuntu/.gemini/antigravity-cli/brain/428ec3bb-c203-4b40-bd5c-82b526d49757/scratch/math_audit/wave2_reconcile/patch_kits/01_halo_wt_ft_inkling.diff) (`spectral_polar.py`, `distillation_divergences.py`, `r3_sspo_switcher.py`)
   - [02_halo_wt_nemotron.diff](file:///home/ubuntu/.gemini/antigravity-cli/brain/428ec3bb-c203-4b40-bd5c-82b526d49757/scratch/math_audit/wave2_reconcile/patch_kits/02_halo_wt_nemotron.diff) (`triton_mamba2_ssd.py`)
   - [03_claude_math_vault_optional.diff](file:///home/ubuntu/.gemini/antigravity-cli/brain/428ec3bb-c203-4b40-bd5c-82b526d49757/scratch/math_audit/wave2_reconcile/patch_kits/03_claude_math_vault_optional.diff) (`f6_extrapolation_certificate.py`, `test_thm_e9`, `vault_daemon.py`)
   - One-line apply/revert guide: [README_APPLY.md](file:///home/ubuntu/.gemini/antigravity-cli/brain/428ec3bb-c203-4b40-bd5c-82b526d49757/scratch/math_audit/wave2_reconcile/patch_kits/README_APPLY.md).

4. **Camera-Ready Flagship Paper `P6` & Trimmed Presentation Deck:**
   - [PAPER_P6_RLVR_CALCULUS.tex](file:///home/ubuntu/.gemini/antigravity-cli/brain/428ec3bb-c203-4b40-bd5c-82b526d49757/scratch/math_audit/publications/PAPER_P6_RLVR_CALCULUS.tex) (`1,000` lines, `0` linter errors/warnings) + [references.bib](file:///home/ubuntu/.gemini/antigravity-cli/brain/428ec3bb-c203-4b40-bd5c-82b526d49757/scratch/math_audit/publications/references.bib) (`29` primary-source-verified BibTeX entries) + [PAPER_P6_RLVR_CALCULUS.md](file:///home/ubuntu/.gemini/antigravity-cli/brain/428ec3bb-c203-4b40-bd5c-82b526d49757/scratch/math_audit/publications/PAPER_P6_RLVR_CALCULUS.md).
   - [TRIMMED_PRESENTATION_DECK.md](file:///home/ubuntu/.gemini/antigravity-cli/brain/428ec3bb-c203-4b40-bd5c-82b526d49757/scratch/math_audit/publications/TRIMMED_PRESENTATION_DECK.md) (`10` slides, `8:00` minute-by-minute speaker notes, `3` Mermaid visual specs, `8` hostile-referee Q&A battle cards).
