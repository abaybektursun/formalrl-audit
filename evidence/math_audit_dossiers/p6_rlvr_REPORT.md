# Paper P6 Mathematical & Empirical Audit Report
## *Exact Leave-One-Out Policy Gradients & Non-Exact 1-Form Obstructions in RLVR*
**Scope:** `THM-E9` (`Wave1/E9`), `THM-E3` (`Wave3/Q2`), `THM-E11` (`Wave3/Q3`), and Vault Family E (`THM-E1, E2, E3, E5, E9, E11, E13, E14` + all 18 `KILL-E*` files + `impl/e*.py` + `verify/test_thm_e*.py`).
**Audit Date:** 2026-12-10
**Safety Compliance:** `/home/ubuntu/halo-scratch/` and `/home/ubuntu/projects/` treated strictly read-only (`PYTHONDONTWRITEBYTECODE=1`, pytest cache redirected to scratch). All scripts, JSON receipts, logs, and this report reside in `/home/ubuntu/.gemini/antigravity-cli/brain/428ec3bb-c203-4b40-bd5c-82b526d49757/scratch/math_audit/p6_rlvr/`.

---

## Executive Verdict

| Pillar | Lean 4.36 Certification | Independent Exact Symbolic/Rational Verification | Empirical / Realistic RLVR Stress-Test | Overall Epistemic Verdict |
| :--- | :---: | :---: | :---: | :--- |
| **Claim A:** Adaptive Length Penalties (`THM-E9` / `Wave1/E9`) | **4/4 PROVEN_LEAN** (standard axioms only) | **100% CONFIRMED** (`dJ ∧ dEL = -1/27`, Stokes work `diff = 2.08e-17`); **NEW BONUS:** GRPO `std`-norm has curl `-2√2/27 ≠ 0` on graded rewards (`-137.9×` reversal) | **CONFIRMED WITH CRUCIAL REFEREE NUANCE:** Single-context naive LOO-ALP has an integrating factor (Lyapunov $\Psi$, cannot cycle, yet descends $U$); multi-context ($B \ge 2$) is Frobenius non-integrable ($\omega \wedge d\omega = \frac{\beta(2\beta+1)}{972} \ne 0$) and produces a true **Hopf limit cycle** (`5.99` full orbits in $G=4$ SGD!) | **ROCK-SOLID** — tighten prose to distinguish single-context exactness vs multi-context cycling |
| **Claim B:** Stale Replay & Covariance Gates (`THM-E3` / `Wave3/Q2` / `THM-E13`) | **3/3 PROVEN_LEAN** (standard axioms only) | **100% EXACT RATIONAL MATCH:** AR3PO graded = **`-708/125 = -5.664`**; Clip-Cov (`batchcov`) = **`-4183306709/400000000 = -10.4582667725`** (`E[U]_0 = -37649760381/2000000000000`); flat drift `±6381/320000`; `nat` = `-17.3236` | **HONEST REALISTIC KERNELFORGE PICTURE:** Generic 8-arm speedup prompts rarely reverse under AR3PO (`0%`) or Clip-Cov at $r=2\times 10^{-3}$ (`0%`, min cos `0.538`), **BUT** structured Safe-vs-Fused kernel dilemmas reverse AR3PO (`-1.00` to `-16.38` at $G=4$, `-2.80` at $G=8$), ExGRPO naive-IS blows up MSE `1.62–4.80×`, and Clip-Cov at $r \ge 0.05$ reverses `2.5–22.5%` of generic prompts. `E13 budget_gate` (`ρ=0.1`) achieves `0%` reversals (`min cos = 0.9935`) | **ROCK-SOLID** — scope `-10.46` (`r=0.25`) & `-5.66` (`gap=0.001`) honestly alongside scaling laws |
| **Claim C:** Prefix-Tree BLUP Shrinkage (`THM-E11` / `Wave3/Q3` / `E14`) | **3/3 PROVEN_LEAN** (standard axioms only) | **100% EXACT MATCH:** Exact symbolic excess `(4k+5)/(192(2k+1)²)` at $G=3$ (`+50%` at $k=0$, `+5.2%` at $k=2$), verified for $G=3,4,5,8$; future-branch leakage bias = **`-1/54`** (`16.67%` relative) | **CONFIRMED:** `impl/e9,e11,e14` unbiased to `1.39e-16`; `BLUP(k=2)` slashes late loss `4–6×` (still `+4.9–6.4%` on realistic late batches); `E14` cuts `KILL-E11` adversary `1.2985× -> 1.0294×` (and `1.629× -> 1.050×` at $G=16$) but drops early-gain retention to `69.4%` on LLM-peaked policies (`KILL-E14`); cross-fit `F2` fails loud-context mixes (`1.0865×`, worse than every fixed $k$) | **ROCK-SOLID** — note tabular/node-local scope of `Q3.1–Q3.2` and `KILL-E14` peaked-policy trade-off |
| **Vault Code & Metadata Audit** | **10/10 SPEC+AUDIT PASS** | **2 Concrete Defects Caught:** (1) `test_thm_e9_estimator_toolkit.py::test_ews_v2_matches_independent_oracle` **FAILS** (`393/394` pass; stale v2 oracle vs v2.2 impl default); (2) `certificates.json` has broken `vault_source_file` path for all 4 `THM-E9` rows (`THM-E9-length-penalised-policy-gradient.md` does not exist; real file is `THM-E9-estimator-toolkit.md`) | E14 scratch test suite (`51/51` pass in `3.73s`). All core `THM-E1, E2, E3, E5, E11, E13` test suites pass `100%` (`344/344`). | **2 MINOR HYGIENE BUGS TO FIX** before camera-ready artifact release |

---

## 1. Complete Inventory & Verification Suite Results

### 1.1 Lean 4.36 Unified Certification Audit (Paper P6: 10/10 Declarations)

All 10 Paper P6 declarations in [`HaloUnified`](file:///home/ubuntu/halo-scratch/formal_spine/halo_lean_unified/HaloUnified/Audit/CheckSpecs.lean#L11-L100) were inspected line by line across Core, Statements, Proofs, and Audit files:

| Wave | Module | Declaration | Spec Match & Axioms | `certificates.json` Vault Path Check |
| :---: | :--- | :--- | :---: | :--- |
| Wave 1 | [`Wave1/Proofs/E9.lean`](file:///home/ubuntu/halo-scratch/formal_spine/halo_lean_unified/HaloUnified/Wave1/Proofs/E9.lean#L332-L574) | `E9_TheoremLP` | PASS `{propext, Classical.choice, Quot.sound}` | **BROKEN PATH** (`THM-E9-length-penalised-policy-gradient.md` missing; real file [`THM-E9-estimator-toolkit.md`](file:///home/ubuntu/halo-scratch/claude-math-vault/snapshot/theorems/THM-E9-estimator-toolkit.md)) |
| Wave 1 | [`Wave1/Proofs/E9.lean`](file:///home/ubuntu/halo-scratch/formal_spine/halo_lean_unified/HaloUnified/Wave1/Proofs/E9.lean#L361-L440) | `E9_NaiveFieldExpectation` | PASS `{propext, Classical.choice, Quot.sound}` | **BROKEN PATH** (same) |
| Wave 1 | [`Wave1/Proofs/E9.lean`](file:///home/ubuntu/halo-scratch/formal_spine/halo_lean_unified/HaloUnified/Wave1/Proofs/E9.lean#L443-L490) | `E9_NonExactOneForm` | PASS `{propext, Classical.choice, Quot.sound}` | **BROKEN PATH** (same) |
| Wave 1 | [`Wave1/Proofs/E9.lean`](file:///home/ubuntu/halo-scratch/formal_spine/halo_lean_unified/HaloUnified/Wave1/Proofs/E9.lean#L509-L574) | `E9_ConcreteWitness` | PASS `{propext, Classical.choice, Quot.sound}` | **BROKEN PATH** (same) |
| Wave 3 | [`Wave3/Proofs/Q2_ReweightedScoreFields.lean`](file:///home/ubuntu/halo-scratch/formal_spine/halo_lean_unified/HaloUnified/Wave3/Proofs/Q2_ReweightedScoreFields.lean#L195-L246) | `Q2_GatedReweightingPotential` | PASS `{propext, Classical.choice, Quot.sound}` | OK ([`THM-E3-stale-replay-cov-gate.md`](file:///home/ubuntu/halo-scratch/claude-math-vault/snapshot/theorems/THM-E3-stale-replay-cov-gate.md)) |
| Wave 3 | [`Wave3/Proofs/Q2_ReweightedScoreFields.lean`](file:///home/ubuntu/halo-scratch/formal_spine/halo_lean_unified/HaloUnified/Wave3/Proofs/Q2_ReweightedScoreFields.lean#L405-L443) | `Q2_CovarianceGateReversal` | PASS `{propext, Classical.choice, Quot.sound}` (uses kernel-checked `decide +kernel`, zero `native_decide`) | OK |
| Wave 3 | [`Wave3/Proofs/Q2_ReweightedScoreFields.lean`](file:///home/ubuntu/halo-scratch/formal_spine/halo_lean_unified/HaloUnified/Wave3/Proofs/Q2_ReweightedScoreFields.lean#L696-L715) | `Q2_TruncationFrontierAndGuardImpossibility` | PASS `{propext, Classical.choice, Quot.sound}` | OK |
| Wave 3 | [`Wave3/Proofs/Q3_ShrinkageImpossibility.lean`](file:///home/ubuntu/halo-scratch/formal_spine/halo_lean_unified/HaloUnified/Wave3/Proofs/Q3_ShrinkageImpossibility.lean#L224-L244) | `Q3_BLUPExactUnbiasednessAndRiskDecomposition` | PASS `{propext, Classical.choice, Quot.sound}` | OK ([`THM-E11-tree-td-switch.md`](file:///home/ubuntu/halo-scratch/claude-math-vault/snapshot/theorems/THM-E11-tree-td-switch.md)) |
| Wave 3 | [`Wave3/Proofs/Q3_ShrinkageImpossibility.lean`](file:///home/ubuntu/halo-scratch/formal_spine/halo_lean_unified/HaloUnified/Wave3/Proofs/Q3_ShrinkageImpossibility.lean#L363-L386) | `Q3_UniformShrinkageImpossibility` | PASS `{propext, Classical.choice, Quot.sound}` | OK |
| Wave 3 | [`Wave3/Proofs/Q3_ShrinkageImpossibility.lean`](file:///home/ubuntu/halo-scratch/formal_spine/halo_lean_unified/HaloUnified/Wave3/Proofs/Q3_ShrinkageImpossibility.lean#L389-L402) | `Q3_RadixFutureLeakageBias` | PASS `{propext, Classical.choice, Quot.sound}` | OK |

### 1.2 Existing Vault Family E Verification Suite Execution

Executed `/home/ubuntu/halo-cpu-venv/bin/python3 -m pytest -v` (with `PYTHONPATH` supplying `impl/`, `verify/`, and `hypothesis` from `formal_spine/.venv`) on all 7 `verify/test_thm_e*.py` suites plus the 2 Wave-5 E14 test files. Full log: [`pytest_family_e.log`](file:///home/ubuntu/.gemini/antigravity-cli/brain/428ec3bb-c203-4b40-bd5c-82b526d49757/scratch/math_audit/p6_rlvr/pytest_family_e.log).

| Test Suite | Passed | Failed | Notes |
| :--- | :---: | :---: | :--- |
| [`test_thm_e1_unbiased_baselines_shrinkage_tilt.py`](file:///home/ubuntu/halo-scratch/claude-math-vault/snapshot/verify/test_thm_e1_unbiased_baselines_shrinkage_tilt.py) | **53** | 0 | Requires `hypothesis` |
| [`test_thm_e2_prefix_tree_rb_entropy_field.py`](file:///home/ubuntu/halo-scratch/claude-math-vault/snapshot/verify/test_thm_e2_prefix_tree_rb_entropy_field.py) | **63** | 0 | Requires `hypothesis` |
| [`test_thm_e3_stale_replay_cov_gate.py`](file:///home/ubuntu/halo-scratch/claude-math-vault/snapshot/verify/test_thm_e3_stale_replay_cov_gate.py) | **77** | 0 | All T1–T2, F0–F10, G0–G7, FP-E3 checks |
| [`test_thm_e5_ews_crossfit_shrinkage.py`](file:///home/ubuntu/halo-scratch/claude-math-vault/snapshot/verify/test_thm_e5_ews_crossfit_shrinkage.py) | **68** | 0 | Pins `split=None, c_near=None` for v2 oracle |
| [`test_thm_e9_estimator_toolkit.py`](file:///home/ubuntu/halo-scratch/claude-math-vault/snapshot/verify/test_thm_e9_estimator_toolkit.py) | **49** | **1** | **LIVE FAILURE:** `test_ews_v2_matches_independent_oracle` (47.44s) |
| [`test_thm_e11_tree_td_switch.py`](file:///home/ubuntu/halo-scratch/claude-math-vault/snapshot/verify/test_thm_e11_tree_td_switch.py) | **42** | 0 | Includes structural-$k$ bias & adversary pins |
| [`test_thm_e13_energy_replay_gate.py`](file:///home/ubuntu/halo-scratch/claude-math-vault/snapshot/verify/test_thm_e13_energy_replay_gate.py) | **41** | 0 | HH, DLT priority, pathwise `budget_gate` |
| **Subtotal (`verify/test_thm_e*.py`)** | **393** | **1** | **Total runtime: 78.85 s** (31.4 s excl. failing fuzz shrink) |
| E14 scratch tests (`test_impl_e14.py` + `test_e14_guard.py`) | **51** | 0 | **Total runtime: 3.73 s** |
| **Grand Total Family E** | **444** | **1** | **99.78% pass** (1 stale-oracle test defect) |

**Root Cause of the Single Failure (`test_thm_e9_estimator_toolkit.py:689-693`):**
`impl/e5_ews_crossfit_shrinkage.py` was upgraded from EWS v2 to EWS v2.2 by default (adding the v2.1 `split=0.5` all-equal-peers gate and v2.2 `c_near=2.0` mixed-peer plausibility gate). Consequently, `e9.advantages(R, gid, W=W, stein=True)` runs EWS v2.2, whereas the merged Hypothesis test `test_ews_v2_matches_independent_oracle` still compares it against `o_ews_v2` (which omits both gates). Hypothesis immediately shrinks to a batch of all-zero groups where v2.2 sets $\lambda=0$ (`A=0.0`) while v2 shrinks toward $t \approx 0.030$. This is a **test-oracle drift defect**, NOT a math bug (all Theorem LP, tree-TD, replay, and EWS unbiasedness tests pass 100%).

---

## 2. Claim A Deep Audit: Adaptive Length Penalties (`THM-E9` / `Wave1/E9`) & GRPO `std`-Normalization

**Verification scripts & receipts:**
- [`verify_claim_a_length_oneform.py`](file:///home/ubuntu/.gemini/antigravity-cli/brain/428ec3bb-c203-4b40-bd5c-82b526d49757/scratch/math_audit/p6_rlvr/verify_claim_a_length_oneform.py) → [`claim_a_results.json`](file:///home/ubuntu/.gemini/antigravity-cli/brain/428ec3bb-c203-4b40-bd5c-82b526d49757/scratch/math_audit/p6_rlvr/claim_a_results.json)
- [`verify_claim_a_limit_cycle.py`](file:///home/ubuntu/.gemini/antigravity-cli/brain/428ec3bb-c203-4b40-bd5c-82b526d49757/scratch/math_audit/p6_rlvr/verify_claim_a_limit_cycle.py) → [`claim_a_limit_cycle.json`](file:///home/ubuntu/.gemini/antigravity-cli/brain/428ec3bb-c203-4b40-bd5c-82b526d49757/scratch/math_audit/p6_rlvr/claim_a_limit_cycle.json)

### 2.1 Lean Formalization vs Continuous Differential 1-Form (`dω ≠ 0`)

- **Theorem LP (`E9_TheoremLP`):** For any finite trajectory space $\Omega$, any real normed parameter space $E$, any $G \ge 2$, and any $\tau_{-g}$-measurable baseline $b_g$, the LOO U-statistic advantage
  $$A^{\text{LP}}_g = \bigl(1 - \beta \ell_1 \bar{L}_{-g}\bigr)(R_g - b_g) - \beta\bigl(\ell_0 + \ell_1 \bar{R}_{-g}\bigr)\bigl(L_g - \bar{L}_{-g}\bigr)$$
  has exact expected policy gradient $D_\theta U(\theta)$ for the scalar objective $U(\theta) = J(\theta) - \beta(\ell_0 + \ell_1 J(\theta))\mathbb{E}[L](\theta)$.
- **Naive Frozen-Weight 1-Form (`E9_NaiveFieldExpectation` & `E9_NonExactOneForm`):** Dropping $(1 - \beta\ell_1 \bar{L}_{-g})$ yields the exact 1-form
  $$\omega(\theta) = dJ(\theta) - \beta(\ell_0 + \ell_1 J(\theta))\,d\mathbb{E}[L](\theta).$$
  In Lean, non-exactness is formalized coordinate-free on arbitrary Banach/normed space $E$ via Clairaut–Schwarz symmetry of second Fréchet derivatives (`ContDiffAt.isSymmSndFDerivAt`): if $dU = \omega$ locally for some $C^2$ scalar $U$, then the antisymmetric part of $D\omega(\theta)(u, v)$ must vanish, giving
  $$d\omega(u, v) = -\beta\ell_1\bigl(dJ(u)\,d\mathbb{E}[L](v) - dJ(v)\,d\mathbb{E}[L](u)\bigr) = 0.$$
- **Exact Vanishing Conditions:** $d\omega \equiv 0$ if and only if **(i)** $\beta = 0$, **(ii)** $\ell_1 = 0$ (non-adaptive constant length penalty), or **(iii)** $dJ \wedge d\mathbb{E}[L] \equiv 0$ (local functional dependence between $J(\theta)$ and $\mathbb{E}[L](\theta)$, e.g., 1D policy or 2-trajectory space where $L$ is affine in $R$).
- **Independent SymPy Check of Lean Witness (`softmax3`, $R=(1,0,0), L=(1,2,3)$):**
  - $dJ(0,0) = (\frac{2}{9}, -\frac{1}{9})$, $d\mathbb{E}[L](0,0) = (-\frac{1}{3}, 0)$, so $(dJ \wedge d\mathbb{E}[L])(0,0) = -\frac{1}{27}$ and $\operatorname{curl}(\omega)(0,0) = +\frac{\beta \ell_1}{27}$.
  - Globally: $(dJ \wedge d\mathbb{E}[L])(\theta_1, \theta_2) = -\frac{e^{\theta_1 + \theta_2}}{(e^{\theta_1} + e^{\theta_2} + 1)^3} < 0$ **everywhere on $\mathbb{R}^2$**!
  - **Stokes' Theorem Closed-Loop Work** on circle $\|\theta\| = 1.5$ ($\beta = 0.25, \ell_0 = 0, \ell_1 = 1$):
    $$\oint_{\|\theta\|=1.5} \omega_{\text{naive}} = +4.708041846830 \times 10^{-2}, \qquad \iint_{\|\theta\|\le 1.5} d\omega_{\text{naive}} = +4.708041846830 \times 10^{-2} \quad (\text{diff} = 2.08 \times 10^{-17}),$$
    whereas $\oint_{\|\theta\|=1.5} dU_{\text{LP}} = 0.000000000000$.

### 2.2 CRITICAL REFEREE FINDING: Single-Context Integrating Factor vs Multi-Context Non-Integrability & True Hopf Limit Cycles

> [!IMPORTANT]
> **A sharp differential-geometry referee can attack any sloppy claim that "$d\omega \ne 0$ immediately causes single-prompt cycling":**
> For a **single context** ($B = 1$) with $\Lambda(J) := \beta(\ell_0 + \ell_1 J) > 0$, $\omega = dJ - \Lambda(J)\,d\mathbb{E}[L]$ satisfies **Frobenius integrability** identically ($\omega \wedge d\omega \equiv 0$) and admits the exact positive integrating factor $1/\Lambda(J)$:
> $$\omega(\theta) = \Lambda(J(\theta)) \cdot d\Psi(\theta), \qquad \Psi(\theta) := \frac{1}{\beta\ell_1}\ln(\ell_0 + \ell_1 J(\theta)) - \mathbb{E}[L](\theta).$$
> Consequently, single-context continuous-time ascent $\dot\theta = \omega(\theta)$ has $\frac{d}{dt}\Psi(\theta(t)) = \Lambda(J)\|\nabla\Psi\|^2 \ge 0$, so **single-context continuous flow CANNOT cycle!**

What **DOES** break — verified rigorously by our simulations:
1. **Even on a SINGLE context ($B=1$) with $\beta L_{\max} < 1$ ($\partial U / \partial J > 0$ everywhere), naive ALP descends the target $U$ and converges to the wrong policy:**
   - CoT regime $R=(1,0,0), L=(3,1,2), \beta=0.28$ ($\beta L_{\max}=0.84 < 1$): $\cos(\omega_{\text{naive}}, \nabla U)$ reaches **`-0.990572`** at $\theta = (3, -3)$; naive ODE **decreases $U$** ($\Delta U = -0.002770$) while Theorem LP increases $U$ ($\Delta U = +0.000824$).
   - Equilibrium inversion $R=(1.0, 0.6, 0.0), L=(4.0, 1.0, 2.0), \beta=0.16$ ($\beta L_{\max}=0.64 < 1$): naive ALP converges to the wrong interior stochastic policy $p_0 = \frac{7}{12}$ ($U = 0.4667$, ODE reaches $0.4645$), whereas Theorem LP converges to the true optimum $p_0^* = \frac{1}{8}$ ($U_{\max} = 0.5070$, ODE reaches $0.5050$).
2. **With MULTIPLE contexts sharing parameters ($B \ge 2$, actual mini-batch RLVR), Frobenius integrability FAILS STRICTLY:**
   - Explicit $B = 2$ contexts on $\mathbb{R}^3$: exact SymPy helicity 3-form at $\theta = 0$ is
     $$\omega_{\text{batch}} \wedge d\omega_{\text{batch}} = \frac{\beta(2\beta + 1)}{972}\,d\theta_1 \wedge d\theta_2 \wedge d\theta_3 \ne 0.$$
     **No integrating factor $\mu(\theta)$ exists, even locally.**
3. **Constructive Supercritical Hopf Limit Cycle in Continuous ODE AND Discrete $G = 4$ Stochastic Policy-Gradient SGD (`verify_claim_a_limit_cycle.py`):**
   - Minimal system: $B = 3$ rotationally symmetric 3-action softmax contexts sharing $\theta \in \mathbb{R}^2$, $R=(1,0,0), L=(0.2, 1.0, 0.0), \beta = 0.90$ ($\beta L_{\max} = 0.90 < 1 \implies \partial U_q/\partial J_q \ge 0.10 > 0$ **everywhere**), $c = (-0.8, 0, 0)$, with standard conservative KL-to-reference penalty $\beta_{\text{KL}} = 0.23568$.
   - At $\theta = 0$: $D\omega_{\text{naive}}(0)$ has unstable spiral eigenvalues **`+0.025066 ± 0.086003 i`** (`curl = -0.172007`), whereas $D(\nabla U_{\text{LP}})(0)$ is real, symmetric, negative-definite (`-0.009755, -0.009755`, `curl = 0`).
   - **Continuous ODE (`t ∈ [0, 600]`):** Starting from INSIDE ($r_0 = 0.15$) OR OUTSIDE ($r_0 = 0.85, 1.20$), naive ALP converges onto the **exact same stable periodic limit cycle** $r \in [0.47592, 0.61043]$ (`2.93` full revolutions per $\Delta t = 300$, period $T \approx 102.4$), doing strictly positive closed-loop work **`∮ ω_naive · dθ = +0.12528272`** per orbit (`U_KL` mean `0.107211`). Theorem LP converges monotonically (`min dU = +3.20e-10 > 0`) to $\theta = 0$ with `U_KL = 0.109984` and zero closed-loop work.
   - **Discrete $G = 4$ LOO Stochastic Policy-Gradient SGD (`lr = 0.08`, 10,000 steps):** Across steps `2000..10000`, naive ALP completes **`5.99` full orbital revolutions** (`mean r = 0.5548`, `mean U_KL = 0.106464`) and NEVER converges, whereas Theorem LP converges cleanly around the maximum (`0.69` random-walk angle drift, `mean U_KL = 0.109406`).

### 2.3 Published Adaptive Length Penalties (Exact Enumeration at $G = 3, \beta = 0.2$)

| Rule | Exact `curl(0.2, -0.3)` | Closed-Loop Work $\oint_{\|\theta\|=1} F \cdot d\theta$ | Exact Gradient Field? |
| :--- | :---: | :---: | :---: |
| **`THM-E9` Theorem LP (exact chain-rule LOO)** | `+2.08e-11` (FD floor; `0` exact) | `+2.78e-17` | **YES** ($\nabla U$) |
| Naive LOO length penalty (missing $1-\beta \ell_1 \bar{L}_{-g}$) | **`+6.9622e-03`** | **`+1.9891e-02`** | **NO** |
| Published ALP (self-inclusive $\max(\hat{p}_{\text{incl}}, 1/G)$) | **`+2.8707e-03`** | **`+6.6977e-03`** | **NO** |
| LOO-weighted ALP ($\max(\bar{R}_{-g}, 1/G)$) | **`+4.2346e-03`** | **`+1.1096e-02`** | **NO** |
| Kimi k1.5 (min/max group length scaling) | **`-6.9178e-03`** | **`-2.0093e-02`** | **NO** |
| LASER-D (solve-rate-switched length threshold) | **`+8.6121e-03`** | **`+2.0093e-02`** | **NO** |

### 2.4 GRPO `std`-Normalization (`normalize_std=True`): Exact Binary-vs-Graded Dichotomy (Bonus Discovery!)

`THM-E9` §5 benchmarked GRPO mean/std empirically (reporting `2.8–7.9×` raw MSE vs LOO, scale-free $\Phi / \Phi_{\text{LOO}} = 0.932–0.999$ on binary rewards) without formalizing its differential 1-form. Our exact SymPy calculation reveals a sharp dichotomy:
- **Binary rewards ($R \in \{0,1\}$):** GRPO `std`-normalization IS **strictly conservative (`curl ≡ 0`)**! At $G = 3, \epsilon = 0$, $F_{\text{std}} = \sqrt{2}\,\nabla J$ identically; at $G = 4, \epsilon = 0$, $F_{\text{std}} = c_4(J)\,\nabla J$ (with $c_4(1/3) = \frac{2}{3} + \frac{5\sqrt{3}}{9} \approx 1.6289$), which is the exact gradient of a difficulty-reweighted arcsine-like potential $\Phi_G(J) = \int c_G(J)\,dJ$. Its `2.8–7.9×` raw MSE in `THM-E9` comes from scale inflation $c_G(J) \gg 1$ near $J \in \{0, 1\}$, NOT curl!
- **Graded rewards ($R = (1, \frac{1}{2}, 0)$, $G = 3, \epsilon = 0$):** GRPO `std`-normalization **BREAKS EXACTNESS AND DIRECTION!**
  - Exact SymPy curl at $\theta = (0,0)$: **`curl(F_std) = -2√2 / 27 = -0.104757 ≠ 0`**!
  - Closed-loop work on circle $r = 1.5$: **`∮ F_std · dθ = -0.533770 ≠ 0`**!
  - Direction bias at $(0.5, -0.3)$: $\cos(F_{\text{std}}, \nabla J) = 0.997848 < 1$.
  - **Catastrophic Sign Reversal on Graded Jackpot Bandit** (Safe $R = 0.49$ deterministic vs Jackpot $R = 10$ w.p. $0.05$, $R = 0$ w.p. $0.95$, mean $0.50 > 0.49$, $G = 4$): **`<E[U_grpo_std], ∇J> / ||∇J||² = -137.8981`** — actively descends true expected reward!

---

## 3. Claim B Deep Audit: Clip-Cov / KL-Cov, ExGRPO / AR3PO & Truncation Frontier (`THM-E3` / `Wave3/Q2` / `THM-E13`)

**Verification script & receipt:**
- [`verify_claim_b_replay_covgate.py`](file:///home/ubuntu/.gemini/antigravity-cli/brain/428ec3bb-c203-4b40-bd5c-82b526d49757/scratch/math_audit/p6_rlvr/verify_claim_b_replay_covgate.py) → [`claim_b_results.json`](file:///home/ubuntu/.gemini/antigravity-cli/brain/428ec3bb-c203-4b40-bd5c-82b526d49757/scratch/math_audit/p6_rlvr/claim_b_results.json)

### 3.1 Exact Rational Recomputation of Lean `Wave3/Q2` Counterexamples

Every number below was independently recomputed from scratch via exhaustive enumeration in `fractions.Fraction` (zero floats):

1. **Q2.1(3) — AR3PO Advantage-Only Replay on Graded Rewards ($3^4 = 81$ tuples):**
   - Setup: $p = (\frac{1}{5}, \frac{2}{5}, \frac{2}{5})$, $R = (\frac{499}{1000}, 1, 0)$, $s(0) = (\frac{4}{5}, -\frac{4}{5})$, $s(1)=s(2)=(-\frac{1}{5}, \frac{1}{5})$, $G = 4$, $P_0 = \frac{2}{5}$, frozen conditional baseline $b = \frac{833}{4000} = 0.20825$.
   - $\nabla J = (-\frac{1}{6250}, \frac{1}{6250})$, $\nabla P(R>0) = (\frac{2}{25}, -\frac{2}{25})$, $\mathbb{E}[U_{\text{gated}}] = (\frac{354}{390625}, -\frac{354}{390625}) = (+0.00090624, -0.00090624)$.
   - **Exact reduced rational projection:**
     $$\frac{\langle \mathbb{E}[U_{\text{gated}}], \nabla J \rangle}{\|\nabla J\|^2} = -\frac{708}{125} = -5.664 \qquad (\text{exact match to } \texttt{-5.66} \text{ headline and Lean } < -5).$$
   - Exact $J$-suboptimality ceiling of the induced pass@$G$ potential $\Psi = J + \frac{b}{G}(1 - P_0^G)$: $b / G = \frac{833}{16000} = 0.0520625 \le \frac{1}{16}$.

2. **Q2.2(2–3) — Clip-Cov (`batchcov`) & `nat` Sign Reversal and Flat-Payoff Drift ($4^4 = 256$ tuples):**
   - Setup: $p_0 = \frac{9}{10}$, $q = (\frac{51}{100}, \frac{49}{100})$, $G = 4$, top-1 detachment ($r = 0.25$).
   - $\nabla J = (\frac{9}{5000}, -\frac{9}{5000})$.
   - **Exact rational expectation:** $\mathbb{E}[U_{\text{cov}}] = \bigl(-\frac{37649760381}{2000000000000},\; +\frac{37649760381}{2000000000000}\bigr)$ — **100% bit-exact match to Lean `covA0`/`covA1`!**
   - **Exact reduced rational projection:**
     $$\frac{\langle \mathbb{E}[U_{\text{cov}}], \nabla J \rangle}{\|\nabla J\|^2} = -\frac{4183306709}{400000000} = -10.4582667725 \qquad (\text{exact match to } \texttt{-10.46} \text{ headline and Lean } < -10).$$
   - **Float64 Non-Exchangeable Tie-Breaking Discovery:** Exactly **`78 / 256`** 4-tuples have exact mathematical cross-action ties in `batchcov`. Consequently, binary64 rounding breaks ties differently depending on how $1 - p_0$ is represented:
     - Exact rational ties (Lean `Q2.2` / `cx3`): **`-10.458267`**
     - `float64` with `pi = [0.9, 0.1]`: **`-11.263871`** (matches `THM-E3 G7` `-11.26`!)
     - `float64` with `pi = [0.9, 1.0 - 0.9]`: **`-9.699499`** (matches `KILL-E3` `-9.70`!)
     - Natural statistic $C_g = A_g(\log p_g + H)$ (`nat`): **`-17.323585`** (matches `THM-E3 G7` `-17.32`!)
   - **Flat-payoff drift ($q = (\frac{1}{2}, \frac{1}{2})$):** $\nabla J = (0, 0)$, yet exact $\mathbb{E}[U_{\text{cov}}] = (-\frac{6381}{320000}, +\frac{6381}{320000})$ (**exact match to Lean `covB0`/`covB1`**), giving entropy-raising drift $\mathbb{E}[U]_1 - \mathbb{E}[U]_0 = +\frac{6381}{160000} = +0.03988125 > 0$.

3. **Q2.3 — Scarf/Lo Truncation Frontier & Log-Variance Guard Impossibility:**
   - Instantiated Lean's exact constructive witness at realistic parameters ($\sigma^2_{\max} = 0.3574, c = 2.0, \eta = 0.80, N = 32, \delta = 0.05$): $q = 2.49 \times 10^{-15}, a = 0.10, b = 3.615 \times 10^{14}$ achieves unit mean `1.000000000000000`, `log-var = 3.20e-12 <= 0.3574`, 32-draw evasion prob `1.0000000000 >= 0.95`, and truncation mass loss **`0.90 >= 0.80`**.

### 3.2 Realistic Graded-Reward RLVR Stress-Test (KernelForge Speedup Rewards)

To answer the decisive ML reviewer question (*"Are `-10.46` and `-5.66` contrived near-tie edge cases, or do Clip-Cov / AR3PO / ExGRPO fail on realistic graded RLVR distributions?"*), we tested TWO realistic KernelForge speedup regimes ($R = 0$ on fail, $R \in [0.5, 2.5]$ on passing kernels):

#### A. Realistic Safe-vs-Fused Triton Kernel Dilemma (Exact Analytical for AR3PO, $m = 2$)
Safe baseline Triton kernel (high pass rate $q_s$, modest speedup $r_s$) vs aggressive fused SRAM kernel (lower pass rate $q_f$, high speedup $r_f$, higher true EV $q_f r_f > q_s r_s$):

| Scenario | $q_s, r_s$ ($\text{EV}_s$) | $q_f, r_f$ ($\text{EV}_f$) | $P_0$ | $G = 4$ AR3PO proj | $G = 8$ AR3PO proj | $G = 16$ AR3PO proj |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: |
| `K1_classic_close` | `0.90, 0.90` (`0.810`) | `0.45, 1.90` (`0.855`) | `0.415` | `+0.5888` | `+0.9932` | `+1.0000` |
| `K2_hard_close` | `0.70, 0.80` (`0.560`) | `0.30, 1.95` (`0.585`) | `0.600` | **`-1.0002` (REV!)** | `+0.8560` | `+0.9987` |
| `K3_very_hard` | `0.40, 0.75` (`0.300`) | `0.18, 1.80` (`0.324`) | `0.765` | **`-1.2213` (REV!)** | `+0.5773` | `+0.9738` |
| `K3b_hard_tightEV` | `0.40, 0.75` (`0.300`) | `0.16, 1.90` (`0.304`) | `0.792` | **`-16.3801` (REV!)** | **`-2.7991` (REV!)** | `+0.6886` |
| `K4_clear_fused` | `0.80, 0.80` (`0.640`) | `0.45, 2.00` (`0.900`) | `0.462` | `+0.9172` | `+0.9979` | `+1.0000` |

**Takeaway:** AR3PO reversal is **NOT merely a toy artifact** — on hard KernelForge prompts ($P_0 \in [0.60, 0.79]$) where aggressive fused kernels beat safe fallback kernels by realistic margins (`+4–8%` EV), AR3PO at $G = 4$ (and even $G = 8$) actively reverses the gradient toward the slower safe fallback! Increasing $G \to 16$ suppresses the bias exponentially via $P_0^{G-1}$.

#### B. 120-Prompt Generic KernelForge Ensemble ($K = 8$ Kernel Strategies, $R \in \{0\} \cup [0.5, 2.5]$, $M = 1200$ MC Replicates)

| Method | $G$ | Reversal % | `cos < 0.9` % | Min `cos` | Med `cos` | Min `proj` | Med `MSE/LOO` | Med $\Phi/\Phi_{\text{LOO}}$ |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **AR3PO (graded, $m=2$)** | 4 / 8 / 16 | `0.0 / 0.0 / 0.0%` | `0.8 / 0.0 / 0.0%` | `+0.862 / +0.996 / +1.000` | `0.999 / 1.000 / 1.000` | `+0.936 / +0.961 / +1.000` | `1.101 / 1.004 / 1.000` | `1.121 / 1.023 / 1.002` |
| **ExGRPO (naive IS, $k=0$)** | 4 / 8 / 16 | `0.0 / 0.0 / 0.0%` | `0.0 / 0.0 / 0.0%` | `+0.985 / +1.000 / +1.000` | `1.000 / 1.000 / 1.000` | `+1.002 / +1.000 / +1.000` | **`4.805 / 3.588 / 1.617`** | **`0.985 / 0.620 / 0.759`** |
| **Clip-Cov (`r = 2e-3`, paper)** | 4 / 8 / 16 | `0.0 / 0.0 / 0.0%` | `0.0 / 0.0 / 0.8%` | `+0.969 / +0.990 / +0.538` | `1.000 / 1.000 / 1.000` | `+0.782 / +0.767 / +0.214` | — | — |
| **Clip-Cov (`r = 0.05`)** | 4 / 8 / 16 | **`3.3 / 3.3 / 2.5%`** | **`17.5 / 15.0 / 17.5%`** | **`-0.658 / -0.988 / -0.659`** | `0.985 / 0.979 / 0.982` | **`-2.151 / -1.177 / -0.977`** | — | — |
| **Clip-Cov (`r = 0.25`)** | 4 / 8 / 16 | **`8.3 / 13.3 / 21.7%`** | **`44.2 / 65.8 / 62.5%`** | **`-0.689 / -0.991 / -0.914`** | `0.921 / 0.831 / 0.772` | **`-6.080 / -1.810 / -1.477`** | `0.859 / 0.977 / 1.148` | `0.976 / 0.651 / 0.743` |
| **Nat-Cov (`r = 0.25`)** | 4 / 8 / 16 | **`11.7 / 14.2 / 22.5%`** | **`59.2 / 75.0 / 65.0%`** | **`-0.892 / -0.991 / -0.949`** | `0.861 / 0.777 / 0.761` | **`-7.153 / -2.970 / -2.260`** | `0.856 / 0.972 / 1.119` | `0.894 / 0.612 / 0.796` |
| **`THM-E13 budget_gate` ($\rho = 0.1$)** | 4 / 8 / 16 | **`0.0 / 0.0 / 0.0%`** | **`0.0 / 0.0 / 0.0%`** | **`+1.000 / +1.000 / +0.994`** | **`1.000 / 1.000 / 1.000`** | **`+0.974 / +0.955 / +0.921`** | **`1.000 / 1.000 / 1.003`** | **`1.000 / 1.000 / 1.000`** |

**Sharp Empirical Summary for Paper P6:**
1. **ExGRPO naive-IS** suffers massive practical variance degradation **even at zero staleness ($k=0$)** (`3.59–4.80×` MSE, $\Phi$ cut to `0.62×` at $G=8$) purely from the unscaled $1/J_{\text{old}}$ tilt — directly fixed by `THM-E3 T1.4`'s scaled weight $\omega = \hat{J}\rho$.
2. **Clip-Cov** at Cui et al.'s conservative $r = 2 \times 10^{-3}$ rarely reverses on mid-training high-signal prompts (`0%` here, though min cosine drops to `0.538` at $G=16$), **but** reverses catastrophically whenever either **(a)** the policy approaches convergence ($\|\nabla J\| = O(r)$, reproducing `KILL-E3`'s `-7.69` at $r=2\times 10^{-3}$) or **(b)** the detachment fraction is increased ($r = 0.05$ reverses `3%` of generic prompts; $r = 0.25$ reverses `8–22%`).
3. **Fixes verified directly on `impl/e3` and `impl/e13`:**
   - `impl/e3` binary-only guard returns the bit-identical input object on graded batches (`A_out is A_base == True`) when graded rewards appear, **with one subtle API caveat:** if a graded task's cache happens to contain only `1.0` entries during an all-zero fresh group, auto-detection cannot see the gradedness — the caller **must** pass `graded=True` (verified: fires without `graded=True`, no-op with `graded=True`).
   - `impl/e13 budget_gate` ($\rho = 0.10$) enforces $\|U_{\text{gate}} - \hat{g}\| \le \rho \|\hat{g}\|$ on 100% of realizations, achieves `0.0%` reversals and `min cos = 0.9935` across all 360 KernelForge prompt×$G$ pairs, and rescues `cx3`'s `-17.32` instance to `+0.2341` (while honestly obeying `THM-E13 B2'` that fixed $\rho = 0.20, 0.50$ still reverse to `-0.0189, -0.8092`).

---

## 4. Claim C Deep Audit: Prefix-Tree BLUP Shrinkage Impossibility & Future-Branch Leakage (`THM-E11` / `Wave3/Q3` / `E14`)

**Verification script & receipt:**
- [`verify_claim_c_tree_td.py`](file:///home/ubuntu/.gemini/antigravity-cli/brain/428ec3bb-c203-4b40-bd5c-82b526d49757/scratch/math_audit/p6_rlvr/verify_claim_c_tree_td.py) → [`claim_c_results.json`](file:///home/ubuntu/.gemini/antigravity-cli/brain/428ec3bb-c203-4b40-bd5c-82b526d49757/scratch/math_audit/p6_rlvr/claim_c_results.json)

### 4.1 Exact Symbolic & Rational Verification of `Wave3/Q3`

1. **Q3.1 & Q3.2 — Universal Impossibility ($\forall G \ge 3, \forall k \ge 0$):**
   On the symmetric 2-level binary tree ($\pi = \frac{1}{2}, V = \bar{V} = b^* = \frac{1}{2}, \sigma^2 = \bar{\sigma}^2 = \frac{1}{4}, \kappa = \frac{1}{2}, \iota = \frac{1}{8}, g^2 = \frac{1}{8}$), $\Delta_{\text{target}} \equiv 0$, while **both** $\Delta_{\text{var}} > 0$ and $\Delta_{\text{pair}} > 0$ strictly for every finite $k \ge 0$. Independent exact SymPy closed forms:
   - **$G = 3$** (verified **identically** against exact 64-tuple symbolic enumeration; $\text{MSE}_{\text{LOO}} = \frac{5}{96}$):
     $$\Delta_{\text{var}}(k) = \frac{1}{96(2k+1)^2}, \qquad \Delta_{\text{pair}}(k) = \frac{4k+3}{192(2k+1)^2}, \qquad \text{MSE}_{\text{BLUP}}(k) - \text{MSE}_{\text{LOO}} = \frac{4k+5}{192(2k+1)^2} > 0.$$
     Relative MSE excess: **`+50.00%`** at $k=0$ (pure tree TD), **`+5.20%`** at $k=2$ (default BLUP).
   - **$G = 4$:** $\Delta_{\text{tot}}(k) = \dfrac{3(k+2)}{64(3k+2)^2} > 0$.
   - **$G = 5$:** $\Delta_{\text{tot}}(k) = \dfrac{3(64k^3 + 284k^2 + 354k + 137)}{2560(k+1)^2(4k+3)^2} > 0$.
   - **$G = 8$:** $\Delta_{\text{tot}}(k) = \dfrac{3(33614k^5 + 319333k^4 + 1055754k^3 + 1607935k^2 + 1157940k + 321660)}{256(7k+6)^2(7k+10)^2(7k+12)^2} > 0$.
   Every numerator has strictly positive coefficients and every denominator is strictly positive for $k \ge 0$!

2. **Q3.3 — Exact `-1/54` Future-Branch Leakage Bias (64-Tuple Exact `Fraction` Enumeration):**
   - Setup: $p_0 = (\frac{1}{2}, \frac{1}{2})$, $p_1(0) = (\frac{1}{3}, \frac{2}{3})$, $p_1(1) = (\frac{1}{2}, \frac{1}{2})$, $R(z_0, z_1) = \mathbf{1}[(z_0, z_1) = (0,1)]$, $G = 3$.
   - Exact target derivative at $(h=0, a=0)$: **`-1/9`**.
   - Plain LOO (`bLOO`): **`-1/9`** (exact bias `0`).
   - Count-only sibling mean (`bSib`): **`-1/9`** (exact bias `0`).
   - Realized split-indicator baseline (`bStruct`): **`-7/54`** $\implies$ **exact bias = `-1/54` (`16.67%` relative error!)** (and `+1/54` at action $a=1$, summing to `0`).
   - **Mechanism:** Knowing whether the realized group contains *both* $(0,0)$ and $(0,1)$ leaks sample $g$'s own step-1 action $z_{g,1}$, violating `THM-E2 Lemma 0` measurability w.r.t. $\sigma(z_{g,<t}, \tau_{-g})$.

### 4.2 Empirical Prefix-Tree Benchmark (`impl/e9`, `impl/e11`, `impl/e14`, Cross-Fit `F2`)

First, exhaustive 3-tuple enumeration verified that `impl/e9 tree_td`, `impl/e11 tree_td_cred`, and `impl/e14 tree_td_energy` are all **exact to `1.388e-16`**. Exact closed-form MSE/LOO across synthetic RLVR prefix-tree regimes:

| Regime | Mean top-1 | $G$ | `tree_td` ($k=0$) | `BLUP` ($k=2$) | `BLUP` ($k=4$) | `E14` Guard ($K_0=1.5, C=0.5$) | `E14` Early Gain Kept |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Early plan (flat, $K=2, L=4$)** | `0.60` | 4 / 8 / 16 | `0.905 / 0.776 / 0.673` | `0.940 / 0.831 / 0.720` | `0.963 / 0.883 / 0.782` | `0.941 / 0.839 / 0.740` | **`98.8 / 95.1 / 92.8%`** |
| **Early plan (LLM-peaked, $K=4, L=3$)** | **`0.78`** | 4 / 8 / 16 | `0.885 / 0.784 / 0.735` | `0.937 / 0.841 / 0.761` | `0.961 / 0.889 / 0.808` | `0.956 / 0.890 / 0.833` | **`69.6 / 69.4 / 69.7%`** (`KILL-E14`!) |
| **Mid-depth decision ($K=2, L=4$)** | `0.65` | 4 / 8 / 16 | `1.002 / 0.866 / 0.733` | `0.965 / 0.876 / 0.775` | `0.977 / 0.913 / 0.825` | `0.972 / 0.898 / 0.812` | `80.3 / 82.7 / 83.7%` |
| **Late answer ($K=2, L=3$)** | `0.57` | 4 / 8 / 16 | **`1.228 / 1.299 / 1.234`** | `1.023 / 1.049 / 1.064` | `1.011 / 1.022 / 1.033` | `1.025 / 1.048 / 1.056` | n/a |
| **Graded speedup (early+late, $K=2, L=4$)** | `0.67` | 4 / 8 / 16 | `1.124 / 1.155 / 1.124` | `1.000 / 0.995 / 0.989` | `0.998 / 0.989 / 0.978` | `0.999 / 0.989 / 0.976` | `207.2%` at $G=16$ |
| **`KILL-E11` adversary (opp. $b^*$ vs $V$)** | `0.87` | 4 / 8 / 16 | **`1.544 / 1.982 / 2.200`** | **`1.084 / 1.2985 / 1.629`** | `1.044 / 1.171 / 1.418` | **`1.011 / 1.029 / 1.050`** | **Slashes excess 90–92%!** |

**Cross-Fit Batch-$k$ Switch (`F2`, $B = 32, G = 8$):**
- **Homogeneous late-answer batch:** Fixed grid `{k=1: 1.0941, k=2: 1.0493, k=4: 1.0225, LOO: 1.0000}` $\to$ **`F2 = 1.0051`** (eliminates the `+4.9%` late loss!).
- **Heterogeneous loud-context mix (`KILL-E11-K4`: 31 quiet solved early prompts + 1 loud late prompt):** Fixed grid `{k=1: 1.0769, k=2: 1.0475, k=4: 1.0262, LOO: 1.0000}` $\to$ **`F2 = 1.0865`** (**strictly WORSE than every single fixed $k$ in its grid!**), confirming why `F2` was rightly rejected from deployment.

---

## 5. Comprehensive Referee-Exploitation Checklist (Subtle Caveats to Pre-Empt in Paper P6)

1. **Claim A — Single-Context Integrating Factor vs Multi-Context Non-Integrability:** Explicitly note that on a *single* context ($B=1$), $\omega = dJ - \beta(\ell_0 + \ell_1 J) d\mathbb{E}[L]$ has $d\omega \ne 0$ (no potential $U$, nonzero closed-loop work $\oint \omega \ne 0$, can descend $U$ and invert optima) **yet** admits a positive integrating factor $1/\Lambda(J)$ (Lyapunov $\Psi$, hence no single-context continuous limit cycle). Persistent cycling and strict Frobenius non-integrability ($\omega \wedge d\omega \ne 0$) arise in **multi-context shared-parameter batches ($B \ge 2$)** — which is precisely RLVR mini-batch training!
2. **Claim A — Affine vs Non-Affine / Self-Inclusive Length Prices (`GAP-L1`):** Lean `E9_TheoremLP` covers *affine* prices $\beta(\ell_0 + \ell_1 J)$ and `E9_NaiveFieldExpectation` uses *LOO* naive means. Published ALP ($\max(\hat{p}_{\text{incl}}, 1/G)$), Kimi k1.5, and LASER-D add extra self-inclusive / nonlinear terms (all still non-conservative with nonzero curl, verified in §2.3). Polynomial solve-rate prices require higher-order $U$-statistics ($\deg \le G-2$).
3. **Claim A — GRPO `std`-Normalization Dichotomy:** State cleanly that `std`-normalization is *conservative* (`curl = 0`, arcsine-like difficulty weighting) on **binary** rewards, yet becomes **non-conservative (`curl = -2√2/27 ≠ 0`)** and can **reverse the gradient (`-137.9×`)** on **graded** rewards!
4. **Claim B — Operating-Point Calibration of `-10.46` and `-5.66`:** Both Lean witnesses are sharp mathematical proofs of structural failure, not average-case failure rates:
   - Clip-Cov `-10.458` (`Q2.2`) detaches $r = 1/4 = 25\%$ of tokens (vs Cui et al.'s $r = 2 \times 10^{-4}$ / $2 \times 10^{-3}$), and depends on exact rational tie-breaking (`-11.26` vs `-9.70` in float64). Emphasize the universal scaling law: $|\text{bias}| = \Theta(r \max|A|)$, so **every** $r > 0$ reverses once $\|\nabla J\| = o(r)$ (late-stage convergence) and already reverses `2.5–22.5%` of realistic KernelForge prompts for $r \in [0.05, 0.25]$.
   - AR3PO `-5.664` (`Q2.1`) occurs at gap `0.001` with frozen $b$; emphasize that it persists on realistic hard KernelForge Safe-vs-Fused dilemmas (`-1.00` to `-16.38` at $G=4$, `-2.80` at $G=8$), while shrinking as $P_0^{G-1}$ at $G \ge 16$, and note `impl/e3` requires explicit `graded=True` when a graded cache temporarily contains only `{0, 1}` entries.
   - Verify primary citations for **Scarf (1958) / Lo (1987)** before naming the `scarfBound` frontier in Paper P6 (`THM-E3` flags the attribution as unverified from memory, though the math is 100% Lean-proven!).
5. **Claim C — Scope of `Q3` Closed Form & E14/E5 Honest Limitations:**
   - `Q3.1–Q3.2` closed-form `stratumRisk` assumes **node-local** rules (`n = 0 -> LOO`) and **disjoint per-history tabular blocks** (`GAP-E11-1`, `GAP-E11-2`; though at depth 1 on a 2-level tree, node-local and ancestor-fallback coincide!).
   - Neither `BLUP(k)`, nor `EWS v2.2` (`KILL-E5`, up to `2.26×`), nor `E14` energy guard (own worst case `1.18–1.22×`, drops early-gain retention to `69.4%` on LLM-peaked policies per `KILL-E14`), nor cross-fit `F2` (`KILL-E11-K4`, `1.087–1.145×` on loud-context mixes) is a universal no-regression rule. Paper P6's strongest framing is **honest impossibility + provable unbiasedness + calibrated risk trade-offs**.
6. **Artifact Release Hygiene Fixes (2 Items):**
   - Fix the 4 broken `vault_source_file` strings for `THM-E9` in [`certificates.json`](file:///home/ubuntu/halo-scratch/formal_spine/halo_lean_unified/certificates.json#L73-L140) (`THM-E9-length-penalised-policy-gradient.md` $\to$ `THM-E9-estimator-toolkit.md`).
   - Update [`test_thm_e9_estimator_toolkit.py:689-693`](file:///home/ubuntu/halo-scratch/claude-math-vault/snapshot/verify/test_thm_e9_estimator_toolkit.py#L688-L695) (`test_ews_v2_matches_independent_oracle`) to either pass `split=None, c_near=None` (matching `test_thm_e5_ews_crossfit_shrinkage.py`) or upgrade `o_ews_v2` to v2.2 so the unified Family E test suite runs `394/394` green.
