# Halo Mathematical Library — 8-Minute Technical Presentation Deck & Reviewer Q&A

> [!NOTE]
> **Historical Snapshot (`v0.9.1`):** This archival presentation deck preserves an earlier sprint snapshot (`123` Lean theorems / `51` RLVR theorems) prior to expanding the library, splitting out the standalone arXiv manuscripts, and tightening scope calibrations across `v0.6.0–v0.9.1`. For authoritative current claims, Lean 4.36 `ComparatorChallenges` specifications, and retired confounds, see Papers 1–2 ([`graded_grpo_contact.tex`](./graded_grpo_contact.tex), [`exgrpo_counterexample_note.tex`](./exgrpo_counterexample_note.tex)) and [`../ERRATA.md`](../ERRATA.md).

> **Format:** 10 slides timed for an **8:00 runtime** (conference spotlight, Halo review, or lab seminar) + **8 Technical Reviewer Q&A Cards**.  
> **Verification Scope:** Every rational value, theorem ID, and Halo telemetry figure matches the audited Lean 4.36 and empirical receipts (`0 sorry`, `0 native_decide`, external `leanchecker` EXIT `0`).

---

## Pacing & Runtime Map (`8:00` Exact)

| Slide | Title | Target Time | Cumulative |
| :---: | :--- | :---: | :---: |
| **01** | Title: Non-Exact Policy Gradients and Contact Forms | `0:30` | `0:30` |
| **02** | Verification Summary: 122 Distinct Lean Theorems & 9 Live Bugs Patched | `0:40` | `1:10` |
| **03** | *(Replaces Legacy Slide 04)* Three-Level Cohomological Hierarchy of RLVR | `0:55` | `2:05` |
| **04** | Why Binary Tricks Break on Graded Rewards (KernelForge Speedups) | `0:55` | `3:00` |
| **05** | Graded GRPO Contact Forms & BF16 Quantization-Induced Curl | `0:55` | `3:55` |
| **06** | Live Hopf Limit Cycles vs. Zero-Curl Halo Production Runs (`THM-E9` + `GAP-L1`) | `0:50` | `4:45` |
| **07** | Beyond RLVR: Systems Math for `12.93×` BFD, `1.786×` Inkling & `97.5%` MiMiMo | `0:50` | `5:35` |
| **08** | The 5-Layer Formal Spine & 9 Production/Verifier Bugs Patched | `0:50` | `6:25` |
| **09** | Scope Calibration: Exact Claims, Limitations & Self-Errata Caught by Lean | `0:45` | `7:10` |
| **10** | Summary: Zero-Overhead Fixes & Verified Artifact | `0:50` | `8:00` |

---

## Slide 01 — Title Slide (`0:30`)

### On-Slide Layout
- **Headline:** **Non-Exact Policy Gradients, Contact Forms & Machine-Checked Calculus for Post-Training**
- **Subtitle:** *Why Binary RLVR Tricks Break on Graded Rewards and Zero-Overhead Exact Fixes Proven in Lean 4.36*
- **Footer Strip:** `Halo Mathematical Systems & Formal Verification` | `51 RLVR Theorems (123 Total Declarations)` | `0 sorry` | `External leanchecker PASS`

### Speaker Notes (`0:00 – 0:30`)
> *"Post-training literature routinely refers to 'optimizing the GRPO objective' or 'optimizing an adaptive length objective.' Over a 9-day formalization sprint in Lean 4.36 inside Halo, we proved that for several widely used RLVR recipes, **no scalar objective function exists.** The expected update is a differential 1-form with nonzero curl, and on four-level graded rewards a non-integrable contact form. This talk covers why binary math benchmarks hid this obstruction, what fails under graded rewards or BF16 rounding, and the zero-overhead exact fixes audited in Halo."*

---

## Slide 02 — Verification Summary (`0:40`)

### On-Slide Layout (4 Metric Tiles)
| **123 Lean 4.36 Proofs** | **51 RLVR Theorems (`P6`)** | **9 / 9 Live Bugs Patched** | **Production & Systems Results** |
| :--- | :--- | :--- | :--- |
| `48` distinct (`49` decls) in `HaloUnified` + **`74` Wave 4 proofs** (`18,435` LOC) | `10` core (`E9/Q2/Q3`) + `22` Quant-Curl (`W4.1`) + `19` GRPO Contact & `GAP-L1` (`W4.2–4.3`) | Reproduced on read-only Halo/spine code & **100% patched** (`0` fuzz) | Live `THM-E9` (`curl ≤ 5.55e-17`); `12.93×` BFD; `1.786×` Inkling; `97.50%` MiMiMo |
| **`50/50`** substantive modules external **`leanchecker` EXIT 0** | **`0 sorry`**, **`0 native_decide`**, strictly standard 3 axioms | Up to **`96.6×`** spectral failure, **`38,200%`** CUDA div error, **`67.7%`** verifier bug | `55/62` vault suites (`2,157` tests) + `82/82` spine tests PASS |

### Speaker Notes (`0:30 – 1:10`)
> *"First, the verification accounting. Across our unified Lean 4.36 suite and Wave 4 extensions, we have **123 audited theorem declarations**—**122 mathematically distinct**—totaling over 18,000 lines of Lean, with **51 dedicated to RLVR calculus**. All 50 substantive modules pass Lean's standalone C++ `leanchecker` with exit code zero, zero `sorry`, and zero `native_decide`. The audit also reproduced and patched **9 bugs** across Halo optimizers, Triton kernels, and our own verification stack."*

---

## Slide 03 *(Replaces Legacy Slide 04)* — Three-Level Cohomological Hierarchy of RLVR (`0:55`)

### On-Slide Layout: The Three-Level Cohomological Hierarchy
```mermaid
flowchart LR
    L0["LEVEL 0: EXACT<br/>dω ≡ 0  (ω = dU)<br/>━━━━━━━━━━━━━━<br/>• LOO REINFORCE / Dr. GRPO<br/>• Binary GRPO (G=2,3, ∀ε≥0)<br/>• Binary BF16-RTN LOO<br/>• THM-E9 Theorem LP & Poly<br/>• THM-H10 Keyed-SR LOO"]
    L1["LEVEL 1: CONFORMALLY EXACT<br/>dω ≠ 0,  ω ∧ dω ≡ 0<br/>━━━━━━━━━━━━━━<br/>• Graded DAPO + Dr. GRPO (1 ctx)<br/>• Single-Prompt ALP / DDCA<br/>  (μ = 1/Λ(J) integrating factor)<br/>  ↳ No 1-prompt cycle, yet<br/>     descends U & inverts optima"]
    L2["LEVEL 2: CONTACT / NON-INTEGRABLE<br/>ω ∧ dω ≠ 0  (No U, No μ)<br/>━━━━━━━━━━━━━━<br/>• Graded GRPO std-norm (∀ε≥0)<br/>  ω ∧ dω ≡ -2 Pf(M_ε) < 0<br/>• Multi-Prompt ALP / DDCA (B ≥ 2)<br/>  Live Hopf cycle: 5.99 SGD orbits<br/>• Graded BF16-RTN Plain LOO<br/>  ω ∧ dω = +503,637 / 16,777,216"]
    L0 -->|"Graded rewards or<br/>adaptive prices"| L1
    L1 -->|"Multi-prompt batches,<br/>std-norm, or BF16 RTN"| L2
```

- **Universal Exactness Theorem (`W4_2c`):** A $G$-rollout group advantage $\Psi(\tau_1;\tau_{-1})$ is exact **iff** $\Psi = H - \beta$ ($H$ totally symmetric in all $G$ rollouts, $\beta$ peer-only).
- **Binary-Reward Exactness Degeneracy (`W4_2b`):** On binary single-prompt rewards ($R \in \{0,1\}$), *every* symmetric reward-only rule reduces to $H - \beta$, masking the obstruction.

### Speaker Notes (`1:10 – 2:05`)
> *"Each group-relative RLVR estimator induces a differential 1-form $\omega(\theta)$ on policy space, partitioned by exterior calculus into **three levels**. **Level 0** is an exact gradient ($d\omega = 0$): a symmetric advantage is exact if and only if it decomposes as a totally symmetric potential $H$ minus a peer-only baseline $\beta$. **Level 1** has nonzero curl ($d\omega \neq 0$)—so no scalar potential $U$ exists—yet $\omega \wedge d\omega = 0$, admitting an integrating factor that prevents continuous-time cycles. **Level 2** breaks Frobenius integrability ($\omega \wedge d\omega \neq 0$): neither a scalar objective nor an integrating factor exists. This went unnoticed because on single-prompt 0/1 math rewards, GRPO, DAPO, AR3PO, and BF16 rounding all collapse into Level 0. On graded rewards—such as kernel speedups—these methods move directly to Level 2."*

---

## Slide 04 — Why Binary Tricks Break on Graded Rewards (`0:55`)

### On-Slide Layout: Exact Rational Counterexamples & KernelForge Benchmarks (`THM-E3` / `Q2` & `THM-E11` / `Q3`)

| RLVR Heuristic | Binary Verdict | Graded / General Obstruction (Lean 4.36) | Realistic KernelForge ($R \in \{0\} \cup [0.5, 2.5]$) |
| :--- | :---: | :--- | :--- |
| **ExGRPO Replay** (`2510.02245v2`) | App. D Thm 1 **Fails** | Fresh-member coupling + selection breaks unbiasedness (`Q2.1`) | **`4.80× / 3.59× / 1.62×`** MSE/LOO increase at $k=0$ |
| **AR3PO Opt. II** (`2509.25808`) | **Level 0 Exact** ($\Phi(J)$ concave) | Graded reversal: **`-708/125 = -5.664 ||∇J||²`** (`Q2.1`) | Safe-vs-Fused Triton dilemmas: **`-1.00` to `-16.38`** ($G=4$), **`-2.80`** ($G=8$) |
| **Clip-Cov Detach** (`2505.22617`) | **Reverses on binary** | **`-4183306709/400000000 = -10.4583 ||∇J||²`** + flat drift `±6381/320000` (`Q2.2`) | Reverses `2.5–21.7%` at $r \in [0.05, 0.25]$; late-stage reversal for every $r > 0$ |
| **Log-Var Staleness Guard** | **Impossible** | Sharp 2-branch **Scarf (1958) / Lo (1987)** frontier + universal guard impossibility (`Q2.3`) | `32`-draw witness evades `Var(log X) ≤ 0.3574` yet loses **`90%`** mass |
| **Prefix-Tree `BLUP(k)`** | Unbiased, higher MSE | $\forall G\ge 3, \forall k\ge 0$: **`+(4k+5)/(192(2k+1)²)`** at $G=3$; split-`k` leaks **`-1/54`** (`Q3.2–Q3.3`) | **`E14` energy guard** reduces adversary excess **`90–92%`** |
| **Fix: `THM-E13 budget_gate`** | Exact Direction Lock | Enforces $\|U_{\mathrm{gate}} - \hat{g}\| \le \rho \|\hat{g}\|$ ($\rho=0.10$) | **`0.0%` reversals, `min cos = +0.9935`**, MSE/LOO **`1.000`** |

### Speaker Notes (`2:05 – 3:00`)
> *"On KernelForge GPU-kernel speedups, failing code receives `0` and passing kernels receive graded speedups in `[0.5, 2.5]`. **AR3PO Option II** is certified direction-exact on binary rewards, yet on graded rewards it maximizes pass-rate over expected speedup and reverses downhill to `-5.664 ||∇J||²`, preferring slower safe kernels over faster fused SRAM kernels (`-16.38` at `G=4`). **ExGRPO's** published App. D Theorem 1 overclaims mixed-group unbiasedness and increases MSE by `4.8×` even at zero staleness. **Clip-Cov-style** batch-covariance detachment reverses to `-10.46 ||∇J||²` and drifts even when `∇J = 0`. **Prefix-tree `BLUP(k)`** increases gradient MSE over LOO for every finite `k`, and split-dependent branching leaks `-1/54` bias. **`THM-E13 budget_gate`** maintains `0%` reversals and `min cos +0.9935` across all 360 KernelForge settings."*

---

## Slide 05 — Graded GRPO Contact Forms & BF16 Quantization Curl (`0:55`)

### On-Slide Layout (Two-Column Summary)

**Left — Universal Graded GRPO Contact Theorem (`W4_2a`)**
- For **any** $4 \times 4$ skew pairwise advantage $M$:
  $$\omega_M \wedge d\omega_M \equiv -2\,\operatorname{Pf}(M)\,dp_0\wedge dp_1\wedge dp_2$$
- For **every** strictly ordered graded reward $R_0 < R_1 < R_2 < R_3$ and **every** stabilizer $\varepsilon \ge 0$:
  - $\varepsilon = 0$: **Standard Contact 1-Form** everywhere on $\Delta_3^\circ$:
    $$\omega_{\mathrm{GRPO}} \wedge d\omega_{\mathrm{GRPO}} \equiv \mathbf{-2}\,dp_0\wedge dp_1\wedge dp_2$$
  - $\forall \varepsilon \ge 0$: $\operatorname{Pf}(M_\varepsilon) > 0$ universally (`-143/210` at $\varepsilon=1/2, R=(0,1,3,7)$).
  - **No $\varepsilon$ restores integrability** ($G=4$ graded jackpot bandit reverses to **`-137.90 ||∇J||²`**).
  - Under **Muon** ($\|D\mathrm{Polar}\| = 1/\sigma_{\min}$), a `2.5%` curl/bias at $\kappa=50$ keeps SGD at `+0.970` while flipping Muon to **`-0.096`**.

**Right — BF16 Quantization-Induced Curl & Keyed SR Restoration (`W4_1`)**
- Take **plain LOO REINFORCE** (no length penalty, no std-norm, no clipping) and round advantages in BF16 RTN (`rn8`):
  - **Binary $R \in \{0,1\}$:** Remains **Level 0 Exact** for every $Q$ (`W4_1a`).
  - **Graded $R=(0,1,3), G=4$:** Exact simplex curl **`+1/256`** (`+1/6912` on `softmax3`, `W4_1b`).
  - **Graded $R=(0,1,3,7), G=4$:** Becomes **Level 2 Frobenius Non-Integrable**:
    $$\omega_{\mathrm{BF16}} \wedge d\omega_{\mathrm{BF16}} = \mathbf{+\frac{503{,}637}{16{,}777{,}216}}\,dp_0\wedge dp_1\wedge dp_2$$
- **Cohomological Restorer (`W4_1d` / `THM-H10`):** $k=16$-bit keyed Stochastic Rounding reduces curl **`98,000×`** numerically and proves **$d\omega_{\mathrm{SR}} \equiv 0$ identically** in Lean.

### Speaker Notes (`3:00 – 3:55`)
> *"Two core Wave 4 theorems. Left: take standard **GRPO** with any four strictly ordered graded rewards and any stabilizer $\varepsilon \ge 0$. Via the Pfaffian of the $4\times 4$ skew advantage matrix, Lean proves $\omega \wedge d\omega \equiv -2\,\mathrm{Pf}(M_\varepsilon) < 0$ at every interior policy on the simplex. At $\varepsilon = 0$, it is a standard contact form with constant `-2`; no $\varepsilon$ restores integrability. Right: drop std-normalization and clipping, run **plain LOO REINFORCE** on integer rewards `(0, 1, 3, 7)`, and round advantages in BF16 round-to-nearest-even. Binary rewards remain Level 0, while graded rewards jump to **Level 2 Frobenius non-integrability** with exact rational `+503,637 / 16,777,216`. `THM-H10` keyed stochastic rounding acts as a **cohomological restorer**, proving $d\omega_{\mathrm{SR}} \equiv 0$ identically."*

---

## Slide 06 — Live Hopf Limit Cycle vs. Zero-Curl Halo Run (`0:50`)

### On-Slide Layout
```mermaid
flowchart LR
    subgraph Naive ["Naive Solve-Rate ALP / DDCA (B ≥ 2 Shared θ)"]
        N1["Missing LOO product-rule factor<br/>(1 - β ℓ₁ L̄_{-g})"] --> N2["Unstable spiral at θ = 0<br/>λ = +0.0251 ± 0.0860 i"]
        N2 --> N3["Stable Hopf Limit Cycle<br/>r ∈ [0.476, 0.610], ∮ω = +0.1253<br/>5.99 full orbits in G=4 SGD"]
    end
    subgraph Fix ["THM-E9 Theorem LP & Poly GAP-L1 (Zero Extra Rollouts)"]
        F1["Disjoint-peer U-statistic<br/>A_g = (1 - β P'(Ĵ) L̄)(R - b_R) - β P(Ĵ)(L - b_L)"] --> F2["Exact Hessian at θ = 0<br/>λ = -0.0098, -0.0098 (curl ≡ 0)"]
        F2 --> F3["Monotonic Convergence (min dU = +3.2e-10)<br/>LIVE in Halo V8.0/V8.1: err_vs_lean = 0.0<br/>analytic curl ≤ 5.55e-17"]
    end
```

- **Single-Prompt vs. Multi-Prompt Boundary:** Single-prompt ALP ($B=1$) has integrating factor $1/\Lambda(J)$ (Level 1: cannot cycle continuously, yet descends target $U$ at $\cos = -0.9906$ and inverts equilibria $p_0 = 7/12$ vs. $1/8$). Shared-parameter mini-batches ($B \ge 2$) break Frobenius integrability and cycle.
- **Closed `GAP-L1` (`W4_3`):** Exact zero-curl disjoint-peer U-statistics for **arbitrary degree-$d$ polynomials** $U = J - \beta P(J)\mathbb{E}[L]$ ($G \ge d+1$).

### Speaker Notes (`3:55 – 4:45`)
> *"Does Level-2 curl produce cycling in SGD? On a single prompt, solve-rate length penalties like ALP and DDCA admit an integrating factor—preventing continuous cycling, though they still descend the coupled objective $U$ at cosine `-0.99`. Across multiple prompts sharing parameters—standard mini-batch RLVR—Frobenius integrability breaks, the Jacobian develops unstable spiral eigenvalues `+0.0251 ± 0.0860i`, and discrete `G=4` LOO SGD orbits a stable **Hopf limit cycle** for **5.99 full revolutions** without converging. Restoring one leave-one-out product-rule factor—and our Wave 4 degree-$d$ polynomial U-statistic—reduces curl to zero with zero extra rollouts. `THM-E9` ran in Halo V8.0/V8.1 on `Inkling-2-Mini`, matching Lean bit-for-bit with analytic curl `5.55e-17`."*

---

## Slide 07 — Beyond RLVR: Systems Math Driving Halo Speedups (`0:50`)

### On-Slide Layout (4 Pillars Connecting Papers `P1–P5` to Halo)
| Paper / Family | Lean 4.36 Formal Result | Halo / Systems Result |
| :--- | :--- | :--- |
| **`P1` Packing (`G2/G4` + Wave 4 Bridge)** | Closed end-to-end **`P1_EndToEndPhaseSplitEqualsRefBFD`** + tightened sharp record bound to **`D(2⌊log₂(C+1)⌋ + 1)`** | **`12.93×`** bit-exact BFD-FIFO in `halo-wt-hf` (`200/200` TRL parity); C++17 Phase-Split **`31–99×`** vs `std::set` REF-BFD |
| **`P2` Divergences (`D1/D3`)** | 1-pass exponential-family monoids + Nerode rank impossibility for 1-round JSD + universal **2-round `2+2`-scalar** $f$-div protocol | **`1.786×`** `opt-inkling` (`THM-G1` exact GC + `THM-D3` softcap CE `2.2e-8`); **`3.58M×`** lower entropy error at `V=200k` |
| **`P4+B9` Polar & Tensor Cores (`B1/B2/B9`)** | Noise-penalized minimax `S_R` (`O(υ²)`), Gram `≥ 0.84uκ` lower bound + `φ*=√2-1` rescue, H100 `128`-tile dominance (`K ≥ 20`) | `S_R` improves over Polar Express **`1,470×`** & Muon NS **`134,000×`** at `κ=10²`; 128-tile promotion cuts Hopper FP8 bias **`519×`** |
| **Looped Physics & `W4.4` Monoid (`F1/B3/W4.4`)** | Associative **`3×3` matrix error monoid $\Phi(L,b,v)$** (`33` proofs) + `THM-F1` **`23.41×`** Duhamel loop leverage ($1+\gamma+\gamma^2$ at $\gamma=4.26$) | Explains `LAW-A13` `||ΔW|| ≤ 0.015` cliff & `Wave 5.2-MiMiMo` Pass-2 untying (**`97.50%` SM90**, `0/48` `down_proj` drift) |

### Speaker Notes (`4:45 – 5:35`)
> *"`P6` is part of a six-paper systems-math library. In `P1`, Wave 4 closed the remaining end-to-end Lean bridge for Phase-Split BFD and sharpened the record bound by 1, complementing Halo's `12.93×` bit-exact packer. In `P2`, we proved why JSD cannot stream in 1 round and gave a universal 2-round `2+2`-scalar protocol, alongside `THM-G1` and `THM-D3` achieving `1.786×` on `Inkling`. In `P4+B9`, the centred minimax polar chain beats Muon Newton–Schulz by `134,000×` in BF16, and 128-tile promotion reduces Hopper FP8 swamping by `519×`. `THM-F1` Duhamel loop leverage (`23.41×` at `γ=4.26`) explains why untying Pass-2 in `Wave 5.2-MiMiMo` achieved `97.50%` SM90 accuracy with zero `down_proj` drift."*

---

## Slide 08 — The 5-Layer Formal Spine & 9 Live Bugs Patched (`0:50`)

### On-Slide Layout
```mermaid
flowchart BT
    L1["Layer 1: Lean 4.36 Kernel (123 decls, 0 sorry, external leanchecker PASS)"]
    L2["Layer 2: Typed Contracts & 29-Primitive Graph (<1 ms, 14/14 blowups caught)"]
    L3["Layer 3: Pure-Stdlib AST Pre-Gate (1.89 ms p50, 0.00% FPR)"]
    L4["Layer 4: Z3 Tile-SSA Verifier (8.1 ms p50, 0.00% FPR on 1,005 modules)"]
    L5["Layer 5: Gold-Mining DPO Synthesis + 23-Suite Contamination Firewall"]
    L1 --> L2 --> L3 --> L4 --> L5
```

**Production & Verifier Bugs Caught & Verified Patched (`9/9`, `0` Fuzz):**
1. **`spectral_polar.py` (`THM-B5` P0):** 12-step Lanczos undershoots **`96.6×`** (`nu=1.035` vs `σ₁=100`) → **`Inf/NaN`** divergence; fixed via Schatten-16 ladder (`nu=100.007`).
2. **`spectral_polar.py` (`THM-B2` P0):** BF16 Gram × FP32 operand breaks Gram consistency → **`517×–921×`** orthogonality loss → fixed (**`504×`** tighter).
3. **`distillation_divergences.py` (`THM-D1` P0):** CUDA JSD/RKL omits `_phi_bregman` → **`78%–38,200%`** error & negative rows → fixed (**`1,035×–369,752×`** sharper).
4. **`r3_sspo_switcher.py` & `triton_mamba2_ssd.py` (P1):** Sample-inclusive std curl (`0.074–0.105` → `1.1e-16`) + `7` missing `tl.where` NaN guards (`0.0 * inf = NaN`).
5. **Verifier Self-Audit (`propagator.py` & `tile_ssa_z3.py` P1):** Lean `W4.4` proved `propagator.py:353` drops $L_g^2$ (**`67.7%`** underestimate at `L_g=4.26`); Z3 bottom-of-loop `ptr += step` & `atomic_add` OOB FNs patched (`14/14` tests PASS).

### Speaker Notes (`5:35 – 6:25`)
> *"To enforce formal invariants in production code, Lean sits at the base of a **5-layer formal spine**—from millisecond AST and Z3 tile verifiers to DPO data synthesis. Our read-only audit reproduced and patched **nine concrete bugs** across Halo code and our own verifiers: a `96.6×` spectral bound undershoot causing `Inf/NaN` in polar orthogonalization, a `921×` Gram-precision mismatch, a `38,200%` CUDA divergence cancellation error, seven missing `tl.where` NaN guards in Mamba-2 SSD, a std-norm curl defect in `r3_sspo`, and a `67.7%` missing-$L_g^2$ soundness bug in our own contract propagator proved in Lean."*

---

## Slide 09 — Scope Calibration: Exact Claims, Limitations & Self-Errata (`0:45`)

### On-Slide Layout (Scope Calibration Matrix)
- **Literature Attribution (Zero Strawmen):**
  - **ExGRPO App. D Thm 1 (`2510.02245v2`):** Published theorem overclaim refuted.
  - **Clip-Cov (`2505.22617`) & AR3PO (`2509.25808`):** Make *no* ascent-preservation lemma claims; we certify **binary AR3PO Option II** as exact and characterize unanalyzed failure modes on graded rewards & detachment (not KL-Cov).
  - **Fair Cast (`2610.41073`):** Explicitly assumes **on-grid** BF16 weights (which `Q1.2` clause 1 *confirms*); our 42 tie-points apply strictly to **off-grid FP4 E2M1 + LoRA merging** (`THM-C2`).
- **Scope & Shipped-Code Accounting:**
  - `opt-hf`'s `12.93×` ships Succ64 BFD-FIFO (200/200 TRL parity); Phase-Split `P1` is our standalone `31–99×` C++17 + Lean algorithm.
  - `HaloUnified` has `49` declarations = **`48` mathematically distinct** (`P5_PropB_TightBound` ⊂ `A1_PropB_Sterbenz`) + **`74` Wave 4** = **`122` distinct**.
  - **Self-Errata Caught by Lean:** Caught a `+2.47%` omitted $+u^2$ term in our own `THM-A1 §8.6` manuscript ($k^*=22\to 21$) and formally refuted a missing $\Delta < 1$ hypothesis in our own frozen `P3_Thm2` spec.

### Speaker Notes (`6:25 – 7:10`)
> *"Scope calibration before Q&A. First, literature attribution: ExGRPO's App. D Theorem 1 is a published unbiasedness overclaim, whereas Clip-Cov and AR3PO made no gradient-ascent claims—and we certify AR3PO as exact on binary rewards. Second, Fair Cast analyzed on-grid BF16 weights, which our Lean theorem confirms; our 42 tie-points target off-grid FP4+LoRA merging. Third, formalization caught defects in our own work: a `+2.47%` algebraic omission in our `THM-A1` manuscript and a missing hypothesis in our frozen `P3` spec."*

---

## Slide 10 — Summary: Zero-Overhead Fixes & Verified Artifact (`0:50`)

### On-Slide Layout
- **Three Takeaways:**
  1. **Binary RLVR is a degenerate Level-0 subspace.** Moving to graded rewards, multi-prompt length penalties, or BF16 RTN moves estimators into **Level-2 non-integrability** (contact forms, Hopf limit cycles, and sign reversals).
  2. **Each obstruction has a zero-overhead exact fix:** Drop std-norm (Dr. GRPO / LOO), add one disjoint-peer factor (`Theorem LP` & degree-$d$ `GAP-L1`), key-dither advantages (`THM-H10` SR restores $d\omega \equiv 0$), and norm-cap replay/detachment (`THM-E13 budget_gate`).
  3. **Machine-checked artifact:** **122 distinct Lean 4.36 theorems**, **50/50 external `leanchecker` PASS**, **9 production/verifier bugs caught & patched**.
- **Closing Statement:** **Use exact zero-curl estimators when exactness costs zero extra rollouts.**

### Speaker Notes (`7:10 – 8:00`)
> *"Three summary points. First, binary single-prompt RLVR sits in a degenerate Level-0 subspace; under graded rewards, shared-parameter batches, or BF16 rounding, common heuristics become Level-2 non-integrable contact forms, orbit Hopf limit cycles, or point downhill. Second, each obstruction has a zero-overhead exact fix: one disjoint-peer product-rule factor, keyed stochastic rounding, or a norm-capped budget gate. Third, machine-checked Lean 4 verification caught errata in our own manuscripts and nine concrete bugs in production GPU code. Exact calculus here costs zero extra rollouts. Questions."*

---

## Reviewer Technical Q&A Reference (8 Cards)

> **Format:** Each card pairs a technical question from a NeurIPS Area Chair, cited author, or systems reviewer with a **2-sentence response** citing exact Lean theorem IDs and audited numbers.

---

### Card 1 — Single-Prompt Cycling vs. Multi-Prompt Non-Integrability
- **Reviewer Question:** *"On a single prompt, ALP's 1-form $\omega = dJ - \Lambda(J)\,d\mathbb{E}[L]$ has integrating factor $1/\Lambda(J)$, giving a strict Lyapunov function $\Psi$. Continuous flow cannot cycle on one prompt—does that contradict your cycling claim?"*
- **2-Sentence Response:**
  > Correct for a single prompt ($B=1$), which is why our paper places single-prompt ALP in **Level 1** (conformally exact, no continuous cycling, though it still descends the coupled objective $U$ at $\cos = -0.9906$ and converges to the wrong equilibrium $p_0 = 7/12$ vs. $1/8$). **Level 2** Frobenius non-integrability ($\omega \wedge d\omega \neq 0$) appears once multiple prompts share parameters ($B \ge 2$, standard mini-batch RLVR), where a KL-regularized $B=3$ supercritical Hopf limit cycle ($\beta L_{\max}=0.90 < 1$) executes **5.99 full orbital revolutions** in discrete $G=4$ LOO SGD while `E9_TheoremLP` ascends monotonically (`min dU = +3.20e-10`).

---

### Card 2 — Fair Cast (`arXiv:2610.41073`) Scope Attribution
- **Reviewer Question:** *"In Fair Cast (`2610.41073`) §3, the authors assume the FP32 master weight starts on the BF16 grid. Are your 42 BF16 tie-points claiming to refute Fair Cast?"*
- **2-Sentence Response:**
  > No—our Lean theorem `Q1_VoronoiMidpointTieFlip` (clause 1) **confirms** Fair Cast's on-grid regime (`0/256` violations for $|\delta| < 2^{-9}|w|$, refining the downward binade boundary at $k=128$ from $u/2$ to $u/4 = 2^{-9}|w|$). The 42/128 midpoint tie-points (`w = 387/256`, full-ULP flip $> 2^{-8}|w|$) apply strictly to extrapolating `$|\delta| < 2^{-9}|w|$ absorption` to **off-grid dequantized FP4 E2M1 + LoRA merging** (`THM-C2`), and prove that $\le 6$-bit / NVFP4 E4M3 scales are `100%` immune.

---

### Card 3 — Clip-Cov / AR3PO Attribution & Operating Points
- **Reviewer Question:** *"Where did Cui et al. (Clip-Cov) or Zhang et al. (AR3PO) claim $\langle\mathbb{E}[U], \nabla J\rangle \ge 0$? And does your `-10.46` Clip-Cov counterexample detach $r = 25\%$ of tokens rather than their $r = 2\times 10^{-4}$?"*
- **2-Sentence Response:**
  > Neither paper claims an ascent lemma—**ExGRPO App. D Thm 1** (`2510.02245v2`) is the published unbiasedness overclaim, whereas we certify **binary AR3PO Option II** as direction-exact (`Q2_GatedReweightingPotential`) and analyze Clip-Cov detachment (not KL-Cov, which vanishes on-policy) and graded-reward AR3PO as unanalyzed failure modes. While Lean witness `Q2_CovarianceGateReversal` certifies exact `-4183306709/400000000 = -10.4583 ||∇J||²` at $r=0.25$ (and flat-payoff drift `±6381/320000` at $\nabla J = 0$), bias scales as $\Theta(r\max|A|)$—reversing even at $r=2\times 10^{-3}$ near convergence (`-7.69`) and reversing `2.5–21.7%` of KernelForge prompts at $r \in [0.05, 0.25]$, while `THM-E13 budget_gate` ($\rho=0.10$) maintains `0.0%` reversals and `min cos = +0.9935`.

---

### Card 4 — Why Binary Math RLVR Trains Without Contact Curl
- **Reviewer Question:** *"If GRPO std-normalization is a Level-2 contact form everywhere on the simplex, why did DeepSeek-R1 and binary math RLVR runs train without exhibiting this obstruction?"*
- **2-Sentence Response:**
  > Our binary-reward exactness theorems (`W4_2b_BinaryGRPO2ExactMiracle`, `W4_2b_BinaryGRPO3ExactMiracle`) account for that regime: on binary `0/1` math verifiers on a single prompt, GRPO std-normalization collapses to **Level 0 Exact** (`= c · ∇J` for all $\varepsilon \ge 0$), with zero curl. The contact-form obstruction (`W4_2a_UniversalRegularizedGRPOContactTheorem`, $\omega_\varepsilon \wedge d\omega_\varepsilon \equiv -2\operatorname{Pf}(M_\varepsilon) < 0$ for all $\varepsilon \ge 0$) activates under **graded rewards** (speedups or partial credit), where it can reverse a graded bandit gradient to `-137.90 ||∇J||²`—eliminated at zero cost by dropping std-norm (Dr. GRPO / LOO).

---

### Card 5 — BF16 Quantization Curl vs. Monte Carlo Noise
- **Reviewer Question:** *"Is BF16 quantization curl (`+1/256` on `(0,1,3)`) meaningful compared to Monte Carlo rollout noise in RLVR?"*
- **2-Sentence Response:**
  > Monte Carlo rollout noise is zero-mean and averages down as $O(1/\sqrt{B})$, whereas deterministic BF16 RTN curl (`W4_1b_rn8_GradedCurlObstruction`, `W4_1c_rn8_FrobeniusNonIntegrable`: `+503,637/16,777,216` Frobenius 3-form) is a **systematic, non-vanishing bias** amplified by $\kappa(G)$ under spectral optimizers like Muon (where a `2.5%` tail-aligned perturbation at $\kappa=50$ flips Muon from ascent to descent, `cos = -0.096`). Because `THM-H10` $k=16$-bit keyed stochastic rounding requires zero extra memory, is bitwise sharding-invariant (`0 / 8.39M` mismatches across TP resharding), and restores $d\omega_{\mathrm{SR}} \equiv 0$ identically (`W4_1d_KeyedSRZeroCurl`), eliminating quantization curl incurs no memory or rollout overhead.

---

### Card 6 — Defects Caught by Formalization
- **Reviewer Question:** *"Did Lean 4 merely formalize post-hoc algebra from your Python scripts, or did verification catch actual mathematical and implementation bugs?"*
- **2-Sentence Response:**
  > Formalization caught defects in **both** our manuscripts and production code: Lean exposed an omitted $+u^2$ term (`+2.4702%` gap, shifting $k^*=22\to 21$) in our `THM-A1 §8.6` manuscript, formally refuted a missing $\Delta < 1$ hypothesis in our frozen `P3_Thm2` spec at $(B=2, \Delta=3)$, and proved in `Wave4BridgeAndMonoid` that `propagator.py:353` underestimates RMS error by **`> 67%`** at `L_g = 4.26`. Across Halo worktrees, the code-to-math audit reproduced and patched **9/9 bugs**—including a `96.6×` Lanczos divergence into `Inf/NaN` in `spectral_polar.py`, a `38,200%` CUDA divergence cancellation error in `distillation_divergences.py`, and `7` missing `tl.where` NaN guards in `triton_mamba2_ssd.py`.

---

### Card 7 — Shipped vs. Standalone Systems Attribution
- **Reviewer Question:** *"Did `halo-wt-hf`'s `12.93×` speedup run your Lean `P1` Phase-Split BFD algorithm, and did `THM-E9` alone produce the KernelForge score?"*
- **2-Sentence Response:**
  > No—shipped and standalone components are accounted separately: `halo-wt-hf`'s `12.93×` ships Succ64 Greedy BFD-FIFO (`200/200` bit-exact TRL 1.14.2 parity), while Lean-certified Phase-Split BFD (`P1_EndToEndPhaseSplitEqualsRefBFD` + sharp `D(2⌊log₂(C+1)⌋+1)` bound) is a standalone `31–99×` C++17 algorithm matching smallest-index REF-BFD bit-for-bit. Likewise, `THM-E9` Theorem LP ran live in Halo's V8.0/V8.1 on-policy runs (`v7_reward.py`, `err_vs_lean = 0.0`, `curl ≤ 5.55e-17`), while the Dec 9 run combined `m_eff`, concise DPO, 48-expert LoRA, and `Wave 5.2-MiMiMo` Pass-2 untying (`97.50%` SM90).

---

### Card 8 — Scope of Prefix-Tree `BLUP(k)` Impossibility
- **Reviewer Question:** *"If `Q3_UniformShrinkageImpossibility` proves that `BLUP(k)` strictly increases gradient MSE over LOO for every $G \ge 3$ and every finite $k \ge 0$, are prefix-tree baselines (TEMPO / TreePO / BPO) ineffective?"*
- **2-Sentence Response:**
  > Not ineffective—only **not uniformly dominant**, contrary to what scalar-advantage variance bounds like BPO Thm 4.3 suggest. On early-plan regimes where sibling values genuinely diverge from the root value, unbiased `BLUP(k)` reduces gradient MSE by `22–28%`, while our Lean theorems prove that no single $k$ dominates everywhere (`+(4k+5)/(192(2k+1)²)` excess on symmetric trees) and split-dependent switching leaks `-1/54` bias (`Q3_RadixFutureLeakageBias`), motivating pairing unbiased LOO tree baselines with the **`E14` energy guard** (reducing worst-case adversarial excess by **`90–92%`** while retaining **`92.8–98.8%`** of flat early gains).
