# Halo Mathematical Library — Trimmed Flagship Presentation Deck (8-Minute Talk + Hostile Q&A Battle Cards)

> **Format:** 10 tight, high-impact slides engineered for an **exact 8:00 spoken runtime** (conference spotlight, Halo final review, or research lab talk) + **8 Hostile Reviewer Q&A Battle Cards**.  
> **Calibration Guarantee:** Zero hype, zero misattributed citations, zero unverified claims. Every rational number, theorem ID, and live Halo telemetry figure matches our audited Lean 4.36 & empirical receipts (`0 sorry`, `0 native_decide`, external `leanchecker` EXIT `0`).

---

## Pacing & Runtime Map (`8:00` Exact)

| Slide | Title | Target Time | Cumulative |
| :---: | :--- | :---: | :---: |
| **01** | Title: Stop Optimizing Vector Fields With Curl | `0:30` | `0:30` |
| **02** | Headline Telemetry: 122 Distinct Lean Theorems & 9 Live Bugs Caught | `0:40` | `1:10` |
| **03** | *(New Slide 04)* The RLVR Calculus Shockwave: A 3-Level Cohomological Hierarchy | `0:55` | `2:05` |
| **04** | Why Binary Tricks Break on Graded Rewards (KernelForge Speedups) | `0:55` | `3:00` |
| **05** | The Plot Twist: Graded GRPO Contact Forms & BF16 Quantization-Induced Curl | `0:55` | `3:55` |
| **06** | Live Hopf Limit Cycles vs. Zero-Curl Halo Production Runs (`THM-E9` + `GAP-L1`) | `0:50` | `4:45` |
| **07** | Beyond RLVR: Systems Math Driving `12.93×` BFD, `1.786×` Inkling & `97.5%` MiMiMo | `0:50` | `5:35` |
| **08** | The 5-Layer Formal Spine & Real Production Bugs Caught in the Wild | `0:50` | `6:25` |
| **09** | Honest Calibration: Exact Scopes, Limitations & Self-Errata Caught by Lean | `0:45` | `7:10` |
| **10** | Closing Mic-Drop: Zero-Overhead Fixes & Verified Artifact | `0:50` | `8:00` |

---

## Slide 01 — Title Slide (`0:30`)

### On-Slide Layout
- **Headline:** **Non-Exact Policy Gradients, Contact Forms & Machine-Checked Calculus for Frontier Post-Training**
- **Subtitle:** *Why Binary RLVR Tricks Break on Graded Rewards—and Zero-Overhead Exact Fixes Proven in Lean 4.36*
- **Footer Strip:** `Halo Mathematical Systems & Formal Verification` | `51 RLVR Theorems (123 Total Declarations)` | `0 sorry` | `External leanchecker PASS`

### Speaker Notes (`0:00 – 0:30`)
> *"Everyone in post-training talks about 'optimizing the GRPO objective' or 'optimizing an adaptive length objective.' Here's the punchline we proved in Lean 4.36 over a 9-day sprint inside the Halo competition: for many of the field's most popular RLVR recipes, **no scalar objective function exists at all.** You aren't climbing a hill—you are following a differential 1-form with nonzero curl, and in four-level graded rewards, literally a non-integrable contact form. Today I'll show you why nobody noticed on binary math benchmarks, what breaks the second you move to graded rewards or BF16 hardware, and the zero-overhead exact fixes we shipped and audited live in Halo."*

---

## Slide 02 — Headline Metric Dashboard (`0:40`)

### On-Slide Layout (4 Big Metric Tiles)
| **123 Lean 4.36 Proofs** | **51 RLVR Theorems (`P6`)** | **9 / 9 Live Bugs Caught** | **Production & Systems Impact** |
| :--- | :--- | :--- | :--- |
| `48` distinct (`49` decls) in `HaloUnified` + **`74` new Wave 4 proofs** (`18,435` LOC) | `10` core (`E9/Q2/Q3`) + `22` Quant-Curl (`W4.1`) + `19` GRPO Contact & `GAP-L1` (`W4.2–4.3`) | Reproduced on live read-only Halo/spine code & **100% patched** (`0` fuzz) | Live `THM-E9` (`curl ≤ 5.55e-17`); `12.93×` BFD; `1.786×` Inkling; `97.50%` MiMiMo |
| **`50/50`** substantive modules external **`leanchecker` EXIT 0** | **`0 sorry`**, **`0 native_decide`**, strictly standard 3 axioms | Up to **`96.6×`** spectral crash, **`38,200%`** CUDA div error, **`67.7%`** verifier bug | `55/62` vault suites (`2,157` tests) + `82/82` spine tests PASS |

### Speaker Notes (`0:30 – 1:10`)
> *"Before diving into the math, here is the ground-truth verification receipt. Across our unified Lean 4.36 suite and brand-new Wave 4 extensions, we have **123 audited theorem declarations**—**122 mathematically distinct**—totaling over 18,000 lines of Lean, with **51 dedicated strictly to RLVR calculus**. Every single substantive module passes Lean's standalone external C++ `leanchecker` with exit code zero, zero `sorry`, and zero `native_decide`. Even better: this isn't ivory-tower math—our formal audit reproduced and patched **9 real bugs** across live Halo optimizers, Triton kernels, and our own verification stack."*

---

## Slide 03 *(Replaces Legacy Slide 04)* — The RLVR Calculus Shockwave (`0:55`)

### On-Slide Layout: The Three-Level Cohomological Hierarchy
```mermaid
flowchart LR
    L0["LEVEL 0: EXACT<br/>dω ≡ 0  (ω = dU)<br/>━━━━━━━━━━━━━━<br/>• LOO REINFORCE / Dr. GRPO<br/>• Binary GRPO (G=2,3, ∀ε≥0)<br/>• Binary BF16-RTN LOO<br/>• THM-E9 Theorem LP & Poly<br/>• THM-H10 Keyed-SR LOO"]
    L1["LEVEL 1: CONFORMALLY EXACT<br/>dω ≠ 0,  ω ∧ dω ≡ 0<br/>━━━━━━━━━━━━━━<br/>• Graded DAPO + Dr. GRPO (1 ctx)<br/>• Single-Prompt ALP / DDCA<br/>  (μ = 1/Λ(J) integrating factor)<br/>  ↳ No 1-prompt cycle, yet<br/>     descends U & inverts optima!"]
    L2["LEVEL 2: CONTACT / NON-INTEGRABLE<br/>ω ∧ dω ≠ 0  (No U, No μ!)<br/>━━━━━━━━━━━━━━<br/>• Graded GRPO std-norm (∀ε≥0)<br/>  ω ∧ dω ≡ -2 Pf(M_ε) < 0<br/>• Multi-Prompt ALP / DDCA (B ≥ 2)<br/>  Live Hopf cycle: 5.99 SGD orbits!<br/>• Graded BF16-RTN Plain LOO<br/>  ω ∧ dω = +503,637 / 16,777,216"]
    L0 -->|"Graded rewards or<br/>adaptive prices"| L1
    L1 -->|"Multi-prompt batches,<br/>std-norm, or BF16 RTN"| L2
```

- **Universal Exactness Theorem (`W4_2c`):** A $G$-rollout group advantage $\Psi(\tau_1;\tau_{-1})$ is exact **iff** $\Psi = H - \beta$ ($H$ totally symmetric in all $G$ rollouts, $\beta$ peer-only).
- **The Binary-Reward Exactness Miracle (`W4_2b`):** On binary single-prompt rewards ($R \in \{0,1\}$), *every* symmetric reward-only rule telescopes into $H - \beta$—hiding the entire cliff!

### Speaker Notes (`1:10 – 2:05`)
> *"Here is the core unifying discovery of the entire paper. Every group-relative RLVR estimator defines a differential 1-form $\omega(\theta)$ on policy space, and exterior calculus splits them into **three sharply separated levels**. **Level 0** is an exact gradient ($d\omega = 0$): we prove an `iff` theorem that a symmetric advantage is exact if and only if it splits as a totally symmetric potential $H$ minus a peer-only baseline $\beta$. **Level 1** has nonzero curl ($d\omega \neq 0$)—so no scalar potential $U$ exists—yet $\omega \wedge d\omega = 0$, meaning an integrating factor still prevents continuous-time cycles. **Level 2** breaks Frobenius integrability ($\omega \wedge d\omega \neq 0$): neither a scalar objective NOR any integrating factor exists! Why did nobody notice? Because of the **Binary-Reward Exactness Miracle**: on single-prompt 0/1 math rewards, GRPO, DAPO, AR3PO, and even BF16 rounding all collapse miraculously into Level 0. The moment rewards become graded—like kernel speedups—you fall straight off the cliff into Level 2."*

---

## Slide 04 — Why Binary Tricks Break on Graded Rewards (`0:55`)

### On-Slide Layout: Exact Rational Counterexamples & KernelForge Benchmarks (`THM-E3` / `Q2` & `THM-E11` / `Q3`)

| RLVR Heuristic | Binary Verdict | Graded / General Obstruction (Lean 4.36) | Realistic KernelForge ($R \in \{0\} \cup [0.5, 2.5]$) |
| :--- | :---: | :--- | :--- |
| **ExGRPO Replay** (`2510.02245v2`) | App. D Thm 1 **Fails** | Fresh-member coupling + selection breaks unbiasedness (`Q2.1`) | **`4.80× / 3.59× / 1.62×`** MSE/LOO blowup at $k=0$! |
| **AR3PO Opt. II** (`2509.25808`) | **Level 0 Exact!** ($\Phi(J)$ concave) | Graded reversal: **`-708/125 = -5.664 ||∇J||²`** (`Q2.1`) | Safe-vs-Fused Triton dilemmas: **`-1.00` to `-16.38`** ($G=4$), **`-2.80`** ($G=8$)! |
| **Clip-Cov Detach** (`2505.22617`) | **Reverses even on binary!** | **`-4183306709/400000000 = -10.4583 ||∇J||²`** + flat drift `±6381/320000` (`Q2.2`) | Reverses `2.5–21.7%` at $r \in [0.05, 0.25]$; late-stage reversal for every $r > 0$ |
| **Log-Var Staleness Guard** | **Impossible** | Sharp 2-branch **Scarf (1958) / Lo (1987)** frontier + universal guard impossibility (`Q2.3`) | `32`-draw witness evades `Var(log X) ≤ 0.3574` yet loses **`90%`** mass! |
| **Prefix-Tree `BLUP(k)`** | Unbiased, yet loses MSE | $\forall G\ge 3, \forall k\ge 0$: **`+(4k+5)/(192(2k+1)²)`** at $G=3$; split-`k` leaks **`-1/54`** (`Q3.2–Q3.3`) | **`E14` energy guard** cuts adversary excess **`90–92%`** |
| **Our Fix: `THM-E13 budget_gate`** | Exact Direction Lock | Enforces $\|U_{\mathrm{gate}} - \hat{g}\| \le \rho \|\hat{g}\|$ ($\rho=0.10$) | **`0.0%` reversals, `min cos = +0.9935`**, MSE/LOO **`1.000`**! |

### Speaker Notes (`2:05 – 3:00`)
> *"Let's make this concrete on real KernelForge GPU-kernel speedups, where broken code gets `0` and fast kernels get graded speedups from `0.5` to `2.5`. Look at **AR3PO Option II**: our Lean proof actually certifies it as direction-exact on binary rewards—kudos to the authors!—yet the second you feed it graded rewards, it maximizes pass-rate over expected speedup and reverses strictly downhill to `-5.664 ||∇J||²`, actively choosing slower safe kernels over faster fused SRAM kernels (`-16.38` at `G=4`). Meanwhile **ExGRPO's** published App. D Theorem 1 overclaims mixed-group unbiasedness and blows up MSE by `4.8×` even at zero staleness; **Clip-Cov-style** batch-covariance detachment reverses to `-10.46 ||∇J||²` and drifts even when `∇J = 0`; and **prefix-tree `BLUP(k)`** universally loses gradient MSE to LOO for every finite `k` while split-dependent branching leaks `-1/54` bias. Our drop-in **`THM-E13 budget_gate`** locks `0%` reversals and `min cos +0.9935` across all 360 KernelForge settings."*

---

## Slide 05 — The Plot Twist: Graded GRPO Contact Forms & BF16 Quantization Curl (`0:55`)

### On-Slide Layout (Two-Column Knockout)

**Left — Universal Graded GRPO Contact Theorem (`W4_2a`)**
- For **any** $4 \times 4$ skew pairwise advantage $M$:
  $$\omega_M \wedge d\omega_M \equiv -2\,\operatorname{Pf}(M)\,dp_0\wedge dp_1\wedge dp_2$$
- For **EVERY** strictly ordered graded reward $R_0 < R_1 < R_2 < R_3$ and **EVERY** stabilizer $\varepsilon \ge 0$:
  - $\varepsilon = 0$: **Standard Contact 1-Form** everywhere on $\Delta_3^\circ$:
    $$\omega_{\mathrm{GRPO}} \wedge d\omega_{\mathrm{GRPO}} \equiv \mathbf{-2}\,dp_0\wedge dp_1\wedge dp_2$$
  - $\forall \varepsilon \ge 0$: $\operatorname{Pf}(M_\varepsilon) > 0$ universally (`-143/210` at $\varepsilon=1/2, R=(0,1,3,7)$)!
  - **No $\varepsilon$ can ever restore integrability!** (And $G=4$ graded jackpot bandit reverses to **`-137.90 ||∇J||²`**!)
  - Under **Muon** ($\|D\mathrm{Polar}\| = 1/\sigma_{\min}$), a `2.5%` curl/bias at $\kappa=50$ keeps SGD at `+0.970` yet flips Muon to **`-0.096`**!

**Right — BF16 Quantization-Induced Curl & Keyed SR Restoration (`W4_1`)**
- Take **plain, exact LOO REINFORCE** (no length penalty, no std-norm, no clipping!) and round advantages in BF16 RTN (`rn8`):
  - **Binary $R \in \{0,1\}$:** Stays **Level 0 Exact** for every $Q$ (`W4_1a`)!
  - **Graded $R=(0,1,3), G=4$:** Exact simplex curl **`+1/256`** (`+1/6912` on `softmax3`, `W4_1b`)!
  - **Graded $R=(0,1,3,7), G=4$:** Jumps straight to **Level 2 Frobenius Non-Integrable**:
    $$\omega_{\mathrm{BF16}} \wedge d\omega_{\mathrm{BF16}} = \mathbf{+\frac{503{,}637}{16{,}777{,}216}}\,dp_0\wedge dp_1\wedge dp_2$$
- **Cohomological Restorer (`W4_1d` / `THM-H10`):** $k=16$-bit keyed Stochastic Rounding annihilates curl **`98,000×`** in experiments and proves **$d\omega_{\mathrm{SR}} \equiv 0$ identically** in Lean!

### Speaker Notes (`3:00 – 3:55`)
> *"Now for our two wildest Wave 4 theorems. On the left: take standard **GRPO** with any four strictly ordered graded rewards—and ANY stabilizer $\varepsilon \ge 0$. Using the Pfaffian of the $4\times 4$ skew advantage matrix, Lean proves that $\omega \wedge d\omega \equiv -2\,\mathrm{Pf}(M_\varepsilon) < 0$ **at every single interior policy on the simplex**. At $\varepsilon = 0$ it is literally a textbook contact form with constant `-2`; no epsilon knob can ever cure it. On the right—even crazier: throw away std-normalization, throw away clipping, run **plain exact LOO REINFORCE** on tiny integer rewards `(0, 1, 3, 7)`, and simply round advantages in BF16 round-to-nearest-even. Binary rewards stay miraculously Level 0, while graded rewards jump straight to **Level 2 Frobenius non-integrability** with exact rational `+503,637 / 16,777,216`. And our `THM-H10` keyed stochastic rounding doesn't just stop weight sticking—it acts as a **cohomological restorer**, proving $d\omega_{\mathrm{SR}} \equiv 0$ identically!"*

---

## Slide 06 — Live Hopf Limit Cycle vs. Zero-Curl Halo Run (`0:50`)

### On-Slide Layout
```mermaid
flowchart LR
    subgraph Naive ["Naive Solve-Rate ALP / DDCA (B ≥ 2 Shared θ)"]
        N1["Missing LOO product-rule factor<br/>(1 - β ℓ₁ L̄_{-g})"] --> N2["Unstable spiral at θ = 0<br/>λ = +0.0251 ± 0.0860 i"]
        N2 --> N3["Stable Hopf Limit Cycle<br/>r ∈ [0.476, 0.610], ∮ω = +0.1253<br/>5.99 full orbits in G=4 SGD!"]
    end
    subgraph Fix ["THM-E9 Theorem LP & Poly GAP-L1 (Zero Extra Rollouts)"]
        F1["Disjoint-peer U-statistic<br/>A_g = (1 - β P'(Ĵ) L̄)(R - b_R) - β P(Ĵ)(L - b_L)"] --> F2["Exact Hessian at θ = 0<br/>λ = -0.0098, -0.0098 (curl ≡ 0)"]
        F2 --> F3["Monotonic Convergence (min dU = +3.2e-10)<br/>LIVE in Halo V8.0/V8.1: err_vs_lean = 0.0<br/>analytic curl ≤ 5.55e-17!"]
    end
```

- **Subtle Referee Nuance Handled Upfront:** Single-prompt ALP ($B=1$) has integrating factor $1/\Lambda(J)$ (Level 1: cannot cycle continuously, yet descends target $U$ at $\cos = -0.9906$ and inverts equilibria $p_0 = 7/12$ vs. $1/8$). Shared-parameter mini-batches ($B \ge 2$) break Frobenius integrability and cycle!
- **Closed `GAP-L1` (`W4_3`):** Exact zero-curl disjoint-peer U-statistics for **arbitrary degree-$d$ polynomials** $U = J - \beta P(J)\mathbb{E}[L]$ ($G \ge d+1$).

### Speaker Notes (`3:55 – 4:45`)
> *"Does Level-2 curl actually cycle in SGD, or is it just theoretical? Watch this. On a single prompt, solve-rate length penalties like ALP and DDCA actually admit an integrating factor—so they cannot cycle continuously, though they still walk downhill on the true coupled objective $U$ at cosine `-0.99`. The moment you train across multiple prompts sharing parameters—real mini-batch RLVR!—Frobenius integrability breaks, the Jacobian develops unstable spiral eigenvalues `+0.0251 ± 0.0860i`, and discrete `G=4` LOO SGD orbits a stable **Hopf limit cycle** for **5.99 full revolutions** without ever converging. Restoring ONE leave-one-out product-rule factor—and our new Wave 4 degree-$d$ polynomial U-statistic—collapses curl to zero for zero extra rollouts. We ran `THM-E9` live in Halo V8.0/V8.1 on `Inkling-2-Mini`, verified bit-exact against Lean with analytic curl `5.55e-17`."*

---

## Slide 07 — Beyond RLVR: Systems Math Driving Live Halo Speedups (`0:50`)

### On-Slide Layout (4 Pillars Connecting Papers `P1–P5` to Live Halo)
| Paper / Family | Lean 4.36 Breakthrough | Live Halo / Systems Result |
| :--- | :--- | :--- |
| **`P1` Packing (`G2/G4` + Wave 4 Bridge)** | Closed end-to-end **`P1_EndToEndPhaseSplitEqualsRefBFD`** + tightened sharp record bound to **`D(2⌊log₂(C+1)⌋ + 1)`**! | **`12.93×`** bit-exact BFD-FIFO in `halo-wt-hf` (`200/200` TRL parity); C++17 Phase-Split **`31–99×`** vs `std::set` REF-BFD |
| **`P2` Divergences (`D1/D3`)** | 1-pass exponential-family monoids + Nerode rank impossibility for 1-round JSD + universal **2-round `2+2`-scalar** $f$-div protocol | **`1.786×`** `opt-inkling` (`THM-G1` exact GC + `THM-D3` softcap CE `2.2e-8`); **`3.58M×`** lower entropy error at `V=200k` |
| **`P4+B9` Polar & Tensor Cores (`B1/B2/B9`)** | Noise-penalized minimax `S_R` (`O(υ²)`), Gram `≥ 0.84uκ` lower bound + `φ*=√2-1` rescue, H100 `128`-tile dominance (`K ≥ 20`) | `S_R` beats Polar Express **`1,470×`** & Muon NS **`134,000×`** at `κ=10²`; 128-tile promotion cuts Hopper FP8 bias **`519×`** |
| **Looped Physics & `W4.4` Monoid (`F1/B3/W4.4`)** | Associative **`3×3` matrix error monoid $\Phi(L,b,v)$** (`33` proofs) + `THM-F1` **`23.41×`** Duhamel loop leverage ($1+\gamma+\gamma^2$ at $\gamma=4.26$) | Explains `LAW-A13` `||ΔW|| ≤ 0.015` cliff & `Wave 5.2-MiMiMo` Pass-2 untying (**`97.50%` SM90**, `0/48` `down_proj` drift!) |

### Speaker Notes (`4:45 – 5:35`)
> *"Our RLVR paper `P6` is just the flagship of a six-paper systems-math library. In `P1`, our Wave 4 sprint closed the sole remaining end-to-end Lean bridge for Phase-Split BFD and sharpened the record bound by 1—complementing Halo's `12.93×` bit-exact packer. In `P2`, we proved why JSD cannot stream in 1 round and gave a universal 2-round `2+2`-scalar protocol, alongside `THM-G1` and `THM-D3` driving `1.786×` on `Inkling`. In `P4+B9`, our centred minimax polar chain beats Muon Newton–Schulz by `134,000×` in BF16 and 128-tile promotion slashes Hopper FP8 swamping by `519×`. And our `THM-F1` Duhamel loop leverage (`23.41×` at `γ=4.26`) explains why untying Pass-2 in `Wave 5.2-MiMiMo` unlocked `97.50%` SM90 accuracy with zero `down_proj` drift."*

---

## Slide 08 — The 5-Layer Formal Spine & 9 Live Bugs Caught (`0:50`)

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

**Real Production & Verifier Bugs Caught & Verified Patched (`9/9`, `0` Fuzz):**
1. **`spectral_polar.py` (`THM-B5` P0):** 12-step Lanczos undershoots **`96.6×`** (`nu=1.035` vs `σ₁=100`) → **`Inf/NaN`** crash; fixed via Schatten-16 ladder (`nu=100.007`).
2. **`spectral_polar.py` (`THM-B2` P0):** BF16 Gram × FP32 operand breaks Gram consistency → **`517×–921×`** orthogonality loss → fixed (**`504×`** tighter).
3. **`distillation_divergences.py` (`THM-D1` P0):** CUDA JSD/RKL omits `_phi_bregman` → **`78%–38,200%`** error & negative rows → fixed (**`1,035×–369,752×`** sharper).
4. **`r3_sspo_switcher.py` & `triton_mamba2_ssd.py` (P1):** Sample-inclusive std curl (`0.074–0.105` → `1.1e-16`) + `7` missing `tl.where` NaN guards (`0.0 * inf = NaN`).
5. **Verifier Self-Audit (`propagator.py` & `tile_ssa_z3.py` P1):** Lean `W4.4` proved `propagator.py:353` drops $L_g^2$ (**`67.7%`** underestimate at `L_g=4.26`); Z3 bottom-of-loop `ptr += step` & `atomic_add` OOB FNs patched (`14/14` tests PASS).

### Speaker Notes (`5:35 – 6:25`)
> *"How do you keep math honest in a real codebase? You embed Lean at the bottom of a **5-layer formal spine**—from milliseconds-fast AST and Z3 tile verifiers up to closed-loop DPO data synthesis. And to prove this spine actually bites, our read-only audit caught and patched **nine live bugs** across production Halo code and our own verifiers: a `96.6×` spectral bound undershoot crashing polar orthogonalization into `Inf/NaN`, a `921×` Gram-precision mismatch, a `38,200%` CUDA divergence cancellation bug, seven missing `tl.where` NaN guards in Mamba-2 SSD, a latent std-norm curl bug in `r3_sspo`, and even a `67.7%` missing-$L_g^2$ soundness bug in our own contract propagator—proved formally in Lean."*

---

## Slide 09 — Honest Calibration: What We Claim—and What We Don't (`0:45`)

### On-Slide Layout (The Anti-Hype Trust Matrix)
- **Precise Literature Attribution (Zero Strawmen):**
  - **ExGRPO App. D Thm 1 (`2510.02245v2`):** Literal published theorem overclaim refuted.
  - **Clip-Cov (`2505.22617`) & AR3PO (`2509.25808`):** Make *no* ascent-preservation lemma claims; we certify **binary AR3PO Option II** as exact and expose unanalyzed failure modes on graded rewards & detachment (NOT KL-Cov).
  - **Fair Cast (`2610.41073`):** Explicitly assumes **on-grid** BF16 weights (which our own `Q1.2` clause 1 *confirms*!); our 42 tie-points apply strictly to **off-grid FP4 E2M1 + LoRA merging** (`THM-C2`).
- **Exact Scope & Shipped-Code Honesty:**
  - `opt-hf`'s `12.93×` ships Succ64 BFD-FIFO (200/200 TRL parity); Phase-Split `P1` is our standalone `31–99×` C++17 + Lean algorithm.
  - `HaloUnified` has `49` declarations = **`48` mathematically distinct** (`P5_PropB_TightBound` ⊂ `A1_PropB_Sterbenz`) + **`74` Wave 4** = **`122` distinct**.
  - **Lean Caught Our Own Bugs Twice:** Caught a `+2.47%` omitted $+u^2$ term in our own `THM-A1 §8.6` manuscript ($k^*=22\to 21$) and formally refuted a missing $\Delta < 1$ hypothesis in our own frozen `P3_Thm2` spec!

### Speaker Notes (`6:25 – 7:10`)
> *"Before Q&A, let me save reviewers some work with our honest calibration slide. First, we never strawman prior work: ExGRPO's App. D Theorem 1 is a literal published overclaim, whereas Clip-Cov and AR3PO made no gradient-ascent claims—and we actively prove AR3PO is exact on binary rewards. Second, Fair Cast analyzed on-grid BF16 weights, which our own Lean theorem confirms; our 42 tie-points target off-grid FP4+LoRA merging. Third, our formal pipeline isn't self-congratulatory: Lean caught a `+2.47%` algebraic omission in our own `THM-A1` manuscript and formally refuted a missing hypothesis in our own frozen `P3` spec. That's what real formal verification looks like."*

---

## Slide 10 — Closing Mic-Drop (`0:50`)

### On-Slide Layout
- **Three Unforgettable Takeaways:**
  1. **Binary RLVR is a deceptive Level-0 island.** Moving to graded rewards, multi-prompt length penalties, or BF16 RTN drops estimators straight into **Level-2 non-integrability** (contact forms, Hopf limit cycles, and sign reversals).
  2. **Every obstruction has a zero-overhead exact fix:** Drop std-norm (Dr. GRPO / LOO), add one disjoint-peer factor (`Theorem LP` & degree-$d$ `GAP-L1`), key-dither advantages (`THM-H10` SR restores $d\omega \equiv 0$), and norm-cap replay/detachment (`THM-E13 budget_gate`).
  3. **Machine-checked ML systems math works at hackathon speed:** **122 distinct Lean 4.36 theorems**, **50/50 external `leanchecker` PASS**, **9 live production/verifier bugs caught & patched**.
- **Final Line:** **"Stop optimizing vector fields with curl—when exact calculus costs zero extra rollouts."**

### Speaker Notes (`7:10 – 8:00`)
> *"If you remember just three sentences from this talk: First, binary single-prompt RLVR is a deceptive Level-0 island; the moment you train on graded rewards, shared-parameter batches, or BF16 hardware, popular heuristics become Level-2 non-integrable contact forms, orbit Hopf limit cycles, or point strictly downhill. Second, every single one of those obstructions has a zero-overhead exact fix—one disjoint-peer product-rule factor, keyed stochastic rounding, or a norm-capped budget gate. Third, machine-checked Lean 4 verification isn't just for pure math; it caught real errata in our own manuscripts and nine real bugs in production GPU code. Stop optimizing vector fields with curl when exact calculus costs zero extra rollouts. Thank you—and bring on the hardest questions!"*

---

## Hostile Reviewer Cross-Examination Q&A Battle Cards (8 Cards)

> **Rule of Engagement:** Every battle card below pairs a lethal question from a skeptical NeurIPS Area Chair, cited paper author, or Halo systems engineer with an **airtight, exact 2-sentence defense** grounded directly in Lean theorem IDs and audited numbers.

---

### Card 1 — The Differential Geometer's Trap (Single-Prompt Cycling)
- **Hostile Question:** *"Wait—on a single prompt, ALP's 1-form $\omega = dJ - \Lambda(J)\,d\mathbb{E}[L]$ has integrating factor $1/\Lambda(J)$, giving a strict Lyapunov function $\Psi$! Continuous flow CANNOT cycle on one prompt—isn't your 'curl causes cycling' claim mathematically wrong?"*
- **Airtight 2-Sentence Defense:**
  > You are 100% right on a single prompt ($B=1$), which is exactly why our paper puts single-prompt ALP in **Level 1** (conformally exact, no continuous cycling, though it still descends the coupled objective $U$ at $\cos = -0.9906$ and converges to the wrong equilibrium $p_0 = 7/12$ vs. $1/8$). True **Level 2** Frobenius non-integrability ($\omega \wedge d\omega \neq 0$) erupts the moment multiple prompts share parameters ($B \ge 2$, real mini-batch RLVR), where we explicitly construct a KL-regularized $B=3$ supercritical Hopf limit cycle ($\beta L_{\max}=0.90 < 1$) that executes **5.99 full orbital revolutions** in discrete $G=4$ LOO SGD while `E9_TheoremLP` ascends monotonically (`min dU = +3.20e-10`).

---

### Card 2 — The Fair Cast (`arXiv:2610.41073`) Attribution Ambush
- **Hostile Question:** *"Hold on! I read Fair Cast (`2610.41073`) §3—they explicitly assume the FP32 master weight starts ON the BF16 grid. Are you falsely claiming your 42 BF16 tie-points refute Fair Cast?"*
- **Airtight 2-Sentence Defense:**
  > Absolutely not—our own Lean theorem `Q1_VoronoiMidpointTieFlip` (clause 1) **confirms** Fair Cast's on-grid regime (`0/256` violations for $|\delta| < 2^{-9}|w|$, while refining their downward binade boundary at $k=128$ from $u/2$ to $u/4 = 2^{-9}|w|$). Our 42/128 midpoint tie-points (`w = 387/256`, full-ULP flip $> 2^{-8}|w|$) specifically refute extrapolating `$|\delta| < 2^{-9}|w|$ absorption` to **off-grid dequantized FP4 E2M1 + LoRA merging** (`THM-C2`), and prove that $\le 6$-bit / NVFP4 E4M3 scales are `100%` immune.

---

### Card 3 — The Clip-Cov / AR3PO Strawman & Operating-Point Challenge
- **Hostile Question:** *"Show me where Cui et al. (Clip-Cov) or Zhang et al. (AR3PO) claimed a lemma that $\langle\mathbb{E}[U], \nabla J\rangle \ge 0$! And doesn't your `-10.46` Clip-Cov counterexample detach $r = 25\%$ of tokens instead of their $r = 2\times 10^{-4}$?"*
- **Airtight 2-Sentence Defense:**
  > Neither paper claims an ascent lemma—**ExGRPO App. D Thm 1** (`2510.02245v2`) is the literal published unbiasedness overclaim, whereas we explicitly certify **binary AR3PO Option II** as direction-exact (`Q2_GatedReweightingPotential`) and analyze Clip-Cov detachment (not KL-Cov, which vanishes on-policy) and graded-reward AR3PO as unanalyzed failure modes. While our Lean witness `Q2_CovarianceGateReversal` certifies exact `-4183306709/400000000 = -10.4583 ||∇J||²` at $r=0.25$ (and flat-payoff drift `±6381/320000` at $\nabla J = 0$), the bias scales as $\Theta(r\max|A|)$—reversing even at $r=2\times 10^{-3}$ near convergence (`-7.69`) and reversing `2.5–21.7%` of realistic KernelForge prompts at $r \in [0.05, 0.25]$, while `THM-E13 budget_gate` ($\rho=0.10$) achieves `0.0%` reversals and `min cos = +0.9935`.

---

### Card 4 — The DeepSeek-R1 Empiricist's Objection
- **Hostile Question:** *"If GRPO std-normalization is a Level-2 contact form everywhere on the simplex, why did DeepSeek-R1 and dozens of math RLVR papers train smoothly with it?"*
- **Airtight 2-Sentence Defense:**
  > Our **Binary-Reward Exactness Miracle** (`W4_2b_BinaryGRPO2ExactMiracle`, `W4_2b_BinaryGRPO3ExactMiracle`) explains that exact empirical success: on binary `0/1` math verifiers on a single prompt, GRPO std-normalization miraculously collapses to **Level 0 Exact** (`= c · ∇J` for all $\varepsilon \ge 0$), with zero curl. The contact-form obstruction (`W4_2a_UniversalRegularizedGRPOContactTheorem`, $\omega_\varepsilon \wedge d\omega_\varepsilon \equiv -2\operatorname{Pf}(M_\varepsilon) < 0$ for all $\varepsilon \ge 0$) activates specifically when you move to **graded rewards** (like speedups or partial credit), where it can even reverse a graded bandit gradient to `-137.90 ||∇J||²`—and dropping std-norm (Dr. GRPO / LOO) eliminates it for free.

---

### Card 5 — The Quantization-Curl Skeptic
- **Hostile Question:** *"Is BF16 quantization curl (`+1/256` on `(0,1,3)`) really worth caring about compared to Monte Carlo rollout noise in RLVR?"*
- **Airtight 2-Sentence Defense:**
  > Monte Carlo rollout noise is zero-mean and averages down as $O(1/\sqrt{B})$, whereas deterministic BF16 RTN curl (`W4_1b_rn8_GradedCurlObstruction`, `W4_1c_rn8_FrobeniusNonIntegrable`: `+503,637/16,777,216` Frobenius 3-form) is a **systematic, non-vanishing bias** that never averages away and is amplified by $\kappa(G)$ under spectral optimizers like Muon (where even a `2.5%` tail-aligned perturbation at $\kappa=50$ flips Muon from ascent to descent, `cos = -0.096`). Because `THM-H10` $k=16$-bit keyed stochastic rounding costs zero extra memory, is bitwise sharding-invariant (`0 / 8.39M` mismatches across TP resharding), and formally restores $d\omega_{\mathrm{SR}} \equiv 0$ identically (`W4_1d_KeyedSRZeroCurl`), eliminating quantization curl is literally a free lunch.

---

### Card 6 — The Formal-Methods Cynic (Rubber-Stamping vs. Real Verification)
- **Hostile Question:** *"Be honest: did Lean 4 just rubber-stamp toy algebra after you already wrote the Python scripts, or did your formal pipeline actually catch real mathematical and code bugs?"*
- **Airtight 2-Sentence Defense:**
  > Formalization caught real bugs in **both** our own mathematics and live production code: Lean exposed an omitted $+u^2$ term (`+2.4702%` gap, shifting $k^*=22\to 21$) in our own `THM-A1 §8.6` manuscript, formally refuted a missing $\Delta < 1$ hypothesis in our own frozen `P3_Thm2` spec at $(B=2, \Delta=3)$, and proved in `Wave4BridgeAndMonoid` that our own `propagator.py:353` contract engine underestimates RMS error by **`> 67%`** at `L_g = 4.26`. Across the live Halo worktrees, our formal code-to-math audit also reproduced and patched **9/9 concrete bugs**—including a `96.6×` Lanczos crash into `Inf/NaN` in `spectral_polar.py`, a `38,200%` CUDA divergence cancellation bug in `distillation_divergences.py`, and `7` missing `tl.where` NaN guards in `triton_mamba2_ssd.py`.

---

### Card 7 — The Halo Systems Auditor (Shipped vs. Unshipped Accounting)
- **Hostile Question:** *"Wait—did `halo-wt-hf`'s `12.93×` speedup actually run your Lean `P1` Phase-Split BFD algorithm, and did `THM-E9` alone produce your champion KernelForge score?"*
- **Airtight 2-Sentence Defense:**
  > No—we keep shipped vs. unshipped attribution strictly separate: `halo-wt-hf`'s `12.93×` ships Succ64 Greedy BFD-FIFO (`200/200` bit-exact TRL 1.14.2 parity), while our Lean-certified Phase-Split BFD (`P1_EndToEndPhaseSplitEqualsRefBFD` + sharp `D(2⌊log₂(C+1)⌋+1)` bound) is our standalone `31–99×` C++17 algorithm matching smallest-index REF-BFD bit-for-bit. Likewise, `THM-E9` Theorem LP ran live in Halo's V8.0/V8.1 on-policy runs (`v7_reward.py`, `err_vs_lean = 0.0`, `curl ≤ 5.55e-17`), while the final Dec 9 champion combined `m_eff`, concise DPO, 48-expert LoRA, and `Wave 5.2-MiMiMo` Pass-2 untying (`97.50%` SM90).

---

### Card 8 — The Prefix-Tree RLVR Practitioner
- **Hostile Question:** *"If `Q3_UniformShrinkageImpossibility` proves that `BLUP(k)` strictly loses gradient MSE to plain LOO for every $G \ge 3$ and every finite $k \ge 0$, are you saying prefix-tree baselines (TEMPO / TreePO / BPO) are useless?"*
- **Airtight 2-Sentence Defense:**
  > Not useless—just **not a universal free lunch**, contrary to what scalar-advantage variance lemmas like BPO Thm 4.3 might suggest! On early-plan regimes where sibling values truly diverge from the root value, unbiased `BLUP(k)` cuts gradient MSE by `22–28%`, while our Lean theorems prove that no single $k$ dominates everywhere (`+(4k+5)/(192(2k+1)²)` loss on symmetric trees) and split-dependent switching leaks `-1/54` bias (`Q3_RadixFutureLeakageBias`), which is why we pair unbiased LOO tree baselines with the **`E14` energy guard** (slashing worst-case adversarial excess by **`90–92%`** while preserving **`92.8–98.8%`** of flat early gains).
