# FormalRL-Audit: Project Blueprint for Machine-Checked Verification of Reinforcement Learning Research & Production Post-Training Stacks

**Author Role:** RL Paper Audit Project Architect  
**Date:** December 10, 2026  
**Status:** Actionable Master Blueprint (Grounded in Completed 10-Day Proof-of-Concept & Late-2026 Ecosystem)  
**Proof-of-Concept Foundation:** [MATH_LIBRARY_MASTER_DOSSIER.md](file:///home/ubuntu/.gemini/antigravity-cli/brain/428ec3bb-c203-4b40-bd5c-82b526d49757/MATH_LIBRARY_MASTER_DOSSIER.md) | [PAPER_P6_RLVR_CALCULUS.md](file:///home/ubuntu/.gemini/antigravity-cli/brain/428ec3bb-c203-4b40-bd5c-82b526d49757/scratch/math_audit/publications/PAPER_P6_RLVR_CALCULUS.md)

---

## Executive Thesis: Why FormalRL-Audit, Why Now?

Modern frontier AI training has crossed an irreversible threshold: post-training via **Reinforcement Learning with Verifiable Rewards (RLVR)**—powered by critic-free group-relative estimators (GRPO, Dr. GRPO, DAPO, GSPO, CISPO), adaptive length penalties, stale replay buffers, prefix-tree baselines, and low-precision BF16/FP4 kernels—now accounts for multi-million-dollar compute budgets (`$1M–$50M+` per frontier run) across open and closed labs (`verl`, `TRL`, `OpenRLHF`, `Tinker`, `Halo`). Yet the mathematical bedrock underneath these pipelines is riddled with unverified shortcuts, silent binary-to-graded phase transitions, floating-point rounding traps, and code-to-paper drift.

**FormalRL-Audit** is a practical, open-source engineering and research initiative to **systematically audit the Top 50+ foundational and popular Reinforcement Learning papers**—delivering four tightly coupled artifacts for every audited paper:
1. **Machine-Checked Lean 4.36 Certificates** (strictly `{propext, Classical.choice, Quot.sound}`, `0 sorry`, externally verified by C++ `leanchecker`);
2. **Minimal Exact Executable Counterexamples** (exact `Fraction` / SymPy / PyTorch witnesses reproducing sign reversals, curl, Hopf limit cycles, or rounding flips in `< 2 seconds`);
3. **Zero-Overhead Exact Fixes & Upstream PRs** (drop-in replacements for `verl`, `TRL`, `OpenRLHF`, `Tinker`, and `CleanRL`); and
4. **Automated Pre-Flight CI Verification (`rl-audit`)** that flags non-exact objectives, leakage bias, quantization curl, and Triton kernel bugs in `< 5 seconds` *before* launching a 1,000-GPU run.

### Why Late 2026 Is the Exact Inflection Point
- **The Binary-to-Graded Cliff:** Throughout 2024–2025, RLVR thrived on binary math/code verifiers ($R \in \{0,1\}$), where our Lean theorems prove an accidental **"Binary Exactness Miracle"** (binary GRPO at $G \in \{2,3\}$, binary AR3PO Option II, and binary BF16-RTN LOO all stay exact!). In 2026, frontier RLVR moved to **graded rewards** (rubrics, kernel speedups, partial credit, length-penalized scores, process verifiers)—instantly flipping those exact same estimators into **Frobenius non-integrable contact forms** ($\omega \wedge d\omega \neq 0$) and gradient-reversing updates.
- **Unprecedented Lean 4 Momentum—With a Glaring Unfilled Niche:** Google DeepMind's `formal-papers` (nearly 28,000 autonomously translated papers) and `formal-conjectures`, Epoch AI's `FrontierMath Erdős`, Harmonic's `Aristotle`, and Caltech/UIUC/WashU's `TorchLean` proved that AI-assisted Lean 4 verification has gone industrial. **Yet none of them perform adversarial Prover-vs-Refuter auditing of live ML/RL algorithms, catch false published lemmas, ship `< 5s` pre-flight CI linters, or land zero-overhead fixes in production GPU trainers.**
- **Already Proven in a 10-Day Sprint (Zero Vaporware):** We are not pitching an untested idea. Our 10-day Halo sprint already built and verified the full proof-of-concept engine:

| Proof-of-Concept Pillar | Already-Built Ground-Truth Scale | Independent Verification Status | Practical Payoff Demonstrated |
| :--- | :--- | :--- | :--- |
| **Lean 4.36 Certification Suite** ([halo_lean_unified](file:///home/ubuntu/halo-scratch/formal_spine/halo_lean_unified/README.md)) | **`286` theorems** (`31,460` LOC, `21` families, `7` papers `P1–P7`; **`83` theorems in RLVR `P6`**) | **`286/286` AUDIT PASS**; **`72/72` external `leanchecker` EXIT `0`**; `0 sorry`; `25.4s` cold build | Proved Graded GRPO Contact-Form Theorem ($\forall \varepsilon \ge 0$), BF16-RTN Quantization Curl, `THM-E9` Theorem LP & `GAP-L1`, `THM-H10` SR restoration, `-10.46` Clip-Cov & `-5.66` AR3PO reversals, `-1/54` tree leakage. |
| **Adversarial Math Vault** ([claude-math-vault](file:///home/ubuntu/halo-scratch/claude-math-vault)) | `111` problems, `57` manuscripts, `67` `impl/` modules, **`125` `KILL-*.md` refutations** (`48/125 = 38.4%` external literature/folklore) | `55/62` verify suites (`2,157` tests); `100%` pass on Tracks A, D, E, H, I | Refuted ExGRPO App. D Thm 1, RTMC §3, BPO Thm 4.1, EBPO Thm 3.2; caught our own `THM-A1 §8.6` `+2.47%` erratum & `P3_Thm2` missing $\Delta < 1$. |
| **Air-Gapped Fable 5.2 Pipeline** (`math-swarm-box`) | **`66` net-new pure-math theorems** in Wave 5B alone + blinded Waves 2–3 | **`0` AI/ML domain leaks** (fail-closed sanitizer); `100%` `leanchecker` PASS | Eliminates arXiv memorization & framing bias; proved Prover-vs-Refuter catches real spec bugs automatically. |
| **Pre-Flight Verification Spine** ([formal_spine](file:///home/ubuntu/halo-scratch/formal_spine)) | `halo_contracts` (`14` laws, `29+1` primitives), Z3 `tile_ssa_z3.py`, stdlib `lane_a_proto` | **`82/82` pytest PASS** (`23.2s`); **`0.00%` FPR** across `1,005` kernels; Z3 `p50=8.1ms`, Lane A `p50=1.89ms` | Catches `14/14` historical recipe blowups in `0.22ms`; verified `26/29` SRAM models (`24` byte-exact). |
| **Live Production Stack Impact** ([halo_bridge/REPORT.md](file:///home/ubuntu/.gemini/antigravity-cli/brain/428ec3bb-c203-4b40-bd5c-82b526d49757/scratch/math_audit/halo_bridge/REPORT.md)) | Audited 7 live Halo GPU worktrees + 11 live `THM-*` integrations | **`9/9` live/spine bugs reproduced & patched (`0` fuzz)**; `v7_reward.py` `err_vs_lean == 0.0`, curl `≤ 5.55e-17` | Caught `96.6×` Lanczos undershoot (`Inf/NaN`), `921×` Gram loss, `78%–38,200%` CUDA JSD/RKL error, `0.0575` LOO std-norm curl, `7` Mamba-2 NaN guards; shipped `THM-E9` live in Halo V8.0/V8.1. |

---

## 1. Why This Matters Practically (Not Academic Pedantry): 5 Killer Applications

Skeptical lab leads and funders rightly ask: *"Why formalize RL papers in Lean 4 if heuristics work empirically?"* FormalRL-Audit is engineered around **five concrete, high-ROI practical applications** where formal verification directly saves compute, prevents silent safety failures, and builds durable ecosystem infrastructure.

### Application 1 — Stopping Silent Compute Waste & Training Collapse in Frontier Post-Training (`verl`, `TRL`, `OpenRLHF`, `Halo`, `Tinker`)

Every frontier lab and post-training team burns **`$1M–$50M+` per RLVR cycle** debugging mysterious late-stage stalls, reward-length oscillations, entropy collapses, and BF16-vs-FP32 convergence gaps. Our 10-day proof-of-concept proved that many of these "hyperparameter mysteries" are **exact mathematical obstructions baked into standard RLVR recipes**:

- **Graded GRPO Is Never a Gradient for Any $\varepsilon \ge 0$ (`W4_2a_UniversalRegularizedGRPOContactTheorem`):** Dividing by group std works on binary rewards (`W4_2b` Binary Exactness Miracle), but on *every* strictly ordered 4-level graded reward $R_0 < R_1 < R_2 < R_3$ and *every* stabilizer $\varepsilon \ge 0$, GRPO is a **standard contact 1-form** with $\omega_\varepsilon \wedge d\omega_\varepsilon = -2\operatorname{Pf}(M_\varepsilon) < 0$ everywhere on $\Delta_3^\circ$. On a graded jackpot bandit ($0.49$ safe vs. $10$ w.p. $0.05$, $G=4$), GRPO std-norm reverses ascent to **`-137.90 ||∇J||²`**.
- **Multi-Prompt Adaptive Length Penalties Execute Live Hopf Limit Cycles (`THM-E9`):** Solve-rate-scaled length penalties (ALP, DDCA) drop a single LOO chain-rule factor, producing nonzero curl ($d\omega = -\beta\ell_1\,dJ \wedge d\mathbb{E}[L] \neq 0$). Across $B \ge 2$ prompts sharing weights, Frobenius integrability breaks ($\omega \wedge d\omega \neq 0$), generating unstable spiral eigenvalues (`+0.0251 ± 0.0860i`) and driving discrete $G=4$ LOO SGD into **`5.99` full orbital limit-cycle revolutions**—wasting massive rollout budgets chasing a moving tail.
- **Plain BF16 Rounding Injects Level-2 Frobenius Non-Integrability (`W4_1c_rn8_FrobeniusNonIntegrable`):** Even *pure, exact LOO REINFORCE* (no clipping, no length penalty, no std-norm!) rounded with deterministic BF16 RTN jumps straight to $\omega_{\mathrm{BF16}} \wedge d\omega_{\mathrm{BF16}} = +\frac{503{,}637}{16{,}777{,}216} \neq 0$ on graded rewards $R=(0,1,3,7)$. Combined with Clip-Cov detachment, BF16 tie-flips create a **$1/r$ vortex-sheet curl singularity** reaching `-7,977` at $r=10^{-6}$.
- **Stale Replay & Covariance Detachment Reverse Ascent on Real Workloads (`THM-E3` / `Q2`):** On realistic KernelForge Triton-kernel graded-reward dilemmas ($R \in \{0\} \cup [0.5, 2.5]$), AR3PO Option II reverses gradient ascent at $G=4$ (`-1.00` to `-16.38`) and $G=8$ (`-2.80`), ExGRPO naive-IS blows up median MSE/LOO **`4.80×`** even at zero staleness ($k=0$), and Clip-Cov detachment hits **`-10.46 ||∇J||²`** analytically and reverses `8.3–21.7%` of KernelForge prompts at $r=0.25$.
- **Zero-Overhead Exact Fixes That Protect Million-Dollar Runs:** Every obstruction pairs with a drop-in, zero-extra-rollout replacement:
  - Replace naive ALP/DDCA → **`THM-E9` Theorem LP / Poly `GAP-L1`** (`0.0` curl, live in Halo V8.0/V8.1).
  - Replace graded GRPO std-norm → **Dr. GRPO / unbiased LOO** (`normalize_std=False` + prefix/suffix sums, cutting `r3_sspo_switcher.py` curl from `0.0575–0.105` to `≤ 1.11e-16`).
  - Replace BF16-RTN advantages/merges → **`THM-H10` counter-keyed SR** (`k=16` cuts quantization curl **`98,000×`** to FP32 floor; `0/8.39M` bit mismatches across TP resharding).
  - Guard covariance/replay heuristics → **`THM-E13 budget_gate`** (`0.0%` reversals, `min cos = +0.9935`, `1.000` median MSE/LOO) and **`THM-E14` energy guard** (cuts adversarial tree excess `90–92%`).

### Application 2 — Automated "RL Algorithm Linter & Pre-Flight CI Gate" (`rl-audit` CLI + `halo_contracts` for RL Stacks)

Instead of requiring RL engineers to read Lean 4 proofs, FormalRL-Audit distills our formal theorems into **`rl-audit` (`pip install rl-audit`)**—an open-source, `< 5 second` static + symbolic + numeric pre-flight CI gate that plugs directly into `verl`, `TRL`, `OpenRLHF`, `Tinker`, and `CleanRL` PR pipelines *before* a single GPU node is allocated.

#### The 5-Engine Pre-Flight Architecture (`< 5 s` Total Wall Time)

| Engine | Mathematical Foundation (from Proof-of-Concept) | What It Catches Automatically | Target Latency | False-Positive Lock |
| :--- | :--- | :--- | :---: | :--- |
| **1. `curl-probe`** | `THM-E9`, `W4.2` Pfaffian Contact Theorem, `W4.1` Quant Curl | Computes exact discrete $d\omega$, Frobenius 3-form $\omega \wedge d\omega$, closed-loop work $\oint \omega \cdot d\theta$, and $\langle \mathbb{E}[U], \nabla J \rangle$ on canonical binary & graded simplices (`softmax3`, $\Delta_3^\circ$, multi-prompt $B=2$) using exact `Fraction` + 4th-order FD + BF16 emulation. | `0.8–2.5 s` | Exact rational/symbolic witness + explicit failure trajectory |
| **2. `ast-loo-gate`** | `lane_a_proto` (`p50=1.89ms`), `THM-E2`/`E9`/`E11` (`-1/54` leakage) | Pure-stdlib Python AST + dataflow taint check: flags self-inclusive group mean/std, `(total - self)` catastrophic cancellation, `round(..., k)` curl injection, future-branch conditioning in tree advantages, and unmasked padding tokens. | `< 15 ms` | AST line/col pointer + minimal synthetic input trigger |
| **3. `quant-voronoi`** | `Q1_VoronoiMidpointTieFlip`, `THM-B9`, `THM-H10`, `W4.1` | Audits BF16/FP4/FP8 advantage & weight-update paths: flags off-grid FP4+LoRA `42/128` BF16 scale tie-flips, BF16-RTN graded LOO curl, stateful/positional SR (`KILL-H9-3`), and truncating block-FMA drift vs 128-tile promotion. | `50–200 ms` | Exact IEEE-754 bit-level reproducer |
| **4. `recipe-contracts`** | `halo_contracts` (`0.22ms`, `14/14` blowups, `0/6` FP) | Strict Pydantic (`extra="forbid"`) YAML/Hydra config validator for `verl`/`TRL` recipes: rejects incompatible combos (`normalize_std=True` + graded reward, `bf16_rtn` + small LR `< 0.5 ULP`, off-policy replay without IS/budget gate, SM90→SM120 SRAM overflow). | `< 2 ms` | Typed violation code + Lean/Vault theorem provenance |
| **5. `triton-z3`** | `smt_audit/tile_ssa_z3.py` (`p50=8.1ms`, `0.00%` FPR) | Optional Z3 Tile-SSA static check on custom Triton reward/loss/KL kernels: catches OOB memory access, missing `tl.where` NaN isolation guards (like our `triton_mamba2_ssd.py` catch), power-of-2 shape violations, and uncompensated JSD/RKL cancellation. | `10–50 ms/kernel` | Concrete witness self-verification (`0.00%` FPR lock) |

#### Developer UX: Drop-In GitHub Action & CLI Example
```bash
$ rl-audit check verl/trainer/ppo/core_algos.py::compute_grpo_outcome_advantage \
    --reward-regime graded --dtype bf16 --config recipes/grpo_72b_math.yaml

[rl-audit v0.1] Running 5 pre-flight verification gates...
  [FAIL] curl-probe (1.14s)      LEVEL 2 FROBENIUS NON-INTEGRABLE (Contact Form!)
         -> Graded 4-level witness R=(0,1,3,7), G=2, eps=1e-6:
            w ^ dw = -1.99998 dp0^dp1^dp2 != 0  [Ref: Lean W4_2a_UniversalRegularizedGRPOContactTheorem]
         -> Graded jackpot bandit (0.49 vs 10 @ 5%, G=4): <E[U], grad J> = -137.90 ||grad J||^2
         -> ZERO-OVERHEAD FIX: pass norm_adv_by_std_in_grpo=False (Dr. GRPO / exact LOO)
  [FAIL] quant-voronoi (0.09s)   BF16-RTN GRADED ADVANTAGE CURL DETECTED
         -> Plain LOO + BF16 RTN induces w ^ dw = +503637/16777216 [Ref: Lean W4_1c_rn8_FrobeniusNonIntegrable]
         -> ZERO-OVERHEAD FIX: keep advantages in FP32 or enable THM-H10 keyed SR (cuts curl 98,000x)
  [WARN] ast-loo-gate (4.2ms)    Line 142: (r_sum - r_g) total-minus-self subtraction leaks r_g at 1e16
         -> FIX: use exclusive prefix/suffix sums (THM-E9 Cor 6)
  [PASS] recipe-contracts (0.3ms) 14/14 recipe stability laws satisfied
  [SKIP] triton-z3               No @triton.jit kernels in target

EXIT 1 (2 blocking mathematical obstructions caught in 1.24s before GPU allocation).
```

### Application 3 — AI Alignment & Reward-Hacking Structural Defense

A foundational pillar of AI alignment (from Von Neumann–Morgenstern expected utility theory to reward modeling and constitutional AI) assumes that an RL post-training run is **actually maximizing a coherent scalar preference/utility function** $U(\theta)$ (or at minimum ascending a monotonic Lyapunov transform $\Phi(\theta)$).

Our cohomological classification reveals a **structural alignment vulnerability that empirical reward-hacking benchmarks completely miss**:

```mermaid
flowchart LR
    U["Expected Update 1-Form w(theta)"] --> T1{"d(w) = 0?"}
    T1 -- "Yes" --> L0["Level 0: Exact (w = dU)\nCoherent Scalar Utility\nNo Cycling, Exact Optima"]
    T1 -- "No" --> T2{"w ^ dw = 0?"}
    T2 -- "Yes" --> L1["Level 1: Conformally Exact\nLyapunov Potential Exists\nStill Inverts Target Optima"]
    T2 -- "No" --> L2["Level 2: Frobenius Non-Integrable\nNO Utility Function Exists\nLimit Cycles & Sign Reversals"]
    L2 --> M["Amplified by Spectral Optimizers\nMuon flips +0.970 SGD to -0.096"]
```

- **No Utility Function Exists at Level 2:** When an RL update is Frobenius non-integrable ($\omega \wedge d\omega \neq 0$)—as we machine-checked for **graded GRPO ($\forall \varepsilon \ge 0$)**, **multi-prompt ALP/DDCA**, and **BF16-RTN plain LOO**—Frobenius's theorem proves that **no scalar utility function $U(\theta)$ AND no differentiable positive integrating factor $\mu(\theta)$ exists locally anywhere in policy space**. The training dynamics violate preference transitivity (non-zero closed-loop work $\oint \omega \cdot d\theta \neq 0$), admit stable limit cycles, and exhibit **flat-payoff drift** (nonzero parameter motion even when the true reward gradient $\nabla J = 0$, as proven in `Q2_CovarianceGateReversal`: `±6381/320000`).
- **Spectral Optimizer Amplification Makes It Worse:** As frontier post-training shifts from AdamW to spectral orthogonalization optimizers like **Muon / Polar Express / Dion3**, our `P4` stress test proves that $\|D\mathrm{Polar}(G)\|_{F \to F} = 1/\sigma_{\min}$ violently amplifies small non-exact curl/bias perturbations: under a `2.5%` tail-aligned perturbation at $\kappa = 50$, Euclidean SGD maintains ascent (`cos = +0.970`) while **Muon flips to active descent (`cos = -0.096`)**.
- **Foundational Value for Alignment Funders:** FormalRL-Audit provides the **missing mathematical soundness layer for safe post-training**—ensuring that when a safety team specifies a verifiable reward or constitutional rubric, the RL algorithm *provably optimizes that specification* rather than executing hidden rotational dynamics or reversing ascent on edge-case rubrics. This directly unlocks funding from **Coefficient Giving (TAIS)**, **Schmidt Sciences (Science of Trustworthy AI)**, **ARIA Safeguarded AI**, and **Anthropic Alignment Research**.

### Application 4 — The Public "RL Paper Verification Registry" (Living Leaderboard & Audit Cards)

Modeled as **"Papers With Code × Mathlib × FormalConjectures for Reinforcement Learning"**, the **RL Paper Verification Registry** (`formalrl-audit.org` + GitHub monorepo) provides an open, reproducible, machine-verifiable public record grading the Top 50+ foundational and popular RL papers.

#### Transparent 2-Axis Epistemic Grading System
Every paper receives **one primary Verification Badge** plus **explicit Finding-Scope Tags** (preventing any conflation between a false published proof and an empirical heuristic whose scope boundary we mapped):

| Primary Registry Badge | Exact Operational Meaning | Examples Already Audited (PoC) |
| :--- | :--- | :--- |
| **`CERTIFIED_LEAN`** | Core mathematical claims formalized and proven in Lean 4.36 (`0 sorry`, standard axioms, `leanchecker` PASS) across their stated scope. | **LOO REINFORCE** (Kool 2019), **Dr. GRPO** (Liu 2025), **ARG Prop. D.2** (Wang 2026), **Binary GRPO ($G=2,3$)**, **Binary AR3PO Opt. II**, **Fair Cast on-grid** (`2610.41073` w/ $k=128$ note) |
| **`CONDITIONALLY_VALID`** | Valid under restricted stated or implicit hypotheses (e.g., binary rewards, $B=1$ context, exact arithmetic), but provably breaks across a sharp formalized boundary. | **GRPO** (Exact binary → Level-2 Contact Form on graded $\forall \varepsilon \ge 0$), **AR3PO Opt. II** (Exact binary → `-5.66 ||∇J||²` on graded), **DAPO+Dr. GRPO** (Level-0 binary → Level-1 graded), **Polar Express** (exact arith vs BF16 stall) |
| **`COUNTEREXAMPLE_REFUTED`** | A literally stated published theorem, lemma, or formal remark is machine-checked false as stated, with minimal exact witness + zero-overhead fix. | **ExGRPO App. D Thm 1** (`2510.02245`, mixed-group unbiasedness), **BPO Thm 4.1** (`2607.14171`, future-entropy leakage), **RTMC §3** (`2604.11037`, self-inclusive bias), **EBPO Thm 3.2** (`2602.05165`) |
| **`ERRATUM_ISSUED`** | Authors notified via 14-day CVD protocol, acknowledged the scope/lemma gap, and issued an arXiv erratum or merged the verified fix (`AUTHOR_VERIFIED_FIX` gold seal). | Target gold-standard outcome for living 2025–2026 preprints (plus our own **`THM-A1 §8.6`** `+2.47%` self-erratum!) |
| **`HEURISTIC_NO_PROOF`** | Paper proposes an empirical heuristic without claiming unbiasedness/scalar exactness; FormalRL-Audit maps its exact cohomological level, reversal worst-case, and drop-in safe guard. | **ALP** (`2506.05256`), **DDCA** (`2602.02099`), **Clip-Cov** (`2505.22617`, `-10.46 ||∇J||²`), **Kimi k1.5 §2.3.3**, **LASER-D**, **TEMPO** (`2509.18314`) |

Every **Registry Audit Card** (`registry/<paper_slug>/card.json`) contains:
1. Verbatim locked primary-source equations, theorem numbers, and arXiv version hash;
2. Exact Cohomological Level (`L0 / L1 / L2`) for both binary & graded, single- & multi-prompt, exact & BF16 regimes;
3. Lean 4.36 module links, SHA-256 `certificates.json` digests, axiom list, and `leanchecker` exit-0 receipt;
4. One-command `< 2s` Python (`Fraction`/SymPy/PyTorch) runnable reproducer;
5. Live open-source stack bridge audit (`verl`, `TRL`, `OpenRLHF`, `Tinker`, `CleanRL`) with exact file:line citations;
6. Drop-in zero-overhead fix snippet + PR link + Author Response / Erratum pane.

### Application 5 — Frontier Non-Olympiad AI-for-Formal-Math Benchmark & RLVR Training Signal (`FormalRL-Bench`)

Current AI-for-Math benchmarks cluster into two poles: high-school/undergraduate Olympiad problems (`MiniF2F`, `PutnamBench`, IMO) and ultra-hard unsolved pure-math conjectures (`FormalConjectures`, `FrontierMath Erdős`). Neither measures what frontier AI scientists actually need: **can an AI model formalize an applied research claim from scratch, detect missing hypotheses or subtle counterexamples, and construct a kernel-checked proof OR disproof?**

**`FormalRL-Bench`** operationalizes our **Blinded Prover-vs-Refuter** paradigm into the first large-scale, non-Olympiad applied-ML formal verification benchmark:
- **True vs. False Decision Task (Not Just Proof Search):** Every benchmark instance supplies a pure-math sanitized Lean 4.36 specification `Spec` extracted from a real RL/ML paper (or a realistic perturbation/missing-hypothesis variant). The solver does *not* know a priori whether `Spec` is true or false—it must output either a kernel-checked proof of `Spec` **or** a kernel-checked refutation `¬ Spec`!
- **Zero Contamination / Zero Prestige Bias:** Because our automated sanitizer (`build_fable_pure_math_ws.py`) strips 100% of ML jargon, author names, and arXiv identifiers into neutral analysis/combinatorics/probability statements, LLMs cannot cheat via memorization or defer sycophantically to famous paper titles.
- **Proven Scientific Signal:** In our proof-of-concept, running this exact blinded Prover-vs-Refuter loop on Fable 5.2 caught **two genuine subtle spec defects that humans missed**: (1) `P3_Thm2_ChainBound_Spec` omitted `Δ < 1`, which Fable formally refuted in Lean at $(B=2,\Delta=3)$; and (2) `THM-A1 §8.6 Prop B` omitted `+u² = 2⁻¹⁶` (`+2.47%` gap, shifting $k^*=22 \to 21$).
- **Dual Value as a High-Signal RLVR Environment:** Every verified problem + sanitizer + `leanchecker` harness forms a deterministic, unhackable RLVR training environment for formal-reasoning startups and frontier labs (Harmonic/Aristotle, DeepMind, OpenAI, Anthropic, Epoch AI)—creating a natural co-funding and API-credit partnership channel!

---

## 2. The Proven 5-Stage Hybrid Audit Factory Architecture

To scale from `286` Lean theorems (10-day sprint) to `500+` theorems and `50+` audited RL papers without sacrificing mathematical integrity or blowing budgets, we standardize the exact **Hybrid Neon + Air-Gapped Fable 5.2 Factory** already validated in Waves 1–5.

### End-to-End 5-Stage Pipeline

```mermaid
flowchart TD
    IN["Target RL Paper (arXiv + Official Repo)"] --> S1["Stage 1: Neon Forensic Decomposition\nPrimary-source quote lock + equation & assumption extraction"]
    S1 --> S2["Stage 2: Neon Adversarial Fuzzing & Hunting\nSymPy d(w)/Frobenius + Hypothesis/Fraction + BF16 bit traps"]
    S2 --> G1{"Pre-Freeze Sanity Gate\nSanitizer strips 100% ML tokens"}
    G1 --> S3["Stage 3: Air-Gapped Fable 5.2 in math-swarm-box\nBlinded Prover-vs-Refuter Lean 4.36 + external leanchecker"]
    S3 --> G2{"Kernel & Hygiene Gate\n0 sorry, std axioms, SHA-256 freeze"}
    G2 -- "Refuted Spec Bug" --> S2
    G2 -- "EXIT 0 PASS" --> S4["Stage 4: Neon Code-Bridge & Empirical Ablation\nAudit verl/TRL/OpenRLHF/CleanRL + 0-overhead fix A/B test"]
    S4 --> S5["Stage 5: Neon Disclosure, Registry & PRs\n14-day author CVD -> Audit Card -> Upstream PR + rl-audit rule"]
```

### Detailed Stage Specifications & Fail-Closed Gates

1. **Stage 1 — Forensic Paper Decomposition & Quote Locking (Neon Subagent):**
   - Downloads verbatim primary-source arXiv LaTeX/HTML (never relying on blog summaries or secondary citations).
   - Extracts every formal Theorem/Lemma/Proposition, every informal prose guarantee (*"optimizes objective..."*, *"preserves ascent..."*), and every boundary condition (binary vs. graded, on-grid vs. off-grid, single vs. multi-prompt, on-policy vs. stale $k > 0$, exact vs. BF16/FP8).
   - Locks line-numbered quotes into `paper_manifest.json` and runs an automated **Attribution Red-Team Check** (directly preventing the 5 landmines documented in [lit_redteam/REPORT.md](file:///home/ubuntu/.gemini/antigravity-cli/brain/428ec3bb-c203-4b40-bd5c-82b526d49757/scratch/math_audit/lit_redteam/REPORT.md)).
2. **Stage 2 — Pre-Freeze Adversarial Fuzzing & Algebraic Hunting (Neon Subagent):**
   - Translates the exact estimator/update into exact rational Python (`fractions.Fraction`), SymPy exterior-calculus scripts (`dω`, `ω ∧ dω`, Pfaffians, Hessians), and `Hypothesis` property fuzzers.
   - Probes canonical stress regimes: binary vs. 3-/4-level graded, jackpot skew, $B \ge 2$ shared-parameter multi-context Hopf cycles, IEEE-754 double-rounding traps (e.g., `387/256 - 2⁻²⁴` double-rounding in FP32 vs `-(2⁻²⁴ + 2⁻⁴⁰)`), and Muon spectral amplification.
   - Drafts Lean `Statements/*.lean` specs for *both* candidate obstructions/counterexamples and candidate zero-overhead exact fixes—never freezing a spec until numeric/exact-rational validation confirms non-vacuity and exact attainment.
3. **Stage 3 — Air-Gapped Pure-Math Prover-vs-Refuter Certification (Fable 5.2 in `math-swarm-box`):**
   - Runs our deterministic sanitizer (modeled directly on [build_fable_pure_math_ws.py](file:///home/ubuntu/.gemini/antigravity-cli/brain/428ec3bb-c203-4b40-bd5c-82b526d49757/scratch/math_audit/build_fable_pure_math_ws.py)) that rewrites all domain terms (`policy → probability law`, `reward → payoff`, `rollout → i.i.d. draw`, `advantage → centered weight`, `GRPO/PPO/ALP → Estimator-A`) and fails closed if any ML/arXiv/author token survives regex inspection (`0` domain leaks verified).
   - Mounts the sanitized workspace into the air-gapped Docker container (`math-swarm-box:latest`, zero internet, symlinked prebuilt Mathlib `v4.36.0` cache → `~25s` incremental `lake build`).
   - Invokes **Fable 5.2** under the **Prover-vs-Refuter contract**: prove `Spec` OR prove `¬ Spec` with `autoImplicit = false`, `relaxedAutoImplicit = false`, `0 sorry`, `0 native_decide`.
   - Host-side promotion gate verifies: (i) SHA-256 spec immutability (`frozen_sha256.txt`), (ii) TCB-free `#print axioms` strictly in `{propext, Classical.choice, Quot.sound}`, (iii) static forbidden-token scan (`sorry`, `admit`, `axiom`, `unsafe`, `partial`, `implemented_by`, `native_decide`, `ofReduceBool`, `trustCompiler`, `opaque`), and (iv) standalone C++ **`lake env leanchecker`** exit `0` on every substantive `.olean` module.
4. **Stage 4 — Reference-Code Bridge Audit & Controlled Empirical A/B (Neon Subagent):**
   - Locates and audits the paper's official codebase PLUS production implementations across `verl`, `TRL`, `OpenRLHF`, `Tinker`/`tinker-cookbook`, `CleanRL`, and `Halo` (mapping exact `file:line` fidelity verdicts: `EXACT`, `MINOR_DRIFT`, `BUG`, `UNSHIPPED`—just as our bridge audit caught `BUG-1..BUG-5` in live Halo!).
   - Benchmarks the proposed zero-overhead exact fix against the baseline on: (i) exact finite-simplex / multi-context ODE & SGD tests, (ii) realistic graded-reward tasks (e.g., KernelForge / rubric math / MuJoCo), and (iii) wall-clock & VRAM overhead checks (`≤ 0.5%` overhead target).
5. **Stage 5 — Responsible Disclosure, Public Registry & Upstream PRs (Neon + Human Maintainer):**
   - Triggers the 14-day private author notice (for living 2025–2026 works), publishes the Audit Card + reproducible repository entry, adds the new rule to `rl-audit`, and opens a clean, unit-tested PR in `verl`/`TRL`/`OpenRLHF`/`CleanRL`.

### Throughput & Unit-Economics Model (Extrapolated from Real 10-Day Sprint Telemetry)

Our Halo proof-of-concept provides hard empirical baselines rather than guesswork:
- **Observed 10-Day Sprint Output:** `286` Lean 4.36 theorems (`31,460` LOC, `~110` LOC/theorem avg), `21` theorem families (`~13.6` theorems/family), `125` kills (`39` hunter scripts), `67` reference `impl/` modules, `82` formal-spine tests, and `9` live production bug patches. Wave 5B alone delivered **`66` air-gapped Fable 5.2 theorems in a single sprint** (`~25s` cold build; `3–4s/module` `leanchecker`, up to `32s` for 256-tuple kernel enumeration).
- **Per-Paper Audit Tiers & Resource Costs (Late-2026 Frontier API + Cloud CPU/GPU Rates):**

| Audit Tier | Scope per Paper | Lean Theorems / LOC | Agent Wall-Clock (Parallel) | Human Expert Review | Est. Compute + LLM API Cost |
| :--- | :--- | :---: | :---: | :---: | :---: |
| **Tier-1 Deep Audit** *(flagship / complex RLVR or deep RL paper + live stack A/B)* | Full multi-lemma formalization (obstruction + zero-overhead fix + quantization/multi-context bridge) + `verl`/`TRL` PR + GPU A/B run | `10–25` theorems (`1,200–3,000` LOC) | `1.5–3` days | `4–8` hrs | `$450–$1,200` (API + `10–30` H100/B200 GPU-hrs for A/B) |
| **Tier-2 Standard Audit** *(classic RL / preference / focused lemma audit)* | Core theorem/estimator formalization + exact rational counterexample/cert + `rl-audit` check + code bridge inspection | `4–10` theorems (`500–1,200` LOC) | `0.5–1.5` days | `2–4` hrs | `$150–$400` (API + CPU Lean build & exact sim) |
| **Tier-3 Automated arXiv Triage** *(daily Stage 1–2 bot)* | Quote lock + SymPy curl/Frobenius + AST LOO check (flags Tier-1/2 candidates) | `0` (pre-Lean) | `10–20` min | `10` min triage | `$5–$15` / paper |

- **Projected Sustained Factory Throughput (Lean 2-Person Core + Hybrid Agent Swarm):**
  - **Monthly Velocity:** `8–12` audited papers/month (`100–150` new `leanchecker`-certified theorems/month, `2–4` upstream PRs/month).
  - **6-Month Target (`Months 1–6`):** **`50+` audited RL papers**, **`600+` certified Lean 4.36 theorems**, **`15+` merged/submitted upstream fixes**, **`FormalRL-Bench` v1.0** (`150+` blinded Prover-vs-Refuter problems).
  - **Annual Operating Budget Envelopes (Grant-Matched):**
    - *Lean Seed Tier (`$300k/yr`):* 1 PI/lead + 1 formal-ML engineer + `$60k` LLM API/cloud CPU + `$40k` GPU A/B + `$20k` community bounties. Fits **AI for Math Fund** (`$100k–$1M`) or **Coefficient Giving TAIS** seed grant.
    - *Full Institute Tier (`$1.0M–$1.5M/yr`):* 3 full-time researchers (RL theory, Lean 4 formal methods, RL systems/verl-TRL) + continuous arXiv bot + `$150k` API/GPU cluster + `$100k` open bounty pool. Fits **Schmidt Sciences Tier 1–2**, **ARIA Safeguarded AI**, or **NSF AIMing + Lab Co-Sponsorship**.

---

## 3. Concrete Phased Execution Roadmap (Anchored to Real Dec 2026 – Sep 2027 Deadlines)

Every milestone below is anchored to **today (December 10, 2026)** and verified 2027 conference/grant windows.

### Phase 1 (Days 1–30: Dec 11, 2026 – Jan 10, 2027) — Flagship Launch & Immediate Credibility

*Goal: Ship concrete, undeniable public artifacts from our already-verified `286`-theorem foundation before ICML 2027 closes.*

1. **Flagship Paper `P6` arXiv Drop & ICML 2027 Submission Prep** *(ICML 2027 site opens **Jan 8**, Abstract **Jan 14**, Full Paper **Jan 22, 2027**!)*
   - Polish and release [PAPER_P6_RLVR_CALCULUS.tex](file:///home/ubuntu/.gemini/antigravity-cli/brain/428ec3bb-c203-4b40-bd5c-82b526d49757/scratch/math_audit/publications/PAPER_P6_RLVR_CALCULUS.tex) (`83` RLVR Lean theorems in `halo_lean_unified`, `51` directly in the `P6` core spine) to arXiv in late Dec 2026, targeting **ICML 2027** Oral/Spotlight.
   - Apply all 5 red-team calibrations from [lit_redteam/REPORT.md](file:///home/ubuntu/.gemini/antigravity-cli/brain/428ec3bb-c203-4b40-bd5c-82b526d49757/scratch/math_audit/lit_redteam/REPORT.md) so the debut paper is 100% immune to hostile reviewer nitpicks.
2. **Open-Source `FormalRL-Audit` v0.1 & Public Registry Launch (First 15+ Already-Audited Papers!)**
   - Extract and open-source the clean Lean 4.36 suite (`286` theorems, `verify_all.sh`, `certificates.json`, `72/72` `leanchecker` CI GitHub Action).
   - Launch `formalrl-audit.org` (static Next.js/Astro site backed by GitHub JSON registry) pre-populated with **15+ complete Audit Cards already proven in our PoC**:
     - *RLVR & Length Shaping:* GRPO, Dr. GRPO, DAPO, ALP (`2506.05256`), DDCA (`2602.02099`), Kimi k1.5 (`2501.12599`), LASER-D (`2505.15612`).
     - *Entropy & Stale Replay:* Clip-Cov / KL-Cov (`2505.22617`), ExGRPO (`2510.02245`), AR3PO (`2509.25808`), ARG (`2610.11128`).
     - *Prefix-Tree & Low-Precision:* TEMPO (`2509.18314`), TreePO (`2508.17445`), RTMC (`2604.11037`), BPO (`2607.14171`), Fair Cast (`2610.41073`), NVIDIA SR (`2611.13545`).
3. **Ship `rl-audit` v0.1 CLI (`pip install rl-audit`) & First Upstream PRs**
   - Package `curl-probe`, `ast-loo-gate`, and `quant-voronoi` as a clean Python CLI with GitHub Action workflow templates for `verl` and `TRL`.
   - Open constructive upstream PRs / RFCs in `verl` and Hugging Face `TRL`: (a) graded-reward `std`-norm warning & Dr. GRPO toggle check, (b) `THM-E9 Theorem LP` zero-curl adaptive length advantage option, and (c) exclusive prefix/suffix LOO helper.
4. **Coordinated 14-Day Author Notices (Dec 11–25, 2026)**
   - Send concise, collaborative pre-release notes to authors of ExGRPO, AR3PO, ALP, DDCA, Clip-Cov, BPO, RTMC, and Fair Cast ahead of the v0.1 public Registry launch (explicitly offering co-authored errata and `AUTHOR_VERIFIED_FIX` credit).

### Phase 2 (Days 31–90: Jan 11 – Mar 10, 2027) — Top 20 Foundational Classic, RLHF & Frontier RLVR Wave

*Goal: Scale to **35+ audited papers** and **`500+` certified Lean 4.36 theorems**, submit the ITP 2027 formal-methods paper, and assemble the NeurIPS 2027 ED benchmark.*

#### The Top 20 Target Audit Wave (4 Structured Sub-Waves)

| Wave | Target Papers (20 Total) | Primary Mathematical Claims / Obstructions to Formalize in Lean 4.36 | Concrete Code Stack Bridge |
| :--- | :--- | :--- | :--- |
| **2A. Classic Policy Gradients & Actor-Critic (6)** | **REINFORCE** (Williams 1992), **PG Theorem** (Sutton et al. 1999) + **Nota & Thomas (2020)**, **TRPO** (Schulman et al. 2015), **PPO** (Schulman et al. 2017), **GAE** (Schulman et al. 2016), **V-trace / IMPALA** (Espeholt et al. 2018) | Unify Nota & Thomas's undiscounted-visitation non-gradient directly into our **3-level cohomological hierarchy** ($d\omega, \omega \wedge d\omega$); formalize TRPO monotonic-improvement bound vs. practical unclipped/sample KL; formalize PPO clipped-surrogate non-monotonicity & Engstrom code-level dependencies; verify GAE bias-variance & V-trace off-policy fixed-point contraction ($\rho, c$ truncation limits). | `CleanRL`, `Stable-Baselines3`, `TorchLean` MDP layer |
| **2B. Continuous Control Off-Policy RL (2)** | **SAC** (Haarnoja et al. 2018), **TD3** (Fujimoto et al. 2018) | Formalize soft Bellman contraction, automated entropy-temperature dual saddle dynamics (non-exact oscillation conditions), clipped double-Q underestimation bias bounds, and target-policy smoothing variance/bias tradeoffs. | `CleanRL`, `SAC/TD3` canonical implementations |
| **2C. Preference Optimization & RLHF (5)** | **DPO** (Rafailov et al. 2023), **IPO** (Azar et al. 2024), **KTO** (Ethayarajh et al. 2024), **SimPO** (Meng et al. 2024), **ORPO** (Hong et al. 2024) | Formalize Bradley–Terry exact reparameterization & deterministic-preference collapse ($D_{\mathrm{KL}} \to \infty$); verify IPO regularization fixed points; audit KTO prospect-theoretic baseline unbiasedness & shift sensitivity; check SimPO length-normalization gradient curl & reference-free invariance; audit ORPO odds-ratio gradient scaling & sign preservation. | `TRL` (`DPOTrainer`, `CPOTrainer`, `ORPOTrainer`), `OpenRLHF` |
| **2D. 2025–2026 Frontier Post-Training & Mismatch (7)** | **GRPO** (general $G \ge 2$ extension), **Dr. GRPO**, **DAPO**, **GSPO**, **CISPO**, **TIS / MIS** (Yao et al. 2025 rollout-training mismatch + Thinking Machines batch-invariance bridge), **RLOO** (Ahmadian et al. 2024) | Extend Graded GRPO Contact Theorem to general $G \ge 3$; formalize GSPO sequence-level importance ratios vs. token-level clipping; certify CISPO detached-ratio gradient bias/variance bounds; unify TIS/MIS truncation bias with our **Scarf 1958 / Lo 1987 frontier (`Q2.3`)** and Thinking Machines batch-invariant determinism! | `verl`, `TRL`, `OpenRLHF`, `Tinker` (`tinker-cookbook`) |

#### Phase 2 Concrete Deliverables
- **Lean Suite v0.5:** `500+` machine-checked Lean 4.36 theorems (`100%` `leanchecker`), adding `ClassicPG`, `PreferenceOpt`, and `MismatchIS` namespaces.
- **ITP 2027 Submission (Feb 2027):** *"Blinded Prover-vs-Refuter Certification of Reinforcement Learning Theory in Lean 4"* — showcasing the air-gapped Fable 5.2 sanitizer, `500+` theorems, real spec bugs caught, and `FormalRL-Bench` pilot evaluation across frontier reasoning models.
- **`rl-audit` v0.5 Release:** Add preference-loss (`DPO`/`SimPO`/`KTO`) curl & collapse checks, TIS/MIS truncation-frontier diagnostic (using exact Scarf–Lo bound `B(c, V)`), and full `verl` + `TRL` CI plugin examples.
- **Co-authored Errata & Upstream PRs:** Target `3–5` merged PRs in `verl`, `TRL`, `OpenRLHF`, or `CleanRL` and `2+` `AUTHOR_VERIFIED_FIX` badges.

### Phase 3 (Months 4–6: Mar 11 – Jun 10, 2027) — Ecosystem Standard, Continuous Bot & Institutional Scale

*Goal: Lock in top-venue benchmark visibility, automate continuous arXiv auditing, and close multi-year grant/lab funding.*

1. **NeurIPS 2027 Evaluations & Datasets (ED) Track Submission (Early May 2027):**
   - Submit **"FormalRL-Audit & FormalRL-Bench: A Machine-Checked Verification Registry and Blinded Prover-vs-Refuter Benchmark for Reinforcement Learning"** (note: NeurIPS officially renamed *Datasets & Benchmarks* to the **Evaluations & Datasets Track** in 2026, explicitly elevating *evaluation methodology as a scientific object of study*—an ideal home!).
   - Package `50+` audited RL papers, `600+` Lean 4.36 certificates, `150+` sanitized Prover-vs-Refuter benchmark problems, and benchmark scores for frontier provers (Fable, Claude, Gemini, OpenAI, Harmonic Aristotle).
2. **Continuous arXiv `cs.LG` / `cs.AI` RL Preprint Audit Bot:**
   - Daily Stage 1–2 triage bot monitors new arXiv RL/RLVR preprints (`GRPO`, `RLVR`, `policy gradient`, `preference optimization`, `advantage`, `PPO`), runs automated quote extraction + SymPy curl/Frobenius checks, and queues the top 3 weekly papers for Stage 3 air-gapped Fable 5.2 formalization (always respecting the 14-day private author notice before posting!).
3. **Community Bounty Program & Author-Verified Seal:**
   - Launch GitHub/web bounty board (`$500` Tier-2 Lean formalization, `$1,500` novel published-theorem counterexample + zero-overhead fix, `$2,500` live production trainer bug verified with PR).
   - Introduce **`AUTHOR_VERIFIED_FIX`** and **`SELF_CERTIFIED_PREPRINT`** badges so RL authors proactively run `rl-audit` and attach Lean certificates *before* submitting to NeurIPS/ICML/ICLR.
4. **Institutional Funding Close & POPL/CPP 2028 Pipeline:**
   - Submit targeted proposals to **AI for Math Fund**, **ARIA Safeguarded AI**, **Schmidt Sciences**, **Coefficient Giving**, and **NSF AIMing** (backed by hard Phase 1–2 adoption metrics: GitHub stars, `rl-audit` installs, merged `verl`/`TRL` PRs, arXiv citations, and ICML/ITP submissions).
   - Prepare **POPL 2028 (Jul 2027)** / **CPP 2028 (Sep 2027)** submission covering the unified PL/SMT/Lean compositional verification spine (`halo_contracts` + `tile_ssa_z3` + `rl-audit`).

---

## 4. Positioning, Competitive Landscape & Funding / Publication Matrix (Late 2026)

### Ecosystem Positioning: How FormalRL-Audit Complements & Differentiates from Prior Art

| Initiative (2025–2026) | Core Focus | Key Strength | What It Does **NOT** Do (FormalRL-Audit's White Space) |
| :--- | :--- | :--- | :--- |
| **DeepMind `formal-papers`** (~28k Lean papers) | Autonomous mass translation of existing math/science papers | Massive scale (`PaperLib`, megatheorem axiom tracking) | Translates proofs as written; does **not** adversarially refute false ML lemmas, hunt exact counterexamples, audit PyTorch/Triton RL trainers, or design zero-overhead fixes. |
| **DeepMind `formal-conjectures` & Epoch `FrontierMath Erdős`** | Unsolved pure-math conjectures in Lean 4 | Gold-standard pure-math research benchmarks | Pure mathematics only (number theory, combinatorics); no applied-ML algorithm verification, no code bridge, no industrial CI linter. |
| **Caltech/UIUC/WashU `TorchLean`** | Neural network & MDP verification inside Lean 4 | Executable FP32 tensor semantics + CROWN/LiRPA + DQN/PPO MDP layer | Focuses on *verifying trained policies/networks* and classical MDP specs; does **not** audit published RLVR/RLHF papers for non-exact 1-forms, replay reversal, or ship a `< 5s` `verl`/`TRL` CI gate. *(Strong synergy: FormalRL-Audit can target `TorchLean` compatibility for classical MDPs!)* |
| **CertRL (Coq)** & **Isabelle MDP** | Convergence of Value/Policy Iteration | Foundational tabular DP proofs | Tabular classical DP only; predates modern Deep RL, RLHF, and RLVR; not in Lean 4. |
| **CleanRL / Engstrom et al. / Nota & Thomas** | Empirical RL reproducibility & paper-vs-code audits | Exposed deep RL implementation sensitivity & PG non-gradient | Pen-and-paper or empirical only; no machine-checked Lean 4 certificates, no systematic living registry, no automated CI curl/Frobenius linter. |
| **FormalRL-Audit (Ours)** | **Adversarial Lean 4.36 RL Paper Auditing + `< 5s` Pre-Flight CI Linter + Zero-Overhead Trainer Fixes** | **End-to-end closed loop: Paper → Blinded Lean Proof/Refutation → Zero-Overhead Fix → Live `verl`/`TRL`/`Halo` PR + `rl-audit` CI** | Uniquely unifies formal math, alignment theory, production RL systems, and non-Olympiad AI-for-Math benchmarking. |

### Verified 2026–2027 Funding & Strategic Partnership Matrix

| Funder / Partner | Verified Program & Scale (2025–2026) | Best-Fit Grant / Ask | Razor-Sharp Pitch Hook |
| :--- | :--- | :--- | :--- |
| **Renaissance Philanthropy & XTX Markets** | **AI for Math Fund** (`$35.1M` total committed; `$100k–$1M` grants over 12–24 mos for Lean tooling, datasets & field-building) | `$350k–$750k` (18 mos) | *"Just as Kevin Buzzard's Imperial grant formalizes pure-math journals and EPFL builds LeanFlow, FormalRL-Audit builds the first adversarial Lean 4 audit library + blinded Prover-vs-Refuter benchmark (`FormalRL-Bench`) for applied ML mathematics."* |
| **ARIA (UK)** | **Safeguarded AI** (£59M program; £22M 2026 Blue Teams + rolling *Scaling Trust* calls £100k–£3.5M targeting Lean 4 formal twins & proof databases) | £300k–£1.0M (with UK academic co-PI) | *"Machine-checked Lean 4 formal twins for RL post-training pipelines + `< 5s` pre-flight CI gate verifying that AI training loops actually optimize their intended safety specification."* |
| **Schmidt Sciences** | **Science of Trustworthy AI** (Tier 1 up to `$1M`; Tier 2 `$1M–$5M+` + GPU cluster compute) | `$500k–$1.0M` Tier 1 + compute | *"Eliminating silent objective non-integrability ($\omega \wedge d\omega \neq 0$) and training-stack verification bugs via scalable open-source measurement & CI infrastructure (`rl-audit` + Public Registry)."* |
| **Coefficient Giving** *(formerly Open Philanthropy)* | **Technical AI Safety (TAIS)** RFPs (alignment theory, training inductive biases, scalable verification, independent org seed grants) | `$250k–$600k` seed grant | *"Foundational alignment mechanics: proving when frontier RL post-training violates Von Neumann–Morgenstern scalar utility coherence (Level-2 contact forms) and supplying provably exact replacements."* |
| **NSF & DARPA I2O** | **NSF AIMing (NSF 24-554)** & **DARPA PROVERS** (AI + formal methods + Lean proof engineering) | `$400k–$800k` (w/ university partner) | *"Scaling automated proof & refutation engineering via air-gapped Prover-vs-Refuter Lean 4 pipelines paired with Z3 Tile-SSA kernel verification."* |
| **Lean FRO & Beneficial AI Foundation (BAIF)** | **Software Verification in Lean (SVIL)** workshops & Lean 4 infrastructure grants (backed by Harmonic et al.) | Ecosystem partnership + workshop keynote | *"Demonstrating high-value industrial ROI of Lean 4.36 on live GPU post-training code (`9/9` real bugs caught, `286+` theorems verified by `leanchecker`)."* |
| **Frontier & Post-Training Labs** | **Anthropic Alignment Grants/Fellows**, **OpenAI Researcher Access**, **Harmonic**, **Thinking Machines (Tinker)**, **Hugging Face (TRL)**, **ByteDance (verl)**, **NVIDIA** | API/compute credits (`$100k+`) + engineering co-design | *"Run `rl-audit` on your RLVR recipes before `$10M+` runs; co-benchmark your prover on `FormalRL-Bench`; co-author zero-overhead exact primitives (`THM-E9`, `THM-H10`, TIS/MIS bounds)."* |

### Coordinated 2026–2027 Publication Calendar

| Target Venue | Verified Deadline | Manuscript / Deliverable | Anchored Assets |
| :--- | :---: | :--- | :--- |
| **ICML 2027** *(Rio de Janeiro, Jul–Aug 2027)* | **Jan 14** (Abs) / **Jan 22, 2027** (Full) | **Paper `P6` (Flagship):** *Non-Exact Policy Gradients, Contact Forms, and Quantization-Induced Curl in RLVR* | `51–83` RLVR Lean 4.36 theorems (already camera-ready!) + live Halo `THM-E9` + KernelForge ablations |
| **ITP 2027** | **Feb 2027** *(expected)* | **Artifact & Methodology Paper:** *Blinded Prover-vs-Refuter Formalization of Reinforcement Learning Calculus in Lean 4* | `286 → 500+` Lean 4.36 theorems, air-gapped Fable 5.2 sanitizer, `P3_Thm2` & `THM-A1 §8.6` catches |
| **NeurIPS 2027 — Evaluations & Datasets (ED) Track** | **Early May 2027** *(expected)* | **Benchmark & Registry Paper:** *FormalRL-Audit & FormalRL-Bench: Machine-Checked Verification of 50+ RL Papers* | Public Registry (`50+` papers), `600+` Lean certs, `150+` blinded Prover-vs-Refuter tasks, `rl-audit` CI |
| **ICML / NeurIPS / SIMAX / MLSys** | **Jan – May 2027** | **Companion Papers (`P4+B9`, `P2`, `P3`, `P1`):** Polar orthogonalization + Tensor Cores, Sharded Divergence Monoids, FP4+SR, Bit-Exact BFD | Remaining `203` already-verified theorems from `halo_lean_unified` |
| **POPL 2028 / CPP 2028** | **Jul 2027** (POPL) / **Sep 2027** (CPP) | **Systems Verification Paper:** *Compositional Pre-Flight Verification for GPU RL Stacks (`rl-audit`, `halo_contracts`, `tile_ssa_z3`)* | `3×3` Associative Error Monoid (`W4.4`), Z3 Tile-SSA (`0.00%` FPR), AST LOO + Curl CI |

---

## 5. Responsible Disclosure & Academic Reputation Strategy (CRITICAL)

An initiative that finds mathematical flaws in famous papers walks a knife-edge: done with arrogance or sloppy attribution, it triggers academic defensiveness, hostile peer review, and community rejection ("formal-methods gotcha police"). Done with **surgical fairness, humility, and constructive engineering**, the RL community **loves, cites, and actively invites it**.

We already learned this lesson the hard way during our own Wave 1 red-team ([lit_redteam/REPORT.md](file:///home/ubuntu/.gemini/antigravity-cli/brain/428ec3bb-c203-4b40-bd5c-82b526d49757/scratch/math_audit/lit_redteam/REPORT.md)), which caught 5 framing landmines *before* publication. We institutionalize those lessons into **Five Non-Negotiable Governance Rules**:

### Rule 1 — Always Pair Every Counterexample with a Zero-Overhead Exact Fix & Scope Calibration
- **Never publish a pure takedown.** Every `COUNTEREXAMPLE_REFUTED` or `CONDITIONALLY_VALID` Audit Card *must* ship:
  1. **Where the method DOES work (explicit praise!):** e.g., explicitly certifying **AR3PO Option II** as direction-exact on its stated binary-reward domain (`Q2_GatedReweightingPotential`), certifying **GRPO** as Level-0 exact on binary rewards (`W4_2b`), and confirming **Fair Cast (`2610.41073`)** holds `100%` on-grid (`Q1.2` clause 1) while scoping the `42/128` tie-flip strictly to off-grid FP4+LoRA merging.
  2. **A drop-in zero-overhead fix:** e.g., `THM-E9 Theorem LP` for ALP/DDCA, Dr. GRPO / unbiased LOO for graded GRPO, `THM-H10` keyed SR for BF16 curl, and `THM-E13 budget_gate` for Clip-Cov/replay.
- **Result:** Authors view FormalRL-Audit as an **ally who strengthened their method**, not an adversary attacking their career.

### Rule 2 — Lead With Our Own Self-Catches ("Radical Intellectual Honesty")
- Put our own machine-checked self-errata front and center on the Registry homepage and every talk:
  - Lean caught a **`+2.47%` algebraic omission (`+u²`) in our own `THM-A1 §8.6` manuscript** (shifting $k^*=22 \to 21$).
  - Blinded Fable 5.2 formally refuted our own **`P3_Thm2_ChainBound_Spec`** for omitting `Δ < 1`.
  - Our live bridge audit caught **`9` real bugs in our own Halo code** (including `r3_sspo_switcher.py`'s `0.0575` curl bug despite claiming exact `THM-E2` LOO!).
- **Result:** Instantly establishes the cultural norm that *formal verification catches subtle bugs even in hyper-careful experts' own papers*—de-stigmatizing errata across the entire field.

### Rule 3 — Enforce a Strict 4-Tier Finding Taxonomy (Zero Attribution Conflation)
Every single finding in a paper, talk, PR, or Registry Card must carry exactly one of four explicit scope tags:
1. **`LITERAL_THEOREM_REFUTED`:** A numbered theorem, lemma, proposition, or formal proof claim stated verbatim in the paper is false under its own stated assumptions *(e.g., ExGRPO App. D Thm 1, BPO Thm 4.1, RTMC §3)*.
2. **`IMPLICIT_GUARANTEE_BROKEN`:** The paper states no formal theorem, but prose calls the update an "objective" or motivates it as variance/entropy improvement without noting that it breaks scalar integrability or ascent *(e.g., ALP/DDCA non-exact 1-forms, Clip-Cov `-10.46 ||∇J||²` detachment)*.
3. **`SCOPE_BOUNDARY_IDENTIFIED`:** The paper is valid within its stated regime, and FormalRL-Audit proves a sharp failure threshold when practitioners extrapolate it to a nearby regime *(e.g., binary → graded GRPO & AR3PO; on-grid BF16 → off-grid FP4+LoRA merging; single-prompt ALP → multi-prompt Hopf cycles)*.
4. **`IMPLEMENTATION_DRIFT`:** The paper's math is sound, but the official repo or a major open-source trainer (`verl`, `TRL`, `OpenRLHF`, `Halo`) introduces a bug or silent divergence *(e.g., `r3_sspo_switcher.py` std-norm curl, CUDA vs. CPU compensated Bregman JSD/RKL)*.

### Rule 4 — 14-Day Coordinated Author Disclosure Protocol (CVD for Research Math)
For any living preprint or paper published within the last 24 months (2025–2026+) where we identify a `LITERAL_THEOREM_REFUTED`, `IMPLICIT_GUARANTEE_BROKEN`, or `IMPLEMENTATION_DRIFT` finding:
- **Day 0 (Private Outreach):** Email the corresponding authors with: (a) a respectful 1-paragraph summary praising what we certified, (b) the exact primary-source quote and `< 2s` Python + Lean 4.36 reproducer, (c) our drop-in zero-overhead fix / scope-tightening theorem, and (d) an explicit invitation to **co-author a joint erratum / appendix note** or review our framing before publication.
- **Days 1–14 (Collaborative Window):** If authors confirm a fix or clarify an intended assumption, we update the Audit Card *before* public release and award the green **`ERRATUM_ISSUED` / `AUTHOR_VERIFIED_FIX`** badge (highlighting their scientific rigor!). If authors disagree mathematically, we publish their verbatim **Author Response** right alongside the Lean certificate.
- **Day 14+ (Public Release):** Publish transparently with full reproducible code and Lean proofs. *(Classic pre-2024 papers like REINFORCE, PPO, TRPO, DPO do not require an embargo, though notifying living authors for comment remains good citizenship.)*

### Rule 5 — Mandatory Hostile Red-Team CI Gate Before Every Registry Merge
No Audit Card merges to `main` without passing an automated + subagent **Hostile Reviewer Red-Team Checklist** (directly mirroring `lit_redteam`):
- [ ] Every attributed formula verified byte-for-byte against primary-source arXiv PDF/LaTeX (version-pinned).
- [ ] Finding tag strictly verified (`LITERAL_THEOREM_REFUTED` requires an exact theorem/page citation!).
- [ ] Exact Lean spec matches prose quantifiers and numerical precision (e.g., distinguish Lean's `< -10 ||∇J||²` from exact rational `-10.4583 ||∇J||²`; check IEEE-754 float32 double-rounding).
- [ ] Zero-overhead fix verified both in Lean (`0 sorry`, `leanchecker` EXIT `0`) and in runnable Python (`err ≤ 1e-15`).
- [ ] Author notification timestamp logged (for 2025–2026 works).

---

## 6. Immediate 72-Hour Kickoff Checklist (Turning Blueprint into Momentum)

1. **Freeze & Extract Standalone Public Repo (`formalrl-audit`):** Package `halo_lean_unified` (`286` theorems, `verify_all.sh`, `certificates.json`) + `rl-audit` v0.1 (`curl-probe` + `ast-loo-gate` + `quant-voronoi`) into a clean MIT/Apache-2.0 repository with GitHub Actions CI running `lake build` + `leanchecker` + pytest.
2. **Finalize Paper `P6` for arXiv & ICML 2027 (`Jan 14 / Jan 22, 2027`):** Do final LaTeX compile + figure polish on [PAPER_P6_RLVR_CALCULUS.tex](file:///home/ubuntu/.gemini/antigravity-cli/brain/428ec3bb-c203-4b40-bd5c-82b526d49757/scratch/math_audit/publications/PAPER_P6_RLVR_CALCULUS.tex) and drop on arXiv before year-end 2026 to claim timestamp priority on the Graded GRPO Contact-Form Theorem & Quantization-Induced Curl.
3. **Send First 5 Coordinated Author Emails (Dec 12–15, 2026):** Reach out constructively to the ExGRPO, AR3PO, ALP, DDCA, and Clip-Cov authors with runnable repros + zero-overhead fixes, setting the gold-standard collaborative tone from Day 1.
4. **Open First Two High-Impact PRs (`verl` & Hugging Face `TRL`):** Submit clean, minimal PRs adding (a) the `THM-E9 Theorem LP` zero-curl adaptive length advantage estimator and (b) an optional `rl-audit` pre-flight check script for custom advantage functions.
5. **Draft Two 2-Page Grant Concept Notes:** Tailor one 2-page concept note for **Renaissance Philanthropy AI for Math Fund** (`FormalRL-Bench` + Lean 4 RL library) and one for **Coefficient Giving / Schmidt Sciences / ARIA** (Alignment & Pre-Flight CI Safety Gate)—attaching the live `286`-theorem repo, arXiv `P6`, and first `verl`/`TRL` PR links as undeniable proof of execution!
