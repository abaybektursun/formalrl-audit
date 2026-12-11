# FormalRL-Audit

**Machine-Checked Lean 4.36 Verification, Cohomological 1-Form Probing (`rl-audit`), Exact Counterexamples, and Living Paper Verification Registry (`FormalRL-Audit-36`) for Reinforcement Learning Theory & Frontier Post-Training Stacks**

> **What is FormalRL-Audit (`v0.2.0`)?**  
> Modern LLM post-training (`GRPO`, `DAPO`, `GSPO`, `ALP`/`DDCA`, `Clip-Cov`, `ExGRPO`, `AR3PO`, `TEMPO`/`TreePO`/`BPO`/`RTMC`, `EBPO`/James–Stein, and `BF16`/`FP4` RL kernels) ships into `verl`, `TRL`, `OpenRLHF`, `Tinker`, and frontier GPU clusters within weeks of arXiv posting—carrying silent non-integrable vector fields (`dω ≠ 0`, `ω ∧ dω ≠ 0`), live Hopf limit cycles, downhill gradient sign reversals (`-10.46 ‖∇J‖²`, `-137.90 ‖∇J‖²`), broken unbiasedness proofs, and quantization-induced curl.
>
> **FormalRL-Audit** closes the loop from mathematics to production hardware across **34 years of Reinforcement Learning (1992–2026)**:
> 1. **Machine-Checked Lean 4.36 Proofs (`lean/`):** **`432` audited certificates** across Waves 1–10 (**`229` RL & RLVR theory theorems** + `203` precision/systems theorems; **`49/49` frozen-spec Waves 1–3**; **`28/28` Waves 6–10 C++ `leanchecker` PASS**), `0 sorry`, `0 native_decide`, strictly standard axioms `{propext, Classical.choice, Quot.sound}`.
>    - **Wave 10 Flagship Breakthroughs:** *(i)* **Neural Parameterization Submersion Pullback (`W10_1`)** transferring simplex curl/Frobenius obstructions through `expSimplex` and any surjective $C^2$ submersion into unconstrained logit/neural space; *(ii)* **Universal $\forall G \ge 2$ Binary Exactness** (population & Bessel-corrected `torch.std`, all $\varepsilon \ge 0$) paired with **$G = 3, 4$ Bessel-`std` Graded GRPO Frobenius Non-Integrability (`W10_2`)**; *(iii)* **Machine-Checked $B = 2$ Multi-Prompt ALP Frobenius $\beta(2\beta+1)/972 > 0$ for all $\beta > 0$ (`W10_3`)** + global `Theorem LP` exactness; and *(iv)* **Literal ExGRPO Mixed-Group $W(o^*)$ Bias Identity & Exact Rational Sign Reversal (`W10_4`)** (`+8061/12500000 > 0` on-policy vs. `-15261/156250000 < 0` with literal exact $W(o^*)$ even under zero buffer selection).
> 2. **Cohomological 1-Form & PyTorch Autograd Probing (`rl_audit/`):** Zero-dependency Python CLI (`rl-audit`) + optional **`rl_audit.torch_probe`** (`torch.func.jacrev` exact curl/Frobenius/BF16 probing) and drop-in certified fixes (`THM-E9 Theorem LP`, `THM-H10` keyed SR, `THM-E13` budget gate).
> 3. **5-Repo Production Stack Audit (`stack_audits/`):** Forensic line-by-line analysis of pinned Dec 2026 commits of **`verl`**, **Hugging Face `TRL`**, **`OpenRLHF`**, **`tinker-cookbook`**, and **`CleanRL`** (`21` targets probed: `5 CERTIFIED_EXACT`, `11 SCOPE_BOUNDARY_IDENTIFIED`, `5 IMPLEMENTATION_DRIFT`).
> 4. **Complete `36/36 PROVEN_LEAN` Living Registry (`registry/`) & `10` Sub-Second Reproducers (`reproducers/`):** **`36/36`** foundational & modern RL papers (`0` queued, `0` partial, `206` verbatim Lean certificate links) + `10` standalone exact `Fraction` reproducers running in `0.68 s` total.
> 5. **Open-Weight `Qwen/Qwen3-4B-Base` Neural Verification (`experiments/`), Interactive Explorer (`web/`), Figures (`figures/`) & Flagship Paper (`papers/`):** Primary-source `1× H200` Spot verification (`~$1.10`) directly in `lm_head.weight` & `590.8M` autograd parameters ([`RESULTS_QWEN3_4B.md`](experiments/open_weight_ablations/RESULTS_QWEN3_4B.md)), zero-backend `Distill`-style 4-widget math explorer, dual-format ICML figures, and Paper `P6` (`PAPER_P6_RLVR_CALCULUS.tex`).

---

## 1. The Three-Level Cohomological Hierarchy of RL Policy Updates

Any critic-free group-relative RLVR update over $G$ rollouts induces an expected update $1$-form $\omega(\theta) = \sum_\tau \widetilde{R}(\tau; \theta)\,d_\theta p_\theta(\tau)$ on policy space. FormalRL-Audit classifies RL updates—and exposes a sharp **binary-versus-graded phase transition** explaining why these obstructions stayed invisible on binary math verifiers—along three cohomological levels:

```mermaid
flowchart LR
    W["Expected Update 1-Form w(theta)"] --> T1{"d(w) = 0 ?"}
    T1 -- "Yes" --> L0["Level 0: Exact (w = dU)\nCoherent Scalar Utility\nNo Cycling, Exact Optima\n(LOO, Dr. GRPO, forall G>=2 Binary GRPO,\nTHM-E9 Theorem LP, Keyed-SR LOO)"]
    T1 -- "No" --> T2{"w ^ dw = 0 ?"}
    T2 -- "Yes" --> L1["Level 1: Conformally Exact\nLyapunov Factor mu*w = dPhi\nNo Continuous Cycles, Yet\nDescends U & Inverts Optima\n(1-Prompt ALP/DDCA, 1-Prompt Graded DAPO)"]
    T2 -- "No" --> L2["Level 2: Frobenius Non-Integrable\nNO Utility & NO Integrating Factor\nContact Forms & Live Hopf Cycles\n(Graded GRPO G=2 forall eps>=0 & G=3,4 Bessel-std,\nMulti-Prompt ALP/DDCA forall beta>0, BF16-RTN LOO)"]
    L2 --> M["Amplified by Spectral Optimizers\nMuon flips +0.970 SGD to -0.096 (Python witness)"]
```

---

## 2. Headline Machine-Checked Obstructions & Zero-Overhead Fixes

Every obstruction below pairs an explicit certification of **where the paper DOES work**, an exact machine-checked theorem, and a **zero-extra-rollout exact fix**. We strictly distinguish **Lean-proved theorems** (every declaration in the rightmost column, verified with `0 sorry` and standard axioms) from **Python-numeric witnesses** (such as `5.99` discrete Hopf SGD orbits, `-137.90×` jackpot bandit, Muon spectral flip, and KernelForge empirical MSE ratios), which are labeled explicitly below.

| Paper / Mechanism | Venue & arXiv | Badge & Scope Tag | Exact Obstruction / Witness | Zero-Overhead Exact Fix | Lean 4.36 Certificate |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **Neural Submersion Pullback** *(Wave 10 Meta-Theorem)* | FormalRL-Audit `W10_1` | `CERTIFIED_LEAN` *(Meta-Theorem)* | **Lean-proved:** Banach-space naturality $d(\phi^*\omega)=\phi^*(d\omega)$ and $(\phi^*\omega)\wedge d(\phi^*\omega)=\phi^*(\omega\wedge d\omega)$ transfers every simplex curl & Frobenius obstruction through `expSimplex` and any surjective $C^2$ submersion $D\phi$ into unconstrained logit & neural parameter space, ruling out local $C^2$ potentials & $C^1$ integrating factors. | Enforce Level-0 exactness in policy space prior to neural parameterization (`rl-audit check`). | `PureMathWave10.M1.M1_1..M1_6` (`M1_4_SubmersionTransfersNoIntegratingFactor`, `M1_6_ExpSimplexTransfersFrobeniusObstruction`) |
| **Graded GRPO (`std`-norm)** | arXiv `2402.03300` | `CONDITIONALLY_VALID` `SCOPE_BOUNDARY_IDENTIFIED` | **Lean-proved:** Binary GRPO is universally exact for **all $G \ge 2$** (population & Bessel `torch.std`, all $\varepsilon \ge 0$, `W10_2 M2_1`), **yet** graded GRPO is strictly Level-2 Frobenius non-integrable at **$G = 2$** (`W4_2a`: $\forall R_0<R_1<R_2<R_3, \forall \varepsilon\ge 0$, $\omega_\varepsilon\wedge d\omega_\varepsilon = -2\,\mathrm{Pf}(M_\varepsilon)<0$ on $\Delta_3^\circ$, `-143/210` at $\varepsilon=1/2$) **and** at practical **$G = 3$** ($-9/14-\frac{2}{7}\sqrt{7}-\frac{1}{14}\sqrt{21}<0$) and **$G = 4$** ($<-1<0$) with Bessel-`std` (`W10_2 M2_2..M2_6`), transferring to logit/neural space via `W10_1 M1_6`. *(Python-numeric witness: **`-137.90 ‖∇J‖²`** on $G=4$ jackpot bandit; Muon spectral flip `+0.970 → -0.096`.)* | Drop `std` division (`normalize_std=False`, Dr. GRPO / exact LOO). | `PureMathWave10.M2.M2_1..M2_6`, `M1.M1_6`, `Wave4GRPOContact.W4_2a_UniversalRegularizedGRPOContactTheorem` |
| **RLOO & Plain BF16-RTN** | ACL 2024 `2402.14740` | `CERTIFIED_LEAN` `SCOPE_BOUNDARY_IDENTIFIED` | **Lean-proved:** Exact in real arithmetic & binary quantization (`W4_1a`), **yet** BF16-RTN (`rn8`) on graded LOO induces curl **`+1/256`** ($R=(0,1,3)$) and **Level-2 Frobenius obstruction `+503637/16777216`** ($R=(0,1,3,7), G=4$). | Keep advantages in FP32 or apply `THM-H10` 16-bit counter-keyed SR *(Python-numeric witness: `98,000×` curl cut to FP32 floor)*. | `Wave4QuantCurl.W4_1c_rn8_FrobeniusNonIntegrable`, `W4_1d_KeyedSRZeroCurl` |
| **ALP & DDCA** *(solve-rate length penalties)* | **NeurIPS 2025 Workshop on Efficient Reasoning (Spotlight)** `2506.05256`; `2602.02099` | `HEURISTIC_NO_PROOF` `IMPLICIT_GUARANTEE_BROKEN` | **Lean-proved:** Even cleanest unclipped LOO has $B=1$ curl $d\omega = -\beta\ell_1\,dJ \wedge d\mathbb{E}[L] \neq 0$ (`-1/27` on `softmax3`, `E9`), and on **$B = 2$ shared-parameter prompts** has universal Level-2 Frobenius **$\omega_{\text{naive}} \wedge d\omega_{\text{naive}} = \beta(2\beta+1)/972 > 0$ for every $\beta > 0$** (`W10_3 M3_1..M3_3`, transferring via `W10_1 M1_4`), whereas `Theorem LP` is globally exact (`M3_4`). *(Python-numeric witnesses: $B=1$ `cos = -0.9906`; $B=3$ Hopf limit cycle **`5.99`** discrete $G=4$ SGD orbits, $\oint = +0.1253$.)* | **`THM-E9 Theorem LP`** & arbitrary-degree poly `GAP-L1`: restore $(1-\beta\ell_1\bar{L}_{-g})$ (`0` curl globally, live in Halo V8.0/V8.1). | `PureMathWave10.M3.M3_1..M3_4`, `M1.M1_4`, `HaloUnified.Wave1.Proofs.E9.E9_NonExactOneForm`, `E9_TheoremLP`, `W4_3_PolynomialLengthPrice_GAPL1` |
| **ExGRPO App. D Thm 1** | **ICLR 2026** `2510.02245` | `COUNTEREXAMPLE_REFUTED` `LITERAL_THEOREM_REFUTED` | **Lean-proved (`W10_4` literal refutation):** Even under **zero buffer selection** with exact $W(o^*)=p/q$, exact mixed-group bias identity (`M4_1`) produces exact rational sign reversal on $R=(0,1,10)$: **`+8061/12500000 > 0`** on-policy vs. **`-15261/156250000 < 0`** with literal exact $W(o^*)$ (`M4_2`); correctness-filtered mean-only groups incur exact $1/q_1$ binary tilt (`M4_3`) and graded non-collinearity `det = -3/500 ≠ 0` (`M4_4`). *(Python-numeric witness: naive IS inflates KernelForge MSE **`4.80×`** at $k=0$.)* | Decouple fresh LOO baselines from replayed $o^*$ (certified identically unbiased `E_decoupled = grad J` in `M4_5`) + `THM-E13 budget_gate`. | `PureMathWave10.M4.M4_1..M4_5`, `HaloUnified.Wave3.Proofs.Q2.Q2_GatedReweightingPotential` |
| **AR3PO Option II** | arXiv `2509.25808` | `CONDITIONALLY_VALID` `SCOPE_BOUNDARY_IDENTIFIED` | **Lean-proved:** Certified Level-0 exact on binary rewards ($\Phi(J) = J - \frac{b}{G}(1-J)^G$, $\Phi' \ge 1$), **but reverses strictly downhill on graded rewards**: exact **`-708/125 = -5.664 ‖∇J‖²`** (`< -5 ‖∇J‖²`). *(Python-numeric witness: `-16.38` on KernelForge.)* | Restrict Option II to binary rewards or apply `THM-E13 budget_gate` (`0.0%` reversals). | `HaloUnified.Wave3.Proofs.Q2.Q2_GatedReweightingPotential` |
| **Clip-Cov Detachment** | arXiv `2505.22617` | `HEURISTIC_NO_PROOF` `IMPLICIT_GUARANTEE_BROKEN` | *(Paper never claimed `⟨E[U], ∇J⟩ ≥ 0`; KL-Cov vanishes on-policy.)* **Lean-proved:** Batch-covariance token detachment reverses ascent even on binary rewards: exact **`-4183306709/400000000 = -10.4583 ‖∇J‖²`** (`< -10 ‖∇J‖²`) + flat-payoff drift `±6381/320000`. | `THM-E13 budget_gate` (`0.0%` reversals, `min cos = +0.9935`) or exact Rao–Blackwell entropy reg (`R2_3`). | `HaloUnified.Wave3.Proofs.Q2.Q2_CovarianceGateReversal`, `PureMathWave5.R2.R2_3_EntropyRegularizedFderiv` |
| **CISPO / TIS / MIS** | arXiv `2506.13585`, `2512.23075` | `CONDITIONALLY_VALID` / `HEURISTIC_NO_PROOF` | **Lean-proved:** Sharp two-branch **Scarf (1958) / Lo (1987)** truncation frontier $B(c, V)$; **no** population log-variance cap and **no** finite-$N$ draw test can uniformly certify mass loss (`0.90 ≥ 0.80` evasion at $N=32$). | Fix precision mismatch at source (`M8-Fast` + `THM-H10` cuts live KL `2.81×`) + monitor $B(c, V)$. | `HaloUnified.Wave3.Proofs.Q2.Q2_TruncationFrontierAndGuardImpossibility` |
| **TEMPO & TreePO** | **ACL Findings 2026** `2509.18314`; **ICML 2026** `2508.17445` | `HEURISTIC_NO_PROOF` `IMPLICIT_GUARANTEE_BROKEN` | **Lean-proved:** Inclusive subtree means attenuate branches by $w_G(\pi) = 1 - \frac{1-(1-\pi)^G}{G\pi} \le \frac{G-1}{2}\pi \to 0$ and **flip shared-parameter gradient signs**. Surprisal shaping has universal curl $\alpha(dH \wedge dJ) \neq 0$ and reverses for **every $\alpha > 0$** at $K \ge 3$. | Exclusive LOO-sibling subtree baseline (`weight = 1` identically) + exact `R2_3` entropy reg. | `Wave5THME2.E2_1_SharedParamSignFlip`, `E2_1_LOOSubtreeMeanUnbiased`, `PureMathWave5.R2.R2_2_NegLogProbG2UnboundedBelowK3` |
| **BPO Thm 4.1 & RTMC §3** *(+ `BLUP(k)`)* | arXiv `2607.14171`; `2604.11037` | **BPO:** `CONDITIONALLY_VALID` (`IMPLEMENTATION_DRIFT`, `SCOPE_BOUNDARY_IDENTIFIED`); **RTMC:** `HEURISTIC_NO_PROOF` (`IMPLICIT_GUARANTEE_BROKEN`) | **Lean-proved:** BPO Thm 4.1 holds for prefix-predictable i.i.d. siblings (`Q3.3` clause 1, `W7_5.M5_1`) & BPO Thm 4.3 IS valid for scalar advantage variance (not gradient MSE: `BLUP(k)` proves $\forall G \ge 3, \forall k \ge 0$ gradient-MSE excess, `+50%` at $k=0$). However, BPO's retrospective top-$M$ backbone entropy forking breaks Thm 4.1 as implemented (`W7_5.M5_3` exact `-7/4` vs `+1` reversal + `Q3.3` `-1/54`; *(Python-numeric witness: `cos = -0.23`)*), and RTMC §3 Eq. 11 self-inclusive smoothing breaks its prose unbiasedness description (`E2_1`). | Causal prefix-predictable forking (`W7_5.M5_1/M5_4`) + exclusive LOO Bühlmann–GLS + `THM-E14` energy guard (`90–92%` excess cut). | `HaloUnified.Wave3.Proofs.Q3.Q3_UniformShrinkageImpossibility`, `Q3_RadixFutureLeakageBias`, `PureMathWave7.M5.M5_1..M5_4` |
| **Fair Cast & NVIDIA SR** *(vs off-grid FP4+LoRA)* | arXiv `2610.41073`; `2611.13545` | `CONDITIONALLY_VALID` / `CERTIFIED_LEAN` | **Lean-proved:** **Fair Cast certified `256/256` on-grid** (`Q1.2` clause 1; minor §3 $k=128$ binade edge $h_- = u/4 = 2^{-9}|w|$). Off-grid FP4+LoRA (`THM-C2`, *not* Fair Cast!) flips at `42/128` BF16 scales (`Q1`). *(Python-numeric witness: stateful SR diverges on `18.7–37.5%` of TP shards.)* | `M8-Fast` FP32 `down_proj` (`+27 MiB`) + `THM-H10` 16-bit persistent-row-ID keyed SR (`0/7.08M` TP diffs, `7.36×` faster CPU). | `HaloUnified.Wave3.Proofs.Q1.Q1_VoronoiMidpointTieFlip`, `Wave4QuantCurl.W4_1d_THM_H10_SRUnbiased` |
| **Wave 6–10 Full 34-Year RL Canon** *(Tier 1 Classics: REINFORCE, Nota–Thomas, NPG, TRPO, GAE, PPO, SAC, V-trace; Tier 2 RLHF: InstructGPT/BT, DPO+Razin, IPO, KTO, SimPO, ORPO, Nash-MD; Tier 3–4 Finish: Dr. GRPO, DAPO, GSPO, REINFORCE++/VAPO, Zeng ICML 2026, EBPO Thm 3.3 `SCOPE_BOUNDARY_IDENTIFIED`, + Wave 10 Flagships)* | `1992–2026` (`36/36 PROVEN_LEAN`) | **`PROVEN_LEAN`** *(146 Wave 6–10 Lean certs)* | **Lean-proved:** Score-energy JS/EBPO outlier breakdown (`>5×`, unweighted baseline vs policy-gradient MSE metric mismatch); DAPO log-odds reversal & `+1/4` denom curl; GSPO `E[ρ^{1/L}]<1` (`4/5`) & `(1+ε)^L`; REINFORCE++ binary exact vs heterogeneous scale universal curl; KTO detached-`z_ref` curl vs class collapse; SimPO `Z` non-cancellation; ORPO `P⁻`/near-tie blowup; DPO `p=1` collapse & Razin unit-norm `-56/5625` displacement; Nash-MD unique saddle vs replicator curl & conserved `xyz`; TRPO mean-KL drop (`-1/50`); PPO 2-state drop (`L_CLIP=+1/5, ΔJ=-3/10`); GAE timeout & `λ<2/3` reversal; V-trace Scarf mass-loss link (`-1/12` bias); Wave 10 Submersion Pullback, $G\in\{3,4\}$ Bessel-`std`, $B=2$ ALP Frobenius, and literal ExGRPO $W(o^*)$ sign reversal. | Exact certified fixes & sharp scope boundaries in all `36/36` Registry Cards + `reproducers/01..10`. | `PureMathWave6..10.*` (`W6_1..W10_4`, `28/28` C++ `leanchecker` EXIT `0`) |

---

## 3. Repository Architecture

```text
formalrl-audit/
├── lean/                  # 432 Lean 4.36 theorems (0 sorry, 3 standard axioms; 49 frozen-spec Waves 1–3; 28/28 Waves 6–10 leanchecker PASS)
│   ├── HaloUnified/       # Waves 1–10 (36/36 foundational & modern RL papers) + Audit/{CheckSpecs,AxiomCheck}.lean
│   ├── certificates.json  # Machine-generated SHA-256 & axiom registry (432 certs: 229 RL/RLVR + 203 precision/systems)
│   └── scripts/verify_all.sh
├── rl_audit/              # Cohomological 1-form probes, PyTorch autograd probe & certified fixes
│   ├── cli.py             # `rl-audit {check, presets, repro, registry}`
│   ├── curl_probe.py      # Exact d(omega), Frobenius omega ^ d(omega), B=2 multi-prompt & jackpot probes
│   ├── torch_probe.py     # PyTorch torch.func.jacrev probe (advantage, loss, preference, verl/TRL adapters)
│   ├── ast_loo_gate.py    # Pure-stdlib Python AST checker
│   ├── quant_voronoi.py   # BF16-RTN curl, k=128 binade edge, 42-tie E2M1+LoRA Voronoi checker
│   ├── recipe_contracts.py# Typed YAML/JSON training recipe safety laws
│   └── fixes.py           # Certified drop-in Python implementations (THM-E9 Theorem LP, THM-H10 keyed SR, E13/E14)
├── stack_audits/          # Forensic audit of pinned Dec 2026 verl, TRL, OpenRLHF, tinker-cookbook & CleanRL
│   ├── STACK_AUDIT_REPORT.md # 21 probed targets (5 CERTIFIED_EXACT, 11 SCOPE_BOUNDARY, 5 IMPLEMENTATION_DRIFT)
│   └── findings.json      # Schema-validated probe results + pinned_commits.json
├── reproducers/           # 10 standalone sub-second exact rational/numeric reproducers (`01_`..`10_`, 0.68s total)
├── registry/              # Complete 36/36 PROVEN_LEAN Living Paper Registry (`0` queued, `0` partial, 206 cert refs)
├── web/                   # Zero-backend Distill-style 4-widget interactive math explorer
├── figures/               # Dual-format ICML PDF/SVG & web SVG/PNG publication figures (`generate_figures.py`)
├── experiments/           # Open-weight Qwen3-4B-Base H200 verification (RESULTS_QWEN3_4B.md + primary JSON receipts) & GPU harness
├── tools/                 # Fail-closed pure-math sanitizer for air-gapped Lean proving (`pure_math_sanitizer.py`)
├── formal_spine/          # Compositional verification spine (halo_contracts, Z3 Tile-SSA 0.00% FPR, lane_a_proto)
├── math_vault/            # Private master math vault (111 problems, 57 manuscripts P1–P7, 125 KILL-*.md refutations)
├── evidence/              # Primary-source audit dossiers, novelty/prior-art audits, 26.4B GPU proof-of-impact
├── papers/                # Flagship Paper P6 (PAPER_P6_RLVR_CALCULUS.{tex,md}, references.bib)
└── tests/                 # Core math & probe verification tests (reproducers, registry, rl_audit, torch_probe)
```

---

## 4. Quickstart (Reproduce Everything Locally in Seconds)

### Install `rl-audit` & Run the Pre-Flight Verification Suite
```bash
# Zero mandatory runtime dependencies; install `[all]` for PyTorch autograd probing & pytest plugin
pip install -e ".[all]"

# 1. Live Cohomological Scorecard across 7 canonical RLVR advantage estimators (~61 ms)
rl-audit presets

# 2. View the complete 36/36 PROVEN_LEAN Registry Scoreboard
rl-audit registry

# 3. Audit a specific preset, Python function, or YAML training recipe before GPU allocation
rl-audit check grpo_std --reward-regime graded --dtype bf16_rtn

# 4. Run all 10 standalone exact counterexample & zero-overhead-fix reproducers (~0.68 s)
python3 reproducers/run_all.py

# 5. Validate the 36/36 Registry (schema, 206 Lean certs & reproducer paths)
python3 registry/validate_registry.py --require-reproducers

# 6. Run the core math & probe verification suite
pytest -v
```

### Verify All 432 Lean 4.36 Theorems (Zero `sorry`, Standard Axioms Only)
```bash
cd lean
lake exe cache get          # pull prebuilt Mathlib v4.36.0 oleans (skips Mathlib rebuild)
./scripts/verify_all.sh     # runs lake build, forbidden-token hygiene grep, 432/432 axiom audit (49/49 frozen-spec Waves 1–3) & 28/28 Waves 6–10 C++ leanchecker
```

---

## 5. Empirical Verification: Open-Weight `Qwen/Qwen3-4B-Base` & Live `26.4B` Hardware

### 5.1 Open-Weight Neural Verification (`Qwen/Qwen3-4B-Base` on `openai/gsm8k`, `1× H200` Spot, `~$1.10`)

To verify our Lean 4.36 theorems directly inside an unmodified open-weight LLM, we ran exact PyTorch autograd probes on **`Qwen/Qwen3-4B-Base`** over **`openai/gsm8k`** (`1× NVIDIA H200 SXM`, Nebius SPOT `us-central1`, `$2.39/hr`, `1,650 s = 27.5 min`, **`~$1.10` total spend**, VM `formalrl-qwen3-031231` cleanly deleted upon exit). Full verbatim tables & reproduction commands live in **[`experiments/open_weight_ablations/RESULTS_QWEN3_4B.md`](experiments/open_weight_ablations/RESULTS_QWEN3_4B.md)**, anchored to primary JSON receipts ([`part2_neural_pullback_curl.json`](experiments/open_weight_ablations/results/qwen3_4b_spot/part2_neural_pullback_curl.json), [`part1_frozen_oracle.json`](experiments/open_weight_ablations/results/qwen3_4b_spot/part1_frozen_oracle.json), [`vm_session_receipt.json`](experiments/open_weight_ablations/results/qwen3_4b_spot/vm_session_receipt.json)):

| Probe / Mechanism (`Qwen/Qwen3-4B-Base`) | Primary-Source Neural Measurement | Lean 4.36 Prediction & Scope Calibration |
| :--- | :--- | :--- |
| **Direct 3D `lm_head.weight` Curl** (`151,936 × 2,560`, FP64 autograd, `5.4 s`) | **Binary GRPO (`G=2,4`):** `0.0000` curl & `0.0000` Frobenius · **Graded GRPO (`G=2,3,4`):** **`165.51% / 187.26% / 215.17%`** rel. curl & **`+3.85 / +2.60 / +1.20`** Frobenius (`LEVEL_2_FROBENIUS`). | Confirms `W10_1` neural submersion pullback & `W10_2` binary-vs-graded phase transition verbatim inside `lm_head.weight`. |
| **Quantization Curl & `layers[35].mlp.down_proj` Washout** (`W4_1`, `THM-H10`) | `BF16-RTN` graded LOO injects `0.1474` curl (`-0.1500` Frobenius) → **`THM-H10` Keyed-SR cuts curl `87,230×`** to `1.69e-6`. On real `down_proj`, `BF16-RTN` zeroes **`99.9924%`** (`lr=1e-6`), **`99.9344%`** (`1e-5`), **`99.4095%`** (`1e-4`) of nonzero updates (`cos 0.0416 → 0.1736` w/ SR at `1e-6`). | Confirms `W4_1c/d` & `M8-Fast` / `THM-H10` necessity at realistic RLVR learning rates. |
| **Multi-Prompt ALP (`B=2, β=0.5`) vs `THM-E9 Theorem LP`** | `Naive ALP` hits **`29.88%`** rel. curl (`+0.1366` Frobenius) & **`1.8944×`** neural grad MSE (`590.8M` params) vs **`THM-E9 LP`**: **`0.0000`** curl/Frobenius, **`mean cos 0.5114 → 0.6252`** (`min 0.3008 → 0.5058`). | Confirms `W10_3` multi-prompt Frobenius contact form & exact `E9_TheoremLP` cancellation. |
| **`590.8M`-Param Frozen Oracle** (`2,304` GSM8K rollouts, `80.25%` acc, `455/1,029/379/441` tiers) | Graded GRPO inflates MSE **`1.7941×`** (`cos 0.8666 → 0.8251`); `Clip-Cov 5%` inflates MSE **`1.4054×`** vs **`THM-E13 budget_gate` `0.9078×`** (`mean cos 0.8817`, `min 0.8652`); `Literal ExGRPO` inflates MSE **`52.65×`** (`cos 0.5803`). | Confirms `W4_2`, `Q2`/`THM-E13`, & `W10_4` direction/MSE costs across `590,820,352` exact autograd weights. |
| **Honest Scope-Boundary & Session Notes** | **EBPO (`0.6540×`)** & **Zeng JS (`0.8175×`)** beat LOO on this homogeneous outlier-free GSM8K batch; **Decoupled ExGRPO** lifts direction (`cos 0.5803 → 0.6284`, `min +0.1147`) yet unclipped `W(o*)` has high norm variance (`920.95×` MSE) without `budget_gate`; **Part 3 LoRA training** hit the 25-min hard timeout at step `6/24` of Arm 1 (`exit_code 124`, Parts 1 & 2 preserved). | Confirms `W6_1`/`Q3` scope calibration (EBPO/JS work without outliers) & practical need to pair `W10_4` decoupling with `THM-E13` gating. |

### 5.2 Empirical Proof of Impact on Live `26.4B` Hardware (Halo Research)

These obstructions are **not** academic edge cases. We audited and deployed our Lean/Z3 fixes live on `thinkingmachines/Inkling-2-Mini` (`26.4B` total / `3.4B` active, `3`-pass looped MoE) across **5 hardware platforms** (`SM90` H100/H200, `SM100` B200, `SM103` B300, `SM120` Blackwell RTX PRO 6000, and `16`-vCPU hosts). Every metric below is anchored to primary-source JSON logs in [`evidence/EMPIRICAL_PROOF_OF_IMPACT.md`](evidence/EMPIRICAL_PROOF_OF_IMPACT.md), **with full confounds and negative results reported alongside wins**:

| # | Audited Chain (`Math Bug → Lean/Z3 Proof → Fix`) | Bug / Obstruction Caught | Live Hardware Impact (Primary JSONs) | Radical Honesty Caveats & Confounds |
| :-: | :--- | :--- | :--- | :--- |
| **1** | **Zero-Curl LOO & ALP** (`THM-E9`, `W4.2`, `THM-E13`) | Graded GRPO contact form (`-137.9×`), multi-prompt ALP Hopf cycle (`5.99` orbits), latent `r3_sspo_switcher.py` `0.0575–0.105` curl bug. | **`V8.0-Soup`** (`thm_e9_lp`, H100): **`91.67% ± 0.00%`** V3 (`+7.50 pp`), **`+24.3%`** Tandem v3 HaloBench geomean (`1.1688×`, `20/20` WC-clean); `budget_gate` **`0.0%`** reversals (`min cos 0.9935`). | **`V8.1` (`thm_e9_lp`) beat V3 (`88.89% vs 85.00%`) but LOST V4 OOD (`80.56% vs 92.22%`, `p=0.001065`)** because shared `looped_core` RLVR overfits OOD regardless of advantage curl (`K02`). |
| **2** | **BF16 Washout, Tie-Flips & Keyed SR** (`Q1`, `W4.1`, `THM-H10`, `M8-Fast`) | BF16 RTN discards **`91.21%`** of `down_proj` updates (`-82.9%` norm) & creates Level-2 curl (`+503637/2²⁴`); stateful SR mismatches `18.7–37.5%` of TP shards. | **B300 `Exp G3`**: SR cuts KL **`2.81×`** (`0.0855→0.0305`), V3 `+3.33 pp`, `F@1.2 +8.33 pp`. **SM120 4-way**: exact **`+2.00 pp`** FP32 `down_proj` Gate #4 law & **`+8.33 pp`** V4 OOD. `THM-H10`: `0/7.08M` TP diffs, **`7.36×`** faster CPU. | Single-seed SR variance (`s42=75.0%` vs `s43=88.3%`; `Exp G3` `n=60` `perm_p=0.730`; `m8_fast_rtn` beat `m8_fast` on `v81` V4). Stock `from_pretrained(dtype="auto")` silently downcasts `down_proj` (`CAV-OPTA-DRIFT`). |
| **3** | **Null-Space Polar & Orthogonal Soup** (`THM-B3`, `THM-B2/B5`) | Ambient BF16 nulling explodes (`1.24e-8 → 1.29e-1`); bi-orthogonal SVD soup hits **100% erasure cliff** (`B3_4`); `spectral_polar.py` had `96.6×` Lanczos `Inf/NaN` & `921×` Gram loss. | **`V7.5-Soup`** (`cos=-0.0037`, `99.9928%` exact): beats both parents (`71.7%/80.0% → 86.7%` H200, **`1.9350×`** Tandem v3.1 record) vs **`V7.6-Soup` erasure collapse (`76.67%`, `-10.0 pp`)**. | Untouched Base `GSM8K NLL = 1.1189` vs `V7.5/V8.0/W5.2` `1.1698–1.1736` (`CAV-BASE-NLL`; `arm2_svht` closes half to `1.1559`). Hard SV truncation (`HighPassPION`) hurt V4 (`85.0→73.3%`). |
| **4** | **Expansive Looped Core & Pass-2 Untying** (`THM-F1`, `Wave 5.2-MiMiMo`) | Live `Inkling-2-Mini` is expansive (`γ = 4.26–4.29`), yielding **`23.41×`** tied 3-pass Duhamel leverage (`LAW-A13` `‖ΔW‖ ≤ 0.015` cliff) and **`-11.67 pp`** `LoopCD-Hidden` collapse. | **`Wave 5.2-MiMiMo`** (`96` pure-kernel experts + `9.27 MB` Pass-2-only controller, `23.41× → 1.00×` leverage): **SM90 `97.50%`** (`351/360`, **V4 `97.78%`**), **SM120 `96.39%`**, causal Pass-2 ablation **`+5.83 pp` Corr / `+7.50 pp` ZS (`p=0.0352*`)**. | Control plane trades `-7.50 pp` `F@1.5` (`p=0.0225*`) vs `experts_only`; `eval_math` dipped `68.8→50.0%` vs `W5.1b`. |
| **5** | **Streaming Divergence Monoids, Remat DP & BFD** (`THM-D1/D3/D7`, `THM-G1/G2/G4`) | Uncompensated CUDA JSD/RKL loses `78.5%–834,937%` near convergence (`BUG-3`); `/tmp` `ST_NOEXEC` silently erases `12.93×` packer speedup. | **`opt-hf`**: **`12.9284×`** bit-exact (`pack 73.6×`). **`opt-inkling` H200**: **`1.7858×`** geomean, **`-28.3 GiB`**, unlocks `32k×1`. **Divergences**: **`8.73–10.72×`** H100, **`+8.96%`** E2E OPD (`+8.84 GiB`). | `opt-hf` Amdahl `99%` is Arrow scatter (`ST_NOEXEC` dominates `G4-FIFO`). Live CUDA forward omitted `_phi_bregman` (`BUG-3`, patched in `evidence/patch_kits/`). |
| **6** | **Formal-in-the-Loop Data & Kernel Governance** (Z3 Tile-SSA, Contracts, White Circle) | Standard GPU parity tests miss `0*(-inf)=NaN` OOB tails, pointer UAF, `int32` MoE overflows, eval leaks, and `152+` passing silent reward hacks. | Z3 Tile-SSA (`0/1,005 = 0.00%` FPR, `p50=8.09 ms`) + `14/14` anti-rot contracts (`0.22 ms`) caught **`9`** poisoned gold rows, **`197/200`** eval leaks, **`6`** live worktree bugs, and **`253/4,729`** reward hacks (`32` dead RLVR groups rescued). | `23.63%` indirect-gather Z3 `UNKNOWN`s; internal audit also caught & fixed `propagator.py` `67.7%` RMS underestimate (`BUG-6`) and 4 Z3 edge bugs (`BUG-7`). |

---

## 6. Radical Intellectual Honesty, Prior Art & Self-Errata

### 6.1 Explicit Prior-Art Positioning (What We Do *Not* Overclaim)
FormalRL-Audit is **NOT** the first formalization of RL or REINFORCE in a proof assistant, nor are classical statistical/numerical lemmas ours. We explicitly credit and build upon:
- **Prior Formal-RL Projects:** [`ShangtongZhang/rl-theory-in-lean`](https://github.com/ShangtongZhang/rl-theory-in-lean) (`arXiv:2511.03618`, Lean 4 almost-sure convergence of tabular Q-learning & linear TD(0) via Robbins–Siegmund), [`fabianp/policy-gradient-lean`](https://github.com/fabianp/policy-gradient-lean) (Lean 4 textbook REINFORCE unbiasedness & $O(T^3)$ variance), **`TorchLean`** (Caltech/UIUC/WashU executable FP32 NN/MDP Lean 4 layer), **`CertRL`** (`arXiv:2009.11403`, Coq tabular VI/PI via Giry monad), and **Isabelle `MDP-Algorithms`** (Schäffeler & Abdulaziz, AFP / AAAI 2023 & 2025). **Our genuine novelty** is the **first machine-checked formal audit & obstruction library for modern LLM RLVR and post-training heuristics**, Frobenius contact forms, quantization-induced curl, and published 2025–2026 theorem refutations.
- **Classical & Recent Mathematical Lineage:** **Nota & Thomas** (AAMAS 2020, `arXiv:1906.07073`) for non-exact discounted policy gradients ($d\omega \neq 0$); **Efron & Morris** (JASA 1971, 1972) for James–Stein unbounded component risk / outlier breakdown; **Scarf** (1958 §2) & **Lo** (1987, JFE) for sharp nonnegative truncated-expectation bounds; **Salmon et al.** (2011, Random123/Philox) & **Connolly et al.** (2021) for counter-based PRNGs and SR unbiasedness; and **Mroueh** (`2503.06639`), **Vojnovic & Yun** (`2502.18548`), and **Bay & Yearick** (`2607.00152`) for single-context binary GRPO proportionality.

### 6.2 Strict Attribution Honesty & Leading With Our Own Self-Errata
- **Zero attribution conflation (calibrated 1-to-1 with `FormalRL-Audit-36`):**
  - `ExGRPO` App. D Thm 1 is the **sole** paper carrying `COUNTEREXAMPLE_REFUTED` / `LITERAL_THEOREM_REFUTED` (refuted literally under exact $W(o^*)$ and zero buffer selection in `W10_4`).
  - `EBPO` Thm 3.3 carries `CONDITIONALLY_VALID` / `SCOPE_BOUNDARY_IDENTIFIED` (metric mismatch between unweighted baseline MSE and score-energy-weighted policy-gradient MSE, *not* a literal contradiction of Thm 3.2/3.3).
  - `BPO` Thm 4.1 carries `CONDITIONALLY_VALID` / `IMPLEMENTATION_DRIFT` (valid for prefix-predictable i.i.d. siblings, fails as implemented under retrospective top-$M$ backbone entropy forking; `BPO` Thm 4.3 = `SCOPE_BOUNDARY_IDENTIFIED`, valid for scalar advantage variance, not gradient MSE).
  - `RTMC` §3 Eq. 11, `ALP`, `DDCA`, and `Clip-Cov` carry `HEURISTIC_NO_PROOF` / `IMPLICIT_GUARANTEE_BROKEN` (*no formal numbered theorem claimed; Clip-Cov never claimed `⟨E[U], ∇J⟩ ≥ 0`*).
  - `GRPO`, `AR3PO`, `Fair Cast`, `DPO`, `Zeng JS-RLVR`, and peers carry `CONDITIONALLY_VALID` / `SCOPE_BOUNDARY_IDENTIFIED` with explicit praise for where they hold (`Q1`'s 42-tie FP4+LoRA refutes off-grid `THM-C2`, *not* Fair Cast on-grid; `BLUP(k)` is our own `THM-E11` credibility family).
- **Our own Lean-caught self-errata:**
  - Lean caught a **`+2.47%` (`+u²`) omission** in our own `THM-A1 §8.6` manuscript (`k* = 22 → 21`, recorded in `lean/certificates.json`).
  - Blinded air-gapped **Fable 5.2** formally refuted our own `P3_Thm2_ChainBound_Spec` at `(B=2, Δ=3)` for omitting `Δ < 1`.
  - Our own `Q3_RadixFutureLeakageBias` (`-1/54`) first caught our own structural-$k$ paraphrase (`KILL-E11-structural-k`) before illuminating the identical leakage mechanism in BPO Thm 4.1 / TreeRL.
  - Our own code-bridge audit caught **`9` real bugs** in our own Halo stack (including `r3_sspo_switcher.py`'s `0.0575` curl bug and `propagator.py`'s `67.7%` RMS underestimate).

### 6.3 AI Assistance & Transparency
This project and its accompanying manuscripts were developed with AI assistance from **Gemini Neon** (for mathematical exploration, code/experiment engineering, Lean 4 formalization orchestration, and manuscript drafting). All formal theorems are independently machine-checked by the Lean 4.36 kernel and external `leanchecker`, and the author takes full responsibility for all claims and artifacts.

---

## 7. Citation & License

If you use **FormalRL-Audit**, `rl-audit`, the `FormalRL-Audit-36` registry, or the Lean 4.36 verification library, please cite [`CITATION.cff`](CITATION.cff):

```bibtex
@software{bektursun2026formalrlaudit,
  author       = {Bektursun, Abay},
  title        = {{FormalRL-Audit}: Machine-Checked {Lean 4} Verification, Cohomological Probing, and Living Registry for Reinforcement Learning Theory},
  year         = {2026},
  month        = dec,
  version      = {0.2.0},
  license      = {Apache-2.0},
  url          = {https://github.com/abaybektursun/formalrl-audit}
}
```

Licensed under the **Apache License 2.0** — see [LICENSE](LICENSE).
