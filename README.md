# FormalRL-Audit

**Machine-Checked Lean 4.36 Verification, Pre-Flight CI Linting (`rl-audit`), Exact Counterexamples, and Living Paper Verification Registry (`FormalRL-Audit-35`) for Reinforcement Learning Theory & Frontier Post-Training Stacks**

[![Lean 4.36](https://img.shields.io/badge/Lean-4.36.0%20%7C%20Mathlib-blue.svg)](lean/lean-toolchain)
[![Theorems](https://img.shields.io/badge/Theorems-410%2F410%20AUDIT%20PASS-brightgreen.svg)](lean/certificates.json)
[![Sorry Count](https://img.shields.io/badge/sorry-0-brightgreen.svg)](lean/scripts/verify_all.sh)
[![leanchecker](https://img.shields.io/badge/C%2B%2B%20leanchecker-96%2F96%20EXIT%200-brightgreen.svg)](lean/README.md)
[![Registry](https://img.shields.io/badge/Registry-36%2F36%20PROVEN__LEAN-brightgreen.svg)](registry/index.json)
[![Stack Audit](https://img.shields.io/badge/Live%20Stack%20Audit-5%20Repos%20%7C%203%20PRs-blue.svg)](stack_audits/STACK_AUDIT_REPORT.md)
[![License](https://img.shields.io/badge/License-Apache--2.0-lightgrey.svg)](LICENSE)

> **What is FormalRL-Audit (`v0.2.0`)?**  
> Modern LLM post-training (`GRPO`, `DAPO`, `GSPO`, `ALP`/`DDCA`, `Clip-Cov`, `ExGRPO`, `AR3PO`, `TEMPO`/`TreePO`/`BPO`/`RTMC`, `EBPO`/James–Stein, and `BF16`/`FP4` RL kernels) ships into `verl`, `TRL`, `OpenRLHF`, `Tinker`, and frontier GPU clusters within weeks of arXiv posting—carrying silent non-integrable vector fields (`dω ≠ 0`, `ω ∧ dω ≠ 0`), live Hopf limit cycles, downhill gradient sign reversals (`-10.46 ‖∇J‖²`, `-137.90 ‖∇J‖²`), broken unbiasedness proofs, and quantization-induced curl.
>
> **FormalRL-Audit** closes the loop from mathematics to production hardware across **34 years of Reinforcement Learning (1992–2026)**:
> 1. **Machine-Checked Lean 4.36 Certificates (`lean/`):** **`410` audited theorems** across Waves 1–9 (**`207` RL & RLVR theory theorems** spanning all 4 Tiers), `0 sorry`, `0 native_decide`, strictly standard axioms `{propext, Classical.choice, Quot.sound}`, and **`96/96` external C++ `leanchecker` PASS**!
> 2. **Pre-Flight CI Gate, PyTorch Autograd Probe & `pytest` Plugin (`rl_audit/`):** Zero-dependency Python CLI (`rl-audit`) + optional **`rl_audit.torch_probe`** (`~24 ms` `torch.func.jacrev` exact curl/Frobenius/BF16 probing) + **`pytest11` plugin** (`@pytest.mark.rl_exact_gradient`) catching obstructions before a single GPU is allocated.
> 3. **Live 5-Repo Production Stack Audit (`stack_audits/`):** Forensic line-by-line audit of pinned Dec 2026 commits of **`verl`**, **Hugging Face `TRL`**, **`OpenRLHF`**, **`tinker-cookbook`**, and **`CleanRL`** (`21` targets audited live with `torch_probe` + `ast_loo_gate`: `5 CERTIFIED_EXACT`, `11 SCOPE_BOUNDARY_IDENTIFIED`, `5 IMPLEMENTATION_DRIFT`) + **3 surgical `< 25`-LoC `git apply --check`-verified upstream PRs**.
> 4. **Complete `36/36 PROVEN_LEAN` Living Registry (`registry/`) & `10` Sub-Second Reproducers (`reproducers/`):** **`36/36`** foundational & modern RL papers (`0` queued, `0` partial, `183` verbatim Lean certificate links) + `10` standalone exact `Fraction` reproducers running in `0.68 s` total.
> 5. **Interactive Playground (`web/`), HF Space (`hf_space/`), Watermarked Figures (`figures/`) & Zero-Waste Open-Weight GPU Ablations (`experiments/`):** Zero-backend `Distill`-style 4-widget playground (Node v22 verified bit-for-bit against Lean `ℚ`), 4-layer sandboxed Gradio 5 HF Space, 3 dual-format watermarked `.svg`/`.pdf`/`.png` figures, hermetic private-vs-public exporter (`tools/export_public_release.py`), and a pre-registered shortest-first `Qwen3-4B-Base` GPU harness (`62/62` CPU preflight checks PASS).

---

## 1. The Three-Level Cohomological Hierarchy of RL Policy Updates

Any critic-free group-relative RLVR update over $G$ rollouts induces an expected update $1$-form $\omega(\theta) = \sum_\tau \widetilde{R}(\tau; \theta)\,d_\theta p_\theta(\tau)$ on policy space. FormalRL-Audit classifies RL updates—and exposes a sharp **binary-versus-graded phase transition** explaining why these obstructions stayed invisible on binary math verifiers—along three cohomological levels:

```mermaid
flowchart LR
    W["Expected Update 1-Form w(theta)"] --> T1{"d(w) = 0 ?"}
    T1 -- "Yes" --> L0["Level 0: Exact (w = dU)\nCoherent Scalar Utility\nNo Cycling, Exact Optima\n(LOO, Dr. GRPO, Binary GRPO,\nTHM-E9 Theorem LP, Keyed-SR LOO)"]
    T1 -- "No" --> T2{"w ^ dw = 0 ?"}
    T2 -- "Yes" --> L1["Level 1: Conformally Exact\nLyapunov Factor mu*w = dPhi\nNo Continuous Cycles, Yet\nDescends U & Inverts Optima\n(1-Prompt ALP/DDCA, 1-Prompt Graded DAPO)"]
    T2 -- "No" --> L2["Level 2: Frobenius Non-Integrable\nNO Utility & NO Integrating Factor\nContact Forms & Live Hopf Cycles\n(Graded GRPO forall eps>=0,\nMulti-Prompt ALP/DDCA, BF16-RTN LOO)"]
    L2 --> M["Amplified by Spectral Optimizers\nMuon flips +0.970 SGD to -0.096"]
```

---

## 2. Headline Machine-Checked Obstructions & Zero-Overhead Fixes

Every obstruction below pairs an explicit certification of **where the paper DOES work**, an exact machine-checked witness, and a **zero-extra-rollout exact fix**.

| Paper / Mechanism | Venue & arXiv | Badge & Scope Tag | Exact Obstruction / Witness | Zero-Overhead Exact Fix | Lean 4.36 Certificate |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **Graded GRPO (`std`-norm)** | arXiv `2402.03300` | `CONDITIONALLY_VALID` `SCOPE_BOUNDARY_IDENTIFIED` | **Binary $G \in \{2,3\}$ is exact**, but for **every** 4-level graded reward $R_0 < R_1 < R_2 < R_3$ and **every** $\varepsilon \ge 0$, $\omega_\varepsilon \wedge d\omega_\varepsilon = -2\,\mathrm{Pf}(M_\varepsilon) < 0$ everywhere on $\Delta_3^\circ$ (`-143/210` at $\varepsilon=1/2$; **`-137.90 ‖∇J‖²`** on jackpot bandit). | Drop `std` division (`normalize_std=False`, Dr. GRPO / exact LOO). | `Wave4GRPOContact.W4_2a_UniversalRegularizedGRPOContactTheorem`, `W4_2b_BinaryGRPO2ExactMiracle` |
| **RLOO & Plain BF16-RTN** | ACL 2024 `2402.14740` | `CERTIFIED_LEAN` `SCOPE_BOUNDARY_IDENTIFIED` | Exact in real arithmetic & binary quantization (`W4_1a`), **yet** BF16-RTN (`rn8`) on graded LOO induces curl **`+1/256`** ($R=(0,1,3)$) and **Level-2 Frobenius obstruction `+503637/16777216`** ($R=(0,1,3,7), G=4$). | Keep advantages in FP32 or apply `THM-H10` 16-bit counter-keyed SR (`98,000×` curl cut to FP32 floor). | `Wave4QuantCurl.W4_1c_rn8_FrobeniusNonIntegrable`, `W4_1d_KeyedSRZeroCurl` |
| **ALP & DDCA** *(solve-rate length penalties)* | NeurIPS 2025 / ICLR 2026 `2506.05256`; `2602.02099` | `HEURISTIC_NO_PROOF` `IMPLICIT_GUARANTEE_BROKEN` | Even cleanest LOO unclipped version has $d\omega = -\beta\ell_1\,dJ \wedge d\mathbb{E}[L] \neq 0$ (`-1/27` on `softmax3`). Level-1 on $B=1$ (`cos = -0.9906`), **Level-2 Hopf limit cycle on $B \ge 2$** (**`5.99`** discrete $G=4$ SGD orbits, $\oint = +0.1253$). | **`THM-E9 Theorem LP`** & arbitrary-degree poly `GAP-L1`: restore $(1-\beta\ell_1\bar{L}_{-g})$ (`0` curl, live in Halo V8.0/V8.1). | `HaloUnified.Wave1.Proofs.E9.E9_NonExactOneForm`, `E9_TheoremLP`, `W4_3_PolynomialLengthPrice_GAPL1` |
| **ExGRPO App. D Thm 1** | **ICLR 2026** `2510.02245` | `COUNTEREXAMPLE_REFUTED` `LITERAL_THEOREM_REFUTED` | Literal unbiasedness theorem omits $K-1$ fresh-member coupling via shared $\mu_{\mathcal{G}}/\sigma_{\mathcal{G}}$ and correctness/entropy buffer selection bias; naive IS inflates KernelForge MSE **`4.80×`** at $k=0$. | Decouple fresh LOO baselines from replayed $o^*$ + `THM-E13 budget_gate`. | `HaloUnified.Wave3.Proofs.Q2.Q2_GatedReweightingPotential` |
| **AR3PO Option II** | arXiv `2509.25808` | `CONDITIONALLY_VALID` `SCOPE_BOUNDARY_IDENTIFIED` | **Certified Level-0 exact on binary rewards** ($\Phi(J) = J - \frac{b}{G}(1-J)^G$, $\Phi' \ge 1$), **but reverses strictly downhill on graded rewards**: exact **`-708/125 = -5.664 ‖∇J‖²`** (Lean `< -5 ‖∇J‖²`; `-16.38` on KernelForge). | Restrict Option II to binary rewards or apply `THM-E13 budget_gate` (`0.0%` reversals). | `HaloUnified.Wave3.Proofs.Q2.Q2_GatedReweightingPotential` |
| **Clip-Cov Detachment** | arXiv `2505.22617` | `HEURISTIC_NO_PROOF` `IMPLICIT_GUARANTEE_BROKEN` | *(Paper never claimed `⟨E[U], ∇J⟩ ≥ 0`; KL-Cov vanishes on-policy.)* Batch-covariance token detachment reverses ascent even on binary rewards: exact **`-4183306709/400000000 = -10.4583 ‖∇J‖²`** (Lean `< -10 ‖∇J‖²`) + flat-payoff drift `±6381/320000`. | `THM-E13 budget_gate` (`0.0%` reversals, `min cos = +0.9935`) or exact Rao–Blackwell entropy reg (`R2_3`). | `HaloUnified.Wave3.Proofs.Q2.Q2_CovarianceGateReversal`, `PureMathWave5.R2.R2_3_EntropyRegularizedFderiv` |
| **CISPO / TIS / MIS** | arXiv `2506.13585`, `2512.23075` | `CONDITIONALLY_VALID` / `HEURISTIC_NO_PROOF` | Sharp two-branch **Scarf (1958) / Lo (1987)** truncation frontier $B(c, V)$; **no** population log-variance cap and **no** finite-$N$ draw test can uniformly certify mass loss (`0.90 ≥ 0.80` evasion at $N=32$). | Fix precision mismatch at source (`M8-Fast` + `THM-H10` cuts live KL `2.81×`) + monitor $B(c, V)$. | `HaloUnified.Wave3.Proofs.Q2.Q2_TruncationFrontierAndGuardImpossibility` |
| **TEMPO & TreePO** | **ACL Findings 2026** `2509.18314`; **ICML 2026** `2508.17445` | `HEURISTIC_NO_PROOF` `IMPLICIT_GUARANTEE_BROKEN` | Inclusive subtree means attenuate branches by $w_G(\pi) = 1 - \frac{1-(1-\pi)^G}{G\pi} \le \frac{G-1}{2}\pi \to 0$ and **flip shared-parameter gradient signs**. Surprisal shaping has universal curl $\alpha(dH \wedge dJ) \neq 0$ and reverses for **every $\alpha > 0$** at $K \ge 3$. | Exclusive LOO-sibling subtree baseline (`weight = 1` identically) + exact `R2_3` entropy reg. | `Wave5THME2.E2_1_SharedParamSignFlip`, `E2_1_LOOSubtreeMeanUnbiased`, `PureMathWave5.R2.R2_2_NegLogProbG2UnboundedBelowK3` |
| **BPO Thm 4.1 & RTMC §3** *(+ `BLUP(k)`)* | arXiv `2607.14171`; `2604.11037` | `COUNTEREXAMPLE_REFUTED` `LITERAL_THEOREM_REFUTED` | **BPO Thm 4.3 IS valid for scalar advantage variance**, not gradient MSE. Our `THM-E11` `BLUP(k)` proves $\forall G \ge 3, \forall k \ge 0$ gradient-MSE impossibility (`+50%` at $k=0$), and `Q3.3` (`-1/54`) exposes future-branch leakage breaking BPO Thm 4.1 (`cos = -0.23`) & RTMC §3 self-inclusion. | Causal prefix-predictable forking + LOO Bühlmann–GLS + `THM-E14` energy guard (`90–92%` excess cut). | `HaloUnified.Wave3.Proofs.Q3.Q3_UniformShrinkageImpossibility`, `Q3_RadixFutureLeakageBias` |
| **Fair Cast & NVIDIA SR** *(vs off-grid FP4+LoRA)* | arXiv `2610.41073`; `2611.13545` | `CONDITIONALLY_VALID` / `CERTIFIED_LEAN` | **Fair Cast certified `256/256` on-grid** (`Q1.2` clause 1; minor §3 $k=128$ binade edge $h_- = u/4 = 2^{-9}|w|$). Off-grid FP4+LoRA (`THM-C2`, *not* Fair Cast!) flips at `42/128` BF16 scales (`Q1`). Stateful SR diverges on `18.7–37.5%` of TP shards. | `M8-Fast` FP32 `down_proj` (`+27 MiB`) + `THM-H10` 16-bit persistent-row-ID keyed SR (`0/7.08M` TP diffs, `7.36×` faster CPU). | `HaloUnified.Wave3.Proofs.Q1.Q1_VoronoiMidpointTieFlip`, `Wave4QuantCurl.W4_1d_THM_H10_SRUnbiased` |
| **Wave 6–9 Full 34-Year RL Canon** *(Tier 1 Classics: REINFORCE, Nota–Thomas, NPG, TRPO, GAE, PPO, SAC, V-trace; Tier 2 RLHF: InstructGPT/BT, DPO+Razin, IPO, KTO, SimPO, ORPO, Nash-MD; Tier 3–4 Finish: Dr. GRPO, DAPO, GSPO, REINFORCE++/VAPO, Zeng ICML 2026, EBPO)* | `1992–2026` (`36/36 PROVEN_LEAN`) | **`PROVEN_LEAN`** *(124 new Wave 6–9 Lean certs)* | Score-energy JS outlier breakdown (`>5×`); DAPO log-odds reversal & `+1/4` denom curl; GSPO `E[ρ^{1/L}]<1` (`4/5`) & `(1+ε)^L`; REINFORCE++ binary exact vs heterogeneous scale universal curl; KTO detached-`z_ref` curl vs class collapse; SimPO `Z` non-cancellation; ORPO `P⁻`/near-tie blowup; DPO `p=1` collapse & Razin unit-norm `-56/5625` displacement; Nash-MD unique saddle vs replicator curl & conserved `xyz`; TRPO mean-KL drop (`-1/50`); PPO 2-state drop (`L_CLIP=+1/5, ΔJ=-3/10`); GAE timeout & `λ<2/3` reversal; V-trace Scarf mass-loss link (`-1/12` bias). | Exact certified fixes & sharp scope boundaries in all `36/36` Registry Cards + `reproducers/07..10`. | `PureMathWave6..9.*` (`W6_1..W9_7`, `24/24` `leanchecker` EXIT `0`) |

---

## 3. Repository Architecture

```text
formalrl-audit/
├── lean/                  # 410 Lean 4.36 theorems (0 sorry, 3 standard axioms, 96/96 C++ leanchecker PASS)
│   ├── HaloUnified/       # Waves 1–9 (36/36 foundational & modern RL papers) + Audit/{CheckSpecs,AxiomCheck}.lean
│   ├── certificates.json  # Machine-generated SHA-256 & axiom registry (schema 3.3.0, 410 certs)
│   └── scripts/verify_all.sh
├── rl_audit/              # Zero-dep pre-flight CLI + optional PyTorch autograd probe & pytest11 plugin
│   ├── cli.py             # `rl-audit {check, presets, repro, registry}`
│   ├── curl_probe.py      # Exact d(omega), Frobenius omega ^ d(omega), B=2 multi-prompt & jackpot probes
│   ├── torch_probe.py     # ~24ms PyTorch torch.func.jacrev probe (advantage, loss, preference, verl/TRL adapters)
│   ├── pytest_plugin.py   # Zero-dep pytest11 plugin (`rl_audit_probe` fixture & `@pytest.mark.rl_exact_gradient`)
│   ├── ast_loo_gate.py    # Pure-stdlib Python AST taint checker (self-inclusion, total-minus-self, round() curl)
│   ├── quant_voronoi.py   # BF16-RTN curl, k=128 binade edge, 42-tie E2M1+LoRA Voronoi checker
│   ├── recipe_contracts.py# Typed YAML/JSON training recipe safety laws
│   └── fixes.py           # Certified drop-in Python implementations (THM-E9 Theorem LP, THM-H10 keyed SR, E13/E14)
├── stack_audits/          # Live forensic audit of pinned Dec 2026 verl, TRL, OpenRLHF, tinker-cookbook & CleanRL
│   ├── STACK_AUDIT_REPORT.md # 21 live-probed targets (5 CERTIFIED_EXACT, 11 SCOPE_BOUNDARY, 5 IMPLEMENTATION_DRIFT)
│   ├── findings.json      # Schema-validated live torch_probe + AST results + pinned_commits.json
│   └── pr_drafts/         # 3 surgical <25-LoC `git apply --check`-verified upstream PR diffs (TRL, verl, OpenRLHF)
├── reproducers/           # 10 standalone sub-second exact rational/numeric reproducers (`01_`..`10_`, 0.68s total)
├── registry/              # Complete 36/36 PROVEN_LEAN Living Paper Registry (`0` queued, `0` partial, 183 cert refs)
├── web/                   # Zero-backend Distill-style 4-widget interactive playground (Node v22 verified vs Lean Q)
├── hf_space/              # 4-layer sandboxed Gradio 5 Hugging Face Space (`app.py`, `sandbox.py`)
├── figures/               # Watermarked dual-format ICML PDF/SVG & web SVG/PNG publication figures (`generate_figures.py`)
├── experiments/           # Pre-registered, shortest-first, zero-waste open-weight Qwen3-4B GPU ablation harness
├── tools/                 # Fail-closed pure-math sanitizer + hermetic private-vs-public exporter (`export_public_release.py`)
├── formal_spine/          # Compositional verification spine (halo_contracts, Z3 Tile-SSA 0.00% FPR, lane_a_proto)
├── math_vault/            # Private master math vault (111 problems, 57 manuscripts P1–P7, 125 KILL-*.md refutations)
├── evidence/              # Primary-source audit dossiers, novelty/prior-art audits, 26.4B GPU proof-of-impact, launch guide
├── papers/                # Camera-ready Flagship Paper P6 (PAPER_P6_RLVR_CALCULUS.{tex,md}, references.bib)
├── tests/                 # Automated pytest suite (CLI, torch_probe, pytest11, stack_audits, web/export, ablations, registry)
├── .github/workflows/     # python-ci.yml (zero-dep + [torch] matrix) & lean-ci.yml (410/410 + leanchecker)
└── GOVERNANCE.md          # 5 Governance Rules, 4-Tier Finding Taxonomy, 14-Day CVD Template & Self-Errata Log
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

# 5. Validate the 36/36 Registry (schema, Governance invariants, 183 Lean certs & reproducer paths)
python3 registry/validate_registry.py --require-reproducers

# 6. Run the full test suite (CLI, PyTorch torch_probe, pytest11, 5-repo stack_audits, web/export, ablation scaffold)
pytest -v
```

### Verify All 410 Lean 4.36 Theorems (Zero `sorry`, Standard Axioms Only)
```bash
cd lean
lake exe cache get          # pull prebuilt Mathlib v4.36.0 oleans (skips Mathlib rebuild)
./scripts/verify_all.sh     # runs lake build, forbidden-token hygiene grep, 410/410 axiom/spec audit & C++ leanchecker
```

---

## 5. Empirical Proof of Impact on Live `26.4B` Hardware (Halo Research)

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
- **Zero attribution conflation:** `ExGRPO` App. D Thm 1, `BPO` Thm 4.1, `RTMC` §3, and `EBPO` Thm 3.2 carry `LITERAL_THEOREM_REFUTED`. `ALP`, `DDCA`, and `Clip-Cov` carry `HEURISTIC_NO_PROOF` + `IMPLICIT_GUARANTEE_BROKEN` (*Clip-Cov never claimed `⟨E[U], ∇J⟩ ≥ 0`*). `GRPO`, `AR3PO`, `Fair Cast`, `BPO Thm 4.3`, `DPO`, and `Zeng JS-RLVR` carry `CONDITIONALLY_VALID` + `SCOPE_BOUNDARY_IDENTIFIED` with explicit praise for where they hold (`Q1`'s 42-tie FP4+LoRA refutes off-grid `THM-C2`, *not* Fair Cast on-grid; `BLUP(k)` is our own `THM-E11` credibility family).
- **Our own Lean-caught self-errata (full log in [GOVERNANCE.md](GOVERNANCE.md#5-self-errata-transparency-log-leading-by-example)):**
  - Lean caught a **`+2.47%` (`+u²`) omission** in our own `THM-A1 §8.6` manuscript (`k* = 22 → 21`, recorded in `lean/certificates.json`).
  - Blinded air-gapped **Fable 5.2** formally refuted our own `P3_Thm2_ChainBound_Spec` at `(B=2, Δ=3)` for omitting `Δ < 1`.
  - Our own `Q3_RadixFutureLeakageBias` (`-1/54`) first caught our own structural-$k$ paraphrase (`KILL-E11-structural-k`) before illuminating the identical leakage mechanism in BPO Thm 4.1 / TreeRL.
  - Our own code-bridge audit caught **`9` real bugs** in our own Halo stack (including `r3_sspo_switcher.py`'s `0.0575` curl bug and `propagator.py`'s `67.7%` RMS underestimate).

---

## 7. Governance, Disclosure & Citation

See **[GOVERNANCE.md](GOVERNANCE.md)** for our Five Governance Rules, 2-Axis Epistemic Grading System, 14-Day Coordinated Author Disclosure (CVD) template, and Red-Team Merge Gate.

If you use **FormalRL-Audit**, `rl-audit`, the `FormalRL-Audit-35` registry, or the Lean 4.36 verification library, please cite [`CITATION.cff`](CITATION.cff):

```bibtex
@software{bektursun2026formalrlaudit,
  author       = {Bektursun, Abay},
  title        = {{FormalRL-Audit}: Machine-Checked {Lean 4} Verification, Pre-Flight {CI} Linting, and Living Registry for Reinforcement Learning Theory},
  year         = {2026},
  month        = dec,
  version      = {0.2.0},
  license      = {Apache-2.0},
  url          = {https://github.com/abaybektursun/formalrl-audit}
}
```

Licensed under the **Apache License 2.0** — see [LICENSE](LICENSE).
