# FormalRL-Audit

**Verified Foundations, Exact Scope Boundaries, and Drop-In Improvements for Reinforcement Learning**

> **What is FormalRL-Audit (`v0.7.0`)?**  
> **FormalRL-Audit** is a cooperative formal-verification and diagnostics project built to help RL researchers, authors, and open-source maintainers strengthen both theory and deployed post-training stacks. We lead with **positive companion theorems**—certifying exactly where modern RL algorithms (`GRPO`, `DAPO`, `GSPO`, `REINFORCE++`, `ExGRPO`, `AR3PO`, `TRPO`, `CQL`, `Retrace`, `C51`, `KTO`, `ALP`/`DDCA`, `BPO`/`EBPO`, and `BF16`/`FP4` kernels) hold—paired with exact scope boundaries and verified drop-in improvements.
>
> **Working with Authors (Private-First Policy):** New companion notes and scope clarifications are shared privately with paper authors and library maintainers before public publication, offering collaborative options including co-signed Author Notes, arXiv revision acknowledgments, or upstream PRs.
>
> Across **34 years of Reinforcement Learning (1992–2026)**, the repository provides:
> 1. **Machine-Checked Lean 4.36 Library ([`lean/`](lean/)):** **`432` curated certificates** (`229` RL/RLVR theory + `203` numerics/systems) out of **`1,689` Lean 4.36 declarations** across Waves 1–10 (`49` frozen-spec theorems in Waves 1–3; **`146` certificates across `28` Waves 6–10 modules** re-checked by `leanchecker`), plus **`6` minimal, self-contained `lake comparator` challenge/solution pairs** (`lean/ComparatorChallenges/`, each 35–80 lines of pure `import Mathlib` pairing an exact witness with its positive companion theorem), with `0 sorry`, `0 native_decide`, and standard axioms `{propext, Classical.choice, Quot.sound}` only.
> 2. **Differential-Form & PyTorch Autograd Probing ([`rl_audit/`](rl_audit/)):** Zero-dependency Python CLI (`rl-audit`) + optional **`rl_audit.torch_probe`** (`torch.func.jacrev` exact curl, Frobenius $\omega \wedge d\omega$, and BF16 probing) plus drop-in verified fixes (`THM-E9 Theorem LP`, `THM-H10` keyed stochastic rounding, `THM-E13` budget gate). *(Note: JSON/Python schema keys such as `cohomological_level` are preserved for backward compatibility while prose uses standard Darboux / Pfaffian integrability terminology.)*
> 3. **5-Repo Open-Source RL Compatibility & Precision Reference ([`stack_audits/`](stack_audits/)):** Line-by-line reference across pinned Dec 2026 commits of **`verl`**, **Hugging Face `TRL`**, **`OpenRLHF`**, **`tinker-cookbook`**, and **`CleanRL`** (`21` targets probed: `5` exact matches, `11` scope-boundary refinements, `5` precision or semantic refinements).
> 4. **36-Paper Formal Verification Index ([`registry/`](registry/)) & `10` Sub-Second Reproducers ([`reproducers/`](reproducers/)):** **`36` papers verified in Lean 4.36** (**`7 CERTIFIED_LEAN`**, **`21 CONDITIONALLY_VALID`**, **`8 HEURISTIC_NO_PROOF`**, `0` queued, `204` verbatim Lean certificate links, cooperative outreach tracking) + `10` standalone exact `Fraction` reproducers running in `~0.68 s` total.
> 5. **Manuscripts ([`papers/`](papers/)), Errata ([`ERRATA.md`](ERRATA.md)), Cooperative Empirical Evidence ([`experiments/`](experiments/)), Interactive Explorer ([`web/`](web/)) & Figures ([`figures/`](figures/)):** Two standalone arXiv-ready manuscripts, a transparent scientific changelog, in-repo `Qwen/Qwen3-4B-Base` autograd probes ([`RESULTS_QWEN3_4B.md`](experiments/open_weight_ablations/RESULTS_QWEN3_4B.md)), our full Tier-1 **Cooperative Empirical Suite** across live `Qwen2.5-1.5B-Instruct` RLVR, JAX `mctx + pgx` Connect4/9×9 Go, neural CQL/IMPALA/DDPG/U-GAE, and Stage-0 SPPO/ExGRPO/KTO ([`RESULTS_TIER1_SUMMARY.md`](experiments/cooperative_empirical/RESULTS_TIER1_SUMMARY.md)), a zero-backend 4-widget math explorer, and dual-format publication figures.

---

## Manuscripts & Scientific Errata

| Artifact | Title / Scope | PDF & Source |
| :--- | :--- | :--- |
| **Manuscript 1** | **Graded and Length-Normalized GRPO Are Not Rescaled Gradients** — Binary exactness ($G \ge 2$, formalizing Davis & Recht), $m=3$ global integrating factor, $m \ge 4$ Frobenius contact obstruction ($G=2$ all $\varepsilon \ge 0$, Bessel $G \in \{3,4\}$, with explicit $O(1/G)$ large-$G$ helicity decay caveat), non-decaying binary $1/\|o_i\|$ Frobenius contact ($\omega \wedge d\omega = Q_G(p)^2\,dp \wedge dA \wedge dC$) for GRPO Eq. (3) & on-policy GSPO Eq. (10), diagonal-SPD optimizer-split / Hopf D-instability consequence, neural submersion pullback, and `Qwen3-4B-Base` `lm_head.weight` probes. | [`papers/graded_grpo_contact.pdf`](papers/graded_grpo_contact.pdf) · [`graded_grpo_contact.tex`](papers/graded_grpo_contact.tex) · [`arxiv_graded_grpo_contact.tar.gz`](papers/arxiv_graded_grpo_contact.tar.gz) |
| **Manuscript 2** | **A Counterexample to the Unbiasedness of Mixed-Group Importance-Weighted Replay** — Exact mixed-group bias identity (`W10_4 M4_1`), $K=2$ graded $\sigma$-normalized sign-reversal scope boundary for ExGRPO's App. D.2 Remark (`M4_2`, $+8061/12500000$ vs. $-15261/156250000$, with explicit $K=3/K=8$ and $\varepsilon$ thresholds while confirming conditional Theorem 1 holds), exact binary potential $\Phi(P)$ vs. graded filtered non-collinearity (`M4_3`/`M4_4`) and graded filtered reversal ($R=(0,203,309)$), plus unfiltered decoupled-peer restoration (`M4_5`) with candid filtered no-op & IS variance caveats. | [`papers/exgrpo_counterexample_note.pdf`](papers/exgrpo_counterexample_note.pdf) · [`exgrpo_counterexample_note.tex`](papers/exgrpo_counterexample_note.tex) · [`arxiv_exgrpo_counterexample_note.tar.gz`](papers/arxiv_exgrpo_counterexample_note.tar.gz) |
| **Errata Log** | **Transparent Scientific Changelog (`v0.7.0`)** — Logs cooperative `v0.7.0` framing and Panel-caught self-corrections (ExGRPO card/binary potential/filtered decoupling scope, Paper 1 & Paper 2 precision refinements, 6 paired Lean `lake comparator` specs) alongside earlier `v0.6.0` and Lean-caught self-errata. | [`ERRATA.md`](ERRATA.md) |
| **Extended Draft** | **Working Technical Report (`P6`)** — Broader unified RLVR differential-form calculus draft covering Waves 1–5 (`THM-E9`, `W4.1`–`W4.3`, `THM-E2`/`E3`/`E11`/`H10`). | [`papers/PAPER_P6_RLVR_CALCULUS.tex`](papers/PAPER_P6_RLVR_CALCULUS.tex) · [`PAPER_P6_RLVR_CALCULUS.md`](papers/PAPER_P6_RLVR_CALCULUS.md) |

---

## 1. The Three-Level Darboux / Pfaffian Integrability Hierarchy

Any critic-free group-relative RLVR update over $G$ rollouts induces an expected update $1$-form $\omega(\theta) = \sum_\tau \widetilde{R}(\tau; \theta)\,d_\theta p_\theta(\tau)$ on policy space. By the classical **Darboux / Pfaffian** (Frobenius) classification of differential $1$-forms, RL updates split into three integrability regimes—revealing a sharp boundary across reward granularity and length normalization:

```mermaid
flowchart LR
    W["Expected Update 1-Form w(theta)"] --> T1{"d(w) = 0 ?"}
    T1 -- "Yes" --> L0["Level 0: Exact (w = dU)\nScalar Utility Potential\nNo Cycling, Exact Optima\n(LOO, Fixed-G Dr. GRPO, Length-Free Binary GRPO forall G>=2,\nTHM-E9 Theorem LP, Keyed-SR LOO)"]
    T1 -- "No" --> T2{"w ^ dw = 0 ?"}
    T2 -- "Yes" --> L1["Level 1: Conformally Exact\nIntegrating Factor mu*w = dPhi\nNo Continuous Cycles, Yet\nCan Descend U & Shift Optima\n(m=3 G=2 Graded GRPO, 1-Prompt ALP/DDCA,\nLiteral Joint Dynamic Sampling DAPO)"]
    T2 -- "No" --> L2["Level 2: Frobenius Non-Integrable\nNo Potential & No Integrating Factor\nContact Structure (w ^ dw != 0)\n(m>=4 Graded GRPO G=2..4, Binary 1/|o_i| GRPO/GSPO,\nToken-Level DAPO, REINFORCE++-Baseline & Token Whitening,\nMulti-Prompt ALP forall beta>0, BF16-RTN LOO)"]
    L2 --> M["Amplified by Spectral Preconditioners\nMuon flips +0.970 SGD to -0.096 (Python witness)"]
```

---

## 2. Verified Scope Boundaries, Positive Companions & Drop-In Improvements

Every entry leads with **where the method holds (or its positive companion theorem)**, followed by the exact scope boundary or witness and a **drop-in improvement**. We strictly distinguish **Lean-proved theorems** (every declaration in the rightmost column, verified with `0 sorry` and standard axioms) from **Python-numeric / symbolic witnesses** (labeled explicitly below).

| Paper / Mechanism | Venue & arXiv | Status & Scope | Where It Holds & Exact Scope Boundary / Witness | Drop-In Improvement | Lean 4.36 Certificate |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **6 Paired `lake comparator` Specs** *(TRPO, CQL, Retrace, C51, KTO, Overlong Masking)* | `lean/ComparatorChallenges/` (`v0.7.0`) | `CERTIFIED_LEAN` *(Standalone Mathlib)* | **Minimal 35–80 line `import Mathlib` challenge/solution pairs** formalizing both classic positive companions (TRPO sharp constant `4` + Alg. 1 survival, CQL linear-MDP aggregate bound when $\mathbf{1} \in \mathrm{span}(\Phi)$, Retrace common-effective-step lemma, C51 $W_p^p$ mixture-convexity repair, KTO universal $q^* > 1/2$ proof, Overlong masking potential chain) and their exact printed witnesses. | Independent 2-minute human spec review + `lake comparator --paranoid` multi-kernel check. | `ComparatorChallenges.{TRPO,CQL,Retrace,C51,KTO,OverlongMasking}` |
| **Neural Submersion Pullback** *(Wave 10 Meta-Theorem)* | FormalRL-Audit `W10_1` | `CERTIFIED_LEAN` *(Meta-Theorem)* | **Lean-proved:** Banach-space naturality $d(\phi^*\omega)=\phi^*(d\omega)$ and $(\phi^*\omega)\wedge d(\phi^*\omega)=\phi^*(\omega\wedge d\omega)$ transfers simplex curl & Frobenius obstructions through `expSimplex` and any surjective $C^2$ submersion $D\phi$ into unconstrained logit & neural parameter space, ruling out local $C^2$ potentials & $C^1$ integrating factors. | Enforce Level-0 exactness in policy space prior to neural parameterization (`rl-audit check`). | `PureMathWave10.M1.M1_1..M1_6` (`M1_4_SubmersionTransfersNoIntegratingFactor`, `M1_6_ExpSimplexTransfersFrobeniusObstruction`) |
| **GRPO (`std`-norm & `1/\|o_i\|`)** | arXiv `2402.03300` | `CONDITIONALLY_VALID` `SCOPE_BOUNDARY_IDENTIFIED` | **Where it holds (Lean-proved):** Single-prompt length-free binary GRPO is `L0_EXACT` for **all $G \ge 2$** (population & Bessel `torch.std`, all $\varepsilon \ge 0$, `W10_2 M2_1`, certifying Davis & Recht `2510.13651`), and $m=3, G=2$ admits an explicit global positive integrating factor (Level 1). **Scope boundary:** Graded $m \ge 4$ is Level-2 Frobenius non-integrable at $G = 2$ (`W4_2a`, all $\varepsilon \ge 0$, `-143/210` at $\varepsilon=1/2$) and Bessel $G \in \{3, 4\}$ (`W10_2 M2_2..M2_6`), decaying at $O(1/G)$ toward $\sigma_p^{-1}dJ$; whereas literal Eq. (3) `1/\|o_i\|` induces non-decaying binary contact $\omega \wedge d\omega = Q_G(p)^2\,dp \wedge dA \wedge dC$ (`-1/3` at $G=2$, `-25/18` as $G \to \infty$, symbolic/numeric). *(Python-numeric: `-137.90 ‖∇J‖²` on $G=4$ jackpot bandit; Muon flip `+0.970 → -0.096`.)* | Use constant response-length normalizer (Dr. GRPO) and drop `std` division on graded rewards (`normalize_std=False` / exact LOO). | `PureMathWave10.M2.M2_1..M2_6`, `M1.M1_6`, `Wave4GRPOContact.W4_2a_UniversalRegularizedGRPOContactTheorem`, `W4_2c_UniversalSymmetricRLVRExactness` |
| **RLOO & Plain BF16-RTN** | ACL 2024 `2402.14740` | `CERTIFIED_LEAN` `SCOPE_BOUNDARY_IDENTIFIED` | **Where it holds (Lean-proved):** Globally `L0_EXACT` in real arithmetic & binary quantization (`W4_1a`). **Scope boundary:** Plain BF16-RTN (`rn8`) on graded LOO injects curl **`+1/256`** ($R=(0,1,3)$) and Level-2 Frobenius **`+503637/16777216`** ($R=(0,1,3,7), G=4$). | Keep advantages in FP32 or apply `THM-H10` 16-bit counter-keyed SR *(Python-numeric witness: `98,000×` curl cut to FP32 floor)*. | `Wave4QuantCurl.W4_1c_rn8_FrobeniusNonIntegrable`, `W4_1d_KeyedSRZeroCurl` |
| **ALP & DDCA** *(solve-rate length penalties)* | **NeurIPS 2025 Workshop on Efficient Reasoning (Spotlight)** `2506.05256`; `2602.02099` | `HEURISTIC_NO_PROOF` `IMPLICIT_GUARANTEE_BROKEN` | **Scope boundary (Lean-proved):** Even unclipped LOO has $B=1$ curl $d\omega = -\beta\ell_1\,dJ \wedge d\mathbb{E}[L] \neq 0$ (`-1/27` on `softmax3`, `E9`), and on **$B = 2$ shared-parameter prompts** has universal Level-2 Frobenius **$\omega_{\text{naive}} \wedge d\omega_{\text{naive}} = \beta(2\beta+1)/972 > 0$ for every $\beta > 0$** (`W10_3 M3_1..M3_3`), whereas `Theorem LP` is globally exact (`M3_4`). *(Python-numeric witnesses: $B=1$ `cos = -0.9906`; $B=3$ naive ALP Hopf limit cycle **`5.99`** discrete $G=4$ SGD orbits, $\oint = +0.1253$.)* | **`THM-E9 Theorem LP`** & arbitrary-degree poly `GAP-L1`: restore $(1-\beta\ell_1\bar{L}_{-g})$ (`0` curl globally). | `PureMathWave10.M3.M3_1..M3_4`, `M1.M1_4`, `HaloUnified.Wave1.Proofs.E9.E9_NonExactOneForm`, `E9_TheoremLP`, `W4_3_PolynomialLengthPrice_GAPL1` |
| **ExGRPO App. D.2 Remark** | **ICLR 2026** `2510.02245` | `CONDITIONALLY_VALID` `SCOPE_BOUNDARY_IDENTIFIED` `REMARK_OVERSCOPED` | **Where it holds (Lean-proved `W10_4`):** Appendix D.2 **Theorem 1** holds literally as stated, and on ExGRPO's native **binary rewards** $R \in \{0,1\}$, no per-prompt sign reversal occurs for any $K \ge 2$: ExGRPO's mean-centered positive-reward filtered update equals $\nabla \Phi(P)$ for $\Phi(P) = \frac{P}{4} + \frac{2P-P^2}{8Q_+}$ (`L0_EXACT`, preserving the exact maximizer, `M4_3`), with policy shaping keeping scaling bounded. **Scope boundary:** The App. D.2 Remark is overscoped for combined mixed-group Eq. (11) under $\sigma$-normalization on graded rewards at $K = 2$ (`M4_1`/`M4_2`, $+8061/12500000$ vs. $-15261/156250000$, flipping back to $+2.23\times 10^{-4}$ at $K=3$ and keeping 94% ascent at $K=8$); on graded rewards, filtered mean-centering breaks collinearity (`det = -3/500`, `M4_4`) and can also reverse at $K=2$ ($R=(0,203,309)$: $-211269/20000$ vs. $+128281/10000$, symbolic). | Unfiltered $\sigma$-norm replay: decoupled peer baselines (`M4_5`). Filtered replay (where naive decoupling is a no-op and raw IS inflates variance): **`SQ-ExGRPO-Clip`** ($\hat Q_+ = k/M$ stratified calibration + ratio clipping / `THM-E13 budget_gate`). | `PureMathWave10.M4.M4_1..M4_5` |
| **AR3PO Option II** | arXiv `2509.25808` | `CONDITIONALLY_VALID` `SCOPE_BOUNDARY_IDENTIFIED` | **Lean-proved:** Certified Level-0 exact on binary rewards ($\Phi(J) = J - \frac{b}{G}(1-J)^G$, $\Phi' \ge 1$), **but reverses strictly downhill on graded rewards**: exact **`-708/125 = -5.664 ‖∇J‖²`** (`< -5 ‖∇J‖²`). *(Python-numeric witness: `-16.38` on KernelForge.)* | Restrict Option II to binary rewards or apply `THM-E13 budget_gate` (`0.0%` reversals). | `HaloUnified.Wave3.Proofs.Q2.Q2_GatedReweightingPotential` |
| **Clip-Cov Detachment** | arXiv `2505.22617` | `HEURISTIC_NO_PROOF` `IMPLICIT_GUARANTEE_BROKEN` | *(Paper never claimed `⟨E[U], ∇J⟩ ≥ 0`; KL-Cov vanishes on-policy.)* **Lean-proved:** Batch-covariance token detachment reverses ascent even on binary rewards: exact **`-4183306709/400000000 = -10.4583 ‖∇J‖²`** (`< -10 ‖∇J‖²`) + flat-payoff drift `±6381/320000`. | `THM-E13 budget_gate` (`0.0%` reversals, `min cos = +0.9935`) or exact Rao–Blackwell entropy reg (`R2_3`). | `HaloUnified.Wave3.Proofs.Q2.Q2_CovarianceGateReversal`, `PureMathWave5.R2.R2_3_EntropyRegularizedFderiv` |
| **CISPO / TIS / MIS** | arXiv `2506.13585`, `2512.23075` | `CONDITIONALLY_VALID` / `HEURISTIC_NO_PROOF` | **Lean-proved:** Sharp two-branch **Scarf (1958) / Lo (1987)** truncation frontier $B(c, V)$; **no** population log-variance cap and **no** finite-$N$ draw test can uniformly certify mass loss (`0.90 ≥ 0.80` evasion at $N=32$). | Fix precision mismatch at source (`M8-Fast` + `THM-H10`) + monitor $B(c, V)$. | `HaloUnified.Wave3.Proofs.Q2.Q2_TruncationFrontierAndGuardImpossibility` |
| **TEMPO & TreePO** | **ACL Findings 2026** `2509.18314`; **ICML 2026** `2508.17445` | `HEURISTIC_NO_PROOF` `IMPLICIT_GUARANTEE_BROKEN` | **Lean-proved:** Inclusive subtree means attenuate branches by $w_G(\pi) = 1 - \frac{1-(1-\pi)^G}{G\pi} \le \frac{G-1}{2}\pi \to 0$ and **flip shared-parameter gradient signs**. Surprisal shaping has universal curl $\alpha(dH \wedge dJ) \neq 0$ and reverses for **every $\alpha > 0$** at $K \ge 3$. | Exclusive LOO-sibling subtree baseline (`weight = 1` identically) + exact `R2_3` entropy reg. | `Wave5THME2.E2_1_SharedParamSignFlip`, `E2_1_LOOSubtreeMeanUnbiased`, `PureMathWave5.R2.R2_2_NegLogProbG2UnboundedBelowK3` |
| **BPO Thm 4.1 & RTMC §3** *(+ `BLUP(k)`)* | arXiv `2607.14171`; `2604.11037` | **BPO:** `CONDITIONALLY_VALID` (`IMPLEMENTATION_DRIFT`, `SCOPE_BOUNDARY_IDENTIFIED`); **RTMC:** `HEURISTIC_NO_PROOF` (`IMPLICIT_GUARANTEE_BROKEN`) | **Lean-proved:** BPO Thm 4.1 holds for prefix-predictable i.i.d. siblings (`Q3.3` clause 1, `W7_5.M5_1`) & BPO Thm 4.3 holds for scalar advantage variance (not gradient MSE: `BLUP(k)` proves $\forall G \ge 3, \forall k \ge 0$ gradient-MSE excess, `+50%` at $k=0$). BPO's retrospective top-$M$ backbone entropy forking breaks Thm 4.1 as implemented (`W7_5.M5_3` exact `-7/4` vs `+1` reversal + `Q3.3` `-1/54`; *(Python-numeric witness: `cos = -0.23`)*), and RTMC §3 Eq. 11 self-inclusive smoothing breaks its prose unbiasedness description (`E2_1`). | Causal prefix-predictable forking (`W7_5.M5_1/M5_4`) + exclusive LOO Bühlmann–GLS + `THM-E14` energy guard (`90–92%` excess cut). | `HaloUnified.Wave3.Proofs.Q3.Q3_UniformShrinkageImpossibility`, `Q3_RadixFutureLeakageBias`, `PureMathWave7.M5.M5_1..M5_4` |
| **Fair Cast & NVIDIA SR** *(vs off-grid FP4+LoRA)* | arXiv `2610.41073`; `2611.13545` | `CONDITIONALLY_VALID` / `CERTIFIED_LEAN` | **Lean-proved:** **Fair Cast certified `256/256` on-grid** (`Q1.2` clause 1; minor §3 $k=128$ binade edge $h_- = u/4 = 2^{-9}\|w\|$). Off-grid FP4+LoRA (`THM-C2`, *not* Fair Cast) flips at `42/128` BF16 scales (`Q1`). *(Python-numeric witness: stateful SR diverges on `18.7–37.5%` of TP shards.)* | `M8-Fast` FP32 `down_proj` (`+27 MiB`) + `THM-H10` 16-bit persistent-row-ID keyed SR (`0/7.08M` TP diffs, `7.36×` faster CPU). | `HaloUnified.Wave3.Proofs.Q1.Q1_VoronoiMidpointTieFlip`, `Wave4QuantCurl.W4_1d_THM_H10_SRUnbiased` |
| **Wave 6–10 Full 34-Year RL Canon** *(Tier 1 Classics: REINFORCE, Nota–Thomas, NPG, TRPO, GAE, PPO, SAC, V-trace; Tier 2 RLHF: InstructGPT/BT, DPO+Razin, IPO, KTO, SimPO, ORPO, Nash-MD; Tier 3–4: Dr. GRPO, DAPO, GSPO, REINFORCE++/VAPO, Zeng ICML 2026, EBPO, + Wave 10)* | `1992–2026` (`36` papers audited in Lean 4.36) | `7 CERTIFIED_LEAN`, `21 CONDITIONALLY_VALID`, `8 HEURISTIC_NO_PROOF` *(146 Wave 6–10 Lean certs)* | **Lean-proved & Wave-1 calibrated:** **DAPO (`W6_2`):** per-prompt length-free binary Dynamic Sampling is closed ($d\omega=0$) but disagrees with $\sum p_x$ (`M2_2`); literal joint DS is Level-1 with integrating factor $Z$; shared length denom has curl `+1/4` (`M2_3`); literal token-level `1/\sum \|o_i\|` is Level-2 Frobenius on binary rewards (`2/15` at $G=2$, persisting at $G=16$). **GSPO (`W6_3`):** on-policy $\nabla\log s_i = \frac{1}{\|y_i\|}\nabla\log\pi_\theta$ shares GRPO's binary `1/\|y_i\|` Level-2 Frobenius obstruction, plus off-policy Jensen deficit (`4/5 < 1`) & `(1+\varepsilon)^L` leak. **REINFORCE++ (`W7_2`):** length-free equal-length per-sample binary whitening has `0` curl (`M2_1`), whereas heterogeneous scales (`M2_2..M2_4`), deployed `OpenRLHF`/`verl` variable-length token whitening, and `REINFORCE++-Baseline` break exactness into Level-2 Frobenius non-integrability. Plus EBPO/Zeng score-energy outlier breakdown (`>5×`), KTO detached-`z_ref` curl, SimPO `Z` non-cancellation, ORPO `P⁻` blowup, DPO `p=1` collapse & Razin `-56/5625`, Nash-MD saddle vs replicator curl, TRPO mean-KL drop (`-1/50`), PPO 2-state drop (`-3/10`), GAE timeout & `λ<2/3` reversal, and V-trace Scarf mass-loss link (`-1/12`). | Exact certified fixes & sharp scope boundaries in all `36` Registry Cards + `reproducers/01..10`. | `PureMathWave6..10.*` (`W6_1..W10_4`, `28/28` modules `leanchecker` EXIT `0`) |

---

## 3. Repository Architecture & Code Glossary

```text
formalrl-audit/
├── ERRATA.md              # Transparent scientific changelog (v0.7.0 cooperative precision fixes + v0.6.0 & earlier self-errata)
├── lean/                  # 432 curated certificates (229 RL/RLVR + 203 numerics/systems) + 6 paired lake comparator challenges
│   ├── ComparatorChallenges/ # 6 minimal import-Mathlib Challenge/Solution pairs (TRPO, CQL, Retrace, C51, KTO, OverlongMasking)
│   ├── HaloUnified/       # Waves 1–10 (36 verified RL papers) + Audit/{CheckSpecs,AxiomCheck}.lean
│   ├── certificates.json  # Machine-generated SHA-256 & axiom registry (49 frozen-spec Waves 1–3; 146 certs in 28 leanchecker modules)
│   └── scripts/verify_all.sh
├── rl_audit/              # Darboux / Pfaffian 1-form probes, PyTorch autograd probe & certified fixes
│   ├── cli.py             # `rl-audit {check, presets, repro, registry}`
│   ├── curl_probe.py      # Exact d(omega), Frobenius omega ^ d(omega), B=2 multi-prompt & jackpot probes
│   ├── torch_probe.py     # PyTorch torch.func.jacrev probe (advantage, loss, preference, verl/TRL adapters)
│   ├── ast_loo_gate.py    # Pure-stdlib Python AST checker
│   ├── quant_voronoi.py   # BF16-RTN curl, k=128 binade edge, 42-tie E2M1+LoRA Voronoi checker
│   ├── recipe_contracts.py# Typed YAML/JSON training recipe safety laws
│   └── fixes.py           # Certified drop-in Python implementations (THM-E9 Theorem LP, THM-H10 keyed SR, E13/E14)
├── stack_audits/          # Compatibility & precision reference across pinned Dec 2026 verl, TRL, OpenRLHF, tinker-cookbook & CleanRL
│   ├── STACK_AUDIT_REPORT.md # 21 probed targets (5 exact, 11 scope boundaries, 5 precision/semantic refinements)
│   └── findings.json      # Schema-validated probe results + pinned_commits.json
├── reproducers/           # 10 standalone sub-second exact rational/numeric reproducers (`01_`..`10_`, ~0.68s total)
├── registry/              # 36-Paper Formal Verification Index (7 CERTIFIED_LEAN, 21 CONDITIONALLY_VALID, 8 HEURISTIC_NO_PROOF; 204 cert refs)
├── papers/                # 2 standalone arXiv manuscripts (`graded_grpo_contact`, `exgrpo_counterexample_note`) + P6 draft
├── experiments/           # In-repo Qwen3-4B-Base probes + Tier-1 Cooperative Empirical Suite (E1 RLVR, E2 Stage-0, E3 Deep RL/mctx)
├── web/                   # Zero-backend Distill-style 4-widget interactive math explorer
├── figures/               # Dual-format ICML PDF/SVG & web SVG/PNG publication figures (`generate_figures.py`)
├── tools/                 # Fail-closed pure-math sanitizer for air-gapped Lean proving (`pure_math_sanitizer.py`)
├── formal_spine/          # Compositional verification spine (halo_contracts, Z3 Tile-SSA, lane_a_proto)
├── evidence/              # Audit dossiers, prior-art survey, errata landscape, external Halo empirical summary
└── tests/                 # Core math, probe, reproducer, and registry verification tests
```

**Identifier Glossary (for external readers):**
- **`W4_1`–`W10_4` (`HaloUnified.Wave4..Wave10`):** Chronological Lean 4.36 module waves (`W4_1`: BF16-RTN curl & keyed SR; `W4_2`: graded/binary GRPO contact form; `W4_3`: polynomial length prices; `W6`–`W9`: 34-year RL canon; `W10_1`–`W10_4`: submersion pullback, general-$G$ Bessel GRPO, $B=2$ ALP Frobenius, ExGRPO mixed-group bias).
- **`THM-E9` / `THM-E13` / `THM-E14` / `THM-H10` / `M8-Fast`:** Internal theorem/fix labels preserved in code and certificates (`E9`: exact `Theorem LP` zero-curl length price; `E13`: budget-gated off-policy mixing; `E14`: credibility energy guard; `H10`: 16-bit counter-keyed stochastic rounding; `M8-Fast`: FP32 `down_proj` + keyed SR recipe).
- **`Q1` / `Q2` / `Q3`:** Wave 3 frozen-spec Lean modules (`Q1`: Voronoi midpoint tie-flips; `Q2`: gated replay, covariance-gate reversal, Scarf/Lo truncation frontier; `Q3`: Bühlmann–GLS shrinkage impossibility & radix future leakage).
- **`P1`–`P7`:** Paper-target tags inside `lean/certificates.json` (`P6` = `229` RL/RLVR theory certificates; `P1`–`P5`, `P7` = `203` numerics/systems certificates: packing, divergences, FP4/tensor-core accumulation, polar orthogonalization, GEMM rounding, looped transformers).

---

## 4. Quickstart (Reproduce Everything Locally in Seconds)

### Install `rl-audit` & Run the Pre-Flight Verification Suite
```bash
# Zero mandatory runtime dependencies; install `[all]` for PyTorch autograd probing & pytest plugin
pip install -e ".[all]"

# 1. Differential-Form Diagnostic Summary across 7 canonical RLVR advantage estimators (~61 ms)
rl-audit presets

# 2. View the 36-Paper Formal Verification Index
rl-audit registry

# 3. Check a specific preset, Python function, or YAML training recipe before GPU allocation
rl-audit check grpo_std --reward-regime graded --dtype bf16_rtn

# 4. Run all 10 standalone exact witness & drop-in-fix reproducers (~0.68 s)
python3 reproducers/run_all.py

# 5. Validate the 36-Paper Verification Index (schema, 204 Lean certs & reproducer paths)
python3 registry/validate_registry.py --require-reproducers

# 6. Run the core math & probe verification suite
pytest -v
```

### Verify All 432 Lean 4.36 Certificates & 6 Paired `lake comparator` Challenges
```bash
cd lean
lake exe cache get          # pull prebuilt Mathlib v4.36.0 oleans (skips Mathlib rebuild)
./scripts/verify_all.sh     # runs lake build, forbidden-token hygiene grep, 432/432 axiom audit (49/49 frozen-spec Waves 1–3) & leanchecker on 28 Waves 6–10 modules (146 certs)

# Independently verify all 6 paired minimal Mathlib specs via Lean 4.36 `lake comparator --paranoid`
for c in TRPO CQL Retrace C51 KTO OverlongMasking; do
  lake comparator --config "ComparatorChallenges/${c}/comparator.json" --paranoid
done
```

---

## 5. Empirical Verification: In-Repo `Qwen/Qwen3-4B-Base` Receipts & External Halo `26.4B` Summary

### 5.1 Open-Weight Neural Probes (`Qwen/Qwen3-4B-Base` on `openai/gsm8k`, In-Repo H200 Receipts)

To test our Lean 4.36 predictions directly inside an unmodified open-weight LLM, we ran exact PyTorch autograd probes on **`Qwen/Qwen3-4B-Base`** over **`openai/gsm8k`** (`1× NVIDIA H200 SXM`, `1,650 s`). Full tables and reproduction commands live in **[`experiments/open_weight_ablations/RESULTS_QWEN3_4B.md`](experiments/open_weight_ablations/RESULTS_QWEN3_4B.md)**, backed directly by in-repo primary JSON receipts ([`part2_neural_pullback_curl.json`](experiments/open_weight_ablations/results/qwen3_4b_spot/part2_neural_pullback_curl.json), [`part1_frozen_oracle.json`](experiments/open_weight_ablations/results/qwen3_4b_spot/part1_frozen_oracle.json), [`vm_session_receipt.json`](experiments/open_weight_ablations/results/qwen3_4b_spot/vm_session_receipt.json)):

| Probe / Mechanism (`Qwen/Qwen3-4B-Base`) | In-Repo Neural Measurement (Primary JSON) | Lean 4.36 Prediction & Scope Calibration |
| :--- | :--- | :--- |
| **Direct 3D `lm_head.weight` Curl** (`151,936 × 2,560`, FP64 autograd, `5.4 s`) | **Length-free Binary GRPO (`G=2,4`):** `0.0000` curl & `0.0000` Frobenius · **Graded GRPO (`G=2,3,4`):** **`165.51% / 187.26% / 215.17%`** rel. curl & **`+3.85 / +2.60 / +1.20`** Frobenius (`LEVEL_2_FROBENIUS`). | Matches `W10_1` neural submersion pullback & `W10_2` binary-vs-graded phase transition inside `lm_head.weight`. |
| **Quantization Curl & `layers[35].mlp.down_proj` Washout** (`W4_1`, `THM-H10`) | `BF16-RTN` graded LOO injects `0.1474` curl (`-0.1500` Frobenius) → **`THM-H10` Keyed-SR cuts curl `87,230×`** to `1.69e-6`. On real `down_proj`, `BF16-RTN` zeroes **`99.9924%`** (`lr=1e-6`), **`99.9344%`** (`1e-5`), **`99.4095%`** (`1e-4`) of nonzero updates (`cos 0.0416 → 0.1736` w/ SR at `1e-6`). | Illustrates `W4_1c/d` & `M8-Fast` / `THM-H10` at realistic RLVR learning rates. |
| **Multi-Prompt ALP (`B=2, β=0.5`) vs `THM-E9 Theorem LP`** | `Naive ALP` hits **`29.88%`** rel. curl (`+0.1366` Frobenius) & **`1.8944×`** neural grad MSE (`590.8M` params) vs **`THM-E9 LP`**: **`0.0000`** curl/Frobenius, **`mean cos 0.5114 → 0.6252`** (`min 0.3008 → 0.5058`). | Illustrates `W10_3` multi-prompt Frobenius contact form & exact `E9_TheoremLP` cancellation. |
| **`590.8M`-Param Frozen Oracle** (`2,304` GSM8K rollouts, `80.25%` acc, `455/1,029/379/441` tiers) | Graded GRPO inflates MSE **`1.7941×`** (`cos 0.8666 → 0.8251`); `Clip-Cov 5%` inflates MSE **`1.4054×`** vs **`THM-E13 budget_gate` `0.9078×`** (`mean cos 0.8817`, `min 0.8652`); `Literal ExGRPO` inflates MSE **`52.65×`** (`cos 0.5803`). | Illustrates `W4_2`, `Q2`/`THM-E13`, & `W10_4` direction/MSE costs across `590,820,352` autograd weights. |
| **Scope-Boundary & Session Notes** | **EBPO (`0.6540×`)** & **Zeng JS (`0.8175×`)** beat LOO on this homogeneous outlier-free GSM8K batch; **Decoupled ExGRPO** lifts direction (`cos 0.5803 → 0.6284`, `min +0.1147`) yet unclipped `W(o*)` has high norm variance (`920.95×` MSE) without `SQ-ExGRPO-Clip` / `budget_gate` (and naive decoupling is a no-op under filtered mean-centering); **Part 3 LoRA training** hit the 25-min timeout at step `6/24` of Arm 1 (`exit_code 124`, Parts 1 & 2 preserved). | Confirms `W6_1`/`Q3` scope calibration (EBPO/JS work without outliers) & motivates pairing `W10_4` decoupling with stratified $\hat Q_+$-calibration and clipping (`SQ-ExGRPO-Clip` / `THM-E13`). |

### 5.2 Cooperative Tier-1 Empirical Verification Suite (`Tracks E1–E3`, In-Repo Receipts)

To validate that our formal diagnoses and drop-in cooperative fixes hold in real open-weight LLM RLVR training, real JAX tree search (`mctx` + `Pgx`), and neural Deep RL, we executed a `10`-experiment Tier-1 verification suite with every metric anchored to primary JSON receipts in **[`experiments/cooperative_empirical/RESULTS_TIER1_SUMMARY.md`](experiments/cooperative_empirical/RESULTS_TIER1_SUMMARY.md)**:

| Track | Real System / Benchmark | Key Empirical Diagnosis & Drop-In Cooperative Fix (Receipt-Anchored) | Primary Receipt |
| :--- | :--- | :--- | :--- |
| **E1.1** (`TRL` Overlong Masking) | `Qwen/Qwen2.5-1.5B-Instruct`, GSM8K (`L_max=448`, `48` steps, `seed=42`) | Exact `unmasked` reaches **`79.2%`** (`+10.4 pp`, `0.0%` trunc), while `trl_keep` (`mask_truncated_completions=True`) drops to **`58.3%`** (`-20.9 pp`), TRL's `trl_keep_sop` DAPO recipe collapses to **`39.6%`** (`-39.6 pp`, `87` tok), and `drop` leaves `11.7%` train truncation (`10.7×` higher, `+80` tok bloat). Cooperative **`unmasked_sop`** recovers **`+31.25 pp` eval (`70.8%`) & `+46.4 pp` train `J` (`77.7%`)** with `0.0%` train+eval truncation. | [`e1_1_overlong_masking.json`](experiments/cooperative_empirical/results/e1_rlvr/e1_1_overlong_masking.json) |
| **E1.2** (`1/\|o_i\|` Length Norm & Contact Split) | `Qwen2.5-1.5B` GSM8K (`μ=4` off-policy & 4-tier graded rubric) + `148`-param MLP | On 4-tier graded math (`β_KL=0.04`), exact **`loo_const__AdamW`** beats contact `grpo_1_over_L_std__AdamW` by **`+15.0 pp` binary (`67.5%` vs `52.5%`)** & `+6.25 pp` graded at **`2.46×` lower KL** (`0.0244` vs `0.0599`); on exact MLP, `loo_const` has `J_spread=1e-5` vs contact `0.3535`. On off-policy `μ=4` binary GSM8K, Level-0 **`luspo_bn`** (`65.0%`) and **`dr_grpo`** (`62.5%`, `3.0×` lower grad norm) both beat `grpo` (`55.0%`) and `dapo` (`57.5%`), with `luspo_bn` halving `gspo`'s wrong-vs-correct length gap (`+27.7` vs `+56.8`). | [`e1_2_length_norm_part_a.json`](experiments/cooperative_empirical/results/e1_rlvr/e1_2_length_norm_part_a.json) · [`e1_2_contact_opt_part_b.json`](experiments/cooperative_empirical/results/e1_rlvr/e1_2_contact_opt_part_b.json) |
| **E1.3** (`VAPO` Causal LOO-$\lambda$) | `Qwen2.5-1.5B` Actor-Critic PPO (`gsm8k_parity`, `24` steps) | Cooperative **`causal_loo_lambda`** achieves the highest GSM8K pass@1 (`44.4%` vs `41.7%` VAPO, `38.9%` prefix, `33.3%` const `λ=0.95`) and halves future-length covariance bias (`-0.00093` vs `-0.00186`), while all 3 rational stochastic-length witnesses verify exact `0` LOO bias. | [`e1_3_vapo_gsm8k_complete.json`](experiments/cooperative_empirical/results/e1_rlvr/e1_3_vapo_gsm8k_complete.json) |
| **E2.1–E2.3** (`SPPO`, `ExGRPO`, `KTO` Stage-0) | Exact SymPy/KKT + 5-seed Neural CPU (`$0.00`) | **SPPO:** `Unif-2 + Full-K LOO` cuts variance `2.83×` & neural 3-cycle NE gap `112×` (`0.368 → 0.003`); `Split-3/2 MaxMin` cuts PairRM calls `30%`. **ExGRPO:** `SQ-ExGRPO-Clip` (empirical `Q̂_+`) is exact `[0,0,0]` unbiased and cuts high-`d` MSE from `3,741×–21,925×` to **`0.746×`** (beating pure RLOO `1.00×`). **KTO:** stop-grad vindicated (`100%` vs `64.1%` literal Eq. 7 at `β=1.0 > β_c`); `EMA-z0` cuts `z_0` std `44%–59%`, `LOO-z0` removes `+0.191` Jensen bias. | [`e2_1`](experiments/cooperative_empirical/results/e2_pref_replay/e2_1_sppo_stage0_results.json) · [`e2_2`](experiments/cooperative_empirical/results/e2_pref_replay/e2_2_exgrpo_stage0_results.json) · [`e2_3`](experiments/cooperative_empirical/results/e2_pref_replay/e2_3_kto_stage0_results.json) |
| **E3.1** (`mctx` Gumbel MuZero) | `10,000` random nodes + `15,760+` real JAX `mctx 0.0.71 + Pgx 2.6.0` Connect4 & 9×9 Go games | `v_mix < v_node` fires on **`19.1%–29.1%`** of real Connect4 and **`44.0%–50.2%`** of real 9×9 Go interior nodes; naive `v_exact` collapses **`-43` to `-51` Elo** (Connect4) and **`-60` to `-69` Elo** (9×9 Go, `95% CI < 0`). Our **1-line, 0-FLOP `v_monotone_interior`** eliminates `< v_π` backups (`0.0%`), rescues the `k=361` Go blunder (`0.294 → 0.827`), and has **zero statistically significant Elo regressions** across all Connect4 & 9×9 Go budgets. | [`cpu_ab`](experiments/cooperative_empirical/results/e3_deeprl/e3_1_mctx_cpu_ab_results.json) · [`connect4`](experiments/cooperative_empirical/results/e3_deeprl/e3_1_mctx_connect4_results.json) · [`go_9x9`](experiments/cooperative_empirical/results/e3_deeprl/e3_1_mctx_go_9x9_results.json) |
| **E3.2–E3.4** (`CQL`, `IMPALA`/`DDPG`, `U-GAE`) | Neural PyTorch CUDA (`180` CQL runs, MinAtar grid, `XOR-Cliff`, `DelayedChain` & `DenseControl` PPO) | **CQL:** `cql_ln_dec` cuts shared-feature probe leakage **`17.1×`** (`62.8% → 3.68%`), improves `Hopper2D α=10` return **`+19.9`** (`19.4×` lower SE), and cuts `Pendulum` Q-overestimation `2.6×–3.1×`. **IMPALA/DDPG:** `log_vtrace` beats `vtrace_rho1` `+18.6%` at `95%` replay (`11.8×` lower IS variance than unclipped); `ddpg_clipped_dr` lifts non-realizable `w=1` XOR-Cliff `+74.5%`. **U-GAE:** at `d=1024`, cross-batch U-statistic detects reversed GAE (`-0.301`, `86.8%`) where single-batch cosine reports `+0.646` (`0.0%`); neural `u_gae` lifts `DelayedChain-POMDP` **`+38.9%`** with zero regression on `DenseControl`. | [`e3_2`](experiments/cooperative_empirical/results/e3_deeprl/e3_2_cql_results_complete.json) · [`e3_3`](experiments/cooperative_empirical/results/e3_deeprl/e3_3_impala_ddpg_results.json) · [`e3_4`](experiments/cooperative_empirical/results/e3_deeprl/e3_4_ugae_results.json) |

### 5.3 External Halo `26.4B` Training-Run Summary (`thinkingmachines/Inkling-2-Mini`)

Alongside the in-repo `Qwen3-4B-Base` JSON receipts above, our Lean/Z3 fixes were evaluated on the open-weight `thinkingmachines/Inkling-2-Mini` model (`26.4B` total / `3.4B` active, `3`-pass looped MoE) in the open-source Halo framework across 5 hardware platforms (`SM90` H100/H200, `SM100` B200, `SM103` B300, `SM120` RTX PRO 6000, and `16`-vCPU hosts). Unlike §5.1, the raw `Inkling-2-Mini` training-run logs are **external** to this repository and are summarized—with confounds and negative results reported alongside wins—in [`evidence/EMPIRICAL_PROOF_OF_IMPACT.md`](evidence/EMPIRICAL_PROOF_OF_IMPACT.md):

| # | Audited Chain (`Math Bug → Lean/Z3 Proof → Fix`) | Bug / Obstruction Caught | External Halo Run Summary | Caveats & Confounds |
| :-: | :--- | :--- | :--- | :--- |
| **1** | **Zero-Curl LOO & ALP** (`THM-E9`, `W4.2`, `THM-E13`) | Graded GRPO contact form (`-137.9×`), multi-prompt ALP Hopf cycle (`5.99` orbits), latent `r3_sspo_switcher.py` `0.0575–0.105` curl bug. | **`V8.0-Soup`** (`thm_e9_lp`, H100): **`91.67% ± 0.00%`** V3 (`+7.50 pp`), **`+24.3%`** Tandem v3 HaloBench geomean (`1.1688×`, `20/20` WC-clean); `budget_gate` **`0.0%`** reversals (`min cos 0.9935`). | **`V8.1` (`thm_e9_lp`) beat V3 (`88.89% vs 85.00%`) but lost V4 OOD (`80.56% vs 92.22%`, `p=0.001065`)** because shared `looped_core` RLVR overfits OOD regardless of advantage curl (`K02`). |
| **2** | **BF16 Washout, Tie-Flips & Keyed SR** (`Q1`, `W4.1`, `THM-H10`, `M8-Fast`) | BF16 RTN discards **`91.21%`** of `down_proj` updates (`-82.9%` norm) & creates Level-2 curl (`+503637/2²⁴`); stateful SR mismatches `18.7–37.5%` of TP shards. | **B300 `Exp G3`**: SR cuts KL **`2.81×`** (`0.0855→0.0305`), V3 `+3.33 pp`, `F@1.2 +8.33 pp`. **SM120 4-way**: exact **`+2.00 pp`** FP32 `down_proj` Gate #4 law & **`+8.33 pp`** V4 OOD. `THM-H10`: `0/7.08M` TP diffs, **`7.36×`** faster CPU. | Single-seed SR variance (`s42=75.0%` vs `s43=88.3%`; `Exp G3` `n=60` `perm_p=0.730`; `m8_fast_rtn` beat `m8_fast` on `v81` V4). Stock `from_pretrained(dtype="auto")` silently downcasts `down_proj` (`CAV-OPTA-DRIFT`). |
| **3** | **Null-Space Polar & Orthogonal Soup** (`THM-B3`, `THM-B2/B5`) | Ambient BF16 nulling explodes (`1.24e-8 → 1.29e-1`); bi-orthogonal SVD soup hits **100% erasure cliff** (`B3_4`); `spectral_polar.py` had `96.6×` Lanczos `Inf/NaN` & `921×` Gram loss. | **`V7.5-Soup`** (`cos=-0.0037`, `99.9928%` exact): beats both parents (`71.7%/80.0% → 86.7%` H200, **`1.9350×`** Tandem v3.1 record) vs **`V7.6-Soup` erasure collapse (`76.67%`, `-10.0 pp`)**. | Untouched Base `GSM8K NLL = 1.1189` vs `V7.5/V8.0/W5.2` `1.1698–1.1736` (`CAV-BASE-NLL`; `arm2_svht` closes half to `1.1559`). Hard SV truncation (`HighPassPION`) hurt V4 (`85.0→73.3%`). |
| **4** | **Expansive Looped Core & Pass-2 Untying** (`THM-F1`, `Wave 5.2-MiMiMo`) | `Inkling-2-Mini` is expansive ($\gamma = 4.26\text{–}4.29$), yielding **`23.41×`** tied 3-pass Duhamel leverage (`LAW-A13` `‖ΔW‖ ≤ 0.015` cliff) and **`-11.67 pp`** `LoopCD-Hidden` collapse. | **`Wave 5.2-MiMiMo`** (`96` pure-kernel experts + `9.27 MB` Pass-2-only controller, `23.41× → 1.00×` leverage): **SM90 `97.50%`** (`351/360`, **V4 `97.78%`**), **SM120 `96.39%`**, causal Pass-2 ablation **`+5.83 pp` Corr / `+7.50 pp` ZS (`p=0.0352*`)**. | Control plane trades `-7.50 pp` `F@1.5` (`p=0.0225*`) vs `experts_only`; `eval_math` dipped `68.8→50.0%` vs `W5.1b`. |
| **5** | **Streaming Divergence Monoids, Remat DP & BFD** (`THM-D1/D3/D7`, `THM-G1/G2/G4`) | Uncompensated CUDA JSD/RKL loses `78.5%–834,937%` near convergence (`BUG-3`); `/tmp` `ST_NOEXEC` silently erases `12.93×` packer speedup. | **`opt-hf`**: **`12.9284×`** bit-exact (`pack 73.6×`). **`opt-inkling` H200**: **`1.7858×`** geomean, **`-28.3 GiB`**, unlocks `32k×1`. **Divergences**: **`8.73–10.72×`** H100, **`+8.96%`** E2E OPD (`+8.84 GiB`). | `opt-hf` Amdahl `99%` is Arrow scatter (`ST_NOEXEC` dominates `G4-FIFO`). Live CUDA forward omitted `_phi_bregman` (`BUG-3`, patched in `evidence/patch_kits/`). |
| **6** | **Formal-in-the-Loop Data & Kernel Governance** (Z3 Tile-SSA, Contracts, White Circle) | Standard GPU parity tests miss `0*(-inf)=NaN` OOB tails, pointer UAF, `int32` MoE overflows, eval leaks, and `152+` passing silent reward hacks. | Z3 Tile-SSA (`0/1,005 = 0.00%` FPR, `p50=8.09 ms`) + `14/14` anti-rot contracts (`0.22 ms`) caught **`9`** poisoned gold rows, **`197/200`** eval leaks, **`6`** worktree bugs, and **`253/4,729`** reward hacks (`32` dead RLVR groups rescued). | `23.63%` indirect-gather Z3 `UNKNOWN`s; internal audit also caught & fixed `propagator.py` `67.7%` RMS underestimate (`BUG-6`) and 4 Z3 edge bugs (`BUG-7`). |

---

## 6. Prior Art, Attribution Calibration & Transparency

### 6.1 Prior-Art Positioning & Narrow Novelty Claims
FormalRL-Audit is **not** the first formalization of RL, policy gradients, or GRPO in a proof assistant, nor the first work to identify binary GRPO objectives or Level-1 non-conservativeness in group-based RLVR. We explicitly credit:
- **Formal-RL & ML Verification Projects:** [`google-deepmind/formal-papers`](https://github.com/google-deepmind/formal-papers) (Dec 2026, Lean 4 formalizations across ~25k papers including Q-learning, TD/V-trace, PG, NPG, safe PPO, LM alignment, and GRPO background), [`facebookresearch/atlas-lean`](https://github.com/facebookresearch/atlas-lean) (Meta, Dec 2026, Lean 4 v4.36 formalizations of GRPO advantage, PPO `L^CLIP <= L^CPI`, and KL-regularized optimal policies), [`Mantissagithub/rlib`](https://github.com/Mantissagithub/rlib) (Lean 4 textbook RL & Mroueh's binary-GRPO dynamics), **`TorchLean`** (`arXiv:2602.22631`, Caltech/UIUC/WashU executable FP32 NN/Bellman/PPO/DQN Lean 4 layer), [`ShangtongZhang/rl-theory-in-lean`](https://github.com/ShangtongZhang/rl-theory-in-lean) (`arXiv:2511.03618`, Lean 4 almost-sure convergence of tabular Q-learning & linear TD(0)), [`fabianp/policy-gradient-lean`](https://github.com/fabianp/policy-gradient-lean) (Lean 4 textbook REINFORCE unbiasedness & variance), **`CertRL`** (`arXiv:2009.11403`, Coq tabular VI/PI via Giry monad), and **Isabelle `MDP-Algorithms`** (Schäffeler & Abdulaziz, AFP / AAAI 2023 & 2025).
- **GRPO-Objective, Length-Bias & Replay Literature:** **Davis & Recht** (`arXiv:2510.13651`, finite-$G$ length-free binary GRPO exact potential), **SoftmaxGRPO** (Hernandez et al., `arXiv:2608.09271`, COLM 2026, Level-1 graded non-conservativeness for softmax group advantages), **Schwab** (`arXiv:2610.14670`, exterior-calculus Level-1 potential criterion $dJ \wedge dH = 0$ and binary descent for length-normalized mean-centered updates), **Zhang** (`arXiv:2612.14065`, Level-1 graded non-conservativeness for reward-dependent stopping), **Gao et al.** (`arXiv:2611.02404`, non-gradient behavior under group-dependent rewards), **Dr. GRPO** (`arXiv:2503.20783`, $1/|o_i|$ and difficulty bias), **POPO** (`arXiv:2606.01281`, qualitative note on ExGRPO selective-replay bias), **Mroueh** (`2503.06639`), **Vojnovic & Yun** (`2502.18548`), and **Bay & Yearick** (`2607.00152`).
- **Classical Mathematical Lineage:** **Nota & Thomas** (AAMAS 2020, `arXiv:1906.07073`) for non-exact discounted policy gradients ($d\omega \neq 0$); **Efron & Morris** (JASA 1971, 1972) for James–Stein outlier breakdown; **Scarf** (1958) & **Lo** (1987) for sharp truncated-expectation bounds; and **Salmon et al.** (2011) & **Connolly et al.** (2021) for counter-based PRNGs and stochastic-rounding unbiasedness.

**Our specific, narrow contributions:**
1. **Frobenius ($\omega \wedge d\omega \neq 0$) contact-form obstructions in RL/RLVR**, ruling out not only scalar potentials ($d\omega \neq 0$) but *any* positive integrating factor / rescaled gradient;
2. **The $m = 3$ global positive integrating factor** for z-score GRPO paired with **$m \ge 4$ Level-2 Frobenius contact** (for all $\varepsilon \ge 0$ at $G=2$ and Bessel $G \in \{3, 4\}$) and the non-exact yet asymptotically integrable $G \to \infty$ limit $\sigma_p^{-1} dJ$;
3. **The binary $1/|o_i|$ Level-2 Frobenius contact law** ($\omega \wedge d\omega = Q_G(p)^2\,dp \wedge dA \wedge dC$, surviving $G \to \infty$) across DeepSeekMath GRPO Eq. (3) and on-policy GSPO Eq. (10);
4. **A machine-checked Lean 4.36 foundations & verification library** cataloging where RL theorems hold, where their exact scope boundaries lie, and verified drop-in refinements (`FormalRL-Audit-36`, quantization-induced curl, multi-prompt ALP Frobenius, ExGRPO's mixed-group bias identity, and 6 standalone `lake comparator` challenge/solution pairs); and
5. **The `rl-audit` pre-flight curl + Frobenius diagnostic CLI and PyTorch autograd probe** paired with drop-in exact repairs.

### 6.2 Attribution Calibration & Self-Errata
- **Status calibration (`36` papers verified in Lean 4.36: `7 CERTIFIED_LEAN`, `21 CONDITIONALLY_VALID`, `8 HEURISTIC_NO_PROOF`):**
  - `ExGRPO` carries `CONDITIONALLY_VALID` with tags `SCOPE_BOUNDARY_IDENTIFIED`, `REMARK_OVERSCOPED` (and `binary: L0_EXACT`): App. D.2 **Theorem 1** holds literally as stated, and ExGRPO's mean-centered positive-reward filtered binary update is the exact gradient of $\Phi(P) = \frac{P}{4} + \frac{2P-P^2}{8Q_+}$ preserving the exact optimum (`M4_3`). The accompanying App. D.2 **Remark** is overscoped for combined mixed-group Eq. (11) under $\sigma$-normalization on graded rewards at $K = 2$ (`W10_4 M4_1/M4_2`), and graded filtered mean-centering can also reverse at $K = 2$ ($R=(0,203,309)$), while naive decoupling (`M4_5`) is a no-op under filtered mean-centering and motivates variance-controlled `SQ-ExGRPO-Clip`.
  - `EBPO` Thm 3.3 carries `CONDITIONALLY_VALID` / `SCOPE_BOUNDARY_IDENTIFIED` (metric mismatch between unweighted baseline MSE and score-energy-weighted policy-gradient MSE, *not* a literal contradiction of Thm 3.2/3.3).
  - `BPO` Thm 4.1 carries `CONDITIONALLY_VALID` / `IMPLEMENTATION_DRIFT` (valid for prefix-predictable i.i.d. siblings, fails under retrospective top-$M$ backbone entropy forking; `BPO` Thm 4.3 = `SCOPE_BOUNDARY_IDENTIFIED`, valid for scalar advantage variance, not gradient MSE).
  - `RTMC` §3 Eq. 11, `ALP`, `DDCA`, and `Clip-Cov` carry `HEURISTIC_NO_PROOF` / `IMPLICIT_GUARANTEE_BROKEN` (*no formal numbered theorem claimed; Clip-Cov never claimed `⟨E[U], ∇J⟩ ≥ 0`*).
  - `GRPO`, `GSPO`, `DAPO`, `AR3PO`, `Fair Cast`, `DPO`, `Zeng JS-RLVR`, and peers carry `CONDITIONALLY_VALID` / `SCOPE_BOUNDARY_IDENTIFIED` with explicit scope boundaries (`Q1`'s 42-tie FP4+LoRA refutes off-grid `THM-C2`, *not* Fair Cast on-grid; `BLUP(k)` is our own `THM-E11` credibility family).
- **Self-errata:** All `v0.7.0` cooperative precision fixes, six `v0.6.0` registry and scoping corrections, and four earlier Lean-caught self-errata (`THM-A1 §8.6`, `P3_Thm2_ChainBound_Spec`, `Q3_RadixFutureLeakageBias`, and internal Halo worktree bugs) are documented in [`ERRATA.md`](ERRATA.md).

### 6.3 AI Assistance & Transparency
This repository, its Lean 4.36 library, and its accompanying manuscripts were developed with AI assistance from **Gemini Neon** (mathematical exploration, Python/experiment engineering, and manuscript drafting) and **Claude / air-gapped Fable 5.2** (Lean 4 formalization across Waves 5B–10 and independent verification audits). All Lean 4.36 theorems are machine-checked by the Lean 4.36 kernel (with `146` certificates across `28` Waves 6–10 modules re-checked by `leanchecker` and `6` paired `ComparatorChallenges` specs checked by `lake comparator --paranoid`), and the author, Abay Bektursun, takes full responsibility for all claims, proofs, and artifacts.

---

## 7. Citation & License

If you use **FormalRL-Audit**, `rl-audit`, the `FormalRL-Audit-36` index, or the Lean 4.36 verification library, please cite [`CITATION.cff`](CITATION.cff):

```bibtex
@software{bektursun2026formalrlaudit,
  author       = {Bektursun, Abay},
  title        = {{FormalRL-Audit}: Verified Foundations, Exact Scope Boundaries, and Drop-In Improvements for Reinforcement Learning},
  year         = {2026},
  month        = dec,
  version      = {0.7.0},
  license      = {Apache-2.0},
  url          = {https://github.com/abaybektursun/formalrl-audit}
}
```

Licensed under the **Apache License 2.0** — see [LICENSE](LICENSE) and [NOTICE](NOTICE).
