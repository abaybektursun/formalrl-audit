# FormalRL-Audit Governance Charter & Responsible Disclosure Policy

**Effective Date:** December 10, 2026  
**Scope:** All Audit Cards (`registry/cards/*.json`), Lean 4.36 certificates (`lean/`), pre-flight CI rules (`rl_audit/`), reproducers (`reproducers/`), upstream pull requests, and public communications produced by the **FormalRL-Audit** project.

---

## Mission & Cultural Ethos

Machine-checked formal verification of active research papers walks a knife-edge. Done carelessly or adversarially, it produces academic defensiveness and unfair attribution. Done with **surgical mathematical fairness, radical self-honesty, and constructive zero-overhead engineering**, formal verification strengthens the entire Reinforcement Learning community—turning hidden objective failures and subtle floating-point traps into durable, shared scientific infrastructure.

This charter codifies the **Five Non-Negotiable Governance Rules**, the **Two-Axis Epistemic Grading System**, the **14-Day Coordinated Author Disclosure (CVD) Protocol**, and our **Self-Errata Transparency Log**.

---

## 1. Five Non-Negotiable Governance Rules

### Rule 1 — Always Pair Every Obstruction with Explicit Praise for Valid Scope & a Zero-Overhead Fix
We **never** publish pure takedowns. Every `COUNTEREXAMPLE_REFUTED`, `CONDITIONALLY_VALID`, or `HEURISTIC_NO_PROOF` Audit Card MUST include:
1. **Explicit certification of where the method DOES work (`valid_scope`):** e.g., certifying **GRPO** (`2402.03300`) as Level-0 exact on binary rewards (`G ∈ {2, 3}`, `∀ε ≥ 0`), certifying **AR3PO Option II** (`2509.25808`) as Level-0 direction-exact on its stated binary-reward domain, certifying **Fair Cast** (`2610.41073`) on `256/256` on-grid BF16 weights (`Q1.2` clause 1), and validating **BPO Theorem 4.3** (`2607.14171`) for scalar advantage variance.
2. **A concrete, zero-overhead exact replacement (`zero_overhead_fix`):** e.g., `THM-E9 Theorem LP` & polynomial `GAP-L1` for ALP/DDCA, Dr. GRPO / unbiased LOO for graded GRPO, `THM-H10` counter-keyed 16-bit SR for BF16-RTN curl, and `THM-E13 budget_gate` for covariance detachment / replay.

### Rule 2 — Lead With Our Own Self-Catches ("Radical Intellectual Honesty")
Formal verification catches subtle mathematical errors even in hyper-careful experts' own proofs and codebases. We place our own Lean-caught and red-team-caught errata prominently on the project homepage and in Section 5 below to normalize machine-checked errata across RL research.

### Rule 3 — Enforce a Strict 4-Tier Finding Taxonomy (Zero Attribution Conflation)
We strictly separate *false published proofs*, *implicit prose guarantees*, *sharp regime boundaries*, and *codebase drift*. Every Audit Card must tag findings with the exact subset of the four taxonomy tags defined in Section 2.2, and automated CI (`registry/validate_registry.py`) fail-closes any violation (for example, `LITERAL_THEOREM_REFUTED` is **forbidden** unless `claimed_result.formal_claim_exists == true`, and `HEURISTIC_NO_PROOF` can **never** carry `LITERAL_THEOREM_REFUTED`).

### Rule 4 — 14-Day Coordinated Author Disclosure Protocol (CVD for Research Math)
For any living preprint or paper published within the last **24 months** (2025–2026+) where FormalRL-Audit identifies a `LITERAL_THEOREM_REFUTED`, `IMPLICIT_GUARANTEE_BROKEN`, or `IMPLEMENTATION_DRIFT` finding, we execute the 14-day private disclosure protocol in Section 3 before public release, inviting co-authored errata and offering verbatim Author Response panes.

### Rule 5 — Mandatory Hostile Red-Team CI Gate Before Every Registry Merge
No Audit Card merges to `main` without passing both automated validation (`registry/validate_registry.py --require-reproducers`, `pytest`, `leanchecker`) and the Hostile Reviewer Red-Team Checklist in Section 4.

---

## 2. Two-Axis Epistemic Grading System

Every paper in `FormalRL-Audit-35` is graded along **two orthogonal axes** so readers can never conflate a broken numbered theorem with an unproved heuristic or a valid paper whose safe regime has a sharp boundary.

### 2.1 Axis 1 — Primary Verification Badge (`badge`)

| Primary Badge | Exact Operational Meaning | Canonical Examples |
| :--- | :--- | :--- |
| **`CERTIFIED_LEAN`** | Core mathematical claims are formalized and machine-checked in Lean 4.36 (`0 sorry`, standard axioms `{propext, Classical.choice, Quot.sound}`, external `leanchecker` EXIT `0`) across their stated scope (with any sharp boundary explicitly documented). | **RLOO** (`2402.14740`), **NVIDIA SR** (`2611.13545`), **Nota & Thomas** (`1906.07073`, Wave 6) |
| **`CONDITIONALLY_VALID`** | Sound under stated or restricted hypotheses (e.g., binary rewards, single prompt, on-grid BF16, interior stochastic preferences, unweighted value MSE), but provably breaks across a sharp machine-checked boundary. | **GRPO** (`2402.03300`), **AR3PO Opt. II** (`2509.25808`), **Fair Cast** (`2610.41073`), **DPO** (`2305.18290`), **Zeng JS-RLVR** (`2511.03710`), **DAPO**, **GSPO**, **TIS/MIS** |
| **`COUNTEREXAMPLE_REFUTED`** | A literally stated, numbered Theorem, Lemma, Proposition, or formal unbiasedness claim is machine-checked false under its own stated setting, paired with an exact witness and zero-overhead fix. | **ExGRPO App. D Thm 1** (`2510.02245`), **BPO Thm 4.1** (`2607.14171`), **RTMC §3** (`2604.11037`), **EBPO Thm 3.2** (`2602.05165`) |
| **`ERRATUM_ISSUED`** | Authors were notified via 14-day CVD, confirmed the scope/proof gap, and issued an arXiv erratum or merged a verified fix (awarded the green **`AUTHOR_VERIFIED_FIX`** seal). | Target collaborative outcome for living 2025–2026 papers (plus our own **`THM-A1 §8.6`** self-erratum) |
| **`HEURISTIC_NO_PROOF`** | Paper proposes an empirical heuristic without claiming unbiasedness or scalar exactness (`formal_claim_exists: false`); FormalRL-Audit maps its exact cohomological level, worst-case reversal, and drop-in safe guard. | **ALP** (`2506.05256`), **DDCA** (`2602.02099`), **Clip-Cov** (`2505.22617`), **CISPO** (`2506.13585`), **TEMPO** (`2509.18314`), **TreePO** (`2508.17445`) |

### 2.2 Axis 2 — Four-Tier Finding Scope Taxonomy (`finding_tags`)

1. **`LITERAL_THEOREM_REFUTED`** — A numbered theorem, lemma, proposition, or explicit formal unbiasedness claim stated verbatim in the primary-source paper is false as stated (*requires `claimed_result.formal_claim_exists == true` and exact section/theorem citation*).
2. **`IMPLICIT_GUARANTEE_BROKEN`** — The paper states no formal theorem, yet prose describes the update as an "objective" or safe regularization heuristic without noting that it breaks scalar integrability (`dω ≠ 0`, `ω ∧ dω ≠ 0`) or expected reward ascent (`⟨E[U], ∇J⟩ < 0`).
3. **`SCOPE_BOUNDARY_IDENTIFIED`** — The method holds within its stated regime (explicitly praised and certified!), and FormalRL-Audit proves a sharp mathematical failure threshold when practitioners extrapolate it to a nearby regime (e.g., binary → graded rewards; single-prompt → multi-prompt shared parameters; on-grid BF16 → off-grid FP4+LoRA; scalar advantage variance → policy-gradient MSE).
4. **`IMPLEMENTATION_DRIFT`** — The paper's mathematics is sound, but the official repository or a major production framework (`verl`, `TRL`, `OpenRLHF`, `Tinker`, `CleanRL`, `Halo`) introduces a silent bug or precision divergence.

---

## 3. 14-Day Coordinated Author Disclosure (CVD for Research Math)

### 3.1 Timeline & Milestones

| Day | Action | Public Visibility |
| :--- | :--- | :--- |
| **Day 0** | Send private outreach email to corresponding authors with: (1) appreciation of the paper & explicit summary of what we certified, (2) pinned primary-source quote & version, (3) `< 2s` runnable Python reproducer + Lean 4.36 certificate, (4) drop-in zero-overhead fix, and (5) invitation to co-author a clarifying erratum or submit a verbatim Author Response. | Private (`author_disclosure_status: "CVD_NOTIFIED"`) |
| **Days 1–14** | Collaborative review window. If authors identify any misreading on our side, we immediately correct the Audit Card and log the correction publicly. If authors confirm a fix/erratum, we upgrade the card to **`ERRATUM_ISSUED`** / **`AUTHOR_VERIFIED_FIX`** prior to release. | Private / collaborative |
| **Day 14+** | Publish the Audit Card, Lean 4.36 proof, and runnable reproducer alongside any author-approved erratum link or verbatim **Author Response** block. *(Classic pre-2024 works such as REINFORCE, Sutton PGT / Nota–Thomas, PPO, TRPO, and DPO carry status `CLASSIC_NO_EMBARGO`, though notifying living authors for feedback remains encouraged.)* | Public |

### 3.2 Standard Coordinated Disclosure Outreach Template

```text
Subject: FormalRL-Audit: Lean 4.36 Verification Note & Zero-Overhead Fix for <Paper Title> (arXiv:<ID>)

Dear Prof. / Dr. <Corresponding Author> and Co-Authors,

We are building FormalRL-Audit, an open-source Lean 4.36 verification library and pre-flight
CI linter (rl-audit) for Reinforcement Learning post-training algorithms. As part of auditing
the top 35 foundational and modern RL papers, we recently formalized and machine-checked
the core estimator in your paper "<Paper Title>" (arXiv:<ID>, <Venue>).

First, what we formally certified in your favor:
- <1–2 sentences explicitly stating and praising the exact valid_scope certified in Lean 4.36.>

Second, a subtle mathematical boundary / obstruction we discovered and machine-checked:
- Finding category: <LITERAL_THEOREM_REFUTED | IMPLICIT_GUARANTEE_BROKEN | SCOPE_BOUNDARY_IDENTIFIED>
- Primary-source reference: <Section / Theorem / Eq. number, pinned arXiv version>
- Summary: <2–3 concise sentences with exact witness and Lean declaration name.>

Third, a drop-in zero-overhead fix we certified alongside it:
- <Name and 1-line mathematical formula of zero_overhead_fix, overhead = 0 extra rollouts.>

Everything is reproducible in < 1 second via the attached standalone Python script and
machine-checked in Lean 4.36 (0 sorry, standard axioms only, verified by C++ leanchecker).

Under our 14-day Coordinated Disclosure Policy, we are sharing this privately with you first
before publishing the Audit Card on <Target Date = Day + 14>:
1. Please let us know if we overlooked any assumption or nuance in your paper—we will
   immediately update our framing and Lean specification.
2. If you would like to issue a clarifying appendix/erratum note or integrate the zero-overhead
   fix, we would be delighted to link it directly and award the green ERRATUM_ISSUED /
   AUTHOR_VERIFIED_FIX badge on the Audit Card.
3. You are also welcome to provide a verbatim Author Response to appear alongside the card.

Thank you for your work advancing RL post-training—we hope this formal check and drop-in fix
are genuinely useful to you and your users.

Warm regards,
<Maintainer Name>
FormalRL-Audit Team (https://github.com/abaybektursun/formalrl-audit)
```

---

## 4. Mandatory Hostile Red-Team CI Gate Checklist

Every PR adding or modifying an Audit Card under `registry/cards/` MUST pass:

- [ ] **Primary-Source Quote Lock:** Every equation, theorem number, venue, and arXiv ID verified directly against the version-pinned primary-source arXiv PDF/LaTeX (never secondary blogs or LLM summaries).
- [ ] **Two-Axis Attribution Integrity:** `LITERAL_THEOREM_REFUTED` carries an exact numbered theorem/lemma citation (`formal_claim_exists == true`); unproved heuristics use `HEURISTIC_NO_PROOF` + `IMPLICIT_GUARANTEE_BROKEN`; regime extrapolations use `CONDITIONALLY_VALID` + `SCOPE_BOUNDARY_IDENTIFIED`.
- [ ] **Exact Precision & Quantifier Match:** Prose matches Lean quantifiers and floating-point arithmetic exactly (e.g., distinguishing Lean's `< -10 ||∇J||²` spec from exact rational `-4183306709/400000000 = -10.4583 ||∇J||²`; checking IEEE-754 binary32 double-rounding traps).
- [ ] **Prior-Art Honesty:** Explicitly credits classical and recent prior art (e.g., Efron & Morris 1971/72 for James–Stein outlier breakdown; Scarf 1958 / Lo 1987 for sharp truncated-expectation bounds; Salmon et al. 2011 / Connolly et al. 2021 for counter-based SR; Nota & Thomas 2020 for discounted PG curl; `ShangtongZhang/rl-theory-in-lean`, `fabianp/policy-gradient-lean`, `TorchLean`, `CertRL`, Isabelle `MDP-Algorithms`).
- [ ] **Automated CI Pass:** `python3 registry/validate_registry.py --require-reproducers`, `pytest`, `python3 reproducers/run_all.py`, and Lean `verify_all.sh` + external C++ `leanchecker` all exit `0`.
- [ ] **CVD Log:** For living 2025–2026+ works, `author_disclosure_status` accurately reflects disclosure state.

---

## 5. Self-Errata Transparency Log (Leading By Example)

To demonstrate that machine-checked formal verification catches real errors even in our own manuscripts and production code, we publicly log every defect caught by our own Lean 4.36 suite, blinded Fable 5.2 Prover-vs-Refuter pipeline, and internal code-bridge audits:

| Date | Artifact / Scope | Defect Caught By Our Own Formal Verification | Exact Correction Shipped |
| :--- | :--- | :--- | :--- |
| **2026-12-09** | **Our `THM-A1 §8.6 Proposition B` manuscript** | Lean formalization (`A1_PropB_Sterbenz` / `P5_PropB_TightBound`) caught a **`+2.4702%` algebraic omission** (`+u² = 2⁻¹⁶`, `85.9%` of the gap) in our simplified display bound (`1037/1441792` vs sharp `69639609/94489280512` at `u32=0` and `4563921134777/6192449487634432` at `u32=2⁻²⁴`), shifting optimal integer `k* = 22 → 21`. | Logged verbatim in `lean/certificates.json` (`thm_a1_8_6_errata`) and `THM_A1_8_6_ERRATA.md`; manuscript bound tightened. |
| **2026-12-09** | **Our `P3_Thm2_ChainBound_Spec`** (`THM-B9`) | Blinded air-gapped **Fable 5.2** formally **refuted** our own draft Lean spec in Lean 4.36 at `(B = 2, Δ = 3)` because we forgot the hypothesis `Δ < 1` required for `(1 - Δ)^B` nonnegativity! | Added `hΔ : Δ < 1` to the spec and re-verified `P3_Thm2_ChainBound` with `leanchecker` EXIT `0`. |
| **2026-12-09** | **Our `THM-E11` structural-`k` paraphrase** (`KILL-E11-structural-k`) | Exact finite enumeration and Lean proof `Q3_RadixFutureLeakageBias` caught that letting credibility `k` read realized branch splits leaks step-1 actions with exact **`-1/54`** bias — before later illuminating the identical mechanism in BPO Thm 4.1 & TreeRL. | Restricted unbiased `BLUP(k)` strictly to prefix-and-other-sample measurable `k`, preserving exact unbiasedness (`Q3.3` clause 1). |
| **2026-12-10** | **Our `gold_exp3_tier2_lean.json` provenance tag** | Internal hostile red-team audit (`evidence/math_audit_dossiers/lit_redteam_REPORT.md`) caught an attribution leak conflating `THM-C2`'s off-grid FP4+LoRA 42-tie refutation (`C2-K4`) with Fair Cast (`arXiv:2610.41073`) on-grid BF16 absorption. | Corrected all registry cards, Paper `P6`, and README before publication; explicitly certified Fair Cast `256/256` on-grid! |
| **2026-12-10** | **Our own live Halo GPU stack (`9` production bugs)** | Auditing our own `halo-wt-ft-inkling` & `formal_spine` worktrees against our Lean theorems caught: (1) `r3_sspo_switcher.py` claiming exact `THM-E2` LOO while dividing by sample-inclusive `std + eps` (`curl = 0.0575–0.1048`), (2) `spectral_polar.py` `96.6×` Lanczos undershoot (`Inf/NaN`) and `921×` Gram inconsistency, (3) CUDA JSD/RKL missing `_phi_bregman` compensation (`78%–834,937%` drift), (4) stateful SR `18.7%–37.5%` TP shard mismatches (`M8-BUG-1/2/3`), and (5) `propagator.py:353` omitting `L_g²` (`67.7%` RMS underestimate at `γ = 4.26`, proved in Lean `propagator_bug_inkling2_underestimate_gt_67pct`). | Patched in `evidence/patch_kits/` and live commits (`7c30f11e`, `2368e69b`); verified `0` curl and `0/7.08M` TP bit mismatches. |
