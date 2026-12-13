# Errata & Scientific Changelog

`FormalRL-Audit` maintains a transparent log of mathematical corrections, scoping refinements, and attribution updates applied to the verification index, manuscripts, and evidence documents.

---

## v0.7.0 (2026-12-13) — Cooperative Framing, Panel-Caught Precision Fixes & Paired Lean `lake comparator` Specs

### 1. ExGRPO Card & Paper 2 (`papers/exgrpo_counterexample_note.tex`, `registry/cards/exgrpo_2510_02245.json`)
- **Card scoping & de-conflation:** Replaced `REMARK_REFUTED` / `IMPLICIT_GUARANTEE_BROKEN` / `IMPLEMENTATION_DRIFT` with `SCOPE_BOUNDARY_IDENTIFIED` and `REMARK_OVERSCOPED`; updated `cohomological_level.binary` to `L0_EXACT` (noting that ExGRPO's filtered mean-centered binary update equals $\nabla \Phi(P)$ with $\Phi(P) = \frac{P}{4} + \frac{2P-P^2}{8Q_+}$, strictly increasing and preserving the exact optimum) and `bf16` to `NOT_APPLICABLE`; removed AR3PO's `Q2_GatedReweightingPotential` (`-708/125`), KernelForge, and Scarf/Lo conflations from ExGRPO's card.
- **Paper 2 precision fixes:**
  1. Corrected the inaccurate sentence *"mean-centered positive-reward filtering avoids that reversal"*: on **binary** rewards, filtered mean-centering preserves ascent ($g = \nabla \Phi(P)$ with the same maximizer), whereas on **graded** rewards even filtered mean-centering can reverse sign at $K = 2$ (witness $R = (0, 203, 309)$ at the same $p, q$: $\langle g, \nabla J(p) \rangle = -211{,}269/20{,}000 < 0$ vs. on-policy $+128{,}281/10{,}000 > 0$).
  2. Added explicit $K$-dependence and $\varepsilon$-thresholds to Theorem 1: the $R = (0, 1, 10)$ reversal occurs at $K = 2$ (persisting for $\varepsilon < 0.0356$ population std / $0.0503$ Bessel std), flips back to positive ascent ($+2.23 \times 10^{-4}$) at $K = 3$, and retains $94\%$ of on-policy ascent at $K = 8$.
  3. Scoped Proposition 3 explicitly to **unfiltered** replay in both the abstract and proposition statement, noting candidly that (a) under filtered mean-centering, naive peer decoupling is a no-op in expectation, and (b) unclipped trajectory-level IS increases gradient variance (motivating variance-controlled/clipped stratified replay such as `SQ-ExGRPO-Clip`).

### 2. Paper 1 (`papers/graded_grpo_contact.tex`) Precision Refinements
- Added the $O(1/G)$ large-$G$ helicity-decay caveat for length-free graded std-GRPO directly into the Abstract (contrasting with the non-decaying binary $1/|o_i|$ contact form).
- Clarified Section 3 / Theorem 4 wording: replaced `"in practice"` with `"as displayed in DeepSeekMath Eq. (3) and GSPO Eq. (10)"`, renamed `"mean-centered Dr. GRPO, and RLOO"` under $1/|o_i|$ to `"mean-centered/RLOO advantages with 1/|o_i| aggregation"` (avoiding confusion with Dr. GRPO's constant-denominator method), and explicitly reported both population std ($Q_{64}(2/5) \approx 2.0244$) and Bessel std ($2.0085$).
- Expanded Remark 4 (Parameterization/Preconditioner Invariance) with the diagonal-SPD optimizer-split and Hopf D-instability consequence separating contact fields from any integrable $\mu\,\omega = dU$.

### 3. Cooperative Outreach Status & 6 Paired Lean 4.36 `lake comparator` Specs
- Added `"COOPERATIVE_OUTREACH_QUEUED"` to `registry/schema.json` and replaced all 15 occurrences of `"PENDING_AUTHOR_NOTIFICATION"` across `registry/cards/*.json` and `web/data/registry_bundle.json`.
- Softened `README.md` to cooperative co-builder framing (*"Verified Foundations, Exact Scope Boundaries, and Drop-In Improvements for Reinforcement Learning"*) with an explicit Private-First Author Policy.
- Added `lean/ComparatorChallenges/` with 6 minimal, self-contained `import Mathlib` challenge/solution pairs (`TRPO`, `CQL`, `Retrace`, `C51`, `KTO`, `OverlongMasking`), each pairing an exact printed witness with its positive companion theorem and verified via Lean 4.36 `lake comparator --paranoid`.

---

## v0.6.0 (2026-12-13) — Wave-1 Audit Precision & Attribution Corrections

### 1. ExGRPO (`arXiv:2510.02245`) — Appendix D.2 Theorem 1 vs. Accompanying Remark Scoping
- **Files updated:** [`registry/cards/exgrpo_2510_02245.json`](registry/cards/exgrpo_2510_02245.json), [`registry/index.json`](registry/index.json), [`papers/exgrpo_counterexample_note.tex`](papers/exgrpo_counterexample_note.tex), [`README.md`](README.md).
- **Previous state (`v0.5.0`–`v0.5.2`):** The registry card and README tagged ExGRPO `COUNTEREXAMPLE_REFUTED` / `LITERAL_THEOREM_REFUTED`, stating that Appendix D Theorem 1 was "literally false as stated".
- **Correction:** ExGRPO Appendix D.2 **Theorem 1** (*"Unbiasedness of Experiential Gradient"*) conditions on the fresh rollouts $\{o_i\}_{i=1}^{K-1}$ and states that *"the importance-weighted experiential term is an unbiased estimator of the on-policy term, conditioned on the rest of the group members."* Read literally, Theorem 1 is a valid conditional importance-sampling identity for the replayed term alone. What our Lean 4.36 counterexample (`W10_4`, `M4_1`/`M4_2`, $+8061/12500000$ vs. $-15261/156250000$) refutes is the accompanying Appendix D.2 **Remark** (*"with exact importance weights, replay introduces no bias even when the advantage is computed using group-dependent normalization ($\mu_G, \sigma_G$)"*) applied to the combined mixed-group estimator Eq. (11) under $\sigma$-normalized advantages (Eqs. 2, 5). Moreover, ExGRPO's own §3.1/Appendix D.3 implementation follows Dr. GRPO by omitting $\sigma$-normalization (mean-centered only), where unfiltered coupling bias cancels identically while positive-reward filtering ($R > 0$) with unnormalized $p/q$ still produces the exact $1/q_1$ binary tilt (`M4_3`) and graded non-collinearity $\det = -3/500 \neq 0$ (`M4_4`).
- **Resolution:** Added `REMARK_REFUTED` to `registry/schema.json`, re-tagged ExGRPO to `CONDITIONALLY_VALID` with `["REMARK_REFUTED", "IMPLICIT_GUARANTEE_BROKEN", "IMPLEMENTATION_DRIFT"]`, quoted Theorem 1 and the Remark verbatim, and credited POPO (`arXiv:2606.01281`) for qualitatively noting filtered-replay bias.

### 2. DeepSeekMath GRPO (`arXiv:2402.03300`) — Binary Exactness Scoped to Length-Free Aggregation
- **Files updated:** [`registry/cards/grpo_2402_03300.json`](registry/cards/grpo_2402_03300.json), [`README.md`](README.md).
- **Previous state:** Listed `binary: "L0_EXACT"` unconditionally without scoping out DeepSeekMath Eq. (3)'s per-response $1/|o_i|$ length divisor.
- **Correction:** Universal binary Level-0 exactness for all $G \ge 2$ (`W10_2 M2_1`, formally certifying Davis & Recht `arXiv:2510.13651`) holds strictly for **length-free / sequence-level** (or equal-length) aggregation. Literal DeepSeekMath Eq. (3) with $1/|o_i|$ response-length normalization is strictly **Level-2 Frobenius non-integrable** even on pure binary rewards whenever both correct and wrong reward classes contain at least two distinct lengths:
  $$\omega \wedge d\omega = Q_G(p)^2\, dp \wedge dA \wedge dC \neq 0$$
  (exact witness $r=(1,1,0,0)$, $|y|=(1,2,1,3)$, $\pi=(1/5,1/5,3/10,3/10)$ yields $-1/3$ at $G=2$, $-2/3$ at $G=3$, $-1/6$ Bessel $G=2$, and $-25/18$ as $G \to \infty$, with no decay in $G$, extending Schwab `arXiv:2610.14670`'s Level-1 analysis).
- **Resolution:** Updated `binary` to `L2_FROBENIUS_NON_INTEGRABLE` for literal Eq. (3), scoped `L0_EXACT` explicitly to length-free aggregation in `details` and `valid_scope`, cited Davis & Recht (`2510.13651`), SoftmaxGRPO (`2608.09271`), Schwab (`2610.14670`), and Zhang (`2612.14065`), and removed hyperbole ("Miracle") from prose.

### 3. GSPO (`arXiv:2507.18071`) — On-Policy Gradient Carries $1/|y_i|$
- **Files updated:** [`registry/cards/gspo_2507_18071.json`](registry/cards/gspo_2507_18071.json), [`README.md`](README.md).
- **Previous state:** `cohomological_level.details` stated that at exact on-policy initialization ($\pi_\theta = \pi_{\text{old}}$), the first-order gradient matches the sequence-level policy gradient, contradicting `valid_scope` in the same card ($\nabla \log s_i = \frac{1}{|y_i|}\nabla \log \pi_\theta(y_i|x)$).
- **Correction:** Even at $\pi_\theta = \pi_{\text{old}}$, GSPO Eq. (10) carries the $1/|y_i|$ factor and coincides identically with DeepSeekMath GRPO Eq. (3)'s length-normalized gradient, not the unnormalized sequence-level policy gradient. On-policy GSPO therefore shares the exact binary $1/|y_i|$ Level-2 Frobenius contact obstruction ($\omega \wedge d\omega = Q_G(p)^2\, dp \wedge dA \wedge dC$, $-1/3$ at $G=2$, $-25/18$ as $G \to \infty$) under variable lengths, in addition to its off-policy Jensen tempering bias and length-exponential trust-region leak (`W6_3`).
- **Resolution:** Removed the contradictory sentence, updated `binary` and `graded` to `L2_FROBENIUS_NON_INTEGRABLE`, and documented both on-policy and off-policy regimes consistently.

### 4. REINFORCE++ & VAPO (`arXiv:2501.03262`) — Variable-Length Token Whitening & Baseline Variant
- **Files updated:** [`registry/cards/reinforce_pp_vapo_2501_03262.json`](registry/cards/reinforce_pp_vapo_2501_03262.json), [`README.md`](README.md).
- **Previous state:** Listed `binary: "L0_EXACT"` and described OpenRLHF/verl implementations as safe on uniform binary rewards without scoping to equal-length per-sample whitening or noting the REINFORCE++-Baseline variant.
- **Correction:** `W7_2.M2_1`'s zero-curl binary exactness holds strictly for **length-free / equal-length per-sample** global batch whitening. Variable-length token-level whitening as deployed in OpenRLHF and verl breaks binary exactness into Level-2 Frobenius non-integrability ($B=2$ curl $-1/2$; $B=3$ $\omega \wedge d\omega \approx -0.02451$; single-group $G=2$ $-\sqrt{6}/6$; plus a $\beta = 0^+$ discontinuity when $k_1$-KL is placed inside the whitened reward). In addition, REINFORCE++-Baseline (group-mean centering followed by global batch std) is strictly Level-2 Frobenius non-integrable even on pure equal-length binary rewards at every finite batch $B \ge 3, G \ge 2$ ($\omega \wedge d\omega = 8(f_0 f_2 - f_1^2)(p_1-p_2)(p_1-p_3)(p_2-p_3)$, $-0.9505$ at $p=(1/10, 1/2, 9/10)$ for all $\varepsilon \ge 0$).
- **Resolution:** Updated `binary` to `L2_FROBENIUS_NON_INTEGRABLE`, scoped `W7_2.M2_1` strictly to length-free / equal-length per-sample whitening, corrected `code_bridge` entries for OpenRLHF and verl, and removed hyperbole ("MIRACLE").

### 5. DAPO (`arXiv:2503.14476`) — Dynamic Sampling Exterior Derivative & Token-Level Contact Form
- **Files updated:** [`registry/cards/dapo_2503_14476.json`](registry/cards/dapo_2503_14476.json), [`evidence/RL_ERRATA_LANDSCAPE_35.md`](evidence/RL_ERRATA_LANDSCAPE_35.md), [`README.md`](README.md).
- **Previous state:** Stated that multi-prompt Dynamic Sampling on binary rewards had nonzero exterior derivative $d\omega = \sum_x dw(p_x) \wedge dJ_x \neq 0$.
- **Correction:** For binary rewards $J_x = p_x$, each term $w'(p_x)\,dp_x \wedge dp_x$ vanishes identically. Under length-free binary rewards:
  1. **Per-prompt Dynamic Sampling** is **closed** ($d\omega = 0$, Level 0), ascending the distorted potential $\sum_x D(x) H(p_x)$ rather than $\sum_x D(x) p_x$ (`W6_2 M2_2` correctly establishes cross-prompt direction disagreement with $\sum_x p_x$, not a nonzero curl).
  2. **Literal joint Dynamic Sampling** (Eq. 11 / Algorithm 1) cancels per-prompt factors into a global normalizer $Z(\theta) = \sum_x D(x) P_{\mathrm{acc}}(p_x)$, yielding a **Level-1 conformally exact** 1-form with global integrating factor $Z$ (and no ascent reversal under mean-only advantages).
  3. **`W6_2 M2_3`** proves curl $+1/4$ for dividing $dJ$ by a non-collinear shared length denominator $L(x,y)$.
  4. **DAPO's token-level loss $1/\sum_{i=1}^G |o_i|$** (Eqs. 8, 12) is strictly **Level-2 Frobenius non-integrable** on a single binary prompt at every finite $G \ge 2$ when lengths vary in both reward classes ($G=2$ constant $3$-form $8(a-b)(c-d)/((a+c)(a+d)(b+c)(b+d))\,dx_1 \wedge dx_2 \wedge dx_3 = 2/15$ for lengths $(1,2,1,3)$; persists at $G=16$ and survives Dynamic Sampling).
- **Resolution:** Rewrote `cohomological_level`, `valid_scope`, `obstruction_summary`, and `code_bridge` to reflect all four components accurately.

### 6. Historical Errata Landscape (`evidence/RL_ERRATA_LANDSCAPE_35.md`) — Citation & IQL Fixes
- **Gumbel MuZero citation:** Corrected the misattributed `arXiv:2111.01587` (which is Anand et al., *"Procedural Generalization by Planning with Self-Supervised World Models"*). Danihelka et al. (*"Policy improvement by planning with Gumbel"*, ICLR 2022) is published on OpenReview (`bERaNdoegnO`) with no arXiv ID.
- **IQL (`arXiv:2110.06169`) stochastic-transition note:** Removed the inaccurate claim that IQL's expectile conflates lucky stochastic transitions with optimal actions. IQL's separate $V$ network (Eqs. 5–6) takes the $\tau$-expectile over $a \sim \mu(\cdot|s)$ while keeping the transition expectation inside the squared $Q$-loss; Lemmas 1–2, Corollary 2.1, and Theorem 3 hold on finite stochastic restricted-support MDPs within certified $O(1-\tau)$ convergence bounds.
- **Path hygiene:** Removed the local workstation filesystem path reference on line 158.

### 7. Author Disclosure Status & Registry Hygiene
- Added `PENDING_AUTHOR_NOTIFICATION` to `registry/schema.json` and replaced `CVD_SCHEDULED` across all 15 cards (`alp`, `ar3po`, `bpo`, `clip_cov`, `dapo`, `ddca`, `ebpo`, `exgrpo`, `fair_cast`, `gspo`, `rtmc`, `tempo`, `tis_mis`, `treepo`, `zeng_js_rlvr`) so the registry accurately reflects public status prior to author outreach.
- Updated `tests/test_registry.py` with regression assertions covering all corrections above.

---

## Earlier Lean-Caught Self-Errata (`v0.1.0`–`v0.5.2`)

- **`THM-A1 §8.6` (`+2.47%` / $+u^2$ omission):** Lean 4.36 caught a missing $+u^2$ term in our own precision bound, tightening the threshold from $k^* = 22$ to $k^* = 21$ (recorded in `lean/certificates.json`).
- **`P3_Thm2_ChainBound_Spec` ($\Delta < 1$ hypothesis):** Blinded air-gapped proving (`Fable 5.2`) formally refuted our own spec at $(B=2, \Delta=3)$ for omitting the $\Delta < 1$ hypothesis.
- **`Q3_RadixFutureLeakageBias` (`-1/54`):** First caught a future-action leakage flaw in our own structural-$k$ paraphrase before identifying the same mechanism in retrospective tree-forking methods.
- **Internal codebase bugs:** Code-bridge probing caught 9 bugs in our own Halo fork, including a `0.0575` curl bug in `r3_sspo_switcher.py` and a `67.7%` RMS underestimate in `propagator.py`.
