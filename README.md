# FormalRL-Audit

Lean 4.36 formalizations, differential-form diagnostics, and reproduction scripts for reinforcement learning update rules.

## Manuscript

- **Graded and Length-Normalized GRPO Are Not Rescaled Gradients** ([PDF](papers/graded_grpo_contact.pdf) · [LaTeX](papers/graded_grpo_contact.tex) · [arXiv source](papers/arxiv_graded_grpo_contact.tar.gz))
  - Formalizes when group-relative policy updates define an exact gradient ($d\omega = 0$), a conformally exact update ($\omega \wedge d\omega = 0$), or a Frobenius non-integrable contact form ($\omega \wedge d\omega \neq 0$, admitting neither a scalar potential nor an integrating factor).
  - Binary length-free GRPO is exact for all $G \ge 2$ (formalizing Davis & Recht, `2510.13651`); graded GRPO ($m \ge 4$) is Frobenius non-integrable at finite $G$ and decays at $O(1/G)$ to a Level-1 curl form; binary $1/|o_i|$ length-normalized GRPO/GSPO is Frobenius non-integrable for all $G \ge 2$ without decaying as $G \to \infty$.
  - Obstructions pull back through surjective neural layers, verified numerically on `Qwen/Qwen3-4B-Base` and `Qwen/Qwen2.5-1.5B-Instruct` `lm_head.weight` (true unaveraged autoregressive sequence-sum log-probabilities).

## Lean 4.36 Proofs (`lean/ComparatorChallenges/`)

Ten standalone `import Mathlib` challenge/solution pairs (`37` exported theorems; `58–333` line `Challenge.lean` specs; `0` `sorry`; standard axioms `{propext, Classical.choice, Quot.sound}` only), each verified across 6 independent kernels via Lean v4.36.0's `lake comparator --paranoid`:

| Module | Theorems | Scope |
| :--- | :-: | :--- |
| [`GradedGRPOFrobenius`](lean/ComparatorChallenges/GradedGRPOFrobenius/Challenge.lean) | `4` | Binary $1/\|o_i\|$ GRPO/GSPO Frobenius obstruction ($\forall G \ge 2$), $C^2$ submersion lift, batch-mean-length curl, asymptotic graded Vandermonde curl |
| [`UnitSphereTDSharpness`](lean/ComparatorChallenges/UnitSphereTDSharpness/Challenge.lean) | `4` | Finite-dimensional $\gamma^2/4$ off-policy TD bound removing $O(1/\sqrt{k})$ from Gallici et al. (ICLR 2025 Spotlight, `2407.04811`), exact attainment, divergence for $\lambda < \gamma^2/4$, ridge cliff |
| [`KTO`](lean/ComparatorChallenges/KTO/Challenge.lean) | `5` | KTO objective boundary witness (`L_KTO(1/2) < L_KTO(1^-)`) and interior optimum $q^* > 1/2$ |
| [`OverlongMasking`](lean/ComparatorChallenges/OverlongMasking/Challenge.lean) | `4` | Expectation-level identity for masked vs. dropped truncated completions |
| [`OverlongSoftAmplification`](lean/ComparatorChallenges/OverlongSoftAmplification/Challenge.lean) | `3` | Finite-$G$ sign flips and positive drift amplification under `KEEP` + soft penalty vs. `DROP` |
| [`Retrace`](lean/ComparatorChallenges/Retrace/Challenge.lean) | `4` | Off-policy Retrace($\lambda$) non-convergence without common effective step size |
| [`RetraceL2Frontier`](lean/ComparatorChallenges/RetraceL2Frontier/Challenge.lean) | `3` | Exact $\ell_2(d_\pi)$ contraction threshold $\sum_{t=1}^L \gamma^{2t} < 1$ (all finite $L \ge 1 \iff 2\gamma^2 \le 1$) |
| [`C51`](lean/ComparatorChallenges/C51/Challenge.lean) | `3` | $W_2$ counterexamples to Lemma 1 and Lemma 7; $W_p^p$ mixture-convexity repair for Lemma 7 |
| [`PairwiseLOOLowerBound`](lean/ComparatorChallenges/PairwiseLOOLowerBound/Challenge.lean) | `3` | Tight $2K - 3$ deterministic query lower bound vs. 2-query randomized unbiased separation |
| [`USteinNonUniformity`](lean/ComparatorChallenges/USteinNonUniformity/Challenge.lean) | `4` | Exact same-variance `i.i.d.` plug-in shrinkage non-uniformity ($\forall K \ge 2$, matched $s^2 = \mathrm{Var}(X)$) and hold-out dominance |

See [`lean/ComparatorChallenges/README.md`](lean/ComparatorChallenges/README.md) for theorem statements and per-module verification commands.

## Repository Layout

```text
formalrl-audit/
├── papers/               # Graded GRPO manuscript (PDF, LaTeX, BibTeX, arXiv tarball)
├── lean/                 # 10 standalone pure-Mathlib lake comparator modules (37 theorems)
├── rl_audit/             # Python differential-form probe CLI (curl, Frobenius, torch.func.jacrev)
├── reproducers/          # Exact rational witness for graded GRPO contact obstruction
├── experiments/          # Neural pullback scripts/receipts for Paper 1 + KTO EMA check
└── tests/                # Unit tests for rl_audit, torch_probe, and exact reproducer
```

## Quick Verification

```bash
# 1. Exact rational graded GRPO witness (< 0.1 s, Python stdlib)
python3 reproducers/run_all.py

# 2. Python diagnostics and unit tests
pytest -q

# 3. Lean 4.36 build + 6-kernel referee verification (from lean/, with Mathlib v4.36.0 cache)
cd lean && ./scripts/verify_all.sh
```

## Notes

- **AI Tooling Disclosure:** The Lean 4.36 proofs, verification scripts, and manuscript drafts were developed with AI assistance (Gemini and Claude) and checked by the Lean 4.36 kernel, `lake comparator --paranoid`, and direct execution. All claims and artifacts are owned by the repository maintainer.
- **History:** Earlier exploration waves and empirical archives are preserved in git history under tag `v1.0.0`.
- **License:** Apache-2.0 (`LICENSE`).
