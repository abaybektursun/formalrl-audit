# Non-Exact Policy Gradients, Contact Forms, and Quantization-Induced Curl in RLVR: Machine-Checked Obstructions and Zero-Overhead Fixes

> [!NOTE]
> **Historical Snapshot (`v0.9.1`):** This archival document preserves an earlier unified synthesis of the `FormalRL-Audit` project prior to splitting into the standalone arXiv manuscripts and tightening scope calibrations across `v0.6.0–v0.9.1`. For authoritative current claims, Lean 4.36 `ComparatorChallenges` specifications, and retired confounds, see Papers 1–2 ([`graded_grpo_contact.tex`](./graded_grpo_contact.tex), [`exgrpo_counterexample_note.tex`](./exgrpo_counterexample_note.tex)) and [`../ERRATA.md`](../ERRATA.md).

**Author:** Abay Bektursun (Independent Researcher, `abay.tech`)  
**Companion LaTeX Manuscript:** `papers/PAPER_P6_RLVR_CALCULUS.tex` | **BibTeX:** `papers/references.bib`  
**Formal Artifact:** **229 machine-checked RL & RLVR Lean 4.36 theorems** (`16,537` LOC across Waves 1–10 inside our **432-theorem** unified Lean 4.36 verification library, including **49** frozen-spec Waves 1–3 certificates; `0 sorry`, `0 native_decide`, strictly `{propext, Classical.choice, Quot.sound}`, verified by the Lean 4.36 kernel and external C++ `leanchecker`)

---

## Abstract

Reinforcement Learning with Verifiable Rewards (RLVR) is widely used in post-training for reasoning language models through critic-free, group-relative policy updates—including GRPO, Dr. GRPO, DAPO, solve-rate-adaptive length penalties (ALP, DDCA), batch-covariance token detachment (Clip-Cov), off-policy response replay (ExGRPO, AR3PO), and prefix-tree advantage shrinkage (TEMPO, TreePO, BPO, RTMC). In practice, these updates are routinely treated as stochastic gradients of an underlying scalar objective. We show that this assumption breaks systematically—and that the obstruction is governed by a sharp **three-level cohomological hierarchy** for the expected update $1$-form $\omega(\theta)$ on policy space:

- **Level 0 (Exact / Conservative):** $d\omega \equiv 0 \iff \omega = dU$ for a global scalar objective $U(\theta)$.
- **Level 1 (Conformally Exact / Integrable):** $d\omega \neq 0$ (no $C^2$ potential $U$, nonzero loop work $\oint \omega \neq 0$), *yet* $\omega \wedge d\omega \equiv 0$ (admits a positive local integrating factor $\mu\omega = d\Phi$, preserving a continuous-time Lyapunov function $\Phi$—cannot cycle continuously, though it can strictly descend the target objective $U$ and invert optima).
- **Level 2 (Frobenius Non-Integrable / Contact Form):** $\omega \wedge d\omega \neq 0$ (ruling out any local $C^2$ scalar objective $U$ or differentiable nonzero integrating factor $\mu$ with $dU = \mu\omega$ across reparameterizations or SPD preconditioners, while still permitting chart-dependent Lyapunov functions in particular coordinates alongside rotational dynamics and multi-context limit cycles).

Our results expose a universal **binary-versus-graded phase transition** explaining why these obstructions stayed hidden on binary math verifiers, prove that **every simplex curl and Frobenius obstruction transfers verbatim through any $C^2$ submersion (`expSimplex` and overparameterized neural softmax heads)**, and deliver five machine-checked obstructions paired with zero-overhead exact remedies across **229 RL & RLVR Lean 4.36 theorems** (complemented by clearly demarcated Python/SymPy numerical demonstrations). All core obstructions and zero-overhead fixes are further verified directly on open-weight **`Qwen/Qwen3-4B-Base`** (`openai/gsm8k`, `590.8M` exact PyTorch autograd parameters across the top 2 Transformer blocks + RMSNorm + `lm_head`, `2,304` real completions): exact `0.0000` neural curl on binary GRPO (`G=2,4`) vs. `165.5%–215.2%` relative neural curl and Frobenius helicity `+3.85 / +2.60 / +1.20` on graded population-`std` (`ddof=0`) GRPO (`G=2,3,4`); an `87,230×` BF16-RTN neural curl reduction via `THM-H10` Keyed-SR (`99.99%` `down_proj` update washout at `lr=1e-6`); `-47.2%` gradient MSE (`+0.114` mean / `+0.205` min cosine) and exact `0.0000` neural curl via `THM-E9 Theorem LP` vs. naive ALP; and `-35.4%` MSE vs. Clip-Cov via `THM-E13 budget_gate` (`0.908×` LOO).

```mermaid
flowchart TD
    A["RLVR Expected Update 1-Form: ω(θ) = ∑ R̃(τ; θ) dp_θ(τ)<br/>(Submersion Pullback W10.1: d(φ*ω)=φ*(dω), (φ*ω)∧d(φ*ω)=φ*(ω∧dω))"] --> B{"Exterior Derivative dω = 0?"}
    B -- "YES: dω ≡ 0" --> L0["LEVEL 0: EXACT (ω = dU)<br/>• LOO REINFORCE & Dr. GRPO<br/>• Binary GRPO (∀G ≥ 2, pop & Bessel std, ∀ε ≥ 0 — W10.2)<br/>• Binary BF16-RTN LOO (∀G ≥ 2)<br/>• THM-E9 Theorem LP (global B=2 exact — W10.3) & Poly GAP-L1<br/>• THM-H10 Keyed-SR LOO & Decoupled-Baseline Replay (W10.4)"]
    B -- "NO: dω ≠ 0" --> C{"Frobenius 3-Form ω ∧ dω = 0?"}
    C -- "YES: ω ∧ dω ≡ 0" --> L1["LEVEL 1: CONFORMALLY EXACT (μω = dΦ)<br/>• Graded DAPO + Dr. GRPO (1 ctx, J Lyapunov)<br/>• Single-Prompt ALP / DDCA (1/Λ(J) factor; 2D Δ₂ automatically 0)<br/>  ↳ Cannot cycle continuously, yet descends U"]
    C -- "NO: ω ∧ dω ≠ 0" --> L2["LEVEL 2: FROBENIUS NON-INTEGRABLE / CONTACT<br/>• Graded GRPO G=2 (∀R₀<R₁<R₂<R₃, ∀ε≥0): ω∧dω ≡ -2 Pf(M_ε) < 0<br/>• Graded Bessel-std GRPO G=3 (<-9/14) & G=4 (<-1) on R=(0,1,2,3) (W10.2)<br/>• Multi-Prompt B=2 ALP (∀β>0): ω∧dω = β(2β+1)/972 > 0 (W10.3)<br/>• Graded BF16-RTN Plain LOO (Fin 4): ω∧dω = +503,637 / 16,777,216"]
```

---

## 1. Introduction & Master Cohomological Classification

Given a finite trajectory space $\Omega$, differentiable positive policy $p_\theta \in \Delta_{|\Omega|-1}^\circ$ on a real normed space $E$, and $G$ i.i.d. rollouts $\tau_{1:G} \sim p_\theta^{\otimes G}$, any group advantage $A_g = \Psi_g(\tau_1,\dots,\tau_G)$ induces the expected update $1$-form:
$$\omega(\theta) \;=\; \mathbb{E}_{\tau_{1:G} \sim p_\theta^{\otimes G}}\!\left[\frac{1}{G}\sum_{g=1}^G A_g(\tau_{1:G})\,d_\theta \log p_\theta(\tau_g)\right] \;=\; \sum_{\tau \in \Omega} \widetilde{R}(\tau;\theta)\,d_\theta p_\theta(\tau),$$
where $\widetilde{R}(\tau;\theta) := \frac{1}{G}\sum_{g=1}^G \mathbb{E}_{\tau_{-g}}[\Psi_g(\tau_g=\tau, \tau_{-g})]$.

### Table 1: Cohomological Hierarchy of RLVR Estimators, Obstructions & Fixes

| Method / Mechanism | Regime | $d\omega$ | $\omega \wedge d\omega$ | Level / Behavior | Lean 4.36 Theorem ID |
| :--- | :--- | :---: | :---: | :--- | :--- |
| **LOO REINFORCE** (Kool et al. 2019) | Any $R, G \ge 2$ | `0` | `0` | **Level 0** ($\omega = dJ$) | `expectedGroupGrad_loo_exact` |
| **Dr. GRPO** (Liu et al. 2025) | Any $R, G \ge 2$ | `0` | `0` | **Level 0** ($\omega = c\,dJ$) | `W4_2c_UniversalSymmetricRLVRExactness` |
| **GRPO std-norm** (Shao et al. 2024) | Binary $R$, $\forall G \ge 2, \forall\varepsilon \ge 0$ | `0` | `0` | **Level 0** (pop. & Bessel std) | `M2_1_StdNormalizedBinaryExact`, `W4_2b_BinaryGRPO2ExactMiracle` |
| **DAPO + Dr. GRPO** (Yu et al. 2025) | Binary $R$, $B=1$ | `0` | `0` | **Level 0** (exact $\Phi_G(J)$) | Corollary 2.2 |
| **DAPO + Dr. GRPO** | Graded $m \ge 3$, $B=1$ | `≠ 0` (`0.972`) | `0` | **Level 1** ($J$ global Lyapunov) | §2.1 |
| **ALP / DDCA** (Xiang et al. 2025; Peng et al. 2026) | Single prompt ($B=1$) | $-\beta\ell_1 dJ \wedge d\mathbb{E}[L]$ | `0` | **Level 1** (descends $U$, wrong opt) | `E9_NonExactOneForm`, `E9_ConcreteWitness` |
| **ALP / DDCA** (shared $\theta$) | Multi-prompt ($B = 2, \forall\beta > 0$) | `≠ 0` | $\beta(2\beta+1)/972 > 0$ | **Level 2** (Frobenius + Hopf) | `M3_2_TwoContextNaiveExactFrobenius`, `M3_3_TwoContextNaiveUniversalNoPotentialOrIntegratingFactor` |
| **`THM-E9` Theorem LP & Poly `GAP-L1`** | Any $R, L$, $\deg d < G$ | `0` | `0` | **Level 0** (zero-curl fix) | `E9_TheoremLP`, `M3_4_TwoContextExactPotentialGlobal`, `W4_3_PolynomialLengthPrice_GAPL1` |
| **GRPO std-norm ($G=2, \forall\varepsilon \ge 0$)** | Graded $R_0 < R_1 < R_2 < R_3$ on $\Delta_3^\circ$ | $2\sum_{i<j} dp_i\wedge dp_j$ | $-2\operatorname{Pf}(M_\varepsilon) < 0$ | **Level 2** (Contact Form) | `W4_2a_UniversalRegularizedGRPOContactTheorem` |
| **GRPO Bessel-std ($G=3, 4$)** | $R=(0,1,2,3)$ on $\Delta_3^\circ$ | `≠ 0` | `<-9/14` ($G=3$), `<-1` ($G=4$) | **Level 2** (`torch.std`) | `M2_4_SampleStd3NoPotentialOrIntegratingFactor`, `M2_6_SampleStd4NoPotentialOrIntegratingFactor` |
| **Submersion pullback $\phi^*\omega$** | Any $C^2$ surj. $D\phi$ / `expSimplex` | $\phi^*(d\omega)$ | $\phi^*(\omega\wedge d\omega)$ | **Transfers Level 2 to $\theta$** | `M1_4_SubmersionTransfersNoIntegratingFactor`, `M1_6_ExpSimplexTransfersFrobeniusObstruction` |
| **BF16-RTN Plain LOO REINFORCE** | Binary $R$, any $G$ | `0` | `0` | **Level 0** (Bernstein potential) | `W4_1a_GeneralBinaryLOOQuantExact` |
| **BF16-RTN Plain LOO REINFORCE** | $R=(0,1,3)$, $G=4$ | `+1/256` | `0` (2D) | **Non-Exact** (`+1/6912` on `softmax3`) | `W4_1b_rn8_GradedCurlObstruction` |
| **BF16-RTN Plain LOO REINFORCE** | $R=(0,1,3,7)$, $G=4$ | `≠ 0` | `+503637/16777216` | **Level 2** (Quantization Curl) | `W4_1c_rn8_FrobeniusNonIntegrable` |
| **Keyed SR (`THM-H10`) LOO** | Any $R, G \ge 2$ | `0` | `0` | **Level 0** (Exactness Restored) | `W4_1d_KeyedSRRestoresExactGradient`, `W4_1d_KeyedSRZeroCurl` |
| **ExGRPO literal mixed IS** (Zhan et al. 2026) | $R=(0,1,10)$, exact $W(o^*)=p/q$ | rev. | — | **`+8061/12500000` vs `-15261/156250000`** | `M4_2_MixedGroupExactISSignReversalWitness` |
| **ExGRPO decoupled baseline** | Any normalized $p$, $q>0$, $R$ | `0` | `0` | **Level 0** ($E_{\mathrm{decoupled}}=\nabla J$) | `M4_5_DecoupledBaselineExactUnbiased` |
| **AR3PO Opt. II** (Zhang et al. 2026) | Binary vs. Graded $R$ | `0` / rev. | `0` / rev. | **Level 0** vs. `-354/1,220,703,125` (`-708/125 ‖∇J‖²`) | `Q2_GatedReweightingPotential` |
| **Clip-Cov Detachment** (Cui et al. 2025) | Binary $R$, $G=4$ ($r=0.25$) | rev. | — | Drift `±6381/320000` at $\nabla J=0$; `-10.4583 ‖∇J‖²` | `Q2_CovarianceGateReversal` |
| **Prefix-Tree `BLUP(k)`** | $\forall G \ge 3, \forall k \ge 0$ | `0` (unbiased) | `0` | Universal MSE loss vs. LOO | `Q3_UniformShrinkageImpossibility` |
| **Split-Dependent Tree `k`** | $G=3$ binary tree | biased | — | Exact **`-1/54`** leakage bias | `Q3_RadixFutureLeakageBias` |

---

## 2. Exact Cohomology, Graded GRPO Contact Forms, and Neural Pullback Transfer (`W4.2`, `W10.1`, `W10.2`)

### Theorem 2.1 (Universal Exactness Characterization — `W4_2c`)
1. **Sufficiency ($\forall G \ge 2$, arbitrary Banach space $E$; `W4_2c_UniversalSymmetricRLVRExactness`):** If $A_g(\tau) = H(\tau) - \beta_g(\tau)$ where $H \in \operatorname{Sym}^G(\Omega)$ is totally symmetric in all $G$ rollouts and $\beta_g$ is $\tau_{-g}$-measurable, then both the group average and every individual rollout have exact expectation $d_\theta(\frac{1}{G}\mathbb{E}_{p_\theta^{\otimes G}}[H(\tau)])$.
2. **Complete `iff` Equivalence at $G = 2$ on $\Delta_n^\circ$ (`W4_2c_G2_ExactEquivalence`, `W4_2c_G2_LocalToGlobalEquivalence`):** The following are equivalent for any pairwise advantage $\psi$:
   - **(a)** $\psi(i,j) = H(i,j) - \beta(j)$ with $H$ symmetric ($H(i,j)=H(j,i)$) and $\beta$ peer-only;
   - **(b)** $\omega_\psi$ is globally $C^2$-exact on $\Delta_n^\circ$;
   - **(c)** $\omega_\psi$ is locally $C^2$-exact at *some* single interior point $x \in \Delta_n^\circ$.

### Corollary 2.2 (Universal $\forall G \ge 2$ Binary-Reward Exactness — `W10_2` Part A & `W4_2b`)
Prior works by Mroueh (2025, `arXiv:2503.06639`) and Vojnovic & Yun (2025, `arXiv:2502.18548`) established single-context binary GRPO proportionality. Wave 10 (`PureMathWave10.M2`) machine-checks universal binary-reward exactness across **all** $G \ge 2$, **all** finite outcome spaces, **all** peer-symmetric binary weightings, and **both** population-std (`ddof = 0`) and Bessel-std (`ddof = 1`, matching `torch.std`):
- **`M2_1_UniversalBinaryExactPotential` & `coeff_bin_eq_iid_expectation`:** For every $G \ge 2$, every finite outcome space $\mathrm{Fin}\,m$, every binary payoff $b : \mathrm{Fin}\,m \to \mathrm{Bool}$, and every peer-symmetric weighting $w : \mathrm{Bool} \to \mathbb{N} \to \mathbb{R}$, the induced i.i.d. expected $1$-form $\omega_{\mathrm{bin}}$ has the explicit global smooth degree-$G$ polynomial potential $\Phi_{\mathrm{bin}}(G,w) \circ J_{\mathrm{bin}}(b)$ in free simplex coordinates.
- **`M2_1_StdNormalizedBinaryExact`:** Instantiates global **Level 0** exactness for **both** population-std (`ddof = 0`) and Bessel-corrected sample-std (`ddof = 1`) GRPO for every $G \ge 2$ and every $\varepsilon \ge 0$.
- **Explicit Constant Scaling at $G \in \{2, 3\}$ (`W4_2b_BinaryGRPO2ExactMiracle`, `W4_2b_BinaryGRPO3ExactMiracle`):** On arbitrary Banach spaces $E$ with exact `Real.sqrt` and any $\varepsilon \ge 0$,
  $$\omega_{\mathrm{GRPO}, G=2, \varepsilon} = \frac{1/2}{1/2 + \varepsilon}\,dJ, \qquad \omega_{\mathrm{GRPO}, G=3, \varepsilon} = \frac{2/3}{\sqrt{2/9} + \varepsilon}\,dJ.$$

### Theorem 2.3 (Universal $G=2$ Pfaffian Contact-Form Theorem of Graded GRPO — `W4_2a`)
For any $4 \times 4$ skew-symmetric matrix $M$, $\omega_M \wedge d\omega_M \equiv -2\,\operatorname{Pf}(M)\,dp_0 \wedge dp_1 \wedge dp_2$ everywhere on $\Delta_3^\circ$ (`skew4_frobenius_eq_neg_two_pfaffian`).
For **$G = 2$ on $\Delta_3^\circ$**, for **every** strictly ordered 4-level graded reward $R_0 < R_1 < R_2 < R_3$ and **every** stabilizer $\varepsilon \ge 0$, regularized GRPO std-normalization $A_{\mathrm{GRPO},\varepsilon}(r_1,r_2) = \frac{(r_1-r_2)/2}{|r_1-r_2|/2 + \varepsilon}$ satisfies:
1. **Standard Contact Form ($\varepsilon = 0$; `W4_2a_GradedGRPOContactFormTheorem`):**
   $$d\omega_{\mathrm{GRPO}} = 2(dp_0\wedge dp_1 + dp_0\wedge dp_2 + dp_1\wedge dp_2), \qquad \omega_{\mathrm{GRPO}} \wedge d\omega_{\mathrm{GRPO}} \equiv -2\,dp_0 \wedge dp_1 \wedge dp_2 \neq 0.$$
2. **Universal Regularized Obstruction ($G=2, \forall \varepsilon \ge 0$; `W4_2a_UniversalRegularizedGRPOContactTheorem`):** Clearing the 6-factor denominator in $a=R_1-R_0, b=R_2-R_1, c=R_3-R_2, t=2\varepsilon$ yields an all-positive polynomial numerator, proving $\operatorname{Pf}(M_\varepsilon) > 0$ and $\omega_\varepsilon \wedge d\omega_\varepsilon < 0$ **everywhere on $\Delta_3^\circ$** (explicitly `= -143/210` at $\varepsilon = 1/2, R=(0,1,3,7)$, `W4_2a_PositiveEpsWitness`).
3. **No Potential, No Integrating Factor (`no_integrating_factor_of_nonzero_frobenius`):** Neither a local $C^2$ scalar objective $U$ nor *any* differentiable nonzero integrating factor $\lambda$ exists near any interior policy.

### Theorem 2.4 ($G=3$ and $G=4$ Graded Bessel-`std` GRPO Frobenius Non-Integrability — `W10_2` Parts B–C)
Directly addressing practical PyTorch implementations (`torch.std` defaults to Bessel correction `ddof = 1`, dividing by $G-1$) at group sizes $G \ge 3$ on $R = (0, 1, 2, 3)$ at the barycenter $x_{\mathrm{unif}} = (\frac{1}{4}, \frac{1}{4}, \frac{1}{4}) \in \Delta_3^\circ$:
1. **$G = 3$ Exact Closed Form (`M2_2_SampleStd3ExactFrobeniusValue`, `M2_3_SampleStd3FrobeniusStrictlyNegative`, `M2_4_SampleStd3NoPotentialOrIntegratingFactor`):**
   $$\mathrm{frob}_3(\omega_3, x_{\mathrm{unif}}) = -\frac{9}{14} - \frac{2}{7}\sqrt{7} - \frac{1}{14}\sqrt{21} < -\frac{9}{14} < 0 \quad (\approx -1.72611),$$
   ruling out both any local $C^2$ potential and any local nonvanishing $C^1$ integrating factor.
2. **$G = 4$ Certified Bound (`M2_5_SampleStd4FrobeniusStrictlyNegative`, `M2_6_SampleStd4NoPotentialOrIntegratingFactor`):**
   $$\mathrm{frob}_3(\omega_4, x_{\mathrm{unif}}) < -1 < 0 \quad (\text{numerically } \approx -1.64719),$$
   again ruling out both any local $C^2$ potential and any local nonvanishing $C^1$ integrating factor.

**Python/SymPy Numerical Demonstrations (Not Lean Theorems):** At $G=3, \varepsilon=0$ on $R=(1, \frac{1}{2}, 0)$, SymPy gives curl `-2√2/27 ≈ -0.1048`; on a graded jackpot bandit ($0.49$ safe vs. $10$ w.p. $0.05$, $G=4$), GRPO std-norm numerically reverses ascent to **`-137.90 ||∇J||²`**; and under Muon spectral orthogonalization ($\|D\mathrm{Polar}(G)\|_{F\to F} = 1/\sigma_{\min}$), a diagonal matrix numerical test (`m=100, κ=50`, `2.5%` tail-aligned perturbation) keeps Euclidean SGD ascending (`cos = +0.970`) while flipping Muon to descent (`cos = -0.096`).

### Theorem 2.5 (Neural Parameterization Pullback Theorem — `W10_1`, `PureMathWave10.M1`)
Wave 10 Module `W10_1` proves in full Banach-space generality that **no $C^2$ submersion can cure a simplex curl or Frobenius obstruction**:
- **Pullback Naturality (`M1_1_PullbackExteriorDerivEq`, `M1_2_PullbackFrobeniusEq`):** For any $C^2$ map $\phi : E \to F$ between real normed spaces and any differentiable $1$-form $\omega$, $d(\phi^*\omega) = \phi^*(d\omega)$ and $(\phi^*\omega)\wedge d(\phi^*\omega) = \phi^*(\omega \wedge d\omega)$.
- **Submersion Transfer (`M1_3_SubmersionTransfersNoC2Potential`, `M1_4_SubmersionTransfersNoIntegratingFactor`):** Whenever $D\phi(x_0) : E \to F$ is surjective, $d\omega_{\phi(x_0)} \neq 0$ rules out any local $C^2$ potential for $\phi^*\omega$, and $(\omega \wedge d\omega)_{\phi(x_0)} \neq 0$ rules out both any local $C^2$ potential and any local differentiable (in particular $C^1$) nonvanishing integrating factor near $x_0$.
- **Softmax & Neural Head Transfer (`M1_5_ExpSimplexMapSurjective`, `M1_6_ExpSimplexTransfersFrobeniusObstruction`):** `expSimplex : ℝ^{n+1} → Δ_n°` is $C^2$ with surjective differential at every logit vector $z \in \mathbb{R}^{n+1}$. Every simplex Frobenius obstruction (graded GRPO at $G=2,3,4$ and BF16-RTN quantization curl) therefore transfers verbatim to logit space and to parameter space $\theta$ of any overparameterized neural softmax head with surjective $D\phi(\theta_0)$.

---

## 3. Adaptive Length Penalties, Multi-Context Level-2 Frobenius & `GAP-L1` Closure (`THM-E9`, `W4.3`, `W10.3`)

**Calibrated Literature Scope:** **ALP** (Xiang et al., NeurIPS Workshop 2025, `arXiv:2506.05256`) and **DDCA** (Peng et al., `arXiv:2602.02099`) scale linear length penalties by empirical solve rate. By contrast, **Kimi k1.5** (`arXiv:2501.12599` §2.3.3) uses self-inclusive group min/max length scaling (without solve-rate multiplication), and **LASER-D** (Liu et al., ICLR 2026, `arXiv:2505.15612`) uses a dynamic step-function threshold bonus $\alpha\mathbf{1}[y=y^*]\mathbf{1}[L \le L_A]$.

### Theorem 3.1 (Non-Exactness of Frozen-Weight Length Penalties — `Wave1/E9`)
Even stripping self-inclusion and clipping to pure LOO $A_g^{\mathrm{naive}} = (R_g - b_{R,g}) - \beta(\ell_0 + \ell_1\bar{R}_{-g})(L_g - \bar{L}_{-g})$ yields $\omega_{\mathrm{naive}} = dJ - \beta(\ell_0 + \ell_1 J)\,d\mathbb{E}[L]$ (`E9_NaiveFieldExpectation`), with Schwarz/Clairaut exterior derivative $d\omega_{\mathrm{naive}} = -\beta\ell_1\,dJ \wedge d\mathbb{E}[L] \neq 0$ (`E9_NonExactOneForm`), witnessed on `softmax3` with $R=(1,0,0), L=(1,2,3)$ where $(dJ \wedge d\mathbb{E}[L])(0,0) = -1/27$ (`E9_ConcreteWitness`).

| Adaptive Length Rule ($G=3, \beta=0.2$) | Curl at `(0.2, -0.3)` | Closed-Loop Work $\oint_{\|\theta\|=1}$ | Exact Gradient? |
| :--- | :---: | :---: | :---: |
| **`THM-E9` Theorem LP (exact chain-rule LOO)** | `0` (`2.08e-11` FD) | `+2.78e-17` | **YES ($dU$)** |
| Naive LOO length penalty | `+6.9622e-03` | `+1.9891e-02` | NO |
| Published ALP (`max(p_incl, 1/G)`) | `+2.8707e-03` | `+6.6977e-03` | NO |
| LOO-weighted ALP (`max(R̄_{-g}, 1/G)`) | `+4.2346e-03` | `+1.1096e-02` | NO |
| Kimi k1.5 (min/max group scaling) | `-6.9178e-03` | `-2.0093e-02` | NO |
| LASER-D (solve-rate step threshold) | `+8.6121e-03` | `+2.0093e-02` | NO |

### Single-Prompt Level 1 vs. Multi-Prompt Level 2 Frobenius Theorem (`W10_3`) & Hopf Cycles
- **Single prompt ($B=1$):** On a 2D simplex (such as single-prompt 3-outcome ALP on $\Delta_2^\circ$), *every* $3$-form vanishes automatically by dimension ($\Lambda^3(\mathbb{R}^2) = 0$). Even in higher dimensions, $\Lambda(J) = \beta(\ell_0 + \ell_1 J) > 0$ provides the exact integrating factor $1/\Lambda(J)$ and strict Lyapunov function $\Psi = \frac{1}{\beta\ell_1}\ln(\ell_0+\ell_1 J) - \mathbb{E}[L]$ ($\omega\wedge d\omega \equiv 0$), so **continuous single-prompt flow cannot cycle**—yet still descends $U$ ($\cos = -0.9906$, $\Delta U = -0.00277$) and inverts optima ($p_0 = 7/12$ vs. true $p_0^* = 1/8$).
- **Theorem 3.2 (Machine-Checked Multi-Context $B=2$ Shared-Parameter ALP Level-2 Frobenius — `W10_3`, `PureMathWave10.M3`):** On $\mathbb{R}^3$ with two 3-outcome exponential-family contexts sharing $\theta_1$ ($R_1=(1,0,0), L_1=(1,2,3)$ and $R_2=(1,0,0), L_2=(3,1,2)$):
  - `M3_1_TwoContextNaiveExactValuesAtZero` & `M3_2_TwoContextNaiveExactFrobenius`: At $\theta = 0$ for every $\beta \in \mathbb{R}$, $\omega_{\mathrm{naive}}(\beta)_0 = ((2+\beta)/18, (1-\beta)/18, (-1+\beta)/18)$, $(c_{12}, c_{20}, c_{01}) = (\beta/54, 0, \beta/54)$, and exact Frobenius $3$-form
    $$\mathrm{frob}_3(\omega_{\mathrm{naive}}(\beta), 0) \;=\; \frac{\beta(2\beta + 1)}{972}.$$
  - `M3_3_TwoContextNaiveUniversalNoPotentialOrIntegratingFactor` (+ `M3_3_corollary_noLocalPotential`): For **every** $\beta > 0$, $\mathrm{frob}_3(\omega_{\mathrm{naive}}(\beta), 0) > 0$, ruling out **both** any local $C^2$ scalar potential and any local nonvanishing differentiable ($C^1$) integrating factor near $\theta = 0$.
  - `M3_4_TwoContextExactPotentialGlobal`: Product-rule `Theorem LP` (`U_exact`) satisfies exact `HasFDerivAt`, `curl3 = 0`, and `frob3 = 0` **globally** for all $\beta \in \mathbb{R}$ and all $\theta \in \mathbb{R}^3$.
- **Python/SymPy Numerical Dynamical Demonstration (Not a Lean Theorem):** On a $B=3$ KL-regularized shared-parameter system ($\beta L_{\max} = 0.90 < 1$), $D\omega_{\mathrm{naive}}(0)$ has unstable spiral eigenvalues **`+0.0251 ± 0.0860i`**, converging from both inside ($r_0=0.15$) and outside ($r_0=0.85, 1.20$) onto the same stable Hopf limit cycle ($r \in [0.4759, 0.6104]$, work $\oint \omega \cdot d\theta = +0.1253$) and executing **`5.99` full orbital revolutions** in discrete $G=4$ LOO SGD—while `Theorem LP` ascends monotonically (`min dU = +3.20e-10`) to the exact optimum.

### Theorem 3.3 (Zero-Curl Polynomial Solve-Rate Length Price — `E9_TheoremLP`, `W4_3_PolynomialLengthPrice_GAPL1`)
For any degree $d \in \mathbb{N}$, $G \ge d+1$, polynomial $P(J) = \sum_{k=0}^d c_k J^k$, and $\tau_{-g}$-measurable baselines $b_{R,g}, b_{L,g}$, the disjoint-peer U-statistic advantage
$$A_g^{\mathrm{LP},d} = \left(1 - \beta\sum_{k=1}^d k c_k \widehat{J^{k-1}L}_{-g}\right)(R_g - b_{R,g}) - \beta\left(c_0 + \sum_{k=1}^d c_k \widehat{J^k}_{-g}\right)(L_g - b_{L,g})$$
is an exact **Level 0** gradient of $U = J - \beta P(J)\mathbb{E}[L]$ at zero extra rollout cost, reducing pointwise to `THM-E9` at $d=1$ (`W4_3_deg1_recovers_THM_E9`).

**Live Halo Integration:** Deployed in Halo V8.0/V8.1 (`v7_reward.py`, lines 268–332) with `err_vs_lean == 0.0` and analytic curl `≤ 5.55e-17` (while our audit caught and patched a latent std-norm curl bug in `r3_sspo_switcher.py`: `0.0575–0.105 → ≤ 1.11e-16`).

---

## 4. Quantization-Induced Curl & Keyed Stochastic Rounding Restoration (`W4.1` + `THM-H10`)

Applying a deterministic quantizer $Q : \mathbb{R} \to \mathbb{R}$ to plain LOO advantages induces effective reward $\widetilde{R}_Q(\tau;\theta) = \mathbb{E}_{\tau_{-g}}[Q(R(\tau)-\bar{R}_{-g})]$ (`expectedGroupGrad_quantLOO`) and exterior derivative $d\omega_Q = \sum_\tau d_\theta \widetilde{R}_Q(\tau;\theta) \wedge dp_\theta(\tau)$.

### Theorem 4.1 (Binary Exactness vs. BF16 RTN Level-2 Curl — `W4_1a`, `W4_1b`, `W4_1c`)
1. **Binary Rewards (`W4_1a_GeneralBinaryLOOQuantExact`):** For $R \in \{0,1\}$, *every* deterministic quantizer $Q$ and every $G \ge 2$ remains **Level 0 Exact** ($d\omega_Q \equiv 0$, explicit degree-$G$ Bernstein potential).
2. **Graded `Fin 3`, $R=(0,1,3)$, $G=4$ (`W4_1b_rn8_GradedCurlObstruction`):** Exact $(1,8,7)$ BF16 RTN (`rn8`) induces exact simplex curl **`+1/256`** at uniform $p=(1/3)^3$, pullback curl **`+1/6912`** at `softmax3(0,0)`, and rules out any local $C^2$ scalar objective.
3. **Graded `Fin 4`, $R=(0,1,3,7)$, $G=4$ (`W4_1c_rn8_FrobeniusNonIntegrable`):** At uniform $p=(1/4)^4$, BF16 RTN jumps straight to **Level 2 Frobenius Non-Integrable**:
   $$\omega_{\mathrm{BF16}} \wedge d\omega_{\mathrm{BF16}}\Big|_{p=(1/4)^4} = +\frac{503{,}637}{16{,}777{,}216}\,dp_0 \wedge dp_1 \wedge dp_2 \approx +3.002\times 10^{-2}\,dp_0 \wedge dp_1 \wedge dp_2 \neq 0,$$
   transferring verbatim to logit and neural parameter space via Theorem 2.5 (`W10_1`).

### Theorem 4.2 (Keyed SR Cohomological Restoration — `W4_1d`)
For $k$-bit uniform stochastic rounding (`srGrid k g x ξ`, rounding up iff $2^k \mathrm{frac}(x/g) + \xi \ge 2^k$), $\mathbb{E}_\xi[\mathrm{SR}_{k,g}(x,\xi)] = g(\lfloor x/g\rfloor + \lfloor 2^k\mathrm{frac}(x/g)\rfloor/2^k)$ satisfies $0 \le x - \mathbb{E}_\xi[\mathrm{SR}] < g/2^k$ universally and equals $x$ identically on every $k$-bit subgrid—including all FP32→BF16 values at $k=16$ (`onSubgrid_fp32_to_bf16`, `W4_1d_THM_H10_SRUnbiased`). Applied to LOO advantages, keyed SR restores **$\omega_{\mathrm{SR}} = dJ$ and $d\omega_{\mathrm{SR}} \equiv 0$ identically** across all finite $\Omega$, all Banach spaces $E$, all rewards $R$, and all $G \ge 2$ (`W4_1d_KeyedSRRestoresExactGradient`, `W4_1d_KeyedSRZeroCurl`).

| Estimator & Reward ($\theta_0=(0.3,-0.4)$, $r=0.5$ loop) | Quantizer | Curl at $\theta_0$ | Loop Work $\oint_{r=0.5}$ |
| :--- | :--- | :---: | :---: |
| LOO, Binary $R=(1,0,0), G=4$ | BF16 RTN | `6.94e-12` (zero) | `+4.51e-17` |
| LOO, Graded $R=(0,1,1.37), G=3$ | BF16 RTN | **`+2.070e-04`** | **`+1.532e-04`** |
| LOO, Graded $R=(0,1,1.37), G=4$ | BF16 RTN | **`+6.604e-05`** | **`+5.209e-05`** |
| LOO, Graded $R=(0,1,1.37), G=4$ | `THM-H10` SR ($k=4 / 8$) | `-8.12e-6 / -7.88e-7` | `-5.77e-6 / -5.69e-7` |
| LOO, Graded $R=(0,1,1.37), G=4$ | **`THM-H10` SR ($k=16$)** | **`-6.745e-10` (`98,000×` cut)** | **`-4.693e-10`** |
| `Theorem LP`, $R=(1,0,0), L=(1,2,3), G=4$ | BF16 RTN (out / in+out) | `+1.76e-5 / -5.87e-5` | `+1.36e-5 / -4.38e-5` |
| `Theorem LP`, $R=(1,0,0), L=(1,2,3), G=4$ | **`THM-H10` SR ($k=16$)** | **`+5.690e-10` (FP32 floor)** | **`+4.131e-10`** |

*(Additional hardware links: `Q1` BF16 tie-flips × `THM-E3` Clip-Cov produce a `1/r` vortex-sheet curl singularity reaching `-7.977e+3` at `r=1e-6`; `THM-B9` truncating block-FMA accumulator curl `+2.14e-8` is cut `5.5×–28×` by 128-tile FP32 promotion.)*

---

## 5. Mixed-Group Replay Scope Boundary (ExGRPO), Covariance Detachment & Staleness-Guard Impossibility (`THM-E3`, `Q2`, `W10.4`)

### Theorem 5.1 (Mixed-Group IS Bias, Graded-Reward Reversal & Decoupled Fix — `W10_4`, `PureMathWave10.M4`)
ExGRPO Appendix D.2 Theorem 1 (`arXiv:2510.02245`, ICLR 2026) proves a valid conditional single-term unbiasedness identity for the replayed rollout given the fresh rollouts and is **not** refuted here; rather, its accompanying Appendix D.2 Remark overscopes unbiasedness to the combined mixed-group update under shared $(\mu_G, \sigma_G)$ normalization. Wave 10 (`W10_4`) formalizes the exact Paper 2 (`exgrpo_counterexample_note.tex`) scope boundary in Lean 4.36—proving a $K=2$ graded-reward sign reversal under std-normalization with exact $W(o^*) = p/q$ and **zero buffer selection** (whereas variance-free mean-centering cancels unfiltered coupling bias, and filtered binary rewards preserve ascent via an exact potential):
1. **Exact Mixed-Group Bias Identity (`M4_1_MixedGroupExactBiasIdentity`):** Even with exact $W(o^*) = p/q$ and full-support $q > 0$,
   $$E_{\mathrm{mixed}}(A, p, q, R)_k - E_{\mathrm{pure}}(A, p, R)_k = \frac{1}{2}\sum_{a,b} (q_b - p_b)\,p_a\,A(R_a, R_b)\,s_p(a)_k.$$
2. **Exact Rational Downhill Reversal (`M4_2_MixedGroupExactISSignReversalWitness`):** On $R=(0,1,10)$ with $p=(1/50, 97/100, 1/100)$ and stale $q=(49/50, 1/100, 1/100)$ ($\|\nabla J\|^2 = 652143/50000000 \approx 0.01304$), pure on-policy GRPO strictly ascends (**`+8061/12500000 > 0`**) while literal mixed-group exact-$W(o^*)$ ExGRPO strictly reverses downhill (**`-15261/156250000 < 0`**).
3. **Correctness-Filtered Mean-Only Distortion (`M4_3_FilteredMeanOnlyBinaryTilt`, `M4_4_FilteredMeanOnlyGradedNonCollinear`):** Stripping std-normalization ($A_{\mathrm{mean}}(r_1,r_2) = (r_1-r_2)/2$) and filtering $o^*$ onto $\{R > 0\}$ yields exact binary tilt **`((1 - p₁)/(4q₁) + 1/4) ∇J`** and graded non-collinearity on $R=(0,1,2)$ (**`det = -3/500 ≠ 0`**).
4. **Exact Decoupled-Baseline Fix (`M4_5_DecoupledBaselineExactUnbiased`):** Centering both the IS-weighted replayed draw and the fresh draw by independent fresh peers $y \sim p$ restores **$E_{\mathrm{decoupled}}(p, q, R) = \nabla J(p, R)$ identically** for all normalized $p$, $q > 0$, and $R$.

### Theorem 5.2 (Exact Gated Replay Potential & AR3PO Binary/Graded Dichotomy — `Q2_GatedReweightingPotential`)
All-zero-gated replay satisfies $\mathbb{E}[U_{\mathrm{gated}}] = \nabla J + a P_0^G \Gamma + b P_0^{G-1}\nabla P(R > 0)$.
- **AR3PO Option II (`arXiv:2509.25808v2`):** Certified **Level 0 direction-exact on binary rewards** (ascending concave $\Phi(J) = J - \frac{b}{G}(1-J)^G$, $\Phi' \ge 1$, generalizing ARG Prop. D.2 to arbitrary staleness $k>0$), **yet reverses strictly downhill on graded rewards**: on $p=(1/5,2/5,2/5), R=(499/1000,1,0), G=4, b=833/4000$, exact absolute expected update is `(354/390625, -354/390625)` vs. true `∇J = (-1/6250, 1/6250)` (absolute bias drift `(833/781250, -833/781250)`, inner product **`-354/1,220,703,125 ≈ -2.90e-7`**), giving normalized projection **`-708/125 = -5.664 ||∇J||²`** (Lean `< -5 ||∇J||²`, suboptimality ceiling $b/G$).

### Theorem 5.3 (Clip-Cov Batch-Covariance Detachment Reversal — `Q2_CovarianceGateReversal`)
Cui et al. (`arXiv:2505.22617`) derive first-order entropy formulas without claiming unbiasedness or $\langle\mathbb{E}[U],\nabla J\rangle \ge 0$, and KL-Cov vanishes on-policy; for Clip-Cov-style top-1 detachment ($r=0.25, G=4$, binary rewards, $p_0=9/10, q=(51/100, 49/100)$, true $\nabla J_0 = +9/5000$), kernel-checked 256-tuple enumeration proves exact absolute expected update `-37649760381/2000000000000` (inner product **`-338847843429/5000000000000000 ≈ -6.78e-5`**), normalized ratio **`-4183306709/400000000 = -10.4582667725 ||∇J||²`** (Lean `< -10 ||∇J||²`; `nat` hits `-17.3236`), plus stationary flat-payoff drift **`±6381/320000`** when $\nabla J = 0$.

> **Note on `‖∇J‖²`-Normalized Reversal Ratios:** Because gated or detached fields retain nonzero bias drift even at stationarity ($\nabla J = 0$, e.g., `±6381/320000` for Clip-Cov and `±833/781250` for AR3PO), the normalized projection ratio $\langle \mathbb{E}[U], \nabla J\rangle / \|\nabla J\|^2$ is unbounded as $\|\nabla J\| \to 0$. We therefore pair every normalized ratio with exact absolute finite-witness values; notably, literal ExGRPO (`M4_2`) reverses at a well-conditioned non-stationary point (`‖∇J‖² ≈ 0.01304`).

### Theorem 5.4 (Scarf 1958 / Lo 1987 Frontier & Guard Impossibility — `Q2_TruncationFrontierAndGuardImpossibility`)
Over all nonnegative laws $X \ge 0$ with $\mathbb{E}[X]=1, \operatorname{Var}(X)=V$,
$$\sup \mathbb{E}[(X-c)^+] = B(c,V) := \begin{cases} \frac{1}{2}\bigl(\sqrt{V+(c-1)^2}-(c-1)\bigr), & V \le 2c - 1, \\ 1 - \frac{c}{1+V}, & V > 2c - 1 \end{cases}$$
(originating over $X\ge 0$ in **Scarf 1958 §2** and **Lo 1987 JFE**; **Gallego & Moon 1993 Lemma 1** gives only the unconstrained interior branch). Furthermore, for **every** $(\sigma^2_{\max}, c, \eta, N, \delta)$, there exists a two-point positive law $X$ evading both population log-variance $\operatorname{Var}(\log X) \le \sigma^2_{\max}$ and $N$-draw threshold screening w.p. $\ge 1-\delta$ while losing $\mathbb{E}[(X-c)^+] \ge \eta$ (e.g., `0.90 ≥ 0.80` at $\sigma^2_{\max}=0.3574, N=32$).

### Realistic KernelForge Benchmarks & `THM-E13 budget_gate`
- **Safe-vs-Fused Triton Kernel Dilemmas:** On hard prompts ($P_0 \in [0.60, 0.79]$), AR3PO reverses at $G=4$ (**`-1.00, -1.22, -16.38`**) and $G=8$ (**`-2.80`**), recovering at $G=16$ via $P_0^{G-1}$.
- **120-Prompt KernelForge Ensemble ($R \in \{0\}\cup[0.5,2.5]$):** ExGRPO naive-IS inflates median MSE/LOO by **`4.80× / 3.59× / 1.62×`** ($G=4/8/16$) even at $k=0$; Clip-Cov reverses `0%` mid-training at $r=2\times 10^{-3}$ (reversing late-stage when $\|\nabla J\|=O(r)$), `2.5–3.3%` at $r=0.05$, and `8.3–21.7%` at $r=0.25$. **`THM-E13 budget_gate` ($\rho=0.10$)** achieves **`0.0%` reversals, `min cos = +0.9935`, median MSE/LOO `1.000`** across all 360 prompt×$G$ pairs.

---

## 6. Prefix-Tree Shrinkage Impossibility & Future-Branch Leakage (`THM-E11`, `Q3`, `W5–W7`)

**Calibrated Literature Scope:**
- **EBPO** (Han et al. 2026, `arXiv:2602.05165`): **Theorem 3.3 IS mathematically valid for unweighted baseline-estimation MSE** of per-prompt means under a Gaussian prior (and Thm 3.2's all-fail shift cancels in expectation when strictly cross-fitted, whereas self-inclusive batch/Welford priors break unbiasedness). However, RLVR policy-gradient MSE weights baseline errors by score-norm energy $W_q = \mathbb{E}[\|\nabla\log\pi\|^2 \mid q]$; Wave 6 `W6_1_CrossContextShrinkageOutlier` (`M1_3_UnboundedRiskRatio`, `M1_4_ConcreteFiveXRegression`) proves unbounded linear-in-outlier gradient-MSE regression (`>5×` on a single high-energy dead outlier), fixed by per-sample outlier fallback (`M1_5_ZeroWeightFallbackZeroExcess`).
- **BPO** (He et al. 2026, `arXiv:2607.14171`): **Theorem 4.1 IS valid for $K$ i.i.d. siblings at a fixed or prefix-predictable fork state** (`Q3_RadixFutureLeakageBias` clause 1; Wave 7 `M5_1_FullSetPairingExact`), and **Theorem 4.3 IS valid for scalar advantage variance $\operatorname{Var}(A)$** (not gradient MSE). Implementation drift occurs when top-$M$ fork points are chosen retrospectively by token entropy along a completed backbone that also serves as sibling #1 (empirically degrading alignment to `cos = -0.23`; Wave 7 `W7_5_RetrospectiveSelectionBias` proves 2-action accidental proportionality `M5_2` vs. 3-action sign reversal `+1 → -7/4` `M5_3`, repaired by causal/IPW weighting `M5_4`).
- **RTMC** (Wang et al. 2026, `arXiv:2604.11037`): **Section 3 Eq. (11)** defines self-inclusive $n_{\mathrm{prior}} = 2$ flat credibility smoothing with an informal prose unbiasedness description (no formal numbered theorem), incurring self-inclusive attenuation $w_G(\pi) < 1$ (Wave 5 `E2_1_InclusiveSubtreeMeanWeightBias`), future-split leakage if $k$ depends on realized splits, and universal MSE regression even after LOO repair (`+5.2%` at $G=3, k=2$).

Using exact unbiased Bühlmann–GLS credibility weights ($n$ siblings, $m=G-1-n$ non-siblings, $\bar{z} = k/(n+k)$, $D = n\bar{z}+m$):
$$w_{\mathrm{in}}(G,n,k) = \frac{1}{n+k} + \frac{\bar{z}^2}{D}, \qquad w_{\mathrm{out}}(G,n,k) = \frac{\bar{z}}{D},$$
Theorems `Q3_BLUPExactUnbiasednessAndRiskDecomposition`, `Q3_UniformShrinkageImpossibility`, and `Q3_RadixFutureLeakageBias` prove:
1. **Universal Impossibility ($\forall G \ge 3, \forall k \ge 0$):** On the symmetric 2-level binary tree, every finite $k \ge 0$ strictly increases gradient MSE over LOO: at $G=3$ (matched identically to 64-tuple ground truth), $\mathrm{MSE}(\mathrm{BLUP}(k)) - \mathrm{MSE}(\mathrm{LOO}) = \frac{4k+5}{192(2k+1)^2} > 0$ (**`+50.0%`** at pure Tree-TD $k=0$, **`+5.2%`** at $k=2$); exact SymPy closed forms confirm strict positivity at $G=4, 5, 8$.
2. **Exact `-1/54` Future-Branch Leakage Bias:** Conditioning $k$ on whether the realized group splits at prefix $h=0$ leaks sample $g$'s step-1 action $z_{g,1}$, shifting the expected derivative from `-1/9` to `-7/54` (exact **`-1/54`**, `16.67%` relative error).
3. **`E14` Energy Guard Trade-Off:** Reduces `KILL-E11` adversarial excess by **`90–92%`** (`1.299× → 1.029×` at $G=8$, `1.629× → 1.050×` at $G=16$) while retaining `92.8–98.8%` of flat early gains (`69.4–69.7%` on LLM-peaked policies per `KILL-E14`); cross-fit `F2` fails loud-context mixes (`1.0865×`).

---

## 7. Open-Weight Neural Verification on `Qwen/Qwen3-4B-Base`

To verify directly inside a real multi-billion-parameter language model that our machine-checked simplex obstructions, submersion pullback theorems (`W10_1`), and zero-overhead fixes hold at scale—and to calibrate positive and negative empirical boundaries—we run a two-part neural verification suite on open-weight **`Qwen/Qwen3-4B-Base`** over **`openai/gsm8k`** (`test` split) on `1× NVIDIA H200` Spot (`us-central1`, `1,650 s` = `27.5 min` total session wall time, `~$1.10` spot compute). Part 1 (`1,259.28 s`) evaluates an exact multi-layer PyTorch autograd gradient oracle across **`590,820,352` exact parameters** (top 2 Transformer blocks `layers[34:36]` + RMSNorm + `lm_head`) plus real `layers[35].mlp.down_proj` BF16-RTN update washout; Part 2 (`5.4 s`) directly measures 3D parameter-space curl $d\omega$ and Frobenius helicity $\omega \cdot \operatorname{curl}(\omega)$ inside `lm_head.weight`.

### 7.1 Table A: Direct 3D Neural Parameter-Space Curl & Frobenius Helicity in `lm_head.weight` (`5.4 s`)

Perturbing `Qwen/Qwen3-4B-Base`'s `lm_head.weight` along three orthonormal rank-1 weight directions $W(\alpha) = W_0 + \sum_{m=0}^2 \alpha_m (u_m \otimes w_m)$ constructed from active response-token rows $u_m \in \mathbb{R}^V$ and final-layer hidden states $w_m \in \mathbb{R}^d$ over $B \in \{1, 2\}$ real GSM8K prompts ($K=4$ distinct candidate responses with graded rewards $R=(0.0, 0.49, 2.0, 10.0)$ vs. binary $(0,1,1,1)$ and normalized lengths $L_0=(0.25, 0.50, 0.75, 1.00)$, $L_1=(1.00, 0.25, 0.50, 0.75)$, $\beta=0.5$ for ALP, population-`std` (`ddof=0`, $\varepsilon=10^{-6}$) for GRPO, exact $2^{16}$-dither expectation for Keyed-SR), exact FP64 PyTorch autograd at $\alpha = (0,0,0)$ directly confirms `W10_1`, `W10_2`, `W10_3`, and `W4_1` across all 10 probes verbatim:

| Neural Pullback Probe (`lm_head.weight`) | `‖ω‖` | `‖curl(ω)‖` | Rel. Curl (`‖curl‖/‖ω‖`) | Frob. Helicity ($\omega \cdot \operatorname{curl}$) | Verified Level / Status |
| :--- | :---: | :---: | :---: | :---: | :--- |
| `exact_loo_graded_G4` | `12.3674` | **`0.0000`** | **`0.00%`** | **`0.0000`** | **Level 0** (`LEVEL_0_EXACT`) |
| `grpo_std_binary_G2` | `2.5277` | **`0.0000`** | **`0.00%`** | **`0.0000`** | **Level 0** (`LEVEL_0_EXACT`) |
| `grpo_std_binary_G4` | `4.2839` | **`0.0000`** | **`0.00%`** | **`0.0000`** | **Level 0** (`LEVEL_0_EXACT`) |
| `grpo_std_graded_G2` | `1.9125` | **`3.1654`** | **`165.51%`** | **`+3.8488`** | **Level 2** (`LEVEL_2_FROBENIUS`) |
| `grpo_std_graded_G3` | `2.1176` | **`3.9655`** | **`187.26%`** | **`+2.6006`** | **Level 2** (`LEVEL_2_FROBENIUS`) |
| `grpo_std_graded_G4` | `2.2509` | **`4.8432`** | **`215.17%`** | **`+1.1985`** | **Level 2** (`LEVEL_2_FROBENIUS`) |
| `bf16_rtn_loo_graded_G4` | `12.3720` | **`0.1474`** | **`1.19%`** | **`-0.1500`** | **Level 2** (`LEVEL_2_FROBENIUS`) |
| `keyed_sr_loo_graded_G4` | `12.3674` | **`1.69e-06`** | **`1.4e-07` ratio** (`0.000014%`) | **`-4.48e-06`** | **FP32 subgrid floor (`87,230×` curl cut)**\* |
| `naive_alp_multi_ctx_B2` | `2.7197` | **`0.8127`** | **`29.88%`** | **`+0.1366`** | **Level 2** (`LEVEL_2_FROBENIUS`) |
| `thm_e9_lp_multi_ctx_B2` | `1.7664` | **`0.0000`** | **`0.00%`** | **`0.0000`** | **Level 0** (`LEVEL_0_EXACT`) |

*\*Note on `keyed_sr_loo_graded_G4`:* The automated threshold classifies `|-4.48e-6| > 1e-7` as `LEVEL_2_FROBENIUS`; this residual sits exactly at the Theorem 4.2 $O(g/2^{16})$ FP32 subgrid floor on non-dyadic `0.49/3` advantages, cutting BF16-RTN neural curl by **`87,230×`** (`0.1474 → 1.69e-6`) and Frobenius helicity by **`33,489×`** (`-0.1500 → -4.48e-6`).

### 7.2 Table B: Frozen Multi-Layer Neural Gradient Oracle (`590,820,352` Exact Autograd Params, `2,304` Real GSM8K Completions)

Sampling `48` stochastic CoT rollouts per prompt (`temperature=0.8, top_p=0.95, max_new_tokens=224`) across `48` real `openai/gsm8k` test prompts yields **`2,304` real completions** (`80.25%` binary accuracy; `2.4619` mean graded reward; graded tier split **`455`** fail `0.0` / **`1,029`** slow `0.49` / **`379`** med `2.0` / **`441`** fast `10.0`). Caching frozen bottom hidden states once, we run exact FP32 PyTorch autograd through all **`590,820,352` parameters** of the top 2 Transformer blocks + RMSNorm + `lm_head`, scoring `M = 8` disjoint `G = 4` replicates against an independent `G_oracle = 16` LOO reference gradient (oracle norms: binary `12.60`, graded `417.59`, `Theorem LP` `18.77` at $\beta=0.5$; runtime `1,259.28 s`):

| Regime | Estimator | MSE / Exact Ref | Mean Cosine | Min Cosine | Grad Norm |
| :--- | :--- | :---: | :---: | :---: | :---: |
| Binary | Exact LOO (`bin_exact_loo`) | `1.0000×` | `+0.0204` | `-0.1092` | `27.76` |
| Binary | GRPO-std (Bessel) (`bin_grpo_std_bessel`) | `2.4111×` | `+0.0191` | `-0.1145` | `45.51` |
| Graded | **Exact LOO (`graded_exact_loo`)** | **`1.0000×`** | **`+0.8666`** | **`+0.8404`** | `476.65` |
| Graded | GRPO-std (Bessel) (`graded_grpo_std_bessel`) | `1.7941×` | `+0.8251` | `+0.7660` | `113.68` |
| Graded | BF16-RTN LOO (adv. only) | `0.9996×` | `+0.8666` | `+0.8406` | `476.66` |
| Graded | Keyed-SR LOO (adv. only) | `0.9994×` | `+0.8666` | `+0.8405` | `476.62` |
| Graded | Clip-Cov (5% detach) (`graded_clip_cov_5pct`) | `1.4054×` | `+0.8445` | `+0.8197` | `524.96` |
| Graded | **`THM-E13 budget_gate` ($\rho=0.10$)** | **`0.9078×`** | **`+0.8817`** | **`+0.8652`** | `477.17` |
| Graded | AR3PO Reuse (graded, `80.25%` acc.) | `1.0003×` | `+0.8669` | `+0.8411` | `477.11` |
| Graded | Literal ExGRPO $W(o^*)$ (`graded_exgrpo_literal_is`) | `52.6499×` | `+0.5803` | `+0.4597` | `1,988.99` |
| Graded | ExGRPO Decoupled-Baseline (raw unclipped $W$) | `920.9490×` | **`+0.6284`** | **`+0.5744`** | `7,670.03` |
| Graded | EBPO Shrinkage (homogeneous GSM8K) | `0.6540×` | `+0.8910` | `+0.8789` | `389.38` |
| Graded | Zeng JS Shrinkage (homogeneous GSM8K) | `0.8175×` | `+0.8891` | `+0.8774` | `464.24` |
| Graded | EWS v2.2 Shrinkage | `1.0221×` | `+0.8310` | `+0.8082` | `420.40` |
| ALP ($\beta=0.5$) | Naive ALP (`alp_naive_loo`) | `1.8944×` | `+0.5114` | `+0.3008` | `35.97` |
| ALP ($\beta=0.5$) | **`THM-E9 Theorem LP` (`alp_thm_e9_lp_fix`)** | **`1.0000×`** | **`+0.6252`** | **`+0.5058`** | `28.61` |

**Calibrated Positive & Negative Empirical Findings:**
- **Zero-Overhead Fixes on Real Neural Gradients:** `THM-E9 Theorem LP` cuts ALP gradient MSE by **`-47.2%`** (`1.8944× → 1.0000×`) while raising mean cosine by **`+0.114`** (`0.5114 → 0.6252`) and min cosine by **`+0.205`** (`0.3008 → 0.5058`). `THM-E13 budget_gate` ($\rho=0.10$) cuts graded MSE by **`-35.4%`** vs. Clip-Cov (`1.4054× → 0.9078×`, i.e., `0.908×` LOO) while raising mean cosine (`0.8445 → 0.8817`) and min cosine (`0.8197 → 0.8652`). Graded population-`std` (`ddof=0`) GRPO inflates MSE by `+79.4%` (`1.7941×`), drops min cosine (`0.8404 → 0.7660`), and collapses norm (`476.65 → 113.68`).
- **Calibrated Positive Finding on Homogeneous GSM8K (`W6_1` / `Q3` Scope Boundary):** On this outlier-free, single-domain GSM8K batch, **`EBPO` (`0.654×` MSE, mean cos `0.8910`)** and **`Zeng JS` (`0.818×` MSE, mean cos `0.8891`)** genuinely improve gradient MSE and cosine over plain LOO (while `EWS v2.2` tracks near LOO at `1.022×`). This directly confirms our calibrated `W6_1`/`Q3` scope boundary (§6): cross-prompt shrinkage helps on well-conditioned homogeneous batches and regresses specifically under high-energy outliers or heterogeneous score-norm mixes.
- **Calibrated Mixed Finding on Decoupled ExGRPO & High-Accuracy Regimes:** Replacing literal mixed-group ExGRPO (`52.65×` MSE, mean cos `0.5803`, min cos `0.4597`) with our Decoupled-Baseline estimator (`W10_4`) strictly improves directional alignment across `590.8M` parameters—lifting mean cosine **`0.5803 → 0.6284`** and min cosine **`+0.1147`** (`0.4597 → 0.5744`)—while raw unclipped $W(o^*)$ still inflates gradient norm (`7,670.03`) and MSE (`920.95×`), confirming that decoupling eliminates directional bias while off-policy IS ratios still require variance gating (Theorem 5.4). Likewise, because `Qwen3-4B-Base` reaches `80.25%` binary accuracy, all-fail groups are rare so AR3PO closely tracks LOO (`1.0003×`, consistent with Theorem 5.2's $P_0^{G-1}$ rate), and small binary oracle norm (`12.60` vs. `27.76` $G=4$ sampling norm) keeps binary LOO and binary GRPO-std at identical `50%` sign-reversal rates with near-identical cosines (`0.0204` vs. `0.0191`).

### 7.3 Real `layers[35].mlp.down_proj` BF16-RTN Update Washout vs. `THM-H10` Keyed-SR (`262,140` Nonzero Entries)

Applying deterministic BF16-RTN directly to the real graded-oracle parameter update $-\eta g$ on `model.layers[35].mlp.down_proj.weight` (`262,140` real nonzero entries) produces substantial update washout across standard RLVR learning rates:

| Learning Rate $\eta$ | BF16-RTN Zeroed | BF16-RTN Norm Ret. | BF16-RTN Cosine | 16-Draw Keyed-SR Cosine | 16-Draw SR Norm Ret. |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `lr = 1e-6` | **`99.9924%`** | `0.0401` | **`0.0416`** | **`0.1736`** (`4.18×`) | `4.9143` |
| `lr = 1e-5` | **`99.9344%`** | `0.6489` | **`0.4884`** | **`0.5604`** | `1.7446` |
| `lr = 1e-4` | **`99.4095%`** | `0.9733` | **`0.8827`** | **`0.9145`** | `1.0790` |

At `lr = 1e-6`, BF16-RTN zeroes out **`99.9924%`** of all nonzero updates (collapsing cosine to `0.0416`), whereas averaging 16 independent `THM-H10` Keyed-SR draws immediately lifts cosine to `0.1736` (`4.18×`)—and from `0.4884 → 0.5604` at `lr = 1e-5` and `0.8827 → 0.9145` at `lr = 1e-4`—replacing permanent dead-zone erasure with unbiased zero-mean ULP dither that averages out across steps.

---

## 8. Machine-Checked Lean 4.36 Artifact, Scope & Audit Discipline

| Module Family | Core RL / RLVR Results Formalized | Certs | LOC | Verification |
| :--- | :--- | :---: | :---: | :--- |
| `HaloUnified.Wave1.E9` | `Theorem LP`, naive 1-form, Schwarz $d\omega\neq 0$, `softmax3` witness | 4 | 642 | Frozen-Spec + `leanchecker` |
| `HaloUnified.Wave3.Q2` | Gated replay, AR3PO, Clip-Cov, Scarf–Lo & guard impossibility | 3 | 945 | Frozen-Spec + `leanchecker` |
| `HaloUnified.Wave3.Q3` | `BLUP(k)` risk, $\forall G\ge 3, k\ge 0$ impossibility, `-1/54` leakage | 3 | 638 | Frozen-Spec + `leanchecker` |
| `HaloUnified.Wave4.QuantCurl` | Binary quant exact, BF16 curl `+1/256`, Frobenius `+503637/2^24`, SR | 14 | 2,465 | Kernel + `leanchecker` |
| `HaloUnified.Wave4.GRPOContact` | $\Psi=H-\beta$, $G\in\{2,3\}$ binary GRPO, $G=2$ Pfaffian Contact, `GAP-L1` | 19 | 2,328 | Kernel + `leanchecker` |
| **`HaloUnified.Wave10` (`W10.1–4`)** | **Submersion pullback, $\forall G\ge 2$ binary, $G=3,4$ Bessel-std, $B=2$ ALP, ExGRPO** | **22** | **3,267** | **Kernel + `leanchecker`** |
| `HaloUnified.Wave5` | Inclusive subtree bias $w_G(\pi)$, entropy identity, log-weighted curl | 40 | 3,219 | Kernel + `leanchecker` |
| `HaloUnified.Wave6–9` (`W6.1–9.7`) | Extended 34-year RL canon (JS outlier, DAPO, GSPO, BPO fork, DPO/PPO) | 124 | 3,033 | Kernel + `leanchecker` |
| **Total RL / RLVR Corpus (P6)** | **Waves 1–10 (inside 432-theorem unified library; 49 frozen-spec)** | **229** | **16,537** | **All gates PASS (EXIT `0`)** |

### Scope & Limitations
- **What Lean 4.36 Certifies:** Exact analytic and algebraic obstructions on finite outcome spaces and real normed spaces (exterior derivatives, Frobenius $3$-forms, Banach-space submersion pullback `W10_1` through `expSimplex` and surjective neural heads, exact rational/radical witnesses across `W4` and `W10_2`–`W10_4`, exact finite-tuple replay/detachment/tree expectations, the Scarf–Lo frontier, and the exact $(1,8,7)$ BF16 round-to-nearest-even mantissa rounding model `IsRNE8`/`rn8` without subnormal underflow or $\pm\infty$ overflow).
- **Open-Weight Neural Verification & Numerical Demonstrations (Not Lean Theorems):** The `Qwen/Qwen3-4B-Base` `openai/gsm8k` verification (§7: `590.8M`-param frozen autograd oracle, direct 3D `lm_head.weight` neural curl/helicity probes, and `layers[35].mlp.down_proj` BF16-RTN washout), along with the `5.99`-orbit discrete $G=4$ SGD Hopf limit cycle, the `-137.90 ‖∇J‖²` graded jackpot bandit, the Muon diagonal spectral flip (`+0.970 → -0.096`), KernelForge ensembles, and `E14` prefix-tree benchmarks, are reproducible empirical measurements and Python/SymPy simulations rather than machine-checked Lean proofs.
- **Open Finite-Step Neural Training Dynamics:** While `W10_1` transfers simplex obstructions verbatim to parameter space $\theta$ whenever $D\phi(\theta_0)$ is surjective (and §7 directly measures both Level-2 neural curl inside `Qwen3-4B-Base` `lm_head.weight` and `590.8M`-param gradient MSE/cosine shifts on a frozen checkpoint), multi-thousand-step full-parameter LLM post-training adds finite step sizes, adaptive moment preconditioners, clipping, curricula, and potential low-rank bottlenecks; our formal theorems and frozen-checkpoint probes rule out global scalar objectives or integrating factors on full-rank policy neighborhoods and quantify single-step estimator fidelity rather than asserting that every finite-step run necessarily diverges.

**Real Errors Caught by Adversarial Formalization:** Across the unified 432-theorem verification corpus, blinded specification freezing caught concrete defects before release: our own `THM-A1 §8.6` `+2.47%` erratum ($k^*=22 \to 21$), a missing $\Delta < 1$ hypothesis in `THM-B9` formally refuted in Lean at $(B=2,\Delta=3)$, an upstream `Q1` Fair Cast attribution leak, the live `r3_sspo_switcher.py` curl bug, `test_thm_e9` EWS v2→v2.2 oracle drift, and four broken vault filenames in `certificates.json`.

### Verification Methodology & Acknowledgements
All 229 RL/RLVR theorems (and all 432 declarations in the unified verification library) were machine-checked by the Lean 4.36 kernel and verified via Lean's standalone external C++ kernel checker (`leanchecker`) strictly under the standard three-axiom foundation `{propext, Classical.choice, Quot.sound}` with zero `sorry` and zero `native_decide`. Proof construction was assisted by automated theorem-proving agents operating on isolated pure-mathematics specifications, with every theorem statement, algebraic witness, and primary-source citation independently audited for scientific fidelity.

---

## 9. Verified Primary Bibliography (29 Citations)

All 29 references in `papers/references.bib` were verified against primary arXiv transcripts or published proceedings:
- **Foundations & Optimality:** Williams (1992, *Machine Learning*); Scarf (1958, §2); Bühlmann (1967, *ASTIN Bulletin*); Lo (1987, *JFE*); Gallego & Moon (1993, *JORS*); Bertsimas & Popescu (2002, *Operations Research*); Schulman et al. (2017, `arXiv:1707.06347`); Kool et al. (2019, ICLR Workshop); de Moura & Ullrich (2021, CADE 28).
- **RLVR Group-Relative & Length Shaping:** Shao et al. (2024, DeepSeekMath `2402.03300`); Ahmadian et al. (2024, RLOO ACL `2402.14740`); Kimi Team (2025, `2501.12599`); Yu et al. (2025, DAPO NeurIPS `2503.14476`); Liu et al. (2025, Dr. GRPO COLM `2503.20783`); Liu et al. (2026, LASER-D ICLR 2026 `2505.15612`); Xiang et al. (2025, ALP NeurIPS Workshop Spotlight `2506.05256`); Peng et al. (2026, DDCA `2602.02099`).
- **Entropy Detachment & Stale Replay:** Cui et al. (2025, Clip-Cov / KL-Cov `2505.22617`); Zhang et al. (2026, AR3PO `2509.25808v2`); Zhan et al. (2026, ExGRPO ICLR 2026 `2510.02245`); Wang et al. (2026, ARG `2610.11128`).
- **Prefix-Tree & Shrinkage Baselines:** Li et al. (2026, TreePO ICML 2026 `2508.17445`); Tran et al. (2026, TEMPO ACL Findings 2026 `2509.18314`); Zeng et al. (2026, ICML 2026 `2511.03710`); Han et al. (2026, EBPO `2602.05165`); Wang et al. (2026, RTMC `2604.11037`); He et al. (2026, BPO `2607.14171`).
- **Low-Precision RLVR & Stochastic Rounding:** Gao & Gao (2026, Fair Cast `2610.41073`); Nazemi et al. (2026, NVIDIA SR for RLVR `2611.13545`).
