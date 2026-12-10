# Non-Exact Policy Gradients, Contact Forms, and Quantization-Induced Curl in RLVR: Machine-Checked Obstructions and Zero-Overhead Fixes

**Authors:** Halo Mathematical Systems & Formal Verification Group  
**Companion LaTeX Manuscript:** [PAPER_P6_RLVR_CALCULUS.tex](file:///home/ubuntu/.gemini/antigravity-cli/brain/428ec3bb-c203-4b40-bd5c-82b526d49757/scratch/math_audit/publications/PAPER_P6_RLVR_CALCULUS.tex) | **BibTeX:** [references.bib](file:///home/ubuntu/.gemini/antigravity-cli/brain/428ec3bb-c203-4b40-bd5c-82b526d49757/scratch/math_audit/publications/references.bib)  
**Formal Artifact:** **51 audited Lean 4.36 theorems** (`7,176` LOC, `0 sorry`, `0 native_decide`, `17/17` substantive modules external `leanchecker` EXIT `0`, strictly `{propext, Classical.choice, Quot.sound}`)

---

## Abstract

Reinforcement Learning with Verifiable Rewards (RLVR) has transformed post-training for reasoning language models through critic-free, group-relative policy updates—including GRPO, Dr. GRPO, DAPO, solve-rate-adaptive length penalties (ALP, DDCA), batch-covariance token detachment (Clip-Cov), off-policy response replay (ExGRPO, AR3PO), and prefix-tree advantage shrinkage (TEMPO, TreePO, BPO, RTMC). In practice, these updates are routinely treated as stochastic gradients of an underlying scalar objective. We show that this assumption breaks systematically—and that the obstruction is governed by a sharp **three-level cohomological hierarchy** for the expected update $1$-form $\omega(\theta)$ on policy space:

- **Level 0 (Exact / Conservative):** $d\omega \equiv 0 \iff \omega = dU$ for a global scalar objective $U(\theta)$.
- **Level 1 (Conformally Exact / Integrable):** $d\omega \neq 0$ (no $C^2$ potential $U$, nonzero loop work $\oint \omega \neq 0$), *yet* $\omega \wedge d\omega \equiv 0$ (admits a positive local integrating factor $\mu\omega = d\Phi$, preserving a continuous-time Lyapunov function $\Phi$—cannot cycle continuously, though it can strictly descend the target objective $U$ and invert optima).
- **Level 2 (Frobenius Non-Integrable / Contact Form):** $\omega \wedge d\omega \neq 0$ (neither a local $C^2$ scalar potential $U$ nor *any* differentiable nonzero integrating factor $\mu$ exists; continuous flow admits rotational instability and stable limit cycles).

Our results expose a universal **binary-versus-graded phase transition** explaining why these obstructions stayed hidden on binary math verifiers—and deliver five machine-checked obstructions paired with zero-overhead exact remedies.

```mermaid
flowchart TD
    A["RLVR Expected Update 1-Form: ω(θ) = ∑ R̃(τ; θ) dp_θ(τ)"] --> B{"Exterior Derivative dω = 0?"}
    B -- "YES: dω ≡ 0" --> L0["LEVEL 0: EXACT (ω = dU)<br/>• LOO REINFORCE & Dr. GRPO<br/>• Binary GRPO (G=2,3, ∀ε≥0)<br/>• Binary BF16-RTN LOO<br/>• THM-E9 Theorem LP & Poly GAP-L1<br/>• THM-H10 Keyed-SR LOO (Restored!)"]
    B -- "NO: dω ≠ 0" --> C{"Frobenius 3-Form ω ∧ dω = 0?"}
    C -- "YES: ω ∧ dω ≡ 0" --> L1["LEVEL 1: CONFORMALLY EXACT (μω = dΦ)<br/>• Graded DAPO + Dr. GRPO (1 ctx, J Lyapunov)<br/>• Single-Prompt ALP / DDCA (1/Λ(J) factor)<br/>  ↳ Cannot cycle continuously, yet descends U!"]
    C -- "NO: ω ∧ dω ≠ 0" --> L2["LEVEL 2: FROBENIUS NON-INTEGRABLE / CONTACT<br/>• Graded GRPO std-norm (∀R₀<R₁<R₂<R₃, ∀ε≥0): ω∧dω ≡ -2 Pf(M_ε) < 0<br/>• Multi-Prompt ALP / DDCA (B ≥ 2): Live Hopf Limit Cycle (5.99 SGD orbits)<br/>• Graded BF16-RTN Plain LOO (Fin 4): ω∧dω = +503,637 / 16,777,216"]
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
| **GRPO std-norm** (Shao et al. 2024) | Binary $R$, $G \in \{2,3\}$, $\forall\varepsilon\ge 0$ | `0` | `0` | **Level 0** (Binary Miracle) | `W4_2b_BinaryGRPO2ExactMiracle`, `W4_2b_BinaryGRPO3ExactMiracle` |
| **DAPO + Dr. GRPO** (Yu et al. 2025) | Binary $R$, $B=1$ | `0` | `0` | **Level 0** (exact $\Phi_G(J)$) | Corollary 2.2 |
| **DAPO + Dr. GRPO** | Graded $m \ge 3$, $B=1$ | `≠ 0` (`0.972`) | `0` | **Level 1** ($J$ global Lyapunov) | §2.1 |
| **ALP / DDCA** (Xiang et al. 2025; Peng et al. 2026) | Single prompt ($B=1$) | $-\beta\ell_1 dJ \wedge d\mathbb{E}[L]$ | `0` | **Level 1** (descends $U$, wrong opt) | `E9_NonExactOneForm`, `E9_ConcreteWitness` |
| **ALP / DDCA** (shared $\theta$) | Multi-prompt ($B \ge 2$) | `≠ 0` | `≠ 0` | **Level 2** (Hopf cycle, `5.99` orbits) | §3.2 |
| **`THM-E9` Theorem LP & Poly `GAP-L1`** | Any $R, L$, $\deg d < G$ | `0` | `0` | **Level 0** (zero-curl fix) | `E9_TheoremLP`, `W4_3_PolynomialLengthPrice_GAPL1` |
| **GRPO std-norm ($\forall\varepsilon \ge 0$)** | Graded $R_0 < R_1 < R_2 < R_3$ | $2\sum_{i<j} dp_i\wedge dp_j$ | $-2\operatorname{Pf}(M_\varepsilon) < 0$ | **Level 2** (Contact Form!) | `W4_2a_UniversalRegularizedGRPOContactTheorem` |
| **BF16-RTN Plain LOO REINFORCE** | Binary $R$, any $G$ | `0` | `0` | **Level 0** (Bernstein potential) | `W4_1a_GeneralBinaryLOOQuantExact` |
| **BF16-RTN Plain LOO REINFORCE** | $R=(0,1,3)$, $G=4$ | `+1/256` | `0` (2D) | **Non-Exact** (`+1/6912` on `softmax3`) | `W4_1b_rn8_GradedCurlObstruction` |
| **BF16-RTN Plain LOO REINFORCE** | $R=(0,1,3,7)$, $G=4$ | `≠ 0` | `+503637/16777216` | **Level 2** (Quantization Curl!) | `W4_1c_rn8_FrobeniusNonIntegrable` |
| **Keyed SR (`THM-H10`) LOO** | Any $R, G \ge 2$ | `0` | `0` | **Level 0** (Exactness Restored!) | `W4_1d_KeyedSRRestoresExactGradient`, `W4_1d_KeyedSRZeroCurl` |
| **AR3PO Opt. II** (Zhang et al. 2026) | Binary vs. Graded $R$ | `0` / rev. | `0` / rev. | **Level 0** vs. **`-708/125 = -5.664`** | `Q2_GatedReweightingPotential` |
| **Clip-Cov Detachment** (Cui et al. 2025) | Binary $R$, $G=4$ ($r=0.25$) | rev. | — | **`-4183306709/400000000 = -10.4583`** | `Q2_CovarianceGateReversal` |
| **Prefix-Tree `BLUP(k)`** | $\forall G \ge 3, \forall k \ge 0$ | `0` (unbiased) | `0` | Universal MSE loss vs. LOO | `Q3_UniformShrinkageImpossibility` |
| **Split-Dependent Tree `k`** | $G=3$ binary tree | biased | — | Exact **`-1/54`** leakage bias | `Q3_RadixFutureLeakageBias` |

---

## 2. Exact Cohomology of Group-Relative RLVR & The Graded GRPO Contact-Form Theorem (`W4.2`)

### Theorem 2.1 (Universal Exactness Characterization — `W4_2c`)
1. **Sufficiency ($\forall G \ge 2$, arbitrary Banach space $E$; `W4_2c_UniversalSymmetricRLVRExactness`):** If $A_g(\tau) = H(\tau) - \beta_g(\tau)$ where $H \in \operatorname{Sym}^G(\Omega)$ is totally symmetric in all $G$ rollouts and $\beta_g$ is $\tau_{-g}$-measurable, then both the group average and every individual rollout have exact expectation $d_\theta(\frac{1}{G}\mathbb{E}_{p_\theta^{\otimes G}}[H(\tau)])$.
2. **Complete `iff` Equivalence at $G = 2$ on $\Delta_n^\circ$ (`W4_2c_G2_ExactEquivalence`, `W4_2c_G2_LocalToGlobalEquivalence`):** The following are equivalent for any pairwise advantage $\psi$:
   - **(a)** $\psi(i,j) = H(i,j) - \beta(j)$ with $H$ symmetric ($H(i,j)=H(j,i)$) and $\beta$ peer-only;
   - **(b)** $\omega_\psi$ is globally $C^2$-exact on $\Delta_n^\circ$;
   - **(c)** $\omega_\psi$ is locally $C^2$-exact at *some* single interior point $x \in \Delta_n^\circ$.

### Corollary 2.2 (Binary-Reward Exactness Miracle — `W4_2b`)
For binary rewards $R : \Omega \to \{0,1\}$ on a single prompt, every symmetric reward-only advantage $\Psi(r_1; K)$ telescopes as $H(r_1+K) - \beta(K)$ and is **Level 0 Exact**. Machine-checked explicitly for GRPO std-normalization with exact `Real.sqrt` and **any** $\varepsilon \ge 0$ (`W4_2b_BinaryGRPO2ExactMiracle`, `W4_2b_BinaryGRPO3ExactMiracle`):
$$\omega_{\mathrm{GRPO}, G=2, \varepsilon} = \frac{1/2}{1/2 + \varepsilon}\,dJ, \qquad \omega_{\mathrm{GRPO}, G=3, \varepsilon} = \frac{2/3}{\sqrt{2/9} + \varepsilon}\,dJ.$$

### Theorem 2.3 (Universal Pfaffian Contact-Form Theorem of Graded GRPO — `W4_2a`)
For any $4 \times 4$ skew-symmetric matrix $M$, $\omega_M \wedge d\omega_M \equiv -2\,\operatorname{Pf}(M)\,dp_0 \wedge dp_1 \wedge dp_2$ everywhere on $\Delta_3^\circ$ (`skew4_frobenius_eq_neg_two_pfaffian`).
For **every** strictly ordered 4-level graded reward $R_0 < R_1 < R_2 < R_3$ and **every** stabilizer $\varepsilon \ge 0$, regularized $G=2$ GRPO std-normalization $A_{\mathrm{GRPO},\varepsilon}(r_1,r_2) = \frac{(r_1-r_2)/2}{|r_1-r_2|/2 + \varepsilon}$ satisfies:
1. **Standard Contact Form ($\varepsilon = 0$; `W4_2a_GradedGRPOContactFormTheorem`):**
   $$d\omega_{\mathrm{GRPO}} = 2(dp_0\wedge dp_1 + dp_0\wedge dp_2 + dp_1\wedge dp_2), \qquad \omega_{\mathrm{GRPO}} \wedge d\omega_{\mathrm{GRPO}} \equiv -2\,dp_0 \wedge dp_1 \wedge dp_2 \neq 0.$$
2. **Universal Regularized Obstruction ($\forall \varepsilon \ge 0$; `W4_2a_UniversalRegularizedGRPOContactTheorem`):** Clearing the 6-factor denominator in $a=R_1-R_0, b=R_2-R_1, c=R_3-R_2, t=2\varepsilon$ yields an all-positive polynomial numerator, proving $\operatorname{Pf}(M_\varepsilon) > 0$ and $\omega_\varepsilon \wedge d\omega_\varepsilon < 0$ **everywhere on $\Delta_3^\circ$** (explicitly `= -143/210` at $\varepsilon = 1/2, R=(0,1,3,7)$, `W4_2a_PositiveEpsWitness`).
3. **No Potential, No Integrating Factor (`no_integrating_factor_of_nonzero_frobenius`):** Neither a local $C^2$ scalar objective $U$ nor *any* differentiable nonzero integrating factor $\lambda$ exists near any interior policy.

**Higher-$G$ & Spectral Amplification:** At $G=3, \varepsilon=0$ on $R=(1, \frac{1}{2}, 0)$, GRPO std-norm has exact curl `-2√2/27 = -0.1048` and reverses a graded jackpot bandit ($0.49$ safe vs. $10$ w.p. $0.05$, $G=4$) to **`-137.90 ||∇J||²`**. Moreover, under Muon spectral orthogonalization ($\|D\mathrm{Polar}(G)\|_{F\to F} = 1/\sigma_{\min}$), a `2.5%` tail-aligned perturbation at $\kappa=50, m=100$ keeps Euclidean SGD ascending (`cos = +0.970`) while flipping Muon to descent (`cos = -0.096`).

---

## 3. Adaptive Length Penalties, Multi-Context Hopf Limit Cycles & `GAP-L1` Closure (`THM-E9` + `W4.3`)

**Calibrated Literature Scope:** **ALP** (Xiang et al., NeurIPS 2025, `arXiv:2506.05256`) and **DDCA** (Peng et al., `arXiv:2602.02099`) scale linear length penalties by empirical solve rate. By contrast, **Kimi k1.5** (`arXiv:2501.12599` §2.3.3) uses self-inclusive group min/max length scaling (without solve-rate multiplication), and **LASER-D** (Liu et al., ICLR 2026, `arXiv:2505.15612`) uses a dynamic step-function threshold bonus $\alpha\mathbf{1}[y=y^*]\mathbf{1}[L \le L_A]$.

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

### Single-Prompt Level 1 vs. Multi-Prompt Level 2 Hopf Limit Cycles
- **Single prompt ($B=1$):** $\Lambda(J) = \beta(\ell_0 + \ell_1 J) > 0$ gives integrating factor $1/\Lambda(J)$ and strict Lyapunov function $\Psi = \frac{1}{\beta\ell_1}\ln(\ell_0+\ell_1 J) - \mathbb{E}[L]$, so **continuous single-prompt flow cannot cycle**—yet still descends $U$ ($\cos = -0.9906$, $\Delta U = -0.00277$) and inverts optima ($p_0 = 7/12$ vs. true $p_0^* = 1/8$).
- **Multi-prompt shared parameters ($B \ge 2$):** Frobenius integrability breaks strictly ($\omega_{\mathrm{batch}}\wedge d\omega_{\mathrm{batch}} = \frac{\beta(2\beta+1)}{972}\,d\theta_1\wedge d\theta_2\wedge d\theta_3 \neq 0$). On a $B=3$ KL-regularized system ($\beta L_{\max} = 0.90 < 1$), $D\omega_{\mathrm{naive}}(0)$ has unstable spiral eigenvalues **`+0.0251 ± 0.0860i`**, converging from both inside ($r_0=0.15$) and outside ($r_0=0.85, 1.20$) onto the same stable Hopf limit cycle ($r \in [0.4759, 0.6104]$, work $\oint \omega \cdot d\theta = +0.1253$) and executing **`5.99` full orbital revolutions** in discrete $G=4$ LOO SGD—while `Theorem LP` ascends monotonically (`min dU = +3.20e-10`) to the exact optimum!

### Theorem 3.2 (Zero-Curl Polynomial Solve-Rate Length Price — `E9_TheoremLP`, `W4_3_PolynomialLengthPrice_GAPL1`)
For any degree $d \in \mathbb{N}$, $G \ge d+1$, polynomial $P(J) = \sum_{k=0}^d c_k J^k$, and $\tau_{-g}$-measurable baselines $b_{R,g}, b_{L,g}$, the disjoint-peer U-statistic advantage
$$A_g^{\mathrm{LP},d} = \left(1 - \beta\sum_{k=1}^d k c_k \widehat{J^{k-1}L}_{-g}\right)(R_g - b_{R,g}) - \beta\left(c_0 + \sum_{k=1}^d c_k \widehat{J^k}_{-g}\right)(L_g - b_{L,g})$$
is an exact **Level 0** gradient of $U = J - \beta P(J)\mathbb{E}[L]$ at zero extra rollout cost, reducing pointwise to `THM-E9` at $d=1$ (`W4_3_deg1_recovers_THM_E9`).

**Live Halo Integration:** Deployed in Halo V8.0/V8.1 ([v7_reward.py:268-332](file:///home/ubuntu/projects/halo-wt-ft-inkling/halo/environments/tasks/kernelforge/v7_reward.py#L268-L332)) with `err_vs_lean == 0.0` and analytic curl `≤ 5.55e-17` (while our audit caught and patched a latent std-norm curl bug in `r3_sspo_switcher.py`: `0.0575–0.105 → ≤ 1.11e-16`).

---

## 4. Quantization-Induced Curl & Keyed Stochastic Rounding Restoration (`W4.1` + `THM-H10`)

Applying a deterministic quantizer $Q : \mathbb{R} \to \mathbb{R}$ to plain LOO advantages induces effective reward $\widetilde{R}_Q(\tau;\theta) = \mathbb{E}_{\tau_{-g}}[Q(R(\tau)-\bar{R}_{-g})]$ (`expectedGroupGrad_quantLOO`) and exterior derivative $d\omega_Q = \sum_\tau d_\theta \widetilde{R}_Q(\tau;\theta) \wedge dp_\theta(\tau)$.

### Theorem 4.1 (Binary Exactness vs. BF16 RTN Level-2 Curl — `W4_1a`, `W4_1b`, `W4_1c`)
1. **Binary Rewards (`W4_1a_GeneralBinaryLOOQuantExact`):** For $R \in \{0,1\}$, *every* deterministic quantizer $Q$ and every $G \ge 2$ remains **Level 0 Exact** ($d\omega_Q \equiv 0$, explicit degree-$G$ Bernstein potential).
2. **Graded `Fin 3`, $R=(0,1,3)$, $G=4$ (`W4_1b_rn8_GradedCurlObstruction`):** Exact $(1,8,7)$ BF16 RTN (`rn8`) induces exact simplex curl **`+1/256`** at uniform $p=(1/3)^3$, pullback curl **`+1/6912`** at `softmax3(0,0)`, and rules out any local $C^2$ scalar objective.
3. **Graded `Fin 4`, $R=(0,1,3,7)$, $G=4$ (`W4_1c_rn8_FrobeniusNonIntegrable`):** At uniform $p=(1/4)^4$, BF16 RTN jumps straight to **Level 2 Frobenius Non-Integrable**:
   $$\omega_{\mathrm{BF16}} \wedge d\omega_{\mathrm{BF16}}\Big|_{p=(1/4)^4} = +\frac{503{,}637}{16{,}777{,}216}\,dp_0 \wedge dp_1 \wedge dp_2 \approx +3.002\times 10^{-2}\,dp_0 \wedge dp_1 \wedge dp_2 \neq 0.$$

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

## 5. Covariance Detachment, Stale Replay & Staleness-Guard Impossibility (`THM-E3` / `Q2`)

### Theorem 5.1 (Exact Gated Replay, ExGRPO Refutation & AR3PO Dichotomy — `Q2_GatedReweightingPotential`)
All-zero-gated replay satisfies $\mathbb{E}[U_{\mathrm{gated}}] = \nabla J + a P_0^G \Gamma + b P_0^{G-1}\nabla P(R > 0)$.
- **ExGRPO App. D Thm 1 (`arXiv:2510.02245v2`, ICLR 2026) — Literal Published Overclaim:** Unbiasedness fails for the full mixed-group gradient (fresh terms depend on $o^*$ via $\mu_{\mathcal{G}}$ without IS) and for correctness/lowest-entropy selection ($o^* \not\sim \pi_{\mathrm{past}}$). Even at zero staleness $k=0$, naive IS inflates KernelForge median MSE/LOO by **`4.80× / 3.59× / 1.62×`** ($G=4/8/16$).
- **AR3PO Option II (`arXiv:2509.25808`):** Certified **Level 0 direction-exact on binary rewards** (ascending concave $\Phi(J) = J - \frac{b}{G}(1-J)^G$, $\Phi' \ge 1$, generalizing ARG Prop. D.2 to arbitrary staleness $k>0$), **yet reverses strictly downhill on graded rewards**: exact rational **`-708/125 = -5.664 ||∇J||²`** (Lean `< -5 ||∇J||²`, suboptimality ceiling $b/G$).

### Theorem 5.2 (Clip-Cov Batch-Covariance Detachment Reversal — `Q2_CovarianceGateReversal`)
Cui et al. (`arXiv:2505.22617`) derive first-order entropy formulas without claiming unbiasedness or $\langle\mathbb{E}[U],\nabla J\rangle \ge 0$, and KL-Cov vanishes on-policy; for Clip-Cov-style top-1 detachment ($r=0.25, G=4$, binary rewards, $p_0=9/10, q=(51/100, 49/100)$), kernel-checked 256-tuple enumeration proves exact reversal **`-4183306709/400000000 = -10.4582667725 ||∇J||²`** (Lean `< -10 ||∇J||²`; `nat` hits `-17.3236`; float64 tie-breaking shifts between `-11.26` and `-9.70` across `78/256` exact ties) plus flat-payoff drift **`±6381/320000`** when $\nabla J = 0$.

### Theorem 5.3 (Scarf 1958 / Lo 1987 Frontier & Guard Impossibility — `Q2_TruncationFrontierAndGuardImpossibility`)
Over all nonnegative laws $X \ge 0$ with $\mathbb{E}[X]=1, \operatorname{Var}(X)=V$,
$$\sup \mathbb{E}[(X-c)^+] = B(c,V) := \begin{cases} \frac{1}{2}\bigl(\sqrt{V+(c-1)^2}-(c-1)\bigr), & V \le 2c - 1, \\ 1 - \frac{c}{1+V}, & V > 2c - 1 \end{cases}$$
(originating over $X\ge 0$ in **Scarf 1958 §2** and **Lo 1987 JFE**; **Gallego & Moon 1993 Lemma 1** gives only the unconstrained interior branch). Furthermore, for **every** $(\sigma^2_{\max}, c, \eta, N, \delta)$, there exists a two-point positive law $X$ evading both population log-variance $\operatorname{Var}(\log X) \le \sigma^2_{\max}$ and $N$-draw threshold screening w.p. $\ge 1-\delta$ while losing $\mathbb{E}[(X-c)^+] \ge \eta$ (e.g., `0.90 ≥ 0.80` at $\sigma^2_{\max}=0.3574, N=32$).

### Realistic KernelForge Benchmarks & `THM-E13 budget_gate`
- **Safe-vs-Fused Triton Kernel Dilemmas:** On hard prompts ($P_0 \in [0.60, 0.79]$), AR3PO reverses at $G=4$ (**`-1.00, -1.22, -16.38`**) and $G=8$ (**`-2.80`**), recovering at $G=16$ via $P_0^{G-1}$.
- **120-Prompt KernelForge Ensemble ($R \in \{0\}\cup[0.5,2.5]$):** Clip-Cov reverses `0%` mid-training at $r=2\times 10^{-3}$ (reversing late-stage when $\|\nabla J\|=O(r)$), `2.5–3.3%` at $r=0.05$, and `8.3–21.7%` at $r=0.25$. **`THM-E13 budget_gate` ($\rho=0.10$)** achieves **`0.0%` reversals, `min cos = +0.9935`, median MSE/LOO `1.000`** across all 360 prompt×$G$ pairs!

---

## 6. Prefix-Tree Shrinkage Impossibility & Future-Branch Leakage (`THM-E11` / `Q3`)

Recent tree-RLVR methods—**TEMPO** (Tran et al., ACL 2026), **TreePO** (Li et al., ICML 2026), **RTMC** (Wang et al. 2026), **BPO** (He et al. 2026)—alongside cross-prompt shrinkage (**EBPO**, **Zeng et al.**, ICML 2026) either incur self-inclusion bias ($w_G(\pi)$) or prove variance bounds for *scalar advantages* (BPO Thm 4.3) / *unweighted means* rather than score-energy-weighted gradient MSE.

Using exact unbiased Bühlmann–GLS credibility weights ($n$ siblings, $m=G-1-n$ non-siblings, $\bar{z} = k/(n+k)$, $D = n\bar{z}+m$):
$$w_{\mathrm{in}}(G,n,k) = \frac{1}{n+k} + \frac{\bar{z}^2}{D}, \qquad w_{\mathrm{out}}(G,n,k) = \frac{\bar{z}}{D},$$
Theorem `Q3_BLUPExactUnbiasednessAndRiskDecomposition` + `Q3_UniformShrinkageImpossibility` + `Q3_RadixFutureLeakageBias` prove:
1. **Universal Impossibility ($\forall G \ge 3, \forall k \ge 0$):** On the symmetric 2-level binary tree, every finite $k \ge 0$ strictly increases gradient MSE over LOO: at $G=3$ (matched identically to 64-tuple ground truth), $\mathrm{MSE}(\mathrm{BLUP}(k)) - \mathrm{MSE}(\mathrm{LOO}) = \frac{4k+5}{192(2k+1)^2} > 0$ (**`+50.0%`** at pure Tree-TD $k=0$, **`+5.2%`** at $k=2$); exact SymPy closed forms confirm strict positivity at $G=4, 5, 8$.
2. **Exact `-1/54` Future-Branch Leakage Bias:** Conditioning $k$ on whether the realized group splits at prefix $h=0$ leaks sample $g$'s step-1 action $z_{g,1}$, shifting the expected derivative from `-1/9` to `-7/54` (exact **`-1/54`**, `16.67%` relative error)—the same mechanism breaking BPO Thm 4.1's future-entropy backbone branching (`cos = -0.23`).
3. **`E14` Energy Guard Trade-Off:** Slashes `KILL-E11` adversarial excess by **`90–92%`** (`1.299× → 1.029×` at $G=8$, `1.629× → 1.050×` at $G=16$) while retaining `92.8–98.8%` of flat early gains (`69.4–69.7%` on LLM-peaked policies per `KILL-E14`); cross-fit `F2` fails loud-context mixes (`1.0865×`).

---

## 7. Machine-Checked Lean 4.36 Artifact & Real Errata Caught

| Library / Module Family | Core Paper P6 Results | Theorems | LOC | External `leanchecker` |
| :--- | :--- | :---: | :---: | :---: |
| `HaloUnified.Wave1.E9` | `Theorem LP`, naive 1-form, Schwarz $d\omega\neq 0$, `softmax3` witness | 4 | 732 | PASS (`3/3`) |
| `HaloUnified.Wave3.Q2` | Gated replay, AR3PO, Clip-Cov `-10.46`, Scarf--Lo & guard impossibility | 3 | 945 | PASS (`2/2`) |
| `HaloUnified.Wave3.Q3` | `BLUP(k)` risk, $\forall G\ge 3, k\ge 0$ impossibility, `-1/54` leakage | 3 | 638 | PASS (`2/2`) |
| `Wave4QuantCurl` (`W4.1a–d`) | Binary quant exact, BF16 curl `+1/256`, Frobenius `+503637/2^24`, SR | 22 | 2,528 | PASS (`5/5`) |
| `Wave4GRPOContact` (`W4.2–4.3`) | $\Psi=H-\beta$, Binary Miracle, Pfaffian Contact $\forall\varepsilon\ge 0$, `GAP-L1` | 19 | 2,333 | PASS (`5/5`) |
| **Total Paper P6 Spine** | **`0 sorry`, `0 native_decide`, standard 3 axioms only** | **51** | **7,176** | **`17/17` EXIT `0`** |

Adversarial formalization caught concrete defects before release: our own `THM-A1 §8.6` `+2.47%` erratum ($k^*=22 \to 21$), a missing $\Delta < 1$ hypothesis in `P3_Thm2` formally refuted in Lean at $(B=2,\Delta=3)$, an upstream `Q1` Fair Cast attribution leak, the live `r3_sspo_switcher.py` curl bug, `test_thm_e9` EWS v2→v2.2 oracle drift, and four broken vault filenames in `certificates.json`.

---

## 8. Verified Primary Bibliography (29 Citations)

All 29 references in [references.bib](file:///home/ubuntu/.gemini/antigravity-cli/brain/428ec3bb-c203-4b40-bd5c-82b526d49757/scratch/math_audit/publications/references.bib) were verified against primary arXiv transcripts or published proceedings:
- **Foundations & Optimality:** Williams (1992, *Machine Learning*); Scarf (1958, §2); Bühlmann (1967, *ASTIN Bulletin*); Lo (1987, *JFE*); Gallego & Moon (1993, *JORS*); Bertsimas & Popescu (2002, *Operations Research*); Schulman et al. (2017, `arXiv:1707.06347`); Kool et al. (2019, ICLR Workshop); de Moura & Ullrich (2021, CADE 28).
- **RLVR Group-Relative & Length Shaping:** Shao et al. (2024, DeepSeekMath `2402.03300`); Ahmadian et al. (2024, RLOO `2402.14740`); Kimi Team (2025, `2501.12599`); Yu et al. (2025, DAPO `2503.14476`); Liu et al. (2025, Dr. GRPO `2503.20783`); Liu et al. (2026, LASER-D ICLR 2026 `2505.15612`); Xiang et al. (2025, ALP NeurIPS 2025 `2506.05256`); Peng et al. (2026, DDCA `2602.02099`).
- **Entropy Detachment & Stale Replay:** Cui et al. (2025, Clip-Cov / KL-Cov `2505.22617`); Zhang et al. (2026, AR3PO `2509.25808`); Zhan et al. (2026, ExGRPO ICLR 2026 `2510.02245`); Wang et al. (2026, ARG `2610.11128`).
- **Prefix-Tree & Shrinkage Baselines:** Li et al. (2026, TreePO ICML 2026 `2508.17445`); Tran et al. (2026, TEMPO ACL Findings 2026 `2509.18314`); Zeng et al. (2026, ICML 2026 `2511.03710`); Han et al. (2026, EBPO `2602.05165`); Wang et al. (2026, RTMC `2604.11037`); He et al. (2026, BPO `2607.14171`).
- **Low-Precision RLVR & Stochastic Rounding:** Gao & Gao (2026, Fair Cast `2610.41073`); Nazemi et al. (2026, NVIDIA SR for RLVR `2611.13545`).
