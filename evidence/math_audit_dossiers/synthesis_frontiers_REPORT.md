# Cross-Domain Mathematical Synthesis, Hidden Unifications & Wave-4 Theorem Proposals

**Date:** 2026-12-10  
**Scope:** Full read-only synthesis across `claude-math-vault`, `formal_spine` (`halo_lean_unified` + `halo_contracts`), `ft_inkling_evidence_bundle`, `kernel_math_validation`, `moe_growth_research`, `mimimo_iteration`, and `claude-math-sandbox`.  
**Reproducibility:** Every symbolic proof, exact rational witness, and numerical experiment below is backed by five passing standalone verification scripts in this directory:
- [verify_unification1_quant_curl.py](file:///home/ubuntu/.gemini/antigravity-cli/brain/428ec3bb-c203-4b40-bd5c-82b526d49757/scratch/math_audit/synthesis_frontiers/verify_unification1_quant_curl.py)
- [verify_unification2_cohomology_rlvr.py](file:///home/ubuntu/.gemini/antigravity-cli/brain/428ec3bb-c203-4b40-bd5c-82b526d49757/scratch/math_audit/synthesis_frontiers/verify_unification2_cohomology_rlvr.py)
- [verify_unification3_morphism_algebra.py](file:///home/ubuntu/.gemini/antigravity-cli/brain/428ec3bb-c203-4b40-bd5c-82b526d49757/scratch/math_audit/synthesis_frontiers/verify_unification3_morphism_algebra.py)
- [verify_unification4_looped_spectral_physics.py](file:///home/ubuntu/.gemini/antigravity-cli/brain/428ec3bb-c203-4b40-bd5c-82b526d49757/scratch/math_audit/synthesis_frontiers/verify_unification4_looped_spectral_physics.py)
- [verify_deep_followups.py](file:///home/ubuntu/.gemini/antigravity-cli/brain/428ec3bb-c203-4b40-bd5c-82b526d49757/scratch/math_audit/synthesis_frontiers/verify_deep_followups.py)

---

## 1. Cross-Library Architectural Map

The 9-day sprint produced seven distinct, deeply interconnected mathematical and empirical assets that were built in parallel lanes and never systematically unified:

| Repository / Asset | Core Mathematical Content | Scale & Verification Status | Key Cross-Domain Bridges |
| :--- | :--- | :--- | :--- |
| **`claude-math-vault`** ([HALO_HARVEST_CATALOG.md](file:///home/ubuntu/halo-scratch/claude-math-vault/HALO_HARVEST_CATALOG.md)) | 9 theorem families `A–I`: semiseparable scans (`A`), minimax polar & truncating FMA (`B`), block-E2M1 MoE (`C`), streaming divergence monoids (`D`), RLVR score fields & baselines (`E`), looped contractivity & halting (`F`), BFD packing & remat DP (`G`), keyed SR / Hadamard FP4 / shift-equivariant lowp (`H`), wide attention & compaction (`I`) | 57 theorems, 67 drop-in `impl/` modules, 125 `kills/` counterexamples, 182 subagent digests | Supplies exact primitives for `formal_spine`, `kernel_math_validation`, and `halo/kernels/` |
| **`formal_spine/halo_lean_unified`** ([certificates.json](file:///home/ubuntu/halo-scratch/formal_spine/halo_lean_unified/certificates.json)) | Machine-checked Lean 4.36 formalization across 6 paper targets (`P1–P6`) & 3 waves (`Wave1–Wave3`), covering 14 vault theorem IDs (`A1, B1, B2, B9, C2, D1, D3, E3, E9, E11, G2, G3, G4, H2`) | **49 / 49** SPEC+AUDIT PASS, 0 `sorry`/disallowed axioms; caught +2.47% `THM-A1 §8.6` errata (`k: 22→21`) | Direct foundation for **Wave-4 Lean formalization** (`W4.1–W4.5` below) |
| **`formal_spine/contracts`** ([primitives_29.py](file:///home/ubuntu/halo-scratch/formal_spine/contracts/halo_contracts/graph/primitives_29.py), [propagator.py](file:///home/ubuntu/halo-scratch/formal_spine/contracts/halo_contracts/graph/propagator.py), [training_laws.py](file:///home/ubuntu/halo-scratch/formal_spine/contracts/halo_contracts/laws/training_laws.py)) | 29 Triton-lowerable `KernelMorphism` nodes + 6 Pillar-1 compositional laws (`P1-1..P1-6`) + 14 anti-rot training laws (`LAW-A01..A14`) + SM89/90/100/120 retiling synthesizer | 14/14 historical blowups caught, 0 FP (`0.224 ms`); **audit found unsound `L_g^2` omission in `propagator.py:353`** | Formalizes lowering legality & error propagation across `A, C, D, G, H, I` |
| **`kernel_math_validation`** ([HANDOFF_TO_MAIN_RESEARCH_WORKER.md](file:///home/ubuntu/halo-scratch/kernel_math_validation/HANDOFF_TO_MAIN_RESEARCH_WORKER.md), [build_ood_math_suite.py](file:///home/ubuntu/halo-scratch/kernel_math_validation/build_ood_math_suite.py)) | 36-op OOD vault-math suite (`16 eval_math + 4 eval_ctrl + 16 train_math`) + 74 `fp64`-only `kills/` probes; 4-arm de-confounded B200 causal test | Quantified **Abstract-to-Lowering Gap (`+34.4 pp, p=0.0059`)**: conceptual math hints (`Arm C`) hard-killed (`p=0.249`); Triton 3.x idioms (`Arm D_fixed`) hit `59.4%` (`Pass@4 = 75%`); replicated 3-way LoRA orthogonality (`89.6°–89.8°`) | Empirically validates why algebraic theorems need typed lowering morphisms (`Unification 3`) |
| **`moe_growth_research` & `mimimo_iteration`** ([HANDOFF_TO_MAIN_RESEARCH_WORKER.md](file:///home/ubuntu/halo-scratch/moe_growth_research/HANDOFF_TO_MAIN_RESEARCH_WORKER.md), [iter0_xray_summary.md](file:///home/ubuntu/halo-scratch/moe_growth_research/iter0_xray/iter0_xray_summary.md), [mimimo_control_plane.py](file:///home/ubuntu/halo-scratch/mimimo_iteration/stage2/mimimo_control_plane.py)) | Live 26.4B `Inkling-2-Mini` MoE X-Ray (REAP vs freq, 148 pure-kernel experts, 40–84% cross-pass routing flips), `Iter 2c` (48-exp), `Wave 5.1b` (72-exp online RLVR), `Wave 5.2-MiMiMo` (96-exp + `9.27 MB` pass-untied control plane), `GGLR` orthogonal control beacons (`+61.17 pp` linear routability) | **`Wave 5.2-MiMiMo`**: `97.50%` SM90 (`97.78%` V4 OOD), `96.39%` SM120, `0/48` `down_proj` drift, `351/351` V4 OOD WC-clean | Direct empirical testbed for `THM-F1` Duhamel loop leverage & Pass-2 untying (`Unification 4`) |
| **`ft_inkling_evidence_bundle`** ([README.md](file:///home/ubuntu/halo-scratch/ft_inkling_evidence_bundle/README.md), [RESEARCH_NOTES.md](file:///home/ubuntu/halo-scratch/ft_inkling_evidence_bundle/RESEARCH_NOTES.md), `07_mechanistic_physics/`) | `V7.5-Soup` (`cos = -0.0037`, `99.9928%` SVD exactness), `Wave 17` SVHT/SIGReg/PION & BF16 `down_proj` (`91.21%` stuck-zero, `92.31%` rel L2), `Theseus 2.0` Block-AttnRes SWA Redundancy Law (`15/20` non-boundary SWA redundant vs `layer % 6 == 0` boundaries `5×–87×` critical) | 1,058 checksummed files, 4,729 live WC trajectories, `Theseus 2.0` `1.576×` lossless greedy | Bridges `THM-B3` SST nulling, `LAW-A02/A03/A13`, and `THM-F1` dynamics |
| **`claude-math-sandbox`** ([swarm_supervisor.py](file:///home/ubuntu/halo-scratch/claude-math-sandbox/swarm_supervisor.py)) | 4-coordinator autonomous math swarm (`A/D/H`, `B/C/H`, `E/F/H`, `G/H/I`) with adversarial falsifier roles (`cx1–cx5`, `hunter`) | Produced the vault theorems & 125 `kills/` | Explains why cross-coordinator unifications (`B×E`, `C×E×H`, `B×F`) remained unmined |

---

## 2. Unification 1: Quantization-Induced Curl & Stochastic-Rounding Cohomological Restoration (`Q1/C2` × `H10` × `B9` × `E3` × `E9`)

### 2.1 The Core Structural Discovery
In exact arithmetic, leave-one-out (LOO) REINFORCE (`THM-E1`) and Theorem LP (`THM-E9`) generate **exact (zero-curl) gradient 1-forms** $\omega = dU(\theta)$ ($d\omega \equiv 0$). Previous vault analyses (`THM-E1` Part B, `THM-H7`) proved that a $\tau_g$-free rounded baseline $\tilde{b}_g$ remains unbiased ($\mathbb{E}[\tilde{b}_g S_g] = 0$) and bounded the *magnitude* of the final advantage rounding bias by $u\mathbb{E}[|A||S|]$, **but never asked whether rounding breaks integrability ($d\omega_Q \neq 0$)!**

Because a deterministic quantizer $Q$ (such as `(1,8,7)` BF16 round-to-nearest-even `rn8` from `Q1_QuantizedTieFlip`) is **nonlinear**, the quantization residual $\varepsilon_Q(R_g - b_g) := Q(R_g - b_g) - (R_g - b_g)$ does **not** separate additively into a function of $\tau_g$ plus a function of $\tau_{-g}$. Taking the expectation over the independent peer trajectories $\tau_{-g} \sim p_\theta^{\otimes(G-1)}$ induces a **policy-dependent effective reward**:
$$\tilde{R}_Q(\tau;\,\theta) \;:=\; \mathbb{E}_{\tau_{-g}\sim p_\theta^{\otimes(G-1)}}\!\big[Q\big(A(\tau,\tau_{-g})\big)\big] \;=\; R(\tau) - \mathbb{E}[b_g] + \mathbb{E}_{\tau_{-g}}\!\big[\varepsilon_Q(A(\tau,\tau_{-g}))\big].$$
Therefore the expected quantized policy-gradient 1-form $\omega_Q(\theta) := \sum_{\tau\in\Omega} \tilde{R}_Q(\tau;\theta)\, dp_\theta(\tau)$ has **exact exterior derivative**:
$$\boxed{\; d\omega_Q \;=\; \sum_{\tau\in\Omega} d_\theta \tilde{R}_Q(\tau;\theta) \wedge dp_\theta(\tau) \;=\; \sum_{\tau\in\Omega} d_\theta\!\left(\mathbb{E}_{\tau_{-g}\sim p_\theta^{\otimes(G-1)}}\big[\varepsilon_Q(A(\tau,\tau_{-g}))\big]\right) \wedge dp_\theta(\tau). \;}$$

### 2.2 Four Sharp Consequences (Symbolically & Numerically Verified)

1. **Sharp Binary vs. Graded Dichotomy (Single Context):**
   - For **binary rewards** $R \in \{0, 1\}$ on a single context (any $G \ge 2$), the peer distribution depends solely on the scalar $J(\theta) = \mathbb{E}_\theta[R]$, so $\tilde{R}_Q(\tau;\theta) = c_0(J) + c_1(J) R(\tau)$, yielding $\omega_Q = c_1(J)\, dJ = d\Phi(J)$ — **exact zero curl ($d\omega_Q \equiv 0$) even when $1/(G-1)$ is inexact in BF16!**
   - The moment rewards take **$\ge 3$ distinct levels** (graded rewards, e.g. KernelForge speedups or White Circle shaped penalties) **OR** binary rewards couple to trajectory lengths $L(\tau)$ (`THM-E9` Theorem LP), **deterministic BF16 RTN creates strict macroscopic curl $d\omega_{\mathrm{BF16}} \neq 0$** — and on `Fin 4` jumps directly from **Level 0 Exact ($d\omega=0$)** to **Level 2 Frobenius Non-Integrable ($\omega_{\mathrm{BF16}} \wedge d\omega_{\mathrm{BF16}} \neq 0$)**!
   - **Exact Rational Witness (`verify_deep_followups.py` F3):** Even on tiny **integer** rewards $R = (0, 1, 3)$ with $G = 4$ plain LOO REINFORCE (zero length penalty, zero clipping!), exact rational arithmetic proves:
     $$d\omega_{\mathrm{BF16}} = \left(\frac{3}{512}p_0^2 - \frac{9}{64}p_0 p_1 + \frac{3}{128}p_0 - \frac{21}{512}p_1^2 + \frac{21}{256}p_1 - \frac{3}{256}\right) dp_0 \wedge dp_1,$$
     attaining an **exact full-ULP curl** at the uniform policy $p = (1/3, 1/3, 1/3)$:
     $$d\omega_{\mathrm{BF16}}\Big|_{p=(1/3,1/3,1/3)} = +\frac{1}{256}\, dp_0 \wedge dp_1 = +u_{\mathrm{BF16}}\, dp_0 \wedge dp_1, \qquad d\omega_{\mathrm{BF16}}\Big|_{\mathrm{softmax3}(0,0)} = +\frac{1}{6912}\, d\theta_0 \wedge d\theta_1 \neq 0.$$
     And on $\Omega = \mathrm{Fin}\, 4$ with integer rewards $R = (0, 1, 3, 7)$ and $G = 4$, BF16 RTN destroys even conformal integrability:
     $$\omega_{\mathrm{BF16}} \wedge d\omega_{\mathrm{BF16}}\Big|_{p=(1/4,1/4,1/4,1/4)} = +\frac{503637}{16777216}\, dp_0 \wedge dp_1 \wedge dp_2 \approx +3.002 \times 10^{-2}\, dp_0 \wedge dp_1 \wedge dp_2 \neq 0.$$

2. **`THM-H10` Keyed Stochastic Rounding is a Cohomological Restorer of Conservatism:**
   By `THM-H10` Theorem 1, $k$-bit stochastic rounding from FP32 to `(1,8,7)` satisfies $\mathbb{E}_\xi[\varepsilon_{\mathrm{SR}}(x)] = 0$ identically whenever $k \ge 16$ (and $|\mathbb{E}_\xi[\varepsilon_{\mathrm{SR}}(x)]| < 2^{-k} g$ for $k < 16$). Because the independent SR noise expectation commutes with the outer policy-gradient expectation, **$\tilde{R}_{\mathrm{SR}}(\tau;\theta) = R(\tau) - \mathbb{E}[b_g]$ identically**, forcing **$d\omega_{\mathrm{SR}} \equiv 0$**!

   | Setting (`verify_unification1_quant_curl.py`) | Quantizer | Exact Curl at $\theta_0 = (0.3, -0.4)$ | Closed-Loop Work $\oint_{r=0.5} \omega_Q$ |
   | :--- | :--- | :---: | :---: |
   | Binary $R=(1,0,0), G=4$ | Exact FP64 | $+9.71 \times 10^{-12}$ (FD floor) | $+3.99 \times 10^{-17}$ |
   | Binary $R=(1,0,0), G=4$ | **BF16 RTN** | $+6.94 \times 10^{-12}$ (**ZERO!**) | $+4.51 \times 10^{-17}$ (**ZERO!**) |
   | Graded $R=(0,1,1.37), G=3$ | Exact FP64 | $-4.86 \times 10^{-12}$ | $+1.13 \times 10^{-16}$ |
   | Graded $R=(0,1,1.37), G=3$ | **BF16 RTN** | **`+2.070e-04`** | **`+1.532e-04`** |
   | Graded $R=(0,1,1.37), G=4$ | **BF16 RTN** | **`+6.604e-05`** (wedge identity diff `1.4e-11`) | **`+5.209e-05`** |
   | Graded $R=(0,1,1.37), G=4$ | `THM-H10` SR ($k=4$) | $-8.119 \times 10^{-6}$ | $-5.765 \times 10^{-6}$ |
   | Graded $R=(0,1,1.37), G=4$ | `THM-H10` SR ($k=8$) | $-7.881 \times 10^{-7}$ | $-5.694 \times 10^{-7}$ |
   | Graded $R=(0,1,1.37), G=4$ | `THM-H10` SR ($k=12$) | $+1.822 \times 10^{-8}$ | $+1.393 \times 10^{-8}$ |
   | Graded $R=(0,1,1.37), G=4$ | **`THM-H10` SR ($k=16$)** | **`-6.745e-10` (= FP32 floor; `98,000×` cut!)** | **`-4.693e-10` (= FP32 exact!)** |
   | `THM-E9` Theorem LP (binary $R=(1,0,0)$, $L=(1,2,3)$, $G=4$) | Exact FP64 | $+5.55 \times 10^{-12}$ | $-2.02 \times 10^{-17}$ |
   | `THM-E9` Theorem LP (binary $R=(1,0,0)$, $L=(1,2,3)$, $G=4$) | **BF16 RTN** (`out` / `in+out`) | **`+1.764e-05`** / **`-5.867e-05`** | **`+1.355e-05`** / **`-4.380e-05`** |
   | `THM-E9` Theorem LP (binary $R=(1,0,0)$, $L=(1,2,3)$, $G=4$) | **`THM-H10` SR ($k=16$)** | **`+5.690e-10` (= FP32 exact!)** | **`+4.131e-10` (= FP32 exact!)** |

3. **`Q1` Midpoint Tie-Flips × `THM-E3` Clip-Cov Create a $1/r$ Vortex-Sheet Curl Singularity:**
   When `THM-E3` Clip-Cov scores $C_g = A_g(\log p_g + H)$ are evaluated/stored in BF16, a Voronoi midpoint crossing (`Q1_VoronoiMidpointTieFlip`, where $|\delta| = 2^{-24}$ triggers a full ULP jump $> 2^{-8}|w|$) flips the batch-level tie-block membership discontinuously. In `verify_unification1_quant_curl.py` Test 1C, bisecting to the BF16 tie-flip hyperplane at $\theta = (0.4128559485, -0.2000)$ reveals a macroscopic jump $\|\Delta F\| = 1.693 \times 10^{-2}$ across a $2 \times 10^{-8}$ step; integrating around concentric micro-loops of radius $r$ gives:
   - $r = 10^{-2}$: `exact avg_curl = -7.87e-1` vs `bf16_rtn avg_curl = -8.18e-1`
   - $r = 10^{-4}$: `exact avg_curl = +1.69e-15` vs `bf16_rtn work = -2.5058e-6`, **`avg_curl = -7.976e+1`**
   - $r = 10^{-6}$: `exact avg_curl = -6.86e-11` vs `bf16_rtn work = -2.5060e-8`, **`avg_curl = -7.977e+3`**
   Because $\oint_{\partial B_r} \omega_{\mathrm{BF16}} = 2r \Delta F_\parallel = -0.02506\, r$ (constant to 4 digits!), the effective curl diverges as **$\Theta(1/r)$** — a distributional Dirac-delta vortex sheet along every BF16 Voronoi tie-block hyperplane!

4. **`THM-B9` Truncating Block-FMA Induces Hardware-Level Accumulator Curl:**
   Even with exact FP64 advantages and scores, accumulating a conservative policy gradient $\sum_{k=1}^K g_k(\theta)$ via `THM-B9` truncating block-FMA (`N_FMA = 8/16, neab = 1/2`) sets each block's truncation quantum $q = 2^{E - F}$ from the coordinate-dependent maximum exponent $E_j(\theta) = \max_k e(g_{k,j}(\theta))$, breaking cross-derivative symmetry $\partial_i \hat{g}_j \neq \partial_j \hat{g}_i$. On a $K=128$ outlier-plus-tail batch (`Test 1D`), exact loop work is $-9.69 \times 10^{-17}$, whereas A100 whole-K chain yields $+2.137 \times 10^{-8}$ (`+4.219e-9` at $r=0.1$), H100 chain yields $+1.351 \times 10^{-8}$, and **DeepGEMM-style K-tile promotion (`THM-B9`) cuts accumulator curl by `5.5×` at $r=0.4$ and `28.0×` at $r=0.1$ (`+1.505e-10`)**.

---

## 3. Unification 2: Exact Cohomology & Frobenius Integrability of Modern RLVR Updates (`E1–E13` × `B1–B3`)

### 3.1 The Universal Exactness Theorem for Group-Relative RLVR
Consider *any* symmetric $G$-rollout group-relative RLVR advantage rule $A_g = \Psi(\tau_g;\, \tau_{-g})$ (symmetric in the $G-1$ peer trajectories $\tau_{-g}$) over a finite trajectory space $\Omega$ ($|\Omega| = m \ge 3$), inducing the expected-update 1-form on the open probability simplex $\Delta^\circ_{m-1}$:
$$\omega_\Psi(p) \;=\; \sum_{i=1}^m f_i(p)\, dp_i, \qquad f_i(p) := \sum_{i_2,\dots,i_G \in \Omega} \Psi(i;\, i_2,\dots,i_G)\, p_{i_2}\cdots p_{i_G}.$$

**Theorem (Exact Cohomological Characterization — verified symbolically in `verify_unification2_cohomology_rlvr.py` Test 2A):**
$\omega_\Psi$ is exact ($d\omega_\Psi \equiv 0$ on $\Delta^\circ_{m-1}$, i.e. $\omega_\Psi = dU$ for a scalar potential $U$) **if and only if** $\Psi$ decomposes as
$$\boxed{\;\Psi(\tau_1;\, \tau_2, \dots, \tau_G) \;=\; H(\tau_1, \tau_2, \dots, \tau_G) \;-\; \beta(\tau_2, \dots, \tau_G)\;}$$
where $H \in \mathrm{Sym}^G(\Omega)$ is **totally symmetric in all $G$ rollouts** and $\beta \in \mathrm{Sym}^{G-1}(\Omega)$ is **$\tau_1$-free (peer-only)**. In that case, the unique (up to constant) scalar objective is the degree-$G$ U-statistic potential:
$$U(\theta) \;=\; \frac{1}{G}\,\mathbb{E}_{\tau_{1:G}\sim p_\theta^{\otimes G}}\big[H(\tau_1,\dots,\tau_G)\big].$$

*Proof sketch & symbolic check:* Since $f_i(p)$ is homogeneous of degree $G-1$, if $\omega_\Psi|_{\Delta} = dU|_{\Delta}$ then homogenizing $U$ via $\sum p_k = 1$ yields a degree-$G$ homogeneous polynomial $U(p) = \frac{1}{G}\sum H(i_1,\dots,i_G)p_{i_1}\cdots p_{i_G}$ ($H \in \mathrm{Sym}^G$) whose gradient $\partial_i U$ differs from $f_i$ by an index-independent degree-$(G-1)$ polynomial $B(p) = \sum \beta(i_2,\dots,i_G) p_{i_2}\cdots p_{i_G}$. Matching symmetric monomial coefficients gives $\Psi = H - \beta$. SymPy linear-algebra verification confirms exact subspace equality:
- $m = 4, G = 3$: $\dim \ker(d\omega_\Psi = 0) = 29 = \binom{6}{3} + \binom{5}{2} - 1 = \dim(\mathrm{Sym}^3 + \mathrm{Sym}^2_{\text{peer}})$ (`EXACT EQUALITY = True`).
- $m = 4, G = 2$: $\dim \ker(d\omega_\Psi = 0) = 13 = \binom{5}{2} + 4 - 1$ (`EXACT EQUALITY = True`).

**Immediate Corollary (Binary-Reward Exactness Miracle):** When $R(\tau) \in \{0, 1\}$ is binary on a single context, *every* symmetric reward-only estimator $\Psi(R_1; K)$ ($K = \sum_{j=2}^G R_j$) satisfies $\Psi(r_1; K) = H(r_1 + K) - \beta(K)$ via the telescoping sum $H(n) = \sum_{k=0}^{n-1}[\Psi(1;k)-\Psi(0;k)]$, $\beta(K) = H(K) - \Psi(0;K)$. Thus **binary single-context GRPO std-norm, binary DAPO, and binary BF16-RTN LOO are ALL exact ($d\omega \equiv 0$)!**

### 3.2 Complete 3-Level Cohomological Taxonomy of Modern Post-Training Updates
Beyond exactness ($d\omega = 0$), the **Frobenius Integrability Theorem** separates non-exact 1-forms ($d\omega \neq 0$) into **Level 1** ($\omega \wedge d\omega = 0$: admits a local positive integrating factor $\mu\omega = d\Phi$, so continuous-time training still has a strict Lyapunov function and cannot cycle) vs. **Level 2** ($\omega \wedge d\omega \neq 0$: **no** scalar potential and **no** positive integrating factor / smooth Lyapunov function exists!).

| Post-Training / RLVR Mechanism | Regime | $d\omega$ | $\omega \wedge d\omega$ | Cohomological Level & Dynamical Consequence |
| :--- | :--- | :---: | :---: | :--- |
| **Dr. GRPO / LOO REINFORCE** (`THM-E1`) | Any $R, G, Q$ | `0` | `0` | **Level 0 (Exact):** $\omega = dJ$ |
| **`THM-E9` Theorem LP & Polynomial `GAP-L1`** | Any $R, L$, deg $\le G-1$ | `0` | `0` | **Level 0 (Exact):** $\omega = d[J - \beta P(J) E[L]]$ |
| **Adaptive KL Penalty $\beta(\mathrm{KL})\nabla\mathrm{KL}$** | Any $Q$ contexts | `0` | `0` | **Level 0 (Exact):** $\omega = d[J - B(\mathrm{KL})]$ |
| **GRPO std-normalization** | **Binary $R \in \{0,1\}$, 1 ctx** | `0` | `0` | **Level 0 (Exact):** $\omega = d\Phi_G(J)$ (Miracle Corollary!) |
| **DAPO Dynamic Sampling** (+ Dr. GRPO) | **Binary $R$, 1 ctx** | `0` | `0` | **Level 0 (Exact):** $\omega = d\int \frac{ds}{1-s^G-(1-s)^G}$ |
| **DAPO Dynamic Sampling** (+ Dr. GRPO) | **Graded $R$ ($m \ge 3$), 1 ctx** | `0.972` | `0` | **Level 1 (Conformally Exact):** $\omega = \frac{1}{D(p)} dJ$; $J$ stays a global Lyapunov function! |
| **`THM-E9` Naive Length Price** | 1 context | $-\beta \ell_1$ | `0` | **Level 1 (Conformally Exact):** $\omega = \beta(\ell_0+\ell_1 J) d(\Phi(J) - E[L])$ |
| **GRPO std-normalization** | Graded $m=3, G=2$ | `1.610` | `0` | **Level 1 (2D simplex):** $d\omega \neq 0$, integrating factor exists in 2D |
| **GRPO std-normalization** | **Graded $m \ge 4$, $G \ge 2$** | **`2.0 / 2.58`** | **`-2.0 / 1.52`** | **LEVEL 2 (CONTACT / NON-INTEGRABLE!):** $\omega \wedge d\omega \equiv -2\, dp_0 \wedge dp_1 \wedge dp_2$ **everywhere on $\Delta_3^\circ$**! |
| **`THM-E9` Naive Length Price** | **$Q \ge 2$ shared contexts** | $\neq 0$ | **4 nonzero terms** | **LEVEL 2 (NON-INTEGRABLE!):** Multi-context rotational curl destroys even conformal Lyapunov functions! |
| **Reward-Coupled KL $\beta(J_q)\nabla\mathrm{KL}_q$** | **$Q \ge 2$ shared contexts** | $\neq 0$ | **4 nonzero terms** | **LEVEL 2 (NON-INTEGRABLE!)** |
| **PPO Clipping** (off-policy $\rho = p/p_{\text{old}}$) | Fixed $b=0$ vs Group LOO | `0` vs `-3.31e-2` | `0` vs $\neq 0$ | **Level 0 (fixed $b$)** → **Non-Exact ($d\omega \neq 0$)** when clipping couples with group LOO advantages! |
| **BF16 RTN LOO REINFORCE** | **Graded $m=4, G=4$** | `1.32e-2` | **`+503637/16777216`** | **LEVEL 2 (QUANTIZATION-INDUCED NON-INTEGRABILITY!):** Restored to Level 0 by `THM-H10` SR! |
| **Muon Polar (`Polar(∇L)`)** | Matrix $W \in \mathbb{R}^{m\times n}$ | `0.341` | `0.394` | **Level 2 (Non-Euclidean)**, *yet* $\langle \nabla\mathcal{L}, \mathrm{Polar}(\nabla\mathcal{L})\rangle = \|\nabla\mathcal{L}\|_* > 0$ preserves $\mathcal{L}$ as strict Lyapunov **iff** input gradient is unbiased! |

### 3.3 Highlight: The Contact-Form Theorem of Graded GRPO
At $G = 2, \varepsilon = 0$, GRPO std-normalization reduces to pairwise sign comparison $\Psi(i; j) = \operatorname{sign}(R_i - R_j)$. For **any** four strictly ordered rewards $R_0 < R_1 < R_2 < R_3$ on $\Delta_3^\circ$ (`verify_deep_followups.py` F4):
$$\omega_{\mathrm{GRPO}} = (-p_1 - p_2 - 1)\,dp_0 + (p_0 - p_2 - 1)\,dp_1 + (p_0 + p_1 - 1)\,dp_2, \qquad d\omega_{\mathrm{GRPO}} = 2(dp_0\wedge dp_1 + dp_0\wedge dp_2 + dp_1\wedge dp_2),$$
$$\boxed{\;\omega_{\mathrm{GRPO}} \wedge d\omega_{\mathrm{GRPO}} \;\equiv\; -2\, dp_0 \wedge dp_1 \wedge dp_2 \;\neq\; 0 \quad \text{everywhere on } \Delta_3^\circ!\;}$$
It is literally a **standard contact 1-form** on $\Delta_3^\circ$: non-integrable at *every single interior policy*! With positive stabilizer $\varepsilon = 1/2$ and $R = (0, 1, 3, 7)$, the Frobenius 3-form remains identically constant and nonzero everywhere: $\omega \wedge d\omega \equiv -\frac{143}{210}\, dp_0 \wedge dp_1 \wedge dp_2$.

### 3.4 Closing `THM-E9` Open Item `GAP-L1`: Exact Polynomial Solve-Rate Length Prices
`THM-E9` §S.5 left open how to obtain an exact zero-curl advantage for length prices polynomial in the solve rate $U = J - \beta P(J)\mathbb{E}[L]$, $P(J) = \sum_{r=0}^{d} \ell_r J^r$. Our Exact Cohomological Characterization Theorem solves `GAP-L1` immediately for **every degree $d \le G - 1$**: for each monomial $J^r \mathbb{E}[L]$, form the peer-only $(G-1)$-sample U-statistics
$$\widehat{J^r}_{-g} := \frac{1}{(G-1)_r}\sum_{\substack{j_1,\dots,j_r \neq g \\ \text{distinct}}} \prod_{s=1}^r R_{j_s}, \qquad \widehat{J^{r-1}L}_{-g} := \frac{1}{(G-1)_r}\sum_{\substack{j_1,\dots,j_{r-1},h \neq g \\ \text{distinct}}} L_h \prod_{s=1}^{r-1} R_{j_s},$$
and set
$$A_g \;=\; \left(1 - \beta \sum_{r=1}^{d} r\,\ell_r\, \widehat{J^{r-1}L}_{-g}\right)(R_g - b_{R,g}) \;-\; \beta\left(\ell_0 + \sum_{r=1}^{d} \ell_r\, \widehat{J^r}_{-g}\right)(L_g - b_{L,g}).$$
In `verify_unification2_cohomology_rlvr.py` Test 2D, SymPy proves $\mathbb{E}[A_0 S_0] - \nabla U \equiv (0, 0)$ identically for the quadratic solve-rate penalty $U = J - \beta(\ell_0 + \ell_1 J + \ell_2 J^2)\mathbb{E}[L]$ at $G = 3$!

### 3.5 Muon Spectral-Conditioning Amplification of RLVR Curl (`THM-B3` × `THM-E9`)
By `THM-B3` Theorem T6.4, $\|D\mathrm{Polar}(G)\|_{F\to F} = 1/\sigma_{\min}(G)$. Consequently, while Muon (`Polar(∇J)`) preserves $J$ as a strict Lyapunov function for *exact* gradients, **a tiny systematic curl/bias perturbation $B$ opposing the tail singular subspace of $G = \nabla J$ is amplified by $\kappa(G) = \sigma_1/\sigma_{\min}$ and can flip ascent to descent!**
- Explicit witness (`verify_unification2_cohomology_rlvr.py` Test 2E, $m = 100, \kappa = 50$, $G = \mathrm{diag}(1, 0.02, \dots, 0.02)$, $B = \mathrm{diag}(0, -0.025, \dots, -0.025)$):
  - Perturbation size: $\|B\|_2 / \|G\|_2 = \mathbf{2.5\%}$
  - **Euclidean SGD:** $\langle G, G + B\rangle = +0.9901$ ($\cos = +0.9699$ → **strong ascent**)
  - **Muon Polar:** $\langle G, \mathrm{Polar}(G + B)\rangle = \mathbf{-0.9800}$ ($\cos = -0.0961$ → **reversed descent!**)
- **Systemic Implication:** Combining Muon + `THM-B3` SST (which strips the large general-task singular values of $G$, reducing signal-to-bias headroom!) with biased/high-curl RLVR estimators (graded GRPO std-norm, naive length prices, or BF16-RTN advantages) is uniquely dangerous — explaining why exact zero-curl estimators (`THM-E9` + `THM-H10` keyed SR) are mathematically mandatory under Muon!

---

## 4. Unification 3: Algebraic Theory of Verified Fused-Kernel Lowering (`D1/D3` × `G2/G4` × `A1/A8/A9` × `H10` × `halo_contracts`)

### 4.1 One Functorial Framework Across Four Families
All four algorithmic families (`D1/D3`, `G2/G4`, `A1/A8/A9`, `H9/H10`) and `halo_contracts` (`29` typed `KernelMorphism` primitives + `P1-1..P1-6`) are instances of a single algebraic structure — a **resource-and-error lax monoidal lowering functor**
$$\mathcal{F}_{\mathrm{arch}} : (\mathbf{AlgKer},\; ;,\; \otimes) \;\longrightarrow\; (\mathbf{ResQuantale}(\mathrm{arch}) \times \mathcal{E}_{\mathrm{err}},\; \oplus_{\mathrm{seq}},\; \oplus_{\mathrm{fuse}})$$
governed by three coupled algebraic invariants:

1. **Streaming-Rank / Fusion-Obstruction Law (When Does Single-Pass Fusion $f \otimes g$ Exist?):**

   | Vault Family | Underlying Algebraic Monoid / Transducer | Exact Streaming State Dimension $k$ | Adjoint Structure | Hard Obstruction (`kills/`) |
   | :--- | :--- | :--- | :--- | :--- |
   | **`THM-D1 / D3`** (Divergences) | Commutative additive $(\mathbb{R}^k, +, 0)$ + folded max-shift (`Q4`) | Nerode / Abelson mixed-Hessian rank: $k \in \{3, 4, 5\}$ (KL, Jeffreys, $\alpha$-div, anchor) | Broadcast $k$ scalars $\nabla F(\Sigma)$ | **$\mathrm{JSD}_\lambda$: stacked Nerode rank $= \infty$** (`KILL-D1`, `Q4`) → 2-pass / 2-round floor! |
   | **`THM-A1 / A2 / A8 / A9`** (Semiseparable Scans) | Non-commutative **Reset-Affine 2×2 Monoid** $\begin{pmatrix}(1-r)a & b\\ 0 & 1\end{pmatrix}$ (`Test 3D`) | State size $N_{\text{state}}$ per head ($O(1)$ across sequence length $T$) | **Opposite Monoid $M^{\mathrm{op}}$** ($A_{\text{chunk}}^\top$): zero-5D boundary adjoint (`THM-A2`) | Reversible boundary recompute (`KILL-A2`), sub-3-GEMM hi/lo (`P5_HiLoImpossibility`) |
   | **`THM-G2 / G4`** (Sequence Packing) | Finite-state **Interval-Bucket Transducer** with modulo-halving potential $r \bmod w \le (r-1)/2$ | $T \le D(2\log_2(C+1)+1)$ records ($N$-independent!) | Discrete scatter (no gradient; exact bit-identity `P1_PhaseSplitEquiv`) | Unordered within-bucket intervals (`KILL-G2-K1`) |
   | **`THM-H9 / H10 / I2`** (Compaction & SR) | **Row-ID Equivariant Functor** (Philox-10 / splitmix1 keyed by `(row_id, depth, col, stream)`) | $0$ extra HBM bytes (stateless counter bijection) | Commutes bitwise with gather/scatter (`H9` Thm 1) | Positional/slot-keyed SR breaks compaction on `>20–33%` rows (`KILL-H9-3`, `P1-5`) |

2. **The Associative $3\times 3$ Matrix Error-Propagation Monoid $\mathcal{E}_{\mathrm{err}}$ (`verify_unification3_morphism_algebra.py` Test 3A):**
   Every kernel morphism carries a triple $(L, b, v) \in \mathbb{R}_{\ge 0}^3$: Lipschitz amplification $L$, deterministic worst-case bias $b$ (e.g., `THM-B9` truncating FMA, `THM-C2` E2M1 dequantization, `KILL-G1-P1` RTN), and zero-mean martingale-difference variance $v = \sigma^2$ (e.g., `THM-H10` keyed SR, `THM-I3` unbiased FP8). Under sequential/fused composition $f_2 \circ f_1$ (with independent keys per `THM-H10` Thm 2), the exact representation is the faithful $3\times 3$ upper-triangular matrix monoid:
   $$\Phi(L, b, v) \;=\; \begin{pmatrix} L & 0 & b \\ 0 & L^2 & v \\ 0 & 0 & 1 \end{pmatrix}, \qquad \Phi(L_2, b_2, v_2)\,\Phi(L_1, b_1, v_1) \;=\; \Phi\!\big(L_2 L_1,\; L_2 b_1 + b_2,\; L_2^2 v_1 + v_2\big).$$
   SymPy verifies strict associativity, identity $\Phi(1, 0, 0)$, and the closed-form $P$-depth power law:
   $$\Phi(L, b, v)^P \;=\; \Phi\!\left(L^P,\;\; b\,\frac{L^P - 1}{L - 1},\;\; v\,\frac{L^{2P} - 1}{L^2 - 1}\right), \qquad \mathrm{MSE}_{\mathrm{tot}} \;\le\; b_{\mathrm{tot}}^2 + v_{\mathrm{tot}}.$$
   This **single monoid** simultaneously recovers:
   - `THM-H10` Thm 4 / `THM-H3` Soft-Snell RMS recursion $V_\ell = v + (1+v)(1-\lambda_\ell^*)^2 V_{\ell+1}$ (the $(2,3)$ matrix entry!),
   - `KILL-G1-P1` / `P1-6` coherent RTN vs SR separation at $L = 1$ ($b_{\mathrm{tot}} = P u$ vs $\sigma_{\mathrm{tot}} = \sqrt{P} u$: `3.46×` separation at $P = 12$ and `27.71×` at $N\cdot n = 768$!),
   - `THM-B9` truncating chain compounding $(1+\Delta)^B - 1$ at $L = 1 + \Delta$, and
   - `THM-F1` contractive ($L < 1$) vs expansive ($L > 1$) loop error budgets (`RTN/SR = 2.35×` at $L=0.70$, `3.46×` at $L=1.00$, `2.05×` at $L=1.62$).

3. **Concrete Bug Caught in `halo_contracts/graph/propagator.py:353` (`Test 3B`):**
   Auditing [propagator.py](file:///home/ubuntu/halo-scratch/formal_spine/contracts/halo_contracts/graph/propagator.py#L351-L356) against $\Phi(L, b, v)$ revealed that when composing two unbiased SR morphisms, line 353 computes `sqrt(e_f^2 + e_g^2)` **omitting the $L_g^2$ Lipschitz factor inside quadrature** (`sqrt((L_g * e_f)^2 + e_g^2)`). For unit-Lipschitz ops ($L_g = 1$) this is invisible, but for non-contractive looped blocks ($L_g = 2.0$ or Inkling-2's $L_g = 4.26$), `propagator.py` **unsoundly underestimates the certified error envelope by `36.8%` to `67.7%`**!

4. **Silicon-Boundary Factorization (`SM90 227 KiB → SM120 99 KiB`, `Test 3C`):**
   Evaluating all 29 core primitives in `halo_contracts` shows **`23 / 29` primitives overflow SM120's `99 KiB` ceiling** under their default SM90 schedules (`120–187 KiB`), while all 23 admit valid retiled schedules (`68.5–88.3 KiB`). Crucially, at $D = 512$ wide attention, `THM-I4` ($D_V$-split) is **arch-conditioned**: `KILLED` on SM90 (`KILL-I4-dv-split`), yet retiles to `78.38 KiB ≤ 99 KiB` on SM120 — proving that silicon boundaries induce **architecture-dependent morphism factorizations** rather than universal optimal lowering.

---

## 5. Unification 4: Spectral Weight-Space Physics, Orthogonal SVD Souping & Looped-Core Phase Transitions (`B1–B3` × `F1/F6` × `V7.5-Soup` × `Wave 5.2-MiMiMo`)

### 5.1 Does `THM-F1` Explain the Looped-Core `down_proj` Phase Transition (`||ΔW|| ≤ 0.015`, `LAW-A13`)?
**Honest Mechanistic Answer: YES — via `THM-F1`'s non-normal finite-depth propagator & pre-norm sensitivity laws (Theorems A1, A2(g), A3.2 + `THM-F6` Theorem 1), NOT via fixed-point contractivity!**

Crucial distinction: Live `Inkling-2-Mini` (`L6..L17 × 3`) is empirically **non-contractive** ($\gamma_{\mathrm{pass}} = \|\Delta_2\|/\|\Delta_1\| = 4.26\text{–}4.29$, Pass 2 is a latent synthesis jump, which is precisely why `LoopCD-Hidden` failed by `-11.67 pp` — directly confirming `KILL-F1-terminal-only-fixed-point`!). What mathematically explains BOTH `LAW-A13` (`||ΔW|| ≤ 0.015`, `down_proj == 0.0000%` drift) AND `Wave 5.2-MiMiMo`'s `+5.83 pp` Corr / `+7.50 pp` ZS Pass-2 untying breakthrough is the **triple compounding of three exact laws**:

1. **Exact Bilinear Sensitivity Dominance of `MessageGate.down_proj` (`inkling2.py:232–237`, `verify_unification4_looped_spectral_physics.py` Test 4A & `verify_deep_followups.py` F1):**
   Each of the 48 `MessageGate` modules computes $z = W_{\mathrm{down}}[\Pi(h), \Pi(m)]$, $f = \tanh(W_f z)$, $g = \tanh(W_g z)$, $h_{\mathrm{mix}} = (1 - f)\odot h + g\odot m$. Its exact Fréchet derivative wrt $W_{\mathrm{down}}$ (verified to `2.66e-10` vs central FD) is
   $$Dh_{\mathrm{mix}}[\Delta W_{\mathrm{down}}] = \Big[\!-\operatorname{diag}(\operatorname{sech}^2(W_f z)\odot h)\, W_f + \operatorname{diag}(\operatorname{sech}^2(W_g z)\odot m)\, W_g\Big]\, \Delta W_{\mathrm{down}}\, [\Pi(h), \Pi(m)].$$
   Because $W_{\mathrm{down}} \in \mathbb{R}^{r_g \times 2d}$ sits upstream of **both** the radial forget gate $(1 - f)$ (directly modulating the `THM-F1` radial gain $1 + c$!) and the message gate $g$ while reading a fixed-radius $\sqrt{2d}$ dual-RMSNorm input (`THM-F1` Lemma A1.0), at **`Inkling-2-Mini`'s exact dimensions ($d = 2304, r_g = 64$)**:
   - **LoRA-aligned worst-case relative sensitivity:** $S_{\max}(W_{\mathrm{down}}) = \mathbf{63.58}$ vs $S_{\max}(W_f) = 18.77$, $S_{\max}(W_g) = 18.76$ → **`3.39×` higher single-gate sensitivity** (scaling as $\Theta(\sqrt{2d / (r_g \log d)})$)!
   - **Isotropic RMS relative sensitivity:** $S_{\mathrm{rms}}(W_{\mathrm{down}}) = \mathbf{0.727}$ vs $S_{\mathrm{rms}}(W_f) = 0.510$ → **`1.43×` ($\approx \sqrt{2}$ from coupling both $f$ and $g$ variance: `1.94×` variance ratio)**.
   - **Compounded with `LAW-A02` (BF16 Halving Cliff):** `W_down` is natively `bf16` (while `W_f, W_g` are `fp32`), causing `91.21%` of `down_proj` LoRA entries to stick at zero under RTN (`92.31%` rel L2 distortion, `wave17a_p1_denoising_and_gauge.json` L174–175)!

2. **Discrete Duhamel Non-Normal Loop Amplification & Pass-2 Untying (`THM-F1` Thm A2(g) + `Test 4B` & `F1`):**
   By `THM-F1` Theorem A2(g), finite-depth perturbations propagate by $\|M^k\|_2$ rather than $\rho(M)^k$. For a $P$-pass looped core with per-pass tangent propagator $M_j$ ($\|M_j\|_2 \approx \gamma = 4.26$), the Discrete Duhamel formula gives
   $$\delta h_P \;=\; \sum_{p=0}^{P-1}\left(\prod_{j=p+1}^{P-1} M_j\right) (D_{W_p}\Phi_p)[\Delta W_p] \;+\; O(\|\Delta W\|^2).$$
   - **Tied `self_attn` / looped-core LoRA** (active on Passes $p = 0, 1, 2$): loop leverage is $G_{\mathrm{tied}}(3, 4.26) = 1 + \gamma + \gamma^2 = \mathbf{23.41\times}$!
   - **Tied `MessageGate` (`down_proj`, `W_f`, `W_g`)** (active on Passes $p = 1, 2$): loop leverage is $1 + \gamma = \mathbf{5.26\times}$; across 12 looped layers, isotropic RMS gain on `down_proj` reaches $\sqrt{12} \times 0.727 \times 5.26 = \mathbf{13.25\times}$ — so at the **`LAW-A13` ceiling $\delta = 0.015$**, the exit hidden state already shifts by **$\approx 19.9\%$ RMS** (crossing $>25\%$ logit instability at $\delta = 0.02$)!
   - **`Wave 5.2-MiMiMo` Pass-2-Only Control Plane** ($\Delta W_0 = \Delta W_1 = 0$, $\Delta W_2 \neq 0$, `down_proj` frozen): **collapses loop amplification from `5.26×` (gates) / `23.41×` (core) down to exact `1.00×`** while leaving Pass 0 and Pass 1 bit-identical!
   - *Contractive regime note (`Test 4B`):* In a contractive looped model certified by `THM-F1` Thm A5.3 / `THM-F6` Cor 1.3, the Kantorovich index $h(\delta) = 2L(s_0 + c_s \delta)/(1 - m_0 - c_m \delta)^2$ also blows up as $(1 - m)^{-2}$ right at $\delta \approx 0.010$ (`h: 0.29 → 0.67 → 1.28 → 2.32` across $\delta = 0.000 \to 0.015$). Thus **both** contractive (Kantorovich $1/(1-m)^2$) and expansive (Duhamel $(\gamma^P - 1)/(\gamma - 1)$) looped physics predict a razor-sharp $O(0.01\text{–}0.015)$ stability phase transition!

### 5.2 SST-Preserving Orthogonal SVD Souping & The Exact Rank-$r$ Erasure Cliff (`THM-B3` × `V7.5-Soup` × `LAW-A03`)
Combining `THM-B3` (double-sided subspace nulling $U_k^\top \Delta W = 0, \Delta W V_k = 0$) with rank-$r$ SVD souping (`merge_lora_orthogonal_soup.py`) yields two crisp theorems verified in `verify_unification4_looped_spectral_physics.py` Test 4C:

1. **Exact SST Invariance Under Rank-$r$ SVD Compression:**
   If $\Delta W_1, \dots, \Delta W_S$ each satisfy double-sided SST nulling ($U_k^\top \Delta W_s = 0$, $\Delta W_s V_k = 0$), then by `THM-B3` Lemma 0.3 (isometric lift $\sum \alpha_s \Delta W_s = U_\perp (\sum \alpha_s H_s) V_\perp^\top$), the truncated rank-$r$ SVD $\mathcal{T}_r(\sum \alpha_s \Delta W_s)$ **automatically preserves exact double-sided SST nulling**:
   $$U_k^\top \mathcal{T}_r\!\left(\sum_s \alpha_s \Delta W_s\right) = 0, \qquad \mathcal{T}_r\!\left(\sum_s \alpha_s \Delta W_s\right) V_k = 0$$
   (verified numerically to **`5.44e-16` / `4.43e-16`**!).

2. **Exact Rank-$r$ Bi-Orthogonal SVD Erasure Cliff (Proving `LAW-A03` AND Explaining `V7.5-Soup`!):**
   Two rank-$r$ updates can be orthogonal ($\cos(\Delta W_1, \Delta W_2) = 0$) in **two geometrically opposite ways**:
   - **Bi-Orthogonal Subspaces** ($U_1^\top U_2 = 0$ and $V_1^\top V_2 = 0$, e.g. souping a small independent delta onto a converged soup): $\Delta W_1 + \rho\Delta W_2$ has rank $2r$ with spectrum $\{\sigma_i(\Delta W_1)\} \cup \{\rho \sigma_j(\Delta W_2)\}$. Rank-$r$ SVD truncation suffers a **hard 100% erasure phase transition** whenever
     $$\rho \;<\; \rho_{\mathrm{crit}} := \frac{\sigma_r(\Delta W_1) / \|\Delta W_1\|_F}{\sigma_1(\Delta W_2) / \|\Delta W_2\|_F}.$$
     In Test 4C ($\rho_{\mathrm{crit}} = 0.500$), retention of $\Delta W_2$ is **literally `0.0%` for all $\rho \in [0.05, 0.49]$**, jumping discontinuously to `21.2%` at $\rho = 0.51$! This is the exact mathematical mechanism of **`LAW-A03`** (why SVD-souping a `0.03` delta onto a `2.62`-norm soup with ratio `0.011 < 0.05` completely destroyed the new delta!).
   - **Shared-Right-Subspace Orthogonal LoRA** ($A_1 = A_2 = A_{74}$, $B_1^\top B_2 = 0$ — the geometry of `V7.5-Soup` where `V7.5-RL` and `V7.5-SDPO` branched from the same `V7.4` LoRA): $\cos(\Delta W_1, \Delta W_2) = 0$ ($90.0^\circ$), **yet** $\operatorname{rank}(\Delta W_1 + \rho \Delta W_2) \le r$, giving **`100.0%` retention and `1.0e-15` truncation error at EVERY $\rho > 0$** (matching `V7.5-Soup`'s empirical `7.2e-5` truncation error and Pythagorean norm reduction `0.1232 → 0.0656`!).

---

## 6. Five Brand-New Wave-4 Lean 4.36 Theorem Proposals

All five proposals emerge directly from combining multiple families (`A–I`), are **not** already in `claude-math-vault` or `halo_lean_unified`, have been symbolically/rationally verified with zero counterexamples, and carry exact rational witnesses engineered for smooth Lean 4.36 + Mathlib formalization (`0 sorry`, standard 3-axiom whitelist):

### Proposal `W4.1`: Quantization-Induced Curl & Keyed-SR Cohomological Restoration (`Q1/C2` × `H10` × `E9`)
- **Paper Target:** New Bridge Paper `P3 × P6` (or `P6` Extension)
- **Crisp Statement:**
  1. *(General exterior-derivative law)* For any finite $\Omega$, $G \ge 2$, and quantizer $Q : \mathbb{R} \to \mathbb{R}$ applied to LOO advantages $A_g = R_g - b_g$, the expected 1-form $\omega_Q = \sum_\tau \tilde{R}_Q(\tau;\theta)\, dp_\theta(\tau)$ satisfies $d\omega_Q = \sum_\tau d\tilde{R}_Q(\tau;\theta) \wedge dp_\theta(\tau)$.
  2. *(Binary exactness)* If $|\mathrm{range}(R)| \le 2$, then $d\omega_Q \equiv 0$ on $\Delta^\circ_{m-1}$ for *every* deterministic quantizer $Q$ and *every* $G \ge 2$.
  3. *(Exact BF16 RTN obstruction witness)* On $\Omega = \mathrm{Fin}\, 3$ with integer rewards $R = (0, 1, 3)$ and $G = 4$, `IsRNE8Pos` (`Q1`) yields $d\omega_{\mathrm{BF16}}|_{p=(1/3,1/3,1/3)} = +\frac{1}{256}\, dp_0 \wedge dp_1$ ($+\frac{1}{6912}\, d\theta_0 \wedge d\theta_1$ on `softmax3(0,0)`), so no local $C^2$ scalar potential exists. Moreover on $\Omega = \mathrm{Fin}\, 4$, $R = (0, 1, 3, 7)$, $G = 4$, $\omega_{\mathrm{BF16}} \wedge d\omega_{\mathrm{BF16}}|_{p=(1/4)^4} = +\frac{503637}{16777216}\, dp_0 \wedge dp_1 \wedge dp_2 \neq 0$ (no local positive integrating factor exists!).
  4. *(Keyed-SR exactness restoration)* For any $k$-bit unbiased stochastic quantizer $\mathrm{SR}_k$ satisfying `THM-H10` Theorem 1 ($\mathbb{E}_\xi[\mathrm{SR}_k(x)] = x$ on the dyadic grid of $A_g$), $d\omega_{\mathrm{SR}} \equiv 0$ and $\omega_{\mathrm{SR}} = dJ$ identically for *all* rewards $R$ and *all* $G \ge 2$.
- **Lean 4 Blueprint:** Reuses `IsRNE8Pos` from `Wave3.Statements.Q1` + `ContDiffAt.isSymmSndFDerivAt` & `softmax3` from `Wave1.Proofs.E9`; finite rational sums over `Fin 3` (`81` tuples) and `Fin 4` (`256` tuples) close by `norm_num` / `decide` + `ring`!

### Proposal `W4.2`: Universal Exactness & Contact-Form Non-Integrability of Graded GRPO (`E1/E9` × Differential Cohomology)
- **Paper Target:** `P6` (`Exact Leave-One-Out Policy Gradients & Non-Exact 1-Form Obstructions in RL`)
- **Crisp Statement:**
  1. *(Characterization)* A symmetric $G$-rollout group advantage $\Psi(\tau_1; \tau_{-1})$ has $d\omega_\Psi \equiv 0$ on $\Delta^\circ_{m-1}$ iff $\Psi = H - \beta$ with $H \in \mathrm{Sym}^G(\Omega)$ and $\beta \in \mathrm{Sym}^{G-1}(\Omega)$, with potential $U(p) = \frac{1}{G}\mathbb{E}_{p^{\otimes G}}[H]$.
  2. *(Binary miracle)* For $|\mathrm{range}(R)| \le 2$, every symmetric reward-only $\Psi$ (including GRPO std-norm and DAPO) is exact ($d\omega_\Psi \equiv 0$).
  3. *(Graded GRPO Contact-Form Theorem)* On $\Omega = \mathrm{Fin}\, 4$ with any strictly ordered $R_0 < R_1 < R_2 < R_3$ at $G = 2, \varepsilon = 0$, the GRPO std-normalized 1-form satisfies $d\omega_{\mathrm{GRPO}} = 2(dp_0\wedge dp_1 + dp_0\wedge dp_2 + dp_1\wedge dp_2)$ and $\omega_{\mathrm{GRPO}} \wedge d\omega_{\mathrm{GRPO}} \equiv -2\, dp_0 \wedge dp_1 \wedge dp_2 \neq 0$ **everywhere on $\Delta_3^\circ$** (and $-\frac{143}{210}\, dp_0 \wedge dp_1 \wedge dp_2$ everywhere for $\varepsilon = 1/2$, $R = (0, 1, 3, 7)$), proving neither a local $C^2$ potential nor a local $C^2$ positive integrating factor $\mu > 0$ ($\mu \omega = dU$) exists around *any* interior policy!
  4. *(DAPO separation)* Graded single-context DAPO + Dr. GRPO ($m \ge 3$) has $d\omega \neq 0$ yet $\omega \wedge d\omega \equiv 0$ (strictly Level 1 conformally exact).
- **Lean 4 Blueprint:** Pure rational/polynomial algebra; prove the Frobenius obstruction lemma (`∀ μ U, μ θ ≠ 0 → μ·ω = dU → (ω ∧ dω)(θ) = 0`) directly from `ContDiffAt.isSymmSndFDerivAt` applied to $U$!

### Proposal `W4.3`: Exact Polynomial Solve-Rate Length Price Closing `THM-E9` `GAP-L1` (`E9` Generalization)
- **Paper Target:** `P6`
- **Crisp Statement:** For any $G \ge d + 1$, bounded $R, L : \Omega \to \mathbb{R}$, polynomial $P(J) = \sum_{r=0}^d \ell_r J^r$, and $\tau_{-g}$-measurable baselines $b_{R,g}, b_{L,g}$, the peer-U-statistic advantage
  $$A_g = \left(1 - \beta\sum_{r=1}^d r\,\ell_r\,\widehat{J^{r-1}L}_{-g}\right)(R_g - b_{R,g}) - \beta\left(\ell_0 + \sum_{r=1}^d \ell_r\,\widehat{J^r}_{-g}\right)(L_g - b_{L,g})$$
  satisfies $\mathbb{E}[\frac{1}{G}\sum_g A_g S_g] = \nabla_\theta\big[J - \beta P(J)\mathbb{E}[L]\big]$ identically, with explicit monotonicity guarantee $\partial U / \partial J \ge 1 - \beta \sum_{r=1}^d r |\ell_r| L_{\max} > 0$.
- **Lean 4 Blueprint:** Direct generalization of `Wave1.Proofs.E9.E9_TheoremLP` using `Finset.prod` over injective tuples `Fin r ↪ {j : Fin G // j ≠ g}` and independence of i.i.d. coordinates!

### Proposal `W4.4`: Associative $3\times 3$ Matrix Error-Propagation Monoid & Mixed-Precision Pipeline Certificate (`B9` × `G6` × `H10` × `F1` × `halo_contracts`)
- **Paper Target:** `P3` / `P5` (Verified Fused-Kernel Composition)
- **Crisp Statement:**
  1. The map $\Phi(L, b, v) = \begin{pmatrix} L & 0 & b \\ 0 & L^2 & v \\ 0 & 0 & 1 \end{pmatrix}$ defines an associative monoid homomorphism from mixed-precision Lipschitz + coherent-bias + independent-martingale-variance kernel certificates into $\mathrm{GL}_3(\mathbb{R}_{\ge 0})$, with exact $P$-fold power $\Phi(L, b, v)^P = \Phi(L^P, b\frac{L^P-1}{L-1}, v\frac{L^{2P}-1}{L^2-1})$ ($L \neq 1$) and $\Phi(1, Pb, Pv)$ ($L = 1$).
  2. *(Soundness & `propagator.py:353` correction)* For any chain of $P$ morphisms with independent zero-mean rounding errors $\delta_t$ ($\mathbb{E}[\delta_t \mid \mathcal{F}_{t-1}] = 0$, $\mathbb{E}[\delta_t^2 \mid \mathcal{F}_{t-1}] \le v_t$) and biases $|\mathbb{E}[\eta_t]| \le b_t$, total MSE satisfies $\mathrm{MSE}_P \le b_{\mathrm{tot}}^2 + v_{\mathrm{tot}}$, strictly tightening linear Lipschitz bounds and proving exact $\sqrt{P}$ vs $P$ separation at $L = 1$ (`KILL-G1-P1`).
  3. *(Reset-affine adjoint duality)* The segment-reset scan monoid $\begin{pmatrix}(1-r)a & b\\ 0 & 1\end{pmatrix}$ is associative for all $r \in \{0, 1\}$ and its reverse-mode cotangent propagation is the opposite monoid $M^{\mathrm{op}}$.
- **Lean 4 Blueprint:** 100% elementary `Matrix (Fin 3) (Fin 3) ℝ` induction + `ring` / `geom_sum_eq`; immediately certifies a fixed version of `halo_contracts/graph/propagator.py`!

### Proposal `W4.5`: SST-Preserving Orthogonal SVD Souping, Rank-$r$ Erasure Cliff & Muon Curl-Reversal Threshold (`B3` × `F1` × `V7.5-Soup` × `LAW-A03/A13`)
- **Paper Target:** `P4` (`Noise-Penalized Minimax Odd-Polynomial Polar Orthogonalization`)
- **Crisp Statement:**
  1. *(SST invariance under SVD souping)* If $U_k^\top \Delta W_s = 0$ and $\Delta W_s V_k = 0$ for all $s$, then every rank-$r$ best Frobenius approximation $\mathcal{T}_r(\sum_s \alpha_s \Delta W_s)$ satisfies $U_k^\top \mathcal{T}_r(\cdot) = 0$ and $\mathcal{T}_r(\cdot) V_k = 0$.
  2. *(Rank-$r$ Bi-Orthogonal Erasure Cliff)* If $\Delta W_1, \Delta W_2$ have rank $r$ with bi-orthogonal row and column spaces ($U_1^\top U_2 = 0$, $V_1^\top V_2 = 0$) and $\alpha_2 \sigma_1(\Delta W_2) < \alpha_1 \sigma_r(\Delta W_1)$, then $\mathcal{T}_r(\alpha_1\Delta W_1 + \alpha_2\Delta W_2) = \alpha_1 \Delta W_1$ identically (**exact 0% retention of $\Delta W_2$**, formalizing `LAW-A03`!). Conversely, if $\mathrm{row}(\Delta W_2) \subseteq \mathrm{row}(\Delta W_1)$ and $\Delta W_1^\top \Delta W_2$ has trace $0$ (shared-`A` orthogonal LoRA, `V7.5-Soup` geometry), then $\mathcal{T}_r(\alpha_1\Delta W_1 + \alpha_2\Delta W_2) = \alpha_1\Delta W_1 + \alpha_2\Delta W_2$ with **zero truncation error** and Pythagorean norm $\sqrt{\alpha_1^2\|\Delta W_1\|_F^2 + \alpha_2^2\|\Delta W_2\|_F^2}$.
  3. *(Muon Spectral-Conditioning Reversal)* For $G = \mathrm{diag}(\sigma_1, \sigma_2, \dots, \sigma_m)$ with $\sum_{i=2}^m \sigma_i > \sigma_1 > 0$, any bias/curl perturbation $B = \mathrm{diag}(0, -b, \dots, -b)$ with $\sigma_2 < b < \sigma_2 + \frac{\sigma_1^2}{(m-1)\sigma_2}$ satisfies $\langle G, G + B\rangle > 0$ (strict SGD ascent) **simultaneously with** $\langle G, \mathrm{Polar}(G + B)\rangle = \sigma_1 - \sum_{i=2}^m \sigma_i < 0$ (strict Muon descent!).
  4. *(Discrete Duhamel Pass-Untying Leverage)* For a $P$-pass looped block with tangent propagators $\|M_j\|_2 \le \gamma$, untying a perturbation from all passes $0\dots P-1$ to the terminal pass $P-1$ reduces the first-order exit sensitivity bound by exactly $\frac{\gamma^P - 1}{\gamma - 1}$ (`23.41×` at $P=3, \gamma = 4.26$, and $1 + \gamma = 5.26\times$ for Pass 1–2 `MessageGate`s).
- **Lean 4 Blueprint:** Diagonal/SVD spectral algebra + `Finset.sum` inequalities; part (3) closes in <25 lines of `nlinarith`, and part (4) is a direct geometric-series triangle inequality over `Fin P`!

---

## 7. Actionable Engineering Implications (Immediate Value Beyond Papers)
1. **Fix `halo_contracts/graph/propagator.py:353`:** Replace `mp.sqrt(e_f**2 + e_g**2)` with the exact associative monoid $\Phi(L, b, v)$ law `mp.sqrt((L_g * e_f)**2 + e_g**2)` (and propagate `b` and `v` separately) to eliminate the `67.7%` unsound underestimate on non-contractive looped graphs.
2. **Use `THM-H10` 16-bit Keyed SR on Graded Advantages & Theorem-LP Pipelines under Muon:** Deterministic BF16 RTN introduces Level-2 Frobenius non-integrable curl (`+3.00e-2` on `Fin 4`, `1/r` vortex sheets in Clip-Cov), which Muon amplifies by $\kappa(\nabla J)$; 16-bit Keyed SR annihilates quantization curl identically at `13–17` int ops/elem and `0` extra HBM bytes.
3. **Avoid Graded GRPO Std-Normalization (Keep Dr. GRPO / Exact LOO):** On continuous/graded KernelForge speedup rewards ($m \ge 4$), GRPO std-norm is a **nowhere-integrable contact 1-form** ($\omega \wedge d\omega \equiv -2$), whereas Dr. GRPO (`A_g = R_g - mean R`) is Level 0 Exact and DAPO + Dr. GRPO stays Level 1 Conformally Exact with $J$ as a global Lyapunov function.
4. **Upgrade `LAW-A03` with the Exact Bi-Orthogonal vs. Shared-Subspace Criterion:** Before rank-$r$ SVD souping two orthogonal LoRAs, measure principal angles between their right subspaces `A_1, A_2`; if disjoint, check $\alpha_2 \sigma_1(\Delta W_2) > \alpha_1 \sigma_r(\Delta W_1)$ (or keep rank $2r$) so $\Delta W_2$ is never erased at the bi-orthogonal cliff!
