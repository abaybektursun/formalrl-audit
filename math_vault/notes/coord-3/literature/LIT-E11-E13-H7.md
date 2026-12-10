# LIT-E11-E13-H7: prior art, published constants, conflicts and testable conjectures for E11, E13, H7

Scout `lit4` for coordinator `math-swarm-3-stochastic-dynamical`, wave 4. Session date 2026-12-03.

Effort: about 20 web searches and 55 page fetches.
- Raw HTML/text cache: `scratch/coord-3/wave4/lit/dl/` (`<name>.html`, `<name>.txt`).
- Fetch tool: `scratch/coord-3/wave4/lit/tools/get.sh`.
- Scout check scripts: `scratch/coord-3/wave4/lit/checks/`. All exit 0.

Prior scout notes that this file does not repeat: `LIT-E1-E2-F1.md` and `LIT-E3-E5-E9.md`. They cover TreeRL, TreePO, Tree-GRPO, Cui Clip-Cov/KL-Cov, M2PO, TRM, AReaL, A-3PO, POPO, ExGRPO, ARG, AR3PO, CISPO, IcePop and Cheng.

## 0. Tags and bottom line

- **[OPENED]**: arXiv/ar5iv HTML fetched this session and read as text. Quotes and equations come from that text.
- **[ABSTRACT]**: only the arXiv abstract page was read (no HTML version exists).
- **[SNIPPET]**: seen only in a search-result summary, not opened.
- **[SCOUT]**: my own derivation. The ones marked "checked" have a script in `checks/`.

| Problem | Settled in the literature (cite, do not claim) | Still open (our room) |
|---|---|---|
| E11 | LOO sibling baseline at a branch point is conditionally unbiased; scalar-advantage variance drops by K/(K−1)·Var(V(s_t)) (BPO Thm 4.3). Expected quadratic variation of the success martingale is V(1−V) (TRACE Prop 2). Lower reward-contrast variance does not imply lower gradient variance (paired rollouts, Prop 3). Node shrinkage toward the group mean with pseudo-count n_prior = 2 (RTMC). | No gradient-MSE criterion for tree vs root baseline anywhere. Every published node shrinkage is self-inclusive. BPO/ARPO/TreeAdv/TRACE/TreeRL fork rules are outcome- or continuation-dependent, hence biased. |
| E13 | Variance-optimal IS proposal ∝ per-sample gradient norm (Zhao–Zhang 2015; Needell et al.; Katharopoulos–Fleuret 2018, with a closed-form gain and an "is IS worth it" switch). PER constants. First PER for LLM-RL (FreshPER) uses \|A\|^α e^{−αΔ/τ}. First-order entropy-change formulas (clip-low/high, entropy polarity, SCOPE-RL). Biased-SGD convergence under relative bias m < 1 (Ajalloeian–Stich). | No entropy intervention anywhere has a direction or bias guarantee; all published "guarantees" are first-order entropy formulas. No LLM-RL replay uses a score-energy priority. |
| H7 | BF16 rounding is a root cause of rollout/trainer mismatch (FP16 paper; TIM origin; rounding-location). SR and error feedback for the BF16 weight export (Fair Cast; NVIDIA SR). Storage-resolution floors on IS-cap decisions (CIS). Quantization noise flips ratio-clip decisions (full-pipeline FP8). Chan–Golub–LeVeque condition number for shifted variance. | Nothing applies SR, shifts or midpoint placement to reward/advantage pipelines. No published exact-decision rule for clip/gate thresholds under storage rounding. |

---

## 1. E11: tree-structured rollouts, segment/subtree advantages, help-or-hurt criteria

### 1.1 Per-claim table

| Source | Published formula | Defaults | What is proven there | Relation to THM-E2 / THM-E9 / kills |
|---|---|---|---|---|
| **BPO**, Branching Policy Optimization, arXiv 2607.14171 [OPENED] | Eq (3): Â(s_t, a^{(t,k)}) = G^{(t,k)} − (1/(K−1))Σ_{j≠k} G^{(t,j)}. Eq (4): pre-branch steps get Σ_{t∈B(τ)} λ^{t−t'}·Â_local. The backbone is sibling #1. B = top-M backbone steps by token entropy. | λ = 0.95; K ∈ {4, 8}; M = 4; budget N = 1 + M(K−1); compared at N = 8 vs GRPO | **Thm 4.1:** E[Â \| s_t, a_t^{(t,k)}] = A^π(s_t, a_t^{(t,k)}) for K i.i.d. siblings. **Thm 4.3:** Var(A^BPO_k \| s0) = Var(A^RLOO_k \| s0) − (K/(K−1))·Var(V^π(s_t)). **Cor 4.5:** deeper branches never worse. **Prop 4.7 (sketch):** K = 2, M maximal is optimal in an idealised model. | **Conflicts.** (1) Thm 4.3 is about the variance of a scalar advantage at one branch action, not gradient MSE. It does not contradict THM-E9's 1.14–1.18× LOO MSE on late-decided rewards (see the paired-rollouts row). (2) "BPO estimator unbiased for ∇J" (Thm 4.1, "Consequently") fails as implemented. Pre-branch tokens get λ-propagated local advantages whose conditional mean given (s_t', a_t') is 0. Tokens after the last branch get no advantage at all. (3) Branch points are selected by entropy along the backbone, and the backbone is a sibling. That breaks exchangeability (KILL-E2 K5 mechanism). [SCOUT, checked: `bpo_selection_bias.py`] the t = 0 block has cos(E, ∂J/∂θ0) = −0.230 in a tabular model; when selection depends only on the prefix, the error is 1e−17. |
| **TRACE**, rollout budget allocation, arXiv 2606.11119 [OPENED] | Root allocation, eq (12): V_root(x, m) = 1 − v^m − (1−v)^m. Prefix expansion, eq (15): V_pref = 1 − [r_ij Ṽ + (1−r_ij)(1−Ṽ)]^k. Both solved by DP. Value targets, eq (18): V̂(y) = (1/n_y)Σ_c n_c V̂(c). | — | **Prop 1:** prefix-conditioned prediction MSE is nonincreasing in depth. **Prop 2:** E[[Z]_{t:T} \| F_t] = V_t(1−V_t), with Z_t = V^π(s_t) and quadratic variation [Z]. **Prop 3:** activation allocation dominates uniform in E‖G‖² (under equal conditional energy). | Prop 2 plus the law of total variance [SCOUT, exact] gives Var(V(s_t)) = V0(1−V0) − E[V_t(1−V_t)]. This is the exact "how much is decided by depth t" functional behind early- vs late-decided rewards. **Conflict:** eq (15) allocates continuations using the factual reward r_ij of the trajectory through the anchor. That is outcome-dependent forking, so an LOO sibling group that includes the factual branch is biased (K5 family). Prop 3 maximises E‖G‖², not MSE to ∇J. |
| **"Luck Is Not Skill"**, paired rollouts, arXiv 2609.24144 [OPENED] | g_LOO = (1/G)Σ_i(R_i − mean_{j≠i}R_j)S_i. **Prop 3:** Tr Var(g_paired) − Tr Var(g_indep) = q(1−q)[E‖g_c‖² − (1/G²)E Σ_i r_i‖S_i − S̄‖²]. | G = 8; flip rate q = 0.1 | Prop 1: LOO stays unbiased under coupling. Prop 2: reward-contrast variance 2σ²_pol vs 2(σ²_env + σ²_pol). Exact bandit: reward-contrast variance −9 % (0.495 → 0.450), gradient variance ×2.2 (0.002615 → 0.005845). | The published template for "variance of reward contrasts ≠ gradient variance". Score geometry decides, so an E11 help/hurt rule must weigh score energies, not reward variances alone. Consistent with THM-E1/E9 using score energies W. |
| **RTMC**, rollout-tree MC, arXiv 2604.11037 [OPENED] | Eq (7): Q̂(s,a) = mean of G over visits. Eq (8): V̂(s) = mean of all returns from s. Eq (9): Â = Q̂ − V̂. **Eq (11):** V̂′(s) = (n(s)V̂(s) + n_prior V_prior)/(n(s) + n_prior), with V_prior = group success rate. | **n_prior = 2**; shaping β = 0.05 | Claims Q̂ is unbiased for Q (true per visit) and "unbiased per-step advantage" (false, see right). | Q̂ and V̂ both include the sample's own return, so the KILL-E2 K4 law w_G(π) applies. Eq (11) is the only published node-level shrinkage constant found. At n = 1 it gives Â = (2/3)(G − V_prior): an implicit, inclusive fallback to the root baseline with fixed pseudo-count 2. |
| **TriGRPO**, hindsight credit over trees, arXiv 2611.02706 [OPENED] | A_root = (R − R̄_x)/σ_x (inclusive). EMA μ_k ← (1−α)μ_k + αR̄_k. **Eq (10):** μ(t) = (n_t μ_f + κ μ_c)/(n_t + κ). A_cross = (R − μ(t))/σ_r. A_node = R(τ_j) − R(τ_i). Total, eq (13): A_root + λ_cross A_cross, or λ_node A_node. | **κ = 8, α = 0.3** (code listing); R = 8 roots, L = 12 leaves | **Prop 1:** E[q(s, A⁺) − q(s, A⁰)] = Var_π[q(s, A)]/h(s) ≥ 0 for A⁺ ~ π(·\|s, success). | μ(t) is built from past steps, so it is predictable and gives zero-mean shifts (THM-E1 Cor 1.3 class). Prefix-class shrinkage target with κ = 8 is a published constant for E11's "shrink toward prefix-class targets". A_root is inclusive (THM-E1 Cor 1.5 scale). Node pairs use injected actions, so they are off-policy. |
| **TEMPO**, arXiv 2509.18314v2 (ACL Findings 2026) [OPENED] | V(s_t) = (1/\|D(s_t)\|)Σ_{j∈D(s_t)} r_j. **Â_{i,t} = [r_i − mean(r) + V(s_{t+1}) − V(s_t)]/std(r).** | — | — | A fixed additive mixture of the root baseline and the inclusive subtree TD. Expectation: (1−1/G)∇J + K4-weighted TD blocks. Not a scaled gradient (KILL-E2 K4). It is the published "always add both" alternative to a help/hurt switch. |
| **SPO**, Segment Policy Optimization, arXiv 2505.23564v2 (NeurIPS 2025) [OPENED] | SPO-chain: V̂(s_{t_k}) = (1/N)Σ_j R; Â_k = V̂(s_{t_{k+1}}) − V̂(s_{t_k}); mask M_t = 1[π_old(a_t) < ρ]. SPO-tree: V̂(n) = mean over children; App. E "RLOO": node.reward − parent.reward (the parent mean includes the node). Keeps only nodes with Â ≠ 0; normaliser Z = Σ M. | Tree 6-6-6 (also 4-4-4, 8-8-8); N ∈ {4, 9} chain MC | "MC variance ≤ 0.25" (Bernoulli) only | Fixed fan-out K, inclusive parent mean, so the constant factor 1 − 1/K is fine (THM-E2 designed forking). But the probability mask is action-dependent (outside THM-E2 Lemma 0), and the Â ≠ 0 filter and Z normaliser are data-dependent, so biased. Early-finishing leaves (`finish_reason ≠ length`) stop at shallow depth: the STOP-as-action case of KILL-E2 K5(c). |
| **ARPO**, arXiv 2507.19849 (ICLR 2026) [OPENED] | Branch if P_t = α + β·ΔH_t > τ, with ΔH_t = Normalize(H_t − H_initial) after tool calls; Z branches. Hard: shared tokens get (1/d)Σ_i Â_i. Soft (default): plain GRPO over all M samples. | **M = 16, N = 8, α = 0.5, β = 0.2, τ = 0.5** (so: branch iff ΔH > 0) | App. D.1: the soft GRPO objective decomposes into a shared part and a post-branch part | Leaf-uniform flat GRPO over branch-multiplied samples gives the multiplicity tilt E[MR]/E[M] (KILL-E2 K5). The branch decision depends on post-tool-call entropy of the trajectory being extended, which is prefix-measurable at branch time, so the tilt is the only bias. |
| **TreeAdv**, arXiv 2601.03703 [OPENED] | Eq (3): A^tok_{i,t} = (1/\|S(a_{i,t})\|)Σ_{ℓ∈S} A_ℓ; eq (4) uses it in per-trajectory sums (1/K)Σ_iΣ_t. Entropy-threshold branching. | — | none | [SCOUT, algebra] Σ_{i∈S} A^tok = Σ_{ℓ∈S} A_ℓ on every shared token. So at r = 1 the gradient is identical to flat GRPO on the same forest; only clipping differs. ARPO-soft has the same property. Their "lower-variance" claim cannot come from the advantage redistribution at first order. |
| **RTPO**, arXiv 2608.18682 [OPENED] | Hybrid state-matched sibling estimator. **Eq (56):** E[A^H_{j,k} \| S_k, u_{j,k}] = ((G−2)/(G−1))A^π. Trajectory-level, eq (57): ((G−1)/G)A^π + ((G−1)/G)(V^π(S_{i,k}) − μ_R), an upstream contamination term. | — | (a)–(c) of their proposition | Eq (57) is the per-step reading of THM-E1 Cor 1.5: a trajectory baseline at step k carries V(s_k) − μ_R. That is exactly the "signal" a sibling baseline removes. |
| **GRPO-MA**, "Why tree-style branching matters", arXiv 2509.24494 [OPENED] | K thoughts × M answers; V(th_i) = (1/M)Σ_j R_ij. **Eq (2), delta method:** Var[A(s_i)] ≈ (1/(M σ²_μ))Σ_k(δ_ik − 1/K − μ̃_i μ̃_k/(K−1))² σ²_{R_k}. | T4A4 (K = 4, M = 4) | Leading O(1/M) term only | The ANOVA form of a help/hurt criterion: within-node noise σ²_R/M against between-node signal σ²_μ. It ignores score geometry. |
| **GiGPO**, arXiv 2505.10978 [OPENED] | A = A^E(τ) + ω·A^S(a_t), with A^S normalised within an anchor-state group | **ω = 1** "with no further tuning" | — | Another fixed additive mixture (cf. TEMPO). Anchor groups are inclusive. |
| **VinePPO**, arXiv 2410.01679 [OPENED] | V̂_MC(s_t) = (1/K)Σ_k R(η_k); Â = r + V̂(s_{t+1}) − V̂(s_t) from independent rollouts | **K = 9** | — | Independent MC rollouts (not shared with training samples), so unbiased TD. The "chain" reference point that tree methods amortise. |
| **TreeGRPO** (diffusion), arXiv 2512.08153 [OPENED] | Weighted aggregation Σ w_k R_k with w ∝ action probabilities | — | Prop 5.1: Var ≤ single-sample variance if ESS > 1 (assumes conditional independence) | Advantage variance only; same caveat as BPO. |
| **Tree-OPO**, arXiv 2509.09284 [OPENED] | Constrained "SAE" projection of advantages onto tree-order constraints | — | Thm 3.4: Var[a*] ≤ Var[r] for the projection; Thm 3.5: projection reduces estimation-to-class error | A projection of advantage vectors (shrinkage onto a convex set); no gradient-MSE statement. |

### 1.2 What a correct E11 selection rule must respect (from the above)

1. Forks: decisions must be measurable with respect to the prefix only. Entropy along the *backbone's future* (BPO), the factual reward (TRACE eq 15) or "finish at shallow depth" (SPO) all break sibling exchangeability. Checked instance: cos = −0.23.
2. The quantity that separates "early-decided" from "late-decided" is Var(V(s_t)) = V0(1−V0) − E[V_t(1−V_t)]. BPO's scalar gain is (K/(K−1)) times this.
3. Gradient MSE needs score energies on both sides (paired-rollouts Prop 3). The sibling-TD score covers only the subtree actions; the root-baseline score covers the whole trajectory.
4. Published shrinkage constants: RTMC n_prior = 2 toward the group mean (inclusive); TriGRPO κ = 8 toward a task-type EMA (predictable). Both use fixed pseudo-counts, and none is gradient-MSE optimal.

---

## 2. E13: IS-optimal replay priority, PER, entropy remedies with bias control

### 2.1 Optimal IS proposals and selection

| Source | Published formula | Defaults | What is proven there | Relation to THM-E3 F10 / kills |
|---|---|---|---|---|
| **Zhao & Zhang**, ICML 2015, arXiv 1401.2753 [OPENED, ar5iv] | Eq (4): min_p (1/n²)Σ_i p_i^{−1}‖∇φ_i(w)‖². **Eq (5):** p_i = ‖∇φ_i‖/Σ_j‖∇φ_j‖. Eq (6): relax to Lipschitz/upper bounds G_i. | — | Lemma 1: per-step progress ∝ −Var((n p_i)^{−1}∇φ_i) | **THM-E3 F10 is this result** (with ‖A S w‖ as the per-sample gradient norm). Cite it. Needell–Srebro–Ward 2014 and Alain et al. 2015 are cited there for the same [SNIPPET]. |
| **Katharopoulos & Fleuret**, ICML 2018, arXiv 1803.00942 [OPENED, ar5iv] | Eq (7): argmin_P Tr V[G_I] = argmin E‖G_I‖². **Eq (21)–(23):** Tr V_u[G] − Tr V_g[wG] = (mean‖G_i‖)²·B·‖g − u‖². **Eq (27):** 1/τ = 1 − ‖g − u‖²/Σ_i g_i². Use IS iff τ > τ_th; speedup guaranteed if B + 3b < 3τb. | presample B, resample b | Variance-reduction identity (exact for a finite pool) | [SCOUT, checked: `chi2_is_identity.py`, 2000 pools, max deviation 7.6e−14] General form: Tr V_q − Tr V_{q*} = (mean‖G‖)²·χ²(q*‖q). This makes the E13 target ("≥ 20 % IS-variance cut vs best fixed γ") a closed-form χ²(q*‖q_γ) computation. |
| **Kahn & Marshall 1953 / Owen, MC book ch. 9** [SNIPPET; the paired-rollouts paper cites Kahn–Marshall for coupling] | q*(x) = \|f(x)\|p(x)/E_p\|f\|; Var_{q*} = (E_p\|f\|)² − μ² | — | classical | Scalar case of the row above. |

### 2.2 Replay priorities in (LLM-)RL

| Source | Published formula | Defaults | What is proven there | Relation |
|---|---|---|---|---|
| **PER**, Schaul et al., arXiv 1511.05952 [OPENED, ar5iv] | P(i) = p_i^α/Σ_k p_k^α; p_i = \|δ_i\| + ε (proportional) or 1/rank(i). w_i = (N·P(i))^{−β}/max_j w_j, with β annealed to 1. | **α = 0.6, β0 = 0.4** (proportional); **α = 0.7, β0 = 0.5** (rank) | none (β = 1 "fully compensates") | β < 1 is a power tilt, i.e. biased; the max-normalisation is a data-dependent scalar. Its \|δ\|^α prior is the γ family that KILL-E3-priority-gamma-one kills. |
| **FreshPER**, arXiv 2604.16918 [OPENED] | p_i = p_i^base·exp(−Δ_i/τ); p^base = \|r_i\| + ε (GRPO) or \|Â_i\| + ε (PPO). PER IS weights eq (15). ESS ≤ n·exp(−D_KL) via χ² = e^{D_2} − 1 ≥ e^{KL} − 1. | **τ ∈ {500, 1000, 1500}** (Sokoban 500, FrozenLake 1000); IS **β = 0.4**; stratified sum-tree | ESS heuristic (KL ≈ cΔ assumed) | P ∝ \|A\|^α e^{−αΔ/τ}: exactly the \|A\|^γ e^{−λk} family. THM-E3 F3/F4 (γ useless for binary success caches; freshest-first only under F3's hypothesis) and F10 apply. Claims "first PER for LLM/VLM RL". |
| **Video-FLAIR**, arXiv 2608.26495, App. J [OPENED] | p = \|S_verifier\| + (1 − R_ans); max-heap per prompt; reward bonus ΔR = γ_r·min(p_old/2, 1); Ã = clip(w_IS, w_min, w_max)·A | **γ_r = 0.15** | none | No 1/(Nq) selection correction: prioritised selection reshapes the objective (THM-E3 F5). The priority also enters the reward. |
| **POPO** (2606.01281), **AR3PO**, **ExGRPO**, **ARG** | see `LIT-E3-E5-E9.md` §1.1 | — | — | already dissected |

### 2.3 Entropy-collapse remedies (formulas; none gives a direction or bias guarantee)

| Source | Published formula | Defaults | What is proven there | Relation to THM-E3 cov gate / KILL-E3-cov-gate |
|---|---|---|---|---|
| **DAPO** clip-higher, arXiv 2503.14476 [OPENED; constants from that text and from the FP16 paper's table] | clip(r, 1 − ε_low, 1 + ε_high) | **ε_low = 0.2, ε_high = 0.28** | — | A ratio-dependent mask, so action-dependent. |
| **Clip-Low / Clip-High**, arXiv 2509.26114 [OPENED] | **Thm 1 (PG, tabular, random reward):** ΔH = μνη d(s)[p_k(E Q − E[Q\|X_k]) − q_k(E Q − E[Q\|Y_k])] + O(η²), with Q = π(log π + H), X_k = {r < 1 − ε_low}, Y_k = {r > 1 + ε_high}. Thm 2: the NPG analogue. | Recipe: **ε_high = ∞, ε_low = 0.15** | First-order entropy change from clipping alone | Symmetric 0.2/0.2: clip-high dominates, so entropy falls. Gives the entropy side of a trust region but no reward-direction statement. |
| **CE-GPPO**, arXiv 2509.20712v4 [OPENED] | ℓ = β1·(1−ε)/sg(δ)·δ·Â if δ < 1−ε and Â < 0; β2·(1+ε)/sg(δ)·δ·Â if δ > 1+ε and Â > 0; otherwise PPO | **β1 = 0.5, β2 = 1** (also 0.75/1) | gradient magnitude bounded by β(1±ε) | Restores clipped gradients with tunable weights: a sign-and-ratio-dependent reweighting. |
| **Entropy polarity**, arXiv 2605.11775 [OPENED] | **Thm 1:** ΔH_t = −ηA t1(s,y) + ηA t2(s) + O(η²), with t1 = p_y(H + log p_y) and t2 = Σ_v p_v²(H + log p_v) ≥ 0. Polarity P = A·T, T = t2 − t1. Sign threshold p_y = e^{−H}. | Gate **γ_gate = 0.3·h_ref**; DAPO clip [0.2, 0.28] | Per-token first-order entropy effect (single-state softmax) | A forward-computable per-token entropy effect: the natural "benefit" side of a bias-budgeted gate. Cross-token / shared-parameter effects are ignored (Token Hidden Reward, arXiv 2510.03669 [OPENED, not read in detail], addresses them). |
| **BAPO**, arXiv 2510.18927 [OPENED] | Eq (8): raise c_high and c_low in steps δ1, δ2 until \|Σ_{A>0} π·min(rA, clip(r, 0, c_high)A)\| / \|Σ π·min(rA, clip(r, c_low, c_high)A)\| ≥ ρ0 | ρ0, ranges [a±, b±]: values not found in the text read | Prop 2: entropy difference under PPO (tabular) | A data-dependent *loss-composition* budget, the closest published analogue to E13's budget. It constrains loss shares, not gradient bias. |
| **SCOPE-RL**, arXiv 2510.08141 [OPENED] | Thm 1/2: ΔH(T) = −η Σ_{a*} π^T(a*\|s) Cov_π(z(s, a′), δ_{a′a*} − π(a′\|s)); dΔH/dT \|_{T=1} > 0 whenever ΔH(1) < 0 | DAPO uses ε_high = 0.3 in their text (vs 0.28 elsewhere) | Positive high-temperature samples counteract collapse (first order) | "Deliberate bias" from temperature; no bias bound. |
| **Cheng et al.**, arXiv 2506.14758 | ψ = min(αH, \|A\|/κ) | κ = 2, α = 0.4 | "direction preserved" = sign of A only | see `LIT-E3-E5-E9.md` §3 |

### 2.4 Bias budgets and first-order guarantees for biased gradients

| Source | Published statement | What it implies for E13(2) |
|---|---|---|
| **Ajalloeian & Stich**, arXiv 2008.00051 [OPENED, ar5iv] | Def 1: g = ∇f + b + n. **Assumption 4:** ‖b(x)‖² ≤ m‖∇f(x)‖² + ζ², with 0 ≤ m < 1. **Lemma 2:** E[f_{t+1} − f_t] ≤ (γ(m−1)/2)‖∇f‖² + γζ²/2 + γ²Lσ²/2 for γ ≤ 1/((M+1)L). **Remark 1:** budgets measured relative to the *stochastic* gradient (Hu et al. 2020a) are weaker and need m ≤ μ/L. | E13's rule, Σ_{t∈T}\|A_t\|\|s_t\|/N ≤ ρ\|ĝ_LOO\|, is a stochastic-relative budget. Per sample it gives ⟨ĝ_gated, ĝ_LOO⟩ ≥ (1−ρ)‖ĝ_LOO‖². In expectation ‖E b‖ ≤ ρE‖ĝ‖ ≤ ρ‖∇J‖·sqrt(1 + B_simple/B), i.e. m = ρ², ζ² = ρ²·trΣ/B. No first-order reversal against ∇J holds if ρ < (1 + B_simple/B)^{−1/2} (sufficient). |
| **McCandlish et al.**, arXiv 1812.06162, App. A [OPENED, ar5iv] | E\|G_B\|² = \|G\|² + trΣ/B (A.1). Unbiased \|𝒢\|² = (B_big\|G_big\|² − B_small\|G_small\|²)/(B_big − B_small); 𝒮 = (\|G_small\|² − \|G_big\|²)/(1/B_small − 1/B_big) (A.2). B_simple = trΣ/\|G\|². | [SCOUT] Budget against an unbiased \|∇J\|²: (bias bound)² ≤ ρ²·max(0, \|𝒢\|²), or use the cross-fitted ⟨ĝ^(1), ĝ^(2)⟩. Then Assumption 4 holds in expectation up to the estimator's own noise. |
| **AIS**, arXiv 2605.13907, Prop 1 [OPENED] | g(α) = (1−α)g0 + αg1, b1 = 0: **α* = (‖b0‖² + σ0² − κ)/(‖b0‖² + σ0² + σ1² − 2κ)**; practical α* = ‖b0‖²/(‖b0‖² + σ1²) | The convex-mixture template for E13(3). The mixture bias is (1−α)b0. The plug-in needs cross-fitting (‖b̂0‖² is biased upward by its noise). |
| Demidovich et al., "A guide through the zoo of biased SGD", arXiv 2305.16296 [fetched, not read] | "Biased ABC" assumption family | Broader assumption catalogue, if needed. |

---

## 3. H7: low-precision RL estimators, SR/shift tricks, exact decisions

### 3.1 Rollout/trainer precision mismatch

| Source | Published formula / finding | Defaults | Proven / measured | Relation to H7 / THM-E9 Part B |
|---|---|---|---|---|
| **FP16 instead of BF16**, arXiv 2510.26788 [OPENED] | IS eq (5); **TIS eq (6):** min(ρ, C)·∇log π·A; **MIS eq (7):** ρ·1{ρ ≤ C}·∇log π·A; token-TIS on GRPO (Yao et al.); seq-MIS (Liu et al.) | **C = 3.0**; clip 0.2/0.28; dual-clip c = 10 | BF16 → FP16 (7 → 10 mantissa bits) cuts sequence log-prob mismatch about 24×; the gap grows with length | Precision of the storage format, not the algorithm, is the first-order lever. H7's (1,8,7) = BF16-like storage. |
| **TIM origin**, arXiv 2610.40945 [OPENED] | δ_t = ℓ_t (policy lag) + e_t (numerical discrepancy), split by a trainer forward at θ_old | FP8 sampler with 128×128 blocks, dynamic activations | e ≈ **0.02 nats/token**, constant over training; centring removes its first-order bias; PPO-clip fails under quantisation | A constant per-token offset: exactly the kind of error a shift-equivariant estimator absorbs. |
| **CIS**, arXiv 2609.32444 [OPENED] | **Lemma 3.1:** k_t = p_t + (1−p_t)e^{ε_t}, ε_t = log-odds displacement. **Eq (4):** f_λ = min{k_t, 1 + λ(1−p_t)}. Floor φ_t = max(1 − p_t, κ). Thm 3.2/3.3: second-moment bound and bias–variance bound. | **λ = 2.3, κ = 5×10⁻³** | Without the floor "the truncation acts on rounding error rather than on the mismatch" (accuracy 34.78 → 29.02). k is computed from the log-prob difference, which stays finite when p rounds to 1 in bf16. | **Published prior art for the storage-resolution rule** of H7's exact-decision placement: a threshold narrower than one storage ulp decides on rounding noise. |
| **Full-pipeline FP8 RL**, arXiv 2609.22870 [ABSTRACT] | "compounded FP8 quantization noise distorts the importance ratio, disproportionately pushing negative-advantage tokens outside the trust region and erroneously zeroing out their gradients" | Calibrated Clipping: match the FP8 lower-clip quantile to BF16 | empirical | Direct evidence that ratio-clip *decisions* flip under rounding. This motivates H7's midpoint rule. |
| **Rounding-location alignment**, arXiv 2610.32951 [ABSTRACT] | Keep RoPE, SwiGLU and residual-RMSNorm intermediates in FP32 until the BF16 output | RoPE alone suffices | empirical, 4 Qwen models | Where rounding happens matters more than the global format. |
| **DVP**, arXiv 2512.23087 [OPENED] | **Thm 3.1:** b = E_train[(exp(−Δ_y) − 1)∇log π R], Δ_y = sequence log-prob mismatch | — | exact identity | — |
| **AIS**, arXiv 2605.13907 [OPENED] | α* mixing between uncorrected and IS gradients (see §2.4) | — | Props 1–3 | — |
| **Jet-RL**, arXiv 2601.14243 [OPENED, abstract part] | Unified FP8 precision flow for training and rollout | 33 % rollout / 41 % training / 16 % end-to-end speedup | empirical | BF16-train + FP8-rollout collapses on long rollouts. |
| **FP8-RL** (NVIDIA veRL), arXiv 2601.18150 [ABSTRACT] | W8A8 blockwise FP8 rollout, FP8 KV cache with per-step QKV rescale, token TIS/MIS | up to 44 % rollout throughput | empirical | — |
| **VeXact**, zero-mismatch diagnostic, arXiv 2605.14220 [OPENED, abstract] | Isolates TIM with a zero-mismatch reference | — | Small token-level disagreements alone can cause collapse | — |
| Yao et al. blog (TIS), Liu et al. "When speed kills stability" (MIS) | — | — | — | [SNIPPET]: cited secondhand by the FP16 paper and TIM origin. |

### 3.2 Stochastic rounding, error feedback, shifts

| Source | Formula | What is proven there | Relation |
|---|---|---|---|
| **Fair Cast**, arXiv 2610.41073 [OPENED] | Dead zone: RN maps Δ → 0 when \|Δ\| < u/2 ≈ \|w\|/256, with bf16 u = 2^{⌊log2\|w\|⌋−7}. **SR:** export the upper neighbour with p = (θ − ⌊θ⌋)/u, so E q = θ. Implementation: "adds 16 uniformly distributed random bits to the fp32 bit pattern and truncates". **Error feedback:** q_t = RN(θ_t + r_{t−1}), r_t = θ_t + r_{t−1} − q_t, \|r_t\| ≤ u/2, Σ_{s≤t}(q_s − θ_s) = r_{−1} − r_t. | Measured: 0.4–0.5 % of served weights change per step (Qwen3-1.7B, η = 1e−6); the sampler lags 50–150 steps. Fair Cast is ahead on 18 of 25 seed pairs. | The error-feedback telescoping is a drop-in template for running reward/advantage accumulators in (1,8,7): accumulated error ≤ u forever. |
| **NVIDIA SR for RLVR**, arXiv 2611.13545 [OPENED] | \|u\| < ULP(w0)/2 ⇒ Q^RN(w0 + u) = Q^RN(w0) ("weight sticking"); Q^SR(w) = w⁺ with probability (w − w⁻)/(w⁺ − w⁻) | BF16 ULP = 8× FP16 ULP; SR closes the BF16–FP16 convergence gap | — |
| **Ozkara, Yu, Park**, arXiv 2502.20566 (AISTATS 2025) [fetched; abstract via snippet] | SR is an unbiased quantiser | BF16 + SR beats (BF16, FP32) mixed precision up to 6.7B | — |
| **El Arar, Sohier, de Oliveira Castro, Petit**, arXiv 2304.05177 [OPENED] | Textbook y = Σx_i² − s²/n vs two-pass z = Σ(x_i − m)²; condition number **K_2 = ‖x‖_2/√y** (Chan–Golub–LeVeque 1983); K_1 = ‖x‖_1/√(ny) | Under SR the forward error is O(√n·u) with probability ≥ 1 − λ (Thms 4, 7), instead of nu; textbook and two-pass SR biases are equal at first order with opposite signs | [SCOUT] With a shift c, K_c = sqrt(1 + n(m − c)²/y). H7's failure (spread < u\|R\|) is K ≫ 1/u. A batch-independent shift within O(spread) of the mean gives K = O(1). This is Chan–Golub–LeVeque's shifted-data algorithm. |
| Wikipedia, "Algorithms for calculating variance" [OPENED; secondary] | Shifted-data algorithm with K any constant near the mean; Welford; Chan pairwise combination | — | Secondary source for the attribution only. |

### 3.3 Midpoints and exact decisions

| Source | Statement | Status |
|---|---|---|
| Muller, "midpoints" paper (perso.ens-lyon.fr/jean-michel.muller/midpoints_TC_publies.pdf) | "midpoint … a number exactly halfway between two consecutive floating-point numbers … The midpoints are the values where the function x ↦ RN(x) is discontinuous" | [SNIPPET] |
| **[SCOUT, checked: `midpoint_decision.py`]** | Under RN to (1,8,7), with τ the midpoint of consecutive a < b: RN(x) ≥ b ⇔ x > τ, or x = τ and ties-to-even selects b. 0 mismatches off the tie in 8.0×10⁶ binary32 inputs; 985 at x = τ. (1,8,7) midpoints are binary32-representable, so the tie *does* occur and the tie rule must be fixed in the spec. | checked |
| **[SCOUT, checked]** | Under SR no threshold is exact: for τ ∈ F and x = τ + ulp/4, P(SR(x) > τ) = 0.248, predicted 0.25. Midpoint exactness needs RN storage, or a decision taken before SR. | checked |
| [SCOUT] | The midpoint rule removes only the final storage rounding. Upstream binary32 error needs an error-bound filter (Shewchuk 1997, adaptive predicates: decide if \|x̂ − τ\| > errbound, else recompute exactly). | Shewchuk attribution from memory [UNVERIFIED] |
| CIS floor (above) | A threshold narrower than the storage resolution decides on rounding error | [OPENED]: empirical prior art |
| **[SCOUT, checked: `e4m3_tie_parity.py`]** | Tie rule. For a strict "x > τ" decision, τ's lower neighbour must be even (RNE then sends the tie down). For "x ≥ τ", τ's upper neighbour must be even. In e4m3, 0.1796875 sends the tie up (unsafe for ">"); 0.1953125 sends it down (safe). h7 adopted 0.1953125. | checked |
| **"When Double Rounding is Correct"**, arXiv 2610.09005 [OPENED] | Rule rnd-RTO-RNE (Boldo–Melquiond 2005; Flocq `round_N_odd`): round-to-odd into an intermediate with w1 + 2 ≤ w2 bits, then RNE to the target, equals direct RNE ("the additional digit preserves halfway cases"). Directed final modes need 1 extra bit. | binary64 → binary32 (round-to-odd) → (1,8,7) is correct; binary64 → binary32 (RN) → (1,8,7) double-rounds (cx4's impl/e1 finding). Citation for the method: Boldo & Melquiond, IEEE TC 57(4):462–471, 2008 [SNIPPET bibliographic data]. |

---

## 4. Consolidated conflicts with THM-E2 / THM-E3 / THM-E9 and the kills

1. **BPO Thm 4.1 vs KILL-E2 K5 and THM-E2 Lemma 0.**
   - Entropy-top-M branch selection on the backbone makes the backbone sibling non-exchangeable.
   - Checked: cos = −0.23 on the t = 0 block.
   - Pre-branch tokens get conditional-mean-zero signal; post-branch non-branch tokens get none.
   - So "unbiased for ∇J" is false as implemented.
2. **BPO Thm 4.3 / TreeGRPO Prop 5.1 / Tree-OPO Thm 3.4 vs THM-E9's 1.14–1.18× late-decided MSE.**
   - These are scalar advantage-variance statements, so there is no contradiction.
   - Paired-rollouts Prop 3 gives a published exact counterexample class: reward-contrast variance −9 %, gradient variance ×2.2.
3. **RTMC "unbiased per-step advantage" vs KILL-E2 K4.**
   - Q̂ and V̂ include the own return, so the K4 law w_G(π) applies.
   - Its n_prior = 2 shrinkage is inclusive.
4. **TEMPO and GiGPO fixed additive mixtures vs KILL-E2 K4.**
   - The inclusive TD parts carry w_G(π) weights.
   - Their sum with the root term is not a scaled gradient.
5. **TreeAdv and ARPO-soft.**
   - [SCOUT, algebra] They are gradient-identical to flat GRPO at r = 1, so their variance claims cannot come from redistribution at first order.
   - ARPO's branch multiplicity gives the K5 tilt E[MR]/E[M].
6. **TRACE eq (15) vs THM-E2 designed forking.**
   - Branch budgets depend on the factual reward below the anchor.
   - So an LOO sibling group that includes the factual branch is biased.
7. **SPO probability mask and Â ≠ 0 filter vs THM-E2 Lemma 0 / THM-E1 Thm 1.**
   - Both are action-dependent or data-dependent weights, so both are biased.
8. **FreshPER and PER vs THM-E3 F3/F4/F10 and KILL-E3-priority-gamma-one.**
   - Their priority is \|A\|^α e^{−αΔ/τ}.
   - β < 1 is a power tilt.
9. **Video-FLAIR replay vs THM-E3 F5.**
   - Prioritised selection is used without a 1/(Nq) correction.
   - The priority is also added to the reward, so the objective is reshaped.
10. **Cheng et al., BAPO, CE-GPPO, clip-higher vs KILL-E3-cov-gate-sign-and-variance.**
    - None provides a gradient-direction guarantee.
    - The only rigorous template is Ajalloeian–Stich Assumption 4 with a bias measured relative to ∇f, not to ĝ.
11. **No conflict found with THM-E9 Part B (precision).**
    - CIS's floor and Full-pipeline FP8's clip flips are independent confirmations of the "decisions at storage resolution" failure mode.

---

## 5. Scout checks (`scratch/coord-3/wave4/lit/checks/`)

| Script | Claim | Result |
|---|---|---|
| `chi2_is_identity.py` | Tr V_q − Tr V_{q*} = (mean‖G‖)²χ²(q*‖q); Katharopoulos eq (23) as the case q = uniform | max relative deviation 7.6e−14 over 2000 random pools |
| `midpoint_decision.py` | RN midpoint thresholds are exact off the tie; SR thresholds are not | 0 / 8,006,000 mismatches off the tie; SR misfire 0.248 (predicted 0.25) |
| `bpo_selection_bias.py` | Entropy-selected forks with the backbone as a sibling are biased; prefix-only selection is exact | t = 1 block error 1.4e−17; worst cos on the t = 0 block −0.230 |
| `e4m3_tie_parity.py` | Tie direction of e4m3 midpoints 0.1796875 and 0.1953125 under RNE | 0.1796875 sends the tie up; 0.1953125 sends it down |

---

## 6. Exact testable conjectures (append-ready)

**C-E11-1 (gradient-MSE help/hurt switch, ANOVA form).**
- Setting: node u with n_u children, sibling sums computed without the sample's own subtree.
- Estimate τ̂²_u = MSB_u − MSW_u/n̄_u, which is unbiased for Var(V(child) | u).
- Define the expected score energies W_sub (actions inside the child subtree) and W_full (whole trajectory). W is forward-computable as in THM-E1.
- Claim: the per-node choice "subtree TD if τ̂²_u·W_sub > σ̂²_within·(W_full − W_sub)/n_u, else root LOO" keeps exact unbiasedness, because the choice is measurable in the other siblings only (cross-fit by halves).
- Claim: it reaches ≤ 0.85× LOO MSE on early-decided worlds and ≤ 1.00× on late-decided worlds.
- Test: exact enumeration on THM-E9's ablation worlds.
- Driving functional: Var(V(s_t)) = V0(1−V0) − E[V_t(1−V_t)].

**C-E11-2 (LOO pseudo-count shrinkage).**
- Replace RTMC's inclusive V̂′ = (nV̂ + 2V_prior)/(n + 2) by its leave-own-subtree version with pseudo-count κ_u = σ̂²_within/τ̂²_u (James–Stein / random-effects).
- Claim: unbiased.
- Claim: dominates both fixed n_prior = 2 and κ = 8 in gradient MSE whenever τ̂² is estimated from ≥ 3 sibling groups.
- Test: enumeration at G ∈ {4, 8}.

**C-E11-3 (prefix-only fork rule).**
- Claim: any fork rule measurable in the prefix, with tree-uniform (path-weighted) leaf weights and LOO siblings, is exactly unbiased.
- Claim: any rule that depends on a sibling's own continuation (BPO top-M over the backbone, TRACE eq 15) is biased.
- Test: as in `bpo_selection_bias.py`, extended to K = 4 and to TRACE's rule.

**C-E13-1 (score-energy priority gain).**
- Claim: on endogenous-length worlds, the IS-variance cut of q ∝ \|A\|sqrt(W) relative to the best q ∝ \|A\|^γ e^{−λk} equals (mean‖G‖)²[χ²(q*‖q_γ*) − χ²(q*‖q_W)].
- Claim: it is ≥ 20 % whenever Corr(log\|S\|, log\|A\|) ≤ 0.5 given the features.
- Test: closed form from the chi² identity plus enumeration.

**C-E13-2 (cross-fitted bias budget).**
- Rule: detach while (Σ_{t∈T}\|A_t\|\|s_t\|/N)² ≤ ρ²·max(0, ⟨ĝ^(1), ĝ^(2)⟩), where ĝ^(1), ĝ^(2) are LOO gradients of disjoint halves.
- Claim: for ρ < 1 this gives E⟨ĝ_gated, ∇J⟩ ≥ (1 − ρ − O(B^{−1/2}))‖∇J‖² (Ajalloeian–Stich Assumption 4 with m = ρ²).
- Claim: the stochastic-relative budget ρ‖ĝ_LOO‖ fails it on low-SNR batches. Expected counterexample: cx3's −17.32‖∇J‖² world with ρ = 0.5.

**C-H7-1 (error-feedback advantage accumulator).**
- Claim: carrying an EF residual (Fair Cast eq 6) in the (1,8,7) running sums of the LOO/EWS path bounds the accumulated absolute error by u·max\|R − c\| for all batch sizes.
- Consequence: after the shift, the relative L2 error is u + O(γ_2), independent of N.
- Test: N ∈ {1024 … 32768}, reward offsets 10⁰ … 10⁶.

**C-H7-2 (midpoint decisions with a filter).**
- Rule: for every hard decision with a binary32 pre-storage value x̂ and threshold τ placed at a (1,8,7) midpoint, decide on RN storage when \|x̂ − τ\| > e_32 (the binary32 forward-error bound), else recompute in binary64.
- Claim: the decision equals the exact-arithmetic decision for all inputs.
- Claim: the recompute rate is ≤ P(\|x − τ\| ≤ e_32).
- Under SR storage no τ is exact (checked).

---

## 7. Sources

### Opened this session (HTML text read; cache `scratch/coord-3/wave4/lit/dl/`)

| Ref | URL | Cache name |
|---|---|---|
| BPO, Branching Policy Optimization, 2607.14171 | https://arxiv.org/html/2607.14171 | bpo |
| TRACE, rollout budget allocation, 2606.11119 | https://arxiv.org/html/2606.11119 | trace |
| Luck Is Not Skill (paired rollouts), 2609.24144 | https://arxiv.org/html/2609.24144 | luck |
| RTMC, rollout-tree MC, 2604.11037 | https://arxiv.org/html/2604.11037 | rtmc |
| TriGRPO, Hindsight credit over trees, 2611.02706 | https://arxiv.org/html/2611.02706 | hcatree |
| TEMPO, 2509.18314v2 | https://arxiv.org/html/2509.18314v2 | tempo |
| SPO, 2505.23564v2 | https://arxiv.org/html/2505.23564v2 | spo |
| ARPO, 2507.19849v1 | https://arxiv.org/html/2507.19849v1 | arpo |
| AEPO, 2510.14545v1 (fetched; only skimmed) | https://arxiv.org/html/2510.14545v1 | aepo |
| TreeAdv, 2601.03703 | https://arxiv.org/html/2601.03703 | treeadv |
| RTPO, 2608.18682 | https://arxiv.org/html/2608.18682 | rtpo |
| GRPO-MA / Why tree-style branching matters, 2509.24494 | https://arxiv.org/html/2509.24494 | whytree |
| TreeRPO, 2506.05183 (fetched; not read in detail) | https://arxiv.org/html/2506.05183 | treerpo |
| Tree-aware posterior distillation, 2610.23181 (fetched; not read) | https://arxiv.org/html/2610.23181 | tapd |
| GiGPO, 2505.10978 | https://arxiv.org/html/2505.10978 | gigpo |
| VinePPO, 2410.01679 | https://arxiv.org/html/2410.01679 | vineppo |
| TreeGRPO (diffusion), 2512.08153 | https://arxiv.org/html/2512.08153 | treegrpodiff |
| Tree-OPO, 2509.09284 | https://arxiv.org/html/2509.09284 | treeopo |
| PER, Schaul et al., 1511.05952 | https://ar5iv.labs.arxiv.org/html/1511.05952 | per |
| Zhao & Zhang, 1401.2753 | https://ar5iv.labs.arxiv.org/html/1401.2753 | zhaozhang |
| Katharopoulos & Fleuret, 1803.00942 | https://ar5iv.labs.arxiv.org/html/1803.00942 | katharo |
| FreshPER, 2604.16918 | https://arxiv.org/html/2604.16918 | fresh |
| Video-FLAIR, 2608.26495 (App. J) | https://arxiv.org/html/2608.26495 | vflair |
| DAPO, 2503.14476 | https://arxiv.org/html/2503.14476 | dapo |
| Clip-Low/Clip-High, 2509.26114v1 | https://arxiv.org/html/2509.26114v1 | cliplow |
| CE-GPPO, 2509.20712v4 | https://arxiv.org/html/2509.20712v4 | cegppo |
| Flexible entropy control, 2602.09782v2 (fetched; no theorem found) | https://arxiv.org/html/2602.09782v2 | flexent |
| SCOPE-RL, 2510.08141 | https://arxiv.org/html/2510.08141 | scope |
| Entropy polarity, 2605.11775 | https://arxiv.org/html/2605.11775 | polarity |
| Asymmetric advantage modulation, 2604.04894 (fetched; Prop 1 seen) | https://arxiv.org/html/2604.04894 | bidir |
| On-policy entropy flow optimization, 2605.11491 (fetched; Thm 1 seen) | https://arxiv.org/html/2605.11491 | entsep |
| Token Hidden Reward, 2510.03669 (fetched; not read in detail) | https://arxiv.org/html/2510.03669 | thr |
| BAPO, 2510.18927 | https://arxiv.org/html/2510.18927 | bapo |
| Ajalloeian & Stich, biased SGD, 2008.00051 | https://ar5iv.labs.arxiv.org/html/2008.00051 | biasedsgd |
| Demidovich et al., zoo of biased SGD, 2305.16296 (fetched; not read) | https://arxiv.org/html/2305.16296 | zoo |
| McCandlish et al., large-batch training, 1812.06162 | https://ar5iv.labs.arxiv.org/html/1812.06162 | mccandlish |
| FP16 vs BF16, 2510.26788v1 | https://arxiv.org/html/2510.26788v1 | fp16 |
| TIM origin, 2610.40945 | https://arxiv.org/html/2610.40945 | tim_origin |
| CIS, 2609.32444 | https://arxiv.org/html/2609.32444 | cis |
| VeXact zero-mismatch reference, 2605.14220 (abstract part) | https://arxiv.org/html/2605.14220 | zeromis |
| AIS, 2605.13907v1 | https://arxiv.org/html/2605.13907v1 | ais |
| Dynamic vocabulary pruning, 2512.23087v1 | https://arxiv.org/html/2512.23087v1 | dvp |
| Jet-RL, 2601.14243 (abstract part) | https://arxiv.org/html/2601.14243 | jetrl |
| Fair Cast, 2610.41073 | https://arxiv.org/html/2610.41073 | bf16discard |
| NVIDIA SR for RLVR, 2611.13545 | https://arxiv.org/html/2611.13545 | srrl |
| Ozkara–Yu–Park SR, 2502.20566 (fetched; not read) | https://arxiv.org/html/2502.20566 | srllm |
| El Arar et al., SR variance bounds, 2304.05177 | https://arxiv.org/html/2304.05177 | srvar |
| Wikipedia, Algorithms for calculating variance (secondary) | https://en.wikipedia.org/wiki/Algorithms_for_calculating_variance | wikivar |

### Abstract page only

- Full-pipeline FP8 RL, arXiv 2609.22870 (abs page)
- Rounding-location alignment, arXiv 2610.32951 (abs page)
- NVIDIA FP8-RL rollout stack, arXiv 2601.18150 (abs page)

### Snippet-only / unverified (not opened)

- Muller, midpoints paper (ens-lyon PDF): definition of midpoints and the discontinuity of RN.
- Kahn & Marshall 1953; Owen, *Monte Carlo theory, methods and examples*, ch. 9 (q* ∝ \|f\|p).
- Needell, Srebro & Ward 2014; Alain et al. 2015 (cited inside Zhao–Zhang and Katharopoulos).
- Chan, Golub & LeVeque 1983 (cited inside El Arar et al. and Wikipedia).
- Shewchuk 1997, adaptive-precision predicates (from memory).
- Yao et al. TIS blog; Liu et al. "When speed kills stability" MIS blog; "On the Rollout-Training Mismatch in Modern RL Systems" (NeurIPS 2025 listing).
- Croci et al. 2022, *Stochastic rounding: implementation, error analysis and applications* (publisher page blocked automated fetch).
- From search summaries: Hu et al. 2020a (biased SGD relative to the stochastic gradient, cited in Ajalloeian–Stich); NVIDIA end-to-end FP8 blog; SCOPE (ACL Findings 2026 selective KL); 2605.22620 (top-k covariance KL); HEAL 2604.17928; "What broke & why" 2611.10844; prompt-level prioritized sampling (AAAI); AEPO over-branching claims; CARL 2512.04949.
