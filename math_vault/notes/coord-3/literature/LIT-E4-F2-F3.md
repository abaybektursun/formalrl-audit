# LIT-E4-F2-F3 — prior art, novelty risk and follow-up conjectures for E4, F2, F3

Scout `lit2` for coordinator `math-swarm-3-stochastic-dynamical`. Session date 2026-12-03.
Effort: 27 web searches and about 45 page fetches (curl + text extraction; arXiv HTML where available, PDFs through pypdf).

## 0. How to read the source tags

- **[OPENED]**: I fetched the page this session, and the quote or equation comes from its text. "abs only" means I read only the arXiv abstract page.
- **[SNIPPET]**: the source appeared in a search-result summary this session, but I did NOT open the paper. Treat the attribution as probable, not checked.
- **[UNVERIFIED]**: recalled from memory; no source opened.
- **[SCOUT]**: my own derivation or toy computation, not from any paper. The script is `/workspace/claude-work/scratch/coord-3/wave2/lit/checks/lit_scout_checks.py` (runs in about 1 minute; output is quoted in §3). These are sanity checks on toy instances, not proofs.

Caveat: I never received the lead's exact formulas. I worked from the one-line claim names in the brief. In particular I do not know the precise "Gamma-ratio compounding" law (F2), or what `s_l` denotes in "eta_l proportional to 1/s_l^2". I asked `f2-drift` and had no reply when I wrote this.

### Bottom line

| Risk | Claims |
|---|---|
| Pre-empted in essentials | E4(d) myopic greedy optimal in the concave case, and its failure otherwise (Heidari et al. 2016); F2(a) exact angle formula for one scale-invariant vector (Wan et al., Kosson et al.); F3(b) chi^2 ≈ c^2 v^T F v as a second-order statement (Metelli et al. POIS Thm 4.2); F3 exact bias identity (Li et al. DVP Thm 4.1) |
| Classical or folklore, new only in packaging | E4(a) path independence and static reduction (Heidari 2016; Lindner 2021); E4(b) KKT equalisation; E4(c) at most one funded context on the convex side (S-curve knapsack literature); F3(a) O(c) / O(c^2) bias orders (smoothing argument); F3(d) difference of means (Im & Li Thm 3.1) |
| Partially known; closest work is an inequality, not an exact law | F2(b) compounding across L normalised stages (Bernstein et al. 2020 Thm 1; Curse of Depth Thm 3.3); F2(c) stage-wise step sizes (effective LR eta/‖w‖^2; Depth-µP; CompleteP; modular norm) |
| Not found in anything opened (candidate novelty) | E4: incomplete-Beta closed form for G_q and its tie to Davis–Recht transforms; O(log Q) index with a certified gap; policy regret for log-concave (not concave) rising-then-falling arms. F2: an exact second-order (not upper-bound) depth law at L = 48. F3: O(c)/O(c^2) bias bounds for success-filtered perturbed rollouts; Fisher-constrained optimal perturbation subspace; any interior hidden-state (layer l*) perturbation method for RLVR exploration |

---

## 1. Per-claim novelty table

### E4: Pontryagin-optimal sampling with signal I(p) = p^α(1−p)^β and logistic drift dp/dt = η n p(1−p)

**(a) Reduction to a static allocation via path independence: KNOWN structure. The closed form is APPARENTLY NEW.**

- Heidari, Kearns, Roth, "Tight Policy Regret Bounds for Improving and Decaying Bandits", IJCAI 2016 [OPENED] https://cis.upenn.edu/~aaroth/Papers/decayingbandits.pdf. §2: "Note that the total reward of a policy only depends on the number of times each arm is pulled and not the order."
- Lindner, Heidari, Krause, "Addressing the Long-term Impact of ML Decisions via Policy Regret", IJCAI 2021, arXiv 2106.01325 [OPENED]. §2: "The cumulative reward of a policy only depends on how often it pulls each arm … r_T(π) = Σ_i F_i(n_i^T(π))."
- How ours differs [SCOUT]: with z = logit p we have dz = η n dt, so n·I(p) dt = p^{α−1}(1−p)^{β−1} dp / η. The accumulated signal is therefore
  G_q(N) = [B(p_q(N); α, β) − B(p_q(0); α, β)] / η_q, where p_q(N) = σ(logit p_q(0) + η_q N) and B(x; a, b) = ∫_0^x t^{a−1}(1−t)^{b−1} dt,
  with G_q'(N) = I(p_q(N)). For α = β = 1 this is G_q = (p_q(T) − p_q(0))/η_q. Checked against quadrature to about 1e-16 (§3, check 1).
- Cross-link worth stating: this G is a monotone transform h(p) in the sense of Davis & Recht, "What is the objective of reasoning with RL?", arXiv 2510.13651v1 [OPENED]. They show "the transformation associated with rejection sampling … is the logarithm and that associated with the GRPO algorithm is the arcsine of the square root". They also note that "replacing the standard deviation by the variance in GRPO yields a function close to the log odds", and that Beta-pdf normalisations (BNPO) give Beta-cdf objectives. So "maximise total signal" is "maximise Σ_q h_{α,β}(p_q(T))/η_q" with h the incomplete Beta function.
- Generalisation [SCOUT]: for any autonomous one-dimensional drift dp/dN = g(p) > 0 (for example Mroueh's std-normalised recursion below), G_q'(N) = I(p_q(N)) still holds. So the static reduction and the rule "convex side ⇔ p < p* = α/(α+β)" do not depend on the drift model.

**(b) KKT equalisation of the terminal signal I(p_q(T)) = λ: CLASSICAL.**

- This is just G_q'(N_q) = λ for interior N_q. It is the same as condition (2a) in Lemma 1 of "Continuous equality knapsack with probit-style objectives", arXiv 2211.02237 (JOTA 2024) [OPENED]: "f′(x*_i) = λ, ∀ i ∈ I^y_{x*}".
- New only in the observation that the multiplier is the common terminal signal level. Because I is unimodal, each λ has two roots p_−(λ) < p* < p_+(λ).

**(c) At most one funded context on the convex side: CLASSICAL.**

- Freeland & Weinberg, "S-shaped response functions: implications for decision models", J. Oper. Res. Soc. 1980 [SNIPPET]: "the optimal solution has at most one variable with a positive value below the inflection point, even when X_i is restricted to be an integer."
- Ağralı & Geunes, "Solving knapsack problems with S-curve return functions", EJOR 193(2):605–615, 2009 [OPENED, abstract on RePEc only]: NP-hard; pseudo-polynomial algorithm for the integer version; FPTAS. The "at most one instrument in the convex portion" theorem is attributed to them in a search snippet [SNIPPET]; I did not see it.
- Proof [SCOUT]: if two interior funded indices i, j both had G'' > 0, then the feasible direction d = e_i − e_j gives d^T ∇²L d = G_i'' + G_j'' > 0. That violates the second-order necessary condition.
- Sharper tool: Udell & Boyd, "Bounding duality gap for separable problems with linear constraints", arXiv 1410.4158 [OPENED, abs only]. Replace each G_q by its concave envelope. The ε-suboptimality is "bounded by a term proportional to the maximal number of active constraints … does not depend on the number of variables". Udell & Boyd, "Maximizing a sum of sigmoids" [OPENED] https://www-leland.stanford.edu/~boyd/papers/pdf/max_sum_sigmoids.pdf, §3: "The approximation error … is bounded by Σ_{i=1}^{min(m,n)} ρ[i]", where ρ(f) = sup(f̂ − f). With one budget constraint the gap is ≤ max_q ρ(G_q).
- [SCOUT] Brute force over 300 random 3-context integer instances: the number of funded contexts ending below p* was never more than 1.

**(d) Myopic argmax-I greedy is optimal only in the concave case: PRE-EMPTED (both directions, qualitatively).**

- Heidari et al. 2016 [OPENED], Prop. 2: "Suppose for all 1 ≤ k ≤ n, f_k(.) is decreasing. Then r(A0) = r(OPT)". Here A0 pulls an arm in "arg max_i f_i(t_i + 1)". Decreasing marginal reward is exactly concave G. Thm 3 (online): r(OPT) − r(A2) ≤ n, and this is tight.
- The failure direction, same paper §4.2: "the greedy approach presented here fails to perform well in the increasing setting, since there the optimal arm can have the lowest payoff at time 1, and therefore never gets pulled by the greedy algorithm." Prop. 1: if all f_k are increasing, a single arm is optimal.
- [SCOUT] On random S-shaped instances, myopic greedy was strictly suboptimal in 32% of trials, with a maximum gap of 1.48 signal units.

**(e) O(log Q) index policy with sublinear regret: OPEN in the form needed.**

- Heidari et al. §5 list exactly this as an open question: "Bandits that improve initially, then decay … whether it is possible to guarantee no policy regret in the case where the learning curves are concave and increasing at first, but then start decaying".
- Lindner et al. 2021 [OPENED] answer it for single-peaked bandits. Their algorithm SPO (optimistic linear extrapolation) has sublinear policy regret, with no rate and noise-free only. But their Def. 1 requires the arm's reward to increase "monotonically in m and [be] concave up to m ≤ m̄_i".
- **E4 violates that assumption.** f_q(N) = I(σ(z_0 + η N)) ≈ e^{α(z_0 + ηN)} for small p, so it is CONVEX while it rises. It is log-concave, though: d²/dz² log I(σ(z)) = −(α+β) σ(1−σ) < 0. SPO's linear optimism is therefore not valid for E4. Log-linear (exponential) optimistic extrapolation is the natural fix, and I found no one claiming it.
- Rising rested bandits with concave increasing means: Metelli et al., ICML 2022 [SNIPPET]; Fiandri, Metelli, Trovò, arXiv 2411.14446 [OPENED, abs only]: "R-ed-UCB … regret bound depending on the properties of the instance and, under certain circumstances, of Õ(T^{2/3})", plus lower bounds.
- Improving bandits: Θ(k) deterministic and Ω(√k) randomised competitive ratios (Patil et al. 2023; Blum & Ravichandran 2024), as cited in arXiv 2511.10619 [OPENED]. That paper gets O(k^{α/(α+1)}) under a stronger-concavity exponent.
- LLM curricula with regret claims: Actor-Curator, arXiv 2602.20532 (ICLR 2026) [OPENED], Thm 2: Reg_T ≤ O(T^{2/3} V_T^{1/3}). This is **dynamic external regret** against an oblivious utility sequence. It ignores that the selection itself drives the utilities (rested dynamics), so it is not policy regret. E4 should use policy regret.
- No paper found that applies Pontryagin to the logistic allocation. The optimal-control hits (machine teaching, arXiv 1810.06175; statistical-physics schedules, arXiv 2507.07907) [SNIPPET] are about other dynamics.

**E4 model-justification sources (support the model; no conflict).**

- Signal p(1−p):
  - LILO (Foster et al., arXiv 2502.12272, NeurIPS 2025) [OPENED]. Eq. (1): "J(θ_{k+1}) − J(θ_k) ≈ β‖∇J(θ_k)‖²". Thm 3.1, RLOO case: ‖∇J‖² ≤ E‖Σ_t ∇log π‖² · Var[r]. Algorithm: "learnability per question = p̂(1 − p̂)".
  - PCL (Gao et al., arXiv 2510.01135, ICLR 2026) [OPENED], App. D eqs. (14)–(17): ‖∇J_x‖ ≤ √(E A²) √(E‖∇log π‖²), with E A² = p(1−p).
  - Bae et al., arXiv 2504.03380v2 (EACL 2026) [OPENED], Prop. 3.1: D_KL(π_init ‖ π*) ≥ p(1−p)/(2β²).
  - Razin et al., "Vanishing gradients in reinforcement finetuning", ICLR 2024 [SNIPPET].
- Self-consistency [SCOUT]: with α = β = 1, LILO's "improvement ∝ squared gradient ∝ p(1−p)" *is* the logistic ODE dp/dt = η n I(p). The accumulated signal then equals the total accuracy gain divided by η.
- Logistic drift as an exact optimiser recursion: Mroueh, arXiv 2503.06639v4 [OPENED], §5 (mean-only / Dr. GRPO, mirror KL): "logit(p_n(q)) = logit(p_{n−1}(q)) + 1/β". **Contrast**, Thm 4 (mean + std normalisation, mirror): logit(p_n) = logit(p_{n−1}) + Ω_ε(p_{n−1})/β with Ω_ε(p) = 1/√(p(1−p)+ε). That is NOT logistic. So E4's drift model matches Dr.GRPO-style updates, not standard GRPO.
- Exponents [SCOUT]: in a one-logit model with advantage (R − p)/f_N(p) and f_N = Beta(a_N, a_N) pdf (BNPO, arXiv 2506.02864v1 [OPENED]: "BNPO reduces to GRPO if f_N(p;α,β) = f_N(p; 3/2, 3/2)" and to REINFORCE at (1,1)), the squared expected gradient is [p(1−p)]^{4 − 2a_N}. That gives exponent 2 for REINFORCE/RLOO, 1 for GRPO, and 0 for variance normalisation.
- Practice: MoPPS (arXiv 2507.04632) [SNIPPET] uses Beta-posterior Thompson sampling toward p ≈ 0.5, with no regret theory. Self-Evolving Curriculum (arXiv 2505.14970) [SNIPPET] is a non-stationary bandit on |advantage| with TD(0).

### F2: angular drift across L = 48 RMS-normalised stages

**(a) Exact atan2 angle formula: PRE-EMPTED for a single scale-invariant vector; elementary for activations.**

- Wan, Zhu, Zhang, Sun, "Spherical Motion Dynamics", arXiv 2006.08419v4 (NeurIPS 2021) [OPENED].
  - Def. 2: Δ_t = ∡(w_t, w_{t+1}) = arccos(⟨w_t, w_{t+1}⟩ / (‖w_t‖‖w_{t+1}‖)).
  - Eq. (12): "Δ_t ≈ tan(Δ_t) = η ‖∂L/∂w‖ / ‖w_t‖". Because the gradient is ⊥ w, tan Δ_t is exact without weight decay; with weight decay the exact form is atan2(η‖g‖, (1 − ηλ)‖w‖).
  - Eq. (13): ‖w_{t+1}‖² = ‖w_t‖² + (η‖g‖)².
- Kosson, Messmer, Jaggi, "Rotational Equilibrium", ICML 2024, arXiv 2305.17212 [OPENED]. Table 1: expected rotation √(2ηλ/(1+α)) for SGDM. App. eq. (49) uses the same Pythagorean decomposition.
- For activations: x ↦ x + δ gives θ = atan2(‖P_⊥δ‖, ‖x‖ + ⟨x̂, δ⟩). This is elementary geometry; claim novelty only for the depth-composed law.

**(b) Gamma-ratio compounding: could not assess precisely (formula not received). Closest results:**

- Bernstein, Vahdat, Yue, Liu, NeurIPS 2020, arXiv 2002.03432v3 [OPENED], Thm 1: ‖f̃(x) − f(x)‖/‖f(x)‖ ≤ (β/(ακ²))^L [∏_k (1 + ‖ΔW_k‖_F/‖W_k‖_F) − 1]. They add: "The trust region is not quadratic, but rather quasi-exponential at large depth L."
- Sun et al., "The Curse of Depth in LLMs", NeurIPS 2025, arXiv 2502.05795v4 [OPENED].
  - Lemma 3.2: σ²_{x_ℓ} = σ²_{x_1} Θ(∏_{k<ℓ} (1 + 1/σ_{x_k})), with growth between Θ(L) and Θ(exp L).
  - **Thm 3.3**: ‖∂y_L/∂x_1‖_2 ≤ ∏_{ℓ=1}^{L−1} (1 + A/σ_{x_ℓ} + B/σ²_{x_ℓ}).
  - With LayerNorm Scaling (LN output × 1/√ℓ), Thm 4.2 gives the same product with 1/(ℓσ) and 1/(ℓ²σ²) terms.
  - **This is the closest pre-emption of a stage-wise compounding law in 1/s_l and 1/s_l².** It is only an upper bound with unspecified A and B, so an exact second-order law is still new.
- Isotropic case [SNIPPET + SCOUT]: for rotation-invariant kicks, E⟨x̂_n, x̂_0⟩ = (E cos θ_1)^n. Legendre coefficients multiply: c_ℓ^{(n)} = c_ℓ^{(0)} P_ℓ(cos a)^n (quant-ph/0607107; hypersphere walks, arXiv 1408.2887). If the Gamma ratio is a chi-distribution moment per stage, the product form is this classical fact. Anisotropic Jacobian-amplified kicks break it.

**(c) η_l ∝ 1/s_l²: the single-layer analogue is CLASSICAL. CHECK THE SIGN OF THE EXPONENT.**

- van Laarhoven, arXiv 1706.05350 [OPENED], §3.1: "The effective learning rate in terms of the normalized w′ is then η_eff = η/‖w‖₂²." Wan et al. eq. (3) credit this to van Laarhoven, Hoffer et al. 2018 and Zhang et al. 2019.
- **Caution.** The angular step is ∝ η/‖w‖², so *equalising* angular steps needs η ∝ ‖w‖², not 1/‖w‖². If s_l is a residual-stream RMS, the same logic gives angular change at stage l ∝ η_l/s_l², so equalisation needs η_l ∝ s_l². Make sure the stated direction matches the definition of s_l.
- Depth-wise prescriptions to compare against:
  - Depth-µP (Yang, Yu, Zhu, Hayou, arXiv 2310.02244v4) [OPENED], Table 1: branch multiplier a/√depth; learning rate η (SGD), η/√depth (Adam).
  - CompleteP (Dey et al., arXiv 2505.01618v4, NeurIPS 2025) [OPENED], Table 1: residual multiplier m_L^{−α}; hidden AdamW LR η_base·m_N^{−1}·m_L^{α−1} (no depth factor at α = 1); plus LN-LR and weight-decay rescalings.
  - Modular norm (Large et al., arXiv 2405.14813, NeurIPS 2024) [OPENED], Def. 3: the composite norm is max(sens₂·(mass/mass₁)·‖w₁‖₁, (mass/mass₂)·‖w₂‖₂), which implies per-module step ∝ mass share / downstream sensitivity. This is a non-asymptotic stage-wise rule.
- Related:
  - nGPT (Loshchilov et al., arXiv 2410.01131v2, ICLR 2025) [OPENED]: hidden states on the sphere; "hidden state updates are controlled by learnable vectors of eigen learning rates"; normalisation "can be interpreted as a retraction".
  - AngularMuown (Hübler et al., arXiv 2606.23637, June 2026) [OPENED, abs only]: "directional update … equivalent to a Riemannian step on the normalized directions"; explicit schedulable angular step size.

### F3: state perturbations x ← x + c v, gradients evaluated at c = 0

**(a) Bias is O(c) for a fixed direction and O(c²) for isotropic or symmetric directions: FOLKLORE, new only in packaging.**

- Exact bias identity: Li et al., "Dynamic Vocabulary Pruning", arXiv 2512.23087 [OPENED], **Thm 4.1**: with g′ = E_{y∼π_infer}[∇log π_train R], "b = E_{y∼π_train}[(e^{−Δ_y} − 1)·∇_θ log π_train(y|x)·R(x,y)]" where Δ_y = log π_train − log π_infer. Setting π_infer = π_c gives F3's omitted term (w_c − 1). Their Prop. 5.5 uses |E_P f − E_Q f| ≤ ‖f‖_∞ TV and TV(traj) ≤ Σ_t E TV(step). There is no expansion in c.
- O(c²) under symmetric noise is the Gaussian-smoothing argument: Nesterov–Spokoiny 2017 [SNIPPET], f_γ − f ≤ γ² L₁ d/2, with the first-order term cancelling by symmetry.
- Plappert et al., ICLR 2018, arXiv 1706.01905 [OPENED], eq. (2): they differentiate log π(a_t | s_t; φ + ε_i Σ^{1/2}) *at the perturbed parameters*, which is unbiased for the smoothed objective. They also use "layer normalization … between perturbed layers". F3 evaluates at c = 0 instead, and that is the distinguishing angle.
- [SCOUT] On a one-step softmax with state perturbation, ‖bias‖/c → 0.034 for fixed v, and ‖½(bias(c) + bias(−c))‖/c² → 0.042. Antithetic ±v pairs remove the O(c) term exactly.

**(b) χ² = c² vᵀ F_x v: PRE-EMPTED as a second-order statement; FALSE as an exact identity.**

- Metelli et al., POIS, NeurIPS 2018, arXiv 1809.06098v2 [OPENED], **Thm 4.2**: "D_α(p_ω′‖p_ω) = (α/2)(ω′−ω)ᵀF(ω)(ω′−ω) + o(‖ω′−ω‖²) … d_α(p_ω′‖p_ω) = 1 + (α/2)(ω′−ω)ᵀF(ω)(ω′−ω) + o(…)". Then: "Var_{x∼p_ω}[w_{ω′/ω}(x)] = d₂(p_ω′‖p_ω) − 1 ≃ … It also justifies the use of natural gradients in off-distribution optimization". With α = 2, d₂ − 1 = χ².
- Sason, arXiv 1804.06334 [OPENED], Lemma 4, eq. (181): |D_f − ½ f″(1) χ²| ≤ ½ sup_{|y−1|≤ε} |f″(y) − f″(1)| χ².
- Not exact: for a Gaussian location model χ² = exp(c² vᵀΣ⁻¹v) − 1 > c² vᵀFv. [SCOUT] On the toy policy, χ²/(c² vᵀF_x v) = 0.766, 0.922, 0.973, 0.992 at c = 0.1, 0.03, 0.01, 0.003. State it as "χ² = c² vᵀF_x v + O(c³)", with F_x the state Fisher E[∇_x log π ∇_x log πᵀ] summed along the trajectory.

**(c) Importance-weight correction formulas: STANDARD; the LLM practice is empirical only.**

- PSN-RLVR, arXiv 2602.02555v2 (ICML/NeurIPS 2026) [OPENED].
  - §3.4: "Ignoring this discrepancy yields biased gradient estimates. We correct this via Truncated Importance Sampling … w_t := min(π_θ(a_t)/π_θ̃(a_t), C)".
  - Table 2: TIS raises PSN-GRPO pass@256 from 74.33% to 76.94%.
  - Noise works best in MLP blocks; σ is adapted to a KL target, following Plappert.
- EDEN, arXiv 2610.16105v1 (12 Oct 2026) [OPENED].
  - Perturbs an appended input embedding: ẽ_b = e_b + ρ‖e_b‖₂ ε/√d, so "the perturbed embedding forms an angle of approximately arctan ρ".
  - Log-probs are evaluated at the clean embedding (F3's c = 0). Quote: "EDEN does not introduce an importance-sampling correction for this generation-update mismatch."
  - Instead it keeps the top-p fraction of noisy rollouts by |A| and scales their advantage by γ ∈ (0,1].
  - **This is the closest practice to F3, and it has no bias bound.**
- 3PO / C3PO, arXiv 2608.09805 (NeurIPS 2026) [OPENED, abs only]: parameter perturbations sampled from a learned posterior.
- I found **no** RLVR paper that perturbs interior hidden states (layer l*); searched twice.

**(d) Optimal perturbation subspaces from success/failure difference vectors: PARTLY KNOWN.**

- Im & Li, arXiv 2502.02716v2 [OPENED], Thm 3.1: argmin_v E‖h₊ − h₋ − v‖² = E[h₊ − h₋], i.e. the mean of differences. PCA of differences (RepE) "may struggle when the positive and negative embeddings vary along a direction nearly orthogonal to the steering direction". They also cite Singh et al. (affine steering, minimum-change objective) and Belrose ("diff-in-means … is worst-case optimal") [UNVERIFIED].
- Candidate novelty [SCOUT]: under a χ² budget c² vᵀF_x v ≤ δ, the first-order payoff-optimal direction is v ∝ F_x⁻¹ g (natural-gradient / Fisher-LDA form). The rank-m version is the top-m generalised eigenvectors of (E[Δx Δxᵀ], F_x). I did not find this for steering or exploration.
- Spherical clustering of Δx is spherical k-means (Dhillon & Modha 2001) [UNVERIFIED].

---

## 2. Statements that pre-empt or contradict a conjecture (verbatim)

1. **E4(d), pre-empted.** Heidari et al. 2016, Prop. 2: "Suppose for all 1 ≤ k ≤ n, f_k(.) is decreasing. Then r(A0) = r(OPT)." §4.2: "the greedy approach presented here fails to perform well in the increasing setting".
2. **E4(a), pre-empted (structure).** Heidari et al. §2: "the total reward of a policy only depends on the number of times each arm is pulled and not the order."
3. **E4(e), tension.** Lindner et al. Def. 1 requires concave growth, but E4's growth phase is convex. Heidari §5 states the single-peaked case as an open question.
4. **E4 drift model, tension.** Mroueh Thm 4: standard GRPO gives logit(p_n) = logit(p_{n−1}) + Ω_ε(p_{n−1})/β, which is not logistic. Only mean-only normalisation (§5) gives the constant logit increment 1/β.
5. **F2(a), pre-empted.** Wan et al. eq. (12): "Δ_t ≈ tan(Δ_t) = η‖∂L/∂w|_{w=w_t}‖₂ / ‖w_t‖".
6. **F2(b), partially pre-empted.** Curse of Depth Thm 3.3: ‖∂y_L/∂x_1‖₂ ≤ ∏_{ℓ}(1 + A/σ_{x_ℓ} + B/σ²_{x_ℓ}).
7. **F2(c), possible sign issue.** van Laarhoven: η_eff = η/‖w‖₂². Equalising angular steps needs η ∝ ‖w‖².
8. **F3(b), pre-empted to second order; exact form is false.** POIS Thm 4.2 (quoted above).
9. **F3 bias identity, pre-empted.** DVP Thm 4.1 (quoted above).
10. **F3 practice.** EDEN: "EDEN does not introduce an importance-sampling correction for this generation-update mismatch."

## 3. Scout check output (`lit_scout_checks.py`)

```
(1) a=1 b=1: quad=2.003774268731 closed=2.003774268731 diff=0.0e+00
(1) a=2 b=2: quad=0.407033762703 closed=0.407033762703 diff=1.1e-16
(1) a=1 b=3: quad=0.854209609212 closed=0.854209609212 diff=0.0e+00
(1) a=0.5 b=1.5: quad=3.023175383930 closed=3.023175383930 diff=8.9e-16
(2) max # funded contexts ending below p* (integer grid, 300 trials): 1
(2) myopic-greedy gap: max=1.4810, fraction of trials with gap>1e-9: 0.32
(3) c=1e-01: |bias fixed v|/c=0.0304  |bias +-v avg|/c^2=0.0426  chi2/(c^2 vFv)=0.76587
(3) c=3e-02: |bias fixed v|/c=0.0331  |bias +-v avg|/c^2=0.0424  chi2/(c^2 vFv)=0.92166
(3) c=1e-02: |bias fixed v|/c=0.0339  |bias +-v avg|/c^2=0.0424  chi2/(c^2 vFv)=0.97303
(3) c=3e-03: |bias fixed v|/c=0.0342  |bias +-v avg|/c^2=0.0424  chi2/(c^2 vFv)=0.99181
```

## 4. Follow-up conjectures (exact, testable)

- **E4-L1 (log-concave optimism).** Suppose single-peaked arms have log-concave marginal reward f_q(N), and SPO's linear extrapolation is replaced by the log-linear bound log f(N+s) ≤ log f(N) + s·Δlog f(N) during the rise. Conjecture: noise-free policy regret is sublinear, and it is O(Q log T) for the two-parameter logistic family. Test: simulate against the brute-force offline optimum G_q from §1(a).
- **E4-L2 (envelope index with certified gap).** The index ι_q(N) = max_{N′>N} [G_q(N′) − G_q(N)]/(N′ − N) (best-chord slope, a deterministic Gittins-type index), maintained in a heap, costs O(log Q) per step. Conjecture: total signal ≥ OPT − max_q ρ(G_q), where ρ is the gap to the concave envelope (from Udell–Boyd with one constraint). Test: compare with the brute force from check (2).
- **E4-L3 (drift-independence).** For any drift dp/dN = g(p) > 0, G_q′(N) = I(p_q(N)). So "convex side ⇔ p < α/(α+β)" and the at-most-one rule hold for Mroueh's std-normalised drift too, and only the time map N ↦ p changes. Test: rerun check (2) with logit increments Ω_ε(p)/β.
- **F2-L1 (exact constants for Curse-of-Depth Thm 3.3).** For pre-RMSNorm blocks x_{l+1} = x_l + F_l(Π(x_l)) with block Jacobian J_l, the first-order map on directions is dx̂_{l+1} = (‖x_l‖/‖x_{l+1}‖) P_⊥(x_{l+1}) (I + (√d/‖x_l‖) J_l P_⊥(x_l)) dx̂_l, restricted to the tangent space at x̂_l. Conjecture: this exact product reproduces Thm 3.3 with A = √d‖J_l‖ up to the norm ratio. The 1/s² term comes only from the normalisation curvature. [SCOUT] I checked by hand: N(x+δ) = x̂ + P_⊥δ/r − (1/r²)[(x̂ᵀδ)P_⊥δ + ½‖P_⊥δ‖² x̂] + O(δ³), with r = ‖x‖ and Π = √d·N. Test: finite differences at L = 48, d = 256.
- **F2-L2 (modular-norm equivalence).** On an RMS-normalised residual stack, conjecture: modular-norm-normalised updates with equal masses equal a stage-wise rule η_l ∝ (∏_{k>l} sensitivity_k)⁻¹. Compare against η_l ∝ s_l^{±2}.
- **F3-L1 (selection-filtered bias bound).** For EDEN-style selection, keeping a fraction κ by |A|, conjecture: ‖bias‖ ≤ |c|·√(vᵀF_x v)·√(E[A²‖s‖²]/κ) + O(c²). The O(c) term vanishes for antithetic ±v pairs.
- **F3-L2 (Fisher-whitened difference of means).** v* ∝ F_x⁻¹(μ₊ − μ₋) maximises first-order success-probability gain per unit χ². Suppose the raw difference of means points along g. At equal χ² budget, the gain ratio of v* over it is √((gᵀF⁻¹g)(gᵀFg))/(gᵀg). By Cauchy–Schwarz this is ≥ 1, with equality iff g is an eigenvector of F. By Kantorovich it is ≤ (√κ + 1/√κ)/2, with κ = cond(F). Conjecture: the empirical gain from whitening tracks this ratio. Test: a toy softmax policy with an anisotropic F_x.

## 5. Source list

### Opened (read the relevant part this session)

- Heidari, Kearns, Roth, IJCAI 2016: https://cis.upenn.edu/~aaroth/Papers/decayingbandits.pdf
- Lindner, Heidari, Krause, IJCAI 2021: https://arxiv.org/pdf/2106.01325
- Improving bandits, data-driven algorithm design: https://arxiv.org/html/2511.10619v1
- Fiandri, Metelli, Trovò (abs only): https://arxiv.org/abs/2411.14446v2
- Continuous equality knapsack, probit-style: https://arxiv.org/pdf/2211.02237
- Udell & Boyd, Maximizing a sum of sigmoids: https://www-leland.stanford.edu/~boyd/papers/pdf/max_sum_sigmoids.pdf
- Udell & Boyd, Bounding duality gap (abs only): https://arxiv.org/abs/1410.4158
- Ağralı & Geunes, RePEc abstract: https://ideas.repec.org/a/eee/ejores/v193y2009i2p605-615.html
- Srivastava & Bullo, CDC-ECC 2011 conference version (no "at most one" statement found): https://skoge.folk.ntnu.no/prost/proceedings/cdc-ecc-2011/data/papers/0859.pdf
- Davis & Recht: https://arxiv.org/html/2510.13651v1
- Bae et al., online difficulty filtering: https://arxiv.org/html/2504.03380v2
- LILO: https://arxiv.org/pdf/2502.12272
- PCL: https://arxiv.org/html/2510.01135v1
- Mroueh, GRPO dynamics: https://arxiv.org/html/2503.06639v4
- BNPO: https://arxiv.org/html/2506.02864v1
- Actor-Curator: https://arxiv.org/html/2602.20532v1
- Spherical Motion Dynamics: https://arxiv.org/pdf/2006.08419v4
- Rotational Equilibrium: https://arxiv.org/pdf/2305.17212
- van Laarhoven: https://arxiv.org/pdf/1706.05350
- Deep relative trust: https://arxiv.org/pdf/2002.03432v3
- Tensor Programs VI: https://arxiv.org/pdf/2310.02244v4
- CompleteP: https://arxiv.org/html/2505.01618v4
- Modular norm: https://arxiv.org/html/2405.14813v1
- nGPT: https://arxiv.org/html/2410.01131v2
- Curse of Depth: https://arxiv.org/html/2502.05795v4
- AngularMuown (abs only): https://arxiv.org/abs/2606.23637
- ReLU + RMSNorm ternary geometry (abs only; transverse-projection Fréchet derivative): https://arxiv.org/abs/2605.18933
- PSN-RLVR: https://arxiv.org/html/2602.02555v2
- EDEN: https://arxiv.org/pdf/2610.16105
- 3PO (abs only): https://arxiv.org/abs/2608.09805
- Im & Li, steering: https://arxiv.org/html/2502.02716v2
- Dynamic Vocabulary Pruning: https://arxiv.org/pdf/2512.23087
- POIS: https://arxiv.org/pdf/1809.06098v2
- Sason, f-divergences: https://arxiv.org/pdf/1804.06334
- Plappert et al., parameter-space noise: https://arxiv.org/pdf/1706.01905

### Snippet-only or unverified

- [SNIPPET] Freeland & Weinberg 1980 (at most one variable below the inflection point); Ağralı & Geunes 2009 theorem content; Srivastava & Bullo, EJOR 236 (2014).
- [SNIPPET] Metelli et al., Stochastic Rising Bandits, ICML 2022 (arXiv 2212.03798); Patil et al. 2023; Blum & Ravichandran 2024 (via 2511.10619).
- [SNIPPET] MoPPS (arXiv 2507.04632); Self-Evolving Curriculum (arXiv 2505.14970); Razin et al. (arXiv 2310.20703); Contextual Rollout Bandits (arXiv 2602.08499).
- [SNIPPET] Lessard, Zhang, Zhu, machine teaching via PMP (arXiv 1810.06175); optimal-control training schedules (arXiv 2507.07907).
- [SNIPPET] Cowsik et al., geometric signal propagation (arXiv 2403.02579); "Closing the curvature gap" LayerNorm Hessian (arXiv 2510.16927).
- [SNIPPET] Random walks on hyperspheres (arXiv 1408.2887, cond-mat/0401209, quant-ph/0607107).
- [SNIPPET] Nesterov & Spokoiny 2017, smoothing bias.
- [SNIPPET] Trust Region Masking (arXiv 2512.23075); calibrated IS (arXiv 2609.32444).
- [UNVERIFIED] Hoffer et al. 2018 "Norm matters"; Fortunato et al. NoisyNets; Singh et al. affine steering; Belrose diff-in-means; Dhillon & Modha spherical k-means; DAPO dynamic sampling.
