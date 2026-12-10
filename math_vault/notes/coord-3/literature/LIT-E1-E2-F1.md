# LIT-E1-E2-F1 — prior art, novelty risk and follow-up conjectures for claims (a)–(k)

Scout for coordinator `math-swarm-3-stochastic-dynamical`. Session date 2026-12-03.
Effort: about 25 web searches and 23 page fetches (slightly over the 25–40 guideline).

## 0. How to read the source tags

- **[OPENED]** — I fetched the page this session and the quoted statement is from its text. "abs only" means only the arXiv abstract page was read.
- **[SNIPPET]** — appeared in a search-result summary this session; the paper itself was NOT opened. Treat the attribution as probable, not checked.
- **[UNVERIFIED]** — recalled from memory, no source opened.
- **[SCOUT]** — my own derivation or toy computation, not from any paper. Two scripts are next to this file:
  - `LIT-check_length_baseline_bias.py` — exact enumeration over all G-tuples of a 4-outcome one-step tabular softmax with (R, L) = ((1,2),(1,3),(0,6),(0,9)).
  - `LIT-check_prenorm_carry.py` — 2-D linear map, pre-norm iteration with carry.
  These are sanity checks on toy instances, not proofs.

Bottom line on novelty risk:

| Risk | Claims |
|---|---|
| Pre-empted in essentials | (c) unbiased cross-context JS shrinkage; (b) the "b* ≈ E[RL]/E[L]" part |
| Classical or folklore, new only in packaging | (a) sufficiency; (f) distinct-set sufficiency; (h); (k) Gibbs form |
| Not found in anything opened | (a) length-regression bias formula; (b) exact LOO-affine variance; (c) oracle inequality; (e) weight w(h); (g) for the sign(A) variant; (i) algebraic law; (j) two-depth theorem and a:b weights |

---

## 1. Per-claim table

### E1

**(a) Unbiasedness characterisation; own-length baselines are biased — PARTIALLY KNOWN**

- Closest sources:
  - Zeng, Zhou, Arora, Zanette, "Shrinking the Variance: Shrinkage Baselines for RLVR", arXiv 2511.03710v2 [OPENED] https://arxiv.org/html/2511.03710v2 — Proposition 1: "Suppose b_i^j is independent of y_i^j for all i,j. Then g(x,Y;θ) is unbiased."
  - Li et al., "The Optimal Token Baseline", arXiv 2602.07078v1 [OPENED] https://arxiv.org/html/2602.07078v1 — §5.1: "The condition for unbiasedness is that the baseline must be determined by the history (x, y_<t) (or the prompt x and time t) before the specific action y_t is sampled."
  - Tucker et al., "The Mirage of Action-Dependent Baselines", arXiv 1802.10031 [SNIPPET] — action-dependent baselines need a correction term.
- How ours differs: both opened sources state only sufficiency (independence / history-measurability). The "iff" over all tabular softmax policies, and the explicit bias −E[β]∇E[L] for a baseline using the trajectory's own length, were not found. Both are short corollaries of E[f(τ)S(τ)] = ∇E[f(τ)].
- [SCOUT] toy check: with baseline 0.3 + 0.05·L_g, E[ĝ] − (∇J − 0.05∇E[L]) = 1e-16 at G = 3 and G = 5.
- Literature in tension with (a): see §2, items 1 and 2.

**(b) Optimal constant baseline and exact LOO-affine variance — b\* part KNOWN; variance formula APPARENTLY NEW**

- Closest sources:
  - Hao et al., "On-Policy RL with Optimal Reward Baseline" (OPO), arXiv 2505.23585v2 [OPENED] https://arxiv.org/html/2505.23585v2 — eq. (9): b* = E[‖∇log π(y|x)‖² r(x,y)] / E[‖∇log π(y|x)‖²], credited to Greensmith et al. 2004 and Weaver–Tao 2001. Then: "the gradients of different tokens are approximately orthogonal and the norm of the gradient for each token follows a same distribution … ‖∇log π(y|x)‖² ∝ l_y", giving the length-weighted baseline, eq. (12): b*(x) = Σ_i l_{y_i} r(x,y_i) / Σ_i l_{y_i}.
  - Li et al. (OTB), same URL as above — Theorem 4.1: B_t*(x) = E[G_t W_t]/E[W_t], with realized energy W_t = Σ_{j≤t} ‖s_j‖² (Definition 3.1).
  - Zeng et al. — "the variance-minimizing baseline … depends on the squared norm of the score function … a standard simplification … is to ignore the dependence on the score function", after which the target is μ_i = E[r | x_i].
  - Richter et al., VarGrad, arXiv 2010.10436 [SNIPPET] — analyses the LOO control variate against the optimal coefficient.
- How ours differs: "b* ≈ E[RL]/E[L], not E[R]" is exactly OPO (May 2025). The exact finite-G variance of an affine LOO baseline, including the c²|∇J|²/(G(G−1)) term, was not found.
- [SCOUT] I re-derived the formula and it matches yours. For b_{-g} = a + c·R̄_{-g}, put b̄ = a + cμ, μ = E[R], σ² = Var R. Then ĝ = (1/G)Σ_g (R_g − b̄)S_g − (c/(G(G−1))) Σ_{g≠j}(R_j − μ)S_g. The two parts are uncorrelated, and
  tr Var(ĝ) = (1/G)[V* + (b̄ − b*)² E|S|²] + (c²/(G(G−1)))[σ² E|S|² + |∇J|²].
  Since MSE(b; b*) = (b̄ − b*)² + c²σ²/(G−1), this is your expression. It holds only when the LOO statistic is the plain mean of the other rewards; for a ratio statistic such as OPO's it is a first-order approximation.

**(c) Cross-context James–Stein shrinkage that stays unbiased; oracle inequality — unbiased construction KNOWN; oracle inequality APPARENTLY NEW**

- Closest sources:
  - Zeng et al. [OPENED] — two-level leave-one-out construction, eqs. (10)–(11): μ̂_i^{−j} = (1/(m−1))Σ_{j'≠j} r_i^{j'}, batch mean μ̂̄_{−i} = (1/(n−1))Σ_{k≠i} μ̂_k, b_i^j = (1−λ_i^j) μ̂_i^{−j} + λ_i^j μ̂̄_{−i}. Theorem 1: (λ_i^j)* = ((n−1)/n)·v₂/(s₂+v₂), v₂ = E_x[σ²(x)]/(m−1), s₂ = Var_x[μ(x)]. Plug-in λ̂_i from statistics of the other prompts, eqs. (13)–(15). "b_i^j here does not depend on the response y_i^j, so it satisfies the condition of Proposition 1, and thus the resulting gradient is unbiased." A search listing gives the venue as ICML 2026 [SNIPPET].
  - Han et al., EBPO, arXiv 2602.05165v3 [OPENED, abs only] https://arxiv.org/abs/2602.05165 — "shrinkage estimator that dynamically balances local group statistics with a global prior updated via Welford's online algorithm … guarantees strictly lower MSE".
  - Xie–Kou–Brown SURE shrinkage for heteroscedastic means [UNVERIFIED] — the classical template for an oracle inequality on a data-driven coefficient.
- How ours differs: Zeng et al. give the oracle λ* and a plug-in, with no finite-sample risk bound for the estimated coefficient. Their target is μ_i, not the score-weighted b*_i, and they have no length covariate. The claim "shrinkage keeps exact unbiasedness when its statistics exclude the sample's own trajectory" is their Proposition 1 plus eq. (16); do not present it as new.

**(d) Length normalisation changes the objective; group-mean-length normalisation tilts context weights — PARTIALLY KNOWN**

- Closest sources:
  - Liu et al., "Understanding R1-Zero-Like Training" (Dr. GRPO), arXiv 2503.20783 [OPENED] https://arxiv.org/html/2503.20783 — §3.1: "Response-level length bias: This arises from dividing by |o_i|. For positive advantages … greater gradient updates for shorter responses … for negative advantages … longer responses are penalized less". Also "Question-level difficulty bias", which they attribute to the std normalisation, not to length.
  - He et al., VL Norm (ΔL normalisation), arXiv 2509.07558v2 [OPENED] https://arxiv.org/html/2509.07558v2 — Table 1 lists DAPO's expectation as (G/Σ_i L_i)∇J, marked biased.
  - Liu et al., LUSPO, arXiv 2602.05261 [OPENED] https://arxiv.org/html/2602.05261 — "scaling each sequence's loss by its own length".
- How ours differs: the bias is described qualitatively everywhere; no opened source identifies the objective actually ascended (∇E[R/L], with a non-vanishing baseline term b∇E[1/L]) or a context weight 1/E[L | p]. The literature's "difficulty bias" is a different mechanism.
- [SCOUT] toy values: ∇E[R/L] and ∇E[1/L] are both non-zero and not parallel to ∇J.

### E2

**(e) Self-inclusive subtree-mean TD advantage has weight w(h) = 1 − (1−(1−π(h))^G)/(Gπ(h)) — APPARENTLY NEW**

- Closest sources:
  - Hou et al., TreeRL, arXiv 2506.11902v1 [OPENED] https://arxiv.org/html/2506.11902v1 — V(s_n) = fraction of correct leaves below s_n; eq. (2) G_A = V(s_n) − V(root); eq. (3) L_A = V(s_n) − V(p(s_n)); step reward (G_A + L_A)/√|L(s_n)|. No bias analysis.
  - Li et al., TreePO, arXiv 2508.17445v1 [OPENED] https://arxiv.org/html/2508.17445v1 — eq. (5): advantage = average over depths j of R_i − mean(R over subgroup G_j), then std-normalised. No bias analysis.
  - The flat-group factor (1 − 1/G) and its LOO equivalence [SNIPPET, RLOO documentation].
- How ours differs: same estimator shape as TreeRL's local advantage, but nobody computes its expectation.
- [SCOUT] independent derivation agrees. Samples sharing a child share the step score, so V̂(child) can be replaced by R_g; then E[contribution at h | N_h = n] = (n−1)·E[R s | h], and E[(N_h − 1)⁺] = Gπ − 1 + (1−π)^G.
- Caveat: TreeRL and TreePO trees are designed (entropy-guided forks, fixed fan-out), not merges of i.i.d. trajectories, so your π(h) formula does not apply to them as stated. [SCOUT] inference: with a fixed fan-out m of i.i.d. children the factor would be the constant 1 − 1/m at fork nodes.

**(f) Exact Rao–Blackwellisation over the distinct set, weights E[N_τ | distinct set]/G — PARTIALLY KNOWN (classical in survey sampling)**

- Closest sources:
  - Kool, van Hoof, Welling, arXiv 2002.06043 [OPENED] https://ar5iv.labs.arxiv.org/html/2002.06043 — Theorem 1: the unordered set estimator e^US(S^k) = Σ_{s∈S^k} p(s) R(S^k, s) f(s) "is the Rao-Blackwellized version of the (unbiased!) single sample estimator". This is for sampling WITHOUT replacement. They add "part of our derivation coincides with Murthy (1957)".
  - Basu 1958; Raj–Khamis 1958; Pathak 1961 and 1964 [SNIPPET] — under with-replacement sampling the distinct units are sufficient and any estimator not a function of them can be improved by Rao–Blackwell.
  - Pathak 1962 on unequal-probability sampling with replacement; Godambe 1955 on non-existence of a UMV estimator [UNVERIFIED].
- How ours differs: the with-replacement distinct-set estimator for a policy gradient with known p_θ(τ), and the O(kG²) generating-function algorithm, were not found in the ML sources. The statistical principle is 1958–1962 survey sampling.
- Practical caveat: for long trajectories duplicates do not occur and the weights are identically 1/G.

**(g) Entropy-modulated advantage gives a non-conservative field — APPARENTLY NEW for the sign(A) variant; proof technique KNOWN**

- Closest sources:
  - Cheng et al., "Reasoning with Exploration: An Entropy Perspective", arXiv 2506.14758v1 [OPENED] https://arxiv.org/html/2506.14758v1 — eqs. (5)–(6): ψ(H_t) = min(α·H_t^detach, |A_t|/κ), A_t^shaped = A_t + ψ(H_t), α > 0, κ > 1. They claim it adjusts magnitude "without altering the gradient flow"; no objective or conservativeness analysis.
  - Nota & Thomas, "Is the Policy Gradient a Gradient?", arXiv 1906.07073 [OPENED] https://ar5iv.labs.arxiv.org/html/1906.07073 — Theorem 4.4 (no J_? exists), proved through the Clairaut–Schwarz theorem: the Hessian splits into a symmetric part and an "asymmetric" part Σ_s ∂_i d(s) ∂_j V(s) because the state weighting is not differentiated. §5 and Fig. 3: with one shared parameter the fixed point "is pessimal with respect to both the discounted and undiscounted objectives".
- How ours differs: the published shaping term is additive and sign-agnostic; yours is α·sign(A)·H (as in PROBLEMS.md). See §2 item 3. Your non-conservativeness argument has the same structure as Nota–Thomas Lemma 4.3 (an undifferentiated θ-dependent history weight), so cite them for the method.

### F1

**(h) Post-norm fixed points F(u\*) = c u\*, stability disk |1+μ| < 1+c — PARTIALLY KNOWN (classical in substance)**

- Closest sources:
  - Labovich, "Stability and Generalization in Looped Transformers", arXiv 2604.15259v3 [OPENED] https://arxiv.org/html/2604.15259 — Proposition 4: ρ(M) < 1 sufficient and ρ(M) ≤ 1 necessary for local attraction; "the outer normalization Jacobians appear as factors throughout the fixed-point Jacobian … a contractive φ can shrink the spectral radius".
  - Buehlmaier, "Spectral Margins and Memory Routing in Looped Transformers", arXiv 2607.10681v2 [OPENED] https://www.alphaxiv.org/abs/2607.10681.md — for scale-invariant normalisers, J_N(αx) = J_N(x)/α and J_N(x)x = 0.
  - Local convergence of normalised (power-type) iterations [UNVERIFIED]; for linear F = A − I the criterion is the power-method ratio |λ_i/λ_1| < 1.
- How ours differs: neither opened source writes the closed-form disk in terms of the radial gain c. Add the assumption 1 + c > 0 (for 1 + c < 0 the iteration flips to the antipode).

**(i) Pre-norm: linear norm growth, algebraic convergence, stable iff Re μ < c — norm growth KNOWN; algebraic law APPARENTLY NEW**

- Closest sources:
  - Wang et al., Loop-μP, arXiv 2606.18524v3 [OPENED, abs only] https://arxiv.org/abs/2606.18524 — "a shared layer adds positively correlated increments at every loop, so their sum grows linearly in N".
  - Buehlmaier [OPENED] — Proposition 2: for scalar carry ρ, "∥h*∥ = F/(1 − ρ) exactly"; "The stability margin 1 − ρ_spec(J_G) shrinks as ρ → 1"; "Lip(f) ∝ 1/s".
  - Labovich [OPENED] — "internal models with pre-norm never converge to a fixed point".
  - Movahedi et al., FPRM, arXiv 2606.18206v2 [OPENED] https://arxiv.org/html/2606.18206 — pre-norm plus residual scaling keeps iterates bounded (Theorem 1).
- How ours differs: the carry = 1 limit, the Gamma-ratio power law and the half-plane criterion were not found. They are consistent with all three sources.
- [SCOUT] toy check: fitted exponents −0.5000, −1.5000, −0.5000, −0.1001 against predicted (μ−c)/c = −0.5, −1.5, −0.5, −0.1.

**(j) Terminal-only loss does not force a fixed point; two-depth supervision does; Lipschitz extrapolation bound and a:b weights — phenomenon KNOWN empirically; theorem and weights APPARENTLY NEW**

- Closest sources:
  - Bansal et al., arXiv 2202.05826 [OPENED] https://ar5iv.labs.arxiv.org/html/2202.05826 — "overthinking"; the progressive loss restarts from a random iterate, discards earlier gradients, and trains k more steps so the model learns "iteration-agnostic behaviors". Heuristic, no bound.
  - Labovich [OPENED] — a looped model "can be trusted to run for arbitrarily many iterations without degrading … only if it has fixed points which are locally attractive, input-dependent, and geometrically" stable (the quote is cut off in my extract; the last word is mine).
  - Kuo et al., arXiv 2606.29983v2 [OPENED, abs only] https://arxiv.org/abs/2606.29983 — "Introducing stochasticity into the number of loops during training sharply reduces OOD variance and stabilizes predictions across inference-time loop counts."
  - Bravo, Cominetti, Lee, "Minimax-optimal Halpern iterations for Lipschitz maps", arXiv 2601.15996v1 [OPENED] https://arxiv.org/html/2601.15996v1 — tight residual bounds for the class Lip(ρ) in normed spaces, including ρ ≥ 1.
  - Ryu, Taylor, Bergeling, Giselsson, arXiv 1812.00146 [OPENED, abs only] https://arxiv.org/abs/1812.00146 — "methodology for studying the performance of common splitting methods through semidefinite programming. We prove tightness of the methodology". That Lipschitz interpolation there rests on Kirszbraun is [UNVERIFIED].
  - Anil et al., path independence, arXiv 2211.09961 [SNIPPET].
- How ours differs: no opened source states a worst-case extrapolation inequality in terms of supervised depths, or derives depth weights from it.
- [SCOUT] the two-depth bound is exactly tight: the 1-D affine map T(x) = u_P + Λ(x − u_{P−1}), with y between u_{P−1} and u_P, attains d_{P+k} = a·d_P + b·d_{P−1}.

**(k) Optimal halting law q\*_l ∝ p₀(l)·exp(−loss_l/β) and soft Snell recursion — PARTIALLY KNOWN (corollary of classical results)**

- Closest sources:
  - Banino et al., PonderNet, arXiv 2107.05407 [OPENED] https://ar5iv.labs.arxiv.org/html/2107.05407 — eq. (3): L = Σ_n p_n 𝓛(y, ŷ_n) + β·KL(p_n ‖ p_G(λ_p)), with p_G "a geometric distribution truncated at N". No closed-form minimiser is given.
  - Gibbs variational principle (Donsker–Varadhan); KL-control / linearly solvable MDPs (Todorov) [UNVERIFIED].
  - Dong, arXiv 2208.02409, and Dianetti–Ferrari–Xu, arXiv 2408.09335 [SNIPPET] — entropy-regularised optimal stopping in continuous time, with Shannon or cumulative-residual entropy, not KL to a prior on the halting law.
- How ours differs: the Gibbs form is immediate once the per-depth losses are held fixed; it was not stated in the halting papers opened. Present it as a corollary, and see §3 item 6 for the amortised form.

---

## 2. Contradictions and conflicts — read before finalising theorem statements

1. **VL Norm claims an unbiased length-dependent weighting; under endogenous length it is biased.** He et al. [OPENED] define x_i = (1/M)·L_i^{−α}/Σ_j L_j^{−α} and state "For any α, VL Norm is unbiased since Σ_i x_i = 1/M". Their problem definition treats the L_i as fixed constants with E[g_i] = ∇J. When L_i is a function of trajectory i, x_i depends on the sample's own trajectory and claim (a) says the estimator is biased. [SCOUT] toy: with α = 1 and an LOO-mean baseline, cos(E[ĝ], ∇J) = 0.9948 at G = 3 and 0.9906 at G = 5, so the expectation is not parallel to ∇J. This supports (a) and (d) and contradicts the paper's claim. Cite it as the paper's implicit exogeneity assumption.

2. **OPO and OTB use self-inclusive, own-trajectory-dependent baselines.** OPO eq. (12) sums over all K samples including i, and weights by l_{y_i}. OTB eq. (8) does the same with energy weights and says group baselines "introduce a negligible finite-sample bias of order O(1/N)". For the plain group mean the effect is a pure scale (1 − 1/G). For a length-weighted mean it is a change of direction: [SCOUT] toy gives E[ĝ_OPO] = ∇J − (1/G)∇b*(θ) + O(G⁻²), with G²·residual ≈ 0.14 for G = 2, 4, 6, 8, while the LOO version of the same baseline is unbiased to 1e-16. See conjecture C1.

3. **The published entropy shaping is not the sign(A) form.** Cheng et al. use A + min(α·H^detach, |A|/κ). Two consequences [SCOUT]:
   - Unclipped, α·H(h_t) depends only on the history, so by (a) it is a valid baseline and contributes zero in expectation. All of its expected effect comes from the clip branch, where the shaped advantage is A·(1 + sign(A)/κ): positive advantages scaled by 1 + 1/κ, negative by 1 − 1/κ.
   - Your field Σ_h π(h)(1 + ακH(h))Σ_z ∇p(z|h)Q(h,z) therefore describes the PROBLEMS.md variant, not the published method. State which one the theorem covers. The paper's κ (clip threshold) is also not your κ.

4. **(c) is pre-empted** by Zeng et al. (unbiased two-level LOO shrinkage, closed-form λ*, plug-in). Only the oracle inequality, the b* target and length-aware versions remain open.

5. **Non-normal transients limit what (h) says for small P_eval − P_train.** Buehlmaier [OPENED]: "every verified fixed point has a recurrence Jacobian with operator norm above 1 and spectral radius below: it is strongly non-normal". With P_train = 3 and P_eval ∈ {4, 6, 8}, only 1–5 extra steps are taken, so ‖M^k‖ rather than ρ(M) governs the error. A spectral "iff" is correct asymptotically and can mislead at k ≤ 5.

6. No opened source contradicts (e), (f), (i), (j) or (k). Labovich's "pre-norm never converges to a fixed point" agrees with (i): the state has no fixed point, only the direction converges.

---

## 3. Sharper known results and constants to adopt

1. **Score-energy proxy instead of length.** OTB Proposition 4.2 [OPENED]: ŵ_t = ‖e_{y_t} − π_t‖², computable forward-only. [SCOUT] In tabular softmax over tree-structured histories this is exact, not a proxy: |S_τ|² = Σ_t (1 − 2π_t(z_t) + ‖π_t‖²) and E|S|² = E[Σ_t (1 − ‖π_t‖²)]. So b* = E[R·W]/E[W] with W the cumulative Gini impurity along the path, and b* = E[RL]/E[L] only when the per-step impurity is uncorrelated with R given L. Use W, not L, in the exact theorem; keep L as the OPO approximation.

2. **Baseline to beat for (c).** Zeng et al. Theorem 1: λ* = ((n−1)/n)·v₂/(s₂+v₂), v₂ = E_x[σ²(x)]/(m−1), s₂ = Var_x[μ(x)], plug-in eqs. (13)–(15). A dominance claim must be stated against this estimator, not only against plain LOO.

3. **Exact variance for (b)**, with the cross term written out: (c²/(G(G−1)))·[σ_R² E|S|² + |∇J|²]. The σ_R² part is what your MSE(b; b*) absorbs.

4. **κ for (g) with an LOO baseline** [SCOUT, to verify]. For binary R, a group of G, the LOO-mean baseline and sign(0) = 0: E[sign(A_g) | τ_g] = R_g·(2 − p^{G−1} − (1−p)^{G−1}) − (1 − (1−p)^{G−1}). The constant part is history-independent and drops out, so κ = κ(p, G) = 2 − p^{G−1} − (1−p)^{G−1}. It equals 2 only for a fixed constant baseline in (0,1), and it is context-dependent, which adds a second difficulty tilt.

5. **Damping extends (h) to the half-plane of (i).** FPRM Theorem 3 [OPENED]: if every Jacobian eigenvalue at the fixed point has Re λ_i < 1, then g_η = η f + (1−η) z converges locally for all small η and has the same fixed points. With λ = (1+μ)/(1+c), Re λ < 1 is exactly Re μ < c. FPRM states: "we do not claim these results as novel".

6. **Amortised halting optimum for (k)** [SCOUT]. If the hazard gate sees the state but not the label, the minimiser is q*_l ∝ p₀(l)·exp(−ℓ_l(x)/β) with ℓ_l(x) = E[loss_l | x], not E[exp(−loss_l/β) | x]. In hazard form, with prior hazard λ₀ and forced halt V_N = ℓ_N:
   V_l = −β·log(λ₀ e^{−ℓ_l/β} + (1−λ₀) e^{−V_{l+1}/β}),  logit λ*_l = logit λ₀ + (V_{l+1} − ℓ_l)/β.
   The optimal gate is a logistic function of the soft continuation advantage, which is the functional form of the Track F gate σ(⟨w, Π(x)⟩ + b).

7. **Minimax anchoring for Lipschitz maps.** Bravo–Cominetti–Lee [OPENED]: for Lip(ρ) the tight Halpern bounds are attained; "For contractions, the optimal iteration exhibits a transition from an initial Halpern phase to the classical Banach–Picard iteration"; "For expansive maps, the algorithm is purely Halpern with no Banach–Picard phase; moreover, on bounded domains, the residual estimates converge to the minimal displacement bound." For nonexpansive maps with β_n = n/(n+2) the paper's introduction quotes, from earlier work, the bound R_n = 4/(n+1) and the tight value R_n = 4(1 − H_{n+2}/(n+2))/(n+1) (general normed spaces; check the paper for the normalisation of R_n before using the constants). Their domain is convex; the RMS sphere is not, so this transfers only after a convexification step.

---

## 4. Follow-up conjectures

**C1 (E1 — bias of self-inclusive weighted baselines).** Let w(τ) > 0 and b̂ = Σ_{j=1}^G w_j R_j / Σ_{j=1}^G w_j, including the sample itself. For ĝ = (1/G)Σ_g (R_g − b̂) S_g,

  E[ĝ] = ∇_θ [ J(θ) − (1/G)·E[wR]/E[w] ] + O(G⁻²),

exactly (no remainder) when w ≡ 1. With w = L this is OPO: it ascends E[R] − (1/G)·E[RL]/E[L], which under "long = wrong" favours shifting length mass onto failures. Toy check passed for w = L (script 1). Test: exact enumeration on multi-step tabular policies, G ∈ {2,…,8}; fit the G⁻² coefficient.

**C2 (E1 — score-energy-weighted shrinkage coefficient).** By formula (b), the excess gradient variance of context q is (1/G)·e_q·MSE_q with e_q = E|S_q|². Hence the cross-fitted shrinkage coefficient that minimises total gradient variance over B contexts minimises Σ_q e_q·MSE_q(λ), not the unweighted MSE of Zeng et al.:

  λ* = ((B−1)/B) · Σ_q e_q v_q / Σ_q e_q (v_q + (b*_q − b̄*)²),

with v_q the variance of the LOO statistic for b*_q and b̄* the pooled target. Claim: this strictly dominates Zeng's λ* whenever e_q correlates with v_q or with (b*_q − b̄*)², and coincides with it when e_q is constant. Test: tabular contexts with p_q on a grid and E[L | R=0] = 3·E[L | R=1]; compare exact gradient MSE.

**C3 (E2 — collision-entropy horizon of the self-inclusive tree estimator).** w_G(π) = 1 − (1−(1−π)^G)/(Gπ) is increasing in π, with w_G(π) = (G−1)π/2 − (G−1)(G−2)π²/6 + O(π³) and w_G(1) = 1 − 1/G. Therefore the total weight on depth t is

  E[w_G(π(h_t))] = ((G−1)/2)·exp(−H₂(h_t)) + O(G²·Σ_h π(h)³),

where H₂ is the Rényi-2 entropy of the depth-t prefix distribution: the estimator's expectation is a policy gradient truncated at the depth where prefix collision probability falls below 2/(G−1). Further: (i) in tabular softmax the field is a positive block-diagonal rescaling of ∇J, so J is a Lyapunov function; (ii) with one shared parameter there is a Nota–Thomas-style MDP in which the unique zero of the field is not a stationary point of J. Test: exact enumeration for (i); search over 2-state, 1-parameter MDPs for (ii).

**C4 (F1 — carry interpolation between (h) and (i)).** For x_{l+1} = a·x_l + f(Π(x_l)) with a ∈ [0,1], f(u*) = c·u*, c > 0, and μ an eigenvalue of the tangent-compressed Df(u*):
- a < 1: the fixed radius is ρ* = c/(1−a) in RMS units and the tangent multipliers are a + (1−a)μ/c. Stable iff |μ + ac/(1−a)| < c/(1−a), a disk through μ = c whose radius grows to the half-plane Re μ < c as a → 1. The spectral margin is (1−a)(1 − Re μ/c) + O((1−a)²).
- a = 1: no fixed radius; the angular deviation is the product Π_j (ρ₀ + jc + μ)/(ρ₀ + jc + c), a Gamma-function ratio that decays like l^{(Re μ − c)/c}.
- To first order in the tangent directions, the pre-norm step with increment F equals a damped post-norm step Π(u + F(u)) with η_l = (1+c)/(ρ_l + c), a harmonic schedule.
- Notation: claim (h) is the case a = 0 with f = I + F, so c_f = 1 + c and μ_f = 1 + μ, which gives |1+μ| < 1+c.
Toy check passed on 8 parameter settings (script 2). Test: nonlinear f with non-normal Df, and RMSNorm with ε > 0.

**C5 (F1 — the multi-depth PEP collapses to a chain bound; speculative).** For a Λ-Lipschitz map on a Hilbert space with supervised distances d_{P−m}, …, d_P to the target, the sharp bound is

  d_{P+k} ≤ d_P + (Σ_{j=1}^k Λ^j) · min_{0≤i<m} Λ^i (d_{P−i} + d_{P−i−1}),

so the Kirszbraun-interpolated SDP reduces to an LP and minimax depth weights sit on at most two adjacent depths. The case m = 1 is your (j) and is tight. For m ≥ 2 the 1-D affine family is over-determined, so tightness is genuinely uncertain. Test: solve the Gram-matrix SDP in cvxpy for m = 2, Λ ∈ {0.9, 1, 1.1}, k ∈ {1, 3, 5} and compare; a gap is a kill worth recording.

---

## 4b. Addendum — Zeng et al. estimator, verbatim, for use as a competitor

Requested by the E1 proofs agent. All equations below are transcribed from the cached arXiv HTML of 2511.03710v2 [OPENED]; n prompts, m responses per prompt.

- eq. (7): μ̂_i = (1/m) Σ_{j=1}^m r_i^j  (full prompt mean).
- eq. (10): μ̂_i^{−j} := (1/(m−1)) Σ_{j'≠j} r_i^{j'},  μ̂̄_{−i} := (1/(n−1)) Σ_{k≠i} μ̂_k.
- eq. (11): b_i^{j,JS2} := (1−λ_i^j) μ̂_i^{−j} + λ_i^j μ̂̄_{−i}.
- Theorem 1 / eq. (12): v₂ = (1/(m−1)) E_x[σ²(x)], s₂ = Var_x[μ(x)], (λ_i^j)* = ((n−1)/n)·v₂/(s₂+v₂), "the same across all prompts i and samples j".
- eq. (13): v̂_{−i} = (1/(n−1)) Σ_{k≠i} [ (1/(m(m−1))) Σ_{j=1}^m (r_k^j − μ̂_k)² ].
- eq. (14): ŝ_{−i} = (1/(n−1)) Σ_{k≠i} (μ̂_k − μ̂̄_{−i})².
- eq. (15): λ̂_i = ((n−1)/n)·v̂_{−i}/(v̂_{−i} + ŝ_{−i}).
- eq. (16): b_i^j = (1−λ̂_i) μ̂_i^{−j} + λ̂_i μ̂̄_{−i}.

Facts about the text:
- The batch mean in eq. (10) is printed with μ̂_k, which eq. (7) defines as the full m-reward mean. No leave-j-out index appears on it.
- The plug-ins use only prompts k ≠ i, and all m rewards of each such prompt.
- λ̂_i carries only the prompt index: it is the same for every j within prompt i.
- No clipping, flooring or 0/0 rule for λ̂ appears anywhere in the HTML (I searched for clip, epsilon, degenerate). With non-negative v̂ and ŝ the ratio lies in [0, (n−1)/n] whenever the denominator is positive; the case v̂ = ŝ = 0 is not addressed.

Inconsistencies in the paper [SCOUT]:
- Appendix A.3 writes Var_Y[μ̂_{i'}] = σ²(x_{i'})/(m−1) for the other prompts' means. That is the variance of an (m−1)-reward mean, not of the full mean printed in eq. (10). The stated λ* is exact only under the (m−1) reading. Under the printed full-mean definition the exact minimiser is λ* = (n−1)·v₂ / (n(s₂+v₂) − v₂/m).
- v̂_{−i} in eq. (13) is unbiased for E[σ²]/m, not for v₂ = E[σ²]/(m−1); the two differ by the factor (m−1)/m.
- ŝ_{−i} divides n−1 terms by n−1 and is not corrected for within-prompt noise: for i.i.d. prompts E[ŝ_{−i}] = ((n−2)/(n−1))·(s₂ + E[σ²]/m). So the plug-in ratio targets roughly (E[σ²]/m)/(s₂ + 2E[σ²]/m) rather than v₂/(s₂+v₂), and under-shrinks relative to the oracle.

Suggested labelling for a competitor: "Zeng verbatim (eqs. 10, 13–16)" implemented exactly as printed, and separately "Zeng oracle λ*" with the true v₂, s₂.

## 5. Sources

Opened this session:

| Ref | URL | Read |
|---|---|---|
| Zeng et al., Shrinkage Baselines for RLVR, 2511.03710v2 | https://arxiv.org/html/2511.03710v2 | full HTML |
| Li et al., Optimal Token Baseline, 2602.07078v1 | https://arxiv.org/html/2602.07078v1 | full HTML |
| Hao et al., OPO, 2505.23585v2 | https://arxiv.org/html/2505.23585v2 | full HTML |
| He et al., VL Norm, 2509.07558v2 | https://arxiv.org/html/2509.07558v2 | full HTML |
| Liu et al., Dr. GRPO, 2503.20783 | https://arxiv.org/html/2503.20783 | full HTML |
| Liu et al., LUSPO, 2602.05261 | https://arxiv.org/html/2602.05261 | full HTML |
| Han et al., EBPO, 2602.05165v3 | https://arxiv.org/abs/2602.05165 | abstract |
| Shen et al., First-Principles Derivation of LLM Policy Optimization, 2606.16733 | https://arxiv.org/abs/2606.16733 | abstract (survey; nothing specific used) |
| Hou et al., TreeRL, 2506.11902v1 | https://arxiv.org/html/2506.11902v1 | full HTML |
| Li et al., TreePO, 2508.17445v1 | https://arxiv.org/html/2508.17445v1 | full HTML |
| Kool, van Hoof, Welling, 2002.06043 | https://ar5iv.labs.arxiv.org/html/2002.06043 | full HTML |
| Cheng et al., Reasoning with Exploration, 2506.14758v1 | https://arxiv.org/html/2506.14758v1 | full HTML |
| Nota & Thomas, 1906.07073 | https://ar5iv.labs.arxiv.org/html/1906.07073 | full HTML |
| Labovich, Stability and Generalization in Looped Transformers, 2604.15259v3 | https://arxiv.org/html/2604.15259 | full HTML |
| Buehlmaier, Spectral Margins and Memory Routing in Looped Transformers, 2607.10681v2 | https://www.alphaxiv.org/abs/2607.10681.md | full text |
| Movahedi et al., Fixed-Point Reasoners, 2606.18206v2 | https://arxiv.org/html/2606.18206 | full HTML |
| Wang et al., Loop-μP, 2606.18524v3 | https://arxiv.org/abs/2606.18524 | abstract |
| Kuo et al., Learned Stochastic Stopping, 2606.29983v2 | https://arxiv.org/abs/2606.29983 | abstract |
| Bansal et al., 2202.05826 | https://ar5iv.labs.arxiv.org/html/2202.05826 | full HTML |
| Banino et al., PonderNet, 2107.05407 | https://ar5iv.labs.arxiv.org/html/2107.05407 | full HTML |
| Bravo, Cominetti, Lee, 2601.15996v1 | https://arxiv.org/html/2601.15996v1 | intro and abstract |
| Ryu, Taylor, Bergeling, Giselsson, 1812.00146 | https://arxiv.org/abs/1812.00146 | abstract |

Search-snippet only, not opened: Weaver & Tao (arXiv 1301.2315); Greensmith et al. 2004; Richter et al. VarGrad (2010.10436); Tucker et al. (1802.10031); Anil et al. (2211.09961); Basu 1958, Raj–Khamis 1958, Pathak 1961/1964 (DOI 10.1214/aoms/1177703746); Liu et al. Rao-Blackwellized gradients (1810.04777); Dong (2208.02409); Dianetti–Ferrari–Xu (2408.09335); Tree-GRPO (2509.21240); TRM (2510.04871); Deep Improvement Supervision (2511.16886); Lieder; Park & Ryu (2201.11413).

Not searched or not reached: HRM primary paper, DEQ Jacobian regularisation (Bai et al.), Li & Arora scale-invariance, VIMCO, DAPO primary paper. Statements about them elsewhere in the swarm's notes should be treated as unverified by this scout.
