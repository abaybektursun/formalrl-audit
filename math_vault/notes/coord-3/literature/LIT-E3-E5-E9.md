# LIT-E3-E5-E9 — prior art, published constants, conflicts and follow-up conjectures for E3, E5, E9

Scout `lit3` for coordinator `math-swarm-3-stochastic-dynamical`. Session date 2026-12-03.
Effort: about 22 web searches and 33 page fetches. Raw HTML/text cache:
`scratch/coord-3/wave3/lit/dl/`. Scout check scripts: `scratch/coord-3/wave3/lit/checks/`.

## 0. Tags and bottom line

- **[OPENED]** — fetched this session (arXiv HTML converted to text); the quote or equation is from that text.
- **[SNIPPET]** — seen only in a search-result summary; not opened. The attribution is probable, not checked.
- **[SCOUT]** — my own derivation. Each is backed by a script in `scratch/coord-3/wave3/lit/checks/` that uses exact
  enumeration or an LP. These are checks on small instances, not proofs.

| Problem | What the literature already settles | What is still open (our room) |
|---|---|---|
| E3 replay | Exact expected update of a success inserted into an all-fail group (2610.11128 Prop D.2). Decoupled IS with a proximal anchor (AReaL / POPO / A-3PO). Second-moment trust region (M2PO). Sequence-level TV/KL surrogate bounds (TRM). | Staleness-dependent bias of success-conditional replay. Tight clipped-IS bias bound in chi^2. Exact field of covariance-gated detachment. Context-tilt law of each replay rule. |
| E3 covariance gate | Clip-Cov / KL-Cov definitions and constants (Cui et al.). Entropy-change heuristics. | No bias or variance analysis of the gate anywhere. |
| E5 | Optimal scalar baseline E[‖g‖²R]/E[‖g‖²]. Within-context score-norm-weighted LOO baseline, exact via an extra backward pass (2511.23310). Off-policy w²‖g‖² baseline (VCPO). Three-fold cross-fitted control variates, exactly unbiased with asymptotically optimal variance (Vlassis–Kallus 2021). Several shrinkage/Bayes baselines (EBPO, MaPP, DBB, Zeng). | Gradient-MSE-optimal cross-context coefficient. Finite-sample fast-rate bound (none found for cross-fitted CV coefficients; classical Gaussian loss factor (n−2)/(n−d−2) is [SNIPPET]). Exceptional set for LOO. |
| E9 | Published formulas and defaults for ALP, Arora–Zanette, Kimi, DDCA, TreeRL, TreePO, Tree-GRPO, Cheng entropy shaping. | Every published length rule uses self-inclusive group statistics. The exactly unbiased product-objective version below is not in any opened source. |

---

## 1. E3 — off-policy replay and covariance-gated trust regions

### 1.1 Replay / injection into degenerate (all-zero) groups

| Source | Published formula | Defaults | What is proven there | Relation to our theorems / kills |
|---|---|---|---|---|
| **ARG**, "Balancing Reference Guidance and Free Generation in Trajectory Rollouts for Reasoning RL", arXiv 2610.11128 [OPENED] | Inserted trajectories get loss −(1/T)Σ_i A_i ∇log π(y_i\|x_i), eq. (13), via the stop-grad ratio ω̃ = exp(ℓ − sg ℓ) with clip(ω̃, 0.8, 1.3), App. D.1. Advantages A_i = (R_i − R̄)/(s_R + δ), eq. (28). | G = 8; K = 8 continuations; at most 4 inserted per all-failure group; each replaces a uniformly chosen failure | **Prop D.2:** G i.i.d. responses conditioned on all failing; one is replaced by Y ~ Q supported on the correct set C. Then E[g] = c_G ∇_θ[log(p_θ/(1−p_θ)) − KL(Q‖ν_θ)] at θ_old, with c_G = (G−1)/(G(1/√G+δ)) and ν_θ = π_θ(·\|C). For Q = ν: c_G ∇p/(p(1−p)). **Prop D.3:** m inserts, κ_m = m(G−m)/(G(s_m+δ)), s_m = √(m(G−m)/(G(G−1))), with an advantage-weighted Q_+. | Settles the "fresh success, no staleness" case exactly; cite it. [SCOUT] LOO-advantage version: (1/G)∇p/(p(1−p)) per injection. Per-context field ∇p·[1 + (1−p)^{G−1}/(Gp)], which is the gradient of Σ_q Φ(p_q) with Φ'(p) = 1 + (1−p)^{G−1}/(Gp), so Φ ≈ p + (1/G) log p as p → 0. The paper has no staleness and no importance weighting. |
| **AR3PO**, arXiv 2509.25808 [OPENED] | Prompt-indexed buffer B(x) of past correct responses. If every response is wrong after adaptive rollout, one random o_c ∈ B(x) replaces one wrong response. **Option I (policy-recomputed):** ratio π_θ'(o_c)/π_θ(o_c) with the *current rollout* policy in the denominator, eq. (2); the authors say "This introduces bias relative to direct importance-weighted replay". **Option II (advantage-only):** o_c only enters the group mean; the loss is over the G−1 fresh responses only, eq. (3). | S = 2 stages, k = 4 per stage (≤ 8 responses); prompt batch 512, mini-batch 128; Option II for 7B/8B | Empirical only (Table 2: Option II 43.1 > Option I 42.8 > direct replay 41.8 average). | [SCOUT, from E[S\|R=0] = −∇p/(1−p)] With LOO advantages Option II gives the per-context field ∇p·[1 + (1−p)^{G−1}/G]. This is conservative and bounded, has no importance weight and **no staleness bias** (the stale sample never carries a score). Option I adds a stale-sample term E_{ν_old}[∇log π_θ] = ∇log p_θ − ∇KL(ν_old‖ν_θ), whose bias is the KL-gradient term below. |
| **POPO**, arXiv 2606.01281 [OPENED] | Replace *whole* ineffective groups with the most recent effective groups from a FIFO buffer, eq. (7). Decoupled objective eq. (10): ρ(θ_old, β)·min(ρ(θ,θ_old)Â, clip(ρ(θ,θ_old), 1±ε)Â). | Buffer capacity B; recency replay; w = π_old/π_β clipped above at **2.0** (App. C) | **Lemma 4.1:** if 1−ε ≤ π_{i+1}/π_i ≤ 1+ε for all (s,a), then TV(π_i, π_{i+n}) ≤ εn/2. **Lemma 4.2:** eq. (10) and the behaviour-ratio objective agree in value and gradient on tokens where neither ratio is clipped. App. C claims trajectory-level selective replay samples "a truncated and implicit subset of the original behavior policy … the corresponding importance correction becomes ill-defined". | **Partial conflict** with the scout identity in §5.1: correctness-filtered replay has law ν_old = π_old(·\|C), whose ratio to π_θ is (π_θ/π_old)·p_old. That is known up to the per-context scalar p_old. Only extra selection (lowest entropy, a single "best" sample) makes it intractable. [SCOUT] Lemma 4.1 sharpens to TV ≤ min(εn/2, 1 − (1−ε)^n). |
| **ExGRPO**, arXiv 2510.02245v2 (ICLR 2026) [OPENED] | Mixed group G_{q*} = {o*} ∪ {o_i}_{i=1}^{K−1}; o* from π_past is reweighted by the per-token ratio w*_t = π_θ/π_past. Its CLIP term is replaced by f(w*)Â with **f(x) = x/(x+β)**. Buckets by latest accuracy; bucket sampled ∝ N(Acc; μ = 0.5, σ = 1); within a question, the lowest-entropy correct trajectory is chosen; retired set of all-correct questions; delayed start. | β = 0.1; experience fraction ρ = 50% (75% over-exploits); μ = 0.5, σ = 1 | **App. D Thm 1** ("Unbiasedness"): E_{o*~π_past}[W g(o*, G) \| others] = E_{õ~π_θ}[g(õ, G̃) \| others]. **Prop 2:** Var(G_exp) ≤ (2/K²)(E[W²U²] + (K−1)²E[U²]). | **Conflict.** The proof reweights only the replayed member's own term. The K−1 fresh terms depend on o* through the group mean, and o* is *selected* (correct, lowest entropy), so it is not a draw from π_past. Under THM-E1 Thm 1 / Cor 1.6 the estimator is not unbiased for the on-policy gradient. Even for o* ~ ν_past with exact W, its own term has mean ∇p_θ/p_past (§5.1), a 1/p_past difficulty tilt. f(w) = w/(w+β) is not unbiased either (the authors say so). |
| **RLEP** (2507.07451), **ARPO** (GUI agents), **RRL**, **ReMix**, **RR** | Replay of verified successes into online groups (RLEP, ARPO: when all rollouts fail). | — | — | [SNIPPET via POPO's related-work section only.] |

### 1.2 Stale-policy importance correction and trust regions

| Source | Published formula | Defaults | Proven there | Relation |
|---|---|---|---|---|
| **AReaL**, arXiv 2505.24298v5 [OPENED] | Decoupled PPO, eq. (5): E_{π_behav}[Σ_t (π_prox/π_behav)·min(u Â, clip(u, 1±ε)Â)], u = π_θ/π_prox; π_prox = parameters before each update step. Staleness control: ⌊(N_r − 1)/B⌋ ≤ i + η, eq. (3). | **η = 4 (coding), 8 (math)**; older trajectories prioritised | systems paper; no bias theorem | π_prox/π_behav is **unclipped**, so variance grows like the sequence chi² (§1.3). |
| **A-3PO**, arXiv 2512.06547v3 [OPENED] | log π_prox = α log π_behav + (1−α) log π_θ, eq. (3); α = 0 if d = 0, else **α = 1/d** with d = v(π_θ) − v(π_behav), eq. (4). Trust ratio (π_θ/π_behav)^α, eq. (6). | α = 1/d | "Sandwich" property, eq. (5); the claim "raising importance weights to a power α < 1 provably vanishes their variance". | [SCOUT] Unclipped, the product (π_prox/π_behav)·(π_θ/π_prox) is the full ratio π_θ/π_behav at the start of a step. The objective is therefore exactly importance-corrected; bias enters only through clipping. Clipping the tempered ratio at 1±ε is clipping ρ = π_θ/π_behav at [(1−ε)^d, (1+ε)^d]: a **trust region that widens geometrically with staleness**, consistent with POPO Lemma 4.1. |
| **M2PO**, arXiv 2510.01161v2 [OPENED] | M̂₂ = (1/N)Σ_i (log r_i)², eq. (4). Alg. 1: while the mean of M̂₂,i over trust-region tokens (A>0 & r>1, or A<0 & r<1) exceeds τ, mask the argmax token. Loss eq. (5) averages over all tokens, masked included (the printed ratio is sequence-level π_θ(o_i\|q)/π_behav(o_i\|q)). | **τ_{M2} = 0.04** in all runs; staleness s = 256 | **Thm 5.1:** if 1/R ≤ r ≤ R then χ²(π_new‖π_behav) ≤ R²·M₂. Footnote: E\|log r\| ≤ √M₂. | [SCOUT] The sharp constant is χ² ≤ ((R−1)/ln R)²·M₂, because (r−1)/ln r is increasing. The greedy mask depends on each token's own ratio, so it is an action-dependent weight, outside THM-E2 Lemma 0. Bias = −E_π[(1−M)·A·s]. |
| **TRM**, Trust Region Masking, arXiv 2512.23075v4 [OPENED] | Sequence mask M(x,y) = 1[max_t D_KL(c_t) ≤ δ] (max criterion), optionally with an average criterion; LN-TRM / SER: W_SER = (1/T)Σ_t\|ρ_t − 1\| ≤ δ_SER. | δ_SER ∈ [0.03, 0.10] recommended | Classical surrogate error 2T(T−1)ε² ≤ T(T−1)δ, eq. (11). **Thm 3.3** Pinsker-marginal: (4/3)T^{3/2}δ. **Thm 3.4** mixed: 2T√(δ D_KL^seq), or 4Tε D_TV^seq. **Thm 3.5** coupling. **Thm 3.6** adaptive: 4Σ_t D̄_t·min(1, (T−t)ε, √((T−t)δ/2)). Lemma 3.2 context-shift bound. | All bounds are in the *maximum* token divergence. "Token masking preserves vacuous bounds". Use for the TV/KL side of E3. The authors acknowledge that sequence masking is biased against long sequences (LN-TRM). |
| **TOPR**, arXiv 2503.14286 [OPENED] | ∇J = Σ_{R≥0} μ(τ)R∇log π + Σ_{R<0} μ(τ)[π/μ]_0^1 R∇log π, eq. (1): no IS on non-negative rewards, truncated IS on negative ones. | — | — | The positive branch is "no-IS replay"; for stale successes its bias is the KL-gradient term of §5.1. |
| **IcePop** (Ring-1T), arXiv 2510.18855 [OPENED] | Token mask M(k) = k if k ∈ [α, β], else 0, on k = π_train/π_infer. | **α = 0.5, β = 5**; ablations [0.5, 2], [0.4, 5] | §8 theoretical analysis (not read in detail) | Mask on the realised ratio, so it is action-dependent. |
| **CISPO** (MiniMax-M1), arXiv 2506.13585 [OPENED] | r̂ = clip(r, 1−ε_low^IS, 1+ε_high^IS), used as a stop-gradient weight on the log-likelihood | ε_low^IS set large (no lower clip); only ε_high^IS tuned | — | Truncated IS: the bias bound of §5.2 applies with c = 1+ε_high. |
| **VCPO**, arXiv 2602.17616 [OPENED] | Learning rate η_eff = η√(ρ_ess^off/ρ_ess^on), ρ_ess = ESS/B, ESS = (Σw)²/Σw², eqs. (4)–(5). **OPOB** b* = Σ w_i²‖g_i‖²R_i / Σ w_i²‖g_i‖², eq. (7). | ρ_on from the first on-policy step | Var(ĝ) ≈ Var(g)/ESS, eq. at their line 138 (heuristic) | [SCOUT] In population E_μ[w]²/E_μ[w²] = 1/(1+χ²(π‖μ)), so the rule is η ∝ (1+χ²)^{−1/2}. It links to M2PO (second moment) and to the bound of §5.2. OPOB as printed is self-inclusive (batch sums include i), so THM-E1 Cor 1.6 applies (O(1/B) bias). |
| **Qwen**, "Stabilizing RL with LLMs: Formulation and Practices", arXiv 2512.01374v3 [OPENED] | Token-level objective read as a first-order approximation of the sequence objective. The ratio splits into training–inference discrepancy × policy staleness, eq. (5). | — | Qualitative: the approximation holds only if both factors are small. | No quantitative bound; the TRM bounds are the quantitative version. |
| **TIS** (Yao et al., blog), **MIS**, **GSPO** | min(ρ, C), C = 2; sequence-level masking | — | — | [SNIPPET / UNVERIFIED]; cited secondhand by IcePop and VCPO. |

### 1.3 chi² / TV results usable for E3

1. M2PO Thm 5.1 [OPENED]: χ² ≤ R²M₂ under 1/R ≤ r ≤ R. Sharp form [SCOUT]: ((R−1)/ln R)²·M₂.
2. POPO Lemma 4.1 [OPENED]: TV(π_i, π_{i+n}) ≤ εn/2 per state. [SCOUT] ≤ min(εn/2, 1 − (1−ε)^n).
3. TRM Thms 3.3–3.6 [OPENED]: sequence-level surrogate-error bounds O(T^{3/2}δ), O(T√(δ D^seq)), adaptive.
4. Truncated IS, Ionides (2008) [SNIPPET]: truncation at √n is a good rate; the paper was not opened.
5. **[SCOUT, new as far as found; LP-verified]** Tight clipped-IS bias in chi² (Scarf 1958 / Lo 1987 call-option bound plus the constraint ρ ≥ 0). Let b be the behaviour law, ρ = dπ/db, χ² = E_b(ρ−1)², c ≥ 1. Then

   sup{E_b[(ρ−c)_+]} = B(c, χ²) := ½(√(χ² + (c−1)²) − (c−1)) if χ² ≤ 2c − 1, and 1 − c/(1+χ²) otherwise,

   and |E_b[min(ρ,c) f] − E_π f| ≤ ‖f‖_∞·min{TV(π,b), B(c, χ²)}. Also B ≤ χ²/(4(c−1)) and B ≤ √χ²/2.
   - LP check (12 (c, χ²) cases, both branches): `checks/scarf_and_injection.py`.
   - The Scarf and Lo attributions are from memory [UNVERIFIED]; the formula itself is verified.
   - **Proven by e3-theorist** (`scratch/coord-3/wave3/e3/test_e3_replay.py`, cited in `PART_E3.md` §8):
     * attained by explicit two-point laws (atoms c ± d, or {0, 1+χ²});
     * a 1500-point-grid LP never exceeds it, over 24 (c, χ²) pairs.
6. **[SCOUT, checked on 2×10⁵ random cases; tight]** Conditioning on success amplifies divergence:
   TV(π(·|C), μ(·|C)) ≤ min{1, TV(π, μ)/max(π(C), μ(C))}.
   - Proof: |p−q| + Σ_C|π−μ| ≤ 2TV.
   - Script: `checks/conditional_tv.py`; the worst ratio to the factor-2 version is exactly 0.5.
   - Consequence: success replay for hard prompts is more off-policy than the unconditional TV suggests. See conjecture C-E3-1.
   - **Proven by e3-theorist** (same files); ratio to the bound above 0.99 in 2000 random cases.

### 1.4 Covariance-gated detachment (Clip-Cov / KL-Cov) and follow-ups

| Source | Published formula | Defaults | Proven there | Relation |
|---|---|---|---|---|
| **Cui et al.**, "The Entropy Mechanism of RL for Reasoning LMs", arXiv 2505.22617 [OPENED] | Eq. (10): Cov(y_i) = (log π(y_i) − (1/N)Σ_j log π(y_j))·(A(y_i) − (1/N)Σ_j A(y_j)), over **all N tokens of the batch** (code: `covs = (log_prob - log_prob.mean()) * (advantages - advantages.mean())`). **Clip-Cov**, eq. (11)–(12): I_clip = uniform sample of ⌊r·N⌋ indices among tokens with Cov ∈ [ω_low, ω_high]; the selected tokens are detached (loss 0). **KL-Cov**, eq. (13)–(14): top k·N tokens by Cov get an extra penalty β·D_KL(π_old‖π); the code uses kl_penalty = \|log_prob − old_log_prob\|. | Clip-Cov **r = 2×10⁻⁴, [ω_low, ω_high] = [1, 5]** ("both … > 500× the average covariance"). KL-Cov **k = 2×10⁻³ (7B), 2×10⁻⁴ (32B), β = 1**. Training: 256 prompts × 8 samples, 8 updates per rollout, temperature 1, all-correct and all-wrong prompts filtered. Table 1 (step 1): mean Cov 5.654 in the top 0.02%, 3.112 in the top 0.2%, 0.003 overall. | **Lemma 1 / Thm 1 (PG):** ΔH ≈ −η Cov_{a~π}(log π(a\|s), π(a\|s)A(s,a)). **Thm 2 (NPG):** ΔH ≈ −η Cov(log π, A). Both for tabular softmax, first order. | No bias analysis exists. [SCOUT] The selection indicator depends on the token's own log π(y_t) and its own advantage, so it is an action-dependent weight. It lies outside THM-E2 Lemma 0, and by THM-E1 Thm 1 it is biased. Exact field: ∇J − E[Σ_t q_t A_t s_t], with q_t the selection probability (constant r·N/#{Cov ∈ [ω_low, ω_high]} inside the band). |
| **Revisiting Entropy in RL for LRMs**, arXiv 2511.05993v2 (ACL Findings 2026) [OPENED] | Pos-Adv-Reweight: loss weight λ on tokens with A > 0. Stage-based, epoch-wise λ = (e−1)/(E−1), or entropy-guided λ_{k+1} = clip(λ_k ∓ Δ, 0, 1) against a target δ. | Target entropy 0.2 in the reported run | First-order argument that positive-advantage tokens drive entropy collapse (App. E.1) | [SCOUT, exact enumeration] With binary R and LOO baselines, any weight c(R) on advantages gives the per-context field [c₁(1−p) + c₀p]∇p. Pos-Adv-Reweight: w = λ(1−p) + p; negative-only training: w = p. Because the weight depends on p only, the field is **conservative**: Σ_q Φ(p_q) with Φ(p) = c₁p − (c₁−c₀)p²/2 (`checks/sign_reweight_tilt.py`). |
| **EBPO** Prop 3.6, arXiv 2602.05165v3 [OPENED] | Entropy reduction of EBPO < GRPO, "under the assumption that the magnitude of the likelihood-reward covariance Ω_q is independent of the local group scale σ_q" | — | heuristic, relies on Cui's approximation | — |
| "Not All Entropy Is Equal", arXiv 2611.09448; HEAL, arXiv 2604.17928 | Clip-Cov-7B failure case called "diagnostic rather than causal"; KL-Cov top-k 0.02%, β = 1 as a baseline | — | — | [SNIPPET] |

---

## 2. E5 — shrinkage, optimal baselines, cross-fitting

| Source | Published formula | Defaults | Proven there | Relation to THM-E1 / kills |
|---|---|---|---|---|
| **OBLR-PO**, "Variance-Aware Baselines and Adaptive Learning Rates for RLVR", arXiv 2511.23310 (NeurIPS 2026) [OPENED] | **Thm 7:** b(q) = E[‖∇log π(o\|q)‖²·(F − β log(π/π_ref))] / E‖∇log π‖². **Eq. (31):** b̂_i = Σ_{j≠i} s_j R_j / Σ_{j≠i} s_j, with s_j = ‖∇_θ log π_θ(o_j\|q)‖² computed **exactly by one extra full backward pass per sequence** (App. D). Thm 4: η_t = (1/L)·N_t SNR/(1 + N_t SNR). | KL via the k3 estimator | Thm 1 unbiasedness; Thm 2 exact variance; Thms 3–6 bound and convergence | **Pre-empts the within-context energy-weighted LOO baseline b^EW** (THM-E1 Cor 1.3 / §3.8). Not pre-empted: the forward-only exact energy W = Σ_t(1 − 2π_t(z_t) + ‖π_t‖²); cross-context pooling; the λ_grad = N1/Q coefficient. |
| **OTB**, arXiv 2602.07078 | B_t* = E[G_t W_t]/E[W_t]; logit-gradient proxy ‖e_{y_t} − π_t‖² | — | Thm 4.1 | Opened by the previous scout (`LIT-E1-E2-F1.md`). |
| **VCPO** OPOB, arXiv 2602.17616 [OPENED] | b* = Σ w²‖g‖²R / Σ w²‖g‖² (off-policy); one-backward-pass implementation using linearity in b | — | Variance minimisation over scalar b | Off-policy extension of the energy weighting: the cross-fitted coefficient under IS should use w²·W (C-E5-1). Self-inclusive as printed. |
| **EBPO**, arXiv 2602.05165v3 (Meta) [OPENED] | V = (1−S_q)μ_group + S_q μ_glob, eq. (2). S_q = (σ²/G)/(σ²/G + τ²), eq. (3), with σ² = Var(r_{m,i}) and **τ² = Var(r̄_m), raw** (Remark 3.1 knowingly omits −σ²/G). Welford running statistics **updated with the current batch** (Alg. 1, lines 8–13). Final advantage ((r − V) − μ_Â)/(σ_Â + ε) with batch statistics, eq. (4). Topic-clustered ordering, Prop 3.8. | — | **Thm 3.2** non-vanishing gradient in all-fail groups (advantage −Sμ_glob before normalisation). **Thm 3.3** lower MSE for θ_q under a Gaussian prior. Remark 3.4: bias decays as O(1/T). | Same wrong-loss issue as Zeng (THM-E1 S.6): unweighted MSE of θ_q, not gradient MSE. [SCOUT] With S·μ_glob held independent of the current group it is a constant baseline (zero mean), and the self-inclusive part gives (1 − (1−S)/G)∇p by Cor 1.5. **The all-fail signal of Thm 3.2 does not change the expected update**; it moves variance between events. μ_group, the Welford statistics and the batch normalisation are all self-inclusive. |
| **MaPP**, arXiv 2609.34990 (NeurIPS 2026) [OPENED] | Intrinsic advantage a*(γ) = +μ_G(γ) if r = 1 and −μ_G(1−γ) if r = 0, with μ_G(p) = Σ_{S=1}^{G−1} C(G−1,S−1)p^{S−1}(1−p)^{G−S}√((G−S)/S), eqs. (9)–(10). LOO Beta posterior α′ = α_{t+1} − r_j, β′ = β_{t+1} − 1 + r_j, eqs. (11)–(12). Closed form with Beta-Binomial weights w_S(α′,β′) = C(G−1,S−1)B(α′+S−1, β′+G−S)/B(α′,β′), eq. (14). Posterior update α_{t+1} = λα_t + (1−λ)α_0 + S_t, eq. (6). Selection score V_G = 1 − B(α+G,β)/B(α,β) − B(α,β+G)/B(α,β), eq. (15). | **λ = 0.5, (α₀, β₀) = (1, 1)** | "composition noise" ξ(γ) > 0 (Thm D.1); MSE below GRPO's once the posterior concentrates (App. D) | [SCOUT] The advantage has the form r_j(u+v) − v with u, v predictable, so it is in THM-E1 Cor 1.3's class: exactly unbiased up to a per-context scale E[u+v] → μ_G(p) + μ_G(1−p). That scale is the Dr.-GRPO std-normalisation tilt, Rao–Blackwellised. A genuine LOO construction; cite it as the closest published "Bayesian LOO baseline". |
| **HA-DW**, "Your Group-Relative Advantage Is Biased", arXiv 2601.08521v2 [OPENED] | Φ_{t,i} = λ_scale·exp(D_{t,i}·M_t) multiplies the advantage | — | **Thm 1:** E[Â_{t,i} \| 1 ≤ R ≤ G−1] < A_{t,i} if p < 0.5, > if p > 0.5, = iff p = 0.5 | **Conflict in spirit** with THM-E1 Cor 1.5: the *gradient* expectation of the inclusive-mean estimator is exactly (1 − 1/G)∇J, with no difficulty tilt. Their "bias" conditions on the non-degenerate event and concerns advantage values. Their correction Φ introduces a tilt. |
| **DBB**, Discounted Beta–Bernoulli, arXiv 2603.18444 (ICML 2026) [OPENED] | p̂^dbb = α_τ/(α_τ+β_τ) with discounting λ; E = wμ_{τ−1} + (1−w)p_τ; Var = (1−w)²p(1−p)/N | λ swept (App. G) | Bias–variance of p̂ (MSE for p) | Self-inclusive; targets the MSE of p, not gradient MSE. |
| **Zeng et al.**, arXiv 2511.03710v2 | see `LIT-E1-E2-F1.md` §4b | — | — | Already dissected in THM-E1 S.6. |
| **Vlassis, Chandrashekar, Amat Gil, Kallus**, "Control Variates for Slate Off-Policy Evaluation", arXiv 2106.07914 (NeurIPS 2021) [OPENED] | Three folds D_0, D_1, D_2; ŵ^(j) = E_{D_j}[GR(Y_k−1)]/E_{D_j}[(Y_k−1)²]; θ̂* = E_n[GR] − Σ_k Σ_j (\|D_j\|/n)ŵ^{(j+1 mod 3)}_k E_{D_j}[Y_k − 1] | 3 folds | **Lemma 11:** E[θ̂*] = θ exactly and √n(θ̂* − θ) → N(0, V*). "two folds would suffice to eliminate bias … would not suffice for … optimal variance … three folds … eliminate covariance." "we do not currently have corresponding finite-sample results." | **Direct template** for THM-E1 Thm 3.3 / 3.6 (one-directional assignment). A finite-sample O(1/n) bound would be new relative to them. |
| Lavenberg & Welch 1981; Lavenberg, Moy & Welch 1982; WSC 2003 paper informs-sim.org/wsc03papers/017.pdf | With the coefficient estimated from the same sample under joint normality: Var = ((n−2)/(n−d−2))(1 − R²)Var(Ȳ); loss factor 1 + d/n + o(1/n) | — | exact under normality | **[SNIPPET only]**: the PDF could not be parsed (no pdf tools). This is the classical O(d/n) fast rate; cite after checking. |
| BNPO (2506.02864), KRPO, "Optimal CV for survey sampling" (2608.15333) | — | — | — | [SNIPPET] |

---

## 3. E9 — solve-rate-adaptive length, tree rollouts, entropy shaping

| Component | Source | Published formula | Defaults | Proven there | Relation / exact fix |
|---|---|---|---|---|---|
| Adaptive length | **ALP**, arXiv 2506.05256v2 (NeurIPS 2025) [OPENED] | r(y,q) = 1[answer(y) = y*] − β·N·max(p_solved(q), K⁻¹), eq. (2), with p_solved = (1/K)Σ_k 1[correct], eq. (1). N is both "\|y\|" and "a normalization constant (e.g. the maximum trace length)"; read it as a per-token cost. | **β = 1e−7** (1e−8 swept), **K = 16**, batch 512, lr 1e−6, 100 steps, 8K or 4K context | empirical | Self-inclusive p_solved. Under GRPO std normalisation, a tiny β·L gives O(1) advantages inside all-correct groups. [SCOUT] With leave-one-out weights the field is exactly ∇p − β·E[max(p̂_{−g}, 1/G)]·∇E[L]: frozen weights, non-conservative (C-E9-1). |
| | **Arora & Zanette**, arXiv 2502.04463 [OPENED] | E[1{y = y*}(1 − α·σ((len − MEAN(x))/STD(x)))], eq. (5); MEAN and STD per prompt over **correct** responses | α ∈ {0, 0.05, 0.1, 0.2, 0.4} | bounded objective; correct always beats wrong | Correct-only penalty, so the length weight is automatically ∝ p. |
| | **Kimi k1.5**, arXiv 2501.12599 [OPENED] | λ = 0.5 − (len(i) − min_len)/(max_len − min_len); len_reward = λ if correct, min(0, λ) if wrong; 0 if max_len = min_len | warm-up then constant penalty | — | Group min/max include the sample (self-inclusive). |
| | **DDCA**, arXiv 2602.02099 [OPENED] | A_i = A_i^acc − β·A_i^len, eq. (9); A^acc RLOO, eq. (10); for correct i, A_i^len = (n/N)·(σ(z_i) − (1/(n−1))Σ_{j∈C, j≠i} σ(z_j)), z_i = (\|y_i\| − μ_C)/σ_C, eqs. (11)–(13); A^len = 0 for wrong responses | β swept (§7.5) | "dilution of length baseline" derivation, eq. (8) | n/N and μ_C, σ_C include the sample itself. |
| | GRPO-λ (2505.18086), "Learning When to Stop" (2511.21581), GRPO-LEAD (2504.09696), DLER (2510.15110) | switch penalty on/off by group correctness; Kimi penalty restricted to correct responses | — | — | [SNIPPET] |
| | **[SCOUT exact recipe]** | Reward r_g = R_g − β(p̂_{−g}L_g + L̄_{−g}R_g), baseline b_g = p̂_{−g} − 2β p̂_{−g}L̄_{−g} | — | E[(1/G)Σ(r_g − b_g)S_g] = ∇[p − β·p·E[L]] **exactly** (error 4e−17, `checks/e9_length_ustat.py`) | U-statistic for the gradient of the product objective. A conservative, solve-rate-adaptive length penalty; not found in any opened source. |
| Tree rollouts | **TreeRL**, arXiv 2506.11902 [OPENED] | V(s) = fraction of correct leaves below s; G_A = V(s) − V(root); L_A = V(s) − V(parent); R(s) = (G_A + L_A)/√\|L(s)\|. Forks at the top-N tokens by −log π(y_t\|·) (called "entropy"), excluding tokens near the end; regeneration from y_{<t}. | **(M, N, L, T) = (6, 2, 1, 2)**, 30 leaves ≈ 16 chains in cost | Theory appendix on EPTree sampling (not read) | Forks chosen from the realised tokens' surprisal, plus √\|L\| weights. Under THM-E2 Thm 4 and KILL-E2-K5 this is a multiplicity tilt E[MR]/E[M]; biased. |
| | **TreePO**, arXiv 2508.17445 [OPENED] | Subgroup advantages averaged over the shared-prefix subgroups G_j, then divided by \|J\|·std; segment-level tree decoding with early stop | **d × l ∈ {28×256, 14×512, 7×1024}**; branching budget 2^d (binary); width **w = 16** | — | Inclusive subgroup means: THM-E2 Thm 2 law w_G(π). |
| | **Tree-GRPO**, arXiv 2509.21240 [OPENED] | Â_tree = Â_intra-tree + Â_inter-tree (each GRPO-standardised), eqs. at their lines 185–189 | (M, N, L) grids, e.g. (2, 2, 1), (4, 2, 1), (8, 2, 1) | Prop 3.1: intra-tree GRPO has the gradient structure of step-level DPO | — |
| Entropy shaping | **Cheng et al.**, arXiv 2506.14758v4 (AAAI 2026) [OPENED] | ψ(H_t) = min(α·H_t^detach, \|A_t\|/κ), α > 0, κ > 1; A_shaped = A + ψ, eqs. (5)–(6) | **κ = 2 fixed; α = 0.4 (GRPO), 0.1 (PPO)**; rewards ±1; 512 prompts × 8, mini-batch 32, 16 updates per rollout, clip 0.2 / 0.28, lr 1e−6, max length 8K | Claim: the original optimisation direction is preserved | [SCOUT, exact enumeration] The unclipped branch has zero expected effect (a history-measurable baseline shift). The clip branch gives the per-context field [1 + (1−2p)/κ]∇p, which is conservative in p (Φ = (1+1/κ)p − p²/κ). Conflicts with THM-E2 Part B only in that the published form is not the sign(A) form (already noted in `LIT-E1-E2-F1.md` §2.3). |

---

## 4. Consolidated conflicts with THM-E1, THM-E2 and the kills

1. **ExGRPO "unbiasedness" (App. D Thm 1) vs THM-E1 Thm 1 / Cor 1.6.** The theorem covers only the replayed member's own
   term. The fresh members' advantages depend on o* through the group mean, and o* is a selected (correct, lowest-entropy)
   trajectory. Not unbiased as implemented.
2. **POPO "selective replay ⇒ intractable IS" vs §1.3 item 6 / §5.1.** Correctness-only filtering is tractable up to the
   context scalar p_old, which only rescales the context's weight. Only further selection (entropy, single best) is
   intractable.
3. **EBPO Thm 3.2 ("non-vanishing gradients") vs THM-E1 Thm 1 / Cor 1.5.** A constant baseline shift has zero mean. The
   all-fail push is cancelled in expectation by the opposite shift in non-degenerate groups. EBPO Thm 3.3 and Zeng's λ*
   both minimise the unweighted MSE of θ_q (THM-E1 S.6).
4. **HA-DW Thm 1 vs THM-E1 Cor 1.5.** Conditioning on non-degenerate groups creates an apparent advantage bias; the
   unconditional gradient expectation is (1 − 1/G)∇J with no tilt. HA-DW's correction adds a tilt.
5. **OBLR-PO eq. (31) pre-empts b^EW** (THM-E1 Cor 1.3 / §3.8). OTB pre-empts the logit-energy proxy. THM-E1's forward-only
   *exact* energy and the cross-context pooled energy mean are not pre-empted.
6. **Self-inclusive "optimal" baselines.** VCPO OPOB (batch sums include i), OPO eq. (12) and EBPO μ_group fall under
   THM-E1 Cor 1.6: an O(1/G) or O(1/B) change of expected direction (for weighted means), not only a scale.
7. **Action-dependent masks.** M2PO greedy mask, IcePop, Clip-Cov, TRM sequence mask and Pos-Adv-Reweight are all weights
   that depend on the current token or the own reward, so they are outside THM-E2 Lemma 0. For a binary reward and
   weights depending only on R (Pos-Adv-Reweight, Cheng's clip branch) the field is still conservative (§1.4). Token-level
   masks that depend on log π(a) (Clip-Cov, IcePop, M2PO) change the direction within a context.
8. **TreeRL** √|L(s)| weights and surprisal-selected forks fall under KILL-E2-K5 (leaf-multiplicity tilt) and THM-E2
   Thm 4. TreePO's inclusive subgroup means fall under THM-E2 Thm 2 (w_G(π) weights).
9. **A-3PO "variance vanishes"** is about the trust ratio only. Unclipped, the decoupled product is the full ratio. Bias
   appears only through clipping, on a ratio window [(1−ε)^d, (1+ε)^d] that widens with staleness d.
10. No opened source contradicts KILL-E1-K1, K2 or K3, or KILL-E2-K4, K6 or K7. DDCA's "dilution" argument
    (inclusive group means of a zero-for-wrong length reward) is a special case of the K2 mechanism.

---

## 5. Scout derivations (exact statements; scripts in `scratch/coord-3/wave3/lit/checks/`)

### 5.1 Success replay into all-fail groups (`scarf_and_injection.py`)

Binary R, one-step tabular softmax (K = 4, G = 4), LOO advantages. Write ν = π(·|C) and μ = π(·|C^c), so
E_ν[S] = ∇log p and E_μ[S] = −∇p/(1−p). With one failure replaced by Y:

- Y ~ ν_θ (fresh success): injection term (1/G)∇p/(p(1−p)). Per-context total ∇p·[1 + (1−p)^{G−1}/(Gp)]. ✓
- Y ~ ν_old (stale), full sequence ratio π_θ/π_old: E[ρS] = ∇p_θ/p_old. The direction is exact; only the scale per
  context is off. ✓
- Y ~ ν_old, no IS: E[S] = ∇log p_θ − ∇_θ KL(ν_old‖ν_θ). The bias is E_{ν_old}[S] − E_{ν_θ}[S]. In the instance the cosine
  with ∇p is 0.965. ✓ By Cauchy–Schwarz, |bias| ≤ √(χ²(ν_old‖ν_θ)·Var_{ν_θ}(S)), with equality iff dν_old/dν_θ − 1 ∝ S − ES.
- AR3PO advantage-only reuse: ∇p·[1 + (1−p)^{G−1}/G] (from E_μ[S] only; no stale score ever enters).

All four fields depend on the context only through p_q (and p_old), so each is ∇Σ_q Φ(p_q) for an explicit Φ. They are
conservative, unlike the entropy fields of THM-E2 Part B.

**Status after e3-theorist (`scratch/coord-3/wave3/e3/PART_E3.md` §8, `test_e3_replay.py`).**
- The LOO injection law is the k = 0 case of their T1.3 replacement corollary:
  (1 + a·P0^G/(G·J_old) + P0^{G−1}/G)·∇J.
  * a = 0 gives AR3PO's 1 + (1−p)^{G−1}/G.
  * Single-success injection gives 1 + (1−p)^{G−1}/(Gp).
- The no-IS corner ∇log J − ∇KL(ν_old‖ν_θ) is exact to 1e−13 (complex step).
- Their new result **F0 (SNR additivity, proven).** For U = ĝ + α·1_D·Y, with D the degenerate event, ĝ vanishes on D, so
  max_α Φ = Φ_base + P0^G t²/v. Any direction-exact replay term helps once optimally scaled. At α = 1, stale exact-IS
  replay can fall below no replay at k = 3 because of the 1/J_old scale.
- Their frontier items F1–F7 (hard rule optimal, freshest-first optimal, |A|^γ carries no information for binary success
  caches, log-normal staleness = Black–Scholes truncation bias) supersede conjecture C-E3-1's ordering questions.

### 5.2 Tight clipped-IS bias — §1.3 item 5 (LP-verified).

### 5.3 Conditional TV amplification — §1.3 item 6 (tight, 2×10⁵ random cases).

### 5.4 Sign-dependent reweighting (`sign_reweight_tilt.py`)

c(R) weights on LOO advantages give [c₁(1−p) + c₀p]∇p. Instances: negative-only, Pos-Adv-Reweight λ = 0.3, Cheng clip
branch κ = 2. All matched exactly.

### 5.5 Length penalty U-statistic (`e9_length_ustat.py`)

| Variant | max error vs ∇[p − βpE[L]] | cosine |
|---|---|---|
| U-statistic recipe | 4e−17 | 1 |
| ALP-like self-inclusive | 6.7e−2 | 0.99994 |
| ALP with LOO weights | 7.1e−2 | 0.99998 |

The last row equals ∇p − β·E[max(p̂_{−g}, 1/G)]∇E[L] exactly.

---

## 6. Follow-up conjectures (append-ready for FRONTIER_QUEUE.md)

**C-E3-1 (staleness–difficulty frontier for success replay).**
- Setting: binary R; replay of a k-step-stale success Y ~ ν_old into an all-fail group, with truncated ratio min(ρ, c).
- Claim: the per-context bias norm is at most ‖S‖_∞·min{TV(π_θ, π_old)/max(p_θ, p_old), B(c, χ²(ν_θ‖ν_old))}.
- Consequence: under POPO's per-step ratio bound, the admissible staleness for a fixed bias budget scales like
  k*(p) ∝ p/ε. Hard prompts tolerate proportionally less staleness.
- Test: exact enumeration on a tabular tree of depth 3, p ∈ {0.05, 0.2, 0.5}, k ∈ {1, …, 8}.
- Refinement: the exact sup over a joint TV and χ² constraint should come from a 3-moment LP, not the min of the two.
  Find its closed form.

**C-E3-2 (exact field of Clip-Cov).**
- Setting: tabular softmax, binary R, LOO advantages, a batch of B contexts × G samples.
- Claim: the expected Clip-Cov update is ∇J − Σ_{h,a} π(h)π(a|h)E[q(a,h,A)·A·s(a,h)], where the selection probability
  q is piecewise constant in (log π(a|h), A).
- Deterministic bound (immediate, because the loss is a mean over N tokens and at most ⌊rN⌋ are detached): bias norm
  ≤ r·max_t |A_t|·‖s_t‖. Open: whether to first order in r it is an entropy-ascent direction.
- Claim: it changes direction within a context, unlike c(R) weights.
- Test: enumerate at G = 4 with ω-bands rescaled to the toy's covariance scale.

**C-E3-3 (A-3PO equals a staleness-scaled PPO window).**
- Claim: for d-step-stale data, A-3PO's update equals decoupled PPO with clip window [(1−ε)^d, (1+ε)^d] on the full ratio.
- Claim: its clipping bias is bounded by B(c = (1+ε)^d, χ²).
- Test: exact identity on random token distributions, then an MC check of the bias.

**C-E5-1 (off-policy gradient-MSE coefficient).**
- Setting: under importance weights w, the THM-E1 aggregate risk with energies W replaced by w²W (VCPO OPOB).
- Claim: the cross-fitted coefficient λ_grad^IS = N1^w/Q^w stays exactly unbiased under one-directional (three-fold)
  cross-fitting, and reduces to N1/Q when w ≡ 1.
- Test: enumerate a stale tabular model.

**C-E5-2 (plug-in fast rate).**
- Claim: for the cross-fitted plug-in λ̂ = N̂1/Q̂ with Q̂ truncated at q_min,
  E[excess] = H·Var(λ̂) + O(n⁻²) ≤ (H/(n·q_min²))·Var(n1 − λ*q) + O(n⁻²).
- This is the non-asymptotic analogue of the Lavenberg–Welch loss factor and of Vlassis–Kallus Lemma 11.
- Test: exact enumeration at G ∈ {4, 8, 16} and n ∈ {8, …, 128}; fit the n⁻¹ constant.

**C-E5-3 (MaPP plus energy).**
- Claim: replacing MaPP's composition-averaged advantage by the posterior-predictive *energy-weighted* LOO baseline
  E_post[b*(γ)] keeps exact unbiasedness, and weakly dominates MaPP in gradient MSE when energies are homogeneous.
- Claim: it can lose under heterogeneous energies at G = 4 (the analogue of the THM-E1 exceptional set).

**C-E9-1 (conservativeness of solve-rate-weighted length fields).**
- Claim: if θ → (p_q, ℓ_q)_q is a submersion, the frozen-weight field Σ_q[∇p_q − βw(p_q)∇ℓ_q] is a gradient field iff w
  is constant.
- So ALP-type rules (w = max(p, 1/K)) are non-conservative. The U-statistic recipe (§5.5) is the minimal conservative
  correction: it adds −βℓ_q∇p_q.
- Test: curl ∂_{θ_i}F_j − ∂_{θ_j}F_i at a tabular point.

**C-E9-2 (binary-reward sign reweighting ascends Σ Φ(p_q)).**
- Claim: for any reweighting c(R_g) of LOO advantages with binary R, also with shared parameters,
  E[update] = ∇_θ Σ_q Φ(p_q(θ)) with Φ(p) = c₁p − (c₁−c₀)p²/2.
- So Cheng's clip branch, Pos-Adv-Reweight and negative-only training are exact gradient methods on a reshaped success
  objective, unlike the history-entropy weights of KILL-E2-K6.
- Test: shared-parameter enumeration.

**C-E9-3 (TreeRL multiplicity tilt).**
- Claim: for EPTree (M, N, L, T) = (6, 2, 1, 2) with surprisal-selected forks, the leaf-uniform estimator converges to the
  M-tilted law E[MR]/E[M] with M(τ) = 1 + T·#{forks on τ}.
- Claim: tree-uniform weights with LOO sibling baselines (THM-E2 Thm 4) remove the tilt at no extra sampling cost.

---

## 7. Sources

### Opened this session (HTML text read; cached in `scratch/coord-3/wave3/lit/dl/`)

| Ref | URL | Read |
|---|---|---|
| Cui et al., Entropy Mechanism of RL for Reasoning LMs, 2505.22617 | https://arxiv.org/html/2505.22617 | §3–4, setup, pseudo-code |
| Zheng, Zhao, Chen, M2PO, 2510.01161v2 | https://arxiv.org/html/2510.01161v2 | §5, Thm 5.1, setup |
| POPO, Group Prioritized Off-Policy Optimization, 2606.01281v1 | https://arxiv.org/html/2606.01281v1 | full incl. App. B–C |
| ExGRPO, 2510.02245v2 | https://arxiv.org/html/2510.02245v2 | §4, App. D |
| ARG, Balancing Reference Guidance and Free Generation, 2610.11128 | https://arxiv.org/html/2610.11128 | §2–4, App. D |
| AR3PO, 2509.25808 | https://arxiv.org/html/2509.25808 | §3, §4.3 |
| AReaL, 2505.24298v5 | https://arxiv.org/html/2505.24298v5 | §5 |
| A-3PO, 2512.06547v3 | https://arxiv.org/html/2512.06547v3 | §2–3 |
| Qwen, Stabilizing RL with LLMs, 2512.01374v3 | https://arxiv.org/html/2512.01374v3 | §2–3 |
| TRM, Trust Region Masking, 2512.23075v4 | https://arxiv.org/html/2512.23075v4 | §3–4, App. F |
| TOPR, 2503.14286 | https://arxiv.org/html/2503.14286 | §1–3 |
| Ring-1T / IcePop, 2510.18855 | https://arxiv.org/html/2510.18855 | §2.3–2.4, setup |
| MiniMax-M1 / CISPO, 2506.13585 | https://arxiv.org/html/2506.13585 | §3.1 |
| VCPO, 2602.17616 | https://arxiv.org/html/2602.17616 | §2–3 |
| Revisiting Entropy in RL for LRMs, 2511.05993v2 | https://arxiv.org/html/2511.05993v2 | §7 |
| EBPO, 2602.05165v3 | https://arxiv.org/html/2602.05165v3 | §3, Alg. 1, App. C |
| HA-DW, 2601.08521v2 | https://arxiv.org/html/2601.08521v2 | §2–3 |
| MaPP, 2609.34990 | https://arxiv.org/html/2609.34990 | §3–4 |
| OBLR-PO, Variance-Aware Baselines, 2511.23310 | https://arxiv.org/html/2511.23310 | §4.4, §5, App. D |
| DBB, Discounted Beta–Bernoulli, 2603.18444 | https://arxiv.org/html/2603.18444 | §3 |
| Vlassis et al., Control Variates for Slate OPE, 2106.07914 | https://arxiv.org/html/2106.07914 | §5, Lemma 11 |
| ALP, Just Enough Thinking, 2506.05256v2 | https://arxiv.org/html/2506.05256v2 | §3–4 |
| Arora & Zanette, 2502.04463 | https://arxiv.org/html/2502.04463 | §3 |
| Kimi k1.5, 2501.12599 | https://arxiv.org/html/2501.12599 | §2.3.3 |
| DDCA, 2602.02099 | https://arxiv.org/html/2602.02099 | §3–4 |
| TreeRL, 2506.11902 | https://arxiv.org/html/2506.11902 | §3, setup |
| TreePO, 2508.17445 | https://arxiv.org/html/2508.17445 | §3–4 |
| Tree-GRPO, 2509.21240 | https://arxiv.org/html/2509.21240 | §3 |
| Cheng et al., Reasoning with Exploration, 2506.14758v4 | https://arxiv.org/html/2506.14758v4 | §3, App. B |
| MaPP abstract | https://arxiv.org/abs/2609.34990 | abstract |

### Snippet-only / unverified (not opened)

- **WSC 2003 control-variate paper** (informs-sim.org/wsc03papers/017.pdf). Downloaded but not parsed (no PDF tools); the
  loss factor (n−2)/(n−d−2) and its attribution to Lavenberg–Welch 1981 and Lavenberg–Moy–Welch 1982 are from the snippet.
- Ionides 2008, truncated IS (JCGS 17(2)).
- Scarf 1958 and Lo 1987 attribution of the call-option bound (formula verified by LP; attribution from memory).
- From POPO's related-work section: RLEP (2507.07451), ARPO, RRL, ReMix, RR.
- TIS (Yao et al. blog), MIS, GSPO.
- From search results: "Not All Entropy Is Equal" (2611.09448), HEAL (2604.17928), GRPO-λ (2505.18086), Learning When to
  Stop (2511.21581), GRPO-LEAD (2504.09696), DLER (2510.15110), BNPO (2506.02864), f-OPD (2605.17862), PACE (2609.36830),
  Training–Inference Mismatch origin (2610.40945), CPPO / Beyond Uniform Token-Level Trust Region (2606.10968).
- Not searched: Hilton et al. batch-size-invariant PPO (primary source of the decoupled objective), Schaul et al.
  prioritized replay constants, RePO (2506.09340).
