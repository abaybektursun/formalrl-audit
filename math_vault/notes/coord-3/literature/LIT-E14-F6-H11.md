# LIT-E14-F6-H11: published formulas and constants, conflicts, and testable conjectures for E14, F6 and H11

Scout `lit5` for coordinator `math-swarm-3-stochastic-dynamical`, wave 5. Session date 2026-12-03.

Effort: about 25 web searches and 50 page fetches.
- Raw HTML/text cache: `scratch/coord-3/wave5/lit/dl/` (`<name>.html` / `.txt`). PDFs were converted by `tools/pdf2t.py`, a minimal stream-text extractor run with `python3 -I` on the downloaded data.
- Fetch tool: `scratch/coord-3/wave5/lit/tools/get.sh`.
- Scout check scripts: `scratch/coord-3/wave5/lit/checks/`. All exit 0; the commands are in §5.

Earlier scout notes cover sources this file does not repeat:
- `LIT-E11-E13-H7.md`: BPO, TRACE, RTMC, TriGRPO, TEMPO, SPO-tree, ARPO, TreeAdv, Fair Cast, NVIDIA SR, CIS, Chan–Golub–LeVeque, midpoints, round-to-odd.
- `LIT-E1-E2-F1.md` and `LIT-E3-E5-E9.md`: TreeRL, TreePO, Tree-GRPO.

## 0. Tags and bottom line

- **[OPENED]**: HTML or PDF text fetched this session and read. Quotes and equations come from that text.
- **[ABSTRACT]**: only the arXiv abstract page or an eprint abstract was read.
- **[SNIPPET]**: seen only in a search-result summary, or known from memory. Not verified.
- **[SCOUT]**: my own derivation. "Checked" means a script in `checks/` verifies it.

| Problem | Settled in the literature (cite, do not claim) | Still open (our room) |
|---|---|---|
| E14 | The gradient-optimal scalar baseline is the score-energy-weighted mean b* = E[\|∇log π\|² R]/E[\|∇log π\|²]: Greensmith et al. 2004 and Weaver–Tao, restated by OBLR-PO Thm 7, OTB eq (1), VCPO eq (7). The LOO plug-in is OBLR-PO eq (42). The per-token proxy \|e_y − π\|² = 1 − 2π_y + \|π\|² is OTB Prop 4.2. A James–Stein baseline shrinks toward the batch mean with one common λ* = ((n−1)/n)·v₂/(s₂+v₂) (2511.03710 Thm 1). Bühlmann credibility: Z = n/(n + EPV/VHM). Shrinkage that ignores precision–parameter dependence can underperform no shrinkage (Chen, arXiv 2212.14444). | No paper uses the policy's energy dispersion (CV_e, χ² or TV of the energy tilt) to set a per-node credibility k. No paper bounds b* − V reward-free. Every energy-weighted LLM baseline except OBLR-PO eq (42) is self-inclusive, hence biased. |
| F6 | Lanczos with a random start: P[rel. err > ε] ≤ 1.648√n·e^{−√ε(2m−1)} (Kuczyński–Woźniakowski 1992, via Urschel eq (5)). Matching lower bound: m = o(ln n) fails with probability 1 − o(1/n) on some SPD matrix (Urschel Thm 3.1). ‖A^k‖ ≤ 2w(A)^k (Berger power inequality; Mitchell eq (1.5)). sup\|tanh''\| = 0.76981 (Singla–Feizi App F.3). LipSDP and the DEQ well-posedness LMIs (monDEQ, LBEN). | There is no a-posteriori, Kantorovich-type extrapolation certificate for looped or post-norm blocks that combines a probabilistic matrix-free norm bound with an explicit Lipschitz bound on DΦ. THM-F1 A5.3 plus the constants below appears to be new. |
| H11 | Filtered exact predicates: semi-static error bound, then an exact fallback (Shewchuk 1997; Bartels–Fisikopoulos–Weiser 2022 Thm 16). Failure probability is Θ(V) in the band width V (Devillers–Preparata). Sum2/Dot2 bounds (Ogita–Rump–Oishi 2005). E[SR_{p,r}(x)] = fl_{p+r}(x) (El Arar et al., arXiv 2408.03069). Few-bit SR bias −2^{−(N+1)} ulp and its fix (Fitzgibbon–Felix). Per-prompt persistent value tracker (SPO, arXiv 2509.13232). | Nobody applies a filtered exact decision rule, a per-context shift table with a proof, or an unbiased SR store to advantage pipelines. 16-bit SR straight from binary64 is not exactly unbiased: H11 part 3 needs a two-stage SR or binary32 input (§3.2). |

---

## 1. E14: dispersion-guarded credibility, energy-weighted baselines, entropy-aware trust

### 1.1 Per-claim table

| Source | Published formula | Constants | What is proven there | Relation to THM-E11 / kills |
|---|---|---|---|---|
| **OBLR-PO**, arXiv 2511.23310 v2 [OPENED] | Thm 7 / eq (37): b(q) = E[\|∇log π(o\|q)\|² F]/E[\|∇log π\|²]. **Eq (42)**: b̂(q, o_i) = Σ_{j≠i}\|∇log π_j\|² F_j / Σ_{j≠i}\|∇log π_j\|². Adaptive learning rate η̂ = η₀·N·SNR/(1 + N·SNR), eqs (38)–(41). | initial η = 1e−2 | Thm 1 (unbiased), Thm 2 (variance), Thm 7: minimise tr H (quadratic in b, A.9) | Eq (42) is the **only published unbiased (leave-one-out) energy-weighted baseline**. It is a sequence-level b* plug-in with no shrinkage and no guard. It is b* itself, so it suffers the K1 variance whenever the LOO energy-weighted mean is noisy: one high-energy sample dominates. |
| **OTB**, Optimal Token Baseline, arXiv 2602.07078 (ICML 2026) [OPENED] | Def 3.1: W_t = Σ_{j≤t}\|s_j\|². Thm 4.1: B*_t = E[G_t W_t]/E[W_t]. **Prop 4.2**: ŵ_t = \|e_{y_t} − π_t\|² = 1 − 2π(y_t) + \|π_t\|². **Eq (8)**: B̂_t = Σ_{i=1}^N G_t^{(i)} Ŵ_t^{(i)}/Σ_i Ŵ_t^{(i)}. Prop C.3: B̂^{W_T} = α_t B̂^{W_t} + (1−α_t)Ḡ_t with α_t = W̄_t/(W̄_t + W̄_{>t}). | N = 4 matches N = 32; batch 128, group 16 | Thm 4.1 under a "gradient consistency" approximation (App C). Prop 4.2 is exact for logit-space gradients; the step to parameter space assumes isotropic backprop (§5.3). | **Conflict.** Eq (8) sums over all N, sample i included, and W_t^{(i)} contains sample i's own realised scores. The baseline therefore depends on the sample's own action, which is the KILL-E2 K4 / THM-E1 Cor 1.5 class of bias. Prop 4.2 is the forward-only CV_e ingredient for E14 (§1.2). Prop C.3 is a published **energy-ratio mixing** between energy-weighted and plain means: the closest published analogue of a dispersion-dependent trust weight. |
| **VCPO**, "Stable Asynchrony", arXiv 2602.17616 [OPENED] | Eq (7): b*_OPOB = Σ_i w_i²\|g_i\|²R_i / Σ_i w_i²\|g_i\|² (off-policy, importance ratio w_i). Eq (8): Ĝ(b) = (G_R − b·G_S)/B, computed with two gradient buffers in one backward pass. | — | Variance minimiser over a scalar b (App B) | Computed over the whole batch, own sample included, so it is biased by the same mechanism as OTB eq (8). The two-buffer trick is a useful implementation note for any b that is linear in R. |
| **JS shrinkage baseline**, arXiv 2511.03710 v2 [OPENED] | Prop 2: λ* = v/(s+v). **Thm 1**: b_i^j = (1−λ)μ̂_i^{−j} + λ·μ̄̂_{−i}, λ* = ((n−1)/n)·v₂/(s₂+v₂), with v₂ = E σ²(x)/(m−1) and s₂ = Var μ(x). Plug-in eqs (13)–(15) use only the other prompts. | λ ≈ 0.4 variance-optimal at m = 4 (App C.2); variance −14.7 % (KnK-4), −11.8 % (Countdown) | Thm 1 minimises **value MSE**; one λ is optimal for all prompts (homoscedastic model). Unbiased because b is independent of r_i^j. | In credibility language Z = s₂/(s₂ + v₂), i.e. k = E σ²/s₂ (Bühlmann EPV/VHM). It is the batch-level version of THM-E11's node credibility. **Conflict in kind:** it optimises value MSE. THM-E11 Cor E11.3 and kill E11-K1 show that the value-MSE optimum and the gradient-MSE optimum can sit on opposite sides of J. A heteroscedastic k_i = σ_i²/τ² must not use the group's own rewards (THM-E11.1 condition). |
| **Chen**, "Empirical Bayes when estimation precision predicts parameters", arXiv 2212.14444 v6 [OPENED] | Model (2.4): θ_i = m₀(σ_i) + s₀(σ_i)τ_i, τ_i ~ G₀ i.i.d. given σ_i. Moments: m₀(σ) = E[Y\|σ], s₀²(σ) = Var(Y\|σ) − σ². Shrink toward E[θ\|σ], not toward a common mean. | CLOSE-NPMLE | Minimax-optimal Bayes-regret rates; coupled-bootstrap validation. Imposing precision independence when it fails "may cause empirical Bayes methods to underperform", even below no shrinkage. | **The statistics-literature mechanism behind kill E11-K1.** In E11 the "precision" is the score energy, and it predicts the target: high-energy rare tokens carry the other reward. Standard credibility shrinks toward a precision-blind pool and loses. The CLOSE fix (condition the shrinkage target on precision) corresponds to shrinking toward an energy-conditioned target, which is what b* does. |
| **SPO**, Single-stream PO, arXiv 2509.13232 [OPENED] | Per-prompt Beta tracker: α ← ρα + r, β ← ρβ + (1−r), v̂ = α/(α+β). Equivalent EMA: v̂ ← v̂ + η(r − v̂) with η = 1/(ρ·N_eff + 1). ρ = 2^{−D_KL/D_half}. Advantage A = r − v̂_{−1}(x) (pre-update value). | ρ ∈ [0.875, 0.96]; N₀ = 1/(1−ρ_min) = 8; n₀ = 8 offline samples | Heuristic variance ratio eq (12) GRPO/SPO, ≈ 1.97 at p = 0.1/0.9, G = 8 | A τ-free, predictable baseline (fixed before the sample), hence exactly unbiased: the THM-E1 / H7 "τ-free c" class. Prior art for H11 part 2 (§3). |
| **Bühlmann / Bühlmann–Straub credibility**: Wikipedia "Credibility theory" [OPENED]; SOA/CAS notes [SNIPPET] | z = n/(n + K), K = EPV/VHM (expected process variance over variance of hypothetical means). Bühlmann–Straub: z_i = P_i/(P_i + K) with exposure P_i, assuming process variance ∝ 1/exposure. | — | BLUP / exact credibility for linear posteriors | THM-E11's Z = n/(n+k) is this formula with fixed k. **Heterogeneous variance enters through K_i = σ_i²/τ²**, i.e. k grows with within-node variance. E14's k(h) = k0(1 + c CV_e²) is of this form, with a reward-free stand-in for σ_i². |
| **Efron & Morris 1971**, "Limiting the risk of Bayes and empirical Bayes estimators" [SNIPPET] | Limited translation: use the Bayes / EB estimate, but never move more than D·σ_i from the unbiased estimate | max component risk 1 + D² (in σ² units) | Nearly optimal trade-off between Bayes risk and maximum component risk | **The classical template for the E14 target** (cut the worst-case component excess while keeping most of the gain). A guard that caps \|b − LOO\| by a τ-free multiple of a reward-free scale is the direct E14 analogue (§1.4, conjecture E14-L4). |
| **Xie, Kou & Brown 2012**, JASA 107:1465 [SNIPPET] | SURE-tuned shrinkage for heteroscedastic hierarchical models: θ̂_i = (1 − b_i)Y_i + b_i μ with b_i = σ_i²/(σ_i² + λ). λ and μ are chosen by SURE. Semiparametric version: b_i monotone in σ_i. | — | Asymptotic optimality, robust to non-normality | The per-unit k_i ∝ σ_i² design that E14 imitates. A SURE-chosen k uses the data, which corresponds to E11's data-driven k̂: exact but a worse worst case (1.46x), not shipped. |
| **TreePO**, arXiv 2508.17445 [OPENED, grep only] | Entropy is used only for branching and sampling control (its §"Branching control does not show significant benefit even with higher entropy") | — | — | **No published method uses the policy's entropy or energy dispersion to set how much to trust sibling or tree values.** BPO, ARPO and TreeRL use entropy to choose *where* to branch (lit4 §1.1), and each breaks exchangeability when it uses a sibling's own future. Searches for entropy-weighted trust in tree advantages (§6) found nothing. |

### 1.2 Scout results for E14 (all checked)

1. **Closed form of CV_e for a softmax with free logits** (STOP counts as an action). Let e(z) = \|e_z − π\|² = 1 − 2π_z + p₂, with p₂ = Σπ² and p₃ = Σπ³. Then
   E_π e = 1 − p₂, Var_π e = 4(p₃ − p₂²), **CV_e² = 4(p₃ − p₂²)/(1 − p₂)²**.
   The cost is two reductions over the vocabulary. In a shared-parameter model this is exactly the OTB logit proxy. Max error 3e−15 over 20,000 random softmaxes (`cv_energy_closed_form.py`). Compute 1 − p₂ in binary64 or with compensated sums: it cancels near one-hot.
2. **Identity and a sharper bound.** Let π_e(z) = π_z e_z/E e be the energy-tilted policy. Then:
   - b*(h) − V(h) = E_{π_e}[Q] − E_π[Q] exactly;
   - CV_e² = χ²(π_e ‖ π) exactly;
   - E14's bound \|b* − V\| ≤ σ_Q·CV_e is the Cauchy–Schwarz form of the identity;
   - the Hölder form is reward-free and never vacuous: **\|b* − V\| ≤ TV_e·(max Q − min Q)**, where TV_e = TV(π_e, π) = Σ_z π_z\|π_z − p₂\|/(1 − p₂) ≤ min(1, CV_e/2).
   For K = 2 both bounds are equalities: b* = π₁Q₀ + π₀Q₁ (the two values swapped), and \|b* − V\| = (1 − 2ε)\|Q₁ − Q₀\| at π = (1−ε, ε). Checked to 3e−14 (`tv_energy_tilt.py`). At the K1 adversary node (V = 0.054, b* = 0.803, rewards in [0, 1]) this forces TV_e ≥ 0.749.
3. **Confident nodes make the K1 mechanism generic.** With top probability q and the rest uniform, CV_e² ≈ 1/(1 − q) independent of K:

   | q | 0.5 | 0.7 | 0.9 | 0.99 | 0.999 |
   |---|---|---|---|---|---|
   | CV_e² (K = 2 / 8 / 32000) | 0 / 0.36 / 0.44 | 0.76 / 1.47 / 1.58 | 7.1 / 7.9 / 8.1 | 97 / 98 / 98 | 997 / 998 / 998 |
   | TV_e (K = 8) | 0.30 | 0.56 | 0.85 | 0.98 | 0.998 |

   On peaked, LLM-like policies the energy tilt moves nearly all mass to the rare tokens. So b* tracks the rare tokens' Q while V tracks the dominant token's Q. **The E11-K1 configuration is the default whenever rare and dominant continuations differ in value.** The proposed k = k0(1 + c·CV_e²) then reverts almost every confident node to b_root unless c is of order 1 − q.

### 1.3 Conflicts and constraints for E14

- **Where the guard is evaluated.** The guard must be a function of the step's own prefix z_{g,<t} (or of the node's *start*), plus τ_{−g} and counts. KILL-E11-structural-k shows that a k[v] depending on node token-depth, which is set by where the sample's own future diverges, is biased (2.4e−3). CV_e or TV_e of the policy *at the step's prefix* is predictable and keeps THM-E11.1. CV_e at the node's *end* would not.
- **Self-inclusion.** Any energy-weighted target used inside the credibility rule must be leave-one-out (OBLR-PO eq (42) form), not OTB eq (8) / VCPO eq (7) form.
- **Value MSE versus gradient MSE.** The published shrinkage results optimise value MSE (JS baseline Thm 1, Bühlmann). THM-E11 Cor E11.3 is the gradient-MSE criterion. Do not import λ* = v/(s+v) as a gradient-optimal constant.
- **No conflict with BPO, TreeRL or TreePO.** They use entropy to decide where to branch, not how much to trust.

### 1.4 Exact testable conjectures (E14)

- **E14-L1 (checked).** CV_e² = 4(p₃ − p₂²)/(1−p₂)² and TV_e = Σπ\|π − p₂\|/(1−p₂). b* − V = E_{π_e}Q − E_π Q, with equality in the TV bound at K = 2.
- **E14-L2 (peaked-world failure of the CV² guard).** Take an E9 world with temperature-sharpened logits (q_max ≥ 0.9 at ≥ 80 % of branching histories), G ∈ {8, 16}. Then no (k0, c) in the family k = k0(1 + c·CV_e²) achieves both a ≥ 20 % cut of the exact adversarial worst-case excess and ≥ 90 % retention of the early-decided gain. Test: grid k0 ∈ {1, 2, 4}, c ∈ {0.01, …, 4} against the THM-E11 closed form.
- **E14-L3 (bounded TV guard).** k(h) = k0(1 + c·TV_e(h)²), with the factor bounded by 1 + c and c ∈ [4, 16], meets both E14 targets in the logit-scale-1 E9 world, and loses less early gain than the CV² guard on the peaked world of L2. It inherits exact unbiasedness (THM-E11.1) when evaluated at the step's prefix.
- **E14-L4 (limited-translation guard, Efron–Morris analogue).** b_guard = LOO + clip(b_cred − LOO, ±D·TV_e·R_range), where R_range is a τ-free reward range (for example [0, 1] for binary success) and D ∈ {0.5, 1}. It is exactly unbiased. Its per-history worst-case excess is bounded uniformly in G, unlike every finite k (kill E11-K1 grows with G). Prediction: the excess bound is flat in G ∈ {4, 8, 16, 32}.

---

## 2. F6: certified matrix-free extrapolation bounds for normalised loops

### 2.1 Per-claim table

| Source | Published formula | Constants | What is proven there | Relation to THM-F1 / THM-B5 / kills |
|---|---|---|---|---|
| **Kuczyński & Woźniakowski 1992**, SIMAX 13:1094, restated in **Urschel**, arXiv 2003.09362 [OPENED: Urschel] | Eq (4): sup_A E[(λ₁ − θ_m)/λ₁] ≤ 0.103·ln²(n(m−1)⁴)/(m−1)² for n ≥ 8, m ≥ 4. **Eq (5)**: sup_A P_{b~U(S^{n−1})}[(λ₁ − θ_m)/λ₁ > ε] ≤ 1.648√n·e^{−√ε(2m−1)}. | 0.103, 1.648 | Probabilistic, uniform over all SPD matrices of size n | **Rule for F6:** run Lanczos on MᵀM (1 JVP + 1 VJP per step) and report σ₁² ≤ θ_m/(1−ε). This fails with probability ≤ δ if m ≥ ⌈(ln(1.648√d/δ)/√ε + 1)/2⌉ (table in §2.2). The certificate is probabilistic over the start vector. A deterministic matrix-free certificate with fewer than d products is impossible, because an adversary can hide the top direction [SCOUT, standard]. |
| **Urschel Thm 3.1** [OPENED] | For m = o(ln n): max_A P[(λ₁ − θ_m)/(λ₁ − λ_n) ≥ 1 − o(1)] ≥ 1 − o(1/n). For m = Θ(ln n): the error is ≥ 0.015 ln²n/(m² ln² ln n) w.p. 1 − o(1/n). For m = o(n^{1/2} ln^{−1/2} n): the error is ≥ 1.08/m². Upper bound: E[err^p]^{1/p} ≤ 0.068·ln²(n(m−1)^{8p})/(m−1)². | 0.015, 1.08, 0.068 | Nearly matching lower and upper bounds | **Settles the linear part of F1-A.3.** No O(1)-product Krylov surrogate gives a relative norm estimate uniformly in d. A certificate needs Θ(ln d/√ε) products. General adaptive randomized matvec lower bounds: Simchowitz–El Alaoui–Recht STOC 2018 and Braverman–Hazan–Simchowitz–Woodworth 2020 [SNIPPET]. |
| **Kireeva & Tropp**, arXiv 2402.17873 [OPENED] | Randomized power method: E err(ξ_t) ≤ √(2n)(λ₂/λ₁)^t (Thm 3.3). No gap: E err ≤ (1 + log√(2n) + log t)/t (Thm 3.5); burn-in of about log√(2n) steps. | — | Expectation bounds | The power method needs about 1/ε steps against Lanczos's 1/√ε. Prefer Lanczos for F6. |
| **Halko–Martinsson–Tropp 2011**, arXiv 0909.4061, Lemma 4.1 [OPENED] | ‖B‖ ≤ α√(2/π)·max_{i≤r}‖Bω_i‖ except with probability α^{−r} | α = 10: factor 7.98 | — | **Useless for a contraction margin.** ‖Bω‖ ≈ ‖B‖_F overshoots ‖B‖₂ by up to √d (cf. THM-B5's Frobenius discussion). |
| **Mitchell**, arXiv 2002.00080, eq (1.5) [OPENED] (Berger 1965, Pearcy 1966) | ½‖A‖ ≤ w(A) ≤ ‖A‖; w(A^k) ≤ w(A)^k, hence **‖A^k‖ ≤ 2w(A)^k** | 2 | classical | w(M) < 1 certifies sup_k‖M^k‖ ≤ 2 and ρ(M) ≤ w(M). It is weaker than ‖M‖ < 1, so it certifies more blocks. w(M) = max_θ λ_max(Herm(e^{iθ}M)) is matrix-free (Lanczos on the Hermitian part) but needs a θ grid. In F1's shear example (‖M^k‖ = 10.02 at ρ = ½), w(M) > 1. Crouzeix's (1+√2) bound [SNIPPET, memory] extends this to polynomials in M. |
| **Singla & Feizi**, ICML 2020, arXiv 2006.00731 [OPENED] | Thm 3 (two layers): N ⪯ ∇²(z_y − z_t) ⪯ P. **Thm 4**: ‖∇²z_i‖ ≤ h·Σ_I (r^{(I)})²·max_j S^{(L,I)}_{ij}, with r^{(1)} = ‖W¹‖, r^{(I)} = g‖W^{(I)}‖r^{(I−1)}, S from \|W\|. App F.3 (tanh): **h = 0.76981, g = 1**. Sigmoid: h = 0.09623, g = 0.25. | 4/(3√3) = 0.769800 | Global curvature bounds; regularising them lowers curvature at little accuracy cost | This supplies the Lipschitz constant of DF that A5.3 is missing (GAP 2). The vector-valued refinement is in §2.2. |
| **LipSDP**, Fazlyab et al. 2019, arXiv 1906.04893 [OPENED] | Eq (10): one layer, slope-restricted on [α, β]: M(ρ,T) = [[−2αβW⁰ᵀTW⁰ − ρI, (α+β)W⁰ᵀT], [(α+β)TW⁰, −2T + W¹ᵀW¹]] ⪯ 0 ⇒ Lip ≤ √ρ. Variants: Neuron (n+1 variables), Layer (ℓ+1 variables). | tanh: α = 0, β = 1 | SDP certificate for Lip(f) | Bounds Lip(F), i.e. the m and Λ side, **not** Lip(DF). Not a substitute for the curvature constant L. |
| **Virmaux & Scaman 2018**, arXiv 1805.10965 [OPENED, intro] | Computing the exact Lipschitz constant is NP-hard; AutoLip (product of norms) and SeqLip are upper bounds | — | NP-hardness | Supports using cheap explicit bounds (norm products, the 2→∞ refinement) rather than exact constants inside a runtime certificate. |
| **"Exact attention sensitivity"**, arXiv 2602.18849 [OPENED] | Lemma 3.3: ‖LN(x)‖_rms ≤ ‖γ‖_∞ + ‖β‖_∞. Lip(LN) ≤ ‖γ‖_∞/√ε_floor (App A). J_LN(y)·1 = 0 ("projection-like"). Post-LN gradients pass through J_LN at every layer. | — | Thms 5.4–5.5: pre-LN versus post-LN gradient paths | A pure RMS/LN without a floor is not globally Lipschitz. A5.3 on the post-norm map needs a lower bound on \|u + F(u)\| on the cap; §2.2 gives the D²Π constant. |
| **monDEQ**, Winston–Kolter 2020, arXiv 2006.08591 [OPENED] | W = (1 − m)I − AᵀA + B − Bᵀ ⇒ I − W ⪰ mI ⇒ unique equilibrium, operator-splitting convergence | — | Thm 1 | A well-posedness *parameterisation*, not an a-posteriori certificate. |
| **LBEN**, Revay–Wang–Manchester 2020, arXiv 2010.01732 [OPENED] | Condition 1: 2Λ − ΛW − WᵀΛ ≻ 0, with Λ diagonal positive. Condition 2 (Lipschitz γ): 2Λ − ΛW − WᵀΛ − (1/γ)W_oᵀW_o − (1/γ)ΛUUᵀΛ ≻ 0. | — | Existence, uniqueness, Lipschitz bound γ | Same remark: an LMI on the weights, with no matrix-free and no a-posteriori variant. |
| **Certified DEQ continuation**, arXiv 2609.16485 [ABSTRACT] | "rational local tests" and "tube-radius certificates" for tanh DEQs; bit complexity poly(L + b) | — | — | **The only Kantorovich/continuation-style a-posteriori DEQ certificate found.** It is a symbolic/rational framework, not an O(d)-cost runtime check. No conflict with A5.3. |
| **"Spectral margins and memory routing in looped transformers"**, arXiv 2607.10681 [ABSTRACT] | Pre-LN looped block with a scalar carry: "a perturbation can grow in a single iteration even at a locally stable fixed point"; the spectral margin narrows as the carry approaches 1 | d ≤ 32 | empirical | Corroborates THM-F1 S2: finite-depth gain ‖M^k‖ > 1 while ρ(M) < 1. |
| **"Learning to extrapolate in depth with looped transformers"**, arXiv 2610.14456 [ABSTRACT] | Finite extrapolation window with explicit endpoints; certified depth gain exponential in (training depth − training hardness) | — | for graph connectivity | Consistent with KILL-F1 (terminal-only supervision): too many loops eventually hurt. |
| **Anil et al., path independence**, arXiv 2211.09961 [OPENED, intro] | Path independence (same limit regardless of initialisation) predicts upward generalisation; interventions promoting it help | — | empirical | A global-attractivity notion. A5.3 is the local, certified version. |
| **Geiping et al., recurrent depth**, arXiv 2502.05171 [OPENED] | Training depth r ~ log-normal Poisson (mean r̄ = 32, σ = ½). Truncated BPTT k = 8. Random initial latent state. Zero-shot exit when KL between successive steps < 5e−4. | r̄ = 32, k = 8, 5e−4 | empirical (3.5B) | The heavy-tailed depth sampling is an implicit multi-depth weighting (cf. THM-F1 Part B weights). The KL exit is an uncertified version of A5.3's residual test. |

### 2.2 Scout results for F6 (all checked in `f6_matvec_budget_and_curvature.py`)

**Lanczos budget m\*** for P[σ₁(M)² > θ_m/(1−ε)] ≤ δ. Each step costs 1 JVP + 1 VJP.

| d | ε = 0.10, δ = 1e−3 | 0.05, 1e−3 | 0.01, 1e−3 | 0.05, 1e−6 | 0.01, 1e−6 |
|---|---|---|---|---|---|
| 1024 | 18 | 25 | 55 | 41 | 90 |
| 2048 | 19 | 26 | 57 | 42 | 92 |
| 4096 | 19 | 27 | 59 | 42 | 93 |
| 8192 | 20 | 28 | 61 | 43 | 95 |
| 16384 | 20 | 28 | 62 | 44 | 97 |
| 32768 | 21 | 29 | 64 | 45 | 99 |

- The bound is vacuous below m = 10 (d = 1024) and m = 14 (d = 32768) at ε = 0.05.
- Monte Carlo at n = 1024 with an isolated top eigenvalue and the bulk uniform on [0, ½]:
  - m = 3: median relative error 0.484 and P[err > 0.05] = 1.000;
  - m = 6: P = 0.025;
  - m = 10 and m = 20: P = 0.
- So a 3-product estimate under-reports ‖M‖² by about half and would certify a non-existent contraction.

**Curvature constants for L in A5.3:**
- sup\|tanh''\| = 4/(3√3) = 0.769800.
- For F(u) = W₂ tanh(W₁u): **‖DF(u) − DF(v)‖₂ ≤ h‖W₂‖₂‖W₁‖₂‖W₁‖_{2→∞}\|u − v\|**, where ‖W₁‖_{2→∞} is the max row norm. Never violated in 4,000 samples; worst sampled ratio/bound 0.38–0.47. It is 2.8x tighter than the naive h‖W₂‖‖W₁‖² for a Gaussian 4096×1024 W₁ (‖W₁‖₂ = 2.99, max row norm 1.07).
- For N(y) = y/\|y\|: sup_{\|h\|=1}\|D²N(y)[h,h]\| = sup_h‖D²N(y)[h,·]‖_op = (2/√3)/\|y\|². Hence **Lip(DΠ) ≤ (2/√3)√d/ρ_min²** along segments outside \|y\| ≥ ρ_min, for Π = √d·N.

### 2.3 Conflicts for F6

- THM-F1 §10 GAP 2 asks for a "rigorous" matrix-free bound. The only matrix-free bounds in the literature are **probabilistic over the start vector**. F6 should state its certificate as "with probability ≥ 1 − δ" and ship m\* from the table. A deterministic statement needs either d products or a structural bound such as the THM-B5 Gram-squaring ladder (which uses explicit matrices, not JVPs).
- F1-A.3 as stated ("no O(1)-product surrogate certifies extrapolation without a Lipschitz bound") is too weak. By Urschel Thm 3.1, **no O(1)-product surrogate certifies even the linear part ρ(M) or ‖M‖**, with or without a Lipschitz bound. The Lipschitz bound is needed in addition, for the nonlinear neighbourhood.
- No conflict with KILL-F1-terminal-only, KILL-F1-prenorm-disk or the multi-depth kill. The looped-transformer abstracts above are consistent with them.

### 2.4 Exact testable conjectures (F6)

- **F6-L1 (checked).** The m\* table above. With m = 3, P[err > 0.05] = 1 on the isolated-top spectrum at n = 1024.
- **F6-L2 (checked).** Lip(DF) ≤ (4/(3√3))‖W₂‖₂‖W₁‖₂‖W₁‖_{2→∞}, and Lip(DΠ) ≤ (2/√3)√d/ρ_min².
- **F6-L3.** On THM-F1's tanh test blocks (Table T2.1 family) with ρ(M) ≤ 0.8, the numerical-radius certificate w(M) < 1 (hence sup_k‖M^k‖ ≤ 2) succeeds on strictly more seeds than ‖M‖₂ < 1. Its matrix-free cost is at most N_θ·m\* JVP+VJP pairs, with N_θ ≤ 16 grid angles plus a Lipschitz-in-θ margin ‖M‖·Δθ.
- **F6-L4 (cost).** A full A5.3 certificate (m from Lanczos on MᵀM at ε = 0.05, δ = 1e−3, and L from F6-L2) costs 25–29 JVP+VJP pairs at d = 1024–32768. That is 2m block-Jacobian products plus O(m²d) Lanczos bookkeeping. The cost is independent of P_train, and it is run once per checkpoint, not per step.

---

## 3. H11: certified fast exact decisions, per-context shift tables, stochastic-rounded store

### 3.1 Per-claim table

| Source | Published formula | Constants / rates | What is proven there | Relation to THM-H7 / kills |
|---|---|---|---|---|
| **Shewchuk**, DCG 18 (1997); predicates paper (1996) and `predicates.c` [OPENED] | Stage A: evaluate the determinant in binary64 and accept the sign if \|det\| > errboundA·Σ\|terms\|. Stages B and C reuse partial expansions; stage D is exact. | ε = 2^−53. ccwerrboundA = (3 + 16ε)ε; o3d (7 + 56ε)ε; icc (10 + 96ε)ε; isp (16 + 224ε)ε. Stage-C constants: (9 + 64ε)ε², (26 + 288ε)ε², (44 + 576ε)ε², (71 + 1408ε)ε². | Correct sign for all double inputs (round-to-nearest, no extended registers). **Measured:** orient2d approx 0.15 µs, adaptive A 0.28 µs, exact 6.6–8.4 µs. End-to-end overhead +8 % (random 2D), up to +30 % (nasty 2D), +35 % (random 3D). 2D Delaunay of 1e6 points: on uniform inputs every call resolves at stage A; on degenerate (tilted-grid / cocircular) sets about 1.3 % (orient2d) and 1.3–2.5 % (incircle) of calls reach stage B, about 120 reach C, and 3–4 reach exact. | **The template for H11 part 1:** binary64 CI statistic, the FP_E5 Thm 3.5 band as errbound, exact rationals as stage D. The measured cost ratios (A/approx 1.9x, exact/approx 44–56x) frame the ≤ 1.15x target: it is reachable only if the band test is fused into the existing pass. Column assignment of the stage counts is ambiguous in my PDF extraction. |
| **Bartels, Fisikopoulos & Weiser**, arXiv 2208.00497 (BIT 2023) [OPENED] | Rules: x ± y gives (ε, \|x ± y\|). (x∘y)·(z∘w) gives (3ε − (φ − 14)ε², ·) with φ = 2⌊(−1 + √(4ε^{−1} + 45))/4⌋. Sum: ((1+ε)max(a₁, a₂) + ε, m₁ ⊕ m₂). Product: ((1+ε)(a₁ + a₂ + a₁a₂) + ε, m₁ ⊙ m₂). **Thm 16**: with a₃ > max(a₁, a₂)/(1−ε) and a₄ ≥ a₃(1+ε)², sign(p̃) is valid iff \|p̃\| > a₄(m₁ ⊕ m₂). The underflow-safe variant adds u_S. | First-stage failures on a degenerate grid: 49,375 / 4,121,216 (1.2 %) for orient2d and 1,112,461 / 8,455,667 (13 %) for incircle. Zero true signs always fail. | Valid semi-static filters for any polynomial predicate, single-branch | A mechanical recipe for the error band of N² − z²·m·var once it is written as a polynomial in per-context sums. **Exact ties always fail the filter**, so a zero-filter or direct exact route is needed. |
| **Devillers & Preparata**, arXiv cs/9907029 [OPENED] | P(\|det\| ≤ V) = Θ(V) for the which-side predicate on random inputs in the unit ball or cube. Insphere: Θ(V^{2/3}) (1D), O(V^{1/2}) (2D), O(V^{1/2} ln(1/V)) (higher). | Filter thresholds ε_δ = 13, 76, 3672, 27304, 226624·2^−b for δ = 3, 4, 6, 7, 8 | Failure probability of a filter equals the probability mass of the decision statistic in the band | **Fallback-rate law for H11:** fraction ≈ P(D = 0 exactly) + 2E·f_D(0) for a statistic with continuous density near 0 (conjecture H11-L1). |
| **Ogita, Rump & Oishi**, SISC 26:1955 (2005) [OPENED] | **Sum2** (Prop 4.5): \|res − s\| ≤ eps\|s\| + γ²_{n−1}Σ\|p_i\|, 7(n−1) flops. Cor 4.7 computable bound: err = eps\|res\| + (β + (2eps²\|res\| + 3eta)), β = (2n·eps/(1 − 2n·eps))·Σ_{i<n}\|q_i\|. **Dot2** (Prop 5.5): \|res − xᵀy\| ≤ eps\|xᵀy\| + γ²_n\|xᵀ\|\|y\| (+5n·eta with underflow), 25n − 7 flops, or 6n − 3 with TwoSum-ADD3/FMA. Cor 5.7: relative error ≤ eps + ½γ²_n·cond. | — | Valid with underflow; branch-free loops | Shrinks the H11 band from about γ_n S to about eps\|s\| + γ²_n S. By the rate law the ambiguous fraction drops by about n·u. Per-context sums over G ≤ 64 make the 3–12x flop cost negligible next to the score pass. |
| **El Arar, Fasi, Mikaitis & Filip**, limited-precision SR, arXiv 2408.03069 [OPENED] | SR_{p,r}(x) rounds up with probability q_r(x) = (fl_{p+r}(x) − ⌊x⌋_p)/ulp_p(x), where fl_{p+r} is truncation to p + r bits. **Eq (7)**: E[SR_{p,r}(x)] = fl_{p+r}(x), bias β = (fl_{p+r}(x) − x)/x with \|β\| ≤ u_{p+r} = 2^{1−p−r}. Mean independence fails (Lemma 3). Summation and inner-product bias bounds (Thms 1–2, 5). | — | Bias and probabilistic bounds that recover SR_p as r → ∞ | **Conflict with H11 part 3 as worded.** A 16-bit SR to (1,8,7) applied to a binary64 advantage is SR_{8,16}, so E = fl_24(x) ≠ x: biased toward zero by up to 2^−23 relative (§3.2). Exact unbiasedness holds only for binary32 inputs, or with a two-stage SR. |
| **Fitzgibbon & Felix**, "On SR with few random bits", arXiv 2504.20634 (ARITH 2025) [OPENED] | SRFF: round up iff δ̃ + n·2^−N ≥ 1 gives average bias **−2^{−(N+1)}** ulp. SRF: δ̃ + (n + ½)·2^−N ≥ 1 is unbiased on average for infinite-precision inputs. Finite-precision inputs leave a residual bias, removed by SRC. | measured bias −0.124 ≈ −2^−3 (N = 2); −0.046875 (SRFF, finite inputs) | Analytic biases | If any H11 store uses fewer random bits than dropped bits, use the SRF/SRC form, not plain add-and-truncate. |
| **Connolly, Higham & Mary**, SISC 2021 (MIMS eprint 2763) [ABSTRACT] | SR errors are mean-independent with zero mean, so a √n·u backward-error bound holds unconditionally with a stated probability (Azuma–Hoeffding) | — | Theorem in paper (not read) | Justifies the √N rate of SR noise in accumulated advantages. |
| **El Arar, Sohier, de Oliveira Castro & Petit**, arXiv 2207.10321 [OPENED] | Inner product under SR: V(ŷ) ≤ y²K₁²γ_n(u²), with γ_n(u²) = (1 + u²)^n − 1 ≈ nu² and K₁ = Σ\|a_ib_i\|/\|Σa_ib_i\|. Chebyshev: \|ŷ − y\|/\|y\| ≤ K₁√(γ_n(u²)/λ) w.p. ≥ 1 − λ. | — | Variance bound and comparison with the Azuma–Hoeffding forms | Use this to size H11's SR noise. |
| **SPO tracker** (see §1.1) [OPENED] | v̂ ← v̂ + η(r − v̂), η = 1/(ρN_eff + 1), ρ = 2^{−D_KL/D_half} ∈ [0.875, 0.96]; A = r − v̂_{−1} | N₀ = 8, n₀ = 8 | — | **Published per-context prior table** for H11 part 2. It is predictable (pre-update), hence exactly unbiased. Consistent with THM-H7's finding that a batch-dependent c is biased. |
| Brönnimann et al. 1998 (interval dynamic filters); Devillers & Pion 2003 (static, semi-static and translation filters); Teillaud CGAL slides (filter failure probability ≈ 1e−15 for orient2d, ≈ 1e−11 for incircle on uniform data, citing Devillers–Preparata) [SNIPPET] | Filter cascades: static, then semi-static, then interval, then exact | — | — | Same pattern. A translation filter (shift inputs first) is the geometric twin of THM-H7's shift. |

### 3.2 Scout results for H11 (`h11_sr_store_bias.py`, checked)

| Store | E[store(x)] − x | Checked |
|---|---|---|
| 16-bit add-and-truncate SR on a **binary32** input | 0 exactly | all 2^16 noise values, 200 inputs (matches KILL-H10-1 for \|x\| ≤ 0x7F7F0000) |
| RN to binary32, then 16-bit SR (binary64 input) | RN32(x) − x: ≤ 2^−24 relative, mean ≈ 3e−10 | 20,000 inputs |
| 16-bit SR straight from **binary64** (SR_{8,16}) | fl_24(x) − x: **one-signed toward zero**, ≤ 2^−23 relative, mean −4.3e−8 relative | 20,000 inputs, 100 % toward zero |
| Two-stage SR: binary64 to binary32 with 29 random bits, then 16 bits | 0 exactly (tower rule) | analytic |

- SR MSE is δ(1−δ)·ulp² against RN's min(δ, 1−δ)²·ulp². Averaged over δ this is **2.00x** the RN MSE.
- The one-signed SR_{8,16} bias does not average out, but it stays below SR noise up to N ≈ 1.4e9 summed values (bias/noise = 0.005 at N = 32768).
- Conclusion: "exactly unbiased" needs the two-stage SR or binary32 inputs. "Strictly tighter (1,8,7) error" cannot come from SR. It must come from the per-context shift (part 2).

### 3.3 Conflicts for H11

- **H11 part 3 wording.** "SR of the final store makes the whole (1,8,7) pipeline exactly unbiased" holds only under all of the following:
  - the store input is binary32 with the full 16 dropped bits randomised, or the store is a two-stage SR;
  - non-finite and top-of-range values are masked (KILL-H10-1: values above 0x7F7F0000 round to +inf with positive probability; NaN becomes ±0);
  - the noise comes from a full-avalanche mixer with non-overlapping key fields (KILL-H10-2);
  - global ids are used if bitwise reshard invariance is claimed (KILL-H10-3).
- **Decisions before SR.** Every hard decision (clip, gate, CI guard) must be taken on RN-stored or exact values before the SR store. Under SR no threshold is exact (lit4 check).
- **SR inside nonlinear maps.** An SR-stored value fed into a nonlinear map (exp of log-ratios, a softplus gate) picks up a second-order Jensen bias that adds coherently (KILL-G1-P2). The final advantage store is linear, so this does not apply there.
- **RN bias versus SR noise.** KILL-I3-3 (RN coherent bias on repeated values never averages out) is the regime where SR pays: constant-reward contexts, where every sample in a group stores the same value. SR wins once the group size exceeds about (RN bias/SR sd)^{−2}.
- **Exact ties.** The filter will fail on every exact tie (Bartels et al. Table 2). KILL-H7-ews-shift-ties shows exact ties occur on lattice rewards with integer energies, so the fast path must route D̂ = 0 (and \|D̂\| ≤ band) to exact rationals. A fixed "band only" fast path would miss nothing, but the ambiguous fraction is set by ties, not by the band.

### 3.4 Exact testable conjectures (H11)

- **H11-L1 (fallback rate).** For the CI guard D = N² − z²·m·var evaluated in binary64 with the FP_E5 Thm 3.5 band E, the fraction of contexts routed to exact rationals is P(D = 0) + 2E·f_D(0) + o(E).
  - Continuous-reward worlds at N = 32768: below 1e−6, with wall time ≤ 1.05x the binary64 EWS.
  - Lattice-reward worlds (rewards in {0.25, 1.25}, integer energies): the rate equals P(exact tie) to within a factor 1 + O(E·f_D(0)/P(tie)).
- **H11-L2 (Dot2 band).** Replacing the binary64 per-context sums with Sum2/Dot2 (Ogita–Rump–Oishi) shrinks E by at least G·u/2 relative, and reduces the continuous-world fallback rate by the same factor, at ≤ 1.02x total cost (G ≤ 64).
- **H11-L3 (SR store, checked).** E[SR_{8,16}(x)] = fl_24(x) for binary64 x (one-signed bias). Two-stage SR (29 + 16 bits) has an exact mean. Mean SR MSE = 2x RN MSE. Exact-enumeration test on a toy format: binary64 to a 12-bit intermediate to a 4-bit store.
- **H11-L4 (per-context prior).** With a τ-free per-context table c_x (SPO tracker, pre-update value), THM-H7's bound ‖Â − A‖ ≤ K(ρ)‖A‖ applies unchanged. Here K(ρ) = u_s + (1 + u_s)[(1 + u_s)(ι + γ'(1 + ι))√(1 + ρ²) + u_s√(G_min^−2 + ρ²)] (THM-H7 line 237), and ρ is the centring defect of c_x against the context means. On H7's heterogeneous world, H7 measured ρ = 0.53 and e7 error 2.6e−3 with a per-context prior, against ρ = 214 and error 0.47 with a global c. Prediction: an SPO tracker with N_eff ≥ 8 reaches ρ ≤ 1/√(N_eff·G) + drift, so the e7 error is ≤ K(1)‖A‖ (between 2u_s and 3u_s for G_min ≥ 8) once the tracker has seen 8 past groups of the context.

---

## 4. Consolidated conflicts with THM-E11 / THM-F1 / THM-H7 and the kills

1. **E14 / THM-E11.**
   - OTB eq (8) and VCPO eq (7) are self-inclusive energy-weighted baselines, hence biased. Use only the OBLR-PO eq (42) LOO form.
   - Published shrinkage constants (JS λ*, Bühlmann K) are value-MSE optimal, which by Cor E11.3 / K1 is not gradient-MSE optimal.
   - The guard must be evaluated at the step's prefix (KILL-E11-structural-k).
   - CV_e² ≈ 1/(1 − q) makes the CV² guard degenerate on confident nodes; TV_e is the bounded reward-free alternative.
2. **F6 / THM-F1.**
   - "Rigorous matrix-free bound" is impossible deterministically with fewer than d products. Published bounds are probabilistic (KW 1.648√n·e^{−√ε(2m−1)}).
   - F1-A.3 strengthens: by Urschel Thm 3.1, O(1) products fail even for the linear part.
   - The curvature constants close A5.3's missing L: 0.769800 for tanh, (2/√3)/\|y\|² for the normaliser, plus the 2→∞ refinement.
3. **H11 / THM-H7.**
   - 16-bit SR from binary64 is biased (fl_24). Exact unbiasedness needs binary32 input or two-stage SR, plus the KILL-H10-1/2/3 preconditions.
   - SR doubles the average MSE, so the "strictly tighter" target must come from the per-context shift (SPO-style tracker, which is published prior art).
   - The filtered CI guard must route exact ties to the exact path.

## 5. Scout checks (`scratch/coord-3/wave5/lit/checks/`; run with `python3 -I <file>`; all exit 0)

| Script | What it checks | Runtime |
|---|---|---|
| `cv_energy_closed_form.py` | CV_e² closed form (max error 3e−15). The bound \|b* − V\| ≤ σ_Q·CV_e. The K = 2 swap formula and equality. The CV² table on peaked policies. | < 2 s |
| `tv_energy_tilt.py` | CV_e² = χ²(π_e‖π). The TV_e closed form (3e−14; mpmath on near-one-hot cases). The TV bound and its K = 2 tightness. The TV versus CV/2 table. | about 3 s |
| `f6_matvec_budget_and_curvature.py` | The KW m\* table. Monte Carlo of Lanczos failure (m = 3 versus m\*). sup\|tanh''\|. D²N constant 2/√3. Jacobian-Lipschitz bound sampling and the 2→∞ gain. | about 60 s |
| `h11_sr_store_bias.py` | Exact mean of 16-bit SR on binary32. Bias of RN32-then-SR. One-signed SR_{8,16} bias. SR/RN MSE ratio 2. | < 5 s |

## 6. Sources

### Opened this session (HTML or PDF text read; cache `scratch/coord-3/wave5/lit/dl/`)
- OBLR-PO, arXiv 2511.23310 v2 — https://arxiv.org/html/2511.23310v2 (`oblr.txt`)
- Optimal Token Baseline, arXiv 2602.07078 — https://arxiv.org/html/2602.07078v1 (`otb.txt`)
- Shrinkage (James–Stein) baselines for RLVR, arXiv 2511.03710 v2 — https://arxiv.org/html/2511.03710v2 (`shrinkbl.txt`)
- VCPO / Stable Asynchrony, arXiv 2602.17616 — https://arxiv.org/html/2602.17616 (`stableasync.txt`)
- SPO, Single-stream Policy Optimization, arXiv 2509.13232 v2 — https://arxiv.org/html/2509.13232v2 (`spo.txt`)
- J. Chen, Empirical Bayes when estimation precision predicts parameters, arXiv 2212.14444 v6 — https://arxiv.org/html/2212.14444v6 (`chen_eb.txt`)
- Wikipedia, Credibility theory — https://en.wikipedia.org/wiki/Credibility_theory (`wiki_cred.txt`; the formula is rendered as an image, standard form quoted)
- TreePO, arXiv 2508.17445 — https://arxiv.org/html/2508.17445v1 (`treepo.txt`; entropy usage grep only)
- Kireeva & Tropp, Randomized matrix computations: themes and variations, arXiv 2402.17873 — https://arxiv.org/html/2402.17873 (`kireeva_tropp.txt`)
- Urschel, Uniform error estimates for the Lanczos method, arXiv 2003.09362 — https://ar5iv.labs.arxiv.org/html/2003.09362 (`urschel.txt`)
- Halko, Martinsson & Tropp, Finding structure with randomness, arXiv 0909.4061 — https://ar5iv.labs.arxiv.org/html/0909.4061 (`hmt.txt`)
- Tropp, Randomized block Krylov methods, arXiv 2110.00649 — https://ar5iv.labs.arxiv.org/html/2110.00649 (`tropp_bk.txt`; KW attribution only)
- Mitchell, Convergence rate analysis … numerical radius, arXiv 2002.00080 — https://ar5iv.labs.arxiv.org/html/2002.00080 (`numrad.txt`)
- Singla & Feizi, Second-order provable defenses, arXiv 2006.00731 — https://ar5iv.labs.arxiv.org/html/2006.00731 (`singla.txt`)
- Fazlyab et al., LipSDP, arXiv 1906.04893 — https://ar5iv.labs.arxiv.org/html/1906.04893 (`lipsdp.txt`)
- Virmaux & Scaman, Lipschitz regularity of deep networks, arXiv 1805.10965 — https://ar5iv.labs.arxiv.org/html/1805.10965 (`virmaux.txt`; abstract and intro)
- Exact attention sensitivity and the geometry of transformer stability, arXiv 2602.18849 — https://arxiv.org/html/2602.18849v1 (`attnsens.txt`)
- Winston & Kolter, Monotone operator equilibrium networks, arXiv 2006.08591 — https://ar5iv.labs.arxiv.org/html/2006.08591 (`mondeq.txt`)
- Revay, Wang & Manchester, Lipschitz bounded equilibrium networks, arXiv 2010.01732 — https://ar5iv.labs.arxiv.org/html/2010.01732 (`lben.txt`)
- Anil et al., Path independent equilibrium models, arXiv 2211.09961 — https://ar5iv.labs.arxiv.org/html/2211.09961 (`pathindep.txt`; intro)
- Geiping et al., Scaling test-time compute with latent reasoning (recurrent depth), arXiv 2502.05171 — https://arxiv.org/html/2502.05171 (`geiping.txt`)
- Shewchuk, Robust adaptive floating-point geometric predicates (1996) — https://www.wias-berlin.de/people/si/course/files/Shewchuk96-predicates.pdf (`shewchuk96_clean.txt`); `predicates.c` — https://www.cs.cmu.edu/afs/cs/project/quake/public/code/predicates.c (`predicates_c.txt`, read as data, not compiled); project page — https://www.cs.cmu.edu/~quake/robust.html
- Ogita, Rump & Oishi, Accurate sum and dot product, SISC 2005 — https://www.tuhh.de/ti3/paper/rump/OgRuOi05.pdf (`oro05_clean.txt`)
- Bartels, Fisikopoulos & Weiser, Fast floating-point filters for robust predicates, arXiv 2208.00497 — https://ar5iv.labs.arxiv.org/html/2208.00497 (`fastfilters.txt`)
- Devillers & Preparata, A probabilistic analysis of the power of arithmetic filters, arXiv cs/9907029 — https://ar5iv.labs.arxiv.org/html/cs/9907029 (`devprep.txt`)
- El Arar, Fasi, Mikaitis & Filip, Probabilistic error analysis of limited-precision SR, arXiv 2408.03069 — https://arxiv.org/html/2408.03069 (`sr_limited.txt`)
- Fitzgibbon & Felix, On stochastic rounding with few random bits, arXiv 2504.20634 — https://arxiv.org/html/2504.20634v1 (`sr_fewbits.txt`)
- El Arar, Sohier, de Oliveira Castro & Petit, SR variance and probabilistic bounds, arXiv 2207.10321 — https://ar5iv.labs.arxiv.org/html/2207.10321 (`elarar_var.txt`)

### Abstract page only
- BPO, arXiv 2607.14171 — https://arxiv.org/abs/2607.14171 (opened in full by lit4)
- Spectral margins and memory routing in looped transformers, arXiv 2607.10681 — https://arxiv.org/abs/2607.10681
- A mechanistic analysis of looped reasoning language models, arXiv 2604.11791 — https://arxiv.org/abs/2604.11791
- Learning to extrapolate in depth with looped transformers, arXiv 2610.14456 — https://arxiv.org/abs/2610.14456
- Certified inference and training for DEQs (continuation framework), arXiv 2609.16485 — https://arxiv.org/abs/2609.16485
- Connolly, Higham & Mary, Stochastic rounding and its probabilistic backward error analysis (MIMS eprint 2763) — https://eprints.maths.manchester.ac.uk/2763

### Snippet-only / unverified (not opened)
- Kuczyński & Woźniakowski, SIMAX 13 (1992) 1094–1122. Original not accessible (bot wall); constants quoted via Urschel.
- Simchowitz, El Alaoui & Recht, STOC 2018 (PCA query lower bounds); Braverman, Hazan, Simchowitz & Woodworth, arXiv 1911.02212.
- Efron & Morris 1971, Limiting the risk of Bayes and empirical Bayes estimators I/II (limited translation; max component risk 1 + D²).
- Xie, Kou & Brown 2012, SURE estimates for a heteroscedastic hierarchical model, JASA 107:1465–1479.
- Bühlmann–Straub specifics (CAS / SOA study notes): z = P/(P + K), process variance ∝ 1/exposure.
- Greensmith, Bartlett & Baxter 2004; Weaver & Tao (optimal baseline): cited secondhand by OTB / VCPO / OBLR-PO.
- Crouzeix (1+√2) numerical-range bound: from memory.
- Devillers & Pion 2003 (static, semi-static and translation filters); Brönnimann et al. 1998 (interval dynamic filters); Teillaud CGAL robustness slides (failure probabilities).
- SPO++, arXiv 2608.24870 (follow-up of SPO); Hallman, arXiv 2104.06531 (refined probabilistic bound for sums); arXiv 2404.12556 (bias- and variance-aware rounding error analysis, fetched but not read); ATPO 2603.02216, INFOTREE 2605.05262, ASCT 2609.35215, UATS 2602.06493 (search hits for entropy-aware tree credit; none weights trust by entropy in the snippets).

Search queries contained only technical terms (no user or project information).
