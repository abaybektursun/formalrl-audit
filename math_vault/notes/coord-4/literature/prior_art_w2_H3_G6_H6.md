# Prior art for H3 / G6 / H6 (coord-4 literature scout, wave 2, 2026-12-03)

Scope: practical prior art (2018–2026, plus older classics where a result is load-bearing) for the claims in
REGISTRY H3 (stochastic soft-Snell halting gradients), G6 (precision-aware rematerialization, 3-D PC-MCK) and H6
(batched-prefix bitwise tree attention for training). Not a survey.

**Evidence tags** (same convention as `prior_art_G.md`):

* `[FULL]` — full text retrieved (arXiv HTML via the web-fetch tool) and the paraphrased passage read verbatim.
  Coverage is partial for most papers; the sections actually read are listed. `[FULL/sum]` = that part came from the
  fetch tool's model summary of the unread tail, not verbatim text.
* `[ABS]` — abstract / bibliographic record only.
* `[SEC]` — statement read in another paper or search-result snippet; the paper itself was not opened.
* `[UNVERIFIED-RECALL]` — from memory, not confirmed this session. Do not cite as fact.
* `[SCOUT]` — my own derivation or inference. Must be checked (algebraist / counterexample hunter) before use in a theorem.

## Verdict table

| # | Claim | Verdict | Key citations | Read level |
|---|---|---|---|---|
| H3-1 | Halting trained with expected per-step loss + β·KL to a (truncated) geometric prior; exact gradient (no sampling) | **KNOWN** | PonderNet, arXiv 2107.05407, Eq. (2), (3), §2.3, §A.2 | FULL (§1–2.4, A.2) |
| H3-2 | Soft-Snell recursion W_l = −β log(λ0 e^{−ℓ_l/β} + (1−λ0) e^{−W_{l+1}/β}) and adjoint dW_1/dℓ_l = q*_l | **KNOWN in substance (elementary corollary)**; discrete-time stopping form + horizon-mismatch bound not found | PonderNet Eq. (3) (minimiser over p is Gibbs); KL-regularised soft Bellman, arXiv 2611.13480; continuous-time entropy-regularised stopping: Dong 2208.02409, Dianetti–Ferrari–Xu 2408.09335, Chee–Frikha–Li 2602.18062 / 2602.18078 | SCOUT + ABS/SEC |
| H3-3 | 2024–2026 adaptive-depth LLMs: exact full-depth expectation vs sampled depth + REINFORCE | **KNOWN (both used)**; no published variance/bias comparison found | Ouro 2510.25741 (exact, entropy / uniform prior); RL-Halting 2606.29983 (sample one depth, REINFORCE + moving-average baseline); 2603.21376 (RLOO + exit penalty); 2610.32246; LayerSkip 2404.16710 | FULL (Ouro §3.3–3.4) / ABS / SEC |
| H3-4 | Unbiased gate gradients when per-depth losses are themselves noisy samples inside the log-sum-exp | **NOT FOUND** (as a halting result); building blocks KNOWN | see H3-5 | — |
| H3-5 | Unbiased or bias-corrected estimation of log E[·] / g(E[·]) | **KNOWN** | Rhee–Glynn 2015; Blanchet–Glynn WSC 2015; Lyne et al. 2015; SUMO (Luo et al. 2020); Shi–Cornish AISTATS 2021; Goda et al. 2005.08414; Nowozin ICLR 2018 (JVI); Sadana–Delage–Georghiou 2409.19926 | ABS / SEC |
| H3-6 | "Expected depth" overstates realised compute saving in batched execution | **KNOWN (2026)** | arXiv 2610.32246 abstract | ABS + partial FULL |
| G6-1 | Joint activation compression + recomputation planner (MILP) | **PARTIALLY KNOWN** | Adacc 2508.00806 (recompute / INT4 / retain MILP, memory constraint only); MONeT 2010.14501 (checkpoint + operator choice IP) | FULL (Adacc) / ABS |
| G6-2 | Additive precision / variance budget across tensors | **KNOWN separately** (bit allocation with additive variance bound, greedy) | GACT 2206.11357 Eq. (4), Thm 2; ActNN 2104.14129 | FULL (GACT §3–4) / SEC |
| G6-3 | Remat planning with an *active* additive precision budget, solved exactly / with certificate | **NOT FOUND** | — | — |
| G6-4 | Lagrangian relaxation of one constraint in MCK + exact duality-gap closure | **KNOWN (one constraint)** | Aggarwal–Deo–Sarkar 1992 (NRL); Dyer–Zemel / Sinha–Zoltners LP structure | SEC |
| G6-5 | (1+ε) FPTAS keeping *both* memory and precision budgets exactly feasible | **KNOWN IMPOSSIBLE in general** unless P = NP (2-D knapsack); PTAS and bicriteria FPTAS exist | Korte–Schrader 1981; Magazine–Chern 1984; Kulik–Shachnai 2010 (no EPTAS); Frieze–Clarke 1984; Erlebach–Kellerer–Pferschy 2002 | SEC / ABS |
| G6-6 | Exact optimality certificates in existing planners | **Only via MILP/CP solver termination; none with a precision budget** | Checkmate 1910.02653; Moccasin 2304.14463; Rockmate 2307.01236; Adacc | FULL (partial) / ABS |
| G6-7 | Multi-level (Revolve-type) checkpointing with optimal schedules | **KNOWN** (2-level memory/disk optimal; hierarchical H-Revolve); monotone-threshold extension NOT FOUND | Aupy–Herrmann–Hovland–Robert (SISC 2016); Herrmann–Pallez H-Revolve (TOMS 2020) | SEC |
| H6-1 | Prefix KV read once for all branch queries (prefix/suffix split + LSE merge), inference | **KNOWN** | Hydragen 2402.05099; FlashInfer cascade; ChunkAttention 2402.15220; DEFT 2404.00242 | FULL (partial) / SEC |
| H6-2 | Training-side shared-prefix attention with backward (prefix dK/dV accumulated across branches) | **KNOWN (real-arithmetic equivalence)** | Tree Training 2511.00413; Prefix Grouper 2506.05433; AReaL-DTA 2602.00482; Schedule-level reuse 2606.01143; FlashMask 2410.01359 | FULL (partial) / ABS |
| H6-3 | **Bitwise** equality with the flattened computation for a prefix-batched schedule (fwd + bwd) | **NOT FOUND**; every source claims only real-arithmetic equivalence, one explicitly disclaims bitwise | 2606.01143 §6; Tree Training §4.3 | FULL |
| H6-4 | Principle behind bitwise invariance: fixed-size, consistently aligned KV splits | **KNOWN for inference (batch invariance)** | Thinking Machines blog, Sep 2025 | FULL |
| H6-5 | Reported speedups at B ≥ 4 | **Sparse.** Inference papers report batch ≥ 32; training: 1.13–3.80× step time at N = 4–16 (prefix-fraction dependent), with slowdowns at low sharing | 2606.01143 Table 4; AReaL-DTA; Hydragen §4.1 | FULL / FULL/sum |

Nothing found contradicts the registry statements outright. Two framings must be narrowed (H3-2 novelty; H6 speedup
mechanism), see "Implications" at the end.

---------------------------------------------------------------------------------------------------
## H3 — stochastic halting gradients

### Halting objectives and their estimators

1. **PonderNet** — Banino, Balaguer, Blundell, arXiv 2107.05407 (2021). <https://arxiv.org/abs/2107.05407> `[FULL]`
   (§1, §2.2–2.4, §A.2 read verbatim; tail of appendix not read).
   * Eq. (2): p_n = λ_n ∏_{j<n}(1−λ_j). Eq. (3): L = Σ_{n=1}^N p_n ℒ(y, ŷ_n) + β KL(p_n ‖ p_G(λ_p)), p_G a geometric
     distribution "truncated at N".
   * Truncation (§2.3): renormalise, or give the remainder to the last step; in training N is the first n with
     Σ_{j≤n} p_j > 1 − ε (ε = 0.05).
   * Gradient: exact. §1: "fully differentiable which allows for low-variance gradient estimates (unlike REINFORCE)";
     "unbiased gradient estimates (unlike ACT)"; ACT's ponder-cost gradient "can only back-propagate through the last
     computational step, leading to a biased estimation".
   * §A.2: expected steps "can be computed (and differentiated) exactly as Σ n p_n".
2. **ACT** — Graves, arXiv 1603.08983 (2016). `[SEC]` (bias statement as quoted by PonderNet above).
3. **Ouro, "Scaling Latent Reasoning via Looped Language Models"**, arXiv 2510.25741. <https://arxiv.org/html/2510.25741v3>
   `[FULL]` (§1–3.4, 4.3, 4.5, Tables 7, 10 verbatim; App. A and most of §5 not read).
   * Eq. (4): ℒ = Σ_t p_φ(t|x) ℒ(t) − β H(p_φ(·|x)); equivalently a KL to a **uniform** prior ("We adopt the uniform
     prior to decouple exit decisions driven by input difficulty from any global compute preference"). Eq. (3) gives the
     leftover mass to the last step. Exact finite sum over t ≤ T_max (= 4 in released models); no REINFORCE.
   * Stage II (§3.4, Eqs. 5–6): LM frozen; gate trained by per-step BCE against detached labels
     w = σ(k(I − γ)), I = max(0, ℒ^{(t−1)} − ℒ^{(t)}), k = 50, γ = 0.005. No gradient into the backbone.
   * §4.5: RL attempts "did not yield significant performance gains over the final SFT checkpoint".
4. **RL-Halting**, "Stabilizing Extrapolation in Looped Transformers via Learned Stochastic Stopping", Kuo et al.,
   arXiv 2606.29983 (ICML/NeurIPS 2026 listings). <https://arxiv.org/abs/2606.29983> `[ABS]` + `[SEC]` (via 2610.06833):
   one depth sampled per training step, supervision only at that depth; REINFORCE with negative task loss as reward,
   moving-average baseline, entropy coefficient 0.01.
5. **"Towards Looped Models Done Right, Part II"**, arXiv 2610.06833. `[ABS]` + `[FULL/sum]`: states that Ouro and
   RL-Halting "unroll every training step to the maximum depth" (summary of §6, not verbatim). No variance/bias
   comparison of exact-expectation vs REINFORCE found in the part read.
6. **"Do Halting Heads Really Save Compute in Looped Language Models?"**, arXiv 2610.32246.
   <https://arxiv.org/abs/2610.32246> `[ABS]` + `[FULL]` (§1–2.1 only). Compares PonderNet per-step loss
   Σ_t p_t ℒ_t + β KL(p ‖ p_G) with a "mixture loss" (decode Σ_t p_t h_t), geometric prior p_G(t) ∝ (1 − 1/κ)^{t−1},
   κ = 4, T = 8. Abstract: per-step scoring "works only with a strong penalty favoring early stops"; "The reported average
   can therefore overstate the saving." Mixture loss ≈ 0.2 bits/byte worse.
7. **arXiv 2603.21376** (early-exit LLM, two-stage) `[SEC]`: exit heads calibrated by KL to a frozen teacher, then
   RLOO (REINFORCE leave-one-out) with an average-exit-layer penalty and KL to the base model.
8. **LayerSkip**, Elhoushi et al., ACL 2024, arXiv 2404.16710 `[ABS]`: layer dropout + early-exit loss with a shared LM
   head; no learned halting gate (exit chosen at inference / self-speculation).
9. **arXiv 2607.20519** `[SEC]`: fixed-prior training plus confidence readouts recovers early exit without a learned
   exit policy.

**Verdict H3-1/H3-3.** The objective form (expected per-depth loss + KL-to-prior) and the exact full-depth-expectation
gradient are standard (2021–2026). Sampled-depth REINFORCE with a moving-average or leave-one-out baseline is also in use
(2026). No paper found treats per-depth losses that are themselves noisy samples (sampled continuations / rewards)
inside the soft value, or compares estimator variance against the exact expectation.

### The soft-Snell recursion (H3-2)

`[SCOUT]` Minimising Σ_l p_l ℓ_l + β KL(p ‖ π) over distributions p on {1..L} gives the Gibbs law
q*_l = π_l e^{−ℓ_l/β} / Z and value W_1 = −β log Σ_l π_l e^{−ℓ_l/β} (Donsker–Varadhan). With π_l = λ0(1−λ0)^{l−1}
(remainder on the last step) the sum nests to exactly the registry recursion, and dW_1/dℓ_l = q*_l is the softmax
gradient. So the recursion and its exact adjoint are a few-line corollary of PonderNet Eq. (3); THM-F1 §S.4 already says
"the Gibbs form here is a corollary of that objective". Novelty claims should rest only on the noisy-loss estimator,
the (1,8,7) state-storage floor and the horizon-mismatch bound, which were not found anywhere.

Related, not the same object:
* KL-regularised soft Bellman operator (log-sum-exp, Gibbs optimiser, contraction): arXiv 2611.13480 `[SEC]`.
* Continuous-time entropy-regularised (exploratory) optimal stopping: Dong, arXiv 2208.02409 `[ABS]`; Dianetti, Ferrari,
  Xu, "Exploratory Optimal Stopping: A Singular Control Formulation", arXiv 2408.09335
  <https://arxiv.org/abs/2408.09335> `[ABS]` (cumulative-residual-entropy penalty; value gap O(λ) in the temperature);
  Chee, Frikha, Li, arXiv 2602.18062 / 2602.18078 `[SEC]` (entropy-regularised penalisation for American options,
  monotone convergence). These regularise a stopping *intensity* with entropy, not a discrete hazard against a geometric
  reference law; none gives a discrete-time adjoint or a finite-precision analysis.

### Expectations inside a log (H3-5)

Unbiased:
1. **Rhee & Glynn**, "Unbiased Estimation with Square Root Convergence for SDE Models", Oper. Res. 63(5):1026–1043, 2015,
   doi:10.1287/opre.2015.1404 `[ABS]`: randomised truncation of a telescoping sum of approximations; finite variance
   under MLMC-type rate conditions; optimal randomisation law.
2. **Blanchet & Glynn**, "Unbiased Monte Carlo for Optimization and Functions of Expectations via Multilevel
   Randomization", WSC 2015, pp. 3656–3667 <https://www.informs-sim.org/wsc15papers/416.pdf> `[ABS]`: unbiased
   estimators of g(E X) for smooth g — covers g = log and the soft-min −β log Σ π e^{−·/β}.
3. **Lyne, Girolami, Atchadé, Strathmann, Simpson**, "On Russian Roulette Estimates for Bayesian Inference with
   Doubly-Intractable Likelihoods", Stat. Sci. 30(4):443–467, 2015, doi:10.1214/15-STS523 `[ABS]`: Russian-roulette
   truncation of an infinite series; estimates can be negative.
4. **SUMO**, Luo, Beatson, Norouzi, Zhu, Duvenaud, Adams, Chen, ICLR 2020, arXiv 2004.00353
   <https://arxiv.org/abs/2004.00353> `[ABS]` + `[SEC]`: Russian roulette over the telescoping series
   IWAE_{k+1} − IWAE_k; unbiased for log p(x) for any p(K); "no theoretical guarantee of finite variance" (snippet).
5. **Shi & Cornish**, "On Multilevel Monte Carlo Unbiased Gradient Estimation for Deep Latent Variable Models",
   AISTATS 2021, PMLR 130 <https://proceedings.mlr.press/v130/shi21d.html> `[ABS]`: MLMC debiasing with proven finite
   variance under stated conditions; beats IWAE and other debiasing at equal expected cost.
6. **Goda, Hironaka, Kitade, Foster**, "Unbiased MLMC stochastic gradient-based optimization of Bayesian experimental
   designs", arXiv 2005.08414 `[ABS]`: unbiased randomised-MLMC gradients of a nested expectation with a log of an inner
   expectation (expected information gain). Counter-evidence: arXiv 2607.08335 reports the MLMC gradients were
   high-variance in its comparison `[SEC]`.

Bias-corrected (cheaper, lower variance):
7. **Nowozin**, "Debiasing Evidence Approximations: On Importance-weighted Autoencoders and Jackknife Variational
   Inference", ICLR 2018 `[ABS]`: the K-sample log-mean estimator has bias O(1/K); the jackknife (JVI) of order m gives
   O(K^{−(m+1)}) bias at modest cost; it is no longer a stochastic lower bound `[SEC]`.
8. **Sadana, Delage, Georghiou**, arXiv 2409.19926 (2024–2025) <https://arxiv.org/abs/2409.19926> `[ABS]`: the
   sample entropic risk is biased downward (Jensen), bias grows superlinearly in the loss s.d. for unbounded right tails;
   parametric-bootstrap correction, later framed as "controlled overestimation"; they report standard empirical
   bias-reduction methods still under- or over-estimate.

`[SCOUT]` Directly usable formula (delta method, needs checking). For f(ℓ) = −β log Σ_l π_l e^{−ℓ_l/β},
∇f = q, ∇²f = −(1/β)(diag q − q qᵀ) ≤ 0, so f is concave and the plug-in with K-sample means of independent per-depth
losses satisfies E f(ℓ̂) = f(ℓ̄) − (1/(2βK)) Σ_l q_l(1 − q_l) σ_l² + O(K^{−2}). Correction:
W_corr = f(ℓ̂) + (1/(2βK)) Σ_l q̂_l(1 − q̂_l) σ̂_l², bias O(K^{−2}), cost O(L). The plug-in gate gradient q̂ is biased
at the same order. This is the cheap option; MLMC/Blanchet–Glynn is the unbiased option (f is smooth with Hessian norm
≤ 1/β, which is the regime where antithetic MLMC has finite variance).

---------------------------------------------------------------------------------------------------
## G6 — precision-aware rematerialization

### Planners

1. **Adacc**, arXiv 2508.00806 (2025) <https://arxiv.org/html/2508.00806v1> `[FULL]`. Per-operator variable R_{i,t},
   t ∈ {recompute, compress, retain}; compression is one fixed INT4 scheme with outlier channels kept (Z-score 3).
   Objective Eq. (4): recompute time + (compress + decompress) time; constraints Eq. (5)–(8): one choice per op, memory
   ≤ budget. **No error / variance budget** — accuracy handled by layer rules (§3.2) and checked empirically (< 0.5 %
   loss). Solved with PuLP "less than 0.5 second to find an optimal policy" for one layer, replicated across identical
   layers; no gap reported. Throughput 1.01–1.37× vs full recompute, 1.09–1.28× vs quantisation (§4.2).
2. **MONeT**, Shah et al., ICLR 2021, arXiv 2010.14501 `[ABS]`: 0-1 IP jointly choosing checkpoints and operator
   implementations (a multiple-choice structure); 1.2–1.8× less memory than prior checkpointing at equal compute.
3. **GACT**, Liu et al., ICML 2022, arXiv 2206.11357 `[FULL]` (§3–5.5): min_b V(b) s.t. Σ b_l D_l ≤ B (Eq. 4);
   Thm 2 gives the **additive** variance bound V ≤ Σ_l c_l S(b_l), S(b) = (2^b − 1)^{−2}; solved "approximately" by an
   O(L log L) greedy (from ActNN); combined with checkpointing only at system level, not in one planner.
   **ActNN**, arXiv 2104.14129 `[SEC]`: same bit-allocation machinery.
4. **COAT**, Xi et al., ICLR 2025, arXiv 2410.19313 `[ABS]`: FP8 optimizer states + mixed-granularity FP8 activations;
   1.54× memory reduction vs BF16; no planner.
5. **Checkmate**, Jain et al., MLSys 2020, arXiv 1910.02653 `[FULL]` (to §4.9; §5–6 `[FULL/sum]`): MILP "under an hour";
   certificate only if the solver finishes (time limit, no MIP gap reported in general). Two-phase LP rounding has no
   approximation theorem, can break the budget, so it targets (1 − ε)M with ε = 0.1; measured ≤ 1.06× cost.
6. **Moccasin**, Bartan et al., ICML 2023, arXiv 2304.14463 `[ABS]`: constraint programming over retention intervals,
   O(n) variables, matches Checkmate's solutions faster.
7. **Rockmate**, Zhao et al., ICML 2023, arXiv 2307.01236 `[FULL]` (to §3.3) + `[FULL/sum]`: per-block ILP over a 20 × 20
   (M_peak, M_save) grid + chain DP; sub-problems optimal, the overall solution "not always optimal"; no compression.
8. `prior_art_G.md` (wave 1) already covers Rotor / Kusumoto / nested and multiple-choice knapsack DPs.

### Lagrangian relaxation, FPTAS, certificates

9. **Aggarwal, Deo, Sarkar**, "The knapsack problem with disjoint multiple-choice constraints", Naval Res. Logistics 39
   (1992) `[SEC]`: Lagrangian multiplier found in polynomial time; remaining duality gap closed by generating feasible
   solutions in non-decreasing objective order (k-best enumeration). This is exactly the "Lagrangian + exact gap closure"
   template G6 proposes, for one relaxed constraint.
10. Single-constraint MCKP LP: optimum has at most two fractional variables, in one class (Dyer–Zemel; Sinha–Zoltners)
   `[SEC]`; with k knapsack rows a basic LP solution has at most k fractional variables (Caprara et al., cited in arXiv
   1901.11260) `[SEC]`.
11. **No FPTAS for 2-dimensional knapsack unless P = NP**: Korte & Schrader 1981; Magazine & Chern, Math. Oper. Res. 1984
   `[SEC]` (reduction from Subset Sum, quoted in arXiv 2608.27600 and others). **No EPTAS** unless W[1] = FPT: Kulik &
   Shachnai, IPL 2010 `[SEC]`. PTAS: Frieze & Clarke 1984 `[SEC]`. **Bicriteria**: Erlebach, Kellerer, Pferschy,
   "Approximating Multiobjective Knapsack Problems", Mgmt. Sci. 48(12), 2002 `[ABS]` — FPTAS for the Pareto set of the
   multi-objective 1-D knapsack, PTAS for the m-dimensional one.
12. **Multi-level checkpointing**: Aupy, Herrmann, Hovland, Robert, "Optimal multistage algorithm for adjoint
   computation", SIAM J. Sci. Comput. 38(3), 2016 (OSTI 1339157) `[SEC]`: optimal two-level (memory + disk) schedule;
   one optimal schedule writes no disk checkpoint after the first memory checkpoint. Herrmann & Pallez, H-Revolve, ACM
   TOMS 2020 `[SEC]`: hierarchical storage. Zhang & Constantinescu, arXiv 2106.13879 `[ABS]`: Revolve suboptimal for
   multistage RK, CAMS fix.

**Verdict G6.** Compression + recomputation MILPs exist (Adacc, 2025) but with a memory constraint only; an additive
precision/variance budget exists only in bit-allocation (GACT/ActNN), solved greedily. No planner combining both with an
exact or certified solution was found → the 3-D PC-MCK with an active precision budget is open in the literature.

`[SCOUT]` A 5-line bound that selects the algorithm: plain 2-D knapsack (one memory row, one precision row, two choices
per class) is a special case of PC-MCK, so a (1+ε) algorithm that keeps both E_max and the memory budget exactly
feasible cannot be fully polynomial unless P = NP (item 11). Concrete options that remain: (a) exact DP when the
per-tensor error terms lie on a small grid (fixed format set × few size classes makes the E-axis polynomial — this is
what the prod_k C(n_k+2,2) threshold count exploits); (b) bicriteria FPTAS with E ≤ (1+ε)E_max; (c) relax E_max with one
multiplier μ, solve each μ with the existing fast THM-G1 DP, parametric search over the O(#breakpoints) values of μ,
then close the gap à la Aggarwal–Deo–Sarkar between the two primal solutions adjacent to μ*. The hardness is worst-case
and does not rule out a polynomial algorithm on the K = 3 periodic family.

---------------------------------------------------------------------------------------------------
## H6 — shared-prefix batched attention

### Inference-side (prefix KV read once for all queries)

1. **Hydragen**, Juravsky, Brown, Ehrlich, Fu, Ré, Mirhoseini, arXiv 2402.05099 (ICML 2024 workshop)
   <https://arxiv.org/html/2402.05099v2> `[FULL]` (first ~40 k chars; appendices `[FULL/sum]`). §3.1 Eq. (5): combine
   prefix and suffix attention by LSE weights; §3.2 batches all sequences' queries against the prefix. "exact
   implementation of attention" — in real arithmetic; no floating-point or bitwise discussion found. Inference only.
   At small batch: "Hydragen, vLLM and FlashAttention have similar throughputs" (§4.1); App. C tables start at batch 32
   (≈1.08–2.8× end-to-end over FlashAttention at batch 32 `[FULL/sum]`). Headline: > 16× attention, up to 32×
   end-to-end at batch 1K, prefix 16K.
2. **FlashInfer cascade inference**, blog 2024-02-02 <https://flashinfer.ai/2024/02/02/cascade-inference.html> `[FULL]`
   and paper arXiv 2501.01005 `[SEC]`: merge of (v, s = LSE) states, "mathematically equivalent", "communicative and
   associative"; up to 31× vs vLLM PageAttention at prefix 32768, batch ≥ 128, unique KV ≤ 256. Docs warn that extra
   levels can cost more than they save (merge overhead) `[SEC]`.
3. **ChunkAttention**, Ye et al., ACL 2024, arXiv 2402.15220 `[FULL]` (partial): prefix-tree KV chunks, chunk-first then
   sequence-first phases; 3.2–4.8× kernel speedup for system prompts 1024–4096; tables at batch 32. Inference only.
4. **DEFT**, arXiv 2404.00242 `[SEC]`: tree decoding with KV-guided query grouping so the prefix KV is loaded once;
   decoding only.
5. **RadixAttention / SGLang**, arXiv 2312.07104 `[UNVERIFIED-RECALL]`: radix-tree KV-cache reuse and scheduling; the
   attention kernel itself is unchanged.

### Training-side (forward + backward)

6. **Tree Training**, arXiv 2511.00413v4 <https://arxiv.org/html/2511.00413v4> `[FULL]` (to §4 + conclusion). FA3-based
   kernel with node-level shared-prefix mask (not a Hydragen split), DFS serialisation, prefix forward once; autograd
   accumulates sibling gradients. Claims "mathematically equivalent"; §4.3 concedes the DFS forward "accumulates
   intermediate results in a different order" (bf16 non-associativity); loss curves overlap, deviation < 1 %. 6.2–6.3×
   end-to-end at prefix-overlap ratio 28–89 % (bound 6.5×), up to 8.7× synthetic. No B sweep, no B = 1 result.
7. **Prefix Grouper**, arXiv 2506.05433 <https://arxiv.org/html/2506.05433v1> `[FULL]`. Two masked attention calls
   (prefix; suffix attending to prefix + suffix); proof of identical forward outputs and gradients in exact arithmetic
   (App. A.1); no numerical check. The suffix call **replicates** prefix K/V per suffix (batch_repeat_cat), so prefix KV
   is not read once there. FLOP/memory plots for G = 2, 4, 8, 16; FLOP ratio 1/G only when L_p ≫ L_r. No wall-time
   numbers.
8. **AReaL-DTA**, arXiv 2602.00482 `[FULL]` (to §5.2): DFS over root-to-leaf paths with a KV stack; prefix gradients
   "accumulated across the corresponding backward steps", shared segment back-propagated once after its last
   descendant. Up to 8.31× single-worker, 6.20× cluster, 2.28× end-to-end; **slowdowns 0.58× and 0.62× at low
   compression** (C = 1.42, 1.09) `[FULL/sum]`.
9. **Schedule-Level Shared-Prefix Reuse**, arXiv 2606.01143v3 <https://arxiv.org/html/2606.01143v3> `[FULL]` (to §3.4;
   rest `[FULL/sum]`). Phase A prefix forward once; Phase B accumulates gK/gV of the prefix across suffix micro-batches;
   Phase C one prefix backward; "There is no suffix-to-prefix path through Q1". "equivalent to baseline training over
   real arithmetic and aligns numerically within finite-precision tolerance"; §6 targets "numerical agreement … rather
   than bitwise identity"; max parameter difference ≈ 2 × 10⁻⁶ after one AdamW step. Step-time speedups (Llama3-8B,
   12 288 tokens, Table 4, eager) at N = 4 / 8 / 16: prefix/suffix 2k/10k 1.128 / 1.154 / 1.162; 6k/6k 1.615 / 1.744 /
   1.801; 8k/4k 1.954 / 2.266 / 2.442; 10k/2k 2.463 / 3.241 / 3.800; up to 4.395× at N = 128. With torch.compile, 2k/10k
   is **0.948× at N = 4** and 0.867× at N = 2.
10. **FlashMask**, Wang et al., ICLR 2025, arXiv 2410.01359 `[ABS]`: column-wise sparse masks in FlashAttention fwd + bwd,
   incl. a "share question" mask for DPO/RM; 1.65–3.22× end-to-end vs dense FlashAttention. FlashMask-3, arXiv
   2610.17901 `[SEC]`: Hopper port. Prefix-sharing DPO via block-sparse mask, arXiv 2410.20305 `[SEC]`: ≈ 1.5×.
11. **HARTS**, arXiv 2608.28158 `[SEC]` (already cited in THM-H1 §8).

### Bitwise equality

12. **Thinking Machines, "Defeating Nondeterminism in LLM Inference"** (2025-09-10)
   <https://thinkingmachines.ai/blog/defeating-nondeterminism-in-llm-inference> `[FULL]`: reducing cached K/V
   separately from current-token K/V breaks invariance; fix by updating the KV cache / page table before the kernel so
   keys and values are "always consistently laid out"; adopt a "fixed split-size" (not fixed number of splits) strategy;
   boundary blocks (e.g. block 32 with 80 cached elements) change the reduction order. Inference only; not released for
   the split-size part.

**Verdict H6.** Prefix-batched attention is known for inference (Hydragen, FlashInfer, ChunkAttention, DEFT) and
shared-prefix forward + backward is known for training (Tree Training, Prefix Grouper, AReaL-DTA, 2606.01143,
FlashMask), all exact only in real arithmetic. No source claims or tests bitwise equality with the flattened
computation; 2606.01143 explicitly gives it up. The fixed-split-size batch-invariance rule is the closest published
statement of the mechanism behind THM-H1's aligned-key-block condition, so the H6 straddling-tile rule is apparently new
as a training result but should cite it.

---------------------------------------------------------------------------------------------------
## Implications for the coordinator (actionable)

* **H3.** Do not claim the soft-Snell recursion or q*-adjoint as new; cite PonderNet Eq. (3). The publishable part is
  the noisy-loss estimator. Test, in this order: (i) the delta-method corrected plug-in above (bias O(K⁻²), O(L) cost);
  (ii) jackknife; (iii) Blanchet–Glynn / antithetic MLMC for exact unbiasedness, with SUMO-style roulette as a negative
  control (variance may be infinite). Report realised depth under batching (max over the batch), not mean depth
  (2610.32246).
* **G6.** Use the 2-D-knapsack no-FPTAS fact to drop the "FPTAS" branch unless E_max may be exceeded by (1+ε). Lead with
  Lagrangian relaxation of E_max on top of the fast THM-G1 DP + Aggarwal–Deo–Sarkar gap closure. Adacc and GACT are
  the baselines to beat (memory-only MILP; greedy bit allocation).
* **H6.** `[SCOUT]` In training, the per-node (tree) schedule already removes the prefix FLOP duplication; stacking
  branch queries against prefix key tiles saves only K/V **traffic** ((B−1)·P rows per query-row tile group), not FLOPs.
  A FlashAttention query tile already reuses each K/V tile BLOCK_M times and L2 serves repeats across CTAs, so expect
  > 1.15× only when per-branch suffix query rows are few (≲ BLOCK_M) or prefix fraction is high — consistent with
  2606.01143's 1.13× at 2k/10k vs 2.46× at 10k/2k, and with the slowdowns at low sharing (AReaL-DTA, compile-on
  2606.01143). The guard should test prefix fraction and suffix length, not B alone.
