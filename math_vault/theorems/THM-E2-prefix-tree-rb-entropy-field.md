# THM-E2 — Prefix-tree score estimators and entropy-modulated score fields: exact bias laws, Rao–Blackwellisation, non-conservativeness

**Problem:** E2 (Track E), `PROBLEMS.md`. **Coordinator:** `math-swarm-3-stochastic-dynamical`.
**Machine verification:** `verify/test_thm_e2_prefix_tree_rb_entropy_field.py` (exact enumeration and exact rational/SymPy arithmetic; no Monte Carlo).
**Complexity tables (JSON):** `benchmarks/e2_prefix_tree/complexity.json`.

This summary states what is proven, what was corrected, what was refuted and what is still open; Part A (prefix trees),
Part B (entropy modulation) and Part C (floating point) contain the full statements and proofs. Test names cited inside the
parts are unchanged in the merged verification file; file paths inside the parts refer to the working copies under
`scratch/coord-3/`.

## S.1 Answer to the problem as posed

PROBLEMS.md asks for (i) "the exact minimum-variance Rao–Blackwellised tree-structured score estimator", (ii) when
subtree-mean temporal differences `Vhat(child) - Vhat(parent)` are unbiased, and (iii) the variational objective induced by
`Atilde = A + alpha sign(A) H`, "or prove non-conservativeness and derive its exact fixed point".

1. **(i) has no solution in the literal sense, and the honest replacement is proven.** With a known policy and a black-box
   reward, no uniformly minimum-variance unbiased estimator exists (Part A, Thm 6(a)). What exists:
   * the Rao–Blackwell *map* `delta -> E[delta | D]` onto the set `D` of distinct sampled trajectories, which never increases
     variance for any reward table, with closed-form weights `E[N_tau | D]` computable in `O(k G^2)` by a cancellation-free
     power-series recursion (Part A, Thm 5);
   * an admissible estimator of Horvitz–Thompson type (Part A, Thm 6(b)); the Rao–Blackwellised naive estimator is *not*
     admissible in general (exact certificate on the uniform 3-armed bandit, `G = 3`; Part A, Thm 6(d)).
   Prefix sharing by itself gives no variance reduction at all: replacing returns by count-weighted subtree means is an identity
   of random variables (Part A, Thm 1), and if the `G` trajectories are pairwise distinct the Rao–Blackwell map is the identity.
2. **(ii) is settled exactly.** For `G` i.i.d. trajectories merged into a radix tree, the inclusive subtree-mean TD estimator
   has expectation `sum_h pi(h) w_G(pi(h)) grad_h` with `w_G(pi) = 1 - (1-(1-pi)^G)/(G pi)` (Part A, Thm 2): a
   history-reweighted policy gradient, biased in direction, and with shared parameters it can point against `grad J`.
   The leave-one-out sibling version is exactly unbiased (Part A, Thm 3). For designed forking with fan-out `nu(h)` the
   inclusive factor is `1 - 1/nu(h)` at every history (zero where the tree does not fork), tree-uniform weights with
   leave-one-out sibling baselines are unbiased for every history-dependent `nu`, and leaf-uniform weights are biased whenever
   leaves carry unequal tree-uniform mass (Part A, Thm 4).
3. **(iii) is settled for the PROBLEMS.md form.** With predictive entropy and binary rewards the field is
   `F_alpha = sum_h pi(h) (1 + alpha kappa_G(J) H(h)) grad_h`, `kappa_G(J) = 2 - J^(G-1) - (1-J)^(G-1)` (Part B, Thm B1).
   It is a gradient field only in degenerate cases: one step and two tokens (closed-form potential, Part B, Thm B2(b)), or all
   arms equal; exact non-zero curls are given for `K >= 3` and for a two-step, two-token model (Thm B2(c,d)). In tabular softmax
   it has the same zeros as `grad J` and `J` is a strict Lyapunov function when `alpha > alpha_crit(G,K) = -1/((2-2^(2-G)) ln K)`,
   a sharp threshold (Thm B3). With shared parameters it can be a descent direction for `alpha > 0` and can have attracting
   zeros that are not stationary points of `J` (Thm B4). The surprisal variant behaves differently (Thm B5).

Both halves rest on one lemma (Part A Lemma 0 = Part B Lemma B0): for weights `c_{g,t}` and baselines `b_{g,t}` that depend
only on the sample's own past and on the other samples,
`E[sum_t c_{g,t}(R_g - b_{g,t}) s_{g,t}] = sum_h pi(h) w(h) grad_h`, `w(h) = E[c_{g,t} | h]`. Inclusive subtree means
(`c = 1 - 1/N(h)`), designed forking (`c = 1 - 1/nu(h)`) and entropy modulation (`c = 1 + alpha kappa H(h)`) are three instances
of the same history-reweighted policy gradient.

## S.2 Status of every claim

| Claim | Status | Where |
|---|---|---|
| Reweighting lemma (i.i.d. and designed-fork versions) | proven | A §2, B §1 |
| Regrouping identity; classification of where variance can change | proven | A §3 |
| Inclusive subtree-mean TD bias law `w_G(pi)`; edge form identical | proven (exact in rationals) | A §4 |
| LOO-sibling TD exactly unbiased; structure (Bessel factor) | proven | A §5 |
| When sibling baselines help or hurt | **open** — instances only (-27 % to +18 % vs group LOO) | A §5 |
| Designed forking: tree-uniform unbiased; inclusive factor `1 - 1/nu(h)` | proven (lead's "constant over forks" conjecture **corrected**) | A §6 |
| Leaf-uniform weighting biased (even for constant fan-out with variable length) | proven; necessity of equal leaf mass **open** | A §6 |
| Two-level variance law; cost-optimal fan-out | proven; classical `n*` is only a lower bound with fork-LOO baselines (lead's conjecture **corrected**) | A §6 |
| Distinct-set Rao–Blackwell weights, `O(kG^2)` algorithm, LOO extension | proven (lead's normalisation **corrected**) | A §7 |
| No UMVUE; Horvitz–Thompson admissible; RB(naive) inadmissible in general | proven | A §8 |
| Two-pass `O(#radix nodes)` algorithm with exact counts | proven (instrumented) | A §9 |
| Exact field, predictive-entropy variant | proven | B §2 |
| Non-conservativeness; `K = 2` potential; stop-gradient surrogate | proven | B §3 |
| Tabular: same zeros, Lyapunov property, sharp `alpha_crit`, rate | proven | B §4 |
| Global convergence of the modulated flow on multi-step trees | **open** | B §4 |
| Shared parameters: descent for `alpha > 0`; sufficient ascent condition | proven | B §5 |
| Surprisal variant: exact field, interior fixed points, no Lyapunov property | proven (lead's sketch **corrected**) | B §6 |
| Multi-context weighting `kappa_G in [1, 2-2^(2-G)]` | proven (lead's "vanishes at p in {0,1}" **corrected**) | B §7 |
| Floating-point bounds | see Part C; rounding bound for the second-moment (dual-number) recursion **open** | A §4, A §7(g), B §8, C |

## S.3 Three-gate checklist

* **Gate 1 (proof).** Parts A–C. For these stochastic estimators the charter's "adjoint" requirement is met in the form
  "unbiasedness + exact expectation + variance statement"; in addition every estimator is the reverse-mode gradient of an
  explicit stop-gradient surrogate `sum_e c_e log p_theta(segment e | prefix)` with frozen coefficients (A §1, B §3(e)).
* **Gate 2 (tests).** The test file enumerates all `G`-tuples of small tabular models (`G in {2,3,4}`), checks unbiasedness
  and bias laws to `1e-12`, variance identities to `1e-11`, several identities in exact rational arithmetic, SymPy-exact curls,
  the `K = 2` potential against 55-digit quadrature, and the low-mantissa `(1,8,7)` behaviour of the stable formulas.
* **Gate 3 (complexity).** A §9 (tree algorithm; tokens, flops, bytes at `N = 1024 .. 32768`, with an `O(1)` fallback guard)
  and B §9 (entropy modulation overhead; `N`-independent fraction, bit-identical short-circuit at `alpha = 0`).
  All costs are exactly linear in `N`, so the crossover guard is on sequence length and tree shape, not on `N`; at `N = 1024`
  the tree form uses 0.307 of the flat flops and 0.095 of the bytes in the tabulated design.

## S.4 Prior art and what is new here

Sources opened by the literature scout this session are listed in `notes/coord-3/literature/LIT-E1-E2-F1.md`.

* Tree-structured rollouts with subtree-mean advantages are used in TreeRL (arXiv 2506.11902, eqs. 2–3) and TreePO
  (arXiv 2508.17445, eq. 5); neither analyses bias. Their trees are designed (fixed or entropy-guided fan-out), so the relevant
  law is the designed-fork factor `1 - 1/nu(h)`, not the i.i.d.-merge weight `w_G(pi)`.
* The distinct-set Rao–Blackwell principle is classical survey sampling (Basu 1958; Pathak 1962; Godambe 1955 for
  non-existence of a best estimator). **These classical references were not opened this session** (search snippets or memory
  only). The without-replacement analogue is Kool, van Hoof and Welling (arXiv 2002.06043, Thm 1), which was opened.
* Non-conservativeness is proved by the mechanism of Nota and Thomas (arXiv 1906.07073, Thm 4.4): an undifferentiated
  parameter-dependent state weighting. Our field is a new instance; the method is theirs.
* **The published entropy shaping is a different formula.** Cheng et al. (arXiv 2506.14758, eqs. 5–6) use
  `A + min(alpha H_detached, |A|/kappa_clip)`. Parts A–B analyse the PROBLEMS.md form `A + alpha sign(A) H`. Corollary S.5
  below covers the published form.
* Not found in any opened source: the weight law `w_G(pi)`, the corrected fan-out law, the inadmissibility certificate, the
  exact field with `kappa_G`, the sharp threshold `alpha_crit`, the `K = 2` potential.

## S.5 Corollary (the published clipped entropy bonus)

Part B §6b gives the full treatment (general rewards, the exact `D(a; J)` for the LOO baseline, the fully clipped potential
`J + J(1-J)/kappa_c`, and a shared-parameter descent example). The short form below is checked independently.

Let `psi_{g,t} = min(alpha H(h_{g,t}), |A_g|/kappa_c)` with `alpha > 0`, `kappa_c > 1`, `A_g = R_g - b_g`, `b_g` independent of
`tau_g`, and shaped advantage `A_g + psi_{g,t}`.

1. **Unclipped** (`psi = alpha H(h_{g,t})`): the bonus is a function of the history only, so it acts as a baseline and
   contributes **exactly zero** in expectation. The unclipped additive bonus changes the variance, not the expected update.
2. **Clipped**: `psi = alpha H(h) - (alpha H(h) - |A_g|/kappa_c)^+`. The first term contributes zero as in 1, hence
   `E[sum_t psi_{g,t} s_{g,t}] = - E[sum_t (alpha H(h_{g,t}) - |A_g|/kappa_c)^+ s_{g,t}]`:
   all of the expected effect comes from the samples and steps on which the clip is active.
3. **Binary rewards, any baseline independent of `tau_g`.** With `phibar_r(h) = E_b[(alpha H(h) - |r - b|/kappa_c)^+]`,
   `r in {0,1}`, the expected update is

       sum_h pi(h) omega(h) grad_h,     omega(h) = 1 + phibar_0(h) - phibar_1(h)  in  [1 - 1/kappa_c, 1 + 1/kappa_c].

   So the published shaping is again a history-reweighted policy gradient, but with weights bounded away from 0 for every
   `alpha > 0`: in tabular softmax it has the same zeros as `grad J` and `<F, grad J> >= (1 - 1/kappa_c) |grad J|^2`.
   For a constant baseline `b`, `omega(h) = 1 + (alpha H(h) - b/kappa_c)^+ - (alpha H(h) - (1-b)/kappa_c)^+`: above 1 on
   high-entropy histories when `b < 1/2`, below 1 when `b > 1/2`, and identically 1 when `b = 1/2` (no effect at all).
   With shared parameters the mechanism of Part B, Thm B4 applies to these weights as well, with `M/m <= (kappa_c+1)/(kappa_c-1)`.

*Proof.* 1: `alpha H(h_{g,t})` is `sigma(z_{g,<t})`-measurable and `E[s_{g,t} | z_{g,<t}] = 0`. 2: `min(x,y) = x - (x-y)^+`.
3: conditionally on `b`, `(alpha H(h) - |R - b|/kappa_c)^+` is affine in the binary `R` with slope
`(alpha H - |1-b|/kappa_c)^+ - (alpha H - |b|/kappa_c)^+`; apply Lemma B0' of Part B and average over `b`; the part that does
not depend on `R` is annihilated by `sum_z grad p(z|h) = 0`. The range follows from `|(x-y_1)^+ - (x-y_0)^+| <= |y_1 - y_0|`
and `||1-b| - |b|| <= 1`. QED
Checked by exact enumeration (LOO baseline, `G in {2,3,4}`) in `test_e2s_published_clipped_entropy_bonus` and
`test_e2s_clipped_bonus_constant_half_baseline_has_no_effect`.

## S.6 Refuted claims (see `kills/`)

* `KILL-E2-inclusive-subtree-td.md` — inclusive subtree-mean TD is unbiased up to a global scalar.
* `KILL-E2-leaf-uniform-adaptive-fork.md` — leaf-uniform weighting is unbiased under history-dependent forking.
* `KILL-E2-entropy-field-conservative.md` — the entropy-modulated field is a gradient and/or always an ascent direction.
* `KILL-E2-surprisal-g2-ascent.md` — the surprisal variant with `G = 2` is an ascent direction for every `alpha >= 0`
  (false for `K >= 3`; true for `K = 2`).
* Lead's own conjectures corrected inside Parts A–B: the distinct-set normalisation, "pure rescaling iff fan-out constant over
  forks", the classical fan-out optimum under fork-LOO baselines, the surprisal-variant sketch, and the claim that the
  difficulty factor vanishes at `p in {0,1}`.


## S.7 Gate 4 — drop-in implementation `impl/e2_prefix_tree_rb_entropy_field.py`

249 lines, numpy only (imports the leave-one-out sums of the E1 module). Two defects found by fuzzing (NaN Rao–Blackwell weights above `m` of about 1090; empty-input crashes) are fixed and have regression tests. It is tested in the merged verification file (part
`e2impl`, 10 tests) against the verify file's radix trie and two-pass algorithm, the flat per-(sample, step) LOO-sibling TD,
exact-rational multinomial brute force and mpmath closed forms (`< 1e-11`), and for exact unbiasedness by enumeration (`1e-12`).

| function | theorem | notes |
|---|---|---|
| `build_radix(seqs)` | A §9 | ragged sequences, empty sequences and the empty list, duplicates, sequences ending inside others |
| `sibling_td`, `token_advantages` | A Thm 3, A §9 | two-pass O(#nodes); sibling sums recomputed (never parent minus child); `token_advantages` is exactly unbiased in every format; inclusive TD needs `biased=True` |
| `tree_guard` | A §9 | falls back to the flat form when `8 E_r + 3 I + T_tail > 9 cells` |
| `w_incl` | A Thm 2 | Horner form of `w_G(pi)` |
| `rb_weights`, `ht_weights` | A Thm 5–6, C §2 | Algorithm RBW (phi-factorised, exact prescale with `sum q = min(m, 690)`; binary64 range up to `m = G - k` of about 2400 on every tested family, `ValueError` outside it and for `k > G`; matches mpmath inclusion–exclusion to 1e-13); Horvitz–Thompson `p/(1-(1-p)^G)` |
| `entropy_from_logits`, `clipped_entropy_shaping` | C §3, S.5 | Algorithm H (log1p form); the bounded published shaping |

In (1,8,7) the per-edge coefficients of `sibling_td` are accurate (at most 0.16 of their bound) but not exactly unbiased, because
each is formed from a sum over a whole subtree. Use `token_advantages`, or run `sibling_td` in binary32/binary64 (it is
O(#nodes) scalar work). Entropy by Algorithm H: 3.0 / 2.9 / 2.1 `u` at `K = 2 / 16 / 1024`.

**Cost** (balanced two-level design of Part A §9, `n = 8, L = 64, d = 32`): at every `N` the tree form scores 43.75 % fewer
tokens and uses 0.074 of the flat form's flops for the advantage computation. At `N = 1024`: 9,723 coefficient flops
(43,771 with assembly) against 589,824 flat, and 23,060 kernel bytes against 524,288. At `N = 32768`: 1,400,827 against
18,874,368 flops. `tree_guard` makes the flat form the fallback, so there is no regression at `N = 1024`. Measured Python
wall time at `N = 1024`: `build_radix` 7.1 ms, `sibling_td` 2.7 ms (node loops in Python, about 7 µs per node).

---


# Part A — Prefix-tree estimators

*Merged from `scratch/coord-3/e2-tree/PART_A.md`.*

## E2 Part A — Prefix-tree score estimators: exact unbiasedness laws, Rao–Blackwellisation, forking designs

Coordinator `math-swarm-3-stochastic-dynamical`, directory `scratch/coord-3/e2-tree/`.
Machine verification: `test_e2_tree.py` (12 tests, 0.9 s, exact enumeration, no Monte Carlo).
Status of every claim is given in the verdict table; steps that are not proven are marked **GAP**.

### 0. Verdicts

| Target | Verdict | One-line result |
|---|---|---|
| A0 | **proven** | Reweighting lemma holds in Model I exactly as conjectured; a tree version (Lemma 0F) is needed for Model F. |
| A1 | **proven** | Leaf form = edge form with subtree means, as random variables. Prefix sharing by itself gives *no* Rao–Blackwell gain; gains come only from duplicated complete trajectories, baselines, or a designed forking rule. |
| A2 | **proven** | $\mathbb E[\hat g_{\rm incl}]=\sum_h\pi(h)\,w_G(\pi(h))\,\nabla_h$ with $w_G(\pi)=1-\frac{1-(1-\pi)^G}{G\pi}$. Edge form $\hat V({\rm child})-\hat V({\rm parent})$ is the *same* random variable. With shared parameters the expectation can point against $\nabla J$. The textbook formula for $w_G$ is numerically unstable; a cancellation-free form is given. |
| A3 | **proven** (unbiasedness, structure) / **GAP** (general help/hurt criterion) | LOO-sibling TD is exactly unbiased; it is the inclusive TD times the node-wise Bessel factor $N(h)/(N(h)-1)$. Exact variances: helps when reward is fixed early, hurts when fixed late; identical to group-LOO at $G=2$. |
| A4(i) | **proven** | Tree-uniform weights + LOO-sibling baselines are unbiased for every history-dependent $\nu$. |
| A4(ii) | **corrected** | Factor is $1-1/\nu(h)$ at *every* non-terminal history, hence $0$ where $\nu(h)=1$. "Pure rescaling iff $\nu$ constant over all forks" is false (single fork level: $\cos=0.70$). Correct: iff $\nu\equiv n\ge2$ on all gradient-carrying histories. |
| A4(iii) | **proven, sharpened** | Leaf-uniform weighting targets $p(\tau)\lambda(\tau)$ with an explicit tilt $\lambda$; it is biased even for *constant* $\nu$ when lengths vary (stop action). Minimal example: bias $=1/12$. |
| A4(iv) | **proven / corrected** | Nested law exact for $\hat J$ and for the baseline-free gradient (with components of $X=R\,S$, not of $R$). With fork-LOO baselines there is an extra $K/(n(n-1))$ term; $n^*$ is the root of a quartic and is strictly larger than the classical value. |
| A5 | **proven, normalisation corrected** | $\mathbb E[N_\tau\mid D]=p_\tau[x^{G-1}]e^{p_\tau x}\prod_{\tau'\ne\tau}(e^{p_{\tau'}x}-1)\big/[x^G]\prod_{\tau'}(e^{p_{\tau'}x}-1)$ (no $G$, no factorial). $O(kG^2)$ nonnegative-term algorithm, variance dominance with equality iff $G\le2$ or $R\,S$ constant, LOO extension in $O(kG^2)$. |
| A6 | **proven, and the A5 "admissibility" reading refuted** | No UMVUE exists. The Horvitz–Thompson distinct-set estimator is admissible; $\mathrm{RB}(\text{naive})$ is **not** admissible in general (exact certificate: uniform 3-armed bandit, $G=3$). |
| A7 | **proven (counts instrumented)** | Two-pass $O(\#\text{radix nodes})$ algorithm; exact flop/byte/token counts; all costs are linear in $N$, so the crossover is in $\bar L$ and tree shape, with an exact $O(1)$ guard. |

### 1. Setting, notation, assumptions

* Tokens: finite alphabet including `stop`. A history $h=z_{<t}$ is *non-terminal* if it contains no stop and $|h|<L_{\max}$; $\mathcal H$ is the set of non-terminal histories. A trajectory $\tau=(z_1,\dots,z_L)$ ends at the first stop or at $L=L_{\max}$; $\mathcal T$ is the finite set of trajectories, $p(\tau)=\prod_t p_\theta(z_t\mid z_{<t})$.
* **(R-det)** $R:\mathcal T\to[0,1]$ is a deterministic, unknown function of the complete trajectory; $p_\theta$ is known.
* $s(h,z)=\nabla_\theta\log p_\theta(z\mid h)$, $S(\tau)=\sum_t s(z_{<t},z_t)$, $\pi(h)=\Pr(h\sqsubset\tau)$, $Q(h,z)=\mathbb E[R\mid h,z]$, $V(h)=\sum_z p(z\mid h)Q(h,z)$, and the *local field* $\nabla_h:=\sum_z\nabla p(z\mid h)\,Q(h,z)$.
* Two elementary facts: **(F1)** $\sum_z p(z\mid h)s(h,z)=\nabla\sum_zp(z\mid h)=0$; **(F2)** $\mathbb E[R\,s_t\mid z_{<t}=h]=\sum_zp(z\mid h)s(h,z)Q(h,z)=\nabla_h$. Summing (F2) over $t$: $\nabla J=\sum_\tau p(\tau)R(\tau)S(\tau)=\sum_{h\in\mathcal H}\pi(h)\nabla_h$.
* **Model I**: $\tau_1,\dots,\tau_G$ i.i.d.; $N(h)=\#\{g:h\sqsubseteq\tau_g\}$, $N(e)$ for an edge $e=(h,z)$ likewise; $D$ = set of distinct trajectories, $k=|D|$, $N_\tau$ = multiplicity.
* **Model F**: $\nu:\mathcal H\to\{1,2,\dots\}$ is a deterministic function of the history (exogenous randomisation independent of everything else is also allowed). A node at history $h$ draws $\nu(h)$ children i.i.d. from $p(\cdot\mid h)$; each child continues as its own branch (two children with the same token are distinct nodes). Tree-uniform weight: $\omega(\text{root})=1$, $\omega(\text{child})=\omega(\text{parent})/\nu(h)$. $\bar R_\omega(v)$ is the $\omega$-weighted mean reward of the leaves below $v$.
* Variance of a vector estimator: $\operatorname{Var}(\hat g):=\mathbb E\|\hat g-\mathbb E\hat g\|^2=\operatorname{tr}\operatorname{Cov}(\hat g)$.
* Every estimator below is the gradient of a surrogate loss $\sum_e c_e\log p_\theta(\text{segment }e\mid\text{prefix})$ with the scalar coefficients $c_e$ held fixed (stop-gradient); this is its reverse-mode form.

### 2. A0 — Reweighting lemma

**Lemma 0 (Model I).** Fix $g$. Let $c_{g,t},b_{g,t}$ be bounded and measurable w.r.t. $\mathcal F_{g,t}=\sigma(z_{g,<t},\tau_{-g})$. Then
$$\mathbb E\Big[\sum_{t\le L_g}c_{g,t}(R_g-b_{g,t})s_{g,t}\Big]=\sum_{h\in\mathcal H}\pi(h)\,w(h)\,\nabla_h,\qquad w(h)=\mathbb E[c_{g,|h|+1}\mid z_{g,\le|h|}=h].$$

*Proof.* Fix $t$ and work on $\{L_g\ge t\}\in\sigma(z_{g,<t})$, where $z_{g,<t}=h\in\mathcal H$. Since $\tau_g\perp\tau_{-g}$, conditionally on $\mathcal F_{g,t}$ the token $z_{g,t}\sim p(\cdot\mid h)$ and the continuation is policy-distributed. By (F1), $\mathbb E[c\,b\,s_{g,t}\mid\mathcal F_{g,t}]=c\,b\cdot0$. By (F2), $\mathbb E[c\,R_g\,s_{g,t}\mid\mathcal F_{g,t}]=c\,\nabla_h$. Taking expectations, $\mathbb E[c_{g,t}\mathbf 1\{z_{g,<t}=h\}]\nabla_h=\pi(h)w(h)\nabla_h$; sum over $h$ with $|h|=t-1$ and over $t$. $\square$

**Corollary 0.** (i) $c\equiv1$: unbiased for every admissible baseline. (ii) In the tabular parametrisation $\nabla_h$ lives in the coordinate block of $h$ with entries $p(z\mid h)(Q(h,z)-V(h))$, so unbiasedness for all reward tables holds **iff** $w(h)=1$ on every reachable $h$ with at least two possible tokens. (iii) Admissibility is necessary in general: a baseline that reads the sample's own current token is biased (test: bias $0.050$).

**Lemma 0F (Model F).** For a tree edge $e$ from a node $u$ at history $h$ to its child $c$ (token $z$), let $\mathcal G_e$ be generated by $h$ and everything in the tree outside the subtree rooted at $c$ (i.e. excluding $z$ and the descendants of $c$). If $c_e,b_e$ are $\mathcal G_e$-measurable, then
$$\mathbb E\Big[\sum_e\omega(c)\,c_e\,(\bar R_\omega(c)-b_e)\,s(e)\Big]=\sum_{h\in\mathcal H}\mathbb E\Big[\sum_{u\text{ at }h}\ \sum_{c\in\mathrm{ch}(u)}\omega(c)c_e\Big]\nabla_h .$$

*Proof.* Given $\mathcal G_e$, $z\sim p(\cdot\mid h)$ and the subtree below $c$ is a fresh Model-F tree started at $(h,z)$ (this uses that $\nu$ depends on the history only). By induction on depth (many-to-one), $\mathbb E[\bar R_\omega(c)\mid\mathcal G_e,z]=Q(h,z)$. $\omega(c)=\omega(u)/\nu(h)$ is $\mathcal G_e$-measurable. Hence the conditional expectation of the summand is $\omega(c)c_e\sum_zp(z\mid h)s(h,z)(Q(h,z)-b_e)=\omega(c)c_e\nabla_h$ by (F1). $\square$

**Many-to-one identity.** $\mathbb E[\sum_{u\text{ at }h}\omega(u)]=\pi(h)$ (induction: the $\nu(h)$ children of $u$ each carry $\omega(u)/\nu(h)$ and have token $z$ with probability $p(z\mid h)$). Equivalently, a uniformly descending *spine* $\xi$ has $\Pr(\xi=\ell\mid\text{tree})=\omega(\ell)$ and $\tau_\xi\sim p_\theta$.

Verified: `test_e2a_a0_reweighting_lemma` (random admissible $(c,b)$ depending on $h$, $N(h)$ and the other samples' reward sum; error $<10^{-12}$).

### 3. A1 — Regrouping identity and where variance can (not) be removed

**Theorem 1.** For any sample, with $\mathcal E$ the set of distinct observed edges and $\bar R(e)$ the mean reward of the samples through $e$,
$$\frac1G\sum_gR_gS_g=\sum_{e\in\mathcal E}\frac{N(e)}G\,\bar R(e)\,s(e)\qquad\text{(identity of random variables).}$$
In Model F the same holds with $N(e)/G\to\omega(e)$ and $\bar R\to\bar R_\omega$: $\sum_\ell\omega(\ell)R_\ell S_\ell=\sum_e\omega(e)\bar R_\omega(e)s(e)$.

*Proof.* $\sum_gR_g\sum_ts_{g,t}=\sum_es(e)\sum_{g\ni e}R_g=\sum_es(e)N(e)\bar R(e)$. $\square$

So "replace returns by subtree means" with count weights changes nothing. Complete classification of what can change the variance (each item is proven in the section cited):

* **(C1) Subtree means with count weights**: no effect (Theorem 1).
* **(C2) Conditioning on the minimal sufficient statistic $D$** (§7): replaces $N_\tau/G$ by $\mathbb E[N_\tau\mid D]/G$. If the $G$ trajectories are pairwise distinct then $\mathbb E[N_\tau\mid D]=1$ and nothing changes, *however much prefix sharing there is*. In Model I with a black-box reward, genuine Rao–Blackwell gain exists only on events with duplicated complete trajectories.
* **(C3) Baselines built from siblings** (§5): unbiased if leave-one-out; variance effect is instance dependent.
* **(C4) Replacing empirical child frequencies by policy probabilities on observed children**, $\hat g_{\rm obs}=\sum_h\frac{N(h)}G\sum_{z\ \rm observed}\nabla p(z\mid h)\bar R(h,z)$, is **biased**:
 $$\mathbb E[\hat g_{\rm obs}]=\sum_h\pi(h)\sum_zu(h,z)\nabla p(z\mid h)Q(h,z),\quad u(h,z)=1-(1-p(z\mid h))\,(1-\pi(h)p(z\mid h))^{G-1}.$$
 *Proof.* Given $N(h)=k$, token $z$ is observed with probability $1-(1-p_z)^k$ and then $\bar R(h,z)$ has mean $Q(h,z)$; $N(h)\sim\mathrm{Bin}(G,\pi)$ gives $\mathbb E[N]/G=\pi$ and $\mathbb E[N(1-p_z)^N]/G=\pi(1-p_z)(1-\pi p_z)^{G-1}$. $\square$ The weight depends on the action, so this is not a reweighting of histories; dividing each term by the known $u(h,z)$ restores unbiasedness (verified).
* **(C5) Changing the sampling design** (Model F, §6): real savings in tokens and a nested-sampling variance law.

Verified: `test_e2a_a1_regrouping_identity_and_observed_children_bias`.

### 4. A2 — Inclusive subtree-mean TD (Model I)

$\hat g_{\rm incl}=\frac1G\sum_g\sum_t(R_g-\hat V_{\rm incl}(h_{g,t}))s_{g,t}$, with $\hat V_{\rm incl}(h)$ the mean reward of all samples through $h$.

**Theorem 2.**
1. (Bessel identity) $R_g-\hat V_{\rm incl}(h)=(1-\tfrac1{N(h)})(R_g-\hat V_{{\rm LOO},g}(h))$ if $N(h)\ge2$ and $=0$ if $N(h)=1$.
2. $\mathbb E[\hat g_{\rm incl}]=\sum_{h}\pi(h)\,w_G(\pi(h))\,\nabla_h$ with $w_G(\pi)=1-\dfrac{1-(1-\pi)^G}{G\pi}=\dfrac\pi G\sum_{i=0}^{G-2}(G-1-i)(1-\pi)^i$.
3. $w_G(1)=1-1/G$, $w_G(\pi)=\frac{G-1}2\pi+O(\pi^2)$, and $w_G$ is strictly increasing. Hence $\mathbb E[\hat g_{\rm incl}]\parallel\nabla J$ for all reward tables (tabular case) iff $\pi(h)$ is the same for all gradient-carrying histories, e.g. the bandit $L_{\max}=1$ where it is the familiar factor $1-1/G$.
4. (Edge form) $\frac1G\sum_g\sum_t(\hat V(h_{g,t+1})-\hat V(h_{g,t}))s_{g,t}=\hat g_{\rm incl}$ identically, where the child value of a terminal edge is $R(\tau)$.
5. With shared parameters the expectation can have negative inner product with $\nabla J$.

*Proof.* (1) algebra. (2) By (1) the estimator has the form of Lemma 0 with $c_{g,t}=1-1/N(h)$ and the LOO baseline, both functions of $(z_{g,<t},\tau_{-g})$ ($N(h)=1+B$, $B\sim\mathrm{Bin}(G-1,\pi(h))$ counts the other samples through $h$; the value of $b$ when $B=0$ is irrelevant since $c=0$). $\mathbb E\frac1{1+B}=\sum_b\binom{G-1}b\pi^b(1-\pi)^{G-1-b}\frac1{b+1}=\frac1{G\pi}\sum_b\binom G{b+1}\pi^{b+1}(1-\pi)^{G-1-b}=\frac{1-(1-\pi)^G}{G\pi}$. Second form: with $x=1-\pi$, $\frac{1-x^G}{G(1-x)}=\frac1G\sum_{k<G}x^k$, so $w_G=\frac1G\sum_{k=1}^{G-1}(1-x^k)=\frac\pi G\sum_{k=1}^{G-1}\sum_{i<k}x^i$. (3) from the second form (derivative of $\sum_{k}(1-x^k)$ in $\pi$ is positive). (4) Theorem 1 applied to the child term. (5) instance below. $\square$

**Floating point.** The first form of $w_G$ cancels catastrophically as $\pi\to0$ (binary64, $G=2$, $\pi=10^{-9}$: returns $2.83\cdot10^{-8}$ instead of $5\cdot10^{-10}$). The second form is a Horner recursion with nonnegative terms: $\hat w=w(1+\theta)$, $|\theta|\le\gamma_{3G}$, $\gamma_n=nu/(1-nu)$ ($2(G-1)$ Horner operations, at most $G-2$ powers of the rounded $x=\mathrm{fl}(1-\pi)$, two final operations). Tested in binary64 and in 8-significant-bit arithmetic (the (1,8,7) format, round-to-nearest unit roundoff $2^{-8}$; the bound holds a fortiori with the charter's $u=2^{-7}$); the tests assert the tighter observed bounds $4Gu$ and $(2G+1)u$.

**Worked instances** (exact enumeration; tabular unless stated).

| model | $G$ | $\|\mathbb E\hat g_{\rm incl}-\text{law}\|_\infty$ | $\|\mathbb E\hat g_{\rm incl}-\nabla J\|_\infty$ | $\cos(\mathbb E\hat g_{\rm incl},\nabla J)$ |
|---|---|---|---|---|
| $K{=}2,L_{\max}{=}3$, seed 1 | 2 | $7\cdot10^{-18}$ | 0.0473 | 0.956 |
| same | 4 | $2\cdot10^{-16}$ | 0.0237 | 0.974 |
| $K{=}3,L_{\max}{=}3$, seed 1 | 3 | $9\cdot10^{-17}$ | 0.0291 | 0.909 |
| scalar shared parameter, seed 14, scale 1.5 | 2 | $7\cdot10^{-18}$ | — | $-1$: $\mathbb E\hat g_{\rm incl}=-0.03779$, $\nabla J=+0.03637$ |

**Remark (two unbiased repairs).** (a) Node-wise Bessel factor $N(h)/(N(h)-1)$ plus a fallback on singleton nodes: this is exactly the LOO-sibling TD of §5. (b) Horvitz–Thompson: divide the $(g,t)$ term by the known $w_G(\pi(h_{g,t}))$; unbiased by Lemma 0 since $\mathbb E[c]=1$, gives zero credit to unshared nodes and multiplies the inclusive term of a rare shared node by $1/w_G\approx2/((G-1)\pi)$ (heavy tails; see the table in §5).

Verified: `test_e2a_a2_inclusive_td_weight_law`, `test_e2a_exact_rational_end_to_end` (law holds with error exactly 0 in rational arithmetic).

### 5. A3 — LOO-sibling TD (Model I)

$\hat g_{\rm sib}=\frac1G\sum_g\sum_t(R_g-b_{g,t})s_{g,t}$, $b_{g,t}$ = mean reward of the *other* samples through $h_{g,t}$ if $N(h_{g,t})\ge2$; otherwise a fallback: **zero** ($b=0$) or **parent** (the LOO-sibling baseline of the nearest ancestor shared with another sample; the root is shared whenever $G\ge2$).

**Theorem 3.** For $G\ge2$ and either fallback, $\mathbb E[\hat g_{\rm sib}]=\nabla J$ exactly. Moreover:
1. (Edge form) the total coefficient of $s(e)$, $e=(h\to c)$, is $\frac{N(c)}G\cdot\frac{N(h)}{N(h)-1}(\bar R(c)-\bar R(h))$ when $N(h)\ge2$: the inclusive TD times the Bessel factor.
2. A shared unary step (all $N(h)\ge2$ samples through $h$ take the same token) has coefficient exactly $0$.
3. $G=2$: parent-fallback sibling TD $\equiv$ group LOO, sample by sample.
4. Parent fallback is invariant under $R\mapsto R+{\rm const}$ (zero estimator for constant rewards); zero fallback is not.
5. If $R$ is a function of the first token only, every shared node at $t\ge2$ contributes exactly $0$.

*Proof.* $b_{g,t}$ is a function of $(z_{g,<t},\tau_{-g})$ in both cases (which other samples pass through $h$, and their rewards), so Lemma 0 with $c\equiv1$ applies. (1) $\sum_{g\ni e}(R_g-\frac{\Sigma(h)-R_g}{N(h)-1})=\frac{N(h)\Sigma(c)-N(c)\Sigma(h)}{N(h)-1}$ with $\Sigma$ the reward sums. (2) is (1) with $c$ carrying all of $h$'s samples. (3) with $G=2$ a node is shared by both samples or the fallback returns the other sample's reward. (4) all baselines are averages of rewards. (5) siblings at $t\ge2$ share the first token, hence the reward. $\square$

**Exact variances** ($K=2$, $L_{\max}=3$, model seed 7, logit scale 1, $G=4$; exact enumeration of all 3060 multisets). `oracle J` is the single-sample estimator with the unknown constant baseline $J$; `incl/HT` is repair (b) of §4.

| reward table | plain | oracle $J$ | group LOO | sibling, zero fb | **sibling, parent fb** | incl/HT |
|---|---|---|---|---|---|---|
| i.i.d. uniform | 0.07349 | 0.02240 | **0.03095** | 0.04318 | 0.03346 | 0.05214 |
| function of first token | 0.05861 | 0.01162 | 0.01715 | 0.01584 | 0.01244 | **0.00692** |
| function of last token | 0.16222 | 0.05888 | **0.08168** | 0.10328 | 0.09624 | 0.19394 |
| constant 0.7 | 0.17605 | 0 | 0 | 0.03625 | 0 | 0 |

Same model at $G=3$: uniform 0.04697 vs 0.04977 (group vs sibling-parent), first token 0.02655 vs 0.02291, last token 0.12411 vs 0.13787. Peaked policy (scale 2.5, $G=4$), first token: 0.01416 vs 0.01082.

**When it helps / hurts.** Proven facts: Theorem 3(2,3,5) and the table. Reading: the sibling mean estimates $V(h)$ from $N(h)-1$ samples while the group mean estimates $J$ from $G-1$. It helps when $V(h)$ varies across prefixes by more than the extra noise of the smaller sibling set (reward fixed early, peaked policy so that $G\pi(h)\gg1$): $-27\%$ on the first-token table. It hurts when $V(h)\approx J$ on the histories that carry the gradient (reward fixed late): $+18\%$ on the last-token table; on unstructured tables $+8\%$. The zero fallback should not be used. **GAP**: no closed-form necessary-and-sufficient criterion is proven; the per-node comparison "$(V(h)-b^*(h))^2+\sigma^2(h)/(N(h)-1)$ versus $(J-b^*(h))^2+\sigma_R^2/(G-1)$", with $b^*(h)=\mathbb E[R\|s\|^2\mid h]/\mathbb E[\|s\|^2\mid h]$, is a heuristic that ignores cross-step and cross-sample covariances.

Verified: `test_e2a_a3_loo_sibling_unbiased_and_exact_variances` (table values asserted to $6\cdot10^{-6}$).

### 6. A4 — Model F (designed forking)

**Theorem 4.**

**(i) Tree-uniform is unbiased.** For every history-dependent $\nu$: $\mathbb E[\sum_\ell\omega(\ell)f(\tau_\ell)]=\mathbb E_{p}f$ for every $f$; in particular $\hat J_\omega=\sum_\ell\omega(\ell)R_\ell$ and $\hat g_\omega=\sum_\ell\omega(\ell)R_\ell S_\ell$ are unbiased. With baselines,
$$\hat g_{\rm F}=\sum_e\omega(c)\,(\bar R_\omega(c)-b_e)\,s(e)$$
is unbiased whenever $b_e$ is $\mathcal G_e$-measurable; in particular for the LOO-sibling baseline $b_e=\frac1{\nu-1}\sum_{c'\ne c}\bar R_\omega(c')$ at forks, with the baseline of the nearest fork ancestor inherited on unary steps (0 above the first fork). At a fork the edge coefficient is $\frac{\omega(u)}{\nu-1}(\bar R_\omega(c)-\bar R_\omega(u))$.
*Proof.* Spine argument (§2) for the first claim; Lemma 0F with $c_e\equiv1$ and $\sum_{c}\omega(c)=\omega(u)$, $\mathbb E\sum_{u\text{ at }h}\omega(u)=\pi(h)$ for the second. $\square$
*Non-adapted rules are biased*: "draw a second child only if the first child's reward is 0" gives $\mathbb E\hat J=q+(1-q)q/2\ne q$.

**(ii) Inclusive TD (corrected statement).** $\hat g_{\rm F,incl}=\sum_e\omega(c)(\bar R_\omega(c)-\bar R_\omega(u))s(e)$ satisfies
$$\mathbb E[\hat g_{\rm F,incl}]=\sum_{h\in\mathcal H}\pi(h)\Big(1-\frac1{\nu(h)}\Big)\nabla_h .$$
*Proof.* $\bar R_\omega(c)-\bar R_\omega(u)=(1-\frac1\nu)(\bar R_\omega(c)-b_e^{\rm LOO})$ for $\nu\ge2$ and $=0$ for $\nu=1$; apply Lemma 0F with $c_e=1-1/\nu(h)$. $\square$
Consequently every non-forking decision ($\nu(h)=1$) is *dropped*. The expectation is a pure rescaling of $\nabla J$ for all rewards iff $\nu(h)\equiv n\ge2$ on all reachable histories with $\nabla_h\ne0$ (a full $n$-ary tree); this is exact in the tabular parametrisation, and with shared parameters "if" always holds while "only if" can fail only through accidental cancellation between histories. The conjectured "iff $\nu$ is constant over all forks" is **false**: with a single fork level ($\nu=3$ at depth 1, $\nu=1$ elsewhere; $K=2,L_{\max}=3$, seed 2) the law holds to $1.4\cdot10^{-17}$ and $\cos(\mathbb E\hat g,\nabla J)=0.699$; in a shared-parameter model with $\nu(\varnothing)=\nu(a)=2$ the cosine is $-0.493$. For $\nu\equiv2$ everywhere, $\mathbb E\hat g=\frac12\nabla J$ exactly.

**(iii) Leaf-uniform weighting.** Let $M$ be the number of leaves and $\hat g_{\rm leaf}=\frac1M\sum_\ell R_\ell S_\ell$. Then
$$\mathbb E[\hat g_{\rm leaf}]=\sum_\tau p(\tau)\lambda(\tau)R(\tau)S(\tau),\qquad\lambda(\tau)=\Big(\prod_{t\le L(\tau)}\nu(\tau_{<t})\Big)\,\mathbb E\Big[\frac1M\,\Big|\,\text{spine}=\tau\Big],\qquad\sum_\tau p(\tau)\lambda(\tau)=1,$$
and likewise $\mathbb E[\frac1M\sum_\ell R_\ell]=\sum_\tau p\lambda R$. Given the spine, $M=1+$ the leaf counts of the $\nu(\tau_{<t})-1$ off-spine sibling subtrees at each step (independent Model-F trees).
*Proof.* $\frac1M\sum_\ell f_\ell=\sum_\ell\omega(\ell)\frac{f_\ell}{M\omega(\ell)}=\mathbb E[\frac{f_\xi}{M\omega(\xi)}\mid\text{tree}]$, $\tau_\xi\sim p$, and $\omega(\xi)=\prod_t\nu(\tau_{<t})^{-1}$ is a function of $\tau_\xi$. $\square$
Leaf-uniform coincides with tree-uniform (hence is unbiased) when all leaves of every tree have the same $\omega$, e.g. a single fork level. Otherwise it over-weights heavily forked regions. *This is not only a matter of history-dependent $\nu$*: with $\nu\equiv2$ everywhere and a stop action, branches that stop early have fewer leaves and $\hat J_{\rm leaf}$ is biased ($-0.0091$ on $K=2,L_{\max}=2$, seed 2). **GAP**: equal leaf weights are sufficient for $\lambda\equiv1$; necessity is not proven.
*Minimal example.* Root $\nu=2$; token $a$ (prob. $\tfrac12$) forks again ($\nu=2$) and every leaf below has $R=1$; token $b$ stops with $R=0$. $J=\tfrac12$. Leaf-uniform: $(a,a)\mapsto1$, $(a,b)\mapsto\tfrac23$, $(b,b)\mapsto0$, so $\mathbb E\hat J_{\rm leaf}=\tfrac14+\tfrac12\cdot\tfrac23=\tfrac7{12}$, bias $\tfrac1{12}=\tfrac13p_ap_b(V_a-V_b)$; $\lambda(a\cdot)=1+p_b/3$, $\lambda(b)=1-p_a/3$.

**(iv) Balanced two-level tree.** $m$ i.i.d. prefixes $H_i$ (first $d$ tokens, or the whole trajectory if it stops earlier), $n$ i.i.d. continuations each. Write $S_{\rm pre}(h)$ for the score of the prefix, $S^c=S-S_{\rm pre}$, $X=R\,S$, $\nabla V(h)=\mathbb E[R\,S^c\mid h]$.

1. $\operatorname{Var}\hat J=\frac1m(\sigma_B^2+\sigma_W^2/n)$, $\sigma_B^2=\operatorname{Var}V(H)$, $\sigma_W^2=\mathbb E\operatorname{Var}(R\mid H)$.
2. Baseline-free gradient $\hat g=\frac1{mn}\sum_{ij}X_{ij}$: $\operatorname{Var}\hat g=\frac1m(A+B/n)$ with $A=\operatorname{tr}\operatorname{Cov}(V(H)S_{\rm pre}(H)+\nabla V(H))$ (prefix level) and $B=\mathbb E\operatorname{tr}\operatorname{Cov}(X\mid H)$ (continuation level).
3. Fork-LOO gradient, $Y_i=S_{\rm pre}(H_i)(\bar R_i-b_0)+\frac1n\sum_j(R_{ij}-\bar R_{i,-j})S^c_{ij}$, $\hat g=\frac1m\sum_iY_i$ ($n\ge2$):
 $$\operatorname{Var}\hat g=\frac1m\Big(A_{b_0}+\frac{B'}n+\frac K{n(n-1)}\Big),$$
 $A_{b_0}=\operatorname{tr}\operatorname{Cov}((V(H)-b_0)S_{\rm pre}(H)+\nabla V(H))$, $B'=\mathbb E\operatorname{tr}\operatorname{Cov}(S_{\rm pre}R+(R-V(H))S^c\mid H)$ (the single-sample variance with the *oracle* baseline $V(h)$ on the continuation), $K=\mathbb E[2\zeta_2(H)]-B'\ge0$, $\zeta_2(h)=\operatorname{tr}\operatorname{Cov}(\psi(\tau,\tau')\mid h)$, $\psi=\tfrac12S_{\rm pre}(R+R')+\tfrac12(R-R')(S^c-S^{c\prime})$.
4. Root-LOO + fork-LOO (prefix baseline = mean of the other groups' $\bar R$): $\operatorname{Var}\hat g=\frac{4\zeta_1^{g}}m+\frac{2\zeta_2^{g}-4\zeta_1^{g}}{m(m-1)}$ with $4\zeta_1^{g}$ = the bracket of item 3 at $b_0=J$ and $\zeta_2^{g}=\operatorname{tr}\operatorname{Cov}\Phi(Z,Z')$, $\Phi=\tfrac12[Y^0+Y^{0\prime}-S_{\rm pre}\bar R'-S_{\rm pre}'\bar R]$.
5. History-dependent width $n(h)$ (legal by (i)), baseline-free: $\operatorname{Var}\hat g=\frac1m(A+\sum_h\pi_hB_h/n_h)$.

*Proof.* (1),(2),(5): law of total variance given $H$; the $n$ continuations are conditionally i.i.d. and $\mathbb E[X\mid H=h]=V(h)S_{\rm pre}(h)+\nabla V(h)$. (3): given $H=h$, $Y+b_0S_{\rm pre}=\frac1{n(n-1)}\sum_{j\ne k}\psi(\tau_j,\tau_k)$ is a U-statistic of order 2 (symmetrise $(R_j-R_k)S^c_j$), so by Hoeffding's formula $\operatorname{Var}(Y\mid h)=\frac{4\zeta_1}n+\frac{2\zeta_2-4\zeta_1}{n(n-1)}$ with $\psi_1(\tau)=\mathbb E[\psi\mid\tau]=\tfrac12[S_{\rm pre}(R+V)+(R-V)S^c+\nabla V]$, i.e. $4\zeta_1=\operatorname{tr}\operatorname{Cov}(S_{\rm pre}R+(R-V)S^c\mid h)$; $\zeta_2\ge2\zeta_1$ gives $K\ge0$. The conditional mean is $(V-b_0)S_{\rm pre}+\nabla V$. (4): $\hat g$ is a U-statistic of order 2 over groups with kernel $\Phi$, $\mathbb E[\Phi\mid Z]=\tfrac12[(\bar R-J)S_{\rm pre}+U]+{\rm const}$. $\square$

**Cost-optimal $n$.** Token cost per group $c_p+nc_c$, $c_p=\mathbb E\min(L,d)$, $c_c=\mathbb E(L-d)^+$; with budget $C$, $m=C/(c_p+nc_c)$ and one minimises $f(n)=v(n)(c_p+nc_c)$.
* $v=A+B/n$ (items 1, 2): $n^*=\sqrt{\frac BA\cdot\frac{c_p}{c_c}}$, the classical nested-sampling form, **with $(A,B)$ the components of $X=RS$, not of $R$**. Exact integer rule: the smallest $n\ge1$ with $n(n+1)\ge Bc_p/(Ac_c)$ (because $f(n+1)-f(n)=Ac_c-Bc_p/(n(n+1))$).
* $v=A_{b_0}+B'/n+K/(n(n-1))$ (item 3): $f$ is convex on $(1,\infty)$ and $n^*$ is the unique root of $A c_c\,n^2(n-1)^2=B'c_p(n-1)^2+K\,(n^2c_c+(2n-1)c_p)$. Since $f'<0$ at the classical point, $n^*_{\rm LOO}>\sqrt{B'c_p/(A_{b_0}c_c)}$ whenever $K>0$: **the classical formula is only a lower bound.**
* Item 5 (relaxed, real $n_h$): by Cauchy–Schwarz $f\ge(\sqrt{Ac_p}+\sum_h\pi_h\sqrt{B_hc_h})^2$ with equality iff $n^*(h)=\sqrt{B_hc_p/(Ac_h)}$ (Neyman allocation); this is never worse than the best constant $n$, $(\sqrt{Ac_p}+\sqrt{\bar B\bar c})^2$.

**Worked instance** ($K=2$, $L_{\max}=3$, $d=1$, seed 3): $\sigma_B^2=0.04283$, $\sigma_W^2=0.04513$, $A=0.21483$, $B=0.20503$, $A_J=0.04000$, $B'=0.04988$, $K=0.04816$, $c_p=1$, $c_c=1.3382$.

| $n$ | $\operatorname{Var}\hat J$ (enum = law) | plain grad (enum = law) | fork-LOO grad (enum = law) |
|---|---|---|---|
| 1 | 0.087967 | 0.419851 | — |
| 2 | 0.065399 | 0.317338 | 0.089018 |
| 3 | 0.057877 | 0.283167 | 0.064654 |
| 4 | 0.054116 | 0.266082 | 0.056484 |

$n^*$: $\hat J$ 0.887, plain gradient 0.845 (integer optimum 1 for both), fork-LOO: classical 0.965 but true 2.454 (integer optimum 3). Second instance ($K=3$, seed 5): $\hat J$ 2.10, plain 1.26, fork-LOO classical 3.35 vs true 5.02 (integer 5). The optimal fork width differs between the value estimator and the gradient estimator. Double-LOO ($K=2,L_{\max}=2$, $n=2$): enumerated 0.01348728 ($m=2$), 0.00754066 ($m=3$) = Hoeffding law.

Verified: `test_e2a_a4_model_f_tree_uniform_inclusive_and_leaf_uniform`, `test_e2a_a4_two_level_variance_decomposition_and_nstar`.

### 7. A5 — Exact Rao–Blackwellisation in Model I

**Theorem 5.** Assume (R-det), $p_\theta$ known, $R$ unknown.

**(a) Sufficiency.** $(D,R|_D)$ is minimal sufficient for $R$; given $D$ the multiplicities follow the positive multinomial law $\Pr(N=n\mid D)=\frac{G!}{W(D)}\prod_{\tau\in D}\frac{p_\tau^{n_\tau}}{n_\tau!}$ ($n_\tau\ge1$, $\sum n_\tau=G$), $W(D)=G!\,[x^G]\prod_{\tau\in D}(e^{p_\tau x}-1)=\Pr(\text{support}=D)$, which does not involve $R$. (More is true: the whole vector of trajectories is ancillary; the statistic is *not* complete, so Lehmann–Scheffé does not apply; see §8.)
*Proof.* The likelihood of the data $(\tau_g,r_g)_g$ is $\prod_gp(\tau_g)\cdot\mathbf 1\{r_g=R(\tau_g)\ \forall g\}$; as a function of $R$ it depends on the data only through $(D,r|_D)$ (factorisation), and it determines $(D,r|_D)$ (minimality). The conditional law of the ordered sample given $D$ is $\prod_gp(\tau_g)/W(D)$ on tuples with support $D$; counting tuples with given multiplicities gives the multinomial coefficient. $\square$

**(b) Conditional moments (corrected normalisation).** With $F=\prod_{\tau'\in D}(e^{p_{\tau'}x}-1)$,
$$\mathbb E[N_\tau\mid D]=\frac{p_\tau\,[x^{G-1}]\,e^{p_\tau x}\prod_{\tau'\ne\tau}(e^{p_{\tau'}x}-1)}{[x^G]F},\qquad
\mathbb E[N_\tau N_{\tau'}\mid D]=\frac{p_\tau p_{\tau'}[x^{G-2}]e^{(p_\tau+p_{\tau'})x}\prod_{\tau''\ne\tau,\tau'}(e^{p_{\tau''}x}-1)}{[x^G]F}\ (\tau\ne\tau'),$$
$$\mathbb E[N_\tau(N_\tau-1)\mid D]=\frac{p_\tau^2[x^{G-2}]e^{p_\tau x}\prod_{\tau'\ne\tau}(e^{p_{\tau'}x}-1)}{[x^G]F}.$$
*Proof.* $\sum_{n\ge1}n\frac{p^nx^n}{n!}=px\,e^{px}$ and $\sum_{n\ge1}n(n-1)\frac{p^nx^n}{n!}=p^2x^2e^{px}$; insert into the exponential generating function of (a). $\square$
The conjectured prefactor "$G\,p_\tau/G!$" is wrong by the factor $1/(G-1)!$ (for $k=1$ it gives $G/(G-1)!$ instead of $G$). Sanity: $\sum_\tau\mathbb E[N_\tau\mid D]=G$ because $\sum_\tau p_\tau e^{p_\tau x}\prod_{\tau'\ne\tau}(\cdot)=F'$. $k=2$: $\mathbb E[N_1\mid D]=Gp_1\frac{(p_1+p_2)^{G-1}-p_1^{G-1}}{(p_1+p_2)^G-p_1^G-p_2^G}$. $k=G$: all equal 1. $k=1$: $G$.

**(c) Scale invariance.** Replacing all $p_\tau$, $\tau\in D$, by $cp_\tau$ multiplies numerators and denominators by $c^G$: only ratios inside $D$ matter (normalise to $q_\tau=p_\tau/\sum_Dp$; tested with a factor $10^{-30}$).

**(d) RB estimators.**
$$\hat g_{\rm RB}=\mathbb E\Big[\frac1G\sum_gR_gS_g\,\Big|\,D\Big]=\sum_{\tau\in D}\frac{\mathbb E[N_\tau\mid D]}G\,R(\tau)S(\tau).$$
For the group-LOO estimator $\frac1G\sum_g(R_g-\frac{T-R_g}{G-1})S_g$ with $T=\sum_gR_g$:
$$\hat g_{\rm RB\text-LOO}=\sum_{\tau\in D}\Big(\frac{\mathbb E[N_\tau\mid D]R_\tau}{G-1}-\frac{\mathbb E[N_\tau T\mid D]}{G(G-1)}\Big)S(\tau),\quad\mathbb E[N_\tau T\mid D]=\sum_{\tau'\ne\tau}R_{\tau'}\mathbb E[N_\tau N_{\tau'}\mid D]+R_\tau\mathbb E[N_\tau^2\mid D].$$

**(e) Variance dominance.** For every reward table, $\operatorname{Cov}(\hat g_{\rm naive})-\operatorname{Cov}(\hat g_{\rm RB})=\mathbb E\operatorname{Cov}(\hat g_{\rm naive}\mid D)\succeq0$; the same holds for the RB version of any estimator. Equality for the naive estimator holds **iff** $G\le2$ or $R(\tau)S(\tau)$ is the same vector for all $\tau$ in the support (then both variances are 0).
*Proof.* Law of total covariance. If $G\ge3$ and $x_\tau:=R_\tau S_\tau\ne x_{\tau'}$ for two support points, the event $D=\{\tau,\tau'\}$ has positive probability, $N_\tau$ is non-degenerate on it, and $\hat g_{\rm naive}=\frac1G(N_\tau(x_\tau-x_{\tau'})+Gx_{\tau'})$ varies. For $G\le2$ the multiplicities are determined by $D$. $\square$
Two further facts: (1) if all $G$ trajectories are distinct, $\hat g_{\rm RB}=\hat g_{\rm naive}$ (prefix sharing alone gives nothing); (2) at $G=3$ the group-LOO estimator is already a function of $D$ (for $D=\{a,b\}$ both multiplicity patterns give $\frac13(R_a-R_b)(S_a-S_b)$), so RB changes it only for $G\ge4$.

**(f) Algorithm, $O(kG^2)$, nonnegative terms only.** Normalise $q$. With $f_i(x)=(e^{q_ix}-1)/x$ and $e_i(x)=e^{q_ix}$ truncated at degree $\delta=G-k$ (coefficients $q_i^{n+1}/(n+1)!$ and $q_i^n/n!$ by recurrence):
1. prefix products $P_j=\prod_{i<j}f_i$ and suffix products $Q_j=\prod_{i>j}f_i$ ($2k$ truncated convolutions);
2. $\mathbb E[N_j\mid D]=q_j\,[x^\delta](e_j\cdot P_jQ_j)\,/\,[x^\delta]P_{k+1}$ (one convolution and one dot product per $j$).
All series have nonnegative coefficients, so there is no cancellation. Second moments needed by RB-LOO: run the same recursion over dual numbers $a+\beta b$, $\beta^2=0$, with factors $f_i+\beta R_iq_ie_i$; the $\beta$-part of the leave-one-out product gives $\sum_{l\ne j}R_l\mathbb E[N_jN_l\mid D]$ and $\mathbb E[N_j^2\mid D]=\mathbb E[N_j\mid D]+q_j^2[x^{\delta-1}](e_jP_jQ_j)/[x^\delta]P_{k+1}$. Cost: at most $3k(\delta+1)(\delta+2)+2k(\delta+1)+4k\delta+2k$ flops for the first moments (instrumented maximum over $k$: 80, 392, 2356 flops for $G=4,8,16$), about three times that with the dual part.

**(g) Rounding.** If the $q_i$ are exactly representable and no under/overflow occurs, the computed first moments satisfy $\widehat{\mathbb E[N_j\mid D]}=\mathbb E[N_j\mid D](1+\theta)$, $|\theta|\le\gamma_M$, $M=2k(3(G-k)+1)+2$.
*Proof.* Every quantity is a sum of products of nonnegative numbers, so relative errors accumulate multiplicatively: series coefficients carry $\le2\delta$ factors $(1+\epsilon)$; a truncated convolution adds $\le\delta+1$ (one product, $\le\delta$ additions); a product of $j$ factors carries $\le2\delta+(j-1)(3\delta+1)$; the leave-one-out product, the dot product with $e_j$ and the denominator each carry $\le k(3\delta+1)$; two final operations. $\square$
binary64, $G=16$: $M\le402$, $\gamma_M<5\cdot10^{-14}$. In 8-significant-bit arithmetic the observed error is at most $2.3u$ on the tested instances. By contrast the inclusion–exclusion form $W=\sum_{S\subseteq D}(-1)^{k-|S|}(\sum_Sq)^G$ is useless: at 8 bits with $q=(\frac{31}{32},\frac1{64},\frac1{64})$, $G=4$ it returns $(0,0.75,0.75)$ for the true $(1.969,1.016,1.016)$ while the series recursion is exact; in binary64 with $k=12$, $G=16$, $q\propto(1,10^{-3},\dots,10^{-3})$ it returns 14.71 for the true 4.9726 (checked against an independent exact rational formula). **GAP**: no formal bound is written for the dual-number part (same structure, roughly $3M$), and the final RB-LOO weight contains one unavoidable subtraction.

**Size of the gain** (exact): $K=2,L_{\max}=3$, seed 21: $G=3$: naive 0.10595 → RB 0.10176; $G=4$: 0.07947 → 0.07332, group-LOO 0.03073 → RB-LOO 0.02986. Short model ($K=2,L_{\max}=2$, $G=5$, seed 21, logit scale 1; 97% probability of at least one duplicate): 0.08312 → 0.06316 and 0.01438 → 0.01275. For long sequences duplicates are rare and the gain vanishes.

Verified: `test_e2a_a5_rb_closed_form_exact_rationals` (formulas equal brute-force conditional moments as exact rationals), `test_e2a_a5_rb_variance_dominance_and_loo_extension`, `test_e2a_a5_low_precision_nonnegative_series_vs_inclusion_exclusion`.

### 8. A6 — There is no minimum-variance estimator; what replaces it

**Theorem 6.**

**(a) No UMVUE (Basu-type argument).** For any reference table $R^\circ$, $\delta_{R^\circ}=\nabla J(R^\circ)+\frac1G\sum_g(R_g-R^\circ(\tau_g))S_g$ is unbiased for every $R$ and has variance $0$ at $R=R^\circ$. A uniformly minimum-variance unbiased estimator $\delta^*$ would therefore satisfy $\delta^*=\nabla J(R^\circ)$ a.s. under every $R^\circ$. Take $R^\circ,R^{\circ\prime}$ that agree on some $D$ with $\Pr(D)>0$ and have different gradients (possible whenever $D\ne\mathcal T$ and some unobserved trajectory has $p\,S\ne0$): on that event $\delta^*$ sees the same data and must equal two different vectors. Contradiction. $\square$
Explicit pair: constant baselines $b=0$ and $b=1$ (both Rao–Blackwellised): at $R\equiv0$ the variances are $(0,\,0.403)$, at $R\equiv1$ they are $(0.403,\,0)$; on a table uniform in $[0,0.2]$: $(0.0050,0.326)$; uniform in $[0.8,1]$: $(0.323,0.0060)$ ($K=2,L_{\max}=3$, $G=3$, seed 21).

**(b) The Horvitz–Thompson distinct-set estimator is admissible.** With $P_\tau=1-(1-p_\tau)^G$ and a constant $b\in[0,1]$,
$$\hat g_{\rm HT}(b)=\sum_{\tau\in D}\frac{p_\tau}{P_\tau}(R_\tau-b)S_\tau$$
is unbiased, has zero variance at $R\equiv b$, and no unbiased estimator has variance $\le$ everywhere with strict inequality somewhere.
*Proof (Godambe–Joshi induction).* Unbiased: $\mathbb E\mathbf 1\{\tau\in D\}=P_\tau$ and $\sum_\tau p_\tau S_\tau=0$. Let $\delta=\hat g_{\rm HT}(b)+h$ be unbiased with variance $\le$ everywhere; then $\mathbb E_Rh=0$ and $\mathbb E_R\|h\|^2+2\mathbb E_R\langle h,\hat g_{\rm HT}\rangle\le0$ for all $R$. Induct on $k=\#\{\tau:R_\tau\ne b\}$. $k=0$: $\hat g_{\rm HT}=0$, so $h=0$ a.s. Step: let $U=\{R\ne b\}$, $|U|=k$. On samples with $D\not\supseteq U$ the data coincide with data from a table with fewer than $k$ deviations, so $h=0$. On $D\supseteq U$, $\hat g_{\rm HT}=\sum_{\tau\in U}\frac{p_\tau}{P_\tau}(R_\tau-b)S_\tau$ is a constant $c$, so $\mathbb E\langle h,\hat g_{\rm HT}\rangle=\langle\mathbb Eh,c\rangle=0$ and therefore $\mathbb E\|h\|^2\le0$. $\square$

**(c) Bayes optimality in the linear class.** Among unbiased estimators $\sum_{\tau\in D}\beta(\tau,\text{sample})(R_\tau-\mu)$ (unbiased iff $\mathbb E[\beta(\tau)\mathbf 1_{\tau\in D}]=p_\tau S_\tau$), the prior-averaged variance under any prior with uncorrelated $R_\tau$ of common mean $\mu$ equals $\sum_\tau\sigma_\tau^2\mathbb E[\|\beta(\tau)\|^2\mathbf 1_{\tau\in D}]-{\rm const}$, which by Cauchy–Schwarz is minimised uniquely by $\beta=p_\tau S_\tau/P_\tau$, i.e. by $\hat g_{\rm HT}(\mu)$. In particular $\hat g_{\rm HT}(0)$ has variance $\le$ that of $\hat g_{\rm RB}$ on every one-hot reward table.

**(d) $\hat g_{\rm RB}$ is not admissible in general (refutes reading A5 as an admissibility statement).** Both variances are quadratic forms $R^\top A\,R$. For the uniform 3-armed tabular softmax bandit ($p=(\frac13,\frac13,\frac13)$, $L_{\max}=1$) with $G=3$, the matrix $A_{\rm RB}-A_{\rm HT}$ has leading principal minors $\frac{46}{4617}>0$, $5.7\cdot10^{-5}>0$, $2.8\cdot10^{-7}>0$ in exact rational arithmetic, hence is positive definite: $\hat g_{\rm HT}(0)$ has strictly smaller variance than $\hat g_{\rm RB}$ for **every** nonzero reward vector (signed ones included). For $p=(\frac12,\frac14,\frac14)$ the difference is indefinite (neither dominates). In random sequence models the difference is typically indefinite with a small negative part (eigenvalue range $[-2\cdot10^{-4},1.3\cdot10^{-2}]$ for $K=2,L_{\max}=3,G=4$, seed 21).

**(e) What "the exact minimum-variance Rao–Blackwellised estimator" can mean.** (1) RB is a map: $\delta\mapsto\mathbb E[\delta\mid D]$ never increases variance, for every reward table, and it has the closed form of §7 for the naive and group-LOO estimators. (2) No uniformly best estimator exists. (3) Admissible and Bayes-optimal choices exist and are of Horvitz–Thompson type; they are not the RB of the naive estimator. (4) Practical ranking is table dependent (exact, same model, $G=3$): unstructured rewards in $[0,1]$: HT($\tfrac12$) 0.0296 < RB-LOO 0.0461 < HT(0) 0.120 < RB 0.131; rewards in $[0.8,1]$: RB-LOO 0.0020 < HT($\tfrac12$) 0.0571 < HT(0) 0.289.

A further D-measurable, unbiased and shift-invariant estimator (verified): the pairwise HT form $\hat g_{\rm pair}=\sum_{\tau<\tau'\in D}\frac{p_\tau p_{\tau'}}{P_{\tau\tau'}}(R_\tau-R_{\tau'})(S_\tau-S_{\tau'})$, $P_{\tau\tau'}=1-(1-p_\tau)^G-(1-p_{\tau'})^G+(1-p_\tau-p_{\tau'})^G$ (unbiased because $\tfrac12\sum_{\tau,\tau'}p_\tau p_{\tau'}(R_\tau-R_{\tau'})(S_\tau-S_{\tau'})=\mathbb E[RS]-\mathbb E R\,\mathbb E S=\nabla J$). Its variance is within a few percent of RB-LOO on all tables tried, with no uniform ordering.

Verified: `test_e2a_a6_no_umvue_ht_admissible_rb_inadmissible`.

### 9. A7 — Two-pass tree algorithm, counts, crossover

**Input.** The tree in pre-order arrays (`parent[v] < v`), radix-compressed: one node per fork or leaf, `seg[v]` = number of tokens on the edge into $v$; leaf rewards. In Model F the sampler produces this for free. In Model I it must be built from the $N$ sequences, which reads every token once ($\Theta(N\bar L)$ integer comparisons, no floating point).

**Model I (LOO-sibling TD with parent fallback; inclusive TD as a by-product).**
```
pass 1 (v = V-1 .. 1):   cnt[parent[v]] += cnt[v];  sum[parent[v]] += sum[v]             # 2 flops / edge
per internal u:          inv[u] = 1 / ((cnt[u]-1) * G)                                  # 3 flops / internal
pass 2 (v = 1 .. V-1):   coef[v] = (sum[v]*cnt[u] - cnt[v]*sum[u]) * inv[u], u=parent[v] # 4 flops / edge
                         tail[v] = (cnt[v] == 1)
estimator = sum_v coef[v] * ( s(first token of v) + tail[v] * sum of the other seg[v]-1 token scores )
inclusive TD coefficient = coef[v] * (cnt[u]-1)/cnt[u]  (first token only)
```
Correctness is Theorem 3(1,2) plus the observation that on a singleton tail the fallback baseline is the LOO baseline at the branching node, so the coefficient is constant along the tail. Exact count: $6E_r+3I$ flops ($E_r$ radix edges, $I$ internal nodes); $E_r\le2D-1$, $I\le D\le N$ ($D$ distinct trajectories; the root may be unary), hence $\le15N-6$ flops **independent of the sequence length**. Loss assembly adds $2E_r+T_{\rm tail}$ ($T_{\rm tail}$ = tokens on singleton tails after the first). Workspace 37 bytes per radix node. Flat per-(sample, step) computation with a hash table of prefix statistics: $7$ flops per cell plus $2$ for assembly, $9N\bar L$ in total, 8 bytes per cell.

**Model F (tree-uniform LOO-sibling).**
```
pass 1 (v = V-1 .. 0):   if nchild[v] > 1: mean[v] /= nchild[v];   if v > 0: mean[parent[v]] += mean[v]
pass 2 (v = 0 .. V-1):   coef[v] = fac[u] * (mean[v] - mean[u])        (u = parent[v], nchild[u] >= 2)
                         coef[v] = coef[u]                             (unary u: inherited baseline)
                         fac[v] = w/(nchild[v]-1);  omega[v] = w/nchild[v]   (w = weight of v)
estimator = sum_v coef[v] * (sum of token scores on edge v)
```
Exact count $3E_r+4I$ flops (unary copies are free), 44 bytes per node; assembly $E_{\rm tok}+E_r$.

**Balanced two-level design** ($N=mn$ leaves, prefix $d$ tokens, total length $L$): $E_r=m+N$, $I=1+m$, $E_{\rm tok}=md+N(L-d)$; tokens saved $=N\,d\,(1-1/n)$. Tree flops $E_{\rm tok}+4E_r+4I$; flat flops $2NL+5N+6m+4$; tree bytes $44(1+m+N)$; flat bytes $8NL+8N+24m$. Sharded execution with whole groups per shard needs $4P$ wire scalars for the root-level LOO (each shard sends (sum of group means, count), receives (total, $m$)); none if the prefix baseline is a constant.

Table for $n=8$, $L=64$, $d=32$ (all entries produced by `_e2a_complexity_table()`; the $N=1024$ row is checked against instrumented counters):

| $N$ | tokens flat | tokens tree | saved | flops flat | flops tree | bytes flat | bytes tree | score terms flat / tree |
|---|---|---|---|---|---|---|---|---|
| 1024 | 65 536 | 36 864 | 43.75% | 136 964 | 41 988 | 535 552 | 50 732 | 65 536 / 1 152 |
| 2048 | 131 072 | 73 728 | 43.75% | 273 924 | 83 972 | 1 071 104 | 101 420 | 131 072 / 2 304 |
| 4096 | 262 144 | 147 456 | 43.75% | 547 844 | 167 940 | 2 142 208 | 202 796 | 262 144 / 4 608 |
| 8192 | 524 288 | 294 912 | 43.75% | 1 095 684 | 335 876 | 4 284 416 | 405 548 | 524 288 / 9 216 |
| 16384 | 1 048 576 | 589 824 | 43.75% | 2 191 364 | 671 748 | 8 568 832 | 811 052 | 1 048 576 / 18 432 |
| 32768 | 2 097 152 | 1 179 648 | 43.75% | 4 382 724 | 1 343 492 | 17 137 664 | 1 622 060 | 2 097 152 / 36 864 |

Flop ratio 0.307, byte ratio 0.095 at every $N$. Model I worst case with no sharing below the root ($\bar L=64$): tree $71N+3$ vs flat $576N$ flops.

**Crossover guard.** Every count is exactly linear in $N$, so there is no crossover in $N$; the crossover is in $\bar L$ and tree shape. Guard, evaluated in $O(1)$ after pass 1: use the tree form iff $8E_r+3I+T_{\rm tail}\le9\cdot\text{cells}$ (Model I) or $E_{\rm tok}+4E_r+4I\le2NL+5N+6m+4$ (two-level), else fall back to the flat form. It holds for all six $N$ in the table (ratio 0.307 at $N=1024$), and it does bite in degenerate cases (two distinct length-1 trajectories: $19>18$), so the fallback is not vacuous.

**Wall clock** (NumPy, one shared core, indicative only): tree 16 µs vs flat 41 µs at $N=1024$; 232 µs vs 1565 µs at $N=32768$ (`explore_a7.py`). These scalar costs are negligible next to model evaluation; the saving that matters is the token column.

Verified: `test_e2a_a7_two_pass_tree_algorithms_counts_and_table` (two-pass = flat = enumeration reference to $10^{-13}$ on 60 random samples; Model F two-pass = recursive reference on enumerated trees with unary nodes; instrumented counts = closed forms at $N=1024$).

### 10. Open points, caveats, prior art

* **GAPs** (collected): A3 general help/hurt criterion; A4(iii) necessity of equal leaf weights; A5(g) rounding bound for the dual-number part and under/overflow analysis; A6(d) characterisation of the instances where HT dominates RB.
* **Assumption sensitivity.** (R-det) is essential for §7–8: with reward noise given $\tau$ the multiplicities are informative and $D$ is not sufficient. Model F results assume $\nu$ is a function of the history (plus exogenous randomness); rules that look at descendants' rewards are biased (§6(i)).
* **Prior art (recalled from memory, not checked online in this session; the literature scout should confirm).** §7 is the sequence-policy version of the distinct-units Rao–Blackwellisation in sampling with replacement (Basu 1958; Pathak 1962 for unequal probabilities). §8(a,b) follow Godambe (1955), Godambe–Joshi (1965) and Basu (1971). U-statistic variance: Hoeffding (1948). Leave-one-out baselines for multi-sample REINFORCE and the without-replacement "unordered set" estimator: Kool, van Hoof and Welling (2019, 2020).

### 11. Follow-up conjectures

1. **HT dominance on uniform supports.** For the uniform tabular softmax bandit with $T\ge3$ arms and every $G\ge3$, $A_{\rm RB}-A_{\rm HT}\succ0$ (proved by exact minors for $T=3$, $G\in\{3,4\}$). Conjecture: $\hat g_{\rm RB}$ is inadmissible whenever $p$ is uniform on its support, and for general $p$ the negative part of $A_{\rm RB}-A_{\rm HT}$ is $O(\max_\tau|p_\tau-1/T|)$ relative to its norm.
2. **Shift-invariant optimum.** Among D-measurable unbiased estimators invariant under $R\mapsto R+c$, the pairwise HT estimator $\hat g_{\rm pair}$ of §8 is admissible and minimises the prior-averaged variance under exchangeable priors within the class $\sum_{\tau<\tau'\in D}\beta(\tau,\tau',D)(R_\tau-R_{\tau'})$ (pairwise Cauchy–Schwarz argument as in Theorem 6(c)); $\mathrm{RB}$-LOO is not admissible in that class.
3. **Adaptive Neyman forking.** With $B(h)$ replaced by an estimate from *other* contexts or earlier iterations (exogenous, hence unbiased by Theorem 4(i)), the rule $n(h)=\mathrm{round}\sqrt{\hat B(h)c_p/(\hat Ac_c(h))}$ attains variance$\times$cost within $1+O(\mathrm{CV}^2(\hat B))$ of $(\sqrt{Ac_p}+\mathbb E\sqrt{B(H)c_c(H)})^2$; for the fork-LOO estimator the correct per-history rule solves the quartic of §6 with $(A,B'(h),K(h))$.

### 12. Files

* `PART_A.md` (this file), `test_e2_tree.py` (self-contained pytest, helpers `_e2a_*`, complexity table `_e2a_complexity_table()`).
* Exploration: `e2a_core.py`, `explore_a0_a3.py`, `explore_a3_var.py`, `explore_a4.py`, `explore_a4_twolevel.py`, `explore_a5_a6.py`, `explore_a6_quadforms.py`, `explore_a6_inadm.py`, `explore_a7.py`, `explore_followups.py`, `mutation_check.py` (nine deliberately wrong formulas, each detected by the tests).


# Part B — Entropy-modulated score fields

*Merged from `scratch/coord-3/e2-entropy/PART_B.md`.*

## E2 Part B — Entropy-modulated score fields: exact field, non-conservativeness, fixed points

Coordinator `math-swarm-3-stochastic-dynamical`, sub-problem E2 (last sentence): the modulated advantage
`Atilde_{g,t} = A_g + alpha * sign(A_g) * H_{g,t}`.

Status legend: **PROVEN** (complete proof below + machine check), **CORRECTED** (the lead's conjecture was wrong or
incomplete; corrected statement proven), **GAP** (not proven; evidence only). Every numbered claim names the test in
`test_e2_entropy.py` that checks it. Nothing below was registered anywhere; this file is a draft for the lead.

| target | verdict |
|---|---|
| B0 reweighting lemma | PROVEN |
| B1 exact field, variant P (binary and general R, any baseline independent of tau_g) | PROVEN |
| B2 conservativeness (bandit curl, K=2 potential, K>=3 curl, multi-step, surrogate) | PROVEN; "measure-zero set" is just the diagonal `r_1=...=r_K` |
| B3 tabular fixed points, Lyapunov property, sharp threshold, rate | PROVEN for the statements in Thm B3(a)-(e); global convergence in multi-step trees is a **GAP** |
| B4 function approximation counterexamples + sufficient condition | PROVEN |
| B5 variant S | PROVEN field; lead's sketch **CORRECTED** (coefficient is `E[sign A | h]`, zero for G=2; interior fixed points and descent regions exist for alpha>0, G>=3). My own interim conjecture "G=2 variant S is always an ascent direction" is **REFUTED** for K>=3 (Thm B5(e)) |
| B6 multi-context weighting | **CORRECTED**: `kappa_G` does not vanish at p in {0,1}; `kappa_G in [1, 2-2^(2-G)]` |
| PUB published shaping `A + min(alpha H, |A|/kappa_clip)` (added after the literature pass) | PROVEN (Corollary PUB, section 6b); the scout's "zero effect unclipped" is confirmed, its "all of the effect comes from the clip branch" is **CORRECTED** to "equals minus the expected clip deficit" |

**Which variant each result covers.** Two different modulations are in play and they have different fields:

| form | definition | covered by |
|---|---|---|
| sign form (PROBLEMS.md E2) | `A_g + alpha sign(A_g) H_{g,t}`, entropy `H(z_{g,<t})` (variant P) or surprisal (variant S) | B0-B6, all of sections 1-9 except 6b |
| published form (Cheng et al., arXiv 2506.14758, eqs. (5)-(6) as quoted in `notes/coord-3/literature/LIT-E1-E2-F1.md`; I did not open the paper) | `A_g + min(alpha H_{g,t}, |A_g|/kappa_clip)`, `kappa_clip > 1`, entropy detached | Corollary PUB, section 6b only |

`kappa_clip` (the paper's clip threshold) is unrelated to `kappa_G(J)` (our difficulty factor). The field
`sum_h pi(h)(1 + alpha kappa_G(J) H(h)) g_h` of Theorem B1 describes the sign form and is **not** the expected
update of the published method.

---

### 0. Setting and assumptions

* **A1 (model).** Finite token set, `K >= 2` tokens per step. A history is `h = z_{<t}`; `Hset` is the finite set of
  non-terminal histories (a rooted tree of depth `<= L_max`). A pair `(h, z)` either leads to the child history `hz`
  or terminates the sequence ("stop is an action", variable length). `p_theta(z|h) > 0` is `C^1` in `theta in R^d`.
  `pi(h) = prod_s p_theta(z_s | z_{<s})` is the probability that a trajectory passes through `h`.
* **A2 (reward).** `R in [0,1]`; its law given the full trajectory `tau` does not depend on `theta` (it may be random).
  `Q(h,z) = E[R | h,z]`, `V(h) = sum_z p(z|h) Q(h,z)`, `J = V(root) = E[R]`.
* **A3 (group).** `G >= 2` i.i.d. trajectories `tau_1..tau_G` per context. `A_g = R_g - b_g`, where `b_g` is a function
  of `tau_{-g}` (and independent randomness) only. Main case: leave-one-out mean `b_g = (G-1)^{-1} sum_{j != g} R_j`.
  Convention `sign(0) = 0`.
* **Notation.** `s_t = grad_theta log p(z_t | z_{<t})`; `g_h := sum_z grad_theta p(z|h) Q(h,z) in R^d`;
  `H(h) = -sum_z p(z|h) log p(z|h)` (nats); `ell(z|h) = -log p(z|h)`; `eta(x) = -x log x`.
  Policy-gradient theorem: `grad J = sum_h pi(h) g_h`.
* **Field.** `F_alpha(theta) = E[(1/G) sum_g sum_t (A_g + alpha sign(A_g) H_{g,t}) s_{g,t}]`,
  variant **P**: `H_{g,t} = H(z_{g,<t})`; variant **S**: `H_{g,t} = ell(z_{g,t} | z_{g,<t})`.
* **Tabular softmax** means one free logit vector `theta_h in R^K` per `h in Hset`, `p(.|h) = softmax(theta_h)`.
  Then `d p(z|h)/d theta_{h,a} = p(a|h)(1[z=a] - p(z|h))`, hence `(g_h)_{(h,a)} = p(a|h)(Q(h,a) - V(h))`.

Constants used throughout (`J in [0,1]`, `G >= 2`):

```
kappa_G(J) = 2 - J^(G-1) - (1-J)^(G-1)            in [1, 2 - 2^(2-G)],  kappa_2 == 1,  kappa_3 = 1 + 2J(1-J)
c0_G(J)    = -(1 - (1-J)^(G-1)),   c1_G(J) = 1 - J^(G-1),   kappa_G = c1_G - c0_G
Cbar_G(J)  = c0_G + kappa_G J = 2J - 1 - J^G + (1-J)^G = E[sign(A_g)]
           = (2J-1) (1 - sum_{k=0}^{G-1} J^k (1-J)^(G-1-k)),   Cbar_2 == 0,  Cbar_3 = J(1-J)(2J-1)
```
`sign(Cbar_G(J)) = sign(2J-1)` for `G >= 3` because `sum_k J^k (1-J)^(G-1-k) < (J + 1 - J)^(G-1) = 1` on `(0,1)`.
(SymPy identities: `test_e2b_b1_b5_sympy_exact_bandit`.)

---

### 1. B0 — Reweighting lemma  (PROVEN)

**Lemma B0.** Fix `g`. Let `c_{g,t} = c(z_{g,<t}; tau_{-g})`, `b_{g,t} = b(z_{g,<t}; tau_{-g})` be bounded. Then

```
E[ sum_t c_{g,t} (R_g - b_{g,t}) s_{g,t} ] = sum_{h in Hset} pi(h) w(h) g_h,     w(h) = E[c_{g,t} | z_{g,<t} = h].
```

*Proof.* `tau_g` and `omega := tau_{-g}` are independent. Condition on `omega`. Each trajectory visits at most one
history per depth, so
`E[sum_t c_t (R - b_t) s_t | omega] = sum_h sum_z P(z_{<t}=h, z_t=z) c(h;omega) (E[R | h,z] - b(h;omega)) grad log p(z|h)`
(tower property: `c_t, b_t, s_t` are `(h,z)`-measurable and `E[R | h, z, omega] = Q(h,z)` by A2 and independence).
`P(h,z) grad log p(z|h) = pi(h) grad p(z|h)` and `sum_z grad p(z|h) = grad 1 = 0` removes the baseline:
the conditional expectation is `sum_h pi(h) c(h;omega) g_h`. Integrating over `omega` gives
`w(h) = E_omega[c(h;omega)]`, which equals `E[c_{g,t} | z_{g,<t}=h]` by independence. QED

**Lemma B0' (reward-dependent weights).** For bounded `phi(R_g, tau_{-g})` and history weights `u(h)`,
`E[sum_t u(z_{<t}) phi(R_g, tau_{-g}) s_t] = sum_h pi(h) u(h) sum_z grad p(z|h) E[phibar(R) | h,z]`,
`phibar(r) = E_{tau_{-g}} phi(r, tau_{-g})`. With token weights `u(h,z)` the same holds with `u(h,z)` inside `sum_z`.
More generally, for a bounded history-indexed weight `phi_h(R_g, tau_{-g})`,
`E[sum_t phi_{z_{<t}}(R_g, tau_{-g}) s_t] = sum_h pi(h) sum_z grad p(z|h) E[phibar_h(R) | h,z]`.
*Proof.* Same computation; condition on `(h,z)`, then `E[phi_h(R,omega) | h,z] = E[phibar_h(R) | h,z]`. QED

Check: `test_e2b_b0_reweighting_lemma` (generic `c = cos(1 + 0.7 idx(h) + sum_others(R + 0.37 L)) + 0.5`,
`b = 3 sin(...)`, G in {2,3}, random Bernoulli trees; error 1.2e-16 in `explore_01`).

---

### 2. B1 — Exact field, variant P  (PROVEN)

**Theorem B1.** Let `c(r) := E[sign(r - b)]= P(b < r) - P(b > r)` (non-decreasing in `r`; depends on `theta` only
through the law of `b`). Under A1-A3

```
F^P_alpha = grad J + alpha sum_h pi(h) H(h) sum_z grad p(z|h) E[c(R) | h,z].                               (1)
```
If `R in {0,1}`: `E[c(R)|h,z] = c(0) + kappa_b Q(h,z)` with `kappa_b = c(1) - c(0)`, and

```
F^P_alpha = sum_h pi(h) (1 + alpha kappa_b H(h)) g_h.                                                     (2)
```
* LOO baseline: `sign(A_g) = +1` iff `R_g=1` and not all others are 1; `-1` iff `R_g=0` and not all others are 0;
  else 0. Hence `c(1) = 1 - J^(G-1)`, `c(0) = -(1-(1-J)^(G-1))`, `kappa_b = kappa_G(J)`.
* Any baseline with values in `[0,1]`: `kappa_b = P(b<1) + P(b>0)`. Constant `b in (0,1)`: `kappa_b = 2`.
  `b = 0` (no baseline) or `b = 1`: `kappa_b = 1`.

*Proof.* The `A_g` part is `grad J` (B0 with `c = 1`). For the modulated part apply B0' with `u(h) = H(h)` and
`phi = sign(R_g - b_g)`: `phibar = c`. For binary `R`, `c(R) = c(0) + (c(1)-c(0)) R`, and the constant `c(0)`
is annihilated by `sum_z grad p(z|h) = 0`. The LOO values follow from `b in [0,1]`, `b = 1` iff all others are 1. QED

Consequence: variant P is a policy gradient for the monotonically transformed reward `c(R)` with an extra
history weight `H(h)`; the *constant* part of `sign(A)` never matters.

Cross-check: the literature scout derived the same `kappa_G(p) = 2 - p^(G-1) - (1-p)^(G-1)` independently
(LOO mean, `sign(0) = 0`; value 2 only for a fixed constant baseline in (0,1)). Neither derivation was taken on
trust: the proof above and the exhaustive enumeration below are the check, and replacing `kappa_G` by the
`G`-exponent variant or by `kappa_G - 1` makes 11 resp. 12 tests fail (`explore_09`).

Checks: `test_e2b_b1_b5_exact_field_enumeration` — 57 models (K in {2,3}, L_max in {1,2,3}, G in {2,3,4};
deterministic binary, Bernoulli, and dyadic general rewards with exact ties; variable stopping; up to
27^4 = 531441 G-tuples, all `g` enumerated, no exchangeability shortcut): max |enumeration - (1)| = 4.4e-16,
max |(1) - (2)| = 2.2e-16 (`explore_09`(c); 6.9e-16 over the 105 models of `explore_01`). `test_e2b_b1_generic_baseline_independent_of_tau_g` (constant baselines 0.3, 0, 1).
`test_e2b_b1_b5_sympy_exact_bandit`: exact polynomial identity in `(alpha, p, r1, r0, H)` for the K=2 Bernoulli
bandit, G in {2,3} (G=4 in `explore_02`).

---

### 3. B2 — Conservativeness of variant P  (PROVEN)

**Theorem B2.**

**(a) One-step problems (any parametrisation, binary R).** `F = w grad J`, `w = 1 + alpha kappa_G(J) H`, and

```
dF_i/dtheta_j - dF_j/dtheta_i = alpha kappa_G(J) (d_j H d_i J - d_i H d_j J),   i.e.  d omega = alpha kappa_G(J) dH ^ dJ.
```
Since `kappa_G >= 1`, on `R^d` (simply connected) `F` is a gradient iff `dH ^ dJ == 0` (for `alpha != 0`).
*Proof.* `d_j w = alpha (kappa' H d_j J + kappa d_j H)`; the `kappa'` term is symmetric in `(i,j)` after
multiplying by `d_i J` and cancels. Poincare lemma. QED

**(b) K = 2 one-step: always conservative; closed-form potential.** Arms `1, 0` with success probabilities
`r_1, r_0`, `Delta = r_1 - r_0`, `theta = theta_1 - theta_0`, `p = sigma(theta)`, `J = r_0 + Delta p`,
`F = (1 + alpha kappa_G(J) H(p)) p (1-p) Delta`. Then `F = d Jtilde_alpha / d theta` with

```
Jtilde_alpha(theta) = J + alpha * int_{r_0}^{J} kappa_G(j) H((j - r_0)/Delta) dj
                    = r_0 + Delta p + alpha Delta * sum_{m=0}^{G-1} k_m A_m(p),
k_m   = 2*[m=0] - binom(G-1, m) Delta^m [ r_0^(G-1-m) + (-1)^m (1-r_0)^(G-1-m) ]      (kappa_G(r_0+Delta x) = sum_m k_m x^m)
A_m(p) = int_0^p x^m H(x) dx
       = [ -(m+1) p^(m+2) ln p + (1 - (m+2) p^(m+1) + (m+1) p^(m+2)) ln(1-p) + sum_{k=1}^{m+1} p^k / k ] / ((m+1)(m+2)).
```
`A_m(1) = H_{m+1}/((m+1)(m+2))` (harmonic number). Special cases:

```
G = 2 (kappa == 1):  Jtilde = J + (alpha Delta / 2) [ p + (1-p)^2 ln(1-p) - p^2 ln p ]
G = 3:               Jtilde = J + alpha Delta [ (1 + 2 r_0(1-r_0)) A_0 + 2 Delta (1 - 2 r_0) A_1 - 2 Delta^2 A_2 ]
G -> infinity:       Jtilde -> J + 2 alpha Delta A_0(p)   (pointwise on 0 < r_0, r_1 < 1)
```
`d Jtilde/dp = Delta (1 + alpha kappa_G H) `: for `alpha > alpha_crit(G,2)` (Thm B3) `Jtilde_alpha` is a strictly
monotone reparametrisation of `J` along the segment — same maximiser, no new stationary point; the total gain is
rescaled, e.g. `Jtilde(p=1) - Jtilde(p=0) = Delta (1 + alpha/2)` for `G = 2`.
*Proof.* `A_m' = p^m H(p)` (differentiate; `B_m(x) = int_x^1 t^m (1-t) dt` gives the `ln(1-p)` coefficient
`(m+1)(m+2) B_m(p) = 1 - (m+2) p^(m+1) + (m+1) p^(m+2)` after one integration by parts), binomial expansion of
`kappa_G(r_0 + Delta x)`, and `d/dtheta = p(1-p) d/dp`. QED
Worked value: `G=4, r_0=1/5, r_1=9/10, p=3/10, alpha=7/4`:
`Jtilde = 0.64681824967785024135489235255468446325095330647881`,
`F = 0.4181848533279393522421397480610554311295`.
Not derived: a closed form for non-Bernoulli rewards in the K=2 bandit (still conservative, being one-dimensional).

**(c) K >= 3 one-step tabular softmax: not conservative unless all arms are equal.** With `d_i J = p_i (r_i - J)`,
`d_i H = -p_i (ln p_i + H)`:

```
dF_i/dtheta_j - dF_j/dtheta_i = alpha kappa_G(J) p_i p_j [ (ln p_i + H)(r_j - J) - (ln p_j + H)(r_i - J) ].
```
For non-constant `r` the right side vanishes for all `(i,j)` iff `ln p_i + H = lambda (r_i - J)` for some `lambda`,
i.e. iff `p` lies on the Gibbs curve `p proportional to exp(lambda r)` (logits in `span{r, 1}`), a one-dimensional
subset of the `(K-1)`-dimensional simplex. Hence for `K >= 3` and `alpha != 0`: **`F_alpha` is a gradient field iff
`r_1 = ... = r_K`** (then `F == 0`). The "measure-zero set of reward vectors" is exactly the diagonal; two-valued
rewards such as `r = (1,0,0)` are still non-conservative.
Exact example: `r = (1,0,0)`, `p = (1/2, 1/3, 1/6)` (`theta = (ln 3, ln 2, 0)`), `J = 1/2`:
`(curl_12, curl_13, curl_23) = (-1, +1, -1) * alpha ln 2 / 36` for `G = 2` and `* alpha ln 2 / 24` for `G = 3`
(`kappa_3(1/2) = 3/2`).

**(d) Multi-step tabular, K = 2 tokens per step: not conservative.** Root logit `theta_a` (`p = sigma(theta_a)`
= probability of continuing), stop gives reward probability `rho_0`; second node logit `theta_b`
(`q = sigma(theta_b)`), rewards `rho_10, rho_11`. `J = (1-p) rho_0 + p((1-q) rho_10 + q rho_11)`,
`F_a = (1 + alpha kappa H(p)) d_a J`, `F_b = (1 + alpha kappa H(q)) d_b J`, and with `K_G' = kappa_G`

```
d_a F_b - d_b F_a = alpha (H(q) - H(p)) d_a d_b K_G(J).
```
Exact example (`G = 2`, `rho = (0; 0, 1)`, `p = 1/2`, `q = 3/4`): curl `= (3 alpha/256) ln(16/27) = -0.0061318 alpha`;
`G = 3`: `(159 alpha / 8192) ln(16/27)`.

**(e) What replaces the "induced variational objective".** In general there is **no scalar `Jtilde_alpha(theta)` with
`grad Jtilde_alpha = F_alpha`** (by (c), (d)). Exact substitutes:

1. *Stop-gradient surrogate.* `L(theta; theta') = sum_h pi_{theta'}(h) (1 + alpha kappa_G(J(theta')) H_{theta'}(h))
   sum_z p_theta(z|h) Q_{theta'}(h,z)` (equivalently the sample form
   `E_{tau ~ p_theta'}[(1/G) sum_g sum_t Atilde_{g,t}(theta') log p_theta(z_{g,t}|z_{g,<t})]`) satisfies
   `F_alpha(theta) = grad_theta L(theta; theta')|_{theta'=theta}`. A zero of `F_alpha` is a *self-consistent
   stationary point*: `theta*` is stationary for `theta -> L(theta; theta*)`. The gradient of the diagonal
   `theta -> L(theta; theta)` is a different vector (test: differs by > 1e-3).
2. *Variable-metric gradient of J itself (tabular).* By Thm B3(a), `F_alpha = D(theta) grad J` with
   `D = diag(w(h)) > 0`: the modulated field is the Riemannian gradient of the **unmodified** `J` for the metric
   `D(theta)^{-1}`; in one-step problems it is a pure time change of the gradient flow.

*Attribution of the method.* The proof technique in (a), (c), (d) — an undifferentiated, theta-dependent weight on
the per-history gradient contributions produces an asymmetric part of the Jacobian, so by Clairaut-Schwarz no
potential exists — is that of Nota and Thomas, "Is the Policy Gradient a Gradient?", arXiv 1906.07073
(Lemma 4.3 and Theorem 4.4, for the discounted policy "gradient" with undiscounted state weighting; reference
supplied and opened by the literature scout, not by me). What is new here is the instance: the weight is
`w(h) = 1 + alpha kappa_G(J) H(h)`, the exact curl formulas, the closed-form K=2 potential and the
characterisation of the conservative cases.

Checks: `test_e2b_b2_k2_potential_closed_form` (exact SymPy derivative for G in {2,3,4}; G=5 in `explore_02`;
4th-order finite differences in `theta`, max error < 1e-9 over G in {2,3,4,8,16}; mpmath 55 digits against quadrature
of the defining integral, error < 1e-50, observed 1.6e-61 at 60 digits), `test_e2b_b2_k3_bandit_curl_exact`,
`test_e2b_b2_two_step_curl_exact`, `test_e2b_b2_stop_gradient_surrogate`.

---

### 4. B3 — Tabular softmax: fixed points, Lyapunov property, sharp threshold, rates

**Theorem B3 (variant P, tabular softmax, binary R).** Let `w(h) = 1 + alpha kappa_G(J) H(h)`.

**(a)** `(F_alpha)_{(h,a)} = pi(h) w(h) p(a|h) (Q(h,a) - V(h))`, i.e. `F_alpha = D grad J`, `D = diag(w(h))`
(block-constant). If `w(h) > 0` for all `h`: zeros of `F_alpha` = zeros of `grad J`,

```
<F_alpha, grad J> = sum_h w(h) |grad_{theta_h} J|^2 >= min_h w(h) |grad J|^2,
cos angle(F_alpha, grad J) >= 2 sqrt(m M)/(m + M),   m = min_h w(h), M = max_h w(h)     (Kantorovich),
```
so `J` is a strict Lyapunov function of `theta' = F_alpha(theta)` although `F_alpha` is not a gradient. For
`alpha >= 0`: `1 <= w <= 1 + alpha (2 - 2^(2-G)) ln K`.
*Proof.* Insert the tabular derivative into (2); blocks of different histories are orthogonal coordinates. QED

**(b) Sharp threshold.** `sup kappa_G(J) H(h) = (2 - 2^(2-G)) ln K`, attained (J = 1/2, uniform `p(.|h)`). Hence

```
alpha_crit(G, K) = -1 / ((2 - 2^(2-G)) ln K):
  alpha >  alpha_crit  =>  w(h) > 0 for every tabular instance (strict ascent of J);
  alpha =  alpha_crit  =>  w >= 0, with a zero of F_alpha that is not stationary for J at the extremal configuration;
  alpha <  alpha_crit  =>  there is an instance and a theta with <F_alpha, grad J> < 0.
```
Extremal instance: one-step bandit, `r = (1, 0, 1/2, ..., 1/2)`, uniform policy (`J = 1/2`, `H = ln K`,
`grad J != 0`). Values: `alpha_crit(2,2) = -1/ln 2 = -1.442695`, `(3,2) -0.961797`, `(4,2) -0.824397`,
`(16,2) -0.721370`, `(4,3) -0.520137`, `(4,256) -0.103050`.

**(c) Explicit descent example and spurious attractor (alpha < alpha_crit).** K=2, `r = (1,0)`, `G = 2`,
`alpha = -2`, `p = 1/2`: `w = 1 - 2 ln 2 = -0.386294361120`, `grad J = 1/4`,
`F = (1 - 2 ln 2)/4 = -0.096573590280`, `<F, grad J> = -0.024143397570`. The flow `theta' = w(p) p(1-p)`
has `w > 0` on `(0, p_-)`, `w < 0` on `(p_-, p_+)`, `w > 0` on `(p_+, 1)`, `H(p_-) = 1/2`,
`p_- = 0.1997099025539771945859331889655490605298`, `p_+ = 1 - p_-`: `p_-` is an **attracting** zero of `F_alpha`
with `J = p_- < 1/2`, `p_+` is repelling; every start with `p(0) < p_+` ends at `J = 0.1997` (from `p = 1/2`
the flow *decreases* `J`).

**(d) One-step problems: same orbits.** For any one-step problem (any `K`, any parametrisation) `F_alpha = w grad J`
with scalar `w in [m, M]`, `m > 0` when `alpha > alpha_crit`. So `theta_alpha(t) = theta_0(tau(t))` with
`tau' = w(theta_0(tau))`: the modulated flow traces exactly the gradient-flow orbit, hence has the same limit set
(the same optimum is reached), and `tau(t)/t in [m, M]`.

**(e) Rate near a deterministic optimum (K = 2 bandit, `Delta > 0`).** With `u = 1/(1-p)`, `kappa* = kappa_G(r_1)`:
`u' = Delta w (1 - 1/u)^2`, `H = (ln u + 1)/u + O(u^-2)`, therefore

```
u(t) = Delta t + alpha kappa* ( ln^2(Delta t)/2 + ln(Delta t) ) - 2 ln(Delta t) + C + o(1),
J* - J(t) = Delta / u(t) = (1/t) (1 + O(ln^2 t / t)).
```
The leading rate `1/t` and its constant are **independent of alpha**; the modulation only buys a time advance of
order `(alpha kappa*/(2 Delta)) ln^2 t`, because `H -> 0` at the optimum. The same holds on a plateau next to a *wrong*
deterministic corner of a bandit: the escape time `p_0 -> 1/2` satisfies `T_alpha/T_0 -> 1` as `p_0 -> 0`
(`G=4, alpha=4`: 0.260, 0.632, 0.904, 0.982, 0.9996 for `p_0` = 1e-1, 1e-2, 1e-3, 1e-4, 1e-6), whereas at a uniform
policy the speed-up is the full factor `1 + alpha kappa_G(1/2) ln K` (5.85 there).
*Proof of the expansion.* `u' -> Delta` gives `u = Delta t (1 + o(1))`; substitute into
`u' = Delta [1 + (alpha kappa*(ln u + 1) - 2)/u + O(ln u / u^2)]` and integrate; the error terms are integrable. QED

**GAP (multi-step).** Global convergence `J(theta(t)) -> J*` of the modulated flow on multi-step trees is *not*
proven here (it is not immediate even for `alpha = 0`, because `pi(h)` is not bounded below). What is proven:
`J` and every subtree value `V(h)` are non-decreasing
(`d V(h)/dt = sum_{h' below h} (pi(h')^2/pi(h)) w(h') sum_a p(a|h')^2 (Q(h',a) - V(h'))^2 >= 0`).
Evidence (`explore_05`, `explore_06`): on 8 random trees `J(T)` agrees for `alpha in {0, 2, 8}` to 5 digits; 6 reach
`J*` by `T = 3e4`, one leaves its plateau between `T = 1e6` and `1e8` and then reaches `J*` for all three `alpha`, one is still on
the same plateau (`J = 0.90625 < J* = 0.984375`) at `T = 1e10` for all three `alpha`. With a continuum of optima
the limit *policy* does depend on `alpha` (two-step example with stop reward 1, `G = 4`, start `(theta_a, theta_b)
= (0,-2)`: `q_inf = 0.898, 0.987, 0.996` for `alpha = 0, 2, 8`), while `J_inf = 1` in all cases.

Checks: `test_e2b_b3_tabular_lyapunov_and_kantorovich`, `test_e2b_b3_sharp_threshold_and_descent_example`
(includes exact enumeration of the descent example, 50-digit `p_-`, and an ODE run converging to `p_-`),
`test_e2b_b3_bandit_time_change_and_rate` (orbit identity to 1e-8; remainder of the `u(t)` expansion converges to
a constant: -7.096 -> -7.126 between `T = 1e5` and `1e6` for `G=2, alpha=2`).

---

### 5. B4 — Function approximation  (PROVEN)

With shared parameters `F_alpha = sum_h w(h) a_h`, `grad J = sum_h a_h`, `a_h := pi(h) g_h in R^d`, and the `a_h` are
no longer orthogonal.

**Example B4-1 (exact).** First token: fixed distribution `(3/4, 1/4)` (no parameter) leading to `h_1` or `h_2`.
One shared scalar `theta`: `P(z=1 | h_1) = sigma(theta + ln 9)`, reward 1 iff `z = 1`;
`P(z=1 | h_2) = sigma(theta)`, reward 1 iff `z = 0`. At `theta = 0`: `J = 4/5`, `a_1 = 27/400`, `a_2 = -25/400`,
`grad J = 1/200 > 0`, `H(h_1) = ln 10 - (9/5) ln 3`, `H(h_2) = ln 2`, and for `G = 2`

```
F_alpha(0) = [ 2 + alpha ( 2 ln 2 + 27 ln 5 - (243/5) ln 3 ) ] / 400 = (2 - 8.551439 alpha)/400.
```
* `alpha = 1/2 > 0`: `F = -0.005689299040537`, `<F_alpha, grad J> = -2.845e-5 < 0`.
* `alpha* = 2 / ((243/5) ln 3 - 2 ln 2 - 27 ln 5) = 0.233878759544`: `F_{alpha*}(0) = 0` while `grad J(0) = 1/200`
  — a zero of `F_alpha` that is not a stationary point of `J`.
* `alpha = 1/2`: the flow has an **attracting** zero at `theta* = -0.077620116925` with
  `grad J(theta*) = +9.378654e-3`, `J(theta*) = 0.799444381`; the maximiser of `J` is `theta = 0.098154940771`,
  `J = 0.800240474`. The modulated flow stops short of the optimum (loss 7.96e-4; 1.9e-3 at `alpha = 1`,
  8.8e-3 as `alpha -> infinity`).

**Example B4-2 (every step parametrised, exact).** `logit_h = -theta + c_h`; at `theta = 0`:
`P(a=1 | root) = 1/4`, `P(z=1 | h_0) = 4/5` with reward 1 iff `z = 0`, `P(z=1 | h_1) = 1/2` with reward 1 iff `z = 1`.
`J = 11/40`, `grad J = 1/800`, and for `G = 2`

```
F_alpha(0) = 1/800 + alpha ( -(367/1000) ln 2 + (27/640) ln 3 + (3/25) ln 5 ) = 1/800 - 0.014904760 alpha,
```
negative for `alpha > 0.0838658` (`F_1(0) = -0.0136548`).

**Remark.** Counterexamples need at least two histories with different entropies: in a one-step problem
`F = w grad J` for *any* parametrisation. The construction (one shared parameter, two states pulling in opposite
directions, a state weight that is not differentiated) follows Nota and Thomas, arXiv 1906.07073, section 5, where
the fixed point of the discounted update is shown to be pessimal for both objectives; here the same mechanism is
instantiated with the entropy weight.

**Theorem B4 (sufficient condition).** Let `N = sum_h max(0, -<a_h, grad J>)` (gradient conflict) and
`chi = N / |grad J|^2`. If `w(h) in [m, M]`, `m > 0`, then

```
<F_alpha, grad J> >= m |grad J|^2 - (M - m) N.
```
In particular, for `alpha >= 0`, ascent is guaranteed whenever

```
alpha kappa_G(J) (H_max - H_min) chi < 1 + alpha kappa_G(J) H_min        (suffices: alpha (2 - 2^(2-G)) ln K * chi < 1).
```
`chi = 0` (no history opposes the total gradient; includes the tabular case) gives the tabular bound
`<F, grad J> >= m |grad J|^2`. With the norm coherence `rho = |sum_h a_h| / sum_h |a_h| in (0,1]`,
`chi <= (1 - rho)/(2 rho)`, so `alpha kappa ln K (1 - rho)/(2 rho) < 1` suffices.
The bound is attained with equality in Example B4-1 (`chi = 25/2`, threshold exactly `alpha*`).
*Proof.* `<F, grad J> = sum_h w(h) <a_h, grad J> >= m P - M N` with `P - N = |grad J|^2`, `P` the positive part.
`P + N <= |grad J| sum_h |a_h|` gives the `rho` bound. QED

Checks: `test_e2b_b4_function_approximation_counterexamples` (both examples by exhaustive enumeration of the
estimator and the chain rule, to 1e-14), `test_e2b_b4_conflict_ratio_sufficient_condition` (3000 random instances).

---

### 6. B5 — Variant S (surprisal)  (PROVEN field; lead's sketch CORRECTED)

**Theorem B5.**

**(a) Exact field.** `F^S_alpha = grad J + alpha sum_h pi(h) sum_z grad p(z|h) ell(z|h) E[c(R) | h,z]`.
For binary `R` and the LOO baseline, with `sigma(h) := E[sign(A_g) | z_{g,<t} = h] = Cbar_G(J) + kappa_G(J)(V(h) - J)`
and `Adv(h,z) = Q(h,z) - V(h)`:

```
F^S_alpha = grad J + alpha sum_h pi(h) sigma(h) grad_theta H(h)|_{h fixed}
                   + alpha kappa_G(J) sum_h pi(h) sum_z grad p(z|h) ell(z|h) Adv(h,z).                    (3)
```
*Proof.* B0' with token weight `u(h,z) = ell(z|h)`; `E[c(R)|h,z] = sigma(h) + kappa Adv(h,z)`;
`sum_z grad p(z|h) ell(z|h) = grad H(h)`. QED

**Correction of the sketch.** The entropy-gradient coefficient at `h` is `alpha E[sign(A_g) | h]`, not a function of
the success probability alone. Its root value is `alpha Cbar_G(J)`: **zero for G = 2**, positive iff `J > 1/2` for
`G >= 3`, and it vanishes at `J in {0, 1/2, 1}`. There is always the additional surprisal-weighted advantage term.

**(b) Tabular form and fixed-point equation.** With `C(h,a) := c0_G(J) + kappa_G(J) Q(h,a)`:

```
(F^S)_{(h,a)} = pi(h) p(a|h) [ (Q(h,a) + alpha ell(a|h) C(h,a)) - sum_z p(z|h)(Q(h,z) + alpha ell(z|h) C(h,z)) ].
Interior zero  <=>  for every h there is lambda(h) with   Q(h,a) - alpha C(h,a) ln p(a|h) = lambda(h)   for all a.
```
*Single-sign lemma (alpha > 0).* At an interior zero, for each `h`, either all `C(h,.) > 0` (then `lambda > max_a Q`
and `p(a|h) = exp(-(lambda(h) - Q(h,a)) / (alpha C(h,a)))`, a Boltzmann law with action-dependent temperature
`alpha C(h,a)`), or all `C(h,.) < 0` (anti-Boltzmann), or `Q(h,.)` is constant with `C = 0`.
*Proof.* `C` is strictly increasing in `Q` (`kappa >= 1`) and `ell > 0`. If `C_a > 0 >= C_b` then `Q_a > Q_b`, but
`lambda = Q_a + alpha ell_a C_a > Q_a` and `lambda = Q_b + alpha ell_b C_b <= Q_b`: contradiction. QED
`Q, C, J` depend on the policy, so the equations are self-consistent (one scalar unknown `J` in a bandit).

**(c) K = 2 one-step, closed form.** With `X(p) = -(1-p) ln p - p ln(1-p)` (min `ln 2` at `p = 1/2`):

```
F^S(theta) = p(1-p) [ Delta (1 + alpha kappa_G(J) X(p)) - alpha Cbar_G(J) theta ],    J = r_0 + Delta p.
```
The fixed-point curve is explicit in the inverse direction (`p*(alpha)` itself is transcendental):

```
alpha(p*) = Delta / ( Cbar_G(J*) logit(p*) - Delta kappa_G(J*) X(p*) ).
```
* `G = 2`: `F^S = (1 + alpha X(p)) grad J`. Interior zeros exist iff `-1/ln 2 <= alpha < 0` (`X(p*) = -1/alpha`:
  `p* < 1/2` repelling, `1 - p*` attracting; `alpha = -1`: `p* = 0.282747110707`); for `alpha < -1/ln 2` the field is
  a descent direction for `J` everywhere; for `alpha >= 0` it is an ascent direction with factor `>= 1 + alpha ln 2`.
  Potential: `J + alpha Delta Xi(p)`, `Xi(p) = 3p/2 + [(1-p^2) ln(1-p) - p(2-p) ln p]/2`, `Xi(1) = 3/2`.
* `G >= 3`, `alpha > 0`, `Delta > 0`. Let `sigma_0^+ = c0_G(r_1) + kappa_G(r_1) r_0` (mean sign of the worse arm when
  the policy sits on the better arm) and `sigma_1^- = c0_G(r_0) + kappa_G(r_0) r_1`. The bracket equals
  `Delta - alpha theta sigma_0^+ + o(1)` as `theta -> +inf` and `Delta + alpha |theta| sigma_1^- + o(1)` as
  `theta -> -inf`, and is `Delta (1 + alpha kappa ln 2) > 0` at `theta = 0`. Therefore:
  - `sigma_0^+ > 0` (`<=> r_0 (1 - r_1^(G-1)) > (1 - r_0)(1 - (1-r_1)^(G-1))`; for large `G`: `r_0 > 1/2`):
    for **every** `alpha > 0` there is an attracting interior fixed point `p* < 1`; the policy never becomes
    deterministic and `J* < r_1`. Small `alpha`: `1 - p* ~ exp(-Delta/(alpha sigma_0^+))`.
    Numbers (`G = 16`, `r = (0.9, 0.8)`, `sigma_0^+ = 0.435287`): `alpha = 1`: `p* = 0.5947666625`,
    `J* = 0.85947667`; `alpha = 0.1`: `p* = 0.9014404794`, `J* = 0.89014405`.
    `G = 4`, `alpha = 1`: `p* = 0.9966231103`.
  - `sigma_1^- < 0` (large `G`: `r_1 < 1/2`): a repelling interior zero `theta_u < 0`; for `theta < theta_u` the flow
    converges to the **worse** arm. `G = 16`, `r = (0.2, 0.1)`, `alpha = 1`: `p_u = 0.4052333375`; at `theta = -1`:
    `F^S = -0.066247` while `grad J = +0.019661` (variant S is a descent direction for `J` there).
  - `r = (1, 0)` (deterministic arms), any `G`, `alpha > 0`: bracket `>= 1`, no interior zero, ascent everywhere.
  - Equal arms (`Delta = 0`): `F^S = alpha Cbar_G(r) grad H` — a pure entropy flow, ascent on `H` iff `r > 1/2`.
* K = 3 illustration (`G = 16`, `r = (0.9, 0.8, 0.7)`, `alpha = 1`): attracting interior fixed point
  `p* = (0.517419, 0.340785, 0.141796)`, `J* = 0.837562`, all `C_a > 0`, Jacobian eigenvalues `-0.2551, -0.0227`.

**(d) Conservativeness.** One-step, `K` arms, binary R, LOO baseline: `omega^S = dJ + alpha sum_z C_z(J) ell_z dp_z` and

```
d omega^S = alpha dJ ^ [ c0_G'(J) dH + kappa_G'(J) d( sum_z r_z eta(p_z) ) ].
```
* Constant baseline `b in (0,1)` (`c0 = -1`, `kappa = 2` constant): **conservative for every K**, with potential
  `Jtilde^S = J + alpha sum_z (2 r_z - 1)(p_z - p_z ln p_z) = E[R + alpha (2R - 1)(1 + ell(z))]`
  (a reward-signed entropy: bonus on mostly-succeeding arms, penalty on mostly-failing arms).
* LOO baseline: not conservative for `K >= 3` (`G = 2`: `d omega^S = alpha dH ^ dJ`, the same curl as variant P; in fact
  `F^S - F^P = alpha grad[J + Cov_p(ell, r)]` for `G = 2`). Exact value at `r = (1,0,0)`, `p = (1/2,1/3,1/6)`:
  `curl_23 = -alpha ln 2/36` for `G in {2,3}`.
* Multi-step: not conservative even with a constant baseline (two-step K=2 example: curl `= 0.0219002 alpha` at
  `(theta_a, theta_b) = (2/5, -11/10)`, `rho = (1/3; 1/8, 7/8)`): variant S keeps only the `t = t'` diagonal of
  `grad E[c(R) sum_t ell_t]`.

**(e) No Lyapunov property for variant S.** One-step tabular, `G = 2` (`C_z = r_z - J`), `v_a := p_a (r_a - J)`
(every `v` with `sum_a v_a = 0` arises up to a positive scale):

```
<F^S_alpha, grad J> = |v|^2 + alpha q(v),     q(v) = sum_a v_a^2 ell_a - (sum_a ell_a v_a)(sum_a p_a v_a).
```
* `K = 2`: `q(v) = X(p) |v|^2 >= ln 2 |v|^2`: ascent for every `alpha >= 0`.
* `K >= 3`: **`q` is unbounded below, so no `alpha > 0` gives ascent on all instances** (this refutes the
  interim conjecture `<F^S, grad J> >= (1 + alpha ln 2)|grad J|^2`, which an earlier random search had suggested).
  Exact family: `p = (eps, (1-eps)/10, 9(1-eps)/10)`, `r = (1, 0, r_3)` with `r_3 = (130/3)eps/(1 + 39 eps) ` chosen
  so that `v` is proportional to `(1, -4, 3)` (a rare always-successful token and two common, almost always failing
  tokens of which the more likely one is marginally better). Then, with `|v|^2` normalised to 26,

  ```
  q = -(13/10)(1-eps) ell_1 + (252/10 - (52/10) eps) ell_2 + (21/10 + (39/10) eps) ell_3
    = 25.2 ln 10 + 2.1 ln(10/9) - 1.3 ln(1/eps) + O(eps ln(1/eps)) = 58.2464 - 1.3 ln(1/eps),
  ```
  so `q < 0` once `ln(1/eps) > 44.8` and `<F^S_1, grad J> < 0` (alpha = 1) once `ln(1/eps) > 64.8`
  (`eps = e^-80`: ratio `<F^S, grad J>/|grad J|^2 = -0.759754`). Mechanism: the common-mode term
  `-alpha Cov_p(ell, r) p_a` pushes the dominant common token down hardest.
  The violation is confined to extreme probability ratios for small `K` but not for larger `K`
  (`explore_10`, numerical minimisation of `lambda_min := inf_v q(v)/|v|^2` over `p_min/p_max >= eps`):

  | K | eps=1e-3 | 1e-6 | 1e-9 | 1e-12 | 1e-15 | 1e-20 | 1e-30 |
  |---|---|---|---|---|---|---|---|
  | 2 | 0.693 | 0.693 | 0.693 | 0.693 | 0.693 | 0.693 | 0.693 |
  | 3 | 0.694 | 0.693 | 0.692 | 0.594 | 0.382 | -0.112 | -1.363 |
  | 4 | 0.694 | 0.693 | 0.545 | 0.189 | -0.275 | -1.180 | -3.243 |
  | 10 | 0.697 | 0.061 | -1.665 | -3.667 | -5.808 | -9.543 | -17.128 |

  (ascent for a given `alpha` requires `1 + alpha lambda_min > 0`; the table is a numerical upper bound on the true
  infimum, not a proof of the positive entries).
* `G >= 3`: descent regions exist already for `K = 2` (item (c), `r = (0.2, 0.1)`), and the field does not even vanish
  where `grad J = 0` (equal arms).

**Not proven (GAP):** uniqueness of the interior zeros in (c); a closed form for `lambda_min(K, eps)` in (e).

Checks: `test_e2b_b1_b5_exact_field_enumeration` (max |enumeration - field| = 4.2e-16; (3) to 1.1e-16),
`test_e2b_b1_b5_sympy_exact_bandit` (exact identity for (c)), `test_e2b_b5_variant_s_k2_fixed_points`,
`test_e2b_b5_variant_s_conservativeness`, `test_e2b_b5_variant_s_g2_ascent_only_for_k2` (60-digit evaluation of
the field on the exact family).

---

### 6b. Corollary PUB — the published shaping `A + min(alpha H_detached, |A|/kappa_clip)`  (PROVEN; scout's claim CORRECTED)

**Setting.** `A^shaped_{g,t} = A_g + psi_{g,t}`, `psi_{g,t} = min(alpha H(z_{g,<t}), |A_g| / kappa_clip)`, `alpha > 0`,
`kappa_clip > 1`, entropy treated as a constant (detached), `A_g = R_g - b_g` with `b_g` independent of `tau_g`
(A3). Field `F^pub = E[(1/G) sum_g sum_t A^shaped_{g,t} s_{g,t}]`.
Scope caveats: the formula is the one quoted by the literature scout; the paper's `A_t` is a PPO/GRPO advantage.
A self-inclusive group mean is covered exactly (`A_g = ((G-1)/G)(R_g - b_g^LOO)`, so
`A^shaped = ((G-1)/G) [A^LOO_g + min(alpha' H, |A^LOO_g|/kappa_clip)]` with `alpha' = alpha G/(G-1)`: same field up to
the factor `(G-1)/G`, same `kappa_clip`). Standard-deviation-normalised advantages and token-level GAE are **not**
covered.

**(a) Without the clip the bonus has exactly zero expected effect.** For every `alpha`, every reward law and every
baseline independent of `tau_g`: `E[(1/G) sum_g sum_t (A_g + alpha H_{g,t}) s_{g,t}] = grad J`.
*Proof.* Lemma B0 with `c = 1` and `b_{g,t} = b_g - alpha H(z_{g,<t})`, a function of `(z_{g,<t}, tau_{-g})`. QED
(So the un-clipped bonus changes only the variance of the estimator, not its mean.)

**(b) With the clip (general `R`).** Let `phi_a(r) := E_b[min(a, |r - b|/kappa_clip)] = a - E_b[(a - |r - b|/kappa_clip)_+]`.

```
F^pub = grad J + sum_h pi(h) sum_z grad p(z|h) E[ phi_{alpha H(h)}(R) | h,z ]
F^pub - grad J = - E[ (1/G) sum_g sum_t ( alpha H_{g,t} - |A_g|/kappa_clip )_+ s_{g,t} ]      (minus the expected clip deficit)
```
*Proof.* Lemma B0' (history-indexed form) with `phi_h(R_g, tau_{-g}) = min(alpha H(h), |R_g - b_g|/kappa_clip)`;
the constant `a = alpha H(h)` in `phi_a` is annihilated by `sum_z grad p(z|h) = 0`, or equivalently by (a). QED

**(c) Binary rewards, LOO baseline: exact field.** With `n = G-1`, `m ~ Binomial(n, J)` the number of successes among
the other samples (`|A_g| = 1 - m/n` if `R_g = 1`, `m/n` if `R_g = 0`):

```
F^pub = sum_h pi(h) ( 1 + D(alpha H(h); J) ) g_h,
D(a; J) = E_m[ min(a, (n-m)/(n kappa_clip)) - min(a, m/(n kappa_clip)) ].
```
* small bonus, `a <= 1/((G-1) kappa_clip)` (the clip binds only on unanimous groups, `A_g = 0`):
  `D = a delta_G(J)`, `delta_G(J) = (1-J)^(G-1) - J^(G-1)` = P(all others fail) - P(all others succeed);
* fully clipped, `a >= 1/kappa_clip`: `D = (1 - 2J)/kappa_clip`, independent of the entropy;
* in between `D` is piecewise linear in `a`; `G = 2`: `D = (1 - 2J) min(a, 1/kappa_clip)` for all `a`.
* Always: `D(a; 1-J) = -D(a; J)`, `sign D = sign(1 - 2J)`, `|D| <= min(a, 1/kappa_clip) < 1`, and `|D|` is
  non-decreasing in `a` (`dD/da = P(n - m > n a kappa_clip) - P(m > n a kappa_clip)`, and `n - m` stochastically
  dominates `m` iff `J <= 1/2`).
* Constant baseline `b in (0,1)`: `D = min(a, (1-b)/kappa_clip) - min(a, b/kappa_clip)`, which is **exactly 0** as long as
  `alpha H(h) <= min(b, 1-b)/kappa_clip` (the clip never binds because `|A|` is bounded away from 0).

*Proof.* (b) with `phi_a(1) - phi_a(0) = D(a; J)` and `E[phi_a(R) | h,z] = phi_a(0) + D Q(h,z)`. The monotonicity
and sign claims follow from `T_a(x) = min(a, x/kappa_clip)` being non-decreasing and the symmetry `m <-> n - m`. QED

**(d) Verdict on the scout's claim** (LIT section 2, item 3).
* "Unclipped, `alpha H(h_t)` is a valid baseline and contributes zero in expectation": **confirmed** — this is (a);
  enumeration error 6.6e-15 at `alpha = 30`.
* "All of its expected effect comes from the clip branch, where the shaped advantage is `A(1 + sign(A)/kappa_clip)`":
  the identity for the shaped advantage on the clip branch is correct, and there is no effect without the clip, but
  the sentence is **wrong if read as "the effect is the contribution of the clipped samples"**. Splitting the bonus by
  branch, `F^pub - grad J = U + C` with `U` from samples where the clip is inactive and `C` from samples where it is
  active, neither part is the effect in general, and in the small-bonus regime with the LOO baseline it is the other
  way round: the clip is active exactly when `A_g = 0`, the shaped advantage there is `0`, so `C = 0` identically, and
  the entire deviation `alpha delta_G(J) sum_h pi(h) H(h) g_h` is carried by the **un-clipped** samples (conditioning
  on "not clipped" = "group not unanimous" destroys the baseline property). The correct statement is the clip-deficit
  identity in (b).
  Numbers (K=2 Bernoulli bandit `r = (3/4, 1/4)`, `P(arm 1) = 0.3`, `G = 3`, `kappa_clip = 2`, logit component):
  `alpha H = 0.1`: `F - grad J = 2.1e-3 = U`, `C = 0`; `alpha H = 0.3`: `6.3e-3 = U`, `C = 0` (for `G = 3` the
  clipped value `|A| = 1/2` is equally likely after a success and after a failure); `alpha H = 2`: `1.05e-2 = C`, `U = 0`.

**(e) Consequences, by the same arguments as B2-B4.**
* *Tabular softmax.* `F^pub = D^pub grad J` with block weights `w(h) = 1 + D(alpha H(h); J) in [1 - 1/kappa_clip,
  1 + 1/kappa_clip]`, positive for **every** `alpha >= 0`. Zeros of `F^pub` = zeros of `grad J`,
  `<F^pub, grad J> >= (1 - 1/kappa_clip)|grad J|^2`, and `cos angle(F^pub, grad J) >= sqrt(1 - kappa_clip^-2)`
  (Kantorovich). There is no critical `alpha` (contrast `alpha_crit` in Thm B3, which concerns negative `alpha`).
* *Direction of the reweighting.* High-entropy histories are up-weighted only in contexts with `J < 1/2` and
  **down-weighted** in contexts with `J > 1/2`; at `J = 1/2` the shaping has no expected effect at all. For a small
  bonus the size is `alpha H(h) delta_G(J)`, which is exponentially small in `G` unless `J` is near 0 or 1
  (`delta_8(0.3) = 0.082`, `delta_16(0.3) = 0.0047`, versus `kappa_G in [1,2)` for the sign form).
* *Conservativeness.* Fully clipped at every history: `F^pub = (1 + (1-2J)/kappa_clip) grad J
  = grad[ J + J(1-J)/kappa_clip ]` for any parametrisation and any number of steps — a genuine objective, the success
  rate plus `Var(R)/kappa_clip` (multi-context: `E_q[J_q + J_q(1-J_q)/kappa_clip]`), strictly increasing in `J`.
  Otherwise not conservative in general: one-step, `G = 2`, un-clipped at `|A| = 1`:
  `dF_i/dtheta_j - dF_j/dtheta_i = alpha (1 - 2J)(d_j H d_i J - d_i H d_j J)`, non-zero for `K >= 3`.
* *Shared parameters.* Theorem B4 with `m = 1 - 1/kappa_clip`, `M = 1 + 1/kappa_clip` gives ascent whenever the
  conflict ratio satisfies `chi < (kappa_clip - 1)/2`, uniformly in `alpha`. Without it ascent can fail: mirror of
  Example B4-1 (rewards flipped, `J = 1/5`, `grad J = -1/200`), `G = 2`, `kappa_clip = 2`:
  `F^pub(0) = [-2 + (3/5) alpha (25 ln 2 - 27 H(9/10))]/400` while `alpha ln 2 <= 1/2`, and `<F^pub, grad J> < 0` for
  `0.389798 < alpha < 1.044368` (e.g. `alpha = 1/2`: `F^pub = +1.413579e-3`). For `alpha >= 1.5381` both histories are
  fully clipped and `F^pub = 1.3 grad J` again.

**(f) Sign form versus published form (binary R, LOO baseline, tabular weight on `g_h`).**

| | sign form (PROBLEMS.md) | published form |
|---|---|---|
| weight `w(h)` | `1 + alpha kappa_G(J) H(h)` | `1 + D(alpha H(h); J)` |
| range for `alpha >= 0` | `[1, 1 + alpha (2 - 2^(2-G)) ln K]`, unbounded in `alpha` | `[1 - 1/kappa_clip, 1 + 1/kappa_clip]` |
| small-`alpha` slope in `H(h)` | `kappa_G(J) = 2 - J^(G-1) - (1-J)^(G-1)` in `[1, 2)` | `delta_G(J) = (1-J)^(G-1) - J^(G-1)` in `[-1, 1]`, zero at `J = 1/2` |
| effect without unanimous groups / clip | present | exactly none |
| conservative | only trivially (B2) | yes when fully clipped: `J + J(1-J)/kappa_clip` |

Checks: `test_e2b_pub_unclipped_entropy_bonus_has_zero_expected_effect`,
`test_e2b_pub_clipped_field_exact_enumeration` (general and binary rewards, LOO and constant baselines; 45 models,
up to 157464 G-tuples in `explore_11`: |enumeration - (b)| <= 1.0e-16, |enumeration - (c)| <= 1.1e-16),
`test_e2b_pub_effect_is_the_clip_deficit_not_the_clip_branch`,
`test_e2b_pub_exact_rational_bandit_and_regimes` (exact `Fraction` arithmetic, K=2, G=3, five values of `alpha H`
covering all regimes), `test_e2b_pub_fully_clipped_potential_lyapunov_and_shared_parameter_descent`.
Mutation check (`explore_11`): binomial over `G` instead of `G-1` fails 3 of 5 tests, substituting the sign-form
weight `alpha kappa_G H` fails 3 of 5, halving `kappa_clip` in the estimator fails 2 of 5 (the other three do not
depend on `kappa_clip`).

---

### 7. B6 — Multi-context remark  (CORRECTED)

With contexts `q ~ D`, `F_alpha = E_q[F_{alpha,q}]` and, for binary rewards and per-context LOO groups (variant P),

```
F_alpha = E_q [ sum_h pi_q(h) (1 + alpha kappa_G(J_q) H_q(h)) g_{q,h} ].
```
**Correction.** `kappa_G(p) = 1 + m_{G-1}(p)`, `m_{G-1}(p) = 1 - p^(G-1) - (1-p)^(G-1)` = P(the other `G-1` rewards are
not unanimous). The *excess* `m_{G-1}` peaks at `p = 1/2` (value `1 - 2^(2-G)`) and vanishes at `p in {0,1}`;
`kappa_G` itself peaks at `1/2` (value `2 - 2^(2-G)`) but equals **1, not 0,** at `p in {0,1}`. So the entropy term of a
context is weighted by a difficulty factor in `[1, 2)` — at most a factor 2 between the hardest-to-predict
(`J_q = 1/2`) and the trivial contexts — and for `G = 2` there is no difficulty weighting at all (`kappa_2 == 1`).
(What does vanish at `{0,1}` is `P(sign(A_g) != 0) = 1 - p^G - (1-p)^G` and the per-context gradient itself.)
Values: `kappa_4 = 1, 1.27, 1.75, 1.27, 1` and `kappa_16 = 1, 1.794, 1.99994, 1.794, 1` at `p = 0, .1, .5, .9, 1`.

With parameters shared across contexts the weights `w_q(h)` differ per context and the B4 mechanism applies.
Example B4-1 read as two one-step contexts (weights 3/4, 1/4; `J_1 = 9/10`, `J_2 = 1/2`): ascent fails for
`alpha > 2/(25 kappa_G(1/2) ln 2 - 27 kappa_G(9/10) H(9/10))` = 0.233879 (`G=2`), **0.104286** (`G=4`), 0.105770
(`G=16`), versus 0.158026 (`G=4`) when a single pooled `kappa_4(0.8)` is used: the larger weight of the `J = 1/2`
context makes the conflict worse. Variant S: the entropy-gradient coefficient `alpha Cbar_G(J_q)` changes sign
at `J_q = 1/2` — entropy bonus on easy contexts, entropy penalty on hard ones.

Check: `test_e2b_b6_multicontext_difficulty_weighting`.

---

### 8. Floating-point statements

**FP-1 (sign hazard; affects correctness, not just accuracy).** `sign(A_g)` is discontinuous at 0, and `A_g = 0`
exactly on unanimous groups. Computing the LOO mean as `sum * fl(1/(G-1))` gives `0.9999999999999999` for
`G - 1 = 49` ones in binary64, so `sign(A_g) = +1` instead of 0 for every member of an all-success group of 50
(`n * fl(1/n) != 1` for `n` = 49, 98, 103, 107, 161, 187, 196, 197 below 200). Real-valued ties fail even with a
division: `(0.1+0.1+0.1)/3 = 0.10000000000000002`, sign `-1`. **Use `sign(G R_g - S)`, `S = sum_j R_j`**: for
binary rewards this is exact integer arithmetic whenever `G <= 2^t` (`t` = significand bits; `G <= 256` in
`(1,8,7)`). For real-valued rewards use a dead zone `|G R_g - S| <= delta`; Theorem B1 holds verbatim with
`c_delta(r) = P(b < r - delta') - P(b > r + delta')`.

**FP-2 (entropy from logits).** Compute `d_k = fl(x_max - x_k) >= 0`, `E = sum_{k != k*} e^{-d_k}`,
`S = sum_{k != k*} e^{-d_k} d_k`, `H = log1p(E) + S/(1+E)`. All terms are non-negative, so with the standard model
(`fl(a op b) = (a op b)(1+delta)`, `|delta| <= u`, same for `exp`, `log1p`), `gamma_n = n u/(1 - n u)`:

```
H_hat = H(d_hat) (1 + theta),  |theta| <= gamma_{2K+2},   d_hat_k = d_k (1 + delta_k), |delta_k| <= u    (mixed)
|H_hat - H(d)| <= [ (1 + gamma_{2K+2}) e^{2 Lambda u} (1 + u) - 1 ] H(d),   Lambda = max_k d_k                (forward)
H_hat >= 0 always.
```
*Proof.* All quantities are non-negative, so rounding factors never cancel. Relative to exact evaluation at
`d_hat`: `E_hat` carries at most `K-1` factors `(1 +- u)`, `S_hat` at most `K`; `log1p` and `x -> 1 + x` do not
amplify relative perturbations of a non-negative argument (`log1p(cE) <= c log1p(E)` for `c >= 1`, reversed for
`c <= 1`). Hence the term `S/(1+E)` picks up at most `K + 2` factors in the numerator position (sum, division, final
addition) and `K` in the denominator position, the term `log1p(E)` at most `K + 1`, and
`(1+u)^(K+2)/(1-u)^K <= (1-u)^-(2K+2) <= 1/(1 - (2K+2)u) = 1 + gamma_{2K+2}`,
`(1-u)^(K+2)/(1+u)^K >= (1-u)^(2K+2) >= 1 - gamma_{2K+2}`. Forward bound: each `e^{-d_hat_k}` is within
`e^{+-Lambda u}` of `e^{-d_k}`, so `H(d_hat)/H(d) in [e^{-2 Lambda u}(1-u), e^{2 Lambda u}(1+u)]`. Rounding is monotone,
so non-negativity survives. QED
The naive `log(Z)` form loses all relative accuracy when one token dominates (`Z -> 1`); do not use it.
Observed (`explore_05`): mixed error <= 0.34 gamma (`(1,8,7)`, `u = 2^-8`), 0.52 gamma (binary64); forward error
<= 0.37 of the bound.
**Consequence.** `|w_hat(h) - w(h)| <= |alpha| kappa gamma' H(h)`; for `alpha >= 0`, `w_hat(h) >= 1` regardless of the
format, so the tabular Lyapunov property of Thm B3(a) holds verbatim for the rounded field; for
`alpha in (alpha_crit, 0)` it holds if `alpha > alpha_crit / (1 + gamma')`, `gamma'` the forward factor above.

Check: `test_e2b_float_sign_hazard_and_entropy_rounding` (self-contained `(1,8,7)` rounding; identical to
`verify/float_formats.rn_1_8_7` on 20000 float32 inputs, `explore_05`).

---

### 9. Complexity note (extra cost of the modulated advantage)

Model: one "step" = one row of `K` logits; `exp`, `log`, compare count as 1 FLOP.
Base score computation per step: forward log-softmax `4K` (max `K-1`, shift `K`, exp `K`, sum `K-1`, log 1, gather 1)
plus backward score `A (onehot - p)`: `2K + 2`. **Base = `6K + 2` FLOPs/step.**

* **Variant P:** entropy from the already computed exponentials: `K` mul + `K-1` add + 1 mul + 1 add = `2K + 1`,
  plus `Atilde = A + (alpha sign A) H`: 2. **Extra = `2K + 3` FLOPs/step + 2 FLOPs/sample.** No backward cost (the
  modulated advantage is a stop-gradient coefficient). Storage: one scalar `H_{g,t}` per step until the reward is
  known, plus one sign byte per sample.
* **Variant S:** the surprisal is the log-probability the base already has: **2 FLOPs/step + 2/sample**, 1 byte/sample.
* **Published form (section 6b):** same entropy pass (`2K + 1`), then `alpha H`, `min`, add: `2K + 4` FLOPs/step,
  plus `|A_g|/kappa_clip` (2 FLOPs/sample); storage as variant P. Fractions differ from variant P by `1/(6K+2)`.
* **Wire scalars between shards: 0 extra** (the group reward sum `S_q` needed by `sign(G R_g - S_q)` is already
  shipped for the LOO baseline).

Totals for `K = 256`, `Lbar = 32`, binary64 storage (`N` = number of samples):

| N | base FLOPs | variant P extra FLOPs | P extra bytes | variant S extra FLOPs | S extra bytes |
|---:|---:|---:|---:|---:|---:|
| 1024 | 50,397,184 | 16,877,568 | 263,168 | 67,584 | 1,024 |
| 2048 | 100,794,368 | 33,755,136 | 526,336 | 135,168 | 2,048 |
| 4096 | 201,588,736 | 67,510,272 | 1,052,672 | 270,336 | 4,096 |
| 8192 | 403,177,472 | 135,020,544 | 2,105,344 | 540,672 | 8,192 |
| 16384 | 806,354,944 | 270,041,088 | 4,210,688 | 1,081,344 | 16,384 |
| 32768 | 1,612,709,888 | 540,082,176 | 8,421,376 | 2,162,688 | 32,768 |

Both costs are linear in `N` with no fixed term, so there is no crossover; the overhead fraction is the same at
every `N`:

```
variant P:  (2K + 3 + 2/Lbar) / (6K + 2)   = 33.49 % at K=256, Lbar=32;   <= 9/14 = 64.3 % for all K >= 2, Lbar >= 1
variant S:  (2 + 2/Lbar) / (6K + 2)        = 0.134 % at K=256, Lbar=32
```
**Guard at N = 1024:** variant P adds at most 16.9 MFLOP (33.5 % of the 50.4 MFLOP logit-level score work) and
263 kB. Relative to the full score computation of a model that produces the logits from a `d`-dimensional state
(`4 K d` FLOPs/step for the forward and backward `K x d` products) the fraction is below `(1 + 5/(2K)) / (2d)`
(< 3.3 % for `d >= 16`, `K >= 64`). `alpha = 0` must short-circuit the entropy pass (bit-identical to the base
estimator, zero regression). Measured in NumPy on this machine (`explore_05`, K=256, binary64, 4096-row chunks):
base 7.96 ms, with entropy 8.06 ms per 4096 steps, i.e. +1.2 % (the FLOP model counts `exp` as one FLOP and is
therefore pessimistic).

Check: `test_e2b_complexity_model_and_n1024_guard`.

---

### 10. Files

* `test_e2_entropy.py` — 24 tests, about 3.8 s, deterministic. Mutation check (`explore_09`): replacing `kappa_G`
  by `2 - J^G - (1-J)^G` fails 11 tests, replacing it by `kappa_G - 1` fails 12, setting `Cbar_G = 0` fails 3.
* `explore_01_enumeration.py` — brute-force estimator expectation vs closed forms (B0, B1, B5), 105 models.
* `explore_02_sympy_exact.py` — symbolic bandit enumeration (G = 2,3,4), curls, potential, variant-S exactness.
* `explore_03_dynamics.py` — thresholds, spurious attractors, time change, rates, escape times, B4, B5 zeros.
* `explore_04_misc.py` — B4-2 search, B6 thresholds, variant-S curl formula, floating-point hazards.
* `explore_05_evidence.py`, `explore_06_plateau.py` — multi-step flows (GAP evidence), K=3 variant-S fixed point,
  rounding constants, micro-benchmark.
* `explore_07_offpath_plateau.py` — off-path plateau experiment behind follow-up conjecture 1.
* `explore_08_variantS_ascent.py` — random search for variant-S descent directions (finds them for G >= 3; its
  G = 2 result was misleading, see `explore_10`).
* `explore_09_mutation_and_qform.py` — mutation check, first violation of the G = 2 quadratic-form bound, error report.
* `explore_10_variantS_g2_qform.py` — `lambda_min(K, eps)` table and the exact K = 3 family of Thm B5(e).
* `explore_11_published_variant.py` — Corollary PUB: enumeration, branch decomposition, weight table, descent
  interval, mutation check.

### 11. Follow-up conjectures

1. **Off-path plateau law (multi-step, variant P).** If the optimal branch hangs below a node `h` that the current
   policy avoids (`pi(h) ~ 1/(c t)`) and `p(best | h) = eps_0`, then `ln T_esc(alpha) / ln T_esc(0) -> 1/w(h)`,
   `w(h) = 1 + alpha kappa_G(J) H(h)`, as `eps_0 -> 0`: the modulation leaves the asymptotic rate and on-path
   plateaus unchanged (Thm B3(e)) but shortens off-path plateaus from `T` to `T^(1/w(h))`. Evidence
   (`explore_07`, `c = 0.6`, `G = 4`, `eps_0 = 0.02`): `T_esc = 1.08e9, 1.07e7, 8.5e5, 5.8e4, 6.5e3` for
   `alpha = 0, 0.25, 0.5, 1, 2`; log-ratio 1.285 vs `w = 1.334` at `alpha = 0.25` (1.260 at `eps_0 = 0.03`), still
   far from the limit at larger `alpha` (2.37 vs 3.67 at `alpha = 2`).
2. **Global convergence.** For tabular softmax trees with a unique optimal leaf and `alpha > alpha_crit(G,K)`,
   `J(theta(t)) -> J*` along `theta' = F_alpha(theta)` from every initial point (open even in the form needed here
   for `alpha = 0` without a lower bound on `pi(h)`).
3. **Variant S, G = 2: how fast does ascent fail with K?** Let `lambda_min(K, eps) := inf { q(v)/|v|^2 :
   sum_a v_a = 0, p_min/p_max >= eps }` (Thm B5(e)). Numerically it stays within 0.002 of `ln 2` down to
   `eps = 1e-9` (`K = 3`), `1e-6` (`K = 4`), `1e-3` (`K = 10`) and then decreases linearly in `ln(1/eps)` with slopes
   about `-0.054, -0.090, -0.33` (between `eps = 1e-20` and `1e-30`). Conjecture: `lambda_min(K, eps) =
   -c_K ln(1/eps) (1 + o(1))` with `c_K = sup { (delta <p', v'> - delta^2)/(delta^2 + |v'|^2) }` over `p'` in the
   `(K-2)`-simplex and `sum v' = -delta`; for `K = 3` this gives `c_3 = (2 sqrt(3) - 3)/6 = 0.0774` (approached
   slowly because the second token must also become rare). A proof would give the largest `alpha` for which variant S
   with `G = 2` is an ascent direction at vocabulary size `K` and probability floor `eps`.


# Part C — Floating-point analysis

*Merged from `scratch/coord-3/fp/FP_E2.md`.*

## FP-E2 — Floating-point bounds for tree and distinct-set quantities (claims P4–P6)

Machine checks: `test_fp_e2.py` (13 tests, 3 s). Exploration: `explore_e2.py` → `explore_e2.json`.
Arithmetic model, notation (u, γ_n, θ_n, c_f) and the lemmas on `rn_1_8_7` / `sr_1_8_7` are those of `FP_E1.md` §0:
`b64` (u = 2^-53, c_f = 2), `b32` (u = 2^-24, c_f = 4), `f7` = pure (1,8,7) with correctly rounded ops (**u = 2^-8**, c_f = 1).
A library call (exp, log, log1p) contributes c_f to the subscript of θ.

**Lemma L (elasticity of log1p).** If r ≥ 0 and r̂ = r(1+θ_a) then log1p(r̂) = log1p(r)(1+ζ) with |ζ| ≤ γ_a.
*Proof.* For θ ≥ 0: 0 ≤ log(1 + rθ/(1+r)) ≤ θ·r/(1+r) ≤ θ·log1p(r). For θ < 0 (|θ| ≤ au): 0 ≤ log(1 + r|θ|/(1+r̂)) ≤
|θ|/(1−|θ|)·r̂/(1+r̂) ≤ γ_a·log1p(r). ∎

### 1. P4 — post-order (count, sum) accumulation and LOO-sibling means

Tree with n leaves, leaf rewards R ∈ [0,1]; node v with children c_1..c_m computes N_v, S_v by left-to-right recursive
summation of the children's (N, S). Let a_i be the number of additions child i passes at its parent (a_1 = a_2 = m−1,
a_i = m−i+1), and h_v := max_i (h_{c_i} + a_i), h_leaf = 0 (the *addition depth*; h_v ≤ depth for binary trees,
h_v ≤ min(n_v − 1, Σ_{path}(deg−1)) in general).

**Theorem 4.1.** (a) *Counts are exact iff n ≤ 2^p*: 256 in (1,8,7), 2^24 in binary32, 2^53 in binary64 (every partial count
is an integer ≤ 2^p). First failure n = 2^p + 1 (in (1,8,7): fl(128+129) = 256; the running count saturates at 256).
(b) Ŝ_v = Σ_{leaves} R(1+θ_{h_v}); hence |Ŝ_v − S_v| ≤ γ_{h_v} S_v and the subtree mean fl(Ŝ_v/N̂_v) has relative error ≤ γ_{h_v+1}.
(c) *Binary rewards*: all S_v are integers ≤ n ≤ 2^p, hence exact.
(d) *LOO-sibling mean by subtraction*, V̂_j = fl(fl(Ŝ_p − Ŝ_{c_j})/(N_p − N_{c_j})):
 |V̂_j − V_j| ≤ γ_{h_p+2} V_j + (1+u)² (1+γ_{h_j}) γ_{a_j} · S_{c_j}/(N_p − N_{c_j}).
(e) *LOO-sibling mean by recomputation* (prefix/suffix sums over the siblings, O(m) per node, O(#nodes) in total):
 |V̂_j − V_j| ≤ γ_{h_sib + max(m−2,0) + 1} V_j, h_sib = max_{i≠j} h_{c_i}; no amplification.
*Proof.* (b) by induction, each leaf's term is multiplied by one (1+δ) per addition it passes; all terms are ≥ 0.
(d) Ŝ_p = Σ_i Ŝ_{c_i}(1+φ_i), |φ_i| ≤ γ_{a_i}; fl(Ŝ_p − Ŝ_{c_j}) = (Σ_{i≠j}Ŝ_{c_i}(1+φ_i) + Ŝ_{c_j}φ_j)(1+δ). The first group
equals num·(1+θ_{h_p+1}); the second is the *uncancelled rounding error of the dominant child*, bounded by
(1+u)(1+γ_{h_j})γ_{a_j}S_{c_j}. Divide by the exact count. (e) as (b). ∎

Reading of (d): the cancellation term is γ_{a_j}·S_c/(N_p − N_c) — only the roundings committed *at the parent* are amplified
(γ_1 for binary nodes), but by the factor S_c/(N_p−N_c) ≤ N_c/(N_p−N_c), up to n−1. In (1,8,7) (u = 2^-8) one dominant child
destroys the sibling mean; with binary rewards (c) makes subtraction and recomputation *bitwise identical*.

Empirical maxima over tree shapes {random (deg ≤ 4), balanced, caterpillar, star, one-dominant-child}, n ≤ 1024 (≤ 256 in f7):

| fmt | rewards | counts exact | sum rel/u | sum err/bound | LOO-sub rel/u | LOO-sub max abs err | LOO-sub err/bound | recompute rel/u | recompute err/bound |
|---|---|---|---|---|---|---|---|---|---|
| b64 | real | yes | 12.6 | 0.999 | 1.4e5 | 5.1e-14 | 0.96 | 14.2 | 0.81 |
| b64 | binary | yes | 0 (exact) | — | 0.92 | 5.4e-17 | 0.13 | 0.92 | 0.17 |
| b32 | real | yes | 14.3 | 0.997 | 3.9e5 | 3.0e-5 | 0.90 | 16.7 | 0.65 |
| b32 | binary | yes | 0 (exact) | — | 0.98 | 3.0e-8 | 0.13 | 0.98 | 0.19 |
| f7 | real | yes (n ≤ 256) | 10.4 | 0.992 | **256 (= 100 %)** | **0.44** | 0.89 | 15.4 | 0.65 |
| f7 | binary | yes (n ≤ 256) | 0 (exact) | — | 0.94 | 1.9e-3 | 0.13 | 0.94 | 0.17 |

Failing inputs (asserted): f7, S_child = 200, one sibling leaf R = 0.30078125: Ŝ_p = fl(200.3) = 200 ⇒ LOO-sibling mean 0
(100 % error); b32, S_child = 20000.25, sibling 0.3 ⇒ 0.30078 (error 7.8e-4 ≈ 0.66·u·S_child).
The bound (b) is attained to 99.9 %.

### 2. P5 — distinct-set Rao–Blackwell weights

For distinct outcomes with probabilities p_1..p_k observed in G i.i.d. draws, w_i = E[n_i | distinct set]/G
= p_i [x^{G−1}] e^{p_i x}Π_{j≠i}(e^{p_j x}−1) / (G [x^G] Π_j(e^{p_j x}−1)), Σ_i w_i = 1 (cross-checked: brute-force multinomial
enumeration in exact rationals ≡ exact series products, and the 60-digit mpmath evaluation of the claim's formula agrees to 3·10^-61).

**Factorisation.** With φ(y) = (e^y − 1)/y = Σ_{n≥0} y^n/(n+1)! and m := G − k,
  w_i = [x^m] e^{p_i x} Π_{j≠i} φ(p_j x) / (G · [x^m] Π_j φ(p_j x)).
The factor Π_j p_j — the *only* source of under/overflow when probabilities are small — cancels analytically.

**Algorithm RBW.** (1) q_j = 2^-e p_j with max_j q_j ∈ [1/2, 1) (exact). (2) φ_j[n] = fl(fl(φ_j[n−1]·q_j)/(n+1)),
ε_j[n] = fl(fl(ε_j[n−1]·q_j)/n), n = 1..m. (3) prefix products Pre_j = φ_1⋯φ_j and suffix products Suf_j = φ_j⋯φ_k by truncated
convolution (degree m, recursive summation). (4) Z̃ = Pre_k[m]; Ñ_i = [x^m](Pre_{i−1}·ε_i·Suf_{i+1}). (5) w_i = fl(Ñ_i/fl(G·Z̃)).
Cost (3k−2)(m+1)(m+2)/2 + k(m+1) multiply-adds, workspace 2k(m+1) scalars; for k = G returns fl(1/G) exactly.

**Theorem 5.1.** Every operation of RBW is an addition/multiplication/division of nonnegative numbers. If no intermediate
result underflows (e.g. (min_j q_j)^m/(m+1)! ≥ 2^-126), then
  |ŵ_i − w_i| ≤ γ_{c(k,G)} w_i,  **c(k,G) = 2(k+1)(G−k) + 2k ≤ 4kG**.
The computed weights are bitwise invariant under p ↦ 2^t p.
*Proof.* A monomial Π_j φ_j[n_j] (Σn_j = m) of Z̃ carries 2Σn_j = 2m roundings from step (2) and, in each of the k−1
convolutions, one multiplication and at most d ≤ m additions: Z̃ = Z(1+θ_a), a = 2m + (k−1)(m+1). The same count holds for
Ñ_i (i−2 prefix, k−i−1 suffix convolutions, one with ε_i, one final coefficient). Step (5) adds 2:
(1+θ_a)(1+δ)/((1+θ_a)(1+δ')) = 1+θ_{2a+2}, and 2a+2 = 2(k+1)m + 2k. ∎
*Remark (underflow of negligible monomials).* With ratios 1e8 and m ≥ 5 the monomials q_min^n do underflow in
binary32/(1,8,7). Each such event perturbs an intermediate coefficient by ≤ 2^-133 in absolute terms, all coefficients are
≤ e^k, and Z̃, Ñ_i ≥ 2^-m/(m+1)! ≥ 1.5e-18 for m ≤ 15, so (crude count, not a theorem) the extra relative error is < 1e-12.
The tests include these inputs and the bound γ_{c(k,G)} is asserted unchanged on them. For m ≥ 28 the leading coefficient
2^-m/(m+1)! itself leaves the binary32 normal range and step (1) must scale to max q ≈ m instead.

**Proposition 5.2 (data conditioning).** If each p_j is perturbed to p_j(1+e_j), |e_j| ≤ e, then
|w̃_i − w_i|/w_i ≤ ((1+e)/(1−e))^G − 1 (numerator and denominator are homogeneous polynomials of degree G with nonnegative
coefficients). Storing the probabilities in (1,8,7) therefore costs ≤ γ_{2G}; measured ≤ 7.4 % of this bound.

**Verdict on the claim.** "Subtraction-free ⇒ relative error ≤ γ_{c k G}" is **correct barring underflow** (c ≤ 4; exact
c(k,G) above). "Invariant to a common rescaling, so normalise to avoid under/overflow" is **refuted as a sufficient fix in
binary32 and (1,8,7)**: 1e-30 is representable (min normal 1.18e-38) but p_j² is not, and after a *common* rescaling the
coefficient [x^G]Π(e^{p_j x}−1) ≥ Π p_j still underflows when the ratios are extreme:

| fmt | method | cases (k ≤ 8, G ∈ {4,8,16}, 6 probability families) | non-finite | max rel/u among finite | max err/bound |
|---|---|---|---|---|---|
| b64 | RBW (φ) | 120 | 0 | 6.8 | 0.097 |
| b64 | claim formula, no rescaling | 120 | 16 (p ~ 1e±30, G = 16) | 5.6 | — |
| b64 | claim formula, common rescaling | 120 | 0 | 5.6 | — |
| b32 | RBW (φ) | 120 | 0 | 5.0 | 0.173 |
| b32 | claim formula, no rescaling | 120 | 47 | 588 | — |
| b32 | claim formula, common rescaling | 120 | **6** | **5.0e4** | — |
| f7 | RBW (φ) | 120 | 0 | 5.3 | 0.171 |
| f7 | claim formula, no rescaling | 120 | 49 | 5.2 | — |
| f7 | claim formula, common rescaling | 120 | **8** | 15.9 | — |

Failing inputs for the rescaled claim formula (asserted): b32 and f7, k = 7, G = 8, p = (1, 1e-8, 1.1e-8, …, 1.5e-8) ⇒ NaN
(Π p_j ≈ 1e-48 < 2^-149); b32, k = 8, G = 16, p_j = 10^(−8j/7) ⇒ finite but wrong by 2.7e4 u (subnormal precision loss).
Random stress of RBW (Dirichlet × 10^U(−8,0), 100–150 cases per format): max rel 6.0 u / 8.4 u / 6.2 u in b64 / b32 / f7, ≤ 17 % of the bound,
|Σŵ − 1| ≤ 7.8 u.
*Caveat for (1,8,7):* c(8,16) = 160 gives γ_160 = 1.67 — the worst-case bound is weak there (observed 5 u); accumulate in
binary32 and store in F_7 (error ≤ u_7 + γ^{(32)}_{160}(1+u_7) ≈ 1.003 u_7) if a guaranteed sub-1 % weight is required.

### 3. P6 — entropy from logits

**Algorithm H.** i* = argmax z; t_i = fl(z_i − z_{i*}) ≤ 0 (i ≠ i*); e_i = fl(exp t_i); r = fl(Σ_{i≠i*} e_i);
w = fl(Σ_{i≠i*} fl(e_i·(−t_i))); H = fl(fl(log1p r) + fl(w/fl(1+r))). (H = log(1+r) + w/(1+r) is a sum of two nonnegative terms;
the "1" of the maximal logit is never added into the sum whose logarithm is taken.)

**Theorem 6.1 (forward error).** Let H(t̂) be the exact entropy of the distribution with the *computed* differences t̂. Then,
for t̂_i ≥ −87 (no underflow of e^{t̂}; holds for z ∈ [−40, 40]),
  |Ĥ − H(t̂)| ≤ γ_{2K + 2c_f} H(t̂) (recursive sums),  |Ĥ − H(t̂)| ≤ γ_{2⌈log₂(K−1)⌉ + 2c_f + 4} H(t̂) (pairwise sums),
*uniformly down to the deterministic limit* H → 0.
*Proof.* ê_i = e^{t̂_i}(1+θ_{c_f}); r̂ = r(1+θ_{c_f+K−2}); ŵ = w(1+θ_{c_f+K−1}); by Lemma L, fl(log1p r̂) = log1p(r)(1+θ'), |θ'| ≤ γ_{2c_f+K−2};
1 + r̂ = (1+r)(1+ρ') with |ρ'| ≤ |θ_{c_f+K−2}|, so the quotient is w/(1+r)·(1+θ''), |θ''| ≤ γ_{2c_f+2K−1}; the final addition of
two nonnegative terms adds one rounding. Pairwise: replace K−2 by ⌈log₂(K−1)⌉. ∎

**Proposition 6.2 (data stage).** The rounding of the differences is a relative perturbation ≤ u of each t_i and
|H(t̂) − H(t)| ≤ 2u · max_i|t_i| · max(H) along the segment (since ∂H/∂t_i = −p_i(log p_i + H) and Σ_i p_i|log p_i + H| ≤ 2H):
condition number ≤ 2 max|t_i| (≈ max|t| near determinism); it vanishes when the differences are exact.

| fmt | K | recursive: rel/u, bound/u, err/bound | pairwise: rel/u, bound/u, err/bound | naive `log(Σe)` max rel. err | data stage / bound |
|---|---|---|---|---|---|
| b64 | 2 | 3.6, 8, 0.45 | same | 2.7e-2 | (not measurable in b64) |
| b64 | 16 | 3.9, 36, 0.11 | 3.9, 16, 0.24 | 2.6e-2 | |
| b64 | 1024 | 20.8, 2052, 0.010 | 1.7, 28, 0.059 | 2.4e-2 | |
| b32 | 2 | 4.1, 12, 0.35 | same | 5.7e-2 | 0.49 |
| b32 | 16 | 5.4, 40, 0.14 | 3.6, 20, 0.18 | 5.5e-2 | 0.23 |
| b32 | 1024 | 20.2, 2056, 0.010 | 3.0, 32, 0.095 | 3.7e-2 | 0.04 |
| f7 | 2 | 3.0, 6.14, 0.48 | same | 0.15 | 0.44 |
| f7 | 16 | 3.2, 39.2, 0.082 | 3.2, 14.8, 0.22 | 0.15 | 0.23 |
| f7 | 1024 | **50.6 (20 %)**, vacuous | 2.1, 28.9, 0.072 | 0.20 | 0.04 |

(six logit families: σ = 1, σ = 10, uniform[−40,40], near-uniform, near-deterministic, all-equal).
*Near-deterministic behaviour.* The naive form log(Σ_i e^{t_i}) + … absorbs r into the 1: failing inputs z = (0, −8) in
(1,8,7): 2.686e-3 instead of 3.018e-3 (11 %), Algorithm H: 3.021e-3; z = (0, −40) in binary64: 1.699e-16 instead of
1.742e-16 (2.4 %), Algorithm H exact to the last digit. *Large K in (1,8,7).* Recursive accumulation saturates at 2^8:
K = 1024 uniform gives H = 5.5625 instead of 6.9315; pairwise gives 6.9375 (0.22 u). Use pairwise (or binary32) accumulation
whenever K − 1 ≥ 1/u = 256.

### 4. Status of the claims

| claim | verdict |
|---|---|
| P4 sums: γ_{addition depth}; counts exact up to n = 2^p (256 / 2^24 / 2^53) | proven + tested |
| P4 LOO-sibling by subtraction | proven bound with explicit cancellation term γ_{a_j}S_c/(N_p−N_c); 100 % error in (1,8,7) on a dominant child (failing input); exact for binary rewards; recomputation bound γ_{h+m−1} proven + tested |
| P5 subtraction-free ⇒ γ_{c k G} | proven + tested with c(k,G) = 2(k+1)(G−k)+2k for Algorithm RBW (k ≤ 8, G ≤ 16, ratios to 1e8, scales 1e±30) |
| P5 "common rescaling avoids under/overflow" | **refuted** in binary32/(1,8,7) (NaN at k=7, G=8, ratio 1e8); **corrected** by the φ-factorisation |
| P6 | proven + tested: γ_{2K+2c_f} / γ_{2⌈log₂(K−1)⌉+2c_f+4}, uniform near determinism; recursive accumulation fails in (1,8,7) at K = 1024 |

Complexity: P4 accumulation n−1 additions per field, recomputed LOO-sibling ≤ 3 additions per child; RBW (3k−2)(m+1)(m+2)/2 + k(m+1)
multiply-adds per context, m = G−k (k = 8, G = 16: 1062); entropy 2(K−1) flops + (K−1) exp + 1 log1p per position.
