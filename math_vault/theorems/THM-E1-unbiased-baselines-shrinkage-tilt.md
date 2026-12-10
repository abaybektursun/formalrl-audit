# THM-E1 — Unbiased score-function baselines under endogenous stopping lengths: complete characterisation, exact variance, cross-context shrinkage, normalisation tilt

**Problem:** E1 (Track E), `PROBLEMS.md`. **Coordinator:** `math-swarm-3-stochastic-dynamical`.
**Machine verification:** `verify/test_thm_e1_unbiased_baselines_shrinkage_tilt.py` (exact enumeration; no Monte Carlo).
**Complexity tables (JSON):** `benchmarks/e1_baselines/complexity.json`.

This summary states what is proven, what was refuted and what is still open. Part A contains the full statements and proofs,
Part B the floating-point analysis. Test names cited inside the parts are unchanged in the merged verification file; file
paths inside the parts refer to the working copies under `scratch/coord-3/`.

## S.1 Answer to the problem as posed

PROBLEMS.md asks (1) for the complete space of strictly unbiased score-function baselines under variable stopping times, and
(2) for closed-form empirical-Bayes / James–Stein cross-context shrinkage control variates that "strictly dominate both
constant leave-one-out and length-regression leave-one-out in mean-squared gradient error across ALL `(p_q, Corr(L,R))`
regimes, with finite-sample non-asymptotic risk bounds".

1. **(1) is proven** (Part A, Thm 1). In tabular softmax the bias of `ghat = (1/G) sum_g sum_t (R_g - b_{g,t}) s_{g,t}` has
   the exact coordinates `-(1/G) P(h) p(a|h) sum_g [beta_{g,t}(h,a) - betabar_{g,t}(h)]`, where `beta` is the conditional mean
   of the baseline given the sample's history and current action. Hence `ghat` is unbiased **iff** the `g`-summed conditional
   baseline does not depend on the current action. Consequences:
   * every baseline built from the sample's own past, the other samples, other contexts and independent randomness is
     exactly unbiased — including the "at-risk-set" baseline (mean reward of the other samples still running at step `t`);
   * a length-regression baseline evaluated at the sample's **own** length is biased by exactly `-E[betahat] grad E[L]`
     (Cor 1.4): when failures are long it adds a length-inflation direction;
   * for general (shared-parameter) policies the tabular condition is sufficient but not necessary.
2. **(2) is false as stated; the true statements are proven.**
   * *Against length-regression LOO.* That baseline is biased, but its variance can lie below the floor `V*/G` of every
     unbiased trajectory-level baseline, so it has smaller MSE for all batch sizes `B <= B_crit`. In an explicit `G = 4`
     instance `B_crit = 92` against every trajectory-level unbiased baseline (64 against every predictable one), and
     `B_crit = infinity` at a stationary point of a non-tabular parametrisation (Part A, Thm 3.7).
     An unbiased estimator wins exactly when `B > B_crit`.
   * *Against constant LOO.* With oracle coefficients, shrinkage weakly dominates constant LOO, strictly when failures are
     longer (or shorter) in every context (Thm 3.5(a,b)). But for `G in {4, 8, 16}` there are explicit priors at which
     constant LOO is the unique optimum of the whole affine shrinkage family, so every data-driven rule in the family is
     strictly worse there (Thm 3.5(c,d)); every fixed coefficient `c != 1` loses somewhere (Thm 3.4); and the textbook
     James–Stein rule loses on heterogeneous priors (risk ratio 1.445 at `G = 4`, `p = (0.05, 0.5, 0.95)`).
   * *What holds with finite samples.* An exact criterion for when a fixed coefficient beats LOO (`1 - c < 2 N1/Q`, Thm 3.4);
     exact unbiasedness and an exact conditional-risk identity under cross-fitting (Thm 3.2); exact cross-context covariance,
     zero under one-directional cross-fitting (Thm 3.3); and a finite-sample oracle inequality for cross-fitted selection from
     a finite dictionary with remainder `M_rho sqrt(log M/(2n))` (Thm 3.6). The rate is slow; a fast-rate bound is open.
3. **Exact variance** (Thm 2.1): for every trajectory-level baseline that does not look at the sample's own trajectory,
   `TrCov(ghat_q) = V*/G + E|Delta|^2`, so `V*/G` (the oracle constant `b* = E[R|S|^2]/E|S|^2`) is a hard floor. For affine
   LOO baselines this gives the closed form of Cor 2.2; constant LOO pays an *endogeneity penalty* `(p - b*)^2 E|S|^2 / G`.
   When the score energy is proportional to length and failures are three times longer, the penalty equals the LOO
   reward-noise term at `G = 4, p = 3/4` and at `G = 5, p = 1/2`, and exceeds it for larger `G` (ratio up to `(G-1)/3`).
4. **Normalisation tilt** (Thm 4): dividing each sample's term by its own length ascends `E[R/L]` and turns the baseline
   into a `-b grad E[1/L]` term; any normaliser that excludes the sample keeps the direction and gives the context weight
   `E[1/D_{-g}]`; with failures three times longer, per-group mean-length normalisation gives easy prompts exactly three times
   the weight of hard ones (ratio `(3G-2)/(G+2)` for the inclusive normaliser).

## S.2 Status of every claim

| Claim | Status | Where |
|---|---|---|
| Complete characterisation of unbiased baselines (tabular iff; general parametrisations sufficient only) | proven | A §1 |
| Own-length regression bias `-E[betahat] grad E[L]`; at-risk-set baseline unbiased | proven | A §1 |
| Variance identity `TrCov = V*/G + E|Delta|^2`; affine-LOO closed form; uniform LOO weights optimal among linear LOO | proven | A §2 |
| Per-history variance floor `V**/G` | proven for tabular softmax only | A §2 (GAP-4) |
| "Length-weighted LOO is never better than constant LOO when R is independent of L" | **open** — diagonal term only | A §2.7 (GAP-3) |
| Oracle shrinkage coefficient `c*`, conditional-risk identity, cross-fitted unbiasedness, cross-context covariance | proven | A §3 |
| Strict dominance over constant LOO and length-regression LOO in all regimes | **refuted** | A §3.5, 3.7, 3.9; `kills/KILL-E1-js-strict-dominance.md` |
| Impossibility of a uniformly dominating rule in the affine family | proven when cross-context covariances vanish and contexts are i.i.d. | A §3.5(d) (GAP-2) |
| Finite-sample oracle inequality | proven at slow rate for finite dictionaries; fast rate **open** | A §3.6 (GAP-1) |
| Normalisation tilt, closed forms | proven | A §4 |
| Self-inclusive common baselines (Cor 1.6); forward-computable score energy | proven | S.6 |
| Zeng et al. oracle / plug-in coefficient can lose to constant LOO (with and without endogeneity) | proven (exact instances) | S.6 |
| Floating-point bounds | see Part B | B |

## S.3 Three-gate checklist

* **Gate 1 (proof).** Parts A–B. For these stochastic estimators the charter's "adjoint" requirement is met as
  "exact expectation (bias) + exact variance"; each estimator is the reverse-mode gradient of the stop-gradient surrogate
  `(1/G) sum_g sum_t (R_g - b_{g,t}) log p_theta(z_{g,t} | z_{g,<t})` with the coefficients frozen.
* **Gate 2 (tests).** Exact enumeration of all `G`-tuples (`G in {2,3,4}`) of tabular softmax sequence models with a stop
  action: unbiasedness and bias laws to `1e-12`, variance identities to `1e-11`, exact binomial sums for the multi-context
  results, and `(1,8,7)` / binary32 checks of the baseline arithmetic.
* **Gate 3 (complexity).** Part A §6: sum-minus-self sufficient statistics `(n, sum R, sum L, sum LR)` per context,
  `13G - 3` flops per context against `3G^2 + G` for the direct loop, crossover at `G = 4` (direct loop used for `G <= 3`),
  hence no regression at `N = 1024` for `G in {4, 8, 16}`; `2 P d` wire scalars independent of `N`.

## S.4 Prior art and what is new here

Sources opened by the literature scout this session are listed in `notes/coord-3/literature/LIT-E1-E2-F1.md`.

* **The unbiased cross-context James–Stein baseline is not new.** Zeng, Zhou, Arora and Zanette (arXiv 2511.03710) give the
  two-level leave-one-out shrinkage baseline, its unbiasedness (their Prop. 1) and the oracle coefficient
  `lambda* = ((n-1)/n) v/(s+v)` with a plug-in. Their target is the context mean `E[R | x]`, not the score-weighted `b*`, and
  they give no finite-sample bound for the estimated coefficient. Exact instances where their coefficient loses to constant
  LOO are in S.6. (The scout notes the paper's printed batch mean and the
  variance used in its proof are inconsistent; see §4b of the literature file.)
* The optimal constant baseline `b* = E[R|S|^2]/E|S|^2` is classical (Weaver–Tao 2001, Greensmith et al. 2004; cited via
  OPO, arXiv 2505.23585, eq. 9 — the originals were not opened). Its length form `E[RL]/E[L]` is OPO eq. 12; the token-level
  version is the Optimal Token Baseline (arXiv 2602.07078, Thm 4.1).
* **The score-norm-weighted LOO baseline is published.** OBLR-PO (arXiv 2511.23310, Thm 7 and eq. (31), opened by the
  scout in the E5 pass) gives b = E[|grad log pi|^2 F]/E|grad log pi|^2 and its within-context leave-one-out estimate
  sum_{j != i} s_j R_j / sum_{j != i} s_j, with exact norms from an extra backward pass. Our contributions relative to it are
  the forward-only exact energy W (S.6), the cross-context coefficient lam_grad = N1/Q and the variance identity behind it.
* Sufficiency of history-measurability for unbiasedness is standard (Zeng et al. Prop. 1; OTB §5.1). The length bias of
  per-sample normalisation is described qualitatively in Dr. GRPO (arXiv 2503.20783, §3.1).
* **Two published statements conflict with Thm 1 once length is endogenous.** VL Norm (arXiv 2509.07558) calls weights
  `proportional to L_i^(-alpha)` unbiased by treating lengths as fixed; OPO and OTB baselines include the sample itself with
  length or energy weights. By Thm 1 both change the expected direction when the length depends on the trajectory; the
  scout's toy enumeration agrees (cosine 0.9948 at `G = 3`). This is a statement about their exogeneity assumption, checked
  here only on small tabular models.
* Not found in any opened source: the "iff" of Thm 1 and the own-length bias formula; the variance identity of Thm 2.1 and
  its affine-LOO closed form; the dominance criterion, the exceptional priors and the impossibility statement of Thm 3.4–3.5;
  the finding that biased length-regression can beat every unbiased trajectory-level baseline for `B <= B_crit`; the closed
  tilt functions of Thm 4.

## S.5 Refuted claims (see `kills/`)

* `KILL-E1-js-strict-dominance.md` — cross-context shrinkage strictly dominates constant LOO in all regimes.
* `KILL-E1-length-regression-own-length.md` — a LOO length-regression baseline evaluated at the sample's own length is unbiased.
* `KILL-E1-length-normalisation.md` — per-sample or inclusive group-mean length normalisation preserves the gradient direction.


## S.6 Addendum — self-inclusive baselines and the published shrinkage estimator (finished by the lead)

The E1 theorist's revision after the literature pass stopped partway (usage limit). The tests it had written are in the
merged file. Their statements and verified numbers are below; Part A predates them. One unfinished claim (an `O(G^-2)` accuracy
statement for energy-weighted self-inclusive baselines) failed its own check at `G = 2` and was **removed**, not weakened.

**Cor 1.6 (self-inclusive common baseline; exact).** Let `bhat = phi(tau_1, ..., tau_G)` be any symmetric baseline that
includes the sample itself. Then `E[(1/G) sum_g (R_g - bhat) S_g] = mu - (1/G) grad_theta E_theta[phi]`, with `phi` held
fixed as a function of the tuple. For `bhat = sum_j w_j R_j / sum_j w_j` this equals
`mu - (1/G) sum_g E[w_g (R_g - bhat_{-g}) S_g / sum_j w_j]`.
*Proof.* `grad_theta E[phi(tau_1..tau_G)] = E[phi sum_g S_g]` (score identity for the product law). For the weighted mean,
`bhat - bhat_{-g} = w_g (R_g - bhat_{-g}) / sum_j w_j` and `E[bhat_{-g} S_g] = 0`. QED
Consequences (exact enumeration, `test_e1_T1_self_inclusive_common_baseline_exact_gradient_identity`):
* `w = 1`: `(1 - 1/G) mu` (Cor 1.5).
* `w = L` (the OPO eq. 12 baseline): the direction changes (cosine with `mu` below 0.9985 on the generic model). The
  expansion is `mu - grad b^L/G - grad c_2/G^2 + O(G^-3)` with `b^L = E[LR]/E[L]` and
  `c_2 = (b^L E[L^2] - E[L^2 R])/E[L]^2`.
* Two-point world (failures three times longer): inside a context it is a pure rescaling `kappa_G(p) mu`, with
  `kappa_G(0) = 1 - 1/(3G - 2)` and `kappa_G(1) = (G-1)/(G+2)`. Across contexts this is a difficulty tilt: at `G = 4`,
  always-solved contexts get 5/9 of the weight of never-solved ones.
This is the exact version of the literature scout's conjecture C1 and is the precise sense in which the OPO/OTB
self-inclusive weighted baselines change the expected direction.

**Score energy is forward-computable** (`test_e1_T2_score_energy_is_forward_computable_and_length_is_an_approximation`). In
tabular softmax `|S|^2 = W := sum_t (1 - 2 pi_t(z_t) + |pi_t|^2)` pathwise, so `b* = E[RW]/E[W]` needs no backward pass. The
length proxy `E[RL]/E[L]` (OPO eq. 12) is exact iff `Cov(R, W/L) = 0` under the length-biased law. It is off by 0.0127 / 0.0224
on the generic model and by 50 % in the root-stop world at `p = 1/2` (1/4 against the exact 1/6).

**Comparison with Zeng et al. (arXiv 2511.03710)** (`test_e1_T3_zeng_two_level_loo_shrinkage_competitor`). Their baseline
`(1 - lam) LOO-mean + lam (mean of the other contexts' means)` is the `(a, c)` family with `c = 1 - lam`, so Thm 3.2–3.4 apply:
* exactly unbiased, with the conditional-risk identity (enumeration, `B = 3`, `G = 2`, shared parameters);
* their oracle `lam* = ((n-1)/n) v_2/(s_2 + v_2)` is exactly the minimiser of the **unweighted baseline MSE**
  `sum_q E(b - p_q)^2` under the `(m-1)` reading of their appendix. Under the printed full-mean reading the minimiser is
  `(n-1) v_2/(n(s_2 + v_2) - v_2/m)`;
* the minimiser of the gradient MSE is `lam_grad = N1/Q` (Thm 3.4). The two differ whenever score energy is heterogeneous or
  length is endogenous.

Exact aggregate gradient risks (lower is better):

| `G` | context success rates (type A: failures 3x longer) | constant LOO | Zeng oracle `lam*` | Zeng plug-in (eqs. 10, 13–16) | gradient-optimal `lam` | pooled energy-weighted mean (§3.8) |
|---|---|---|---|---|---|---|
| 4 | (0.5, 0.5, 0.5) | 0.93750 | 0.65104 | 0.69809 | 0.64482 | 0.24514 |
| 4 | (0.3, 0.5, 0.7) | 0.92150 | 0.69291 | 0.71935 | 0.66332 | 0.26251 |
| 4 | (0.05, 0.5, 0.95) | 0.52744 | 0.48711 | **0.54682** | 0.46617 | 0.26639 |
| 4 | (0.6, 0.8, 0.95, 0.95) | 0.91369 | **0.91615** | 0.89746 | 0.90149 | 0.29865 |
| 8 | (0.5, 0.5, 0.5) | 0.72321 | 0.60379 | 0.62088 | 0.60221 | 0.20878 |
| 8 | (0.2, 0.5, 0.8) | 0.71010 | 0.64920 | 0.64290 | 0.60539 | 0.22406 |
| 8 | (0.5, 0.7, 0.9) | 0.75767 | 0.74713 | **0.76605** | 0.74655 | 0.12416 |

Bold entries are worse than constant LOO. Further exact instances:
* `G = 8`, `p = (0.6, 0.8, 0.9, 0.9)`: Zeng oracle 1.00442 against LOO 0.99849.
* The exceptional configuration of Thm 3.5: every `lam in (0, 1]` loses; LOO 32/27, Zeng oracle 1.345277, plug-in 1.374861.
* **No endogeneity at all** (`b* = p` in every context), heterogeneous energy (ten one-step contexts and two eight-step
  contexts), `G = 16`: LOO 1.056250, Zeng oracle 1.084508 (`lam* = 0.3404`, more than twice `lam_grad = 0.1440`),
  gradient-optimal 1.023398.
* Plug-in at `B = 4`, `G = 8`, no endogeneity: 1.0107 times LOO.

The pooled energy-weighted mean beats all four in every row of the table (worst ratio 0.5714 to the best of the other four).
The scout's energy-weighted coefficient C2 repairs the `G = 16` instance (1.026125) but is neither optimal nor dominant over
`lam*` (1.111505 against 1.101209 on three no-endogeneity contexts).

*Reading.* The published estimator is unbiased and often helps, but its coefficient targets the wrong loss for policy
gradients: it can lose to plain LOO even without length endogeneity.


## S.7 Gate 4 — drop-in implementation `impl/e1_unbiased_baselines_shrinkage_tilt.py`

248 lines, numpy only, added after the charter update. It is tested in the merged verification file (part `e1impl`, 16 tests)
against naive binary64 loop oracles (`math.fsum` LOO loops on ragged groups of sizes 0–1023, the at-risk loop, `|S|^2` of the
tabular model, the Zeng et al. verbatim rule, the Thm 3.4 aggregate risks, and the E5 reference rule) to `< 1e-11`, and for exact
unbiasedness by enumeration of all `G`-tuples to `1e-12`, including (1,8,7)-rounded baselines. A deliberate 19-defect mutation
check was run by the implementer; all 19 defects were caught.

| function | theorem | notes |
|---|---|---|
| `loo_sum`, `loo_mean` | Part B §2 | direct loop for `G <= 3` (bitwise equal to the tree there), sum-minus-self only where exact (integer data, group sum `<= 2^p`), otherwise inside–outside tree: `tau_g`-free, hence exactly unbiased under rounding |
| `weighted_loo` (length or energy weights), `score_energy` (forward `W`), `at_risk_baseline` | Thm 1, S.6 | `W = sum_t (1 - 2 pi_t(z_t) + |pi_t|^2)` from logits, cancellation-free |
| `crossfit_coeffs(rule=...)` | Thm 3.2–3.4, S.6, THM-E5 | rules `loo` (default), `ews`, `pooled_ew`, `zeng`, fixed `c`, callable; coefficients from an inside–outside tree over the other contexts, so bitwise independent of the context itself |
| `shrink` (forms A/B), `dominance`, `beats_loo` | Part B §3, Thm 3.4 | `1 - c < 2 N1/Q` criterion; Zeng `lam*` for comparison |
| `length_normaliser(mode="loo")` | Thm 4 | the sample-excluding normaliser keeps the direction; inclusive and per-sample need `biased=True` |

(1,8,7) per-entry bounds are asserted. At `G = 4 / 64 / 1024` the observed LOO-mean error is 2.1 / 3.7 / 5.6 `u` against bounds of
4.1 / 12.6 / 21.7 `u`. Sum-minus-self on `R = 1^1024` in (1,8,7) returns about 0.25 instead of 1 (asserted as a negative control).
Advantages are formed in binary64: rounding `A = R - b` to nearest would add the Part B Thm 1.3 bias.

**Cost** (leave-one-out stage, per batch of `N = B G` samples; full table in the implementer's notes). At `N = 1024`:

| G | flops direct loop | flops tree | flops EWS stage | bytes tree (b64) | wire scalars (P = 8) |
|---|---|---|---|---|---|
| 4 | 3,072 | 2,816 | 29,646 | 14,336 | 160 |
| 8 | 7,168 | 3,456 | 21,966 | 15,360 | 160 |
| 16 | 15,360 | 3,776 | 18,126 | 15,872 | 160 |

At `N = 32768` (`G = 16`) the corresponding values are 491,520 / 120,832 / 581,582 flops, 507,904 bytes and 160 wire scalars.
The tree is never slower than the direct loop for `G >= 4`, so there is no regression at `N = 1024`. Measured wall time at
`N = 1024` is 0.15 ms (`loo_mean`) and 0.40 ms (cross-fitted EWS).

---


# Part A — Theorems and proofs

*Merged from `scratch/coord-3/e1/THM-E1-draft.md`.*

## THM-E1 (draft) — Unbiased score-function baselines under variable stopping times: complete characterisation, exact variance, cross-context shrinkage, normalisation tilt

Coordinator: `math-swarm-3-stochastic-dynamical`. Track E, problem E1.
Machine verification: `scratch/coord-3/e1/test_e1_core.py` (23 tests, exact enumeration, about 2 s).

### Status at a glance

| Target | Verdict |
|---|---|
| T1 characterisation | **Proven** (Thm 1, Cor 1.1–1.5). Tabular condition is necessary and sufficient; for general parametrisations it is sufficient, not necessary (explicit instance). |
| T2 exact variance | **Proven** and generalised: Pythagorean identity `TrCov = V*/G + E|Delta|^2` for every trajectory-level baseline (Thm 2.1), lead's affine formula is the special case (Cor 2.2), general LOO/dictionary form (Thm 2.3), per-history floor (Thm 2.5). |
| T3 shrinkage | Lead's `c*` formula **proven** (Thm 3.1). Cross-fitted unbiasedness, exact conditional-risk identity, exact cross-context covariance **proven** (Thm 3.2–3.4). Oracle inequality **proven** (slow rate, Thm 3.6). **"Strict dominance in all regimes" is REFUTED** (Thm 3.5(d), Thm 3.7, Section 3.9) with exact instances; the true statements are Thm 3.4, 3.5, 3.6, 3.7. |
| T4 tilt | **Proven** (Thm 4 (a)–(d)); closed forms incl. endpoint tilts. |
| Open | GAP-1..GAP-4 in Section 8. |

### 0. Setting, assumptions, notation

* **Model.** Finite action set (tokens and a STOP action). A trajectory `tau = (z_1..z_L)` is generated by `z_t ~ p_theta(. | z_<t)`; it ends when STOP is drawn or when `L = L_max`. Hence `1{t <= L}` is a function of `z_<t` and `L` is a function of `tau` (a stopping time of the action filtration). `R(tau) in [0,1]` does not depend on `theta`.
* **Scores.** `s_t = grad_theta log p_theta(z_t | z_<t)`, `S = sum_{t<=L} s_t = grad_theta log p_theta(tau)`. `E[s_t | z_<t] = 0`.
* **Tabular softmax.** One free logit `theta_{h,a}` per (non-terminal history `h`, action `a`); then `s(h,a) = e_{h,a} - sum_z p(z|h) e_{h,z}` lives in the coordinate block of `h`, blocks of different histories are orthogonal, and `|s(h,a)|^2 = 1 - 2 p(a|h) + sum_z p(z|h)^2 <= 2`.
* **Sampling.** `B` contexts; context `q` has `G >= 2` i.i.d. trajectories `tau_{q,1..G} ~ p_theta(.|x_q)`; contexts are independent. `zeta` denotes independent auxiliary randomness.
* **Per-context constants** (index `q` dropped when unambiguous): `p = E R`, `sigma^2 = Var R`, `mu = grad J = E[R S]`, `eps = E|S|^2` (score energy), `b* = E[R|S|^2]/eps`, `V* = E[(R-b*)^2 |S|^2] - |mu|^2`.
  Always `p - b* = -Cov(R,|S|^2)/eps` and `|mu|^2 <= sigma^2 eps` (Cauchy–Schwarz on `mu = E[(R-p)S]`).
* **Estimators.** `ghat_q = (1/G) sum_g sum_{t<=L_g} (R_g - b_{g,t}) s_{g,t}`, `ghat = (1/B) sum_q ghat_q`. A *trajectory-level* baseline has `b_{g,t} = b_g`. `TrCov(X) = E|X - EX|^2`.
* **Named baselines.** constant LOO `Rbar_{-g} = (G-1)^{-1} sum_{g'!=g} R_g'`; length-weighted LOO `b^LW_g = sum_{g'!=g} L_g' R_g' / sum_{g'!=g} L_g'`; energy-weighted LOO `b^EW_g` (weights `|S_g'|^2`); length-regression LOO `b^LR_g = ahat_{-g} + betahat_{-g} L_g` (OLS of `R` on `L` over the other samples, evaluated at the sample's own length; slope 0 if the other lengths coincide); at-risk-set baseline `b^AR_{g,t}` = mean of `R` over other samples with `L_g' >= t` (LOO mean if none).

### 1. Theorem 1 — the complete space of unbiased baselines

Let `b_{g,t}` be integrable random variables (arbitrary dependence on all trajectories, all contexts, `zeta`). Put
`beta_{g,t}(h,a) = E[b_{g,t} | z_{g,<t} = h, z_{g,t} = a]` and `betabar_{g,t}(h) = sum_z p(z|h) beta_{g,t}(h,z)`.

**Theorem 1.** (i) For every differentiable parametrisation,

    E[ghat_q] - mu_q = -(1/G) sum_g sum_t E[ 1{t<=L_g} (beta_{g,t}(h_t,z_t) - betabar_{g,t}(h_t)) s_{g,t} ].

(ii) For tabular softmax the bias has the explicit coordinates

    (E[ghat_q] - mu_q)_{(h,a)} = -(1/G) P(h) p(a|h) sum_g [ beta_{g,|h|+1}(h,a) - betabar_{g,|h|+1}(h) ],

so `ghat_q` is unbiased at `theta` **iff** `sum_g [beta_{g,t}(h,a) - betabar_{g,t}(h)] = 0` for every reachable non-terminal history `h` (`t = |h|+1`) and every action `a` with `p(a|h) > 0`.
(iii) For a general parametrisation `lambda(theta)` of the logits with Jacobian `J = d lambda / d theta`, `Bias_theta = J^T Bias_lambda`; unbiasedness holds iff the tabular bias vector lies in `ker J^T`. The tabular condition is sufficient but not necessary.

*Proof.* `E[R_g S_g] = sum_tau p(tau) R(tau) grad log p(tau) = grad sum_tau p_theta(tau) R(tau) = mu` (finite sums). For the baseline term, `1{t<=L_g}` is `sigma(z_{g,<t})`-measurable and `s_{g,t}` is `sigma(z_{g,<=t})`-measurable, so by the tower property
`E[1{t<=L_g} b_{g,t} s_{g,t}] = sum_h P(h) sum_a p(a|h) beta_{g,t}(h,a) s(h,a)`, the sum running over non-terminal `h` with `|h| = t-1`. Since `sum_a p(a|h) s(h,a) = 0`, `beta` may be replaced by `beta - betabar`; this is (i). In the tabular case
`sum_a p(a|h)(beta - betabar)(h,a) [e_{h,a} - sum_z p(z|h) e_{h,z}] = sum_a p(a|h)(beta - betabar)(h,a) e_{h,a}` because `sum_a p(a|h)(beta-betabar)(h,a) = 0`. The vectors `e_{h,a}` are linearly independent, which gives (ii). (iii) is the chain rule `s^theta = J^T s^lambda`. QED

**Corollary 1.1 (structure of the valid space).** For one sample `g` and step `t` let the *innovation space* be `I_{g,t} = { phi(z_{g,<=t}) 1{t<=L_g} : E[phi | z_{g,<t}] = 0 }`. In tabular softmax the `g`-th term is unbiased iff `b_{g,t} 1{t<=L_g}` is `L^2`-orthogonal to `I_{g,t}`, i.e. iff `E[b_{g,t} | z_{g,<=t}]` is `sigma(z_{g,<t})`-measurable. Hence the per-sample valid space is the closed linear space `I_{g,t}^perp`, and every valid baseline decomposes as
`b_{g,t} = c_{g,t} + nu_{g,t}` with `c_{g,t} = E[b_{g,t} | z_{g,<t}]`-type *predictable* part and `E[nu_{g,t} | z_{g,<=t}] = 0`.
(Proof: `E[b phi] = sum_h P(h) sum_a p(a|h)(beta-betabar)(h,a) phi(h,a)` for `phi in I`; take `phi = beta - betabar`.) The `nu`-part is not vacuous: `nu = R_g - E[R_g | z_{g,<=t}]` turns the estimator into the action-value (Rao–Blackwellised) estimator; it requires model knowledge (bridge to E2).

**Corollary 1.2 (symmetric rules).** If the rule is permutation-equivariant in `g`, `beta_{g,t}` does not depend on `g` and the `g`-summed condition is equivalent to the per-sample condition. Without symmetry the per-sample biases can cancel: `G = 2`, `b_1 = +L_1`, `b_2 = -L_2` has per-sample bias vectors `-/+ grad E[L]/2` (`|grad E[L]| = 0.437` in the test instance) and total bias exactly 0.

**Corollary 1.3 (predictable class).** Any `b_{g,t} = f(t, z_{g,<t}, tau_{-g}, other contexts, zeta)` is valid: `beta_{g,t}(h,a)` does not depend on `a` because `(tau_{-g}, other contexts, zeta)` is independent of `tau_g`. Products and data-driven mixtures of such baselines with weights from the same class stay in the class. In particular the LOO mean, `b^LW`, `b^EW`, the **at-risk-set baseline `b^AR`** (a function of `(t, tau_{-g})`), the elapsed-time regression `ahat_{-g} + betahat_{-g} t`, and every cross-fitted shrinkage of Section 3 are exactly unbiased.

**Corollary 1.4 (length-regression LOO is biased).** For `b_g = ahat_{-g} + betahat_{-g} L_g` with any `(ahat, betahat)` computed from `tau_{-g}`:

    E[b_g S_g] = E[betahat_{-g}] grad_theta E[L],      E[ghat_q] = mu_q - E[betahat_{-g}] grad_theta E[L].

*Proof.* `E[ahat S_g] = E[ahat] E[S_g] = 0`; `E[betahat L_g S_g] = E[betahat] E[L S] = E[betahat] grad E[L]` since `L` is a function of `tau`. QED
In tabular softmax with `L_max >= 2`, `grad E[L] != 0` (the root STOP coordinate is `P(stop)(1 - E[L]) != 0`), so the estimator is biased whenever `E[betahat_{-g}] != 0`. It is an unbiased estimator of `grad [ J - betabar E L ]` with `betabar` frozen: when failures are long (`betabar < 0`) it adds a spurious *length-inflation* ascent direction. It is unbiased "by accident" when `grad_theta E[L] = 0`, e.g. a two-head parametrisation whose stop law does not depend on `theta` (test: tabular bias norm > 0.02, `theta`-space bias < 1e-12) — this is the instance showing that the tabular condition is not necessary in Thm 1(iii).

**Corollary 1.5 (inclusive mean).** `b_g = Rbar` (own sample included) gives `E[ghat_q] = (1 - 1/G) mu_q`: a context-independent rescaling, not a tilt. (`R_g - Rbar = (1-1/G)(R_g - Rbar_{-g})`.)

### 2. Theorem 2 — exact finite-sample variance

Throughout this section `b_g` is trajectory-level and of the predictable class: `b_g = f_g(tau_{-g}, zeta)` with `zeta` (other contexts, auxiliary randomness) independent of `(tau_1..tau_G)`.

**Theorem 2.1 (Pythagoras and floor).** With `Delta = (1/G) sum_g (b_g - b*) S_g`,

    TrCov(ghat_q) = V*/G + E|Delta|^2
                  = (1/G) [ V* + eps * (1/G) sum_g E(b_g - b*)^2 ] + (1/G^2) sum_{g != g'} E[ m_{g<-g'} . m_{g'<-g} ],

where `m_{g<-g'} = E[ b_g S_{g'} | tau_{-{g,g'}}, zeta ]`. In particular `TrCov >= V*/G`, with equality iff `Delta = 0` a.s.; the constant `b*` is optimal in the whole class.

*Proof.* Write `ghat = ghat* - Delta` with `ghat*` the estimator using the constant `b*`. `E Delta = 0` because `b_g` is independent of `tau_g`. `E[ghat* . Delta] = G^{-2} sum_{g,g'} E[(R_g-b*) S_g . S_{g'} (b_{g'}-b*)]`. For `g = g'`: `E[(R-b*)|S|^2] E[b_g - b*] = 0` by definition of `b*`. For `g != g'`: `(R_g-b*) S_g (b_{g'}-b*)` is a function of `(tau_{-g'}, zeta)`, which is independent of `tau_{g'}`, and `E S_{g'} = 0`. Hence the cross term vanishes and `TrCov(ghat) = TrCov(ghat*) + E|Delta|^2`, `TrCov(ghat*) = (E[(R-b*)^2|S|^2] - |mu|^2)/G`. Expanding `E|Delta|^2`: diagonal terms `E(b_g-b*)^2 eps`; for `g != g'`, conditionally on `(tau_{-{g,g'}}, zeta)` the factors `(b_g - b*) S_{g'}` (a function of `tau_{g'}`) and `(b_{g'} - b*) S_g` (a function of `tau_g`) are independent with conditional means `m_{g<-g'}`, `m_{g'<-g}`. QED

**Corollary 2.2 (affine LOO; the lead's formula).** For `b_g = a + gamma sum_{g'!=g} R_g'` with `(a, gamma)` independent of the context's trajectories, `m_{g<-g'} = gamma mu` and

    TrCov(ghat_q) = (1/G) [ E[(R-b*)^2 |S|^2] - |mu|^2 + E[(b_g - b*)^2] eps ] + ((G-1)/G) gamma^2 |mu|^2 .

Matrix form: `Cov(ghat_q) = (1/G)[ E[(R-b_g)^2 S S^T] - mu mu^T ] + ((G-1)/G) gamma^2 mu mu^T`.
For the constant LOO (`a = 0`, `gamma = 1/(G-1)`):

    G * TrCov = V* + (p - b*)^2 eps + (sigma^2 eps + |mu|^2)/(G-1),

the middle term being the **endogeneity penalty**.

**Theorem 2.3 (symmetric LOO baselines and dictionaries).** For symmetric `b_g = f(tau_{-g})`: `G TrCov = V* + eps E(f - b*)^2 + (G-1) E|m|^2`, `m = E[f(tau_{-g}) S_{g'} | tau_{-{g,g'}}]`; the coupling term is always `>= 0`. For a dictionary `f_0 = 1, f_1, .., f_K` and `b_g = sum_k w_k f_k(tau_{-g})`:

    G * TrCov(w) = V* + eps ( w^T Phi w - 2 b* w^T phi + b*^2 ) + (G-1) w^T Psi w,
    Phi = E[f f^T], phi = E[f], Psi_{kl} = E[m_k . m_l]   (Psi_{0.} = 0).

**Proposition 2.4 (equal weights are optimal among linear LOO baselines).** For `b_g = sum_{g'!=g} Gamma_{gg'} R_g'` with unit row sums,
`G^2 TrCov = G V* + G (p-b*)^2 eps + sigma^2 eps |Gamma|_F^2 + |mu|^2 tr(Gamma^2)`, minimised by `Gamma = (11^T - I)/(G-1)`.
*Proof.* The pair coupling is `Gamma_{gg'} Gamma_{g'g} |mu|^2` (Thm 2.1). With `Gamma = Sym + Skew`, the objective is `(A+M)|Sym|^2 + (A-M)|Skew|^2`, `A = sigma^2 eps >= M = |mu|^2`, convex; the stationarity condition `2A Gamma + 2M Gamma^T = lambda_g` (constant along each row off the diagonal) holds at the uniform matrix. QED

**Theorem 2.5 (per-history baselines, tabular softmax).** For a deterministic `c(h)` used as `b_{g,t} = c(h_{g,t})`,
`G TrCov = sum_h P(h) E[(R - c(h))^2 |s_t|^2 | h_t = h] - |mu|^2`, minimised by `c*(h) = E[R |s_t|^2 | h]/E[|s_t|^2 | h]` with value `V** <= V*`. Moreover for every baseline of the predictable class (Cor 1.3), `TrCov = V**/G + E|Delta'|^2 >= V**/G`, `Delta' = (1/G) sum_g sum_t (b_{g,t} - c*(h_{g,t})) s_{g,t}`.
*Proof.* Steps of one trajectory visit histories of different lengths, hence orthogonal blocks: `|sum_t (R - c(h_t)) s_t|^2 = sum_t (R - c(h_t))^2 |s_t|^2`. The cross term `E[ghat** . Delta']` vanishes: same sample, same step by the definition of `c*(h)` after conditioning on `(h_t, tau_{-g}, zeta)`; same sample, different steps by block orthogonality; different samples because `E[s_{g',t'} | z_{g',<t'}, tau_{-g'}, zeta] = 0`. QED

**2.6 Quantifying `b*` versus `p`.** For binary `R` put `e_r = E[|S|^2 | R = r]`, `eta = e_0/e_1` (failure/success score-energy ratio). Then

    b* = p / (p + eta (1-p)),   p - b* = p(1-p)(eta-1)/(p + eta(1-p)),   V* + |mu|^2 = p(1-p) e_0 e_1 / eps .

* *Energy proportional to length* (`E[|S|^2 | R, L] = kappa L`): `eta = E[L|R=0]/E[L|R=1]`, `b* = E[LR]/E[L]` (the target of `b^LW`). With `eta = 3`: `b* = p/(3-2p)`, `p - b* = 2p(1-p)/(3-2p)`, penalty `G^{-1} 4 kappa l_1 p^2(1-p)^2/(3-2p)`, and
  `penalty / [sigma^2 eps/(G-1)] = 4p(1-p)(G-1)/(3-2p)^2 <= (G-1)/3` (max at `p = 3/4`): the endogeneity penalty equals the LOO reward-noise term `sigma^2 eps/(G-1)` at `G = 4, p = 3/4` and at `G = 5, p = 1/2`, and exceeds it beyond (ratio 5 at `G = 16`, `p = 3/4`).
* *Energy not proportional to length*: only `eta` matters, not the length ratio. If `|S|^2` is uncorrelated with `R`, `b* = p` and there is no penalty. In the realisable "root-stop world" (below) `eta = (1+p^2)/(1-p)^2` although the length ratio is exactly 3, and `b* = p(1-p)/(1+p)`.

**2.7 Length-weighted LOO.** `b^LW` is a ratio statistic; Thm 2.3 applies with `f = b^LW`. In a two-point world (`L = l_1` if `R = 1`, `l_0 = r l_1` if `R = 0`) every LOO statistic is `f(K)`, `K ~ Bin(G-1,p)` successes among the others, and

    G * TrCov = V* + eps E_{K~Bin(G-1,p)} (f(K) - b*)^2 + (G-1) |mu|^2 E_{K'~Bin(G-2,p)} (f(K'+1) - f(K'))^2 ,

with `f^LW(K) = K/(K + r(G-1-K))`. If `R` is independent of `L` and `b* = p`, then `E[b^LW | L_{-g}] = p` and `Var(b^LW | L_{-g}) = sigma^2 sum_j w_j^2 >= sigma^2/(G-1)` (`w_j = L_j / sum L`), with equality iff all lengths are equal: the diagonal term of `b^LW` is never smaller than that of the constant LOO (the "variance inflation when `Cov(L,R) = 0`"). The coupling term is not covered by this argument (GAP-3); on an exact instance with `Cov(R,L) = Cov(R,|S|^2) = 0` the total is strictly larger (test).

**Root-stop world (realisable two-point instance).** Tabular softmax with 2 tokens, STOP allowed only at the root with probability `s`, uniform tokens elsewhere, horizon `L_max` (`f := (L_max-1)/2` is the filler score energy). Root step: `|s|^2 = (3/2)(1-s)^2` for STOP, `1/2 + (3/2)s^2` for a token. *Type A*: `R = 1{stop at root}`, `p = s`, success `L = 1`, failure `L = L_max` (ratio exactly 3 for `L_max = 3`):

    e_1 = 1.5(1-p)^2, e_0 = 0.5 + 1.5p^2 + f, eps = (1-p)(0.5 + f + 1.5p), b* = 1.5p(1-p)/(0.5 + f + 1.5p),
    sigma^2 = p(1-p), |mu|^2 = 1.5 p^2 (1-p)^2, V* = p(1-p) e_0 e_1/eps - |mu|^2 .

*Type B* is type A with `R -> 1-R` (success is the long outcome): `p_B = 1-p_A`, `b*_B = 1 - b*_A`, same `eps, sigma^2, |mu|^2, V*`. All formulas are checked against enumeration for `L_max in {2,3,4,5}`.

### 3. Theorem 3 — cross-context (empirical-Bayes) shrinkage

Family: `b_{q,g} = a + c Rbar_{q,-g}` (`a = (1-c) m`). Equivalently `ghat_q(a,c) = A_q - c C_q - a D_q` with `A_q = G^{-1} sum_g R_g S_g`, and the two exactly-zero-mean control variates `C_q = G^{-1} sum_g Rbar_{-g} S_g`, `D_q = G^{-1} sum_g S_g`. Constant LOO is the point `(a,c) = (0,1)`.

**Theorem 3.1 (fixed coefficients).** For `(a,c)` independent of context `q`'s trajectories,

    r_q(a,c) := G TrCov(ghat_q) = V*_q + eps_q [ (a + c p_q - b*_q)^2 + c^2 sigma_q^2/(G-1) ] + c^2 |mu_q|^2/(G-1).

For fixed `m`, `r_q` is quadratic in `c` with minimiser and curvature

    c*_q(m) = (m - p)(m - b*) / [ (m-p)^2 + sigma^2/(G-1) + |mu|^2/((G-1) eps) ],
    r_q = r_q(c*) + K_q (c - c*)^2,   K_q = eps[(m-p)^2 + sigma^2/(G-1)] + |mu|^2/(G-1).

(The lead's formula is correct.) `c*` is in `[0,1)` when `b* = p`, but can be negative or exceed 1 under endogeneity (e.g. `b* < p < m` with `(m-p)(p-b*) > sigma^2/(G-1) + |mu|^2/((G-1)eps)` gives `c* > 1`). Jointly over `(m,c)` the optimum is `m = b*`, `c = 0`, risk `V*`.
*Proof.* Cor 2.2 with `gamma = c/(G-1)`: `E b_g = a + cp`, `Var b_g = c^2 sigma^2/(G-1)`; differentiate in `c`. QED

**Theorem 3.2 (cross-fitting keeps exact unbiasedness; conditional risk identity).** If `(ahat_q, chat_q)` are functions of the other contexts' data and `zeta` only, then `E[ghat_q | ahat_q, chat_q] = mu_q` and

    E[ |ghat_q - mu_q|^2 | ahat_q, chat_q ] = r_q(ahat_q, chat_q)/G = [ r_q(c*_q(mhat)) + K_q(mhat) (chat - c*_q(mhat))^2 ]/G .

*Proof.* Cor 1.3 and Thm 3.1 conditionally on the other contexts. QED

**Theorem 3.3 (cross-context covariance is not automatically zero).** Let `ghat_q(w) = A_q - sum_k w_k C_q^(k)` be any linear control-variate family (here `k in {C, D}`) with cross-fitted `what_q = what_q(X_{-q})`. For `q != q'`

    Cov(ghat_q, ghat_q') = E[ sum_{k,l} U^{q->q'}_{kl} . U^{q'->q}_{lk} ],   U^{q->q'}_{kl} := E[ C_q^(k) what_{q',l} | X_{-q} ]  (a vector in R^d).

(a) If for a pair at least one direction of influence is absent (`what_{q'}` does not depend on `X_q`), the covariance is exactly 0. Hence any *one-directional* scheme — sequential/prequential fitting, or the **half-ring** scheme "context `q` uses contexts `q+1..q+n (mod B)`" with `B >= 2n+1` — gives exactly uncorrelated per-context estimators; standard leave-one-context-out or 2-fold swap cross-fitting does not.
(b) For fixed `c` and the cross-fitted grand mean `mhat_{-q} = ((B-1)G)^{-1} sum_{q'!=q} sum_g R_{q',g}`:
`Cov(ghat_q, ghat_q') = (1-c)^2 mu_q . mu_q' / ((B-1)^2 G^2)`; summed, the contribution to `E|ghat - mubar|^2` is `(1-c)^2 (|sum_q mu_q|^2 - sum_q |mu_q|^2)/(B^2 (B-1)^2 G^2)`, of relative size `O(1/(BG))`, of either sign.
*Proof.* Expand `(ghat_q - mu_q).(ghat_q' - mu_q')` and condition on the remaining contexts: `X_q` and `X_q'` are independent; every term containing `A_q - mu_q` or an isolated `C^(k)` factor has zero conditional mean because `what_{q'}` is not a function of `X_{q'}`; the remaining terms factorise into the `U` products. (a): if `what_{q'}` does not depend on `X_q` then `U^{q->q'}_{kl} = what_{q',l} E[C_q^(k)] = 0`. (b): only `l = D` contributes, `E[D_q mhat_{-q'}] = mu_q/((B-1)G)`. QED

**Theorem 3.4 (exact aggregate risk for fixed `c`; the dominance criterion).** Fixed contexts, `b_{q,g} = (1-c) mhat_{-q} + c Rbar_{q,-g}`. Let `m_{-q}` be the mean of `p_q'` over `q' != q`, `v_{-q} = sum_{q'!=q} sigma_q'^2 / ((B-1)^2 G)`, and

    N1 = sum_q { eps_q [ sigma_q^2/(G-1) - (p_q - b*_q)(m_{-q} - p_q) ] + |mu_q|^2/(G-1) },
    Q  = sum_q { eps_q [ (m_{-q} - p_q)^2 + v_{-q} + sigma_q^2/(G-1) ] + |mu_q|^2/(G-1) } + (|sum_q mu_q|^2 - sum_q |mu_q|^2)/((B-1)^2 G).

Then `B^2 G E|ghat - mubar|^2 =: Risk(c) = Risk(1) + (1-c)[ (1-c) Q - 2 N1 ]`, exactly, for all `B >= 2`, `G >= 2` (the last term of `Q` is absent when contexts have disjoint parameter blocks). Consequently, with `cbar = 1 - N1/Q`:

* shrinkage with a fixed `c < 1` strictly beats constant LOO **iff** `1 - c < 2 N1/Q`;
* some `c in [0,1)` beats LOO iff `N1 > 0`, i.e. iff the aggregate noise gain exceeds the *endogeneity–heterogeneity interaction* `sum_q eps_q (p_q - b*_q)(m_{-q} - p_q)`;
* homogeneous contexts with `b* = p` and disjoint parameter blocks: `cbar = (G-1)/((G-1) + (B-1)G(1+rho))`, `rho = |mu|^2/(sigma^2 eps)` — for `rho = 0` the optimum pools all `BG-1` other samples with equal weight — and every `c in [0,1)` wins (`2N1/Q > 1`);
* for **every** fixed `c != 1` there is a configuration where it is strictly worse than LOO: for `c < 1` take two type-A contexts `p = (e, 1-e)`, `e -> 0` (`N1 = O(e)`, `Q -> 1.5`); for `c > 1` take homogeneous contexts (`N1 > 0`).

*Proof.* Thm 3.1 with `a = (1-c) mhat_{-q}` averaged over `mhat` (mean `m_{-q}`, variance `v_{-q}`), plus Thm 3.3(b); write `(1-c)m + cp - b* = (p-b*) + (1-c)(m-p)` and collect powers of `1-c`. QED

**Theorem 3.5 (oracle coefficients, exceptional set, impossibility).** Let contexts be i.i.d. `x ~ D` and put `rho(a,c) = E_x r_x(a,c)`. Then `rho(w) = rho(w*) + (w-w*)^T H (w-w*)`, `w* = H^{-1} h`,

    H = E_x{ eps [[1, p],[p, p^2 + sigma^2/(G-1)]] } + diag(0, E_x|mu|^2/(G-1)),   h = E_x{ eps b* (1, p)^T }.

(a) `rho(w*) <= rho(LOO)`, with equality iff
 (I) `E_x[eps (p - b*)] = 0` and (II) `E_x[eps (p (p - b*) + sigma^2/(G-1)) + |mu|^2/(G-1)] = 0`.
(b) *Sign-consistent endogeneity.* If `p_x >= b*_x` a.s. (or `<=` a.s.) and `P(sigma_x^2 > 0) > 0`, then (I) and (II) cannot both hold: the oracle shrinkage strictly dominates constant LOO. This covers the PROBLEMS.md regime "failures are 3x longer in every context" and all homogeneous non-degenerate priors.
(c) *The exceptional set is non-empty for every `G in {4, 8, 16}`.* Take an equal mixture of type-A root-stop contexts with `p = x` and type-B contexts with `p = 1-x`, filler energy `f`. (I) holds by symmetry and (II) is `6(G-2)x^2 - (G-2)(5-2f)x - [(G-1)(f-1) - 1 - 2f] = 0`:
 `G = 16, L_max = 3 (f=1)`: `x = (7 -+ sqrt 21)/28`;  `G = 8, L_max = 5 (f=2)`: `x = 1/3` (rational: `eps = 2`, `b*_A = 1/9`, `b*_B = 8/9`, `sigma^2 = 2/9`, `|mu|^2 = 2/27`);  `G = 4, f = 5`: `x = (sqrt 37 - 5)/12`. (With `f = 1` the symmetric family has solutions iff `G >= 10`.)
(d) *Impossibility.* At such a `D_0`, `H` is positive definite and `w* = (0,1)`: constant LOO is the unique minimiser of the whole `(a,c)` family. Every cross-fitted rule in the family with `P(what != (0,1)) > 0` then has strictly larger risk than LOO, `rho(what) - rho(LOO) = E (what - e)^T H (what - e) > 0`, whenever cross-context covariances vanish (disjoint parameter blocks per context, or any one-directional scheme, Thm 3.3(a)); by continuity of the (polynomial) risk in the context parameters the same holds on an open neighbourhood of `D_0`. Exact fixed-context instance: `G = 8`, two type-A (`p = 1/3`) and two type-B (`p = 2/3`) contexts with disjoint parameter blocks, `L_max = 5`: LOO `sum_q r_q = 32/27 = 1.185185`, leave-one-context-out James–Stein rule `1.657420`.

*Proof.* `rho` is a convex quadratic; `grad rho(0,1) = 2(H e_2 - h)` has the two coordinates (I), (II). (b): if `p >= b*` a.s., either `E[eps(p-b*)] > 0`, or `p = b*` a.s. and then (II) equals `E[eps sigma^2 + |mu|^2]/(G-1) > 0`. (c): for type A, `eps(p-b*) = p(1-p)(e_0-e_1) = p(1-p)(f-1+3p)` and `eps sigma^2 + |mu|^2 = p(1-p)^2(0.5+f+3p)`; type B is the mirror image; (II) becomes `(f-1+3x)(1-2x)(G-1) = (1-x)(1+2f+6x)`. (d): `E[r_{x_q}(what_q)] = E[rho(what_q)]` since `what_q` is independent of `x_q`. QED

**Theorem 3.6 (finite-sample oracle inequality).** Contexts i.i.d.; `W` a finite set of `M` coefficient vectors for a linear control-variate dictionary (it may contain LOO, `b^LW`, `b^EW`, constants...). For context `q` let `what_q = argmin_{w in W} sum_{q' in N_q} |ghat_{q'}(w)|^2` over a held-out set `N_q` of `n` contexts, with a one-directional assignment (e.g. half-ring, `B >= 2n+1`). Let `rho(w) = E|ghat_x(w)|^2` and `M_rho >= sup |ghat_x(w)|^2` (tabular softmax, baselines with `|R - b| <= beta_W`: `M_rho <= 2 L_max beta_W^2`). Then `ghat` is exactly unbiased and

    E|ghat - grad J|^2 = (1/B^2) sum_q ( E rho(what_q) - |grad J|^2 )                               (exact)
                       <= (1/B) [ min_{w in W} rho(w) - |grad J|^2 + M_rho sqrt( log M / (2n) ) ] .

In particular the selected estimator is strictly better than constant LOO as soon as `n > M_rho^2 log M / (2 gap^2)`, `gap = rho(LOO) - min_W rho`; and never worse than LOO by more than `M_rho sqrt(log M/(2n))/B` if LOO is in `W`.
*Proof.* Unbiasedness: Cor 1.3. Exactness: cross terms vanish by Thm 3.3(a) (also over the random context draw: condition on everything except `X_q`), and `E|ghat_q(w) - grad J|^2 = rho(w) - |grad J|^2` for fixed `w`. `|ghat_{q'}(w)|^2` is an unbiased estimate of `rho(w)` in `[0, M_rho]`; `rho(what) - rho(w0) <= max_w [rho(w) - rhohat(w)] + [rhohat(w0) - rho(w0)]`; Hoeffding's lemma makes each `rho(w) - rhohat(w)` sub-Gaussian with proxy `M_rho^2/(4n)` and the maximal inequality gives `E max <= M_rho sqrt(log M/(2n))`. QED
Remark: the rate `n^{-1/2}` is not sharp; a fast-rate bound for continuous least-squares coefficients is GAP-1.

**Theorem 3.7 (length-regression LOO is not dominated).** For homogeneous contexts, `MSE_LR(B) = TrCov_LR/B + |betabar grad E L|^2` (Cor 1.4) and `MSE_unb(B) = TrCov_unb/B`. Hence an unbiased estimator beats LR-LOO **iff** `B > B_crit := (TrCov_unb - TrCov_LR)/|bias_LR|^2` (always if `TrCov_unb <= TrCov_LR`; for all large `B` when the bias is non-zero). `B_crit` can be large or infinite even against the *floor* of the whole predictable class:

* Tab(2,3) (seed 1, scale 0.8, STOP logits shifted by -3), `R = (3-L)/2` (`Corr(L,R) = -1`, `p = 0.0337`, `|mu|^2 = 7.02e-4`):
  `G = 4`: `TrCov_LR = 0.008752 < V**/G = 0.009596 < V*/G = 0.009957`, `|bias|^2 = 1.309e-5`, so LR-LOO has smaller MSE than **every** unbiased predictable-baseline estimator for all `B <= 64`, and than every trajectory-level one for all `B <= 92` (than constant LOO for `B <= 318`). `G = 3`: `0.012654 < 0.012795 < 0.013276`, thresholds 23 / 104 / 1098.
* At a stationary point of a non-tabular parametrisation (4 directions orthogonal to `mu`, same model, unshifted logits), `R` affine in `L`: LR-LOO is exactly unbiased (`grad_theta E L = 0`) and for `G = 4` `TrCov_LR = 0.019019 < 0.046056` = floor: it wins for **all** `B`.
* The opposite regime also exists (generic binary reward, `G = 3`: `MSE_LR(1) = 0.1664 > V*/G = 0.1019`).

**3.8 The right shrinkage target under endogeneity.** Thm 3.5 shows the oracle target is `b*` (energy-weighted), not `p`: in the type-A world the oracle `(a,c)` is `a ~ 0.16`, `c ~ 0` (Table B). A fully data-driven, exactly unbiased realisation is the **cross-fitted pooled energy-weighted mean** `ahat_q = sum_{q'!=q,g} |S|^2 R / sum_{q'!=q,g} |S|^2` (for tabular softmax the logit-space energy `sum_t (1 - 2p(z_t) + |p_t|^2)` needs no backward pass), optionally mixed with the within-context `b^EW`. Its conditional risk is `r_q(ahat, 0) = V*_q + eps_q (ahat - b*_q)^2` (Thm 3.1). It beats constant LOO by factors 2.0 to 6.1 on every sign-consistent prior of Table B, including those where the James–Stein-to-grand-mean rule fails, and loses when contexts have opposite endogeneity (types A and B mixed: `1.647 > 1.050`).

**3.9 Honest verdict on "strict dominance over constant LOO and length-regression LOO in all regimes".** False as stated.
1. *Versus length-regression LOO*: false for `B <= B_crit` (Thm 3.7), with `B_crit` up to infinity; true for `B > B_crit`, in particular asymptotically whenever `E[betahat] grad E[L] != 0`.
2. *Versus constant LOO, oracle coefficients*: weak dominance always (LOO is in the family); strict iff not both (I) and (II); strict under sign-consistent endogeneity (Thm 3.5(b)).
3. *Versus constant LOO, data-driven coefficients*: no rule in the `(a,c)` family dominates on all regimes (Thm 3.5(d)); every fixed `c != 1` fails somewhere (Thm 3.4); the textbook James–Stein rule (shrink to the cross-fitted grand mean, `chat in [0,1]`) fails on open sets of heterogeneous-endogenous priors, e.g. `G = 4`, `p = (0.05, 0.5, 0.95)`: risk ratio 1.445; `G = 8`, `p = (0.5, 0.7, 0.9)`: 1.103.
4. *True theorem*: Thm 3.4 (exact criterion `1 - c < 2N1/Q`), Thm 3.5 (oracle), Thm 3.6 (data-driven: dominance once the held-out sample size exceeds `M_rho^2 log M/(2 gap^2)`), Thm 3.7 (`B > B_crit`).

### 4. Theorem 4 — normalisation tilt

**Theorem 4.** (a) *Per-sample length normalisation.* For constant `b`: `E[(R_g - b) S_g / L_g] = grad E[R/L] - b grad E[1/L]`, the gradient of a different objective (direction changes: cosine 0.914 with `mu` in the test instance).
(b) *Leave-one-out normaliser.* For any `D_{-g} > 0` and `b_{-g}` jointly independent of `tau_g`: `E[(R_g - b_{-g}) S_g / D_{-g}] = E[1/D_{-g}] mu_q`. The context is reweighted by `w_q = E[1/D_{-g}]`; for `D_{-g} = Lbar_{-g}`, `w_q >= 1/E[L]` and `w_q` is non-increasing in `G` (Jensen on leave-one-out means).
(c) *Two-point closed form* (`L = l_1` if `R = 1`, `l_0` if `R = 0`):

    w_G(p) = sum_{k=0}^{G-1} C(G-1,k) p^k (1-p)^{G-1-k} (G-1)/(k l_1 + (G-1-k) l_0)  ->  1/(p l_1 + (1-p) l_0)   (G -> infinity).

With `l_0 = 3 l_1`: limit `1/(l_1(3-2p))`; endpoints `w_G(0) = 1/(3 l_1)`, `w_G(1) = 1/l_1` for every `G`: easy prompts receive exactly 3x the weight of hard ones. `w_4(1/2) = 58/105`.
(d) *Inclusive group-mean normaliser* `Lbar = (L_g + Lambda)/G`, `Lambda = sum_{g'!=g} L_g'`:

    E[(R_g - b_{-g}) S_g / Lbar] = (G/(G-1)) E[1/Lbar_{-g}] mu_q - delta_G,   delta_G = E[(R_g - b_{-g}) S_g G L_g/(Lambda (Lambda + L_g))],

`|delta_G| <= beta L_max E|S|/(G-1)`; `delta_G` is not parallel to `mu` in general (direction bias `O(1/G)`). In the two-point world everything is parallel to `mu` with tilt

    w^incl_G(p) = sum_k C(G-1,k) p^k (1-p)^{G-1-k} G [ (1 - k/(G-1))/(l_1 + Lambda_k) + (k/(G-1))/(l_0 + Lambda_k) ],  Lambda_k = k l_1 + (G-1-k) l_0,

endpoints `G/((3G-2) l_1)` and `G/((G+2) l_1)` for `l_0 = 3 l_1`: tilt ratio `(3G-2)/(G+2)` (1.667, 2.2, 2.556 for `G = 4, 8, 16`) instead of 3.
*Proof.* (a) `R/L` and `1/L` are functions of `tau`; score identity. (b) independence and `E S_g = 0`; monotonicity: `Lbar_{n+1}` is the average of its `n+1` leave-one-out means, apply Jensen to `1/x`. (c) `K ~ Bin(G-1,p)`; law of large numbers and `1/Lbar <= 1/l_1`. (d) `G/(Lambda+L) = G/Lambda - G L/(Lambda(Lambda+L))` and (b); two-point: `E[f(R_g,K) S_g | K] = (f(1,K) - f(0,K)) mu` since `E[(1-R)S] = -mu`. QED
Consequence: per-group mean-length normalisation makes `E[ghat] = B^{-1} sum_q w(p_q) mu_q` with `w` increasing in `p_q` when failures are long (prompt-difficulty tilt); a normaliser common to all contexts (a constant, or a total over other contexts) has tilt `1 + O(1/(BG))`.

### 5. Exact numerical instances (all reproduced by the test file or the exploration scripts)

Generic model Tab(2,3) (15 trajectories, 21 logits, seed 1, scale 0.8), binary reward (`R = 1` iff `L <= 2`, one flip): `p = 0.617565`, `b* = 0.481895`, `eps = 1.375292`, `sigma^2 = 0.236178`, `|mu|^2 = 0.037782`, `V* = 0.305590`, `V** = 0.249164`, `E[L|R=1] = 1.642`, `E[L|R=0] = 3`, `Corr(L,R) = -0.7845`.

| G | LOO | LW-LOO | EW-LOO | at-risk | oracle `b*` (`V*/G`) | `V**/G` | LR-LOO: `E betahat` | `|bias|` | TrCov | MSE (B=1) |
|---|---|---|---|---|---|---|---|---|---|---|
| 2 | 0.346750 | 0.346750 | 0.346750 | 0.346750 | 0.152795 | 0.124582 | 0 | 0 | 0.346750 | 0.346750 |
| 3 | 0.170734 | 0.178205 | 0.176090 | 0.176788 | 0.101863 | 0.083055 | -0.313069 | 0.136939 | 0.147693 | 0.166446 |
| 4 | 0.112942 | 0.114661 | 0.113835 | 0.111763 | 0.076398 | 0.062291 | -0.425894 | 0.186290 | 0.082539 | 0.117243 |

All unbiased columns have enumerated bias below 1e-14; the affine-LOO identity (Cor 2.2) holds to 1e-16.

Table A — per-context `G * TrCov`, type-A root-stop world (`L_max = 3`, failures exactly 3x longer):

| G | p | b* | V* | LOO | LW-LOO | EW-LOO |
|---|---|---|---|---|---|---|
| 4 | 0.3 | 0.1615 | 0.11873 | 0.26250 | 0.18566 | 0.19748 |
| 4 | 0.5 | 0.1667 | 0.06250 | 0.31250 | 0.22332 | 0.21425 |
| 4 | 0.7 | 0.1235 | 0.01668 | 0.34650 | 0.28529 | 0.29787 |
| 8 | 0.3 | 0.1615 | 0.11873 | 0.19530 | 0.13778 | 0.14439 |
| 8 | 0.5 | 0.1667 | 0.06250 | 0.24107 | 0.11816 | 0.09562 |
| 8 | 0.7 | 0.1235 | 0.01668 | 0.30330 | 0.17059 | 0.10252 |
| 16 | 0.3 | 0.1615 | 0.11873 | 0.16842 | 0.12725 | 0.12947 |
| 16 | 0.5 | 0.1667 | 0.06250 | 0.21250 | 0.08924 | 0.07291 |
| 16 | 0.7 | 0.1235 | 0.01668 | 0.28602 | 0.12581 | 0.03029 |

Table B — aggregate `sum_q G * TrCov(ghat_q)`, type-A contexts with disjoint parameter blocks (exact binomial enumeration):

| G | prior `p_q` | LOO | James–Stein (data-driven) | pooled LW mean | pooled EW mean | oracle `(a,c)` | `sum V*` |
|---|---|---|---|---|---|---|---|
| 4 | (.5,.5,.5) | 0.93750 | 0.68588 | 0.30442 | 0.24514 | 0.18750 | 0.18750 |
| 4 | (.3,.5,.7) | 0.92150 | 0.74928 | 0.34510 | 0.26251 | 0.19876 | 0.19791 |
| 4 | (.05,.5,.95) | 0.52744 | **0.76208** | 0.49973 | 0.26639 | 0.13182 | 0.12383 |
| 4 | (.6,.8,.95,.95) | 0.91369 | **0.97033** | 0.72262 | 0.29865 | 0.04476 | 0.04152 |
| 8 | (.5,.5,.5) | 0.72321 | 0.61933 | 0.25206 | 0.20878 | 0.18750 | 0.18750 |
| 8 | (.2,.5,.8) | 0.71010 | **0.71629** | 0.34056 | 0.22406 | 0.19795 | 0.19583 |
| 8 | (.5,.7,.9) | 0.75767 | **0.83602** | 0.43484 | 0.12416 | 0.08224 | 0.07989 |

(bold: worse than constant LOO). Fixed-`c` criterion (Thm 3.4), two type-A contexts: `G = 4, p = (.5,.5)`: `N1 = 0.25`, `Q = 0.390625`, `cbar = 0.36`, LOO 0.625, `c = 0`: 0.515625; `G = 4, p = (.5,.99)`: `N1 = -0.0442 < 0`, every `c in [0,1)` is worse than LOO; `G = 8, p = (.6,.95)`: `N1 = -0.0571`; `G = 16, p = (.5,.9)`: `N1 = -0.0253`.

Tilt (two-point, `l_1 = 1`, `l_0 = 3`):

| G | `w_G(.1)` | `w_G(.5)` | `w_G(.9)` | `w^incl_G(.1)` | `w^incl_G(.5)` | `w^incl_G(.9)` |
|---|---|---|---|---|---|---|
| 4 | 0.36434 | 0.55238 | 0.88670 | 0.42067 | 0.51667 | 0.63400 |
| 8 | 0.35975 | 0.51990 | 0.86018 | 0.38673 | 0.51253 | 0.72544 |
| 16 | 0.35829 | 0.50877 | 0.84662 | 0.37142 | 0.50712 | 0.77780 |
| limit | 0.35714 | 0.50000 | 0.83333 | 0.35714 | 0.50000 | 0.83333 |

### 6. Complexity model

Baselines computed for all `N = B G` trajectories: `b_{q,g} = a_q + c_1 Rbar_{q,-g} + c_2 b^LW_{q,-g}` with `a_q = c_0 mhat_{-q}` (cross-fitted grand mean); `b^EW` costs the same as `b^LW` with `L` replaced by the energy.

* **Per-context sufficient-statistic monoid**: `(n, sum R, sum L, sum LR) in N x R^3` with componentwise addition and identity 0 — scalar dimension 4 (`n = G` is a constant, so 3 running sums). It is commutative and cancellative, so every leave-one-out statistic is "total minus self" in `O(1)`. The regression comparator needs `(sum L^2)` in addition (dimension 5); the at-risk-set baseline needs the length histogram of `(count, sum R)` (dimension `2 L_max`, suffix sums).
* **Cross-context monoid**: `(n, sum R)` (dimension 2; 3 with `sum phat^2` for the James–Stein rule; 2 more for pooled LW/EW means).
* **Exact operation counts per context** (`1/(G-1)` is a compile-time constant): sum-minus-self: `G` mults (`L R`), `3(G-1)` adds, then per sample `5` add/sub, `3` mult, `1` div: **`13G - 3` flops**. Naive loop: `G` mults, per sample `3(G-2)` adds, `2` adds, `3` mults, `1` div: **`3G^2 + G` flops**. Cross-context stage: `4B - 1` flops with total-minus-self (versus `B^2` naive).
* **Crossover**: `13G - 3 <= 3G^2 + G` iff `G >= 4`. Guard: use the direct loop for `G <= 3` (14 vs 23 flops at `G = 2`, 30 vs 36 at `G = 3`). The crossover depends on `G` only, so with `G in {4, 8, 16}` there is **zero regression at `N = 1024`** (and at every `N`).
* **Totals**: `F_sms(N,G) = B(13G+1) - 1`, `F_naive(N,G) = B(3G^2+G+4) - 1`.
* **Workspace** (binary64, beyond the `2N` inputs and `N` outputs): `8 (G + 3 + B + 1)` bytes (the `G` products `L R`, 3 sums, one retained `sum R` per context, one total).
* **Coefficient fitting (Thm 3.6)**: `sum_{q'} |A_{q'} - sum_k w_k C^(k)_{q'}|^2` is a quadratic form in `(1, -w)` of the summed `(K+1) x (K+1)` Gram matrix of `(A, C^(1..K))`, so the cross-context statistic for empirical-risk or least-squares coefficients is again an additive monoid, of dimension `(K+1)(K+2)/2` (6 for `K = 2`); half-ring windows are maintained by add/subtract in `O(K^2)` per context.
* **Wire scalars** (contexts sharded whole over `P` shards): one up-sweep and one down-sweep of the cross-context monoid: `2 P d_2` scalars, independent of `N` (`32` for `P = 8`, `d_2 = 2`), versus `2B` when every context summary is shipped.

| N | G | B | `F_sms` | `F_naive` | speed-up | workspace bytes | wire scalars (P=8) | ship-all scalars |
|---|---|---|---|---|---|---|---|---|
| 1024 | 4 | 256 | 13567 | 14335 | 1.057 | 2112 | 32 | 512 |
| 1024 | 8 | 128 | 13439 | 26111 | 1.943 | 1120 | 32 | 256 |
| 1024 | 16 | 64 | 13375 | 50431 | 3.771 | 672 | 32 | 128 |
| 2048 | 4 | 512 | 27135 | 28671 | 1.057 | 4160 | 32 | 1024 |
| 2048 | 8 | 256 | 26879 | 52223 | 1.943 | 2144 | 32 | 512 |
| 2048 | 16 | 128 | 26751 | 100863 | 3.770 | 1184 | 32 | 256 |
| 4096 | 4 | 1024 | 54271 | 57343 | 1.057 | 8256 | 32 | 2048 |
| 4096 | 8 | 512 | 53759 | 104447 | 1.943 | 4192 | 32 | 1024 |
| 4096 | 16 | 256 | 53503 | 201727 | 3.770 | 2208 | 32 | 512 |
| 8192 | 4 | 2048 | 108543 | 114687 | 1.057 | 16448 | 32 | 4096 |
| 8192 | 8 | 1024 | 107519 | 208895 | 1.943 | 8288 | 32 | 2048 |
| 8192 | 16 | 512 | 107007 | 403455 | 3.770 | 4256 | 32 | 1024 |
| 16384 | 4 | 4096 | 217087 | 229375 | 1.057 | 32832 | 32 | 8192 |
| 16384 | 8 | 2048 | 215039 | 417791 | 1.943 | 16480 | 32 | 4096 |
| 16384 | 16 | 1024 | 214015 | 806911 | 3.770 | 8352 | 32 | 2048 |
| 32768 | 4 | 8192 | 434175 | 458751 | 1.057 | 65600 | 32 | 16384 |
| 32768 | 8 | 4096 | 430079 | 835583 | 1.943 | 32864 | 32 | 8192 |
| 32768 | 16 | 2048 | 428031 | 1613823 | 3.770 | 16544 | 32 | 4096 |

`_e1_complexity_table()` in the test file returns this table as a dict; the counts are checked against instrumented reference implementations whose outputs agree to 1e-13.

### 7. Floating-point bounds

(placeholder — supplied by the precision analyst: rounding of the sum-minus-self subtraction `sum - self`, cancellation in `sum L - L_g`, `(1,8,7)` behaviour.)

### 8. Gaps and limits of what is proven

* **GAP-1.** Thm 3.6 is a slow-rate bound for a finite candidate set. A fast-rate (`O(K/n)`) non-asymptotic inequality for continuous cross-fitted least-squares coefficients is not proven. The enumerated check of Thm 3.6 (`B = 3`, `G = 2`, `n = 1`) confirms the exact identities and that the inequality is not violated; it does not show tightness.
* **GAP-2.** The impossibility statement Thm 3.5(d) is proven when cross-context covariances vanish (disjoint parameter blocks, or one-directional cross-fitting) and for i.i.d. contexts. With shared parameters and leave-one-context-out cross-fitting the covariance terms of Thm 3.3 have indefinite sign and are not controlled here; with fixed heterogeneous contexts a rule can in principle exploit which context was left out.
* **GAP-3.** "LW-LOO is never better than constant LOO when `R` is independent of `L`": only the diagonal term is proven (Section 2.7).
* **GAP-4.** Thm 2.5 (per-history floor) uses block orthogonality and is specific to tabular softmax.
* Thm 3.5(c): the `G = 4` instance needs filler energy `f = 5` (e.g. `L_max = 11` with two uniform tokens); its moments come from the closed form verified by enumeration only for `L_max <= 5`.

### 9. Verification map

| Statement | Test (`test_e1_core.py`) |
|---|---|
| score identities of the harness | `test_e1_harness_score_identity` |
| Thm 1(ii) coordinate bias law | `test_e1_T1_componentwise_bias_formula` |
| Cor 1.2, 1.3, 1.4, 1.5, Thm 1(iii) | `test_e1_T1_cancellation_across_g`, `..._valid_baselines_unbiased`, `..._length_regression_loo_bias`, `..._inclusive_mean_is_pure_scaling`, `..._general_parametrisation_not_necessary` |
| Cor 2.2 (scalar and matrix), penalty | `test_e1_T2_variance_identity_affine_loo` |
| Thm 2.1/2.3, Prop 2.4, Thm 2.5 | `test_e1_T2_general_symmetric_loo_and_dictionary`, `..._uniform_weights_optimal_among_linear_loo`, `..._per_history_pythagoras_and_floor` |
| Sections 2.6, 2.7, root-stop world | `test_e1_T2_two_point_closed_forms`, `..._lw_loo_inflates_when_reward_uncorrelated_with_length` |
| Thm 3.1 | `test_e1_T3_cstar_and_exact_quadratic_risk` |
| Thm 3.2, 3.3 | `test_e1_T3_crossfit_unbiased_risk_and_cross_covariance` |
| Thm 3.4 | `test_e1_T3_fixed_c_dominance_criterion` |
| Thm 3.5 | `test_e1_T3_exceptional_configuration_loo_is_oracle`, `..._eb_mom_exact_success_and_failure_instances` |
| Thm 3.6 | `test_e1_T3_erm_selection_identity_and_oracle_inequality` |
| Thm 3.7 | `test_e1_T3_length_regression_loo_is_not_dominated` |
| Section 3.8 | `test_e1_T3_pooled_energy_weighted_baseline` |
| Thm 4 | `test_e1_T4_normalisation_tilt` |
| Section 6 | `test_e1_complexity_model_counts_and_crossover` |

Exploration scripts (same directory): `e1_lib.py`, `explore_t1_t2.py`, `explore_t1b_t4.py`, `explore_t3_multi.py`, `explore_t3_dom.py`, `explore_lr.py`, `explore_perstep.py`, `explore_tables.py`, `explore_docnums.py`, `explore_adversarial.py` (217 random model/reward/G cases incl. near-deterministic policies; worst identity error 3e-15).

### 10. Follow-up conjectures

1. **Fast-rate cross-fitted control-variate coefficients.** For `K` exactly-zero-mean control variates and least-squares coefficients fitted on `n` held-out contexts, `E rho(what) - rho(w*) <= C K (rho(w*) - |grad J|^2)/(n - K - 1)` with an explicit universal `C` under boundedness (Gaussian case: Lavenberg–Welch factor `(n-2)/(n-K-2)`).
2. **Exceptional variety with energy-weighted targets.** For the dictionary `{1, LOO, EW-LOO, pooled EW mean}` the set of priors on which constant LOO is oracle-optimal has codimension >= 3 and is empty under sign-consistent endogeneity; quantify the oracle gap from below by `c * E[eps (p - b*)^2]`.
3. **Is the bias of own-length regression inseparable from its gain?** Conjecture: no unbiased estimator built from the predictable class plus within-group sample splitting attains `TrCov < V**/G`; the only route below `V**` is the `nu`-part of Cor 1.1 (action-value / prefix-tree Rao–Blackwellisation, problem E2), for which the analogue of Thm 2.1 should read `TrCov = V_RB/G + E|Delta|^2`.


# Part B — Floating-point analysis

*Merged from `scratch/coord-3/fp/FP_E1.md`.*

## FP-E1 — Floating-point bounds for score-function baselines (claims P0–P3)

Machine checks: `test_fp_e1.py` (11 tests, 1.7 s). Exploration: `explore_p0_formats.py`, `explore_e1.py`,
`explore_e1_tree_loo.py` (JSON outputs alongside). Every number quoted below is reproduced by those scripts.

### 0. Model of arithmetic (shared by FP_E1 / FP_E2 / FP_F1)

| tag | format | precision p | unit roundoff u | elementary ops | library functions (exp, log, log1p) |
|---|---|---|---|---|---|
| `b64` | IEEE binary64 | 53 | 2^-53 | correctly rounded | rel. error ≤ c_f u, c_f = 2 (measured ≤ 1.06 u) |
| `b32` | IEEE binary32 | 24 | 2^-24 | correctly rounded | c_f = 4 (measured ≤ 3.3 u on 10^6 points: NumPy SIMD) |
| `f7` | "pure (1,8,7)": operands in F_7, every op is `rn_1_8_7(binary32 op)` | 8 | **2^-8** | correctly rounded (Lemma 0.2) | c_f = 1 (exhaustive over all F_7 arguments: ≤ 0.9952 u) |
| `e7` | engine model of `matmul_1_8_7_acc32`: F_7 operands, binary32 accumulation, result stored in F_7 | 8 / 24 | 2^-8 store, 2^-24 inside | — | — |

Standard model: fl(a∘b) = (a∘b)(1+δ), |δ| ≤ u, barring over/underflow. γ_n := nu/(1−nu) for real n ≥ 1 with nu < 1
(γ_n := ∞, "vacuous", otherwise); θ_n denotes any quantity with 1+θ_n = Π_{i≤n}(1+δ_i)^{±1}, so −nu ≤ θ_n ≤ γ_n
(Higham, Lemma 3.1), and γ_j+γ_k+γ_jγ_k ≤ γ_{j+k}. A library call counts as c_f roundings.

**Lemma 0.1 (what `rn_1_8_7` realises).** For binary32 input x with |x| < (2−2^-8)·2^127, `rn_1_8_7(x)` is the
round-to-nearest-even element of F_7 = {±m·2^(e−7): 0 ≤ m < 2^8, −126 ≤ e ≤ 127} (8 significant bits, binary32 exponent
range, gradual underflow with spacing 2^-133). Hence |rn(x) − x| ≤ u/(1+u)·|x| with **u = 2^-8**, with equality at
x = 1+2^-8 (tie → even → 1), and |rn(x) − x| ≤ 2^-134 for |x| < 2^-126. Overflow to ±inf iff |x| ≥ (2−2^-8)·2^127 ≈ 3.396e38;
largest finite (2−2^-7)·2^127; signed zeros and NaN preserved.
*Proof.* The routine adds 0x7FFF + (bit 16) to the IEEE bit pattern and clears the low 16 bits. The pattern is
sign-magnitude and monotone in |x|, the low 16 bits are the discarded fraction in units of 2^-16 ulp_7, so the carry
occurs iff fraction > 1/2, or = 1/2 with kept LSB odd: RN-even; a carry out of the mantissa increments the exponent field,
which is the correct next binade (or inf). ∎ *Check:* 6.3·10^6 structured bit patterns (all 2^16 high words × 32 low words,
64 high words × all low words) agree with an independent float64 implementation; max relative error = u/(1+u) exactly.

**The charter's "u = 2^-7" is the machine epsilon (ulp of 1), not the unit roundoff.** All bounds below are stated with
u = 2^-8 and therefore remain true (with slack 2) under the 2^-7 convention; the constant 2^-7 is the sharp *worst-case*
relative error of **stochastic** rounding (Lemma 0.3).

*Double rounding.* A binary64 argument is first rounded to binary32, so `rn_1_8_7` is **not** correctly rounded on
binary64 inputs: x = 1+2^-8+2^-30 ↦ 1.0 (true RN: 1+2^-7); random binary64 inputs mismatch with frequency 1.15e-5.
The relative error can exceed u/(1+u) but stays < u: sup = (2^-8+2^-24)/(1+2^-8+2^-24) = 0.996124 u. The model |δ| ≤ u is safe.

**Lemma 0.2.** For a, b ∈ F_7, `rn_1_8_7(fl32(a∘b))` equals RN_7(a∘b) for ∘ ∈ {+, −, ×, /} and for sqrt.
*Proof.* × is exact in binary32 (16-bit product). For ±: if a+b is not a binary32 number then the exponents differ by more
than 16, so |b| < 2^(e_x−16) while a is an F_7 point of the binade of x = a+b, i.e. x is at distance ≥ 2^(e_x−9)−2^(e_x−16)
from every F_7 midpoint — the binary32 rounding (≤ 2^(e_x−24)) cannot move it onto or across a midpoint. For / and sqrt a
non-exact result is at relative distance ≥ 2^-18 from any 9-bit midpoint T (A − BT, resp. a − T², is a nonzero multiple of the
last place). ∎ *Check:* 3·10^6 random pairs per op, all F_7 arguments in [2^-20, 2^20] for sqrt.

**Lemma 0.3 (`sr_1_8_7`).** For binary32 x with |x| ≤ Ω_7 := (2−2^-7)·2^127 the output takes the two F_7 neighbours
x⁻ ≤ x ≤ x⁺ with P(x⁺) = (x−x⁻)/(x⁺−x⁻) **exactly**; hence E[sr(x)] = x exactly, |sr(x) − x| < 2u|x| = 2^-7|x|,
Var(sr(x)) = ulp² f(1−f) ≤ u²x². This includes negative x, exponent carries, subnormals, ±0 (returned unchanged).
*Proof.* With ℓ = low 16 bits, the mask keeps bits+noise rounded down; the carry occurs iff noise ≥ 2^16 − ℓ, i.e. for exactly
ℓ of the 2^16 equiprobable noise words; the value is affine in ℓ between consecutive F_7 points (also across a binade
boundary, since all binary32 numbers in between lie in the lower binade). ∎
*Check:* affinity for all high words; carry count for 1024 low words × all noise words; exact rational expectation over all
65536 noise words at 626 inputs. **Exceptions (verdict: unbiased, with two caveats):** (i) for Ω_7 < |x| ≤ binary32-max the
output is ±inf with positive probability (P = 0.99998 at binary32-max) — no finite mean; (ii) binary64 inputs are first
rounded to binary32, so E[sr(x)] = fl32(x) ≠ x in general (bias ≤ 2^-24|x|; example 1+2^-8+2^-30 has bias −9.3e-10).

### 1. P1 — unbiasedness under rounding (corrected)

Setting: given a context, trajectories τ_1..τ_G are independent, S_g = ∇_θ log p_θ(τ_g), E[S_g] = 0, E|S_g|² < ∞;
ĝ = (1/G) Σ_g (R_g − b_g) S_g.

**Theorem 1.1 (exact preservation).** Let b̃_g = ρ_g(τ_{−g}, ω_g) be *any* finite-valued measurable function of the other
samples and of rounding randomness ω_g independent of τ_g (deterministic RN, directed, stochastic, format conversion,
re-association, …). Then E[b̃_g S_g] = 0, so ĝ̃ = (1/G)Σ(R_g − b̃_g)S_g is exactly unbiased.
*Proof.* b̃_g is σ(τ_{−g}, ω_g)-measurable and bounded; τ_g ⟂ (τ_{−g}, ω_g); E[b̃_g S_g] = E[b̃_g]·E[S_g] = 0. ∎
The hypothesis is about the *computation graph*, not about the formula: **sum-minus-self b̂_g = fl(fl(ΣR) − R_g)/(G−1)
violates it for real-valued rewards** (both rounding errors depend on R_g), cf. §2.

**Theorem 1.2 (variance; the "1/G" claim is false for deterministic rounding).** Let ε_g = b̃_g − b_g, Δ = ĝ̃ − ĝ = −(1/G)Σ ε_g S_g.
(a) Any rounding with |ε_g| ≤ ε̄: ‖Δ‖_{L2} ≤ ε̄·max_g‖S_g‖_{L2} (Minkowski); no factor 1/G is available in general.
(b) Stochastic rounding with ω_g independent across g: E[Δ | τ] = 0, the ε_g are conditionally uncorrelated, so
Var(ĝ̃) = Var(ĝ) + E|Δ|², E|Δ|² = G^-2 Σ_g E[Var(ε_g|τ_{−g})]·E|S_g|² ≤ u² E[b²] E|S|²/G (Lemma 0.3).
*Refutation of "RN adds variance ≤ (rel.err·b)² E|S|²/G":* Bernoulli(θ) policy, R = x, b̃ = `rn_1_8_7`(LOO mean), exact
enumeration (Fractions): E Δ² / (max_j|ε_j|² E S²/G) = **1.044 (G=8, θ=1/2)**, 1.151 (G=16, θ=1/2), 1.899 (G=64, θ=1/2),
**3.706 (G=64, θ=0.9)**; ratio to the proven bound (a) ≤ 0.20. Reason: the errors ε(k−1), ε(k) seen by the successes and by
the failures of one group are fixed numbers of unrelated sign, so Σ_g ε_g S_g = kε(k−1)/θ − (G−k)ε(k)/(1−θ) is O(G), not O(√G).
For SR the measured variance ratio to u²E S²/G is ≤ 0.31.

**Theorem 1.3 (rounding the advantage).** If Ã_g = fl(R_g − b_g) by RN then |Bias(ĝ̃)| ≤ u/(1+u)·E[|A||S|]. For binary
rewards (p = P(R=1), ∇p = E[R S]) the bias of a group is **exactly** ∇p · E[D(b_g)], D(b) := fl(1−b) + fl(b) − 1, and
**|D(b)| ≤ u/2 for every b ∈ [0,1], attained at b = u/2** (b = 2^-9: fl(1−2^-9) = 1). So the relative gradient bias is at
most u/2 = 2^-9 in (1,8,7).
*Proof.* E[(Ã−A)S | τ_{−g}] = Σ_r P(R=r)e(r−b)E[S|R=r] with e = fl − id, and P(R=1)E[S|R=1] = ∇p = −P(R=0)E[S|R=0]; RN is
odd. For the bound take b ≤ 1/2, b ∈ [2^-j-1, 2^-j], j ≥ 1: fl(1−b) ∈ uℤ, fl(b) ∈ u2^-jℤ, so D ∈ u2^-jℤ and
|D| ≤ u/2 + u2^-j-1 < u/2 + u2^-j; the largest such multiple is u/2. ∎
Measured with b̃ = rn(k/(G−1)): sup_θ |bias|/|∇J| = 0.222 u (G=4, θ≈1/3), 0.177 u (G=8), 0.199 u (G=16); formula verified as an
identity of rationals; zero when G−1 is a power of two.
**Stochastic rounding of the advantage restores exact unbiasedness** when the advantage is exact in binary32 before `sr_1_8_7`
(true for binary rewards and b̃ ∈ F_7, b̃ ≥ 2^-17; otherwise the residual bias is ≤ 2^-24 E|A||S|): verified E[ĝ] = ∇J exactly.

### 2. P2 — leave-one-out baselines

Rewards R_h ∈ [0,1] stored in the format; T = ΣR; b_g = (T − R_g)/(G−1); κ_g := T/(T − R_g). G−1 exactly representable
(G−1 ≤ 2^p; in (1,8,7) fl(1023) = 1024 — add one rounding).

| method | algorithm | flops | guarantee |
|---|---|---|---|
| **SMS** sum-minus-self | T̂ = recursive sum; b̂_g = fl(fl(T̂ − R_g)/(G−1)) | 2G | \|b̂_g − b_g\| ≤ γ_2 b_g + (1+γ_2) γ_{G−1} T/(G−1) (absolute, sharp); relative ≤ γ_{G+1} κ_g; **not τ_g-free** |
| PFX prefix–suffix | P_j, Q_j running sums; b̂_g = fl(fl(P_{g−1}+Q_{g+1})/(G−1)) | 3G | relative ≤ γ_{G−1}; τ_g-free ⇒ exactly unbiased |
| **TREE** inside–outside | pairwise tree up; out(child) = fl(out(parent) + S(sibling)) down | 3G | relative ≤ **γ_{2⌈log₂G⌉−1}**; τ_g-free ⇒ exactly unbiased |

*Proofs.* SMS: T̂ = T(1+θ_{G−1}) (nonnegative summands), b̂_g = (T̂−R_g)(1+δ₁)(1+δ₂)/(G−1), so
b̂_g − b_g = [(T−R_g)θ_2 + (T̂−T)(1+θ_2)]/(G−1). PFX: every R_h passes ≤ G−2 additions, then one division. TREE: with
D = ⌈log₂G⌉, a term that leaves the path at level t carries ≤ t additions inside S(sibling) and ≤ t+1 on the way down, the
top addition (to out(root) = 0) being exact: ≤ 2D−2 additions, plus the division. All summands are ≥ 0, so relative errors
do not amplify. ∎ With pairwise summation of T the SMS constant γ_{G−1} becomes γ_D.

**Binary rewards.** If G ≤ 2^p (256 / 2^24 / 2^53) then T̂ and T̂ − R_g are exact integers: all three methods are bitwise
identical, error ≤ u b_g, and SMS *is* τ_g-free. In (1,8,7) with G = 1024 this fails: the running count saturates at 256.

**Bias of SMS for real rewards (new, contradicts the premise of P1).** Bernoulli policy, rewards r_0 = 0.3, r_1 = 1 (stored),
exact expectation over all 2^G sequences: relative gradient bias **+0.313 u (f7, G=4, θ=1/2)**, −0.756 u (f7, G=8), +0.469 u
(b64, G=4); nonzero in all 24 configurations; PFX and TREE: exactly 0 in all of them, and bitwise invariant to changes of R_g.

Empirical maxima (uniform / one-dominant / stagnation / binary reward families; errors in units of u):

| fmt | G | SMS rel | SMS abs | SMS err/bound | PFX rel | PFX err/bound | TREE rel | TREE bound | TREE err/bound |
|---|---|---|---|---|---|---|---|---|---|
| b64 | 4 | 9.0e15 | 1.67 | 1.000 | 2.5 | 0.83 | 2.5 | 3 | 0.83 |
| b64 | 16 | 9.0e15 | 2.87 | 0.999 | 14.1 | 0.94 | 4.4 | 7 | 0.62 |
| b64 | 64 | 9.0e15 | 3.29 | 0.95 | 59.7 | 0.95 | 6.3 | 11 | 0.57 |
| b64 | 1024 | 9.0e15 | 7.57 | 0.92 | 943 | 0.92 | 9.1 | 19 | 0.48 |
| b32 | 4 | 1.7e7 | 2.00 | 1.000 | 2.4 | 0.80 | 2.4 | 3 | 0.81 |
| b32 | 16 | 1.7e7 | 2.54 | 1.000 | 13.1 | 0.88 | 4.8 | 7 | 0.68 |
| b32 | 64 | 1.7e7 | 3.52 | 0.95 | 57.8 | 0.92 | 5.8 | 11 | 0.53 |
| b32 | 1024 | 1.7e7 | 7.31 | 0.92 | 940 | 0.92 | 6.5 | 19 | 0.34 |
| f7 | 4 | 256 | 1.83 | 0.96 | 1.9 | 0.63 | 2.1 | 3.04 | 0.71 |
| f7 | 8 | 256 | 2.29 | 0.93 | 6.4 | 0.88 | 2.7 | 5.10 | 0.53 |
| f7 | 16 | 256 | 2.52 | 0.86 | 12.2 | 0.77 | 2.9 | 7.20 | 0.40 |
| f7 | 64 | 256 | 2.89 | 0.57 | 47.8 | 0.57 | 3.9 | 11.5 | 0.34 |
| f7 | 1024 | 256 | **137** | vacuous (γ_1023 = ∞) | **202** | vacuous | 4.5 | 21.7 | 0.21 |

"SMS rel = 1/u" means 100 % relative error (cancellation when one reward dominates: κ_g → ∞); the SMS absolute bound is
attained to 1 − O(u) on R = (1, u, …, u). Recursive summation is unusable in (1,8,7) at G = 1024 (errors 50–80 %); TREE keeps 4.5 u.
Failing inputs (asserted in the test): f7, R = 1^1024 ⇒ T̂ = 256, b̂ = 0.249 (exact 1); f7, G = 64, R = (1, u, …, u) ⇒ T̂ = 1,
19.5 % error (γ_63 = 32.6 %); b32, R = (1, 2^-25, 2^-25, 2^-25) ⇒ SMS b̂_1 = 0 (exact 2^-25).

**Length-weighted LOO** b_g = Σ_{h≠g}L_hR_h / Σ_{h≠g}L_h, integer L_h ≤ 2^15 stored in the format (in (1,8,7) the stored
lengths are already rounded: a relative backward perturbation ≤ u of each weight, changing b by ≤ 2u/(1−u)).
* SMS: if D = ΣL and D − L_g are computed exactly (binary32: ΣL < 2^24), then
  |b̂_g − b_g| ≤ γ_2 b_g + (1+u)² γ_{G+1} · N/(D−L_g) ≤ γ_2 b_g + (1+u)²γ_{G+1}(1 + L_g/Σ_{h≠g}L_h) — an **absolute** error
  amplified by the length ratio (up to 1+2^15/(G−1)). Otherwise no bound exists: D̂ − L_g can vanish.
* TREE (inside–outside on numerator and denominator): relative error ≤ γ_{4⌈log₂G⌉−2}, always. PFX: ≤ γ_{2G−2}.

| fmt | G | SMS max abs err | SMS non-finite | SMS err/bound (D exact) | PFX rel/u | PFX err/bound |
|---|---|---|---|---|---|---|
| b64 | 4 / 64 / 1024 | 1.1e-12 / 8.5e-14 / 1.6e-14 | 0 | 0.43 / 0.16 / 0.02 | 2.5 / 10.3 / 19.1 | 0.42 / 0.08 / 0.009 |
| b32 | 4 / 64 / 1024 | **4.4e-4** / 2.6e-5 / 1.3e-5 | 0 | 0.47 / 0.14 / 0.02 | 3.0 / 7.8 / 22.1 | 0.49 / 0.06 / 0.011 |
| f7 | 4 / 64 / 1024 | **0.63** / 0.47 / 0.026 | **413 / 24 / 0** of 3200 / 5120 / 6144 entries | 0.33 / — / — | 3.3 / 9.0 / 40.9 | 0.53 / 0.04 / vacuous |

Failing inputs: f7, L = (32768, 1, 1, 1): D̂ = 32768, D̂ − L_1 = 0 ⇒ **NaN**; b32, same L, R = (0.7, 0.1, 0.2, 0.3): SMS error
1.3e-4 = 2200 u (TREE: within γ_6).

### 3. P3 — shrinkage baseline s = (1−c)m + c·b, m, b ≥ 0, c ∈ [0,1]

* Form A, fl(fl(fl(1−c)·m) + fl(c·b)): **|ŝ − s| ≤ γ_3 s** (no subtraction of nonnegative data; 3 roundings on the m path).
* Form B, fl(m + fl(c·fl(b−m))): **|ŝ − s| ≤ u s + γ_2(1+u)·c|b−m|** (ŝ = (m + c(b−m)(1+θ_2))(1+δ)).

Both are ≤ ≈3u·max(m,b) in absolute terms. B is better iff 2c|b−m| ≲ 2s, i.e. whenever the LOO baseline is within a factor of
the prior mean; A is unconditionally relatively accurate, B loses all relative accuracy when b ≪ m and c → 1.

| fmt | regime | A max / mean rel (u) | A err/bound | B max / mean rel (u) | B err/bound |
|---|---|---|---|---|---|
| f7 | b ≈ m (±10 %) | 2.26 / 0.48 | 0.75 | **1.03 / 0.34** | 0.96 |
| f7 | m, b, c independent U[0,1] | 2.03 / 0.49 | 0.67 | 22.6 / 0.48 | 0.88 |
| f7 | b ≪ m, c ≈ 1 | **1.85 / 0.14** | 0.61 | 256 (=100 %) / 161 | 0.88 |
| b32 | b ≈ m | 1.94 / 0.50 | 0.65 | 1.04 / 0.36 | 0.97 |
| b32 | b ≪ m, c ≈ 1 | 1.81 / 0.48 | 0.61 | 3.7e5 / 5.3e3 | 0.90 |
| b64 | b ≈ m | 1.74 / 0.47 | 0.58 | 1.03 / 0.36 | 0.98 |
| b64 | b ≪ m, c ≈ 1 | 1.76 / 0.47 | 0.59 | 4.1e5 / 5.0e3 | 0.90 |

**Answer for (1,8,7):** use form B in the operating regime b ≈ m (worst case 1.03 u vs 2.26 u, mean 0.34 u vs 0.48 u), form A
when b/m or m/b can be extreme. Exactness: B returns m exactly when b = m (A only in 87 % of cases — fl(1−c)+c ≠ 1, the same
defect D of Thm 1.3); A returns the endpoints exactly at c ∈ {0,1} (B returns b at c = 1 in only 83 %). Neither form is
guaranteed to stay in [min(m,b), max(m,b)] (B: b = 0.75+2^-8, m = 1.5·2^-8, c = 1 gives b+2^-8). By Theorem 1.1 none of this
affects unbiasedness as long as m and c are computed from other contexts/samples.

### 4. Status of the claims

| claim | verdict |
|---|---|
| P1 exact unbiasedness for τ_g-free rounded baselines | **proven + tested** (Thm 1.1) |
| P1 "rounding adds variance ≤ (rel.err)² b² E\|S\|²/G" | **refuted for deterministic RN** (ratio 1.04 at G=8, θ=1/2; 3.7 at G=64, θ=0.9); **corrected**: L2 bound without 1/G for any rounding, the 1/G law holds for independent SR |
| P1 RN of the advantage is biased, ≤ u E\|A\|\|S\| | proven; **exact worst case for binary rewards: (u/2)\|∇p\|**, attained at b = u/2 |
| P1 SR of the advantage restores unbiasedness | proven + tested (binary32-exact advantage; else residual ≤ 2^-24) |
| P2 sum-minus-self | **corrected**: absolute bound proven and sharp; relative error unbounded; *biased* for real rewards (0.31–0.76 u); exact & unbiased for binary rewards iff G ≤ 2^p; unusable in (1,8,7) at G=1024; NaN for length-weighted |
| P2 replacement | inside–outside LOO: γ_{2⌈log₂G⌉−1}, exactly unbiased, 3G flops — proven + tested |
| P3 | both bounds proven + tested; B better for b ≈ m, A for extreme ratios |

Complexity/crossover (workspace per group; wire = 0): SMS 2G flops, G+1 scalars; PFX 3G flops, 3G scalars; TREE 3G flops,
2G scalars. At G ∈ {4, 8, 16} all are < 50 flops; no regression at any N since the cost is O(G) per group for every method.
