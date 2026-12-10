# THM-E13 — Energy-aware importance-corrected selection and a bias-budgeted entropy gate: exact unbiasedness, information bound, pathwise bias budget, and what is deployable

**Problem:** E13 (Track E, priority 1), follow-up of THM-E3 (kills E3-K2, E3-K3). **Coordinator:** `math-swarm-3-stochastic-dynamical`.
**Drop-in implementation:** `impl/e13_energy_replay_gate.py` (182 lines; re-exports `impl/e3` replay / `cov_gate` unchanged).
**Machine verification:** `verify/test_thm_e13_energy_replay_gate.py` (theory part: exact enumeration, closed forms; implementation part:
Hansen–Hurwitz over all `N^m` outcomes, priority-sampling identities, pathwise gate bound on every enumerated outcome, bit-identical guards
at `N = 1024 … 32768`).
**JSON cost table:** `benchmarks/e11_e13/complexity.json`.

Part A is the theory (its §0 has the verdict table for every claim); Part B summarises the implementation.

## S.1 Specification (copy-paste)

```
energy_select(A, W, m, w)   # backward subsampling of an already-forwarded batch: q = (1-eps)|A w| sqrt(W)/sum + eps/Nnz,
                            #   multipliers 1/(N q); EPS_MIX = 0.1; SELECT_METHOD = "auto" (priority sampling iff m >= 2 and
                            #   m^2 >= N, else Hansen-Hurwitz with merged duplicates); needs the CURRENT IS weight w
                            #   NOT for replay: replay selection may use only stored data, where the stale proxy loses
budget_gate(coef, logp, ent, tok_energy, g_norm, rho=0.1, order="stat")
                            # detach in score order while the cumulative cost <= rho * g_norm (zero-wire shard budgets);
                            # g_norm MUST be the exact global |ghat| in the cost metric (e.g. the all-reduced unembedding
                            # gradient: certifies that block only). NEVER the forward logit-stack norm sqrt(sum A^2 W)/N.
guards                      # off / rho <= 0 / g_norm non-finite -> input unchanged; NaN cost never detaches
```

## S.2 Status

* **Proven:**
  * exact unbiasedness of IS-corrected selection for any `q > 0` on nonzero terms; a zero `q` biases by exactly `-X_j/N`;
  * exact Hansen–Hurwitz variance and its population factorisation;
  * priority sampling: `E c = 1`, `Cov = 0`, infinite variance at `m = 1`;
  * the closed form `TrV_q - TrV_q* = (mean |X|)^2 chi^2(q* || q)`;
  * an information bound: against any `(A, k)`-measurable rule the cut is `>= 1 - e^(-sigma^2/4)` (log-normal energy spread
    `sigma`), so 20 % needs `sigma >= 0.94`;
  * the gate's pathwise bound `|U_gate - ghat| <= rho |ghat|` (angle `<= asin rho`), its expectation bound, and its RMSE bound;
  * an exact two-action entropy/direction trade-off;
  * impossibility of a uniformly direction-safe gate with any entropy effect at flat rewards.
* **Numerical:** the >= 20 % IS-variance cut is met on stale IS pools with the current `w` (median 19–58 %) and **not met** on
  fresh toy worlds (6–8 %) or binary success caches (<= 2 %). At `rho = 0.1` the gate gives +0.234 on cx3's instance (the fraction
  gate gives -17.32) and keeps 4.2 % of the entropy benefit, against a proven cap of 5.46 % for any reversal-free gate. The
  projection is a step function of `rho`.
* **Refuted** (see `kills/` and Part A):
  * energy-proxy optimality with shared parameters (1.30x the best `|A|^gamma`);
  * the energy proxy without `w` (up to 10.3x);
  * "priority sampling always beats with-replacement";
  * "the budgeted gate cannot reverse at first order" for fixed `rho`;
  * forward-computable or per-shard `g_norm` (pathwise reversal -1.10 at `N = 8192`).
* **Classical, cited not claimed:** `q ∝ |X|` optimality (Zhao–Zhang 2015; Needell–Srebro–Ward 2014; Katharopoulos–Fleuret 2018).

## S.3 Gates
* **Gate 1:** Part A.
* **Gate 2:** the verification file.
* **Gate 3:** the cost table in Part B and the JSON. `energy_select` adds 25,600 flops at `N = 1024`; the gate costs 4.5e-5 of the
  score pass. All guards are bit-identical, so there is zero regression at `N = 1024`.
* **Gate 4:** `impl/e13_energy_replay_gate.py`.

## S.4 Prior art (`notes/coord-3/literature/LIT-E11-E13-H7.md`)
* FreshPER (arXiv 2604.16918) and PER are members of the `|A|^gamma e^(-lambda k)` family refuted in THM-E3.
* Ajalloeian–Stich (arXiv 2008.00051): budgets relative to a stochastic gradient do not prevent expected reversal at low SNR.
  This motivates the SNR-adaptive follow-up.
* No entropy remedy with a direction guarantee was found.

## S.5 Refuted claims
* `kills/KILL-E13-energy-priority-parameter-space.md` (by `cx4`).
* Inside Part A: P3', P4', T1', B1', B2'.

---


# Part A — Theory

*Merged from `scratch/coord-3/wave4/e13/PART_E13.md`.*

## PART E13 — Energy-aware IS-corrected replay priority and a bias-budgeted entropy gate

**Problem:** E13 (Track E, priority 1). Follow-up of THM-E3 F10 and kills E3-K2 / E3-K3.
**Coordinator:** `math-swarm-3-stochastic-dynamical`, wave 4. **Worker:** `e13-theorist`.
**Verification:** `scratch/coord-3/wave4/e13/test_e13_priority_gate.py`, 14 tests, 1.15 s. It is self-contained: exact enumeration in binary64
(identities < 1e-11 to 1e-15), quadrature where stated, and one fixed-seed MC check with z < 6.
**Exploration scripts** (all tables below; deterministic seeds): `work/worlds.py`, `work/explore_t1*.py`, `work/gate_lab.py`,
`work/explore_t2*.py`.
**Builder spec:** sent to `builder` in five messages (§3). They implement `impl/e13_energy_replay_gate.py`.

Notation. A pool of `N` entries `j` carries `X_j = A_j w_j S_j`:
* `A_j` is the coefficient used in the loss;
* `w_j` is the IS weight (1 for fresh entries; `omega` for `is_scaled` replay);
* `S_j` is the score.

`W_j = sum_t (1 - 2 p_t(z_t) + |p_t|^2)` is the forward score energy; in the per-position logit metric `|S_j|^2 = W_j` exactly (THM-E1 S.6).
`u = grad J/|grad J|`, and "proj" is `<E U, grad J>/|grad J|^2` (1 for an unbiased update).

---

### 0. Verdicts

| # | Claim | Verdict |
|---|---|---|
| P1 | IS-corrected selection (Hansen–Hurwitz or priority sampling) with any `q_j > 0` on `{X_j != 0}` is exactly unbiased for the pool mean. A zero `q_j` on an entry with `X_j != 0` biases by exactly `-X_j/N` | **PROVEN**, tested exactly |
| P2 | Exact HH variance. Averaged over i.i.d. pools, the selection variance factorises exactly as `(1-1/N)/m * TrCov_pop(rule)` | **PROVEN**, tested exactly |
| P3 | Priority sampling (DLT): `E c_j = 1`, `Cov(c_i, c_j) = 0` (m >= 2), exact variance `sum |X_j|^2 Var(c_j)/N^2`, unbiased `var_hat`; **infinite variance at m = 1** | **PROVEN**; quadrature + MC |
| P3' | "Priority sampling beats with-replacement sampling" | **REFUTED** as a uniform claim: it loses (1.1–1.9x) at `m = 2` and wins only when `m >= sqrt(N)` (crossover measured at N = 6 … 1024) | **NUMERICAL** |
| P4 | `q ∝ |X| = |A| w sqrt(W)` (current `w`, `W`) is the exact optimum **in the per-position logit metric** (classical: Zhao & Zhang 2015, Needell–Srebro–Ward 2014, Katharopoulos & Fleuret 2018; THM-E3 F10). Kantorovich bound `M/M* <= (1+κ)^2/(4κ)` for proxies. Defensive mixture: `<= 1/(1-eps)` of the pure rule and `<= 1/eps` of uniform. Cut in closed form: `Tr V_q - Tr V_q* = (mean|X|)^2 χ²(q*‖q)` | **PROVEN**, tested |
| P4' | "The energy rule is optimal / never worse than `|A|^γ`" with shared parameters (`|S_θ| != sqrt W`) | **REFUTED** (found by `cx4`, `kills/KILL-E13-energy-priority-parameter-space.md`, script `scratch/coord-3/wave4/cx/e13_shared.py`): with 5 log-linear features the energy proxy's TrCov reaches **1.30x** the best `γ` and **1.20x** uniform (medians 0.84–0.93x the best `γ`). Claims are scoped to logit-metric scores |
| P5 | Information bound: against **any** `(A, k)`-measurable rule (which includes all `|A|^γ e^{-λk}`), the cut is `>= 1 - D^2`. For log-normal energy dispersion `σ` the cut is `>= 1 - e^{-σ^2/4}`, so it reaches 20 % iff `σ >= 0.94` | **PROVEN**; synthetic check |
| T1 | ">= 20 % IS-variance cut against the best fixed `(γ, λ)`" | **Met on stale IS pools** when the current `w` is used, at `s^2 >= 0.05` (median 19–58 %). **Not met** on fresh tabular toy worlds (median 6–8 %, 3/60 seeds >= 20 %). **Not met on binary success caches** (<= 2 % against freshest-first; the stale proxy *loses* 7–24 %). Met on log-normal pools iff `σ_W >= 0.94` | **NUMERICAL** (mixed) |
| T1' | Energy proxy without the IS weight (`|A| sqrt(W_gen)`) is a safe default | **REFUTED**: TrCov up to **10.3x** that of the best `(γ, λ)` (and unboundedly bad in a 2-entry example) | tested |
| T1'' | Energy selection of **replay** entries from pre-forward (stored) data only | **not recommended**. Selection decides which entries get the forward, so `q` can use only stored data (the builder's constraint). That is the stale proxy of T1': it loses 7–24 % on binary success caches and is unsafe on IS pools. `impl/e3` replay is unchanged; `energy_select` ships as backward subsampling after a forward that is already done | NUMERICAL |
| B1 | Budget gate, pathwise: `|U_gate - ghat| <= ρ |ghat|`, angle `<= asin ρ`, **provided** `g_norm` is the exact global `|ghat|` in the metric of the token costs | **PROVEN**, tested on every outcome |
| B1' | The per-position logit-stack norm `sqrt(sum_t A_t^2 W_t)/N` (forward-computable), or per-shard norms, as `g_norm` | **REFUTED** (found by `cx4`, `e13_gate_bigN.py` / `e13_gate_pathwise.py`): with shared logits, LOO cancellation makes `|ghat|` far smaller than the proxy. **Pathwise** `<U_gate, ghat>/|ghat|^2 = -1.10` at N = 8192, ρ = 0.02 ("stat"; my test), and −0.90 to −4.50 ("ratio", cx4). Per-shard norms: −0.40 / −0.80 (cx4). In per-position logit blocks gating can never reverse anyway, so P1 is vacuous there | tested |
| B2 | `<E U_gate, grad J> >= |grad J| (|grad J| - ρ E[|ghat| 1_fire])`: no first-order reversal when `ρ E|ghat| < |grad J|`. The bound is essentially attained at high SNR | **PROVEN**; tightness **NUMERICAL** |
| B3 | `sqrt MSE_gate <= sqrt MSE + ρ sqrt(E|ghat|^2)` | **PROVEN**, tested |
| B2' | "The budgeted gate cannot reverse the sign at first order" (fixed `ρ`) | **REFUTED**: cx3's instance gives −0.019 at `ρ = 0.2`, −0.81 at `ρ = 0.5` and −11.85 at `ρ = 1`; near-flat rewards give `proj ~ -0.00787/δ -> -∞` at `ρ = 0.1` |
| B4 | Exact trade-off. For K = 2 and **any** gate, entropy benefit = `(1 - proj) |grad J| <grad H, -u>`. On cx3's instance, every reversal-free gate keeps <= **5.46 %** of the fraction gate's entropy benefit | **PROVEN**, tested to 1e-14 |
| B5 | Impossibility: a gate whose expected entropy effect is nonzero at a flat-reward point is not uniformly direction-safe | **PROVEN** (5 lines; selects between fixed-`ρ` and SNR-adaptive designs) |
| B6 | Default `ρ = 0.1` ("stat" order). cx3: proj is a **step function** of `ρ` with lattice breakpoints at 0.05, 0.1, 0.2, …: +0.9730 on [0.05, 0.1), +0.2341 on [0.1, 0.2) (the quoted `ρ = 0.1` is a breakpoint, tie-inclusive), first reversal −0.0189 at 0.2 (fraction gate −17.32). Paper fraction (c): +0.46 / +0.50 at N = 1024 / 8192 (fraction gate −7.49 / −7.65). High SNR: proj 0.90–0.92 with 0.85–1.05x the fraction gate's entropy benefit | **NUMERICAL** |
| (3) | Registry option: replay gated on cross-fitted predicted difficulty | **not attempted** (optional; see follow-ups) |

---

### 1. Target 1 — IS-corrected energy priority

#### 1.1 Selection law and estimators

```
X0_j = A_j w_j;  nz_j = isfinite(X0_j) & X0_j != 0;  Nnz = sum nz
pi_j = |X0_j| sqrt(max(W_j, 0))        (W NaN -> pi_j = 0: the entry keeps only the floor)
q_j  = (1 - eps) pi_j / sum pi  +  eps nz_j / Nnz      (q = nz/Nnz if sum pi = 0;  Nnz = 0: no draw, pool mean = 0 exactly)
HH (with replacement):   J_1..J_m iid ~ q,  estimate  sum_i X_{J_i} / (N m q_{J_i})    (merge duplicates: same estimator)
priority (DLT):          Q_j = q_j / u_j (u ~ U(0,1]), keep the top m, tau = (m+1)-th largest Q,
                         estimate  (1/N) sum_sel X_j max(1, tau/q_j)          (Nnz <= m: exact pool mean)
method "auto" (default): priority iff m >= 2 and m^2 >= N, else HH.     EPS_MIX = 0.1
```

**Theorem P1 (exact unbiasedness).** Condition on the pool. For HH, `E[X_J/(N q_J)] = sum_{q_j>0} X_j/N`. This equals the pool mean
iff `q_j > 0` wherever `X_j != 0`; otherwise the bias is `-(1/N) sum_{q_j = 0} X_j`. For priority sampling, see P3. If the pool is
i.i.d. from a law with mean `mu` (or each entry is unbiased given its age, as for the scaled success-cache weight of THM-E3 T1.4),
the tower property gives unbiasedness for `mu`, so THM-E3 T1/T1.4 hold verbatim with the selected terms.
The floor `eps > 0` guarantees `q_j >= eps/Nnz` on `nz`. A **stored** `A = 0` (an all-success original group) with an injected
`A' = G/n != 0` is exactly the hazard: `|A_stored|^γ` with `γ > 0` gives `q = 0` there and the bias above. *Test:* `test_e13_hh_unbiased_exact_variance_and_zero_priority_bias`.

**Theorem P2 (exact variance; factorisation).**
* HH: `E|est - Xbar|^2 = (1/m) [ (1/N^2) sum_j |X_j|^2/q_j - |Xbar|^2 ]`.
* Suppose `q_j = f(entry_j)/sum_i f(entry_i)` (a self-normalised priority) and the pool is i.i.d. Expanding
  `sum_{i,j} |X_j|^2 f_i/f_j` over the diagonal and the off-diagonal gives

```
E_pool[Var(est | pool)] = (1 - 1/N)/m * ( E[|X|^2/f] E[f] - |mu|^2 ) = (1 - 1/N)/m * TrCov_pop(f),
Var(est) = (E|X|^2 - |mu|^2)/N + (1 - 1/N)/m * TrCov_pop(f).
```
So the population IS-variance `TrCov_pop` (the target metric) is exactly the rule-dependent part at **every** pool size. When the pool is
tiny (`N ~ m`), the rule-independent `σ^2/N` dominates, and using all entries with weight `1/N` beats subsampling. *Test:* `test_e13_pool_average_selection_variance_factorises` (all `s^N` pools, < 1e-13).

**Theorem P3 (priority sampling; Duffield–Lund–Thorup form, proven here).** Let `c_j = 1{j sel} max(1, tau/q_j)` and let
`tau'_j` be the `m`-th largest priority among the others. Then `j` is selected iff `Q_j > tau'_j`, in which case `tau = tau'_j`. Given `tau'`:
`E[c_j | tau'] = min(1, q_j/tau') max(1, tau'/q_j) = 1` and `E[c_j^2 | tau'] = max(1, tau'/q_j)`. Hence:
* `Var(c_j) = E[(tau'_j/q_j - 1)^+] = (1/q_j) ∫_{q_j}^∞ P(tau'_j > t) dt`, where `P(tau'_j > t)` is a Poisson-binomial tail with `p_i = min(1, q_i/t)`;
* `1{sel} (tau/q_j)(tau/q_j - 1)^+` is an unbiased estimate of it.

Zero covariance for `m >= 2`: given `T`, the `(m-1)`-th largest priority among the others, both `i` and `j` are selected iff
`min(Q_i, Q_j) > T`, and then `tau = T`. So `E[c_i c_j | T] = 1`. Therefore `E|est - Xbar|^2 = (1/N^2) sum_j |X_j|^2 Var(c_j)`
**exactly**, with no cross terms, for vector `X`. **At m = 1**, `tau'_j` is the maximum of Pareto(1) priorities, so `E tau' = ∞` and the
variance is infinite; the builder falls back to HH. *Test:* conditional identities on a grid (< 1e-14); quadrature `Var(c_j)` against a
400k-replicate MC (z < 6).

**P3' (NUMERICAL): priority vs HH** (`eps = 0.1`, log-normal `|X|`; orthogonal `X`; quadrature for N <= 64, MC above):

| N | m=2 | m=4 | m=8 | m=16 | m=32 | m=64 |
|---|---|---|---|---|---|---|
| 6 | 1.12–1.45 | 0.12–0.26 | | | | |
| 16 | 1.57–1.81 | 0.75–0.90 | 0.19–0.43 | | | |
| 64 | 1.93 | 1.18–1.21 | 0.83–0.87 | 0.59 | 0.20 | |
| 256 | | 1.31 | 1.08 | 0.95 | 0.76 | 0.55 |
| 1024 | | 1.34 | 1.12 | 1.04 | 0.97 | 0.89 |

The crossover is `m* ≈ sqrt(N)`, which gives the "auto" rule. Priority sampling is never uniformly better.

**Theorem P4 (optimality, proxies, defensive mixture).** Let `M(q) = (1/N^2) sum |X_j|^2/q_j`, the per-draw second moment.
1. `M(q) >= ((1/N) sum |X_j|)^2 = M*`, with equality iff `q ∝ |X|` (Cauchy–Schwarz). In the logit metric `|X_j| = |A_j| w_j sqrt(W_j)`
   with the *current* `w`, `W`, so the energy rule is exactly optimal and never worse than any rule, including uniform and every `(γ, λ)`.
2. Kantorovich. For a proxy `pi` with `r_j = |X_j|/pi_j` in `[r_min, r_max]` and `κ = r_max/r_min`:
   `M(pi)/M* = E_pi[r^2]/E_pi[r]^2 <= (1+κ)^2/(4κ)`, attained by a two-point `r`. Examples: κ = 2 gives 1.125, κ = 4 gives 1.5625.
3. Defensive mixture. `q_eps >= (1-eps) q_pi` gives `M(q_eps) <= M(q_pi)/(1-eps)`, i.e. 1.111x at eps = 0.1. `q_eps >= eps/Nnz` gives
   `M(q_eps) <= M(unif_nz)/eps` (10x) and caps every weight `1/(N q_j)` at `Nnz/(eps N)`.
4. χ² form (lit4's identity, proven in one line): `M(q) = M* sum_j q*_j^2/q_j = M* (1 + χ²(q*‖q))`, so
   `Tr V_q - Tr V_q* = (mean|X|)^2 χ²(q*‖q)` and `cut = M* χ² / (M*(1 + χ²) - |mu|^2)`. Katharopoulos–Fleuret (arXiv 1803.00942, eq. 23)
   is the case `q` = uniform; their eq. 27 "is IS worth it" switch is the same quantity. *Test:* `test_e13_chi2_form_of_the_is_variance_cut` (< 1e-11).
*Attribution:* part 1 is classical (Zhao & Zhang, arXiv 1401.2753, eqs. 4–5; Needell–Srebro–Ward 2014; Alain et al. 2015; via `lit4`). New here
are the logit-metric identification `|X| = |A| w sqrt(W)`, the floor, the information bound P5 and the measurements. Published replay priorities
(PER, arXiv 1511.05952: `p^α`, `β < 1`, a biased tilt; FreshPER, arXiv 2604.16918: `(|A| + ε) e^{-Δ/τ}`, β = 0.4) are members of the
`|A|^γ e^{-λk}` family.
*Test:* `test_e13_optimality_kantorovich_and_defensive_bounds`. It includes the 2-entry anti-correlated proxy (`prox = (1, δ)`,
`|X| = (δ, 1)`): `M/M* > 0.2/δ`, unbounded, while the `eps`-mixture stays within 10x uniform.

**Theorem P5 (information bound; log-normal law).** Let `I = σ(A, k)` be what `|A|^γ e^{-λk}` can see. For any `I`-measurable
density `q` with `E q = 1`, Cauchy–Schwarz gives `E[|X|^2/q] = E[E(|X|^2|I)/q] >= (E sqrt(E(|X|^2|I)))^2 =: M_I`.
With `w = 1`, `M_I = (E[|A| sqrt(E[W|I])])^2`, so

```
cut_TrCov(energy vs best (γ,λ)) >= 1 - (M* - |mu|^2)/(M_I - |mu|^2) >= 1 - M*/M_I = 1 - D^2,   D = E[|A| sqrt W] / E[|A| sqrt(E[W|I])].
log-normal W | I with log-sd σ (every cell):  D^2 = e^{-σ^2/4};   20 % cut  <=>  σ >= 0.944.
```
*Test:* `test_e13_information_bound_and_lognormal_law` (quadrature < 1e-11; 50 random `I`-measurable rules).

#### 1.2 Measurements (NUMERICAL; exact population TrCov unless stated)

**(a) Fresh endogenous-length tabular worlds.** K = 2, Lmax = 8, 511 trajectories, tabular logits, so the logit metric is exact.
The constant baseline is `b = J`; 20 seeds per reward family. The comparator is the continuous best `γ` (convex optimisation, exact).

| reward family | cut vs best γ, median [min, max] | with eps = 0.1, median [min] | seeds >= 20 % | energy (eps .1) vs uniform, median [min] | fitted γ*, median [range] |
|---|---|---|---|---|---|
| binary, long = failure | 6.2 % [3.6, 21.5] | 6.0 % [3.4] | 0/20 | 20.5 % [4.7] | 1.47 [−1.11, 3.76] |
| binary, long = success | 6.3 % [3.1, 29.8] | 5.9 % [2.6] | 2/20 | 28.5 % [10.1] | 1.39 [1.26, 2.89] |
| graded, decaying in L | 7.6 % [4.2, 33.8] | 6.4 % [2.5] | 1/20 | 45.4 % [23.1] | 1.07 [0.79, 1.75] |

The range of `γ*` confirms F10: no fixed `γ` is right. The cut is small because the toy worlds have little energy dispersion within an `|A|` class (P5).

**(b) Shared-parameter world** (logits `F θ`, d features; there `|S_θ| != sqrt W`, so the energy rule is a proxy). 16 seeds, graded rewards:

| d | energy proxy cut vs best γ, median [min] | exact `|A||S_θ|` optimum cut | energy / optimum TrCov, median (max) | κ of `|S_θ|/sqrt W` |
|---|---|---|---|---|
| 8 | 7.1 % [2.1] | 14.6 % | 1.047 (1.101) | 4.2 |
| 32 | 11.4 % [3.4] | 12.5 % | 1.013 (1.023) | 2.1 |

`cx4`'s low-dimensional features (action one-hot, depth × STOP, "repeat previous action"; `corr(|S_θ|^2, W) ≈ 0.67`; 12 seeds; their
script imports `work/worlds.py` read-only) give energy/best-`γ` TrCov medians 0.84–0.93 but maxima **1.30 / 1.21 / 1.29 / 1.20**. Energy/uniform
reaches 1.20, while the exact `|A||S_θ|` optimum is 0.58–0.65x the best `γ`. **Optimality and the target are therefore claims about
logit-metric scores only.** With shared parameters the rule is a proxy bounded by Kantorovich with `κ = range(|S_θ|/sqrt W)`.

**(c) Stale IS pools** (unconditional cache; ages k = 0..4 in equal mass; `θ_k = θ - δ k u`, with `δ` calibrated so that
`Var(log ρ_1) = s^2`; `X = ρ A S`). Each cell is the cut against the best `(γ, λ)`, median [min] over 16 seeds:

| s^2 | rewards | **oracle** `|A| ρ sqrt(W_cur)` | `|A| ρ sqrt(W_gen)` (current ρ, stale W) | `|A| sqrt(W_gen) e^{-λ*k}` (no ρ) | `|A| sqrt(W_gen)` (no ρ, λ = 0) |
|---|---|---|---|---|---|
| 0.02 | binary | 11.0 % [5.5] | 9.6 % [5.1] | 4.5 % [−0.8] | 3.4 % [−1.3] |
| 0.02 | graded | 15.2 % [9.0] | 14.5 % [8.2] | 5.8 % [−7.5] | 5.2 % [−17.9] |
| 0.05 | binary | **19.2 %** [11.4] | 15.7 % [3.1] | 2.1 % [−5.4] | −0.1 % [−13.4] |
| 0.05 | graded | **33.5 %** [16.5] | **32.4 %** [9.5] | 8.1 % [−41.8] | 4.8 % [**−118.5**] |
| 0.10 | binary | **31.2 %** [21.6] | **27.3 %** [1.2] | −3.5 % [−24.8] | −8.1 % [−66.0] |
| 0.10 | graded | **58.0 %** [24.7] | **53.0 %** [14.3] | 12.0 % [−226] | −4.1 % [**−931**] |

So the IS weight carries most of the gain. Without it, the energy proxy can be 10.3x worse than the best `(γ, λ)` (−931 %). That
finding drives the spec: the energy rule is used only with the current `w`.

**(d) Binary success caches** (`X = omega A' S`, scaled exact weight `omega = J_k ρ_k`, constant `A'`; same ages). The comparator is the
better of (i) IS-corrected `e^{-λk}` with the best `λ` and (ii) the age-only **freshest vertex without correction**. (ii) is unbiased
because age is ancillary: `E[omega S | k] = grad J` at every `k`, tested exactly.

| s^2 | oracle `omega sqrt(W_cur)` | stale `sqrt(W_gen) e^{-λ*k}` | stale `sqrt(W_gen)` | `omega sqrt(W_gen)` | vertex beats IS-λ |
|---|---|---|---|---|---|
| 0.02 | 1.7 % [0.3] | −1.7 % [−5.9] | −2.0 % [−6.0] | 1.0 % [−0.6] | 16/16 |
| 0.05 | 1.9 % [0.3] | −7.5 % [−20.0] | −10.0 % [−36.2] | −0.1 % [−49.9] | 16/16 |
| 0.10 | 1.9 % [0.5] | −20.4 % [−55.3] | −23.5 % [−58.3] | −0.8 % [−80.0] | 16/16 |

At `k = 0` the weight `omega = J` is constant (tested), so freshest-first is already `omega`-optimal. Within the freshest age, energy IS
cuts a median 5.1 % [1.6, 62.7]. **The 20 % target is not met on binary success caches.** Under the `adv_only` default no selection
happens anyway.

**(e) Production-shape synthetic pool** (MODEL, not data): N = 4096 rollouts, G = 8, `J ~ Beta(0.7, 0.7)`, LOO advantages,
`L ~ logN(log 900 + 0.4 (1-R), σ_L)` clipped to [64, 8192], `W = L * logN(log 0.05, σ_e)`. Pool second moments with `|mu|^2 := 0`,
which is conservative by P5. Means over 5 seeds:

| σ_L | σ_e=0 | σ_e=0.5 | σ_e=0.8 |
|---|---|---|---|
| 0.5 | 6.5 % (cf. 6.1 %) | 11.9 % (11.8 %) | 19.7 % (19.9 %) |
| 0.7 | 11.8 % (11.5 %) | 16.8 % (16.9 %) | **24.2 %** (24.6 %) |
| 0.9 | 17.0 % (18.3 %) | **21.8 %** (23.3 %) | **28.8 %** (30.4 %) |

Values in parentheses are the closed form `1 - e^{-(σ_L^2+σ_e^2)/4}`. So the target holds in production iff the within-class
log-sd of the energy is at least about 0.95. That is plausible for long-CoT rollouts, but it is **not established here**: `W` must be
logged to decide.

**(f) Cost of the floor** (TrCov increase against the pure rule, median (max) over 32 instances): eps = 0.05 gives 0.3 % (1.9 %);
**0.1 gives 1.0 % (6.4 %)**; 0.2 gives 2.8–3.7 % (16–21 %); 0.3 gives 5–8 % (32–41 %). With a stale-W proxy the floor even helps
slightly (median −0.3 %).

#### 1.3 Worst cases (target 1)
* Proxy without the IS weight: unbounded (P4.2 example); measured 10.3x the best `(γ, λ)` on (c).
* Any proxy: `<= (1+κ)^2/(4κ)` times optimal (Kantorovich), and `<= 1/eps = 10x` uniform with the floor.
* `|A_stored|^γ`, `γ > 0`, on success caches: biased (zero priority on `A_stored = 0`, P1).
* Priority sampling at m = 1: infinite variance. At m = 2: 1.1–1.9x HH.
* Tiny pools (`N ~ m`): the selection variance is a `(1-1/N)/m` fraction of the total. Using all entries is better.

#### 1.4 Defaults and use

```
EPS_MIX = 0.1;  SELECT_METHOD = "auto" (priority iff m >= 2 and m^2 >= N, else HH with merged duplicates)
pi = |A w| sqrt(W)  with CURRENT w and W (W from e1 score_energy of the current forward)
use:  (i)  backward subsampling of fresh rollouts (w = 1, W free from the trainer's log-prob forward): exact, 20-45 % below
           uniform subsampling on (a);
      (ii) is_scaled replay pools only when the pool is forwarded under the current theta;
      never: the stale proxy without w;  binary success caches (keep freshest-first / adv_only);
             replay selection from stored (pre-forward) data, which is the stale proxy (T1'')
```

---

### 2. Target 2 — bias-budgeted entropy gate

#### 2.1 Gate
Per token: `C_t = A_t (log p_t + H_t)` (the "nat" statistic). `cost_t = |A_t| |s_t| / N`, with `|s_t| = sqrt(w_t)` and
`w_t = 1 - 2p_t + |p_t|^2` computed in the forward pass. This is **exact** in the logit metric, so the forward-computable proxy is not
an approximation there. The candidates are `C_t > 0`, `cost_t > 0`, in key order: "stat" (`C` descending, the default) or "ratio"
(`C/cost` descending), with a stable index tie-break. The gate detaches the **longest prefix** with `sum cost <= ρ |ghat|`. The
comparison is exact-arithmetic `<=`, implemented as `<= B(1+1e-12)`; LOO lattices create exact ties `cost == budget`. Sharding uses
per-shard budgets `B n_s/n`, which sum to `B` exactly, so zero wire is needed.

**Theorem B1 (pathwise).** `D = U - U_gate = (1/N) sum_T A_t s_t` satisfies `|D| <= sum_T cost_t <= ρ |ghat|`. Hence
`<U_gate, ghat> >= (1-ρ)|ghat|^2`, `angle(U_gate, ghat) <= asin ρ` (5.74° at 0.1), and `|U_gate| ∈ [1-ρ, 1+ρ] |ghat|`.
In parameter space the per-token vectors are `J_t^T s_t`. With `|J_t^T s_t| <= Λ_t |s_t|`, pass `tok_scale = Λ_t` and `g_norm = |ghat_θ|` in the
same metric. Practical proxy: `|h_t|` with the unembedding-gradient norm. That covers the unembedding block only, and a lagged
`g_norm` makes it a proxy, not a certificate.

**What a deployable gate can compute before the backward (the answer to `cx4`).** The token costs `|A_t||s_t|` (logit metric) are forward-computable. A
valid `g_norm` is **not**: the forward-computable logit-stack norm is an *upper* bound on `|ghat|` up to the Jacobian norm, which is the wrong
direction for a budget (B1'). The exact, deployable certificate is the **unembedding block**:
* the token vector there is `(A_t/N) s_t h_t^T`, of norm `|A_t||s_t||h_t|/N` (forward-computable: `tok_scale = |h_t|`);
* `ghat_E` is the first GEMM of the normal backward. After its (already required) all-reduce, take `g_norm = |ghat_E|`, gate with the zero-wire shard budgets, and subtract the detached rank-`|T|` terms (an all-gather of `|T|(V+d)` floats);
* the trunk backward then runs on the gated logit gradients.

This certifies the unembedding block only and adds one synchronisation point. A lagged or per-shard `g_norm` makes the gate an uncertified regulariser knob.

**Theorem B2 (expectation).** `E U_gate = grad J - E D` and `|E D| <= E|D| <= ρ E[|ghat| 1_fire]`, so
`<E U_gate, grad J> >= |grad J| (|grad J| - ρ E[|ghat| 1_fire])`. The exact necessary-and-sufficient condition for no reversal is
`<E D, grad J> < |grad J|^2`. In a batch, `E|ghat| ≈ |grad J| sqrt(1 + 1/SNR_N)` with `SNR_N = N |grad J|^2 / tr Σ_1`, so `ρ` is safe
whenever `SNR_N > ρ^2/(1-ρ^2)`: 0.0101 at `ρ = 0.1`, 0.33 at `ρ = 0.5`.
**Tightness (NUMERICAL):** at high SNR the measured proj equals the bound to two digits, e.g. 0.80 against 0.80 and 0.50 against 0.50 (§2.2 (c)).
*Literature (via `lit4`):* this is the "budget relative to the stochastic gradient" case that Ajalloeian & Stich (arXiv 2008.00051, Remark 1)
call weaker. Their Assumption 4, `|b|^2 <= m |grad f|^2 + ζ^2` with `m < 1`, holds here only with `m = ρ^2`, `ζ^2 = ρ^2 trCov`. A budget against
an unbiased `|grad J|^2` (the cross-fitted `<ghat^(1), ghat^(2)>` of independent halves, or McCandlish et al. arXiv 1812.06162 eq. A.2) is follow-up 2.

**Theorem B3 (MSE).** `|U_gate - grad J| <= |ghat - grad J| + ρ |ghat|` pathwise. By Minkowski,
`sqrt E|U_gate - grad J|^2 <= sqrt E|ghat - grad J|^2 + ρ sqrt E|ghat|^2`, which also bounds `TrCov(U_gate)`.

**Theorem B4 (exact trade-off).** The first-order (vanilla logit-step) entropy benefit of any gate is `b = -<grad H, E D>`.
Write `grad H = h_u u + h_⊥`:

```
b = <grad H, -u> (1 - proj) |grad J|  -  <h_⊥, E D>.
```
For K = 2 the tangent space `{v : sum v = 0}` is one-dimensional, so `h_⊥ = 0` and `b = (1 - proj) |grad J| <grad H, -u>` **for every gate**.
A reversal-free gate (`proj >= 0`) therefore has `b <= |grad J| <grad H, -u>`. On cx3's instance that is **5.46 %** of the
fraction gate's benefit. For K >= 3, a safe benefit beyond this can only come from bias orthogonal to `grad J`.
*Test:* `test_e13_k2_exact_tradeoff_identity_and_safe_benefit_cap` (5 gates, < 1e-14).

**Theorem B5 (impossibility near flat rewards).** Fix any gate rule. For binary rewards, `b(q) = E_q D` is a polynomial in the
reward means `q`. Suppose `b(q0) != 0` at a flat point (`grad J(q0) = 0`). Since `grad J(q0 + δe) = δ π∘(e - π·e)` ranges over the
whole tangent space, choose `e` with `grad J ∥ b(q0)`. Then `<E U_gate, grad J> = -δ |b(q0)| |π∘(e - π·e)| + O(δ^2) < 0`, so
`proj ~ -c/δ -> -∞`. Since `b = -<grad H, E D>`, any gate with a nonzero expected entropy effect at a flat point has `b(q0) != 0`, and so
**no entropy gate is uniformly first-order direction-safe**. A fixed `ρ` only shrinks the reversal region to `|grad J| < ρ E|ghat|`.
*Test:* at `ρ = 0.1`, `proj · δ = -0.00777 / -0.00786 / -0.00787` at `δ = 1e-4 / 1e-5 / 1e-6`.

#### 2.2 Measurements

**(a) cx3 instance** (`π = (0.9, 0.1)`, `q = (0.51, 0.49)`, G = 4; exact; budget gates without a cap; "ratio" coincides with "stat" here).
Because `sum cost/|ghat|` is rational on this lattice, proj is a step function of `ρ` (breakpoints 0.05, 0.1, 0.2, 0.3, 0.45, 0.6, 0.9, …;
tie-inclusive at the breakpoint; `builder` flagged that the quoted `ρ = 0.1` sits on one):
* +1 on (0, 0.05);
* +0.9730 on [0.05, 0.1);
* **+0.2341 on [0.1, 0.2)**;
* −0.0189 on [0.2, 0.3);
* −0.0290 on [0.3, 0.45);
* −0.8092 on [0.45, 0.6);
* −0.8194 on [0.6, 0.9);
* below −10.9 from 0.9 on.

`cx4` confirmed these values through `impl/e13 budget_gate`. A search at B = 1, ρ ∈ {0.1, 0.15, 0.19}, over about 400 random bandits (K ∈ {2,3},
G ∈ {4,5}, reward gap >= 0.05, exact enumeration) found **0 reversals**. At ρ < 0.2 and B = 1 the only reversals known are the near-flat ones
of B5. That is NUMERICAL, not a theorem; B2 is the proven statement. cx4's earlier "< 0 for every ρ >= 0.1" mixed in the skip-and-continue
variant and B = 2, and is withdrawn for B = 1.

The table gives the values at the listed `ρ`:

| gate | proj | entropy benefit kept | TrCov ratio |
|---|---|---|---|
| fraction 1 of 4 (e3) | **−17.3236** | 1 | 0.522 |
| budget ρ = 0.05 | +0.9730 | 0.0015 | 1.002 |
| **budget ρ = 0.10** | **+0.2341** | **0.0418** (cap 0.0546) | 1.054 |
| budget ρ = 0.20 | −0.0189 | 0.0556 | 1.066 |
| budget ρ = 0.50 | −0.8092 | 0.0987 | 1.038 |
| budget ρ = 1.00 | −11.8528 | 0.7014 | 0.535 |

Two groups (B = 2, exact): fraction gate −19.03. Budget "stat": +0.923 / +0.386 / −0.241 / −1.974 at ρ = 0.05 / 0.1 / 0.2 / 0.5. Budget "ratio": +0.891 / +0.305 / −0.244 / −2.107.
20-point gap (`q = (0.6, 0.4)`): fraction gate −1.149. Budget "stat": +0.998 / +0.944 / +0.921 / +0.816 at ρ = 0.05 / 0.1 / 0.2 / 0.5.

**(b) Random bandits** (60 instances, K ∈ {2,3,4}, G = 4, exact; fraction cap 1/4 on all gates):
* Random rewards: the fraction gate reverses in 11/30 (min −1.89). The budget gate has no reversal at ρ <= 0.5 (min proj +0.58) and keeps a median 0 / 0 / 2 % / 17 % of the benefit at ρ = 0.05 / 0.1 / 0.2 / 0.5.
* Near-flat rewards: the fraction gate reverses in 15/30 (min −41.2). The budget gate has no reversal at ρ <= 0.2 (min +0.08), but 15/30 at ρ = 0.5 (min −13.2).
* The bound B2 holds on every instance and `ρ` (asserted).

**(c) Paper fraction r = 2e-3, large batch** (MC; 2000 / 400 batches; G = 8; SE in brackets):

| instance | N | `|gJ|/E|ghat|` | fraction gate | ρ = 0.05 | **ρ = 0.10** | ρ = 0.20 | ρ = 0.50 |
|---|---|---|---|---|---|---|---|
| (c) gap .002 | 1024 | 0.046 | −7.49 (.01) | +0.99, kept 0.1 % | **+0.46 (.03)**, 6.4 % | −1.54, 30 % | −8.09, 107 % |
| (c) gap .002 | 8192 | 0.130 | −7.65 (.01) | +0.85, 1.7 % | **+0.50 (.03)**, 5.8 % | −0.28, 15 % | −2.59, 42 % |
| gap .02 | 1024 | 0.424 | +0.14 | +1.00 | **+0.94**, 7.4 % | +0.72, 33 % | +0.02, 115 % |
| gap .02 | 8192 | 0.895 | +0.13 | +0.97 | **+0.92**, 9.6 % | +0.80, 23 % | +0.47, 61 % |
| gap .2 | 1024 | 0.999 | +0.91 | +0.97 | **+0.92**, 85 % | +0.82, 195 % | +0.52, 526 % |
| gap .2 | 8192 | 1.001 | +0.91 | +0.95 | **+0.90**, 105 % | +0.80, 212 % | +0.50, 535 % |
| K = 3 | 1024 | 0.721 | +0.82 | +0.98 | **+0.92**, 43 % | +0.79, 114 % | +0.41, 323 % |
| K = 3 | 8192 | 0.970 | +0.81 | +0.96 | **+0.91**, 47 % | +0.82, 98 % | +0.54, 249 % |

"Kept" means expected first-order entropy benefit relative to the fraction gate (no cap, so it can exceed 1). The gate **scales itself**:
it detaches almost nothing when the signal is weak, which is where the fraction gate reverses, and at high SNR it detaches as much as
or more than the fraction gate while keeping `proj >= 1 - ρ`. "Ratio" order keeps 1.0–2.2x more benefit per unit of bias at K = 3
with slightly lower proj.

#### 2.3 Defaults
`RHO_GATE = 0.1`, `GATE_ORDER = "stat"` ("ratio" optional), `omega = 0`, `frac_cap = None`. Off, `ρ <= 0`, or a non-finite or zero
`g_norm` gives a bit-identical output. The gate remains an **entropy regulariser with a relative bias budget**, not a variance or
direction device. P1–P3 are its certificates; B5 is why no certificate can be uniform.

---

### 3. Spec delivered to `builder`
Five messages: target 1, target 2, then clarifications (order "stat", required `tok_energy`, ratio-order number corrected to +0.2341
with prefix semantics), the m = 1 guard, and the "auto" rule with merged HH duplicates and the tie-inclusive budget.
* `energy_select(A, W, w, m, eps=0.1, method="auto", seed)` returns `(sel, mult, info)`; the loss coefficient is `A w mult`.
* `budget_gate(coef, logp, ent, tok_energy, g_norm, rho=0.1, order="stat", mask, shard, omega, tok_scale, frac_cap, n_norm, on)` returns `(coef', detached, info)`.

**Cross-check of the builder's `impl/e13_energy_replay_gate.py` (04:27 version)** against these references (run by me; not part of the test file):
* `budget_gate` reproduces the exact cx3 projections +0.9730 / +0.2341 / −0.0189 / −0.8092 / −11.8528 at ρ = 0.05 / 0.1 / 0.2 / 0.5 / 1.0, and P1 holds on every outcome.
* `energy_select`'s `q`, the priority `sel` / `mult` (fixed-`u` stub) and the HH `mult` agree to 6e-17.

Open at that version (sent to the builder): the default should be `"auto"` rather than `"priority"`; HH duplicates should be merged; the docstring's "9.3x" should read 10.3x;
and the docstring should warn never to pass the logit-stack norm as `g_norm` (B1'). The builder's scaffold for stored-data replay selection was removed (T1'').

### 4. Follow-ups (each with a measurable gain)
1. **Energy-IS backward subsampling of fresh rollouts** (train backward on `m` of `N`, exact unbiased, `W` free from the log-prob
   forward). The backward is about 2/3 of step time, so `m = N/2` targets **>1.15x wall time**. Against uniform subsampling the TrCov cut
   is a median 20–45 % on (a), above the 20 % bar. Also needs a measured `σ_W` of real rollouts (P5 decides the cut against `|A|^γ`).
2. **SNR-adaptive budget** `ρ_t = ρ0 min(1, max(0, <ghat_A, ghat_B>)/(|ghat_A||ghat_B|))` from two independent group halves. It targets the
   B2 failure region `|grad J| < ρ E|ghat|`. Gate: zero reversals on the near-flat set at ρ0 = 0.5 (now 15/30), while keeping >= 80 % of
   the fixed-ρ benefit at high SNR.
3. *(Registry option 3, optional.)* Difficulty-gated replay mixture `g(α) = (1-α) g0 + α g1` with the AIS plug-in
   `α* = |b0|^2/(|b0|^2 + s1^2)` (arXiv 2605.13907 Prop 1, via `lit4`). The bias is exactly `(1-α) b0`. `α*` must be cross-fitted, because the
   plug-in `|b0|^2` is biased upward by its own noise. Gain criterion: >= 20 % MSE cut against `adv_only` on the F9 contexts.
4. **Orthogonalised entropy gate (K >= 3)**: rank tokens by their entropy benefit orthogonal to a cross-fitted `grad J` estimate (B4:
   only `h_⊥` gives a reversal-free benefit). Target >= 2x the benefit of "stat" at equal proj on (c) K = 3.

### 5. Files
* `scratch/coord-3/wave4/e13/PART_E13.md` (this file)
* `scratch/coord-3/wave4/e13/test_e13_priority_gate.py` (14 tests, 1.15 s)
* `scratch/coord-3/wave4/e13/work/` (exploration scripts behind the tables: `worlds.py`, `explore_t1.py`, `explore_t1b.py`,
  `explore_t1c.py`, `explore_t1d.py`, `explore_t1e.py`, `gate_lab.py`, `explore_t2.py`, `explore_t2b.py`, `explore_t2c.py`)


# Part B — Implementation notes (impl/e11 and impl/e13)

*Merged from `scratch/coord-3/wave4/build/IMPL_NOTES.md`.*

## Wave 4 build notes: impl/e11 and impl/e13

The two modules are drop-in, final per the lead's decisions. Tests are in this folder; run them with
`pytest -q scratch/coord-3/wave4/build/` (56 tests).

| file | lines | tests | time |
|---|---|---|---|
| `impl/e11_tree_td_switch.py` | 131 | `test_impl_e11.py`: 29 | 0.7-1.0 s (0.9-1.4 s wall) at load average 5-9 |
| `impl/e13_energy_replay_gate.py` | 183 | `test_impl_e13.py`: 27 | 1.6 s (1.9 s wall) at the same load |

### E11: BLUP credibility tree TD (spec: e11-theorist)

```python
cf, cr, (pg, pv, Af, Ar) = tree_td_cred(parent, leaf, R, k=K_CRED, b_root=None, fmt="b64", pairs=True, g_min=G_MIN_CRED)
pg, pv, bF, bR, cnt, root, Rs = cred_pairs(parent, leaf, R, k, b_root, fmt, g_min)   # impl/e9 tree_pairs layout
```

**Node baseline.** n = number of other samples through the node, m = G - 1 - n. V and LOO come from impl/e9
`tree_pairs`, which is imported and never reads R_g.

    b = V + aL (LOO - V) + zb (b_root - LOO)
    aL = k (G-1) / (k (G-1) + m n)
    zb = k / (n + k)

* This is the same BLUP formula as the spec's sum form, written as a convex mix.
* The weights (1 - aL, aL - zb, zb) are all nonnegative.
* cr comes from the pairs; it is not zero on shared unary steps when k > 0.

**Constants.**
* K_CRED = 2. K_CRED = 4 is the option for late-decided-dominant workloads.
* G_MIN_CRED = 8: groups with G < 8 take b_root on every token, i.e. plain LOO by default. This is the k = inf path bit
  for bit, and for binary R it is also bitwise impl/e9 `advantages` in b64/b32. `g_min=0` disables it.
* An EWS root is opt-in through `b_root`.
* Cross-checks against a flat BLUP reference must pass `g_min=0`. Under the default guard, groups with G < 8 are
  deliberately plain LOO (e11-theorist's re-run differed by 0.83 until it did).

**Limits.**
* Scalar k = 0 with g_min <= 1 returns impl/e9 `tree_td` itself.
* k = 0 under the guard is bitwise on pairs and cf.
* k = inf or NaN gives b_root on every token.
* k < 0 raises `ValueError`.
* Per node, k may be a callable `k(cnt)` (safe by construction) or an array `k[v] = f(cnt[v])`; other contexts or
  earlier iterations are also allowed. Any other radix-node attribute (token depth, #children, leaf/internal) breaks
  exactness, because it depends on g's own continuation (`kills/KILL-E11-structural-k.md`, bias up to 1.4e-2
  |grad J|). Tests check that the callable form equals the count-array form bitwise, and pin the bias of depth-
  and children-based k (2.4e-3 and 7.5e-3 relative, against 1.7e-15 for count-based k).

**Not a no-regression rule.**
* The worst late context loses 4.1% at G = 8 and 6.0% at G = 16.
* The exact adversary costs 1.30x LOO at G = 8. The test pins it at G = 4 by multiset enumeration through this impl:

  | rule | MSE / MSE_LOO |
  |---|---|
  | k = 2 | 1.0845302 |
  | k = 4 | 1.0439641 |
  | tree_td | 1.5507220 |

  These match the theorist's independent quadratic form to 2e-13.

**Measured MSE / MSE_LOO** (theorist; B = 64; order early / late / endog / real):

| setting | tree_td_cred | impl/e9 tree_td |
|---|---|---|
| G = 8, k = 2 | 0.837 / 1.000 / 0.966 / 0.970 | 0.815 / 1.181 / 1.100 / 1.119 |
| G = 16, k = 2 | 0.752 / 0.991 / 0.931 / 0.942 | 0.739 / 1.141 / 1.029 / 1.059 |

**Tests.**
* The theorist's sum-form per-step oracle, < 1e-11, including per-node k.
* Exact unbiasedness: ordered tuples at G = 2 and multisets at G = 3, < 1e-12.
* Own reward bitwise unchanged in b64/b32/e7/f7.
* Derived (1,8,7) bound `|A^ - A| <= eps2 b + u_op(|A| + eps2 b)`.
* Edge cases and the g_min behaviour.

### E13: energy selection and bias-budgeted gate (spec: e13-theorist)

impl/e3 `replay`, `cov_gate`, `seq_logratio`, `KmaxGuard` and `replay_cost` are re-exported as the same objects:
adv_only, freshest-first, `allow_graded=False`, gate off.

#### energy_select

```python
sel, mult, info = energy_select(A, W, m, w=None, eps=EPS_MIX, method="auto", seed=0, gid=None, rng=None)
```

**Proposal.** q = (1 - eps) pi / sum pi + eps / Nnz, with pi = |A w| sqrt(W). EPS_MIX = 0.1.

**Methods.**
* "auto" (default), decided per gid pool: priority if m >= 2 and m^2 >= N_q, otherwise Hansen-Hurwitz (HH).
* Under "auto" or "priority", a pool with Nnz <= m returns the exact pool mean.
* "hh" is pure HH and equals `unique(rng.choice)` per pool. Duplicate draws are merged into unique rows with summed mult.
* Output rows are ascending.

**Guarantee.** `sum_sel mult X` is exactly unbiased for each pool's mean.

**Use.** It needs the current IS weight w and W from a forward under the current theta: backward subsampling, or a pool
that is forwarded anyway. The stale proxy is unsafe (TrCov up to 10.3x), and it is not for binary success caches.

#### budget_gate

```python
coef2, det, info = budget_gate(coef, logp, ent, tok_energy, g_norm, rho=RHO_GATE, order="stat", mask=None, shard=None,
                               omega=0.0, tok_scale=None, frac_cap=None, n_norm=None, on=True)
```

**Rule.**
* Detach the longest prefix, in key order, whose binary64 cumulative cost is at most B_s (1 + 1e-12), with
  B_s = rho g_norm n_s / n. RHO_GATE = 0.1. Ties are inclusive because they are mathematical in lattice cases.
* Order "ratio" uses an exact key, sign(A)(logp + H) / (|s| tok_scale).
* Per-shard cumulative sums are exact: a padded 2-D cumsum, or a per-shard loop when shards are very unbalanced.

**g_norm.** It must be the exact global |ghat| in the metric of cost. Never pass the logit-stack norm.

**Guarantees.**
* P1 holds pathwise: |U_gate - ghat| <= rho |ghat|.
* The gate is not direction-safe in general: it can reverse when |grad J| < rho E|ghat|.

**Fail-closed behaviour.** A NaN cost never detaches. A +inf cost ends that shard's prefix and nothing else.

**Pins** (cx3 instance, "stat"). The projection is a step function of rho; the tests check interior points and
breakpoints.

| rho | projection |
|---|---|
| 0.07 | 0.9730 |
| 0.15, and the breakpoint 0.1 | 0.2341 |
| 0.25, and the breakpoint 0.2 | -0.0189 |
| 0.5 | -0.8092 |
| B = 2, stat | 0.3861 |
| B = 2, ratio | 0.3047 |

**Tests.**
* HH over all N^m outcomes (exact).
* The exact priority identity E[c_j | u_-j] = 1, integrated over u_j.
* Backward subsampling exactly unbiased on a tabular softmax.
* The "auto" rule, including a mixed-pool call.
* (1,8,7) storage: exactly unbiased for the stored X; the target moves by <= ((1+u)^2 - 1) mean|X|.
* Gate oracle by loops on both cumsum paths.
* P1 on every enumerated outcome.
* Fail-closed checks, and guards bitwise at N = 1024 to 32768.

### FLOPs and bytes, N in {1024 .. 32768}

Setup: G = 8 random radix forests (K = 2, L <= 10). Score pass = (6V + 2) N Lbar with V = 131072, Lbar = 1024. The gate
runs on N Lbar tokens.

| N | radix nodes | pairs P | tree_td flops | cred extra (28 P) | cred / score pass | energy_select flops | gate flops | gate / score pass | cred bytes (64 P) | select bytes (32 N) |
|---|---|---|---|---|---|---|---|---|---|---|
| 1024 | 1756 | 2996 | 34872 | 83888 | 1.44e-07 | 25600 | 3.67e7 | 4.45e-05 | 191744 | 32768 |
| 2048 | 3509 | 5977 | 69624 | 167356 | 1.44e-07 | 53248 | 7.55e7 | 4.58e-05 | 382528 | 65536 |
| 4096 | 7009 | 11985 | 139420 | 335580 | 1.44e-07 | 110592 | 1.55e8 | 4.70e-05 | 767040 | 131072 |
| 8192 | 14141 | 24105 | 280400 | 674940 | 1.45e-07 | 229376 | 3.19e8 | 4.83e-05 | 1542720 | 262144 |
| 16384 | 28190 | 48129 | 559773 | 1347612 | 1.45e-07 | 475136 | 6.54e8 | 4.96e-05 | 3080256 | 524288 |
| 32768 | 56457 | 96403 | 1120946 | 2699284 | 1.45e-07 | 983040 | 1.34e9 | 5.09e-05 | 6169792 | 1048576 |

Measured NumPy host time (µs, one core; `bench.py`). Groups are 8 rows and m = 4. The gate is measured at 16 tokens per
sample with 8 shards.

| N | tree_td | tree_td_cred | energy_select auto (priority) / hh | cov_gate | budget_gate |
|---|---|---|---|---|---|
| 1024 | 834 | 1279 | 318 / 247 | 2135 | 2814 |
| 8192 | 4804 | 6323 | 1509 / 998 | 18477 | 24787 |
| 32768 | 21734 | 28335 | 6802 / 3392 | 97736 | 125589 |

### Zero regression at N = 1024

* **Bit-identical fallbacks.**
  * Groups with G < 8 are plain LOO.
  * Scalar k = 0 with g_min <= 1 returns impl/e9 `tree_td`.
  * `energy_select` changes nothing unless it is called.
  * `budget_gate` returns `coef` itself when off, when rho <= 0, or when g_norm <= 0 or is non-finite.
  * impl/e3 paths are the same objects.
  * These are tested at N = 1024 to 32768 with non-divisible sizes.
* **Statistics.** E11 is not a no-regression rule; the worst case is pinned above.
  * The late ratio of 0.99-1.00 at G >= 8 holds in the E9 world only.
  * On realistic late-decided batches it is 1.02-1.07x LOO (`kills/KILL-E11-batch-late-no-loss.md`). That is still
    3.6-6x below impl/e9 tree TD's late excess (1.16-1.30).
  * k = 4 roughly halves that loss.
* **Cost.** All costs are O(pairs) or O(N log N), with no N crossover. They are about 1.4e-7 (E11) and 5e-5 (gate) of
  the score pass.
