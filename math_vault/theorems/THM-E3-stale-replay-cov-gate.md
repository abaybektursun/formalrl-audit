# THM-E3 — Stale replay into all-zero groups and covariance gates: exact expectation, sharp truncation bias, freshest-first selection, entropy trust region

**Problem:** E3 (Track E, priority 0), `PROBLEMS.md` / `REGISTRY.json`. **Coordinator:** `math-swarm-3-stochastic-dynamical`.
**Drop-in implementation:** `impl/e3_stale_replay_cov_gate.py` (also used by `impl/e9_estimator_toolkit.py`).
**Machine verification:** `verify/test_thm_e3_stale_replay_cov_gate.py`. Parts: theory (exact enumeration, closed forms against
quadrature, binary64 < 1e-13), precision (fp32 / (1,8,7) / e4m3), and the implementation against naive binary64 loop oracles.

This summary states the specification, what is proven, what was refuted, and what is open. Part A is the full theory, Part B the
floating-point analysis. Test names cited inside the parts are unchanged in the merged verification file. File paths inside the parts
refer to the working copies under `scratch/coord-3/wave3/`.

## S.1 Specification (copy-paste; Part A §6)

Context `q` with `G` fresh samples. The group is **degenerate** (`D`) when every reward is 0; then the leave-one-out update is exactly
0. A cache holds earlier trajectories of the same context, each with its staleness `k`, its fp32 old log-probabilities and a
trajectory-independent success estimate `JHAT`.

```
default  REPLAY_MODE = "adv_only"   # allow_graded = False: replay (both modes) is a bit-identical no-op on non-binary contexts;
                                    #   allow_graded = True opts into the pass@G-bonus objective of T1.5
                                    # degenerate group with a cached success: inject no score term; push the G fresh failures
                                    #   down with beta = min(m/(G+m-1), JHAT)  (JHAT = 0 for an empty counter, never 0/0)
opt-in   REPLAY_MODE = "is_scaled"  # inject m = 2 freshest entries with k <= K_MAX (2 with the LOO-rate JHAT, 4 with a tracked
                                    #   estimate), weight omega = exp(min(ell + log JHAT, log 2)), ell = sum_t (lp_new - lp_old)
                                    #   from fp32 log-probs with per-token differences summed pairwise in fp32;
                                    #   staleness guard Var_cache(ell) <= 0.3574 (two-pass fp32) plus the hard cap K_MAX;
                                    #   report n_truncated (0 => this batch is exactly untruncated)
never    the naive ratio p_theta/p_old with a success cache; (1,8,7) log-probs; token-level / PPO ratios for injected samples
gate     GATE_ON = False; when on: score C_t = A_t (log p_t + H_t), detach exactly floor(2e-3 * n_tokens) tokens with C_t > 0,
         ties broken by index, per shard (zero wire)
guard    no degenerate group (or no eligible entry, or gate off) => output bit-identical to the base estimator
precondition  generator and trainer compute logits at the same precision (Part B: a bf16/fp32 mismatch alone makes 55-81 % of
              sequences hit the cap at zero staleness)
```

## S.2 Status of every claim

| Claim | Status | Where |
|---|---|---|
| "Injecting stale samples into degenerate groups is unbiased" | **REFUTED**: the mean always moves by `P0^G Gamma` | A §2, T1 |
| Exact expectation of the replay-augmented update (any cache law, any detached weight, both baseline variants) | proven | A T1 |
| With exact (or scaled) sequence weights: a positive multiple of `grad J_q` per context; across contexts the exact gradient of `sum_q Phi_q(J_q)`, `Phi_q` increasing and concave (emphasis on hard contexts) | proven | A T1.1, T1.4 |
| Replacement variant reproduces arXiv 2610.11128 Prop D.2 at `k = 0` and AR3PO advantage-only reuse at `a = 0` | proven | A T1.3 |
| "Advantage-only replay is direction-safe" for graded rewards | **REFUTED** (found by `cx3`): with graded rewards the push is `E[beta] P0^(G-1) grad P(R>0)`, not `grad J`; on a safe/risky bandit (`G = 4`, `eps = 0.499`) `<E U, grad J>/|grad J|^2 = -5.66`, with or without the JHAT cap. The default replay is therefore restricted to binary rewards, where T1.3 / R1-beta give direction-exactness | `kills/KILL-E3-replay-unbiased-up-to-staleness.md` part 2 |
| With a frozen cache, the advantage-only field is exactly `grad[J + (b/G)(1 - P(R=0)^G)]` (a pass@G bonus): a monotone transform of `J` for binary rewards; a different objective for graded rewards, whose maximiser loses at most `b/G` in `J` (1/16 at `G = 4`) | proven | A T1.5 |
| Exact second moment; signal-to-noise additivity (a correctly scaled direction-exact replay term never hurts) | proven | A T1.2, F0 |
| Truncated sequence IS: exact bias `-E[(rho - cbar)^+ f]`; sharp chi^2 frontier `B(c, chi2)` (attained); TV bound | proven | A T2a |
| Token-level / PPO ratios are biased at first order in staleness | proven (formula); constant numerical | A T2b |
| No-ratio replay of stale successes has mean `grad log J - grad KL(nu_old || nu_theta)` | proven | A T2c |
| Conditioning on success amplifies TV by `1/max(pi(C), mu(C))` (tight) | proven | A T2d |
| Selection: hard rules beat soft; freshest-first optimal *when* signal falls and variance rises with staleness; `|A|^gamma` carries no information for binary success caches and is objective reshaping for graded rewards | proven | A F1–F5 |
| "Freshest-first is always optimal" | **REFUTED** as a general rule (found by `cx3`): on a 3-action bandit stale success caches are better IS proposals (SNR x1.23 / 1.46 / 1.86 at `k = 1 / 2 / 4`); the hypothesis of F3 can fail. Freshest-first is kept only as the safe rule for opt-in IS under the hard `K_MAX`; the advantage-only default never uses staleness | A F7 |
| Variance-optimal IS-corrected selection weight is proportional to `sqrt(E|X|^2)`, i.e. `|A| |S| w`; `|A|^gamma` is misspecified (fitted `gamma*` 2.18 / 0.36); rank by score energy `sqrt(W)` | proven | A F10 |
| Log-normal staleness model (Black–Scholes form of the truncation bias) | proven; truncated-SNR monotonicity numerical | A F6 |
| Old staleness guard (`Var log rho`) for a success cache | **CORRECTED** (counterexample: relative bias 0.28 / 0.75 at `k = 2 / 4`) | A §4b |
| Corrected guard (scaled weight + cache-law variance): zero truncation bias on all 855 tested passing pairs | proven construction; validity numerical | A §4b |
| No log-variance or finite-sample guard can be uniformly valid | proven (impossibility) | A R1-imp |
| Covariance gate is a history reweighting (THM-E2 Lemma B0) | **CORRECTED**: token-and-reward reweighting, biased; exact expected update given | A G0 |
| Gate = first-order entropy trust region; bounded change `sqrt2 r max|A|` (absolute bound only); KL-Cov penalties vanish on-policy | proven | A G1–G5 |
| "The covariance gate is direction-safe" | **REFUTED** (found by `cx3`): detaching 1 of 4 tokens gives `<E U_gate, grad J>/|grad J|^2 = -17.32` at `pi = (0.9, 0.1)`; at flat rewards (`grad J = 0`) the gated update is nonzero and entropy-increasing; variance can rise 1.21x. The gate is an entropy regulariser with an absolute bias budget, off by default | A G7 |
| Entropy guarantee beyond first order or under Adam | **open** | A G6 |
| Precision: decide on fp32 log-ratio before rounding (0 flips in 1e6); certified top-k for the gate; two-pass guard variance | proven | B |

## S.3 Gates

* **Gate 1 (proof).** Part A (exact expectations, variance, bias for every estimator), Part B (rounding).
* **Gate 2 (tests).** Exact enumeration on tabular softmax sequence policies with a stop action; closed forms against quadrature;
  precision tests in fp32, (1,8,7) and e4m3; the implementation against naive loops (< 1e-11) and exact expectations (< 1e-13).
* **Gate 3 (cost).** Extra forward tokens `N f_D m/G` (0 when no group is degenerate). At `G = 8`, `m = 2`, `f_D = 0.25` that is
  64 / 128 / 256 / 512 / 1024 / 2048 extra tokens at `N = 1024 … 32768`. Ratio work is 2 flops per injected token plus 1 exp per entry.
  The cache stores 4 B per cached token plus 8 B per entry. The gate costs 2 flops per token plus `O(N)` selection, with zero wire
  scalars (per shard). Zero regression at `N = 1024`: the untriggered path is bit-identical (tested at `N = 1024 … 32768`).
* **Gate 4 (drop-in).** `impl/e3_stale_replay_cov_gate.py` (161 lines). JSON cost table: `benchmarks/e3_replay/complexity.json`.

## S.4 Prior art (sources opened by the literature scout; `notes/coord-3/literature/LIT-E3-E5-E9.md`)

* arXiv 2610.11128 (App. D, Prop D.2/D.3): the fresh-case field for success injection into all-fail groups (std-normalised). Part A
  T1.3 reproduces its leave-one-out version at `k = 0`. Staleness, the cross-context objective, the truncation frontier and the
  selection results are new here.
* AR3PO (arXiv 2509.25808): advantage-only reuse, the `a = 0` corner of T1.3 and the default here.
* Clip-Cov / KL-Cov (Cui et al., arXiv 2505.22617): definitions quoted exactly in Part A §5; these masks depend on the action, hence
  the G0 correction. M2PO and IcePop masks are of the same kind.
* The chi^2 truncation frontier is attributed to Scarf / Lo by the scout from memory (**unverified attribution**; the formula is
  proven here).
* ExGRPO's unbiasedness theorem does not cover its own group-mean advantages (Part A T1.3).

## S.5 Refuted claims (see `kills/`)

* `kills/KILL-E3-replay-unbiased-up-to-staleness.md` (by `cx3`): replay is biased already at `k = 0` (relative bias 0.47 unconditional / 2.07 success cache), and including injected samples in the baseline does not keep unbiasedness (advantage-only with variant W: 4.6 % / 20.4 % bias, and a direction change for graded rewards).
* `kills/KILL-E3-cov-gate-sign-and-variance.md` (by `cx3`): the covariance gate can reverse the expected-update sign (-10.46 batchcov, -17.32 nat) and can increase variance.
* `kills/KILL-E3-priority-gamma-one.md` (by `cx3`): `|A|^gamma` with `gamma = 1` is not MSE-optimal (IS-corrected `gamma = 2` beats it by 2.4x; `gamma = 0` wins in another world); optimum `q* ~ p |A| |S|`; fresher is not always better.
* Inside Part A: "stale injection is unbiased" (T1), the success-cache staleness guard (§4b), "the covariance gate is a history
  reweighting" (G0), "the gate is direction-safe" (G7), "freshest-first is always optimal" (F7), "prefer the log-domain clip test"
  (Part B, corrected).

---


# Part A — Theory

*Merged from `scratch/coord-3/wave3/e3/PART_E3.md`.*

## PART E3 — Stale replay into degenerate groups: exact gate algebra, ratio truncation frontier, priority rules, covariance (entropy) gates

**Problem:** E3 (Track E, `PROBLEMS.md`). **Coordinator:** `math-swarm-3-stochastic-dynamical`, wave 3, worker `e3-theorist`.
**Machine verification:** `scratch/coord-3/wave3/e3/test_e3_replay.py` has 26 tests and runs in about 2.5 s. It uses exact enumeration on tabular softmax sequence
policies with a stop action, closed forms checked against `scipy.integrate.quad`, complex-step derivatives, and binary64 identities
to below 1e-13. One (1,8,7) experiment uses `verify/float_formats.py`. No identity is checked by Monte Carlo.
**Reused results:** THM-E1 Thm 1 (valid baselines), THM-E2 Lemma B0/B0' (reweighting lemmas).

---

### 0. Verdicts

| # | Claim | Verdict | Test |
|---|---|---|---|
| T1 | Exact expectation of the replay-augmented group estimator (any cache law, any detached weight, both baseline variants) | **PROVEN** | `test_e3_t1_gate_algebra_exact` |
| T1.1 | With exact sequence IS the update is a positive multiple of `grad J_q` per context. Across contexts it is the exact gradient of `sum_q Phi_q(J_q)`, `Phi_q` increasing and concave | **PROVEN** | `..._objective_transform_shared_params` |
| T1.2 | Exact second moment: the added part is `P0^G E[|U_D|^2 | D]`, closed form for a success cache | **PROVEN** | `..._second_moment_exact` |
| — | "Injecting stale samples into degenerate groups is unbiased for `grad J`" | **REFUTED** as stated: the mean changes by `P0^G Gamma + ...`. The correct statement is direction exactness per context (T1.1) | T1 tests |
| T2a | Truncated sequence IS: exact bias `-E_c[(rho-cbar)^+ f]`; `|bias| <= M min(TV, B(cbar, chi2))`, where `B` is the Scarf/Lo sup (attained) and `B <= chi2/(4(cbar-1))`; second moment `<= M^2 min(cbar, 1+chi2)` | **PROVEN** | `test_e3_t2_truncation_bias_bounds_and_tightness`, `test_e3_addendum_scarf_bound_attained_and_lp_sup` |
| T1.5 | **Graded rewards.** The advantage-only push-down (frozen cache) is the exact gradient of `Psi = J + (b/G)(1 - P(R=0)^G)`, a pass@G(R>0) bonus. It can reverse `<E U, grad J>` (cx3: -5.66 at eps = 0.499). J-suboptimality of the `Psi`-maximiser is at most `b/G`. Default: push-down **only for binary rewards** | **PROVEN** (identity, bound); instance by cx3, reproduced | `test_e3_cx3_graded_rewards_adv_only_objective_and_reversal` |
| — | "Advantage-only replay is direction-safe for graded rewards" | **REFUTED** (cx3, `kills/KILL-E3-replay-unbiased-up-to-staleness.md` part 2; reproduced exactly): `<E U, grad J>/|grad J|^2 = -5.66` at `G = 4`, `eps = 0.499`. The fresh push optimises `P(R>0)` (T1.1 caveat (i), T1.5). Default replay is binary-only | `test_e3_cx3_graded_rewards_adv_only_objective_and_reversal` |
| T2c | No-IS replay of stale successes: mean = `grad log J - grad KL(nu_old || nu_theta)`, the exact gradient of an objective | **PROVEN** | `test_e3_addendum_replacement_variant_and_corners` |
| T2d | Conditional TV amplification `TV(pi(.|C), mu(.|C)) <= min(1, TV/max(pi(C), mu(C)))` (essentially attained) | **PROVEN** | `test_e3_addendum_conditional_tv_amplification` |
| T1.3 | Replacement variant: `(1 + a P0^G/(G J_old) + P0^(G-1)/G) grad J`. This reproduces the LOO version of arXiv 2610.11128 Prop D.2 at `k = 0` and the advantage-only-reuse field (AR3PO) at `a = 0`. **Direction exactness (`E U ∥ grad J`) holds for binary rewards only**; graded: T1.5 | **PROVEN** | `test_e3_addendum_replacement_variant_and_corners` |
| F0 | SNR additivity: for `U = ghat + alpha 1_D Y`, `max_alpha Phi = Phi_base + (P0^G t)^2/(P0^G v)`. A correctly scaled direction-exact replay term never hurts | **PROVEN** | `test_e3_addendum_snr_additivity_and_corner_frontier` |
| T1.4 | **Scaled success-cache weight** `omega = Jhat_old * rho`, with `Jhat_old` independent of the trajectory: the replay term has mean `kappa_q A' grad J`, `kappa_q = E Jhat/J_old` (= 1 for the LOO-rate proxy), `E_c omega = J <= 1`. The tilt factor is at most 3 instead of `1/J_old` | **PROVEN** | `test_e3_fix_success_cache_guard_refuted_and_scaled_weight` |
| GAP-R1 | F6 staleness guard `Var(log rho) <= 0.3574` (5% truncation bias) for a **success** cache | **CORRECTED** (counterexample by e9-builder). The old guard used the behaviour law and the naive `rho`. Since `E_c rho = J/J_old`, contexts that pass reach bias 0.28 / 0.75 / 0.96 at k = 2 / 4 / 8. Corrected guard (§4b): `Var_c(ell) <= 0.3574` under the **cache** law, applied to the **scaled** weight of T1.4, with `k <= K_MAX`. Bias is 0 on all 623 passing (context, k <= 8) pairs of e9's world and on 232 of my own | `test_e3_gapR1_corrected_guard_and_impossibility`, e9 `trunc_check.py` |
| R1-imp | No guard computed from log-variance or from finitely many cache draws can certify the truncation bias uniformly | **PROVEN** (explicit two-point law; e9's k = 16 context is an instance: bias 0.92 under the corrected guard) | same |
| R1-beta | (Binary rewards.) Advantage-only push-down level: `Phi(beta) >= Phi_base` iff `beta <= beta_thr` (`>= 2 beta*`, `beta* = tQ/(sv)`). Fixed `beta = 1/G` loses 33% on the hardest context; `beta = min(1/G, Jhat)` never loses on the tested set | **PROVEN** (criterion) / **NUMERICAL** (cap) | `test_e3_gapR1_advantage_only_pushdown_level` |
| F9 | Rule comparison (exact, 10 contexts): naive `a = 1` has median MSE 20–85x LOO; scaled with the true `J_old`: `Phi >= 0.997 Phi_base`, MSE <= 2.33x LOO at every k <= 8; LOO-rate proxy robust for k <= 2 | **NUMERICAL** | `test_e3_fix_rule_comparison_exact` |
| F8 | Corner frontier (advantage-only / exact IS / truncated / no IS) on exact instances: advantage-only is staleness-free; stale IS at `a = 1` can fall below no replay | **NUMERICAL** | same |
| T2b | Token-level ratios (PPO surrogate): exact expectation formula and a TV-type bound. The bias is first order in staleness, against `O(chi2) = O(k^2)` (and exactly 0 for small k) for truncated sequence IS | **PROVEN** (formula, bound); first-order constant **NUMERICAL** (nonzero on the instance) | `test_e3_t2_token_level_first_order_vs_sequence` |
| F1–F5 | Frontier: SNR index under optimal scaling; convexity, so a hard rule is optimal; dominance, so freshest-first is optimal; `gamma` carries no information for binary success caches; for graded rewards, `|A|^gamma` selection = a power-transformed objective | **PROVEN** | `test_e3_t3_*` |
| F6 | Log-normal staleness model: truncation bias = Black–Scholes call price; untruncated SNR `= exp(-s^2 k)` exactly; `sigma^2_max` table | **PROVEN** (closed forms); monotonicity of truncated SNR **NUMERICAL** | `test_e3_t3_lognormal_closed_forms_and_kmax_table` |
| F7 | Exact tabular success cache: `SNR(k) <= 1.01 SNR(0)` on 4 instances | **NUMERICAL** on those instances; **REFUTED as a general rule** (cx3): on a 3-action bandit `SNR(k)/SNR(0) = 1.23 / 1.46 / 1.86` at k = 1 / 2 / 4, so stale entries are better proposals there and the F3 hypothesis fails | `test_e3_t3_exact_tabular_snr_vs_staleness`, `test_e3_cx3_gate_sign_reversal_flat_reward_drift_and_stale_proposal` |
| F10 | IS-corrected priority sampling (estimator `X_J/(N q_J)`): variance-optimal `q_j ∝ sqrt(E|X_j|^2)` (`∝ c_j |A_j| |S_j|` for fixed weights). `gamma*` in `|A|^gamma` is instance-dependent (cx3: 2.18 and 0.36), so the family is misspecified | **PROVEN** (Cauchy–Schwarz) / instances by cx3 | cx3 `kill_scripts/` |
| G0 | "The covariance gate is a history reweighting in the sense of THM-E2 Lemma B0" | **CORRECTED**: it is a token-and-reward reweighting (E1 Thm 1 / B0' class). It is a history reweighting only under a proportionality condition that fails on explicit instances | `test_e3_t4_gate_exact_expected_update_not_history_reweighting` |
| G1–G5 | Exact expected gated update and bias; exact per-token first-order entropy effects; expected statistic = policy covariance; pathwise entropy trust region and minimum-cardinality gate; bounded change; KL-type penalties vanish on-policy | **PROVEN** | `test_e3_t4_*` |
| G6 | Entropy-collapse prevention beyond first order, or under Adam preconditioning | **GAP** | — |
| G7 | The gate preserves the ascent direction / reduces variance | **REFUTED** (cx3, verified). Detaching 1 of 4 tokens gives `<E U_gate, grad J>/|grad J|^2 = -17.32` (nat) at `pi = (0.9, 0.1)`, `q = (0.51, 0.49)`. At flat rewards `grad J = 0` but `E U_gate != 0`: an entropy-increasing drift. TrCov can rise by 1.21x (cx3). The G4 bound is absolute, not relative to `grad J` | `test_e3_cx3_gate_sign_reversal_flat_reward_drift_and_stale_proposal` |
| D | Defaults: no regression at N = 1024 (bit-identical when no group is degenerate or the gate is off) | **PROVEN** (by construction) and tested | `test_e3_guard_bit_identical_and_lowprec` |

---

### 1. Setting and estimators

* **Model.** As in THM-E2 §0, A1–A2. Finite tokens plus STOP; histories `h = z_{<t}`; `p_theta(z|h) > 0` is `C^1`. Rewards
  are `R in [0,1]` and their law does not depend on `theta`. `J = E R`, `S(tau) = sum_t s_t`, `s_t = grad log p_theta(z_t|h_t)`.
  Tabular softmax: one logit per `(h, a)`, so `s(h,z) = e_{h,z} - p(.|h)`.
* **Fresh group.** `tau_1..tau_G` are i.i.d. from `p_theta`. The LOO estimator `ghat = (1/G) sum_g (R_g - Rbar_{-g}) S_g` is unbiased (E1 Thm 1).
  **Degenerate event:** `D = {R_1 = ... = R_G = 0}`, with `P(D) = P0^G` and `P0 = P_theta(R = 0)`. On `D`, `ghat = 0` identically.
* **Cache.** Entries `(tau', R', lp_old, k)` for the same context. They were generated by `p_old = p_{theta_k}`, which is `k` steps stale.
  The cache law is `c(tau)`: either unconditional (`c = p_old`) or a **success cache** (`c = p_old(.|R>0)`).
  Assumption **(I)**: the injected tuple `(tau'_1..tau'_m)` and its weights are independent of the fresh group given that injection happens.
  Selection may depend on stored data and on `k`, but not on the contents of the fresh failures.
  Assumption **(P)** (precision, from fp3, FP-E3 Prop 6.2): the stored behaviour logprobs and the trainer's logprobs come from **identical logit precision**.
  Otherwise `|Delta_hat - Delta| <= 2|dz_new|_inf + 2|dz_old|_inf` per token, exactly. One-sided bf16 logits shift `lp` by a median 0.014 nats per token, which gives
  median `|ell| = 0.76` (L = 1024) and 1.85 (L = 4096) at **zero** staleness, with truncation at `cbar = 2` firing on 55–81% of entries from numerics alone.
  Every ratio statement (T2, T1.4, §4b) is about the exact `rho`. Under (P)-violation the guard of §4b sees the inflated `Var(ell)` and rejects IS replay,
  which errs on the safe side. Advantage-only reuse (the default) uses no ratio and is unaffected.
* **Ratio.** `rho(tau) = p_theta(tau)/p_old(tau) = exp(ell)`, `ell = sum_t (log p_theta - log p_old)(z_t|h_t)`. The variants are:
  exact sequence IS `w = rho`; truncated `w = min(rho, cbar)`; token-level `rho_t = p_theta(z_t|h_t)/p_old(z_t|h_t)`; and PPO clip.
* **Replay-augmented update** (one context; `n := G + m - 1`):

```
U = ghat                                                               on D^c (untouched)
U = (a/m) sum_j w_j A'_j S'_j  +  [variant W]  (1/G) sum_g (-beta) S_g      on D
    beta  = sum_j R'_j / n                      (LOO mean seen by each fresh sample in the combined group)
    A'_j  = R'_j - (sum_i R'_i - R'_j) / n      (LOO over the other G + m - 1 samples; success cache: A' = G/n)
```
Variant N drops the fresh term, so fresh coefficients stay 0. `S'_j` is the score of the cached trajectory under the **current** `theta`.

---

### 2. T1 — gate algebra (PROVEN)

**Theorem T1.** Under (I),

```
E[U] = grad J  +  a P0^G Gamma  +  1{W} E[beta] P0^(G-1) grad P_theta(R > 0),
Gamma = (1/m) sum_j E[w_j A'_j S'_j].
```
* Exact IS from an unconditional cache (`c = p_old`, `w = rho`): `Gamma = grad J`, `E beta = m J_old / n`.
* Success cache with the naive ratio `rho = p_theta/p_old`, binary `R`: `Gamma = (G/n) grad J / J_old`, `beta = m/n`.
* Binary `R`: `grad P(R>0) = grad J`. Hence, for the success cache,

```
E[U_q] = ( 1 + a (G/n) P0^G / J_old  +  (m/n) P0^(G-1) ) grad J_q,       P0 = 1 - J_q.          (T1-b)
```

**Warning.** (T1-b) uses the *naive* ratio `rho = p_theta/p_old` on a success cache. The `1/J_old` factor is not a defect of the direction, but it inflates the MSE by 20–85x (F9). The recommended weight is the scaled `omega = Jhat_old rho` of T1.4.

*Proof.* On `D^c`, `U = ghat`. On `D`, `ghat = 0`. Therefore `E U = E ghat + E[1_D U_D]` and `E ghat = grad J`. By (I), `E[1_D x replay] = P(D) E[replay] = P0^G a Gamma`.
For the fresh term, `beta` is a function of the replay only, so it is independent of the fresh group, and
`E[1_D S_g] = prod_{g' != g} P(R_{g'} = 0) E[1{R_g = 0} S_g] = P0^(G-1) grad P(R = 0) = -P0^(G-1) grad P(R>0)`
(score identity). Summing over `g`, dividing by `G` and multiplying by `-E beta` gives the third term. Evaluating `Gamma`:
`E[rho_j A'_j S'_j] = E_c[rho R S] - E[sum_{i!=j} R'_i]/n E_c[rho S]`, by independence of `tau'_j` and `tau'_{-j}`.
Under `c = p_old`, `E_c[rho R S] = E_theta[R S] = grad J` and `E_c[rho S] = 0`.
Under the success cache, `E_c[rho S] = sum_{R=1} p_theta S / J_old = grad J / J_old`, and `A'` is constant. QED

Enumeration covers G in {2,3}, m in {1,2}, both caches, variants W and N, `a in {0.7, 1, 1.3}`, binary and graded rewards
`{0, 0.5, 1}`. The maximum deviation is below 1e-13; the scratch run gave 1.6e-15.

**Corollary T1.1 (objective transform).** Take binary rewards, contexts `q` with shared parameters, fixed cache constants and fixed `beta`. Then
`sum_q omega_q(J_q) grad J_q = grad sum_q Phi_q(J_q)`, where

```
Phi_q(J) = J - c_q (1-J)^(G+1)/(G+1) - beta (1-J)^G / G,     c_q = a (G/n) / J_old,q,
Phi_q'   = 1 + c_q (1-J)^G + beta (1-J)^(G-1)  >= 1,          Phi_q'' <= 0.
```
So with exact IS, replay is an exactly conservative, increasing and concave reweighting that emphasises hard contexts. The maximisers stay where `J_q = 1` is reachable.
There is no direction bias inside a context. Verification uses complex-step `grad sum Phi_q(J_q(theta))` against the field, 3 contexts with shared 5-dim features; the error is below 1e-13.
Caveats: (i) with graded rewards, variant W adds `grad P(R>0)`, which is not `grad J`. The fresh push-down then optimises the
"solve at all" probability. (ii) Selection that depends on the fresh failures violates (I); use E1 Thm 1(i) for the bias.
(iii) Token-mean normalisation instead of the sample-level `1/G` adds the E1 Thm 4 tilt.

**Theorem T1.5 (graded rewards: what the push-down optimises; cx3's reversal).** Let `b = E[beta]` be frozen (the cache is data). The advantage-only update
(variant W, `a = 0`) has, by T1,

```
E[U] = grad J + b P0^(G-1) grad P(R>0) = grad Psi,     Psi(theta) = J(theta) + (b/G) (1 - P_theta(R = 0)^G).
```
*Proof.* `grad (1 - P0^G) = -G P0^(G-1) grad P0 = G P0^(G-1) grad P(R>0)`. QED
For binary `R`, `1 - (1-J)^G` is pass@G, an increasing function of `J`, so the maximisers are unchanged and the field is a positive multiple of `grad J` per context. For graded `R` the
bonus rewards "any nonzero reward among `G` draws", which is a different objective.
* **Reversal (cx3; reproduced exactly).** One-step bandit: a safe action with `R = eps` and a risky action with `R ~ Bern(1/2)`, `pi_s = 0.2`, `G = 4`, `m = 1`, success cache at `k = 0`.
  `<E U, grad J>/|grad J|^2 = +0.87 / +0.34 / -0.33 / -5.66` at `eps = 0.45 / 0.49 / 0.495 / 0.499`. `grad J ∝ (1/2 - eps)` vanishes while the bonus gradient stays `O(1)` toward
  the safe action. With `pi_s = 0.5` it is `-0.30` at `eps = 0.499`. At `G = 8` the factor `P0^7` keeps it `>= +0.91`. The `JHAT` cap does not change it.
* **How bad, in objective terms (PROVEN).** The bonus lies in `[0, b/G]`, so any maximiser of `Psi` satisfies `J(theta_Psi) >= max J - b/G` (`b <= m/(G+m-1)`).
  For example, `<= 1/16` at `G = 4`, `m = 1`, and `<= 1/64` at `G = 8`. It is the same pattern as G7: a bounded objective change can still reverse the direction where `grad J` is small.
* **Fix (default).** The push-down is applied only when rewards are binary (`R in {0,1}` for the context). With graded rewards an all-zero group is left
  untouched (bit-identical) unless the caller passes `allow_graded=True` (opt-in to `Psi`). The IS mode with a positive-reward cache has the same issue through `beta`; its replay term
  targets `grad J` (T1, with `R'` in `A'`).

**Proposition T1.2 (second moment, exact).** `E|U|^2 = E|ghat|^2 + P0^G E[|U_D|^2 | D]`, because `U = ghat 1_{D^c} + U_D 1_D`.
For the success cache, with `mu_c = E_c[w S]`, `m2_c = E_c[w^2 |S|^2]`, `mu_0 = E_theta[S | R=0] = -grad J / P0` and `e_0 = E_theta[|S|^2 | R=0]`:

```
E[|U_D|^2 | D] = (a A')^2 ( m2_c/m + (1 - 1/m) |mu_c|^2 ) - 2 a A' beta mu_c . mu_0 + beta^2 ( e_0/G + (1 - 1/G) |mu_0|^2 ).
```
Under `D` the fresh samples are i.i.d. `p_theta(.|R=0)` and independent of the replay. Expanding the square proves the formula. Test error is below 1e-13 relative.
The cross term `-2 a A' beta mu_c . mu_0 = +2 a A' beta mu_c . grad J / P0` is positive when `mu_c` is aligned with `grad J`. The
fresh push-down and the replay pull-up are positively correlated in mean, so they reinforce each other.

**Corollary T1.3 (replacement variant; literature check).** Suppose one fresh failure is *replaced* by the injected sample (group size stays `G`, LOO
advantages: replay `A' = 1`, kept fresh `-1/(G-1)`, all weights `1/G`). Then
`E[U] = (1 + a P0^G/(G J_old) + P0^(G-1)/G) grad J` (**binary rewards**, success cache, exact IS; for graded rewards the push-down term is
`P0^(G-1) grad P(R>0)/G`, which is not parallel to `grad J`, see T1.5). At `k = 0`, `a = 1` this is `1 + (1-p)^(G-1)/(G p)`, which is the
LOO-advantage version of arXiv 2610.11128 App. D Prop D.2 (std-normalised there; via lit3). At `a = 0` (advantage-only reuse, AR3PO arXiv
2509.25808, via lit3) it is `1 + (1-p)^(G-1)/G`, with no stale quantity in the score. Enumeration error is below 1e-14, `G in {2,3,4}`, `k in {0,1}`.
The ExGRPO (arXiv 2510.02245) unbiasedness claim reweights only the replayed member's own term (lit3). By T1, the fresh members' terms add
`E[beta] P0^(G-1) grad P(R>0)` because the gate and the baseline depend on their own rewards, so the claim does not cover group-mean
advantages with replay.

**Theorem T1.4 (scaled weight for success caches; the fix for the `1/J_old` tilt).** Let `c = p_old(.|C)`, `C = {R = 1}`. Let `Jhat_j >= 0` be stored with
the entry and be independent of `tau'_j` given its staleness. Examples: the LOO success rate of the entry's original group (F4), or the trainer's running per-prompt
success estimate at generation time. Put `omega_j = Jhat_j rho_j` and `kappa_q = E[Jhat]/J_old`. Then

```
E_c[omega S] = kappa_q grad J,        E_c[J_old rho] = J <= 1,        E_c[J_old rho S] = grad J,
E[U_q] = ( 1 + a (G/n) kappa_q P0^G + (m/n) P0^(G-1) ) grad J_q            (binary R, variant W, untruncated).
```
*Proof.* On `C`, `c = p_old/J_old`, so `J_old rho = p_theta/c` is the exact importance weight from `c` to `p_theta 1_C`. Independence of `Jhat` gives the
factor `E Jhat`. Insert `Gamma = (G/n) kappa_q grad J` into T1. QED (Enumeration: error below 1e-14. The binomial LOO-rate mixture reproduces
`grad J` to 1e-12.)
With `kappa_q = 1` the scale factor lies in `[1, 1 + a G/n + m/n] ⊂ [1, 3]`, against `1 + a (G/n) P0^G/J_old` (up to 440 on e9-builder's hardest
contexts). Because `E_c omega = kappa_q J <= kappa_q`, the mean-one premise behind B and the log-normal model now holds with `mu = kappa_q J`. Use the general-mean
Scarf form `sup E(omega - c)^+ = (sqrt(Var + (c-mu)^2) - (c-mu))/2` when `Var <= 2c mu - mu^2`, else `mu - c mu^2/(Var + mu^2)` (LP-checked).
On e9-builder's 192-context world, `omega = J_old rho` gives truncation bias exactly 0 for all `k <= 4`.
If `Jhat_j = 0`, the entry contributes no score term; it still enters `beta`, i.e. advantage-only reuse.

**F9 (rule comparison, NUMERICAL, exact closed forms of T1/T1.2).** `G = 4`, `m = 1`, `cbar = 2`, 10 contexts with `J in [0.014, 0.80]`, step `0.3 k` along `u`.
Each cell is `Phi/Phi_base` median (min), then `MSE/MSE_LOO` median (max):

| k | naive `a=1`, `min(rho,2)` | scaled, true `J_old` | scaled, LOO-rate proxy (`G_orig = 8`) | advantage-only |
|---|---|---|---|---|
| 0 | 2.41 (0.92); 20 (245) | 2.01 (0.997); 1.01 (2.33) | 1.79 (0.997); 1.22 (2.82) | 1.16 (0.665); 1.05 (2.36) |
| 1 | 2.27 (0.84); 42 (631) | 2.01 (0.997); 1.00 (2.33) | 1.70 (0.996); 1.39 (3.12) | same |
| 2 | 2.15 (0.72); 83 (984) | 2.01 (0.997); 1.00 (2.33) | 1.57 (0.996); 1.67 (3.62) | same |
| 4 | 2.15 (0.63); 85 (984) | 2.01 (0.997); 1.02 (2.33) | 1.14 (0.83); 2.53 (5.90) | same |
| 8 | 1.88 (0.43); 85 (984) | 2.01 (0.997); 1.08 (2.33) | 0.79 (0.55); 2.85 (5.20) | same |

Readings:
* The naive weight looks good in direction (`Phi`), but its raw MSE against `grad J` is 20–85 times LOO. This matches e9-builder's Monte Carlo (4–26x).
* The exact scaled weight dominates. The LOO-rate proxy is unbiased in scale, but its noise (`Jhat/J_old` can be 0 or much larger than 1) makes it degrade beyond `k = 2`.
* Advantage-only is staleness-free with MSE at most 2.36x. At its fixed `beta = 1/G` it can cost 33% of `Phi` on some contexts, which is the `beta > 2 beta*` case of F0.

---

### 3. T2 — ratio variants: bias and variance (PROVEN)

Let `f(tau) = A(tau) S(tau)` be the per-sample update and `M = sup_{c(tau)>0, f != 0} |f(tau)|`.

**Theorem T2a (truncated sequence IS).** For any cache law `c` and `cbar >= 1`:

```
E_c[min(rho, cbar) f] - E_c[rho f] = -E_c[(rho - cbar)^+ f],                                                    (exact)
|bias| <= M E_c[(rho - cbar)^+] <= M min{ E_c[(rho-1)^+],  E_c[(rho-1)^2] / (4 (cbar-1)) }.
c = p_old:  E_c[(rho-1)^+] = TV(p_theta, p_old),   E_c[(rho-1)^2] = chi2(p_theta || p_old).
success cache: E_c[(rho-1)^2] = E_old[R (rho-1)^2] / J_old <= chi2 / J_old.
E_c[min(rho,cbar)^2] <= min( cbar E_c[min(rho,cbar)],  E_c[rho^2] )   ( <= min(cbar, 1 + chi2) for c = p_old ).
```
If `rho <= cbar` holds `c`-a.s. on `{f != 0}`, the truncated estimator is **exactly** unbiased. This is a zero-bias certificate.
*Proof.* `min(rho, c) = rho - (rho - c)^+`. For `rho >= c > 1`, `(rho-1)^2 - 4(c-1)(rho-c) = (rho - (2c-1))^2 >= 0`, hence
`(rho-c)^+ <= (rho-1)^2/(4(c-1))` pointwise. `(rho-c)^+ <= (rho-1)^+` for `c >= 1`. `min^2 <= c min` and `min^2 <= rho^2`. QED
**Tightness.** (i) The vector inequality holds with equality on the two-armed bandit with reward on arm 1, `b = 0` and `rho > cbar` only on arm 1.
(ii) The TV bound is attained at `cbar = 1`.
(iii) **Exact chi^2 frontier (Scarf 1958 / Lo 1987 call bound with `rho >= 0`; formula from lit3, proven and checked here).** For `c = p_old`,
`E rho = 1` and `Var rho = chi2`:

```
sup E[(rho - cbar)^+] = B(cbar, chi2) = ( sqrt(chi2 + (cbar-1)^2) - (cbar-1) ) / 2     if chi2 <= 2 cbar - 1,
                                        1 - cbar/(1 + chi2)                             otherwise.
```
The sup is attained by two-point laws: atoms `cbar -/+ d` with `d = sqrt(chi2 + (cbar-1)^2)` (lower atom `>= 0` iff `chi2 <= 2cbar-1`),
or atoms `{0, 1+chi2}`. An LP over a 1500-point grid never exceeds `B` (tested on 24 `(cbar, chi2)` pairs). `B <= chi2/(4(cbar-1))` and
`B <= sqrt(chi2)/2`, so the AM-GM bound above is the small-`chi2` limit of `B`; its ratio to `B` tends to 1 as `chi2 -> 0`. Under a general cache mean
`mu = E_c rho`, the first branch becomes `(sqrt(Var_c rho + (cbar-mu)^2) - (cbar-mu))/2`.
(iv) `E min^2 <= cbar` is attained by `rho in {0, cbar}`.

**Theorem T2b (token-level ratios).** For any baseline that is constant along the trajectory, and `A >= 0` for PPO:

```
E_c[ sum_t rho_t A s_t ]  = sum_h pi_c(h) sum_z grad p_theta(z|h) Q_c(h,z),       Q_c(h,z) = E_c[A | h, z]
c = p_old:  bias = sum_{h,z} grad p_theta(z|h) [ pi_old(h) Q_old(h,z) - pi_theta(h) Q_theta(h,z) ]
tabular:    |bias| <= sqrt2 sum_{h,z} | rho(z|h) M_old(h,z) - M_theta(h,z) |,     M(h,z) = E[R; (h,z) visited]
                   <= sqrt2 ( E_old[ sum_t |rho_t - 1| R ] + 2 L_max TV(p_theta, p_old) )
PPO-clip (A >= 0): replace Q_old(h,z) by Q_old(h,z) 1{rho(z|h) <= 1 + eps}.
```
*Proof.* Use the tower property on `(h_t, z_t)` (E1 Thm 1 proof): `E_c[rho_t A s_t | h,z] = rho(z|h) Q_c(h,z) s(h,z)`, and
`p_old(z|h) rho(z|h) s(h,z) = grad p_theta(z|h)`. The policy-gradient theorem gives `grad J`. For the bound,
`|grad p_theta(z|h)| = p_theta(z|h) |e_z - p| <= sqrt2 p_theta(z|h)` and `p_theta(z|h) pi_old(h) Q_old(h,z) = rho(z|h) M_old(h,z)`.
Each trajectory visits one `(h,z)` per depth and `R in [0,1]`, which gives the second line. QED

**Theorem T2c (no-IS corner).** For a success cache `nu_old = p_old(.|C)`, `C = {R = 1}`, with no ratio (`w = 1`):
`E_{nu_old}[S_theta] = grad log J_theta - grad_theta KL(nu_old || nu_theta)`, `nu_theta = p_theta(.|C)`.
*Proof.* `log p_theta(tau) = log nu_theta(tau) + log J_theta` on `C`, and `E_{nu_old}[grad log nu_theta] = -grad KL(nu_old || nu_theta)`. QED
This is the exact gradient of `log J - KL(nu_old || nu_theta)`: a log-success objective plus imitation of the stale success law. It matches arXiv 2610.11128
Prop D.2 with `Q = nu_old` (lit3). It is unbiased for `grad log J` iff `nu_old = nu_theta`, e.g. when the success set is a single trajectory (seed 9 below).
Cauchy–Schwarz gives `|bias| <= sqrt(chi2(nu_old || nu_theta) Var_{nu_theta}(S))` (lit3).
The three corners for success replay are: exact IS `grad J/J_old` (direction exact, scale `1/J_old`); no IS `grad log J - grad KL` (biased);
advantage-only reuse `a = 0` (no stale score enters, zero staleness bias).

**Theorem T2d (conditional TV amplification).** `TV(pi(.|C), mu(.|C)) <= min{1, TV(pi, mu)/max(pi(C), mu(C))}`.
*Proof.* Let `P = pi(C) >= Q = mu(C)`. Then
`sum_C |pi/P - mu/Q| <= (1/P) sum_C |pi - mu| + sum_C mu |1/P - 1/Q| = (1/P)(sum_C |pi - mu| + P - Q) <= 2 TV/P`. QED
(2000 random cases; the ratio to the bound reaches above 0.99.) Success-conditional caches are off-policy by up to a factor `1/J`. The same `1/J_old`
appears in `E_c[(rho-1)^2] <= chi2/J_old` of T2a, so the admissible staleness should shrink on hard contexts (conjecture C-E3-1 of lit3; follow-up 4).

**First order versus second order.** On the test instance (`K=2`, `L_max=3`, `theta_old = theta - k d`) the token-level relative bias is
`7.137e-5, 7.113e-3, 2.123e-2, 7.139e-2` at `k = 1e-3, 0.1, 0.3, 1`: linear, about `0.071 k`. The truncated (`cbar = 2`) sequence-IS bias is
`< 1e-16` at every one of these `k`, because `max rho <= 1.59 < cbar`. In general the bound is `M chi2/(4(cbar-1)) = O(k^2)`.
**Consequence.** Use sequence-level truncated weights for injected samples, not PPO token ratios. The variance price is
`E[min(rho,cbar)^2] <= cbar`.

---

### 4. Frontier: which cached trajectories to inject (part (b))

**F0 (SNR additivity, PROVEN).** Let `U = ghat + alpha 1_D Y`, where `Y` is any degenerate-group term (replay plus fresh push-down). Write
`s = E[ghat].u`, `Q = E|ghat|^2`, `t = E[Y | D].u`, `v = E[|Y|^2 | D]`, `P = P0^G`.
Because `ghat 1_D = 0`, the cross term vanishes: `E|U|^2 = Q + alpha^2 P v` and `E[U].u = s + alpha P t`. By Cauchy–Schwarz,

```
max_{alpha >= 0} Phi = s^2/Q + P t^2/v,      alpha* = t Q/(s v),      Phi(alpha) >= Phi(0) for all alpha in [0, 2 alpha*].
```
So a degenerate-group term with `t > 0` *never hurts once it is scaled correctly*, and its value is exactly `P0^G` times its own SNR
`t^2/v`. That SNR is the selection index of F1. (Tested: the optimiser matches the formula to 1e-9.)

**F8 (corner frontier on exact instances, NUMERICAL).** `G = 3`, `m = 2`, success cache, `theta_old = theta - 0.5 k u`. The table gives `Phi` at `a = 1`, with
the optimal-scale value in brackets.

| seed, k | no replay | advantage-only | exact IS | trunc `cbar=2` | no IS |
|---|---|---|---|---|---|
| 5, 0 | 0.338 | 0.458 (0.465) | 0.603 (0.641) | 0.603 (0.641) | 0.603 (0.641) |
| 5, 1 | 0.338 | 0.458 (0.465) | 0.525 (0.641) | 0.525 (0.641) | 0.582 (0.623) |
| 5, 3 | 0.338 | 0.458 (0.465) | **0.333** (0.608) | 0.389 (0.547) | 0.506 (0.561) |
| 13, 0 | 0.248 | 0.321 (0.322) | 0.661 (0.693) | 0.661 (0.693) | 0.661 (0.693) |
| 13, 1 | 0.248 | 0.321 (0.322) | 0.604 (0.701) | 0.605 (0.697) | 0.570 (0.610) |
| 13, 3 | 0.248 | 0.321 (0.322) | 0.337 (0.541) | 0.315 (0.425) | **0.221** (0.335) |

Readings:
* Advantage-only reuse does not depend on `k` at all and always helps in these cases.
* Every replay corner beats no replay once scaled. The best scaled corner is exact IS.
* At `a = 1`, stale IS is mis-scaled by `1/J_old`: at `k = 3` it falls below no replay. The no-IS corner can be worse still, because of the KL bias.
* The mis-scaling is removed exactly by the scaled weight of T1.4. F9 quantifies it, and the defaults use it.

This is why `k_max` and the truncation certificate are default guards, and why advantage-only reuse is the fallback beyond `k_max`.

**Criterion.** Let `U = U0 + injected`. `U0` is the rest of the batch, with `E U0 . u = s0`, `E|U0|^2 = S0 = s0^2 + V0`, and `u = grad J/|grad J|`.
The scale-free MSE is `min_s E|sU - grad J|^2 = |grad J|^2 (1 - Phi)` with
`Phi = (E[U].u)^2 / E|U|^2` in `[0, 1]`, so minimising it means maximising `Phi`. Candidate `j` has projected signal `a_j = E X_j . u >= 0` and second moment `m_j` (`var_j = m_j - a_j^2` when `E X_j || u`).

* **F1 (index, PROVEN).** If the injection scale (`A_REP`) is optimised, `Phi*` depends on a candidate only through
  `kappa_j = m_j / a_j^2`: put `x = alpha a` in `(s0 + alpha a)^2 / (S0 + 2 s0 alpha a + alpha^2 m)`. `Phi*` decreases in `kappa`. For a
  set `S`, the index is `V_S / A_S^2`. **Rank by SNR `a^2/m`, not by raw signal.** Raw signal is a scale artefact: with exact IS a success
  cache from an older, worse policy has a larger mean `|grad J|/J_old`. Its variance grows faster.
* **F2 (convexity, PROVEN).** At fixed scale, for one injection drawn from `q`, `Phi(q) = (s0 + a.q)^2/(S0 + 2 s0 a.q + m.q)` is
  convex in `q`, because `x^2/y` is jointly convex. A vertex is therefore optimal: soft priority sampling never beats the best hard choice.
* **F3 (dominance, PROVEN).** Suppose `E X_j = a_j u`, `a_j` decreases and `var_j` increases with staleness. Then the `m` freshest
  maximise `Phi` over **all** randomised selection rules, for every `m, s0, V0`.
  *Proof.* For a set `S`, `Phi(S) = x_S^2/(V0 + x_S^2 + V_S/m^2)` with `x_S = s0 + A_S/m`. For a random set,
  `E|U|^2 = V0 + E x_S^2 + E V_S/m^2 >= V0 + (E x_S)^2 + E V_S/m^2` by Jensen. The map `(x, V) -> x^2/(V0 + x^2 + V/m^2)` increases in `x` and
  decreases in `V`. The freshest set maximises `A_S` and minimises `V_S`. QED
* **F4 (binary success cache: `gamma` is useless, PROVEN).** A stored success `tau_1` from an original group at staleness `k` carries
  `A = 1 - mean(R_2..R_G)`, which is independent of `tau_1` given `k`, because the samples of a group are independent. In the current
  degenerate group its advantage is recomputed as the constant `A' = G/n`. The injected contribution therefore depends only on
  `(tau_1, k)`, and every `(A, k)`-priority rule induces a randomised rule over staleness. By F3, `gamma = 0` is optimal. `gamma > 0`
  is harmful whenever stored `|A|` correlates with age. Older entries come from worse policies and have larger `|A|`, so `gamma > 0`
  shifts selection toward stale entries. (Exact factorisation of the stored-entry law: error below 1e-15.)
* **F5 (graded rewards: `|A|^gamma` is reward shaping, PROVEN).** With cache `c = p_old(.|R>0)`, selection probability proportional to `c |R - beta|^gamma`
  and normaliser `Z`:
  `E[rho (R - beta) S | sel] = grad_theta E_theta[psi(R)] / (Z P_old(R>0))`, with `psi(r) = 1{r>0} |r - beta|^gamma (r - beta)`.
  The priority exponent changes the objective. It is not a variance device, and `psi` is non-monotone at `0+` when `beta > 0`. Default `gamma = 0`.
* **F6 (log-normal staleness model).** In this model `log rho ~ N(-sigma^2/2, sigma^2)`, `sigma^2 = s^2 k`, where `s^2` is the per-step variance of the
  sequence log-ratio (random-walk drift), and `f` is independent of `rho`. Closed forms (PROVEN, checked against quadrature to 1e-11):

```
E min(rho,c)   = Phi_N((ln c - sigma^2/2)/sigma) + c Phi_N((-ln c - sigma^2/2)/sigma)
E min(rho,c)^2 = e^{sigma^2} Phi_N((ln c - 3 sigma^2/2)/sigma) + c^2 Phi_N((-ln c - sigma^2/2)/sigma)
relative truncation bias  E(rho - c)^+ = 1 - E min(rho,c) = BlackScholesCall(forward 1, strike c, total vol sigma)
untruncated SNR = 1/E rho^2 = exp(-s^2 k)        (exactly exponential in k: e^{-lambda k} with lambda = s^2 is SNR-proportional)
```
  For truncated weights the signal `E min` decreases in `sigma`; this is BS vega > 0, PROVEN. SNR decreases on the grid `sigma <= 3`. The variance
  increases for `sigma^2 <= 2.1` and decreases afterwards (both NUMERICAL). So F3 applies throughout the operating range.

  **`sigma^2_max(cbar, eps)` = total log-ratio variance at which the relative truncation bias reaches `eps`**:

| cbar | eps = 1% | eps = 5% | eps = 10% | E min(rho,c)^2 at 5% |
|---|---|---|---|---|
| 1.5 | 0.0743 | 0.1901 | 0.3387 | 1.019 |
| 2.0 | 0.1638 | **0.3574** | 0.5732 | 1.152 |
| 3.0 | 0.3266 | 0.6340 | 0.9409 | 1.421 |
| 5.0 | 0.5796 | 1.0335 | 1.4503 | 1.927 |

  Adaptive cap: `k_max = min(8, floor(sigma^2_max / s2_hat))`. Examples: `s2_hat = 0.09` gives 3, `0.05` gives 7, `0.4` gives 0 (no replay).
  **Scope (CORRECTED after e9-builder's counterexample; see §4b).** F6 presumes `E_c rho = 1`, which holds for an unconditional cache only. For a success cache with the
  naive ratio, `E_c rho = J/J_old` (median 1.7–2.6, max 6.7 in e9-builder's world), and the guard is REFUTED. For the scaled weight `omega`
  of T1.4 the premise is replaced by `E_c omega = kappa_q J <= 1`, and the general-mean Scarf form of T1.4 applies. In practice, use the model-free certificate on `omega`.

  **Soft rule `q ∝ exp(-lambda k)` against hard freshest-first** (`Phi` ratio; pool `k = 1..8`; `cbar = 2`; score noise 0.5). "inj" means
  `s0 = V0 = 0`; "batch" means `s0 = 1, V0 = 20`:

| s^2 | m | regime | lam=0 | 0.25 | 0.5 | 1 | 2 | 4 |
|---|---|---|---|---|---|---|---|---|
| 0.05 | 1 | inj | 0.887 | 0.921 | 0.948 | 0.976 | 0.993 | 0.999 |
| 0.05 | 2 | batch | 0.978 | 0.987 | 0.993 | 0.998 | 1.000 | 1.000 |
| 0.10 | 1 | inj | 0.843 | 0.889 | 0.926 | 0.965 | 0.989 | 0.999 |
| 0.10 | 2 | inj | 0.916 | 0.946 | 0.968 | 0.988 | 0.997 | 1.000 |
| 0.20 | 1 | inj | 0.787 | 0.850 | 0.900 | 0.953 | 0.986 | 0.998 |
| 0.20 | 1 | batch | 0.872 | 0.914 | 0.946 | 0.977 | 0.994 | 0.999 |
| 0.20 | 2 | inj | 0.880 | 0.923 | 0.955 | 0.984 | 0.996 | 1.000 |

* **F7 (exact tabular success cache, NUMERICAL).** Four instances, `theta_old = theta - 0.5 k u`, `k in {0, .5, 1, 2, 3, 4, 6}`.
  Exact IS is direction-exact for every `k` (orthogonal part below 1e-14), and its mean grows like `1/J_old` (26.98 at `k = 6`, seed 5).
  `SNR(k) <= 1.0051 SNR(0)`: there is a small non-monotonicity at `k = 0.5`, because a slightly stale success law can be a marginally better IS proposal.
  At `k = 6`, SNR is 12–65% below `SNR(0)` with exact IS and 11–85% below with `cbar = 2`. Truncation at `cbar = 2` creates an orthogonal bias of up to
  3.0x the projected signal at `k = 6` (seed 9: 1.35 against 0.44). Hence the staleness cap.

**Answer to (b).** In the stated model the MSE-optimal member of `|A|^gamma e^{-lambda k}` sits on the boundary: `gamma* = 0`
for binary rewards (F4) and `lambda* = +inf`, i.e. deterministic freshest-first (F2, F3). This is exact under the dominance hypothesis and
within 1% on the exact tabular instances of F7. **The hypothesis is not universal (cx3):** when ascent sharpens `nu_theta` toward a frequent success while the
variance-optimal proposal `∝ nu |S|` wants mass on a rare high-score success, stale success laws are better proposals. On the 3-action bandit, SNR rises
with `k` by 1.23 / 1.46 / 1.86. Its effect on `Phi` is small there because `P0^G` is small. Freshest-first remains the default rule of the opt-in IS mode because it is safe
under the hard `K_MAX`, not because it is optimal. Under the advantage-only default the selection question does not arise, since staleness never enters.
**F10 (IS-corrected selection, PROVEN).** If entries are drawn with probability `q_j` and reweighted by `1/(N q_j)` (unbiased for the pool mean), the trace
variance `(1/N^2) sum_j E|X_j|^2/q_j - |mean|^2` is minimised by `q_j ∝ sqrt(E|X_j|^2)` (Cauchy–Schwarz). For `X_j = w_j A_j S_j` this is `∝ |A_j| |S_j| w_j`,
whose `|A|` exponent is 1 only when `|S|` and `w` are flat. cx3's instances (`gamma* = 2.18` and `0.36`) show that no fixed `gamma` is right. Use the forward-computable
score energy `sqrt(W_j)` (THM-E1) in place of `|S_j|`. If randomisation is wanted, for example to diversify reuse across steps (not modelled),
`lambda = 2` keeps at least 98.6% of `Phi*` on the whole table, and `lambda = s2_hat` is the exact SNR-proportional rule for untruncated weights.
For graded rewards, `gamma` is a shaping exponent (F5). Keep `gamma = 0` unless the power-transformed objective is wanted.

### 4b. GAP-R1 — the staleness guard for success caches (CORRECTED)

**What failed.** The F6 guard `k s2 <= sigma^2_max(cbar = 2, 5%) = 0.3574` was derived for `log rho ~ N(-sigma^2/2, sigma^2)`, i.e. `E_c rho = 1`. e9-builder's
exact check (`scratch/coord-3/wave3/e9/trunc_check.py`: 64 contexts x 3 reward worlds, step 0.3 along `grad J`, `cbar = 2`) applied it with the
behaviour-law variance and the naive `rho` to a success cache. There `E_c rho = J/J_old` (median 1.7–2.6, max 6.7 at k = 4). Truncating `rho` at 2
is truncating the mean-one conditional ratio `rho_c = rho J_old/J` at `2 J_old/J`, which can be below 1. Relative bias among passing contexts: 0.28 (k = 2),
0.75 (k = 4), 0.96 (k = 8). It is reproduced in my model family by `test_e3_gapR1_corrected_guard_and_impossibility`.

**Corrected guard (two changes).**
1. *Truncate the scaled weight `omega = Jhat rho` (T1.4), not `rho`.* `omega = (Jhat J/J_old) rho_c`, so truncating `omega` at `cbar` truncates `rho_c` at
   `cbar_eff = cbar/(kappa_hat J)`. This is `>= cbar` whenever `kappa_hat J <= 1`; it always holds for `Jhat = J_old`.
2. *Measure the log-variance under the cache law.* `log rho_c = log rho + const`, so `Var_c(log rho_c) = Var_c(log rho)`, which is invariant to the unknown
   `J/J_old` and estimable as the sample variance of `ell_j` over the cached entries. This is the "self-normalised conditional ratio" route, done exactly.

```
IS replay allowed for entry j  <=>  k_j <= K_MAX  and  k_j * s2_q <= SIGMA2_MAX = 0.3574   (cbar = 2; 0.1638 for 1%)
s2_q = two-pass fp32 sample variance (ddof = 1) of ell_i / sqrt(max(k_i, 1)) over the context's cached successes with k_i <= K_MAX (needs >= 2; else adv_only)
```
Under the log-normal model for `rho_c` this keeps the relative truncation bias at most `BS(sigma, cbar_eff) <= BS(sigma, 2) <= 5%` (F6 table, same constant).
With equal ages this is exactly `Var_c(ell) <= 0.3574` at staleness `k_j`, the form validated below. With mixed ages, the spread of the drift means across ages inflates `s2_q`,
which is conservative. (An earlier message of mine said "Var/k <= 0.3574", which is looser by a factor `k`. That was wrong; the guard is `k_j s2_q <= 0.3574`.)
**Validation (exact, NUMERICAL):** on e9-builder's world every passing (context, k <= 8) pair has truncation bias **exactly 0**. That is 623 passing pairs over the
three reward worlds (191 contexts): 63+63+55+4, 64+64+61+21, 64+64+64+36 for k = 1, 2, 4, 8. On my 240 pairs (k <= 4), 232 pass, all with bias 0.
For the naive weight, the analogous guard with `cbar_eff = cbar/r_hat`, `r_hat = mean_j rho_j` (self-normalised estimate of `J/J_old`), still
fails: 0.052 / 0.073 / 0.094 at k = 4. So the naive weight is not supported.

**R1-imp (PROVEN): no sample-based guard can be uniformly valid.** Take `rho_c in {a, b}` with mass `q` at `b`, mean 1, `J = 0.073`, `b = 308`, `q = 0.003`.
Then `Var(log rho_c) = 0.206 <= 0.3574`, yet the scaled weight loses 84% of its mass to truncation at 2. The atom is unseen in 32 cache draws with probability 0.91,
so any statistic of those draws cannot tell this law from the atom-free law with bias 0. e9-builder's k = 16 context (2-point support, `Var_c = 0.298`, bias 0.92)
is a concrete instance. The exact Scarf certificate with the *true* `(mu, Var)` of `omega` is never fooled (`B/mu = 0.909 >= 0.894` there), but it needs moments
dominated by the unseen atom. Consequences: the guard is a calibrated model-based rule, and `K_MAX` must stay as a hard cap. The cap is what removes the k = 16 failures.
**Pathwise zero-bias certificate (exact).** If no injected entry in the batch has `omega_j > cbar`, the realised update equals the untruncated, unbiased-scale
estimator's realisation. Report `n_truncated`.

**R1-beta (push-down level for the advantage-only default; binary rewards).** For binary `R`, `Y` (the fresh push-down only) has `E[Y | D] ∥ grad J`, so F0 applies with `t > 0`. For graded `R`
`t` can be negative (T1.5), and no `beta > 0` is then safe. With `Y` the fresh push-down only, F0 gives
`Phi(beta) = (s + beta P t)^2/(Q + beta^2 P v)`, `beta* = tQ/(sv)`, and `Phi(beta) >= Phi_base` iff `beta <= beta_thr = 2sQPt/(s^2 Pv - Q(Pt)^2)`, with `beta_thr >= 2 beta*` (PROVEN).
For small `J`, `beta* ≈ J E[|S|^2 | R=1]/E[|S|^2 | R=0]` (about `3.3 J` on the test set). So the fixed `beta = 1/G` overshoots on very hard contexts: seed 8, `J = 0.014`,
`beta* = 0.046`, `Phi` ratio 0.665. The capped level `beta = min(m/(G+m-1), Jhat)` never lost on the tested set (NUMERICAL).

---

### 5. Covariance gate (part (c))

Per token, `ell_t = log p_theta(z_t|h_t)`, `H_t = H(p_theta(.|h_t))` and `A_t` is the detached advantage. Detaching the set `T` sets the token weight
`kappa_t = 1{t in T}` to zero. `T` may depend on everything: the token, `R_g`, the other samples and batch ranks.

**G0 (CORRECTED: not a history reweighting).** The gate weight depends on `z_t` and on `R_g`, not only on `(z_{<t}, tau_{-g})`, so
Lemma B0 does not apply. The exact expected update follows from the tower property on `(h_t, z_t)`, which is valid for any weight. In
tabular coordinates:

```
E[U]_{(h,a)} = pi(h) p(a|h) ( K(h,a) - sum_z p(z|h) K(h,z) ),   K(h,z) = E[(1 - kappa_t) A_t | h_t = h, z_t = z],
bias_{(h,a)} = -pi(h) p(a|h) ( K^kappa(h,a) - sum_z p(z|h) K^kappa(h,z) ),   K^kappa(h,z) = E[kappa_t A_t | h, z].
```
* The gate is **unbiased iff** `K^kappa(h, .)` is constant in `z` at every reachable `h` (tabular "iff", as E1 Thm 1(ii)). A gate selected
  by an `A`-dependent statistic generically violates this.
* The gate is a **history reweighting iff** `K(h,.) - Kbar(h)` is proportional to `Q(h,.) - V(h)` at every `h`. Instance (`K=2`, `L_max=2`, `G=3`, top-1 token per
  group detached): the natural statistic gives `|bias| = 0.090` against `|grad J| = 0.209`, with per-history block cosines `0.801, 0.9998, 0.841`.
  The batch-centred Clip-Cov statistic gives `|bias| = 0.064` and block cosines `0.893, 0.9998, 0.940`. The direction changes inside a history block, which no history
  reweighting can do.

**Literature definitions (Cui et al., arXiv 2505.22617, eq. 10; opened by lit3).**
`Cov_t = (log pi(y_t) - mean_N log pi)(A_t - mean_N A)`, with means over all `N` tokens of the batch.
* Clip-Cov detaches `floor(r N)` tokens drawn uniformly at random from `{Cov_t in [1, 5]}`, `r = 2e-4`.
* KL-Cov adds `beta |log pi - log pi_old|` (`beta = 1`) on the top `k N` tokens by `Cov_t`, `k = 2e-3` (7B) or `2e-4` (32B).
* Their runs filter out all-correct and all-wrong prompts, so they contain no degenerate groups.

G0 applies verbatim to random-band selection, with `kappa_t` replaced by its selection probability. G4 gives `|bias| <= sqrt2 r max|A|` per
token-normalised update (`2.8e-4 max|A|` at `r = 2e-4`). For the `|x|` penalty of KL-Cov, the autograd convention `sign(0) = 0` makes G5 hold on-policy.
Away from `theta_old` the gradient is `beta sign(log rho) s_t`, a constant-magnitude L1 proximal pull.

**G1 (exact per-token entropy effects, PROVEN).** At history `h` with next-token law `p`, a token update `A s(h,z)` changes `H(h)` at
first order (per unit step) by

```
natural (per-history Fisher preimage, F_h (e_z/p_z) = e_z - p):  dH = -A (ell_z + H)
vanilla logit gradient:                                         dH = -A [ p_z (ell_z + H) - sum_a p_a^2 (ell_a + H) ]
```
(complex-step checked, `K` up to 50). Gate statistic: `C_t = A_t (ell_t + H_t)`. `C_t > 0` means the token lowers entropy.
The batch-centred Clip-Cov statistic `(ell_t - mean ell)(A_t - mean A)` is the same product with batch means in place of the
per-history centering `-H_t = E_p[ell]` and the baseline-centred `A`.

**G2 (expected statistic = policy covariance, PROVEN).** For any valid (E1 Thm 1) baseline,
`E[(1/G) sum_{g,t} A_t (ell_t + H_t) 1{h_t = h}] = pi(h) Cov_{z ~ p(.|h)}(log p(z|h), Q(h,z))`. Proof: `E[A | h,z] = Q(h,z) - E[b | h]`, and
`E_p[ell + H] = 0` removes the baseline. So the natural first-order entropy change of the expected update is
`-eta sum_h pi(h) Cov_p(log p, Q)`. (Enumeration, `G in {2,3}`: error below 1e-14.)

**G3 (first-order entropy trust region, PROVEN, pathwise).** Write `dH1(T) = -eta sum_{t not in T} C_t` for the first-order natural entropy change of the
kept update. It is additive over tokens, so:
(i) the fraction gate (top `n` by `C` among `C > omega`) maximises `dH1` over all `|T| <= n`;
(ii) detaching every `C_t > 0` gives `dH1 >= 0`, so entropy does not decrease at first order;
(iii) the **budget gate** (greedy, largest `C` first, until `sum_{kept} C <= B`) is the minimum-cardinality detachment enforcing
`dH1 >= -eta B`. This is the precise sense in which the gate is a trust region: a one-sided constraint on the linearised
entropy change, achieved with the fewest detached tokens. It is **not** a KL trust region.
(Brute force over all subsets of 10 tokens, 40 random batches.)

**G4 (bounded change and bias, PROVEN).** In logit coordinates, pathwise
`|U_gated - U| <= (1/Nnorm) sum_{t in T} |A_t| |s_t| <= sqrt2 |T| max|A| / Nnorm`, where `|s_t|^2 = 1 - 2 p_t + sum_a p(a|h_t)^2`. Taking expectations,
`|bias| <= E[sum_T |A_t| |s_t|]/Nnorm`. A fraction cap `f` gives `|bias| <= sqrt2 f max|A|` per token-normalised update. For a general parametrisation
multiply by `|J_logits|`.

**G5 (KL-Cov-type penalties, PROVEN).** A token penalty `psi(log rho_t)` with `psi'(0) = 0`, where k2 is `x^2/2` and k3 is `e^x - 1 - x`, has **zero gradient at
`theta = theta_old`**. It does nothing on the first on-policy step and acts only on later PPO epochs or minibatches. Away from `theta_old` its gradient
`psi'(log rho) s_t` reduces `|log rho_t|`: a proximal term restricted to the selected tokens. Its expectation is a selection-weighted divergence,
`sum_h pi_old(h) sum_z p_old(z|h) P(t in T | h,z) psi(log rho(z|h))`. For k3 with `T` = all tokens this equals `KL(p_old || p_theta)` per position.

**G7 (REFUTED: the gate is not direction-safe; cx3, verified exactly).** G4 bounds the change *absolutely* (`<= sqrt2 f max|A|`). It is not small relative to `grad J`.
* One-step bandit `pi = (0.9, 0.1)`, Bernoulli rewards `q = (0.51, 0.49)`, `G = 4`, LOO, top-1 token per group detached:
  `<E U_gate, grad J>/|grad J|^2 = -17.32` (nat) and `-11.26` (batchcov with stable index tie-break; cx3 reports `-10.46` with exact ties). The ungated value is 1.
* At exactly flat rewards (`q = (0.5, 0.5)`), `grad J = 0` but `E U_gate != 0`, and `<grad H, E U_gate> > 0`. The gate adds a reward-independent, entropy-increasing drift,
  which is its purpose as an entropy regulariser. When the reward signal is weak this drift dominates and reverses the ascent direction.
* cx3 also reports a variance increase: TrCov ratio 1.21 and MSE ratio 1.22 for top-1 batchcov at `pi = (0.8, 0.2)`, `q = (0.7, 1.0)`, `G = 4`.
* **Ties:** batchcov has exact cross-action ties, `(ell_i - ellbar)(A_i - Abar)` equal for tokens of different actions. Any tie-break, including float noise, is then
  non-exchangeable: the expected update depends on sample order. The stable index tie-break of `_e3_select_gate` makes it deterministic, not symmetric.
Consequence: the gate stays **off by default**. When enabled it should be read as an entropy regulariser with an absolute bias budget, not as a variance-reduction or
direction-preserving device.

**G6 (GAP).** No exact statement for Adam-preconditioned updates, where the per-token effect needs the preconditioner, or for the true (non-linearised)
entropy change. Entropy-collapse prevention is proven only at first order.

---

### 6. Defaults and guards (copy-paste)

Lead decision: replay defaults to **advantage-only reuse** (`a = 0`), and IS replay is opt-in. Rationale: zero staleness bias, direction exact (T1, T1.3), no ratio,
no guard to trust (R1-imp). F9 shows scaled IS has the higher `Phi` when its guard holds; that is why it is kept as an option.

```
REPLAY_ON        = True      # trigger: max_g R[q,g] == 0 (exact compare)
REPLAY_MODE      = "adv_only"    # DEFAULT: cached successes enter only the baseline; no stale score term (a = 0)
M_INJECT         = 2         # cached successes counted per degenerate group, <= #eligible (any age in adv_only mode)
BETA             = "capped"  # fresh A_g = -beta; beta = min(sum R'/(G+m-1), JHAT) if JHAT available, else sum R'/(G+m-1)  (R1-beta)
allow_graded     = False     # DEFAULT: replay (both modes) acts only on contexts whose rewards are in {0,1}; graded rewards: no-op, bit-identical
                             # (T1.5; cx3 reversal -5.66). True: opt into Psi = J + (b/G)(1 - P(R=0)^G); J-loss of its maximiser <= b/G
# ---- opt-in: REPLAY_MODE = "is_scaled" ----
A_REP            = 1.0
RATIO            = "seq_trunc_scaled"  # omega = exp(min(ell + log(JHAT), log C_BAR)); ell in fp32/fp64 from fp32 logprobs (T1.4)
JHAT             = "per-entry"  # stored behaviour success rate: trainer's per-prompt estimate, else LOO rate of the original group;
                                # JHAT == 0 -> no score term (advantage-only). No JHAT available -> advantage-only mode for all entries.
                                # NEVER the naive rho with a success cache (F9: 20-85x LOO MSE).
C_BAR            = 2.0       # bias <= M B(2, chi2) <= M chi2/4 (tight: B), second moment <= 2 M^2
K_MAX            = 2         # with the LOO-rate JHAT (F9); 4 with a tracked per-prompt JHAT. Hard cap, always enforced (R1-imp)
SIGMA2_MAX       = 0.3574    # corrected guard (§4b): entry j passes iff k_j * s2_q <= 0.3574, s2_q = two-pass fp32 Var (ddof 1) of ell_i/sqrt(max(k_i,1)) over >= 2 cached successes;
                             # entries failing it fall back to adv_only. Never applied to the naive rho.
SELECT           = "freshest"    # gamma = 0, lambda = +inf; soft option q ∝ exp(-2.0 k)
BASELINE         = "W"       # combined-group LOO: fresh A = -sum R'/(G+m-1), replay A' = R' - (sum R' - R')/(G+m-1)
ADV_ONLY_FALLBACK= True      # is_scaled mode: entries with k > K_MAX, JHAT == 0, or failing SIGMA2_MAX act as adv_only
GATE_ON          = False
GATE_STAT        = "nat"     # C_t = A_t (ell_t + H_t);  option "batchcov" = (ell - mean ell)(A - mean A)
GATE_FRACTION    = 2e-3      # => |Delta| <= sqrt2 * 2e-3 * max|A| per token-normalised update (G4)
GATE_OMEGA       = 0.0       # only entropy-lowering tokens are eligible
GATE_BUDGET      = None      # optional entropy budget B (G3 iii) instead of a fraction
```
* **No-regression guard:** if no group is degenerate, or no degenerate group has an eligible entry, or the gate is off or its budget is 0, the
  output is bit-identical to the base estimator; the code path does not touch it (`test_e3_guard_bit_identical_and_lowprec` at
  `N in {1024..32768}`).
* **Bias certificate:** `trunc_excess = mean_j (omega_j - C_BAR)^+` is an unbiased estimate of `E_c[(omega - C_BAR)^+]`, and
  `|replay bias| <= A_REP max|A'| max|S| trunc_excess` in expectation (T2a). The guard (heuristic) lowers the effective `K_MAX` by one when the running
  `trunc_excess / mean min(omega, C_BAR)` exceeds 0.05.
* **Precision:** the sequence log-ratio must come from fp32 logprobs. With fp32 storage and fp32 sequential accumulation,
  `|ell_hat - ell| <= u sum_t(|lp_new| + |lp_old|) + (L+1) u (sum_t |Delta_t| + u sum_t(|lp_new|+|lp_old|))`, `u = 2^-24`
  (observed below 1.2e-5 at `L = 4096`). With (1,8,7) logprobs the first term becomes `2^-8 sum|lp|`. The observed median error is 0.06 nats at
  `L = 1024` and 0.12 at `L = 4096`, a 6–12% weight error, so (1,8,7) logprobs are not acceptable. The weight is formed in log space and cannot overflow.

* **Precision (fp3, `scratch/coord-3/wave3/fp/FP_E3.md`, `test_fp_e3.py`).**
  * The truncated weight `exp(min(ell, log cbar))` (and `omega`) is decision-free and Lipschitz, so rounding has no flip term (FP-E3 §1).
  * PPO-style clip *decisions* after a monotone rounding flip on exactly one interval of length at most ulp/2 next to the threshold (FP-E3 Thm 1.2). The induced gradient bias
    has one sign. Decide on the binary32 log-ratio before rounding, or put the thresholds on rounding midpoints (FP-E3 Cor 1.3).
  * Storing logprobs in (1,8,7) is ruled out. fp3's failing input (`T = 1024`, `|lp| = 1.3`, exact `rho = 1`) gives `rho_hat = e^-4`, and a recursive (1,8,7) sum stagnates at -512.
    This confirms the precision bullet above (FP-E3 Thm 1.5).
  * Stable forms (FP-E3 §6): the certificate term is `cbar * expm1(ell - ln cbar)^+`, and `log trunc_excess = ln cbar + LSE_j log expm1(x_j) - log n`. The naive `mean exp(ell) - cbar`
    overflows fp32 for `ell > 88.72`. The gate statistic `ell_y + H = sum_j p_j |s_j| - |s_y|` with `s = z - max z` is LSE-free (Prop 6.3). The naive `ell + H` is exact only
    if both terms use the same computed LSE; with separate kernels it loses 4.7% at `p = 1 - 1e-7`, which matters for logged statistics but not for top-0.2% selection.
    The vanilla statistic needs the centred form `sum_a p_a^2(ell_a + H) = Cov_p(p, ell) >= 0` in (1,8,7).
  * Final replay formulas (FP-E3 §6.11):
    * Adding `log JHAT` costs at most 2.4e-6 for `JHAT >= 1e-3`. `JHAT = 0` correctly gives `omega = 0`, but an empty counter `0/0 = NaN` propagates through `min`. Guard: `JHAT := 0` when the counter is empty.
    * The §4b guard variance must be computed **two-pass in fp32** (FP-E3 Thm 6.4: the mean error enters only quadratically). Relative error at the threshold
      is at most 5.6e-6 at `n = 2`. Welford gives 2.4e-3 and one-pass up to 3.8e2.
    * `n_truncated` can flip only in the band `|ell + log JHAT - log 2| <= E_ell + c_f u |log JHAT| + 3e-8`. `omega` itself is decision-free.
  * Soft selection: draw Gumbel noise in fp32. **Failing input:** `gamma > 0` with every eligible `A = 0` makes all logits `-inf`, and a max-shifted softmax returns NaN.
    Guard: fall back to freshest-first. The default (freshest-first on integer `k`) has no floating-point decision.
  * The covariance gate: the batch-centred Clip-Cov statistic is fragile in low precision. Recursive (1,8,7) means stagnate, and f7 inputs create tie blocks,
    so the top-k is chosen by position. The `nat` statistic `A(ell + H)` has no batch means and changes the selected set by at most 1.2%.
    Use binary32 scores and the certified top-k of FP-E3 Thm 2.2, which recomputes the ambiguous candidates exactly; it matched the exact top-k in 72/72 runs.
    `_e3_select_gate` (stable index tie-break, exactly `n` tokens) is the reference; a tie-inclusive selection overshoots `n`.

### 7. Complexity and crossover

Let `f_D` be the fraction of degenerate groups.
* Extra forward tokens: `N f_D M_INJECT / G`, from recomputing current logprobs of the injected tokens. With `G = 8`, `M_INJECT = 2`, `f_D = 0.25` this is
  `0.0625 N`: 64, 128, 256, 512, 1024, 2048 extra tokens at `N` = 1024 … 32768. At `f_D = 0` it is exactly 0.
* Ratio flops: 2 per injected token (subtract, accumulate) plus 1 exp per entry.
* Cache storage: 4 B per cached token (fp32 old logprob) + 4 B per entry (staleness) + 4 B per entry (reward), on top of the token ids.
* Gate: 2 flops per token for `C_t`, plus `O(N)` selection (argpartition). It needs `H_t` per position, which RL frameworks already compute; otherwise it fuses into the
  logsumexp pass. With per-shard selection, the inter-shard wire scalars are 0 for both replay and gate. A global top fraction would need one gather of
  `n_gate` scalars per shard.
* Crossover: there is no small-`N` regime where the method costs anything without being triggered. The guard makes `N = 1024` with no degenerate groups bit-identical.

### 8. Literature (sources opened by `lit3`; note `notes/coord-3/literature/LIT-E3-E5-E9.md`)

* **ARG, arXiv 2610.11128, App. D, Prop D.2/D.3 [OPENED]: exact solution of the fresh case.** Setting: `G` responses conditioned on all failing; one uniformly
  chosen failure is replaced by `Y ~ Q`, `Q` supported on `C`; std-normalised advantages; no ratio. Result: `E[g | D] = c_G grad[log(p/(1-p)) - KL(Q || nu_theta)]`
  at `theta_old`, `c_G = (G-1)/(G(1/sqrt G + delta))`. Prop D.3 covers `m` inserts.
  *Relation to T1.* Both describe the same object. Their statement is **conditional on `D`** with std normalisation (constant `c_G`); T1/T1.3 give the **unconditional** total
  estimator with LOO advantages. Conditioning my T1.3 on `D` at `k = 0`, `Q = nu_theta`, `a = 1` gives
  `E[U_D | D] = (1/G)[grad J/J + grad J/(1-J)] = (1/G) grad log(J/(1-J))`. This is their field with `c_G` replaced by `1/G`, the LOO normalisation. With general `Q` and no
  ratio, T2c gives their `- KL(Q || nu_theta)` term. So in the fresh case the field is the same up to the advantage normalisation constant, and the estimators
  differ only in std versus LOO.
  *What E3 adds:* (i) staleness, `Q = nu_old` generated by `p_{theta_k}`: exact IS gives `grad J/J_old` (T1), and the exact scaled weight `J_old rho` removes the
  tilt (T1.4); (ii) the unconditional field, so the cross-context objective `sum_q Phi_q(J_q)` (T1.1); (iii) truncation bias, sharp in chi^2 (T2a), and the
  first-order bias of token ratios (T2b); (iv) the second moment, SNR additivity and the selection frontier (T1.2, F0–F9).
* **AR3PO, arXiv 2509.25808 [OPENED]**: buffer of past correct responses. One random `o_c` replaces a wrong response when everything fails.
  * Option II (advantage-only: `o_c` only enters the group mean) is the `a = 0` corner of T1.3: `grad J [1 + (1-p)^(G-1)/G]`, with zero staleness bias.
  * Option I uses the ratio `pi_theta'/pi_theta` with the *current rollout* policy as denominator, which their own text calls biased.
  * Their Table 2: Option II 43.1 > Option I 42.8 > direct replay 41.8.
  * **Should advantage-only be the default?** Yes, by lead decision (§6): it has zero staleness bias and needs no guard, and no sample-based guard is uniformly valid for IS (R1-imp).
    Its fixed-`beta` weakness (33% `Phi` loss on the hardest context at `beta = 1/G`) is removed by the cap `beta = min(m/(G+m-1), Jhat)` (R1-beta). Scaled IS
    (T1.4) is opt-in. When its guard holds it reaches higher `Phi` (F9: 2.0x against 1.16x base at equal MSE). Naive IS is excluded.
* **ExGRPO, arXiv 2510.02245v2, App. D Thm 1**: the unbiasedness claim does not cover group-mean advantages with replay (T1.3 remark).
* **POPO, arXiv 2606.01281**: claims filtered-success replay makes IS "ill-defined". T1/T2c show that the filtered law is `p_old(.|C)`, which is tractable up
  to the scalar `J_old`, and that the naive ratio gives `grad J/J_old` exactly.
* **Clip-Cov / KL-Cov, Cui et al., arXiv 2505.22617 [OPENED]**: the exact statistic, selection and defaults are quoted in §5. Their Lemma 1 / Thm 1 (PG:
  `Delta H ≈ -eta Cov(log pi, pi A)`) and Thm 2 (NPG: `Delta H ≈ -eta Cov(log pi, A)`) are first-order, tabular-softmax statements about the expected
  update. G1 is their per-token, pathwise decomposition (exact), and G2 is the expectation of the NPG form under any valid baseline. G0 (bias), G3 (trust-region
  reading), G4 (bounded change) and G5 (on-policy zero gradient) are not in the paper; lit3 found no bias analysis there.
  **Action-dependent masks.** Clip-Cov (selection by the token's own `log pi` and `A`), M2PO (arXiv 2510.01161 [OPENED]: greedy masking by the token's own
  `(log r)^2`) and IcePop (arXiv 2510.18855 [OPENED]: mask `k in [0.5, 5]` on the realised ratio `pi_train/pi_infer`) all weight tokens by functions of the
  sampled action. By G0 they are outside the Lemma B0 class: their expected update is the tabular formula of G0 with `K(h,z) = E[(1-kappa)A | h, z]`,
  biased unless `E[kappa A | h,z]` is constant in `z`. This agrees with lit3's reading.
* **A-3PO (arXiv 2512.06547)**: a tempered trust ratio clipped at `1 +- eps` is the full ratio clipped at `[(1-eps)^d, (1+eps)^d]`, so `B((1+eps)^d, chi2)` applies.
  **VCPO (arXiv 2602.17616)**: the population ESS fraction is `1/(1+chi2)`, consistent with `E rho^2 = 1 + chi2` in T2a. **M2PO (arXiv 2510.01161)**: not used.
* The bound `B` and the conditional-TV inequality came from lit3 as scout claims. Both are proven and machine-checked here (T2a(iii), T2d). The attribution of
  `B` to Scarf (1958) / Lo (1987) is lit3's **[UNVERIFIED]** recollection; the formula itself is verified (explicit attaining laws plus LP).
* **TOPR, arXiv 2503.14286 [OPENED]**: no IS on non-negative rewards is the no-IS corner of T2c for stale successes; its bias is `-grad KL(nu_old || nu_theta)`.
  **CISPO, arXiv 2506.13585 [OPENED]**: a stop-gradient weight `clip(r, ., 1+eps_high)` is truncated IS, so T2a applies with `c = 1 + eps_high` (token level: T2b).
  **AReaL, arXiv 2505.24298 [OPENED]**: staleness bound `eta = 4` (coding) / `8` (math) with an unclipped behaviour ratio, i.e. untruncated IS with second moment `1 + chi2`. This is
  consistent with `K_MAX = 4` only when `JHAT` is accurate.


### 9. Follow-ups (each with a measurable gain)

1. **E3-F1: the best `JHAT`.** T1.4 shows that any trajectory-independent `JHAT` keeps per-context direction exactness. F9 shows that the noise of `JHAT/J_old`
   is what limits `K_MAX` (LOO proxy: `K_MAX = 2`; true `J_old`: robust to `k = 8`). Target: the MSE-optimal shrinkage of the LOO rate toward a per-prompt
   running estimate (Beta posterior), with its exact `kappa_q` tilt, and the `K_MAX` it supports.
2. **E3-F2: reuse-aware selection.** Freshest-first reinjects the same entry across consecutive steps. Model the cross-step correlation of
   repeated injections and find when a finite `lambda` (or without-replacement-over-time) beats F3. The gain is measured in effective
   samples per update.
3. **E3-F3: preconditioned entropy gate.** Derive the per-token first-order entropy effect under a diagonal (Adam) preconditioner on the
   logit or unembedding coordinates and a second-order bound on the true entropy change. This would close G6 and give an exact entropy floor.
4. **E3-F4: difficulty-scaled staleness cap (lit3 C-E3-1).** By T2d and T2a, the success-cache divergence is amplified by `1/J_old`. Prove a per-context
   `k_max(J) ~ J/eps` that keeps the truncation certificate below `eps`, and measure the `Phi` gain over a global `K_MAX` on F8-type instances.

### 10. Files

* `scratch/coord-3/wave3/e3/PART_E3.md` (this file)
* `scratch/coord-3/wave3/e3/test_e3_replay.py` (20 tests, about 2 s; reference implementation `_e3_group_update`, `_e3_batch_update`,
  `_e3_select_gate`, `_e3_budget_gate`, `_e3_kmax`)


# Part B — Floating-point analysis

*Merged from `scratch/coord-3/wave3/fp/FP_E3.md`.*

## FP-E3 — Floating-point analysis of stale replay: importance ratios, clip decisions, covariance gate

Coordinator 3, wave 3, precision analyst `fp3`. Machine checks: `test_fp_e3.py` (17 tests, self-contained, 1.6 s).
Exploration scripts (numbers below are reproduced by them, JSON alongside): `explore_e3_ratio.py`,
`explore_e3_midpoint.py`, `explore_e3_cov.py`, `explore_e3_natgate.py`, helpers `fpw3.py`.

### 0. Arithmetic model

Shared with FP-E1 (THM-E1 Part B §0); extended by `e4m3`.

| tag | format | p | unit roundoff u | underflow term η_F | notes |
|---|---|---|---|---|---|
| `b64` | binary64 | 53 | 2^-53 | 2^-1075 | reference |
| `b32` | binary32 | 24 | 2^-24 | 2^-150 | numpy float32 `exp`: c_f ≤ 4 |
| `f7` | (1,8,7): every op `rn_1_8_7(binary32 op)` | 8 | **2^-8** | 2^-134 | correctly rounded (FP-E1 Lemma 0.2); 2^-7 is the machine epsilon |
| `e4m3` | OCP FP8 E4M3FN, RN-even, satfinite | 4 | 2^-4 | 2^-10 | max 448, min normal 2^-6, subnormal step 2^-9; simulator `fpw3.rn_e4m3` matches `verify/i3_fp8_ref.rn_e4m3` on 10^6 random values plus every tie and boundary point |

Every rounding satisfies both |fl(x) − x| ≤ u|x| + η_F and **|fl(x) − x| ≤ u|fl(x)| + η_F** (Higham (2.5)). The second form
gives bounds in terms of *computed* quantities, so they can be evaluated at run time. In the RN formats a comparison
between two floating-point numbers is exact, including a mixed comparison such as `float32 < float64 constant`.

Notation: lp_new, lp_old are the log-probabilities of the sampled token, Δ = lp_new − lp_old, ρ = e^Δ, PPO clip
thresholds ℓ_hi = log1p(ε), ℓ_lo = log1p(−ε) (ε = 0.2 in all tables), truncated IS w = min(ρ, c̄).
γ_n = nu/(1 − nu).

---

### 1. Importance ratios and clip decisions (claim 1)

#### 1.1 Pipelines studied

| id | what is stored / computed | typical origin |
|---|---|---|
| **P-a** | lp_new, lp_old rounded to F; Δ̂ = fl_F(lp̂_new − lp̂_old) | replay buffer stores log-probs in bf16 / fp8 |
| **P-b** | Δ₃₂ = fl₃₂(lp₃₂,new − lp₃₂,old), then Δ̂ = R_F(Δ₃₂); decision on Δ̂ | log-ratio formed in fp32, stored in F |
| **P-c** | decision on Δ₃₂ (before any rounding to F); only the clipped value is rounded to F | recommended |

Decision domains: **ratio**: ρ̂ = fl_F(exp Δ̂) compared with the constants 1 ± ε. **log**: Δ̂ compared with ℓ_hi, ℓ_lo
(binary64 constants).

#### Theorem 1.1 (computable log-ratio error bounds)
(a) P-a: |Δ̂ − Δ| ≤ E_a := u|Δ̂| + u(|lp̂_new| + |lp̂_old|) + 3η_F.
(b) P-b: |Δ̂ − Δ| ≤ E_b := u_F|Δ̂| + η_F + u₃₂(|Δ₃₂| + |lp₃₂,new| + |lp₃₂,old|).
(c) P-c: |Δ₃₂ − Δ| ≤ E_c := u₃₂(|Δ₃₂| + |lp₃₂,new| + |lp₃₂,old|).
(d) Ratio value: ρ̂ = fl_F(exp Δ̂) satisfies |log ρ̂ − Δ| ≤ E + c_f u/(1 − u) (+ 4u₃₂ for the f7 path, whose exp is
evaluated in binary32 before `rn_1_8_7`). The relative error of ρ̂ is ≤ e^{that} − 1.

*Proof.* (a) Each stored lp̂ satisfies |lp̂ − lp| ≤ u|lp̂| + η_F. The difference of two F numbers is rounded once
(f7: FP-E1 Lemma 0.2; e4m3: the binary64 difference of two e4m3 numbers is exact), so
|Δ̂ − (lp̂_new − lp̂_old)| ≤ u|Δ̂| + η_F. Apply the triangle inequality. (b), (c): the same steps with the binary32 roundings, then one
more rounding into F. (d) ρ̂ = e^{Δ̂}(1 + δ)^{±c_f} and |log(1 + δ)| ≤ u/(1 − u). ∎

*Sharpness / check.* There are 400 000 tokens per drift level σ ∈ {0.1, 0.3, 1.0}: 16-way softmax, random temperature, the sampled token,
and new logits = old + σ·N(0,1). The maximum of |Δ̂ − Δ|/E is 0.950 (b32), 0.9997 (f7 P-b), 0.9999 (e4m3 P-b),
**never above 1**. The bound is attained to 3·10^-4.

**The bound exposes the main defect of P-a: its error is u·(|lp_new| + |lp_old|), not u·|Δ|.** Near the clip boundary
|Δ| ≈ 0.2 while |lp| is O(1–10). Storing log-probs in a low-precision format therefore turns a relative error into an
absolute error that is 5–50 times the precision the clip test needs.

#### Theorem 1.2 (exact flip set of a decision taken after a monotone rounding)
Let φ: ℝ → ℝ be non-decreasing. Examples are RN/RD/RU into any format, and the composite Δ ↦ fl_F(exp(fl_F(Δ))) with a monotone
`exp`. Let τ be the computed threshold and ℓ the exact one. Compare the computed decision d̂(Δ) = 1{φ(Δ) > τ} with
d(Δ) = 1{Δ > ℓ}. The flip set {Δ : d̂ ≠ d} is **a single interval with endpoint ℓ, lying on one side of ℓ**:
(ℓ − a, ℓ] or (ℓ, ℓ + b).
If φ = r is a faithful rounding and τ = ℓ, the interval lies inside the rounding cell r⁻¹(r(ℓ)). For RN it is exactly
the segment between ℓ and the cell boundary on the side opposite to r(ℓ):
  F_ℓ = (m⁻, ℓ] if r(ℓ) > ℓ,  F_ℓ = (ℓ, m⁺) if r(ℓ) ≤ ℓ,  m^± = midpoints adjacent to r(ℓ),  |F_ℓ| ≤ ulp/2.

*Proof.* If d̂(Δ₁) = 1 for some Δ₁ ≤ ℓ, then φ(Δ) ≥ φ(Δ₁) > τ for every Δ ∈ [Δ₁, ℓ]: the below-ℓ part of the flip
set is an interval ending at ℓ. Likewise the above-ℓ part is an interval starting at ℓ. Both cannot be non-empty: Δ₁ ≤ ℓ < Δ₂
with φ(Δ₁) > τ ≥ φ(Δ₂) contradicts monotonicity. For a faithful r there is no F number strictly between ℓ and r(ℓ), so
r(Δ) > ℓ with Δ ≤ ℓ forces r(Δ) = r(ℓ) > ℓ, and r(Δ) ≤ ℓ with Δ > ℓ forces r(Δ) = r(ℓ) ≤ ℓ. ∎

**Consequence: the flip rate is predictable exactly.** For f7 with ε = 0.2: r(ℓ_hi) = 0.18262 > ℓ_hi, so
F_hi = (0.1821289, 0.1823216], |F_hi| = 1.93e-4. r(ℓ_lo) = −0.22266 > ℓ_lo, so F_lo = [−0.2231445, −0.2231436),
|F_lo| = 9.8e-7: ℓ_lo is almost a midpoint. For e4m3: |F_hi| = 2.63e-3 and |F_lo| = 3.42e-3.
For P-b on 10^6 tokens (σ = 0.3), **predicted P(Δ ∈ F) = measured flip rate: 1.330e-4 = 1.330e-4 (f7),
4.004e-3 = 4.004e-3 (e4m3)**.
**The flip set is one-sided, so the induced gradient bias does not cancel to first order.** It has the sign fixed by
r(ℓ) − ℓ. Here both thresholds round upward, so tokens just below ℓ_hi are wrongly clipped and tokens just below ℓ_lo are wrongly kept.
For A > 0 and A < 0 respectively, both errors push the gradient coefficient in the same direction. The measured relative bias is negative in
every f7/e4m3 P-b run (table 1.6).

#### Corollary 1.3 (midpoint thresholds make the rounding decision-neutral; exact)
If the threshold ℓ is a boundary of the rounding cells of r, the flip set of Theorem 1.2 is ⊆ {ℓ}. For RN the
boundaries are the midpoints between consecutive F numbers. The decision `r(Δ) > ℓ` then equals `Δ > ℓ` for every
Δ ≠ ℓ. To use this, round the clip constants to the nearest **midpoint** of the storage format:

| format | ℓ_hi midpoint | 1 + ε_hi | ℓ_lo midpoint | 1 − ε_lo |
|---|---|---|---|---|
| f7 | 186.5·2^-10 = 0.18212890625 | 1.199769 | −228.5·2^-10 = −0.22314453125 | 0.7999992 |
| e4m3 | 11.5·2^-6 = 0.1796875 | 1.196843 | −14.5·2^-6 = −0.2265625 | 0.7972695 |

Measured: 0 flips in 10^6 tokens for both formats. The test checks all 2^17 binary32 values around each
threshold exhaustively. The cost is a change of ε by ≤ 1.2·10^-3 (f7), which is statistically irrelevant.
*Proof.* RN is non-decreasing, and Δ < m ⇒ r(Δ) ≤ the F neighbour below m < m; Δ > m ⇒ r(Δ) ≥ the neighbour above m > m. ∎
**Caveat (double rounding).** The proof needs r to be the correctly rounded RN of its argument. `rn_1_8_7` is correctly
rounded on **binary32** inputs, which is the P-b pipeline. A binary64 argument is first rounded to binary32. Example:
Δ = m + 2^-40 rounds to m in binary32, the tie then goes to the even neighbour 186/1024 < m, and the decision is flipped.
The binary64 flip set is therefore ≤ one binary32 ulp wide (≈ 1.5·10^-8 at |Δ| ≈ 0.2). The test checks this example.

#### Theorem 1.4 (gradient bias of PPO-clip from rounding)
Per token, the PPO-clip gradient is g_t = A_t ρ_t a_t ∇lp_t with active indicator a_t = 1 − 1{A_t > 0, Δ_t > ℓ_hi} −
1{A_t < 0, Δ_t < ℓ_lo}. With computed ρ̂_t, â_t:
  ‖ĝ_t − g_t‖ ≤ |A_t| ‖∇lp_t‖ [ρ_t(e^{E_ρ} − 1) + ρ_t·1{Δ_t ∈ F_t}],
where F_t is the flip set: the interval of Thm 1.2 for P-b/P-c, ⊆ {|Δ − ℓ| ≤ E} in general. On F_t, ρ_t ≤ (1+ε)e^{|F|}.
If Δ has a density bounded by f* near ℓ and (A, ∇lp) is independent of Δ given that Δ is near ℓ, then
  ‖E[ĝ − g]‖ ≤ E[|A|‖∇lp‖ρ](e^{E_ρ} − 1) + (1+ε)e^{|F|} E[|A|‖∇lp‖]·f*·(|F_hi| + |F_lo|).
*Proof.* ĝ − g = A∇lp[(ρ̂ − ρ)â + ρ(â − a)] with |â − a| ≤ 1{Δ ∈ F}. ∎
**Truncated IS needs no flip term.** w = min(ρ, c̄) = exp(min(Δ, log c̄)) is 1-Lipschitz in log space, so
|log ŵ − log w| ≤ |Δ̂ − Δ| + value rounding whichever side the decision falls. Measured max relative error / bound ≤ 0.92 in every run.
(It is the PPO-clip *gradient* that is discontinuous at the boundary, not the truncated weight.)

#### 1.5 Exponent range (overflow / saturation of ρ)
* b32 and f7: e^Δ overflows to +inf for Δ ≥ 88.72 and returns 0 for Δ < −103.97 (b32) / −92.88 (f7).
* **e4m3 saturates silently:** e^Δ → 448 for Δ > 6.105 (satfinite, no inf), and → 0 for Δ < −6.93.
  An unclipped side (A < 0 with ρ > 1 + ε is not clipped by PPO) then uses 448 instead of e^Δ. Example: Δ = 7 gives a 59 %
  error.
* Recommended form: clip in the log domain first, `rho_c = exp(clip(Δ, ℓ_lo, ℓ_hi))` and `w = exp(min(Δ, log c̄))`.
  The argument of exp is then ≤ max(ℓ_hi, log c̄), so it never overflows. An underflowed truncated weight is < 2^-10.
  ρ·A with ρ = inf, A = 0 (NaN) cannot occur.

#### 1.6 Measured flip rates and gradient bias (400 000 tokens per row)
Entries are *flip rate / relative bias* Σ(ĉ − c)/Σ|c|, where c = ρ A a is the per-token gradient coefficient.
The clipped fraction is 1.9 % (σ = 0.1), 24.6 % (σ = 0.3), 55.1 % (σ = 1.0).

| σ | fmt | P-a ratio | P-a log | P-b ratio | P-b log | P-c (log, b32) |
|---|---|---|---|---|---|---|
| 0.1 | b32 | 0 / 9e-11 | 0 / 9e-11 | 0 / 9e-11 | 0 / 9e-11 | 0 |
| 0.1 | f7 | 1.86e-3 / −5.2e-4 | 1.86e-3 / −5.2e-4 | 2.82e-4 / −1.5e-4 | 5.25e-5 / −4.3e-5 | 0 |
| 0.1 | e4m3 | 7.03e-2 / −3.7e-3 | 7.03e-2 / −3.7e-3 | 8.52e-3 / −4.8e-3 | 1.19e-3 / −7.8e-4 | 0 |
| 0.3 | b32 | 0 / −3e-10 | 0 / −3e-10 | 0 / −3e-10 | 0 / −3e-10 | 0 |
| 0.3 | f7 | 4.15e-3 / −1.2e-3 | 4.06e-3 / −1.1e-3 | 1.44e-3 / −6.9e-4 | **1.35e-4 / −5.4e-5** | **0** |
| 0.3 | e4m3 | 7.26e-2 / −5.6e-4 | 7.21e-2 / −2.1e-5 | 2.55e-2 / −1.5e-2 | 4.00e-3 / −2.5e-3 | 0 |
| 1.0 | b32 | 0 / 1e-9 | 0 / 1e-9 | 0 / 1e-9 | 0 / 1e-9 | 0 |
| 1.0 | f7 | 2.08e-3 / −4.9e-4 | 1.75e-3 / −2.5e-4 | 1.02e-3 / −6.3e-4 | 9.25e-5 / −9.8e-5 | 0 |
| 1.0 | e4m3 | 3.22e-2 / −3.7e-3 | 2.90e-2 / −3.7e-4 | 1.77e-2 / −1.2e-2 | 2.95e-3 / −1.7e-3 | 0 |

Every flip lies inside the band of Thm 1.1/1.4: 0 violations in 36 configurations. Readings:
1. **The log domain alone does not help in P-a.** The error is dominated by u(|lp_new| + |lp_old|), and both domains flip ~2–7 %
   of e4m3 tokens and ~0.2–0.4 % of f7 tokens.
2. **With an accurate Δ (P-b), the log-domain test flips 6–11× fewer tokens than the ratio-domain test.** The reason is the cell width at the threshold:
   ulp_F(ℓ)/2 ≈ u|ℓ| in log space against ≈ u in ratio space, a factor 1/|ℓ| ≈ 5.5. On top of that, the ratio domain
   has a double rounding.
3. **P-c (decide on the binary32 Δ before rounding) or midpoint thresholds (Cor 1.3) remove the rounding flips.**
   The remaining band is u₃₂(|Δ| + |lp_new| + |lp_old|) ≈ 3·10^-7, which predicts ~2·10^-7 flips per token.

#### Theorem 1.5 (per-sequence log-ratio Λ = Σ_{t≤T} Δ_t)
Let D = ⌈log₂ T⌉, S_Δ = Σ_t |Δ_t|, S_lp = Σ_t (|lp_new,t| + |lp_old,t|).

| form | algorithm | bound on |Λ̂ − Λ| |
|---|---|---|
| N1 | Σ lp_new − Σ lp_old (recursive in F) | γ_T S_lp + u|Λ̂| (vacuous in f7 for T ≥ 256) |
| N1p | same, pairwise | γ_{D+1} S_lp + u|Λ̂| |
| N2 | per-token Δ̂ in F, recursive sum in F | γ_T (S_Δ + S_lp) |
| N3 | per-token Δ̂ in F, pairwise in F | γ_{D+1}(S_Δ + S_lp) |
| **N4** | Δ₃₂ per token, pairwise binary32 sum, one rounding to F at the end | γ³²_{D+2}(S_Δ + S_lp) + u_F|Λ̂| + η_F |

*Proof.* Standard summation bounds (Higham Thm 4.4 recursive, §4.2 pairwise) applied to the perturbed summands, with
the per-token errors of Thm 1.1. N1/N1p sum quantities of size S_lp ≫ |Λ| and subtract afterwards. ∎
Measured (σ = 0.3; mean |Λ| = 21 at T = 1024 and 705 at T = 32768; S_lp/T ≈ 2.2):

| fmt | T | N1 | N1p | N2 | N3 | N4 | N4 err/bound |
|---|---|---|---|---|---|---|---|
| b32 | 1024 | 2.0e-3 | 2.4e-4 | 3.9e-5 | 5.5e-6 | 5.5e-6 | 0.003 |
| b32 | 32768 | **0.21** | 3.2e-3 | 3.1e-3 | 5.3e-5 | 5.3e-5 | 0.001 |
| f7 | 1024 | **53.1** | 9.65 | 1.71 | 0.289 | 0.062 | 0.77 |
| f7 | 32768 | **735** | 273 | 485 | 2.66 | 1.34 (all from the final rounding u|Λ|) | 0.52 |

Error in log space, so the ratio error is e^{err} − 1. For a clip decision on Λ, decide on the binary32 Λ̂ before rounding.
The rounding error u_F|Λ| matters only for |Λ| ≫ ℓ, where the decision is certain anyway.
With length normalisation (GSPO, Λ/T) the N4 error is ≤ 1.6e-9.

**Failing inputs (asserted in the test).**
* FI-1 (P-a, f7; storing log-probs breaks ρ = 1 at zero staleness). T = 1024, lp_old,t = −1.3, lp_new,t = −1.3 ± 0.001
  alternating, so Λ = 0 exactly. The stored values are lp̂_old = −1.296875 and lp̂_new ∈ {−1.296875, −1.3046875}, giving Δ̂ ∈ {0, −2^-7}.
  **Even with exact accumulation Λ̂ = −4, ρ̂ = e^-4 = 0.018** (the bound E_a summed is 10.4). N4 gives |Λ̂| = 6.1e-5.
* FI-2 (N1, f7 recursive): Σ_t lp_old,t for the same input stagnates at **−512** (exact −1331.2): once |S| ≥ 512, ulp = 4 and
  1.297 < ulp/2.
* FI-3 (decision after rounding, f7): Δ = 0.1822 < ℓ_hi. The exact decision is *not clipped*. rn(Δ) = 0.18262 > ℓ_hi gives *clipped*
  (log domain). In the ratio domain, rn(exp(0.18262)) = 1.203125 > 1.2 gives *clipped*. P-c and the midpoint threshold give *not clipped*.
* FI-4 (e4m3 saturation): Δ = 7 gives ρ̂ = 448 against e^7 = 1096.6.

#### 1.7 Bound from the logits (training/inference mismatch; remark)
LSE is 1-Lipschitz in ‖·‖_∞, so if the two log-probs are computed from logits that differ by δ (different kernels, or different
rounding into the logit format), then |Δ| ≤ |δ_y| + ‖δ‖_∞ ≤ 2‖δ‖_∞ exactly (not to first order). Logits stored in F that
differ by one ulp at |z| ≤ Z give |Δ| ≤ 4uZ. For f7 this exceeds ℓ_hi = 0.182 once Z ≥ 11.7, so a token can be
spuriously clipped at **zero staleness**. For binary16 (u = 2^-11) the threshold is Z ≥ 93. This is a worst case, not a
rate. It is consistent with the reported preference for fp16 over bf16 in RL fine-tuning.

#### 1.8 Staleness weights |A|^γ e^{−λk}
Evaluate exp(γ log|A| − λk − c) with a common shift c (log-sum-exp normalisation over the buffer). The relative error is then ≤
(γ|log|A|| + λk + |c|)·u + c_f u, and nothing overflows. Without the shift, e^{−λk} underflows in e4m3 for λk > 6.9
(the weight becomes 0) and in f7/b32 only for λk > 92. The exact formulas arrived later. They are analysed in §6.10.

---

### 2. Covariance gate (claim 2)

Tokens i = 1..N (pooled batch), x_i = probability (or log-probability) of the sampled token, A_i = advantage
(GRPO: constant over a sequence), stored in F. Means x̄, Ā over the pool. Score s_i = (x_i − x̄)(A_i − Ā). T_k = the
top k = ⌈κN⌉ by (s_i, −i), i.e. ties are broken by index. Exact means are those of the *stored* inputs. Input rounding is a
separate, data-level perturbation.

#### Lemma 2.0 (means)
With M_x = Σ|x_i|/N and N exactly representable:
recursive in F: |x̄̂ − x̄| ≤ γ_{N+1} M_x; pairwise in F: γ_{D+2} M_x; **binary32 accumulation, one rounding to F**
(engine model): γ³²_{D+1} M_x (1 + u_F) + u_F|x̄| + η_F.
*Failing input (FI-5).* Recursive f7 mean of x_i ≡ 0.9, N = 4096: the sum stagnates at 256 (ulp(256)/2 = 1 > 0.9), so
**x̄̂ = 0.0625 against 0.9**. All centred x_i − x̄̂ become positive. In the test the selected set is disjoint from the
exact one (|T̂ Δ T_k| = 2k).

#### Theorem 2.1 (computable per-token score bound)
Let â = fl(x_i − x̄̂), b̂ = fl(A_i − Ā̂), ŝ = fl(â b̂), and let E_x, E_A be the bounds of Lemma 2.0. Then
  |ŝ_i − s_i| ≤ E_i := u|ŝ_i| + η + h_x|b̂| + (|â| + h_x) h_A,  h_x = u|â| + E_x + η,  h_A = u|b̂| + E_A + η.
*Proof.* â = R(x_i − x̄̂) and |x̄̂ − x̄| ≤ E_x give |â − (x_i − x̄)| ≤ u|â| + η + E_x = h_x, and similarly for b̂.
|ŝ − âb̂| ≤ u|ŝ| + η, and |âb̂ − ab| ≤ |â − a||b̂| + |a||b̂ − b| ≤ h_x|b̂| + (|â| + h_x)h_A. ∎
A priori form: |ŝ − s| ≤ γ₃|s| + (1+γ₃)(E_x|A_i − Ā| + E_A|x_i − x̄| + E_x E_A). **The means enter as an
absolute error times the other factor.** Tokens near the mean in either factor lose relative accuracy, but those tokens have small |s| and are not selected.
Measured max |ŝ − s|/E_i = 0.57 over 72 configurations.

#### Theorem 2.2 (certified top-k; exact guarantee)
Let L_i = ŝ_i − E_i and U_i = ŝ_i + E_i, and define
  C = {i : #{j ≠ i : U_j ≥ L_i} < k} (certain-in),  X = {i : #{j : L_j > U_i} ≥ k} (certain-out),  Amb = rest.
Then for the exact T_k, **with any tie-break**: C ⊆ T_k, X ∩ T_k = ∅, and T_k = C ∪ top_{k−|C|}(Amb), where Amb is ranked by exact score.
Recomputing the |Amb| ambiguous scores exactly therefore returns T_k exactly. The test uses rational arithmetic on the stored inputs.
With a uniform bound E ≥ max E_i: C ⊇ {ŝ_i > ŝ_(k+1) + 2E} and X ⊇ {ŝ_i < ŝ_(k) − 2E}. This needs two order
statistics, O(N).
*Proof.* A token j can outrank i only if s_j ≥ s_i, which forces U_j ≥ s_j ≥ s_i ≥ L_i. If fewer than k tokens can,
i ∈ T_k. If k tokens have s_j ≥ L_j > U_i ≥ s_i, then i ∉ T_k. If a′ ∈ Amb \ T_k ranked above a ∈ Amb ∩ T_k, swapping a and a′
would improve T_k, a contradiction. The uniform form: if ŝ_i − 2E > ŝ_(k+1), only tokens with computed rank ≤ k can have
U_j ≥ L_i, and i is one of them. ∎
**Stable selection without recomputation:** detach only C. This never detaches a token that the exact rule keeps
(C ⊆ T_k), and it misses at most |Amb| tokens.

#### 2.3 Measured instability and certification cost
Each entry is *|T̂ Δ T_k|/k of the naive computed top-k / ambiguous fraction |Amb|/N*. "Certified = exact" held in **all 72
configurations**. Distinct = the fraction of distinct computed scores.

| x | N | pipeline | κ = 0.002 | κ = 0.02 | κ = 0.2 | max err/E | distinct |
|---|---|---|---|---|---|---|---|
| prob | 4096 | b32 pairwise | 0 / 0 | 0 / 0 | 0 / 0 | 0.08 | 0.942 |
| prob | 4096 | **f7 recursive** | **2.000** / 1 | **2.000** / 1 | 0.915 / 1 | (E = ∞) | 0.224 |
| prob | 4096 | f7 pairwise | 0 / 8.5e-3 | 0.024 / 4.4e-2 | 0.010 / 0.27 | 0.07 | 0.193 |
| prob | 4096 | f7 + b32 accumulation | 0 / 1.2e-3 | 0.024 / 2.4e-3 | 0.010 / 7.4e-2 | 0.57 | 0.194 |
| prob | 4096 | e4m3 + b32 accumulation | 0.222 / 4.5e-2 | 0.073 / 6.1e-2 | 0.120 / 0.31 | 0.48 | 0.018 |
| prob | 32768 | b32 pairwise | 0 / 0 | 0 / 0 | 0 / 6.1e-5 | 0.10 | 0.881 |
| prob | 32768 | **f7 recursive** | **2.000** / 1 | **2.000** / 1 | 1.022 / 1 | (E = ∞) | 0.060 |
| prob | 32768 | f7 pairwise | 0 / 7.1e-3 | 0.006 / 5.6e-2 | 0.003 / 0.39 | 0.05 | 0.049 |
| prob | 32768 | f7 + b32 accumulation | 0 / 4.9e-4 | 0.006 / 2.1e-3 | 0.003 / 1.6e-2 | 0.48 | 0.049 |
| prob | 32768 | e4m3 + b32 accumulation | 0.212 / 1.3e-2 | 0.101 / 0.11 | 0.071 / 0.41 | 0.44 | 0.003 |
| logprob | 32768 | b32 pairwise | 0 / 0 | 0 / 0 | 0 / 1.2e-4 | 0.10 | 0.912 |
| logprob | 32768 | f7 recursive | 0.182 / 1 | 0.088 / 1 | 0.664 / 1 | (E = ∞) | 0.083 |
| logprob | 32768 | f7 + b32 accumulation | 0.030 / 4.9e-4 | 0.003 / 1.4e-3 | 0.093 / 6.8e-2 | 0.57 | 0.061 |
| logprob | 32768 | e4m3 + b32 accumulation | 0.212 / 6.0e-3 | 0.049 / 2.6e-2 | 0.126 / 0.28 | 0.45 | 0.004 |

**Ties are the structural problem in low precision.** Advantages are constant per sequence. Confident tokens have
p ∈ (1 − 2^-9, 1), which rounds to 1.0 in f7. Then x − x̄ is the same number for most tokens of a sequence, so only 5–20 % of
f7 scores are distinct (b32: 88–98 %). When the k-th score falls inside a tie block, the naive top-k picks the block
members **by index, i.e. by token position**, a systematic positional bias. With b32 scores computed from b32 inputs, the
ambiguous set is 0–4 tokens out of 32768, so certification costs nothing. Failing input FI-6 (test): 64 sequences × 64 tokens,
p_{g,t} = 1 − 2^-12·(1 + t/64) for all t (distinct in b32, all equal to 1.0 in f7), A_g = ±1. The f7 top-k is the
64 tokens of sequence 0, by index, because every f7 score is 0. The b32 top-k is token t = 0 of each A = +1 sequence and token
t = 63 of each A = −1 sequence. With k = 64, **|T̂ Δ T_k| = 126 = 1.97k**.

#### 2.4 Aggregate covariance
The scalar Cov = mean(s_i), if logged, must use the two-pass form mean((x − x̄)(A − Ā)). Its error is ≤ (bound of Thm 2.1 averaged) +
γ_D mean|ŝ|. The one-pass form mean(xA) − x̄Ā has error ≈ γ(mean|xA| + |x̄Ā|), unbounded relative to Cov
(textbook; Chan–Golub–LeVeque 1983).

#### 2.5 The statistic actually used by the toolkit: C = A·(log p + H) (`impl/e9 cov_gate`, E3 T4 "nat")
Here the centring is by the policy's own entropy H (E_p[log p] = −H), not by batch means. Lemma 2.0 therefore does not apply,
and the arithmetic error is *relative*. With inputs rounded RN into F (e_x = u|x̂| + η) and ŝ = fl(ℓ̂ + Ĥ),
  |Ĉ − C| ≤ u|Ĉ| + η + |Â|(u|ŝ| + η + e_ℓ + e_H) + e_A(|ŝ|(1+u) + η + e_ℓ + e_H).
The only amplification is input rounding in ℓ + H, a factor (|ℓ| + H)/|ℓ + H| (median 2.5 in the model of §1).
16384 tokens, top fraction f, exact C from binary64 inputs (`explore_e3_natgate.py`):

| inputs | max err/bound | distinct | f = 0.002: toolkit |T|/k, ΔT/k | f = 0.02 | f = 0.2 |
|---|---|---|---|---|---|
| b32 | 0.80 | 0.906 | 1.000, 0 | 1.000, 0 | 1.000, 0 |
| f7 | 0.81 | 0.160 | 1.000, 0 | 1.000, 0.012 | 1.0003, 0.005 |
| e4m3 | 0.80 | 0.009 | **1.469, 0.469** | 1.174, 0.174 | 1.010, 0.061 |

**The "nat" statistic is far more stable than the batch-centred Clip-Cov score** (f7: ≤ 1.2 % set change, against up to
9 % in §2.3). **Defect of the toolkit's selection `(C > 0) & (C >= partition(C)[-k])`:** it keeps the whole tie block at the
threshold. FI-7 (test): C = (5, 0.5 × 63, 0.1 × 64), k = 2 selects 64 = 32k tokens. A stable argsort with index tie-break
returns exactly k. The certified selection of Thm 2.2 applies unchanged with the bound above.

---

### 3. Recommended stable forms (sent to e9-builder)
1. Keep lp_old in binary32 in the replay buffer, not (1,8,7)/e4m3. Form Δ per token in binary32.
2. Take the PPO-clip / truncation **decision on the binary32 Δ** (P-c). Round only `exp(clip(Δ, ℓ_lo, ℓ_hi))` or
   `exp(min(Δ, log c̄))` to the storage format.
3. If the decision must be taken on an F-stored Δ̂, use the midpoint thresholds of Cor 1.3. Never decide on ρ̂ = fl(exp Δ̂).
4. Per-sequence ratios: difference first, then pairwise binary32 accumulation, and decide before the final rounding (N4).
5. Covariance gate: binary32 means (pairwise or engine accumulation) and binary32 scores. Use certified selection (Thm 2.2) when the
   detached set must be reproducible, or detach only C.

### 4. Complexity and crossover
Per token, P-c costs 1 subtraction, 2 comparisons and 1 exp: the same flops as the naive ratio form, with zero extra workspace.
N4 is 1 binary32 scalar per sequence (wire: 1 scalar per sequence shard, instead of the unsafe 2 for N1). Certified gate:
O(N) with the uniform bound (two order statistics) or O(N log N) with per-token bounds, plus exact recomputation of |Amb|
tokens: ≤ 1.2·10^-4 N in the b32 pipeline (≤ 4 tokens at N = 32768), ≤ 7 % in f7 + b32 accumulation. All forms are O(N) with
leading constants within 2× of the naive forms, so there is no regression at N = 1024. For N ∈ {1024, …, 32768} the gate
work is ≤ 6N flops + one sort of N keys.

### 5. Status of the claims

| claim | verdict |
|---|---|
| 1a log-ratio error bounds (P-a, P-b, P-c; ratio value) | **PROVEN** (Thm 1.1), sharp to 3·10^-4, tested |
| 1b "log-domain clip test is preferable" | **CORRECTED**: true only when Δ is formed accurately (6–11× fewer flips in P-b). It does nothing when lp is stored in F (P-a). The real remedy is deciding before rounding (P-c, 0 flips) or midpoint thresholds (Cor 1.3, exact) |
| 1c how often rounding flips the clip side | **PROVEN exactly** (Thm 1.2: flip set = one-sided interval, rate = P(Δ ∈ F_ℓ), predicted = measured to 4 digits); table 1.6 |
| 1d bias from flips | **PROVEN** bound (Thm 1.4); one-signed, does not cancel; measured −5e-5 (f7 P-b log) to −1.5e-2 (e4m3 P-b ratio) relative |
| 1e truncated IS min(ρ, c̄) stable | **PROVEN** (decision-free, Lipschitz); tested |
| 1f per-sequence Σ of 32768 log-ratios | **PROVEN** bounds; naive N1/N2/N3 **REFUTED** in f7 (FI-1, FI-2, table), N4 recommended |
| 1g e4m3 for ratios / log-probs | **REFUTED** for storage of lp (7 % flips) and unclipped ρ (saturation at 448); acceptable only for the clipped value |
| 2a score error | **PROVEN** (Thm 2.1, computable), tested |
| 2b naive top-k stability | **REFUTED** for recursive f7 means (disjoint sets, FI-5) and for f7 inputs with tie blocks (FI-6); measured 0.3–22 % set change otherwise |
| 2c margin-based selection with exact guarantee | **PROVEN** (Thm 2.2), tested against rational arithmetic; certified = exact in 72/72 runs |
| staleness priority (softmax / Gumbel-top-m) | **PROVEN** exact logits; e4m3 Gumbel noise **REFUTED** (TV 6× noise); all-(−∞) logits give NaN (guard) (§6.10) |
| (a) log-softmax error | **PROVEN** (Thm 6.1), tested; ≤ 7.7·10^-6 nats per token in fp32 |
| logit-precision mismatch between generator and trainer | **PROVEN** bound 2‖δz‖∞; measured: one-sided bf16 makes 55–81 % of sequences exceed ln 2 at zero staleness (Prop 6.2) |
| (d) truncation certificate | naive form **REFUTED** (fp32 overflow); log-domain form **PROVEN** + tested |
| (e) ℓ + H near one-hot | **PROVEN** LSE-free form (Prop 6.3); FI-8 for separate LSE kernels |
| (f) "catastrophic cancellation in batch means" | **CORRECTED**: same-sign mean, relative γ_d |
| (h) vanilla reduction | NUMERICAL: = Cov_p(p, ℓ) ≥ 0, centred form κ ≤ 16 |
| toolkit gate C = A(log p + H) | bound **PROVEN** + tested; stable in b32/f7; tie-inclusive selection **REFUTED** as a top-k rule (FI-7: 32k tokens selected); use stable index tie-break or Thm 2.2 |

---

### 6. Answers to e3-theorist's questions (a)–(h) and the staleness priority (added after receiving PART_E3 formulas)

E3's recommended estimator is the sequence-level truncated IS ℓ = Σ_{t≤L}(lp_new,t − lp_old,t), with fp32 lp (lp_old saved at
generation), w = exp(min(ℓ, ln c̄)), c̄ = 2, detached. It is covered by Thm 1.5 (N4) and Prop 1.4 (decision-free). Checks:
`explore_e3_lse.py` (JSON alongside) and tests `test_e3fp_logsoftmax_bound_thm61_and_bf16_logit_mismatch`,
`test_e3fp_nat_statistic_lse_free_form_FI8`, `test_e3fp_priority_softmax_all_neg_inf_and_trunc_certificate_logdomain`.

#### Theorem 6.1 (a: error of the fp32 log-softmax itself)
Logits z are given fp32 numbers. The kernel computes s = fl(z − max z), S = Σ fl(exp s) by a summation of depth d
(numpy blocked pairwise: d ≤ ⌈log₂V⌉ + 11), and lp_y = fl(s_y − fl(log S)). Then
  |lp̂_y − lp_y| ≤ u|lp̂_y| + u|ŝ_y| + ρ_S/(1 − ρ_S) + c_f·u·log Ŝ,  ρ_S := (1+γ_d)(1+γ_{c_f})(1 + 1.01uH) − 1,
where u|ŝ_y| ≤ u(|lp| + log V), so roughly u(2|lp| + (1+c_f)log V + d + c_f + H).
*Proof.* |ŝ_j − (z_j − m)| ≤ u|ŝ_j|, so e^{ŝ_j} = e^{z_j−m}·e^{±u|ŝ_j|}. Summed with the weights p_j, the relative perturbation of S is
≤ u·Σp_j|s_j|(1+…) = u(H − log S)(1+…) ≤ 1.01uH. Add c_f roundings of exp and depth d of the positive sum. Then
|log Ŝ − log S| ≤ ρ_S/(1−ρ_S), plus c_f u log Ŝ for the log, plus the final subtraction. ∎
Measured (V = 4096 and 32768; logit scales 0.5–12, offsets −5…20): max error 7.7·10^-6, median 4.4·10^-7 nats per token,
error/bound ≤ 0.83. Entropy H = −Σ p lp in fp32: error ≤ 3.2·10^-6.
**Two computations** (old at generation, new at training) with *identical* logits contribute Σ_t (E_lp,new,t + E_lp,old,t),
plus the summation term of Thm 1.5. The worst case at L = 4096 is ≈ 0.04 nats. The realistic random walk is ≈ 2√L·4.4·10^-7 ≈ 6·10^-5.

#### Proposition 6.2 (the dominant term: logits that differ between the two computations)
LSE is 1-Lipschitz in ‖·‖_∞, so |Δ̂_t − Δ_t| ≤ 2‖δz_t^new‖_∞ + 2‖δz_t^old‖_∞ **exactly**, not only to first order. Tested: one side rounds
its fp32 logits to bf16 (max|z| ≈ 31). The per-token shift at the sampled token has median 0.014 nats (std 0.035), 10^4 × the
fp32 log-softmax error. At **zero staleness** the sequence log-ratio then has median |ℓ̂| = 0.19 (L = 64), **0.76 (L = 1024),
1.85 (L = 4096)**, and P(|ℓ̂| > ln 2) = 1.3 %, **55 %, 81 %**. The truncation at c̄ = 2 fires on most sequences for purely
numerical reasons. If both sides round to bf16 and differ only in fp32 accumulation order before rounding (modelled as ≤ 8u|z|),
the median |ℓ̂| is 9·10^-4 (L = 1024) and 1.3·10^-2 (L = 4096).
**Requirement: identical logit precision in the generation engine and the trainer** (fp32 or fp16 lm_head, fp32 log-softmax).
This matters far more than any summation detail.

#### 6.3 (b) The flip of ℓ > ln c̄
w = exp(min(ℓ, ln c̄)) is decision-free: |log ŵ − log w| ≤ |ℓ̂ − ℓ| on both sides of the threshold (Prop 1.4). A flip of
the *indicator* matters only if the truncation rate is reported. Its probability is ≤ 2E_ℓ·f_ℓ(ln c̄), where E_ℓ is the absolute
error of ℓ̂ and f_ℓ the density of ℓ at ln c̄. For mean-one lognormal ratios (ℓ ~ N(−σ²/2, σ²)) the density at ln 2 is 0.0035, 0.23,
0.16, 0.098 per nat for σ² = 0.04, 0.4, 1.6, 3.2. With matched fp32 logits this gives P(flip) ≤ 3·10^-5 (realistic E_ℓ) or
≤ 0.019 (worst case at L = 4096). With one-sided bf16 logits see Prop 6.2.

#### 6.4 (c) Should Δ be formed from logit differences?
No. Old logits are not stored (V floats per token), and LSE_new − LSE_old would carry the same LSE errors. The error budget per
token in fp32 has three parts:
* the subtraction lp_new − lp_old: u(|lp_new| + |lp_old|) ≤ 2.4·10^-6 at |lp| = 20;
* the log-softmax: ≲ 8·10^-6 (Thm 6.1);
* a logit-precision mismatch: ~10^-2 (Prop 6.2).
Fix them in the reverse order.

#### 6.5 (d) The certificate trunc_excess = mean_j (e^{ℓ_j} − c̄)^+
(x)^+ is 1-Lipschitz, so the per-term *absolute* error is ≤ e^{max(ℓ,ℓ̂)}(e^{|ℓ̂−ℓ|} − 1) plus rounding. The relative error is 100 % when ℓ
lies within u of ln c̄, which is inherent and harmless for a mean. Two failure modes:
* fp32 overflow for ℓ > 88.72, which makes the mean inf (test).
* Cancellation e^ℓ − c̄ near the threshold: absolute error 5.1·10^-7 naive against 1.7·10^-7 for the stable form c̄·expm1(ℓ − ln c̄)^+.
**Stable certificate:** log trunc_excess = ln c̄ + LSE_j log expm1(x_j) − log n over x_j = ℓ_j − ln c̄ > 0, with
log expm1(x) = x + log(−expm1(−x)) for x > 1. It is finite for any ℓ, and its error is ≤ u(|ℓ| + 1) (test, ℓ = 90).

#### 6.6 (e) ℓ_t + H_t near one-hot
**Proposition 6.3 (LSE-free form).** With s = z − max z, ℓ_y + H = Σ_j p_j|s_j| − |s_y| (the LSE cancels identically).
For y = argmax it is a sum of non-negative terms, so its relative error is ≤ γ_{d+c_f+3}. Measured: 1.8·10^-8 at
p_y = 1 − 10^-7. The naive form is equally accurate **if ℓ_y and H use the same computed LSE**: then L cancels exactly (measured
3·10^-7), even though naive fp32 returns ℓ_y = 0 exactly for 1 − p_y < u. **FI-8:** if ℓ (trainer) and H (a separate
entropy kernel) each compute their own LSE (|L₁ − L₂| = 1.2·10^-7), C loses 5.8·10^-4 at 1 − p_y = 10^-5 and 4.7 % at 10^-7.
These tokens have tiny C and are never in the top 0.2 %, so selection is unaffected. Logged statistics are affected.

#### 6.7 (f) Batch means in Clip-Cov
**CORRECTED premise.** Log-probs all have one sign, so mean_N ℓ is a same-sign sum with relative error γ_d: ≤ 10^-6 in fp32
pairwise, with no cancellation even at ℓ̄ ≈ −1 and ℓ_t = −20. The centred value ℓ_t − ℓ̄ is accurate to u|ℓ_t| + γ_d|ℓ̄|. The only
failure is recursive low-precision accumulation (FI-5, stagnation). Ā is a mixed-sign mean, with error γ_d·mean|A| (Lemma 2.0).
Clip-Cov's interval decision Cov_t ∈ [1, 5] can flip only in the bands |Cov_t − 1| ≤ E_t and |Cov_t − 5| ≤ E_t (Thm 2.1).
The uniform random choice of ⌊rN⌋ tokens then acts on a candidate set that differs from the exact one by those band tokens only.

#### 6.8 (g) Rank flips near the top-fraction threshold
These are Thm 2.2, with the measurements of §2.3 (batch-centred) and §2.5 ("nat"). With fp32 inputs the nat score changes the top 0.2 % set by 0
tokens out of 16384.

#### 6.9 (h) The vanilla variant C^van = A[p_z(ℓ_z + H) − Σ_a p_a²(ℓ_a + H)]
The reduction equals Cov_p(p, ℓ) ≥ 0 (Chebyshev's sum inequality, since p and log p are comonotone). Over 200 random logit vectors
(V = 2048), the centred form Σp_a²(ℓ_a + H) has condition median 16 at temperature 0.05, 2.8 at 0.3 and ≈ 1 at ≥ 1. The
expanded form Σp²ℓ + HΣp² has condition up to 6.1·10^3. In fp32 both forms reach the same relative error (≤ 1.1·10^-3 at temperature
0.05, ≤ 3.3·10^-5 otherwise), dominated by the lp and p inputs. In (1,8,7) the expanded form is unusable (κu ≈ 24); use the
centred form with H from the same LSE. The outer difference cancels only for tokens with C^van ≈ 0, which are never selected.

#### 6.10 Staleness priority (§1.8 completed)
* **Default** (freshest-first, deterministic): integer ages and exact comparisons, no rounding issue.
* **Soft option**, logits −λk_j (λ = 2, k ≤ 8): exact in every format here (even integers ≤ 16, also in e4m3). The max-shifted softmax
  has relative error ≤ γ_{d+c_f+3}.
* Gumbel-top-m with noise rounded to a format (4·10^5 draws, 9 ages): fp32 has no ties and TV to softmax = 8.6·10^-4 (MC noise
  6.8·10^-4); (1,8,7) has ties 4·10^-4 and TV at noise level; **e4m3 has ties 0.76 % and TV 4.2·10^-3 = 6× noise**, a biased selection law.
  Draw the Gumbel noise in fp32.
* **With γ log|A_j|:** if every eligible entry has A = 0, all logits are −∞ and the max-shifted softmax returns NaN (test).
  Guard: fall back to freshest-first.

#### 6.11 Final replay formulas (e3-theorist, after the lead's decisions)
* **Default selection:** the m = 2 freshest eligible entries, integer ages with a seeded tie-break. No floating point in the decision.
* **Soft option:** q_j ∝ e^{−λk_j}, λ = 2, k ≤ 8, drawn by Gumbel-top-m. The logits lie in [−16, 0], so no max-shift is needed in fp32
  (e^{−16} = 1.1·10^-7 is normal). **In e4m3, e^{−λk} underflows to 0 for k ≥ 4** (min subnormal 2^-9), so stale entries get
  probability 0; keep the softmax in fp32. Gumbel noise must be fp32 (§6.10: e4m3 noise biases the law by 6× MC noise; fp32 noise had
  0 ties in 4·10^5 draws, so the seeded tie-break is essentially never used).
* **Replay weight (IS opt-in):** ω_j = exp(min(ℓ_j + log Ĵ_j, log 2)).
  (i) Adding log Ĵ costs c_f u|log Ĵ| + u|ℓ + log Ĵ| ≤ 2.4·10^-6 for Ĵ ≥ 10^-3 in fp32, negligible next to E_ℓ. Ĵ = 0 gives log Ĵ = −∞
  and ω = 0 (correct, no NaN). **An empty counter Ĵ = 0/0 = NaN propagates through `minimum` to ω = NaN** (test): guard it.
  (ii) **Theorem 6.4 (guard variance, fp32 two-pass).** For n values x with mean m, m̂ = fl(Σx/n) has |m̂ − m| ≤ δm := γ_n·mean|x|.
  Since Σ(x_j − m̂)² = S + n(m̂ − m)², the first-order effect of δm vanishes, and
  |v̂ar − var| ≤ γ_{n+3}var + (1 + γ_{n+3})·n·δm²/(n − 1) (test, 7200 cases).
  Measured relative error for n = 2..32 and means 0, −5, 10 (`explore_e3_guardvar.txt`):

  | algorithm (fp32) | at var = 0.3574 (threshold, k = 1) | worst over var ∈ {0.05, 0.36, 1.43} |
  |---|---|---|
  | two-pass | ≤ 5.6·10^-6 (n = 2), ≤ 3.3·10^-7 (n ≥ 4) | 4.1·10^-5 (n = 2, tiny var) |
  | Welford | ≤ 2.4·10^-3 (n = 2), ≤ 8·10^-6 (n ≥ 4) | 6.4·10^-3 |
  | one-pass Σx² − (Σx)²/n | **up to 3.8·10^2 (n = 2)**, 4.6·10^-3 (n = 4) | **5·10^4** |

  Use two-pass: n ≤ 32 values are already in registers, so the cost is 2n flops. The threshold decision var/k ≤ 0.3574 is exact unless
  var lies within that relative band of the threshold. No flips occurred in 72 000 trials even for one-pass, but its bound
  is useless at n = 2.
  (iii) n_truncated = #{ℓ_j + log Ĵ_j > log 2}. Thm 1.2 (exact one-sided flip interval) applies only to the **last** rounding,
  fl(ℓ̂ + L̂), whose flip interval is ≤ ulp₃₂(log 2)/2 = 3·10^-8 wide. ℓ̂ itself carries the accumulated error E_ℓ of Thm 1.5 / 6.1,
  which is not a monotone rounding of ℓ. So the band form applies: a flip needs |ℓ_j + log Ĵ_j − log 2| ≤ E_ℓ,j + c_f u|log Ĵ_j| + 3·10^-8,
  and E|n̂_trunc − n_trunc| ≤ Σ_j P(that band). ω itself is decision-free (Prop 1.4); only the reported count is affected.
