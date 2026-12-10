# THM-E9 — Drop-in advantage toolkit for group policy-gradient training: unbiased baselines, prefix-tree TD, bounded entropy shaping, stale replay, an exact solve-rate-adaptive length price (Theorem LP)

**Problem:** E9 (Track E, priority 0). **Coordinator:** `math-swarm-3-stochastic-dynamical`.
**Drop-in implementation:** `impl/e9_estimator_toolkit.py` (134 lines, limit 180). It imports `impl/e1_unbiased_baselines_shrinkage_tilt.py`
(leave-one-out sums), `impl/e5_ews_crossfit_shrinkage.py` (EWS) and `impl/e3_stale_replay_cov_gate.py` (replay, gate).
**Machine verification:** `verify/test_thm_e9_estimator_toolkit.py`. The toolkit is tested end to end against naive binary64 loops and exact
enumeration; it is byte-identical to the component modules and, where behaviour was not meant to change, to its frozen v1;
low-precision behaviour is checked against the derived bounds of Part B. The component modules have their own verification files
(THM-E1, E2, E3, E5).
**JSON cost table:** `benchmarks/e9_toolkit/complexity.json`.

This summary states the specification and what each component is backed by. Part A is the full design document with the
ablation; Part B is the floating-point analysis. File paths inside the parts refer to working copies under `scratch/coord-3/wave3/`.

## S.1 Specification (copy-paste; Part A §§1–2)

```
A = advantages(R, gid, W=None, L=None, beta_rel=0.0, stein=False)   # per-sample advantages, input order
    default: constant leave-one-out baseline, bit for bit (impl/e1 loo_mean: tau_g-free, exactly unbiased under rounding)
    stein=True: EWS v2.2 (THM-E5; opt-in with warning: 67-94 % MSE cut on endogenous priors; not a no-regression rule, up to 2.26x on adversarial mixes)
    beta_rel > 0: Theorem LP length price  A_g = (1 - beta l1 Lb_g)(R_g - b_g) - beta (l0 + l1 p_g)(L_g - Lb_g)
                  (p_g, Lb_g: leave-one-out solve rate and mean length)  -> exact gradient of U = J - beta (l0 + l1 J) E[L]
tree_td(parent, leaf, R, b_root)    # LOO-sibling subtree-mean TD on a radix forest, two-pass O(#nodes), tau_g-free in every format
shape_entropy(A, H, alpha=0.0, kappa_clip=2.0)   # A + min(alpha H, |A|/kappa_clip): bounded reweighting (THM-E2 S.5); off by default
replay(...)                          # THM-E3: default advantage-only (beta = min(m/(G+m-1), JHAT)); scaled IS opt-in
cov_gate(...)                        # THM-E3: exact-count selection, index tie-break; off by default (biased, G0)
guards: every component returns its input (or LOO bit for bit) when untriggered; coefficient paths in binary64;
        (1,8,7) only for storage, never for log-probs or coefficients
```

## S.2 What backs each component

| component | backing result | status |
|---|---|---|
| default baseline (constant LOO, inside-outside sums) | THM-E1 Thm 1, Part B §2 | proven: exactly unbiased under any rounding |
| EWS v2.2 (opt-in) | THM-E5 Thm E5.1–E5.6, Prop E5.12, §5b–5c | unbiased proven; no-regression **refuted** for v2 (1.86x) and v2.1 (1.51x LOO at `B = 64`); v2.2 refuted too (up to 2.26x); exact dominance impossible |
| prefix-tree TD | THM-E2 Part A Thm 3, §9 | unbiased proven; when it helps is **open** (helps 0.74–0.93x when the reward is fixed early, hurts 1.14–1.18x when fixed late) |
| clipped entropy shaping (opt-in) | THM-E2 S.5 | proven bounded reweighting; no variance benefit |
| **length price (Theorem LP, new)** | Part A §3.4 (proof and exact test) | **proven**: exact gradient of `U = J - beta (l0 + l1 J) E[L]`; without the `(1 - beta l1 Lb_g)` factor the expected update is not the gradient of any objective (Cor 2) |
| replay, default advantage-only | THM-E3 T1.3, R1-beta | proven direction-exact with zero staleness bias |
| replay, scaled IS (opt-in) | THM-E3 T1.4, T2a, §4b, R1-imp | bounded scale (`<= 3`); calibrated guard (no uniformly valid guard exists) |
| covariance gate (opt-in) | THM-E3 G0–G5 | biased (token-and-reward reweighting); first-order entropy trust region |

**Ablation** (Part A §5; 64 contexts, 2000 replicates, 9 configurations, exact ground truth; MSE as a multiple of LOO, Phi = scale-free quality vs LOO):

| component | MSE | Phi |
|---|---|---|
| EWS v2 (opt-in; ablation run before v2.1) | 0.68–0.93 | 1.03–1.31 |
| replay adv_only with JHAT cap | 0.98–1.00 | 1.00–1.10 |
| replay is_scaled, tracked JHAT, K_MAX 4 | 0.99–1.16 | 1.01–1.29 |
| naive ratio (not offered) | 4–41 | 0.10–0.88 |
| tree TD, reward fixed early / late | 0.74–0.93 / 1.14–1.18 | — |
| entropy shaping (opt-in) | — | 0.94–1.02 |
| GRPO mean/std normalisation (comparison only) | 2.8–7.9 | — |

## S.3 Gates

* **Gate 1.** Part A (design, Theorem LP with proof, component-to-theorem map); component proofs in THM-E1/E2/E3/E5; Part B (rounding).
* **Gate 2.** The toolkit test file (end-to-end oracle checks < 1e-11, exact expectation of tree TD combined with the length price
  `= grad U` to 1e-12, byte identity with the component modules, derived low-precision bounds).
* **Gate 3.** Everything is `O(N) + O(B)` with no `N`-crossover. The overhead against the logit score pass (`V = 131072`, 1024 tokens)
  is 6.4e-6 at every `N`. At `N = 1024`: constant LOO 2,816–3,008 flops; EWS v2 28,478–37,310; LOO + length price
  19,712–20,288; host time at most 0.4 ms. The defaults are constant LOO bit for bit, so there is zero regression at `N = 1024`.
  Replay adds no wire scalars; the advantage-only default needs no extra forward pass.
* **Gate 4.** `impl/e9_estimator_toolkit.py` plus the component modules.

## S.4 Prior art (sources opened by the literature scout; `notes/coord-3/literature/LIT-E3-E5-E9.md`)

* Theorem LP matches the scout's independently derived leave-one-out recipe. The published solve-rate-adaptive length penalties it
  checked (ALP, DDCA, the Kimi report) use self-inclusive group statistics and do not follow the gradient of a fixed objective.
* Tree-structured rollouts with subtree advantages: TreeRL, TreePO (see THM-E2). Entropy-advantage shaping: Cheng et al. (THM-E2 S.5).
  Replay and covariance gates: see THM-E3 S.4. Score-norm-weighted baselines: see THM-E5 S.4.

## S.5 Open items

* GAP-T2: a criterion for when tree TD helps.
* GAP-L1: length prices polynomial in the solve rate (only the affine price is exact here).
* EWS: no version dominates LOO (v2, v2.1 and v2.2 all refuted by `cx3`); a certified worst-case excess bound is open (follow-up E10).
* Scaled-IS replay is calibrated, not certified (THM-E3 R1-imp).

---


# Part A — Design, Theorem LP and ablation

*Merged from `scratch/coord-3/wave3/e9/PART_E9.md`.*

## PART E9: drop-in advantage toolkit (`impl/e9_estimator_toolkit.py`, with `impl/e5_*` and `impl/e3_*`)

Problem **E9** (Track E, priority 0). Coordinator `math-swarm-3-stochastic-dynamical`, worker `e9-builder`. Revision 3:
EWS v2, the final E3 replay spec, the tau_g-free tree, fp3's derived parity bounds, and the ablation re-run with the new
defaults.

| deliverable | path | lines / tests |
|---|---|---|
| toolkit (limit 180) | `impl/e9_estimator_toolkit.py` | 141 lines; imports impl/e1, e3, e5 |
| E5 drop-in, EWS v2 (limit 250) | `impl/e5_ews_crossfit_shrinkage.py` | 147 lines. **Owned by impl-e1e2** from now on: the single EWS implementation, which impl/e1 `ews_baseline` / `ews_coeffs` delegate to. It includes the exact-integer outlier test (FP_E5 Prop 3.6) and the CI guard `cnt >= 2` |
| E3 drop-in, replay + gate (limit 250) | `impl/e3_stale_replay_cov_gate.py` | 172 lines |
| toolkit tests (end to end, wrappers, v1 identity, tau_g-free tree) | `scratch/coord-3/wave3/e9/test_e9_toolkit.py` | 29 tests, 1.0–2.6 s wall (budget 8 s) |
| E5 module tests | `scratch/coord-3/wave3/e9/test_impl_e5.py` | 21 tests, 1.2–1.9 s wall (budget 4 s) |
| E3 module tests | `scratch/coord-3/wave3/e9/test_impl_e3.py` | 33 tests, 0.5–1.3 s wall (budget 4 s) |
| ablation | `ablate.py`, `e9_world.py`, `make_tables.py` -> `ablation_raw.json`, `ablation_tables.md`, `ablation_summary.md` | MC + exact |
| exact replay truncation check (GAP-R1) | `trunc_check.py`; reproduced as a test in `test_impl_e3.py` | |
| FLOP / byte / wall-time model | `complexity.py` -> `complexity.json` | |
| frozen v1 toolkit (identity test) | `e9_toolkit_v1_snapshot.py` | |

**Sources of each spec.**
* EWS v2 is final from `e5-theorist`: PART_E5, `_e5_ews_baseline`, matched to 1e-11.
* Replay and gate follow the final PART_E3 §6 (after GAP-R1): the advantage-only default with the R1-beta cap, and opt-in
  scaled IS `omega = JHAT rho` behind the cache-law guard and a hard `K_MAX`.
* fp3's FP_E9 derived parity bounds T1 and T3 are asserted verbatim.
* The lead's checklist covers the defaults and opt-ins (items 1–7).

**What changed against v1, and is tested.**
* Byte-identical to v1:
  * the LOO path, the length price and entropy shaping, in all formats;
  * tree TD pairs for binary R in b64/b32/e7.
* Changed by design:
  * EWS is v2 and opt-in (`stein=False` default);
  * replay defaults to advantage-only, the naive rho is removed, and K_MAX drops from 8 to 2 with the LOO-rate JHAT or 4
    with a tracked one;
  * tree TD for real R or f7 uses tau_g-free sums (GAP-T1);
  * the gate uses exact-count selection.

---

### 1. API

Loss with A held fixed (stop-gradient):

    -(1/B) sum_q (1/G_q) [ sum_{g in q} sum_t A_{g,t} log pi(z_{g,t} | z_{g,<t}) + sum_{j injected} wr_j log pi(tau'_j) ].

Conventions: flat per-sample arrays; context ids `gid` in any order (ragged, `G = 1` allowed). `fmt` is one of `b64`,
`b32`, `e7` ((1,8,7) storage with binary32 ops) or `f7` (every op (1,8,7)), as in impl/e1. Toolkit outputs carry
`DT[fmt]`.

```python
# impl/e9_estimator_toolkit.py (re-exports the e3 / e5 names below)
A = advantages(R, gid, W=None, L=None, beta_rel=0.0, L_max=None, stein=False, fmt="b64")   # LOO | EWS v2, + price
cf, cr, (pg, pv, Af, Ar) = tree_td(parent, leaf, R, b_root=None, fmt="b64", pairs=True)
pg, pv, bF, bR, cnt, root, Rs = tree_pairs(parent, leaf, R, b_root=None, fmt="b64")   # tau_g-free per-pair baselines
At = shape_entropy(A_tok, H_tok, alpha=0.0, kappa=2.0)
A = length_reg(R, L, off, b, beta, l0=0.0, l1=1.0, fmt="b64")                         # CSR order
# impl/e5_ews_crossfit_shrinkage.py
b, lam, t = ews_baseline(R, W, off, fmt="b64", n_min=31, z=1.645, r_out=4.0, fill=0.0)   # lam per sample
A = ews_advantages(R, gid, W=None, fmt="b64")
# impl/e3_stale_replay_cov_gate.py
ell = seq_logratio(lp_new, lp_old, mask)                           # binary32, difference first, pairwise sum
A, sel, wr, info = replay(A, R, gid, c_gid, c_R, c_ell=None, c_age=None, c_jhat=None, mode="adv_only",
                          k_max=2, m=2, a=1.0, c_bar=2.0, sigma2_max=0.3574, select="freshest", lam=2.0, seed=0)
k_max = KmaxGuard(k_max=4).update(info)                            # optional, is_scaled only
coef, detached = cov_gate(coef_tok, logp_tok, ent_tok, mask=None, fraction=2e-3, omega=0.0, stat="nat",
                          shard=None, on=False)
```

* `tree_td` takes a radix forest in pre-order (`parent[v] < v`, roots `-1`; every non-root internal node is shared by at
  least 2 samples). `leaf[g]` is the node where sample g ends.
  * `cf[v]` and `cr[v]` are the loss weights of the first token and of each further token on the edge into v, divided by G.
    `cf` is the sum of the pair advantages.
  * `pairs` gives the exactly unbiased per-(sample, node) advantages; entropy shaping applies to these.
* `replay` returns the modified fresh advantages, the rows of cache entries that receive a score term, and their loss
  weights. `info` holds `n_degenerate`, `n_groups_hit`, `n_counted`, `n_inject`, `n_adv_only`, `n_truncated`,
  `trunc_excess` and `trunc_ratio`.
  * `c_jhat` is a per-entry estimate of the behaviour success rate that does not depend on the stored trajectory: the
    trainer's per-prompt estimate, or the LOO success rate of the entry's original group.
  * `c_ell` comes from `seq_logratio` on binary32 log-probs. (1,8,7) log-probs are forbidden.

### 2. Defaults, and what is opt-in and why

| constant | value | source / justification |
|---|---|---|
| toolkit `STEIN` | False | EWS is opt-in, matching impl/e1 `crossfit_coeffs(rule="loo")`. v1 lost 1.26–1.45x LOO with 2 of 64–128 contexts at 32–128x energy. v2 fixes that case, but cx3 found a v2 failure of 1.87x LOO at G = 16, B = 64 (near-solved contexts plus one always-failing context). It stays opt-in until e5's v3 |
| e5 `N_MIN_OTHER`, `R_OUT`, `Z_GUARD` | 31, 4.0, 1.645 | PART_E5 v2: active at B >= 32. Per-sample fallback to LOO when the context's other-sample energy exceeds 4x the other contexts'. One-sided 95 % gain test. B = 16 can regress (1.11x) |
| e5 coefficient path | binary64, `b = LOO + lam (t - LOO)` | Prop E5.9; fp3 (d): never store lam or 1 - lam in (1,8,7) (17 % lam error at lam = 0.01) |
| `KAPPA_CLIP`, `ALPHA_ENT` | 2.0, 0.0 | THM-E2 S.5: omega in [0.5, 1.5]. Off by default: a reweighting, not a variance cut. Cheng et al. use alpha 0.4 (GRPO) / 0.1 (PPO), kappa 2 |
| `BETA_REL`, `L0`, `L1` | 0, 0, 1 | Thm LP (§3.4), opt-in. ALP uses beta = 1e-7 per token with an inclusive `max(p, 1/K)`, which is not a gradient (lit3) |
| e3 `REPLAY_MODE` | "adv_only" | PART_E3 §6, lead decision: no stale score term, so zero staleness bias. `E U_q = (1 + beta P0^(G-1)) grad J_q`, scale <= 1 + 1/G |
| e3 push-down `beta` | `min(sum R'/(G+m-1), JHAT)` | R1-beta: `beta = 1/G` lost 33 % Phi on a J = 0.014 context; the cap never lost |
| e3 `M_INJECT` | 2 | successes counted per all-zero group, any age in adv_only |
| e3 is_scaled (opt-in) | `omega = exp(min(ell + log JHAT, log 2))` | T1.4: no 1/J_old tilt, scale <= 3. Calibrated, not certified (R1-imp) |
| e3 `K_MAX` | 2 (LOO-rate JHAT), 4 (tracked JHAT) | F9; a hard cap that is always enforced (R1-imp: the k = 16 counterexample) |
| e3 `SIGMA2_MAX` | 0.3574 | §4b: entry passes iff `k_j s2_q <= 0.3574`, `s2_q` = sample variance of `ell/sqrt(k)` over the context's cached successes with k <= K_MAX (needs >= 2). Applied to the scaled weight only, never the naive rho |
| e3 `C_BAR`, `A_REP` | 2.0, 1.0 | T2a: bias <= M B(2, chi2); `n_truncated == 0` is the exact pathwise certificate |
| e3 `SELECT`, `LAMBDA_SOFT` | freshest, 2.0 | F3 optimality; soft Gumbel-top-m keeps >= 98.6 % |
| e3 `TRUNC_GUARD` | 0.05 | `KmaxGuard` (heuristic): running `trunc_excess / mean omega` above 0.05 lowers K_MAX by 1 |
| e3 gate | off; "nat", 2e-3, omega 0 | G0–G4: biased, not a history reweighting. Exact-count top-k with index tie-break (fp3 (b): tie-inclusive overshoots) |

**Never offered:**
* inclusive subtree TD (KILL-E2);
* own-length or inclusive-mean length normalisation, and own-length regression baselines (KILL-E1);
* the unclipped `A + alpha sign(A) H` (KILL-E2);
* the naive rho replay with a success cache (GAP-R1: a 1/J_old tilt up to 440x, 14–42x LOO MSE).

### 3. Components and the theorem behind each

#### 3.1 (1) EWS v2 baseline (impl/e5; THM-E5 Thm E5.1 / E5.3 / E5.4 / E5.6, PART_E5 §1 v2; THM-E1 Thm 3.2)

`b_{q,g} = LOO_g + lam_{q,g} (t_q - LOO_g)`. Here `t_q = sum W R / sum W` and `lam_q = clip(N/Q, 0, 1)` are the
energy-weighted least-squares gain over the other contexts, with `N = t al - be` and `Q = t^2 s0 - 2 t s2 + s3`.
* Exclusive prefix and suffix scans of 11 per-context statistics are used, never total-minus-self.
* v2 sets `lam_{q,g} = 0` when `wloo_g > 4 wbar_q`, where `wloo_g` is the inside-outside LOO of W within q and `wbar_q`
  is the per-sample energy of the other contexts.
* Thm E5.4 gives `G TrCov = E[W(R - b)^2] - (1 - c^2/(G-1)) |mu|^2` for `b = a + c LOO`, so the fit minimises the
  forward-computable part.

Every coefficient of sample g reads only the other samples of q and the other contexts. This holds bitwise after rounding
(test, 4 formats), so the estimator is exactly unbiased.

Checks:
* naive loops, including v1 and v2, G = 1, a 64x-energy context and B in {31, 32, 66, 70, 80, 100}: 1e-11;
* e5-theorist's reference, v1 and v2: 1e-11;
* exact enumeration, sizes (2,2,2) and (2,2,2,1): 1e-13;
* `lam = 0` (B = 31, `z = inf`, `n_min = inf`, `r_out = 0`) gives impl/e1 `loo_mean` bytes.

#### 3.2 (2) Prefix-tree LOO-sibling TD (THM-E2 Part A Thm 3, §9), tau_g-free after the GAP-T1 fix

At every shared node the baseline is the mean reward of the other samples through that node. On an unshared tail it falls
back to the nearest shared ancestor. The root takes any baseline built from `(tau_{-g}, other contexts)`, such as EWS
(Lemma 0; exact enumeration with `b_root = 0.2 + 0.7 LOO^2`: 1e-12).

**Rounding fix (lead item 5, fp3 (c)).** `X(g, u)`, the sum of R over the other samples through u, is built without `R_g`:
* For each node, inside-outside exclusive sums run over its items: its children's subtree sums and the samples ending at it
  (impl/e1 `loo_sum`).
* Then `X(g, parent v) = X(g, v) + excl(v)` along g's path. Every addend is tau_g-free (E1 FP Thm 1.1), so all baselines of
  g (root default and sibling, first and further tokens) are exactly unbiased in every format.
* No node-sum-minus-own remains anywhere.

**Algorithm and checks.**
* Pass 1 accumulates counts and subtree sums by level. Pass 2 walks each path once, at cost O(#nodes + sum of path
  lengths).
* The node form `cf` is the sum of the pair advantages; `cr = cf` on singleton tails and 0 on shared unary steps
  (Thm 3(2)).
* Pair form, node form and the naive per-(sample, step) definition agree to 8e-17 on 200 random forests.
* **Internal endings.** Samples that end at an internal node count among those sharing it, because termination is part
  of tau. impl/e2 `token_advantages` excludes them and carries the last baseline forward instead. Both are exactly
  unbiased but they are different estimators: for seqs [[0], [1], [0, 0]] with R = (0, 1, 0), sample 2 token 1 gets 0.0
  here and -0.5 in e2 (cx3, impl-e1e2).
* Test `test_tree_baselines_never_read_own_reward`: changing `R_g` (real rewards) leaves every baseline of g bitwise
  unchanged in b64, b32, e7 and f7, while other samples' baselines do change.

#### 3.3 (2) Clipped entropy shaping (THM-E2 S.5 / B §6b)

`A + min(alpha H_detached, |A|/kappa)`. For binary R and any baseline independent of `tau_g`, the expected update is
`sum_h pi(h) (1 + D(alpha H(h); J)) grad_h`, with a weight in `[1 - 1/kappa, 1 + 1/kappa]`.
* Check: exact enumeration of a 3-armed bandit with G in {2, 3, 4} and three `(alpha H, kappa)` regimes matches the
  closed-form `D` to 1e-13 and stays inside the range.
* The unclipped `A + alpha sign(A) H` is **not** offered (`KILL-E2-entropy-field-conservative`): it is not a gradient field
  and it can descend.
* `alpha = 0` returns the input object itself.

#### 3.4 (4) Solve-rate-adaptive length price (new: Theorem LP)

**Setting.** Fix a context. Let `tau_1..tau_G` (G >= 2) be i.i.d. from `p_theta`, let `R` be bounded, and let `L = L(tau)` be any
function of the trajectory, for example its token count. Let `S_g = grad log p_theta(tau_g)`. Take any baseline `b_g` that is
measurable with respect to `(tau_{-g}, other contexts, independent randomness)`, such as LOO, EWS or a constant. Put
`p_g = mean_{j != g} R_j` and `Lb_g = mean_{j != g} L_j`, and

    A_g = (1 - beta l1 Lb_g) (R_g - b_g) - beta (l0 + l1 p_g) (L_g - Lb_g),     beta, l0, l1 constants.

**Theorem LP.** `E[(1/G) sum_g A_g S_g] = grad_theta U`, where

    U = J - beta (l0 + l1 J) E[L]        (J = E R; with l0 = 0, l1 = 1:  U = J (1 - beta E[L])).

*Proof.* `Lb_g`, `p_g` and `b_g` are independent of `tau_g`, and `E[S_g] = 0`. Because R and L are functions of `tau`, the
score identity gives `E[R S] = grad J` and `E[L S] = grad E L`. Hence:
* (i) `E[(1 - beta l1 Lb_g) R_g S_g] = (1 - beta l1 E L) grad J`;
* (ii) `E[(1 - beta l1 Lb_g) b_g S_g] = 0`;
* (iii) `E[(l0 + l1 p_g) L_g S_g] = (l0 + l1 J) grad E L`;
* (iv) `E[(l0 + l1 p_g) Lb_g S_g] = 0`.

Summing, the expectation is `(1 - beta l1 E L) grad J - beta (l0 + l1 J) grad E L`, which is `grad U` because
`grad(J E L) = E L grad J + J grad E L`. QED

**Corollaries.**
1. *What the price ascends.* The per-token price at solve rate J is `beta (l0 + l1 J)`. With the defaults it is 0 on prompts
   that are never solved and beta on prompts that are always solved. The objective is the product
   "success rate times a linear token discount", `J (1 - beta E L)`. It is a product of two expectations, so it needs two
   independent samples: that is why both `p_g` and `Lb_g` exclude g.
   lit3's "exact recipe 1" (reward `R - beta(p_{-g} L + Lb_{-g} R)`, baseline `p_{-g} - 2 beta p_{-g} Lb_{-g}`) is
   this estimator with `l0 = 0, l1 = 1` and the LOO baseline, written in another order. Published solve-rate penalties
   (ALP 2506.05256: inclusive `max(p, 1/K)`; Kimi k1.5; DDCA) use self-inclusive group statistics, so none of them is the
   gradient of a fixed objective (lit3, exact enumeration). ALP with leave-one-out weights is Cor 2's frozen-weight field.
2. *Without the chain-rule factor.* If `(1 - beta l1 Lb_g)` is replaced by 1, the expectation is exactly
   `grad U + beta l1 E[L] grad J` (test, 1e-12). That field is `grad J - beta(l0 + l1 J) grad E L`. Its 1-form has
   `d = -beta l1 dJ ^ dEL`, which is non-zero wherever `grad J` and `grad E L` are independent, so it is not the gradient of
   any objective. Per context it equals `Lambda(J) grad(Phi(J) - E L)` with `Phi' = 1/Lambda`, `Lambda = beta(l0 + l1 J)`:
   with the defaults, `J grad(log J/beta - E L)`. Across contexts it weights each context by `J_q`.
3. *Monotonicity.* With `beta = BETA_REL / L_max` and `BETA_REL < 1/l1`, we get `dU/dJ = 1 - beta l1 E L >= 1 - BETA_REL l1 > 0`.
   Every multiplier `1 - beta l1 Lb_g` lies in `[1 - BETA_REL l1, 1]`, so the sign of each reward advantage is kept.
4. *Why a price rather than a normaliser.* THM-E1 Thm 4 shows that per-sample or inclusive normalisers tilt the direction
   (`KILL-E1-length-normalisation`). The sample-excluding normaliser `D_{-g}` keeps the direction but reweights contexts by
   `E[1/D_{-g}]`. Multiplying Theorem LP's terms by `1/D_{-g}` breaks the product structure, because
   `E[Lb/D] != E L E[1/D]`. So the toolkit offers the price, and leaves a global constant normaliser (for example `G L_max`)
   as the only exact choice.
5. *Composition.* Multipliers measurable with respect to `tau_{-g}` commute with Lemma 0 of THM-E2. So
   `A_{g,t} = (1 - beta l1 Lb_g) TD_{g,t} - beta (l0 + l1 p_g)(L_g - Lb_g)`, with the LOO-sibling TD, is again exactly
   `grad U`. `G = 1` groups get no price.
6. *Rounding.* The rounded `p_g` and `Lb_g` come from inside-outside sums (impl/e1), so they are functions of `tau_{-g}`. As
   for every advantage, the only rounding that touches `tau_g` is the final `fl(A_g)` (THM-E1 B Thm 1.3, relative bias
   <= u/2 for binary R).

**Checks:**
* exact enumeration, G in {2, 3, 4}, binary and real rewards: `E = grad U` to 1e-12 with a non-trivial LOO-measurable
  baseline;
* the naive version equals `grad U + beta l1 E L grad J` to 1e-12;
* naive-loop oracle, ragged groups including G = 1: 1e-11.

#### 3.5 (3) Replay into all-zero groups and the covariance gate (impl/e3; PART_E3 T1, T1.3, T1.4, T2a, §4b, R1-beta, R1-imp, G0-G4)

**Trigger.** A group is degenerate iff `max R == 0`, an exact compare; all-one groups are untouched. Counting takes the
`m_q = min(2, #cached)` freshest successes of that context, with seeded tie-breaks. Combined LOO uses `n = G + m_q - 1`.

**Modes.**
* **adv_only (default).** No score term. Fresh `A_g = -beta` with `beta = min(sum R'/n, JHAT)`; JHAT comes from the
  freshest counted entry, and NaN or None means no cap.
  * T1.3 at a = 0: `E U_q = (1 + beta P0^(G-1)) grad J_q`. The direction is exact and there is zero staleness bias.
  * This is AR3PO's "advantage-only reuse". Its fixed-beta weakness is removed by the R1-beta cap.
* **is_scaled (opt-in).** A counted entry also gets a score term iff all of these hold; otherwise it acts as adv_only:
  * `age <= K_MAX` (2 with the LOO-rate JHAT, 4 with a tracked JHAT);
  * `JHAT > 0`;
  * `k s2_q <= 0.3574`, the cache-law guard.

  Its weight is `omega = exp(min(ell + log JHAT, log 2))`, and it enters as `wr = a (G/m_q) omega A'_j`.
  * T1.4: `E U_q = (1 + a (G/n) P0^G kappa_q + (m/n) P0^(G-1)) grad J_q`, with `kappa = E JHAT / J_old` (1 for the LOO-rate
    JHAT). The scale is <= 3 rather than 1/J_old.
  * `info["n_truncated"] == 0` is the exact pathwise certificate that the realised update equals the untruncated one.

**Exact checks (tests).**
* adv_only: `(1 + beta P0^(G-1)) grad J` for `beta` in {m/n, min(m/n, 0.05), min(m/n, 0.2), NaN-JHAT}, to 1e-15.
* is_scaled: `grad J + a P0^G (G/n) E_c[min(JHAT rho, cbar) S] + (m/n) P0^(G-1) grad J`, with `kappa` in {1, 0.6} and
  `cbar` in {1.2, 1.3, inf}, to 1e-14. The untruncated case is the T1.4 closed form.
* Naive loop oracle over 6 configurations of mode, `K_MAX`, m, guard and JHAT: 1e-11.

**GAP-R1 counterexample (test).** On a self-contained copy of my stale tabular world:
* the old behaviour-law log-normal guard admits contexts whose naive weight `min(rho, 2)` loses more than 25 % to
  truncation;
* the scaled weight under the cache-law guard stays at or below 5 % on every admitted context (at least 20 of them).

**Guards (identity object, no float op).** No degenerate group; no cached success for a degenerate group; gate off. These
are checked at N in {1024, ..., 32768}. With only too-stale entries, the fallback changes only its own group.

**Gate.** It detaches exactly `floor(fraction n_tokens)` tokens per shard, the top ones by C among `C > omega`, ties by
index. On fp3's tie input `(5, 0.5 x 63, 0.1 x 64)` with k = 2 it detaches exactly 2. It matches a naive per-shard sort,
with or without mask, for "nat" and "batchcov".

**Precision guards (fp3 FP_E3 §6, e3 addenda).**
* Precondition: identical logit precision in generator and trainer. `seq_logratio` warns when the log-prob dtypes differ.
* JHAT: NaN means unknown (no score term, no cap). An empty success counter must be passed as 0 (no score term, no push-down).
* The certificate uses the stable form `cbar * expm1(min(ell + log JHAT - log cbar, 700))^+`.
* The guard variance is computed two-pass in binary64.
* The gate score requires `log p` and `H` from one log-sum-exp; otherwise use `log p_y + H = sum_j p_j abs(s_j) - abs(s_y)`.
* Soft selection has no abs(A)-priority (gamma = 0), so the all-(-inf) logit case cannot occur.

**Sequence ratio.** The token difference is taken first, then a pairwise binary32 sum. It meets E3's binary32 bound at
L in {64, 1024, 4096}. With (1,8,7) log-probs the median error exceeds 1e-2 nat at L >= 1024 (prohibition).

### 4. Verification (83 tests, about 2 s together; each file is under its budget)

**cx3 differential fuzzing** against independent binary64 oracles (`scratch/coord-3/wave3/cx/`) matched every path to
3e-15 and found two bugs, both fixed with regression tests:
* BUG-1: `cov_gate` batchcov returned NaN shard means when masked pads hold -inf or NaN, and silently detached nothing.
  Pads are now zeroed before any statistic (`test_cov_gate_batchcov_ignores_masked_pads_cx3_bug1`).
* BUG-2: an empty batch raised a shape error. The toolkit now returns an empty array (`test_empty_batch_cx3_bug2`);
  the `csr` fix in impl/e5 was handed to impl-e1e2, its owner, who has since fixed it.
* BUG-3: `seq_logratio` gave NaN for the whole sequence when masked pads held -inf or NaN. Pads are now excluded before
  the subtraction (`test_seq_logratio_ignores_masked_pads_cx3_bug3`).
* Related hazard: a fully masked logit row gives H = NaN, so `shape_entropy(..., mask=...)` now sets pad entropy to 0
  (`test_shape_entropy_mask_zeroes_pad_entropy`).


| file | test | what | tolerance |
|---|---|---|---|
| e9 | `test_tree_td_matches_naive_loop_and_node_form` | pair and node form vs the per-(sample, step) definition; random forests, real and binary R | 1e-11 |
| e9 | `test_tree_td_exactly_unbiased_by_enumeration` | all G-tuples, G in {2, 3}, root baseline measurable in the other samples | 1e-12 |
| e9 | `test_tree_baselines_never_read_own_reward` (4 formats) | GAP-T1: g's own baselines are bitwise invariant to R_g | bytes |
| e9 | `test_shape_entropy_*` | oracle; `alpha = 0` returns the same object; exact bandit field `(1 + D) grad J` with D in range | 1e-11 / 1e-13 |
| e9 | `test_length_reg_*` | naive loops (ragged, G = 1); Thm LP and Cor 2 by exact enumeration | 1e-11 / 1e-12 |
| e9 | `test_low_precision_parity_mixed_bound` (b32, e7, f7) | LOO: per-sample bound plus fp3 T1 (`parity_tol`, verbatim); length price: fp3 T3 (L2) and its per-sample form FP_E9 §7 (worst err/bound 0.34); tree on binary R | derived |
| e9 | `test_toolkit_is_bitwise_the_modules` (4 formats) | `advantages(stein=True)` equals `e5.ews_advantages`, default equals LOO, byte-identical; re-exports are the same objects | bytes |
| e9 | `test_unchanged_paths_bitwise_equal_to_v1_snapshot` | LOO, price and entropy byte-equal to v1 (4 formats); tree pairs for binary R (3 formats); EWS within 1e-15 | bytes |
| e9 | `test_entropy_shaping_equals_impl_e2_in_binary64` | equals `impl/e2 clipped_entropy_shaping` | exact |
| e9 | `test_end_to_end_tree_td_with_length_price_ascends_U` | Thm LP Cor 5 with the tree pairs, all G-tuples | 1e-12 |
| e5 | `test_ews_matches_naive_loop_ragged` (6 cases; v2 and v1 pinned with `split=None, c_near=None` because impl/e5 now defaults to v2.2; v2.1 and v2.2 are tested in impl-e1e2's `test_impl_e5_v2.py`) | v2 and v1 by explicit loops; G = 1; a 64x-energy context; B in {31, 32, 66, 70, 80, 100} | 1e-11 |
| e5 | `test_ews_matches_e5_theorist_reference` | `_e5_ews_baseline`, v2 and v1 | 1e-11 |
| e5 | `test_lam_zero_is_loo_bit_for_bit` (4 formats) | B = 31, `z = inf`, `n_min = inf`, `r_out = 0` give impl/e1 `loo_mean` bytes | bytes |
| e5 | `test_ews_exactly_unbiased_by_enumeration` | sizes (2,2,2) and (2,2,2,1), rule forced active | 1e-13 |
| e5 | `test_rounded_coefficients_are_functions_of_the_other_contexts` (4 formats) | `(lam_q, t_q, wbar_q)` invariant to context q's data; `b_g` invariant to `(R_g, W_g)` | bytes |
| e5 | `test_low_precision_parity_derived_bound` (3 formats) | `(lam, t)` byte-equal to b64 on identical stored data; per-sample derived bound | derived |
| e5 | `test_operation_counts_match_part_e5_v2` | `B(25G + 46) - 66` flops, `8(24B + N)` bytes | exact |
| e3 | `test_replay_matches_naive_loop` (6 configurations x 15 batches) | counting, ties, cap, eligibility, cache-law guard, weights, `trunc_excess`, `n_truncated` | 1e-11 |
| e3 | `test_soft_selection_seeded_and_eligible_only` | Gumbel-top-m is reproducible and picks only eligible entries | exact |
| e3 | `test_guards_bit_identical` (N = 1024 .. 32768, both modes) | identity object; fallback touches only its group | identity / bytes |
| e3 | `test_exact_expectation_adv_only` (5 cases) | T1.3 with the R1-beta cap | 1e-15 |
| e3 | `test_exact_expectation_is_scaled_T14_T2a` (5 cases) | T1.4 and T2a | 1e-14 |
| e3 | `test_gapR1_naive_guard_fails_scaled_corrected_guard_passes` | trunc_check counterexample and its fix | > 0.25 / <= 0.05 |
| e3 | `test_kmax_guard`, `test_cov_gate_exact_count_on_ties`, `test_cov_gate_matches_naive` (3), `test_seq_logratio_*` | as named | exact / bound |
| e3 | `test_precision_guards_dtype_warning_and_stable_certificate` | warning when dtypes differ; finite certificate at ell = 1000; NaN or 0 JHAT never reaches omega | exact |

### 5. Ablation with the new defaults (exact ground truth; full per-configuration tables in `ablation_tables.md`)

**Worlds.** Each context is a tabular softmax over 2 tokens + STOP with its own parameter block, and rewards are
deterministic and binary. Three reward types:
* `endog`: failures are longer, and J spreads over [0, 0.99];
* `early`: the first token decides the reward;
* `late`: the last token decides it.

**Modes.**
* Exact: B = 8, Lmax = 3, all G-tuples, G = 4. Within-context components only; every unbiased row has exact bias below
  1e-16.
* MC: B = 64 (EWS active), Lmax = 4, M = 2000.

**Replay cache.** m = 2 cached successes per context, drawn from `p_old(.|R = 1)` with the policy k updates stale (step 0.3
along grad J).
* Tracked JHAT is the true `J_old`.
* LOO-rate JHAT is `K/(G-1)` with `K ~ Bin(G-1, J_old)`.
* The naive rho is emulated, for reference only, as `JHAT = 1` with the guard off.

**How to read replay rows.** By design (T1.1) the replay field is a positive per-context multiple of grad J. So the MSE
against grad J also counts the deliberate rescaling, and the scale-free `Phi` (E3 F0) is the quality measure.

**MSE / MSE_LOO** (B = 64, Lmax = 4, M = 2000 per configuration; SE < 0.5 % of each entry)

| estimator (target) | endog 4 | endog 8 | endog 16 | early 4 | early 8 | early 16 | late 4 | late 8 | late 16 |
|---|---|---|---|---|---|---|---|---|---|
| GRPO mean-centred (incl.) = (1-1/G) LOO (grad J) | 0.584 | 0.778 | 0.886 | 0.596 | 0.786 | 0.890 | 0.584 | 0.778 | 0.886 |
| GRPO mean/std (incl.) (grad J) | 2.863 | 5.074 | 7.925 | 2.887 | 5.031 | 7.845 | 2.800 | 4.499 | 6.299 |
| **LOO (default)** (grad J) | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 |
| **EWS v2, W = abs(S)^2** (grad J) | 0.820 | 0.898 | 0.930 | 0.712 | 0.829 | 0.884 | 0.681 | 0.795 | 0.849 |
| EWS v1 (grad J) | 0.820 | 0.898 | 0.930 | 0.712 | 0.829 | 0.884 | 0.681 | 0.795 | 0.849 |
| EWS v2, W = L (grad J) | 0.826 | 0.906 | 0.938 | 0.720 | 0.842 | 0.902 | 0.691 | 0.811 | 0.871 |
| EWS v2, W = 1 (grad J) | 0.877 | 0.953 | 0.980 | 0.755 | 0.886 | 0.948 | 0.738 | 0.869 | 0.936 |
| tree TD, LOO root (grad J) | 1.119 | 1.097 | 1.025 | 0.926 | 0.815 | 0.740 | 1.149 | 1.182 | 1.141 |
| tree TD + EWS root (grad J) | 1.031 | 1.073 | 1.022 | 0.648 | 0.677 | 0.658 | 0.952 | 1.082 | 1.080 |
| LOO + entropy clip a = 0.05 (grad J) | 0.977 | 0.975 | 0.974 | 1.018 | 1.025 | 1.031 | 1.022 | 1.028 | 1.032 |
| LOO + entropy clip a = 0.2 (grad J) | 0.960 | 0.956 | 0.958 | 1.127 | 1.163 | 1.187 | 1.140 | 1.174 | 1.195 |
| LOO + length price b_rel = 0.25 (grad U) | 0.839 | 0.828 | 0.821 | 0.724 | 0.717 | 0.712 | 0.716 | 0.708 | 0.703 |
| naive price, no chain-rule factor (grad U) | 1.133 | 1.134 | 1.152 | 1.011 | 1.023 | 1.055 | 0.993 | 0.997 | 1.012 |
| EWS + length price (grad U) | 0.658 | 0.720 | 0.744 | 0.506 | 0.586 | 0.623 | 0.483 | 0.561 | 0.597 |
| **replay adv_only (default), no JHAT** (grad J) | 1.135 | 1.025 | 1.003 | 1.008 | 0.980 | 0.993 | 0.999 | 0.985 | 0.996 |
| **replay adv_only, JHAT cap** (grad J) | 1.001 | 0.995 | 0.998 | 0.977 | 0.982 | 0.994 | 0.991 | 0.988 | 0.997 |
| replay is_scaled, tracked JHAT, K_MAX 4, k = 1 (grad J) | 1.160 | 1.025 | 0.995 | 1.062 | 0.987 | 0.986 | 1.064 | 1.003 | 0.996 |
| replay is_scaled, tracked JHAT, K_MAX 4, k = 4 (grad J) | 1.123 | 1.021 | 0.999 | 1.057 | 0.992 | 0.988 | 1.063 | 1.004 | 0.996 |
| replay is_scaled, LOO-rate JHAT, K_MAX 2, k = 1 (grad J) | 1.123 | 1.045 | 1.014 | 1.166 | 1.045 | 1.004 | 1.154 | 1.044 | 1.009 |
| replay is_scaled, LOO-rate JHAT, k = 4 -> adv_only (grad J) | 1.007 | 0.998 | 0.999 | 0.996 | 0.993 | 0.998 | 0.999 | 0.995 | 0.999 |
| replay naive rho, NOT offered, k = 1 (grad J) | 7.125 | 14.827 | 25.486 | 5.319 | 7.577 | 7.428 | 4.055 | 5.619 | 6.221 |
| replay naive rho, NOT offered, k = 4 (grad J) | 11.603 | 24.450 | 41.443 | 9.867 | 14.373 | 13.764 | 7.918 | 10.954 | 11.663 |

**Phi / Phi_LOO**, with `Phi = (E ghat . u)^2 / E|ghat|^2` and `u = grad J / |grad J|` (scale-free quality, E3 F0; higher is better)

| estimator (target) | endog 4 | endog 8 | endog 16 | early 4 | early 8 | early 16 | late 4 | late 8 | late 16 |
|---|---|---|---|---|---|---|---|---|---|
| GRPO mean-centred (incl.) = (1-1/G) LOO (grad J) | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 |
| GRPO mean/std (incl.) (grad J) | 0.989 | 0.954 | 0.932 | 0.999 | 0.994 | 0.989 | 0.999 | 0.999 | 0.998 |
| **LOO (default)** (grad J) | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 |
| **EWS v2, W = abs(S)^2** (grad J) | 1.151 | 1.060 | 1.026 | 1.229 | 1.081 | 1.032 | 1.307 | 1.126 | 1.058 |
| EWS v1 (grad J) | 1.151 | 1.060 | 1.026 | 1.229 | 1.081 | 1.032 | 1.307 | 1.126 | 1.058 |
| EWS v2, W = L (grad J) | 1.146 | 1.056 | 1.023 | 1.222 | 1.074 | 1.027 | 1.295 | 1.115 | 1.049 |
| EWS v2, W = 1 (grad J) | 1.099 | 1.027 | 1.007 | 1.189 | 1.053 | 1.014 | 1.239 | 1.077 | 1.024 |
| tree TD, LOO root (grad J) | 0.919 | 0.949 | 0.991 | 1.051 | 1.088 | 1.074 | 0.900 | 0.909 | 0.951 |
| tree TD + EWS root (grad J) | 0.975 | 0.961 | 0.992 | 1.296 | 1.164 | 1.100 | 1.035 | 0.956 | 0.973 |
| LOO + entropy clip a = 0.05 (grad J) | 1.014 | 1.014 | 1.009 | 0.995 | 0.991 | 0.992 | 0.993 | 0.987 | 0.989 |
| LOO + entropy clip a = 0.2 (grad J) | 1.016 | 1.016 | 1.010 | 0.952 | 0.952 | 0.963 | 0.942 | 0.936 | 0.948 |
| LOO + length price b_rel = 0.25 (grad U) | 1.004 | 1.006 | 1.000 | 0.957 | 0.973 | 0.982 | 0.954 | 0.970 | 0.980 |
| naive price, no chain-rule factor (grad U) | 1.018 | 1.015 | 1.008 | 0.970 | 0.981 | 0.987 | 0.958 | 0.971 | 0.980 |
| EWS + length price (grad U) | 1.191 | 1.083 | 1.035 | 1.194 | 1.060 | 1.017 | 1.260 | 1.096 | 1.038 |
| **replay adv_only (default), no JHAT** (grad J) | 1.003 | 0.999 | 1.000 | 1.115 | 1.022 | 1.003 | 1.143 | 1.023 | 1.002 |
| **replay adv_only, JHAT cap** (grad J) | 1.058 | 1.011 | 1.002 | 1.086 | 1.017 | 1.002 | 1.097 | 1.018 | 1.002 |
| replay is_scaled, tracked JHAT, K_MAX 4, k = 1 (grad J) | 1.118 | 1.039 | 1.011 | 1.247 | 1.057 | 1.010 | 1.287 | 1.058 | 1.008 |
| replay is_scaled, tracked JHAT, K_MAX 4, k = 4 (grad J) | 1.114 | 1.032 | 1.008 | 1.217 | 1.050 | 1.009 | 1.284 | 1.058 | 1.008 |
| replay is_scaled, LOO-rate JHAT, K_MAX 2, k = 1 (grad J) | 1.117 | 1.026 | 1.004 | 1.150 | 1.031 | 1.005 | 1.186 | 1.034 | 1.003 |
| replay is_scaled, LOO-rate JHAT, k = 4 -> adv_only (grad J) | 1.023 | 1.004 | 1.001 | 1.033 | 1.007 | 1.001 | 1.042 | 1.008 | 1.001 |
| replay naive rho, NOT offered, k = 1 (grad J) | 0.542 | 0.238 | 0.152 | 0.794 | 0.444 | 0.434 | 0.884 | 0.462 | 0.404 |
| replay naive rho, NOT offered, k = 4 (grad J) | 0.420 | 0.169 | 0.103 | 0.610 | 0.308 | 0.290 | 0.673 | 0.314 | 0.261 |

**Pathwise certificate.** Over all 9 configurations the opt-in scaled modes injected 645,058 score terms
(288,432 + 106,978 + 249,648) with **0 truncated** (`n_truncated = 0`). In these runs the realised scaled-IS update
therefore equals the untruncated T1.4 update exactly. The emulated naive rho truncated 240,236 of 288,432 entries at
k = 4.

**Reading.**
* **EWS v2 (opt-in)** is a real variance cut with the same target: MSE 0.68–0.93x LOO and Phi 1.03–1.31x in 9 of 9
  configurations. It is identical to v1 here because this world has no rare high-energy contexts; v2's fallback matters only
  there (PART_E5).
* **Replay, adv_only (default).**
  * Without a JHAT the MSE is 0.98–1.03x LOO, except `endog` G = 4 at 1.135x. The uncapped push-down `beta = m/(G+m-1)`
    overshoots on very hard contexts, which is the R1-beta effect.
  * With the JHAT cap: 0.98–1.00x, and Phi 1.00–1.10x. Use the cap whenever a per-prompt estimate exists.
* **Replay, is_scaled (opt-in).**
  * Tracked JHAT: the best Phi (1.01–1.29x) at MSE 0.99–1.16x LOO.
  * LOO-rate JHAT with K_MAX = 2: Phi 1.00–1.19x at k = 1. At k = 4 every entry exceeds K_MAX and falls back to adv_only.
  * The naive rho, which is not offered, costs 4–41x MSE and Phi 0.10–0.88x.
* **Tree TD** helps when the reward is fixed early: MSE 0.74–0.93x, Phi up to 1.09x, and 0.65–0.68x MSE with the EWS root.
  It hurts when the reward is fixed late (MSE 1.14–1.18x, Phi 0.90–0.95x).
* **Entropy shaping** is a reweighting, with Phi between 0.94x and 1.02x.
* **GRPO.** Inclusive mean-centring is `(1-1/G)` LOO: Phi is identical, and the lower MSE is pure shrink. Mean/std costs
  2.8–7.9x MSE.
* **Length price.**
  * Exactly unbiased for grad U. Scale-free, its variance stays within ±6 % of LOO's (MSE/LOO 0.70–0.84 is the
    `|grad U|^2 / |grad J|^2` scale).
  * The naive solve-rate price is biased against grad U by 15–21 % of `|grad U|`.

### 6. Complexity, N in {1024, ..., 32768}, and the N = 1024 guard

FLOP conventions follow THM-E1 §6 and THM-E2 §9, with binary rewards (LOO on the exact SMS path).
* EWS v2 is the instrumented count `B(25G + 46) - 66` (PART_E5 §7), with workspace `8(24B + N)` bytes.
* The tree is the tau_g-free version in its worst case, with no sharing below the root:
  `2(E + N) + 3(E + N) + 7P` flops, P being the (sample, node) pairs.
* The last column compares against the logit-level score pass `(6V + 2) N Lbar` at V = 131072 and Lbar = 1024.
* `complexity.json` has all 18 rows.

| N | G | B | GRPO | LOO | EWS v2 | LOO + price | tree (radix, worst) | tree (flat) | bytes LOO | bytes EWS | (EWS + price + entropy) / score pass |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 1024 | 4 | 256 | 2048 | 2816 | 37310 | 19712 | 17408 | 9437184 | 16384 | 73728 | 6.43e-06 |
| 1024 | 8 | 128 | 2048 | 2944 | 31422 | 20096 | 17408 | 9437184 | 16384 | 49152 | 6.42e-06 |
| 1024 | 16 | 64 | 2048 | 3008 | 28478 | 20288 | 17408 | 9437184 | 16384 | 36864 | 6.42e-06 |
| 2048 | 8 | 256 | 4096 | 5888 | 62910 | 40192 | 34816 | 18874368 | 32768 | 98304 | 6.42e-06 |
| 4096 | 8 | 512 | 8192 | 11776 | 125886 | 80384 | 69632 | 37748736 | 65536 | 196608 | 6.42e-06 |
| 8192 | 8 | 1024 | 16384 | 23552 | 251838 | 160768 | 139264 | 75497472 | 131072 | 393216 | 6.42e-06 |
| 16384 | 8 | 2048 | 32768 | 47104 | 503742 | 321536 | 278528 | 150994944 | 262144 | 786432 | 6.42e-06 |
| 32768 | 4 | 8192 | 65536 | 90112 | 1195966 | 630784 | 557056 | 301989888 | 524288 | 2359296 | 6.43e-06 |
| 32768 | 8 | 4096 | 65536 | 94208 | 1007550 | 643072 | 557056 | 301989888 | 524288 | 1572864 | 6.42e-06 |
| 32768 | 16 | 2048 | 65536 | 96256 | 913342 | 649216 | 557056 | 301989888 | 524288 | 1179648 | 6.42e-06 |

Measured NumPy wall time (µs, one core, Python overhead included; indicative only):

| N | G | GRPO | LOO (default) | EWS v2 | LOO + price | tree_td | replay adv_only | replay is_scaled | entropy / 1k tokens |
|---|---|---|---|---|---|---|---|---|---|
| 1024 | 4 | 5.5 | 95.8 | 332.1 | 220.9 | 396.1 | 100.8 | 135.1 | 6.3 |
| 1024 | 8 | 5.9 | 91.5 | 310.2 | 218.4 | 330.2 | 93.2 | 130.3 | 8.3 |
| 8192 | 8 | 33.1 | 313.2 | 1146.2 | 754.4 | 1790.7 | 202.1 | 273.3 | 6.0 |
| 32768 | 8 | 106.1 | 1082.6 | 3816.1 | 2809.9 | 7270.4 | 616.1 | 736.6 | 6.1 |

**Zero regression at N = 1024.**
* *Defaults.* The defaults are constant LOO (impl/e1 `loo_mean`, bitwise), replay adv_only, and everything else off:
  * no degenerate group, or no cached success: the input object is returned;
  * `alpha = 0` returns A itself;
  * `beta_rel = 0` and `B <= 31` both give LOO bit for bit.
* *Statistics.* Every default and opt-in component is at or below LOO in MSE, or above it in Phi, except:
  * tree TD on late rewards, and entropy shaping (both opt-in);
  * uncapped adv_only on `endog` G = 4 (1.135x MSE, Phi 1.003x), which the JHAT cap fixes (1.001x).
* *Cost.* Everything is O(N) plus O(B) with no N-crossover. The overhead against the score pass is 6.4e-6 at every N. Host
  time at N = 1024 is at most 0.4 ms. adv_only needs no extra forward pass; is_scaled needs `N f_D m Lbar / G` extra
  tokens. Both replay modes and the gate add 0 wire scalars.

### 7. Verdicts and GAPs

| item | verdict |
|---|---|
| (1) EWS v2 (impl/e5, opt-in) | **exactly unbiased, also after rounding**; MSE cut in every MC configuration (table §5); v2 adds the per-sample energy fallback that removes v1's 1.26–1.45x regressions (PART_E5). Default stays LOO pending the lead's call |
| (2) tree TD | **proven unbiased, tau_g-free in every format** (GAP-T1 closed); helps when the reward is fixed early, hurts when it is fixed late; no selection rule is proven (THM-E2 A3) |
| (2) clipped entropy shaping | proven reweighting, bounded [0.5, 1.5]; no variance benefit; off by default |
| (3) replay, default adv_only | **direction exact, zero staleness bias** (T1.3 + R1-beta cap); near LOO in MSE and Phi (§5) |
| (3) replay, is_scaled (opt-in) | T1.4 bounded scale; exact pathwise certificate `n_truncated == 0`; calibrated, not certified (R1-imp) |
| (3) gate | exact-count selection; off by default; biased (G0) |
| (4) length price | **Theorem LP, proven and tested**, matching lit3's U-statistic recipe; the chain-rule factor is necessary (Cor 2) |
| low precision | derived bounds asserted (fp3 T1, T3; E5 path per sample); binary64 coefficient path; (1,8,7) log-probs forbidden |

**Resolved in this revision:**
* **GAP-R1.** The log-normal behaviour-law guard fails for success caches (my exact counterexample). e3 corrected it to
  the scaled weight plus a cache-law guard plus a hard `K_MAX`. Both the counterexample and the fix are tests in
  `test_impl_e3.py`; the refutation is recorded in PART_E3 §4b.
* **GAP-R2.** The 1/J_old amplification. Advantage-only is the default (scale <= 1 + 1/G). Opt-in IS uses
  `omega = JHAT rho` (scale <= 3).
* **GAP-T1.** The tree's sum-minus-self is gone; tested bitwise in all formats.
* **GAP-P1.** The length-price parity is now fp3's derived T3 bound, no longer empirical.

**Still open:**
* **GAP-T2.** The help/hurt criterion for tree TD (THM-E2 A3).
* **GAP-L1.** Prices polynomial in J; only the affine price is exact here.
* **GAP-E5.** EWS stays **opt-in**. cx3 found a v2 rule failure at B >= 32 (near-solved contexts plus one always-failing
  context of typical energy give 1.87x LOO at G = 16, B = 64; the rule fails, not the implementation). e5-theorist is
  testing a stratified v3. Until it holds, keep `stein=False`. The §5 EWS rows are valid for the ablation world only.
  impl/e5's opt-in rule is now v2.2: the v2.1 all-equal-peers gate (`split`) plus a peer-plausibility gate
  (`c_near = 2.0`). This is the lead's decision, implemented by impl-e1e2. `advantages(stein=True)` follows that default.
  The §5 numbers were produced with v2, which `split=None, c_near=None` reproduces; `test_impl_e5.py` pins v2/v1 that
  way.
* **GAP-R3 (closed).** e3-theorist confirmed the guard form `k_j s2_q <= 0.3574`: `s2_q` is the ddof-1 variance of
  `ell/sqrt(k)` over at least 2 cached successes with k <= K_MAX, and otherwise the entry is adv_only. PART_E3 §4b and §6
  now state this. With mixed ages the drift inflates `s2_q`, which is conservative.

### 8. Follow-up problems

1. **Certified success-cache IS.** Find a guard, or a self-normalised weight, with a provable truncation bound under
   `K_MAX` and a minimum cache size. R1-imp rules out uniformly valid sample-based guards, so the target is a
   distribution-family statement. Measure the Phi gain over adv_only, currently 1–4 % in §5.
2. **Tree-node EWS.** Shrink the sibling means at each node toward cross-context or prefix-class targets with a significance
   guard. Goal: keep the early-reward gain without the late-reward loss.
3. **Polynomial solve-rate prices (GAP-L1).** Build exact U-statistic estimators of `grad[J - beta Lambda(J) E L]` for
   `deg Lambda <= G - 2`, and their variance cost against the affine price.


# Part B — Floating-point analysis

*Merged from `scratch/coord-3/wave3/fp/FP_E9.md`.*

## FP-E9 — Derived parity tolerances for `impl/e9_estimator_toolkit.py`, and a precision review of the toolkit

Coordinator 3, wave 3, precision analyst `fp3`. Checks: `explore_e9.py` (T1, T2: 5 reward worlds × G_max ∈ {4, 16, 64}
× fmt ∈ {b32, e7, f7} on the real toolkit, imported read-only) and `explore_e9_lenreg.py` (T3), JSON alongside.
The tolerances below are proofs, not fits. No fudge factor is needed, and the measured err/bound ≤ 0.65 everywhere.

### 0. Precision path of the toolkit (impl/e1 `fmt_ops`)
`store` rounds inputs and outputs, and `op` rounds every arithmetic result:

| fmt | store (u_s) | op (u_op) |
|---|---|---|
| b32 | binary32, 2^-24 | binary32, 2^-24 |
| e7 | (1,8,7), **2^-8** | binary32, 2^-24 |
| f7 | (1,8,7), 2^-8 | (1,8,7), 2^-8 |

`advantages(R, gid, …, fmt)` computes b = `loo_mean` (inside-outside tree for G ≥ 4, direct for G ≤ 3, exact SMS for
integer data). For more than 63 contexts it uses `ews_baseline` instead, with coefficients in binary64 and `shrink` form A in fmt.
It returns A = store(store(R) − store(b)), or `length_reg` if beta_rel > 0.
Let D = ⌈log₂ G_max⌉, ι = u_s if R is rounded on input (0 if R is exactly representable, e.g. 0/1), and
  β := (1 + ι)(1 + γ^op_{2D+1})(1 + u_s) − 1,
the relative error of the stored LOO baseline. The terms are input rounding, tree + division + count rounding, and the store.

**Lemma 0 (‖b_abs‖ ≤ ‖R‖).** Let b_abs,g = mean_{h≠g}|R_h| within g's group. Then ‖b_abs‖₂ ≤ ‖R‖₂ for every real R and any
ragged grouping. *Proof.* Jensen gives b_abs,g² ≤ mean_{h≠g}R_h². Summing over g in a group of size G, each R_h² appears
G − 1 times with weight 1/(G − 1). Singletons have b = 0. ∎

### 1. Theorems

#### T1 (LOO path; reference = binary64 on the UNROUNDED inputs)
  ‖Â − A‖₂ ≤ u_s‖A‖₂ + (1 + u_s)(ι + β)‖R‖₂.
*Proof.* Â = store(y), with y = R̃ − b̂ exact. Note that store(R) − store(b) of two stored numbers is rounded once:
FP-E1 Lemma 0.2 for f7, and exact in binary64 before `rn_1_8_7`. So |Â − y| ≤ u_s|y|. Also |y − A| ≤ ι|R| + β·b_abs. Hence
|Â − A| ≤ u_s|A| + (1+u_s)(ι|R| + β b_abs). Take L2 norms with Minkowski and apply Lemma 0. For signed R the tree's error is relative to Σ|R|, hence b_abs. ∎

#### T2 (EWS path; reference = binary64 on the SAME rounded inputs R̃ = store(R), W̃ = store(W))
  ‖Â − A‖₂ ≤ u_s‖A‖₂ + (1 + u_s)·k_s·‖t + ℓ_abs‖₂,  k_s := 3u_s + β₀ + γ^op_3(1 + u_s),  β₀ := β|_{ι=0},
where t is the pooled target of the sample's context and ℓ_abs is the LOO of |R̃|.
*Proof.* With identical inputs, λ and the CI guard decision are identical, up to binary64 rounding in a binary64 coefficient path.
`shrink` form A computes fl(fl(fl(1 − c̃)t̃) + fl(c̃ℓ̂)) with t̃ = store(t), c̃ = store(1 − λ), and ℓ̂ the stored LOO.
FP-E1 §3 gives γ^op_3 for the arithmetic. The input perturbations are (1−c)|t̃ − t| ≤ u_s t, c|ℓ̂ − ℓ| ≤ β₀ℓ_abs and
|c̃ − c||t − ℓ| ≤ u_s(t + ℓ_abs). The output store adds u_s. Then proceed as in T1 with ι = 0. ∎
**Why not the unrounded inputs here.** λ and the guard are discontinuous functions of the data. A guard decision that flips
between R and store(R) changes b by λ(t − ℓ) = O(1). That is a data-perturbation effect, not rounding, so no
rounding tolerance covers it. The EWS coefficient path itself is analysed in FP_E5 (binary64: every context certified).

#### T3 (length price, beta_rel ∈ [0, 1), R ∈ [0, ρ], L ∈ [0, L_max]; reference binary64 on unrounded inputs)
With β_p = β (solve-rate LOO), β_L = (1+u_s)(1+γ^op_{2D+1})(1+u_s) − 1 (length LOO; lengths > 256 are not exact in (1,8,7)),
and n the number of samples:
  ‖Â − A‖₂ ≤ u_s‖A‖ + (1+u_s)[ι‖R‖ + β‖b_abs‖ + l₁·br·β_L‖R − b‖ + √n·br·(l₁β_pρ + (l₀ + l₁ρ(1+β_p))(u_s + β_L))
        + γ^op_7(‖R − b‖ + ι‖R‖ + β‖b_abs‖ + √n·br·(l₀ + l₁ρ)(1 + u_s + β_p))].
*Proof.* Perturbation of A = (1 − βl₁L̄_b)(R − b) − β(l₀ + l₁p)(L − L̄_b), using βL, βL̄_b, β|L − L̄_b| ≤ br and
0 ≤ βl₁L̄_b < 1. Then ≤ 7 binary32/op roundings and the output store. ∎ Checked: worst err/bound 0.116 (36 configurations).

### 2. Tolerance table (what the E9 tests should assert)

Assert the mixed bound itself. For fixtures with ‖R‖/‖A‖ ≤ ρ_A, it implies the relative-L2 tolerance
tol_rel = u_s + (1+u_s)(ι + β)ρ_A (T1). Constants for G_max ≤ 64 (D ≤ 6):

| path | fmt | binary R (ι = 0) | real R (ι = u_s) |
|---|---|---|---|
| T1 LOO | b32 (u = 2^-24) | u‖A‖ + 14.00u‖R‖ | u‖A‖ + 16.00u‖R‖ |
| T1 LOO | **e7** (u = 2^-8) | **u‖A‖ + 1.0041u‖R‖** | **u‖A‖ + 3.0158u‖R‖** |
| T1 LOO | f7 (u = 2^-8, γ^{f7}_{13} = 0.0535) | u‖A‖ + 14.81u‖R‖ | u‖A‖ + 16.87u‖R‖ |
| T2 EWS (same rounded inputs) | b32 | u‖A‖ + 20.00u‖t + ℓ_abs‖ | same |
| T2 EWS | **e7** | **u‖A‖ + 4.016u‖t + ℓ_abs‖** | same |
| T2 EWS | f7 | u‖A‖ + 20.88u‖t + ℓ_abs‖ | same |

(b32 and f7 carry γ_{13} ≈ 13u from the tree; for e7 that term is binary32 and negligible.)

Measured against these bounds (`explore_e9.json`): T1 err/bound ≤ 0.24 (e7), ≤ 0.09 (f7), ≤ 0.10 (b32). T2 ≤ 0.65.
Measured relative-L2 parity: binary rewards with p ∈ [0.05, 0.95] give e7 1.2–2.5·10^-3 (tolerance 0.9–1.1·10^-2); real
rewards in [0, 1] give 3.2–4.4·10^-3 (tolerance 2.1–2.7·10^-2); f7 is within 1.6·10^-1.
**Do not assert a pure relative-L2 tolerance without a fixture condition on ‖R‖/‖A‖** (§3).

Ready-to-paste helper (T1):
```python
def parity_tol(A64, R, fmt, Gmax, exact_inputs):
    us = 2.0**-24 if fmt == "b32" else 2.0**-8
    uop = 2.0**-8 if fmt == "f7" else 2.0**-24
    D = int(np.ceil(np.log2(max(Gmax, 2))))
    g = lambda n: n * uop / (1 - n * uop)
    iota = 0.0 if exact_inputs else us
    beta = (1 + iota) * (1 + g(2 * D + 1)) * (1 + us) - 1
    return us * np.linalg.norm(A64) + (1 + us) * (iota + beta) * np.linalg.norm(R)
# assert np.linalg.norm(A_fmt - A64) <= parity_tol(A64, R, fmt, Gmax, exact_inputs=binary_rewards)
```

### 3. The precision floor, and the fix: shift before rounding

**Theorem (floor).** If the rewards in a group differ by less than half a (1,8,7) ulp of their common magnitude (spread
≲ u|R| ≈ 0.39 % of |R|), store(R) makes them equal. The computed advantages are then rounding noise of size u‖R‖, while the
true ‖A‖ can be arbitrarily small. Relative parity is impossible, and T1 shows it is the ‖R‖ term that dominates.
Failing inputs (`explore_e9.py`): R = 0.7 + 10^-3·N(0,1) (reward-model scores) gives e7 relative-L2 error **0.50–2.2**.
R = 0.3 + 10^-4·N(0,1) gives **0.13–11.9**. The mixed bound holds in all cases (err/bound ≤ 0.65).

**Proposition (shift equivariance).** For the LOO and EWS paths, A(R − c·1) = A(R) exactly for every constant c. LOO,
t and ℓ shift by c, and λ depends only on differences (FP_E5 §0). Rounding therefore acts on R − c, and T1/T2 hold
with ‖R − c‖ in place of ‖R‖. If c is τ-free (fixed in advance, or the previous step's mean reward), exact unbiasedness
under rounding is kept (FP-E1 Thm 1.1).
**Measured:** with c = μ the relative-L2 parity drops from 1.1–11.9 to **2.3–2.8·10^-3** (≈ 0.65u) for LOO and EWS,
in both e7 and f7. *Caveat:* the length price uses the solve rate p = LOO mean of R, which is **not** shift invariant. Pass the
unshifted R to the price term, or shift only the baseline path.

### 4. Precision review of the current toolkit

| item | finding | severity |
|---|---|---|
| `replay`: `w = exp(min(cdl, log c))`, cdl accumulated in binary32 | matches FP_E3 Prop 1.4 (truncated IS is decision-free) and Thm 1.5 (N4). OK | — |
| `ews_baseline`: coefficient path in binary64 | matches FP_E5 rec. 1. The expanded Q has κ_Q ≤ 1.4·10^7 in the worst world (binary64 relative error ≲ 10^-8). OK. Adding the Thm 3.3 rounding guard makes "never worse than LOO" a theorem | low |
| `shrink(loo, t, 1 − lam, …)` stores c = 1 − λ in (1,8,7) | λ̃ = 1 − store(1 − λ) has absolute error ≤ u(1 − λ): **17 % relative at λ = 0.01**. Within parity (T2 covers it), but the applied shrinkage is off. Store λ and use form B, ℓ + λ(t − ℓ) | low |
| `tree_td`: `(sm[u] − r)/(cnt[u] − 1)`, `(sm[v]·cnt[u] − cnt[v]·sm[u])`, default `b_root` = total − R | sum-minus-self. The docstring's "exactly unbiased in every format" holds for binary R (integer counts < 2^24) and up to rounding level otherwise. For real R it is **biased at 0.3–0.8 u** (FP-E1 Part B §2), and the cf form has unbounded relative error when the subtree mean ≈ the parent mean. Fix: inside-outside sums over the children (`loo_sum`) | medium (correctness of a stated claim) |
| `cov_gate`: `(C > 0) & (C >= partition(C)[-k])` | the score C = A(log p + H) is well conditioned (FP_E3 §2.5). The selection is tie-inclusive and can return far more than k (FI-7: 32k). Use a stable argsort with index tie-break, or the certified selection (FP_E3 Thm 2.2) | medium |
| rewards stored in (1,8,7) (fmt e7/f7) | precision floor §3. Shift by a τ-free c before rounding | high for reward-model scores |

### 5. Complexity
The tolerance helpers are O(n). The shift is one subtraction per sample. Stable top-k is O(N log N) or O(N) with
introselect + tie handling. Replacing SMS in `tree_td` by inside-outside costs 3 instead of 2 flops per node (FP-E1 table).
There is no regression at any N.

### 6. Status

| claim | verdict |
|---|---|
| derived (1,8,7) parity tolerance for advantages / baselines | **PROVEN** (T1, T2, T3), validated on the toolkit, err/bound ≤ 0.65 |
| a single relative-L2 tolerance | **REFUTED** without a fixture condition: relative error 0.5–11.9 when the reward spread is < u\|R\| (§3); valid as tol_rel = u + (1+u)(ι+β)·‖R‖/‖A‖ |
| shift-before-rounding restores parity | **PROVEN** (exact equivariance) + measured (2.3–2.8·10^-3) |
| toolkit `tree_td` exactly unbiased in every format | **CORRECTED** (binary R only; SMS is biased for real R) |
| toolkit `cov_gate` returns the top fraction | **REFUTED** for ties (FI-7) |

### 7. Update after e9-builder adopted the mixed bounds
* **EWS path now:** b = LOO + λ(t − LOO) is formed in binary64 from the stored LOO and stored once (no `shrink` form A). The
  "c = 1 − λ stored in (1,8,7)" defect of §4 is gone. e9-builder's per-sample assertion
  |Â − A| ≤ u|A| + (1+u)[(1−λ)β_L·LOO + u(|b| + (1−λ)β_L·LOO) + 10^-13(LOO + t)] (binary R, integer W ≤ 256, so stored = raw,
  λ and t byte-identical) is a correct specialisation of T2: (1−λ) multiplies the LOO error and λ(t − ·) is exact in binary64.
* **LOO path, per sample:** |Â_g − A_g| ≤ u|A_g| + (1+u)(ι|R_g| + β·b_abs,g), with b_abs,g the LOO mean of |R|. For R ≥ 0 this is
  e9-builder's form with LOO; **for signed rewards use |R| and LOO(|R|)**. Their γ_{2D+1} is the same as my β.
* **Length price, per sample (replaces the empirical 3u(‖A‖ + ‖R‖)):**
  |Â_g − A_g| ≤ u_s|A_g| + (1+u_s)[ι|R_g| + β·b_abs,g + l₁·br·β_L|R_g − b_g| + br(l₁β_pρ + (l₀ + l₁ρ(1+β_p))(u_s + β_L))
               + γ^op_7(|R_g − b_g| + ι|R_g| + β·b_abs,g + br(l₀ + l₁ρ)(1 + u_s + β_p))],
  with ρ = max R, br = beta_rel ∈ [0, 1), β_p = β, and β_L = (1+u_s)(1+γ^op_{2D+1})(1+u_s) − 1. Checked on the current toolkit
  (`length_reg`, LOO baseline, binary and real R, G_max ∈ {4, 16, 64}, br ∈ {0.25, 0.9}, b32/e7/f7): worst per-sample err/bound
  0.33, worst L2 form 0.12. For fmt = f7, `length_reg`'s final 7 operations run in float32, so γ^op_7 can be taken as γ^{b32}_7
  there; β_p and β_L keep the f7 γ (they come from `loo_mean` in f7). The f7 constant above is conservative.
* `tree_td`: the docstring is now corrected ("exact for binary R"). The gate uses binary64 C and an exact top-k with index tie-break
  per shard, which is correct; certified selection is not needed with binary64 scores.
