# THM-E5 — Energy-weighted cross-fitted shrinkage baseline (EWS): exact unbiasedness, forward risk identity, fast-rate bound, impossibility for context-level rules, per-sample outlier fallback

**Problem:** E5 (Track E, priority 0), follow-up of THM-E1. **Coordinator:** `math-swarm-3-stochastic-dynamical`.
**Drop-in implementation:** `impl/e5_ews_crossfit_shrinkage.py`, the single implementation. `impl/e1_unbiased_baselines_shrinkage_tilt.py`
and `impl/e9_estimator_toolkit.py` call it.
**Machine verification:** `verify/test_thm_e5_ews_crossfit_shrinkage.py`. Parts: theory (exact enumeration < 1e-11, one labelled
fixed-seed Rao–Blackwellised MC check), precision (exact rationals), and the implementation against the theory reference and naive loops.

This summary states the specification, what is proven, what was refuted, and what is open. Part A is the full theory, Part B the
floating-point analysis. Test names cited inside the parts are unchanged in the merged verification file. File paths inside the parts
refer to the working copies under `scratch/coord-3/wave3/`.

## S.1 Specification (copy-paste; Part A §§1, 7)

Inputs: flat per-sample rewards `R`, forward score energies `W = sum_t (1 - 2 pi_t(z_t) + |pi_t|^2)` (proxy `W = L` allowed; still
unbiased), and group (context) offsets. `LOO_g` is the mean reward of the other samples of the same context.

```
b_{q,g} = LOO_g + lam_{q,g} (t_q - LOO_g)
t_q     = pooled energy-weighted reward mean of the OTHER contexts            (exclusive prefix + suffix scans over contexts)
lam_q   = clip(N/Q, 0, 1),  N = sum_{q' != q} sum_g W (R - LOO)(t - LOO),  Q = sum_{q' != q} sum_g W (t - LOO)^2
          active only if >= 31 other contexts with G >= 2 (B >= 32) and the one-sided 95 % CI of N excludes 0 (z = 1.645)
lam_{q,g} = 0 if the mean W of the OTHER samples of q exceeds 4 x the other contexts' mean per-sample W  (v2 outlier fallback)
          (integer W: decide exactly in int64, E.ng * sum_{h != g} W_h > 4 (G_q - 1) E.s0; ties keep the coefficient)
coefficient path in binary64 (binary32 only with a shift by a batch-independent constant such as the previous step's t;
          never (1,8,7) arithmetic); B < 32 or rule inactive => constant LOO, bit for bit
```
v2.2 is the opt-in rule in `impl/e5`. It is v2 plus two gates; both use only the peers of `g` and the other contexts, so it stays
exactly unbiased:
* **all-equal-peers gate (v2.1, `split = 0.5`):** when the `G - 1` peers of `g` all have the same reward `v`, `lam_{q,g}` is capped by a
  coefficient fitted only on the other contexts' samples whose peers are all equal, on the same side of 1/2;
* **mixed-peer plausibility gate (v2.2, `c_near = 2`):** a sample with mixed peers is shrunk only if the peers' energy-weighted mean lies
  on the `t` side of `LOO_g`, or `|t - LOO_g| <= 2 sqrt(LOO_g (1 - LOO_g)/(G-1))`.

v2.1 is `c_near=None`, v2 is `split=None, c_near=None`, v1 is `n_min=63, r_out=None, split=None, c_near=None`. These are kept for
comparison only, and all three are refuted (S.2).

**Deployment default (lead's decision).** The library default is constant LOO, bit for bit: `impl/e1` `crossfit_coeffs(rule="loo")`
and the toolkit's `stein=False`. **EWS v2.2 is the opt-in rule, with an explicit warning: it is not a no-regression rule.** On the
252 standard configurations its worst case is 1.19x LOO. On `cx3`'s part-(F) family (a weakly endogenous mid-`p` context: a root
decision followed by filler steps) it reaches 1.40–1.83x at `G = 16` and up to 2.26x, certified >= 1.318x. It keeps the 58–94 %
(`B = 32`) and 67–94 % (`B = 64`) MSE cuts on endogenous priors. Exact dominance is impossible for any rule of this kind (S.2). Enable
it only for workloads known to be strongly and sign-consistently endogenous; otherwise keep constant LOO.

## S.2 Status of every claim

| Claim | Status | Where |
|---|---|---|
| Exact unbiasedness, also for the rounded coefficients (they are bitwise functions of the other contexts and the other samples) | proven | A Thm E5.1 |
| Forward risk identity `G TrCov = E[W (R - b)^2] - (1 - c^2/(G-1)) |mu|^2` for `b = a + c LOO` (only the coupling is not forward-computable) | proven | A Lemma E5.2 |
| Exact conditional risk; exactly unbiased estimating equations; dropping `|mu|^2` is conservative | proven | A Thm E5.3–E5.4 |
| Population geometry: pooled energy-weighted mean is the oracle constant; closed-form exceptional set | proven | A Prop E5.5 |
| Fast-rate `O(1/n)` oracle inequality with explicit constants (i.i.d. contexts; loose by 6–27x at `n = 63`) | proven | A Thm E5.6–E5.8 |
| "A cross-fitted rule never loses to LOO once `B >= 64`" (v1, Zeng et al., James–Stein) | **REFUTED**: every context-level rule loses linearly in one outlier's energy | A Prop E5.11; `kills/KILL-E5-context-level-crossfit-outlier.md` |
| v2 per-sample fallback: per-context excess over LOO bounded and vanishing as the outlier energy grows | proven | A Prop E5.12 |
| Exact risk with per-sample coefficients (two-point world) | proven | A Prop E5.10 |
| v3 (coefficient fitted per leave-one-out stratum everywhere) | **negative result**: fixes the v2 counterexample but regresses up to 1.37x elsewhere (sparse strata) | A §5b |
| v2.1 (all-equal-peers gate): exactly unbiased; never shrinks more than v2; on the v2 counterexample family 0.75–0.999x LOO | unbiased **proven** | A §5b |
| "v2.1 is never worse than LOO at `B >= 32`" (measured worst 1.0007x over 150 configurations) | **REFUTED** (found by `cx3`): one nearly-dead context (`p = 1/8`, same energy) among near-solved contexts gives 1.51x LOO at `G = 16, B = 64` (certified >= 1.413x), 2.62x at 3.99x energy | `kills/KILL-E5-crossfit-plugin-dominance.md` (K1d) |
| v2.2 (mixed-peer plausibility gate): exactly unbiased (enumeration, `G = 3`); worst 1.19x LOO on 18 near-threshold nearly-dead rows (v2.1: 3.57x), <= 1.000x on the other 234 of 252 configurations; endogenous gains unchanged | unbiased **proven**; performance **numerical, not a no-regression claim** | A §5c, Table 7 |
| "v2.2 is never worse than LOO" | **REFUTED** (found by `cx3`, part (F)): a weakly endogenous mid-`p` context whose peer energy tilt points toward `t` passes the direction test; 1.40–1.83x LOO at `G = 16, B = 32/64`, 1.10–1.50x at `G = 8, B = 128`, up to 2.26x (certified >= 1.318x) | `kills/KILL-E5-crossfit-plugin-dominance.md` (F) |
| Exact dominance over LOO is impossible for any rule that shrinks on a LOO-measurable event (only the worst-case excess can be bounded) | proven for context-level coefficients (Prop E5.11); construction for LOO-measurable gates | A §5b, GAP-E5-1 |
| v2 never worse than LOO in aggregate for `B >= 32` | **REFUTED** (found by `cx3`, confirmed by the theorist): `B - 1` near-solved contexts (`p = 63/64`) plus one always-failing context of *typical* energy give 1.87x LOO (`G = 16, B = 64`), 2.73x (`G = 16, B = 32`), 1.36x (`G = 8, B = 128`). Same mechanism as Prop E5.11 with a reward outlier instead of an energy outlier, so the energy fallback cannot see it. The earlier 270 tested configurations (worst 1.0001x) did not contain this case | `kills/KILL-E5-crossfit-plugin-dominance.md` |
| MSE cut vs constant LOO (v2, on the tested priors): 66–94 % (`B = 32`) / 67–95 % (`B = 64`) on endogenous (type-A) priors; 38/20/9 % on A+B mixtures and 25/10/3 % without endogeneity at `B = 64` (`G = 4/8/16`) | numerical (exact conditional risks) | A §5 |
| Against the published Zeng et al. plug-in at `B = 64`: better in 21/24 rows, worse by at most 0.032 in 3 | numerical | A §5 |
| Precision: cancellation is in `Q`, not `N`; binary32 fails for small-spread real rewards (`|dlam| = 0.99`); shift fix; certified CI decision; rounding guard never worse than LOO; fallback flip band | proven | B, A Prop E5.9 |

## S.3 Gates

* **Gate 1 (proof).** Part A and Part B.
* **Gate 2 (tests).** Theory tests (exact enumeration), precision tests (exact rationals), implementation tests: v1, v2 and `z = None`
  against the theory reference (< 1e-11), bitwise independence in 4 formats, exact unbiasedness by enumeration in binary64 and
  (1,8,7) with the fallback firing, ragged/empty/`G = 1` contexts against a loop oracle, the LOO fallback bit for bit.
* **Gate 3 (cost).** `B(25G + 46) - 66` flops on top of the leave-one-out path (about `5N`), 11 scalars per context, 176 wire scalars at
  `P = 8` shards, independent of `N`. At `N = 1024` with `G in {4, 8, 16}` the batch has `B in {256, 128, 64}` contexts and the rule
  is active. Below `B = 32` the output is constant LOO bit for bit, so there is no regression at small batches by construction.
* **Gate 4 (drop-in).** `impl/e5_ews_crossfit_shrinkage.py` (200 lines). It includes the exact int64 outlier decision for integer `W`; v1 is
  available as `n_min=N_MIN_OTHER_V1, r_out=None`. JSON cost table: `benchmarks/e5_ews/complexity.json`.

## S.4 Prior art (sources opened by the literature scout; `notes/coord-3/literature/LIT-E3-E5-E9.md`)

* OBLR-PO / variance-aware baselines (arXiv 2511.23310, Thm 7, eq. 31): the within-context score-norm-weighted LOO baseline, with exact
  norms from a backward pass. New here: the forward-only energy, cross-context pooling, the gradient-MSE coefficient, cross-fitting,
  Lemma E5.2, Props E5.5, E5.11, E5.12.
* Vlassis et al. (arXiv 2106.07914, Lemma 11): three-fold cross-fitted control variates, exactly unbiased and asymptotically optimal,
  with no finite-sample result. Thm E5.6 supplies one for this setting.
* Zeng et al. (arXiv 2511.03710): their coefficient minimises the unweighted baseline MSE. It is covered by the impossibility result
  and loses to LOO in 4 of 24 rows at `B = 64` (up to 10.2 %).

## S.5 Refuted claims

* `kills/KILL-E5-context-level-crossfit-outlier.md`: context-level cross-fitted shrinkage (EWS v1, Zeng et al.'s plug-in) loses to
  constant LOO by an unbounded factor (at least 2.98x and 2.55x at outlier length 2048 in a 63 + 1 context instance).
* `kills/KILL-E5-crossfit-plugin-dominance.md` (by `cx3`): (K1) the population plug-in of `N1/Q` does not dominate LOO when `N1 > 0` (+145 % at `G = 4`, all type A, through transfer); (K1b) the cross-fitted pooled energy-weighted mean can lose by +182 %; (K1c) EWS v2 loses at `B >= 32` (1.86x at `G = 16, B = 64`); (K1d) v2.1 loses too (1.51x, certified >= 1.413x); (F) v2.2 loses too (up to 2.26x, certified >= 1.318x).
* Inside Part A: the `B >= 64` safety claim for v1 (1.19x at `B = 64`, 1.45x at `B = 128`); "the cancellation is in `N`" (Part B). Part A §5 predates the v2 refutation: where it says no tested configuration at `B >= 32` regressed, read S.2.

---


# Part A — Theory

*Merged from `scratch/coord-3/wave3/e5/PART_E5.md`.*

## PART E5 — Gradient-MSE-optimal, cross-fitted, energy-weighted shrinkage baseline (EWS) — FINAL (wave 3)

**Problem:** E5 (Track E, priority 0), coordinator `math-swarm-3-stochastic-dynamical`, theorist `e5-theorist`.
**Builds on:** `theorems/THM-E1-unbiased-baselines-shrinkage-tilt.md` (notation of its Part A §0; Thm 2.3, 3.1–3.5, §3.8, S.6).
**Machine verification:** `scratch/coord-3/wave3/e5/test_e5_shrinkage.py`. It has 14 tests and runs in about 2.3 s.
The floating-point analysis is by `fp3`: `scratch/coord-3/wave3/fp/FP_E5.md`, with `test_fp_e5.py`. All identities are checked by
exact enumeration at `< 1e-11`. Two fixed-seed Rao–Blackwellised Monte Carlo checks are labelled as numerical.
`python test_e5_shrinkage.py tables` regenerates Tables 2, 5 and 6 (about 25 s). Table 7 comes from the scratch sweep described in §5c.
**Specs sent** to `e9-builder` and `impl-e1e2`, in order:
- v1;
- v2, which adds the per-sample energy-outlier fallback of §1 step 5 and lowers the batch minimum from 64 to 32 contexts;
- v2.1, which adds the all-equal-peers gate of §1 step 5b, in response to `cx3`'s counterexample to v2 (§5b; K1c). It is refuted itself (§5c; K1d of `kills/KILL-E5-crossfit-plugin-dominance.md`).
- **v2.2 (the opt-in rule, final for this wave)**, which adds the peer-plausibility gate of §1 step 5c (§5c). The lead decided this is the last rule iteration this wave: exact dominance is impossible (row 13), and further patches only move the cliff.
Formulas and estimators also went to `fp3` and `cx3`.

### S. Summary

| # | Statement | Verdict |
|---|---|---|
| 1 | **Rule EWS v2.2, the opt-in** (§1). The default is **constant LOO**. v2.2 is **not** a no-regression rule:
  - measured worst 1.19x LOO on the 18 near-threshold nearly-dead rows, and `<= 1.000x` on the other 234 of 252 configurations (§5c);
  - `cx3`'s part (F) shows up to 2.26x (certified `>= 1.318x`) with a weakly endogenous mid-`p` context (§5c).
  Use it only for workloads known to be strongly and sign-consistently endogenous. Rule: `b_{q,g} = LOO_g + lam_{q,g} (t_q - LOO_g)`.
  - `t_q` is the pooled energy-weighted reward mean of the *other* contexts.
  - `lam_q` is the cross-fitted, energy-weighted least-squares slope of `R - LOO` on `t - LOO`, clipped to `[0,1]`, behind a one-sided CI guard and `B >= 32`.
  - Three per-sample gates, using only the sample's peers and other contexts:
    - (v2) energy outlier: mean peer energy above 4x the other contexts' mean gives `lam = 0`;
    - (v2.1) all-equal peers: cap by the coefficient fitted on other contexts' all-equal-peer samples;
    - (v2.2) mixed peers: shrink only if the peers' energy-weighted mean lies on the `t` side of `LOO`, or `|t - LOO| <= 2` binomial SE.
  - v2.1, v2 and v1 stay selectable. | defined |
| 2 | Exact unbiasedness, also for the *rounded* coefficients (exclusive prefix/suffix scans) and for the per-sample fallback (Thm E5.1). Rounding (with fp3, FP_E5): the binary32 coefficient path is REFUTED for real rewards with small spread (`|dlam| = 0.99`). The fix is a data-independent shift (`|dlam| = 1.4e-5`) or binary64. | **PROVEN** / fix verified |
| 3 | Forward risk identity `G TrCov = E[W (R - b)^2] - (1 - c^2/(G-1)) |mu|^2` for `b = a + c LOO` (Lemma E5.2) | **PROVEN** |
| 4 | Exact conditional risk; exactly unbiased estimating equations; dropping `|mu|^2` is conservative (Thm E5.3, E5.4). Exact risk with per-sample coefficients in the two-point world (Prop E5.10). | **PROVEN** |
| 5 | Population geometry (Prop E5.5): the best intercept for a given `c` is `t* - c pbar_eps`; the EWS segment contains the `(a,c)` oracle iff `c*(t* - pbar_eps) = 0`; closed-form exceptional set | **PROVEN** |
| 6 | Fast-rate `O(1/n)` oracle inequality with explicit constants for i.i.d. contexts (Thm E5.6, Cor E5.7, E5.8) | **PROVEN**. Checked exactly for `n <= 4` and by MC to `n = 255`. Loose by a factor of 6–27 at `n = 63`. |
| 7 | **Impossibility (new).** Every *context-level* cross-fitted rule (coefficients of `q` measurable w.r.t. the other contexts, not trivially LOO) loses to LOO by a margin linear in the score energy of one constant-reward context (Prop E5.11). This covers EWS v1, Zeng et al. and James–Stein. Instance: v1 1.64x and 2.12x, Zeng 3.9x and 5.0x at G = 4 and 8 (63 type-A contexts plus one always-failing context of length 2048). | **PROVEN** (+ exact instance) |
| 8 | **v2 single-context bound (new).** v2's excess over LOO in any context is at most `eps P + 2|mu| sqrt((G-1) 4 wbar P) + 4 (G-1)^2 wbar P`, where `P` is the probability that the fallback does *not* fire. It vanishes as the outlier energy grows (Prop E5.12). | **PROVEN** |
| 9 | "EWS never loses to constant LOO" | **REFUTED for every version.**
- **v1:** small `B` (2.43x at `B = 4`, 1.26x at `B = 16`); at `B >= 64` with rare 32–128x-energy contexts (1.19x at `B = 64`, 1.45x at `B = 128`); and with one long constant-reward context (Prop E5.11, `kills/KILL-E5-context-level-crossfit-outlier.md`).
- **v2:** `kills/KILL-E5-crossfit-plugin-dominance.md`, K1c, section (D) (near-solved contexts plus one always-failing context of *typical* energy): 1.86x at `B = 64`, 2.71x at `B = 32`, 7.85x at 3.99x energy (§5b).
- **v2.1:** `kills/KILL-E5-crossfit-plugin-dominance.md`, K1d, section (E): one *nearly*-dead context (`p = 1/8`, same energy) among near-solved contexts gives 1.51x at `G = 16`, `B = 64` (certified `>= 1.413x`), and 2.62–3.57x at 3.99x energy (§5c, Table 7). On the 150 rows of Tables 2, 5 and 6 at `B >= 32` its worst is 1.0007x, but that is not a guarantee.
- **v2.2 (the opt-in):** measured worst **1.19x** LOO, on 18 rows with a nearly-dead context at 3.99x energy (just under `R_OUT`). It is `<= 1.000x` in the other 234 of 252 configurations (§5c, Table 7). This is **explicitly not a no-regression claim**. **REFUTED** as no-regression by `kills/KILL-E5-crossfit-plugin-dominance.md`, part (F): a weakly endogenous mid-`p` context passes the direction test (certified `>= 1.318x` at `G = 16`, `B = 64`; up to 2.26x measured).
- Exact dominance is impossible (row 13). | REFUTED (v1, v2, v2.1, v2.2) |
| 10 | MSE cut against constant LOO, **v2.1** (Table 2 numbers; v2.2 equals v2.1 to `1e-3` on all type-A rows and is within +0.05 of the LOO risk on the others, §5c) at `B = 64` (32): 67–94 % (58–94 %) on every sign-consistent endogenous prior; 37/17/9 % (34/14/6 %) on the A+B mixture; 24/6/2 % (22/10/4 %) without endogeneity; 9/0/0 % (7/0/0 %) on the exceptional configuration (`G = 4/8/16`). The all-equal gate costs part of v2's gain on some rows. | NUMERICAL (Rao–Blackwellised MC, relative SE `<= 6e-4`) |
| 11 | Against Zeng et al.'s plug-in at `B = 64`: v2.1 is better in 21 of 24 rows and worse by up to 0.049 in 3 (no endogeneity, `G = 4` and `8`; exceptional, `G = 4`). Zeng's plug-in loses to LOO in 4 rows of Table 2 (up to +10 %), up to +18 % on Table 5, and up to +5.7x on Table 6. | NUMERICAL |
| 12 | **Negative result:** fitting the coefficient separately in *every* leave-one-out stratum (v3) fixes `cx3`'s instance but regresses elsewhere (up to 1.37x). Sparse strata switch the guard on and off, and the coupling term `(G-1)|mu|^2 E(f(K'+1)-f(K'))^2` that the forward fit ignores becomes large. | NUMERICAL |
| 13 | **Structural impossibility of exact dominance.** Any rule whose coefficient is cross-fitted *across* contexts loses to LOO by a margin linear in the energy of one constant-reward context (Prop E5.11). More generally, any rule that shrinks on some LOO-measurable event can be made to lose by an adversary that makes the gains elsewhere arbitrarily small (§5b, GAP-E5-1). So uniform dominance over constant LOO is impossible, and only the worst-case excess can be bounded. | **PROVEN** (Prop E5.11); general form shown by construction (§5b) |

Main practical finding: the coefficient that matters is the energy-weighted regression slope evaluated toward the
energy-weighted target. With it, EWS tracks the pooled energy-weighted mean where that mean is excellent (type-A priors:
within 0.004 of the LOO risk at `B = 64`). It also falls back to James–Stein-type shrinkage or to LOO where the pooled mean is catastrophic (up to 4.8x LOO).
No cross-fitted rule can be safe against a rare high-energy context it never sees (Prop E5.11). The per-sample energy test is
the cheapest information that can see it, and it removes every regression observed.

---

### 0. Setting

E1 Part A §0. Context `q` has `G >= 2` i.i.d. trajectories. `R in [0,1]`. `S = grad log p(tau)`. `W := |S|^2`.
In tabular softmax, `W = sum_t (1 - 2 pi_t(z_t) + |pi_t|^2)` pathwise, so no backward pass is needed (E1 S.6). For a general network, `W` is
the logit-space energy: unbiasedness is unaffected, and only the optimality statements refer to `|S|^2`. Per context:
`p`, `sigma^2`, `eps = E W`, `b* = E[RW]/eps`, `Cov(R,W) = eps (b* - p)`, `mu = grad J`, `V*`. `LOO_g` is the mean reward of
the other samples of the context. `F_{-q}` is the sigma-field of the other contexts and the auxiliary randomness.
`r_q(a,c) = G E[|ghat_q - mu_q|^2]` for `b = a + c LOO` with `(a,c)` fixed (E1 Thm 3.1).

### 1. The rule (EWS v2.2, the opt-in; v2.1 = without step 5c; v2 = without 5b and 5c; v1 = without 5, 5b, 5c, with `N_MIN_OTHER = 63`)

Inputs are flat per-sample arrays `R`, `W`, `gid`. `W = L` is an allowed proxy: still exactly unbiased, only less optimal.

1. `LOO_g` by inside-outside / prefix–suffix sums (never sum-minus-self), for contexts with `G_q >= 2`. The same is done
   for the energies: `wloo_g = (sum of W over the other samples of the context)/(G_q - 1)`.
2. Per context (11 scalars), with `d_g = W_g (R_g - LOO_g)` computed directly:
   `cnt = 1, s0 = sum W, s1 = sum W R, s2 = sum W LOO, s3 = sum W LOO^2, al = sum d, be = sum d LOO, al2 = al^2, ab = al be,
   be2 = be^2, ng = G_q`.
3. `E_q = sum_{q' != q}` stats, by exclusive prefix + suffix scans (`E_q = pre_{<q} + suf_{>q}`).
4. Context coefficient (binary64 or binary32):
   ```
   n = E.cnt;  if n < 31 or E.s0 <= 0: lam_q = 0
   t    = E.s1 / E.s0                                  # pooled energy-weighted reward mean of the other contexts
   Nsum = t E.al - E.be                                # = sum_{q'!=q} sum_g W (R - LOO)(t - LOO)
   Qsum = t^2 E.s0 - 2 t E.s2 + E.s3                   # = sum_{q'!=q} sum_g W (t - LOO)^2
   var  = max(t^2 E.al2 - 2 t E.ab + E.be2 - Nsum^2/n, 0)/(n - 1)
   lam_q = clip(Nsum/Qsum, 0, 1) if (Qsum > 0 and Nsum > 1.645 sqrt(n var)) else 0
   wbar_q = E.s0 / E.ng                                # mean per-sample energy of the other contexts
   ```
5. **Per-sample energy-outlier fallback (v2):** `lam_{q,g} = 0 if wloo_g > 4 wbar_q else lam_q`.
5b. **All-equal-peers gate (v2.1).** If the `G_q - 1` peers of sample `g` all have the same reward `v` (`min == max` over the peers,
   by prefix/suffix min and max), put `s = [v > 1/2]`. Set `lam_{q,g} = min(lam_{q,g}, lam^ext_{q,s})`, where `lam^ext_{q,s}` comes from the same
   `t / N / Q / var / CI` formulas, applied only to the other contexts' samples whose peers are all equal on side `s`. That is 8 extra
   per-context statistics per side (`s0, s2, s3, al, be, al2, ab, be2` restricted to those samples). Binary rewards reduce this to
   `K_{-g} in {0, G-1}`.
5c. **Peer-plausibility gate (v2.2).** For a sample with *mixed* peers, compute:
   - `ew_g`, the peers' energy-weighted mean reward (inside-outside LOO sums of `W R` and `W`; `LOO_g` if the peer `W` sum is 0);
   - `se_g = sqrt(LOO_g (1 - LOO_g)/(G_q - 1))`.
   Keep `lam_{q,g}` only if `(t_q - LOO_g)(ew_g - LOO_g) > 0` or `|t_q - LOO_g| <= C_NEAR se_g` (`C_NEAR = 2`); otherwise set `lam_{q,g} = 0`.
6. `b_{q,g} = LOO_g + lam_{q,g} (t_q - LOO_g)`, `A_{q,g} = R_g - b_{q,g}`. Contexts with `G_q = 1` use the constant-LOO fill.
   `lam = 0` reproduces constant LOO bit for bit.

In `(a, c)` coordinates the context coefficient is `(a, c) = (lam t, 1 - lam)`. "EWS raw" in the tables is the context coefficient
with no guard at all (`n >= 1`, no CI, no fallback). "EWS v1" is the first spec: `n >= 63`, CI guard, no fallback.

### 2. Unbiasedness and exact risk

**Theorem E5.1 (exact unbiasedness).**
(a) If `(lam_q, t_q)` are `F_{-q}`-measurable, then `E[ghat_q | F_{-q}] = mu_q`.
(b) With step 3 as stated, the rounded `(lam_q, t_q)` are deterministic functions of the other contexts' (rounded) data,
in every arithmetic. Hence (a) holds for the computed estimator. Total-minus-self (`tot - st_q`) loses this property (E1-FP P1).
(c) (v2) The per-sample coefficient `lam_{q,g}` is a function of `(tau_{q,-g}, F_{-q})`: `wloo_g` uses only the other samples
of the context, and with prefix/suffix sums its rounded value is bitwise independent of sample `g`. So (a) holds for v2.

*Proof.* `b_{q,g}` is a function of `(tau_{q,-g}, F_{-q})`, which is independent of `tau_{q,g}`. Then
`E[(R_g - b_g) S_g | tau_{q,-g}, F_{-q}] = mu_q - b_g E S_g = mu_q` (E1 Cor 1.3). For (b): `pre_{<q}` and `suf_{>q}` are
computed by a fixed sequence of roundings applied to `st_{q'}`, `q' != q`, and the rule is a fixed function of `E_q`. QED
*Tests:* `test_e5_ews_exactly_unbiased_with_exact_conditional_risk` (all 3·2-tuples, shared parameters, binary and continuous
rewards, guard on and off: bias `< 1e-12`); `test_e5_exclusive_scan_is_a_function_of_the_other_contexts_bitwise` (binary64,
binary32, (1,8,7)-stored inputs: changing context `q` leaves `(lam_q, t_q)` bitwise unchanged).

**Lemma E5.2 (forward risk identity).** If `b_g = a + c LOO_g` with `(a, c)` `F_{-q}`-measurable, then

    G E[|ghat_q - mu_q|^2 | F_{-q}] = E[W_g (R_g - b_g)^2 | F_{-q}] - (1 - c^2/(G-1)) |mu_q|^2 .

*Proof.* E1 Cor 2.2 gives `G TrCov = E[(R-b*)^2 W] - |mu|^2 + eps E(b_g - b*)^2 + c^2 |mu|^2/(G-1)`. Since `b_g` is independent
of `(R_g, W_g)` and `E[W(R - b*)] = 0` by the definition of `b*`, `E[W_g(R_g - b_g)^2] = E[W(R-b*)^2] + eps E(b_g - b*)^2`. QED
The same computation for any predictable trajectory-level baseline (E1 Thm 2.3) gives
`G TrCov = E[W_g (R_g - b_g)^2] - |mu|^2 + (G-1) E|m|^2`. The coupling `(G-1)E|m|^2 >= 0` is the **only** part of the gradient
MSE that is not forward-computable. *Test:* `test_e5_forward_energy_and_forward_risk_identity` (exact, `< 1e-11`).

**Theorem E5.3 (exact risk of EWS).** For `F_{-q}`-measurable `(lam, t)`:

    G E[|ghat_q - mu_q|^2 | F_{-q}] = r_q(LOO) - 2 lam N1_q(t) + lam^2 Q_q(t),
    N1_q(t) = eps sigma^2/(G-1) + Cov(R,W)(t - p) + |mu|^2/(G-1),
    Q_q(t)  = eps [ (t - p)^2 + sigma^2/(G-1) ] + |mu|^2/(G-1),
    r_q(LOO) = V* + eps (p - b*)^2 + (eps sigma^2 + |mu|^2)/(G-1).

Aggregate: `B^2 G E|ghat - mubar|^2 = sum_q E[...] + G sum_{q != q'} Cov(ghat_q, ghat_q')`. The covariance is given by
E1 Thm 3.3. It vanishes for disjoint parameter blocks or one-directional (half-ring) cross-fitting. With shared parameters and
leave-one-context-out cross-fitting it is `O(1/(BG))` relative and of either sign (E1 GAP-2). All tables use disjoint blocks.
*Proof.* E1 Thm 3.1 with `a = lam t`, `c = 1 - lam`, writing `a + c p - b* = (p - b*) + lam (t - p)` and collecting powers of `lam`. QED

**Theorem E5.4 (estimating equations; conservativeness).** For fixed `t`, put
`X_q(t) = sum_g W_g (R_g - LOO_g)(t - LOO_g) = t al_q - be_q` and `Y_q(t) = sum_g W_g (t - LOO_g)^2 = t^2 s0 - 2t s2 + s3`. Then

    E X_q(t) = G N1'_q(t),   E Y_q(t) = G Q'_q(t),   N1' = N1 - |mu|^2/(G-1),  Q' = Q - |mu|^2/(G-1)      (exactly).

`sum_g W_g (R_g - b_g)^2 = sum_g W_g (R_g - LOO_g)^2 - 2 lam X_q + lam^2 Y_q` for `b = LOO + lam(t - LOO)`. So `Nsum/Qsum` is
the exact least-squares minimiser of the unbiased forward-risk estimate on the segment LOO → `t`. It is a weighted regression
through the origin of `R - LOO` on `t - LOO`, with weights `W`.
*Conservativeness.* Let `lam' = N1'/Q'` and `lam_grad = N1/Q` (sums over contexts), and `m = sum |mu|^2/(G-1) >= 0`. If
`lam' <= 1`, then `lam' <= lam_grad <= 1` (mediant). If `lam' > 1`, then `1 < lam_grad < lam'`. Hence `clip(lam', 0, 1)` always lies between
LOO and the clipped gradient oracle. It is therefore never worse than LOO at the population level (Thm 3.4: any `lam in [0, 2 lam_grad]` wins).
The gap is `lam' - lam_grad = -m (1 - lam')/Q`.
*Proof.* `(W_g, R_g)` is independent of `LOO_g`, `E LOO = p`, `E LOO^2 = p^2 + sigma^2/(G-1)`, `E[WR] = eps b*`. QED
*Test:* `test_e5_estimating_equations_are_exactly_unbiased` (`G in {2,3,4}`, two reward tables, four `t`, four `lam`).

**Proposition E5.10 (exact risk with per-sample coefficients).** For v2 the baseline `b_g = f(tau_{q,-g})` is a nonlinear
leave-one-out statistic. E1 Thm 2.3 gives `G E[|ghat_q - mu_q|^2 | F_{-q}] = V* + eps E(b_g - b*)^2 + (G-1) E|m|^2`, with
`m = E[b_g S_{g'} | tau_{-{g,g'}}, F_{-q}]`. In the two-point (root-stop / u2) world, `W` is a function of `R`, so `b_g = f(K_{-g})`
with `K_{-g}` the number of successes among the other `G - 1` samples. Since `E[h(R) S] = (h(1) - h(0)) mu` there, this becomes

    G E[|ghat_q - mu_q|^2 | F_{-q}] = V* + eps E_{K~Bin(G-1,p)} (f(K) - b*)^2 + (G-1) |mu|^2 E_{K'~Bin(G-2,p)} (f(K'+1) - f(K'))^2 .

All v2 numbers below use this formula, exact given the other contexts.
*Test:* `test_e5_two_point_risk_formula_for_per_sample_coefficients` (full enumeration of `G`-tuples of the root-stop model,
`G in {3,4}`, three fallback patterns, `< 1e-11`).

### 3. Population geometry and the exceptional set

Contexts are i.i.d. `x ~ D` (or fixed with weights). `rho(a,c) = E_x r_x(a,c)`. `E_eps[f] = E[eps f]/E[eps]`.
`t* = E_eps[b*]` (pooled energy-weighted mean). `pbar_eps = E_eps[p]`.

**Proposition E5.5.**
(a) For every `c`, the minimising intercept is `a(c) = t* - c pbar_eps`. In particular `t*` is the oracle **constant** baseline:
the pooled energy-weighted mean of E1 §3.8 is optimal in the `c = 0` family, not just good.
(b) The `(a,c)` oracle `w*` (E1 Thm 3.5) lies on the EWS segment `{(lam t*, 1 - lam)}` iff `c* (t* - pbar_eps) = 0`.
Since `t* - pbar_eps = -E[eps (p - b*)]/E[eps]`, this holds whenever condition (I) of E1 Thm 3.5 holds. That includes always
without endogeneity and every symmetric A/B mixture. It also holds whenever `c* = 0`.
(c) On the segment through `t*`:

    lam'_u(t*) = N1'(t*)/Q'(t*) = 1 - Cov_eps(b*, p) / [ E_eps (t* - p)^2 + E_eps sigma^2/(G-1) ] .

Hence (i) without endogeneity (`b* = p`), `lam'_u = (E_eps sigma^2/(G-1)) / (Var_eps p + E_eps sigma^2/(G-1)) in (0, 1]`. This is the
energy-weighted James–Stein factor, and the segment is **never** exceptional. (ii) The pooled energy-weighted mean is optimal on the segment iff
`Cov_eps(b*, p) <= 0`. (iii) LOO is optimal on the segment (`N1' <= 0`) iff
`Cov_eps(b*, p) >= E_eps(t* - p)^2 + E_eps sigma^2/(G-1)`. By Cauchy–Schwarz this requires `Var_eps(b*) > Var_eps(p)`: the
per-context oracle baselines must be more dispersed than the success rates. The E1 exceptional configuration has `N1' < 0` at
`G = 8` and `N1' > 0` at `G = 4`.
*Proof.* (a) `d rho/da = 2 E[eps (a + c p - b*)] = 0`. (b) Segment points have `a = (1-c) t*`, which equals `a(c)` iff `c (t* - pbar_eps) = 0`,
and `w* = (a(c*), c*)`. (c) `N1' - Q' = E[eps]·E_eps[(b* - p)(t* - p) - (t* - p)^2] = E[eps]·E_eps[(b* - t*)(t* - p)] = -E[eps] Cov_eps(b*, p)`,
because `E_eps[b* - t*] = 0`. QED
*Test:* `test_e5_exceptional_set_of_the_energy_weighted_path` (identities to `1e-13`, on-segment criterion, population EWS risk
equal to `rho(w*)` on the symmetric priors).

**Table 4 — large-B population limits** (risk / LOO, contexts in the prior proportions, `B -> infinity`):

| instance | G | `t*` | `lam_u` | EWS oracle | forward-only EWS oracle (`|mu|` dropped) | `(a,c)` oracle `w*` | plain-mean `lam_grad` |
|---|---|---|---|---|---|---|---|
| A p=.5 | 4/8/16 | .1667 | 1.000 | .200/.259/.294 | same | same (`c* = 0`) | .600/.778/.882 |
| A (.3,.5,.7) | 4/8/16 | .1544 | 1.01 | .216/.269/.298 | same | same (`c*` = -.02/-.03/-.05) | .635/.787/.869 |
| A (.05,.5,.95) | 4/8/16 | .0935 | .94/.92/.91 | .251/.300/.325 | same | .250/.298/.323 | .826/.913/.947 |
| A (.6,.8,.95,.95) | 4/8/16 | .1111 | 1.01 | .050/.055/.057 | same | .049/.053/.055 | .965/1.000/1.000 |
| A (.5,.7,.9) | 4/8/16 | .1359 | 1.02 | .095/.110/.118 | same | .094/.109/.115 | .853/.962/.996 |
| exceptional A/B, f=2 | 4/8/16 | .5 | .43/0/-.44 | .892/1/1 | .895/1/1 | .892/1/**.933** (`c* = 1.44 > 1`) | .892/1/1 |
| A(.5)+B(.5) | 4/8/16 | .5 | 1.000 | .600/.778/.882 | same | same | same |
| no endogeneity 10:1:1 | 4/8/16 | .5 | .50/.30/.17 | .708/.888/.964 | .724/.898/.968 | same as EWS oracle | same as EWS oracle |

The segment through `t*` loses at most 0.003 of the LOO risk against the full `(a,c)` oracle, except where `c* > 1`, which
amplifies LOO and lies outside the clip. Dropping `|mu|^2` costs at most 0.016.

### 4. Finite-sample guarantee

**Theorem E5.6 (fast-rate oracle inequality, fixed target).** Assume contexts i.i.d. `~ D`, fixed `G`, `R in [0,1]`,
`0 <= W <= Wbar`, disjoint parameter blocks (or per-context risk), and a fixed `t in [0,1]`. Context `q` uses
`lamhat_q = clip(sum_{q' in N_q} X_{q'} / sum_{q' in N_q} Y_{q'}, 0, 1)` over any `n` contexts `N_q` not containing `q`. Put
`mu_X = G N1'bar`, `mu_Y = G Q'bar > 0`, `lam' = mu_X/mu_Y`, `Z = X - lam' Y`, `sigma_Z^2 = Var Z`, and
`rho(lam) = E_x r_x(lam t, 1 - lam) = rho(0) - 2 lam Nbar + lam^2 Qbar`, `lam_u = Nbar/Qbar`, `lam_o = clip(lam_u)`,
`delta = lam' - lam_u = -(mbar/Qbar)(1 - lam')`, `Dmax = max(rho(0), rho(1)) - rho(lam_o)`. Then

    0 <= E rho(lamhat_q) - rho(lam_o) <= kappa Qbar ( 2 sigma_Z/(sqrt(n) mu_Y) + |delta| )^2 + Dmax exp(-n mu_Y^2/(8 E Y^2)),

with `kappa = 1` if `lam_u in [0,1]` and 2 otherwise, and `G E|ghat_q - mu_q|^2 = E rho(lamhat_q)` exactly. When `|mu|^2 = 0`
(`delta = 0`), the excess is `<= 4 kappa Qbar sigma_Z^2/(n mu_Y^2)` plus an exponentially small term: an `O(1/n)` fast rate. Since `0 <= Y <= G Wbar`,
the tail is at most `Dmax exp(-n mu_Y/(8 G Wbar))`.
*Proof.* (i) `lamhat_q` is a function of the contexts in `N_q`, which are independent of `(x_q, tau_q)`, so
`E r_{x_q}(lamhat_q) = E rho(lamhat_q)` (Thm E5.3).
(ii) Deterministic step: `rho(lam) = rho(lam_u) + Qbar (lam - lam_u)^2`. If `lam_u in [0,1]`, clipping is 1-Lipschitz with fixed point `lam_u`.
If `lam_u > 1`, then `rho(clip x) - rho(1) = Qbar (1 - lam)(2 lam_u - 1 - lam) <= 2 Qbar (x - lam_u)^2` for `lam = clip x < 1`, and the case `lam_u < 0` is symmetric.
So `rho(clip x) - rho(lam_o) <= kappa Qbar (x - lam_u)^2`.
(iii) On `E = {Ybar >= mu_Y/2}`: `|x - lam'| = |Zbar|/Ybar <= 2|Zbar|/mu_Y` with `E Zbar^2 = sigma_Z^2/n`. By Minkowski,
`E[(x - lam_u)^2 1_E]^{1/2} <= 2 sigma_Z/(sqrt n mu_Y) + |delta|`.
(iv) Maurer's inequality for non-negative variables, `P(Ybar <= mu_Y - s) <= exp(-n s^2/(2 E Y^2))` with `s = mu_Y/2`. On `E^c` the excess is at most `Dmax`. QED

**Corollary E5.7 (guard).** With the CI guard (`lam := 0` unless `Xbar > z s_X/sqrt n`), the following holds exactly:
`E rho(lam^g) = E rho(lamhat) + E[1_fail (rho(0) - rho(lamhat))]`, which is at most `E rho(lamhat) + P(fail)(rho(0) - rho(lam_o))`. Since `s_X <= X_inf sqrt(n/(n-1))`
with `X_inf = G Wbar`, `P(fail) <= exp(-n s^2/(2 sigma_X^2 + 4 X_inf s/3))` with `s = mu_X - z X_inf/sqrt(n-1) > 0` (Bernstein; loose).
Asymptotically `P(fail) -> Phi(z - sqrt(n) mu_X/sigma_X)`. On the segment exceptional set (`mu_X <= 0`), the rule passes with probability
at most about `Phi(-z) = 5 %`, and returns LOO otherwise.

**Corollary E5.8 (data-driven target).** For any `F_{-q}`-measurable `that in [0,1]`, in particular `T_{-q}`:
`sup_{t in [0,1]} |Xbar(t) - mu_X(t)| <= |albar - al*| + |bebar - be*|` and `sup_t |Ybar(t) - mu_Y(t)| <= |s0bar - s0*| + 2|s2bar - s2*| + |s3bar - s3*|`,
because both are polynomials in `t` with averaged coefficients. Hence the bound of Thm E5.6 holds against the comparator
`rho_that(lam_o(that))`, with the following replacements:
- `sigma_Z` by `sigma_U = sigma_al + sigma_be + Lambda (sigma_s0 + 2 sigma_s2 + sigma_s3)`, where `Lambda = max_t |lam'(t)|`;
- `mu_Y` by `min_t mu_Y(t) >= G E[eps sigma^2]/(G-1)`;
- `Qbar` and `|delta|` by their maxima over `t`;
- the tail by a Hoeffding tail in `n (min_t mu_Y)^2/(G Wbar)^2`.

The rate is again `O(1/n)` plus the `|mu|^2` floor. Comparison with the best fixed `(t, lam)` adds `rho_t*(lam_o(t*)) - min rho`, which is zero
whenever Prop E5.5(b) holds.

**Table 3 — rate check** (i.i.d. contexts; fixed-target rows exact for `n <= 4` in the test, Rao–Blackwellised MC with
`M = 40000` here; "floor" = `rho(clip lam') - rho(lam_o)` from dropping `|mu|^2`):

| prior (G, fixed t) | n | excess | n·(excess − floor) | Thm E5.6 bound | data-driven t: risk/LOO | guarded, data-driven: risk/LOO (P fallback) |
|---|---|---|---|---|---|---|
| A(.5) (4, .16) | 3 / 15 / 63 / 255 | .0074 / .0012 / .00030 / .00008 | .022 / .018 / .019 / .021 | .236 / .073 / .0030 / .0006 | .248 / .207 / .202 / .200 | .355 (.16) / .207 / .202 / .200 |
| A(.3)/A(.8) (4, .12) | 3 / 15 / 63 / 255 | .0127 / .0012 / .00024 / .00005 | .038 / .017 / .015 / .014 | .256 / .096 / .0064 / .0008 | .284 / .225 / .218 / .217 | .569 (.43) / .225 / .218 / .217 |
| exceptional A/B f=2 (4, .5) | 3 / 15 / 63 / 255 | .032 / .012 / .0034 / .0016 | .093 / .170 / .146 / .137 | .294 / .087 / .020 / .0066 | 1.254 / .950 / .903 / .896 | 1.191 (.56) / .961 (.16) / .903 / .896 |
| no-endog .6/.2/.2 (3, .5) | 3 / 15 / 63 / 255 | .029 / .012 / .0050 / .0021 | .083 / .166 / .244 / .256 | .511 / .141 / .030 / .0098 | .762 / .635 / .590 / .576 | .838 (.45) / .635 / .590 / .576 |

Reading: `n·(excess − floor)` settles to a constant (the `1/n` rate). The bound holds everywhere and is loose by a factor of 6–27 at
`n = 63`. The data-driven target needs about `n >= 15` before it beats LOO on the exceptional prior.
*Test:* `test_e5_fast_rate_oracle_inequality_holds_exactly` (exact enumeration, four priors, `n in {2,3,4}`). It checks the bound,
`mu_X = G N1'bar`, `mu_Y = G Q'bar`, conservativeness, and the exact guard decomposition of Cor E5.7.

### 5. Energy heterogeneity: why context-level rules fail, and the v2 fix

**Proposition E5.11 (impossibility for context-level cross-fitting).** Assume disjoint parameter blocks (or per-context risk).
Let a rule give context `q` an affine baseline `a_q + c_q LOO` whose `(a_q, c_q)` is `F_{-q}`-measurable. Let all rules' coefficients
lie in a bounded set. If `P((a_q, c_q) != (0, 1)) > 0`, then for every fixed configuration of the other contexts there is a context
law for `q` with constant reward (`R = 0` or `R = 1` a.s.) and score energy `eps_q` such that

    Risk(rule) - Risk(LOO) >= kappa eps_q - C,      kappa > 0 and C < infinity independent of eps_q.

So the rule loses to LOO by an arbitrarily large factor.
*Proof.* For `R = r` constant, `p = b* = r`, `sigma^2 = 0`, `mu = 0` and `V* = 0`, so `r_q(a, c) = eps_q (a + c r - r)^2` while `r_q(LOO) = 0`.
If `P(a_q != 0) > 0`, take `r = 0` and `kappa = E[a_q^2]`. Otherwise take `r = 1` and `kappa = E[(c_q - 1)^2] > 0`. The law of `(a_q, c_q)` is
fixed by the other contexts and does not depend on `eps_q` (Thm E5.3). Every other context `q'` has bounded coefficients, so
`r_{q'}(a, c) - r_{q'}(LOO)` is bounded by a constant of context `q'` alone, even though its coefficients now depend on context `q`. QED
This covers EWS v1, Zeng et al. (2511.03710), the James–Stein rule of E1 and every Table 2 rule except LOO. Exact instance (63 type-A
`p = .5` contexts plus one always-failing context with `|S|^2 = L/2`, RB-MC, `test_e5_context_level_impossibility_and_v2_single_outlier_bound`):

| L | v1 / LOO (G = 4, 8) | Zeng plug-in / LOO (G = 4, 8) | **v2 / LOO** (G = 4, 8) |
|---|---|---|---|
| 64 | 0.251, 0.322 | 0.799, 0.959 | 0.207, 0.264 |
| 512 | 0.576, 0.735 | 1.493, 1.869 | 0.223, 0.275 |
| 2048 | 1.641, 2.118 | 3.869, 4.992 | 0.230, 0.279 |
| 8192 | 5.876, 7.637 | 13.38, 17.48 | 0.232, 0.280 |

No guard computed from the other contexts can help: (a_q, c_q) does not depend on context `q`'s law at all. Three such guards
were tried and failed:
- the CI guard;
- a per-context Kish effective number of contexts, `(sum s0)^2 / sum s0^2 >= 32`. This made things worse (1.21x LOO), because the
  atypical context's own effective n looks large;
- a leave-two-out cross-validated gain test (`O(B^2)`): 1.17x LOO at `B = 16`.

**v2 fix.** By E1 Thm 1, a baseline may depend on the other samples of the *same* context. That is the only information that can reveal
an outlier context. v2 drops the shrinkage for sample `g` when `wloo_g > R_OUT wbar_q`.

**Proposition E5.12 (v2 single-context bound).** For any context `q` (any law with `R in [0,1]`) and any `F_{-q}`, let
`P_q = P(wloo_g <= R_OUT wbar_q | F_{-q})` be the probability that the fallback does not fire. Then

    G ( E[|ghat_q^{v2} - mu_q|^2 | F_{-q}] - E[|ghat_q^{LOO} - mu_q|^2] ) <= eps_q P_q + 2 |mu_q| sqrt((G-1) R_OUT wbar_q P_q) + (G-1)^2 R_OUT wbar_q P_q .

*Proof.* E1 Thm 2.1 for the trajectory-level predictable baselines `b^{v2}` and `LOO` gives
`G TrCov = V* + eps (1/G) sum_g E(b_g - b*)^2 + (1/G) sum_{g != g'} E[m_{g<-g'} . m_{g'<-g}]`.
Let `A_g = {wloo_g <= R_OUT wbar_q}`. Then `b_g - LOO_g = lam_q 1_{A_g} (t_q - LOO_g)`, with `|.| <= 1`.
- Diagonal term: `(b_g - b*)^2 - (LOO_g - b*)^2` vanishes off `A_g` and is at most 1 on it, so its contribution is at most `eps_q P_q`.
- Coupling: `m_{g<-g'} = mu/(G-1) + d_{g<-g'}` with `d = E[(b_g - LOO_g) S_{g'} | tau_{-{g,g'}}]`. By conditional Cauchy–Schwarz,
  `|d|^2 <= P(A_g | .) E[1_{A_g} W_{g'} | .]`. On `A_g`, `W_{g'} <= (G-1) wloo_g <= (G-1) R_OUT wbar_q`, so `E|d|^2 <= (G-1) R_OUT wbar_q P_q`.
  Expanding `E[m m'] - |mu|^2/(G-1)^2 <= 2 (|mu|/(G-1)) sqrt(E|d|^2) + E|d|^2` and summing over the `G(G-1)` ordered pairs gives the remaining two terms. QED

Consequences:
- (i) A context with typical energy can cost at most `O(G^2 R_OUT wbar)`: a constant multiple of one ordinary context's energy, which cannot
  dominate the aggregate.
- (ii) For an outlier with `W = eps_q U`, where `U` has the small-ball property `P(U <= x) <= (x/x0)^a`,
  `P_q <= ((G-1) R_OUT wbar/(eps_q x0))^{a(G-1)}`. So the excess tends to 0 as `eps_q -> infinity` whenever `a(G-1) > 1`. This is the opposite of the
  linear growth in Prop E5.11.
- (iii) For a constant-energy outlier with `eps_q > R_OUT wbar_q`, `P_q = 0` and v2 is exactly LOO in that context.

The bound ignores whether shrinkage helps, so it is loose (test: it holds for every draw, five context types, `G in {3,4,8}`).
It bounds the damage per context. It does not prove aggregate no-regression (GAP-E5-1).

**Table 5 — rare high-energy contexts** (`n` short contexts `u2(L=1, p=1/2)` plus one long context each with `p = 1/8` and `p = 7/8`, energy
`L/2`, i.e. `L` times the short energy; no endogeneity; RB-MC `M = 2000`, relative SE `<= 0.015`):

| instance | G | Zeng plug-in | `lam_grad` (oracle) | pooled EW | v1 | v2 | **v2.1** |
|---|---|---|---|---|---|---|---|
| 30 short + 2 long (L=4) | 4 | 0.432 | 0.296 | 0.371 | 1.000 | 0.388 | **0.439** |
| 30 short + 2 long (L=4) | 8 | 0.585 | 0.517 | 0.725 | 1.000 | 0.682 | **0.719** |
| 30 short + 2 long (L=4) | 16 | 0.770 | 0.731 | 1.195 | 1.000 | 0.926 | **0.925** |
| 62 short + 2 long (L=4) | 4 | 0.347 | 0.165 | 0.185 | 0.202 | 0.202 | **0.232** |
| 62 short + 2 long (L=4) | 8 | 0.444 | 0.323 | 0.388 | 0.405 | 0.405 | **0.490** |
| 62 short + 2 long (L=4) | 16 | 0.590 | 0.529 | 0.709 | 0.669 | 0.669 | **0.664** |
| 126 short + 2 long (L=4) | 4 | 0.300 | 0.087 | 0.092 | 0.101 | 0.101 | **0.117** |
| 126 short + 2 long (L=4) | 8 | 0.356 | 0.184 | 0.202 | 0.218 | 0.218 | **0.292** |
| 126 short + 2 long (L=4) | 16 | 0.450 | 0.335 | 0.395 | 0.413 | 0.413 | **0.408** |
| 30 short + 2 long (L=8) | 4 | 0.534 | 0.465 | 0.698 | 1.000 | 0.450 | **0.564** |
| 30 short + 2 long (L=8) | 8 | 0.730 | 0.706 | 1.232 | 1.000 | 0.672 | **0.721** |
| 30 short + 2 long (L=8) | 16 | 0.917 | 0.872 | 1.793 | 1.000 | 0.855 | **0.855** |
| 62 short + 2 long (L=8) | 4 | 0.413 | 0.287 | 0.360 | 0.375 | 0.262 | **0.312** |
| 62 short + 2 long (L=8) | 8 | 0.560 | 0.508 | 0.707 | 0.665 | 0.458 | **0.539** |
| 62 short + 2 long (L=8) | 16 | 0.745 | 0.725 | 1.164 | 0.905 | 0.693 | **0.693** |
| 126 short + 2 long (L=8) | 4 | 0.338 | 0.162 | 0.183 | 0.198 | 0.135 | **0.164** |
| 126 short + 2 long (L=8) | 8 | 0.432 | 0.322 | 0.386 | 0.402 | 0.266 | **0.352** |
| 126 short + 2 long (L=8) | 16 | 0.574 | 0.528 | 0.703 | 0.663 | 0.474 | **0.476** |
| 30 short + 2 long (L=32) | 4 | 0.794 | 0.778 | 1.977 | 1.000 | 0.797 | **0.919** |
| 30 short + 2 long (L=32) | 8 | 0.996 | 0.923 | 2.770 | 1.000 | 0.916 | **0.928** |
| 30 short + 2 long (L=32) | 16 | 1.112 | 0.977 | 3.313 | 1.000 | 0.975 | **0.975** |
| 62 short + 2 long (L=32) | 4 | 0.644 | 0.628 | 1.199 | 0.941 | 0.634 | **0.811** |
| 62 short + 2 long (L=32) | 8 | 0.862 | 0.838 | 1.883 | 1.191 | 0.821 | **0.844** |
| 62 short + 2 long (L=32) | 16 | 1.032 | 0.942 | 2.459 | 1.144 | 0.937 | **0.937** |
| 126 short + 2 long (L=32) | 4 | 0.504 | 0.447 | 0.668 | 0.625 | 0.438 | **0.492** |
| 126 short + 2 long (L=32) | 8 | 0.698 | 0.691 | 1.185 | 0.930 | 0.661 | **0.697** |
| 126 short + 2 long (L=32) | 16 | 0.896 | 0.864 | 1.729 | 1.049 | 0.851 | **0.851** |
| 30 short + 2 long (L=128) | 4 | 0.973 | 0.908 | 3.554 | 1.000 | 0.997 | **0.998** |
| 30 short + 2 long (L=128) | 8 | 1.123 | 0.975 | 4.341 | 1.000 | 0.995 | **0.996** |
| 30 short + 2 long (L=128) | 16 | 1.182 | 0.994 | 4.777 | 1.000 | 0.997 | **0.997** |
| 62 short + 2 long (L=128) | 4 | 0.888 | 0.857 | 2.774 | 1.071 | 0.954 | **0.981** |
| 62 short + 2 long (L=128) | 8 | 1.073 | 0.957 | 3.577 | 1.282 | 0.966 | **0.970** |
| 62 short + 2 long (L=128) | 16 | 1.170 | 0.988 | 4.081 | 1.200 | 0.990 | **0.990** |
| 126 short + 2 long (L=128) | 4 | 0.769 | 0.764 | 1.918 | 1.239 | 0.787 | **0.906** |
| 126 short + 2 long (L=128) | 8 | 0.983 | 0.917 | 2.696 | 1.432 | 0.911 | **0.919** |
| 126 short + 2 long (L=128) | 16 | 1.123 | 0.975 | 3.244 | 1.214 | 0.974 | **0.974** |

v1 loses at `B = 64` (1.19x at `L = 32`, 1.28x at `L = 128`) and at `B = 128` (1.42x). Zeng's plug-in loses in 6 rows (up to 1.18x).
v2 is `<= 0.997` and v2.1 `<= 0.998` in every row.

**Threshold sweep** (186 configurations: Table 2 instances at `B in {16, 32, 64}`, short+long at `L in {3, 4, 6, 8, 16}` with
`(14,1,1)`, `(30,1,1)`, `(62,1,1)`, `(60,2,2)`, and type-A/B mixtures with rare long contexts; RB-MC `M = 500`):

| `R_OUT` \ `N_MIN_OTHER + 1` | 16 | 32 | 64 |
|---|---|---|---|
| 3 | worst 1.064 (mean 0.463) | worst 1.0001 (mean 0.548) | worst 1.000 (mean 0.714) |
| **4** | worst 1.109 (mean 0.475) | **worst 1.0001 (mean 0.556)** | worst 1.000 (mean 0.719) |
| 6 | worst 1.266 (mean 0.503) | worst 1.025 (mean 0.569) | worst 1.000 (mean 0.726) |
| v1 (no fallback) | – | – | worst 1.062 (mean 0.733) |

`R_OUT = 4` with `B >= 32` was chosen as the default. `R_OUT = 3` is equally safe and slightly better on average, but
gives up more of the gain on high-p type-A contexts (0.078 vs 0.058 on `A(.6,.8,.95,.95)`, `B = 32`, `G = 4`). The 1.0001 is the CI
guard passing occasionally in the exceptional set.

**§5b. Reward outliers: `cx3`'s counterexample to v2, a failed fix (v3), and v2.1.**

*Counterexample* (`cx3`; `kills/KILL-E5-crossfit-plugin-dominance.md`; energy-outlier precursor `kills/KILL-E5-context-level-crossfit-outlier.md`; independent re-implementation
`scratch/coord-3/wave3/cx/k1_v2_indep.py`; confirmed with `_e5_aggregate`). Take `B - 1` near-solved contexts without endogeneity
(`u2(L=6, depth 6, 63)`: `p = 63/64`, `W = 3`) plus **one** always-failing context of the same energy. The energy gate cannot fire.
- v2/LOO = 1.39 / 2.20 / 2.71 at `B = 32` and 1.44 / 1.77 / 1.86 at `B = 64` (`G = 4 / 8 / 16`).
- With the dead context at 3.99x energy, still below `R_OUT`, v2/LOO is up to 7.85.

Mechanism: Prop E5.11 with a *reward* outlier.
- The dead context receives `lam ~ 1` and `t ~ 0.98` from its homogeneous neighbours. That adds pure noise, `eps_d E[lam^2 t^2]`.
- The total gain available elsewhere, `sum (eps sigma^2 + |mu|^2)/(G-1)`, is tiny for near-solved contexts.
- Typical energy therefore suffices. The only LOO-measurable symptom is that the dead context's peers all agree, and on a value (0) that its neighbours' peers never all take.

*Failed fix (v3).* Fit the coefficient separately for every LOO stratum `K_{-g}`.
- This makes the baseline the projection onto `[LOO, t]` of the energy-weighted mean reward of other-context samples with the same LOO value: a nonparametric empirical-Bayes regression.
- It is exactly unbiased (enumeration test) and fixes `cx3`'s family: 0.77–0.99.
- It fails elsewhere: A(.5) at `G = 16`, `B = 32` gives 1.04x LOO, versus 0.30 for v2; 62 short + 2 long at `L = 4`, `G = 16` gives 1.37x; the exceptional configuration gives 1.07x.
- Cause: at `G = 16` most strata are sparse, so the CI guard switches per stratum, and `f(K)` jumps between `LOO` and `t`. The coupling term
  `(G-1)|mu|^2 E(f(K'+1) - f(K'))^2` of Prop E5.10, which the forward risk estimate does not see, then dominates.

*v2.1 (refuted as no-regression in §5c; superseded by v2.2 as the opt-in).* Stratify only the two extreme strata (all peers equal, value below or above 1/2). Use their coefficient only to *cap* the v2
coefficient (§1 step 5b). Consequences:
- v2.1 never shrinks more than v2.
- Interior samples are untouched, so there are no interior jumps.
- A constant context whose all-equal stratum has no support among the other contexts gets plain LOO.
- It is exactly unbiased (`test_e5_v21_all_equal_peer_gate_unbiased_consistent_and_fixes_cx3`: enumeration at `G = 2`, where every sample is gated).

**Table 6 — constant-reward contexts of typical energy** (risk / LOO; RB-MC `M = 2000`, or 1000 for `B = 128`):

| instance | G | Zeng plug-in | `lam_grad` (oracle) | pooled EW | v1 | v2 | **v2.1** |
|---|---|---|---|---|---|---|---|
| near p=63/64 + 1 dead (energy x1.0), B=32 | 4 | 1.282 | 0.965 | 2.336 | 1.000 | 1.391 | **0.971** |
| near p=63/64 + 1 dead (energy x1.0), B=32 | 8 | 1.422 | 0.992 | 2.733 | 1.000 | 2.196 | **0.986** |
| near p=63/64 + 1 dead (energy x1.0), B=32 | 16 | 1.482 | 0.998 | 2.932 | 1.000 | 2.712 | **0.996** |
| near p=63/64 + 1 dead (energy x1.0), B=64 | 4 | 1.114 | 0.936 | 1.515 | 1.442 | 1.442 | **0.911** |
| near p=63/64 + 1 dead (energy x1.0), B=64 | 8 | 1.197 | 0.984 | 1.773 | 1.770 | 1.770 | **0.971** |
| near p=63/64 + 1 dead (energy x1.0), B=64 | 16 | 1.233 | 0.996 | 1.902 | 1.863 | 1.863 | **0.992** |
| near p=63/64 + 1 dead (energy x1.0), B=128 | 4 | 0.987 | 0.897 | 1.124 | 1.195 | 1.195 | **0.844** |
| near p=63/64 + 1 dead (energy x1.0), B=128 | 8 | 1.071 | 0.971 | 1.315 | 1.358 | 1.358 | **0.950** |
| near p=63/64 + 1 dead (energy x1.0), B=128 | 16 | 1.106 | 0.992 | 1.411 | 1.426 | 1.426 | **0.986** |
| near p=63/64 + 4 dead (energy x1.0), B=64 | 4 | 0.990 | 0.980 | 3.819 | 1.002 | 1.002 | **0.970** |
| near p=63/64 + 4 dead (energy x1.0), B=64 | 8 | 0.998 | 0.996 | 4.472 | 1.000 | 1.000 | **0.992** |
| near p=63/64 + 4 dead (energy x1.0), B=64 | 16 | 1.000 | 0.999 | 4.800 | 1.000 | 1.000 | **0.998** |
| near p=63/64 + 1 dead (energy x3.99), B=32 | 4 | 2.252 | 0.990 | 7.536 | 1.000 | 2.666 | **0.990** |
| near p=63/64 + 1 dead (energy x3.99), B=32 | 8 | 2.721 | 0.998 | 8.824 | 1.000 | 5.822 | **0.996** |
| near p=63/64 + 1 dead (energy x3.99), B=32 | 16 | 2.934 | 0.999 | 9.472 | 1.000 | 7.847 | **0.999** |
| near p=63/64 + 1 dead (energy x3.99), B=64 | 4 | 1.668 | 0.980 | 3.938 | 3.086 | 3.086 | **0.968** |
| near p=63/64 + 1 dead (energy x3.99), B=64 | 8 | 1.857 | 0.996 | 4.610 | 4.182 | 4.182 | **0.991** |
| near p=63/64 + 1 dead (energy x3.99), B=64 | 16 | 1.948 | 0.999 | 4.949 | 4.471 | 4.471 | **0.998** |
| near p=63/64 + 1 dead (energy x3.99), B=128 | 4 | 1.268 | 0.963 | 2.287 | 2.334 | 2.334 | **0.933** |
| near p=63/64 + 1 dead (energy x3.99), B=128 | 8 | 1.399 | 0.991 | 2.678 | 2.613 | 2.613 | **0.983** |
| near p=63/64 + 1 dead (energy x3.99), B=128 | 16 | 1.461 | 0.998 | 2.874 | 2.753 | 2.753 | **0.996** |
| near p=63/64 + 4 dead (energy x3.99), B=64 | 4 | 1.039 | 0.995 | 11.711 | 1.001 | 1.001 | **0.991** |
| near p=63/64 + 4 dead (energy x3.99), B=64 | 8 | 1.014 | 0.999 | 13.716 | 1.000 | 1.000 | **0.998** |
| near p=63/64 + 4 dead (energy x3.99), B=64 | 16 | 1.004 | 1.000 | 14.724 | 1.000 | 1.000 | **0.999** |
| near p=15/16 + 1 dead (energy x1.0), B=32 | 4 | 0.979 | 0.886 | 1.118 | 1.000 | 1.163 | **0.834** |
| near p=15/16 + 1 dead (energy x1.0), B=32 | 8 | 1.070 | 0.967 | 1.323 | 1.000 | 1.341 | **0.945** |
| near p=15/16 + 1 dead (energy x1.0), B=32 | 16 | 1.109 | 0.991 | 1.429 | 1.000 | 1.412 | **0.984** |
| near p=15/16 + 1 dead (energy x1.0), B=64 | 4 | 0.895 | 0.837 | 0.915 | 0.946 | 0.946 | **0.780** |
| near p=15/16 + 1 dead (energy x1.0), B=64 | 8 | 0.993 | 0.946 | 1.084 | 1.115 | 1.115 | **0.916** |
| near p=15/16 + 1 dead (energy x1.0), B=64 | 16 | 1.038 | 0.984 | 1.171 | 1.188 | 1.188 | **0.973** |
| near p=15/16 + 1 dead (energy x1.0), B=128 | 4 | 0.846 | 0.794 | 0.818 | 0.831 | 0.831 | **0.748** |
| near p=15/16 + 1 dead (energy x1.0), B=128 | 8 | 0.949 | 0.921 | 0.970 | 0.990 | 0.990 | **0.889** |
| near p=15/16 + 1 dead (energy x1.0), B=128 | 16 | 0.998 | 0.974 | 1.048 | 1.067 | 1.067 | **0.958** |
| near p=15/16 + 4 dead (energy x1.0), B=64 | 4 | 0.946 | 0.926 | 1.478 | 0.954 | 0.954 | **0.882** |
| near p=15/16 + 4 dead (energy x1.0), B=64 | 8 | 0.987 | 0.981 | 1.752 | 0.991 | 0.991 | **0.967** |
| near p=15/16 + 4 dead (energy x1.0), B=64 | 16 | 0.997 | 0.995 | 1.893 | 0.998 | 0.998 | **0.991** |
| near p=15/16 + 1 dead (energy x3.99), B=32 | 4 | 1.260 | 0.958 | 2.389 | 1.000 | 2.247 | **0.927** |
| near p=15/16 + 1 dead (energy x3.99), B=32 | 8 | 1.403 | 0.990 | 2.831 | 1.000 | 2.563 | **0.981** |
| near p=15/16 + 1 dead (energy x3.99), B=32 | 16 | 1.474 | 0.998 | 3.059 | 1.000 | 2.704 | **0.995** |
| near p=15/16 + 1 dead (energy x3.99), B=64 | 4 | 1.034 | 0.925 | 1.507 | 1.551 | 1.551 | **0.878** |
| near p=15/16 + 1 dead (energy x3.99), B=64 | 8 | 1.157 | 0.981 | 1.787 | 1.760 | 1.760 | **0.965** |
| near p=15/16 + 1 dead (energy x3.99), B=64 | 16 | 1.215 | 0.995 | 1.931 | 1.849 | 1.849 | **0.991** |
| near p=15/16 + 1 dead (energy x3.99), B=128 | 4 | 0.915 | 0.882 | 1.102 | 1.162 | 1.162 | **0.822** |
| near p=15/16 + 1 dead (energy x3.99), B=128 | 8 | 1.030 | 0.966 | 1.308 | 1.344 | 1.344 | **0.942** |
| near p=15/16 + 1 dead (energy x3.99), B=128 | 16 | 1.086 | 0.991 | 1.413 | 1.418 | 1.418 | **0.983** |
| near p=15/16 + 4 dead (energy x3.99), B=64 | 4 | 1.033 | 0.976 | 3.406 | 0.987 | 0.987 | **0.956** |
| near p=15/16 + 4 dead (energy x3.99), B=64 | 8 | 1.028 | 0.994 | 4.042 | 0.997 | 0.997 | **0.989** |
| near p=15/16 + 4 dead (energy x3.99), B=64 | 16 | 1.012 | 0.999 | 4.368 | 0.999 | 0.999 | **0.997** |
| 90% near-solved + 10% near-dead + 1 dead, B=32 | 4 | 0.997 | 0.989 | 6.344 | 1.000 | 1.008 | **0.994** |
| 90% near-solved + 10% near-dead + 1 dead, B=32 | 8 | 0.999 | 0.998 | 7.428 | 1.000 | 1.000 | **1.000** |
| 90% near-solved + 10% near-dead + 1 dead, B=32 | 16 | 1.000 | 0.999 | 7.973 | 1.000 | 1.000 | **1.001** |
| near-dead + 1 solved, B=32 | 4 | 1.282 | 0.965 | 2.336 | 1.000 | 1.391 | **0.971** |
| near-dead + 1 solved, B=32 | 8 | 1.422 | 0.992 | 2.733 | 1.000 | 2.196 | **0.986** |
| near-dead + 1 solved, B=32 | 16 | 1.482 | 0.998 | 2.932 | 1.000 | 2.712 | **0.996** |
| 90% near-solved + 10% near-dead + 1 dead, B=64 | 4 | 0.991 | 0.987 | 5.480 | 0.996 | 0.996 | **0.986** |
| 90% near-solved + 10% near-dead + 1 dead, B=64 | 8 | 0.998 | 0.997 | 6.417 | 0.998 | 0.998 | **0.998** |
| 90% near-solved + 10% near-dead + 1 dead, B=64 | 16 | 1.000 | 0.999 | 6.888 | 1.000 | 1.000 | **1.000** |
| near-dead + 1 solved, B=64 | 4 | 1.114 | 0.936 | 1.515 | 1.442 | 1.442 | **0.911** |
| near-dead + 1 solved, B=64 | 8 | 1.197 | 0.984 | 1.773 | 1.770 | 1.770 | **0.971** |
| near-dead + 1 solved, B=64 | 16 | 1.233 | 0.996 | 1.902 | 1.863 | 1.863 | **0.992** |
| 63 A(.5) + 1 dead of length 64, B=64 | 4 | 0.803 | 0.793 | 0.256 | 0.252 | 0.207 | **0.216** |
| 63 A(.5) + 1 dead of length 64, B=64 | 8 | 0.962 | 0.927 | 0.331 | 0.322 | 0.264 | **0.301** |
| 63 A(.5) + 1 dead of length 64, B=64 | 16 | 1.058 | 0.976 | 0.376 | 0.364 | 0.297 | **0.298** |
| 63 A(.5) + 1 dead of length 2048, B=64 | 4 | 3.989 | 0.988 | 1.765 | 1.667 | 0.229 | **0.232** |
| 63 A(.5) + 1 dead of length 2048, B=64 | 8 | 5.060 | 0.997 | 2.263 | 2.138 | 0.279 | **0.312** |
| 63 A(.5) + 1 dead of length 2048, B=64 | 16 | 5.725 | 0.999 | 2.559 | 2.423 | 0.305 | **0.306** |

v2.1 is `<= 0.999` on every `cx3` instance. The only row above 1 is the 90 % near-solved / 10 % near-dead / 1 dead mixture at `B = 32`, `G = 16`:
1.0007 (three seeds at `M = 1500`: 1.00065). There the near-dead contexts populate the all-zero stratum, and the dead context inherits their
small positive coefficient. It costs relatively more than the tiny gain available elsewhere.
On the length-2048 dead context of Prop E5.11 the energy gate already protects v2 and v2.1 (0.23–0.31), while Zeng's plug-in reaches 5.7x.

*Status.* v2.1 is **refuted as a no-regression rule**: `cx3`'s nearly-dead context gives 1.51x (certified `>= 1.413x`; `kills/KILL-E5-crossfit-plugin-dominance.md`, K1d; §5c). The opt-in rule is therefore v2.2 (§5c). No exact dominance over constant LOO is possible for any shrinking rule (S-table row 13), and the kills confirm this structural lesson. The remaining question, a certified bound on the worst-case relative excess, is follow-up **E10**.

**§5c. A nearly-dead context breaks v2.1 (`cx3`, K1d), and the v2.2 peer-plausibility gate (the opt-in rule; final for this wave).**

*Counterexample* (`cx3`, `scratch/coord-3/wave3/cx/k1_v21_attack*.py`, run through the canonical `impl/e5` functions; section (E) of the kill
file `kills/KILL-E5-crossfit-plugin-dominance.md`, certified lower bound `>= 1.413x` at `p = 1/8`; confirmed with `_e5_aggregate`). Take `B - 1` contexts with `p = 63/64` and `W = 3` plus ONE context with `p` in `{1, 4, 8, 16}/64` and the same energy.
- v2.1/LOO = 1.17 / 1.45 / 1.52 / 1.39 at `G = 16`, `B = 64`; with 3.99x energy, up to 3.57.
- The peers of a nearly-dead sample are mixed with high probability (e.g. `1 - (7/8)^15 = 0.865`), so the all-equal gate never fires. Meanwhile
  `lam ~ 1`, fitted on near-solved contexts, moves `LOO ~ 0.1` toward `t ~ 0.98`.
- Even the fixed oracle coefficient gains less than 1 % in this world.

*v2.2 = v2.1 plus a peer-plausibility gate* (reference `_e5_ews22_baseline`; rule `ews22`). It applies only to samples with mixed peers:
shrink toward `t` only if
- the peers' energy-weighted mean `ew_g` lies on the `t` side of `LOO_g` (the context's own endogeneity points to `t`), or
- `|t - LOO_g| <= 2 sqrt(LOO_g (1 - LOO_g)/(G-1))` (`t` is within two binomial standard errors of the peers).

Both tests use only the peers and `t`, so the rule stays exactly unbiased (`test_e5_v22_peer_plausibility_gate`: enumeration at `G = 3`,
where mixed peers occur). The idea, from `cx3`: shrinking toward a target is safe either when the context itself shows the endogeneity that
makes the target right, or when the target is statistically indistinguishable from the context's own peers.

**Table 7 — nearly-dead context among near-solved ones** (risk / LOO, RB-MC `M = 400`, or 200 at `B = 128`):

| hard context (among `B-1` contexts with `p = 63/64`, `W = 3`) | B | G = 4: v2.1 / **v2.2** | G = 8: v2.1 / **v2.2** | G = 16: v2.1 / **v2.2** |
|---|---|---|---|---|
| p=1/64, energy 1x | 32 | 0.988 / **0.974** | 1.105 / **0.986** | 1.348 / **0.996** |
| p=1/64, energy 1x | 64 | 0.928 / **0.912** | 1.050 / **0.970** | 1.169 / **0.992** |
| p=1/64, energy 1x | 128 | 0.853 / **0.849** | 0.990 / **0.949** | 1.075 / **0.985** |
| p=1/64, energy 3.99x | 32 | 1.050 / **0.992** | 1.425 / **0.997** | 2.268 / **0.999** |
| p=1/64, energy 3.99x | 64 | 1.047 / **0.970** | 1.293 / **0.991** | 1.665 / **0.998** |
| p=1/64, energy 3.99x | 128 | 0.983 / **0.934** | 1.143 / **0.983** | 1.342 / **0.996** |
| p=4/64, energy 1x | 32 | 1.019 / **0.970** | 1.337 / **0.984** | 1.872 / **0.995** |
| p=4/64, energy 1x | 64 | 0.970 / **0.906** | 1.215 / **0.967** | 1.450 / **0.991** |
| p=4/64, energy 1x | 128 | 0.883 / **0.845** | 1.077 / **0.947** | 1.222 / **0.984** |
| p=4/64, energy 3.99x | 32 | 1.145 / **0.999** | 2.025 / **1.013** | 3.568 / **0.999** |
| p=4/64, energy 3.99x | 64 | 1.206 / **0.978** | 1.809 / **1.003** | 2.525 / **0.997** |
| p=4/64, energy 3.99x | 128 | 1.098 / **0.934** | 1.448 / **0.989** | 1.849 / **0.995** |
| p=8/64, energy 1x | 32 | 1.040 / **0.969** | 1.456 / **0.982** | 1.964 / **0.995** |
| p=8/64, energy 1x | 64 | 1.002 / **0.903** | 1.310 / **0.963** | 1.518 / **0.990** |
| p=8/64, energy 1x | 128 | 0.906 / **0.843** | 1.128 / **0.941** | 1.262 / **0.982** |
| p=8/64, energy 3.99x | 32 | 1.188 / **1.009** | 2.159 / **1.069** | 3.413 / **0.999** |
| p=8/64, energy 3.99x | 64 | 1.300 / **0.995** | 2.007 / **1.052** | 2.574 / **0.997** |
| p=8/64, energy 3.99x | 128 | 1.179 / **0.942** | 1.599 / **1.017** | 1.937 / **0.994** |
| p=16/64, energy 1x | 32 | 1.041 / **0.969** | 1.405 / **0.980** | 1.691 / **0.993** |
| p=16/64, energy 1x | 64 | 1.009 / **0.904** | 1.284 / **0.957** | 1.385 / **0.986** |
| p=16/64, energy 1x | 128 | 0.916 / **0.845** | 1.114 / **0.933** | 1.195 / **0.977** |
| p=16/64, energy 3.99x | 32 | 1.178 / **1.027** | 1.882 / **1.190** | 2.475 / **0.999** |
| p=16/64, energy 3.99x | 64 | 1.312 / **1.030** | 1.836 / **1.171** | 2.053 / **0.996** |
| p=16/64, energy 3.99x | 128 | 1.199 / **0.963** | 1.532 / **1.094** | 1.674 / **0.993** |
| p=32/64, energy 1x | 32 | 0.977 / **0.960** | 1.122 / **0.998** | 1.251 / **0.989** |
| p=32/64, energy 1x | 64 | 0.916 / **0.893** | 1.059 / **0.961** | 1.131 / **0.977** |
| p=32/64, energy 1x | 128 | 0.846 / **0.834** | 0.982 / **0.927** | 1.049 / **0.964** |
| p=32/64, energy 3.99x | 32 | 1.075 / **1.035** | 1.314 / **1.180** | 1.512 / **1.025** |
| p=32/64, energy 3.99x | 64 | 1.117 / **1.039** | 1.297 / **1.162** | 1.377 / **1.012** |
| p=32/64, energy 3.99x | 128 | 1.021 / **0.956** | 1.174 / **1.081** | 1.244 / **0.998** |

Over all 252 configurations (Tables 2, 5, 6, Table 7, plus mixed endogenous/no-endogeneity cases):
- v2.2 is `<= 1.000`x LOO everywhere **except 18 rows with a nearly-dead context at 3.99x energy**, just under `R_OUT`; worst 1.19x at
  `p = 16/64`, `G = 8`, `B = 32`. v2.1 reaches 3.57x on the same rows.
- Type-A gains are unchanged (equal to v2.1 to `1e-3`).
- No-endogeneity rows change by at most +0.05 of the LOO risk.
- `C_NEAR` = 1.5 behaves the same; `C_NEAR = 3` is worse (1.31x).

This is consistent with the structural impossibility (row 13): the gate moves the cliff to outliers just under the energy threshold with a
success rate outside two standard errors. It does not remove it.

*Part (F): v2.2 is refuted too* (`cx3`; `kills/KILL-E5-crossfit-plugin-dominance.md`, part (F), exact rational certificate `>= 1.318x` at `G = 16`, `B = 64`, `p = 1/5`, `f = 6`).

Victim: a realisable *weakly endogenous* mid-`p` context ("rootfill"). The root has two actions, success with probability `p`, followed by `f` uniform binary filler steps on both paths. So
`e1 = 2(1-p)^2 + f/2 > e0 = 2p^2 + f/2` for `p < 1/2`. The peers' energy tilt then points toward `t ~ 0.98` for every mixed `K`, the direction test passes, and
v2.2 = v2.1 on all mixed-peer samples.

Batch = 63 contexts `u2(6,6,63)` plus one victim, checked with `_e5_aggregate`:

| victim | `G = 16`, `B = 64` | `G = 16`, `B = 32` | `G = 8`, `B = 128` |
|---|---|---|---|
| `p = 0.2`, `f = 6` | 1.40x | 1.68x | 1.12x |
| `p = 0.1`, `f = 6` | 1.47x | 1.83x | 1.10x |
| `p = 0.1`, `f = 18` (energy 9.2, under `4 wbar = 12`) | 2.26x | – | – |
| `p = 0.15`, `f = 18` | – | – | 1.45–1.50x |

The fixed oracle coefficient gains 0.5–2.3 % here. The sign test does not bound *how far* `t` may be from `b*`.
`cx3` suggests a magnitude clip, `t -> clip(t, LOO - c se, LOO + c se)`. It is still LOO-measurable and exactly unbiased, but it would give up the large type-A gains,
where `t` is many standard errors from `LOO`. Per the lead's decision there are no further rule iterations this wave. A certified worst-case-excess bound is
follow-up **E10**. This is the fifth confirmation of the structural impossibility (row 13).

### 6. Numbers

**Table 1 — E1 instances, exact** (aggregate `sum_q G TrCov`, disjoint blocks; columns 3–7 reproduce E1 S.6 to `5e-6`).
At `B <= 12` both defaults are constant LOO.

**Table 1 — E1 instances, exact** (aggregate `sum_q G TrCov`, disjoint blocks; columns 3–7 reproduce E1 S.6 to `5e-6`):

| G | type-A `p_q` | LOO | Zeng `lam*` | Zeng plug-in | `lam_grad` | pooled EW | **EWS raw** | EWS/LOO |
|---|---|---|---|---|---|---|---|---|
| 4 | (.5,.5,.5) | 0.93750 | 0.65104 | 0.69809 | 0.64482 | 0.24514 | **0.26195** | 0.279 |
| 4 | (.3,.5,.7) | 0.92150 | 0.69291 | 0.71935 | 0.66332 | 0.26251 | **0.28389** | 0.308 |
| 4 | (.05,.5,.95) | 0.52744 | 0.48711 | 0.54682 | 0.46617 | 0.26639 | **0.36071** | 0.684 |
| 4 | (.6,.8,.95,.95) | 0.91369 | 0.91615 | 0.89746 | 0.90149 | 0.29865 | **0.18796** | 0.206 |
| 8 | (.5,.5,.5) | 0.72321 | 0.60379 | 0.62088 | 0.60221 | 0.20878 | **0.21165** | 0.293 |
| 8 | (.2,.5,.8) | 0.71010 | 0.64920 | 0.64290 | 0.60539 | 0.22406 | **0.23554** | 0.332 |
| 8 | (.5,.7,.9) | 0.75767 | 0.74713 | 0.76605 | 0.74655 | 0.12416 | **0.11084** | 0.146 |

E1 special instances (ratios to LOO; exact for `B = 4`, MC with `M = 40000` otherwise):

| instance | LOO | `lam_grad` | Zeng `lam*` | Zeng plug-in | pooled EW | EWS raw | EWS v1 / v2 default |
|---|---|---|---|---|---|---|---|
| exceptional, G=8, B=4 | 32/27 | 1.000 | 1.135 | 1.160 | 2.264 | 1.351 | **1.000** |
| no endogeneity, verbatim, G=8, B=4 | 1.678571 | 0.957 | 0.962 | 1.011 | 1.865 | 1.543 | **1.000** |
| no endogeneity 6+2, G=8, B=8 | 1.174107 | 0.945 | 1.004 | 1.055 | 3.119 | 1.648 | **1.000** |
| no endogeneity 10+2, **G=16**, B=12 | 1.056250 | 0.969 | 1.027 | 1.068 | 3.028 | 1.242 | **1.000** |

The raw rule loses at `B <= 12` on every non-type-A instance (leave-one-context-out transfer, §5).

**Table 2 — grid `G in {4,8,16}`, `B in {32, 64}`** (risk / constant-LOO risk). Contexts are assigned to types by largest-remainder
allocation (at least one per type). Rao–Blackwellised MC (`M = 20000` at `B = 32`, 6000 at `B = 64`; max relative SE 0.0006).
At `B < 32` every default is constant LOO. The `B = 4` / `B = 16` raw-rule rows are in Table 1 and the v1 tables of the earlier draft.
`lam_grad` and Zeng `lam*` are *oracle* fixed coefficients and cannot be computed from data.

| instance | G | B=32: Zeng plug / `lam_grad` / pooled EW / v2 / **v2.1** | B=64: Zeng plug / Zeng `lam*` / `lam_grad` / pooled EW / v1 / v2 / **v2.1** |
|---|---|---|---|
| A p=.5 | 4 | .706 / .607 / .202 / .203 / **.213** | .702 / .604 / .604 / .201 / .202 / .202 / **.205** |
|  | 8 | .836 / .782 / .261 / .261 / **.314** | .835 / .780 / .780 / .260 / .260 / .260 / **.299** |
|  | 16 | .913 / .885 / .295 / .295 / **.295** | .913 / .884 / .884 / .295 / .295 / .295 / **.295** |
| A (.3,.5,.7) | 4 | .749 / .636 / .224 / .225 / **.234** | .749 / .651 / .636 / .220 / .221 / .221 / **.223** |
|  | 8 | .862 / .788 / .279 / .279 / **.366** | .863 / .815 / .787 / .274 / .274 / .274 / **.293** |
|  | 16 | .926 / .869 / .309 / .309 / **.320** | .927 / .907 / .869 / .303 / .304 / .304 / **.315** |
| A (.05,.5,.95) | 4 | .900 / .818 / .264 / .264 / **.350** | .903 / .870 / .825 / .260 / .258 / .258 / **.261** |
|  | 8 | .956 / .906 / .316 / .313 / **.419** | .958 / .950 / .911 / .311 / .307 / .307 / **.313** |
|  | 16 | .980 / .941 / .344 / .338 / **.389** | .981 / .979 / .944 / .338 / .332 / .332 / **.331** |
| A (.6,.8,.95,.95) | 4 | .971 / .968 / .052 / .059 / **.063** | .968 / .984 / .967 / .051 / .051 / .055 / **.056** |
|  | 8 | 1.022 / 1.000 / .056 / .058 / **.062** | 1.020 / 1.039 / 1.000 / .056 / .056 / .056 / **.056** |
|  | 16 | 1.030 / 1.000 / .058 / .058 / **.064** | 1.029 / 1.039 / 1.000 / .058 / .058 / .058 / **.058** |
| A (.5,.7,.9) | 4 | .881 / .851 / .099 / .099 / **.104** | .882 / .853 / .853 / .097 / .098 / .098 / **.099** |
|  | 8 | .965 / .961 / .114 / .114 / **.126** | .966 / .963 / .962 / .113 / .113 / .113 / **.114** |
|  | 16 | .997 / .996 / .121 / .121 / **.160** | .997 / .999 / .996 / .120 / .120 / .120 / **.122** |
| exceptional A(1/3)+B(2/3), f=2 | 4 | .903 / .900 / 1.134 / .925 / **.930** | .898 / .946 / .896 / 1.106 / .908 / .908 / **.911** |
|  | 8 | 1.057 / 1.000 / 1.509 / 1.000 / **1.000** | 1.053 / 1.125 / 1.000 / 1.472 / 1.000 / 1.000 / **1.000** |
|  | 16 | 1.105 / 1.000 / 1.738 / 1.000 / **1.000** | 1.102 / 1.149 / 1.000 / 1.698 / 1.000 / 1.000 / **1.000** |
| A(.5)+B(.5), f=1 | 4 | .705 / .607 / .633 / .640 / **.663** | .702 / .604 / .604 / .616 / .621 / .621 / **.629** |
|  | 8 | .836 / .782 / .816 / .824 / **.858** | .835 / .780 / .780 / .797 / .800 / .800 / **.832** |
|  | 16 | .913 / .885 / .924 / .941 / **.941** | .912 / .884 / .884 / .902 / .909 / .909 / **.909** |
| no endogeneity 10:1:1 | 4 | .723 / .704 / 1.117 / .716 / **.784** | .714 / .774 / .699 / 1.040 / .746 / .746 / **.760** |
|  | 8 | .904 / .884 / 1.678 / .882 / **.897** | .892 / .978 / .882 / 1.567 / .904 / .904 / **.941** |
|  | 16 | .997 / .962 / 2.104 / .962 / **.962** | .985 / 1.029 / .961 / 1.968 / .969 / .969 / **.982** |

**MSE cut against constant LOO, v2.1** (v2 in brackets):

| prior | `B = 32` (G = 4 / 8 / 16) | `B = 64` (G = 4 / 8 / 16) |
|---|---|---|
| type-A (15 rows) | 58.1–93.8 % (66.2–94.2 %) | 66.9–94.4 % (66.8–94.5 %) |
| exceptional configuration | 7.0 / 0 / 0 % | 8.9 / 0 / 0 % |
| A+B mixture | 33.7 / 14.2 / 5.9 % | 37.1 / 16.8 / 9.1 % |
| no endogeneity 10:1:1 | 21.6 / 10.3 / 3.8 % | 24.0 / 5.9 / 1.8 % |

The charter's 20 % target is met on all sign-consistent rows. Without endogeneity at `G >= 8` it is structurally unreachable: the
oracle gives 11 % and 4 % (Table 4).

**Where v2.1 stands** (B = 64):
- **v2:** it gives back up to 0.04 of the LOO risk on interior-gain rows (A(.5) at `G = 8`: 0.299 vs 0.260; no endogeneity at `G = 8`: 0.941 vs 0.904).
  In exchange it removes losses of up to 7.8x (Table 6).
- **Pooled EW mean:** far better wherever that mean fails (up to 4.8x LOO in Table 5).
- **Zeng plug-in:** better in 21/24 rows.

### 7. Defaults (copy-paste)

```
N_MIN_OTHER  = 31        # cross-fitting only when the batch has B >= 32 contexts with G_q >= 2; else constant LOO
LAM_CLIP     = (0.0, 1.0)
Z_GUARD      = 1.645     # one-sided 95 % CI on sum_{q'!=q} X_q' must exclude 0, else lam_q = 0
R_OUT        = 4.0       # per-sample fallback: lam_{q,g} = 0 if mean W of the OTHER samples of q > R_OUT * wbar_{-q}
COEF_DTYPE   = float64   # B x 11 scalars; binary32 only with the shift c (FP_E5); never (1,8,7) arithmetic
SHIFT_C      = previous step's pooled t (or a fixed prior value); never a function of the current batch
GATE_INT     = for integer W (lengths): fallback iff E.ng * sum_{h!=g} W_h > 4 (G_q - 1) E.s0 in int64 (exact, reproducible; ties keep)
SCAN         = exclusive prefix + suffix over contexts; prefix + suffix within a context (never total-minus-self)
W            = forward score energy sum_t (1 - 2 pi_t(z_t) + |pi_t|^2); proxy W = L allowed (still unbiased)
G_q = 1      -> same fill as the constant-LOO path; never enters the sums
ALLEQ_GATE   = on (v2.1): peers all equal to v -> lam = min(lam, lam_ext[v > 1/2]) from the other contexts' all-equal-peer samples
C_NEAR       = 2.0 (v2.2): mixed peers keep lam only if (t - LOO)(ew - LOO) > 0 or |t - LOO| <= C_NEAR sqrt(LOO(1-LOO)/(G-1))
DEFAULT      = constant LOO; EWS v2.2 is opt-in (measured worst 1.19x LOO; not a no-regression rule)
```

At `N = 1024` with `G in {4, 8, 16}`, `B in {256, 128, 64}` and the rule is active. v2.1 measured `<= 1.000`x LOO in every tested row at
`B >= 32`, apart from 1.0007 (Table 6). For `B < 32` the output is bit-identical to constant LOO.

### 8. Floating point and complexity

**Proposition E5.9 (rounding; analysis by `fp3`, see `scratch/coord-3/wave3/fp/FP_E5.md` and `test_fp_e5.py`).**

(a) *Exact unbiasedness in every format* follows from Thm E5.1(b, c): the rounded `(lam_{q,g}, t_q)` are bitwise functions of the
other contexts and of the other samples of `q`. Rounding of `W` only changes the weights. Rounding of `R` is the E1-FP matter.

(b) *Where the cancellation is.* This corrects my first draft, which suspected `N`.
- `N = t al - be = sum_g d_g (t - LOO_g)` is well conditioned (`kappa_N <= 36` for binary rewards).
- The hot spot is the expanded square `Q = t^2 s0 - 2 t s2 + s3 = sum W (t - LOO)^2`. `kappa_Q` is about 32 in the homogeneous case and 820 when saturated. For
  real rewards with small spread (`0.7 +- 1e-3`) it reaches 1.2e7.
- The one-pass guard variance has `kappa_V` from 1e3 to 2e6 (FP_E5 §1).

(c) *Failing input FI-E5-1* (FP_E5 §3; reproduced in `test_e5_fp3_failing_input_and_shift_fix`). Take `R = 0.7 + 1e-3 N(0,1)`,
`W = 500 U(0.9, 1.1)`, `B = 64`, `G = 8`, with the coefficient path in binary32. Then `Qhat <= 0` in several contexts, and `max |lamhat - lam| = 0.99`:
whole contexts lose the entire gain. Binary rewards in binary32 are fine (relative error of `Q` at most 5.5e-5; measured `|dlam| <= 3.4e-6` at `B = 8192`).
In binary64 the same input gives `|dlam| = 3e-9`.

(d) *Fix: data-independent shift.* Take the statistics about `a = LOO - c`: `s2 = sum W a`, `s3 = sum W a^2`, `be = sum d a`, and set
`tau = t - c`. Then `N = tau al - be`, `Q = tau^2 s0 - 2 tau s2 + s3`, and the guard uses `tau` in place of `t`.
- Exact arithmetic is unchanged for every `c`.
- `c` must not depend on the current batch: use a fixed prior value or the previous step's pooled `t`. Otherwise bitwise unbiasedness is lost.
- With `c ~ t`, `kappa_Q` drops to about 1. In FI-E5-1, binary32 with `c = 0.7` gives `|dlam| = 1.4e-5`.
- The reference `_e5_ews_baseline(..., c=...)` implements it; `c = 0` is the unshifted form.
- A shift of 1/2 is not enough near 0.7 (FP_E5 Thm 3.5 remark).

(e) *Computable error bounds and the rounding guard* (FP_E5 Thms 3.1–3.3, 3.5). Notation: shift `c`, `tau = t - c`, `a = LOO - c`,
`K = 3G + 2B + 2`.
- `|Qhat - Q| <= E_Q`. `E_Q` is computable from 7 extra exclusive-summed statistics (`sum W|a|`, `W LOO`, `W LOO|a|`, `W LOO^2`, `|d|`,
  `|d||a|`, `|d| LOO`). A priori, for rewards in `[0,1]`, `E_Q <= 4 gamma_K s0`. The condition number is
  `kappa_Q(c) = sum W (tau^2 + 2|tau||a| + a^2)/Q`, which equals 1 at `c = t`.
- `|Nhat - N| <= E_N`, computable; a priori `E_N <= 8 gamma_K s0 + u|N|`.
- The guard variance has a computable `E_var`. This gives a certified CI decision: pass if `Nhat - E_N > z sqrt(n (var + E_var))`, fail if
  `Nhat + E_N < z sqrt(n max(var - E_var, 0))`, otherwise recompute in binary64 or treat as fail. In binary64 no decision was ambiguous in any of fp3's worlds.
- *Rounding guard* (AND it with the CI guard): set `lam = 0` unless `Qhat > E_Q` and `Nhat > 2 Qhat E_N / (Qhat (1-u) - (1+u) E_Q)`. Then any `lamhat > 0`
  satisfies `0 < lamhat < 2N/Q` for the exact plug-in `N`, `Q`, so the computed coefficient strictly beats LOO on the exact plug-in risk.
  In binary64 every context with `N > 0` is certified in all of fp3's test worlds.

(e') *The v2 fallback under rounding* (FP_E5 Prop 3.6).
- The gate uses only the other samples of `q` and the other contexts, also after rounding, so it stays exactly unbiased in any arithmetic.
- `|wbarhat_q - wbar_q| <= gamma_{Gmax+B-1} wbar_q`: all summands are `>= 0`, there are at most `Gmax - 1` within-context and `B - 1` scan additions,
  `ng` is an exact integer, and there is one division. Checked against exact rationals: worst ratio 0.081; `<= 1.2e-13` relative in binary64 at
  `B = 1024`, `Gmax = 64`. For `wloo_g` the error is `gamma_{2D}` for the inside-out tree (`D = ceil log2 G`) or `gamma_{G-1}` for prefix + suffix.
  The flip band is therefore `|wloo_g - 4 wbar_q| <= gamma_{2D} wloo_g + 4 gamma_{Gmax+B-1} wbar_q`.
  A flip inside the band keeps unbiasedness and only changes `P_q` in Prop E5.12 at ties.
- *Integer energies* (e.g. `W = L`): decide exactly in int64 via `E.ng * sum_{h != g} W_h > 4 (G_q - 1) E.s0`. Both sides stay below `2^52` for
  `W <= 2^15`, `G <= 2^10`, `N <= 2^24`. This is order- and platform-independent and resolves exact ties to "keep" (no fallback). The floating-point comparison
  (tree LOO against summed `s0`) can resolve an exact tie either way: still unbiased, but not bitwise reproducible across implementations.

(f) *(1,8,7) arithmetic in the coefficient path is refuted* (FP_E5 FI-E5-2): unguarded, it can be strictly worse than LOO, and the rounding guard
refuses everything. (1,8,7) is fine for *storing* `R` and `W`: binary64 path, `|dlam| <= 1.3e-4`, which is a change of data, not an error.

(g) *Cost of a coefficient error.* The risk is quadratic in `lam`, so an error `dlam` costs exactly `Q (2 (lam - lam_u) dlam + dlam^2)`. The lost fraction of
the gain is `((lamhat - lam*)/lam*)^2` (FP_E5 Prop 3.4).

*Recommendation (default):* run the `O(B)` coefficient path in binary64, which is negligible cost. If binary32 is required, use the shift `c` = the previous step's pooled `t` together with the
FP_E5 rounding guard. The v2 per-sample step is a threshold comparison of `wloo_g` with `R_OUT wbar_q`. Rounding matters only at the threshold,
where either branch is exactly unbiased, and the risk effect is covered by Prop E5.12.

**Exact operation counts** (instrumented scalar implementation, `test_e5_complexity_counts_match_instrumented_reference`):
- constant-LOO path incl. advantage: `B(5G - 6)`;
- v1 extra: `B(15G + 53) - 60`. Per sample: `12G - 3` statistics and `3G` baseline. Per context: 26 for the coefficient. Plus `30B - 60` for the two exclusive scans of the 10-scalar monoid.
- v2 adds `B(5G - 1) - 6`: the 11th monoid entry, the within-context energy LOO (`4G - 6`), the threshold (2) and `G` compares.
  Total `F_v2 = B(25G + 46) - 66`.
- Workspace (binary64): `8 (24 B + N)` bytes.
- Wire scalars with contexts sharded whole over `P` shards: `2 · 11 · P = 176` at `P = 8`, independent of `N`.

| N | G | B | LOO flops | EWS v1 flops | **EWS v2 flops** | v2/LOO | v2 workspace bytes | wire (P=8) |
|---|---|---|---|---|---|---|---|---|
| 1024 | 4 | 256 | 3584 | 32452 | 37310 | 10.41 | 57344 | 176 |
| 1024 | 8 | 128 | 4352 | 26436 | 31422 | 7.22 | 32768 | 176 |
| 1024 | 16 | 64 | 4736 | 23428 | 28478 | 6.01 | 20480 | 176 |
| 2048 | 4 | 512 | 7168 | 64964 | 74686 | 10.42 | 114688 | 176 |
| 2048 | 8 | 256 | 8704 | 52932 | 62910 | 7.23 | 65536 | 176 |
| 2048 | 16 | 128 | 9472 | 46916 | 57022 | 6.02 | 40960 | 176 |
| 4096 | 4 | 1024 | 14336 | 129988 | 149438 | 10.42 | 229376 | 176 |
| 4096 | 8 | 512 | 17408 | 105924 | 125886 | 7.23 | 131072 | 176 |
| 4096 | 16 | 256 | 18944 | 93892 | 114110 | 6.02 | 81920 | 176 |
| 8192 | 4 | 2048 | 28672 | 260036 | 298942 | 10.43 | 458752 | 176 |
| 8192 | 8 | 1024 | 34816 | 211908 | 251838 | 7.23 | 262144 | 176 |
| 8192 | 16 | 512 | 37888 | 187844 | 228286 | 6.03 | 163840 | 176 |
| 16384 | 4 | 4096 | 57344 | 520132 | 597950 | 10.43 | 917504 | 176 |
| 16384 | 8 | 2048 | 69632 | 423876 | 503742 | 7.23 | 524288 | 176 |
| 16384 | 16 | 1024 | 75776 | 375748 | 456638 | 6.03 | 327680 | 176 |
| 32768 | 4 | 8192 | 114688 | 1040324 | 1195966 | 10.43 | 1835008 | 176 |
| 32768 | 8 | 4096 | 139264 | 847812 | 1007550 | 7.23 | 1048576 | 176 |
| 32768 | 16 | 2048 | 151552 | 751556 | 913342 | 6.03 | 655360 | 176 |

*v2.1 extra (estimate, not instrumented):* about `B(19G + 110)` more flops. Per sample: peer min/max by prefix/suffix (`~6G`), stratum test, masked
accumulation of 8 statistics per side. Per context: 2 more coefficients (`2 x 26`). Plus a 16-scalar scan extension (`48B`). Wire: `2 · 27 · P` scalars.

There is no flop crossover: EWS is a superset of LOO, at 6–10x a cost of about `5N` flops (`<= 1.2e6` flops at `N = 32768`). This is
negligible next to computing `W` itself (`sum_v pi_v^2`: one FMA per vocabulary entry per token, fusable into the log-softmax
pass). The small-batch guard is a variance guard and costs zero extra flops.

### 9. Spec as sent to the builders (summary)

**Implementation status.**
- Canonical implementation: `impl/e5_ews_crossfit_shrinkage.py`, chosen by the lead and maintained by `impl-e1e2`. `impl/e1` `ews_baseline` / `ews_coeffs` are thin wrappers that delegate to it.
- It matches `_e5_ews_baseline` to `< 1e-11` for v1, v2 and `z = None`, including integer `W` (`scratch/coord-3/wave3/impl-e1e2/test_impl_e5_v2.py`, 15 tests).
- It has the exact int64 gate (GATE_INT): equal to the exact rational decision, invariant under permutation of the contexts, and ties keep `lam`.
- Its coefficient path is always binary64, so the shift `c` is not needed there (`|dlam| = 3e-9` on FI-E5-1).
- **Lead decision (final for this wave):**
  - The training default stays **constant LOO**.
  - **v2.2 is the opt-in rule**, replacing v2.1; v2.1, v2 and v1 stay selectable.
  - This is the last rule iteration this wave: exact dominance is impossible (row 13), so further patches only move the cliff.
  - v2.2 is itself refuted as no-regression by part (F) (§5c). It remains the opt-in, warned for strongly and sign-consistently endogenous workloads only.
- `impl/e5_ews_crossfit_shrinkage.py` (206 lines) implements v2.1 and matches `_e5_ews21_baseline` to `< 1e-11`. Exact unbiasedness is checked by enumeration in binary64 and (1,8,7), including `G = 2`, with both gates firing (`test_impl_e5_v2` 20/20).
- v2.2 implementation: `impl-e1e2`, in the canonical `impl/e5` (go-ahead sent). Acceptance:
  - `< 1e-11` against `_e5_ews22_baseline`;
  - exact unbiasedness by enumeration at `G = 3`, where the gate acts, and at `G = 2`, where it is a no-op;
  - bitwise independence and the LOO fallback;
  - `<= 250` lines.
  v2.1 already passed the same acceptance (206 lines; `test_impl_e5_v2` 20/20).
- A certified worst-case-excess bound is follow-up **E10**.

Inputs `R, W, gid`. Steps 1–6 of §1 and the defaults of §7. The v2 baseline is per sample, so the per-context `(m, c)`
scaffold of `e9-builder` becomes `rule(O) -> (t_q, lam_q, wbar_q)` plus a per-sample step that uses `wloo_g`.
Required tests:
- `lam = 0` gives bit-identical LOO;
- `(lam_{q,g}, t_q)` is bitwise independent of sample `g` and of the rest of context `q` where required;
- the output matches `_e5_ews_baseline` to `1e-11`.

### 10. Gaps

* **GAP-E5-1 (aggregate no-regression).**
  - *v2:* REFUTED by `cx3` (§5b).
  - *v2.1:* REFUTED (K1d: 1.51x, certified `>= 1.413x`). On the standard tables its worst was 1.0007.
  - *v2.2 (opt-in):* measured worst 1.19x on 18 near-threshold nearly-dead rows, `<= 1.000x` on the other 234 of 252 configurations. **REFUTED** by part (F): a weakly endogenous mid-`p` context, certified `>= 1.318x`, up to 2.26x measured.
  - A theorem would need the gain on typical contexts to dominate the sum of the Prop E5.12 terms *and* of the reward-outlier terms. Neither is controlled.
  - Structural lesson (Prop E5.11 and §5b): any rule that shrinks on some LOO-measurable event can be made to lose by an adversary whose gains elsewhere are
    arbitrarily small. Dominance over LOO can therefore only be approximate. What can be bounded is the worst-case *excess*, not its sign.
  - At `B = 16` v2 and v2.1 regress (1.11x, `14 + 1 + 1` contexts at `L = 4`).
* **GAP-E5-2.** Shared parameters with leave-one-context-out cross-fitting: the cross-context covariance (E1 Thm 3.3) is not
  bounded for the data-driven coefficient (E1 GAP-2). Half-ring cross-fitting makes it exactly 0, at the price of `n = (B-1)/2`.
* **GAP-E5-3.** For non-tabular networks the forward `W` is the logit-space energy, not `|grad_theta log p|^2`. Unbiasedness is
  unaffected; optimality and the fallback refer to the logit-space surrogate. Not quantified here. Note that VAB (§12) computes the exact
  parameter-space norm with one extra backward pass per sequence.
* The constants in Thm E5.6 and Cor E5.8 are not optimised (Table 3). The Bernstein bound on `P(fail)` in Cor E5.7 is loose. Prop E5.12 ignores whether
  shrinkage helps and is therefore loose.

### 11. Follow-ups (each targets a measurable gain)

0. **E5-F0 (registered as E10) — a certified bound on the worst-case relative excess of v2.1/v2.2** (Prop E5.12 plus a reward-outlier analogue). This would turn the 1.0007 into a certified `1 + O(...)` statement with a computable `B_min`.
1. **E5-F1 — `B >= 16` and recovering outliers.** Replace the hard fallback by a per-sample empirical-Bayes coefficient that uses the
   context's own leave-g-out spread, e.g. `(t - LOO_g)^2` against the pooled noise level. A first attempt, with the per-sample plug-in of the
   per-context oracle `[v + (b^EW - LOO)(t - LOO)] / [(t - LOO)^2 + v]`, was robust (worst 1.016) but lost most type-A gains
   (0.56 vs 0.20). The reason: the within-context `b*` estimate is degenerate when the other samples all succeed. Target: v2-level
   gains with no regression at `B = 16`.
2. **E5-F2 — two-parameter and dictionary versions on the same sums.** A `W`-weighted least-squares fit of `R` on `(1, LOO)` estimates the
   full `(a,c)` oracle (Prop E5.5(a)). It closes the 0.003 segment gap and the `c* > 1` row (0.933 vs 1.000). A within-context EW-LOO
   regressor needs its coupling term (E1 GAP-3).
3. **E5-F3 — aggregate no-regression theorem for v2.** Combine Prop E5.12 with Thm E5.6 restricted to non-outlier contexts. This would turn
   GAP-E5-1 into a theorem with a computable `B_min(R_OUT, G)` and replace the constants 31 and 4.

### 12. Prior art (from `lit3`; full note `notes/coord-3/literature/LIT-E3-E5-E9.md`)

* **Variance-Aware Baselines (OBLR-PO), arXiv 2511.23310** [opened by lit3].
  - Their Thm 7 is the optimal scalar baseline `E[|grad log pi|^2 F]/E|grad log pi|^2`.
  - Their eq. (31) is exactly the within-context energy-weighted LOO `b^EW`, with `s_j = |grad_theta log pi|^2` computed by one extra backward pass per sequence.
  - They pre-empt `b^EW` and should be cited for it.
  - Not in their paper: the forward-only energy `W`, cross-context pooling, the gradient-MSE coefficient, cross-fitting, and Lemma E5.2 / Props E5.5, E5.11, E5.12.
* **Vlassis, Chandrashekar, Amat Gil, Kallus, arXiv 2106.07914, §5 Lemma 11** [opened]. Three-fold one-directional cross-fitting for
  control variates gives exact unbiasedness and optimal asymptotic variance. This is the template of E1 Thm 3.3(a). They state they have no
  finite-sample results; Thm E5.6 provides one for this setting.
* **Classical loss factor for estimated control-variate coefficients** (Lavenberg–Welch 1981; Lavenberg–Moy–Welch 1982, via a WSC 2003 snippet,
  *not opened*). Under joint normality, `Var = ((n-2)/(n-d-2))(1 - R^2) Var(Ybar)`, an `O(d/n)` penalty. This is consistent with the `O(1/n)` excess of Thm E5.6.
* **EBPO (2602.05165), MaPP (2609.34990), HA-DW (2601.08521), DBB (2603.18444)** [opened by lit3]. These are Bayes/shrinkage baselines that target
  the MSE of `p` (as Zeng et al. do) or are self-inclusive. By E1 Cor 1.5/1.6 their self-inclusive parts rescale or tilt the gradient. None uses
  gradient-MSE-optimal coefficients or score energy. All are context-level, so Prop E5.11 applies to every one of them.

### 13. Verification map

| Statement | Test (`test_e5_shrinkage.py`) |
|---|---|
| Lemma E5.2, forward energy `W = |S|^2` | `test_e5_forward_energy_and_forward_risk_identity` |
| Thm E5.4 (exact estimating equations, quadratic risk in `lam`) | `test_e5_estimating_equations_are_exactly_unbiased` |
| Thm E5.1(a, c), Thm E5.3 (exact unbiasedness for v1 and v2; exact conditional risk of v1, data-driven `(lam, t)`, guard on and off) | `test_e5_ews_exactly_unbiased_with_exact_conditional_risk` |
| Thm E5.1(b, c) (bitwise, binary64 / binary32 / (1,8,7)-stored; per-sample fallback ignores sample `g`), LOO fallback bit-identical, binary32 coefficient error | `test_e5_exclusive_scan_is_a_function_of_the_other_contexts_bitwise` |
| Prop E5.10 (exact two-point risk for per-sample coefficients) | `test_e5_two_point_risk_formula_for_per_sample_coefficients` |
| Table 1 (reproduces E1 S.6; EWS frozen values; exceptional row) | `test_e5_exact_tables_reproduce_e1_and_rank_the_rules` |
| Prop E5.5 (a)–(c) | `test_e5_exceptional_set_of_the_energy_weighted_path` |
| Thm E5.6, Cor E5.7 (exact Bayes excess against the bound; guard decomposition) | `test_e5_fast_rate_oracle_inequality_holds_exactly` |
| Prop E5.11 (dead-context family) and Prop E5.12 (exact, per draw) | `test_e5_context_level_impossibility_and_v2_single_outlier_bound` |
| Tables 2 and 5 at `B in {32, 64}`, v1 failures and v2 fix (NUMERICAL, fixed-seed RB-MC) | `test_e5_mc_regression_large_B` |
| §5b: v2.1 and v3 exactly unbiased (enumeration), sample-level v2.1 equals the two-point table, `cx3`'s instance (v2 > 1.3–1.5x, v2.1 < 1) | `test_e5_v21_all_equal_peer_gate_unbiased_consistent_and_fixes_cx3` |
| §5c: v2.2 exactly unbiased (enumeration, `G = 3`), sample-level equals the two-point table, `cx3`'s nearly-dead instance (v2.1 > 1.4x, v2.2 <= 1), type-A unchanged | `test_e5_v22_peer_plausibility_gate` |
| §8 operation counts, v1 and v2 | `test_e5_complexity_counts_match_instrumented_reference` |
| Prop E5.9(c, d): fp3's failing input FI-E5-1 and the shift fix (bitwise independence kept) | `test_e5_fp3_failing_input_and_shift_fix` |


# Part B — Floating-point analysis

*Merged from `scratch/coord-3/wave3/fp/FP_E5.md`.*

## FP-E5 — Rounding of the cross-fitted shrinkage coefficient λ̂ = clip(N̂/Q̂, 0, 1)

Coordinator 3, wave 3, precision analyst `fp3`. Machine checks: `test_fp_e5.py` (7 tests, self-contained, 1.8 s,
exact rational references). Exploration: `explore_e5.py`, `explore_e5_stable.py`, `explore_e5_bound.py` (JSON alongside),
`explore_e5_guard.txt`, `explore_e5_kappa.txt`, `explore_e5_var.txt`. Arithmetic model: FP_E3 §0 / THM-E1 Part B §0 (u = 2^-8 for (1,8,7)).

### 0. The estimator, as implemented

Source of truth: `_e5_stats_from_samples`, `_e5_exclusive` and `_e5_rule` in `scratch/coord-3/wave3/e5/test_e5_shrinkage.py`, and
`ews_baseline` in `impl/e9_estimator_toolkit.py` (same formulas). E5 later confirmed these formulas by message (PART_E5 §1, §7).
Context q has samples R_g ≥ 0 and score energies W_g ≥ 0. LOO_g = ℓ_g is computed by prefix + suffix sums, and
d_g = W_g(R_g − ℓ_g). Ten additive statistics per context are summed over the **other** contexts (exclusive prefix +
suffix), and then
  t = ΣWR/ΣW,  N = tα − β = Σ_i d_i(t − ℓ_i),  Q = t²S₀ − 2t·Σ Wℓ + Σ Wℓ² = Σ_i W_i(t − ℓ_i)²,
  var = max(t²Σα² − 2tΣαβ + Σβ² − N²/n, 0)/(n − 1),  λ = clip(N/Q, 0, 1) iff (n ≥ n_min, Q > 0, N > z√(n·var)),
and the baseline is b = ℓ + λ(t − ℓ). The sums Σ_i run over the samples of the other contexts.
E1 Thm 3.4 gives the plug-in risk Risk(λ) = Risk(LOO) − 2λN + λ²Q.

**Shifted form (new).** For any constant c, let a_i = ℓ_i − c and τ = t − c. Exactly,
N = τα − β_c with β_c = Σ d_i a_i, and Q = τ²S₀ − 2τS₁ + S₂ with S₁ = ΣWa and S₂ = ΣWa². Here c = 0 is the code above. If c is
fixed in advance (a prior, or the previous step's t), the rounded λ_q is still a function of the other contexts only, so exact
unbiasedness is kept (FP-E1 Thm 1.1). A c computed from the current batch, including context q, would break that at the
rounding level.

### 1. Where the cancellation is (correction of the premise)

The brief expected cancellation in N̂₁, "a difference of moments". **In the EWS parametrisation N is well
conditioned for binary rewards. The cancellation hot spot is Q, an expanded square, together with the guard's one-pass
variance.** Condition numbers (exact; 64 contexts, G = 8; median / max over contexts):

| world | κ_N = Σ\|d\|(t+ℓ)/\|N\| | κ_Q = Σ W(t²+2tℓ+ℓ²)/Q (c = 0) | κ_Q(c = 0.7) |
|---|---|---|---|
| homogeneous, p = ½, W ⟂ R | 14 / 15 | 32 / 35 | 4.4 / 4.7 |
| endogenous (failures 3× longer) | 4.2 / 4.3 | 5.3 / 5.6 | 4.9 / 5.0 |
| saturated (p ∈ [0.95, 1]) | 33 / 36 | 820 / 1.2e3 | 61 / 90 |
| **real rewards 0.7 ± 10^-3** (reward-model scores) | 8.8e3 / 9.0e3 | **1.2e7 / 1.4e7** | **1.0 / 1.1** |
| E1 Thm 3.5 exceptional mix | 114 / 190 | 17 / 19 | 4.0 / 4.5 |

The guard variance has κ_V = 10^3 to 2·10^6 (one-pass Σx² − (Σx)²/n, worst exactly when the signal-to-noise ratio is high,
i.e. when the guard should pass). κ_Q(c) is minimised at c = t, where Q = S₂ is a sum of non-negative terms and κ_Q = 1.

### 2. Theorems

Notation: m := G + B − 2 bounds the number of additions on any summand's path: within-context recursive sums, then
exclusive prefix/suffix over contexts. γ' := γ_{G−1}/(1 − γ_{G−1}). The LOO sum on non-negative data gives
|ℓ̂_i − ℓ_i| ≤ e_i := γ'ℓ̂_i. Hats denote computed quantities. The bound ingredients are seven additional additive statistics,
exclusive-summed like the others:
A₁ = ΣW|â|, A₂ = Ŝ₂, L₁ = ΣWℓ̂, L_A = ΣWℓ̂|â|, L₂ = ΣWℓ̂², D₁ = Σ|d̂|, D_A = Σ|d̂||â|, D_L = Σ|d̂|ℓ̂.
Each is inflated by 1/(1 − γ_{m+3}) to cover its own summation error.
ε_τ := u|τ̂| + γ_{2m+2} t̂/(1 − γ_{2m+2}) ≥ |τ̂ − τ|, and h_i := u|â_i| + e_i ≥ |â_i − a_i|.

#### Theorem 3.1 (computable bound for Q̂)
  |Q̂ − Q| ≤ E_Q := γ₄(τ̂²Ŝ₀ + 2|τ̂||Ŝ₁| + Ŝ₂) + τ̂²γ_m Ŝ₀/(1−γ_m) + 2|τ̂|γ_{m+1}A₁ + γ_{m+2}A₂
         + ε_τ(2|τ̂| + ε_τ)Ŝ₀/(1−γ_m) + 2ε_τA₁ + (2|τ̂| + 2ε_τ)(uA₁ + γ'L₁) + 2(uA₂ + γ'L_A) + 2u²A₂ + 2γ'²L₂.
*Proof.* Q̂ is fl(fl(fl(τ̂τ̂)Ŝ₀) − fl(2τ̂Ŝ₁)) + Ŝ₂, at most 4 roundings per term, which gives the first group. Each Ŝ_j differs from the
exact sum of its computed summands by ≤ γ_{m+j}·(sum of absolute summands), the second group. Replacing τ̂ by τ:
(τ̂ − â)² − (τ − â)² = (τ̂ − τ)(τ̂ + τ − 2â), the third group. Replacing â_i by a_i: |(τ − â)² − (τ − a)²| ≤ h_i(2|τ| + 2|â_i| + h_i),
the fourth group, with Σ W h_i ≤ uA₁ + γ'L₁ and so on. ∎

#### Theorem 3.2 (computable bound for N̂)
With δ_i := 2u|d̂_i|/(1−u) + γ'W_iℓ̂_i ≥ |d̂_i − d_i|:
  |N̂ − N| ≤ E_N := γ₂(|τ̂||α̂| + |β̂_c|) + |τ̂|γ_m D₁ + γ_{m+1}D_A + |τ̂|Σδ + Σδ|â| + ε_τ(D₁ + Σδ) + Σ|d̂|h + Σδh,
where Σδ = 2uD₁/(1−u) + γ'L₁, Σδ|â| = 2uD_A/(1−u) + γ'L_A, Σ|d̂|h = uD_A + γ'D_L, and Σδh ≤ 2u/(1−u)·Σ|d̂|h + γ'(uL_A + γ'L₂).
*Proof.* N̂ = fl(fl(τ̂α̂) − β̂_c), α̂ = Σ̂d̂ and β̂_c = Σ̂ fl(d̂â). Write N = Σ d_i(τ − a_i) and split the difference into final-op,
summation, d-perturbation and (τ, a)-perturbation parts. For d: d̂ = fl(W fl(R − ℓ̂)) and |fl(R − ℓ̂) − (R − ℓ)| ≤ u|fl(·)| + e_i. ∎

**Check.** For 5 worlds × {b64, b32, f7} × c ∈ {0, 0.5, 0.7} against exact rationals: max |ΔQ|/E_Q = 0.33 (f7) and ≤ 0.024 (b32, b64);
max |ΔN|/E_N = 1.5·10^-2. Both bounds hold everywhere (asserted in the test).

#### Theorem 3.3 (rounding guard: the computed coefficient is never worse than LOO)
Guarded rule: λ̂ = 0 unless Q̂ > E_Q, D := Q̂(1−u) − (1+u)E_Q > 0 and N̂ > τ_N := 2Q̂E_N/D; otherwise λ̂ = min(1, fl(N̂/Q̂)).
Then for the exact plug-in values N, Q: **λ̂ > 0 ⇒ N > 0, Q > 0 and 0 < λ̂ < 2N/Q, hence Risk(λ̂) < Risk(LOO)**.
When the guard falls back, the gain forgone is ≤ N₊²/Q ≤ (τ_N + E_N)²/(Q̂ − E_Q).
*Proof.* N ≥ N̂ − E_N > 0 and Q ≥ Q̂ − E_Q > 0. Also λ̂ ≤ (N̂/Q̂)(1+u), clipping at 1 only decreases it, and if N/Q > 1 then 1 < 2N/Q.
The condition (N̂/Q̂)(1+u) < 2(N̂ − E_N)/(Q̂ + E_Q) ≤ 2N/Q rearranges to N̂·D > 2Q̂E_N. ∎
This guard is ANDed with E5's statistical CI guard. It concerns arithmetic only: it certifies that λ̂ improves the exact
plug-in risk, not the population risk, which is E5's statistical question.

#### Proposition 3.4 (the coefficient error costs only quadratically)
Risk(λ) − Risk(λ*) = Q(λ − λ*)² for λ* = N/Q ∈ [0, 1]. The fraction of the optimal gain N²/Q that is lost is ((λ̂ − λ*)/λ*)².
So a 10 % relative error in λ̂ costs 1 % of the gain. Binary32 on the endogenous world: lost fraction ≤ 10^-8 (test).

#### Theorem 3.5 (hazard (iii): computable bound for the guard variance; certified CI decision)
Let X_q = τα_q − β_{c,q}, so that the exact quantity is var = (Σ_{q'≠q} X_{q'}² − N²/n)₊/(n − 1). Per context, let the
computed α̂_q, β̂_q satisfy |α̂_q − α_q| ≤ δα_q := γ_{G−1}D₁,q + Σ_g δ_g and
|β̂_q − β_q| ≤ δβ_q := γ_G D_A,q + Σ_g[δ_g|â_g| + (|d̂_g| + δ_g)h_g], with δ_g and h_g as in Thm 3.2. Then
  |V̂ − V| ≤ E_V := γ_{B+4}M_V + 2Σ(|τ̂||α̂| + |β̂|)(ε_τ|α̂| + (|τ̂|+ε_τ)δα + δβ) + 3Σ(ε_τ²α̂² + (|τ̂|+ε_τ)²δα² + δβ²)
               + (γ₂N̂² + 2|N̂|E_N + E_N²)/n + u|V̂|,
where M_V = τ̂²Σα̂² + 2|τ̂|Σ|α̂β̂| + Σβ̂², all sums are exclusive over q' ≠ q, and E_var = E_V/(n−1) + u·v̂ar.
*Proof.* Σ X̃² with X̃ = τ̂α̂ − β̂ equals the expanded combination of the computed sums algebraically. The expansion and the
exclusive sums add ≤ γ_{B+4}M_V. Next, |X̃² − X²| ≤ 2|X̃|δX + δX² with δX ≤ ε_τ|α̂| + (|τ̂| + ε_τ)δα + δβ and
δX² ≤ 3(…) (Cauchy). The N²/n term carries E_N from Thm 3.2. The final subtraction adds one more rounding, and the clamp (·)₊ is 1-Lipschitz. ∎
**Certified CI decision.** "Pass" is certain if N̂ − E_N > z√(n(v̂ar + E_var)). "Fail" is certain if N̂ + E_N < z√(n·max(v̂ar − E_var, 0)).
Anything else is ambiguous and should be recomputed in binary64 or treated as a fail (λ = 0, LOO).
Check (`explore_e5_var.txt`; tested against exact rationals, 4 worlds × 3 formats × 2 shifts): err/E_var ≤ 1.1·10^-2, and
certified decisions always equal the exact ones.

| world | b64, c = 0: E_var/var, ambiguous | b32, c = 0 | b32, c = 0.7 | f7, c = 0 |
|---|---|---|---|---|
| homogeneous | 6e-12, 0/32 | 3e-3, 0/32 | 2e-3, 0/32 | 2e3, 32/32 |
| endogenous | 3e-13, 0/32 | 2e-4, 0/32 | 1e-4, 0/32 | 28, 32/32 |
| saturated | 7e-12, 0/32 | 4e-3, 0/32 | 6e-4, 0/32 | 1e3, 32/32 |
| real 0.7 ± 10^-3 | 1e-5, 0/32 | **5e3, 32/32** | 0.29, 0/32 | 1e11, 32/32 |
| exceptional | 9e-13, 0/32 | 5e-4, 0/32 | 2e-4, 0/32 | 2e2, 32/32 |

**On the fixed shift r = 1/2 proposed by E5.** It keeps the bitwise "function of the others" property, as any τ-free c does.
But it removes the cancellation only when t ≈ 1/2. For reward-model-like rewards near 0.7 in binary32, c = 0.5 still leaves
E_Q/Q ≈ 42 (median), so the guard refuses. c = 0.7 gives 0.03 (`explore_e5_bound.json`). Use c = the **previous step's
pooled target t** (fixed before the batch, hence τ-free), or keep the binary64 path, where every context is certified for any c.
E5's measured binary32 |Δλ| ≤ 3.4·10^-6 at B = 8192 is consistent with the binary-reward rows above. FI-E5-1 needs real-valued
rewards with small spread.

#### Proposition 3.6 (EWS v2 per-sample fallback λ_{q,g} = 0 iff wloo_g > 4·w̄_q)
wloo_g = Σ_{h≠g}W_h/(G_q − 1) is computed inside-out (binary64 on the stored W); w̄_q = E.s₀/E.n_g.
(a) *Unbiasedness:* both sides are functions of the other samples or contexts, and so are their rounded values, so the rounded
decision is τ_g-free and E5's exact unbiasedness holds in any arithmetic (FP-E1 Thm 1.1). Rounding only changes *which*
coefficient is used, near ties.
(b) *Flip band:* the computed decision equals the exact one unless |wloo_g − 4w̄_q| ≤ γ_{2D}wloo_g + 4γ_{G_max+B−1}w̄_q
(binary64: ≈ 10^-13 relative). **One-liner for w̄_q:** |ŵ̄_q − w̄_q| ≤ γ_{G_max+B−1}·w̄_q, because all summands are ≥ 0, each passes
≤ G_max − 1 within-context and ≤ B − 1 exclusive-scan additions, n_g is an exact integer, and one division follows. Checked on
`impl/e5_ews_crossfit_shrinkage` (`context_stats` + `exclusive_sums`, B up to 1024, integer and real W) against exact rationals:
worst ratio 0.081. For wloo_g the inside-out tree gives γ_{2D} (D = ⌈log₂G⌉), and prefix + suffix gives γ_{G−1}.
(c) *Exact, order-independent decision for integer W* (lengths, token counts): compare n_g·Σ_{h≠g}W_h > 4(G_q − 1)·s₀ in int64.
For W ≤ 2^15, G ≤ 2^10 and N ≤ 2^24 samples, both sides are < 2^52, so the comparison is exact and identical on every platform and
summation order. Ties, which do occur for integers, then resolve to "keep". The floating comparison resolves an exact tie by
rounding and can differ between a cumsum and a tree. This is still unbiased by (a), but not reproducible.

### 3. Measurements

Guarded rule (Thm 3.3), 64 contexts, G = 8. Entries: *fraction of contexts with N > 0 that are certified / max fraction of
the optimal gain lost* (`explore_e5_guard.txt`):

| world | b64, c = 0 | b32, c = 0 (E5 code) | b32, c = 0.7 | f7, c = 0 | f7, c = 0.7 |
|---|---|---|---|---|---|
| homogeneous | 1.00 / 3e-29 | 1.00 / 1e-11 | 1.00 / 2e-13 | 0.00 / 1 (LOO) | 0.00 / 1 |
| endogenous | 1.00 / 1e-30 | 1.00 / 1e-12 | 1.00 / 4e-13 | 0.00 / 1 | 0.00 / 1 |
| saturated | 1.00 / 3e-26 | 1.00 / 3e-9 | 1.00 / 9e-11 | 0.00 / 1 | 0.00 / 1 |
| real 0.7 ± 10^-3 | 1.00 / 5e-18 | **0.00 / 1** (refused) | **1.00 / 5e-10** | 0.00 / 1 | 0.00 / 1 |
| exceptional | 1.00 / 4e-29 | 1.00 / 1e-11 | 1.00 / 3e-13 | 0.00 / 1 | 0.00 / 1 |

Unguarded errors (`explore_e5.py`, B ∈ {64, 256}, G ∈ {8, 16}). Binary32: relative error of Q ≤ 5.5·10^-5 for binary rewards, but
**4.4·10^-2 (real 0.7 ± 10^-2) and 2.2 (0.7 ± 10^-3)**, with |Δλ| up to 0.92. The guard variance is accurate to ≤ 1.2·10^-3
(≤ 3·10^-2 in the 10^-3 world), so the CI threshold z√(n·var) moves by ≤ 1.5 %, and the CI decision is unaffected away from a
1.5 % band. f7 coefficient path: |Δλ| up to 1, Q̂ ≤ 0 in up to 133/256 contexts, guard decisions flipped in up to 256/256.
Stable alternatives: the shift c brings b32 |Δλ| from 0.92 to 4·10^-5 in the 10^-3 world. The Chan–Golub–LeVeque co-moment monoid
for the variance does **not** help materially (3·10^-2 → 1.4·10^-2), because the residual cancellation sits in α_q, β_q
themselves. It is not recommended.

**Failing inputs (asserted).**
* FI-E5-1 (binary32, the E5 code's `dt=float32` path): R = 0.7 + 10^-3·N(0,1), W = 500·U(0.9, 1.1), B = 64, G = 8, seed 0.
  Q̂ ≤ 0 in ≥ 5 contexts (exact Q > 0 in all), |λ̂ − λ| > 0.5, and whole contexts lose 100 % of the shrinkage gain. With
  c = 0.7: |Δλ| < 10^-3 and lost gain < 10^-5. The rounding guard on the c = 0 form refuses every context (λ̂ = 0) instead
  of returning garbage.
* FI-E5-2 ((1,8,7) coefficient path): exceptional world, seed 1. The unguarded λ̂ is **strictly worse than LOO** in one
  context (λ̂(λ̂Q − 2N) > 0, exact). The guarded rule never is.

### 4. Recommendations (sent to e5-theorist / e9-builder)
1. **Run the coefficient path in binary64.** It is O(B) scalars per batch (10 statistics per context plus 3B exclusive
   additions), so the cost is negligible. `impl/e9 ews_baseline` already does this (`loo_sum(st, ...)` in binary64). With binary64,
   every context with N > 0 is certified in all five worlds, and the lost gain is ≤ 5·10^-18.
2. The E5 reference `_e5_ews_baseline(dt=np.float32)` exhibits FI-E5-1. Use dt = float64 for the coefficients, or the
   shifted statistics with a τ-free c (the previous step's t). This changes nothing in exact arithmetic.
3. Add the rounding guard of Thm 3.3 to the CI guard. It needs 7 extra additive statistics, or simply the binary64 a priori
   version E_Q, E_N ≤ (4γ_K, 8γ_K)·S₀ with K = 3G + 2B + 2 when rewards lie in [0, 1].
4. Toolkit detail: `shrink(loo, t, 1 − lam, …)` stores c = 1 − λ in (1,8,7). This gives |λ̃ − λ| ≤ u(1 − λ), a 17 % relative
   error at λ = 0.01 (rn(0.99) = 0.98828). Store λ instead and use form B, b = ℓ + λ(t − ℓ). The relative error in λ is then u.
   This is harmless for parity (absolute error ≤ u|t − ℓ|) but changes the applied shrinkage.

### 5. Complexity
The guard and shift cost 7 additive statistics per context and O(1) per context in the rule: ≤ 30B flops per batch, against
≥ G·T·V for the forward pass. No regression at any N. Wire scalars: +7 per context if contexts are sharded (the exclusive sums are a monoid).

### 6. Status

| claim | verdict |
|---|---|
| "cancellation in N̂₁ (difference of moments)" | **CORRECTED**: N is well conditioned for binary rewards (κ_N ≤ 36); the cancellation is in Q (κ_Q to 1.4·10^7) and in the guard's one-pass variance |
| computable error bounds | **PROVEN** (Thm 3.1, 3.2), checked against exact rationals in 3 formats × 3 shifts × 5 worlds |
| guard that falls back to LOO | **PROVEN** (Thm 3.3): certified λ̂ always beats LOO on the exact plug-in risk; tested |
| binary32 coefficient path of the E5 code | **REFUTED** for real-valued rewards with small spread (FI-E5-1); fixed by the shift c or by binary64 |
| (1,8,7) coefficient path | **REFUTED** (FI-E5-2: worse than LOO unguarded; the guard refuses everything) |
| cost of coefficient error | **PROVEN** quadratic (Prop 3.4) |
| Chan monoid for the guard variance | NUMERICAL: no material gain; not recommended |
| hazard (iii) guard variance: computable bound + certified CI decision | **PROVEN** (Thm 3.5), tested against exact rationals; binary64 has no ambiguous decision |
| v2 per-sample fallback (wloo > 4 w̄) | **PROVEN** τ_g-free under rounding; flip band given; integer-exact int64 decision recommended (Prop 3.6) |
| fixed shift r = 1/2 | correct (τ-free) but insufficient for rewards far from 1/2; use the previous step's t |
