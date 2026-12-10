# THM-E11 — Node-credibility shrinkage for prefix-tree TD advantages: exact unbiasedness, exact per-history risk and help/hurt criterion, honest worst cases

**Problem:** E11 (Track E, priority 1), follow-up of THM-E2 / THM-E9 (GAP-T2). **Coordinator:** `math-swarm-3-stochastic-dynamical`.
**Drop-in implementation:** `impl/e11_tree_td_switch.py` (122 lines; imports `impl/e9_estimator_toolkit.py` `tree_pairs`).
**Machine verification:** `verify/test_thm_e11_tree_td_switch.py` (theory part: exact enumeration and closed forms < 1e-11; implementation part:
naive per-step oracle < 1e-11, enumeration unbiasedness < 1e-12, bitwise tau_g-freeness in b64/b32/e7/f7, derived (1,8,7) bound).
**JSON cost table:** `benchmarks/e11_e13/complexity.json`.

Part A is the theory (its §0 has the verdict table for every claim, including T3-late REFUTED after kill E11-K3, and §6d the
cross-fitted batch-level k repair F2, which is exact but refuted as safe on mixed batches by kill E11-K4 and is therefore only
follow-up E16, not shipped); Part B summarises the implementation.

## S.1 Specification (copy-paste)

```
b_{g,t} = V + aL (LOO_g - V) + zb (b_root - LOO_g)           # per (sample g, node v) pair from impl/e9 tree_pairs
          V = LOO-sibling subtree mean (tau_g-free), aL = k(G-1)/(k(G-1) + m n), zb = k/(n + k)
          k = 0: impl/e9 tree_td; k = inf: b_root (default constant LOO); nearest-shared-ancestor fallback
defaults  K_CRED = 2.0;  G_MIN_CRED = 8 (groups with G < 8 take b_root on every token = plain LOO);  k = 4 for late-decided-
          dominant workloads;  optional EWS root b_root = EWS baseline (THM-E5, opt-in)
warning   NOT a no-regression rule (S.2)
cost      +28 flops per (sample, node) pair = 1.4e-7 of the logit score pass; tokens scored unchanged; host 1.26-1.38x tree_td
```

## S.2 Status

* **Proven:**
  * exact unbiasedness of every rule in the family in every format (Thm E11.1);
  * exact per-history risk in closed form (Thm E11.2) and as an exact quadratic form for any linear rule (E11.2');
  * an exact, necessary and sufficient help/hurt criterion per history (target / variance / pair-coupling terms; Cor E11.3).
    This closes THM-E2 A3 / THM-E9 GAP-T2 at the oracle level.
* **Numerical** (E9 world, `B = 64`, MSE / MSE_LOO for early / late / endogenous / real-valued rewards):

| G | node-credibility k = 2 | `impl/e9` tree TD |
|---|---|---|
| 4 | 0.939 / 1.003 / 0.994 / 0.993 | 0.928 / 1.147 / 1.115 / 1.113 |
| 8 | 0.837 / 1.000 / 0.966 / 0.970 | 0.815 / 1.181 / 1.100 / 1.119 |
| 16 | 0.752 / 0.991 / 0.931 / 0.942 | 0.739 / 1.141 / 1.029 / 1.059 |

  The >= 20 % early cut is **met at `G >= 16`** and missed at `G = 8` (16.3 %) and `G = 4` (6.1 %, capped by the shared root
  block). **"No loss on late-decided rewards" holds on the E9 world only.** On realistic late-decided batches it is refuted at
  batch level: 1.037x LOO at the shipped defaults (`G = 8`), up to 1.066x at `G = 16`, and `k = 4` still gives 1.023x (kill
  E11-K3). That is still 3.6–6x smaller than tree TD's late excess. With the opt-in EWS root: 0.64–0.91 on every reward type in
  the E9 world.
* **Refuted** (see `kills/`):
  * no finite `k` is a no-regression rule: an exact adversary gives 1.2985x LOO at `k = 2, G = 8`, and the worst case grows
    with `G`;
  * "no loss on late" fails per context (up to +4.1 % at `G = 8`, +6.0 % at `G = 16`) and, on realistic late-decided batches, also at batch level (1.037x at `G = 8`; kill E11-K3);
  * the hard count switch is dominated;
  * cross-context node targets bring back the KILL-E5-K1 offset;
  * energy-weighted sibling means do not fix the adversary;
  * the data-driven per-node `k_hat` is exact but has a worse worst case (1.46x) and is not shipped.
* **Gaps:** an `O(H G)` closed form for the ancestor-fallback default; shared-parameter models.

## S.3 Gates
* **Gate 1:** Part A (theorems with proofs, worst cases, tables).
* **Gate 2:** the verification file (theory and implementation parts).
* **Gate 3:** the cost table in Part B and the JSON. Everything is `O(pairs)`; zero regression at `N = 1024` because `G_MIN_CRED`
  and `k = inf` give plain LOO bit for bit.
* **Gate 4:** `impl/e11_tree_td_switch.py`.

## S.4 Prior art (sources opened by the scout; `notes/coord-3/literature/LIT-E11-E13-H7.md`)
* RTMC (eq. 11) is the self-inclusive, biased version of "flat `k = 2`".
* BPO (arXiv 2607.14171, Thm 4.3) bounds scalar-advantage variance, not gradient MSE. Its entropy-selected forks are biased as
  implemented (the scout's enumeration).
* "Luck Is Not Skill" (arXiv 2609.24144, Prop. 3) is the published analogue of the V-versus-b* mechanism behind the adversary.
* No published gradient-MSE help/hurt rule was found.

## S.5 Refuted claims
* `kills/KILL-E11-node-credibility-no-regression.md` (lead, from the theorist's exact adversary).
* `kills/KILL-E11-f2-loud-context.md` (by `cx4`): the cross-fitted batch-level k repair F2 gives 1.145x LOO at `B = 32` (1.118x at `B = 64`) with one loud late-decided prompt among nearly solved ones, worse than every fixed k; not shipped.
* `kills/KILL-E11-batch-late-no-loss.md` (by `cx4`): batch-level late loss on realistic worlds (1.037x at the defaults, `G = 8`; 77 % of realistic batches lose at `G = 8`).
* `kills/KILL-E11-structural-k.md` (by `cx4`): a per-node `k` built from radix structure (depth, number of children, leaf status) reads the sample's own continuation and is biased (2e-4 to 1.4e-2 relative). Safe inputs are node counts, `G`, other contexts, earlier iterations and the history depth; the module accepts a callable `k(cnt)`.

---


# Part A — Theory

*Merged from `scratch/coord-3/wave4/e11/PART_E11.md`.*

## PART E11 — Help-or-hurt switch for prefix-tree TD: node-level BLUP credibility shrinkage, an exact per-history risk law, and honest worst cases

Coordinator `math-swarm-3-stochastic-dynamical`, agent `e11-theorist`, wave 4. Directory `scratch/coord-3/wave4/e11/`.
Machine verification: `test_e11_switch.py` has 13 tests and takes about 1.5 s. It is self-contained (inline world and helpers),
uses exact enumeration with no Monte Carlo, and checks binary64 to < 1e-11.
Builder spec: sent to `builder` for `impl/e11_tree_td_switch.py` (§7).

**Summary.**
* **Proven.**
  * The BLUP credibility family of tree-TD baselines (and the hard switch, plug-ins, cross-context targets) is exactly unbiased for every admissible k (E11.1).
  * For node-local rules the risk has an exact O(H·G) closed form (E11.2).
  * The help/hurt criterion is exact per history, with three mechanisms: target, variance, pair coupling (E11.3). This explains GAP-T2.
* **Shipped default (fixed k = 2).**
  * E9 world: early-decided gains of 16–25 % at G = 8–16, with batch late ratio 0.99–1.00.
  * **That late result does not transfer**: on other realistic late-decided batches it loses 3.7–6.6 % (cx4, `kills/KILL-E11-batch-late-no-loss.md`; T3-late REFUTED). It still cuts tree TD's late loss 3.6–6x.
* **No finite k is never-worse-than-LOO.** The exact adversary is 1.30x at G = 8 (`kills/KILL-E11-node-credibility-no-regression.md`).
* **Corrected k invariant.** Per-node k from radix structure is biased (`kills/KILL-E11-structural-k.md`).
* **Attempted repair (F2), itself REFUTED on heterogeneous batches.** Choose one k per batch by minimising the other contexts' squared gradient norms. Exactness is kept. On homogeneous batches it works: at B = 64 the late-batch loss falls from 5.0 % to 0.2 % and the early gain improves.
  * One loud late context among nearly solved early ones breaks it: **1.145x LOO at B = 32 and 1.118x at B = 64**, worse than every k in its grid (cx4, `kills/KILL-E11-f2-loud-context.md`, registered as **E11-K4**; reproduced).
  * F2 was not shipped. It is now follow-up **E16**, which requires a per-context guard (§6d, §9).
* **Correction (cx4).** An earlier claim that Monte Carlo under-reports the adversary was a tooling bug (stale sampling cdf in `adv_search.ctx_logits`). With the correct law MC matches the exact value (1.3017 MC vs 1.2985 exact, node-local). The exact adversary numbers are unaffected (§5).

### 0. Verdicts

| # | Claim | Verdict |
|---|---|---|
| E11.1 | Every rule below is **exactly unbiased** in every format. This covers BLUP shrinkage with any k ≥ 0 measurable w.r.t. (z_{g,<t}, τ_{−g}, exogenous), either fallback, the hard count switch, cross-context targets, and nonlinear root baselines. Admissible k: a scalar; a function of cnt(h), the history depth \|h\| and the policy at h; other contexts; earlier iterations. | **PROVEN** (THM-E2 Lemma 0); tested to ~1e-15 |
| E11.1-k | My earlier paraphrase "k may be any structural per-node array k[v] (depth, counts)" | **REFUTED by cx4** (`kills/KILL-E11-structural-k.md`; script `scratch/coord-3/wave4/cx/kill_scripts/kill_e11_structural_k.py`, reproduced). In the radix layout, further tokens of edge u→v read k[v] of the LOWER node, and the first token reads k[u]. The lower node's depth, #children(u) and leaf status depend on g's own current or future tokens, so they are not (z_{g,<t}, τ_{−g})-measurable (THM-E2 Cor 0(iii)). Relative bias through impl/e11: 2e-4 to 1.4e-2 at G ∈ {3, 8}. Per-step form, #children: 1.7e-3 (`test_e11_k_invariant_counts_and_history_depth_ok_radix_structure_biased`). Count-based k[w] = f(cnt[w], G) is exact (5e-15). The theorem statement was correct; only the paraphrase was too broad. |
| E11.2 | **Exact per-history risk** of every node-local rule: a closed form in O(#histories · G), tabular / disjoint blocks. | **PROVEN**; equals brute-force enumeration to 1e-15 relative |
| E11.2' | The risk of any linear rule, including the ancestor fallback, is an exact quadratic form R^T Q R in the reward table. `sup_R` of the ratio to LOO is the largest generalised eigenvalue. | **PROVEN** (elementary); computed exactly |
| E11.3 | **Exact help/hurt criterion per history**, decomposed into three mechanisms: target, variance, pair coupling. It is necessary and sufficient for node-local rules. This closes THM-E2 A3 / E9 GAP-T2 at the oracle level. | **PROVEN**; tested (oracle per-history mix = sum of per-history minima, 1e-11) |
| T1-hard | Hard per-node count switch (sibling mean iff n ≥ n*, else carry) | **REFUTED** as useful. It is dominated by soft BLUP, and every threshold that gains anything loses on late-decided rewards (exact, G ∈ {8, 16}: +0.1 % to +4.6 % for n* ≥ 2, +11 % to +14 % at n* = 1). |
| T1-safe | "The switch / shrinkage is never worse than LOO" for some finite k | **REFUTED** (`kills/KILL-E11-node-credibility-no-regression.md`). Per-model `sup_R` > 1 for every finite k. Exact adversary: k = 2, G = 8 gives **1.2985x** node-local and **1.3017x** with ancestor fallback (all 319,770 8-multisets enumerated). Search lower bounds for k = 2 are 1.10, 1.30, 1.59, 1.92 at G = 4, 8, 16, 32: the worst case grows with G at fixed k. The only guaranteed cases are G = 2 (≡ LOO for every k) and k = ∞. |
| T2 | BLUP credibility shrinkage of sibling means toward the within-context pool, default k = 2 | Unbiasedness and exact risk **PROVEN**. Gains are **NUMERICAL**: at G = 16, 0.752 / 0.991 / 0.931 / 0.942 for early / late / endog / real (B = 64). In the E9 world the target (≥ 20 % on early, no loss on late) is **met at G ≥ 16, missed at G = 8** (16.3 % cut, late 1.000) **and at G = 4** (6.1 %, late 1.003). **Outside the E9 world the no-loss half fails** (T3-late). |
| T2-x | Node shrinkage toward a cross-context or prefix-class target t | **REFUTED as safe** (exactness holds). For a constant-reward context the update is −(k/(n+k))(t − r) Σ s ≠ 0, so the excess is linear in score energy: the KILL-E5-K1 mechanism. The within-context pool is shift invariant (zero update), so it is the right target. Cross-context information enters only through the root baseline. |
| T3-late | "No loss on late-decided rewards" with fixed k = 2, batch level | **REFUTED at batch level beyond the E9 world, by cx4** (`kills/KILL-E11-batch-late-no-loss.md`). It held in the E9 world (0.991–1.003, G = 4..16) but not in other realistic batches of 16 contexts with heterogeneous stop logits and last-token binary rewards. Through impl/e11 at its defaults (k = 2, G_MIN_CRED = 8), K = 2, Lmax = 2, standard-normal logits, exact: **1.0366, 15/16 contexts losing** (median 1.031, max 1.082). Lmax = 3, logit scale 0.5: **1.037–1.052 at G = 8 and 1.066 at G = 16**. I reproduced it with E11.2: 1.0493 / 1.0659 (node-local). Breadth scan: 77 % of late batches lose at G = 8 and 17 % exceed 1.03. k = 4 halves the loss (≤ 1.023 / 1.034). Tree TD on the same batches: 1.16–1.30. Per context: up to +4.1 % (G = 8) and +6.0 % (G = 16) in E9. Single-context exact (Lmax = 2, G = 4): +0.95 % (k = 2), +0.33 % (k = 4), +14.2 % (tree). |
| F2 | **Batch k by cross-fitted unbiased risk-difference minimisation**: `k_hat_q = argmin_{k ∈ grid} Σ_{q'≠q} \|ghat_{q'}(k)\|²` | Exactness **PROVEN** (k_hat_q reads other contexts only; joint exact enumeration < 1e-11; an *inclusive* criterion is biased, 4.6e-4). **"F2 tracks the best fixed k" is REFUTED by cx4** (`kills/KILL-E11-f2-loud-context.md`, reproduced with my evaluator). Batch: B − 1 nearly solved early prompts plus one loud late prompt, G = 8. F2 gives **1.1447 (B = 32) / 1.1178 (B = 64)**, worse than every grid member (best: LOO = 1.000; k = 1: 1.142 / 1.114). Cross-fitting never lets the dominant context influence its own k: the quiet majority hands it k = 1, and it pushes them to LOO. This is the KILL-E5-K1 structure, and it gets worse, not better, with B. On homogeneous batches the repair is **NUMERICAL** (§6d). At B = 64, G = 8: cx4-type late batch **1.002** (fixed k = 2: 1.050), E9 early **0.842** (k = 2: 0.872), and at most +0.6 % vs fixed k = 2 on intermediate worlds. At B = 16 the selection is noisier: late batches 1.006–1.009 (vs 1.034–1.066), intermediate worlds +1–1.7 %. It sets one k per batch, so per-context losses in mixed batches remain possible. |
| EWS | BLUP + opt-in EWS root, b += (1 − Z)(b_root − LOO) | **NUMERICAL**: 0.64–0.91x LOO on every reward type at G = 4, 8, 16. Inherits EWS's opt-in status (GAP-E5). |
| ES | Energy-weighted sibling mean, aimed at b*(h) instead of V(h) | **REFUTED** as a fix: 1.346 vs 1.302 on the exact adversary; E9 late 1.007 vs 0.998. |
| T1-data | Per-node data-driven credibility from the other samples' variance decomposition: `k_hat = sig2/tau2`, `tau2 = max(0, (b_in − b_out)² − sig2(1/n + 1/m))` (lit4's ANOVA criterion; the builder's James–Stein scaffold) | Exactness **PROVEN** (reads τ_{−g} only; tested < 1e-11, and 1e-16 by exhaustive enumeration at G = 8). **Not shipped** (NUMERICAL). With no floor it loses (G = 8 late 1.029, real 1.029). With `k_hat ≥ 1` it beats fixed k = 2 by only 1.7–2.5 % on early at equal late, is ~1 % worse on real, and has a **worse** exact worst case (1.46x vs 1.30x). It also needs an extra R² pass. §6c. |
| GAP-E11-1 | O(H·G) closed form for the ancestor-fallback rule (default) | **GAP**. Its risk is exact only by enumeration / quadratic form. A divergence-depth multinomial extension is straightforward but not done. |
| GAP-E11-2 | Shared parameters (LLMs): cross-history covariances | **GAP**. E11.2/E11.3 are exact for disjoint blocks only. E11.1 holds in general. |

### 1. Setting and the rule

THM-E2 §1 notation. G i.i.d. trajectories per context, `ghat = (1/G) Σ_g Σ_t (R_g − b_{g,t}) s_{g,t}`. For sample g at step t
(history `h = z_{g,<t}`):
* `In_g` = the other samples whose trajectory passes through h; `n = |In_g| = N(h) − 1`.
* `Out_g` = the other samples that do not pass through h; `m = G − 1 − n`.
* `b_in = mean_{In} R`, `b_out = mean_{Out} R`, `LOO = (n b_in + m b_out)/(G − 1)`.

**BLUP credibility baseline** (Bühlmann credibility with the generalised-least-squares (GLS) pooled mean, from the random-effects model `V(h) ~ (μ, τ²)`, `k = σ²/τ²`):

    Z  = n/(n + k),   zb = 1 − Z = k/(n + k),   D = n·zb + m
    b  = Z·b_in + (1 − Z)·μ̂,   μ̂ = (n·zb·b_in + m·b_out)/D          # GLS pool of b_in (n_eff = nk/(n+k)) and b_out
       = X_in·[1/(n+k) + zb²/D] + X_out·[zb/D]                        # X = sums over the other samples
    (+ zb·(b_root − LOO)  if a non-LOO root baseline is supplied)

Limits:
* k = 0 gives `b_in` (tree TD).
* k = ∞ gives LOO.
* m = 0 (all samples share h) gives LOO exactly, for every k.
* n = 0 gives LOO (node-local) or the parent's baseline (**ancestor fallback, the default**, as in impl/e9 `tree_td`).

The per-sample weights sum to 1, so constant rewards give the zero update for every k (§2, test).

### 2. Theorem E11.1 (exact unbiasedness)

**Statement.** Let `b_{g,t} = Σ_{j≠g} W_t[g,j] R_j + c_{g,t}`, where `W_t[g,·]` and `c_{g,t}` are measurable with respect to
`σ(z_{g,<t}, τ_{-g}, other contexts, exogenous randomness)`. Then `E ghat = ∇J`. This covers the BLUP rule for every
`k ≥ 0` that does not read this group's rewards, either fallback, the hard switch, any target t from other contexts, and
`c = zb·(b_root − LOO)` for any b_root built from τ_{-g} and other contexts.

**Proof.**
1. The weights depend on which other samples share g's prefix, on their counts, and on k. That set is fixed by `z_{g,<t}` and `τ_{-g}`.
2. The sums `X_in`, `X_out = X_0 − X_in` and `X_0` read only other samples.
3. Lemma 0 of THM-E2 with c ≡ 1 applies. ∎

**Formats.** In impl form every addend is a tau_g-free sum (impl/e9 `tree_pairs`), so the rounded baselines are again
functions of τ_{-g} only, and exactness survives rounding in b32 / e7 / f7.

**Caveats.**
* A per-node k computed from this group's rewards, for example node-level ANOVA on all samples through the node, reads R_g and is NOT covered.
* Equally NOT covered is any k that reads features of the current radix tree beyond cnt of the node actually read: the depth of the lower end of an edge, the number of children, leaf status. Those depend on g's own current or future tokens (cx4's kill, E11.1-k).
* Safe per-step inputs: cnt(h) = 1 + #others sharing g's history, the history depth \|h\| = t, the policy p(·\|h), other contexts, earlier iterations.
* In the radix per-node layout, where one k serves every position of an edge, the safe class is k[w] = f(cnt[w], G, exogenous).

Tests: `test_e11_exact_unbiasedness_all_rules`, `test_e11_nonlinear_root_baseline_keeps_exactness`,
`test_e11_limits_and_shift_invariance`.

### 3. Theorem E11.2 (exact per-history risk, node-local rules)

**Assumptions.** Disjoint parameter blocks per history (tabular; the E9 ablation world). The rule is node-local:
`b_g = w_in(n)·Σ_{In_g} R + w_out(n)·Σ_{Out} R` with `n·w_in + m·w_out = 1`. This covers LOO, BLUP with LOO at n = 0, tree TD with a LOO fallback, and the hard switch.

**Per-history quantities.**
* `π_h`, `V_h`, `σ_h² = Var(R | h ⊑ τ)`.
* `V̄_h = (J − π_h V_h)/(1 − π_h)` and `σ̄_h²`: mean and variance of R given h ⋢ τ.
* `κ_h = E[|s_t|² | h]`, `c_h = E[R|s_t|² | h]`, `a_h = E[R²|s_t|² | h]`.
* `b*_h = c_h/κ_h`.
* `ι_h = a_h − c_h²/κ_h`: the score-weighted reward variance, which does not depend on the rule.
* `∇_h = E[R s_t | h]`: the local field.

**Statement.**

    MSE = E|ghat − ∇J|² = Σ_h r_h,
    r_h = (π_h/G)·E_n[ ι_h + κ_h((β(n) − b*_h)² + v(n)) ] + ((G−1)/G)·π_h²·E_{n'}[1 + w_in(n')²]·|∇_h|² − π_h²|∇_h|²,

* `n ~ Bin(G−1, π_h)` and `n' = 1 + Bin(G−2, π_h)`.
* `β(n) = n·w_in·V_h + m·w_out·V̄_h` is the mean of the baseline.
* `v(n) = n·w_in²·σ_h² + m·w_out²·σ̄_h²` is its variance.

**Proof.**
1. **Block decomposition.** With disjoint blocks, `s_{g,t}·s_{g',t'} = 0` unless `h_{g,t} = h_{g',t'}`. Equal histories force t = t'. Also `∇J = Σ_h π_h ∇_h` block by block. So the MSE is Σ_h of the block errors, and each block is unbiased (Lemma 0).
2. **Diagonal terms.** Fix g at h with counts (n, m). By exchangeability, the in-node others are i.i.d. from `p(·|h ⊑ τ)` and the out-node others are i.i.d. from `p(·|h ⋢ τ)`. Both are independent of g's continuation, so b_g is independent of `(R_g, s_{g,t})`. Hence `E[(R_g − b)²|s|² | b] = a − 2cb + κb² = ι + κ(b − b*)²`. Average over b given n: mean β(n), variance v(n). Each g is at h with probability π_h, and given that, `n ~ Bin(G−1, π_h)`.
3. **Pair terms.** Take g ≠ g' both at h, with n' others each. Then `b_g = w·R_{g'} + ρ` and `b_{g'} = w·R_g + ρ`, where ρ (the remaining in-node and out-node samples) is common and independent of both continuations, and `w = w_in(n')`. Given ρ, `(R_g, s_g) ⊥ (R_{g'}, s_{g'})`, each with `E s = 0` and `E[R s] = ∇_h`. Expanding `(R_g − ρ − wR_{g'})(R_{g'} − ρ − wR_g)`, only `(R_g − ρ)(R_{g'} − ρ)` and `w² R_g R_{g'}` survive, giving `(1 + w²)|∇_h|²`. There are `G(G−1)` ordered pairs, both at h with probability π_h², and `n' − 1 ~ Bin(G−2, π_h)`. ∎

**Verification.** `test_e11_closed_form_risk_equals_enumeration`: (seed, G, Lmax) ∈ {(7,4,2), (3,3,3), (11,5,2)},
k ∈ {0, 0.5, 2, ∞}, relative error < 1e-11 (observed ≤ 4e-15). Polarising the closed form reproduces the enumerated Q to 1.5e-15.

**Zero-probability histories.** π(h) = 0 histories contribute r_h = 0. The reference `hist_stats` returned NaN there with exact zero action probabilities (reported by cx4). It now masks them, and `test_e11_closed_form_with_zero_probability_actions` checks the result against enumeration with exact −∞ logits.

**Cost.** O(#histories · G). This allows exact evaluation at G = 32 or 64, where enumeration (T^G) is impossible.

### 4. Corollary E11.3 (exact help/hurt criterion; closes GAP-T2 at the oracle level)

For node-local rules, the rule at h changes only `r_h`. So "use the shrunk baseline at h" helps **iff** `Δ_h < 0`, where

    Δ_h = (π_h κ_h/G)·{ E_n[(β − b*_h)²]_rule − E_n[(β − b*_h)²]_LOO }        (a) target
        + (π_h κ_h/G)·{ E_n[v]_rule − E_n[v]_LOO }                            (b) variance
        + ((G−1)/G)·π_h²|∇_h|²·{ E[w_in(n')²]_rule − 1/(G−1)² }               (c) pair coupling

This is exact, not heuristic. THM-E2 A3's heuristic `(V − b*)² + σ²/(N−1)` vs `(J − b*)² + σ_R²/(G−1)` is missing (c),
the out-node pooling, and the Binomial law of n. The per-history oracle mix of BLUP(k) and LOO has risk exactly
`Σ_h min(r_h(k), r_h(LOO))` (`test_e11_per_history_criterion_is_exact`). The criterion needs population quantities, so it
is an oracle. The practical rule replaces it by a global k (§6) and leaves adaptive k to follow-ups (§9).

**Why tree TD hurts on late rewards (GAP-T2, quantified).** Exact decomposition on the E9 world (B = 64, Lmax = 4).
Entries are the excess over LOO as a fraction of the LOO risk (`decompose.py`):

| world | G | rule | (a) target | (b) variance | (c) coupling | total |
|---|---|---|---|---|---|---|
| early | 8 | tree (k = 0) | −0.211 | +0.044 | +0.021 | −0.146 |
| early | 8 | BLUP k = 2 | −0.133 | +0.001 | +0.004 | −0.128 |
| early | 16 | tree | −0.292 | +0.042 | +0.020 | −0.230 |
| early | 16 | BLUP k = 2 | −0.227 | +0.005 | +0.005 | −0.217 |
| late | 8 | tree | −0.031 | **+0.124** | **+0.044** | **+0.137** |
| late | 8 | BLUP k = 2 | −0.027 | +0.016 | +0.009 | −0.003 |
| late | 16 | tree | −0.041 | **+0.113** | **+0.043** | **+0.114** |
| late | 16 | BLUP k = 2 | −0.045 | +0.023 | +0.011 | −0.011 |

Reading:
* With late-decided rewards V(h) ≈ J, so there is no target gain to collect.
* The deep decision nodes carry the local field |∇_h|² but have few siblings. Tree TD pays the full sibling-mean variance (b) and the pair coupling (c): at n' = 1 the sibling's reward enters with weight 1, so the coupling term doubles.
* BLUP shrinks (b) by 5–8x and (c) by 4–5x, and keeps 63–100 % of the target gain.

### 5. Worst cases (honest)

**Per-model certificate (E11.2').** For a fixed policy and G, `sup_R MSE_rule/MSE_LOO` over all real reward tables is the
largest generalised eigenvalue of `(Q_rule, Q_LOO)` on the complement of the constants. Both forms vanish on constants,
so the ratio is shift and scale invariant and binary or [0,1] tables are not more restrictive.

E9 Lmax = 3 world, G = 4, exact, worst and best over its 8 contexts:

| rule | early | late | endog | real | sup_R (worst ctx) | inf_R (best ctx) |
|---|---|---|---|---|---|---|
| tree (ancestor fb) | 0.945 | 1.173 | 1.011 | 1.105 | 1.499 | 0.583 |
| hard switch n* = 2 | 0.992 | 1.032 | 0.998 | 1.012 | 1.174 | 0.847 |
| BLUP k = 1 (ancestor fb) | 0.926 | 1.029 | 0.962 | 0.996 | 1.134 | 0.739 |
| BLUP k = 2 | 0.946 | 1.012 | 0.970 | 0.991 | 1.074 | 0.822 |
| BLUP k = 4 | 0.966 | 1.004 | 0.980 | 0.992 | 1.038 | 0.892 |
| BLUP k = 8 | 0.981 | 1.002 | 0.988 | 0.995 | 1.019 | 0.940 |

**Adversarial policies (search; lower bounds on the sup over policies and rewards; K = 2, Lmax = 3; node-local rules; `adv_search.py`):**

| G | tree (k = 0) | k = 1 | k = 2 | k = 4 | k = 8 |
|---|---|---|---|---|---|
| 4 | 1.61 | 1.18 | 1.10 | 1.06 | 1.03 |
| 8 | 1.92 | 1.41 | **1.30** | 1.16 | 1.07 |
| 16 | 2.29 | 1.56 | 1.59 | 1.42 | 1.19 |
| 32 | 2.28 | 2.27 | 1.92 | 1.75 | 1.42 |

The G = 8, k = 2 adversary is confirmed by exhaustive multiset enumeration: 1.2985 node-local, 1.3017 ancestor fallback, tree 1.993.
It is pinned in `test_e11_adversary_certificate`.

**Correction (found by cx4).** An earlier version of this section said MC was unreliable here, because 20k replicates gave
1.09 and the table supposedly loads on trajectories of probability about 1e-4. **That was wrong.** It was a tooling bug:
`adv_search.ctx_logits` rebuilt p and S for the adversarial logits but kept the original policy's sampling cdf, so
`c.sample()` drew from the wrong policy. With the cdf fixed, MC with 20k replicates gives **1.3009 (node-local) and
1.3041 (ancestor)**, against exact 1.2985 / 1.3017, and the table loads on trajectories with p = 0.43 and 0.41. Only MC on
`ctx_logits` contexts was affected: the `energy_test.py` adversary lines and that one statement. Every adversary number
reported here comes from exact enumeration or the closed form. The MC numbers in §6 use E9 / `Ctx` contexts, whose cdf is
correct, and MC matches the closed form there to 0.1 % (0.9012 vs 0.9018, 1.0069 vs 1.0073).

**Mechanism.** The excess is almost all term (a): +0.286 of +0.298 at G = 8. At the losing histories, V(h) and the
gradient-optimal `b*(h) = E[R|s_t|²|h]/E[|s_t|²|h]` lie on opposite sides of J. For example h = (0,1) has V = 0.054,
b* = 0.803 and J = 0.502. A rare high-score-energy token carries the other reward, so any baseline that estimates V(h),
whether sibling mean, BLUP or tree, moves away from b*. Weighting siblings by their own step energy does not fix this at
small n, because the rare token is seldom among the siblings (row ES of §0).

**Policy-computable bound.** By Cauchy–Schwarz, `|b*_h − V_h| = |Cov_{z~p(·|h)}(Q(h,z), e(z))|/κ_h ≤ σ_Q(h)·CV_e(h)`,
where `e(z) = |s(h,z)|²`. `CV_e` depends only on the policy at h, so a guard built on it reads no rewards and stays exact.
This is follow-up F1.

**Growth with G.** For fixed k the worst case grows with G. In terms (a) and (b) the in-node weight `≈ 1/(1+k)` at
n = 1 meets an LOO weight of `1/(G−1)`. Keeping the worst case bounded uniformly in G needs `k ∝ G`, which removes the gain.

### 6. Numbers (MSE / MSE_LOO, target ∇J; (i)–(v) E9 world, (vi) other realistic late-decided batches)

The MC rows use the same M as E9 §5, whose SE was < 0.5 % per entry. Ratios use common random numbers: the policies are shared by all reward types, and all estimators see the same samples. The MC agrees with the exact closed form to 0.1 % (§5).

**(i) Default rule (BLUP, ancestor fallback, LOO root) vs tree TD and EWS.** Direct MC, B = 64, Lmax = 4, 2000 replicates
(`mc_ews_root.py`).

| estimator | G | early | late | endog | real |
|---|---|---|---|---|---|
| tree TD, LOO root (impl/e9) | 4 | 0.928 | 1.147 | 1.115 | 1.113 |
| **BLUP k = 2, LOO root** | 4 | 0.939 | 1.003 | 0.994 | 0.993 |
| tree TD | 8 | 0.815 | 1.181 | 1.100 | 1.119 |
| **BLUP k = 2** | 8 | **0.837** | **1.000** | 0.966 | 0.970 |
| tree TD | 16 | 0.739 | 1.141 | 1.029 | 1.059 |
| **BLUP k = 2** | 16 | **0.752** | **0.991** | 0.931 | 0.942 |
| EWS v2.2 (opt-in) | 4 / 8 / 16 | 0.718 / 0.859 / 0.904 | 0.686 / 0.824 / 0.866 | 0.821 / 0.900 / 0.929 | 0.808 / 0.883 / 0.907 |
| tree + EWS root | 4 / 8 / 16 | 0.660 / 0.706 / 0.678 | 0.953 / 1.094 / 1.090 | 1.027 / 1.076 / 1.023 | 1.012 / 1.086 / 1.041 |
| **BLUP k = 2 + EWS root** | 4 / 8 / 16 | **0.638 / 0.697 / 0.670** | 0.716 / 0.859 / 0.906 | 0.842 / 0.903 / 0.902 | 0.819 / 0.888 / 0.895 |
| BLUP k = 4 + EWS root | 4 / 8 / 16 | 0.662 / 0.739 / 0.713 | 0.698 / 0.836 / 0.880 | 0.830 / 0.894 / 0.897 | 0.808 / 0.875 / 0.883 |

**(ii) Exact closed form, node-local BLUP (LOO at n = 0), B = 64, Lmax = 4 (`closed_risk`; k = 0 is tree with a LOO fallback).**

| G | k | early | late | endog | real |
|---|---|---|---|---|---|
| 4 | 0 / 1 / 2 / 4 | 0.949 / 0.940 / 0.957 / 0.973 | 1.103 / 1.011 / 1.002 / 0.999 | 1.084 / 1.001 / 0.995 / 0.995 | 1.078 / 0.998 / 0.994 / 0.994 |
| 8 | 0 / 1 / 2 / 4 | 0.854 / 0.842 / 0.872 / 0.910 | 1.137 / 1.015 / 0.997 / 0.992 | 1.069 / 0.974 / 0.968 / 0.973 | 1.080 / 0.979 / 0.971 / 0.974 |
| 16 | 0 / 1 / 2 / 4 | 0.770 / 0.756 / 0.783 / 0.829 | 1.114 / 1.010 / 0.989 / 0.980 | 1.012 / 0.938 / 0.932 / 0.940 | 1.035 / 0.952 / 0.943 / 0.946 |
| 32 | 0 / 1 / 2 / 4 | 0.708 / 0.697 / 0.714 / 0.751 | 1.068 / 0.997 / 0.979 / 0.969 | 0.951 / 0.904 / 0.899 / 0.906 | 0.979 / 0.925 / 0.916 / 0.918 |

Oracle headroom (same world). The global per-depth k oracle gives early 0.748 and late 0.977 at G = 16. The per-history
oracle (E11.3) gives 0.704 and 0.960. So a better k could buy up to about 10 % more MSE (follow-up F2).

**(iii) Families, MC per-depth quadratic forms, B = 16, Lmax = 4, 20k replicates per context (`run_mc_q.py`, `read_mc.py`).**
"nest" is the hierarchical recursion `b_t = (X_t + k·b_{t−1})/(n_t + k)`; "sw2" is the hard switch.

| G | rule | early | late | endog | real |
|---|---|---|---|---|---|
| 8 | tree / sw2 | 0.808 / 0.866 | 1.188 / 1.077 | 1.098 / 1.036 | 1.110 / 1.042 |
| 8 | BLUP k = 1 / 2 / 4 | 0.797 / 0.836 / 0.886 | 1.023 / 0.999 / 0.990 | 0.973 / 0.964 / 0.969 | 0.978 / 0.966 / 0.970 |
| 8 | nest k = 2 / 4 / 8 | 0.804 / 0.839 / 0.885 | 1.028 / 1.004 / 0.994 | 0.976 / 0.967 / 0.971 | 0.982 / 0.970 / 0.972 |
| 16 | tree / sw2 | 0.715 / 0.727 | 1.140 / 1.071 | 1.018 / 0.982 | 1.042 / 1.004 |
| 16 | BLUP k = 1 / 2 / 4 | 0.709 / 0.744 / 0.801 | 1.014 / 0.989 / 0.978 | 0.933 / 0.926 / 0.935 | 0.945 / 0.934 / 0.939 |
| 16 | nest k = 2 / 4 / 8 | 0.708 / 0.740 / 0.791 | 1.015 / 0.992 / 0.982 | 0.932 / 0.926 / 0.934 | 0.947 / 0.937 / 0.941 |

BLUP and nest have nearly the same frontier. BLUP is kept because m = 0 nodes give LOO exactly and its node-local version
has the closed form E11.2. Hard switch, node-local, exact closed form, G = 16, late: n* = 1, 2, 3, 4, 6 give 1.114, 1.046,
1.020, 1.009, 1.002, with early 0.770, 0.805, 0.848, 0.887, 0.944. Every threshold is dominated by BLUP.

**(iv) Mixture worlds** (contexts get different reward types; `mixtures.py`; same B = 16 forms).

| G | rule | early/late alternating | 1 early : 3 late | all four round-robin | 3 early : 1 late | per-context max late |
|---|---|---|---|---|---|---|
| 8 | tree | 1.007 | 1.110 | 1.057 | 0.900 | 1.287 |
| 8 | **BLUP k = 2** | **0.920** | **0.965** | **0.944** | **0.873** | **1.041** |
| 8 | BLUP k = 4 | 0.940 | 0.969 | 0.956 | 0.910 | 1.017 |
| 16 | tree | 0.932 | 1.050 | 0.978 | 0.818 | 1.249 |
| 16 | **BLUP k = 2** | **0.870** | **0.938** | **0.901** | **0.802** | **1.060** |
| 16 | BLUP k = 4 | 0.892 | 0.942 | 0.916 | 0.842 | 1.029 |

**(v) Single-context exact** (`test_e11_late_loss_is_cut_not_removed`, K = 2, Lmax = 2, seed 7, G = 4; ancestor fallback):

| rule | tree | sw2 | BLUP k = 2 | BLUP k = 4 |
|---|---|---|---|---|
| early | 0.7723 | 0.9694 | 0.9004 | 0.9396 |
| late | 1.1415 | 1.0208 | 1.0095 | 1.0033 |

**(vi) Outside the E9 world: the batch-level late loss (cx4, `kills/KILL-E11-batch-late-no-loss.md`; T3-late REFUTED).**
Batches have 16 contexts with heterogeneous stop logits (as in `make_world`) and binary rewards decided by the last token.
All values are exact (enumeration or E11.2), MSE / LOO for the batch.

| world | G | reward | BLUP k = 2 | BLUP k = 4 | tree TD | source |
|---|---|---|---|---|---|---|
| K = 2, Lmax = 2, standard-normal logits, stop shift −2.0 ± 0.75 | 8 | last token == 1 | **1.0366** (15/16 contexts lose; median 1.031, max 1.082) | — | 1.16 | cx4, through impl/e11 at its defaults |
| K = 2, Lmax = 3, logit scale 0.5, stop shift −1.5 ± 0.75 | 8 | last == 1 / last == 0 / parity | **1.0516 / 1.0505 / 1.0375** (16/16 lose) | 1.023 / 1.023 / 1.015 | 1.30 (last == 1) | cx4, ancestor fallback, all 319,770 multisets |
| same (my reproduction, node-local E11.2) | 8 | last == 1 / parity | 1.0493 / 1.0336 | 1.0226 / 1.0132 | 1.2993 / 1.2483 | `f2_select.py` worlds |
| same | 16 | last == 1 / parity | **1.0659** / 1.0431 | 1.0343 / 1.0189 | 1.2375 / 1.1880 | same |
| breadth scan, 5 (K, Lmax) shapes up to Lmax = 5, scales 0.5–1.5, 3 stop shifts, 4 late tables | 8 / 16 | late | 77 % of batches lose at G = 8; 17 % exceed 1.03 (worst 1.049); at G = 16, 29 % exceed 1.03 (worst 1.066) | worst 1.023 / 1.034 | 1.16–1.30 | cx4, E11.2 |

**Mechanism** (§4 decomposition).
* With last-token rewards V(h) ≈ J on every non-final history, so the target term (a) is near zero.
* The variance and pair-coupling terms (b) + (c) are 4–8x smaller than tree TD's but positive, and they win.
* The E9 world happens to keep (a) just negative enough to balance them.
* Longer trajectories and flatter policies move |∇J| to the final step and tip the batch into a loss.

**Conclusion.** Fixed k = 2 is NOT loss-free on late-decided workloads. It loses 0–5 % at G = 8 and up to 7 % at G = 16 on realistic batches. k = 4 halves that, and F2 (§6d) removes it at batch level.

### 6c. Data-driven per-node selection from the other samples (`plugin_mc.py`, exact adversary by enumeration)

For sample g at history h:
* `sig2`: the pooled within variance of the other samples around their in-node and out-of-node means.
* `tau2 = max(0, (b_in − b_out)² − sig2(1/n + 1/m))`: the method-of-moments estimate of `(V_h − V̄_h)²`.
* `k_hat = max(sig2/tau2, k_min)`, then `Z = n/(n + k_hat)`. `tau2 = 0` gives LOO. The baseline uses the BLUP weights with the ancestor fallback.

The rule reads only τ_{−g}, so it is exactly unbiased (`test_e11_reward_reading_plugin_is_exact_but_not_safe`).

E9 world, B = 16, Lmax = 4, 20k replicates per context, common random numbers:

| G | rule | early | late | endog | real |
|---|---|---|---|---|---|
| 8 | fixed BLUP k = 2 (default) | 0.836 | 0.999 | 0.964 | 0.966 |
| 8 | plug-in, no floor | 0.796 | **1.029** | 1.005 | **1.029** |
| 8 | plug-in, k_hat ≥ 0.5 | 0.794 | 1.004 | 0.973 | 0.992 |
| 8 | plug-in, k_hat ≥ 1 | 0.811 | 0.991 | 0.962 | 0.974 |
| 8 | plug-in, k_hat ≥ 2 | 0.846 | 0.984 | 0.961 | 0.967 |
| 16 | fixed BLUP k = 2 | 0.744 | 0.989 | 0.926 | 0.934 |
| 16 | plug-in, no floor | 0.716 | **1.009** | 0.956 | 0.980 |
| 16 | plug-in, k_hat ≥ 1 | 0.727 | 0.988 | 0.928 | 0.945 |
| 16 | plug-in, k_hat ≥ 2 | 0.758 | 0.978 | 0.927 | 0.938 |

Exact adversary (pinned G = 8 instance, all 319,770 multisets; exact bias ≤ 2e-16 for every rule): LOO 1, fixed k = 2
**1.302**, plug-in no floor **1.879**, `k_hat ≥ 1` **1.464**, `k_hat ≥ 2` 1.299.

Reading:
* The plug-in sees a large `tau2` exactly where V(h) is far from V̄(h). On the adversary that is where `b*(h)` is on the other side, so it shrinks less where it should shrink more. This is the E5 lesson again: a reward-reading shrinkage rule is exact but gets beaten adversarially.
* Its typical-case gain over fixed k is within 2.5 %, below the follow-up bar. It is recorded, not shipped.

### 6d. F2: cross-fitted batch k (`f2_select.py`, `f2_select_b64.py`; repairs the T3-late kill at batch level)

**Rule.** All rules in the family are exactly unbiased, so for context q', `E|ghat_{q'}(k)|² = MSE_{q'}(k) + |∇J_{q'}|²`,
and the second term is the same for every k. The realised squared norms of the other contexts are therefore unbiased
risk-difference estimates. Choose

    k_hat_q = argmin_{k ∈ {1, 2, 4, 8, 16, ∞}} Σ_{q' ≠ q} |ghat_{q'}(k)|².

k_hat_q is independent of context q's samples, so E11.1 applies (`test_e11_crossfit_k_selection_exclusive_exact_inclusive_biased`).

**Evaluation.** Node-local BLUP. `risk_q = Σ_k P(k_hat_q = k)·r_q(k)`, with r_q exact (E11.2) and the law of k_hat_q
simulated from the other contexts (2000–3000 groups per context).

| world (MSE / LOO, batch) | G | B | F2 selected | fixed k = 2 | fixed k = 4 | best fixed k (oracle) |
|---|---|---|---|---|---|---|
| E9 early | 8 | 16 / 64 | 0.844 / **0.842** | 0.871 / 0.872 | 0.910 | 0.841 / 0.842 |
| E9 late | 8 | 16 / 64 | 0.9995 / 0.996 | 0.997 / 0.998 | 0.991 | 0.991 |
| E9 endog | 8 | 16 / 64 | 0.983 / 0.974 | 0.970 / 0.968 | 0.974 | 0.970 / 0.968 |
| E9 real | 8 | 16 / 64 | 0.979 / 0.976 | 0.967 / 0.971 | 0.972 | 0.967 / 0.971 |
| E9 early/late alternating | 8 | 16 / 64 | 0.944 / 0.929 | 0.937 / 0.932 | 0.952 | 0.932 / 0.926 |
| cx4-type batch, last token == 1 | 8 | 16 / 64 | 1.009 / **1.002** | **1.049 / 1.050** | 1.023 | 1.000 (LOO) |
| cx4 batch, parity late | 8 | 16 | 1.008 | 1.034 | 1.013 | 1.000 |
| cx4-type, early / last==1 alternating | 8 | 16 / 64 | 0.950 / 0.952 | 0.934 / 0.946 | 0.947 | 0.934 / 0.946 |
| E9 early | 16 | 16 | 0.748 | 0.778 | 0.827 | 0.747 |
| E9 late / endog / real | 16 | 16 | 0.989 / 0.948 / 0.949 | 0.987 / 0.932 / 0.936 | 0.979 / 0.941 / 0.942 | 0.979 / 0.932 / 0.936 |
| cx4 batch, last==1 / parity | 16 | 16 | **1.008 / 1.006** | **1.066 / 1.043** | 1.034 / 1.019 | 1.000 |

Reading:
* On these (homogeneous) batches F2 tracks the best fixed k of the batch. It removes the batch-level late loss (≤ 0.9 % at B = 16, 0.2 % at B = 64) and gains 3–4 % on early-decided batches over fixed k = 2.
* Its price is selection noise on intermediate batches: +1–1.7 % vs fixed k = 2 at B = 16, ≤ +0.6 % at B = 64.
* It cannot fix per-context losses inside a mixed batch, because there is one k per batch.
* ~~Recommended as the opt-in "auto-k" for B ≥ 32.~~ **Withdrawn after cx4's loud-context kill** (below). Fixed k = 2 stays the default.

**Loud-context kill (cx4, `kills/KILL-E11-f2-loud-context.md`, registered as E11-K4; reproduced by `f2_loud.py`, node-local). F2 is exact but unsafe on mixed batches. Not shipped; follow-up E16 requires a per-context guard.**
* Batch: B − 1 copies of a nearly solved early prompt (K = 2, Lmax = 2, good root token +6, J = 0.999) plus one loud late prompt (seed 9014, stop shift −3, R = [last == 1], J = 0.52). G = 8.

| B | F2 | k = 1 | k = 2 | k = 4 | k = 8 | k = 16 | LOO | P(k_hat) over contexts |
|---|---|---|---|---|---|---|---|---|
| 32 | **1.1447** | 1.1423 | 1.0899 | 1.0508 | 1.0267 | 1.0136 | 1.000 | k = 1: 0.286, LOO: 0.649 |
| 64 | **1.1178** | 1.1140 | 1.0718 | 1.0404 | 1.0212 | 1.0108 | 1.000 | k = 1: 0.285, LOO: 0.648 |

* The loud prompt carries almost all of the batch risk.
* Its k is chosen by the quiet majority, whose consistent small preference for k = 1 wins. Every quiet prompt's k is chosen with the loud prompt in its criterion, which pushes them to LOO.
* So the one context that matters gets the worst k. cx4's variants (one late prompt with Lmax 3–6 among 31 solved prompts) give 1.021–1.076 at B = 32.
* Fixed k = 2 also loses here (1.090 / 1.072): this is the batch-late kill again, concentrated in one context.

**Repair directions (each needs its own exactness proof and attack; none is claimed here).**
1. A per-sample LOO fallback when the context's leave-one-out loudness (read from τ_{−g} only) exceeds a multiple of the other contexts' typical loudness, as EWS v2's energy fallback does.
2. A leave-one-sample-out inclusive criterion, `k_g = argmin_k [Σ_{q'≠q} S_{q'}(k) + S_{q,−g}(k)]`, where `S_{q,−g}` is the surrogate norm of context q's estimator rebuilt without sample g. It is measurable for g, and it lets the dominant context weigh in on its own k.

**Spec for an implementation (not sent to the builder; the lead decides).**
* The selector needs `|ghat_{q'}(k)|²` per context. In an LLM, use the logit-space surrogate: the gradient w.r.t. each position's logits, `Σ_g A_{g,t}(e_{z_g} − p_h)`. In the tabular world this is `G·|ghat_q|` exactly. In an LLM it is a proxy, but exactness is unaffected, because k_hat_q never reads context q.
* Per context and k, from the node form `cf_k, cr_k` (already ×1/G):

      S_q(k) = Σ_{branching u} [ Σ_{c child of u} a_c² − 2 A_u Σ_c a_c p_u(z_c) + A_u² C_u ]  +  Σ_v (G_q cr_k[v])² E_v
      a_c = G_q cf_k[c],   A_u = Σ_c a_c,   C_u = Σ_z p_u(z)²   (collision probability at u),
      E_v = Σ_{interior positions j of edge v} (1 − 2 p_j(z_j) + C_j)  (k-independent; one pass over tokens)

* Criterion: `Σ_{q'≠q} S_{q'}(k)/G_{q'}²`, which equals `Σ |ghat_{q'}(k)|²` in the tabular world. Verified through the shipped impl's `cf, cr` on 30 `build_radix` trees × 3 k: `S_q = G²|ghat_q|²` to **5.5e-15** (`check_f2_surrogate.py`).
* Exclusive sums over contexts must use prefix/suffix scans (as impl/e5), not total − own. A rounding residue of own could flip a near-tied argmin and leak tau_q.
* Cost: |grid| = 6 evaluations of the O(#pairs) BLUP pass, plus O(#nodes) per k.

### 6b. Prior art (opened by lit4; cached in `scratch/coord-3/wave4/lit/dl/`) and how E11 relates

* **RTMC, arXiv 2604.11037, eq. (11)** is the closest published constant.
  * Rule: `V'(s) = (n V + n_prior V_prior)/(n + n_prior)`, with `n_prior = 2` and `V_prior` the group success rate. That is the "flat k = 2" form.
  * It is **self-inclusive**, so it carries the KILL-E2 K4 reweighting `w_G(pi)`. Their "unbiased per-step advantage" claim is false.
  * E11's BLUP is the leave-one-out version with a GLS pool and is exactly unbiased (E11.1).
* **TriGRPO, arXiv 2611.02706, eq. (10)** shrinks toward an EMA task-type prior. That prior is predictable, so it is exact, but it is a cross-context target. By T2-x it breaks shift invariance, the K1 exposure.
* **BPO, arXiv 2607.14171, Thm 4.3.** `Var(A_BPO) = Var(A_RLOO) - K/(K-1) Var(V(s_t))`.
  * This is the variance of a scalar advantage, not gradient MSE, so it misses terms (a) (b* vs V) and (c) (pair coupling) of E11.3.
  * lit4 verified a selection bias by exact enumeration (`lit/checks/bpo_selection_bias.py`): entropy-selected forks on the backbone's realised continuation give block cosine -0.23.
* **TRACE, arXiv 2606.11119, Prop. 2.** `Var(V(s_t)) = V0(1 - V0) - E[V_t(1 - V_t)]` (binary R).
  * The between-node variance is the quadratic variation resolved by depth t. It is the population form of the tau² that the plug-in of §6c estimates.
* **"Luck Is Not Skill", arXiv 2609.24144, Prop. 3.** Lower reward-contrast variance can raise gradient variance (2.2x in their bandit). This is the published analogue of E11.3(a): the gradient-optimal target is the score-weighted `b*`, not `V`, and the E11 adversary is built on exactly this.
* **Gradient-identical to flat GRPO** (lit4): TreeAdv, ARPO-soft and SPO-tree (inclusive parent mean, a constant factor). The E2 A1 regrouping identity explains why these change nothing.

### 7. Copy-paste specification (sent to `builder`)

```python
K_CRED = 2.0      # BLUP credibility prior weight; 0 -> impl/e9 tree_td bitwise, inf -> LOO; 4.0 for late-heavy workloads
G_MIN_CRED = 8    # optional guard (builder's call): G < 8 -> LOO everywhere (gain at G = 4 is ~6 % early, ~0 elsewhere)

# per pair (g, node w), n = cnt[w] - 1 >= 1, m = G_g - 1 - n, X_in = X(g, w), X_out = X0[g] - X_in (both tau_g-free)
zb = k / (n + k); D = n * zb + m
b  = X_in * (1.0 / (n + k) + zb * zb / D) + X_out * (zb / D)  (+ zb * (b_root[g] - X0[g] / (G_g - 1)) if b_root given)
# first token of edge v: w = parent(v) (b_root if parent is a root); further tokens: w = v if cnt[v] >= 2 else = bF
# node form: cf = bincount(pv, Af / G), cr = bincount(pv, Ar / G)   # cr != 0 on shared unary steps when k > 0
```

**Invariant for k (corrected after cx4's kill).** In the radix layout, k may be a scalar or a per-node array k[w] = f(cnt[w], G, other contexts, earlier iterations). It must never read this group's rewards, and never the depth / #children / leaf status of radix nodes: those read g's own current or future tokens and are biased (E11.1-k). A per-position form may also use the history depth \|h\| and the policy at h.

**Inputs.** Same as impl/e9 `tree_td`: radix forest in pre-order, `leaf[g]`, rewards R, optional `b_root`, fmt.

**Complexity.** One elementwise pass over the (sample, node) pairs that impl/e9 already builds: at most 40 flops and
3 extra floats (24 bytes) per pair. There is no extra pass over tokens and no host synchronisation. In the THM-E2 A7
balanced design (n = 8, L = 64, d = 32), each sample has 2 radix pairs:

| N | 1024 | 2048 | 4096 | 8192 | 16384 | 32768 |
|---|---|---|---|---|---|---|
| extra flops (≤ 80 N) | 81 920 | 163 840 | 327 680 | 655 360 | 1 310 720 | 2 621 440 |
| extra bytes (48 N) | 49 152 | 98 304 | 196 608 | 393 216 | 786 432 | 1 572 864 |
| e9 tree flops (A7 table), for scale | 41 988 | 83 972 | 167 940 | 335 876 | 671 748 | 1 343 492 |

These are scalar costs, negligible next to one forward pass (A7: tree 16 µs at N = 1024). The token column (43.75 %
saved) is unchanged, so there is no regression at N = 1024 in tokens or model FLOPs.

### 8. Files

All under `scratch/coord-3/wave4/e11/`:
* `e11_core.py`: rules, exact enumeration, MC quadratic forms, closed form E11.2, polarisation.
* `run_mc_q.py`, `read_mc.py`, `mixtures.py`, `decompose.py`, `adv_search.py` (cdf bug fixed), `mc_ews_root.py`, `energy_test.py` (its adversary MC lines predate the cdf fix and are superseded by exact enumeration), `plugin_mc.py`, `f2_loud.py`.
* Raw outputs in `out/`: `QD_L4_G{8,16}_B16_M20000.pkl`, `adv_search.json`, `mc_ews_root.json`, logs.
* `test_e11_switch.py`: 13 tests, about 1.5 s.
* `check_f2_surrogate.py`: verifies the F2 logit-space surrogate formula through impl/e11 (5.5e-15).
* `f2_select.py`, `f2_select_b64.py`: F2 batch-k selection (exact per-context risks E11.2 × simulated law of k_hat); outputs `out/f2_select*.json`.
* `xcheck_impl.py`: independent cross-check of `impl/e11_tree_td_switch.tree_td_cred` (builder) against the flat reference `_e11_weights(pid, 'cred', k)`, token by token, on 40 `build_radix` forests × k ∈ {0, 0.5, 2, 7} × b_root ∈ {LOO, 0.2 + 0.7 LOO²}. Max deviation **4.4e-16** (with `g_min=0`). With the builder's default guard `G_MIN_CRED = 8`, groups with G < 8 return R − LOO on every token, which is verified on 20 forests (2.2e-16).

### 9. Follow-ups (each gated on a measurable gain)

* **F1. Reward-free energy-dispersion guard.**
  * Rule: `k(h) = k0·(1 + c·CV_e(h)²)`, where `CV_e(h)` is the coefficient of variation of `|s(h,z)|² = 1 − 2p_z + Σp²` under `p(·|h)`, read from logits only. Exactly unbiased.
  * Motivation: §5 shows the worst case is the target term, bounded by `σ_Q·CV_e`.
  * Gate: cut the adversarial worst case (1.30 at G = 8, k = 2) by ≥ 20 % while keeping ≥ 90 % of the early gain, i.e. a > 20 % worst-case variance cut.
* **F2 → registry follow-up E16 (batch-level version done in scratch, §6d; killed on mixed batches by E11-K4). E16 must add a per-context guard (§6d repair directions 1–2), with its own exactness proof and an attack on the loud-context instance. Then: per-depth or per-prefix-class selection and the LLM surrogate.**
  * Batch F2 removes the cx4 batch-level late loss (1.050 → 1.002 at B = 64) and matches the best fixed k.
  * Remaining: mixed batches, where one k per batch leaves per-context losses. Select per depth bucket or per prompt class with the same exclusive criterion.
  * Headroom: per-depth oracle early 0.748 vs 0.783 and late 0.977 vs 0.989 at G = 16; per-history oracle 0.704 / 0.960.
  * Gate: ≥ 5 % further MSE cut on mixed batches, and the logit-surrogate selector reproducing the tabular picks on a shared-parameter model (with F3).
* **F3. Shared-parameter validation (GAP-E11-2).**
  * Measure the BLUP gains under a shared-feature softmax policy (cross-history covariances present).
  * Extend E11.2 with the cross-block term if they survive.
  * Gate: the E9 table reproduces within ±0.03.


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
