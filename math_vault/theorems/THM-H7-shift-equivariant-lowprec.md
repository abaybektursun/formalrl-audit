# THM-H7 — Shift-equivariant (1,8,7) advantage pipeline and exact hard decisions for the low-precision E-track estimators

**Problem:** H7 (Track H, priority 1), cross-track precision follow-up of THM-E3 / E5 / E9 Part B. **Coordinator:** `math-swarm-3-stochastic-dynamical`.
**Drop-in implementation:** `impl/h7_shift_equivariant_lowprec.py` (248 lines). It imports `impl/e1`, `impl/e3`, `impl/e5` and `impl/e9` read-only
and modifies none of them.
**Machine verification:** `verify/test_thm_h7_shift_equivariant_lowprec.py`. Parts: the H7 tests (bounds, exact unbiasedness by enumeration,
offset invariance, decision identity across formats on adversarial near-threshold inputs) and `cx4`'s hypothesis fuzz suite for
`impl/e11`, `impl/e13` and `impl/h7`, with two documented strict expected failures.
**JSON cost table:** `benchmarks/h7_lowprec/complexity.json`.

Part A is the full analysis (its §0.1 states every decision precisely and §5 has the verdict table).

## S.1 Specification (copy-paste)

```
shift      c fixed BEFORE the batch (prior value, previous step's pooled mean, or a per-context prior constant in each group);
           store x = store(R - c); run impl/e1 inside-outside LOO (or impl/e5 EWS) on x; A = x - b_x needs no un-shift
store      default correct=True: rn7, correctly rounded binary64 -> (1,8,7) (round-to-odd to binary32, then RN; exact since
           24 >= 8 + 2); used for x = R - c, W, fill - c and the binary64 combination b. correct=False keeps impl/e1's
           rn_1_8_7, which rounds twice for binary64 inputs (band (m, m + ulp32(m)/2] flips) and is bit-identical to impl/e9/e5
decisions  clip flags: TwoSum sign test + tie-safe midpoints CLIP_HI/LO_F7 = 186.5 / -228.5 * 2^-10 (b32 versions in impl)
           covariance gate: score = TwoSum(A lp, A H) from exact products, exact ties -> lower index, count = impl/e3 formula
           truncation flags: binary64 outside a proven error band, interval logs inside; LOG_CBAR_F7 = 176.5 * 2^-8
           staleness guard: exact sign in Q(sqrt2, sqrt3) for ages <= 4;  outlier fallback: integer arithmetic for any stored W
           EWS CI guard: exact rationals;  EWS lambda: exact=True for shift/format-invariant lambda (26-74x cost; opt-in)
cost       shift wrapper: 1 subtraction per sample, wall-time ratio 0.99-1.07 vs impl/e9 at N = 1024..32768 (no regression)
scope      shift invariance: LOO path always; EWS only away from exact ties (default binary64 EWS can flip a hard decision at an
           exact tie, kill H7-K2); exact=True is invariant for every c and format
```

## S.2 Status (full table in Part A §5)

* **Proven:**
  * offset-free relative bound `||A_hat - A|| <= K(rho) ||A||` with exact constant `K(0) = u_s(1 + 1/G_min) + iota + gamma' + O(u^2)`
    (about 2.13u for e7 at `G = 8`; worst err/bound 0.29 over 96 configurations, 0.78 over about 2,400 adversarial cases);
  * exact unbiasedness preserved for a `tau`-free `c` (exact enumeration: 0);
  * a per-sample EWS-path bound;
  * exact clip, gate, truncation, staleness-guard, outlier and CI-guard decisions, identical in b64 / b32 / f7 on stored inputs;
  * the full v2.2 EWS rule in exact rationals equals an independent rational oracle.
* **Measured:** e7 relative error 2.3–2.6e-3 at every offset (0.7, 0.3, 1e3, -5e4) and spread (1e-3, 1e-4). The unshifted pipeline
  gives 0.77–2.8 (e7) and up to 2.5e6 (f7) on the same inputs. A per-context prior reduces the between-context residual from
  0.47 to 2.6e-3.
* **Refuted / corrected:**
  * a batch-dependent `c` is not exactly unbiased (0.13–0.20u);
  * unshifted (1,8,7) relative-L2 parity fails;
  * one global shift cannot remove between-context spread;
  * the FP_E3 e4m3 midpoint 0.1796875 and the truncation midpoint 177.5 * 2^-8 are not tie-safe (corrected to 0.1953125 and
    176.5 * 2^-8);
  * "RN(y) > m <=> y > m" with the codebase's double-rounding store (corrected via `rn7`; kill H7-K1);
  * binary64 EWS shift invariance (kill H7-K2; the exact mode is invariant).
* **Gaps:**
  * the certified fast CI guard (the exact path costs 23x binary64; follow-up H11);
  * the KmaxGuard running mean is a binary64 decision with an error band;
  * pure-f7 gate ranking without binary32 accumulators.

## S.3 Gates
* **Gate 1:** Part A (theorems H7.1–H7.9 with proofs, failing inputs, constants).
* **Gate 2:** the verification file.
* **Gate 3:** Part A §§1.1, 3 and the JSON. Zero regression at `N = 1024`: wall-time ratio 0.99–1.07, and `c = 0` with `correct=False`
  is bit-identical to `impl/e9` / `impl/e5`.
* **Gate 4:** `impl/h7_shift_equivariant_lowprec.py`.

## S.4 Prior art (`notes/coord-3/literature/LIT-E11-E13-H7.md`)
* The shift trick is classical (Chan–Golub–LeVeque condition number); cited, not claimed.
* CIS (arXiv 2609.32444) floors `1 - p` because truncation otherwise "acts on rounding error". A full-pipeline FP8 paper (arXiv
  2609.22870, abstract only) reports clip decisions flipped by quantisation.
* Fair Cast (arXiv 2610.41073) gives a stochastic-rounding cast and an error-feedback accumulator (template for follow-up H11).
* No paper applies shifts, stochastic rounding or midpoint thresholds to reward or advantage pipelines.

## S.5 Refuted claims
* `kills/KILL-H7-midpoint-double-rounding.md` (by `cx4`).
* `kills/KILL-H7-ews-shift-ties.md` (by `cx4`).

---


# Part A — Analysis

*Merged from `scratch/coord-3/wave4/h7/PART_H7.md`.*

## PART H7: shift-equivariant (1,8,7) advantage pipeline and exact hard decisions for the low-precision E-track estimators

Coordinator 3, wave 4, precision analyst `h7-precision`. Problem H7 (priority 1).

| file | content |
|---|---|
| `impl/h7_shift_equivariant_lowprec.py` (248 lines) | shift wrappers around impl/e1, e5 and e9 (imported read-only); midpoint constants; a correctly rounded (1,8,7) store `rn7`; exact-decision helpers, including the full exact EWS v2.2 rule |
| `scratch/coord-3/wave4/h7/test_h7_lowprec.py` | 17 tests, about 1.3 s, pass under 9 random seeds; includes regression tests for both cx4 kills and the bound helper `_h7_loo_shift_bound` |
| `scratch/coord-3/wave4/h7/explore_h7.py` + `explore_h7.json` | every measured number below |

Arithmetic model: FP-E1 §0 (THM-E1 Part B). `fmt` ∈ {b64, b32, e7 = (1,8,7) storage with binary32 ops, f7 = every op rounded to (1,8,7)}. (u_s, u_op) is (2^-53, 2^-53), (2^-24, 2^-24), (2^-8, 2^-24) and (2^-8, 2^-8) respectively. γ_n = nu/(1 − nu).

### 0. Summary

1. **Shift.** Choose c before the batch is drawn: a prior value, the previous step's pooled mean, or a per-context prior. Store x = R − c instead of R, with **one correct rounding** (`rn7`). The LOO and EWS paths then run on the stored x. A is shift invariant in exact arithmetic, so it needs no un-shift; the baseline is recovered as b = b_x + c.
   - The error bound is ‖Â − A‖ ≤ K(ρ)‖A‖, where ρ is an offset-free centring defect (Thm H7.1, Cor H7.2).
   - At ρ = 0 the constant is K = u_s(1 + 1/G_min) + ι + γ' + O(u²). For e7 with real rewards that is (2 + 1/G_min)u.
   - The baseline stays **exactly** unbiased in every format (Thm H7.3).
   - Measured e7 relative error: **2.3–2.6·10^-3 at every offset** (0.7, 0.3, 10^3, −5·10^4) and spread (10^-3, 10^-4). The unshifted pipeline gives 0.77–2.8 (e7) and up to 2.5·10^6 (f7) on the same inputs.
   - Worst err/bound is 0.29.
   - With `correct=False` (impl/e1's double-rounding store) and c = 0, the wrapper is bit-identical to `impl/e9 advantages` and `impl/e5 ews_baseline`.
   - **Both cx4 kills are CORRECTED** (§0.2): the midpoint double rounding (KILL-H7-midpoint-double-rounding) and the EWS tie flips under shifts (KILL-H7-ews-shift-ties). Each has a regression test.
   - **EWS path:** with e5's binary64 coefficients, λ is shift invariant only up to rounding, and rounding decides exact ties in the v2.2 sign test, so λ can jump (cx4: 156 of 1800 (R, c) pairs). With `exact=True`, every EWS coefficient and decision comes from exact rationals on the input (R, W). λ and t are then bitwise identical for every c and every fmt (0 of 1800 pairs differ; worst |ΔA| = 1.8·10^-13), at 26–74× the binary64 cost.
2. **Hard decisions.** Each decision in E1/E3/E5/E9 is either made exact on the stored inputs or given a tie-consistent midpoint threshold:
   - ratio clip and truncation flags;
   - covariance-gate top-k;
   - EWS CI guard;
   - EWS outlier fallback;
   - staleness (cache-law) guard.

   An exact decision is the exact-real decision, so it is identical in b64, b32 and f7 (Thms H7.5–H7.9).
   - The FP_E3 e4m3 hi-clip midpoint is **corrected**: it is not tie-safe.
   - Naive decisions demonstrably flip between formats on adversarial inputs (§2.7).

#### 0.1 Precise statements (requested by cx4)

**The shift c.**
- c is a scalar, or a per-sample array that is constant within each context (the wrapper raises otherwise).
- It must be σ(past)-measurable: fixed before the batch's trajectories are drawn. Allowed sources are a prior value, the previous step's pooled mean `mean(R_prev)`, or a per-context prior such as last epoch's mean or a value-head prediction.
- A c computed from the current batch is allowed numerically, but exactness of unbiasedness fails (H7.3).

**The norm.**
- ‖·‖ is the Euclidean 2-norm over all N samples of the batch.
- The reference is A = R − LOO(R) in exact real arithmetic on the **unrounded** input R (binary64), with A = R − fill for singletons. The bound is stated in that norm.
- For the EWS path (H7.4) the reference is binary64 on the same stored x̃ with the same (λ, t), and the bound is per sample.

**The formats.**
- Storage format S ∈ {b32, F7}; arithmetic `fmt` ∈ {b64, b32, e7, f7} as defined by impl/e1.
- "Exact decision" means the exact-real Boolean on the given finite inputs. It is therefore identical whichever arithmetic evaluates it.

**Each decision: what is compared, against what, and in which arithmetic.**

| decision | compared quantity | threshold / test | arithmetic of the H7 recipe |
|---|---|---|---|
| PPO clip, hi | Δ = lp_new − lp_old (inputs in S) | Δ > `CLIP_HI_F7` = 373/2048 | TwoSum in the caller's arithmetic: b64 or b32 for b32 inputs; b64, b32 or f7 for F7 inputs |
| PPO clip, lo | Δ | Δ < `CLIP_LO_F7` = −457/2048 | same |
| clip on an F7-stored Δ (P-b pipeline) | rn7(Δ) or rn_1_8_7(Δ₃₂) | > `CLIP_HI_F7`, < `CLIP_LO_F7` | exact when the store is a single correct rounding: rn7 from b64 (the H7 store), or rn_1_8_7 from b32. rn_1_8_7 from b64 double-rounds and flips (m, m + ulp₃₂(m)/2] (hi) or [m − ulp₃₂(m)/2, m) (lo) |
| truncation flag | ℓ + log Ĵ (ℓ b32, Ĵ b64) | > log c̄ | b64 outside the band 32u(\|ℓ\| + \|log Ĵ\| + \|log c̄\|); interval arithmetic inside |
| truncation flag on an F7-rounded zl | rn7(zl) | > `LOG_CBAR_F7` | single correct rounding, as above |
| covariance gate | C = A(lp + H) (inputs b32 or F7) | per-shard top-k with index ties, k = ⌊fl64(fraction·n)⌋, and C > ω | canonical pair TwoSum(A·lp, A·H): exact products in b64 (b32 inputs) or in b32 (F7 inputs) |
| cache-law guard | k_j·v_q, with v_q the variance of ℓ/√k over the pool | ≤ σ²_max (binary64 constant, exact value) | exact sign in Q(√2, √3) |
| outlier fallback | n_g·Σ_{h≠g}W_h against r_out(G − 1)s₀ | > | Python integers on the 2^-E grid |
| CI guard | N against z√(m·var) | N > 0 ∧ N² > z²·m·var, plus Q > 0 and the active test | exact rationals on (R, W) |
| v2.1 strata / v2.2 band | peers equal; v > split; sign(t − ℓ)·sign(ew − ℓ); (t − ℓ)²(G − 1) against c²ℓ(1 − ℓ) | as in e5 | exact rationals (`ews_coefficients_exact`) |

#### 0.2 Revisions after cx4's attack (scripts in `scratch/coord-3/wave4/cx/h7_probe*.py`)

1. **CORRECTED, credit cx4 (`kills/KILL-H7-midpoint-double-rounding.md`).** The midpoint claim failed under double rounding.
   - impl/e1's (1,8,7) store (`rn_1_8_7`, the same as `verify/float_formats`) rounds binary64 values through binary32. Every F7 midpoint m has 9 significant bits, so it is a binary32 number. A binary64 y just past m therefore becomes exactly m in binary32, and the second rounding resolves that tie to the even neighbour.
   - **Double-rounding band, exact.** Let ulp₃₂(m) = 2^(e−23) for |m| ∈ [2^e, 2^(e+1)).
     - For a '>' midpoint (RN(m) below m: SPLIT_F7, CLIP_HI_F7, LOG_CBAR_F7, TRUNC_GUARD_F7, SIGMA2_MAX_F7) the flip set is **(m, m + ulp₃₂(m)/2]**.
     - For the '<' midpoint CLIP_LO_F7 it is **[m − ulp₃₂(m)/2, m)**.
     - The relative width is ≤ 2^-24. The closed end is included because the binary32 tie at m ± ulp₃₂/2 goes to the even m. Nothing outside the band flips.
   - **Fix: a single-rounding store, used by the H7 pipeline.** `rn7` (round-to-odd to binary32, then RN to F7) is one correct rounding because 24 ≥ 8 + 2 (Boldo–Melquiond 2008). It is tested against a rational RN-even oracle, and cx4 verified it independently including subnormals and overflow. It equals rn_1_8_7 on binary32 inputs.
   - `shift_advantages` / `ews_baseline_shift` now store every binary64 quantity through rn7 by default (`correct=True`): x = R − c, W, fill − c and the binary64 combination b = loo + λ(t − loo). Arithmetic results are already binary32 and are rounded once by rn_1_8_7.
   - `correct=False` restores impl/e1's store and bit-identity with impl/e9 and impl/e5 at c = 0. The two stores differ only on double-rounding inputs (tested).
   - H7.5(i) is stated for a correct rounding. The H7.1 constants are unchanged, since rn7 satisfies |δ| ≤ u/(1+u) ≤ ι.
   - Cost of rn7: 0.63 ms against 0.055 ms at N = 32768.
   - **Regression test:** `test_h7_regression_kill_midpoint_double_rounding` checks the band endpoints for all six constants, cx4's reward R = 0.501953128 (stored as 0.5 by e1, as 0.501953125 + ulp by rn7), and an rn7 sweep around each m.
2. **CORRECTED, credit cx4 (`kills/KILL-H7-ews-shift-ties.md`).** EWS was claimed shift invariant in binary64, and it is not at exact ties.
   - Exact ties in the v2.2 tilt sign test (t − ℓ)(ew − ℓ) > 0 are common with integer W and discrete R. Binary64 rounding of the shifted data decides them. cx4's instance: λ goes 0 → 0.40 and |ΔA| = 0.13 at c = 0.1, with the exact tilt ew − ℓ = 0.
   - At c = 10^3, κ_Q(c) also moves λ by about 10^-8: a far shift is a bad shift (FP_E5 Thm 3.1).
   - **Claim narrowed.** "Shift invariant up to rounding" holds for the LOO path (H7.1 / H7.2) and for EWS λ away from exact ties.
   - **Stated EWS exception.** The default binary64 EWS path (`exact=False`) may flip any hard EWS decision at an exact tie: the v2.2 tilt sign and band, and in principle the CI, Q > 0, outlier and v2.1 stratum comparisons.
   - **Fix (decisions exact, so invariant).** `exact=True` evaluates the full v2.2 rule in exact rationals on the unshifted input (R, W) (`ews_coefficients_exact`). Every gate comparison is exact, and λ and t are bitwise identical for every c and every fmt (0 of 1800 of cx4's pairs differ; worst |ΔA| 1.8·10^-13). It equals an independent sample-level rational oracle.
   - Cost: 26–74× the binary64 path. Use it when R is discrete and W integer (tie-prone), or when decisions must be reproducible across shifts and formats.
   - **Regression test:** `test_h7_regression_kill_ews_shift_ties` reproduces cx4's 11th draw (sample 40, exact tilt 0). It asserts that the binary64 default flips (the documented exception), and that exact=True gives identical λ and |ΔA| < 10^-12.
3. **Gate count differs from e3: CONFIRMED and fixed.** gate_select now uses e3's k = ⌊fl64(fraction·n)⌋. The exact floor of the binary64 constant gave 2/5/6 at fraction 0.3/0.6/0.7 with n = 10, against e3's 3/6/7. The IEEE expression is deterministic, so decision identity is unaffected.
4. **Non-finite inputs: CONFIRMED and fixed.**
   - stale_guard returns False for a context whose pool holds a non-finite ℓ, which is e3's NaN semantics.
   - A fractional pool age raises an error, because there is no exact surd form. A fractional non-pool age is handled exactly.
   - outlier / CI / exact EWS raise a clear ValueError on non-finite R or W. In e5 a NaN energy contaminates every other context's exclusive sums, so there is nothing contained to reproduce.
5. **loo_shift_bound overflowed at ‖A‖ = 0: CONFIRMED and fixed.** The bound now lives in the test as `_h7_loo_shift_bound`. At ‖A‖ = 0, K = ∞ (H7.2 is vacuous) while the L2 form of H7.1 still holds and is tested.

**What survived cx4's attack:** the LOO bound (worst err/bound 0.78 over about 2400 random ragged / offset / format cases), and clip_flags (identical across b64/b32/f7 and equal to the rational decision on 20000 near-threshold F7 inputs).

**cx4 round 3 (after the corrections): everything survived.** Scripts are in `scratch/coord-3/wave4/cx/`.
- **Exact mode on the CI boundary** (`h7_ci_boundary.py`): z is tuned to within one ulp of N = z√(m var), plus both binary64 neighbours. Exact mode is wrong on 0 of 72 against cx4's independent rational oracle; binary64 e5 is wrong on 25 of 72.
- **Exact vs binary64 on tie-free data** (`h7_exact_diff.py`): all gate combinations, real and near-binary R, lognormal W, all-equal-peer strata. 0 of 600 runs differ by more than 10^-9 (79,262 active samples).
- **`rn7` at the edges** (`h7_rn7_edges.py`): 0 mismatches against an exact RNE oracle on 9,746 inputs. They cover the overflow tie to inf, the largest finite value, binary64 extremes, (1,8,7) subnormal midpoints, ±1 binary64 ulp around midpoints in every binade, and signed zeros; NaN and ±inf pass through.
- **Non-finite contract** pinned fail-loud in cx4's suite.

cx4's suite: 37 pass plus 1 strict xfail. The xfail is the default binary64 path's documented tie flip, kept strict so that a switch of the default to `exact=True` gets noticed.

### 1. Shift-equivariant pipeline

#### 1.1 Algorithm (one batch; any fmt)
```
c        : fixed before the batch (scalar prior, mean(R_prev) = previous pooled mean, or a per-context
           prior that is constant inside each group).  tau-free: it depends on no trajectory of this batch.
x~       = rn7(fl64(R - c))  (e7/f7; b32: one cast)   # the only rounding of the rewards: ONE correct rounding
LOO path : b~ = loo_mean(x~)                           # impl/e1 inside-outside tree in op, stored; fill -> fill - c
EWS path : (lam, t) = binary64 coefficients of impl/e5 on x~ (shift invariant); split gate uses the exact test
           x~ + c > SPLIT (TwoSum), c_near gate uses LOO + c; b~ = store(loo + lam (t - loo))
A^       = store(store(x~) - b~)                       # no un-shift: A(R - c) = A(R)
baseline = b~ + c (binary64, only if needed);  length price: l0 -> L0 + L1 c, because p = LOO(x) + c
```
The cost is 1 subtraction per sample. Measured wall time against `impl/e9 advantages` (e7, G = 8, best of 40):

| N | 1024 | 2048 | 4096 | 8192 | 16384 | 32768 |
|---|---|---|---|---|---|---|
| ratio, LOO path | 0.99 | 1.06 | 1.07 | 0.99 | 1.06 | 1.01 |
| ratio, EWS path | 0.80 | 1.14 | 1.02 | 1.07 | 1.01 | 1.02 |

These ratios are within timing noise, so there is no regression at N = 1024. Workspace and wire traffic are unchanged: c is one scalar per batch, or one per context.

#### 1.2 Theorem H7.1 (LOO path; reference A = R − LOO(R) exactly, on the UNROUNDED R)
**Setting.** Groups have G_q ≥ 2 samples, and c is constant on each group. Write x = R − c and A = x − LOO(x). Let D = ⌈log₂ G_max⌉ and γ' := γ^op_{2D+1}. Let ι := (1 + u_s)(1 + 2^-53) − 1, which covers fl64(R − c) followed by the store; ι = 0 if x is representable.

**Claim.** Per sample:

  |Â_g − A_g| ≤ u_s|A_g| + (1 + u_s)[ |ε_g − LOO(ε)_g| + γ'·LOO(|x̃|)_g + u_s|b̂_g| ],  ε := x̃ − x, |ε_g| ≤ ι|x_g|,

and in L2, with w_g := G_q/(G_q − 1),

  ‖Â − A‖ ≤ u_s‖A‖ + (1 + u_s)[ ι‖w∘x‖ + γ'(1 + ι)‖x‖ + u_s(‖LOO x‖ + (ι + γ'(1 + ι))‖x‖) ].

**Singletons.** For G_q = 1, A = R − fill and |Â_g − A_g| ≤ u_s|A_g| + (1 + u_s)ι(|x_g| + |fill − c|). The two parts add by Minkowski.

**Proof.**
- *LOO sum.* The tree, direct or exact-SMS LOO sum of `impl/e1`, followed by the division and the count rounding, gives b̂_g = Σ_{h≠g} x̃_h(1 + θ_h)/(G − 1) with |θ_h| ≤ γ'. Each summand passes at most 2D − 2 additions (FP-E1 §2), plus 1 division and at most 1 count rounding. Hence |b̂_g − LOO(x̃)_g| ≤ γ'·LOO(|x̃|)_g.
- *Two stores.* b̃ = store(b̂) has |b̃ − b̂| ≤ u_s|b̂|. Â = store(x̃ − b̃) is rounded once (FP-E1 Lemma 0.2 for two (1,8,7) operands), so Â_g = (x̃_g − b̃_g)(1 + η), |η| ≤ u_s.
- *Decomposition.* x̃_g − b̃_g − A_g = (ε_g − LOO(ε)_g) − (b̂_g − LOO(x̃)_g) − (b̃_g − b̂_g). This gives the per-sample bound.
- *L2 norm, input term.* Within a group, ε − LOO(ε) = (G/(G − 1))(ε − ε̄), and ‖ε − ε̄‖ ≤ ‖ε‖ ≤ ι‖x‖.
- *L2 norm, LOO term.* ‖LOO|x̃|‖ ≤ ‖x̃‖ ≤ (1 + ι)‖x‖, by Jensen per group (FP-E9 Lemma 0).
- *L2 norm, store term.* ‖b̂‖ ≤ ‖LOO x‖ + ‖LOO ε‖ + γ'(1 + ι)‖x‖.

Minkowski combines the three terms. ∎

#### 1.3 Corollary H7.2 (offset-free relative bound; the exact constant)
Let δ_q := mean_q(R) − c_q be the miss of the shift in context q, and define

  ρ² := Σ_q w_q² G_q δ_q² / ‖A‖².

This is invariant under R → R + a1, c → c + a1. Then

  **‖Â − A‖ ≤ K(ρ)‖A‖,  K(ρ) = u_s + (1 + u_s)[(1 + u_s)(ι + γ'(1 + ι))·√(1 + ρ²) + u_s·√(G_min^-2 + ρ²)].**

*Proof.* Within a group, x − x̄ = ((G − 1)/G)A exactly, and Σ_g A_g = 0. Hence:
- ‖w∘x‖² = ‖A‖² + Σ_q w_q²G_qδ_q² = ‖A‖²(1 + ρ²), with equality;
- ‖x‖² ≤ ‖A‖²(1 + ρ²);
- LOO(x)_g = δ_q − A_g/G_q, so ‖LOO x‖² = Σ_q(G_qδ_q² + ‖A_q‖²/G_q²) ≤ ‖A‖²(G_min^-2 + ρ²).

Insert these into Thm H7.1. ∎

**At ρ = 0.** K = u_s + ι + u_s/G_min + γ' + O(u²). This is **"u + O(γ)"** with leading constant u_s(1 + 1/G_min) + ι:
- the final store contributes u_s;
- the input rounding of the centred rewards contributes ι, the information-theoretic floor;
- the store of the baseline contributes u_s/G_min.

The unshifted pipeline is the case c = 0. There ρ ≈ |mean R|√N/‖A‖ grows without bound with the offset, and so does the error (§1.6).

K/u at ρ = 0 and at the typical ρ = 1/√(G − 1) (c = the true mean, sample noise only):

| fmt | G = 2 | 4 | 8 | 16 | 64 |
|---|---|---|---|---|---|
| e7 (ι = u) | 2.51 / 3.55 | 2.26 / 2.80 | 2.13 / 2.48 | 2.07 / 2.31 | 2.02 / 2.14 |
| f7 | 5.58 / 7.89 | 7.42 / 8.75 | 9.42 / 10.26 | 11.51 / 12.06 | 15.88 / 16.11 |
| b32 (u = 2^-24) | 5.50 / 7.78 | 7.25 / 8.56 | 9.13 / 9.95 | 11.06 / 11.59 | 15.02 / 15.24 |

In f7 and b32 the tree term γ' ≈ (2D + 1)u dominates. In e7 that term is binary32 and negligible.

#### 1.4 Theorem H7.3 (exact unbiasedness is preserved)
Assume c is measurable with respect to the past (it is fixed before the batch). Then:

(a) **The baseline is exactly unbiased in every format.** The baseline c + b̃_{x,g} (LOO or EWS, any fmt) is a function of (c, τ_{−g}) only, so E[(c + b̃_{x,g})S_g] = 0 exactly.

(b) **The reward perturbation is offset-free.** The estimator is exactly unbiased for ∇E[R'] with R' := c + store(R − c), and |R' − R| ≤ ι|R − c|. Without the shift the perturbation is ι|R|.

(c) **The final store of A** keeps the bias of FP-E1 Thm 1.3: at most (u/(1+u))E|A||S| under RN, and 0 under SR when x̃ − b̃ is exact in binary32.

*Proof.*
- (a), LOO path: the inside-outside tree never reads x̃_g, and the stores act elementwise.
- (a), EWS path: λ_{q,g} and t_q read only the other samples and the other contexts (Thm E5.1(b)). The wrapper's two changes read only the peers' stored values and c: the exact split test on pmin + c, and LOO + c in the c_near band. Then E[f(c, τ_{−g})S_g | past] = E[f · E[S_g | τ_{−g}, past]] = 0 (FP-E1 Thm 1.1).
- (b) Substitute R'. (c) FP-E1 Thm 1.3. ∎

**Batch-dependent c breaks (a), at rounding level.** The test enumerates all 2^4 outcomes exactly in rationals: Bernoulli(1/3) policy, rewards (0.7, 0.703), G = 4.

| c | E[(c + b̃_{x,0})S_0] in f7 | in e7 |
|---|---|---|
| 0.7 (prior) | **0 exactly** | **0 exactly** |
| 0 (unshifted) | **0 exactly** | **0 exactly** |
| mean of the current group | 1.47·10^-6 = 4.9·10^-4·∇ = 0.126u·∇ | 2.32·10^-6 = 0.198u·∇ |

So a data-dependent c, such as the group mean, would give ρ = 0 but a rounding-level bias. The τ-free c keeps exactness. In that case ρ measures how well the prior tracks the context means.

#### 1.5 Theorem H7.4 (EWS path; reference = binary64 on the SAME stored x̃ with the same (λ, t))
Let ℓ be the LOO of x̃ and β₀ := (1 + γ')(1 + u_s) − 1. Then

  |Â_g − A^ref_g| ≤ u_s|A^ref_g| + (1 + u_s)[(1 − λ_g)β₀·LOO(|x̃|)_g + γ^{64}_3(|ℓ̂_g| + λ_g|t_q − ℓ̂_g|) + u_s|b̂_g|],

where A^ref = x̃ − (ℓ + λ(t − ℓ)).

*Proof.*
- The stored LOO has |ℓ̂ − ℓ| ≤ β₀·LOO|x̃| (as in H7.1); λ multiplies it by (1 − λ).
- b = loo + λ(t − loo) costs 3 binary64 roundings.
- Then come the store of b and the store of A. ∎

The coefficients are binary64 functions of the stored x̃, so they coincide in the computed and the reference pipeline.

**Why the reference uses the stored inputs.** λ and the guards are discontinuous, so a guard flip between R and x̃ is a data perturbation, not rounding (FP-E9 T2). In shifted coordinates the stored data carry ι|R − c| instead of ι|R|.

**Measured** (4096 samples, G ∈ {4, 8, 16}, offsets 0.7 and 10^3, λ > 0 on more than 30 % of samples):

| fmt | worst per-sample err/bound | relative L2 |
|---|---|---|
| e7 | 0.876 | 2.4–2.9·10^-3 |
| f7 | 0.542 | 3.0–4.0·10^-3 |
| b32 | 0.611 | 4.4–6.4·10^-8 |

**Shift invariance in binary64, and the exact mode.** The H7.4 bound compares against the same stored x̃, so it says nothing about invariance in c. In exact arithmetic λ and t are shift invariant. In binary64 they are not:
- The binary64 coefficient path has condition κ_Q(c) (FP_E5); c far from t (for example 10^3 against rewards in [0, 1.25]) costs about 10^-8 in λ.
- Exact ties in the v2.2 sign test dt·(ew − ℓ) > 0, common for integer W and discrete R, are decided by rounding. λ then jumps (cx4: 0 → 0.40, |ΔA| = 0.13).

With `exact=True`, `ews_coefficients_exact` evaluates the whole e5 v2.2 rule in rationals on the input (R, W): active, Q > 0, CI, outlier, v2.1 strata (including their CI tests) and the v2.2 sign and band. λ and t are rounded once, so they are identical for every c and every fmt. Only loo and b = loo + λ(t − c − loo) carry fmt rounding.

**Side effect in binary64.** In the 0.7 ± 10^-3 world the unshifted coefficient path loses about 10^-10 in λ. FP_E5: κ_Q ≈ 10^7 at c = 0, and κ_Q ≈ 1 at c ≈ t. The shifted b64 EWS baseline matches an exact-rational oracle to < 10^-11 (test).

#### 1.6 Failing inputs of the unshifted pipeline, and measurements
`explore_h7.py` T1: N = 8192, G ∈ {4, 8, 16, 64}, R = offset + spread·N(0,1). The shift c is the previous independent batch's pooled mean. Cells give ranges over G of the relative L2 error against the exact A.

| offset | spread | e7 unshifted | **e7 shifted** | f7 unshifted | **f7 shifted** | b32 unshifted | **b32 shifted** |
|---|---|---|---|---|---|---|---|
| 0.7 | 1e-3 | 1.10–1.12 | **2.34–2.55e-3** | 1.55–5.98 | 2.44–2.83e-3 | 3.3–4.9e-5 | 3.9–4.3e-8 |
| 0.7 | 1e-4 | 1.00 (all Â = 0) | **2.33–2.54e-3** | 1.0–37.8 | 2.44–2.76e-3 | 3.3–4.9e-4 | 3.7–4.3e-8 |
| 0.3 | 1e-3 | 0.77–0.96 | **2.38–2.61e-3** | 0.91–2.62 | 2.53–2.82e-3 | 1.4–2.3e-5 | 3.8–4.3e-8 |
| 0.3 | 1e-4 | 2.40–2.81 | **2.42–2.54e-3** | 2.78–19.4 | 2.49–2.77e-3 | 1.4–2.3e-4 | 3.8–4.2e-8 |
| 1e3 | 1e-3 | 1.00 | **2.42–2.56e-3** | 1.0–3.9e3 | 2.49–2.77e-3 | 0.034–0.046 | 3.8–4.3e-8 |
| 1e3 | 1e-4 | 1.00 | **2.37–2.60e-3** | 1.0–4.0e4 | 2.45–2.86e-3 | 0.22–0.32 | 3.7–4.3e-8 |
| −5e4 | 1e-3 | 1.00 | **2.36–2.59e-3** | 1.0–2.6e5 | 2.43–2.85e-3 | 0.92–0.96 | 3.8–4.4e-8 |
| −5e4 | 1e-4 | 1.00 | **2.38–2.54e-3** | 1.0–2.5e6 | 2.46–2.80e-3 | 1.00 | 5.6–6.8e-8 |

**Bounds.** Worst err/bound over all 96 shifted rows, for both c = prior and c = previous mean:

| fmt | L2 form (H7.1) | K(ρ) form (H7.2) |
|---|---|---|
| e7 | 0.29 | 0.24 |
| f7 | 0.10 | 0.08 |
| b32 | 0.14 | 0.11 |

The unshifted rows satisfy their own (useless) bound with err/bound ≤ 0.41. Measured ρ is 0.12–0.59 (largest at G = 4) and K/u for e7 is 2.5–3.0.

**N sweep** (e7, G = 8, 0.7 ± 10^-3, N = 1024 … 32768): unshifted 1.08–1.16, shifted 2.46–2.49·10^-3. err/K is 0.23–0.24.

**Heterogeneous contexts.** Context means U(0.2, 0.9) with within-context spread 10^-3 (e7 / f7):

| shift | e7 relative error | f7 relative error | ρ | e7 K/u |
|---|---|---|---|---|
| none | 1.14 | 1.96 | 622 | 1253 |
| global prior | 0.47 | 0.74 | 214 | 431 |
| **per-context prior** (last epoch's mean ± noise) | **2.6e-3** | **2.9e-3** | 0.53 | 2.9 |

**A single global shift cannot remove between-context spread.** A τ-free per-context prior can, which is follow-up 2. The bound holds in every case (err/K ≤ 0.28).

Explicit failing inputs (asserted in the tests):
1. **FI-H7-1 (all advantages vanish).** e7, R = 10^3 + 10^-3·N(0,1). Every R rounds to 1000 = store(R), so Â ≡ 0 and the relative error is 1. Shifted: 2.5·10^-3.
2. **FI-H7-2.** R = 0.7 + 10^-3·N(0,1) gives e7 relative error 1.06–1.12. Shifted: 2.5·10^-3.
3. **FI-H7-3 (f7 tree).** f7, R = −5·10^4 + 10^-4·N(0,1) gives relative error 2.5·10^6: the unshifted tree sums of numbers near −5·10^4 stall on the coarse f7 grid.

#### 1.7 Scope notes
- **c must be constant within each group.** The wrapper raises otherwise, because the LOO algebra would not be shift invariant.
- **Non-invariant pieces are re-expressed exactly.**
  - The solve rate p of the length price: l0 → L0 + L1·c.
  - The v2.1 split value: exact TwoSum test.
  - The v2.2 binomial band: uses LOO + c.
  - The singleton fill: fill − c.
- **Binary rewards {0, 1} need no shift.** They are representable, so ι = 0. A shift of 1/2 also keeps them exact.

### 2. Hard decisions: exact recipes and midpoint thresholds

#### 2.0 Inventory (every hard decision in impl/e1, e3, e5, e9)

| module · decision | current computation | status before H7 | H7 recipe | verdict |
|---|---|---|---|---|
| PPO ratio clip (E3 loss; FP_E3 §1) | Δ = lp_new − lp_old vs log1p(±ε) | one-sided flip interval (FP_E3 Thm 1.2) | `clip_flags`: TwoSum sign test + tie-consistent midpoint; constants `CLIP_*` | **PROVEN exact** (H7.5) |
| e3 `n_truncated` flag ℓ + log Ĵ > log c̄ | binary64 | band ~10^-16 | `trunc_flags`: rigorous band + interval log; `LOG_CBAR_F7` for F7-rounded zl | **PROVEN exact** (H7.7) |
| e3 truncated weight min(ℓ + log Ĵ, log c̄) | log domain | decision-free (FP_E3 Prop 1.4) | none needed | PROVEN (FP_E3) |
| e3 `cov_gate` top-k (stat "nat") | binary64 C = A(lp + H), stable index ties | exact ties split by rounding; near-ties misordered | `gate_select`: C = TwoSum(A·lp, A·H), lexicographic | **PROVEN exact** (H7.6) |
| e3 cache-law guard k_j v_q ≤ σ²_max | binary64 two-pass variance with √k | band ~10^-16; b32 / f7 flip | `stale_guard`: exact sign in Q(√2, √3) | **PROVEN exact** (H7.8a) |
| e3 age ≤ K_MAX, freshest-m, degenerate max R == 0, graded R ∉ {0, 1} | integer / exact compares on stored values | exact already | none needed | PROVEN (no arithmetic) |
| e3 `KmaxGuard` running mean > TRUNC_GUARD | binary64 mean of a transcendental | band | `TRUNC_GUARD_F7` if the mean is kept in F7; else band | NUMERICAL |
| e5 CI guard N > z√(m var), Q > 0, s0 > 0 | binary64 on stored data | flip band (FP_E5 Thm 3.5) | `ci_guard_exact`: exact LOO, integer per-context sums, rational exclusive sums | **PROVEN exact** (H7.9) |
| e5 outlier wloo_g > r_out·w̄_q | int64 exact for integer W, else binary64 | binary64 flips under large dynamic range | `outlier_exact`: integer arithmetic for any stored W | **PROVEN exact** (H7.8b) |
| e5 v2.1 split v > 0.5, plus the stratum CI tests | compare stored v; binary64 stratum λ | exact compare on stored values; F7 rounding of R flips at 0.5; stratum CI is binary64 | shifted pipeline: exact `gt_sum(v~, c, 0.5)`; `SPLIT_F7` for F7-rounded R; exact mode decides the stratum CI in rationals | PROVEN |
| e5 v2.2 sign test (t − ℓ)(ew − ℓ) > 0 and c_near band | binary64 | **exact ties decided by rounding; c-dependent** (cx4) | `exact=True` / `ews_coefficients_exact`: exact signs and squared band | **PROVEN exact** (H7.9); the binary64 default is NUMERICAL |
| e1 LOO method choice (SMS when the data are integers) | depends on fmt precision | value-preserving (both branches exact) | none | PROVEN (FP-E1) |
| e9 G > 1, count guards | integers | exact | none | PROVEN |

#### 2.1 Theorem H7.5 (midpoint thresholds and exact comparisons)
Let 𝔽 be a binary RN arithmetic (b64, b32, or F7 with f7 ops, which are correctly rounded by FP-E1 Lemma 0.2), and let a, b ∈ 𝔽 with a + b finite.

(i) **Tie-consistent midpoint.** Let m = (f + f⁺)/2 be the midpoint of two consecutive grid points with RN(m) = f, and let RN be a **correct** rounding of the real y. Then **RN(y) > m ⟺ y > m for every real y**. Symmetrically, if RN(m) = f⁺ then RN(y) < m ⟺ y < m.

   *Double rounding (cx4).* rn_1_8_7 applied to a binary64 y computes RN₇(RN₃₂(y)). For y ∈ (m, m + ulp₃₂(m)/2], RN₃₂(y) = m and the tie then goes to f, so the decision flips. The flip set is that one-sided band (mirrored for "<"). `rn7` (round-to-odd to binary32, then RN₇) is correctly rounded and removes it.

(ii) **TwoSum.** Let (s, e) = TwoSum_𝔽(a, b). Then s + e = a + b exactly. For any thr ∈ 𝔽: **a + b > thr ⟺ s > thr ∨ (s = thr ∧ e > 0)**.

(iii) **Clip flags.** The two clip flags of `clip_flags` with thresholds `CLIP_HI_F7`, `CLIP_LO_F7` are exact:
- for F7 inputs, in each of b64, b32 and f7 arithmetic;
- for b32 inputs, in b64 and b32.

In particular the flags are identical across these formats.

*Proof.*
- (i) Take y > m. Then y lies in the cell of f⁺ or above, so RN(y) ≥ f⁺ > m. Take y < m: then RN(y) ≤ f < m. At y = m, RN(m) = f < m, matching "m > m" = false. The mirror case is the same.
- (ii) TwoSum is exact in RN for any precision, without overflow (Knuth; Boldo–Graillat–Muller 2017). RN is monotone and RN(thr) = thr. So a + b > thr implies s ≥ thr, and s = thr implies e = a + b − thr > 0. Conversely, a + b ≤ thr implies s ≤ thr, and s = thr implies e ≤ 0.
- (iii) The midpoints have 9 significant bits, so they lie in b32 and b64; there (ii) applies. In f7 the midpoint is not a grid point, so s = m is impossible, and s > m ⟺ a + b > m by (i), because the constants were chosen tie-consistent (RN(m) on the "no" side). ∎

**Tie-consistency matters.** General rule (confirmed independently by lit4): for a strict "y > m", choose m whose **lower** neighbour is even; for "y ≥ m", choose m whose **upper** neighbour is even (mirrored for < and ≤).
- The nearest F7 midpoint to log 2 is 177.5·2^-8. It rounds **up** (178 is even), so "zl > m" would flip at zl = m exactly. Use 176.5·2^-8.
- **Correction to FP_E3 Cor 1.3:** its e4m3 hi-clip midpoint 11.5·2^-6 = 0.1796875 rounds up to 0.1875, verified with `verify/i3_fp8_ref.rn_e4m3`. The tie-safe e4m3 hi thresholds are **0.1953125** (12.5·2^-6, ε = 0.2157) or 0.1640625. The lo midpoint −0.2265625 is tie-safe.
- `midpoint(x, fmt, test)` returns the nearest tie-safe boundary for any other ε.

**Single-rounding pipeline (FP_E3 P-b) as a corollary.**
- A decision on rn7(Δ₃₂) against `CLIP_HI_F7` equals the decision on Δ₃₂ for every Δ₃₂, by (i).
- For F7 inputs, Δ₃₂ is exact or lies far from every F7 midpoint (FP-E1 Lemma 0.2 separation), so the decision equals the exact one.
- For b32 inputs it can still differ from the exact decision by half a b32 ulp. Use TwoSum (`clip_flags`).

**Measured** (10^6 drifted tokens, FP_E3 model): the naive P-b decision against log1p(0.2) flips 1.3·10^-4 (σ = 0.1), 1.8·10^-4 (σ = 0.3) and 5.8·10^-5 (σ = 1.0) of the tokens. The midpoint decision flips **0**. Exhaustive check: all 2^17 binary32 values around each F7 constant, including the tie.

#### 2.2 Theorem H7.6 (exact covariance-gate selection)
**Claim.** For A, lp, H ∈ b32:
- P₁ = A·lp and P₂ = A·H are exact in b64 (48-bit significands, exponents within [−298, 256]).
- (hi, lo) = TwoSum₆₄(P₁, P₂) satisfies hi = RN(C), lo = C − hi, where C = A(lp + H).
- C ↦ (hi, lo) is strictly increasing in lexicographic order.
- Hence per-shard sorting by (−hi, −lo, index), with e3's own count k = ⌊fl64(fraction·n)⌋ and the sign test C > ω done by (ii), reproduces **exactly** the exact-real e3 rule: top-k, stable lowest-index tie-break, C > ω.

The count is e3's IEEE expression, not the exact floor of the binary64 constant. That keeps drop-in equality: fraction 0.3, n = 10 gives 3. The expression is deterministic on every IEEE platform.

For F7 inputs the same holds in **b32** arithmetic whenever every nonzero product lies in [2^-133, 2^128).

*Proof.* If C₁ < C₂, then RN(C₁) ≤ RN(C₂), and when they are equal, lo₁ = C₁ − hi < C₂ − hi = lo₂. Equal C gives equal pairs. ∎

**What changes against e3.** e3's binary64 C = A·fl(lp + H) has relative error γ₂. It differs from the exact rule only for exact ties (A₁(lp₁ + H₁) = A₂(lp₂ + H₂) rounded differently) or near-ties within 4.4·10^-16. FI-H7-gate (test) has b32 inputs with C₁ = C₂ exactly:
- binary64 gives 355.31982421874994 against 355.3198242187499;
- e3 detaches token 1;
- the exact rule detaches token 0.

The naive f7 score fl7(A·fl7(lp + H)) collapses distinct scores into ties and then selects by index, so its selection differs from the exact one (test). A pure-f7 port would need TwoProd plus expansion compares. This is not needed: (1,8,7) engines have binary32 accumulators, which suffice for F7 inputs.

#### 2.3 Theorem H7.7 (exact truncation flags)
**Decision:** ℓ + log Ĵ > log c̄, for Ĵ > 0.

**Band.** In binary64, d̂ = fl(fl(ℓ + loĝ Ĵ) − loĝ c̄) with library logs accurate to ≤ 4 ulp. Then |d̂ − d| ≤ 10u(|ℓ| + |log Ĵ| + |log c̄|) + O(u²). So the band **32u(|ℓ| + |log Ĵ| + |log c̄|)** is rigorous with margin. Outside it the binary64 decision is exact.

**Inside the band.** An `mpmath.iv` enclosure at doubling precision decides the sign.

**Termination.** A tie needs ℓ = log(c̄/Ĵ). For c̄ ≠ Ĵ that is impossible: e^q is transcendental for rational q ≠ 0 (Hermite–Lindemann), while c̄/Ĵ is rational. For c̄ = Ĵ the decision is exactly ℓ > 0. NaN or non-positive Ĵ returns False, as in e3.

**Test.** c̄ is placed on the tie (rounded): the exact flags equal a 300-bit oracle, while naive binary64 disagrees in more than 5 of 120 cases (86/300 in exploration).

**Midpoint form.** If zl is rounded to F7 before the test, compare against `LOG_CBAR_F7` = 0.689453125 (c̄ = 1.99263).

The weight ω itself is decision-free (FP_E3 Prop 1.4).

#### 2.4 Theorem H7.8 (a: staleness guard; b: outlier fallback)
**(a) Cache-law guard.** The pool ages satisfy k = max(age, 1) ≤ 4, because K_MAX ≤ 4 by E3's design. Write x_j = ℓ_j/√k_j and let T_k be the sum of ℓ_j over pool entries with k_j = k. Then

  Σx = a₀ + b₀√2 + c₀√3,  with a₀ = T₁ + T₄/2, b₀ = T₂/2, c₀ = T₃/3.

The decision k_j v ≤ σ² is equivalent to

  α + β√2 + γ√3 + δ√6 ≥ 0,  where
  - α = σ²n(n−1) − k_j(nΣℓ²/k − a₀² − 2b₀² − 3c₀²),
  - β = 2k_j a₀b₀,
  - γ = 2k_j a₀c₀,
  - δ = 2k_j b₀c₀.

All four coefficients are rational. Its sign is decided exactly:
- sign(P + Q√3), with P = α + β√2 and Q = γ + δ√2, is sign(P) when sign(P) = sign(Q);
- otherwise it is sign(P)·sign(P² − 3Q²);
- sign(a + b√2) is decided by sign(a² − 2b²) in the same way.

Fewer than 2 pool entries gives False, and σ² = ∞ gives True, both as in e3. A non-finite ℓ in the pool also gives False for that context, matching e3's NaN propagation. A fractional pool age raises an error, because √1.5 has no exact form here; a fractional non-pool age is exact, since it is a rational multiplier.

**Test.** σ² is placed on the tie. The exact guard equals a 1000-bit oracle in 120/120 cases, including the rational exact ties that arise when every pool age is the same. Naive b32 disagrees in more than 10 cases, and so does f7.

**(b) Outlier fallback.** Every stored W is m/2^E exactly. So with s₀ the exclusive energy sum and n_g the exclusive sample count,

  wloo_g > r_out·w̄_q  ⟺  n_g·Σ_{h≠g}W_h > r_out(G_q − 1)s₀.

`outlier_exact` evaluates this in Python integers, with r_out as an exact rational. It agrees with e5's int64 path, which handles integer W only. n_g = 0 resolves to "keep", as e5's int64 path does. e5's float path returns wloo > 0 there, an internal inconsistency that is harmless because λ = 0 when no other context has G ≥ 2.

**FI-H7-outlier.** W = (7, 2, 2^-58 | 0.5, 2^-61):
- exact: wloo₀ = 1 + 2^-59 > 4w̄ = 1 + 2^-60, so **fall back**;
- e5's binary64 sums drop the 2^-58 and 2^-61, so it compares 1 > 1 and **keeps** λ.

#### 2.5 Theorem H7.9 (exact EWS CI guard)
**Rationals.** e5's guard is a Boolean of rational functions of the stored (R, W): active = (cnt ≥ n_min ∧ s₀ > 0), then Q > 0, then N > z√(m·var).
- `ci_guard_exact` forms the exact LOO.
- It forms the per-context sums in integers on a common 2^-E grid (11 statistics, the same as `context_stats`).
- It forms the exclusive sums in rationals as total − own.
- z enters as the exact value of the binary64 constant. Since z ≥ 0 and var ≥ 0, N > z√(m var) ⟺ N > 0 ∧ N² > z²·m·var. z = ∞ gives False and z = None skips the test, both as in e5.

**Test.** z is placed on the tie for up to 9 contexts. The exact guard equals a rational oracle in every case. e5's binary64 decision flips at least once. On a binary world with the default constants, the exact guard equals e5.

**Full rule.** `ews_coefficients_exact` extends this to the whole v2.2 rule: outlier, v2.1 strata with their stratum CI tests, and v2.2 sign and band (`exact=True` in the shift wrappers). Its λ equals, bit for bit, an independent sample-level rational oracle written directly from the e5 docstring (test, 4 worlds including tie-heavy discrete ones). It agrees with e5's binary64 λ to < 10^-9 on continuous data.

**Cost** (pure-Python reference):

| | N = 1024 | N = 32768 |
|---|---|---|
| binary64 EWS path | 0.8 ms | 10 ms |
| CI guard only | 7.5 ms | 239 ms |
| full exact v2.2 | 29 ms (26×) | 966 ms (74×) |

**Production recipe.** Run binary64 and recompute exactly only the contexts inside the FP_E5 Thm 3.5 band (E_N, E_var). Those bounds are proven in FP_E5, and no binary64 context was ambiguous in any FP_E5 world. Wiring that band into the impl is follow-up 1.

#### 2.6 Copy-paste constants (`impl/h7_shift_equivariant_lowprec.py`)
```python
CLIP_HI_F7, CLIP_LO_F7 = 0.18212890625, -0.22314453125   # 186.5, -228.5 * 2^-10: 1+eps_hi = 1.19976884, 1-eps_lo = 0.79999922
CLIP_HI_B32, CLIP_LO_B32 = 0.18232155591249466, -0.2231435552239418     # 24470785/2^27, -29949821/2^27 (eps 0.199999999, 0.200000003)
CLIP_HI_E4M3, CLIP_LO_E4M3 = 0.1953125, -0.2265625      # doc only (not in the impl): tie-safe e4m3; FP_E3's 0.1796875 is NOT
LOG_CBAR_F7 = 0.689453125            # 176.5 * 2^-8 -> cbar = 1.99262552 (177.5 * 2^-8 is not tie-safe)
TRUNC_GUARD_F7 = 0.0499267578125     # 204.5 * 2^-12 (KmaxGuard running mean > m)
SIGMA2_MAX_F7 = 0.3564453125         # 182.5 * 2^-9 (cache-law guard k v <= m)
SPLIT_F7 = 0.501953125               # 0.5 + 2^-9 (v2.1 split on F7-rounded rewards)
# decision rule: 'y > m' for HI / TRUNC / CBAR / SPLIT / SIGMA2 (fail side), 'y < m' for LO;  m = midpoint(x, fmt, test)
```

#### 2.7 Failing inputs of the naive decisions (asserted)

| decision | input | naive result | exact result |
|---|---|---|---|
| clip, F7 | Δ ∈ (0.18213, 0.18232] (FP_E3 FI-3) | rn7(Δ) > log1p(0.2): clip | no clip; b64 also says no clip, so the formats disagree |
| clip, b32 inputs | lp_new = m, lp_old = −10^-20 | b64 and b32 Δ round to m: no clip | Δ = m + 10^-20 > m: clip |
| gate, b32 inputs | token 0 = (A, lp, H) = (−3, lp₁, H₁), token 1 = (−1, 3lp₁, 3H₁); lp₁ = −970260·2^-13, H₁ = 792270·2^-65 | binary64 C is 1 ulp larger for token 1; e3 detaches token 1 | exact tie; token 0 |
| gate, F7 inputs | lp = −1, H = 2^-20·j (below F7 resolution) | f7 scores tie; selection by index | ordered by H |
| truncation flag | c̄ = RN(Ĵe^ℓ) | binary64 wrong in 29 % of cases | interval-exact |
| cache-law guard | σ² = RN(k v) | b32 / f7 wrong in more than 8 % of cases | exact in Q(√2, √3) |
| outlier | W = (7, 2, 2^-58 \| 0.5, 2^-61) | keep λ | fall back |
| CI guard | z = RN(N/√(m var)) | binary64 flips | rational-exact |

### 3. Cost (NumPy reference, best of 3; ms)

| N | clip naive / exact | gate e3 / exact | trunc exact | outlier e5 / exact | EWS b64 / CI exact |
|---|---|---|---|---|---|
| 1024 | 0.001 / 0.025 | 0.077 / 0.084 | 0.015 | 0.07 / 0.98 | 0.77 / 7.5 |
| 4096 | 0.002 / 0.044 | 0.31 / 0.38 | 0.030 | 0.14 / 3.7 | 1.6 / 28.9 |
| 16384 | 0.009 / 0.115 | 1.52 / 1.71 | 0.083 | 0.40 / 13.0 | 4.5 / 122 |
| 32768 | 0.010 / 0.245 | 3.11 / 3.64 | 0.151 | 0.75 / 30.6 | 10.3 / 239 |

**Flops.**
- Clip: 6 (TwoSum) + 2 compares per token, against 1 + 1. Fused into the log-ratio kernel this adds no memory pass.
- Gate: 2 products + TwoSum (8 flops) against 2, plus the same sort. +17 % wall time.
- Truncation flags: 1 log + 4 flops per entry; the interval path is entered with probability about 10^-15.
- Outlier and CI: these are exact certificates, at 1.3·N_ctx Python-int operations; use them as fallback inside the band.
- Full exact EWS v2.2 (`exact=True`): 29 / 111 / 480 / 966 ms at N = 1024 / 4096 / 16384 / 32768 (G = 8), against 1.1–13 ms for binary64. This is opt-in, as EWS itself is. Follow-up 1 removes most of this cost.
- `rn7`: 0.63 ms against 0.055 ms (rn_1_8_7) at N = 32768.

The shift itself costs 1 flop per sample, with zero regression (§1.1).

### 4. Verification map (`test_h7_lowprec.py`, 17 tests, about 1.3 s)

| test | checks |
|---|---|
| `test_h7_shift_c0_is_bitwise_e9_and_e5` | c = 0 bit-identical to impl/e9 and impl/e5: 4 fmt × stein × length price × ragged groups; rejects non-constant c |
| `test_h7_b64_oracle_loo_ews_and_length_price` | b64 shifted LOO, EWS and length price against exact-rational oracles, < 10^-11 |
| `test_h7_offset_invariance_and_bound_thm_h71_h72[e7, f7, b32]` | offsets 0.7 and 10^3 ± 10^-3, ragged groups with singletons and G = 64; err ≤ L2 and K bounds; offset ratio < 1.3; unshifted error ≥ 0.5 (failing inputs); K(0) constant |
| `test_h7_ews_shift_bound_thm_h74` | per-sample H7.4 bound, e7 and f7 |
| `test_h7_exact_unbiasedness_enumeration_thm_h73` | exact 2^G rational enumeration: τ-free c gives 0 bias; batch-mean c gives nonzero bias |
| `test_h7_midpoint_constants_tie_consistent_exhaustive` | constants = `midpoint()`; all 2^17 binary32 values around each F7 constant; b32 constants; 177.5·2^-8 not tie-safe; cx4 double-rounding FI; `rn7` against a rational RN-even oracle and = rn_1_8_7 on binary32 inputs |
| `test_h7_clip_flags_identical_across_formats_thm_h75` | 6000 near-threshold F7 inputs including 300 exact ties: b64 = b32 = f7 = rationals; FI-3; b32 tiny-lp FI |
| `test_h7_gate_select_exact_and_identical_thm_h76` | b64 = b32 = rational oracle; naive f7 differs; e3 exact-tie FI |
| `test_h7_trunc_flags_exact_thm_h77` | tie-placed c̄ against a 300-bit oracle; NaN / zero Ĵ; c̄ = Ĵ |
| `test_h7_stale_guard_exact_thm_h78` | tie-placed σ² against a 1000-bit oracle; naive b32 / f7 differ; e3 pool semantics |
| `test_h7_outlier_exact_thm_h78` | FI-H7-outlier; random F7 W against rationals; = e5 int64 path for integer W |
| `test_h7_ci_guard_exact_thm_h79` | tie-placed z against a rational oracle; e5 binary64 flips; defaults = e5; NaN raises |
| `test_h7_ews_exact_coefficients_shift_and_format_invariant_thm_h79` | exact v2.2 = independent rational oracle (4 worlds, strata and band active); = e5 on continuous data; cx4 tie world: the binary64 path flips, the exact path has λ bitwise identical for c ∈ {0, 0.1, 1.7, 10^3} and fmt ∈ {b64, e7, f7} |

| `test_h7_regression_kill_midpoint_double_rounding` | KILL-H7-midpoint-double-rounding: e1's store flips exactly on (m, m + ulp₃₂/2] ('>') and [m − ulp₃₂/2, m) ('<') for all six constants, including the closed end; the H7 store rn7 flips nowhere (endpoint cases plus a 4001-point binary64 sweep); cx4's reward 0.501953128 |
| `test_h7_regression_kill_ews_shift_ties` | KILL-H7-ews-shift-ties: cx4's instance (exact tilt 0); the binary64 default flips λ 0 → 0.40 (documented exception); exact=True: λ bitwise equal, \|ΔA\| < 10^-12 |

Other test additions after cx4: `correct=False` bit-identity with e9/e5 at c = 0, and `correct=True` differing only on double-rounding inputs; `‖A‖ = 0` bound case; gate count = e3 at fractions 0.3/0.6/0.7/0.002; stale_guard non-finite and fractional ages; outlier NaN raises.

### 5. Verdicts

| claim | verdict |
|---|---|
| Shift-equivariant LOO pipeline: ‖Â − A‖ ≤ K(ρ)‖A‖, offset-free, exact constant K(0) = u_s(1 + 1/G_min) + ι + γ' + O(u²) | **PROVEN** (H7.1, H7.2); err/bound ≤ 0.29 over 96 configurations and N = 1024…32768 |
| Exact unbiasedness preserved with a τ-free c | **PROVEN** (H7.3); exact enumeration = 0 |
| Batch-dependent c (current group mean) | **REFUTED** for exactness: bias 0.13–0.20u·∇ (exact enumeration). Rounding-level only. |
| Shifted EWS path (binary64 coefficients) | **PROVEN** per-sample bound (H7.4) against the same stored inputs; err/bound ≤ 0.88 |
| Unshifted (1,8,7) relative-L2 parity | **REFUTED**: e7 0.77–2.8 / 1.0, f7 up to 2.5·10^6 (FI-H7-1…3) |
| Global shift removes between-context spread | **REFUTED** (0.47 remains); per-context τ-free prior: 2.6·10^-3 (NUMERICAL) |
| Clip flags exact and identical b64 / b32 / f7 | **PROVEN** (H7.5); tested including exact ties |
| FP_E3 e4m3 midpoint 0.1796875 | **CORRECTED** (not tie-safe; use 0.1953125) |
| Gate top-k exact (b32 / F7 inputs) | **PROVEN** (H7.6); e3 exact-tie FI |
| Truncation flags exact | **PROVEN** (H7.7) |
| Cache-law guard exact (ages ≤ 4) | **PROVEN** (H7.8a); ages > 4 in the pool raise an error (outside E3's K_MAX ≤ 4) |
| Outlier fallback exact for any stored W | **PROVEN** (H7.8b); FI against e5's float path |
| EWS CI guard exact | **PROVEN** (H7.9). The production fast path (band from FP_E5 Thm 3.5) is **GAP**: not wired in |
| "RN(y) > m ⟺ y > m for every real y" with impl/e1's (1,8,7) store on binary64 y | **REFUTED → CORRECTED** (cx4, KILL-H7-midpoint-double-rounding). Exact for one correct rounding. The H7 pipeline stores by rn7 (default); the e1-store band is (m, m + ulp₃₂(m)/2] / [m − ulp₃₂(m)/2, m) |
| EWS λ shift invariant in binary64 | **REFUTED → CORRECTED** (cx4, KILL-H7-ews-shift-ties). The claim is narrowed to the LOO path and to EWS away from exact ties; the binary64 EWS exception is stated. `exact=True` is **PROVEN** invariant (exact gates; bitwise λ and t for every c and fmt) at 26–74× cost |
| Full e5 v2.2 rule in exact rationals | **PROVEN** = independent rational oracle (test) |
| KmaxGuard running-mean decision | **NUMERICAL** (binary64 band; a midpoint is available if the statistic is kept in F7) |
| Pure-f7 gate ranking without b32 accumulators | **GAP** (needs TwoProd plus expansion compares; not needed on real engines) |

### 5b. Prior art (lit4; cache `scratch/coord-3/wave4/lit/dl/`)
- **Shift for centred sums.** This is classical: Chan–Golub–LeVeque 1983, condition K = ‖x‖/√Σ(x − x̄)²; with a shift, K_c = √(1 + n(x̄ − c)²/Σ(x − x̄)²). It is quoted in El Arar et al., arXiv 2304.05177. Our ρ is the group-wise analogue of K_c for LOO advantages. H7.1 and H7.2 add the exact constants for the inside-outside LOO, the store pattern and the τ-free requirement for exact unbiasedness, which lit4 found in no paper on advantage pipelines.
- **Thresholds against storage resolution.**
  - CIS (arXiv 2609.32444) floors 1 − p at the bf16 storage resolution because "the truncation acts on rounding error rather than on the mismatch" (accuracy 34.78 → 29.02 without the floor).
  - FP8 RL (arXiv 2609.22870) reports rounding-induced erroneous clipping of negative-advantage tokens and calibrates the clip quantile.
  - H7.5 is the exact (not calibrated) version: decide on correctly rounded values against tie-safe midpoints, or on TwoSum pairs.
- **Stochastic rounding.** Fair Cast (arXiv 2610.41073) and NVIDIA's weight-sticking analysis (arXiv 2611.13545) motivate follow-up 3. **Under SR no threshold is exact** (P(SR(x) = m) > 0 near m). Midpoint exactness needs RN storage, so take decisions before any SR store. The exact helpers decide on whatever values were stored, so SR-stored A makes the gate exact on the realised A.
- **Correct rounding through binary32.** `rn7` is the round-to-odd construction: Boldo & Melquiond, "Emulation of a FMA and Correctly Rounded Sums: Proved Algorithms Using Rounding to Odd", IEEE Trans. Computers 57(4):462–471, 2008, DOI 10.1109/TC.2007.70819. The result used is RTO-then-RNE = RNE when the intermediate precision ≥ target + 2 bits (Flocq `round_N_odd`; restated in arXiv 2610.09005).
  - binary32 (24 bits) → (1,8,7) (8 bits) satisfies this. Both formats share the exponent field, so the binary32 subnormal grid still carries 16 extra bits over the (1,8,7) subnormal grid, and the result holds there too (lit4).
  - lit4 also checked the e4m3 tie parity exactly (`scratch/coord-3/wave4/lit/checks/e4m3_tie_parity.py`): 0.1796875 rounds up, 0.1953125 rounds down.
  - The truncation band plus interval fallback follows the filter pattern of Shewchuk's adaptive predicates (1997).

### 6. Follow-ups (each measurable)
1. **Certified fast CI guard and exact EWS.** Covers the full v2.2 rule, now 26–74× in exact mode. Vectorise FP_E5 Thms 3.1/3.2/3.5 (E_Q, E_N, E_var; 7 extra additive statistics). Recompute exactly only the contexts in the band. Target: exact CI decisions at **≤ 1.15× the binary64 EWS cost**, against 23× today (239 → about 12 ms at N = 32768), a more than 15× wall-time cut of the exact guard.
2. **τ-free per-context prior table.** Use last-epoch per-prompt means or a value-head prediction, with a staleness fallback to the global c. Target: e7 relative advantage error 0.47 → 2.6·10^-3 (ρ 214 → 0.5) under between-context spread. That is strictly tighter finite-precision stability on heterogeneous batches, which a global shift cannot reach.
3. **Exact-unbiased store of A.** Use SR (`sr_1_8_7`) for the final advantage store, which is exact in binary32 after the shift for |x̃|, |b̃| ≥ 2^-17. This removes the remaining RN bias of up to (u/2)|∇p| (FP-E1 Thm 1.3), so the whole (1,8,7) pipeline becomes exactly unbiased: bias 0.2u → 0, measurable by exact enumeration.
