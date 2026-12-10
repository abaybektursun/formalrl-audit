# THM-D2 — Top-K teacher with residual tail: which tail to use, certified value range, gradient bias, (K+1)-bucket monoid

Problem D2 (priority 2). Coordinator `math-swarm-1-semisep-divergences`.
Verification: `verify/test_thm_d2_topk_tail_reconstruction.py` (35 tests, 4.5 s).
Data: `benchmarks/d2_topk_tail/thm_d2_realistic_bias.json`, `thm_d2_complexity.json`.

## 0. Summary for practitioners

* **Train with the clipped student-shaped tail** `q̂_j = clip(λ p_j, ℓ, c)` (Thm 2): on a 405-record production study
  (THEO-D2 §13: `M ∈ {131072, 202048, 262144}`, `K ∈ {32, 64, 128}`, LLM-like softcap-30, Zipf and softcap-10 teachers,
  noisy and temperature-mismatched students) it is never more than 0.5 % worse than the unclipped tail and up to 6.4×
  better; the cap bound at up to 114 tokens. `λ` comes out of the same streaming pass: keep the 128 largest tail logits
  and the smallest one, solve on them and certify exactness (held on all 405 records; fallback Newton on the clip
  pattern, ≤ 4 extra passes). Never the uniform tail (12.7× worse than the best on average for reverse KL) or the
  renormalised top-K loss. A switch to `(clipped + uniform)/2` when the head-only KL exceeds 0.2 nats helped in that
  study (free for forward KL, one extra reduction pass for reverse KL and JSD); the threshold was tuned on synthetic
  data only.
* Without the cap (the common case) this is the **(K+1)-bucket loss** (top-K coordinates + one tail bucket). Its
  gradient is exactly the gradient one gets by filling the teacher tail in the student's shape,
  `q̂_j = ε p_j / p_T`; it needs `K+1` statistics per row
  (`Z_tail` accumulated directly + the `K` gathered student logits). On Zipf-like teachers at `M = 32768` its ℓ1
  gradient bias is 3–15× smaller than the uniform tail's (students built as perturbed teachers — see the caveat below).
  This loss is published (prior art below); what is new here is §3–§7.
* **Report the value with certified bounds**: the bucket divergence (clipped: Thm 2 minimum) is a lower bound for every
  teacher consistent with the oracle; the exact maximum is attained at an explicit vertex (§4). As a point estimate,
  bucket KL + ε·(head-only KL) had mean relative error 0.25 in the study (clipped 0.39, uniform 5.2) — a heuristic that
  assumes tail errors resemble head errors, and it still read 75–87 % low under the softcap-10 teacher.
* **Have the oracle send `log Z_tail`** (or `log ε`), not only `log Z_q`: computing `ε = 1 − Σ_I q_i` in binary32 has
  median relative error 2.6e−2 at `ε = 1e−5` and 1.8 (no correct digit; `ε̂ ≤ 0` in 5 of 12 seeds) at `ε = 1e−7`;
  `exp(log Z_tail − log Z_q)` stays ≤ 5.7e−7.
* The uniform tail is the worst-case-optimal (minimax) reconstruction of the teacher itself (§3) — useful only when
  nothing is known about the tail shape.

**Prior art (literature scout, `notes/coord1/literature/LIT-A3-D2.md` §3; flags there).** The (K+1)-bucket loss
("ghost token", "tail token", "bucket loss") and the student-shaped tail target are published: Anshumann et al. 2025
(App. A.5 gives exactly the target `ε p_j/p_tail`), Dasgupta, Cohn, Baldwin 2026 (arXiv:2602.20816, Eq. 2: the chain-rule
split), Prasanna et al. 2026 (arXiv:2610.11012), DistillKit, TA-OPD (arXiv:2608.14728), ResOPD (arXiv:2610.04882); the
uniform tail is "label smoothing" there and underperformed. Theorem 1 restates these with a proof. Not found in the
literature: the capped/floored feasible set and Thm 2 (found independently by the scout and by two subagents), the exact
value range (Thm 4), the gradient-bias bounds (§5), and the precision analysis (§7) — every implementation the scout
read computes the tail as `1 − Σ`, and `log1mexp` on `log Z_q` does not help (ε returned as 0 below ~1e−6).

**Caveat on §5's realistic table.** The student is a perturbed copy of the teacher, which favours the student-shaped
tail; a student whose tail disagrees with the teacher's would reverse the ranking (theory subagent's 18-instance study:
1.13–4.50× smaller forward-KL gradient error, but 0.83–4.0× for JSD, and uniform better in 1 of 18 on value error).

## 1. Setting

Student logits `x ∈ (−τ, τ)^M`, `p = softmax(x)`. Oracle: index set `I` (`|I| = K`, the teacher's top-K), `y_I`,
`log Z_q` (+ optionally `log Z_tail`). Known: `q_I`, `ε = 1 − Σ_I q_i`, cap `c = min_I q_i`, floor `ℓ = e^{−τ_q}/Z_q` if the
teacher is softcapped (else `ℓ = 0`). Consistent teacher tails `Q = {q_T : ℓ ≤ q_j ≤ c, Σ_{j∉I} q_j = ε}`, `n = M − K`.
`D_f(P‖Q) = Σ_j Q_j f(P_j/Q_j)` (`f` convex, `f(1) = 0`); both argument orders are f-divergences (KL, reverse KL, χ²,
Hellinger², JSD_λ, TV all tested). Coarse vectors: `P^c = (P_I, Σ_{j∉I} P_j)`.

## 2. Theorem 1 (student-shaped tail = (K+1)-bucket divergence = universal lower bound)

For every f and both orders, with `q_ss = (q_I, ε p_T/p_tail)`:
`D_f(p‖q_ss) = D_f(p^c‖q^c)`, `D_f(q_ss‖p) = D_f(q^c‖p^c)`, and for every `q_T ∈ Q`: `D_f(p^c‖q^c) ≤ D_f(p‖q)`,
`D_f(q^c‖p^c) ≤ D_f(q‖p)`.
*Proof.* On the tail `q_ss,j/p_j = ε/p_tail` is constant, so the tail terms sum to `p_tail f(ε/p_tail)` — the bucket term.
The inequality is the data-processing inequality for the merge map (Jensen on each bucket). ∎
For KL: `KL(q‖p) − KL^{K+1} = ε·KL(q̃_T‖p̃_T)` (chain rule), and `∂KL^{K+1}(q‖p)/∂x_j = p_j − q_ss,j` exactly.

## 3. Theorem 2 (capped/floored case) and Theorem 3 (uniform tail is minimax)

**Thm 2.** If `ε p_j/p_tail > c` for some tail `j` (or `< ℓ`), `q_ss ∉ Q`. Then
`argmin_{q∈Q} D_f(p‖q) = argmin_{q∈Q} D_f(q‖p) = clip(λ p_T, ℓ, c)` with `λ` set by `Σ clip(λp_j, ℓ, c) = ε`, for every
strictly convex `f` (the same point for all f).
*Proof.* Both objectives are separable; `∂/∂q_j` is `f(t_j) − t_j f'(t_j)` (`t_j = p_j/q_j`) or `f'(q_j/p_j)`, each a strictly
monotone function of the ratio `q_j/p_j` alone. KKT with one equality multiplier: interior coordinates share one ratio
`λ`, upper-clipped ones have `λ p_j ≥ c`, lower-clipped `λ p_j ≤ ℓ`. That is the clip form, independent of `f`. ∎
The minimum is then a lower bound for every consistent teacher, strictly above `D^{K+1}`.
Tested: SLSQP from 6 starts never beats the water-filling point and converges to it (`< 2e−4`) for 6 divergences ×
2 orders, with and without a binding cap.

**Thm 3.** For any loss `L(q_T, q̂_T)` convex in `q̂` with `L(πq, πq̂) = L(q, q̂)` for permutations `π`, the uniform tail
`ε/n` minimises `R(q̂) = max_{q∈Q} L(q, q̂)` among reconstructions with mass `ε`.
*Proof.* `Q` is permutation invariant, so `R(πq̂) = R(q̂)`; `R` is a maximum of convex functions, so
`R(mean_π πq̂) ≤ mean_π R(πq̂) = R(q̂)`, and `mean_π πq̂` is the uniform vector. ∎
This covers the gradient error of `KL(q̂‖p)` (`= q − q̂` on the tail, independent of `p`), ℓ1, `KL(q‖q̂)`, `JSD(q, q̂)`.
Tested against 300 random reconstructions, the student shape and the clipped student shape. Scope (independent check by
the theory subagent, `notes/coord1/THEO-D2.md`): the mass-`ε` restriction matters — without it ℓ1 and ℓ∞ have strictly
better (median / midrange) constants; within it uniform is the unique minimiser for ℓ1, ℓ2, ℓ∞, KL, JSD unless `Q` is a
point. For losses that depend on `p` the uniform tail is not minimax: for the reverse-KL gradient an explicit `n = 4`
instance beats it by 20.7 % in the worst case, and no reconstruction is minimax for gradient and value simultaneously.

## 4. Theorem 4 (exact value range over consistent teachers)

`min_Q D_f` is attained at the Thm-2 point. `max_Q D_f(p‖q)` and `max_Q D_f(q‖p)` are attained at the **anti-sorted
vertex**: value `c` on the `m = ⌊(ε − nℓ)/(c − ℓ)⌋` tail coordinates with the smallest `p_j`, the remainder on the next,
`ℓ` elsewhere.
*Proof.* A convex function on the polytope `Q` attains its maximum at a vertex (all coordinates at `ℓ` or `c` but one).
For perspective functions `h(p, q) = q f(p/q)` (or `p f(q/p)`), `∂²h/∂p∂q = −(p/q²) f''(p/q) ≤ 0` (resp. `−(q/p²)f''(q/p)`):
submodular, so exchanging values between two coordinates never helps unless larger `q` sits on smaller `p`. ∎
The point estimate minimising the worst-case absolute error of the value is the midpoint of `[min_Q, max_Q]`.
Without a floor (`ℓ → 0`) `max_Q KL(p‖q) → ∞` (tested: increases by > 1 per factor 1e−3 of `ℓ`): reverse-KL and
`D(p‖q)`-type losses need the teacher softcap to be bounded.
Computation: the vertex needs the `m+1` smallest tail `p_j` (a bounded heap in one streaming pass); the water-filling
`λ` is a 1-D monotone root (bisection over passes, or sort the tail once).

## 5. Gradient-bias bounds (bias of `∇_x KL(q̂‖p)` is `q − q̂` on the tail, 0 on `I`)

* ℓ1: `≤ 2(ε − nℓ)` for any reconstruction in `Q`; attained (`ℓ = 0`) when the teacher's tail mass sits where the
  reconstruction has none.
* other losses (THEO-D2 §12, proved there and checked by its own 44-test suite, not by this file's tests): reverse-KL
  gradient bias of the **clipped** (water-filled) or uniform tail `≤ 2 p_T log(c/ℓ) = 2 p_T (y_(K) + τ_q) ≤ 4 τ_q p_T`
  (unbounded as `ℓ → 0`). An earlier version of this line stated it for the unclipped student-shaped tail; that is
  false — the unclipped tail can exceed the cap on one token (instance: bias 1.729 > 1.335); its constant is
  `log Z_T^q + τ_q` instead. JSD_λ gradient bias `≤ 2λ p_T log(1 + 2(1−λ)(ε − nℓ)/(λ p_T))`, finite without a floor.
  Measured biases sit 64–101× (reverse KL) and 6–10× (JSD) below these bounds on the production study.
* uniform tail, exact worst case over `Q`: ℓ2 `= sqrt(m c² + r'² + (n−m−1)ℓ² − ε²/n)` (`r' = ℓ + ε − nℓ − m(c−ℓ)`),
  ℓ∞ `= max(v_max − ε/n, ε/n − v_min)` with `v_max, v_min` the largest/smallest value of the vertex multiset
  `{c × m, ℓ + r' × 1, ℓ × (n−m−1)}`; both attained at a vertex. (An earlier version stated `max(c − ε/n, ε/n − ℓ)`; it is
  wrong when `m = 0`, i.e. `c > ε − (n−1)ℓ` — the confident-teacher case: `n = 7, ε = 0.1, ℓ = 0.001, c = 0.2` gives
  0.0797, not 0.1857 — and when `m = n−1`; found by the counterexample subagent.)

Measured on softcapped Zipf-like teachers (`M = 32768`, `τ = 15`, rank exponent 1.1) with students perturbed by noise
`σ ∈ {0.1, 0.5}`:

| K | σ | ε | KL true | KL^{K+1} | ℓ1 bias student-shaped | ℓ1 bias uniform | ℓ2 student-shaped | ℓ2 uniform |
|---|---|---|---|---|---|---|---|---|
| 32 | 0.1 | 0.546 | 8.89e−3 | 5.60e−3 | 0.048 | 0.680 | 1.6e−3 | 1.7e−2 |
| 32 | 0.5 | 0.546 | 0.135 | 0.0696 | 0.211 | 0.680 | 7.6e−3 | 1.7e−2 |
| 64 | 0.1 | 0.476 | 1.08e−2 | 7.84e−3 | 0.043 | 0.560 | 1.2e−3 | 1.1e−2 |
| 64 | 0.5 | 0.476 | 0.0919 | 0.0326 | 0.190 | 0.560 | 6.4e−3 | 1.1e−2 |
| 128 | 0.1 | 0.411 | 8.43e−3 | 5.89e−3 | 0.036 | 0.450 | 7.5e−4 | 7.1e−3 |
| 128 | 0.5 | 0.411 | 0.0951 | 0.0459 | 0.159 | 0.450 | 3.9e−3 | 7.1e−3 |

The bucket loss underestimates KL by 25–65 % here (heavy Zipf tail: `ε ≈ 0.4–0.55`), so the value needs the §4 bounds
when it is reported; the gradient is far closer to the truth with the student shape than with the uniform tail.

## 6. (K+1)-bucket streaming monoid

Per row: `(Z_tail, x_I)` — `Z_tail = Σ_{j∉I} e^{x_j}` accumulated **directly** and the `K` gathered logits; merge = add
`Z_tail`, take the filled slots (shard merge exact). Loss `F(P^c, Q^c)` with `P^c = (e^{x_I}, Z_tail)/Z_p`; cotangents
`x̄_j = p_j (G_{a(j)} − Σ_a G_a P^c_a)` with `G = ∂F/∂P^c` (`K+1` values) and `a(j)` = bucket of `j`: one more streaming
pass with `K+2` broadcast scalars per row. Tested for KL, reverse KL and JSD, block sizes 1..M+5, 1–4 shards, against
complex-step (`< 1e−11`); for KL, `x̄ = p − q_ss` to `1e−14`. Dimension: if the teacher data `(q_I, ε)` are known while
the student row is streamed (the usual case: they arrive with the row), bucket `KL(q‖p)` needs only 3 numbers
`(Σ_I q_i x_i, Σ_I e^{x_i}, Z_tail)` and bucket `KL(p‖q)` 3 numbers `(Σ_I e^{x_i}(x_i − log q_i), Σ_I e^{x_i}, Z_tail)`,
while bucket JSD needs `K+1` (THEO-D2: proof + 50-digit rank); if the teacher data are not available during the pass, a
block holding `r` of the indices and some tail coordinates needs `r + 1` numbers (tested: rank 4 for `r = 3`). The
`(Z_tail, x_I)` monoid covers every loss in both situations.

## 7. Precision (binary32; (1,8,7) engine)

| ε | `1 − Σ_I exp(y_i − log Z_q)` (binary32) rel. error, median / max of 12 seeds | `exp(log Z_tail − log Z_q)` median / max |
|---|---|---|
| 1e−1 | 2.2e−6 / 4.5e−6 | 3.9e−7 / 5.1e−7 |
| 1e−3 | 1.8e−4 / 4.9e−4 | 1.8e−7 / 5.4e−7 |
| 1e−5 | 2.6e−2 / 4.6e−2 | 3.4e−7 / 5.7e−7 |
| 1e−7 | 1.8 / 4.6 (`ε̂ ≤ 0` in 5 of 12) | 2.3e−7 / 2.3e−7 |

(`M = 32768`, `K = 64`, `log Z_q ≈ 14`; an earlier single-seed table was the best of 12 seeds at `ε = 1e−5`.) Bound for
the direct form: `(|log Z_tail| + |log Z_q| + |log ε| + 4)·u32·1.01` — `|log ε|` is the rounding of the subtraction, the
constant covers the binary32 `exp` (measured up to 3.57 u32). Without `|log ε|` 242 of 20000 random production-range
pairs violate the bound (worst 1.66×); with `+2` instead of `+4` 678 of 2e6 small-log pairs do (worst 1.27×); the stated
form holds on 8e7 production-range draws (worst 0.944, precision subagent) and on both stress sets here (asserted).

Production shapes (precision subagent, `notes/coord1/PREC-W2.md`; 288 instances, `M ∈ {131072, 202048, 262144}`,
`K ∈ {32, 64, 128}`, ε from 1e−1 to 1e−7): a-priori worst relative error of ε when the oracle sends `log Z_tail` and
`log Z_q` ≤ 3.1e−5 (binary32 oracle) / 6.3e−6 (binary64), sending `log ε` ≤ 2.6e−5 / 1.2e−6; measured ≤ 2.1e−6 and
≤ 1.3e−6 at every ε; subtraction 8–19 relative error at ε = 1e−7 with non-finite KL in 19 of 36 cases. Bucket KL value in
the non-negative shared-shift form ≤ 3.6e−6 (log-ratio form 3.9e−3–9.2e−3 when the student is close); gradient from the
`K+2` broadcast scalars ≤ 2.0e−5 ℓ1-relative. Keep `y_I` and the log scalars in binary32 ((1,8,7) `y_I` already puts
5–7 % into ε at ε = 0.1). The
student side is the same: `1 − Σ_I p_i` loses all digits once `p_tail ≲ 1e−7`, while `Z_tail` accumulated on the
(1,8,7)/binary32 engine has relative error `≤ E_1 = u + γ_{4095}(1+u)` at every tail mass (asserted).

Audits (`notes/coord1/HUNT-W2.md`, `PREC-W2.md`): by subtraction, `ε̂ ≤ 0` (NaN loss) occurred in 17–21 of 40
instances at `ε = 1e−7`, and an adversarially rounded `log Z_q` flips the sign of the bucket tail gradient at
`ε = 2e−6`; (1,8,7)-stored teacher logits are already 9 % off at `ε = 0.1`. Send `log Z_tail` (or `log ε`) in binary32 —
not `log ε` in (1,8,7), whose error is `≈ u|log ε|`. Scope of Thms 1–2: f-divergences (and monotone transforms such as
Rényi with `α > 0`); they fail for W1, cross-entropy without the entropy term, and Rényi `α < 0`.

## 8. Complexity (student `M = 262144`, `d = 1024`, `r = 16`; per evaluation)

Teacher wire per row: dense `M` scalars vs oracle `2K + 2` (indices, values, `log Z_q`, `log Z_tail`): 2016× less at
`K = 64` (4.3e6 vs 8.6e9 scalars at `N = 32768`). Student side: identical to THM-D1 §7 with `K+1` statistics —
materialised/row-blocked single worker (zero regression at `N = 1024`), streaming (×1.40 MACs) only when sharded or a
row does not fit; sharded (`P = 4`) adds `(P−1)·N·(K+1)` reduce scalars (2.0e5 at `N = 1024`, `K = 64`).

## 9. Verification map

| claim | test |
|---|---|
| Thm 1 | `test_student_shaped_tail_equals_K_plus_1_bucket_divergence`, `test_coarse_divergence_is_a_lower_bound_for_every_teacher` (7 divergences) |
| Thm 2 | `test_clipped_student_shape_minimises_every_f_divergence[cap_binds = False/True]` |
| Thm 3 | `test_uniform_tail_is_minimax` |
| Thm 4 | `test_exact_range_over_Q` (7 divergences, brute force over all vertices), `test_reverse_kl_range_is_unbounded_without_floor` |
| §5 | `test_gradient_bias_bounds_and_attainment`, `test_realistic_bias_table` |
| §6 | `test_bucket_monoid_forward_shards_and_cotangents`, `test_bucket_monoid_dimension_is_minimal` |
| §7 | `test_tail_mass_by_subtraction_loses_relative_accuracy`, `test_tail_mass_by_subtraction_over_seeds`, `test_student_tail_sum_direct_vs_subtraction_on_the_engine` |
| §8 | `test_complexity_table_and_guard` |

## 10. Limitations

Ties at the K-th teacher value make `I` ambiguous; the theory holds for any `I` with `q_j ≤ c` off `I`. Brute-force checks
use `n ≤ 7` tail coordinates; the realistic table is one synthetic teacher family. No impl module (priority 2).
