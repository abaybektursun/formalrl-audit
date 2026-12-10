# THM-D9 — Clipped student tail inside the fused top-K distillation head (in-pass λ solve with certificate)

Problem D9 (priority 1). Coordinator `math-swarm-1-semisep-divergences`.
Implementation: `impl/d9_clipped_tail_head.py` (249 lines; uses impl/d8's `_check`, `_cells`, `row_tile`, `sram_bytes` and
D7's tile helpers). Verification: `verify/test_thm_d9_clipped_tail_head.py` (19 tests, 1.3 s; independent dense binary64
water-filling oracle, complex-step, bitwise D8 parity, true-teacher gradient error). Data:
`benchmarks/d9_clipped_tail/thm_d9_cost.json`. Mutation check: `scratch/coord1/lead/w4_mutations.py`. Design:
`notes/coord1/THEO-D8.md`; benefit study `notes/coord1/THEO-W4.md`; attacks `notes/coord1/HUNT-W4.md`.

## 0. Status

| claim | status |
|---|---|
| Loss = min over consistent teacher tails of the bucket KL = `Σ_c Q_c φ(t_c)` with the KL-closest tail `q_j = clip(λ p_j, ℓ, c)` (THM-D2 Thm 2), for certified rows, Newton rows, floors, ties, degenerate teachers, K = M − 1, ε = 0, −inf teacher logits, inactive rows | vs dense water-filling oracle `< 1e−11` |
| Gradient = `S_Q p_j − q_j` (Danskin) through the softcap into h, W, b | vs complex-step of the oracle (pattern frozen) `< 1e−11` |
| Rows where the student-shaped tail violates neither cap nor floor are **bitwise impl/d8**: loss, gh, gW, gb (fp64 and bf16) | asserted (`np.array_equal`) |
| Certificate: λ from the top-mc tail candidates is exact when A < mc are capped and no floor binds; then no extra pass | proved (§2); certified 100 % of clipped rows on every no-floor family tested (M = 3000–32768, K = 32–128; THEO-D8: 405/405 records at M ≤ 262144) |
| Uncertified rows: safeguarded Newton on the staged logits, exact on termination (free mass as a log-sum, no underflow); raises instead of returning an inexact λ if it has not converged in 60 passes; degenerate rows (`n c ≤ ε`, `n ℓ ≥ ε`) in closed form | asserted (mc = 2 and mc = 4 force it). Pass counts (hunt-w4): 0 for certified and degenerate rows, 4–9 for flat-tail / floor-binding / near-degenerate rows, up to 22 for geometric student tails with thousands of capped tokens at a 60-nat span (softcap 30). Without a softcap and with spans ≫ 60 nats, monotone Newton may need ~#capped passes, and the module then raises (tested) |
| Gradient error vs the TRUE teacher: ℓ1 never higher than the unclipped tail (theorem); ℓ2 > 20 % lower on cap-binding families | proved (THEO-W4 G3); measured pooled ℓ2 ratio 0.39–0.64 (asserted ≤ 0.80), ≤ 1.005 on every row |
| (1,8,7)/binary32: same clip decisions as binary64 on the same operands, loss 1.2e−8 relative, log λ 1.1e−6 | measured, asserted at 1e−5 |
| MACs = D8 = D7's guarded count at every N; SRAM ≤ 192 KiB at D8's row tile (mc = 64 at K = 32, 128 at K = 64/128); at the few K where D8's tile is within 1 KiB of the limit (59, 60, 250, 251, 632, 633) the next smaller row tile | counted / asserted |

## 1. Operator

Same wire as D8 (I, y_I, log Z_q, log Z_tail^q) plus a global teacher softcap τ_q (None: no floor). Derived per row:
`y_K = min_I y_i` (finite entries), cap `c = e^{y_K − log Z_q}`, floor `ℓ = e^{−τ_q − log Z_q}` (set to 0 when
`(M − K)ℓ ≤ 2^{−24} ε`; the target then moves by at most 2^{−23} ε in ℓ1, LIT-W4 §2.5), `ε = e^{log Z_tail^q − log Z_q}`.
Consistent tails: `{ℓ ≤ q_j ≤ c, Σ_T q_j = ε}`, which contains the true teacher tail. Loss per row:
`L(z) = min_{q_T} Σ_c Q_c φ(log P_c − log Q_c)` over the K slots and the tail tokens. Its unique minimiser is
`q_j = clip(λ p_j, ℓ, c)` with `G(λ) = Σ_T clip(λ p_j, ℓ, c) = ε` (THM-D2 Thm 2). Free tokens share
`t = −log λ`, so they collapse into one cell with mass `ε_free = ε − A c − B ℓ`.

## 2. Algorithm and proofs

**Pass 1** (D8's pass 1 with identical arithmetic, plus):
* the `mc` largest tail logits, as values only. The structure is updated per tile as the top-mc of
  (candidates ∪ tile tail), an exact monoid under any tiling, order or sharding;
* the residual tail sum `R` of every other tail token (direct, rescaled to the tail's running max);
* the tail minimum.

**Detection.** The unclipped (D8) target is `λ_0 p_j` with `λ_0 = ε/P_T`. A row clips iff
`log Z_tail^q + m_T − lse_T > y_K` (the largest tail token exceeds the cap) or the minimum test fails against ℓ. Other
rows take D8's cells and pass-2 expressions, so they are bitwise D8.

**Certified solve** (candidates `v_0 > … `, sorted). For A = 1, …, mc − 1:
`log λ_A = log ε + log1p(−A c/ε) − log(R + Σ_{k≥A} e^{v_k − m_T}) − (m_T − lse)` (suffix sums, no subtraction).
Pattern A is consistent iff `λ_A p(v_{A−1}) ≥ c > λ_A p(v_A)`.
*Lemma (certificate).* Let the candidates be the mc largest tail values, with every token outside them ≤ v_{mc−1}. If A
is consistent with A < mc and `λ_A p_min ≥ ℓ`, then `clip(λ_A p, ℓ, c)` sums to ε, so λ_A = λ*.
*Proof.* Tokens with value ≥ v_{A−1} are capped. Every other token has `λ_A p_j < c` (it is ≤ v_A < v_{A−1}, using
consistency; the residual tokens are ≤ v_{mc−1} ≤ v_A) and `≥ ℓ`, so it is free. Then
`G(λ_A) = A c + λ_A (R + Σ_{k≥A} e^{v_k})e^{m_T − lse} = ε`, and G is strictly increasing on the free part. ∎
Consistency forces `v_{A−1} > v_A`, so ties never straddle the boundary. The pass-2 cap test uses the exact logit value:
capped ⇔ `z ≥ v_{A−1}`. That reproduces the solve's pattern bit for bit, ties included.

**Fallback** (no consistent A < mc, or a floor binds). This runs safeguarded Newton on the clip pattern, where each
iteration is one elementwise pass over the staged logits (0 MACs):
* step `λ ← (ε − A c − B ℓ)/S_free`, bracketed by `[ℓ/p_max or ε/P_T, c/p_min]`, with bisection when the step leaves the
  bracket;
* it stops when the step reproduces its own pattern (exact, since G is linear on a pattern);
* degenerate rows (`n c ≤ ε`, all capped; `n ℓ ≥ ε`, all floored) are closed form with 0 passes.

Thresholds are the exact extreme logit values of the final capped and floored sets.

**Loss** (cells, non-negative form `Q φ(t)`, `(P − Q) − Q t` for t > 1):
* I slots: `t_i = (z_i − y_i) − sh`;
* capped: `c φ((z_j − y_K) − sh)`;
* floored: `ℓ φ((z_j + τ_q) − sh)`;
* free aggregate: `ε_free φ(−log λ)`.
Here `sh = lse − log Z_q`. Clipped rows use this uncentred form; unclipped rows use D8's centred form, unchanged.

**Gradient** (Danskin: the minimiser is unique and the constraint set does not depend on z; ALG-W4 D9.1 proved that the
loss is C¹ with this gradient for any S_Q). On clipped rows, S_Q is the **projected** value `1 − μ`, with
`μ = Σ_I (P_i − Q_i) + Σ_cap (p_j − c) + Σ_flo (p_j − ℓ) − expm1(log λ)·P_free` summed over the evaluated coefficients (binary64
per-row sums; P_free direct). This equals the wire S_Q in exact arithmetic. In binary32 it removes the common-mode rounding
of `sh = lse − log Z_q` that the uncentred `t` puts into every coefficient (ALG-W4 D9(c); THEO-D8's μ-projection):
* I slots: `S_Q p_i − q_i`;
* capped: `S_Q p_j − c`;
* floored: `S_Q p_j − ℓ`;
* free: `p_j((S_Q − 1) − expm1(log λ))` (or `S_Q p_j − e^{z_j − lse + log λ}` when log λ > 1);
* then the softcap chain and D7's GEMM nest.

## 3. Floating point (measured)

* **Binary64 vs the oracle:** loss and gradients `< 1e−11` relative in every test, including rows with 100+ floored and
  60 capped tokens.
* **(1,8,7)/binary32 vs binary64 on the same rounded operands** (16 rows, M = 3000, K = 32, 15 clipped):
  * same clip decisions;
  * loss 1.2e−8 relative, `|Δ log λ|` 1.1e−6;
  * gradients 1.5e−3 (h) and 1.7e−3 (W) relative ℓ2, which is the (1,8,7) cast of du as in D8.
* **Precision near the teacher.** Clipped rows can occur near the teacher when the teacher has ties at the top-K cut.
  Clipped rows use the uncentred `t` (absolute error ~ulp(|log Z|)) with the projected S. In alg-w4's setup (16-token
  teacher tie at the cut, student = teacher + η·noise, M = 8192, K = 32, 8 seeds; coefficients read through gb, which
  accumulates du in binary32 without the (1,8,7) cast), the max relative ℓ2 error of the binary32 coefficients is:

  | η (KL) | projected S (this module) | wire S_Q, no projection |
  |---|---|---|
  | 1e−2 (5e−5) | 1.9e−6 | 4.3e−5 |
  | 1e−3 (5e−7) | 1.8e−5 | 2.9e−4 |
  | 1e−4 (5e−9) | 1.9e−4 | 5.3e−3 |

  Asserted at 1e−5 and 1e−4 for the first two rows. With the projection, centring the clipped cells does not matter
  (ALG-W4). The remaining floor is the per-cell rounding of `t`. Unclipped rows keep D8's centred form.
* **Pass-2 thresholds are exact by construction.** Pass 2 reads the same pre-cap logits bit for bit, staged or recomputed
  by the same deterministic `_logits`. So `z ≥ v_(A−1)` reproduces the solve's pattern. A port that recomputes with a
  different GEMM order must clamp the log-space threshold instead (ALG-W4 D9.4: a 1-ulp logit difference gave 1.5e−3).

## 4. Benefit: gradient error vs the true teacher (THEO-W4 metric: e = dz − (p − q), independent of p)

| family (M = 16384, K = 64, 8 rows) | clipped rows | ℓ2 ratio D9/D8, median / pooled / max | ℓ1 ratio median / max |
|---|---|---|---|
| llm_high teacher, noisy student (σ = 1.5) | 8/8 (certified) | 0.430 / 0.443 / 0.703 | 0.865 / 0.929 |
| Zipf teacher, noisy student | 8/8 | 0.413 / 0.393 / 0.678 | 0.914 / 0.951 |
| Zipf teacher, overconfident student (×1.25) | 8/8 | 0.636 / 0.638 / 0.680 | 0.882 / 0.894 |
| llm_mid teacher, soft student (×0.8) | 1/8 | 1.000 / 1.000 / 1.000 | 1.000 / 1.000 |
| teacher softcap 10 (floor binds), noisy student | 8/8 (Newton, 3 passes) | 0.342 / 0.298 / 0.426 | 0.815 / 0.836 |
| llm_mid teacher, well-trained student (σ = 0.5) | 8/8 | 0.832 / 0.815 / 0.934 | 0.951 / 0.976 |

Over 1,200 production rows at M ∈ {131072, 262144}, theo-w4 measured a pooled ℓ2 ratio of 0.635. ℓ2 is the metric that
carries over to the h and W gradients under a random-unembedding model (THEO-W4 G2). ℓ1 gains are small by construction:
≤ 2× the moved mass, median 0.087 of E1. So a > 20 % target in ℓ1 is unreachable; the registry target holds in ℓ2.
Both D8 and D9 losses are lower bounds on the true KL, and D9's target is at least as close to the true teacher in KL as
D8's (Csiszár's Pythagorean inequality, LIT-W4 §2.4).

## 5. Cost (per evaluation; H = 4096, M = 262144, K = 64, training)

| N | MACs (= D8 = D7 guarded) | extra MACs | extra compares (≈ 4NM) |
|---|---|---|---|
| 1024 | 3.30e12 | 0 | 1.07e9 |
| 4096 | 1.32e13 | 0 | 4.29e9 |
| 32768 | 1.06e14 | 0 | 3.44e10 |

Extra per-row state: mc candidates plus tail min and R (pass 1); θ_hi, θ_lo, log λ and c (pass 2). With D8's row tile
this is ≤ 192 KiB (K = 32: mc = 64 at 64 rows; K = 64/128: mc = 128 at 32 rows). Uncertified rows cost 4–22 extra staged
passes with 0 MACs (see §0). In numpy the reference runs 1.1–1.25× D8's time at M = 32768. **Port note:** the "extra
compares" column assumes THEO-D8's buffered threshold admission (1 compare per element plus amortised compactions). The
numpy reference instead does a full top-mc selection of (mc + tile width) values per row and sub-tile. A 1-to-1 port of
that loop would be a sort-merge per tile (hunt-w4). On hardware the candidate structure is the real cost: vLLM's fused
top-32 tracking measured +65 % (LIT-W4 §1.3). The recommended port is a per-row admission gate (`z > threshold`) that
merges only 0.2–7 % of tiles; see follow-up D11.

## 6. Verification map

| claim | test |
|---|---|
| loss + h/W/b gradients vs oracle: certified, Newton, floors | `test_forward_and_gradients_match_dense_oracle` (4) |
| bitwise D8 when nothing clips | `test_bitwise_equal_to_d8_when_the_cap_does_not_bind` (2) |
| certificate rate, Newton = certified result | `test_certificate_rate_and_newton_exactness` |
| ties, all capped, −inf teacher logit, ε = 0, inactive rows | `test_adversarial_rows` |
| K = M − 1, mc = 1, degenerate rows (value and gradient) | `test_degenerate_and_tiny_tail_rows` |
| (1,8,7) engine | `test_low_mantissa_engine` |
| projected coefficients near the teacher | `test_projected_coefficients_near_the_teacher` (2) |
| Newton exact at a 60-nat span, raises at 1164 nats (no softcap) | `test_newton_extreme_span_is_exact_or_loud` |
| true-teacher gradient error (ℓ1 ≤, ℓ2 > 20 % lower) | `test_gradient_error_vs_true_teacher` (5) |
| SRAM, cost | `test_sram_and_cost` |

## 7. Limitations

The numpy candidate structure is a heap-form merge per tile, not the hardware's buffered admission. With floors and
mlo = 1, any binding floor sends the row to Newton. The floor-drop rule (ℓ := 0 when `(M − K)ℓ ≤ 2^{−24} ε`) is an
approximation with a stated bound. When such a tiny floor would bind, the loss differs from the exact oracle by
1.3e−8–7.6e−8 relative (hunt-w4 `d9_floor_drop.py`), below binary32 resolution of the target. Monotone Newton without a
softcap can need ~#capped passes on extreme logit spans (≫ 60 nats); the module raises rather than return an inexact λ. A
sort-based exact solve would remove this; it is not implemented. The (clipped + uniform)/2 mix is not exposed: its pooled ℓ2 is only
−7.4 % and it loses ℓ1/KL dominance (THEO-W4 G9). There is no accelerator timing.
