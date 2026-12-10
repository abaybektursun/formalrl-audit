# THM-H3 — Stochastic Soft-Snell Halting: Unbiased Gate Gradients from Noisy Per-Depth Losses, Bias-Corrected Gibbs Targets, (1,8,7) State Tapes and a Compute Guard

**Problem:** H3 (Track H, priority 0; cross-track E×F follow-up of THM-F1 §7).
**Coordinator:** math-swarm-4-combinatorial-unification.
**Sources:**
* `notes/coord-4/h3_theory.md` (h3-theorist; full proofs, scripts in `scratch/coord-4/h3-theorist/`);
* `notes/coord-4/h3_precision.md` with `verify/h3_precision_checks.py` (h3-precision);
* `benchmarks/h3_halting/RESULTS.md` (h3-impl);
* `notes/coord-4/literature/prior_art_w2_H3_G6_H6.md`.

**Drop-in:** `impl/h3_stochastic_soft_snell.py` (247 lines). API: `soft_snell`, `policy_value_and_grad`,
`pathwise_gate_grad`, `stopvalue_gate_grad`, `score_function_grad`, `sample_halts`, `snell_target_biascorr`
(jackknife by default) and `halting_guard`. Stored-state rounding is stochastic by default (`rounding="rn"` is opt-in), seeded via
`rng=`. `halting_guard(..., compact=True|False)`: without row compaction, halting saves 0% and the guard turns it off. **Test:** `verify/test_thm_h3_stochastic_soft_snell.py`, 41 tests in about 5 s:
* mpmath oracles < 1e-11;
* Monte Carlo unbiasedness under correlated noise;
* the bias-correction and variance tables;
* the gated `(1,8,7)` bounds from `verify/h3_precision_checks.py`;
* edge cases; 7 of 7 mutants caught.

## 0. Actionable recipe

| decision | default | why |
|---|---|---|
| gate training signal | the **fixed-policy pathwise gradient** `G(ℓ̂) = dL/da` at the noisy losses (`pathwise_gate_grad`) | exactly unbiased for any noise correlation (Thm 1); SGD converges to the right gate. Regressing onto plug-in Gibbs targets does not: it ends 0.78 logits off, against 0.027 for `G(ℓ̂)` |
| noise design | **common random numbers**: score all `P` depths on the same sampled continuation | `J·1 = 0`, so shared noise cancels: variance × `(1 − ρ)`, a 5× cut at `ρ = 0.8` |
| Gibbs target / value from `K` samples, averaged over many steps (monitoring, distillation) | **jackknife** (removes the persistent bias; can raise one-shot MSE up to 2.4× and over-correct, kill H3-3) `W_JK = K·W(ℓ̄) − (K−1)·mean_k W(ℓ̄_{−k})` | bias of order `1/K²`; correction bounded for every `β`. The delta method grows like `1/β`. Randomized truncation (Blanchet–Glynn) is unbiased but 5–17× worse at equal budget |
| sampled-depth gradient (only if the forward pass must stop early during training) | stop-value baseline, or leave-one-out over `K` halts | unbiased (Thm 3). Pathwise wins on variance × compute in 21 of 24 settings. In the impl's grid the ratios are 1.8–4.1× for the stop-value estimator (the best sampled-depth option) and 2.2–212× for leave-one-out. Sampled depth wins only with *independent* noise, `P = 48` and `E[L]/P ≤ 0.12`, by at most 2.5× |
| `(1,8,7)` state tape | recentred `Z̃_l = e^{−(W_l − m_l)/β}` with `m_l = min_{j≥l} ℓ_j` recomputed in fp32, stochastic rounding, guard `r = Δ/β − log λ0 ≤ 80`; otherwise keep `W − min ℓ` in fp32 | gate-logit error ≤ `u·E[remaining Gibbs depth]` for every `β`. Measured 0.010–0.043, against 0.47–14 for storing `W` |
| `q*` | binary32 softmax of `−ℓ/β + log p0` computed directly, never from stored hazards | 3.5e-5 against up to 0.043 |
| inference guard | `halting_guard`: halt iff the roofline time with compacted surviving rows is below `(1 − 0.02)×` fixed depth | gate cost is ≤ 3.9e-5 of a block; tile granularity decides. Guarded saving is never negative |

## 1. Setting

Depths `l = 1..P`, prior `p0(l) = λ0(1−λ0)^{l−1}` (`p0(P) = (1−λ0)^{P−1}`), `a_0 = logit λ0`, and
`L(q) = Σ q_l ℓ_l + β·KL(q‖p0)`. Deterministic theory (THM-F1 §7, known in substance from PonderNet,
arXiv 2107.05407):
* Gibbs optimum `q*_l ∝ p0(l) e^{−ℓ_l/β}`;
* soft Snell recursion `W_l = −β log(λ0 e^{−ℓ_l/β} + (1−λ0) e^{−W_{l+1}/β})`;
* `dW_1/dℓ_l = q*_l`;
* for a gate with logits `a_l`: `dL/da_l = q_l(1−λ_l)c_l − λ_l Σ_{j>l} q_j c_j` with
  `c_j = ℓ_j + β log(q_j/p0_j)`.

New here: the losses are **random**. `ℓ̂ = ℓ + ε` with `E ε = 0` (sampled continuations or rewards), in
any correlation structure across depths.

## 2. Statements and proofs

**Theorem 1 (pathwise gate gradient is affine, hence unbiased).** For a fixed policy `a`, **chosen
independently of the noise in `ℓ̂`**,
`G(ℓ) = dL/da = J ℓ + G(0)`, with `J[l,l] = q_l μ_l`, `J[l,j] = −λ_l q_j` (`j > l`) and 0 otherwise. Then:
(a) `J·1 = 0`;
(b) for every joint law of `ℓ̂` with mean `ℓ`, `E G(ℓ̂) = G(ℓ)` and `Cov G(ℓ̂) = J Σ Jᵀ`;
(c) for equicorrelated noise, the variance is scaled by `(1 − ρ)`;
(d) with `a = a_θ(x)` and pathwise `ℓ̂_θ`, `Σ_l q_l ∇_θ ℓ̂_l + Σ_l G_l(ℓ̂)·∇_θ a_l` is unbiased for `∇_θ L`. If
the noise law depends on `θ` (RL rollouts), the `ℓ`-part needs the THM-E1/E2 score estimators.

*Proof.* In A6.3(b), `q` depends only on `a`, so `G` is affine in `ℓ` with the stated `J`. The row sum is
`q_l μ_l − λ_l S_l = S_{l−1}λ_l μ_l − λ_l S_{l−1}μ_l = 0`. The rest is linearity of expectation and
`Cov(JX) = J Cov(X) Jᵀ`. ∎

**Theorem 2 (bias of plug-in Gibbs targets).** With `ε̃_l = ε_l − q*·ε`, exactly
`E W(ℓ̂) − W(ℓ) = −β E log Σ_l q*_l e^{−ε̃_l/β} ≤ 0` (Jensen; `W` is concave), and to second order
`≈ −Var_{q*}(ε̃)/(2β)`. This is an approximation, **not a bound**: rare-success Bernoulli losses exceed it
by 1.41× at `β = 0.2` (2.37× at `P = 16`), and the ratio is unbounded as `β → 0`. The exact law above, through
the noise's moment-generating function, is the bound (kill H3-2). For `K`-sample means the bias is about `−v/(2βK)`, and the jackknife removes the
`1/K` term. The target logits `a*_l = a_0 + (W_{l+1} − ℓ_l)/β` inherit a bias of order `1/β²` that pushes
the gate to continue too long.
*Proof:* `W(ℓ + ε) − W(ℓ) = −β log Σ q*_l e^{−ε_l/β}` (Gibbs reweighting); centre, then apply Jensen and a
Taylor expansion (note §2). ∎

**Theorem 3 (sampled-depth estimators).** Suppose the halting coins are independent of the loss noise and
the `K` halts are drawn independently (with replacement), with `K ≥ 2` for leave-one-out. Without
replacement, or with std-normalised advantages, leave-one-out is biased by 3.8–4.7×, and `K = 1` is undefined
(kill H3-4).
Then the per-step stop-value-baseline score-function estimator, and the leave-one-out baseline over `K`
halts per row, are unbiased for `dL/da`. Including a sample in its own baseline scales the expectation by
exactly `(1 − 1/K)`. The stop-value estimator has a closed-form second moment (note §3).

**Theorem 4 (rounded state tape; first order in `u`).** Store `Ẑ_l` in `(1,8,7)` with relative per-step
error `η = u/(1−u) + 6u₃₂`. The state error is damped by `(1 − λ*_l)` per step, so
`|â*_l − a*_l| ≤ η·E_{q^{(l+1)}}[remaining depth] ≤ η·min(P − l, 1/(1 − κ))`, with `κ` from THM-F1 A6.5(b),
**independently of `β`**.

Storing `W` instead incurs `η_W ≈ u(Δ/β + L0)`, amplified by `1/β`. Under stochastic rounding the error is
unbiased, with RMS `≤ 2^-8·√min(P, 1/(1−κ²))`. Round-to-nearest leaves a batch-coherent bias (4.6e-3
against 9.5e-5 with SR on 8,192 near-identical tokens). Rounding dominates the Monte Carlo error only once
`K > (σ/β)²/(2^-16·N₂)` (8192 / 4096 / 1365 at `P = 8 / 16 / 48`, `σ/β = 1`); keep the state in fp32
beyond `K/10` of that. Range guard: `Z̃` underflows when `r = Δ/β − log λ0 > 87`; use 80.

**Proposition 5 (compute).** With i.i.d. halting laws and compaction of active rows between depths, the
expected work is `Σ_l T_B(N·Pr(L ≥ l))`, padded to the block size. The gate adds at most 3.9e-5 of a block.
Halting pays iff `E[L] ≤ P(1 − g − B_M/N)`-type tile conditions hold, which the guard evaluates exactly
under the roofline model. The guard assumes active rows are **compacted** between depths, and it uses per-depth row counts, not the
mean depth. In a synchronous batch without compaction the batch maximum depth governs (cf. arXiv 2610.32246),
and there is essentially no saving at `P = 8` for tiles of 64 or more rows. Use the guard only with
compaction.

## 3. Measured tables

**Guarded wall-time saving** (roofline, H100-class constants in `impl.HW`; soft-Snell stop law; "off" means
the guard keeps the fixed depth, so the saving is never negative):

| P | E[depth] | H | N=1024 | N=4096 | N=32768 |
|---|---|---|---|---|---|
| 8 | 7.52 | 2048 | off (0%) | 2.5% | 3.9% |
| 8 | 7.52 | 6656 | 3.8% | 4.4% | 5.3% |
| 16 | 13.98 | 4096 | 7.7% | 10.6% | 11.5% |
| 48 | 29.25 | 2048 | 26.6% | 35.3% | 37.3% |
| 48 | 29.25 | 6656 | 30.8% | 37.1% | 38.4% |
| any | ≈ P ("late" law) | all | off | off | off |

**Estimators.** Score-function versus pathwise, variance × compute: 2.2–1400× in favour of pathwise.
Jackknife at `β = 0.2`, `K = 4`: persistent logit bias 0.218 → 0.014. Plug-in target bias at `K = 4`:
−1.57e-2 (≈ 39 standard errors), corrected to 6.7e-4 (jackknife) and 6.8e-4 (delta method).

## 4. Prior art

PonderNet (expected per-step loss plus KL to a geometric prior), ACT, Ouro (exact expectation over depths)
and RL-Halting (single-depth REINFORCE) are known. So are the debiasing tools: Rhee–Glynn, Blanchet–Glynn,
SUMO, Shi–Cornish and the jackknife.

Not found, hence new here:
* unbiased gate gradients under **noisy** per-depth losses via the affine structure;
* the common-random-numbers corollary `J·1 = 0`;
* the exact plug-in bias and its direction;
* the `β`-independent rounded-state bound for the recentred `Z` tape;
* the tile-aware guard.

## 5. Refuted shortcuts (kills H3-1 … H3-6)

| kill | false statement | true instead |
|---|---|---|
| H3-1 | the plug-in gradient is unbiased even if the same samples choose the policy | it averages 0 against a true +0.0315; keep the policy fixed with respect to the noise |
| H3-2 | the plug-in target bias is at most `Var/(2β)` | MGF law; non-Gaussian noise exceeds it |
| H3-3 | the jackknife is never worse than plug-in | one-shot MSE up to 2.42× worse; use it for averaged targets only |
| H3-4 | leave-one-out over halts is always unbiased | only for independent halts, `K ≥ 2`, unnormalised |
| H3-5 | storing `Z` in `(1,8,7)` is safe for `β ≥ 1e-2` | only for `|W|/β ≤ 87.3`; the range guard uses 80 |
| H3-6 | halting never costs more than running all depths | it costs 1.0000157× in dense 128-row tiles; the guard turns it off |

## 6. Not proven

* The rounding theorem is first order in `u`.
* There is no closed-form leave-one-out variance under shared noise.
* The roofline constants are a model, not measured device kernels.
