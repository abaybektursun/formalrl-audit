# KILL-D1 — exact one-pass JSD, the canonical low-mantissa KL basis, and pilot-free non-negative forms

Problem: D1. Coordinator: `math-swarm-1-semisep-divergences`. Theorem: `theorems/THM-D1-streaming-divergence-monoids.md`.
Script: `python kills/kill_d1_counterexamples.py` (under 1 s; output below copied from a run on 2026-12-03).
Pytest nodes that hold the same counterexamples: `verify/test_thm_d1_streaming_divergence_monoids.py::`
`test_jsd_non_interchangeable_prefixes_with_identical_partition_statistics`,
`test_jsd_translates_are_linearly_independent_no_finite_one_pass_scheme`,
`test_low_mantissa_conditioning_canonical_vs_nonnegative`.

| id | conjecture | verdict |
|---|---|---|
| D1-K1 | Skew JSD_λ (item 1 of D1 as posed) has an exact one-pass associative monoid of fixed dimension `k`, like KL | **false** for every differentiable summary whose dimension does not depend on `M` (THM-D1 Thm 4: a block of `n` coordinates needs `≥ n−1` numbers). Same for `KL(p‖m)` alone, total variation and the triangular discrimination (`notes/coord1/HUNT-D1.md` Thm 1, Cor. 2, continuous states) |
| D1-K2 | The canonical one-pass KL statistics `(Σe^x, Σe^y, Σe^x(x−y))` are accurate on a (1,8,7)/binary32 engine | **false** as `p → q`: absolute error `O(u)` independent of KL, relative error up to 0.33 here (1.3 in the THM-D1 sweep) |
| D1-K3 | The non-negative pilot form `KL = Σp_iφ(y_i−x_i+c) − φ(c−s)` is accurate for any pilot, e.g. `c = 0` | **false** under a logit shift: relative error up to 36 with `c = 0`; a pilot from the first 64 coordinates gives `≤ 4.2e−4` |

## D1-K1

*Counterexample (a).* Two prefixes of 5 coordinates, `y_j = x_j + d_j`, `d = (−1.5, −0.5, 0, 0.7, 1.6)`, weights `e^{x_j}`
`w_0 = (0.9, 1.1, 1.0, 0.8, 1.2)` and `w_1 = w_0 + 0.05·ν`, `ν` the null vector of the four linear constraints
`Σw_j = Z_p`, `Σw_je^{d_j} = Z_q`, `Σw_je^{d_j}d_j = Σe^y(y−x)`, `Σw_jd_j = −Σe^x(x−y)`. Common suffix coordinate `(0.3, −0.4)`.

    D1-K1(a) two 5-coordinate prefixes, common suffix (0.3, -0.4):
       max |difference of (Zp, Zq, sum e^x(x-y), sum e^y(y-x))| = 1.8e-15
       |KL difference| = 1.1e-16    |JSD_1/2 difference| = 1.67e-05

Any one-pass scheme whose state after the prefix is a function of the KL statistics (or of anything they determine) gives
the same output for both, while the true `JSD_{1/2}` differs. The audit has an 11-coordinate pair equal on 8 statistics to
`4e−15` with JSD differing by `4.6e−7`, triangular discrimination by `1.0e−5`, TV by `1.2e−3` (`notes/coord1/HUNT-D1.md`).

*Counterexample (b), the obstruction behind the proof.* The probe gradients of JSD are translates `ℓ(d + s)`,
`ℓ(v) = log(λ + (1−λ)e^v)`; their span is infinite-dimensional, whereas the KL kernel `d + s` has rank 2:

    D1-K1(b) rank of [h(d_a + s_b)]_{a,b<=n} at 120 digits (KL kernel h(v)=v has rank 2):
       n =  4: JSD kernel rank  4 (sigma_min/sigma_max = 0.000198), KL kernel rank 2
       n =  8: JSD kernel rank  8 (sigma_min/sigma_max = 3.35e-11), KL kernel rank 2
       n = 12: JSD kernel rank 12 (sigma_min/sigma_max = 7.22e-18), KL kernel rank 2

The geometric decay of the singular values is what makes an ε-approximate one-pass JSD possible (follow-up D1-F1).
What survives: exact JSD value in two passes, per-row cotangents in two, per-coordinate cotangents in three (THM-D1 Thm 5).

## D1-K2

`τ = 15`, `M = 4096`, `x = τ tanh(u/τ)`, `y = τ tanh((u + 0.25 + 0.01ξ)/τ)`, `u ~ N(0, 7.5²)`, `ξ ~ N(0,1)`:

    D1-K2 canonical (S1, S2, S3) on the (1,8,7) engine, tau = 15, M = 4096, q close to p:
       seed 0: KL = 5.65e-04  canonical rel.err 3.26e-01   two-pass non-negative form 5.58e-05
       seed 1: KL = 7.22e-04  canonical rel.err 1.35e-01   two-pass non-negative form 2.81e-04
       seed 2: KL = 6.40e-04  canonical rel.err 2.37e-01   two-pass non-negative form 3.80e-05

Reason (THM-D1 §6(a)): `log Ŝ_1` and `log Ŝ_2` each carry an absolute error up to `E_1 ≈ 4e−3` that does not shrink with KL.
Replacement: the pilot monoid `T^c` (one pass, `k = 3`) or the two-pass non-negative form.

## D1-K3

`y = x + 4 + 0.01ξ` (clipped to the box), `τ = 15`, `M = 4096`:

    D1-K3 one-pass pilot monoid with pilot c = 0 under a logit shift y = x + 4 + 0.01 noise (tau = 15, M = 4096):
       seed 0: KL = 4.66e-05  pilot c=0 rel.err 3.02e+01   pilot from first 64 coordinates 1.89e-04
       seed 1: KL = 4.30e-05  pilot c=0 rel.err 6.91e+00   pilot from first 64 coordinates 4.19e-04
       seed 2: KL = 5.14e-05  pilot c=0 rel.err 3.64e+01   pilot from first 64 coordinates 3.51e-04

With `c = 0` every summand `φ(y_i − x_i) ≈ φ(4) ≈ 50` is non-negative but the result is `Σp_iφ(w_i) − φ(δ) ≈ 50 − 50`:
the error is `≈ u·φ(c−s)/KL`. The form is accurate only when `φ(c − s) ≲ KL`, i.e. the pilot must estimate the partition
ratio to `O(√KL)`; a pilot from a short prefix of the coordinates does this in practice (not a worst-case guarantee).
This independently confirms the symbolic subagent's measurement (`notes/coord1/ALG-D1.md` §6: 0.15 to 26).
