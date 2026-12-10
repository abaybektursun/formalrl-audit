# KILL-A1 — shortcuts that do not reach the A1 accuracy targets on a (1,8,7)-operand / binary32-accumulate engine

Parent problem: A1 (`theorems/THM-A1-semisep-sub3gemm.md`). Recorded by `math-swarm-1-semisep-divergences`.
Executable counterexamples: `python kills/kill_a1_counterexamples.py` (4 s, fixed seeds; output quoted below) and the
pytest nodes named in each entry (`verify/test_thm_a1_semisep_sub3gemm.py`).
Independent audit with different code: `notes/coord1/HUNT-A.md`, `notes/coord1/PREC-A1.md`.

Engine: `MM(A,B) = fl32(rn(A) rn(B))`, `u = 2^-8`. Targets: forward relative L2 `< 1e-5`, `ā` relative L2 `< 5e-5`.
Operands: 64×64 Gaussian binary32 unless stated. Reference level of the working scheme (two slices, 3 GEMMs): `4.5e-6`.

| id | conjecture (dead) | counterexample / reason | measured |
|---|---|---|---|
| A1-K1 | One engine GEMM per contraction reaches `1e-5`, possibly after diagonal equilibration | The error is first order, `2u + u²` componentwise. Power-of-two scalings commute with `rn` (THM-A1 Lemma 4): the result is bitwise identical. Real scalings only reshuffle the rounding pattern | `2.30e-3`; power-of-two scaled: `2.30e-3`, bitwise identical; best of 200 random real row scalings `2.25e-3`; the audit's optimised three-sided real scalings: `1.40e-3` at best |
| A1-K2 | A rank-`k` correction of the residual `A − rn(A)` recovers two-slice accuracy | The residual is spectrally flat: fraction of its Frobenius norm outside the best rank-`k` approximation is 0.97, 0.89, 0.79, 0.60 for `k` = 1, 4, 8, 16 (`n = 64`). Works only if the operands themselves have rank ≤ 2 | product error `1.2e-3` at `k = n/4` (audit) |
| A1-K3 | Averaging `K` stochastically (unbiasedly) rounded GEMMs reaches `1e-5` with small `K` | Unbiased errors average like `K^{-1/2}`: error·√K = `3.2e-3` for every `K` | `3.19e-3, 1.62e-3, 7.9e-4, 4.0e-4` for `K` = 1, 4, 16, 64; `1e-5` needs `K ≈ 1e5` |
| A1-K4 | Slicing one operand only (2 GEMMs) suffices for generic operands | The unsliced operand keeps its own first-order error `u|A||B|` (THM-A1 Thm 3(d)). Valid only when that operand is (1,8,7)-representable | `1.65e-3` |
| A1-K5 | Two GEMMs built from hi/lo slices reach second order | Proved impossible when a slot can vanish (THM-A1 §8.6 Prop. A: error `> u/2` somewhere). `A_h B_h + A_l B_l` is no better than one GEMM. The best known two-GEMM scheme (full-size slots, §8.6 Prop. B) is of order `u^{3/2}` | hi/lo: `2.30e-3`; full-size slots, `k = 21`: `1.2e-4` (bound `7.3e-4`); neither target met |
| A1-K6 | With enough GEMMs the usual `L = exp(S_i − S_j)` from a binary32 prefix sum meets the targets for `S ≥ −80` | Stagnation: `a_1 = −70`, `a_t = −3e-6` (`C = 256`). The prefix sum cannot resolve the small decays; relative error of `L` is `≈ u32·(i−j)·|S|` (THM-A1 Thm 4(a)) | 3-GEMM pipeline: forward `3.1e-4`, `ā` `3.0e-4`; with double-binary32 prefix sums `6.3e-6`, `4.8e-6` |
| A1-K7 | The 3-GEMM two-slice product guarantees `1e-5` in the worst case | Entries `1 + 2^-8 + 2^-17`: both residuals and the dropped low×low term align; relative error `3.03e-5` in every entry (bound `2u² = 3.05e-5`). No scheme in this model has a worst-case certificate at `1e-5` (`γ_255 = 1.5e-5` already exceeds it) | `3.0339e-5`, also with random signs and exponents |

Also recorded in THM-A1 §1 (not separate registry ids): slicing a row of `M = L∘G` whose entries are all damped by `e^-80`
without a power-of-two prescale (`3.6e-4` instead of `5e-6`), and forming `W = (L∘G)∘Z` instead of `L∘(G∘Z)` when `L∘G`
is subnormal (`3.5e-3` componentwise on `ā`).

pytest nodes: `test_asymmetric_split_and_one_term_cannot_reach_1e5_on_generic_operands` (K1, K4),
`test_power_of_two_equilibration_is_an_exact_noop` (K1), `test_rank_k_residual_correction_fails` (K2),
`test_averaging_stochastically_rounded_gemms_converges_like_inverse_sqrt_K` (K3),
`test_two_product_scheme_is_order_u_to_the_three_halves` (K5),
`test_naive_exponent_difference_breaks_targets_regardless_of_gemm_count` (K6),
`test_ozaki2_bound_is_attained_within_one_percent`, `test_ozaki2_worst_case_exceeds_1e5_on_midpoint_data` (K7).

Output of `kills/kill_a1_counterexamples.py` on this machine:

```
K1  one engine GEMM, generic operands           : 2.304e-03 (target 1e-5)
K1  same after power-of-two row/column scaling  : 2.304e-03 | bitwise identical: True
K1  best of 200 random real row scalings        : 2.249e-03
K2  residual A - rn(A): energy outside the best rank- 1 approximation: 0.967
K2  residual A - rn(A): energy outside the best rank- 4 approximation: 0.885
K2  residual A - rn(A): energy outside the best rank- 8 approximation: 0.785
K2  residual A - rn(A): energy outside the best rank-16 approximation: 0.604
K3  mean of  1 stochastically rounded GEMMs       : 3.191e-03 (x sqrt(K) = 3.19e-03)
K3  mean of  4 stochastically rounded GEMMs       : 1.617e-03 (x sqrt(K) = 3.23e-03)
K3  mean of 16 stochastically rounded GEMMs       : 7.917e-04 (x sqrt(K) = 3.17e-03)
K3  mean of 64 stochastically rounded GEMMs       : 3.993e-04 (x sqrt(K) = 3.19e-03)
K4  asymmetric split (A sliced, B not), 2 GEMMs : 1.646e-03
K5  two GEMMs, hi/lo slices A_h B_h + A_l B_l   : 2.304e-03
K5  two GEMMs, best known full-size slots (k=21): 1.216e-04 | 3 GEMMs: 4.540e-06
K6  3-GEMM pipeline, exponent via binary32 cumsum difference : forward 3.09e-04, abar 2.99e-04
K6  3-GEMM pipeline, exponent via double-binary32 prefix sums: forward 6.33e-06, abar 4.81e-06
K7  3-GEMM two-slice product, entries 1+2^-8+2^-17: relative error in every entry 3.0339e-05 (2u^2 = 3.05e-5)
```
