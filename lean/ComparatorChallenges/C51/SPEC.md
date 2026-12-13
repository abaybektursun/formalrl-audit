# Comparator Challenge 4: C51 Partition/Sample Wasserstein Witness & `W_p^p` Mixture-Convexity Repair

- **Paper:** M. G. Bellemare, W. Dabney, R. Munos, *"A Distributional Perspective on Reinforcement Learning"*, ICML 2017 (PMLR 70) / `arXiv:1707.06887v1` (Lemma 1 & Lemma 7).
- **Status:** `scope_refined` (printed Lemma 1 and Lemma 7 hold verbatim at `p = 1`. For `p > 1`, `W_p^p` mixture-convexity repairs **Lemma 7 (conditional-law mixtures)** for all `p ≥ 1` and recovers Lemma 1 verbatim at `p = 1` via `W_1(A_i U, A_i V) = w_i W_1(P_i, Q_i)`; by contrast, Lemma 1's printed zero-masked `A_i U` form fails at `p = 2` even in `W_2^2`, since `2 > 1 + 0`).
- **Deployed Algorithm Affected:** No — C51's categorical KL-projected algorithm is unaffected; the `W_p^p` conditional-law mixture repair restores Lemma 7 and the theoretical proof chain for `1 ≤ p < ∞`.

## Formalized Statements (`Challenge.lean`)
1. `c51_lemma1_w2_counterexample`: Exact 2-point uniform `W_2` witness `U = (-1, 2), V = (1, 2)` proving every coupling of `(U, V)` has squared cost `≥ 2` (`W_2 ≥ √2`), while valid couplings of the zero-masked variables `(A_1 U, A_1 V)` and `(A_2 U, A_2 V)` achieve squared costs `1` and `0` (`√2 > 1 + 0`, and even in `W_2^2`, `2 > 1 + 0`, so `W_p^p` does **not** repair zero-masked Lemma 1 for `p > 1`).
2. `c51_lemma7_w2_counterexample`: Exact 2-point `W_2` witness `P_1 = 0, P_2 = 2, Q = 0` proving `W_2(P_I, Q) = √2 > 1 = E_I[W_2(P_i, Q)]`.
3. `c51_wpp_mixture_convexity_repair` *(Positive Companion)*: For any finite mixture of conditional laws and per-cell valid couplings `γ_c`, proves `γ_mix = ∑_c w_c γ_c` is a valid coupling whose `p`-th power transport cost equals `∑_c w_c · cost_p(γ_c)` identically — repairing **Lemma 7 (conditional-law mixtures)** for all `p ≥ 1` and recovering Lemma 1 verbatim at `p = 1` via `W_1(A_i U, A_i V) = w_i W_1(P_i, Q_i)`.

## Verification
```bash
cd lean
lake comparator --config ComparatorChallenges/C51/comparator.json --paranoid
```
