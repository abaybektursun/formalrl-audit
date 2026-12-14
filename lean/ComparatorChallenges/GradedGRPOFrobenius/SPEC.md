# Comparator Challenge 9: Binary `{0,1}` `1/|o_i|` GRPO/GSPO Frobenius Obstruction, Asymptotic Graded Vandermonde Curl & Uncentered Batch-Length Curl

- **Targets:** Group-normalized policy-gradient objectives (GRPO / GSPO with `1/|o_i|` per-response length normalization, group std regularizers `√(Var + ε)` and `√Var + ε`, and batch-mean-length normalization).
- **Status:** `exact_characterization` (universal finite-`G` Frobenius obstruction for binary `{0,1}` `1/|o_i|` length-normalized GRPO/GSPO, exact `G → ∞` graded Vandermonde curl under `√(Var + ε)`, and exact non-decaying finite-`G` curl for uncentered binary REINFORCE divided by batch-mean length `L̄_G`).
- **Deployed Algorithm Affected:** Binary `{0,1}` `1/|o_i|` length-normalized GRPO/GSPO updates admit neither a local `C²` potential nor a local nonvanishing differentiable integrating factor for any `G ≥ 2`; asymptotic `G → ∞` graded std-normalized updates have nonzero curl iff `≥ 3` distinct reward levels (though conformally exact via `√(Var + ε)`); and dividing by batch-mean length `L̄_G` induces a curl converging to `(len 2 - len 0) / meanLen² ≠ 0` (shared by uncentered binary REINFORCE and centered LOO in the `G → ∞` limit `(1 / meanLen) dJ`).

## Formalized Statements (`Challenge.lean`)
1. `universal_grpo_frobenius_obstruction`: For all `G ≥ 2`, strictly antitone nonnegative binary `{0,1}` advantage profiles `ψ : Fin G → ℝ` (`0 ≤ ψ_{G-1}`), and `0 < p < 1`, proves `frob3 (omegaPsi G ψ) x > 0` (ruling out both local `C²` potentials and local nonvanishing differentiable integrating factors), and verifies `popStdProfile`, `besselStdProfile`, `epsVarStdProfile` (`ε > 0`), and `epsAddStdProfile` (`ε > 0`) satisfy the hypotheses.
2. `simplex_submersion_and_linear_statistics_lift`: Lifts the finite-`G` binary `{0,1}` `1/|o_i|` Frobenius obstruction to `m = d + 1 ≥ 4` simplex charts along any `C²` submersion `φ : Δ^d → ℝ³` with `0 < φ(u)_0 < 1` (and any surjective linear map `L : ℝ^d →L[ℝ] ℝ³` with nonempty block probability `L u 0 = ∑_{i ∈ I} u_i`), proving such a submersion exists iff `3 ≤ d`.
3. `asymptotic_vandermonde_curl_and_nonexactness`: Proves the exact `G → ∞` graded-reward Vandermonde curl `curlN (omegaInf r ε) x a b = -((r_a - r_d)(r_b - r_d)(r_a - r_b)) / (2 (Var + ε) √(Var + ε))` on `Δ^d` (`d ≥ 2`, `ε > 0`), non-exactness iff `r` takes `≥ 3` distinct values, global conformal exactness with integrating factor `√(Var + ε)`, and `frob3 = 0` on `Δ³`.
4. `batch_mean_length_curl_nondecay_and_limit`: Proves the exact `G ≥ 2` curl formula for uncentered binary REINFORCE divided by batch-mean length (`batchScoreFieldG`, `witnessPay = (0, 1, 0)`, no baseline subtraction), its convergence to `(len 2 - len 0) / (meanLen len x)²` (matching the `(1 / meanLen) dJ` limit shared with centered LOO), non-existence of any local `C²` potential for all `G ≥ 2`, and failure to tend to `0` or decay at `O(1/G)` whenever `len 0 ≠ len 2`.

## Verification
```bash
cd lean
lake comparator --config ComparatorChallenges/GradedGRPOFrobenius/comparator.json --paranoid
```
