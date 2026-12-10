# G6: scalable precision-aware rematerialization planner (proof notes)

Implementation: `impl/g6_precision_remat_planner.py` (`plan_with_precision`). Tests:
`verify/test_thm_g6_precision_remat_planner.py`. Benchmark: `benchmarks/g6_precision_remat/`.
Problem: PC-MCK of THM-G1 §1,

    min T(y) = Σ t_i(y_i)   s.t.   P_{i−1}(y) + a_i(y_i) ≤ M_i  (all i),   E(y) = Σ e_i(y_i) ≤ E_max.

`F` denotes the set of memory-feasible plans (the first family of constraints only).

**Guarantee in one line (which side is relaxed: neither).** Every returned plan satisfies the memory constraints
and the *true* precision budget `E(y) ≤ E_max` (re-checked in binary64 against the given e); the cost side carries a
certificate `lower_bound ≤ OPT ≤ cost`, with `lower_bound = cost` (status `optimal`) whenever the closure lands on
E_max or within the t-grid. This is not an FPTAS: a (1+ε) scheme keeping both budgets exactly is impossible unless
P = NP (two-dimensional knapsack has no FPTAS), so the ratio cost/lower_bound is reported, not promised. No grid
rounding of e is used to define the answer (KILL-G6-3): non-dyadic e is rounded *up* only to steer the search,
feasibility is checked with the true e, and infeasibility is only declared after a second check with e rounded
*down* (otherwise status `unknown`, or the exact fallback for N ≤ 64).

*Prior art.* Lagrangian relaxation of a single side constraint followed by gap closure is classical
(Aggarwal, Deo and Sarkar 1992, constrained shortest paths). What is specific here is the prefix-constrained state,
the exact rational Newton search on the scaled dual, the tight-subgraph E-window closure, and the certified run at
N = 32768. Joint compression/recompute planners (Adacc, arXiv:2508.00806: ILP under a memory limit only; GACT: greedy
additive variance budget) have no exact or certified precision-budget planner (`notes/coord-4/literature/
prior_art_w2_H3_G6_H6.md`).

## 1. Lagrangian bound (weak duality)

For μ ≥ 0 let `L(μ) = min_{y∈F} T(y) + μ (E(y) − E_max)`. For every y ∈ F with E(y) ≤ E_max we have
T(y) ≥ T(y) + μ(E(y) − E_max) ≥ L(μ), so **L(μ) ≤ OPT for every μ ≥ 0**. L is the minimum of finitely many
affine functions of μ, hence concave and piecewise linear; its superdifferential at μ contains E(y) − E_max for every
minimiser y.

*Scaled form (no division in the DP).* With μ = p/q (p ≥ 0, q > 0),
`φ(p,q) := min_{y∈F} q T(y) + p E(y)` and `L(p/q) = (φ(p,q) − p E_max)/q`.

*Evaluating φ.* `q t + p e` is an additive per-stage cost, so φ is the 2-D PC-MCK of THM-G1 claim 2 with state P only
(the E coordinate is gone). With integer m (bytes; divided by their gcd) it is the table DP
`f_{i+1}(P + m_i(y)) = min f_i(P) + q t_i(y) + p e_i(y)` over `P·g + a_i(y) ≤ M_i`, exact by the same state-sufficiency
and induction argument as claim 2. Alongside f, the DP keeps `n_i(P)` = the minimum E over the cost-optimal prefixes
ending at (i, P) (lexicographic (cost, E) objective; the same argument applies to a lexicographic additive cost).

*Exact arithmetic.* If all t and e are dyadic (multiples of 2^-24; integers in practice), and p, q are built from
such numbers, then every value the DP forms is an exactly representable binary64 number while the sums stay below
2^53 (checked a priori: N·(q max t + p max e) ≤ 2^53 holds by many orders of magnitude on the benchmark grid). So
the minima, the ties and every comparison below are exact. If e is not dyadic, it is rounded **up** to a grid
2^-k (`e_q ≥ e`, `Σ_i max_y (e_q − e) =: D`): a plan with E_q ≤ E_max has E ≤ E_max, and for every y,
`T + μ(E − E_max) ≥ T + μ(E_q − E_max) − μD`, so `L_q(μ) − μD` is still a valid lower bound for the original problem
(the implementation subtracts exactly `μD`). If t is not dyadic, a relative rounding margin `1e-12·N·|L|` is
subtracted from the bound.

## 2. Maximising the dual: Newton / cutting-plane line search

Start: `y_0` = lexicographic (T, E) minimiser (μ = 0). If E(y_0) ≤ E_max it is optimal for PC-MCK (it minimises T
over F ⊇ feasible set) and the algorithm stops after one pass with zero gap. Otherwise compute `y_∞` = lexicographic
(E, T) minimiser, realised as μ = B/1 with `B = Σ_i (max t_i − min t_i) + 1` (E in integer grid units, so any E
difference outweighs any T difference). If E(y_∞) > E_max the instance is **infeasible** (no plan in F meets the
budget). Otherwise keep a left line `ℓ_L(μ) = T_L + μ E_L` with `E_L > E_max` and a right line `ℓ_R` with
`E_R ≤ E_max`, both from DP minimisers; set μ to their intersection, `p = T_R − T_L`, `q = E_L − E_R` (> 0, and
p > 0 because T_L is the unconstrained minimum and ties at μ = 0 were broken by minimum E). Evaluate φ(p,q):

* if `φ = q T_L + p E_L` (= q T_R + p E_R): both lines are attained at μ* = p/q, the left one has slope
  `E_L − E_max > 0` and the right one `E_R − E_max ≤ 0`, so 0 lies in the superdifferential and **μ* maximises L**;
* otherwise the new minimiser lies strictly below both lines at μ*; it replaces the left line if its (minimum-E)
  E exceeds E_max and the right line otherwise.

Each step either stops or adds a line that was not on the envelope's current two-piece model, and there are finitely
many (T, E) pairs, so the loop terminates (it visits each breakpoint of L at most once). Measured: 1–3 iterations on
every instance of the benchmark grid (μ* = 1.25 or 1.0 or 0.25 on the K = 3 family).

## 3. Gap closure on the cost-tight subgraph

Fix μ* = p/q with value φ* = φ(p,q), and call a plan *tight* if y ∈ F and q T(y) + p E(y) = φ*.

**Lemma 1 (certificate).** A tight plan with E(y) ≤ E_max has `T(y) − L(μ*) = μ* (E_max − E(y))`. In particular
E(y) = E_max ⇒ T(y) = L(μ*) ≤ OPT ≤ T(y): y is optimal. If all t are multiples of γ (dyadic data: γ = gcd on the
2^-24 grid) then OPT ≥ γ⌈L(μ*)/γ⌉, and any feasible y with T(y) ≤ γ⌈L/γ⌉ is optimal.
*Proof.* T(y) = (φ* − pE(y))/q and L(μ*) = (φ* − pE_max)/q. ∎

**Lemma 2 (E-sets of tight prefixes).** Let `S_i(P)` be the set of E-values of the cost-optimal prefixes ending at
(i, P). Then `S_{i+1}(P') = ∪ { S_i(P) + e_i(y) : P + m_i(y) = P', P·g + a_i(y) ≤ M_i, f_i(P) + c_i(y) = f_{i+1}(P') }`.
*Proof.* A cost-optimal prefix ending at (i+1, P') restricted to its first i stages ends at some (i, P) and must be
cost-optimal there (otherwise replacing it lowers the cost at (i+1, P')), and its last transition is then tight;
conversely every tight extension of an optimal prefix is optimal. ∎

The closure DP (one extra pass, merged with the last dual evaluation) stores per state `n = min S`, `x = max S` and
the 64-bit **top window** `r` = { j < 64 : x − j ∈ S } (E in integer grid units). These are exact projections of
the union in Lemma 2: max/min of a union are the max/min of the parts, and if X = max of the union, every element of
part S_p lying in [X − 63, X] lies in [x_p − 63, x_p] (because x_p ≤ X), i.e. inside part p's own window; the code
shifts each part's window to the common top X and ORs them.

**Backward walk.** Choose an end state with f = φ*, n ≤ E_max, and the largest target τ ≤ E_max that is
(i) the largest window element ≤ τ if one exists, else (ii) min(τ, x − 64) if ≥ n (assumed reachable). Then walk
back over tight transitions, at each stage choosing the predecessor (and choice y) whose shifted set
[n_p + e, x_p + e] offers the largest admissible target ≤ τ by the same rule, and set τ ← target − e(y).
*Invariant:* τ ≥ n(current state). It holds at the end state, and if it holds at a state then some tight
predecessor has n_p + e ≤ τ (Lemma 2, min of the union), for which the rule returns a target ≥ n_p + e (inside the
window the exact minimum is reachable; below it the assumed value is ≥ n). Hence the walk never gets stuck, it
uses only feasible tight transitions, and summing `τ_prev + e(y) ≤ τ` over the stages gives
`E(y) ≤ τ_end − τ_0 ≤ E_max` (τ_0 ≥ 0). So **the returned plan is always feasible and tight**, and by Lemma 1 it
is certified optimal when the walk lands exactly on τ_end = E_max (or within the t-grid). The answer is then
re-evaluated left to right in binary64 and the status is decided from the recomputed T and E only.

*Registered kills.* KILL-G6-1 (OPT 3, dual 8/3, best Lagrangian minimiser 4) is exactly case (b) below: the
planner returns `gap` with lower bound 8/3 and cost 4 for eps > 0, and the exact optimum 3 for eps = 0 (test
`test_kill_g6_1_...`, padded to N = 8 so the Lagrangian path runs). KILL-G6-2 (threshold order fails with
position-dependent e) does not apply: the planner never uses the threshold structure (test `test_kill_g6_2_...`,
including the geometric sensitivity profile e_i(Q) = g^(N-i)). KILL-G6-3: see the one-line guarantee above (test
`test_kill_g6_3_...`).

*What is not guaranteed.* (a) Below the 64-wide window reachability is assumed, so the walk can lose a little E in
a hole; it still returns a feasible tight plan. (b) If the duality gap is genuine (OPT > L(μ*)), no tight plan is
optimal: measured on the K = 3 family at E_max = 50% and 60% of the all-Q error (N = 320: OPT 381, bound 380.5,
returned 382.5) and for K = 4, N = 240 (571.5 / 570.5 / 573). The planner then returns status `gap` with the
certified bound; for N ≤ EXACT_N = 64 and eps = 0 it calls the exact 3-D Pareto DP instead. Closing a genuine gap
exactly needs the near-tight band (`f_i(P) + h_i(P) ≤ φ* + q·gap`), which requires the backward value table h
(N × W) or another checkpoint level; that is the natural follow-up, not implemented.

## 4. Recovery without back-pointers

A plan is recovered by k-ary checkpoint recursion (FANOUT = 8): sweep a segment storing FANOUT − 1 checkpoint rows,
then solve the segments last to first, each from its stored start row with the end state and target handed down
from the later segment. A segment with L·W ≤ 2^21 cells is swept once more storing its L rows (f, n, x, r: 32 bytes
per cell) and walked. The recomputed rows are bit-identical to the first sweep (same operations in the same order),
so tightness tests by exact equality are consistent across levels. Cost: depth·(F−1)/F + 1 extra passes
(depth = ⌈log_F(N·W/2^21)⌉); memory: ≤ 32·W·(F·depth + L + 3) bytes, i.e. O(W log N) instead of N·W.

## 5. Complexity (K = 3 family, E_max = 25% of the all-Q error; numbers from `results.json`)

Per pass Θ(N·W) cell updates, W ≈ 10.5·N for the family (P in units of gcd 2). Passes: 1 (μ = 0) + 1 (μ = B) +
1–3 Newton + 4–5.5 recovery ⇒ 6.9–9.5 passes measured; total ≈ 3·(passes)·N·W ≈ 21–29·N·W ≈ 220–300·N² cell updates versus
3·N·W·EW ≈ 16·N³ for the exact 3-D table DP. Workspace O(W log N) rows (46 MiB at N = 4096, 205 MiB at N = 16384, 451 MiB at N = 32768)
versus 16·W·EW bytes (1.4 GB at N = 4096, 90 GB at N = 32768) for the value table alone.
Measured (`benchmarks/g6_precision_remat/RESULTS.md`): N = 32768 in 424 s, certified optimal (cost = bound = 57363); N = 1024 runs in 0.29 s (exact table DP measured
58 s under load, modelled 22.7 s), so there is no regression at the bottom of the grid; for N ≤ 7 the brute force
of impl/g1 is used unchanged.

## 6. Rigorous rounding margin

When the data are not exactly representable (non-dyadic t or e, or sums beyond 2^52 grid units), every path sum of
non-negative terms is computed with relative error at most (N+2)u (u = 2^-53), so the computed minimum φ̂ satisfies
φ ≥ φ̂ (1 − 2(N+2)u); the bound uses this φ_lo. For dyadic data within the magnitude check the arithmetic is exact
and no margin is applied.

## 7. Not used

* FPTAS by rounding e: not needed for the guarantee (the Lagrangian bound is exact-arithmetic and certified); the
  only rounding is the conservative up-rounding of non-dyadic e with the explicit μD correction.
* (H1–H3) threshold structure: not used; the planner is exact/certified for arbitrary integer-m data (the tests
  include instances violating H2 and H3).
