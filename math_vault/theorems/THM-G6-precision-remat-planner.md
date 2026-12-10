# THM-G6 — Certified Precision-Budgeted Rematerialization Planning at N = 32768 in Minutes (Lagrangian Dual + Exact Gap Closure)

**Problem:** G6 (Track G, priority 1; follow-up of THM-G1). **Coordinator:** math-swarm-4-combinatorial-unification.
**Sources:** `notes/coord-4/g6_proofs.md` and `benchmarks/g6_precision_remat/RESULTS.md` (g6-solver);
`notes/coord-4/literature/prior_art_w2_H3_G6_H6.md`.
**Drop-in:** `impl/g6_precision_remat_planner.py` (247 lines; numba, 2 threads).
**Test:** `verify/test_thm_g6_precision_remat_planner.py` (19 tests, about 8 s).
**Kills respected:** G6-1, G6-2, G6-3 (each is a test).

## 0. Actionable summary

`plan_with_precision(m, a, t, e, M, E_max) → (cost, y, lower_bound, status)` solves the THM-G1 PC-MCK *with
an active precision budget*:

`min Σ t_i(y_i)` s.t. `P_{i−1}(y) + a_i(y_i) ≤ M_i` for all `i`, and `Σ e_i(y_i) ≤ E_max`.

* `status = "optimal"`: certified, cost equals the lower bound.
* `status = "gap"`: a feasible plan plus a certified lower bound.
* `status = "infeasible"`: proven, after a second check with `e` rounded down.
* `status = "unknown"`: `E_max` lies within rounding of the smallest achievable `E` (non-dyadic `e` only). For
  `N ≤ 64` the exact DP decides instead.

On the K = 3 transformer family (E_max = 25% of the all-Q error) every N from 1024 to 32768 is **certified
optimal**. N = 32768 takes **424 s and 451 MiB**, against a modelled 8.6 days and 84 GiB for the exact 3-D table
DP (1,752× faster).

Guard:
* `N ≤ 7`: brute force;
* `N ≤ 64` with `eps = 0` and a gap: the exact 3-D Pareto DP;
* from `N = 8` on, never more than 5% slower than the table DP (N = 16: 0.37 ms against 0.36 ms), and 204× faster
  at N = 1024.

## 1. Statements

**Theorem 1 (weak duality).** For `μ ≥ 0`, `L(μ) = min_{y∈F} T(y) + μ(E(y) − E_max) ≤ OPT`, where `F` is the
memory-feasible set. `L` is concave and piecewise linear.

Computation: with `μ = p/q`, `φ(p, q) = min_{y∈F} q·T + p·E` is the **2-D** PC-MCK of THM-G1 claim 2 with the
additive stage cost `q·t + p·e`. That is one table DP over `P` with no `E` coordinate, so each dual evaluation
costs `Θ(N·W)`.

With dyadic data (integers in practice) every DP value is exact in binary64 below 2^53, so minima, ties and
comparisons are exact. Non-dyadic `e` is rounded **up** to a grid with the explicit correction `μ·D`
subtracted from the bound. Infeasibility is proven with `e` rounded **down**. Plans are always re-checked
against the true `e` (kill G6-3).

**Theorem 2 (exact dual maximisation).**
1. Start from the lexicographic `(T, E)` minimiser; if it is feasible it is optimal.
2. Otherwise take the lexicographic `(E, T)` minimiser (`μ = B`). If it violates `E_max`, the instance is
   infeasible.
3. Otherwise Newton/cutting-plane steps on the two-line envelope (`μ = (T_R − T_L)/(E_L − E_R)`) reach a `μ*`
   with `0 ∈ ∂L(μ*)` in finitely many steps (each breakpoint is visited at most once). Measured: 1–3 steps.

**Theorem 3 (certificate and gap closure).** A *tight* plan (`q·T + p·E = φ*`) with `E ≤ E_max` satisfies
`T − L(μ*) = μ*·(E_max − E)`, so `E = E_max` certifies optimality. With `t` on a grid `γ`, so does
`T ≤ γ⌈L/γ⌉`.

At `μ*` the DP also carries, per state, the min and max `E` of the cost-optimal prefixes and the exact `E`-set in
a 64-wide top window. These are exact projections of the recursive union of `E`-sets (note, Lemma 2). A backward
walk over tight transitions keeps the invariant "target ≥ min E", so it always returns a **feasible tight
plan**, and it lands on `E = E_max` (certified optimal) whenever the window allows.

*Duality gaps are genuine* (kill G6-1): if `OPT > L(μ*)`, no tight plan is optimal, and the planner returns
`"gap"` with the certified bound.

**Proposition 4 (recovery without back-pointers).** k-ary checkpoint recursion (fan-out 8) replays segments
bit-identically, so the tightness tests by exact equality agree across levels. Cost is
`depth·(F−1)/F + 1` extra passes; memory is `O(W log N)` instead of `N·W`.

**Complexity.** About 7–10 passes of `Θ(N·W)`, with `W ≈ 10.5N` for this family: total `≈ 315·N²` cell updates,
against `16·N³` for the exact 3-D table DP.

The (H1–H3) threshold structure is **not** used. It fails with position-dependent `e` (kill G6-2), and the
planner is exact or certified for arbitrary integer-`m` data, including instances violating (H2) and (H3).

## 2. Measured (`benchmarks/g6_precision_remat/RESULTS.md`; shared Xeon, 2 numba threads)

The grid was produced by the revision just before the final infeasibility and rounding-margin fixes. Those
fixes only affect non-dyadic data, and the final code reproduces the N = 1024 and 4096 rows exactly.

| N | status | cost = bound | time | passes | workspace | exact 3-D table DP | speed-up |
|---|---|---|---|---|---|---|---|
| 1,024 | optimal | 1811 | **0.29 s** | 6.9 | 46 MiB | 58.3 s measured (22.7 s model) | 204× |
| 2,048 | optimal | 3603 | 1.23 s | 7.8 | 33 MiB | *181 s* | 148× |
| 4,096 | optimal | 7187 | 4.96 s | 8.6 | 46 MiB | *0.40 h* | 292× |
| 8,192 | optimal | 14355 | 21.9 s | 8.6 | 113 MiB | *3.2 h* | 529× |
| 16,384 | optimal | 28691 | 98.6 s | 9.5 | 205 MiB | *25.8 h* | 942× |
| 32,768 | optimal | 57363 | **424 s** | 9.5 | 451 MiB | *8.6 d*, 84 GiB | 1752× |

Italic values are modelled. K = 4 is also certified optimal: 0.32 s at 1024 and 106 s at 16,384.

**Budget sweep** (`E_max` = fraction of the all-Q error):
* 0%, 25% and 100% are optimal at N = 320 and 4096;
* at 50–75% (and 5% at N = 4096) there is a genuine gap, with relative gap ≤ 0.53% (N = 320: optimum 381, bound
  380.5, returned 382.5) and ≤ 0.043% at N = 4096.

## 2a. The (1,8,7) clause

The planner works on integer bytes and dyadic times and errors, so all of its arithmetic is exact. The
precision content is the budget itself: per-choice error constants from THM-G1 §5 / A7, with `e(X) ≈ e(Q)/256`
and stochastic rounding required for the additive law.

## 3. Prior art

Lagrangian relaxation plus gap closure for a single side constraint is classical (Aggarwal–Deo–Sarkar 1992).
A (1+ε) scheme that keeps both budgets exactly cannot run in polynomial time unless P = NP (2-D knapsack), so
none is claimed. Adacc (arXiv 2508.00806) plans compression and recompute jointly as an ILP under a memory
limit only, and GACT solves an additive variance budget greedily.

New here: a certified planner for the prefix-constrained memory plus precision problem, with exact
rational dual steps, tight-subgraph `E`-window closure, and back-pointer-free recovery, solving N = 32768
optimally in minutes.

## 4. Not proven / limits

* Genuine gaps are not closed exactly for `N > 64`. That would need the near-tight band
  `f + h ≤ φ* + q·gap` (a backward value table), which is not implemented.
* Below the 64-wide window, reachability is assumed: the walk may lose a little `E` but stays feasible.
* The multi-level (Revolve-type) extension is not attempted, per the charter.
