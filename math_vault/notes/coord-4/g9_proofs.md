# G9: exact band closure of the G6 duality gap (proof notes)

Implementation: `impl/g9_exact_band_closure.py` (`plan_exact`, imports G6 unchanged). Test:
`verify/test_thm_g9_exact_band_closure.py` (9 tests, about 12 s). Benchmark: `benchmarks/g9_band_closure/`.
Problem (THM-G1 §1, THM-G6): `min T(y)` s.t. `P_{i−1}(y) + a_i(y_i) ≤ M_i` for all i, `E(y) ≤ E_max`.
Data assumption for exactness: t and e dyadic (integers in practice) with every sum below 2^52 (checked a priori);
otherwise G6's own answer is returned (and G6 runs the exact 3-D DP for N ≤ 64).

## 1. Ingredients from G6

G6 is run with `eps = 1` (its N ≤ 64 exact fallback disabled, so every gap reaches the band). Its dual evaluations
`φ(p, q) = min_{y∈F} q·T + p·E` are logged (wrapper around `_Planner.phi`, restored in `finally`); we take the
logged `(p, q, φ)` with the largest dual value `L = (φ − p·E_max)/q`. `UB` = cost of G6's returned plan, which is
feasible (G6 re-checks memory and the true E). Everything below uses this one `(p, q)`.

## 2. Backward value table

`h_N(P) = 0`, `h_i(P) = min_y { q t_i(y) + p e_i(y) + h_{i+1}(P + m_i(y)) : P·g + a_i(y) ≤ M_i }` on G6's P grid
(same window W and the same feasibility test, so `h_0(0) = φ` exactly; asserted in the test). Alongside,
`n_i(P)` = least E among the h-minimising suffixes (lexicographic, as G6's forward `n`).
Rows are produced in **ascending** i by k-ary checkpoint recursion (fan-out 8, base segment ≤ 2^23 cells): a level
sweeps its segment backwards storing 7 rows, then recurses into the sub-segments first to last. Memory
`16·W·(7·depth + L_base)` bytes, never N×W; cost `≈ depth·7/8 + 1` backward passes (≈ 4.5 at N = 32768).

## 3. Soundness of the band (KILL-G9-1)

**Lemma 1.** Let `Θ := q·UB + p·E_max`. Every plan y with `T(y) ≤ UB` and `E(y) ≤ E_max`, at every stage i with
prefix label `(T_i, E_i)` at memory state P, satisfies `q·T_i + p·E_i + h_i(P) ≤ Θ`; hence also
`f_i(P) + h_i(P) ≤ Θ`.
*Proof.* The suffix of y from (i, P) is memory-feasible, so `h_i(P) ≤ q·T_suf + p·E_suf`. Summing,
`q·T_i + p·E_i + h_i(P) ≤ q·T(y) + p·E(y) ≤ q·UB + p·E_max`. And `f_i(P) ≤ q·T_i + p·E_i`. ∎

Note `Θ = φ + q·(UB − L)` identically, so this is exactly the band `f + h ≤ φ* + q·gap` with
`gap = UB − L` measured **at the same μ** as f and h. Θ never refers to `L(μ*)` of another multiplier or to
the grid-rounded bound `γ⌈L/γ⌉`, which are the two false variants of KILL-G9-1 (tested: on the kill instance the
rounded variant would drop BA, whose state (1, 0) has `f + h = 21 > φ* = 20` in units of q = 3).
Lemma 1 holds for any `μ ≥ 0`; `μ*` only makes the band narrowest.

**The test must be non-strict (`≤`).** When `UB = OPT` (G6's incumbent is already optimal, or online tightening
has reached OPT) and `E* = E_max`, the optimum satisfies `q·OPT + p·E* = Θ` with equality, so a strict `<` drops it
(hunter finding: 1,329 of 11,035 bands with `UB = OPT`). The kernel prunes only on `> Θ`, and the band count uses
`≤`. Tests: `test_band_is_non_strict_when_ub_equals_opt` forces `UB = OPT` from the start on the KILL-G9-1 instance,
where BA is the unique optimum and lies exactly on Θ, and on every band case of the family sweep (at least one with
`E* = E_max`); `test_ub_reaches_opt_and_g6_ub_equal_opt` checks that `UB_final = OPT` in every band case and that
cases with G6's own `UB = OPT` (N = 160, 75%) are closed.

## 4. Exact label DP inside the band (KILL-G9-3)

Labels are `g_i(P, E)` = min T over kept prefixes reaching (i, P) with error E (E in integer units of the e-grid).
A relaxed label is kept iff `E ≤ E_max` and `q·T + p·E + h_{i+1}(P') ≤ Θ` (label pruning, stronger than
the state band). Windows are dense in E per state and trimmed to their finite entries after every stage.

**Theorem 2 (exactness).** The returned plan is optimal.
*Proof.* Let y* be optimal (T* = OPT ≤ UB at all times, E* ≤ E_max). By Lemma 1 every prefix label of y* passes;
by the usual dominance argument the min-T label at each (i, P_i*, E_i*) has `T ≤ T_i*`, and replacing the prefix
keeps `q·T + p·E + h ≤ Θ`, so a label of value ≤ OPT at (N, P_N*, E*) survives. Every kept label is a real
feasible prefix, so the final `min T` over all kept labels (all `E ≤ E_max`, not only `E = E_max`) equals OPT. ∎
The minimum is taken over **all** `E ≤ E_max`: the family run at N = 1024, 75% has `E* = 1535 < E_max = 1536`
(lattice), and both KILL-G9-3 counterexamples are tests.

**Online UB tightening** (Carlyle, Royset and Wood, *Lagrangian relaxation and enumeration for solving constrained
shortest-path problems*, Networks 52(4), 2008, 256–270: enumerate near-optimal Lagrangian paths and prune with an
incumbent that improves during the search). After stage i, every kept label `(T, E)` at P' with
`E + n_{i+1}(P') ≤ E_max` completes with an h-optimal min-E suffix into a feasible plan of cost
`T + (h − p·n)/q` (exact: `h − p·n = q·T_suf`, and division of an exact product by q is exact). The minimum
candidate replaces UB, so Θ shrinks for the following stages. Lemma 1 still applies with the current UB ≥ OPT, so
Theorem 2 is unaffected.

**Recovery.** One choice byte per kept cell; `(P, E) ← (P − m, E − e)` walks back; asserted to end at (0, 0).
The checkpointed object is h (the only N×W quantity); the label tables are small enough to keep as bytes.

## 5. Band size, the whole-space case (KILL-G9-2) and the cap

The forward table f is computed one row at a time alongside the label DP; the planner reports
`band_states = |{(i, P) : f + h ≤ Θ_0}|`, `states` (finite f and h), `band_frac`, and `cells` (kept labels).
When `band_frac ≥ 0.5` the method is reported as `band-full-3d`: the label DP restricted to the full state space
*is* the exact 3-D DP (same kernel, Θ only removes labels), with byte back-pointers. On the KILL-G9-2 instance
(N = 67) band_frac = 1.0 and the answer is exact (201). If kept cells exceed `CELL_CAP = 1.2·10^9` (about 1.2 GB of
bytes) the planner stops and returns G6's certified `gap` answer with `method = band-capped` (no wrong answers).

**Band-width model.** Write `Δ = Θ_0 − φ = q·(UB_0 − L)` (the Lagrangian slack). A state (i, P) is in the band iff
the valley `v_i(P) = f_i(P) + h_i(P) − φ ≤ Δ`. On the K = 3 family `μ*` is a breakpoint where two choices of the
repeated layer tie, so the valley is flat along the tie directions (KILL-G9-2 mechanism) and its width is set by
the memory caps M_i, not by Δ. **No predictive model was fitted.** Measured at N = 1024
(`benchmarks/g9_band_closure/RESULTS.md`): slack 0.25 gives 2.9% of states and about 2.8·10^7 cells; slack 2.5–3.75
gives 29–58% and 2·10^8 to more than 1.2·10^9 cells. The planner measures the band from f and h and reports it.

## 6. Complexity

G6 (≈ 7–10 passes) + ≈ 4.5 backward passes (h) + 1 forward pass (f, statistics) + the label DP
`Θ(C·cells)`. Memory: G6's O(W log N) rows + h recursion `≈ 16·W·(7·depth + L_base)` + cells bytes + two live
stage windows.
