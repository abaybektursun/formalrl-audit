# THM-G1 — Exact 3-Choice Rematerialization on Heterogeneous & Periodic Chains: Prefix-Constrained Multiple-Choice Knapsack, Threshold Structure, and the Additive Precision Budget

**Problem:** G1 (Track G). **Coordinator:** math-swarm-4-combinatorial-unification.
**Reference code:** `verify/g1_remat_ref.py`, `verify/g1_precision_ref.py`, `verify/g_storage_formats.py` ·
**Test:** `verify/test_thm_g1_prefix_constrained_remat_dp.py` · **Benchmark:** `benchmarks/g1_remat/`.

---

## 1. Model

**Chain.** Stages `1..N` run forward `1,…,N`, then backward `N,…,1`. Stage `i` has operator class
`κ(i) ∈ {1..K}`. A periodic DAG with `P`-fold loop multiplicity is the unrolled chain
`prefix | (block of L stages) × P | suffix`; pass `p` of loop stage `l` is its own chain position with
the same class (shared parameters ⇒ identical cost parameters).

**Choices.** `y_i ∈ {R, Q, X}` = recompute / store 8-bit quantized / store exact 16-bit. For each stage
and choice:

| symbol | meaning |
|---|---|
| `m_i(y) ≥ 0` | persistent bytes, alive from the end of `forward(i)` to the end of `backward(i)` |
| `fwd_i(y), bwd_i(y)` | bytes attributable to stage `i` (its own persistent bytes included) while `forward(i)` / `backward(i)` executes; `a_i(y) := max(fwd_i(y), bwd_i(y))` |
| `t_i(y) ≥ 0` | wall-time penalty (`t(R) = c_i` recompute time, `t(Q) = d_i` dequantisation, `t(X) = 0`) |
| `e_i(y) ≥ 0` | squared-error contribution (`e(Q) = ε_i²`, `e(R) = e(X) = 0`) |
| `U_i` | decision-independent bytes alive while stage `i` executes (parameters, gradient accumulators, non-recomputable boundary buffers accumulated so far); `M_i := M_max − U_i` |

Standing assumption **(A0)**: `a_i(y) ≥ m_i(y)` (a stage's peak includes what it leaves behind); `U_i` is
the same during `forward(i)` and `backward(i)`; and the decision-independent bytes alive between two
consecutive events never exceed the larger of the two adjacent `U` values. Both parts are needed for
claim 1 (kill G1-K8: with `m=(1,5)`, `a=(1,3)` the formula gives 4 and the true peak is 6; with
phase-dependent `U` the formula overestimates). If `U` does differ between the phases, replace
`U_i + a_i(y)` by `A_i(y) := max(U_i^F + fwd_i(y), U_i^B + bwd_i(y))` throughout; claims 1–3 are
unchanged and (H2)/(H3) are then conditions on `A`.

**Problem PC-MCK.** With `P_{i−1}(y) := Σ_{j<i} m_j(y_j)`:

```
minimise   Σ_i t_i(y_i)
subject to P_{i−1}(y) + a_i(y_i) ≤ M_i      for every i = 1..N        (true peak)
           Σ_i e_i(y_i) ≤ E_max                                        (precision budget)
```

## 2. Statement

**Theorem G1.**

1. *(Timeline lemma.)* Under (A0) the peak memory over the entire forward+backward execution equals
   `max_i [ U_i + P_{i−1}(y) + a_i(y_i) ]`. Hence "true peak ≤ `M_max`" is exactly the `N` prefix
   constraints of PC-MCK.
2. *(Exact DP.)* Let `S_i` be the set of triples `(P, E, c)` realised by feasible prefixes `y_1..y_i`,
   pruned by componentwise dominance. The recursion
   `S_i = prune{ (P + m_i(y), E + e_i(y), c + t_i(y)) : (P,E,c) ∈ S_{i−1}, y ∈ {R,Q,X}, P + a_i(y) ≤ M_i, E + e_i(y) ≤ E_max }`
   with `S_0 = {(0,0,0)}` is exact for arbitrary real data, and `min{c : (P,E,c) ∈ S_N}` is the optimum.
   For integer `m, e` the table form `f_i[P][E]` costs `O(3·N·M̃·Ẽ)` with `M̃, Ẽ` the budgets in quanta.
3. *(Polynomial for a fixed number of classes.)* If stages of a class share `(m, t, e)` then
   `|S_i| ≤ Π_k C(n_k^{(i)}+2, 2)` where `n_k^{(i)}` is the number of class-`k` stages among the first
   `i`. The DP therefore runs in `O(N · Π_k C(n_k+2,2))` set operations — polynomial in `N` for fixed `K`
   (and `O(N · Π_k (n_k+1))` for the two-choice problem).
4. *(Monotone threshold structure.)* Assume
   **(H1)** stages of one class share `(m, a, t, e)`;
   **(H2)** `M_i` is non-increasing along the stages of each class (`j < j'`, `κ(j) = κ(j')` ⇒
   `M_{j'} ≤ M_j`; in particular whenever `M_i` is non-increasing in `i`);
   **(H3)** within each class the *net transient* `a(y) − m(y)` is non-increasing in `m(y)`.
   Then PC-MCK has an optimal solution in which, inside every class, `m(y_i)` is non-decreasing in the
   position `i` — the pattern `R…R Q…Q X…X` when `m(R) ≤ m(Q) ≤ m(X)`. The conclusion also holds with
   (H2) replaced by **(H2′)** within each class the peak `a(y)` is non-decreasing in `m(y)` — no
   condition on `M_i` at all. Consequently an optimum is
   determined by two thresholds per class and can be found by enumerating `Π_k C(n_k+2,2)`
   configurations with an `O(N)` feasibility check each.
5. *(Periodic loops and the homogeneous closed form.)* Under (H1–H3), in a `P`-pass loop the stored
   occurrences of each class are its *last* ones in chain order. For a single class with two choices
   `{R, X}`, `m(X)=s>0`, constant `M_i = M ≥ a(R)`: the optimum stores the last
   `n* = min(N, ⌊(M − a(X))/s⌋ + 1)` stages (`n* = 0` if `a(X) > M`) and costs `(N − n*)·c`.
6. *(Additive precision budget.)* See §5: under unbiased stochastic rounding of stored activations the
   first-order cotangent error variances of the stages add, which is what makes the single additive
   constraint `Σ ε_i² ≤ E_max` the correct precision model; under round-to-nearest only a coherent
   worst-case bound holds.

## 3. Proofs

### 3.1 Timeline lemma (claim 1)

The execution is the event sequence `forward(1), …, forward(N), backward(N), …, backward(1)`.
The persistent bytes of stage `j` are alive from the end of `forward(j)` to the end of `backward(j)`.
While `forward(i)` executes, the alive persistent bytes of *other* stages are exactly those of stages
`j < i` (stages `j > i` have not run), i.e. `P_{i−1}(y)`; stage `i` itself contributes `fwd_i(y_i)`.
While `backward(i)` executes, stages `j > i` have completed their backward step and released their
persistent bytes, stages `j < i` still hold theirs: again `P_{i−1}(y)`, and stage `i` contributes
`bwd_i(y_i)`. So the alive bytes during the two events of stage `i` peak at
`U_i + P_{i−1}(y) + max(fwd_i, bwd_i) = U_i + P_{i−1}(y) + a_i(y_i)`.

Between `forward(i)` and `forward(i+1)` the alive bytes are `U + P_i(y) = U + P_{i−1} + m_i(y_i)`, which by
(A0) is at most `max(U_i, U_{i+1}) + P_{i−1} + m_i(y_i)`; this is `≤ U_i + P_{i−1} + a_i(y_i)` if the
maximum is `U_i` (using `a_i ≥ m_i`) and `≤ U_{i+1} + P_i + a_{i+1}(y_{i+1})` otherwise (using `a ≥ 0`).
The same holds between backward events and at the turn-around after `forward(N)`. Hence the global peak
is the maximum of the per-stage event peaks. ∎

### 3.2 Exact DP (claim 2)

*Sufficiency of the state.* The constraint of stage `i` reads `P_{i−1} + a_i(y_i) ≤ M_i`; it depends on
`y_1..y_{i−1}` only through `P_{i−1}`. The precision constraint depends on the prefix only through
`E_{i−1} = Σ_{j<i} e_j(y_j)`, and the objective is additive. Therefore two feasible prefixes with the same
`(P_i, E_i)` admit exactly the same set of feasible completions, with the same completion costs: the
cheaper one may replace the other (principle of optimality).

*Dominance.* If `(P,E,c) ≤ (P',E',c')` componentwise, every completion feasible after the primed prefix
is feasible after the unprimed one (both constraints are monotone in `P` and `E`) and yields a total cost
no larger. Discarding dominated triples therefore never discards the last optimal prefix.

*Induction.* `S_0 = {(0,0,0)}` is the Pareto set of the empty prefix. If `S_{i−1}` contains, for every
feasible prefix of length `i−1`, a triple dominating it, then extending by each admissible `y` and
pruning yields the same property for length `i`. At `i = N` the cheapest triple is the optimum. The table
form is the same recursion with `S_i` stored as an array indexed by integer `(P, E)`. ∎

### 3.3 Polynomial bound for fixed `K` (claim 3)

Under the hypothesis, a prefix that uses, among the class-`k` stages it contains, `q_k` times `Q` and
`x_k` times `X` has `P = Σ_k (q_k m_k(Q) + x_k m_k(X) + (n_k^{(i)} − q_k − x_k) m_k(R))`, and likewise for
`E` and `c`. The triple is a function of the count vector `(q_k, x_k)_k`, and the number of count vectors
is `Π_k C(n_k^{(i)}+2, 2)`. ∎

*Exact arithmetic only.* The count is of distinct *exact* triples. In binary64 with generic real data, two
count vectors with equal exact `P` can produce sums that differ in the last bit, so a rounded frontier can
hold spurious near-duplicates. Measured: 0/500 violations with integer data, but 21/500 violations with
generic binary64 reals, by up to 5.72× (`benchmarks/g1_remat/RESULTS.md`, T2(c)). The DP stays correct
because dominance is applied to the rounded triples. Only the size bound needs exact or integer
(byte-quantised) data, which is also what the table form uses.

### 3.4 Threshold structure (claim 4)

Let `y` be feasible and let `j < j'` be two stages of the same class with `δ := m(y_j) − m(y_{j'}) > 0`.
Let `y'` be `y` with the choices of `j` and `j'` exchanged. By (H1) the multiset of choices in the class
is unchanged, so `Σ t` and `Σ e` are unchanged. For the memory constraints note
`P'_i = P_i` for `i < j` and `i ≥ j'`, and `P'_i = P_i − δ` for `j ≤ i < j'`.

* `i < j` and `i > j'`: constraint unchanged.
* `i = j`: the new left side is `P_{j−1} + a(y_{j'})`. Since `m ≥ 0`, `P_{j−1} ≤ P_{j'−1}`, so
  `P_{j−1} + a(y_{j'}) ≤ P_{j'−1} + a(y_{j'}) ≤ M_{j'} ≤ M_j`, using the original constraint at `j'`
  and (H2). Under (H2′) instead: `m(y_{j'}) < m(y_j)` gives `a(y_{j'}) ≤ a(y_j)`, so
  `P_{j−1} + a(y_{j'}) ≤ P_{j−1} + a(y_j) ≤ M_j` by the original constraint at `j`.
* `j < i < j'`: the left side decreases by `δ`.
* `i = j'`: the new left side is `P_{j'−1} − δ + a(y_j)`. By (H3), `m(y_j) > m(y_{j'})` implies
  `a(y_j) − m(y_j) ≤ a(y_{j'}) − m(y_{j'})`, i.e. `a(y_j) − δ ≤ a(y_{j'})`, so the new left side is at
  most `P_{j'−1} + a(y_{j'}) ≤ M_{j'}`.

So `y'` is feasible with the same cost. Call a same-class pair `j<j'` with `m(y_j) > m(y_{j'})` an
*inversion*. Exchanging an inversion whose two stages are consecutive within their class removes exactly
that inversion and creates none (other classes are untouched). Starting from an optimal `y` and repeating
— the inversion count is a non-negative integer that strictly decreases — ends at an optimal solution
with no inversion, i.e. `m(y_i)` non-decreasing along each class. With `m(R) ≤ m(Q) ≤ m(X)` this is the
pattern `R…R Q…Q X…X`, fixed by the counts `(q_k, x_k)`.

*Ties in `m`.* If two choices of a class have equal `m` but different `a`, take the target order by the
key (`m` ascending, `a` descending) and also exchange same-class pairs with `δ = 0` and
`a(y_j) < a(y_{j'})`. Under (H2): at `i = j` the new left side is
`P_{j−1} + a(y_{j'}) ≤ P_{j'−1} + a(y_{j'}) ≤ M_{j'} ≤ M_j`; at `i = j'` it is
`P_{j'−1} + a(y_j) < P_{j'−1} + a(y_{j'}) ≤ M_{j'}`. So equal-`m` choices go larger-`a` first. Under (H2′),
read as `m(y) ≤ m(y′) ⇒ a(y) ≤ a(y′)`, equal `m` forces equal `a` and ties are free. ∎

**(H3) is natural.** With `w` = scratch workspace and `s` the exact activation size: an exact store has
`a(X) = s + w`, `m(X) = s`, net `w`; an 8-bit store dequantises into a transient exact copy,
`a(Q) = s/2 + s + w`, `m(Q) = s/2`, net `s + w`; recomputation rebuilds the activation,
`a(R) = s + w' ≥ s + w`, `m(R) = 0`, net `≥ s + w`. The net transient is non-increasing in `m`.
(H3) cannot be dropped, and (H2) cannot be dropped without (H2′): see the kills listed in §7.

*When the theorem has content.* If the net transient is the same constant `δ` for every class and choice
and (H2) holds, constraint `i` reads `P_i ≤ M_i − δ` with a non-decreasing left side and a non-increasing
right side, so only `i = N` binds, PC-MCK is a plain multiple-choice knapsack, and every within-class
permutation is equally feasible: claim 4 is then true but empty. It is informative exactly when net
transients differ between choices (as in the physical example above) or between classes, which makes
interior constraints bind.

### 3.5 Periodic loops and the homogeneous closed form (claim 5)

The first sentence is claim 4 read on the unrolled chain: the occurrences of a class are ordered by
(pass, position in block), and the stored ones form a suffix of that order. For one class and choices
`{R, X}` with constant `M`: by claim 4 an optimum has the form `R^{N−n} X^n`. Its constraints are
`a(R) ≤ M` for the recomputed stages (prefix sum 0), true by hypothesis, and `(j−1)s + a(X) ≤ M` for the
`j`-th stored stage, `j = 1..n`, the binding one being `j = n`. So `n` is feasible iff `n = 0` or
`(n−1)s + a(X) ≤ M`; the cost `(N−n)c` decreases in `n`, so the optimum is the largest feasible `n`. ∎

## 4. What is *not* claimed, and relation to prior work

Sources and the level at which each was read: `notes/coord-4/literature/prior_art_G.md`.

* **The model is a known one.** Without transients PC-MCK is the *multiple-choice nested (multi-period)
  knapsack* (Armstrong–Sinha–Zoltners 1982; Lin–Wu 2004); its two-choice case is the multiperiod binary
  knapsack (Faaland 1981; Gao–Birge–Gupta 2021, FPTAS) and, with `m(R)=a(R)=0`, `a(X)=m(X)=s_i`, exactly
  the scheduling problem `1‖Σ w_j U_j` (jobs in chain order, `p_j = s_j`, `w_j = c_j`,
  `d_j = min_{l≥j} M_l`). The "(peak during the block, bytes kept between forward and backward)"
  abstraction of a stage option is Rockmate's (Zhao et al., arXiv:2307.01236), which also runs a DP over
  it. The Pareto-list DP of claim 2 is the classical dominant-pairs DP (Lawler). Claims 1–2 are
  therefore a careful restatement, not a discovery.
* **Claim 3 is an XP-type bound** (`N^{O(K)}`), stated because it is explicit and simple. For the
  two-choice special case a stronger fixed-parameter result in the number of distinct sizes and weights
  is already known (Hermelin–Karhi–Pinedo–Shabtay 2021), so claim 3 is not the best possible dependence
  on `K`.
* **Claim 4 appears to be new but is elementary**: none of Rockmate, Rotor (Beaumont et al.), Checkmate,
  Moccasin, Kusumoto et al., Gruslys et al. states which of several identical blocks should receive which
  option. It is the chain analogue of "among identical jobs keep those with the latest due dates".
* **Greedy.** Greedy-by-density is not optimal in general (§7). Its exact positive counterpart is the
  Moore–Hodgson rule, optimal for `1‖Σ w_j U_j` when processing times and weights are oppositely ordered
  — a condition that holds trivially inside one class, which is the closed form of claim 5.
* **Claim 6 is known in substance**: ActNN (Chen et al., arXiv:2104.14129) proves unbiasedness of the
  activation-compressed gradient under an unbiased quantiser (their Theorem 1) and a per-layer additive
  variance decomposition (their Theorem 3), in which each layer's term is conditioned on the already
  noisy incoming gradient. Treating `ε_i²` as a per-stage constant is the first-order version of that
  statement; §5 keeps "first-order" explicit and measures where it stops holding.

* PC-MCK with `K = N` distinct classes contains 0/1 knapsack (take a single binding constraint), so no
  algorithm polynomial in `N` *and* `K` is claimed; the result is pseudo-polynomial in general and
  polynomial for fixed `K`.
* Only single-level rematerialization is modelled (each recomputed stage is rebuilt once from an
  available input). Multi-level / nested checkpointing (Revolve-type schedules), where recomputation
  cost depends on checkpoint spacing, is outside this theorem.
* Claim 4 asserts the existence of *an* optimal solution with the threshold pattern, not that every
  optimal solution has it.

## 5. Additive precision budget (claim 6)

Source: `notes/coord-4/g1_precision_budget.md` (g-precision, completed by g-precision-proof; Parts A–B,
every step checked by the coordinator). Check functions: `verify/g1_precision_checks.py`.

**Setting.** The forward pass is exact. Stage `i`'s backward VJP is evaluated at a *stored copy*
`x̃_i = x_i + d_i` of its input, with `d_i = 0` for R (if the recompute is bitwise identical), and `(1,8,7)` or
E4M3 rounding error for X or Q. Let `g̃` be the resulting gradient (or input cotangent).

*Error model per choice (A7).*

| choice | format | `u` | RN | SR |
|---|---|---|---|---|
| R | none | — | `d = 0` | `d = 0` |
| X | `(1,8,7)` | `2^-8` | `|d| ≤ u|x|/(1+u)` | `E d = 0`, `Var d ≤ u²x²` |
| Q | E4M3, scale `s` | `2^-4` | `|d| ≤ max(u|x|/(1+u), 2^-10·s)` | `E d = 0`, `Var d ≤ max(u²x², 2^-20·s²)` |

Hence `e(X) ≈ e(Q)/256`, **not 0** (the SPEC's default was wrong).

**First-order expansion (B1).** If the stage maps are `C²`, then `g̃ − g = Σ_i A_i d_i + R`, where
`A_i = (exact reverse sweep of stages i−1..1) ∘ (K_i[λ_i], H_i[λ_i])`. Here `H_i[λ_i]` and `K_i[λ_i]` are
the `λ_i`-weighted second derivatives of `f_i` with respect to its input and parameters, and `λ_i` is the
exact cotangent. *Proof:* a Taylor expansion of each VJP at `x_i` in the direction `d_i`, propagated through
the exact linear reverse sweep. The error enters only through the evaluation points of the VJPs, so it is
a sum over stages. ∎

**Claim 6 (precise form).** Let `F = Σ_i A_i d_i`, `σ_ik² = Var d_ik` and `ε_i² = Σ_k |A_i e_k|² σ_ik²`.

(a) *SR, exact for the linearised error:* if the `d_ik` are independent and zero-mean (SR with
independent draws), then `E|F|² = Σ_i ε_i²`.
*Proof:* `E|F|² = Σ_{i,k} Σ_{j,l} E[d_ik d_jl]·⟨A_i e_k, A_j e_l⟩`, and every cross term vanishes by
independence and zero mean. ∎

(b) *Rigorous non-asymptotic bound (B8.1).* Let `M_2 = sup ‖D²g̃(d)‖` over the box `|d_ik| ≤ h_ik` (`h_ik` =
format gap at `x_ik`) and `η_i = Σ_k h_ik² ≤ 4u²|x_i|²`. Then under SR
`(E|g̃ − g|²)^{1/2} ≤ (Σ_i ε_i²)^{1/2} + (M_2/2)·Σ_i η_i`, and under RN
`|g̃ − g| ≤ Σ_i ε_i^RN + (M_2/8)·Σ_i η_i`, with `ε_i^RN = ½·Σ_k |A_i e_k|·h_ik`.
*Proof:* the box is convex and contains 0, so Taylor with integral remainder gives
`|R| ≤ ½·M_2·|d|² ≤ ½·M_2·Σ η_i` surely (`/8` under RN, where `|d| ≤ h/2`). Minkowski in `L²` (SR) or the
triangle inequality (RN) finishes the proof. ∎

(c) *What is false.* The squared law under RN fails: the errors can be coherent, by a factor `√(N n)`,
attained (**kill G1-P1**). Under SR, in long weight-tied chains, the second-order bias
`b_i = ½·Σ_k σ_ik² B_ik` has a constant sign and adds coherently: +24% at `N = 768` with E4M3
(**kill G1-P2**). For `(1,8,7)` this term is `2^8` times smaller.

**Consequences for the DP.** Every quantity is additive over stages, so the planner keeps the DP of
claim 2:
* SR, first order: one accumulator `Σ e_i(y_i) ≤ E_max` with `e_i(y) = ε_i²(y)` (this is the 3-D regime of
  §6);
* SR, rigorous: two accumulators, `(Σ ε_i²)^{1/2} + (M_2/2)·Σ η_i ≤ E_max^{1/2}`;
* long tied chains: add `(Σ β_i)²`;
* RN: one *linear* accumulator `Σ ε_i^RN ≤ E_max^{1/2}`.

`ε_i²` depends on the stage's position through `A_i`, so (H1) ("a class shares `e`") is an approximation
for the precision term. The exact DP of claim 2 does not need (H1).

*Measured.* `E|g̃ − g|²/Σ ε_i² = 1.000 ± 0.002` over 25 chain/assignment configurations at 20,000 draws
(worst: 1.013 ± 0.002, all-E4M3, `N = 6`). Condition numbers from 1 to `10^8` move the law by ≤ 4.8% (E4M3)
and ≤ 0.30% (`(1,8,7)`); what breaks it is the format gap times the curvature of the backward map, together
with chain length. *Prior art:* ActNN (arXiv:2104.14129) proves unbiasedness (Thm 1) and an additive
conditional-variance decomposition (Thm 3); (a) is its first-order form with explicit `A_i`. New here are
the explicit operator, the bounds in (b), the RN and bias counterexamples, and the per-format constants.

## 6. Solver selection, complexity and measurements

**Cross-validation.** Brute force, the Pareto DP, the table DP, the threshold enumeration and an
independent MILP (HiGHS via `scipy.optimize.milp`) agree on:

* 2,130 small instances (N ≤ 13, K ≤ 4; 1,630 integer, 500 generic reals), with 0 mismatches;
* 320 instances on an N × K × loop × precision grid against the MILP (max |Δ| = 3.8e-13).

Claim 1 matches an event simulator on 6,000/6,000 instances. Claim 4 shows 0 counterexamples in
2,500 + 1,200 instances under (H1–H3), but 180/2,000 once (H3) is dropped and 10/2,000 once (H2) is
dropped. The pytest gate re-runs a reduced version of each in about 5 s.

**Selection rule** (`select_solver`, `solve(inst, "auto")`; 300/300 optimal in a random audit):

1. **Small-`N` guard:** `N ≤ 7` (`3^N ≤ 2187`) → brute force, which is the fastest exact solver at every
   `N ≤ 7` (0.02–0.10 ms). This is `SMALL_N_GUARD = 7` in the test.
2. **Integer (byte-quantised) data** → table DP, `3·N·W·E_W` cell updates at 0.9–1.3 ns each.
3. **Generic real data** → Pareto DP (32 ns per candidate with a 2-D state, 113 ns with 3-D).
4. Threshold enumeration only for `K = 1`, or `K = 2` with real data and `N ≤ 32`, where it is fastest.
5. Race guard: when the Pareto frontier size is unknown, run the Pareto DP with the costed solver's
   predicted time as its budget, then fall back.

**Scaling to `N = 1024..32768`** (K = 3 transformer-like classes, 3-pass loop, `M_max` = 50% of
store-all, byte budgets growing linearly with `N`; *italic = modelled from fitted unit costs*, the rest
measured). Wire scalars are 0: this is a single-node planning problem.

| N | 2-D (no precision budget): table cell updates | workspace bytes (value table) | time | 3-D (E_max active): cell updates | workspace bytes | time |
|---|---|---|---|---|---|---|
| 1,024 | 3.12e7 | 171,840 | 0.023 s | *1.69e10* | 8.8e7 | *22.7 s* |
| 2,048 | 1.25e8 | 343,872 | 0.072 s | *1.35e11* | 3.5e8 | *181 s* |
| 4,096 | 5.02e8 | 687,936 | 0.28 s | *1.08e12* | 1.4e9 | *0.40 h* |
| 8,192 | 2.01e9 | 1,376,064 | 1.74 s | *8.66e12* | 5.6e9 | *3.2 h* |
| 16,384 | *8.46e9* | 2,752,320 | *7.3 s* | *6.93e13* | 2.3e10 | *25.8 h* |
| 32,768 | *3.38e10* | 5,504,832 | *29.3 s* | *5.54e14* | 9.0e10 | *206 h* |

The table shows measured updates. The a-priori count `3·N·W·E_W`, which the selection rule uses and
pytest prints as JSON, is an upper bound (32,993,280 at `N = 1024` versus 3.12e7 measured), because
transitions that violate a stage budget are skipped. The test asserts `measured ≤ predicted` and the
`Θ(N²)` growth (ratio 3.5–4.5 per doubling).

**Honest scaling statement.** With budgets proportional to `N`, the table DP is `Θ(N²)` without and
`Θ(N³)` with an active precision budget. The 2-D regime is solved exactly up to `N = 32768` in about
half a minute. The 3-D regime is exact and fast only up to `N ≈ 300` (measured to `N = 320`); at
`N = 32768` it is out of reach (modelled 206 h). For that regime the exact theorem gives only the
structure, through claim 4: at most `Π_k C(n_k + 2, 2)` threshold configurations. The scalable algorithm
is a follow-up problem (G1-F1).

**Zero regression at `N = 1024`.** Every solver used is exact, so the returned plan's recompute time is
≤ that of any heuristic by construction. On the realistic `N = 48` loop scenarios the gaps are:

* greedy-by-density is optimal in 6 of 8 budgets, within +1.6% otherwise;
* store-earliest-first is up to +452% and store-latest-first up to +431%.

Planning time at `N = 1024` is 23 ms (2-D).

## 7. Refuted shortcuts (kills)

| kill | false statement | what is true instead |
|---|---|---|
| G1-K1 | claim 4 without (H3) | fails: `m=[[0,1]]·2, a=[[0,2]]·2, t=[[1,0]]·2, M=[2,1]`: monotone 2, optimum 1 |
| G1-K2 | claim 4 without (H2) | fails (`N = 3`); holds again under (H2′) |
| G1-K3 | claim 4 if one stage of a class has perturbed parameters | fails: (H1) is needed |
| G1-K4 | greedy by density `t/m` is optimal | fails (greedy 3, optimum 2) |
| G1-K5 | "store the largest recompute cost first" | fails |
| G1-K6 | optimal stored sets are nested across budgets | fails |
| G1-K7 | rounding the LP relaxation is optimal | fails |
| G1-K8 | the timeline lemma holds without (A0) | fails if `a < m` or `U` depends on the phase |
| G1-P1 | the squared precision budget holds under RN | coherent errors exceed it by `√(N n)`, attained; use the linear RN budget |
| G1-P2 | the SR first-order budget is accurate for any chain length | tied chains add a coherent second-order bias (+24% at `N = 768`, E4M3) |

## 8. Status of the claims

| claim | status |
|---|---|
| 1 | proved under (A0); necessity of (A0) shown (G1-K8) |
| 2 | proved; five solvers agree |
| 3 | proved (exact or integer data) |
| 4 | proved under (H1, H2, H3) and (H1, H2′, H3); each hypothesis shown necessary |
| 5 | proved |
| 6 | proved in the precise form of §5 (a, b); the RN and long-chain forms refuted (kills G1-P1, G1-P2) |

## 9. Drop-in implementation (gate 4)

`impl/g1_prefix_constrained_remat_dp.py` (143 lines, numpy only):
* `plan(m, a, t, M, e=None, E_max=None) -> (cost, y)` is exact for real data:
  * brute force when `N ≤ 7` (`SMALL_N_GUARD`);
  * a vectorised `(P, cost)` Pareto DP otherwise;
  * a staircase-skyline `(P, E, cost)` Pareto DP when the precision budget is active;
* `peak_bytes` is the timeline-lemma feasibility check;
* `threshold_form(cls, m, a, y)` gives the `R…R Q…Q X…X` normal form of claim 4 (ties: larger `a` first).

Tests (`test_impl_*`) compare it with brute force on 400 random instances, with and without
`E_max`, including infeasible ones. They also compare it with the table DP on the `N = 512` transformer
scenario, and check that the threshold form keeps feasibility and cost. The scenario at `N = 1024` is
solved in 0.6 s (the numba table DP in `verify/g1_remat_ref.py` takes 0.04 s).
