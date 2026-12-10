# THM-G3 — Makespan-Optimal k-Slot Arena Ring Scheduling for Gather → Wire Pipelines

**Problem:** G3 (Track G). **Coordinator:** math-swarm-4-combinatorial-unification.
**Reference code:** `verify/g3_ring_ref.py` (exact discrete machinery), `verify/g3_fluid_ref.py` (closed
forms) · **Test:** `verify/test_thm_g3_arena_ring_schedule.py` · **Benchmark:** `benchmarks/g3_ring/`.

> Scope note on the three-gate standard. The forward map is the makespan `C_max` as a function of the
> schedule data; its "adjoint" is the critical-path subgradient (claim 6), which is exact because
> `C_max` is max-plus. The low-mantissa clause is claim 8.

---

## 1. Model

* **Data.** Shards `1..T` in fixed order, sizes `s_j > 0`. Gathering shard `j` takes
  `α_g + β_g s_j`; one gatherer, shards in order. Sending a chunk of `B` bytes takes
  `ω(B) = α_w + β_w B`; one wire.
* **Chunks.** A partition of `1..T` into `K` contiguous chunks `I_1..I_K`, `B_i = Σ_{j∈I_i} s_j`,
  `γ_i = α_g|I_i| + β_g B_i`, `ω_i = α_w + β_w B_i`.
* **Barrier.** The consumer quiescence barrier is initiated at `t_q ≥ 0`; no send may start before
  `θ := t_q + τ`. Gathering is not blocked by the barrier.
* **Arena.** A chunk is *alive* from the start of gathering its first shard (when its full size is
  reserved) until its send completes. *Variant V* (variable ring): at most `k` chunks and at most `M`
  bytes alive. *Variant F* (fixed slots): at most `k` chunks alive and every `B_i ≤ M/k`.
* **Conventions that matter.** (i) The wire is **FIFO**: chunks are sent in gather order. (ii) The setup
  `α_w` is **non-anticipatory**: it starts only when the chunk is fully gathered. Both are assumptions,
  not consequences (see claim 1 and §6).
* **Earliest-start recurrence.** With `l(i)` the smallest `l ≤ i` such that `i−l+1 ≤ k` and
  `Σ_{m=l}^{i} B_m ≤ M` (variant F: `l(i) = max(1, i−k+1)`), `G_0 = W_0 = 0`:

  ```
  G_i = max(G_{i−1}, W_{l(i)−1}) + γ_i          (gather completion of chunk i)
  W_i = max(G_i, W_{i−1}, θ) + ω_i              (wire completion of chunk i)
  C_max = W_K,     downtime = W_K − t_q.
  ```
* **Objective.** Minimise `C_max` over partitions; among makespan-optimal schedules maximise `t_q`
  (minimise consumer downtime). `φ*` = fraction of `S_tot = Σ s_j` gathered by the optimal `t_q*`.

## 2. Statement

**Theorem G3.**

1. *(Earliest start.)* For a fixed partition and a FIFO wire, every feasible schedule has
   `G'_i ≥ G_i`, `W'_i ≥ W_i`; the recurrence is attained; completion times are non-decreasing in any
   inserted idle time. Without the FIFO restriction the statement is false.
2. *(Exact DP.)* With `E^{(d)}_i := max(G_i, W_{i−d})`, `d = 1..k−1`, the future of a partial schedule
   depends on its past only through the boundaries of its last `k−1` chunks and the vector
   `(E^{(1)},…,E^{(k−1)})`, on which all transitions are isotone; Pareto pruning is exact. For `k = 2`
   the vector is one scalar: an `O(T·w²)`-time, `O(T·w)`-space min-DP (`w` = largest number of
   consecutive shards fitting in `M`). For `k = 3` the DP is exact; no polynomial bound on its front
   size is proved.
3. *(Barrier decomposition and optimal barrier time.)* For a fixed partition `π`,
   `C_max(π, θ) = max( C0(π), θ + D(π) )`, where `C0` is the no-barrier makespan and `D(π)` the longest
   barrier-to-sink path. Hence `t_q = 0` is makespan-optimal, and with `C*` the optimal makespan,
   `t_q* = C* − τ − min{ D(π) : C_max(π; t_q = 0) = C* }`. Moreover `φ* ≤ M / S_tot`.
4. *(No arena.)* If the arena never blocks, `C_max = max( θ + Σ_i ω_i , max_i [ Σ_{m≤i} γ_m + Σ_{m≥i} ω_m ] )`,
   and the optimal partition (optionally with a per-chunk cap) is computable in `O(T)` after prefix
   sums. With cap `M` this value is a lower bound for every `k` and both variants.
5. *(Slot count.)* Variant V: `C*_3 ≤ C*_2`, with equality for `T ≤ 2` and under each of the
   certificates S1–S3 of §3.5, but strict inequality is possible from `T = 3` on. Variant F: neither
   `k = 2` nor `k = 3` dominates. So "double buffering is always enough" is false.
6. *(Sensitivity.)* For a fixed partition, `C_max` is a convex piecewise-linear function of
   `(α_g, β_g, α_w, β_w, τ, t_q)`; the coefficient vector of any critical path is a subgradient, the
   gradient where the critical path is unique. In the sizes `s_j` this holds only locally in variant V.
7. *(Shape, homogeneous shards.)* For `k = ∞` a unimodal optimal chunk-size sequence always exists
   (non-decreasing up to the fixed point `B* = α_w/(b_g − β_w)`, non-increasing above it). With a
   binding byte cap this is false.
8. *(Rounding.)* If every `+` and `×` of the recurrence is rounded to a format with unit roundoff `u`
   (max is exact) and all data are non-negative, the computed makespan satisfies
   `|Ĉ − C_max| ≤ γ_{2K+4}·C_max`, `γ_n = nu/(1−nu)`. In contrast `t_q*` is a discontinuous function of
   the data.
9. *(Fluid closed forms.)* See §4.

## 3. Proofs

Throughout, `W_j = G_j = 0` for `j ≤ 0`.

### 3.1 Claim 1

Let `G'_i, W'_i` be the completion times of any feasible schedule with a FIFO wire, and `σ_i` the
instant chunk `i` is admitted.

(a) The wire sends chunk `i` after it is gathered, after chunk `i−1` is sent and not before `θ`:
`W'_i ≥ max(G'_i, W'_{i−1}, θ) + ω_i`. In particular `W'` is non-decreasing in `i`.

(b) At `σ_i` every chunk `j < i` has been started (the gatherer is sequential), so the alive set is
`{j < i : W'_j > σ_i} ∪ {i}`, which by monotonicity of `W'` is a contiguous range `{j_0,…,i}`. Admission
requires this range to pass the count and byte tests. Both tests are preserved when the range shrinks,
and `l(i)` is the smallest start of a passing range, so `j_0 ≥ l(i)`, i.e. `W'_{l(i)−1} ≤ σ_i`.
Together with `σ_i ≥ G'_{i−1}`: `G'_i ≥ max(G'_{i−1}, W'_{l(i)−1}) + γ_i`.

(c) The right-hand sides of (a), (b) are isotone in their arguments, so induction on `i` gives
`G'_i ≥ G_i`, `W'_i ≥ W_i`.

(d) The recurrence is itself feasible — at `σ_i = max(G_{i−1}, W_{l(i)−1})` the alive set is contained
in `{l(i),…,i}` — so it is attained. Inserting idle `d^g_i, d^w_i ≥ 0` after eligibility yields the same
recurrence with `γ_i + d^g_i`, `ω_i + d^w_i`; an isotone max-plus system is monotone in its data.

*FIFO is needed.* Sizes `(2,1,1,1)`, one shard per chunk, `k = 3`, `M = 3`,
`(α_g, β_g, α_w, β_w, τ) = (0.625, 1, 0, 0.5, 5)`: the best FIFO schedule over all partitions has
makespan `9.75`; sending chunk 2 before chunk 1 gives `9.25` (the short send frees bytes that admit
chunk 3 half a unit earlier). ∎

### 3.2 Claim 2

Let `d* := i+1−l(i+1) ∈ {0,…,k−1}` be the number of older chunks co-alive with chunk `i+1` at its start;
`d*` and all `γ, ω` depend only on the boundaries of the last `k` chunks. Then

```
(1)  W_i       = max(E^(1)_i, θ) + ω_i
(2)  G_{i+1}   = E^(d*)_i + γ_{i+1}   if d* ≥ 1,      W_i + γ_{i+1}   if d* = 0      (W_i ≥ G_i)
(3)  E^(1)_{i+1} = max(G_{i+1}, W_i),
     E^(d)_{i+1} = max(G_{i+1}, W_{i+1−d}) = max(G_{i+1}, G_i, W_{i−(d−1)}) = max(G_{i+1}, E^(d−1)_i),  d ≥ 2
(4)  C_max     = max(E^(1)_K, θ) + ω_K.
```

(2) is the recurrence for `G` rewritten (`max(G_i, W_{i−d*}) = E^{(d*)}_i`); (3) uses `G_{i+1} ≥ G_i`.
So, for a fixed discrete state (start boundaries of the last `k−1` chunks and the end position), the
final makespan is an isotone function of `(E^{(1)},…,E^{(k−1)})`; a tuple that is componentwise `≥`
another with the same discrete state can never complete strictly better, and discarding it is exact.
For `k = 2` there is one coordinate, each front has one element, and the DP is a min-DP over states
(begin, end) of the last chunk: at most `T·w` states with at most `w` predecessors each. ∎

### 3.3 Claim 3

For a fixed partition every `G_i, W_i` is a longest path from two sources, the origin (time 0) and the
barrier (time `θ`). Using `max(max(a, θ+d), max(a', θ+d')) = max(max(a,a'), θ+max(d,d'))` and
`max(a, θ+d) + c = max(a+c, θ+d+c)`, induction over the recurrence shows that every node equals
`max(a_node, θ + d_node)`, where `a` solves the recurrence without barrier and `d` solves
`dG_i = max(dG_{i−1}, dW_{l(i)−1}) + γ_i`, `dW_i = max(dG_i, dW_{i−1}, 0) + ω_i` started from `−∞`.
With `C0 = a_{W_K}`, `D = d_{W_K}`: `C_max(π, θ) = max(C0(π), θ + D(π))`.

`C_max` is non-decreasing in `t_q`, so `t_q = 0` is optimal for the makespan and
`C* = min_π max(C0(π), τ + D(π))`. A pair `(π, t_q)` attains `C*` iff `C0(π) ≤ C*` and
`t_q ≤ C* − τ − D(π)`; the partitions admitting some such `t_q ≥ 0` are exactly those optimal at
`t_q = 0`. Maximising over them gives the formula for `t_q*`.

No send starts before `θ ≥ t_q`, so every chunk started by time `t_q` is still alive at `t_q`; their
total size is at most `M` in both variants. Hence the bytes gathered by `t_q*` are at most `M`. ∎

### 3.4 Claim 4

With `l(i) = 1` for all `i`, `G_i = Γ_i := Σ_{m≤i} γ_m` and `W_i = max(Γ_i, W_{i−1}, θ) + ω_i`.
Unrolling, `W_K = max_i [ max(Γ_i, θ) + Σ_{m≥i} ω_m ]`, and `θ + Σ_{m≥i} ω_m` is largest at `i = 1`.

*Linear-time optimiser.* `Γ` depends only on the end position `e` of a chunk
(`Γ[e] = α_g e + β_g S[e]`), so by claim 2 the state is the scalar `W[e]` and, with `c_e = max(Γ[e], θ)`,
`W[e] = min_{b<e, S[e]−S[b] ≤ cap} max(c_e, W[b]) + α_w + β_w (S[e]−S[b])`.
`W[b]` is non-decreasing in `b` (delete the last shard from an optimal partition of the prefix `b+1`;
all times are isotone in the data). Therefore `{b : W[b] ≤ c_e}` is a prefix `[0, b_0(e)]` with `b_0`
non-decreasing; on it the objective `c_e + α_w + β_w(S[e]−S[b])` is minimised by the largest admissible
`b`. Beyond it the objective is `α_w + β_w S[e] + H[b]`, `H[b] = W[b] − β_w S[b]`, minimised over a
window whose two ends only move right: a monotone deque gives amortised `O(1)` per `e`.
Dropping arena arcs can only shorten longest paths, hence the lower-bound property. ∎

### 3.5 Claim 5

*Variant V is monotone in `k`.* `l_3(i) ≤ l_2(i)` and `W` is non-decreasing, so every partition is at
least as fast with `k = 3`: `C*_3 ≤ C*_2`. For `T ≤ 2` there are at most two chunks and `l` coincides.

*Strict gain.* Sizes `(2,1,2)`, `α_g = α_w = τ = 0`, `β_g = β_w = 1`, `M = 6`. With `k = 3` the partition
`2|1|2` gives `G = (2,3,5)`, `W = (4,5,7)`: `C* = 7`. With `k = 2`: `2|1|2` gives
`G_3 = max(G_2, W_1) + 2 = 6`, `W = (4,5,8)`; `{2,1}|2` gives `W = (6,8)`; `2|{1,2}` gives `W = (4,8)`;
`{2,1,2}` gives `10`: `C* = 8`. The same numbers hold in variant F (slots of 2 and 3).

*Certificates for `C*_2 = C*_k`, all `k ≥ 2`, variant V.*
**S1** No three consecutive shards fit in `M` (then `l_3 = l_2` for every partition).
**S2** `C*_2` equals the no-arena bound of claim 4 with cap `M`.
**S3** The no-arena-optimal partition has `τ ≤ γ_1`, `B_i + B_{i+1} ≤ M` and `ω_i ≤ γ_{i+1}` for all `i`.
Proof of S3: by induction `W_i ≤ G_{i+1}` — `W_1 = G_1 + ω_1 ≤ G_1 + γ_2 = G_2`, and if `W_{i−1} ≤ G_i` then
`W_i = G_i + ω_i ≤ G_i + γ_{i+1} = max(G_i, W_{i−1}) + γ_{i+1} = G_{i+1}`. So with `k = 2` the gatherer
never waits for the arena, the schedule equals the no-arena one, and `C*_2` meets the lower bound.

*Variant F.* The instance above favours `k = 3`; any wire-bound instance with `α_w > 0` and chunks at the
slot cap favours `k = 2` (slots shrink from `M/2` to `M/3`, so more setups are paid); and `k = 3` is
infeasible as soon as one shard exceeds `M/3`. ∎

### 3.6 Claim 6

For a fixed partition and fixed `l(·)`, `C_max` is the maximum over source-to-sink paths of
(source value) `+ Σ γ_i` over the path's `G` nodes `+ Σ ω_i` over its `W` nodes. Each path value is affine
in `(α_g, β_g, α_w, β_w, τ, t_q, s)`, so `C_max` is convex piecewise linear and the coefficient vector of
a critical path is a subgradient:

```
∂/∂α_g = Σ_{G nodes} |I_i|      ∂/∂β_g = Σ_{G nodes} B_i      ∂/∂α_w = #W nodes      ∂/∂β_w = Σ_{W nodes} B_i
∂/∂τ = ∂/∂t_q = [the path starts at the barrier]
∂/∂s_j = β_g·[chunk(j) is a G node] + β_w·[chunk(j) is a W node].
```

`l(·)` does not depend on `(α, β, τ, t_q)`, so in those variables the statement is global. In `s` it is
local in variant V: `l(·)` changes when a co-alive sum crosses `M` and `C_max` jumps (sizes `(2,2,1)`, one
shard per chunk, `k = 2`, `M = 4`, unit rates: `C_max = 7`, but `9` for `s_2 = 2 + 10^{-9}`). For the
optimal value `C* = min_π f_π`: wherever `C*` and `f_π` of an optimal `π` are both differentiable,
`∇C* = ∇f_π`, since `f_π ≥ C*` with equality at the point. ∎

### 3.7 Claim 7

Homogeneous shards of size `s`, per-shard gather time `g = α_g + β_g s`, per-shard wire time `w = β_w s`,
`n* = α_w/(g − w)` if `g > w`, `n* = ∞` otherwise. Claim: for `k = ∞`, any multiset of chunk sizes is
arranged optimally by placing the sizes `≤ n*` in non-decreasing order followed by the sizes `> n*` in
non-increasing order.

By claim 4 the makespan is `max(θ + Σω, max_j P_j)` with
`P_j = g N_j + (K−j+1) α_w + w (N − N_{j−1})`, `N_j` = shards in chunks `1..j`. Swapping adjacent chunks of
sizes `(x, y)` at positions `i, i+1` changes only `N_i`, hence only `P_i` and `P_{i+1}`.
If `x > y`: `P'_i < P_i` and `P'_{i+1} − P_i = (g − w) y − α_w`, so the swap does not raise the maximum when
`y ≤ n*`. If `x < y`: `P'_{i+1} < P_{i+1}` and `P'_i − P_{i+1} = α_w − (g − w) x`, harmless when `x > n*`.
Every harmless swap removes one inversion relative to the target order, so bubble sort terminates in it.
`n* s` is the fluid fixed point `B*`.

*With an arena the statement fails.* Five unit shards, `k = 2`, variant V, `M = 3`, `α_g = 0`, `β_g = 1`,
`α_w = β_w = 1.5`, `τ = 0`: the unique optimum is `(2,1,2)` with `C* = 14`; the best unimodal partitions
cost `14.5`. (The pair test `B_{i−1} + B_i ≤ M` with odd `M` is filled exactly only by alternating
sizes.) ∎

### 3.8 Claim 8

All quantities are non-negative; `max` is exact; each rounded operation satisfies
`fl(a ∘ b) = (a ∘ b)(1 + δ)`, `|δ| ≤ u`. Say a computed value `x̂` has *depth* `p` if
`x̂ = x(1 + η)` with `(1−u)^p ≤ 1 + η ≤ (1+u)^p`. If `â, b̂ ≥ 0` have depths `p, q` then `â + b̂` lies between
`(a+b)(1−u)^{max(p,q)}` and `(a+b)(1+u)^{max(p,q)}` — a sum of non-negative terms cannot cancel — so
`fl(â + b̂)` has depth `max(p,q)+1`; `max(â, b̂)` has depth `max(p,q)`; a product with an exact parameter has
depth `p+1`. Rounding `B_i` to the format gives depth 1, `β B̂_i` depth 2, `γ̂_i` and `ω̂_i` depth at most 3,
and each recurrence step adds one. A node reached after `n` recurrence steps has depth at most `n + 3`;
`W_K` is reached after at most `2K` steps (a longest path alternates through at most `K` gather and `K`
wire nodes), and `θ̂` has depth 1. Hence `Ĉ = C_max(1+η)` with `|η| ≤ (1+u)^{2K+4} − 1 ≤ γ_{2K+4}` whenever
`(2K+4)u < 1`. ∎

*`t_q*` is discontinuous.* Sizes `(1,1)`, `(α_g, β_g, α_w, β_w, τ) = (0.25, 1.5, 1.5, 2, 2)`, `M = 8`,
`k = 2`. One chunk: `γ = 3.5`, `ω = 5.5`, `C = max(3.5, θ) + 5.5 = 9` for `t_q ≤ 1.5`. Two chunks:
`W_1 = max(1.75, 2) + 3.5 = 5.5`, `W_2 = max(3.5, 5.5) + 3.5 = 9`, with barrier slack `0`. So `C* = 9` and
`t_q* = 1.5`. Raise `β_g` by any `ε > 0`: the single chunk now costs `9 + 2ε`, the pair still costs
exactly `9` (its critical path starts at the barrier), and `t_q*` drops to `0`. The makespan moved by
nothing; the secondary optimum moved by `1.5`. The well-posed quantity is the tolerant one,
`t_q*(η) = max{ t_q : min_π C_max(π, t_q) ≤ (1+η) C* }`.

## 4. Fluid limit (claim 9)

Source: `notes/coord-4/g3_fluid_closed_form.md` (g3-fluid-proof; full proofs, exact `Fraction` checks in
`verify/g3_fluid_checks.py`). Chunk sizes `B_1..B_K ≥ 0` with `Σ B = S` and optional cap `B_i ≤ L`; gather
`b_g B_i`; send `α_w + β_w B_i`; release `r = t_q + τ`; `k = M = ∞` unless stated. Write `a = α_w/b_g`,
`ρ = β_w/b_g`, `σ_n = Σ_{j<n} ρ^j`, `Φ_K = Σ_{j<K} min(L, a σ_j)` and `K_min = ⌈S/L⌉`.

**Lemma 0 (reduction).** `C(B; r) = Kα_w + β_w S + max(r, c(B))`, where `c(B) = max_i h_i` and
`h_i = b_g P_i − β_w P_{i−1} − (i−1)α_w` is the wire idle time.
*Proof.* Unroll the no-arena recurrence (claim 4) and subtract `Σ ω = Kα_w + β_w S`. Since
`h_{i+1} − h_i = b_g(B_{i+1} − a − ρB_i)`, "no idle" means exactly the geometric ramp `B_{i+1} = a + ρB_i`. ∎

**Claim 9.** Assume `α_w > 0`.
(a) *(Fixed K; classical: Wang et al. 1998, Baker–Trietsch.)* The no-idle ramp is the unique optimum when
uncapped. With a cap, the optimum is the capped ramp. Exact regimes, uniqueness and an exact dual
certificate are new (note, Thm 2).
(b) *(Optimal chunk count.)* `K* = max{K ≥ 1 : Φ_K < S}` is the unique optimal count. The threshold
`c_K > α_w ⇔ K < K*` holds, and `β_w S + K*α_w < C*(0) ≤ β_w S + (K*+1)α_w`. Uncapped, the SPEC's
approximation "`C ≈ b_g S + ω(last chunk)`" is exact: `C*(0) = b_g S + α_w + β_w B_{K*}`.
*Proof sketch.* Prepending a zero chunk gives `c_{K+1} ≤ max(0, c_K − α_w)`. At `S = Φ_{K+1}` the capped
ramp from `a` makes `c_K = α_w`. `c_K(S)` is strictly increasing in `S`, which gives the threshold, hence
monotonicity of `Kα_w + c_K` on both sides of `K*`. ∎
(c) *(Barrier; new.)* `C*(r) = β_w S + min_{K ≥ K_min}[Kα_w + max(r, c_K)]`.
* If `r ≤ c_{K*}`, the optimum is `K*` in path mode.
* Otherwise only `K_r = min{K : c_K ≤ r}` (barrier mode) and `K_r − 1` (path mode) can be optimal.

(d) *(Optimal barrier; new.)* `t_q* = max(0, c_{K̂} − τ)`, with `K̂` the smallest optimal `K` at `r = τ`.
Moreover `t_q* ≤ α_w`, hence `φ* ≤ a/S`.
*Proof:* claim 3 with `D(π) = Kα_w + β_w S`, plus (b) and (c). ∎
(e) *(Sensitivities, the fluid "adjoint".)* Envelope formulas for `∂C*/∂(S, b_g, α_w, β_w, r)` hold with
explicit validity conditions, with a jump at `S = K L` (note, Thm 6). They are checked against exact
dual-number derivatives.
(f) *(`k = 2` transparency; new.)* Suppose a `k = ∞` schedule has `B_i + B_{i+1} ≤ M` and
`B_{i+1} ≤ a + ρB_i` at every index where the wire lags. Then the `k = 2`, byte-`M` recurrence gives the
same makespan. So, uncapped in path mode, the ramp runs under double buffering iff
`M ≥ max(B_1 + B_2, B_{K−1} + B_K)`, and `k = 3` cannot help there.
(g) *(`k = 3` in the fluid limit: numerical, not proved.)* With small `α_w`, `ρ < 0.4` and a heavy barrier
(`r ≥ 1.7·b_g M`), `k = 3` can be strictly better: up to 0.77% in a 240-instance sample. In a certified
instance (exact `spec_recurrence` for the `k = 3` schedule, makespan 2.914955), the best `k = 2` schedule
found by a MILP over `K ≤ 12` gives 2.937704. The `k = 2` value is a numerical optimum, not a proof. This
**corrects** the earlier observation (benchmark §3(c)) that the `k = 3` gain always vanishes in the fluid
limit; it vanishes when (f) applies.

*Bugs fixed in `verify/g3_fluid_ref.py`* (by g3-fluid-proof; recorded in kill G3-F1 and note §0):
* `α_w = 0` overflow/hang; the infimum over `K` is then not attained, and the module raises `ValueError`
  (conservative);
* a missing barrier point in `pareto_points` (252 of 600 instances wrong before the fix);
* float ties in `_Kstar` (3 of 600 wrong before the fix).

*Verification:* exact `Fraction` checks (`run_all()` takes 0.5 s and is run by
`test_claim9_fluid_closed_forms_exact`). The large run in the note covers 2,000 fixed-`K` certificates,
600 `K*` / barrier / Pareto instances, 500 sensitivity instances and 1,000 `k = 2` transparency
instances, all exact.

## 5. Relation to prior work

Sources: `notes/coord-4/literature/prior_art_G.md`.

* **Known.** The earliest-start max-plus recurrence for a two-stage pipeline with chunking is standard
  (flow shop with lot streaming and attached setups: Baker–Trietsch; Alfieri–Glass–van de Velde 2012;
  Şen–Topaloğlu–Benli 1998). For homogeneous, uncapped data, the geometric "ramp-up" chunk sequence
  `B_{i+1} = ρB_i + α_w/b_g` and the optimal number of chunks appear in Wang et al., UCB CSD-98-981
  (Ramp-up Theorem 4, No-stall Theorem 3, fixed-size optimum `√(B·g_b/ΣG_j)`). Earliest-release-date order
  solving `1|r_j|C_max` is textbook. Claim 4 without an arena and claim 7 for `k = ∞` are re-derivations in
  that tradition.
* **New here** (not found in the sources searched):
  1. the coupling of chunking with a **k-slot, M-byte arena** that blocks the gatherer until earlier sends
     complete, and the exact DP on the reduced state `E^{(d)}` (claim 2);
  2. the **barrier decomposition** and the closed form for the latest makespan-preserving barrier
     `t_q*` (claim 3), together with its discontinuity and the tolerant reformulation (claim 8);
  3. the refutation of "double buffering suffices" with certificates S1–S3 (claim 5);
  4. the `γ_{2K+4}` low-precision bound (claim 8) and the critical-path subgradient as the exact
     sensitivity map (claim 6).

## 6. What is *not* claimed

* No polynomial bound on the Pareto-front size for `k ≥ 3`. Measured fronts stay at 56–58 on log-normal
  data from `T = 1024` to `32768`, but this is not proved.
* Non-FIFO wire orders are outside the model (kill G3-K3). No exact algorithm for them is given.
* `k = 3` versus `k = 2` in the fluid limit: transparency (claim 9f) is proved. The strict `k = 3` gain in
  barrier-heavy regimes (9g) is numerical, since the `k = 2` side is a MILP optimum.
* Variant F with a shard larger than `M/k` is infeasible; no splitting of shards is modelled.

## 7. Refuted shortcuts (kills)

| kill | false statement | what is true instead |
|---|---|---|
| G3-K1 | variant V: `k = 2` is always optimal | `k = 3` strictly better from `T = 3` (`(2,1,2)`, `M = 6`: 8 vs 7); certificates S1–S3 give equality |
| G3-K2 | variant F: more slots never hurt (or never help) | neither `k = 2` nor `k = 3` dominates |
| G3-F1 | the fluid reference handles `α_w = 0` | it crashed or hung; now guarded (record of a fixed bug) |
| G3-K3 | a FIFO wire is without loss of generality | a non-FIFO order wins (9.25 vs 9.75) under a binding arena and barrier; without an arena FIFO is optimal |

## 8. Complexity, crossover guard and measurements

**DP cost** (C++ kernel, `benchmarks/g3_ring/`, log-normal 64 MiB shards, `M = 2 GiB`, so `w ≈ 31`
shards fit in the arena). Per shard, transitions and bytes are flat in `T`. Rows marked *model* are
linear extrapolations; all others are measured.

| T | config | regime | transitions | workspace bytes | max front | seconds |
|---|---|---|---|---|---|---|
| 1024 | k=2 V | gather-bound | 9.33e5 | 1.87e6 | 1 | 0.006 |
| 1024 | k=3 V | wire-bound | 1.62e7 | 4.79e7 | 56 | 0.249 |
| 2048 | k=2 V | gather-bound | 1.97e6 | 3.84e6 | 1 | 0.014 |
| 4096 | k=2 V | gather-bound | 4.10e6 | 7.83e6 | 1 | 0.026 |
| 8192 | k=2 V | gather-bound | 8.26e6 | 1.57e7 | 1 | 0.053 |
| 16384 | k=2 V | gather-bound | 1.64e7 | 3.13e7 | 1 | 0.106 |
| 16384 | k=3 V | wire-bound | 2.75e8 | 8.03e8 | 58 | 4.14 |
| 32768 | k=2 V | gather-bound | 3.27e7 | 6.25e7 | 1 | 0.225 |
| 32768 | k=2 F | gather-bound | 8.01e6 | 3.11e7 | 1 | 0.054 |
| 32768 | k=3 V | wire-bound | 5.46e8 | 1.6e9 | 58 | 8.1 |

The no-arena optimiser (claim 4) uses about 5 operations per shard (deque), measured for
`T = 1024..32768` in `test_gate3_operation_counts_json`. *Wire scalars:* the schedule moves exactly `S_tot`
bytes in `K` messages. Its only overhead over a single message is `K − 1` extra setups, which the optimiser
trades off explicitly. No scalar is ever sent twice.

**Small-`T` guard.** For `T = 1` the answer is the closed form `max(γ_1, θ) + ω_1`. For every `T ≥ 2` the
DP performs no more transitions than brute force has nodes (equal for `T ≤ 3`; 469 versus 16,383 at
`T = 14`) and is faster in wall time from `T = 2` (12 µs versus 37 µs), so no brute-force regime is needed.
**Zero regression at `T = 1024`:** the DP is exact, so its makespan is ≤ every heuristic by construction,
and it costs 6 ms (`k = 2`, variant V).

**Exactness evidence.** DP equals brute force on 6,000 instances (`|ΔC*| = |Δt_q*| = 0.0`). The recurrence
equals an event simulator in 3,000 trials, bit-identical on dyadic data, and inserted idle never helps.
The subgradient matches finite differences on 18,182 differentiable points; at 216 kinks the returned
value lies between the one-sided derivatives.

**Realistic scale** (`S_tot ∈ {40, 64, 85}` GiB, `M = 2 GiB`, 36 instances, all solved exactly):

* `k = 3` versus `k = 2` (variant V): identical optimum in 28/36 rows, gain ≤ 0.12% in the rest.
* `k = 2` V equals the flow-shop lower bound exactly in 6 of the 9 gather-bound log-normal rows, so it is
  certified optimal for every `k` there.
* Excess of baselines over the exact optimum: fixed chunk `M/2` +0.05–1.0% (log-normal), +2.7–11.7%
  (heavy-tailed); fixed `M/3` +0.18–19.5%; one shard per chunk up to +561%.
* `t_q*`: 0.08–2.19 s gather-bound, with `φ*` 0.07–4.2% (always below `M/S_tot` = 2.4–5%, as claim 3
  predicts).

*Hardware note.* The kernel timings above are single-threaded, on a shared Xeon 8488C (8 cores × 2 SMT,
14-CPU cgroup quota), with the environment default `OMP_NUM_THREADS=2` left unchanged.

## 9. Status of the claims

| claim | status | test |
|---|---|---|
| 1 (incl. FIFO necessity) | proved | `test_claim1_*` |
| 2 | proved | `test_claim2_*` |
| 3 | proved | `test_claim3_*` |
| 4 | proved | `test_claim4_*` |
| 5 | proved (instance, monotonicity, S1–S3) | `test_claim5_*` |
| 6 | proved | `test_claim6_*` |
| 7 | proved (`k = ∞`), refuted with an arena | `test_claim7_*` |
| 8 | proved bound; discontinuity exhibited | `test_claim8_*` |
| 9 | (a)–(f) proved (classical parts cited); (g) numerical | `test_claim9_fluid_closed_forms_exact` |

## 10. Drop-in implementation (gate 4)

`impl/g3_arena_ring_schedule.py` (181 lines, pure Python):
* `optimal_schedule(sizes, params, k, M, variant)` is the exact DP of claim 2 (Pareto fronts over
  `E^{(d)}`, a single scalar for `k = 2`);
* `no_arena_schedule(sizes, params, cap)` is the `O(T)` deque optimiser and lower bound of claim 4;
* `makespan(...)` is the recurrence of claim 1;
* `latest_barrier(...)` is the tolerant `t_q*(η)` of claim 8, computed by bisection with the primary DP
  only.

Guard: `T = 1` uses the closed form. Recommended default: `k = 2`, variant V; the realistic-scale gain of
`k = 3` is ≤ 0.12%.

Tests (`test_impl_*`) check it against brute force over all partitions on 500 instances and against the
reference evaluator. They also cover the kill G3-K1 instance (8 versus 7), `t_q* = 1.5`, infeasible
shards and the `k ≥ 2` check. The C++ kernel `benchmarks/g3_ring/g3_dp.cpp` remains the fast path at
`T ≥ 10^4`; the Python module takes about 1.5 s at `T = 1024`.
