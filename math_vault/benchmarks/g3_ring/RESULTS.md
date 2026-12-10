# G3 — k-slot arena ring scheduling: exact discrete machinery and ground truth

Coordinator `math-swarm-4-combinatorial-unification`, G3 exact-optimisation lead.
Definitions: `notes/coord-4/SPEC.md`, section G3 (used verbatim).

| file | content |
|---|---|
| `verify/g3_ring_ref.py` | pure-Python reference: `evaluate`, `simulate_events`, `solve_bruteforce`, `solve_dp`, `t_q_star`, `subgradient`, `gathered_fraction`, `flowshop_formula`, `solve_flowshop`, baselines |
| `benchmarks/g3_ring/g3_dp.cpp`, `g3_fast.py` | C++17 kernel (k in {2,3}, V/F, primary + lexicographic) and its ctypes wrapper; single-threaded; built on first use into `build/` |
| `benchmarks/g3_ring/run_bench.py` | all experiments; `--sections abcfgmde`, `--quick`, `--tables` (prints the tables of section 6) |
| `benchmarks/g3_ring/results.json` | raw numbers |

Reproduce: `python3 run_bench.py` (about 85 s single-threaded on this box; environment default of 2 threads on a shared 8-core x 2-SMT Xeon 8488C (14-CPU quota) with
other coordinators, so every timing below is indicative only).

**Arithmetic.** Chunk bytes are always the prefix-sum difference `S[e]-S[b]` (integers), and
`gamma`, `omega`, the two recurrences and the reduced DP state are evaluated with one fixed operation
order in `evaluate`, `solve_bruteforce`, `solve_dp` and the C++ kernel (`-ffp-contract=off`, no
fast-math). `max` is exact, so the four implementations return **bit-identical** makespans. Half of the
random instances and all realistic-scale instances use dyadic parameters, for which binary64 is exact
(no rounding at all), so ties there are true ties.

---------------------------------------------------------------------------------------------------
## 1. Status of the claims

| claim | status | where |
|---|---|---|
| R1 earliest start is optimal for a fixed partition; makespan monotone in inserted idle | **PROVED** for FIFO wire (P1); 3,000 simulator trials, 0 violations. **False if the wire may send out of order** (explicit instance, section 4) | P1, 3b |
| R2 exact optimisation over partitions | **PROVED** exact Pareto DP (P2). k=2: front size is 1, O(T w^2) time. k=3: exact, front size only measured (<= 69 at T <= 1353). 6,000 instances vs brute force: max abs diff 0.0 | P2, 3a |
| t_q* = critical-path slack of the barrier node | **PROVED** (P3); bit-exact vs brute force; **ill-conditioned in floating point** (section 4) | P3, 3a |
| (ii) no-arena makespan = two-machine flow-shop critical-path formula | **PROVED** (P4), and the partition problem is solvable in **O(T)** (not O(T^2 K)) | P4, 3f |
| R4 "k=2 always enough" | **REFUTED** in the discrete model (smallest instance T=3, P5). Gain is a granularity effect: exactly 0 on fluid-resolvable homogeneous instances, <= 0.12% at realistic scale. Sufficient conditions for k=2 proved (P5) | P5, 3c, 3d |
| R5 subgradient from the critical path | **PROVED** for the fixed-partition max-plus form (P6); FD check on 18,398 partials. C_max is **not** max-plus in s_j globally in variant V (jump example) | P6, 3g |
| (iii) optimal chunk sizes unimodal, homogeneous shards | **PROVED** for k = infinity (P7). **REFUTED** for variant V with a binding byte cap (T=5 instance). Observed (not proved) for variant F and uncapped V: 1,522/1,522 | P7, 3m |

---------------------------------------------------------------------------------------------------
## 2. Proofs

Notation: theta = t_q + tau; chunk i = (c_{i-1}, c_i]; W_j := 0, G_j := 0 for j <= 0.

**P1 (R1).** *Fix the partition. Among schedules with sequential in-order gathering, FIFO wire and
reservation of B_i at the start of chunk i, the spec recurrence gives, for every i, the minimum
possible G_i and W_i. Completion times are non-decreasing in every inserted idle time.*
Let G'_i, W'_i be the completion times of any feasible schedule and sigma_i the admission instant of
chunk i. (a) Wire: W'_i >= max(G'_i, W'_{i-1}, theta) + omega_i, so W' is non-decreasing in i.
(b) At sigma_i every chunk j < i has started (sequential gatherer), so the alive set is
{j < i : W'_j > sigma_i} u {i}, a contiguous suffix {j0..i} because W' is monotone. Admission requires
this suffix to satisfy the count and byte tests; the tests are closed under shrinking the suffix, and
l(i) is by definition the smallest admissible suffix start, hence j0 >= l(i), i.e.
W'_{l(i)-1} <= sigma_i. With sigma_i >= G'_{i-1}: G'_i >= max(G'_{i-1}, W'_{l(i)-1}) + gamma_i.
(c) The right-hand sides are isotone (max, +), so induction on i gives G'_i >= G_i, W'_i >= W_i.
(d) The recurrence itself is feasible (at sigma_i = max(G_{i-1}, W_{l(i)-1}) the alive set is inside
{l(i)..i}) and attains equality. With delays d inserted after eligibility the schedule satisfies the
same recurrence with gamma_i + d^g_i and omega_i + d^w_i, an isotone max-plus system, hence
monotonicity. The argument uses FIFO only in (a)-(b). []

**P2 (R2: reduced state, exact Pareto DP).** Let E^(d)_i := max(G_i, W_{i-d}), d = 1..k-1, and
d* := i+1-l(i+1) in {0..k-1} (number of older chunks co-alive with chunk i+1 at its start). Then
  (1) W_i = max(E^(1)_i, theta) + omega_i;
  (2) G_{i+1} = E^(d*)_i + gamma_{i+1} if d* >= 1, and W_i + gamma_{i+1} if d* = 0 (W_i >= G_i);
  (3) E^(1)_{i+1} = max(G_{i+1}, W_i), and for d >= 2
      E^(d)_{i+1} = max(G_{i+1}, W_{i+1-d}) = max(G_{i+1}, G_i, W_{i-(d-1)}) = max(G_{i+1}, E^(d-1)_i),
      using G_{i+1} >= G_i;
  (4) C_max = max(E^(1)_K, theta) + omega_K.
d* and all gamma, omega depend only on the boundaries of the last k chunks. So for a fixed discrete
state (start boundaries of the last k-1 chunks, end e) the future makespan is an isotone function of
the vector (E^(1..k-1)); a tuple that is component-wise >= another one with the same discrete state can
never lead to a strictly better completion, and discarding it is exact. For **k = 2 the vector is a
single scalar**, every front has exactly one element, and the DP is a plain min-DP over states (b, e):
at most T*w states and w transitions each, **O(T w^2) time, O(T w) memory** (w = largest number of
consecutive shards with total <= M; w <= T, so O(T^3)/O(T^2) in the worst case). For k = 3 the kernel
uses state (b, e) with tuples (a, P, A) = (start of chunk i-1, E^(2), E^(1)) and dominance
"a larger, P smaller, A smaller" (a larger makes the three-chunk test S[e']-S[a] <= M easier and
P <= A); tuples for which no third chunk can ever be co-alive are canonicalised to (irrelevant, A, A).
No polynomial bound on the k = 3 front size is proved; if all times are multiples of a quantum q and
bounded by C_ub the front per state has at most w*(C_ub/q + 1) points (pseudo-polynomial). []

**P3 (barrier decomposition, t_q*).** For a fixed partition every G_i, W_i is a longest path from the
two sources "origin" (time 0) and "barrier" (time theta). By induction over the recurrence, using
max(max(a, theta+d), max(a', theta+d')) = max(max(a,a'), theta+max(d,d')) and
max(a, theta+d) + c = max(a+c, theta+d+c), every node equals max(a_node, theta + d_node), where a is
the recurrence without barrier and d the same recurrence started from -infinity with the barrier
contributing 0 ("d-recurrence"): dG_i = max(dG_{i-1}, dW_{l(i)-1}) + gamma_i,
dW_i = max(dG_i, dW_{i-1}, 0) + omega_i. Hence
  **C_max(pi, theta) = max(C0(pi), theta + D(pi))**, D(pi) = dW_K = longest barrier-to-sink path.
Consequences: (i) C_max is non-decreasing in t_q, so t_q = 0 is primary-optimal;
(ii) for C* = min_pi C_max(pi, tau), the pair (pi, t_q) keeps the makespan at C* iff C0(pi) <= C* and
t_q <= C* - tau - D(pi); such pi are exactly the partitions optimal at t_q = 0, so
  **t_q* = C* - tau - min{ D(pi) : C_max(pi; t_q=0) = C* }**  (slack of the barrier node, maximised
over optimal partitions); (iii) (E, dE) evolves by an isotone map (P2 applied to both recurrences), so
the Pareto DP on the doubled tuple returns the lexicographic optimum exactly, for any tie tolerance.
(iv) No send starts before t_q + tau >= t_q, so every chunk started by t_q is still alive and the
bytes gathered by t_q are <= M: **phi* <= M / S_tot** in both variants. []

**P4 ((ii): no arena constraint).** With l(i) = 1 for all i, G_i = Gamma_i := sum_{m<=i} gamma_m and
W_i = max(Gamma_i, W_{i-1}, theta) + omega_i. Unrolling the max:
W_K = max_i [ max(Gamma_i, theta) + sum_{m>=i} omega_m ], and theta + sum_{m>=i} omega_m is largest at
i = 1, so **C_max = max( theta + sum_i omega_i , max_i [ Gamma_i + sum_{m>=i} omega_m ] )**.
*Partition problem in O(T).* Gamma depends only on the end position e
(Gamma[e] = alpha_g e + beta_g S[e]), so the state is the scalar W[e] and, with
c_e = max(Gamma[e], theta),
  W[e] = min_{b<e, S[e]-S[b]<=cap} max(c_e, W[b]) + alpha_w + beta_w (S[e]-S[b])     (exact by P2).
Lemma: W[b] <= W[b+1] (delete the last shard from an optimal partition of the prefix b+1; all times
are isotone in gamma, omega). Hence {b : W[b] <= c_e} is a prefix [0, b0(e)] and b0 is non-decreasing
in e (c_e is). On that prefix the objective c_e + alpha_w + beta_w(S[e]-S[b]) is minimised by the
largest admissible b, i.e. b0(e). Beyond it the objective is alpha_w + beta_w S[e] + H[b] with
H[b] = W[b] - beta_w S[b], to be minimised over a window whose two ends (max(b0(e)+1, lo(e)) and e-1)
only move right: a monotone deque gives amortised O(1) per e. Total **O(T)** after prefix sums,
independent of K (measured 5.0 deque operations per shard). With cap = M this value is a lower bound
for every k and both variants (dropping arena arcs can only shorten longest paths). []

**P5 (R4).** (a) Variant V: l_3(i) <= l_2(i) and W is non-decreasing, so every partition is at least
as fast under k=3: C*_3 <= C*_2. (b) T <= 2: at most two chunks, l(.) identical, C*_3 = C*_2.
(c) **Strict gain, smallest instance (T = 3):** sizes (2, 1, 2), alpha_g = alpha_w = tau = 0,
beta_g = beta_w = 1, M = 6. k=3 (V, and F with slots of 2): partition 2|1|2 gives G = (2,3,5),
W = (4,5,7): **C* = 7**. k=2 (V, and F with slots of 3): 2|1|2 gives G_3 = max(G_2, W_1) + 2 = 6,
W = (4,5,8); {2,1}|2 gives W = (6,8); 2|{1,2} gives W = (4,8); {2,1,2} gives 10 (V only): **C* = 8**.
Smallest by total size: sizes (1,1,2), beta_g = beta_w = 2, alpha_w = 1: 14 vs 13. Homogeneous:
T = 4 unit shards, alpha_g = 1, beta_g = 1, alpha_w = 1, beta_w = 2, M = 4: 14 vs 13.
(d) **Sufficient conditions for C*_2 = C*_k for all k >= 2 (variant V):**
 S1. no three consecutive shards fit in M (then l_3 = l_2 for every partition);
 S2. C*_2 equals the flow-shop bound of P4 with cap M (an O(T) certificate);
 S3. the flow-shop-optimal partition satisfies tau <= gamma_1, B_i + B_{i+1} <= M and
     omega_i <= gamma_{i+1} for all i. Proof: by induction W_i <= G_{i+1}: W_1 = G_1 + omega_1 <=
     G_1 + gamma_2 = G_2 (the pair fits and W_0 <= G_1), and if W_{i-1} <= G_i then
     W_i = G_i + omega_i <= G_i + gamma_{i+1} = max(G_i, W_{i-1}) + gamma_{i+1} = G_{i+1}. So under
     k=2 the gatherer never waits for the arena, the schedule equals the no-arena schedule, and
     C*_2 = lower bound. This is the "gather-dominated" regime (each chunk is sent faster than the
     next one is gathered). []
(e) Variant F: neither k dominates (slots shrink to M/3): the instance in (c) favours k=3; any
wire-bound instance with alpha_w > 0 and chunks at the slot cap favours k=2; and k=3 is infeasible as
soon as one shard exceeds M/3.

**P6 (R5).** For a fixed partition and fixed l(.), C_max is the maximum over source-to-sink paths of
(source value) + sum of gamma_i over the path's G nodes + sum of omega_i over its W nodes; each term is
affine in (alpha_g, beta_g, alpha_w, beta_w, tau, t_q, s), so C_max is convex piecewise linear and the
coefficient vector of any critical path is a subgradient (the gradient where the path is unique):
d/d alpha_g = sum n_i (G nodes), d/d beta_g = sum B_i (G nodes), d/d alpha_w = #W nodes,
d/d beta_w = sum B_i (W nodes), d/d tau = d/d t_q = [source is the barrier],
d/d s_j = beta_g [chunk(j) is a G node] + beta_w [chunk(j) is a W node]. l(.) does not depend on
(alpha, beta, tau, t_q), so in these the statement is global. In s it is only local in variant V:
l(.) changes when a co-alive sum crosses M and C_max jumps (sizes (2,2,1), one shard per chunk, k=2,
M=4, unit rates: C_max = 7, but 9 for s_2 = 2 + 1e-9). For the optimal value C* = min over partitions
(piecewise linear, not convex): wherever C* and the optimal partition's makespan f_pi are both
differentiable, grad C* = grad f_pi, because f_pi >= C* with equality at the point. []

**P7 ((iii), homogeneous shards).** *k = infinity (with or without a per-chunk cap): for every multiset
of chunk sizes the makespan is minimised by placing the sizes <= n* in non-decreasing order followed by
the sizes > n* in non-increasing order, n* = alpha_w / (g - w) if g > w and n* = infinity otherwise
(g = alpha_g + beta_g s, w = beta_w s per shard). So a unimodal optimal partition always exists, and
it is non-decreasing when g <= w.* Proof: by P4 the makespan is max(theta + sum omega, max_j P_j),
P_j = g N_j + (K-j+1) alpha_w + w (N - N_{j-1}), N_j = shards in chunks 1..j. Swapping adjacent chunks
(x, y) at positions i, i+1 changes only N_i, hence only P_i and P_{i+1}; the barrier term is invariant.
If x > y: P'_i < P_i and P'_{i+1} - P_i = (g - w) y - alpha_w, so the swap does not increase the
maximum when (g - w) y <= alpha_w, i.e. y <= n*. If x < y: P'_{i+1} < P_{i+1} and
P'_i - P_{i+1} = alpha_w - (g - w) x, so the swap is harmless when x > n*. Each harmless swap removes
one inversion with respect to the target order, so bubble sort terminates in it. n* s is exactly the
fluid fixed point B* = alpha_w / (b_g - beta_w) of R3. []
*With an arena the statement is false:* T = 5 unit shards, k = 2, variant V, M = 3, alpha_g = 0,
beta_g = 1, alpha_w = beta_w = 1.5, tau = 0: the **unique** optimum is (2, 1, 2) with C* = 14
(G = (2, 3, 8.5), W = (6.5, 9.5, 14)); the best unimodal partitions, (1,1,1,2), (1,1,2,1) and
(1,2,1,1), cost 14.5 (then (1,2,2): 15; (2,3), (3,2), (2,1,1,1): 15.5). Cause: the pair test B_{i-1} + B_i <= M with odd M is filled exactly by
alternating sizes, which no unimodal sequence can do.

---------------------------------------------------------------------------------------------------
## 3. Measurements (all from `results.json`)

**(a) Agreement.** 1,500 base instances x k in {2,3} x {V,F} = **6,000 instances**, T uniform in
2..14; sizes uniform / Pareto(1.1) heavy-tailed / homogeneous / bimodal; rho in {0.25..4} on both sides
of 1 (and = 1); alpha_g, alpha_w zero and non-zero; tau zero and large; M tight (1-3 x max shard),
medium, loose (>= S_tot); 50% dyadic data, 50% generic floats; 568 distinct regime cells.
Solvers compared: brute force (all 2^(T-1) partitions), Python Pareto DP (primary and lexicographic),
C++ kernel (primary; lexicographic with bound pruning).
* 4,873 feasible, 1,127 infeasible in all solvers (shard > M/k in variant F).
* **max |C*_DP - C*_BF| = 0.0** (Python and C++), **max |D_min diff| = 0.0, max |t_q* diff| = 0.0**;
  every returned partition re-evaluates to (C*, D_min). **Mismatches: none.**
* 548 instances also cross-checked against the naive enumerator that calls `evaluate()` per bitmask.
* 4,873/4,873: the brute-force partition evaluated at t_q* keeps C*; a barrier 1e-6 C* later is
  strictly worse (brute force, T <= 11). phi* of both DPs inside the brute-force range: 4,836/4,836.
* Tie-tolerant variant (tol = 1e-12): the three solvers still agree bitwise on 4,873/4,873.
* Front sizes (Python DP): primary k=2: always 1; k=3 V: max 3; k=3 F: max 4. Lexicographic: max 10
  (k=2 V), 9 (k=2 F), 10 (k=3 V), 22 (k=3 F).

**(b) R1.** 3,000 random (instance, partition, k, variant, t_q) trials, T <= 12, event simulator that
never evaluates l(i): simulator vs recurrence max relative difference 3.7e-16; on the 1,523 dyadic
trials the G and W vectors are bit-identical. Random inserted idle (per shard and per chunk): C_max
decreased in **0** trials, increased in 2,787, unchanged in 213; no node completed earlier (0); enlarging
all delays never decreased any completion time (3,000 pairs, 0 violations); arena constraints violated
by the simulator: 0.

**(c) R4.** Tables in section 6. Variant V: k=3 strictly better in 137/1,500 = 9.1% of the
brute-forced instances (mean gain when it wins 1.75%, max 6.94%) and in 695/2,500 = 27.8% of the
larger sample (T in 15..60, C++ DP; mean 0.83%, max 6.06%); never worse (0). Least frequent when the
pipeline is wire-bound with alpha_w > 0 and M tight (1.4% / 4.5%), most frequent at rho = 1,
alpha_w = 0 (up to 74%). The absolute gain is not bounded by one shard: up to 3.0 x the gather time
and 5.25 x the wire time of the largest shard. Variant F: among instances feasible for both, k=3
better in 104 and k=2 better in 214 of 828 (T <= 14; max gains 16.7% and 39.8%), 486 vs 505 of 1,752
(T in 15..60); k=3 infeasible while k=2 is feasible in 217 and 277 instances.
Certificates on the 2,500-instance sample: S1 applied 164 times, S3 237 times, both with 0 violations;
S2 (k=2 meets the flow-shop bound, so k=2 is optimal for every k) held in 1,188 = 47.5%; k=3 below the
bound: 0. T <= 2: 368 exhaustive small cases, 0 differences.
*Fluid refinement* (homogeneous shards, S fixed, T = 12..384, exact dyadic arithmetic): gather-bound
(rho = 0.5): gain exactly 0 and k=2 equals the flow-shop bound for every T. Wire-bound (rho = 2):
V gain exactly 0 for every T; variant F with k=3 is up to 15% worse when alpha_w > 0. rho = 1 with
alpha_w > 0: V gain 2.9%, 2.5%, 1.3%, 1.3%, 0 for T = 12..192 (M = S), i.e. at most 1.5 shard gather
times, and exactly 0 once the shard size divides the ideal chunk increment alpha_w / beta. So in these
families the k=3 advantage is a shard-granularity effect that disappears in the fluid limit (observed,
not proved).

**(d) Realistic scale.** S_tot in {40, 64, 85} GiB; log-normal shards (mean 64 MiB, sigma 0.5;
T = 633 / 1,032 / 1,353) and a heavy profile with 1.2% shards of 1-2 GiB (T = 539 / 858 / 1,041);
M = 2 GiB; gather-bound: 0.8 GiB/s gather, 2 GiB/s wire (rho = 0.4); wire-bound: 4 GiB/s gather,
1 GiB/s wire (rho = 4); alpha_g = 2^-9 s, tau = 2^-4 s, alpha_w in {2^-10, 2^-5, 2^-1} s
(0.98 ms, 31 ms, 500 ms). 36 instances x 4 configurations, **all solved exactly**: the DP is not too
slow at T ~ 1000 (k=2: 10-66 ms for primary + lexicographic; k=3 V worst case 3.5 s; total kernel
time 23.5 s). Full table in section 6. Headlines:
* k=2 V equals the flow-shop lower bound **exactly** in 6 of the 9 gather-bound log-normal rows
  (certified optimal for every k) and is within 0.016% in the other 3. Wire-bound and heavy rows:
  0.05%-20% above that bound (the bound ignores the alive-byte cap and is loose there).
* **k=3 vs k=2, variant V: identical optimum in 28/36 rows, gain <= 0.12% in the other 8.**
* Variant F: k=2 is within 0.9% of variant V; k=3 is up to 19.4% worse (wire-bound, alpha_w = 0.5 s);
  **both infeasible on the heavy profile** (shards > M/2).
* Baselines, excess over the exact k=2 V optimum: fixed chunk M/2 (k=2): +0.05..1.0% log-normal,
  +2.7..11.7% heavy. Fixed chunk M/3 (k=3): +0.18..19.5% and +2.1..15.7%. One shard per chunk:
  +1.6..561% (k=2), -0.003..561% (k=3).
* t_q* and phi*: gather-bound 0.08-2.19 s, phi* 0.07-4.2% (bounded by M/S_tot = 2.4-5%, P3(iv));
  wire-bound 0-0.32 s, phi* <= 2.5%, and 0 whenever the barrier path is critical.
* Chunk sizes (64 GiB, log-normal). Gather-bound, max-t_q tie-break: two large chunks that fill the
  arena before the barrier (e.g. 363, 1440 MiB), then geometric decay with ratio close to rho
  (575, 257, 167, 105) down to 1-2 shards (median 63 MiB at alpha_w = 1 ms, 98 MiB at 31 ms) or to
  about B* (median 706 MiB at alpha_w = 0.5 s; fluid B* = 655 MiB). The primary optimum is massively
  degenerate (the plain tie-break returns 928 chunks starting 55, 93, 52 MiB with the same C*).
  Wire-bound: a small first chunk (200-245 MiB), then alternating pairs that fill M
  (670/1375 MiB at alpha_w = 1 ms, about 1000/1000 at 31 ms, 1099/731/1314/671 at 0.5 s),
  K = 65-67 against 2 S_tot / M = 64.
* Independent check of t_q*: bisection on the barrier using only the primary kernel, 12 cases:
  max difference 6.5e-14 s.

**(e) Complexity / workspace** (C++ kernel, stationary log-normal profile, w about 31 shards). Table in
section 6. k=2 V: 1,000 transitions and 1.9 kB per shard, 0.23 s at T = 32,768; k=2 F: 245 transitions
per shard. k=3 V primary: 1,000 transitions per shard gather-bound (front <= 4), 16,700 per shard
wire-bound (front 58, 49 kB per shard: 1.6 GB and 8.1 s at T = 32,768). Front sizes do not grow with
T (56-58 from T = 1,024 to 32,768). All primary rows are measured; the two k=3 V wire-bound
lexicographic rows at T = 16,384 and 32,768 are modelled (linear in T) and labelled.
Small-T guard: T = 1 is the single chunk, C = max(gamma_1, theta) + omega_1. For every T >= 2 the DP needs no more transitions than brute force has
nodes (equal for T <= 3; 469 vs 16,383 at T = 14) and the Python DP is faster than the Python brute
force from T = 2 (12 vs 37 us), so no brute-force regime exists. Zero regression at T = 1,024: the DP is
exact, so its makespan is <= every baseline by construction, in 6 ms (k=2 V).

**(f) Flow shop.** Formula vs recurrence (k = T+1, M = infinity) on 2,000 random partitions: max
relative difference 3.8e-16, exact on 1,021/1,021 dyadic. O(T) deque optimiser and the O(T^2)
recurrence vs brute force, 2,000 instances (985 with a per-chunk cap): max relative difference 3.4e-16,
exact on 1,021/1,021 dyadic.

**(g) R5.** 1,500 random (instance, partition) points, 18,398 partial derivatives: 18,182 at
differentiable points, max |central FD - subgradient| = 6.9e-7 (h = 1e-6); 216 at kinks, where the
returned value lies inside [left, right derivative] in 216/216. Envelope property of the optimal
value: 1,315 generic partials, max relative error 1.1e-7.

**(m) Monotonicity, homogeneous shards**, 3,000 instances, T in 3..13, all optimal partitions
enumerated. Instances with no unimodal optimal partition: k=2 V with byte cap 18/245, k=3 V with byte
cap 29/260; **0** in every other cell: k=2 V uncapped 0/243, k=3 V uncapped 0/261, k=2 F 0/492,
k=3 F 0/526, k = infinity 0/973 (proved, P7). The stronger "every optimal partition is unimodal" is
false because of ties: it holds in only 633 of the 973 k = infinity instances.

---------------------------------------------------------------------------------------------------
## 4. Things in the spec that are wrong or underspecified

1. **FIFO wire is an unstated assumption of the recurrence and of R1.** l(i) and
   W_i = max(G_i, W_{i-1}, .) + omega_i assume chunks are sent in gather order. The reservation rule
   and l(i) are then correct (P1; simulator agreement in 3,000/3,000 trials). If the wire may pick any
   gathered chunk, FIFO is not optimal: in 4 of 400 small instances a non-FIFO order beats the best
   FIFO schedule over all partitions. Example: sizes (2,1,1,1), one shard per chunk, k = 3, M = 3,
   alpha_g = 0.625, beta_g = 1, alpha_w = 0, beta_w = 0.5, tau = 5: FIFO optimum 9.75; sending chunk 2
   before chunk 1 gives 9.25 (the small send frees enough bytes to admit chunk 3 half a unit earlier).
2. **t_q* is ill-conditioned under floating point.** It depends on the exact tie set of the primary
   objective. Makespans that are equal in exact arithmetic (gather-bound: every partition without
   gatherer idle and with the same last chunk) differ by ulps in binary64, so "bitwise optimal" is a
   random subset. With tol = 1e-12 instead of bitwise ties, t_q* changed by more than 1e-9 C* in 66 of
   2,319 non-dyadic instances (by up to 0.48 C*); in a development run at realistic scale with
   non-dyadic parameters (40 GiB, gather-bound, alpha_w = 1 ms, k = 2) the bitwise value was 1.83 s
   against 2.15 s from bisection. All solvers therefore take a `tol` argument, and the
   realistic-scale runs use dyadic parameters (exact arithmetic).
3. **phi*** needs a sub-shard convention. I use completed shards plus linear progress of the in-flight
   shard (alpha_g paid up-front). With that convention phi* was the same for all lexicographically
   optimal partitions in 1,500/1,500 instances of a development check (473 of them had several).
4. **Variant F has no rule for a shard larger than M/k**; it is infeasible for the heavy profile.
5. **R5:** C_max is not a max-plus function of s_j globally in variant V (P6, jump example); it is in
   (alpha, beta, tau, t_q).
6. The max-t_q secondary objective deliberately front-loads large chunks; phi* <= M / S_tot always.
7. "O(T^2 K)" for the no-arena problem is not tight: O(T), no dependence on K (P4).

---------------------------------------------------------------------------------------------------
## 5. Not done / limits

* No polynomial bound for the k = 3 front size (measured only).
* The k=3 V kernel keeps every tuple for back-tracking (49 kB per shard in the worst measured regime);
  a windowed forward pass with compact parent pointers would cut this several-fold; not implemented.
* The fluid-limit statement for R4 and unimodality for variant F / uncapped V are observations.
* Kernel is single-threaded; no OpenMP numbers are claimed.
* Development cross-checks outside `results.json` (`scratch/coord-4/g3-ring-dp/t*.py`): C++ vs Python
  DP on 3,000 instances with T <= 16 and 120 with T in 20..40, 0 mismatches; P7's sorted arrangement
  vs all permutations of 1,500 random chunk-size multisets (K <= 6), 0 failures.

---------------------------------------------------------------------------------------------------
## 6. Tables (generated by `python3 run_bench.py --tables`)

**R4 -- brute-forced instances of section a (T <= 14)**

| regime | n | V: k=3 strictly better | V: mean / max rel. gain | F: both feasible | F: k=3 better | F: k=2 better | F: max gain k=3 / k=2 | F: k=3 infeasible, k=2 feasible |
|---|---|---|---|---|---|---|---|---|
| all | 1500 | 137 (9.1%) | 1.75% / 6.94% | 828 | 104 | 214 | 16.7% / 39.8% | 217 |
| rho_lt1 / aw_zero / M_tight | 79 | 7 (8.9%) | 0.72% / 2.79% | 22 | 6 | 2 | 14.3% / 2.1% | 19 |
| rho_lt1 / aw_zero / M_medium | 71 | 15 (21.1%) | 2.09% / 6.94% | 38 | 13 | 3 | 13.7% / 4.8% | 12 |
| rho_lt1 / aw_zero / M_loose | 60 | 5 (8.3%) | 1.39% / 3.41% | 48 | 6 | 0 | 16.7% / 0.0% | 6 |
| rho_lt1 / aw_pos / M_tight | 152 | 9 (5.9%) | 1.47% / 5.18% | 40 | 6 | 14 | 6.3% / 28.1% | 41 |
| rho_lt1 / aw_pos / M_medium | 147 | 13 (8.8%) | 1.42% / 5.53% | 77 | 10 | 22 | 11.1% / 27.1% | 20 |
| rho_lt1 / aw_pos / M_loose | 132 | 18 (13.6%) | 0.92% / 3.33% | 106 | 15 | 16 | 3.3% / 27.6% | 9 |
| rho_eq1 / aw_zero / M_tight | 23 | 4 (17.4%) | 2.49% / 4.17% | 6 | 3 | 0 | 4.1% / 0.0% | 4 |
| rho_eq1 / aw_zero / M_medium | 33 | 10 (30.3%) | 2.10% / 6.25% | 20 | 7 | 1 | 6.2% / 0.0% | 3 |
| rho_eq1 / aw_zero / M_loose | 23 | 5 (21.7%) | 3.07% / 5.26% | 20 | 6 | 0 | 5.3% / 0.0% | 2 |
| rho_eq1 / aw_pos / M_tight | 37 | 1 (2.7%) | 3.09% / 3.09% | 10 | 1 | 3 | 1.4% / 17.6% | 7 |
| rho_eq1 / aw_pos / M_medium | 46 | 5 (10.9%) | 1.32% / 4.55% | 25 | 1 | 16 | 0.3% / 38.1% | 6 |
| rho_eq1 / aw_pos / M_loose | 47 | 10 (21.3%) | 1.83% / 3.36% | 43 | 7 | 12 | 3.2% / 30.2% | 1 |
| rho_gt1 / aw_zero / M_tight | 61 | 3 (4.9%) | 1.89% / 5.32% | 13 | 2 | 1 | 5.3% / 0.0% | 12 |
| rho_gt1 / aw_zero / M_medium | 65 | 4 (6.2%) | 3.32% / 5.40% | 40 | 3 | 1 | 4.5% / 0.0% | 1 |
| rho_gt1 / aw_zero / M_loose | 79 | 14 (17.7%) | 2.38% / 6.77% | 66 | 12 | 0 | 6.1% / 0.0% | 6 |
| rho_gt1 / aw_pos / M_tight | 138 | 2 (1.4%) | 0.66% / 1.26% | 37 | 0 | 23 | 0.0% / 33.6% | 34 |
| rho_gt1 / aw_pos / M_medium | 151 | 5 (3.3%) | 2.04% / 4.17% | 97 | 1 | 65 | 4.2% / 39.8% | 12 |
| rho_gt1 / aw_pos / M_loose | 156 | 7 (4.5%) | 1.37% / 2.96% | 120 | 5 | 35 | 3.0% / 31.2% | 22 |
| tau_zero | 755 | 72 (9.5%) | 1.77% / 6.77% | 409 | 47 | 89 | 6.1% / 39.8% | 114 |
| tau_large | 745 | 65 (8.7%) | 1.72% / 6.94% | 419 | 57 | 125 | 16.7% / 39.7% | 103 |
| profile_uniform | 388 | 42 (10.8%) | 2.08% / 6.77% | 201 | 30 | 54 | 13.7% / 39.8% | 65 |
| profile_heavy | 381 | 40 (10.5%) | 0.93% / 5.26% | 178 | 26 | 46 | 14.3% / 39.7% | 53 |
| profile_homog | 388 | 20 (5.2%) | 3.41% / 6.94% | 256 | 22 | 50 | 16.7% / 38.1% | 60 |
| profile_bimodal | 343 | 35 (10.2%) | 1.32% / 4.90% | 193 | 26 | 64 | 8.9% / 33.6% | 39 |

**R4 -- C++ DP, T in [15,60], n_base=2500**

| regime | n | V: k=3 strictly better | V: mean / max rel. gain | F: both feasible | F: k=3 better | F: k=2 better | F: max gain k=3 / k=2 | F: k=3 infeasible, k=2 feasible |
|---|---|---|---|---|---|---|---|---|
| all | 2500 | 695 (27.8%) | 0.83% / 6.06% | 1752 | 486 | 505 | 5.9% / 33.0% | 277 |
| rho_lt1 / aw_zero / M_tight | 139 | 42 (30.2%) | 0.52% / 4.08% | 37 | 16 | 5 | 4.0% / 0.6% | 36 |
| rho_lt1 / aw_zero / M_medium | 151 | 63 (41.7%) | 1.10% / 5.97% | 135 | 53 | 8 | 5.7% / 6.6% | 9 |
| rho_lt1 / aw_zero / M_loose | 111 | 45 (40.5%) | 0.33% / 3.29% | 108 | 44 | 2 | 3.4% / 5.0% | 0 |
| rho_lt1 / aw_pos / M_tight | 217 | 48 (22.1%) | 0.49% / 2.18% | 52 | 17 | 15 | 5.8% / 19.1% | 50 |
| rho_lt1 / aw_pos / M_medium | 223 | 94 (42.2%) | 0.88% / 4.74% | 192 | 58 | 57 | 5.1% / 25.2% | 10 |
| rho_lt1 / aw_pos / M_loose | 235 | 72 (30.6%) | 0.54% / 5.55% | 226 | 72 | 22 | 5.5% / 9.8% | 6 |
| rho_eq1 / aw_zero / M_tight | 43 | 16 (37.2%) | 1.52% / 4.81% | 14 | 8 | 0 | 4.8% / 0.0% | 10 |
| rho_eq1 / aw_zero / M_medium | 35 | 26 (74.3%) | 2.37% / 6.06% | 29 | 24 | 0 | 5.9% / 0.0% | 1 |
| rho_eq1 / aw_zero / M_loose | 38 | 24 (63.2%) | 1.64% / 5.78% | 36 | 23 | 0 | 5.8% / 0.0% | 1 |
| rho_eq1 / aw_pos / M_tight | 72 | 12 (16.7%) | 1.11% / 3.44% | 18 | 2 | 9 | 2.1% / 22.8% | 18 |
| rho_eq1 / aw_pos / M_medium | 85 | 30 (35.3%) | 1.39% / 4.26% | 79 | 22 | 46 | 4.3% / 26.7% | 3 |
| rho_eq1 / aw_pos / M_loose | 91 | 36 (39.6%) | 1.08% / 2.81% | 86 | 34 | 23 | 2.8% / 6.6% | 4 |
| rho_gt1 / aw_zero / M_tight | 124 | 33 (26.6%) | 0.56% / 2.62% | 35 | 9 | 3 | 2.6% / 0.0% | 34 |
| rho_gt1 / aw_zero / M_medium | 133 | 40 (30.1%) | 0.45% / 4.69% | 120 | 31 | 4 | 4.7% / 0.0% | 6 |
| rho_gt1 / aw_zero / M_loose | 130 | 30 (23.1%) | 0.40% / 3.71% | 125 | 29 | 1 | 3.7% / 0.0% | 4 |
| rho_gt1 / aw_pos / M_tight | 221 | 10 (4.5%) | 0.43% / 1.46% | 51 | 1 | 38 | 0.0% / 26.9% | 62 |
| rho_gt1 / aw_pos / M_medium | 220 | 34 (15.5%) | 0.72% / 2.68% | 191 | 10 | 175 | 2.7% / 33.0% | 14 |
| rho_gt1 / aw_pos / M_loose | 232 | 40 (17.2%) | 0.74% / 3.77% | 218 | 33 | 97 | 3.8% / 15.2% | 9 |
| tau_zero | 1235 | 371 (30.0%) | 0.81% / 5.86% | 864 | 257 | 196 | 5.9% / 30.2% | 134 |
| tau_large | 1265 | 324 (25.6%) | 0.85% / 6.06% | 888 | 229 | 309 | 5.8% / 33.0% | 143 |
| profile_uniform | 647 | 235 (36.3%) | 0.86% / 5.86% | 486 | 161 | 155 | 5.9% / 30.2% | 68 |
| profile_heavy | 633 | 165 (26.1%) | 0.62% / 4.34% | 348 | 81 | 84 | 4.0% / 20.0% | 110 |
| profile_homog | 608 | 105 (17.3%) | 0.99% / 6.06% | 450 | 92 | 123 | 5.8% / 25.0% | 53 |
| profile_bimodal | 612 | 190 (31.0%) | 0.89% / 5.78% | 468 | 152 | 143 | 5.8% / 33.0% | 46 |

**Fluid refinement (homogeneous shards, S fixed, exact dyadic data): relative gain of k=3 over k=2**

| regime | alpha_w/(beta_w S) | M | T=12 | T=24 | T=48 | T=96 | T=192 | T=384 |
|---|---|---|---|---|---|---|---|---|
| gather-bound rho=0.5: V gain | 0 | M=S/6 | 0.00% | 0.00% | 0.00% | 0.00% | 0.00% | 0.00% |
| gather-bound rho=0.5: V gain / shard gather time | 0 | M=S/6 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 |
| gather-bound rho=0.5: F gain | 0 | M=S/6 | n/a | 0.00% | 0.00% | 0.00% | 0.00% | 0.00% |
| gather-bound rho=0.5: k=2 V gap to flow-shop LB | 0 | M=S/6 | 0.00% | 0.00% | 0.00% | 0.00% | 0.00% | 0.00% |
| gather-bound rho=0.5: V gain | 0 | M=S | 0.00% | 0.00% | 0.00% | 0.00% | 0.00% | - |
| gather-bound rho=0.5: V gain / shard gather time | 0 | M=S | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | - |
| gather-bound rho=0.5: F gain | 0 | M=S | 0.00% | 0.00% | 0.00% | 0.00% | 0.00% | - |
| gather-bound rho=0.5: k=2 V gap to flow-shop LB | 0 | M=S | 0.00% | 0.00% | 0.00% | 0.00% | 0.00% | - |
| gather-bound rho=0.5: V gain | 0.01562 | M=S/6 | 0.00% | 0.00% | 0.00% | 0.00% | 0.00% | 0.00% |
| gather-bound rho=0.5: V gain / shard gather time | 0.01562 | M=S/6 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 |
| gather-bound rho=0.5: F gain | 0.01562 | M=S/6 | n/a | 0.00% | 0.00% | 0.00% | 0.00% | 0.00% |
| gather-bound rho=0.5: k=2 V gap to flow-shop LB | 0.01562 | M=S/6 | 0.00% | 0.00% | 0.00% | 0.00% | 0.00% | 0.00% |
| gather-bound rho=0.5: V gain | 0.01562 | M=S | 0.00% | 0.00% | 0.00% | 0.00% | 0.00% | - |
| gather-bound rho=0.5: V gain / shard gather time | 0.01562 | M=S | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | - |
| gather-bound rho=0.5: F gain | 0.01562 | M=S | 0.00% | 0.00% | 0.00% | 0.00% | 0.00% | - |
| gather-bound rho=0.5: k=2 V gap to flow-shop LB | 0.01562 | M=S | 0.00% | 0.00% | 0.00% | 0.00% | 0.00% | - |
| wire-bound rho=2: V gain | 0 | M=S/6 | 0.00% | 0.00% | 0.00% | 0.00% | 0.00% | 0.00% |
| wire-bound rho=2: V gain / shard gather time | 0 | M=S/6 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 |
| wire-bound rho=2: F gain | 0 | M=S/6 | n/a | 0.00% | 0.00% | 0.00% | 0.00% | 0.00% |
| wire-bound rho=2: k=2 V gap to flow-shop LB | 0 | M=S/6 | 0.00% | 0.00% | 0.00% | 0.00% | 0.00% | 0.00% |
| wire-bound rho=2: V gain | 0 | M=S | 0.00% | 0.00% | 0.00% | 0.00% | 0.00% | - |
| wire-bound rho=2: V gain / shard gather time | 0 | M=S | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | - |
| wire-bound rho=2: F gain | 0 | M=S | 0.00% | 0.00% | 0.00% | 0.00% | 0.00% | - |
| wire-bound rho=2: k=2 V gap to flow-shop LB | 0 | M=S | 0.00% | 0.00% | 0.00% | 0.00% | 0.00% | - |
| wire-bound rho=2: V gain | 0.01562 | M=S/6 | 0.00% | 0.00% | 0.00% | 0.00% | 0.00% | 0.00% |
| wire-bound rho=2: V gain / shard gather time | 0.01562 | M=S/6 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 |
| wire-bound rho=2: F gain | 0.01562 | M=S/6 | n/a | -14.04% | -15.02% | -8.58% | -8.58% | -7.63% |
| wire-bound rho=2: k=2 V gap to flow-shop LB | 0.01562 | M=S/6 | 6.79% | 7.80% | 6.88% | 6.91% | 6.91% | 6.92% |
| wire-bound rho=2: V gain | 0.01562 | M=S | 0.00% | 0.00% | 0.00% | 0.00% | 0.00% | - |
| wire-bound rho=2: V gain / shard gather time | 0.01562 | M=S | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | - |
| wire-bound rho=2: F gain | 0.01562 | M=S | -1.42% | 0.00% | -0.96% | -0.96% | -0.96% | - |
| wire-bound rho=2: k=2 V gap to flow-shop LB | 0.01562 | M=S | 0.00% | 0.00% | 0.00% | 0.00% | 0.00% | - |
| rho=1: V gain | 0 | M=S/6 | 0.00% | 0.00% | 0.00% | 0.00% | 0.00% | 0.00% |
| rho=1: V gain / shard gather time | 0 | M=S/6 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 |
| rho=1: F gain | 0 | M=S/6 | n/a | 0.00% | 0.00% | 0.00% | 0.00% | 0.00% |
| rho=1: k=2 V gap to flow-shop LB | 0 | M=S/6 | 0.00% | 0.00% | 0.00% | 0.00% | 0.00% | 0.00% |
| rho=1: V gain | 0 | M=S | 0.00% | 0.00% | 0.00% | 0.00% | 0.00% | - |
| rho=1: V gain / shard gather time | 0 | M=S | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | - |
| rho=1: F gain | 0 | M=S | 0.00% | 0.00% | 0.00% | 0.00% | 0.00% | - |
| rho=1: k=2 V gap to flow-shop LB | 0 | M=S | 0.00% | 0.00% | 0.00% | 0.00% | 0.00% | - |
| rho=1: V gain | 0.01562 | M=S/6 | 0.00% | 1.23% | 0.41% | 0.00% | 0.00% | 0.00% |
| rho=1: V gain / shard gather time | 0.01562 | M=S/6 | 0.00 | 0.38 | 0.25 | 0.00 | 0.00 | 0.00 |
| rho=1: F gain | 0.01562 | M=S/6 | n/a | -11.48% | -12.45% | -7.53% | -7.56% | -6.74% |
| rho=1: k=2 V gap to flow-shop LB | 0.01562 | M=S/6 | 3.83% | 5.63% | 5.24% | 4.82% | 4.39% | 4.40% |
| rho=1: V gain | 0.01562 | M=S | 2.89% | 2.53% | 1.29% | 1.30% | 0.00% | - |
| rho=1: V gain / shard gather time | 0.01562 | M=S | 0.44 | 0.75 | 0.75 | 1.50 | 0.00 | - |
| rho=1: F gain | 0.01562 | M=S | 2.89% | 2.53% | 1.29% | 1.30% | 0.00% | - |
| rho=1: k=2 V gap to flow-shop LB | 0.01562 | M=S | 2.98% | 2.60% | 1.31% | 1.32% | 0.00% | - |

**Realistic scale (M = 2 GiB), exact optimum, variant V unless stated; times in seconds**

| S GiB | profile | T | regime | alpha_w | C* k=2 | K | t_q* | phi* | gap to flow-shop LB | k=3 V gain | C* k=2 F | C* k=3 F | fixed M/2 (k=2) | fixed M/3 (k=3) | 1 shard/chunk k=2 | 1 shard/chunk k=3 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 40 | lognormal | 633 | gather-bound | 0.0009766 | 51.2475 | 534 | 2.138 | 0.0417 | 0.000% | 0.0000% | +0.00% | +0.00% | +0.87% | +0.35% | +1.7% | +0.0% |
| 40 | lognormal | 633 | gather-bound | 0.03125 | 51.3080 | 363 | 2.108 | 0.0411 | 0.016% | 0.0164% | +0.00% | -0.02% | +0.81% | +0.29% | +10.3% | +0.7% |
| 40 | lognormal | 633 | gather-bound | 0.5 | 52.0766 | 56 | 1.534 | 0.0299 | 0.000% | 0.0000% | +0.00% | +0.96% | +0.23% | +1.42% | +546.3% | +546.3% |
| 40 | lognormal | 633 | wire-bound | 0.0009766 | 40.1045 | 43 | 0.000 | 0.0000 | 0.049% | 0.0000% | +0.00% | +0.05% | +0.54% | +0.32% | +1.9% | +1.5% |
| 40 | lognormal | 633 | wire-bound | 0.03125 | 41.3750 | 42 | 0.000 | 0.0000 | 1.534% | 0.0000% | +0.08% | +1.68% | +0.53% | +1.92% | +44.6% | +44.6% |
| 40 | lognormal | 633 | wire-bound | 0.5 | 60.6834 | 40 | 0.278 | 0.0245 | 19.715% | 0.0000% | +0.83% | +18.76% | +0.99% | +18.93% | +487.6% | +487.6% |
| 40 | heavy | 539 | gather-bound | 0.0009766 | 52.7808 | 455 | 0.866 | 0.0169 | 3.267% | 0.0000% | infeasible | infeasible | +6.15% | +2.11% | +5.1% | +3.1% |
| 40 | heavy | 539 | gather-bound | 0.03125 | 52.9377 | 309 | 0.836 | 0.0163 | 3.501% | 0.0000% | infeasible | infeasible | +6.41% | +2.21% | +12.1% | +3.7% |
| 40 | heavy | 539 | gather-bound | 0.5 | 57.1316 | 56 | 0.135 | 0.0026 | 10.113% | 0.0287% | infeasible | infeasible | +7.59% | +4.07% | +420.3% | +416.6% |
| 40 | heavy | 539 | wire-bound | 0.0009766 | 40.6701 | 46 | 0.000 | 0.0000 | 1.460% | 0.0000% | infeasible | infeasible | +4.86% | +2.12% | +4.4% | +3.6% |
| 40 | heavy | 539 | wire-bound | 0.03125 | 41.9971 | 46 | 0.000 | 0.0000 | 2.981% | 0.0000% | infeasible | infeasible | +4.50% | +3.07% | +39.2% | +38.6% |
| 40 | heavy | 539 | wire-bound | 0.5 | 61.2693 | 39 | 0.140 | 0.0126 | 19.761% | 0.0000% | infeasible | infeasible | +3.00% | +15.71% | +406.1% | +406.1% |
| 64 | lognormal | 1032 | gather-bound | 0.0009766 | 82.0474 | 896 | 2.019 | 0.0245 | 0.000% | 0.0000% | +0.00% | +0.00% | +0.41% | +0.28% | +1.6% | +0.0% |
| 64 | lognormal | 1032 | gather-bound | 0.03125 | 82.0871 | 618 | 1.987 | 0.0242 | 0.000% | 0.0000% | +0.00% | +0.00% | +0.40% | +0.31% | +10.0% | +0.6% |
| 64 | lognormal | 1032 | gather-bound | 0.5 | 82.8588 | 91 | 1.392 | 0.0169 | 0.000% | 0.0000% | +0.00% | +1.59% | +0.05% | +1.66% | +561.4% | +561.4% |
| 64 | lognormal | 1032 | wire-bound | 0.0009766 | 64.1279 | 67 | 0.000 | 0.0000 | 0.049% | 0.0000% | +0.00% | +0.06% | +0.31% | +0.21% | +1.8% | +1.5% |
| 64 | lognormal | 1032 | wire-bound | 0.03125 | 66.1302 | 66 | 0.005 | 0.0002 | 1.535% | 0.0000% | +0.09% | +1.76% | +0.34% | +1.89% | +45.6% | +45.6% |
| 64 | lognormal | 1032 | wire-bound | 0.5 | 96.8053 | 65 | 0.243 | 0.0132 | 19.801% | 0.0000% | +0.89% | +19.39% | +0.99% | +19.48% | +499.2% | +499.2% |
| 64 | heavy | 858 | gather-bound | 0.0009766 | 84.2166 | 693 | 2.186 | 0.0266 | 3.050% | 0.0000% | infeasible | infeasible | +6.32% | +2.88% | +4.7% | +3.0% |
| 64 | heavy | 858 | gather-bound | 0.03125 | 84.3983 | 472 | 2.155 | 0.0262 | 3.234% | 0.0000% | infeasible | infeasible | +6.63% | +3.05% | +11.4% | +3.5% |
| 64 | heavy | 858 | gather-bound | 0.5 | 90.2280 | 86 | 1.466 | 0.0179 | 9.318% | 0.0147% | infeasible | infeasible | +8.58% | +5.80% | +422.9% | +418.8% |
| 64 | heavy | 858 | wire-bound | 0.0009766 | 65.1606 | 74 | 0.000 | 0.0000 | 1.655% | 0.0000% | infeasible | infeasible | +4.61% | +2.47% | +3.8% | +2.9% |
| 64 | heavy | 858 | wire-bound | 0.03125 | 67.2540 | 73 | 0.006 | 0.0002 | 3.112% | 0.0000% | infeasible | infeasible | +4.24% | +3.42% | +38.6% | +37.6% |
| 64 | heavy | 858 | wire-bound | 0.5 | 98.3157 | 65 | 0.320 | 0.0177 | 19.452% | 0.0000% | infeasible | infeasible | +2.67% | +15.70% | +401.5% | +401.5% |
| 85 | lognormal | 1353 | gather-bound | 0.0009766 | 108.9256 | 1176 | 2.130 | 0.0195 | 0.012% | 0.0117% | +0.00% | -0.01% | +0.26% | +0.26% | +1.8% | -0.0% |
| 85 | lognormal | 1353 | gather-bound | 0.03125 | 108.9558 | 798 | 2.100 | 0.0192 | 0.000% | 0.0000% | +0.00% | +0.00% | +0.26% | +0.26% | +10.1% | +0.6% |
| 85 | lognormal | 1353 | gather-bound | 0.5 | 109.7380 | 120 | 1.529 | 0.0140 | 0.006% | 0.0000% | +0.00% | +1.11% | +0.10% | +1.40% | +555.3% | +555.3% |
| 85 | lognormal | 1353 | wire-bound | 0.0009766 | 85.1484 | 88 | 0.000 | 0.0000 | 0.049% | 0.0000% | +0.00% | +0.06% | +0.25% | +0.18% | +1.9% | +1.5% |
| 85 | lognormal | 1353 | wire-bound | 0.03125 | 87.8125 | 88 | 0.000 | 0.0000 | 1.554% | 0.0000% | +0.04% | +1.71% | +0.27% | +1.83% | +45.0% | +45.0% |
| 85 | lognormal | 1353 | wire-bound | 0.5 | 128.6803 | 87 | 0.000 | 0.0000 | 19.994% | 0.0000% | +0.69% | +18.95% | +0.85% | +19.03% | +491.8% | +491.8% |
| 85 | heavy | 1041 | gather-bound | 0.0009766 | 112.5494 | 831 | 0.654 | 0.0060 | 3.927% | 0.0010% | infeasible | infeasible | +9.61% | +5.88% | +6.2% | +4.0% |
| 85 | heavy | 1041 | gather-bound | 0.03125 | 112.9269 | 576 | 0.550 | 0.0050 | 4.231% | 0.0000% | infeasible | infeasible | +9.94% | +6.09% | +12.4% | +4.6% |
| 85 | heavy | 1041 | gather-bound | 0.5 | 123.2774 | 115 | 0.081 | 0.0007 | 12.893% | 0.1195% | infeasible | infeasible | +11.70% | +7.77% | +372.9% | +366.4% |
| 85 | heavy | 1041 | wire-bound | 0.0009766 | 86.4541 | 99 | 0.000 | 0.0000 | 1.580% | 0.0136% | infeasible | infeasible | +7.38% | +4.20% | +5.3% | +3.9% |
| 85 | heavy | 1041 | wire-bound | 0.03125 | 89.2448 | 99 | 0.000 | 0.0000 | 3.099% | 0.0194% | infeasible | infeasible | +6.84% | +4.91% | +36.6% | +35.0% |
| 85 | heavy | 1041 | wire-bound | 0.5 | 130.2746 | 85 | 0.130 | 0.0054 | 19.900% | 0.0000% | infeasible | infeasible | +3.97% | +14.82% | +364.8% | +364.8% |

**Chunk-size sequences (MiB) of the exact optimum, S = 64 GiB** (lex = max-t_q tie-break, prim = first optimum found)

| profile | regime | alpha_w | k | tie-break | K | first 6 | median | last 3 | max front prim/lex | kernel s |
|---|---|---|---|---|---|---|---|---|---|---|
| lognormal | gather-bound | 0.0009766 | 2 | lex | 896 | 363 1440 575 256 167 105 | 63 | 27 75 7 | 1/5 | 0.02 |
| lognormal | gather-bound | 0.0009766 | 2 | prim | 928 | 55 93 52 46 20 48 | 63 | 27 75 7 | 1/5 | 0.02 |
| lognormal | gather-bound | 0.0009766 | 3 | lex | 996 | 55 527 1248 237 448 118 | 57 | 27 75 7 | 2/41 | 0.02 |
| lognormal | gather-bound | 0.0009766 | 3 | prim | 1031 | 55 93 52 46 20 48 | 56 | 27 75 7 | 2/41 | 0.02 |
| lognormal | gather-bound | 0.03125 | 2 | lex | 618 | 438 1392 594 308 174 127 | 98 | 52 55 82 | 1/5 | 0.02 |
| lognormal | gather-bound | 0.03125 | 2 | prim | 640 | 55 93 97 68 63 62 | 97 | 52 55 82 | 1/5 | 0.02 |
| lognormal | gather-bound | 0.03125 | 3 | lex | 928 | 148 722 961 338 466 211 | 62 | 29 27 82 | 3/55 | 0.02 |
| lognormal | gather-bound | 0.03125 | 3 | prim | 963 | 55 93 52 66 48 49 | 62 | 29 27 82 | 3/55 | 0.02 |
| lognormal | gather-bound | 0.5 | 2 | lex | 91 | 697 1133 902 998 800 770 | 706 | 701 714 658 | 1/8 | 0.01 |
| lognormal | gather-bound | 0.5 | 2 | prim | 93 | 376 570 678 754 707 730 | 706 | 701 714 658 | 1/8 | 0.01 |
| lognormal | gather-bound | 0.5 | 3 | lex | 97 | 507 686 637 686 714 585 | 675 | 634 714 658 | 16/108 | 0.19 |
| lognormal | gather-bound | 0.5 | 3 | prim | 100 | 55 452 592 622 657 656 | 668 | 634 714 658 | 16/108 | 0.19 |
| lognormal | wire-bound | 0.0009766 | 2 | lex | 67 | 200 670 1374 662 1346 679 | 898 | 1134 882 320 | 1/3 | 0.02 |
| lognormal | wire-bound | 0.0009766 | 2 | prim | 67 | 200 670 1374 662 1346 679 | 898 | 1134 882 320 | 1/3 | 0.02 |
| lognormal | wire-bound | 0.0009766 | 3 | lex | 67 | 200 670 1374 662 1346 679 | 898 | 1134 882 320 | 57/101 | 0.76 |
| lognormal | wire-bound | 0.0009766 | 3 | prim | 67 | 200 670 1374 662 1346 679 | 898 | 1134 882 320 | 57/101 | 0.76 |
| lognormal | wire-bound | 0.03125 | 2 | lex | 66 | 245 948 1080 957 1022 986 | 1003 | 657 1385 513 | 1/3 | 0.02 |
| lognormal | wire-bound | 0.03125 | 2 | prim | 66 | 245 948 1080 957 1022 986 | 1003 | 657 1385 513 | 1/3 | 0.02 |
| lognormal | wire-bound | 0.03125 | 3 | lex | 66 | 245 948 1080 957 1022 986 | 1003 | 657 1385 513 | 59/103 | 1.20 |
| lognormal | wire-bound | 0.03125 | 3 | prim | 66 | 245 948 1080 957 1022 986 | 1003 | 657 1385 513 | 59/103 | 1.20 |
| lognormal | wire-bound | 0.5 | 2 | lex | 65 | 1099 732 1314 671 1323 718 | 1099 | 1309 696 1202 | 1/8 | 0.05 |
| lognormal | wire-bound | 0.5 | 2 | prim | 65 | 1099 732 1314 671 1323 718 | 1099 | 1309 696 1202 | 1/8 | 0.05 |
| lognormal | wire-bound | 0.5 | 3 | lex | 65 | 1099 732 1314 671 1323 718 | 1099 | 1309 696 1202 | 67/285 | 2.74 |
| lognormal | wire-bound | 0.5 | 3 | prim | 65 | 1099 732 1314 671 1323 718 | 1099 | 1309 696 1202 | 67/285 | 2.74 |
| heavy | gather-bound | 0.0009766 | 2 | lex | 693 | 632 1410 618 291 114 54 | 64 | 38 33 97 | 1/11 | 0.01 |
| heavy | gather-bound | 0.0009766 | 2 | prim | 731 | 55 52 20 49 62 75 | 63 | 38 33 97 | 1/11 | 0.01 |
| heavy | gather-bound | 0.0009766 | 3 | lex | 774 | 239 548 1255 218 520 196 | 57 | 38 33 97 | 8/56 | 0.02 |
| heavy | gather-bound | 0.0009766 | 3 | prim | 815 | 55 52 20 49 62 75 | 56 | 38 33 97 | 8/56 | 0.02 |
| heavy | gather-bound | 0.03125 | 2 | lex | 472 | 632 1410 618 351 190 117 | 98 | 74 71 97 | 1/15 | 0.01 |
| heavy | gather-bound | 0.03125 | 2 | prim | 498 | 55 52 70 62 75 73 | 96 | 74 71 97 | 1/15 | 0.01 |
| heavy | gather-bound | 0.03125 | 3 | lex | 722 | 239 500 1303 218 520 285 | 62 | 38 33 97 | 8/60 | 0.02 |
| heavy | gather-bound | 0.03125 | 3 | prim | 763 | 55 52 20 49 62 75 | 60 | 38 33 97 | 8/60 | 0.02 |
| heavy | gather-bound | 0.5 | 2 | lex | 86 | 739 1169 873 970 868 798 | 722 | 632 754 688 | 1/11 | 0.03 |
| heavy | gather-bound | 0.5 | 2 | prim | 88 | 456 651 695 769 748 745 | 712 | 632 754 688 | 1/11 | 0.03 |
| heavy | gather-bound | 0.5 | 3 | lex | 97 | 869 1066 108 848 1044 129 | 678 | 499 754 688 | 19/117 | 0.20 |
| heavy | gather-bound | 0.5 | 3 | prim | 100 | 239 445 590 662 636 631 | 669 | 499 754 688 | 19/117 | 0.20 |
| heavy | wire-bound | 0.0009766 | 2 | lex | 74 | 176 611 1420 574 1437 572 | 611 | 639 1389 580 | 1/3 | 0.02 |
| heavy | wire-bound | 0.0009766 | 2 | prim | 74 | 176 611 1420 574 1437 572 | 611 | 639 1389 580 | 1/3 | 0.02 |
| heavy | wire-bound | 0.0009766 | 3 | lex | 77 | 176 611 1420 574 1437 572 | 584 | 639 1389 580 | 57/171 | 0.92 |
| heavy | wire-bound | 0.0009766 | 3 | prim | 77 | 176 611 1420 574 1437 572 | 584 | 639 1389 580 | 57/171 | 0.92 |
| heavy | wire-bound | 0.03125 | 2 | lex | 73 | 239 944 1078 941 1070 971 | 941 | 693 1335 580 | 1/4 | 0.02 |
| heavy | wire-bound | 0.03125 | 2 | prim | 73 | 239 944 1078 941 1070 971 | 941 | 693 1335 580 | 1/4 | 0.02 |
| heavy | wire-bound | 0.03125 | 3 | lex | 76 | 239 944 1078 941 1070 971 | 865 | 693 1335 580 | 59/118 | 0.67 |
| heavy | wire-bound | 0.03125 | 3 | prim | 76 | 239 944 1078 941 1070 971 | 865 | 693 1335 580 | 59/118 | 0.67 |
| heavy | wire-bound | 0.5 | 2 | lex | 65 | 1392 651 1353 669 1353 659 | 740 | 142 1869 740 | 1/8 | 0.04 |
| heavy | wire-bound | 0.5 | 2 | prim | 65 | 1392 651 1353 669 1353 659 | 740 | 142 1869 740 | 1/8 | 0.04 |
| heavy | wire-bound | 0.5 | 3 | lex | 65 | 1392 651 1353 669 1353 659 | 740 | 142 1869 740 | 69/371 | 2.36 |
| heavy | wire-bound | 0.5 | 3 | prim | 65 | 1392 651 1353 669 1353 659 | 740 | 142 1869 740 | 69/371 | 2.36 |

**DP kernel operation counts / workspace (lognormal 64 MiB shards, M = 2 GiB; `model` = linear extrapolation)**

| T | regime | config | objective | measured? | transitions | dominance cmps | tuples | workspace bytes | max front | seconds |
|---|---|---|---|---|---|---|---|---|---|---|
| 1024 | gather-bound | k=2 V | primary | measured | 9.33e+05 | 9.21e+05 | 3.1e+04 | 1.87e+06 | 1 | 0.006 |
| 1024 | gather-bound | k=2 V | lex | measured | 8.6e+05 | 2.87e+05 | 2.83e+04 | 1.87e+06 | 1 | 0.008 |
| 1024 | gather-bound | k=2 F | primary | measured | 2.32e+05 | 2.26e+05 | 1.54e+04 | 9.38e+05 | 1 | 0.002 |
| 1024 | gather-bound | k=2 F | lex | measured | 2.21e+05 | 1.63e+05 | 1.47e+04 | 9.38e+05 | 1 | 0.002 |
| 1024 | gather-bound | k=3 V | primary | measured | 9.36e+05 | 9.08e+05 | 3.11e+04 | 3.36e+06 | 4 | 0.008 |
| 1024 | gather-bound | k=3 V | lex | measured | 1.18e+06 | 1.18e+06 | 3.84e+04 | 3.36e+06 | 65 | 0.014 |
| 1024 | gather-bound | k=3 F | primary | measured | 1.01e+05 | 9.15e+04 | 1.02e+04 | 1.11e+06 | 2 | 0.001 |
| 1024 | gather-bound | k=3 F | lex | measured | 1.08e+05 | 1.08e+05 | 1.08e+04 | 1.11e+06 | 13 | 0.001 |
| 1024 | wire-bound | k=2 V | primary | measured | 9.33e+05 | 1.01e+06 | 3.1e+04 | 1.87e+06 | 1 | 0.006 |
| 1024 | wire-bound | k=2 V | lex | measured | 1.53e+06 | 2.02e+06 | 5.01e+04 | 3.36e+06 | 3 | 0.016 |
| 1024 | wire-bound | k=2 F | primary | measured | 2.32e+05 | 2.64e+05 | 1.54e+04 | 9.38e+05 | 1 | 0.002 |
| 1024 | wire-bound | k=2 F | lex | measured | 3.61e+05 | 6.01e+05 | 2.38e+04 | 1.68e+06 | 2 | 0.004 |
| 1024 | wire-bound | k=3 V | primary | measured | 1.62e+07 | 1.12e+08 | 5.4e+05 | 4.79e+07 | 56 | 0.249 |
| 1024 | wire-bound | k=3 V | lex | measured | 2.84e+07 | 3.44e+08 | 9.26e+05 | 4.79e+07 | 100 | 0.766 |
| 1024 | wire-bound | k=3 F | primary | measured | 1.01e+05 | 1.82e+05 | 1.02e+04 | 6.24e+05 | 2 | 0.001 |
| 1024 | wire-bound | k=3 F | lex | measured | 1.9e+05 | 6.57e+05 | 1.91e+04 | 1.11e+06 | 3 | 0.003 |
| 2048 | gather-bound | k=2 V | primary | measured | 1.97e+06 | 1.95e+06 | 6.36e+04 | 3.84e+06 | 1 | 0.014 |
| 2048 | gather-bound | k=2 V | lex | measured | 1.82e+06 | 5.97e+05 | 5.85e+04 | 3.84e+06 | 1 | 0.017 |
| 2048 | gather-bound | k=3 V | primary | measured | 1.98e+06 | 1.92e+06 | 6.38e+04 | 6.89e+06 | 4 | 0.015 |
| 2048 | gather-bound | k=3 V | lex | measured | 2.17e+06 | 1.65e+06 | 6.96e+04 | 6.89e+06 | 65 | 0.024 |
| 2048 | wire-bound | k=2 V | primary | measured | 1.97e+06 | 2.13e+06 | 6.36e+04 | 3.84e+06 | 1 | 0.013 |
| 2048 | wire-bound | k=2 V | lex | measured | 3.26e+06 | 4.35e+06 | 1.04e+05 | 6.89e+06 | 3 | 0.034 |
| 2048 | wire-bound | k=3 V | primary | measured | 3.45e+07 | 2.32e+08 | 1.11e+06 | 9.84e+07 | 57 | 0.548 |
| 2048 | wire-bound | k=3 V | lex | measured | 5.99e+07 | 7.04e+08 | 1.92e+06 | 9.84e+07 | 100 | 1.672 |
| 4096 | gather-bound | k=2 V | primary | measured | 4.1e+06 | 4.05e+06 | 1.3e+05 | 7.83e+06 | 1 | 0.026 |
| 4096 | gather-bound | k=2 V | lex | measured | 3.9e+06 | 1.37e+06 | 1.23e+05 | 7.83e+06 | 5 | 0.035 |
| 4096 | gather-bound | k=3 V | primary | measured | 4.12e+06 | 4e+06 | 1.3e+05 | 1.4e+07 | 4 | 0.032 |
| 4096 | gather-bound | k=3 V | lex | measured | 4.21e+06 | 2.65e+06 | 1.33e+05 | 1.4e+07 | 72 | 0.046 |
| 4096 | wire-bound | k=2 V | primary | measured | 4.1e+06 | 4.4e+06 | 1.3e+05 | 7.83e+06 | 1 | 0.034 |
| 4096 | wire-bound | k=2 V | lex | measured | 6.82e+06 | 9.11e+06 | 2.15e+05 | 1.4e+07 | 3 | 0.124 |
| 4096 | wire-bound | k=3 V | primary | measured | 7.04e+07 | 4.59e+08 | 2.22e+06 | 2.01e+08 | 58 | 1.221 |
| 4096 | wire-bound | k=3 V | lex | measured | 1.24e+08 | 1.42e+09 | 3.9e+06 | 2.01e+08 | 103 | 3.100 |
| 8192 | gather-bound | k=2 V | primary | measured | 8.26e+06 | 8.17e+06 | 2.6e+05 | 1.57e+07 | 1 | 0.053 |
| 8192 | gather-bound | k=2 V | lex | measured | 7.64e+06 | 2.47e+06 | 2.4e+05 | 1.57e+07 | 1 | 0.069 |
| 8192 | gather-bound | k=3 V | primary | measured | 8.3e+06 | 8.06e+06 | 2.61e+05 | 2.82e+07 | 4 | 0.065 |
| 8192 | gather-bound | k=3 V | lex | measured | 8.16e+06 | 4.5e+06 | 2.57e+05 | 1.57e+07 | 65 | 0.086 |
| 8192 | wire-bound | k=2 V | primary | measured | 8.26e+06 | 8.85e+06 | 2.6e+05 | 1.57e+07 | 1 | 0.054 |
| 8192 | wire-bound | k=2 V | lex | measured | 1.51e+07 | 2.07e+07 | 4.75e+05 | 2.82e+07 | 3 | 0.154 |
| 8192 | wire-bound | k=3 V | primary | measured | 1.4e+08 | 8.99e+08 | 4.41e+06 | 4.03e+08 | 58 | 2.160 |
| 8192 | wire-bound | k=3 V | lex | measured | 2.63e+08 | 3.09e+09 | 8.27e+06 | 4.03e+08 | 116 | 6.242 |
| 16384 | gather-bound | k=2 V | primary | measured | 1.64e+07 | 1.62e+07 | 5.19e+05 | 3.13e+07 | 1 | 0.106 |
| 16384 | gather-bound | k=2 V | lex | measured | 1.52e+07 | 4.9e+06 | 4.79e+05 | 3.13e+07 | 1 | 0.138 |
| 16384 | gather-bound | k=3 V | primary | measured | 1.65e+07 | 1.6e+07 | 5.21e+05 | 5.62e+07 | 4 | 0.138 |
| 16384 | gather-bound | k=3 V | lex | measured | 1.59e+07 | 8.18e+06 | 5.03e+05 | 3.13e+07 | 65 | 0.165 |
| 16384 | wire-bound | k=2 V | primary | measured | 1.64e+07 | 1.76e+07 | 5.19e+05 | 3.13e+07 | 1 | 0.121 |
| 16384 | wire-bound | k=2 V | lex | measured | 3.15e+07 | 4.36e+07 | 9.93e+05 | 5.62e+07 | 3 | 0.343 |
| 16384 | wire-bound | k=3 V | primary | measured | 2.75e+08 | 1.73e+09 | 8.69e+06 | 8.03e+08 | 58 | 4.138 |
| 16384 | wire-bound | k=3 V | lex | model | 5.26e+08 | 6.17e+09 | 1.65e+07 | 8.06e+08 | 116 | 12.485 |
| 32768 | gather-bound | k=2 V | primary | measured | 3.27e+07 | 3.24e+07 | 1.04e+06 | 6.25e+07 | 1 | 0.225 |
| 32768 | gather-bound | k=2 V | lex | measured | 3.11e+07 | 1.08e+07 | 9.85e+05 | 6.25e+07 | 5 | 0.302 |
| 32768 | gather-bound | k=2 F | primary | measured | 8.01e+06 | 7.84e+06 | 5.12e+05 | 3.11e+07 | 1 | 0.054 |
| 32768 | gather-bound | k=2 F | lex | measured | 7.88e+06 | 6.11e+06 | 5.04e+05 | 3.11e+07 | 5 | 0.086 |
| 32768 | gather-bound | k=3 V | primary | measured | 3.29e+07 | 3.19e+07 | 1.04e+06 | 1.12e+08 | 4 | 0.291 |
| 32768 | gather-bound | k=3 V | lex | measured | 3.18e+07 | 1.58e+07 | 1.01e+06 | 6.25e+07 | 74 | 0.347 |
| 32768 | gather-bound | k=3 F | primary | measured | 3.49e+06 | 3.16e+06 | 3.38e+05 | 3.69e+07 | 2 | 0.034 |
| 32768 | gather-bound | k=3 F | lex | measured | 3.49e+06 | 3.18e+06 | 3.39e+05 | 3.69e+07 | 13 | 0.044 |
| 32768 | wire-bound | k=2 V | primary | measured | 3.27e+07 | 3.5e+07 | 1.04e+06 | 6.25e+07 | 1 | 0.235 |
| 32768 | wire-bound | k=2 V | lex | measured | 6.41e+07 | 8.93e+07 | 2.03e+06 | 1.12e+08 | 3 | 0.703 |
| 32768 | wire-bound | k=2 F | primary | measured | 8.01e+06 | 8.74e+06 | 5.12e+05 | 3.11e+07 | 1 | 0.056 |
| 32768 | wire-bound | k=2 F | lex | measured | 8.28e+06 | 9.42e+06 | 5.29e+05 | 5.57e+07 | 2 | 0.096 |
| 32768 | wire-bound | k=3 V | primary | measured | 5.46e+08 | 3.41e+09 | 1.73e+07 | 1.6e+09 | 58 | 8.136 |
| 32768 | wire-bound | k=3 V | lex | model | 1.05e+09 | 1.23e+10 | 3.31e+07 | 1.61e+09 | 116 | 24.970 |
| 32768 | wire-bound | k=3 F | primary | measured | 3.48e+06 | 6.29e+06 | 3.38e+05 | 2.07e+07 | 2 | 0.037 |
| 32768 | wire-bound | k=3 F | lex | measured | 6.95e+06 | 2.52e+07 | 6.74e+05 | 3.69e+07 | 3 | 0.101 |

**Small-T guard: Python brute force vs Python DP (k=2, V, uncapped)**

| T | brute-force nodes | DP transitions | brute force us | DP us |
|---|---|---|---|---|
| 2 | 3 | 3 | 37 | 12 |
| 3 | 7 | 7 | 54 | 17 |
| 4 | 15 | 14 | 43 | 24 |
| 5 | 31 | 25 | 56 | 39 |
| 6 | 63 | 41 | 68 | 47 |
| 7 | 127 | 63 | 117 | 96 |
| 8 | 255 | 92 | 176 | 100 |
| 9 | 511 | 129 | 291 | 129 |
| 10 | 1023 | 175 | 489 | 186 |
| 11 | 2047 | 231 | 966 | 234 |
| 12 | 4095 | 298 | 1878 | 282 |
| 13 | 8191 | 377 | 3653 | 340 |
| 14 | 16383 | 469 | 7282 | 408 |
