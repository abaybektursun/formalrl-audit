# coord-4 (math-swarm-4-combinatorial-unification) — Wave-1 formal spec for G1 / G2 / G3

Single source of truth for definitions. Every subagent works from THESE definitions so that
implementations, fuzzers, proofs and benchmarks are mutually checkable. If you find a definition
ambiguous or wrong, say so in your report — do not silently change it.

Hardware reality (CORRECTED 01:05Z — the first version of this file wrongly said "2 CPU cores"):
Xeon Platinum 8488C, 1 socket, **8 physical cores x 2 SMT = 16 logical CPUs**, cgroup quota 14 CPUs
(`cpu.max` = 1400000/100000), 61 GB RAM, g++ 13.3 (-fopenmp works). `nproc` prints 2 only because the
environment sets OMP_NUM_THREADS = OPENBLAS_NUM_THREADS = MKL_NUM_THREADS = NUMEXPR_NUM_THREADS = 2
(`nproc --all` = 16). Those defaults are deliberate (many sessions share the box): leave them alone for
all Python/NumPy/BLAS work. The ONLY exception is the G2 parallel timing rows, which PROBLEMS.md asks
to be run on 16 threads: there the C++ driver sets the thread count explicitly, for seconds in total.
Label such rows "16 hardware threads = 8 cores + SMT, 14-CPU quota, shared box, env default of 2
overridden explicitly" — not "16-core scaling".
Python 3.12 with numpy/scipy/sympy/mpmath/numba/z3/cvxpy/hypothesis/pytest/networkx (no ortools/pulp).
Three other coordinators share the machine. Keep individual runs short; report timings honestly.

---------------------------------------------------------------------------------------------------
## G2 — Bit-exact Best-Fit-Decreasing (BFD) with integer weights in {1..C}

**Input.** Capacity C (1 <= C <= 32768 in benchmarks; theory allows any C), weights w[0..N-1], integers in {1..C}.

**Reference semantics (REF-BFD).** Process items in order sorted by (weight descending, original index
ascending). Bins are numbered 0,1,2,... in opening order; every bin has residual capacity res[b] (initially C).
Item of weight w goes to the bin minimising res[b] subject to res[b] >= w; ties broken by smallest b;
if no bin has res[b] >= w, open a new bin. Output: `bin[i]` for every ORIGINAL index i, and the bin count.
"Bit-exact" = the `bin[]` array is identical to REF-BFD.

**Claimed structure (to be implemented, fuzzed, attacked).** Let the distinct weights be
w_1 > w_2 > ... > w_D with multiplicities n_1..n_D ("runs"). Let bucket(r) = set of bins with residual r.

* **L1 (run-sweep lemma).** REF-BFD restricted to the run of weight w with n items equals the following
  *sweep*: enumerate bins with residual >= w in order (residual ascending, bin index ascending); each
  such bin with residual r receives the next q = floor(r/w) items of the run consecutively (items of a run
  are ordered by original index), ending with residual r mod w; if the run is exhausted inside a bin,
  that bin receives the remaining k < q items and ends with residual r - k*w (>= w). If bins are exhausted first,
  new bins are opened; each receives floor(C/w) items (the last one possibly fewer).
  (Reason: after placing one item into the best-fit bin b with residual r, if r-w >= w then bucket(r-w)
  was empty of bins with residual in [w, r) — r was the minimum residual >= w — so b is again the unique
  best fit.)
* **L2 (interval invariant).** At all times every bucket(r) is a disjoint union of *intervals* of
  consecutive bin indices [lo,hi), such that a sweep moves whole intervals: a fully consumed interval in
  bucket r moves to bucket r mod w; at most ONE interval per sweep is split (into <= 3 pieces: the fully
  filled prefix -> r mod w, one partially filled bin -> r - k*w, untouched suffix stays at r); new bins of
  a sweep form one interval at bucket C mod w plus at most one singleton. Hence <= 2 new intervals per sweep.
  Within a bucket, intervals must be visited in increasing `lo` (= bin-index order).
* **L3 (halving potential).** r mod w <= (r-1)/2 for 1 <= w <= r, i.e. (r mod w)+1 <= (r+1)/2. With
  Phi = sum over alive intervals of log2(res+1): every full interval visit decreases Phi by >= 1, each sweep
  injects <= 2*log2(C+1). Hence the number T of *records* (w, item-offset, lo, hi, q) is
  T <= min(N, 2*D*(ceil(log2(C+1)) + 1)), independent of N.
* **A1 (interval-sweep algorithm, "IS-BFD").** (i) stable counting sort of items by weight: O(N + C);
  (ii) sweep state machine over intervals producing the T records, with a successor structure over
  non-empty residual buckets: O(T log T + D) and independent of N; (iii) expansion: record
  (off, lo, hi, q) assigns sorted-position p in [off, off + (hi-lo)*q) to bin lo + floor((p-off)/q):
  O(N) scatter writes, embarrassingly parallel. Total O(N + C + T log T) = O(N + C log^2 C) worst case.
* **Compressed output.** The list of T records is an exact O(min(N, D log C))-size description of the
  whole BFD assignment; the bin COUNT needs only the weight histogram and O(T log T) time.
* **High-multiplicity corollary.** With input given as (weight, multiplicity) pairs and arbitrary C,
  replacing the bucket array by a balanced map gives O(D log C log D) time — polynomial in the compact encoding.

---------------------------------------------------------------------------------------------------
## G1 — Prefix-constrained multiple-choice knapsack for chain / periodic rematerialization ("PC-MCK")

**Chain.** Stages 1..N, executed forward 1,2,..,N then backward N,..,1. Stage i has operator class
kappa(i) in {1..K}. A periodic DAG with P-fold loop multiplicity is the unrolled chain
`prefix | (block of L stages) x P | suffix`; pass p of loop stage l is a distinct chain position with the
SAME class (shared parameters => identical cost parameters).

**Choice.** y_i in {R, Q, X} = {recompute, 8-bit quantized store, exact 16-bit store}.
Per stage (class-determined unless stated otherwise), for each choice y:
* m_i(y) >= 0 : persistent bytes held from the end of forward(i) until the end of backward(i).
  Default: m(R)=0 (or a small input checkpoint), m(Q)=s_i/2, m(X)=s_i.
* a_i(y) >= m_i(y)?? NOT assumed in general. a_i(y) = peak bytes attributable to stage i (including its own
  persistent bytes) while forward(i) or backward(i) is executing = max(fwd transient, bwd transient).
* t_i(y) >= 0 : wall-time penalty. Default t(R)=c_i, t(Q)=d_i (dequantisation, often 0), t(X)=0.
* e_i(y) >= 0 : squared-error contribution. Default e(Q)=eps_i^2, e(R)=e(X)=0.
* U_i : decision-independent bytes alive while stage i executes (parameters, gradient accumulators,
  non-recomputable boundary buffers accumulated so far). M_i := M_max - U_i.

**True peak constraint.** With P_{i-1}(y) := sum_{j<i} m_j(y_j):
    for all i:  P_{i-1}(y) + a_i(y_i) <= M_i            (memory)
                sum_i e_i(y_i) <= E_max                 (precision budget)
**Objective.** minimise sum_i t_i(y_i).

**Claims.**
* **T1 (timeline lemma).** The true peak over the whole forward+backward timeline equals
  max_i [U_i + P_{i-1}(y) + a_i(y_i)] (the same prefix sum is alive during forward(i) and backward(i)).
* **T2 (exact DP).** (a) Pareto-list DP over prefixes with state (P, E, cost): exact for arbitrary real data.
  (b) Integer data: table DP f[i][P][E]. (c) With K classes of sizes n_k the number of distinct
  (P,E,cost) triples per prefix is <= prod_k C(n_k+2,2): polynomial for fixed K.
* **T3 (monotone threshold structure).** Assume (H1) stages of one class share (m,a,t,e), (H2) M_i is
  non-increasing in i, (H3) "net transient" a(y) - m(y) is non-increasing in m(y) within each class.
  Then there is an optimal solution in which, inside every class, the persistent size m(y_i) is
  non-decreasing in position i (R...R Q...Q X...X). Proof by pairwise exchange of the choices of two
  same-class stages j<j' with m(y_j) > m(y_j').
* **T4 (corollaries).** Search space = two thresholds per class; periodic loops store the LAST passes;
  homogeneous 2-choice chain has a closed form. Greedy-by-density and "drop (H3)" are expected to FAIL
  (candidates for kills/).
* **T5 (precision budget).** 16-bit exact store = (1,8,7) format, 8-bit store = E4M3 (1 sign, 4 exp, 3 mantissa).
  Under unbiased stochastic rounding the per-stage errors are independent and zero-mean, so first-order
  cotangent error variances ADD: this is what justifies the additive budget sum eps_i^2 <= E_max.

---------------------------------------------------------------------------------------------------
## G3 — k-slot arena ring scheduling for gather -> wire pipelines

**Data.** Shards 1..T in FIXED order, sizes s_j > 0. Gather time of shard j: g_j = alpha_g + beta_g*s_j.
Wire time of a chunk of B bytes: omega(B) = alpha_w + beta_w*B. Barrier: wire may not start before
t_q + tau, where t_q >= 0 is the instant the consumer quiescence barrier is initiated (tau = tau_pause).
Gathering is NOT blocked by the barrier. Arena: at most k chunks alive and at most M bytes alive.

**Decision.** A partition of 1..T into K contiguous chunks I_1..I_K (sizes B_i = sum of s_j, each B_i <= M),
plus t_q, plus k in {2,3}. A chunk is *alive* from the start of gathering its first shard until its wire
send completes; the full size B_i is reserved at the start.
*Variant V (variable ring, default):* alive chunks must satisfy count <= k and sum of sizes <= M.
*Variant F (fixed slots):* every B_i <= M/k and count <= k.

**Exact schedule recurrence (earliest-start, for a fixed partition).** Let gamma_i = alpha_g*|I_i| + beta_g*B_i,
omega_i = alpha_w + beta_w*B_i, W_0 = 0, G_0 = 0, and
l(i) = smallest l <= i with i-l+1 <= k and sum_{m=l..i} B_m <= M (variant F: l(i) = max(1, i-k+1)).
    G_i = max(G_{i-1}, W_{l(i)-1}) + gamma_i          (gather completion of chunk i)
    W_i = max(G_i, W_{i-1}, t_q + tau) + omega_i      (wire completion of chunk i)
Makespan C_max = W_K. Consumer downtime Dn = W_K - t_q.
**Objective.** Primary: minimise C_max (t_q = 0 is always optimal for it). Secondary (lexicographic):
among makespan-optimal schedules maximise t_q (minimise downtime). The *optimal pre-quiescence gather
fraction* is phi* = (bytes gathered by time t_q*) / S_tot.

**Claims to establish / attack.**
* **R1.** For a fixed partition the earliest-start recurrence is makespan-optimal (no inserted idle helps).
* **R2.** Exact optimisation over partitions (Pareto DP over (G_i, W_i, W_{i-1}, ...) or bottleneck DP),
  validated against brute force over all 2^(T-1) partitions for small T.
* **R3 (fluid closed form).** Shards infinitesimal, alpha_g folded into an effective per-byte rate b_g.
  rho := beta_w / b_g. No-idle chunk recurrence B_{i+1} = (alpha_w + beta_w*B_i)/b_g (geometric with ratio rho).
  rho < 1: gather-bound, chunks converge to B* = alpha_w/(b_g - beta_w), C_max ~ b_g*S + omega(last chunk).
  rho > 1: wire-bound, geometric ramp-up until the cap, then steady state at the cap, then tail drain.
  Derive the exact optimal first chunk, ramp length, optimal K, optimal C_max, t_q*, phi*.
* **R4.** Is k=2 always makespan-optimal under a fixed byte cap M (variant V: k=3 superset of k=2;
  variant F: slots shrink to M/3)? Find the exact regime where k=3 strictly helps, or prove it never does.
* **R5 (sensitivity / "adjoint").** C_max is a max-plus (piecewise-linear convex) function of
  (alpha_g, beta_g, alpha_w, beta_w, tau, s_j); its subgradient is read off the critical path.

---------------------------------------------------------------------------------------------------
## Workspace rules for subagents
* Stay inside /workspace/claude-work. Scratch goes in `scratch/coord-4/<your-name>/` only.
* Do NOT edit REGISTRY.json, FRONTIER_QUEUE.md, PROBLEMS.md, CLAUDE.md, verify/float_formats.py, or any file
  owned by another coordinator. The coordinator registers results.
* Deliverable paths are given in your brief; do not write theorem docs unless asked.
* Report: what is PROVEN, what is only EMPIRICALLY observed (with sample sizes), what FAILED.
  A failed or disproved claim, reported precisely, is a good result. Never round a failure up to a pass.
