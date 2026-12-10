# coord-4 adversarial audit of the G1 / G2 / G3 claims (auditor: g-hunter)

Scope: claims L1-L3/A1 (G2), T1-T4 (G1), R1/R4 (G3) of `notes/coord-4/SPEC.md`.
All attacks used the auditor's own implementations written from the SPEC definitions
(`scratch/coord-4/g-hunter/`). The official `verify/g{1,2,3}_*_ref.py` files were opened only after
every attack below was finished, for one final differential run (last section).
"SURVIVED" means "not broken by the stated search"; it is weaker than a proof. Where a proof exists it is
stated separately. Total compute used: about 5.5 CPU-minutes.

## Verdict table

| item | claim | verdict |
|---|---|---|
| a | L1 run-sweep, L2 interval invariant, A1 output | SURVIVED (691,633 instances, three-way comparison) |
| b | L3 inequality | PROVEN (+ Z3 unsat, exhaustive r <= 5000) |
| b | L3 record bound T <= min(N, 2D(ceil(log2(C+1))+1)) | SURVIVED; shown tight up to a constant that tends to 1 |
| c | "float32 exact iff C/2^(e_min-7) < 2^24" | sufficiency TRUE (and slightly conservative); divergence instance exhibited (N = 65795) |
| d | four tempting shortcuts | all four BROKEN (kills G2-K1..K4) |
| e | T1 timeline lemma | SURVIVED under a >= m and phase-independent U; BROKEN as literally worded (kill G1-K8) |
| f | T3 monotone threshold structure | SURVIVED under H1-H3 (10,910 + 630 instances, full 3^N enumeration); each hypothesis individually necessary (kills G1-K1..K3) |
| g | four tempting shortcuts | all four BROKEN (kills G1-K4..K7) |
| h | R1 and the static l(i) recurrence | SURVIVED (6,000 instances, 18,000 inserted-idle schedules); the suspected discrepancy does not exist |
| i | R4 | variant V: k=3 strictly beats k=2 (kill G3-K1); variant F: neither k dominates (kill G3-K2) |

No main claim (L1, L2, L3, T3, R1) was broken. T1 is broken only outside two hypotheses that the SPEC
text leaves open (item e).

---------------------------------------------------------------------------------------------------
## G2

### a. L1 / L2 / IS-BFD — SURVIVED
Code: `g2_impl.py` (literal REF-BFD scanning all bins; bin-level sweep exactly as L1 is worded; interval
sweep with records and expansion), `g2_attack_a.py`.
Every instance checks: literal == L1 sweep == interval sweep on `bin[]`, bin count and per-bin residuals;
bucket invariants (disjoint, sorted, all bins covered once); T <= L3 bound.

* exhaustive: ALL weight multisets with C <= 12 and N <= 9 (646,633 instances, one random item
  permutation each to exercise the original-index mapping);
* random structured: 40,000 instances, N <= 300, C <= 200 (uniform, all > C/2, only {1, C}, few distinct
  weights with long runs, Pareto, power-of-two-like, near-divisor weights floor(C/d) and floor(C/d)+1,
  C in {1, 2, 3, primes, powers of two});
* Hypothesis: 5,000 examples (D <= 12 distinct weights, multiplicities <= 40, random permutation).

Stress events actually exercised (counted inside the sweep):
run ends exactly on a bin boundary at the end of an interval 535,872; on a bin boundary strictly inside an
interval 272,359; run ends inside an existing bin with r - k*w >= w 246,235; partially filled new bin
538,667; partially filled bin revisited by the next run 279,236; out-of-bin-order arrival into a bucket
322,770; untouched suffix of the split interval stays in its bucket 318,681; three-way split 2,996.
Net new intervals per sweep never exceeded 2 (`g2_extra.py`, 51,747 instances).

The within-bucket sort is NOT dead code for `bin[]`: C = 9, w = [6,4,4,2,1] gives [0,1,1,0,0] with the
sort and [0,1,1,0,1] without (kill G2-K1; N = 5 is minimal for every C, C = 9 minimal for N = 5).
It IS dead code for the bin count and the residual multiset (equal-residual bins are interchangeable;
checked on 43,747 exhaustive instances): a histogram-only bin-count routine may use plain appends.

### b. L3 — inequality PROVEN, record bound SURVIVED and essentially tight
Inequality. For 1 <= w <= r: r mod w <= w-1 and r mod w <= r-w (the quotient is >= 1), hence
r mod w <= ((w-1)+(r-w))/2 = (r-1)/2. Equality iff r is odd and w = (r+1)/2. Machine checks
(`g2_l3.py`): Z3 unsat over unbounded integers (nonlinear form and the linear relaxation) and over
BV16/BV32/BV64 with URem; exhaustive for all 12,502,500 pairs with r <= 5000.

Potential accounting (re-derived): T <= F + 2D where F = number of full-interval visits; each full visit
lowers Phi by >= 1; a sweep injects at most two intervals of potential <= log2(C+1) each. So
T <= 2D(log2(C+1) + 1). The bound was never violated (691,633 + 51,747 instances, hill-climbing).

How tight (`g2_tsearch.py`, `g2_extra.py`; hill-climbing / annealing over weight sets and multiplicities,
seeded by constructed families and by random starts, 5 s per start):

| C | best T/D | T/(D log2(C+1)) | T / (2D(ceil(log2(C+1))+1)) | instance |
|---|---|---|---|---|
| 64 | 6.91 | 1.147 | 0.432 | climb from random, D = 11, N = 10577 |
| 256 | 8.83 | 1.103 | 0.442 | climb, D = 12 or 18 |
| 1024 | 11.82 | 1.182 | 0.493 | climb from family 2, D = 39 |
| 4096 | 14.85 | 1.237 | 0.530 | climb from family 2, D = 127 |
| 32768 | 19.75 | 1.317 | 0.581 | climb from family 2, D = 200, N = 6107 |

Family 2 (explicit, closed form). W = floor(C/3). Creation runs (W+J, 3), (W+j, 4) for j = J-1..1: each
creation sweep leaves two bins with distinct residuals in the band [C-2W-2J, C-2W-2] (a q = 2 new bin and
the previous sweep's partial bin). Then a halving chain h = floor(hi/2)+1 (while h <= lo), multiplicity
2J-1: each chain weight visits all 2J-1 band intervals. Exactly
    T = 3J - 1 + (2J-1) L,  D = J + L,  L ~ log2(C / (12 J))
(verified for C = 2^10 ... 2^60). With a short in-band tail the ratio T / (2D(ceil(log2(C+1))+1)) is
0.30, 0.39, 0.48, 0.57, 0.71, 0.77, 0.86 at C = 2^10, 2^12, 2^15, 2^20, 2^30, 2^40, 2^60.

Opinion on the true growth rate. The worst case is Theta(D log C), and the constant 2 of the bound is
asymptotically attained (T/D -> 2 log2 C for J = polylog C). Specifically:
* T = O(D) is false, and so is T <= D log2(C+1) (C = 64, D = 11, T = 76 > 66.2; kill G2-K6).
* T = O(D log C / log D) is not supported: with J = log2 C the ratio T/(D log2 C / log2 D) is 4.07, 5.29,
  6.48 at C = 2^15, 2^30, 2^60 (slow growth, like log log C).
* The term T <= N is attained exactly by family 1 (C = 32768: T = N = 576).
* A refinement that is provable by the same potential argument, to be combined by min:
  T <= 2D(log2((C+1)/w_min) + 2), because an interval whose residual drops below the smallest weight is
  never visited again (use psi(r) = max(0, log2((r+1)/w_min)); each interval has at most one visit that
  lowers psi by less than 1). Held on 51,747 instances and under hill-climbing (max ratio 0.58). It gives
  T = O(D) when all weights are >= C/const.
* Records are the canonical no-merge ones. If consecutive records with equal q and adjacent bins are merged
  after the fact, the count drops (C = 32768 best instance: 3951 -> 2007) but stays Theta(D log C) on
  family 3 (interleaved q = 1 / q = 2 creation groups: 512 merged records for D = 71).
I did not find a proof of a bound of the form O(D log(C/D)); a digit-lattice construction (residuals with
base-3 digits in {1,2}) suggests it is false, but that was not simulated.

### c. Float trap — sufficiency TRUE, sharp threshold and minimal divergence identified
Code: `g2_float.py`. Setting: weights are (1,8,7) numbers (checked with `rn_1_8_7`), g := 2^(e_min-7),
capacity a binary32 number, residuals updated by binary32 subtraction, compared with exact rationals.

* (A) If C <= 2^24 g then every residual is a multiple of ulp(C) <= g bounded by C, hence representable;
  binary32 BFD equals exact BFD. The conjectured strict "<" is sufficient; "<=" also works, and so does
  C <= 2^24 g + w_min (the first subtraction already lands at or below 2^24 g). C need not be a multiple
  of g. 1,684 random instances, zero mismatches.
* First inexact residual: C = (2^24 + 130) g, w = 129 g gives fl = 2^24 g instead of (2^24 + 1) g.
* (B) An inexact residual alone does not change the assignment. Argument: a subtraction r - w is inexact
  only if r - w > 2^24 * 2^(e_w-7) > 2^16 w; the bin holding the first rounding error stays the best fit
  for every later (smaller) item until its exact or its float residual drops below the current weight,
  which needs more than 2^16 further items. Hence N <= 65536 is safe for any C. 3,028 random instances
  with C > 2^24 g and N <= 60: zero mismatches (weak evidence; the argument is the support).
* Explicit divergence (kill G2-K5): C = 2^24 + 256, weights 255 x 65793, 129, 128 (N = 65795, e_min = 7).
  Exact: 1 bin. binary32: 2 bins. N = ceil((2^24+1)/255) + 1. In exhaustively searched scaled-down
  formats the smallest diverging N matches the same formula ceil((2^pa+1)/(2^pw-1)) + 1:
  (pw, pa) = (2, 4): N = 7, C = 20, w = (3,3,3,3,3,3,2); (3, 5): N = 6, C = 40, w = (7,7,7,7,7,5).
  So 65795 is conjectured, not proven, to be the binary32 minimum.
* Reconciliation with the precision analyst (g-precision, message received after this audit): they report a
  proof of the sharper safe horizon N <= 65665 (I did not re-check it; my own argument gives 65536) and an
  all-255 failing instance with N = 65796, C = 2^24 + 764. I cross-verified that instance with my code (exact
  1 bin, binary32 2 bins; N = 65795 of the same family is still identical) and ran my N = 65795 instance
  through their `bfd()`: binary32 2 bins, exact 1 bin.
* Later update from g-precision: their proof now gives the sharp horizon N <= floor(2^24/255) + 1 = 65794
  (general: N <= floor(2^p/(2^s-1)) + 1 for s-bit weights, p-bit accumulator; statement C3, to appear in
  `notes/coord-4/g1_precision_budget.md` Part C). It reproduces both scaled-down exhaustive minima above
  (first failure at N = 7 and N = 6). I sanity-checked the key step (below 2^24 l the float residual falls
  by at most 255 l per item, l = lsb of the first rounded item) but did not audit the full proof. If it
  passes the gate, N = 65795 is the exact minimum and no range is left open.
* binary64: identical statements with 2^53; equal to exact on every instance tested, including the
  divergence instance. A divergence needs more than 2^45 items.
For the charter sizes (N <= 32768) binary32 BFD on (1,8,7) weights is therefore exact by (B), for any binary32-representable C.

### d. Tempting shortcuts — all BROKEN
| | false statement | minimal counterexample | kill |
|---|---|---|---|
| i | no sort needed within a bucket | C = 9, [6,4,4,2,1] | G2-K1 |
| ii | BFD = FFD assignment | C = 7, [5,3,3,1]: [0,1,1,1] vs [0,1,1,0] | G2-K2 |
| ii | BFD and FFD use equally many bins | C = 13, [9,5,5,3,2,2]: BFD 2, FFD 3; C = 16, [11,6,6,3,2,2,2]: BFD 3, FFD 2 | G2-K2 |
| iii | two runs swept in parallel, then merged | C = 10, weights 6,3,2: merged bin load 11 > 10 | G2-K3 |
| iv | bin count monotone in one weight | C = 27, [18,18,10,9,7,6,5,4,3]: 4 bins; 9 -> 10: 3 bins | G2-K4 |

Minimality: (i) proven minimal in N, exhaustive in C; (ii) assignment: N >= 4 forced, C = 7 minimal;
counts: first hits of the exhaustive search over N <= 9, C <= 16; (iv) no anomaly exists for N <= 9,
C <= 16 (exhaustive) — the instance is the smallest found by random search, not proven minimal.

---------------------------------------------------------------------------------------------------
## G1

### e. T1 — SURVIVED under two hypotheses the SPEC leaves open; BROKEN without them
Code: `g1_attack.py` (block-level timeline: decision-independent block U, per-stage working block,
persistent block alive from the end of forward(i) to the end of backward(i)).
With a_i >= m_i and the same U_i in forward(i) and backward(i): formula == simulator on 20,000 random
timelines (N <= 8).
Breaks (kill G1-K8):
1. a_i < m_i, which the SPEC says is "NOT assumed": m = (1, 5), a = (1, 3), U = 0: formula 4, true peak 6
   (turn-around between forward(N) and backward(N)). Fix: a_i >= m_i is automatic from the SPEC's own
   definition of a_i ("including its own persistent bytes"), so the "NOT assumed" remark should go; or add
   the term U_N + P_N.
2. U_i^fwd != U_i^bwd with U_i := max and a_i := max: N = 1, (U, footprint) = (10, 0) forward and (0, 10)
   backward: true 10, formula 20. The constraint is then only sufficient, so the DP optimum can be
   suboptimal for the true limit. Fix: A_i(y) := max(U_i^f + fwd_i(y), U_i^b + bwd_i(y)).
Modelling caveat (not a kill): with m(R) = 0, backward(i) under R needs the input of stage i. If that input
is the output of stage i-1 and y_{i-1} = R as well, the true recompute cost and transient depend on the
distance to the last stored stage, and the separable objective sum t_i(y_i) is not the true cost. The
model is exact only if each stage's input is available at backward(i) (e.g. m(R) = input checkpoint).

### f. T3 — SURVIVED; H1, H2, H3 each necessary
Code: `g1_attack.py`, `g1_attack2.py`, `g1_h2weak.py`. Full enumeration of all 3^N assignments; test =
"some optimal solution is monotone within every class".
* Under H1-H3: 10,910 feasible instances (1,500 for each N = 2..8, 300 at N = 9, 80 at N = 10, 30 at
  N = 11), K <= 3 classes, integer data in 0..6, non-increasing M; plus 630 from the first run.
  Memory binding in 8,327, precision budget binding in 1,702, t(Q) > 0 in 10,374, ties in m in 5,676.
  No violation. T3 survives with an active precision budget and with t(Q) > 0.
* I re-derived the exchange proof; it is correct. It uses H2 only for same-class pairs, so H2 can be
  weakened to "M_i non-increasing along the positions of each class". 4,080 instances with global H2
  violated but within-class monotone M: no violation.
* Dropping one hypothesis (all numbers are (m, a, t) per choice R, Q, X):
  - H3 only: N = 2, M = (4,4), R (0,0,2), Q (1,1,1), X (2,4,0): unique optimum (X, Q). Kill G1-K1.
  - H2 only: N = 3, M = (1,7,2), R (0,3,2), Q (1,1,1), X (2,2,0): only feasible assignment (Q, R, Q).
    N = 2 is possible only with a time-inverted choice: M = (1,4), R (0,2,1), Q (1,1,2), X (0,2,0):
    unique optimum (Q, X). Kill G1-K2.
  - H1 only: N = 2, M = (1,1), m = a = (0,1,1) for both stages, t = (5,0,0) and (1,0,0): optima (Q, R),
    (X, R); the monotone (R, X) costs 5. Kill G1-K3.

### g. Shortcuts — all BROKEN (store/recompute special case, every stage its own class, H1-H3 hold)
| false statement | counterexample (s = bytes, c = recompute cost) | kill |
|---|---|---|
| greedy by density t/m | M = 2, (s,c) = (1,2), (2,3): greedy cost 3, optimum 2 | G1-K4 |
| largest recompute cost first | M = 2, (2,3), (1,2), (1,2): rule cost 4, optimum 3 (N = 3 minimal) | G1-K5 |
| optimal sets nested in the budget | (2,3), (1,2): M = 1 stores {2}, M = 2 stores {1} | G1-K6 |
| LP relaxation + rounding | M = 2, (1,2), (2,3): LP x = (1, 1/2), rounded cost 3, optimum 2 | G1-K7 |

---------------------------------------------------------------------------------------------------
## G3

### h. R1 and static l(i) — SURVIVED
Code: `g3_attack.py`: the SPEC recurrence versus an independent simulator that decides admission from the
live arena contents at each instant (count < k and, in variant V, alive bytes + B_i <= M), exact
rationals, k in {1,2,3,4}, both variants, t_q and tau included.
* recurrence == dynamic simulator on 6,000 random instances (2,830 with real arena blocking);
* 18,000 schedules with random inserted idle on gatherer and wire: every G_i and W_i is >= the
  earliest-start value, so no inserted idle helps.
The suspected error ("static l(i) is wrong when an older chunk has already finished") does not occur: the
wire is FIFO, so the alive set at any instant is a contiguous index range [l', i-1]; admission of chunk i
holds iff l' >= l(i), i.e. iff t >= W_{l(i)-1}; if that chunk finished earlier, max(G_{i-1}, W_{l(i)-1})
simply returns G_{i-1}. R1 then follows by induction because the recurrence is monotone (max, +).
Caveat: this relies on the FIFO wire and the single sequential gatherer of the SPEC.

### i. R4 — k = 2 is NOT always optimal
Exhaustive over T <= 4 shards, s_j in {1,2,3}, alpha_g in {0,1}, beta_g in {1,2}, alpha_w in {0,1,3},
beta_w in {1,2,4}, all M, all 2^(T-1) partitions (23,148 instances).
* Variant V, k = 3 strictly better: s = (1,1,2), M = 4, alpha_g = 0, beta_g = 2, alpha_w = 1, beta_w = 2:
  k = 2 optimum 14, k = 3 optimum 13 with [1 | 1 | 2] (G = 2,4,8; W = 5,8,13). T = 3 is minimal. Kill G3-K1.
  Mechanism: gamma_3 > omega_2 while omega_1 > gamma_2 — the count limit, not the byte cap, idles the gatherer.
* Variant F: k = 2 better on s = (1,1,1,1), M = 4, (0,1,1,1): 8 vs 9; k = 3 better on s = (1,2,1,2),
  M = 6, (0,1,0,1): 8 vs 9. Kill G3-K2.
The exact regime boundary was not characterised.

---------------------------------------------------------------------------------------------------
## Final differential run against the official implementations (`diff_official.py`)
* G2: `bfd_naive`, `bfd_tree`, `bfd_l1_sweep`, `bfd_interval_sweep` == auditor REF-BFD (bins and count)
  on 4,000 random instances; the official record lists are identical to the auditor's on all 4,000; on
  the adversarial families the record counts agree (C = 32768: 576, 4039, 512).
* G3: `evaluate` == auditor recurrence on 3,000 fixed partitions; `simulate_events` == on 3,000;
  `solve_bruteforce` and `solve_dp` == auditor exhaustive optimum on 449 instances.
* G1: `solve_bruteforce` == `solve_pareto_dp` == auditor brute force on 1,200 instances;
  `simulate_peak` == auditor timeline == `peak_formula` on 1,200 instances with bwd >= m; on the a < m
  instance of kill G1-K8 the official code gives simulate_peak = 6, peak_formula = 4.
No disagreement.

## Files
* Code: `scratch/coord-4/g-hunter/` — `g2_impl.py`, `g2_attack_a.py`, `g2_attack_d.py`,
  `g2_mono_search.py`, `g2_mono_search2.py`, `g2_l3.py`, `g2_tsearch.py`, `g2_extra.py`, `g2_float.py`,
  `g1_attack.py`, `g1_attack2.py`, `g1_h2weak.py`, `g3_attack.py`, `diff_official.py`, `make_kills.py`,
  `kill_snippets/*.py`, logs `out_*.txt`, `out_tsearch.json` (best instances per C).
* Kills (draft, each with a verified < 40-line reproduction): `kills/KILL-G2-K1..K6`,
  `kills/KILL-G1-K1..K8`, `kills/KILL-G3-K1..K2`.

## Not done
* No proof of minimality for G2-K4 (monotonicity anomaly). Minimality of the N = 65795 float32 instance rests on
  g-precision's proof (statement C3), which this audit did not check in full.
* The exact k = 2 / k = 3 regime boundary in R4.
* R2, R3, R5, T2, T5 and the complexity model of A1 were outside this audit.
