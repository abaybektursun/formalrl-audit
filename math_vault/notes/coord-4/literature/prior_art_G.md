# Prior art for G1 / G2 / G3 (coord-4 literature scout, 2026-12-03)

Scope: novelty / prior-art judgments for the claims in `notes/coord-4/SPEC.md`, one section per
numbered question of the brief. Not a survey.

**Evidence tags** (every citation carries one):

* `[FULL]`  — I retrieved the full text and read the passage that is paraphrased.
* `[ABS]`   — I retrieved only the abstract / bibliographic record and read that.
* `[SEC]`   — the statement about paper X was read in another paper Y or in a search-result snippet; X itself not read.
* `[UNVERIFIED-RECALL]` — from memory, could not be confirmed. Do not cite as fact.
* `[SCOUT]` — my own derivation or inference, not from the literature. Needs checking by the algebraist / counterexample hunter before it goes into a theorem document.

Extracted texts of everything tagged `[FULL]` are under
`/workspace/claude-work/scratch/coord-4/lit-scout-g/txt/` (file names given per citation) and, for
Brandão & Pedroso, `/workspace/claude-work/scratch/coord4-lit/txt/`.

## Verdict table

| # | Topic | Verdict |
|---|---|---|
| 1 | BFD/FFD polynomial in high-multiplicity encoding; compact output | **PARTIALLY KNOWN** — polynomiality, the pattern output and the "at most 2 new patterns per size" count are KNOWN (Brandão & Pedroso 2013/2014). The O(D log C) halving bound (L3) is **APPARENTLY NEW**. |
| 2 | P-completeness of FFD / BFD | **KNOWN** — FFD is strongly P-complete (unary sizes); BFD stated P-complete in the same source. Primary theorem text not retrievable; statement taken from Greenlaw–Hoover–Ruzzo. |
| 3 | Sequential exact BFD implementations; O(N+C); parallel exact BFD | Baselines **KNOWN** (O(n log n), O(n log min(n,W)), pattern-based O(min(m²,n) log ·)). An O(N + C + T log T) bound and an exact parallel expansion: **APPARENTLY NEW** (no prior art found). |
| 4 | Rematerialization formulations; monotone threshold T3 | Formulation T1/T2 **PARTIALLY KNOWN** (Rockmate's per-block (M_peak, M_save) option DP is the same abstraction). T3 **APPARENTLY NEW** (not found in any of the checked papers) but elementary. |
| 5 | Knapsack with nested / prefix constraints | **KNOWN** — named models (multiperiod knapsack, multiple-choice nested knapsack, multiple-choice multi-period knapsack), equivalent to 1‖Σw_jU_j in the 2-choice case; pseudo-polynomial DP, FPTAS, and a complete parameterized picture exist. |
| 6 | Gather→wire two-machine pipeline, geometric chunks | R3 core recurrence **KNOWN** three times over (lot streaming; communication pipelines; divisible-load scheduling), including per-sublot setups and a sublot cap. The (k, M) arena coupling, the barrier / downtime objective and heterogeneous fixed-order shards: **PARTIALLY KNOWN** (closest models cited). |
| + | T5 additive variance budget (not a numbered question) | **KNOWN** (ActNN Theorems 1 and 3), with a caveat. |

Nothing in SPEC.md was found to be **CONTRADICTED** outright. Several novelty framings must be
narrowed; they are collected in the last section.

---------------------------------------------------------------------------------------------------
## 1. BFD/FFD in the high-multiplicity encoding; the halving argument (G2: L1–L3, corollaries)

### (a) Verdict: PARTIALLY KNOWN

Known: polynomial time in the (size, multiplicity) encoding for FFD **and** BFD; compact pattern
output; "at most two new patterns per distinct size". Apparently new: the Euclid-style halving
potential and the resulting O(D log C) bound on the output size.

### (b) Citations

1. **F. Brandão, J. P. Pedroso, "Fast Pattern-based Algorithms for Cutting Stock"**, Technical Report
   DCC-2013-10, Univ. Porto, 26 Sep 2013. <https://www.dcc.fc.up.pt/Pubs/TR13/dcc-2013-10.pdf> `[FULL]`
   (text: `scratch/coord4-lit/txt/brandao_pedroso_tr.txt`). Journal version: Computers & Operations
   Research 48 (2014) 69–80, doi:10.1016/j.cor.2014.03.003 `[ABS]` (metadata confirmed via Crossref; journal text not read).
   Notation there: m = number of distinct lengths (our D), n = items (our N), L or W = roll length (our C).
   * Abstract: the conventional assignment-based FFD/BFD "are not polynomial in the cutting stock
     input size in its most common format"; pattern-based methods represent the solution compactly.
   * Introduction: the best known conventional implementations of FFD and BFD run in O(n log n) and
     O(n log(min(n, W))); "Our best pattern-based FFD and BFD implementations run in
     O(min(m², n) log m) and O(min(m², n) log(min(n, W))), respectively. Both run times are polynomial
     in the CSP input size."
   * **Theorem 1**: "The number of different patterns p_m in a FFD/BFD solution is at most 2m." The
     induction step is exactly our "≤ 2 new intervals per sweep": introducing a new length either
     replaces whole patterns, or reduces one pattern's multiplicity and adds one pattern with the
     piece used the maximum number of times and/or one pattern of multiplicity one with the remainder.
   * Section 3.5: Algorithm 3 costs O(m·p) = O(m²); the output has χ symbols, k = χ/p symbols per
     pattern, and the paper says only that "k is usually very small in FFD/BFD solutions when the
     demands are high". **No worst-case bound on χ better than O(min(m², n)) is given.**
   * Section 5 (pattern-based BFD) is one paragraph, no pseudo-code and no proof: "We just need to
     sort, in non-increasing order of gap [sic], the list of terminal nodes before iterating through
     them"; complexity O(m² log m), or O(min(m², n) log(min(m, L))) with a balanced search tree.
     (Note the two different log arguments in the introduction and in Section 5.)
   * Output: patterns with multiplicities stored in a prefix tree; "An assignment piece-by-piece can
     be obtained from the pattern representation in Θ(n)."
   * For FFD the red-black winner tree is keyed by "the index of the first roll that uses the
     pattern", i.e. patterns occupy contiguous roll-index ranges (our interval invariant, for FFD).
     Tie-breaking and roll indices for BFD are not discussed.
   * Also states: "Johnson (1973) proves that for any implementation of the FFD/BFD heuristics, there
     exists a list of items of length n for which it will take at least Ω(n log n) time", and that
     the proof needs n items of different weights.
2. **F. Brandão, MSc thesis "Bin Packing and Related Problems: Pattern-Based Approaches"**, Univ. Porto,
   19 Oct 2012 `[FULL]` (text: `scratch/coord4-lit/txt/brandao_thesis.txt`, lines ~1500–1610): the same
   Theorem 1 and complexity statements; no logarithmic bound either (grep for halving / log L / Euclid: nothing).
3. High-multiplicity bin packing literature concerns **optimal** packings, not FFD/BFD:
   * M. Goemans, T. Rothvoss, "Polynomiality for Bin Packing with a Constant Number of Item Types",
     arXiv:1307.5108 <https://arxiv.org/abs/1307.5108> `[FULL]` (`gr_1307_5108.txt`): the text contains
     no occurrence of "first fit", "FFD", "best fit", "greedy" or "heuristic"; it cites
     McCormick–Smallwood–Spieksma, Filippi–Agnetis, Filippi 2007 and Jansen–Klein 2017 for optimal/near-optimal algorithms.
   * Wikipedia, "High-multiplicity bin packing" <https://en.wikipedia.org/wiki/High-multiplicity_bin_packing> `[FULL]`:
     lists Filippi–Agnetis (OPT+d−2 bins in time poly(log V)) and Goemans–Rothvoss; no FFD/BFD statement.
   * J. Clifford, M. Posner, "Parallel machine scheduling with high multiplicity", Math. Program. 89
     (2001) 359–383, doi:10.1007/PL00011403 `[ABS]`: high-multiplicity encoding for parallel machines;
     the abstract makes no statement about list-scheduling/LPT-type heuristics.
   * McCormick–Smallwood–Spieksma, Filippi–Agnetis, Jansen–Klein, Gabay–Brauner–Kotov: full texts **not read**;
     no search hit suggested that any of them analyses FFD or BFD.
4. Halving / Euclid argument for FFD or BFD: **no prior art found after queries**
   * `first fit decreasing "high multiplicity" bin packing polynomial time compact encoding`
   * `"best fit decreasing" "high multiplicity" OR "multiplicities" "run-length" OR "compressed" bin packing algorithm time independent of number of items`
   * `"pattern-based" "first fit decreasing" cutting stock number of patterns "2m" Brandão Pedroso improved bound logarithmic`
   * `"first fit decreasing" OR "best fit decreasing" "Euclidean algorithm" OR "remainder" "at least halves" OR "logarithmic number" distinct item sizes per bin compact representation`
   * `Coffman Garey Johnson "Bin packing with divisible item sizes" FFD "compressed" OR "multiplicities" polynomial time encoding` (paper itself not retrieved)

### (c) Sharper statements / corrections to SPEC.md

* **Cite Brandão & Pedroso as prior art** for: the run sweep in pattern form (L1), the "≤ 2 new
  intervals per sweep" count (their Theorem 1), the "Compressed output" bullet and the
  "High-multiplicity corollary". SPEC currently presents all of these as claims to establish; the
  polynomiality itself is not new and must not be claimed as new.
* **What is new relative to them** (state it exactly this way):
  1. L3. In their notation it reads χ ≤ 2m(⌈log₂(L+1)⌉ + 1), replacing their O(min(m², n)). The
     high-multiplicity running time improves from O(min(m², n)·log) to O(min(m², m log L, n)·log).
     The improvement is real only when m > log₂ L.
  2. A proof. Their BFD algorithm is a one-paragraph remark with a sign slip ("non-increasing" gap)
     and no equivalence proof to item-by-item BFD; Theorem 1 is proved by a three-case sketch. A
     rigorous L1/L2 for BFD is a contribution.
  3. Bit-exact `bin[]` with smallest-index tie-breaking and the O(N) parallel expansion. Their BFD
     output is a multiset of patterns without roll indices.
* **Add the C-independent term** `[SCOUT]`: before sweep j there are at most 2(j−1) intervals of opened
  bins and a sweep visits each at most once, so sweep j emits at most 2j records and
  **T ≤ min(N, D(D+1), 2D(⌈log₂(C+1)⌉ + 1))**. The D(D+1) term is the Brandão–Pedroso regime and makes
  the high-multiplicity corollary strongly polynomial in the number of arithmetic operations
  (independent of C). The corollary's "O(D log C log D)" should read O(min(D², D log C)·log D)
  arithmetic operations on O(log C + log N)-bit integers.
  Status of this bound: not proved, only spot-checked. A throwaway script
  (`/workspace/claude-work/scratch/coord-4/lit-scout-g/bin/check_records.py`, seeds 1 and 2) ran 12,000
  random instances with C ∈ {7, 12, 32, 100, 1000, 32768} and D ≤ 14: the interval sweep reproduced a
  naive BFD `bin[]` exactly every time, each sweep j emitted ≤ 2j records, and T never exceeded
  min(N, D(D+1), 2D(⌈log₂(C+1)⌉+1)); the D(D+1) term was attained, the log term reached at most 0.375
  of its value. Small D only; this is no substitute for the fuzzers and the proof.
* **Johnson's Ω(n log n) lower bound** (as quoted by Brandão & Pedroso) must be addressed in the
  theorem document: A1's O(N + C + T log T) does not contradict it because the bound needs n distinct
  weights (then D = N, T = Θ(N) and T log T = Θ(N log N)) and because A1 uses integer keys.

---------------------------------------------------------------------------------------------------
## 2. P-completeness of FFD and BFD

### (a) Verdict: KNOWN

### (b) Citations

1. **R. J. Anderson, E. W. Mayr, M. K. Warmuth, "Parallel approximation algorithms for bin packing"**,
   Information and Computation 82(3):262–277, Sept. 1989, doi:10.1016/0890-5401(89)90003-5.
   `[ABS]` — abstract read from the Wayback snapshot of the ScienceDirect page
   <https://web.archive.org/web/2022/https://www.sciencedirect.com/science/article/pii/0890540189900035>:
   "We show that some well-known (and simple) methods like first-fit-decreasing are P-complete, and it
   is hence very unlikely that they can be efficiently parallelized. On the other hand, we exhibit an
   optimal NC algorithm that achieves the same performance bound as does FFD."
   **The full text could not be retrieved** (see "Failed fetches"), so the paper's own theorem numbering and
   wording are not quoted here.
2. **R. Greenlaw, H. J. Hoover, W. L. Ruzzo, "Limits to Parallel Computation: P-Completeness Theory"**,
   Oxford Univ. Press 1995, <https://homes.cs.washington.edu/~ruzzo/papers/limits.pdf> `[FULL]`
   (`ghr_limits.txt`, lines 6205–6247, 4340–4350, 4018–4026).
   * Problem A.4.7 "First Fit Decreasing Bin Packing (FFDBP)". Given: a list of n items v_1..v_n, each
     a rational in (0,1), and two distinguished indices i and b. Problem: is the i-th item packed into
     the b-th bin by the first fit decreasing heuristic? Reference: Anderson, Mayr, Warmuth.
     Reduction from AM2CVP (alternating monotone fan-in 2, fan-out 2 circuit value).
   * Remarks, same entry: "The problem remains P-complete even if unary representations are used for
     the numbers involved. This is one of the first such problem where large numbers do not appear to
     be required for P-completeness".
   * Same Remarks: "The problem of determining if I is the packing produced by the best fit decreasing
     algorithm is also P-complete [17]" ([17] = Anderson–Mayr–Warmuth).
   * Chapter on strong P-completeness: "Other problems that are strongly P-complete are Gaussian
     Elimination with Partial Pivoting (Problem A.8.4) and First Fit Decreasing Bin Packing (Problem A.4.7)."
   * Chapter 7: Anderson, Mayr and Warmuth "show that it is P-complete to construct the same packing
     as the first fit decreasing algorithm ..., but that there is an NC algorithm giving another
     packing that is also within 11/9 of optimal".
3. R. Mitchell, E. Frank, G. Holmes, "GPUTreeShap", arXiv:2010.13972 <https://arxiv.org/abs/2010.13972>
   `[FULL]` (`gputreeshap_2010_13972.txt`, lines 364–370): "FFD and BFD are P-complete, indicating that it
   is unlikely that these algorithms may be sped up significantly via parallelism (Anderson and Mayr, 1984)".

### Precise answer to the brief

* **FFD**: P-complete as the decision problem "is item i placed in bin b"; holds with unary-encoded
  sizes, i.e. **strongly P-complete**. Source: Greenlaw–Hoover–Ruzzo A.4.7 and its Remarks, attributing
  the result to Anderson–Mayr–Warmuth.
* **BFD**: the same Remarks state P-completeness for BFD, phrased as a different decision problem
  (is a given packing the BFD packing), attributed to the same paper. Whether Anderson–Mayr–Warmuth give
  a separate construction or a remark that the FFD gadget also works for best fit, and whether the
  unary statement is made for BFD explicitly, **could not be checked**. Cite BFD P-completeness "as
  stated in Greenlaw–Hoover–Ruzzo, Problem A.4.7, Remarks", not as a quoted Anderson–Mayr–Warmuth theorem.
* `[UNVERIFIED-RECALL]` Anderson–Mayr–Warmuth's NC algorithm packs the items above a constant size
  threshold exactly as FFD would (in NC) and handles small items separately. Not confirmed.

### (c) Consequences for our statements

* No contradiction with L3/A1: the reduction sketched in Greenlaw–Hoover–Ruzzo uses item sizes
  δ_i = 1 − i/(n+1) with small offsets, i.e. Θ(n) distinct sizes, where our T = Θ(N).
* Wording rule for the theorem document: IS-BFD does **not** "parallelize BFD". The record generation
  (O(T log T), T ≤ min(N, D(D+1), 2D(⌈log₂(C+1)⌉+1))) is sequential and must stay so in general unless
  P = NC; only the O(N) expansion is parallel.
* Corollary worth stating `[SCOUT]`: bit-exact BFD is in NC on instance families with
  min(D², D log C) = polylog(N) (e.g. fixed C). This is consistent with strong P-completeness, which
  needs polynomially many distinct sizes.

---------------------------------------------------------------------------------------------------
## 3. Best known sequential bit-exact BFD; O(N + C) bucket variants; parallel / GPU exact BFD

### (a) Verdict: baselines KNOWN; IS-BFD's bound and exact parallel expansion APPARENTLY NEW

### (b) Citations

1. Brandão & Pedroso TR (item 1.1 above) `[FULL]`: conventional FFD O(n log n) with Johnson's winner
   (tournament) tree; conventional BFD O(n log(min(n, L))) "using a self-balancing search tree such as a
   red-black tree", keeping "the rolls grouped by gap"; naive BFD O(n·min(n, L)). Pattern-based:
   O(min(m², n) log m) and O(min(m², n) log(min(n, W))), plus Θ(n) to expand to a piece-by-piece assignment.
2. GPUTreeShap, arXiv:2010.13972 `[FULL]` (lines 351–371): Table 1 lists FFD and BFD as O(n log n) "using a
   tree data structure allowing bin updates and insertions in O(log n) operations (see Johnson (1974))".
   Their application has integer item sizes (tree path lengths) and bin capacity **B = 32** (GPU warp
   size); a GPU adaptation of the Anderson et al. algorithm is called "nontrivial and beyond the scope",
   and the heuristics are run single-threaded on the CPU.
3. B. Rieck, "Basic Analysis of Bin-Packing Heuristics", arXiv:2104.12235 <https://arxiv.org/abs/2104.12235>
   `[FULL]` (`basic_2104_12235.txt`): counting sort, O(n + k) with k the largest weight, is recommended for
   the sorting step of the decreasing heuristics; the packing loops analysed there remain O(n²). No
   bucket-by-residual BFD.
4. S. Ghosh, A. H. Gebremedhin, "Parallelization of Bin Packing on Multicore Systems", HiPC 2016,
   doi:10.1109/HiPC.2016.044 `[SEC]` (search-result summary of the abstract only): parallel FFD variants
   reaching >10× speedup on 32 cores at the price of roughly 3–30% more bins, i.e. not the sequential packing.
5. **No prior art found** for (i) exact BFD in O(N + C) or O(N + C + small) time for integer sizes in
   {1..C}, (ii) a parallel or GPU algorithm reproducing the sequential BFD/FFD assignment. Queries:
   * `"best fit decreasing" bounded integer item sizes bucket array O(n + C) OR "linear time" implementation "counting sort" exact BFD FFD implementation complexity segment tree`
   * `parallel GPU exact "first fit decreasing" OR "best fit decreasing" same packing as sequential deterministic parallel implementation bin packing multicore 2022 2023 2024`

### (c) What to adopt

* Benchmarks must include both prior-art baselines: (B1) balanced-tree-by-gap BFD,
  O(N log min(N, C)); (B2) Brandão–Pedroso pattern-based BFD followed by Θ(N) expansion, which with a
  counting-sort histogram is O(N + C + min(D², N)·log). A1's honest delta over (B2) is the factor
  min(D², N) → min(D², D log C, N) and the parallel expansion; over (B1) it is the removal of the log
  factor from the N term. The "zero regression at N = 1024" guard should be measured against (B1).
* GPUTreeShap is a citable real workload in exactly our regime (C = 32, D ≤ 32, N = number of tree
  paths): there T ≤ min(N, 32·33, 2·32·7) = 448 records regardless of N `[SCOUT arithmetic]`.

---------------------------------------------------------------------------------------------------
## 4. Exact rematerialization / checkpoint formulations; monotone threshold structure (G1: T1–T4)

### (a) Verdict: formulation PARTIALLY KNOWN; T3 APPARENTLY NEW (elementary); "polynomial for fixed K" KNOWN in the scheduling analogue (see Section 5)

### (b) Citations

1. **X. Zhao, T. Le Hellard, L. Eyraud-Dubois, J. Gusak, O. Beaumont, "Rockmate: an Efficient, Fast,
   Automatic and Generic Tool for Re-materialization in PyTorch"**, arXiv:2307.01236
   <https://arxiv.org/abs/2307.01236> `[FULL]` (`rockmate_2307_01236.txt`, lines 420–455, 600–700).
   * Each block gets a finite menu of execution options, each characterized by "(i) the memory peak
     during the execution of the block (either during forward or backward) and (ii) the total size of
     the internal activations of the block that are kept between the forward phase and the backward
     phase" — exactly SPEC's (a_i(y), m_i(y)).
   * Identical blocks are detected and solved once, "so that all identical blocks have the same set of
     block-level execution options"; the global DP "sees all of these blocks as different parts of the
     sequence ... each of these identical blocks may be executed with a different option". **No
     statement about which copies get which option.**
   * Complexity: Rotor O(L³M); rk-Rotor with B budget options O(L²M(L + B)). The overall solution "is
     not always optimal on the overall network".
2. **O. Beaumont, L. Eyraud-Dubois, J. Hermann (spelt "Herrmann" in the arXiv metadata), A. Joly, A. Shilova, "Optimal checkpointing for
   heterogeneous chains: how to train deep neural networks with limited memory"**, Inria RR-9302,
   arXiv:1911.13214 <https://arxiv.org/abs/1911.13214> `[FULL]` (`beaumont_1911_13214.txt`).
   * Gives a dynamic program that is optimal among **memory-persistent** sequences (Theorem 1) and a
     counterexample (Figure 2) in which no memory-persistent schedule is optimal once activation sizes
     are heterogeneous.
   * States that closed-form checkpoint positions are known for homogeneous chains and that dynamic
     programming is optimal for heterogeneous times with identical sizes. No monotone-threshold result.
3. P. Jain, A. Jain, A. Nrusimha, A. Gholami, P. Abbeel, K. Keutzer, I. Stoica, J. E. Gonzalez,
   "Checkmate: Breaking the Memory Wall with Optimal Tensor Rematerialization", arXiv:1910.02653
   <https://arxiv.org/abs/1910.02653> `[FULL, grep-level]` (`checkmate_1910_02653.txt`): optimal schedules
   from an off-the-shelf MILP solver, or near-optimal ones from an approximation algorithm; a keyword
   scan of the text found no structural theorem on the optimal solution.
4. B. Bartan et al., "Moccasin", arXiv:2304.14463 `[FULL, grep-level]`: constraint-programming formulation;
   no monotone/threshold structural result found in the text.
5. M. Kusumoto et al., arXiv:1905.11722 `[FULL, grep-level]`: exact and approximate DP for general graphs.
6. A. Gruslys et al., "Memory-Efficient Backpropagation Through Time", arXiv:1606.03401 `[FULL]`
   (`gruslys_1606_03401.txt`, appendix C): DP generalised to non-homogeneous chains with a 3-D table,
   "may become impractical for sequences longer than a few hundred".
7. J. Feng, D. Huang, arXiv:1808.00079 `[FULL, grep-level]`: DP for checkpoint selection.
8. Griewank–Walther "Revolve": **not retrieved**. `[UNVERIFIED-RECALL]` binomial checkpointing is optimal
   for homogeneous chains under nested recomputation; a different cost model from PC-MCK.
9. No paper among 1–7 contains a statement of the form "within one operator class store the later
   stages / later loop passes" (grep for monoton*, threshold, exchange, later/last layers in each text).

### (c) Sharper statements / corrections

* **Scope caveat that must appear in the G1 theorem document.** PC-MCK charges a decision-independent
  penalty t_i(R) = c_i. Rotor, Rockmate, Revolve and Checkmate model *nested* recomputation, where
  the cost of not storing stage i depends on which earlier checkpoints exist. PC-MCK corresponds to
  rk-Rotor restricted to its "case 1" (every block executed once in the forward pass, with an
  option). "Optimal" in T2–T4 means optimal in that restricted model.
* T1/T2 should cite Rockmate for the (peak, saved) option abstraction and the O(L²M(L+B)) DP; T2(a)'s
  Pareto-list DP is the classical dominant-pairs DP (Section 5, item 5).
* T3 can be stated as new, with the remark that it is the "among identical jobs keep the ones with
  the latest due dates" exchange of 1‖Σw_jU_j (Section 5).
* `[SCOUT]` T3 has no content in the simplest instance of SPEC: if the net transient a(y) − m(y) does not
  depend on y and (H2) holds, then P_i is non-decreasing and M_i non-increasing, only the last
  constraint binds, PC-MCK is a plain multiple-choice knapsack and every within-class permutation is
  equally feasible. T3 matters only when RHS M_i − δ_κ(i) is non-monotone across classes or (H3) is strict.
* `[SCOUT]` (H2) can be traded for monotone peaks: the exchange proof goes through without (H2) whenever
  0 ≤ a(y) − a(y′) ≤ m(y) − m(y′) for m(y) ≥ m(y′) within a class. (H2) is needed exactly when a
  smaller persistent size can have a larger peak, e.g. a(R) > a(X). Worth handing to the hunter.

---------------------------------------------------------------------------------------------------
## 5. Knapsack with nested / prefix (laminar) capacity constraints

### (a) Verdict: KNOWN

### (b) Citations

1. **B. H. Faaland, "The Multiperiod Knapsack Problem"**, Operations Research 29(3):612–616, 1981.
   <https://ideas.repec.org/a/inm/oropre/v29y1981i3p612-616.html> `[ABS]`: items belong to periods and
   "the cumulative capacity of the knapsack in each period i cannot be exceeded by items chosen in
   periods 1, …, i"; branch and bound with LP bounds in O(m) (general integer variables).
2. **R. D. Armstrong, P. Sinha, A. A. Zoltners, "The Multiple-Choice Nested Knapsack Model"**, Management
   Science 28(1):34–43, 1982. <https://ideas.repec.org/a/inm/ormnsc/v28y1982i1p34-43.html> `[ABS]`: variables
   "partitioned into multiple-choice sets and resource constraints which are nested across the
   multiple-choice sets". This is the name of PC-MCK without transients.
3. **E. Y. H. Lin, C.-M. Wu, "The multiple-choice multi-period knapsack problem"**, J. Oper. Res. Soc. 55(2),
   2004. <https://ideas.repec.org/a/pal/jorsoc/v55y2004i2d10.1057_palgrave.jors.2601661.html> `[ABS]`:
   introduces the problem; heuristics and two branch-and-bound procedures. A DP by Lin & Chen (2010) is
   cited in item 4 `[SEC]`.
4. **Z. Gao, J. R. Birge, V. Gupta, "Approximation Schemes for Multiperiod Binary Knapsack Problems"**,
   arXiv:2104.00034 <https://arxiv.org/abs/2104.00034> `[FULL abstract + introduction]` (`gao_2104_00034.txt`);
   LNCS 2021, doi:10.1007/978-3-030-79416-3_8 `[ABS]`. Defines MPBKP: a non-decreasing vector of cumulative
   capacities c_1..c_T, items (r, q, d), constraint "the total size of selected items with deadlines at
   most t does not exceed the cumulative capacity of the knapsack up to time t". Gives an FPTAS with
   running time Õ(min{n + T^3.25/ε^2.25, n + T²/ε³, nT/ε², n²/ε}) and states that these are, to the
   authors' knowledge, the first FPTAS for a multiperiod knapsack variant. Related-work paragraph lists
   Faaland, the incremental knapsack problem (Bienstock–Sethuraman–Ye, Della Croce et al.,
   Faenza–Malinovic, Aouad–Segev, Faenza–Segev–Zhang) and the multiple-choice multi-period problem.
5. **E. L. Lawler, "Weighted number of late jobs"**, Chapter 5 of *Elements of Scheduling* (Lenstra & Shmoys,
   eds.), arXiv:2001.06005 <https://arxiv.org/abs/2001.06005> `[FULL]` (`elements_2001_06005.txt`, lines 5692–6030).
   * 1‖Σw_jU_j reduces to finding a maximum-weight set of jobs that is feasible in EDD order; NP-hard;
     solvable in O(nW) by a DP over lists of dominant (weight, processing-time) pairs.
   * Theorem 5.1: there is a fully polynomial approximation scheme for 1‖Σw_jU_j.
   * The Moore–Hodgson algorithm solves the problem in O(n log n) "under the condition that the
     processing times and job weights are oppositely ordered" (tower-of-sets property).
6. **K. Jansen, B. Schumacher, C. Wambsganz, "Compressing the Lawler-Moore Dynamic Program for Weighted
   Tardy Jobs"**, arXiv:2610.41821 (30 Oct 2026) <https://arxiv.org/abs/2610.41821> `[FULL introduction]`
   (`lm_compress_2610_41821.txt`, lines 104–122): Lawler–Moore runs in O(n·d_max) on one machine; new
   bound Õ(n + d_max^{m+1}) on m machines; and the summary: 1‖Σw_jU_j "is NP-hard even when d# = 1";
   parameterized by the number of different processing times p# or of different weights w# alone it
   "is W[1]-hard [HH26] but in XP [HKPS21]"; it "is FPT parameterized by any two of {d#, p#, w#} [HKPS21]".
7. D. Hermelin, S. Karhi, M. Pinedo, D. Shabtay, arXiv:1709.05751 <https://arxiv.org/abs/1709.05751> `[ABS]`
   (Ann. Oper. Res. 298 (2021) 271–287 per item 6): FPT "when combining any two of these three
   parameters" (numbers of different due dates, processing times, weights).
8. K. Heeger, D. Hermelin, "Minimizing the Weighted Number of Tardy Jobs is W[1]-hard", arXiv:2401.01740
   <https://arxiv.org/abs/2401.01740> `[ABS]`: W[1]-hard with respect to p# and with respect to w#.
9. Dudziński & Walukiewicz (1987), "nested knapsack": `[SEC]` (search snippet only: they treat the nested
   model without multiple-choice constraints and show Faaland's problem is a special case). Not read.
10. "Laminar knapsack", "precedence-constrained knapsack": no directly relevant hit for the prefix
    structure; not pursued. Incremental knapsack is a **different** model (items are not tied to a period).

### (c) Sharper statements to adopt

* **Name the model.** PC-MCK with a ≡ m is the *multiple-choice nested (multi-period) knapsack problem*
  (items 2, 3). Its two-choice case is the multiperiod binary knapsack problem (item 4).
* `[SCOUT]` **Normalisation.** Because prefix sums are non-decreasing, capacities can be replaced by their
  suffix minima b′_i = min_{l≥i} b_l, which are non-decreasing. So no monotonicity assumption on M_i is
  needed to reach the standard form, and (H2) plus a choice-independent transient collapses everything
  to b′_i = b_N (see Section 4).
* `[SCOUT]` **Exact equivalence in the 2-choice case.** PC-MCK with choices {R, X}, m(R) = a(R) = 0,
  a(X) = m(X) = s_i, is 1‖Σw_jU_j with jobs in chain order, p_j = s_j, w_j = c_j, d_j = min_{l≥j} M_l
  (maximise on-time weight = recompute time saved). Consequences from items 5–8:
  NP-hard; O(n·ΣW)/O(n·d_max) DP; FPTAS; **and FPT in the number of classes K**, since K classes give
  p# ≤ K and w# ≤ K. T2(c)'s bound ∏_k C(n_k+2, 2) = n^{O(K)} is an XP bound; for this special case a
  stronger f(K)·poly(n) result already exists (item 7). T2(c) should be presented as a simple explicit
  DP, not as the best possible dependence on K.
* **T4 kill candidate "greedy-by-density fails"**: true in general (knapsack), but the theorem document
  should record the exact positive counterpart: when class sizes and class savings are oppositely
  ordered, the Moore–Hodgson greedy is exact in O(n log n) (item 5). Within one class the condition
  holds trivially, which is the "homogeneous 2-choice closed form".
* The precision budget Σe_i ≤ E_max adds a second, non-nested knapsack row; none of items 1–8 covers
  that two-row problem directly. No claim found either way.

---------------------------------------------------------------------------------------------------
## 6. Two-machine gather→wire pipeline with batching, setup α_w, k buffers, release time (G3)

### (a) Verdict: R3 core KNOWN; cap behaviour KNOWN qualitatively; arena coupling + barrier objective + heterogeneous shards PARTIALLY KNOWN

The recollection in the brief is **confirmed**: optimal continuous sublots for one lot on two
machines are geometric with ratio p₂/p₁.

### (b) Citations

**Lot streaming.**

1. **A. Şen, E. Topaloğlu, Ö. Benli, "Optimal streaming of a single job in a two-stage flow shop"**, EJOR
   110 (1998) 42–62, doi:10.1016/S0377-2217(98)00203-3.
   <https://repository.bilkent.edu.tr/items/c6f7eddb-ec8d-402e-963a-922377656839> `[FULL]` (`sen_pdf.txt`,
   lines 117–124): "Baker [1] and Potts and Baker [6] showed that for two-machine case, the closed form
   solution is given by the geometric sublot sizes L₁ = U(1 − π)/(1 − π^s), L_k = π L_{k−1}, k = 2..s,
   where π = p₂/p₁"; with equal sublots Potts and Baker showed the makespan ratio to the optimum is below 1.09.
2. **K. R. Baker, D. Trietsch, "Research Notes for Chapter 12"** of *Principles of Sequencing and
   Scheduling* (Wiley 2009/2019).
   <https://faculty.tuck.dartmouth.edu/images/uploads/faculty/principles-sequencing-scheduling-2e/Notes2e12.pdf>
   `[FULL]` (`baker_notes12.txt`).
   * Sublot cap: Trietsch and Baker (1993) show that with a transporter that can hold the whole batch
     "the solution is similar to the basic case, with geometric sublots", and with limited transporter
     capacity but enough transporters "some lots can be geometric but other lots have a fixed size as
     dictated by the transporter capacity"; below a threshold number of transporters makespan is
     dictated by transporter capacity.
   * Attached sublot setups, unequal machines (section "The Case of Attached Sublot Setups with Two
     Unequal Machines"): all sublots are critical, so sublot j starts its setup on machine 2 when
     sublot j+1 starts its setup on machine 1; with q = p₂/p₁ and h = (SU₂ − SU₁)/p₁ the sizes satisfy
     an affine recurrence (their eq. (1)); "sublots form a sum of an arithmetic series and a geometric
     series"; L₁ in closed form (eq. (2)); makespan M = SU₁ + L₁p₁ + nSU₂ + Up₂ = nSU₁ + Up₁ + SU₂ + L_np₂
     (eq. (3)); the optimal number of sublots n satisfies L₁(n) − L₁(n+1) ≤ SU₂/p₁ ≤ L₁(n−1) − L₁(n)
     (eqs. (4)–(5)) and is found by bisection in O(log U); "the optimal n never leads to a negative sublot".
     The formulas in the PDF text layer are garbled; the forms above for (1) and (2) are my
     reconstruction from the stated no-wait/no-idle conditions and must be re-derived, not quoted.
   * For q ≠ 1 "the number of usable sublots is bounded by O(log U)" (Trietsch 1987b).
   * Small first sublot is beneficial when an attached setup must be enabled early.
3. **D. Trietsch, K. R. Baker, "Basic Techniques for Lot Streaming"**, Operations Research 41(6):1065–1076,
   1993. <https://ideas.repec.org/a/inm/oropre/v41y1993i6p1065-1076.html> `[ABS]`: overview of continuous
   and discrete sublots, with and without intermittent idling, consistent and variable sublots; "We
   also introduce a model with limited transporter capacity." Potts & Baker (1989), Oper. Res. Lett.
   8:297–303 and Baker (1995), Ann. Oper. Res. 57:1–11: `[SEC]` via items 1–2 only.
4. **A. Alfieri, C. A. Glass, S. van de Velde, "Two-machine lot streaming with attached setup times"**, IIE
   Transactions 44(8):695–710, 2012, doi:10.1080/0740817X.2011.649384.
   <https://pure.eur.nl/en/publications/two-machine-lot-streaming-with-attached-setup-times/> `[ABS]`: "a
   full characterization of optimal solutions for two-stage lot streaming with attached machine setup
   times to minimize the makespan"; O(n³) DP for integral sublots, O(n) algorithm for the continuous
   variant, rounding procedures with absolute worst-case analysis.
5. S. Singh, S. C. Sarin, M. Cheng, "Single-lot, lot-streaming problem for a 1 + m hybrid flow shop",
   J. Global Optim. 89 (2024) 435–455, doi:10.1007/s10898-023-01354-0 `[ABS]`: closed-form optimal continuous
   sublot sizes for a given number of sublots, with a sublot-attached removal time; the discrete problem is NP-hard.

**Communication pipelines and divisible loads (same recurrence, systems literature).**

6. **R. Y. Wang, A. Krishnamurthy, R. P. Martin, T. E. Anderson, D. E. Culler, "Towards a Theory of Optimal
   Communication Pipelines"**, UC Berkeley TR CSD-98-981.
   <https://www2.eecs.berkeley.edu/Pubs/TechRpts/1998/CSD-98-981.pdf> `[FULL]` (`wang_csd98981.txt`; the text
   layer is letter-spaced). A paper by the same authors, "Modeling communication pipeline latency",
   SIGMETRICS 1998 pp. 22–32, doi:10.1145/277851.277867, exists `[ABS]`; that it is the conference version is my inference.
   Model: stage j has per-fragment overhead g_j and per-byte cost G_j.
   * Theorem 1 (Fixed-sized): the latency-minimising fixed fragment size is sqrt(B·g_b / Σ_{j≠b} G_j), b the bottleneck stage.
   * Theorem 2 (Reversibility): reversing an optimal fragmentation is optimal for the reversed pipeline.
   * Theorem 3 (No-stall): for a two-stage pipeline a necessary condition of optimality is t_{i+1,0} = t_{i,1}.
   * **Theorem 4 (Ramp-up)**: for a two-stage pipeline the optimal fragment sizes satisfy
     x_{i+1} = (g₁ − g₀)/G₀ + x_i·G₁/G₀, and for any number of fragments k there is a unique initial
     size x₀ giving a bubble-free solution. Sizes increase if the second stage is slower, decrease if faster.
   * Theorem 5 (Ramp-up-and-down) for a fast–slow–fast three-stage pipeline.
7. **Y. Yang, H. Casanova, "UMR: A Multi-Round Algorithm for Scheduling Divisible Workloads"**, IPDPS 2003.
   <https://henricasanova.github.io/files/papers/yang_ipdps03.pdf> `[FULL]` (`umr_ipdps03.txt`, lines 846–893): with
   affine communication and computation costs (latencies nLat, cLat), the no-idle condition gives
   chunk_{j+1} − α = (B/(N·S))(chunk_j − α), "a geometric series of chunk sizes", and a near-optimal number of rounds is computed.

**Batching with a fixed sequence, buffers and storage.**

8. **B. M. T. Lin, T. C. E. Cheng, "Two-Machine Flowshop Batching and Scheduling"**, Ann. Oper. Res. 133
   (2005) 149–161, doi:10.1007/s10479-004-5029-7 <https://link.springer.com/article/10.1007/s10479-004-5029-7>
   `[ABS]`: "the first machine processes jobs individually while the second machine processes jobs in
   batches. The forming of each batch on the second machine incurs a constant setup time"; makespan;
   strongly NP-hard when the sequence is free; a polynomially solvable case "with either anticipatory
   or non-anticipatory setups". `[SEC]` (search snippet of a later Hwang–Kovalyov–Lin paper): for a
   *given job sequence* Lin and Cheng give an O(n²) algorithm for the makespan.
9. F. J. Hwang, M. Y. Kovalyov, B. M. T. Lin, "Total completion time minimization in two-machine flow
   shop scheduling problems with a fixed job sequence", Discrete Optimization 9(1):29–39, 2012.
   <https://opus.lib.uts.edu.au/handle/10453/28818> `[ABS]`: two-machine flow shop with the same given
   sequence on both machines; with batches each preceded by a machine-dependent setup time, an O(n⁵)
   algorithm for total completion time.
10. M. A. Aloulou, A. Bouzaiene, N. Dridi, D. Vanderpooten, "The two-machine flow-shop serial-batching
    scheduling problem with limited batch size", Cahier du LAMSADE 290, Dec. 2009.
    <https://www.lamsade.dauphine.fr/CahiersLAMSADE/CahiersLamsade290.pdf> `[FULL]` (`aloulou_lamsade.txt`):
    sum-batch machines with batch availability and at most c jobs per batch; strongly NP-hard for
    c ≥ 3 with free sequence; for a **given sequence** a DP "DP1(π)" over states (i, k, q) enumerates the
    Pareto set of (number of batches, makespan) in O(n³).
11. **J. Berlińska, A. Kononov, Y. Zinder, "Two-machine flow shop with dynamic storage space"**, Optimization
    Letters 15 (2021) 2433–2454, doi:10.1007/s11590-020-01645-5 `[FULL abstract + introduction]`
    (`bkz_2021.txt`): each job "seizes the required portion of the storage space (buffer) from the start
    of its first operation till the completion of its second operation" — the arena semantics of SPEC
    (variant V, byte cap M). Strongly NP-hard even with unit processing times when availability varies in time; PTAS.
12. C. H. Papadimitriou, P. C. Kanellakis, "Flowshop scheduling with limited temporary storage", J. ACM
    27(3):533–549, 1980 `[SEC]` (search snippet of the 1978 report abstract): two-machine makespan is easy
    for zero and infinite buffers and hard for finite intermediate buffers when the sequence is free.

**Chunk ramp-up in I/O ("slow-start-like").** No formal optimality result found other than items 6–7.
Query: `optimal chunk size schedule pipeline read then send "geometric" increasing chunk sizes per-chunk overhead two-stage producer consumer double buffering optimal batch sizes proof` (other hits were heuristics: doubling with a cap, empirical sweeps).

### (c) Sharper statements / corrections to SPEC.md

* **R3's recurrence is literally Theorem 4 of item 6 and eq. (1) of item 2** under the dictionary
  g₀ = SU₁ = 0 (α_g is per shard and is folded into b_g), G₀ = p₁ = b_g, g₁ = SU₂ = α_w, G₁ = p₂ = β_w:
  B_{i+1} = α_w/b_g + ρ·B_i, ρ = β_w/b_g. Present R3 as a known result with these three citations.
* `[SCOUT, to be re-derived]` closed forms obtained from the no-stall conditions, in SPEC symbols, without
  barrier and without cap, for K chunks and total S, with B* = α_w/(b_g − β_w):
  B_1(K) = B* + (S − K·B*)(1 − ρ)/(1 − ρ^K),  B_i − B* = ρ^{i−1}(B_1 − B*),
  C_max(K) = b_g·B_1(K) + K·α_w + β_w·S = b_g·S + α_w + β_w·B_K (both expressions hold simultaneously),
  and K is optimal iff B_1(K) − B_1(K+1) ≤ α_w/b_g ≤ B_1(K−1) − B_1(K) (bisection). The second makespan
  expression makes SPEC's "C_max ~ b_g·S + ω(last chunk)" an identity, not an asymptotic.
* Fixed-slot baseline (variant F): the best equal chunk size when the wire is the bottleneck is
  sqrt(S·α_w/b_g) (item 6, Theorem 1; I checked it by minimising x·b_g + S·α_w/x).
* Use the Reversibility theorem to halve R3's case analysis (ρ > 1 versus ρ < 1 are mirror images when
  there is no barrier; the barrier breaks the symmetry and is where new work lies).
* The number of useful chunks is O(log S) for ρ ≠ 1 (item 2); use it to bound K in R2/R3.
* **Cap**: "geometric ramp-up until the cap, then steady state at the cap" matches the limited-capacity
  transporter result reported in item 2 for a *per-sublot* cap. In variant V the byte cap couples
  consecutive chunks (alive sizes sum to at most M), which is the storage model of item 11 and is not
  covered by the lot-streaming results. That coupled-cap closed form is the candidate new result.
* **R4** `[SCOUT]`: in a no-stall solution exactly two sublots are alive at any time, so without a byte cap
  k = 2 loses nothing in the fluid model; any regime where k = 3 helps must come from the cap coupling,
  the barrier, or shard granularity. The k = 2 recurrence is the two-machine blocking (zero-buffer)
  flow shop with a fixed sequence, and k − 2 is the intermediate buffer capacity (item 12's setting).
* **Setup convention must be stated.** SPEC's W_i = max(G_i, W_{i−1}, t_q + τ) + ω_i is the
  *non-anticipatory* setup convention of item 8. If the wire's α_w can run before the chunk is fully
  gathered (anticipatory), the recurrence becomes W_i = max(G_i, max(W_{i−1}, t_q + τ) + α_w) + β_w·B_i
  and the optimal chunks change. The theorem document should fix one and mention the other.
* **R1/R2**: with a fixed sequence, batching DPs are standard (items 8–10: O(n²)–O(n³) for makespan);
  cite them and state the additional state needed for the (k, M) arena and the barrier. R1 is the
  routine fact that earliest-start schedules are optimal for a regular objective once sequence and
  partition are fixed; no citation was retrieved specifically for it.
* Not found in any cited source: the lexicographic secondary objective (maximise t_q, i.e. minimise
  consumer downtime) and the optimal pre-quiescence gather fraction φ*. Apparently new.

---------------------------------------------------------------------------------------------------
## Addendum (not a numbered question): T5, additive precision budget

**Verdict: KNOWN, with a caveat.**
J. Chen, L. Zheng, Z. Yao, D. Wang, I. Stoica, M. W. Mahoney, J. E. Gonzalez,
"ActNN: Reducing Training Memory Footprint via 2-Bit Activation Compressed Training", arXiv:2104.14129
<https://arxiv.org/abs/2104.14129> `[FULL]` (`actnn_2104_14129.txt`, lines 171–196, 236–262, 308–386).

* Theorem 1 (Unbiased Gradient): with an unbiased quantizer for the stored context the activation-
  compressed gradient is an unbiased estimator of the full-precision gradient (stochastic rounding is used).
* Theorem 3 (Gradient Variance): the gradient variance equals the full-precision variance plus a **sum
  over layers** of expected conditional variances, one term per compressed layer context.
* Bit allocation: minimise the summed variance under a total bit budget; "can be solved exactly by
  dynamic programming", done greedily in practice in O(NL log(NL)).

Caveat for T5's wording: in Theorem 3 the term of layer m is conditioned on the (already noisy)
gradient arriving at layer m, so the per-layer terms are additive exactly, but each term's size depends
on the choices at later layers. Treating ε_i² as a fixed per-stage constant is the first-order
approximation SPEC already names; keep "first-order" in the statement and cite ActNN for the exact form.

---------------------------------------------------------------------------------------------------
## Consolidated list of changes recommended for SPEC.md / theorem documents

1. G2: stop claiming polynomiality in the compact encoding and the pattern output as new; cite Brandão &
   Pedroso (2013 TR; C&OR 2014). Claim instead: the halving bound T = O(D log C), a full proof of the
   sweep for BFD, bit-exact indices with tie-breaking, and the parallel expansion.
2. G2: quote T ≤ min(N, D(D+1), 2D(⌈log₂(C+1)⌉+1)) once the D(D+1) term is verified.
3. G2: add a paragraph on Johnson's Ω(n log n) bound and on P-completeness (FFD strongly P-complete; BFD
   as stated by Greenlaw–Hoover–Ruzzo), with the "sequential core, parallel expansion" wording.
4. G2: add baselines (B1), (B2) of Section 3 to the crossover model.
5. G1: name the model (multiple-choice nested / multi-period knapsack; 1‖Σw_jU_j in the 2-choice case);
   cite Rockmate for the (peak, saved) option abstraction; scope "optimal" to the no-nested-recompute model.
6. G1: T2(c) is an XP-type bound; record that FPT in K is known for the 2-choice special case.
7. G1: T4 — record Moore–Hodgson exactness under oppositely ordered sizes and savings next to the
   greedy-by-density kill; check the degenerate collapse and the (H2)-free variant of T3.
8. G3: present R3's recurrence, fixed point, ramp and cap behaviour as known (lot streaming with attached
   sublot setups; Ramp-up Theorem; UMR). Redirect the novelty claim to the (k, M) arena coupling,
   the barrier and the downtime objective, and heterogeneous shards.
9. G3: state the non-anticipatory setup convention explicitly.
10. T5: cite ActNN Theorems 1 and 3.

---------------------------------------------------------------------------------------------------
## Failed fetches (so nobody repeats them)

* Anderson–Mayr–Warmuth full text: ScienceDirect article and PDF URLs return a captcha page (HTTP 403)
  both from curl and from the web-fetch agent; the Wayback Machine has the article page (abstract) but
  not the PDF; CORE and Semantic Scholar pages returned 403/202; Stanford report hosts unreachable.
  An author-page URL I guessed turned out not to exist (the old UCSC personal site now redirects).
* McMaster MacSphere working papers by Chen & Steiner on discrete lot streaming (11375/5585, 5587, 5589): timeouts.
* NYCU repository PDFs of Lin–Cheng 2005 and Hwang–Kovalyov–Lin 2012: HTTP 404. UTS OPUS PDF: login required (left alone).
* INFORMS pages (Glass–Potts–Strusevich 2001; Armstrong et al.): HTTP 403; Southampton eprints: HTTP 401.
* Not attempted / not found: Griewank–Walther Revolve, Potts & Baker 1989, Baker 1995, Bukchin–Tzur–Jaffe
  2002, Dudziński–Walukiewicz 1987, McCormick–Smallwood–Spieksma, Filippi–Agnetis, Jansen–Klein,
  Coffman–Garey–Johnson 1987 (divisible item sizes), Johnson 1973/1974 (cited only through other papers).
