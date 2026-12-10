# Deep Mathematical & Systems Audit Report — Papers P1 & P2 (Vault Families G & D)

**Auditor:** Papers P1 & P2 Obsessive Investigator  
**Scope:**
- **Paper P1** (*Combinatorial Sequence Packing & Weight-Sync Pipeline Scheduling*): `THM-G2`, `THM-G3`, `THM-G4` (certified in Lean 4.36) + Vault Family G (`THM-G1`, `THM-G6`, `THM-G8`, `G9`, `G10`) + all 33 `KILL-G*` files.
- **Paper P2** (*Streaming Exponential-Family Divergence Monoids & Sharded Loss Protocols*): `THM-D1`, `THM-D3` (certified in Lean 4.36) + Vault Family D (`THM-D2`, `THM-D7`, `THM-D8`, `THM-D9`) + all 9 `KILL-D*` files (+ `KILL-A9-A11-D8-wave3-corrections.md`).

**Safety Compliance:** `/home/ubuntu/halo-scratch/` and `/home/ubuntu/projects/` were treated as **strictly read-only**. All pytest runs executed inside an isolated sandbox copy (`vault_sandbox/`), and all independent adversarial stress tests live in `/home/ubuntu/.gemini/antigravity-cli/brain/428ec3bb-c203-4b40-bd5c-82b526d49757/scratch/math_audit/p1_p2_sys/`.

---

## 1. Executive Summary & Lean 4.36 Formalization Inventory

All **16 / 16** Lean 4.36 theorems backing **Paper P1 (8 theorems)** and **Paper P2 (8 theorems)** were audited line-by-line across `Core`, `Statements`, `Proofs`, and `Audit/{AxiomCheck,CheckSpecs}.lean`. Every declaration has zero `sorry`/`admit`/`native_decide`/`unsafe`, matches its frozen `_Spec` definitionally (`Meta.isDefEq` + kernel `example : Spec := Proof`), and relies exclusively on the standard Lean 4 axiom whitelist (`{propext, Classical.choice, Quot.sound}` — with two `G3` refutations completely constructive over `{propext, Quot.sound}`).

| Paper | Wave / Module | Declaration | Vault ID | Verified Axioms | Proof Structure & Mathematical Content |
| :---: | :--- | :--- | :---: | :--- | :--- |
| **P1** | `Wave1/G3.lean` | `G3_Claim5_DoubleBufferingRefutation` | `THM-G3` | `propext, Quot.sound` *(constructive)* | Exhaustive kernel `decide` over `allContigPartitions [2,1,2]` (proved sound+complete): `k=3` achieves `7` (V & F), ALL feasible `k=2` partitions achieve `≥ 8`. |
| **P1** | `Wave1/G3.lean` | `G3_Claim1_NonFifoRefutation` | `THM-G3` | `propext, Classical.choice, Quot.sound` | Exhaustive kernel `decide` over `[2,1,1,1]` (×8 scaled): all FIFO partitions `≥ 78` (`9.75`); explicit non-FIFO witness (`ws=[44,40,57,70]`) achieves `74` (`9.25`), checked at every `t : ℕ`. |
| **P1** | `Wave1/G3.lean` | `G3_Claim7_UnimodalityRefutation` | `THM-G3` | `propext, Quot.sound` *(constructive)* | Exhaustive kernel `decide` over `[1,1,1,1,1]` (×2 scaled, `M=3, k=2`): non-unimodal `(2,1,2)` uniquely achieves `28` (`14.0`); every feasible unimodal partition has makespan `≥ 29` (`14.5`). |
| **P1** | `Wave1/G3.lean` | `G3_Claim3_BarrierDecomp` | `THM-G3` | `propext, Classical.choice, Quot.sound` | Strong induction on `n ≤ K` in `WithBot ℝ`: `C_max(π, θ) = max(C_0(π), θ + D(π))`, monotonicity in `θ`, and exact `t_q` slack iff `C_0 ≤ C* ∧ t_q ≤ C* - τ - D`. |
| **P1** | `Wave2/P1_BinPacking.lean` | `P1_HalvingLemma` | `THM-G2` | `propext, Classical.choice, Quot.sound` | Arithmetic: `1 ≤ w ≤ r → r % w ≤ (r-1)/2 ∧ (r % w)+1 ≤ (r+1)/2`. |
| **P1** | `Wave2/P1_BinPacking.lean` | `P1_RunSweepEquiv` | `THM-G2` | `propext, Classical.choice, Quot.sound` | Induction on item count `n` carrying sorted feasible invariant `IsFeas`: item-by-item `refRun C w n bins = sweepRun C w n bins`. |
| **P1** | `Wave2/P1_BinPacking.lean` | `P1_RecordBound` | `THM-G2` | `propext, Classical.choice, Quot.sound` | Potential `Φ = ∑ Nat.log 2 (res + 1)` via `log_halve`: `T ≤ N`, `T ≤ D(D+1)`, and `T ≤ D(2⌊log₂(C+1)⌋ + 2)`. |
| **P1** | `Wave2/P1_BinPacking.lean` | `P1_PhaseSplitEquiv` | `THM-G4` | `propext, Classical.choice, Quot.sound` | Simulation invariant `Inv W stI stP` (`stack` sorted by `lexLe`, `res ≥ W`, `buckets < W`, `DJ` disjointness): heap-free `psRunAll` emits the **exact same record list** as `isRunAll`. |
| **P2** | `Wave2/P2_DivergenceMonoids.lean` | `P2_ForwardMonoidIdentities` | `THM-D1` | `propext, Classical.choice, Quot.sound` | Exact 1-pass additive sums reproduce KL, Jeffreys, `α`-affinity `ρ_α`, and entropy-weighted KL `e^{-κH(p)} KL(p‖q)` on any `Fin M` (`NeZero M`). |
| **P2** | `Wave2/P2_DivergenceMonoids.lean` | `P2_JSDNonNegativeTwoPass` | `THM-D1` | `propext, Classical.choice, Quot.sound` | Termwise non-negative 2-pass Bregman decomposition via `φ(t) = e^t - 1 - t ≥ 0` for `KL(p‖m)` and `KL(q‖m)`. |
| **P2** | `Wave2/P2_DivergenceMonoids.lean` | `P2_JSDShiftStationarity` | `THM-D1` | `propext, Classical.choice, Quot.sound` | Explicit `HasDerivAt` first/second derivatives: `J(s) = JSD_λ`, `J'(s) = 0`, `-1/4 ≤ J''(s') < 0`, and `0 ≤ JSD_λ - J(s') ≤ (s'-s)²/8` globally. |
| **P2** | `Wave2/P2_DivergenceMonoids.lean` | `P2_JSDRationalLinearIndependence` | `THM-D1` | `propext, Classical.choice, Quot.sound` | Differentiating vanishing sum over `(a, b)` → rational function in `u = e^d` cleared to polynomial `P ∈ ℝ[X]` vanishing on `(e^a, e^b)` → `P = 0` → pole evaluation at `u = -λ/β_r` forces `c_r = 0`. |
| **P2** | `Wave2/P2_DivergenceMonoids.lean` | `P2_PilotIdentity` | `THM-D1` | `propext, Classical.choice, Quot.sound` | Exact Bregman shift identity `∑ p_i φ(y_i - x_i + c) = KL(p‖q) + φ(c - s) ≥ KL(p‖q)`. |
| **P2** | `Wave3/Q4_ShardedDivergenceProtocols.lean` | `Q4_UniversalTwoRoundFDivergence` | `THM-D3` | `propext, Classical.choice, Quot.sound` | Exact 2-round `2+2`-scalar sharded protocol for ANY differentiable `f`-divergence (value + every local `∂/∂x_j`, `∂/∂y_j` with 0 extra rounds) + guarded `Option (ℝ × ℝ)` folded max-shift associative commutative monoid (`none` identity prevents `-∞ - (-∞)` NaN). |
| **P2** | `Wave3/Q4_ShardedDivergenceProtocols.lean` | `Q4_AbelsonAndMultiRoundRankLowerBound` | `THM-D3` | `propext, Classical.choice, Quot.sound` | Matrix rank bounds: 1-round Abelson `rank(DA_sᵀ Φ DA_t) ≤ k` (not `k²`), stacked Nerode `rank S ≤ k`, multi-round `rank H_st ≤ ∑_r m_r`, and round-1 kernel fiber `finrank ≤ ∑_{r≠0} m_r`. |
| **P2** | `Wave3/Q4_ShardedDivergenceProtocols.lean` | `Q4_PointwiseRankFourAndStackedSeparation` | `THM-D3` | `propext, Classical.choice, Quot.sound` | Universal pointwise rank `≤ 4` (`fromCols_mul_fromRows`), exact 4-function independence for `JSD_{1/2}` via 3-point evaluation `{0, ±log 3}`, and full stacked rank `n` for EVERY `n ≥ 1` via `Polynomial.eq_zero_of_infinite_isRoot` + basis extraction. |

---

## 2. Existing Vault Verification Suite Results (`test_thm_g*.py` & `test_thm_d*.py`)

Executed in isolated `vault_sandbox/` using `/home/ubuntu/halo-cpu-venv/bin/python3` (`pytest 9.0.3`, `numpy`, `scipy`, `mpmath`, `g++`).

### Family D (`test_thm_d*.py`) — **237 / 237 PASSED (100%, 0 Failed, 0 Skipped, 11.28 s)**

| Test Suite | Passed | Failed | Errors | Notes |
| :--- | :---: | :---: | :---: | :--- |
| `verify/test_thm_d1_streaming_divergence_monoids.py` | **68** | 0 | 0 | All 14 targets, complex-step `< 1e-11`, Nerode ranks, JSD impossibility, BF16 conditioning, crossover guard. |
| `verify/test_thm_d2_topk_tail_reconstruction.py` | **35** | 0 | 0 | `(K+1)`-bucket lower bound, water-filling `clip(λp, ℓ, c)`, uniform minimax, exact vertex range, `log Z_tail` precision. |
| `verify/test_thm_d3_shard_protocols.py` | **38** | 0 | 0 | `P ∈ {1,2,3,4,8}`, empty shards, `-∞` masks, static SUM & folded LSE monoids, universal 2-round `f`-div, BF16 check. |
| `verify/test_thm_d7_fused_head_kernels.py` | **53** | 0 | 0 | SRAM `≤ 192 KiB`, ragged `M = 202,048` / `262,144`, `KILL-D7-1..5`, `KILL-D3-4`, excess-mass entropy vs 40-digit `mpmath`. |
| `verify/test_thm_d8_topk_distill_head.py` | **24** | 0 | 0 | Centered cells (Barron et al.), `ε = 0`, `-∞` teacher logits, staging = recompute bitwise, MAC parity with D7. |
| `verify/test_thm_d9_clipped_tail_head.py` | **19** | 0 | 0 | Top-`mc` certificate, safeguarded Newton fallback, bitwise D8 parity when unclipped, true-teacher `ℓ2` error `≤ 0.80×`. |
| **Family D Total** | **237** | **0** | **0** | **100% PASS** |

### Family G (`test_thm_g*.py`) — **103 / 104 Passed Out-of-Box (104 / 104 with `PYTHONPATH=verify`); G6 & G9 Blocked Only by Missing `numba`**

| Test Suite | Out-of-Box Result | Root Cause & Verified Status |
| :--- | :--- | :--- |
| `verify/test_thm_g1_prefix_constrained_remat_dp.py` | **30 / 30 PASSED** (12.23 s) | All Claims 1–6, MILP cross-check, all 10 `KILL-G1-*` files, drop-in `impl/g1`, 2-D scaling table `N = 1024..32768`. |
| `verify/test_thm_g2_interval_sweep_bfd.py` | **24 / 24 PASSED** (5.94 s) | Compiles C++17 `bfd.cpp`, checks 11 variants bit-identical, all 6 `KILL-G2-*` files, sharp float32 horizon `65,794`. |
| `verify/test_thm_g3_arena_ring_schedule.py` | **18 passed, 1 failed** (1.24 s) | **Failure:** `KILL-G3-F1-alpha-zero-crash.md` line 34 hardcodes old Docker path `sys.path.insert(0, "/workspace/claude-work/verify")`. **With `PYTHONPATH=verify`: 19 / 19 PASSED (0.59 s).** |
| `verify/test_thm_g4_fast_machine.py` | **14 / 14 PASSED** (1.02 s) | Compiles `g4_fast_machine.hpp` & links `g8/machine.hpp`, checks 3,000 fuzz instances + `KILL-G4-1/2` + `auto` guard. |
| `verify/test_thm_g8_csr_is_bfd.py` | **9 / 9 PASSED** (1.36 s) | Compiles C++17/OpenMP `g8` library, checks CSR packing & `(1,8,7)` double-rounding arena stager (`objdump` zero `vcvtneps2bf16`). |
| `verify/test_thm_g10_pipelined_bfd.py` | **8 / 8 PASSED** (3.45 s) | Compiles `g10_pipelined_bfd.py`, release/acquire publish (`KILL-G10-3`), bit-exact parallel expansion. |
| `verify/test_thm_g6_precision_remat_planner.py` | **Collection ERROR** (19 tests) | `ModuleNotFoundError: No module named 'numba'` in `halo-cpu-venv`. **Verified with pure-Python `numba` stub:** 7/7 fast & kill tests (`bruteforce`, `table_dp`, `real_data`, `edge_cases`, `KILL-G6-1..3`) **PASSED** (remaining 12 large-`N` tests require JIT for speed). |
| `verify/test_thm_g9_exact_band_closure.py` | **Collection ERROR** (9 tests) | Same missing `numba` dependency. **Verified with pure-Python `numba` stub:** 3/3 kill tests (`KILL-G9-1..3`) **PASSED**. |

---

## 3. Deep Mathematical & Adversarial Audit — Paper P1 (`G2`, `G3`, `G4`, `G8`)

### 3.1 `THM-G3`: Weight-Sync Arena Ring Scheduling & Constructive Refutations

Our independent script [`stress_p1_g3_ring.py`](file:///home/ubuntu/.gemini/antigravity-cli/brain/428ec3bb-c203-4b40-bd5c-82b526d49757/scratch/math_audit/p1_p2_sys/stress_p1_g3_ring.py) reconstructed the discrete max-plus model from `Wave1/Core/G3.lean` from scratch and exhaustively verified every Lean refutation and Vault kill:

1. **Double-Buffering Refutation (`G3_Claim5` & `KILL-G3-K1`):**
   - On `shards = [2, 1, 2]`, `M = 6`, `(α_g, β_g, α_w, β_w, θ) = (0, 1, 0, 1, 0)`:
     - With `k = 3`: `[[2], [1], [2]]` is feasible in **both** Variant V (variable ring) and Variant F (fixed slots `M/k = 2`), giving `G = (2, 3, 5)`, `W = (4, 5, 7)` → **`C_max = 7`**.
     - With `k = 2`: all 4 contiguous partitions achieve makespan **`≥ 8`** (`[[2],[1],[2]] → 8`, `[[2],[1,2]] → 8`, `[[2,1],[2]] → 8`, `[[2,1,2]] → 10` in V and infeasible in F).
     - **Mechanism:** Under `k = 2`, chunk 3 (`size = 2`) cannot start gathering at `G_2 = 3` even though `2 + 1 + 2 = 5 ≤ M = 6` fits comfortably in the arena; it stalls until `W_1 = 4` solely due to the slot-count cap `k = 2`, losing **12.5%** makespan (`7` vs `8`).
   - Verified `KILL-G3-K1` (`[1, 1, 2]`, `M = 4`, `(0, 2, 1, 2)`): `k = 3` achieves `13` vs all `k = 2` `≥ 14`.

2. **Non-FIFO Wire Refutation (`G3_Claim1` / `KILL-G3-K3`) — New Forensic Observation:**
   - On `shards = [2, 1, 1, 1]` (×8 integer scaled: `(5, 8, 0, 4, 40)`, `M = 3, k = 3`): every feasible FIFO partition has makespan **`≥ 78` (`9.75`)**, while the explicit non-FIFO schedule (`σ=[0,21,44,57], G=[21,34,57,70], ws=[44,40,57,70], W=[52,44,61,74]`) sends short chunk 1 (`size = 1`, wire `4`) *before* large chunk 0 (`size = 2`, wire `8`) at barrier `θ = 40`, freeing 1 byte at `t = 44` to admit chunk 2 (`size = 1`) 4 ticks earlier → **`74` (`9.25`)**.
   - **New observation from our exhaustive time-instant audit:** At every integer instant `t ∈ [0, 74]`, the non-FIFO witness has **`max_alive_slots = 2 ≤ 3`** (never even uses a 3rd slot!) and `max_alive_bytes = 3 ≤ 3`. Therefore, **FIFO wire suboptimality already strikes standard double-buffering (`k = 2`)**, driven by the interaction of a binding byte cap `M` and barrier `θ > 0`!

3. **Unimodality Refutation (`G3_Claim7`):**
   - Without an arena (`k = ∞`), bubble-sorting adjacent chunks around the fixed point `B* = α_w/(b_g - β_w)` proves a unimodal optimal chunk sequence always exists.
   - With a binding Variant V byte cap (`shards = [1,1,1,1,1]`, `M = 3`, `k = 2`, `(0, 2, 3, 3, 0)`): exhaustive check of all 16 partitions confirms the **non-unimodal valley `(2, 1, 2)` uniquely achieves `28` (`14.0`)**, while all 12 feasible unimodal partitions achieve **`≥ 29` (`14.5`)**. Mechanism: with odd `M = 3`, the pairwise co-alive constraint `B_{i-1} + B_i ≤ 3` packs tightly only via alternating large–small–large sizes `(2, 1, 2)`.

4. **Variant F Non-Dominance (`KILL-G3-K2`) & Fluid `α_w = 0` (`KILL-G3-F1`):**
   - Verified `KILL-G3-K2`: under fixed slots `M/k`, neither `k = 2` nor `k = 3` dominates — `[1,1,1,1], M=4, α_w=1` gives `k=2: 8 < k=3: 9` (smaller slots force extra setups), whereas `[1,2,1,2], M=6, α_w=0` gives `k=3: 8 < k=2: 9` (deeper pipeline wins).
   - Verified `KILL-G3-F1`: with `α_w = 0, r = 0`, `C*(K) = 15, 11.67, 10.71, 10.33, ...` decreases strictly toward unattained infimum `max(b_g, β_w) S = 10`. **Residual bug confirmed:** when `α_w = 0` AND barrier `r > (b_g - β_w)^+ S` (e.g., `S=10, b_g=1, β_w=2, r=1`), `C*(K)` attains exact minimum `21.0` at finite `K = 4`, yet `g3_fluid_ref.py`'s FIX 1 conservatively raises `ValueError`.

5. **Barrier Decomposition (`G3_Claim3`) & `t_q*` Discontinuity (Claim 8):**
   - Independently fuzzed **1,000 random real schedules × 5 barrier values** (`K ≤ 40`): `C_max(π, θ) = max(C_0(π), θ + D(π))` holds to **`max_err = 4.55e-13`**.
   - Reproduced exact `t_q*` discontinuity: on `s = (1, 1)`, `(0.25, 1.5, 1.5, 2, 2)`, raising `β_g` by `ε = 1e-12` leaves `C* = 9.0` unchanged to 12 digits while **collapsing `t_q*` discontinuously from `1.5` to `0.0`** — proving why real schedulers must compute the tolerant barrier `t_q*(η)` rather than exact `t_q*`.

6. **Systems Impact on Online RL Weight-Sync Engines (vLLM / SGLang ↔ FSDP / Megatron Trainer):**
   - Real RL trainers synchronize heterogeneous parameter shards (huge 1–2 GiB embedding / LM-head tensors mixed with 64–256 MiB dense/MoE layers and 1–4 MiB norms/biases) through a finite GPU staging ring (`M = 2 GiB`) while inference engines hit a quiescence barrier `τ` (draining in-flight KV decode steps).
   - In our independent 256-shard (`43.26 GiB`, `max_shard = 1.45 GiB`, `M = 2.0 GiB`) simulation:
     - **Fixed-slot double buffering (Variant F, `slot = M/2 = 1 GiB`) and greedy `M/2`, `M/3` chunking are literally INFEASIBLE** (cannot stage the `1.45 GiB` embedding/head tensor without tensor splitting!).
     - **1-shard-per-chunk** suffers **`+35.08%` excess makespan** (`2.585 s` vs exact DP `1.913 s`, solved in `19.4 ms`).
     - On Workload 2 (all shards `≤ 0.65 GiB`, `31.21 GiB` total): exact `k = 2` Variant V DP achieves **`1.366 s`** (within `2.55%` of the no-arena lower bound `1.332 s`), beating Variant F (`+0.44%`), greedy `M/2` (`+0.62%`), greedy `M/3` (`+3.07%`), and 1-shard/chunk (`+42.75%`).
   - Takeaway for RL weight-sync architectures: **use a Variable-Size Ring (Variant V) with `k = 2` exact DP (or `k = 3` only when small-chunk chains dominate)**, exploit `G3_Claim3` to delay consumer quiescence `t_q*(η)` so inference continues serving rollouts while early trainer shards gather, and recognize that out-of-order (non-FIFO) wire scheduling can shave another ~5% under tight byte caps + late barriers.

---

### 3.2 `THM-G2`, `THM-G4`, `THM-G8`: Interval-Sweep & Phase-Split BFD

Our independent script [`stress_p1_g2_g4_bfd.py`](file:///home/ubuntu/.gemini/antigravity-cli/brain/428ec3bb-c203-4b40-bd5c-82b526d49757/scratch/math_audit/p1_p2_sys/stress_p1_g2_g4_bfd.py) re-implemented `refRun`, `isRunAll`, and `psRunAll` directly from `Wave2/Statements/P1_BinPacking.lean` and cross-checked them against the compiled C++17 `g4_fast_bfd`, `g8_csr_is_bfd`, and a newly compiled C++17 `std::set` `O(N log N)` baseline:

1. **Bit-for-Bit Equivalence Across 21 Adversarial Suites:**
   - Tested heavy-tailed Zipf (`α ∈ {1.05, 1.3, 1.8}`), extreme bimodal (`{1..40} ∪ {C-40..C}`), `1/3 + 1/2` bimodal traps, exact-boundary weights (`{1, C/4, C/3, C/2±1, C-1, C}`), power-of-2 halving chains (`C = 2^m - 1`), and `KILL-G2-K6` worst-case `Θ(D log C)` families.
   - **21 / 21 suites:** exact record-for-record equality (`is_recs == ps_recs`) AND exact bin-for-bin equality across all 5 engines (`REF-BFD == IS-BFD == PS-BFD == C++ G4 == C++ G8`).

2. **All 11 BFD / Staging / Concurrency Kills Independently Reproduced:**
   - `KILL-G2-K1` (`C=9, [6,4,4,2,1]`): out-of-order bucket arrival requires `lo` ordering for bit-exact `bin[]` (though bin count & residual multiset are invariant).
   - `KILL-G2-K2` & `KILL-G8-5`: BFD ≠ FFD in assignment AND bin count in **both directions** (`2 vs 3` at `C=13`, `3 vs 2` at `C=16`, and `10 vs 11` rows on `LogNormal(C=32768, N=32)` — wasting 10% rows if FFD is substituted for BFD).
   - `KILL-G2-K3`: parallel run sweeps on one snapshot overfill bins (`11 > 10`) — consistent with P-completeness of BFD.
   - `KILL-G2-K4`: increasing one weight by `+1` (`9 → 10` at `C=27`, `25 → 26` at `C=39`) **decreases** BFD bin count `4 → 3` (non-monotone!).
   - `KILL-G2-K5`: sharp `binary32` residual horizon verified to the exact integer — on `C = 2^24 + 256` with `(1,8,7)` weights `[255]*65793 + [129, 128]`: **`N = 65,794` (`H = ⌊2^24/255⌋ + 1`) stays exact (1 bin, drifted residual `127` vs true `128`), while `N = 65,795` opens a spurious 2nd bin!**
   - `KILL-G2-K6` (High-Multiplicity Tightness up to `C = 2^60`): with the halving tail appended to the creation band, `IS-BFD == PS-BFD` attains:
     - `C = 2^20, J = 128, D = 147, T = 4,029`: `T/(D log₂(C+1)) = 1.3704` (`66.85%` of `D(2Λ+1)`),
     - `C = 2^30, J = 256, D = 285, T = 12,916`: `T/(D log₂(C+1)) = 1.5106` (`74.29%` of `D(2Λ+1)`),
     - `C = 2^40, J = 512, D = 551, T = 35,565`: `T/(D log₂(C+1)) = 1.6137` (`79.69%` of `D(2Λ+1)`),
     - `C = 2^60, J = 1024, D = 1083, T = 111,066`: **`T/(D log₂(C+1)) = 1.7092` (`84.76%` of `D(2Λ+1)`)** — proving the leading factor `2` in `T ≤ D(2Λ + 1)` is tight within 15%!
   - `KILL-G4-1` (`C=27, [23,22,18,6,4,2,2,2,1]`) & `KILL-G4-2` (`C=22, [18,15,5,2,2,1]`): single-run arrivals are unsorted and bucket pop keys decrease (`1, 0`), proving why THM-G4's fill-then-drain phase split + once-per-bucket adaptive sort is strictly necessary (no monotone Dial/radix queue suffices).
   - `KILL-G8-3`: Over `10^6` `N(0,1)/√128` draws, double rounding (`fp64 → fp32 → bf16`) disagrees with single rounding (`fp64 → bf16`) at rate `4.0e-6` (`4/10^6`), and `fp32`-product rounding at `2.0e-6`; exact subnormal witness `2^{-134} + 2^{-160}` rounds to `0.0` (double) vs `2^{-133}` (single).
   - `KILL-G8-4` & `KILL-G10-3`: `int32` CSR offsets wrap at `65,536 × 32,768`; relaxed atomic publish of `done` causes GCC/Clang `-O2` to hoist the load of `R` even on x86 TSO (must use `release`/`acquire`).

3. **Empirical Algorithmic Speedup (`C = 32,768`, Median of 3–5 Warm Runs, Bit-for-Bit Identical to `std::set` `O(N log N)` Baseline):**

| Scale `N` | Distribution | Bins | Records `T` | C++ `std::set` `O(N log N)` | C++ G8 (1T) | Speedup (1T) | C++ G8 (4T) | Speedup (4T) | State Machine `G4 / G8` (ms) |
| ---: | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :--- |
| `100,000` | `zipf_1.3` | 5,361 | 7,601 | 10.31 ms | 0.56 ms | **18.3×** | 0.42 ms | **24.4×** | 0.319 / 0.343 (1.08×) |
| `100,000` | `uniform_1..C/2` | 24,973 | 41,544 | 14.17 ms | 1.56 ms | **9.1×** | 1.00 ms | **14.2×** | 0.995 / 1.068 (1.07×) |
| `100,000` | `bimodal_seq` | 23,850 | 35,646 | 15.30 ms | 1.24 ms | **12.4×** | 0.91 ms | **16.8×** | 0.847 / 0.924 (1.09×) |
| `100,000` | `lognormal_seq` | 12,072 | 30,075 | 12.77 ms | 1.31 ms | **9.7×** | 0.89 ms | **14.3×** | 0.820 / 0.906 (1.11×) |
| `1,000,000` | `zipf_1.3` | 53,124 | 39,194 | 118.55 ms | 3.63 ms | **32.7×** | 2.33 ms | **50.9×** | 1.168 / 1.199 (1.03×) |
| `1,000,000` | `uniform_1..C/2` | 249,947 | 61,608 | 179.81 ms | 4.20 ms | **42.8×** | 1.90 ms | **94.5×** | 1.197 / 1.288 (1.08×) |
| `1,000,000` | `bimodal_seq` | 236,276 | 50,424 | 178.53 ms | 3.50 ms | **51.0×** | 1.80 ms | **98.9×** | 1.155 / 1.164 (1.01×) |
| `1,000,000` | `lognormal_seq` | 121,784 | 86,554 | 155.48 ms | 4.95 ms | **31.4×** | 2.55 ms | **61.0×** | 1.679 / 1.752 (1.04×) |

*(At `N = 10^6`, `C = 32,768`, every single run achieved bit-exact parity `np.array_equal(out_base, b_g8_1)` and `np.array_equal(out_base, b_g8_4)` with **31×–51×** single-thread and **51×–99×** 4-thread wall-clock speedups!)*

---

## 4. Deep Mathematical & Adversarial Audit — Paper P2 (`D1`, `D2`, `D3`, `D7`, `D8`, `D9`)

### 4.1 `THM-D1`: Streaming Exponential-Family Divergence Monoids

Our independent script [`stress_p2_d1_d3_monoids.py`](file:///home/ubuntu/.gemini/antigravity-cli/brain/428ec3bb-c203-4b40-bd5c-82b526d49757/scratch/math_audit/p1_p2_sys/stress_p2_d1_d3_monoids.py) tested all algebraic, analytic, and numerical guarantees of `THM-D1`:

1. **Monoid Associativity, Commutativity, Identity & Homomorphism (Including Fisher / Logit-Variance):**
   - Across **50 random binary merge trees and permutations** over ragged tiles `[1, 7, 13, 0, 128, 333, 0, 512, 1024, 2078]` (including empty tiles!) with logits in `[-80, +80]`:
     - Single-law stabilized excess-mass centered-moment monoid `Option(m, s', t₁, t₂)` (for CE/LSE, Shannon Entropy `H`, Mean `E_p[z]`, and Fisher/temperature-sensitivity Variance `Var_p(z) = E_p[(z - E_p z)²]`): **`max rel err = 1.04e-15`**.
     - Under a huge constant logit shift `z ~ 10^6`, the centered `(t₁, t₂)` monoid achieves **`0.00` error** on `Var_p(z) = 0.313706878338`, whereas naive raw moments `E[z²] - (E[z])²` suffer **`1.38e-5`** catastrophic cancellation!
     - Paired stabilized monoid for KL, Reverse KL, Jeffreys, `α`-affinity / Rényi / Tsallis, Geometric-mean JS, and Entropy-weighted KL: **`max rel err = 8.16e-15`** across all 50 random trees.

2. **Exact Shift Stationarity & Pilot Identity (`P2_JSDShiftStationarity`, `P2_PilotIdentity`):**
   - Verified `0 ≤ JSD_λ(p, q) - J(s') ≤ (s' - s)² / 8` across `s' - s ∈ [-3, +3]` (max ratio `0.3380` on random Gaussian logits), and confirmed **exact sharpness of the `1/8` constant** at `p = q, λ = 1/2`: `(JSD - J(s + 10⁻⁴)) / (10⁻⁸ / 8) = 1.00000002` (since `J''(s) = -λ(1-λ) = -1/4`).
   - Verified `∑ p_i φ(y_i - x_i + c) = KL(p‖q) + φ(c - s) ≥ KL(p‖q)` to `< 1e-11` across `c ∈ [-2, 3]`.

3. **80-Digit `mpmath` Proof of Unbounded Stacked Rank (`P2_JSDRationalLinearIndependence` & `Q4_PointwiseRankFourAndStackedSeparation`):**
   - Evaluated `det[jsdH(d_i - s_j)]` at 80 decimal digits:
     - `n = 4`: `|det| = 4.51593 × 10⁻⁸ ≠ 0` → rank `4`
     - `n = 8`: `|det| = 2.83124 × 10⁻²² ≠ 0` → rank `8`
     - `n = 12`: `|det| = 2.01568 × 10⁻³⁷ ≠ 0` → rank `12`
   - Directly certifies that no fixed-`k` 1-round/1-pass smooth protocol can compute exact `JSD_{1/2}` (while the geometric singular-value decay explains why `ε`-approximate 1-pass JSD works in practice).

---

### 4.2 `THM-D3` & `THM-D7`: Extreme-Vocab (`V = 200,058`), Extreme-Range (`[-100, +100]`), Multi-Shard (`TP = 2, 4, 8`) Stress Test & Catastrophic Cancellation

1. **Overflow Immunity & Multi-Shard TP Exactness (`V = 200,058`, logits `[-100, +100]`, ragged `TP ∈ {2, 4, 8}` + all-`-∞` masked shard):**
   - **Naive single-pass unshifted LSE:** immediately overflows to **`+inf`** in both `FP32` (`e^{99.75} > 3.4×10^{38}`) and `FP16` (`> 65504`).
   - **Unguarded max-shift (`KILL-D3-1` / `KILL-D7-5`):** immediately poisons the entire row with **`NaN`** (`exp(-inf - (-inf))`) whenever an empty or all-`-∞` vocabulary-masked shard is present.
   - **`THM-D3` Guarded Folded Max-Shift + Universal 2-Round `2+2`-Scalar Protocol (`JSD_{1/2}` value + ALL `200,058` local coordinate gradients, 0 extra rounds):**
     - `FP32`: `JSD rel_err ≤ 2.44e-8`, `grad L2 rel_err ≤ 6.66e-8`, `TP={2,4,8}` spread `1.04e-9`.
     - `BF16 → FP32 acc`: `JSD rel_err ≤ 1.33e-8`, `grad L2 rel_err ≤ 9.49e-8`, `TP={2,4,8}` spread `3.36e-10`.
     - `FP16 → FP32 acc`: `JSD rel_err ≤ 2.49e-8`, `grad L2 rel_err ≤ 1.08e-7`, `TP={2,4,8}` spread `7.42e-10`.

2. **Two-Pass Optimal Shift vs Naive Canonical & Shifted Pilot KL (`V = 200,058`, BF16 Engine — `KILL-D1-K2`, `KILL-D1-K3`):**

| Regime (`V = 200,058`, BF16 engine) | Exact KL | Canonical Max-Shift Rel Err (`KILL-D1-K2`) | Pilot `c=0` Rel Err (`KILL-D1-K3`) | Two-Pass Optimal Shift `c = ŝ` Rel Err | Accuracy Gain (2-Pass vs Canon) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| Softcap close (`shift=0.35, ε=0.015`) | `6.410e-4` | `3.99e-2` | `9.43e-2` | **`6.26e-4`** | **64×** |
| Softcap very close (`shift=0.35, ε=0.003`) | `5.815e-4` | `6.19e-2` | `1.00e-1` | **`1.75e-3`** | **35×** |
| Post-cap logit shift (`y = x + 4.0 + 0.01n`) | `5.438e-4` | `1.34e-2` | **`1.67e+1` (1,670%!)** | **`7.29e-4`** | **18×** (and **22,900×** vs `c=0`!) |

3. **Shannon Entropy Catastrophic Cancellation (`KILL-D7-4`, `V = 200,058`, `FP32`, `TP = 8` Ragged Shards):**

| Logit Gap `z_max - z_tail` | Exact `H_true` | Naive `LSE - ∑ p_i z_i` (FP32) | Naive Rel Err | `THM-D7` Excess-Mass Monoid (`TP = 8`) | `D7` Rel Err | Gain |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `29.0` | `1.526717e-6` | **`0.000000e+0`** | **`1.00e+0` (100% lost!)** | `1.526717e-6` | **`2.79e-7`** | **3,580,000×** |
| `25.0` | `7.224114e-5` | `7.057190e-5` | `2.31e-2` | `7.224113e-5` | **`2.26e-7`** | **102,000×** |
| `20.0` | `8.656289e-3` | `8.655548e-3` | `8.56e-5` | `8.656289e-3` | **`7.80e-8`** | **1,100×** |
| `18.0` | `5.772194e-2` | `5.772209e-2` | `2.68e-6` | `5.772193e-2` | **`9.53e-8`** | **28×** |
| `12.0` | `7.418638e+0` | `7.418638e+0` | `3.40e-8` | `7.418638e+0` | **`3.40e-8`** | `1.0×` |

4. **Confident Softcapped CE & Softcap Derivative Saturation (`KILL-D3-4` & `KILL-D7-3`, `τ = 30`, `V = 200,058`):**
   - Confident row (`x_0 = 150`, `x_{j≠0} = 7`, `CE_true = 1.817874e-5`):
     - Naive BF16 stored `(m, s)` gives `CE = 2.723872e-3` → **`rel_err = 149` (`38,100 u`)**!
     - Excess-mass `log1p(s')` in BF16 gives `CE = 1.811965e-5` → **`rel_err = 3.25e-3` (`0.83 u`)** (**45,800× more accurate!**).
   - Softcap derivative `dz/du = sech²(u/τ)`:
     - Computing `1 - (z/τ)²` from stored `z` collapses to exact **`0.0`** at `x = 150` in BF16 (vs true `1.8158e-4`) and at `x = 300` in FP32 (vs true `8.2446e-9`), proving why `THM-D7` stages **pre-cap** logits `u` and computes `4 e^{-2|u/τ|}/(1 + e^{-2|u/τ|})²`.

### 4.3 Family D Top-K Distillation Extensions (`THM-D2`, `THM-D8`, `THM-D9`)

- `THM-D2` establishes the exact `(K+1)`-bucket lower bound (data-processing inequality), proves the universal `f`-independent optimal tail reconstruction under cap/floor constraints is `clip(λ p_T, ℓ, c)` (water-filling KKT), proves uniform tail is minimax over permutation-invariant convex losses, and identifies the exact anti-sorted vertex maximum (perspective submodularity).
- `THM-D2 §7` & `THM-D8` expose a universal bug in production distillation frameworks (`verl`, TA-OPD, LFM2): computing teacher tail mass as `ε = 1 - ∑_I q_i` in FP32 suffers `2.6e-2` error at `ε = 1e-5` and becomes **non-finite (`ε̂ ≤ 0`) at `ε ≤ 1e-7`**; shipping `log Z_tail^q` directly (`2K + 2` scalars/row, 1008× less wire than dense logits) maintains `≤ 1.5e-6` relative error down to `ε = 4e-10`.
- `THM-D9` fuses the certified top-`mc` water-filling solver inside the `≤ 192 KiB` SRAM fused head (bitwise identical to `D8` when unclipped; 100% certificate hit rate on no-floor families; pooled `ℓ2` gradient error vs true teacher cut to `0.39–0.64×` of `D8`).

---

## 5. Forensic Audit Findings & Minor Discrepancies Uncovered

Line-by-line cross-referencing of Lean, Vault, `certificates.json`, and tests surfaced **7 concrete findings**:

1. **Broken `vault_source_file` path in `certificates.json` for `THM-G3` (metadata fix):**
   Lines 271, 292, 314, 335 of `/home/ubuntu/halo-scratch/formal_spine/halo_lean_unified/certificates.json` list `THM-G3-weight-sync-arena-makespan.md`, which does not exist; the actual vault file is `THM-G3-arena-ring-schedule.md`.
2. **Missing middle bridge in `Wave2/Statements/P1_BinPacking.lean`:**
   `P1_BinPacking.lean` defines `expandRecord` / `expandRecords` (lines 64–68) but never references them in any of the 4 specs! Currently `P1_RunSweepEquiv` proves `refRun = sweepRun` (item-level) and `P1_PhaseSplitEquiv` proves `psRunAll = isRunAll` (record-level), leaving the ~80-line bridge `expandRecords (isRunAll C runs 0 ⟨0,[]⟩).1 = refRunAll C runs []` formalized on paper (Vault Lemma 2) and fuzz-tested (`500k+` cases) but not yet linked in Lean.
3. **Minor constant difference in `P1_RecordBound` (Lean vs Vault):**
   Vault `THM-G2` proves `T ≤ D(2 log₂(C+1) + 1)` over `ℝ`; Lean proves `T ≤ D(2 · Nat.log 2 (C+1) + 2)` over `ℕ`. Because `Nat.log 2` is floor, Lean's bound is tighter than Vault's whenever `{log₂(C+1)} > 0.5` and looser by at most `+D` when `C + 1 = 2^m`; applying `log_halve` to `sp1` inside `PF_pot` could tighten Lean's `+2` to `+1` (`D(2⌊log₂(C+1)⌋ + 1)`).
4. **Hardcoded `/workspace/claude-work/verify` paths in kill snippets:**
   `KILL-G3-F1-alpha-zero-crash.md:34` and `KILL-D3-4-softcap-ce-bf16-relative.md:18` hardcode the old Docker mount path, causing `test_thm_g3_arena_ring_schedule.py::test_g3_kill_files_reproduce[KILL-G3-F1]` to fail off-container unless `PYTHONPATH=verify` is exported.
5. **Residual conservative rejection in `g3_fluid_ref.py` (`KILL-G3-F1`):**
   FIX 1 rejects *all* `α_w = 0` instances with `ValueError`, including barrier-mode instances where `r > (b_g - β_w)^+ S` attains an exact finite-`K` optimum (e.g., `(10, 1, 0, 2, 1)` attains `C* = 21` at `K = 4`).
6. **Non-FIFO wire suboptimality holds already at `k = 2` (`G3_Claim1`):**
   The Lean witness `nonFifoWitness` (`74` vs FIFO `≥ 78`) never exceeds `2` simultaneously alive chunks (`max_alive_slots = 2 ≤ 3`), strengthening the practical takeaway: double-buffered rings are already strictly non-FIFO-suboptimal under tight byte caps + barriers.
7. **Missing `numba` in `/home/ubuntu/halo-cpu-venv`:**
   Prevents `test_thm_g6_precision_remat_planner.py` and `test_thm_g9_exact_band_closure.py` from collecting out of the box (though all 10 unit/kill tests pass under a pure-Python no-op `numba` shim).

---

## 6. `THM-G1` Deep Analysis & Prioritized Wave 4 Lean Formalization Roadmap

### Is `THM-G1` (Prefix-Constrained Remat DP) a Prime Wave 4 Lean Target? — **YES: UNEQUIVOCAL PRIORITY #1**

1. **Flagship Production Impact (`opt-inkling`):**
   - `THM-G1` directly powers `HALO_INKLING2_SELECTIVE_GC` in `opt-inkling` (`1.7858×` official H200 speedup), saving **`-12.8 to -28.3 GiB` peak HBM** on max-batch configurations (`4k×5`: `136.6 → 108.3 GiB`, `8k×2`: `119.2 → 106.4 GiB`) and **unlocking `32k×1` (`103.4 GiB`) where baseline OOMs (`> 140.4 GiB`)**.
   - Certifying `THM-G1` in Lean closes the most prominent gap between Halo's production wins and `halo_lean_unified`.

2. **Exceptionally Clean Formalization Structure (High Proof-to-Effort Ratio):**
   Claims 1–5 are 100% pure discrete order theory, `List`/`Finset` combinatorics, and elementary arithmetic (zero brittle IEEE rounding proofs required!):
   - **`G1_TimelineLemma` (Claim 1 + `KILL-G1-K8`):** Under `(A0)` (`a_i(y) ≥ m_i(y)` and phase-independent `U_i`), prove `eventPeak(y) = max_i (U_i + P_{i-1}(y) + a_i(y_i))` by `List` induction, plus constructive kernel-decidable refutations showing necessity of both clauses (`m=[1,5], a=[1,3]` gives formula `4` vs true peak `6`; phase-dependent `U` gives `20` vs `10`).
   - **`G1_ParetoDPOptimality` (Claim 2 + Claim 3):** Exact principle of optimality for componentwise-dominance-pruned `(P, E, c)` Pareto sets `S_i`, plus exact cardinality bound `|S_i| ≤ ∏_k Nat.choose (n_k + 2) 2` for fixed class count `K`.
   - **`G1_MonotoneThresholdAndNecessity` (Claim 4 + Claim 5 + `KILL-G1-K1..K7`):** Adjacent same-class inversion swap proof establishing optimal `R…R Q…Q X…X` threshold form under `(H1, H2, H3)` AND under `(H1, H2', H3)` + closed-form `n* = min(N, (M - a(X))/s + 1)`, paired with constructive `decide` refutations proving necessity of every hypothesis (`K1` without `H3`, `K2` without `H2`, `K3` without `H1`) and optimality refutations of density greedy (`K4`), largest-recompute-first (`K5`), non-nested optimal sets (`K6`), and LP rounding (`K7`, integrality gap `4/3`).
   - **`G1_PrecisionBudgetSeparation` (Claim 6 + `KILL-G1-P1`):** Linearized variance additivity `E[‖∑ A_i d_i‖²] = ∑ ε_i²` for zero-mean uncorrelated stage errors vs exact `√(N n)` coherent violation witness under round-to-nearest (`768×` squared error on `N=12, n=64`).

### Complete Ranked Wave 4 Lean Target Roadmap (Papers P1 & P2)

| Priority | Target Module | Vault IDs | Core Specs to Formalize | Est. Effort | Impact |
| :---: | :--- | :---: | :--- | :---: | :--- |
| **1** | `Wave4/R1_RematDP.lean` | `THM-G1`, `THM-G6` | Timeline Lemma + `K8`, Pareto DP optimality + `∏ C(n_k+2,2)` bound, Monotone Threshold `R…Q…X` + `K1..K7` constructive refutations, `G6` Lagrangian weak duality `L(μ) ≤ OPT` + tight certificate `T - L(μ*) = μ*(E_max - E)` + `KILL-G6-1` gap (`3 > 8/3`) & `KILL-G9-1/G9-3`. | Medium (~650 LOC) | Certifies `opt-inkling`'s `-28.3 GiB` / `32k×1` flagship engine & completes Paper P1 combinatorial pillar. |
| **2** | `Wave2/P1_BinPacking.lean` *(extension)* | `THM-G2`, `THM-G4` | Close the `expandRecords (isRunAll C runs 0 ⟨0,[]⟩).1 = refRunAll C runs []` bridge theorem + tighten `P1_RecordBound` `+2 → +1` + fix `certificates.json` `THM-G3` path. | Small (~120 LOC) | Makes Paper P1's `REF-BFD = PS-BFD` equivalence 100% end-to-end unbroken in Lean! |
| **3** | `Wave4/R2_FusedEntropyAndTopK.lean` | `THM-D7`, `THM-D2` | Excess-mass centered entropy monoid `(m, s', t)` associativity/commutativity/non-negativity (`H = log1p(s') - t/(1+s')`) + Grönwall relative bound `H(ẑ)/H(z) ∈ [e^{-2Δ}, e^{2Δ}]`; `THM-D2` `(K+1)`-bucket DPI lower bound, universal `f`-independent water-filling `clip(λp, ℓ, c)` KKT optimality, uniform minimax theorem, and anti-sorted vertex max via submodularity. | Medium (~550 LOC) | Completes Paper P2's fused-head & top-K distillation formal spine (`THM-D1, D2, D3, D7`). |
| **4** | `Wave4/R3_Float32BFDHorizon.lean` | `THM-G2` Claim 7(b) | Formalize Lemma C1 + Floor Lemma proving sharp `N ≤ ⌊2^p/(2^s - 1)⌋ + 1` (`65,794`) exactness horizon for `binary32` residuals on `(1,8,7)` weights + `N = 65,795` counterexample (`KILL-G2-K5`). | Medium (~450 LOC) | Unique cross-bridge between Paper P1 (bin packing) and Paper P3/P5 (IEEE rounding). |

---

## 7. Artifact Index (All Scratch Outputs)

- Report: [`REPORT.md`](file:///home/ubuntu/.gemini/antigravity-cli/brain/428ec3bb-c203-4b40-bd5c-82b526d49757/scratch/math_audit/p1_p2_sys/REPORT.md)
- Independent `THM-G3` stress test: [`stress_p1_g3_ring.py`](file:///home/ubuntu/.gemini/antigravity-cli/brain/428ec3bb-c203-4b40-bd5c-82b526d49757/scratch/math_audit/p1_p2_sys/stress_p1_g3_ring.py)
- Independent `THM-G2/G4/G8` stress test & C++ benchmark: [`stress_p1_g2_g4_bfd.py`](file:///home/ubuntu/.gemini/antigravity-cli/brain/428ec3bb-c203-4b40-bd5c-82b526d49757/scratch/math_audit/p1_p2_sys/stress_p1_g2_g4_bfd.py)
- Independent `THM-D1/D3/D7` monoid & `V=200,058` sharded stress test: [`stress_p2_d1_d3_monoids.py`](file:///home/ubuntu/.gemini/antigravity-cli/brain/428ec3bb-c203-4b40-bd5c-82b526d49757/scratch/math_audit/p1_p2_sys/stress_p2_d1_d3_monoids.py)
- Pytest logs: [`pytest_d.log`](file:///home/ubuntu/.gemini/antigravity-cli/brain/428ec3bb-c203-4b40-bd5c-82b526d49757/scratch/math_audit/p1_p2_sys/pytest_d.log), [`pytest_g.log`](file:///home/ubuntu/.gemini/antigravity-cli/brain/428ec3bb-c203-4b40-bd5c-82b526d49757/scratch/math_audit/p1_p2_sys/pytest_g.log)
