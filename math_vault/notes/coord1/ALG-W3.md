# ALG-W3 — independent derivations and binary64 references for A11, A9, D8 (alg-w3, coord1 wave 3)

Scratch: `scratch/coord1/alg-w3/`. Suite: `OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 python -m pytest -q scratch/coord1/alg-w3/test_alg_w3.py`
→ **24 passed, 6.5 s**. Everything is binary64 unless stated otherwise. Complex-step uses step 1e−30 on every coordinate of every
input. Seeds are fixed in the scripts.

| file | content |
|---|---|
| `scanref.py` | per-step scan oracle with **per-segment** initial states `h0_b` and final states (complex-safe); generic chunked forward/adjoint over *programs of pieces* (block-diagonal masks, per-piece carries, segmented prefix sums); `make_pieces` (absolute / segment-aligned), `make_programs` (absolute / single / greedy with alignment), `live_tile` (skip predicate); optional provider/consumer hooks (fusion) |
| `a11_bitwise.py` | impl/a8 kernels, monkeypatched in-process only: GEMM engine (`blas` or a deterministic MMA-16 model), segmented cumsum on/off, a-zeroing on/off; packed layouts vs per-row runs |
| `a11_tiles.py`, `a11_tiles.out` | skip predicate checked against brute force; live-area table |
| `a9_fused.py` | independent masked conv; composite oracle; `Fused` (per-program recompute from xBC + K−1 halo rows, per-program conv adjoint, halo scatter) |
| `a9_bitwise.py` | impl/a9 vs unfused impl/a3 → impl/a8 → impl/a3 in the (1,8,7) engines; tap-ordered halo epilogue |
| `d8_ref.py` | direct (complex-safe) head loss; two-pass streamed head with `K + 2` scalars; clipped-tail value |
| `d8_symbolic.py` | SymPy identities and 80-digit mpmath checks (prints `ALL OK`) |
| `d8_pass2_forms.py(.out)`, `d8_cells_check.py(.out)` | binary32 study of the pass-2 formulations and of the S_Q handling; impl/d8 `_cells` isolated |

## Summary

| # | statement | status |
|---|---|---|
| A11.1 | Any partition of the packed stream into programs of pieces (piece = rows of one segment inside one program) computes the same function and adjoint. This covers absolute A8 chunks, segment-aligned chunks, and grouped block-diagonal programs, and holds with per-segment `h0_b` and per-segment final-state cotangents `Φ_b` | **PROVED** (§A11.2); **VERIFIED**: 4 partitions vs oracle ≤ 8.9e−16, all 8 cotangents vs complex-step ≤ 2.8e−15 |
| A11.2 | Segment-aligned chunks: state passing only within a segment. Retained boundary states are `Σ_b (⌈ℓ_b/C⌉ − 1)`. If every segment has `ℓ_b ≤ C`, K1/K2/K4/K5 vanish (nothing retained, nothing passed) | **PROVED** |
| A11.3 | Bitwise packed = per-row: necessary and sufficient conditions (op-sequence lemma). In particular, offsets inside grouped programs must be ≡ 0 mod 32 for a8's tiles, and the decay prefix sums must restart per piece | **PROVED** (sufficiency); **VERIFIED** (0 mismatches when the conditions hold; counterexamples for each violated condition) |
| A11.4 | The sub-tile skip predicate is exact | **PROVED**; **VERIFIED** on 333,040 tiles |
| A11.5 | impl/a11 (fp64) = independent reference; its "per-row bit for bit" claim holds against per-row runs with the **same segment-local bounds**, not against a8's default zero-padded per-row runs | **VERIFIED** |
| A9.1 | The fused backward (per-chunk conv adjoint + K−1 halo rows scattered to chunk q−1 / X0) equals the unfused composition THM-A3∘THM-A8, for any chunking including chunks shorter than K−1 | **PROVED**; **VERIFIED** vs complex-step ≤ 1.3e−15, K ∈ {2,4,5} |
| A9.2 | A chunk that starts a segment has halo cotangent exactly 0 and reads no halo data (select masks) | **PROVED**; **VERIFIED** (exact zeros; NaN in other segments' rows does not leak) |
| A9.3 | Exact recompute MACs: K·(3HP + 6GN) = 3K·D_c per token with per-kernel channel subsets. Extra over the stored-u unfused block: 2K·D_c (+K(HP + GN) without retained states) | **PROVED** (count) |
| A9.4 | Bitwise vs unfused: forward y iff the unfused path gives the scan u in the engine dtype. Backward xBC-bar differs only on the K−1 rows before each chunk start; a tap-ordered halo epilogue makes it bitwise | **VERIFIED** |
| A9.5 | impl/a9 (fp64) = independent reference | **VERIFIED** (rel. ≤ 1e−15) |
| D8.1 | `Σ_c Q_c φ(log P_c − log Q_c) = S_Q·KL(Q̄‖P̄) + S_Q·φ(log S_P − log S_Q)`; `= KL(Q‖P)` when S_P = S_Q = 1 | **PROVED** (SymPy) |
| D8.2 | Exact cotangent of the φ-form loss: `dz_j = S_Q p_j − q̂_j` (student-shaped tail), with stable coefficients; through the softcap into h, W, b | **PROVED** (SymPy M=5; 80-digit mp.diff 3e−81); **VERIFIED** (complex-step 3e−16) |
| D8.3 | Centred form `t_c = δ_c − log Σ_c Q_c e^{δ_c}` is exact for any Z_q. Evaluating it with log1p needs the (S_Q − 1) term. S-consistent coefficients are first-order insensitive to errors in S_Q − 1 | **PROVED**; **VERIFIED** |
| D8.4 | Pass 2 needs `K + 2` scalars (lse, κ_T, c_I) in the **select** form. The dense `κ_T p` + sparse-correction variant is 10²–6·10⁴× less accurate | **PROVED** (reduction); **VERIFIED** (binary32) |
| D8.5 | ε = 0 limit: tail term → p_T, κ_T → S_Q (impl/d8 before 04:28 returned KL + log(1 − p_T); fixed after my message, regression test added) | **PROVED**; **VERIFIED** |
| D8.6 | Clipped student tail: gradient p − q* (Danskin); value and gradient both in pass 2; `K + 4` scalars | **PROVED**; **VERIFIED** (complex-step through λ(z), 17 capped coordinates, 1.1e−16) |
| D8.7 | log Z_q is derivable as LSE(y_I, log Z_tail) in binary64: the wire drops to 2K + 1 scalars and S_Q − 1 = O(1e−16) | **PROVED**; **VERIFIED** |
| — | Relative error of the value O(u32) uniformly in ε | ε-uniformity follows from D8 Lemma P (§D8.5). The ε sweep belongs to hunt-w3 / prec-w3; not repeated here |

---

## A11 — segment-aware chunking

### A11.1 Setting
This is THM-A8 §1 per sequence, with segments `[o_b, o_{b+1})` given as contiguous runs. *Per-row semantics:* `H_{o_b − 1} := h0_b` and
`γ_{o_b} = e^{a_{o_b}}`. With `h0_b = 0` for b ≥ 1 this is exactly A8's packed semantics: a zero state is reset or not to the same
value, and `ā_{o_b} = γ⟨Λ, h0_b⟩ = 0` (a8 forces 0). A **piece** is a maximal row range of one segment inside one program. A
**program** is ≤ C rows holding consecutive pieces at offsets `o_p` (pads between them carry nothing).
* absolute (A8): programs are `[kC, (k+1)C)` and pieces are their intersections with the segments;
* segment-aligned (A11): pieces are `[o_b + kC, min(o_b + (k+1)C, o_{b+1}))`. Either each piece gets its own program
  (impl/a11 `segment_bounds`) or consecutive pieces are grouped greedily, optionally at aligned offsets.

### A11.2 Theorem (equivalence, forward and adjoint) — PROVED
Inside piece p (rows s..e) define, with the prefix sum **restarted at s**, `S_i = Σ_{k=s}^{i} a_k`:
`L_ij = [i ≥ j] e^{S_i − S_j}`, `d_i = e^{S_i}`, `le_j = e^{S_e − S_j}`, `δ_p = e^{S_e}`. No segment mask is needed inside a piece.
For a program, `L_prog = ⊕_p L^{(p)}`, i.e. `[pid_i = pid_j]` (block-diagonal); d and le are concatenated. Carries `Hin_p`, `Lin_p` are
per piece:

    Y_i = Σ_j (L∘G)_ij Δ_j x_j + d_i C_i^T Hin_{p(i)},          Hout_p = δ_p Hin_p + Σ_{j∈p} le_j B_j (Δ_j x_j)^T,
    X̃̄_j = Σ_i M_ij Ȳ_i + le_j Lin_{p(j)}^T B_j,   C̄_i = Σ_j N_ij B_j + d_i Hin_{p(i)} Ȳ_i,   B̄_j = Σ_i N_ij C_i + le_j Lin_{p(j)} X̃_j,
    ā_k = Σ_{i≥k>j} W_ij + Σ_{i≥k, p(i)=p(k)} wH_i + Σ_{j<k, p(j)=p(k)} wL_j + δ_{p(k)}⟨Lin_{p(k)}, Hin_{p(k)}⟩,
    Lout_p = Σ_{i∈p} d_i C_i Ȳ_i^T + δ_p Lin_p,
    Hin_{b,0} = h0_b, Hin_{b,k} = Hout_{b,k−1};   Lin_{b,last} = Φ_b, Lin_{b,k−1} = Lout_{b,k};   h̄0_b = Lout_{b,0}.

*Proof.* The packed operator with resets is the direct sum of the per-segment operators (THM-I2). On each segment, THM-A2 Thm 3 +
Thm 5 holds for an arbitrary (ragged) chunking. The pieces of one segment are such a chunking, with carries passed along the
segment. A grouped program computes `M_prog X = ⊕_p M^{(p)} X^{(p)}` because cross-piece entries of L are exact zeros. In the
rectangle term a nonzero `W_ij` with `i ≥ k > j` forces `p(i) = p(k) = p(j)`, since pieces are contiguous intervals. So the global
rectangle sum restricted to the program equals the per-piece one. The wH/wL sums and the δ⟨Lin, Hin⟩ term must be **segmented per
piece** whenever more than one piece of a program carries state. Under a8's convention (carry-in only to the first segment through
`d = [σ = σ_{s−1}]`, carry-out only from the last through `le = [σ = σ_e]`) the masks make the unsegmented sums correct. ∎
**Verified:** `test_a11_partitions_equal_oracle_and_complex_step` covers aligned/single, aligned/greedy, aligned/greedy-align-4 and
absolute, with C = 8, lengths [5,13,1,8,3,9], per-segment `h0_b` and `Φ_b`. Forward ≤ 8.9e−16; x, dt, A_log, B, C, dt_bias, D, h0s vs
complex-step ≤ 2.8e−15.

### A11.3 Carries when chunks never straddle segments — PROVED
A program that starts segment b has `d ≡ 0` and `δ = 0` in a8's masks (or carry-in `h0_b` in the per-row form). Hence `Hout = local`
and `Lout = 0 + 0·Lin`, so state and costate chains decompose into independent per-segment chains.
* Retained boundary states (`retain_states=True`): `Σ_b (⌈ℓ_b/C⌉ − 1)` instead of `⌈T/C⌉`.
* If every `ℓ_b ≤ C`: no program has a carry-in or a needed carry-out. K1, K2, K4 and K5 are skipped; only K3 and K6 run. Retained
  state is 0 and the only cross-program dependency is gone.
* Per-segment final states (prefix caching) need K1 restricted to each segment's last piece (`Σ_b ℓ_last N P` MACs per head). Per-segment
  `h0_b` enters through `d^{(p)}` of the first piece. A8's packed impl offers neither; the reference does both (tested).
* Side effect (observed in my reference, not in a8): single-piece programs cannot leak a NaN from another segment, because no straddling
  tile exists. In my test NaN rows in two segments left every other segment's y and xBC-bar finite.

### A11.4 Bitwise packed = per-row — conditions PROVED, VERIFIED
*Op-sequence lemma* (ALG-I §3.1): per-element outputs are bitwise equal iff the same IEEE operations run on bitwise-equal operands.
Exact-zero insertions are neutral when the reduction structure does not depend on length. For a token of piece p, the packed
sequence equals the per-row sequence iff:
* **(B1)** piece boundaries sit at the same offsets from the segment start (multiples of C). Segment-aligned chunking gives this; absolute
  chunking does not.
* **(B2)** the decay prefix sums restart at the piece start, with the same treatment of the first token's `a` (zeroed in both runs, as
  a8 now does with `h0 is None`, or in neither).
* **(B3)** every reduction over the token index is placed identically. In a grouped program this means offset `o_p ≡ 0 mod W`, where
  `W = lcm(token-dimension tile widths, MMA k-step) = lcm(BN_FWD 32, BN_BWD 16, 16) = 32` for a8. It covers K3's column-tile partial
  sums, K6's row contractions, the `ā` tile sums and the GEMM k-groups.
* **(B4)** the same chunk *shape* is used in both runs. A ragged last chunk executed as shorter tiles is a different op sequence from a
  zero-padded full tile.
* **(B5)** cross-piece entries are exact zeros from finite operands (sign of zero aside; `==` comparisons).

Cross-token reductions (`dt_bias`, `A_log`, `D` gradients; conv `w̄`, `c̄b`) are bitwise only with a segment-anchored reduction tree.
They are not covered here.

Measured (`a11_bitwise.py`; L = [37,150,5,90,128,1,40,64,33,3,17,256,70], C = 128; mismatches in y / x / dt / B / C):

| packed schedule | per-row reference | bf16x1 MMA-16 | bf16x1 BLAS | bf16x2 MMA-16 |
|---|---|---|---|---|
| impl/a11 `segment_bounds` (1 piece / program, ragged) | same segment-local bounds | **0** | **0** | **0** |
| `segment_bounds` | a8 default (zero-padded to C) | 0/0/2/0/0 | 64/0/2/0/0 (3.7e−8) | — |
| layout, 1 piece / C-row program | zero-padded | **0** | **0** | **0** |
| layout, greedy, offsets ≡ 0 mod 32 | zero-padded | **0** | **0** | **0** |
| layout, greedy, offsets ≡ 0 mod 16 | zero-padded | y 4 | y 49 | y 30 |
| greedy dense (any offset) | either | 244/426/337/431/589 (7.5e−8) | 370/0/206/0/594 | 323/428/337/423/785 |
| greedy mod 32 **without segmented cumsum** | zero-padded | dt 18 | dt 18 | 7/15/22/2/5 |
| absolute chunks (A8) | either | ≈2000/3063/1475/4090/3613 (5.6e−4) | similar | similar |

A tiny-segment set (40 ones + lengths up to 129) gives the same pattern. One exception: offsets ≡ 0 mod 16 suffice under MMA-16 when
every piece has ℓ ≤ 16, because the piece fits in one k-group. They do not suffice under BLAS (11 y mismatches).

### A11.5 Skip predicate — PROVED, VERIFIED
In a program with piece ids `pid` (−1 for pads) and b×b tiles, tile (I, J) contains a nonzero of L∘G iff either
* `J = I` and the tile has a real row, or
* `J < I` and `pid[last col of J] = pid[first row of I] ≥ 0`.

*Proof.* Pieces are intervals. A piece meeting J (entirely left of I) and I must contain every row between them, in particular the last
column of J and the first row of I. ∎ `a11_tiles.py` checks it against brute force on 333,040 tiles (aligns 1/8/16/32, b ∈ {16,32}).
Skipped tiles contribute exact +0, so skipping is bitwise neutral.

Live area (b² × live tiles, summed over programs; C = 128):

| lengths | live entries Σℓ_p(ℓ_p+1)/2 | absolute (progs, C² area) | 1 piece/prog, b=32 skip | greedy mod-32, b=32 | greedy dense, b=16 |
|---|---|---|---|---|---|
| dense 8192 | 5.28e5 | 64, 1.05e6 | 64, 6.55e5 | 64, 6.55e5 | 64, 5.9e5 |
| uniform[1,256] ×64 | 4.30e5 | 63, 1.03e6 | 92, 6.44e5 | 83, 6.44e5 | 81, 5.3e5 |
| lognormal med 48 ×128 | 3.44e5 | 64, 1.05e6 | 142, 6.07e5 | 90, 6.07e5 | 81, 4.75e5 |
| tiny[1,8] ×1024 | 1.51e4 | 36, 5.9e5 | 1024, 1.05e6 | 256, 1.05e6 | 37, 1.25e5 |

Bitwise grouping (mod 32) wastes up to 31 rows per piece. For tiny segments it is worse than absolute chunking. Dense grouping recovers
4.7× over absolute (37 programs) but is only rounding-level equal to per-row. **This is a real choice between bitwise reproducibility
and work for tiny segments.**

### A11.6 Cross-check of impl/a11 (04:10 and 04:34 versions)
`test_a11_impl_matches_independent_reference` covers both schedules, fp64, L = [37,150,5,90,1,2,40], C = 32; all cotangents < 1e−12.
The suite passes against both versions. The bitwise claim holds with the per-row reference defined as a8 on the row with the same
segment-local `bounds` (verified, 0 mismatches). It is **false against a8's default zero-padded per-row run** (B4: 64–125 y mismatches
under BLAS, 2–26 dt under MMA-16, from ragged last tiles: shorter GEMMs and a shorter `np.sum` in the `ā` tile sum). The 04:34
docstring now says "per-row run with the same chunk rule", which is correct. Alternatively, ragged chunks can run as predicated
full-width tiles, as hardware does; then both references agree.

---

## A9 — fused K-tap conv + chunk scan

### A9.1 Theorem — PROVED, VERIFIED
`xe = (X0; xBC)`, `se = (seg0; seg)`, `v_t = cb + Σ_k [se_{t+K−1−k} = se_{t+K−1}] w_k xe_{t+K−1−k}`, u = SiLU(v), (x, B, C) = split(u),
then the scan. Program q (tokens [s, e)) reads `xe[s : e+K−1]`: its rows plus the K−1 **halo rows** = the last K−1 rows of
(X0, xBC_{<s}) with their ids. These may come from several earlier chunks, or partly from X0, when chunks are shorter than K−1.
* *Forward.* `v_t` depends only on `xe[t .. t+K−1]` and their ids, so the per-program recompute equals the global conv (THM-A3 Thm 2).
* *Backward.* The scan adjoint of chunk q needs only chunk data and `(Hin_q, Lin_q)` (THM-A2 Thm 3), so `ū_t` (t ∈ chunk q) is that
  of the unfused run, and `v̄_t = ū_t ⊙ SiLU'(v_t)` is pointwise. The conv adjoint is linear in `v̄`. Partitioning the output rows t by
  chunk:

      x̄e_r = Σ_q Σ_{k: r+k−(K−1) ∈ chunk q} [se_{r} = se_{r+k}] w_k ⊙ v̄_{r+k−(K−1)},
      halo cotangent of chunk q, row s−m (m = 1..K−1):  h̄_{q,m} = Σ_{k=m}^{min(K−1, m+e−1−s)} [σ_{s−m+k} = σ_{s−m}] w_k ⊙ v̄_{s−m+k},
      w̄_k = Σ_q Σ_{t∈q} [·] v̄_t ⊙ xe_{t+K−1−k} (halo rows used as data),  c̄b = Σ_q Σ_{t∈q} v̄_t,

  and `X̄0` is the part landing on rows < K−1, i.e. chunk 0's halo plus later chunks' halos when chunks are short. ∎
* *Segment starts.* If σ_s ≠ σ_{s−1}, every mask `[σ_t = σ_{s−m}]` with t ≥ s > s−m is 0 because ids are contiguous runs. So
  `h̄_q = 0` exactly with select masks, and the halo data enter neither v nor w̄. Segment-aligned chunks (A11 + A9) are therefore
  halo-independent. Verified: exact zeros for every segment-start program, K ∈ {2,4,5}. NaN rows in other segments do not leak.

**Verified** (`test_a9_fused_equals_complex_step_of_unfused`, plus 24 configurations in `t2`): K ∈ {2,4,5}; C ∈ {2,3,8}, so C < K−1 with
multi-chunk halos; absolute, aligned-greedy and aligned-single partitions; X0 continuing token 0's segment or partly from another;
per-segment `h0_b` and `Φ_b`. Fused forward and all cotangents (xBC, X0, w, cb, dt, A_log, dt_bias, D, h0s) vs complex-step of the
**unfused** composite oracle: ≤ 1.3e−15.

### A9.2 Recompute count — PROVED (count)
`D_c = HP + 2GN`. K1 needs x and B, K3 all of xBC, K4 only C, K6 all. Recompute MACs per token are
`K[(HP+GN) + D_c + GN + D_c] = 3K·D_c`. retain_states=False adds `K(HP+GN)`. Against the unfused block that stores u (its forward
conv `K·D_c` is replaced): **extra = 2K·D_c** (8 D_c at K = 4). Against the THM-A3 'F' block that recomputes v in its backward: extra =
K·D_c. impl/a9's `plan` charges `4K` per element (all channels in every kernel, forward conv not subtracted). That is a conservative
upper bound, not wrong.

### A9.3 Bitwise vs unfused, and impl/a9 cross-check — VERIFIED (`a9_bitwise.py`, L = [37,150,5,90,1,2,40], K = 4)

| | bf16x1 C=32 | bf16x1 C=128 | bf16x2 C=32 | bf16x2 C=128 |
|---|---|---|---|---|
| y mismatches, unfused passes u in fp64 | 624 | 626 | 640 | 641 |
| y mismatches, unfused passes u in binary32 | **0** | **0** | **0** | **0** |
| xBC-bar mismatches impl/a9 vs unfused (entries / rows) | 152 / 18 | 29 / 4 | 144 / 18 | 29 / 4 |
| … all within the K−1 rows before a chunk start | yes | yes | yes | yes |
| tap-ordered halo epilogue vs unfused (xBC, X0) | **0, 0** | **0, 0** | **0, 0** | **0, 0** |

* The y difference is the D-skip operand. The unfused a8 uses `c["x"]` (as passed); the fused path uses the engine-dtype copy X. The
  GEMM operands are identical.
* Boundary rows: impl/a9 adds a pre-summed halo partial, giving `(c₀w₀ + c₁w₁) + (c₂w₂ + c₃w₃)`. The unfused k-loop computes
  `((c₀w₀ + c₁w₁) + c₂w₂) + c₃w₃`. **Fix for bitwise:** keep the K(K−1)/2 per-tap halo terms (6 vectors of D_c per boundary at K = 4)
  and add them to the own partial in increasing tap order (`ordered_conv_adjoint`). Otherwise the difference is rounding-level (6e−17
  relative here, because the emulated adjoint runs in binary64).
* fp64 cross-check (`test_a9_impl_matches_independent_fused_reference`): impl/a9 = my fused reference to ≤ 1e−13 (absolute ≤ 9e−14 on
  O(10–100) values) for chunk 32, chunk 128 and segment-aligned bounds. The unfused impl/a3 ∘ impl/a8 agrees as well (≤ 3e−14).
* Accuracy of fused (binary32 u) vs unfused ((1,8,7) u): measured by hunt-w3 (`scratch/coord1/hunt-w3/a9_spec_accuracy.out`). Not
  repeated here.

---

## D8 — bucket KL(q‖p) head with softcap

Per row: `u = W h + b`, `z = τ tanh(u/τ)`, `p = softmax(z)`. Cells `c ∈ I ∪ {T}` with `P_i = p_i` and `P_T = s_T/s`, where s_T is
accumulated directly on the same running max. Teacher: `Q_i = e^{y_i − log Z_q}`, `Q_T = ε = e^{log Z_tail − log Z_q}`, and
`S_Q = Σ_c Q_c`. Also `t_c = log P_c − log Q_c`, `φ(t) = expm1(t) − t ≥ 0`, and `L = Σ_c Q_c φ(t_c)`.

### D8.1 Identity — PROVED (`d8_symbolic.py` 1)
`Σ_c Q_c φ(log P_c − log Q_c) = ΣP − ΣQ + Σ Q log(Q/P) = S_Q·KL(Q̄‖P̄) + S_Q·φ(log S_P − log S_Q)`, with `Q̄ = Q/S_Q` and
`P̄ = P/S_P`. For S_P = S_Q = 1 this is `KL(Q‖P)`, which equals `KL(q_ss‖p)` by THM-D2 Thm 1. Normalisation errors of either side
enter **only quadratically**: `S φ(r) ≈ S r²/2`.

### D8.2 Exact cotangent — PROVED, VERIFIED
`∂ log P_c/∂z_j = [j ∈ c] p_j/P_c − p_j`, and `Σ_c Q_c φ'(t_c) ∂t_c = Σ_c (P_c − Q_c) ∂ log P_c` with ΣP ≡ 1, so

    dz_j = S_Q p_j − q̂_j,   q̂_i = Q_i (i ∈ I),   q̂_j = ε p_j / P_T (j ∉ I)          (any S_Q; = p_j − q̂_j iff S_Q = 1)
    stable:  c_i = Q_i expm1(t_i) + (S_Q − 1) p_i   (= P_i − Q_i + (S_Q−1)p_i;  for t_i > 1 use e^{log Q_i + t_i} − Q_i: no overflow),
             dz_j = κ_T p_j (j ∉ I),   κ_T = −expm1(−t_T) + (S_Q − 1),
    softcap: du_j = dz_j sech²(u_j/τ) = dz_j · 4e^{−2|u_j|/τ}/(1 + e^{−2|u_j|/τ})²   (from the pre-cap u),
    h̄ = Σ_j du_j W_j,   W̄_j = Σ_rows du_j h,   b̄_j = Σ_rows du_j.

Overflow-free value term (same identity): `Q_c φ(t_c) = (P_c − Q_c) − Q_c t_c` for t_c > 1; for t ≥ 1 this has no catastrophic
cancellation since `P − Q(1+t) ≥ 0.26 P`. Verified:
* SymPy: dL/dz_j for M = 5, K = 2, general S_Q, and both coefficient forms.
* 80 digits: formula vs `mp.diff` for all 37 coordinates, max 3.2e−81, for S_Q = 1 and S_Q = e^{−1e−3}.
* fp64 loss vs 80 digits: 1e−16 / 6e−16.
* Streamed two-pass reference vs complex-step in h, W, b (N=3, M=37 with ragged vocab tiles, K=4, τ=3, row weights): ≤ 3.8e−16 for
  S_Q = 1 and S_Q ≠ 1. Dropping the (S_Q − 1) terms gives 8.8e−4 at S_Q − 1 = −1e−3.

### D8.3 Centred form and S-consistency — PROVED, VERIFIED
With `δ_i = z_i − y_i` and `δ_T = m + log s_T − log Z_tail`, `Q_c e^{δ_c} = (student bucket mass)/Z_q`. Hence
`t_c = δ_c − β` with `β = log Σ_c Q_c e^{δ_c} = log(Z_p/Z_q)`, **for any Z_q** (SymPy 4). Centred at `μ = Σ Q_c δ_c`:
`β = μ + log1p((S_Q − 1) + Σ_c Q_c expm1(δ_c − μ))`. Without the (S_Q − 1) term the implied P sums to `(S + X)/(1 + X) ≠ 1`.
*S-consistency lemma.* Suppose the same (possibly rounded) value `S − 1 + σ` is used in β, in c_i and in κ_T. Then
`c_i' = c_i + σ(p_i − P_i) + O(σ²)`, which is first-order insensitive to σ because `P_i = p_i` in exact arithmetic. A common shift η of
log Z_q only rescales dz by `e^{−η}`.
Measured in binary32 vs binary64 on identical binary32 inputs (head mismatch 1e−5, student tail 2ε; `d8_pass2_forms.out`), rel-L2 of h̄:

| t-form | ε = 1e−2 | 1e−4 | 1e−6 | 1e−7 |
|---|---|---|---|---|
| lse-based `t = (z−lse) − (y−log Z_q)` | 7.4e−5 | 7.4e−3 | 1.4e−1 | 2.3e−1 |
| centred, S_Q−1 in β only (inconsistent) | 1.2e−5 | 6.6e−4 | 1.2e−2 | 2.3e−2 |
| centred, S-consistent (S_Q−1 even formed in binary32) | 2.3e−6 | 1.1e−6 | 4.9e−7 | 5.5e−7 |
| centred, log Z_q = LSE(y_I, log Z_tail) in binary64 (S_Q−1 ≡ 0) | 2.4e−6 | 1.3e−6 | 5.0e−7 | 5.7e−7 |

impl/d8 (04:28) is S-consistent. Its `_cells` in binary32 vs binary64 gives ≤ 1.3e−6 for sent or local log Z_q down to ε = 1e−7
(`d8_cells_check.out`).

### D8.4 Pass-2 reduction (K + 2 scalars) — PROVED; select form necessary — VERIFIED
Pass 1 per row: `(m, s, s_T, z_I[K])`, with s_T and s on the same running max and z_I by select. Between passes: lse, t_c, L, κ_T, c_I.
Pass 2 recomputes `z_j` (or reads the staged pre-cap u) and needs only

    dz_j = g · select(j ∈ I, c_{slot(j)}, κ_T e^{z_j − lse})     → broadcast scalars (lse, g κ_T, g c_1..g c_K): K + 2,

plus the K indices, which are already resident.
The tempting gather-free variant (dense `κ_T p` everywhere, then a sparse correction `c_i − κ_T p_i` on I) cancels catastrophically
whenever `κ_T p_i ≫ |dz_i|`, e.g. small ε with p_T ≈ 2ε, where κ_T ≈ 0.5. Same table setup: **1.8e−5 to 3.1e−2 vs 4.3e−7 to 2.4e−6**
for select (10²–6·10⁴×). Do not use it.

### D8.5 Perturbation lemma (Lemma P; why the φ-form is ε-uniform) — PROVED (SymPy 2)
`Q φ(t + Δ) − Q φ(t) = (P − Q)Δ + P φ(Δ)`. With Δ_c = β + δ_c (shared part β plus per-cell part δ_c) and ΣP = ΣQ:

    ΔL = Σ_c (P_c − Q_c) δ_c + Σ_c P_c φ(β + δ_c),   |ΔL| ≤ ‖P − Q‖₁ max|δ| + φ(max|Δ|) ≤ √(2L)·max|δ| + O(Δ²).

The shared shift (e.g. the rounding of lse − log Z_q) cancels to first order. The tail cell's δ_T comes from log s_T (relative error
of a direct sum) and log Z_tail − log Z_q (u·|log Z|). **Neither depends on ε**, whereas `1 − Σq` has absolute error u, i.e. relative
error u/ε. Caveat: relative accuracy is *not* uniform in L. Per-cell absolute errors of z (u·τ) give relative error up to
`u τ √(2/L)`. This is the intrinsic conditioning, since ∂L/∂z = p − q̂.

### D8.6 ε = 0 (empty teacher tail) — PROVED; impl fixed
`ε φ(t_T) = P_T − ε − ε t_T → P_T` and `κ_T → S_Q`. The I-cells keep the full student normalisation. impl/d8 at 04:21 normalised over I
only and returned `KL + log(1 − p_T)` (exactly, per row), with gradient error 1.6–3.1 relative. I reported this. The 04:28 version
passes `test_d8_impl_empty_teacher_tail` (≤ 1e−12), now a regression test. hunt-w3 found it independently.

### D8.7 Wire and teacher normalisation — PROVED, VERIFIED
log Z_q is redundant: `log Z_q := LSE(y_I, log Z_tail)`, computed in binary64 over K + 1 values per row, gives S_Q − 1 ≤ 2.4e−15. The
wire is then (I, y_I, log Z_tail) = **2K + 1** scalars per row. With (1,8,7) y_I and the teacher's own binary64 log Z_q, `|S_Q − 1|`
reaches **1.15e−2** (teacher softcap 30) and 4.8e−4 (softcap 10). With S-consistent coefficients this only rescales the gradient by
S_Q, but it also says the sent data are inconsistent. Keep y_I in binary32 (THM-D2 §7) or derive log Z_q locally.

### D8.8 Clipped student tail (THM-D2 Thm 2) in the same two passes — PROVED, VERIFIED
`L*(z) = min_{q_T ∈ Q} D(q‖p(z))`. Q does not depend on z and D is strictly convex in q, so Danskin gives
`∇_z L* = S_Q p − q*` with `q*_j = clip(λ p_j, ℓ, c)` frozen. ∂λ/∂z contributes nothing: interior `∂D/∂q_j = log λ` is constant and the
mass is fixed. If λ is certified from pass 1's bounded heap (THM-D2), pass 2 accumulates both the tail value
`Σ_{j∉I} q*_j φ(log p_j − log q*_j)` and `dz_j = p_j − clip(λp_j, ℓ, c)`. Broadcast scalars: (lse, log λ, log ℓ, log c, c_I) = **K + 4**.
No extra pass. Verified by complex-step through λ(z) with the clip pattern fixed (17 capped coordinates): 1.1e−16.

### D8.9 impl/d8 (04:28) cross-check
`test_d8_impl_matches_complex_step_for_any_SQ` (log Z_q shifts 0, 1e−3, −2e−2): value = φ-form ≤ 1.7e−16, gradients ≤ 4.3e−16.

---

## Not done / limits
* The MMA-16 engine is a deterministic model: (1,8,7) operands, exact products, 16-wide k-groups summed in binary64 then rounded once.
  The bitwise *conditions* are model-independent (op-sequence lemma); the mismatch *counts* are not.
* No wall-clock numbers and no production-shape cost tables (sys-w3). No ε sweep or adversarial D8 study (hunt-w3 / prec-w3).
* The cross-token parameter reductions in A11/A9 (`w̄`, `c̄b`, `A_log`, `dt_bias`, `D`) are rounding-level only. A segment-anchored
  reduction tree for them was not built.
* The A11 grouped-program generality (several carrying pieces per program, segmented wH/wL) exists in the binary64 reference only.
  impl/a8's masks support at most one carry-in and one carry-out per program, which suffices if grouping is limited to complete short
  segments after at most one continuing tail.
