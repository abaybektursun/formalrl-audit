# THM-A2 — Reset-aware chunked 1-semiseparable scan: exact adjoint with no retained C×C (5-D) tensor

Problem: `PROBLEMS.md` A2 (Zero-5D Workspace Adjoint & Optimal Recomputation).
Coordinator: `math-swarm-1-semisep-divergences`. Machine verification: `verify/test_thm_a2_zero5d_chunked_adjoint.py`
(34 tests, 1.2 s). Complexity data: `benchmarks/a2_zero5d/thm_a2_complexity.json`.
Supporting work (independent derivation and exact-arithmetic checks): `notes/coord1/ALG-A2.md`,
`scratch/coord1/alg-a2/` (sympy/`Fraction` exhaustive checks, 80-digit mpmath).

## 0. What is and is not claimed

| item | status |
|---|---|
| Thm 1: costate adjoint of the scan, resets, nonzero `H_0`, direct final-state cotangent `Φ` | proved §2; tested against complex-step on every coordinate |
| Thm 2: log-domain decay matrix with resets, `L_ij = [σ_i = σ_j] exp(S_i − S_j)`, no `log 0` | proved §3 |
| Thm 3: chunk-local forward/backward, four-term `ā`, carry-out costate; valid for resets anywhere, including on either side of a chunk boundary, and for ragged chunks | proved §4; exhaustive test over all 2^T reset patterns × all 2^(T−1) chunkings, T = 6 |
| Thm 4: conservation law and the three equal forms of `ā` | proved §5 |
| Thm 5: transfer monoid; boundary states and costates without any C×C tensor; chunks independent given two n×p carries; retention schemes (ii), checkpointed, (iii) | proved §6 |
| Prop. 6: checkpoint spacing `k ≈ √Q` minimises retained + transient boundary states | proved §6 |
| Prop. 7: recomputing boundary states by inverting the transfer map is unusable | proved §6; `kills/KILL-A2-reversible-boundary-recompute.md` |
| Floating point: summation bounds (binary64/binary32), boundary-state chain bound in the (1,8,7)-operand engine | proved §7 (standard model; the engine bound assumes `a_t ≤ 0`, no under/overflow) |
| Accuracy of the full chunked pipeline in the (1,8,7) engine | **measured only** (§7.4); no worst-case certificate, see THM-A1 §4 |
| "Fewer multiplies than the sequential recurrence" | **not claimed and false** for `C > np/(αn + p)` (§8.4) |
| "Zero regression at N = 1024" | holds by the selection guard of §8.3 (the tape scheme is kept when it fits); schemes (ii)/(iii) cost +2–18 % backward multiplies |

## 1. Setting

Steps `t = 1..T`. Inputs `a_t ∈ R ∪ {−∞}`, reset flags `r_t ∈ {0,1}`, `b_t, c_t ∈ R^n`, `x_t ∈ R^p`, initial state `H_0 ∈ R^{n×p}`.

    γ_t = (1 − r_t) e^{a_t},     H_t = γ_t H_{t−1} + b_t x_t^T,     y_t = H_t^T c_t.                          (1.1)

`a_t = −∞` is the same operator as `r_t = 1` and is treated as a reset. Segment indicator of the problem statement:
`I[seg_i = seg_j]` with `seg_i = Σ_{k≤i} r_k`. Nothing in §2–§6 uses `a_t ≤ 0`.
For `0 ≤ j ≤ i ≤ T` put `L_ij := Π_{k=j+1..i} γ_k` (`L_ii = 1`); then

    L_ik = L_ij L_jk  (k ≤ j ≤ i),     in particular   L_ij = L_ik γ_k L_{k−1,j}   (j < k ≤ i).                (1.2)

A scalar loss `ℓ` depends on `y_1..y_T` and possibly directly on `H_T`: `ȳ_t := ∂ℓ/∂y_t`, `Φ := ∂ℓ/∂H_T` (direct part), so
`dℓ = Σ_t ⟨ȳ_t, dy_t⟩ + ⟨Φ, dH_T⟩`. `⟨A,B⟩ = tr(A^T B)`.

Chunking: arbitrary `0 = t_0 < t_1 < … < t_Q = T`; chunk `q` is the step range `s..e`, `s = t_{q−1}+1`, `e = t_q`, length
`C_q ≥ 1` (ragged allowed). Multi-head shapes: `a` is `[Bt,H,T]`, `B, C` are `[Bt,Gr,T,n]` (shared by `H/Gr` heads),
`X, Y` are `[Bt,H,T,p]`; the "5-D tensors" are the per-chunk `[Bt,H,Q,C,C]` arrays `L`, `M = L∘G`, and `[Bt,Gr,Q,C,C]` `G`.

## 2. Theorem 1 (costate adjoint)

Define backward

    Λ_T := Φ + c_T ȳ_T^T,     Λ_t := γ_{t+1} Λ_{t+1} + c_t ȳ_t^T  (t < T),                                    (2.1)
    K_t := Λ_t − c_t ȳ_t^T  (so K_T = Φ, K_t = γ_{t+1}Λ_{t+1}),   K_0 := γ_1 Λ_1.

Then

    c̄_t = H_t ȳ_t,   b̄_t = Λ_t x_t,   x̄_t = Λ_t^T b_t,   ā_t = γ_t ⟨Λ_t, H_{t−1}⟩,   H̄_0 = K_0.              (2.2)

In particular `ā_t = 0` at every reset.

**Proof.** With `r` fixed, `dγ_t = γ_t da_t` (for `r_t = 1` both sides are 0), and
`dH_t = γ_t dH_{t−1} + E_t`, `E_t := dγ_t H_{t−1} + db_t x_t^T + b_t dx_t^T`, `dy_t = dH_t^T c_t + H_t^T dc_t`.
(1) `⟨ȳ_t, dH_t^T c_t⟩ = ⟨c_t ȳ_t^T, dH_t⟩` and `⟨ȳ_t, H_t^T dc_t⟩ = ⟨H_t ȳ_t, dc_t⟩`, so
`dℓ = Σ_t ⟨H_t ȳ_t, dc_t⟩ + A`, `A := Σ_{t=1}^T ⟨c_t ȳ_t^T, dH_t⟩ + ⟨Φ, dH_T⟩`.
(2) `c_t ȳ_t^T = Λ_t − K_t` and `K_T = Φ` give `A = Σ_{t=1}^T ⟨Λ_t, dH_t⟩ − Σ_{t=1}^{T−1} ⟨γ_{t+1}Λ_{t+1}, dH_t⟩`.
(3) `⟨Λ_t, dH_t⟩ = ⟨γ_tΛ_t, dH_{t−1}⟩ + ⟨Λ_t, E_t⟩`; after the index shift the two sums telescope to
`A = Σ_t ⟨Λ_t, E_t⟩ + ⟨γ_1Λ_1, dH_0⟩`.
(4) `⟨Λ_t, E_t⟩ = γ_t⟨Λ_t, H_{t−1}⟩ da_t + ⟨Λ_t x_t, db_t⟩ + ⟨Λ_t^T b_t, dx_t⟩`. ∎

**Lemma 1 (closed forms).** For `0 ≤ m ≤ t` and `t ≤ e`:

    H_t = L_tm H_m + Σ_{j=m+1..t} L_tj b_j x_j^T,        Λ_t = Σ_{i=t..e} L_it c_i ȳ_i^T + L_et K_e.            (2.3)

Proof: induction on `t` upward (multiply by `γ_{t+1}`, use `γ_{t+1}L_tj = L_{t+1,j}`), resp. downward
(`Λ_e = K_e + c_eȳ_e^T`; multiply by `γ_t`, use `γ_t L_it = L_{i,t−1}`). ∎

## 3. Theorem 2 (log-domain representation with resets)

Let `ã_t := a_t` if `r_t = 0` and any finite real (the code uses 0) if `r_t = 1`;
`S_i := Σ_{k≤i} ã_k`, `σ_i := Σ_{k≤i} r_k` (`S_0 = σ_0 = 0`). Then for all `0 ≤ j ≤ i ≤ T`

    L_ij = [σ_i = σ_j] · exp(S_i − S_j).                                                                     (3.1)

**Proof.** `σ_i − σ_j` counts the resets in `(j, i]`. If it is 0, every `γ_k`, `k ∈ (j,i]`, equals `e^{ã_k}` and the product
is `exp(Σ ã_k)`. Otherwise some `γ_k = 0`, so `L_ij = 0`, and the right side is 0 times a finite number: `S` is a finite sum of
finite numbers, so `(−∞) − (−∞)` never occurs. ∎

Corollaries. (i) Only differences enter: `S`, `σ` may restart at 0 at each chunk's carry-in slot `s−1`.
(ii) `∂L_ij/∂a_k = [j < k ≤ i] L_ij` for every `k`, resets included (for `r_k = 1` both sides vanish because a reset in `(j,i]`
forces `L_ij = 0`). (iii) `S_i − S_j` may be formed as a difference of prefix sums ("diff") or as the sum
`Σ_{k=j+1..i} ã_k` ("direct"); they are the same real number and differ only in rounding (§7.2).

## 4. Theorem 3 (chunk-local forward and backward; four-term decomposition)

Fix a chunk `s..e` of length `C`. Carries: `Hin := H_{s−1}`; `Lin := K_e` (`= γ_{e+1}Λ_{e+1}` for `e < T`, `= Φ` for `e = T`).
Chunk matrices `U, V ∈ R^{C×n}` (rows `c_i`, `b_j`), `X, Ȳ ∈ R^{C×p}`, `L = (L_ij)_{s≤i,j≤e}` (zero above the diagonal),
`d_i := L_{i,s−1}`, `le_j := L_{e,j}`, `δ := L_{e,s−1} = d_e`, and

    G = U V^T,   Z = Ȳ X^T,   M = L∘G,   N = L∘Z,   W = L∘G∘Z.

**Forward.**

    Y   = M X + diag(d) U Hin,                                                                               (4.1)
    H_e = δ Hin + V^T diag(le) X.                                                                            (4.2)

**Backward.**

    X̄ = M^T Ȳ + diag(le) V Lin,                                                                              (4.3)
    Ū = N V   + diag(d)  Ȳ Hin^T,          (rows c̄_i)                                                        (4.4)
    V̄ = N^T U + diag(le) X Lin^T,          (rows b̄_j)                                                        (4.5)
    ā_k = Σ_{i=k..e} Σ_{j=s..k−1} W_ij + Σ_{i=k..e} wH_i + Σ_{j=s..k−1} wL_j + δ ⟨Lin, Hin⟩,                 (4.6)
          wH_i := d_i c_i^T Hin ȳ_i,     wL_j := le_j b_j^T Lin x_j,
    Lout := γ_s Λ_s = U^T diag(d) Ȳ + δ Lin.                                                                 (4.7)

`Lout` is the `Lin` of the preceding chunk and equals `H̄_0` when `s = 1`. Hence the backward of one chunk needs exactly that
chunk's `(a, r, U, V, X, Ȳ)` and the two `n×p` matrices `Hin`, `Lin`.

**Proof.** Lemma 1 with `m = s−1` and chunk end `e` gives, for `s ≤ t ≤ e`,
`H_t = d_t Hin + Σ_{j=s..t} L_tj b_j x_j^T` and `Λ_t = Σ_{i=t..e} L_it c_i ȳ_i^T + le_t Lin`.
(4.1): `y_i = H_i^T c_i`. (4.2): `t = e`. (4.3)–(4.5): insert into `x̄_j = Λ_j^T b_j`, `c̄_i = H_i ȳ_i`, `b̄_j = Λ_j x_j`.
(4.6): `ā_k = γ_k ⟨ Σ_{i≥k} L_ik c_iȳ_i^T + le_k Lin ,  d_{k−1} Hin + Σ_{j<k} L_{k−1,j} b_j x_j^T ⟩` (`d_{s−1} := 1`); expand the
four products and apply (1.2): `L_ik γ_k L_{k−1,j} = L_ij`, `L_ik γ_k d_{k−1} = d_i`, `le_k γ_k L_{k−1,j} = le_j`,
`le_k γ_k d_{k−1} = δ`; and `⟨c_iȳ_i^T, b_jx_j^T⟩ = G_ij Z_ij`. (4.7): `γ_s L_is = d_i`, `γ_s le_s = δ`. ∎

**Resets and chunk boundaries (`L_P ≢ 0 mod C`).** The proof never divides by `γ` and never assumes a relation between reset
positions and chunk boundaries, so (4.1)–(4.7) hold for every reset pattern and every chunking. Where each reset lives:

| reset position | exact consequence |
|---|---|
| any `k` in the chunk | every term of (4.6) for that `k` carries the factor `γ_k`; each is an exact floating-point zero (`L_ij = 0` for `j < k ≤ i`, `d_i = 0` for `i ≥ k`, `le_j = 0` for `j < k`, `δ = 0`), so `ā_k = 0.0` bitwise |
| first step `s` of the chunk | `d ≡ 0`, `δ = 0`: `Hin` enters nothing; `Lout = 0` |
| last step `e` | `le = e_C`, `δ = 0`; `Lin` still enters `x̄_e`, `b̄_e` |
| first step `e+1` of the **next** chunk | lives in `Lin = γ_{e+1}Λ_{e+1} = 0`, not in this chunk's `L` |
| a segment straddling the boundary | its within-chunk pairs are in `L`; its cross-boundary pairs are carried by `d`, `le`, `Hin`, `Lin` and nothing else |
| chunk of length 1 | `L = [1]`, empty rectangle, `ā_s = γ_s (c_s^T Hin ȳ_s + ⟨Lin, Hin⟩)` |

## 5. Theorem 4 (conservation law; three forms of `ā`)

(a) With `ρ_t := ⟨K_t, H_t⟩`: `ā_t = ρ_{t−1}` and `ρ_{t−1} − ρ_t = ⟨y_t, ȳ_t⟩ − ⟨x_t, x̄_t⟩`; also `⟨b_t, b̄_t⟩ = ⟨x_t, x̄_t⟩`,
`⟨c_t, c̄_t⟩ = ⟨y_t, ȳ_t⟩`.
*Proof.* Evaluate `⟨Λ_t, H_t⟩` with `H_t = γ_tH_{t−1} + b_tx_t^T` (gives `ā_t + ⟨x_t, x̄_t⟩`) and with `Λ_t = K_t + c_tȳ_t^T`
(gives `ρ_t + ⟨y_t, ȳ_t⟩`). ∎

(b) For any square `W`: `Σ_{i≥k} (rowsum_i − colsum_i)(tril W) = Σ_{i≥k>j} W_ij` (the index set `{i ≥ k, j ≤ i}` is the disjoint
union of the rectangle `{i ≥ k > j}` and the triangle `{i ≥ j ≥ k}`).

(c) Therefore three evaluations of `ā` agree in exact arithmetic for any resets and carries: **(R)** the rectangle form (4.6);
**(RC)** what reverse-mode autodiff of `L = mask·exp(S_i − S_j)` produces, a reverse cumulative sum of `rowsum − colsum`;
**(T)** the telescoped form `ā_k = ⟨Lin, H_e⟩ + Σ_{i≥k} (⟨y_i,ȳ_i⟩ − ⟨x_i,x̄_i⟩)`, which needs no C×C tensor at all.
(R) adds only the needed terms; (RC) and (T) add and subtract the triangle `{i ≥ j ≥ k}`, including the undamped diagonal.
In floating point (R) is exactly zero at resets, (RC) is not: measured residue `1.3e−14` (binary64) and `3.2e−5` (binary32)
on O(1) data (`test_rectangle_form_is_exactly_zero_at_resets_autodiff_form_is_not`).

## 6. Theorem 5 (transfer monoid and retention schemes)

From (4.2) and (4.7), with `δ_q := L_{t_q,t_{q−1}}`, `R_q := V_q^T diag(le^{(q)}) X_q`, `P_q := U_q^T diag(d^{(q)}) Ȳ_q`:

    H_{t_q}     = δ_q H_{t_{q−1}} + R_q      (forward over q),                                               (6.1)
    K_{t_{q−1}} = δ_q K_{t_q}     + P_q      (backward over q;  K_{t_Q} = Φ,  K_0 = H̄_0).                    (6.2)

`δ_q`, `d^{(q)}`, `le^{(q)}` are one scalar and two `C`-vectors computed in `O(C)` from Theorem 2 (one column and one row of `L`).
The pairs `(δ, R)` with `(δ_2,R_2)•(δ_1,R_1) := (δ_2δ_1, δ_2R_1 + R_2)` form a monoid with identity `(1, 0)`
(`((3)•(2))•(1) = (δ_3δ_2δ_1, δ_3δ_2R_1 + δ_3R_2 + R_3) = (3)•((2)•(1))`). Consequences:

1. All boundary states and all boundary costates are computable with **no C×C tensor**: `Q` GEMMs of shape `n×C×p` and a
   scalar-coefficient scan (sequential, or parallel prefix of depth `⌈log_2 Q⌉`).
2. Given `(Hin, Lin)` every chunk's forward and backward is independent of every other chunk (the test processes the chunks in a
   scrambled order). C×C workspace is purely transient: `(H+Gr)C²` scalars per chunk in flight forward, `(3H+Gr)C²` backward.
3. A chunk containing a reset has `δ_q = 0` exactly: it is a free checkpoint (its boundary state does not depend on the past).

**Retention schemes** (retained = held between the end of the forward and the start of the backward, beyond the inputs
`(a, r, B, C, X, H_0)` and `Ȳ`; scalars per batch element, uniform chunk length `C`, `T = QC`):

| scheme | retained | transient states in backward | extra backward work vs (i) |
|---|---|---|---|
| (i) reverse-mode tape of the chunked einsum (`L`, `M` per head; `G` per group; `U Hin`, `le∘X`, `d`, `le`, `Hin`) | `T[(2H+Gr)C + 2Hp + 2H] + QHnp` | — | — |
| (ii) boundary states | `(Q−1)Hnp` | 0 | recompute `G` (`αC²n` per head-chunk, `α = Gr/H`) and `L` (`C²` adds/exps) |
| (ck) every `k`-th boundary state | `(⌈Q/k⌉−1)Hnp` | `(k−1)Hnp` | (ii) + `(Q − ⌈Q/k⌉)` transfers `R_q` (`Cnp` each per head) |
| (iii) nothing (`k ≥ Q`) | 0 | `(Q−1)Hnp` | (ii) + `(Q−1)` transfers |

The tape count was confirmed by an explicit op-by-op tape (`tape_forward`/`tape_backward` in the test; scalars counted equal the
formula, cotangents equal scheme (ii) to 1e−11). (ii), (ck), (iii) are the same function `adjoint_checkpointed(k)`.

**Proposition 6 (checkpoint spacing).** For scheme (ck) the number of boundary states alive at the worst moment of the backward
is `f(k) = ⌈Q/k⌉ − 1 + k − 1`, minimised over integers at `k ∈ {⌊√Q⌋, ⌈√Q⌉}` with `f ≤ 2⌈√Q⌉ − 2`; the recomputation work is at
most one extra forward transfer per chunk (`≤ QHCnp` multiplies in total) for every `k`.
*Proof.* Retained checkpoints: `⌈Q/k⌉ − 1` (the first is the input `H_0`). While a segment of `k` chunks is processed its
`k − 1` interior boundary states are alive. `Q/k + k` is convex with minimum at `k = √Q`. Each non-checkpointed boundary state is
recomputed exactly once by (6.1). ∎
(When retention is multiplied by network depth and transient memory is not, scheme (iii) is the right end of the trade-off even
though its transient peak equals the retention of (ii).)

**Proposition 7 (no reversible recomputation).** Inverting (6.1), `H_{t_{q−1}} = (H_{t_q} − R_q)/δ_q`, would give the boundary
states backward with no storage and no forward re-sweep. It is undefined when the chunk contains a reset (`δ_q = 0`) and otherwise
amplifies the rounding error of `H_{t_q} − R_q` by `1/δ_q = exp(−Σ_{chunk} a_t)` per chunk, compounding over chunks.
Measured in binary64 (`test_reversible_recomputation_of_boundary_states_is_unusable`, `C = 64`): with `Σ a ≈ −8` per chunk the
relative error of the recovered state is `2.6e−13, 5.4e−10, 4.9e−6, 2.2e−2, 55, 1e5, 1.2e8` after 1..7 chunks; with `Σ a ≈ −81`
it is `1.0` after one chunk and `7.7e34` after two. Recorded as `kills/KILL-A2-reversible-boundary-recompute.md`.

## 7. Floating point

Standard model, unit roundoff `u` of the working format, `γ_m := mu/(1 − mu)`.

### 7.1 Rectangle sum
For the evaluation "suffix cumulative sum down the strictly lower columns, then row sum" applied to a computed `Ŵ`:
`|fl(Rect_k(Ŵ)) − Rect_k(Ŵ)| ≤ γ_{C−2} Σ_{i≥k>j} |Ŵ_ij|` (two nested recursive summations of at most `C−1` terms in total).
For (RC): `|fl − Rect_k(Ŵ)| ≤ γ_{2C−1}(Σ_{R_k}|Ŵ| + 2Σ_{T_k}|Ŵ|)`, `T_k = {i ≥ j ≥ k}`. The terms `W_ij` have mixed signs, so the
intrinsic condition number `Σ_{R_k}|W| / |Σ_{R_k} W|` remains in both; (R) removes only the structural cancellation.

### 7.2 The decay matrix (`a_t ≤ 0`)
"diff": `|fl(Ŝ_i − Ŝ_j) − (S_i − S_j)| ≤ u|S_i − S_j| + (1+u)(γ_{i−1}|S_i| + γ_{j−1}|S_j|)`: an absolute exponent error
`~ u·max|S|` in every entry, i.e. relative error `~ 2γ_C max|S|` in `L_ij` even next to the diagonal.
"direct" (same-sign summation): `D̂_ij = D_ij(1+θ)`, `|θ| ≤ γ_{i−j−1}`: relative error of `L_ij` at most `γ_{C−1}|D_ij|` plus the
error of `exp`, absolute error at most `γ_{C−1}/e`. Both cost `C²` additions per chunk. THM-A1 §5 gives the binary32 numbers and
a double-binary32 variant; with "diff" in binary64 the chunked adjoint still agrees with the reference to `< 1e−9` in the
`a_t = −700` scenarios (`|S|` up to 7e4) and `< 1e−11` elsewhere.

### 7.3 Boundary-state chain in the (1,8,7)-operand engine
Engine: `MM(A,B) = fl32(rn(A) rn(B))`, `u_8 = 2^{−8}`, `u_32 = 2^{−24}`; everything else in binary32.
Assume `a_t ≤ 0`, no underflow/overflow, and let `η` bound the relative error of the computed `δ̂_q`, `l̂e` entries.
Let `Ĥ_q = fl32(δ̂_q·Ĥ_{q−1} + MM(V_q^T, fl32(l̂e∘X_q)))` and `H^{abs}_q := δ_q H^{abs}_{q−1} + |V_q|^T diag(le)|X_q|`,
`H^{abs}_0 = |H_0|`. Then componentwise

    |Ĥ_q − H_q| ≤ ε_q H^{abs}_q,     1 + ε_q ≤ (1+u_8)²(1+γ^{32}_{C−1})(1+η)(1+u_32)² · [(1+η)(1+u_32)²]^{q−1}.   (7.1)

*Proof.* `R̂_q = Σ_j rn(b_j) rn(le_j(1+η_j)(1+θ_j) x_j)(1+θ'_j)` with `|rn(z) − z| ≤ u_8|z|`, `|θ_j| ≤ u_32`,
`|θ'_j| ≤ γ^{32}_{C−1}` (THM-A1 Lemma 2), so `|R̂_q − R_q| ≤ [(1+u_8)²(1+η)(1+u_32)(1+γ^{32}_{C−1}) − 1]|V_q|^T diag(le)|X_q|`.
The scalar product and the final addition contribute `(1+u_32)²`, the computed `δ̂_q` contributes `(1+η)`. With
`E_q := |Ĥ_q − H_q|` and `|Ĥ_{q−1}| ≤ H^{abs}_{q−1} + E_{q−1}`, induction on `q` gives (7.1). ∎
So the first-order term `2u_8` does **not** accumulate along the chain of `Q` transfers; only binary32-level factors do
(`Q(η + 2u_32)`, about `6e−4` relative to `ε_1` at `Q = 512`). The same statement holds for (6.2). The bound is relative to
`H^{abs}`, not to `|H|`: cancellation inside the state is intrinsic. Test: worst ratio `|Ĥ − H|/((2u_8+u_8²+1e−4)H^{abs})` = 0.79
over all boundaries (attained at a boundary directly after a reset, where the state is a single rounded outer product);
relative L2 error of `H_T` = 2.5e−3, 2.4e−3, 1.9e−3, 2.4e−3 for `Q` = 2, 8, 32, 128.

### 7.4 Full chunked pipeline in the engine model (measured, not a bound)
`T = 296` (5 chunks, `C = 64`, ragged tail 40), `n = p = 32`, resets at a chunk's last step, the next chunk's first step and two
interior steps, nonzero `H_0` and `Φ`; reference = binary64 sequential recursion on the same binary32 inputs; relative L2 error:

| GEMM scheme | decay | Y | ā | b̄ | c̄ | x̄ | H̄_0 | H_T |
|---|---|---|---|---|---|---|---|---|
| one engine GEMM per contraction | mild | 3.3e−3 | 3.0e−3 | 3.2e−3 | 3.3e−3 | 3.3e−3 | 2.4e−3 | 2.3e−3 |
| one engine GEMM per contraction | Σa ≈ −80 per chunk | 3.4e−3 | 3.6e−3 | 3.0e−3 | 3.1e−3 | 3.5e−3 | 2.3e−3 | 2.3e−3 |
| two-slice products (3 GEMMs each, THM-A1 Thm 3(e)) | mild | 6.3e−6 | 5.8e−6 | 6.2e−6 | 6.2e−6 | 6.5e−6 | 4.4e−6 | 4.5e−6 |
| two-slice products | Σa ≈ −80 per chunk | 6.4e−6 | 7.0e−6 | 5.8e−6 | 6.0e−6 | 6.7e−6 | 4.8e−6 | 4.3e−6 |

The A1 targets (forward `< 1e−5`, `ā < 5e−5`) are therefore met across chunk and reset boundaries on these inputs with the
two-slice products; `ā` is bitwise zero at every reset under both schemes. The caveats of THM-A1 §4 apply unchanged
(no worst-case certificate; tie-structured operands exceed `1e−5`).

## 8. Complexity and crossover model

### 8.1 Multiply counts (GEMM-shaped contractions, dense; per head-chunk; `α = Gr/H`)

| pass | contractions | multiplies |
|---|---|---|
| forward (all schemes) | `G`; `MX`; `U Hin`; `V^T(le∘X)` | `αC²n + C²p + 2Cnp` |
| backward (i) | `Z`; `M^TȲ`; `(Z∘L)V`; `(Z∘L)^TU`; 4 carry GEMMs | `2αC²n + 2C²p + 4Cnp` |
| backward (ii) | (i) + recompute `G` | `3αC²n + 2C²p + 4Cnp` |
| backward (ck) / (iii) | (ii) + recompute `R_q` for non-checkpointed chunks | `+ (1 − ⌈Q/k⌉/Q) Cnp` / `+ (1 − 1/Q) Cnp` |
| sequential recurrence, forward / costate backward | — | `3Cnp` / `6Cnp`, retaining `T·H·n·p` states |

Elementwise extras per head-chunk: `C²` additions and `C(C+1)/2` exponentials for `L` (once more in the backward of
(ii)/(iii)), `3C²` multiplies for `M, N, W`, `C²` additions for the rectangle sums. The forward and scheme-(ii) backward counts
are asserted against instrumented kernels (`test_complexity_table_and_crossover_guard`, `α = 1`).

### 8.2 Tables (`H = 64`, `Gr = 8`, `n = p = 64`, binary32 bytes, per batch element)

`C = 64`:

| N | Q | fwd multiplies | bwd (i) | (ii) | (ck) | (iii) | retained (i) | (ii) | (ck), k | sequential retained | recommended (256 MiB budget) |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 1024 | 16 | 8.389e8 | 1.678e9 | ×1.020 | ×1.140 | ×1.170 | 82.5 MiB | 15 MiB | 3 MiB, 4 | 1024 MiB | (i) tape |
| 2048 | 32 | 1.678e9 | 3.355e9 | ×1.020 | ×1.150 | ×1.175 | 165 MiB | 31 MiB | 5 MiB, 6 | 2048 MiB | (i) tape |
| 4096 | 64 | 3.355e9 | 6.711e9 | ×1.020 | ×1.160 | ×1.177 | 330 MiB | 63 MiB | 7 MiB, 8 | 4096 MiB | (ii) |
| 8192 | 128 | 6.711e9 | 1.342e10 | ×1.020 | ×1.166 | ×1.179 | 660 MiB | 127 MiB | 10 MiB, 12 | 8192 MiB | (ii) |
| 16384 | 256 | 1.342e10 | 2.684e10 | ×1.020 | ×1.170 | ×1.179 | 1320 MiB | 255 MiB | 15 MiB, 16 | 16384 MiB | (ii) |
| 32768 | 512 | 2.684e10 | 5.369e10 | ×1.020 | ×1.173 | ×1.180 | 2640 MiB | 511 MiB | 22 MiB, 23 | 32768 MiB | (ck) |

`C = 256`: forward `1.745e9·(N/1024)`, backward (i) `3.490e9·(N/1024)`, (ii) ×1.038, (iii) ×1.096–1.115; retained (i)
`172.5 MiB·(N/1024)`, (ii) `(N/256 − 1)` MiB; recommended: (i) at N = 1024, (ii) from N = 2048.
Transient C×C workspace per chunk in flight: forward `(H+Gr)C²·4` = 1.1 MiB (`C = 64`) / 18 MiB (`C = 256`); backward
`(3H+Gr)C²·4` = 3.1 MiB / 50 MiB. Full rows: `benchmarks/a2_zero5d/thm_a2_complexity.json`.

Inter-shard wire: `n·p` scalars per head and shard boundary forward (`H`) and backward (`K`): `2(P−1)Hnp` in total
(1.57e6 for `P = 4`), in 2 sweeps, or `⌈log_2 P⌉` rounds of `(δ, R)` pairs (`np + 1` scalars per head) with the monoid.
Shipping the tape instead would be `T(2H+Gr)C` scalars.

### 8.3 Crossover guard
`select(N, budget)`: among (i), (ii), (ck with `k = ⌈√Q⌉`), (iii), in this order of increasing backward work, take the first whose
retained bytes fit the budget. The test asserts that every cheaper scheme violates the budget whenever a costlier one is chosen,
and that the selection at `N = 1024` (`C = 64` and `C = 256`, 256 MiB budget) is the tape scheme: **zero regression at N = 1024**.
Where retention must be avoided regardless of budget, the price is +2.0 % (`C = 64`) to +3.8 % (`C = 256`) backward multiplies
for (ii) and +17–18 % / +10–11 % for (iii).

### 8.4 Honest comparison with the sequential recurrence
The chunked forward uses fewer multiplies than the step-by-step recurrence only when `C ≤ np/(αn + p)` (56.9 for `n = p = 64`,
`α = 1/8`): the ratio is 1.04 at `C = 64` and 2.17 at `C = 256`. Chunking buys depth (GEMM-shaped parallel work per chunk,
`log Q` state propagation), not multiplies. The sequential costate recursion retains all `T·H·n·p` state scalars (1 GiB at
N = 1024) unless it is itself checkpointed at chunk boundaries, in which case it costs `9Cnp` per head-chunk against `6.4Cnp` for
scheme (ii) (`C = n = p = 64`, `α = 1/8`).

## 9. Verification map (`verify/test_thm_a2_zero5d_chunked_adjoint.py`)

| claim | test |
|---|---|
| Thm 2 | `test_log_domain_reset_representation[direct|diff]` (40 random chunks, `−∞` decays, exact zeros across resets) |
| Thm 1, 3 (binary64 `< 1e−11`, 16 scenarios: resets at a chunk's first/last step, straddling, consecutive, at step 1, at every step; no decay; growing; Σa = −80 per chunk; `a = −700`; `−∞`; 50 % zero weights; κ = 1e4, 1e8; `T = 100`, `C = 24`) | `test_chunked_forward_and_adjoint_match_sequential_and_complex_step` |
| every partial derivative (213 coordinates) vs complex-step, `< 1e−12` | `test_adjoint_every_coordinate_complex_step` |
| all 64 reset patterns × all 32 chunkings (`T = 6`), `< 1e−12`, `ā = 0.0` at resets | `test_exhaustive_reset_patterns_times_chunkings` |
| ragged / degenerate chunk lengths (`C` = 1, 7, 64, `T`, `> T`, random ragged) | `test_ragged_and_degenerate_chunk_lengths` |
| Thm 5: boundary states/costates without C×C; chunk independence; monoid laws; tree bracketing; `δ = 0` at resets | `test_chunk_locality_and_transfer_monoid` |
| Thm 4 | `test_conservation_law_and_euler_identities`, `test_rectangle_form_is_exactly_zero_at_resets_autodiff_form_is_not` |
| retention formulas, schemes (i), (ii), (ck), (iii), Prop. 6 counts | `test_retention_tape_vs_boundary_states_vs_checkpoints` |
| Prop. 7 | `test_reversible_recomputation_of_boundary_states_is_unusable` |
| §7.3, §7.4 ((1,8,7) engine) | `test_low_mantissa_engine_chunked_pipeline[mild|steep]`, `test_low_mantissa_boundary_state_error_does_not_grow_with_Q` |
| §8 | `test_complexity_table_and_crossover_guard` |

Independent confirmation by the symbolic subagent (not part of the gate, scripts in `scratch/coord1/alg-a2/`): exact rational
arithmetic with exact log-decays over all reset patterns × all chunkings for `T ≤ 6` (9552 cases, error 0, truth = `sympy.diff`
of the sequential definition); symbolic identity for `T = 4`; 80-digit mpmath (max relative error 1.6e−80).

## 10. Limitations

* §7.4 is a measurement on random data; the engine model has no worst-case `1e−5` certificate (THM-A1 §4, §8).
* (7.1) assumes `a_t ≤ 0`; with growing modes the factor `δ_q` can exceed 1 and the bound must carry `|δ_q|`.
* The multiply model counts dense GEMMs; the triangular structure of `L` is not exploited (THM-A1 §7 does this for one chunk).
* Scheme (i) is an explicit numpy tape under the stated tape model (exp saves its output, products and GEMMs save their
  operands); no autodiff framework is installed on this machine, so no framework-specific retention was measured.
* Skip connections `y_t += D x_t` only add `x̄_t += D^Tȳ_t`, `D̄ = Σ ȳ_t x_t^T`; not tested here.

## 11. Follow-ups

1. Binomial (revolve-type) checkpointing of the transfer scan with resets as free checkpoints: optimal schedule under a state
   budget `s` when `δ_q = 0` chunks split the problem.
2. Conservation-law checksum: `Σ_{i∈chunk}(⟨y_i,ȳ_i⟩ − ⟨x_i,x̄_i⟩) = ā_s − ⟨Lin, H_e⟩` costs `O(Cp)` and uses GEMM outputs
   only; can it bound or correct low-precision GEMM error per chunk at run time?
3. Banded selective two-slice correction: restrict the low-slice GEMMs to the band where `L_ij` exceeds a threshold.

## 12. Prior art and what is new

Source: the literature scout's report `notes/coord1/literature/LIT-A1-A2-D1.md` §2.4, §3 (items fetched on 2026-12-03; not
re-fetched by me; re-check bibliographic details before external citation).

* **Costate recursion** (Thm 1): textbook adjoint of a linear recurrence. Not claimed as new.
* **Four-term decomposition and state passing** (Thm 3): present, without proof or statement, in the official Mamba-2 Triton
  backward kernels (`_chunk_scan_bwd_ddAcs_stable_kernel`, `_chunk_state_bwd_db_kernel`, `_chunk_scan_bwd_dc_kernel`,
  `_state_passing_bwd_kernel`); that backward stores no state and recomputes chunk-boundary states (the "store nothing,
  recompute" technique of Gu and Dao, Mamba, arXiv:2312.00752).
* **Retaining only chunk-boundary states**: published practice — Yang, Wang, Shen, Panda, Kim, Gated Linear Attention
  (ICML 2024, arXiv:2312.06635: "only the chunk-level hidden states ... need to be materialized"); Beck, Pöppel, Lippe,
  Hochreiter, Tiled Flash Linear Attention (arXiv:2503.14376).
* **Checkpointing**: Gruslys, Munos, Danihelka, Lanctot, Graves, Memory-Efficient Backpropagation Through Time (NeurIPS 2016)
  give the `√t` and recursive schedules; binomial (revolve) checkpointing is classical (Griewank–Walther; Stumm–Walther 2010).
  Proposition 6 is the `√Q` schedule specialised to the transfer scan.
* **No reversible recomputation** (Prop. 7): MacKay, Vicol, Ba, Grosse (NeurIPS 2018) and Maclaurin, Duvenaud, Adams (2015).

What this document adds: complete proofs for arbitrary resets and ragged chunkings (in particular the bookkeeping of which
factor carries a reset that sits on either side of a chunk boundary, and bitwise-zero `ā` at resets); the log-domain
representation that never forms `log 0`; the transfer-monoid statement with resets as free checkpoints; the tape-retention
count for the einsum form; the boundary-state chain bound in the (1,8,7) engine; and an exhaustive machine check.

