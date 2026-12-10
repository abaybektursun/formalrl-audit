# ALG-A2 — exact algebra of the chunked 1-semiseparable scan with resets and its adjoint without retained C×C tensors

Agent `alg-a2` (symbolic algebraist, coord1). Problems A1/A2. All scripts: `/workspace/claude-work/scratch/coord1/alg-a2/`.
Status labels: **PROVED** (proof in this file), **VERIFIED** (numerically/exactly, inputs and precision stated),
**INDICATIVE** (measured on a few seeds, no proof).

## 0. Result summary

| # | Statement | Status |
|---|---|---|
| T1 | Costate adjoint (all cotangents, nonzero H_0, nonzero final-state cotangent, resets) | PROVED §2; VERIFIED exactly, 80 digits, float64 |
| T2 | Log-domain representation `L_ij = [sig_i = sig_j] exp(S_i - S_j)` with plain prefix sums + reset counter | PROVED §3; VERIFIED exactly |
| T3 | Chunk-local matrix form of forward and backward; four-term decomposition of abar; carry-out costate | PROVED §4; VERIFIED exactly (all chunkings × all reset patterns, T ≤ 6) |
| T4 | Conservation law `abar_t - abar_{t+1} = <y_t,ybar_t> - <x_t,xbar_t>`; rectangle = rowsum−colsum = telescoped form | PROVED §5; VERIFIED exactly |
| T5 | Chunk-transfer monoid: boundary states and boundary costates need no C×C tensor; chunks independent given them | PROVED §6; VERIFIED exactly |
| P1–P3 | Rounding bounds: rectangle sum, rowsum−colsum, two constructions of L | PROVED §7 (standard model); P1 checked numerically |
| — | All formulas marked CLAIMED in `BRIEF_COMMON.md` §1 | **correct**; three statements need sharpening, see §11 |

No CLAIMED formula was found wrong. Sharpenings (§11): (1) the "final-state cotangent Lam_{T+1}" must enter as
`Lam_T = Phi + c_T ybar_T^T` (no gamma factor); (2) "cancellation-free" is true only for the structural
cancellation — the rectangle sum still has signed terms; (3) "abar needs only G, Z, L" holds only for zero carries.

## 1. Setting and notation

Steps t = 1..T. Inputs a_t ∈ R, r_t ∈ {0,1}, b_t, c_t ∈ R^n, x_t ∈ R^p, H_0 ∈ R^{n×p}.

    gamma_t = (1 - r_t) exp(a_t),    H_t = gamma_t H_{t-1} + b_t x_t^T,    y_t = H_t^T c_t.            (1.1)

Nothing below uses a_t ≤ 0 except the rounding bound P3. `<A,B> = tr(A^T B)`.
For 0 ≤ j ≤ i ≤ T let `L_ij := prod_{k=j+1..i} gamma_k` (empty product: L_ii = 1). Immediate from the definition:

    L_ik = L_ij L_jk  (k ≤ j ≤ i),   in particular   L_ij = L_ik gamma_k L_{k-1,j}   for j < k ≤ i.          (1.2)

A scalar loss l depends on the outputs y_1..y_T and (optionally) directly on the final state H_T.
`ybar_t := dl/dy_t`, `Phi := dl/dH_T` (direct dependence only; default 0). So

    dl = sum_t <ybar_t, dy_t> + <Phi, dH_T>.                                                              (1.3)

Chunking: arbitrary 0 = t_0 < t_1 < ... < t_Q = T; chunk q = steps s..e with s = t_{q-1}+1, e = t_q, length C = e-s+1 ≥ 1.

## 2. Theorem T1 (costate adjoint) — PROVED

Define the costates backward by

    Lam_T := Phi + c_T ybar_T^T,      Lam_t := gamma_{t+1} Lam_{t+1} + c_t ybar_t^T   (t = T-1, ..., 1),      (2.1)

and the boundary costates `K_t := Lam_t - c_t ybar_t^T`, i.e. `K_T = Phi`, `K_t = gamma_{t+1} Lam_{t+1}` (t < T),
and `K_0 := gamma_1 Lam_1`. Then

    cbar_t = H_t ybar_t,   bbar_t = Lam_t x_t,   xbar_t = Lam_t^T b_t,
    abar_t = gamma_t <Lam_t, H_{t-1}>   (= 0 when r_t = 1),        Hbar_0 = gamma_1 Lam_1 = K_0.            (2.2)

**Proof.** Differentiate (1.1) with r fixed:

    dH_t = gamma_t dH_{t-1} + E_t,   E_t := dgamma_t H_{t-1} + db_t x_t^T + b_t dx_t^T,                     (2.3)
    dy_t = dH_t^T c_t + H_t^T dc_t,                                                                       (2.4)
    dgamma_t = gamma_t da_t        (for r_t = 1: gamma_t ≡ 0, so dgamma_t = 0 = gamma_t da_t).              (2.5)

Step 1. `<ybar_t, dH_t^T c_t> = c_t^T dH_t ybar_t = <c_t ybar_t^T, dH_t>` and `<ybar_t, H_t^T dc_t> = <H_t ybar_t, dc_t>`.
Insert (2.4) in (1.3): `dl = sum_t <H_t ybar_t, dc_t> + A`, with `A := sum_{t=1..T} <c_t ybar_t^T, dH_t> + <Phi, dH_T>`.
This gives cbar_t.

Step 2. Since `c_t ybar_t^T = Lam_t - K_t` for every t and K_T = Phi,
`A = sum_{t=1..T} <Lam_t, dH_t> - sum_{t=1..T} <K_t, dH_t> + <K_T, dH_T> = sum_{t=1..T} <Lam_t, dH_t> - sum_{t=1..T-1} <gamma_{t+1} Lam_{t+1}, dH_t>`.

Step 3. By (2.3), `<Lam_t, dH_t> = <gamma_t Lam_t, dH_{t-1}> + <Lam_t, E_t>`. Hence
`A = sum_t <Lam_t, E_t> + sum_{t=1..T} <gamma_t Lam_t, dH_{t-1}> - sum_{t=2..T} <gamma_t Lam_t, dH_{t-1}>`
(index shift t+1 → t in the last sum) `= sum_t <Lam_t, E_t> + <gamma_1 Lam_1, dH_0>`. This gives Hbar_0.

Step 4. `<Lam_t, E_t> = dgamma_t <Lam_t, H_{t-1}> + <Lam_t, db_t x_t^T> + <Lam_t, b_t dx_t^T>
= gamma_t <Lam_t, H_{t-1}> da_t + <Lam_t x_t, db_t> + <Lam_t^T b_t, dx_t>` by (2.5). ∎

**Lemma 2.1 (closed forms) — PROVED.** For 0 ≤ m ≤ t ≤ T and 1 ≤ t ≤ e ≤ T:

    H_t   = L_tm H_m + sum_{j=m+1..t} L_tj b_j x_j^T,                                                     (2.6)
    Lam_t = sum_{i=t..e} L_it c_i ybar_i^T + L_et K_e.                                                    (2.7)

Proof of (2.6): induction on t. t = m is trivial. `H_{t+1} = gamma_{t+1} H_t + b_{t+1} x_{t+1}^T`; multiply (2.6) by
gamma_{t+1} and use `gamma_{t+1} L_tj = L_{t+1,j}`, `L_{t+1,t+1} = 1`.
Proof of (2.7): downward induction on t. t = e: `Lam_e = K_e + c_e ybar_e^T` is the definition of K_e.
`Lam_{t-1} = gamma_t Lam_t + c_{t-1} ybar_{t-1}^T`; multiply (2.7) by gamma_t and use `gamma_t L_it = L_{i,t-1}`. ∎

Remark (skip term of PROBLEMS.md, `y_t += D x_t`): adds `xbar_t += D^T ybar_t`, `Dbar = sum_t ybar_t x_t^T`; nothing else changes.

## 3. Theorem T2 (log-domain representation with resets) — PROVED

Let `atil_t` be any finite reals with `atil_t = a_t` whenever r_t = 0 (the code uses atil_t = 0 at resets), and

    S_i := sum_{k=1..i} atil_k  (S_0 = 0),      sig_i := sum_{k=1..i} r_k  (sig_0 = 0).

Then for all 0 ≤ j ≤ i ≤ T:  `L_ij = [sig_i = sig_j] exp(S_i - S_j)`.                                      (3.1)

**Proof.** `sig_i - sig_j = sum_{k=j+1..i} r_k` is the number of resets in (j, i], a non-negative integer.
If it is 0, every k in (j, i] has r_k = 0, so gamma_k = exp(a_k) = exp(atil_k) and
`L_ij = exp(sum_{k=j+1..i} atil_k) = exp(S_i - S_j)`. If it is ≥ 1, some gamma_k = 0, so L_ij = 0, and the right side
is 0 times a finite number. S is a finite sum of finite numbers, so no `(-inf) - (-inf)` occurs. ∎

Corollaries. (i) Only differences enter, so S and sig may be restarted at 0 at s-1 in each chunk (index "0" of the
chunk = carry-in slot): `d_i := L_{i,s-1} = [sig_i = 0] exp(S_i)`, `le_j := L_{e,j} = [sig_e = sig_j] exp(S_e - S_j)`.
(ii) Differentiating (3.1) through S gives `dL_ij/da_k = [j < k ≤ i] L_ij` for r_k = 0, and for r_k = 1 the true
derivative 0 equals `[j<k≤i] L_ij` as well because L_ij = 0 whenever a reset lies in (j, i]. Hence autodiff through
(S, sig) yields the correct abar **including abar_k = 0 at resets, without masking a**.
(iii) `S_i - S_j = sum_{k=j+1..i} atil_k` may be formed either as a difference of prefix sums ("diff") or by direct
summation ("direct"); both are the same real number (rounding: §7 P3).
(iv) A hard decay a_t = -inf is the same operator as r_t = 1; the code maps it to a reset.

## 4. Theorem T3 (chunk-local matrix form; four-term decomposition) — PROVED

Fix a chunk s..e. Carry-in state `Hin := H_{s-1}`; carry-in costate `Lin := K_e` (= gamma_{e+1} Lam_{e+1} for e < T,
= Phi for e = T). Chunk matrices: `Cm, Bm` (C×n, rows c_i, b_j), `X, Ybar` (C×p), `L = (L_ij)_{s≤i,j≤e}` with L_ij := 0
for i < j, vectors `d_i = L_{i,s-1}`, `le_j = L_{e,j}`, scalar `delta := L_{e,s-1} = d_e`, and

    G = Cm Bm^T,   Z = Ybar X^T,   M = L∘G,   N = L∘Z,   W = L∘G∘Z      (C×C; G_ij = c_i^T b_j, Z_ij = ybar_i^T x_j).

**Forward.**

    Y    = M X + diag(d) Cm Hin,                                                                          (4.1)
    H_e  = delta Hin + Bm^T diag(le) X.                                                                   (4.2)

**Backward.**

    Xbar = M^T Ybar + diag(le) Bm Lin,                                                                    (4.3)
    Cbar = N Bm     + diag(d)  Ybar Hin^T,                                                                (4.4)
    Bbar = N^T Cm   + diag(le) X Lin^T,                                                                   (4.5)
    abar_k = sum_{i=k..e} sum_{j=s..k-1} W_ij + sum_{i=k..e} wH_i + sum_{j=s..k-1} wL_j + delta <Lin, Hin>,   (4.6)
             wH_i := d_i c_i^T Hin ybar_i,     wL_j := le_j b_j^T Lin x_j,
    Lout := gamma_s Lam_s = Cm^T diag(d) Ybar + delta Lin.                                                (4.7)

`Lout` is the carry-in costate K_{s-1} of the previous chunk and equals Hbar_0 when s = 1. Hence the backward of one
chunk needs exactly that chunk's (a, r, B, C, X, Ybar) and the two n×p matrices Hin, Lin.

**Proof.** Lemma 2.1 with m = s-1 and with e the chunk end gives, for s ≤ t ≤ e (and d_{s-1} := 1),

    H_t = d_t Hin + sum_{j=s..t} L_tj b_j x_j^T,        Lam_t = sum_{i=t..e} L_it c_i ybar_i^T + le_t Lin.     (4.8)

(4.1): `y_i = H_i^T c_i = d_i Hin^T c_i + sum_{j≤i} L_ij (b_j^T c_i) x_j`, i.e. row i of Y is `sum_j M_ij x_j^T + d_i c_i^T Hin`.
(4.2): (4.8) at t = e.
(4.3): `xbar_j = Lam_j^T b_j = sum_{i≥j} L_ij (c_i^T b_j) ybar_i + le_j Lin^T b_j`, row j = `sum_i M_ij ybar_i^T + le_j b_j^T Lin`.
(4.4): `cbar_i = H_i ybar_i = d_i Hin ybar_i + sum_{j≤i} L_ij (x_j^T ybar_i) b_j`, row i = `sum_j N_ij b_j^T + d_i ybar_i^T Hin^T`.
(4.5): `bbar_j = Lam_j x_j = sum_{i≥j} L_ij (ybar_i^T x_j) c_i + le_j Lin x_j`, row j = `sum_i N_ij c_i^T + le_j x_j^T Lin^T`.
(4.6): by (2.2) and (4.8),
`abar_k = gamma_k < sum_{i=k..e} L_ik c_i ybar_i^T + le_k Lin ,  d_{k-1} Hin + sum_{j=s..k-1} L_{k-1,j} b_j x_j^T >`.
Expand the four products and apply (1.2) four times:
`L_ik gamma_k L_{k-1,j} = L_ij`;  `L_ik gamma_k d_{k-1} = L_{i,s-1} = d_i`;  `le_k gamma_k L_{k-1,j} = L_ej = le_j`;
`le_k gamma_k d_{k-1} = L_{e,s-1} = delta`. Finally `<c_i ybar_i^T, b_j x_j^T> = (c_i^T b_j)(x_j^T ybar_i) = G_ij Z_ij`,
`<c_i ybar_i^T, Hin> = c_i^T Hin ybar_i`, `<Lin, b_j x_j^T> = b_j^T Lin x_j`.
(4.7): `gamma_s Lam_s = sum_i gamma_s L_is c_i ybar_i^T + gamma_s le_s Lin` and `gamma_s L_is = d_i`, `gamma_s le_s = delta`. ∎

**Reset-aware reading (all are special cases of the proof, which never divides by gamma).**
The proof holds for arbitrary real gamma_k, so every identity holds with resets anywhere. Exactly which factors each term carries:

| situation | consequence (exact) |
|---|---|
| reset at any k in the chunk | every term of (4.6) for that k carries gamma_k ⇒ abar_k = 0 term by term (also in floating point) |
| reset at the chunk's first step s | d ≡ 0, delta = 0: Hin does not enter Y, Cbar, abar, H_e; Lout = 0 |
| reset at the chunk's last step e | le = e_C (le_e = 1, others 0), delta = 0; Lin still enters xbar_e, bbar_e |
| reset at the next chunk's first step e+1 | lives in Lin = gamma_{e+1} Lam_{e+1} = 0, **not** in this chunk's L |
| consecutive resets k, k+1 | row k of L is the unit vector e_k; column k is e_k |
| r_1 = 1 | Hbar_0 = 0 and Y does not depend on H_0 |
| chunk of length 1 | L = [1], rectangle empty, abar_s = gamma_s (c_s^T Hin ybar_s + <Lin, Hin>) |
| reset between j and i (j < k ≤ i) | L_ij = 0: the pair (i, j) contributes to nothing |

d_i contains gamma_s..gamma_i (so it includes the chunk's own first step); le_j contains gamma_{j+1}..gamma_e (so it
excludes gamma_{e+1}).

## 5. Theorem T4 (conservation law; three forms of abar) — PROVED

**(a) Conservation law.** With `rho_t := <K_t, H_t>` (t = 0..T; rho_T = <Phi, H_T>), for every t = 1..T

    abar_t = rho_{t-1},        rho_{t-1} - rho_t = <y_t, ybar_t> - <x_t, xbar_t>.                           (5.1)

So `abar_t - abar_{t+1} = <y_t,ybar_t> - <x_t,xbar_t>` with the convention abar_{T+1} := <Phi, H_T>, and for k in a chunk s..e

    abar_k = <Lin, H_e> + sum_{i=k..e} ( <y_i, ybar_i> - <x_i, xbar_i> ).                                  (5.2)

Proof. `abar_t = gamma_t <Lam_t, H_{t-1}> = <K_{t-1}, H_{t-1}>`. Evaluate `<Lam_t, H_t>` twice.
With `H_t = gamma_t H_{t-1} + b_t x_t^T`: `<Lam_t, H_t> = abar_t + b_t^T Lam_t x_t = abar_t + <x_t, xbar_t>`.
With `Lam_t = K_t + c_t ybar_t^T`: `<Lam_t, H_t> = rho_t + c_t^T H_t ybar_t = rho_t + <y_t, ybar_t>`. Equate. ∎
The same two lines give the Euler identities `<b_t, bbar_t> = <x_t, xbar_t>` and `<c_t, cbar_t> = <y_t, ybar_t>`.
(5.1) holds at resets too (then abar_t = 0, i.e. the tail sum in (5.2) cancels <Lin,H_e> exactly).

**(b) Row/column sums are GEMM outputs.** With W including its diagonal, from (4.1), (4.3):

    <y_i, ybar_i> = rowsum_i(W) + wH_i,        <x_j, xbar_j> = colsum_j(W) + wL_j.                          (5.3)

Proof. `<y_i,ybar_i> = sum_j L_ij G_ij x_j^T ybar_i + d_i c_i^T Hin ybar_i`; `<x_j,xbar_j> = sum_i M_ij ybar_i^T x_j + le_j b_j^T Lin x_j`. ∎

**(c) Rectangle identity.** For any C×C matrix W and k in the chunk,

    sum_{i=k..e} ( rowsum_i(tril W) - colsum_i(tril W) ) = sum_{i ≥ k > j} W_ij =: Rect_k(W).              (5.4)

Proof. `sum_{i≥k} rowsum_i` runs over `A_k = {(i,j): i ≥ k, j ≤ i}`; `sum_{i≥k} colsum_i` runs over
`T_k = {(i,j): i ≥ j ≥ k}`. A pair of A_k has either j < k (then it is in `R_k = {i ≥ k > j}`) or j ≥ k (then
i ≥ j ≥ k, it is in T_k); and T_k ⊂ A_k, R_k ⊂ A_k, R_k ∩ T_k = ∅. So A_k = R_k ⊔ T_k and the difference is the sum over R_k.
The diagonal W_ii lies in T_k and cancels. ∎

**(d) Plain autodiff equals (5.4).** For zero carries, `l = sum_{i≥j} L_ij G_ij Z_ij + const`; by T2(ii)
`dL_ij/dS_i = L_ij`, `dL_ij/dS_j = -L_ij`, so `Sbar_m = rowsum_m(W) - colsum_m(W)` and, S being a prefix sum,
`abar_k = sum_{i≥k} Sbar_i = Rect_k(W)` by (5.4). With carries, (5.2)+(5.3) give
`abar_k = Rect_k(W) + sum_{i≥k} wH_i - sum_{i≥k} wL_i + <Lin, H_e>`, and by (4.2)
`<Lin, H_e> = delta <Lin,Hin> + sum_{j=s..e} wL_j`; therefore `-sum_{i≥k} wL_i + sum_{j=s..e} wL_j = sum_{j<k} wL_j`
and (4.6) is recovered — a second, independent proof of the four-term decomposition.

So the three evaluations
**(R)** `Rect_k(W)`, **(RC)** reverse cumsum of `rowsum - colsum` of the same W, **(T)** reverse cumsum of
`<y_i,ybar_i> - <x_i,xbar_i>` (needs no C×C tensor at all, only the GEMM outputs Y and Xbar)
are equal in exact arithmetic, for any resets and any carries (with the carry terms of (4.6) added to R/RC).
(R) adds only the |R_k| needed terms; (RC) and (T) add and subtract the whole triangle T_k, diagonal included.
Cancellation-free-in-structure O(C²) evaluation of (R): `V_kj = sum_{i≥k} W_ij` (suffix cumsum down the strictly
lower columns), `abar_k = sum_{j<k} V_kj`.

## 6. Theorem T5 (chunk-transfer monoid; two-phase schedule) — PROVED

From (4.2) and (4.7), with `delta_q := L_{t_q, t_{q-1}}`, `R_q := Bm_q^T diag(le^(q)) X_q`, `P_q := Cm_q^T diag(d^(q)) Ybar_q`:

    H_{t_q}     = delta_q H_{t_{q-1}} + R_q            (forward over q),                                   (6.1)
    K_{t_{q-1}} = delta_q K_{t_q}     + P_q            (backward over q, K_{t_Q} = Phi, K_0 = Hbar_0).      (6.2)

`delta_q, d^(q), le^(q)` are one scalar and two C-vectors, obtained in O(C) from T2 (one column and one row of L).
The pairs (delta, R) with `(delta_2,R_2)•(delta_1,R_1) := (delta_2 delta_1, delta_2 R_1 + R_2)` form a monoid
(identity (1,0); `((3)•(2))•(1) = (d3 d2 d1, d3 d2 R1 + d3 R2 + R3) = (3)•((2)•(1))`), so (6.1), (6.2) are scans
(sequential O(Q n p), or parallel prefix of depth log Q). Consequences:

1. All boundary states and all boundary costates are computable **without any C×C tensor**: Q GEMMs of n×C×p each
   plus a scalar-coefficient scan (`boundary_states`, `boundary_costates` in the reference code).
2. Given `Hin` and `Lin`, each chunk's forward (4.1) and backward (4.3)–(4.6) is independent of every other chunk.
   C×C workspace is therefore purely transient and bounded by the number of chunks processed at once.
3. Shard-to-shard wire per boundary and head: n·p scalars forward (H) and n·p backward (K).

## 7. Rounding statements (standard model, `gam_m := m u/(1 - m u)`)

**P1 (rectangle sum) — PROVED; checked.** For the evaluation "suffix cumsum down columns, then row sum" applied to
any floating-point matrix What: `|fl(Rect_k(What)) - Rect_k(What)| ≤ gam_{C-2} sum_{i≥k>j} |What_ij|`, hence
`|fl(Rect_k(What)) - Rect_k(W)| ≤ sum_{R_k} |What_ij - W_ij| + gam_{C-2} sum_{R_k} |What_ij|`.
Proof: `Vhat_kj = sum_{i=k..e} What_ij (1+th_ij)`, |th| ≤ gam_{e-k} (recursive summation of e-k+1 terms);
`fl(sum_{j=s..k-1} Vhat_kj) = sum_j Vhat_kj (1+ph_j)`, |ph| ≤ gam_{k-s-1}; `(1+th)(1+ph) = 1+ps`, |ps| ≤ gam_{C-2}. ∎
`verify_cancellation.py` checks the first inequality on every row: max observed err/bound = 3.7e-2 (≤ 1).
The terms W_ij = L_ij G_ij Z_ij have mixed signs, so the intrinsic condition number
`sum_{R_k}|W| / |sum_{R_k} W|` remains; (R) is not componentwise accurate in general.

**P2 (rowsum−colsum on the same What) — PROVED.** Every What_ij with i ≥ k enters once through its row and every
What_ij with j ≥ k once more through its column, each through at most 2C-1 additions:
`|fl - Rect_k(What)| ≤ gam_{2C-1} ( sum_{R_k}|What| + 2 sum_{T_k}|What| )`.
The amplification over P1 is `1 + 2 sum_{T_k}|W| / sum_{R_k}|W|`; T_k contains the undamped diagonal `W_ii = G_ii Z_ii`
(C-k+1 entries with L_ii = 1) while every entry of R_k carries the factor gamma_k = exp(a_k).
For the telescoped form (T) with Y and Xbar coming from *separately rounded* GEMMs, the T_k part does not even cancel
before summation, so the GEMM relative error (not the summation u) multiplies `sum_{R_k}|W| + 2 sum_{T_k}|W|`
(INDICATIVE measurements in §9.4; a rigorous engine-model bound is the precision analyst's job).

**P3 (two constructions of L, a_t ≤ 0) — PROVED.**
"diff": `|fl(Shat_i - Shat_j) - (S_i - S_j)| ≤ u|S_i - S_j| + (1+u)(gam_{i-1}|S_i| + gam_{j-1}|S_j|)`, i.e. an absolute
exponent error ~ u·max|S| in **every** entry, hence relative error ~ 2 gam_C max|S| in L_ij even next to the diagonal.
"direct" (`D_ij = sum_{k=j+1..i} atil_k` summed as such; same-sign terms): `Dhat_ij = D_ij (1+th)`, |th| ≤ gam_{i-j-1},
hence relative error of L_ij ≤ gam_{C-1}|D_ij| (+ exp rounding) and absolute error ≤ gam_{C-1} max_x x e^{-x} = gam_{C-1}/e.
Both cost C² additions per chunk. Proofs: Higham's recursive-summation bound applied to the prefix sums / to the column sums. ∎

## 8. Reference implementation

`/workspace/claude-work/scratch/coord1/alg-a2/semisep_ref.py` (numpy; dtype-generic: float64, complex128, object
arrays of `Fraction`/`LogQ`, mpmath, sympy).

    forward_seq(a, r, B, C, X, H0=None, return_states=False)          -> Y, HT [, Hall]
    adjoint_seq(a, r, B, C, X, Ybar, H0=None, HbarT=None)             -> dict(abar, Bbar, Cbar, Xbar, H0bar)
    make_boundaries(T, C)                                             -> [0, C, 2C, ..., T]
    forward_chunked(a, r, B, C, X, boundaries, H0=None)               -> Y, Hb (Q,n,p), HT     # Hb[q] = H_{t_q}, q < Q
    adjoint_chunked(a, r, B, C, X, Ybar, boundaries, Hb, HbarT=None)  -> dict(...)             # scheme (ii)
    adjoint_chunked_zero_state(a, r, B, C, X, Ybar, boundaries, H0=None, HbarT=None)           # scheme (iii)
    boundary_states(a, r, B, X, boundaries, H0=None)                  -> Hb, HT                # (6.1), no CxC
    boundary_costates(a, r, C, Ybar, boundaries, HbarT=None)          -> Lb (Q,n,p), H0bar     # (6.2), no CxC
    chunk_forward(a, r, B, C, X, Hin)                                 -> Y, Hout               # (4.1), (4.2)
    chunk_backward(a, r, B, C, X, Ybar, Hin, Lin)                     -> abar, Bbar, Cbar, Xbar, Lout   # (4.3)-(4.7)
    adjoint_rowcol_single_chunk(a, r, B, C, X, Ybar)                  -> abar, Sbar            # form (RC), zero carries
    L_ext(a, r, method=None), rect_sum(W), LogQ

Shapes: a (T,), r (T,), B, C (T,n), X, Ybar (T,p), H0, HbarT (n,p); `HbarT` is Phi of (1.3).
`semisep_ref.L_METHOD ∈ {"direct" (default), "diff"}` selects the construction of S_i − S_j (T2(iii)).
a_t = −inf is treated as a reset. `LogQ(q)` is an exact scalar "log of a positive rational" so that the log-domain
code path itself runs in exact arithmetic.

## 9. Verification (measured; nothing rounded in my favour)

### 9.1 Exact arithmetic — `verify_exact.py` (28 s), log `verify_exact.log`
Part 1, `Fraction` data and `LogQ` log-decays (a_t = log q_t, q_t ∈ {1/7..9/7} ∪ {1}, i.e. both signs of a_t),
T = 1..6, (n,p) ∈ {1,2}² (T = 6: (2,1),(2,2)), **all 2^T reset patterns × all 2^(T−1) chunkings**, nonzero H_0 and Phi,
~15 % zero entries in B, C, X. Ground truth for every cotangent: `sympy.diff` of the loss built from the sequential
definition (1.1), independent of all formulas above.

| check | cases | max error |
|---|---|---|
| `L_ext` (both constructions) == prod gamma | 752 | 0 |
| `forward_chunked` == `forward_seq` (Y, boundary states, H_T), `boundary_states` | 9552 | 0 |
| `adjoint_seq` == sympy.diff | 376 | 0 |
| `adjoint_chunked`, `adjoint_chunked_zero_state` == sympy.diff (all 5 cotangents) | 9552 each | 0 |
| chunk-locality: each chunk alone with (Hin, Lin) reproduces its slice and its carry-out costate | 9552 | 0 |
| abar == 0 at resets | 25032 positions | 0 |
| single chunk: (RC) == (R) == truth | 376 | 0 |
| conservation law (5.1) and Euler identities | 1800 steps | 0 |

Part 2, sympy with symbolic a_t and true `exp` (gamma_t = exp(a_t) or 0), T = 4, n = p = 2, every input a symbol:
chunked forward − sequential and chunked adjoint − `sympy.diff(loss)` simplify to **0 identically** for all 8 chunkings
× 6 reset patterns (48 cases), alternating the two L constructions.

### 9.2 mpmath, 80 digits (brief asked 50) — `verify_mpmath.py` (10 s), log `verify_mpmath.log`
8 cases, T ∈ [37, 43], n, p ∈ [1, 4], Q ∈ [2, 13] random ragged chunks (lengths 1..31), 6–10 resets each incl. first/last
step of a chunk, consecutive, r_1 ∈ {0,1}; "strong" cases have a_t ∈ [−6, 0] plus a_t = −700 and a_t = 0 entries
(sum a down to −2211). Truth: complex-step (h = 1e−60) on the sequential definition.
Error = max abs and max|err|/max|ref| per quantity, worst over cases:

| comparison | max abs | max rel |
|---|---|---|
| forward chunk vs seq (Y, H_T) | 1.69e−80 | 1.86e−81 |
| abar / Bbar / Cbar / Xbar / H0bar, chunk vs seq | ≤ 1.69e−80 | ≤ 3.19e−81 |
| all cotangents, chunk vs complex-step | ≤ 3.37e−80 | ≤ 5.78e−81 |
| single chunk: (R) vs seq / (RC) vs seq | 8.43e−81 / 2.53e−80 | 2.56e−81 / 1.59e−80 |

Overall max relative error 1.59e−80.

### 9.3 float64 — `verify_float64.py` (12 s), log `verify_float64.log`, data `verify_float64.json`
16 small scenarios (T = 100, C = 24 so T is not divisible by C, n = 4, p = 3): generic with resets at a chunk's
first step / last step / straddling a boundary / three consecutive; r_1 = 1; ragged chunking (Q = 22, lengths 1..21);
S = −80 in every chunk (with and without resets); S_T = −80 overall; a_t = −700 ×8 + a_t = −800 ×4 (exp underflows to 0)
+ a_t = −inf ×2; a_t = −700 for all t (sum a = −70000); a_t = 0 with and without resets; zero weights (b_t = 0 on ~50 %
of steps, c_t = 0 and x_t = 0 on ~20 %); B ≡ 0; reset at every step; C = 1; C = T; badly scaled data (rows of B, columns
of C, X scaled by 10^U(−4,4)). References: sequential float64, complex-step on the sequential definition over **all**
T(1+2n+p)+np coordinates (exact in h, see script header), central differences on 25 random coordinates per input,
and a 50-digit mpmath evaluation of the definition on the same float64 inputs.
`abs` = max abs error over the 15 O(1)-scaled scenarios (the badly scaled one, with |values| up to ~3e10, is listed
separately); `nrel` = max|err|/max|ref|; `crel` = max componentwise relative error.

| comparison (default "direct" L) | abs | abs (badly scaled) | nrel | crel |
|---|---|---|---|---|
| forward chunk vs seq | 2.13e−14 | 7.63e−6 | 4.02e−16 | 5.53e−13 |
| forward chunk vs mp truth | 1.02e−14 | 8.91e−7 | 3.43e−16 | 6.49e−14 |
| adjoint (worst of 5 cotangents) chunk vs seq | 1.05e−13 | 2.86e−6 | 5.73e−16 | 3.04e−12 |
| adjoint chunk vs complex-step | 1.01e−13 | 1.91e−6 | 6.58e−16 | 4.67e−12 |
| adjoint chunk vs mp truth | 6.80e−14 | 2.87e−6 | 4.32e−16 | 1.93e−12 |
| (sequential costate vs mp truth, for comparison) | 8.28e−14 | 8.01e−7 | 5.28e−16 | 2.23e−12 |
| zero-state scheme vs boundary-state scheme | 4.44e−16 | 0 | 4.74e−17 | 3.31e−15 |
| central differences vs chunk (sampled) | 7.60e−9 | 1.82e−1 | 4.01e−9 | — |

With the "diff" construction of L the same table reads nrel ≤ 7.56e−14 (forward 5.82e−14), abs ≤ 1.17e−12; the worst
case is the a_t = −700 scenario, as P3 predicts (|S| up to 3.7e3 inside a chunk); in the scenarios with |S_chunk| ≤ 104
it is nrel ≤ 5.7e−15. `crel` values of 1e−12 are intrinsic (signed sums; the sequential recursion shows the same).
Central differences cannot resolve cotangents below eps·|l|/h (e.g. abar ~ 1e−304 when all a_t = −700); those inputs
are skipped and listed in the log, the complex-step and mpmath references cover them. abar is exactly 0.0 at every
reset in every scenario.

Large scenarios, T = 2052 (not divisible by 64/128/256), n = 64, p = 48, ~1.4 % resets incl. straddling ones, 10 % zero
rows in B, nonzero H_0 and Phi; reference = sequential float64 and sequential 80-bit long double:

| decay | C | L | fwd chunk-vs-seq abs / nrel | adj chunk-vs-seq abs / nrel | adj vs long double nrel |
|---|---|---|---|---|---|
| S ≈ −80 per 64 steps | 64 / 128 / 256 | direct | 4.26e−14 / 5.00e−16 | ≤ 1.71e−13 / ≤ 9.42e−16 | ≤ 6.20e−16 |
| S ≈ −80 per 64 steps | 64 / 128 / 256 | diff | ≤ 1.02e−12 / ≤ 1.19e−14 | ≤ 3.01e−12 / ≤ 1.46e−14 | ≤ 1.46e−14 |
| a ~ U(−0.1, 0) | 64 / 128 / 256 | direct | 7.11e−14 / 4.90e−16 | ≤ 1.31e−12 / ≤ 1.30e−15 | ≤ 1.18e−15 |
| a ~ U(−0.1, 0) | 64 / 128 / 256 | diff | ≤ 3.13e−13 / ≤ 2.16e−15 | ≤ 4.09e−12 / ≤ 2.27e−15 | ≤ 2.17e−15 |

(sequential float64 vs long double: forward 4.0e−16 / 4.7e−16, adjoint 3.4e−16 / 5.0e−16.)

### 9.4 The three forms of abar in floating point — `verify_cancellation.py` (3 s), log `verify_cancellation.log`
Single chunk, zero carries, C ∈ {64, 128}, n = p = 8, truth = 40-digit mpmath on the same rounded inputs.
All operations in one IEEE format (VERIFIED on these inputs):

| quantity | format | (R) rectangle | (RC) rowsum−colsum | (T) telescoped |
|---|---|---|---|---|
| relative L2 error of abar; 8 configs = {S_C=−8, −80, −80 + hard steps, −80 + resets} × C ∈ {64,128} | binary64 | 1.8e−16 … 3.1e−16 | 4.1e−16 … 2.6e−15 | 5.4e−16 … 4.2e−15 |
| same | binary32 | 6.3e−8 … 1.8e−7 | 1.8e−7 … 1.5e−6 | 2.1e−7 … 1.3e−6 |
| max componentwise rel. error with four hard steps a_t ∈ {−10,−20,−30,−40} | binary64 | 1.4e−13 | 4.1e+2 | 1.3e+3 |
| same | binary32 | 3.7e−5 | 1.3e+11 | 2.6e+11 |
| \|abar\| at reset positions | binary64 / binary32 | 0 / 0 (exact) | 3.0e−14 / 1.3e−5 | 3.7e−14 / 1.1e−5 |

INDICATIVE, A1 engine model (every GEMM = `matmul_1_8_7_acc32`, 1-term; everything else binary32), n = p = 64, 5 seeds,
relative L2 error of abar, median [max]:

| C, S_C | (R) | (RC) on the same W | (T) from the GEMM outputs Y, Xbar |
|---|---|---|---|
| 64, −8 | 2.92e−3 [4.07e−3] | 2.92e−3 [4.07e−3] | 8.47e−3 [1.42e−2] |
| 64, −80 | 3.92e−3 [4.29e−3] | 3.92e−3 [4.29e−3] | 4.47e−2 [6.99e−2] |
| 128, −8 | 3.19e−3 [3.97e−3] | 3.19e−3 [3.97e−3] | 5.08e−3 [1.56e−2] |
| 128, −80 | 3.52e−3 [5.21e−3] | 3.52e−3 [5.21e−3] | 2.16e−2 [4.44e−2] |

Reading: the "~1e−2 relative error in abar" of problem A1 is reproduced by form (T) (rowsum/colsum taken from
separately rounded GEMM outputs). (R) and (RC) on one shared W sit at the entrywise (1,8,7) error of G and Z
(3–5e−3); the rectangle identity alone therefore does **not** reach the 5e−5 target with 1-term GEMMs — G and Z
themselves need more precision. This is a measurement, not a bound.

### 9.5 Accuracy of L — `verify_L_precision.py`, log `verify_L_precision.log` (VERIFIED on these inputs)
Frobenius-relative error of the (C+1)×(C+1) matrix L, worst of 5 draws, reference long double:

| format | C | S_C | "diff" exp(S_i − S_j) | "direct" |
|---|---|---|---|---|
| binary32 | 64 / 128 / 256 | −80 | 7.6e−7 / 1.2e−6 / 1.6e−6 | 2.2e−8 / 3.3e−8 / 4.3e−8 |
| binary32 | 64 / 128 / 256 | −8 | 2.8e−7 / 3.3e−7 / 5.8e−7 | 5.6e−8 / 6.5e−8 / 7.8e−8 |
| binary64 | 256 | −80 | 3.0e−15 | 5.7e−17 |

For A1: forming L by prefix-sum differences in binary32 already spends ~8–16 % of the 1e−5 forward budget at
S_C = −80; direct summation (same C² additions) reduces it to < 0.5 %.

## 10. Retention and multiply-add accounting — `retention_counts.py`, log `retention_counts.log`, data `retention_counts.json`

Shapes: a [Bt,H,T]; B, C [Bt,Gr,T,n] (shared by H/Gr heads); X, Y, Ybar [Bt,H,T,p]; states [Bt,H,n,p]; T = Q·C;
`alpha := Gr/H`. Counts are per batch element. "Retained" = held between the end of the forward and the start of the
backward, beyond the inputs (a, r, B, C, X, H_0) and Ybar.

**(i) Reverse-mode autodiff of the pairwise-contracted einsum + state passing.** Tape model: exp saves its output,
Hadamard product and GEMM save both operands, add/cumsum/subtract save nothing. No autodiff framework is installed
on the box, so scheme (i) was implemented as an explicit op-by-op tape in numpy (`retention_counts.py`, Part 1b);
its measured tape size equals the formula below and its cotangents agree with scheme (ii) to ≤ 2.7e−15 (norm-relative).

| retained tensor | shape | scalars |
|---|---|---|
| L (exp output; read by the exp-VJP and by Gbar = Mbar∘L) | [H,Q,C,C] | H Q C² |
| G = C B^T (read by Lbar = Mbar∘G) | [Gr,Q,C,C] | Gr Q C² |
| M = L∘G (read by Xbar = M^T Ybar) | [H,Q,C,C] | H Q C² |
| U = C Hin (operand of d∘U) | [H,Q,C,p] | H Q C p |
| V = le∘X (operand of B^T V) | [H,Q,C,p] | H Q C p |
| d, le (exp outputs) | [H,Q,C] ×2 | 2 H Q C |
| Hin (operand of C Hin and of delta·Hin) | [H,Q,n,p] | H Q n p |
| **total (i)** | | **T[(2H+Gr)C + 2Hp + 2H] + Q H n p** |

(A framework that masks after `exp` instead of before keeps one more [H,Q,C,C] tensor.)

**(ii) Boundary-state scheme.** Retained: `Hb` [H,Q−1,n,p] = **(Q−1) H n p** scalars (Hb[0] = H_0 is an input). No C×C tensor.
**(iii) Zero-state scheme.** Retained: **0**. During its own backward it holds the Q recomputed boundary states
(Q H n p, transient) — or, equivalently, the Q boundary costates from (6.2) while sweeping chunks forward.
Transient C×C workspace of (ii)/(iii) per chunk in flight: forward (H+Gr)C² (L→M in place, G per group); backward
(3H+Gr)C² (L, M→W in place, Z→N in place, G per group).

**Multiply-adds in GEMMs (leading terms; dense GEMMs, triangular structure not exploited — halve the C² terms if it is).**
Per head and chunk; Cbar and Bbar use `sum_{h in group} N_h` so that B, C GEMMs are per group:

| pass | GEMMs | multiply-adds per head-chunk |
|---|---|---|
| forward (all schemes) | G; M X; C Hin; B^T(le∘X) | alpha C² n + C² p + 2 C n p |
| backward (i) | Mbar = Ybar X^T; M^T Ybar; Gbar B; Gbar^T C; 4 carry GEMMs | 2 alpha C² n + 2 C² p + 4 C n p |
| backward (ii) | (i) + recompute G | 3 alpha C² n + 2 C² p + 4 C n p |
| backward (iii) | (ii) + recompute R_q = B^T(le∘X) | 3 alpha C² n + 2 C² p + 5 C n p |
| sequential recurrence, forward / costate backward | — | 3 C n p / 6 C n p (and T H n p retained states) |

Elementwise extras per head-chunk: forward C² additions + C(C+1)/2 exp + C² multiplies; backward (ii)/(iii) the same L
recomputation plus 3 C² multiplies (M, N, W) and C² additions (rectangle sums); (i) 3 C² multiplies and 2 C² additions.
The (ii)/(iii) GEMM constants were confirmed by instrumenting the reference kernels (Part 1: exact match for three shapes,
alpha = 1).

Numbers, H = 64, Gr = 8, C = 64, n = p = 64 (alpha = 1/8), per batch element, binary32 bytes:

| T | Q | retained (i) [C×C part] | retained (ii) | (iii) | fwd MA | bwd MA (i) | (ii) | (iii) |
|---|---|---|---|---|---|---|---|---|
| 1024 | 16 | 2.163e7 [8.913e6] = 82.5 MB | 3.932e6 = 15.0 MB | 0 | 8.389e8 | 1.678e9 | 1.711e9 | 1.980e9 |
| 2048 | 32 | 4.325e7 [1.783e7] = 165 MB | 8.126e6 = 31.0 MB | 0 | 1.678e9 | 3.355e9 | 3.423e9 | 3.959e9 |
| 4096 | 64 | 8.651e7 [3.565e7] = 330 MB | 1.652e7 = 63.0 MB | 0 | 3.355e9 | 6.711e9 | 6.845e9 | 7.919e9 |
| 8192 | 128 | 1.730e8 [7.130e7] = 660 MB | 3.329e7 = 127 MB | 0 | 6.711e9 | 1.342e10 | 1.369e10 | 1.584e10 |
| 16384 | 256 | 3.460e8 [1.426e8] = 1320 MB | 6.685e7 = 255 MB | 0 | 1.342e10 | 2.684e10 | 2.738e10 | 3.168e10 |
| 32768 | 512 | 6.921e8 [2.852e8] = 2640 MB | 1.340e8 = 511 MB | 0 | 2.684e10 | 5.369e10 | 5.476e10 | 6.335e10 |

Backward GEMM work relative to (i): (ii) ×1.020, (iii) ×1.180 at C = 64; ×1.038 / ×1.115 at C = 256 (n = p = 64);
×1.020 / ×1.180 at H = 128, Gr = 16, C = n = p = 128. Retention at C = 256, T = 1024: (i) 4.522e7 scalars (172.5 MB),
(ii) 7.864e5 (3.0 MB). Full tables for three configurations are in the log/JSON.

Honest crossover notes.
* (ii) is not flop-free: it recomputes G (one alpha C² n GEMM per head-chunk, +2–4 % backward GEMM work here) and L
  (C(C+1)/2 exp per head-chunk). Keeping only G ([Gr,Q,C,C], 1/(2/alpha+1) = 1/17 of the C×C retention at alpha = 1/8)
  removes the GEMM overhead entirely; this is a valid intermediate point if "no C×C" is relaxed.
* Against the *sequential* recurrence the chunked forward has fewer GEMM multiply-adds only when
  `C ≤ n p/(alpha n + p)` (56.9 for n = p = 64, 113.8 for n = p = 128, alpha = 1/8); at C = 64, n = p = 64 the ratio is
  1.042, at C = 256 it is 2.167. The chunked form buys depth/parallelism, not flops; a "zero regression at N = 1024"
  claim has to be made against scheme (i), not against the sequential recurrence.
* In (ii) the boundary states are as large as n/C times the input X (equal to X for n = C).

## 11. CLAIMED formulas of the brief: verdict

| brief §1 claim | verdict |
|---|---|
| costate recursion and cbar, bbar, xbar, abar, Hbar_0 | correct (T1) |
| "final-state cotangent Lam_{T+1}" | **sharpen**: the recursion as written multiplies it by an undefined gamma_{T+1}. Correct: `Lam_T = Phi + c_T ybar_T^T` with Phi = dl/dH_T; i.e. the last chunk's Lin is Phi itself. (If a successor segment exists, Phi = gamma_{T+1} Lam_{T+1} of that segment.) |
| rectangle identity, equality with rowsum−colsum/reverse cumsum, V-evaluation | correct (T4), also with resets; additionally rowsum_i = <y_i,ybar_i> − wH_i and colsum_j = <x_j,xbar_j> − wL_j |
| "Cancellation-free O(C²) evaluation" | **sharpen**: free of the structural (triangle) cancellation only; W_ij have mixed signs (bound P1, condition number sum\|W\|/\|sum W\|) |
| chunk-boundary four-term decomposition, resets by exp(S_i − S_j) → L_ij | correct (T3), for resets anywhere and ragged chunks. Precisely: d_i = L_{i,s−1} includes gamma_s; le_j = L_{e,j} excludes gamma_{e+1}, which sits inside Lin |
| brief §2 "abar needs only G, Z, L" | **sharpen**: true for zero carries; in general also Hin, Lin through `Ybar Hin^T` and `X Lin^T` (both already needed for Cbar, Bbar), O(C n p) |

## 12. Files (all under `/workspace/claude-work/scratch/coord1/alg-a2/`)

| file | purpose | wall |
|---|---|---|
| `semisep_ref.py` | reference implementation (API §8) | — |
| `verify_exact.py` / `.log` | §9.1 | 28 s |
| `verify_mpmath.py` / `.log` | §9.2 | 10 s |
| `verify_float64.py` / `.log` / `.json` | §9.3 | 12 s |
| `verify_cancellation.py` / `.log` | §9.4 (imports `verify/float_formats.py` read-only) | 3 s |
| `verify_L_precision.py` / `.log` | §9.5 | < 2 s |
| `retention_counts.py` / `.log` / `.json` | §10 | < 2 s |

All scripts are deterministic (fixed seeds inside) and were run with `OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1`.

## 13. Follow-ups suggested to the coordinator (CONJECTURED / open)

1. **Banded selective adjoint (A1).** abar's engine error is set by the entrywise (1,8,7) error of G and Z inside the
   rectangle, weighted by L_ij. Since L_ij decays away from the diagonal, a 2-term correction of G and Z restricted to
   the band where L_ij exceeds a threshold might reach 5e−5 at < 3 GEMM-equivalents on average. Untested.
2. **Conservation law as a free checksum.** `sum_{i in chunk} (<y_i,ybar_i> − <x_i,xbar_i>) = abar_s − <Lin,H_e>` costs
   O(Cp) and involves only GEMM outputs; it could detect (or bound) low-precision GEMM error per chunk at run time.
   Whether it can also *correct* the (R) estimate is open.
3. **Checkpointed boundary states.** Storing every k-th boundary state and recomputing the rest by (6.1) interpolates
   between (ii) and (iii): retention (Q/k) H n p, extra work ≤ C n p per recomputed chunk, no C×C. The optimal k under a
   memory budget is a one-line minimisation, not done here.
