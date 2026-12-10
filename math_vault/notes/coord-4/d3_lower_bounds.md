# D3: lower bounds on scalars and rounds for shard-parallel divergences (coord-4, d3-theorist)

Problem: `PROBLEMS.md` D3. This note builds on `theorems/THM-D1-streaming-divergence-monoids.md` (cited as D1) and its
audit `notes/coord1/HUNT-D1.md` (cited as HUNT). The monoids and statistics are D1's and are not repeated here.
Machine check: `python verify/d3_rank_ref.py` (33 s, 0 failures). It uses mpmath at 60 digits, exact forward-mode
differentiation of closed-form gradients, and checks those gradients against forward-mode differentiation of the loss
value (max difference 1e-59). Sympy is used for the decoder Hessians.

## 0. Verdicts on the conjectures in the brief

| conjecture | verdict |
|---|---|
| 1. The mixed Hessian of a one-round protocol has rank ≤ k² | **Corrected: the bound is rank ≤ k** (Thm A), and it is attained (KL: k = 3, rank 3). Φ's k×k mixed block has k² entries, but its rank is at most k. |
| 2a. One-round ⇔ f is a finite combination of t^a (log t)^j. KL, reverse KL, χ², Hellinger², Tsallis/α, Rényi and the entropy-weighted KL are one-round | **True** (HUNT Thm 1 + Thm A). Minimal k: D1 Thm 3 / HUNT Thm 2. Matching rank lower bound: §4. |
| 2b. For JSD, TV and triangular, the mixed-Hessian rank between two shards grows without bound | **False for the pointwise mixed Hessian.** For every f-divergence and every shard size, rank ∂²L/∂u_s∂u_t ≤ 4 (Prop. 2); JSD, TV and triangular attain exactly 4. **True for the stacked (Nerode) mixed Hessian**: it has full rank 2n_s, certified up to n_s = 10. The stacked matrix is the right invariant. |
| 2c. Two rounds are necessary for JSD/TV/triangular, and two suffice | **True.** A universal 2-round protocol works for every f-divergence with 2 + 2 scalars (§6). Lower bound m₁ + m₂ ≥ 4 (Thm C). |
| 2d. The max-shift folds into the same all-reduce | **True** (Prop. M). With a softcap the shift costs 0 extra scalars; without one it costs one extra scalar per distinct exponent vector. |
| 3. Backward needs zero extra rounds for one-round losses. Does JSD need 2 or 3 rounds for forward plus backward? | **0 extra rounds** for local cotangents. **JSD forward + backward: 2 rounds, 4 scalars**, optimal in both (§6). D1's third *pass* is a local re-read, not a communication round. |
| 4. CE and the mean penalty | CE: 1 scalar if the value is formed at the shard that owns the target, 2 if every shard needs it. Mean penalty: 1 scalar. Both need 0 extra rounds (§7). |

## 1. Model

Logits x, y ∈ R^M, p = softmax x, q = softmax y. Optionally a softcap is applied first: z = τ tanh(u/τ). Coordinates are
partitioned into shards I_1..I_P with n_s = |I_s|. Shard s holds u_s = (x_i, y_i)_{i∈I_s} ∈ U_s ⊂ R^{2n_s}, an open
set. Everything is per row. Rows are independent, so all Hessians are block-diagonal over rows and every lower bound
below adds up over rows (N rows: N·k).

**R-round protocol.** In round r, shard t sends b_r^t = a_r^t(u_t, β_{<r}) ∈ R^{m_r}. All shards then receive
β_r = (b_r^1..b_r^P) (all-gather). An all-reduce is the special case in which only Σ_t b_r^t is used, so lower bounds in
the all-gather model also hold for all-reduce.
- *Value requirement:* L(u) = Φ(β_1..β_R).
- *Cotangent requirement:* ∇_{u_s}L(u) = G_s(u_s, β_1..β_R) for every s.

A *one-round protocol with k scalars* has R = 1 and m_1 = k. **Regularity:** messages are C¹. The value decoder Φ is C²,
or the cotangent maps G_s are C¹, as stated in each result.

**Remark (smoothness is essential).** Without regularity on the encoders, one real per shard always suffices. The cube
[−τ,τ]^{2n} is a continuous image of [0,1] under a Peano–Hilbert curve γ (Hahn–Mazurkiewicz), and γ has a Borel right
inverse σ (take the least preimage, which exists because preimages are compact). Send a_s = σ(u_s) ∈ R. Then
Φ(a) = L(γ(a_1),…,γ(a_P)) and G_s(u_s,a) = ∇_{u_s}L(u_s, γ(a_{−s})) are continuous. So k = 1 works for every continuous
L, with continuous decoders and discontinuous, numerically useless encoders. With *continuous* encoders, invariance of
domain already gives the counting bounds of HUNT Thm 1–2. The rank statements below need C¹ encoders.

**Softcap does not change ranks.** For s ≠ t, ∂²L/∂u_s∂u_t = C_s (∂²L/∂z_s∂z_t) C_t with C = diag(1 − z²/τ²) invertible.
No second derivative of tanh enters a cross-shard block. Checked: `[softcap]`, error 1e-61.

## 2. Theorem A (Abelson-type rank lemma, one round)

Let L = Φ(A_1(u_1),…,A_P(u_P)) with A_s ∈ C¹ into R^k and Φ ∈ C². Let s ≠ t.
(a) H_st(u) := ∂²L/∂u_s∂u_t = DA_s(u_s)^T Φ_{st} DA_t(u_t), with Φ_st = ∂²Φ/∂a_s∂a_t ∈ R^{k×k}. Hence
**rank H_st ≤ rank Φ_st ≤ k**.
(b) (*stacked / Nerode form*) Fix u_s. For any configurations w_1..w_J of the other shards, the stacked matrix
S_s = [H_st(u_s,w_1) | … | H_st(u_s,w_J)] satisfies rank S_s ≤ rank DA_s(u_s) ≤ k. Likewise the gradient span satisfies
ν_s := dim span_w ∇_{u_s}L(u_s,w) ≤ k (D1 Lemma 1), and rank S_s ≤ ν_s.
(c) If only the cotangent requirement holds, with G_s ∈ C¹ and no smoothness assumed for the value decoder, then (a)
still holds: H_st = D_{a_t}G_s · DA_t.

*Proof.* By the chain rule, ∇_{u_s}L = DA_s(u_s)^T ∇_{a_s}Φ(A(u)). DA_s(u_s) does not depend on u_t, so differentiating in
u_t gives (a). No second derivative of A appears. For (b), every column of every block lies in range DA_s(u_s)^T, which
has dimension at most k. Gradients lie in the same range, and the columns of S_s are derivatives of the curve
w ↦ ∇_{u_s}L(u_s,w), which stays inside that subspace, so rank S_s ≤ ν_s. (c) is the chain rule applied to
G_s(u_s, A_1(u_1),…). ∎

(b) does **not** follow from the cotangent requirement alone, because G_s may be nonlinear in the broadcast. Example: the
JSD cotangent is a smooth function of (u_s, Z_p, Z_q, K_p, K_q), yet JSD is not one-round. The stacked bound comes from
the *value* decoder.

## 3. Theorem C (multi-round rank bound) and Prop. 2 (pointwise rank ≤ 4)

**Theorem C.** In an R-round protocol with C¹ messages and C¹ cotangent maps G_s, rank H_st ≤ m_1 + … + m_R for s ≠ t.
Restricting to the round-1 fiber T_t := ker D_{u_t}b_1^t gives rank(H_st|_{T_t}) ≤ m_2 + … + m_R.
*Proof.* Fix all shards other than t. For t' ≠ t, b_r^{t'} depends on u_t only through β_{<r}. Its row space therefore
lies in that of D_{u_t}β_{<r}, and only b_r^t adds at most m_r new rows. By induction,
rank D_{u_t}β_{≤R} ≤ Σ_r m_r. Then H_st = D_βG_s · D_{u_t}β. On T_t the round-1 rows vanish. ∎

**Prop. 2 (pointwise rank of softmax-coupled separable losses).** Let L = Σ_i ψ(x_i, y_i, A, B) with
A = log Σe^{x}, B = log Σe^{y} and ψ ∈ C². This covers every f-divergence, including JSD, TV (smooth surrogate) and
triangular. For s ≠ t,

    H_st = R_s^T Y_t + E_s^T R_t = [R_s; E_s]^T [Y_t; R_t],

where:
- R_s = [[p_s^T, 0], [0, q_s^T]] = ∂(A,B)/∂u_s;
- E_s = [∂_{(A,B)}∂_{(x_i,y_i)}ψ]_{i∈I_s} ∈ R^{2×2n_s};
- Y_t = E_t + (Ψ'' − diag(Ψ_A, Ψ_B)) R_t, with Ψ = Σ_k ψ(z_k, A, B).

So **rank H_st ≤ 4 for every shard size**.
*Proof.* ∇_{u_s}L = ∇_zψ(z_s) + R_s^T(Ψ_A, Ψ_B)^T. Differentiate in u_t:
1. ∇_zψ(z_s) depends on u_t only through (A,B). This gives E_s^T R_t.
2. ∂p_i/∂u_t = −p_i ∂A/∂u_t, and likewise for q. This gives −R_s^T diag(Ψ_A, Ψ_B) R_t.
3. ∂_{u_t}(Ψ_A, Ψ_B) = E_t + Ψ'' R_t.
∎

More generally, c global coupling scalars give rank ≤ 2c. The geometric-mean JS has c = 3 (A, B, log Σp^{1−a}q^a).

**f-divergences, exact value.** Write ψ = q g(σ), with g = f∘exp, q = e^{y−B} and σ = x − y − A + B. The 4×2 block of
[R_s; E_s] belonging to coordinate i is q_i times rows built from four functions of σ_i:
- r_1 = (e^σ, 0)
- r_2 = (0, 1)
- r_3 = (−g'', g''−g')
- r_4 = (g''−g', 2g'−g−g'')

Suppose c·r ≡ 0. Adding its two component equations gives (c_4−c_3)g' − c_4 g = −c_1e^σ − c_2. This forces g into a
space of exponential polynomials whose sum with span{1, e^σ} has dimension ≤ 3, i.e. K ≤ 3. Here
K = deg lcm(P_g, z(z−1)) is HUNT's minimal one-round dimension (K = ∞ when f is not exp-poly). Two independent
dependencies would force g ∈ span{1, e^σ}, i.e. f affine. Using rank ≤ K from Thm A for K = 3, and [Y_t; R_t] =
(invertible)·[E_t; R_t]:

    rank H_st = min(K, 4)   at generic points, for non-affine f.

The proof uses n_s, n_t ≥ 4 to pick points with full rank; n = 2 suffices numerically.
Certified: `[pointwise]`, n ∈ {2,4,8,12}, gap σ_{r+1}/σ_r ≤ 1e-58. KL, reverse KL, χ², Hellinger², Tsallis and Rényi
give 3; Jeffreys, t log²t, t²log t − 3√t, JSD_{0.3}, JSD_{0.5}, triangular and smooth TV give 4. `[coord-fn]` checks the
four-function rank directly.

**Consequences.**
1. The pointwise Abelson bound can never certify more than 4 scalars for any f-divergence. It cannot separate JSD (rank 4)
   from Jeffreys (rank 4). Non-one-roundness is invisible to it.
2. Combined with Thm C, any protocol for the cotangents of JSD, TV or triangular, in any number of rounds, sends
   ≥ 4 scalars per shard in total. With the standard round 1 (Z_p^t, Z_q^t), the fiber rank is 2 (`[rounds]`), so m_2 ≥ 2.
   In general, m_2 ≥ 4 − m_1.

## 4. One-round classification and the matching rank bound

**Theorem B.**
(i) *Classification.* An f-divergence (f continuous) has a one-round protocol with k independent of shard sizes iff
g = f∘exp is an exponential polynomial on (−4τ, 4τ). Equivalently, f is a finite combination of t^a (log t)^j on
(e^{−4τ}, e^{4τ}), i.e. the span of the dilates t ↦ f(ct) is finite-dimensional. A message of a one-round protocol is a
continuous state, so this is HUNT Thm 1 (box version, continuity only; it covers non-smooth TV).

Self-contained C¹ proof of "only if". x̄_j = p_j(f'(r_j) − A_p) = (e^{x_j}/Z_p)(h(d_j − s) − A_p), with
h(σ) = f'(e^σ), d_j = x_j − y_j and s = log(Z_p/Z_q). The shift s sweeps an interval as the other shards vary (HUNT
Lemma 1). By Thm A(b), span_{s'}{(e^{x_j}h(d_j−s'))_j} + span{e^{x_s}} has dimension ≤ k for every n_s and every choice
of d's. So the translates of h span a finite-dimensional space, hence h is exp-poly (HUNT Lemma 3), and so is f.

(ii) *Minimal k* equals K (HUNT Thm 2) for f-divergences, and equals the D1 table values (D1 Thm 3):
- 3 for KL, reverse KL and the α-family (Rényi, Tsallis, Hellinger², χ²);
- 4 for Jeffreys and e^{−κH}KL;
- 5 for geometric-mean JS.

(iii) *Matching rank bound.* The stacked rank equals k exactly. Hence Thm A(b) is tight, and every one-round protocol
needs k ≥ K.
*Proof for f-divergences.* Write L = F(Σ). F is real-analytic and homogeneous of degree 0, and has no null direction
(HUNT Thm 2 Step 3). Suppose span{∇²F(X)δ} ⊂ c^⊥ on an open set. Then c·∇F ≡ κ, and differentiating Euler's identity
∇F(X)·X = 0 along c gives κ = 0. So c is a null direction, i.e. c = 0. Columns of S_s are D_s^T∇²F(Σ_s+Σ_t(w))D_t(w).
For generic data with n_t ≥ ⌈K/2⌉, D_t is onto, so the column space is D_s^T R^K, of dimension K once n_s ≥ ⌈K/2⌉. ∎
*Proof for geomJS and e^{−κH}KL.* These are not homogeneous. Sympy gives det ∇²F ≠ 0 (`[sympy]`), so already the
pointwise rank is k. One exception: for e^{−κH}KL, det ∇²F = c·κ²(κ+1)·K_{KL}. **At κ = −1 the pointwise rank drops to 3
while the stacked rank stays 4** (`[entKL kappa=-1]`). This is a second example where the pointwise bound is not tight.

Certified stacked ranks (`[stacked]`, J = n_s + 2 configurations, 60 digits):
- One-round losses: k at every n_s ≥ ⌈k/2⌉. KL, reverse KL, χ², Hellinger², Tsallis and Rényi give 3; Jeffreys, t log²t
  and entKL give 4; t²log t − 3√t and geomJS give 5. The gap σ_{k+1}/σ_k is ≤ 1e-58 at every n_s ≥ 4 (at n_s = 2 the
  matrix is simply full for k ≥ 4).
- JSD_{0.3}, JSD_{0.5}, triangular and smooth TV: **2n_s (full) for n_s = 2, 4, 6, 8, 10**. σ_min/σ_1 ≥ 1e-24, which is
  more than 1e34 above the 60-digit noise floor.

Each block adds at most 2 new directions: the E_s rows at a new shift. So J ≥ n_s − 1 configurations are needed. With
J = 10 at n_s = 12 the rank is exactly 2 + 2J = 22.

**Pointwise rank is not always the right count.** For K ≥ 5 f-divergences such as t²log t − 3√t, pointwise rank is 4 < 5
= stacked rank = minimal k. The 2-round protocol of §6 is then *cheaper in scalars* (4) than the optimal one-round
protocol (5): a genuine rounds-versus-scalars trade-off.

## 5. Prop. M (the max-shift folds into the same round)

Let the statistics have the form T_a = e^{α_a x + β_a y}π_a(x,y) with π_a polynomial. All D1 statistics do. Group the
slots by their exponent vector e = (α, β) and keep a running max m_e of α x + β y per group. The monoid element is
(m_e, S̃_a) with the invariant S̃_a = Σ_{block} e^{α_a x_i + β_a y_i − m_{e(a)}} π_a. The merge is

    M_e = max(m_e, m'_e),   S̃_a'' = S̃_a e^{m_{e(a)} − M_{e(a)}} + S̃'_a e^{m'_{e(a)} − M_{e(a)}},

and it preserves the invariant (direct substitution).

The result of any bracketing is the unique pair (max over the union, invariant sums over the union). So ⊕ is associative
and commutative with identity (−∞, 0), and the whole computation is **one** all-reduce with a user-defined commutative op,
or one all-gather of P(k + #groups) scalars folded locally.

In the reduced element every factor is ≤ 1, and the arg-max coordinate contributes e^0 to each pure-exponential slot.
Hence there is no overflow, and no underflow to 0 of the partition sums. Checked in binary64 with logits in [−900, 900]
and random merge trees: relative error 1.5e-15 (`[max-shift]`). Only a collective restricted to {sum, max} with no custom
op, such as NCCL all-reduce, turns this into 2 rounds (max, then sum). Under softcap, every exponent lies in a fixed
interval of length 2τ(|α|+|β|). A fixed shift to its top end needs no max, and stays in binary32/bf16 normal range while
2τ(|α|+|β|) < 87, e.g. τ < 43 for KL and τ < 14.5 for χ². In exact arithmetic the maxima carry no information, and the
rank theory is silent on them: max is not C¹. Their cost is floating-point range, not information.

## 6. Adjoint rounds

**One-round losses: 0 extra rounds.** After the all-reduce of Σ, every shard forms g = ∇F(Σ) and computes
x̄_i = Σ_a g_a ∂_xT_a(z_i) and ȳ_i locally (D1 (2.1)), then ū = x̄(1 − x²/τ²). Row-sharded parameters (rows of W_0, B,
b) have local cotangents.

**Replicated cotangents (h̄, and R for Ā).** These are sums over shards. One option is a second all-reduce of d (+ d for
h̄^q, + r) scalars. The other is to fold them into round 1 (deferred-linear, D1 Thm 2). This needs only
**k + k_x(d + r) + k_y d** scalars, where k_x = dim span{∂_xT_a} and k_y = dim span{∂_yT_a}. D1 used k(1 + 2d + r).
For KL, k_x = k_y = 2, with streams Σc e^x W, Σc e^x(x−y)W, Σc e^y W_q and Σc e^x W_q.
**Prop. H (lower bound).** Any one-round C¹ protocol for (L, h̄^p) in which shard s's rows W_{0,i} are free sends
≥ ν^x_s (d − 1) scalars, where ν^x_s = dim span_w x̄_s(w) (= 2 for KL).
*Proof.* Directions δW with δW_i h = 0 leave the logits unchanged, so D_{W_s}h̄[δW] = Σ_i ū_i(w) δW_i. The functionals
η^T Σ_i ū_i(w)δW_i, taken over all w and η, span span_w{ū_s(w)} ⊗ (h^⊥)*. Apply Thm A(b) to the vector output. ∎
The gap to the upper bound is k + k_x (not closed).

**JSD_λ (and every smooth f-divergence): exactly 2 rounds and 4 scalars for value plus all local cotangents.**
- Round 1: (Z_p, Z_q).
- Round 2: A_p = Σ_i p_i f'(r_i) and A_q = Σ_i q_i(f(r_i) − r_i f'(r_i)), with r = p/q.
- Then D_f = A_p + A_q (since Σ p f'(r) = Σ q r f'(r)), x̄_j = p_j(f'(r_j) − A_p), ȳ_j = q_j(f(r_j) − r_j f'(r_j) − A_q).
- For JSD, A_p = λK_p and A_q = (1−λ)K_q.

Checked against the dense value and gradient on 3 shards for JSD, triangular and smooth TV: error 1e-61 (`[2-round]`).
For exact TV, use σ_i = sign(p_i − q_i) with σ = 0 at ties, and A_p = ½Σpσ, A_q = −½Σqσ.

*Optimality.* One round is impossible (Thm B(i)). Any number of rounds needs m_1 + m_2 + … ≥ 4 (Thm C with Prop. 2).
**So forward plus backward takes 2 rounds, not 3**, and 2 + 2 scalars is optimal. D1's third pass is a local streaming
re-read (O(1) state), not a collective.

Variants:
- With replicated h̄^p: 2 rounds with round 2 = 2 + 2d (split ū^p_i = a_i − K_p b_i), or 3 rounds with 2, 2, d.
- Given round 1 = (Z_p, Z_q), round 2 must carry ≥ 2(d − 1) for h̄^p: the fiber version of Prop. H, where
  span{ū_s} = span{p∘ℓ(v), p} on the fiber.
- Value only: 2 + 1 scalars suffice.

## 7. Softcapped cross-entropy and the coordinate-mean penalty

**CE** L = −z_c + log Σ_i e^{z_i}, z = τ tanh(u/τ). H_st = −C_s p_s p_t^T C_t has rank 1. The gradient span is 2 at the
shard owning target c and 1 elsewhere (`[CE/mean]`).
- Protocol: one all-reduce of Z, i.e. 1 scalar. Under softcap the shift by τ is fixed, so there is no max. The owner
  forms L = −z_c + log Z, and every shard forms z̄_i = p_i − δ_ic: **0 extra rounds**.
- If every shard must decode the value from messages, the owner's message needs ≥ 2 (Thm A(b)). So the sum-all-reduce
  has k = 2: (Z^s, 1[c∈s]z_c).
- Without softcap: (max, sum) adds 1 scalar.
- z-loss ζ(log Z)²: no extra scalar.
- Label smoothing: the value needs Σ z_i (+1); the cotangent does not.

**Rank-1 coordinate-mean penalty** R = φ(m), m = (1/M)Σ_i z_i. H_st = (φ''/M²)c_s c_t^T has rank 1 (rank 0 if φ is
affine: then the cotangent φ'/M · c_i needs no communication at all).
- Protocol: 1 scalar, 0 extra rounds (ū_i = φ'(m)c_i/M).
- Without softcap, m = w̄^T h + b̄ with w̄ = (1/M)Σ_i W_{0,i}. One all-reduce of d + 1 per *weight update* then gives
  0 scalars per row. This beats 1 scalar per row iff N > d + 1. At d = 1024 that is a tie at N = 1024 and a win from
  N = 2048. Softcap destroys this structure.
- Added to a one-round divergence: k + 1 in the same all-reduce (upper bound).

## 8. Table (per row and shard; P ≥ 2, n_s, n_t ≥ max(2, ⌈k/2⌉), generic points)

"Stacked" is the stacked/Nerode rank; "pointwise" is the pointwise rank of H_st.

| loss | one-round? | min k, 1 round | pointwise | stacked | extra rounds for cotangents | 2-round cost | max-shift cost (no softcap) |
|---|---|---|---|---|---|---|---|
| KL, reverse KL | yes | 3 | 3 | 3 | 0 | (3) | +2 |
| χ², Hellinger², Tsallis_α, Rényi_α | yes | 3 | 3 | 3 | 0 | (3) | +2 or +3 |
| Jeffreys, t log²t | yes | 4 | 4 | 4 | 0 | 4 | +2 |
| t²log t − 3√t (K = 5) | yes | 5 | **4** | 5 | 0 | **4 < 5** | +4 |
| geometric-mean JS | yes | 5 | 5 | 5 | 0 | – | +3 |
| e^{−κH}KL, κ ≠ 0 | yes | 4 | 4 (**3 at κ = −1**) | 4 | 0 | – | +2 |
| JSD_λ, triangular, smooth TV | **no** | ∞ (2n_s) | 4 | 2n_s | – | **2 + 2, optimal** (Thm C) | +2 in round 1 |
| exact TV | no (HUNT Thm 1) | ∞ | n/a (not C²) | – | – | 2 + 2 (upper bound) | +2 |
| softcapped CE | yes | 1 (value at owner) / 2 (everywhere) | 1 | 1 (gradient span 2 at owner) | 0 | – | +1 |
| φ(mean z) | yes | 1 | 1 (0 if φ affine) | 1 | 0 | – | 0 |

Under softcap the max-shift costs 0 extra in every row of the table. For replicated cotangents add k_x(d + r) + k_y d to
the round (one round), or one extra all-reduce of 2d + r.

## 9. What is NOT proven

- **No bound for non-smooth, quantized or finite-bit messages.** Discontinuous encoders give k = 1 (§1). Bit complexity is
  not addressed. Continuous encoders are covered only through HUNT's invariance-of-domain results (counting bounds, not
  rank bounds).
- **Exact TV:** Thm C needs C¹ cotangent maps, so m_1 + m_2 ≥ 4 is proved only for the smooth surrogate. Exact TV is
  non-one-round via HUNT Thm 1.
- **Prop. 2:** "rank = min(K,4)" uses n_s, n_t ≥ 4 to pick full-rank points. For n = 2 it is numerical only. All rank
  statements are for generic points; on degenerate sets (p = q, ties, the κ = −1 family) ranks drop.
- **Value-only JSD in 2 rounds:** 2 + 1 is an upper bound. The lower bound m_1 ≥ 2 is only sketched (if one scalar is fixed
  in round 1, s still varies on the fiber, so round 2 faces a non-one-round problem). Not written as a proof.
- **Prop. H:** the gap k + k_x to the deferred-linear upper bound is open. Additivity over the (h̄^p, h̄^q, R) blocks is
  only sketched.
- **Mean penalty + divergence:** the lower bound k + 1 is not checked.
- **Not treated:** entropy-weighted Rényi and anchor laws (D1 gives one-round k = 4, 5; no D3 rank certificate here).
- **Model scope:** a "round" is one collective synchronization in the all-gather model. Latency and bandwidth schedules
  (ring all-reduce volume 2(P−1)/P) and pipelining across rows are not modelled.

## 10. Verification map (`verify/d3_rank_ref.py`)

| block | claim |
|---|---|
| `[grad]`, `[sym]` | closed-form gradients of 15 losses vs forward-mode of the value (1e-59); H_st = H_ts^T (1e-61) |
| `[pointwise]`, `[coord-fn]` | Prop. 2: rank ≤ 4, exact min(K,4) |
| `[stacked]` | Thm B(iii): stacked rank = k for one-round losses, 2n_s for JSD, TV and triangular |
| `[sympy]` | det ∇²F for KL, reverse KL, Jeffreys, Rényi, Tsallis, geomJS, entKL |
| `[softcap]` | rank invariance under softcap |
| `[rounds]` | Thm C fiber: JSD rank 4 → 2 on the round-1 fiber |
| `[2-round]` | universal f-divergence protocol, 3 shards |
| `[CE/mean]`, `[entKL kappa=-1]`, `[max-shift]` | §7, §4 degeneracy, Prop. M |

Rank certificate: rank r is accepted when σ_{r+1}/σ_r < 1e-20 and σ_r/σ_1 > 1e-40. Every gap observed is ≤ 1e-57; full
ranks have σ_min/σ_1 ≥ 1e-24 against a 1e-58 noise floor.
