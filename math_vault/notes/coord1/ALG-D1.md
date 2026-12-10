# ALG-D1 — exact algebra for the D1 streaming divergence monoids

Author: subagent `alg-d1` (symbolic algebraist) for coordinator `coord1`. Scratch: `scratch/coord1/alg-d1/`.
Status legend: **PROVED** (proof in this file), **SYM** (exact symbolic zero test, `sym_verify.py`),
**NUM** (numerical, precision and inputs stated), **CONJ** (conjectured / not verified).

## 0. Results at a glance

| target | per-coordinate statistics `T(x,y)` | `k` | `F(Σ)` | minimal? |
|---|---|---|---|---|
| KL(p‖q) | `(e^x, e^y, e^x (x−y))` | 3 | `S3/S1 − log S1 + log S2` | PROVED (Thm 1) |
| KL(q‖p) | `(e^x, e^y, e^y (y−x))` | 3 | `S3/S2 − log S2 + log S1` | PROVED |
| Jeffreys KL(p‖q)+KL(q‖p) | `(e^x, e^y, e^x (x−y), e^y (y−x))` | 4 | `S3/S1 + S4/S2` | PROVED |
| Rényi_α, Tsallis_α, Amari_α, Hellinger² (α=½), χ² (α=2), any `f(ρ_α)`, `f'≠0`, α∉{0,1} | `(e^x, e^y, e^{αx+(1−α)y})` | 3 | `f(ρ)`, `ρ = S3 S1^{−α} S2^{α−1}` | PROVED |
| `e^{−κH(p)}`·KL(p‖q), κ≠0 | `(e^x, e^y, x e^x, y e^x)` | 4 | `e^{−κ(log S1 − S3/S1)} [(S3−S4)/S1 − log S1 + log S2]` | PROVED |
| `e^{−κH(p)}`·Rényi_α, κ≠0 | `(e^x, e^y, x e^x, e^{αx+(1−α)y})` | 4 | `e^{−κ(log S1 − S3/S1)} (log S4 − α log S1 − (1−α) log S2)/(α−1)` | PROVED |
| anchor law, KL | rest: `(e^x, e^y, e^x(x−y), 0, 0)`; anchor `m0`: `(0,0,0,x_0,y_0)` | 5 | `kl_bin(σ(S4)‖σ(S5)) + (1−σ(S4)) (S3/S1 − log S1 + log S2)` | PROVED (Thm 2) |
| anchor law, `f(R_α)` | rest: `(e^x, e^y, e^{αx+(1−α)y}, 0, 0)`; anchor: `(0,0,0,x_0,y_0)` | 5 | `f(b0 + b1 ρ)`, `b0 = π_p^α π_q^{1−α}`, `b1 = (1−π_p)^α (1−π_q)^{1−α}` | PROVED |
| skew JSD_λ | **no finite `k` in one pass** (Thm 3); two passes: `T1 = (e^x, e^y)`, `T2 = (e^x ℓ(v), e^y (ℓ(v) − v))`, `v = y − x + s` | 2 + 2 | `−λ U1/Z_p − (1−λ) U2/Z_q` | one-pass impossibility PROVED; 2+2 not claimed minimal (value alone needs only 2+1) |
| `e^{−κH(p)}`·JSD_λ | `T1 = (e^x, e^y, x e^x)`, `T2` as above | 3 + 2 | `e^{−κH} · JSD` | not analysed for minimality |

None of the lead's candidate formulas needed correction (a, b, c, e all confirmed). What is new relative to the
brief: (i) the anchor law needs `k = 5` and cannot do with less; (ii) exact one-pass JSD is impossible for any
finite `k`; (iii) a general "deferred-linear" principle gives every per-row cotangent without a backward sweep;
(iv) JSD has an envelope identity (no `d/ds` terms) and a quadratic pilot-error bound; (v) a pilot-shifted
`φ`-form of KL is exact for any pilot, has `k = 3`, and has no catastrophic cancellation once the pilot error
satisfies `δc² ≲ KL` (amplification exactly 2 for an exact pilot).

Verification summary: 119/119 exact symbolic identities (`sym_verify.py`, 3 negative controls detected);
gradient-span ranks at 80 digits equal to `k` for all 14 one-pass targets (`minimality_rank.py`);
reference implementation vs complex-step and vs 80-digit mpmath: worst relative error **7.3e-15** over
20 targets and 63 edge-case configurations (`test_monoid_ref.py`).

## 1. Setting and notation

Per row: `x = τ tanh(u^p/τ)`, `y = τ tanh(u^q/τ)`, so `(x_i, y_i) ∈ B := (−τ, τ)²`; `p = softmax(x)`,
`q = softmax(y)`, `Z_p = Σ e^{x_i}`, `Z_q = Σ e^{y_i}`. An additive monoid of dimension `k` is
`Σ = Σ_i T(x_i, y_i) ∈ R^k`, loss `= F(Σ)`, `g := ∇F(Σ)`. Cotangents (generic rule):

    xbar_i = Σ_a g_a ∂_x T_a(x_i, y_i),   ybar_i = Σ_a g_a ∂_y T_a(x_i, y_i),
    ubar^p_i = xbar_i (1 − (x_i/τ)²),     ubar^q_i = ybar_i (1 − (y_i/τ)²),
    bbar = Σ_rows ubar^p,  hbar^p = W^{pT} ubar^p,  W0bar = Σ_rows ubar^p h^{pT},
    Bbar = α W0bar A^T,  Abar = α B^T W0bar = α G^T H^p,  G_n := Σ_i ubar^p_{n,i} B_i  (N×r).

All coupling between coordinates is carried by the `k` broadcast scalars `g` (per row).

## 2. Forward identities and exact cotangents

Every line below is SYM (M = 3, `α`, `κ`, `λ` symbolic) and NUM (reference implementation, §5).

### (a) KL
- KL(p‖q): `g = (−S3/S1² − 1/S1, 1/S2, 1/S1)`;
  `xbar_i = p_i [(x_i − y_i) − S3/S1] = p_i [log(p_i/q_i) − KL]`, `ybar_i = q_i − p_i`.
- KL(q‖p): `g = (1/S1, −S3/S2² − 1/S2, 1/S2)`; `xbar_i = p_i − q_i`, `ybar_i = q_i [log(q_i/p_i) − KL(q‖p)]`.
- Jeffreys: the log-partition terms cancel, `F = S3/S1 + S4/S2`, `g = (−S3/S1², −S4/S2², 1/S1, 1/S2)`.

### (b) α family
`ρ_α := Σ_i p_i^α q_i^{1−α} = S3 / (S1^α S2^{1−α})`, `r_i := e^{αx_i+(1−α)y_i}/S3` (geometric-mixture law).
For any differentiable `f`: `g = f'(ρ) ρ (−α/S1, −(1−α)/S2, 1/S3)`,

    xbar_i = α f'(ρ) ρ (r_i − p_i),      ybar_i = (1−α) f'(ρ) ρ (r_i − q_i).

| divergence | `f(ρ)` | `xbar_i` | `ybar_i` |
|---|---|---|---|
| Rényi_α | `log ρ/(α−1)` | `α/(α−1) (r_i − p_i)` | `q_i − r_i` |
| Tsallis_α | `(ρ−1)/(α−1)` | `α ρ (r_i − p_i)/(α−1)` | `ρ (q_i − r_i)` |
| Amari_α (`(1−ρ)/(α(1−α))`, →KL(p‖q) as α→1) | | `ρ (p_i − r_i)/(1−α)` | `ρ (q_i − r_i)/α` |
| Hellinger² `= ½Σ(√p−√q)² = 1 − ρ_{1/2}` | `1 − ρ` | `ρ (p_i − r_i)/2` | `ρ (q_i − r_i)/2` |
| χ²(p‖q) `= Σ(p−q)²/q = ρ_2 − 1` | `ρ − 1` | `2ρ (r_i − p_i)` | `ρ (q_i − r_i)` |

(Neyman χ²(q‖p) is α = −1.) Several α simultaneously: one extra statistic per α.

### (c) entropy-weighted losses `L = e^{−κH(p)} D`
`H(p) = log S1 − S3/S1` with `S3 = Σ x_i e^{x_i}`; `∂H/∂x_i = −p_i (log p_i + H)`. With `w := e^{−κH}`,
`g = w (∇D − κ D ∇H)`, i.e. for D = KL(p‖q), `T = (e^x, e^y, x e^x, y e^x)`:

    D = (S3 − S4)/S1 − log S1 + log S2,
    g1 = w [ −(S3−S4)/S1² − 1/S1 − κ D (S1 + S3)/S1² ],  g2 = w/S2,  g3 = w (1 + κ D)/S1,  g4 = −w/S1,
    xbar_i = e^{x_i} [ g1 + g3 (1 + x_i) + g4 y_i ]  =  w p_i [ log(p_i/q_i) − D + κ D (log p_i + H) ],
    ybar_i = g2 e^{y_i} + g4 e^{x_i}  =  w (q_i − p_i).

The dependence of `H(p)` on *all* coordinates enters coordinate `i` only through `(g1, g3)`: the term
`κ D w p_i (log p_i + H)` needs the global scalars `H`, `D`, `Z_p`, which are functions of `Σ`. No per-coordinate
information about other coordinates is needed in the backward sweep.
For D = Rényi_α, `T = (e^x, e^y, x e^x, e^{αx+(1−α)y})`:
`xbar_i = w [ α/(α−1) (r_i − p_i) + κ D p_i (log p_i + H) ]`, `ybar_i = w (q_i − r_i)`.
Generic wrapper (implemented as `EntropyWeighted`): append `x e^x` to any one-pass `T` whose first entry is
`e^x`; `g = w ((∇F_base, 0) − κ F_base ∇H)`; `k = k_base + 1`.

### (d) decoupled-anchor law
`P_{m0} = π_p := σ(x_{m0})`, `P_i = (1 − π_p) p̃_i` for `i ≠ m0` with `p̃ = softmax(x restricted to M∖{m0})`;
same for `Q` with `y`. Chain rules (SYM):

    KL(P‖Q)   = kl_bin(π_p‖π_q) + (1 − π_p) KL(p̃‖q̃),
    Σ_i P_i^α Q_i^{1−α} =: R_α = b0 + b1 ρ̃_α,   b0 = π_p^α π_q^{1−α},  b1 = (1−π_p)^α (1−π_q)^{1−α}.

Typed additive monoid (`k = 5`): a rest coordinate contributes `(T_rest(x_i,y_i), 0, 0)`, the anchor contributes
`(0, 0, 0, x_{m0}, y_{m0})` (logit pass-through). The element of any block is the plain sum, so the combine is
vector addition in R⁵: associative, commutative, identity 0, valid whether or not the block contains `m0`;
`F` is applied only to the total (which contains `m0` exactly once).

- KL: with `K := S3/S1 − log S1 + log S2`,
  `g = ((1−π_p)(−S3/S1² − 1/S1), (1−π_p)/S2, (1−π_p)/S1, π_p(1−π_p)[(S4 − S5) − K], π_q − π_p)`;
  rest: `xbar_i = (1−π_p) p̃_i [log(p̃_i/q̃_i) − K]`, `ybar_i = (1−π_p)(q̃_i − p̃_i)`;
  anchor: `xbar_{m0} = g4 = π_p(1−π_p)[(x_{m0} − y_{m0}) − K]`, `ybar_{m0} = g5 = π_q − π_p`.
- `f(R_α)` (Rényi `f = log R/(α−1)`, Tsallis, Amari):
  `g = f'(R) (−α b1 ρ̃/S1, −(1−α) b1 ρ̃/S2, b1 ρ̃/S3, α[b0(1−π_p) − b1 π_p ρ̃], (1−α)[b0(1−π_q) − b1 π_q ρ̃])`;
  rest: `xbar_i = α f'(R) b1 ρ̃ (r̃_i − p̃_i)`, `ybar_i = (1−α) f'(R) b1 ρ̃ (r̃_i − q̃_i)`; anchor: `(g4, g5)`.

An equivalent 5-dimensional encoding for KL is anchor ↦ `(0,0,0, kl_bin, 1−π_p)`; the pass-through form works
for every divergence unchanged.

### (e) skew JSD, two-pass form
`m = λp + (1−λ)q`, `s = log(Z_p/Z_q)`, `d_i = y_i − x_i`, `ℓ(v) = log(λ + (1−λ)e^v)`; then
`log(m_i/p_i) = ℓ(d_i + s)`, `KL(p‖m) = −U1/Z_p`, `KL(q‖m) = −U2/Z_q` (SYM), with
`U1 = Σ e^{x_i} ℓ(d_i+s)`, `U2 = Σ e^{y_i} [ℓ(d_i+s) − (d_i+s)]`. The lead's cotangents are **correct** (SYM):

    xbar_i = λ p_i [log(p_i/m_i) − KL(p‖m)]     = c^x · (e^{x_i} ℓ_i, e^{x_i}),        c^x = (−λ/Z_p, λ U1/Z_p²),
    ybar_i = (1−λ) q_i [log(q_i/m_i) − KL(q‖m)] = c^y · (e^{y_i}(ℓ_i − v_i), e^{y_i}),  c^y = (−(1−λ)/Z_q, (1−λ) U2/Z_q²).

**Envelope identity (PROVED, SYM).** Let `J(s')` be the two-pass value computed with an arbitrary pilot `s'`:
`J(s') = −λ Σ p_i ℓ(d_i+s') − (1−λ) Σ q_i [ℓ(d_i+s') − (d_i+s')]`. Then
`J'(s') = (1−λ) − Σ_i m_i ℓ'(d_i+s')` and `J''(s') = −Σ_i m_i ℓ''(d_i+s')`, `ℓ'' = ℓ'(1−ℓ') ∈ (0, ¼]`.
At `s' = s`: `ℓ'(d_i+s) = (1−λ) q_i/m_i`, so `J'(s) = 0`. Consequences:
1. the cotangent is the partial derivative at frozen `s` — no `∂s/∂x` terms and no extra "tangent" statistics;
2. `J''(s) = −λ(1−λ) Σ p_i q_i/m_i`, and since `Σ m_i = 1`, `−¼ ≤ J'' < 0` for every `s'`; by Taylor with
   Lagrange remainder **`0 ≤ JSD − J(s') ≤ (s' − s)²/8`**. An inexact pilot can only under-estimate, quadratically.
   (NUM: 28 cases, `δ ∈ [1e-6, 20]`, 80 digits, `jsd_envelope_taylor.py`; measured ratio to the bound 0.18–0.33.)

Value-only variant: `k2 = 1` (`Σ [λ p_i log(p_i/m_i) + (1−λ) q_i log(q_i/m_i)]`, each summand ≥ 0 because the
generator `f(t) = λ t log(t/(λt+1−λ)) − (1−λ) log(λt+1−λ)` is convex with `f(1) = f'(1) = 0`); the cotangents need
`KL(p‖m)` and `KL(q‖m)` separately, hence `k2 = 2`. Cancellation-free forms of the two pieces (SYM):
`KL(p‖m) = Σ p_i [t_i − log(1+t_i)]`, `t_i = m_i/p_i − 1 = (1−λ)(e^{d_i+s} − 1)`.

Entropy-weighted JSD (`ew_jsd`): pass 1 adds `x e^x` (so `H(p)` is known before pass 2);
`xbar_i = w λ p_i [log(p_i/m_i) − K_p] + κ w J p_i (log p_i + H)` — basis `(e^x ℓ, e^x, x e^x)`.

## 3. Minimality

### Lemma 1 (block-summary gradient-span bound) — PROVED
Let `L : B^n × B^m → R` and suppose the first `n` coordinates `P` can be summarised by `k'` numbers:
there are `E : B^n → R^{k'}` differentiable at `P` and `Φ(e, w)` differentiable in `e` at `E(P)` with
`L(P', w) = Φ(E(P'), w)` for all `P'` near `P` and all `w ∈ B^m`. Then

    dim span{ ∇_P L(P, w) : w ∈ B^m } ≤ rank DE(P) ≤ k'.

*Proof.* Chain rule: `∇_P L(P, w) = DE(P)^T ∇_e Φ(E(P), w) ∈ range(DE(P)^T)`, a fixed subspace. ∎

Special cases: an additive monoid (`E = Σ_{i≤n} T'_i(z_i)`, `Φ = F'(e + Σ_j T'_{n+j}(w_j))`; `T'_i` may depend on
the index, `F'` on `M`), any differentiable monoid `⊕`, the state of any one-pass streaming algorithm after `n`
coordinates, and the message of a shard holding these coordinates (→ D3). Only differentiability is used
(C¹ is not needed); without it the question is void (R² and R are in bijection).

### Lemma 2 (certificate) — PROVED
Let `L = F(Σ_i T_i(z_i))` be an explicit representation of dimension `k` (types allowed), `D(P) := [DT_1(z_1) | … |
DT_n(z_n)] ∈ R^{k×2n}`. If `rank D(P) = k` for some probes `P` and `{∇F(Σ(P, w)) : w}` spans `R^k`, then every
differentiable summary of the block `P` has `k' ≥ k`.
*Proof.* `∇_P L = D(P)^T g(Σ(P,w))` and `D(P)^T` is injective, so the span in Lemma 1 has dimension `k`. ∎

Both hypotheses hold when (i) no non-trivial linear combination of `T_1..T_k` is constant on `B` (then `n ≤ k`
points with `rank D = k` exist: add a point where a vector in the left kernel is not annihilated), and (ii) no
`c ≠ 0` has `c·∇F ≡ 0` on an open set of `Σ` (with `m ≥ k` background coordinates the reachable set contains an
open set, by (i) and the submersion theorem; `T`, `F` are real-analytic). So `M ≥ 2k` always suffices.

### Theorem 1 (one-pass targets) — PROVED
For every `M ≥ 2k` the dimensions in the table of §0 are minimal among differentiable block summaries, in
particular among additive statistics with C¹ `T`, `F` valid for all `M`.
*Proof.* (i): the listed `T_a` are `e^x, e^y`, exponentials `e^{αx+(1−α)y}` with a third exponent vector
(α∉{0,1}), and `x e^x, y e^x, e^x(x−y), e^y(y−x)`; differentiate a vanishing combination in `y`, then `x`.
(ii), case by case, for `c·g ≡ 0` on an open set:
- KL: `c1(−S3/S1² − 1/S1) + c2/S2 + c3/S1 = 0`; `∂/∂S3 ⇒ c1 = 0`, then `c2 = c3 = 0`. (KL(q‖p) by symmetry.)
- Jeffreys: `g = (−S3/S1², −S4/S2², 1/S1, 1/S2)`; `∂/∂S3, ∂/∂S4` kill `c1, c2`, then `c3 = c4 = 0`.
- `f(ρ_α)`: `g = f'(ρ)ρ (−α/S1, −(1−α)/S2, 1/S3)` with `f'(ρ)ρ ≠ 0`; `1/S1, 1/S2, 1/S3` are independent.
- `e^{−κH}`KL, `g/w = (…, 1/S2, (1+κD)/S1, −1/S1)`: `D` is affine in `S4` with slope `−1/S1`, and the coefficient
  of `S4` in `c·g/w` is `−c3 κ/S1² + c1 [1/S1² + κ(S1 + S3)/S1³]`; its `S3`-dependence forces `c1 = 0` (κ≠0), then
  `c3 = 0`, then `c2/S2 − c4/S1 = 0` gives `c2 = c4 = 0`.
- `e^{−κH}`Rényi, `g/w = (−α/((α−1)S1) − κD(S1+S3)/S1², 1/S2, κD/S1, 1/((α−1)S4))` (here `D` does not depend on
  `S3 = Σ x e^x`): the only `S3`-dependence is `−c1 κ D S3/S1²` ⇒ `c1 = 0` (κ ≠ 0, `D ≢ 0`); `∂/∂S4` of the rest
  gives `c3 κ/((α−1) S1 S4) − c4/((α−1) S4²) = 0` for all `S1, S4` ⇒ `c3 = c4 = 0` ⇒ `c2 = 0`. ∎

For κ = 0 the entropy-weighted targets drop to `k = 3`; for α ∈ {0,1} the α-statistics degenerate.

### Theorem 2 (anchor law needs 5) — PROVED
Take the anchor as one of the probes, with `x_{m0} ≠ y_{m0}`, plus ≥ 2 rest probes. `D(P)` has the rest block
(rank 3, rows 1–3) and the anchor block (identity on rows 4–5), so rank 5. With the anchor fixed,
KL: `g = ((1−π_p)∇K, π_p(1−π_p)[(x_0−y_0) − K], π_q − π_p)`; the five functions `−S3/S1² − 1/S1, 1/S2, 1/S1, K, 1`
of `Σ_rest` are linearly independent (`log S2` occurs only in `K`), and `π_q − π_p ≠ 0`, so `g` spans R⁵.
`f(R_α)`: after dividing by `f'(R) ≠ 0` the entries are combinations of `ρ̃/S1, ρ̃/S2, ρ̃/S3, 1, ρ̃` (five distinct
monomials in `S1, S2, S3`), the 2×2 anchor matrix `[[b0(1−π_p), b1π_p],[b0(1−π_q), b1π_q]]` has determinant
`b0 b1 (π_q − π_p) ≠ 0`. Lemma 2 gives `k' ≥ 5`. ∎ (Intuition: the backward sweep needs three scalars for the rest
coordinates *and*, for the anchor, the value `K` of the conditional divergence plus a constant.)

### Theorem 3 (no finite exact one-pass summary for skew JSD) — PROVED
For every `k'` and every `M ≥ k' + 3`, JSD_λ (0<λ<1) on `B^M` has no differentiable block summary of dimension `k'`
for a block of `n = k'+2` coordinates. Equivalently an exact summary of `n` coordinates needs ≥ `n − 1` numbers.
*Proof.* Probes `z_j = (0, d_j)`, `j = 1..n`. `xbar_j = (λ/Z_p)[−ℓ(d_j + s) − K_p]`, so the linear functional
`Λ_j(V) := V_x(j) − V_x(1)` gives `−(λ/Z_p)[ℓ(d_j+s) − ℓ(d_1+s)]`, `j = 2..n`; by Lemma 1 the vectors
`r(s) := (ℓ(d_j+s) − ℓ(d_1+s))_{j=2..n}` for all attainable `s` span at most `k'` dimensions.
*Claim:* for distinct `s_1..s_K` the functions `f_t(d) = ℓ(d+s_t) − ℓ(d_1+s_t)` are linearly independent on any
interval: differentiating `Σ c_t f_t ≡ 0` gives `Σ c_t [1 − λ/(λ + β_t e^d)] ≡ 0` with distinct `β_t = (1−λ)e^{s_t}`,
a rational identity in `e^d` with distinct poles, so all `c_t = 0`. Hence there are `d_2..d_{K+1}` in the interval
with `det[f_t(d_j)] ≠ 0`.
*Attainability:* put the remaining coordinates at `(0,0)` except one at `(0, b)`. Then
`s = log[(M)/(Σ_j e^{d_j} + (M−n−1) + e^b)]`; for `|d_j| < ε` with `n sinh ε < sinh τ` the range of `s` over
`b ∈ (−τ, τ)` contains a fixed open interval `I_s` independent of the `d_j`. Choose `K = k'+1` distinct
`s_t ∈ I_s`, then `d_j ∈ (−ε, ε)` by the claim, then `b_t` realising `s_t`: `k'+1` independent vectors. ∎
The same argument applied to `∂K_p/∂y_j = (1−λ)(e^{y_j}/Z_q)[C − 1/(λ + (1−λ)e^{d_j+s})]` shows that
`KL(p‖m)` alone (and `KL(q‖m)`) has no finite one-pass summary either.

### Numerical certificates (NUM, 80 digits, `minimality_rank.py`, seed 2026)
Singular values of 16 stacked probe-gradients (6 probes, 6 random background coordinates, τ = 5):

| target | k | rank | σ_k/σ_1 | σ_{k+1}/σ_1 |
|---|---|---|---|---|
| KL(p‖q), KL(q‖p) | 3 | 3 | 0.18, 0.20 | 4e-82, 3e-82 |
| Jeffreys | 4 | 4 | 0.034 | 9e-82 |
| Rényi_0.7, Tsallis_1.8, Amari_0.3, Hellinger², χ² | 3 | 3 | 0.07–0.21 | ≤ 1.3e-81 |
| e^{−0.8H}KL, e^{−0.8H}Rényi_0.7 | 4 | 4 | 0.021, 0.0081 | ≤ 4e-82 |
| anchor KL / Rényi / Tsallis / Amari | 5 | 5 | 0.017–0.036 | ≤ 6e-82 |
| (cross-check by `mp.diff` of the definitions) e^{−0.8H}KL, anchor KL | 4, 5 | 4, 5 | 0.014, 0.028 | ≤ 4e-82 |
| JSD_0.3, n = 2, 4, 6, 8, 10 probes | — | 4, 8, 12, 16, 20 (= 2n, full) | σ_min/σ_max = 1e-2, 7e-12, 2e-15, 3e-20, 2e-25 | — |

The JSD stack is always of full rank (noise floor 1e-80), but its singular values decay fast — the origin of the
ε-exact construction in §8/F1.

## 4. Sweeps needed for the JSD outputs; the deferred-linear principle

A *sweep* recomputes the N×blk logits of every block once (forward GEMMs + tanh/exp).

**Proposition 4 (deferred-linear accumulation) — PROVED, NUM.** Whenever
`xbar_{n,i} = Σ_a c^x_{n,a} P^x_a(x_{n,i}, y_{n,i})` with basis functions that are computable when coordinate `i`
is visited and row scalars `c^x` known only later, every *per-row* linear functional of `ubar` can be accumulated
as separate streams and combined afterwards:

    hbar^p_n = Σ_a c^x_{n,a} HP_a[n],   HP_a[n] := Σ_i (1 − (x_{n,i}/τ)²) P^x_a[n,i] W^p_i,
    G_n      = Σ_a c^x_{n,a} GP_a[n],   GP_a[n] := Σ_i (1 − (x_{n,i}/τ)²) P^x_a[n,i] B_i,     Abar = α G^T H^p,

and likewise `hbar^q`. For one-pass monoids `P_a = ∂T_a` and `c = g`, so **value, hbar^p, hbar^q and Abar are
available after ONE sweep** (workspace `(#non-zero basis) · N (d + r + d_q)` instead of `N (d + r + d_q)`).
For JSD the basis `(e^x ℓ(d+s), e^x)` is computable in sweep 2 (it needs `s`), the unknown scalars are `K_p, K_q`.

**Proposition 5 (per-coordinate outputs) — PROVED as stated.** For JSD,
`ubar^p_{n,i} = a¹_{n,i} + K_{p,n} a²_{n,i}` with `a²_{n,i} = −(λ/Z_{p,n})(1 − (x_{n,i}/τ)²) e^{x_{n,i}}`, hence
`bbar_i = Σ_n a¹_{n,i} + Σ_n K_{p,n} a²_{n,i}` and `W0bar_i = Σ_n a¹_{n,i} h_n + Σ_n K_{p,n} a²_{n,i} h_n`.
`K_{p,n}` has no finite differentiable one-pass summary (Thm 3) and is a full-sweep sum of sweep 2, so it is
unknown while coordinate `i` is in the window. Finishing coordinate `i` later requires the linear functional
`K ↦ Σ_n K_n a²_{n,i}`, i.e. the vector `a²_{·,i} ∈ R^N`; for `N ≤ d` and `H^p` of full row rank this vector ranges
over an open subset of `R^N` as the parameter row varies, so `N·M` numbers would have to be retained. Otherwise it
must be recomputed from the parameter row — a third evaluation of the p-side logits. (This is a structural /
information argument in the differentiable-state model, not an arithmetic-complexity lower bound. With `N ≤ r`
one could park `a²_{·,i}` in the `Bbar` row; irrelevant for `N ≥ 10³`.)
The late part is `−∇_θ Σ_n λ K_{p,n} log Z_{p,n}`: a weighted log-partition gradient that needs only the p-side
logits (no q-side GEMM, no `ℓ`) — implemented as `late_pass_p`.

**Sweep counts (exact answer to task 1e).**

| output | one-pass targets: standard / deferred | JSD: standard / deferred |
|---|---|---|
| value | 1 / 1 | 2 / 2 (lower bound: Thm 3) |
| per-row: `hbar^p`, `hbar^q`, `G` (→ `Abar`) | 2 / **1** | 3 / **2** |
| per-coordinate: `bbar`, `W0bar`, `Bbar` | 2 / 2 | 3 / 2 full sweeps + 1 p-side-only sweep |

So: yes, deferred-linear accumulation removes one sweep for all per-row outputs (measured agreement with the
standard backward ≤ 3.3e-15, sweep counters asserted in `test_deferred`); no, it cannot finish the per-coordinate
outputs for N ≥ 2 rows (for N = 1 it can, with two M-vectors of extra storage).

Cost in GEMM-equivalents (unit: one N×M×d product, `d_q = d`, `r/d` terms dropped): one-pass standard
2 + 5 = 7; JSD standard 2 + 2 + 5 = 9. Deferred does **not** reduce the GEMM count: it needs one backward product
per non-zero basis function (KL: 2 per side, so rows only 6 vs 6; `e^{−κH}`KL: 3 on the x side, 7 vs 6;
JSD rows only: 8 vs 8; JSD all outputs via 2 + p-only: 11 vs 9) — it moves the backward products into the last
forward sweep. What it saves is one sweep of transcendental evaluations (≈ 2NM tanh + 3NM exp/log), one streaming
read of `W`, and one collective round in the shard-parallel setting (per-row wire scalars per shard, one round:
`k + #basis·(d + r) + #basis·d_q` instead of `k` up, `k` down, `d + r + d_q` up).

Workspace model (float64, `M = 262144`, `d = d_q = 256`, `r = 16`, `blk = 512`, 8 live N×blk temporaries):

| N | streaming workspace (k = 3..5) | deferred extra (KL) | dense storage of x, y |
|---|---|---|---|
| 1024 | 37 MiB | 4.1 MiB | 4.0 GiB |
| 4096 | 146 MiB | 16.5 MiB | 16 GiB |
| 16384 | 579 MiB | 66 MiB | 64 GiB |
| 32768 | 1158 MiB | 132 MiB | 128 GiB |

Formula: `8 [N (k + d + d_q + r) + c_tmp N blk + blk d]` bytes. FLOP honesty note: compared with a dense
implementation that stores the logits, the streaming backward recomputes them (+2 GEMM-equivalents); the
streaming form buys memory, not FLOPs, unless only per-row outputs are needed.

## 5. Reference implementation

`scratch/coord1/alg-d1/monoid_ref.py` (float64 numpy; docstring has the full API):

    P   = Params(Hp, Hq, W0, B, A, alpha, bp, Wq, bq, tau)        # random_params(N, M, d, r, dq, tau, seed, ...)
    tgt = make_target(name, **kw)       # kl_pq kl_qp jeffreys renyi tsallis amari hellinger2 chi2 ew_kl ew_renyi
                                        # ew_tsallis anchor_kl anchor_renyi anchor_tsallis anchor_amari jsd ew_jsd
    rows, st = forward(P, tgt, blk)                               # (N,) losses; 1 sweep (2 for jsd / ew_jsd)
    bars = backward(P, tgt, st, blk, row_w=None, q_params=False)  # hbar_p hbar_q W0bar Bbar Abar bbar [Wqbar bqbar]
    rows, st, out = forward_deferred(P, tgt, blk, row_w=None)     # + hbar_p, hbar_q, Abar, G with no backward sweep
    full = late_pass_p(P, tgt, st, blk, out['partial'])           # JSD: completes W0bar, Bbar, bbar (p-side only)
    dense_loss(P, tgt, row_w)        # textbook definition; float64 / complex128 / mpmath object arrays
    complex_step_dir, complex_step_grad, to_mp, mp_central_grad   # reference derivatives

`q` has its own `Wq`, `bq` (pass `shared_Wq=True` to alias `W0`; then the total `W0` cotangent is
`W0bar + Wqbar`). `row_w` are the row weights of the scalar loss `Σ_n row_w[n]·loss_n`. Workspace beyond the
outputs: `Σ` (N×k), `G` (N×r), block temporaries. The reference evaluates `xbar = g·∂T` literally; a production
kernel should use the centred closed forms of §2 (e.g. `p_i[(x_i − y_i) − S3/S1]`), which avoid an avoidable
cancellation between `g1` and `g3` when p ≈ q.

Measured (NUM) by `test_monoid_ref.py` (5 pytest tests, 7.4 s; full table in `test_monoid_ref.log`):

| check | sizes | worst relative error over the 20 targets |
|---|---|---|
| T1 value vs dense; every cotangent entry of 8 fields vs complex-step (h = 1e-30) | N=3, M=13, d=4, r=2, blk=5 | value 1.3e-15, cotangents 5.0e-15 |
| T2 value; random-direction complex-step, 3 directions × 8 fields; blk ∈ {333, 4096, 5000, 17} | N=8, M=4096, d=16, r=4 | value 4.3e-16, directional 4.8e-16, block invariance 7.3e-15 |
| T3 deferred rows (`hbar_p`, `hbar_q`, `Abar`) vs backward; JSD `late_pass_p` vs backward | N=8, M=1000, blk=333 | 3.3e-15; 7.7e-16 |
| T4 value and central-difference gradients in 80-digit mpmath (h = 1e-26) | N=2, M=5, d=3, r=2, blk=2 | value 1.0e-15, cotangents 3.9e-15 |
| T5 63 edge cases: anchor at 0 / M−1 / block boundary, blk = 1, blk > M, zero row weights, α = 0, τ = 0.5 (saturated), τ = 15, shared `Wq` | small | 4.8e-15 |

Not covered: low-mantissa `(1,8,7)` behaviour of the cotangents (only the KL value, §6); sizes beyond M = 4096.

## 6. Conditioning of the one-pass KL statistic in low precision

**Amplification (PROVED to first order, NUM).** If every summand of `S1, S2, S3` carries an independent relative
error ≤ δ, then with `d_i = x_i − y_i`

    |ΔKL| ≤ δ · N_naive,   N_naive = E_p|d| + |1 + E_p d| + 1   (attained by sign-aligned errors).

As p → q with `y = x + c0 + εη`: `KL ≈ ε² Var_p(η)/2` while `N_naive → |c0| + |1 − c0| + 1 ≥ 2`, so the relative
error is amplified by `≥ 2/KL ~ 4/(ε² Var_p η)` even when `Z_p = Z_q`: the two log-partition terms alone contribute
`2δ`. In the engine model (the same rounded `e^x` feeds `S1` and `S3`, both factors rounded to (1,8,7)):
`N_eng = E_p|d − E_p d − 1| + E_p|d| + 1`.

**Pilot-shift identity (PROVED, SYM).** For *any* constant `c`, with `w_i = y_i − x_i − c`, `φ(w) = e^w − 1 − w ≥ 0`:

    KL(p‖q) = Sφ/S1 − φ(δc),   Sφ = Σ e^{x_i} φ(w_i),   δc = log1p(SA/S1) = log(Z_q/Z_p) − c,   SA = Σ e^{x_i} expm1(w_i).

`T^c = (e^x, e^x φ(w), e^x expm1(w))` is again an additive monoid with `k = 3` (`S2 = e^c (S1 + SA)` is implied),
`Sφ` has non-negative summands, and the mixed-sign `SA` enters only through `φ(δc) ≈ δc²/2`. Two elements with
different pilots can be re-based exactly (`Σ e^x w = SA − Sφ`, shift `w` by the pilot difference). Cotangents in the
same variables: `xbar_i = p_i [δc − w_i − KL]`, `ybar_i = q_i − p_i = p_i expm1(w_i − δc)` (cancellation-free).
First-order bound: `|ΔKL| ≤ δ [Φ + |1 − e^{−δc}| E_p|expm1 w| + |Φ − (1 − e^{−δc})(e^{δc} − 1)|]`, `Φ = KL + φ(δc)`;
with an exact pilot the amplification is exactly 2 (engine model: ≤ 3), independent of how close p is to q.
The pilot only needs `δc² ≲ KL`. Without the correction term `φ(δc)` a two-pass `φ`-form is biased by `φ(δc)`.
α-family analogue (SYM): `ρ_α − 1 = [E_p ψ_α(w) − β_α(A)]/(1+A)^{1−α}`, `ψ_α(w) = e^{(1−α)w} − 1 − (1−α)(e^w − 1)`,
`β_α(A) = (1+A)^{1−α} − 1 − (1−α)A`, `A = E_p expm1(w)`; `ψ_α`, `β_α` are sign-definite (≤ 0 for 0<α<1, ≥ 0 else).
Not tested in low precision.

**Part 1 (NUM, binary64, δ = 1e-4, M = 4096, `kl_conditioning.py`):** measured `|ΔKL|/(δ·KL)`.

| τ | regime | KL | naive: random / sign-aligned / bound | pilot c = 0: random / sign-aligned / bound | exact pilot |
|---|---|---|---|---|---|
| 5 | far | 2.3 | 0.089 / 2.99 / 2.99 | 0.071 / 2.00 / 2.00 | 0.071 / 2 / 2 |
| 5 | close ε=1e-2 | 2.7e-5 | 4.0e3 / 7.46e4 / 7.46e4 | 0.053 / 2.03 / 2.03 | 0.053 / 2 / 2 |
| 5 | close ε=1e-3 | 2.7e-7 | 4.0e5 / 7.44e6 / 7.44e6 | 0.053 / 2.02 / 2.02 | 0.053 / 2 / 2 |
| 5 | shift 0.15τ + ε=1e-2 | 4.9e-5 | 2.3e3 / 7.21e4 / 7.21e4 | 566 / 2.43e4 / 2.43e4 | 0.060 / 2 / 2 |
| 15 | far | 11.3 | 0.21 / 2.15 / 2.15 | 0.15 / 2.03 / 2.03 | 0.15 / 2 / 2 |
| 15 | close ε=1e-2 | 1.1e-5 | 2.2e4 / 1.78e5 / 1.78e5 | 0.15 / 2.05 / 2.05 | 0.15 / 2 / 2 |
| 15 | close ε=1e-3 | 1.1e-7 | 2.2e6 / 1.77e7 / 1.77e7 | 0.15 / 2.05 / 2.05 | 0.15 / 2 / 2 |
| 15 | shift + ε=1e-2 | 4.7e-5 | 9.1e3 / 1.38e5 / 1.38e5 | 2.4e4 / 3.23e5 / 3.23e5 | 0.15 / 2 / 2 |

The bound is sharp (sign-aligned = bound to 3 digits). Regimes: `far` = independent logits of std 0.4τ;
`close` = `u^q = u^p + ε·N(0,1)` before the softcap; `shift` = `y = x − 0.15τ + ε·N(0,1)` with `x` scaled into 0.8 of
the box.

**Part 2 (NUM, engine model):** both factors of each product rounded by `rn_1_8_7`, binary32 accumulation
(`np.dot` on float32), elementwise work in binary32 (`phi32`: Horner series for |w| < ½, relative error ≤ 2.5e-7),
final scalar formula in binary64. Reference: binary64 `φ`-form with exact pilot (agrees with 40-digit mpmath to
2.4e-14). Relative error `|KL_hat − KL|/KL`, **median / max over 5 seeds**:

| τ | M | regime | KL | naive one-pass | pilot c = 0 | pilot from first 256 coords (one pass) | pilot = log(S2/S1) from low-precision sums, with correction | same, without correction |
|---|---|---|---|---|---|---|---|---|
| 5 | 4096 | far | 2.4 | 7.0e-5 / 1.6e-4 | 6.7e-5 / 2.0e-4 | 3.6e-5 / 1.3e-4 | 3.8e-5 / 2.0e-4 | 3.8e-5 / 2.0e-4 |
| 5 | 4096 | close 1e-2 | 2.7e-5 | 1.3 / 4.8 | 7.4e-5 / 1.1e-4 | 1.9e-5 / 1.7e-4 | 5.2e-5 / 9.1e-5 | 5.4e-5 / 4.0e-4 |
| 5 | 4096 | close 1e-3 | 2.7e-7 | 117 / 215 | 1.1e-4 / 1.4e-4 | 8.1e-5 / 2.4e-4 | 5.0e-5 / 1.7e-4 | 1.7e-3 / 6.2e-3 |
| 5 | 4096 | shift + 1e-2 | 4.9e-5 | 1.1 / 2.0 | 0.62 / 1.7 | 9.5e-5 / 2.0e-4 | 5.0e-5 / 1.4e-4 | 5.4e-5 / 1.3e-4 |
| 5 | 65536 | far | 2.4 | 9.2e-6 / 3.6e-5 | 1.6e-5 / 3.2e-5 | 2.7e-5 / 4.0e-5 | 4.2e-6 / 5.1e-5 | 4.2e-6 / 5.1e-5 |
| 5 | 65536 | close 1e-2 | 2.8e-5 | 0.69 / 1.05 | 1.1e-5 / 2.8e-5 | 3.6e-6 / 1.8e-5 | 2.1e-5 / 4.1e-5 | 1.4e-5 / 2.6e-5 |
| 5 | 65536 | close 1e-3 | 2.8e-7 | 14 / 62 | 1.1e-5 / 2.7e-5 | 1.7e-5 / 3.6e-5 | 1.1e-5 / 4.7e-5 | 4.6e-5 / 5.3e-4 |
| 5 | 65536 | shift + 1e-2 | 5.0e-5 | 0.21 / 0.31 | 0.15 / 0.42 | 2.6e-5 / 3.5e-5 | 2.1e-5 / 3.8e-5 | 2.1e-5 / 3.8e-5 |
| 15 | 4096 | far | 11.7 | 2.9e-4 / 5.7e-4 | 2.1e-4 / 4.4e-4 | 7.5e-5 / 8.4e-4 | 2.7e-4 / 3.0e-4 | 2.7e-4 / 3.0e-4 |
| 15 | 4096 | close 1e-2 | 1.0e-5 | 8.7 / 30 | 2.4e-4 / 5.2e-4 | 3.3e-4 / 3.5e-4 | 1.4e-4 / 8.1e-4 | 5.0e-4 / 4.7e-3 |
| 15 | 4096 | close 1e-3 | 1.0e-7 | 1.1e3 / 1.7e3 | 8.4e-5 / 2.0e-4 | 3.9e-4 / 1.2e-3 | 1.5e-4 / 5.1e-4 | 5.8e-2 / 0.18 |
| 15 | 4096 | shift + 1e-2 | 5.0e-5 | 3.7 / 4.0 | 19 / 26 | 7.5e-5 / 4.1e-4 | 5.0e-5 / 5.4e-4 | 5.5e-5 / 7.1e-4 |
| 15 | 65536 | far | 11.1 | 6.7e-5 / 9.4e-5 | 5.6e-5 / 7.2e-5 | 7.8e-5 / 1.1e-4 | 2.5e-5 / 1.1e-4 | 2.5e-5 / 1.1e-4 |
| 15 | 65536 | close 1e-2 | 1.0e-5 | 4.0 / 6.8 | 4.1e-5 / 1.1e-4 | 3.1e-5 / 7.9e-5 | 2.6e-5 / 1.4e-4 | 7.3e-5 / 3.3e-4 |
| 15 | 65536 | close 1e-3 | 1.0e-7 | 280 / 319 | 4.8e-5 / 8.4e-5 | 1.6e-4 / 3.8e-4 | 8.4e-5 / 1.8e-4 | 4.3e-3 / 4.9e-3 |
| 15 | 65536 | shift + 1e-2 | 5.0e-5 | 1.8 / 3.6 | 6.9 / 15 | 2.5e-5 / 1.2e-4 | 1.5e-4 / 1.8e-4 | 1.5e-4 / 2.7e-4 |

Reading: the naive one-pass formula is useless when p ≈ q (relative error 0.2 … 1.7e3, i.e. 20 % to 170 000 %); far
from q it is fine (≤ 5.7e-4). The pilot-shifted form with a data pilot (first block, or low-precision sums) stays
≤ 1.2e-3 in all 16 configurations, below its first-order worst-case bound `u8·N_eng/KL` ≈ 6e-3 … 1.5e-2
(`u8 = 2^-8`). The pilot `c = 0` works without a systematic shift and fails with one (0.15 … 26). Omitting the
correction `φ(δc)` costs up to 18 %.
Recommendation: one pass with `T^c` and `c` from the first block; shards agree on `c` or re-base.

## 7. Remarks on the lead's candidates
- (a) KL(p‖q): `T`, `F` correct; `g` and cotangents as in §2. `k = 3` is minimal.
- (b) `T = (e^x, e^y, e^{αx+(1−α)y})` correct for the whole family incl. Hellinger² (α = ½) and χ² (α = 2).
- (c) `T = (e^x, e^y, x e^x, y e^x)` correct, `k = 4` minimal for κ ≠ 0 (an equivalent choice is
  `(e^x, e^y, e^x(x−y), x e^x)`, a linear recombination).
- (e) both cotangent formulas correct. Additions: envelope identity, quadratic pilot bound, sweep counts of §4.
- D1's wording "one streaming pass" cannot be met *exactly* for JSD by any finite-dimensional differentiable
  summary (Thm 3); two forward sweeps are necessary and sufficient.
- Two-pass `φ`-form of KL in low precision: with the pilot `c = log(Ŝ2/Ŝ1)` taken from *low-precision* pass-1 sums
  the correction term does not vanish (`δc` is the rounding error of that log-ratio) and dropping it biases the
  value by `φ(δc) ≈ δc²/2`, i.e. a relative error `δc²/(2 KL)`: measured up to 0.18 at τ = 15, M = 4096, KL ≈ 1e-7
  (§6, last column). Keeping the third statistic `SA` in pass 2 recovers `δc` and removes the bias (≤ 8.1e-4 in
  all 16 configurations). I noticed (read-only) that `verify/test_thm_d1_streaming_divergence_monoids.py` describes
  the two-pass form with "the correction term vanishes identically"; that holds in exact arithmetic only.
- Lemma 1 needs differentiability of the summary; an invariance-of-domain argument (continuous summaries) needs
  instead that distinct statistics are distinguishable by some suffix. The two are complementary; the rank
  certificate of Lemma 2 is the cheaper one to machine-check.

## 8. Kill candidates and follow-up problems (for the coordinator to register)

Kill candidates (reproducers in `scratch/coord1/alg-d1/`):
- K1 exact finite-dimensional one-pass monoid for skew JSD — Thm 3; `minimality_rank.py` (rank = 2n for n ≤ 10).
- K2 anchor law with `k < 5` — Thm 2; `minimality_rank.py`.
- K3 naive one-pass KL statistic in (1,8,7)+binary32 for p ≈ q — `kl_conditioning.py`, e.g. τ=15, M=4096,
  ε=1e-3: relative error 1.1e3 (median).
- K4 two-pass `φ`-form with a low-precision pilot and no correction term — same script, up to 0.18.
- K5 JSD per-coordinate cotangents in two sweeps with `O(N(d+r+k))` workspace — Prop 5 (structural argument).

Follow-ups:
- F1 **ε-exact one-pass JSD (pilot-Taylor).** With a pilot `s'` fixed before the sweep, the `n + 4` statistics
  `Z_p, Z_q, U1(s'), U2(s'), X_j = Σ e^x σ̃(v)^j (j ≤ n)`, `σ̃ = ℓ'`, determine the order-`n` Taylor polynomial of
  `U1, U2` in `δ = s − s'` (`ℓ^{(k)}` is a polynomial in `σ̃`; the y-sums follow from
  `Y_{j+1} = Y_j − (λ/(1−λ)) e^{−s'} X_{j+1}`). NUM (80 digits, M = 64, λ = 0.3, `jsd_envelope_taylor.py`):
  relative error at `δ = 0.1`: 5e-4 (n=0), 3.8e-10 (n=4), 2.4e-16 (n=8), 1.3e-22 (n=12); at `δ = 1`: 2e-15 needs
  n = 24. Consistent with radius of convergence π (singularities of `ℓ` at `Im v = ±π`). CONJ: a rigorous
  remainder `C_λ (|δ|/π)^{n+1}`; a Chebyshev/rational basis halving `n`; behaviour in (1,8,7).
- F2 Lemma 1 as a communication bound for D3: a shard holding ≥ k coordinates must send ≥ k scalars per row in any
  exact one-round differentiable protocol; JSD needs two rounds for bounded messages. Deferred-linear trades one
  round for `#basis×` wider row messages — is that trade-off optimal?
- F3 Deferred-linear streams in low precision: `Σ_a c_a HP_a` cancels when `x − y` is nearly constant; conjecture
  that pilot-centred bases (`e^x (x − y − c)`) restore `O(u)` accuracy. Not tested.
- F4 "Differential rank" as a general invariant: minimal `k` = dimension of the probe-gradient span; compute it for
  mixtures of divergences, several anchors (conjecture `3 + 2·#anchors`), and D2's top-K bucket monoid.

## 9. Files (all under `/workspace/claude-work/scratch/coord1/alg-d1/`)
| file | purpose | runtime |
|---|---|---|
| `sym_verify.py`, `sym_verify.log` | 119 exact symbolic identities + 3 negative controls | 20 s |
| `minimality_rank.py`, `.log` | gradient-span ranks at 80 digits | 1 s |
| `monoid_ref.py` | reference implementation (API above) | — |
| `test_monoid_ref.py`, `.log` | pytest-compatible checks T1–T5 | 8 s |
| `kl_conditioning.py`, `.log`, `.json` | §6 experiments | 3 s |
| `jsd_envelope_taylor.py`, `.log` | envelope bound, pilot-Taylor experiment | 1 s |
