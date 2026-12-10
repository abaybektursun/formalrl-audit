# THM-D1 — Streaming divergence monoids between softcapped-softmax laws: minimal dimensions, exact cotangents, and what Jensen–Shannon cannot do

Problem: `PROBLEMS.md` D1 (Universal Single-Pass Online Paired-f-Divergence & Entropy-Weighted JSD Monoids).
Coordinator: `math-swarm-1-semisep-divergences`. Machine verification: `verify/test_thm_d1_streaming_divergence_monoids.py`
(68 tests, 1 s). Complexity data: `benchmarks/d1_streaming/thm_d1_complexity.json`.
Supporting notes (independent derivations and audits): `notes/coord1/ALG-D1.md` (119 exact symbolic identities, 80-digit rank
certificates), `notes/coord1/HUNT-D1.md` (adversarial audit, continuous-state lower bounds).

## 0. What is and is not claimed

| item | status |
|---|---|
| Thm 1: additive statistics `Σ = Σ_i T(x_i,y_i)`, loss `F(Σ)`, for KL, reverse KL, Jeffreys, the α-family (Rényi, Tsallis, Amari, Hellinger², χ²), geometric-mean JS, entropy-weighted KL and Rényi, decoupled-anchor KL and Rényi; exact cotangents `(h̄^p, W̄_0, B̄, Ā, b̄, h̄^q)` from `k` broadcast scalars and one more streaming pass | proved §2; binary64 vs dense `< 1e−11`, vs complex-step `< 1e−11` |
| Thm 2: commutative monoid, shard merge, 2-round and 1-round cotangent protocols | proved §3 |
| Thm 3: the listed dimensions `k` (3, 3, 4, 3, 5, 4, 4, 5, 5) are minimal among differentiable block summaries | proved §4; hypotheses checked numerically for 9 targets |
| Thm 4: skew Jensen–Shannon `JSD_λ` has **no** finite exact one-pass summary; a block of `n` coordinates needs `≥ n−1` numbers | proved §5 (differentiable summaries); explicit colliding prefixes in the test |
| Thm 5: exact `JSD_λ` value in 2 passes (non-negative summands); per-row cotangents `h̄, Ā` in 2 passes; per-coordinate cotangents `b̄, W̄_0, B̄` in 3 | algorithms proved and tested §5; necessity of the 3rd pass proved only in the write-once, O(1)-state model |
| Prop. 6: shift stationarity, `0 ≤ JSD − J(s') ≤ (s'−s)²/8` | proved §5 |
| §6: (1,8,7)-engine bounds: the canonical one-pass KL statistics lose all relative accuracy as `p → q`; the pilot monoid `T^c` (still one pass, `k = 3`) and the two-pass form do not | bounds proved to first order and asserted; levels measured |
| Problem item 1 as literally posed ("one streaming pass ... exact ... for `JSD_λ`") | **impossible** (Thm 4) — recorded in `kills/KILL-D1-onepass-jsd-and-canonical-basis.md` (D1-K1..K3) |
| "Streaming beats holding logits" | **not claimed**: streaming costs ×1.40 multiply-adds (×1.80 for 3 passes). It is selected only when the coordinate axis is sharded or a single row of logits does not fit (§7) |
| ε-approximate one-pass JSD | not part of this theorem (follow-up D1-F1; subagent data in `notes/coord1/HUNT-D1.md` §4) |

## 1. Setting

Rows `n = 1..N`, coordinates `i = 1..M`. For each row
`u^p = (W_0 + αBA)h^p + b`, `x = τ tanh(u^p/τ)`; `u^q = W_q h^q + b_q`, `y = τ tanh(u^q/τ)`, so `(x_i,y_i) ∈ 𝓑 := (−τ,τ)²`
(`W_0, W_q ∈ R^{M×d}`, `B ∈ R^{M×r}`, `A ∈ R^{r×d}`). `p = softmax(x)`, `q = softmax(y)`, `Z_p = Σe^{x_i}`, `Z_q = Σe^{y_i}`,
`s := log(Z_p/Z_q)`. Because of the softcap all sums are of terms in `[e^{−τ}, e^{τ}]·poly(τ)`: plain sums are safe and no
running maximum is needed.
"Streaming": coordinates are visited in blocks of width `blk`; at no time are more than `N·blk` logits alive
(the test instruments this: `Meter.peak`). A *pass* is one evaluation of all logits.
The total loss is the sum over rows of the per-row divergence.

## 2. Theorem 1 (one-pass additive statistics and exact cotangents)

For each target below, with `Σ := Σ_i T(x_i, y_i) ∈ R^k` (per row), the divergence equals `F(Σ)`:

| target | `T(x, y)` | `k` | `F(S_1..S_k)` |
|---|---|---|---|
| `KL(p‖q)` | `(e^x, e^y, (x−y)e^x)` | 3 | `S_3/S_1 − log S_1 + log S_2` |
| `KL(q‖p)` | `(e^x, e^y, (y−x)e^y)` | 3 | `S_3/S_2 − log S_2 + log S_1` |
| Jeffreys | `(e^x, e^y, (x−y)e^x, (x−y)e^y)` | 4 | `S_3/S_1 − S_4/S_2` |
| α-family, `α ∉ {0,1}`: any `φ(ρ_α)`, `ρ_α = Σ p_i^α q_i^{1−α}` (Rényi `log ρ/(α−1)`, Tsallis `(ρ−1)/(α−1)`, Amari `(1−ρ)/(α(1−α))`, Hellinger² `1−ρ_{1/2}`, χ² `ρ_2−1`) | `(e^x, e^y, e^{αx+(1−α)y})` | 3 | `φ(S_3 S_1^{−α} S_2^{α−1})` |
| geometric-mean JS `(1−a)KL(p‖G)+aKL(q‖G)`, `G ∝ p^{1−a}q^a` | `(e^x, e^y, e^{(1−a)x+ay}, (x−y)e^x, (x−y)e^y)` | 5 | `a(1−a)(S_4/S_1 − S_5/S_2) − (1−a)log S_1 − a log S_2 + log S_3` |
| `e^{−κH(p)} KL(p‖q)` | `(e^x, e^y, x e^x, y e^x)` | 4 | `e^{−κH} K`, `H = log S_1 − S_3/S_1`, `K = (S_3−S_4)/S_1 − log S_1 + log S_2` |
| `e^{−κH(p)} Rényi_α(p‖q)` | `(e^x, e^y, e^{αx+(1−α)y}, x e^x)` | 4 | `e^{−κ(log S_1 − S_4/S_1)} (log S_3 − α log S_1 + (α−1) log S_2)/(α−1)` |
| anchor law, KL | `i ≠ m_0`: `(e^x, e^y, (x−y)e^x, 0, 0)`; `i = m_0`: `(0,0,0,x,y)` | 5 | `kl_2(σ(S_4)‖σ(S_5)) + (1−σ(S_4))(S_3/S_1 − log S_1 + log S_2)` |
| anchor law, Rényi_α | `i ≠ m_0`: `(e^x, e^y, e^{αx+(1−α)y}, 0, 0)`; `i = m_0`: `(0,0,0,x,y)` | 5 | `log(π_p^α π_q^{1−α} + (1−π_p)^α(1−π_q)^{1−α} S_3 S_1^{−α} S_2^{α−1})/(α−1)`, `π_p = σ(S_4)`, `π_q = σ(S_5)` |

Anchor law: `P(m_0) = σ(x_{m_0})` (an independent binary potential) and `P(i) = (1−σ(x_{m_0}))·softmax(x_{−m_0})_i` for `i ≠ m_0`;
`kl_2` is the binary KL divergence, `σ` the logistic function.

**Proof of the forward identities.** `log p_i = x_i − log S_1`, `log q_i = y_i − log S_2`.
KL: `Σ p_i(log p_i − log q_i) = (1/S_1)Σ e^{x_i}(x_i − y_i) − log S_1 + log S_2`. Reverse KL: swap roles. Jeffreys: add; the logs cancel.
α: `Σ p_i^α q_i^{1−α} = Σ e^{αx_i+(1−α)y_i} / (S_1^α S_2^{1−α})`. Geometric JS: `log G_i = (1−a)x_i + ay_i − log S_3`, so
`KL(p‖G) = a E_p[x−y] − log S_1 + log S_3` and `KL(q‖G) = −(1−a)E_q[x−y] − log S_2 + log S_3`.
Entropy: `H(p) = −Σ p_i(x_i − log S_1) = log S_1 − (Σ x_ie^{x_i})/S_1`; `E_p[y] = (Σ y_ie^{x_i})/S_1`.
Anchor: chain rule of KL for the partition `{m_0}` vs rest, `KL(P‖Q) = kl_2(π_p‖π_q) + (1−π_p) KL(p_{rest}‖q_{rest})`; for Rényi,
`Σ_i P_i^αQ_i^{1−α} = π_p^απ_q^{1−α} + (1−π_p)^α(1−π_q)^{1−α} ρ_α(rest)`. ∎

**Exact cotangents (the "k broadcast scalars").** Let `g := ∇F(Σ) ∈ R^k` per row (closed forms in the test, each checked against
complex-step). Then, for every row and coordinate,

    x̄_i = Σ_a g_a ∂_xT_a(x_i,y_i),     ȳ_i = Σ_a g_a ∂_yT_a(x_i,y_i),                                       (2.1)
    ū^p_i = x̄_i (1 − (x_i/τ)²),          ū^q_i = ȳ_i (1 − (y_i/τ)²),                                          (2.2)
    b̄_i = Σ_n ū^p_{n,i},    W̄_{0,i·} = Σ_n ū^p_{n,i} h^p_n,    B̄_{i·} = α Σ_n ū^p_{n,i} (A h^p_n),
    h̄^p_n = Σ_i ū^p_{n,i} W_{0,i·} + α A^T R_n,    R_n := Σ_i ū^p_{n,i} B_{i·},    Ā = α Σ_n R_n h^{pT}_n,    h̄^q_n = Σ_i ū^q_{n,i} W_{q,i·}.   (2.3)

*Proof.* (2.1) is the chain rule for `F(Σ_i T(x_i,y_i))`; (2.2) is `d/du [τ tanh(u/τ)] = 1 − tanh² = 1 − (x/τ)²`; (2.3) is the
adjoint of `u^p_i = W_{0,i·}h + αB_{i·}(Ah) + b_i`. ∎
All coupling between the `M` coordinates — including the coupling through `H(p)` in the entropy-weighted losses — is carried by
the `k` numbers `g`: e.g. for KL `x̄_i = p_i[(x_i − y_i) − E_p(x−y)]`, `ȳ_i = q_i − p_i`; for `φ(ρ_α)`,
`x̄_i = αφ'(ρ)ρ(r_i − p_i)`, `ȳ_i = (1−α)φ'(ρ)ρ(r_i − q_i)` with `r_i ∝ e^{αx_i+(1−α)y_i}`.
Shift invariance `Σ_i x̄_i = 0 = Σ_i ȳ_i` holds for every non-anchor target and is asserted.
The backward is one more streaming pass (`stream_backward`): `(2.1)`–`(2.3)` need, per block, the block's logits, `g`, and the
`O(N(d+r))` accumulators `h̄`, `R`; `b̄_i`, `W̄_{0,i·}`, `B̄_{i·}` are written once per coordinate.

## 3. Theorem 2 (monoid, shards, wire)

`(R^k, +, 0)` is a commutative monoid; for any partition of the coordinates into shards, `Σ = Σ_shards Σ^{(shard)}`, valid for
ragged shards and for the anchor wherever it falls (its statistics occupy their own slots). Hence:

* forward: one all-reduce of `k` scalars per row and shard;
* backward, two rounds: broadcast nothing (every shard forms `g = ∇F(Σ)` itself after the all-reduce), compute local
  `b̄, W̄_0, B̄` slices, all-reduce the per-row partial `h̄^p, h̄^q, R`: `P·N·(k + 2d + r)` scalars in total;
* backward, one round (deferred-linear accumulation): `h̄` and `R` are linear in `g`, so each shard can accumulate the `k`
  streams `Σ_i (1−(x_i/τ)²) ∂_xT_a(x_i,y_i) W_{0,i·}` (and likewise for `B`, `W_q`) during its forward pass and ship them with
  `Σ`: `P·N·k(1 + 2d + r)` scalars, one collective, value and all per-row cotangents after ONE pass
  (`test_single_round_shard_protocol_deferred_linear_hbar`). Per-coordinate outputs still need the second local pass.

## 4. Theorem 3 (minimality of `k`)

**Definition.** A *differentiable block summary of dimension `k'`* for a functional `L` of `M` coordinates and a block `P` of `n`
of them is a pair `E: 𝓑^n → R^{k'}`, `Φ` with `L(P', w) = Φ(E(P'), w)` for all `P'` near `P` and all values `w` of the other
coordinates, `E` differentiable at `P`, `Φ` differentiable in its first argument. The state of any one-pass streaming algorithm
after the block, any monoid element (with index-dependent `T` allowed), and the message of a shard holding the block are such
summaries.

**Lemma 1.** `dim span{∇_P L(P, w) : w} ≤ rank DE(P) ≤ k'`. *Proof.* `∇_P L(P,w) = DE(P)^T ∇_eΦ(E(P), w)`. ∎

**Lemma 2 (certificate).** Let `L = F(Σ_i T(z_i))` with `D(P) := [DT(z_1)|…|DT(z_n)] ∈ R^{k×2n}` of rank `k` and
`{∇F(Σ(P,w)) : w}` spanning `R^k`. Then every differentiable summary of the block has `k' ≥ k`.
*Proof.* `∇_P L = D(P)^T ∇F(Σ)` and `D(P)^T` is injective. ∎
Both hypotheses hold as soon as (i) no nontrivial combination `c·T` is constant on `𝓑` (then `n ≤ k` suitable points exist:
each added point where `∇(c·T) ≠ 0` for some `c` in the current left kernel lowers its dimension), and (ii) no `c ≠ 0` has
`c·∇F ≡ 0` on an open set (with `m ≥ k` free coordinates outside the block the reachable `Σ` contain an open set, by (i)).

**Theorem 3.** For `M ≥ 2k` the values of `k` in the table of §2 are minimal (anchor targets: for blocks containing the anchor
with `x_{m_0} ≠ y_{m_0}`; entropy-weighted targets: `κ ≠ 0`).
*Proof.* (i) is immediate from the listed `T` (exponentials with distinct exponent vectors, times polynomials). (ii), case by case,
assuming `c·g ≡ 0` on an open set:
KL: `c_1(−S_3/S_1² − 1/S_1) + c_2/S_2 + c_3/S_1`; `∂/∂S_3` gives `c_1 = 0`, then `c_2 = c_3 = 0`.
Jeffreys: `g = (−S_3/S_1², S_4/S_2², 1/S_1, −1/S_2)`; `∂/∂S_3`, `∂/∂S_4` kill `c_1, c_2`.
α-family: `g ∝ (−α/S_1, −(1−α)/S_2, 1/S_3)`, independent for `α ∉ {0,1}`.
Geometric JS: `∂/∂S_4`, `∂/∂S_5` kill `c_1, c_2`; the rest is `c_3/S_3 + a(1−a)(c_4/S_1 − c_5/S_2)`.
`e^{−κH}KL`: `g/w = (−(S_3−S_4)/S_1² − 1/S_1 − κK(1/S_1+S_3/S_1²), 1/S_2, (1+κK)/S_1, −1/S_1)`; `K` is affine in `S_4` with slope
`−1/S_1`, so the coefficient of `S_4` in `c·g/w` is `c_1[1/S_1² + κ(S_1+S_3)/S_1³] − c_3κ/S_1²`; its `S_3`-dependence forces
`c_1 = 0`, then `c_3 = 0`, then `c_2/S_2 − c_4/S_1 = 0`.
`e^{−κH}`Rényi: the only `S_4`-dependence is `−c_1κR S_4/S_1²`, so `c_1 = 0`; `∂/∂S_3` of the rest gives
`−c_3/((α−1)S_3²) + c_4κ/((α−1)S_1S_3) = 0`, so `c_3 = c_4 = 0`, then `c_2 = 0`.
Anchor KL (anchor in the block, fixed): `g = ((1−π_p)∇K, π_p(1−π_p)[(x_0−y_0) − K], π_q − π_p)`; the five functions
`−S_3/S_1² − 1/S_1, 1/S_2, 1/S_1, K, 1` of the rest statistics are independent (`∂/∂S_2` separates `1/S_2` and `K`), and
`π_q ≠ π_p`. Anchor Rényi: analogous (`notes/coord1/ALG-D1.md` Thm 2). ∎
Numerical check of both hypotheses for 9 targets: `test_nerode_dimension_equals_k`; explicit prefix pairs that agree in all KL
statistics but one and give different results: `test_each_statistic_is_necessary_explicit_pairs`.

*Remarks.* (a) The audit proves the same bounds for merely **continuous** states (invariance of domain instead of the chain
rule) and, for f-divergences, the exact formula `k_min = deg lcm(P_g(z), z(z−1))`, `P_g` the minimal annihilating polynomial of
`g = f∘exp` (`notes/coord1/HUNT-D1.md` Thm 2; I checked the structure of that proof, it is not machine-checked beyond its rank
certificates). (b) Outside both models there is no bound: a discontinuous injection `R² → R` gives `k = 1` and is numerically
useless; with side information (`Z_p` known) KL needs 2.

## 5. Jensen–Shannon

`m = λp + (1−λ)q`, `JSD_λ = λ KL(p‖m) + (1−λ) KL(q‖m)`, `0 < λ < 1`. Put `v_i := y_i − x_i + s = log(q_i/p_i)` and
`ℓ(v) := log(λ + (1−λ)e^v) = log(m_i/p_i)`.

**Theorem 4 (no finite one-pass summary).** For every `k'` and `M ≥ k'+3`, `JSD_λ` has no differentiable block summary of
dimension `k'` for a block of `n = k'+2` coordinates: summarising `n` coordinates exactly needs at least `n−1` numbers.
*Proof.* `x̄_j = λp_j[−ℓ(v_j) − K_p]`, `K_p := KL(p‖m)`. Take block probes `z_j = (0, d_j)`; then `p_j = 1/Z_p` and
`x̄_j − x̄_1 = −(λ/Z_p)[ℓ(d_j+s) − ℓ(d_1+s)]`. By Lemma 1 the vectors `r(s) := (ℓ(d_j+s) − ℓ(d_1+s))_{j=2..n}`, over all
attainable `s`, span at most `k'` dimensions. But for distinct `s_1..s_K` the functions `d ↦ ℓ(d+s_t) − ℓ(d_1+s_t)` are linearly
independent on every interval: differentiating a vanishing combination gives `Σ_t c_t[1 − λ/(λ + β_te^d)] ≡ 0` with distinct
`β_t = (1−λ)e^{s_t}`, a rational identity in `e^d` with distinct poles, so `c = 0`. Hence there are `d_2..d_{K+1}` with
`det[ℓ(d_j+s_t) − ℓ(d_1+s_t)] ≠ 0`. Attainability: put the other coordinates at `(0,0)` except one at `(0,b)`; for `|d_j| < ε`
with `n sinh ε < sinh τ` the range of `s` over `b ∈ (−τ,τ)` contains a fixed open interval independent of the `d_j`. Choosing
`K = k'+1` shifts in it gives `k'+1` independent vectors `r(s_t)`: contradiction. ∎
The same argument applied to `∂K_p/∂y_j = q_j[C − (1−λ)/(λ+(1−λ)e^{v_j})]` shows that `KL(p‖m)` and `KL(q‖m)` separately have no
finite summary either. The continuous-state version (and the same conclusion for total variation and the triangular
discrimination) is `notes/coord1/HUNT-D1.md` Thm 1, Cor. 2: an f-divergence has a finite continuous one-pass state, uniformly in
`M`, iff `f∘exp` is an exponential polynomial on `(−4τ, 4τ)`.
Machine checks: `det[h(d_a+s_b)] ≠ 0` at 120 digits for `n` = 4, 8, 12 (the KL kernel `d+s` has rank 2);
two 5-coordinate prefixes with identical `(Z_p, Z_q, Σe^x(x−y), Σe^y(y−x))` — indistinguishable for KL to `1e−13` — whose
`JSD_{1/2}` differs by more than `1e−6` after a common suffix (`test_jsd_non_interchangeable_prefixes_...`).
Contrast: the geometric-mean JS of the table is one-pass with `k = 5`.

**Theorem 5 (what is possible).**
(a) *Value in two passes.* Pass 1: `(Z_p, Z_q)`. Pass 2, with `s` known:
`KL(p‖m) = Σ_i p_i φ(ℓ(v_i))`, `KL(q‖m) = Σ_i q_i φ(ℓ(v_i) − v_i)`, `φ(t) := e^t − 1 − t ≥ 0`.
(*Proof.* `Σ p_iφ(log(m_i/p_i)) = Σ m_i − Σ p_i − Σ p_i log(m_i/p_i)`, and `Σ m_i = Σ p_i = 1`.) All summands are non-negative;
the naive form `−Σ p_iℓ(v_i)` cancels to second order when `p ≈ q` (audit: relative error 3e−2 in binary32 at `JSD = 1e−7`,
against 1e−7 for the non-negative form).
(b) *Cotangents.* `x̄_i = λp_i[−ℓ(v_i) − K_p]`, `ȳ_i = (1−λ)q_i[v_i − ℓ(v_i) − K_q]`; the path through `s` contributes zero
(Prop. 6), and `K_p, K_q` are complete only at the end of pass 2. A third pass therefore yields every cotangent (`jsd_pass3`).
(c) *Per-row cotangents in two passes.* `ū^p_i = a_i − K_p b_i` with `a_i, b_i` computable in pass 2; accumulate the two linear
streams and combine at the end: `h̄^p = h_a − K_p h_b`, `R = R_a − K_p R_b` (so `Ā` too). With frozen `W_0, B, b` exact JSD
training needs two passes.
(d) *Per-coordinate cotangents* `b̄_i, W̄_{0,i·}, B̄_{i·}` need `Σ_n K_{p,n} b_{n,i}(…)`, with `K_p ∈ R^N` unknown while
coordinate `i` is in the window. **Proposition (necessity, restricted model).** A scheme that emits `x̄_i` when coordinate `i` is
visited in its second pass, carrying a differentiable state of dimension `k'` (independent of `M`) out of the first pass, does
not exist for `M ≥ k'+7`. *Proof.* Let `z_1` be the first coordinate of the stream. From `x̄_1 = Ψ(σ_1, z_1)`,
`K_p = −ℓ(v_1) − x̄_1 Z_p e^{−x_1}/λ` is a differentiable function of the pass-1 state, `(Z_p, Z_q)` and `z_1`; so for any block
`P` of coordinates `2..n+1` the state after `P`, the block's partition sums and `z_1` form a differentiable summary of
dimension `k'+4` for `K_p`, contradicting the `n−1` bound for `KL(p‖m)` once `n ≥ k'+6`. ∎ This is an information argument in
that model, not an arithmetic lower bound: holding `N` numbers per coordinate (an `M×N` store) or one row block of logits
removes the third pass.
Test: `test_jsd_two_pass_value_three_pass_cotangents` (value and all cotangents vs complex-step `< 1e−11`; three instrumented
passes, each with at most `N·blk` logits alive; deferred `h̄`, `Ā` equal the three-pass ones to `1e−12`).

**Proposition 6 (shift stationarity).** For the true `p, q` and a free shift `s'` let
`J(s') := −λΣ p_iℓ(d_i+s') − (1−λ)Σ q_i[ℓ(d_i+s') − (d_i+s')]`, `d_i = y_i − x_i`. Then `J(s) = JSD_λ`, `J'(s) = 0`,
`−1/4 ≤ J'' < 0`, hence `0 ≤ JSD_λ − J(s') ≤ (s'−s)²/8`.
*Proof.* `ℓ'(v_i) = (1−λ)q_i/m_i` at `s' = s`, so `J'(s) = −Σ m_i(1−λ)q_i/m_i + (1−λ) = 0`;
`J'' = −Σ(λp_i+(1−λ)q_i)ℓ''`, `0 < ℓ'' = λ(1−λ)e^v/(λ+(1−λ)e^v)² ≤ 1/4`. ∎ (Found by the audit; test
`test_jsd_shift_stationarity_and_quadratic_pilot_bound`.) Consequences: the value is second-order insensitive to errors in the
partition ratio, and backpropagation may treat `s` as a constant.

## 6. Low-mantissa stability ((1,8,7) operands, binary32 accumulation)

Engine dot products `⟨rn(a), rn(b)⟩` accumulated in binary32 over blocks of 4096, blocks combined in binary64;
`u = 2^{−8}`, `E_1 := u + γ_{4095}(1+u)` (one rounded operand against exact ones), `E_2 := 2u + u² + γ_{4095}(1+u)²` (THM-A1 Thm 3(a)).

**(a) Canonical statistics.** `Ŝ_1 = S_1(1+e_1)`, `Ŝ_2 = S_2(1+e_2)`, `|e_·| ≤ E_1`; `|Ŝ_3 − S_3| ≤ E_2 Σe^{x_i}|x_i−y_i|`. Hence

    |K̂L − KL| ≤ (E_1+E_2)/(1−E_1) · E_p|x−y| + 2E_1/(1−E_1).

The right side does not shrink with KL: as `p → q` the relative error is unbounded (the two log-partition terms alone
contribute `2E_1 ≈ 8e−3` absolute). Measured relative error at `KL ≈ 1e−4…1e−3` (`τ = 15`, `M = 4096`): up to **1.3** (no
correct digit); the bound is asserted in every case.

**(b) Pilot identity.** For every constant `c`, `Σ_i p_i φ(y_i − x_i + c) = KL(p‖q) + φ(c − s)`.
(*Proof.* `Σp_i e^{y_i−x_i+c} = e^{c}Z_q/Z_p = e^{c−s}` and `Σp_i(y_i − x_i) = −KL − s` (because
`KL = Σp_i(x_i − y_i) − s`), so the sum is `e^{c−s} − 1 − (c − s) + KL = φ(c − s) + KL`.) ∎ So `KL = min_c Σp_iφ(y_i−x_i+c)`, attained at `c = s`.

**(c) One-pass pilot monoid** `T^c(x,y) = (e^x, e^xφ(w), e^x expm1(w))`, `w = y − x + c`, `k = 3` again
(`S_2 = e^{−c}(S_1 + S_A)` is implied; elements with different pilots re-base exactly because `Σe^xw = S_A − S_φ`):

    KL = S_φ/S_1 − φ(δ),     δ := log1p(S_A/S_1) = c − s.

`S_φ` has non-negative summands; the mixed-sign `S_A` enters only through `φ(δ) ≈ δ²/2`. With `|Ŝ_φ − S_φ| ≤ E_2S_φ`,
`|Ŝ_A − S_A| ≤ E_2Σe^x|expm1 w|`: `|K̂L − KL| ≲ (E_1+E_2)(KL + φ(δ)) + |expm1 δ|·E_2(1+E_1)E_p|expm1 w|`, i.e. a relative error
`O(u)` once the pilot satisfies `δ² ≲ KL` (the form is due to the symbolic subagent, `notes/coord1/ALG-D1.md` §6).
**(d) Two-pass form** (`c := ŝ` from the first pass): `|K̂L − KL| ≤ (E_1+E_2)/(1−E_1)·(KL + φ(ŝ−s)) + φ(ŝ−s)`, `|ŝ − s| ≤ 2E_1/(1−E_1)`.

Measured worst relative error over 3 seeds × `{far, ε = 0.1, ε = 0.01}` (`y = x + 0.25 + ε·noise` before the softcap), pilot for
(c) = partition ratio of the first `M/64` coordinates:

| `τ`, `M` | canonical (a) | pilot monoid `T^c` (c), one pass | two-pass (d) |
|---|---|---|---|
| 5, 4096 | 9.9e−2 | 2.4e−4 | 2.8e−4 |
| 15, 4096 | **1.3** | 6.0e−4 | 8.9e−4 |
| 5, 65536 | 9.7e−3 | 4.1e−5 | 7.5e−5 |
| 15, 65536 | 6.2e−1 | 2.6e−4 | 7.2e−4 |

(`test_low_mantissa_conditioning_canonical_vs_nonnegative`: bounds (a), (d) and the `δ` error of (c) asserted per case;
(c), (d) `< 2u`; (a) more than 10× worse.) Elementwise work (`w`, `φ`, `expm1`) is in binary32; its contribution
`O(u_32 τ/|w|)` is negligible against `u`. The α-family has an analogous sign-definite form (ALG-D1 §6), not tested here.

## 7. Complexity and crossover model

Per loss+gradient evaluation, `M = 262144`, `d = 1024`, `r = 16`, binary32 bytes. Multiply-adds: logits `2NM(d+r)` per pass;
statistics `2kNM`; outputs `W̄_0, B̄`: `NM(d+r)`; `h̄^p, h̄^q`: `2NM(d+r)`.

| path | logit passes | multiply-adds | workspace |
|---|---|---|---|
| materialised (all `N×M` logits of both laws) | 1 | `5NM(d+r) + 2kNM` =: base | `8NM` bytes |
| row-blocked (`N_b` rows at a time; exact for **any** divergence, JSD included) | 1 | base | `8N_bM` bytes |
| streaming, one-pass monoids (Thm 1) | 2 | base + `2NM(d+r)` = ×1.40 | `8N·blk + 4N(2d+2r+2k)` bytes (rows independent: 40 KiB per row at `blk = 4096`) |
| streaming, exact JSD with per-coordinate cotangents (Thm 5) | 3 | ×1.80 | same |

| N | base multiply-adds | materialised | row-blocked, 8 GiB budget | streaming ×1.40, workspace | wire if sharded `P = 4`: 2 rounds / 1 round / gather logits |
|---|---|---|---|---|---|
| 1024 | 1.397e12 | 2.00 GiB | all rows | 40 MiB | 8.5e6 / 2.5e7 / 5.4e8 |
| 2048 | 2.795e12 | 4.01 GiB | all rows | 80 MiB | 1.7e7 / 5.1e7 / 1.1e9 |
| 4096 | 5.590e12 | 8.02 GiB | `N_b = 4087`, 8.0 GiB | 161 MiB | 3.4e7 / 1.0e8 / 2.1e9 |
| 8192 | 1.118e13 | 16.0 GiB | `N_b = 4087` | 321 MiB | 6.8e7 / 2.0e8 / 4.3e9 |
| 16384 | 2.236e13 | 32.1 GiB | `N_b = 4087` | 642 MiB | 1.4e8 / 4.1e8 / 8.6e9 |
| 32768 | 4.472e13 | 64.1 GiB | `N_b = 4087` | 1285 MiB | 2.7e8 / 8.1e8 / 1.7e10 |

**Crossover guard** (`complexity_model`, asserted in `test_complexity_table_and_crossover_guard`): streaming is selected only if
(1) the coordinate axis is sharded over `P > 1` workers — then the alternative is to gather `2NM` logits, 63× the two-round
wire at `P = 4`, 32× at `P = 8`, `k = 4` — or (2) not even one row of logits (`8M` bytes = 2 MiB here) fits the workspace budget
(e.g. a 1 MiB cache-resident budget). Otherwise the materialised path (if it fits) or the row-blocked path is kept, with exactly
the baseline multiply-adds: **zero regression at N = 1024** and at every other `N` for a single worker with an 8 GiB budget.
The pass counts of the model equal the instrumented counts of the reference implementation.
Honest reading: in a single address space with room for one row of logits the streaming monoids buy nothing; their use is the
sharded-coordinate setting (D3) and cache-resident kernels.

## 8. Verification map

| claim | test |
|---|---|
| Thm 1 forward, 14 targets, block sizes 1, 7, 128, 999, `M`, `> M`; exactly one pass, `≤ N·blk` logits alive | `test_streaming_forward_matches_dense` |
| Thm 1 cotangents `(h̄^p, W̄_0, B̄, Ā, b̄, h̄^q)` vs complex-step `< 1e−11`; shift invariance | `test_streaming_backward_matches_complex_step`, `test_closed_form_gradients` |
| Thm 2 | `test_monoid_laws_and_shard_merge`, `test_single_round_shard_protocol_deferred_linear_hbar` |
| Thm 3 hypotheses | `test_nerode_dimension_equals_k` (9 targets), `test_each_statistic_is_necessary_explicit_pairs` |
| Thm 4 | `test_jsd_translates_are_linearly_independent_no_finite_one_pass_scheme`, `test_jsd_non_interchangeable_prefixes_with_identical_partition_statistics` |
| Thm 5, Prop. 6 | `test_jsd_two_pass_value_three_pass_cotangents[λ = 0.5, 0.1, 0.9]`, `test_jsd_shift_stationarity_and_quadratic_pilot_bound` |
| §6 | `test_pilot_identity_exact_in_binary64`, `test_low_mantissa_conditioning_canonical_vs_nonnegative` (4 configurations) |
| §7 | `test_complexity_table_and_crossover_guard` |

## 9. Limitations

* Lower bounds (Thm 3, 4, Prop. in Thm 5) are for differentiable (resp. continuous) summaries whose dimension does not depend
  on `M`, with the remaining coordinates free. They say nothing about arithmetic cost for one fixed weight matrix.
* §6 bounds are first order in `u`; the measured levels are for the stated synthetic regimes. Block-scaled E2M1 was not analysed.
* The entropy weight `w(H) = e^{−κH}` is the only weight function treated; any smooth `w` gives the same statistics
  (`F = w(H)·D`), which the proof of Thm 3 does not cover case by case.
* `Ā` is delivered through the `N×r` accumulator `R`; this is `O(Nr)` workspace, not `O(1)` in `N`.
* The third-pass necessity is proved only in the write-once model stated in Thm 5(d).

## 10. Prior art and what is new

Source: the literature scout's report `notes/coord1/literature/LIT-A1-A2-D1.md` §4 (fetched 2026-12-03; not re-fetched by me;
re-check bibliographic details before external citation).

* Online softmax normaliser as an associative merge: Milakov and Gimelshein, arXiv:1805.02867.
* **The single-pass KL statistic with a two-pass backward is published**: StreamKL, arXiv:2606.20005 (five scalars including two
  running maxima; split-K merge; tile-by-tile recomputation in the backward); NVIDIA `flash_kd` (forward only); Cut Cross-Entropy,
  arXiv:2411.09009 (cross-entropy only). The scout found no blockwise treatment of JSD or of any mixture-based divergence, and
  none of the other divergences of §2.
* Finite-dimensional translation-invariant function spaces are exponential polynomials (Levi-Civita; Anselone–Korevaar): global
  statements; the scout found no citable bounded-interval version, which is why the audit proves one.
* Sum-decomposition of symmetric functions (Deep Sets; Wagstaff et al.): for fixed `M` a continuous decomposition of dimension
  `O(M)` always exists, so an impossibility statement must fix `k` independently of `M` — as Thm 4 does. No lower bound for a
  specific function was found there.
* Sketching lower bounds for information divergences (Guha, Indyk, McGregor) concern a different model and do not transfer.
* Geometric-mean JS: Nielsen 2019 (arXiv:1904.04017); its one-pass form (`k = 5`) follows the scout's derivation.

What this document adds: the table beyond KL with minimal dimensions and proofs; entropy-weighted and anchor laws; the
impossibility of exact one-pass JSD with the `n−1` bound; pass counts for JSD cotangents; shift stationarity; the low-mantissa
conditioning analysis and the pilot monoid; the one-round shard protocol; and the honest crossover model.
