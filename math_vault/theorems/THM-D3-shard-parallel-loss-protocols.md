# THM-D3 — Round- and Scalar-Optimal Shard-Parallel Protocols for Softcapped CE, f-Divergences and Mean Penalties

**Problem:** D3 (Track D, priority 1). **Coordinator:** math-swarm-4-combinatorial-unification.
**Sources:**
* `notes/coord-4/d3_lower_bounds.md` (d3-theorist; full proofs, `verify/d3_rank_ref.py` at 60 digits);
* `verify/d3_shard_protocols_ref.py` and `benchmarks/d3_shard/RESULTS.md` (d3-protocols);
* the one-pass monoids and minimal statistic counts of coordinator 1 (`theorems/THM-D1-streaming-divergence-monoids.md`,
  `notes/coord1/HUNT-D1.md`), which this theorem reuses and does not re-prove.

**Drop-in:** `impl/d3_shard_protocols.py` (248 lines, numpy only; by d3-finisher). API: `shard_stats`, `combine`,
`finalize`, `local_cotangents`, `jsd_two_round`, `plan`, `run`, plus the constants `TABLE` and `M_STAR`.
Optional `static=True` turns the merge into a native SUM all-reduce, and refuses when `(|a|+|b|)τ > 43`.
**Test:** `verify/test_thm_d3_shard_protocols.py`, 38 tests in under 1 s:
* binary64 against an independent dense oracle, < 1e-11 scaled;
* `P ∈ {1, 2, 3, 4, 8}` on ragged splits with empty shards, ties, `−10^30` masks and `−∞` for CE;
* bit-identical replicas, and round/scalar counts equal to `plan`;
* the universal 2-round protocol with `f = t log t` reproduces KL;
* a `(1,8,7)` check.

## 0. Actionable summary (per row, logits `z = τ·tanh(u/τ)` split over `P` coordinate shards)

| loss | collective rounds | scalars per round | extra rounds for local cotangents |
|---|---|---|---|
| softcapped CE, value formed at the target's shard | 1 | 1 (`Z`) | 0 |
| softcapped CE, value needed everywhere | 1 | 2 (`Z`, `1[c∈s]·z_c`) | 0 |
| mean penalty `φ(mean z)` | 1 | 1 | 0 |
| KL, reverse KL, χ², Hellinger², Tsallis-α, Rényi-α | 1 | 3 | 0 |
| `e^{−κH(p)}`·KL | 1 | 4 | 0 |
| **JSD_λ, triangular, TV (any smooth f-divergence)** | **2** | **2 + 2** | 0 |

* **Stabilisation.** Under softcap every exponent lies in a known interval of length `2τ(|α|+|β|)`, so a
  *static* shift replaces the running max: 0 extra scalars, valid in binary32 while
  `2τ(|α|+|β|) < 87` (τ < 43 for KL). Without a softcap, the (max, sum) monoid folds into the *same* round
  as a custom all-reduce op, at +1 scalar per distinct exponent vector. A collective restricted to built-in
  {sum, max} operations (e.g. NCCL) turns it into 2 rounds.
* **Volume.** Compared with gathering full rows, the wire drops by 1.1·10^4 to 2.6·10^5× at
  `M ∈ {131072, 262144}`, `P ∈ {2, 4, 8}`. The ratio does not depend on `N`.
* **Guard.** `P = 1` takes the local path: no round, no wire, one sweep. All-gather wins only for
  `M < M*`, where `M* ≤ 28` for every loss, so the protocol is chosen at every production shape.
  There is no regression at `N = 1024` or anywhere else.
* **Replicated cotangent `h̄`** (W row-sharded, `z = W h`). It is a sum over shards. Fold it into round 1 for
  `k + k_x(d + r) + k_y·d` scalars (KL: `k_x = k_y = 2`), or run a second all-reduce of `d` (+ `d` + `r`).
  Lower bound: `ν·(d − 1)` with `ν = 2` for KL. This is the only term that grows with the hidden size, so
  the second all-reduce is the practical default.

## 1. Model

Shard `s` holds coordinates `I_s` of `x, y ∈ R^M` (`p = softmax(x)`, `q = softmax(y)`, optionally after
softcap). A protocol runs `R` rounds. In each round every shard contributes a vector of `m_r` scalars that
are C¹ functions of its data and of earlier broadcasts. Afterwards every shard must output its exact local
cotangents `∂L/∂x_{I_s}`, `∂L/∂y_{I_s}`, and (where stated) the value. Smoothness of the message maps is
essential: with arbitrary real maps one scalar suffices, by a space-filling bijection.

## 2. Statements

**Theorem 1 (one-round protocols and zero-round backward).** If `L = F(Σ_s a(x_{I_s}, y_{I_s}))` with
additive statistics `a ∈ R^k` (the THM-D1 monoids), then one all-reduce of `k` scalars gives the value
everywhere, and each shard's cotangent is `x̄_i = Σ_a ∂F/∂Σ_a · ∂_x T_a(x_i, y_i)`. That is a function of
its own coordinates and the broadcast sums, so the backward costs **0 extra rounds**.
*Proof.* Chain rule through `Σ`; `∂Σ_a/∂x_i = ∂_x T_a(x_i, y_i)` involves only coordinate `i`. ∎
*The hypotheses matter* (kill D3-3). The forward must be an all-reduce or all-gather, not a reduce to a root
(that costs one broadcast of `∇F`). The combine must be a sum, or more generally one whose partial
derivative with respect to a shard's summary is a function of (total, own summary). A product combine
(`L = Π z_i`) has a one-round forward but needs an extra scalar for the backward, because `∂Π/∂φ_A` cannot
be recovered when `φ_A = 0`. A cancellative lift (sign, zero count, `Σ log|z|`) restores locality.

**Theorem 2 (folded max-shift).** For statistics `T_a = e^{α_a x + β_a y}·π_a(x, y)`, the elements
`(m_e, S̃_a)`, with one running max per exponent vector `e` and `S̃_a = Σ e^{α_a x_i + β_a y_i − m_{e(a)}} π_a`,
merge by `M_e = max(m_e, m′_e)`, `S̃″_a = S̃_a e^{m_e − M_e} + S̃′_a e^{m′_e − M_e}`. The merge is associative
and commutative with identity `(−∞, 0)`, so stabilisation costs no extra round. Empty shards or all-`−∞`
inputs require the guarded factors `where(S̃ > 0, e^{m − M}, 0)`. The unguarded merge returns NaN
(`e^{−∞ − (−∞)}`, kill D3-1). Alternatively, seed with a finite `−10^30`.
*Proof.* Any bracketing yields the max over the union and the invariant sum over the union. Every factor
is ≤ 1, and the argmax coordinate contributes `e^0`, so there is no overflow and no underflow of the
partition sums to 0. ∎
Checked in binary64 with logits in `[−900, 900]` and random merge trees: relative error 1.5e-15.

**Theorem 3 (every smooth f-divergence in two rounds, 2 + 2 scalars).**
Round 1: `(Z_p, Z_q)`.
Round 2: `A_p = Σ_i p_i f′(r_i)` and `A_q = Σ_i q_i (f(r_i) − r_i f′(r_i))`, with `r_i = p_i/q_i`.
Then `D_f = A_p + A_q`, `x̄_j = p_j (f′(r_j) − A_p)` and `ȳ_j = q_j (f(r_j) − r_j f′(r_j) − A_q)`.
For JSD_λ, `A_p = λK_p` and `A_q = (1−λ)K_q`.

*Proof.* With `D = Σ q f(p/q)`, we have `∂D/∂p_j = f′(r_j)` and `∂D/∂q_j = f(r_j) − r_j f′(r_j)`. The softmax
Jacobians give `x̄_j = p_j(f′(r_j) − Σ_i p_i f′(r_i))`, and likewise for `ȳ`. The value identity uses
`Σ_i p_i f′(r_i) = Σ_i q_i r_i f′(r_i)`. ∎

*Optimality* (d3-theorist, proofs in the note):
(i) No one-round protocol with a fixed number of smooth scalars exists for JSD, triangular or TV
(THM-D1 Thm 4 and the stacked mixed-Hessian rank `2n_s`).
(ii) Over any number of rounds, the scalars a shard sends total at least the pointwise mixed-Hessian
rank, which is 4 for these losses.
So 2 rounds and 4 scalars are optimal for forward plus backward. THM-D1's third *pass* is a local re-read,
not a communication round.

**Theorem 4 (softcapped CE and mean penalty).**
* CE `L = −z_c + log Σ e^{z_i}`: the cotangent is `z̄_i = p_i − δ_{ic}`, then `ū_i = z̄_i (1 − z_i²/τ²)`.
  Its mixed Hessian `−C_s p_s p_tᵀ C_t` has rank 1.
* `φ(mean z)`: one scalar. Without softcap, `mean z = w̄ᵀh + b̄` collapses to the column mean of `W`, which is
  0 scalars per row after one `(d+1)`-scalar all-reduce per weight update. That beats 1 scalar per row iff
  `N > d + 1`. Softcap destroys this structure.

## 3. Rounding (`(1,8,7)` operands, binary32 accumulation)

Each shard's partition sums are sums of non-negative terms `e^{z_i − shift}` (fixed shift under softcap),
so the relative error of a shard sum is at most `γ_{n_s}` in fp32 accumulation, plus the input rounding
`|δz_i| ≤ u|z_i|` with `u = 2^-8`, which perturbs each term by a factor `e^{±u|z_i|} ≤ e^{±uτ}`.

The merge adds `⌈log2 P⌉` more fp32 additions. Hence
`|Ẑ/Z − 1| ≤ e^{uτ}(1 + γ_{n_s + log2 P}) − 1`, and the log-sum-exp error is at most `uτ + γ_{n_s+log2 P}`
in absolute terms. Measured (impl test, `(1,8,7)` inputs, fp32 arithmetic): at most 61u on values and 960u
(JSD) on the cotangent L2 norm, far inside the first-order bound `4(1 + 2Aτ)γ_n` (about 2.5e5u).

**Only an absolute bound holds for CE** (kill D3-4). Storing the shift and the sum in `(1,8,7)` gives
`|CE~ − CE| ≲ |m|u + u`, so a small CE (a confident row) has no correct relative digits. For a relative
bound, compute `CE = log1p(Σ_{i≠t} e^{z_i − z_t})` when `z_t` is the max, carry that tail sum, and take the
softcap derivative from the pre-cap input (`sech²`), not from a rounded `z`.

The second low-precision trap is the **KL/entropy cancellation as `p → q`** (kill D1-K2 of coordinator 1): the
canonical statistics carry absolute error `O(u)` regardless of KL. Use the non-negative pilot form of
THM-D1 there.

## 4. Complexity, wire and guard (`N = 1024..32768`)

Per row and shard: forward 10–64 flops plus 4–24 transcendentals per local element; backward 12–52 plus
2–12; workspace `O(1)` in `M`. Each shard sends and receives `k·log2 P` scalars per row (butterfly).

| loss | `P` | protocol wire, `N = 1024` | `N = 32768` | naive gather, `N = 1024` (M = 131072) | ratio |
|---|---|---|---|---|---|
| CE (owner) | 2 / 4 / 8 | 2.0e3 / 8.2e3 / 2.5e4 | 6.6e4 / 2.6e5 / 7.9e5 | 1.3e8 / 2.0e8 / 2.4e8 | 6.6e4 / 2.5e4 / 9.6e3 |
| KL | 8 | 7.4e4 | 2.4e6 | 4.7e8 | 6.4e3 |
| JSD_λ | 8 | 9.8e4 | 3.1e6 | 4.7e8 | 4.8e3 |

The KL and JSD rows above are `k·log2 P·P` scalars per row (k = 3 and 4), times `N`. Full tables are in
`benchmarks/d3_shard/RESULTS.md` and in the test's JSON. Guard: `P = 1` is local; otherwise the protocol
is used unless `M < M*` (3–28).

## 5. Not proven / out of scope

* Lower bounds for non-smooth or quantized messages.
* `m_1 + m_2 ≥ 4` for exact (non-smooth) TV.
* The value-only JSD bound `m_1 ≥ 2`.
* The gap `k + k_x` in the `h̄` lower bound.

Per the charter, no further abstract lower-bound work is planned.
