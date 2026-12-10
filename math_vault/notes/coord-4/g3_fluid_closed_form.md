# G3 fluid limit — closed forms, proofs, and verification (coord-4, R3/R4/R5)

Reference code `verify/g3_fluid_ref.py` (float closed forms) · exact checks `verify/g3_fluid_checks.py`
(`run_all()` < 1 s) · scratch `scratch/coord-4/g3-fluid-proof/`. Discrete theorem:
`theorems/THM-G3-arena-ring-schedule.md` ("claim n" below refers to it).

## 0. Bugs found in `verify/g3_fluid_ref.py` and fixed (minimal edits, marked `FIX n` in the code)

1. **α_w = 0.** `_Kstar` raised `OverflowError` (ρ < 1), looped forever (ρ = 1) or returned the garbage value
   `1024` (ρ > 1). `lambert_K` raised `ZeroDivisionError`. For α_w = 0 the optimum over K is not attained
   (Prop. 0). Both functions now raise `ValueError("alpha_w must be > 0 ...")`. The fixed-K functions
   (`no_idle_chunks`, `idle_budget`) remain valid for α_w = 0.
2. **`pareto_points` omitted the barrier point.** When `c_{K*} < τ`, the point
   `K_b = min{K : c_K < τ}` with `t_q = 0` was dropped. That point is the makespan-optimal schedule
   (barrier mode). Example: `S=10, b_g=1, α_w=1, β_w=0.5, τ=7`. The true front is `{K=1: (C,Dn)=(16,13), K=2: (14,14)}`;
   the module returned only `K=1`. The original module fails the exact Pareto check on 252 of 600 random instances.
   Fixed per Thm 7.
3. **Exact ties `S = Φ_{K+1}` in `_Kstar`.** Float round-off in the cumulative sum could give `K*+1`. When
   `L < a` (the cap binds from the first chunk and `S = K_min·L`), this gives a wrong makespan. Example:
   `S=747/320, b_g=β_w=8/3, α_w=3/2, L=747/2240` gives `cmax_fluid = 18.225` against the exact `17.6143` (K*=7, not 8).
   Fix: compare against `S(1−10⁻¹²)`, so exact ties go to fewer chunks (always correct by Thm 3), and clamp
   `K* ≥ K_min`. The original module fails the exact K* check on 3 of 600 instances.

No other discrepancy was found (Section 12).

## 1. Model, notation, reduction

Chunks `B_1..B_K ≥ 0`, `Σ B_i = S`, optional cap `B_i ≤ L`. Gather of chunk i takes `b_g B_i`. Send takes
`ω_i = α_w + β_w B_i`. Wire release is `r = t_q + τ`. `k = M = ∞` (no arena) except in §9. Recurrence (`spec_recurrence`):
`G_i = G_{i−1} + b_g B_i`, `W_i = max(G_i, W_{i−1}, r) + ω_i`, `C = W_K`.
Notation: `a = α_w/b_g`, `ρ = β_w/b_g`, `σ_n = Σ_{j<n} ρ^j`, `Σ_n = Σ_{j=1}^{n−1} σ_j`
(`σ_0=0, σ_1=1, Σ_1=0, Σ_2=1`; `σ_{n+1} = 1+ρσ_n`, `Σ_{n+1} = Σ_n+σ_n`), `B* = a/(1−ρ)` (ρ<1), `P_i = Σ_{m≤i} B_m`,
`ramp_i(x) = ρ^{i−1}x + aσ_{i−1}` (the no-idle sequence started at x), `Φ_K = Σ_{j=0}^{K−1} min(L, aσ_j)`
(`L = ∞`: `Φ_K = aΣ_K`), `K_min = ⌈S/L⌉` (1 if no cap).

**Lemma 0 (reduction).** For every B, `C(B; r) = Kα_w + β_w S + max(r, c(B))` with
`c(B) = max_i h_i`, `h_i := b_g P_i − β_w P_{i−1} − (i−1)α_w = G_i − Σ_{m<i} ω_m`.
`c(B)` is the total wire idle time when r = 0.
*Proof.* Unrolling the isotone max-plus recurrence (claim 4) gives
`W_K = max(r + Σ_m ω_m, max_i [G_i + Σ_{m≥i} ω_m])`. Subtract `Σ_m ω_m = Kα_w + β_w S`. ∎

Hence `c_K := min{c(B) : B feasible}` determines `C*(K; r) = Kα_w + β_w S + max(r, c_K)`. The minimum is over the
closed set `B ≥ 0` and equals the infimum over positive B. `h_{i+1} − h_i = b_g(B_{i+1} − a − ρB_i)`, so
"no wire idle between i and i+1" is exactly `B_{i+1} = a + ρB_i`.

**Weak duality (used throughout).** For λ in the simplex put `Λ_m = Σ_{i≥m} λ_i` and `κ_m = b_g Λ_m − β_w Λ_{m+1}`.
For any feasible B and any μ:
`max_i h_i ≥ Σλ_i h_i = Σ_m κ_m B_m − α_w Σ_i λ_i (i−1) ≥ μS − L Σ_m (μ−κ_m)^+ − α_w Σ_i λ_i(i−1) =: D(λ, μ)`
(for each m, `(κ_m − μ) B_m ≥ −(μ−κ_m)^+ L`). Equality holds iff every `h_i` with `λ_i > 0` equals the max,
`κ_m < μ ⇒ B_m = L` and `κ_m > μ ⇒ B_m = 0`. Such (λ, μ) is an **exact optimality certificate**. The checks verify one
in `Fraction` arithmetic for every instance (`dual_bound`).

## 2. Prop 0 (α_w = 0) — known in substance (Potts–Baker / Şen et al., a = 0); infimum statement new

For α_w = 0, `c_K = b_g S/σ_K` (Thm 1), which is strictly decreasing in K. So `C*(r) = β_w S + max(r, c_K)` decreases to
`inf = max(b_g S, β_w S + r)`. The infimum is attained iff `r > b_g S·max(0, 1−ρ)` (no cap), at every `K ≥ K_r`.
Otherwise it is not attained and K* = ∞.
*Proof.* `σ_K` increases to `1/(1−ρ)` (ρ<1) or to ∞. `β_w S + b_g S(1−ρ) = b_g S`. ∎ (`check_edges`.)

## 3. Thm 1 (fixed K, no cap; `no_idle_chunks`, `idle_budget`) — **classical**

Wang–Krishnamurthy–Martin–Anderson–Culler, UCB CSD-98-981, Thm 3 (no-stall) and Thm 4 (ramp-up:
`x_{i+1} = (g_1−g_0)/G_0 + x_i G_1/G_0`, a unique bubble-free solution for each K). Baker–Trietsch notes ch. 12,
attached setups, eqs. (1)–(3). Şen–Topaloğlu–Benli 1998 for a = 0.

**Statement.** Let `x_K := (S − aΣ_K)/σ_K`.
(a) `c_K = b_g·max(0, x_K)`.
(b) If `x_K > 0` (⇔ `S > aΣ_K`), the unique optimiser is the no-idle ramp `B_i = ramp_i(x_K) > 0`, i.e. the unique
solution of `b_g B_{i+1} = α_w + β_w B_i`, `ΣB = S`. Every `h_i` equals c: all K gather→wire paths are critical.
(c) If `x_K ≤ 0` every optimiser has `B_1 = 0` (degenerate: K is too many chunks).
(d) For ρ ≠ 1, `x_K = B* + (S − K B*)/σ_K` and `B_i − B* = ρ^{i−1}(x_K − B*)`. For ρ = 1, `B_i = S/K + a(i − (K+1)/2)`.

*Proof.* Take `λ_i = ρ^{K−i}/σ_K > 0`. Then `Λ_m = σ_{K−m+1}/σ_K` and `κ_m = b_g(σ_{K−m+1} − ρσ_{K−m})/σ_K = b_g/σ_K`
for every m. Also `Σλ_i(i−1) = Σ_{j<K}(K−1−j)ρ^j/σ_K = Σ_K/σ_K`. So `Σλ_i h_i = b_g x_K` for **every** B with
`ΣB = S`, hence `c(B) ≥ b_g x_K`. The ramp makes all `h_i` equal and has `h_1 = b_g x_K`. When `x_K > 0` it is
feasible: `ramp_i(x) > 0` since `ρ, a ≥ 0`. Since all `λ_i > 0`, any optimiser has all `h_i` equal, which with
`ΣB = S` determines B uniquely. Always `c ≥ h_1 = b_g B_1 ≥ 0`. If `x_K ≤ 0`, then c = 0 is attained (Thm 2,
degenerate part) and forces `B_1 = 0`. (d) is algebra. ∎

## 4. Thm 2 (fixed K with cap L; `idle_budget`) — qualitative shape classical (Trietsch–Baker 1993, limited transporter capacity); exact regimes, uniqueness and certificate **new**

Assume `KL ≥ S` (otherwise infeasible: `c_K = ∞`). Put `d := (b_g − β_w)L − α_w = b_g(L(1−ρ) − a)`.
- (0) `c_K = 0` iff `S ≤ Φ_K`. Then every optimiser has `B_1 = 0` ("degenerate").
- **Case A** (`d ≤ 0`, i.e. ρ ≥ 1 or `L ≤ B*`). For `S ∈ (Φ_K, KL]` the unique optimiser is the *capped ramp*
  `y_i(x) = min(L, ramp_i(x))`, where `x ∈ (0, L]` is the unique root of `Y(x) := Σ_i y_i(x) = S`. Then
  `c_K = b_g x`. Explicitly, with n = number of uncapped chunks,
  `x = (S − aΣ_n − (K−n)L)/σ_n` and `ramp_n(x) ≤ L ≤ ramp_{n+1}(x)` (module regime `ramp`, `lo=1, hi=n`).
- **Case B** (`d > 0`, i.e. ρ < 1 and `L > B*`; then `Φ_K = aΣ_K`). For `S ∈ (aΣ_K, σ_K L + aΣ_K]` the optimiser is the
  uncapped ramp (Thm 1). For `S` in the q-th interval, q = 1..K−1, the optimiser is the *head-cap* schedule
  `B_1 = … = B_q = L`, then `B_{q+i} = ramp_i(b_q)` with `b_q = (S − qL − aΣ_m)/σ_m`, `m = K−q`, and
  `ρL + a < b_q ≤ L`. Then `c_K = q·d + b_g b_q` (module regime `headcap`, `lo=q+1, hi=K`). The wire idles
  between the head chunks.
  The intervals `(qL + σ_m(ρL+a) + aΣ_m, qL + σ_m L + aΣ_m]` tile `(σ_K L + aΣ_K, KL]`.

*Proof.* (0) If `S ≤ Φ_K`, truncate the zero-start capped ramp `z_i = min(L, aσ_{i−1})`: keep `z_i` for `i < n`, put
the remainder `≤ z_n` in chunk n, and zeros after. Then `h_1 = 0`. On the z-part the increments
`b_g(min(L, a+ρz_i) − a − ρz_i)` are `≤ 0`. At n the remainder only lowers h. After n the increments are
`−α_w − β_w B_i ≤ 0`. So `c = 0`. Conversely `c ≥ h_1 = b_g B_1 ≥ 0`, and the regimes below give `c > 0` for `S > Φ_K`.

*Case A, existence/uniqueness of x.* For `x ∈ (0, L]`, `ramp_i(x)` is nondecreasing in i. For ρ ≥ 1 the increment
is `a + (ρ−1)ramp_i > 0`. For ρ < 1 and `x ≤ L ≤ B*` it is `(1−ρ)(B* − ramp_i) ≥ 0`. So the uncapped indices form a prefix
`{1..n}`, n ≥ 1, and `ramp_{n+1}(x) ≥ L`: these are exactly the regime-n conditions. Each `y_i` is continuous and
nondecreasing in x, and `y_1 = x`, so Y is continuous and strictly increasing with `Y(0) = Φ_K`, `Y(L) = KL`.
*Certificate.* `λ_i = ρ^{n−i}/σ_n` on `1..n`, `μ = b_g/σ_n`. Then `κ_m = μ` for `m ≤ n` and `κ_m = 0 < μ` for `m > n`
(those chunks are at L). `D = (b_g/σ_n)(S − (K−n)L − aΣ_n) = b_g x`. Primal: `h_1 = … = h_n = b_g x`. The increment at n
is `b_g(L − ramp_{n+1}(x)) ≤ 0`, and after n it is `b_g(L − a − ρL) = d ≤ 0`. So `max h = b_g x = D`.
*Uniqueness.* For every optimal primal and this dual, complementary slackness holds. `λ_i > 0` on `1..n` forces the
no-idle equalities, `κ_m < μ` forces `B_m = L` for `m > n`, and `ΣB = S` fixes x.

*Case B.* Pure ramp: `B_1 ≤ L`, and the ramp is monotone between `B_1` and `B* < L`, so B is feasible and Thm 1's bound
applies. Head-cap certificate: `λ_i = ρ^{K−i}/σ_m` on `q+1..K`, `μ = b_g/σ_m`. Then `κ_j = μ` for `j > q`, and
`κ_j = b_g(1−ρ) < μ` for `j ≤ q` (because `σ_m(1−ρ) = 1−ρ^m < 1`), so the head is at L. Using `Σ_{i>q}λ_i(i−1) = q + Σ_m/σ_m`,
`D = (b_g/σ_m)(S − qL − aΣ_m) + q(b_g(1−ρ)L − α_w) = b_g b_q + q d`. Primal: the increments are d > 0 on the head and
`b_g(b_q − ρL − a) > 0` at q, and zero after. So the max is `h_{q+1} = … = h_K = q d + b_g b_q`. Uniqueness as in case A.
*Tiling.* `ramp` over `m+1` chunks from L equals L plus `ramp` over m chunks from `ρL+a`
(`σ_{m+1} = 1+ρσ_m`, `Σ_{m+1} = Σ_m+σ_m`). So the lower end of interval q equals the upper end of interval q−1.
Each interval is non-empty because `ρL+a < L ⇔ d > 0`. The last upper end is KL. ∎

**Corollary 2.1.** On `[Φ_K, KL]`, `c_K` is a continuous, strictly increasing function of S. Between regimes, c is
continuous: `(q−1)d + b_g L = q d + b_g(ρL+a)`.

## 5. Thm 3 (optimal K at r = 0; `_Kstar`, `optimal_K`) — criterion known in substance (Baker–Trietsch eqs. (4)–(5): bisection, "never a negative sublot"); exact form `K* = max{K : Φ_K < S}`, the cap case, the identities and the bracket **new**

Assume α_w > 0. Then:
(a) `K* = max{K ≥ 1 : Φ_K < S}` exists, `K* ≥ K_min`, and K* is the **unique** optimal chunk count among positive
schedules. `C(K) := Kα_w + c_K` is strictly decreasing on `[K_min, K*]` and nondecreasing on `[K*, ∞)`.
A tie `C(K*+1) = C(K*)` happens iff `S = Φ_{K*+1}` and `a ≤ L`; the (K*+1)-optimum then has a zero chunk.
(b) **Threshold:** `c_K > α_w ⇔ K < K*` (for K ≥ K_min).
(c) **Prepend inequality:** `c_{K+1} ≤ max(0, c_K − α_w)`. In particular `c_K` is nonincreasing in K.
(d) **Bracket:** `β_w S + K*α_w < C*(0) ≤ β_w S + (K*+1)α_w`.
(e) **No cap:** `σ_{K+1}x_{K+1} = σ_K(x_K − a)`, `C(K) − C(K+1) = b_g ρ^K x_{K+1}/σ_K`, and
`C*(0) = b_g S + α_w + β_w B_{K*}`. The last identity turns SPEC's "C ≈ b_g S + ω(last chunk)" into an equality.

*Proof.* (c) Prepending a zero chunk to B gives `h'_1 = 0` and `h'_{i+1} = h_i − α_w`.
(b) By Cor. 2.1, `c_K(S)` is strictly increasing. At `S = Φ_{K+1} = Σ_{i=1}^{K} min(L, aσ_i)` we have
`aσ_i = ramp_i(a)`. If `a ≤ L`, the optimiser is the (capped) ramp from `x = a`: in case A by uniqueness of the root,
in case B because the ramp from a stays below `B* < L`. So `c_K = α_w` there. If `a > L` we are in case A,
`c_K ≤ b_g L < α_w`, and `Φ_{K+1} = KL ≥ S`. In both cases `c_K > α_w ⇔ S > Φ_{K+1}`. Since `Φ_{K+1} − Φ_K = min(L, aσ_K) > 0`,
`{K : Φ_K < S} = {1..K*}`. `K* ≥ K_min` because `Φ_K ≤ (K−1)L`.
(a) For `K_min ≤ K < K*`, (b) and (c) give `c_{K+1} ≤ c_K − α_w`, i.e. `C(K+1) ≤ C(K)`. Equality would make
`(0, B^{(K)})` a (K+1)-optimiser with a zero first chunk. That contradicts the uniqueness in Thm 2 (S > Φ_{K+1}). For
`K ≥ K*`, `c_{K+1} = 0` and `C(K+1) − C(K) = α_w − c_K ≥ 0` by (b), with equality iff `c_K = α_w`.
(d) `0 < c_{K*} ≤ α_w`.
(e) The (K+1)-ramp from `x_{K+1}` continues as the K-ramp from `ρx_{K+1}+a` over `S − x_{K+1}`, which gives
`σ_K(ρx_{K+1}+a) + aΣ_K = S − x_{K+1}`. Subtract `σ_K x_K + aΣ_K = S`. Then
`C(K) − C(K+1) = b_g(x_K − x_{K+1} − a) = b_g(x_K − a)ρ^K/σ_{K+1}`. The last identity is `h_K = c`. ∎

## 6. Thm 4 (barrier r; `optimal_schedule`, `cmax_fluid`) — **new** (barrier objective)

`C*(r) = β_w S + min_{K ≥ K_min} [Kα_w + max(r, c_K)]`.
(i) If `r ≤ c_{K*}`, the optimum is K* in path mode and `C* = β_w S + K*α_w + c_{K*}` (unique K, except the Thm 3(a) tie at r = 0).
(ii) If `r > c_{K*}`, let `K_r = min{K ≥ K_min : c_K ≤ r}`; then `K_r ≤ K*`. The only possible optima are `K_r`
(barrier mode, `C = β_w S + K_rα_w + r`) and `K_r − 1` (path mode, `C = β_w S + (K_r−1)α_w + c_{K_r−1}`). The module's
bisection is valid because `c_K` is nonincreasing (Thm 3c). This holds with or without the cap, ρ ≥ 1 included.
*Proof.* Lemma 0 and `min_B max(r, c(B)) = max(r, c_K)`. (i) For `K < K*`, `Kα_w + max(r,c_K) ≥ C(K) > C(K*)`. For `K > K*`,
the value is `≥ Kα_w + r ≥ K*α_w + α_w + r ≥ K*α_w + c_{K*}` by Thm 3(b).
(ii) For `K ≥ K_r` the value is `Kα_w + r`, increasing in K. For `K < K_r` it is `C(K)`, strictly decreasing on
`[K_min, K*]`. ∎

## 7. Thm 5 (`tq_star`, φ*) — **new** (fluid specialisation of claim 3)

`t_q* = C*(τ) − τ − β_w S − α_w·K̂`, where `K̂` is the smallest optimal K at `r = τ`. Equivalently `t_q* = max(0, c_{K̂} − τ)`,
which is what the module computes: its tie rule picks the smallest K. `φ* = min(S, t_q*/b_g)/S`.
**Bound:** `t_q* ≤ α_w`, hence `φ* ≤ a/S`.
*Proof.* Claim 3 with `D(π) = Kα_w + β_w S`: the barrier-to-sink path depends only on K. Maximising `t_q` means
minimising K among optimal schedules. In case (i) of Thm 4, `t_q* = c_{K*} − τ ≤ α_w` (Thm 3b). In case (ii), path at
`K_r−1` requires `c_{K_r−1} ≤ α_w + r`, so `t_q* ≤ α_w`; barrier mode gives `t_q* = 0`. ∎
`t_q*` is discontinuous in the data (claim 8). The checks confirm `C*(τ + t_q*) = C*(τ) < C*(τ + t_q* + ε)` exactly.

## 8. Thm 6 (`sensitivities`, the "adjoint" clause of gate 1) — **new**

**Validity conditions** (all strict):
- V1: the optimal K is unique;
- V2: `r ≠ c_K`;
- V3: `S < KL` (if capped);
- V4 (path mode, capped): `d ≠ 0`, and the regime is interior. For a ramp: `B_n < L < ramp_{n+1}` (n<K), or `B_K < L`.
  For head-cap: `ρL + a < b_q < L`.

Under V1–V4, C* is real-analytic near θ = (S, b_g, α_w, β_w, r, L). With `λ_i = ρ^{hi−i}/σ_m` on `[lo, hi]`,
`m = hi−lo+1`, `μ = b_g/σ_m`, `ν_j = (μ − κ_j)^+`:

```
path:     ∂C/∂S = β_w + μ        ∂C/∂b_g = Σ λ_i P_i            ∂C/∂α_w = Σ λ_i (K−i+1)
          ∂C/∂β_w = Σ λ_i (S − P_{i−1})   ∂C/∂r = 0              ∂C/∂L = −Σ_j ν_j
          (ramp: −(K−n)·b_g/σ_n;  head-cap: −q·(μ − b_g(1−ρ)))
barrier:  (∂S, ∂b_g, ∂α_w, ∂β_w, ∂r, ∂L) = (β_w, 0, K, S, 1, 0)
```

*Proof (envelope theorem for this LP).* Near θ₀ the active set is fixed by V1–V4: the equalities
`h_lo = … = h_hi = c`, the capped chunks `B_j = L`, and `ΣB = S`. It determines `B(θ), c(θ)` through the explicit
regime formulas of Thm 2 (denominator `σ_m > 0`), which are analytic in θ. The strict inequalities persist, so these
formulas remain the optimum (Thm 2), K remains optimal (V1, continuity of each `C(K;·)`; V3 keeps K feasible), and
`r < c` or `r > c` persists (V2). On this neighbourhood, `c(θ) = Σ λ⁰_i h_i(B(θ); θ)` with λ⁰ frozen at θ₀, because
all supported `h_i` coincide. Differentiating gives `dc = Σλ⁰_i ∂_θ h_i + Σ_m κ_m dB_m`. Now `κ_m = μ` on free chunks,
`dB_m = dL` on capped chunks, and `Σ dB_m = dS`, so `Σκ_m dB_m = μ dS − Σν_j dL`. With `∂h_i/∂b_g = P_i`,
`∂h_i/∂β_w = −P_{i−1}` and `∂h_i/∂α_w = −(i−1)`, and adding `β_w S + Kα_w`, we get the table. ∎

*Remarks.* (1) At the optimal B, all K paths are critical (Thm 1b), so the makespan at fixed B is not
differentiable. The value function is, and its gradient is the specific convex combination λ of critical-path
coefficient vectors given by the LP dual: these are the cotangents of the max-nodes. The reverse sweep
`θ̄ = C̄·∇C*` costs O(K). (2) Off V1/V2, C* has kinks, and the one-sided derivatives are the neighbouring pieces' gradients.
Off V3, C* **jumps** upward: when S crosses `K·L` an extra chunk is forced. This is the jump size
`α_w − (c_K − c_{K+1})` and it is positive. The first draft of the checks hit it in barrier mode. Gradient checks
must exclude it.

## 9. Thm 7 (`pareto_points`, fixed) — **new**

For fixed K, the pairs (C_max, downtime) reachable are all weakly dominated by the single point
`(C_K, D_K) = (Kα_w + β_w S + max(τ, c_K), τ + Kα_w + β_w S)`, reached at `t_q = max(0, c_K − τ)`.
The Pareto set is `{K ∈ [K_min, K*] : c_K ≥ τ}` (path points, `t_q = c_K − τ`) plus the barrier point
`K_b = min{K : c_K < τ}` (`t_q = 0`), included iff `K_b ≤ K*` and (`K_b = K_min` or `C_{K_b} < C_{K_b−1}`).
*Proof.* `C ≥ Kα_w + β_w S + max(τ + t_q, c_K)` and `Dn = C − t_q ≥ D_K`, and both bounds are attained together. `D_K` is
strictly increasing in K, so K is Pareto iff `C_K` is a strict record minimum in increasing K. For `K < K_b`,
`C_K = C(K) + β_w S` is strictly decreasing (Thm 3a). For `K ≥ K_b`, `C_K = Kα_w + β_w S + τ` is increasing. ∎

## 10. Thm 8 (`lambert_K`, asymptotics) — exact root **new**; asymptotic orders classical (O(log S) sublots for ρ≠1, Trietsch 1987b via Baker–Trietsch)

No cap. `aΣ(x) = S` with `Σ(x) = (ρ^x − 1 − x(ρ−1))/(ρ−1)²`. With `p = ln ρ`, `q = ρ−1`, `c₀ = 1 + Sq²/a`, the root
x > 1 is `x = −c₀/q − W(−(p/q)e^{−pc₀/q})/p`, using branch `W_{−1}` for ρ>1 and `W_0` for ρ<1. For ρ = 1,
`x = (1+√(1+8S/a))/2`. Then **`K* = ⌈x⌉ − 1`**, because Σ is increasing on [1, ∞) and `K* = max{K : K < x}`.
- ρ < 1: `x = S/B* + (1 − ρ^x)/(1−ρ)` and `C*(0) = b_g S + α_w/(1−ρ) + β_w ρ^{K*−1}(S − K*B*)/σ_{K*}` (exact).
- ρ = 1: `C*(0) = b_g S + √(2α_w b_g S) + α_w/2 + (α_w/(2K*))(K*−K₀)²` with `K₀ = √(2S/a)` and
  `|K*−K₀| < 1/2 + 1/(8K₀)`.
- ρ > 1: `x = log_ρ(S(ρ−1)²/a) + O(log S/S)`, and by Thm 3(d) `C*(0) = β_w S + α_w K* + θα_w` with θ ∈ (0, 1].

## 11. Thm 9 (arena, k = 2) and the k = 3 question — Thm 9 **new**, proven; k = 3 answer **numerical**

**Thm 9 (k = 2 transparency).** Let B be any K-chunk schedule with k = ∞ times (G, W). The wire lags at i iff
`W_{i−1} > G_i`. Note `W_{i−1} − G_i = max(r, max_{j<i} h_j) − h_i`. Assume:
- (i) `B_i ≤ M` and `B_i + B_{i+1} ≤ M` for all i;
- (ii) `B_{i+1} ≤ a + ρB_i` at every lagging i ∈ {2..K−1}.

Then the k = 2, byte-M recurrence (variant V) gives the same W, so the same makespan.
*Proof.* With (i), `l(i+1) = i`, so `G²_{i+1} = max(G²_i, W²_{i−1}) + b_g B_{i+1}`. By induction,
`W²_j = W_j` for `j ≤ i` and `G_i ≤ G²_i ≤ max(G_i, W_{i−1})`. Without lag, `G²_{i+1} ≤ G_{i+1}`. With lag,
`G²_{i+1} ≤ W_{i−1} + b_g B_{i+1} ≤ W_{i−1} + ω_i ≤ W_i` by (ii). So `G_{i+1} ≤ G²_{i+1} ≤ max(G_{i+1}, W_i)` (the
lower bound by claim 1), and `W²_{i+1} = max(G²_{i+1}, W_i, r) + ω_{i+1} = W_{i+1}`. ∎

**Corollaries.**
- Uncapped path mode: h is constant and ≥ r, so there is no lag. The geometric ramp runs under k = 2 iff
  `M ≥ max_i(B_i + B_{i+1}) = max(B_1+B_2, B_{K−1}+B_K)` (the ramp is monotone). For an increasing ramp this reads
  `B_K ≤ (ρM + a)/(1+ρ)`, with `B_K = (C*(0) − b_g S − α_w)/β_w`.
- Uncapped barrier mode: lag everywhere, but `B_{i+1} = a + ρB_i`, so the condition is again only (i).
- Case A capped ramp (ρ ≥ 1 or `L ≤ B*`): `B_{i+1} = min(L, a+ρB_i)`, so only (i) is needed. `M ≥ 2L` suffices.
- Case B head-cap: (ii) fails at a lagging head chunk because `L > a + ρL`. This happens iff `r > h_i` for some head
  index `i ∈ [2, q]`. For q ≥ 2, a sufficient condition for transparency is `r ≤ h_2 = 2b_g L − ω(L)`.
- When (i)–(ii) hold for the k = ∞ optimum with cap `L = M`, that optimum meets the lower bound of claim 4. Then
  `C*_k = C*_2` for every k ≥ 2: **k = 3 cannot help**.
- Exact checks (`check_k2_arena`, 1000 instances): equality held whenever (i)–(ii) held. In all 11 instances
  where (ii) failed, the k = 2 makespan increased, so (ii) is not slack.

**Is k = 3 ever strictly better in the fluid limit? — Yes (numerical).** Variant V, fixed byte arena M.
Script `scratch/coord-4/g3-fluid-proof/k23_milp.py`: an exact MILP of `spec_recurrence`. Binary `y_{i,d}` = "chunk i
co-alive with d older chunks" with byte rows. A non-maximal d only adds waiting, so the MILP optimum is the spec optimum.
- Uniform sample (160 instances, ρ ∈ {<1, 1, >1}, K ≤ 9): k = 3 was never strictly better.
- Setup-light, barrier-heavy sample (240 instances, `α_w ∈ [0.01,1]·b_g S`, K ≤ 8): k = 3 strictly better in 7, all with
  ρ < 0.4, small α_w and `r ≥ 1.7·b_g M`. The largest gain is 0.77%.
- Certified example (`k23_cert.py`; floats are exact binary rationals): `b_g = 1`, `S = 1`,
  `β_w = 0.3909560321682567`, `α_w = 0.01929955492666096`, `M = 0.5693129521568564`, `r = 2.387492956793984`.
  The k = 3 schedule `B ≈ (0.078642, 0.151788, 0.338883, 0.078642, 0.151788, 0.130096, 0.070162)` pre-gathers three
  chunks filling M before r. Its makespan is **2.914955283267**, from exact `Fraction` `spec_recurrence` with the true M.
  The k = 2 MILP optimum over K ≤ 12 is **2.937704056721** (K = 8). The k = ∞ cap-M bound is 2.817048. The k = 2 value
  is a numerical optimum (HiGHS, `mip_rel_gap = 1e−9`, K ≤ 12). It is not a proof.
- Fixed slot size L instead of fixed M (`numeric_opt(k=2/3, L)`, slot-only blocking = variant F with `M = kL`;
  `k23_more.py`, 300 instances): k = 3 < k = 2 in 11. All 11 have ρ < 1, `L > B*` and `r ≥ 1.69·b_g L`, i.e. the
  barrier-mode head-cap regime where Thm 9(ii) fails. The gains reach 14%.

## 12. Verification record (`verify/g3_fluid_checks.py`; large run `scratch/coord-4/g3-fluid-proof/run_big.py`, 11 s)

Exact = `Fraction` arithmetic. Instances are random rationals with ρ ∈ (0,1) ∪ {1} ∪ (1,4], half capped, 40% of the
capped ρ<1 cases forced into case B. Exact ties (`S = Φ_K`, `S = KL`) arise naturally.

| check function | statement | instances (large run) | result |
|---|---|---|---|
| `check_fixed_K` | Thm 1, 2: exact dual certificate = primal; `spec_recurrence` exact; module regime/c/B | 2000 (1234 ramp, 97 head-cap, 669 degenerate) | all exact; module rel err ≤ 1.8e−13 |
| `check_Kstar` | Thm 3 (a)–(d), module `_Kstar`/`optimal_K`/`cmax_fluid` | 600 (K* ≤ 28) | all pass |
| `check_barrier_tq` | Thm 4, 5 (two-candidate rule, t_q* formula and bound, exact `C*(τ+t_q*±ε)`) | 600 (339 path, 261 barrier) | all pass |
| `check_pareto` | Thm 7 vs brute-force front | 600 (231 with a barrier point) | pass (original module: 252 fail) |
| `check_sensitivities` | Thm 6: exact dual-number derivative = exact envelope formula; exact difference quotient (h = 10⁻³⁰); module | 500 (+11 skipped by V1–V4) | exact equality; module ≤ 2.6e−15 |
| `check_lp` | `numeric_opt` LP per K and overall vs exact | 500 instances, 2248 (instance, K) pairs | max rel 2.3e−12 |
| `check_lambert` | Thm 8: `K* = ⌈x⌉−1` | 2000 (4 skipped: x within 1e−9 of an integer) | all pass |
| `check_k2_arena` | Thm 9, exact `spec_recurrence(k=2, M)` | 1000 | pass; 11/11 (ii)-failures changed |
| `check_edges` | Prop 0 (α_w=0), ρ=1 and ρ>1, cap from chunk 1 (`S = KL`), S tiny (K*=1 iff S ≤ a), r ≫ (barrier at K_min) | targeted | pass |
| `scratch/.../asym.py` | Thm 3(e) identities, Thm 8 ρ<1 exact formula and ρ=1 bound | 1500 instances, 16151 identity evaluations | exact |

`run_all()` with the default sizes takes 0.7 s. pytest usage: `from g3_fluid_checks import run_all; run_all()`, or call the
individual `check_*` functions.

## 13. Classical vs new (summary)

Classical: Thm 1 (no-idle ramp, unique for each K; Wang et al. Thm 3–4; Baker–Trietsch attached setups; Şen et al.).
The qualitative "geometric then fixed at the cap" shape (Trietsch–Baker 1993). The Baker–Trietsch optimal-n criterion
and O(log S) sublot counts.
New here: exact capped regimes with the head-cap case and uniqueness (Thm 2); `K* = max{K : Φ_K < S}` with the cap, the
threshold `c_K > α_w ⇔ K < K*`, the bracket and the identities (Thm 3); everything involving the barrier (Thm 4, 5, 7, the
bound `t_q* ≤ α_w`); sensitivities with explicit validity conditions and the jump at `S = KL` (Thm 6); the exact
Lambert-W root (Thm 8); k = 2 transparency (Thm 9). The k = 3 gain is numerical only.
