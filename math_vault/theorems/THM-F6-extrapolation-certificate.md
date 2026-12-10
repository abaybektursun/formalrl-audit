# THM-F6 — Certified extrapolation for RMS-normalised tanh loops: explicit Lipschitz constants, certified Jacobian norm, one-step and p-step Lyapunov certificates

**Problem:** F6 (Track F, priority 1), follow-up of THM-F1 Part A (GAP 2, Thm A5.3). **Coordinator:** `math-swarm-3-stochastic-dynamical`.
**Drop-in implementation:** `impl/f6_extrapolation_certificate.py` (244 lines) with `impl/f6_exact_kappa.py` (112 lines, the deterministic
Jacobian-norm tier). It reuses `impl/f1_contractivity_extrapolation_halting.py` and the certified-bound ideas of coordinator 2's THM-B5.
**Machine verification:** `verify/test_thm_f6_extrapolation_certificate.py`. Theory part: sympy, 80-digit mpmath, complex step and finite
differences. Implementation part: `m` an upper bound against the dense SVD under adversarial weights, `L` dominating every sampled slope,
diverging instances never certified, certified claims checked against long iterations and the dense `M`.
**JSON cost table:** `benchmarks/e14_f6/complexity.json`.

Part A is the theory (its §0 has the verdict table); Part B summarises the implementation.

## S.1 Specification (copy-paste)

```
L(R)      = sqrt(d)/y_lo * n2 n1 T(R) + (2/sqrt3) sqrt(d) a^2/y_lo^2 + erad/(sqrt(d) y_lo)     (post-norm, Thm 1)
            T(R) <= (4/(3 sqrt3)) max_i |w_i| (local tanh'' bound), a = 1 + n1 n2, y_lo = |ybar| - a R
m         tier "exact" (d <= 4096): deterministic 2r-reduction of the tangent Gram with a rounding enclosure (exact to ~1e-10)
          tier "lanczos" (d > 4096): k = 32..64 JVP+VJP pairs, kappa <= m_hat with probability >= 1 - delta (delta = 1e-9),
          inflation F = min(F_B5, F_KW); deterministic lower bound m_low always
certify   one-step (Cor 1.3 / THM-F1 A5.3): h = 2 L s/(1-m)^2 < 1 -> unique u*, dist(Phi^k(ubar), u*) <= q^k r_-,
          ||M|| <= q, rho(M) <= q, ||M^k|| <= q^k;   s from a binary64 recompute of Phi(u_{P-1})
          p-step (Thm 3) for non-normal blocks (||M|| >= 1 > rho(M)): rho(M) <= q_p^(1/p), ||M^(ap+j)|| <= q_p^a ||M||^j
practice  run to about P_train + 14 at evaluation time, certify there; the bound covers every deeper P_eval
limits    sufficient, not necessary; pre-norm: Lipschitz constant only (certificate GAP); (1,8,7) state storage not certifiable
          at d >= 1024 (rounding noise ~0.2 per step vs the ~0.036 allowed)
```

## S.2 Status (full table in Part A §0)

* **Proven:**
  * explicit Lipschitz constants for post-norm (Thm 1) and pre-norm (Thm 1') tanh blocks, plus `||D^2 Pi|| = (2/sqrt3) sqrt(d)/|y|^2`;
  * the Lanczos tier with failure probability `delta` (from THM-B5 Thm 2.2, 2.4, and the cited Kuczynski–Wozniakowski factor);
  * the one-step certificate (Cor 1.3);
  * the new p-step certificate (Thm 3);
  * a corrected consistency–contraction trade-off on a curve of targets (Prop 4), which gives the training guard
    `eps_floor(q) = (1-q)^2/(4B)`;
  * a rigorous rounding floor for binary32 / binary64 state storage (Cor 5).
* **Measured:**
  * `L` is 2.8–3.8x the sampled operator Lipschitz constant (7–13x on adversarial weights);
  * Lanczos overshoots by 1.087x at `k = 32` and 1.019x at `k = 64`;
  * planted blocks certify first at depth 12–16 for every `d` in {1024, …, 32768}, with `r_-` 1.9–2.8x the true distance;
  * trained tanh blocks (`d = 128`): p = 4 certifies 24/24 held-out inputs at median depth 20 (certified `rho` 0.84–0.92 against a
    true 0.68–0.71); nothing certifies at the training depth itself.
* **Refuted / corrected:**
  * the product-norm `m` tier is valid but useless (never below 1);
  * "every `|sigma_i - 1| <= 2 sqrt(2 L eps)`" fails on curve-shaped target sets (corrected, Prop 4);
  * (1,8,7) state storage cannot be certified at `d >= 1024`.
* **Answered by citation, not re-proven:** no `O(1)`-product surrogate certifies the norm (Urschel 2020, arXiv 2003.09362, Thm 3.1;
  `Theta(log d / sqrt eps)` products are needed). This is the registry's optional item, settled without budget.
* **Gaps:** a pre-norm certificate; a tighter `L` via the top singular pair (follow-up).

## S.3 Gates
* **Gate 1:** Part A.
* **Gate 2:** the verification file.
* **Gate 3:** Part B and the JSON. Exact tier: 472 forward-step equivalents at `d = 1024`, 1,880 at `d = 4096`. Lanczos tier: about 64 at
  every `d`. The weight Grams (`6 d r^2`) are paid once per checkpoint, or the caller passes certified norms. The certificate never runs on
  the forward path, so there is zero regression at `N = 1024`.
* **Gate 4:** `impl/f6_extrapolation_certificate.py` + `impl/f6_exact_kappa.py`, reviewed line by line by the theorist and cross-checked
  against its reference (<= 2e-9).

## S.4 Prior art (`notes/coord-3/literature/LIT-E14-F6-H11.md`)
* Singla–Feizi 2020 confirms the constant `max|tanh''| = 4/(3 sqrt3)`.
* Kuczynski–Wozniakowski 1992 (restated by Urschel 2020) gives the Lanczos inflation factor, cited.
* Numerical radius (`||M^k|| <= 2 w(M)^k`) is an alternative route, not used: it needs `M` at the unknown fixed point.
* arXiv 2609.16485 (abstract only): Kantorovich-style tube radii for tanh DEQs, the closest published certificate.

## S.5 Refuted claims
* Inside Part A: T2 product tier, T4 trade-off as stated, (1,8,7) certifiability. Any `cx5` kills are listed in the registry.

---


# Part A — Theory

*Merged from `scratch/coord-3/wave5/f6/PART_F6.md`.*

## F6: Certified matrix-free extrapolation bounds for RMS-normalised loops

Coordinator `math-swarm-3-stochastic-dynamical`, worker `f6-theorist`. This is a follow-up of THM-F1 Part A. It closes
GAP 2 of Part A §10 (no explicit `L` in Thm A5.3) and GAP 1 for binary32 and binary64 state storage, and it settles F1-A.2 and F1-A.3 to
the extent the charter allows. The spec for `builder2` (`impl/f6_extrapolation_certificate.py`) went out as v1 and v1.1.
Section 4 restates the final algorithm.

Machine verification: `test_f6_certificate.py` has 14 tests and runs in about 2 s. It is self-contained, with helpers `_f6_*`, and
uses sympy, 80-digit mpmath, complex step and finite differences. Every table below is regenerated by
`explore_tables.py` (A, C, D), `explore_tableB.py` (B), `explore_b5tier.py` (B5 tier) and `explore_trained.py`
(trained blocks). The raw outputs are in `tables_AC.txt`, `tableB_1.txt`, `tableB_2.txt`, `tableC_final.txt` and `trained.txt`.
The reference implementation is `f6_core.py`.

Legend:
- **PROVEN**: complete proof here. Tests are evidence, not the proof.
- **CORRECTED**: the conjecture is false as stated, and a corrected statement is proven.
- **NUMERICAL**: measured only.
- **GAP**: not proven.
- **REFUTED**: shown false.

### 0. Verdicts

| Target | Verdict | One line |
|---|---|---|
| T1 Lipschitz constant, post-norm | **PROVEN** (Thm 1) | `L(R) = sqrt(d)/y_lo · n2 n1 T(R) + (2/sqrt3) sqrt(d) a^2/y_lo^2 + erad/(sqrt(d) y_lo)`. The tanh term is O(1) and is 88–98% of `L` for d ≥ 1024. |
| T1 Lipschitz constant, pre-norm | **PROVEN** (Thm 1') | `‖DG(x)-DG(x')‖ ≤ n1 n2 (C2 max_i‖w_i‖ + (2/sqrt3)/sqrt d)/rho_lo^2 · |x-x'|`. An A5.3-type certificate for pre-norm is **GAP**: the rates there are algebraic, not geometric (Thm A3.2). |
| T1 tightness | NUMERICAL | `L` is 2.8–3.8x the sampled operator Lipschitz constant (7–13x on adversarial weights with `kappa(W1) = 1e8`) and 7–140x the sampled Lipschitz constant of `kappa` itself (Table A). |
| T2 certified `m`, "product" tier | PROVEN, but **REFUTED as a usable certificate** | `c0 (1 + n1 n2 max D)` is 1.09–1.43 at d = 1024..32768 against a true `kappa` of 0.65–0.73. It is never < 1 on any tested block. |
| T2 certified `m`, "lanczos" tier | **PROVEN** (Prop 2, from THM-B5 Thm 2.2 + 2.4) | k-step Lanczos on the tangent Gram operator (k JVP + k VJP). `kappa ≤ m_hat` with probability ≥ 1 − delta, and `m_low ≤ kappa` deterministically. The overshoot `m_hat/kappa` equals `sqrt(F)`: 1.10 at k = 32 and 1.025 at k = 64 (delta = 1e-9), and it barely depends on d. |
| T2 certified `m`, "2r-reduction" tier (builder2's `impl/f6` `kappa_bound`) | PROVEN there; checked here (NUMERICAL) | `G^T G = (d/|y|^2)[P_u + Z C Z^T]` with `Z` of size d×2r, plus a Cholesky/eigvalsh rounding enclosure. Deterministic and **exact to 1e-10 relative** (measured 1 + 1e-12 .. 1 + 1.7e-10 at d = 64..512). Per input: 29.3 r^3 flops (0.46 d forward steps) and 6 d^2 bytes. It is the best tier for d ≤ 4096. |
| T2 certified `m`, "explicit" tier | PROVEN (THM-B5 Thm L) | B5 ladder on the dense tangent Jacobian: deterministic, overshoot 1.02–1.07 (J = 3) and 1.008–1.015 (J = 5). Cost is O(d^3): 8,679 forward steps at d = 1024 and 278,503 at d = 32768. Use it only for validation. |
| T3 one-step pipeline | **PROVEN** (Cor 1.3) + NUMERICAL | It certifies at the first depth P = 12–16 for every d in {1024, ..., 32768} (Table B). r_-/true distance is 1.9–2.8; q/‖M‖ is 1.12–1.30. |
| T3 p-step pipeline (new) | **PROVEN** (Thm 3) | Certifies non-normal blocks with ‖M‖ ≥ 1 > rho(M). It gives `rho(M) ≤ q_p^{1/p}`, `‖M^{ap+j}‖ ≤ q_p^a ‖M‖^j` and `sup_k ‖M^k‖ ≤ max(1, normM_ub)^{p-1}`. Cost is 2k1 + 2p·kp products (384 at p = 4). |
| T3 trained blocks | NUMERICAL | 0/24 certify at P_train = 6. p = 4 certifies 24/24 at median depth 20. One-step certifies only under two-depth supervision (median depth 20–22). |
| T4 "all `|sigma_i(M) − 1| ≤ 2 sqrt(2 L eps)`" | **REFUTED** for curve-shaped target sets; **CORRECTED** (Prop 4) | On a curve of targets: `kappa(t) ≥ 1 − sqrt(2(1+Lambda) B eps)`. All `sigma_i` are constrained only for open target sets. A 5-line training guard follows. |
| F1 GAP 1 (rigorous rounding floor) | **PROVEN** for binary32/binary64 storage (Cor 5); not certifiable for `(1,8,7)` storage at d ≥ 1024 (NUMERICAL) | Cor 5 needs `eta' < max_R (1−m−L R)(R − 2 r_-) ≤ (1−m)^2/(4L) ≈ 0.036`. `(1,8,7)` storage gives `eta' ≈ 0.2` at d = 1024. |
| "No O(1)-product surrogate certifies without a Lipschitz bound" | not re-proven; answered by citation | For the spectral-norm part this is a published lower bound (Urschel 2020, arXiv 2003.09362, Thm 3.1: Krylov with m = o(ln n) steps fails with probability ≥ 1 − o(1/n)). Certification needs Θ(log d/sqrt(eps)) products, which matches Prop 2 / Table D. Excluded from our budget by the charter. |

### 1. Setting

The notation is that of THM-F1 Part A §1:
- block `F(u) = W2 tanh(W1 u + b1) + b2`, with `W1 ∈ R^{r×d}` (rows `w_i`) and `W2 ∈ R^{d×r}`;
- post-norm map `Phi(u) = Pi(u + F(u))`, `Pi(y) = sqrt(d) y/|y|`;
- sphere `S` of radius `sqrt d`, with geodesic distance `dist(u,v) = 2 sqrt(d) atan2(|u−v|, |u+v|)` (cancellation-free form);
- cap `C_R(ubar)` = the geodesic ball;
- `kappa(u) = ‖DPhi(u)|_{T_u S}‖_2 = ‖DPhi(u) P_u‖_2`, with `P_u = I − u u^T/d`;
- `y = u + F(u)`, `z = W1 u + b1`, `A(u) = I + J(u)`, `J = W2 diag(D) W1`, `D = sech^2(z)`.

Constants:
- `C2 = max|tanh''| = 4/(3 sqrt 3) = 0.7698003589`, attained at `Z* = atanh(1/sqrt 3) = 0.6584789485`;
- `CPI2 = 2/sqrt 3 = 1.1547005384`.

Weight-only quantities, computed once per checkpoint:
- `n1 ≥ ‖W1‖_2` and `n2 ≥ ‖W2‖_2` (certified upper bounds);
- `om_i = |w_i|`;
- `a = 1 + n1 n2`;
- `erad = n2(sqrt(r) + |b1|) + |b2|`.

### 2. Explicit Lipschitz constants (Target 1)

**Lemma 1.1 (second derivative of `Pi`; PROVEN).** For `y ≠ 0`, `yh = y/|y|`, `a_w = yh·w`, `w_perp = w − a_w yh`:

    D^2 Pi(y)[w, v] = (sqrt d/|y|^2) ( −(yh·w)(v − 3 yh (yh·v)) − w (yh·v) − yh (w·v) )
                    = −(sqrt d/|y|^2) ( yh (w_perp·v_perp) + a_w v_perp + a_v w_perp ),

and `‖D^2 Pi(y)‖ = CPI2 · sqrt(d)/|y|^2`.

*Proof.* Differentiate `DPi(y) = sqrt(d)(I/|y| − y y^T/|y|^3)` (Lemma A1.0) in the direction `w`. The second form follows by
substituting `w = a_w yh + w_perp`. For a symmetric bilinear map with values in a Hilbert space, `‖B‖ = sup_{|w|=1} |B(w,w)|`:
for each unit `e`, `<e, B>` is a real symmetric form, whose norm is its largest absolute eigenvalue `sup_w |<e, B(w,w)>|`. With
`s = |w_perp|^2`, `|B(w,w)|^2 = s^2 + 4 s(1−s)`, which is maximal at `s = 2/3` with value `4/3`. ∎ The test checks this with
sympy (d = 3, both forms), numerically (4000 random pairs never exceed `2/sqrt 3`, which is attained), and the maximiser in sympy.

**Lemma 1.2 (Lipschitz along curves via parallel frames; PROVEN).** Let `gamma` be a C^1 unit-speed curve on `S` with `y ≠ 0`
along it, and let `c = Phi∘gamma`. Then for almost every `tau`:

    |d kappa(gamma(tau))/d tau|  ≤  ‖D^2 Phi(gamma)[gamma'] P_gamma‖ + |DPhi(gamma) gamma| / d .

*Proof.*
1. Let `E_in(tau)` and `E_out(tau)` be orthonormal frames of `T_gamma S` and `T_c S`, parallel along `gamma` and `c` (on the sphere of
   radius `rho`, `e' = −(e·x') x/rho^2`). Since `DPhi(u)` maps into `yh^perp = T_{Phi(u)} S`, `kappa(gamma) = ‖X‖` with
   `X = E_out^T DPhi(gamma) E_in`, and `|kappa(tau_1) − kappa(tau_2)| ≤ ∫ ‖X'‖`.
2. Write `X' = E_out'^T DPhi E_in + E_out^T D^2 Phi[gamma'] E_in + E_out^T DPhi E_in'`.
3. The first term is `−(E_out^T c')(c^T DPhi E_in)/d = 0`, because `c^T DPhi(gamma) = 0`.
4. The third term is `−E_out^T (DPhi(gamma) gamma)(gamma'^T E_in)/d`, where the row `gamma'^T E_in` has norm 1. ∎

**Theorem 1 (Lipschitz constant of `kappa` on a cap; PROVEN).** Fix `ubar ∈ S`, `R > 0`, `zbar = W1 ubar + b1` and `ybar = ubar + F(ubar)`. Put

    tau_i(R) = sup{ |tanh''(t)| : |t − zbar_i| ≤ om_i R }   (exact: = C2 if the interval contains ±Z*, else the endpoint max),
    T(R) = max_i om_i tau_i(R) ≤ C2 max_i om_i ,      y_lo(R) = |ybar| − a R > 0,
    L(R) = sqrt(d)/y_lo · n2 n1 T(R)  +  CPI2 · sqrt(d) a^2 / y_lo^2  +  erad / (sqrt(d) y_lo).

Then `kappa∘gamma` is `L(R)`-Lipschitz for every C^1 unit-speed curve `gamma` inside `C_R(ubar)`. In particular
`kappa(u) ≤ kappa(ubar) + L(R) dist(u, ubar)` on `C_R(ubar)`, and `sup_{C_R} kappa ≤ kappa(ubar) + L(R) R`.

*Proof.* We use Lemma 1.2 and bound three things at a point `u ∈ C_R`.

(i) `|y(u)| ≥ |ybar| − a·dist(u, ubar)`. Integrate `d y(gamma)/d tau = A gamma'` along the geodesic from `ubar`, using
`‖A‖ ≤ 1 + ‖W2‖‖diag D‖‖W1‖ ≤ a` (since `D ≤ 1`).

(ii) For unit tangent vectors `t` and `v`:

    D^2 Phi(u)[t] v = D^2 Pi(y)[A t, A v] + DPi(y) DJ(u)[t] v,   DJ(u)[t] = W2 diag(tanh''(z) ⊙ W1 t) W1.

- The first term is at most `CPI2 sqrt(d) a^2/|y|^2` by Lemma 1.1.
- For the second term, `‖DPi(y)‖ = sqrt(d)/|y|`, and `‖diag(tanh''(z) ⊙ W1 t)‖ = max_i |tanh''(z_i)| |w_i·t| ≤ max_i tau_i om_i`.
  This uses `|z_i(u) − zbar_i| ≤ om_i |u − ubar| ≤ om_i R` (chord ≤ geodesic) and Cauchy–Schwarz.

(iii) `DPi(y) y = 0` gives `DPi(y) u = −DPi(y) F(u)`, hence `DPhi(u) u = DPi(y)(J u − F(u))`. Moreover
`J u − F(u) = W2 g − b2` with `g_i = phi(z_i) − b1_i sech^2 z_i`, where `phi(z) = z sech^2 z − tanh z` is monotone with
`phi(0) = 0` and `phi(±∞) = ∓1`, so `|phi| < 1`. Therefore `|DPhi(u) u|/d ≤ sqrt(d) erad/(|y| d)`.

Insert (i) into (ii) and (iii). ∎

*Size.* `|ybar| ≈ (1+c) sqrt d`, so the tanh term is dimension-free, of order `n1 n2 C2 max om/(1+c)`, while the other two are
O(1/sqrt d). At d = 1024..32768 (Table B) the tanh term is 0.465–0.747 and the rest is 0.012–0.10.

**Corollary 1.3 (closing Thm A5.3; PROVEN).** Let `m_hat ≥ kappa(ubar)`, `0 ≤ m_hat < 1` and `s = dist(ubar, Phi(ubar))`. If
some `R` has

    h = 2 L(R) s/(1−m_hat)^2 < 1,   r_- = 2s/((1−m_hat)(1+sqrt(1−h))) ≤ R,   r_- < (pi/2) sqrt d,

then all conclusions of Thm A5.3 hold with `m = m_hat`, `L = L(R)` and `q = m_hat + L(R) r_-`.
`L(R)` increases with `R`, so the upward iteration `R_0 = s/(1−m_hat)`, `R_{n+1} = r_-(L(R_n))` stops at the first consistent
`R` if one exists below the blow-up. On the linearisation at the certified fixed point:

    ‖M‖_2 = kappa(u*) ≤ q,   rho(M) ≤ q,   ‖M^k‖_2 ≤ q^k  (so sup_k ‖M^k‖_2 ≤ 1).

*Proof.* Thm 1 gives the hypothesis `kappa(u) ≤ m_hat + L dist(u, ubar)` of A5.3 on `C_R ⊃ C_{r_-}`. Then `u* ∈ C_{r_-}`
and `kappa(u*) ≤ m_hat + L r_-`. `DPhi(u*)|_T = M` because `Phi(u*) = u*`. ∎

**Theorem 1' (pre-norm; PROVEN).** Let `G(x) = x + f(Pi x)` with `f` the same block. On any segment on which
`|x| ≥ rho_lo sqrt d`:

    ‖DG(x) − DG(x')‖ ≤ L_pre |x − x'|,   L_pre = n1 n2 (C2 max_i om_i + CPI2/sqrt d) / rho_lo^2 .

*Proof.* We have `DG = I + J(Pi x) DPi(x)` and `D[J(Pi x) DPi(x)][w] = DJ[DPi w] DPi + J D^2 Pi(x)[w]`.
- First term: `‖DJ[t]‖ ≤ n2 n1 C2 max om |t|` and `‖DPi(x)‖ = sqrt(d)/|x|`, so it is at most `n2 n1 C2 max om · d/|x|^2`.
- Second term: `‖J‖ ≤ n1 n2`, and Lemma 1.1 bounds it by `n1 n2 CPI2 sqrt(d)/|x|^2`.
∎ (Test: adversarial weights, `rho_lo ∈ {0.5, 1, 2}`.)

**Table A: tightness of `L(R)`** (subset of rows; all rows are in `tables_AC.txt`; R = 0.05; 30 points per row; random, row-aligned and worst-unit-aligned directions).
`op` = sampled `sup‖X'‖` (operator derivative in parallel frames, by finite differences); `kap` = sampled `sup|d kappa/d tau|`.
Families (planted fixed point `F(u*) = c u*`; `W1 ~ N(0,1/d)`, `W2 = g N(0,1/r) − beta W1^T`):
- A: g = 0.25, c = 1;
- B: g = 0.5, c = 1 (`‖M‖ = 0.98`, `rho = 0.68`);
- C: g = 0.3, c = 1, beta = 0.5;
- D: g = 0.5, c = 0.5, beta = 0.5 (`‖M‖ = 1.16`);
- adv: `kappa(W1) = 1e8`, `‖W1‖ = 3`, `b1 ~ N(0, 2.5^2)`, `W2 = 2 N(0,1/r)`.

| d | family | L(R) | op | kap | L/op | L/kap | tanh / norm / rad terms |
|---|---|---|---|---|---|---|---|
| 32 | A | 0.7106 | 0.2387 | 0.0488 | 2.98 | 14.6 | 0.387 / 0.192 / 0.131 |
| 32 | B | 1.3789 | 0.4701 | 0.0803 | 2.93 | 17.2 | 0.778 / 0.424 / 0.177 |
| 32 | D | 2.2890 | 0.7099 | 0.3017 | 3.22 | 7.6 | 1.182 / 0.899 / 0.208 |
| 32 | adv | 16.909 | 1.2585 | 1.0286 | 13.4 | 16.4 | 5.386 / 10.717 / 0.807 |
| 64 | A | 0.6648 | 0.2094 | 0.0846 | 3.18 | 7.9 | 0.421 / 0.147 / 0.097 |
| 64 | C | 1.0500 | 0.3162 | 0.0396 | 3.32 | 26.5 | 0.678 / 0.251 / 0.121 |
| 64 | adv | 16.548 | 2.3054 | 1.0150 | 7.18 | 16.3 | 7.153 / 8.652 / 0.743 |
| 128 | A | 0.6477 | 0.2005 | 0.0055 | 3.23 | 117 | 0.464 / 0.116 / 0.067 |
| 128 | B | 1.2953 | 0.3984 | 0.0091 | 3.25 | 142 | 0.931 / 0.273 / 0.091 |
| 128 | D | 1.9915 | 0.6288 | 0.0227 | 3.17 | 88 | 1.344 / 0.544 / 0.103 |
| 128 | adv | 11.394 | 1.5044 | 0.2545 | 7.57 | 45 | 5.568 / 5.411 / 0.415 |

The test `test_f6_lipschitz_bound_vs_fd` checks `fd ≤ op ≤ L` pointwise. `op` is computed there from the analytic `D^2 Phi`,
which matches the complex step to `≤ 1e-11` relative. The factor of about 3 against `op` has a structural source:
`‖W2 diag(v) W1‖ ≤ n2 n1 max|v_i|` is attained only when the active unit's column and row align with the top singular directions.
The much larger gap to `kap` reflects the fact that `d kappa = a1^T dK b1` sees only the top singular pair. Follow-up F6-a.

### 3. Certified `m` (Target 2)

The tangent operator at `ubar` is `K v = c0 P_y (v + W2 (D ⊙ W1 v))` on `T_ubar`, with `c0 = sqrt(d)/|y|`, and its adjoint is
`K^T w = c0 P_ubar (w' + W1^T (D ⊙ W2^T w'))` with `w' = P_y w`. One Gram product `K^T K v` costs one JVP plus one VJP
(`8dr + O(d)` flops).

**Proposition 2 (Lanczos certificate; PROVEN, assembled from THM-B5 Thm 2.2 and Thm 2.4).**
- Draw `x = P_ubar g` with `g ~ N(0, I_d)`, and let `xi` be the top Ritz value after `k` Lanczos steps on `G = K^T K` in `T_ubar` (dimension `n = d−1`).
- Then `xi ≤ kappa^2` always.
- With `eps = I^{-1}_delta(1/2, (n−1)/2)` (conservatively `pi delta^2/(2n)`) and

      F(k, eps) = 1 / max_{s∈(0,1)} [ 1 − s − (1−eps)/(eps T_{k−1}((1+s)/(1−s))^2) ],

  we get `P(kappa^2 > F xi) ≤ delta` over the probe only (independent of the data).

*Proof.*
1. `c^2 = (v1·x)^2/|x|^2 ~ Beta(1/2, (n−1)/2)` because `x` is standard Gaussian in `T_ubar`, so `P(c^2 < eps) = delta` (B5 Thm 2.2).
2. On the event `c^2 ≥ eps`, B5 Thm 2.4 (Chebyshev test polynomial on `[0, (1−s) lam1]`, valid for PSD `G`) gives
   `xi ≥ lam1 [1 − s − (1−c^2)/(c^2 T^2)]` for every `s` simultaneously.
3. The right-hand side is increasing in `c^2`. ∎

The test re-checks both ingredients at 80 digits: the Beta tail against `sqrt(2 eps n/pi)`, and exact Krylov Rayleigh–Ritz
against the Chebyshev bound for `s ∈ {0.05, 0.2, 0.5}`. It also checks coverage at `delta = 0.05` on a spectrum where the raw
Ritz value fails more than half the time. In binary64 with two reorthogonalisation passes, `m_hat = sqrt(xi F (1+1e-10))` and
`m_low = sqrt(xi (1−1e-10))`, as in B5's `moment_lower`.

**Table D: worst-case overshoot `sqrt(F) = m_hat/sqrt(xi)`.**

| d | k | delta = 1e-3 | 1e-6 | 1e-9 | 1e-12 |
|---|---|---|---|---|---|
| 1024 | 16 | 1.1041 | 1.2409 | 1.4463 | 1.7331 |
| 1024 | 32 | 1.0263 | 1.0575 | 1.1019 | 1.1600 |
| 1024 | 64 | 1.0070 | 1.0147 | 1.0254 | 1.0392 |
| 1024 | 128 | 1.0019 | 1.0038 | 1.0065 | 1.0100 |
| 32768 | 16 | 1.1325 | 1.2856 | 1.5101 | 1.8198 |
| 32768 | 32 | 1.0329 | 1.0674 | 1.1151 | 1.1768 |
| 32768 | 64 | 1.0086 | 1.0171 | 1.0286 | 1.0432 |
| 32768 | 128 | 1.0023 | 1.0044 | 1.0073 | 1.0109 |

**Kuczyński–Woźniakowski alternative.** KW 1992 (Thm 4.2, as restated in Urschel 2020 eq. (5); source read by `lit5`; cited, not
re-proven) gives `P(theta_k < (1−eps) lam1) ≤ 1.648 sqrt(n) e^{−sqrt(eps)(2k−1)}`. This yields
`F_KW = 1/(1 − (ln(1.648 sqrt(n)/delta)/(2k−1))^2)`. Both factors depend only on `(k, n, delta)`, so the drop-in may use
`F = min(F_B5, F_KW)`, chosen before any data is seen; no union bound is needed. Values of `sqrt(F_B5)/sqrt(F_KW)`:

| d | k | delta = 1e-3 | 1e-6 | 1e-9 | 1e-12 |
|---|---|---|---|---|---|
| 1024 | 16 | 1.1041/1.0678 | 1.2409/1.2208 | 1.4463/1.6535 | 1.7331/inf |
| 1024 | 32 | 1.0263/1.0152 | 1.0575/1.0424 | 1.1019/1.0869 | 1.1600/1.1559 |
| 1024 | 64 | 1.0070/1.0037 | 1.0147/1.0099 | 1.0254/1.0194 | 1.0392/1.0325 |
| 32768 | 32 | 1.0329/1.0206 | 1.0674/1.0517 | 1.1151/1.1016 | 1.1768/1.1784 |
| 32768 | 64 | 1.0086/1.0050 | 1.0171/1.0120 | 1.0286/1.0224 | 1.0432/1.0363 |

KW is tighter for k ≥ 32 at moderate delta. The B5 Chebyshev form wins only at small k with small delta. Neither changes the
conclusions above: at k = 64 and delta = 1e-9 the gain of KW in `m` is 0.6%.

Measured: Lanczos has already converged at k = 32 for d ≤ 4096 (`sqrt(xi)/kappa = 1.0000` to 4 digits; within 0.2% at
d ≥ 8192, Table B), so `m_hat/kappa = sqrt(F)`. All of the slack is the price of a guarantee against a hidden top eigenvalue.

**Tier comparison** (`explore_b5tier.py`, family A/B, `ubar = u_15`; ratio = bound / exact `kappa`):

| d | fam | kappa | B5 ladder J=3 (rn) | B5 J=5 | B5 J=3 (tc_A100_chain) | Lanczos k=32 | Lanczos k=64 | product |
|---|---|---|---|---|---|---|---|---|
| 256 | A | 0.7251 | 1.0293 | 1.0080 | 1.0293 | 1.0968 | 1.0242 | 1.411 |
| 256 | B | 0.9888 | 1.0166 | 1.0082 | 1.0167 | 1.0968 | 1.0242 | 1.563 |
| 512 | A | 0.7291 | 1.0545 | 1.0108 | 1.0547 | 1.0993 | 1.0248 | 1.452 |
| 1024 | A | 0.7304 | 1.0733 | 1.0152 | 1.0739 | 1.1019 | 1.0254 | 1.454 |
| 1024 | B | 1.0044 | 1.0525 | 1.0145 | 1.0534 | 1.1019 | 1.0254 | 1.617 |

(The B5 bound is applied to `fl32(K)`, plus `‖K − fl32(K)‖_F`.)

**Table E: cost per sample** (`r = d/4`; fwd = `4dr + 3d` flops; Lanczos includes the reorthogonalisation; the product tier costs `O(r)` per sample
once `n1, n2, om` are known).

| d | r | fwd flops | Lanczos k=32 flops (fwd-eq.) | k=64 (fwd-eq.) | p=4 cert. (fwd-eq.) | p=8 (fwd-eq.) | explicit B5 J=3 (fwd-eq.) | L(R) search flops | workspace (k=64) |
|---|---|---|---|---|---|---|---|---|---|
| 1024 | 256 | 1.052e6 | 7.60e7 (72.3) | 160.5 | 426 | 683 | 8,679 | 2.3e5 | 0.52 MiB |
| 2048 | 512 | 4.200e6 | 2.86e8 (68.2) | 144.3 | 405 | 662 | 17,383 | 4.5e5 | 1.03 MiB |
| 4096 | 1024 | 1.679e7 | 1.11e9 (66.1) | 136.2 | 394 | 651 | 34,791 | 9.0e5 | 2.06 MiB |
| 8192 | 2048 | 6.713e7 | 4.37e9 (65.0) | 132.1 | 389 | 645 | 69,607 | 1.8e6 | 4.12 MiB |
| 16384 | 4096 | 2.685e8 | 1.73e10 (64.5) | 130.0 | 387 | 643 | 139,239 | 3.6e6 | 8.25 MiB |
| 32768 | 8192 | 1.074e9 | 6.90e10 (64.3) | 129.0 | 385 | 641 | 278,503 | 7.2e6 | 16.5 MiB |

Weight norms are a once-per-checkpoint cost. Options: B5 `certified_nu` (deterministic, `0.22 d^3` flops at `r = d/4`), or
Lanczos with k = 60 (probabilistic; measured overshoot 1.028–1.031 at d = 1024..32768). **Guard / zero regression:** the
certificate is an evaluation-time tool, run once per sample or batch and never on the inference path. Its cost is
`2k` products (64 forward-step equivalents at k = 32) at every d, so `N = 1024` has no regression by construction.

**2r-reduction tier (builder2, `impl/f6_extrapolation_certificate.py::kappa_bound`).** It is deterministic and uses three cached
weight Grams (`6 d r^2` flops once per checkpoint). Per input: `29.3 r^3` flops, which is 469 / 1,876 / 15,010 forward-step equivalents at
d = 1024 / 4096 / 32768, and a `6 d^2`-byte workspace (6.3 MB / 100 MB / 6.4 GB). Checked here against the dense SVD:
`kappa_bound/kappa − 1 ∈ [1e-12, 1.7e-10]` on planted blocks at d = 64, 256, 512.

**Recommendation.**
- d ≤ 4096: use the 2r-reduction tier. It is exact and deterministic, so `delta = 0`, and it saves the 10% Lanczos inflation of `m`, which
  is decisive when `m > 0.85`.
- d ≥ 8192, or many samples: use Lanczos with k = 32, delta = 1e-9 (64 forward-step equivalents at every d), and k = 64 when
  `m_low > 0.9`.
- The crossover in cost is at d ≈ 140 for k = 32 and at d ≈ 280 for k = 64. The crossover in usefulness is decided by the margin `1 − m`.
- The B5 explicit tier only for validation.
- Never use the product tier: it is valid but never < 1.

### 4. Certificate pipeline (Target 3)

**Algorithm 1 (one-step; inputs: weights, the last two iterates `u_{P−1}`, `u_P`; in binary64).**
1. Set `ubar = u_{P−1}` and `s = dist(u_{P−1}, u_P)`. For low-precision tapes, recompute `u_P = Phi(u_{P−1})` in binary64 first:
   `(1,8,7)` storage alone moves `u_P` by about `2^{−8} sqrt d`, which is far larger than any certifiable `s`.
2. Compute `(m_hat, m_low)` by Prop 2. If `m_low ≥ 1`, exit early: `kappa(ubar) ≥ 1` deterministically, so try p > 1.
3. Run the upward search of Cor 1.3. Output `h`, `r_-`, `q`, `gamma = q^2` and `delta_total = delta`.
4. Guarantee, with probability ≥ 1 − delta:
   - there is a unique fixed point `u* ∈ C_{r_-}(u_{P−1})`;
   - `dist(u_{P−1+k}, u*) ≤ q^k r_-` for all `k ≥ 0`;
   - `V = dist^2(·, u*)` decreases by the factor `gamma` on `C_{r_-}`;
   - `‖M^k‖ ≤ q^k` and `rho(M) ≤ q`, for every `P_eval > P_train`.

**Theorem 3 (p-step certificate; PROVEN).** Let `Psi = Phi^p` and `ubar_j = Phi^j(ubar)`. Assume:
- `m0 ≥ kappa(ubar)`;
- `m_p ≥ kappa_Psi(ubar) = ‖K(ubar_{p−1}) ··· K(ubar_0)‖`;
- `s_p = dist(ubar, ubar_p)` and `s_1 = dist(ubar, ubar_1)`.

For `R > 0` set:
- `R_0 = R`;
- `L_j = L(R_j)` (Thm 1 at centre `ubar_j`);
- `Lam_0 = m0 + L_0 R_0`;
- `Lam_j = m0 + L^{(0)}(R_j + e_j)(R_j + e_j)` for `j ≥ 1`, where `e_j = dist(ubar, ubar_j)` and `L^{(0)}` is Thm 1 at centre `ubar`;
- `R_{j+1} = Lam_j R_j`;
- `L_p = Σ_{j<p} L_j (Π_{j<i<p} Lam_i)(Π_{i<j} Lam_i)^2`.

If `h_p = 2 L_p s_p/(1−m_p)^2 < 1`, `r_- = 2 s_p/((1−m_p)(1+sqrt(1−h_p)))`, `r_+ = (1−m_p)(1+sqrt(1−h_p))/L_p`, and
`need = max(r_-, Lam_0 r_- + s_1) ≤ R` with `need < r_+`, then:
- (a) `Psi` maps `C_{r_-}` into itself, is a `q_p`-contraction there with `q_p = m_p + L_p r_-`, and has a unique fixed point `u*` there;
- (b) `Phi(u*) = u*`;
- (c) `‖M^p‖ ≤ q_p`, `rho(M) ≤ q_p^{1/p}`, `‖M‖ ≤ m0 + L_0 r_-`, and `‖M^{ap+j}‖ ≤ q_p^a ‖M‖^j`;
- (d) `dist(Phi^{ap+j}(ubar), u*) ≤ (Π_{i<j} Lam_i) q_p^a r_-`.

*Proof.*
1. (Containment.) `C_{R_j}(ubar_j) ⊂ C_{R_j+e_j}(ubar)`, so `Lam_j ≥ sup_{C_{R_j}(ubar_j)} kappa` by Thm 1 at centre `ubar`; for
   `j = 0`, by Thm 1 at centre `ubar_0`. Pushing geodesics from `ubar_j` forward gives `Phi^j(C_R(ubar)) ⊂ C_{R_j}(ubar_j)` by induction.
2. (Lipschitz constant of `kappa_Psi`.) Let `gamma ⊂ C_R` be a unit-speed curve and `gamma_j = Phi^j∘gamma ⊂ C_{R_j}(ubar_j)`, which has
   speed `≤ Π_{i<j} Lam_i`. Take parallel frames along each `gamma_j`; then `kappa_Psi(gamma) = ‖X_{p−1}···X_0‖` with `‖X_i‖ ≤ Lam_i`.
   Lemma 1.2 and Thm 1 bound `‖X_j'‖ ≤ L_j |gamma_j'|`, because both terms of Lemma 1.2 are linear in the speed. The product rule
   then gives `|d kappa_Psi/d tau| ≤ L_p`, where the head product norm contributes the second factor `Π_{i<j} Lam_i`.
3. (a) is Thm A5.3 applied to `Psi`.
4. (Uniqueness.) A fixed point `v` of `Psi` in `C_R` with `t = dist(v, ubar) < r_+` satisfies `t ≤ s_p + m_p t + L_p t^2/2`
   (A5.3 majorant along the geodesic from `ubar`), hence `t ≤ r_-`.
5. (b) `Phi(u*)` is a fixed point of `Psi`, and `dist(Phi(u*), ubar) ≤ Lam_0 r_- + s_1 ≤ need`, so `Phi(u*) = u*` by step 4.
6. (c) The tangent map of `Psi` at `u*` is `M^p`, and Thm 1 at centre `ubar` gives the bound on `‖M‖`.
7. (d) `Phi^j` is `Π_{i<j} Lam_i`-Lipschitz on the convex cap `C_{r_-}` (step 1). ∎

**Algorithm 2 (p-step).** Inputs: `traj = [u_{P−p}, ..., u_P]` from the tape.
- One Lanczos run with k1 = 64 at `traj[0]` gives `m0`.
- A chain-Gram Lanczos run with kp = 32 (p JVPs forward, then p VJPs in reverse) gives `m_p`.
- Upward search on `R` starting from `max(s_p/(1−m_p), m0 s_p/(1−m_p) + s_1)`.
- `delta_total = 2 delta`. Cost: `2 k1 + 2 p kp` products.

**Table B: production widths** (`r = d/4`, planted families A and C; `n1, n2` by Lanczos k = 60 with delta = 1e-9;
`m_hat` by Lanczos k = 32 with delta = 1e-9; reference `kappa` by Lanczos k = 128; the first certifying depth is searched over
P ∈ {12, 16, 20, 24, 32, 40, 48}).

| d | fam | n1 (ovs) | n2 (ovs) | L(0) = tanh+norm+rad | m product | kappa(ubar) | m_low | m_hat | ‖M‖ | first P | s | h | r_- | true dist | q | Lanczos wall |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 1024 | A | 1.544 (1.028) | 0.771 (1.028) | 0.539 = 0.472+0.043+0.023 | 1.095 | 0.7222 | 0.7222 | 0.7957 | 0.7222 | 12 | 2.61e-2 | 0.682 | 1.64e-1 | 5.95e-2 | 0.885 | 0.01 s |
| 1024 | C | 1.536 (1.028) | 1.188 (1.028) | 0.832 = 0.730+0.072+0.029 | 1.412 | 0.6516 | 0.6516 | 0.7180 | 0.6516 | 12 | 1.29e-2 | 0.271 | 4.92e-2 | 2.58e-2 | 0.759 | 0.02 s |
| 2048 | A | 1.543 (1.028) | 0.766 (1.028) | 0.518 = 0.471+0.030+0.017 | 1.091 | 0.7257 | 0.7257 | 0.8015 | 0.7257 | 16 | 4.29e-3 | 0.113 | 2.22e-2 | 9.94e-3 | 0.813 | 0.05 s |
| 2048 | C | 1.548 (1.028) | 1.200 (1.028) | 0.820 = 0.747+0.052+0.021 | 1.429 | 0.6528 | 0.6528 | 0.7210 | 0.6528 | 12 | 1.67e-2 | 0.352 | 6.61e-2 | 3.35e-2 | 0.775 | 0.05 s |
| 4096 | A | 1.535 (1.029) | 0.772 (1.029) | 0.508 = 0.475+0.022+0.012 | 1.092 | 0.7231 | 0.7228 | 0.8002 | 0.7231 | 16 | 6.15e-3 | 0.157 | 3.21e-2 | 1.42e-2 | 0.817 | 0.20 s |
| 4096 | C | 1.537 (1.029) | 1.203 (1.029) | 0.777 = 0.725+0.037+0.015 | 1.425 | 0.6542 | 0.6542 | 0.7243 | 0.6542 | 12 | 2.46e-2 | 0.506 | 1.05e-1 | 4.94e-2 | 0.806 | 0.18 s |
| 8192 | A | 1.540 (1.030) | 0.770 (1.030) | 0.488 = 0.465+0.015+0.008 | 1.093 | 0.7239 | 0.7225 | 0.8018 | 0.7239 | 16 | 7.75e-3 | 0.194 | 4.12e-2 | 1.80e-2 | 0.822 | 1.23 s |
| 8192 | C | 1.541 (1.030) | 1.203 (1.030) | 0.764 = 0.728+0.026+0.010 | 1.427 | 0.6570 | 0.6568 | 0.7289 | 0.6570 | 12 | 3.44e-2 | 0.720 | 1.66e-1 | 6.92e-2 | 0.857 | 0.77 s |
| 16384 | A | 1.542 (1.030) | 0.773 (1.030) | 0.483 = 0.466+0.011+0.006 | 1.096 | 0.7264 | 0.7262 | 0.8078 | 0.7264 | 16 | 1.25e-2 | 0.327 | 7.15e-2 | 2.92e-2 | 0.842 | 3.09 s |
| 16384 | C | 1.544 (1.030) | 1.205 (1.030) | 0.753 = 0.727+0.018+0.007 | 1.430 | 0.6558 | 0.6558 | 0.7295 | 0.6558 | 16 | 3.16e-3 | 0.065 | 1.19e-2 | 6.35e-3 | 0.739 | 3.03 s |
| 32768 | A | 1.545 (1.031) | 0.773 (1.031) | 0.476 = 0.465+0.008+0.004 | 1.097 | 0.7247 | 0.7238 | 0.8071 | 0.7247 | 16 | 1.63e-2 | 0.418 | 9.57e-2 | 3.78e-2 | 0.853 | 12.2 s |

(`kappa(ubar)` coincides with `‖M‖` to 4 digits because `ubar` is already within about 1e-2 of `u*`. The wall times are CPU, 2 cores, binary64.)

Reading Table B:
- The first certifying depth does not depend on d (12–16).
- `L` tends to its tanh term like `1/sqrt d`.
- The certified radius is 1.9–2.8 times the true distance.
- The certified one-step rate `q` is 1.12–1.30 times `‖M‖`.

**Table C: certification rate and slack** (d = 256, r = 64, 6 seeds per family, delta = 1e-9; columns are P_train = 8, 12, 16, 24, 32, 48;
slack = median `r_-`/true distance; `q` is the median certified one-step `q` for p = 1 and `q_p^{1/p}` for p > 1; "truth" is `‖M‖` for p = 1 and `rho(M)` for p > 1).

| fam | p | 8 | 12 | 16 | 24 | 32 | 48 | slack | q | truth |
|---|---|---|---|---|---|---|---|---|---|---|
| A | 1 | 0.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 2.02 | 0.791 | 0.716 |
| A | 2 | 0.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.51 | 0.746 | 0.572 |
| A | 4 | 0.00 | 0.17 | 1.00 | 1.00 | 1.00 | 1.00 | 1.19 | 0.708 | 0.567 |
| B | 1 | 0.00 | 0.00 | 0.00 | 0.00 | 0.17 | 0.17 | 44.7 | 0.991 | 0.904 |
| B | 2 | 0.00 | 0.00 | 0.00 | 0.67 | 0.83 | 0.83 | 6.71 | 0.957 | 0.635 |
| B | 4 | 0.00 | 0.00 | 0.00 | 1.00 | 1.00 | 1.00 | 1.95 | 0.872 | 0.645 |
| B | 8 | 0.00 | 0.00 | 0.00 | 1.00 | 1.00 | 1.00 | 1.16 | 0.801 | 0.645 |
| C | 1 | 0.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.76 | 0.717 | 0.649 |
| C | 4 | 0.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.08 | 0.604 | 0.500 |
| D | 1, 2 | 0 | 0 | 0 | 0 | 0 | 0 | — | — | — |
| D | 4 | 0.00 | 0.00 | 0.00 | 0.00 | 1.00 | 1.00 | 2.98 | 0.928 | 0.667 |
| D | 8 | 0.00 | 0.00 | 0.00 | 0.00 | 0.67 | 1.00 | 1.36 | 0.859 | 0.667 |
| E | 1 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.32 | 0.640 | 0.581 |
| E | 4 | 0.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.05 | 0.595 | 0.529 |

Family E is g = 0.1, c = 1 (nearly normal). The full table, including the p = 2 and p = 8 rows of every family, is in `tableC_final.txt`.

Extrapolation slack of p = 1 at `P_eval = P + 8`: the bound `q^9 r_-` divided by the true distance has median 37–65 (A),
41–53 (C) and 6.9–7.9 (E), and is never < 1. This is `(q/rho)^9 × r_-/dist`. **Conclusion:**
- For non-normal blocks (`‖M‖ ≥ 0.9` or `‖M‖ > 1 > rho`), the one-step certificate is hostage to `‖M‖`, not to `rho`.
- p = 4 removes this: it certifies every B seed from P = 24 and every D seed from P = 32. Over all 36 (seed, depth) cells, p = 1 certifies 2/36 for B and 0/36 for D.
- p = 4 also tightens `rho(M) ≤ q_4^{1/4}` to within 1.1–1.4x of the truth.

**Table T: trained tanh blocks.** Associative memory: 8 patterns, d = 128, r = 32, input = pattern + N(0, 0.6^2) noise then
normalised, P_train = 6, Adam with 500 steps and batch 16, 24 held-out inputs.

| supervision | seed | median err at P_train | at P+40 | converge | kappa(u_{P−1}) | cert. at P_train p=1 / p=4 | at P+20 p=1 / p=4 | median first P, p=1 | median first P, p=4 | r_-/dist p=1 | q | ‖M‖ true | rho_ub p=4 | rho true |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| terminal | 0 | 0.505 | 0.142 | 24/24 | 0.987 | 0/24, 0/24 | 8/24, 24/24 | > 60 | 20 | 6.84 | 0.964 | 0.984 | 0.915 | 0.708 |
| terminal | 1 | 0.441 | 0.135 | 24/24 | 0.996 | 0/24, 0/24 | 4/24, 24/24 | > 60 | 20 | 14.4 | 0.971 | 0.998 | 0.891 | 0.712 |
| two-depth | 0 | 0.387 | 0.124 | 24/24 | 0.855 | 0/24, 0/24 | 14/24, 24/24 | 20 | 20 | 4.47 | 0.942 | 0.851 | 0.847 | 0.675 |
| two-depth | 1 | 0.348 | 0.118 | 24/24 | 0.879 | 0/24, 0/24 | 14/24, 24/24 | 22 | 20 | 5.94 | 0.947 | 0.881 | 0.844 | 0.687 |

(`q`, `r_-/dist` and `rho_ub` are medians over the samples that certified. "> 60" means that fewer than half of the samples certified by depth 60.)

**Practical reading.**
- Trained loops are not converged enough at P_train for a Kantorovich certificate. The certificate needs
  `s ≲ (1−m)^2/(2L)`, about `1e-2` in geodesic units.
- Run the loop to `P_c ≈ P_train + 14` at evaluation time and certify there with p = 4. The bound then covers every `P_eval ≥ P_c`.
- Two-depth supervision lowers `‖M‖` from about 0.99 to about 0.87 here, which makes one-step certification possible. With finite target sets
  this is consistent with Prop 4: consistency and contraction conflict only on continuum targets.

### 5. Consistency–contraction trade-off (Target 4)

**Counterexample to F1-A.2 as stated (REFUTED; test).** Take `F(u) = c Q Q^T u` with `Q ∈ R^{d×2}` orthonormal and `c = 0.7`.
- Every point of the great circle `S ∩ span Q` is a fixed point, so the two-depth error is `eps = 0` on a continuum of targets.
- Yet `sigma(M) = {1, 1/(1+c), ...}`: the value 1 is along the circle and `1/(1+c) = 0.588` in every normal direction. Checked to 1e-13.

So "every `|sigma_i − 1| ≤ 2 sqrt(2 L eps)`" fails unless the target set is open in `S`.

**Proposition 4 (corrected; PROVEN).** Let `t0` be the midpoint of a geodesic arc of targets with direction `v` and half-length
`≥ sqrt(2A/B)`. Assume:
- every target `t` on the arc has a state `w` with `dist(w, t) ≤ eps` and `dist(Phi(w), t) ≤ eps` (two-depth error eps);
- `Lambda ≥ sup kappa` near the arc.

Put `A = (1+Lambda) eps` and `B = L_glob + 1/sqrt d`, where `L_glob` is the `R`-free version of Thm 1 (`T = C2 max om`) with
`y_lo = inf |y|` near the arc. Then

    |(DPhi(t0) − I) v| ≤ sqrt(2 A B),   hence   kappa(t0) ≥ 1 − sqrt(2 (1+Lambda) B eps).

For an open set of targets this holds for every `v`, so every `|sigma_i(M) − 1| ≤ sqrt(2AB)`; this is the original claim with
corrected constants.

*Proof.*
1. `dist(Phi(t), t) ≤ dist(Phi(t), Phi(w)) + dist(Phi(w), t) ≤ (Lambda + 1) eps`, and chord ≤ geodesic.
2. For a unit `e`, put `phi(sigma) = e·(Phi(gamma(sigma)) − gamma(sigma))`. Then `|phi| ≤ A`, and since `|gamma''| = 1/sqrt d`,
   `|phi''| ≤ ‖D^2 Phi[gamma', gamma']‖ + |DPhi gamma|/d + 1/sqrt d ≤ B` (Lemma 1.1 and Thm 1 (ii)–(iii)).
3. Taylor at `±h` gives `2h|phi'(0)| ≤ 2A + h^2 B`. Take `h = sqrt(2A/B)` and then the supremum over `e`. ∎

**Training guard (5 lines).** Suppose targets form a continuum (curves or manifolds of inputs to outputs) and the two-depth loss
reaches `eps`.
1. The certifiable rate at those targets is `q ≥ 1 − sqrt(2(1+q) B eps) ≥ 1 − 2 sqrt(B eps)`.
2. Hence `eps_floor(q) = (1 − q)^2/(4B)`.
3. Pushing the two-depth error below `eps_floor` rules out a q-contractive extrapolation certificate at those targets.
4. In that regime extrapolation stability rests on neutral (near-identity) dynamics, which Thm A5.3 cannot certify.
5. With finite target sets there is no conflict (Table T: two-depth supervision helps).

### 6. Rigorous rounding floor (closes F1 GAP 1 for binary32/binary64)

**Corollary 5 (PROVEN).** Assume Cor 1.3 holds at `ubar`. Take `R' ∈ [r_-, (pi/2) sqrt d)` with `q' = m_hat + L(R') R' < 1`.
Let the perturbed iterates satisfy `dist(û_{l+1}, Phi(û_l)) ≤ eta'`. If `r_- + dist(û_0, u*) + eta'/(1−q') ≤ R'` (for example `û_0 = ubar` and `2 r_- + eta'/(1−q') ≤ R'`), then for all `l`:
- `û_l ∈ C_{R'}`;
- `dist(û_l, u*) ≤ q'^l dist(û_0, u*) + eta'/(1−q')`.

*Proof.* `Phi` is `q'`-Lipschitz on the convex cap `C_{R'}`. Induction gives `dist(û_l, u*) ≤ q'^l rho_0 + eta'/(1−q')`, and
`dist(û_l, ubar) ≤ r_- + rho_0 + eta'/(1−q') ≤ R'`. ∎ The test runs 120 perturbed steps.

*Storage formats.*
- A state stored with unit roundoff `u` and renormalised has `eta' ≤ (pi/2) u sqrt d (1 + O(u))`. Storage off the sphere adds
  `(pi/2)(erad/y_lo) ||û| − sqrt d|`.
- binary32 at d = 32768: `eta' ≈ 1.7e-5`, so a rigorous floor holds.
- Cor 5 applies only if `eta' < max_{R'} (1 − m − L R')(R' − 2r_-) ≤ (1−m)^2/(4L)`. At d = 1024 that is 0.036 (A and C) with the exact `kappa`, and 0.019 (A) / 0.024 (C) with the k = 32 `m_hat`.
- `(1,8,7)` storage has `eta' ≈ 0.196` at d = 1024 and 1.1 at d = 32768. Cor 5 gives no floor there, which is consistent
  with the large `(1,8,7)` floors measured in A7.2. **Verdict:** run the certificate and the stored loop in binary32 or wider.

### 7. Floating point in the pipeline

- The scalars `L`, `h`, `r_-`, `q` are O(1) binary64 operations with relative error ≤ 1e-15. The drop-in should inflate `L`,
  `m_hat` and `s` by `(1 + 1e-12)` and deflate `1 − m_hat` by the same factor.
- Lanczos rounding: full reorthogonalisation gives `|Q^T Q − I| ≲ k u_64`, so the Ritz value exceeds the exact compressed value by
  at most `≈ k u_64 kappa^2`. This is covered by the `1e-10` factor, as in B5.
- `s` must come from a binary64 recomputation of `Phi(u_{P−1})` (Algorithm 1, step 1).

### 8. GAPs and follow-ups

GAPs:
1. A pre-norm (algebraic-rate) analogue of A5.3. Only the Lipschitz constant Thm 1' is given.
2. The probabilistic tier is worst-case over spectra. No gap-aware (Kato–Temple) tightening is attempted.
3. The weight-norm deltas are counted by a union bound only.

Follow-ups, each with a measurable target:
- **F6-a (singular-pair Lipschitz bound; target: first certifying depth −2 to −3, i.e. ≥ 1.15x fewer evaluation steps).**
  The operator Lipschitz bound is 3x the true operator rate and 7–140x the rate of `kappa`. A Davis–Kahan-type bound of
  `|d kappa| ≤ |a1^T dK b1| + O(‖dK‖^2/gap)`, using the top singular pair from the same Lanczos run, could cut `L` by ≥ 3x.
  Since `h ∝ L s`, the certifiable `s` grows 3x, which is about 2.6 iterations earlier at `rho ≈ 0.65`
  (`P_c` from 16 to about 13, 1.23x fewer steps).
- **F6-b (interval majorant instead of a Lipschitz bound; target: > 1.3x larger certifiable `s` on saturated blocks).**
  Replace `L t` by the exact per-unit sech² interval enclosure `omega(t)`, and use the condition `s + m r + ∫_0^r omega ≤ r`.
  This gains most when most `|zbar_i| > 2` (adversarial rows of Table A, where `T(R) < C2 max om` is already used locally).
- **F6-c (p selection by cost; target: > 30% fewer products per certificate).** Choose `p` adaptively from the deterministic `m_low`
  and the measured `s`. Predicted `h_p ≈ 2 p L s/((1−rho)(1−rho^p)^2)` against `h_1 = 2Ls/(1−m)^2`. Skip p = 1 whenever
  `m_low > 0.9`, which saves the wasted 64-product one-step attempt (14% of the p = 4 cost) on non-normal blocks.

### 8b. Prior art (literature input from `lit5`; scripts in `scratch/coord-3/wave5/lit/checks/f6_matvec_budget_and_curvature.py`)

- **Curvature constants.** `sup|tanh''| = 4/(3 sqrt 3)` matches Singla–Feizi, ICML 2020, App. F.3 (read). The bound
  `‖DF(u) − DF(v)‖ ≤ C2 ‖W2‖ ‖W1‖ ‖W1‖_{2→∞} |u − v|` is the Euclidean version of our tanh term; `‖W1‖_{2→∞}` = max row norm = `max om`.
  `sup ‖D^2(y/|y|)‖ = (2/sqrt 3)/|y|^2` agrees with Lemma 1.1. LipSDP (Fazlyab et al. 2019) bounds `Lip(F)`, not `Lip(DF)`.
- **Matrix-free spectral certificates.** KW 1992 and Urschel 2020 (upper and lower bounds), cited above. For general adaptive
  randomized matvec algorithms: Simchowitz–El Alaoui–Recht, STOC 2018, and Braverman–Hazan–Simchowitz–Woodworth 2020 (arXiv
  1911.02212); `lit5` saw these only in snippets. Halko–Martinsson–Tropp Lemma 4.1 is useless for a contraction margin: it
  tracks `‖B‖_F`.
- **Numerical radius (remark).** `‖M^k‖ ≤ 2 w(M)^k` (Berger–Pearcy power inequality), and `w ≤ ‖M‖`. So `w(M) < 1` would
  certify more non-normal blocks than `‖M‖ < 1`. But `w` is a property of `M` at the unknown fixed point, needs a theta-grid of
  Hermitian-part eigenproblems, and gives no nonlinear contraction by itself. Thm 3 (p-step) is the route we take. On the F1
  shear example `w(M) > 1`, so it would not help there.
- **Nearby certificates.** arXiv 2609.16485 (abstract only) describes Kantorovich-style tube-radius certificates for tanh DEQs; it is the
  closest published relative. arXiv 2607.10681 (abstract only) reports one-iteration growth at locally stable fixed points of
  looped pre-LN blocks, consistent with `‖M‖ > 1 > rho`. monDEQ and LBEN are a-priori parameterisations, not a-posteriori
  certificates.

### 8c. Drop-in cross-check (`impl/f6_extrapolation_certificate.py`, `impl/f6_exact_kappa.py`, by builder2)

I reviewed the drop-in read-only against Thm 1, Cor 1.3, Prop 2 (with `F = min(F_B5, F_KW)`) and Thm 3 (shared variant), and found no
deviations. It was run against `f6_core.py` on planted d = 256 blocks with the exact tier:
- One-step, families A and C: `q`, `r_-` and `L` agree to ≤ 2e-9 relative. The only difference is the drop-in's outward rounding.
- p = 4, families B and D: both certify. The drop-in's `rho_ub` is 0.829 / 0.928, against true `rho` 0.624 / 0.667. Its `normM_ub` is
  0.905 / 1.076, against true `‖M‖` 0.904 / 1.074. Its `r_-` is 1.3e-3, against true distances 8.5e-4 / 4.3e-4.
- builder2's tests (`scratch/coord-3/wave5/build/test_impl_f6.py`): 13 pass in 0.6 s.
- Note: the k = 64 rerun uses a fresh probe, so the reported bound fails with probability ≤ delta conditional on the first run. The
  drop-in's `delta_total = 2 delta` is therefore conservative, but valid.

### 9. Files (all in `scratch/coord-3/wave5/f6/`)

- `PART_F6.md`: this file.
- `test_f6_certificate.py`: 14 tests, about 2 s, helpers `_f6_*`.
- `f6_core.py`: reference implementation (`lipschitz_kappa`, `lipschitz_prenorm`, `m_product`, `m_lanczos`, `lanczos_factor`,
  `m_lanczos_chain`, `certify`, `certify_pstep`).
- `explore_lip.py`, `explore_lip2.py`, `explore_lip3.py`: Lipschitz checks.
- `explore_pipe.py`, `explore_pstep.py`: pipeline sanity checks.
- `explore_tables.py`: Tables A, C, D, E.
- `explore_tableB.py`: Table B.
- `explore_b5tier.py`: tier comparison.
- `explore_trained.py`: Table T.
- Raw outputs: `tables_AC.txt`, `tableB_1.txt`, `tableB_2.txt`, `tableC_final.txt`, `trained.txt`.


# Part B — Implementation notes (impl/e14 and impl/f6)

*Merged from `scratch/coord-3/wave5/build/IMPL_NOTES.md`.*

## Wave 5 build notes: impl/e14 and impl/f6

Both modules are drop-in implementations of the theorists' specs. I built them from `scratch/coord-3/wave5/e14/PART_E14.md` §9 and
`scratch/coord-3/wave5/f6/PART_F6.md` §3–4, because the spec messages never reached builder2. Run the tests with
`pytest -q scratch/coord-3/wave5/build/` (54 tests, 1.7 s).

| file | lines | tests | time |
|---|---|---|---|
| `impl/e14_energy_guard_tree_td.py` | 191 | `test_impl_e14.py`: 41 | 1.2 s (1.4 s wall) |
| `impl/f6_extrapolation_certificate.py` | 244 | `test_impl_f6.py`: 13 | 0.7 s (0.9 s wall) |
| `impl/f6_exact_kappa.py` (deterministic m tier, split out for the 250-line rule) | 112 | covered by `test_impl_f6.py` | — |

Benches: `bench_e14.py` and `bench_f6.py`. The single-module F6 draft ran to 328 lines, which is why the exact tier lives in its own file.

### E14: energy-dispersion guard on impl/e11 (spec: e14-theorist, guard B)

```python
cv2 = energy_cv2(logits, block_v=8192, dtype=np.float64)       # (..., M) -> (...): CV_e^2 per logit row
need = cv2_mask(parent, leaf, seg, g_min=8, tail="counts")    # tree tokens whose cv2 is read
c_tok, adv = tree_td_energy(parent, leaf, R, seg, cv2_tok, k0=K0_E, c=C_E, b_root=None, fmt="b64", g_min=8,
                            tail="counts")
g, tok, A = dense_advantages(adv, seg)                         # per sample token
```

**Rule (guard B).**

    Z(h, n) = n/(n + K0) / (1 + C cv2(h)),   equivalently   k = K0 (1 + C cv2) + C n cv2

The k form is passed to impl/e11 `cred_weights`; nothing from impl/e11 is copied.
* The task's guard A, `k = k0 (1 + c cv2)`, is not shipped: its worst case grows with G (PART_E14 §7d).
* `cv2` is computed cancellation-free in one online pass over V-tiles. The state per row is (max, argmax, rest, s2, s3).
  * Near-one-hot rows are accurate. At δ = 1 − p_max ≈ 1e-9, plain binary64 already loses 1.7e-9 relative.
  * One-hot rows and rows with no finite logit return inf, which means LOO.

**Constants (PART_E14 §6).**

| setting | (K0, C) |
|---|---|
| shipped default | (1.5, 0.5) |
| late-safe option | (2, 0.25) |
| late-heavy option | (2, 2) |

* `G_MIN_CRED = 8` is unchanged from impl/e11.
* The default tail is `"counts"` (spec): an unshared further token reads node u's counts and `V_u`, with its own cv2.
* `tail="carry"` gives impl/e11's first-token baseline. It is also exact, and differs by 0.001–0.002 in MSE (PART_E14 §7f).

**Layout (binding).** The guard is applied per tree token, never per radix node.
* Tree token `i = tok_off[v] + j` reads the cv2 of its own predicting row. Sibling first tokens share the row of path(u).
* The loss is `-(1/B) Σ_i c_tok[i] logp_tok[i]`.
* `adv = (pg, pv, Af, ep, et, Ae)` holds the first-token advantage of each pair, then every further token pair-major.

**Numbers** (theorist's exact closed form, node-local; k = 2 → guard):

| quantity | k = 2 | guard |
|---|---|---|
| searched worst case, G = 8 / 16 / 32 / 64 | 1.336 / 1.718 / 2.289 / 2.904 | 1.176 / 1.200 / 1.222 / 1.218 |
| excess cut | — | 47.6 / 72.2 / 82.8 / 88.5 % (gate ≥ 20 %) |
| E9 early, B = 64 | 0.8716 / 0.7829 | 0.8774 / 0.7972 |

* The guard keeps 95.5 / 93.4 % of the early gain (gate ≥ 90 %), and 97.5 / 94.6 % with the ancestor fallback (MC).
* It is not a no-regression rule: its own worst case is 1.16–1.22x LOO.

**Tests (41, 1.2 s).**
* `energy_cv2` against the definition: tiles 1..8192 agree to < 1e-12.
* The analytic two-token near-one-hot law holds to 1e-12 up to gap 700.
* Ties, masks, uniform and one-hot rows.
* Production vocabularies M = 131072 / 202048 / 262144, against an extended-precision reference, within 1e-10 (b64) and 1e-3 (b32).
* Guard-B algebra: Z·cv2 < 1/C.
* A naive per-(sample, step) binary64 loop oracle, for both tails and five (k0, c) cases including k0 = 0 and inf: < 1e-11.
* The theorist's independent Z-form GLS reference (`node_w`) at (1.5, 0.5), (2, 0.25), (2, 2) and (1, 1): < 1e-11.
* c = 0, or c > 0 with cv2 ≡ 0, reproduces impl/e11 `tree_td_cred(k = k0)` bit for bit.
  * This covers every token advantage and every tree-token loss weight.
  * It holds in b64/b32/e7/f7, with and without b_root, for g_min ∈ {0, 8}, and for both tails.
* k0 = inf and 1e300 reproduce LOO / b_root bit for bit.
* τ_g-freeness: changing R_g leaves every baseline of g bitwise unchanged in all four formats.
* Exact unbiasedness by enumeration over all G-multisets (G = 2, 3), with the true tabular cv2 up to 1.9e3:
  * four (k0, c) cases, two b_root choices and both tails;
  * bias 4e-16 .. 1.2e-15.
* Negative pin: feeding impl/e11 a per-node cv2 taken at the end of the edge gives bias 4.2e-3 / 1.5e-3 against 1.2e-15 per token.
* The derived (1,8,7) bound is unchanged from impl/e11, and it is not vacuous.
* `cv2_mask`: values outside the mask are bitwise inert in every format, and the mask is exact in b64.
* Edge cases.

**Cost.** Per (sample, further token): `cred_weights` + mix, about 30 flops.
* `energy_cv2` fuses into the log-softmax pass at 4 extra flops per logit.
* With BLOCK_V = 8192, a binary32 row tile is 32 KiB (≤ 192 KiB with 4 rows in flight). No host synchronisation.

Bench (`bench_e14.py`, the same forest model as wave 4: G = 8, K = 2, L ≤ 10; score pass `(6V + 2) N Lbar` with V = 131072,
Lbar = 1024):

| N | nodes | pairs | tree tokens | further entries | cv2 rows read | extra flops (30 E) | fused cv2 flops (4 V rows) | / score pass | e11 µs | e14 counts µs | e14 carry µs |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 1024 | 1756 | 2996 | 4952 | 3627 | 4667 | 108810 | 2.45e9 | 2.97e-3 | 820 | 1038 | 1049 |
| 2048 | 3487 | 5974 | 9854 | 7171 | 9250 | 215130 | 4.85e9 | 2.94e-3 | 1256 | 1825 | 1781 |
| 4096 | 7050 | 12021 | 20140 | 14884 | 18951 | 446520 | 9.94e9 | 3.01e-3 | 2323 | 3271 | 3292 |
| 8192 | 14113 | 24154 | 39797 | 29185 | 37418 | 875550 | 1.96e10 | 2.97e-3 | 4611 | 6370 | 6403 |
| 16384 | 28259 | 48276 | 79610 | 58240 | 74815 | 1747200 | 3.92e10 | 2.97e-3 | 9569 | 13156 | 13159 |
| 32768 | 56235 | 96120 | 159600 | 116951 | 149933 | 3508530 | 7.86e10 | 2.98e-3 | 18957 | 27186 | 28203 |

* Relative to the LM head (2HV per token, H = 4096), the fused reduction costs 2/H = 0.049 % (PART_E14 §10).
* An unfused second pass would re-read the logits (2VN bytes), so fuse it.
* Host time is 1.27–1.45x impl/e11.

**Zero regression at N = 1024.**
* c = 0 is impl/e11 bit for bit. G < 8 is plain LOO bit for bit.
* Tokens and model FLOPs are unchanged. The only extra cost is the fused reduction above.

**Differences from the spec text.**
* cv2 for near-one-hot rows uses the cancellation-free form instead of the `1 − C2 ≤ 1e-12 → inf` cut. Both are prefix functions, so exactness is unaffected.
* `cv2_mask` is a small addition: callers evaluate only the rows that are read.

### F6: certified extrapolation certificate (spec: f6-theorist)

```python
gr = weight_grams(W1, W2)                                       # once per checkpoint: Grams, n1, n2, row norms
m, m_low, delta, *_ = kappa_upper(W1, W2, u, b1, b2, gr, tier="auto")   # exact (d <= 4096) | lanczos
out = certify_postnorm(W1, W2, u_prev, b1, b2, gr)              # dict(m, m_low, s, L, h, q, r_minus, R, gamma,
                                                                #      delta_total, certified, rho_M_bound)
out4 = certify_pstep(W1, W2, u_{P-4}, 4, b1, b2, gr)            # dict(m0, m_p, s_p, L_p, h, q_p, r_minus, rho_ub,
                                                                #      normM_ub, supk_ub, delta_total, certified)
L = lipschitz_bound(gr, abar, |ybar|_lo, R, d, |b1|, |b2|); Lpre = lipschitz_prenorm(gr, rho_lo, d)
```

**m tiers.**
* **Exact** (`impl/f6_exact_kappa.py`, deterministic):
  * `G^T G = (d/|y|^2)[P_u + Z C Z^T]`, with Z the d×2r matrix `[P_u W2, P_u W1^T D]` (an extra column `P_u b2` when b2 is present).
  * Rigorous bound from a Cholesky of `Gam + tau I`. This is valid because `max(0, λ_max(Gam^½ C Gam^½))` is monotone in Gam.
  * Explicit radii cover the products and eigvalsh.
  * Measured `m/κ − 1` is 1e-12 .. 2e-9.
* **Lanczos** (PART_F6 Prop 2, probabilistic):
  * `F = min(F_B5, F_KW)`, k = 32, δ = 1e-9.
  * `m_low ≤ κ` always, and `κ ≤ m` with probability at least 1 − δ.
  * `sqrt F` is 1.087 at d = 1024 and 1.10 at d = 32768.
  * The auto tier reruns at k = 64 when m_low > 0.9, which raises `delta_total` to 2δ.
* **Auto:** exact for d ≤ D_EXACT = 4096, Lanczos above.

**L(R)** (PART_F6 Thm 1, local tanh''): `sqrt(d) n1 n2 T(R)/Y + (2/√3) sqrt(d) a²/Y² + erad/(sqrt(d) Y)`.
* An adversarial Nelder–Mead search (d ≤ 4, with biases) found slope/L at most 0.998.
* That near-tight case is a d = 2 instance in which the J' term alone is attained to 1e-5. It is pinned as a test.
* Pre-norm: only the Lipschitz constant L_pre (Thm 1') is provided. A pre-norm A5.3 analogue is a GAP: the rates there are algebraic.

**Certificates.**
* One-step: A5.3 with an upward search on R.
* p-step: Thm 3. It certifies non-normal blocks with ‖M‖ > 1 > ρ.
* Φ(ubar) and the p-step chain are recomputed in binary64.

**Tests (13, 0.7 s).**
* m is a tight upper bound against the dense SVD for d ≤ 256 with biases (≤ 1 + 1e-7).
* m stays an upper bound under adversarial inputs:
  * κ(W1) = 1e8;
  * tied W2 = W1ᵀ (singular Gam);
  * saturated tanh;
  * weights of size 1e4;
  * |y| ~ 1e-6 sqrt d;
  * r > d/2.
* L dominates every sampled slope of κ, end-to-end and by finite differences: max ratio about 0.2, over 24 random, biased and ill-conditioned blocks.
* The sharp d = 2 adversary sits at 0.99–1.0.
* Certificate on a contracting block:
  * not certified at P = 2 or 6;
  * certified at P = 8, 10 and 30.
  * All claims are checked against the iteration and dense M: dist ≤ q^k r_-, ‖M^k‖ ≤ q^k, ρ ≤ q.
* Never certifies an unstable planted point (ρ(M) = 1.44 .. 2.61, 30 steps each).
* Random sweep: each certified instance is verified over 300 further steps.
* Lanczos factor against PART_F6 Table D, to 2e-3. Coverage at δ = 0.05 on an adversarial spectrum, where the raw Ritz value fails more than half the time.
* Lanczos brackets κ, and stays within sqrt F of it.
* The auto-tier switch and the k = 64 rerun.
* p-step on family D (‖M‖ = 1.149 > 1 > ρ = 0.708):
  * one-step never certifies; p = 4 certifies at P = 32 and P = 40;
  * the checks hold: ‖M⁴‖ ≤ q_p, ρ ≤ q_p^{1/4}, ‖M‖ ≤ normM_ub and sup_k ‖M^k‖ ≤ supk_ub, together with the distance bounds.
* L_pre against dense ‖DG(x) − DG(x′)‖.
* Production run at d = 1024: exact m against a 300-step power iteration, within 1e-6.
* Cost model.

**Cost and timings** (r = d/4; forward step 4dr + 3d flops; `flops()`):

| d | grams flops (fwd-eq) | exact tier (fwd-eq) | Lanczos k = 32 (fwd-eq) | exact-tier bytes |
|---|---|---|---|---|
| 1024 | 4.03e8 (383) | 4.96e8 (472) | 6.97e7 (66.2) | 6.3 MB |
| 2048 | 3.22e9 (767) | 3.95e9 (941) | 2.74e8 (65.1) | 25 MB |
| 4096 | 2.58e10 (1535) | 3.16e10 (1880) | 1.08e9 (64.6) | 101 MB |
| 8192 | 2.06e11 (3071) | 2.52e11 (3757) | 4.32e9 (64.3) | 403 MB |
| 16384 | 1.65e12 (6143) | 2.02e12 (7512) | 1.72e10 (64.1) | 1.6 GB |
| 32768 | 1.32e13 (12287) | 1.61e13 (15021) | 6.88e10 (64.1) | 6.4 GB |

Measured (`bench_f6.py`, planted family A, P = 16; numpy binary64, CPU):

| d | grams s | exact m s | Lanczos m s | m exact | m Lanczos (m_low) | certified | h | q | p = 4 s | p = 4 ρ_ub |
|---|---|---|---|---|---|---|---|---|---|---|
| 1024 | 0.01 | 0.03 | 0.01 | 0.730411 | 0.793908 (0.730411) | yes | 0.043 | 0.7363 | 0.06 | 0.7337 |
| 2048 | 0.04 | 0.11 | 0.02 | 0.723383 | 0.788276 (0.723365) | yes | 0.059 | 0.7317 | 0.19 | 0.7408 |
| 4096 | 0.25 | 0.72 | 0.09 | 0.722573 | 0.789472 (0.722565) | yes | 0.084 | 0.7345 | 1.02 | 0.7548 |
| 8192 | 1.78 | — (auto: Lanczos) | 0.62 | — | 0.795190 (0.725857) | yes | 0.188 | 0.8154 | 3.10 | 0.8037 |

**Zero regression at N = 1024.** This is an evaluation-time tool that never runs on the forward path, so there is nothing to regress.
* At d ≤ 4096 the exact tier wins: it is deterministic and avoids the 8.7 % Lanczos inflation of m, which decides cases with m > 0.85.
* The weight Grams are computed once per checkpoint.
